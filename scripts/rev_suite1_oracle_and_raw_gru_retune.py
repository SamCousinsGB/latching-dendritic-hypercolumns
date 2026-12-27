"""
Suite 1: Wide-Grid Tuning of Oracle-Memory GRU + MLP and Raw Routed GRU (B=1..16, lr=0.003..0.05).

Controlled oracle-memory check:
  - Tests whether the 18-33 point gap under 1-bit reward holds when GRU columns (and an MLP readout
    on the exact 6D oracle vector at t_dec) are tuned over B in {1, 2, 4, 8, 16} and lr in {0.003..0.05},
    using both online REINFORCE+EMA baseline and PPO, plus CE.
  - Tests whether raw 128D Routed GRU on 8-Rule XOR improves at 1x/4x when allowed B in {1, 2, 4, 8}
    and higher lr up to 0.03 (online REINFORCE + CE).
  - Strictly tunes on 9501..9503 and evaluates winners on n=10 blind seeds 11001..11010 (800-trial eval).
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns
from prepaper_test_b1b_gru_oracle_memory import generate_multirule_128d_with_oracle


class OracleMLPColumn(nn.Module):
    """Feedforward MLP reading the 6D oracle cue vector directly at t_dec."""
    def __init__(self, d_in=6, d_hid=48, d_out=2):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.head = nn.Linear(d_hid, d_out)
        self.critic = nn.Linear(d_hid, 1)

    def forward_at_tdec(self, seq_pad, t_decs):
        idx = torch.arange(seq_pad.shape[1])
        x_dec = seq_pad[t_decs, idx]  # [B, 6]
        h = F.gelu(self.fc1(x_dec))
        h = F.gelu(self.fc2(h))
        return self.head(h), self.critic(h).squeeze(-1)


class WideRoutedOracleNet(FastRoutedGRUHypercolumns):
    """Identical v3.3 router on raw 128D x_t; column is GRU or MLP on 6D oracle cue memory."""
    def __init__(self, d_in=128, n_hyper=38, arch="gru", d_hid=48, lr=2e-2, signal="reinforce", col_batch=1, n_passes=1, seed=0):
        self.arch = arch
        self.n_passes = int(n_passes)
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
        self.r_ema = np.zeros(n_hyper, dtype=np.float32)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            if self.arch == "mlp":
                c = OracleMLPColumn(6, self.d_hid, 2)
            else:
                c = BatchedGRUColumn(6, self.d_hid, 2)
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr)
        return self.cols[h], self.opts[h]

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        B = len(buf)
        T_max = max(item[0].shape[0] for item in buf)
        S = torch.zeros(T_max, B, 6, dtype=torch.float32)
        t_decs = torch.zeros(B, dtype=torch.long)
        tgts = torch.zeros(B, dtype=torch.long)
        for bi, (o_seq, td, tg) in enumerate(buf):
            S[: o_seq.shape[0], bi] = o_seq
            t_decs[bi] = td
            tgts[bi] = tg

        col.train()
        with torch.enable_grad():
            if self.signal == "ce":
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, _ = col.forward_at_tdec(S, t_decs)
                    loss = F.cross_entropy(lg, tgts)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                    opt.step()
            elif self.signal == "reinforce":
                # True online / small-batch 1-bit REINFORCE with per-column running EMA baseline
                opt.zero_grad(set_to_none=True)
                lg, _ = col.forward_at_tdec(S, t_decs)
                dist = torch.distributions.Categorical(logits=lg)
                acts = dist.sample()
                rews = (acts == tgts).float() * 2.0 - 1.0
                adv = rews - float(self.r_ema[h_a])
                self.r_ema[h_a] = 0.96 * self.r_ema[h_a] + 0.04 * float(rews.mean().item())
                loss = -(dist.log_prob(acts) * adv).mean() - 0.01 * dist.entropy().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                opt.step()
            elif self.signal == "ppo":
                with torch.no_grad():
                    lg0, v0 = col.forward_at_tdec(S, t_decs)
                    d0 = torch.distributions.Categorical(logits=lg0)
                    acts = d0.sample()
                    old_lp = d0.log_prob(acts)
                    rews = (acts == tgts).float() * 2.0 - 1.0
                    adv = rews - v0
                    if B >= 4:
                        adv = (adv - adv.mean()) / adv.std().clamp(min=0.25)
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, v = col.forward_at_tdec(S, t_decs)
                    dist = torch.distributions.Categorical(logits=lg)
                    lp = dist.log_prob(acts)
                    ratio = torch.exp(lp - old_lp)
                    p_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                    v_loss = 0.5 * F.mse_loss(v, rews)
                    loss = p_loss + v_loss - 0.015 * dist.entropy().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                    opt.step()

    def train_stream_oracle(self, rules, n_eps):
        for _ in range(n_eps):
            seq, o_seq, tgt, td = generate_multirule_128d_with_oracle(rules, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = self._route(cues, train=True)
            if not routed:
                continue
            h_home = self._home_column(cues, h_a)
            if h_home == h_a:
                self._bufs[h_a].append((o_seq, td, int(tgt[0].item())))
                self.ep_count[h_a] += 1
                self._update_router(cues, h_home)
                if len(self._bufs[h_a]) >= self.col_batch:
                    self._flush_col(h_a)
            else:
                self._update_router(cues, h_home)
        for h_i in range(self.H):
            if self._bufs[h_i]:
                self._flush_col(h_i)

    def eval_stream_oracle(self, rules, n_eval=800):
        corr = 0
        with torch.no_grad():
            for _ in range(n_eval):
                seq, o_seq, tgt, td = generate_multirule_128d_with_oracle(rules, d_in=self.d_in, distractor_amp=2.65)
                sq = seq[:, 0]
                cues = self._detect_first_cue_and_all(sq.numpy(), td, train=False)
                h_a, _ = self._route(cues, train=False)
                if self.cols[h_a] is None:
                    corr += int(0 == int(tgt[0].item()))
                    continue
                col = self.cols[h_a]
                col.eval()
                lg, _ = col.forward_at_tdec(o_seq.unsqueeze(1), torch.tensor([td], dtype=torch.long))
                corr += int(int(lg[0].argmax().item()) == int(tgt[0].item()))
        return 100.0 * corr / n_eval


class WideRawRoutedGRU(FastRoutedGRUHypercolumns):
    """Raw 128D Routed GRU supporting online B=1..8 REINFORCE+EMA, PPO, and CE."""
    def __init__(self, d_in=128, n_hyper=38, d_hid=48, lr=1e-2, signal="reinforce", col_batch=1, n_passes=1, seed=0):
        self.n_passes = int(n_passes)
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
        self.r_ema = np.zeros(n_hyper, dtype=np.float32)

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        B = len(buf)
        T_max = max(item[0].shape[0] for item in buf)
        S = torch.zeros(T_max, B, self.d_in, dtype=torch.float32)
        t_decs = torch.zeros(B, dtype=torch.long)
        tgts = torch.zeros(B, dtype=torch.long)
        for bi, (sq, td, tg) in enumerate(buf):
            S[: sq.shape[0], bi] = sq
            t_decs[bi] = td
            tgts[bi] = tg
        col.train()
        with torch.enable_grad():
            if self.signal == "ce":
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, _ = col.forward_at_tdec(S, t_decs)
                    loss = F.cross_entropy(lg, tgts)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                    opt.step()
            elif self.signal == "reinforce":
                opt.zero_grad(set_to_none=True)
                lg, _ = col.forward_at_tdec(S, t_decs)
                dist = torch.distributions.Categorical(logits=lg)
                acts = dist.sample()
                rews = (acts == tgts).float() * 2.0 - 1.0
                adv = rews - float(self.r_ema[h_a])
                self.r_ema[h_a] = 0.96 * self.r_ema[h_a] + 0.04 * float(rews.mean().item())
                loss = -(dist.log_prob(acts) * adv).mean() - 0.01 * dist.entropy().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                opt.step()
            else:
                with torch.no_grad():
                    lg0, v0 = col.forward_at_tdec(S, t_decs)
                    d0 = torch.distributions.Categorical(logits=lg0)
                    acts = d0.sample()
                    old_lp = d0.log_prob(acts)
                    rews = (acts == tgts).float() * 2.0 - 1.0
                    adv = rews - v0
                    if B >= 4:
                        adv = (adv - adv.mean()) / adv.std().clamp(min=0.25)
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, v = col.forward_at_tdec(S, t_decs)
                    dist = torch.distributions.Categorical(logits=lg)
                    lp = dist.log_prob(acts)
                    ratio = torch.exp(lp - old_lp)
                    p_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                    v_loss = 0.5 * F.mse_loss(v, rews)
                    loss = p_loss + v_loss - 0.015 * dist.entropy().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                    opt.step()

    def train_stream_raw(self, rules, n_eps):
        for _ in range(n_eps):
            seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = self._route(cues, train=True)
            if not routed:
                continue
            h_home = self._home_column(cues, h_a)
            if h_home == h_a:
                self._bufs[h_a].append((sq, td, int(tgt[0].item())))
                self.ep_count[h_a] += 1
                self._update_router(cues, h_home)
                if len(self._bufs[h_a]) >= self.col_batch:
                    self._flush_col(h_a)
            else:
                self._update_router(cues, h_home)
        for h_i in range(self.H):
            if self._bufs[h_i]:
                self._flush_col(h_i)

    def eval_stream_raw(self, rules, n_eval=800):
        corr = 0
        with torch.no_grad():
            for _ in range(n_eval):
                seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=self.d_in, distractor_amp=2.65)
                sq = seq[:, 0]
                cues = self._detect_first_cue_and_all(sq.numpy(), td, train=False)
                h_a, _ = self._route(cues, train=False)
                if self.cols[h_a] is None:
                    corr += int(0 == int(tgt[0].item()))
                    continue
                col = self.cols[h_a]
                col.eval()
                lg, _ = col.forward_at_tdec(sq.unsqueeze(1), torch.tensor([td], dtype=torch.long))
                corr += int(int(lg[0].argmax().item()) == int(tgt[0].item()))
        return 100.0 * corr / n_eval


def worker_oracle(args):
    tag, arch, mult, sig, h, lr, B, npa, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = WideRoutedOracleNet(128, 38, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    m.train_stream_oracle(rules, 4800 * mult)
    acc = m.eval_stream_oracle(rules, n_eval=n_eval)
    return {"tag": tag, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def worker_raw(args):
    tag, mult, sig, h, lr, B, npa, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = WideRawRoutedGRU(128, 38, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    m.train_stream_raw(rules, 4800 * mult)
    acc = m.eval_stream_raw(rules, n_eval=n_eval)
    return {"tag": tag, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def apply_holm(paired_map):
    pt_h = holm_bonferroni({k: v["p_paired_t"] for k, v in paired_map.items()})
    sf_h = holm_bonferroni({k: v["p_signflip"] for k, v in paired_map.items()})
    for k in paired_map:
        paired_map[k]["p_t_holm"] = pt_h[k]
        paired_map[k]["p_sf_holm"] = sf_h[k]


def main():
    t0 = time.time()
    use_locked = "--use-locked-winners" in sys.argv
    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(11001, 11011))
    print("=" * 116, flush=True)
    print("REVISION SUITE 1: WIDE-GRID B1b ORACLE RE-TUNE (GRU & MLP, B=1..16, lr=0.003..0.05) + RAW GRU B=1..8 CHECK", flush=True)
    print("=" * 116, flush=True)

    # Part A1: Oracle MLP 1-bit REINFORCE (controlled oracle-memory check inside the 8-Rule router)
    mlp_rl_grid = [
        (f"mlp_rf_lr{lr}_B{B}", "mlp", 1, "reinforce", 48, lr, B, 1)
        for lr in [0.01, 0.03, 0.05] for B in [1, 4, 16]
    ]
    # Part A2: Oracle GRU 1-bit REINFORCE (online, B=1..8, lr up to 0.05)
    gru_rf_grid = [
        (f"gru_rf_h48_lr{lr}_B{B}", "gru", 1, "reinforce", 48, lr, B, 1)
        for lr in [0.005, 0.015, 0.03, 0.05] for B in [1, 2, 4, 8]
    ]
    # Part A3: Oracle GRU PPO (1-bit RL, B=4,8,16, 4-pass replay)
    gru_ppo_grid = [
        (f"gru_ppo4_h48_lr{lr}_B{B}", "gru", 1, "ppo", 48, lr, B, 4)
        for lr in [0.01, 0.02, 0.03] for B in [4, 8, 16]
    ]
    # Part A4: Oracle GRU CE (1-pass online, B=1..8)
    gru_ce_grid = [
        (f"gru_ce1_h48_lr{lr}_B{B}", "gru", 1, "ce", 48, lr, B, 1)
        for lr in [0.01, 0.02, 0.03, 0.05] for B in [1, 4, 8]
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        if use_locked:
            # Exact winners discovered by Phase 1 & Phase 3 tuning on seeds 9501..9503
            w_mlp_rf = ("mlp_rf_lr0.01_B4", "mlp", 1, "reinforce", 48, 0.01, 4, 1)
            w_gru_rf = ("gru_rf_h48_lr0.005_B1", "gru", 1, "reinforce", 48, 0.005, 1, 1)
            w_gru_ppo = ("gru_ppo4_h48_lr0.02_B8", "gru", 1, "ppo", 48, 0.02, 8, 4)
            w_gru_ce = ("gru_ce1_h48_lr0.03_B4", "gru", 1, "ce", 48, 0.03, 4, 1)
            t_mlp_rf = {"mlp_rf_lr0.01_B4": 77.83}
            t_gru_rf = {"gru_rf_h48_lr0.005_B1": 57.58}
            t_gru_ppo = {"gru_ppo4_h48_lr0.02_B8": 78.25}
            t_gru_ce = {"gru_ce1_h48_lr0.03_B4": 95.33}
        else:
            all_t = mlp_rl_grid + gru_rf_grid + gru_ppo_grid + gru_ce_grid
            tjobs = [(*c, s, 400) for c in all_t for s in tune_seeds]
            print(f"\n[Phase 1] Tuning Oracle arms on 9501..9503 ({len(all_t)} configs = {len(tjobs)} jobs)...", flush=True)
            tres = []
            futs = [ex.submit(worker_oracle, j) for j in tjobs]
            for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
                tres.append(f.result())
                if idx % 30 == 0 or idx == len(tjobs):
                    print(f"  Phase 1 progress: {idx}/{len(tjobs)} ({time.time()-t0:.0f}s)", flush=True)

            def pick_best(grid, label):
                best_c, best_m = None, -1.0
                table = {}
                for c in grid:
                    accs = [r["acc"] for r in tres if r["tag"] == c[0]]
                    mu = float(np.mean(accs))
                    table[c[0]] = round(mu, 2)
                    if mu > best_m:
                        best_m, best_c = mu, c
                print(f"  [BEST {label:16s}] {best_c[0]:28s} -> {best_m:6.2f}%", flush=True)
                return best_c, best_m, table

            w_mlp_rf, _, t_mlp_rf = pick_best(mlp_rl_grid, "Oracle MLP RL")
            w_gru_rf, _, t_gru_rf = pick_best(gru_rf_grid, "Oracle GRU RF")
            w_gru_ppo, _, t_gru_ppo = pick_best(gru_ppo_grid, "Oracle GRU PPO4")
            w_gru_ce, _, t_gru_ce = pick_best(gru_ce_grid, "Oracle GRU CE1")

        # Blind eval of winning Oracle arms on n=10 seeds 11001..11010 (800-trial)
        bjobs = []
        winners = [
            ("oracle_mlp_1bit_rf_1x", w_mlp_rf[1], 1, "reinforce", w_mlp_rf[4], w_mlp_rf[5], w_mlp_rf[6], 1),
            ("oracle_gru_1bit_rf_1x", w_gru_rf[1], 1, "reinforce", w_gru_rf[4], w_gru_rf[5], w_gru_rf[6], 1),
            ("oracle_gru_1bit_ppo4_1x", w_gru_ppo[1], 1, "ppo", w_gru_ppo[4], w_gru_ppo[5], w_gru_ppo[6], 4),
            ("oracle_gru_ce1_1x", w_gru_ce[1], 1, "ce", w_gru_ce[4], w_gru_ce[5], w_gru_ce[6], 1),
            ("oracle_gru_ce4_1x", w_gru_ce[1], 1, "ce", w_gru_ce[4], w_gru_ce[5], w_gru_ce[6], 4),
        ]
        for w in winners:
            for s in blind_seeds:
                bjobs.append((*w, s, 800))
        print(f"\n[Phase 2] Blind eval of winning Oracle arms ({len(bjobs)} jobs, n=10 seeds)...", flush=True)
        bres = list(ex.map(worker_oracle, bjobs))
        print(f"  Phase 2 done ({time.time()-t0:.0f}s)", flush=True)

        if use_locked:
            w_raw_1x_rf = ("raw_rf_1x_lr0.01_B1", 1, "reinforce", 48, 0.01, 1, 1)
            w_raw_1x_ce = ("raw_ce_1x_lr0.003_B4", 1, "ce", 48, 0.003, 4, 1)
            w_raw_4x_rf = ("raw_rf_4x_lr0.01_B4", 4, "reinforce", 48, 0.01, 4, 1)
            w_raw_4x_ce = ("raw_ce_4x_lr0.003_B4", 4, "ce", 48, 0.003, 4, 1)
            t_raw_1x_rf = {"raw_rf_1x_lr0.01_B1": 51.50}
            t_raw_1x_ce = {"raw_ce_1x_lr0.003_B4": 52.08}
            t_raw_4x_rf = {"raw_rf_4x_lr0.01_B4": 52.00}
            t_raw_4x_ce = {"raw_ce_4x_lr0.003_B4": 49.67}
        else:
            raw_1x_grid = [
                (f"raw_rf_1x_lr{lr}_B{B}", 1, "reinforce", 48, lr, B, 1)
                for lr in [0.003, 0.01, 0.03] for B in [1, 4, 8]
            ] + [
                (f"raw_ce_1x_lr{lr}_B{B}", 1, "ce", 48, lr, B, 1)
                for lr in [0.003, 0.01, 0.03] for B in [1, 4, 8]
            ]
            raw_4x_grid = [
                (f"raw_rf_4x_lr{lr}_B{B}", 4, "reinforce", 48, lr, B, 1)
                for lr in [0.003, 0.01, 0.03] for B in [1, 4]
            ] + [
                (f"raw_ce_4x_lr{lr}_B{B}", 4, "ce", 48, lr, B, 1)
                for lr in [0.003, 0.01, 0.03] for B in [1, 4]
            ]
            rtjobs = [(*c, s, 400) for c in (raw_1x_grid + raw_4x_grid) for s in tune_seeds]
            print(f"\n[Phase 3] Tuning Raw 128D Routed GRU (B=1..8, lr=0.003..0.03, {len(rtjobs)} jobs)...", flush=True)
            rtres = []
            rfuts = [ex.submit(worker_raw, j) for j in rtjobs]
            for idx, f in enumerate(concurrent.futures.as_completed(rfuts), 1):
                rtres.append(f.result())
                if idx % 20 == 0 or idx == len(rtjobs):
                    print(f"  Phase 3 progress: {idx}/{len(rtjobs)} ({time.time()-t0:.0f}s)", flush=True)

            def pick_raw(grid, label):
                best_c, best_m = None, -1.0
                table = {}
                for c in grid:
                    accs = [r["acc"] for r in rtres if r["tag"] == c[0]]
                    mu = float(np.mean(accs))
                    table[c[0]] = round(mu, 2)
                    if mu > best_m:
                        best_m, best_c = mu, c
                print(f"  [BEST {label:16s}] {best_c[0]:28s} -> {best_m:6.2f}%", flush=True)
                return best_c, best_m, table

            w_raw_1x_rf, _, t_raw_1x_rf = pick_raw([c for c in raw_1x_grid if c[2] == "reinforce"], "Raw GRU 1x RF")
            w_raw_1x_ce, _, t_raw_1x_ce = pick_raw([c for c in raw_1x_grid if c[2] == "ce"], "Raw GRU 1x CE")
            w_raw_4x_rf, _, t_raw_4x_rf = pick_raw([c for c in raw_4x_grid if c[2] == "reinforce"], "Raw GRU 4x RF")
            w_raw_4x_ce, _, t_raw_4x_ce = pick_raw([c for c in raw_4x_grid if c[2] == "ce"], "Raw GRU 4x CE")

        print(f"\n[Phase 4] Blind evaluation of best Raw GRU (B=1..8) winners on n=10 seeds 11001..11010...", flush=True)
        rbjobs = []
        raw_winners = [
            ("raw_gru_1bit_rf_1x_wide", 1, "reinforce", w_raw_1x_rf[3], w_raw_1x_rf[4], w_raw_1x_rf[5], 1),
            ("raw_gru_ce1_1x_wide",     1, "ce",        w_raw_1x_ce[3], w_raw_1x_ce[4], w_raw_1x_ce[5], 1),
            ("raw_gru_1bit_rf_4x_wide", 4, "reinforce", w_raw_4x_rf[3], w_raw_4x_rf[4], w_raw_4x_rf[5], 1),
            ("raw_gru_ce1_4x_wide",     4, "ce",        w_raw_4x_ce[3], w_raw_4x_ce[4], w_raw_4x_ce[5], 1),
        ]
        for w in raw_winners:
            for s in blind_seeds:
                rbjobs.append((*w, s, 800))
        rbres = list(ex.map(worker_raw, rbjobs))

    s2 = json.loads((ROOT / "results" / "v33_8rule_and_gru_sweep_blind11001.json").read_text(encoding="utf-8"))
    v33_1x = s2["v33_H38_curve"]["4800"]["per_unit"]

    oracle_summary, oracle_paired = {}, {}
    for w in winners:
        vals = [r["acc"] for r in sorted([x for x in bres if x["tag"] == w[0]], key=lambda x: x["seed"])]
        oracle_summary[w[0]] = summarize_exact_t(vals)
        oracle_paired[w[0]] = paired_tests(v33_1x, vals)
    apply_holm(oracle_paired)

    raw_summary, raw_paired = {}, {}
    for w in raw_winners:
        vals = [r["acc"] for r in sorted([x for x in rbres if x["tag"] == w[0]], key=lambda x: x["seed"])]
        raw_summary[w[0]] = summarize_exact_t(vals)
        raw_paired[w[0]] = paired_tests(v33_1x, vals)
    apply_holm(raw_paired)

    out = {
        "blind_seeds": blind_seeds,
        "v33_1x_10seed": s2["v33_H38_curve"]["4800"],
        "selected_oracle": {
            "mlp_rf": w_mlp_rf[0], "gru_rf": w_gru_rf[0], "gru_ppo4": w_gru_ppo[0], "gru_ce1": w_gru_ce[0],
        },
        "selected_raw": {
            "raw_1x_rf": w_raw_1x_rf[0], "raw_1x_ce": w_raw_1x_ce[0],
            "raw_4x_rf": w_raw_4x_rf[0], "raw_4x_ce": w_raw_4x_ce[0],
        },
        "oracle_tuning_tables": {"mlp_rf": t_mlp_rf, "gru_rf": t_gru_rf, "gru_ppo4": t_gru_ppo, "gru_ce1": t_gru_ce},
        "raw_tuning_tables": {"1x_rf": t_raw_1x_rf, "1x_ce": t_raw_1x_ce, "4x_rf": t_raw_4x_rf, "4x_ce": t_raw_4x_ce},
        "oracle_blind_n10": oracle_summary,
        "oracle_paired_vs_ldh1x": oracle_paired,
        "raw_blind_n10": raw_summary,
        "raw_paired_vs_ldh1x": raw_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite1_oracle_and_raw_gru_blind11001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== SUITE 1 BLIND RESULTS (n=10 seeds 11001..11010, vs LDH 1x = %.2f%%) ===" % np.mean(v33_1x), flush=True)
    for k, st in oracle_summary.items():
        pt = oracle_paired[k]
        print(f"  {k:28s}: {st['mean']:6.2f}% CI [{st['t_ci95'][0]:.2f}, {st['t_ci95'][1]:.2f}] (min={st['min']:.2f}%) | LDH-arm={pt['mean_diff']:+6.2f}% p_t_holm={pt['p_t_holm']:.2e} p_sf={pt['p_signflip']:.4f}", flush=True)
    for k, st in raw_summary.items():
        pt = raw_paired[k]
        print(f"  {k:28s}: {st['mean']:6.2f}% CI [{st['t_ci95'][0]:.2f}, {st['t_ci95'][1]:.2f}] (min={st['min']:.2f}%) | LDH-arm={pt['mean_diff']:+6.2f}% p_t_holm={pt['p_t_holm']:.2e}", flush=True)
    print(f"\nSaved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
