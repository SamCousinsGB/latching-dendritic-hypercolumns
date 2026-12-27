"""
Suite 3:
  Part A: Full 8-Rule Comparison on RANDOM BALANCED MAPS (K=2, 3 cues, H=38, n=10 blind seeds 11001..11010)
          Controlled test of parity vs non-parity 3-cue temporal binding:
          - LDH H=38 (1x, 2x, 4x, 16x)
          - Routed Linear H=38 (1x)
          - Routed GRU H=38 (1-bit RL online & 4-pass, CE 1-pass & 4-pass, tuned on 9501..9503 with wide B/lr grid, at 1x, 4x, 16x)
  Part B: Backprop-Trained LDH Architecture (BP-LDH, H=38, n=10 blind seeds 11001..11010) on 128D 8-Rule XOR:
          Identical router + write protection + LDH multi-compartment architecture (W1 basal branches,
          differentiable plateau latching, exact K=24 C_trunk pairwise trunks, sparse 50% W2 -> 320 hidden, W3),
          trained end-to-end with PyTorch BPTT + Adam (1-bit RL & CE, online & 4-pass) at 1x, 4x, 16x.
          Separates LDH's architecture from its local three-factor learning rule.
  Part C: Vecoven et al. (2021) Bistable Recurrent Cell (Routed BRC, H=38, n=10 blind seeds 11001..11010) on 128D 8-Rule XOR:
          Parameter-matched BRC columns inside the identical router + write protection, tuned on 9501..9503, at 1x, 4x, 16x.
"""

import concurrent.futures
import json
import math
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

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import generate_streaming_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns
from cleanup_step2_simple_baselines import SubspaceLinearColumns


def attach_random_balanced_maps(rules, seed):
    """Attach an independent random balanced truth table (4 ones, 4 zeros over {-1,+1}^3) to each rule."""
    rng = np.random.default_rng(seed + 7777)
    out = []
    for r in rules:
        rc = dict(r)
        tt = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        rng.shuffle(tt)
        rc["truth_table"] = tt
        out.append(rc)
    return out


def generate_random_map_128d_episode(M, rules, d_in=128, distractor_amp=2.65):
    r_idx = int(torch.randint(0, len(rules), (1,)).item())
    rule = rules[r_idx]
    seq, _, t_dec, _, _, _, cues = generate_streaming_episode(
        M, rule, d_in=d_in, min_gap=3, max_gap=6, distractor_amp=distractor_amp
    )
    b0 = 1 if float(cues[0][0].item()) > 0 else 0
    b1 = 1 if float(cues[1][0].item()) > 0 else 0
    b2 = 1 if float(cues[2][0].item()) > 0 else 0
    code = (b0 << 2) | (b1 << 1) | b2
    tgt = torch.tensor([int(rule["truth_table"][code])], dtype=torch.long)
    return seq, tgt, t_dec


class BackpropLDHColumn(nn.Module):
    """Differentiable PyTorch BPTT implementation of LDH's exact multi-compartment column architecture."""
    def __init__(self, d_in=128, d_pyr=16, B=8, n_graded=2, units_per_col=20, w2_density=0.50, d_out=2):
        super().__init__()
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.units_per_col = units_per_col
        self.d2 = d_pyr * units_per_col

        W1 = torch.randn(d_pyr, B, d_in)
        W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)
        self.W1 = nn.Parameter(W1)
        self.theta_v = nn.Parameter(torch.full((d_pyr, 1), 0.64))
        self.register_buffer("cable_offset", torch.linspace(0.18, -0.18, B).view(1, 1, B))
        C_trunk = build_oblique_trunk_morphology(B=B, device="cpu")
        self.register_buffer("C_trunk", C_trunk)
        self.K = C_trunk.shape[0]
        self.col_feat_dim = 2 * (B + self.K)

        mask = (torch.rand(d_pyr, units_per_col, self.col_feat_dim) < w2_density).float()
        self.register_buffer("W2_mask", mask)
        fan_in = w2_density * self.col_feat_dim
        self.W2 = nn.Parameter(torch.randn(d_pyr, units_per_col, self.col_feat_dim) * (1.0 / math.sqrt(fan_in)))
        self.b2 = nn.Parameter(torch.zeros(self.d2))
        self.W3 = nn.Parameter(torch.randn(d_out, self.d2) * (0.25 / math.sqrt(self.d2)))
        self.b3 = nn.Parameter(torch.zeros(d_out))
        self.critic = nn.Linear(self.d2, 1)

    def forward_at_tdec(self, seq_pad, t_decs):
        # seq_pad: [T_max, Bs, d_in] -> precompute W1 linear projection across all T_max steps in one BLAS call
        T_max, Bs, _ = seq_pad.shape
        m_bin = seq_pad.new_zeros(Bs, self.d_pyr, self.n_bin)
        m_gr = seq_pad.new_zeros(Bs, self.d_pyr, self.n_graded)
        W1_flat = self.W1.view(self.d_pyr * self.B, self.d_in)
        th = self.theta_v.unsqueeze(0)  # [1, d_pyr, 1]
        c_off = self.cable_offset[:, :, :self.n_bin]

        u_all = F.linear(seq_pad, W1_flat).view(T_max, Bs, self.d_pyr, self.B)
        v_all = F.relu(u_all)
        d_all = torch.tanh(0.85 * v_all)

        m_at_dec = seq_pad.new_zeros(Bs, self.d_pyr, self.B)
        for t in range(T_max):
            v = v_all[t]
            d = d_all[t]
            v_bin = v[:, :, :self.n_bin]
            surprise_open = torch.sigmoid(-4.0 + 15.0 * F.relu(v_bin - th) - 8.0 * m_bin)
            avail = -4.5 * m_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * th)) + c_off - 0.75
            g_bin = surprise_open * torch.sigmoid(3.5 * avail) * torch.clamp(F.softmax(12.0 * avail, dim=-1) * 1.05, 0.0, 1.0)
            m_bin = (1.0 - g_bin) * (0.9985 * m_bin) + g_bin * d[:, :, :self.n_bin]

            v_gr = v[:, :, self.n_bin:]
            gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(0.9985 * m_gr + 0.22 * gr_drive, 0.0, 1.8)

            hit = (t_decs == t)
            if hit.any():
                m_cur = torch.cat([m_bin, m_gr], dim=-1)
                m_at_dec = torch.where(hit.view(Bs, 1, 1), m_cur, m_at_dec)

        m_clean = torch.cat([
            torch.tanh(2.5 * m_at_dec[:, :, :self.n_bin]),
            torch.tanh(0.80 * m_at_dec[:, :, self.n_bin:]),
        ], dim=-1)
        h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, self.C_trunk.T) - 1.35))
        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)
        W2_eff = self.W2 * self.W2_mask
        vb2 = torch.einsum("puc,bpc->bpu", W2_eff, col_feats).reshape(Bs, self.d2) + self.b2
        e2 = torch.sigmoid(2.2 * vb2)
        e2_col = e2.view(Bs, self.d_pyr, self.units_per_col)
        e2_c = (e2_col - e2_col.mean(dim=-1, keepdim=True)).reshape(Bs, self.d2)
        logits = F.linear(e2_c, self.W3, self.b3)
        val = self.critic(e2_c).squeeze(-1)
        return logits, val


class BRCColumn(nn.Module):
    """Vecoven et al. (2021) Bistable Recurrent Cell (PLOS ONE) column matched in parameter count."""
    def __init__(self, d_in=128, d_hid=64, d_out=2):
        super().__init__()
        self.d_hid = d_hid
        self.U_c = nn.Linear(d_in, d_hid)
        self.U_a = nn.Linear(d_in, d_hid)
        self.U_h = nn.Linear(d_in, d_hid)
        self.w_c = nn.Parameter(torch.zeros(d_hid))
        self.w_a = nn.Parameter(torch.zeros(d_hid))
        self.fc1 = nn.Linear(d_hid, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)
        self.critic = nn.Linear(d_hid, 1)

    def forward_at_tdec(self, seq_pad, t_decs):
        T_max, Bs, _ = seq_pad.shape
        h = seq_pad.new_zeros(Bs, self.d_hid)
        h_at_dec = seq_pad.new_zeros(Bs, self.d_hid)
        uc_all = self.U_c(seq_pad)
        ua_all = self.U_a(seq_pad)
        uh_all = self.U_h(seq_pad)
        for t in range(T_max):
            c_t = torch.sigmoid(uc_all[t] + self.w_c * h)
            a_t = 1.0 + torch.tanh(ua_all[t] + self.w_a * h)
            h = c_t * h + (1.0 - c_t) * torch.tanh(uh_all[t] + a_t * h)
            hit = (t_decs == t)
            if hit.any():
                h_at_dec = torch.where(hit.view(Bs, 1), h, h_at_dec)
        z = F.gelu(self.fc1(h_at_dec))
        return self.fc2(z), self.critic(z).squeeze(-1)


class GenericRoutedColumnNet(FastRoutedGRUHypercolumns):
    """Identical v3.3 router + write protection, pluggable column architecture (gru / bp_ldh / brc)."""
    def __init__(self, d_in=128, n_hyper=38, arch="gru", d_hid=48, lr=5e-3, signal="ppo", col_batch=16, n_passes=1, seed=0):
        self.arch = arch
        self.n_passes = int(n_passes)
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
        self.r_ema = np.zeros(n_hyper, dtype=np.float32)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            if self.arch == "bp_ldh":
                c = BackpropLDHColumn(self.d_in)
            elif self.arch == "brc":
                c = BRCColumn(self.d_in, self.d_hid, 2)
            else:
                c = BatchedGRUColumn(self.d_in, self.d_hid, 2)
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

    def train_ep_fn(self, gen_fn, rules, n_eps):
        for _ in range(n_eps):
            seq, tgt, td = gen_fn(1, rules, d_in=self.d_in, distractor_amp=2.65)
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

    def eval_ep_fn(self, gen_fn, rules, n_eval=800):
        corr = 0
        with torch.no_grad():
            for _ in range(n_eval):
                seq, tgt, td = gen_fn(1, rules, d_in=self.d_in, distractor_amp=2.65)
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

    def train_and_eval_checkpoints(self, gen_fn, rules, mults, n_eval=800):
        ck_eps = {4800 * m: f"{m}x" for m in sorted(mults)}
        max_ep = max(ck_eps.keys())
        out = {}
        for ep in range(1, max_ep + 1):
            seq, tgt, td = gen_fn(1, rules, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = self._route(cues, train=True)
            if routed:
                h_home = self._home_column(cues, h_a)
                if h_home == h_a:
                    self._bufs[h_a].append((sq, td, int(tgt[0].item())))
                    self.ep_count[h_a] += 1
                    self._update_router(cues, h_home)
                    if len(self._bufs[h_a]) >= self.col_batch:
                        self._flush_col(h_a)
                else:
                    self._update_router(cues, h_home)
            if ep in ck_eps:
                for h_i in range(self.H):
                    if self._bufs[h_i]:
                        self._flush_col(h_i)
                out[ck_eps[ep]] = round(self.eval_ep_fn(gen_fn, rules, n_eval=n_eval), 2)
        return out


def worker_generic_ck(args):
    tag, task_kind, arch, mults, sig, h, lr, B, npa, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    base_rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    if task_kind == "randmap":
        rules = attach_random_balanced_maps(base_rules, seed)
        gen_fn = generate_random_map_128d_episode
    else:
        rules = base_rules
        gen_fn = generate_multirule_128d_episode
    m = GenericRoutedColumnNet(128, 38, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    curve = m.train_and_eval_checkpoints(gen_fn, rules, mults, n_eval=n_eval)
    return {"tag": tag, "seed": seed, "curve": curve, "wall_s": round(time.time() - t0, 1)}


def worker_randmap_ldh(seed):
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = attach_random_balanced_maps(make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed), seed)
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        w2_density=0.50, r_rank=3, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    cks = {4800: "1x", 9600: "2x", 19200: "4x", 76800: "16x"}
    res = {}
    for ep in range(1, 76801):
        seq, tgt, td = generate_random_map_128d_episode(1, rules)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in cks:
            c = 0.0
            for _ in range(800):
                es, et, ed = generate_random_map_128d_episode(1, rules)
                c += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
            res[cks[ep]] = round(100.0 * c / 800, 2)
    return {"seed": seed, "curve": res, "wall_s": round(time.time() - t0, 1)}


def worker_randmap_lin(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rules = attach_random_balanced_maps(make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed), seed)
    clf = SubspaceLinearColumns(128, n_hyper=38, r_rank=3, lr=0.20, wd=0.002, seed=seed)
    for _ in range(4800):
        seq, tgt, td = generate_random_map_128d_episode(1, rules)
        clf.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
    c = 0.0
    for _ in range(800):
        es, et, ed = generate_random_map_128d_episode(1, rules)
        c += clf.run_episode(es[:, 0], int(et[0].item()), ed, train=False)
    return {"seed": seed, "1x": round(100.0 * c / 800, 2)}


def worker_generic(args):
    tag, task_kind, arch, mult, sig, h, lr, B, npa, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    base_rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    if task_kind == "randmap":
        rules = attach_random_balanced_maps(base_rules, seed)
        gen_fn = generate_random_map_128d_episode
    else:
        rules = base_rules
        gen_fn = generate_multirule_128d_episode
    m = GenericRoutedColumnNet(128, 38, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    m.train_ep_fn(gen_fn, rules, 4800 * mult)
    acc = m.eval_ep_fn(gen_fn, rules, n_eval=n_eval)
    return {"tag": tag, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def apply_holm(paired_map):
    pt_h = holm_bonferroni({k: v["p_paired_t"] for k, v in paired_map.items()})
    sf_h = holm_bonferroni({k: v["p_signflip"] for k, v in paired_map.items()})
    for k in paired_map:
        paired_map[k]["p_t_holm"] = pt_h[k]
        paired_map[k]["p_sf_holm"] = sf_h[k]


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(11001, 11011))
    print("=" * 116, flush=True)
    print("REVISION SUITE 3: RANDOM-MAP 8-RULE (LDH vs GRU vs LINEAR) + BACKPROP-LDH + VECOVEN BRC (n=10 BLIND)", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        # ---- PART A: 8-Rule Random Balanced Maps ----
        print("\n[Part A1] LDH H=38 (1x,2x,4x,16x) and Routed Linear (1x) on 8-Rule Random Balanced Maps (n=10)...", flush=True)
        rm_ldh_res = list(ex.map(worker_randmap_ldh, blind_seeds))
        rm_lin_res = list(ex.map(worker_randmap_lin, blind_seeds))
        rm_ldh_sum = {k: summarize_exact_t([r["curve"][k] for r in sorted(rm_ldh_res, key=lambda x: x["seed"])]) for k in ["1x", "2x", "4x", "16x"]}
        rm_lin_sum = summarize_exact_t([r["1x"] for r in sorted(rm_lin_res, key=lambda x: x["seed"])])
        for k in ["1x", "2x", "4x", "16x"]:
            st = rm_ldh_sum[k]
            print(f"  RandMap LDH {k:3s}: {st['mean']:6.2f}% CI [{st['t_ci95'][0]:.2f}, {st['t_ci95'][1]:.2f}] (min={st['min']:.2f}%)", flush=True)
        print(f"  RandMap Lin 1x : {rm_lin_sum['mean']:6.2f}% CI [{rm_lin_sum['t_ci95'][0]:.2f}, {rm_lin_sum['t_ci95'][1]:.2f}]", flush=True)

        # Tune Routed GRU on Random-Map 8-Rule at 1x
        rm_tune_grid = [
            (f"rm_gru_ppo1_lr{lr}_B{B}", "randmap", "gru", 1, "ppo", 48, lr, B, 2)
            for lr in [0.003, 0.006, 0.01] for B in [8, 16]
        ] + [
            (f"rm_gru_ppo4_lr{lr}_B{B}", "randmap", "gru", 1, "ppo", 48, lr, B, 4)
            for lr in [0.003, 0.006, 0.01] for B in [8, 16]
        ] + [
            (f"rm_gru_ce1_lr{lr}_B{B}", "randmap", "gru", 1, "ce", 48, lr, B, 1)
            for lr in [0.003, 0.01, 0.02] for B in [4, 8, 16]
        ] + [
            (f"rm_gru_ce4_lr{lr}_B{B}", "randmap", "gru", 1, "ce", 48, lr, B, 4)
            for lr in [0.003, 0.006, 0.01] for B in [8, 16]
        ]
        print(f"\n[Part A2] Tuning Routed GRU on Random-Map 8-Rule ({len(rm_tune_grid)} configs x 3 seeds)...", flush=True)
        rm_tres = list(ex.map(worker_generic, [(*c, s, 400) for c in rm_tune_grid for s in tune_seeds]))

        def pick(grid, tres_list, prefix):
            sub = [c for c in grid if c[0].startswith(prefix)]
            best_c, best_m = None, -1.0
            for c in sub:
                mu = float(np.mean([r["acc"] for r in tres_list if r["tag"] == c[0]]))
                if mu > best_m:
                    best_m, best_c = mu, c
            print(f"  [TUNE {prefix:14s}] {best_c[0]:28s} -> {best_m:6.2f}%", flush=True)
            return best_c

        w_rm_ppo1 = pick(rm_tune_grid, rm_tres, "rm_gru_ppo1")
        w_rm_ppo4 = pick(rm_tune_grid, rm_tres, "rm_gru_ppo4")
        w_rm_ce1  = pick(rm_tune_grid, rm_tres, "rm_gru_ce1")
        w_rm_ce4  = pick(rm_tune_grid, rm_tres, "rm_gru_ce4")

        # Continuous checkpointed 1x -> 4x -> 16x blind runs (40 jobs instead of 120)
        rm_ck_jobs = []
        rm_base_arms = [("ppo_online", w_rm_ppo1), ("ppo_replay4", w_rm_ppo4), ("ce_1pass", w_rm_ce1), ("ce_4pass", w_rm_ce4)]
        for name, wc in rm_base_arms:
            for s in blind_seeds:
                rm_ck_jobs.append((f"rm_gru_{name}", "randmap", "gru", [1, 4, 16], wc[4], wc[5], wc[6], wc[7], wc[8], s, 800))
        print(f"\n[Part A3] Blind checkpointed eval of Routed GRU on Random-Map 8-Rule (1x/4x/16x; {len(rm_ck_jobs)} jobs)...", flush=True)
        rm_bres = list(ex.map(worker_generic_ck, rm_ck_jobs))
        rm_gru_sum, rm_paired_1x = {}, {}
        ldh_rm_1x = [r["curve"]["1x"] for r in sorted(rm_ldh_res, key=lambda x: x["seed"])]
        for name, _ in rm_base_arms:
            rr = sorted([x for x in rm_bres if x["tag"] == f"rm_gru_{name}"], key=lambda x: x["seed"])
            for mk in ["1x", "4x", "16x"]:
                tag = f"rm_gru_{name}_{mk}"
                vals = [r["curve"][mk] for r in rr]
                rm_gru_sum[tag] = summarize_exact_t(vals)
                rm_paired_1x[tag] = paired_tests(ldh_rm_1x, vals)
                st = rm_gru_sum[tag]
                print(f"  {tag:26s}: {st['mean']:6.2f}% CI [{st['t_ci95'][0]:.2f}, {st['t_ci95'][1]:.2f}] (min={st['min']:.2f}%)", flush=True)
        apply_holm(rm_paired_1x)

        # ---- PART B: Backprop-Trained LDH Architecture (BP-LDH) on 128D 8-Rule XOR ----
        bp_grid = [
            (f"bpldh_ppo4_lr{lr}_B{B}", "xor", "bp_ldh", 4, "ppo", 0, lr, B, 4)
            for lr in [0.003, 0.008, 0.02] for B in [16, 32]
        ] + [
            (f"bpldh_ce4_lr{lr}_B{B}", "xor", "bp_ldh", 4, "ce", 0, lr, B, 4)
            for lr in [0.003, 0.008, 0.02] for B in [16, 32]
        ] + [
            (f"bpldh_rf1_lr{lr}_B{B}", "xor", "bp_ldh", 4, "reinforce", 0, lr, B, 1)
            for lr in [0.005, 0.015] for B in [4, 16]
        ]
        print(f"\n[Part B1] Tuning Backprop-LDH architecture on 128D 8-Rule XOR at 4x ({len(bp_grid)} configs x 3 seeds)...", flush=True)
        bp_tres = list(ex.map(worker_generic, [(*c, s, 400) for c in bp_grid for s in tune_seeds]))
        w_bp_ppo4 = pick(bp_grid, bp_tres, "bpldh_ppo4")
        w_bp_ce4  = pick(bp_grid, bp_tres, "bpldh_ce4")
        w_bp_rf1  = pick(bp_grid, bp_tres, "bpldh_rf1")

        bp_ck_jobs = []
        bp_base_arms = [("ppo_replay4", w_bp_ppo4), ("ce_4pass", w_bp_ce4), ("rf_online", w_bp_rf1)]
        for name, wc in bp_base_arms:
            for s in blind_seeds:
                bp_ck_jobs.append((f"bpldh_{name}", "xor", "bp_ldh", [1, 4, 16], wc[4], 0, wc[6], wc[7], wc[8], s, 800))
        print(f"\n[Part B2] Blind checkpointed eval of Backprop-LDH on 128D 8-Rule XOR (1x/4x/16x; {len(bp_ck_jobs)} jobs)...", flush=True)
        bp_bres = list(ex.map(worker_generic_ck, bp_ck_jobs))

        # ---- PART C: Vecoven et al. (2021) Bistable Recurrent Cell (Routed BRC) on 128D 8-Rule XOR ----
        brc_grid = [
            (f"brc_ppo4_lr{lr}_B{B}", "xor", "brc", 4, "ppo", 64, lr, B, 4)
            for lr in [0.003, 0.008, 0.015] for B in [16, 32]
        ] + [
            (f"brc_ce4_lr{lr}_B{B}", "xor", "brc", 4, "ce", 64, lr, B, 4)
            for lr in [0.003, 0.008, 0.015] for B in [16, 32]
        ]
        print(f"\n[Part C1] Tuning Routed BRC (Vecoven 2021) on 128D 8-Rule XOR at 4x ({len(brc_grid)} configs x 3 seeds)...", flush=True)
        brc_tres = list(ex.map(worker_generic, [(*c, s, 400) for c in brc_grid for s in tune_seeds]))
        w_brc_ppo4 = pick(brc_grid, brc_tres, "brc_ppo4")
        w_brc_ce4  = pick(brc_grid, brc_tres, "brc_ce4")

        brc_ck_jobs = []
        brc_base_arms = [("ppo_replay4", w_brc_ppo4), ("ce_4pass", w_brc_ce4)]
        for name, wc in brc_base_arms:
            for s in blind_seeds:
                brc_ck_jobs.append((f"brc_{name}", "xor", "brc", [1, 4, 16], wc[4], 64, wc[6], wc[7], wc[8], s, 800))
        print(f"\n[Part C2] Blind checkpointed eval of Routed BRC on 128D 8-Rule XOR (1x/4x/16x; {len(brc_ck_jobs)} jobs)...", flush=True)
        brc_bres = list(ex.map(worker_generic_ck, brc_ck_jobs))

    s2 = json.loads((ROOT / "results" / "v33_8rule_and_gru_sweep_blind11001.json").read_text(encoding="utf-8"))
    v33_xor_1x = s2["v33_H38_curve"]["4800"]["per_unit"]

    bp_sum, bp_paired = {}, {}
    for name, _ in bp_base_arms:
        rr = sorted([x for x in bp_bres if x["tag"] == f"bpldh_{name}"], key=lambda x: x["seed"])
        for mk in ["1x", "4x", "16x"]:
            tag = f"bpldh_{name}_{mk}"
            vals = [r["curve"][mk] for r in rr]
            bp_sum[tag] = summarize_exact_t(vals)
            bp_paired[tag] = paired_tests(v33_xor_1x, vals)
            st = bp_sum[tag]
            print(f"  {tag:26s}: {st['mean']:6.2f}% CI [{st['t_ci95'][0]:.2f}, {st['t_ci95'][1]:.2f}] (min={st['min']:.2f}%)", flush=True)
    apply_holm(bp_paired)

    brc_sum, brc_paired = {}, {}
    for name, _ in brc_base_arms:
        rr = sorted([x for x in brc_bres if x["tag"] == f"brc_{name}"], key=lambda x: x["seed"])
        for mk in ["1x", "4x", "16x"]:
            tag = f"brc_{name}_{mk}"
            vals = [r["curve"][mk] for r in rr]
            brc_sum[tag] = summarize_exact_t(vals)
            brc_paired[tag] = paired_tests(v33_xor_1x, vals)
            st = brc_sum[tag]
            print(f"  {tag:26s}: {st['mean']:6.2f}% CI [{st['t_ci95'][0]:.2f}, {st['t_ci95'][1]:.2f}] (min={st['min']:.2f}%)", flush=True)
    apply_holm(brc_paired)

    out = {
        "blind_seeds": blind_seeds,
        "part_a_randmap_8rule": {
            "ldh_curve": rm_ldh_sum,
            "routed_linear_1x": rm_lin_sum,
            "selected_gru": {"ppo1": w_rm_ppo1[0], "ppo4": w_rm_ppo4[0], "ce1": w_rm_ce1[0], "ce4": w_rm_ce4[0]},
            "gru_sweep": rm_gru_sum,
            "paired_vs_ldh_1x": rm_paired_1x,
        },
        "part_b_backprop_ldh_xor": {
            "selected": {"ppo4": w_bp_ppo4[0], "ce4": w_bp_ce4[0], "rf1": w_bp_rf1[0]},
            "results": bp_sum,
            "paired_vs_ldh_1x": bp_paired,
        },
        "part_c_routed_brc_xor": {
            "selected": {"ppo4": w_brc_ppo4[0], "ce4": w_brc_ce4[0]},
            "results": brc_sum,
            "paired_vs_ldh_1x": brc_paired,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite3_randmap_bpldh_brc_blind11001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
