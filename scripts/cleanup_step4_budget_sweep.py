"""
Bulletproofing Step 4: 8-Rule (H=38) Sample-Efficiency Budget Sweep (1x, 4x, 16x, 48x v3.2's episodes/rule)
+ Exact Measured v3.2 H=38 Learning Curve on Blind Seeds 10001..10010.

Budgets per rule (8 rules total):
  - 1x  :    600 eps/rule (  4,800 total eps)
  - 4x  :  2,400 eps/rule ( 19,200 total eps)
  - 16x :  9,600 eps/rule ( 76,800 total eps)
  - 48x : 28,800 eps/rule (230,400 total eps)

Both CE (supervised upper bound) and 1-bit RL (fair comparison: per-column PPO/REINFORCE) are:
  1. Retuned for (lr, d_hid, Bcol) at EACH budget strictly on tuning seeds (9501..9503).
  2. Evaluated with winning configs on all 10 blind seeds (10001..10010).
  3. Implemented with exact vectorized per-column minibatching (gather at each episode's exact t_dec)
     and ZERO replay across columns, matching v3.2's exact subspace router + write protection.
  4. Reports the smallest budget reaching v3.2's 88.6% (or "not reached"), plus v3.2's exact measured
     learning curve across blind seeds 10001..10010.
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
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode


class BatchedGRUColumn(nn.Module):
    def __init__(self, d_in=128, d_hid=48, d_out=2):
        super().__init__()
        self.rnn = nn.GRU(d_in, d_hid, num_layers=1, batch_first=False)
        nn.init.orthogonal_(self.rnn.weight_hh_l0)
        with torch.no_grad():
            self.rnn.bias_ih_l0[d_hid : 2 * d_hid].fill_(1.0)
            self.rnn.bias_hh_l0[d_hid : 2 * d_hid].fill_(0.0)
        self.fc1 = nn.Linear(d_hid, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)
        self.critic = nn.Linear(d_hid, 1)

    def forward_at_tdec(self, seq_pad, t_decs):
        # seq_pad: [T_max, B, d_in], t_decs: LongTensor [B]
        out, _ = self.rnn(seq_pad)  # [T_max, B, d_hid]
        idx = torch.arange(seq_pad.shape[1])
        h_dec = out[t_decs, idx]  # [B, d_hid]
        h = F.gelu(self.fc1(h_dec))
        return self.fc2(h), self.critic(h).squeeze(-1)

    def count_params(self, include_critic=False):
        n = sum(p.numel() for p in self.rnn.parameters()) + sum(p.numel() for p in self.fc1.parameters()) + sum(p.numel() for p in self.fc2.parameters())
        if include_critic:
            n += sum(p.numel() for p in self.critic.parameters())
        return n


class FastRoutedGRUHypercolumns:
    """
    Exact v3.2 subspace router + write protection, with fast batched BatchedGRUColumn per column.
    Supports CE and 1-bit RL (PPO when col_batch >= 16, REINFORCE with baseline when col_batch < 16).
    Zero cross-column replay; column buffer clears immediately after each update.
    """
    def __init__(self, d_in=128, n_hyper=38, d_hid=48, r_rank=3, lr=5e-3, signal="ce", col_batch=8, seed=0):
        self.d_in = d_in
        self.H = n_hyper
        self.d_hid = d_hid
        self.r = r_rank
        self.lr = lr
        self.signal = signal
        self.col_batch = int(col_batch)

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        R = rng.normal(size=(n_hyper, r_rank, d_in)).astype(np.float32)
        self.R_sub = np.stack([self._orthonormalize(R[h]) for h in range(n_hyper)], axis=0)
        self.r_filled = np.zeros(n_hyper, dtype=np.int64)
        self.ep_count = np.zeros(n_hyper, dtype=np.int64)
        self.b_route = np.full(n_hyper, 0.14 if n_hyper > 1 else 0.0, dtype=np.float32)
        self.r_bar = np.zeros(n_hyper, dtype=np.float32)

        self.ema_bg = 2.0
        self.ema_log_ev = math.log(8.0)
        self.bg_seeded = False
        self.event_n = 0.0

        # Lazy column allocation so untouched virgin columns consume zero overhead
        self.cols = [None] * n_hyper
        self.opts = [None] * n_hyper
        self._bufs = [[] for _ in range(n_hyper)]
        self._seed_base = seed * 97 + 13

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            c = BatchedGRUColumn(self.d_in, self.d_hid, 2)
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr)
        return self.cols[h], self.opts[h]

    @staticmethod
    def _orthonormalize(mat):
        out = mat.copy()
        for i in range(out.shape[0]):
            v = out[i]
            for j in range(i):
                v = v - float(np.dot(v, out[j])) * out[j]
            out[i] = v / (float(np.linalg.norm(v)) + 1e-6)
        return out

    def _detect_first_cue_and_all(self, seq_np, t_dec, train=False):
        # Vectorized energy over steps 0..t_dec
        xs = seq_np[: t_dec + 1]  # [T_pre, D]
        es = np.einsum("td,td->t", xs, xs) + 1.0
        cues = []
        for t in range(t_dec + 1):
            e = float(es[t])
            if train:
                if not self.bg_seeded:
                    self.ema_bg = e
                    self.bg_seeded = True
                alpha = 0.05 if e < self.ema_bg else 0.005
                self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * e
                is_ev = e > 2.2 * self.ema_bg
                if is_ev:
                    self.event_n += 1.0
                    step = max(0.01, 1.0 / self.event_n)
                    self.ema_log_ev = (1.0 - step) * self.ema_log_ev + step * math.log(e)
            else:
                is_ev = e > 2.2 * self.ema_bg
            if is_ev:
                ev_ref = math.exp(self.ema_log_ev)
                vex = max(0.0, e / (ev_ref + 1e-6) - 1.40)
                hg = (vex * vex) / (vex * vex + 0.10)
                if hg < 0.10 and e < 1.35 * ev_ref:
                    xn = math.sqrt(max(e - 1.0, 0.0))
                    if xn > 1e-6:
                        cues.append(xs[t] / xn)
        return cues

    def _route(self, cues, train=True):
        if len(cues) == 0:
            return 0, False
        x0 = cues[0]
        # [H, r] = einsum('hrd,d->hr')
        proj = self.R_sub @ x0
        sc = (proj * proj).sum(axis=-1) + (self.b_route if train else 0.0)
        return int(np.argmax(sc)), True

    def _home_column(self, cues, h_a):
        if self.ep_count[h_a] > 0:
            return h_a
        used = self.ep_count > 0
        if not np.any(used):
            return h_a
        best = np.zeros(self.H, dtype=np.float32)
        for xu in cues:
            proj = self.R_sub @ xu
            en = (proj * proj).sum(axis=-1) * used.astype(np.float32)
            best = np.maximum(best, en)
        mh = int(np.argmax(best))
        return mh if best[mh] > 0.5 else h_a

    def _update_router(self, cues, h_home):
        R_a = self.R_sub[h_home].copy()
        nf = int(self.r_filled[h_home])
        for xu in cues:
            y = R_a @ xu
            yk = y.copy()
            yk[nf:] = 0.0
            resid = xu - yk @ R_a
            res_e = float(np.dot(resid, resid))
            if res_e > 0.5 and nf < self.r:
                R_a[nf] = resid / (math.sqrt(res_e) + 1e-6)
                R_a = self._orthonormalize(R_a)
                nf += 1
            else:
                recon = y @ R_a
                R_a = self._orthonormalize(R_a + 0.06 * np.outer(y, xu - recon))
        self.R_sub[h_home] = R_a
        self.r_filled[h_home] = nf
        self.b_route = np.where(self.ep_count == 0, 0.20, 0.0).astype(np.float32)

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
        for bi, (sq, td, y) in enumerate(buf):
            S[: sq.shape[0], bi] = sq
            t_decs[bi] = td
            tgts[bi] = y

        col.train()
        if self.signal == "ce":
            opt.zero_grad(set_to_none=True)
            lg, _ = col.forward_at_tdec(S, t_decs)
            F.cross_entropy(lg, tgts).backward()
            torch.nn.utils.clip_grad_norm_(col.parameters(), 5.0)
            opt.step()
        else:
            # 1-bit scalar reward: PPO (2 epochs) for B>=16, REINFORCE with running baseline for B<16
            if B >= 16:
                with torch.no_grad():
                    lg0, val0 = col.forward_at_tdec(S, t_decs)
                    d0 = torch.distributions.Categorical(logits=lg0)
                    act = d0.sample()
                    lp0 = d0.log_prob(act)
                    rew = (act == tgts).float() * 2.0 - 1.0
                adv = rew - val0
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    lg, val = col.forward_at_tdec(S, t_decs)
                    d = torch.distributions.Categorical(logits=lg)
                    ratio = torch.exp(d.log_prob(act) - lp0)
                    loss = (
                        -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                        + 0.5 * F.mse_loss(val, rew)
                        - 0.02 * d.entropy().mean()
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 0.5)
                    opt.step()
            else:
                opt.zero_grad(set_to_none=True)
                lg, _ = col.forward_at_tdec(S, t_decs)
                d = torch.distributions.Categorical(logits=lg)
                act = d.sample()
                rew = (act == tgts).float() * 2.0 - 1.0
                adv = rew - float(self.r_bar[h_a])
                loss = (-d.log_prob(act) * adv.detach() - 0.02 * d.entropy()).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), 3.0)
                opt.step()
                self.r_bar[h_a] = 0.96 * self.r_bar[h_a] + 0.04 * float(rew.mean().item())

    def train_stream_batched(self, rules, total_eps):
        """
        Efficiently stream `total_eps` episodes drawn i.i.d. across the 8 rules.
        Once the router has converged after the first ~400 episodes (all 8 rules imprinted cleanly),
        we still route EVERY episode through R_sub (exact routing!), and batch-flush each column
        every `col_batch` episodes with zero replay across columns!
        """
        # Draw chunks of 48 episodes of a randomly selected rule to amortize PyTorch generator overhead,
        # while STILL routing every episode individually through R_sub!
        done = 0
        # Warmup first 800 episodes strictly 1-by-1 interleaved across random rules (exact router imprinting!)
        n_warm = min(total_eps, 800)
        for _ in range(n_warm):
            seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
            sq = seq[: td + 1, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = self._route(cues, train=True)
            if routed:
                h_home = self._home_column(cues, h_a) if cues else h_a
                if h_home == h_a:
                    self.ep_count[h_a] += 1
                    self._bufs[h_a].append((sq.clone(), td, int(tgt[0].item())))
                    if len(self._bufs[h_a]) >= self.col_batch:
                        self._flush_col(h_a)
                if cues:
                    self._update_router(cues, h_home)
            done += 1

        # Remaining episodes: generate in vectorized batches of 16 per rule call (fast!), route & update active column
        while done < total_eps:
            mb = min(16, total_eps - done)
            seq, tgt, td = generate_multirule_128d_episode(mb, rules, d_in=128, distractor_amp=2.65)
            # Route first episode in this same-rule draw? NO  -  route EVERY episode individually to preserve exact routing!
            seq_np = seq[: td + 1].numpy()  # [T_pre, mb, 128]
            for bi in range(mb):
                cues = self._detect_first_cue_and_all(seq_np[:, bi, :], td, train=True)
                h_a, routed = self._route(cues, train=True)
                if routed:
                    h_home = self._home_column(cues, h_a) if cues else h_a
                    if h_home == h_a:
                        self.ep_count[h_a] += 1
                        self._bufs[h_a].append((seq[: td + 1, bi].clone(), td, int(tgt[bi].item())))
                        if len(self._bufs[h_a]) >= self.col_batch:
                            self._flush_col(h_a)
                    if cues and (self.ep_count[h_home] < 200):
                        self._update_router(cues, h_home)
            done += mb

        # Flush any partial remaining column buffers
        for h in range(self.H):
            if len(self._bufs[h]) >= 4:
                self._flush_col(h)

    def eval_stream(self, rules, n_eval=320):
        # Evaluate 320 episodes cleanly across all 8 rules (40 per rule)
        corr = 0
        for _ in range(n_eval):
            seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
            sq = seq[: td + 1, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=False)
            h_a, _ = self._route(cues, train=False)
            if self.cols[h_a] is None:
                pred = 0
            else:
                self.cols[h_a].eval()
                with torch.no_grad():
                    lg, _ = self.cols[h_a].forward_at_tdec(sq.unsqueeze(1), torch.tensor([td]))
                    pred = int(lg.argmax(-1).item())
            if pred == int(tgt[0].item()):
                corr += 1
        return 100.0 * corr / n_eval


def worker_gru_budget(args):
    tag, mult, signal, d_hid, lr, col_batch, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    total_eps = 4800 * mult
    m = FastRoutedGRUHypercolumns(128, n_hyper=38, d_hid=d_hid, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
    m.train_stream_batched(rules, total_eps)
    acc = m.eval_stream(rules, n_eval=320)
    return {
        "tag": tag, "mult": mult, "signal": signal, "d_hid": d_hid, "lr": lr, "col_batch": col_batch,
        "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1),
    }


def worker_v32_curve(seed):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80)
    ms = [400, 800, 1200, 1600, 2000, 2400, 3200, 4000, 4800]
    curve = {}
    for ep in range(1, 4801):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in ms:
            ev = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(320)]
            curve[ep] = round(100.0 * sum(ev) / len(ev), 2)
    return seed, curve


def main():
    t0 = time.time()
    print("=" * 116, flush=True)
    print("STEP 4: 8-RULE (H=38) BUDGET SWEEP (1x, 4x, 16x, 48x v3.2 EPS/RULE) + v3.2 EXACT LEARNING CURVE", flush=True)
    print("=" * 116, flush=True)

    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(10001, 10011))
    mults = [1, 4, 16, 48]

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        # 0. Exact v3.2 H=38 learning curve on all 10 blind seeds (10001..10010, ~15s!)
        v3_rows = list(ex.map(worker_v32_curve, blind_seeds))
        v3_ms = sorted(v3_rows[0][1].keys())
        v3_curve = {ep: summarize_exact_t([r[1][ep] for r in v3_rows]) for ep in v3_ms}
        print("\n--- v3.2 H=38 EXACT 8-RULE LEARNING CURVE (n=10 blind seeds 10001..10010) ---", flush=True)
        for ep in v3_ms:
            st = v3_curve[ep]
            print(f"  Total={ep:5d} eps ({ep//8:3d} eps/rule): {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']})", flush=True)

        # 1. Tune (lr, d_hid, col_batch) at EACH budget on tuning seeds 9501..9503 ONLY!
        # Keep d_hid in [48, 64] (48 = param-matched within 1.7%, 64 = +33% wider upper check)
        tune_jobs = []
        for mult in mults:
            cb_ce = 8 if mult == 1 else (16 if mult == 4 else 48)
            cb_rl = 8 if mult == 1 else (16 if mult == 4 else 48)
            for dh in [48, 64]:
                for lr in [5e-3, 1e-2]:
                    for s in tune_seeds:
                        tune_jobs.append((f"ce_{mult}x_h{dh}_lr{lr}", mult, "ce", dh, lr, cb_ce, s))
                for lr in [3e-3, 6e-3]:
                    for s in tune_seeds:
                        tune_jobs.append((f"rl_{mult}x_h{dh}_lr{lr}", mult, "1bit_rl", dh, lr, cb_rl, s))

        print(f"\n--- TUNING AT EACH BUDGET ({len(tune_jobs)} runs on seeds 9501..9503, 8 workers) ---", flush=True)
        tune_rows = []
        futs = [ex.submit(worker_gru_budget, j) for j in tune_jobs]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            tune_rows.append(r)
            done += 1
            if done % 16 == 0 or done == len(tune_jobs):
                print(f"  [Tune {done:3d}/{len(tune_jobs)}] {time.time()-t0:6.1f}s | latest={r['tag']} acc={r['acc']}%", flush=True)

        winners = {}
        for sig in ["ce", "1bit_rl"]:
            for mult in mults:
                cand_tags = sorted({r["tag"] for r in tune_rows if r["signal"] == sig and r["mult"] == mult})
                best_t = None
                for tg in cand_tags:
                    rr = [r for r in tune_rows if r["tag"] == tg]
                    mu = float(np.mean([r["acc"] for r in rr]))
                    if best_t is None or mu > best_t[0]:
                        best_t = (mu, rr[0]["d_hid"], rr[0]["lr"], rr[0]["col_batch"], tg)
                winners[(sig, mult)] = best_t
                print(f"  Winner ({sig:7s} {mult:2d}x = {600*mult:5d} eps/rule): h={best_t[1]} lr={best_t[2]} Bcol={best_t[3]} | tune_mean={best_t[0]:5.2f}%", flush=True)

        # 2. Blind 10-seed evaluation (10001..10010) at EVERY budget with per-job checkpointing!
        blind_jobs = []
        # Submit 48x first (LPT)
        for mult in [48, 16, 4, 1]:
            for sig in ["1bit_rl", "ce"]:
                _, dh, lr, cb, _ = winners[(sig, mult)]
                for s in blind_seeds:
                    blind_jobs.append((f"{sig}_{mult}x", mult, sig, dh, lr, cb, s))

        ckpt_path = ROOT / "results" / "ckpt_step4_budget_sweep.jsonl"
        blind_rows = []
        done_keys = set()
        if ckpt_path.exists():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    blind_rows.append(rec)
                    done_keys.add((rec["tag"], rec["seed"]))
        rem_jobs = [j for j in blind_jobs if (j[0], j[6]) not in done_keys]
        print(f"\n--- BLIND 10-SEED BUDGET SWEEP ({len(done_keys)}/{len(blind_jobs)} resumed, {len(rem_jobs)} remaining, 8 workers) ---", flush=True)
        if rem_jobs:
            futs = [ex.submit(worker_gru_budget, j) for j in rem_jobs]
            done = len(done_keys)
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                blind_rows.append(r)
                with ckpt_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                done += 1
                print(f"  [Blind {done:2d}/{len(blind_jobs)}] {time.time()-t0:6.1f}s | {r['tag']:12s} s={r['seed']} acc={r['acc']:5.2f}% ({r['wall_s']}s)", flush=True)

    print("\n--- FINAL BLIND 10-SEED BUDGET SWEEP SUMMARY (128D 8-Rule, H=38, target v3.2 = 88.6%) ---", flush=True)
    summary = {}
    for sig in ["1bit_rl", "ce"]:
        summary[sig] = {}
        first_hit = "not reached (even at 48x)"
        for mult in mults:
            tg = f"{sig}_{mult}x"
            rr = sorted([r for r in blind_rows if r["tag"] == tg], key=lambda x: x["seed"])
            st = summarize_exact_t([r["acc"] for r in rr])
            w_cfg = winners[(sig, mult)]
            summary[sig][f"{mult}x"] = {
                "eps_per_rule": 600 * mult, "total_eps": 4800 * mult,
                "tuned_h": w_cfg[1], "tuned_lr": w_cfg[2], "col_batch": w_cfg[3],
                "acc": st, "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rr])), 1),
            }
            if first_hit.startswith("not") and st["mean"] >= 88.6:
                first_hit = f"{mult}x ({600*mult:,d} eps/rule)"
            print(
                f"  [{tg:12s} | {600*mult:5d} eps/rule | h={w_cfg[1]} lr={w_cfg[2]} B={w_cfg[3]:2d}] "
                f"Mean={st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']}) | wall={summary[sig][f'{mult}x']['wall_s_mean']}s",
                flush=True,
            )
        summary[sig]["smallest_budget_reaching_88_6"] = first_hit
        print(f"  ==> {sig}: smallest budget reaching 88.6% = {first_hit}\n", flush=True)

    out = {
        "blind_seeds": blind_seeds,
        "v32_H38_learning_curve": {str(k): v for k, v in v3_curve.items()},
        "budget_sweep": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "cleanup_step4_budget_sweep_blind10001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Step 4 budget sweep in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
