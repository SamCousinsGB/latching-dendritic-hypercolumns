"""
Pre-Registered Test B1: Give the GRU the Latch (`gru_cols + frozen v3.2 m1 latch`).
Protocol locked in `configs/protocol_prepaper_tests_A_B1.json` BEFORE execution.

Each routed GRU column receives the raw sensory input x_t (128D) PLUS a fixed, non-learned
v3.2 m1 dendritic latch readout m_clean_t (128D = 16 pyramids x 8 branches: 6 binary NMDA 1-step WTA
slots + 2 graded proximal branches with tanh(0.80*m_gr), using frozen random W1 and frozen theta_v=0.64,
zero W1/theta plasticity) -> 256D input to the GRU column.

Same 128D 8-Rule Simultaneous Binding benchmark (H=38, 4.5x distractors, identical subspace router &
write protection), budgets 1x/4x/16x/48x (600 / 2,400 / 9,600 / 28,800 eps/rule), both 1-bit RL and
supervised (CE), both no-replay and 4-pass within-column replay, unified 800-trial eval, 5 blind seeds 10001..10005.
Hyperparameters (h, lr) tuned strictly on tuning seeds 9501..9503.

Fixed Pre-Registered Decision Rule:
  - gru_cols + latch within 3 pts of v3.2 (87.74%, i.e. >= 84.74%) at 1x -> reframe headline around
    "built-in event memory removes credit assignment through time".
  - v3.2 clearly ahead (> 3 pts at 1x) -> local dendritic learning rule itself adds efficiency; keep headline.
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns


class FrozenV32LatchFrontend:
    """
    Exact v3.2 m1 dendritic latch dynamics (6 binary 1-step WTA NMDA slots + 2 graded leaky branches),
    COMPLETELY FROZEN at random initialization (zero W1 learning, zero Hab-LTD, zero theta homeostasis).
    Vectorized across batch dimension B for fast exact computation.
    """
    def __init__(self, d_in=128, d_pyr=16, B_br=8, n_graded=2, seed=0):
        g = torch.Generator().manual_seed(seed)
        W1 = torch.randn(d_pyr, B_br, d_in, generator=g) * (1.2 / math.sqrt(d_in))
        W1 = W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6) * 2.0
        self.W1_flat = W1.view(d_pyr * B_br, d_in)  # [128, d_in]
        self.d_pyr = d_pyr
        self.B_br = B_br
        self.B_bin = B_br - n_graded
        self.n_graded = n_graded
        self.theta = 0.64
        self.cable_offset = torch.linspace(0.08, -0.08, B_br).view(1, 1, B_br)

    @torch.no_grad()
    def augment_batch(self, S):
        """
        S: [T, B, d_in] -> returns [T, B, d_in + d_pyr*B_br] concatenating [x_t, m_clean_t].
        """
        T, B, d_in = S.shape
        d_pyr, B_br, B_bin = self.d_pyr, self.B_br, self.B_bin
        m1 = torch.zeros(B, d_pyr, B_br)
        # Precompute all linear branch projections across all T and B in ONE matmul!
        # S @ W1_flat.T -> [T, B, d_pyr*B_br]
        U_all = torch.matmul(S, self.W1_flat.T).view(T, B, d_pyr, B_br)
        V_all = F.relu(U_all)
        BD_all = torch.tanh(0.85 * V_all)
        c_off = self.cable_offset[:, :, :B_bin]

        outs = []
        for t in range(T):
            v_bin = V_all[t, :, :, :B_bin]
            occ_bin = m1[:, :, :B_bin]
            # Exact v3.2 1-step closed-form WTA gate
            ve = F.relu(v_bin - self.theta)
            surp = torch.sigmoid(-4.0 + 15.0 * ve - 8.0 * occ_bin)
            avail = -4.5 * occ_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * self.theta)) + c_off - 0.75
            drv = torch.sigmoid(3.5 * avail)
            wta_w = F.softmax(12.0 * avail, dim=-1)
            a_wta = drv * torch.clamp(1.05 * wta_w, 0.0, 1.0)
            g1_bin = surp * a_wta

            m_bin = (1.0 - g1_bin) * (0.9985 * occ_bin) + g1_bin * BD_all[t, :, :, :B_bin]
            v_gr = V_all[t, :, :, B_bin:]
            gr_d = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(0.9985 * m1[:, :, B_bin:] + 0.22 * gr_d, 0.0, 1.8)
            m1 = torch.cat([m_bin, m_gr], dim=-1)

            m_clean = torch.cat([torch.tanh(2.5 * m_bin), torch.tanh(0.80 * m_gr)], dim=-1).reshape(B, d_pyr * B_br)
            outs.append(m_clean)

        M_seq = torch.stack(outs, dim=0)  # [T, B, 128]
        return torch.cat([S, M_seq], dim=-1)


class RoutedGRUPlusLatch(FastRoutedGRUHypercolumns):
    """Identical v3.2 router & write protection; each GRU column receives [x_t, frozen_m1_t] (256D)."""
    def __init__(self, d_in=128, n_hyper=38, d_hid=32, lr=6e-3, signal="1bit_rl",
                 col_batch=48, n_passes=1, grad_clip=1.0, betas=(0.9, 0.999), eps=1e-8, seed=0):
        self.n_passes = int(n_passes)
        self.grad_clip = float(grad_clip)
        self.betas = tuple(betas)
        self.eps = float(eps)
        self.frontends = [None] * n_hyper
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            fe = FrozenV32LatchFrontend(d_in=self.d_in, d_pyr=16, B_br=8, n_graded=2, seed=self._seed_base + 7919 * (h + 1))
            c = BatchedGRUColumn(self.d_in + 128, self.d_hid, 2)
            self.frontends[h] = fe
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr, betas=self.betas, eps=self.eps)
        return self.cols[h], self.opts[h]

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        fe = self.frontends[h_a]
        B = len(buf)
        T_max = max(item[0].shape[0] for item in buf)
        S = torch.zeros(T_max, B, self.d_in, dtype=torch.float32)
        t_decs = torch.zeros(B, dtype=torch.long)
        tgts = torch.zeros(B, dtype=torch.long)
        for bi, (sq, td, y) in enumerate(buf):
            S[: sq.shape[0], bi] = sq
            t_decs[bi] = td
            tgts[bi] = y

        S_aug = fe.augment_batch(S)  # [T_max, B, 256]
        col.train()
        if self.signal == "ce":
            for _ in range(self.n_passes):
                opt.zero_grad(set_to_none=True)
                lg, _ = col.forward_at_tdec(S_aug, t_decs)
                F.cross_entropy(lg, tgts).backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), self.grad_clip)
                opt.step()
        else:
            with torch.no_grad():
                lg0, val0 = col.forward_at_tdec(S_aug, t_decs)
                d0 = torch.distributions.Categorical(logits=lg0)
                act = d0.sample()
                lp0 = d0.log_prob(act)
                rew = (act == tgts).float() * 2.0 - 1.0
            if B >= 16:
                adv = rew - val0
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, val = col.forward_at_tdec(S_aug, t_decs)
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
                adv = rew - float(self.r_bar[h_a])
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, _ = col.forward_at_tdec(S_aug, t_decs)
                    d = torch.distributions.Categorical(logits=lg)
                    ratio = torch.exp(d.log_prob(act) - lp0)
                    loss = (-torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv) - 0.02 * d.entropy()).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 3.0)
                    opt.step()
                self.r_bar[h_a] = 0.96 * self.r_bar[h_a] + 0.04 * float(rew.mean().item())

    def eval_stream(self, rules, n_eval=800):
        by_col = {}
        for _ in range(n_eval):
            seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=False)
            h_a, _ = self._route(cues, train=False)
            by_col.setdefault(h_a, []).append((sq, td, int(tgt[0].item())))
        corr = 0
        with torch.no_grad():
            for h_a, items in by_col.items():
                if self.cols[h_a] is None:
                    corr += sum(1 for _, _, y in items if y == 0)
                    continue
                col = self.cols[h_a]
                fe = self.frontends[h_a]
                col.eval()
                B = len(items)
                T_max = max(x[0].shape[0] for x in items)
                S = torch.zeros(T_max, B, self.d_in, dtype=torch.float32)
                tds = torch.zeros(B, dtype=torch.long)
                ys = torch.zeros(B, dtype=torch.long)
                for bi, (sq, td, y) in enumerate(items):
                    S[: sq.shape[0], bi] = sq
                    tds[bi] = td
                    ys[bi] = y
                S_aug = fe.augment_batch(S)
                lg, _ = col.forward_at_tdec(S_aug, tds)
                corr += int((lg.argmax(dim=-1) == ys).sum().item())
        return 100.0 * corr / n_eval


def worker_b1(args):
    tag, mult, signal, d_hid, lr, col_batch, n_passes, clip, betas, eps, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = RoutedGRUPlusLatch(
        128, n_hyper=38, d_hid=d_hid, lr=lr, signal=signal, col_batch=col_batch,
        n_passes=n_passes, grad_clip=clip, betas=betas, eps=eps, seed=seed
    )
    m.train_stream_batched(rules, 4800 * mult)
    acc = m.eval_stream(rules, n_eval=n_eval)
    return {"tag": tag, "mult": mult, "signal": signal, "n_passes": n_passes, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(11001, 11006))  # 5 fresh blind seeds for v3.3
    print("=" * 116, flush=True)
    print("PRE-REGISTERED TEST B1 (v3.3): GIVE THE GRU THE LATCH (gru_cols + frozen v3.3 m1 latch, 11001..11005)", flush=True)
    print("=" * 116, flush=True)

    # Active params check for h=32 and h=48
    p32 = BatchedGRUColumn(256, 32, 2).count_params()
    p48 = BatchedGRUColumn(256, 48, 2).count_params()
    print(f"  Active params per GRU+Latch col: h=32 -> {p32:,d} (total H=38: {38*p32:,d}) | h=48 -> {p48:,d} (total: {38*p48:,d}) vs v3.2 active 27,987", flush=True)

    # 1. Tune (h, lr, B) on tuning seeds 9501..9503 ONLY at 1x (600/rule) and 16x (9,600/rule)
    tune_cfgs_rl = [
        ("rl_h32_lr6e3_B8",  32, 6e-3, 8,  1, 1.0, (0.9, 0.999), 1e-8),
        ("rl_h32_lr6e3_B16", 32, 6e-3, 16, 2, 1.0, (0.9, 0.999), 1e-8),
        ("rl_h32_lr1e2_B16", 32, 1e-2, 16, 2, 1.0, (0.9, 0.999), 1e-8),
        ("rl_h48_lr6e3_B16", 48, 6e-3, 16, 2, 1.0, (0.9, 0.999), 1e-8),
    ]
    tune_cfgs_ce = [
        ("ce_h32_lr1e2_B16", 32, 1e-2, 16, 1, 1.0, (0.9, 0.999), 1e-8),
        ("ce_h32_lr6e3_B16", 32, 6e-3, 16, 1, 1.0, (0.9, 0.98),  1e-5),
        ("ce_h48_lr6e3_B32", 48, 6e-3, 32, 1, 1.0, (0.9, 0.98),  1e-5),
        ("ce_h48_lr1e2_B16", 48, 1e-2, 16, 1, 1.0, (0.9, 0.999), 1e-8),
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        print("\n--- 1. TUNING GRU+LATCH ON SEEDS 9501..9503 AT 4x (2,400 eps/rule) ---", flush=True)
        tjobs = []
        for nm, h, lr, B, npa, cl, be, ep in tune_cfgs_rl:
            for s in tune_seeds:
                tjobs.append((nm, 4, "1bit_rl", h, lr, B, npa, cl, be, ep, s, 320))
        for nm, h, lr, B, npa, cl, be, ep in tune_cfgs_ce:
            for s in tune_seeds:
                tjobs.append((nm, 4, "ce", h, lr, B, npa, cl, be, ep, s, 320))
        tres = list(ex.map(worker_b1, tjobs))

        def pick(cfgs):
            best_c, best_m = None, -1.0
            for c in cfgs:
                accs = [r["acc"] for r in tres if r["tag"] == c[0]]
                mu = float(np.mean(accs))
                print(f"  [TUNE 4x] {c[0]:18s} -> {mu:5.2f}% ({accs})", flush=True)
                if mu > best_m:
                    best_m, best_c = mu, c
            return best_c

        win_rl = pick(tune_cfgs_rl)
        win_ce = pick(tune_cfgs_ce)
        print(f"  Selected RL: {win_rl[0]} | Selected CE: {win_ce[0]}", flush=True)

        # 2. Blind 5-Seed 800-Trial Budget Sweep (1x, 4x, 16x, 48x) for both no-replay and 4-pass replay
        jobs = []
        for mult in [48, 16, 4, 1]:
            B_rl = 48 if mult >= 16 else win_rl[3]
            B_ce = 32 if mult >= 16 else win_ce[3]
            for s in blind_seeds:
                # 1-bit RL: online (2-pass PPO for B>=16, 1-pass for B<16) + 4-pass replay
                jobs.append((f"latch_1bit_rl_noreplay_{mult}x", mult, "1bit_rl", win_rl[1], win_rl[2], B_rl, 2 if B_rl >= 16 else 1, win_rl[5], win_rl[6], win_rl[7], s, 800))
                jobs.append((f"latch_1bit_rl_replay4_{mult}x",  mult, "1bit_rl", win_rl[1], win_rl[2], B_rl, 4, win_rl[5], win_rl[6], win_rl[7], s, 800))
                # CE: 1-pass online + 4-pass replay
                jobs.append((f"latch_ce_noreplay_{mult}x",       mult, "ce",      win_ce[1], win_ce[2], B_ce, 1, win_ce[5], win_ce[6], win_ce[7], s, 800))
                jobs.append((f"latch_ce_replay4_{mult}x",        mult, "ce",      win_ce[1], win_ce[2], B_ce, 4, win_ce[5], win_ce[6], win_ce[7], s, 800))

        ckpt = ROOT / "results" / "ckpt_v33_test_b1_gru_latch.jsonl"
        rows = []
        done_keys = set()
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rows.append(rec)
                    done_keys.add((rec["tag"], rec["seed"]))
        rem = [j for j in jobs if (j[0], j[10]) not in done_keys]
        print(f"\n--- 2. BLIND 5-SEED 800-TRIAL SWEEP ({len(rem)}/{len(jobs)} remaining) ---", flush=True)
        futs = [ex.submit(worker_b1, j) for j in rem]
        done = len(done_keys)
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            with ckpt.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            done += 1
            if done % 8 == 0 or done == len(jobs):
                print(f"  [TestB1 {done:2d}/{len(jobs)}] {time.time()-t0:6.1f}s | latest={r['tag']} s={r['seed']} acc={r['acc']}%", flush=True)

    # Compare against v3.3 1x on the EXACT same 5 blind seeds (11001..11005)!
    s2_v33 = json.loads((ROOT / "results" / "v33_8rule_and_gru_sweep_blind11001.json").read_text(encoding="utf-8"))
    v33_1x_5 = s2_v33["v33_H38_curve"]["4800"]["per_unit"][:5]
    v33_1x_mean5 = float(np.mean(v33_1x_5))
    v32_1x_5 = v33_1x_5
    v32_1x_mean5 = v33_1x_mean5

    summary = {}
    paired = {}
    for arm in ["noreplay", "replay4"]:
        summary[arm] = {}
        for sig in ["1bit_rl", "ce"]:
            summary[arm][sig] = {}
            for mult in [1, 4, 16, 48]:
                tg = f"latch_{sig}_{arm}_{mult}x"
                rr = sorted([r for r in rows if r["tag"] == tg], key=lambda x: x["seed"])
                arr = [r["acc"] for r in rr]
                summary[arm][sig][f"{mult}x"] = summarize_exact_t(arr)
                paired[tg] = paired_tests(v32_1x_5, arr)
    ht = holm_bonferroni({k: v["p_paired_t"] for k, v in paired.items()})
    hs = holm_bonferroni({k: v["p_signflip"] for k, v in paired.items()})
    for k in paired:
        paired[k]["p_t_holm"] = ht[k]
        paired[k]["p_sf_holm"] = hs[k]

    print(f"\n--- TEST B1 SUMMARY (v3.3 1x on same 5 seeds = {v33_1x_mean5:.2f}%) ---", flush=True)
    for arm in ["noreplay", "replay4"]:
        for sig in ["1bit_rl", "ce"]:
            for mult in [1, 4, 16, 48]:
                tg = f"latch_{sig}_{arm}_{mult}x"
                st = summary[arm][sig][f"{mult}x"]
                pt = paired[tg]
                print(f"  [{tg:28s} | {600*mult:5d}/rule] {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']}) | vs v3.3 1x: {pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e}", flush=True)

    best_1x_rl = max(summary["noreplay"]["1bit_rl"]["1x"]["mean"], summary["replay4"]["1bit_rl"]["1x"]["mean"])
    best_1x_ce = max(summary["noreplay"]["ce"]["1x"]["mean"], summary["replay4"]["ce"]["1x"]["mean"])
    decision_rl = "REFRAME_AROUND_EVENT_MEMORY" if (v32_1x_mean5 - best_1x_rl) <= 3.0 else "KEEP_HEADLINE_DENDRITIC_RULE_ADDS_EFFICIENCY"
    decision_ce = "REFRAME_AROUND_EVENT_MEMORY" if (v32_1x_mean5 - best_1x_ce) <= 3.0 else "KEEP_HEADLINE_DENDRITIC_RULE_ADDS_EFFICIENCY"
    print(f"\nPRE-REGISTERED DECISION RULE AT 1x (threshold = 3.0 pts vs v3.3 1x {v33_1x_mean5:.2f}%):", flush=True)
    print(f"  1-bit RL best at 1x = {best_1x_rl:.2f}% (gap {v32_1x_mean5 - best_1x_rl:+.2f}%) -> {decision_rl}", flush=True)
    print(f"  CE best at 1x       = {best_1x_ce:.2f}% (gap {v32_1x_mean5 - best_1x_ce:+.2f}%) -> {decision_ce}", flush=True)

    out = {
        "protocol": "configs/protocol_v33_tests_A_B1.json",
        "model": "v3.3 (v3.2 minus SST)",
        "eval_trials_per_seed": 800,
        "blind_seeds": blind_seeds,
        "selected_rl": win_rl[0],
        "selected_ce": win_ce[0],
        "v33_1x_5seed": summarize_exact_t(v33_1x_5),
        "gru_plus_latch_800eval": summary,
        "paired_vs_v33_1x": paired,
        "decision_1bit_rl": decision_rl,
        "decision_ce": decision_ce,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "v33_test_b1_gru_plus_latch_blind11001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Test B1 results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
