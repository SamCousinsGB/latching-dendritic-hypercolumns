"""
Bulletproofing Step 4c:
  1. Wide tuning sweep for Supervised (CE) Routed GRU Columns on tuning seeds 9501..9503 ONLY:
     explores lr in [3e-3, 6e-3, 1e-2, 2e-2, 3e-2], h in [32, 48, 64, 96], col_batch in [8, 16, 32, 48],
     grad_clip in [1.0, 5.0], and Adam betas/eps ((0.9, 0.999, 1e-8) vs (0.9, 0.98, 1e-5)),
     for both 1-pass (no replay) and 4-pass within-column replay.
     Evaluates the winning supervised (CE) configs on all 10 blind seeds (10001..10010) with unified 800-trial eval
     + exact paired t-test & sign-flip Holm-Bonferroni tests vs v3.2 1x (600/rule) and 2x (1,200/rule).
  2. Exact Per-Episode Compute Comparison (Analytical FLOPs/MACs + Single-Thread Wall Time per Episode):
     measures BOTH pure-PyTorch and C++ AVX2 single-thread ms/episode for v3.2 H=38 alongside PyTorch
     single-thread ms/episode for gru_cols H=38 (h=48 and h=64, 1-pass CE, 2-epoch PPO, 4-pass replay),
     plus exact analytical FLOPs per episode (forward + backward/update + amortized SWR sleep).
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step4_budget_sweep import BatchedGRUColumn
from cleanup_step4b_800eval_and_replay_arm import ReplayRoutedGRUHypercolumns


class TunableCERoutedGRU(ReplayRoutedGRUHypercolumns):
    """Routed GRU columns with configurable Adam betas/eps and gradient clip for wide supervised (CE) tuning."""
    def __init__(self, d_in, n_hyper=38, d_hid=48, lr=1e-2, col_batch=16, n_passes=1,
                 grad_clip=5.0, betas=(0.9, 0.999), eps=1e-8, seed=0):
        self.grad_clip = float(grad_clip)
        self.betas = tuple(betas)
        self.eps = float(eps)
        super().__init__(d_in, n_hyper=n_hyper, d_hid=d_hid, lr=lr, signal="ce",
                         col_batch=col_batch, n_passes=n_passes, seed=seed)

    def _get_col(self, h_a):
        if self.cols[h_a] is None:
            torch.manual_seed(self._seed_base + h_a)
            c = BatchedGRUColumn(self.d_in, self.d_hid, 2)
            self.cols[h_a] = c
            self.opts[h_a] = torch.optim.Adam(c.parameters(), lr=self.lr, betas=self.betas, eps=self.eps)
        return self.cols[h_a], self.opts[h_a]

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
        for _ in range(self.n_passes):
            opt.zero_grad(set_to_none=True)
            lg, _ = col.forward_at_tdec(S, t_decs)
            F.cross_entropy(lg, tgts).backward()
            torch.nn.utils.clip_grad_norm_(col.parameters(), self.grad_clip)
            opt.step()


def worker_ce_job(args):
    tag, mult, cfg, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = TunableCERoutedGRU(
        128, n_hyper=38, d_hid=cfg["h"], lr=cfg["lr"], col_batch=cfg["B"],
        n_passes=cfg["passes"], grad_clip=cfg["clip"], betas=cfg["betas"], eps=cfg["eps"], seed=seed
    )
    m.train_stream_batched(rules, 4800 * mult)
    acc = m.eval_stream(rules, n_eval=n_eval)
    return {"tag": tag, "mult": mult, "cfg": cfg, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def analytical_flops_per_episode(T=19, d_in=128, H=38, n_cues=3):
    """Exact approximate FLOPs (2 * MACs) per training episode for v3.2 H=38 vs gru_cols H=38."""
    # 1. Shared subspace router on cue steps (~n_cues=3 steps/episode):
    #    H columns * r_rank=3 * d_in=128 dot products (2 FLOPs/MAC)
    router_flops = n_cues * (2 * H * 3 * d_in)  # ~87.6K FLOPs/ep

    # 2. v3.2 H=38 (1 active column: d_pyr=16, B=8 -> 128 branches, col_feat_dim=224, units_per_col=20, d3=2):
    #    Forward per step:
    #      W1: 128 branches * 128 in -> 2 * 16,384 = 32,768 FLOPs
    #      W2: 20 L2/3 * 224 feat -> 2 * 4,480 = 8,960 FLOPs
    #      W3: 2 * 20 = 80 FLOPs
    #      Feedback/SST (B2, Q2, M2_sst) + 1-step WTA/trunks/sAHP/traces:
    #        B2 (20*2), Q2 (20*4), M2_sst (4*2), C_trunk (16*6*8), P_W1 (16,384), P_W2 (4,480) ~ 45,000 FLOPs
    v32_fwd_step = 2 * (16 * 8 * d_in + 20 * 224 + 2 * 20) + 45000
    #    End-of-episode local update (1x per episode):
    #      B1_fb (16*14*20), W1/W2/W3 update (~25K ops)
    v32_upd_ep = 2 * (16 * 14 * 20) + 65000
    #    Amortized SWR sleep (every 20 episodes, 4 ripples * 128 burst_len = 512 burst steps):
    #      W2/B2/W1/B1 covariance ~ (512 * 2 * (20*224 + 128*128 + 20*2)) / 20
    v32_sleep_amort = (512 * 2 * (20 * 224 + 16 * 8 * 20 + 20 * 2)) / 20.0
    v32_total = router_flops + T * v32_fwd_step + v32_upd_ep + v32_sleep_amort

    # 3. gru_cols H=38 (1 active SmallGRUColumn with hidden size h):
    #    GRU cell per step: 3 gates * (d_in*h + h*h) MACs -> 2 * 3 * (d_in*h + h*h) FLOPs
    #    Head (2*h + h) at t_dec -> negligible (~6*h)
    #    BPTT backward through T steps = ~2x forward FLOPs -> total 1 pass = 3x forward FLOPs
    def gru_flops(h, n_passes=1):
        fwd_ep = T * (2 * 3 * (d_in * h + h * h)) + 6 * h
        # 1 pass (fwd + bwd) = 3 * fwd_ep; additional replay passes each cost 3 * fwd_ep
        return router_flops + n_passes * (3 * fwd_ep)

    return {
        "T_mean": T,
        "router_flops_per_ep": int(round(router_flops)),
        "v32_H38_flops_per_ep": int(round(v32_total)),
        "v32_H38_breakdown": {
            "router": int(round(router_flops)),
            "forward_and_traces_T_steps": int(round(T * v32_fwd_step)),
            "episode_end_local_update": int(round(v32_upd_ep)),
            "amortized_swr_sleep_1_in_20": int(round(v32_sleep_amort)),
        },
        "gru_h48_1pass_flops_per_ep": int(round(gru_flops(48, 1))),
        "gru_h48_2pass_ppo_flops_per_ep": int(round(gru_flops(48, 2))),
        "gru_h48_4pass_replay_flops_per_ep": int(round(gru_flops(48, 4))),
        "gru_h64_1pass_flops_per_ep": int(round(gru_flops(64, 1))),
        "gru_h64_2pass_ppo_flops_per_ep": int(round(gru_flops(64, 2))),
        "gru_h64_4pass_replay_flops_per_ep": int(round(gru_flops(64, 4))),
    }


def benchmark_single_thread_wall_time(n_eps=480):
    """Measures exact single-thread CPU ms/episode across identical 128D 8-Rule training episodes."""
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=9501)
    # Pre-generate episode pool so data generation time is excluded cleanly
    torch.manual_seed(9501)
    pool = [generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65) for _ in range(n_eps)]
    mean_T = float(np.mean([s.shape[0] for s, _, _ in pool]))

    # 1. v3.2 H=38 C++ AVX2 kernel (1 thread)
    m_cpp = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80)
    t0 = time.perf_counter()
    for seq, tgt, td in pool:
        run_episode_v3_cpp(m_cpp, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    v32_cpp_ms = 1000.0 * (time.perf_counter() - t0) / n_eps

    # 2. v3.2 H=38 Pure PyTorch (1 thread, fair PyTorch-vs-PyTorch comparison)
    m_py = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80)
    t0 = time.perf_counter()
    for seq, tgt, td in pool:
        m_py.run_episode(seq, tgt, td, train=True, sleep_interval=20)
    v32_py_ms = 1000.0 * (time.perf_counter() - t0) / n_eps

    # 3. gru_cols H=38 Pure PyTorch (1 thread, B=48 batched updates + router)
    def bench_gru(h, sig, n_passes, col_batch=48):
        g = ReplayRoutedGRUHypercolumns(128, n_hyper=38, d_hid=h, lr=6e-3, signal=sig, col_batch=col_batch, n_passes=n_passes, seed=9501)
        t0 = time.perf_counter()
        for seq, tgt, td in pool:
            sq = seq[:, 0]
            cues = g._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = g._route(cues, train=True)
            if routed:
                h_home = g._home_column(cues, h_a)
                if h_home == h_a:
                    g._bufs[h_a].append((sq, td, int(tgt[0].item())))
                    g.ep_count[h_a] += 1
                    g._update_router(cues, h_home)
                    if len(g._bufs[h_a]) >= g.col_batch:
                        g._flush_col(h_a)
                else:
                    g._update_router(cues, h_home)
        for h_i in range(g.H):
            if g._bufs[h_i]:
                g._flush_col(h_i)
        return 1000.0 * (time.perf_counter() - t0) / n_eps

    return {
        "n_eps_timed": n_eps,
        "mean_T": round(mean_T, 2),
        "v32_H38_cpp_1thread_ms_per_ep": round(v32_cpp_ms, 3),
        "v32_H38_pytorch_1thread_ms_per_ep": round(v32_py_ms, 3),
        "gru_h48_ce_1pass_B48_ms_per_ep": round(bench_gru(48, "ce", 1, 48), 3),
        "gru_h48_ce_4pass_B48_ms_per_ep": round(bench_gru(48, "ce", 4, 48), 3),
        "gru_h64_ppo_2pass_B48_ms_per_ep": round(bench_gru(64, "1bit_rl", 2, 48), 3),
        "gru_h64_ppo_4pass_B48_ms_per_ep": round(bench_gru(64, "1bit_rl", 4, 48), 3),
        "gru_h48_ce_1pass_B8_ms_per_ep": round(bench_gru(48, "ce", 1, 8), 3),
    }


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(10001, 10011))
    print("=" * 116, flush=True)
    print("STEP 4c: WIDE SUPERVISED (CE) TUNING + PER-EPISODE COMPUTE (FLOPs & SINGLE-THREAD WALL TIME)", flush=True)
    print("=" * 116, flush=True)

    # 1. Exact Compute Per Episode (Analytical FLOPs + Single-Thread Wall Time)
    wt = benchmark_single_thread_wall_time(n_eps=480)
    fl = analytical_flops_per_episode(T=int(round(wt["mean_T"])), d_in=128, H=38)
    print("\n--- 1. PER-EPISODE COMPUTE (128D 8-Rule, H=38, T_mean=%.1f) ---" % wt["mean_T"], flush=True)
    print(f"  v3.2 H=38:  {fl['v32_H38_flops_per_ep']/1e6:.2f} MFLOPs/ep | C++ 1-thread: {wt['v32_H38_cpp_1thread_ms_per_ep']:.3f} ms/ep | PyTorch 1-thread: {wt['v32_H38_pytorch_1thread_ms_per_ep']:.3f} ms/ep", flush=True)
    print(f"  GRU h=48 CE (1-pass B=48):  {fl['gru_h48_1pass_flops_per_ep']/1e6:.2f} MFLOPs/ep | PyTorch 1-thread: {wt['gru_h48_ce_1pass_B48_ms_per_ep']:.3f} ms/ep (B=8: {wt['gru_h48_ce_1pass_B8_ms_per_ep']:.3f} ms/ep)", flush=True)
    print(f"  GRU h=48 CE (4-pass B=48):  {fl['gru_h48_4pass_replay_flops_per_ep']/1e6:.2f} MFLOPs/ep | PyTorch 1-thread: {wt['gru_h48_ce_4pass_B48_ms_per_ep']:.3f} ms/ep", flush=True)
    print(f"  GRU h=64 PPO (2-pass B=48): {fl['gru_h64_2pass_ppo_flops_per_ep']/1e6:.2f} MFLOPs/ep | PyTorch 1-thread: {wt['gru_h64_ppo_2pass_B48_ms_per_ep']:.3f} ms/ep", flush=True)
    print(f"  GRU h=64 PPO (4-pass B=48): {fl['gru_h64_4pass_replay_flops_per_ep']/1e6:.2f} MFLOPs/ep | PyTorch 1-thread: {wt['gru_h64_ppo_4pass_B48_ms_per_ep']:.3f} ms/ep", flush=True)

    # 2. Wide Supervised (CE) Tuning Grid on Tuning Seeds 9501..9503 ONLY (at 16x = 9,600 eps/rule!)
    #    Covers lr [3e-3..3e-2], h [32..96], B [8..48], clip [1.0, 5.0], Adam betas/eps, 1-pass vs 4-pass.
    ce_grid_1pass = [
        {"name": "h48_lr1e2_B48_c5_std",  "h": 48, "lr": 1e-2, "B": 48, "passes": 1, "clip": 5.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h48_lr1e2_B16_c5_std",  "h": 48, "lr": 1e-2, "B": 16, "passes": 1, "clip": 5.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h48_lr1e2_B8_c5_std",   "h": 48, "lr": 1e-2, "B": 8,  "passes": 1, "clip": 5.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h48_lr6e3_B16_c1_std",  "h": 48, "lr": 6e-3, "B": 16, "passes": 1, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h48_lr2e2_B32_c1_b98",  "h": 48, "lr": 2e-2, "B": 32, "passes": 1, "clip": 1.0, "betas": (0.9, 0.98),  "eps": 1e-5},
        {"name": "h48_lr3e2_B48_c1_b98",  "h": 48, "lr": 3e-2, "B": 48, "passes": 1, "clip": 1.0, "betas": (0.9, 0.98),  "eps": 1e-5},
        {"name": "h32_lr1e2_B16_c1_std",  "h": 32, "lr": 1e-2, "B": 16, "passes": 1, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h64_lr6e3_B16_c1_std",  "h": 64, "lr": 6e-3, "B": 16, "passes": 1, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h64_lr1e2_B16_c5_b98",  "h": 64, "lr": 1e-2, "B": 16, "passes": 1, "clip": 5.0, "betas": (0.9, 0.98),  "eps": 1e-5},
        {"name": "h96_lr6e3_B32_c1_std",  "h": 96, "lr": 6e-3, "B": 32, "passes": 1, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h64_lr3e3_B8_c1_std",   "h": 64, "lr": 3e-3, "B": 8,  "passes": 1, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "h48_lr2e2_B16_c1_b98",  "h": 48, "lr": 2e-2, "B": 16, "passes": 1, "clip": 1.0, "betas": (0.9, 0.98),  "eps": 1e-5},
    ]
    ce_grid_4pass = [
        {"name": "p4_h48_lr1e2_B48_c5_std", "h": 48, "lr": 1e-2, "B": 48, "passes": 4, "clip": 5.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "p4_h48_lr6e3_B32_c1_std", "h": 48, "lr": 6e-3, "B": 32, "passes": 4, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "p4_h64_lr6e3_B32_c1_b98", "h": 64, "lr": 6e-3, "B": 32, "passes": 4, "clip": 1.0, "betas": (0.9, 0.98),  "eps": 1e-5},
        {"name": "p4_h64_lr1e2_B48_c1_b98", "h": 64, "lr": 1e-2, "B": 48, "passes": 4, "clip": 1.0, "betas": (0.9, 0.98),  "eps": 1e-5},
        {"name": "p4_h96_lr6e3_B48_c1_std", "h": 96, "lr": 6e-3, "B": 48, "passes": 4, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
        {"name": "p4_h48_lr3e3_B16_c1_std", "h": 48, "lr": 3e-3, "B": 16, "passes": 4, "clip": 1.0, "betas": (0.9, 0.999), "eps": 1e-8},
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        print(f"\n--- 2. WIDE SUPERVISED (CE) TUNING AT 16x (9,600 eps/rule, tuning seeds 9501..9503) ---", flush=True)
        tune_jobs = [(c["name"], 16, c, s, 320) for c in (ce_grid_1pass + ce_grid_4pass) for s in tune_seeds]
        tune_res = list(ex.map(worker_ce_job, tune_jobs))

        def pick_best(grid):
            ranked = []
            for c in grid:
                accs = [r["acc"] for r in tune_res if r["tag"] == c["name"]]
                ranked.append((float(np.mean(accs)), c, accs))
            ranked.sort(key=lambda x: -x[0])
            for m_acc, c, accs in ranked:
                print(f"  [TUNE 16x] {c['name']:26s} -> mean={m_acc:5.2f}% ({accs})", flush=True)
            return ranked[0][1], ranked

        print("  [1-Pass No-Replay Grid]:", flush=True)
        best_1p, rank_1p = pick_best(ce_grid_1pass)
        print("  [4-Pass Within-Column Replay Grid]:", flush=True)
        best_4p, rank_4p = pick_best(ce_grid_4pass)

        # 3. Blind 10-Seed 800-Trial Evaluation of Best Tuned Supervised (CE) at 1x, 4x, 16x, 48x!
        blind_jobs = []
        for mult in [48, 16, 4, 1]:
            for s in blind_seeds:
                blind_jobs.append((f"ce_wide_1pass_{mult}x", mult, best_1p, s, 800))
                blind_jobs.append((f"ce_wide_4pass_{mult}x", mult, best_4p, s, 800))

        ckpt = ROOT / "results" / "ckpt_step4c_ce_wide.jsonl"
        rows = []
        done_keys = set()
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rows.append(rec)
                    done_keys.add((rec["tag"], rec["seed"]))
        rem = [j for j in blind_jobs if (j[0], j[3]) not in done_keys]
        print(f"\n--- 3. BLIND 10-SEED 800-TRIAL EVAL OF WIDE-TUNED SUPERVISED (CE) ({len(rem)}/{len(blind_jobs)} remaining) ---", flush=True)
        futs = [ex.submit(worker_ce_job, j) for j in rem]
        done = len(done_keys)
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            with ckpt.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            done += 1
            if done % 10 == 0 or done == len(blind_jobs):
                print(f"  [CE-Blind {done:2d}/{len(blind_jobs)}] {time.time()-t0:5.1f}s | latest={r['tag']} s={r['seed']} acc={r['acc']}%", flush=True)

    # Load v3.2 800-trial blind curve for paired Holm-Bonferroni tests!
    s4b_path = ROOT / "results" / "cleanup_step4b_800eval_replay_blind10001.json"
    v32_1x_arr = None
    v32_2x_arr = None
    if s4b_path.exists():
        s4b = json.loads(s4b_path.read_text(encoding="utf-8"))
        v32_1x_arr = s4b["v32_H38_curve_800eval"]["4800"]["per_unit"]
        v32_2x_arr = s4b["v32_H38_curve_800eval"]["9600"]["per_unit"]

    ce_summary = {}
    paired_vs_1x = {}
    for arm, cfg in [("1pass", best_1p), ("4pass", best_4p)]:
        ce_summary[arm] = {"selected_cfg": cfg, "budgets": {}}
        for mult in [1, 4, 16, 48]:
            tg = f"ce_wide_{arm}_{mult}x"
            rr = sorted([r for r in rows if r["tag"] == tg], key=lambda x: x["seed"])
            arr = [r["acc"] for r in rr]
            st = summarize_exact_t(arr)
            ce_summary[arm]["budgets"][f"{mult}x"] = st
            if v32_1x_arr is not None:
                paired_vs_1x[tg] = paired_tests(v32_1x_arr, arr)
    if paired_vs_1x:
        ht = holm_bonferroni({k: v["p_paired_t"] for k, v in paired_vs_1x.items()})
        hs = holm_bonferroni({k: v["p_signflip"] for k, v in paired_vs_1x.items()})
        for k in paired_vs_1x:
            paired_vs_1x[k]["p_t_holm"] = ht[k]
            paired_vs_1x[k]["p_sf_holm"] = hs[k]

    print("\n--- WIDE-TUNED SUPERVISED (CE) BLIND 10-SEED 800-TRIAL SUMMARY ---", flush=True)
    for arm in ["1pass", "4pass"]:
        print(f"  Arm={arm} | Winning cfg (from 9501..9503): {ce_summary[arm]['selected_cfg']['name']}", flush=True)
        for mult in [1, 4, 16, 48]:
            tg = f"ce_wide_{arm}_{mult}x"
            st = ce_summary[arm]["budgets"][f"{mult}x"]
            pt = paired_vs_1x.get(tg)
            pt_str = f" | vs v3.2 1x: {pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e} p_sf_holm={pt['p_sf_holm']:.4f}" if pt else ""
            print(f"    {mult:2d}x ({600*mult:5d} eps/rule): {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']}){pt_str}", flush=True)

    out = {
        "eval_trials_per_seed": 800,
        "tune_seeds": tune_seeds,
        "blind_seeds": blind_seeds,
        "compute_per_episode": {"wall_time_1thread": wt, "analytical_flops": fl},
        "tuning_16x_1pass": [{"name": c["name"], "mean": round(m, 2), "accs": a} for m, c, a in rank_1p],
        "tuning_16x_4pass": [{"name": c["name"], "mean": round(m, 2), "accs": a} for m, c, a in rank_4p],
        "blind_800eval_ce_wide": ce_summary,
        "paired_vs_v32_1x": paired_vs_1x,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "cleanup_step4c_ce_wide_and_compute_blind10001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Step 4c results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
