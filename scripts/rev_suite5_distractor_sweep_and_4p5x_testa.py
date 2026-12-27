"""
Revision Suite 5 (Fresh Seed Block 13001..13010 — Zero Overlap With Suite 4's 12001..12020):
  1. Distractor-energy robustness sweep (1.0x, 4.5x, 7.0x, 10.0x cue energy) on 8-Rule XOR and 8-Rule Random Balanced Maps:
     - LDH H=38 (frozen 4.5x settings, NO retuning), n=10 fresh seeds 13001..13010, at 1x & 4x.
     - Routed GRU H=38 (locked 4.5x settings from Suite 3: ppo_replay4 h=48 lr=0.01 B=16 and ce_4pass h=48 lr=0.003 B=8, NO retuning),
       n=10 fresh seeds 13001..13010, at 1x & 4x.
  2. Clean 4.5x cue-energy rerun of Test A diagnostic arms + 8-latch vs 10-branch-6-latch capacity control:
     - 4cue_K2_xor with B=8 (6 binary + 2 graded), B=10 (8 binary + 2 graded), AND B=10 (6 binary + 4 graded, capacity control!).
     - 3cue_K2_xor (4.5x vs 7.0x), 3cue_K2_rand, 3cue_K4_rand, 3cue_K8_rand, 3cue_K16_decoy, 4cue_K16_full at 4.5x,
       n=5 fresh seeds 13001..13005.
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t
from rev_suite3_random_maps_and_bp_ldh import GenericRoutedColumnNet
from rev_suite4_fresh12001_prereg import make_task_bank, gen_ep_with_oracle
from v33_diag_test_a_k16_and_plateau import make_diag_bank


def generate_multiaction_ep_scaled(rules, d_in=128, energy_ratio=4.5):
    """Exact Test A generator with controlled distractor-to-cue ENERGY ratio (4.5x = 2.121x norm; old bug was 7.02x)."""
    r = rules[int(torch.randint(0, len(rules), (1,)).item())]
    n_cues = r["n_cues"]
    gaps = [int(torch.randint(3, 7, (1,)).item()) for _ in range(n_cues)]
    t_cues = []
    t = int(torch.randint(2, 4, (1,)).item())
    for g in gaps:
        t_cues.append(t)
        t += 1 + g
    t_dec = t + int(torch.randint(1, 3, (1,)).item())
    T = t_dec + 4
    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T, 1, d_in)

    cue_amp = 2.50
    dist_norm = cue_amp * math.sqrt(float(energy_ratio))
    code = 0
    for i, tc in enumerate(t_cues):
        bit = int(torch.randint(0, 2, (1,)).item())
        code = (code << 1) | bit
        sgn = 1.0 if bit else -1.0
        seq[tc, 0] += sgn * cue_amp * r["cue_dirs"][i]

    if energy_ratio > 0:
        dist_ts = []
        if t_cues[0] > 1:
            dist_ts.append(int(torch.randint(0, t_cues[0], (1,)).item()))
        for i in range(n_cues - 1):
            a, b = t_cues[i] + 1, t_cues[i + 1]
            if b > a:
                dist_ts.append(int(torch.randint(a, b, (1,)).item()))
        for td in dist_ts:
            d_sgn = 1.0 if int(torch.randint(0, 2, (1,)).item()) else -1.0
            d_idx = int(torch.randint(0, 4, (1,)).item())
            seq[td, 0] += d_sgn * dist_norm * r["dist_dirs"][d_idx]

    tgt = torch.tensor([int(r["action_map"][code])], dtype=torch.long)
    return seq, tgt, t_dec


def worker_sweep_ldh(args):
    task_kind, energy_ratio, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    d_amp = 1.25 * math.sqrt(float(energy_ratio))
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        w2_density=0.50, r_rank=3, d3=2, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    res = {}
    for ep in range(1, 19201):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=128, distractor_amp=d_amp)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in (4800, 19200):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(880000 + seed * 10 + ep)
                corr = 0.0
                for _ in range(800):
                    es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=128, distractor_amp=d_amp)
                    corr += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                res["1x" if ep == 4800 else "4x"] = round(100.0 * corr / 800, 2)
    return {"model": "ldh", "task_kind": task_kind, "energy_ratio": energy_ratio, "seed": seed, "res": res}


def worker_sweep_gru(args):
    model_lbl, sig, lr, B, npa, task_kind, energy_ratio, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    d_amp = 1.25 * math.sqrt(float(energy_ratio))
    m = GenericRoutedColumnNet(128, 38, arch="gru", d_hid=48, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)

    def gen_wrap(M_unused, rls, d_in=128, distractor_amp=2.65):
        s, _, tg, td = gen_ep_with_oracle(rls, task_kind=task_kind, d_in=d_in, distractor_amp=d_amp)
        return s, tg, td

    res = {}
    for ep in range(1, 19201):
        seq, tgt, td = gen_wrap(1, rules)
        sq = seq[:, 0]
        cues = m._detect_first_cue_and_all(sq.numpy(), td, train=True)
        h_a, routed = m._route(cues, train=True)
        if routed:
            h_home = m._home_column(cues, h_a)
            if h_home == h_a:
                m._bufs[h_a].append((sq, td, int(tgt[0].item())))
                m.ep_count[h_a] += 1
                m._update_router(cues, h_home)
                if len(m._bufs[h_a]) >= m.col_batch:
                    m._flush_col(h_a)
            else:
                m._update_router(cues, h_home)
        if ep in (4800, 19200):
            for h_i in range(m.H):
                if m._bufs[h_i]:
                    m._flush_col(h_i)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(880000 + seed * 10 + ep)
                res["1x" if ep == 4800 else "4x"] = round(m.eval_ep_fn(gen_wrap, rules, n_eval=800), 2)
    return {"model": model_lbl, "task_kind": task_kind, "energy_ratio": energy_ratio, "seed": seed, "res": res}


def worker_testa_4p5x(args):
    kind, B_branches, n_graded, energy_ratio, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    if kind == "4cue_K16_full":
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(128, 128)))
        Q = torch.tensor(Q, dtype=torch.float32)
        n_cues, K = 4, 16
        rules = []
        for r in range(8):
            cue_dirs = Q[:, r * 4 : (r + 1) * 4].T.contiguous()
            dist_dirs = Q[:, 32 + r * 4 : 32 + (r + 1) * 4].T.contiguous()
            amap = np.arange(16, dtype=np.int64)
            rng.shuffle(amap)
            rules.append({"cue_dirs": cue_dirs, "dist_dirs": dist_dirs, "n_cues": 4, "K": 16, "action_map": amap})
    elif kind == "3cue_K8_rand":
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(128, 128)))
        Q = torch.tensor(Q, dtype=torch.float32)
        n_cues, K = 3, 8
        rules = []
        for r in range(8):
            cue_dirs = Q[:, r * 3 : (r + 1) * 3].T.contiguous()
            dist_dirs = Q[:, 24 + r * 4 : 24 + (r + 1) * 4].T.contiguous()
            amap = np.arange(8, dtype=np.int64)
            rng.shuffle(amap)
            rules.append({"cue_dirs": cue_dirs, "dist_dirs": dist_dirs, "n_cues": 3, "K": 8, "action_map": amap})
    else:
        rules, n_cues, K = make_diag_bank(kind, seed=seed)

    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, B=B_branches, n_graded=n_graded,
        d3=K, r_rank=n_cues, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    res = {}
    for ep in range(1, 38401):
        seq, tgt, td = generate_multiaction_ep_scaled(rules, d_in=128, energy_ratio=energy_ratio)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in (4800, 19200, 38400):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(770000 + seed * 10 + ep)
                corr = 0.0
                for _ in range(800):
                    es, et, ed = generate_multiaction_ep_scaled(rules, d_in=128, energy_ratio=energy_ratio)
                    corr += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                res[f"{ep//4800}x"] = round(100.0 * corr / 800, 2)
    return {"tag": f"{kind}_B{B_branches}g{n_graded}_E{energy_ratio}", "seed": seed, "res": res}


def main():
    t0 = time.time()
    seeds10 = list(range(13001, 13011))
    seeds5 = list(range(13001, 13006))
    print("=" * 118, flush=True)
    print("REVISION SUITE 5 (FRESH SEEDS 13001..13010): DISTRACTOR SWEEP (LDH + LOCKED GRU) + 4.5x TEST A + 8-LATCH vs 6-LATCH CONTROL", flush=True)
    print("=" * 118, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        # Part 1: Distractor energy sweep (1x, 4.5x, 7x, 10x) for LDH + locked 4.5x Routed GRU (no retuning)
        ldh_jobs = [(tk, er, s) for tk in ["K2_xor", "K2_randmap"] for er in [1.0, 4.5, 7.0, 10.0] for s in seeds10]
        gru_jobs = [
            ("gru_ppo4_locked", "ppo", 0.01, 16, 4, tk, er, s)
            for tk in ["K2_randmap"] for er in [1.0, 4.5, 7.0, 10.0] for s in seeds10
        ] + [
            ("gru_ce4_locked", "ce", 0.003, 8, 4, tk, er, s)
            for tk in ["K2_randmap"] for er in [1.0, 4.5, 7.0, 10.0] for s in seeds10
        ]
        print(f"\n[Part 1] Distractor-energy sweep (LDH {len(ldh_jobs)} jobs + Locked Routed GRU {len(gru_jobs)} jobs)...", flush=True)
        ldh_res = list(ex.map(worker_sweep_ldh, ldh_jobs))
        gru_res = list(ex.map(worker_sweep_gru, gru_jobs))

        sweep_sum = {"ldh": {}, "gru_ppo4_locked": {}, "gru_ce4_locked": {}}
        for tk in ["K2_xor", "K2_randmap"]:
            sweep_sum["ldh"][tk] = {}
            for er in [1.0, 4.5, 7.0, 10.0]:
                rr = sorted([x for x in ldh_res if x["task_kind"] == tk and x["energy_ratio"] == er], key=lambda x: x["seed"])
                sweep_sum["ldh"][tk][f"{er}x"] = {mk: summarize_exact_t([r["res"][mk] for r in rr]) for mk in ["1x", "4x"]}
                s1, s4 = sweep_sum["ldh"][tk][f"{er}x"]["1x"], sweep_sum["ldh"][tk][f"{er}x"]["4x"]
                print(f"  LDH {tk:11s} E={er:4.1f}x: 1x={s1['mean']:6.2f}% {s1['t_ci95']} | 4x={s4['mean']:6.2f}% {s4['t_ci95']}", flush=True)
        for ml in ["gru_ppo4_locked", "gru_ce4_locked"]:
            sweep_sum[ml]["K2_randmap"] = {}
            for er in [1.0, 4.5, 7.0, 10.0]:
                rr = sorted([x for x in gru_res if x["model"] == ml and x["energy_ratio"] == er], key=lambda x: x["seed"])
                sweep_sum[ml]["K2_randmap"][f"{er}x"] = {mk: summarize_exact_t([r["res"][mk] for r in rr]) for mk in ["1x", "4x"]}
                s1, s4 = sweep_sum[ml]["K2_randmap"][f"{er}x"]["1x"], sweep_sum[ml]["K2_randmap"][f"{er}x"]["4x"]
                print(f"  {ml:15s} E={er:4.1f}x: 1x={s1['mean']:6.2f}% {s1['t_ci95']} | 4x={s4['mean']:6.2f}% {s4['t_ci95']}", flush=True)

        # Part 2: Clean 4.5x Test A + 8-latch (B=10, n_graded=2) vs 10-branch-6-latch capacity control (B=10, n_graded=4)
        tconfigs = [
            ("3cue_K2_xor",    8, 2, 4.5),
            ("3cue_K2_xor",    8, 2, 7.0),
            ("3cue_K2_rand",   8, 2, 4.5),
            ("3cue_K4_rand",   8, 2, 4.5),
            ("3cue_K8_rand",   8, 2, 4.5),
            ("4cue_K2_xor",    8, 2, 4.5),  # baseline: 6 latches, 8 branches
            ("4cue_K2_xor",   10, 2, 4.5),  # 8 latches, 10 branches
            ("4cue_K2_xor",   10, 4, 4.5),  # CAPACITY CONTROL: 6 latches, 10 branches!
            ("3cue_K16_decoy", 8, 2, 4.5),
            ("4cue_K16_full",  8, 2, 4.5),
        ]
        tjobs = [(*tc, s) for tc in tconfigs for s in seeds5]
        print(f"\n[Part 2] Clean 4.5x Test A & 8-latch vs 6-latch capacity control ({len(tjobs)} jobs, n=5 fresh seeds 13001..13005)...", flush=True)
        tres = list(ex.map(worker_testa_4p5x, tjobs))
        testa_sum = {}
        for kind, Bb, ng, er in tconfigs:
            tag = f"{kind}_B{Bb}g{ng}_E{er}"
            rr = sorted([x for x in tres if x["tag"] == tag], key=lambda x: x["seed"])
            testa_sum[tag] = {mk: summarize_exact_t([r["res"][mk] for r in rr]) for mk in ["1x", "4x", "8x"]}
            d = testa_sum[tag]
            print(f"  {tag:30s}: 1x={d['1x']['mean']:6.2f}% | 4x={d['4x']['mean']:6.2f}% | 8x={d['8x']['mean']:6.2f}%", flush=True)

    out = {
        "fresh_seeds_sweep_n10": seeds10,
        "fresh_seeds_testa_n5": seeds5,
        "distractor_energy_sweep": sweep_sum,
        "clean_4p5x_testa_and_latch_control": testa_sum,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite5_distractor_and_4p5x_fresh13001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
