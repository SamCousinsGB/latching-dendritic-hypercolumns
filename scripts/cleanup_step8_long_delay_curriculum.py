"""
Long-Delay Curriculum with Event-Timed Homeostasis Diagnostic.
Question: v3.1/v3.2 scores ~98.5% zero-shot at 16x after 1x training, yet collapsed to 45.6%
after a 1x -> 16x delay curriculum in Stage 3C. Does step-timed homeostasis (theta_v & e2_ema
decaying over long silent gaps) erase the working 1x solution, and does event-timed homeostasis
preserve accuracy across the 1x -> 2x -> 4x -> 8x -> 16x curriculum?

Tests 4 conditions on n=10 fresh blind seeds (10001..10010):
  1. v32_1x_only_zeroshot16x:     Train 1x (2400 eps), eval 1x & 16x (control).
  2. v32_curr_step_homeo:         Train 1x (2400) -> 2x (400) -> 4x (400) -> 8x (400) -> 16x (400), step-timed homeo.
  3. v32_curr_event_homeo:        Same curriculum with event_timed_homeo=True (homeo & e2_ema tick only on events).
  4. v32_scratch16x_event_homeo:  Direct training from scratch at 16x (2400 eps) with event_timed_homeo=True.
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode


def summarize_t(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "n": n, "mean": round(mean, 2), "std": round(sd, 2), "median": round(float(np.median(arr)), 2),
        "t_ci95": [round(mean - tc * se, 2), round(mean + tc * se, 2)],
        "values": [round(float(x), 2) for x in arr],
    }


def eval_delay(model, subs, mg, xg, n_ev=60):
    cs = []
    for _ in range(n_ev):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=2.65)
        cs.append(run_episode_v3_cpp(model, seq, tgt, td, train=False, n_threads=1)[0])
    return 100.0 * sum(cs) / len(cs)


def worker(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    eth = mode in ("v32_curr_event_homeo", "v32_scratch16x_event_homeo")
    m = CorticalHypercolumnNetworkV3(
        M=4, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20,
        use_1step_wta=True, graded_readout_gain=0.80, event_timed_homeo=eth,
    )

    stages_acc = {}
    if mode == "v32_scratch16x_event_homeo":
        for _ in range(2400):
            seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=48, max_gap=96, distractor_amp=2.65)
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        a1 = eval_delay(m, subs, 3, 6)
        a16 = eval_delay(m, subs, 48, 96)
        th_end = float(m.theta_v.mean().item())
        return {"mode": mode, "seed": seed, "1x": a1, "16x": a16, "theta_end": round(th_end, 3), "stages": stages_acc}

    # Phase 1: Train at 1x (2400 eps)
    for _ in range(2400):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    stages_acc["after_1x_on_16x"] = round(eval_delay(m, subs, 48, 96, n_ev=40), 2)

    if mode != "v32_1x_only_zeroshot16x":
        for mult, mg, xg in [(2, 6, 12), (4, 12, 24), (8, 24, 48), (16, 48, 96)]:
            for _ in range(400):
                seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
            stages_acc[f"after_{mult}x_on_16x"] = round(eval_delay(m, subs, 48, 96, n_ev=40), 2)

    a1 = eval_delay(m, subs, 3, 6)
    a16 = eval_delay(m, subs, 48, 96)
    th_end = float(m.theta_v.mean().item())
    return {"mode": mode, "seed": seed, "1x": a1, "16x": a16, "theta_end": round(th_end, 3), "stages": stages_acc}


def main():
    t0 = time.time()
    seeds = list(range(10001, 10011))
    modes = ["v32_1x_only_zeroshot16x", "v32_curr_step_homeo", "v32_curr_event_homeo", "v32_scratch16x_event_homeo"]
    print("=" * 110, flush=True)
    print("ITEM 8: LONG-DELAY 1x->16x CURRICULUM WITH EVENT-TIMED HOMEOSTASIS (v3.2, n=10 blind seeds 10001..10010)", flush=True)
    print("=" * 110, flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        rows = list(ex.map(worker, [(m, s) for m in modes for s in seeds]))

    summary = {}
    for m in modes:
        mr = [r for r in rows if r["mode"] == m]
        s1, s16 = summarize_t([r["1x"] for r in mr]), summarize_t([r["16x"] for r in mr])
        th = round(float(np.mean([r["theta_end"] for r in mr])), 3)
        st_avg = {}
        if mr[0]["stages"]:
            for k in mr[0]["stages"].keys():
                st_avg[k] = round(float(np.mean([r["stages"][k] for r in mr])), 2)
        summary[m] = {"1x": s1, "16x": s16, "theta_end_mean": th, "stage_trajectory": st_avg}
        print(
            f"  [{m:28s}] 1x={s1['mean']:5.2f}% (+/-{s1['std']:4.2f}%) | "
            f"16x={s16['mean']:5.2f}% (+/-{s16['std']:4.2f}%, CI {s16['t_ci95']}) | "
            f"theta_end={th:.3f} | traj={st_avg}",
            flush=True,
        )

    out = {"seeds": seeds, "results": summary, "elapsed_s": round(time.time() - t0, 1)}
    out_path = ROOT / "results" / "cleanup_step8_long_delay_curriculum.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Item 8 results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
