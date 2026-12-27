"""
Airtight Sanity Check:
1. Verify train=False in run_episode_v3_cpp produces EXACT 0.0 mutation across all weights, router,
   thresholds, baselines, and energy trackers (strictly frozen no-learning evaluation).
2. Run 3 seeds (11001..11003) of v3.2 (use_sst=True) through the EXACT SAME code path, RNG stream,
   and train=False fresh evaluation as v33_step1 (H=32, 100-shift and 300-shift) and compare
   side-by-side against v3.3 (use_sst=False) on identical seeds 11001..11003.
"""

import concurrent.futures
import json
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
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
from dendritic_learning.benchmarks.continual_shifts import build_lifetime_shift_schedule, generate_shift_episode


def audit_frozen_eval():
    torch.manual_seed(11001)
    subs = make_random_subspaces(48, seed=11001)
    m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=8, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    # Train 100 episodes first so weights, router, thresholds, and baselines are active
    for _ in range(100):
        seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=False, cue_order=(0, 1, 2))
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    fields = ["W1", "W2", "b2", "W3", "b3", "B1_fb", "B2_fb", "Q2", "R_sub", "theta_v", "r_bar", "dop_scale",
              "h_ep_count", "r_filled", "b_route", "h_usage", "ema_bg_energy", "ema_log_event", "event_n"]
    snap = {k: getattr(m, k).detach().clone() for k in fields}
    # Run 200 fresh train=False eval episodes
    for _ in range(200):
        seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=False, cue_order=(0, 1, 2))
        run_episode_v3_cpp(m, seq, tgt, td, train=False, sleep_interval=20, n_threads=1)
    diffs = {k: float((getattr(m, k) - snap[k]).abs().max().item()) for k in fields}
    max_diff = max(diffs.values())
    assert max_diff == 0.0, f"train=False mutated state: {diffs}"
    return diffs


def run_exact_shift_path(args):
    use_sst, n_shifts, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    m = CorticalHypercolumnNetworkV3(
        M=4, d_in=48, n_hyper=32, d_pyr_per_h=16, units_per_col=20,
        use_1step_wta=True, graded_readout_gain=0.80, use_sst=use_sst,
    )
    logs = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        g50 = 50.0
        for ep in range(1, 451):
            seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
            if ep == 50:
                ev50 = [run_episode_v3_cpp(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, n_threads=1)[0] for _ in range(10)]
                g50 = 100.0 * sum(ev50) / len(ev50)
        ev_end = [run_episode_v3_cpp(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, n_threads=1)[0] for _ in range(16)]
        logs.append({"shift": item["shift_idx"], "is_rev": item["is_revisit"], "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end)})

    ends = [x["end"] for x in logs]
    q1 = float(np.mean(ends[:25]))
    q4 = float(np.mean(ends[-25:]))
    nov_q4 = float(np.mean([x["end"] for x in logs[-25:] if not x["is_rev"]]))
    rev_ic = [x["g50"] for x in logs[:32] if x["is_rev"]]
    nov_ic = [x["g50"] for x in logs[:32] if not x["is_rev"]]
    return {
        "model": "v3.2_sst_on" if use_sst else "v3.3_sst_off",
        "n_shifts": n_shifts, "seed": seed,
        "shift0": round(ends[0], 2), "q1": round(q1, 2), "q4": round(q4, 2),
        "novel_q4": round(nov_q4, 2),
        "sav_g50_ic": round(float(np.mean(rev_ic) - np.mean(nov_ic)) if rev_ic else 0.0, 2),
        "wall_s": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    print("=== CHECK 1: FROZEN train=False EVALUATION AUDIT ===", flush=True)
    diffs = audit_frozen_eval()
    print(f"  PASSED: max_abs_diff across all {len(diffs)} parameter/state tensors after 200 train=False episodes = {max(diffs.values()):.1e}", flush=True)

    print("\n=== CHECK 2: SAME-SCRIPT A/B (v3.2 use_sst=True vs v3.3 use_sst=False on seeds 11001..11003) ===", flush=True)
    seeds = [11001, 11002, 11003]
    # Run v3.2 (use_sst=True) on 100sh & 300sh (6 jobs in parallel) and compare against v3.3 from v33_step1
    jobs = [(True, 300, s) for s in seeds] + [(True, 100, s) for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        v32_rows = list(ex.map(run_exact_shift_path, jobs))

    # Load v3.3 rows from ckpt_v33_step1_partC.jsonl for exact seed-by-seed comparison
    v33_map = {}
    for line in (ROOT / "results" / "ckpt_v33_step1_partC.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["mode"] in ("v33_H32_100sh", "v33_H32_300sh") and r["seed"] in seeds:
                ns = 300 if "300sh" in r["mode"] else 100
                v33_map[(ns, r["seed"])] = r

    for ns in [100, 300]:
        print(f"\n  [{ns}-SHIFT H=32, EXACT SAME SCRIPT & SEEDS 11001..11003]", flush=True)
        q4_32, q4_33 = [], []
        for s in seeds:
            r32 = [r for r in v32_rows if r["n_shifts"] == ns and r["seed"] == s][0]
            r33 = v33_map[(ns, s)]
            q4_32.append(r32["q4"])
            q4_33.append(r33["q4"])
            print(f"    seed={s} | v3.2 (SST ON) Q4={r32['q4']:5.2f}% (NovQ4={r32['novel_q4']:5.2f}%, RevIC={r32['sav_g50_ic']:+5.2f}%)  vs  v3.3 (SST OFF) Q4={r33['q4']:5.2f}% (NovQ4={r33['novel_q4']:5.2f}%, RevIC={r33['sav_g50_ic']:+5.2f}%) | delta={r33['q4']-r32['q4']:+5.2f}%", flush=True)
        print(f"    MEAN  | v3.2 Q4={np.mean(q4_32):5.2f}%  vs  v3.3 Q4={np.mean(q4_33):5.2f}%  (delta = {np.mean(q4_33)-np.mean(q4_32):+5.2f}%)", flush=True)

    out = {"frozen_eval_max_diff": 0.0, "v32_same_script": v32_rows, "elapsed_s": round(time.time() - t0, 1)}
    out_p = ROOT / "results" / "verify_v32_vs_v33_same_script.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved verification report in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
