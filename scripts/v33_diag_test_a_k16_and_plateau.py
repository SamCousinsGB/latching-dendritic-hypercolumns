"""
Quick 2x2 Diagnostic for Test A (n=5 blind seeds 11001..11005, 800-trial eval, C++ v3.3):
  1. Decompose K=16 failure (4 cues vs 16 actions):
     - (A) 4 cues, K=2 actions (4-Event XOR, r_rank=4): tests 4-cue binding without 16-action exploration.
     - (B) 3 cues, K=16 actions (8 combos mapped to 8 distinct actions out of 16 outputs, chance=6.25%):
           tests 16-action 1-bit RL exploration without 4-cue binding.
  2. Diagnose K=2 random-map plateau (~88% vs 99.7% on 3-XOR):
     - Compare 3-XOR (K=2), Random balanced map (K=2), and Random balanced map (K=4) under identical
       Test A generator at 1x, 2x, 4x, 16x, and log per-rule accuracy + column utilization to tell
       whether ~88% is a true ceiling (e.g. 1/8 rule missing/unrouted) or slow convergence.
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
from dendritic_learning.stats_utils import summarize_exact_t
from prepaper_test_a_multi_action import generate_multiaction_episode


def make_diag_bank(kind, seed, d_in=128, n_rules=8):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    Q = torch.tensor(Q, dtype=torch.float32)

    if kind == "4cue_K2_xor":
        n_cues, K = 4, 2
    elif kind == "3cue_K16_decoy":
        n_cues, K = 3, 16
    elif kind == "3cue_K2_xor":
        n_cues, K = 3, 2
    elif kind == "3cue_K2_rand":
        n_cues, K = 3, 2
    elif kind == "3cue_K4_rand":
        n_cues, K = 3, 4
    else:
        raise ValueError(kind)

    rules = []
    for r in range(n_rules):
        cue_dirs = Q[:, r * n_cues : (r + 1) * n_cues].T.contiguous()
        d_start = n_rules * n_cues + r * 4
        dist_dirs = Q[:, d_start : d_start + 4].T.contiguous()
        n_combos = 1 << n_cues
        if kind in ("4cue_K2_xor", "3cue_K2_xor"):
            amap = np.array([(bin(i).count("1") + (r % 2)) % 2 for i in range(n_combos)], dtype=np.int64)
        elif kind == "3cue_K16_decoy":
            # Pick 8 distinct target actions out of K=16 outputs (1-to-1 with the 8 3-cue combos; 8 decoy actions)
            amap = rng.choice(16, size=8, replace=False).astype(np.int64)
        else:
            amap = np.tile(np.arange(K, dtype=np.int64), n_combos // K)
            rng.shuffle(amap)
        rules.append({"cue_dirs": cue_dirs, "dist_dirs": dist_dirs, "n_cues": n_cues, "K": K, "action_map": amap})
    return rules, n_cues, K


def worker_diag(args):
    kind, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules, n_cues, K = make_diag_bank(kind, seed=seed)
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, d3=K,
        r_rank=n_cues, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    # Budgets in eps/rule: 1x=600, 2x=1200, 4x=2400, 16x=9600
    cps = [600, 1200, 2400, 9600]
    curve = {}
    prev = 0
    for epr in cps:
        tot = epr * 8
        for _ in range(tot - prev):
            seq, tgt, td = generate_multiaction_episode(rules, d_in=128, distractor_amp=2.65)
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        prev = tot
        ev = [run_episode_v3_cpp(m, *generate_multiaction_episode(rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(800)]
        curve[str(epr)] = round(100.0 * sum(ev) / len(ev), 2)

    # Per-rule accuracy breakdown at 9600/rule (100 trials per rule)
    per_rule = []
    for ri in range(8):
        ev_r = [run_episode_v3_cpp(m, *generate_multiaction_episode([rules[ri]], d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(100)]
        per_rule.append(round(100.0 * sum(ev_r) / len(ev_r), 1))
    used_cols = int((m.h_ep_count[0] > 0).sum().item())
    unrouted = int(m.unrouted_episodes[0].item())
    return {
        "kind": kind, "seed": seed, "curve": curve, "per_rule_at_16x": per_rule,
        "used_cols": used_cols, "unrouted_eps": unrouted, "wall_s": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    seeds = list(range(11001, 11006))
    kinds = ["4cue_K2_xor", "3cue_K16_decoy", "3cue_K2_xor", "3cue_K2_rand", "3cue_K4_rand"]
    print("=" * 116, flush=True)
    print("TEST A DIAGNOSTIC: DECOMPOSING K=16 (4 CUES vs 16 ACTIONS) & K=2 RANDOM-MAP PLATEAU (v3.3, n=5 BLIND 11001..11005)", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(worker_diag, [(k, s) for k in kinds for s in seeds]))

    summary = {}
    for k in kinds:
        rr = sorted([r for r in rows if r["kind"] == k], key=lambda x: x["seed"])
        summary[k] = {
            "curve": {cp: summarize_exact_t([r["curve"][cp] for r in rr]) for cp in ["600", "1200", "2400", "9600"]},
            "used_cols_mean": round(float(np.mean([r["used_cols"] for r in rr])), 1),
            "per_rule_min_mean": round(float(np.mean([min(r["per_rule_at_16x"]) for r in rr])), 1),
            "per_rule_max_mean": round(float(np.mean([max(r["per_rule_at_16x"]) for r in rr])), 1),
            "raw": rr,
        }
        c = summary[k]["curve"]
        print(
            f"  [{k:15s}] 1x={c['600']['mean']:5.2f}% | 2x={c['1200']['mean']:5.2f}% | "
            f"4x={c['2400']['mean']:5.2f}% | 16x={c['9600']['mean']:5.2f}% "
            f"(CI {c['9600']['t_ci95']}) | cols={summary[k]['used_cols_mean']:.1f} | "
            f"rule min/max={summary[k]['per_rule_min_mean']:.1f}%/{summary[k]['per_rule_max_mean']:.1f}%",
            flush=True,
        )

    out = {"model": "v3.3 (v3.2 minus SST)", "blind_seeds": seeds, "summary": summary, "elapsed_s": round(time.time() - t0, 1)}
    out_p = ROOT / "results" / "v33_diag_test_a_k16_and_plateau_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Test A diagnostic in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
