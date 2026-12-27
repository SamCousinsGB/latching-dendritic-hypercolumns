"""
Exploratory Suite 4b (Separate from Frozen Suite 4):
Controls for the Optimizer Confound (Adam vs LDH Fixed Local Step-Size Ratios).

Trains HybridBackpropLDHColumn (exact LDH forward pass + Hab-LTD + homeostasis + W1 row renormalization)
using exact PyTorch BPTT gradients with plain SGD and LDH's exact fixed per-layer step-size ratios:
  W1 : 1.80, W2 : 0.28, b2 : 0.08, W3 : 0.022, b3 : 0.008
scaled by ONE tuned global scalar `alpha` (tuned on 9501..9506), evaluated on 12001..12020 (n=20)
under both ldh_pg and reward_likelihood at K=2 XOR (1x).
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

from dendritic_learning.stats_utils import summarize_exact_t
from rev_suite4_fresh12001_prereg import (
    Suite4RoutedNet, HybridBackpropLDHColumn, make_task_bank, gen_ep_with_oracle, paired_with_tost, apply_holm
)


class FixedRatioSGDHybridNet(Suite4RoutedNet):
    """Exact HybridBackpropLDHColumn with plain SGD using LDH's exact per-layer step-size ratios * alpha."""
    def __init__(self, d_in=128, n_hyper=38, alpha=0.05, signal="ldh_pg", col_batch=1, seed=0):
        self.alpha = float(alpha)
        super().__init__(d_in=d_in, n_hyper=n_hyper, K=2, arch="hybrid_bp_ldh", d_hid=0, lr=alpha, signal=signal, col_batch=col_batch, n_passes=1, seed=seed)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            c = HybridBackpropLDHColumn(self.d_in, d_out=2)
            self.cols[h] = c
            a = self.alpha
            self.opts[h] = torch.optim.SGD([
                {"params": [c.W1], "lr": 1.80 * a},
                {"params": [c.W2], "lr": 0.28 * a},
                {"params": [c.b2], "lr": 0.08 * a},
                {"params": [c.W3], "lr": 0.022 * a},
                {"params": [c.b3], "lr": 0.008 * a},
            ])
        return self.cols[h], self.opts[h]


def worker_sgd(args):
    tag, sig, alpha, B, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank("K2_xor", seed=seed)
    m = FixedRatioSGDHybridNet(128, 38, alpha=alpha, signal=sig, col_batch=B, seed=seed)
    curve = m.train_and_eval_ck(rules, "K2_xor", [1], n_eval=n_eval, eval_seed=999000 + seed * 100)
    return {"tag": tag, "seed": seed, "acc": curve["1x"]}


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503, 9504, 9505, 9506]
    fresh_n20 = list(range(12001, 12021))
    print("=" * 116, flush=True)
    print("EXPLORATORY SUITE 4b: HYBRID BP-LDH WITH PLAIN SGD + LDH EXACT STEP-SIZE RATIOS (1 GLOBAL ALPHA)", flush=True)
    print("=" * 116, flush=True)

    alphas = [0.005, 0.02, 0.05, 0.15, 0.50, 1.00]
    bs = [1, 4]
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        tjobs = [(f"sgd_{sig}_a{a}_B{B}", sig, a, B, s, 400) for sig in ["ldh_pg", "reward_likelihood"] for a in alphas for B in bs for s in tune_seeds[:3]]
        tres = list(ex.map(worker_sgd, tjobs))
        winners, full_grid = {}, {}
        for sig in ["ldh_pg", "reward_likelihood"]:
            tbl = {}
            cfgs = [(f"sgd_{sig}_a{a}_B{B}", sig, a, B) for a in alphas for B in bs]
            for c in cfgs:
                tbl[c[0]] = round(float(np.mean([r["acc"] for r in tres if r["tag"] == c[0]])), 2)
            full_grid[sig] = tbl
            best_c = max(cfgs, key=lambda c: tbl[c[0]])
            winners[sig] = best_c
            print(f"  [TUNE {sig:18s}] {best_c[0]:28s} -> {tbl[best_c[0]]:6.2f}%", flush=True)

        bjobs = [(sig, sig, c[2], c[3], s, 800) for sig, c in winners.items() for s in fresh_n20]
        bres = list(ex.map(worker_sgd, bjobs))

    s4_path = ROOT / "results" / "rev_suite4_fresh12001_prereg.json"
    ldh_ref = json.loads(s4_path.read_text(encoding="utf-8"))["ldh_fresh_ref"]["K2_xor_1x_n20"]["per_unit"] if s4_path.exists() else None
    summary, paired = {}, {}
    for sig in ["ldh_pg", "reward_likelihood"]:
        vals = [r["acc"] for r in sorted([x for x in bres if x["tag"] == sig], key=lambda x: x["seed"])]
        summary[sig] = summarize_exact_t(vals)
        if ldh_ref is not None:
            paired[sig] = paired_with_tost(ldh_ref, vals, margin=2.0)
        st = summary[sig]
        print(f"  [BLIND n=20] sgd_fixed_ratio_{sig:18s}: {st['mean']:6.2f}% {st['t_ci95']}", flush=True)
    if paired:
        apply_holm(paired)

    out = {
        "note": "Exploratory optimizer control (plain SGD with LDH exact step-size ratios W1:1.80 W2:0.28 b2:0.08 W3:0.022 b3:0.008 * alpha).",
        "seeds_n20": fresh_n20,
        "selected": {k: v[0] for k, v in winners.items()},
        "full_tuning_grid": full_grid,
        "blind_n20": summary,
        "paired_vs_ldh_n20": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite4b_sgd_fixed_ratio_exploratory.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
