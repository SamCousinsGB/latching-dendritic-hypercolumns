"""
Fair Tuning Check for Simple EEG Linear Baselines on Pure 48D 100-Shift Real EEG (S051..S109, N=49):
Tunes strictly on tuning seeds 9501..9503, then evaluates winners on exact blind seeds 11001..11010
and pairs them against v3.3 H=1 (from v33_fresh_eeg_s51_s109_blind11001.json):
  1. Sliding-window Ridge: window in {30, 60, 120, 240} x lam in {1.0, 10.0, 50.0}
  2. Exponentially-discounted Ridge (RLS / forgetting factor): gamma in {0.95, 0.98, 0.99, 0.995} x lam in {1.0, 10.0, 50.0}
  3. Online Logistic Regression: lr in {0.03, 0.08, 0.15, 0.30, 0.60} x wd in {0.0, 0.002, 0.005, 0.02}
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

from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from cleanup_step2_simple_baselines import RidgeLast60, OnlineLogReg, extract_trial_vec
from cleanup_step6_fresh_eeg_s51_s109 import get_fresh, fmt_48


class DiscountedRidge:
    """Online exponentially-weighted Ridge regression: minimizes sum_t gamma^(T-t) (w^T x_t - y_t)^2 + lam ||w||^2."""
    def __init__(self, d_in=48, gamma=0.98, lam=10.0):
        self.d = d_in
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.A = np.zeros((d_in + 1, d_in + 1), dtype=np.float64)
        self.b = np.zeros(d_in + 1, dtype=np.float64)
        self.w = np.zeros(d_in + 1, dtype=np.float64)
        self._dirty = False

    def update(self, x, y):
        xb = np.empty(self.d + 1, dtype=np.float64)
        xb[: self.d] = x
        xb[self.d] = 1.0
        t = 1.0 if int(y) == 1 else -1.0
        self.A *= self.gamma
        self.b *= self.gamma
        self.A += np.outer(xb, xb)
        self.b += t * xb
        self._dirty = True

    def predict(self, x):
        if self._dirty:
            reg = np.eye(self.d + 1, dtype=np.float64) * self.lam
            reg[self.d, self.d] = 1e-4
            self.w = np.linalg.solve(self.A + reg, self.b)
            self._dirty = False
        s = float(np.dot(self.w[: self.d], x) + self.w[self.d])
        return 1 if s >= 0.0 else 0


def worker_eeg_simple(args):
    fam, cfg, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())
    rng = torch.Generator().manual_seed(seed + 1001)
    erng = torch.Generator().manual_seed(seed + 9001)
    npr = np.random.default_rng(seed + 505)
    order = (npr.permutation(sids).tolist() + npr.permutation(sids).tolist())[:100]
    shifts = [(s, k % 2) for k, s in enumerate(order)]

    if fam == "ridge_win":
        clf = RidgeLast60(48, window=cfg["win"], lam=cfg["lam"])
    elif fam == "ridge_exp":
        clf = DiscountedRidge(48, gamma=cfg["gamma"], lam=cfg["lam"])
    elif fam == "logreg":
        clf = OnlineLogReg(48, lr=cfg["lr"], wd=cfg["wd"])
    else:
        raise ValueError(fam)

    accs = []
    for s, flip in shifts:
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        for _ in range(8):
            for i in torch.randperm(len(Xtr), generator=rng).tolist():
                clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
        cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        accs.append(100.0 * sum(cs) / len(cs))
    return {"fam": fam, "cfg": cfg, "seed": seed, "all": float(np.mean(accs)), "q1": float(np.mean(accs[:25])), "q4": float(np.mean(accs[75:]))}


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(11001, 11011))
    print("=" * 114, flush=True)
    print("FAIR TUNING OF SIMPLE LINEAR EEG RIVALS (TUNE 9501..9503 -> BLIND 11001..11010, PURE 48D 100-SHIFT)", flush=True)
    print("=" * 114, flush=True)

    grids = {
        "ridge_win": [{"win": w, "lam": l} for w in [30, 60, 120, 240] for l in [1.0, 10.0, 50.0]],
        "ridge_exp": [{"gamma": g, "lam": l} for g in [0.95, 0.98, 0.99, 0.995] for l in [1.0, 10.0, 50.0]],
        "logreg":    [{"lr": lr, "wd": wd} for lr in [0.03, 0.08, 0.15, 0.30, 0.60] for wd in [0.0, 0.002, 0.005, 0.02]],
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        tjobs = [(fam, cfg, s) for fam, cfgs in grids.items() for cfg in cfgs for s in tune_seeds]
        tres = list(ex.map(worker_eeg_simple, tjobs))

        winners = {}
        for fam, cfgs in grids.items():
            best_c, best_q4 = None, -1.0
            for cfg in cfgs:
                q4s = [r["q4"] for r in tres if r["fam"] == fam and r["cfg"] == cfg]
                mu = float(np.mean(q4s))
                if mu > best_q4:
                    best_q4, best_c = mu, cfg
            winners[fam] = {"cfg": best_c, "tune_q4": round(best_q4, 2)}
            print(f"  [TUNE WINNER {fam:10s}] cfg={best_c} -> tune Q4={best_q4:.2f}%", flush=True)

        bjobs = [(fam, winners[fam]["cfg"], s) for fam in winners for s in blind_seeds]
        bres = list(ex.map(worker_eeg_simple, bjobs))

    eeg_ref = json.loads((ROOT / "results" / "v33_fresh_eeg_s51_s109_blind11001.json").read_text(encoding="utf-8"))
    v33_q4 = eeg_ref["p2_100shift_pure_48d"]["v33_H1"]["q4"]["per_unit"]

    blind_sum = {}
    paired = {}
    print(f"\n--- BLIND 10-SEED COMPARISON VS v3.3 H=1 (Q4 = {np.mean(v33_q4):.2f}%) ---", flush=True)
    for fam in ["ridge_win", "ridge_exp", "logreg"]:
        rr = sorted([r for r in bres if r["fam"] == fam], key=lambda x: x["seed"])
        blind_sum[fam] = {
            "selected_cfg": winners[fam]["cfg"],
            "q1": summarize_exact_t([r["q1"] for r in rr]),
            "q4": summarize_exact_t([r["q4"] for r in rr]),
            "all": summarize_exact_t([r["all"] for r in rr]),
        }
        paired[f"v33_vs_{fam}_tuned_Q4"] = paired_tests(v33_q4, [r["q4"] for r in rr])
    ht = holm_bonferroni({k: v["p_paired_t"] for k, v in paired.items()})
    hs = holm_bonferroni({k: v["p_signflip"] for k, v in paired.items()})
    for k in paired:
        paired[k]["p_t_holm"] = ht[k]
        paired[k]["p_sf_holm"] = hs[k]

    for fam in ["ridge_win", "ridge_exp", "logreg"]:
        st = blind_sum[fam]["q4"]
        pt = paired[f"v33_vs_{fam}_tuned_Q4"]
        print(f"  [{fam:10s} {str(winners[fam]['cfg']):30s}] Q1={blind_sum[fam]['q1']['mean']:5.2f}% -> Q4={st['mean']:5.2f}% (CI {st['t_ci95']}) | v3.3 minus rival={pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e} p_sf={pt['p_sf_holm']:.4f}", flush=True)

    out = {
        "tune_seeds": tune_seeds,
        "blind_seeds": blind_seeds,
        "v33_H1_ref": eeg_ref["p2_100shift_pure_48d"]["v33_H1"],
        "tuning_winners": winners,
        "blind_results": blind_sum,
        "paired_vs_v33_H1_Q4": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_eeg_tuned_simple_rivals_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved tuned simple EEG rivals in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
