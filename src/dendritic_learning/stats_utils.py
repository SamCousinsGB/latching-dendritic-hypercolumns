"""
Exact statistical reporting utilities for pre-paper clean-up (Item 7):
  - Exact Student-t 95% CIs (scipy.stats.t.ppf(0.975, df=n-1); NEVER hard-coded 1.96!)
  - Paired Student t-test
  - Exact two-sided paired sign-flip permutation test (exhaustive 2^n for n<=16; 100,000 MC flips for n>16)
  - Holm-Bonferroni family-wise error rate correction
"""

import itertools
import math
import numpy as np
from scipy import stats


def summarize_exact_t(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = int(len(arr))
    mean = float(arr.mean()) if n > 0 else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 2),
        "std": round(sd, 2),
        "se": round(se, 2),
        "median": round(float(np.median(arr)), 2) if n > 0 else 0.0,
        "t_crit_95": round(tcrit, 4),
        "t_ci95": [round(mean - tcrit * se, 2), round(mean + tcrit * se, 2)],
        "min": round(float(arr.min()), 2) if n > 0 else 0.0,
        "max": round(float(arr.max()), 2) if n > 0 else 0.0,
        "per_unit": [round(float(x), 2) for x in arr],
    }


def paired_tests(a, b, seed=0):
    """
    Compare paired arrays a vs b (diff = a - b).
    Returns mean_diff, exact Student-t 95% CI on diff, paired t-test p-value,
    and two-sided exact sign-flip permutation p-value.
    """
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    assert len(xa) == len(xb) and len(xa) >= 2
    d = xa - xb
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    if sd == 0.0:
        p_t = 1.0 if md == 0.0 else 0.0
    else:
        _, p_t = stats.ttest_rel(xa, xb)
        p_t = float(p_t)

    obs = abs(md)
    if n <= 16:
        # Exact exhaustive 2^n sign-flip permutation test
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs @ d) / n)
        p_sf = float(np.mean(perm_means >= obs - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        n_mc = 100000
        # Chunked vectorized sign flips
        ge = 0
        chunk = 10000
        for _ in range(n_mc // chunk):
            s = rng.choice([-1.0, 1.0], size=(chunk, n))
            pm = np.abs((s @ d) / n)
            ge += int(np.sum(pm >= obs - 1e-12))
        p_sf = (ge + 1.0) / (n_mc + 1.0)

    return {
        "n": n,
        "mean_diff": round(md, 2),
        "diff_t_ci95": [round(md - tcrit * se, 2), round(md + tcrit * se, 2)],
        "p_paired_t": float(f"{p_t:.6g}"),
        "p_signflip": float(f"{p_sf:.6g}"),
    }


def holm_bonferroni(p_dict):
    """Apply Holm-Bonferroni correction to a dict {label: p_value}, returning {label: p_holm}."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = float(f"{running_max:.6g}")
    return adj
