import json
import math
import random
from pathlib import Path


def bootstrap_ci95(vals, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return lo, hi


def cohens_d(a, b):
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / max(1, na - 1)
    vb = sum((x - mb) ** 2 for x in b) / max(1, nb - 1)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    return (ma - mb) / (pooled + 1e-12)


def exact_paired_sign_flip_p(a, b):
    """Exact two-sided paired sign-flip permutation p-value (valid for any sample size n!)."""
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs))
    n = len(diffs)
    total = 1 << n
    ge = 0
    for mask in range(total):
        s = 0.0
        for i in range(n):
            s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
        if abs(s) >= obs - 1e-12:
            ge += 1
    return ge / total


def main():
    p10 = json.loads(Path("results/proof_01_10seeds.json").read_text(encoding="utf-8"))
    p02 = json.loads(Path("results/proof_02_multiseed_ablations.json").read_text(encoding="utf-8"))
    p00 = json.loads(Path("results/p0_fair_5seed_baselines.json").read_text(encoding="utf-8"))

    stats = {"v2_10seed_ci95": {}, "paired_vs_baselines_5seed": [], "ablation_effect_sizes_3seed": []}

    print("=" * 116)
    print("FORMAL STATISTICAL ANALYSIS: 95% BOOTSTRAP CIs, COHEN'S d, AND EXACT PAIRED PERMUTATION TESTS")
    print("=" * 116)

    print("\n1. v2 10-Seed 95% Bootstrap Confidence Intervals:")
    for k, d in p10["summary"].items():
        lo, hi = bootstrap_ci95(d["values"])
        stats["v2_10seed_ci95"][k] = {"mean": d["mean"], "std": d["std"], "ci95": [lo, hi]}
        print(f"  {k:18s}: {d['mean']:5.2f}% +/- {d['std']:4.2f}%  | 95% CI: [{lo:5.2f}%, {hi:5.2f}%]")

    # Paired comparisons on seeds 2026..2030 (n=5) against P0 converged baselines
    v2_5 = p10["seeds"][:5]
    v2_xor_16 = [r["xor_4.5x"]["greedy_16x"] for r in v2_5]
    v2_xor_sw = [r["xor_4.5x"]["swap_greedy"] for r in v2_5]
    v2_kv_16 = [r["kv_recall"]["greedy_16x"] for r in v2_5]

    print("\n2. Paired Comparisons (v2 vs Converged Baselines, n=5 matched seeds 2026..2030):")
    for b in p00["xor_4.5x"]:
        b16 = [r["16x"] for r in b["seeds"]]
        bsw = [r["swap"] for r in b["seeds"]]
        d16 = cohens_d(v2_xor_16, b16)
        p16 = exact_paired_sign_flip_p(v2_xor_16, b16)
        dsw = cohens_d(v2_xor_sw, bsw)
        psw = exact_paired_sign_flip_p(v2_xor_sw, bsw)
        row = {"task": "xor_4.5x", "baseline": b["label"], "delta_16x": sum(v2_xor_16)/5 - sum(b16)/5, "cohens_d_16x": d16, "p_16x": p16, "delta_swap": sum(v2_xor_sw)/5 - sum(bsw)/5, "cohens_d_swap": dsw, "p_swap": psw}
        stats["paired_vs_baselines_5seed"].append(row)
        print(f"  XOR vs {b['label']:34s} | d16x={row['delta_16x']:+6.2f}% (d={d16:+6.2f}, p={p16:.4f}) | dSwap={row['delta_swap']:+6.2f}% (d={dsw:+6.2f}, p={psw:.4f})")

    for b in p00["kv_recall_4.5x"]:
        b16 = [r["16x"] for r in b["seeds"]]
        d16 = cohens_d(v2_kv_16, b16)
        p16 = exact_paired_sign_flip_p(v2_kv_16, b16)
        row = {"task": "kv_recall", "baseline": b["label"], "delta_16x": sum(v2_kv_16)/5 - sum(b16)/5, "cohens_d_16x": d16, "p_16x": p16}
        stats["paired_vs_baselines_5seed"].append(row)
        print(f"  KV  vs {b['label']:34s} | d16x={row['delta_16x']:+6.2f}% (d={d16:+6.2f}, p={p16:.4f})")

    print("\n3. Ablation Effect Sizes (Cohen's d vs Full v2 on 16x, n=3 matched seeds):")
    full_45 = [r["16x"] for r in p02[0]["seeds"]]
    for entry in p02[1:10]:
        vals = [r["16x"] for r in entry["seeds"]]
        d = cohens_d(full_45, vals)
        delta = sum(full_45)/3 - sum(vals)/3
        stats["ablation_effect_sizes_3seed"].append({"desc": entry["desc"], "delta_16x": -delta, "cohens_d": d})
        print(f"  {entry['desc']:42s} | delta_16x={-delta:+6.2f}% | Cohen's d = {d:6.2f}")

    out = Path("results/p1_formal_stats.json")
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSaved formal statistics to {out}")


if __name__ == "__main__":
    main()
