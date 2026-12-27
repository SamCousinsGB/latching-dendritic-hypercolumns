import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
    measure_subspace_energy,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from exp03_iso_and_endogenous_reset import generate_mixed_episode


def mean_std(vals):
    n = len(vals)
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / max(1, n - 1)
    return mu, math.sqrt(var)


def eval_dendritic(model, subspaces, ep_fn, num_episodes=100):
    accs = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(model.M, subspaces)
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=False)
            if is_dec:
                accs.append((model.last_act == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def train_dendritic(subspaces, ep_fn, model=None, num_episodes=1500, seed=2026):
    if model is None:
        torch.manual_seed(seed)
        model = HierarchicalDendriticCircuit(M=48, d_in=48, mode="full", device="cpu")
    acc_hist = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(model.M, subspaces)
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=20)
        acc_hist.append(ep_acc)
    return model, 100.0 * sum(acc_hist[-100:]) / 100.0


def run_seed(seed):
    t0 = time.time()
    xor_subs = make_random_subspaces(48, "cpu", seed=seed)
    xor_swap = make_adversarial_swapped_subspaces(xor_subs, "cpu")
    kv_subs = make_kv_recall_subspaces(48, "cpu", seed=seed + 2000)

    # 1. 4.5x XOR + 1x/3x/8x/16x + Adversarial Swap
    fn_45 = lambda M, s: generate_streaming_episode(M, s, 48, 3, 6, distractor_amp=2.65)
    m45, tr45 = train_dendritic(xor_subs, fn_45, num_episodes=1500, seed=seed)
    g45_1x = eval_dendritic(m45, xor_subs, fn_45)
    g45_16x = eval_dendritic(m45, xor_subs, lambda M, s: generate_streaming_episode(M, s, 48, 50, 70, distractor_amp=2.65))
    pc, pe, pd = measure_subspace_energy(m45.W1, xor_subs)
    cos_b1, cos_b2 = m45.feedback_alignment_scores()
    _, sw_tr = train_dendritic(xor_swap, fn_45, model=m45, num_episodes=900)
    sw_gr = eval_dendritic(m45, xor_swap, fn_45)

    # 2. 1.0x Iso-Energetic XOR
    fn_10 = lambda M, s: generate_streaming_episode(M, s, 48, 3, 6, distractor_amp=1.25)
    m10, tr10 = train_dendritic(xor_subs, fn_10, num_episodes=1500, seed=seed)
    g10_1x = eval_dendritic(m10, xor_subs, fn_10)
    g10_16x = eval_dendritic(m10, xor_subs, lambda M, s: generate_streaming_episode(M, s, 48, 50, 70, distractor_amp=1.25))

    # 3. Mixed 0.7x..4.5x XOR
    fn_mix = lambda M, s: generate_mixed_episode(M, s, 48, 3, 6, distractor_regime="mixed")
    mmix, trmix = train_dendritic(xor_subs, fn_mix, num_episodes=1500, seed=seed)
    gmix_1x = eval_dendritic(mmix, xor_subs, fn_mix)
    gmix_16x = eval_dendritic(mmix, xor_subs, lambda M, s: generate_mixed_episode(M, s, 48, 50, 70, distractor_regime="mixed"))

    # 4. External Task: Associative Key-Value Recall (4.5x) + 16x
    fn_kv = lambda M, s: generate_kv_recall_episode(M, s, 48, 3, 6, distractor_amp=2.65)
    mkv, trkv = train_dendritic(kv_subs, fn_kv, num_episodes=1500, seed=seed)
    gkv_1x = eval_dendritic(mkv, kv_subs, fn_kv)
    gkv_16x = eval_dendritic(mkv, kv_subs, lambda M, s: generate_kv_recall_episode(M, s, 48, 50, 70, distractor_amp=2.65))

    return {
        "seed": seed,
        "xor_4.5x": {"train": tr45, "greedy_1x": g45_1x, "greedy_16x": g45_16x, "task_e": pc + pe, "dist_e": pd, "cos_b1": cos_b1, "cos_b2": cos_b2, "swap_train": sw_tr, "swap_greedy": sw_gr},
        "xor_1.0x": {"train": tr10, "greedy_1x": g10_1x, "greedy_16x": g10_16x},
        "xor_mixed": {"train": trmix, "greedy_1x": gmix_1x, "greedy_16x": gmix_16x},
        "kv_recall": {"train": trkv, "greedy_1x": gkv_1x, "greedy_16x": gkv_16x},
        "elapsed_s": time.time() - t0,
    }


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    seeds = [2026, 2027, 2028, 2029, 2030]
    out_path = Path("results/stage1b_multiseed.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_seeds = []

    print("=" * 124)
    print(f"STAGE 1B: 5-SEED STATISTICAL VALIDATION OF UNIFIED v2 DENDRITIC CIRCUIT (seeds={seeds})")
    print("=" * 124)
    for s in seeds:
        r = run_seed(s)
        all_seeds.append(r)
        out_path.write_text(json.dumps({"seeds": all_seeds}, indent=2), encoding="utf-8")
        print(
            f"  Seed {s} | 4.5x: {r['xor_4.5x']['greedy_1x']:5.1f}% (16x:{r['xor_4.5x']['greedy_16x']:5.1f}%, Sw:{r['xor_4.5x']['swap_greedy']:5.1f}%) | "
            f"1.0x: {r['xor_1.0x']['greedy_1x']:5.1f}% (16x:{r['xor_1.0x']['greedy_16x']:5.1f}%) | "
            f"Mix: {r['xor_mixed']['greedy_1x']:5.1f}% (16x:{r['xor_mixed']['greedy_16x']:5.1f}%) | "
            f"KV: {r['kv_recall']['greedy_1x']:5.1f}% (16x:{r['kv_recall']['greedy_16x']:5.1f}%) | {r['elapsed_s']:5.1f}s",
            flush=True,
        )

    summary = {}
    metrics = [
        ("xor_4.5x_1x", [r["xor_4.5x"]["greedy_1x"] for r in all_seeds]),
        ("xor_4.5x_16x", [r["xor_4.5x"]["greedy_16x"] for r in all_seeds]),
        ("xor_4.5x_swap", [r["xor_4.5x"]["swap_greedy"] for r in all_seeds]),
        ("xor_1.0x_1x", [r["xor_1.0x"]["greedy_1x"] for r in all_seeds]),
        ("xor_1.0x_16x", [r["xor_1.0x"]["greedy_16x"] for r in all_seeds]),
        ("xor_mixed_1x", [r["xor_mixed"]["greedy_1x"] for r in all_seeds]),
        ("xor_mixed_16x", [r["xor_mixed"]["greedy_16x"] for r in all_seeds]),
        ("kv_recall_1x", [r["kv_recall"]["greedy_1x"] for r in all_seeds]),
        ("kv_recall_16x", [r["kv_recall"]["greedy_16x"] for r in all_seeds]),
    ]
    print("\n" + "-" * 124)
    print("5-SEED SUMMARY (Mean +/- SD):")
    for k, vals in metrics:
        mu, sd = mean_std(vals)
        summary[k] = {"mean": mu, "std": sd, "values": vals}
        print(f"  {k:18s}: {mu:5.2f}% +/- {sd:4.2f}%")

    out_path.write_text(json.dumps({"seeds": all_seeds, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nSaved 5-seed validation to {out_path}")


if __name__ == "__main__":
    main()
