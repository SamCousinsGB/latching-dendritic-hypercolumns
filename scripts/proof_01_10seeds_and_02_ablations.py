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
    make_random_subspaces,
    measure_subspace_energy,
)
from stage1b_multiseed import mean_std, run_seed


def run_ablation_mode_seed(mode, seed, distractor_amp=2.65, num_episodes=1500):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, "cpu", seed=seed)
    model = HierarchicalDendriticCircuit(M=48, d_in=48, mode=mode, device="cpu")
    acc_hist = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
            48, subs, 48, 3, 6, distractor_amp=distractor_amp
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=20)
        acc_hist.append(ep_acc)

    def eval_gap(g0, g1):
        accs = []
        for _ in range(100):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
                48, subs, 48, g0, g1, distractor_amp=distractor_amp
            )
            for t_idx in range(len(seq)):
                is_dec = t_idx == t_dec
                model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=False)
                if is_dec:
                    accs.append((model.last_act == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    g1 = eval_gap(3, 6)
    g16 = eval_gap(50, 70)
    pc, pe, pd = measure_subspace_energy(model.W1, subs)
    return {"seed": seed, "train": 100.0 * sum(acc_hist[-100:]) / 100.0, "1x": g1, "16x": g16, "task_e": pc + pe, "dist_e": pd}


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)

    # ==========================================================================
    # PART 1: EXTEND 5 SEEDS (2026..2030) -> FULL 10 SEEDS (2026..2035)
    # ==========================================================================
    p1_existing = Path("results/stage1b_multiseed.json")
    all_seeds = json.loads(p1_existing.read_text(encoding="utf-8"))["seeds"] if p1_existing.exists() else []
    done_ids = {r["seed"] for r in all_seeds}
    out_10 = Path("results/proof_01_10seeds.json")

    print("=" * 124)
    print("PROOF #1: 10-SEED STATISTICAL VALIDATION OF UNIFIED v2 (seeds 2026..2035)")
    print("=" * 124)
    for s in range(2026, 2036):
        if s in done_ids:
            r = next(x for x in all_seeds if x["seed"] == s)
            print(
                f"  [cached] Seed {s} | 4.5x: {r['xor_4.5x']['greedy_1x']:5.1f}% (16x:{r['xor_4.5x']['greedy_16x']:5.1f}%, Sw:{r['xor_4.5x']['swap_greedy']:5.1f}%) | "
                f"1.0x: {r['xor_1.0x']['greedy_1x']:5.1f}% (16x:{r['xor_1.0x']['greedy_16x']:5.1f}%) | "
                f"Mix: {r['xor_mixed']['greedy_1x']:5.1f}% (16x:{r['xor_mixed']['greedy_16x']:5.1f}%) | "
                f"KV: {r['kv_recall']['greedy_1x']:5.1f}% (16x:{r['kv_recall']['greedy_16x']:5.1f}%)",
                flush=True,
            )
            continue
        r = run_seed(s)
        all_seeds.append(r)
        out_10.write_text(json.dumps({"seeds": all_seeds}, indent=2), encoding="utf-8")
        print(
            f"  [new]    Seed {s} | 4.5x: {r['xor_4.5x']['greedy_1x']:5.1f}% (16x:{r['xor_4.5x']['greedy_16x']:5.1f}%, Sw:{r['xor_4.5x']['swap_greedy']:5.1f}%) | "
            f"1.0x: {r['xor_1.0x']['greedy_1x']:5.1f}% (16x:{r['xor_1.0x']['greedy_16x']:5.1f}%) | "
            f"Mix: {r['xor_mixed']['greedy_1x']:5.1f}% (16x:{r['xor_mixed']['greedy_16x']:5.1f}%) | "
            f"KV: {r['kv_recall']['greedy_1x']:5.1f}% (16x:{r['kv_recall']['greedy_16x']:5.1f}%) | {r['elapsed_s']:5.1f}s",
            flush=True,
        )

    summary_10 = {}
    metric_specs = [
        ("xor_4.5x_train", [r["xor_4.5x"]["train"] for r in all_seeds]),
        ("xor_4.5x_1x", [r["xor_4.5x"]["greedy_1x"] for r in all_seeds]),
        ("xor_4.5x_16x", [r["xor_4.5x"]["greedy_16x"] for r in all_seeds]),
        ("xor_4.5x_swap", [r["xor_4.5x"]["swap_greedy"] for r in all_seeds]),
        ("xor_1.0x_train", [r["xor_1.0x"]["train"] for r in all_seeds]),
        ("xor_1.0x_1x", [r["xor_1.0x"]["greedy_1x"] for r in all_seeds]),
        ("xor_1.0x_16x", [r["xor_1.0x"]["greedy_16x"] for r in all_seeds]),
        ("xor_mixed_1x", [r["xor_mixed"]["greedy_1x"] for r in all_seeds]),
        ("xor_mixed_16x", [r["xor_mixed"]["greedy_16x"] for r in all_seeds]),
        ("kv_recall_1x", [r["kv_recall"]["greedy_1x"] for r in all_seeds]),
        ("kv_recall_16x", [r["kv_recall"]["greedy_16x"] for r in all_seeds]),
    ]
    print("\n  10-SEED SUMMARY (Mean +/- SD [Min..Max]):")
    for k, vals in metric_specs:
        mu, sd = mean_std(vals)
        summary_10[k] = {"mean": mu, "std": sd, "min": min(vals), "max": max(vals), "values": vals}
        print(f"    {k:18s}: {mu:5.2f}% +/- {sd:4.2f}%  [{min(vals):5.1f}% .. {max(vals):5.1f}%]", flush=True)
    out_10.write_text(json.dumps({"seeds": all_seeds, "summary": summary_10}, indent=2), encoding="utf-8")

    # ==========================================================================
    # PART 2: MULTI-SEED ABLATIONS (3 SEEDS) + BARE BASELINE + PAIRWISE INTERACTION
    # ==========================================================================
    print("\n" + "=" * 124)
    print("PROOF #2: 3-SEED ABLATIONS + STRIPPED BARE BASELINE + SHUNTING INTERACTION (seeds 2026..2028)")
    print("=" * 124)
    abl_seeds = [2026, 2027, 2028]
    abl_specs = [
        ("full", 2.65, "Full v2 (4.5x)"),
        ("bare", 2.65, "Bare Stripped Network (ALL bio off, 4.5x)"),
        ("no_latch", 2.65, "No NMDA Plateau Latch (4.5x)"),
        ("no_sahp", 2.65, "No Endogenous SK sAHP (4.5x)"),
        ("no_hab_ltd", 2.65, "No Volley Hab-LTD (4.5x)"),
        ("no_theta_homeo", 2.65, "No Threshold Homeostasis (4.5x)"),
        ("no_sst", 2.65, "No Martinotti SST (4.5x)"),
        ("no_sleep", 2.65, "No Unipolar SWR Sleep (4.5x)"),
        ("no_trunk", 2.65, "No Oblique Trunks (4.5x)"),
        ("no_shunt_no_pv", 2.65, "Interaction: No Self-Shunt + No PV (4.5x)"),
        ("full", 1.25, "Full v2 (1.0x Iso-Energetic)"),
        ("bare", 1.25, "Bare Stripped Network (ALL bio off, 1.0x)"),
        ("no_sst", 1.25, "No Martinotti SST (1.0x)"),
        ("no_shunt_no_pv", 1.25, "Interaction: No Self-Shunt + No PV (1.0x)"),
    ]
    out_abl = Path("results/proof_02_multiseed_ablations.json")
    abl_results = []
    for mode, damp, desc in abl_specs:
        t0 = time.time()
        s_rows = [run_ablation_mode_seed(mode, s, distractor_amp=damp, num_episodes=1500) for s in abl_seeds]
        m1, sd1 = mean_std([r["1x"] for r in s_rows])
        m16, sd16 = mean_std([r["16x"] for r in s_rows])
        md, sdd = mean_std([r["dist_e"] for r in s_rows])
        entry = {
            "mode": mode, "distractor_amp": damp, "desc": desc,
            "1x_mean": m1, "1x_std": sd1, "16x_mean": m16, "16x_std": sd16,
            "dist_mean": md, "dist_std": sdd, "seeds": s_rows, "elapsed_s": time.time() - t0,
        }
        abl_results.append(entry)
        out_abl.write_text(json.dumps(abl_results, indent=2), encoding="utf-8")
        print(
            f"  {desc:42s} | 1x: {m1:5.1f}% +/- {sd1:4.1f}% | 16x: {m16:5.1f}% +/- {sd16:4.1f}% | "
            f"Dist: {md:4.1f}% +/- {sdd:3.1f}% | {entry['elapsed_s']:5.1f}s",
            flush=True,
        )

    print(f"\nProof #1 & #2 complete! Saved to {out_10} and {out_abl}")


if __name__ == "__main__":
    main()
