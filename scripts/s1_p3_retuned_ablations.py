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
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp

torch.set_num_threads(8)


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mu = sum(s) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in s) / max(1, n - 1))
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    q25 = s[int(0.25 * (n - 1))]
    q75 = s[int(0.75 * (n - 1))]
    # Exact Student-t 95% confidence interval (no narrow percentile bootstrap at small n)
    t_crit_table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 20: 2.093}
    t_crit = t_crit_table.get(n, 2.093)
    half_w = t_crit * sd / math.sqrt(max(1, n))
    return {
        "n": n,
        "mean": round(mu, 2),
        "std": round(sd, 2),
        "t_ci95": [round(mu - half_w, 2), round(mu + half_w, 2)],
        "median": round(med, 2),
        "iqr": [round(q25, 2), round(q75, 2)],
        "per_seed": [round(v, 2) for v in vals],
    }


def eval_mode_one_seed(mode, seed, dist_amp, n_graded=2, hp_overrides=None, M=16, neps=1500):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = HierarchicalDendriticCircuit(
        M=M, d_in=48, mode=mode, hp_overrides=hp_overrides,
        n_graded=n_graded, active_event_hab=True, device="cpu",
    )
    for _ in range(neps):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
            M, subs, d_in=48, min_gap=3, max_gap=6, distractor_amp=dist_amp
        )
        run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)

    def eval_gap(gmin, gmax, n_ev=40):
        accs = [
            run_episode_cpp(
                m, *generate_streaming_episode(M, subs, d_in=48, min_gap=gmin, max_gap=gmax, distractor_amp=dist_amp)[:3],
                train=False, n_threads=8,
            )
            for _ in range(n_ev)
        ]
        return 100.0 * sum(accs) / len(accs)

    a1 = eval_gap(3, 6)
    a16 = eval_gap(50, 70)
    p_c, p_e, p_d = measure_subspace_energy(m.W1, subs)
    return a1, a16, p_c + p_e, p_d


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))
    n_graded = int(proto.get("locked_v21_n_graded", 2))
    dev_seed = 2026
    heldout_seeds_10 = proto["seed_partition"]["final_blind_eval_seeds"][:10]
    heldout_seeds_5 = heldout_seeds_10[:5]
    headline_modes = {
        "full", "leaky_control", "no_latch", "no_traces", "no_sahp",
        "no_hab_ltd", "no_sst", "no_sleep", "no_self_shunt", "no_pv_norm", "no_shunt_no_pv",
    }
    out_path = ROOT / "results" / "s1_p3_retuned_ablations_blind4001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Lightweight 3-point LR/gain retuning grid strictly on tuning seed 2026
    grid = [
        ("0.6x_lr", {"apical_lr": 1.08, "apical_gain": 1.80}),
        ("1.0x_default", {}),
        ("1.5x_lr", {"apical_lr": 2.70, "apical_gain": 3.20}),
    ]

    # Full repaired ablation matrix (leaky_control replaces memoryless bare; Self-Shunt & PV split + pair!)
    ablations = [
        ("full", "Full v2 Unified Dendritic"),
        ("leaky_control", "Leaky-Integrator Recurrent Control (no latch/WTA/hab/shunt/trunks)"),
        ("no_latch", "No NMDA Plateau Latch + WTA"),
        ("no_traces", "No Temporal Eligibility Traces (ret_p=0, e_decay=0 only)"),
        ("no_sahp", "No Endogenous SK sAHP Reset"),
        ("no_hab_ltd", "No Volley Hill Hab-LTD"),
        ("no_theta_homeo", "No Adaptive Threshold Homeostasis"),
        ("no_sst", "No Martinotti SST Tonic Cancellation"),
        ("no_sleep", "No Zero-Buffer Unipolar SWR Sleep"),
        ("no_self_shunt", "Single Ablation: No Dendritic Self-Shunt"),
        ("no_pv_norm", "Single Ablation: No L4 PV Normalization"),
        ("no_shunt_no_pv", "Pairwise Ablation: No Self-Shunt + No L4 PV"),
        ("no_trunk", "No Oblique Ca2+ Coincidence Trunks"),
        ("no_lat_comp", "No Lower-Triangular Lateral Inhibition (L_lat)"),
    ]

    regimes = [
        ("dist_4.5x", 2.65),
        ("dist_1.0x", 1.25),
    ]

    report = {"dev_tune_seed": dev_seed, "heldout_seeds_headline": heldout_seeds_10, "heldout_seeds_secondary": heldout_seeds_5, "regimes": {}}

    for reg_key, dist_amp in regimes:
        print("=" * 116, flush=True)
        print(f"STAGE 1 P3 RETUNED ABLATIONS | REGIME: {reg_key} (distractor_amp={dist_amp}) | 10 SEEDS HEADLINE / 5 SECONDARY", flush=True)
        print("=" * 116, flush=True)
        reg_rows = {}
        for mode, label in ablations:
            t0 = time.time()
            # 1. Select best LR/gain strictly on dev_seed (skip grid for 'full' to preserve locked v2!)
            if mode == "full":
                best_tag, best_ov = "1.0x_default", {}
            else:
                best_score = -1.0
                best_tag, best_ov = "1.0x_default", {}
                for tag, ov in grid:
                    d1, d16, _, _ = eval_mode_one_seed(mode, dev_seed, dist_amp, n_graded=n_graded, hp_overrides=ov, M=8, neps=1000)
                    sc = 0.5 * (d1 + d16)
                    if sc > best_score:
                        best_score = sc
                        best_tag, best_ov = tag, ov

            # 2. Evaluate locked best_ov across 10 blind held-out seeds (headline) or 5 (secondary)
            eval_seeds = heldout_seeds_10 if mode in headline_modes else heldout_seeds_5
            r1, r16, rtask, rdist = [], [], [], []
            for s in eval_seeds:
                a1, a16, pt, pd = eval_mode_one_seed(mode, s, dist_amp, n_graded=n_graded, hp_overrides=best_ov, M=16, neps=1500)
                r1.append(a1); r16.append(a16); rtask.append(pt); rdist.append(pd)

            row = {
                "label": label,
                "best_grid_tag": best_tag,
                "hp_override": best_ov,
                "1x": summarize(r1),
                "16x": summarize(r16),
                "task_energy": summarize(rtask),
                "dist_energy": summarize(rdist),
                "elapsed_s": round(time.time() - t0, 1),
            }
            reg_rows[mode] = row
            report["regimes"][reg_key] = reg_rows
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"  {mode:16s} [{best_tag:12s}] | 1x: {row['1x']['median']:5.1f}% (IQR {row['1x']['iqr']}) | "
                f"16x: {row['16x']['median']:5.1f}% (IQR {row['16x']['iqr']}) | "
                f"DistE: {row['dist_energy']['median']:4.1f}% ({row['elapsed_s']:.0f}s)",
                flush=True,
            )

    print(f"\nSaved P3 retuned ablations to {out_path}", flush=True)


if __name__ == "__main__":
    main()
