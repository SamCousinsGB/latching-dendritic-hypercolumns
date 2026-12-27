import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s2_p4a_scaling_probe import (
    summarize,
    make_multirule_128d_bank,
    generate_multirule_128d_episode,
    compute_update_snr,
)

torch.set_num_threads(8)


def eval_task1_cpp(m, subs, M, n_eval=30, min_gap=3, max_gap=6):
    ev = [
        run_episode_v3_cpp(
            m, *generate_streaming_episode(M, subs, d_in=48, min_gap=min_gap, max_gap=max_gap, distractor_amp=2.65)[:3],
            train=False, n_threads=8,
        )[0]
        for _ in range(n_eval)
    ]
    return 100.0 * sum(ev) / len(ev)


def eval_task2_cpp(m, rules, M, n_eval=60):
    ev = [
        run_episode_v3_cpp(
            m, *generate_multirule_128d_episode(M, rules, d_in=128, distractor_amp=2.65),
            train=False, n_threads=8,
        )[0]
        for _ in range(n_eval)
    ]
    return 100.0 * sum(ev) / len(ev)


def run_p4a_suite(use_1step_wta, seeds):
    tag = "v3_hypercol_1stepWTA" if use_1step_wta else "v3_hypercol_7stepWTA"
    print(f"\n{'='*116}\nSTAGE 2 P4a SCALING PROBE ({tag}) | 1-BIT SCALAR REWARD | TUNING SEEDS {seeds}\n{'='*116}", flush=True)

    # Exact ~18K, ~100K, ~1.05M active forward params via Cortical Hypercolumn count H!
    scales_48 = [
        ("S1_18K", 1),     # ~17.4K active params
        ("S2_100K", 6),    # ~105K active params (83.3% write sparsity)
        ("S3_1M", 60),     # ~1.05M active params (98.3% write sparsity)
    ]
    scales_128 = [
        ("S1_18K", 1),     # ~27.6K active params (1 hypercolumn forced to mix 8 rules)
        ("S2_100K", 4),    # ~112K active params (4 hypercolumns -> 75.0% write sparsity)
        ("S3_1M", 38),     # ~1.06M active params (38 hypercolumns -> 97.4% write sparsity)
    ]

    res = {"tag": tag, "use_1step_wta": use_1step_wta, "task1_48d_standard": {}, "task2_128d_capacity8x": {}}

    # TASK 1: Standard 48D 3-Event XOR (4.5x)
    for label, H in scales_48:
        t0 = time.time()
        M = 8
        ep80s, a1s, a16s, snr1s, snr2s, curves = [], [], [], [], [], []
        n_params = 0
        for s in seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = CorticalHypercolumnNetworkV3(M=M, d_in=48, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=use_1step_wta)
            n_params = m.count_active_forward_params()
            ep_to_80 = 1500
            hit80 = False
            dw1_buf, dw2_buf, cv = [], [], []
            for ep in range(1, 1501):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, d_in=48, distractor_amp=2.65)
                want_dw = (200 <= ep <= 300) and (ep % 5 == 0)
                _, dws = run_episode_v3_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8, return_dw_stats=want_dw)
                if dws is not None:
                    dw1_buf.append(dws[0]); dw2_buf.append(dws[1])
                if ep in (100, 200, 350, 500, 750, 1000, 1500):
                    g = eval_task1_cpp(m, subs, M, n_eval=25)
                    cv.append([ep, round(g, 1)])
                    if not hit80 and g >= 80.0:
                        ep_to_80 = ep
                        hit80 = True
            a1 = eval_task1_cpp(m, subs, M, n_eval=40, min_gap=3, max_gap=6)
            a16 = eval_task1_cpp(m, subs, M, n_eval=40, min_gap=48, max_gap=96)
            s1, _ = compute_update_snr(dw1_buf)
            s2, _ = compute_update_snr(dw2_buf)
            ep80s.append(ep_to_80); a1s.append(a1); a16s.append(a16); snr1s.append(s1); snr2s.append(s2); curves.append(cv)

        ws = 100.0 * (1.0 - 1.0 / float(H))
        res["task1_48d_standard"][label] = {
            "H": H, "active_forward_params": n_params, "write_sparsity_pct": round(ws, 2),
            "ep_to_80": summarize(ep80s), "1x": summarize(a1s), "16x": summarize(a16s),
            "w1_update_snr": summarize(snr1s), "w2_update_snr": summarize(snr2s),
            "curves": curves, "elapsed_s": round(time.time() - t0, 1),
        }
        r = res["task1_48d_standard"][label]
        print(
            f"  [Task1 48D | {label:7s} H={H:2d} ({n_params:9,d} params, sparse={ws:4.1f}%)] "
            f"ep80={r['ep_to_80']['mean']:5.1f} | 1x={r['1x']['mean']:5.1f}% | 16x={r['16x']['mean']:5.1f}% | "
            f"SNR(W1={r['w1_update_snr']['mean']:.4f}, W2={r['w2_update_snr']['mean']:.4f}) ({r['elapsed_s']:.1f}s)",
            flush=True,
        )

    # TASK 2: Capacity-Demanding 128D 8-Rule Simultaneous Interleaved Binding (4.5x)
    for label, H in scales_128:
        t0 = time.time()
        M = 8
        a3s, a48s, purities, curves = [], [], [], []
        n_params = 0
        for s in seeds:
            torch.manual_seed(s)
            rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
            m = CorticalHypercolumnNetworkV3(M=M, d_in=128, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=use_1step_wta)
            n_params = m.count_active_forward_params()
            cv = []
            a3 = 50.0
            for ep in range(1, 4801):
                seq, target, t_dec = generate_multirule_128d_episode(M, rules, d_in=128, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                if ep in (1000, 2000, 3000, 4000, 4800):
                    g = eval_task2_cpp(m, rules, M, n_eval=60)
                    cv.append([ep, round(g, 1)])
                    if ep == 3000:
                        a3 = g
            a48 = eval_task2_cpp(m, rules, M, n_eval=80)
            # Measure routing purity across all 8 rules
            if H > 1:
                ps = []
                for r_idx in range(8):
                    cnts = {}
                    for _ in range(12):
                        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, rules[r_idx], d_in=128, distractor_amp=2.65)
                        if rules[r_idx]["invert"]: target = 1 - target
                        run_episode_v3_cpp(m, seq, target, t_dec, train=False, n_threads=8)
                        h0 = int(m.active_h[0].item())
                        cnts[h0] = cnts.get(h0, 0) + 1
                    ps.append(100.0 * max(cnts.values()) / 12.0)
                purities.append(sum(ps) / len(ps))
            else:
                purities.append(100.0)
            a3s.append(a3); a48s.append(a48); curves.append(cv)

        ws = 100.0 * (1.0 - 1.0 / float(H))
        res["task2_128d_capacity8x"][label] = {
            "H": H, "active_forward_params": n_params, "write_sparsity_pct": round(ws, 2),
            "acc_at_3000": summarize(a3s), "acc_at_4800": summarize(a48s),
            "routing_purity_pct": summarize(purities), "curves": curves, "elapsed_s": round(time.time() - t0, 1),
        }
        r = res["task2_128d_capacity8x"][label]
        print(
            f"  [Task2 128D 8-Rule | {label:7s} H={H:2d} ({n_params:9,d} params, sparse={ws:4.1f}%)] "
            f"@3k={r['acc_at_3000']['mean']:5.1f}% +/- {r['acc_at_3000']['std']:4.1f}% | "
            f"@4.8k={r['acc_at_4800']['mean']:5.1f}% +/- {r['acc_at_4800']['std']:4.1f}% | "
            f"purity={r['routing_purity_pct']['mean']:5.1f}% ({r['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Pre-Registered Gate 2 Verdict
    t1_18 = res["task1_48d_standard"]["S1_18K"]
    t1_1m = res["task1_48d_standard"]["S3_1M"]
    decades = math.log10(t1_1m["active_forward_params"] / max(1.0, t1_18["active_forward_params"]))
    ep_ratio_dec = (t1_1m["ep_to_80"]["mean"] / max(1.0, t1_18["ep_to_80"]["mean"])) ** (1.0 / max(0.1, decades))
    crit_a = (ep_ratio_dec < 3.0) and (t1_1m["1x"]["mean"] >= 85.0)

    t2_18 = res["task2_128d_capacity8x"]["S1_18K"]["acc_at_3000"]["mean"]
    t2_100 = res["task2_128d_capacity8x"]["S2_100K"]["acc_at_3000"]["mean"]
    t2_1m = res["task2_128d_capacity8x"]["S3_1M"]["acc_at_3000"]["mean"]
    gain_3k = max(t2_100, t2_1m) - t2_18
    t2_18_48 = res["task2_128d_capacity8x"]["S1_18K"]["acc_at_4800"]["mean"]
    t2_1m_48 = res["task2_128d_capacity8x"]["S3_1M"]["acc_at_4800"]["mean"]
    crit_b = gain_3k >= 3.0

    snr_18 = max(1e-6, t1_18["w1_update_snr"]["mean"])
    snr_1m = max(1e-6, t1_1m["w1_update_snr"]["mean"])
    snr_drop_dec = (snr_18 / snr_1m) ** (1.0 / max(0.1, decades))
    crit_c = snr_drop_dec <= 10.0

    res["gate2_evaluation"] = {
        "param_decades": round(decades, 3),
        "ep80_ratio_per_decade": round(ep_ratio_dec, 3),
        "crit_a_sample_efficiency_pass": crit_a,
        "task2_gain_at_3k_over_18k": round(gain_3k, 2),
        "task2_gain_at_4.8k_over_18k": round(t2_1m_48 - t2_18_48, 2),
        "crit_b_capacity_gain_pass": crit_b,
        "w1_snr_drop_per_decade": round(snr_drop_dec, 3),
        "crit_c_snr_pass": crit_c,
        "OVERALL_GATE2_PASS": bool(crit_a and crit_b and crit_c),
    }
    print(f"  ==> GATE 2 VERDICT ({tag}): {res['gate2_evaluation']}", flush=True)
    return res


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v3_p4a.json").read_text(encoding="utf-8"))
    seeds = proto["seed_partition"]["stage2_tuning_seeds"]  # 5001..5005
    out_path = ROOT / "results" / "s2_p4a_v3_hypercol_tune5001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {"seeds": seeds, "runs": {}}
    report["runs"]["v3_hypercol_1stepWTA"] = run_p4a_suite(use_1step_wta=True, seeds=seeds)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["runs"]["v3_hypercol_7stepWTA"] = run_p4a_suite(use_1step_wta=False, seeds=seeds)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved fast Stage 2 P4a results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
