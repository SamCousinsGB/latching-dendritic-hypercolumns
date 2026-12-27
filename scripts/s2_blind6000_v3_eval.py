import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning import HierarchicalDendriticCircuit
from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp
from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    make_adversarial_swapped_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.benchmarks.continual_shifts import (
    build_lifetime_shift_schedule,
    generate_shift_episode,
)
from s2_p4a_scaling_probe import (
    summarize,
    make_multirule_128d_bank,
    generate_multirule_128d_episode,
)

torch.set_num_threads(8)


def run_llat_retest_5seeds(seeds5):
    """Formal n=5 retest of provisionally cut L_lat (no_lat_comp) across 100 unbroken shifts (Stage 2 Gate 1 follow-up)."""
    print("\n--- FINALIZING PROVISIONAL PRUNE: L_lat (no_lat_comp) 5-SEED 100-SHIFT RETEST (SEEDS 5001..5005) ---", flush=True)
    out = {}
    for mode in ("full", "no_lat_comp"):
        q4s, nov_q4s = [], []
        for s in seeds5:
            torch.manual_seed(s)
            sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=s)
            sub_cache = {}
            m = HierarchicalDendriticCircuit(M=8, d_in=48, n_graded=2, active_event_hab=True, mode=mode)
            end_accs, is_rev = [], []
            for item in sched:
                rid = item["rule_id"]
                if rid not in sub_cache:
                    sub_cache[rid] = make_random_subspaces(48, seed=s + 1000 * (rid + 1))
                subs = sub_cache[rid]
                for _ in range(450):
                    seq, target, t_dec, _, _, _, _ = generate_shift_episode(8, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                    run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                ev = [run_episode_cpp(m, *generate_shift_episode(8, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, n_threads=8) for _ in range(15)]
                end_accs.append(100.0 * sum(ev) / len(ev))
                is_rev.append(item["is_revisit"])
            q4 = end_accs[-25:]
            nov4 = [a for a, rv in zip(q4, is_rev[-25:]) if not rv]
            q4s.append(sum(q4) / len(q4))
            nov_q4s.append(sum(nov4) / len(nov4))
        out[mode] = {"q4_end_acc": summarize(q4s), "novel_q4_end_acc": summarize(nov_q4s)}
        print(f"  [L_lat 5-seed 100-shift | {mode:12s}] Q4={out[mode]['q4_end_acc']['mean']:5.1f}% +/- {out[mode]['q4_end_acc']['std']:4.1f}% | Novel Q4={out[mode]['novel_q4_end_acc']['mean']:5.1f}%", flush=True)
    return out


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v3_p4a.json").read_text(encoding="utf-8"))
    tune_seeds = proto["seed_partition"]["stage2_tuning_seeds"]      # 5001..5005
    blind_seeds = proto["seed_partition"]["stage2_blind_eval_seeds"]  # 6001..6020
    out_path = ROOT / "results" / "s2_blind6000_v3_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116, flush=True)
    print(f"STAGE 2 FRESH BLIND EVALUATION (SEEDS {blind_seeds[0]}..{blind_seeds[-1]}) | FROZEN v3 (1-STEP WTA CORTICAL HYPERCOLUMNS)", flush=True)
    print("=" * 116, flush=True)

    report = {"blind_seeds": blind_seeds, "llat_5seed_retest": {}, "v3_48d_headline_20seeds": {}, "v3_128d_8rule_1M_10seeds": {}}

    # 1. Finalize L_lat provisional prune on n=5 tuning seeds (5001..5005)
    report["llat_5seed_retest"] = run_llat_retest_5seeds(tune_seeds)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 2. Fresh Blind 20-Seed (6001..6020) Headline 48D XOR for Frozen v3 (1-step WTA, H=1 & H=60 1.05M)
    for label, H in [("v3_1stepWTA_18K_H1", 1), ("v3_1stepWTA_1M_H60", 60)]:
        t0 = time.time()
        c1, c16, cp, csw = [], [], [], []
        n_params = 0
        for s in blind_seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = CorticalHypercolumnNetworkV3(M=8, d_in=48, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
            n_params = m.count_active_forward_params()
            for _ in range(1500):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(8, subs, d_in=48, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            e1 = [run_episode_v3_cpp(m, *generate_streaming_episode(8, subs, d_in=48, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=8)[0] for _ in range(40)]
            e16 = [run_episode_v3_cpp(m, *generate_streaming_episode(8, subs, d_in=48, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False, n_threads=8)[0] for _ in range(40)]
            # Permuted cue order eval
            ep_perm = []
            for _ in range(40):
                seq, target, t_dec, _, _, _, _ = generate_shift_episode(8, subs, invert_target=False, cue_order=(2, 0, 1))
                ep_perm.append(run_episode_v3_cpp(m, seq, target, t_dec, train=False, n_threads=8)[0])
            # Adversarial Swap
            sw_subs = make_adversarial_swapped_subspaces(subs)
            for _ in range(700):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(8, sw_subs, d_in=48, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            esw = [run_episode_v3_cpp(m, *generate_streaming_episode(8, sw_subs, d_in=48, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=8)[0] for _ in range(40)]
            c1.append(100.0 * sum(e1) / len(e1)); c16.append(100.0 * sum(e16) / len(e16))
            cp.append(100.0 * sum(ep_perm) / len(ep_perm)); csw.append(100.0 * sum(esw) / len(esw))
        report["v3_48d_headline_20seeds"][label] = {
            "H": H, "params": n_params, "write_sparsity_pct": round(100.0 * (1.0 - 1.0 / H), 2),
            "1x": summarize(c1), "16x": summarize(c16), "perm": summarize(cp), "swap": summarize(csw),
            "elapsed_s": round(time.time() - t0, 1),
        }
        r = report["v3_48d_headline_20seeds"][label]
        print(
            f"  [BLIND 20-SEED {label:20s} ({n_params:9,d}p)] "
            f"1x={r['1x']['mean']:5.1f}% (med {r['1x']['median']:5.1f}%) | "
            f"16x={r['16x']['mean']:5.1f}% | Perm={r['perm']['mean']:5.1f}% | Swap={r['swap']['mean']:5.1f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3. Fresh Blind 10-Seed (6001..6010) 128D 8-Rule Simultaneous Binding (H=1 28K vs H=38 1.06M!)
    for label, H in [("v3_1stepWTA_128d_H1", 1), ("v3_1stepWTA_128d_1M_H38", 38)]:
        t0 = time.time()
        a3s, a48s = [], []
        n_params = 0
        for s in blind_seeds[:10]:
            torch.manual_seed(s)
            rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
            m = CorticalHypercolumnNetworkV3(M=8, d_in=128, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
            n_params = m.count_active_forward_params()
            a3 = 50.0
            for ep in range(1, 4801):
                seq, target, t_dec = generate_multirule_128d_episode(8, rules, d_in=128, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                if ep == 3000:
                    ev3 = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(8, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=8)[0] for _ in range(60)]
                    a3 = 100.0 * sum(ev3) / len(ev3)
            ev48 = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(8, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=8)[0] for _ in range(80)]
            a3s.append(a3); a48s.append(100.0 * sum(ev48) / len(ev48))
        report["v3_128d_8rule_1M_10seeds"][label] = {
            "H": H, "params": n_params, "write_sparsity_pct": round(100.0 * (1.0 - 1.0 / H), 2),
            "acc_at_3000": summarize(a3s), "acc_at_4800": summarize(a48s),
            "elapsed_s": round(time.time() - t0, 1),
        }
        r = report["v3_128d_8rule_1M_10seeds"][label]
        print(
            f"  [BLIND 10-SEED {label:24s} ({n_params:9,d}p)] "
            f"@3k={r['acc_at_3000']['mean']:5.1f}% +/- {r['acc_at_3000']['std']:4.1f}% | "
            f"@4.8k={r['acc_at_4800']['mean']:5.1f}% +/- {r['acc_at_4800']['std']:4.1f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved fresh Stage 2 blind evaluation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
