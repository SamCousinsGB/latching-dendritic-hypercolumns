"""
Follow-up Ablation Check: `no_sst` on v3.2 8-Rule (1x & 2x, 800-trial) and 48D XOR 100-Shift (H=32 & H=1),
n=10 blind seeds (10001..10010), to determine whether SST helps on multi-rule / continual streams or is a
component v3.2 no longer needs (since v3.2 applies apical va2 only at t_dec).
Does NOT modify or refreeze v3.2.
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
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
from dendritic_learning.benchmarks.continual_shifts import build_lifetime_shift_schedule, generate_shift_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode


def make_no_sst_v32(M, d_in, n_hyper):
    m = CorticalHypercolumnNetworkV3(
        M=M, d_in=d_in, n_hyper=n_hyper, d_pyr_per_h=16, units_per_col=20,
        use_1step_wta=True, graded_readout_gain=0.80,
    )
    m.ablation_flags = 16  # ABL_NO_SST
    m.Q2.zero_()
    m.M2_sst.zero_()
    m.b_sst.fill_(-50.0)
    m.sst_decay = 0.0
    return m


def worker_8rule(seed):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = make_no_sst_v32(1, 128, 38)
    a1x = a2x = 50.0
    for ep in range(1, 9601):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in (4800, 9600):
            ev = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(800)]
            sc = round(100.0 * sum(ev) / len(ev), 2)
            if ep == 4800:
                a1x = sc
            else:
                a2x = sc
    return {"seed": seed, "1x": a1x, "2x": a2x}


def worker_xor100(args):
    H, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]
    m = make_no_sst_v32(4, 48, H)
    ends = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        for _ in range(450):
            seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        ev = [run_episode_v3_cpp(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, n_threads=1)[0] for _ in range(16)]
        ends.append(100.0 * sum(ev) / len(ev))
    return {"H": H, "seed": seed, "q1": round(float(np.mean(ends[:25])), 2), "q4": round(float(np.mean(ends[75:])), 2)}


def main():
    t0 = time.time()
    seeds = list(range(10001, 10011))
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        r8 = list(ex.map(worker_8rule, seeds))
        rx = list(ex.map(worker_xor100, [(H, s) for H in [32, 1] for s in seeds]))

    f3 = json.loads((ROOT / "results" / "final_fix3_v32_eff_and_1x_ablations_blind10001.json").read_text(encoding="utf-8"))
    core = json.loads((ROOT / "results" / "cleanup_v32_core_10seed_blind10001.json").read_text(encoding="utf-8"))

    r8.sort(key=lambda x: x["seed"])
    s8_1x = summarize_exact_t([r["1x"] for r in r8])
    s8_2x = summarize_exact_t([r["2x"] for r in r8])
    p8_1x = paired_tests(f3["part_a_8rule_efficiency_ablations"]["full_v32"]["1x_600"]["per_unit"], [r["1x"] for r in r8])
    p8_2x = paired_tests(f3["part_a_8rule_efficiency_ablations"]["full_v32"]["2x_1200"]["per_unit"], [r["2x"] for r in r8])

    rx32 = sorted([r for r in rx if r["H"] == 32], key=lambda x: x["seed"])
    rx1  = sorted([r for r in rx if r["H"] == 1],  key=lambda x: x["seed"])
    s32_q4 = summarize_exact_t([r["q4"] for r in rx32])
    s1_q4  = summarize_exact_t([r["q4"] for r in rx1])
    p32 = paired_tests(core["part_c_continual_100_300"]["v32_H32_100sh"]["q4"]["per_unit"], [r["q4"] for r in rx32])
    p1  = paired_tests(core["part_c_continual_100_300"]["v32_H1_100sh"]["q4"]["per_unit"],  [r["q4"] for r in rx1])

    print("=" * 108, flush=True)
    print("NO_SST FOLLOW-UP ON v3.2 (8-RULE 1x/2x & 48D XOR 100-SHIFT, n=10 blind 10001..10010)", flush=True)
    print("=" * 108, flush=True)
    print(f"  8-Rule 1x: full=89.19% vs no_sst={s8_1x['mean']:5.2f}% (CI {s8_1x['t_ci95']}) | diff={p8_1x['mean_diff']:+5.2f}% p_t={p8_1x['p_paired_t']:.4f} p_sf={p8_1x['p_signflip']:.4f}", flush=True)
    print(f"  8-Rule 2x: full=98.50% vs no_sst={s8_2x['mean']:5.2f}% (CI {s8_2x['t_ci95']}) | diff={p8_2x['mean_diff']:+5.2f}% p_t={p8_2x['p_paired_t']:.4f} p_sf={p8_2x['p_signflip']:.4f}", flush=True)
    print(f"  XOR-100 H=32 Q4: full=90.37% vs no_sst={s32_q4['mean']:5.2f}% (CI {s32_q4['t_ci95']}) | diff={p32['mean_diff']:+5.2f}% p_t={p32['p_paired_t']:.4f} p_sf={p32['p_signflip']:.4f}", flush=True)
    print(f"  XOR-100 H=1  Q4: full=85.81% vs no_sst={s1_q4['mean']:5.2f}% (CI {s1_q4['t_ci95']}) | diff={p1['mean_diff']:+5.2f}% p_t={p1['p_paired_t']:.4f} p_sf={p1['p_signflip']:.4f}", flush=True)

    out = {
        "blind_seeds": seeds,
        "8rule_no_sst": {"1x": s8_1x, "2x": s8_2x, "paired_1x_vs_full": p8_1x, "paired_2x_vs_full": p8_2x},
        "xor100_no_sst": {"H32_q4": s32_q4, "H1_q4": s1_q4, "paired_H32_vs_full": p32, "paired_H1_vs_full": p1},
        "elapsed_s": round(time.time() - t0, 1),
    }
    p = ROOT / "results" / "final_fix3b_no_sst_check_blind10001.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved in {out['elapsed_s']}s to {p}", flush=True)


if __name__ == "__main__":
    main()
