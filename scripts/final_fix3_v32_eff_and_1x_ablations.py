"""
Final Fix Item 3:
  A. Efficiency Ablations on v3.2 H=38 128D 8-Rule at 1x (600 eps/rule) and 2x (1,200 eps/rule)
     on unified 800-trial evaluation (n=10 blind seeds 10001..10010):
       full_v32, no_latch, no_hab_ltd, no_traces, no_trunk.
  B. Complete Single-Model v3.2 Causal Ablations on BOTH 4.5x (dist_amp=2.65) AND TRUE 1.0x (dist_amp=1.25)
     equal-energy distractors (1x & 16x, 800 eval trials/seed, n=10 blind seeds 10001..10010):
       full_v32, no_latch, no_sahp, no_sahp_ext_reset, no_hab_ltd, no_sst, no_traces, no_sleep, no_theta_homeo, no_trunk.
     Eliminates all Stage 1 v2.1 patchwork so Claim 4 uses strictly ONE frozen model (v3.2).
"""

import concurrent.futures
import json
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
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode

ABL_MAP = {
    "full_v32": 0,
    "no_latch": 1,
    "no_hab_ltd": 2,
    "no_traces": 4,
    "no_trunk": 8,
    "no_sst": 16,
    "no_theta_homeo": 32,
    "no_sahp": 0,
    "no_sahp_ext_reset": 0,
    "no_sleep": 0,
}


def make_v32_ablated(M, d_in, n_hyper, variant):
    m = CorticalHypercolumnNetworkV3(
        M=M, d_in=d_in, n_hyper=n_hyper, d_pyr_per_h=16, units_per_col=20,
        use_1step_wta=True, graded_readout_gain=0.80,
    )
    m.ablation_flags = ABL_MAP[variant]
    if variant in ("no_sahp", "no_sahp_ext_reset"):
        m.sahp_k = 1e9
        m.sahp_decay = 0.0
    if variant == "no_sst":
        m.Q2.zero_()
        m.M2_sst.zero_()
        m.b_sst.fill_(-50.0)
        m.sst_decay = 0.0
    return m


def run_step(m, seq, tgt, td, variant, train=True):
    if variant == "no_sahp_ext_reset":
        m.m1.zero_(); m.a_wta.fill_(0.02); m.c_sahp.zero_()
        m.P_W1.zero_(); m.E_hebb_W1.zero_(); m.E_hab_W1.zero_()
    slp = 10**9 if variant == "no_sleep" else 20
    return run_episode_v3_cpp(m, seq, tgt, td, train=train, sleep_interval=slp, n_threads=1)[0]


def worker_eff_8rule(args):
    variant, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = make_v32_ablated(M=1, d_in=128, n_hyper=38, variant=variant)
    a1x = a2x = 50.0
    for ep in range(1, 9601):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_step(m, seq, tgt, td, variant, train=True)
        if ep in (4800, 9600):
            ev = [
                run_step(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), variant, train=False)
                for _ in range(800)
            ]
            sc = round(100.0 * sum(ev) / len(ev), 2)
            if ep == 4800:
                a1x = sc
            else:
                a2x = sc
    return {"variant": variant, "seed": seed, "acc_1x": a1x, "acc_2x": a2x}


def worker_single_ablation(args):
    variant, dist_label, dist_amp, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = make_v32_ablated(M=4, d_in=48, n_hyper=1, variant=variant)
    for _ in range(1800):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=dist_amp)
        run_step(m, seq, tgt, td, variant, train=True)

    def ev(mg, xg):
        # 200 x M=4 = 800 eval trials per seed
        cs = []
        for _ in range(200):
            seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=dist_amp)
            cs.append(run_step(m, seq, tgt, td, variant, train=False))
        return round(100.0 * sum(cs) / len(cs), 2)

    return {"variant": variant, "dist": dist_label, "seed": seed, "1x": ev(3, 6), "16x": ev(48, 96)}


def main():
    t0 = time.time()
    # Quick exact parity check for ablation_flags=0 (PyTorch vs C++)
    torch.manual_seed(10001)
    subs_chk = make_random_subspaces(48, seed=10001)
    m_py = make_v32_ablated(2, 48, 1, "full_v32")
    torch.manual_seed(10001)
    m_cp = make_v32_ablated(2, 48, 1, "full_v32")
    seq_c, tgt_c, td_c, *_ = generate_streaming_episode(2, subs_chk, min_gap=3, max_gap=6, distractor_amp=2.65)
    m_py.run_episode(seq_c, tgt_c, td_c, train=False)
    run_episode_v3_cpp(m_cp, seq_c, tgt_c, td_c, train=False, n_threads=1)
    dm1 = float((m_py.m1 - m_cp.m1).abs().max().item())
    assert dm1 < 1e-5, f"Parity mismatch: {dm1}"
    print(f"Parity check (ablation_flags=0): max|dm1| = {dm1:.2e} OK", flush=True)

    seeds = list(range(10001, 10011))
    eff_variants = ["full_v32", "no_latch", "no_hab_ltd", "no_traces", "no_trunk"]
    single_variants = ["full_v32", "no_latch", "no_sahp", "no_sahp_ext_reset", "no_hab_ltd", "no_sst", "no_traces", "no_sleep", "no_theta_homeo", "no_trunk"]
    dists = [("4.5x", 2.65), ("1.0x", 1.25)]

    print("=" * 114, flush=True)
    print("FINAL FIX 3: v3.2 8-RULE EFFICIENCY ABLATIONS (1x & 2x, 800-TRIAL) + TRUE 1.0x & 4.5x ABLATIONS", flush=True)
    print("=" * 114, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        eff_rows = list(ex.map(worker_eff_8rule, [(v, s) for v in eff_variants for s in seeds]))
        single_rows = list(ex.map(worker_single_ablation, [(v, dl, da, s) for dl, da in dists for v in single_variants for s in seeds]))

    # Part A Summary
    eff_summary = {}
    eff_paired_1x = {}
    eff_paired_2x = {}
    print("\n--- PART A: v3.2 H=38 128D 8-RULE EFFICIENCY ABLATIONS (800 eval trials, n=10 blind 10001..10010) ---", flush=True)
    for v in eff_variants:
        rr = sorted([r for r in eff_rows if r["variant"] == v], key=lambda x: x["seed"])
        eff_summary[v] = {
            "1x_600": summarize_exact_t([r["acc_1x"] for r in rr]),
            "2x_1200": summarize_exact_t([r["acc_2x"] for r in rr]),
        }
    ref1 = eff_summary["full_v32"]["1x_600"]["per_unit"]
    ref2 = eff_summary["full_v32"]["2x_1200"]["per_unit"]
    for v in eff_variants[1:]:
        eff_paired_1x[f"full_vs_{v}"] = paired_tests(ref1, eff_summary[v]["1x_600"]["per_unit"])
        eff_paired_2x[f"full_vs_{v}"] = paired_tests(ref2, eff_summary[v]["2x_1200"]["per_unit"])
    for d_p in (eff_paired_1x, eff_paired_2x):
        ht = holm_bonferroni({k: v["p_paired_t"] for k, v in d_p.items()})
        hs = holm_bonferroni({k: v["p_signflip"] for k, v in d_p.items()})
        for k in d_p:
            d_p[k]["p_t_holm"] = ht[k]
            d_p[k]["p_sf_holm"] = hs[k]
    for v in eff_variants:
        s1, s2 = eff_summary[v]["1x_600"], eff_summary[v]["2x_1200"]
        if v == "full_v32":
            print(f"  [{v:12s}] 1x={s1['mean']:5.2f}% (+/-{s1['std']:4.2f}%, CI {s1['t_ci95']}) | 2x={s2['mean']:5.2f}% (+/-{s2['std']:4.2f}%, CI {s2['t_ci95']})", flush=True)
        else:
            p1, p2 = eff_paired_1x[f"full_vs_{v}"], eff_paired_2x[f"full_vs_{v}"]
            print(f"  [{v:12s}] 1x={s1['mean']:5.2f}% ({p1['mean_diff']:+5.2f}%, p_t={p1['p_t_holm']:.2e}, p_sf={p1['p_sf_holm']:.4f}) | 2x={s2['mean']:5.2f}% ({p2['mean_diff']:+5.2f}%, p_t={p2['p_t_holm']:.2e}, p_sf={p2['p_sf_holm']:.4f})", flush=True)

    # Part B Summary
    single_summary = {}
    single_paired = {}
    for dl, _ in dists:
        single_summary[dl] = {}
        single_paired[dl] = {}
        print(f"\n--- PART B: SINGLE-MODEL v3.2 ABLATIONS AT {dl} (800 eval trials, n=10 blind 10001..10010) ---", flush=True)
        for v in single_variants:
            rr = sorted([r for r in single_rows if r["dist"] == dl and r["variant"] == v], key=lambda x: x["seed"])
            single_summary[dl][v] = {
                "1x": summarize_exact_t([r["1x"] for r in rr]),
                "16x": summarize_exact_t([r["16x"] for r in rr]),
            }
        ref = single_summary[dl]["full_v32"]["1x"]["per_unit"]
        for v in single_variants[1:]:
            single_paired[dl][f"full_vs_{v}"] = paired_tests(ref, single_summary[dl][v]["1x"]["per_unit"])
        ht = holm_bonferroni({k: v["p_paired_t"] for k, v in single_paired[dl].items()})
        hs = holm_bonferroni({k: v["p_signflip"] for k, v in single_paired[dl].items()})
        for k in single_paired[dl]:
            single_paired[dl][k]["p_t_holm"] = ht[k]
            single_paired[dl][k]["p_sf_holm"] = hs[k]
        for v in single_variants:
            s1, s16 = single_summary[dl][v]["1x"], single_summary[dl][v]["16x"]
            if v == "full_v32":
                print(f"  [{v:18s}] 1x={s1['mean']:5.2f}% (+/-{s1['std']:4.2f}%, CI {s1['t_ci95']}) | 16x={s16['mean']:5.2f}% (+/-{s16['std']:4.2f}%)", flush=True)
            else:
                pt = single_paired[dl][f"full_vs_{v}"]
                print(f"  [{v:18s}] 1x={s1['mean']:5.2f}% ({pt['mean_diff']:+5.2f}%, p_t={pt['p_t_holm']:.2e}, p_sf={pt['p_sf_holm']:.4f}) | 16x={s16['mean']:5.2f}%", flush=True)

    out = {
        "model": "v3.2 (single frozen model)",
        "eval_trials_per_seed": 800,
        "blind_seeds": seeds,
        "part_a_8rule_efficiency_ablations": eff_summary,
        "part_a_paired_1x": eff_paired_1x,
        "part_a_paired_2x": eff_paired_2x,
        "part_b_single_model_ablations_45x_and_10x": single_summary,
        "part_b_paired_1x": single_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "final_fix3_v32_eff_and_1x_ablations_blind10001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Final Fix 3 results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
