"""
v3.3 Fresh Blind Suite Step 1 (n=10 untouched blind seeds 11001..11010):
  - Part A: v3.3 H=1 single-task core (48D XOR 1x, 16x, Perm, Swap + 7-Click T-Maze, 800 eval trials/seed).
  - Part B: v3.3 single-model causal ablations at 4.5x AND true 1.0x (1x & 16x, 800 eval trials/seed):
            full_v33, no_latch, no_sahp, no_sahp_ext_reset, no_hab_ltd, no_traces, no_sleep, no_theta_homeo, no_trunk.
  - Part C: 100-Shift & 300-Shift 48D XOR on EXACT SAME paired blind seeds 11001..11010:
            v3.3 H=32 (100sh & 300sh), v3.3 H=1 (100sh & 300sh), ALL 6 tuned GRU baselines (CBP, LN+WD, L2 Init,
            PPO-GRU, Plain GRU, Shrink&Perturb, B=48, Shift 0=1,200), plus architectural controls linear_cols H=32
            and gru_cols H=32 (1x = 450 eps/shift, 1-bit RL & CE).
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
from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    make_adversarial_swapped_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.benchmarks.continual_shifts import build_lifetime_shift_schedule, generate_shift_episode
from dendritic_learning.benchmarks.tmaze_cue_accum import make_tmaze_subspaces, generate_tmaze_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from cleanup_step2_simple_baselines import SubspaceLinearColumns
from cleanup_step1_5_7_v32_core_suite import worker_part_c as _v32_worker_part_c
from cleanup_routed_gru_columns import RoutedGRUHypercolumns

ABL_MAP = {
    "full_v33": 0,
    "no_latch": 1,
    "no_hab_ltd": 2,
    "no_traces": 4,
    "no_trunk": 8,
    "no_theta_homeo": 32,
    "no_sahp": 0,
    "no_sahp_ext_reset": 0,
    "no_sleep": 0,
}


def make_v33(M, d_in, n_hyper, d_pyr_per_h=16, units_per_col=20, variant="full_v33"):
    m = CorticalHypercolumnNetworkV3(
        M=M, d_in=d_in, n_hyper=n_hyper, d_pyr_per_h=d_pyr_per_h, units_per_col=units_per_col,
        use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    m.ablation_flags = ABL_MAP.get(variant, 0)
    if variant in ("no_sahp", "no_sahp_ext_reset"):
        m.sahp_k = 1e9
        m.sahp_decay = 0.0
    return m


def run_v33_step(m, seq, tgt, td, variant="full_v33", train=True):
    if variant == "no_sahp_ext_reset":
        m.m1.zero_(); m.a_wta.fill_(0.02); m.c_sahp.zero_()
        m.P_W1.zero_(); m.E_hebb_W1.zero_(); m.E_hab_W1.zero_()
    slp = 10**9 if variant == "no_sleep" else 20
    return run_episode_v3_cpp(m, seq, tgt, td, train=train, sleep_interval=slp, n_threads=1)[0]


def worker_part_a(seed):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    subs_sw = make_adversarial_swapped_subspaces(subs)
    m = make_v33(4, 48, 1)
    for _ in range(2400):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)

    def ev_xor(su, mg, xg, perm=False):
        cs = []
        for _ in range(200):  # 200 * 4 = 800 eval trials
            if perm:
                seq, tgt, td, *_ = generate_shift_episode(4, su, invert_target=False, cue_order=(2, 0, 1))
            else:
                seq, tgt, td, *_ = generate_streaming_episode(4, su, min_gap=mg, max_gap=xg, distractor_amp=2.65)
            cs.append(run_episode_v3_cpp(m, seq, tgt, td, train=False, n_threads=1)[0])
        return round(100.0 * sum(cs) / len(cs), 2)

    a1, a16, aperm = ev_xor(subs, 3, 6), ev_xor(subs, 48, 96), ev_xor(subs, 3, 6, perm=True)
    for _ in range(800):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs_sw, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    aswap = ev_xor(subs_sw, 3, 6)

    torch.manual_seed(seed + 50000)
    tm_subs = make_tmaze_subspaces(48, seed=seed)
    m_tm = make_v33(4, 48, 1)
    for _ in range(2400):
        seq, tgt, td, *_ = generate_tmaze_episode(4, tm_subs, n_cues=7, distractor_amp=0.0)
        run_episode_v3_cpp(m_tm, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    tm_ev = [
        run_episode_v3_cpp(m_tm, *generate_tmaze_episode(4, tm_subs, n_cues=7, distractor_amp=0.0)[:3], train=False, n_threads=1)[0]
        for _ in range(200)
    ]
    return {"seed": seed, "1x": a1, "16x": a16, "perm": aperm, "swap": aswap, "tmaze_7click": round(100.0 * sum(tm_ev) / len(tm_ev), 2)}


def worker_part_b(args):
    variant, dist_label, dist_amp, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = make_v33(4, 48, 1, variant=variant)
    for _ in range(1800):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=dist_amp)
        run_v33_step(m, seq, tgt, td, variant, train=True)

    def ev(mg, xg):
        cs = [
            run_v33_step(m, *generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=dist_amp)[:3], variant, train=False)
            for _ in range(200)
        ]
        return round(100.0 * sum(cs) / len(cs), 2)

    return {"variant": variant, "dist": dist_label, "seed": seed, "1x": ev(3, 6), "16x": ev(48, 96)}


def worker_part_c_v33(args):
    mode, n_shifts, seed, bcfg = args
    if mode not in ("v33_H1", "v33_H32", "gru_cols_1bit_rl", "gru_cols_ce"):
        return _v32_worker_part_c((mode, n_shifts, seed, bcfg))

    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    logs = []
    if mode in ("v33_H1", "v33_H32"):
        H = 1 if mode == "v33_H1" else 32
        m = make_v33(4, 48, H)
        for item in sched:
            subs = get_sub(item["rule_id"])
            hist = []
            g50 = 50.0
            for ep in range(1, 451):
                seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                acc, _ = run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
                hist.append(acc)
                if ep == 50:
                    ev50 = [run_episode_v3_cpp(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, n_threads=1)[0] for _ in range(10)]
                    g50 = 100.0 * sum(ev50) / len(ev50)
            ev_end = [run_episode_v3_cpp(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, n_threads=1)[0] for _ in range(16)]
            logs.append({"shift": item["shift_idx"], "is_rev": item["is_revisit"], "auc": 100.0 * sum(hist) / len(hist), "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end)})
    else:
        sig = "1bit_rl" if mode == "gru_cols_1bit_rl" else "ce"
        lr = 3e-3 if sig == "1bit_rl" else 1e-2
        rg = RoutedGRUHypercolumns(48, n_hyper=32, d_hid=48, r_rank=3, lr=lr, signal=sig, seed=seed)
        for item in sched:
            subs = get_sub(item["rule_id"])
            hist = []
            g50 = 50.0
            for ep in range(1, 451):
                seq, tgt, td, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                hist.append(rg.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True))
                if ep == 50:
                    c50 = []
                    for _ in range(40):
                        es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                        c50.append(rg.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
                    g50 = 100.0 * sum(c50) / len(c50)
            ce_end = []
            for _ in range(64):
                es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                ce_end.append(rg.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
            logs.append({"shift": item["shift_idx"], "is_rev": item["is_revisit"], "auc": 100.0 * sum(hist) / len(hist), "g50": g50, "end": 100.0 * sum(ce_end) / len(ce_end)})

    ends = [x["end"] for x in logs]
    q1 = float(np.mean(ends[:25]))
    q4 = float(np.mean(ends[-25:]))
    nov_q4 = float(np.mean([x["end"] for x in logs[-25:] if not x["is_rev"]]))
    rev_all = [x["g50"] for x in logs if x["is_rev"]]
    nov_all = [x["g50"] for x in logs if not x["is_rev"]]
    rev_ic = [x["g50"] for x in logs[:32] if x["is_rev"]]
    nov_ic = [x["g50"] for x in logs[:32] if not x["is_rev"]]
    return {
        "mode": f"{mode}_{n_shifts}sh", "seed": seed,
        "shift0": round(ends[0], 2), "q1": round(q1, 2), "q4": round(q4, 2),
        "q4_minus_q1": round(q4 - q1, 2), "novel_q4": round(nov_q4, 2),
        "sav_g50_ic": round(float(np.mean(rev_ic) - np.mean(nov_ic)) if rev_ic else 0.0, 2),
        "sav_g50": round(float(np.mean(rev_all) - np.mean(nov_all)) if rev_all else 0.0, 2),
    }


def main():
    t0 = time.time()
    seeds = list(range(11001, 11011))
    bcfg_all = json.loads((ROOT / "configs" / "baselines_tuned_100shift.json").read_text(encoding="utf-8"))["winners"]
    print("=" * 116, flush=True)
    print("v3.3 FRESH BLIND SUITE STEP 1: CORE + ABLATIONS (4.5x & 1.0x) + 100/300-SHIFT (n=10 BLIND 11001..11010)", flush=True)
    print("=" * 116, flush=True)

    # Part A & B (C++ AVX2, 12 thermal-safe workers, cached to ckpt_v33_step1_partAB.json)
    abl_variants = ["full_v33", "no_latch", "no_sahp", "no_sahp_ext_reset", "no_hab_ltd", "no_traces", "no_sleep", "no_theta_homeo", "no_trunk"]
    dists = [("4.5x", 2.65), ("1.0x", 1.25)]
    ckpt_ab = ROOT / "results" / "ckpt_v33_step1_partAB.json"
    if ckpt_ab.exists():
        ab_cache = json.loads(ckpt_ab.read_text(encoding="utf-8"))
        rows_a, rows_b = ab_cache["rows_a"], ab_cache["rows_b"]
        print("  Loaded cached Part A & Part B from ckpt_v33_step1_partAB.json", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
            rows_a = sorted(list(ex.map(worker_part_a, seeds)), key=lambda x: x["seed"])
            rows_b = list(ex.map(worker_part_b, [(v, dl, da, s) for dl, da in dists for v in abl_variants for s in seeds]))
        ckpt_ab.write_text(json.dumps({"rows_a": rows_a, "rows_b": rows_b}, indent=2), encoding="utf-8")

    part_a = {k: summarize_exact_t([r[k] for r in rows_a]) for k in ["1x", "16x", "perm", "swap", "tmaze_7click"]}
    print("\n--- PART A: v3.3 H=1 CORE + T-MAZE (800 eval trials, n=10 blind 11001..11010) ---", flush=True)
    for k, st in part_a.items():
        print(f"  [{k:12s}] {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, med={st['median']:5.2f}%, CI {st['t_ci95']}, min={st['min']:5.2f}%)", flush=True)

    part_b = {}
    part_b_paired = {}
    for dl, _ in dists:
        part_b[dl] = {}
        part_b_paired[dl] = {}
        print(f"\n--- PART B: v3.3 ABLATIONS AT {dl} (800 eval trials, n=10 blind 11001..11010) ---", flush=True)
        for v in abl_variants:
            rr = sorted([r for r in rows_b if r["dist"] == dl and r["variant"] == v], key=lambda x: x["seed"])
            part_b[dl][v] = {"1x": summarize_exact_t([r["1x"] for r in rr]), "16x": summarize_exact_t([r["16x"] for r in rr])}
        ref = part_b[dl]["full_v33"]["1x"]["per_unit"]
        for v in abl_variants[1:]:
            part_b_paired[dl][f"full_vs_{v}"] = paired_tests(ref, part_b[dl][v]["1x"]["per_unit"])
        ht = holm_bonferroni({k: v["p_paired_t"] for k, v in part_b_paired[dl].items()})
        hs = holm_bonferroni({k: v["p_signflip"] for k, v in part_b_paired[dl].items()})
        for k in part_b_paired[dl]:
            part_b_paired[dl][k]["p_t_holm"] = ht[k]
            part_b_paired[dl][k]["p_sf_holm"] = hs[k]
        for v in abl_variants:
            s1, s16 = part_b[dl][v]["1x"], part_b[dl][v]["16x"]
            if v == "full_v33":
                print(f"  [{v:18s}] 1x={s1['mean']:5.2f}% (CI {s1['t_ci95']}) | 16x={s16['mean']:5.2f}%", flush=True)
            else:
                pt = part_b_paired[dl][f"full_vs_{v}"]
                print(f"  [{v:18s}] 1x={s1['mean']:5.2f}% ({pt['mean_diff']:+5.2f}%, p_t={pt['p_t_holm']:.2e}, p_sf={pt['p_sf_holm']:.4f}) | 16x={s16['mean']:5.2f}%", flush=True)

    # Part C: 100/300-Shift (C++ v3.3 + all 6 tuned GRU baselines + linear_cols + gru_cols 1x on EXACT SAME 11001..11010)
    c_jobs = []
    for s in seeds:
        c_jobs.append(("v33_H32", 300, s, None))
        c_jobs.append(("v33_H1",  300, s, None))
        c_jobs.append(("v33_H32", 100, s, None))
        c_jobs.append(("v33_H1",  100, s, None))
        c_jobs.append(("linear_cols_H32", 100, s, None))
        c_jobs.append(("gru_cols_1bit_rl", 100, s, None))
        c_jobs.append(("gru_cols_ce", 100, s, None))
        for bfam in ["cbp", "ln_wd", "l2_init", "ppo", "plain", "sp"]:
            c_jobs.append((bfam, 100, s, bcfg_all[bfam]))

    ckpt_c = ROOT / "results" / "ckpt_v33_step1_partC.jsonl"
    rows_c = []
    done_c = set()
    if ckpt_c.exists():
        for line in ckpt_c.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec["mode"].endswith("sh"):
                    rec["mode"] = f"{rec['mode']}_{rec.get('n_shifts', 100)}sh"
                rows_c.append(rec)
                done_c.add((rec["mode"], rec["seed"]))
    # Longest-job-first scheduling (interleaving PyTorch GRU baselines with C++ 300sh jobs) at 20 workers
    priority = {
        ("ppo", 100): 0, ("v33_H32", 300): 1, ("v33_H1", 300): 2,
        ("cbp", 100): 3, ("ln_wd", 100): 4, ("l2_init", 100): 5, ("plain", 100): 6, ("sp", 100): 7,
        ("v33_H32", 100): 8, ("v33_H1", 100): 9, ("gru_cols_1bit_rl", 100): 10, ("gru_cols_ce", 100): 11, ("linear_cols_H32", 100): 12,
    }
    rem_c = sorted([j for j in c_jobs if (f"{j[0]}_{j[1]}sh", j[2]) not in done_c], key=lambda j: (priority.get((j[0], j[1]), 99), j[2]))
    print(f"\n--- PART C: 100/300-SHIFT PAIRED BLIND 11001..11010 ({len(rem_c)}/{len(c_jobs)} remaining, 12 workers) ---", flush=True)
    if rem_c:
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(worker_part_c_v33, j) for j in rem_c]
            dn = len(done_c)
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                if not r["mode"].endswith("sh"):
                    r["mode"] = f"{r['mode']}_{r.get('n_shifts', 100)}sh"
                rows_c.append(r)
                with ckpt_c.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                dn += 1
                if dn % 10 == 0 or dn == len(c_jobs):
                    print(f"  [PartC {dn:3d}/{len(c_jobs)}] {time.time()-t0:6.1f}s | latest={r['mode']} s={r['seed']} Q4={r['q4']}%", flush=True)

    modes_c = sorted(set(r["mode"] for r in rows_c))
    part_c = {}
    for mc in modes_c:
        rr = sorted([r for r in rows_c if r["mode"] == mc], key=lambda x: x["seed"])
        part_c[mc] = {k: summarize_exact_t([r[k] for r in rr]) for k in ["shift0", "q1", "q4", "q4_minus_q1", "novel_q4", "sav_g50_ic", "sav_g50"]}
    ref_q4 = part_c["v33_H32_100sh"]["q4"]["per_unit"]
    part_c_paired = {}
    for b in ["cbp_100sh", "ln_wd_100sh", "l2_init_100sh", "ppo_100sh", "plain_100sh", "sp_100sh", "linear_cols_H32_100sh", "gru_cols_1bit_rl_100sh", "gru_cols_ce_100sh"]:
        part_c_paired[f"v33H32_vs_{b}_Q4"] = paired_tests(ref_q4, part_c[b]["q4"]["per_unit"])
    ht = holm_bonferroni({k: v["p_paired_t"] for k, v in part_c_paired.items()})
    hs = holm_bonferroni({k: v["p_signflip"] for k, v in part_c_paired.items()})
    for k in part_c_paired:
        part_c_paired[k]["p_t_holm"] = ht[k]
        part_c_paired[k]["p_sf_holm"] = hs[k]

    for mc in ["v33_H32_100sh", "v33_H32_300sh", "v33_H1_100sh", "v33_H1_300sh", "cbp_100sh", "ln_wd_100sh", "l2_init_100sh", "ppo_100sh", "plain_100sh", "sp_100sh", "linear_cols_H32_100sh", "gru_cols_1bit_rl_100sh", "gru_cols_ce_100sh"]:
        st = part_c[mc]
        print(f"  [{mc:24s}] S0={st['shift0']['mean']:5.1f}% | Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% (CI {st['q4']['t_ci95']}) | NovQ4={st['novel_q4']['mean']:5.2f}% | RevIC={st['sav_g50_ic']['mean']:+5.2f}%", flush=True)

    out = {
        "model": "v3.3 (v3.2 minus SST)",
        "blind_seeds": seeds,
        "part_a_core_tmaze": part_a,
        "part_b_ablations": part_b,
        "part_b_paired": part_b_paired,
        "part_c_continual_100_300": part_c,
        "part_c_paired": part_c_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_core_and_ablations_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved v3.3 Step 1 results in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
