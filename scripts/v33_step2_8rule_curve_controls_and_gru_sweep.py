"""
v3.3 Fresh Blind Suite Step 2 (n=10 untouched blind seeds 11001..11010, unified 800-trial eval):
  1. v3.3 H=38 128D 8-Rule learning curve (50..1,200 eps/rule: 1x, 1.5x, 2x).
  2. v3.3 H=38 efficiency ablations at 1x & 2x (no_latch, no_hab_ltd, no_traces, no_trunk).
  3. Size controls on EXACT SAME 11001..11010: v3.3 H=1 Wide (1.12M), v3.3 H=1 (28K), linear_cols H=38.
  4. Routed GRU-per-Column on EXACT SAME 11001..11010 (1x, 4x, 16x, 48x):
     - 1-bit RL (online no-replay & 4-pass within-column replay, using locked tuning configs from 9501..9503)
     - wide-tuned supervised (CE) (1-pass online & 4-pass within-column replay, using locked tuning configs from 9501..9503)
  All paired t-tests & exact 2^10 sign-flip tests (Holm-Bonferroni) compare on IDENTICAL blind seeds 11001..11010.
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
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step2_simple_baselines import SubspaceLinearColumns
from cleanup_step4b_800eval_and_replay_arm import ReplayRoutedGRUHypercolumns
from cleanup_step4c_ce_retune_and_compute import TunableCERoutedGRU

ABL_MAP = {"full_v33": 0, "no_latch": 1, "no_hab_ltd": 2, "no_traces": 4, "no_trunk": 8}


def worker_v33_curve(seed):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    ms = [400, 800, 1200, 1600, 2400, 3200, 4000, 4800, 7200, 9600]
    curve = {}
    for ep in range(1, 9601):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in ms:
            ev = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(800)]
            curve[ep] = round(100.0 * sum(ev) / len(ev), 2)
    return seed, curve


def worker_v33_eff_abl(args):
    variant, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    m.ablation_flags = ABL_MAP[variant]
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
    return {"tag": f"eff_{variant}", "seed": seed, "acc_1x": a1x, "acc_2x": a2x}


def worker_size_ctrl(args):
    variant, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    if variant == "v33_H1_28K":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
        params, clf = m.count_active_forward_params(), None
    elif variant == "v33_H1_wide_1M":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=1, d_pyr_per_h=128, units_per_col=220, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
        params, clf = m.count_active_forward_params(), None
    else:
        clf = SubspaceLinearColumns(128, n_hyper=38, r_rank=3, lr=0.25, wd=0.002, seed=seed)
        params, m = 38 * (128 + 1 + 3 * 128), None
    for _ in range(4800):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        if m is not None:
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        else:
            clf.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
    cs = []
    for _ in range(800):
        es, et, ed = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        cs.append(run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0] if m is not None else clf.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
    return {"tag": variant, "seed": seed, "params": params, "acc": round(100.0 * sum(cs) / len(cs), 2), "wall_s": round(time.time() - t0, 1)}


def worker_gru(args):
    tag, mult, signal, cfg, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    if signal == "1bit_rl":
        m = ReplayRoutedGRUHypercolumns(128, n_hyper=38, d_hid=cfg["h"], lr=cfg["lr"], signal="1bit_rl", col_batch=cfg["B"], n_passes=cfg["passes"], seed=seed)
    else:
        m = TunableCERoutedGRU(128, n_hyper=38, d_hid=cfg["h"], lr=cfg["lr"], col_batch=cfg["B"], n_passes=cfg["passes"], grad_clip=cfg["clip"], betas=cfg["betas"], eps=cfg["eps"], seed=seed)
    m.train_stream_batched(rules, 4800 * mult)
    acc = m.eval_stream(rules, n_eval=800)
    return {"tag": tag, "mult": mult, "signal": signal, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    seeds = list(range(11001, 11011))
    s4 = json.loads((ROOT / "results" / "cleanup_step4_budget_sweep_blind10001.json").read_text(encoding="utf-8"))
    s4c = json.loads((ROOT / "results" / "cleanup_step4c_ce_wide_and_compute_blind10001.json").read_text(encoding="utf-8"))
    ce1_cfg = s4c["blind_800eval_ce_wide"]["1pass"]["selected_cfg"]
    ce4_cfg = s4c["blind_800eval_ce_wide"]["4pass"]["selected_cfg"]

    print("=" * 116, flush=True)
    print("v3.3 FRESH BLIND SUITE STEP 2: 8-RULE CURVE + EFF ABLATIONS + SIZE CONTROLS + GRU SWEEP (11001..11010, 800-TRIAL)", flush=True)
    print("=" * 116, flush=True)

    # 1. C++ v3.3 curve + efficiency ablations + size controls (11 thermal-safe workers)
    with concurrent.futures.ProcessPoolExecutor(max_workers=11) as ex:
        v3_rows = sorted(list(ex.map(worker_v33_curve, seeds)), key=lambda x: x[0])
        eff_rows = list(ex.map(worker_v33_eff_abl, [(v, s) for v in ["no_latch", "no_hab_ltd", "no_traces", "no_trunk"] for s in seeds]))
        ctrl_rows = list(ex.map(worker_size_ctrl, [(v, s) for v in ["v33_H1_wide_1M", "v33_H1_28K", "linear_cols_H38"] for s in seeds]))

    v3_ms = sorted(v3_rows[0][1].keys())
    v3_curve = {ep: summarize_exact_t([r[1][ep] for r in v3_rows]) for ep in v3_ms}
    v33_1x_arr = [r[1][4800] for r in v3_rows]
    v33_2x_arr = [r[1][9600] for r in v3_rows]
    print("\n--- 1. v3.3 H=38 LEARNING CURVE (800-trial, n=10 fresh blind 11001..11010) ---", flush=True)
    for ep in v3_ms:
        st = v3_curve[ep]
        print(f"  {ep:5d} eps ({ep//8:4d}/rule): {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']})", flush=True)

    # 2. Routed GRU sweep on EXACT SAME 11001..11010 (20 workers, checkpointed)
    gru_jobs = []
    for mult in [48, 16, 4, 1]:
        rl_cfg = s4["budget_sweep"]["1bit_rl"][f"{mult}x"]
        rl_no = {"h": rl_cfg["tuned_h"], "lr": rl_cfg["tuned_lr"], "B": rl_cfg["col_batch"], "passes": 2 if rl_cfg["col_batch"] >= 16 else 1}
        rl_r4 = {"h": rl_cfg["tuned_h"], "lr": rl_cfg["tuned_lr"], "B": rl_cfg["col_batch"], "passes": 4}
        for s in seeds:
            gru_jobs.append((f"1bit_rl_noreplay_{mult}x", mult, "1bit_rl", rl_no, s))
            gru_jobs.append((f"1bit_rl_replay4_{mult}x",  mult, "1bit_rl", rl_r4, s))
            gru_jobs.append((f"ce_wide_1pass_{mult}x",    mult, "ce", ce1_cfg, s))
            gru_jobs.append((f"ce_wide_4pass_{mult}x",    mult, "ce", ce4_cfg, s))

    ckpt = ROOT / "results" / "ckpt_v33_step2_gru_sweep.jsonl"
    gru_rows = []
    done_g = set()
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                gru_rows.append(rec)
                done_g.add((rec["tag"], rec["seed"]))
    rem_g = [j for j in gru_jobs if (j[0], j[4]) not in done_g]
    print(f"\n--- 2. PAIRED ROUTED GRU SWEEP ON 11001..11010 ({len(rem_g)}/{len(gru_jobs)} remaining, 20 workers) ---", flush=True)
    if rem_g:
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(worker_gru, j) for j in rem_g]
            dn = len(done_g)
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                gru_rows.append(r)
                with ckpt.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                dn += 1
                if dn % 16 == 0 or dn == len(gru_jobs):
                    print(f"  [GRU-11k {dn:3d}/{len(gru_jobs)}] {time.time()-t0:6.1f}s | latest={r['tag']} s={r['seed']} acc={r['acc']}%", flush=True)

    # Summarize efficiency ablations, size controls, and GRU sweep + paired Holm-Bonferroni vs v3.3 1x
    eff_sum = {"full_v33": {"1x": v3_curve[4800], "2x": v3_curve[9600]}}
    eff_p1, eff_p2 = {}, {}
    for v in ["no_latch", "no_hab_ltd", "no_traces", "no_trunk"]:
        rr = sorted([r for r in eff_rows if r["tag"] == f"eff_{v}"], key=lambda x: x["seed"])
        eff_sum[v] = {"1x": summarize_exact_t([r["acc_1x"] for r in rr]), "2x": summarize_exact_t([r["acc_2x"] for r in rr])}
        eff_p1[f"full_vs_{v}"] = paired_tests(v33_1x_arr, [r["acc_1x"] for r in rr])
        eff_p2[f"full_vs_{v}"] = paired_tests(v33_2x_arr, [r["acc_2x"] for r in rr])
    for d_p in (eff_p1, eff_p2):
        ht = holm_bonferroni({k: v["p_paired_t"] for k, v in d_p.items()})
        hs = holm_bonferroni({k: v["p_signflip"] for k, v in d_p.items()})
        for k in d_p:
            d_p[k]["p_t_holm"], d_p[k]["p_sf_holm"] = ht[k], hs[k]

    ctrl_sum, ctrl_p = {}, {}
    for v in ["v33_H1_wide_1M", "v33_H1_28K", "linear_cols_H38"]:
        rr = sorted([r for r in ctrl_rows if r["tag"] == v], key=lambda x: x["seed"])
        ctrl_sum[v] = {"params": rr[0]["params"], "acc": summarize_exact_t([r["acc"] for r in rr])}
        ctrl_p[v] = paired_tests(v33_1x_arr, [r["acc"] for r in rr])
    ht_c = holm_bonferroni({k: v["p_paired_t"] for k, v in ctrl_p.items()})
    hs_c = holm_bonferroni({k: v["p_signflip"] for k, v in ctrl_p.items()})
    for k in ctrl_p:
        ctrl_p[k]["p_t_holm"], ctrl_p[k]["p_sf_holm"] = ht_c[k], hs_c[k]

    gru_sum, gru_p = {}, {}
    for arm_name, prefix in [("1bit_rl_noreplay", "1bit_rl_noreplay"), ("1bit_rl_replay4", "1bit_rl_replay4"), ("ce_wide_1pass", "ce_wide_1pass"), ("ce_wide_4pass", "ce_wide_4pass")]:
        gru_sum[arm_name] = {}
        for mult in [1, 4, 16, 48]:
            tg = f"{prefix}_{mult}x"
            rr = sorted([r for r in gru_rows if r["tag"] == tg], key=lambda x: x["seed"])
            arr = [r["acc"] for r in rr]
            gru_sum[arm_name][f"{mult}x"] = summarize_exact_t(arr)
            gru_p[tg] = paired_tests(v33_1x_arr, arr)
    ht_g = holm_bonferroni({k: v["p_paired_t"] for k, v in gru_p.items()})
    hs_g = holm_bonferroni({k: v["p_signflip"] for k, v in gru_p.items()})
    for k in gru_p:
        gru_p[k]["p_t_holm"], gru_p[k]["p_sf_holm"] = ht_g[k], hs_g[k]

    print(f"\n--- v3.3 STEP 2 SUMMARY (v3.3 1x = {v3_curve[4800]['mean']:.2f}%, 2x = {v3_curve[9600]['mean']:.2f}%) ---", flush=True)
    for v in ["no_latch", "no_hab_ltd", "no_traces", "no_trunk"]:
        s1, s2 = eff_sum[v]["1x"], eff_sum[v]["2x"]
        print(f"  [EFF {v:11s}] 1x={s1['mean']:5.2f}% (p={eff_p1['full_vs_'+v]['p_t_holm']:.2e}) | 2x={s2['mean']:5.2f}% (p={eff_p2['full_vs_'+v]['p_t_holm']:.2e})", flush=True)
    for v in ["v33_H1_wide_1M", "v33_H1_28K", "linear_cols_H38"]:
        st = ctrl_sum[v]["acc"]
        print(f"  [CTRL {v:15s}] {st['mean']:5.2f}% (CI {st['t_ci95']}, diff={ctrl_p[v]['mean_diff']:+5.2f}%, p_t={ctrl_p[v]['p_t_holm']:.2e})", flush=True)
    for arm_name in ["1bit_rl_noreplay", "1bit_rl_replay4", "ce_wide_1pass", "ce_wide_4pass"]:
        for mult in [1, 4, 16, 48]:
            tg = f"{arm_name}_{mult}x"
            st, pt = gru_sum[arm_name][f"{mult}x"], gru_p[tg]
            print(f"  [{tg:22s}] {st['mean']:5.2f}% (worst={st['min']:5.2f}%, CI {st['t_ci95']}) | vs v3.3 1x: {pt['mean_diff']:+5.2f}% p_t={pt['p_t_holm']:.2e}", flush=True)

    out = {
        "model": "v3.3 (v3.2 minus SST)",
        "eval_trials_per_seed": 800,
        "blind_seeds": seeds,
        "v33_H38_curve": {str(k): v for k, v in v3_curve.items()},
        "efficiency_ablations": eff_sum,
        "efficiency_paired_1x": eff_p1,
        "efficiency_paired_2x": eff_p2,
        "size_controls": ctrl_sum,
        "size_controls_paired": ctrl_p,
        "gru_cols_sweep": gru_sum,
        "gru_cols_paired_vs_v33_1x": gru_p,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_8rule_and_gru_sweep_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved v3.3 Step 2 results in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
