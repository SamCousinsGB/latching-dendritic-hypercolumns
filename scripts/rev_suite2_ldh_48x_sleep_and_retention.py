"""
Revision Suite 2:
  Part A: LDH H=38 extended learning curve on 128D 8-Rule XOR out to 48x (1x, 2x, 4x, 8x, 16x, 32x, 48x), n=10 blind seeds 11001..11010.
  Part B: Quantitative Sleep Alignment Ablation (full_sleep vs init_only_sleep vs no_sleep) on:
          - 128D 8-Rule XOR (H=38, 1x & 2x, n=10 blind seeds 11001..11010)
          - 48D 100-Shift continual XOR (H=32, n=10 blind seeds 11001..11010)
  Part C: Post-Capacity Retention Probe on 48D 100-Shift continual XOR (H=32, n=10 blind seeds 11001..11010):
          - In-capacity revisit savings (shifts 25..28) vs post-capacity revisit savings (shifts >= 33)
          - Zero-shot frozen retention after 100 shifts on early rules (shifts 0..3) vs recent rules (shifts 96..99)
  Part D: Exact audited FLOP recount from live CorticalHypercolumnNetworkV3 tensor shapes (K=24 trunks, col_feat_dim=64).
"""

import concurrent.futures
import json
import math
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
from dendritic_learning.benchmarks.continual_shifts import build_lifetime_shift_schedule, generate_shift_episode
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode


def make_ldh(M=1, d_in=128, n_hyper=38, sleep_mode="full"):
    m = CorticalHypercolumnNetworkV3(
        M=M, d_in=d_in, n_hyper=n_hyper, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        w2_density=0.50, r_rank=3, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    if sleep_mode == "no_sleep":
        # Re-randomize B1_fb and B2_fb to exact initial random distribution (pure Feedback Alignment, 0 sleep)
        m.B1_fb = (
            torch.randn_like(m.B1_fb) * (m.b1_width_scale / math.sqrt(m.d2))
        ) * m.B1_mask
        m.B2_fb = torch.randn_like(m.B2_fb) * (0.45 / math.sqrt(m.d3))
    return m


def eval_8rule(m, rules, n_eval=800):
    corr = 0.0
    for _ in range(n_eval):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        a, _ = run_episode_v3_cpp(m, seq, tgt, td, train=False, n_threads=1)
        corr += a
    return 100.0 * corr / n_eval


def worker_ldh_48x(seed):
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = make_ldh(M=1, d_in=128, n_hyper=38, sleep_mode="full")
    checkpoints = [4800, 9600, 19200, 38400, 76800, 153600, 230400]
    ck_set = set(checkpoints)
    curve = {}
    for ep in range(1, checkpoints[-1] + 1):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in ck_set:
            curve[str(ep)] = round(eval_8rule(m, rules, n_eval=800), 2)
    return {"seed": seed, "curve": curve, "wall_s": round(time.time() - t0, 1)}


def worker_sleep_8rule(args):
    sleep_mode, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = make_ldh(M=1, d_in=128, n_hyper=38, sleep_mode=sleep_mode)
    s_int = 20 if sleep_mode == "full" else 10**9
    acc_1x = 50.0
    for ep in range(1, 9601):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=s_int, n_threads=1)
        if ep == 4800:
            acc_1x = round(eval_8rule(m, rules, n_eval=800), 2)
    acc_2x = round(eval_8rule(m, rules, n_eval=800), 2)
    return {"mode": sleep_mode, "seed": seed, "1x": acc_1x, "2x": acc_2x, "wall_s": round(time.time() - t0, 1)}


def worker_continual_sleep_and_retention(args):
    sleep_mode, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}

    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    m = make_ldh(M=4, d_in=48, n_hyper=32, sleep_mode=sleep_mode)
    s_int = 20 if sleep_mode == "full" else 10**9
    logs = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        g50 = 50.0
        for ep in range(1, 451):
            seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=s_int, n_threads=1)
            if ep == 50:
                ev50 = [
                    run_episode_v3_cpp(
                        m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3],
                        train=False, n_threads=1,
                    )[0]
                    for _ in range(10)
                ]
                g50 = 100.0 * sum(ev50) / len(ev50)
        ev_end = [
            run_episode_v3_cpp(
                m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3],
                train=False, n_threads=1,
            )[0]
            for _ in range(16)
        ]
        logs.append({
            "shift": item["shift_idx"], "is_rev": item["is_revisit"],
            "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end),
        })

    # Post-100-shift zero-shot retention probe on early rules (shifts 0..3) vs recent rules (shifts 96..99)
    def eval_rule_items(items):
        accs = []
        for it in items:
            subs = get_sub(it["rule_id"])
            ev = [
                run_episode_v3_cpp(
                    m, *generate_shift_episode(4, subs, invert_target=it["invert_target"], cue_order=it["cue_order"])[:3],
                    train=False, n_threads=1,
                )[0]
                for _ in range(25)
            ]
            accs.append(100.0 * sum(ev) / len(ev))
        return float(np.mean(accs))

    ret_early = eval_rule_items(sched[0:4])
    ret_mid = eval_rule_items(sched[48:52])
    ret_recent = eval_rule_items(sched[96:100])

    q1 = float(np.mean([x["end"] for x in logs[:25]]))
    q4 = float(np.mean([x["end"] for x in logs[-25:]]))
    rev_ic = [x for x in logs if 25 <= x["shift"] <= 28]
    nov_ic = [x for x in logs if (21 <= x["shift"] <= 24) or (29 <= x["shift"] <= 32)]
    rev_post = [x for x in logs if x["is_rev"] and x["shift"] >= 33]
    nov_post = [x for x in logs if (not x["is_rev"]) and x["shift"] >= 33]
    sav_ic = float(np.mean([x["g50"] for x in rev_ic]) - np.mean([x["g50"] for x in nov_ic]))
    sav_post = float(np.mean([x["g50"] for x in rev_post]) - np.mean([x["g50"] for x in nov_post])) if rev_post else 0.0
    sav_all = float(np.mean([x["g50"] for x in logs if x["is_rev"]]) - np.mean([x["g50"] for x in logs if (not x["is_rev"]) and x["shift"] >= 25]))

    return {
        "mode": sleep_mode, "seed": seed,
        "q1": round(q1, 2), "q4": round(q4, 2),
        "sav_ic": round(sav_ic, 2), "sav_post": round(sav_post, 2), "sav_all": round(sav_all, 2),
        "n_rev_post": len(rev_post),
        "ret_early_sh0_3": round(ret_early, 2),
        "ret_mid_sh48_51": round(ret_mid, 2),
        "ret_recent_sh96_99": round(ret_recent, 2),
        "wall_s": round(time.time() - t0, 1),
    }


def exact_ldh_flops_from_live_model(T=19, d_in=128, H=38, n_cues=3, sleep_interval=20):
    """Exact analytical FLOP count derived directly from CorticalHypercolumnNetworkV3 live tensor dimensions."""
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=d_in, n_hyper=H, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        w2_density=0.50, r_rank=3, d3=2, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    d_pyr, B, K, upc, col_feat, d2, d3, r_rank = (
        m.d_pyr, m.B, m.K, m.units_per_col, m.col_feat_dim, m.d2, m.d3, m.r_rank
    )
    # 1. Router: energy check every step + 1st-cue projection H*r*d_in + home check (3 cues) + Oja + Gram-Schmidt
    f_energy = T * (2 * d_in + 10)
    f_proj = (1 + n_cues) * (2 * H * r_rank * d_in)  # initial route + home check across cues
    f_oja_gs = n_cues * (4 * r_rank * d_in + 2 * (r_rank * (r_rank - 1)) * d_in)
    f_router = f_energy + f_proj + f_oja_gs

    # 2. Per-step forward (W1, C_trunk, W2 dense-masked, W3, WTA/sAHP/nonlinearities) + 3 dendritic traces (P_W1, E_hebb, E_hab)
    f_w1 = 2 * (d_pyr * B) * d_in                          # 32,768
    f_trunk = 2 * d_pyr * K * B                            # 2*16*24*8 = 6,144
    f_w2 = 2 * d_pyr * upc * col_feat                      # 2*16*20*64 = 40,960 (dense matmul as executed in C++)
    f_w3 = 2 * d3 * d2                                     # 1,280
    f_nonlin = 25 * d_pyr * B + 12 * d_pyr * K + 15 * d2   # ~11,520 (WTA, sAHP, tanh, sigmoid, SFA)
    f_traces = 9 * (d_pyr * B * d_in)                      # P_W1 + E_hebb + E_hab: 147,456
    f_fwd_traces = T * (f_w1 + f_trunk + f_w2 + f_w3 + f_nonlin + f_traces)

    # 3. Episode-end local credit (B2_fb, B1_fb, C_trunk^T) + weight updates & W1 row renormalization
    f_b2 = 2 * d2 * d3
    f_b1 = 2 * d_pyr * col_feat * upc                      # 2*16*64*20 = 40,960
    f_ctrunk_b = 2 * d_pyr * K * B                         # 6,144
    f_upd_w1 = 10 * (d_pyr * B * d_in)                     # EW1 + dW1 + norm + clamp = 163,840
    f_upd_w2 = 6 * (d_pyr * upc * col_feat)                # EW2 + dW2 + mask/clamp = 122,880
    f_upd_w3 = 6 * (d3 * d2)
    f_ep_upd = f_b2 + f_b1 + f_ctrunk_b + f_upd_w1 + f_upd_w2 + f_upd_w3

    # 4. Amortized unipolar SWR sleep (1/20 episodes, 4 ripples x 128 bursts, no SST)
    n_rip, R = 4, 128
    # B2: W3 @ n2_s (2*d3*d2*R) + cov n2_ac @ o3_ac^T (2*d2*d3*R)
    f_sl_b2 = n_rip * (4 * d3 * d2 * R + 6 * d2 * d3)
    # B1: W2 @ r_col (2*d_pyr*upc*col_feat*R) + cov r_ac @ o2_ac^T (2*d_pyr*col_feat*upc*R)
    f_sl_b1 = n_rip * (4 * d_pyr * upc * col_feat * R + 6 * d_pyr * upc * col_feat)
    f_sleep = int(round((f_sl_b2 + f_sl_b1) / float(sleep_interval)))

    tot = f_router + f_fwd_traces + f_ep_upd + f_sleep
    return {
        "live_dims": {"d_in": d_in, "H": H, "d_pyr": d_pyr, "B": B, "K": K, "units_per_col": upc, "col_feat_dim": col_feat, "d2": d2, "d3": d3, "r_rank": r_rank},
        "active_forward_params_total": int(m.count_active_forward_params()),
        "router_and_orthonormalization": int(f_router),
        "forward_and_3_traces_T_steps": int(f_fwd_traces),
        "episode_end_local_update": int(f_ep_upd),
        "amortized_swr_sleep_1_in_20_no_sst": int(f_sleep),
        "total_flops_per_ep": int(tot),
        "mflops_per_ep": round(tot / 1e6, 3),
        "gflops_1x_4800ep": round(tot * 4800 / 1e9, 2),
    }


def apply_holm(paired_map):
    pt_h = holm_bonferroni({k: v["p_paired_t"] for k, v in paired_map.items()})
    sf_h = holm_bonferroni({k: v["p_signflip"] for k, v in paired_map.items()})
    for k in paired_map:
        paired_map[k]["p_t_holm"] = pt_h[k]
        paired_map[k]["p_sf_holm"] = sf_h[k]


def main():
    t0 = time.time()
    blind_seeds = list(range(11001, 11011))
    print("=" * 116, flush=True)
    print("REVISION SUITE 2: LDH 48x LONG-TRAINING CURVE + SLEEP ABLATION + POST-CAPACITY RETENTION + LIVE FLOP AUDIT", flush=True)
    print("=" * 116, flush=True)

    fl_live = exact_ldh_flops_from_live_model(T=19, d_in=128, H=38)
    print(f"\n[Live FLOP Audit] K={fl_live['live_dims']['K']}, col_feat={fl_live['live_dims']['col_feat_dim']} -> {fl_live['mflops_per_ep']:.3f} MFLOPs/ep, 1x = {fl_live['gflops_1x_4800ep']:.2f} GFLOPs", flush=True)
    print("  Breakdown:", json.dumps({k: v for k, v in fl_live.items() if k != "live_dims"}), flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        print("\n[Part A] LDH H=38 extended curve out to 48x (230,400 eps) on n=10 blind seeds...", flush=True)
        res_48x = list(ex.map(worker_ldh_48x, blind_seeds))
        curve_summary = {}
        for ck in ["4800", "9600", "19200", "38400", "76800", "153600", "230400"]:
            vals = [r["curve"][ck] for r in sorted(res_48x, key=lambda x: x["seed"])]
            curve_summary[ck] = summarize_exact_t(vals)
            print(f"  LDH 8-Rule {int(ck)//4800:2d}x ({ck:6s} eps): {curve_summary[ck]['mean']:6.2f}% CI [{curve_summary[ck]['t_ci95'][0]:.2f}, {curve_summary[ck]['t_ci95'][1]:.2f}] (min={curve_summary[ck]['min']:.2f}%)", flush=True)

        print("\n[Part B1] Sleep Ablation on 128D 8-Rule (H=38, 1x & 2x, n=10 blind seeds)...", flush=True)
        s8_jobs = [(mode, s) for mode in ["full", "init_only", "no_sleep"] for s in blind_seeds]
        res_s8 = list(ex.map(worker_sleep_8rule, s8_jobs))
        s8_sum, s8_paired_1x, s8_paired_2x = {}, {}, {}
        full_1x = [r["1x"] for r in sorted([x for x in res_s8 if x["mode"] == "full"], key=lambda x: x["seed"])]
        full_2x = [r["2x"] for r in sorted([x for x in res_s8 if x["mode"] == "full"], key=lambda x: x["seed"])]
        for mode in ["full", "init_only", "no_sleep"]:
            rr = sorted([x for x in res_s8 if x["mode"] == mode], key=lambda x: x["seed"])
            v1, v2 = [r["1x"] for r in rr], [r["2x"] for r in rr]
            s8_sum[mode] = {"1x": summarize_exact_t(v1), "2x": summarize_exact_t(v2)}
            if mode != "full":
                s8_paired_1x[f"full_vs_{mode}"] = paired_tests(full_1x, v1)
                s8_paired_2x[f"full_vs_{mode}"] = paired_tests(full_2x, v2)
            print(f"  8-Rule Sleep [{mode:10s}]: 1x={s8_sum[mode]['1x']['mean']:6.2f}% [{s8_sum[mode]['1x']['t_ci95'][0]:.2f}, {s8_sum[mode]['1x']['t_ci95'][1]:.2f}] | 2x={s8_sum[mode]['2x']['mean']:6.2f}%", flush=True)
        apply_holm(s8_paired_1x)
        apply_holm(s8_paired_2x)

        print("\n[Part B2 + C] Sleep Ablation + Post-Capacity Retention on 48D 100-Shift (H=32, n=10 blind seeds)...", flush=True)
        sc_jobs = [(mode, s) for mode in ["full", "init_only", "no_sleep"] for s in blind_seeds]
        res_sc = list(ex.map(worker_continual_sleep_and_retention, sc_jobs))
        sc_sum, sc_paired_q4 = {}, {}
        full_q4 = [r["q4"] for r in sorted([x for x in res_sc if x["mode"] == "full"], key=lambda x: x["seed"])]
        for mode in ["full", "init_only", "no_sleep"]:
            rr = sorted([x for x in res_sc if x["mode"] == mode], key=lambda x: x["seed"])
            sc_sum[mode] = {
                k: summarize_exact_t([r[k] for r in rr])
                for k in ["q1", "q4", "sav_ic", "sav_post", "sav_all", "ret_early_sh0_3", "ret_mid_sh48_51", "ret_recent_sh96_99"]
            }
            if mode != "full":
                sc_paired_q4[f"full_vs_{mode}"] = paired_tests(full_q4, [r["q4"] for r in rr])
            st = sc_sum[mode]
            print(
                f"  100-Sh Sleep [{mode:10s}]: Q1={st['q1']['mean']:5.2f}% Q4={st['q4']['mean']:5.2f}% "
                f"| RevIC={st['sav_ic']['mean']:+5.2f}% RevPost={st['sav_post']['mean']:+5.2f}% "
                f"| Post-100Sh ZS Ret: early(0-3)={st['ret_early_sh0_3']['mean']:5.2f}% mid(48-51)={st['ret_mid_sh48_51']['mean']:5.2f}% recent(96-99)={st['ret_recent_sh96_99']['mean']:5.2f}%",
                flush=True,
            )
        apply_holm(sc_paired_q4)

    out = {
        "blind_seeds": blind_seeds,
        "live_model_flops": fl_live,
        "ldh_8rule_extended_curve_n10": curve_summary,
        "sleep_ablation_8rule_n10": s8_sum,
        "sleep_ablation_8rule_paired_1x": s8_paired_1x,
        "sleep_ablation_8rule_paired_2x": s8_paired_2x,
        "continual_sleep_and_retention_n10": sc_sum,
        "continual_sleep_paired_q4": sc_paired_q4,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite2_ldh48x_sleep_retention_blind11001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
