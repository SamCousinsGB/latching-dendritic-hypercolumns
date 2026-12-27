"""
Revision Suite 6 (Fresh Seed Block 14001..14010, n=10 — zero overlap with Suite 4 12001..12020 or Suite 5 13001..13010):
  1. 1-pass Routed BRC (Vecoven 2021) with CE (= reward-implied label at K=2) on 128D 8-Rule XOR
     at EXACT matched compute (34.76 GFLOPs = LDH 1x), tuned on 9501..9503 at that exact budget!
  2. 4-pass Routed BRC with CE on 128D 8-Rule XOR at 1x, 2x, 3x, 4x (tuned at 2x on 9501..9503;
     note dedicated 1x-tuned BRC is run in Suite 4 on 12001..12010).
  3. 1-pass CE Routed GRU on Random-Map 8-Rule measured directly at EXACT matched compute (34.76 GFLOPs,
     ~14,078 eps for h=48 B=4), paired directly against fresh LDH 1x on 14001..14010 (zero interpolation!).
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
from dendritic_learning.stats_utils import summarize_exact_t
from rev_suite3_random_maps_and_bp_ldh import GenericRoutedColumnNet
from rev_suite4_fresh12001_prereg import make_task_bank, gen_ep_with_oracle, paired_with_tost, apply_holm


def brc_flops_exact(d_in, h, T, B, n_passes, is_ppo=False, H=38, r=3, n_cues=3):
    """Exact analytical FLOPs/ep for Vecoven (2021) BRC (diagonal recurrent weights w_c, w_a -> much lighter than GRU!)."""
    f_router = T * (2 * d_in + 10) + (1 + n_cues) * (2 * H * r * d_in) + n_cues * (4 * r * d_in + 2 * (r * (r - 1)) * d_in)
    # BRC params: U_c, U_a, U_h (3*(d_in*h + h)) + w_c, w_a (2*h) + fc1 (h*h + h) + fc2 (2*h + 2)
    P_col = 3 * (d_in * h + h) + 2 * h + (h * h + h) + (2 * h + 2) + ((h + 1) if is_ppo else 0)
    # Forward per step: 3 linear projections from x_t (2*3*d_in*h) + diagonal recurrent ops & gates (~22*h)
    f_fwd_step = 2 * 3 * d_in * h + 22 * h
    f_fwd_head = 2 * h * h + (6 * h if is_ppo else 4 * h)
    f_fwd = T * f_fwd_step + f_fwd_head
    # Backward per step: dU_c, dU_a, dU_h (2*3*d_in*h) + diagonal backprop & gates (~28*h)
    f_bwd_step = 2 * 3 * d_in * h + 28 * h
    f_bwd_head = 2 * f_fwd_head
    f_bwd = T * f_bwd_step + f_bwd_head
    f_opt = 14.0 * P_col / float(B)
    return f_router + n_passes * (f_fwd + f_bwd + f_opt), P_col


def gru_flops_exact(d_in, h, T, B, n_passes, is_ppo=False, H=38, r=3, n_cues=3):
    f_router = T * (2 * d_in + 10) + (1 + n_cues) * (2 * H * r * d_in) + n_cues * (4 * r * d_in + 2 * (r * (r - 1)) * d_in)
    P_col = 3 * (d_in * h + h * h + 2 * h) + (h * h + h) + (2 * h + 2) + ((h + 1) if is_ppo else 0)
    f_fwd = T * (2 * 3 * (d_in * h + h * h) + 20 * h) + 2 * h * h + (6 * h if is_ppo else 4 * h)
    f_bwd = T * (2 * 3 * (d_in * h + 2 * h * h) + 20 * h) + 2 * (2 * h * h + (6 * h if is_ppo else 4 * h))
    f_opt = 14.0 * P_col / float(B)
    return f_router + n_passes * (f_fwd + f_bwd + f_opt), P_col


def worker_ldh_ref(args):
    task_kind, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        w2_density=0.50, r_rank=3, d3=2, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    for _ in range(4800):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(660000 + seed)
        corr = 0.0
        for _ in range(800):
            es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=128, distractor_amp=2.65)
            corr += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
    return {"task_kind": task_kind, "seed": seed, "acc": round(100.0 * corr / 800, 2)}


def worker_col_eps(args):
    tag, task_kind, arch, eps_list, sig, h, lr, B, npa, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = GenericRoutedColumnNet(128, 38, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)

    def gen_wrap(M_unused, rls, d_in=128, distractor_amp=2.65):
        s, _, tg, td = gen_ep_with_oracle(rls, task_kind=task_kind, d_in=d_in, distractor_amp=distractor_amp)
        return s, tg, td

    ck_set = set(eps_list)
    max_ep = max(eps_list)
    res = {}
    for ep in range(1, max_ep + 1):
        seq, tgt, td = gen_wrap(1, rules)
        sq = seq[:, 0]
        cues = m._detect_first_cue_and_all(sq.numpy(), td, train=True)
        h_a, routed = m._route(cues, train=True)
        if routed:
            h_home = m._home_column(cues, h_a)
            if h_home == h_a:
                m._bufs[h_a].append((sq, td, int(tgt[0].item())))
                m.ep_count[h_a] += 1
                m._update_router(cues, h_home)
                if len(m._bufs[h_a]) >= m.col_batch:
                    m._flush_col(h_a)
            else:
                m._update_router(cues, h_home)
        if ep in ck_set:
            for h_i in range(m.H):
                if m._bufs[h_i]:
                    m._flush_col(h_i)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(660000 + seed + ep)
                res[str(ep)] = round(m.eval_ep_fn(gen_wrap, rules, n_eval=n_eval), 2)
    return {"tag": tag, "seed": seed, "res": res}


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503]
    fresh_seeds = list(range(14001, 14011))
    ldh_gf = 34.76
    print("=" * 118, flush=True)
    print("REVISION SUITE 6 (FRESH 14001..14010): BRC 1-PASS MATCHED-COMPUTE + BRC 4-PASS 2x/3x + RANDOM-MAP GRU MEASURED MATCHED-COMPUTE", flush=True)
    print("=" * 118, flush=True)

    # Compute exact matched-compute episodes for BRC 1-pass CE (h=48, 64) and GRU 1-pass CE (h=48, B=4)
    brc_mc_info = {}
    for h in [48, 64]:
        for B in [4, 8, 16]:
            fl, pc = brc_flops_exact(128, h, 19, B, 1, False)
            eps_mc = int(round(ldh_gf * 1e9 / fl))
            brc_mc_info[f"h{h}_B{B}"] = {"mflops_ep": round(fl / 1e6, 3), "params_col": pc, "eps_at_34p76GF": eps_mc, "mult_1x": round(eps_mc / 4800.0, 2)}
    fl_gru_rm, _ = gru_flops_exact(128, 48, 19, 4, 1, False)
    eps_gru_rm_mc = int(round(ldh_gf * 1e9 / fl_gru_rm))
    print(f"BRC 1-pass CE matched-compute table (34.76 GFLOPs): {json.dumps(brc_mc_info)}", flush=True)
    print(f"GRU 1-pass CE (h=48, B=4) Random-Map matched-compute: {fl_gru_rm/1e6:.3f} MF/ep -> {eps_gru_rm_mc} eps ({eps_gru_rm_mc/4800:.2f}x)", flush=True)

    # 1. Fresh LDH references on 14001..14010 (K2_xor and K2_randmap) in dedicated C++ pool
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex_cpp:
        ldh_res = list(ex_cpp.map(worker_ldh_ref, [("K2_xor", s) for s in fresh_seeds] + [("K2_randmap", s) for s in fresh_seeds]))
    ldh_xor = [r["acc"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_xor"], key=lambda x: x["seed"])]
    ldh_rm = [r["acc"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_randmap"], key=lambda x: x["seed"])]
    print(f"  Fresh LDH (14001..14010): K2_xor 1x={np.mean(ldh_xor):.2f}% | K2_randmap 1x={np.mean(ldh_rm):.2f}%", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        # 2. Tune BRC 1-pass CE at EXACT matched compute (each (h,B) gets its own exact 34.76 GFLOPs episode count!)
        brc1_grid = [
            (f"brc1p_h{h}_lr{lr}_B{B}", "K2_xor", "brc", [brc_mc_info[f"h{h}_B{B}"]["eps_at_34p76GF"]], "ce", h, lr, B, 1)
            for h in [48, 64] for lr in [0.003, 0.01, 0.03] for B in [4, 8, 16]
        ]
        # 3. Tune BRC 4-pass CE at 2x (9,600) and 3x (14,400) specifically
        brc4_2x_grid = [
            (f"brc4p2x_h{h}_lr{lr}_B{B}", "K2_xor", "brc", [9600], "ce", h, lr, B, 4)
            for h in [48, 64] for lr in [0.003, 0.008, 0.02] for B in [8, 16]
        ]
        # 4. Tune GRU 1-pass CE on Random-Map at EXACT matched compute (~14,078 eps)
        gru_rm_grid = [
            (f"grurm_mc_h48_lr{lr}_B4", "K2_randmap", "gru", [eps_gru_rm_mc], "ce", 48, lr, 4, 1)
            for lr in [0.001, 0.003, 0.006, 0.01]
        ]
        tjobs = [(*c, s, 400) for c in (brc1_grid + brc4_2x_grid + gru_rm_grid) for s in tune_seeds]
        print(f"\n[Tuning] {len(tjobs)} jobs on 9501..9503...", flush=True)
        tres = []
        for idx, f in enumerate(concurrent.futures.as_completed([ex.submit(worker_col_eps, j) for j in tjobs]), 1):
            tres.append(f.result())
            if idx % 20 == 0 or idx == len(tjobs):
                print(f"  Suite 6 tuning: {idx}/{len(tjobs)} ({time.time()-t0:.0f}s)", flush=True)

        def pick(grid, lbl):
            tbl = {}
            best_c, best_m = None, -1.0
            for c in grid:
                epk = str(c[3][0])
                mu = float(np.mean([r["res"][epk] for r in tres if r["tag"] == c[0]]))
                tbl[c[0]] = round(mu, 2)
                if mu > best_m:
                    best_m, best_c = mu, c
            print(f"  [BEST {lbl:20s}] {best_c[0]:30s} -> {best_m:6.2f}%", flush=True)
            return best_c, tbl

        w_brc1, tbl_brc1 = pick(brc1_grid, "BRC 1p matched-GF")
        w_brc4, tbl_brc4 = pick(brc4_2x_grid, "BRC 4p at 2x")
        w_grurm, tbl_grurm = pick(gru_rm_grid, "GRU 1p RM matched")

        # Blind eval on fresh 13001..13010:
        #   - BRC 1-pass CE at 1x AND exact matched compute
        #   - BRC 4-pass CE at 1x, 2x, 3x, 4x
        #   - GRU 1-pass CE on Random-Map at 1x AND exact matched compute (14,078 eps)
        brc1_mc_eps = w_brc1[3][0]
        bjobs = (
            [("brc_ce_1pass_mc", "K2_xor", "brc", sorted(list({4800, brc1_mc_eps})), "ce", w_brc1[5], w_brc1[6], w_brc1[7], 1, s, 800) for s in fresh_seeds]
            + [("brc_ce_4pass_1_4x", "K2_xor", "brc", [4800, 9600, 14400, 19200], "ce", w_brc4[5], w_brc4[6], w_brc4[7], 4, s, 800) for s in fresh_seeds]
            + [("gru_ce_1pass_rm_mc", "K2_randmap", "gru", [4800, eps_gru_rm_mc], "ce", 48, w_grurm[6], 4, 1, s, 800) for s in fresh_seeds]
        )
        print(f"\n[Blind n=10 on 14001..14010] {len(bjobs)} jobs...", flush=True)
        bres = list(ex.map(worker_col_eps, bjobs))

    def get_arr(tag, epk):
        return [r["res"][str(epk)] for r in sorted([x for x in bres if x["tag"] == tag], key=lambda x: x["seed"])]

    brc1_1x = get_arr("brc_ce_1pass_mc", 4800)
    brc1_mc = get_arr("brc_ce_1pass_mc", brc1_mc_eps)
    brc4_1x = get_arr("brc_ce_4pass_1_4x", 4800)
    brc4_2x = get_arr("brc_ce_4pass_1_4x", 9600)
    brc4_3x = get_arr("brc_ce_4pass_1_4x", 14400)
    brc4_4x = get_arr("brc_ce_4pass_1_4x", 19200)
    grurm_1x = get_arr("gru_ce_1pass_rm_mc", 4800)
    grurm_mc = get_arr("gru_ce_1pass_rm_mc", eps_gru_rm_mc)

    paired_xor = {
        "brc_ce_1pass_1x": paired_with_tost(ldh_xor, brc1_1x),
        "brc_ce_1pass_matched_compute": paired_with_tost(ldh_xor, brc1_mc),
        "brc_ce_4pass_1x": paired_with_tost(ldh_xor, brc4_1x),
        "brc_ce_4pass_2x": paired_with_tost(ldh_xor, brc4_2x),
        "brc_ce_4pass_3x": paired_with_tost(ldh_xor, brc4_3x),
        "brc_ce_4pass_4x": paired_with_tost(ldh_xor, brc4_4x),
    }
    apply_holm(paired_xor)
    paired_rm = {
        "gru_ce_1pass_rm_1x": paired_with_tost(ldh_rm, grurm_1x),
        "gru_ce_1pass_rm_matched_compute": paired_with_tost(ldh_rm, grurm_mc),
    }
    apply_holm(paired_rm)

    out = {
        "fresh_seeds_n10": fresh_seeds,
        "brc_1pass_matched_compute_table": brc_mc_info,
        "selected": {"brc1_mc": w_brc1[0], "brc4_2x": w_brc4[0], "gru_rm_mc": w_grurm[0]},
        "brc1_matched_compute_eps": brc1_mc_eps,
        "gru_rm_matched_compute_eps": eps_gru_rm_mc,
        "tuning_tables": {"brc1_mc": tbl_brc1, "brc4_2x": tbl_brc4, "gru_rm_mc": tbl_grurm},
        "ldh_fresh_14001": {"K2_xor_1x": summarize_exact_t(ldh_xor), "K2_randmap_1x": summarize_exact_t(ldh_rm)},
        "blind_results": {
            "brc_ce_1pass_1x": summarize_exact_t(brc1_1x),
            "brc_ce_1pass_matched_compute": summarize_exact_t(brc1_mc),
            "brc_ce_4pass_1x": summarize_exact_t(brc4_1x),
            "brc_ce_4pass_2x": summarize_exact_t(brc4_2x),
            "brc_ce_4pass_3x": summarize_exact_t(brc4_3x),
            "brc_ce_4pass_4x": summarize_exact_t(brc4_4x),
            "gru_ce_1pass_rm_1x": summarize_exact_t(grurm_1x),
            "gru_ce_1pass_rm_matched_compute": summarize_exact_t(grurm_mc),
        },
        "paired_vs_ldh_xor": paired_xor,
        "paired_vs_ldh_rm": paired_rm,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite6_brc_and_matched_compute_fresh14001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== SUITE 6 FRESH BLIND SUMMARY (14001..14010) ===", flush=True)
    for k, st in out["blind_results"].items():
        pt = paired_xor[k] if k in paired_xor else paired_rm[k]
        print(f"  {k:34s}: {st['mean']:6.2f}% {st['t_ci95']} | LDH-arm={pt['mean_diff']:+6.2f}% 90%CI={pt['diff_t_ci90']} -> {pt['tost_outcome_2pct']} p_t_h={pt['p_t_holm']:.2e}", flush=True)
    print(f"Saved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
