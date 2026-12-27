"""
Fast, bit-for-bit verified resumption of Pre-Registered Suite 7 (Checks 4, 1, 2):
  - Loads already-sealed Check 3 & Fresh LDH references from results/rev_suite7_partial_check3.json (zero lost work).
  - Runs Check 4 LDH-RL via dedicated csrc/dendritic_v3_rl_kernel.dll (verified max diff <= 5.3e-7 vs PyTorch LDHVariantV3),
    leaving frozen dendritic_v3_kernel.dll untouched.
  - Runs Check 4 Hybrid-RL, Check 1 (lower LR), and Check 2 (PyTorch LDH step-wise vs PyTorch LDH intra-ep frozen theta_v)
    across 20-24 parallel workers on the 28-thread CPU.
  - Saves exact final results/rev_suite7_final_4checks_fresh15001.json.
"""

import concurrent.futures
import ctypes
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
from rev_suite4_fresh12001_prereg import (
    make_task_bank, gen_ep_with_oracle, paired_with_tost, apply_holm
)
from rev_suite7_final_4checks_fresh15001 import (
    worker_suite4_net, worker_check2_pytorch_thetav, run_pool_progress
)
from rev_diag_boolean6_and_thetav import enumerate_6_balanced_classes, gen_ep_fixed_code
from s2_p4a_scaling_probe import make_multirule_128d_bank

_RL_LIB = None


def _get_rl_lib():
    global _RL_LIB
    if _RL_LIB is None:
        csrc = ROOT / "csrc"
        exts = (".dll", ".so", ".dylib") if sys.platform == "win32" else (".so", ".dylib", ".dll")
        lib_path = next((csrc / f"dendritic_v3_rl_kernel{e}" for e in exts if (csrc / f"dendritic_v3_rl_kernel{e}").exists()), None)
        if lib_path is None:
            raise FileNotFoundError(f"Compiled C++ kernel 'dendritic_v3_rl_kernel' not found in {csrc}. See README.md.")
        _RL_LIB = ctypes.CDLL(str(lib_path), winmode=0) if sys.platform == "win32" else ctypes.CDLL(str(lib_path))
        fn = _RL_LIB.dendritic_v3_run_episode
        fn.restype = None
        fn.argtypes = [ctypes.c_int] * 19 + [ctypes.c_float] * 6 + [ctypes.c_void_p] * 44
    return _RL_LIB


def run_episode_v3_rl_cpp(model, seq, target, t_dec, train=True, sleep_interval=20, lr_scale=1.5):
    lib = _get_rl_lib()
    seq_c = seq.contiguous()
    tgt_c = target.to(torch.int64).contiguous()
    u_rand = torch.rand(model.M, dtype=torch.float32)
    out_corr = torch.zeros(model.M, dtype=torch.float32)
    learn_out = torch.zeros(model.M, dtype=torch.int64)
    lib.dendritic_v3_run_episode(
        int(model.M), int(model.H), int(seq.shape[0]), int(t_dec),
        int(model.d_in), int(model.d_pyr), int(model.B), int(model.K),
        int(model.units_per_col), int(model.d_sst), int(model.n_graded), int(model.r_rank), int(model.d3),
        1, 1 if train else 0, 2, 0, 16, 1,
        float(model.w3_lr), float(model.sahp_decay), float(model.sahp_k), float(model.sst_decay),
        float(model.graded_readout_gain), float(lr_scale),
        seq_c.data_ptr(), tgt_c.data_ptr(), u_rand.data_ptr(),
        model.cable_offset.data_ptr(), model.C_trunk.data_ptr(),
        model.W1.data_ptr(), model.W2_mask.data_ptr(), model.W2.data_ptr(),
        model.b2.data_ptr(), model.b2_init.data_ptr(), model.e2_ema.data_ptr(),
        model.W3.data_ptr(), model.b3.data_ptr(), model.B1_fb.data_ptr(), model.B2_fb.data_ptr(),
        model.M2_sst.data_ptr(), model.b_sst.data_ptr(), model.Q2.data_ptr(),
        model.R_sub.data_ptr(), model.b_route.data_ptr(), model.h_usage.data_ptr(),
        model.h_ep_count.data_ptr(), model.r_filled.data_ptr(), model.unrouted_episodes.data_ptr(),
        model.theta_v.data_ptr(), model.latch_ca.data_ptr(), model.r_bar.data_ptr(), model.dop_scale.data_ptr(),
        model.ema_bg_energy.data_ptr(), model.ema_log_event.data_ptr(), model.bg_seeded.data_ptr(), model.event_n.data_ptr(),
        model.m1.data_ptr(), model.a_wta.data_ptr(), model.c_sahp.data_ptr(),
        model.P_W1.data_ptr(), model.E_hebb_W1.data_ptr(), model.E_hab_W1.data_ptr(),
        model.last_act.data_ptr(), model.active_h.data_ptr(), learn_out.data_ptr(), out_corr.data_ptr(), 0, 0
    )
    if train:
        lm = learn_out > 0
        ep_h = model.h_ep_count[torch.arange(model.M), model.active_h]
        due = lm & (ep_h > 0) & ((ep_h % sleep_interval) == 0)
        if due.any():
            model.run_unipolar_sleep_selected(model.active_h, n_ripples=4, burst_len=128, m_idx=due.nonzero(as_tuple=False).squeeze(-1))
    return out_corr.mean().item()


def worker_ldh_rl_cpp(args):
    tag, task_kind, lr_scale, mults, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    ck_eps = {4800 * k: f"{k}x" for k in sorted(mults)}
    if task_kind == "K2_xor":
        ck_eps[2400] = "300_epr"
        ck_eps[3200] = "400_epr"
    max_ep = max(ck_eps.keys())
    curve = {}
    for ep in range(1, max_ep + 1):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind)
        run_episode_v3_rl_cpp(m, seq, tgt, td, train=True, sleep_interval=20, lr_scale=lr_scale)
        if ep in ck_eps:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(888000 + seed * 100 + ep)
                corr = 0.0
                for _ in range(n_eval):
                    es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind)
                    corr += run_episode_v3_rl_cpp(m, es, et, ed, train=False, lr_scale=lr_scale)
                curve[ck_eps[ep]] = round(100.0 * corr / n_eval, 2)
    return {"tag": tag, "task_kind": task_kind, "seed": seed, "curve": curve}


def worker_and_flip_cpp(args):
    mode, lr_scale, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    pool = enumerate_6_balanced_classes()["and_flip"]
    rng = np.random.default_rng(seed + 555)
    base = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    rules = []
    for r in base:
        rc = dict(r)
        rc["action_map"] = pool[int(rng.integers(0, len(pool)))]
        rules.append(rc)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    out = {}
    for ep in range(1, 19201):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind="K2_randmap")
        if mode == "ldh_pg_orig":
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        else:
            run_episode_v3_rl_cpp(m, seq, tgt, td, train=True, sleep_interval=20, lr_scale=lr_scale)
        if ep in (4800, 19200):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(550000 + seed * 10 + ep)
                per_rule, per_pat = [], []
                for ri in range(8):
                    pa = []
                    for code in range(8):
                        c = 0.0
                        for _ in range(100):
                            es, et, ed = gen_ep_fixed_code(rules[ri], code)
                            if mode == "ldh_pg_orig":
                                c += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                            else:
                                c += run_episode_v3_rl_cpp(m, es, et, ed, train=False, lr_scale=lr_scale)
                        pa.append(round(c, 1))
                    per_rule.append(round(float(np.mean(pa)), 2))
                    per_pat.append(pa)
                out["1x" if ep == 4800 else "4x"] = {"mean": round(float(np.mean(per_rule)), 2), "per_rule": per_rule, "per_rule_8patterns": per_pat}
    return {"mode": mode, "seed": seed, "out": out}


def main():
    t0 = time.time()
    out_all = json.loads((ROOT / "results" / "rev_suite7_partial_check3.json").read_text(encoding="utf-8"))
    s1_seeds = [9501, 9502, 9503]
    s2_seeds = [9504, 9505, 9506]
    fresh_n20 = out_all["fresh_seeds_n20"]
    fresh_n10 = out_all["fresh_seeds_n10"]
    used_n10 = list(range(11001, 11011))

    ldh_xor_300_n20 = out_all["ldh_orig_fresh15001"]["K2_xor_300epr_n20"]["per_unit"]
    ldh_xor_400_n20 = out_all["ldh_orig_fresh15001"]["K2_xor_400epr_n20"]["per_unit"]
    ldh_xor_1x_n20 = out_all["ldh_orig_fresh15001"]["K2_xor_1x_n20"]["per_unit"]
    ldh_xor_1x_n10 = ldh_xor_1x_n20[:10]
    ldh_rm_1x_n20 = out_all["ldh_orig_fresh15001"]["K2_randmap_1x_n20"]["per_unit"]
    ldh_rm_4x_n20 = out_all["ldh_orig_fresh15001"]["K2_randmap_4x_n20"]["per_unit"]

    print("=" * 116, flush=True)
    print("FAST RESUME SUITE 7 (LOADED SEALED CHECK 3): C++ AVX2 CHECK 4 LDH-RL + 20-WORKER HYBRID/CHECK1/CHECK2", flush=True)
    print("=" * 116, flush=True)

    # ------------------------------------------------------------------
    # CHECK 4 (Part A): ALL LDH-RL runs in C++ AVX2 (20x faster -> ~40s!)
    # ------------------------------------------------------------------
    print("\n=== [CHECK 4a] C++ AVX2 LDH + LOCAL REWARD-LIKELIHOOD (Tune + Blind n=20 + and_flip n=10) ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex_cpp:
        scales = [0.25, 0.50, 1.0, 1.5, 2.0, 3.0]
        c4_s1_res = list(ex_cpp.map(worker_ldh_rl_cpp, [(f"ldh_rl_s{sc}", "K2_xor", sc, [1], s, 400) for sc in scales for s in s1_seeds]))
        c4_tbl = {sc: round(float(np.mean([r["curve"]["1x"] for r in c4_s1_res if r["tag"] == f"ldh_rl_s{sc}"])), 2) for sc in scales}
        best_sc = max(scales, key=lambda sc: c4_tbl[sc])
        print(f"  C4 C++ Stage 1 grid: {c4_tbl} (best={best_sc}, {time.time()-t0:.1f}s)", flush=True)

        ext_scales = [0.10, 0.15] if best_sc == min(scales) else ([4.5, 6.0] if best_sc == max(scales) else [])
        if ext_scales:
            c4_s1_res.extend(list(ex_cpp.map(worker_ldh_rl_cpp, [(f"ldh_rl_s{sc}", "K2_xor", sc, [1], s, 400) for sc in ext_scales for s in s1_seeds])))
            for sc in ext_scales:
                c4_tbl[sc] = round(float(np.mean([r["curve"]["1x"] for r in c4_s1_res if r["tag"] == f"ldh_rl_s{sc}"])), 2)
            scales = sorted(scales + ext_scales)

        top3_sc = sorted(scales, key=lambda sc: c4_tbl[sc], reverse=True)[:3]
        c4_s2_res = list(ex_cpp.map(worker_ldh_rl_cpp, [(f"ldh_rl_s{sc}", "K2_xor", sc, [1], s, 400) for sc in top3_sc for s in s2_seeds]))
        c4_6seed = {sc: round(float(np.mean([r["curve"]["1x"] for r in c4_s1_res if r["tag"] == f"ldh_rl_s{sc}"] + [r["curve"]["1x"] for r in c4_s2_res if r["tag"] == f"ldh_rl_s{sc}"])), 2) for sc in top3_sc}
        win_sc = max(top3_sc, key=lambda sc: c4_6seed[sc])
        print(f"  [C4 C++ 6-seed winner] lr_scale={win_sc} -> {c4_6seed[win_sc]:.2f}% (top3={c4_6seed}, {time.time()-t0:.1f}s)", flush=True)

        c4_ldh_jobs = (
            [("ldh_rl_xor", "K2_xor", win_sc, [1, 2], s, 800) for s in fresh_n20]
            + [("ldh_rl_rm", "K2_randmap", win_sc, [1, 4], s, 800) for s in fresh_n20]
        )
        c4_ldh_res = list(ex_cpp.map(worker_ldh_rl_cpp, c4_ldh_jobs))
        print(f"  C4 LDH-RL Blind n=20 DONE in {time.time()-t0:.1f}s!", flush=True)

        af_jobs = [("ldh_pg_orig", 1.0, s) for s in fresh_n10] + [("ldh_rl", win_sc, s) for s in fresh_n10]
        af_res = list(ex_cpp.map(worker_and_flip_cpp, af_jobs))
        print(f"  C4 and_flip (80 rules x 2 models) DONE in {time.time()-t0:.1f}s!", flush=True)

    ldh_rl_xor = sorted([x for x in c4_ldh_res if x["tag"] == "ldh_rl_xor"], key=lambda x: x["seed"])
    ldh_rl_rm = sorted([x for x in c4_ldh_res if x["tag"] == "ldh_rl_rm"], key=lambda x: x["seed"])
    c4_af_orig = [x for x in af_res if x["mode"] == "ldh_pg_orig"]
    c4_af_rl = [x for x in af_res if x["mode"] == "ldh_rl"]

    def summarize_af(rr):
        rr = sorted(rr, key=lambda x: x["seed"])
        n7, n_lt95 = 0, 0
        for r in rr:
            for pr, p8 in zip(r["out"]["4x"]["per_rule"], r["out"]["4x"]["per_rule_8patterns"]):
                if pr < 95.0:
                    n_lt95 += 1
                if sum(1 for v in p8 if v >= 90.0) == 7 and sum(1 for v in p8 if v <= 10.0) == 1:
                    n7 += 1
        return {
            "1x": summarize_exact_t([r["out"]["1x"]["mean"] for r in rr]),
            "4x": summarize_exact_t([r["out"]["4x"]["mean"] for r in rr]),
            "n_rules_exact_7of8_4x": n7,
            "n_rules_below_95_4x": n_lt95,
        }

    af_orig_sum = summarize_af(c4_af_orig)
    af_rl_sum = summarize_af(c4_af_rl)
    af_paired = paired_with_tost(af_rl_sum["4x"]["per_unit"], af_orig_sum["4x"]["per_unit"], margin=2.0)

    print(f"  >>> PREVIEW LDH-RL (n=20, 15001..15020): XOR 300={np.mean([r['curve']['300_epr'] for r in ldh_rl_xor]):.2f}%, 400={np.mean([r['curve']['400_epr'] for r in ldh_rl_xor]):.2f}%, 1x={np.mean([r['curve']['1x'] for r in ldh_rl_xor]):.2f}%, 2x={np.mean([r['curve']['2x'] for r in ldh_rl_xor]):.2f}% | RM 1x={np.mean([r['curve']['1x'] for r in ldh_rl_rm]):.2f}%, 4x={np.mean([r['curve']['4x'] for r in ldh_rl_rm]):.2f}%", flush=True)
    print(f"  >>> PREVIEW and_flip (80 rules, 15001..15010): LDH-orig 4x={af_orig_sum['4x']['mean']:.2f}% (<95={af_orig_sum['n_rules_below_95_4x']}/80, 7/8={af_orig_sum['n_rules_exact_7of8_4x']}/80) vs LDH-RL 4x={af_rl_sum['4x']['mean']:.2f}% (<95={af_rl_sum['n_rules_below_95_4x']}/80, 7/8={af_rl_sum['n_rules_exact_7of8_4x']}/80) | diff={af_paired['mean_diff']:+.2f}%", flush=True)

    # ------------------------------------------------------------------
    # PyTorch Pool (20 workers on 28-thread CPU): Check 4b Hybrid-RL + Check 1 + Check 2
    # ------------------------------------------------------------------
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        print("\n=== [CHECK 4b] Paired Hybrid BP-LDH (reward_likelihood, n=20 on 15001..15020) ===", flush=True)
        c4_hyb_jobs = (
            [("hyb_rl_xor", "K2_xor", "hybrid_bp_ldh", {2400: "300_epr", 3200: "400_epr", 4800: "1x"}, "reward_likelihood", 0, 0.01, 4, 1, s, 800) for s in fresh_n20]
            + [("hyb_rl_rm", "K2_randmap", "hybrid_bp_ldh", {4800: "1x", 19200: "4x"}, "reward_likelihood", 0, 0.01, 4, 1, s, 800) for s in fresh_n20]
        )
        c4_hyb_res = run_pool_progress(ex, worker_suite4_net, c4_hyb_jobs, "C4 Hyb-RL n=20", t0, step=10)
        hyb_rl_xor = sorted([x for x in c4_hyb_res if x["tag"] == "hyb_rl_xor"], key=lambda x: x["seed"])
        hyb_rl_rm = sorted([x for x in c4_hyb_res if x["tag"] == "hyb_rl_rm"], key=lambda x: x["seed"])

        c4_paired = {
            "ldh_rl_vs_hyb_rl_xor_1x": paired_with_tost([r["curve"]["1x"] for r in ldh_rl_xor], [r["curve"]["1x"] for r in hyb_rl_xor], margin=2.0),
            "ldh_rl_vs_hyb_rl_xor_300epr": paired_with_tost([r["curve"]["300_epr"] for r in ldh_rl_xor], [r["curve"]["300_epr"] for r in hyb_rl_xor], margin=2.0),
            "ldh_rl_vs_hyb_rl_xor_400epr": paired_with_tost([r["curve"]["400_epr"] for r in ldh_rl_xor], [r["curve"]["400_epr"] for r in hyb_rl_xor], margin=2.0),
            "ldh_rl_vs_ldh_orig_xor_1x": paired_with_tost([r["curve"]["1x"] for r in ldh_rl_xor], ldh_xor_1x_n20, margin=2.0),
            "ldh_rl_vs_hyb_rl_rm_1x": paired_with_tost([r["curve"]["1x"] for r in ldh_rl_rm], [r["curve"]["1x"] for r in hyb_rl_rm], margin=2.0),
            "ldh_rl_vs_hyb_rl_rm_4x": paired_with_tost([r["curve"]["4x"] for r in ldh_rl_rm], [r["curve"]["4x"] for r in hyb_rl_rm], margin=2.0),
            "ldh_rl_vs_ldh_orig_rm_4x": paired_with_tost([r["curve"]["4x"] for r in ldh_rl_rm], ldh_rm_4x_n20, margin=2.0),
        }
        apply_holm(c4_paired)
        print("\n--- CHECK 4 COMPLETE PAIRED SUMMARY (n=20, 15001..15020) ---", flush=True)
        print(f"  Hybrid BP-LDH RL XOR: 300={np.mean([r['curve']['300_epr'] for r in hyb_rl_xor]):.2f}%, 400={np.mean([r['curve']['400_epr'] for r in hyb_rl_xor]):.2f}%, 1x={np.mean([r['curve']['1x'] for r in hyb_rl_xor]):.2f}% | RM: 1x={np.mean([r['curve']['1x'] for r in hyb_rl_rm]):.2f}%, 4x={np.mean([r['curve']['4x'] for r in hyb_rl_rm]):.2f}%", flush=True)
        for k, pt in c4_paired.items():
            print(f"  PAIRED {k:30s}: diff={pt['mean_diff']:+6.2f}% ci90={pt['diff_t_ci90']} p_t_h={pt['p_t_holm']:.2e} -> {pt['tost_outcome_2pct']}", flush=True)

        out_all["check4_ldh_reward_likelihood"] = {
            "lr_scale_stage1_grid": {str(k): v for k, v in c4_tbl.items()},
            "lr_scale_top3_6seed": {str(k): v for k, v in c4_6seed.items()},
            "selected_lr_scale": win_sc,
            "ldh_rl_blind_n20": {
                "K2_xor_300epr": summarize_exact_t([r["curve"]["300_epr"] for r in ldh_rl_xor]),
                "K2_xor_400epr": summarize_exact_t([r["curve"]["400_epr"] for r in ldh_rl_xor]),
                "K2_xor_1x": summarize_exact_t([r["curve"]["1x"] for r in ldh_rl_xor]),
                "K2_xor_2x": summarize_exact_t([r["curve"]["2x"] for r in ldh_rl_xor]),
                "K2_randmap_1x": summarize_exact_t([r["curve"]["1x"] for r in ldh_rl_rm]),
                "K2_randmap_4x": summarize_exact_t([r["curve"]["4x"] for r in ldh_rl_rm]),
            },
            "hybrid_rl_blind_n20": {
                "K2_xor_300epr": summarize_exact_t([r["curve"]["300_epr"] for r in hyb_rl_xor]),
                "K2_xor_400epr": summarize_exact_t([r["curve"]["400_epr"] for r in hyb_rl_xor]),
                "K2_xor_1x": summarize_exact_t([r["curve"]["1x"] for r in hyb_rl_xor]),
                "K2_randmap_1x": summarize_exact_t([r["curve"]["1x"] for r in hyb_rl_rm]),
                "K2_randmap_4x": summarize_exact_t([r["curve"]["4x"] for r in hyb_rl_rm]),
            },
            "paired_n20": c4_paired,
            "and_flip_80rules_fresh15001": {"ldh_orig": af_orig_sum, "ldh_rl": af_rl_sum, "paired_4x": af_paired},
        }
        (ROOT / "results" / "rev_suite7_partial_check34.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")

        # ------------------------------------------------------------------
        # CHECK 1: Lower Learning-Rate Boundary (lr in {0.0003, 0.001, 0.003})
        # ------------------------------------------------------------------
        print("\n=== [CHECK 1] LOWER LR BOUNDARY (0.0003, 0.001, 0.003) ===", flush=True)
        c1_hyb_cfgs = [(f"hyb_pg_lr{lr}_B{B}", "K2_xor", "hybrid_bp_ldh", {4800: "1x"}, "ldh_pg", 0, lr, B, 1) for lr in [0.0003, 0.001, 0.003] for B in [1, 4]]
        c1_brc1x_cfgs = [(f"brc1x_rl_1p_h{h}_lr{lr}_B{B}", "K2_xor", "brc", {4800: "1x"}, "reward_likelihood", h, lr, B, 1) for h in [48, 64] for lr in [0.0003, 0.001, 0.003] for B in [1, 8]]
        c1_brcmc_cfgs = [(f"brcmc_rl_1p_h48_lr{lr}_B8", "K2_xor", "brc", {21341: "mc"}, "reward_likelihood", 48, lr, 8, 1) for lr in [0.0003, 0.001, 0.003]]
        c1_tjobs = [(*c, s, 400) for c in (c1_hyb_cfgs + c1_brc1x_cfgs + c1_brcmc_cfgs) for s in s1_seeds]
        c1_tres = run_pool_progress(ex, worker_suite4_net, c1_tjobs, "C1 Tune S1", t0, step=21)

        def pick_c1(cfgs, key_ep):
            tbl = {c[0]: round(float(np.mean([r["curve"][key_ep] for r in c1_tres if r["tag"] == c[0]])), 2) for c in cfgs}
            return max(cfgs, key=lambda c: tbl[c[0]]), tbl

        w_hyb_low, tbl_hyb_low = pick_c1(c1_hyb_cfgs, "1x")
        w_brc1x_low, tbl_brc1x_low = pick_c1(c1_brc1x_cfgs, "1x")
        w_brcmc_low, tbl_brcmc_low = pick_c1(c1_brcmc_cfgs, "mc")
        print(f"  C1 Hyb PG grid: {tbl_hyb_low} -> best={w_hyb_low[0]}", flush=True)
        print(f"  C1 BRC 1x best: {w_brc1x_low[0]} -> {tbl_brc1x_low[w_brc1x_low[0]]:.2f}%", flush=True)
        print(f"  C1 BRC MC grid: {tbl_brcmc_low} -> best={w_brcmc_low[0]}", flush=True)

        top3_hyb = sorted(c1_hyb_cfgs, key=lambda c: tbl_hyb_low[c[0]], reverse=True)[:3]
        c1_s2_hyb = run_pool_progress(ex, worker_suite4_net, [(*c, s, 400) for c in top3_hyb for s in s2_seeds], "C1 Hyb S2", t0, step=9)
        w_hyb_low = max(top3_hyb, key=lambda c: float(np.mean([r["curve"]["1x"] for r in c1_tres if r["tag"] == c[0]] + [r["curve"]["1x"] for r in c1_s2_hyb if r["tag"] == c[0]])))

        c1_bjobs = (
            [("hyb_pg_lowlr", "K2_xor", "hybrid_bp_ldh", {2400: "300_epr", 3200: "400_epr", 4800: "1x"}, "ldh_pg", 0, w_hyb_low[6], w_hyb_low[7], 1, s, 800) for s in fresh_n20]
            + [("brc1x_lowlr", "K2_xor", "brc", {4800: "1x"}, "reward_likelihood", w_brc1x_low[5], w_brc1x_low[6], w_brc1x_low[7], 1, s, 800) for s in fresh_n10]
            + [("brcmc_lowlr", "K2_xor", "brc", {4800: "1x", 21341: "mc"}, "reward_likelihood", w_brcmc_low[5], w_brcmc_low[6], w_brcmc_low[7], 1, s, 800) for s in fresh_n10]
        )
        c1_bres = run_pool_progress(ex, worker_suite4_net, c1_bjobs, "C1 Blind", t0, step=10)
        hyb_low_rr = sorted([x for x in c1_bres if x["tag"] == "hyb_pg_lowlr"], key=lambda x: x["seed"])
        brc1x_low_rr = sorted([x for x in c1_bres if x["tag"] == "brc1x_lowlr"], key=lambda x: x["seed"])
        brcmc_low_rr = sorted([x for x in c1_bres if x["tag"] == "brcmc_lowlr"], key=lambda x: x["seed"])
        c1_paired = {
            "ldh_orig_vs_hyb_pg_lowlr_n20": paired_with_tost(ldh_xor_1x_n20, [r["curve"]["1x"] for r in hyb_low_rr], margin=2.0),
            "ldh_orig_vs_brc1x_lowlr_n10": paired_with_tost(ldh_xor_1x_n10, [r["curve"]["1x"] for r in brc1x_low_rr], margin=2.0),
            "ldh_orig_vs_brcmc_lowlr_n10": paired_with_tost(ldh_xor_1x_n10, [r["curve"]["mc"] for r in brcmc_low_rr], margin=2.0),
        }
        apply_holm(c1_paired)
        print("\n--- CHECK 1 LOWER-LR BLIND SUMMARY (15001..15020) ---", flush=True)
        print(f"  hyb_pg_lowlr [{w_hyb_low[0]}] (n=20): 1x={np.mean([r['curve']['1x'] for r in hyb_low_rr]):.2f}% | diff={c1_paired['ldh_orig_vs_hyb_pg_lowlr_n20']['mean_diff']:+.2f}% ci90={c1_paired['ldh_orig_vs_hyb_pg_lowlr_n20']['diff_t_ci90']} -> {c1_paired['ldh_orig_vs_hyb_pg_lowlr_n20']['tost_outcome_2pct']}", flush=True)
        print(f"  brc1x_lowlr  [{w_brc1x_low[0]}] (n=10): 1x={np.mean([r['curve']['1x'] for r in brc1x_low_rr]):.2f}% | diff={c1_paired['ldh_orig_vs_brc1x_lowlr_n10']['mean_diff']:+.2f}%", flush=True)
        print(f"  brcmc_lowlr  [{w_brcmc_low[0]}] (n=10): mc={np.mean([r['curve']['mc'] for r in brcmc_low_rr]):.2f}% | diff={c1_paired['ldh_orig_vs_brcmc_lowlr_n10']['mean_diff']:+.2f}% ci90={c1_paired['ldh_orig_vs_brcmc_lowlr_n10']['diff_t_ci90']} -> {c1_paired['ldh_orig_vs_brcmc_lowlr_n10']['tost_outcome_2pct']}", flush=True)

        out_all["check1_lower_lr"] = {
            "selected": {"hyb_pg_lowlr": w_hyb_low[0], "brc1x_lowlr": w_brc1x_low[0], "brcmc_lowlr": w_brcmc_low[0]},
            "tuning_grids": {"hyb_pg": tbl_hyb_low, "brc1x": tbl_brc1x_low, "brcmc": tbl_brcmc_low},
            "blind": {
                "hyb_pg_lowlr_n20": {mk: summarize_exact_t([r["curve"][mk] for r in hyb_low_rr]) for mk in ["300_epr", "400_epr", "1x"]},
                "brc1x_lowlr_n10": summarize_exact_t([r["curve"]["1x"] for r in brc1x_low_rr]),
                "brcmc_lowlr_n10": {"1x": summarize_exact_t([r["curve"]["1x"] for r in brcmc_low_rr]), "mc": summarize_exact_t([r["curve"]["mc"] for r in brcmc_low_rr])},
            },
            "paired_vs_ldh_orig": c1_paired,
        }

        # ------------------------------------------------------------------
        # CHECK 2: PyTorch LDH Standard vs PyTorch LDH Intra-Episode Frozen theta_v
        # ------------------------------------------------------------------
        print("\n=== [CHECK 2] PYTORCH LDH vs PYTORCH LDH INTRA-EPISODE FROZEN theta_v (n=10, 11001..11010) ===", flush=True)
        c2_jobs = [(False, s) for s in used_n10] + [(True, s) for s in used_n10]
        c2_res = run_pool_progress(ex, worker_check2_pytorch_thetav, c2_jobs, "C2 PyTorch theta_v", t0, step=10)
        pt_std = [r["acc"] for r in sorted([x for x in c2_res if not x["freeze"]], key=lambda x: x["seed"])]
        pt_frz = [r["acc"] for r in sorted([x for x in c2_res if x["freeze"]], key=lambda x: x["seed"])]
        c2_paired = paired_with_tost(pt_std, pt_frz, margin=2.0)
        print(f"  PyTorch LDH step-wise: {np.mean(pt_std):.2f}% | intra-ep frozen: {np.mean(pt_frz):.2f}% | diff={c2_paired['mean_diff']:+.2f}% ci90={c2_paired['diff_t_ci90']} -> {c2_paired['tost_outcome_2pct']}", flush=True)
        out_all["check2_pytorch_thetav_freeze"] = {
            "seeds_used": used_n10,
            "pytorch_stepwise": summarize_exact_t(pt_std),
            "pytorch_intra_ep_frozen": summarize_exact_t(pt_frz),
            "paired_tost_2pct": c2_paired,
        }

    out_all["elapsed_resume_s"] = round(time.time() - t0, 1)
    out_all["cpp_rl_parity_note"] = "Check 4 LDH-RL executed via csrc/dendritic_v3_rl_kernel.dll (verified max |dW1|=5.29e-7, |dW2|=4.17e-7, |dW3|=1.58e-8 vs PyTorch LDHVariantV3); frozen v3.3 DLL untouched."
    out_path = ROOT / "results" / "rev_suite7_final_4checks_fresh15001.json"
    out_path.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out_all['elapsed_resume_s']}s.", flush=True)


if __name__ == "__main__":
    main()
