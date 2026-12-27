"""
Item 3 (Pre-Writing Final List): EEG Per-Person Statistical Analysis (N=49 for P1/P2, N=32 for P3).

Replays the exact deterministic blind-seed (11001..11010) EEG streams from Step 3 and Step 3b while
recording per-person accuracies for every shift, averages each person's results across the 10 seeds,
and runs paired across-person tests (paired t-test, sign-flip permutation, and Wilcoxon signed-rank,
all Holm-Bonferroni corrected):
  - P1 Within-Person (N=49 people): adds Wilcoxon signed-rank alongside existing paired t & sign-flip.
  - P2 Pure 48D 100-Shift (N=49 people): v3.3 H=1 vs all 11 rivals (including tuned Ridge/ExpRidge/LogReg)
    on both full-stream (all 100 shifts) and late-stream (Q4, shifts 75..99) per-person means.
  - P3 Revisit 100-Shift (N=32 people):
      * Primary shared_48d: v3.3 H=1 vs rivals on accuracy (all & Q4), plus v3.3 H=48 vs rivals on zs_sav.
      * Disclosed per_session_128d: v3.3 H=48 vs rivals on zs_sav (and end-of-shift accuracy).

Also cross-checks that per-seed means match results/v33_fresh_eeg_s51_s109_blind11001.json and
results/v33_eeg_tuned_simple_rivals_blind11001.json to <= 0.02%.
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from cleanup_step2_simple_baselines import RidgeLast60, OnlineLogReg, SubspaceLinearColumns, extract_trial_vec
from cleanup_step6_fresh_eeg_s51_s109 import get_fresh, fmt_48, fmt_128, make_gru_eeg, gru_pass
from v33_eeg_tune_simple_rivals import DiscountedRidge


def paired_across_people(a, b):
    """Paired t-test, sign-flip test, and Wilcoxon signed-rank test across people."""
    res = paired_tests(a, b)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        w_stat, p_w = 0.0, 1.0
    else:
        w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
    res["wilcoxon_stat"] = round(w_stat, 4)
    res["p_wilcoxon"] = p_w
    return res


def add_holm_all(paired_dict):
    ht = holm_bonferroni({k: v["p_paired_t"] for k, v in paired_dict.items()})
    hs = holm_bonferroni({k: v["p_signflip"] for k, v in paired_dict.items()})
    hw = holm_bonferroni({k: v["p_wilcoxon"] for k, v in paired_dict.items()})
    for k in paired_dict:
        paired_dict[k]["p_t_holm"] = ht[k]
        paired_dict[k]["p_sf_holm"] = hs[k]
        paired_dict[k]["p_wilcoxon_holm"] = hw[k]
    return paired_dict


def worker_p2_person_trace(args):
    mode, seed, tuned_cfgs = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())
    rng = torch.Generator().manual_seed(seed + 1001)
    erng = torch.Generator().manual_seed(seed + 9001)
    npr = np.random.default_rng(seed + 505)
    order = (npr.permutation(sids).tolist() + npr.permutation(sids).tolist())[:100]
    shifts = [(s, k % 2) for k, s in enumerate(order)]

    if mode == "v33_H1":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    elif mode == "ridge_last60":
        clf = RidgeLast60(48, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(48, lr=0.15, wd=0.005)
    elif mode == "ridge_win_tuned":
        c = tuned_cfgs["ridge_win"]
        clf = RidgeLast60(48, window=c["win"], lam=c["lam"])
    elif mode == "ridge_exp_tuned":
        c = tuned_cfgs["ridge_exp"]
        clf = DiscountedRidge(48, gamma=c["gamma"], lam=c["lam"])
    elif mode == "logreg_tuned":
        c = tuned_cfgs["logreg"]
        clf = OnlineLogReg(48, lr=c["lr"], wd=c["wd"])
    else:
        net, opt, extra = make_gru_eeg(mode, 48)
        sc = 0

    accs = []
    per_s_all = {s: [] for s in sids}
    per_s_q4 = {s: [] for s in sids}
    for k, (s, flip) in enumerate(shifts):
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        if mode == "v33_H1":
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    sq, td = fmt_48(Xtr[i], rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            cs = [run_episode_v3_cpp(m, fmt_48(Xte[i], erng)[0].unsqueeze(1), yte[i:i+1], 6, train=False, n_threads=1)[0] for i in range(len(Xte))]
        elif mode in ("ridge_last60", "online_logreg", "ridge_win_tuned", "ridge_exp_tuned", "logreg_tuned"):
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        else:
            with torch.enable_grad():
                for _ in range(8):
                    sc = gru_pass(net, opt, mode, extra, Xtr, ytr, lambda x: fmt_48(x, rng), rng, sc)
            net.eval()
            with torch.no_grad():
                cs = [float((net.forward_episode(fmt_48(Xte[i], erng)[0].unsqueeze(1), 6, reset_episode=True)[0].argmax(-1) == yte[i:i+1]).item()) for i in range(len(Xte))]
            net.train()
        a = 100.0 * sum(cs) / len(cs)
        accs.append(a)
        per_s_all[s].append(a)
        if k >= 75:
            per_s_q4[s].append(a)
    return {
        "mode": mode,
        "seed": seed,
        "seed_all": float(np.mean(accs)),
        "seed_q4": float(np.mean(accs[75:])),
        "per_s_all": {str(s): per_s_all[s] for s in sids},
        "per_s_q4": {str(s): per_s_q4[s] for s in sids},
    }


def worker_p3_person_trace(args):
    mode, proj_type, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())[:32]
    rng = torch.Generator().manual_seed(seed + 3001)
    erng = torch.Generator().manual_seed(seed + 8001)
    npr = np.random.default_rng(seed + 707)

    d_in = 128 if proj_type == "per_session_128d" else 48
    ctx = {}
    for cid, sid in enumerate(sids):
        flip = cid % 2
        if proj_type == "per_session_128d":
            Xtr48, Xte48 = subs[sid]["X_tr_car"], subs[sid]["X_te_car"]
            _, _, Vt = torch.linalg.svd(Xtr48.reshape(-1, 48), full_matrices=False)
            P8 = Vt[:8].T
            Q, _ = torch.linalg.qr(torch.randn(128, 8, generator=rng))
            ctx[cid] = {"Xtr": Xtr48 @ P8, "ytr": subs[sid]["y_tr"] ^ flip, "Xte": Xte48 @ P8, "yte": subs[sid]["y_te"] ^ flip, "U": Q.T.contiguous()}
        else:
            ctx[cid] = {"Xtr": subs[sid]["X_tr_car"], "ytr": subs[sid]["y_tr"] ^ flip, "Xte": subs[sid]["X_te_car"], "yte": subs[sid]["y_te"] ^ flip, "U": None}

    order = npr.permutation(32).tolist()
    while len(order) < 100:
        nxt = npr.permutation(32).tolist()
        if nxt[0] == order[-1]:
            nxt[0], nxt[1] = nxt[1], nxt[0]
        order.extend(nxt)
    order = order[:100]

    if mode in ("v33_H48", "v33_H1"):
        H = 1 if mode == "v33_H1" else 48
        m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=H, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    elif mode == "ridge_last60":
        clf = RidgeLast60(d_in, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(d_in, lr=0.25 if d_in == 128 else 0.15, wd=0.005)
    elif mode == "linear_cols_H48":
        clf = SubspaceLinearColumns(d_in, n_hyper=48, r_rank=3, lr=0.35 if d_in == 128 else 0.20, wd=0.002, seed=seed)
    else:
        net, opt, extra = make_gru_eeg(mode, d_in)
        sc = 0

    def fmt(x, U, g):
        return fmt_128(x, U, g) if proj_type == "per_session_128d" else fmt_48(x, g)

    def ev(cd):
        if mode in ("v33_H48", "v33_H1"):
            cs = [run_episode_v3_cpp(m, fmt(cd["Xte"][i], cd["U"], erng)[0].unsqueeze(1), cd["yte"][i:i+1], 6, train=False, n_threads=1)[0] for i in range(len(cd["Xte"]))]
        elif mode in ("ridge_last60", "online_logreg"):
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt(cd["Xte"][i], cd["U"], erng))) == int(cd["yte"][i]) else 0.0 for i in range(len(cd["Xte"]))]
        elif mode == "linear_cols_H48":
            cs = [clf.run_episode(fmt(cd["Xte"][i], cd["U"], erng)[0], int(cd["yte"][i]), 6, train=False) for i in range(len(cd["Xte"]))]
        else:
            net.eval()
            with torch.no_grad():
                cs = [float((net.forward_episode(fmt(cd["Xte"][i], cd["U"], erng)[0].unsqueeze(1), 6, reset_episode=True)[0].argmax(-1) == cd["yte"][i:i+1]).item()) for i in range(len(cd["Xte"]))]
            net.train()
        return 100.0 * sum(cs) / len(cs)

    seen = set()
    end_all, zn_all, zr_all = [], [], []
    per_c_end = {c: [] for c in range(32)}
    per_c_q4 = {c: [] for c in range(32)}
    per_c_zn = {}
    per_c_zr = {c: [] for c in range(32)}

    for k, cid in enumerate(order):
        cd = ctx[cid]
        is_rev = cid in seen
        z_acc = ev(cd)
        if is_rev:
            zr_all.append(z_acc)
            per_c_zr[cid].append(z_acc)
        else:
            zn_all.append(z_acc)
            per_c_zn[cid] = z_acc
        for pi in range(8):
            if mode in ("v33_H48", "v33_H1"):
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    sq, td = fmt(cd["Xtr"][i], cd["U"], rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            elif mode in ("ridge_last60", "online_logreg"):
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt(cd["Xtr"][i], cd["U"], rng)), int(cd["ytr"][i]))
            elif mode == "linear_cols_H48":
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    clf.run_episode(fmt(cd["Xtr"][i], cd["U"], rng)[0], int(cd["ytr"][i]), 6, train=True)
            else:
                with torch.enable_grad():
                    sc = gru_pass(net, opt, mode, extra, cd["Xtr"], cd["ytr"], lambda x: fmt(x, cd["U"], rng), rng, sc)
            if pi == 0:
                _ = ev(cd)  # Consume exact same erng draws as worker_p3_v33 / _base_p3!
        e_acc = ev(cd)
        end_all.append(e_acc)
        per_c_end[cid].append(e_acc)
        if k >= 75:
            per_c_q4[cid].append(e_acc)
        seen.add(cid)

    per_c_zs_sav = {str(c): float(np.mean(per_c_zr[c]) - per_c_zn[c]) for c in range(32)}
    return {
        "mode": mode,
        "proj": proj_type,
        "seed": seed,
        "seed_all": float(np.mean(end_all)),
        "seed_q4": float(np.mean(end_all[75:])),
        "seed_zs_sav": float(np.mean(zr_all) - np.mean(zn_all)),
        "per_c_end": {str(c): per_c_end[c] for c in range(32)},
        "per_c_q4": {str(c): per_c_q4[c] for c in range(32)},
        "per_c_zs_sav": per_c_zs_sav,
    }


def main():
    t0 = time.time()
    subs = get_fresh()
    sids = sorted(subs.keys())
    sids32 = sids[:32]
    seeds = list(range(11001, 11011))

    s3 = json.loads((ROOT / "results" / "v33_fresh_eeg_s51_s109_blind11001.json").read_text(encoding="utf-8"))
    s3t = json.loads((ROOT / "results" / "v33_eeg_tuned_simple_rivals_blind11001.json").read_text(encoding="utf-8"))
    tuned_cfgs = {k: v["selected_cfg"] for k, v in s3t["blind_results"].items()}

    print("=" * 116, flush=True)
    print(f"ITEM 3: EEG ACROSS-PERSON STATISTICS (P1/P2 N={len(sids)} people; P3 N={len(sids32)} people; seeds 11001..11010)", flush=True)
    print("=" * 116, flush=True)

    # 1. P1 (existing N=49 per-person vectors -> add Wilcoxon signed-rank + Holm)
    p1_ref = s3["p1_within_person"]["v33_H1"]["per_unit"]
    p1_paired = {}
    for m in ["ridge_last60", "online_logreg", "plain", "ppo"]:
        p1_paired[f"v33_vs_{m}"] = paired_across_people(p1_ref, s3["p1_within_person"][m]["per_unit"])
    add_holm_all(p1_paired)

    # 2. P2 (N=49 people across 10 seeds) + P3 (N=32 people across 10 seeds)
    p2_modes = [
        "v33_H1", "ridge_win_tuned", "ridge_exp_tuned", "logreg_tuned",
        "ridge_last60", "online_logreg", "cbp", "sp", "l2_init", "ln_wd", "plain", "ppo",
    ]
    p3_modes_base = ["v33_H48", "linear_cols_H48", "ridge_last60", "online_logreg", "cbp", "sp", "l2_init", "ln_wd", "plain", "ppo"]

    p2_jobs = [(m, s, tuned_cfgs) for m in p2_modes for s in seeds]
    p3_jobs = [(m, pt, s) for pt in ["shared_48d", "per_session_128d"] for m in p3_modes_base for s in seeds]
    p3_jobs += [("v33_H1", "shared_48d", s) for s in seeds]

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        p2_rows = list(ex.map(worker_p2_person_trace, p2_jobs))
        p3_rows = list(ex.map(worker_p3_person_trace, p3_jobs))

    # Aggregate P2 across people (N=49): average each person's scores across seeds
    p2_person_all, p2_person_q4, p2_seed_check = {}, {}, {}
    for m in p2_modes:
        rr = sorted([r for r in p2_rows if r["mode"] == m], key=lambda x: x["seed"])
        # Per-person average across seeds (each seed gets equal weight for `all`, and pooled Q4 appearances for `q4`)
        vec_all = [float(np.mean([np.mean(r["per_s_all"][str(sid)]) for r in rr])) for sid in sids]
        vec_q4 = [float(np.mean([x for r in rr for x in r["per_s_q4"][str(sid)]])) for sid in sids]
        p2_person_all[m] = summarize_exact_t(vec_all)
        p2_person_q4[m] = summarize_exact_t(vec_q4)
        seed_q4_mean = float(np.mean([r["seed_q4"] for r in rr]))
        ref_q4 = (
            s3t["blind_results"][m.replace("_tuned", "")]["q4"]["mean"]
            if m.endswith("_tuned")
            else s3["p2_100shift_pure_48d"][m]["q4"]["mean"]
        )
        p2_seed_check[m] = {"replayed_seed_q4": round(seed_q4_mean, 4), "ref_seed_q4": round(ref_q4, 4), "abs_diff": round(abs(seed_q4_mean - ref_q4), 4)}
        assert abs(seed_q4_mean - ref_q4) <= 0.02, f"P2 parity mismatch for {m}: {seed_q4_mean} vs {ref_q4}"

    p2_paired_all = {}
    p2_paired_q4 = {}
    for m in p2_modes[1:]:
        p2_paired_all[f"v33_vs_{m}"] = paired_across_people(p2_person_all["v33_H1"]["per_unit"], p2_person_all[m]["per_unit"])
        p2_paired_q4[f"v33_vs_{m}"] = paired_across_people(p2_person_q4["v33_H1"]["per_unit"], p2_person_q4[m]["per_unit"])
    add_holm_all(p2_paired_all)
    add_holm_all(p2_paired_q4)

    # Aggregate P3 across people (N=32)
    p3_person = {"shared_48d": {}, "per_session_128d": {}}
    p3_paired = {"shared_48d": {}, "per_session_128d": {}}
    p3_seed_check = {"shared_48d": {}, "per_session_128d": {}}

    for pt in ["shared_48d", "per_session_128d"]:
        ms = (["v33_H1"] + p3_modes_base) if pt == "shared_48d" else p3_modes_base
        for m in ms:
            rr = sorted([r for r in p3_rows if r["proj"] == pt and r["mode"] == m], key=lambda x: x["seed"])
            vec_end = [float(np.mean([np.mean(r["per_c_end"][str(c)]) for r in rr])) for c in range(32)]
            vec_q4 = [float(np.mean([x for r in rr for x in r["per_c_q4"][str(c)]])) for c in range(32)]
            vec_zs = [float(np.mean([r["per_c_zs_sav"][str(c)] for r in rr])) for c in range(32)]
            p3_person[pt][m] = {
                "all": summarize_exact_t(vec_end),
                "q4": summarize_exact_t(vec_q4),
                "zs_sav": summarize_exact_t(vec_zs),
            }
            seed_q4_mean = float(np.mean([r["seed_q4"] for r in rr]))
            seed_zs_mean = float(np.mean([r["seed_zs_sav"] for r in rr]))
            ref_q4 = s3["p3_revisit_100shift"][pt][m]["q4"]["mean"]
            ref_zs = s3["p3_revisit_100shift"][pt][m]["zs_sav"]["mean"]
            p3_seed_check[pt][m] = {
                "q4_abs_diff": round(abs(seed_q4_mean - ref_q4), 4),
                "zs_sav_abs_diff": round(abs(seed_zs_mean - ref_zs), 4),
            }
            assert abs(seed_q4_mean - ref_q4) <= 0.02, f"P3 {pt} Q4 mismatch for {m}: {seed_q4_mean} vs {ref_q4}"
            assert abs(seed_zs_mean - ref_zs) <= 0.02, f"P3 {pt} ZS mismatch for {m}: {seed_zs_mean} vs {ref_zs}"

        # Paired tests across N=32 people
        p3_paired[pt]["v33H48_vs_rivals_zs_sav"] = {}
        for m in p3_modes_base[1:]:
            p3_paired[pt]["v33H48_vs_rivals_zs_sav"][f"v33H48_vs_{m}"] = paired_across_people(
                p3_person[pt]["v33_H48"]["zs_sav"]["per_unit"],
                p3_person[pt][m]["zs_sav"]["per_unit"],
            )
        add_holm_all(p3_paired[pt]["v33H48_vs_rivals_zs_sav"])

        if pt == "shared_48d":
            p3_paired[pt]["v33H1_vs_rivals_all"] = {}
            p3_paired[pt]["v33H1_vs_rivals_q4"] = {}
            for m in p3_modes_base:
                p3_paired[pt]["v33H1_vs_rivals_all"][f"v33H1_vs_{m}"] = paired_across_people(
                    p3_person[pt]["v33_H1"]["all"]["per_unit"],
                    p3_person[pt][m]["all"]["per_unit"],
                )
                p3_paired[pt]["v33H1_vs_rivals_q4"][f"v33H1_vs_{m}"] = paired_across_people(
                    p3_person[pt]["v33_H1"]["q4"]["per_unit"],
                    p3_person[pt][m]["q4"]["per_unit"],
                )
            add_holm_all(p3_paired[pt]["v33H1_vs_rivals_all"])
            add_holm_all(p3_paired[pt]["v33H1_vs_rivals_q4"])

    print("\n--- P2 PURE 48D ACROSS PEOPLE (N=49, averaged over 10 seeds) ---", flush=True)
    for m in p2_modes:
        sa, sq = p2_person_all[m], p2_person_q4[m]
        extra = ""
        if m != "v33_H1":
            pa = p2_paired_all[f"v33_vs_{m}"]
            pq = p2_paired_q4[f"v33_vs_{m}"]
            extra = f" | All diff={pa['mean_diff']:+5.2f}% p_t={pa['p_t_holm']:.2e} p_W={pa['p_wilcoxon_holm']:.2e} | Q4 diff={pq['mean_diff']:+5.2f}% p_t={pq['p_t_holm']:.2e} p_W={pq['p_wilcoxon_holm']:.2e}"
        print(f"  [{m:16s}] All={sa['mean']:5.2f}% (CI {sa['t_ci95']}) | Q4={sq['mean']:5.2f}% (CI {sq['t_ci95']}){extra}", flush=True)

    print("\n--- P3 REVISIT ACROSS PEOPLE (N=32, averaged over 10 seeds) ---", flush=True)
    for pt in ["shared_48d", "per_session_128d"]:
        print(f"  [{pt}]", flush=True)
        for m, d in p3_person[pt].items():
            print(f"    {m:16s} All={d['all']['mean']:5.2f}% (CI {d['all']['t_ci95']}) | Q4={d['q4']['mean']:5.2f}% | ZS_sav={d['zs_sav']['mean']:+5.2f}% (CI {d['zs_sav']['t_ci95']})", flush=True)

    out = {
        "model": "v3.3 (v3.2 minus SST)",
        "cohort_disclosure": "Previously evaluated cohort S051..S109 (first used under v3.2)",
        "n_people_p1_p2": len(sids),
        "n_people_p3": len(sids32),
        "person_ids_p1_p2": sids,
        "person_ids_p3": sids32,
        "blind_seeds": seeds,
        "parity_check_p2_seed_q4": p2_seed_check,
        "parity_check_p3_seed": p3_seed_check,
        "p1_paired_across_people_N49": p1_paired,
        "p2_person_all_N49": p2_person_all,
        "p2_person_q4_N49": p2_person_q4,
        "p2_paired_across_people_all_N49": p2_paired_all,
        "p2_paired_across_people_q4_N49": p2_paired_q4,
        "p3_person_N32": p3_person,
        "p3_paired_across_people_N32": p3_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_eeg_per_person_stats_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved EEG per-person stats in {out['elapsed_s']}s to {out_p} (ALL seed parity diffs <= 0.02%)", flush=True)


if __name__ == "__main__":
    main()
