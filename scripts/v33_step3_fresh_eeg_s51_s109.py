"""
v3.3 Fresh Blind Suite Step 3: Pre-Registered Fresh EEG Cohort (PhysioNet S051..S109, N=49 valid people),
evaluated on fresh blind seeds 11001..11010 (n=10) with paired baselines on IDENTICAL seeds:
  - P1: Within-person stationary decoding (N=49 people, exact t_crit=2.0106)
  - P2: Pure 48D 100-shift stream (v3.3 H=1 + all 8 baselines)
  - P3: 100-shift revisit stream (per_session_128d + shared_48d + v3.3 H=1 shared_48d control + routing purity)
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
from cleanup_step2_simple_baselines import RidgeLast60, OnlineLogReg, SubspaceLinearColumns, extract_trial_vec
from cleanup_step6_fresh_eeg_s51_s109 import (
    get_fresh, fmt_48, fmt_128, make_gru_eeg, gru_pass,
    worker_p1_person as _base_p1,
    worker_p2_100shift as _base_p2,
    worker_p3_revisit as _base_p3,
)


def worker_p1_v33(args):
    mode, sid, seed = args
    if mode != "v33_H1":
        return _base_p1(args)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    Xtr, ytr = subs[sid]["X_tr_car"], subs[sid]["y_tr"]
    Xte, yte = subs[sid]["X_te_car"], subs[sid]["y_te"]
    rng = torch.Generator().manual_seed(seed + sid * 13)
    erng = torch.Generator().manual_seed(seed + sid * 13 + 7777)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    for _ in range(8):
        for i in torch.randperm(len(Xtr), generator=rng).tolist():
            sq, td = fmt_48(Xtr[i], rng)
            run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[i:i+1], td, train=True, sleep_interval=20, n_threads=1)
    cs = []
    for i in range(len(Xte)):
        sq, td = fmt_48(Xte[i], erng)
        cs.append(run_episode_v3_cpp(m, sq.unsqueeze(1), yte[i:i+1], td, train=False, n_threads=1)[0])
    return mode, sid, seed, 100.0 * sum(cs) / len(cs)


def worker_p2_v33(args):
    mode, seed = args
    if mode != "v33_H1":
        return _base_p2(args)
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
    m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    accs = []
    for s, flip in shifts:
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        for _ in range(8):
            for i in torch.randperm(len(Xtr), generator=rng).tolist():
                sq, td = fmt_48(Xtr[i], rng)
                run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[i:i+1], td, train=True, sleep_interval=20, n_threads=1)
        cs = [run_episode_v3_cpp(m, fmt_48(Xte[i], erng)[0].unsqueeze(1), yte[i:i+1], 6, train=False, n_threads=1)[0] for i in range(len(Xte))]
        accs.append(100.0 * sum(cs) / len(cs))
    return {"mode": mode, "seed": seed, "all": float(np.mean(accs)), "q1": float(np.mean(accs[:25])), "q4": float(np.mean(accs[75:])), "d": float(np.mean(accs[75:]) - np.mean(accs[:25]))}


def worker_p3_v33(args):
    mode, proj_type, seed = args
    if mode not in ("v33_H48", "v33_H1"):
        return _base_p3(args)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())[:32]
    rng = torch.Generator().manual_seed(seed + 3001)
    erng = torch.Generator().manual_seed(seed + 8001)
    npr = np.random.default_rng(seed + 707)
    d_in = 128 if proj_type == "per_session_128d" else 48
    H = 1 if mode == "v33_H1" else 48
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

    m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=H, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    def fmt(x, U, g):
        return fmt_128(x, U, g) if proj_type == "per_session_128d" else fmt_48(x, g)
    def ev(cd):
        cs = []
        hs = []
        for i in range(len(cd["Xte"])):
            sq, td = fmt(cd["Xte"][i], cd["U"], erng)
            cs.append(run_episode_v3_cpp(m, sq.unsqueeze(1), cd["yte"][i:i+1], td, train=False, n_threads=1)[0])
            hs.append(int(m.active_h[0].item()))
        return 100.0 * sum(cs) / len(cs), hs

    seen = set()
    zs_nov, zs_rev, p1_nov, p1_rev, end_all = [], [], [], [], []
    col_counts = np.zeros((H, 32), dtype=np.int64)
    for cid in order:
        cd = ctx[cid]
        z_acc, hs = ev(cd)
        if cid in seen:
            zs_rev.append(z_acc)
        else:
            zs_nov.append(z_acc)
        for p in range(8):
            for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                sq, td = fmt(cd["Xtr"][i], cd["U"], rng)
                run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            if p == 0:
                p1_acc, _ = ev(cd)
                (p1_rev if cid in seen else p1_nov).append(p1_acc)
        e_acc, _ = ev(cd)
        end_all.append(e_acc)
        seen.add(cid)
    # Final purity pass over all 32 people
    for cid in range(32):
        _, hs = ev(ctx[cid])
        for h in hs:
            col_counts[h, cid] += 1
    tot_tr = max(1, int(col_counts.sum()))
    col_purity = 100.0 * float(col_counts.max(axis=1).sum()) / tot_tr
    pers_cons = 100.0 * float(col_counts.max(axis=0).sum()) / tot_tr
    return {
        "mode": mode, "proj": proj_type, "seed": seed,
        "all": float(np.mean(end_all)), "q1": float(np.mean(end_all[:25])), "q4": float(np.mean(end_all[75:])),
        "zs_nov": float(np.mean(zs_nov)), "zs_rev": float(np.mean(zs_rev)), "zs_sav": float(np.mean(zs_rev) - np.mean(zs_nov)),
        "p1_sav": float(np.mean(p1_rev) - np.mean(p1_nov)),
        "col_purity_pct": round(col_purity, 2), "person_consistency_pct": round(pers_cons, 2),
    }


def main():
    t0 = time.time()
    subs = get_fresh()
    sids = sorted(subs.keys())
    seeds = list(range(11001, 11011))
    print("=" * 116, flush=True)
    print(f"v3.3 FRESH BLIND SUITE STEP 3: PRE-REGISTERED EEG S051..S109 (N={len(sids)} people, blind seeds 11001..11010)", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        # P1 Within-Person (N=49 x 3 seeds)
        p1_modes = ["v33_H1", "ridge_last60", "online_logreg", "plain", "ppo"]
        p1_rows = list(ex.map(worker_p1_v33, [(m, sid, s) for m in p1_modes for sid in sids for s in seeds[:3]]))
        p1_sum = {}
        for m in p1_modes:
            per_p = [float(np.mean([r[3] for r in p1_rows if r[0] == m and r[1] == sid])) for sid in sids]
            p1_sum[m] = summarize_exact_t(per_p)
        p1_paired = {f"v33_vs_{m}": paired_tests(p1_sum["v33_H1"]["per_unit"], p1_sum[m]["per_unit"]) for m in p1_modes[1:]}
        ht, hs = holm_bonferroni({k: v["p_paired_t"] for k, v in p1_paired.items()}), holm_bonferroni({k: v["p_signflip"] for k, v in p1_paired.items()})
        for k in p1_paired:
            p1_paired[k]["p_t_holm"], p1_paired[k]["p_sf_holm"] = ht[k], hs[k]

        # P2 Pure 48D 100-Shift (n=10 blind 11001..11010)
        p2_modes = ["v33_H1", "ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]
        p2_rows = list(ex.map(worker_p2_v33, [(m, s) for m in p2_modes for s in seeds]))
        p2_sum = {}
        for m in p2_modes:
            rr = sorted([r for r in p2_rows if r["mode"] == m], key=lambda x: x["seed"])
            p2_sum[m] = {k: summarize_exact_t([r[k] for r in rr]) for k in ["all", "q1", "q4", "d"]}
        p2_paired = {f"v33_vs_{m}_Q4": paired_tests(p2_sum["v33_H1"]["q4"]["per_unit"], p2_sum[m]["q4"]["per_unit"]) for m in p2_modes[1:]}
        ht, hs = holm_bonferroni({k: v["p_paired_t"] for k, v in p2_paired.items()}), holm_bonferroni({k: v["p_signflip"] for k, v in p2_paired.items()})
        for k in p2_paired:
            p2_paired[k]["p_t_holm"], p2_paired[k]["p_sf_holm"] = ht[k], hs[k]

        # P3 Revisit (per_session_128d + shared_48d + v33_H1 shared_48d purity control)
        p3_modes = ["v33_H48", "linear_cols_H48", "ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]
        p3_jobs = [(m, pt, s) for pt in ["per_session_128d", "shared_48d"] for m in p3_modes for s in seeds]
        p3_jobs += [("v33_H1", "shared_48d", s) for s in seeds]
        p3_rows = list(ex.map(worker_p3_v33, p3_jobs))

    p3_sum = {"per_session_128d": {}, "shared_48d": {}}
    p3_paired = {"per_session_128d": {}, "shared_48d": {}}
    for pt in ["per_session_128d", "shared_48d"]:
        ms = p3_modes + (["v33_H1"] if pt == "shared_48d" else [])
        for m in ms:
            rr = sorted([r for r in p3_rows if r["proj"] == pt and r["mode"] == m], key=lambda x: x["seed"])
            p3_sum[pt][m] = {k: summarize_exact_t([r[k] for r in rr]) for k in ["all", "q4", "zs_nov", "zs_rev", "zs_sav", "p1_sav"]}
            if m in ("v33_H48", "v33_H1"):
                p3_sum[pt][m]["col_purity_pct"] = summarize_exact_t([r["col_purity_pct"] for r in rr])
                p3_sum[pt][m]["person_consistency_pct"] = summarize_exact_t([r["person_consistency_pct"] for r in rr])
        ref_zs = p3_sum[pt]["v33_H48"]["zs_sav"]["per_unit"]
        for m in p3_modes[1:]:
            p3_paired[pt][f"v33_vs_{m}_zs_sav"] = paired_tests(ref_zs, p3_sum[pt][m]["zs_sav"]["per_unit"])
        ht = holm_bonferroni({k: v["p_paired_t"] for k, v in p3_paired[pt].items()})
        hs = holm_bonferroni({k: v["p_signflip"] for k, v in p3_paired[pt].items()})
        for k in p3_paired[pt]:
            p3_paired[pt][k]["p_t_holm"], p3_paired[pt][k]["p_sf_holm"] = ht[k], hs[k]

    print("\n--- P1 WITHIN-PERSON (N=49) ---", flush=True)
    for m in p1_modes:
        st = p1_sum[m]
        print(f"  [{m:14s}] {st['mean']:5.2f}% (+/-{st['std']:5.2f}%, CI {st['t_ci95']})", flush=True)
    print("\n--- P2 PURE 48D 100-SHIFT (n=10 blind 11001..11010) ---", flush=True)
    for m in p2_modes:
        st = p2_sum[m]
        pt_s = "" if m == "v33_H1" else f" | diff={p2_paired['v33_vs_'+m+'_Q4']['mean_diff']:+5.2f}% p_t={p2_paired['v33_vs_'+m+'_Q4']['p_t_holm']:.2e}"
        print(f"  [{m:14s}] Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% (CI {st['q4']['t_ci95']}){pt_s}", flush=True)
    print("\n--- P3 REVISIT (32 people, n=10 blind 11001..11010) ---", flush=True)
    for pt in ["per_session_128d", "shared_48d"]:
        print(f"  [{pt}]", flush=True)
        for m in p3_sum[pt]:
            st = p3_sum[pt][m]
            pur = f" | ColPur={st['col_purity_pct']['mean']:.1f}% PersCons={st['person_consistency_pct']['mean']:.1f}%" if "col_purity_pct" in st else ""
            print(f"    {m:16s} Q4={st['q4']['mean']:5.2f}% ZS_rev={st['zs_rev']['mean']:5.2f}% ZS_sav={st['zs_sav']['mean']:+5.2f}% (CI {st['zs_sav']['t_ci95']}){pur}", flush=True)

    out = {
        "model": "v3.3 (v3.2 minus SST)",
        "protocol": "configs/protocol_eeg_s51_s109_prereg.json",
        "n_valid_people": len(sids),
        "blind_seeds": seeds,
        "p1_within_person": p1_sum, "p1_paired_across_people": p1_paired,
        "p2_100shift_pure_48d": p2_sum, "p2_paired_stats": p2_paired,
        "p3_revisit_100shift": p3_sum, "p3_paired_stats": p3_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_fresh_eeg_s51_s109_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved v3.3 Step 3 EEG results in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
