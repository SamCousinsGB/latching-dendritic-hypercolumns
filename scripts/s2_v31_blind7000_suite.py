"""
Stage 2 v3.1 Clean Blind Evaluation (Fresh Untouched Seeds 7001..7020) + Stage 3A P2 Revisit Savings.
24-Core / 32-Thread i9-13900K Parallelized Edition (~2-3 minutes total!).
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
from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    make_adversarial_swapped_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.benchmarks.continual_shifts import generate_shift_episode
from s2_p4a_scaling_probe import (
    summarize,
    make_multirule_128d_bank,
    generate_multirule_128d_episode,
)


def _worker_48d(args):
    H, s, n_train, n_swap = args
    torch.set_num_threads(2)
    torch.manual_seed(s)
    subs = make_random_subspaces(48, seed=s)
    subs_sw = make_adversarial_swapped_subspaces(subs)
    m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
    params = m.count_active_forward_params()

    for _ in range(n_train):
        seq, tgt, tdec, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=2)
    unr = int(m.unrouted_episodes.sum().item())

    def eval_mode(sub_use, mg, xg, perm=False):
        ev = []
        for _ in range(80):
            if perm:
                seq, tgt, tdec, *_ = generate_shift_episode(4, sub_use, invert_target=False, cue_order=(2, 0, 1))
            else:
                seq, tgt, tdec, *_ = generate_streaming_episode(4, sub_use, min_gap=mg, max_gap=xg, distractor_amp=2.65)
            ev.append(run_episode_v3_cpp(m, seq, tgt, tdec, train=False, n_threads=2)[0])
        return 100.0 * sum(ev) / len(ev)

    r1 = eval_mode(subs, 3, 6, False)
    r16 = eval_mode(subs, 48, 96, False)
    rperm = eval_mode(subs, 3, 6, True)
    for _ in range(n_swap):
        seq, tgt, tdec, *_ = generate_streaming_episode(4, subs_sw, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=2)
    rsw = eval_mode(subs_sw, 3, 6, False)
    return params, unr, r1, r16, rperm, rsw


def eval_48d_v31(H, blind_seeds, n_train=2400, n_swap=800):
    t0 = time.time()
    jobs = [(H, s, n_train, n_swap) for s in blind_seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(_worker_48d, jobs))
    params = rows[0][0]
    unr_total = sum(r[1] for r in rows)
    a1x = [r[2] for r in rows]
    a16x = [r[3] for r in rows]
    aperm = [r[4] for r in rows]
    aswap = [r[5] for r in rows]

    ws = round(100.0 * (1.0 - 1.0 / H), 2)
    out = {
        "H": H, "params": params, "write_sparsity_pct": ws,
        "unrouted_episodes_total": unr_total,
        "1x": summarize(a1x), "16x": summarize(a16x), "perm": summarize(aperm), "swap": summarize(aswap),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [BLIND 20-SEED v3.1 H={H:2d} ({params:9,d}p, ws={ws:5.1f}%)] "
        f"1x={out['1x']['mean']:5.2f}% (med {out['1x']['median']:5.2f}%) | "
        f"16x={out['16x']['mean']:5.2f}% | Perm={out['perm']['mean']:5.2f}% | Swap={out['swap']['mean']:5.2f}% "
        f"| unr={unr_total} ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def _worker_128d(args):
    H, s = args
    torch.set_num_threads(2)
    torch.manual_seed(s)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
    m = CorticalHypercolumnNetworkV3(M=4, d_in=128, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
    params = m.count_active_forward_params()
    a3, a48 = 50.0, 50.0
    for ep in range(1, 4801):
        seq, tgt, tdec = generate_multirule_128d_episode(4, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=2)
        if ep in (3000, 4800):
            ev = [
                run_episode_v3_cpp(
                    m, *generate_multirule_128d_episode(4, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=2
                )[0]
                for _ in range(80)
            ]
            sc = 100.0 * sum(ev) / len(ev)
            if ep == 3000:
                a3 = sc
            else:
                a48 = sc
    return params, int(m.unrouted_episodes.sum().item()), a3, a48


def eval_128d_8rule_v31(H, blind_seeds):
    t0 = time.time()
    jobs = [(H, s) for s in blind_seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(_worker_128d, jobs))
    params = rows[0][0]
    unr_total = sum(r[1] for r in rows)
    acc_3k = [r[2] for r in rows]
    acc_48k = [r[3] for r in rows]

    ws = round(100.0 * (1.0 - 1.0 / H), 2)
    out = {
        "H": H, "params": params, "write_sparsity_pct": ws,
        "unrouted_episodes_total": unr_total,
        "acc_at_3000": summarize(acc_3k), "acc_at_4800": summarize(acc_48k),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [BLIND 10-SEED 128D 8-Rule v3.1 H={H:2d} ({params:9,d}p)] "
        f"@3k={out['acc_at_3000']['mean']:5.2f}% | @4.8k={out['acc_at_4800']['mean']:5.2f}% (med {out['acc_at_4800']['median']:5.2f}%) "
        f"| unr={unr_total} ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def _worker_3a_revisit(args):
    s, n_shifts, eps_per_shift, H = args
    torch.set_num_threads(2)
    torch.manual_seed(s)
    m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
    rule_cache = {}
    def get_rule(rid):
        if rid not in rule_cache:
            subs = make_random_subspaces(48, seed=s + 7919 * (rid + 1))
            rule_cache[rid] = (subs, bool(rid % 2 == 1))
        return rule_cache[rid]

    sched = []
    nid = 4
    for sh in range(n_shifts):
        if sh < 4:
            sched.append((sh, sh, False))
        elif sh >= 20 and (sh % 20) < 4:
            sched.append((sh, sh % 20, True))
        else:
            sched.append((sh, nid, False))
            nid += 1

    logs = []
    for sh, rid, is_rev in sched:
        subs, inv = get_rule(rid)
        hist = []
        g50 = 50.0
        for ep in range(1, eps_per_shift + 1):
            seq, tgt, tdec, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            if inv:
                tgt = 1 - tgt
            acc, _ = run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=2)
            hist.append(acc)
            if ep == 50:
                ev50 = []
                for _ in range(10):
                    es, et, ed, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
                    if inv: et = 1 - et
                    ev50.append(run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=2)[0])
                g50 = 100.0 * sum(ev50) / len(ev50)
        ev_end = []
        for _ in range(20):
            es, et, ed, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            if inv: et = 1 - et
            ev_end.append(run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=2)[0])
        logs.append({
            "shift": sh, "is_rev": is_rev,
            "auc": 100.0 * sum(hist) / len(hist),
            "g50": g50,
            "end_acc": 100.0 * sum(ev_end) / len(ev_end),
        })

    q1 = sum(x["end_acc"] for x in logs[:25]) / 25.0
    q4 = sum(x["end_acc"] for x in logs[-25:]) / 25.0
    nq4 = [x["end_acc"] for x in logs[-25:] if not x["is_rev"]]
    r_ic = [x for x in logs if 20 <= x["shift"] <= 23]
    n_ic = [x for x in logs if (16 <= x["shift"] <= 19) or (24 <= x["shift"] <= 27)]
    r_all = [x for x in logs if x["is_rev"]]
    n_all = [x for x in logs if (not x["is_rev"]) and x["shift"] >= 20]
    return (
        q1, q4, sum(nq4) / len(nq4),
        sum(x["g50"] for x in r_ic) / len(r_ic), sum(x["g50"] for x in n_ic) / len(n_ic),
        sum(x["auc"] for x in r_ic) / len(r_ic), sum(x["auc"] for x in n_ic) / len(n_ic),
        sum(x["g50"] for x in r_all) / len(r_all), sum(x["g50"] for x in n_all) / len(n_all),
        sum(x["auc"] for x in r_all) / len(r_all), sum(x["auc"] for x in n_all) / len(n_all),
    )


def run_stage3a_p2_revisit_savings(blind_seeds, n_shifts=100, eps_per_shift=450, H=32):
    t0 = time.time()
    jobs = [(s, n_shifts, eps_per_shift, H) for s in blind_seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(blind_seeds)) as ex:
        rows = list(ex.map(_worker_3a_revisit, jobs))

    q1s, q4s, nov_q4s = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    rev_g50_ic, nov_g50_ic = [r[3] for r in rows], [r[4] for r in rows]
    rev_auc_ic, nov_auc_ic = [r[5] for r in rows], [r[6] for r in rows]
    rev_g50_all, nov_g50_all = [r[7] for r in rows], [r[8] for r in rows]
    rev_auc_all, nov_auc_all = [r[9] for r in rows], [r[10] for r in rows]

    out = {
        "H": H, "n_shifts": n_shifts, "eps_per_shift": eps_per_shift,
        "q1_end_acc": summarize(q1s), "q4_end_acc": summarize(q4s), "novel_q4_end_acc": summarize(nov_q4s),
        "in_capacity_revisit_g50": summarize(rev_g50_ic),
        "in_capacity_novel_g50": summarize(nov_g50_ic),
        "in_capacity_g50_savings": summarize([a - b for a, b in zip(rev_g50_ic, nov_g50_ic)]),
        "in_capacity_auc_savings": summarize([a - b for a, b in zip(rev_auc_ic, nov_auc_ic)]),
        "full100_revisit_g50": summarize(rev_g50_all),
        "full100_novel_g50": summarize(nov_g50_all),
        "full100_g50_savings": summarize([a - b for a, b in zip(rev_g50_all, nov_g50_all)]),
        "full100_auc_savings": summarize([a - b for a, b in zip(rev_auc_all, nov_auc_all)]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [STAGE 3A P2 100-Shift v3.1 H={H} (n={len(blind_seeds)})] "
        f"Q1->Q4={out['q1_end_acc']['mean']:5.2f}%->{out['q4_end_acc']['mean']:5.2f}% (Nov Q4={out['novel_q4_end_acc']['mean']:5.2f}%) | "
        f"In-Cap Rev@50={out['in_capacity_revisit_g50']['mean']:5.1f}% vs Nov={out['in_capacity_novel_g50']['mean']:5.1f}% "
        f"(Savings={out['in_capacity_g50_savings']['mean']:+5.1f}%, AUC={out['in_capacity_auc_savings']['mean']:+5.2f}%) | "
        f"Full100 Savings@50={out['full100_g50_savings']['mean']:+5.1f}% ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v31.json").read_text(encoding="utf-8"))
    blind20 = proto["seed_partition"]["stage2_v31_clean_blind"]
    out_path = ROOT / "results" / "s2_v31_blind7000_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116, flush=True)
    print("STAGE 2 v3.1 CLEAN BLIND SUITE (24-CORE i9-13900K TURBO | FRESH SEEDS 7001..7020) + STAGE 3A REVISIT", flush=True)
    print("=" * 116, flush=True)

    t_all = time.time()
    res = {"version": "v3.1", "blind_seeds": blind20, "v31_48d_headline_20seeds": {}, "v31_128d_8rule_10seeds": {}, "stage3a_p2_revisit_100shifts": {}}

    res["v31_48d_headline_20seeds"]["v31_18K_H1"] = eval_48d_v31(H=1, blind_seeds=blind20)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["v31_48d_headline_20seeds"]["v31_1M_H60"] = eval_48d_v31(H=60, blind_seeds=blind20)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["v31_128d_8rule_10seeds"]["v31_28K_H1"] = eval_128d_8rule_v31(H=1, blind_seeds=blind20[:10])
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["v31_128d_8rule_10seeds"]["v31_1M_H38"] = eval_128d_8rule_v31(H=38, blind_seeds=blind20[:10])
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["stage3a_p2_revisit_100shifts"] = run_stage3a_p2_revisit_savings(blind20[:5], n_shifts=100, eps_per_shift=450, H=32)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 v3.1 blind + Stage 3A revisit results in {time.time()-t_all:.1f}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
