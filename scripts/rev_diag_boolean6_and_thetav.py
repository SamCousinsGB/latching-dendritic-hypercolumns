"""
Final Two Focused Diagnostics (Run After Suite 4 Completes; Hard Stop on New Experiments Thereafter):
  1. Exact 6-Type Balanced 3-Cue Boolean Classification Diagnostic (n=10 used seeds 11001..11010, equal counts
     of all 6 types across 128D 8-Rule generator at 1x & 4x):
       (1) 3-cue XOR (2/70)
       (2) 1-cue dictator (6/70)
       (3) 2-cue XOR (6/70)
       (4) 3-cue majority (8/70)
       (5) MUX: one cue selects which other cue counts (24/70)
       (6) AND-flip: one cue flips an AND of the other two (24/70)
     Checks whether specific types stall at 87.5% (1 of 8 patterns wrong).
  2. Episode/Batch-Boundary theta_v Harmlessness Check (n=10 used seeds 11001..11010, 8-Rule XOR 1x):
     Pre-registered harmlessness criterion: 90% Student-t CI of (LDH_step - LDH_held_B) strictly inside [-2.0, +2.0],
     tested at B_hold = 1 AND at Hybrid BP-LDH's selected batch size B_hybrid from Suite 4.
"""

import concurrent.futures
import itertools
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
from s2_p4a_scaling_probe import make_multirule_128d_bank
from rev_suite4_fresh12001_prereg import gen_ep_with_oracle, paired_with_tost, apply_holm


def enumerate_6_balanced_classes():
    """Partition all 70 balanced 3-bit Boolean functions into the exact 6 symmetry classes."""
    xs = np.array([[1 if (i >> 2) & 1 else -1, 1 if (i >> 1) & 1 else -1, 1 if i & 1 else -1] for i in range(8)], dtype=float)
    classes = {
        "3cue_xor": [],
        "1cue_dictator": [],
        "2cue_xor": [],
        "3cue_majority": [],
        "mux_select": [],
        "and_flip": [],
    }
    for ones in itertools.combinations(range(8), 4):
        tt = np.zeros(8, dtype=np.int64)
        for idx in ones:
            tt[idx] = 1
        y = 2.0 * tt - 1.0
        w1 = sorted([int(abs(np.dot(y, xs[:, k]))) for k in range(3)], reverse=True)
        w2 = sorted([int(abs(np.dot(y, xs[:, i] * xs[:, j]))) for i in range(3) for j in range(i + 1, 3)], reverse=True)
        w3 = int(abs(np.dot(y, xs[:, 0] * xs[:, 1] * xs[:, 2])))
        if w3 == 8:
            classes["3cue_xor"].append(tt)
        elif w1[0] == 8:
            classes["1cue_dictator"].append(tt)
        elif w2[0] == 8:
            classes["2cue_xor"].append(tt)
        elif w1 == [4, 4, 4] and w3 == 4:
            classes["3cue_majority"].append(tt)
        elif w1 == [4, 4, 0] and w2 == [4, 4, 0] and w3 == 0:
            # MUX: y = x_a if x_c=1 else x_b (two linear weights=4, two quadratic weights=4, zero cubic!)
            classes["mux_select"].append(tt)
        else:
            # AND-flip: y = x_c XOR (x_a AND x_b) -> one linear=4, one quadratic=4, cubic=4 (or similar non-zero w3)
            classes["and_flip"].append(tt)
    counts = {k: len(v) for k, v in classes.items()}
    assert counts == {"3cue_xor": 2, "1cue_dictator": 6, "2cue_xor": 6, "3cue_majority": 8, "mux_select": 24, "and_flip": 24}, f"Unexpected partition: {counts}"
    return classes


def gen_ep_fixed_code(rule, code, d_in=128, distractor_amp=2.65):
    """Exact 8-Rule episode with a deterministic 3-bit cue pattern code in 0..7."""
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g0 = int(torch.randint(3, 7, (1,)).item())
    g1 = int(torch.randint(3, 7, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())
    t0 = g_pre
    t1 = t0 + 1 + g0
    t2 = t1 + 1 + g1
    t_dec = t2 + g_post
    T_total = t_dec + 4

    c0 = 1.0 if ((code >> 2) & 1) else -1.0
    c1 = 1.0 if ((code >> 1) & 1) else -1.0
    c2 = 1.0 if (code & 1) else -1.0
    tgt = torch.tensor([int(rule["action_map"][code])], dtype=torch.long)

    noise_std = 0.22 * (12.0 / d_in) ** 0.5
    seq = noise_std * torch.randn(T_total, 1, d_in)
    seq[t0, 0] += c0 * rule["v_ctx"] * 1.25 + 0.14 * (torch.randn(4) @ rule["U_ctx"].T)
    seq[t1, 0] += c1 * rule["v_eva"] * 1.25 + 0.14 * (torch.randn(4) @ rule["U_eva"].T)
    seq[t2, 0] += c2 * rule["v_evb"] * 1.25 + 0.14 * (torch.randn(4) @ rule["U_evb"].T)

    dist_times = []
    if t0 > 1:
        dist_times.append(int(torch.randint(0, t0, (1,)).item()))
    for a, b in [(t0 + 1, t1), (t1 + 1, t2)]:
        span = b - a
        if span >= 1:
            n_d = max(1, (span + 4) // 6)
            perm = torch.randperm(span)[:n_d] + a
            dist_times.extend(sorted(perm.tolist()))
    V_d = rule["V_dist_bank"]
    for td in dist_times:
        ds = 1.0 if int(torch.randint(0, 2, (1,)).item()) else -1.0
        di = int(torch.randint(0, V_d.shape[1], (1,)).item())
        seq[td, 0] += ds * V_d[:, di] * distractor_amp
    return seq, tgt, t_dec


def worker_bool6(args):
    cls_name, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    classes = enumerate_6_balanced_classes()
    rng = np.random.default_rng(seed + 555)
    pool = classes[cls_name]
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
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in (4800, 19200):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(550000 + seed * 10 + ep)
                per_rule = []
                per_rule_pat8 = []
                for ri in range(8):
                    pat_acc = []
                    for code in range(8):
                        c = 0.0
                        for _ in range(100):
                            es, et, ed = gen_ep_fixed_code(rules[ri], code)
                            c += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                        pat_acc.append(round(c, 1))  # exact % out of 100 fixed trials
                    per_rule.append(round(float(np.mean(pat_acc)), 2))
                    per_rule_pat8.append(pat_acc)
                out["1x" if ep == 4800 else "4x"] = {
                    "mean": round(float(np.mean(per_rule)), 2),
                    "per_rule": per_rule,
                    "per_rule_8patterns": per_rule_pat8,
                }
    return {"cls": cls_name, "seed": seed, "out": out}


def worker_thetav_hold(args):
    b_hold, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    if b_hold == 0:
        # Standard step-by-step theta_v
        for _ in range(4800):
            seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind="K2_xor")
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    else:
        # Hold theta_v fixed for b_hold episodes per column (approximates batched PyTorch theta_v cadence)
        held_th = m.theta_v.clone()
        pend_th = m.theta_v.clone()
        col_cnt = np.zeros(38, dtype=np.int64)
        for _ in range(4800):
            seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind="K2_xor")
            m.theta_v.copy_(held_th)
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
            ha = int(m.active_h[0].item())
            pend_th[0, ha].copy_(m.theta_v[0, ha])
            col_cnt[ha] += 1
            if col_cnt[ha] >= b_hold:
                held_th[0, ha].copy_(pend_th[0, ha])
                col_cnt[ha] = 0
        m.theta_v.copy_(pend_th)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(440000 + seed)
        corr = 0.0
        for _ in range(800):
            es, _, et, ed = gen_ep_with_oracle(rules, task_kind="K2_xor")
            corr += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
    return {"b_hold": b_hold, "seed": seed, "acc": round(100.0 * corr / 800, 2)}


def main():
    t0 = time.time()
    seeds10 = list(range(11001, 11011))
    # Detect Hybrid BP-LDH's chosen batch size from Suite 4 JSON if available
    b_hybrid = 4
    s4_path = ROOT / "results" / "rev_suite4_fresh12001_prereg.json"
    if s4_path.exists():
        s4 = json.loads(s4_path.read_text(encoding="utf-8"))
        sel = s4.get("raw_selected", {}).get("K2_xor_raw_hybrid_bp_ldh_ldh_pg_1p", "")
        if "_B" in sel:
            b_hybrid = int(sel.split("_B")[-1])
    hold_list = sorted(list({0, 1, 4, 8, b_hybrid}))
    print(f"=== FINAL DIAGNOSTICS (n=10 used seeds 11001..11010 | B_hybrid={b_hybrid}) ===", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        cls_names = ["3cue_xor", "1cue_dictator", "2cue_xor", "3cue_majority", "mux_select", "and_flip"]
        b_res = list(ex.map(worker_bool6, [(c, s) for c in cls_names for s in seeds10]))
        t_res = list(ex.map(worker_thetav_hold, [(bh, s) for bh in hold_list for s in seeds10]))

    bool_sum = {}
    print("\n[Diagnostic 1] Equal-count 6-class balanced 3-cue Boolean maps (8 rules/seed x 10 seeds = 80 rules/class):", flush=True)
    for c in cls_names:
        rr = sorted([x for x in b_res if x["cls"] == c], key=lambda x: x["seed"])
        m1 = [r["out"]["1x"]["mean"] for r in rr]
        m4 = [r["out"]["4x"]["mean"] for r in rr]
        all_r4 = [v for r in rr for v in r["out"]["4x"]["per_rule"]]
        all_p4 = [p for r in rr for p in r["out"]["4x"]["per_rule_8patterns"]]
        n_near_875 = sum(1 for v in all_r4 if 82.0 <= v <= 92.0)
        n_exact_7of8 = sum(1 for pa in all_p4 if sum(x >= 90.0 for x in pa) == 7 and sum(x <= 10.0 for x in pa) == 1)
        bool_sum[c] = {
            "1x": summarize_exact_t(m1),
            "4x": summarize_exact_t(m4),
            "n_rules_82_to_92_at_4x": n_near_875,
            "n_rules_exact_7of8_patterns_at_4x": n_exact_7of8,
            "n_rules_below_95_at_4x": sum(1 for v in all_r4 if v < 95.0),
            "per_rule_8patterns_by_seed_4x": {str(r["seed"]): r["out"]["4x"]["per_rule_8patterns"] for r in rr},
        }
        print(f"  {c:16s}: 1x={bool_sum[c]['1x']['mean']:6.2f}% | 4x={bool_sum[c]['4x']['mean']:6.2f}% {bool_sum[c]['4x']['t_ci95']} | exact 7/8 pats={n_exact_7of8}/80, <95={bool_sum[c]['n_rules_below_95_at_4x']}/80", flush=True)

    ref_step = [r["acc"] for r in sorted([x for x in t_res if x["b_hold"] == 0], key=lambda x: x["seed"])]
    tv_sum, tv_paired = {"step_standard": summarize_exact_t(ref_step)}, {}
    print("\n[Diagnostic 2] theta_v episode/batch-boundary harmlessness check (n=10, 90% CI in [-2,+2]):", flush=True)
    print(f"  step_standard (B=0): {tv_sum['step_standard']['mean']:6.2f}% {tv_sum['step_standard']['t_ci95']}", flush=True)
    for bh in hold_list:
        if bh == 0:
            continue
        vals = [r["acc"] for r in sorted([x for x in t_res if x["b_hold"] == bh], key=lambda x: x["seed"])]
        tv_sum[f"hold_B{bh}"] = summarize_exact_t(vals)
        tv_paired[f"step_vs_hold_B{bh}"] = paired_with_tost(ref_step, vals, margin=2.0)
        pt = tv_paired[f"step_vs_hold_B{bh}"]
        print(f"  hold_B{bh:<12d}: {tv_sum[f'hold_B{bh}']['mean']:6.2f}% | diff={pt['mean_diff']:+5.2f}% 90%CI={pt['diff_t_ci90']} -> {pt['tost_outcome_2pct']}", flush=True)
    apply_holm(tv_paired)

    out = {
        "used_seeds_n10": seeds10,
        "b_hybrid_from_suite4": b_hybrid,
        "bool6_equal_class_diagnostic": bool_sum,
        "thetav_hold_diagnostic": tv_sum,
        "thetav_hold_tost_2pct": tv_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_diag_boolean6_and_thetav_used11001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
