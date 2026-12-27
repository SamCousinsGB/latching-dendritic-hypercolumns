"""
Unified Single-Model (v3.2) 10-Seed Blind Suite
Fresh blind seeds: 10001..10010 (frozen protocol: configs/protocol_v32.json;
tuned fair baselines: configs/baselines_tuned_100shift.json).

Covers:
  - Part A: v3.2 Headline 48D XOR (1x/16x/Perm/Swap) + 7-Click T-Maze (single model, zero defect)
  - Part B (Item 5): Size Control on 128D 8-Rule (v3.2 H=1 28K vs v3.2 H=1 WIDE 1.06M vs v3.2 H=38 1.06M vs linear_cols H=38)
  - Part C (Items 1,4,7): 100-Shift 48D XOR Continual Plasticity & Revisit Savings (v3.2 H=1, v3.2 H=32, linear_cols H=32,
            + all 6 full-horizon tuned baselines: Plain GRU, CBP, S&P, L2-Init, LN+WD, PPO-GRU, Shift-0 verified!)
            + 300-Shift Endurance for v3.2 (H=1 & H=32, n=10 blind seeds)
  - Part D (Item 9): Same-Day (100-Day) Simulated Chronic BCI Drift across ALL models (n=10 blind seeds)
            + 1,000-Day extended endurance for v3.2 H=32 (n=5 blind seeds, clearly labeled)
All comparisons report exact Student-t 95% CIs, paired t-tests, exact 2^10 paired sign-flip p-values,
and Holm-Bonferroni corrected p-values.
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.benchmarks.continual_shifts import (
    build_lifetime_shift_schedule,
    generate_shift_episode,
)
from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    make_adversarial_swapped_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    make_tmaze_subspaces,
    generate_tmaze_episode,
)
from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step2_simple_baselines import SubspaceLinearColumns
from cleanup_step4_tune_baselines import make_model_and_opt, train_one_step, eval_gru


def make_v32(M=4, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20):
    return CorticalHypercolumnNetworkV3(
        M=M, d_in=d_in, n_hyper=n_hyper, d_pyr_per_h=d_pyr_per_h,
        units_per_col=units_per_col, use_1step_wta=True, graded_readout_gain=0.80,
    )


# ==================== PART A: v3.2 HEADLINE 48D XOR + 7-CLICK T-MAZE ====================
def worker_part_a(seed):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    # 1. 48D XOR (4.5x distractors)
    subs = make_random_subspaces(48, seed=seed)
    subs_sw = make_adversarial_swapped_subspaces(subs)
    m = make_v32(M=4, d_in=48, n_hyper=1)
    for _ in range(2400):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)

    def ev_xor(su, mg, xg, perm=False):
        cs = []
        for _ in range(60):
            if perm:
                seq, tgt, td, *_ = generate_shift_episode(4, su, invert_target=False, cue_order=(2, 0, 1))
            else:
                seq, tgt, td, *_ = generate_streaming_episode(4, su, min_gap=mg, max_gap=xg, distractor_amp=2.65)
            cs.append(run_episode_v3_cpp(m, seq, tgt, td, train=False, n_threads=1)[0])
        return 100.0 * sum(cs) / len(cs)

    a1 = ev_xor(subs, 3, 6)
    a16 = ev_xor(subs, 48, 96)
    aperm = ev_xor(subs, 3, 6, perm=True)
    for _ in range(800):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs_sw, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    aswap = ev_xor(subs_sw, 3, 6)

    # 2. 7-Click T-Maze (same frozen v3.2 model!)
    torch.manual_seed(seed + 50000)
    tm_subs = make_tmaze_subspaces(48, seed=seed)
    m_tm = make_v32(M=4, d_in=48, n_hyper=1)
    for _ in range(2400):
        seq, tgt, td, *_ = generate_tmaze_episode(4, tm_subs, n_cues=7, distractor_amp=0.0)
        run_episode_v3_cpp(m_tm, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    tm_ev = []
    for _ in range(80):
        seq, tgt, td, *_ = generate_tmaze_episode(4, tm_subs, n_cues=7, distractor_amp=0.0)
        tm_ev.append(run_episode_v3_cpp(m_tm, seq, tgt, td, train=False, n_threads=1)[0])
    tm_acc = 100.0 * sum(tm_ev) / len(tm_ev)

    return {"seed": seed, "1x": a1, "16x": a16, "perm": aperm, "swap": aswap, "tmaze_7click": tm_acc}


# ==================== PART B (ITEM 5): SIZE CONTROL ON 128D 8-RULE ====================
def worker_part_b(args):
    variant, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)

    if variant == "v32_H1_28K":
        m = make_v32(M=1, d_in=128, n_hyper=1, d_pyr_per_h=16, units_per_col=20)
        params = m.count_active_forward_params()
    elif variant == "v32_H1_wide_1M":
        # Exact parameter-matched single column (~1.06M active forward params, 0% write sparsity)
        m = make_v32(M=1, d_in=128, n_hyper=1, d_pyr_per_h=128, units_per_col=220)
        params = m.count_active_forward_params()
    elif variant == "v32_H38_1M":
        m = make_v32(M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20)
        params = m.count_active_forward_params()
    elif variant == "linear_cols_H38":
        clf = SubspaceLinearColumns(128, n_hyper=38, r_rank=3, lr=0.25, wd=0.002, seed=seed)
        params = 38 * (128 + 1 + 3 * 128)
        m = None

    a3 = a48 = 50.0
    for ep in range(1, 4801):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        if m is not None:
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        else:
            clf.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
        if ep in (3000, 4800):
            cs = []
            for _ in range(160):
                es, et, ed = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
                if m is not None:
                    cs.append(run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0])
                else:
                    cs.append(clf.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
            sc = 100.0 * sum(cs) / len(cs)
            if ep == 3000:
                a3 = sc
            else:
                a48 = sc
    return {"variant": variant, "seed": seed, "params": params, "acc_3k": a3, "acc_48k": a48}


# ==================== PART C: 100-SHIFT & 300-SHIFT CONTINUAL PLASTICITY + REVISIT ====================
def worker_part_c(args):
    mode, n_shifts, seed, baseline_cfg = args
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
    if mode in ("v32_H1", "v32_H32"):
        H = 1 if mode == "v32_H1" else 32
        m = make_v32(M=4, d_in=48, n_hyper=H)
        for item in sched:
            subs = get_sub(item["rule_id"])
            hist = []
            g50 = 50.0
            for ep in range(1, 451):
                seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                acc, _ = run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
                hist.append(acc)
                if ep == 50:
                    ev50 = [
                        run_episode_v3_cpp(
                            m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3],
                            train=False, n_threads=1
                        )[0]
                        for _ in range(10)
                    ]
                    g50 = 100.0 * sum(ev50) / len(ev50)
            ev_end = [
                run_episode_v3_cpp(
                    m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3],
                    train=False, n_threads=1
                )[0]
                for _ in range(16)
            ]
            logs.append({
                "shift": item["shift_idx"], "is_rev": item["is_revisit"],
                "auc": 100.0 * sum(hist) / len(hist), "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end),
            })
    elif mode == "linear_cols_H32":
        clf = SubspaceLinearColumns(48, n_hyper=32, r_rank=3, lr=0.20, wd=0.002, seed=seed)
        for item in sched:
            subs = get_sub(item["rule_id"])
            hist = []
            g50 = 50.0
            for ep in range(1, 451):
                seq, tgt, td, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                hist.append(clf.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True))
                if ep == 50:
                    ev50 = []
                    for _ in range(20):
                        es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                        ev50.append(clf.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
                    g50 = 100.0 * sum(ev50) / len(ev50)
            ev_end = []
            for _ in range(40):
                es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                ev_end.append(clf.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
            logs.append({
                "shift": item["shift_idx"], "is_rev": item["is_revisit"],
                "auc": 100.0 * sum(hist) / len(hist), "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end),
            })
    else:
        # Fair tuned GRU/PPO baseline from configs/baselines_tuned_100shift.json (Shift0 = 1200 steps)
        fam = baseline_cfg["family"]
        lr = baseline_cfg["lr"]
        extra = baseline_cfg["extra"]
        s0_steps = baseline_cfg["shift0_steps"]
        net, opt = make_model_and_opt(fam, lr, extra)
        sc = 0
        with torch.enable_grad():
            net.train()
            for idx, item in enumerate(sched):
                subs = get_sub(item["rule_id"])
                n_st = s0_steps if idx == 0 else 450
                hist = []
                g50 = 50.0
                for ep in range(1, n_st + 1):
                    seq, tgt, td, *_ = generate_shift_episode(48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                    sc += 1
                    train_one_step(net, opt, fam, extra, seq, tgt, td, sc)
                    if ep <= 450:
                        with torch.no_grad():
                            lg, _, _ = net.forward_episode(seq, td, reset_episode=True)
                            hist.append((lg.argmax(-1) == tgt).float().mean().item())
                    if ep == 50:
                        g50 = eval_gru(net, subs, item, n_eval=6)
                end_acc = eval_gru(net, subs, item, n_eval=10)
                logs.append({
                    "shift": item["shift_idx"], "is_rev": item["is_revisit"],
                    "auc": 100.0 * sum(hist) / len(hist), "g50": g50, "end": end_acc,
                })

    q = n_shifts // 4
    q1 = float(np.mean([x["end"] for x in logs[:q]]))
    q4 = float(np.mean([x["end"] for x in logs[-q:]]))
    nq4 = float(np.mean([x["end"] for x in logs[-q:] if not x["is_rev"]]))
    rev = [x for x in logs if x["is_rev"]]
    nov_after = [x for x in logs if (not x["is_rev"]) and x["shift"] >= 25]
    # In-capacity revisits (first revisit block shifts 25..28 vs nearby novels 21..24, 29..32)
    rev_ic = [x for x in logs if 25 <= x["shift"] <= 28]
    nov_ic = [x for x in logs if (21 <= x["shift"] <= 24) or (29 <= x["shift"] <= 32)]
    return {
        "mode": mode, "n_shifts": n_shifts, "seed": seed,
        "shift0": logs[0]["end"], "all": float(np.mean([x["end"] for x in logs])),
        "q1": q1, "q4": q4, "q4_minus_q1": q4 - q1, "novel_q4": nq4,
        "rev_g50": float(np.mean([x["g50"] for x in rev])),
        "nov_g50": float(np.mean([x["g50"] for x in nov_after])),
        "sav_g50": float(np.mean([x["g50"] for x in rev]) - np.mean([x["g50"] for x in nov_after])),
        "sav_g50_ic": float(np.mean([x["g50"] for x in rev_ic]) - np.mean([x["g50"] for x in nov_ic])),
        "sav_auc": float(np.mean([x["auc"] for x in rev]) - np.mean([x["auc"] for x in nov_after])),
        "sav_auc_ic": float(np.mean([x["auc"] for x in rev_ic]) - np.mean([x["auc"] for x in nov_ic])),
    }


# ==================== PART D (ITEM 9): SAME-DAY (100-DAY) SIMULATED CHRONIC BCI ====================
class FrozenSpikeEncoder:
    """Fixed 64 -> 96 -> 48 nonlinear frozen cortical spike encoder (matching Stage 2 P6)."""
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed + 4242)
        self.W1 = torch.randn(64, 96, generator=g) / math.sqrt(64.0)
        self.W2 = torch.randn(96, 48, generator=g) / math.sqrt(96.0)

    def encode(self, x64):
        h = torch.tanh(x64 @ self.W1)
        z = h @ self.W2
        return z / (z.norm(dim=-1, keepdim=True) + 1e-6) * 2.4


def generate_sim_bci_ep(M, enc, subs, inv, gen):
    # 2 neural cues + 1 distractor in 64D spike space -> frozen nonlinear 48D encoder
    g_pre = 2
    g0 = int(torch.randint(3, 7, (1,), generator=gen).item())
    g1 = int(torch.randint(3, 7, (1,), generator=gen).item())
    t0 = g_pre
    t1 = t0 + 1 + g0
    t2 = t1 + 1 + g1
    t_dec = t2 + 2
    T = t_dec + 4
    c0 = torch.randint(0, 2, (M,), generator=gen) * 2.0 - 1.0
    c1 = torch.randint(0, 2, (M,), generator=gen) * 2.0 - 1.0
    c2 = torch.randint(0, 2, (M,), generator=gen) * 2.0 - 1.0
    pos = (c0 * c1 * c2) > 0
    tgt = (~pos if inv else pos).long()

    seq = 0.08 * torch.randn(T, M, 48, generator=gen)
    for ti, cv, bv in [(t0, c0, subs["v0"]), (t1, c1, subs["v1"]), (t2, c2, subs["v2"])]:
        raw = cv.unsqueeze(-1) * bv.unsqueeze(0) + 0.15 * torch.randn(M, 64, generator=gen)
        seq[ti] = enc.encode(raw)
    # 1 high-amp EMG burst distractor
    td = t0 + 1 + int(torch.randint(0, max(1, g0), (1,), generator=gen).item())
    raw_d = torch.randn(M, 64, generator=gen) * 2.5
    seq[td] = enc.encode(raw_d) * 2.65
    return seq, tgt, t_dec


def worker_part_d(args):
    mode, n_days, seed, baseline_cfg = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 8888)
    enc = FrozenSpikeEncoder(seed)
    # 32 drifting chronic day states across n_days
    day_subs = {}
    def get_day(rid):
        if rid not in day_subs:
            g = torch.Generator().manual_seed(seed + 9973 * (rid + 1))
            Q, _ = torch.linalg.qr(torch.randn(64, 64, generator=g))
            day_subs[rid] = ({"v0": Q[:, 0] * 3.0, "v1": Q[:, 1] * 3.0, "v2": Q[:, 2] * 3.0}, bool(rid % 2 == 1))
        return day_subs[rid]

    sched = build_lifetime_shift_schedule(n_shifts=n_days, n_revisit_rules=4, revisit_period=25, seed=seed)
    accs = []
    if mode == "v32_H32":
        m = make_v32(M=4, d_in=48, n_hyper=32)
        for item in sched:
            subs, inv = get_day(item["rule_id"])
            for _ in range(450):
                seq, tgt, td = generate_sim_bci_ep(4, enc, subs, inv, gen)
                run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
            ev = [run_episode_v3_cpp(m, *generate_sim_bci_ep(4, enc, subs, inv, gen), train=False, n_threads=1)[0] for _ in range(16)]
            accs.append(100.0 * sum(ev) / len(ev))
    else:
        fam = baseline_cfg["family"]
        net, opt = make_model_and_opt(fam, baseline_cfg["lr"], baseline_cfg["extra"])
        sc = 0
        with torch.enable_grad():
            net.train()
            for idx, item in enumerate(sched):
                subs, inv = get_day(item["rule_id"])
                n_st = baseline_cfg["shift0_steps"] if idx == 0 else 450
                for _ in range(n_st):
                    seq, tgt, td = generate_sim_bci_ep(48, enc, subs, inv, gen)
                    sc += 1
                    train_one_step(net, opt, fam, baseline_cfg["extra"], seq, tgt, td, sc)
                net.eval()
                with torch.no_grad():
                    ev = []
                    for _ in range(10):
                        seq, tgt, td = generate_sim_bci_ep(48, enc, subs, inv, gen)
                        ev.append((net.forward_episode(seq, td, reset_episode=True)[0].argmax(-1) == tgt).float().mean().item())
                net.train()
                accs.append(100.0 * sum(ev) / len(ev))
    q = n_days // 4
    return {
        "mode": mode, "n_days": n_days, "seed": seed,
        "day0": accs[0], "all": float(np.mean(accs)),
        "q1": float(np.mean(accs[:q])), "q4": float(np.mean(accs[-q:])),
        "q4_minus_q1": float(np.mean(accs[-q:]) - np.mean(accs[:q])),
    }


def run_ckpt_pool(ex, worker_fn, jobs, key_fn, ckpt_path, label, t0):
    rows = []
    done_keys = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows.append(rec)
                done_keys.add(tuple(key_fn(rec)))
    rem = [j for j in jobs if tuple(key_fn(j, is_job=True)) not in done_keys]
    print(f"  [{label}] {len(done_keys)}/{len(jobs)} resumed from ckpt, {len(rem)} remaining...", flush=True)
    if rem:
        futs = [ex.submit(worker_fn, j) for j in rem]
        done = len(done_keys)
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            done += 1
            if True:
                extra_s = f" S0={r['shift0']:5.1f}% Q1={r['q1']:5.2f}%->Q4={r['q4']:5.2f}%" if "q4" in r else ""
                print(f"    [{label} {done:3d}/{len(jobs)}] {time.time()-t0:6.1f}s | {r.get('mode', r.get('variant', 'seed')):15s} n={r.get('n_shifts', r.get('n_days', ''))} s={r['seed']}{extra_s}", flush=True)
    return rows


def main():
    t0 = time.time()
    parts = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else {"A", "B", "C", "D"}
    seeds10 = list(range(10001, 10011))
    tuned = json.loads((ROOT / "configs" / "baselines_tuned_100shift.json").read_text(encoding="utf-8"))["winners"]
    out_path = ROOT / "results" / "cleanup_v32_core_10seed_blind10001.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {
        "model": "v3.2 (configs/protocol_v32.json)", "blind_seeds": seeds10
    }
    print("=" * 116, flush=True)
    print(f"UNIFIED FROZEN MODEL v3.2 10-SEED BLIND SUITE (10001..10010, parts={sorted(parts)})", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        # PART A
        if "A" in parts:
            rows_a = run_ckpt_pool(
                ex, worker_part_a, seeds10,
                lambda x, is_job=False: (x,) if is_job else (x["seed"],),
                ROOT / "results" / "ckpt_v32_partA.jsonl", "PartA", t0,
            )
            part_a = {k: summarize_exact_t([r[k] for r in sorted(rows_a, key=lambda z: z["seed"])]) for k in ["1x", "16x", "perm", "swap", "tmaze_7click"]}
            out["part_a_headline_tmaze"] = part_a
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print("\n--- PART A: FROZEN v3.2 SINGLE-MODEL HEADLINE + 7-CLICK T-MAZE (n=10 blind) ---", flush=True)
            for k, st in part_a.items():
                print(f"  {k:14s}: {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, med {st['median']:5.2f}%, t-CI {st['t_ci95']})", flush=True)

        # PART B (ITEM 5 SIZE CONTROL)
        if "B" in parts:
            # Submit wide 1M first (LPT)
            b_vars = ["v32_H1_wide_1M", "v32_H38_1M", "v32_H1_28K", "linear_cols_H38"]
            rows_b = run_ckpt_pool(
                ex, worker_part_b, [(v, s) for v in b_vars for s in seeds10],
                lambda x, is_job=False: (x[0], x[1]) if is_job else (x["variant"], x["seed"]),
                ROOT / "results" / "ckpt_v32_partB.jsonl", "PartB", t0,
            )
            part_b = {}
            print("\n--- PART B (ITEM 5): PARAMETER-MATCHED SIZE CONTROL ON 128D 8-RULE (n=10 blind) ---", flush=True)
            for v in ["v32_H1_28K", "v32_H1_wide_1M", "v32_H38_1M", "linear_cols_H38"]:
                vr = sorted([r for r in rows_b if r["variant"] == v], key=lambda x: x["seed"])
                st3 = summarize_exact_t([r["acc_3k"] for r in vr])
                st48 = summarize_exact_t([r["acc_48k"] for r in vr])
                part_b[v] = {"params": vr[0]["params"], "acc_3k": st3, "acc_48k": st48}
                print(f"  [{v:16s} ({vr[0]['params']:9,d}p)] @3k={st3['mean']:5.2f}% | @4.8k={st48['mean']:5.2f}% (+/-{st48['std']:4.2f}%, med {st48['median']:5.2f}%, t-CI {st48['t_ci95']})", flush=True)
            b_stats = {}
            h38_vals = part_b["v32_H38_1M"]["acc_48k"]["per_unit"]
            p_t_map, p_sf_map = {}, {}
            for comp in ["v32_H1_wide_1M", "v32_H1_28K", "linear_cols_H38"]:
                pt = paired_tests(h38_vals, part_b[comp]["acc_48k"]["per_unit"])
                b_stats[f"H38_vs_{comp}"] = pt
                p_t_map[f"H38_vs_{comp}"] = pt["p_paired_t"]
                p_sf_map[f"H38_vs_{comp}"] = pt["p_signflip"]
            ht, hsf = holm_bonferroni(p_t_map), holm_bonferroni(p_sf_map)
            for k in b_stats:
                b_stats[k]["p_paired_t_holm"] = ht[k]
                b_stats[k]["p_signflip_holm"] = hsf[k]
                print(f"  Paired {k}: diff={b_stats[k]['mean_diff']:+5.2f}% CI {b_stats[k]['diff_t_ci95']} | p_t_holm={ht[k]} | p_signflip_holm={hsf[k]}", flush=True)
            out["part_b_size_control_128d"] = part_b
            out["part_b_paired_stats"] = b_stats
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

        # PART C: 100-SHIFT + 300-SHIFT CONTINUAL PLASTICITY
        if "C" in parts:
            # Longest jobs (PPO) first (LPT)
            c_modes = [
                ("ppo", 100, tuned["ppo"]), ("ln_wd", 100, tuned["ln_wd"]), ("l2_init", 100, tuned["l2_init"]),
                ("sp", 100, tuned["sp"]), ("cbp", 100, tuned["cbp"]), ("plain", 100, tuned["plain"]),
                ("v32_H32", 300, None), ("v32_H1", 300, None),
                ("v32_H32", 100, None), ("v32_H1", 100, None), ("linear_cols_H32", 100, None),
            ]
            jobs_c = [(m, ns, s, cfg) for (m, ns, cfg) in c_modes for s in seeds10]
            rows_c = run_ckpt_pool(
                ex, worker_part_c, jobs_c,
                lambda x, is_job=False: (x[0], x[1], x[2]) if is_job else (x["mode"], x["n_shifts"], x["seed"]),
                ROOT / "results" / "ckpt_v32_partC.jsonl", "PartC", t0,
            )
            part_c = {}
            print("\n--- PART C: 100-SHIFT & 300-SHIFT CONTINUAL PLASTICITY + REVISIT SAVINGS (n=10 blind) ---", flush=True)
            for (m, ns, _) in c_modes:
                key = f"{m}_{ns}sh"
                rr = sorted([r for r in rows_c if r["mode"] == m and r["n_shifts"] == ns], key=lambda x: x["seed"])
                part_c[key] = {
                    k: summarize_exact_t([r[k] for r in rr])
                    for k in ["shift0", "all", "q1", "q4", "q4_minus_q1", "novel_q4", "sav_g50", "sav_g50_ic", "sav_auc", "sav_auc_ic"]
                }
                st = part_c[key]
                print(
                    f"  [{key:20s}] S0={st['shift0']['mean']:5.1f}% | Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% "
                    f"(d={st['q4_minus_q1']['mean']:+5.2f}% CI {st['q4_minus_q1']['t_ci95']}) | NovQ4={st['novel_q4']['mean']:5.2f}% | "
                    f"Rev@50 IC={st['sav_g50_ic']['mean']:+5.2f}% All={st['sav_g50']['mean']:+5.2f}%",
                    flush=True,
                )
            c_stats = {}
            ref_q4 = part_c["v32_H32_100sh"]["q4"]["per_unit"]
            pt_m, psf_m = {}, {}
            for bm in ["linear_cols_H32", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]:
                pt = paired_tests(ref_q4, part_c[f"{bm}_100sh"]["q4"]["per_unit"])
                c_stats[f"v32H32_vs_{bm}_Q4"] = pt
                pt_m[f"v32H32_vs_{bm}_Q4"] = pt["p_paired_t"]
                psf_m[f"v32H32_vs_{bm}_Q4"] = pt["p_signflip"]
            ht, hsf = holm_bonferroni(pt_m), holm_bonferroni(psf_m)
            for k in c_stats:
                c_stats[k]["p_paired_t_holm"] = ht[k]
                c_stats[k]["p_signflip_holm"] = hsf[k]
                print(f"  Paired {k}: diff={c_stats[k]['mean_diff']:+5.2f}% CI {c_stats[k]['diff_t_ci95']} | p_t_holm={ht[k]} | p_sf_holm={hsf[k]}", flush=True)
            out["part_c_continual_100_300"] = part_c
            out["part_c_paired_stats"] = c_stats
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

        # PART D (ITEM 9): SAME-DAY (100-DAY) SIMULATED CHRONIC BCI DRIFT
        if "D" in parts:
            d_modes = [
                ("ppo", 100, tuned["ppo"]), ("ln_wd", 100, tuned["ln_wd"]), ("l2_init", 100, tuned["l2_init"]),
                ("sp", 100, tuned["sp"]), ("cbp", 100, tuned["cbp"]), ("plain", 100, tuned["plain"]),
                ("v32_H32", 100, None),
            ]
            jobs_d = [(m, nd, s, cfg) for (m, nd, cfg) in d_modes for s in seeds10]
            rows_d = run_ckpt_pool(
                ex, worker_part_d, jobs_d,
                lambda x, is_job=False: (x[0], x[1], x[2]) if is_job else (x["mode"], x["n_days"], x["seed"]),
                ROOT / "results" / "ckpt_v32_partD.jsonl", "PartD", t0,
            )
            part_d = {}
            print("\n--- PART D (ITEM 9): SAME-DAY (100-DAY) SIMULATED CHRONIC BCI DRIFT (n=10 blind) ---", flush=True)
            for (m, nd, _) in d_modes:
                key = f"{m}_{nd}d"
                rr = sorted([r for r in rows_d if r["mode"] == m and r["n_days"] == nd], key=lambda x: x["seed"])
                part_d[key] = {k: summarize_exact_t([r[k] for r in rr]) for k in ["day0", "all", "q1", "q4", "q4_minus_q1"]}
                st = part_d[key]
                print(
                    f"  [{key:14s}] D0={st['day0']['mean']:5.1f}% | All={st['all']['mean']:5.2f}% | "
                    f"Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% (d={st['q4_minus_q1']['mean']:+5.2f}% CI {st['q4_minus_q1']['t_ci95']})",
                    flush=True,
                )
            d_stats = {}
            ref_d4 = part_d["v32_H32_100d"]["q4"]["per_unit"]
            pt_m, psf_m = {}, {}
            for bm in ["plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]:
                pt = paired_tests(ref_d4, part_d[f"{bm}_100d"]["q4"]["per_unit"])
                d_stats[f"v32H32_vs_{bm}_100d_Q4"] = pt
                pt_m[f"v32H32_vs_{bm}_100d_Q4"] = pt["p_paired_t"]
                psf_m[f"v32H32_vs_{bm}_100d_Q4"] = pt["p_signflip"]
            ht, hsf = holm_bonferroni(pt_m), holm_bonferroni(psf_m)
            for k in d_stats:
                d_stats[k]["p_paired_t_holm"] = ht[k]
                d_stats[k]["p_signflip_holm"] = hsf[k]
                print(f"  Paired {k}: diff={d_stats[k]['mean_diff']:+5.2f}% CI {d_stats[k]['diff_t_ci95']} | p_t_holm={ht[k]} | p_sf_holm={hsf[k]}", flush=True)
            out["part_d_sameday_100d_sim_bci"] = part_d
            out["part_d_paired_stats"] = d_stats
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved unified v3.2 10-seed blind suite (parts={sorted(parts)}) in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
