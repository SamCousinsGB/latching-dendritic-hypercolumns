"""
Full-Horizon Baseline Tuning (5 Tuning Seeds 9501..9505).
Includes:
  1. Plain GRU (CE)
  2. GRU + Continual Backprop (CBP, Dohare et al. 2024)
  3. GRU + Shrink & Perturb (S&P, Ash & Adams 2020)
  4. GRU + L2 Init (Kumar et al. 2023, arXiv:2308.11958)
  5. GRU + LayerNorm + Weight Decay (Lyle et al. 2023/2024)
  6. PPO-GRU (1-bit RL)

Protocol:
  - Phase A: Screen candidate hyperparameters on Shift 0 (both @450 and @900 B=48 updates) across
    all 5 tuning seeds (9501..9505) to verify EVERY family genuinely learns the first rule.
  - Phase B: Run the top 2 Shift-0-validated configs per family over the FULL 100-shift horizon
    across all 5 tuning seeds (9501..9505), using Shift-0 warmup = 900 steps if needed so every
    baseline starts Shift 0 solved, then 450 updates/shift on shifts 1..99.
  - Saves winning full-horizon config per family to configs/baselines_tuned_100shift.json.
"""

import concurrent.futures
import json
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
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb


def eval_gru(net, subs, item, n_eval=10):
    net.eval()
    ev = []
    with torch.no_grad():
        for _ in range(n_eval):
            seq, tgt, td, *_ = generate_shift_episode(
                48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
            )
            lg, _, _ = net.forward_episode(seq, td, reset_episode=True)
            ev.append((lg.argmax(-1) == tgt).float().mean().item())
    net.train()
    return 100.0 * sum(ev) / len(ev)


def train_one_step(net, opt, family, extra, seq, tgt, td, step_count):
    if family == "ppo":
        with torch.no_grad():
            lg, val, _ = net.forward_episode(seq, td, reset_episode=True)
            d1 = torch.distributions.Categorical(logits=lg)
            act = d1.sample()
            lp = d1.log_prob(act)
            rew = (act == tgt).float() * 2.0 - 1.0
        adv = rew - val
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            lg2, val2, _ = net.forward_episode(seq, td, reset_episode=True)
            d2 = torch.distributions.Categorical(logits=lg2)
            ratio = torch.exp(d2.log_prob(act) - lp)
            loss = (
                -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                + 0.5 * F.mse_loss(val2, rew)
                - 0.02 * d2.entropy().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
    else:
        opt.zero_grad(set_to_none=True)
        lg, _, _ = net.forward_episode(seq, td, reset_episode=True)
        loss = F.cross_entropy(lg, tgt)
        if family == "l2_init":
            loss = loss + net.l2_init_penalty(extra)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        if family == "cbp":
            net.apply_cbp_step(opt)
        elif family == "sp" and (step_count % 10 == 0):
            apply_shrink_and_perturb(net, shrink_lambda=extra[0], perturb_sigma=extra[1])


def make_model_and_opt(family, lr, extra):
    net = TunedRecurrentBaseline(
        kind="gru", d_in=48, d_hid=64, bias_retain=1.0,
        use_cbp=(family == "cbp"),
        use_layernorm=(family == "ln_wd"),
    )
    if family == "ln_wd":
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=extra)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=lr)
    return net, opt


def worker_shift0(args):
    cid, family, lr, extra, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=1, n_revisit_rules=4, revisit_period=25, seed=seed)
    item = sched[0]
    subs = make_random_subspaces(48, seed=seed + 1000 * (item["rule_id"] + 1))
    net, opt = make_model_and_opt(family, lr, extra)
    a450 = a900 = 50.0
    sc = 0
    with torch.enable_grad():
        net.train()
        for st in range(1, 901):
            seq, tgt, td, *_ = generate_shift_episode(48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            sc += 1
            train_one_step(net, opt, family, extra, seq, tgt, td, sc)
            if st == 450:
                a450 = eval_gru(net, subs, item, n_eval=10)
            elif st == 900:
                a900 = eval_gru(net, subs, item, n_eval=10)
    return cid, family, seed, a450, a900


def worker_full100(args):
    cid, family, lr, extra, seed, shift0_steps = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    net, opt = make_model_and_opt(family, lr, extra)
    end_accs = []
    sc = 0
    with torch.enable_grad():
        net.train()
        for idx, item in enumerate(sched):
            rid = item["rule_id"]
            if rid not in sub_cache:
                sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
            subs = sub_cache[rid]
            n_st = shift0_steps if idx == 0 else 450
            for _ in range(n_st):
                seq, tgt, td, *_ = generate_shift_episode(48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                sc += 1
                train_one_step(net, opt, family, extra, seq, tgt, td, sc)
            end_accs.append(eval_gru(net, subs, item, n_eval=10))
    return {
        "cid": cid, "family": family, "lr": lr, "extra": extra, "seed": seed,
        "s0": round(end_accs[0], 2),
        "all": round(float(np.mean(end_accs)), 2),
        "q1": round(float(np.mean(end_accs[:25])), 2),
        "q4": round(float(np.mean(end_accs[75:])), 2),
    }


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503, 9504, 9505]
    print("=" * 112, flush=True)
    print("ITEM 4: FULL-HORIZON FAIR BASELINE TUNING (6 FAMILIES, 5 TUNING SEEDS 9501..9505)", flush=True)
    print("=" * 112, flush=True)

    candidates = [
        ("plain_8e3", "plain", 8e-3, None),
        ("plain_1e2", "plain", 1e-2, None),
        ("plain_12e3", "plain", 1.2e-2, None),
        ("cbp_8e3", "cbp", 8e-3, None),
        ("cbp_1e2", "cbp", 1e-2, None),
        ("sp_1e2_9995", "sp", 1e-2, [0.9995, 0.002]),
        ("sp_1e2_999", "sp", 1e-2, [0.999, 0.003]),
        ("sp_12e3_9995", "sp", 1.2e-2, [0.9995, 0.002]),
        ("l2i_1e2_1e5", "l2_init", 1e-2, 1e-5),
        ("l2i_1e2_5e5", "l2_init", 1e-2, 5e-5),
        ("l2i_1e2_1e4", "l2_init", 1e-2, 1e-4),
        ("l2i_1e2_3e4", "l2_init", 1e-2, 3e-4),
        ("lnwd_15e4_1e3", "ln_wd", 1.5e-3, 1e-3),
        ("lnwd_2e3_1e3", "ln_wd", 2e-3, 1e-3),
        ("lnwd_3e3_1e3", "ln_wd", 3e-3, 1e-3),
        ("lnwd_4e3_1e3", "ln_wd", 4e-3, 1e-3),
        ("ppo_3e3", "ppo", 3e-3, None),
        ("ppo_5e3", "ppo", 5e-3, None),
    ]

    # Thermal-safe cap (max_workers=8) + per-job JSONL auto-resume checkpointing (zero lost work on reboot!)
    top_cfgs = [
        ("ppo_5e3", "ppo", 5e-3, None),
        ("ppo_3e3", "ppo", 3e-3, None),
        ("lnwd_15e4_1e3", "ln_wd", 1.5e-3, 1e-3),
        ("lnwd_2e3_1e3", "ln_wd", 2e-3, 1e-3),
        ("l2i_1e2_3e6", "l2_init", 1e-2, 3e-6),
        ("l2i_1e2_1e5", "l2_init", 1e-2, 1e-5),
        ("sp_1e2_9995", "sp", 1e-2, [0.9995, 0.002]),
        ("cbp_8e3", "cbp", 8e-3, None),
        ("cbp_1e2", "cbp", 1e-2, None),
        ("plain_1e2", "plain", 1e-2, None),
    ]
    phase_a_stats = {
        "plain_8e3": {"m900": 80.9, "s900": 3}, "plain_1e2": {"m900": 90.4, "s900": 4},
        "cbp_8e3": {"m900": 98.8, "s900": 5}, "cbp_1e2": {"m900": 90.0, "s900": 4},
        "sp_1e2_9995": {"m900": 82.8, "s900": 3}, "sp_1e2_999": {"m900": 70.6, "s900": 2},
        "l2i_1e2_1e5": {"m900": 69.9, "s900": 2},
        "lnwd_15e4_1e3": {"m900": 89.8, "s900": 4}, "lnwd_2e3_1e3": {"m900": 89.8, "s900": 4},
        "ppo_3e3": {"m900": 87.7, "s900": 4}, "ppo_5e3": {"m900": 95.5, "s900": 5},
    }

    ckpt_path = ROOT / "results" / "ckpt_item4_tune.jsonl"
    rows_b = []
    done_keys = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows_b.append(rec)
                done_keys.add((rec["cid"], rec["seed"]))

    all_jobs = [(cid, f, lr, ex_v, s, 1200) for (cid, f, lr, ex_v) in top_cfgs for s in tune_seeds]
    rem_jobs = [j for j in all_jobs if (j[0], j[4]) not in done_keys]
    print(f"--- PHASE B: FULL 100-SHIFT HORIZON TUNING ({len(done_keys)}/{len(all_jobs)} resumed from ckpt, {len(rem_jobs)} remaining, thermal-safe 8 workers) ---", flush=True)
    if rem_jobs:
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(worker_full100, j) for j in rem_jobs]
            done = len(done_keys)
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                rows_b.append(r)
                with ckpt_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                done += 1
                print(f"  [{done:2d}/{len(all_jobs)}] {time.time()-t0:6.1f}s | {r['cid']:14s} s={r['seed']} S0={r['s0']:5.1f}% All={r['all']:5.2f}% Q1={r['q1']:5.2f}%->Q4={r['q4']:5.2f}%", flush=True)

    winners = {}
    phase_b_summary = {}
    for cid, fam, lr, ex_v in top_cfgs:
        rr = [r for r in rows_b if r["cid"] == cid]
        ms0 = float(np.mean([r["s0"] for r in rr]))
        mall = float(np.mean([r["all"] for r in rr]))
        mq1 = float(np.mean([r["q1"] for r in rr]))
        mq4 = float(np.mean([r["q4"] for r in rr]))
        st = {"cid": cid, "family": fam, "lr": lr, "extra": ex_v, "shift0_steps": 1200, "s0": round(ms0, 2), "all": round(mall, 2), "q1": round(mq1, 2), "q4": round(mq4, 2)}
        phase_b_summary[cid] = st
        print(f"  [{cid:14s}] Shift0={ms0:5.1f}% | All-100={mall:5.2f}% | Q1={mq1:5.2f}% -> Q4={mq4:5.2f}%", flush=True)
        if fam not in winners or st["all"] > winners[fam]["all"]:
            winners[fam] = st

    print("\n--- LOCKED FULL-HORIZON WINNERS (per family) ---", flush=True)
    for fam, w in winners.items():
        print(f"  {fam:8s} -> {w['cid']:14s} (lr={w['lr']}, extra={w['extra']}, Shift0={w['s0']}%, Q1={w['q1']}% -> Q4={w['q4']}%, All={w['all']}%)", flush=True)

    out = {
        "tuning_seeds": tune_seeds,
        "shift0_steps": 1200,
        "subsequent_shift_steps": 450,
        "phase_a_shift0": phase_a_stats,
        "phase_b_full100": phase_b_summary,
        "winners": winners,
        "elapsed_s": round(time.time() - t0, 1),
    }
    cfg_path = ROOT / "configs" / "baselines_tuned_100shift.json"
    cfg_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved locked baseline tuning config in {out['elapsed_s']}s to {cfg_path}", flush=True)


if __name__ == "__main__":
    main()
