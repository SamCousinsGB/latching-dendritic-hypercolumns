import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    make_random_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.benchmarks.continual_shifts import (
    build_lifetime_shift_schedule,
    generate_shift_episode,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from s1_blind4000_part1_fast import run_rnn_seed
from s1_p1_difficulty_ladder_and_b1 import run_online

torch.set_num_threads(8)


def t_crit_95(n):
    table = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
        8: 2.365, 9: 2.306, 10: 2.262, 15: 2.145, 20: 2.093,
    }
    return table.get(n, 1.96)


def summarize_dist(vals):
    n = len(vals)
    s = sorted(vals)
    mean = sum(s) / max(1, n)
    var = sum((x - mean) ** 2 for x in s) / max(1, n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    se = std / math.sqrt(n) if n > 0 else 0.0
    tc = t_crit_95(n)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    q1 = s[max(0, n // 4 - (1 if n % 4 == 0 else 0))]
    q3 = s[min(n - 1, (3 * n) // 4)]
    return {
        "n": n,
        "mean": round(mean, 3),
        "std": round(std, 3),
        "t_ci95": [round(mean - tc * se, 3), round(mean + tc * se, 3)],
        "median": round(med, 3),
        "iqr": [round(q1, 3), round(q3, 3)],
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "per_seed": [round(x, 3) for x in vals],
    }


def load_protocol():
    return json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))


def get_rule_subspaces(cache, rule_id, base_seed):
    if rule_id not in cache:
        cache[rule_id] = make_random_subspaces(d_in=48, device="cpu", seed=base_seed + 1000 * (rule_id + 1))
    return cache[rule_id]


@torch.no_grad()
def hard_reset_dendritic_episode_state(model):
    """External episode-boundary reset (used strictly for the no_sahp + external_reset diagnostic)."""
    model.m1.zero_()
    model.a_wta.fill_(0.02)
    model.c_sahp.zero_()
    model.P_W1.zero_()
    model.E_hebb_W1.zero_()
    model.E_hab_W1.zero_()


@torch.no_grad()
def apply_shrink_and_perturb(net, shrink_lambda=0.999, perturb_sigma=0.005):
    """Ash & Adams (2020) whole-network Shrink & Perturb across all recurrent and readout weights."""
    for _, p in net.named_parameters():
        if p.ndim >= 2:
            fan_in = p.shape[1]
            noise = torch.randn_like(p) * (perturb_sigma / math.sqrt(max(1, fan_in)))
            p.mul_(shrink_lambda).add_(noise)
        else:
            p.mul_(shrink_lambda)


def summarize_single_lifetime(name, seed, logs, elapsed_s):
    n = len(logs)
    q = max(1, n // 4)
    first_q = logs[:q]
    last_q = logs[-q:]
    novel_q1 = [x for x in first_q if not x["is_revisit"]]
    novel_q4 = [x for x in last_q if not x["is_revisit"]]
    revisits = [x for x in logs if x["is_revisit"]]
    novels_after = [x for x in logs if (not x["is_revisit"]) and x["shift"] >= 25]

    def avg(xs, k):
        return round(sum(x[k] for x in xs) / max(1, len(xs)), 3)

    rev_auc = avg(revisits, "shift_auc")
    nov_auc = avg(novels_after, "shift_auc")
    rev_ep75 = avg(revisits, "ep_to_75")
    nov_ep75 = avg(novels_after, "ep_to_75")
    rev_g50 = avg(revisits, "greedy_ep50")
    nov_g50 = avg(novels_after, "greedy_ep50")
    savings_ep75_pct = round(100.0 * (nov_ep75 - rev_ep75) / max(1e-6, nov_ep75), 2)

    return {
        "model": name,
        "seed": seed,
        "n_shifts": n,
        "elapsed_s": round(elapsed_s, 1),
        "shift0_acc": logs[0]["end_greedy_acc"],
        "q1_end_acc": avg(first_q, "end_greedy_acc"),
        "q4_end_acc": avg(last_q, "end_greedy_acc"),
        "novel_q1_end_acc": avg(novel_q1, "end_greedy_acc"),
        "novel_q4_end_acc": avg(novel_q4, "end_greedy_acc"),
        "q1_auc": avg(first_q, "shift_auc"),
        "q4_auc": avg(last_q, "shift_auc"),
        "q1_ep_to_75": avg(first_q, "ep_to_75"),
        "q4_ep_to_75": avg(last_q, "ep_to_75"),
        "reach_75_pct": round(100.0 * sum(1 for x in logs if x["reached_75"]) / n, 1),
        "revisit_auc": rev_auc,
        "age_matched_novel_auc": nov_auc,
        "revisit_minus_novel_auc": round(rev_auc - nov_auc, 3),
        "revisit_ep_to_75": rev_ep75,
        "age_matched_novel_ep_to_75": nov_ep75,
        "savings_ep75_pct": savings_ep75_pct,
        "revisit_greedy_ep50": rev_g50,
        "age_matched_novel_greedy_ep50": nov_g50,
        "shifts": logs,
    }


def aggregate_multiseed_lifetimes(name, runs):
    keys = [
        "shift0_acc", "q1_end_acc", "q4_end_acc", "novel_q1_end_acc", "novel_q4_end_acc",
        "q1_auc", "q4_auc", "q1_ep_to_75", "q4_ep_to_75", "reach_75_pct",
        "revisit_auc", "age_matched_novel_auc", "revisit_minus_novel_auc",
        "revisit_ep_to_75", "age_matched_novel_ep_to_75", "savings_ep75_pct",
        "revisit_greedy_ep50", "age_matched_novel_greedy_ep50",
    ]
    agg = {"model": name, "n_seeds": len(runs), "metrics": {}}
    for k in keys:
        agg["metrics"][k] = summarize_dist([r[k] for r in runs])
    n_shifts = runs[0]["n_shifts"]
    bins = []
    for b0 in range(0, n_shifts, 20):
        b1 = min(n_shifts, b0 + 20)
        seed_bin_accs = [
            sum(s["end_greedy_acc"] for s in r["shifts"][b0:b1]) / (b1 - b0)
            for r in runs
        ]
        seed_bin_aucs = [
            sum(s["shift_auc"] for s in r["shifts"][b0:b1]) / (b1 - b0)
            for r in runs
        ]
        bins.append({
            "bin": f"{b0+1}..{b1}",
            "end_acc": summarize_dist(seed_bin_accs),
            "shift_auc": summarize_dist(seed_bin_aucs),
        })
    agg["bins_20"] = bins
    agg["raw_runs"] = [{k: v for k, v in r.items() if k != "shifts"} for r in runs]
    return agg


def eval_v21_greedy(model, subs, item, M, n_eval=15, ext_reset=False):
    ev = []
    for _ in range(n_eval):
        if ext_reset:
            hard_reset_dendritic_episode_state(model)
        seq, target, t_dec, _, _, _, _ = generate_shift_episode(
            M, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
        )
        ev.append(run_episode_cpp(model, seq, target, t_dec, train=False, n_threads=8))
    return 100.0 * sum(ev) / len(ev)


def run_v21_lifetime(
    n_shifts=100,
    max_eps_per_shift=450,
    M=8,
    n_graded=2,
    mode="full",
    ext_reset=False,
    seed=4001,
    label_override=None,
):
    torch.manual_seed(seed)
    schedule = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    model = HierarchicalDendriticCircuit(
        M=M, d_in=48, n_graded=n_graded, active_event_hab=True, mode=mode, device="cpu"
    )

    shift_logs = []
    t_start = time.time()
    for item in schedule:
        subs = get_rule_subspaces(sub_cache, item["rule_id"], seed)
        hist = []
        ep_to_75 = max_eps_per_shift
        hit75 = False
        g50 = 50.0
        g150 = 50.0
        for ep in range(1, max_eps_per_shift + 1):
            if ext_reset:
                hard_reset_dendritic_episode_state(model)
            seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                M, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
            )
            ep_acc = run_episode_cpp(model, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            hist.append(ep_acc)
            if not hit75 and ep >= 20 and (sum(hist[-20:]) / 20.0) >= 0.75:
                ep_to_75 = ep
                hit75 = True
            if ep == 50:
                g50 = eval_v21_greedy(model, subs, item, M, n_eval=10, ext_reset=ext_reset)
            elif ep == 150:
                g150 = eval_v21_greedy(model, subs, item, M, n_eval=10, ext_reset=ext_reset)

        end_acc = eval_v21_greedy(model, subs, item, M, n_eval=20, ext_reset=ext_reset)
        shift_logs.append({
            "shift": item["shift_idx"],
            "rule_id": item["rule_id"],
            "kind": item["shift_kind"],
            "is_revisit": item["is_revisit"],
            "shift_auc": round(100.0 * sum(hist) / len(hist), 2),
            "ep_to_75": ep_to_75,
            "reached_75": hit75,
            "greedy_ep50": round(g50, 2),
            "greedy_ep150": round(g150, 2),
            "end_greedy_acc": round(end_acc, 2),
        })
    name = label_override or f"v2.1_dendritic_{8-n_graded}+{n_graded}_{mode}"
    return summarize_single_lifetime(name, seed, shift_logs, time.time() - t_start)


def eval_gru_greedy(net, subs, item, n_eval=15):
    net.eval()
    ev = []
    with torch.no_grad():
        for _ in range(n_eval):
            seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
            )
            lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
            ev.append((lg.argmax(-1) == target).float().mean().item())
    net.train()
    return 100.0 * sum(ev) / len(ev)


def run_gru_lifetime(
    name,
    mode="plain",
    n_shifts=100,
    max_updates_per_shift=450,
    batch_size=48,
    lr=5e-3,
    sp_lambda=0.999,
    sp_sigma=0.005,
    sp_every=10,
    seed=4001,
):
    """
    Note on episode accounting:
      - batch_size=48, max_updates_per_shift=450 => 450 gradient updates = 21,600 episodes/shift (48x more episodes than v2.1).
      - batch_size=1, max_updates_per_shift=450  => 450 single-agent episodes/shift (exact episode match to v2.1).
    """
    torch.manual_seed(seed)
    schedule = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    net = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=1.0, use_cbp=(mode == "cbp"))
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    shift_logs = []
    t_start = time.time()
    step_count = 0
    for item in schedule:
        subs = get_rule_subspaces(sub_cache, item["rule_id"], seed)
        hist = []
        ep_to_75 = max_updates_per_shift
        hit75 = False
        g50 = 50.0
        g150 = 50.0
        with torch.enable_grad():
            net.train()
            for ep in range(1, max_updates_per_shift + 1):
                seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                    batch_size, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
                )
                opt.zero_grad(set_to_none=True)
                lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                F.cross_entropy(lg, target).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                step_count += 1
                if mode == "cbp":
                    net.apply_cbp_step(opt)
                elif mode == "sp" and (step_count % sp_every == 0):
                    apply_shrink_and_perturb(net, shrink_lambda=sp_lambda, perturb_sigma=sp_sigma)
                hist.append((lg.argmax(-1) == target).float().mean().item())
                if not hit75 and ep >= 20 and (sum(hist[-20:]) / 20.0) >= 0.75:
                    ep_to_75 = ep
                    hit75 = True
                if ep == 50:
                    g50 = eval_gru_greedy(net, subs, item, n_eval=10)
                elif ep == 150:
                    g150 = eval_gru_greedy(net, subs, item, n_eval=10)
        end_acc = eval_gru_greedy(net, subs, item, n_eval=20)
        shift_logs.append({
            "shift": item["shift_idx"],
            "rule_id": item["rule_id"],
            "kind": item["shift_kind"],
            "is_revisit": item["is_revisit"],
            "shift_auc": round(100.0 * sum(hist) / len(hist), 2),
            "ep_to_75": ep_to_75,
            "reached_75": hit75,
            "greedy_ep50": round(g50, 2),
            "greedy_ep150": round(g150, 2),
            "end_greedy_acc": round(end_acc, 2),
        })
    return summarize_single_lifetime(name, seed, shift_logs, time.time() - t_start)


def run_ppo_gru_lifetime(n_shifts=100, max_rollout_steps_per_shift=450, lr=1e-2, seed=4001):
    """450 batched episodes at B=48 (=21,600 episodes/shift, 113 PPO updates/shift) with continuous Adam."""
    torch.manual_seed(seed)
    schedule = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    net = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=1.0)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    shift_logs = []
    t_start = time.time()
    for item in schedule:
        subs = get_rule_subspaces(sub_cache, item["rule_id"], seed)
        hist = []
        ep_to_75 = max_rollout_steps_per_shift
        hit75 = False
        g50 = 50.0
        g150 = 50.0
        ep = 0
        with torch.enable_grad():
            net.train()
            while ep < max_rollout_steps_per_shift:
                b_seqs, b_tdecs, b_acts, b_lps, b_rews, b_vals = [], [], [], [], [], []
                n_roll = min(4, max_rollout_steps_per_shift - ep)
                for _ in range(n_roll):
                    seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                        48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
                    )
                    with torch.no_grad():
                        lg, val, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                        dist = torch.distributions.Categorical(logits=lg)
                        act = dist.sample()
                        lp = dist.log_prob(act)
                        corr = (act == target).float()
                        rew = corr * 2.0 - 1.0
                        hist.append(corr.mean().item())
                    b_seqs.append(seq); b_tdecs.append(t_dec); b_acts.append(act)
                    b_lps.append(lp); b_rews.append(rew); b_vals.append(val)
                    ep += 1
                    if not hit75 and ep >= 20 and (sum(hist[-20:]) / 20.0) >= 0.75:
                        ep_to_75 = ep
                        hit75 = True
                    if ep == 50:
                        g50 = eval_gru_greedy(net, subs, item, n_eval=10)
                    elif ep == 150:
                        g150 = eval_gru_greedy(net, subs, item, n_eval=10)
                adv_all = torch.cat(b_rews) - torch.cat(b_vals)
                adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-6)
                adv_chunks = adv_all.split(48)
                for _ in range(4):
                    opt.zero_grad(set_to_none=True)
                    tot = 0.0
                    for k in range(n_roll):
                        lg, val, _ = net.forward_episode(b_seqs[k], b_tdecs[k], reset_episode=True)
                        dist = torch.distributions.Categorical(logits=lg)
                        ratio = torch.exp(dist.log_prob(b_acts[k]) - b_lps[k])
                        s1 = ratio * adv_chunks[k]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_chunks[k]
                        tot = tot + (-torch.minimum(s1, s2).mean() + 0.5 * F.mse_loss(val, b_rews[k]) - 0.02 * dist.entropy().mean()) / n_roll
                    tot.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
        end_acc = eval_gru_greedy(net, subs, item, n_eval=20)
        shift_logs.append({
            "shift": item["shift_idx"],
            "rule_id": item["rule_id"],
            "kind": item["shift_kind"],
            "is_revisit": item["is_revisit"],
            "shift_auc": round(100.0 * sum(hist) / len(hist), 2),
            "ep_to_75": ep_to_75,
            "reached_75": hit75,
            "greedy_ep50": round(g50, 2),
            "greedy_ep150": round(g150, 2),
            "end_greedy_acc": round(end_acc, 2),
        })
    return summarize_single_lifetime("ppo_gru_26k_continuous", seed, shift_logs, time.time() - t_start)


def tune_p2_baselines_on_tuning_seeds(tuning_seeds):
    """Tune all P2 baselines (GRU, CBP, Shrink & Perturb, PPO-GRU) on 10 sequential shifts across tuning seeds 2026..2030."""
    print("=" * 116, flush=True)
    print(f"STAGE A: P2 BASELINE TUNING ON 5 DISJOINT TUNING SEEDS ({tuning_seeds[0]}..{tuning_seeds[-1]}, 10 SHIFTS)", flush=True)
    print("=" * 116, flush=True)
    tuning_log = {
        "plain_gru_b48_450upd": {},
        "gru_cbp_b48_450upd": {},
        "gru_sp_b48_450upd": {},
        "ppo_gru_b48_450upd": {},
        "plain_gru_b1_450eps": {},
    }

    best_plain_lr = 5e-3
    best_plain_score = -1.0
    for lr in [3e-3, 5e-3, 8e-3, 1e-2]:
        s0s, all_accs = [], []
        for s in tuning_seeds:
            r = run_gru_lifetime("tune_plain", mode="plain", n_shifts=10, max_updates_per_shift=450, batch_size=48, lr=lr, seed=s)
            s0s.append(r["shift0_acc"])
            all_accs.append(sum(x["end_greedy_acc"] for x in r["shifts"]) / 10.0)
        avg_s0 = sum(s0s) / len(s0s)
        avg_10 = sum(all_accs) / len(all_accs)
        tuning_log["plain_gru_b48_450upd"][str(lr)] = {
            "shift0_mean": round(avg_s0, 2), "mean_10shifts": round(avg_10, 2), "shift0_per_seed": s0s
        }
        print(f"  [Tune GRU Plain B=48 (21.6k eps/shift)] lr={lr:6.4f} | shift0={avg_s0:5.1f}% | 10-shift={avg_10:5.1f}%", flush=True)
        if avg_10 > best_plain_score:
            best_plain_score = avg_10
            best_plain_lr = lr

    # Tune GRU+CBP independently on 10 shifts across 2026..2030
    best_cbp_lr = best_plain_lr
    best_cbp_score = -1.0
    for lr in [3e-3, 5e-3, 1e-2]:
        s0s, all_accs = [], []
        for s in tuning_seeds:
            r = run_gru_lifetime("tune_cbp", mode="cbp", n_shifts=10, max_updates_per_shift=450, batch_size=48, lr=lr, seed=s)
            s0s.append(r["shift0_acc"])
            all_accs.append(sum(x["end_greedy_acc"] for x in r["shifts"]) / 10.0)
        avg_s0 = sum(s0s) / len(s0s)
        avg_10 = sum(all_accs) / len(all_accs)
        tuning_log["gru_cbp_b48_450upd"][str(lr)] = {"shift0_mean": round(avg_s0, 2), "mean_10shifts": round(avg_10, 2)}
        print(f"  [Tune GRU+CBP   B=48 (21.6k eps/shift)] lr={lr:6.4f} | shift0={avg_s0:5.1f}% | 10-shift={avg_10:5.1f}%", flush=True)
        if avg_10 > best_cbp_score:
            best_cbp_score = avg_10
            best_cbp_lr = lr

    # Also verify exact-episode-matched B=1 (450 eps/shift) GRU on tuning seeds for transparent accounting
    for lr in [1e-3, 3e-3]:
        s0s, all_accs = [], []
        for s in tuning_seeds[:3]:
            r = run_gru_lifetime("tune_plain_b1", mode="plain", n_shifts=5, max_updates_per_shift=450, batch_size=1, lr=lr, seed=s)
            s0s.append(r["shift0_acc"])
            all_accs.append(sum(x["end_greedy_acc"] for x in r["shifts"]) / 5.0)
        tuning_log["plain_gru_b1_450eps"][str(lr)] = {
            "shift0_mean": round(sum(s0s) / len(s0s), 2), "mean_5shifts": round(sum(all_accs) / len(all_accs), 2)
        }
        print(f"  [Check GRU Plain B=1 (450 eps/shift)  ] lr={lr:6.4f} | shift0={sum(s0s)/len(s0s):5.1f}% | 5-shift={sum(all_accs)/len(all_accs):5.1f}%", flush=True)

    best_sp_cfg = (best_plain_lr, 0.999, 0.005)
    best_sp_score = -1.0
    for lam, sig in [(0.999, 0.005), (0.998, 0.01), (0.995, 0.02)]:
        s0s, all_accs = [], []
        for s in tuning_seeds:
            r = run_gru_lifetime(
                "tune_sp", mode="sp", n_shifts=10, max_updates_per_shift=450, batch_size=48,
                lr=best_plain_lr, sp_lambda=lam, sp_sigma=sig, sp_every=10, seed=s
            )
            s0s.append(r["shift0_acc"])
            all_accs.append(sum(x["end_greedy_acc"] for x in r["shifts"]) / 10.0)
        avg_s0 = sum(s0s) / len(s0s)
        avg_10 = sum(all_accs) / len(all_accs)
        key = f"lam={lam}_sig={sig}"
        tuning_log["gru_sp_b48_450upd"][key] = {"shift0_mean": round(avg_s0, 2), "mean_10shifts": round(avg_10, 2)}
        print(f"  [Tune GRU S&P   B=48 (21.6k eps/shift)] {key:18s} | shift0={avg_s0:5.1f}% | 10-shift={avg_10:5.1f}%", flush=True)
        if avg_10 > best_sp_score:
            best_sp_score = avg_10
            best_sp_cfg = (best_plain_lr, lam, sig)

    # Tune PPO-GRU independently on 10 shifts across 2026..2030
    best_ppo_lr = 1e-2
    best_ppo_score = -1.0
    for lr in [3e-3, 1e-2]:
        s0s, all_accs = [], []
        for s in tuning_seeds:
            r = run_ppo_gru_lifetime(n_shifts=10, max_rollout_steps_per_shift=450, lr=lr, seed=s)
            s0s.append(r["shift0_acc"])
            all_accs.append(sum(x["end_greedy_acc"] for x in r["shifts"]) / 10.0)
        avg_s0 = sum(s0s) / len(s0s)
        avg_10 = sum(all_accs) / len(all_accs)
        tuning_log["ppo_gru_b48_450upd"][str(lr)] = {"shift0_mean": round(avg_s0, 2), "mean_10shifts": round(avg_10, 2)}
        print(f"  [Tune PPO-GRU   B=48 (21.6k eps/shift)] lr={lr:6.4f} | shift0={avg_s0:5.1f}% | 10-shift={avg_10:5.1f}%", flush=True)
        if avg_10 > best_ppo_score:
            best_ppo_score = avg_10
            best_ppo_lr = lr

    return best_plain_lr, best_cbp_lr, best_sp_cfg, best_ppo_lr, tuning_log


def run_mechanistic_checks(blind_seeds, n_graded):
    """
    1. Causal sAHP check: no_sahp WITH external episode resets vs no_sahp WITHOUT resets vs full (10 blind seeds).
    2. Causal W1 reservoir check: frozen_W1_total (zero W1 updates) and frozen_W1_hab_only (Hab-LTD only)
       on both 4.5x and 1.0x distractors (10 blind seeds) to test the no_traces explanation directly.
    3. Budget-ceiling check: v2.1 on 5 sequential shifts with 1,500 eps/shift (logging ep=450 vs ep=1500 greedy acc).
    """
    print("\n" + "=" * 116, flush=True)
    print("STAGE B: MECHANISTIC CHECKS (NO_SAHP + RESET, FROZEN_W1 RESERVOIR TEST, & 1,500-EP SHIFT BUDGET)", flush=True)
    print("=" * 116, flush=True)
    out = {
        "no_sahp_causal_reset_10seeds": {},
        "frozen_w1_reservoir_test_10seeds": {},
        "shift_budget_ceiling_5shifts": {},
    }

    # 1. no_sahp with external hard resets vs without resets on 10 blind seeds (4001..4010)
    for label, mode, ext_rst in [
        ("full_endogenous_sahp", "full", False),
        ("no_sahp_no_reset", "no_sahp", False),
        ("no_sahp_with_external_reset", "no_sahp", True),
    ]:
        a1s, a16s = [], []
        for s in blind_seeds[:10]:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = HierarchicalDendriticCircuit(M=16, d_in=48, mode=mode, n_graded=n_graded, active_event_hab=True)
            for _ in range(1500):
                if ext_rst:
                    hard_reset_dendritic_episode_state(m)
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, distractor_amp=2.65)
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            e1, e16 = [], []
            for _ in range(40):
                if ext_rst:
                    hard_reset_dendritic_episode_state(m)
                e1.append(run_episode_cpp(m, *generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=8))
                if ext_rst:
                    hard_reset_dendritic_episode_state(m)
                e16.append(run_episode_cpp(m, *generate_streaming_episode(16, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False, n_threads=8))
            a1s.append(100.0 * sum(e1) / len(e1))
            a16s.append(100.0 * sum(e16) / len(e16))
        out["no_sahp_causal_reset_10seeds"][label] = {"1x": summarize_dist(a1s), "16x": summarize_dist(a16s)}
        print(
            f"  [sAHP Causal Check] {label:28s} | 1x: mean={out['no_sahp_causal_reset_10seeds'][label]['1x']['mean']:5.1f}% "
            f"(med {out['no_sahp_causal_reset_10seeds'][label]['1x']['median']:5.1f}%) | "
            f"16x: mean={out['no_sahp_causal_reset_10seeds'][label]['16x']['mean']:5.1f}%",
            flush=True,
        )

    # 2. Direct test of no_traces explanation: freeze W1 (total vs Hab-LTD only) on 4.5x and 1.0x (10 blind seeds)
    for reg_name, d_amp in [("dist_4.5x", 2.65), ("dist_1.0x", 1.25)]:
        out["frozen_w1_reservoir_test_10seeds"][reg_name] = {}
        for label, hp_ov in [
            ("frozen_w1_total", {"apical_lr": 0.0, "hebb_lr": 0.0, "hab_ltd_lr": 0.0}),
            ("frozen_w1_hab_only", {"apical_lr": 0.0, "hebb_lr": 0.0}),
        ]:
            a1s, a16s = [], []
            for s in blind_seeds[:10]:
                torch.manual_seed(s)
                subs = make_random_subspaces(48, seed=s)
                m = HierarchicalDendriticCircuit(
                    M=16, d_in=48, mode="full", hp_overrides=hp_ov, n_graded=n_graded, active_event_hab=True
                )
                w1_init = m.W1.clone()
                for _ in range(1500):
                    seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, distractor_amp=d_amp)
                    run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                    if label == "frozen_w1_total":
                        # Ensure norm stabilization does not drift W1 at all
                        m.W1.copy_(w1_init)
                e1 = [
                    run_episode_cpp(m, *generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=d_amp)[:3], train=False, n_threads=8)
                    for _ in range(40)
                ]
                e16 = [
                    run_episode_cpp(m, *generate_streaming_episode(16, subs, min_gap=48, max_gap=96, distractor_amp=d_amp)[:3], train=False, n_threads=8)
                    for _ in range(40)
                ]
                a1s.append(100.0 * sum(e1) / len(e1))
                a16s.append(100.0 * sum(e16) / len(e16))
            out["frozen_w1_reservoir_test_10seeds"][reg_name][label] = {
                "1x": summarize_dist(a1s), "16x": summarize_dist(a16s)
            }
            r1 = out["frozen_w1_reservoir_test_10seeds"][reg_name][label]["1x"]
            r16 = out["frozen_w1_reservoir_test_10seeds"][reg_name][label]["16x"]
            print(
                f"  [W1 Reservoir Test | {reg_name}] {label:20s} | 1x: mean={r1['mean']:5.1f}% (med {r1['median']:5.1f}%) | "
                f"16x: mean={r16['mean']:5.1f}% (med {r16['median']:5.1f}%)",
                flush=True,
            )

    # 3. Shift budget ceiling check (5 consecutive shifts with 1,500 eps/shift across 3 blind seeds)
    ep450_vals, ep1500_vals = [], []
    per_seed_detail = []
    for s in blind_seeds[:3]:
        torch.manual_seed(s)
        schedule = build_lifetime_shift_schedule(n_shifts=5, n_revisit_rules=4, revisit_period=25, seed=s)
        sub_cache = {}
        m = HierarchicalDendriticCircuit(M=8, d_in=48, mode="full", n_graded=n_graded, active_event_hab=True)
        s_450, s_1500 = [], []
        for item in schedule:
            subs = get_rule_subspaces(sub_cache, item["rule_id"], s)
            for ep in range(1, 1501):
                seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                    8, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
                )
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                if ep == 450:
                    s_450.append(eval_v21_greedy(m, subs, item, 8, n_eval=20))
                elif ep == 1500:
                    s_1500.append(eval_v21_greedy(m, subs, item, 8, n_eval=20))
        ep450_vals.extend(s_450)
        ep1500_vals.extend(s_1500)
        per_seed_detail.append({"seed": s, "ep450": [round(x, 2) for x in s_450], "ep1500": [round(x, 2) for x in s_1500]})
    out["shift_budget_ceiling_5shifts"] = {
        "ep450_mean": round(sum(ep450_vals) / len(ep450_vals), 2),
        "ep1500_mean": round(sum(ep1500_vals) / len(ep1500_vals), 2),
        "per_seed": per_seed_detail,
    }
    print(
        f"  [Budget Ceiling Check | 3 seeds x 5 shifts] @ep450: {out['shift_budget_ceiling_5shifts']['ep450_mean']:5.1f}% -> "
        f"@ep1500: {out['shift_budget_ceiling_5shifts']['ep1500_mean']:5.1f}%",
        flush=True,
    )
    return out


def run_bonus_diagnostics(blind_seeds):
    print("\n" + "=" * 116, flush=True)
    print("STAGE F: BONUS DIAGNOSTICS (TBPTT K=8 ON 20 BLIND SEEDS + 10-SEED E-PROP RUNG 3 VS RUNG 4)", flush=True)
    print("=" * 116, flush=True)
    out = {}

    t0 = time.time()
    raw_k8 = [run_rnn_seed(s, "gru", 64, 1.0, 1e-2, 8, False) for s in blind_seeds]
    out["gru_26k_tbptt_k8_ce_20seeds"] = {
        "1x": summarize_dist([r["1x"] for r in raw_k8]),
        "16x": summarize_dist([r["16x"] for r in raw_k8]),
        "perm": summarize_dist([r["perm"] for r in raw_k8]),
        "swap": summarize_dist([r["swap"] for r in raw_k8]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  TBPTT K=8 (20 blind) | 1x: med={out['gru_26k_tbptt_k8_ce_20seeds']['1x']['median']:5.1f}% "
        f"(mean={out['gru_26k_tbptt_k8_ce_20seeds']['1x']['mean']:5.1f}%) | "
        f"16x: {out['gru_26k_tbptt_k8_ce_20seeds']['16x']['median']:5.1f}% | "
        f"Swap: {out['gru_26k_tbptt_k8_ce_20seeds']['swap']['median']:5.1f}% ({time.time()-t0:.0f}s)",
        flush=True,
    )

    out["eprop_ce_rung3_vs_rung4_10seeds"] = {}
    for label in ["3_xor3_0x", "4_xor3_4.5x"]:
        accs = [run_online("eprop", label, s, "supervised", "B48", lr=3e-3)[0] for s in blind_seeds[:10]]
        out["eprop_ce_rung3_vs_rung4_10seeds"][label] = summarize_dist(accs)
        r = out["eprop_ce_rung3_vs_rung4_10seeds"][label]
        print(
            f"  e-prop B=48 CE {label:12s} (10 blind) | mean={r['mean']:5.1f}% +/- {r['std']:4.1f}% | "
            f"med={r['median']:5.1f}% | seeds={r['per_seed']}",
            flush=True,
        )
    return out


def main():
    proto = load_protocol()
    n_graded = int(proto.get("locked_v21_n_graded", 2))
    tuning_seeds = proto["seed_partition"]["tuning_seeds"]  # 2026..2030
    blind_seeds = proto["seed_partition"]["final_blind_eval_seeds"]  # 4001..4020
    out_path = ROOT / "results" / "s1_p2_multiseed_blind4000.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "n_graded": n_graded,
        "episode_budget_note": (
            "v2.1 sees 450 single-agent episodes/shift (450 updates at B=1 per independent agent). "
            "GRU/CBP/S&P/PPO baselines run 450 batched steps at B=48 (=21,600 episodes/shift, 48x more episodes per shift). "
            "Matched B=1 (450 episodes/shift) GRU is also checked in Stage A."
        ),
        "tuning_seeds": tuning_seeds,
        "blind_seeds_100shifts_v21": blind_seeds[:10],
        "blind_seeds_100shifts_baselines": blind_seeds[:5],
        "blind_seeds_100shifts_ablations": blind_seeds[:3],
        "blind_seeds_300shifts_v21": blind_seeds[:5],
        "tuning": {},
        "mechanistic_checks": {},
        "continual_100shifts": {},
        "continual_100shifts_ablations": {},
        "continual_300shifts": {},
        "bonus_diagnostics": {},
    }

    # STAGE A: Tuning on all 5 disjoint tuning seeds (2026..2030) x 10 shifts
    best_plain_lr, best_cbp_lr, best_sp_cfg, best_ppo_lr, tuning_log = tune_p2_baselines_on_tuning_seeds(tuning_seeds)
    results["tuning"] = {
        "best_plain_lr": best_plain_lr,
        "best_cbp_lr": best_cbp_lr,
        "best_sp_cfg": {"lr": best_sp_cfg[0], "shrink_lambda": best_sp_cfg[1], "perturb_sigma": best_sp_cfg[2]},
        "best_ppo_lr": best_ppo_lr,
        "grid": tuning_log,
    }
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # STAGE B: Mechanistic Checks (no_sahp + external hard reset; 1,500-ep shift budget ceiling)
    results["mechanistic_checks"] = run_mechanistic_checks(blind_seeds, n_graded)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # STAGE C: Multi-Seed 100-Shift Continual Plasticity (Fresh Blind Seeds)
    print("\n" + "=" * 116, flush=True)
    print("STAGE C: MULTI-SEED 100-SHIFT CONTINUAL PLASTICITY (FRESH BLIND SEEDS 4001..4010)", flush=True)
    print("=" * 116, flush=True)

    # 1. v2.1 (6+2, 1-bit RL, 10 blind seeds 4001..4010, M=8)
    v21_runs = []
    for s in blind_seeds[:10]:
        r = run_v21_lifetime(n_shifts=100, max_eps_per_shift=450, M=8, n_graded=n_graded, mode="full", seed=s)
        v21_runs.append(r)
        print(
            f"  [v2.1 seed {s}] Shift0={r['shift0_acc']:5.1f}% | Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% "
            f"(Novel {r['novel_q1_end_acc']:5.1f}%->{r['novel_q4_end_acc']:5.1f}%) | "
            f"AUC={r['q1_auc']:5.1f}%->{r['q4_auc']:5.1f}% | Rev-Nov AUC={r['revisit_minus_novel_auc']:+4.2f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
    results["continual_100shifts"]["v21_dendritic_6+2_10seeds"] = aggregate_multiseed_lifetimes("v2.1_dendritic_6+2", v21_runs)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2. Tuned Plain GRU-26K Full-BPTT (CE, 5 blind seeds 4001..4005)
    plain_runs = []
    for s in blind_seeds[:5]:
        r = run_gru_lifetime("gru_26k_bptt_ce_tuned", mode="plain", n_shifts=100, max_updates_per_shift=450, batch_size=48, lr=best_plain_lr, seed=s)
        plain_runs.append(r)
        print(
            f"  [GRU Plain seed {s}] Shift0={r['shift0_acc']:5.1f}% | Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% | "
            f"AUC={r['q1_auc']:5.1f}%->{r['q4_auc']:5.1f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
    results["continual_100shifts"]["gru_26k_bptt_ce_5seeds"] = aggregate_multiseed_lifetimes("gru_26k_bptt_ce_tuned", plain_runs)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3. GRU-26K + Continual Backprop (CE, 5 blind seeds 4001..4005)
    cbp_runs = []
    for s in blind_seeds[:5]:
        r = run_gru_lifetime("gru_26k_cbp_ce", mode="cbp", n_shifts=100, max_updates_per_shift=450, batch_size=48, lr=best_cbp_lr, seed=s)
        cbp_runs.append(r)
        print(
            f"  [GRU+CBP  seed {s}] Shift0={r['shift0_acc']:5.1f}% | Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% | "
            f"AUC={r['q1_auc']:5.1f}%->{r['q4_auc']:5.1f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
    results["continual_100shifts"]["gru_26k_cbp_ce_5seeds"] = aggregate_multiseed_lifetimes("gru_26k_cbp_ce", cbp_runs)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 4. GRU-26K + Whole-Network Shrink & Perturb (CE, 5 blind seeds 4001..4005)
    sp_runs = []
    for s in blind_seeds[:5]:
        r = run_gru_lifetime(
            "gru_26k_shrink_perturb_ce", mode="sp", n_shifts=100, max_updates_per_shift=450, batch_size=48,
            lr=best_sp_cfg[0], sp_lambda=best_sp_cfg[1], sp_sigma=best_sp_cfg[2], sp_every=10, seed=s
        )
        sp_runs.append(r)
        print(
            f"  [GRU+S&P  seed {s}] Shift0={r['shift0_acc']:5.1f}% | Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% | "
            f"AUC={r['q1_auc']:5.1f}%->{r['q4_auc']:5.1f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
    results["continual_100shifts"]["gru_26k_shrink_perturb_ce_5seeds"] = aggregate_multiseed_lifetimes("gru_26k_shrink_perturb_ce", sp_runs)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 5. PPO-GRU-26K Continuous Adam (1-bit RL, 5 blind seeds 4001..4005)
    ppo_runs = []
    for s in blind_seeds[:5]:
        r = run_ppo_gru_lifetime(n_shifts=100, max_rollout_steps_per_shift=450, lr=best_ppo_lr, seed=s)
        ppo_runs.append(r)
        print(
            f"  [PPO-GRU  seed {s}] Shift0={r['shift0_acc']:5.1f}% | Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% | "
            f"AUC={r['q1_auc']:5.1f}%->{r['q4_auc']:5.1f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
    results["continual_100shifts"]["ppo_gru_26k_cont_rl_5seeds"] = aggregate_multiseed_lifetimes("ppo_gru_26k_continuous", ppo_runs)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # STAGE D: P2 Continual-Plasticity Ablations (100 Shifts, 3 Blind Seeds 4001..4003)
    print("\n" + "=" * 116, flush=True)
    print("STAGE D: P2 100-SHIFT CONTINUAL-PLASTICITY ABLATIONS (3 FRESH BLIND SEEDS 4001..4003)", flush=True)
    print("=" * 116, flush=True)
    ablation_specs = [
        ("no_theta_homeo", "no_theta_homeo", False),
        ("no_sleep", "no_sleep", False),
        ("no_hab_ltd", "no_hab_ltd", False),
        ("no_sst", "no_sst", False),
        ("no_self_shunt", "no_self_shunt", False),
        ("no_pv_norm", "no_pv_norm", False),
        ("no_trunk", "no_trunk", False),
        ("no_lat_comp", "no_lat_comp", False),
        ("no_sahp_ext_reset", "no_sahp", True),
    ]
    # Also store matched 3-seed full slice for direct paired comparison
    results["continual_100shifts_ablations"]["full_matched_3seeds"] = aggregate_multiseed_lifetimes("v2.1_full_3seeds", v21_runs[:3])
    for abl_name, mode_name, ext_rst in ablation_specs:
        abl_runs = []
        for s in blind_seeds[:3]:
            r = run_v21_lifetime(
                n_shifts=100, max_eps_per_shift=450, M=8, n_graded=n_graded,
                mode=mode_name, ext_reset=ext_rst, seed=s, label_override=abl_name,
            )
            abl_runs.append(r)
        agg = aggregate_multiseed_lifetimes(abl_name, abl_runs)
        results["continual_100shifts_ablations"][abl_name] = agg
        m = agg["metrics"]
        print(
            f"  [P2 Ablation {abl_name:18s}] Shift0={m['shift0_acc']['mean']:5.1f}% | "
            f"Q1->Q4={m['q1_end_acc']['mean']:5.1f}%->{m['q4_end_acc']['mean']:5.1f}% (+/-{m['q4_end_acc']['std']:4.1f}%) | "
            f"Novel Q4={m['novel_q4_end_acc']['mean']:5.1f}% | AUC Q1->Q4={m['q1_auc']['mean']:5.1f}%->{m['q4_auc']['mean']:5.1f}%",
            flush=True,
        )
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # STAGE E: 5-Seed 300-Shift Endurance for v2.1 (Fresh Blind Seeds 4001..4005)
    print("\n" + "=" * 116, flush=True)
    print("STAGE E: 5-SEED 300-SHIFT ENDURANCE FOR v2.1 (6+2) ON FRESH BLIND SEEDS 4001..4005", flush=True)
    print("=" * 116, flush=True)
    end_runs = []
    for s in blind_seeds[:5]:
        r = run_v21_lifetime(n_shifts=300, max_eps_per_shift=450, M=8, n_graded=n_graded, mode="full", seed=s)
        end_runs.append(r)
        print(
            f"  [v2.1 300-Shift seed {s}] Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% "
            f"(Novel {r['novel_q1_end_acc']:5.1f}%->{r['novel_q4_end_acc']:5.1f}%) | "
            f"AUC={r['q1_auc']:5.1f}%->{r['q4_auc']:5.1f}% | Rev-Nov AUC={r['revisit_minus_novel_auc']:+4.2f}% ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
    results["continual_300shifts"]["v21_dendritic_6+2_5seeds"] = aggregate_multiseed_lifetimes("v2.1_300shifts", end_runs)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # STAGE F: Bonus Diagnostics (TBPTT K=8 + 10-seed e-prop CE Rung 3 vs Rung 4)
    results["bonus_diagnostics"] = run_bonus_diagnostics(blind_seeds)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 116, flush=True)
    print("MULTI-SEED P2 CONTINUAL PLASTICITY SUMMARY (FRESH BLIND SEEDS 4001..4010)", flush=True)
    print("-" * 116, flush=True)
    for k, r in results["continual_100shifts"].items():
        m = r["metrics"]
        print(
            f"  {k:34s} | Shift0: {m['shift0_acc']['mean']:5.1f}% | "
            f"Q1->Q4: {m['q1_end_acc']['mean']:5.1f}% -> {m['q4_end_acc']['mean']:5.1f}% (+/-{m['q4_end_acc']['std']:4.1f}%) | "
            f"Novel Q4: {m['novel_q4_end_acc']['mean']:5.1f}% | "
            f"AUC Q1->Q4: {m['q1_auc']['mean']:5.1f}%->{m['q4_auc']['mean']:5.1f}% | "
            f"Rev-Nov AUC: {m['revisit_minus_novel_auc']['mean']:+4.2f}%",
            flush=True,
        )
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
