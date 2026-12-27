import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import HierarchicalDendriticCircuit, make_random_subspaces
from dendritic_learning.benchmarks.continual_shifts import (
    build_lifetime_shift_schedule,
    generate_shift_episode,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline

torch.set_num_threads(8)


def load_protocol():
    return json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))


def get_rule_subspaces(cache, rule_id, base_seed):
    if rule_id not in cache:
        cache[rule_id] = make_random_subspaces(d_in=48, device="cpu", seed=base_seed + 1000 * (rule_id + 1))
    return cache[rule_id]


def summarize_lifetime(name, logs, elapsed_s):
    n = len(logs)
    q = max(1, n // 4)
    first_q = logs[:q]
    last_q = logs[-q:]
    revisits = [x for x in logs if x["is_revisit"]]
    novels_after = [x for x in logs if (not x["is_revisit"]) and x["shift"] >= 25]

    def avg(xs, k):
        return round(sum(x[k] for x in xs) / max(1, len(xs)), 2)

    rev_ep = avg(revisits, "ep_to_crit")
    nov_ep = avg(novels_after, "ep_to_crit")
    savings_pct = round(100.0 * (nov_ep - rev_ep) / max(1e-6, nov_ep), 2)

    return {
        "model": name,
        "n_shifts": n,
        "elapsed_s": round(elapsed_s, 1),
        "first_quarter_ep_to_crit": avg(first_q, "ep_to_crit"),
        "last_quarter_ep_to_crit": avg(last_q, "ep_to_crit"),
        "first_quarter_end_acc": avg(first_q, "end_greedy_acc"),
        "last_quarter_end_acc": avg(last_q, "end_greedy_acc"),
        "overall_reach_crit_pct": round(100.0 * sum(1 for x in logs if x["reached_crit"]) / n, 1),
        "revisit_ep_to_crit": rev_ep,
        "age_matched_novel_ep_to_crit": nov_ep,
        "replay_free_savings_pct": savings_pct,
        "shifts": logs,
    }


def run_v21_lifetime(n_shifts=100, max_eps_per_shift=450, criterion=0.85, M=16, n_graded=2, seed=4001):
    """Unbroken 100..500 shift lifetime for frozen v2.1 (ZERO resets, ZERO replay buffer, 1-bit RL)."""
    torch.manual_seed(seed)
    schedule = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    model = HierarchicalDendriticCircuit(M=M, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full", device="cpu")

    shift_logs = []
    t_start = time.time()
    for item in schedule:
        subs = get_rule_subspaces(sub_cache, item["rule_id"], seed)
        hist = []
        ep_to_crit = max_eps_per_shift
        hit = False
        for ep in range(1, max_eps_per_shift + 1):
            seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                M, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
            )
            ep_acc = run_episode_cpp(model, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            hist.append(ep_acc)
            if not hit and ep >= 20 and (sum(hist[-20:]) / 20.0) >= criterion:
                ep_to_crit = ep
                hit = True
        ev = []
        for _ in range(25):
            seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                M, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
            )
            ev.append(run_episode_cpp(model, seq, target, t_dec, train=False, n_threads=8))
        end_acc = 100.0 * sum(ev) / len(ev)

        shift_logs.append({
            "shift": item["shift_idx"],
            "rule_id": item["rule_id"],
            "kind": item["shift_kind"],
            "is_revisit": item["is_revisit"],
            "ep_to_crit": ep_to_crit,
            "reached_crit": hit,
            "end_greedy_acc": round(end_acc, 2),
        })
        if (item["shift_idx"] + 1) % 20 == 0 or (item["shift_idx"] + 1) == n_shifts:
            recent = shift_logs[-20:]
            avg_c = sum(x["ep_to_crit"] for x in recent) / len(recent)
            avg_a = sum(x["end_greedy_acc"] for x in recent) / len(recent)
            print(
                f"  [v2.1 Lifetime | Shift {item['shift_idx']+1:3d}/{n_shifts}] "
                f"last20 ep_to_85={avg_c:5.1f} | last20 end_acc={avg_a:5.1f}% ({time.time()-t_start:.0f}s)",
                flush=True,
            )
    return summarize_lifetime(f"v2.1_dendritic_{8-n_graded}+{n_graded}", shift_logs, time.time() - t_start)


def run_gru_lifetime(name, use_cbp=False, n_shifts=100, max_eps_per_shift=450, criterion=0.85, lr=1e-2, seed=4001):
    """Unbroken multi-shift lifetime for Tuned GRU-26K (Exact Labels BPTT, single continuous Adam, optional CBP)."""
    torch.manual_seed(seed)
    schedule = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    net = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=1.0, use_cbp=use_cbp)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    shift_logs = []
    t_start = time.time()
    for item in schedule:
        subs = get_rule_subspaces(sub_cache, item["rule_id"], seed)
        hist = []
        ep_to_crit = max_eps_per_shift
        hit = False
        with torch.enable_grad():
            net.train()
            for ep in range(1, max_eps_per_shift + 1):
                seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                    48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
                )
                opt.zero_grad(set_to_none=True)
                lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                F.cross_entropy(lg, target).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                if use_cbp:
                    net.apply_cbp_step(opt)
                hist.append((lg.argmax(-1) == target).float().mean().item())
                if not hit and ep >= 20 and (sum(hist[-20:]) / 20.0) >= criterion:
                    ep_to_crit = ep
                    hit = True
        net.eval()
        with torch.no_grad():
            ev = []
            for _ in range(20):
                seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                    48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
                )
                lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                ev.append((lg.argmax(-1) == target).float().mean().item())
            end_acc = 100.0 * sum(ev) / len(ev)

        shift_logs.append({
            "shift": item["shift_idx"],
            "rule_id": item["rule_id"],
            "kind": item["shift_kind"],
            "is_revisit": item["is_revisit"],
            "ep_to_crit": ep_to_crit,
            "reached_crit": hit,
            "end_greedy_acc": round(end_acc, 2),
        })
        if (item["shift_idx"] + 1) % 20 == 0 or (item["shift_idx"] + 1) == n_shifts:
            recent = shift_logs[-20:]
            avg_c = sum(x["ep_to_crit"] for x in recent) / len(recent)
            avg_a = sum(x["end_greedy_acc"] for x in recent) / len(recent)
            print(
                f"  [{name:18s} | Shift {item['shift_idx']+1:3d}/{n_shifts}] "
                f"last20 ep_to_85={avg_c:5.1f} | last20 end_acc={avg_a:5.1f}% ({time.time()-t_start:.0f}s)",
                flush=True,
            )
    return summarize_lifetime(name, shift_logs, time.time() - t_start)


def run_ppo_gru_lifetime(n_shifts=100, max_eps_per_shift=450, criterion=0.85, lr=1e-2, seed=4001):
    """Unbroken multi-shift lifetime for PPO-GRU-26K with ONE continuous unbroken Adam optimizer (zero resets)."""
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
        ep_to_crit = max_eps_per_shift
        hit = False
        ep = 0
        with torch.enable_grad():
            net.train()
            while ep < max_eps_per_shift:
                b_seqs, b_tdecs, b_acts, b_lps, b_rews, b_vals = [], [], [], [], [], []
                n_roll = min(4, max_eps_per_shift - ep)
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
                    if not hit and ep >= 20 and (sum(hist[-20:]) / 20.0) >= criterion:
                        ep_to_crit = ep
                        hit = True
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
        net.eval()
        with torch.no_grad():
            ev = []
            for _ in range(20):
                seq, target, t_dec, _, _, _, _ = generate_shift_episode(
                    48, subs, invert_target=item["invert_target"], cue_order=item["cue_order"]
                )
                lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                ev.append((lg.argmax(-1) == target).float().mean().item())
            end_acc = 100.0 * sum(ev) / len(ev)

        shift_logs.append({
            "shift": item["shift_idx"],
            "rule_id": item["rule_id"],
            "kind": item["shift_kind"],
            "is_revisit": item["is_revisit"],
            "ep_to_crit": ep_to_crit,
            "reached_crit": hit,
            "end_greedy_acc": round(end_acc, 2),
        })
        if (item["shift_idx"] + 1) % 20 == 0 or (item["shift_idx"] + 1) == n_shifts:
            recent = shift_logs[-20:]
            avg_c = sum(x["ep_to_crit"] for x in recent) / len(recent)
            avg_a = sum(x["end_greedy_acc"] for x in recent) / len(recent)
            print(
                f"  [ppo_gru_26k_cont   | Shift {item['shift_idx']+1:3d}/{n_shifts}] "
                f"last20 ep_to_85={avg_c:5.1f} | last20 end_acc={avg_a:5.1f}% ({time.time()-t_start:.0f}s)",
                flush=True,
            )
    return summarize_lifetime("ppo_gru_26k_continuous", shift_logs, time.time() - t_start)


def main():
    proto = load_protocol()
    n_graded = int(proto.get("locked_v21_n_graded", 2))
    out_path = ROOT / "results" / "s1_p2_continual_100shifts_blind4001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {"n_graded": n_graded, "seed": 4001, "runs": {}}

    print("=" * 116, flush=True)
    print(f"STAGE 1 P2: 100-SHIFT & 300-SHIFT CONTINUAL PLASTICITY (FROZEN v2.1 {8-n_graded}+{n_graded}, BLIND SEED 4001)", flush=True)
    print("=" * 116, flush=True)

    # 1. 100-shift head-to-head (v2.1 vs GRU-BPTT vs GRU+CBP vs PPO-GRU continuous)
    results["runs"]["v21_100shifts"] = run_v21_lifetime(n_shifts=100, max_eps_per_shift=450, n_graded=n_graded, seed=4001)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["runs"]["gru_26k_bptt_100shifts"] = run_gru_lifetime("gru_26k_bptt_ce", use_cbp=False, n_shifts=100, max_eps_per_shift=450, seed=4001)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["runs"]["gru_26k_cbp_100shifts"] = run_gru_lifetime("gru_26k_cbp_ce", use_cbp=True, n_shifts=100, max_eps_per_shift=450, seed=4001)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["runs"]["ppo_gru_26k_cont_100shifts"] = run_ppo_gru_lifetime(n_shifts=100, max_eps_per_shift=450, seed=4001)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2. 300-shift unbroken endurance run for v2.1 (runs in ~8 minutes with C++!)
    results["runs"]["v21_300shifts_endurance"] = run_v21_lifetime(n_shifts=300, max_eps_per_shift=450, n_graded=n_graded, seed=4002)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 116, flush=True)
    print("CONTINUAL PLASTICITY SUMMARY (BLIND SEEDS 4001 / 4002)", flush=True)
    print("-" * 116, flush=True)
    for k, r in results["runs"].items():
        print(
            f"  {k:28s} | Q1->Q4 Acc: {r['first_quarter_end_acc']:5.1f}% -> {r['last_quarter_end_acc']:5.1f}% | "
            f"Q1->Q4 Ep-to-85%: {r['first_quarter_ep_to_crit']:5.1f} -> {r['last_quarter_ep_to_crit']:5.1f} | "
            f"Savings: {r['replay_free_savings_pct']:+5.1f}% (Rev {r['revisit_ep_to_crit']:.1f} vs Nov {r['age_matched_novel_ep_to_crit']:.1f})",
            flush=True,
        )
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
