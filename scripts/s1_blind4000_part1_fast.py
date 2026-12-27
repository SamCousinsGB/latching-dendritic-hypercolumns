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
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    generate_tmaze_episode,
    make_tmaze_subspaces,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp
from dendritic_learning.models.online_baselines import (
    EPropALIFBaseline,
    SnAp1GRUBaseline,
    TunedRecurrentBaseline,
    train_ppo_recurrent,
)
from p0_final_5seed_baselines import generate_unseen_structure_episode
from s1_p1_difficulty_ladder_and_b1 import generate_2event_xor_episode

torch.set_num_threads(8)


def load_protocol():
    return json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mu = sum(s) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in s) / max(1, n - 1))
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    q25 = s[int(0.25 * (n - 1))]
    q75 = s[int(0.75 * (n - 1))]
    t_crit = {5: 2.776, 10: 2.262, 20: 2.093}.get(n, 2.093)
    hw = t_crit * sd / math.sqrt(max(1, n))
    return {
        "n": n,
        "mean": round(mu, 3),
        "std": round(sd, 3),
        "t_ci95": [round(mu - hw, 3), round(mu + hw, 3)],
        "median": round(med, 3),
        "iqr": [round(q25, 3), round(q75, 3)],
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "per_seed": [round(v, 3) for v in vals],
    }


def ep_1x(M, subs):
    return generate_streaming_episode(M, subs, d_in=48, min_gap=3, max_gap=6, distractor_amp=2.65)


def ep_16x(M, subs):
    return generate_streaming_episode(M, subs, d_in=48, min_gap=50, max_gap=70, distractor_amp=2.65)


def ep_perm(M, subs):
    return generate_unseen_structure_episode(M, subs, d_in=48, min_gap=3, max_gap=6, distractor_amp=2.65, permute_cues=True)


def run_dend_cpp_seed(seed, n_graded, active_ev, M=16, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = HierarchicalDendriticCircuit(M=M, d_in=48, n_graded=n_graded, active_event_hab=active_ev)
    t0 = time.time()
    hist, curve = [], []
    milestones = {10, 25, 50, 100, 250, 500, 750, 1000, 1250, 1500}
    for ep in range(1, neps + 1):
        seq, target, t_dec, _, _, _, _ = ep_1x(M, subs)
        acc = run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        hist.append(acc)
        if ep in milestones:
            w = min(80, len(hist))
            curve.append([ep, round(100.0 * sum(hist[-w:]) / w, 2)])
    train_s = time.time() - t0

    def ev(fn, n_ev=60):
        return 100.0 * sum(run_episode_cpp(m, *fn(M, subs)[:3], train=False, n_threads=8) for _ in range(n_ev)) / n_ev

    a1, a16, aperm = ev(ep_1x), ev(ep_16x), ev(ep_perm)
    sw = make_adversarial_swapped_subspaces(subs)
    for _ in range(swap_eps):
        seq, target, t_dec, _, _, _, _ = ep_1x(M, sw)
        run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
    aswap = 100.0 * sum(run_episode_cpp(m, *ep_1x(M, sw)[:3], train=False, n_threads=8) for _ in range(60)) / 60
    return {
        "seed": seed, "1x": round(a1, 3), "16x": round(a16, 3),
        "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve_ep_seen": curve,
    }


@torch.no_grad()
def eval_rnn(net, subs, fn, n_ev=40):
    net.eval()
    accs = []
    for _ in range(n_ev):
        seq, target, t_dec, _, _, _, _ = fn(48, subs)
        lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
        accs.append((lg.argmax(-1) == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def run_rnn_seed(seed, kind="gru", d_hid=64, b_ret=1.0, lr=1e-2, tbptt_k=None, use_cbp=False, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    net = TunedRecurrentBaseline(kind=kind, d_in=48, d_hid=d_hid, bias_retain=b_ret, use_cbp=use_cbp)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.time()
    hist, curve = [], []
    milestones = {10, 25, 50, 100, 250, 500, 750, 1000, 1250, 1500}
    with torch.enable_grad():
        net.train()
        for ep in range(1, neps + 1):
            seq, target, t_dec, _, _, _, _ = ep_1x(48, subs)
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(seq, t_dec, tbptt_k=tbptt_k, reset_episode=True)
            F.cross_entropy(lg, target).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if use_cbp:
                net.apply_cbp_step(opt)
            hist.append((lg.argmax(-1) == target).float().mean().item())
            if ep in milestones:
                w = min(80, len(hist))
                curve.append([ep * 48, round(100.0 * sum(hist[-w:]) / w, 2)])
    train_s = time.time() - t0
    a1, a16, aperm = eval_rnn(net, subs, ep_1x), eval_rnn(net, subs, ep_16x), eval_rnn(net, subs, ep_perm)

    sw = make_adversarial_swapped_subspaces(subs)
    with torch.enable_grad():
        net.train()
        for _ in range(swap_eps):
            seq, target, t_dec, _, _, _, _ = ep_1x(48, sw)
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(seq, t_dec, tbptt_k=tbptt_k, reset_episode=True)
            F.cross_entropy(lg, target).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if use_cbp:
                net.apply_cbp_step(opt)
    aswap = eval_rnn(net, sw, ep_1x)
    return {
        "seed": seed, "params": net.count_params(), "1x": round(a1, 3), "16x": round(a16, 3),
        "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve_ep_seen": curve,
    }


def run_ppo_seed_continuous_opt(seed, kind="gru", d_hid=64, b_ret=1.0, lr=1e-2, neps=1500, swap_eps=900):
    """Recurrent PPO with ONE continuous unbroken Adam optimizer across both train and post-swap!"""
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    net = TunedRecurrentBaseline(kind=kind, d_in=48, d_hid=d_hid, bias_retain=b_ret)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def ppo_phase(target_subs, n_steps, record_curve=False):
        hist, curve = [], []
        milestones = {100, 250, 500, 750, 1000, 1250, 1500}
        ep = 0
        with torch.enable_grad():
            net.train()
            while ep < n_steps:
                b_seqs, b_tdecs, b_acts, b_lps, b_rews, b_vals = [], [], [], [], [], []
                n_roll = min(4, n_steps - ep)
                for _ in range(n_roll):
                    seq, target, t_dec, _, _, _, _ = ep_1x(48, target_subs)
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
                    if record_curve and ep in milestones:
                        w = min(80, len(hist))
                        curve.append([ep * 48, round(100.0 * sum(hist[-w:]) / w, 2)])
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
        return curve

    t0 = time.time()
    curve = ppo_phase(subs, neps, record_curve=True)
    train_s = time.time() - t0
    a1, a16, aperm = eval_rnn(net, subs, ep_1x), eval_rnn(net, subs, ep_16x), eval_rnn(net, subs, ep_perm)

    sw = make_adversarial_swapped_subspaces(subs)
    ppo_phase(sw, swap_eps, record_curve=False)
    aswap = eval_rnn(net, sw, ep_1x)
    return {
        "seed": seed, "params": net.count_params(True), "1x": round(a1, 3), "16x": round(a16, 3),
        "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve_ep_seen": curve,
    }


def run_kv_recall_blind10(seeds10, n_graded):
    out = {}
    # v2.1, v2 legacy, GRU-26K CE, PPO-GRU-26K RL
    for key, mode_kind in [
        (f"v2.1_dendritic_{8-n_graded}+{n_graded}", "v21"),
        ("v2_legacy_8+0", "v2"),
        ("gru_26k_full_bptt_ce", "gru"),
        ("ppo_gru_26k_rl", "ppo"),
    ]:
        r1, r16 = [], []
        for s in seeds10:
            torch.manual_seed(s)
            subs = make_kv_recall_subspaces(48, seed=s)
            if mode_kind in ("v21", "v2"):
                m = HierarchicalDendriticCircuit(
                    M=16, d_in=48, n_graded=n_graded if mode_kind == "v21" else 0,
                    active_event_hab=(mode_kind == "v21"),
                )
                for _ in range(1500):
                    seq, target, t_dec, _, _, _, _ = generate_kv_recall_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
                    run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                e1 = [run_episode_cpp(m, *generate_kv_recall_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=8) for _ in range(40)]
                e16 = [run_episode_cpp(m, *generate_kv_recall_episode(16, subs, min_gap=50, max_gap=70, distractor_amp=2.65)[:3], train=False, n_threads=8) for _ in range(40)]
                r1.append(100.0 * sum(e1) / len(e1))
                r16.append(100.0 * sum(e16) / len(e16))
            elif mode_kind == "gru":
                net = TunedRecurrentBaseline("gru", 48, 64, bias_retain=1.0)
                opt = torch.optim.Adam(net.parameters(), lr=1e-2)
                with torch.enable_grad():
                    for _ in range(1500):
                        seq, target, t_dec, _, _, _, _ = generate_kv_recall_episode(48, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
                        opt.zero_grad(set_to_none=True)
                        lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                        F.cross_entropy(lg, target).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                        opt.step()
                r1.append(eval_rnn(net, subs, lambda M, sb: generate_kv_recall_episode(M, sb, min_gap=3, max_gap=6, distractor_amp=2.65)))
                r16.append(eval_rnn(net, subs, lambda M, sb: generate_kv_recall_episode(M, sb, min_gap=50, max_gap=70, distractor_amp=2.65)))
            else:
                net = TunedRecurrentBaseline("gru", 48, 64, bias_retain=1.0)
                train_ppo_recurrent(net, subs, lambda M, sb: generate_kv_recall_episode(M, sb, min_gap=3, max_gap=6, distractor_amp=2.65), M=48, num_episodes=1500, lr=1e-2, reset_episode=True)
                r1.append(eval_rnn(net, subs, lambda M, sb: generate_kv_recall_episode(M, sb, min_gap=3, max_gap=6, distractor_amp=2.65)))
                r16.append(eval_rnn(net, subs, lambda M, sb: generate_kv_recall_episode(M, sb, min_gap=50, max_gap=70, distractor_amp=2.65)))
        out[key] = {"1x": summarize(r1), "16x": summarize(r16)}
        print(f"  KV-Recall (10 blind) {key:24s} | 1x: {out[key]['1x']['median']:5.1f}% (mean {out[key]['1x']['mean']:5.1f}%) | 16x: {out[key]['16x']['median']:5.1f}% (mean {out[key]['16x']['mean']:5.1f}%)", flush=True)
    return out


def run_ladder_blind5(seeds5, n_graded):
    """4-Rung Difficulty Ladder on fresh blind seeds 4001..4005 (v2.1 frozen + GRU + e-prop B1/B48 + SnAp-1 B1/B48)."""
    from s1_p1_difficulty_ladder_and_b1 import run_gru, run_online
    rungs = ["1_tmaze_0x", "2_xor2_0x", "3_xor3_0x", "4_xor3_4.5x"]
    out = {}
    for rung in rungs:
        print(f"\n  --- BLIND LADDER RUNG: {rung} (seeds {seeds5[0]}..{seeds5[-1]}) ---", flush=True)
        out[rung] = {}

        def run_v21_rung(s):
            torch.manual_seed(s)
            subs = make_tmaze_subspaces(48, seed=s) if rung == "1_tmaze_0x" else make_random_subspaces(48, seed=s)
            m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True)
            log_pts = {10, 25, 50, 100, 250, 500, 1000, 1500}
            hist, cv = [], []
            def gen(bs):
                if rung == "1_tmaze_0x": return generate_tmaze_episode(bs, subs, delay_min=6, delay_max=10, distractor_amp=0.0)
                if rung == "2_xor2_0x": return generate_2event_xor_episode(bs, subs, distractor_amp=0.0)
                if rung == "3_xor3_0x": return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=0.0)
                return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            for ep in range(1, 1501):
                seq, target, t_dec, _, _, _, _ = gen(16)
                acc = run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                hist.append(acc)
                if ep in log_pts:
                    w = min(40, len(hist))
                    cv.append([ep, round(100.0 * sum(hist[-w:]) / w, 2)])
            ev = [run_episode_cpp(m, *gen(16)[:3], train=False, n_threads=8) for _ in range(40)]
            return 100.0 * sum(ev) / len(ev), cv

        ladder_models = [
            (f"v2.1_{8-n_graded}+{n_graded}_B1_rl", lambda s: run_v21_rung(s)),
            ("gru_26k_B48_ce", lambda s: run_gru(rung, s, "supervised", batch=48)),
            ("eprop_B1_rl", lambda s: run_online("eprop", rung, s, "rl", "B1", lr=3e-3)),
            ("eprop_B48_rl", lambda s: run_online("eprop", rung, s, "rl", "B48", lr=3e-3)),
            ("eprop_B48_ce", lambda s: run_online("eprop", rung, s, "supervised", "B48", lr=3e-3)),
            ("snap1_B1_rl", lambda s: run_online("snap1", rung, s, "rl", "B1", lr=3e-3)),
            ("snap1_B48_rl", lambda s: run_online("snap1", rung, s, "rl", "B48", lr=3e-3)),
            ("snap1_B48_ce", lambda s: run_online("snap1", rung, s, "supervised", "B48", lr=3e-3)),
        ]
        for mname, fn in ladder_models:
            vals, curves = [], []
            for s in seeds5:
                acc, cv = fn(s)
                vals.append(acc); curves.append(cv)
            summ = summarize(vals)
            summ["sample_curves_ep_seen"] = curves
            out[rung][mname] = summ
            print(f"    {mname:22s} | mean={summ['mean']:5.1f}% +/- {summ['std']:4.1f}% | med={summ['median']:5.1f}% | seeds={summ['per_seed']}", flush=True)
    return out


def main():
    proto = load_protocol()
    seeds = proto["seed_partition"]["final_blind_eval_seeds"]
    n_graded = int(proto["locked_v21_n_graded"])
    out_path = ROOT / "results" / "s1_blind4000_part1_headline_kv_ladder.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"blind_seeds": seeds, "locked_v21_n_graded": n_graded, "headline_xor_20seeds": {}, "kv_recall_10seeds": {}, "difficulty_ladder_5seeds": {}}

    print("=" * 120, flush=True)
    print(f"FRESH BLIND EVALUATION (SEEDS {seeds[0]}..{seeds[-1]}) | FROZEN v2.1 ({8-n_graded}+{n_graded}) + ALL CORE BASELINES", flush=True)
    print("=" * 120, flush=True)

    specs = [
        (f"v2.1_dendritic_{8-n_graded}+{n_graded}", lambda s: run_dend_cpp_seed(s, n_graded, True)),
        ("v2_legacy_8+0", lambda s: run_dend_cpp_seed(s, 0, False)),
        ("gru_26k_full_bptt_ce", lambda s: run_rnn_seed(s, "gru", 64, 1.0, 1e-2, None, False)),
        ("gru_26k_cbp_bptt_ce", lambda s: run_rnn_seed(s, "gru", 64, 1.0, 1e-2, None, True)),
        ("gru_26k_tbptt_k4_ce", lambda s: run_rnn_seed(s, "gru", 64, 1.0, 1e-2, 4, False)),
        ("gru_26k_tbptt_k20_ce", lambda s: run_rnn_seed(s, "gru", 64, 1.0, 1e-2, 20, False)),
        ("lstm_108k_full_bptt_ce", lambda s: run_rnn_seed(s, "lstm", 128, 2.0, 3e-3, None, False)),
        ("ppo_gru_26k_rl_cont", lambda s: run_ppo_seed_continuous_opt(s, "gru", 64, 1.0, 1e-2)),
        ("ppo_lstm_108k_rl_cont", lambda s: run_ppo_seed_continuous_opt(s, "lstm", 128, 2.0, 3e-3)),
    ]

    for key, fn in specs:
        t0 = time.time()
        rows = [fn(s) for s in seeds]
        summ = {
            "1x": summarize([x["1x"] for x in rows]),
            "16x": summarize([x["16x"] for x in rows]),
            "perm": summarize([x["perm"] for x in rows]),
            "swap": summarize([x["swap"] for x in rows]),
            "raw_seeds": rows,
        }
        report["headline_xor_20seeds"][key] = summ
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"==> BLIND 20-SEED {key:24s} ({time.time()-t0:5.0f}s) | "
            f"1x: {summ['1x']['median']:5.1f}% (mean {summ['1x']['mean']:5.1f}%) | "
            f"16x: {summ['16x']['median']:5.1f}% | Perm: {summ['perm']['median']:5.1f}% | Swap: {summ['swap']['median']:5.1f}%",
            flush=True,
        )

    print("\n--- KV-RECALL 4.5x (10 FRESH BLIND SEEDS 4001..4010) ---", flush=True)
    report["kv_recall_10seeds"] = run_kv_recall_blind10(seeds[:10], n_graded)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- 4-RUNG DIFFICULTY LADDER (5 FRESH BLIND SEEDS 4001..4005) ---", flush=True)
    report["difficulty_ladder_5seeds"] = run_ladder_blind5(seeds[:5], n_graded)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved fresh blind Part 1 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
