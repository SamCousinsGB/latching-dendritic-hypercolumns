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
from dendritic_learning.models.online_baselines import (
    TunedRecurrentBaseline,
    train_ppo_recurrent,
)
from p0_final_5seed_baselines import generate_unseen_structure_episode

torch.set_num_threads(8)


def load_heldout_seeds():
    proto = json.loads((ROOT / "configs" / "protocol_v2.json").read_text(encoding="utf-8"))
    return proto["seed_split"]["heldout_eval_seeds"]


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mu = sum(s) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in s) / max(1, n - 1))
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    q25 = s[int(0.25 * (n - 1))]
    q75 = s[int(0.75 * (n - 1))]
    return {
        "n": n,
        "mean": round(mu, 3),
        "std": round(sd, 3),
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


def run_v2_one_seed(seed, M=16, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    model = HierarchicalDendriticCircuit(M=M, d_in=48, mode="full", device="cpu")
    t0 = time.time()
    acc_hist = []
    curve = []
    milestones = {100, 250, 500, 750, 1000, 1250, 1500}

    for ep in range(1, neps + 1):
        seq, target, t_dec, _, _, _, _ = ep_1x(M, subs)
        ep_acc = 0.0
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            model.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=20)
        acc_hist.append(ep_acc)
        if ep in milestones:
            w = min(80, len(acc_hist))
            curve.append([ep, round(100.0 * sum(acc_hist[-w:]) / w, 2)])
    train_s = time.time() - t0

    def eval_v2(fn, n_ev=60):
        accs = []
        for _ in range(n_ev):
            seq, target, t_dec, _, _, _, _ = fn(M, subs)
            for t in range(len(seq)):
                model.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
            accs.append((model.last_act == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    a1 = eval_v2(ep_1x)
    a16 = eval_v2(ep_16x)
    aperm = eval_v2(ep_perm)

    # Adversarial subspace swap (zero reset)
    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    swap_hist = []
    for _ in range(swap_eps):
        seq, target, t_dec, _, _, _, _ = ep_1x(M, swapped)
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            model.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                swap_hist.append(model.apply_dopamine(target, sleep_interval=20))
    # Greedy eval post-swap
    sw_ev = []
    for _ in range(60):
        seq, target, t_dec, _, _, _, _ = ep_1x(M, swapped)
        for t in range(len(seq)):
            model.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
        sw_ev.append((model.last_act == target).float().mean().item())
    aswap = 100.0 * sum(sw_ev) / len(sw_ev)

    return {
        "seed": seed,
        "1x": round(a1, 3),
        "16x": round(a16, 3),
        "perm": round(aperm, 3),
        "swap": round(aswap, 3),
        "train_s": round(train_s, 2),
        "curve": curve,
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


def run_supervised_rnn_one_seed(seed, kind="gru", d_hid=64, b_ret=1.0, lr=1e-2, tbptt_k=None, use_cbp=False, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    net = TunedRecurrentBaseline(kind=kind, d_in=48, d_hid=d_hid, bias_retain=b_ret, use_cbp=use_cbp)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.time()
    acc_hist = []
    curve = []
    milestones = {100, 250, 500, 750, 1000, 1250, 1500}

    with torch.enable_grad():
        net.train()
        for ep in range(1, neps + 1):
            seq, target, t_dec, _, _, _, _ = ep_1x(48, subs)
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(seq, t_dec, tbptt_k=tbptt_k, reset_episode=True)
            loss = F.cross_entropy(lg, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if use_cbp:
                net.apply_cbp_step(opt)
            acc_hist.append((lg.argmax(-1) == target).float().mean().item())
            if ep in milestones:
                w = min(80, len(acc_hist))
                curve.append([ep, round(100.0 * sum(acc_hist[-w:]) / w, 2)])
    train_s = time.time() - t0

    a1 = eval_rnn(net, subs, ep_1x)
    a16 = eval_rnn(net, subs, ep_16x)
    aperm = eval_rnn(net, subs, ep_perm)

    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    with torch.enable_grad():
        net.train()
        for _ in range(swap_eps):
            seq, target, t_dec, _, _, _, _ = ep_1x(48, swapped)
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(seq, t_dec, tbptt_k=tbptt_k, reset_episode=True)
            loss = F.cross_entropy(lg, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if use_cbp:
                net.apply_cbp_step(opt)
    aswap = eval_rnn(net, swapped, ep_1x)

    return {
        "seed": seed,
        "params": net.count_params(),
        "1x": round(a1, 3),
        "16x": round(a16, 3),
        "perm": round(aperm, 3),
        "swap": round(aswap, 3),
        "train_s": round(train_s, 2),
        "curve": curve,
    }


def run_ppo_rnn_one_seed(seed, kind="gru", d_hid=64, b_ret=1.0, lr=1e-2, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    net = TunedRecurrentBaseline(kind=kind, d_in=48, d_hid=d_hid, bias_retain=b_ret)
    t0 = time.time()
    _, curve, _ = train_ppo_recurrent(
        net, subs, ep_1x, M=48, num_episodes=neps, rollout_episodes=4, ppo_epochs=4,
        lr=lr, clip_eps=0.2, vf_coef=0.5, ent_coef=0.02, reset_episode=True, log_every=250,
    )
    train_s = time.time() - t0

    a1 = eval_rnn(net, subs, ep_1x)
    a16 = eval_rnn(net, subs, ep_16x)
    aperm = eval_rnn(net, subs, ep_perm)

    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    train_ppo_recurrent(
        net, swapped, ep_1x, M=48, num_episodes=swap_eps, rollout_episodes=4, ppo_epochs=4,
        lr=lr, clip_eps=0.2, vf_coef=0.5, ent_coef=0.02, reset_episode=True, log_every=300,
    )
    aswap = eval_rnn(net, swapped, ep_1x)

    return {
        "seed": seed,
        "params": net.count_params(include_critic=True),
        "1x": round(a1, 3),
        "16x": round(a16, 3),
        "perm": round(aperm, 3),
        "swap": round(aswap, 3),
        "train_s": round(train_s, 2),
        "curve": [[int(e), v] for e, v in curve],
    }


def main():
    seeds = load_heldout_seeds()
    out_path = ROOT / "results" / "s1_p1_partA_20seeds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_results = {"seeds": seeds, "models": {}}

    specs = [
        ("v2_dendritic_3factor", "17.8K fwd / 33.8K active", "1-bit RL (0-BPTT, O(1))", lambda s: run_v2_one_seed(s)),
        ("gru_26k_full_bptt_ce", "26,178", "Exact Labels (BPTT)", lambda s: run_supervised_rnn_one_seed(s, "gru", 64, 1.0, 1e-2, None, False)),
        ("gru_26k_cbp_bptt_ce", "26,178", "Exact Labels (CBP+BPTT)", lambda s: run_supervised_rnn_one_seed(s, "gru", 64, 1.0, 1e-2, None, True)),
        ("gru_26k_tbptt_k4_ce", "26,178", "Exact Labels (TBPTT K=4)", lambda s: run_supervised_rnn_one_seed(s, "gru", 64, 1.0, 1e-2, 4, False)),
        ("gru_26k_tbptt_k20_ce", "26,178", "Exact Labels (TBPTT K=20)", lambda s: run_supervised_rnn_one_seed(s, "gru", 64, 1.0, 1e-2, 20, False)),
        ("lstm_108k_full_bptt_ce", "107,906", "Exact Labels (BPTT)", lambda s: run_supervised_rnn_one_seed(s, "lstm", 128, 2.0, 3e-3, None, False)),
        ("ppo_gru_26k_rl", "26,243", "1-bit RL (PPO+BPTT)", lambda s: run_ppo_rnn_one_seed(s, "gru", 64, 1.0, 1e-2)),
        ("ppo_lstm_108k_rl", "108,035", "1-bit RL (PPO+BPTT)", lambda s: run_ppo_rnn_one_seed(s, "lstm", 128, 2.0, 3e-3)),
    ]

    print("=" * 120, flush=True)
    print(f"STAGE 1 P1 PART A: 20 HELD-OUT SEEDS ({seeds[0]}..{seeds[-1]}) | ZERO TUNING ON HELD-OUT SEEDS", flush=True)
    print("=" * 120, flush=True)

    for key, p_str, sig_str, fn in specs:
        t0 = time.time()
        rows = []
        for idx, s in enumerate(seeds):
            r = fn(s)
            rows.append(r)
            if (idx + 1) % 5 == 0:
                print(
                    f"  [{key:24s} | {idx+1:2d}/20] med1x={summarize([x['1x'] for x in rows])['median']:5.1f}% "
                    f"med16x={summarize([x['16x'] for x in rows])['median']:5.1f}% "
                    f"medPerm={summarize([x['perm'] for x in rows])['median']:5.1f}% "
                    f"medSwap={summarize([x['swap'] for x in rows])['median']:5.1f}% ({time.time()-t0:.0f}s)",
                    flush=True,
                )
        summary = {
            "params": p_str,
            "signal": sig_str,
            "1x": summarize([x["1x"] for x in rows]),
            "16x": summarize([x["16x"] for x in rows]),
            "perm": summarize([x["perm"] for x in rows]),
            "swap": summarize([x["swap"] for x in rows]),
            "train_s": summarize([x["train_s"] for x in rows]),
            "raw_seeds": rows,
        }
        all_results["models"][key] = summary
        out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(
            f"==> DONE {key:24s} | 1x: {summary['1x']['median']:5.1f}% (IQR {summary['1x']['iqr']}) | "
            f"16x: {summary['16x']['median']:5.1f}% (IQR {summary['16x']['iqr']}) | "
            f"Perm: {summary['perm']['median']:5.1f}% | Swap: {summary['swap']['median']:5.1f}% | "
            f"{summary['train_s']['mean']:.1f}s/sd",
            flush=True,
        )

    print(f"\nSaved Part A 20-seed results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
