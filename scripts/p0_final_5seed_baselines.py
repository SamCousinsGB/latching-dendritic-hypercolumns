import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from p0_check_baseline_tuning import CleanRNN, CleanTransformer


def mean_std(vals):
    n = len(vals)
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / max(1, n - 1)
    return mu, math.sqrt(var)


def generate_unseen_structure_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=3,
    max_gap=6,
    ctx_amp=1.25,
    ev_amp=1.25,
    distractor_amp=2.65,
    subspace_jitter=0.14,
    iti_len=3,
    permute_cues=False,
    storm_distractors=0,
    device="cpu",
):
    """Generate episode with genuinely unseen structures: random cue order permutations, distractor storms, or variable ITI."""
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g0 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g1 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())

    if storm_distractors > 0:
        g0 = max(g0, storm_distractors + 1)
        g1 = max(g1, storm_distractors + 1)

    t0 = g_pre
    t1 = t0 + 1 + g0
    t2 = t1 + 1 + g1
    t_dec = t2 + g_post
    T_total = t_dec + 1 + iti_len
    cue_times = [t0, t1, t2]

    ctx = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_a = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_b = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    target = ((ctx * ev_a * ev_b) > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    cue_vecs = [
        ctx.unsqueeze(-1) * subspaces["v_ctx"].unsqueeze(0) * ctx_amp
        + subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_ctx"].T),
        ev_a.unsqueeze(-1) * subspaces["v_eva"].unsqueeze(0) * ev_amp
        + subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_eva"].T),
        ev_b.unsqueeze(-1) * subspaces["v_evb"].unsqueeze(0) * ev_amp
        + subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_evb"].T),
    ]
    if permute_cues:
        order = torch.randperm(3).tolist()
        for slot_idx, cue_idx in enumerate(order):
            seq[cue_times[slot_idx]] += cue_vecs[cue_idx]
    else:
        for slot_idx in range(3):
            seq[cue_times[slot_idx]] += cue_vecs[slot_idx]

    dist_times = []
    if distractor_amp > 0:
        if t0 > 1:
            dist_times.append(int(torch.randint(0, t0, (1,)).item()))
        for start, end in [(t0 + 1, t1), (t1 + 1, t2)]:
            span = end - start
            if storm_distractors > 0:
                n_d = min(span, storm_distractors)
                dist_times.extend(range(start, start + n_d))
            elif span >= 1:
                n_d = max(1, (span + 4) // 6)
                perm = torch.randperm(span)[:n_d] + start
                dist_times.extend(sorted(perm.tolist()))

        V_dist_bank = subspaces["V_dist_bank"]
        for td in dist_times:
            d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
            d_idx = torch.randint(0, V_dist_bank.shape[1], (M,), device=device)
            seq[td] += d_sign.unsqueeze(-1) * V_dist_bank[:, d_idx].T * distractor_amp

    reset_schedule = [0.0] * T_total
    return seq, target, t_dec, reset_schedule, cue_times, dist_times, [ctx, ev_a, ev_b]


def make_baseline(spec):
    if spec == "gru_24k":
        return CleanRNN("gru", 48, 64, 1, 2), True
    if spec == "nope_18k":
        return CleanTransformer(48, 32, 4, 64, 2, 2, "none"), False
    if spec == "sin_18k":
        return CleanTransformer(48, 32, 4, 64, 2, 2, "sinusoidal", pe_scale=0.2), False
    if spec == "nope_70k":
        return CleanTransformer(48, 64, 4, 128, 2, 2, "none"), False
    if spec == "sin_70k":
        return CleanTransformer(48, 64, 4, 128, 2, 2, "sinusoidal", pe_scale=0.2), False
    raise ValueError(spec)


@torch.no_grad()
def eval_net(net, is_rnn, subs, ep_fn, reset_ep=True, num_episodes=100):
    net.eval()
    h = None
    accs = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(48, subs)
        if is_rnn:
            lg, h = net.forward_episode(seq, t_dec, h_prev=None if reset_ep else h)
        else:
            lg = net.forward_episode(seq, t_dec)
        accs.append((lg.argmax(-1) == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def train_net(net, is_rnn, subs, ep_fn, lr, neps, loss_mode="supervised", reset_ep=True, early_stop=True):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    h = None
    r_bar = torch.zeros(48)
    recent = []
    curve = []
    with torch.enable_grad():
        net.train()
        for ep in range(neps):
            seq, target, t_dec, _, _, _, _ = ep_fn(48, subs)
            opt.zero_grad(set_to_none=True)
            if is_rnn:
                lg, h = net.forward_episode(seq, t_dec, h_prev=None if reset_ep else h)
            else:
                lg = net.forward_episode(seq, t_dec)

            if loss_mode == "supervised":
                loss = F.cross_entropy(lg, target)
                acc = (lg.argmax(-1) == target).float().mean().item()
            else:
                probs = F.softmax(lg, dim=-1)
                dist = torch.distributions.Categorical(probs)
                act = dist.sample()
                corr = (act == target).float()
                rew = corr * 2.0 - 1.0
                adv = rew - r_bar
                r_bar = 0.96 * r_bar + 0.04 * rew
                loss = -(dist.log_prob(act) * adv.detach()).mean()
                acc = corr.mean().item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            recent.append(acc)
            if ep in (0, 250, 500, 1000, 1500, 2500, 3500, neps - 1):
                w = recent[-100:]
                curve.append((ep, round(100.0 * sum(w) / len(w), 1)))
            if early_stop and loss_mode == "supervised" and ep >= 500 and sum(recent[-100:]) / 100.0 > 0.996:
                curve.append((ep, round(100.0 * sum(recent[-100:]) / 100.0, 1)))
                break
    return ep + 1, curve


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    seeds = [2026, 2027, 2028, 2029, 2030]
    out_path = Path("results/p0_fair_5seed_baselines.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {"xor_4.5x": [], "kv_recall_4.5x": []}

    xor_specs = [
        ("GRU-24K (Sup-CE, Ep-Reset)", "gru_24k", "supervised", 2e-3, 4000, True),
        ("NoPE-TF-18.8K (Sup-CE, Matched)", "nope_18k", "supervised", 3e-3, 4000, True),
        ("Sin-TF-18.8K (Sup-CE, pe=0.2)", "sin_18k", "supervised", 3e-3, 4000, True),
        ("Sin-TF-70K (Sup-CE, pe=0.2)", "sin_70k", "supervised", 2e-3, 4000, True),
        ("NoPE-TF-70K (Sup-CE)", "nope_70k", "supervised", 1.5e-3, 4000, True),
        ("NoPE-TF-18.8K (RL, Fair 1-bit)", "nope_18k", "reinforce", 3e-3, 4000, True),
        ("GRU-24K (RL, Fair 1-bit)", "gru_24k", "reinforce", 2e-3, 4000, True),
    ]

    print("=" * 132)
    print("P0 FAIR 5-SEED CONVERGED BASELINES ON 3-EVENT XOR (4.5x) + 16x + SWAP + UNSEEN CUE PERMUTATIONS + 5x STORM")
    print("=" * 132)
    for lbl, spec, lmode, lr, neps, rst in xor_specs:
        s_rows = []
        t0 = time.time()
        for s in seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, "cpu", seed=s)
            sw_subs = make_adversarial_swapped_subspaces(subs, "cpu")
            net, is_rnn = make_baseline(spec)
            params = net.count_params()
            fn_1x = lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65)
            fn_16x = lambda M, sub: generate_streaming_episode(M, sub, 48, 50, 70, distractor_amp=2.65)
            fn_perm = lambda M, sub: generate_unseen_structure_episode(M, sub, 48, 3, 6, permute_cues=True)
            fn_storm = lambda M, sub: generate_unseen_structure_episode(M, sub, 48, 3, 6, storm_distractors=5)

            conv_ep, curve = train_net(net, is_rnn, subs, fn_1x, lr, neps, lmode, rst)
            a1 = eval_net(net, is_rnn, subs, fn_1x, rst)
            a16 = eval_net(net, is_rnn, subs, fn_16x, rst)
            aperm = eval_net(net, is_rnn, subs, fn_perm, rst)
            astorm = eval_net(net, is_rnn, subs, fn_storm, rst)
            # Post-swap recovery (900 eps, fresh Adam, same budget as v2!)
            train_net(net, is_rnn, sw_subs, fn_1x, lr, 900, lmode, rst, early_stop=False)
            aswap = eval_net(net, is_rnn, sw_subs, fn_1x, rst)
            s_rows.append({"seed": s, "conv_ep": conv_ep, "1x": a1, "16x": a16, "perm": aperm, "storm5": astorm, "swap": aswap, "curve": curve})

        def ms(k):
            return mean_std([r[k] for r in s_rows])

        m1, sd1 = ms("1x")
        m16, sd16 = ms("16x")
        mp, sdp = ms("perm")
        mst, sdst = ms("storm5")
        msw, sdsw = ms("swap")
        entry = {
            "label": lbl, "params": params, "time_s": time.time() - t0,
            "1x": (m1, sd1), "16x": (m16, sd16), "perm": (mp, sdp), "storm5": (mst, sdst), "swap": (msw, sdsw),
            "seeds": s_rows,
        }
        res["xor_4.5x"].append(entry)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  {lbl:34s} ({params:6,d}p) | 1x:{m1:5.1f}+/-{sd1:3.1f} | 16x:{m16:5.1f}+/-{sd16:4.1f} | "
            f"Perm:{mp:5.1f}+/-{sdp:3.1f} | Storm5:{mst:5.1f}+/-{sdst:3.1f} | Swap:{msw:5.1f}+/-{sdsw:4.1f} | {entry['time_s']:4.1f}s",
            flush=True,
        )

    print("\n" + "=" * 132)
    print("P0 FAIR 5-SEED CONVERGED BASELINES ON ASSOCIATIVE KV-RECALL (4.5x)  -  1x & 16x")
    print("=" * 132)
    kv_specs = [
        ("GRU-24K (Sup-CE, Ep-Reset)", "gru_24k", "supervised", 2e-3, 3000, True),
        ("NoPE-TF-18.8K (Sup-CE, Matched)", "nope_18k", "supervised", 3e-3, 3000, True),
        ("Sin-TF-18.8K (Sup-CE, pe=0.2)", "sin_18k", "supervised", 3e-3, 3000, True),
        ("NoPE-TF-18.8K (RL, Fair 1-bit)", "nope_18k", "reinforce", 3e-3, 3000, True),
        ("GRU-24K (RL, Fair 1-bit)", "gru_24k", "reinforce", 2e-3, 3000, True),
    ]
    for lbl, spec, lmode, lr, neps, rst in kv_specs:
        s_rows = []
        t0 = time.time()
        for s in seeds:
            torch.manual_seed(s)
            subs = make_kv_recall_subspaces(48, "cpu", seed=s + 2000)
            net, is_rnn = make_baseline(spec)
            params = net.count_params()
            fn_1x = lambda M, sub: generate_kv_recall_episode(M, sub, 48, 3, 6, distractor_amp=2.65)
            fn_16x = lambda M, sub: generate_kv_recall_episode(M, sub, 48, 50, 70, distractor_amp=2.65)
            conv_ep, curve = train_net(net, is_rnn, subs, fn_1x, lr, neps, lmode, rst)
            a1 = eval_net(net, is_rnn, subs, fn_1x, rst)
            a16 = eval_net(net, is_rnn, subs, fn_16x, rst)
            s_rows.append({"seed": s, "conv_ep": conv_ep, "1x": a1, "16x": a16, "curve": curve})
        m1, sd1 = mean_std([r["1x"] for r in s_rows])
        m16, sd16 = mean_std([r["16x"] for r in s_rows])
        entry = {"label": lbl, "params": params, "time_s": time.time() - t0, "1x": (m1, sd1), "16x": (m16, sd16), "seeds": s_rows}
        res["kv_recall_4.5x"].append(entry)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  {lbl:34s} ({params:6,d}p) | 1x:{m1:5.1f}+/-{sd1:3.1f} | 16x:{m16:5.1f}+/-{sd16:4.1f} | {entry['time_s']:4.1f}s",
            flush=True,
        )

    print(f"\nSaved P0 fair 5-seed baselines to {out_path}")


if __name__ == "__main__":
    main()
