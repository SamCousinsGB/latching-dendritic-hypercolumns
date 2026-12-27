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
    ContinuousGatedRFLOBaseline,
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.models.online_baselines import EPropALIFBaseline, SnAp1GRUBaseline
from dendritic_learning.models.surrogate_dendritic import SurrogateDendriticNet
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


def run_batched_eprop_one_seed(seed, loss_mode="rl", lr=3e-3, d_rec=160, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    M = 48
    subs = make_random_subspaces(48, seed=seed)
    m = EPropALIFBaseline(M=M, d_in=48, d_rec=d_rec, feedback_mode="symmetric", loss_mode=loss_mode, lr=lr)
    for k in ["W_in", "W_rec", "W_out", "b_out", "B_fb"]:
        w = getattr(m, k)
        w.copy_(w[0:1].expand_as(w))

    ms = {k: torch.zeros_like(getattr(m, k)[0]) for k in ["W_in", "W_rec", "W_out", "b_out"]}
    vs = {k: torch.zeros_like(getattr(m, k)[0]) for k in ["W_in", "W_rec", "W_out", "b_out"]}
    eye_mask = (1.0 - torch.eye(d_rec)).unsqueeze(0)

    def train_phase(target_subs, n_steps, step_offset=0):
        hist = []
        curve = []
        milestones = {100, 250, 500, 750, 1000, 1250, 1500}
        for ep in range(1, n_steps + 1):
            step_i = step_offset + ep
            m.reset_state()
            seq, target, t_dec, _, _, _, _ = ep_1x(M, target_subs)
            for t in range(len(seq)):
                m.step(seq[t], is_decision=(t == t_dec), train=True)
            corr = (m.last_act == target).float()
            hist.append(corr.mean().item())
            if loss_mode == "supervised":
                err_out = F.one_hot(target, 2).float() - m.last_probs
                mod = torch.ones(M, 1, 1)
            else:
                rew = corr * 2.0 - 1.0
                dop = rew - rew.mean()
                mod = (dop / (dop.std() + 1e-4)).view(M, 1, 1)
                err_out = F.one_hot(m.last_act, 2).float() - m.last_probs
            L_j = torch.bmm(m.W_out.transpose(-1, -2), err_out.unsqueeze(-1))
            grads = {
                "W_out": (mod * torch.bmm(err_out.unsqueeze(-1), m.z_bar.unsqueeze(1))).mean(0),
                "b_out": (mod.squeeze(-1) * err_out).mean(0),
                "W_in": (mod * (L_j * m.e_in)).mean(0),
                "W_rec": (mod * (L_j * m.e_rec)).mean(0),
            }
            b1, b2 = 0.9, 0.999
            bc1, bc2 = 1.0 - b1 ** step_i, 1.0 - b2 ** step_i
            for k, g in grads.items():
                ms[k].mul_(b1).add_(g, alpha=1.0 - b1)
                vs[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                step = (ms[k] / bc1) / ((vs[k] / bc2).sqrt() + 1e-8)
                w = getattr(m, k)
                w.copy_(torch.clamp(w[0] + lr * step, -4.0, 4.0).unsqueeze(0).expand_as(w))
            m.W_rec *= eye_mask
            if step_offset == 0 and ep in milestones:
                w_len = min(80, len(hist))
                curve.append([ep, round(100.0 * sum(hist[-w_len:]) / w_len, 2)])
        return curve

    def eval_eprop(target_subs, fn, n_ev=40):
        accs = []
        for _ in range(n_ev):
            m.reset_state()
            seq, target, t_dec, _, _, _, _ = fn(M, target_subs)
            for t in range(len(seq)):
                m.step(seq[t], is_decision=(t == t_dec), train=False)
            accs.append((m.last_act == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    t0 = time.time()
    curve = train_phase(subs, neps, 0)
    train_s = time.time() - t0
    a1 = eval_eprop(subs, ep_1x)
    a16 = eval_eprop(subs, ep_16x)
    aperm = eval_eprop(subs, ep_perm)

    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    train_phase(swapped, swap_eps, neps)
    aswap = eval_eprop(swapped, ep_1x)
    return {
        "seed": seed, "params": m.count_params(),
        "1x": round(a1, 3), "16x": round(a16, 3), "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve": curve,
    }


def run_batched_snap1_one_seed(seed, loss_mode="rl", lr=5e-3, d_hid=64, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    M = 48
    subs = make_random_subspaces(48, seed=seed)
    m = SnAp1GRUBaseline(M=M, d_in=48, d_hid=d_hid, loss_mode=loss_mode, lr=lr)
    pnames = ["W_zx", "W_zh", "b_z", "W_nx", "W_nh", "b_n", "W_ro1", "b_ro1", "W_out", "b_out"]
    for k in pnames:
        w = getattr(m, k)
        w.copy_(w[0:1].expand_as(w))
    ms = {k: torch.zeros_like(getattr(m, k)[0]) for k in pnames}
    vs = {k: torch.zeros_like(getattr(m, k)[0]) for k in pnames}

    def train_phase(target_subs, n_steps, step_offset=0):
        hist = []
        curve = []
        milestones = {100, 250, 500, 750, 1000, 1250, 1500}
        for ep in range(1, n_steps + 1):
            step_i = step_offset + ep
            m.reset_state()
            seq, target, t_dec, _, _, _, _ = ep_1x(M, target_subs)
            for t in range(len(seq)):
                m.step(seq[t], is_decision=(t == t_dec), train=True)
            corr = (m.last_act == target).float()
            hist.append(corr.mean().item())
            if loss_mode == "supervised":
                err_out = F.one_hot(target, 2).float() - m.last_probs
                mod = torch.ones(M, 1, 1)
            else:
                rew = corr * 2.0 - 1.0
                dop = rew - rew.mean()
                mod = (dop / (dop.std() + 1e-4)).view(M, 1, 1)
                err_out = F.one_hot(m.last_act, 2).float() - m.last_probs
            feats, rolled, ro_act, ro_slope = m._dec_cache
            d_ro = torch.bmm(m.W_out.transpose(-1, -2), err_out.unsqueeze(-1)).squeeze(-1) * ro_slope
            d_feat = torch.bmm(m.W_ro1.transpose(-1, -2), d_ro.unsqueeze(-1)).squeeze(-1)
            dh = d_feat[:, :d_hid].clone()
            for idx_s, s in enumerate(m.shifts):
                df_q = d_feat[:, (idx_s + 1) * d_hid : (idx_s + 2) * d_hid]
                dh = dh + df_q * rolled[idx_s] + torch.roll(df_q * m.h, shifts=-s, dims=-1)
            dh_u = dh.unsqueeze(-1)
            grads = {
                "W_out": (mod * torch.bmm(err_out.unsqueeze(-1), ro_act.unsqueeze(1))).mean(0),
                "b_out": (mod.squeeze(-1) * err_out).mean(0),
                "W_ro1": (mod * torch.bmm(d_ro.unsqueeze(-1), feats.unsqueeze(1))).mean(0),
                "b_ro1": (mod.squeeze(-1) * d_ro).mean(0),
                "W_zx": (mod * (dh_u * m.J_zx)).mean(0),
                "W_zh": (mod * (dh_u * m.J_zh)).mean(0),
                "W_nx": (mod * (dh_u * m.J_nx)).mean(0),
                "W_nh": (mod * (dh_u * m.J_nh)).mean(0),
            }
            b1, b2 = 0.9, 0.999
            bc1, bc2 = 1.0 - b1 ** step_i, 1.0 - b2 ** step_i
            for k, g in grads.items():
                ms[k].mul_(b1).add_(g, alpha=1.0 - b1)
                vs[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                step = (ms[k] / bc1) / ((vs[k] / bc2).sqrt() + 1e-8)
                w = getattr(m, k)
                w.copy_(torch.clamp(w[0] + lr * step, -4.0, 4.0).unsqueeze(0).expand_as(w))
            if step_offset == 0 and ep in milestones:
                w_len = min(80, len(hist))
                curve.append([ep, round(100.0 * sum(hist[-w_len:]) / w_len, 2)])
        return curve

    def eval_snap(target_subs, fn, n_ev=40):
        accs = []
        for _ in range(n_ev):
            m.reset_state()
            seq, target, t_dec, _, _, _, _ = fn(M, target_subs)
            for t in range(len(seq)):
                m.step(seq[t], is_decision=(t == t_dec), train=False)
            accs.append((m.last_act == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    t0 = time.time()
    curve = train_phase(subs, neps, 0)
    train_s = time.time() - t0
    a1 = eval_snap(subs, ep_1x)
    a16 = eval_snap(subs, ep_16x)
    aperm = eval_snap(subs, ep_perm)

    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    train_phase(swapped, swap_eps, neps)
    aswap = eval_snap(swapped, ep_1x)
    return {
        "seed": seed, "params": m.count_params(),
        "1x": round(a1, 3), "16x": round(a16, 3), "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve": curve,
    }


def run_rnn_3factor_one_seed(seed, M=16, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = ContinuousGatedRFLOBaseline(M=M, d_in=48, use_hab_ltd=True, device="cpu")
    t0 = time.time()
    hist = []
    curve = []
    milestones = {100, 250, 500, 750, 1000, 1250, 1500}
    for ep in range(1, neps + 1):
        seq, target, t_dec, reset_sched, _, _, _ = ep_1x(M, subs)
        ep_acc = 0.0
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=reset_sched[t], is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = m.apply_dopamine(target, sleep_interval=20)
        hist.append(ep_acc)
        if ep in milestones:
            w = min(80, len(hist))
            curve.append([ep, round(100.0 * sum(hist[-w:]) / w, 2)])
    train_s = time.time() - t0

    def eval_rflo(target_subs, fn, n_ev=60):
        accs = []
        for _ in range(n_ev):
            seq, target, t_dec, reset_sched, _, _, _ = fn(M, target_subs)
            for t in range(len(seq)):
                m.step(seq[t], neuromod_reset=reset_sched[t], is_decision=(t == t_dec), train=False)
            accs.append((m.last_act == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    a1 = eval_rflo(subs, ep_1x)
    a16 = eval_rflo(subs, ep_16x)
    aperm = eval_rflo(subs, ep_perm)

    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    for _ in range(swap_eps):
        seq, target, t_dec, reset_sched, _, _, _ = ep_1x(M, swapped)
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=reset_sched[t], is_decision=is_dec, train=True)
            if is_dec:
                m.apply_dopamine(target, sleep_interval=20)
    aswap = eval_rflo(swapped, ep_1x)
    return {
        "seed": seed, "params": 44930,
        "1x": round(a1, 3), "16x": round(a16, 3), "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve": curve,
    }


def run_surrogate_dend_one_seed(seed, loss_mode="supervised", lr=5e-3, neps=1500, swap_eps=900):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    net = SurrogateDendriticNet(d_in=48)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.time()
    hist = []
    curve = []
    milestones = {100, 250, 500, 750, 1000, 1250, 1500}
    st = None

    def train_ce(target_subs, n_steps, record_curve=False):
        nonlocal st
        with torch.enable_grad():
            net.train()
            for ep in range(1, n_steps + 1):
                seq, target, t_dec, _, _, _, _ = ep_1x(48, target_subs)
                opt.zero_grad(set_to_none=True)
                lg, _, st = net.forward_episode(seq, t_dec, state=st, reset_episode=False)
                loss = F.cross_entropy(lg, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if record_curve:
                    hist.append((lg.argmax(-1) == target).float().mean().item())
                    if ep in milestones:
                        w = min(80, len(hist))
                        curve.append([ep, round(100.0 * sum(hist[-w:]) / w, 2)])

    def train_ppo(target_subs, n_steps, record_curve=False):
        nonlocal st
        ep = 0
        with torch.enable_grad():
            net.train()
            while ep < n_steps:
                b_seqs, b_tdecs, b_acts, b_lps, b_rews, b_vals, b_st = [], [], [], [], [], [], []
                n_roll = min(4, n_steps - ep)
                for _ in range(n_roll):
                    seq, target, t_dec, _, _, _, _ = ep_1x(32, target_subs)
                    with torch.no_grad():
                        st_in = None if st is None else tuple(s.clone() for s in st)
                        lg, val, st = net.forward_episode(seq, t_dec, state=st_in, reset_episode=False)
                        dist = torch.distributions.Categorical(logits=lg)
                        act = dist.sample()
                        lp = dist.log_prob(act)
                        corr = (act == target).float()
                        rew = corr * 2.0 - 1.0
                    b_seqs.append(seq); b_tdecs.append(t_dec); b_acts.append(act)
                    b_lps.append(lp); b_rews.append(rew); b_vals.append(val); b_st.append(st_in)
                    ep += 1
                    if record_curve:
                        hist.append(corr.mean().item())
                        if ep in milestones:
                            w = min(80, len(hist))
                            curve.append([ep, round(100.0 * sum(hist[-w:]) / w, 2)])
                adv_all = torch.cat(b_rews) - torch.cat(b_vals)
                adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-6)
                adv_chunks = adv_all.split(32)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    tot = 0.0
                    for k in range(n_roll):
                        lg, val, _ = net.forward_episode(b_seqs[k], b_tdecs[k], state=b_st[k], reset_episode=False)
                        dist = torch.distributions.Categorical(logits=lg)
                        ratio = torch.exp(dist.log_prob(b_acts[k]) - b_lps[k])
                        s1 = ratio * adv_chunks[k]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_chunks[k]
                        tot = tot + (-torch.minimum(s1, s2).mean() + 0.5 * F.mse_loss(val, b_rews[k]) - 0.02 * dist.entropy().mean()) / n_roll
                    tot.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

    @torch.no_grad()
    def eval_sd(target_subs, fn, n_ev=40):
        net.eval()
        s_ev = None
        accs = []
        for _ in range(n_ev):
            seq, target, t_dec, _, _, _, _ = fn(48, target_subs)
            lg, _, s_ev = net.forward_episode(seq, t_dec, state=s_ev, reset_episode=False)
            accs.append((lg.argmax(-1) == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    if loss_mode == "supervised":
        train_ce(subs, neps, record_curve=True)
    else:
        train_ppo(subs, neps, record_curve=True)
    train_s = time.time() - t0
    a1 = eval_sd(subs, ep_1x)
    a16 = eval_sd(subs, ep_16x)
    aperm = eval_sd(subs, ep_perm)

    swapped = make_adversarial_swapped_subspaces(subs, device="cpu")
    st = None if loss_mode == "ppo" else st
    if loss_mode == "supervised":
        train_ce(swapped, swap_eps, record_curve=False)
    else:
        train_ppo(swapped, swap_eps, record_curve=False)
    aswap = eval_sd(swapped, ep_1x)

    return {
        "seed": seed, "params": net.count_active_forward_params(),
        "1x": round(a1, 3), "16x": round(a16, 3), "perm": round(aperm, 3), "swap": round(aswap, 3),
        "train_s": round(train_s, 2), "curve": curve,
    }


def main():
    seeds = load_heldout_seeds()
    out_path = ROOT / "results" / "s1_p1_partB_20seeds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_results = {"seeds": seeds, "models": {}}

    specs = [
        ("eprop_alif_sym_rl", "33,602", "1-bit RL (O(1) e-prop, B=48 Adam)", seeds, lambda s: run_batched_eprop_one_seed(s, "rl", 3e-3)),
        ("eprop_alif_sym_ce", "33,602", "Exact Labels (O(1) e-prop, B=48 Adam)", seeds, lambda s: run_batched_eprop_one_seed(s, "supervised", 3e-3)),
        ("snap1_gru_rl", "31,042", "1-bit RL (O(1) SnAp-1, B=48 Adam)", seeds, lambda s: run_batched_snap1_one_seed(s, "rl", 5e-3)),
        ("snap1_gru_ce", "31,042", "Exact Labels (O(1) SnAp-1, B=48 Adam)", seeds, lambda s: run_batched_snap1_one_seed(s, "supervised", 5e-3)),
        ("rnn_3factor_rflo_hab", "44,930", "1-bit RL (0-BPTT, Same 3-Factor)", seeds, lambda s: run_rnn_3factor_one_seed(s)),
        ("surrogate_dend_bptt_ce", "17,378 active", "Exact Labels (Surrogate-BPTT)", seeds, lambda s: run_surrogate_dend_one_seed(s, "supervised", 5e-3)),
        ("surrogate_dend_ppo_rl", "17,378 active", "1-bit RL (Surrogate-PPO)", seeds[:10], lambda s: run_surrogate_dend_one_seed(s, "ppo", 5e-3)),
    ]

    print("=" * 120, flush=True)
    print(f"STAGE 1 P1 PART B: 20 HELD-OUT SEEDS ({seeds[0]}..{seeds[-1]}) | O(1) LEARNERS & 2x2 ATTRIBUTION", flush=True)
    print("=" * 120, flush=True)

    for key, p_str, sig_str, model_seeds, fn in specs:
        t0 = time.time()
        rows = []
        for idx, s in enumerate(model_seeds):
            r = fn(s)
            rows.append(r)
            if (idx + 1) % 5 == 0 or (idx + 1) == len(model_seeds):
                print(
                    f"  [{key:24s} | {idx+1:2d}/{len(model_seeds)}] med1x={summarize([x['1x'] for x in rows])['median']:5.1f}% "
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

    print(f"\nSaved Part B 20-seed results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
