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
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    generate_tmaze_episode,
    make_tmaze_subspaces,
)
from dendritic_learning.models.online_baselines import (
    EPropALIFBaseline,
    SnAp1GRUBaseline,
    TunedRecurrentBaseline,
)

torch.set_num_threads(8)


def generate_2event_xor_episode(M, subspaces, d_in=48, min_gap=3, max_gap=6, distractor_amp=0.0, device="cpu"):
    """Rung 2: 2-Event XOR (ctx * ev_a > 0) with zero distractors."""
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g0 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())
    t0 = g_pre
    t1 = t0 + 1 + g0
    t_dec = t1 + g_post
    T_total = t_dec + 4

    ctx = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_a = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    target = ((ctx * ev_a) > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)
    seq[t0] += ctx.unsqueeze(-1) * subspaces["v_ctx"].unsqueeze(0) * 1.25 + 0.14 * (torch.randn(M, 4) @ subspaces["U_ctx"].T)
    seq[t1] += ev_a.unsqueeze(-1) * subspaces["v_eva"].unsqueeze(0) * 1.25 + 0.14 * (torch.randn(M, 4) @ subspaces["U_eva"].T)
    return seq, target, t_dec, [0.0] * T_total, [t0, t1], [], [ctx, ev_a]


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mu = sum(s) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in s) / max(1, n - 1))
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {"mean": round(mu, 2), "std": round(sd, 2), "median": round(med, 2), "per_seed": [round(v, 2) for v in vals]}


def run_v2(rung, seed, neps=1500, M=16):
    torch.manual_seed(seed)
    subs = make_tmaze_subspaces(48, seed=seed) if rung == "1_tmaze_0x" else make_random_subspaces(48, seed=seed)
    m = HierarchicalDendriticCircuit(M=M, d_in=48, mode="full", device="cpu")
    log_pts = {10, 25, 50, 100, 250, 500, 1000, 1500}
    hist, curve = [], []

    def gen(bs):
        if rung == "1_tmaze_0x":
            return generate_tmaze_episode(bs, subs, delay_min=6, delay_max=10, distractor_amp=0.0)
        if rung == "2_xor2_0x":
            return generate_2event_xor_episode(bs, subs, distractor_amp=0.0)
        if rung == "3_xor3_0x":
            return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=0.0)
        return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=2.65)

    for ep in range(1, neps + 1):
        seq, target, t_dec, _, _, _, _ = gen(M)
        ep_acc = 0.0
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = m.apply_dopamine(target, sleep_interval=20)
        hist.append(ep_acc)
        if ep in log_pts:
            w = min(40, len(hist))
            curve.append([ep, round(100.0 * sum(hist[-w:]) / w, 2)])  # episodes_seen = ep (batch=1 per agent)

    ev = []
    for _ in range(40):
        seq, target, t_dec, _, _, _, _ = gen(M)
        for t in range(len(seq)):
            m.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
        ev.append((m.last_act == target).float().mean().item())
    return 100.0 * sum(ev) / len(ev), curve


def run_gru(rung, seed, loss_mode="supervised", neps=1500, batch=48):
    torch.manual_seed(seed)
    subs = make_tmaze_subspaces(48, seed=seed) if rung == "1_tmaze_0x" else make_random_subspaces(48, seed=seed)
    net = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=1.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    log_pts = {10, 25, 50, 100, 250, 500, 1000, 1500}
    hist, curve = [], []

    def gen(bs):
        if rung == "1_tmaze_0x":
            return generate_tmaze_episode(bs, subs, delay_min=6, delay_max=10, distractor_amp=0.0)
        if rung == "2_xor2_0x":
            return generate_2event_xor_episode(bs, subs, distractor_amp=0.0)
        if rung == "3_xor3_0x":
            return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=0.0)
        return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=2.65)

    with torch.enable_grad():
        for ep in range(1, neps + 1):
            seq, target, t_dec, _, _, _, _ = gen(batch)
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
            loss = F.cross_entropy(lg, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            hist.append((lg.argmax(-1) == target).float().mean().item())
            if ep in log_pts:
                w = min(40, len(hist))
                curve.append([ep * batch, round(100.0 * sum(hist[-w:]) / w, 2)])

    net.eval()
    with torch.no_grad():
        ev = []
        for _ in range(40):
            seq, target, t_dec, _, _, _, _ = gen(48)
            lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
            ev.append((lg.argmax(-1) == target).float().mean().item())
    return 100.0 * sum(ev) / len(ev), curve


def run_online(cls_kind, rung, seed, loss_mode="rl", batch_mode="B48", neps=1500, lr=3e-3):
    """
    Supports BOTH:
      - batch_mode='B1'  (strictly matched episode count: batch=1 per agent, 1,500 episodes seen per agent!)
      - batch_mode='B48' (minibatch-averaged Adam over B=48, 72,000 episodes seen)
    """
    torch.manual_seed(seed)
    subs = make_tmaze_subspaces(48, seed=seed) if rung == "1_tmaze_0x" else make_random_subspaces(48, seed=seed)
    M = 16 if batch_mode == "B1" else 48
    if cls_kind == "eprop":
        m = EPropALIFBaseline(M=M, d_in=48, d_rec=160, feedback_mode="symmetric", loss_mode=loss_mode, lr=lr)
        pnames = ["W_in", "W_rec", "W_out", "b_out"]
        eye_m = (1.0 - torch.eye(160)).unsqueeze(0)
    else:
        m = SnAp1GRUBaseline(M=M, d_in=48, d_hid=64, loss_mode=loss_mode, lr=lr)
        pnames = ["W_zx", "W_zh", "W_nx", "W_nh", "W_ro1", "b_ro1", "W_out", "b_out"]

    if batch_mode == "B48":
        extra = ["B_fb"] if cls_kind == "eprop" else ["b_z", "b_n"]
        for k in pnames + extra:
            w = getattr(m, k)
            w.copy_(w[0:1].expand_as(w))
        ms = {k: torch.zeros_like(getattr(m, k)[0]) for k in pnames}
        vs = {k: torch.zeros_like(getattr(m, k)[0]) for k in pnames}

    log_pts = {10, 25, 50, 100, 250, 500, 1000, 1500}
    hist, curve = [], []

    def gen(bs):
        if rung == "1_tmaze_0x":
            return generate_tmaze_episode(bs, subs, delay_min=6, delay_max=10, distractor_amp=0.0)
        if rung == "2_xor2_0x":
            return generate_2event_xor_episode(bs, subs, distractor_amp=0.0)
        if rung == "3_xor3_0x":
            return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=0.0)
        return generate_streaming_episode(bs, subs, min_gap=3, max_gap=6, distractor_amp=2.65)

    for ep in range(1, neps + 1):
        m.reset_state()
        seq, target, t_dec, _, _, _, _ = gen(M)
        for t in range(len(seq)):
            m.step(seq[t], is_decision=(t == t_dec), train=True)
        if batch_mode == "B1":
            acc = m.apply_update(target)
        else:
            corr = (m.last_act == target).float()
            acc = corr.mean().item()
            if loss_mode == "supervised":
                err_out = F.one_hot(target, 2).float() - m.last_probs
                mod = torch.ones(M, 1, 1)
            else:
                rew = corr * 2.0 - 1.0
                dop = rew - rew.mean()
                mod = (dop / (dop.std() + 1e-4)).view(M, 1, 1)
                err_out = F.one_hot(m.last_act, 2).float() - m.last_probs
            if cls_kind == "eprop":
                L_j = torch.bmm(m.W_out.transpose(-1, -2), err_out.unsqueeze(-1))
                grads = {
                    "W_out": (mod * torch.bmm(err_out.unsqueeze(-1), m.z_bar.unsqueeze(1))).mean(0),
                    "b_out": (mod.squeeze(-1) * err_out).mean(0),
                    "W_in": (mod * (L_j * m.e_in)).mean(0),
                    "W_rec": (mod * (L_j * m.e_rec)).mean(0),
                }
            else:
                feats, rolled, ro_act, ro_slope = m._dec_cache
                d_ro = torch.bmm(m.W_out.transpose(-1, -2), err_out.unsqueeze(-1)).squeeze(-1) * ro_slope
                d_feat = torch.bmm(m.W_ro1.transpose(-1, -2), d_ro.unsqueeze(-1)).squeeze(-1)
                dh = d_feat[:, :64].clone()
                for idx_s, sh in enumerate(m.shifts):
                    df_q = d_feat[:, (idx_s + 1) * 64 : (idx_s + 2) * 64]
                    dh = dh + df_q * rolled[idx_s] + torch.roll(df_q * m.h, shifts=-sh, dims=-1)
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
            bc1, bc2 = 1.0 - b1 ** ep, 1.0 - b2 ** ep
            for k, g in grads.items():
                ms[k].mul_(b1).add_(g, alpha=1.0 - b1)
                vs[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                step = (ms[k] / bc1) / ((vs[k] / bc2).sqrt() + 1e-8)
                w = getattr(m, k)
                w.copy_(torch.clamp(w[0] + lr * step, -4.0, 4.0).unsqueeze(0).expand_as(w))
            if cls_kind == "eprop":
                m.W_rec *= eye_m

        hist.append(acc)
        if ep in log_pts:
            w = min(40, len(hist))
            ep_seen = ep if batch_mode == "B1" else ep * 48
            curve.append([ep_seen, round(100.0 * sum(hist[-w:]) / w, 2)])

    ev = []
    for _ in range(40):
        m.reset_state()
        seq, target, t_dec, _, _, _, _ = gen(M)
        for t in range(len(seq)):
            m.step(seq[t], is_decision=(t == t_dec), train=False)
        ev.append((m.last_act == target).float().mean().item())
    return 100.0 * sum(ev) / len(ev), curve


def main():
    seeds = [3001, 3002, 3003, 3004, 3005]
    rungs = ["1_tmaze_0x", "2_xor2_0x", "3_xor3_0x", "4_xor3_4.5x"]
    out_path = ROOT / "results" / "s1_p1_difficulty_ladder_and_b1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"seeds": seeds, "rungs": {}}

    models = [
        ("v2_dendritic_B1_rl", lambda r, s: run_v2(r, s)),
        ("gru_26k_B48_ce", lambda r, s: run_gru(r, s, "supervised", batch=48)),
        ("eprop_B1_rl", lambda r, s: run_online("eprop", r, s, "rl", "B1", lr=3e-3)),
        ("eprop_B48_rl", lambda r, s: run_online("eprop", r, s, "rl", "B48", lr=3e-3)),
        ("eprop_B48_ce", lambda r, s: run_online("eprop", r, s, "supervised", "B48", lr=3e-3)),
        ("snap1_B1_rl", lambda r, s: run_online("snap1", r, s, "rl", "B1", lr=3e-3)),
        ("snap1_B48_rl", lambda r, s: run_online("snap1", r, s, "rl", "B48", lr=3e-3)),
        ("snap1_B48_ce", lambda r, s: run_online("snap1", r, s, "supervised", "B48", lr=3e-3)),
    ]

    print("=" * 116, flush=True)
    print("4-RUNG DIFFICULTY LADDER (V2, GRU, E-PROP B1/B48, SNAP-1 B1/B48) | RUNGS 3->4 CHANGE ONLY DISTRACTOR AMP", flush=True)
    print("=" * 116, flush=True)

    for rung in rungs:
        print(f"\n--- RUNG: {rung} ---", flush=True)
        report["rungs"][rung] = {}
        for mname, fn in models:
            t0 = time.time()
            vals, curves = [], []
            for s in seeds:
                acc, cv = fn(rung, s)
                vals.append(acc)
                curves.append(cv)
            summ = summarize(vals)
            summ["sample_curves_ep_seen"] = curves
            report["rungs"][rung][mname] = summ
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"  {mname:22s} | mean={summ['mean']:5.1f}% +/- {summ['std']:4.1f}% | "
                f"med={summ['median']:5.1f}% | seeds={summ['per_seed']} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    print(f"\nSaved difficulty ladder & B=1/B=48 sample-efficiency data to {out_path}", flush=True)


if __name__ == "__main__":
    main()
