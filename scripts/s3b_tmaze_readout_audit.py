"""
Stage 3B: T-Maze Readout Audit (Fast 24-Core Parallel Edition, ~1-2 min).

Checks the cheap explanations for the Stage 1 7-click T-Maze readout gap BEFORE any architecture change:
  1. Greedy (train=False) vs Stochastic behavioral accuracy on frozen v3.1 (H=1, 6+2).
  2. Strictly HELD-OUT L2-regularized ridge linear probe on both m1 (branch state) and e2 (L2/3 readout input)
     to distinguish real readout bottlenecks from in-sample probe overfitting.
  3. General readout improvements (tested on BOTH 7-click T-Maze AND 48D 3-Event XOR 4.5x/1.0x so we confirm
     zero cost on binding):
       (a) Baseline v3.1 (logit_cap=1.5, scalar r_bar)
       (b) Relaxed logit cap (logit_cap=4.0 -> removes the ~85% stochastic training ceiling)
       (c) Linear state-dependent value critic V(e2) = v^T e2 on the readout layer (variance reduction)
       (d) Both (b) + (c)

Fresh Stage 3 seeds: 9001..9003 tuning, 9006..9015 blind (n=10).
"""

import concurrent.futures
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

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s2_p4a_scaling_probe import summarize


def generate_tmaze_7click_episode(M, d_in=48, n_clicks=7, seed_gen=None):
    """Standard 7-click Cue-Accumulation T-Maze: 2 orthogonal channels (Left vs Right) + Go cue, target = (#R > #L)."""
    # Fixed canonical orthogonal click vectors in R^48 (same geometry as Stage 1 ladder)
    v_L = torch.zeros(d_in); v_L[0:4] = torch.tensor([1.0, -1.0, 1.0, -1.0]) * 1.25
    v_R = torch.zeros(d_in); v_R[4:8] = torch.tensor([1.0, 1.0, -1.0, -1.0]) * 1.25
    v_go = torch.zeros(d_in); v_go[8:12] = torch.tensor([1.0, -1.0, -1.0, 1.0]) * 1.25

    T_cue = n_clicks * 2 + 2
    t_dec = T_cue + 2
    T_tot = t_dec + 1 + 3
    seq = 0.10 * torch.randn(T_tot, M, d_in, generator=seed_gen)
    clicks = torch.randint(0, 2, (n_clicks, M), generator=seed_gen)  # 0=L, 1=R
    for ci in range(n_clicks):
        t = 1 + ci * 2
        is_R = (clicks[ci] == 1).float().unsqueeze(-1)
        seq[t] += is_R * v_R.unsqueeze(0) + (1.0 - is_R) * v_L.unsqueeze(0)
    seq[t_dec] += v_go.unsqueeze(0)
    n_R = clicks.sum(dim=0)
    target = (n_R > (n_clicks // 2)).long()
    return seq, target, t_dec


def fit_ridge_heldout(X, y, l2=2.0):
    n = X.shape[0]
    ntr = n // 2
    A = torch.cat([X[:ntr], torch.ones(ntr, 1)], dim=1)
    B = torch.cat([X[ntr:], torch.ones(n - ntr, 1)], dim=1)
    ytr, yte = y[:ntr], y[ntr:]
    reg = l2 * torch.eye(A.shape[1]); reg[-1, -1] = 0.0
    w = torch.linalg.solve(A.T @ A + reg, A.T @ ytr)
    acc_tr = 100.0 * (((A @ w) > 0).float() == ytr).float().mean().item()
    acc_te = 100.0 * (((B @ w) > 0).float() == yte).float().mean().item()
    return round(acc_tr, 2), round(acc_te, 2)


@torch.no_grad()
def run_episode_custom_readout(model, seq, target, t_dec, train=True, logit_cap=1.50, critic_w=None, collect_feats=False):
    """Exact v3.1 H=1 episode with configurable logit_cap and optional local linear state critic V(e2)."""
    M, d_pyr, B, d_in = model.M, model.d_pyr, model.B, model.d_in
    B_bin = model.n_bin
    T = len(seq)
    W1_a = model.W1[:, 0]
    th_a = model.theta_v[:, 0]
    W2_a = model.W2[:, 0]
    W2m_a = model.W2_mask[:, 0]
    b2_a = model.b2[:, 0]
    b2i_a = model.b2_init[:, 0]
    e2ema_a = model.e2_ema[:, 0]
    W3_a = model.W3[:, 0]
    b3_a = model.b3[:, 0]
    B1_a = model.B1_fb[:, 0]
    B2_a = model.B2_fb[:, 0]
    Q2_a = model.Q2[:, 0]

    correct_greedy = torch.zeros(M)
    correct_stoch = torch.zeros(M)
    feat_out = None

    for t in range(T):
        x_t = seq[t]
        is_dec = (t == t_dec)
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        a_eff = 1.0 - r_eff
        a4, r4 = a_eff.unsqueeze(-1), r_eff.unsqueeze(-1)
        eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
        eff_leak_4d = eff_leak.unsqueeze(-1)

        x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
        x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
        if train:
            if (model.bg_seeded == 0).any():
                model.ema_bg_energy = x_energy.clone()
                model.bg_seeded.fill_(1)
            bg_alpha = torch.where(x_energy < model.ema_bg_energy, 0.05, 0.005) * a4
            model.ema_bg_energy = (1.0 - bg_alpha) * model.ema_bg_energy + bg_alpha * x_energy
            is_event = (x_energy > 2.2 * model.ema_bg_energy).float() * a4
            ev = (is_event > 0.5).float()
            model.event_n = model.event_n + ev
            ev_step = torch.maximum(0.01 * is_event, ev / model.event_n.clamp(min=1.0))
            model.ema_log_event = (1.0 - ev_step) * model.ema_log_event + ev_step * torch.log(x_energy)
        else:
            is_event = (x_energy > 2.2 * model.ema_bg_energy).float() * a4

        event_ref = torch.exp(model.ema_log_event)
        vex = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
        hill_gain = vex.pow(2) / (vex.pow(2) + 0.10)

        u_branch = torch.bmm(W1_a.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        occ_bin = model.m1[:, :, :B_bin]
        model.a_wta = (1.0 - 0.80 * r_eff) * model.a_wta
        g1_bin = model._compute_branch_wta(v_depol[:, :, :B_bin], occ_bin, th_a, a_eff)

        m_bin = (1.0 - g1_bin) * (eff_leak * occ_bin) + g1_bin * branch_drive[:, :, :B_bin]
        v_gr = v_depol[:, :, B_bin:]
        gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
        m_gr = torch.clamp(eff_leak * model.m1[:, :, B_bin:] + a_eff * (0.22 * gr_drive), 0.0, 1.8)
        model.m1 = torch.cat([m_bin, m_gr], dim=-1)

        if train:
            latched_bin = (g1_bin > 0.30).float()
            lca_a = model.ca_decay * model.latch_ca[:, 0] + a_eff * latched_bin.sum(dim=-1, keepdim=True)
            th_a = torch.clamp(th_a + 0.00025 * a_eff * (lca_a - model.target_latch_ca), 0.35, 2.40)
            model.latch_ca[:, 0] = lca_a
            model.theta_v[:, 0] = th_a

            x_rep = x_t.view(M, 1, 1, d_in)
            pv_div = 0.75 + x_energy / 24.0
            self_shunt = 1.0 + 0.35 * v_depol.pow(2)
            x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))
            g1_exp = g1_bin.unsqueeze(-1)
            probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_depol[:, :, :B_bin] > 0.75 * th_a).float().unsqueeze(-1)
            ret_bin = (1.0 - g1_exp) * eff_leak_4d
            w_p_bin = torch.maximum(g1_exp, probe_gate) * a4
            gr_act = (v_gr > 0.55).float().unsqueeze(-1)
            ret_gr = eff_leak_4d.expand(M, d_pyr, model.n_graded, 1)
            w_p_gr = (0.22 * (0.15 + 0.85 * gr_act)) * a4
            ret_p = torch.cat([ret_bin, ret_gr], dim=2)
            w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
            model.P_W1 = ret_p * model.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)
            hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
            model.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * model.E_hab_W1 + hab_tag
            hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
            w_hebb = torch.cat([g1_exp, 0.22 * gr_act], dim=2) * a4
            model.E_hebb_W1 = ret_p * model.E_hebb_W1 + w_hebb * hebb_tag

        if train or is_dec:
            m_clean = torch.tanh(2.5 * model.m1)
            h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, model.C_trunk.T) - 1.35))
            slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
            soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
            col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

            vb2 = torch.matmul(W2_a, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, model.d2) + b2_a
            sig2 = torch.sigmoid(2.2 * vb2)
            if train:
                a_ema = 0.015 * a_eff.squeeze(-1)
                e2ema_a = (1.0 - a_ema) * e2ema_a + a_ema * sig2
                model.e2_ema[:, 0] = e2ema_a
            sfa2_col = (sig2 - e2ema_a).view(M, d_pyr, model.units_per_col)
            e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, model.d2)
            slope2 = 2.2 * sig2 * (1.0 - sig2)

            logits_raw = torch.bmm(W3_a, e2.unsqueeze(-1)).squeeze(-1) + b3_a
            logits = logit_cap * torch.tanh(logits_raw / logit_cap) if train else logits_raw
            probs = F.softmax(logits, dim=-1)

            if is_dec and collect_feats:
                feat_out = (model.m1[0].reshape(-1).clone(), e2[0].clone())
                correct_greedy = (logits_raw.argmax(dim=-1) == target).float()
                probs_st = F.softmax(logit_cap * torch.tanh(logits_raw / logit_cap), dim=-1)
                act_st = torch.multinomial(probs_st, 1).squeeze(-1)
                correct_stoch = (act_st == target).float()

            if train:
                e3_rate = 1.2 + torch.tanh(1.5 * logits)
                rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
                sst_inh = torch.bmm(Q2_a, rs2.unsqueeze(-1)).squeeze(-1)
                if is_dec:
                    act = torch.multinomial(probs, 1).squeeze(-1)
                    correct_stoch = (act == target).float()
                    correct_greedy = (logits_raw.argmax(dim=-1) == target).float()
                    va3 = F.one_hot(act, num_classes=2).float() - probs
                    u3_td = e3_rate + 2.8 * va3
                    va2 = torch.bmm(B2_a, u3_td.unsqueeze(-1)).squeeze(-1) - sst_inh
                    d_e2 = va2 * slope2
                    d_e2_col = d_e2.view(M, d_pyr, model.units_per_col)
                    va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
                    va_dend = va_col[:, :, :model.n_tree_feats] + torch.roll(va_col[:, :, model.n_tree_feats:], shifts=1, dims=1)
                    va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)

                    reward = correct_stoch * 2.0 - 1.0
                    rb_a = model.r_bar[:, 0]
                    ds_a = model.dop_scale[:, 0]
                    if critic_w is not None:
                        # Local linear state critic V(e2) = v^T e2 + r_bar (reduces reward baseline variance!)
                        v_pred = torch.bmm(critic_w.unsqueeze(1), e2.unsqueeze(-1)).squeeze(-1).squeeze(-1) + rb_a
                        dop = reward - v_pred.clamp(-1.0, 1.0)
                        # Local LMS critic update
                        e2_n = e2.pow(2).sum(dim=-1, keepdim=True) + 1.0
                        critic_w.mul_(0.998).add_(0.08 * (dop.unsqueeze(-1) * e2) / e2_n).clamp_(-2.0, 2.0)
                    else:
                        dop = reward - rb_a
                    model.r_bar[:, 0] = 0.96 * rb_a + 0.04 * reward
                    model.dop_scale[:, 0] = 0.95 * ds_a + 0.05 * dop.abs().clamp(min=0.25)
                    model.h_ep_count[:, 0] += 1
                    warmup = (model.h_ep_count[:, 0].float() / 15.0).clamp(max=1.0)
                    dop_norm = warmup * torch.clamp(dop / ds_a, -1.5, 1.5)
                    dop_ltd = F.relu(-dop_norm)

                    d4, d3, d2 = dop_norm.view(M, 1, 1, 1), dop_norm.view(M, 1, 1), dop_norm.view(M, 1)
                    EW1 = va1_branch.unsqueeze(-1) * model.P_W1
                    dW1 = 1.80 * (d4 * torch.clamp(EW1, -1.4, 1.4)) + 0.045 * (d4 * torch.clamp(model.E_hebb_W1, -1.2, 1.2)) - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(model.E_hab_W1, -1.5, 1.5))
                    EW2 = torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * W2m_a
                    dW2 = 0.28 * (d4 * torch.clamp(EW2, -1.0, 1.0)) * W2m_a
                    EW3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))

                    W1_a = W1_a + dW1
                    W1_a = torch.clamp(W1_a * (0.92 + 0.08 * (2.0 / (W1_a.norm(dim=-1, keepdim=True) + 1e-6))), -3.5, 3.5)
                    W2_a = torch.clamp(0.9995 * W2_a + dW2, -4.5, 4.5) * W2m_a
                    b2_a = torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + 0.08 * (d2 * torch.clamp(d_e2, -1.0, 1.0)), -2.8, 2.8)
                    W3_a = torch.clamp(0.9985 * W3_a + model.w3_lr * (d3 * torch.clamp(EW3, -1.0, 1.0)), -5.0, 5.0)
                    b3_a = torch.clamp(0.997 * b3_a + 0.008 * (d2 * torch.clamp(va3, -1.0, 1.0)), -2.0, 2.0)
                    model.W1[:, 0] = W1_a; model.W2[:, 0] = W2_a; model.b2[:, 0] = b2_a; model.W3[:, 0] = W3_a; model.b3[:, 0] = b3_a
                    model.ep_count += 1
                    if model.ep_count % 20 == 0:
                        model.run_unipolar_sleep_selected(torch.zeros(M, dtype=torch.long), n_ripples=4, burst_len=128)
                else:
                    va2_t = torch.bmm(B2_a, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                    rs2_n = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ2 = torch.bmm(va2_t.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_n - model.sst_decay * Q2_a
                    Q2_a = torch.clamp(Q2_a + (0.35 * a_eff) * dQ2, -6.0, 6.0)
                    model.Q2[:, 0] = Q2_a
            else:
                if is_dec:
                    correct_greedy = (logits_raw.argmax(dim=-1) == target).float()

        if is_dec:
            model.c_sahp.fill_(1.0)

    return correct_greedy.mean().item(), correct_stoch.mean().item(), feat_out


def worker_3b(args):
    variant, logit_cap, use_critic, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 42)
    m = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
    critic_w = torch.zeros(2, m.d2) if use_critic else None

    # Train on 7-click T-Maze (2,000 eps)
    for _ in range(2000):
        seq, tgt, tdec = generate_tmaze_7click_episode(2, seed_gen=gen)
        run_episode_custom_readout(m, seq, tgt, tdec, train=True, logit_cap=logit_cap, critic_w=critic_w)

    # Collect held-out eval + probe data (240 episodes)
    g_accs, s_accs, m1_f, e2_f, ys = [], [], [], [], []
    for _ in range(240):
        seq, tgt, tdec = generate_tmaze_7click_episode(2, seed_gen=gen)
        ga, sa, f = run_episode_custom_readout(m, seq, tgt, tdec, train=False, logit_cap=logit_cap, collect_feats=True)
        g_accs.append(ga); s_accs.append(sa)
        m1_f.append(f[0]); e2_f.append(f[1]); ys.append(float(tgt[0].item()))

    X_m1, X_e2, Y = torch.stack(m1_f), torch.stack(e2_f), torch.tensor(ys)
    m1_tr, m1_te = fit_ridge_heldout(X_m1, Y, l2=2.0)
    e2_tr, e2_te = fit_ridge_heldout(X_e2, Y, l2=2.0)

    # Also verify ZERO regression on 48D 3-Event XOR (4.5x distractors) on a fresh model!
    torch.manual_seed(seed + 500)
    subs = make_random_subspaces(48, seed=seed + 500)
    m_xor = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
    cw_xor = torch.zeros(2, m_xor.d2) if use_critic else None
    for _ in range(1800):
        seq, tgt, tdec, *_ = generate_streaming_episode(2, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_custom_readout(m_xor, seq, tgt, tdec, train=True, logit_cap=logit_cap, critic_w=cw_xor)
    xor_1x = [run_episode_custom_readout(m_xor, *generate_streaming_episode(2, subs, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False)[0] for _ in range(60)]
    xor_16x = [run_episode_custom_readout(m_xor, *generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False)[0] for _ in range(40)]

    return {
        "variant": variant, "seed": seed,
        "tmaze_greedy": round(100.0 * sum(g_accs) / len(g_accs), 2),
        "tmaze_stoch": round(100.0 * sum(s_accs) / len(s_accs), 2),
        "probe_m1_train": m1_tr, "probe_m1_heldout": m1_te,
        "probe_e2_train": e2_tr, "probe_e2_heldout": e2_te,
        "xor_1x": round(100.0 * sum(xor_1x) / len(xor_1x), 2),
        "xor_16x": round(100.0 * sum(xor_16x) / len(xor_16x), 2),
    }


def main():
    seeds = list(range(9006, 9016))  # n=10 fresh Stage 3 blind seeds
    variants = [
        ("v31_base_cap1.5", 1.50, False),
        ("v31_cap4.0", 4.00, False),
        ("v31_critic_cap1.5", 1.50, True),
        ("v31_critic_cap4.0", 4.00, True),
    ]
    print("=" * 116, flush=True)
    print(f"STAGE 3B: T-MAZE READOUT AUDIT (24-CORE i9-13900K) | n={len(seeds)} FRESH SEEDS {seeds[0]}..{seeds[-1]}", flush=True)
    print("=" * 116, flush=True)
    t0 = time.time()
    jobs = [(v, cap, cr, s) for (v, cap, cr) in variants for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        rows = list(ex.map(worker_3b, jobs))

    res = {"seeds": seeds, "variants": {}}
    for v, _, _ in variants:
        vr = [r for r in rows if r["variant"] == v]
        res["variants"][v] = {
            "tmaze_greedy": summarize([r["tmaze_greedy"] for r in vr]),
            "tmaze_stoch": summarize([r["tmaze_stoch"] for r in vr]),
            "probe_m1_heldout": summarize([r["probe_m1_heldout"] for r in vr]),
            "probe_e2_heldout": summarize([r["probe_e2_heldout"] for r in vr]),
            "xor_1x": summarize([r["xor_1x"] for r in vr]),
            "xor_16x": summarize([r["xor_16x"] for r in vr]),
            "raw": vr,
        }
        s = res["variants"][v]
        print(
            f"  [{v:20s}] T-Maze greedy={s['tmaze_greedy']['mean']:5.1f}% (+/-{s['tmaze_greedy']['std']:4.1f}%) | "
            f"stoch={s['tmaze_stoch']['mean']:5.1f}% | heldout_probe(m1/e2)={s['probe_m1_heldout']['mean']:5.1f}%/{s['probe_e2_heldout']['mean']:5.1f}% | "
            f"XOR 1x/16x={s['xor_1x']['mean']:5.1f}%/{s['xor_16x']['mean']:5.1f}%",
            flush=True,
        )

    res["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "results" / "s3b_tmaze_readout_audit_blind9006.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3B T-Maze readout audit in {res['elapsed_s']}s to {out}", flush=True)


if __name__ == "__main__":
    main()
