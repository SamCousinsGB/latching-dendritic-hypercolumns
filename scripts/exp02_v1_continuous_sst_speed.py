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
    measure_subspace_energy,
)


def run_fast_continuous_sst(
    subspaces,
    mode="full",
    apical_gain=2.5,
    e_decay=0.90,
    sst_decay=0.0005,
    sleep_sst_mult=6,
    num_episodes=1500,
    M=48,
    d_in=48,
    sleep_interval=20,
    seed=2026,
    device="cpu",
):
    torch.manual_seed(seed)
    model = HierarchicalDendriticCircuit(M=M, d_in=d_in, mode="no_sleep", device=device)
    model.mode = mode
    hp = model.hp

    def fast_sleep(n_ripples=4, burst_len=256):
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_b2_rms = 0.45 / math.sqrt(model.d3)
        target_b1_rms = 2.20 / math.sqrt(model.w2_density * model.col_feat_dim)
        active_count = model.B1_mask.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1.0)

        for _ in range(n_ripples):
            # Shared spontaneous SWR burst across independent animal replicates (48x less randn overhead)
            n2 = F.relu(torch.randn(1, model.d2, R, device=device) + 0.25)
            n2_ac = n2 - n2.mean(dim=-1, keepdim=True)
            # o3_ac = W3 @ n2_ac -> cov_b2 = (n2_ac @ n2_ac^T * inv_r) @ W3^T?
            # Keep exact biological correlation form: o3 = W3 @ n2, cov = n2_ac @ o3_ac^T
            n2_exp = n2.expand(model.M, -1, -1)
            o3 = torch.bmm(model.W3, n2_exp)
            o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
            cov_b2 = torch.bmm(n2_ac.expand(model.M, -1, -1), o3_ac.transpose(-1, -2)) * inv_r
            cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            model.B2_fb.mul_(1.0 - hp["sleep_lr"]).add_(
                cov_b2 * (hp["sleep_lr"] * target_b2_rms / cov_b2_rms)
            ).clamp_(-3.0, 3.0)

            r_col = F.relu(torch.randn(1, model.d_pyr, model.col_feat_dim, R, device=device) + 0.25)
            if mode == "no_trunk":
                r_col[:, :, model.B : model.n_tree_feats, :] = 0.0
                r_col[:, :, model.n_tree_feats + model.B :, :] = 0.0
            r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
            o2 = torch.matmul(model.W2, r_col)
            o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
            cov_b1 = (torch.matmul(r_ac, o2_ac.transpose(-1, -2)) * inv_r).mul_(model.B1_mask)
            cov_b1_rms = (cov_b1.pow(2).sum(dim=(-3, -2, -1), keepdim=True) / active_count).sqrt() + 1e-6
            model.B1_fb.mul_(1.0 - hp["sleep_lr"]).add_(
                cov_b1 * (hp["sleep_lr"] * target_b1_rms / cov_b1_rms)
            ).clamp_(-3.0, 3.0).mul_(model.B1_mask)

        if mode != "no_sst":
            for _ in range(n_ripples * sleep_sst_mult):
                spont_logits = torch.randn(model.M, model.d3, device=device) * 1.1 + model.b3
                e3_s = 1.2 + torch.tanh(1.5 * spont_logits)
                rs2_s = torch.sigmoid(torch.bmm(model.M2_sst, e3_s.unsqueeze(-1)).squeeze(-1) + model.b_sst)
                va2_s = (
                    torch.bmm(model.B2_fb, e3_s.unsqueeze(-1)).squeeze(-1)
                    - torch.bmm(model.Q2, rs2_s.unsqueeze(-1)).squeeze(-1)
                )
                rs2_norm = rs2_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ2_s = torch.bmm(va2_s.unsqueeze(-1), rs2_s.unsqueeze(1)) / rs2_norm - sst_decay * model.Q2
                model.Q2.add_(0.40 * dQ2_s).clamp_(-6.0, 6.0)

    if mode != "no_sleep":
        fast_sleep(n_ripples=16, burst_len=256)

    acc_hist = []
    t0 = time.time()
    M_, d_pyr, B, d_in_ = model.M, model.d_pyr, model.B, model.d_in
    C_trunk_T = model.C_trunk.T.contiguous()

    for ep in range(num_episodes):
        seq, target, t_dec, reset_sched, _, _, _ = generate_streaming_episode(
            M_, subspaces=subspaces, d_in=d_in_, device=device
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            x_t = seq[t_idx]
            neuromod_reset = reset_sched[t_idx]

            u_branch = torch.bmm(model.W1.view(M_, d_pyr * B, d_in_), x_t.unsqueeze(-1)).view(M_, d_pyr, B)
            v_depol = F.relu(u_branch)
            branch_drive = torch.tanh(0.85 * v_depol)
            branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

            branch_occ = model.m1
            if neuromod_reset > 0.0:
                model.a_wta.mul_(0.20)
                g1 = None
            else:
                volt_exceed = F.relu(v_depol - model.theta_v)
                surprise_open = torch.sigmoid(
                    hp["gate_bias"] + hp["gate_volt_gain"] * volt_exceed - hp["gate_occ_pen"] * branch_occ
                )
                avail_score = (
                    -4.5 * branch_occ
                    + 2.60 * torch.tanh(1.10 * F.relu(v_depol - 0.65 * model.theta_v))
                    + model.cable_offset
                    - 0.75
                )
                drive = torch.sigmoid(3.5 * avail_score)
                a_wta = model.a_wta
                sg = hp["wta_self_gain"]
                ig = hp["wta_inh_gain"]
                for _ in range(7):
                    gaba_others = a_wta.sum(dim=-1, keepdim=True) - a_wta
                    net_gain = F.relu(1.0 + sg * a_wta - ig * gaba_others)
                    a_target = (drive * net_gain).clamp_(0.0, 1.0)
                    a_wta.add_(0.30 * (a_target - a_wta))
                g1 = surprise_open * a_wta

            eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * neuromod_reset)
            if g1 is None:
                model.m1.mul_(eff_leak)
            else:
                model.m1.mul_(eff_leak).mul_(1.0 - g1).add_(g1 * branch_drive)
                latched_now = (g1 > 0.30).float()
                tree_latches = latched_now.sum(dim=-1, keepdim=True)
                model.latch_ca.mul_(model.ca_decay).add_(tree_latches)
                model.theta_v.add_(hp["theta_step_lr"] * (model.latch_ca - model.target_latch_ca)).clamp_(0.35, 2.40)

            m_clean = torch.tanh(2.5 * model.m1)
            z_trunk = torch.matmul(m_clean, C_trunk_T) - hp["trunk_theta"]
            h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
            slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

            soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
            col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

            vb2 = torch.matmul(model.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M_, model.d2) + model.b2
            sig2 = torch.sigmoid(2.2 * vb2)
            if neuromod_reset == 0.0:
                model.e2_ema.mul_(0.985).add_(0.015 * sig2)
            sfa2 = sig2 - model.e2_ema
            sfa2_col = sfa2.view(M_, d_pyr, model.units_per_col)
            e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M_, model.d2)
            slope2 = 2.2 * sig2 * (1.0 - sig2)

            logits_raw = torch.bmm(model.W3, e2.unsqueeze(-1)).squeeze(-1) + model.b3
            logits = 1.50 * torch.tanh(logits_raw / 1.50)
            probs = F.softmax(logits, dim=-1)

            if is_dec:
                model.last_act = torch.multinomial(probs, 1).squeeze(-1)

            if neuromod_reset > 0.0:
                model.P_W1.mul_(eff_leak)
                model.E_hebb_W1.mul_(eff_leak)
                model.E_hab_W1.mul_(0.992 * (1.0 - 0.85 * neuromod_reset))
                model.E_W1.mul_(eff_leak)
                model.E_W2.mul_(eff_leak)
                model.E_b2.mul_(eff_leak)
            else:
                g1_exp = g1.unsqueeze(-1)
                ret_p = (1.0 - g1_exp) * eff_leak
                probe_gate = (
                    0.03
                    * (1.0 - branch_occ.unsqueeze(-1))
                    * (v_depol > 0.75 * model.theta_v).float().unsqueeze(-1)
                )
                w_p = torch.maximum(g1_exp, probe_gate)

                x_rep = x_t.view(M_, 1, 1, d_in_)
                x_energy = x_t.pow(2).sum(dim=-1).view(M_, 1, 1, 1) + 1.0
                model.ema_x_energy.mul_(0.995).add_(0.005 * x_energy)
                x_shunted = x_rep / (1.0 + x_energy / 8.0)

                model.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

                x_norm = x_t.norm(dim=-1).view(M_, 1, 1, 1).clamp(min=1e-6)
                volley_excess = F.relu(x_energy / (model.ema_x_energy + 1e-6) - 2.0)
                hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 1.0)
                model.E_hab_W1.mul_(0.992).add_((v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0)))

                free_prox_gate = (branch_occ < 0.35).float()
                v_free_prox = v_depol * free_prox_gate
                lat_inh = torch.matmul(model.L_lat, v_free_prox.unsqueeze(-1)).squeeze(-1)
                u_eff_pos = F.relu(v_depol - lat_inh)

                free_pair_mask = free_prox_gate.unsqueeze(-1) * free_prox_gate.unsqueeze(-2) * model.tril_mask
                tree_active = (v_depol.max(dim=-1, keepdim=True).values > 0.45).float().unsqueeze(-1)
                dL = tree_active * (u_eff_pos.unsqueeze(-1) * v_free_prox.unsqueeze(-2) - 0.04 * model.L_lat)
                model.L_lat.add_(hp["lat_lr"] * dL * free_pair_mask).clamp_(0.0, 2.5)

                model.E_hebb_W1.mul_(ret_p).add_(g1_exp * torch.tanh(u_eff_pos).unsqueeze(-1) * x_shunted)

                # Continuous-time top-down apical pathway + Martinotti SST cancellation
                e3_rate = 1.2 + torch.tanh(1.5 * logits)
                rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
                sst_inh = 0.0 if mode == "no_sst" else torch.bmm(model.Q2, rs2.unsqueeze(-1)).squeeze(-1)

                if is_dec:
                    one_hot = F.one_hot(model.last_act, num_classes=model.d3).float()
                    va3 = one_hot - probs
                    u3_topdown = e3_rate + va3
                    va2 = apical_gain * (torch.bmm(model.B2_fb, u3_topdown.unsqueeze(-1)).squeeze(-1) - sst_inh)
                    model.E_W3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                    model.E_b3 = va3
                else:
                    va2_tonic = torch.bmm(model.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                    va2 = apical_gain * va2_tonic
                    if mode != "no_sst":
                        rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                        dQ2 = torch.bmm(va2_tonic.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm - sst_decay * model.Q2
                        model.Q2.add_(hp["sst_lr"] * dQ2).clamp_(-6.0, 6.0)

                # Continuous-time apical credit propagation (ZERO is_decision gate!)
                d_e2 = va2 * slope2
                d_e2_col = d_e2.view(M_, d_pyr, model.units_per_col)
                va_col = torch.matmul(model.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
                va_dend = va_col[:, :, : model.n_tree_feats] + torch.roll(
                    va_col[:, :, model.n_tree_feats :], shifts=1, dims=1
                )
                va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)

                model.E_W1.mul_(e_decay).add_(va1_branch.unsqueeze(-1) * model.P_W1)
                model.E_W2.mul_(e_decay).add_(
                    torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * model.W2_mask
                )
                model.E_b2.mul_(e_decay).add_(d_e2)

            if is_dec:
                # Apply dopamine without triggering old slow sleep
                ep_acc = model.apply_dopamine(target, sleep_interval=10**9)
                if mode != "no_sleep" and (model.ep_count % sleep_interval == 0):
                    fast_sleep(n_ripples=4, burst_len=256)

        acc_hist.append(ep_acc)

    # Greedy eval on 100 fresh episodes
    eval_accs = []
    for _ in range(100):
        seq, target, t_dec, reset_sched, _, _, _ = generate_streaming_episode(
            M_, subspaces=subspaces, d_in=d_in_, device=device
        )
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=reset_sched[t_idx], is_decision=is_dec, train=False)
            if is_dec:
                eval_accs.append((model.last_act == target).float().mean().item())

    p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
    dt = time.time() - t0
    return (
        100.0 * sum(acc_hist[-100:]) / 100.0,
        100.0 * sum(eval_accs) / len(eval_accs),
        p_c + p_e,
        p_d,
        dt,
    )


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    subspaces = make_random_subspaces(d_in=48, device="cpu", seed=2026)

    print("=" * 116)
    print("EXP 02: FAST CONTINUOUS-TIME APICAL SST + BAC GAIN SWEEP (1500 eps, threads=8)")
    print("=" * 116)
    configs = [
        ("full", 1.0, 0.90),
        ("full", 2.0, 0.90),
        ("full", 2.5, 0.90),
        ("full", 3.0, 0.90),
        ("no_sst", 2.5, 0.90),
        ("no_sst", 3.0, 0.90),
    ]
    for mode, gain, dec in configs:
        tr, gr, task, dist, dt = run_fast_continuous_sst(
            subspaces=subspaces, mode=mode, apical_gain=gain, e_decay=dec, num_episodes=1500
        )
        print(
            f"  mode={mode:7s} | gain={gain:3.1f} | e_dec={dec:.2f} -> "
            f"Train: {tr:5.1f}% | Greedy: {gr:5.1f}% | Task: {task:4.1f}% | Dist: {dist:4.1f}% | {dt:5.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
