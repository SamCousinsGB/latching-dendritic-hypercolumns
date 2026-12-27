import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    make_random_subspaces,
    measure_subspace_energy,
)
from exp03_iso_and_endogenous_reset import generate_mixed_episode


def run_calcineurin_trial(
    label,
    subspaces,
    distractor_regime="1.0x",
    calc_mode="quad",
    hab_lr=0.12,
    hab_thresh=0.65,
    apical_lr=1.80,
    num_episodes=1500,
    M=48,
    d_in=48,
    sleep_interval=20,
    seed=2026,
    device="cpu",
):
    torch.manual_seed(seed)
    model = HierarchicalDendriticCircuit(
        M=M,
        d_in=d_in,
        mode="full",
        hp_overrides={"hab_ltd_lr": hab_lr, "apical_lr": apical_lr},
        device=device,
    )
    hp = model.hp

    # Endogenous calmodulin-SK (n=4 Hill) sAHP state (ZERO external reset_schedule!)
    c_sahp = torch.zeros(M, 1, 1, device=device)

    M_, d_pyr, B, d_in_ = model.M, model.d_pyr, model.B, model.d_in
    C_trunk_T = model.C_trunk_T
    acc_hist = []
    traj = []
    t0 = time.time()

    def step_endo(x_t, is_dec, train=True):
        nonlocal c_sahp

        c4 = c_sahp.pow(4)
        r_reset_3d = c4 / (c4 + 0.025)
        c_sahp = c_sahp * 0.62

        r_reset_2d = r_reset_3d.view(M_, 1)
        r_reset_4d = r_reset_3d.unsqueeze(-1)
        active_3d = 1.0 - r_reset_3d
        active_2d = 1.0 - r_reset_2d
        active_4d = 1.0 - r_reset_4d

        # 1. Unipolar Dendritic Depolarization
        u_branch = torch.bmm(model.W1.view(M_, d_pyr * B, d_in_), x_t.unsqueeze(-1)).view(M_, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        # 2. Unipolar NMDA Gate + Grossberg Shunting WTA ODE
        branch_occ = model.m1
        volt_exceed = F.relu(v_depol - model.theta_v)
        surprise_open = torch.sigmoid(
            hp["gate_bias"]
            + hp["gate_volt_gain"] * volt_exceed
            - hp["gate_occ_pen"] * branch_occ
            - 8.0 * r_reset_3d
        )
        avail_score = (
            -4.5 * branch_occ
            + 2.60 * torch.tanh(1.10 * F.relu(v_depol - 0.65 * model.theta_v))
            + model.cable_offset
            - 0.75
        )
        drive = torch.sigmoid(3.5 * avail_score) * active_3d
        a_wta = model.a_wta
        a_wta.mul_(1.0 - 0.80 * r_reset_3d)
        sg, ig = hp["wta_self_gain"], hp["wta_inh_gain"]
        for _ in range(7):
            gaba_others = a_wta.sum(dim=-1, keepdim=True) - a_wta
            net_gain = F.relu(1.0 + sg * a_wta - ig * gaba_others)
            a_target = (drive * net_gain).clamp_(0.0, 1.0)
            a_wta.add_(0.30 * (a_target - a_wta))
        g1 = surprise_open * a_wta * active_3d

        eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * r_reset_3d)
        model.m1.mul_(eff_leak).mul_(1.0 - g1).add_(g1 * branch_drive)
        latched_now = (g1 > 0.30).float()

        if train:
            tree_latches = latched_now.sum(dim=-1, keepdim=True)
            model.latch_ca.mul_(1.0 - (1.0 - model.ca_decay) * active_3d).add_(tree_latches * active_3d)
            model.theta_v.add_(
                hp["theta_step_lr"] * active_3d * (model.latch_ca - model.target_latch_ca)
            ).clamp_(0.35, 2.40)

        # 3. Oblique Ca2+ Coincidence Trunks
        m_clean = torch.tanh(2.5 * model.m1)
        z_trunk = torch.matmul(m_clean, C_trunk_T) - hp["trunk_theta"]
        h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
        slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

        # 4. L2/3 Coincidence Readout
        vb2 = torch.matmul(model.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M_, model.d2) + model.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        if train:
            ema_step = 0.015 * active_2d
            model.e2_ema.mul_(1.0 - ema_step).add_(ema_step * sig2)
        sfa2 = sig2 - model.e2_ema
        sfa2_col = sfa2.view(M_, d_pyr, model.units_per_col)
        e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M_, model.d2)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        logits_raw = torch.bmm(model.W3, e2.unsqueeze(-1)).squeeze(-1) + model.b3
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        if is_dec:
            model.last_act = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)

        if train:
            g1_exp = g1.unsqueeze(-1)
            eff_leak_4d = eff_leak.unsqueeze(-1)
            ret_p = (1.0 - g1_exp) * eff_leak_4d
            probe_gate = (
                0.03
                * (1.0 - branch_occ.unsqueeze(-1))
                * (v_depol > 0.75 * model.theta_v).float().unsqueeze(-1)
            )
            w_p = torch.maximum(g1_exp, probe_gate) * active_4d

            # Canonical L4 PV divisive input normalization (Carandini & Heeger 2012)
            # NO energy-ratio shortcut: normalizes all inputs smoothly
            x_rep = x_t.view(M_, 1, 1, d_in_)
            x_energy = x_t.pow(2).sum(dim=-1).view(M_, 1, 1, 1) + 1.0
            x_norm = x_t.norm(dim=-1).view(M_, 1, 1, 1).clamp(min=1e-6)
            x_shunted = x_rep / (1.0 + x_energy / 10.0)
            x_unit = x_rep / (x_norm + 1.0)

            model.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

            # Purely Postsynaptic Calcineurin (PP2B) Habituation LTD
            # Zero global x_energy / ema_x_energy threshold!
            # Depends ONLY on each branch's own suprathreshold depolarization v_exc
            hab_leak = 0.992 * (1.0 - 0.85 * r_reset_4d)
            v_exc = F.relu(v_depol - hab_thresh * model.theta_v)
            if calc_mode == "linear":
                ca_drive = v_exc
            elif calc_mode == "quad":
                # Cooperative Ca2+-calcineurin: gentle on 1.0x, strong on 4.5x
                ca_drive = v_exc * (0.35 + v_exc)
            elif calc_mode == "quad_rel":
                # Normalized to local branch threshold theta_v (scale-invariant across learning!)
                v_rel = v_exc / (model.theta_v + 0.10)
                ca_drive = v_exc * (0.35 + 0.80 * v_rel)
            elif calc_mode == "quad_free":
                # Slightly softer on already-latched plateaus to spare learned cues even further
                v_rel = v_exc / (model.theta_v + 0.10)
                ca_drive = v_exc * (0.35 + 0.80 * v_rel) * (1.0 - 0.50 * branch_occ)
            else:
                raise ValueError(calc_mode)

            model.E_hab_W1.mul_(hab_leak).add_(ca_drive.unsqueeze(-1) * x_unit * active_4d)

            # Lateral decorrelation + Hebbian latch trace
            free_prox_gate = (branch_occ < 0.35).float() * active_3d
            v_free_prox = v_depol * free_prox_gate
            lat_inh = torch.matmul(model.L_lat, v_free_prox.unsqueeze(-1)).squeeze(-1)
            u_eff_pos = F.relu(v_depol - lat_inh)

            free_pair_mask = free_prox_gate.unsqueeze(-1) * free_prox_gate.unsqueeze(-2) * model.tril_mask
            tree_active = (v_depol.max(dim=-1, keepdim=True).values > 0.45).float().unsqueeze(-1)
            dL = tree_active * (u_eff_pos.unsqueeze(-1) * v_free_prox.unsqueeze(-2) - 0.04 * model.L_lat)
            model.L_lat.add_(hp["lat_lr"] * dL * free_pair_mask).clamp_(0.0, 2.5)

            model.E_hebb_W1.mul_(ret_p).add_(
                g1_exp * torch.tanh(u_eff_pos).unsqueeze(-1) * x_shunted * active_4d
            )

            # Continuous-time Martinotti SST + Apical BAC Credit Propagation
            e3_rate = 1.2 + torch.tanh(1.5 * logits)
            rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
            sst_inh = torch.bmm(model.Q2, rs2.unsqueeze(-1)).squeeze(-1)

            apical_gain = hp["apical_gain"]
            e_decay_4d = hp["e_decay"] * (1.0 - 0.85 * r_reset_4d)
            e_decay_2d = hp["e_decay"] * (1.0 - 0.85 * r_reset_2d)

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
                rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ2 = (
                    torch.bmm(va2_tonic.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm
                    - hp["sst_decay"] * model.Q2
                )
                model.Q2.add_(hp["sst_lr"] * active_2d.unsqueeze(-1) * dQ2).clamp_(-6.0, 6.0)

            d_e2 = va2 * slope2 * active_2d
            d_e2_col = d_e2.view(M_, d_pyr, model.units_per_col)
            va_col = torch.matmul(model.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
            va_dend = va_col[:, :, : model.n_tree_feats] + torch.roll(
                va_col[:, :, model.n_tree_feats :], shifts=1, dims=1
            )
            va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)

            model.E_W1.mul_(e_decay_4d).add_(va1_branch.unsqueeze(-1) * model.P_W1)
            model.E_W2.mul_(e_decay_4d).add_(
                torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * model.W2_mask
            )
            model.E_b2.mul_(e_decay_2d).add_(d_e2)

        if is_dec:
            c_sahp.fill_(1.0)

    for ep in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = generate_mixed_episode(
            M_, subspaces=subspaces, d_in=d_in_, distractor_regime=distractor_regime, device=device
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            step_endo(seq[t_idx], is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=sleep_interval)
        acc_hist.append(ep_acc)
        if ep in (250, 500, 1000, num_episodes - 1):
            p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
            rec = 100.0 * sum(acc_hist[-80:]) / len(acc_hist[-80:])
            traj.append((ep, round(rec, 1), round(p_c + p_e, 1), round(p_d, 1), round(model.theta_v.mean().item(), 2)))

    eval_accs = []
    for _ in range(100):
        seq, target, t_dec, _, _, _, _ = generate_mixed_episode(
            M_, subspaces=subspaces, d_in=d_in_, distractor_regime=distractor_regime, device=device
        )
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            step_endo(seq[t_idx], is_dec, train=False)
            if is_dec:
                eval_accs.append((model.last_act == target).float().mean().item())

    p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
    dt = time.time() - t0
    return {
        "label": label,
        "regime": distractor_regime,
        "calc_mode": calc_mode,
        "hab_lr": hab_lr,
        "train_acc": 100.0 * sum(acc_hist[-100:]) / 100.0,
        "greedy_acc": 100.0 * sum(eval_accs) / len(eval_accs),
        "task_energy": p_c + p_e,
        "dist_energy": p_d,
        "traj": traj,
        "elapsed_s": dt,
    }


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    subspaces = make_random_subspaces(d_in=48, device="cpu", seed=2026)

    tests = [
        # Test quad_rel across 1.0x, 4.5x, and mixed (ZERO energy shortcut + ZERO external reset!)
        ("1.0x | quad_rel lr=0.10", "1.0x", "quad_rel", 0.10),
        ("4.5x | quad_rel lr=0.10", "4.5x", "quad_rel", 0.10),
        ("mix  | quad_rel lr=0.10", "mixed", "quad_rel", 0.10),
        ("1.0x | quad_rel lr=0.16", "1.0x", "quad_rel", 0.16),
        ("4.5x | quad_rel lr=0.16", "4.5x", "quad_rel", 0.16),
        ("mix  | quad_rel lr=0.16", "mixed", "quad_rel", 0.16),
        ("1.0x | quad_free lr=0.16", "1.0x", "quad_free", 0.16),
        ("4.5x | quad_free lr=0.16", "4.5x", "quad_free", 0.16),
    ]

    print("=" * 124)
    print("EXP 04: UNIVERSAL POSTSYNAPTIC CALCINEURIN HAB-LTD + ENDOGENOUS sAHP (ZERO Energy Shortcut, ZERO Ext Reset)")
    print("=" * 124)
    results = []
    for label, reg, cmode, hlr in tests:
        r = run_calcineurin_trial(label, subspaces, distractor_regime=reg, calc_mode=cmode, hab_lr=hlr)
        results.append(r)
        tr_str = " -> ".join(f"E{e}:{a:.0f}%({tk:.0f}/{ds:.0f})" for e, a, tk, ds, _ in r["traj"])
        print(
            f"  {label:25s} | Train:{r['train_acc']:5.1f}% | Greedy:{r['greedy_acc']:5.1f}% | "
            f"Task:{r['task_energy']:4.1f}% | Dist:{r['dist_energy']:4.1f}% | {r['elapsed_s']:4.1f}s | {tr_str}",
            flush=True,
        )

    out = Path("results/exp04_calcineurin_universal_hab.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
