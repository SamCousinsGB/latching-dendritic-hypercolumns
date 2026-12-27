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
    measure_subspace_energy,
)


def generate_mixed_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=3,
    max_gap=6,
    ctx_amp=1.25,
    ev_amp=1.25,
    distractor_regime="4.5x",
    subspace_jitter=0.14,
    iti_len=3,
    device="cpu",
):
    """Generate episode supporting 1.0x iso-energetic, 4.5x massive, or mixed 0.7x..4.5x distractors."""
    if distractor_regime == "4.5x":
        return generate_streaming_episode(
            M, subspaces, d_in, min_gap, max_gap, ctx_amp, ev_amp, 2.65, subspace_jitter, iti_len, device
        )
    if distractor_regime == "1.0x":
        return generate_streaming_episode(
            M, subspaces, d_in, min_gap, max_gap, ctx_amp, ev_amp, 1.25, subspace_jitter, iti_len, device
        )

    # Mixed regime: each distractor randomly samples amp from [1.00 (0.64x), 1.25 (1.0x), 1.98 (2.5x), 2.65 (4.5x)]
    seq, target, t_dec, reset_sched, cue_times, _, cues = generate_streaming_episode(
        M, subspaces, d_in, min_gap, max_gap, ctx_amp, ev_amp, 0.0, subspace_jitter, iti_len, device
    )
    t0, t1, t2 = cue_times
    dist_times = []
    if t0 > 1:
        dist_times.append(int(torch.randint(0, t0, (1,)).item()))
    for start, end in [(t0 + 1, t1), (t1 + 1, t2)]:
        span = end - start
        if span >= 1:
            n_d = max(1, (span + 4) // 6)
            perm = torch.randperm(span)[:n_d] + start
            dist_times.extend(sorted(perm.tolist()))

    amp_bank = torch.tensor([1.00, 1.25, 1.98, 2.65], device=device)
    V_dist_bank = subspaces["V_dist_bank"]
    for td in dist_times:
        d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
        d_idx = torch.randint(0, V_dist_bank.shape[1], (M,), device=device)
        a_idx = torch.randint(0, len(amp_bank), (M,), device=device)
        v_d = V_dist_bank[:, d_idx].T
        amps = amp_bank[a_idx].unsqueeze(-1)
        seq[td] += d_sign.unsqueeze(-1) * v_d * amps

    return seq, target, t_dec, reset_sched, cue_times, dist_times, cues


def run_experiment(
    name,
    subspaces,
    distractor_regime="4.5x",
    endogenous_reset=True,
    hab_mode="v1_energy",
    num_episodes=1500,
    M=48,
    d_in=48,
    sleep_interval=20,
    seed=2026,
    device="cpu",
):
    torch.manual_seed(seed)
    model = HierarchicalDendriticCircuit(M=M, d_in=d_in, mode="full", device=device)
    hp = model.hp

    # Endogenous calmodulin-SK (n=4 Hill) sAHP state (zero external reset_schedule!)
    c_sahp = torch.zeros(M, 1, 1, device=device)
    # Purely local postsynaptic dendritic depolarization EMA (for local Ca2+ overload detection)
    ema_v_local = torch.full((M, model.d_pyr, 1), 0.35, device=device)
    # Local unlatched/latched basal activity trace for credit-gated LTD
    E_basal_act = torch.zeros_like(model.W1)

    M_, d_pyr, B, d_in_ = model.M, model.d_pyr, model.B, model.d_in
    C_trunk_T = model.C_trunk_T

    acc_hist = []
    t0 = time.time()

    def step_custom(x_t, ext_reset, is_dec, train=True):
        nonlocal c_sahp, ema_v_local, E_basal_act

        if endogenous_reset:
            # Smooth calmodulin-SK n=4 Hill conductance from internal post-action Ca2+ wave
            c4 = c_sahp.pow(4)
            r_reset_3d = c4 / (c4 + 0.025)
            # Decay internal sAHP trace for next timestep
            c_sahp = c_sahp * 0.62
        else:
            r_reset_3d = torch.full((M_, 1, 1), float(ext_reset), device=device)

        r_reset_2d = r_reset_3d.view(M_, 1)
        r_reset_4d = r_reset_3d.unsqueeze(-1)
        active_3d = 1.0 - r_reset_3d
        active_2d = 1.0 - r_reset_2d
        active_4d = 1.0 - r_reset_4d

        # 1. Strictly Rectified Unipolar Dendritic Depolarization
        u_branch = torch.bmm(model.W1.view(M_, d_pyr * B, d_in_), x_t.unsqueeze(-1)).view(M_, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        # 2. Unipolar NMDA Gate + Grossberg Shunting WTA ODE (smoothly shunted by SK sAHP)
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

        # 4. L2/3 Coincidence Units + SFA + Local PV Shunting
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
            # Smoothly flush traces during sAHP, accumulate during active sensory window
            g1_exp = g1.unsqueeze(-1)
            eff_leak_4d = eff_leak.unsqueeze(-1) if isinstance(eff_leak, torch.Tensor) else eff_leak
            ret_p = (1.0 - g1_exp) * eff_leak_4d
            probe_gate = (
                0.03
                * (1.0 - branch_occ.unsqueeze(-1))
                * (v_depol > 0.75 * model.theta_v).float().unsqueeze(-1)
            )
            w_p = torch.maximum(g1_exp, probe_gate) * active_4d

            x_rep = x_t.view(M_, 1, 1, d_in_)
            if hab_mode == "v1_energy":
                x_energy = x_t.pow(2).sum(dim=-1).view(M_, 1, 1, 1) + 1.0
                model.ema_x_energy.mul_(1.0 - 0.005 * active_4d).add_(0.005 * active_4d * x_energy)
                x_shunted = x_rep / (1.0 + x_energy / 8.0)
            else:
                # 100% locally normalized sensory drive (no global x_energy EMA shortcut!)
                # Local dendritic divisive shunting by branch depolarization itself:
                v_shunt = 1.0 + 0.35 * v_depol.unsqueeze(-1).pow(2)
                x_shunted = x_rep / v_shunt

            model.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

            # Habituation / Local Ca2+-overload / Credit-gated traces
            hab_leak = 0.992 * (1.0 - 0.85 * r_reset_4d)
            if hab_mode == "v1_energy":
                x_norm = x_t.norm(dim=-1).view(M_, 1, 1, 1).clamp(min=1e-6)
                volley_excess = F.relu(x_energy / (model.ema_x_energy + 1e-6) - 2.0)
                hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 1.0)
                hab_tag = (v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0)) * active_4d
                model.E_hab_W1.mul_(hab_leak).add_(hab_tag)
            elif hab_mode == "none":
                pass
            elif hab_mode in ("local_ca", "local_ca_credit"):
                # Purely local postsynaptic dendritic voltage sensor (tree-level mean depolarization)
                # ZERO access to global ||x||^2!
                v_tree_mean = v_depol.mean(dim=-1, keepdim=True)  # [M, d_pyr, 1]
                ema_v_local.mul_(1.0 - 0.005 * active_3d).add_(0.005 * active_3d * v_tree_mean)
                # Local postsynaptic Ca2+ overload: triggers when dendritic branch experiences
                # unusually high depolarization relative to tree's own running dendritic average
                # AND is NOT already a stabilized learned plateau
                v_ratio = v_tree_mean / (ema_v_local + 0.05)
                ca_excess = F.relu(v_ratio - 2.2)
                ca_hill = ca_excess.pow(2) / (ca_excess.pow(2) + 1.5)
                # Divisively normalized local presynaptic input (no global norm needed: tanh/soft-cap per synapse)
                x_local = x_rep / (1.0 + 0.5 * v_depol.unsqueeze(-1))
                hab_tag = (v_depol.unsqueeze(-1) * ca_hill.unsqueeze(-1)) * x_local * active_4d
                model.E_hab_W1.mul_(hab_leak).add_(hab_tag)

                if hab_mode == "local_ca_credit":
                    # Track ALL strongly latched/depolarized branches for credit-gated LTD
                    # (applies even to 1.0x iso-energetic distractors!)
                    act_tag = g1_exp * x_shunted * active_4d
                    E_basal_act.mul_(ret_p).add_(act_tag)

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

        # Trigger endogenous post-action SK sAHP wave AFTER decision readout/update!
        if endogenous_reset and is_dec:
            c_sahp.fill_(1.0)

    def apply_dop_custom(target):
        nonlocal E_basal_act
        if hab_mode == "local_ca_credit":
            # Add credit-gated negative-RPE LTD on latched branches before standard dopamine update
            # Wait: compute dop exactly as apply_dopamine does, then apply inside!
            correct = (model.last_act == target).float()
            reward = correct * 2.0 - 1.0
            dop = reward - model.r_bar
            dop_scale = 0.95 * model.dop_scale + 0.05 * dop.abs().clamp(min=0.25)
            warmup = min(1.0, (model.ep_count + 1) / 15.0)
            dop_norm = warmup * torch.clamp(dop / dop_scale, -1.5, 1.5)
            dop_4d = dop_norm.view(M_, 1, 1, 1)
            # Branches that latched but got non-positive apical reward alignment suffer LTD on error!
            apical_help = (dop_4d * model.E_W1).sum(dim=-1, keepdim=True)
            unprotected = torch.sigmoid(-8.0 * apical_help)  # ~1 when branch didn't help, ~0 when strongly helped
            credit_ltd = F.relu(-dop_4d) * unprotected * torch.clamp(E_basal_act, -1.2, 1.2)
            model.W1.sub_(0.12 * credit_ltd)
            E_basal_act.mul_(0.06)

        if hab_mode == "none":
            model.E_hab_W1.zero_()
        return model.apply_dopamine(target, sleep_interval=sleep_interval)

    for ep in range(num_episodes):
        seq, target, t_dec, reset_sched, _, _, _ = generate_mixed_episode(
            M_, subspaces=subspaces, d_in=d_in_, distractor_regime=distractor_regime, device=device
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            step_custom(seq[t_idx], reset_sched[t_idx], is_dec, train=True)
            if is_dec:
                ep_acc = apply_dop_custom(target)
        acc_hist.append(ep_acc)

    # Greedy eval on 100 fresh episodes (with endogenous reset if enabled!)
    eval_accs = []
    for _ in range(100):
        seq, target, t_dec, reset_sched, _, _, _ = generate_mixed_episode(
            M_, subspaces=subspaces, d_in=d_in_, distractor_regime=distractor_regime, device=device
        )
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            step_custom(seq[t_idx], reset_sched[t_idx], is_dec, train=False)
            if is_dec:
                eval_accs.append((model.last_act == target).float().mean().item())

    p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
    dt = time.time() - t0
    return {
        "name": name,
        "regime": distractor_regime,
        "endogenous_reset": endogenous_reset,
        "hab_mode": hab_mode,
        "train_acc": 100.0 * sum(acc_hist[-100:]) / 100.0,
        "greedy_acc": 100.0 * sum(eval_accs) / len(eval_accs),
        "task_energy": p_c + p_e,
        "dist_energy": p_d,
        "elapsed_s": dt,
    }


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    subspaces = make_random_subspaces(d_in=48, device="cpu", seed=2026)

    tests = [
        # 1. Endogenous SK sAHP reset sanity check on 4.5x
        ("4.5x | ext_reset  | v1_energy", "4.5x", False, "v1_energy"),
        ("4.5x | endo_sAHP  | v1_energy", "4.5x", True, "v1_energy"),
        # 2. 1.0x Iso-Energetic distractors (energy shortcut is DEAD here!)
        ("1.0x | endo_sAHP  | v1_energy", "1.0x", True, "v1_energy"),
        ("1.0x | endo_sAHP  | local_ca", "1.0x", True, "local_ca"),
        ("1.0x | endo_sAHP  | local_ca_credit", "1.0x", True, "local_ca_credit"),
        # 3. 4.5x High-Energy distractors WITHOUT energy shortcut!
        ("4.5x | endo_sAHP  | local_ca", "4.5x", True, "local_ca"),
        ("4.5x | endo_sAHP  | local_ca_credit", "4.5x", True, "local_ca_credit"),
        # 4. Mixed 0.7x..4.5x distractors WITHOUT energy shortcut!
        ("mix  | endo_sAHP  | v1_energy", "mixed", True, "v1_energy"),
        ("mix  | endo_sAHP  | local_ca_credit", "mixed", True, "local_ca_credit"),
    ]

    print("=" * 116)
    print("EXP 03: ENDOGENOUS sAHP RESET + ZERO-ENERGY-SHORTCUT LOCAL PLASTICITY (1500 eps, threads=8)")
    print("=" * 116)
    results = []
    for label, reg, endo, hab in tests:
        r = run_experiment(label, subspaces, distractor_regime=reg, endogenous_reset=endo, hab_mode=hab)
        results.append(r)
        print(
            f"  {label:38s} -> Train: {r['train_acc']:5.1f}% | Greedy: {r['greedy_acc']:5.1f}% | "
            f"Task: {r['task_energy']:4.1f}% | Dist: {r['dist_energy']:4.1f}% | {r['elapsed_s']:5.1f}s",
            flush=True,
        )

    out = Path("results/exp03_iso_and_endogenous_reset.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
