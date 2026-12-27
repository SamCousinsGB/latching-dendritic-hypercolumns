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


def run_v2_candidate(
    label,
    subspaces,
    regime="4.5x",
    brake_mode="s_pool",   # "s_pool", "s_pool_only", "max_ratio"
    brake_thresh=1.75,
    hab_lr=0.24,
    num_episodes=1500,
    seed=2026,
):
    torch.manual_seed(seed)
    model = HierarchicalDendriticCircuit(
        M=48,
        d_in=48,
        mode="full",
        hp_overrides={"hab_ltd_lr": hab_lr},
        device="cpu",
    )
    hp = model.hp
    M_, d_pyr, B, d_in_ = model.M, model.d_pyr, model.B, model.d_in
    C_trunk_T = model.C_trunk_T

    # Endogenous calmodulin-SK (n=4 Hill) sAHP reset (ZERO external reset_schedule!)
    c_sahp = torch.zeros(M_, 1, 1)
    # Purely local perisomatic volley baseline (per pyramidal tree, ZERO global ||x||^2!)
    ema_pool = torch.full((M_, d_pyr, 1), 0.18)

    acc_hist = []
    traj = []
    t0 = time.time()

    def step_v2(x_t, is_dec, train=True):
        nonlocal c_sahp, ema_pool
        c4 = c_sahp.pow(4)
        r3 = c4 / (c4 + 0.025)
        c_sahp = c_sahp * 0.62
        r2 = r3.view(M_, 1)
        r4 = r3.unsqueeze(-1)
        a3, a2, a4 = 1.0 - r3, 1.0 - r2, 1.0 - r4

        u_branch = torch.bmm(model.W1.view(M_, d_pyr * B, d_in_), x_t.unsqueeze(-1)).view(M_, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        branch_occ = model.m1
        volt_exceed = F.relu(v_depol - model.theta_v)
        surprise_open = torch.sigmoid(
            hp["gate_bias"] + hp["gate_volt_gain"] * volt_exceed - hp["gate_occ_pen"] * branch_occ - 8.0 * r3
        )
        avail_score = (
            -4.5 * branch_occ
            + 2.60 * torch.tanh(1.10 * F.relu(v_depol - 0.65 * model.theta_v))
            + model.cable_offset
            - 0.75
        )
        drive = torch.sigmoid(3.5 * avail_score) * a3
        a_wta = model.a_wta
        a_wta.mul_(1.0 - 0.80 * r3)
        sg, ig = hp["wta_self_gain"], hp["wta_inh_gain"]
        for _ in range(7):
            gaba_others = a_wta.sum(dim=-1, keepdim=True) - a_wta
            net_gain = F.relu(1.0 + sg * a_wta - ig * gaba_others)
            a_wta.add_(0.30 * ((drive * net_gain).clamp_(0.0, 1.0) - a_wta))
        g1 = surprise_open * a_wta * a3

        eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * r3)
        model.m1.mul_(eff_leak).mul_(1.0 - g1).add_(g1 * branch_drive)
        latched_now = (g1 > 0.30).float()

        if train:
            model.latch_ca.mul_(1.0 - (1.0 - model.ca_decay) * a3).add_(latched_now.sum(dim=-1, keepdim=True) * a3)
            model.theta_v.add_(hp["theta_step_lr"] * a3 * (model.latch_ca - model.target_latch_ca)).clamp_(0.35, 2.40)

        m_clean = torch.tanh(2.5 * model.m1)
        h_trunk = torch.sigmoid(hp["trunk_beta"] * (torch.matmul(m_clean, C_trunk_T) - hp["trunk_theta"]))
        slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

        vb2 = torch.matmul(model.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M_, model.d2) + model.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        if train:
            ema_step = 0.015 * a2
            model.e2_ema.mul_(1.0 - ema_step).add_(ema_step * sig2)
        sfa2 = (sig2 - model.e2_ema).view(M_, d_pyr, model.units_per_col)
        e2 = (sfa2 - sfa2.mean(dim=-1, keepdim=True)).reshape(M_, model.d2)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        logits_raw = torch.bmm(model.W3, e2.unsqueeze(-1)).squeeze(-1) + model.b3
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)
        if is_dec:
            model.last_act = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)

        if train:
            g1_exp = g1.unsqueeze(-1)
            ret_p = (1.0 - g1_exp) * eff_leak.unsqueeze(-1)
            probe_gate = (
                0.03 * (1.0 - branch_occ.unsqueeze(-1)) * (v_depol > 0.75 * model.theta_v).float().unsqueeze(-1)
            )
            w_p = torch.maximum(g1_exp, probe_gate) * a4

            x_rep = x_t.view(M_, 1, 1, d_in_)
            # Local dendritic divisive self-shunting (unlocked 96.4% on 1.0x iso-energetic!)
            # Plus smooth per-synapse saturation so massive 4.5x inputs cannot blow up P_W1
            v_shunt = 1.0 + 0.35 * v_depol.unsqueeze(-1).pow(2)
            x_shunted = x_rep / v_shunt
            model.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

            # Purely local perisomatic saturating multi-branch volley detector (ZERO global ||x||^2!)
            # Sharply tuned learned cue excites ~1 branch -> low s_pool (protected!)
            # Broad unselective high-energy distractor blasts ~4 branches -> high s_pool (habituated!)
            hab_leak = 0.992 * (1.0 - 0.85 * r4)
            s_pool = branch_drive.mean(dim=-1, keepdim=True)  # [M, d_pyr, 1] in [0, 1]
            ema_pool.mul_(1.0 - 0.005 * a3).add_(0.005 * a3 * s_pool)

            if brake_mode == "s_pool":
                # Purely local: no global x_norm either! Use branch-local soft-normalized x_loc
                excess = F.relu(s_pool / (ema_pool + 0.04) - brake_thresh)
                hill = excess.pow(2) / (excess.pow(2) + 0.5)
                x_loc = x_rep / (1.0 + 0.65 * v_depol.unsqueeze(-1))
                hab_tag = (v_depol.unsqueeze(-1) * hill.unsqueeze(-1)) * x_loc * a4
            elif brake_mode == "s_pool_abs":
                # Absolute multi-branch coincidence surge (>0.34 mean tanh drive across 8 branches = ~3+ branches blasting!)
                excess = F.relu(s_pool - brake_thresh)
                hill = excess.pow(2) / (excess.pow(2) + 0.015)
                x_loc = x_rep / (1.0 + 0.65 * v_depol.unsqueeze(-1))
                hab_tag = (v_depol.unsqueeze(-1) * hill.unsqueeze(-1)) * x_loc * a4
            else:
                raise ValueError(brake_mode)

            model.E_hab_W1.mul_(hab_leak).add_(hab_tag)

            free_prox_gate = (branch_occ < 0.35).float() * a3
            v_free_prox = v_depol * free_prox_gate
            u_eff_pos = F.relu(v_depol - torch.matmul(model.L_lat, v_free_prox.unsqueeze(-1)).squeeze(-1))
            free_pair_mask = free_prox_gate.unsqueeze(-1) * free_prox_gate.unsqueeze(-2) * model.tril_mask
            tree_active = (v_depol.max(dim=-1, keepdim=True).values > 0.45).float().unsqueeze(-1)
            dL = tree_active * (u_eff_pos.unsqueeze(-1) * v_free_prox.unsqueeze(-2) - 0.04 * model.L_lat)
            model.L_lat.add_(hp["lat_lr"] * dL * free_pair_mask).clamp_(0.0, 2.5)
            model.E_hebb_W1.mul_(ret_p).add_(g1_exp * torch.tanh(u_eff_pos).unsqueeze(-1) * x_shunted * a4)

            e3_rate = 1.2 + torch.tanh(1.5 * logits)
            rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
            sst_inh = torch.bmm(model.Q2, rs2.unsqueeze(-1)).squeeze(-1)
            e_decay_4d = hp["e_decay"] * (1.0 - 0.85 * r4)
            e_decay_2d = hp["e_decay"] * (1.0 - 0.85 * r2)
            if is_dec:
                va3 = F.one_hot(model.last_act, num_classes=model.d3).float() - probs
                va2 = hp["apical_gain"] * (torch.bmm(model.B2_fb, (e3_rate + va3).unsqueeze(-1)).squeeze(-1) - sst_inh)
                model.E_W3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                model.E_b3 = va3
            else:
                va2_tonic = torch.bmm(model.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                va2 = hp["apical_gain"] * va2_tonic
                rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ2 = torch.bmm(va2_tonic.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm - hp["sst_decay"] * model.Q2
                model.Q2.add_(hp["sst_lr"] * a2.unsqueeze(-1) * dQ2).clamp_(-6.0, 6.0)

            d_e2 = va2 * slope2 * a2
            d_e2_col = d_e2.view(M_, d_pyr, model.units_per_col)
            va_col = torch.matmul(model.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
            va_dend = va_col[:, :, : model.n_tree_feats] + torch.roll(va_col[:, :, model.n_tree_feats :], shifts=1, dims=1)
            va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)
            model.E_W1.mul_(e_decay_4d).add_(va1_branch.unsqueeze(-1) * model.P_W1)
            model.E_W2.mul_(e_decay_4d).add_(torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * model.W2_mask)
            model.E_b2.mul_(e_decay_2d).add_(d_e2)

        if is_dec:
            c_sahp.fill_(1.0)

    for ep in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = generate_mixed_episode(M_, subspaces, 48, distractor_regime=regime)
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            step_v2(seq[t_idx], is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=20)
        acc_hist.append(ep_acc)
        if ep in (250, 500, 1000, num_episodes - 1):
            p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
            rec = 100.0 * sum(acc_hist[-80:]) / len(acc_hist[-80:])
            traj.append(f"E{ep}:{rec:.0f}%({p_c+p_e:.0f}/{p_d:.0f})")

    eval_accs = []
    for _ in range(100):
        seq, target, t_dec, _, _, _, _ = generate_mixed_episode(M_, subspaces, 48, distractor_regime=regime)
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            step_v2(seq[t_idx], is_dec, train=False)
            if is_dec:
                eval_accs.append((model.last_act == target).float().mean().item())
    p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
    dt = time.time() - t0
    tr = 100.0 * sum(acc_hist[-100:]) / 100.0
    gr = 100.0 * sum(eval_accs) / 100.0
    print(
        f"  {label:30s} | Tr:{tr:5.1f}% | Gr:{gr:5.1f}% | "
        f"T:{p_c+p_e:4.1f}% D:{p_d:4.1f}% | {dt:4.1f}s | {' -> '.join(traj)}",
        flush=True,
    )
    return {
        "label": label, "regime": regime, "brake_mode": brake_mode, "brake_thresh": brake_thresh,
        "train_acc": tr, "greedy_acc": gr, "task_energy": p_c + p_e, "dist_energy": p_d, "elapsed_s": dt,
    }


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    subs = make_random_subspaces(48, "cpu", 2026)

    print("=" * 124)
    print("EXP 06: UNIFIED v2 LOCAL PERISOMATIC VOLLEY BRAKE + SELF-SHUNTING + ENDOGENOUS sAHP (ZERO Global ||x||^2!)")
    print("=" * 124)
    tests = [
        # Candidate A: Relative perisomatic volley surge s_pool / ema_pool > 1.75
        ("1.0x | s_pool rel>1.75", "1.0x", "s_pool", 1.75, 0.24),
        ("4.5x | s_pool rel>1.75", "4.5x", "s_pool", 1.75, 0.24),
        ("mix  | s_pool rel>1.75", "mixed", "s_pool", 1.75, 0.24),
        # Candidate B: Absolute perisomatic multi-branch coincidence surge s_pool > 0.30
        ("1.0x | s_pool abs>0.30", "1.0x", "s_pool_abs", 0.30, 0.28),
        ("4.5x | s_pool abs>0.30", "4.5x", "s_pool_abs", 0.30, 0.28),
        ("mix  | s_pool abs>0.30", "mixed", "s_pool_abs", 0.30, 0.28),
    ]
    res = [run_v2_candidate(lbl, subs, reg, bm, bt, hlr) for lbl, reg, bm, bt, hlr in tests]
    out = Path("results/exp06_unify_v2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
