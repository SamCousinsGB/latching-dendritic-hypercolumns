import argparse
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
    generate_streaming_episode,
    make_random_subspaces,
    measure_subspace_energy,
)


def run_sst_variant(
    variant,
    subspaces,
    M=48,
    num_episodes=1500,
    d_in=48,
    sleep_interval=20,
    seed=2026,
    device="cpu",
):
    torch.manual_seed(seed)
    mode = "no_sst" if variant in ("no_sst", "cont_no_sst") else "full"
    model = HierarchicalDendriticCircuit(M=M, d_in=d_in, mode=mode, device=device)

    acc_hist = []
    diag_rows = []
    t0 = time.time()

    for ep in range(num_episodes):
        seq, target, t_dec, reset_sched, _, _, _ = generate_streaming_episode(
            model.M, subspaces=subspaces, d_in=d_in, device=device
        )
        is_log_ep = ep in (0, 100, 300, 600, 1000, num_episodes - 1)
        ep_diag = {}

        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            x_t = seq[t_idx]
            neuromod_reset = reset_sched[t_idx]

            # Run custom instrumented step to cleanly isolate SST / va2 mechanics
            M_, d_pyr, B, d_in_ = model.M, model.d_pyr, model.B, model.d_in
            hp = model.hp

            u_branch = torch.bmm(model.W1.view(M_, d_pyr * B, d_in_), x_t.unsqueeze(-1)).view(M_, d_pyr, B)
            v_depol = F.relu(u_branch)
            branch_drive = torch.tanh(0.85 * v_depol)
            pos_mask = (u_branch > 0.0).float()
            branch_slope = (0.05 + 0.95 * pos_mask) * (1.0 - branch_drive * branch_drive)

            branch_occ = model.m1
            if neuromod_reset > 0.0:
                model.a_wta = 0.20 * model.a_wta
                g1 = torch.zeros_like(model.m1)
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
                for _ in range(7):
                    gaba_others = model.a_wta.sum(dim=-1, keepdim=True) - model.a_wta
                    net_gain = F.relu(
                        1.0 + hp["wta_self_gain"] * model.a_wta - hp["wta_inh_gain"] * gaba_others
                    )
                    a_target = torch.clamp(drive * net_gain, 0.0, 1.0)
                    model.a_wta = model.a_wta + 0.30 * (a_target - model.a_wta)
                g1 = surprise_open * model.a_wta

            eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * neuromod_reset)
            model.m1 = (1.0 - g1) * (eff_leak * model.m1) + g1 * branch_drive

            latched_now = (g1 > 0.30).float()
            if neuromod_reset == 0.0:
                tree_latches = latched_now.sum(dim=-1, keepdim=True)
                model.latch_ca = model.ca_decay * model.latch_ca + tree_latches
                model.theta_v = torch.clamp(
                    model.theta_v + hp["theta_step_lr"] * (model.latch_ca - model.target_latch_ca),
                    0.35,
                    2.40,
                )

            m_clean = torch.tanh(2.5 * model.m1)
            z_trunk = torch.matmul(m_clean, model.C_trunk.T) - hp["trunk_theta"]
            h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
            slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

            soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
            col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

            vb2 = torch.matmul(model.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M_, model.d2) + model.b2
            sig2 = torch.sigmoid(2.2 * vb2)
            if neuromod_reset == 0.0:
                model.e2_ema = 0.985 * model.e2_ema + 0.015 * sig2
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
                model.P_W1 = eff_leak * model.P_W1
                model.E_hebb_W1 = eff_leak * model.E_hebb_W1
                model.E_hab_W1 = (0.992 * (1.0 - 0.85 * neuromod_reset)) * model.E_hab_W1
                if variant in ("cont_full", "cont_no_sst"):
                    model.E_W1 = eff_leak * model.E_W1
                    model.E_W2 = eff_leak * model.E_W2
                    model.E_b2 = eff_leak * model.E_b2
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
                model.ema_x_energy = 0.995 * model.ema_x_energy + 0.005 * x_energy
                x_shunted = x_rep / (1.0 + x_energy / 8.0)

                model.P_W1 = ret_p * model.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)

                x_norm = x_t.norm(dim=-1).view(M_, 1, 1, 1).clamp(min=1e-6)
                volley_excess = F.relu(x_energy / (model.ema_x_energy + 1e-6) - 2.0)
                hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 1.0)
                hab_tag = (v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
                model.E_hab_W1 = 0.992 * model.E_hab_W1 + hab_tag

                free_prox_gate = (branch_occ < 0.35).float()
                v_free_prox = v_depol * free_prox_gate
                lat_inh = torch.matmul(model.L_lat * model.tril_mask, v_free_prox.unsqueeze(-1)).squeeze(-1)
                u_eff_pos = F.relu(v_depol - lat_inh)

                free_pair_mask = free_prox_gate.unsqueeze(-1) * free_prox_gate.unsqueeze(-2) * model.tril_mask
                tree_active = (v_depol.max(dim=-1, keepdim=True).values > 0.45).float().unsqueeze(-1)
                dL = tree_active * (u_eff_pos.unsqueeze(-1) * v_free_prox.unsqueeze(-2) - 0.04 * model.L_lat)
                model.L_lat = torch.clamp(model.L_lat + hp["lat_lr"] * dL * free_pair_mask, 0.0, 2.5)

                hebb_tag = torch.tanh(u_eff_pos).unsqueeze(-1) * x_shunted
                model.E_hebb_W1 = ret_p * model.E_hebb_W1 + g1_exp * hebb_tag

                # Top-down apical pathway
                e3_b = torch.tanh(1.5 * logits)
                e3_rate = 1.2 + e3_b
                rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
                sst_inh = (
                    torch.zeros(M_, model.d2, device=device)
                    if mode == "no_sst"
                    else torch.bmm(model.Q2, rs2.unsqueeze(-1)).squeeze(-1)
                )
                b2_tonic = torch.bmm(model.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1)

                if is_dec:
                    one_hot = F.one_hot(model.last_act, num_classes=model.d3).float()
                    va3 = one_hot - probs
                    b2_err = torch.bmm(model.B2_fb, va3.unsqueeze(-1)).squeeze(-1)
                    tonic_res = b2_tonic - sst_inh

                    if variant == "exact_va3":
                        va2 = b2_err
                    elif variant == "exact_va3_2.5x":
                        va2 = 2.5 * b2_err
                    else:
                        va2 = tonic_res + b2_err

                    d_e2 = va2 * slope2
                    d_e2_col = d_e2.view(M_, d_pyr, model.units_per_col)
                    va_col = torch.matmul(model.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
                    va_dend = va_col[:, :, : model.n_tree_feats] + torch.roll(
                        va_col[:, :, model.n_tree_feats :], shifts=1, dims=1
                    )
                    va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)

                    if variant in ("cont_full", "cont_no_sst"):
                        model.E_W1 = 0.85 * model.E_W1 + va1_branch.unsqueeze(-1) * model.P_W1
                        model.E_W2 = 0.85 * model.E_W2 + (
                            torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * model.W2_mask
                        )
                        model.E_b2 = 0.85 * model.E_b2 + d_e2
                    else:
                        model.E_W1 = va1_branch.unsqueeze(-1) * model.P_W1
                        model.E_W2 = (
                            torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * model.W2_mask
                        )
                        model.E_b2 = d_e2

                    model.E_W3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                    model.E_b3 = va3

                    if is_log_ep:
                        ep_diag = {
                            "ep": ep,
                            "b2_tonic_norm": b2_tonic.norm(dim=-1).mean().item(),
                            "b2_err_norm": b2_err.norm(dim=-1).mean().item(),
                            "tonic_res_norm": tonic_res.norm(dim=-1).mean().item(),
                            "cancel_pct": 100.0
                            * (1.0 - tonic_res.norm(dim=-1).mean().item() / (b2_tonic.norm(dim=-1).mean().item() + 1e-8)),
                            "va2_norm": va2.norm(dim=-1).mean().item(),
                            "cos_va2_err": F.cosine_similarity(va2, b2_err, dim=-1).mean().item(),
                            "va1_abs": va1_branch.abs().mean().item(),
                            "E_W1_abs": model.E_W1.abs().mean().item(),
                            "E_W2_abs": model.E_W2.abs().mean().item(),
                        }
                else:
                    tonic_res = b2_tonic - sst_inh
                    if variant in ("cont_full", "cont_no_sst"):
                        # Continuous-time apical plasticity: no is_decision oracle gate!
                        d_e2 = tonic_res * slope2
                        d_e2_col = d_e2.view(M_, d_pyr, model.units_per_col)
                        va_col = torch.matmul(model.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
                        va_dend = va_col[:, :, : model.n_tree_feats] + torch.roll(
                            va_col[:, :, model.n_tree_feats :], shifts=1, dims=1
                        )
                        va1_branch = va_dend[:, :, :B] + torch.matmul(
                            va_dend[:, :, B:] * slope_trunk, model.C_trunk
                        )
                        model.E_W1 = 0.85 * model.E_W1 + va1_branch.unsqueeze(-1) * model.P_W1
                        model.E_W2 = 0.85 * model.E_W2 + (
                            torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * model.W2_mask
                        )
                        model.E_b2 = 0.85 * model.E_b2 + d_e2

                    if mode != "no_sst":
                        rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                        dQ2 = torch.bmm(tonic_res.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm - 0.002 * model.Q2
                        model.Q2 = torch.clamp(model.Q2 + hp["sst_lr"] * dQ2, -6.0, 6.0)

            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=sleep_interval)

        acc_hist.append(ep_acc)
        if is_log_ep:
            p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
            rec_acc = 100.0 * (sum(acc_hist[-80:]) / len(acc_hist[-80:]))
            ep_diag.update({"acc": rec_acc, "task": p_c + p_e, "dist": p_d})
            diag_rows.append(ep_diag)

    # Greedy eval on 100 fresh episodes
    eval_accs = []
    for _ in range(100):
        seq, target, t_dec, reset_sched, _, _, _ = generate_streaming_episode(
            model.M, subspaces=subspaces, d_in=d_in, device=device
        )
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=reset_sched[t_idx], is_decision=is_dec, train=False)
            if is_dec:
                eval_accs.append((model.last_act == target).float().mean().item())

    p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
    final_train = 100.0 * sum(acc_hist[-100:]) / 100.0
    final_greedy = 100.0 * sum(eval_accs) / len(eval_accs)
    dt = time.time() - t0
    return {
        "variant": variant,
        "train_acc": final_train,
        "greedy_acc": final_greedy,
        "task_energy": p_c + p_e,
        "dist_energy": p_d,
        "elapsed_s": dt,
        "diag": diag_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--save-json", type=str, default="results/exp01_sst_diagnosis.json")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    subspaces = make_random_subspaces(d_in=48, device="cpu", seed=2026)

    variants = [
        "full",
        "no_sst",
        "exact_va3",
        "exact_va3_2.5x",
        "cont_full",
        "cont_no_sst",
    ]
    all_res = []
    print("=" * 124)
    print(f"EXP 01: MARTINOTTI SST PARADOX DIAGNOSIS ({args.episodes} eps, threads={args.threads})")
    print("=" * 124)
    for v in variants:
        res = run_sst_variant(v, subspaces=subspaces, num_episodes=args.episodes)
        all_res.append(res)
        last = res["diag"][-1]
        print(
            f"  {v:16s} | Train: {res['train_acc']:5.1f}% | Greedy: {res['greedy_acc']:5.1f}% | "
            f"Task: {res['task_energy']:4.1f}% | Dist: {res['dist_energy']:4.1f}% | "
            f"Cancel: {last['cancel_pct']:5.1f}% | cos(va2,err): {last['cos_va2_err']:+5.2f} | "
            f"|va2|: {last['va2_norm']:4.2f} (err:{last['b2_err_norm']:4.2f}, ton:{last['b2_tonic_norm']:4.2f}) | "
            f"|EW1|: {last['E_W1_abs']:.4f} | {res['elapsed_s']:5.1f}s",
            flush=True,
        )

    out = Path(args.save_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved SST diagnosis to {out}")


if __name__ == "__main__":
    main()
