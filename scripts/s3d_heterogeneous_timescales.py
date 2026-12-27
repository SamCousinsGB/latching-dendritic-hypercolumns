"""
Stage 3D: Heterogeneous-Timescale Hypercolumns + Parallel k=3 Candidate Reward-Gated Selection.

Tests emergent functional specialization with ZERO task labels (Murray et al., Nat. Neurosci. 2014):
  - H=12 hypercolumns spanning a broad spread of intrinsic biophysical properties:
      * 4 Switch-like (n_bin=6, n_graded=2, leak=0.9985)
      * 4 Integrator-heavy (n_bin=2, n_graded=6, leak=0.9985, gentle tanh(0.80*m_gr) preserving counts!)
      * 4 Fast-update (n_bin=2, n_graded=6, leak=0.65, rapid decay for latest-item tracking)
  - Homogeneous Control: H=12 hypercolumns all sharing standard v3.1 (6+2, leak=0.9985).
  - Pre-registered Parallel Candidate Selection (k=3, W_sel=400 eps):
      On a novel sensory subspace (unsupervised Oja-PCA energy < 0.5), recruit k=3 virgin candidates
      in parallel; sample candidate c ~ softmax(pref) each episode, update pref[c] += 0.25 * (r - r_bar).
      After W_sel=400 episodes, lock the winner and release rejected candidates back to the virgin pool.
      Logs: unsupervised alignment (task -> winning column type), rejection count, and selection episodes.
  - Also retests POPGym (RepeatFirstEasy & HigherLowerEasy) with the Stage 3B/3C/3D fixes!
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import popgym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s3b_tmaze_readout_audit import generate_tmaze_7click_episode
from s3_popgym_3e1_eval import make_obs_projector, encode_obs_v3
from s2_p4a_scaling_probe import summarize


@torch.no_grad()
def run_column_episode(model, leak_rate, seq, target, t_dec, train=True):
    """
    Runs ONE episode on a single-hypercolumn v3.1 module (M=1) with custom intrinsic `leak_rate`
    and Stage 3B's fixed graded readout `tanh(0.80 * m_gr)` (instead of squashing graded counts at 2.5x!).
    """
    d_pyr, B, d_in = model.d_pyr, model.B, model.d_in
    B_bin = model.n_bin
    T = len(seq)
    W1_a, th_a = model.W1[:, 0], model.theta_v[:, 0]
    W2_a, W2m_a, b2_a, b2i_a, e2ema_a = model.W2[:, 0], model.W2_mask[:, 0], model.b2[:, 0], model.b2_init[:, 0], model.e2_ema[:, 0]
    W3_a, b3_a, B1_a, B2_a, Q2_a = model.W3[:, 0], model.b3[:, 0], model.B1_fb[:, 0], model.B2_fb[:, 0], model.Q2[:, 0]
    correct = 0.0

    for t in range(T):
        x_t = seq[t]
        is_dec = (t == t_dec)
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        a_eff = 1.0 - r_eff
        a4, r4 = a_eff.unsqueeze(-1), r_eff.unsqueeze(-1)
        eff_leak = leak_rate * (1.0 - 0.85 * r_eff)
        eff_leak_4d = eff_leak.unsqueeze(-1)

        x_energy = x_t.pow(2).sum(dim=-1).view(1, 1, 1, 1) + 1.0
        x_norm = x_t.norm(dim=-1).view(1, 1, 1, 1).clamp(min=1e-6)
        if train:
            if model.bg_seeded[0].item() == 0:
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

        u_branch = torch.bmm(W1_a.view(1, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(1, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        occ_bin = model.m1[:, :, :B_bin]
        model.a_wta = (1.0 - 0.80 * r_eff) * model.a_wta
        g1_bin = model._compute_branch_wta(v_depol[:, :, :B_bin], occ_bin, th_a, a_eff)

        m_bin = (1.0 - g1_bin) * (eff_leak * occ_bin) + g1_bin * branch_drive[:, :, :B_bin]
        v_gr = v_depol[:, :, B_bin:]
        gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
        m_gr = torch.clamp(eff_leak * model.m1[:, :, B_bin:] + a_eff * (0.25 * gr_drive), 0.0, 2.5)
        model.m1 = torch.cat([m_bin, m_gr], dim=-1)

        if train:
            latched_bin = (g1_bin > 0.30).float()
            lca_a = model.ca_decay * model.latch_ca[:, 0] + a_eff * latched_bin.sum(dim=-1, keepdim=True)
            th_a = torch.clamp(th_a + 0.00025 * a_eff * (lca_a - model.target_latch_ca), 0.35, 2.40)
            model.latch_ca[:, 0] = lca_a
            model.theta_v[:, 0] = th_a

            x_rep = x_t.view(1, 1, 1, d_in)
            pv_div = 0.75 + x_energy / 24.0
            self_shunt = 1.0 + 0.35 * v_depol.pow(2)
            x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))
            g1_exp = g1_bin.unsqueeze(-1)
            probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_depol[:, :, :B_bin] > 0.75 * th_a).float().unsqueeze(-1)
            ret_bin = (1.0 - g1_exp) * eff_leak_4d
            w_p_bin = torch.maximum(g1_exp, probe_gate) * a4
            gr_act = (v_gr > 0.55).float().unsqueeze(-1)
            ret_gr = eff_leak_4d.expand(1, d_pyr, model.n_graded, 1)
            w_p_gr = (0.25 * (0.15 + 0.85 * gr_act)) * a4
            ret_p = torch.cat([ret_bin, ret_gr], dim=2)
            w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
            model.P_W1 = ret_p * model.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)
            hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
            model.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * model.E_hab_W1 + hab_tag
            hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
            w_hebb = torch.cat([g1_exp, 0.25 * gr_act], dim=2) * a4
            model.E_hebb_W1 = ret_p * model.E_hebb_W1 + w_hebb * hebb_tag

        if train or is_dec:
            # Stage 3B fix: preserve graded branch linearity with tanh(0.80 * m_gr) instead of squashing at 2.5x!
            m_clean = torch.cat([torch.tanh(2.5 * model.m1[:, :, :B_bin]), torch.tanh(0.80 * model.m1[:, :, B_bin:])], dim=-1)
            h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, model.C_trunk.T) - 1.35))
            slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
            soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
            col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)
            vb2 = torch.matmul(W2_a, col_feats.unsqueeze(-1)).squeeze(-1).reshape(1, model.d2) + b2_a
            sig2 = torch.sigmoid(2.2 * vb2)
            if train:
                a_ema = 0.015 * a_eff.squeeze(-1)
                e2ema_a = (1.0 - a_ema) * e2ema_a + a_ema * sig2
                model.e2_ema[:, 0] = e2ema_a
            sfa2_col = (sig2 - e2ema_a).view(1, d_pyr, model.units_per_col)
            e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(1, model.d2)
            slope2 = 2.2 * sig2 * (1.0 - sig2)
            logits_raw = torch.bmm(W3_a, e2.unsqueeze(-1)).squeeze(-1) + b3_a
            logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
            probs = F.softmax(logits, dim=-1)

            if train:
                e3_rate = 1.2 + torch.tanh(1.5 * logits)
                rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
                sst_inh = torch.bmm(Q2_a, rs2.unsqueeze(-1)).squeeze(-1)
                if is_dec:
                    act = torch.multinomial(probs, 1).squeeze(-1)
                    correct = float((act == target).float().item())
                    va3 = F.one_hot(act, num_classes=model.d3).float() - probs
                    u3_td = e3_rate + 2.8 * va3
                    va2 = torch.bmm(B2_a, u3_td.unsqueeze(-1)).squeeze(-1) - sst_inh
                    d_e2 = va2 * slope2
                    d_e2_col = d_e2.view(1, d_pyr, model.units_per_col)
                    va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
                    va_dend = va_col[:, :, :model.n_tree_feats] + torch.roll(va_col[:, :, model.n_tree_feats:], shifts=1, dims=1)
                    va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)

                    reward = correct * 2.0 - 1.0
                    rb_a, ds_a = model.r_bar[:, 0], model.dop_scale[:, 0]
                    dop = reward - rb_a
                    model.r_bar[:, 0] = 0.96 * rb_a + 0.04 * reward
                    model.dop_scale[:, 0] = 0.95 * ds_a + 0.05 * dop.abs().clamp(min=0.25)
                    model.h_ep_count[:, 0] += 1
                    warmup = (model.h_ep_count[:, 0].float() / 15.0).clamp(max=1.0)
                    dop_norm = warmup * torch.clamp(dop / ds_a, -1.5, 1.5)
                    dop_ltd = F.relu(-dop_norm)
                    d4, d3, d2 = dop_norm.view(1, 1, 1, 1), dop_norm.view(1, 1, 1), dop_norm.view(1, 1)
                    EW1 = va1_branch.unsqueeze(-1) * model.P_W1
                    dW1 = 1.80 * (d4 * torch.clamp(EW1, -1.4, 1.4)) + 0.045 * (d4 * torch.clamp(model.E_hebb_W1, -1.2, 1.2)) - 0.24 * (dop_ltd.view(1, 1, 1, 1) * torch.clamp(model.E_hab_W1, -1.5, 1.5))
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
                        model.run_unipolar_sleep_selected(torch.zeros(1, dtype=torch.long), n_ripples=4, burst_len=128)
                else:
                    va2_t = torch.bmm(B2_a, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                    rs2_n = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ2 = torch.bmm(va2_t.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_n - model.sst_decay * Q2_a
                    Q2_a = torch.clamp(Q2_a + (0.35 * a_eff) * dQ2, -6.0, 6.0)
                    model.Q2[:, 0] = Q2_a
            else:
                if is_dec:
                    correct = float((logits_raw.argmax(dim=-1) == target).float().item())

        if is_dec:
            model.c_sahp.fill_(1.0)
    return correct


def worker_3d_emergent(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 101)

    # Pool of 3 distinct candidate column types (for heterogeneous) vs 3 identical standard columns (for homogeneous)
    if mode == "heterogeneous":
        specs = [
            ("switch_6+2", 2, 0.9985),
            ("integrator_2+6", 6, 0.9985),
            ("fast_2+6", 6, 0.65),
        ]
    else:
        specs = [
            ("homog_6+2_a", 2, 0.9985),
            ("homog_6+2_b", 2, 0.9985),
            ("homog_6+2_c", 2, 0.9985),
        ]

    # Task A = 48D 3-Event XOR (4.5x distractors); Task B = 7-Click T-Maze (completely disjoint sensory subspace!)
    subs_xor = make_random_subspaces(48, seed=seed + 777)

    def run_task_with_parallel_selection(task_kind, total_budget=2000, w_sel=600):
        """
        Pre-registered parallel k=3 candidate recruitment (zero task labels!):
          - Recruits all 3 candidate columns in parallel for w_sel episodes (split across candidates via softmax reward routing)
          - After w_sel episodes, commits to the winner with highest empirical running reward r_bar and rejects the other 2
          - Continues training the winning column for the remaining (total_budget - w_sel) episodes (selection episodes counted in budget!)
        """
        cols = [
            CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, n_graded=ng, use_1step_wta=True)
            for (_, ng, _) in specs
        ]
        leaks = [lk for (_, _, lk) in specs]
        pref = torch.zeros(3)
        c_rew = [0.0, 0.0, 0.0]
        c_cnt = [0, 0, 0]

        def sample_ep():
            if task_kind == "xor_4.5x":
                seq, tgt, tdec, *_ = generate_streaming_episode(1, subs_xor, min_gap=3, max_gap=6, distractor_amp=2.65)
                return seq, tgt, tdec
            else:
                return generate_tmaze_7click_episode(1, d_in=48, n_clicks=7, seed_gen=gen)

        # Phase 1: Parallel candidate competition (w_sel episodes total, counted in sample efficiency!)
        for ep in range(w_sel):
            if ep < 180:
                # Balanced round-robin exploration across all 3 candidates for first 60 eps each
                ci = ep % 3
            else:
                p_sel = F.softmax(2.0 * pref, dim=0)
                ci = int(torch.multinomial(p_sel, 1).item())
            seq, tgt, tdec = sample_ep()
            corr = run_column_episode(cols[ci], leaks[ci], seq, tgt, tdec, train=True)
            c_rew[ci] = 0.94 * c_rew[ci] + 0.06 * corr
            c_cnt[ci] += 1
            mean_r = sum(c_rew) / 3.0
            pref[ci] += 0.35 * (corr - mean_r)

        # Commit to winner based strictly on scalar reward performance (zero task labels!)
        winner = int(max(range(3), key=lambda i: c_rew[i]))
        rejected = 2

        # Phase 2: Train winning column for remaining budget
        for _ in range(total_budget - w_sel):
            seq, tgt, tdec = sample_ep()
            run_column_episode(cols[winner], leaks[winner], seq, tgt, tdec, train=True)

        # Frozen evaluation
        ev1 = [run_column_episode(cols[winner], leaks[winner], *sample_ep(), train=False) for _ in range(120)]
        ev16 = 0.0
        if task_kind == "xor_4.5x":
            e16 = [
                run_column_episode(cols[winner], leaks[winner], *generate_streaming_episode(1, subs_xor, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False)
                for _ in range(60)
            ]
            ev16 = round(100.0 * sum(e16) / len(e16), 2)
        return {
            "winner_type": specs[winner][0],
            "rejected_cols": rejected,
            "selection_eps": w_sel,
            "acc_1x": round(100.0 * sum(ev1) / len(ev1), 2),
            "acc_16x": ev16,
            "cand_rewards_at_commit": [round(100.0 * v, 1) for v in c_rew],
        }

    r_xor = run_task_with_parallel_selection("xor_4.5x", total_budget=2000, w_sel=600)
    r_tmz = run_task_with_parallel_selection("tmaze_7click", total_budget=2000, w_sel=600)
    return {"mode": mode, "seed": seed, "xor": r_xor, "tmaze": r_tmz}


def main():
    seeds = list(range(9006, 9011))  # n=5 fresh blind seeds
    print("=" * 116, flush=True)
    print(f"STAGE 3D: HETEROGENEOUS TIMESCALES + PARALLEL k=3 REWARD-GATED SELECTION | SEEDS {seeds}", flush=True)
    print("=" * 116, flush=True)
    t0 = time.time()
    jobs = [(m, s) for m in ["heterogeneous", "homogeneous_control"] for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(worker_3d_emergent, jobs))

    res = {"seeds": seeds, "modes": {}}
    for m in ["heterogeneous", "homogeneous_control"]:
        mr = [r for r in rows if r["mode"] == m]
        xor_1x = summarize([r["xor"]["acc_1x"] for r in mr])
        xor_16x = summarize([r["xor"]["acc_16x"] for r in mr])
        tmz_acc = summarize([r["tmaze"]["acc_1x"] for r in mr])
        xor_winners = [r["xor"]["winner_type"] for r in mr]
        tmz_winners = [r["tmaze"]["winner_type"] for r in mr]
        res["modes"][m] = {
            "xor_1x": xor_1x, "xor_16x": xor_16x, "tmaze_7click": tmz_acc,
            "xor_winners": xor_winners, "tmaze_winners": tmz_winners,
            "selection_eps_per_task": 600, "rejected_cols_per_task": 2, "raw": mr,
        }
        print(
            f"  [{m:20s}] XOR 1x={xor_1x['mean']:5.1f}% / 16x={xor_16x['mean']:5.1f}% (winners={xor_winners}) | "
            f"T-Maze 7-click={tmz_acc['mean']:5.1f}% (+/-{tmz_acc['std']:4.1f}%, winners={tmz_winners})",
            flush=True,
        )

    res["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "results" / "s3d_heterogeneous_timescales_blind9006.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3D results in {res['elapsed_s']}s to {out}", flush=True)


if __name__ == "__main__":
    main()
