"""
Stage 3E-1: External Benchmark Evaluation on POPGym (Morad et al., ICLR 2023).
Runs inside isolated .venv_stage3 (does not touch sealed Stage 1 / Stage 2 Python env).

Evaluates FROZEN Stage 2 v3.1 (H=1, 1-step WTA, Stage 1 sample_hyperparams, zero architectural edits)
against a calibrated PPO-GRU baseline on three distinct POPGym environments, reported strictly separately:
  1. RepeatFirstEasy        (obs=Discrete(4),  act=Discrete(4), 51 steps) - discrete latch retention
  2. HigherLowerEasy        (obs=Discrete(13), act=Discrete(2), 51 steps) - successive card comparison
  3. PositionOnlyCartPoleEasy (obs=Box(2),     act=Discrete(2), up to 200 steps) - continuous velocity integration

Interface (pre-registered in configs/protocol_stage3_popgym.json):
  - Fixed, untrainable orthogonal observation projection W_obs -> d_in=48 (scaled by obs_gain tuned ONLY on 8001..8005)
  - Native action readout d3 = env.action_space.n (4 for RepeatFirstEasy, 2 for HigherLowerEasy & PositionOnlyCartPoleEasy)
  - Both reward modes evaluated side by side:
      (a) native_step_reward: POPGym native per-step scalar r_t fed into v3.1 RPE
      (b) collapsed_1bit_episodic: terminal 1-bit sign of episode return (explicitly disclosed)
  - Standard POPGym scoring: normalized episodic return in [-1, 1] (MMER + Final greedy eval mean),
    reported per task (never averaged across tasks) across n=10 fresh blind seeds (8006..8015).
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import popgym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from s2_p4a_scaling_probe import summarize


def make_env(task_name):
    return getattr(popgym.envs, task_name)()


def make_obs_projector(task_name, seed, d_in=48):
    """Fixed, untrainable orthogonal projection mapping native POPGym observation -> d_in=48."""
    env = make_env(task_name)
    rng = torch.Generator().manual_seed(seed + 1337)
    if task_name == "RepeatFirstEasy":
        d_raw = 4
    elif task_name == "HigherLowerEasy":
        d_raw = 13
    elif task_name == "PositionOnlyCartPoleEasy":
        d_raw = 6  # [pos(x), neg(x), pos(th), neg(th), x^2, th^2]
    else:
        raise ValueError(task_name)
    Q, R = torch.linalg.qr(torch.randn(d_in, d_in, generator=rng))
    ds = torch.diagonal(R).sign()
    ds[ds == 0.0] = 1.0
    Q = Q * ds.unsqueeze(0)
    # Rows are unit-norm orthogonal directions in R^48 (scaled so ||x|| = obs_gain)
    W_obs = Q[:, :d_raw].T.contiguous()  # [d_raw, 48]
    return W_obs, env.action_space.n


def encode_obs_v3(task_name, obs, W_obs, obs_gain=2.5):
    if task_name in ("RepeatFirstEasy", "HigherLowerEasy"):
        idx = int(obs)
        return W_obs[idx] * obs_gain  # [48], exact norm = obs_gain
    elif task_name == "PositionOnlyCartPoleEasy":
        x = float(obs[0]) / 2.4
        th = float(obs[1]) / 0.21
        vec = torch.tensor([
            max(x, 0.0), max(-x, 0.0),
            max(th, 0.0), max(-th, 0.0),
            min(x * x, 2.0), min(th * th, 2.0),
        ], dtype=torch.float32)
        nrm = vec.norm().clamp(min=1e-4)
        return (vec @ W_obs) * (obs_gain / nrm)
    raise ValueError(task_name)


def encode_obs_gru(task_name, obs):
    if task_name == "RepeatFirstEasy":
        v = torch.zeros(4, dtype=torch.float32)
        v[int(obs)] = 1.0
        return v
    elif task_name == "HigherLowerEasy":
        v = torch.zeros(13, dtype=torch.float32)
        v[int(obs)] = 1.0
        return v
    elif task_name == "PositionOnlyCartPoleEasy":
        return torch.tensor([float(obs[0]) / 2.4, float(obs[1]) / 0.21], dtype=torch.float32)
    raise ValueError(task_name)


@torch.no_grad()
def step_v3_interactive_episode(model, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=True, ep_seed=None):
    """
    Runs ONE interactive POPGym episode using FROZEN Stage 2 v3.1 (H=1, zero architectural edits).
    Supports both:
      - reward_mode == 'native_step_reward': step-wise POPGym scalar reward r_t -> v3.1 3-factor RPE
      - reward_mode == 'collapsed_1bit_episodic': terminal 1-bit sign of episodic return (R_ep > r_ep_bar)
    At episode end, fires the built-in SK sAHP internal reset wave (3 silent ITI steps) cleanly.
    """
    obs, _ = env.reset(seed=ep_seed)
    d_in, d_pyr, B, B_bin = model.d_in, model.d_pyr, model.B, model.n_bin
    h_a = 0
    W1_a = model.W1[0, h_a]
    W2_a = model.W2[0, h_a]
    W2m_a = model.W2_mask[0, h_a]
    b2_a = model.b2[0, h_a]
    b2i_a = model.b2_init[0, h_a]
    e2ema_a = model.e2_ema[0, h_a]
    W3_a = model.W3[0, h_a]
    b3_a = model.b3[0, h_a]
    B1_a = model.B1_fb[0, h_a]
    B2_a = model.B2_fb[0, h_a]
    Q2_a = model.Q2[0, h_a]
    th_a = model.theta_v[0, h_a]
    lca_a = model.latch_ca[0, h_a]

    # Episodic traces for collapsed_1bit_episodic mode
    ep_EW1 = torch.zeros_like(W1_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_EW2 = torch.zeros_like(W2_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_de2 = torch.zeros_like(b2_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_EW3 = torch.zeros_like(W3_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_va3 = torch.zeros_like(b3_a) if (train and reward_mode == "collapsed_1bit_episodic") else None

    total_ret = 0.0
    done = False
    n_steps = 0

    while not done and n_steps < 250:
        x_t = encode_obs_v3(task_name, obs, W_obs, obs_gain=obs_gain).unsqueeze(0)  # [1, 48]
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        a_eff = 1.0 - r_eff
        a4 = a_eff.unsqueeze(-1)
        r4 = r_eff.unsqueeze(-1)
        eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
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

        # Dendritic branch step (exact v3.1 1-step WTA)
        u_branch = torch.matmul(W1_a, x_t[0]).unsqueeze(0)  # [1, d_pyr, B]
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        occ_bin = model.m1[:, :, :B_bin]
        model.a_wta = (1.0 - 0.80 * r_eff) * model.a_wta
        g1_bin = model._compute_branch_wta(v_depol[:, :, :B_bin], occ_bin, th_a.unsqueeze(0), a_eff)

        m_bin = (1.0 - g1_bin) * (eff_leak * occ_bin) + g1_bin * branch_drive[:, :, :B_bin]
        v_gr = v_depol[:, :, B_bin:]
        gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
        m_gr = torch.clamp(eff_leak * model.m1[:, :, B_bin:] + a_eff * (0.22 * gr_drive), 0.0, 1.8)
        model.m1 = torch.cat([m_bin, m_gr], dim=-1)

        if train:
            latched_bin = (g1_bin > 0.30).float()
            lca_a = model.ca_decay * lca_a + a_eff[0] * latched_bin[0].sum(dim=-1, keepdim=True)
            th_a = torch.clamp(th_a + 0.00025 * a_eff[0] * (lca_a - model.target_latch_ca), 0.35, 2.40)
            model.latch_ca[0, h_a] = lca_a
            model.theta_v[0, h_a] = th_a

            x_rep = x_t.view(1, 1, 1, d_in)
            pv_div = 0.75 + x_energy / 24.0
            self_shunt = 1.0 + 0.35 * v_depol.pow(2)
            x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))

            g1_exp = g1_bin.unsqueeze(-1)
            probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_depol[:, :, :B_bin] > 0.75 * th_a.unsqueeze(0)).float().unsqueeze(-1)
            ret_bin = (1.0 - g1_exp) * eff_leak_4d
            w_p_bin = torch.maximum(g1_exp, probe_gate) * a4
            gr_act = (v_gr > 0.55).float().unsqueeze(-1)
            ret_gr = eff_leak_4d.expand(1, d_pyr, model.n_graded, 1)
            w_p_gr = (0.22 * (0.15 + 0.85 * gr_act)) * a4
            ret_p = torch.cat([ret_bin, ret_gr], dim=2)
            w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
            model.P_W1 = ret_p * model.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)
            hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
            model.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * model.E_hab_W1 + hab_tag
            hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
            w_hebb = torch.cat([g1_exp, 0.22 * gr_act], dim=2) * a4
            model.E_hebb_W1 = ret_p * model.E_hebb_W1 + w_hebb * hebb_tag

        # L2/3 Readout
        m_clean = torch.tanh(2.5 * model.m1)
        h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, model.C_trunk.T) - 1.35))
        slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)  # [1, d_pyr, 64]

        vb2 = torch.matmul(W2_a, col_feats[0].unsqueeze(-1)).squeeze(-1).reshape(model.d2) + b2_a
        sig2 = torch.sigmoid(2.2 * vb2)
        if train:
            a_ema = 0.015 * a_eff.item()
            e2ema_a = (1.0 - a_ema) * e2ema_a + a_ema * sig2
            model.e2_ema[0, h_a] = e2ema_a
        sfa2_col = (sig2 - e2ema_a).view(d_pyr, model.units_per_col)
        e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(model.d2)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        logits_raw = torch.matmul(W3_a, e2) + b3_a
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        if train:
            act = int(torch.multinomial(probs, 1).item())
        else:
            act = int(logits_raw.argmax().item())

        obs, r_step, term, trunc, _ = env.step(act)
        r_f = float(r_step)
        total_ret += r_f
        done = bool(term or trunc)
        n_steps += 1

        if train:
            e3_rate = 1.2 + torch.tanh(1.5 * logits)
            rs2 = torch.sigmoid(torch.matmul(model.M2_sst[0], e3_rate) + model.b_sst[0])
            sst_inh = torch.matmul(Q2_a, rs2)

            # Tonic SST calibration
            va2_t = torch.matmul(B2_a, e3_rate) - sst_inh
            rs2_n = rs2.pow(2).sum() + 1.0
            dQ2 = torch.outer(va2_t, rs2) / rs2_n - model.sst_decay * Q2_a
            Q2_a = torch.clamp(Q2_a + (0.35 * a_eff.item()) * dQ2, -6.0, 6.0)
            model.Q2[0, h_a] = Q2_a

            # Action policy-gradient apical error va3
            va3 = F.one_hot(torch.tensor(act), num_classes=model.d3).float() - probs
            u3_td = e3_rate + 2.8 * va3
            va2 = torch.matmul(B2_a, u3_td) - sst_inh
            d_e2 = va2 * slope2
            d_e2_col = d_e2.view(d_pyr, model.units_per_col)
            va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
            va_dend = va_col[:, :model.n_tree_feats] + torch.roll(va_col[:, model.n_tree_feats:], shifts=1, dims=0)
            va1_branch = va_dend[:, :B] + torch.matmul(va_dend[:, B:] * slope_trunk[0], model.C_trunk)

            EW1 = torch.clamp(va1_branch.unsqueeze(-1) * model.P_W1[0], -1.4, 1.4)
            EW2 = torch.clamp(torch.matmul(d_e2_col.unsqueeze(-1), col_feats[0].unsqueeze(-2)) * W2m_a, -1.0, 1.0)
            EW3 = torch.clamp(torch.outer(va3, e2), -1.0, 1.0)

            if reward_mode == "native_step_reward":
                rb = model.r_bar[0, h_a].item()
                ds = model.dop_scale[0, h_a].item()
                dop = r_f - rb
                model.r_bar[0, h_a] = 0.99 * rb + 0.01 * r_f
                model.dop_scale[0, h_a] = 0.99 * ds + 0.01 * max(abs(dop), 0.005)
                dn = max(-1.5, min(1.5, dop / max(ds, 1e-4))) * lr_scale
                dltd = max(0.0, -dn)

                W1_a = W1_a + (1.80 * dn) * EW1 + (0.045 * dn) * torch.clamp(model.E_hebb_W1[0], -1.2, 1.2) - (0.24 * dltd) * torch.clamp(model.E_hab_W1[0], -1.5, 1.5)
                wn = W1_a.norm(dim=-1, keepdim=True) + 1e-6
                W1_a = torch.clamp(W1_a * (0.98 + 0.02 * (2.0 / wn)), -3.5, 3.5)
                W2_a = torch.clamp(0.99995 * W2_a + (0.28 * dn) * EW2, -4.5, 4.5) * W2m_a
                b2_a = torch.clamp(b2i_a + 0.9999 * (b2_a - b2i_a) + (0.08 * dn) * torch.clamp(d_e2, -1.0, 1.0), -2.8, 2.8)
                W3_a = torch.clamp(0.9999 * W3_a + (model.w3_lr * dn) * EW3, -5.0, 5.0)
                b3_a = torch.clamp(0.9998 * b3_a + (0.008 * dn) * torch.clamp(va3, -1.0, 1.0), -2.0, 2.0)
            else:
                # Accumulate episodic traces for terminal 1-bit update
                ep_EW1 = 0.96 * ep_EW1 + EW1
                ep_EW2 = 0.96 * ep_EW2 + EW2
                ep_de2 = 0.96 * ep_de2 + torch.clamp(d_e2, -1.0, 1.0)
                ep_EW3 = 0.96 * ep_EW3 + EW3
                ep_va3 = 0.96 * ep_va3 + torch.clamp(va3, -1.0, 1.0)

    if train and reward_mode == "collapsed_1bit_episodic":
        # Collapse full episode return to a single binary bit (+1 vs -1) vs running median/baseline!
        rb = model.r_bar[0, h_a].item()
        bit_r = 1.0 if total_ret >= rb else -1.0
        model.r_bar[0, h_a] = 0.94 * rb + 0.06 * total_ret
        dn = bit_r * lr_scale
        dltd = max(0.0, -dn)
        inv_s = 1.0 / math.sqrt(max(1, n_steps))
        W1_a = W1_a + (1.80 * dn * inv_s) * torch.clamp(ep_EW1, -3.0, 3.0) + (0.045 * dn) * torch.clamp(model.E_hebb_W1[0], -1.2, 1.2) - (0.24 * dltd) * torch.clamp(model.E_hab_W1[0], -1.5, 1.5)
        wn = W1_a.norm(dim=-1, keepdim=True) + 1e-6
        W1_a = torch.clamp(W1_a * (0.92 + 0.08 * (2.0 / wn)), -3.5, 3.5)
        W2_a = torch.clamp(0.9995 * W2_a + (0.28 * dn * inv_s) * torch.clamp(ep_EW2, -3.0, 3.0), -4.5, 4.5) * W2m_a
        b2_a = torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + (0.08 * dn * inv_s) * torch.clamp(ep_de2, -3.0, 3.0), -2.8, 2.8)
        W3_a = torch.clamp(0.9985 * W3_a + (model.w3_lr * dn * inv_s) * torch.clamp(ep_EW3, -3.0, 3.0), -5.0, 5.0)
        b3_a = torch.clamp(0.997 * b3_a + (0.008 * dn * inv_s) * torch.clamp(ep_va3, -3.0, 3.0), -2.0, 2.0)

    if train:
        model.W1[0, h_a] = W1_a
        model.W2[0, h_a] = W2_a
        model.b2[0, h_a] = b2_a
        model.W3[0, h_a] = W3_a
        model.b3[0, h_a] = b3_a
        model.h_ep_count[0, h_a] += 1
        model.ep_count += 1
        if model.ep_count % 20 == 0:
            model.run_unipolar_sleep_selected(torch.tensor([0]), n_ripples=4, burst_len=128)

    # Built-in SK sAHP internal reset wave across 3 silent ITI steps (no external hard-reset shortcut!)
    model.c_sahp.fill_(1.0)
    for _ in range(3):
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
        model.m1 = eff_leak * model.m1
        model.a_wta = (1.0 - 0.80 * r_eff) * model.a_wta
        if train:
            r4 = r_eff.unsqueeze(-1)
            model.P_W1 = eff_leak.unsqueeze(-1) * model.P_W1
            model.E_hebb_W1 = eff_leak.unsqueeze(-1) * model.E_hebb_W1
            model.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * model.E_hab_W1

    return total_ret


class PPOGRUPopGym(nn.Module):
    def __init__(self, d_in, d_hid, n_act):
        super().__init__()
        self.gru = nn.GRU(d_in, d_hid, batch_first=True)
        self.pi = nn.Linear(d_hid, n_act)
        self.vf = nn.Linear(d_hid, 1)

    def forward(self, x_seq, h0=None):
        out, h = self.gru(x_seq, h0)
        return self.pi(out), self.vf(out).squeeze(-1), h


def worker_v31_popgym(args):
    task_name, reward_mode, seed, obs_gain, lr_scale, n_train_eps = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = make_env(task_name)
    W_obs, n_act = make_obs_projector(task_name, seed, d_in=48)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, d3=n_act, use_1step_wta=True)

    eval_checkpoints = []
    eval_every = max(100, n_train_eps // 10)
    for ep in range(1, n_train_eps + 1):
        step_v3_interactive_episode(m, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=True, ep_seed=seed * 10000 + ep)
        if ep % eval_every == 0:
            ev_rets = [
                step_v3_interactive_episode(m, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=False, ep_seed=seed * 100000 + ep * 50 + k)
                for k in range(30)
            ]
            eval_checkpoints.append(sum(ev_rets) / len(ev_rets))

    final_rets = [
        step_v3_interactive_episode(m, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=False, ep_seed=seed * 999999 + k)
        for k in range(50)
    ]
    final_mean = sum(final_rets) / len(final_rets)
    eval_checkpoints.append(final_mean)
    mmer = max(eval_checkpoints)
    return {"seed": seed, "mmer": round(mmer, 4), "final_return": round(final_mean, 4)}


def worker_ppo_gru_popgym(args):
    task_name, seed, lr, n_train_eps = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = make_env(task_name)
    d_in = 4 if task_name == "RepeatFirstEasy" else (13 if task_name == "HigherLowerEasy" else 2)
    n_act = env.action_space.n
    net = PPOGRUPopGym(d_in, 64, n_act)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    gamma, lam = 0.99, 0.95
    rollout_eps = 16
    eval_every = max(160, (n_train_eps // 10 // rollout_eps) * rollout_eps)
    eval_checkpoints = []
    ep_done = 0

    while ep_done < n_train_eps:
        batch_obs, batch_act, batch_lp, batch_ret, batch_adv = [], [], [], [], []
        net.eval()
        for _ in range(rollout_eps):
            ep_done += 1
            obs, _ = env.reset(seed=seed * 10000 + ep_done)
            xs, acts, lps, rews, vals = [], [], [], [], []
            h = None
            done = False
            steps = 0
            while not done and steps < 250:
                xv = encode_obs_gru(task_name, obs)
                with torch.no_grad():
                    lg, v, h = net(xv.view(1, 1, -1), h)
                    dist = torch.distributions.Categorical(logits=lg[0, 0])
                    a = dist.sample()
                    lp = dist.log_prob(a)
                obs, r, term, trunc, _ = env.step(int(a.item()))
                xs.append(xv); acts.append(a); lps.append(lp); rews.append(float(r)); vals.append(float(v.item()))
                done = bool(term or trunc)
                steps += 1
            # Compute GAE
            T = len(rews)
            adv = torch.zeros(T)
            gae = 0.0
            for t in reversed(range(T)):
                v_next = vals[t + 1] if (t + 1 < T) else 0.0
                delta = rews[t] + gamma * v_next - vals[t]
                gae = delta + gamma * lam * gae
                adv[t] = gae
            rets = adv + torch.tensor(vals, dtype=torch.float32)
            batch_obs.append(torch.stack(xs))
            batch_act.append(torch.stack(acts))
            batch_lp.append(torch.stack(lps))
            batch_ret.append(rets)
            batch_adv.append(adv)

        all_adv = torch.cat(batch_adv)
        adv_mean, adv_std = all_adv.mean(), all_adv.std().clamp(min=1e-6)
        net.train()
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss_tot = 0.0
            for bi in range(rollout_eps):
                lg, v, _ = net(batch_obs[bi].unsqueeze(0))
                dist = torch.distributions.Categorical(logits=lg[0])
                lp = dist.log_prob(batch_act[bi])
                ratio = torch.exp(lp - batch_lp[bi])
                na = (batch_adv[bi] - adv_mean) / adv_std
                p_loss = -torch.minimum(ratio * na, torch.clamp(ratio, 0.8, 1.2) * na).mean()
                v_loss = 0.5 * F.mse_loss(v[0], batch_ret[bi])
                e_loss = -0.015 * dist.entropy().mean()
                loss_tot = loss_tot + (p_loss + v_loss + e_loss) / rollout_eps
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()

        if ep_done % eval_every == 0:
            net.eval()
            ev_rets = []
            with torch.no_grad():
                for k in range(30):
                    obs, _ = env.reset(seed=seed * 100000 + ep_done * 50 + k)
                    h = None; done = False; tot = 0.0; st = 0
                    while not done and st < 250:
                        xv = encode_obs_gru(task_name, obs)
                        lg, _, h = net(xv.view(1, 1, -1), h)
                        obs, r, term, trunc, _ = env.step(int(lg[0, 0].argmax().item()))
                        tot += float(r); done = bool(term or trunc); st += 1
                    ev_rets.append(tot)
            eval_checkpoints.append(sum(ev_rets) / len(ev_rets))

    net.eval()
    final_rets = []
    with torch.no_grad():
        for k in range(50):
            obs, _ = env.reset(seed=seed * 999999 + k)
            h = None; done = False; tot = 0.0; st = 0
            while not done and st < 250:
                xv = encode_obs_gru(task_name, obs)
                lg, _, h = net(xv.view(1, 1, -1), h)
                obs, r, term, trunc, _ = env.step(int(lg[0, 0].argmax().item()))
                tot += float(r); done = bool(term or trunc); st += 1
            final_rets.append(tot)
    final_mean = sum(final_rets) / len(final_rets)
    eval_checkpoints.append(final_mean)
    return {"seed": seed, "mmer": round(max(eval_checkpoints), 4), "final_return": round(final_mean, 4)}


def main():
    proto = json.loads((ROOT / "configs" / "protocol_stage3_popgym.json").read_text(encoding="utf-8"))
    tune_seeds = proto["seed_partition"]["tuning_seeds"][:3]   # 8001..8003 for fast interface tuning
    blind_seeds = proto["seed_partition"]["blind_eval_seeds"]  # 10 fresh blind seeds 8006..8015
    tasks = ["RepeatFirstEasy", "HigherLowerEasy", "PositionOnlyCartPoleEasy"]
    n_train_eps = 1280  # Identical episode budget for v3.1 and PPO-GRU!

    out_path = ROOT / "results" / "s3_popgym_3e1_blind8006.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 114, flush=True)
    print(f"STAGE 3E-1: POPGYM EXTERNAL BENCHMARK (24-CORE i9-13900K) | TUNE {tune_seeds} -> BLIND {blind_seeds}", flush=True)
    print("=" * 114, flush=True)

    t0 = time.time()
    # 1. Tune ONLY interface obs_gain & lr_scale on tuning seeds 8001..8003 (zero architecture edits!)
    tune_results = {}
    best_cfg = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        for tname in tasks:
            best_cfg[tname] = {}
            for rmode in ["native_step_reward", "collapsed_1bit_episodic"]:
                grid = [(g, lr) for g in [2.2, 3.0] for lr in [0.18, 0.45, 0.90]]
                futs = {
                    (g, lr): [ex.submit(worker_v31_popgym, (tname, rmode, s, g, lr, 640)) for s in tune_seeds]
                    for (g, lr) in grid
                }
                best_score = -1e9
                best_pair = (2.2, 0.45)
                for pair, flist in futs.items():
                    vals = [f.result()["mmer"] for f in flist]
                    sc = sum(vals) / len(vals)
                    if sc > best_score:
                        best_score = sc
                        best_pair = pair
                best_cfg[tname][rmode] = {"obs_gain": best_pair[0], "lr_scale": best_pair[1], "tune_mmer": round(best_score, 4)}
            # Tune PPO-GRU lr on same tuning seeds
            ppo_grid = [1e-3, 3e-3, 6e-3]
            pfuts = {lr: [ex.submit(worker_ppo_gru_popgym, (tname, s, lr, 640)) for s in tune_seeds] for lr in ppo_grid}
            b_lr, b_sc = 3e-3, -1e9
            for lr, flist in pfuts.items():
                sc = sum(f.result()["mmer"] for f in flist) / len(flist)
                if sc > b_sc:
                    b_sc, b_lr = sc, lr
            best_cfg[tname]["ppo_gru"] = {"lr": b_lr, "tune_mmer": round(b_sc, 4)}
            print(
                f"  [TUNE {tname:24s}] v3.1_native={best_cfg[tname]['native_step_reward']} | "
                f"v3.1_1bit={best_cfg[tname]['collapsed_1bit_episodic']} | ppo_gru={best_cfg[tname]['ppo_gru']}",
                flush=True,
            )

    # 2. Fresh Blind Evaluation across ALL 10 blind seeds (8006..8015) x 3 tasks x 3 methods IN PARALLEL!
    print("\n--- RUNNING FRESH BLIND POPGYM EVALUATION (n=10 SEEDS 8006..8015, 1,280 EPS) ---", flush=True)
    blind_res = {t: {} for t in tasks}
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        futs = {}
        for tname in tasks:
            for rmode in ["native_step_reward", "collapsed_1bit_episodic"]:
                cfg = best_cfg[tname][rmode]
                futs[(tname, f"v31_{rmode}")] = [
                    ex.submit(worker_v31_popgym, (tname, rmode, s, cfg["obs_gain"], cfg["lr_scale"], n_train_eps))
                    for s in blind_seeds
                ]
            futs[(tname, "ppo_gru")] = [
                ex.submit(worker_ppo_gru_popgym, (tname, s, best_cfg[tname]["ppo_gru"]["lr"], n_train_eps))
                for s in blind_seeds
            ]

        for tname in tasks:
            for mkey in ["v31_native_step_reward", "v31_collapsed_1bit_episodic", "ppo_gru"]:
                rows = [f.result() for f in futs[(tname, mkey)]]
                mmer_s = summarize([r["mmer"] for r in rows])
                fin_s = summarize([r["final_return"] for r in rows])
                blind_res[tname][mkey] = {"mmer": mmer_s, "final_return": fin_s, "raw": rows}
                print(
                    f"  [BLIND {tname:24s} | {mkey:27s}] "
                    f"MMER={mmer_s['mean']:+.3f} (+/-{mmer_s['std']:.3f}, CI [{mmer_s['t_ci95'][0]:+.3f}, {mmer_s['t_ci95'][1]:+.3f}]) | "
                    f"Final={fin_s['mean']:+.3f}",
                    flush=True,
                )

    report = {
        "stage": "3E-1_POPGym_External_Baseline",
        "model": "Frozen Stage 2 v3.1 (H=1, 1-step WTA, Stage 1 hyperparams, zero architecture edits)",
        "n_train_episodes": n_train_eps,
        "tuning_seeds": tune_seeds,
        "blind_seeds": blind_seeds,
        "tuned_interfaces": best_cfg,
        "blind_results_by_task": blind_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3E-1 POPGym results in {report['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
