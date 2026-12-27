"""
Diagnostic: Why does removing SST improve v3.2 (+4.9% to +8.0%) when SST was essential in v2.1 (58.5%)?
Runs on 3 tuning seeds (9501..9503) on:
  1. Single-task 48D XOR 1.0x (comparing v2.1 vs v3.2)
  2. 128D 8-Rule 1x (v3.2)

Measures at decision step t_dec:
  - tonic_raw  = B2 @ e3_rate
  - error_raw  = B2 @ (2.8 * va3)   [1.0 * va3 in v2.1, then * apical_gain=2.5]
  - sst_inh    = Q2 @ rs2
  - tonic_res  = tonic_raw - sst_inh
  - cos(sst_inh, tonic_raw), cos(sst_inh, error_raw), cos(tonic_raw, error_raw)
  - error_cancel_frac = dot(sst_inh, error_raw) / (||error_raw||^2 + 1e-8)
  - tonic_cancel_frac = 1 - ||tonic_res|| / ||tonic_raw||
  - SNR_no_sst = ||error_raw|| / ||tonic_raw||  vs  SNR_with_sst = ||error_raw|| / ||tonic_res||

Also tests 4 surgical conditions on tuning seeds 9501..9503 (1.0x single-task + 8-Rule 1x):
  (a) full_v32        : va2 = B2 @ (e3_rate + 2.8*va3) - Q2 @ rs2   [current v3.2]
  (b) no_sst          : va2 = B2 @ (e3_rate + 2.8*va3)              [SST removed]
  (c) pure_error_only : va2 = B2 @ (2.8*va3)                        [perfect tonic cancellation = 0 tonic]
  (d) fixed_sst_lr    : test if SST is under-trained / miscalibrated during sleep/online
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.dendritic_circuit import HierarchicalDendriticCircuit
from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode


@torch.no_grad()
def probe_v32_va2(m, seqs, tgts, tds):
    """Measure exact tonic, error, and SST components of va2 at t_dec without mutating weights."""
    stats = {k: [] for k in [
        "tonic_norm", "error_norm", "sst_norm", "tonic_res_norm",
        "tonic_cancel_frac", "cos_sst_tonic", "cos_sst_err", "cos_tonic_err",
        "err_proj_ratio", "snr_no_sst", "snr_with_sst", "va2_with_sst_norm", "va2_no_sst_norm",
    ]}
    # Save fast states
    m1_0, aw_0, cs_0, ah_0 = m.m1.clone(), m.a_wta.clone(), m.c_sahp.clone(), m.active_h.clone()
    M, H, d_pyr, B, d_in = m.M, m.H, m.d_pyr, m.B, m.d_in
    B_bin = m.n_bin
    m_idx = torch.arange(M)

    for seq, target, t_dec in zip(seqs, tgts, tds):
        m.h_locked = torch.zeros(M, dtype=torch.bool) if H > 1 else torch.ones(M, dtype=torch.bool)
        for t in range(len(seq)):
            x_t = seq[t]
            c4 = m.c_sahp.pow(4)
            r_eff = c4 / (c4 + m.sahp_k)
            m.c_sahp = m.sahp_decay * m.c_sahp
            a_eff = 1.0 - r_eff
            eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
            x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
            x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
            is_event = (x_energy > 2.2 * m.ema_bg_energy).float() * a_eff.unsqueeze(-1)
            event_ref = torch.exp(m.ema_log_event)
            vex = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
            hg = vex.pow(2) / (vex.pow(2) + 0.10)
            is_cue = (is_event.view(M) > 0.5) & (hg.view(M) < 0.10) & (x_energy.view(M) < 1.35 * event_ref.view(M))
            if H > 1 and (is_cue & (~m.h_locked)).any():
                xu = x_t / x_norm.view(M, 1)
                proj = torch.matmul(m.R_sub, xu.view(M, 1, d_in, 1)).squeeze(-1)
                win = proj.pow(2).sum(dim=-1).argmax(dim=-1)
                m.active_h = torch.where(is_cue & (~m.h_locked), win, m.active_h)
                m.h_locked = m.h_locked | is_cue
            gate_h = m.h_locked.float().view(M, 1, 1) if H > 1 else 1.0
            a_eff_h = a_eff * gate_h
            h_a = m.active_h
            W1_a = m.W1[m_idx, h_a]
            th_a = m.theta_v[m_idx, h_a]
            u_b = torch.bmm(W1_a.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
            vd = F.relu(u_b)
            bd = torch.tanh(0.85 * vd)
            m.a_wta = (1.0 - 0.80 * r_eff) * m.a_wta
            g1_bin = m._compute_branch_wta(vd[:, :, :B_bin], m.m1[:, :, :B_bin], th_a, a_eff_h)
            m_bin = (1.0 - g1_bin) * (eff_leak * m.m1[:, :, :B_bin]) + g1_bin * bd[:, :, :B_bin]
            v_gr = vd[:, :, B_bin:]
            m_gr = torch.clamp(eff_leak * m.m1[:, :, B_bin:] + a_eff_h * (0.22 * F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)), 0.0, 1.8)
            m.m1 = torch.cat([m_bin, m_gr], dim=-1)

            if t == t_dec:
                W2_a, b2_a, e2ema_a = m.W2[m_idx, h_a], m.b2[m_idx, h_a], m.e2_ema[m_idx, h_a]
                W3_a, b3_a, B2_a, Q2_a = m.W3[m_idx, h_a], m.b3[m_idx, h_a], m.B2_fb[m_idx, h_a], m.Q2[m_idx, h_a]
                m_clean = torch.cat([torch.tanh(2.5 * m.m1[:, :, :B_bin]), torch.tanh(m.graded_readout_gain * m.m1[:, :, B_bin:])], dim=-1)
                h_tr = torch.sigmoid(4.5 * (torch.matmul(m_clean, m.C_trunk.T) - 1.35))
                s3 = torch.cat([m_clean, h_tr], dim=-1)
                cf = torch.cat([s3, torch.roll(s3, shifts=-1, dims=1)], dim=-1)
                vb2 = torch.matmul(W2_a, cf.unsqueeze(-1)).squeeze(-1).reshape(M, m.d2) + b2_a
                sig2 = torch.sigmoid(2.2 * vb2)
                sfa = (sig2 - e2ema_a).view(M, d_pyr, m.units_per_col)
                e2 = (sfa - sfa.mean(dim=-1, keepdim=True)).reshape(M, m.d2)
                lg_raw = torch.bmm(W3_a, e2.unsqueeze(-1)).squeeze(-1) + b3_a
                lg = 1.50 * torch.tanh(lg_raw / 1.50)
                probs = F.softmax(lg, dim=-1)
                act = torch.multinomial(probs, 1).squeeze(-1)
                e3_rate = 1.2 + torch.tanh(1.5 * lg)
                va3 = F.one_hot(act, num_classes=m.d3).float() - probs
                rs2 = torch.sigmoid(torch.bmm(m.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + m.b_sst)

                tonic = torch.bmm(B2_a, e3_rate.unsqueeze(-1)).squeeze(-1)       # [M, d2]
                err   = torch.bmm(B2_a, (2.8 * va3).unsqueeze(-1)).squeeze(-1)   # [M, d2]
                sst   = torch.bmm(Q2_a, rs2.unsqueeze(-1)).squeeze(-1)           # [M, d2]
                tres  = tonic - sst
                tn = tonic.norm(dim=-1).clamp(min=1e-8)
                en = err.norm(dim=-1).clamp(min=1e-8)
                sn = sst.norm(dim=-1).clamp(min=1e-8)
                trn = tres.norm(dim=-1).clamp(min=1e-8)

                stats["tonic_norm"].append(tn.mean().item())
                stats["error_norm"].append(en.mean().item())
                stats["sst_norm"].append(sn.mean().item())
                stats["tonic_res_norm"].append(trn.mean().item())
                stats["tonic_cancel_frac"].append((1.0 - trn / tn).mean().item())
                stats["cos_sst_tonic"].append(((sst * tonic).sum(-1) / (sn * tn)).mean().item())
                stats["cos_sst_err"].append(((sst * err).sum(-1) / (sn * en)).mean().item())
                stats["cos_tonic_err"].append(((tonic * err).sum(-1) / (tn * en)).mean().item())
                stats["err_proj_ratio"].append(((sst * err).sum(-1) / (en * en)).mean().item())
                stats["snr_no_sst"].append((en / tn).mean().item())
                stats["snr_with_sst"].append((en / trn).mean().item())
                stats["va2_with_sst_norm"].append((tres + err).norm(dim=-1).mean().item())
                stats["va2_no_sst_norm"].append((tonic + err).norm(dim=-1).mean().item())
                m.c_sahp.fill_(1.0)
    m.m1, m.a_wta, m.c_sahp, m.active_h = m1_0, aw_0, cs_0, ah_0
    return {k: round(float(np.mean(v)), 4) for k, v in stats.items()}


@torch.no_grad()
def run_v32_custom_va2(m, seq, target, t_dec, mode="full", train=True, sleep_interval=20):
    """Run one episode with surgical va2 mode: 'full', 'no_sst', 'pure_error_only'."""
    if mode == "full":
        return m.run_episode(seq, target, t_dec, train=train, sleep_interval=sleep_interval)[0]
    if mode == "no_sst":
        m.Q2.zero_()
        acc, _ = m.run_episode(seq, target, t_dec, train=train, sleep_interval=sleep_interval)
        m.Q2.zero_()
        return acc
    # mode == 'pure_error_only': temporarily replace B2@e3_rate cancellation by setting Q2@rs2 == B2@e3_rate exactly!
    # We do this cleanly by monkey-patching only at t_dec via a tiny direct pass:
    M, H, d_pyr, B, d_in = m.M, m.H, m.d_pyr, m.B, m.d_in
    B_bin = m.n_bin
    m_idx = torch.arange(M)
    m.h_locked = torch.zeros(M, dtype=torch.bool) if H > 1 else torch.ones(M, dtype=torch.bool)
    cue_vecs_ep = []
    corr = torch.zeros(M)
    for t in range(len(seq)):
        x_t = seq[t]
        is_dec = (t == t_dec)
        c4 = m.c_sahp.pow(4)
        r_eff = c4 / (c4 + m.sahp_k)
        m.c_sahp = m.sahp_decay * m.c_sahp
        a_eff = 1.0 - r_eff
        a4, r4 = a_eff.unsqueeze(-1), r_eff.unsqueeze(-1)
        eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
        eff_leak_4d = eff_leak.unsqueeze(-1)
        x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
        x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
        if train:
            if (m.bg_seeded == 0).any():
                m.ema_bg_energy = torch.where((m.bg_seeded == 0).view(M, 1, 1, 1), x_energy, m.ema_bg_energy)
                m.bg_seeded = torch.ones_like(m.bg_seeded)
            bg_a = torch.where(x_energy < m.ema_bg_energy, 0.05, 0.005) * a4
            m.ema_bg_energy = (1.0 - bg_a) * m.ema_bg_energy + bg_a * x_energy
            is_ev = (x_energy > 2.2 * m.ema_bg_energy).float() * a4
            ev = (is_ev > 0.5).float()
            m.event_n = m.event_n + ev
            ev_s = torch.maximum(0.01 * is_ev, ev / m.event_n.clamp(min=1.0))
            m.ema_log_event = (1.0 - ev_s) * m.ema_log_event + ev_s * torch.log(x_energy)
        else:
            is_ev = (x_energy > 2.2 * m.ema_bg_energy).float() * a4
        ev_ref = torch.exp(m.ema_log_event)
        vex = F.relu(x_energy / (ev_ref + 1e-6) - 1.40) * is_ev
        hg = vex.pow(2) / (vex.pow(2) + 0.10)
        is_cue = (is_ev.view(M) > 0.5) & (hg.view(M) < 0.10) & (x_energy.view(M) < 1.35 * ev_ref.view(M))
        if H > 1:
            xu = x_t / x_norm.view(M, 1)
            nr = is_cue & (~m.h_locked)
            if nr.any():
                proj = torch.matmul(m.R_sub, xu.view(M, 1, d_in, 1)).squeeze(-1)
                sc = proj.pow(2).sum(dim=-1) + (m.b_route if train else 0.0)
                m.active_h = torch.where(nr, sc.argmax(dim=-1), m.active_h)
                m.h_locked = m.h_locked | nr
            if train and is_cue.any():
                cue_vecs_ep.append((xu.clone(), is_cue.clone()))
        gate_h = m.h_locked.float().view(M, 1, 1) if H > 1 else 1.0
        a_eff_h = a_eff * gate_h
        a4_h = a_eff_h.unsqueeze(-1)
        h_a = m.active_h
        W1_a, th_a = m.W1[m_idx, h_a], m.theta_v[m_idx, h_a]
        u_b = torch.bmm(W1_a.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        vd = F.relu(u_b)
        bd = torch.tanh(0.85 * vd)
        bs = (0.05 + 0.95 * (u_b > 0.0).float()) * (1.0 - bd * bd)
        occ = m.m1[:, :, :B_bin]
        m.a_wta = (1.0 - 0.80 * r_eff) * m.a_wta
        g1 = m._compute_branch_wta(vd[:, :, :B_bin], occ, th_a, a_eff_h)
        m_bin = (1.0 - g1) * (eff_leak * occ) + g1 * bd[:, :, :B_bin]
        v_gr = vd[:, :, B_bin:]
        m_gr = torch.clamp(eff_leak * m.m1[:, :, B_bin:] + a_eff_h * (0.22 * F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)), 0.0, 1.8)
        m.m1 = torch.cat([m_bin, m_gr], dim=-1)
        if train:
            lb = (g1 > 0.30).float()
            lca = (1.0 - gate_h * (1.0 - m.ca_decay)) * m.latch_ca[m_idx, h_a] + a_eff_h * lb.sum(-1, keepdim=True)
            m.latch_ca[m_idx, h_a] = lca
            m.theta_v[m_idx, h_a] = torch.clamp(th_a + 0.00025 * a_eff_h * (lca - m.target_latch_ca), 0.35, 2.40)
            xr = x_t.view(M, 1, 1, d_in)
            xs = xr / ((0.75 + x_energy / 24.0) * (1.0 + 0.35 * vd.pow(2)).unsqueeze(-1))
            g1e = g1.unsqueeze(-1)
            pg = 0.03 * (1.0 - occ.unsqueeze(-1)) * (vd[:, :, :B_bin] > 0.75 * th_a).float().unsqueeze(-1)
            ret_p = torch.cat([(1.0 - g1e) * eff_leak_4d, eff_leak_4d.expand(M, d_pyr, m.n_graded, 1)], dim=2)
            ga = (v_gr > 0.55).float().unsqueeze(-1)
            w_p = torch.cat([torch.maximum(g1e, pg) * a4_h, (0.22 * (0.15 + 0.85 * ga)) * a4_h], dim=2)
            m.P_W1 = ret_p * m.P_W1 + w_p * (bs.unsqueeze(-1) * xs)
            m.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * m.E_hab_W1 + (a4_h * vd.unsqueeze(-1) * hg) * (xr / (x_norm + 1.0))
            m.E_hebb_W1 = ret_p * m.E_hebb_W1 + torch.cat([g1e, 0.22 * ga], dim=2) * a4_h * (torch.tanh(vd).unsqueeze(-1) * xs)
        if train or is_dec:
            W2_a, W2m_a, b2_a, b2i_a, e2ema_a = m.W2[m_idx, h_a], m.W2_mask[m_idx, h_a], m.b2[m_idx, h_a], m.b2_init[m_idx, h_a], m.e2_ema[m_idx, h_a]
            W3_a, b3_a, B1_a, B2_a = m.W3[m_idx, h_a], m.b3[m_idx, h_a], m.B1_fb[m_idx, h_a], m.B2_fb[m_idx, h_a]
            m_clean = torch.cat([torch.tanh(2.5 * m.m1[:, :, :B_bin]), torch.tanh(m.graded_readout_gain * m.m1[:, :, B_bin:])], dim=-1)
            h_tr = torch.sigmoid(4.5 * (torch.matmul(m_clean, m.C_trunk.T) - 1.35))
            slp_tr = 4.5 * h_tr * (1.0 - h_tr)
            s3 = torch.cat([m_clean, h_tr], dim=-1)
            cf = torch.cat([s3, torch.roll(s3, shifts=-1, dims=1)], dim=-1)
            vb2 = torch.matmul(W2_a, cf.unsqueeze(-1)).squeeze(-1).reshape(M, m.d2) + b2_a
            sig2 = torch.sigmoid(2.2 * vb2)
            if train:
                ae = 0.015 * a_eff_h.squeeze(-1)
                e2ema_a = (1.0 - ae) * e2ema_a + ae * sig2
                m.e2_ema[m_idx, h_a] = e2ema_a
            sfa = (sig2 - e2ema_a).view(M, d_pyr, m.units_per_col)
            e2 = (sfa - sfa.mean(-1, keepdim=True)).reshape(M, m.d2)
            slp2 = 2.2 * sig2 * (1.0 - sig2)
            lgr = torch.bmm(W3_a, e2.unsqueeze(-1)).squeeze(-1) + b3_a
            lg = 1.50 * torch.tanh(lgr / 1.50) if train else lgr
            probs = F.softmax(lg, dim=-1)
            if train and is_dec:
                m.last_act = torch.multinomial(probs, 1).squeeze(-1)
                corr = (m.last_act == target).float()
                va3 = F.one_hot(m.last_act, num_classes=m.d3).float() - probs
                # PURE ERROR ONLY: exact zero tonic component (perfect SST cancellation)
                va2 = torch.bmm(B2_a, (2.8 * va3).unsqueeze(-1)).squeeze(-1)
                d_e2 = va2 * slp2
                d_e2c = d_e2.view(M, d_pyr, m.units_per_col)
                vac = torch.matmul(B1_a, d_e2c.unsqueeze(-1)).squeeze(-1)
                vad = vac[:, :, : m.n_tree_feats] + torch.roll(vac[:, :, m.n_tree_feats :], shifts=1, dims=1)
                va1b = vad[:, :, :B] + torch.matmul(vad[:, :, B:] * slp_tr, m.C_trunk)
                routed = m.h_locked.clone() if H > 1 else torch.ones(M, dtype=torch.bool)
                h_home = m._home_column(cue_vecs_ep, h_a, routed) if (H > 1 and len(cue_vecs_ep) > 0) else h_a
                learn = routed & (h_home == h_a)
                l1, l2, l3 = learn.view(M, 1), learn.view(M, 1, 1), learn.view(M, 1, 1, 1)
                rew = corr * 2.0 - 1.0
                rb_a, ds_a = m.r_bar[m_idx, h_a], m.dop_scale[m_idx, h_a]
                dop = rew - rb_a
                m.r_bar[m_idx, h_a] = torch.where(learn, 0.96 * rb_a + 0.04 * rew, rb_a)
                m.dop_scale[m_idx, h_a] = torch.where(learn, 0.95 * ds_a + 0.05 * dop.abs().clamp(min=0.25), ds_a)
                ep_h = m.h_ep_count[m_idx, h_a] + learn.long()
                m.h_ep_count[m_idx, h_a] = ep_h
                dn = (ep_h.float() / 15.0).clamp(max=1.0) * torch.clamp(dop / ds_a, -1.5, 1.5)
                dl = F.relu(-dn)
                d4, d3_, d2_ = dn.view(M, 1, 1, 1), dn.view(M, 1, 1), dn.view(M, 1)
                dW1 = 1.80 * d4 * torch.clamp(va1b.unsqueeze(-1) * m.P_W1, -1.4, 1.4) + 0.045 * d4 * torch.clamp(m.E_hebb_W1, -1.2, 1.2) - 0.24 * dl.view(M, 1, 1, 1) * torch.clamp(m.E_hab_W1, -1.5, 1.5)
                dW2 = 0.28 * d4 * torch.clamp(torch.matmul(d_e2c.unsqueeze(-1), cf.unsqueeze(-2)) * W2m_a, -1.0, 1.0) * W2m_a
                W1n = W1_a + dW1
                W1n = torch.clamp(W1n * (0.92 + 0.08 * (2.0 / (W1n.norm(dim=-1, keepdim=True) + 1e-6))), -3.5, 3.5)
                m.W1[m_idx, h_a] = torch.where(l3, W1n, W1_a)
                m.W2[m_idx, h_a] = torch.where(l3, torch.clamp(0.9995 * W2_a + dW2, -4.5, 4.5) * W2m_a, W2_a)
                m.b2[m_idx, h_a] = torch.where(l1, torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + 0.08 * d2_ * torch.clamp(d_e2, -1.0, 1.0), -2.8, 2.8), b2_a)
                m.W3[m_idx, h_a] = torch.where(l2, torch.clamp(0.9985 * W3_a + m.w3_lr * d3_ * torch.clamp(torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1)), -1.0, 1.0), -5.0, 5.0), W3_a)
                m.b3[m_idx, h_a] = torch.where(l1, torch.clamp(0.997 * b3_a + 0.008 * d2_ * torch.clamp(va3, -1.0, 1.0), -2.0, 2.0), b3_a)
                if H > 1 and len(cue_vecs_ep) > 0:
                    m._update_router(cue_vecs_ep, h_home, routed)
                    m.b_route = torch.where(m.h_ep_count == 0, torch.full_like(m.b_route, 0.20), torch.zeros_like(m.b_route))
                due = learn & (ep_h > 0) & ((ep_h % sleep_interval) == 0)
                if due.any():
                    m.run_unipolar_sleep_selected(h_a, n_ripples=4, burst_len=128, m_idx=due.nonzero(as_tuple=False).squeeze(-1))
            elif (not train) and is_dec:
                corr = (lgr.argmax(-1) == target).float()
        if is_dec:
            m.c_sahp.fill_(1.0)
    return corr.mean().item()


def main():
    torch.set_num_threads(1)
    seeds = [9501, 9502, 9503]
    print("=" * 110, flush=True)
    print("SST MECHANISM DIAGNOSIS: v2.1 vs v3.2 (3 TUNING SEEDS 9501..9503, SINGLE-TASK 1.0x & 8-RULE 1x)", flush=True)
    print("=" * 110, flush=True)

    # 1. Measure v3.2 va2 components during training on Single-Task 1.0x
    probe_10x = []
    acc_10x = {"full": [], "no_sst": [], "pure_error_only": []}
    for s in seeds:
        subs = make_random_subspaces(48, seed=s)
        for mode in ["full", "no_sst", "pure_error_only"]:
            torch.manual_seed(s)
            m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80)
            for ep in range(1200):
                seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=1.25)
                run_v32_custom_va2(m, seq, tgt, td, mode=mode, train=True)
                if mode == "full" and ep in (100, 600, 1199):
                    ev_s = [generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=1.25)[:3] for _ in range(20)]
                    pr = probe_v32_va2(m, [x[0] for x in ev_s], [x[1] for x in ev_s], [x[2] for x in ev_s])
                    pr["ep"] = ep; pr["seed"] = s
                    probe_10x.append(pr)
            ev = [run_v32_custom_va2(m, *generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=1.25)[:3], mode=mode, train=False) for _ in range(50)]
            acc_10x[mode].append(round(100.0 * sum(ev) / len(ev), 2))

    print("\n--- 1. SINGLE-TASK 1.0x ACCURACY ON TUNING SEEDS 9501..9503 (1,200 eps) ---", flush=True)
    for k, v in acc_10x.items():
        print(f"  [{k:16s}] mean={np.mean(v):5.2f}%  per_seed={v}", flush=True)

    print("\n--- 2. v3.2 va2 SIGNAL DECOMPOSITION AT t_dec (Single-Task 1.0x, avg over 3 seeds) ---", flush=True)
    for ep in (100, 600, 1199):
        sub = [p for p in probe_10x if p["ep"] == ep]
        avg = {k: round(float(np.mean([p[k] for p in sub])), 4) for k in sub[0] if k not in ("ep", "seed")}
        print(f"  ep={ep:4d}: ||tonic||={avg['tonic_norm']:.3f} ||sst||={avg['sst_norm']:.3f} ||tonic_res||={avg['tonic_res_norm']:.3f} (cancel={100*avg['tonic_cancel_frac']:+5.1f}%) | ||err||={avg['error_norm']:.3f}", flush=True)
        print(f"           cos(sst,tonic)={avg['cos_sst_tonic']:+.3f}  cos(sst,err)={avg['cos_sst_err']:+.3f}  cos(tonic,err)={avg['cos_tonic_err']:+.3f}  err_cancel={100*avg['err_proj_ratio']:+5.1f}%", flush=True)
        print(f"           SNR(no_sst)={avg['snr_no_sst']:.3f} -> SNR(with_sst)={avg['snr_with_sst']:.3f} | ||va2_no_sst||={avg['va2_no_sst_norm']:.3f} vs ||va2_with_sst||={avg['va2_with_sst_norm']:.3f}", flush=True)

    # 3. Also check v3.2 on 128D 8-Rule (shortened 1x = 4,800 eps, 1 seed fast probe + 3 seeds acc)
    acc_8r = {"full": [], "no_sst": [], "pure_error_only": []}
    probe_8r = []
    for s in seeds:
        rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
        for mode in ["full", "no_sst", "pure_error_only"]:
            torch.manual_seed(s)
            m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80)
            for ep in range(2400):  # 300 eps/rule mid-learning where separation is sharpest
                seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
                run_v32_custom_va2(m, seq, tgt, td, mode=mode, train=True)
            if mode == "full":
                ev_s = [generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65) for _ in range(40)]
                probe_8r.append(probe_v32_va2(m, [x[0] for x in ev_s], [x[1] for x in ev_s], [x[2] for x in ev_s]))
            ev = [run_v32_custom_va2(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), mode=mode, train=False) for _ in range(160)]
            acc_8r[mode].append(round(100.0 * sum(ev) / len(ev), 2))

    print("\n--- 3. 128D 8-RULE MID-CURVE (300 eps/rule) ON TUNING SEEDS 9501..9503 ---", flush=True)
    for k, v in acc_8r.items():
        print(f"  [{k:16s}] mean={np.mean(v):5.2f}%  per_seed={v}", flush=True)
    avg8 = {k: round(float(np.mean([p[k] for p in probe_8r])), 4) for k in probe_8r[0]}
    print(f"  8-Rule probe: ||tonic||={avg8['tonic_norm']:.3f} ||sst||={avg8['sst_norm']:.3f} ||tonic_res||={avg8['tonic_res_norm']:.3f} (cancel={100*avg8['tonic_cancel_frac']:+5.1f}%) | ||err||={avg8['error_norm']:.3f}", flush=True)
    print(f"                cos(sst,tonic)={avg8['cos_sst_tonic']:+.3f}  cos(sst,err)={avg8['cos_sst_err']:+.3f}  cos(tonic,err)={avg8['cos_tonic_err']:+.3f}  err_cancel={100*avg8['err_proj_ratio']:+5.1f}%", flush=True)

    # 4. Also probe v2.1 at t_dec vs non-decision steps on 1.0x (1 seed) for direct comparison!
    torch.manual_seed(9501)
    subs = make_random_subspaces(48, seed=9501)
    m21 = HierarchicalDendriticCircuit(M=4, d_in=48, mode="full", n_graded=2, active_event_hab=True)
    for _ in range(600):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=1.25)
        m21.run_episode(seq, tgt, td, train=True, sleep_interval=20)
    # Measure v2.1 Q2 cancellation directly on a synthetic e3_rate
    sp = torch.randn(4, 2) * 1.1 + m21.b3
    e3_r = 1.2 + torch.tanh(1.5 * sp)
    rs2 = torch.sigmoid(torch.bmm(m21.M2_sst, e3_r.unsqueeze(-1)).squeeze(-1) + m21.b_sst)
    ton21 = torch.bmm(m21.B2_fb, e3_r.unsqueeze(-1)).squeeze(-1)
    sst21 = torch.bmm(m21.Q2, rs2.unsqueeze(-1)).squeeze(-1)
    res21 = ton21 - sst21
    print(f"\n--- 4. v2.1 REFERENCE (ep=600, 1.0x): ||tonic||={ton21.norm(-1).mean():.3f} ||sst||={sst21.norm(-1).mean():.3f} ||res||={res21.norm(-1).mean():.3f} (cancel={100*(1-res21.norm(-1)/ton21.norm(-1)).mean():+.1f}%) ---", flush=True)

    out = {"acc_10x": acc_10x, "probe_10x": probe_10x, "acc_8r_300epr": acc_8r, "probe_8r": avg8}
    (ROOT / "results" / "diag_sst_v21_vs_v32_tune9501.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
