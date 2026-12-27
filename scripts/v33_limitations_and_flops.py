"""
v3.3 Unified Limitations & Exact Compute Benchmark (zero version mixing!):
Runs on frozen v3.3 (v3.2 minus SST, graded_readout_gain=0.80, use_sst=False) on blind seeds 11001..11005:
  1. Exact v3.3 analytical FLOPs/ep (SST M2_sst/Q2 & Q2 sleep removed!) + 1-thread C++ & PyTorch ms/ep,
     and exact total-FLOPs ratio computed strictly from v3.3 Step 2 (11001..11010) once available.
  2. Poisson Clicks (Brunton et al. 2013; distractor=0.0 & 4.5x, 1x & 4x delay) on v3.3 (n=5 blind 11001..11005).
  3. Long-Delay 1x->16x Curriculum (zero-shot 16x vs step-timed homeo vs event-timed homeo vs scratch 16x)
     on v3.3 (n=5 blind 11001..11005).
  4. POPGym External Benchmark (RepeatFirstEasy, HigherLowerEasy, PositionOnlyCartPoleEasy; native step reward
     & collapsed 1-bit episodic reward, using locked tuned interfaces from protocol_stage3_popgym.json)
     on v3.3 (n=5 blind 11001..11005).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.poisson_clicks import make_poisson_clicks_subspaces, generate_poisson_clicks_episode
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from dendritic_learning.stats_utils import summarize_exact_t
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step4b_800eval_and_replay_arm import ReplayRoutedGRUHypercolumns
import popgym
from s3_popgym_3e1_eval import make_env, make_obs_projector, encode_obs_v3


# ---- 1. EXACT AUDITED v3.3 FLOPs & SINGLE-THREAD WALL TIME (SST REMOVED) ----
def analytical_flops_v33(T=19, d_in=128, H=38, n_cues=3):
    """
    Fully audited FLOPs (2 * MACs + elementwise trace/update ops) per training episode for v3.3 H=38
    (exact dimensions from CorticalHypercolumnNetworkV3 / dendritic_v3_kernel.cpp, use_sst=False)
    vs each routed GRU arm (separating PPO rollout + value head from supervised CE).
    """
    # Active v3.3 column dimensions:
    d_pyr, B, units_per_col, d3 = 16, 8, 20, 2
    n_branches = d_pyr * B                  # 128
    n_tree_feats = B + 6                    # 14 (8 branches + 6 trunks)
    col_feat_dim = 2 * n_tree_feats         # 28 (self + neighbor pyramid)
    d2 = d_pyr * units_per_col              # 320
    r_rank = 3

    # 1. Shared subspace router (cue detection + H*r*d_in dot products across ~n_cues steps + Oja/Gram-Schmidt):
    router_proj = n_cues * (2 * H * r_rank * d_in) + T * (2 * d_in)
    router_oja_gs = n_cues * (4 * r_rank * d_in + 2 * r_rank * r_rank * d_in)  # Oja + Gram-Schmidt orthonormalization
    router_total = router_proj + router_oja_gs

    # 2. v3.3 H=38 per-step forward + dendritic traces (NO SST):
    #   W1: [16, 8, 128] @ [128]       -> 2 * 128 * 128 = 32,768 FLOPs
    #   C_trunk: [16, 6, 8] @ [16, 8]  -> 2 * 16 * 6 * 8 = 1,536 FLOPs
    #   W2: [16, 20, 28] @ [16, 28]    -> 2 * 16 * 20 * 28 = 17,920 FLOPs
    #   W3: [2, 320] @ [320]           -> 2 * 2 * 320 = 1,280 FLOPs
    #   1-step WTA, sAHP, homeo, nonlinearities: ~4,500 FLOPs
    #   Three local dendritic trace tensors updated every step (P_W1, E_hebb_W1, E_hab_W1, each 128*128=16,384 floats):
    #     each does ret * trace + w * (slope * x) -> 3 FLOPs/elem * 3 traces = 9 * 16,384 = 147,456 FLOPs
    w1_step = 2 * n_branches * d_in
    trunk_step = 2 * d_pyr * 6 * B
    w2_step = 2 * d_pyr * units_per_col * col_feat_dim
    w3_step = 2 * d3 * d2
    traces_step = 9 * (n_branches * d_in)
    misc_step = 4500
    v33_step_total = w1_step + trunk_step + w2_step + w3_step + traces_step + misc_step

    # 3. v3.3 episode-end local credit & weight updates (1x per episode, NO Q2/SST):
    #   B2_fb: [320, 2] @ [2]           -> 2 * 320 * 2 = 1,280
    #   B1_fb: [16, 28, 20] @ [16, 20]  -> 2 * 16 * 28 * 20 = 17,920
    #   W1 update + L2 row-norm:        -> 5 * 16,384 = 81,920
    #   W2 update + mask:               -> 4 * 8,960  = 35,840
    #   W3/b2/b3 updates:               -> 4 * 640 + 2,000 = 4,560
    v33_upd_ep = 2 * d2 * d3 + 2 * d_pyr * col_feat_dim * units_per_col + 5 * (n_branches * d_in) + 4 * (d_pyr * units_per_col * col_feat_dim) + 4 * (d3 * d2) + 2000

    # 4. v3.3 amortized SWR sleep (every 20 episodes, 4 ripples * 128 bursts = 512 bursts; NO Q2 sleep loop!):
    #   Each burst computes W2 forward (2*8,960), B2 cov (2*640), B1 cov (2*8,960), W3/b3 (~1,280) -> ~38,400 FLOPs/burst
    n_bursts = 4 * 128
    v33_sleep_per_event = n_bursts * (2 * d_pyr * units_per_col * col_feat_dim + 2 * d_pyr * col_feat_dim * units_per_col + 4 * d3 * d2)
    v33_sleep_amort = v33_sleep_per_event / 20.0

    v33_total = router_total + T * v33_step_total + v33_upd_ep + v33_sleep_amort

    # 5. Routed GRU arms (exact forward GEMMs + gate ops + exact 1-layer BPTT backward + amortized Adam):
    #    Note: input x_t has requires_grad=False, so BPTT computes dW_ih, dW_hh, and dh_{t-1} (NOT dx_t!):
    #      Forward/step:  2*3*(d_in*h + h*h) + 20*h  (3 gates GEMMs + biases/sigmoid/tanh/mix)
    #      Backward/step: 2*3*(d_in*h + 2*h*h) + 20*h (dW_ih + dW_hh + dh_{t-1} + gate backprop)
    #      Adam/update:   14 * P_col FLOPs (grad-clip L2 norm 2P + m/v EMAs 7P + denom/update 5P),
    #                     amortized across col_batch B episodes per optimization pass.
    #    CE arm:  actor head (2*h MACs = 4*h fwd, 6*h bwd); n_passes * (fwd + bwd + adam/B)
    #    PPO arm: actor + critic heads (3*h MACs = 6*h fwd, 9*h bwd);
    #             1 rollout forward pass + n_passes * (fwd + bwd + adam/B)
    def gru_arm_flops(h, n_passes, col_batch, is_ppo=False):
        head_out = 3 if is_ppo else 2
        fwd_step = 2 * 3 * (d_in * h + h * h) + 20 * h
        bwd_step = 2 * 3 * (d_in * h + 2 * h * h) + 20 * h
        fwd_ep = T * fwd_step + 2 * head_out * h
        bwd_ep = T * bwd_step + 3 * head_out * h
        p_col = 3 * (d_in * h + h * h + 2 * h) + head_out * (h + 1)
        adam_per_pass_per_ep = (14.0 * p_col) / float(col_batch)
        rollout_fwd = fwd_ep if is_ppo else 0.0
        return router_total + rollout_fwd + n_passes * (fwd_ep + bwd_ep + adam_per_pass_per_ep)

    return {
        "T_mean": T,
        "v33_H38_flops_per_ep": int(round(v33_total)),
        "v33_H38_breakdown": {
            "router_and_orthonormalization": int(round(router_total)),
            "forward_and_3_traces_T_steps": int(round(T * v33_step_total)),
            "episode_end_local_update": int(round(v33_upd_ep)),
            "amortized_swr_sleep_1_in_20_no_sst": int(round(v33_sleep_amort)),
        },
        "gru_ce_h32_1pass_flops_per_ep": int(round(gru_arm_flops(32, 1, 16, is_ppo=False))),
        "gru_ce_h48_1pass_flops_per_ep": int(round(gru_arm_flops(48, 1, 48, is_ppo=False))),
        "gru_ce_h64_4pass_flops_per_ep": int(round(gru_arm_flops(64, 4, 32, is_ppo=False))),
        "gru_ppo_h64_2pass_noreplay_flops_per_ep": int(round(gru_arm_flops(64, 2, 48, is_ppo=True))),
        "gru_ppo_h64_4pass_replay_flops_per_ep": int(round(gru_arm_flops(64, 4, 48, is_ppo=True))),
    }


def benchmark_wall_time_v33(n_eps=480):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=9501)
    torch.manual_seed(9501)
    pool = [generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65) for _ in range(n_eps)]
    mean_T = float(np.mean([s.shape[0] for s, _, _ in pool]))

    m_cpp = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    t0 = time.perf_counter()
    for seq, tgt, td in pool:
        run_episode_v3_cpp(m_cpp, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    v33_cpp_ms = 1000.0 * (time.perf_counter() - t0) / n_eps

    m_py = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    t0 = time.perf_counter()
    for seq, tgt, td in pool:
        m_py.run_episode(seq, tgt, td, train=True, sleep_interval=20)
    v33_py_ms = 1000.0 * (time.perf_counter() - t0) / n_eps

    def bench_gru(h, sig, n_passes, col_batch=48):
        g = ReplayRoutedGRUHypercolumns(128, n_hyper=38, d_hid=h, lr=6e-3, signal=sig, col_batch=col_batch, n_passes=n_passes, seed=9501)
        t0 = time.perf_counter()
        for seq, tgt, td in pool:
            sq = seq[:, 0]
            cues = g._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = g._route(cues, train=True)
            if routed:
                h_home = g._home_column(cues, h_a)
                if h_home == h_a:
                    g._bufs[h_a].append((sq, td, int(tgt[0].item())))
                    g.ep_count[h_a] += 1
                    g._update_router(cues, h_home)
                    if len(g._bufs[h_a]) >= g.col_batch:
                        g._flush_col(h_a)
                else:
                    g._update_router(cues, h_home)
        for h_i in range(g.H):
            if g._bufs[h_i]:
                g._flush_col(h_i)
        return 1000.0 * (time.perf_counter() - t0) / n_eps

    return {
        "n_eps_timed": n_eps,
        "mean_T": round(mean_T, 2),
        "v33_H38_cpp_1thread_ms_per_ep": round(v33_cpp_ms, 3),
        "v33_H38_pytorch_1thread_ms_per_ep": round(v33_py_ms, 3),
        "gru_h32_ce_1pass_B16_ms_per_ep": round(bench_gru(32, "ce", 1, 16), 3),
        "gru_h64_ce_4pass_B32_ms_per_ep": round(bench_gru(64, "ce", 4, 32), 3),
        "gru_h64_ppo_2pass_B48_ms_per_ep": round(bench_gru(64, "1bit_rl", 2, 48), 3),
        "gru_h64_ppo_4pass_B48_ms_per_ep": round(bench_gru(64, "1bit_rl", 4, 48), 3),
    }


# ---- 2. POISSON CLICKS ON v3.3 ----
def worker_poisson_v33(args):
    dist_amp, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_poisson_clicks_subspaces(48, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    for _ in range(2400):
        seq, tgt, td, *_ = generate_poisson_clicks_episode(4, subs, min_stim_steps=10, max_stim_steps=20, delay_min=3, delay_max=8, distractor_amp=dist_amp)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    ev1 = [run_episode_v3_cpp(m, *generate_poisson_clicks_episode(4, subs, min_stim_steps=10, max_stim_steps=20, delay_min=3, delay_max=8, distractor_amp=dist_amp)[:3], train=False, n_threads=1)[0] for _ in range(200)]
    ev4 = [run_episode_v3_cpp(m, *generate_poisson_clicks_episode(4, subs, min_stim_steps=10, max_stim_steps=20, delay_min=16, delay_max=32, distractor_amp=dist_amp)[:3], train=False, n_threads=1)[0] for _ in range(200)]
    return {"dist": dist_amp, "seed": seed, "acc_1x": round(100.0 * sum(ev1) / len(ev1), 2), "acc_4x_delay": round(100.0 * sum(ev4) / len(ev4), 2)}


# ---- 3. LONG-DELAY CURRICULUM ON v3.3 ----
def worker_long_delay_v33(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    eth = mode in ("v33_curr_event_homeo", "v33_scratch16x_event_homeo")
    m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False, event_timed_homeo=eth)

    def ev_d(mg, xg, n_ev=100):
        cs = [run_episode_v3_cpp(m, *generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=2.65)[:3], train=False, n_threads=1)[0] for _ in range(n_ev)]
        return round(100.0 * sum(cs) / len(cs), 2)

    if mode == "v33_scratch16x_event_homeo":
        for _ in range(2400):
            seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=48, max_gap=96, distractor_amp=2.65)
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        return {"mode": mode, "seed": seed, "1x": ev_d(3, 6), "16x": ev_d(48, 96)}

    for _ in range(2400):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    if mode != "v33_1x_only_zeroshot16x":
        for mg, xg in [(6, 12), (12, 24), (24, 48), (48, 96)]:
            for _ in range(400):
                seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
    return {"mode": mode, "seed": seed, "1x": ev_d(3, 6), "16x": ev_d(48, 96)}


# ---- 4. POPGYM ON v3.3 (EXACT v3.3: graded_readout_gain=0.80, use_sst=False) ----
@torch.no_grad()
def step_v33_popgym_episode(model, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=True, ep_seed=None):
    obs, _ = env.reset(seed=ep_seed)
    d_in, d_pyr, B, B_bin = model.d_in, model.d_pyr, model.B, model.n_bin
    h_a = 0
    W1_a, W2_a, W2m_a = model.W1[0, h_a], model.W2[0, h_a], model.W2_mask[0, h_a]
    b2_a, b2i_a, e2ema_a = model.b2[0, h_a], model.b2_init[0, h_a], model.e2_ema[0, h_a]
    W3_a, b3_a = model.W3[0, h_a], model.b3[0, h_a]
    B1_a, B2_a = model.B1_fb[0, h_a], model.B2_fb[0, h_a]
    th_a, lca_a = model.theta_v[0, h_a], model.latch_ca[0, h_a]

    ep_EW1 = torch.zeros_like(W1_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_EW2 = torch.zeros_like(W2_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_de2 = torch.zeros_like(b2_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_EW3 = torch.zeros_like(W3_a) if (train and reward_mode == "collapsed_1bit_episodic") else None
    ep_va3 = torch.zeros_like(b3_a) if (train and reward_mode == "collapsed_1bit_episodic") else None

    total_ret, done, n_steps = 0.0, False, 0
    while not done and n_steps < 250:
        x_t = encode_obs_v3(task_name, obs, W_obs, obs_gain=obs_gain).unsqueeze(0)
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        a_eff = 1.0 - r_eff
        a4, r4 = a_eff.unsqueeze(-1), r_eff.unsqueeze(-1)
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

        u_branch = torch.matmul(W1_a, x_t[0]).unsqueeze(0)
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
            model.latch_ca[0, h_a], model.theta_v[0, h_a] = lca_a, th_a

            x_rep = x_t.view(1, 1, 1, d_in)
            x_shunted = x_rep / ((0.75 + x_energy / 24.0) * (1.0 + 0.35 * v_depol.pow(2)).unsqueeze(-1))
            g1_exp = g1_bin.unsqueeze(-1)
            probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_depol[:, :, :B_bin] > 0.75 * th_a.unsqueeze(0)).float().unsqueeze(-1)
            ret_p = torch.cat([(1.0 - g1_exp) * eff_leak_4d, eff_leak_4d.expand(1, d_pyr, model.n_graded, 1)], dim=2)
            gr_act = (v_gr > 0.55).float().unsqueeze(-1)
            w_p = torch.cat([torch.maximum(g1_exp, probe_gate) * a4, (0.22 * (0.15 + 0.85 * gr_act)) * a4], dim=2)
            model.P_W1 = ret_p * model.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)
            model.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * model.E_hab_W1 + (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
            model.E_hebb_W1 = ret_p * model.E_hebb_W1 + torch.cat([g1_exp, 0.22 * gr_act], dim=2) * a4 * (torch.tanh(v_depol).unsqueeze(-1) * x_shunted)

        # v3.3 graded readout gain = 0.80
        m_clean = torch.cat([torch.tanh(2.5 * model.m1[:, :, :B_bin]), torch.tanh(0.80 * model.m1[:, :, B_bin:])], dim=-1)
        h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, model.C_trunk.T) - 1.35))
        slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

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
        act = int(torch.multinomial(probs, 1).item()) if train else int(logits_raw.argmax().item())

        obs, r_step, term, trunc, _ = env.step(act)
        r_f = float(r_step)
        total_ret += r_f
        done = bool(term or trunc)
        n_steps += 1

        if train:
            # v3.3: NO SST cancellation (use_sst=False)
            e3_rate = 1.2 + torch.tanh(1.5 * logits)
            va3 = F.one_hot(torch.tensor(act), num_classes=model.d3).float() - probs
            va2 = torch.matmul(B2_a, e3_rate + 2.8 * va3)
            d_e2 = va2 * slope2
            d_e2_col = d_e2.view(d_pyr, model.units_per_col)
            va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
            va_dend = va_col[:, :model.n_tree_feats] + torch.roll(va_col[:, model.n_tree_feats:], shifts=1, dims=0)
            va1_branch = va_dend[:, :B] + torch.matmul(va_dend[:, B:] * slope_trunk[0], model.C_trunk)

            EW1 = torch.clamp(va1_branch.unsqueeze(-1) * model.P_W1[0], -1.4, 1.4)
            EW2 = torch.clamp(torch.matmul(d_e2_col.unsqueeze(-1), col_feats[0].unsqueeze(-2)) * W2m_a, -1.0, 1.0)
            EW3 = torch.clamp(torch.outer(va3, e2), -1.0, 1.0)

            if reward_mode == "native_step_reward":
                rb, ds = model.r_bar[0, h_a].item(), model.dop_scale[0, h_a].item()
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
                ep_EW1 = 0.96 * ep_EW1 + EW1
                ep_EW2 = 0.96 * ep_EW2 + EW2
                ep_de2 = 0.96 * ep_de2 + torch.clamp(d_e2, -1.0, 1.0)
                ep_EW3 = 0.96 * ep_EW3 + EW3
                ep_va3 = 0.96 * ep_va3 + torch.clamp(va3, -1.0, 1.0)

    if train and reward_mode == "collapsed_1bit_episodic":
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
        model.W1[0, h_a], model.W2[0, h_a], model.b2[0, h_a] = W1_a, W2_a, b2_a
        model.W3[0, h_a], model.b3[0, h_a] = W3_a, b3_a
        model.ep_count += 1
        if model.ep_count % 20 == 0:
            model.run_unipolar_sleep_selected(torch.tensor([0], dtype=torch.long), n_ripples=4, burst_len=128)

    # Built-in SK sAHP reset wave (3 silent ITI steps)
    model.c_sahp = torch.clamp(model.c_sahp + 1.35, 0.0, 2.5)
    for _ in range(3):
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
        model.m1 = eff_leak * model.m1
        model.a_wta = (1.0 - 0.80 * r_eff) * model.a_wta
        if train:
            el4 = eff_leak.unsqueeze(-1)
            model.P_W1 = el4 * model.P_W1
            model.E_hebb_W1 = el4 * model.E_hebb_W1
            model.E_hab_W1 = (0.992 * (1.0 - 0.85 * r_eff.unsqueeze(-1))) * model.E_hab_W1
    return total_ret


def worker_popgym_v33(args):
    task_name, reward_mode, seed, obs_gain, lr_scale, n_train = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    env = make_env(task_name)
    W_obs, n_act = make_obs_projector(task_name, seed=seed, d_in=48)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d3=n_act, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    eval_cps = []
    for ep in range(1, n_train + 1):
        step_v33_popgym_episode(m, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=True, ep_seed=seed * 10000 + ep)
        if ep % 160 == 0:
            ev = [step_v33_popgym_episode(m, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=False, ep_seed=seed * 100000 + ep * 50 + k) for k in range(30)]
            eval_cps.append(sum(ev) / len(ev))
    fin = [step_v33_popgym_episode(m, env, task_name, W_obs, obs_gain, lr_scale, reward_mode, train=False, ep_seed=seed * 999999 + k) for k in range(50)]
    fin_m = sum(fin) / len(fin)
    eval_cps.append(fin_m)
    return {"task": task_name, "rmode": reward_mode, "seed": seed, "mmer": round(max(eval_cps), 4), "final": round(fin_m, 4)}


def main():
    t0 = time.time()
    seeds = list(range(11001, 11006))  # n=5 fresh blind seeds for limitations
    print("=" * 114, flush=True)
    print("v3.3 UNIFIED LIMITATIONS & EXACT COMPUTE (NO VERSION MIXING, BLIND SEEDS 11001..11005)", flush=True)
    print("=" * 114, flush=True)

    # 1. Exact v3.3 Compute (FLOPs & 1-thread wall time)
    wt = benchmark_wall_time_v33(n_eps=480)
    fl = analytical_flops_v33(T=int(round(wt["mean_T"])), d_in=128, H=38)
    print(f"\n--- 1. v3.3 PER-EPISODE COMPUTE (H=38, T_mean={wt['mean_T']}, SST REMOVED) ---", flush=True)
    print(f"  v3.3 H=38:  {fl['v33_H38_flops_per_ep']/1e6:.2f} MFLOPs/ep | C++ 1-thread: {wt['v33_H38_cpp_1thread_ms_per_ep']:.3f} ms/ep | PyTorch 1-thread: {wt['v33_H38_pytorch_1thread_ms_per_ep']:.3f} ms/ep", flush=True)
    print(f"  GRU h=32 CE 1-pass:  {fl['gru_ce_h32_1pass_flops_per_ep']/1e6:.2f} MFLOPs/ep ({wt['gru_h32_ce_1pass_B16_ms_per_ep']:.3f} ms/ep)", flush=True)
    print(f"  GRU h=64 CE 4-pass:  {fl['gru_ce_h64_4pass_flops_per_ep']/1e6:.2f} MFLOPs/ep ({wt['gru_h64_ce_4pass_B32_ms_per_ep']:.3f} ms/ep)", flush=True)
    print(f"  GRU h=64 PPO 2-pass: {fl['gru_ppo_h64_2pass_noreplay_flops_per_ep']/1e6:.2f} MFLOPs/ep ({wt['gru_h64_ppo_2pass_B48_ms_per_ep']:.3f} ms/ep)", flush=True)
    print(f"  GRU h=64 PPO 4-pass: {fl['gru_ppo_h64_4pass_replay_flops_per_ep']/1e6:.2f} MFLOPs/ep ({wt['gru_h64_ppo_4pass_B48_ms_per_ep']:.3f} ms/ep)", flush=True)

    # 2 & 3. Poisson Clicks + Long-Delay Curriculum on v3.3 (12 C++ workers)
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        p_rows = list(ex.map(worker_poisson_v33, [(da, s) for da in [0.0, 2.65] for s in seeds]))
        ld_modes = ["v33_1x_only_zeroshot16x", "v33_curr_step_homeo", "v33_curr_event_homeo", "v33_scratch16x_event_homeo"]
        ld_rows = list(ex.map(worker_long_delay_v33, [(m, s) for m in ld_modes for s in seeds]))

    poisson_sum = {}
    print("\n--- 2. POISSON CLICKS ON v3.3 (n=5 blind 11001..11005) ---", flush=True)
    for da, lbl in [(0.0, "dist_0x"), (2.65, "dist_4.5x")]:
        rr = [r for r in p_rows if r["dist"] == da]
        poisson_sum[lbl] = {"acc_1x": summarize_exact_t([r["acc_1x"] for r in rr]), "acc_4x_delay": summarize_exact_t([r["acc_4x_delay"] for r in rr])}
        print(f"  [{lbl:10s}] 1x={poisson_sum[lbl]['acc_1x']['mean']:5.2f}% (CI {poisson_sum[lbl]['acc_1x']['t_ci95']}) | 4x_delay={poisson_sum[lbl]['acc_4x_delay']['mean']:5.2f}%", flush=True)

    ld_sum = {}
    print("\n--- 3. LONG-DELAY 1x->16x CURRICULUM ON v3.3 (n=5 blind 11001..11005) ---", flush=True)
    for m in ld_modes:
        rr = [r for r in ld_rows if r["mode"] == m]
        ld_sum[m] = {"1x": summarize_exact_t([r["1x"] for r in rr]), "16x": summarize_exact_t([r["16x"] for r in rr])}
        print(f"  [{m:28s}] 1x={ld_sum[m]['1x']['mean']:5.2f}% | 16x={ld_sum[m]['16x']['mean']:5.2f}% (CI {ld_sum[m]['16x']['t_ci95']})", flush=True)

    # 4. POPGym on v3.3 (using locked interface configs from s3_popgym_3e1_blind8006.json, 20 workers)
    pg_ref = json.loads((ROOT / "results" / "s3_popgym_3e1_blind8006.json").read_text(encoding="utf-8"))["tuned_interfaces"]
    tasks = ["RepeatFirstEasy", "HigherLowerEasy", "PositionOnlyCartPoleEasy"]
    pg_jobs = []
    for tname in tasks:
        for rmode in ["native_step_reward", "collapsed_1bit_episodic"]:
            cfg = pg_ref[tname][rmode]
            for s in seeds:
                pg_jobs.append((tname, rmode, s, cfg["obs_gain"], cfg["lr_scale"], 1280))
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        pg_rows = list(ex.map(worker_popgym_v33, pg_jobs))

    pg_sum = {}
    print("\n--- 4. POPGYM ON v3.3 (1,280 eps, n=5 blind 11001..11005) ---", flush=True)
    for tname in tasks:
        pg_sum[tname] = {}
        for rmode in ["native_step_reward", "collapsed_1bit_episodic"]:
            rr = [r for r in pg_rows if r["task"] == tname and r["rmode"] == rmode]
            ms, fs = summarize_exact_t([r["mmer"] for r in rr]), summarize_exact_t([r["final"] for r in rr])
            pg_sum[tname][rmode] = {"mmer": ms, "final_return": fs}
            print(f"  [{tname:24s} | {rmode:23s}] MMER={ms['mean']:+.3f} (CI {ms['t_ci95']}) | Final={fs['mean']:+.3f}", flush=True)

    out = {
        "model": "v3.3 (v3.2 minus SST)",
        "blind_seeds": seeds,
        "compute_v33": {"wall_time_1thread": wt, "analytical_flops": fl},
        "poisson_clicks_v33": poisson_sum,
        "long_delay_curriculum_v33": ld_sum,
        "popgym_v33": pg_sum,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_limitations_and_flops_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved v3.3 limitations & FLOPs in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
