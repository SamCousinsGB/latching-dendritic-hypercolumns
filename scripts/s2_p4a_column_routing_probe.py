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

from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology
from s2_p4a_scaling_probe import (
    summarize,
    make_multirule_128d_bank,
    generate_multirule_128d_episode,
    compute_update_snr,
)

torch.set_num_threads(8)


class SparseRoutedDendriticCircuit:
    """
    Stage 2 v3 Architecture Candidate: Cortical k-WTA Column-Routed Dendritic Circuit.
    Inspired by Numenta Active Dendrites (Iyer et al., 2022), Context-Dependent Gating (Masse et al., PNAS 2018),
    and Cortical PV-Basket k-WTA Column Routing with Local Homeostatic Load Balancing:
      - Each column c in 0..d_pyr-1 accumulates local cue-resonance score M_c (ignoring silent noise & 4.5x distractors).
      - Top-k columns (k_active = min(16, d_pyr)) win lateral competition using M_c + homeostatic b_route[c].
      - ONLY the k_active winning columns compute L2/3 readout, contribute to logits, and update/decay synapses.
      - Idle columns (1 - k_active/d_pyr, up to 93.75% at 1M params) are 100% write-protected (zero update, zero decay).
      - Zero external task IDs, zero backpropagation, zero weight transport, zero replay buffer.
    """

    def __init__(
        self,
        M=4,
        d_in=48,
        d_pyr=16,
        units_per_col=20,
        k_active=16,
        B=8,
        n_graded=2,
        w2_density=0.50,
        use_1step_wta=False,
        feedback_signal="1bit_rl",
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.units_per_col = units_per_col
        self.k_active = min(k_active, d_pyr)
        self.B = B
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.w2_density = w2_density
        self.use_1step_wta = use_1step_wta
        self.feedback_signal = feedback_signal
        self.device = device

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats
        self.d2 = d_pyr * units_per_col
        self.d2_active = self.k_active * units_per_col
        self.d3 = 2
        self.d_sst = 16

        # Exact fan-in muP scaling based on ACTIVE readout width d2_active (invariant as d_pyr scales!)
        self.w3_lr = 0.022 * (320.0 / float(self.d2_active))
        self.b1_width_scale = math.sqrt(20.0 / float(units_per_col))

        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)
        W1 = torch.randn(M, d_pyr, B, d_in, device=device)
        self.W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)

        self.W2_mask = (torch.rand(M, d_pyr, units_per_col, self.col_feat_dim, device=device) < w2_density).float()
        self.B1_mask = self.W2_mask.transpose(-1, -2)
        self.B1_col_active = self.B1_mask.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)

        fan_in = w2_density * self.col_feat_dim
        self.W2 = (torch.randn(M, d_pyr, units_per_col, self.col_feat_dim, device=device) * (2.20 / math.sqrt(fan_in))) * self.W2_mask
        self.b2 = torch.linspace(-1.40, -0.30, units_per_col, device=device).view(1, 1, units_per_col).expand(M, d_pyr, -1).clone()
        self.b2_init = self.b2.clone()
        self.e2_ema = torch.sigmoid(2.2 * self.b2).clone()

        # Store W3, B2_fb, Q2 in column-indexed layout [M, d_pyr, ...] for O(k_active) sparse gather/scatter!
        self.W3 = torch.randn(M, d_pyr, self.d3, units_per_col, device=device) * (0.25 / math.sqrt(self.d2_active))
        self.b3 = torch.zeros(M, self.d3, device=device)

        self.B1_fb = (torch.randn(M, d_pyr, self.col_feat_dim, units_per_col, device=device) * (self.b1_width_scale / math.sqrt(self.d2_active))) * self.B1_mask
        self.B2_fb = torch.randn(M, d_pyr, units_per_col, self.d3, device=device) * (0.45 / math.sqrt(self.d3))

        self.M2_sst = torch.randn(M, self.d_sst, self.d3, device=device) * (1.2 / math.sqrt(self.d3))
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1).clone()
        self.Q2 = torch.zeros(M, d_pyr, units_per_col, self.d_sst, device=device)

        # Per-column local context routing prototype (self-organizing competitive column key)
        # Matches incoming cue subspaces cleanly without task IDs; only winning columns update their key!
        K_col = torch.randn(M, d_pyr, d_in, device=device)
        self.K_col = K_col / (K_col.norm(dim=-1, keepdim=True) + 1e-6)
        self.col_res = torch.zeros(M, d_pyr, device=device)
        self.col_cue_sum = torch.zeros(M, d_pyr, d_in, device=device)
        self.target_col_rate = float(self.k_active) / float(self.d_pyr)
        self.col_usage_ema = torch.full((M, d_pyr), self.target_col_rate, device=device)
        self.b_route = torch.zeros(M, d_pyr, device=device)

        self.theta_v = torch.full((M, d_pyr, 1), 0.64, device=device)
        self.ca_decay = 0.97
        bin_frac = self.n_bin / float(B)
        self.target_latch_ca = (3.0 * bin_frac / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca = torch.full((M, d_pyr, 1), self.target_latch_ca, device=device)

        self.ema_bg_energy = torch.full((M, 1, 1, 1), 2.0, device=device)
        self.ema_log_event = torch.full((M, 1, 1, 1), math.log(8.0), device=device)

        self.m1 = torch.zeros(M, d_pyr, B, device=device)
        self.a_wta = torch.full((M, d_pyr, B), 0.02, device=device)
        self.c_sahp = torch.zeros(M, 1, 1, device=device)
        self.P_W1 = torch.zeros_like(self.W1)
        self.E_W1 = torch.zeros_like(self.W1)
        self.E_hebb_W1 = torch.zeros_like(self.W1)
        self.E_hab_W1 = torch.zeros_like(self.W1)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.ep_count = 0
        self.total_col_updates = 0
        self.total_col_slots = 0

        self.run_unipolar_sleep(n_ripples=12, burst_len=128)

    def count_active_forward_params(self):
        w1 = self.d_pyr * self.B * self.d_in
        kcol = self.d_pyr * self.d_in if self.k_active < self.d_pyr else 0
        w2 = int(self.W2_mask[0].sum().item())
        b2 = self.d2
        w3 = self.d3 * self.d2
        b3 = self.d3
        th = self.d_pyr
        return w1 + kcol + w2 + b2 + w3 + b3 + th

    def run_unipolar_sleep(self, n_ripples=4, burst_len=128, active_cols=None):
        """
        Zero-buffer strictly non-negative SWR sleep alignment.
        When active_cols ([M, k]) is provided, aligns ONLY those columns in O(k) time!
        """
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_b2_rms = 0.45 / math.sqrt(self.d3)
        target_b1_rms = (2.20 / math.sqrt(self.w2_density * self.col_feat_dim)) * self.b1_width_scale
        sleep_lr = 0.35

        if active_cols is None:
            # Initial full-network alignment
            for _ in range(n_ripples):
                n2_s = F.relu(torch.randn(self.d_pyr, self.units_per_col, R, device=self.device) + 0.25)
                n2_ac = n2_s - n2_s.mean(dim=-1, keepdim=True)
                o3 = torch.matmul(self.W3, n2_s.unsqueeze(0))  # [M, d_pyr, 2, R]
                o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
                cov_b2 = torch.matmul(n2_ac.unsqueeze(0), o3_ac.transpose(-1, -2)) * inv_r  # [M, d_pyr, u, 2]
                cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
                self.B2_fb = torch.clamp((1.0 - sleep_lr) * self.B2_fb + sleep_lr * (cov_b2 * (target_b2_rms / cov_b2_rms)), -3.0, 3.0)

                r_col = F.relu(torch.randn(self.d_pyr, self.col_feat_dim, R, device=self.device) + 0.25)
                r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
                o2 = torch.matmul(self.W2, r_col.unsqueeze(0))
                o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
                cov_b1 = (torch.matmul(r_ac.unsqueeze(0), o2_ac.transpose(-1, -2)) * inv_r) * self.B1_mask
                cov_b1_rms = (cov_b1.pow(2).sum(dim=(-2, -1), keepdim=True) / self.B1_col_active).sqrt() + 1e-6
                self.B1_fb = torch.clamp(((1.0 - sleep_lr) * self.B1_fb + sleep_lr * (cov_b1 * (target_b1_rms / cov_b1_rms))) * self.B1_mask, -3.0, 3.0) * self.B1_mask

            for _ in range(n_ripples * 3):
                spont_logits = torch.randn(self.M, self.d3, device=self.device) * 1.1 + self.b3
                e3_s = 1.2 + torch.tanh(1.5 * spont_logits)  # [M, 2]
                rs2_s = torch.sigmoid(torch.bmm(self.M2_sst, e3_s.unsqueeze(-1)).squeeze(-1) + self.b_sst)  # [M, d_sst]
                va2_s = torch.matmul(self.B2_fb, e3_s.view(self.M, 1, self.d3, 1)).squeeze(-1) - torch.matmul(self.Q2, rs2_s.view(self.M, 1, self.d_sst, 1)).squeeze(-1)
                rs2_n = rs2_s.pow(2).sum(dim=-1).view(self.M, 1, 1, 1) + 1.0
                dQ2_s = (va2_s.unsqueeze(-1) * rs2_s.view(self.M, 1, 1, self.d_sst)) / rs2_n - 0.002 * self.Q2
                self.Q2 = torch.clamp(self.Q2 + 0.40 * dQ2_s, -6.0, 6.0)
        else:
            # Fast O(k_active) sleep alignment strictly on recently active columns!
            b_idx = torch.arange(self.M, device=self.device).unsqueeze(1)  # [M, 1]
            k = active_cols.shape[1]
            W3_a = self.W3[b_idx, active_cols]        # [M, k, 2, u]
            B2_a = self.B2_fb[b_idx, active_cols]     # [M, k, u, 2]
            W2_a = self.W2[b_idx, active_cols]        # [M, k, u, 64]
            B1_a = self.B1_fb[b_idx, active_cols]     # [M, k, 64, u]
            B1m_a = self.B1_mask[b_idx, active_cols]  # [M, k, 64, u]
            B1c_a = self.B1_col_active[b_idx, active_cols]
            Q2_a = self.Q2[b_idx, active_cols]        # [M, k, u, d_sst]

            for _ in range(n_ripples):
                n2_s = F.relu(torch.randn(k, self.units_per_col, R, device=self.device) + 0.25)
                n2_ac = n2_s - n2_s.mean(dim=-1, keepdim=True)
                o3 = torch.matmul(W3_a, n2_s.unsqueeze(0))
                o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
                cov_b2 = torch.matmul(n2_ac.unsqueeze(0), o3_ac.transpose(-1, -2)) * inv_r
                cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
                B2_a = torch.clamp((1.0 - sleep_lr) * B2_a + sleep_lr * (cov_b2 * (target_b2_rms / cov_b2_rms)), -3.0, 3.0)

                r_col = F.relu(torch.randn(k, self.col_feat_dim, R, device=self.device) + 0.25)
                r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
                o2 = torch.matmul(W2_a, r_col.unsqueeze(0))
                o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
                cov_b1 = (torch.matmul(r_ac.unsqueeze(0), o2_ac.transpose(-1, -2)) * inv_r) * B1m_a
                cov_b1_rms = (cov_b1.pow(2).sum(dim=(-2, -1), keepdim=True) / B1c_a).sqrt() + 1e-6
                B1_a = torch.clamp(((1.0 - sleep_lr) * B1_a + sleep_lr * (cov_b1 * (target_b1_rms / cov_b1_rms))) * B1m_a, -3.0, 3.0) * B1m_a

            for _ in range(n_ripples * 3):
                spont_logits = torch.randn(self.M, self.d3, device=self.device) * 1.1 + self.b3
                e3_s = 1.2 + torch.tanh(1.5 * spont_logits)
                rs2_s = torch.sigmoid(torch.bmm(self.M2_sst, e3_s.unsqueeze(-1)).squeeze(-1) + self.b_sst)
                va2_s = torch.matmul(B2_a, e3_s.view(self.M, 1, self.d3, 1)).squeeze(-1) - torch.matmul(Q2_a, rs2_s.view(self.M, 1, self.d_sst, 1)).squeeze(-1)
                rs2_n = rs2_s.pow(2).sum(dim=-1).view(self.M, 1, 1, 1) + 1.0
                dQ2_s = (va2_s.unsqueeze(-1) * rs2_s.view(self.M, 1, 1, self.d_sst)) / rs2_n - 0.002 * Q2_a
                Q2_a = torch.clamp(Q2_a + 0.40 * dQ2_s, -6.0, 6.0)

            self.B2_fb[b_idx, active_cols] = B2_a
            self.B1_fb[b_idx, active_cols] = B1_a
            self.Q2[b_idx, active_cols] = Q2_a

    def _compute_branch_wta(self, v_bin, occ_bin, a_eff):
        volt_exceed = F.relu(v_bin - self.theta_v)
        surprise_open = torch.sigmoid(-4.0 + 15.0 * volt_exceed - 8.0 * occ_bin)
        avail_score = -4.5 * occ_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * self.theta_v)) + self.cable_offset[:, :, :self.n_bin] - 0.75
        if self.use_1step_wta:
            # 1-step closed-form competitive shunting gate (replaces 7-step Grossberg ODE)
            drive = torch.sigmoid(3.5 * avail_score)
            w_sharp = F.softmax(6.5 * avail_score, dim=-1)
            a_bin = drive * torch.clamp(w_sharp * 1.45, 0.0, 1.0)
            self.a_wta[:, :, :self.n_bin] = a_bin
        else:
            drive = torch.sigmoid(3.5 * avail_score)
            a_bin = self.a_wta[:, :, :self.n_bin]
            for _ in range(7):
                gaba_others = a_bin.sum(dim=-1, keepdim=True) - a_bin
                net_gain = F.relu(1.0 + 1.25 * a_bin - 1.85 * gaba_others)
                a_bin = a_bin + 0.30 * (torch.clamp(drive * net_gain, 0.0, 1.0) - a_bin)
            self.a_wta[:, :, :self.n_bin] = a_bin
        return a_eff * (surprise_open * a_bin)

    def run_episode(self, seq, target, t_dec, train=True, sleep_interval=20, return_dw_stats=False):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        B_bin = self.n_bin
        k = self.k_active
        sparse_routing = (k < d_pyr)
        b_idx = torch.arange(M, device=self.device).unsqueeze(1)
        T = len(seq)

        correct = None
        dw_stats = None
        active_cols = None
        col_mask = None  # [M, d_pyr]

        # Pre-reset episode routing accumulator smoothly via sAHP (no hard external reset!)
        for t in range(T):
            x_t = seq[t]
            is_dec = (t == t_dec)

            c4 = self.c_sahp.pow(4)
            r_eff = c4 / (c4 + 0.05)
            self.c_sahp = 0.56 * self.c_sahp
            a_eff = 1.0 - r_eff
            a4 = a_eff.unsqueeze(-1)
            r4 = r_eff.unsqueeze(-1)
            eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
            eff_leak_4d = eff_leak.unsqueeze(-1)

            # Input energy & cue-event detector (ignores silent noise and 4.5x loud distractors!)
            x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
            x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
            if train:
                bg_alpha = torch.where(x_energy < self.ema_bg_energy, 0.05, 0.005) * a4
                self.ema_bg_energy = (1.0 - bg_alpha) * self.ema_bg_energy + bg_alpha * x_energy
                is_event = (x_energy > 2.2 * self.ema_bg_energy).float() * a4
                self.ema_log_event = (1.0 - 0.01 * is_event) * self.ema_log_event + (0.01 * is_event) * torch.log(x_energy)
            else:
                is_event = (x_energy > 2.2 * self.ema_bg_energy).float() * a4

            event_ref = torch.exp(self.ema_log_event)
            volley_excess = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
            v2_ex = volley_excess.pow(2)
            hill_gain = v2_ex / (v2_ex + 0.10)
            is_cue_event = (is_event * (1.0 - hill_gain)).view(M, 1)  # [M, 1], ~1 on true cues, ~0 on noise & 4.5x distractors!

            # Accumulate per-column cue-subspace resonance (using |K_col . x_unit| so +/- cue signs route to the SAME column!)
            x_unit = x_t / x_norm.view(M, 1)  # [M, d_in]
            if sparse_routing:
                match_now = torch.bmm(self.K_col, x_unit.unsqueeze(-1)).squeeze(-1).abs()  # [M, d_pyr]
                self.col_res = eff_leak.squeeze(-1) * self.col_res + is_cue_event * match_now
                # Also accumulate unsigned cue energy vector (or first-cue aligned vector) for local key Hebbian update
                cue_sign = torch.bmm(self.K_col, x_unit.unsqueeze(-1)).squeeze(-1).sign()
                cue_sign = torch.where(cue_sign == 0.0, torch.ones_like(cue_sign), cue_sign)
                self.col_cue_sum = eff_leak.squeeze(-1).unsqueeze(-1) * self.col_cue_sum + (is_cue_event * cue_sign).unsqueeze(-1) * x_unit.unsqueeze(1)

            # Determine active columns ONCE when the first cue arrives OR dynamically via Top-k of col_res + b_route!
            # Wait: routing dynamically on Top-k at t_dec means W1 runs on all columns during sensory steps,
            # while ONLY the Top-k winning columns run L2/3 readout AND receive ANY plasticity/decay!
            u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
            v_depol = F.relu(u_branch)
            branch_drive = torch.tanh(0.85 * v_depol)
            branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

            branch_occ = self.m1
            self.a_wta = (1.0 - 0.80 * r_eff) * self.a_wta
            v_bin = v_depol[:, :, :B_bin]
            occ_bin = branch_occ[:, :, :B_bin]
            g1_bin = self._compute_branch_wta(v_bin, occ_bin, a_eff)

            m_bin = (1.0 - g1_bin) * (eff_leak * self.m1[:, :, :B_bin]) + g1_bin * branch_drive[:, :, :B_bin]
            v_gr = v_depol[:, :, B_bin:]
            gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(eff_leak * self.m1[:, :, B_bin:] + a_eff * (0.22 * gr_drive), 0.0, 1.8)
            self.m1 = torch.cat([m_bin, m_gr], dim=-1)

            # Select active columns at every step if not sparse, or at t_dec via Top-k(col_res + b_route)
            if train:
                x_rep = x_t.view(M, 1, 1, d_in)
                pv_div = 0.75 + x_energy / 24.0
                self_shunt = 1.0 + 0.35 * v_depol.pow(2)
                x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))

                g1_bin_exp = g1_bin.unsqueeze(-1)
                probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_bin > 0.75 * self.theta_v).float().unsqueeze(-1)
                ret_bin = (1.0 - g1_bin_exp) * eff_leak_4d
                w_p_bin = torch.maximum(g1_bin_exp, probe_gate) * a4
                gr_active = (v_gr > 0.55).float().unsqueeze(-1)
                ret_gr = eff_leak_4d.expand(M, d_pyr, self.n_graded, 1)
                w_p_gr = (0.22 * (0.15 + 0.85 * gr_active)) * a4
                ret_p = torch.cat([ret_bin, ret_gr], dim=2)
                w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
                self.P_W1 = ret_p * self.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)

                hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
                self.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * self.E_hab_W1 + hab_tag

                hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
                w_hebb = torch.cat([g1_bin_exp, 0.22 * gr_active], dim=2) * a4
                self.E_hebb_W1 = ret_p * self.E_hebb_W1 + w_hebb * hebb_tag

                # Track per-tree latches temporarily during the episode (only applied to theta_v of winning columns!)
                latched_bin = (g1_bin > 0.30).float()
                if not sparse_routing:
                    self.latch_ca = self.ca_decay * self.latch_ca + a_eff * latched_bin.sum(dim=-1, keepdim=True)
                    self.theta_v = torch.clamp(self.theta_v + 0.00025 * a_eff * (self.latch_ca - self.target_latch_ca), 0.35, 2.40)

            if is_dec:
                # 1. Cortical k-WTA Column Selection (PV Basket Lateral Inhibition + Homeostatic Load Balance)
                if sparse_routing:
                    # During training include b_route for load balancing; during eval use pure learned resonance col_res!
                    route_score = self.col_res + (self.b_route if train else 0.0)
                    active_cols = torch.topk(route_score, k=k, dim=-1).indices  # [M, k]
                    col_mask = torch.zeros(M, d_pyr, device=self.device)
                    col_mask.scatter_(1, active_cols, 1.0)
                else:
                    active_cols = torch.arange(d_pyr, device=self.device).unsqueeze(0).expand(M, -1)
                    col_mask = torch.ones(M, d_pyr, device=self.device)

                # 2. Compute L2/3 readout STRICTLY on the k_active winning columns (O(k) compute!)
                m_clean = torch.tanh(2.5 * self.m1)  # [M, d_pyr, B]
                z_trunk = torch.matmul(m_clean, self.C_trunk.T) - 1.35
                h_trunk = torch.sigmoid(4.5 * z_trunk)
                slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
                soma_3d = torch.cat([m_clean, h_trunk], dim=-1)  # [M, d_pyr, 32]
                # Neighbor column inside the active k-subset (ring over active_cols -> preserves local 2-tree coincidence!)
                soma_act = soma_3d[b_idx, active_cols]  # [M, k, 32]
                col_feats_a = torch.cat([soma_act, torch.roll(soma_act, shifts=-1, dims=1)], dim=-1)  # [M, k, 64]

                W2_a = self.W2[b_idx, active_cols]          # [M, k, u, 64]
                W2m_a = self.W2_mask[b_idx, active_cols]
                b2_a = self.b2[b_idx, active_cols]          # [M, k, u]
                b2i_a = self.b2_init[b_idx, active_cols]
                e2ema_a = self.e2_ema[b_idx, active_cols]   # [M, k, u]
                W3_a = self.W3[b_idx, active_cols]          # [M, k, 2, u]
                B1_a = self.B1_fb[b_idx, active_cols]       # [M, k, 64, u]
                B2_a = self.B2_fb[b_idx, active_cols]       # [M, k, u, 2]
                Q2_a = self.Q2[b_idx, active_cols]          # [M, k, u, d_sst]

                vb2_a = torch.matmul(W2_a, col_feats_a.unsqueeze(-1)).squeeze(-1) + b2_a  # [M, k, u]
                sig2_a = torch.sigmoid(2.2 * vb2_a)
                if train:
                    e2ema_a = 0.88 * e2ema_a + 0.12 * sig2_a
                    self.e2_ema[b_idx, active_cols] = e2ema_a
                sfa2_a = sig2_a - e2ema_a
                e2_a = sfa2_a - sfa2_a.mean(dim=-1, keepdim=True)  # [M, k, u]
                slope2_a = 2.2 * sig2_a * (1.0 - sig2_a)

                logits_raw = torch.matmul(W3_a, e2_a.unsqueeze(-1)).squeeze(-1).sum(dim=1) + self.b3  # [M, 2]
                logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
                probs = F.softmax(logits, dim=-1)

                self.last_act = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
                correct = (self.last_act == target).float()

                if train:
                    # 3. Tonic SST cancellation & local apical error strictly on active k columns
                    e3_rate = 1.2 + torch.tanh(1.5 * logits)  # [M, 2]
                    rs2 = torch.sigmoid(torch.bmm(self.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst)  # [M, d_sst]
                    sst_inh_a = torch.matmul(Q2_a, rs2.view(M, 1, self.d_sst, 1)).squeeze(-1)  # [M, k, u]

                    # Update Q2 on tonic carrier before error pulse (matches inter-step SST tracking!)
                    va2_tonic_a = torch.matmul(B2_a, e3_rate.view(M, 1, self.d3, 1)).squeeze(-1) - sst_inh_a
                    rs2_n = rs2.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
                    dQ2_a = (va2_tonic_a.unsqueeze(-1) * rs2.view(M, 1, 1, self.d_sst)) / rs2_n - 0.002 * Q2_a
                    Q2_a = torch.clamp(Q2_a + 0.35 * dQ2_a, -6.0, 6.0)
                    sst_inh_a = torch.matmul(Q2_a, rs2.view(M, 1, self.d_sst, 1)).squeeze(-1)

                    if self.feedback_signal == "local_vector_err":
                        va3 = F.one_hot(target, num_classes=self.d3).float() - probs
                    else:
                        va3 = F.one_hot(self.last_act, num_classes=self.d3).float() - probs

                    u3_td = e3_rate + 2.8 * va3
                    va2_a = torch.matmul(B2_a, u3_td.view(M, 1, self.d3, 1)).squeeze(-1) - sst_inh_a
                    d_e2_a = va2_a * slope2_a  # [M, k, u]
                    va_col_a = torch.matmul(B1_a, d_e2_a.unsqueeze(-1)).squeeze(-1)  # [M, k, 64]
                    va_dend_a = va_col_a[:, :, : self.n_tree_feats] + torch.roll(va_col_a[:, :, self.n_tree_feats :], shifts=1, dims=1)
                    slp_tr_a = slope_trunk[b_idx, active_cols]  # [M, k, K]
                    va1_a = va_dend_a[:, :, :B] + torch.matmul(va_dend_a[:, :, B:] * slp_tr_a, self.C_trunk)  # [M, k, B]

                    # 4. Phasic Dopamine & WRITE-PROTECTED SPARSE SYNAPTIC UPDATES (ONLY active_cols!)
                    reward = correct * 2.0 - 1.0
                    dop = reward - self.r_bar
                    self.r_bar = 0.96 * self.r_bar + 0.04 * reward
                    self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop.abs().clamp(min=0.25)
                    warmup = min(1.0, (self.ep_count + 1) / 15.0)
                    if self.feedback_signal == "local_vector_err":
                        dop_norm = torch.full((M,), warmup, device=self.device)
                        dop_ltd = F.relu(-(reward - self.r_bar) / self.dop_scale)
                    else:
                        dop_norm = warmup * torch.clamp(dop / self.dop_scale, -1.5, 1.5)
                        dop_ltd = F.relu(-dop_norm)

                    d4 = dop_norm.view(M, 1, 1, 1)
                    d3 = dop_norm.view(M, 1, 1)
                    d2 = dop_norm.view(M, 1)

                    P_a = self.P_W1[b_idx, active_cols]        # [M, k, B, d_in]
                    Hebb_a = self.E_hebb_W1[b_idx, active_cols]
                    Hab_a = self.E_hab_W1[b_idx, active_cols]
                    W1_a = self.W1[b_idx, active_cols]

                    EW1_a = va1_a.unsqueeze(-1) * P_a
                    dW1_a = (
                        1.80 * (d4 * torch.clamp(EW1_a, -1.4, 1.4))
                        + 0.045 * (d4 * torch.clamp(Hebb_a, -1.2, 1.2))
                        - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(Hab_a, -1.5, 1.5))
                    )
                    EW2_a = torch.matmul(d_e2_a.unsqueeze(-1), col_feats_a.unsqueeze(-2)) * W2m_a
                    dW2_a = 0.28 * (d4 * torch.clamp(EW2_a, -1.0, 1.0)) * W2m_a

                    if return_dw_stats:
                        dw_stats = (dW1_a[0].detach().clone(), dW2_a[0].detach().clone())

                    # Update ONLY winning k columns (idle columns experience 0 update AND 0 decay!)
                    W1_a = W1_a + dW1_a
                    w_norms = W1_a.norm(dim=-1, keepdim=True) + 1e-6
                    W1_a = torch.clamp(W1_a * (0.92 + 0.08 * (2.0 / w_norms)), -3.5, 3.5)
                    W2_a = torch.clamp(0.9995 * W2_a + dW2_a, -4.5, 4.5) * W2m_a
                    b2_a = torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + 0.08 * (d3 * torch.clamp(d_e2_a, -1.0, 1.0)), -2.8, 2.8)
                    EW3_a = va3.view(M, 1, self.d3, 1) * e2_a.unsqueeze(2)  # [M, k, 2, u]
                    W3_a = torch.clamp(0.9985 * W3_a + self.w3_lr * (d4 * torch.clamp(EW3_a, -1.0, 1.0)), -5.0, 5.0)
                    self.b3 = torch.clamp(0.997 * self.b3 + 0.008 * (d2 * torch.clamp(va3, -1.0, 1.0)), -2.0, 2.0)

                    self.W1[b_idx, active_cols] = W1_a
                    self.W2[b_idx, active_cols] = W2_a
                    self.b2[b_idx, active_cols] = b2_a
                    self.W3[b_idx, active_cols] = W3_a
                    self.Q2[b_idx, active_cols] = Q2_a

                    # Update winning columns' local routing keys K_col (competitive Hebbian specialization!) + homeostatic b_route
                    if sparse_routing:
                        # Update theta_v ONLY on winning columns so idle columns never drift
                        m_a_latches = (self.m1[b_idx, active_cols, :B_bin] > 0.30).float().sum(dim=-1, keepdim=True)
                        lca_a = 0.90 * self.latch_ca[b_idx, active_cols] + m_a_latches
                        th_a = torch.clamp(self.theta_v[b_idx, active_cols] + 0.002 * (lca_a - (3.0 * (self.n_bin / float(B))) / 0.10), 0.35, 2.40)
                        self.latch_ca[b_idx, active_cols] = lca_a
                        self.theta_v[b_idx, active_cols] = th_a

                        # Competitive Hebbian update of winning columns' context keys K_col toward current cue subspace
                        K_a = self.K_col[b_idx, active_cols]  # [M, k, d_in]
                        cue_a = self.col_cue_sum[b_idx, active_cols]  # [M, k, d_in]
                        cue_n = cue_a.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        K_a = K_a + 0.08 * (cue_a / cue_n - K_a)
                        self.K_col[b_idx, active_cols] = K_a / (K_a.norm(dim=-1, keepdim=True) + 1e-6)

                        # Local homeostatic load balancing (prevents expert collapse without global auxiliary loss!)
                        self.col_usage_ema = 0.98 * self.col_usage_ema + 0.02 * col_mask
                        self.b_route = torch.clamp(self.b_route + 0.12 * (self.target_col_rate - col_mask), -1.5, 1.5)

                    self.total_col_updates += k
                    self.total_col_slots += d_pyr

                    self.ep_count += 1
                    if self.ep_count % sleep_interval == 0:
                        self.run_unipolar_sleep(n_ripples=4, burst_len=128, active_cols=active_cols if sparse_routing else None)

                self.c_sahp.fill_(1.0)

        return correct.mean().item(), dw_stats


def eval_task1(model, subs, M, n_eval=25, min_gap=3, max_gap=6):
    ev = []
    for _ in range(n_eval):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, d_in=48, min_gap=min_gap, max_gap=max_gap, distractor_amp=2.65)
        acc, _ = model.run_episode(seq, target, t_dec, train=False)
        ev.append(acc)
    return 100.0 * sum(ev) / len(ev)


def eval_task2(model, rules, M, n_eval=60):
    ev = []
    for _ in range(n_eval):
        seq, target, t_dec = generate_multirule_128d_episode(M, rules, d_in=128, distractor_amp=2.65)
        acc, _ = model.run_episode(seq, target, t_dec, train=False)
        ev.append(acc)
    return 100.0 * sum(ev) / len(ev)


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v3_p4a.json").read_text(encoding="utf-8"))
    seeds = proto["seed_partition"]["stage2_tuning_seeds"]  # 5001..5005
    scales = proto["p4a_preregistered_probe"]["scales_active_forward_params"]
    out_path = ROOT / "results" / "s2_p4a_column_routed_tune5001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116, flush=True)
    print("STAGE 2 P4a RE-TEST: CORTICAL k-WTA SPARSE COLUMN ROUTING (k_active=16) | SEEDS 5001..5005", flush=True)
    print("=" * 116, flush=True)

    res = {"strategy": "cortical_kwta_column_routing_k16", "seeds": seeds, "task1_48d_standard": {}, "task2_128d_capacity8x": {}}

    # TASK 1: Standard 48D 3-Event XOR (4.5x)
    for sc in scales:
        label = sc["label"]
        d_pyr, u = sc["d_in_48"]["d_pyr"], sc["d_in_48"]["u"]
        M = 4 if label != "S3_1M" else 2
        t0 = time.time()
        ep80s, a1s, a16s, snr1s, snr2s, curves = [], [], [], [], [], []
        n_params, write_frac = 0, 1.0
        for s in seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = SparseRoutedDendriticCircuit(M=M, d_in=48, d_pyr=d_pyr, units_per_col=u, k_active=16, feedback_signal="1bit_rl")
            n_params = m.count_active_forward_params()
            ep_to_80 = 1500
            hit80 = False
            dw1_buf, dw2_buf, cv = [], [], []
            for ep in range(1, 1501):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, d_in=48, distractor_amp=2.65)
                want_dw = (200 <= ep <= 300) and (ep % 5 == 0)
                _, dws = m.run_episode(seq, target, t_dec, train=True, return_dw_stats=want_dw)
                if dws is not None:
                    dw1_buf.append(dws[0]); dw2_buf.append(dws[1])
                if ep in (100, 200, 350, 500, 750, 1000, 1500):
                    g = eval_task1(m, subs, M, n_eval=20)
                    cv.append([ep, round(g, 1)])
                    if not hit80 and g >= 80.0:
                        ep_to_80 = ep
                        hit80 = True
            a1 = eval_task1(m, subs, M, n_eval=30, min_gap=3, max_gap=6)
            a16 = eval_task1(m, subs, M, n_eval=30, min_gap=48, max_gap=96)
            s1, _ = compute_update_snr(dw1_buf)
            s2, _ = compute_update_snr(dw2_buf)
            write_frac = m.total_col_updates / max(1, m.total_col_slots)
            ep80s.append(ep_to_80); a1s.append(a1); a16s.append(a16); snr1s.append(s1); snr2s.append(s2); curves.append(cv)

        res["task1_48d_standard"][label] = {
            "active_forward_params": n_params,
            "write_active_fraction": round(write_frac, 4),
            "ep_to_80": summarize(ep80s),
            "1x": summarize(a1s),
            "16x": summarize(a16s),
            "w1_update_snr": summarize(snr1s),
            "w2_update_snr": summarize(snr2s),
            "curves": curves,
            "elapsed_s": round(time.time() - t0, 1),
        }
        r = res["task1_48d_standard"][label]
        print(
            f"  [Task1 48D | {label:7s} ({n_params:9,d} params, write={100*write_frac:4.1f}%)] ep80={r['ep_to_80']['mean']:6.1f} | "
            f"1x={r['1x']['mean']:5.1f}% | 16x={r['16x']['mean']:5.1f}% | "
            f"SNR(W1={r['w1_update_snr']['mean']:.4f}, W2={r['w2_update_snr']['mean']:.4f}) ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # TASK 2: Capacity-Demanding 128D 8-Rule Simultaneous Interleaved Binding (eval @3000 exact Gate2 & @4800 full convergence)
    for sc in scales:
        label = sc["label"]
        d_pyr, u = sc["d_in_128"]["d_pyr"], sc["d_in_128"]["u"]
        M = 4 if label != "S3_1M" else 2
        t0 = time.time()
        acc3k, acc48k, curves = [], [], []
        n_params, write_frac = 0, 1.0
        for s in seeds:
            torch.manual_seed(s)
            rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
            m = SparseRoutedDendriticCircuit(M=M, d_in=128, d_pyr=d_pyr, units_per_col=u, k_active=16, feedback_signal="1bit_rl")
            n_params = m.count_active_forward_params()
            cv = []
            a3 = 50.0
            for ep in range(1, 4801):
                seq, target, t_dec = generate_multirule_128d_episode(M, rules, d_in=128, distractor_amp=2.65)
                m.run_episode(seq, target, t_dec, train=True)
                if ep in (1000, 2000, 3000, 4000, 4800):
                    g = eval_task2(m, rules, M, n_eval=60)
                    cv.append([ep, round(g, 1)])
                    if ep == 3000:
                        a3 = g
            a48 = eval_task2(m, rules, M, n_eval=80)
            write_frac = m.total_col_updates / max(1, m.total_col_slots)
            acc3k.append(a3); acc48k.append(a48); curves.append(cv)

        res["task2_128d_capacity8x"][label] = {
            "active_forward_params": n_params,
            "write_active_fraction": round(write_frac, 4),
            "acc_at_3000": summarize(acc3k),
            "acc_at_4800": summarize(acc48k),
            "curves": curves,
            "elapsed_s": round(time.time() - t0, 1),
        }
        r = res["task2_128d_capacity8x"][label]
        print(
            f"  [Task2 128D 8-Rule | {label:7s} ({n_params:9,d} params, write={100*write_frac:4.1f}%)] "
            f"@3k={r['acc_at_3000']['mean']:5.1f}% (+/-{r['acc_at_3000']['std']:4.1f}%) | "
            f"@4.8k={r['acc_at_4800']['mean']:5.1f}% (+/-{r['acc_at_4800']['std']:4.1f}%) | "
            f"seeds@3k={r['acc_at_3000']['per_seed']} ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Pre-Registered Gate 2 Evaluation (exact criteria from protocol_v3_p4a.json)
    t1_18 = res["task1_48d_standard"]["S1_18K"]
    t1_1m = res["task1_48d_standard"]["S3_1M"]
    param_decades = math.log10(t1_1m["active_forward_params"] / max(1.0, t1_18["active_forward_params"]))
    ep_ratio_per_decade = (t1_1m["ep_to_80"]["mean"] / max(1.0, t1_18["ep_to_80"]["mean"])) ** (1.0 / max(0.1, param_decades))
    crit_a = (ep_ratio_per_decade < 3.0) and (t1_1m["1x"]["mean"] >= 85.0)

    t2_18 = res["task2_128d_capacity8x"]["S1_18K"]["acc_at_3000"]["mean"]
    t2_100 = res["task2_128d_capacity8x"]["S2_100K"]["acc_at_3000"]["mean"]
    t2_1m = res["task2_128d_capacity8x"]["S3_1M"]["acc_at_3000"]["mean"]
    best_gain_3k = max(t2_100, t2_1m) - t2_18
    t2_18_48 = res["task2_128d_capacity8x"]["S1_18K"]["acc_at_4800"]["mean"]
    t2_100_48 = res["task2_128d_capacity8x"]["S2_100K"]["acc_at_4800"]["mean"]
    t2_1m_48 = res["task2_128d_capacity8x"]["S3_1M"]["acc_at_4800"]["mean"]
    crit_b = best_gain_3k >= 3.0

    snr_18 = max(1e-6, t1_18["w1_update_snr"]["mean"])
    snr_1m = max(1e-6, t1_1m["w1_update_snr"]["mean"])
    snr_drop_per_decade = (snr_18 / snr_1m) ** (1.0 / max(0.1, param_decades))
    crit_c = snr_drop_per_decade <= 10.0

    res["gate2_evaluation"] = {
        "param_decades": round(param_decades, 3),
        "ep80_ratio_per_decade": round(ep_ratio_per_decade, 3),
        "crit_a_sample_efficiency_pass": crit_a,
        "task2_gain_at_3k_over_18k": round(best_gain_3k, 2),
        "task2_gain_at_4.8k_over_18k": round(max(t2_100_48, t2_1m_48) - t2_18_48, 2),
        "crit_b_capacity_gain_pass": crit_b,
        "w1_snr_drop_per_decade": round(snr_drop_per_decade, 3),
        "crit_c_snr_pass": crit_c,
        "OVERALL_GATE2_PASS": bool(crit_a and crit_b and crit_c),
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n==> GATE 2 VERDICT (Cortical k-WTA Column Routing): {res['gate2_evaluation']}", flush=True)
    print(f"Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
