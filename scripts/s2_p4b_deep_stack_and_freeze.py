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
    make_adversarial_swapped_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology
from s2_p4a_scaling_probe import summarize

torch.set_num_threads(8)


class DeepDendriticStackV3:
    """
    Stage 2 P4b: Minimal 3-Equation Composable Deep Dendritic Stack (3 to 6 Layers Deep).
    Zero backpropagation, zero weight transport, zero skip-connection bypasses!

    Architecture:
      - Layer 1 (Sensory Dendritic Layer): 1-step closed-form WTA + NMDA plateau latches (6+2 hybrid) +
        active-event Volley Hab-LTD + SK sAHP internal reset + local oblique coincidence trunks.
      - Layers 2..L-1 (Deep Cortical Association Layers): strictly feedforward non-skip layers with
        negative-threshold sigmoid units, continuous SFA + local PV shunting, strictly separate
        unipolar SWR sleep-aligned feedback weights B_l, and local Martinotti SST tonic cancellation Q_l.
      - Layer L (Decision Readout): W_out -> logits -> 1-bit scalar dopamine RPE.

    Causal Credit Verification:
      Supports `freeze_deep_layers=True` (freezes Layer 1 + deep hidden layers at random init, training
      ONLY the top readout layer) to causally prove that credit propagates into and trains deep layers.
    """

    def __init__(
        self,
        M=8,
        d_in=48,
        d_pyr=16,
        B=8,
        n_graded=2,
        hidden_dims=(192, 128),  # Total depth = 1 (dendritic) + len(hidden_dims) + 1 (readout); e.g., len=1 -> 3L, len=4 -> 6L!
        d_out=2,
        freeze_deep_layers=False,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.hidden_dims = list(hidden_dims)
        self.n_hid = len(self.hidden_dims)
        self.total_depth = 1 + self.n_hid + 1
        self.d_out = d_out
        self.d_sst = 16
        self.freeze_deep_layers = freeze_deep_layers
        self.device = device

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K  # 32
        self.d1_out = d_pyr * self.n_tree_feats  # 512

        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)
        W1 = torch.randn(M, d_pyr, B, d_in, device=device)
        self.W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)
        self.W1_init = self.W1.clone()

        # Stack of deep hidden layers: dims[0]=d1_out -> hidden_dims[0] -> ... -> hidden_dims[-1] -> d_out
        self.layer_dims = [self.d1_out] + self.hidden_dims + [d_out]
        self.W_hid = []      # [M, d_next, d_prev]
        self.W_hid_init = []
        self.b_hid = []      # [M, d_next]
        self.b_hid_init = []
        self.e_ema = []      # [M, d_next]
        self.B_fb = []       # [M, d_prev, d_next] (strictly separate sleep-aligned feedback!)
        self.Q_sst = []      # [M, d_prev, d_sst] (local Martinotti SST tonic cancellation at each hidden layer!)
        self.M_sst = []      # [M, d_sst, d_next]
        self.b_sst = []      # [M, d_sst]

        for l in range(len(self.layer_dims) - 1):
            din_l = self.layer_dims[l]
            dout_l = self.layer_dims[l + 1]
            is_out = (l == len(self.layer_dims) - 2)
            gain = 0.28 if is_out else 2.20
            W = torch.randn(M, dout_l, din_l, device=device) * (gain / math.sqrt(din_l))
            if is_out:
                b = torch.zeros(M, dout_l, device=device)
            else:
                b = torch.linspace(-1.35, -0.35, dout_l, device=device).unsqueeze(0).expand(M, -1).clone()
            self.W_hid.append(W)
            self.W_hid_init.append(W.clone())
            self.b_hid.append(b)
            self.b_hid_init.append(b.clone())
            self.e_ema.append(torch.sigmoid(2.2 * b).clone())

            # Feedback matrix B_fb[l] maps layer (l+1) -> layer l
            b_gain = 0.55 if is_out else 1.80
            B_l = torch.randn(M, din_l, dout_l, device=device) * (b_gain / math.sqrt(dout_l))
            self.B_fb.append(B_l)

            # Only the top readout layer needs explicit SST tonic carrier cancellation (inner layers are zero-mean SFA!)
            if is_out:
                self.M_sst.append(torch.randn(M, self.d_sst, dout_l, device=device) * (1.2 / math.sqrt(dout_l)))
                self.b_sst.append(torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1).clone())
                self.Q_sst.append(torch.zeros(M, din_l, self.d_sst, device=device))
            else:
                self.M_sst.append(None); self.b_sst.append(None); self.Q_sst.append(None)

        self.theta_v = torch.full((M, d_pyr, 1), 0.64, device=device)
        self.ca_decay = 0.97
        self.target_latch_ca = (3.0 * (self.n_bin / float(B)) / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca = torch.full((M, d_pyr, 1), self.target_latch_ca, device=device)

        self.ema_bg_energy = torch.full((M, 1, 1, 1), 2.0, device=device)
        self.ema_log_event = torch.full((M, 1, 1, 1), math.log(8.0), device=device)

        self.m1 = torch.zeros(M, d_pyr, B, device=device)
        self.c_sahp = torch.zeros(M, 1, 1, device=device)
        self.P_W1 = torch.zeros_like(self.W1)
        self.E_hebb_W1 = torch.zeros_like(self.W1)
        self.E_hab_W1 = torch.zeros_like(self.W1)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.ep_count = 0
        self.last_layer_va_norms = [0.0] * len(self.W_hid)

        self.run_unipolar_sleep(n_ripples=16, burst_len=192)

    def count_params(self):
        tot = self.W1[0].numel() + self.d_pyr
        for W, b in zip(self.W_hid, self.b_hid):
            tot += W[0].numel() + b[0].numel()
        return tot

    def run_unipolar_sleep(self, n_ripples=4, burst_len=192):
        """Strictly unipolar (ReLU >= 0), zero-buffer local SWR covariance alignment at EVERY layer l=0..L-2."""
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        sleep_lr = 0.38
        n_layers = len(self.W_hid)

        for _ in range(n_ripples):
            for l in range(n_layers):
                din_l = self.layer_dims[l]
                dout_l = self.layer_dims[l + 1]
                is_out = (l == n_layers - 1)
                target_rms = (0.55 if is_out else 1.80) / math.sqrt(dout_l)

                z_pre = F.relu(torch.randn(din_l, R, device=self.device) + 0.25)
                z_ac = z_pre - z_pre.mean(dim=-1, keepdim=True)
                o_post = torch.matmul(self.W_hid[l], z_pre)  # [M, dout_l, R]
                o_ac = o_post - o_post.mean(dim=-1, keepdim=True)
                cov = torch.matmul(z_ac.unsqueeze(0), o_ac.transpose(-1, -2)) * inv_r  # [M, din_l, dout_l]
                rms = cov.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
                self.B_fb[l] = torch.clamp((1.0 - sleep_lr) * self.B_fb[l] + sleep_lr * (cov * (target_rms / rms)), -3.0, 3.0)

        # Calibrate top-layer Martinotti SST tonic cancellation
        l_top = n_layers - 1
        for _ in range(n_ripples * 3):
            spont_lg = torch.randn(self.M, self.d_out, device=self.device) * 1.1 + self.b_hid[l_top]
            e_s = 1.2 + torch.tanh(1.5 * spont_lg)
            rs = torch.sigmoid(torch.bmm(self.M_sst[l_top], e_s.unsqueeze(-1)).squeeze(-1) + self.b_sst[l_top])
            va_s = torch.bmm(self.B_fb[l_top], e_s.unsqueeze(-1)).squeeze(-1) - torch.bmm(self.Q_sst[l_top], rs.unsqueeze(-1)).squeeze(-1)
            rs_n = rs.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
            dQ = torch.bmm(va_s.unsqueeze(-1), rs.unsqueeze(1)) / rs_n - 0.002 * self.Q_sst[l_top]
            self.Q_sst[l_top] = torch.clamp(self.Q_sst[l_top] + 0.40 * dQ, -6.0, 6.0)

    def feedback_alignment_per_layer(self):
        scores = []
        for l in range(len(self.W_hid)):
            cos = F.cosine_similarity(
                self.B_fb[l].reshape(self.M, -1),
                self.W_hid[l].transpose(-1, -2).reshape(self.M, -1),
                dim=-1,
            ).mean().item()
            scores.append(round(cos, 3))
        return scores

    def weight_movement_per_layer(self):
        """Relative weight movement ||W_final - W_init|| / ||W_init|| at every layer (L1..L_out)."""
        moves = []
        w1_m = ((self.W1 - self.W1_init).reshape(self.M, -1).norm(dim=-1) / (self.W1_init.reshape(self.M, -1).norm(dim=-1) + 1e-6)).mean().item()
        moves.append(round(w1_m, 4))
        for W, Wi in zip(self.W_hid, self.W_hid_init):
            wm = ((W - Wi).reshape(self.M, -1).norm(dim=-1) / (Wi.reshape(self.M, -1).norm(dim=-1) + 1e-6)).mean().item()
            moves.append(round(wm, 4))
        return moves

    def run_episode(self, seq, target, t_dec, train=True, sleep_interval=20):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        B_bin = self.n_bin
        n_layers = len(self.W_hid)
        l_top = n_layers - 1
        T = len(seq)
        correct = None

        for t in range(T):
            x_t = seq[t]
            is_dec = (t == t_dec)

            # Equation 3: Endogenous SK sAHP internal reset
            c4 = self.c_sahp.pow(4)
            r_eff = c4 / (c4 + 0.05)
            self.c_sahp = 0.56 * self.c_sahp
            a_eff = 1.0 - r_eff
            a4 = a_eff.unsqueeze(-1)
            r4 = r_eff.unsqueeze(-1)
            eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
            eff_leak_4d = eff_leak.unsqueeze(-1)

            # Equation 1: Coincidence-gated dendritic plateau latch (1-step closed-form WTA!)
            u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
            v_depol = F.relu(u_branch)
            branch_drive = torch.tanh(0.85 * v_depol)
            branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

            occ_old = self.m1
            v_bin = v_depol[:, :, :B_bin]
            occ_bin = occ_old[:, :, :B_bin]
            volt_exceed = F.relu(v_bin - self.theta_v)
            surprise_open = torch.sigmoid(-4.0 + 15.0 * volt_exceed - 8.0 * occ_bin)
            avail_score = -4.5 * occ_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * self.theta_v)) + self.cable_offset[:, :, :B_bin] - 0.75
            drive = torch.sigmoid(3.5 * avail_score)
            w_comp = F.softmax(12.0 * avail_score, dim=-1)
            a_bin = drive * torch.clamp(w_comp * 1.05, 0.0, 1.0)
            g1_bin = a_eff * (surprise_open * a_bin)

            m_bin = (1.0 - g1_bin) * (eff_leak * occ_bin) + g1_bin * branch_drive[:, :, :B_bin]
            v_gr = v_depol[:, :, B_bin:]
            gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(eff_leak * occ_old[:, :, B_bin:] + a_eff * (0.22 * gr_drive), 0.0, 1.8)
            self.m1 = torch.cat([m_bin, m_gr], dim=-1)

            if train:
                latched_bin = (g1_bin > 0.30).float()
                self.latch_ca = self.ca_decay * self.latch_ca + a_eff * latched_bin.sum(dim=-1, keepdim=True)
                self.theta_v = torch.clamp(self.theta_v + 0.00025 * a_eff * (self.latch_ca - self.target_latch_ca), 0.35, 2.40)

                x_rep = x_t.view(M, 1, 1, d_in)
                x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
                x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
                pv_div = 0.75 + x_energy / 24.0
                self_shunt = 1.0 + 0.35 * v_depol.pow(2)
                x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))

                bg_alpha = torch.where(x_energy < self.ema_bg_energy, 0.05, 0.005) * a4
                self.ema_bg_energy = (1.0 - bg_alpha) * self.ema_bg_energy + bg_alpha * x_energy
                is_event = (x_energy > 2.2 * self.ema_bg_energy).float() * a4
                self.ema_log_event = (1.0 - 0.01 * is_event) * self.ema_log_event + (0.01 * is_event) * torch.log(x_energy)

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

                event_ref = torch.exp(self.ema_log_event)
                vex = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
                hill_gain = vex.pow(2) / (vex.pow(2) + 0.10)
                hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
                self.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * self.E_hab_W1 + hab_tag

                hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
                w_hebb = torch.cat([g1_bin_exp, 0.22 * gr_active], dim=2) * a4
                self.E_hebb_W1 = ret_p * self.E_hebb_W1 + w_hebb * hebb_tag

            # Deep Forward Pass through Layers 2..L (STRICTLY ZERO SKIP CONNECTIONS!)
            if train or is_dec:
                m_clean = torch.tanh(2.5 * self.m1)
                z_trunk = torch.matmul(m_clean, self.C_trunk.T) - 1.35
                h_trunk = torch.sigmoid(4.5 * z_trunk)
                slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
                h_cur = torch.cat([m_clean, h_trunk], dim=-1).reshape(M, self.d1_out)

                acts = [h_cur]
                slopes = []
                a_ema = 0.015 * a_eff.squeeze(-1)

                for l in range(n_layers):
                    vb = torch.bmm(self.W_hid[l], h_cur.unsqueeze(-1)).squeeze(-1) + self.b_hid[l]
                    if l < l_top:
                        sig = torch.sigmoid(2.2 * vb)
                        if train:
                            self.e_ema[l] = (1.0 - a_ema) * self.e_ema[l] + a_ema * sig
                        sfa = sig - self.e_ema[l]
                        # Local PV normalization keeps deep hidden activations zero-mean and O(1) across 6 layers!
                        h_next = sfa - sfa.mean(dim=-1, keepdim=True)
                        # Mild variance normalization across layer width prevents signal attenuation over 6 layers
                        h_std = h_next.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=0.15)
                        h_next = h_next * (0.28 / h_std)
                        slp = 2.2 * sig * (1.0 - sig)
                        acts.append(h_next)
                        slopes.append(slp)
                        h_cur = h_next
                    else:
                        logits_raw = vb
                        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
                        probs = F.softmax(logits, dim=-1)

                if train:
                    e_top_rate = 1.2 + torch.tanh(1.5 * logits)
                    rs = torch.sigmoid(torch.bmm(self.M_sst[l_top], e_top_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst[l_top])
                    sst_inh = torch.bmm(self.Q_sst[l_top], rs.unsqueeze(-1)).squeeze(-1)

                    if is_dec:
                        self.last_act = torch.multinomial(probs, 1).squeeze(-1)
                        correct = (self.last_act == target).float()

                        # Equation 2: Multi-Layer Apical Predictive Cancellation & Local Sleep-Aligned Feedback!
                        va_top = F.one_hot(self.last_act, num_classes=self.d_out).float() - probs
                        u_td = e_top_rate + 2.8 * va_top

                        # Propagate apical credit downward through B_fb[l_top] -> ... -> B_fb[0] -> W1 (ZERO W^T!)
                        deltas = [None] * n_layers
                        deltas[l_top] = va_top
                        va_prev = torch.bmm(self.B_fb[l_top], u_td.unsqueeze(-1)).squeeze(-1) - sst_inh
                        self.last_layer_va_norms[l_top] = round(va_top.abs().mean().item(), 5)

                        for l in range(l_top - 1, -1, -1):
                            # Layer-wise RMS gain normalization prevents vanishing/exploding apical credit across 6 layers!
                            va_rms = va_prev.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                            va_scaled = va_prev * (0.35 / va_rms)
                            d_l = va_scaled * slopes[l]
                            deltas[l] = d_l
                            self.last_layer_va_norms[l] = round(va_prev.abs().mean().item(), 5)
                            va_prev = torch.bmm(self.B_fb[l], d_l.unsqueeze(-1)).squeeze(-1)

                        # Project final layer-0 apical signal down oblique trunks onto W1 branches
                        va_dend = va_prev.view(M, d_pyr, self.n_tree_feats)
                        va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, self.C_trunk)
                        # Normalize va1 magnitude so W1 receives O(1) credit regardless of stack depth L=3..6!
                        va1_rms = va1_branch.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1e-4)
                        va1_branch = va1_branch * (0.35 / va1_rms)

                        # Phasic dopamine RPE
                        reward = correct * 2.0 - 1.0
                        dop = reward - self.r_bar
                        self.r_bar = 0.96 * self.r_bar + 0.04 * reward
                        self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop.abs().clamp(min=0.25)
                        warmup = min(1.0, (self.ep_count + 1) / 15.0)
                        dop_norm = warmup * torch.clamp(dop / self.dop_scale, -1.5, 1.5)
                        dop_ltd = F.relu(-dop_norm)

                        d4 = dop_norm.view(M, 1, 1, 1)
                        d3 = dop_norm.view(M, 1, 1)
                        d2 = dop_norm.view(M, 1)

                        # Update W1 (unless freeze_deep_layers causal control is active!)
                        if not self.freeze_deep_layers:
                            EW1 = va1_branch.unsqueeze(-1) * self.P_W1
                            dW1 = (
                                1.80 * (d4 * torch.clamp(EW1, -1.4, 1.4))
                                + 0.045 * (d4 * torch.clamp(self.E_hebb_W1, -1.2, 1.2))
                                - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(self.E_hab_W1, -1.5, 1.5))
                            )
                            self.W1 = self.W1 + dW1
                            wn = self.W1.norm(dim=-1, keepdim=True) + 1e-6
                            self.W1 = torch.clamp(self.W1 * (0.92 + 0.08 * (2.0 / wn)), -3.5, 3.5)

                        # Update hidden layers 0..l_top
                        for l in range(n_layers):
                            if self.freeze_deep_layers and (l < l_top):
                                continue
                            is_out = (l == l_top)
                            din_l = self.layer_dims[l]
                            lr_w = (0.025 * (192.0 / din_l)) if is_out else (0.14 * math.sqrt(128.0 / din_l))
                            lr_b = 0.008 if is_out else 0.05
                            EW = torch.bmm(deltas[l].unsqueeze(-1), acts[l].unsqueeze(1))
                            dec = 0.9985 if is_out else 0.9995
                            self.W_hid[l] = torch.clamp(dec * self.W_hid[l] + lr_w * (d3 * torch.clamp(EW, -1.0, 1.0)), -4.5, 4.5)
                            if is_out:
                                self.b_hid[l] = torch.clamp(0.997 * self.b_hid[l] + lr_b * (d2 * torch.clamp(deltas[l], -1.0, 1.0)), -2.0, 2.0)
                            else:
                                self.b_hid[l] = torch.clamp(
                                    self.b_hid_init[l] + 0.999 * (self.b_hid[l] - self.b_hid_init[l]) + lr_b * (d2 * torch.clamp(deltas[l], -1.0, 1.0)),
                                    -2.8, 2.8,
                                )

                        self.ep_count += 1
                        if self.ep_count % sleep_interval == 0:
                            self.run_unipolar_sleep(n_ripples=4, burst_len=192)
                    else:
                        va_t = torch.bmm(self.B_fb[l_top], e_top_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                        rs_n = rs.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                        dQ = torch.bmm(va_t.unsqueeze(-1), rs.unsqueeze(1)) / rs_n - 0.002 * self.Q_sst[l_top]
                        self.Q_sst[l_top] = torch.clamp(self.Q_sst[l_top] + (0.35 * a_eff) * dQ, -6.0, 6.0)
                else:
                    if is_dec:
                        self.last_act = logits_raw.argmax(dim=-1)
                        correct = (self.last_act == target).float()

            if is_dec:
                self.c_sahp.fill_(1.0)

        return correct.mean().item()


def eval_stack(m, subs, M, dist_amp=2.65, min_gap=3, max_gap=6, cue_order=(0, 1, 2), n_eval=30):
    ev = []
    for _ in range(n_eval):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
            M, subs, d_in=48, min_gap=min_gap, max_gap=max_gap, distractor_amp=dist_amp
        )
        ev.append(m.run_episode(seq, target, t_dec, train=False))
    return 100.0 * sum(ev) / len(ev)


def run_config(name, hidden_dims, freeze_deep, dist_amp, seeds, neps=1500, M=8):
    t0 = time.time()
    a1s, a16s, sws, cos_all, mov_all = [], [], [], [], []
    n_params = 0
    for s in seeds:
        torch.manual_seed(s)
        subs = make_random_subspaces(48, seed=s)
        m = DeepDendriticStackV3(M=M, d_in=48, hidden_dims=hidden_dims, freeze_deep_layers=freeze_deep)
        n_params = m.count_params()
        for _ in range(neps):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, d_in=48, distractor_amp=dist_amp)
            m.run_episode(seq, target, t_dec, train=True)
        a1 = eval_stack(m, subs, M, dist_amp=dist_amp, min_gap=3, max_gap=6)
        a16 = eval_stack(m, subs, M, dist_amp=dist_amp, min_gap=48, max_gap=96)
        cos_all.append(m.feedback_alignment_per_layer())
        mov_all.append(m.weight_movement_per_layer())

        # Adversarial swap test
        sw_subs = make_adversarial_swapped_subspaces(subs)
        for _ in range(700):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, sw_subs, d_in=48, distractor_amp=dist_amp)
            m.run_episode(seq, target, t_dec, train=True)
        asw = eval_stack(m, sw_subs, M, dist_amp=dist_amp, min_gap=3, max_gap=6)
        a1s.append(a1); a16s.append(a16); sws.append(asw)

    avg_cos = [round(sum(c[i] for c in cos_all) / len(cos_all), 3) for i in range(len(cos_all[0]))]
    avg_mov = [round(sum(c[i] for c in mov_all) / len(mov_all), 3) for i in range(len(mov_all[0]))]
    out = {
        "name": name, "depth": len(hidden_dims) + 2, "hidden_dims": list(hidden_dims),
        "params": n_params, "freeze_deep": freeze_deep, "dist_amp": dist_amp,
        "1x": summarize(a1s), "16x": summarize(a16s), "swap": summarize(sws),
        "avg_swr_cos_per_layer": avg_cos, "avg_weight_move_per_layer": avg_mov,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [{name:28s} | {out['depth']}L {n_params:7,d}p] "
        f"1x={out['1x']['mean']:5.1f}% (+/-{out['1x']['std']:4.1f}%) | "
        f"16x={out['16x']['mean']:5.1f}% | Swap={out['swap']['mean']:5.1f}% | "
        f"SWR_cos={avg_cos} | dW/W={avg_mov} ({out['elapsed_s']:.0f}s)",
        flush=True,
    )
    return out


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v3_p4a.json").read_text(encoding="utf-8"))
    seeds_tune = proto["seed_partition"]["stage2_tuning_seeds"]  # 5001..5005
    out_path = ROOT / "results" / "s2_p4b_deep_stack_tune5001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 118, flush=True)
    print(f"STAGE 2 P4b: DEEP 3-TO-6 LAYER DENDRITIC STACK (NO SKIP, NO BPTT, NO WEIGHT TRANSPORT) | SEEDS {seeds_tune}", flush=True)
    print("=" * 118, flush=True)

    results = {"seeds": seeds_tune, "runs": {}}
    specs = [
        ("deep_3L_full_4.5x", (256,), False, 2.65),
        ("deep_4L_full_4.5x", (256, 192), False, 2.65),
        ("deep_6L_full_4.5x", (256, 192, 160, 128), False, 2.65),
        # Causal credit control: freeze W1 + all deep hidden layers, train ONLY readout!
        ("deep_4L_frozen_deep_4.5x", (256, 192), True, 2.65),
        ("deep_6L_frozen_deep_4.5x", (256, 192, 160, 128), True, 2.65),
        # Also verify 1.0x iso-energetic distractors where Hab-LTD cannot help!
        ("deep_4L_full_1.0x", (256, 192), False, 1.25),
        ("deep_4L_frozen_deep_1.0x", (256, 192), True, 1.25),
    ]
    for name, hdims, frz, damp in specs:
        results["runs"][name] = run_config(name, hdims, frz, damp, seeds_tune, neps=1500, M=8)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nSaved Stage 2 P4b deep-stack results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
