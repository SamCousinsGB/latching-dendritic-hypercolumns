import math
import torch
import torch.nn.functional as F


def build_oblique_trunk_morphology(B=8, device="cpu"):
    disjoint = {(0, 1), (2, 3), (4, 5), (6, 7)}
    rows = []
    for i in range(B):
        for j in range(i + 1, B):
            if (i, j) not in disjoint:
                row = torch.zeros(B, device=device)
                row[i] = 1.0
                row[j] = 1.0
                rows.append(row)
    return torch.stack(rows, dim=0)  # [24, 8]


def sample_hyperparams(d_in=48):
    return {
        "gate_bias": -4.0,
        "gate_volt_gain": 15.0,
        "gate_occ_pen": 8.0,
        "wta_self_gain": 1.25,
        "wta_inh_gain": 1.85,
        "plateau_leak": 0.9985,
        "trunk_theta": 1.35,
        "trunk_beta": 4.5,
        "theta_step_lr": 0.00025,
        "lat_lr": 0.14,
        "apical_gain": 2.50,       # Apical BAC burst gain on SST-cancelled error
        "e_decay": 0.90,           # Continuous-time CaMKII/PKA synaptic tag decay
        "apical_lr": 1.80,         # Scaled to true SST-cancelled va3 magnitude
        "hebb_lr": 0.045,
        "hab_ltd_lr": 0.24,        # Volley Hill Hab-LTD (dop<0)
        "hab_volley_thresh": 2.60, # Legacy v2 threshold (relative to ema_x_energy)
        "hab_volley_k": 0.35,      # Legacy v2 Hill half-saturation constant
        "hab_event_thresh": 1.40,  # v2.1 scale-invariant threshold (relative to geometric-mean event energy)
        "hab_event_k": 0.10,       # v2.1 Hill half-saturation constant
        "grade_gain": 0.25,        # v2.1 graded proximal integrator step gain
        "grade_thresh": 0.50,      # v2.1 graded proximal integrator noise floor threshold
        "grade_scale": 0.80,       # v2.1 graded proximal integrator readout compression
        "self_shunt_alpha": 0.35,  # Dendritic reversal-potential self-shunt (prevents 1.0x capture)
        "dop_ltd_thresh": 0.0,     # Depress strictly on negative RPE (dop < 0)
        "sahp_decay": 0.62,        # Endogenous post-action Ca2+ wave decay
        "sahp_k": 0.025,           # Calmodulin-SK (n=4 Hill) half-activation constant
        "w1_target_norm": 2.00,
        "sst_lr": 0.35,            # Normalized LMS step size (strictly < 2.0)
        "sst_decay": 0.0005,       # Mild Martinotti weight leak for tight tonic cancellation
        "sleep_sst_mult": 6,       # Extra sleep SST calibration sweeps per ripple
        "sleep_lr": 0.35,
    }


def count_model_budgets(d_in=48, d_pyr=16, B=8, K=24, w2_density=0.50):
    n_tree_feats = B + K
    units_per_col = 20
    d2 = d_pyr * units_per_col
    d3 = 2
    trees_per_col = 2
    num_tril = (B * (B - 1)) // 2

    dend_fwd = (
        (d_pyr * B * d_in)
        + (d_pyr * num_tril)
        + d_pyr
        + int(w2_density * d2 * trees_per_col * n_tree_feats)
        + d2
        + (d3 * d2)
        + d3
    )

    d_hid, d_mlp, d_out = 48, 128, 2
    d_feat = d_hid * 5
    rflo_fwd = (
        (d_hid * d_in) + (d_hid * d_hid) + d_hid
        + (d_hid * d_in) + (d_hid * d_hid) + d_hid
        + (d_mlp * d_feat) + d_mlp
        + (d_out * d_mlp) + d_out
    )
    dend_state = (d_pyr * B) * 3 + d_pyr * B * d_in * 4
    return dend_fwd, rflo_fwd, dend_state


class HierarchicalDendriticCircuit:
    def __init__(
        self,
        M=48,
        d_in=48,
        d_pyr=16,
        B=8,
        w2_density=0.50,
        mode="full",
        hp_overrides=None,
        n_graded=0,
        active_event_hab=False,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.n_graded = int(n_graded)
        self.n_bin = B - self.n_graded
        self.active_event_hab = bool(active_event_hab)
        self.w2_density = w2_density
        self.mode = mode
        self.device = device
        self.hp = sample_hyperparams(d_in=d_in)
        if hp_overrides:
            self.hp.update(hp_overrides)

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)  # [K, B]
        self.C_trunk_T = self.C_trunk.T.contiguous()
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats  # Local 2-tree microcolumn receptive field (64)
        self.units_per_col = 20
        self.d2 = d_pyr * self.units_per_col
        self.d3 = 2
        self.d_sst = 16

        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)

        W1 = torch.randn(M, d_pyr, B, d_in, device=device)
        self.W1 = self.hp["w1_target_norm"] * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)

        self.L_lat = torch.zeros(M, d_pyr, B, B, device=device)
        self.tril_mask = torch.tril(torch.ones(B, B, device=device), diagonal=-1).view(1, 1, B, B)

        # Exact local 2-tree microcolumn storage: [M, d_pyr, 20, 64] (8x faster than zero-padded dense)
        self.W2_mask = (
            torch.rand(M, d_pyr, self.units_per_col, self.col_feat_dim, device=device)
            < self.w2_density
        ).float()
        self.B1_mask = self.W2_mask.transpose(-1, -2)
        self.B1_active_count = self.B1_mask.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1.0)

        fan_in = self.w2_density * self.col_feat_dim
        self.W2 = (
            torch.randn(M, d_pyr, self.units_per_col, self.col_feat_dim, device=device)
            * (2.20 / math.sqrt(fan_in))
        ) * self.W2_mask
        self.b2 = (
            torch.linspace(-1.40, -0.30, self.units_per_col, device=device)
            .repeat(d_pyr)
            .unsqueeze(0)
            .expand(M, -1)
            .clone()
        )
        # Resting threshold anchor preserves quadratic coincidence curvature across training
        self.b2_init = self.b2.clone()
        self.e2_ema = torch.sigmoid(2.2 * self.b2).clone()

        self.W3 = torch.randn(M, self.d3, self.d2, device=device) * (0.25 / math.sqrt(self.d2))
        self.b3 = torch.zeros(M, self.d3, device=device)

        self.B1_fb = (
            torch.randn(M, d_pyr, self.col_feat_dim, self.units_per_col, device=device)
            / math.sqrt(self.d2)
            * self.B1_mask
        )
        self.B2_fb = torch.randn(M, self.d2, self.d3, device=device) * (0.45 / math.sqrt(self.d3))

        self.M2_sst = torch.randn(M, self.d_sst, self.d3, device=device) * (1.2 / math.sqrt(self.d3))
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1)
        self.Q2 = torch.zeros(M, self.d2, self.d_sst, device=device)

        # Tree-level homeostatic Ca2+ latch-rate sensor (scaled to binary branch count)
        self.theta_v = torch.full((M, d_pyr, 1), 0.64, device=device)
        self.ca_decay = 0.97
        bin_frac = (self.n_bin / float(B)) if self.n_bin > 0 else 1.0
        self.target_latch_ca = (3.0 * bin_frac / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca = torch.full((M, d_pyr, 1), self.target_latch_ca, device=device)

        # Self-calibrating local presynaptic volley energy trackers (for Hab-LTD)
        self.ema_x_energy = torch.full((M, 1, 1, 1), 8.0, device=device)
        self.ema_bg_energy = torch.full((M, 1, 1, 1), 2.0, device=device)
        self.ema_log_event = torch.full((M, 1, 1, 1), math.log(8.0), device=device)

        # Persistent continuous-time dynamical states (NEVER zero-reset across episodes)
        self.m1 = torch.zeros(M, d_pyr, B, device=device)
        self.a_wta = torch.full((M, d_pyr, B), 0.02, device=device)
        self.c_sahp = torch.zeros(M, 1, 1, device=device)  # Endogenous calmodulin-SK sAHP trace
        self.P_W1 = torch.zeros_like(self.W1)
        self.E_W1 = torch.zeros_like(self.W1)
        self.E_hebb_W1 = torch.zeros_like(self.W1)
        self.E_hab_W1 = torch.zeros_like(self.W1)
        self.E_W2 = torch.zeros_like(self.W2)
        self.E_b2 = torch.zeros_like(self.b2)
        self.E_W3 = torch.zeros_like(self.W3)
        self.E_b3 = torch.zeros_like(self.b3)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.ep_count = 0

        if self.mode not in ("no_sleep", "bare"):
            self.run_unipolar_sleep(n_ripples=16, burst_len=256)

    def run_unipolar_sleep(self, n_ripples=4, burst_len=256):
        """
        100% strictly non-negative spontaneous sharp-wave ripple bursts (ReLU >= 0).
        Local 2-tree microcolumn covariance with shared-replicate burst buffers.
        """
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_b2_rms = 0.45 / math.sqrt(self.d3)
        target_b1_rms = 2.20 / math.sqrt(self.w2_density * self.col_feat_dim)
        sleep_lr = self.hp["sleep_lr"]
        sst_decay = self.hp["sst_decay"]
        sst_mult = int(self.hp["sleep_sst_mult"])

        for _ in range(n_ripples):
            n2 = F.relu(torch.randn(1, self.d2, R, device=self.device) + 0.25)
            n2_ac = n2 - n2.mean(dim=-1, keepdim=True)
            o3 = torch.bmm(self.W3, n2.expand(self.M, -1, -1))
            o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
            cov_b2 = torch.bmm(n2_ac.expand(self.M, -1, -1), o3_ac.transpose(-1, -2)) * inv_r

            cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B2_fb.mul_(1.0 - sleep_lr).add_(
                cov_b2 * (sleep_lr * target_b2_rms / cov_b2_rms)
            ).clamp_(-3.0, 3.0)

            r_col = F.relu(
                torch.randn(1, self.d_pyr, self.col_feat_dim, R, device=self.device) + 0.25
            )
            if self.mode in ("no_trunk", "bare", "leaky_control"):
                r_col[:, :, self.B : self.n_tree_feats, :] = 0.0
                r_col[:, :, self.n_tree_feats + self.B :, :] = 0.0

            o2 = torch.matmul(self.W2, r_col)
            r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
            o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
            cov_b1 = (torch.matmul(r_ac, o2_ac.transpose(-1, -2)) * inv_r).mul_(self.B1_mask)

            cov_b1_rms = (
                cov_b1.pow(2).sum(dim=(-3, -2, -1), keepdim=True) / self.B1_active_count
            ).sqrt() + 1e-6
            self.B1_fb.mul_(1.0 - sleep_lr).add_(
                cov_b1 * (sleep_lr * target_b1_rms / cov_b1_rms)
            ).clamp_(-3.0, 3.0).mul_(self.B1_mask)

        if self.mode != "no_sst":
            for _ in range(n_ripples * sst_mult):
                spont_logits = torch.randn(self.M, self.d3, device=self.device) * 1.1 + self.b3
                e3_s = 1.2 + torch.tanh(1.5 * spont_logits)
                rs2_s = torch.sigmoid(
                    torch.bmm(self.M2_sst, e3_s.unsqueeze(-1)).squeeze(-1) + self.b_sst
                )
                va2_s = (
                    torch.bmm(self.B2_fb, e3_s.unsqueeze(-1)).squeeze(-1)
                    - torch.bmm(self.Q2, rs2_s.unsqueeze(-1)).squeeze(-1)
                )
                rs2_norm = rs2_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ2_s = (
                    torch.bmm(va2_s.unsqueeze(-1), rs2_s.unsqueeze(1)) / rs2_norm
                    - sst_decay * self.Q2
                )
                self.Q2.add_(0.40 * dQ2_s).clamp_(-6.0, 6.0)

    def feedback_alignment_scores(self):
        w2_t = self.W2.transpose(-1, -2)
        cos_b1 = F.cosine_similarity(
            (self.B1_fb * self.B1_mask).reshape(self.M, -1),
            (w2_t * self.B1_mask).reshape(self.M, -1),
            dim=-1,
        ).mean().item()
        cos_b2 = F.cosine_similarity(
            self.B2_fb.reshape(self.M, -1),
            self.W3.transpose(-1, -2).reshape(self.M, -1),
            dim=-1,
        ).mean().item()
        return cos_b1, cos_b2

    def step(
        self,
        x_t,
        neuromod_reset=None,
        is_decision=False,
        train=True,
        track_health=False,
        rec_probe=None,
    ):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        hp = self.hp

        # 0. Endogenous Post-Action Calmodulin-SK (n=4 Hill) sAHP Refractory Conductance
        # When neuromod_reset is None (default v2), the circuit clears its own working memory
        # purely from its internal post-decision sAHP wave (ZERO external reset_schedule).
        use_endogenous = neuromod_reset is None
        if use_endogenous:
            c4 = self.c_sahp.pow(4)
            r3 = c4 / (c4 + hp["sahp_k"])
            self.c_sahp.mul_(hp["sahp_decay"])
        else:
            r3 = torch.full((M, 1, 1), float(neuromod_reset), device=self.device)
        r2 = r3.view(M, 1)
        r4 = r3.unsqueeze(-1)
        a3 = 1.0 - r3
        a2 = 1.0 - r2
        a4 = 1.0 - r4

        # 1. Strictly Rectified Unipolar Dendritic Depolarization (Mg2+ pore block)
        u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)

        branch_drive = torch.tanh(0.85 * v_depol)
        pos_mask = (u_branch > 0.0).float()
        branch_slope = (0.05 + 0.95 * pos_mask) * (1.0 - branch_drive * branch_drive)

        if train and self.mode == "naive_oja":
            u_coop = v_depol[:, :, 0:1] * 0.65 + v_depol * 0.35
            oja_unmod = u_coop.unsqueeze(-1) * (
                x_t.view(M, 1, 1, d_in) - u_coop.unsqueeze(-1) * self.W1
            )
            self.W1.add_(0.025 * a4 * torch.clamp(oja_unmod, -0.6, 0.6)).clamp_(-4.0, 4.0)

        # 2. Unipolar NMDA Gate + Deadlock-Free Grossberg Shunting WTA ODE (+ optional v2.1 graded branches)
        branch_occ = self.m1
        eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * r3)
        x_energy_3d = x_t.pow(2).sum(dim=-1).view(M, 1, 1) + 1.0
        pv_div_3d = 1.0 if self.mode in ("no_pv_norm", "no_shunt_no_pv", "bare", "leaky_control") else (0.75 + x_energy_3d / 24.0)
        B_bin = self.n_bin

        if self.n_graded > 0 and self.mode not in ("no_latch", "bare", "leaky_control"):
            # Hybrid v2.1: branches [0:B_bin] are write-protected NMDA slots; [B_bin:B] are graded leaky integrators
            v_bin = v_depol[:, :, :B_bin]
            occ_bin = branch_occ[:, :, :B_bin]
            volt_exceed = F.relu(v_bin - self.theta_v)
            surprise_open = torch.sigmoid(
                hp["gate_bias"] + hp["gate_volt_gain"] * volt_exceed - hp["gate_occ_pen"] * occ_bin - 8.0 * r3
            )
            avail_score = (
                -4.5 * occ_bin
                + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * self.theta_v))
                + self.cable_offset[:, :, :B_bin]
                - 0.75
            )
            drive = torch.sigmoid(3.5 * avail_score) * a3
            a_wta_bin = self.a_wta[:, :, :B_bin]
            a_wta_bin.mul_(1.0 - 0.80 * r3)
            sg, ig = hp["wta_self_gain"], hp["wta_inh_gain"]
            for _ in range(7):
                gaba_others = a_wta_bin.sum(dim=-1, keepdim=True) - a_wta_bin
                net_gain = F.relu(1.0 + sg * a_wta_bin - ig * gaba_others)
                a_target = (drive * net_gain).clamp_(0.0, 1.0)
                a_wta_bin.add_(0.30 * (a_target - a_wta_bin))
            g1_bin = surprise_open * a_wta_bin * a3
            m1_bin_new = (eff_leak * branch_occ[:, :, :B_bin]) * (1.0 - g1_bin) + g1_bin * branch_drive[:, :, :B_bin]

            v_gr = v_depol[:, :, B_bin:]
            v_gr_exc = F.relu(v_gr - hp["grade_thresh"])
            gr_drive = torch.tanh(0.85 * v_gr_exc / pv_div_3d)
            m1_gr_new = torch.clamp(eff_leak * branch_occ[:, :, B_bin:] + a3 * hp["grade_gain"] * gr_drive, 0.0, 3.0)

            self.m1 = torch.cat([m1_bin_new, m1_gr_new], dim=-1)
            latched_now = (g1_bin > 0.30).float()
            g1 = torch.cat([g1_bin, torch.zeros_like(m1_gr_new)], dim=-1)
        else:
            if self.mode in ("no_latch", "bare"):
                g1 = 0.45 * a3.expand(M, d_pyr, B)
            elif self.mode == "leaky_control":
                # Non-strawman leaky-integrator recurrent control (tau ~ 12.5 steps across trial)
                g1 = 0.08 * a3.expand(M, d_pyr, B)
            else:
                volt_exceed = F.relu(v_depol - self.theta_v)
                surprise_open = torch.sigmoid(
                    hp["gate_bias"]
                    + hp["gate_volt_gain"] * volt_exceed
                    - hp["gate_occ_pen"] * branch_occ
                    - 8.0 * r3
                )

                avail_score = (
                    -4.5 * branch_occ
                    + 2.60 * torch.tanh(1.10 * F.relu(v_depol - 0.65 * self.theta_v))
                    + self.cable_offset
                    - 0.75
                )
                drive = torch.sigmoid(3.5 * avail_score) * a3
                a_wta = self.a_wta
                a_wta.mul_(1.0 - 0.80 * r3)
                sg = hp["wta_self_gain"]
                ig = hp["wta_inh_gain"]
                for _ in range(7):
                    gaba_others = a_wta.sum(dim=-1, keepdim=True) - a_wta
                    net_gain = F.relu(1.0 + sg * a_wta - ig * gaba_others)
                    a_target = (drive * net_gain).clamp_(0.0, 1.0)
                    a_wta.add_(0.30 * (a_target - a_wta))

                g1 = surprise_open * a_wta * a3

            self.m1.mul_(eff_leak).mul_(1.0 - g1).add_(g1 * branch_drive)
            latched_now = (g1 > 0.30).float()

        if train and self.mode not in ("no_theta_homeo", "bare", "leaky_control"):
            tree_latches = latched_now.sum(dim=-1, keepdim=True)
            self.latch_ca.mul_(1.0 - (1.0 - self.ca_decay) * a3).add_(tree_latches * a3)
            self.theta_v.add_(
                hp["theta_step_lr"] * a3 * (self.latch_ca - self.target_latch_ca)
            ).clamp_(0.35, 2.40)

        if rec_probe is not None:
            rec_probe["u_pos"].append(v_depol[0, 0].detach().cpu().tolist())
            rec_probe["g1"].append(g1[0, 0].detach().cpu().tolist())
            rec_probe["m1"].append(self.m1[0, 0].detach().cpu().tolist())

        # 3. Hierarchical Oblique Ca2+ Coincidence Trunks (Zero Explicit Pair Indexing)
        if self.n_graded > 0 and self.mode not in ("no_latch", "bare", "leaky_control"):
            m_clean = torch.cat([
                torch.tanh(2.5 * self.m1[:, :, :B_bin]),
                torch.tanh(hp["grade_scale"] * self.m1[:, :, B_bin:]),
            ], dim=-1)
        else:
            m_clean = torch.tanh(2.5 * self.m1)
        if self.mode in ("no_trunk", "bare", "leaky_control"):
            h_trunk = torch.zeros(M, d_pyr, self.K, device=self.device)
            slope_trunk = torch.zeros_like(h_trunk)
        else:
            z_trunk = torch.matmul(m_clean, self.C_trunk_T) - hp["trunk_theta"]
            h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
            slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)  # [M, d_pyr, 32]
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)  # [M, d_pyr, 64]

        # 4. Negative-Threshold L2/3 Coincidence Units + Continuous SFA + Local 20-Unit PV Shunting
        vb2 = torch.matmul(self.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, self.d2) + self.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        if train:
            ema_step = 0.015 * a2
            self.e2_ema.mul_(1.0 - ema_step).add_(ema_step * sig2)
        sfa2 = sig2 - self.e2_ema
        sfa2_col = sfa2.view(M, d_pyr, self.units_per_col)
        pv_local = sfa2_col.mean(dim=-1, keepdim=True)
        e2 = (sfa2_col - pv_local).reshape(M, self.d2)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        logits_raw = torch.bmm(self.W3, e2.unsqueeze(-1)).squeeze(-1) + self.b3
        # Soft firing-rate ceiling during training prevents premature certainty from starving va3
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        slp2_val = None
        va1_val = None
        ent_val = None

        if is_decision:
            act_t = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
            self.last_act = act_t

        if train:
            # A. Sensory Forward Eligibility P_W1 (Dendritic Reversal-Potential Self-Shunt * L4 PV Norm)
            g1_exp = g1.unsqueeze(-1)
            eff_leak_4d = eff_leak.unsqueeze(-1)
            if self.mode in ("no_latch", "bare"):
                ret_p = 0.65 * (1.0 - 0.85 * r4)
                w_p = a4
            elif self.mode == "leaky_control":
                ret_p = 0.92 * (1.0 - 0.85 * r4)
                w_p = 0.08 * a4
            elif self.n_graded > 0:
                g1_bin_exp = g1[:, :, :B_bin].unsqueeze(-1)
                occ_bin_exp = branch_occ[:, :, :B_bin].unsqueeze(-1)
                v_bin = v_depol[:, :, :B_bin]
                ret_bin = torch.zeros_like(g1_bin_exp) if self.mode == "no_traces" else ((1.0 - g1_bin_exp) * eff_leak_4d)
                probe_gate = 0.03 * (1.0 - occ_bin_exp) * (v_bin > 0.75 * self.theta_v).float().unsqueeze(-1)
                w_p_bin = torch.maximum(g1_bin_exp, probe_gate) * a4

                v_gr = v_depol[:, :, B_bin:]
                gr_active = (v_gr > hp["grade_thresh"]).float().unsqueeze(-1)
                ret_gr = torch.zeros(M, d_pyr, self.n_graded, 1, device=self.device) if self.mode == "no_traces" else eff_leak_4d.expand(M, d_pyr, self.n_graded, 1)
                w_p_gr = (hp["grade_gain"] * (0.15 + 0.85 * gr_active)) * a4
                ret_p = torch.cat([ret_bin, ret_gr], dim=2)
                w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
            else:
                ret_p = 0.0 if self.mode == "no_traces" else ((1.0 - g1_exp) * eff_leak_4d)
                probe_gate = (
                    0.03
                    * (1.0 - branch_occ.unsqueeze(-1))
                    * (v_depol > 0.75 * self.theta_v).float().unsqueeze(-1)
                )
                w_p = torch.maximum(g1_exp, probe_gate) * a4

            x_rep = x_t.view(M, 1, 1, d_in)
            x_energy = x_energy_3d.unsqueeze(-1)
            self.ema_x_energy.mul_(1.0 - 0.005 * a4).add_(0.005 * a4 * x_energy)
            if self.active_event_hab:
                bg_rate = torch.where(x_energy < self.ema_bg_energy, 0.02, 0.002) * a4
                self.ema_bg_energy.add_(bg_rate * (x_energy - self.ema_bg_energy))
                is_event = (x_energy > 2.20 * self.ema_bg_energy).float() * a4
                self.ema_log_event.add_(0.02 * is_event * (torch.log(x_energy.clamp(min=1e-4)) - self.ema_log_event))
                ema_event_geom = torch.exp(self.ema_log_event)
            self_shunt = (
                1.0
                if self.mode in ("no_self_shunt", "no_shunt_no_pv", "bare", "leaky_control")
                else (1.0 + hp["self_shunt_alpha"] * v_depol.unsqueeze(-1).pow(2))
            )
            pv_norm = (
                1.0
                if self.mode in ("no_pv_norm", "no_shunt_no_pv", "bare", "leaky_control")
                else (0.75 + x_energy / 24.0)
            )
            shunt_denom = self_shunt * pv_norm
            x_shunted = x_rep / shunt_denom

            self.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

            # B. Volley-Gated Hill Habituation + Lateral Decorrelation
            if self.mode != "naive_oja":
                if self.mode not in ("no_hab_ltd", "bare", "leaky_control"):
                    x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
                    if self.active_event_hab:
                        volley_excess = F.relu(x_energy / (ema_event_geom + 1e-6) - hp["hab_event_thresh"])
                        hill_k = hp["hab_event_k"]
                    else:
                        volley_excess = F.relu(x_energy / (self.ema_x_energy + 1e-6) - hp["hab_volley_thresh"])
                        hill_k = hp["hab_volley_k"]
                    hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + hill_k)
                    hab_tag = (v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0)) * a4
                    hab_decay = ret_p if self.mode == "erased_hab" else (0.992 * (1.0 - 0.85 * r4))
                    self.E_hab_W1.mul_(hab_decay).add_(hab_tag)

                if self.mode in ("no_lat_comp", "bare", "leaky_control") or self.n_graded > 0:
                    u_eff_pos = v_depol
                else:
                    free_prox_gate = (branch_occ < 0.35).float() * a3
                    v_free_prox = v_depol * free_prox_gate
                    lat_inh = torch.matmul(self.L_lat, v_free_prox.unsqueeze(-1)).squeeze(-1)
                    u_eff_pos = F.relu(v_depol - lat_inh)

                    free_pair_mask = (
                        free_prox_gate.unsqueeze(-1)
                        * free_prox_gate.unsqueeze(-2)
                        * self.tril_mask
                    )
                    tree_active = (
                        (v_depol.max(dim=-1, keepdim=True).values > 0.45).float().unsqueeze(-1)
                    )
                    dL = tree_active * (
                        u_eff_pos.unsqueeze(-1) * v_free_prox.unsqueeze(-2) - 0.04 * self.L_lat
                    )
                    self.L_lat.add_(hp["lat_lr"] * dL * free_pair_mask).clamp_(0.0, 2.5)

                if self.n_graded > 0 and self.mode not in ("no_latch", "bare", "leaky_control"):
                    gr_act_hebb = (v_depol[:, :, B_bin:] > hp["grade_thresh"]).float().unsqueeze(-1)
                    hebb_gate = torch.cat([g1[:, :, :B_bin].unsqueeze(-1), (hp["grade_gain"] * gr_act_hebb) * a4], dim=2)
                else:
                    hebb_gate = g1_exp
                self.E_hebb_W1.mul_(ret_p).add_(
                    hebb_gate * torch.tanh(u_eff_pos).unsqueeze(-1) * x_shunted * a4
                )

            # C. Continuous-Time Martinotti SST Cancellation + Apical BAC Credit Propagation
            # Top-down apical projections flow at EVERY timestep (no is_decision gate on W1/W2 tags)
            e3_b = torch.tanh(1.5 * logits)
            e3_rate = 1.2 + e3_b
            rs2 = torch.sigmoid(
                torch.bmm(self.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst
            )
            sst_inh = (
                0.0
                if self.mode in ("no_sst", "bare")
                else torch.bmm(self.Q2, rs2.unsqueeze(-1)).squeeze(-1)
            )

            apical_gain = hp["apical_gain"]
            e_decay_val = 0.0 if self.mode == "no_traces" else hp["e_decay"]
            e_decay_4d = e_decay_val * (1.0 - 0.85 * r4)
            e_decay_2d = e_decay_val * (1.0 - 0.85 * r2)

            if is_decision:
                one_hot = F.one_hot(self.last_act, num_classes=self.d3).float()
                va3 = one_hot - probs
                u3_topdown = e3_rate + va3
                va2 = apical_gain * (
                    torch.bmm(self.B2_fb, u3_topdown.unsqueeze(-1)).squeeze(-1) - sst_inh
                )
                self.E_W3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                self.E_b3 = va3
            else:
                va2_tonic = (
                    torch.bmm(self.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                )
                va2 = apical_gain * va2_tonic
                if self.mode not in ("no_sst", "bare"):
                    rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ2 = (
                        torch.bmm(va2_tonic.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm
                        - hp["sst_decay"] * self.Q2
                    )
                    self.Q2.add_(hp["sst_lr"] * a2.unsqueeze(-1) * dQ2).clamp_(-6.0, 6.0)

            d_e2 = va2 * slope2 * a2
            d_e2_col = d_e2.view(M, d_pyr, self.units_per_col)
            va_col = torch.matmul(self.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
            va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(
                va_col[:, :, self.n_tree_feats :], shifts=1, dims=1
            )
            va_basal = va_dend[:, :, :B]
            va_trunk = va_dend[:, :, B:]
            va1_branch = va_basal + torch.matmul(va_trunk * slope_trunk, self.C_trunk)

            if is_decision and track_health:
                slp2_val = slope2.mean()
                va1_val = va1_branch.abs().mean()
                ent_val = -(probs * torch.log2(probs.clamp(min=1e-8))).sum(dim=-1).mean()

            self.E_W1.mul_(e_decay_4d).add_(va1_branch.unsqueeze(-1) * self.P_W1)
            self.E_W2.mul_(e_decay_4d).add_(
                torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * self.W2_mask
            )
            self.E_b2.mul_(e_decay_2d).add_(d_e2)

        # Trigger endogenous post-action calmodulin-SK sAHP wave AFTER decision readout/update
        if use_endogenous and is_decision and self.mode not in ("no_sahp", "bare"):
            self.c_sahp.fill_(1.0)

        return latched_now, slp2_val, va1_val, ent_val

    def apply_dopamine(self, target, sleep_interval=20):
        hp = self.hp
        correct = (self.last_act == target).float()
        reward = correct * 2.0 - 1.0
        dop = reward - self.r_bar
        self.r_bar = 0.96 * self.r_bar + 0.04 * reward
        self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop.abs().clamp(min=0.25)
        warmup = min(1.0, (self.ep_count + 1) / 15.0)
        dop_norm = warmup * torch.clamp(dop / self.dop_scale, -1.5, 1.5)

        dop_4d = dop_norm.view(self.M, 1, 1, 1)
        dop_3d = dop_norm.view(self.M, 1, 1)
        dop_2d = dop_norm.view(self.M, 1)

        dW1 = hp["apical_lr"] * (dop_4d * torch.clamp(self.E_W1, -1.4, 1.4))
        if self.mode != "naive_oja":
            dW1 = dW1 + hp["hebb_lr"] * (dop_4d * torch.clamp(self.E_hebb_W1, -1.2, 1.2))
            if self.mode not in ("no_hab_ltd", "bare"):
                unrewarded_gate_ltd = F.relu(hp["dop_ltd_thresh"] - dop_4d) * torch.clamp(
                    self.E_hab_W1, -1.5, 1.5
                )
                dW1 = dW1 - hp["hab_ltd_lr"] * unrewarded_gate_ltd

        self.W1 = self.W1 + dW1
        if self.mode != "naive_oja":
            w_norms = self.W1.norm(dim=-1, keepdim=True) + 1e-6
            self.W1 = self.W1 * (0.92 + 0.08 * (hp["w1_target_norm"] / w_norms))
            self.W1 = torch.clamp(self.W1, -3.5, 3.5)

        # Resting-threshold b2 homeostasis + un-starved W2 step size
        self.W2 = (
            torch.clamp(
                0.9995 * self.W2 + 0.28 * (dop_4d * torch.clamp(self.E_W2, -1.0, 1.0)),
                -4.5,
                4.5,
            )
            * self.W2_mask
        )
        self.b2 = torch.clamp(
            self.b2_init
            + 0.999 * (self.b2 - self.b2_init)
            + 0.08 * (dop_2d * torch.clamp(self.E_b2, -1.0, 1.0)),
            -2.8,
            2.8,
        )
        self.W3 = torch.clamp(
            0.9985 * self.W3 + 0.022 * (dop_3d * torch.clamp(self.E_W3, -1.0, 1.0)),
            -5.0,
            5.0,
        )
        self.b3 = torch.clamp(
            0.997 * self.b3 + 0.008 * (dop_2d * torch.clamp(self.E_b3, -1.0, 1.0)),
            -2.0,
            2.0,
        )

        # Biochemical tag consumption on phasic dopamine pulse (partial decay, never hard zero)
        self.E_W1 = self.E_W1 * 0.06
        self.E_hebb_W1 = self.E_hebb_W1 * 0.06
        self.E_hab_W1 = self.E_hab_W1 * 0.06
        self.E_W2 = self.E_W2 * 0.06
        self.E_b2 = self.E_b2 * 0.06
        self.E_W3 = self.E_W3 * 0.06
        self.E_b3 = self.E_b3 * 0.06

        self.ep_count += 1
        if self.mode not in ("no_sleep", "bare") and (self.ep_count % sleep_interval == 0):
            self.run_unipolar_sleep(n_ripples=4, burst_len=256)

        return correct.mean().item()
