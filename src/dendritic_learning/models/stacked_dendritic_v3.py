import math
import torch
import torch.nn.functional as F

from .dendritic_circuit import build_oblique_trunk_morphology


class DendriticCorticalArea:
    """
    Reusable biologically plausible cortical area module:
      Input x_t [M, d_in]
        -> Basal Dendrites W_dend [M, d_pyr, B, d_in] (unipolar ReLU, NMDA plateaus, Grossberg WTA)
        -> Oblique Ca2+ Coincidence Trunks C_trunk [K, B]
        -> Local 2-Tree L2/3 Microcolumns W_l23 [M, d_pyr, units_per_col, 2*(B+K)] + SFA + local PV shunting
        -> Area Output e_out [M, d_out]
    Supports multi-area stacking with:
      - Unipolar SWR sleep alignment of BOTH B_l23_to_dend (~W_l23^T) and B_dend_to_in (~W_dend^T)
      - Continuous-time apical credit propagation (no is_decision oracle gate)
      - Homeostatic band threshold regulation (adapts cleanly to 2, 3, 4, or 5 cues!)
      - Dendritic reversal-potential self-shunting + L4 PV divisive normalization
    """

    def __init__(
        self,
        M,
        d_in,
        d_pyr=12,
        B=8,
        units_per_col=12,
        w2_density=0.50,
        is_input_area=True,
        target_latch_band=(2.2, 4.8),
        hp=None,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.units_per_col = units_per_col
        self.w2_density = w2_density
        self.is_input_area = is_input_area
        self.device = device
        self.hp = hp or {}

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.C_trunk_T = self.C_trunk.T.contiguous()
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats
        self.d_out = d_pyr * units_per_col

        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)

        # Basal dendritic weights W1
        w1_norm = self.hp.get("w1_target_norm", 2.00)
        W1 = torch.randn(M, d_pyr, B, d_in, device=device)
        self.W1 = w1_norm * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)

        # Local 2-tree microcolumn weights W2
        self.W2_mask = (
            torch.rand(M, d_pyr, units_per_col, self.col_feat_dim, device=device) < w2_density
        ).float()
        self.B1_mask = self.W2_mask.transpose(-1, -2)
        self.B1_active_count = self.B1_mask.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1.0)

        fan_in = w2_density * self.col_feat_dim
        self.W2 = (
            torch.randn(M, d_pyr, units_per_col, self.col_feat_dim, device=device)
            * (2.20 / math.sqrt(fan_in))
        ) * self.W2_mask
        self.b2 = (
            torch.linspace(-1.40, -0.30, units_per_col, device=device)
            .repeat(d_pyr)
            .unsqueeze(0)
            .expand(M, -1)
            .clone()
        )
        self.b2_init = self.b2.clone()
        self.e2_ema = torch.sigmoid(2.2 * self.b2).clone()

        # Feedback pathways aligned via unipolar SWR sleep (ZERO weight transport!)
        self.B1_fb = (
            torch.randn(M, d_pyr, self.col_feat_dim, units_per_col, device=device)
            / math.sqrt(self.d_out)
            * self.B1_mask
        )
        # Inter-areal feedback B_in_fb (~ W1^T) used by higher areas to send apical credit to lower areas
        self.B_in_fb = (
            torch.randn(M, d_in, d_pyr * B, device=device) * (w1_norm / math.sqrt(d_in * d_pyr * B))
        )

        # Tight homeostatic excitability centered at target_latches (restores crisp distractor rejection)
        self.theta_v = torch.full((M, d_pyr, 1), 0.64 if is_input_area else 0.45, device=device)
        self.ca_decay = 0.97
        target_mid = 0.5 * (target_latch_band[0] + target_latch_band[1])
        self.target_latch_ca = (target_mid / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca = torch.full((M, d_pyr, 1), self.target_latch_ca, device=device)

        self.ema_x_energy = torch.full((M, 1, 1, 1), 8.0 if is_input_area else 2.0, device=device)

        # Persistent continuous-time dynamical states
        self.m1 = torch.zeros(M, d_pyr, B, device=device)
        self.a_wta = torch.full((M, d_pyr, B), 0.02, device=device)
        self.P_W1 = torch.zeros_like(self.W1)
        self.E_W1 = torch.zeros_like(self.W1)
        self.E_hebb_W1 = torch.zeros_like(self.W1)
        self.E_hab_W1 = torch.zeros_like(self.W1)
        self.E_W2 = torch.zeros_like(self.W2)
        self.E_b2 = torch.zeros_like(self.b2)

        # Cached step tensors for local apical credit propagation
        self._last_slope2 = None
        self._last_slope_trunk = None
        self._last_branch_slope = None
        self._last_col_feats = None

    def sleep_align(self, n_ripples=4, burst_len=256, align_in_fb=False):
        """Strictly unipolar (ReLU >= 0) SWR sleep covariance alignment for this cortical area."""
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        sleep_lr = self.hp.get("sleep_lr", 0.35)
        target_b1_rms = 2.20 / math.sqrt(self.w2_density * self.col_feat_dim)

        for _ in range(n_ripples):
            r_col = F.relu(
                torch.randn(1, self.d_pyr, self.col_feat_dim, R, device=self.device) + 0.25
            )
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

            if align_in_fb:
                # Align inter-areal feedback B_in_fb (~ W1^T) with unipolar presynaptic bursts
                n_in = F.relu(torch.randn(1, self.d_in, R, device=self.device) + 0.25)
                n_in_ac = n_in - n_in.mean(dim=-1, keepdim=True)
                W1_2d = self.W1.view(self.M, self.d_pyr * self.B, self.d_in)
                o_d = torch.bmm(W1_2d, n_in.expand(self.M, -1, -1))
                o_d_ac = o_d - o_d.mean(dim=-1, keepdim=True)
                cov_in = torch.bmm(n_in_ac.expand(self.M, -1, -1), o_d_ac.transpose(-1, -2)) * inv_r
                target_in_rms = self.hp.get("w1_target_norm", 2.00) / math.sqrt(self.d_in)
                cov_in_rms = cov_in.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
                self.B_in_fb.mul_(1.0 - sleep_lr).add_(
                    cov_in * (sleep_lr * target_in_rms / cov_in_rms)
                ).clamp_(-3.0, 3.0)

    def forward_step(self, x_t, r3, r2, r4, a3, a2, a4, train=True):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        hp = self.hp

        u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        branch_occ = self.m1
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
        sg, ig = hp["wta_self_gain"], hp["wta_inh_gain"]
        for _ in range(7):
            gaba_others = a_wta.sum(dim=-1, keepdim=True) - a_wta
            net_gain = F.relu(1.0 + sg * a_wta - ig * gaba_others)
            a_wta.add_(0.30 * ((drive * net_gain).clamp_(0.0, 1.0) - a_wta))
        g1 = surprise_open * a_wta * a3

        eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * r3)
        self.m1.mul_(eff_leak).mul_(1.0 - g1).add_(g1 * branch_drive)
        latched_now = (g1 > 0.30).float()

        if train:
            tree_latches = latched_now.sum(dim=-1, keepdim=True)
            self.latch_ca.mul_(1.0 - (1.0 - self.ca_decay) * a3).add_(tree_latches * a3)
            self.theta_v.add_(
                hp["theta_step_lr"] * a3 * (self.latch_ca - self.target_latch_ca)
            ).clamp_(0.30, 2.40)

        m_clean = torch.tanh(2.5 * self.m1)
        z_trunk = torch.matmul(m_clean, self.C_trunk_T) - hp["trunk_theta"]
        h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
        slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

        vb2 = torch.matmul(self.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, self.d_out) + self.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        if train:
            ema_step = 0.015 * a2
            self.e2_ema.mul_(1.0 - ema_step).add_(ema_step * sig2)
        sfa2 = sig2 - self.e2_ema
        sfa2_col = sfa2.view(M, d_pyr, self.units_per_col)
        e_out = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, self.d_out)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        if train:
            g1_exp = g1.unsqueeze(-1)
            ret_p = (1.0 - g1_exp) * eff_leak.unsqueeze(-1)
            probe_gate = (
                0.03
                * (1.0 - branch_occ.unsqueeze(-1))
                * (v_depol > 0.75 * self.theta_v).float().unsqueeze(-1)
            )
            w_p = torch.maximum(g1_exp, probe_gate) * a4

            x_rep = x_t.view(M, 1, 1, d_in)
            x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
            self.ema_x_energy.mul_(1.0 - 0.005 * a4).add_(0.005 * a4 * x_energy)

            if self.is_input_area:
                shunt_denom = (1.0 + hp["self_shunt_alpha"] * v_depol.unsqueeze(-1).pow(2)) * (
                    0.75 + x_energy / 24.0
                )
            else:
                shunt_denom = 1.0 + hp["self_shunt_alpha"] * v_depol.unsqueeze(-1).pow(2)

            x_shunted = x_rep / shunt_denom
            self.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

            if self.is_input_area:
                x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
                volley_excess = F.relu(
                    x_energy / (self.ema_x_energy + 1e-6) - hp["hab_volley_thresh"]
                )
                hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + hp["hab_volley_k"])
                hab_tag = (v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0)) * a4
                self.E_hab_W1.mul_(0.992 * (1.0 - 0.85 * r4)).add_(hab_tag)

            # Pruned L_lat per Stage 1a Occam's razor finding; Grossberg WTA drives competition
            self.E_hebb_W1.mul_(ret_p).add_(
                g1_exp * torch.tanh(v_depol).unsqueeze(-1) * x_shunted * a4
            )

            self._last_slope2 = slope2
            self._last_slope_trunk = slope_trunk
            self._last_branch_slope = branch_slope
            self._last_col_feats = col_feats

        return e_out

    def propagate_apical_credit(self, va_l23, r2, r4, a2, send_to_lower=False):
        """
        Propagate SST-cancelled apical error va_l23 down through L2/3 -> Oblique Trunks -> Basal Dendrites,
        accumulating continuous-time eligibility tags E_W1, E_W2, E_b2.
        Optionally returns top-down apical credit for the lower cortical area via sleep-aligned B_in_fb.
        """
        hp = self.hp
        e_decay_4d = hp["e_decay"] * (1.0 - 0.85 * r4)
        e_decay_2d = hp["e_decay"] * (1.0 - 0.85 * r2)

        d_e2 = va_l23 * self._last_slope2 * a2
        d_e2_col = d_e2.view(self.M, self.d_pyr, self.units_per_col)
        va_col = torch.matmul(self.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
        va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(
            va_col[:, :, self.n_tree_feats :], shifts=1, dims=1
        )
        va_basal = va_dend[:, :, : self.B]
        va_trunk = va_dend[:, :, self.B :]
        va1_branch = va_basal + torch.matmul(va_trunk * self._last_slope_trunk, self.C_trunk)

        self.E_W1.mul_(e_decay_4d).add_(va1_branch.unsqueeze(-1) * self.P_W1)
        self.E_W2.mul_(e_decay_4d).add_(
            torch.matmul(d_e2_col.unsqueeze(-1), self._last_col_feats.unsqueeze(-2)) * self.W2_mask
        )
        self.E_b2.mul_(e_decay_2d).add_(d_e2)

        if send_to_lower:
            # Propagate apical dendritic error down to lower area L2/3 via sleep-aligned B_in_fb (~ W1^T)
            # with per-area apical tuft BAC gain homeostasis (prevents deep feedback vanishing!)
            d_branch = (va1_branch * self._last_branch_slope).reshape(self.M, self.d_pyr * self.B)
            va_lower = torch.bmm(self.B_in_fb, d_branch.unsqueeze(-1)).squeeze(-1)
            va_in_rms = va_l23.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6
            va_lo_rms = va_lower.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6
            # Match lower area apical tuft RMS cleanly to upper area signal (capped so noise isn't amplified)
            gain = (va_in_rms / va_lo_rms).clamp(0.2, 6.0)
            return va_lower * gain
        return None

    def apply_dopamine_update(self, dop_4d, dop_2d, lr_scale=1.0):
        hp = self.hp
        dW1 = (hp["apical_lr"] * lr_scale) * (dop_4d * torch.clamp(self.E_W1, -1.4, 1.4))
        dW1 = dW1 + (hp["hebb_lr"] * lr_scale) * (dop_4d * torch.clamp(self.E_hebb_W1, -1.2, 1.2))
        if self.is_input_area:
            unrew_ltd = F.relu(hp["dop_ltd_thresh"] - dop_4d) * torch.clamp(self.E_hab_W1, -1.5, 1.5)
            dW1 = dW1 - hp["hab_ltd_lr"] * unrew_ltd

        self.W1.add_(dW1)
        w_norms = self.W1.norm(dim=-1, keepdim=True) + 1e-6
        self.W1.mul_(0.92 + 0.08 * (hp["w1_target_norm"] / w_norms)).clamp_(-3.5, 3.5)

        self.W2.mul_(0.9995).add_(
            (0.28 * lr_scale) * (dop_4d * torch.clamp(self.E_W2, -1.0, 1.0))
        ).clamp_(-4.5, 4.5).mul_(self.W2_mask)
        self.b2.sub_(self.b2_init).mul_(0.999).add_(self.b2_init).add_(
            (0.08 * lr_scale) * (dop_2d * torch.clamp(self.E_b2, -1.0, 1.0))
        ).clamp_(-2.8, 2.8)

        self.E_W1.mul_(0.06)
        self.E_hebb_W1.mul_(0.06)
        self.E_hab_W1.mul_(0.06)
        self.E_W2.mul_(0.06)
        self.E_b2.mul_(0.06)


class StackedDendriticCortex:
    """
    v3 Deep 2-Area Stacked Dendritic Cortical Hierarchy:
      x_t [48]
        -> Area 1 (Sensory Association: 12 pyr x 8 branches -> 120 L2/3 units)
        -> Area 2 (Executive/PFC Working Memory: 10 pyr x 8 branches -> 160 L2/3 units,
                   receives Area 1 L2/3 output + optional cortical skip projection)
        -> Motor Readout W_out [2, d_motor]

    Features:
      - 4-to-5 learned layers with ZERO BPTT and ZERO weight transport
      - Multi-area strictly unipolar SWR sleep alignment (all 4 feedback pathways)
      - Continuous-time Martinotti SST cancellation across the hierarchy
      - Endogenous calmodulin-SK (n=4 Hill) sAHP reset (ZERO external reset_schedule)
      - Homeostatic band excitability (adapts to 2, 3, 4, or 5 sequential events!)
    """

    def __init__(
        self,
        M=48,
        d_in=48,
        d_out=2,
        use_cortico_skip=True,
        target_latch_band=(3.0, 3.0),
        hp_overrides=None,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_out = d_out
        self.use_cortico_skip = use_cortico_skip
        self.device = device

        self.hp = {
            "gate_bias": -4.0,
            "gate_volt_gain": 15.0,
            "gate_occ_pen": 8.0,
            "wta_self_gain": 1.25,
            "wta_inh_gain": 1.85,
            "plateau_leak": 0.9985,
            "trunk_theta": 1.35,
            "trunk_beta": 4.5,
            "theta_step_lr": 0.00025,
            "apical_gain": 2.50,
            "inter_area_gain": 2.00,
            "e_decay": 0.90,
            "apical_lr": 1.80,
            "hebb_lr": 0.045,
            "hab_ltd_lr": 0.24,
            "hab_volley_thresh": 2.60,
            "hab_volley_k": 0.35,
            "self_shunt_alpha": 0.35,
            "dop_ltd_thresh": 0.0,
            "sahp_decay": 0.62,
            "sahp_k": 0.025,
            "w1_target_norm": 2.00,
            "sst_lr": 0.35,
            "sst_decay": 0.0005,
            "sleep_sst_mult": 6,
            "sleep_lr": 0.35,
        }
        if hp_overrides:
            self.hp.update(hp_overrides)

        # Area 1: Full-width Sensory Association Cortex (16 pyr x 8 branches -> 256 L2/3 units)
        self.area1 = DendriticCorticalArea(
            M=M,
            d_in=d_in,
            d_pyr=16,
            B=8,
            units_per_col=16,
            w2_density=0.50,
            is_input_area=True,
            target_latch_band=target_latch_band,
            hp=self.hp,
            device=device,
        )
        # Area 2: Prefrontal / Executive Dendritic Cortex (8 pyr x 8 branches -> 160 L2/3 units)
        # Receives sparse unipolar inter-areal spikes from Area 1 L2/3!
        self.area2 = DendriticCorticalArea(
            M=M,
            d_in=self.area1.d_out,
            d_pyr=8,
            B=8,
            units_per_col=20,
            w2_density=0.50,
            is_input_area=False,
            target_latch_band=(2.8, 2.8),
            hp=self.hp,
            device=device,
        )

        # Motor Readout receives Area 2 L2/3 (+ optional biological cortico-motor skip from Area 1 L2/3)
        self.d_motor_in = self.area2.d_out + (self.area1.d_out if use_cortico_skip else 0)
        self.W_out = torch.randn(M, d_out, self.d_motor_in, device=device) * (
            0.25 / math.sqrt(self.d_motor_in)
        )
        self.b_out = torch.zeros(M, d_out, device=device)
        self.B_out_fb = torch.randn(M, self.d_motor_in, d_out, device=device) * (
            0.45 / math.sqrt(d_out)
        )

        # Martinotti SST tonic cancellation on motor->cortex top-down pathway
        self.d_sst = 16
        self.M_sst = torch.randn(M, self.d_sst, d_out, device=device) * (1.2 / math.sqrt(d_out))
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1)
        self.Q_sst = torch.zeros(M, self.d_motor_in, self.d_sst, device=device)

        # Endogenous sAHP + dopamine baselines
        self.c_sahp = torch.zeros(M, 1, 1, device=device)
        self.E_W_out = torch.zeros_like(self.W_out)
        self.E_b_out = torch.zeros_like(self.b_out)
        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.ep_count = 0

        self.run_unipolar_sleep(n_ripples=16, burst_len=256)

    def run_unipolar_sleep(self, n_ripples=4, burst_len=256):
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        sleep_lr = self.hp["sleep_lr"]
        target_out_rms = 0.45 / math.sqrt(self.d_out)

        # 1. Align Area 1 & Area 2 internal + inter-areal feedback pathways
        self.area1.sleep_align(n_ripples=n_ripples, burst_len=burst_len, align_in_fb=False)
        self.area2.sleep_align(n_ripples=n_ripples, burst_len=burst_len, align_in_fb=True)

        # 2. Align Motor -> Cortex feedback B_out_fb (~ W_out^T)
        for _ in range(n_ripples):
            n_m = F.relu(torch.randn(1, self.d_motor_in, R, device=self.device) + 0.25)
            n_m_ac = n_m - n_m.mean(dim=-1, keepdim=True)
            o_m = torch.bmm(self.W_out, n_m.expand(self.M, -1, -1))
            o_m_ac = o_m - o_m.mean(dim=-1, keepdim=True)
            cov_out = torch.bmm(n_m_ac.expand(self.M, -1, -1), o_m_ac.transpose(-1, -2)) * inv_r
            rms_out = cov_out.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B_out_fb.mul_(1.0 - sleep_lr).add_(
                cov_out * (sleep_lr * target_out_rms / rms_out)
            ).clamp_(-3.0, 3.0)

        # 3. Calibrate Martinotti SST Q_sst
        for _ in range(n_ripples * int(self.hp["sleep_sst_mult"])):
            spont_logits = torch.randn(self.M, self.d_out, device=self.device) * 1.1 + self.b_out
            e_s = 1.2 + torch.tanh(1.5 * spont_logits)
            rs_s = torch.sigmoid(torch.bmm(self.M_sst, e_s.unsqueeze(-1)).squeeze(-1) + self.b_sst)
            va_s = (
                torch.bmm(self.B_out_fb, e_s.unsqueeze(-1)).squeeze(-1)
                - torch.bmm(self.Q_sst, rs_s.unsqueeze(-1)).squeeze(-1)
            )
            rs_norm = rs_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
            dQ = torch.bmm(va_s.unsqueeze(-1), rs_s.unsqueeze(1)) / rs_norm - self.hp["sst_decay"] * self.Q_sst
            self.Q_sst.add_(0.40 * dQ).clamp_(-6.0, 6.0)

    def alignment_scores(self):
        c_a1 = F.cosine_similarity(
            (self.area1.B1_fb * self.area1.B1_mask).reshape(self.M, -1),
            (self.area1.W2.transpose(-1, -2) * self.area1.B1_mask).reshape(self.M, -1),
            dim=-1,
        ).mean().item()
        c_a2 = F.cosine_similarity(
            (self.area2.B1_fb * self.area2.B1_mask).reshape(self.M, -1),
            (self.area2.W2.transpose(-1, -2) * self.area2.B1_mask).reshape(self.M, -1),
            dim=-1,
        ).mean().item()
        c_inter = F.cosine_similarity(
            self.area2.B_in_fb.reshape(self.M, -1),
            self.area2.W1.view(self.M, self.area2.d_pyr * self.area2.B, self.area2.d_in).transpose(-1, -2).reshape(self.M, -1),
            dim=-1,
        ).mean().item()
        c_out = F.cosine_similarity(
            self.B_out_fb.reshape(self.M, -1),
            self.W_out.transpose(-1, -2).reshape(self.M, -1),
            dim=-1,
        ).mean().item()
        return {"cos_a1": c_a1, "cos_a2": c_a2, "cos_inter_a2_to_a1": c_inter, "cos_out": c_out}

    def step(self, x_t, is_decision=False, train=True):
        hp = self.hp
        c4 = self.c_sahp.pow(4)
        r3 = c4 / (c4 + hp["sahp_k"])
        self.c_sahp.mul_(hp["sahp_decay"])
        r2 = r3.view(self.M, 1)
        r4 = r3.unsqueeze(-1)
        a3, a2, a4 = 1.0 - r3, 1.0 - r2, 1.0 - r4

        # Forward pass: Area 1 -> sparse unipolar inter-areal spikes -> Area 2 -> Motor Readout
        e1 = self.area1.forward_step(x_t, r3, r2, r4, a3, a2, a4, train=train)
        # Unipolar L2/3->PFC axonal spikes: silences zero-mean background jitter between events
        x_a2 = 4.5 * F.relu(e1 - 0.04)
        e2 = self.area2.forward_step(x_a2, r3, r2, r4, a3, a2, a4, train=train)

        motor_in = torch.cat([e2, e1], dim=-1) if self.use_cortico_skip else e2
        logits_raw = torch.bmm(self.W_out, motor_in.unsqueeze(-1)).squeeze(-1) + self.b_out
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        if is_decision:
            self.last_act = (
                torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
            )

        if train:
            # Continuous-time Martinotti SST cancellation + hierarchical apical credit propagation
            e_rate = 1.2 + torch.tanh(1.5 * logits)
            rs = torch.sigmoid(torch.bmm(self.M_sst, e_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst)
            sst_inh = torch.bmm(self.Q_sst, rs.unsqueeze(-1)).squeeze(-1)

            if is_decision:
                va_out = F.one_hot(self.last_act, num_classes=self.d_out).float() - probs
                va_motor = hp["apical_gain"] * (
                    torch.bmm(self.B_out_fb, (e_rate + va_out).unsqueeze(-1)).squeeze(-1) - sst_inh
                )
                self.E_W_out = torch.bmm(va_out.unsqueeze(-1), motor_in.unsqueeze(1))
                self.E_b_out = va_out
            else:
                va_tonic = torch.bmm(self.B_out_fb, e_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                va_motor = hp["apical_gain"] * va_tonic
                rs_norm = rs.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ = (
                    torch.bmm(va_tonic.unsqueeze(-1), rs.unsqueeze(1)) / rs_norm
                    - hp["sst_decay"] * self.Q_sst
                )
                self.Q_sst.add_(hp["sst_lr"] * a2.unsqueeze(-1) * dQ).clamp_(-6.0, 6.0)

            va_a2 = va_motor[:, : self.area2.d_out]
            # Propagate credit down Area 2 AND across inter-areal feedback B_in_fb into Area 1!
            va_a1_from_a2 = self.area2.propagate_apical_credit(
                va_a2, r2, r4, a2, send_to_lower=True
            )
            # Gate inter-areal credit by the active unipolar L2/3->PFC spike mask (e1 > 0.04)
            spike_mask = (e1 > 0.04).float()
            va_a1 = (0.65 * va_a1_from_a2 * (0.20 + 0.80 * spike_mask))
            if self.use_cortico_skip:
                va_a1 = va_a1 + va_motor[:, self.area2.d_out :]
            self.area1.propagate_apical_credit(va_a1, r2, r4, a2, send_to_lower=False)

        if is_decision:
            self.c_sahp.fill_(1.0)

    def apply_dopamine(self, target, sleep_interval=20):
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

        self.area1.apply_dopamine_update(dop_4d, dop_2d, lr_scale=1.0)
        self.area2.apply_dopamine_update(dop_4d, dop_2d, lr_scale=0.85)

        self.W_out.mul_(0.9985).add_(
            0.022 * (dop_3d * torch.clamp(self.E_W_out, -1.0, 1.0))
        ).clamp_(-5.0, 5.0)
        self.b_out.mul_(0.997).add_(
            0.008 * (dop_2d * torch.clamp(self.E_b_out, -1.0, 1.0))
        ).clamp_(-2.0, 2.0)

        self.E_W_out.mul_(0.06)
        self.E_b_out.mul_(0.06)

        self.ep_count += 1
        if self.ep_count % sleep_interval == 0:
            self.run_unipolar_sleep(n_ripples=4, burst_len=256)

        return correct.mean().item()
