import math
import torch
import torch.nn.functional as F

from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology, sample_hyperparams


class CorticalHypercolumnNetworkV3:
    """
    Stage 2/3 v3.1 Architecture: Self-Organizing Cortical Hypercolumns with Column-Local
    Oja-Subspace Routing and Homeostatic Vigilance (Mountcastle hypercolumns + Oja PCA +
    Grossberg ART + Active Dendrites).

    Key properties:
      - Composed of H anatomically intact cortical hypercolumns (each = d_pyr_per_h locally wired dendritic trees).
      - Each hypercolumn h maintains a lightweight r_rank-vector subspace key R_h ([r_rank, d_in]), updated via
        1-shot residual imprinting for novel cues and Oja PCA refinement for familiar cues, followed by
        column-local modified Gram-Schmidt orthonormalization across the r_rank basis vectors.
      - Routing score is sign-invariant subspace energy ||R_h x_unit||^2 + bounded homeostatic excitability b_route[h]
        (0.20 for virgin columns, above ~0.063 expected random overlap for r_rank=3, d_in=48, far below learned
        resonance ~0.95; recruited columns drop immediately to 0.0).
      - Top-1 winner-take-all hypercolumn selection: ONLY the active hypercolumn runs L2/3 readout, SWR sleep
        alignment, and synaptic updates; all idle hypercolumns are 100% write-protected (zero update, zero decay).
      - Supports both 7-step Grossberg WTA and 1-step closed-form competitive shunting gate (`use_1step_wta=True`).
      - No autograd, no BPTT, no symmetric weight transport (B1_mask shares forward structural wiring topology;
        feedback weights B1_fb and B2_fb are learned locally via zero-buffer spontaneous SWR sleep alignment).
      - Uses Stage 1 v2.1 biophysical constants via sample_hyperparams() for clean v2.1 vs v3.1 comparability.
    """

    def __init__(
        self,
        M=4,
        d_in=48,
        n_hyper=1,
        d_pyr_per_h=16,
        units_per_col=20,
        B=8,
        n_graded=2,
        w2_density=0.50,
        r_rank=3,
        d3=2,
        use_1step_wta=False,
        feedback_signal="1bit_rl",
        graded_readout_gain=2.5,
        event_timed_homeo=False,
        use_sst=True,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.H = n_hyper
        self.d_pyr = d_pyr_per_h
        self.units_per_col = units_per_col
        self.B = B
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.w2_density = w2_density
        self.r_rank = r_rank
        self.use_1step_wta = use_1step_wta
        self.feedback_signal = feedback_signal
        self.graded_readout_gain = float(graded_readout_gain)
        self.event_timed_homeo = bool(event_timed_homeo)
        self.use_sst = bool(use_sst)
        self.device = device

        # Align core biophysical constants with frozen Stage 1 v2.1
        self.hp = sample_hyperparams(d_in=d_in)
        self.sahp_decay = float(self.hp["sahp_decay"])   # 0.62
        self.sahp_k = float(self.hp["sahp_k"])           # 0.025
        self.sst_decay = float(self.hp["sst_decay"])     # 0.0005

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats
        self.d2 = d_pyr_per_h * units_per_col
        self.d3 = int(d3)
        self.d_sst = 16

        # Exact fan-in muP width scaling inside each hypercolumn
        self.w3_lr = 0.022 * (320.0 / float(self.d2))
        self.b1_width_scale = math.sqrt(20.0 / float(units_per_col))
        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)

        # Hypercolumn-indexed weights [M, H, ...] (exact O(1)-in-H active compute & write sparsity)
        W1 = torch.randn(M, self.H, d_pyr_per_h, B, d_in, device=device)
        self.W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)

        self.W2_mask = (torch.rand(M, self.H, d_pyr_per_h, units_per_col, self.col_feat_dim, device=device) < w2_density).float()
        self.B1_mask = self.W2_mask.transpose(-1, -2)
        self.B1_active_count = self.B1_mask.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1.0)

        fan_in = w2_density * self.col_feat_dim
        self.W2 = (torch.randn(M, self.H, d_pyr_per_h, units_per_col, self.col_feat_dim, device=device) * (2.20 / math.sqrt(fan_in))) * self.W2_mask
        self.b2 = torch.linspace(-1.40, -0.30, units_per_col, device=device).repeat(d_pyr_per_h).view(1, 1, self.d2).expand(M, self.H, -1).clone()
        self.b2_init = self.b2.clone()
        self.e2_ema = torch.sigmoid(2.2 * self.b2).clone()

        self.W3 = torch.randn(M, self.H, self.d3, self.d2, device=device) * (0.25 / math.sqrt(self.d2))
        self.b3 = torch.zeros(M, self.H, self.d3, device=device)

        self.B1_fb = (torch.randn(M, self.H, d_pyr_per_h, self.col_feat_dim, units_per_col, device=device) * (self.b1_width_scale / math.sqrt(self.d2))) * self.B1_mask
        self.B2_fb = torch.randn(M, self.H, self.d2, self.d3, device=device) * (0.45 / math.sqrt(self.d3))

        self.M2_sst = torch.randn(M, self.d_sst, self.d3, device=device) * (1.2 / math.sqrt(self.d3))
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1).clone()
        self.Q2 = torch.zeros(M, self.H, self.d2, self.d_sst, device=device)

        # Column-local Oja-PCA subspace router per hypercolumn: [M, H, r_rank, d_in], initialized orthonormal
        R_raw = torch.randn(M, self.H, r_rank, d_in, device=device)
        self.R_sub = self._orthonormalize_rows(R_raw)
        self.b_route = torch.full((M, self.H), 0.20 if self.H > 1 else 0.0, device=device)
        self.h_usage = torch.zeros(M, self.H, device=device)
        self.h_ep_count = torch.zeros(M, self.H, dtype=torch.long, device=device)
        # Number of basis rows in R_sub[m, h] holding an imprinted cue direction (the rest are still random)
        self.r_filled = torch.zeros(M, self.H, dtype=torch.long, device=device)
        # Training episodes in which no cue was detected, so nothing was routed or written
        self.unrouted_episodes = torch.zeros(M, dtype=torch.long, device=device)

        # Per-hypercolumn homeostatic latch-rate sensor & reward baseline (no cross-context baseline interference)
        self.theta_v = torch.full((M, self.H, d_pyr_per_h, 1), 0.64, device=device)
        self.ca_decay = 0.97
        bin_frac = self.n_bin / float(B)
        self.target_latch_ca = (3.0 * bin_frac / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca = torch.full((M, self.H, d_pyr_per_h, 1), self.target_latch_ca, device=device)
        self.r_bar = torch.zeros(M, self.H, device=device)
        self.dop_scale = torch.ones(M, self.H, device=device)

        # Scale-agnostic sensory background/event-energy tracker (warm-started from first observed step/events)
        self.ema_bg_energy = torch.full((M, 1, 1, 1), 2.0, device=device)
        self.ema_log_event = torch.full((M, 1, 1, 1), math.log(8.0), device=device)
        self.bg_seeded = torch.zeros(M, dtype=torch.long, device=device)
        self.event_n = torch.zeros(M, 1, 1, 1, device=device)

        # Fast dynamical states (only active hypercolumn carries episode working memory; cleared by SK sAHP)
        self.m1 = torch.zeros(M, d_pyr_per_h, B, device=device)
        self.a_wta = torch.full((M, d_pyr_per_h, B), 0.02, device=device)
        self.c_sahp = torch.zeros(M, 1, 1, device=device)
        self.P_W1 = torch.zeros(M, d_pyr_per_h, B, d_in, device=device)
        self.E_hebb_W1 = torch.zeros(M, d_pyr_per_h, B, d_in, device=device)
        self.E_hab_W1 = torch.zeros(M, d_pyr_per_h, B, d_in, device=device)

        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.active_h = torch.zeros(M, dtype=torch.long, device=device)
        self.h_locked = torch.zeros(M, dtype=torch.bool, device=device)
        self.ep_count = 0
        self.total_hyper_updates = 0.0
        self.total_hyper_slots = 0

        self.run_unipolar_sleep_all(n_ripples=10, burst_len=128)

    @staticmethod
    def _orthonormalize_rows(R):
        # Column-local modified Gram-Schmidt along r_rank
        rows = []
        for i in range(R.shape[-2]):
            v = R[..., i, :]
            for u in rows:
                v = v - (v * u).sum(dim=-1, keepdim=True) * u
            v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
            rows.append(v)
        return torch.stack(rows, dim=-2)

    def count_active_forward_params(self):
        w1 = self.H * self.d_pyr * self.B * self.d_in
        rsub = (self.H * self.r_rank * self.d_in) if self.H > 1 else 0
        w2 = int(self.W2_mask[0].sum().item())
        b2 = self.H * self.d2
        w3 = self.H * self.d3 * self.d2
        b3 = self.H * self.d3
        th = self.H * self.d_pyr
        return w1 + rsub + w2 + b2 + w3 + b3 + th

    @torch.no_grad()
    def run_unipolar_sleep_all(self, n_ripples=10, burst_len=128):
        for h in range(self.H):
            h_idx = torch.full((self.M,), h, dtype=torch.long, device=self.device)
            self.run_unipolar_sleep_selected(h_idx, n_ripples=n_ripples, burst_len=burst_len)

    @torch.no_grad()
    def run_unipolar_sleep_selected(self, h_idx, n_ripples=4, burst_len=128, m_idx=None):
        """O(1)-in-H zero-buffer unipolar SWR sleep alignment on selected hypercolumn(s) h_idx [M].

        When m_idx is provided, only those replicas execute sleep; all other replicas remain untouched.
        """
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_b2_rms = 0.45 / math.sqrt(self.d3)
        target_b1_rms = (2.20 / math.sqrt(self.w2_density * self.col_feat_dim)) * self.b1_width_scale
        sleep_lr = 0.35
        if m_idx is None:
            m_idx = torch.arange(self.M, device=self.device)
        if m_idx.numel() == 0:
            return
        h_sel = h_idx[m_idx]
        M2_a = self.M2_sst[m_idx]
        b_sst_a = self.b_sst[m_idx]

        W3_a = self.W3[m_idx, h_sel]
        b3_a = self.b3[m_idx, h_sel]
        B2_a = self.B2_fb[m_idx, h_sel]
        W2_a = self.W2[m_idx, h_sel]
        B1_a = self.B1_fb[m_idx, h_sel]
        B1m_a = self.B1_mask[m_idx, h_sel]
        B1c_a = self.B1_active_count[m_idx, h_sel]
        Q2_a = self.Q2[m_idx, h_sel]

        for _ in range(n_ripples):
            n2_s = F.relu(torch.randn(self.d2, R, device=self.device) + 0.25)
            n2_ac = n2_s - n2_s.mean(dim=-1, keepdim=True)
            o3 = torch.matmul(W3_a, n2_s)
            o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
            cov_b2 = torch.matmul(n2_ac.unsqueeze(0), o3_ac.transpose(-1, -2)) * inv_r
            cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            B2_a = torch.clamp((1.0 - sleep_lr) * B2_a + sleep_lr * (cov_b2 * (target_b2_rms / cov_b2_rms)), -3.0, 3.0)

            r_col = F.relu(torch.randn(self.d_pyr, self.col_feat_dim, R, device=self.device) + 0.25)
            if (getattr(self, "ablation_flags", 0) & 8) != 0:
                r_col[:, self.B : self.n_tree_feats, :] = 0.0
                r_col[:, self.n_tree_feats + self.B :, :] = 0.0
            r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
            o2 = torch.matmul(W2_a, r_col.unsqueeze(0))
            o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
            cov_b1 = (torch.matmul(r_ac.unsqueeze(0), o2_ac.transpose(-1, -2)) * inv_r) * B1m_a
            cov_b1_rms = (cov_b1.pow(2).sum(dim=(-3, -2, -1), keepdim=True) / B1c_a).sqrt() + 1e-6
            B1_a = torch.clamp(((1.0 - sleep_lr) * B1_a + sleep_lr * (cov_b1 * (target_b1_rms / cov_b1_rms))) * B1m_a, -3.0, 3.0) * B1m_a

        if self.use_sst and (getattr(self, "ablation_flags", 0) & 16) == 0:
            for _ in range(n_ripples * 3):
                spont_logits = torch.randn(m_idx.numel(), self.d3, device=self.device) * 1.1 + b3_a
                e3_s = 1.2 + torch.tanh(1.5 * spont_logits)
                rs2_s = torch.sigmoid(torch.bmm(M2_a, e3_s.unsqueeze(-1)).squeeze(-1) + b_sst_a)
                va2_s = torch.bmm(B2_a, e3_s.unsqueeze(-1)).squeeze(-1) - torch.bmm(Q2_a, rs2_s.unsqueeze(-1)).squeeze(-1)
                rs2_n = rs2_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ2_s = torch.bmm(va2_s.unsqueeze(-1), rs2_s.unsqueeze(1)) / rs2_n - self.sst_decay * Q2_a
                Q2_a = torch.clamp(Q2_a + 0.40 * dQ2_s, -6.0, 6.0)

        self.B2_fb[m_idx, h_sel] = B2_a
        self.B1_fb[m_idx, h_sel] = B1_a
        self.Q2[m_idx, h_sel] = Q2_a

    def _home_column(self, cue_vecs, h_a, routed):
        """Return the column that should absorb this episode's cues [M].

        Normally h_a. If the first cue recruited a virgin column and a later cue in the same episode
        resonates (> 0.5 subspace energy) with an already-recruited column, cancel virgin recruitment
        and route cue absorption back to the existing column (skipping weight writes for this episode).
        """
        used = self.h_ep_count > 0  # [M, H]
        virgin = routed & ~used.gather(1, h_a.view(-1, 1)).squeeze(1)
        best = torch.zeros(self.M, self.H, device=self.device)
        for x_u, mask_c in cue_vecs:
            energy = torch.matmul(self.R_sub, x_u.view(self.M, 1, self.d_in, 1)).squeeze(-1).pow(2).sum(dim=-1)
            best = torch.maximum(best, energy * (used & mask_c.view(-1, 1)).float())
        match_e, match_h = best.max(dim=-1)
        return torch.where(virgin & (match_e > 0.5), match_h, h_a)

    def _update_router(self, cue_vecs, h_home, routed):
        """Imprint novel orthogonal cue directions into free basis rows of R_sub[h_home]; refine familiar ones via Oja."""
        M, r = self.M, self.r_rank
        m_idx = torch.arange(M, device=self.device)
        rows = torch.arange(r, device=self.device).view(1, r)
        R_old = self.R_sub[m_idx, h_home]
        R_a = R_old.clone()
        n_f = self.r_filled[m_idx, h_home].clone()
        for x_u, mask_c in cue_vecs:
            cue = mask_c & routed
            y = torch.bmm(R_a, x_u.unsqueeze(-1)).squeeze(-1)  # [M, r_rank]
            y_known = y * (rows < n_f.view(M, 1)).float()
            resid = x_u - torch.bmm(y_known.unsqueeze(1), R_a).squeeze(1)
            res_e = resid.pow(2).sum(dim=-1)
            novel = cue & (res_e > 0.5) & (n_f < r)
            # Oja subspace rule on familiar cues
            recon = torch.bmm(y.unsqueeze(1), R_a).squeeze(1)
            dR = y.unsqueeze(-1) * (x_u - recon).unsqueeze(1)
            R_a = R_a + 0.06 * (cue & ~novel).float().view(M, 1, 1) * dR
            # 1-shot imprint of novel cues (repeated cues have ~0 residual so they never duplicate rows)
            slot = (rows == n_f.view(M, 1)) & novel.view(M, 1)
            new_row = (resid / (res_e.sqrt().unsqueeze(-1) + 1e-6)).unsqueeze(1)
            R_a = self._orthonormalize_rows(torch.where(slot.unsqueeze(-1), new_row, R_a))
            n_f = n_f + novel.long()
        self.R_sub[m_idx, h_home] = torch.where(routed.view(M, 1, 1), R_a, R_old)
        self.r_filled[m_idx, h_home] = n_f

    def _compute_branch_wta(self, v_bin, occ_bin, th_a, a_eff):
        volt_exceed = F.relu(v_bin - th_a)
        surprise_open = torch.sigmoid(-4.0 + 15.0 * volt_exceed - 8.0 * occ_bin)
        avail_score = -4.5 * occ_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * th_a)) + self.cable_offset[:, :, :self.n_bin] - 0.75
        drive = torch.sigmoid(3.5 * avail_score)
        if self.use_1step_wta:
            # 1-step closed-form competitive shunting gate (matches 7-step Grossberg WTA winner amplitude ~1.0)
            w_comp = F.softmax(12.0 * avail_score, dim=-1)
            a_bin = drive * torch.clamp(w_comp * 1.05, 0.0, 1.0)
            self.a_wta[:, :, :self.n_bin] = a_bin
        else:
            a_bin = self.a_wta[:, :, :self.n_bin]
            for _ in range(7):
                gaba_others = a_bin.sum(dim=-1, keepdim=True) - a_bin
                net_gain = F.relu(1.0 + 1.25 * a_bin - 1.85 * gaba_others)
                a_bin = a_bin + 0.30 * (torch.clamp(drive * net_gain, 0.0, 1.0) - a_bin)
            self.a_wta[:, :, :self.n_bin] = a_bin
        return a_eff * (surprise_open * a_bin)

    @torch.no_grad()
    def run_episode(self, seq, target, t_dec, train=True, sleep_interval=20, return_dw_stats=False):
        M, H, d_pyr, B, d_in = self.M, self.H, self.d_pyr, self.B, self.d_in
        B_bin = self.n_bin
        m_idx = torch.arange(M, device=self.device)
        T = len(seq)

        self.h_locked.zero_()
        cue_vecs_ep = []

        correct = torch.zeros(M, device=self.device)
        dw_stats = None

        for t in range(T):
            x_t = seq[t]  # [M, d_in]
            is_dec = (t == t_dec)

            c4 = self.c_sahp.pow(4)
            r_eff = c4 / (c4 + self.sahp_k)
            self.c_sahp = self.sahp_decay * self.c_sahp
            a_eff = 1.0 - r_eff
            a4 = a_eff.unsqueeze(-1)
            r4 = r_eff.unsqueeze(-1)
            eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)
            eff_leak_4d = eff_leak.unsqueeze(-1)

            x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
            x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
            if train:
                unseeded = (self.bg_seeded == 0)
                if unseeded.any():
                    self.ema_bg_energy = torch.where(unseeded.view(M, 1, 1, 1), x_energy, self.ema_bg_energy)
                    self.bg_seeded = torch.ones_like(self.bg_seeded)
                bg_alpha = torch.where(x_energy < self.ema_bg_energy, 0.05, 0.005) * a4
                self.ema_bg_energy = (1.0 - bg_alpha) * self.ema_bg_energy + bg_alpha * x_energy
                is_event = (x_energy > 2.2 * self.ema_bg_energy).float() * a4
                # Scale-agnostic running mean over first ~100 events, then 1% EMA
                ev = (is_event > 0.5).float()
                self.event_n = self.event_n + ev
                ev_step = torch.maximum(0.01 * is_event, ev / self.event_n.clamp(min=1.0))
                self.ema_log_event = (1.0 - ev_step) * self.ema_log_event + ev_step * torch.log(x_energy)
            else:
                is_event = (x_energy > 2.2 * self.ema_bg_energy).float() * a4

            event_ref = torch.exp(self.ema_log_event)
            volley_excess = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
            v2_ex = volley_excess.pow(2)
            hill_gain = v2_ex / (v2_ex + 0.10)
            is_cue = (is_event.view(M) > 0.5) & (hill_gain.view(M) < 0.10) & (x_energy.view(M) < 1.35 * event_ref.view(M))

            # 1. Top-1 Winner-Take-All Cortical Hypercolumn Routing on first true cue (O(H * r_rank * d_in))
            if H > 1:
                x_unit = x_t / x_norm.view(M, 1)  # [M, d_in]
                need_route = is_cue & (~self.h_locked)
                if need_route.any():
                    proj = torch.matmul(self.R_sub, x_unit.view(M, 1, d_in, 1)).squeeze(-1)  # [M, H, r_rank]
                    sub_energy = proj.pow(2).sum(dim=-1)  # [M, H]
                    score = sub_energy + (self.b_route if train else 0.0)
                    winner = score.argmax(dim=-1)  # [M]
                    self.active_h = torch.where(need_route, winner, self.active_h)
                    self.h_locked = self.h_locked | need_route
                if train and is_cue.any():
                    cue_vecs_ep.append((x_unit.clone(), is_cue.clone()))

            gate_h = (self.h_locked.float().view(M, 1, 1) if H > 1 else 1.0)
            a_eff_h = a_eff * gate_h
            a4_h = a_eff_h.unsqueeze(-1)

            h_a = self.active_h  # [M]
            W1_a = self.W1[m_idx, h_a]       # [M, d_pyr, B, d_in]
            th_a = self.theta_v[m_idx, h_a]  # [M, d_pyr, 1]

            # 2. Dendritic branch depolarization + NMDA gate + WTA strictly on active hypercolumn
            u_branch = torch.bmm(W1_a.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
            v_depol = F.relu(u_branch)
            branch_drive = torch.tanh(0.85 * v_depol)
            branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

            branch_occ = self.m1
            self.a_wta = (1.0 - 0.80 * r_eff) * self.a_wta
            v_bin = v_depol[:, :, :B_bin]
            occ_bin = branch_occ[:, :, :B_bin]
            g1_bin = self._compute_branch_wta(v_bin, occ_bin, th_a, a_eff_h)

            m_bin = (1.0 - g1_bin) * (eff_leak * self.m1[:, :, :B_bin]) + g1_bin * branch_drive[:, :, :B_bin]
            v_gr = v_depol[:, :, B_bin:]
            gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(eff_leak * self.m1[:, :, B_bin:] + a_eff_h * (0.22 * gr_drive), 0.0, 1.8)
            self.m1 = torch.cat([m_bin, m_gr], dim=-1)

            if train:
                latched_bin = (g1_bin > 0.30).float()
                if self.event_timed_homeo:
                    ev_h = (is_event > 0.5).float().view(M, 1, 1) * gate_h
                    t_ca = (3.0 * (self.n_bin / float(self.B)) / 5.0) / (1.0 - self.ca_decay)
                    lca_a = (1.0 - ev_h * (1.0 - self.ca_decay)) * self.latch_ca[m_idx, h_a] + (a_eff_h * (is_event > 0.5).float().view(M, 1, 1)) * latched_bin.sum(dim=-1, keepdim=True)
                    th_new = torch.clamp(th_a + 0.00025 * (a_eff_h * (is_event > 0.5).float().view(M, 1, 1)) * (lca_a - t_ca), 0.35, 2.40)
                else:
                    lca_a = (1.0 - gate_h * (1.0 - self.ca_decay)) * self.latch_ca[m_idx, h_a] + a_eff_h * latched_bin.sum(dim=-1, keepdim=True)
                    th_new = torch.clamp(th_a + 0.00025 * a_eff_h * (lca_a - self.target_latch_ca), 0.35, 2.40)
                self.latch_ca[m_idx, h_a] = lca_a
                self.theta_v[m_idx, h_a] = th_new

                x_rep = x_t.view(M, 1, 1, d_in)
                pv_div = 0.75 + x_energy / 24.0
                self_shunt = 1.0 + 0.35 * v_depol.pow(2)
                x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))

                g1_bin_exp = g1_bin.unsqueeze(-1)
                probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_bin > 0.75 * th_a).float().unsqueeze(-1)
                ret_bin = (1.0 - g1_bin_exp) * eff_leak_4d
                w_p_bin = torch.maximum(g1_bin_exp, probe_gate) * a4_h
                gr_active = (v_gr > 0.55).float().unsqueeze(-1)
                ret_gr = eff_leak_4d.expand(M, d_pyr, self.n_graded, 1)
                w_p_gr = (0.22 * (0.15 + 0.85 * gr_active)) * a4_h
                ret_p = torch.cat([ret_bin, ret_gr], dim=2)
                w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
                self.P_W1 = ret_p * self.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)

                hab_tag = (a4_h * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
                self.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * self.E_hab_W1 + hab_tag

                hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
                w_hebb = torch.cat([g1_bin_exp, 0.22 * gr_active], dim=2) * a4_h
                self.E_hebb_W1 = ret_p * self.E_hebb_W1 + w_hebb * hebb_tag

            # 3. L2/3 Readout & Tonic SST strictly on active hypercolumn
            if train or is_dec:
                W2_a = self.W2[m_idx, h_a]
                W2m_a = self.W2_mask[m_idx, h_a]
                b2_a = self.b2[m_idx, h_a]
                b2i_a = self.b2_init[m_idx, h_a]
                e2ema_a = self.e2_ema[m_idx, h_a]
                W3_a = self.W3[m_idx, h_a]
                b3_a = self.b3[m_idx, h_a]
                B1_a = self.B1_fb[m_idx, h_a]
                B2_a = self.B2_fb[m_idx, h_a]
                Q2_a = self.Q2[m_idx, h_a]

                if self.n_graded > 0 and abs(self.graded_readout_gain - 2.5) > 1e-6:
                    m_clean = torch.cat([
                        torch.tanh(2.5 * self.m1[:, :, :B_bin]),
                        torch.tanh(self.graded_readout_gain * self.m1[:, :, B_bin:]),
                    ], dim=-1)
                else:
                    m_clean = torch.tanh(2.5 * self.m1)
                z_trunk = torch.matmul(m_clean, self.C_trunk.T) - 1.35
                h_trunk = torch.sigmoid(4.5 * z_trunk)
                slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
                soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
                col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

                vb2 = torch.matmul(W2_a, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, self.d2) + b2_a
                sig2 = torch.sigmoid(2.2 * vb2)
                if train:
                    if self.event_timed_homeo:
                        ev_sfa = ((is_event > 0.5).float().view(M, 1) if not is_dec else torch.ones(M, 1, device=self.device))
                        a_ema = 0.015 * a_eff_h.squeeze(-1) * ev_sfa
                    else:
                        a_ema = 0.015 * a_eff_h.squeeze(-1)
                    e2ema_a = (1.0 - a_ema) * e2ema_a + a_ema * sig2
                    self.e2_ema[m_idx, h_a] = e2ema_a
                sfa2_col = (sig2 - e2ema_a).view(M, d_pyr, self.units_per_col)
                e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, self.d2)
                slope2 = 2.2 * sig2 * (1.0 - sig2)

                logits_raw = torch.bmm(W3_a, e2.unsqueeze(-1)).squeeze(-1) + b3_a
                logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
                probs = F.softmax(logits, dim=-1)

                if train:
                    e3_rate = 1.2 + torch.tanh(1.5 * logits)
                    if self.use_sst:
                        rs2 = torch.sigmoid(torch.bmm(self.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst)
                        sst_inh = torch.bmm(Q2_a, rs2.unsqueeze(-1)).squeeze(-1)
                    else:
                        sst_inh = 0.0

                    if is_dec:
                        self.last_act = torch.multinomial(probs, 1).squeeze(-1)
                        correct = (self.last_act == target).float()

                        if self.feedback_signal == "local_vector_err":
                            va3 = F.one_hot(target, num_classes=self.d3).float() - probs
                        else:
                            va3 = F.one_hot(self.last_act, num_classes=self.d3).float() - probs
                        u3_td = e3_rate + 2.8 * va3
                        va2 = torch.bmm(B2_a, u3_td.unsqueeze(-1)).squeeze(-1) - sst_inh
                        d_e2 = va2 * slope2
                        d_e2_col = d_e2.view(M, d_pyr, self.units_per_col)
                        va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
                        va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(va_col[:, :, self.n_tree_feats :], shifts=1, dims=1)
                        va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, self.C_trunk)

                        # Write guard: only write when a cue routed this episode AND recruitment was not cancelled
                        routed = self.h_locked.clone() if H > 1 else torch.ones(M, dtype=torch.bool, device=self.device)
                        h_home = self._home_column(cue_vecs_ep, h_a, routed) if (H > 1 and len(cue_vecs_ep) > 0) else h_a
                        learn = routed & (h_home == h_a)
                        l1, l2, l3 = learn.view(M, 1), learn.view(M, 1, 1), learn.view(M, 1, 1, 1)
                        self.unrouted_episodes += (~routed).long()

                        # Per-hypercolumn dopamine RPE (isolated across contexts)
                        reward = correct * 2.0 - 1.0
                        rb_a = self.r_bar[m_idx, h_a]
                        ds_a = self.dop_scale[m_idx, h_a]
                        dop = reward - rb_a
                        self.r_bar[m_idx, h_a] = torch.where(learn, 0.96 * rb_a + 0.04 * reward, rb_a)
                        self.dop_scale[m_idx, h_a] = torch.where(learn, 0.95 * ds_a + 0.05 * dop.abs().clamp(min=0.25), ds_a)
                        ep_h = self.h_ep_count[m_idx, h_a] + learn.long()
                        self.h_ep_count[m_idx, h_a] = ep_h
                        warmup = (ep_h.float() / 15.0).clamp(max=1.0)

                        if self.feedback_signal == "local_vector_err":
                            dop_norm = warmup
                            dop_ltd = F.relu(-dop / ds_a)
                        else:
                            dop_norm = warmup * torch.clamp(dop / ds_a, -1.5, 1.5)
                            dop_ltd = F.relu(-dop_norm)

                        d4 = dop_norm.view(M, 1, 1, 1)
                        d3 = dop_norm.view(M, 1, 1)
                        d2 = dop_norm.view(M, 1)

                        EW1 = va1_branch.unsqueeze(-1) * self.P_W1
                        dW1 = (
                            1.80 * (d4 * torch.clamp(EW1, -1.4, 1.4))
                            + 0.045 * (d4 * torch.clamp(self.E_hebb_W1, -1.2, 1.2))
                            - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(self.E_hab_W1, -1.5, 1.5))
                        )
                        EW2 = torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * W2m_a
                        dW2 = 0.28 * (d4 * torch.clamp(EW2, -1.0, 1.0)) * W2m_a
                        EW3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))

                        if return_dw_stats:
                            dw_stats = (dW1[0].detach().clone(), dW2[0].detach().clone())

                        # WRITE-PROTECTED UPDATE: ONLY active hypercolumn h_a where learn is True!
                        W1_new = W1_a + dW1
                        w_norms = W1_new.norm(dim=-1, keepdim=True) + 1e-6
                        W1_new = torch.clamp(W1_new * (0.92 + 0.08 * (2.0 / w_norms)), -3.5, 3.5)
                        W2_new = torch.clamp(0.9995 * W2_a + dW2, -4.5, 4.5) * W2m_a
                        b2_new = torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + 0.08 * (d2 * torch.clamp(d_e2, -1.0, 1.0)), -2.8, 2.8)
                        W3_new = torch.clamp(0.9985 * W3_a + self.w3_lr * (d3 * torch.clamp(EW3, -1.0, 1.0)), -5.0, 5.0)
                        b3_new = torch.clamp(0.997 * b3_a + 0.008 * (d2 * torch.clamp(va3, -1.0, 1.0)), -2.0, 2.0)

                        self.W1[m_idx, h_a] = torch.where(l3, W1_new, W1_a)
                        self.W2[m_idx, h_a] = torch.where(l3, W2_new, W2_a)
                        self.b2[m_idx, h_a] = torch.where(l1, b2_new, b2_a)
                        self.W3[m_idx, h_a] = torch.where(l2, W3_new, W3_a)
                        self.b3[m_idx, h_a] = torch.where(l1, b3_new, b3_a)

                        if H > 1 and len(cue_vecs_ep) > 0:
                            self._update_router(cue_vecs_ep, h_home, routed)
                            win_oh = F.one_hot(h_home, num_classes=H).float()
                            self.h_usage = torch.where(routed.view(M, 1), 0.98 * self.h_usage + 0.02 * win_oh, self.h_usage)
                            self.b_route = torch.where(self.h_ep_count == 0, torch.full_like(self.b_route, 0.20), torch.zeros_like(self.b_route))

                        self.total_hyper_updates += learn.float().mean().item()
                        self.total_hyper_slots += H
                        self.ep_count += 1
                        # Independent per-replica sleep trigger (only due replicas sleep!)
                        due = learn & (ep_h > 0) & ((ep_h % sleep_interval) == 0)
                        if due.any():
                            self.run_unipolar_sleep_selected(
                                h_a, n_ripples=4, burst_len=128, m_idx=due.nonzero(as_tuple=False).squeeze(-1)
                            )
                    elif self.use_sst:
                        va2_t = torch.bmm(B2_a, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                        rs2_n = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                        dQ2 = torch.bmm(va2_t.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_n - self.sst_decay * Q2_a
                        self.Q2[m_idx, h_a] = torch.clamp(Q2_a + (0.35 * a_eff_h) * dQ2, -6.0, 6.0)
                else:
                    if is_dec:
                        self.last_act = logits_raw.argmax(dim=-1)
                        correct = (self.last_act == target).float()

            if is_dec:
                self.c_sahp.fill_(1.0)

        return correct.mean().item(), dw_stats
