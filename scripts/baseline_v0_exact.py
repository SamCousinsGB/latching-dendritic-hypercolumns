import math
import time
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)


class EarlyAbortError(RuntimeError):
    """Raised when fail_fast=True and leading biophysical indicators show a dead run."""


def check_dendritic_health(
    ep,
    rec_acc,
    p_task,
    p_dist,
    p_task0,
    p_dist0,
    mean_slp2,
    mean_va1,
    latches_per_tree,
    weights_ok,
):
    if not weights_ok:
        return "FAIL", "NaN or Inf detected in forward weights (W1/W2/W3)."

    if ep == 0:
        return "INIT", None

    if ep >= 50:
        if mean_slp2 < 0.03:
            return (
                "FAIL",
                f"Somatic readout saturated (slp2={mean_slp2:.3f} < 0.03); check W2 E/I balance.",
            )
        if mean_va1 < 5e-4:
            return (
                "FAIL",
                f"Apical credit starved (|va1|={mean_va1:.4f} < 0.0005); check unipolar sleep alignment.",
            )

    if ep >= 100 and (latches_per_tree < 0.25 or latches_per_tree > 7.40):
        return (
            "FAIL",
            f"Dendritic gate collapse (latches/tree={latches_per_tree:.2f}, target~3.00).",
        )

    if (
        ep >= 200
        and (p_dist > 34.0 or p_dist > p_dist0 + 12.0)
        and p_task < p_task0 + 3.0
    ):
        return (
            "FAIL",
            f"Captured by 4.5x distractors (Dist={p_dist:.1f}%, Task={p_task:.1f}%).",
        )

    if ep >= 500 and p_task < p_task0 + 3.0 and rec_acc < 55.0:
        return (
            "FAIL",
            f"Stalled near baseline (Acc={rec_acc:.1f}%, Task={p_task:.1f}% vs init {p_task0:.1f}%).",
        )
    if ep >= 800 and rec_acc < 56.0:
        return (
            "FAIL",
            f"3-event XOR readout failed to break chance by Ep {ep} (Acc={rec_acc:.1f}%).",
        )

    is_warn = (
        p_dist > p_dist0 + 5.0
        or mean_slp2 < 0.08
        or mean_va1 < 5e-3
        or (ep >= 200 and p_task < p_task0 + 1.0 and rec_acc < 54.0)
    )
    if is_warn:
        return "WARN", None
    if rec_acc >= 58.0 or (p_task >= p_task0 + 4.0 and p_dist <= p_dist0):
        return "GOOD", None
    return "WARM", None


# ==============================================================================
# 1. HIGHER-RANK HAAR-ROTATED 48D CONTINUOUS STREAMING BENCHMARK
# ==============================================================================
def make_random_subspaces(d_in=48, device="cpu", seed=2026):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)

    diag_signs = torch.diagonal(R).sign()
    diag_signs[diag_signs == 0.0] = 1.0
    Q = Q * diag_signs.unsqueeze(0)

    U_ctx = Q[:, 0:4]      # [d_in, 4]
    U_eva = Q[:, 4:8]      # [d_in, 4]
    U_evb = Q[:, 8:12]     # [d_in, 4]
    U_dist = Q[:, 12:20]   # [d_in, 8]

    # Canonical directions (||v||^2 = 4 -> amp=1.25 gives E=6.25)
    v_ctx = U_ctx @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_eva = U_eva @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_evb = U_evb @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)

    # 4-rank distractor bank (8 signed directions, ||v||^2 = 4 -> amp=2.65 gives E=28.09, ~4.5x)
    V_dist_bank = U_dist[:, 0:4] * 2.0

    return {
        "Q": Q,
        "U_ctx": U_ctx,
        "U_eva": U_eva,
        "U_evb": U_evb,
        "U_dist": U_dist,
        "v_ctx": v_ctx,
        "v_eva": v_eva,
        "v_evb": v_evb,
        "V_dist_bank": V_dist_bank,
    }


def make_adversarial_swapped_subspaces(subspaces, device="cpu"):
    Q = subspaces["Q"]
    U_ctx_new = Q[:, 12:16]
    U_eva_new = Q[:, 16:20]
    U_evb_new = Q[:, 20:24]
    U_dist_new = Q[:, 0:8]

    v_ctx = U_ctx_new @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_eva = U_eva_new @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_evb = U_evb_new @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    V_dist_bank = U_dist_new[:, 0:4] * 2.0

    return {
        "Q": Q,
        "U_ctx": U_ctx_new,
        "U_eva": U_eva_new,
        "U_evb": U_evb_new,
        "U_dist": U_dist_new,
        "v_ctx": v_ctx,
        "v_eva": v_eva,
        "v_evb": v_evb,
        "V_dist_bank": V_dist_bank,
    }


def generate_streaming_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=3,
    max_gap=6,
    ctx_amp=1.25,
    ev_amp=1.25,
    distractor_amp=2.65,
    subspace_jitter=0.14,
    iti_len=3,
    device="cpu",
):
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g0 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g1 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())

    t0 = g_pre
    t1 = t0 + 1 + g0
    t2 = t1 + 1 + g1
    t_dec = t2 + g_post
    T_total = t_dec + 1 + iti_len
    cue_times = [t0, t1, t2]

    ctx = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_a = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_b = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    target = ((ctx * ev_a * ev_b) > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    jit_ctx = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_ctx"].T)
    jit_eva = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_eva"].T)
    jit_evb = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_evb"].T)

    seq[t0] += ctx.unsqueeze(-1) * subspaces["v_ctx"].unsqueeze(0) * ctx_amp + jit_ctx
    seq[t1] += ev_a.unsqueeze(-1) * subspaces["v_eva"].unsqueeze(0) * ev_amp + jit_eva
    seq[t2] += ev_b.unsqueeze(-1) * subspaces["v_evb"].unsqueeze(0) * ev_amp + jit_evb

    dist_times = []
    if distractor_amp > 0:
        if t0 > 1:
            dist_times.append(int(torch.randint(0, t0, (1,)).item()))
        for start, end in [(t0 + 1, t1), (t1 + 1, t2)]:
            span = end - start
            if span >= 1:
                n_d = max(1, (span + 4) // 6)
                perm = torch.randperm(span)[:n_d] + start
                dist_times.extend(sorted(perm.tolist()))

        V_dist_bank = subspaces["V_dist_bank"]
        for td in dist_times:
            d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
            d_idx = torch.randint(0, V_dist_bank.shape[1], (M,), device=device)
            v_d = V_dist_bank[:, d_idx].T
            seq[td] += d_sign.unsqueeze(-1) * v_d * distractor_amp

    reset_schedule = [0.0] * T_total
    iti_profile = [0.95, 0.85, 0.65]
    for k in range(iti_len):
        reset_schedule[t_dec + 1 + k] = iti_profile[k] if k < len(iti_profile) else 0.45

    return seq, target, t_dec, reset_schedule, cue_times, dist_times, [ctx, ev_a, ev_b]


def measure_subspace_energy(W, subspaces):
    W_flat = W.reshape(-1, W.shape[-1])
    e_tot = W_flat.pow(2).sum().item() + 1e-8
    e_ctx = (W_flat @ subspaces["U_ctx"]).pow(2).sum().item()
    e_eva = (W_flat @ subspaces["U_eva"]).pow(2).sum().item()
    e_evb = (W_flat @ subspaces["U_evb"]).pow(2).sum().item()
    e_dist = (W_flat @ subspaces["U_dist"]).pow(2).sum().item()
    return (
        100.0 * e_ctx / e_tot,
        100.0 * (e_eva + e_evb) / e_tot,
        100.0 * e_dist / e_tot,
    )


# ==============================================================================
# 2. HIERARCHICAL UNIPOLAR DENDRITIC CIRCUIT
# ==============================================================================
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
        "apical_lr": 1.80,
        "hebb_lr": 0.045,
        "hab_ltd_lr": 0.24,
        "dop_ltd_thresh": 0.0,
        "w1_target_norm": 2.00,
        "sst_lr": 0.35,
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
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.w2_density = w2_density
        self.mode = mode
        self.device = device
        self.hp = sample_hyperparams(d_in=d_in)

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats
        self.units_per_col = 20
        self.d2 = d_pyr * self.units_per_col
        self.d3 = 2
        self.d_sst = 16

        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)

        W1 = torch.randn(M, d_pyr, B, d_in, device=device)
        self.W1 = self.hp["w1_target_norm"] * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)

        self.L_lat = torch.zeros(M, d_pyr, B, B, device=device)
        self.tril_mask = torch.tril(torch.ones(B, B, device=device), diagonal=-1).view(1, 1, B, B)

        self.W2_mask = (
            torch.rand(M, d_pyr, self.units_per_col, self.col_feat_dim, device=device)
            < self.w2_density
        ).float()
        self.B1_mask = self.W2_mask.transpose(-1, -2)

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

        self.theta_v = torch.full((M, d_pyr, 1), 0.64, device=device)
        self.ca_decay = 0.97
        self.target_latch_ca = (3.0 / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca = torch.full((M, d_pyr, 1), self.target_latch_ca, device=device)

        self.ema_x_energy = torch.full((M, 1, 1, 1), 8.0, device=device)

        self.m1 = torch.zeros(M, d_pyr, B, device=device)
        self.a_wta = torch.full((M, d_pyr, B), 0.02, device=device)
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

        if self.mode != "no_sleep":
            self.run_unipolar_sleep(n_ripples=16, burst_len=256)

    def run_unipolar_sleep(self, n_ripples=4, burst_len=256):
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_b2_rms = 0.45 / math.sqrt(self.d3)
        target_b1_rms = 2.20 / math.sqrt(self.w2_density * self.col_feat_dim)

        for _ in range(n_ripples):
            n2 = F.relu(torch.randn(self.M, self.d2, R, device=self.device) + 0.25)
            o3 = torch.bmm(self.W3, n2)
            n2_ac = n2 - n2.mean(dim=-1, keepdim=True)
            o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
            cov_b2 = torch.bmm(n2_ac, o3_ac.transpose(-1, -2)) * inv_r

            cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B2_fb = (1.0 - self.hp["sleep_lr"]) * self.B2_fb + self.hp["sleep_lr"] * (
                cov_b2 * (target_b2_rms / cov_b2_rms)
            )
            self.B2_fb = torch.clamp(self.B2_fb, -3.0, 3.0)

            r_col = F.relu(
                torch.randn(self.M, self.d_pyr, self.col_feat_dim, R, device=self.device) + 0.25
            )
            if self.mode == "no_trunk":
                r_col[:, :, self.B : self.n_tree_feats, :] = 0.0
                r_col[:, :, self.n_tree_feats + self.B :, :] = 0.0

            o2 = torch.matmul(self.W2, r_col)
            r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
            o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
            cov_b1 = (torch.matmul(r_ac, o2_ac.transpose(-1, -2)) * inv_r) * self.B1_mask

            active_count = self.B1_mask.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1.0)
            cov_b1_rms = (
                cov_b1.pow(2).sum(dim=(-3, -2, -1), keepdim=True) / active_count
            ).sqrt() + 1e-6
            self.B1_fb = (
                (1.0 - self.hp["sleep_lr"]) * self.B1_fb
                + self.hp["sleep_lr"] * (cov_b1 * (target_b1_rms / cov_b1_rms))
            ) * self.B1_mask
            self.B1_fb = torch.clamp(self.B1_fb, -3.0, 3.0) * self.B1_mask

        if self.mode != "no_sst":
            for _ in range(n_ripples * 3):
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
                    - 0.002 * self.Q2
                )
                self.Q2 = torch.clamp(self.Q2 + 0.40 * dQ2_s, -6.0, 6.0)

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
        neuromod_reset=0.0,
        is_decision=False,
        train=True,
        track_health=False,
        rec_probe=None,
    ):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        hp = self.hp

        u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)

        branch_drive = torch.tanh(0.85 * v_depol)
        pos_mask = (u_branch > 0.0).float()
        branch_slope = (0.05 + 0.95 * pos_mask) * (1.0 - branch_drive * branch_drive)

        if train and neuromod_reset == 0.0 and self.mode == "naive_oja":
            u_coop = v_depol[:, :, 0:1] * 0.65 + v_depol * 0.35
            oja_unmod = u_coop.unsqueeze(-1) * (
                x_t.view(M, 1, 1, d_in) - u_coop.unsqueeze(-1) * self.W1
            )
            self.W1 = torch.clamp(self.W1 + 0.025 * torch.clamp(oja_unmod, -0.6, 0.6), -4.0, 4.0)

        branch_occ = self.m1
        if self.mode == "no_latch":
            g1 = torch.full((M, d_pyr, B), 0.45 * (1.0 - neuromod_reset), device=self.device)
        elif neuromod_reset > 0.0:
            self.a_wta = 0.20 * self.a_wta
            g1 = torch.zeros_like(self.m1)
        else:
            volt_exceed = F.relu(v_depol - self.theta_v)
            surprise_open = torch.sigmoid(
                hp["gate_bias"]
                + hp["gate_volt_gain"] * volt_exceed
                - hp["gate_occ_pen"] * branch_occ
            )

            avail_score = (
                -4.5 * branch_occ
                + 2.60 * torch.tanh(1.10 * F.relu(v_depol - 0.65 * self.theta_v))
                + self.cable_offset
                - 0.75
            )
            drive = torch.sigmoid(3.5 * avail_score)
            for _ in range(7):
                gaba_others = self.a_wta.sum(dim=-1, keepdim=True) - self.a_wta
                net_gain = F.relu(
                    1.0
                    + hp["wta_self_gain"] * self.a_wta
                    - hp["wta_inh_gain"] * gaba_others
                )
                a_target = torch.clamp(drive * net_gain, 0.0, 1.0)
                self.a_wta = self.a_wta + 0.30 * (a_target - self.a_wta)

            g1 = surprise_open * self.a_wta

        eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * neuromod_reset)
        self.m1 = (1.0 - g1) * (eff_leak * self.m1) + g1 * branch_drive

        latched_now = (g1 > 0.30).float()
        if train and neuromod_reset == 0.0:
            tree_latches = latched_now.sum(dim=-1, keepdim=True)
            self.latch_ca = self.ca_decay * self.latch_ca + tree_latches
            self.theta_v = torch.clamp(
                self.theta_v + hp["theta_step_lr"] * (self.latch_ca - self.target_latch_ca),
                0.35,
                2.40,
            )

        if rec_probe is not None:
            rec_probe["u_pos"].append(v_depol[0, 0].detach().cpu().tolist())
            rec_probe["g1"].append(g1[0, 0].detach().cpu().tolist())
            rec_probe["m1"].append(self.m1[0, 0].detach().cpu().tolist())

        m_clean = torch.tanh(2.5 * self.m1)
        if self.mode == "no_trunk":
            h_trunk = torch.zeros(M, d_pyr, self.K, device=self.device)
            slope_trunk = torch.zeros_like(h_trunk)
        else:
            z_trunk = torch.matmul(m_clean, self.C_trunk.T) - hp["trunk_theta"]
            h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
            slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

        vb2 = torch.matmul(self.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, self.d2) + self.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        if train and neuromod_reset == 0.0:
            self.e2_ema = 0.985 * self.e2_ema + 0.015 * sig2
        sfa2 = sig2 - self.e2_ema
        sfa2_col = sfa2.view(M, d_pyr, self.units_per_col)
        pv_local = sfa2_col.mean(dim=-1, keepdim=True)
        e2 = (sfa2_col - pv_local).reshape(M, self.d2)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        logits_raw = torch.bmm(self.W3, e2.unsqueeze(-1)).squeeze(-1) + self.b3
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        slp2_val = None
        va1_val = None
        ent_val = None

        if is_decision:
            act_t = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
            self.last_act = act_t

        if train:
            if neuromod_reset > 0.0:
                self.P_W1 = eff_leak * self.P_W1
                self.E_hebb_W1 = eff_leak * self.E_hebb_W1
                self.E_hab_W1 = (0.992 * (1.0 - 0.85 * neuromod_reset)) * self.E_hab_W1
            else:
                g1_exp = g1.unsqueeze(-1)
                if self.mode == "no_latch":
                    ret_p = 0.65
                    w_p = 1.0
                else:
                    ret_p = (1.0 - g1_exp) * eff_leak
                    probe_gate = (
                        0.03
                        * (1.0 - branch_occ.unsqueeze(-1))
                        * (v_depol > 0.75 * self.theta_v).float().unsqueeze(-1)
                    )
                    w_p = torch.maximum(g1_exp, probe_gate)

                x_rep = x_t.view(M, 1, 1, d_in)
                x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
                self.ema_x_energy = 0.995 * self.ema_x_energy + 0.005 * x_energy
                x_shunted = x_rep / (1.0 + x_energy / 8.0)

                self.P_W1 = ret_p * self.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)

                if self.mode != "naive_oja":
                    if self.mode != "no_hab_ltd":
                        x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
                        volley_excess = F.relu(x_energy / (self.ema_x_energy + 1e-6) - 2.0)
                        hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 1.0)
                        hab_tag = (v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
                        hab_decay = ret_p if self.mode == "erased_hab" else 0.992
                        self.E_hab_W1 = hab_decay * self.E_hab_W1 + hab_tag

                    free_prox_gate = (branch_occ < 0.35).float()
                    v_free_prox = v_depol * free_prox_gate
                    lat_inh = torch.matmul(
                        self.L_lat * self.tril_mask, v_free_prox.unsqueeze(-1)
                    ).squeeze(-1)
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
                    self.L_lat = torch.clamp(
                        self.L_lat + hp["lat_lr"] * dL * free_pair_mask, 0.0, 2.5
                    )

                    hebb_tag = torch.tanh(u_eff_pos).unsqueeze(-1) * x_shunted
                    self.E_hebb_W1 = ret_p * self.E_hebb_W1 + g1_exp * hebb_tag

                e3_b = torch.tanh(1.5 * logits)
                e3_rate = 1.2 + e3_b
                rs2 = torch.sigmoid(
                    torch.bmm(self.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst
                )
                sst_inh = (
                    0.0
                    if self.mode == "no_sst"
                    else torch.bmm(self.Q2, rs2.unsqueeze(-1)).squeeze(-1)
                )

                if is_decision:
                    one_hot = F.one_hot(self.last_act, num_classes=self.d3).float()
                    va3 = one_hot - probs
                    u3_topdown = e3_rate + va3
                    va2 = torch.bmm(self.B2_fb, u3_topdown.unsqueeze(-1)).squeeze(-1) - sst_inh
                    d_e2 = va2 * slope2

                    d_e2_col = d_e2.view(M, d_pyr, self.units_per_col)
                    va_col = torch.matmul(self.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
                    va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(
                        va_col[:, :, self.n_tree_feats :], shifts=1, dims=1
                    )
                    va_basal = va_dend[:, :, :B]
                    va_trunk = va_dend[:, :, B:]
                    va1_branch = va_basal + torch.matmul(va_trunk * slope_trunk, self.C_trunk)

                    if track_health:
                        slp2_val = slope2.mean()
                        va1_val = va1_branch.abs().mean()
                        ent_val = -(probs * torch.log2(probs.clamp(min=1e-8))).sum(dim=-1).mean()

                    self.E_W1 = va1_branch.unsqueeze(-1) * self.P_W1
                    self.E_W2 = (
                        torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2))
                        * self.W2_mask
                    )
                    self.E_b2 = d_e2
                    self.E_W3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                    self.E_b3 = va3
                else:
                    if self.mode != "no_sst":
                        va2_tonic = (
                            torch.bmm(self.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1)
                            - sst_inh
                        )
                        rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                        dQ2 = (
                            torch.bmm(va2_tonic.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm
                            - 0.002 * self.Q2
                        )
                        self.Q2 = torch.clamp(self.Q2 + hp["sst_lr"] * dQ2, -6.0, 6.0)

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
            if self.mode != "no_hab_ltd":
                unrewarded_gate_ltd = F.relu(hp["dop_ltd_thresh"] - dop_4d) * torch.clamp(
                    self.E_hab_W1, -1.5, 1.5
                )
                dW1 = dW1 - hp["hab_ltd_lr"] * unrewarded_gate_ltd

        self.W1 = self.W1 + dW1
        if self.mode != "naive_oja":
            w_norms = self.W1.norm(dim=-1, keepdim=True) + 1e-6
            self.W1 = self.W1 * (0.92 + 0.08 * (hp["w1_target_norm"] / w_norms))
            self.W1 = torch.clamp(self.W1, -3.5, 3.5)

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

        self.E_W1 = self.E_W1 * 0.06
        self.E_hebb_W1 = self.E_hebb_W1 * 0.06
        self.E_hab_W1 = self.E_hab_W1 * 0.06
        self.E_W2 = self.E_W2 * 0.06
        self.E_b2 = self.E_b2 * 0.06
        self.E_W3 = self.E_W3 * 0.06
        self.E_b3 = self.E_b3 * 0.06

        self.ep_count += 1
        if self.mode != "no_sleep" and (self.ep_count % sleep_interval == 0):
            self.run_unipolar_sleep(n_ripples=4, burst_len=256)

        return correct.mean().item()


def run_dendritic_stream(
    subspaces,
    model=None,
    M=48,
    num_episodes=1500,
    d_in=48,
    min_gap=3,
    max_gap=6,
    ctx_amp=1.25,
    ev_amp=1.25,
    distractor_amp=2.65,
    sleep_interval=20,
    mode="full",
    train=True,
    verbose_progress=False,
    return_diagnostics=False,
    log_interval=100,
    fail_fast=False,
    device="cpu",
):
    if model is None:
        model = HierarchicalDendriticCircuit(M=M, d_in=d_in, mode=mode, device=device)

    acc_history = []
    subspace_history = []
    baseline_subspaces = None
    probe = None

    for ep in range(num_episodes):
        seq, target, t_dec, reset_sched, cue_times, dist_times, cues = generate_streaming_episode(
            model.M,
            subspaces=subspaces,
            d_in=d_in,
            min_gap=min_gap,
            max_gap=max_gap,
            ctx_amp=ctx_amp,
            ev_amp=ev_amp,
            distractor_amp=distractor_amp,
            device=device,
        )

        is_diag_step = (
            ep in (0, 50)
            or (ep > 0 and ep % log_interval == 0)
            or (return_diagnostics and ep % 250 == 0)
            or ep == num_episodes - 1
        )
        track_health = train and is_diag_step and (
            verbose_progress or return_diagnostics or fail_fast
        )
        dec_slp2 = 0.0
        dec_va1 = 0.0
        dec_ent = 0.0
        ep_latches = torch.zeros(model.M, model.d_pyr, model.B, device=device)

        rec_probe = None
        if return_diagnostics and (ep == num_episodes - 1):
            rec_probe = {
                "cue_times": cue_times,
                "dist_times": dist_times,
                "t_dec": t_dec,
                "cues": [c[0].item() for c in cues],
                "target": target[0].item(),
                "g1": [],
                "m1": [],
                "u_pos": [],
            }
            probe = rec_probe

        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = (t_idx == t_dec)
            latched_now, slp2_val, va1_val, ent_val = model.step(
                seq[t_idx],
                neuromod_reset=reset_sched[t_idx],
                is_decision=is_dec,
                train=train,
                track_health=track_health,
                rec_probe=rec_probe,
            )
            if reset_sched[t_idx] == 0.0:
                ep_latches = ep_latches + latched_now

            if is_dec:
                if track_health and slp2_val is not None:
                    dec_slp2 = slp2_val.item()
                    dec_va1 = va1_val.item()
                    dec_ent = ent_val.item()
                if train:
                    ep_acc = model.apply_dopamine(target, sleep_interval=sleep_interval)
                else:
                    ep_acc = (model.last_act == target).float().mean().item()

        acc_history.append(ep_acc)

        if track_health:
            p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
            p_task = p_c + p_e
            if baseline_subspaces is None:
                baseline_subspaces = (p_task, p_d)
            p_task0, p_dist0 = baseline_subspaces

            latches_per_tree = ep_latches.sum(dim=-1).mean().item()
            th_mean = model.theta_v.mean().item()
            rec_acc = 100.0 * (sum(acc_history[-80:]) / len(acc_history[-80:]))

            if return_diagnostics and (ep % 250 == 0 or ep == num_episodes - 1):
                subspace_history.append((ep, p_c, p_e, p_d))

            status, abort_reason = check_dendritic_health(
                ep=ep,
                rec_acc=rec_acc,
                p_task=p_task,
                p_dist=p_d,
                p_task0=p_task0,
                p_dist0=p_dist0,
                mean_slp2=dec_slp2,
                mean_va1=dec_va1,
                latches_per_tree=latches_per_tree,
                weights_ok=bool(
                    torch.isfinite(model.W1).all()
                    and torch.isfinite(model.W2).all()
                    and torch.isfinite(model.W3).all()
                ),
            )

            should_print = verbose_progress and (
                ep in (0, 50)
                or (ep > 0 and ep % log_interval == 0)
                or ep == num_episodes - 1
            )
            if should_print:
                dt_str = f"{p_task - p_task0:+5.1f}"
                dd_str = f"{p_d - p_dist0:+5.1f}"
                cos_b1, cos_b2 = model.feedback_alignment_scores()
                print(
                    f"    [Ep {ep:4d}/{num_episodes} | {status:4s}] "
                    f"Acc: {rec_acc:5.1f}% | "
                    f"Task: {p_task:4.1f}% ({dt_str}) | "
                    f"Dist: {p_d:4.1f}% ({dd_str}) | "
                    f"Latch: {latches_per_tree:3.1f}/tr (th:{th_mean:.2f}) | "
                    f"slp2:{dec_slp2:.2f} | |va1|:{dec_va1:.3f} | H:{dec_ent:.2f}b | "
                    f"cosB1:{cos_b1:.2f} B2:{cos_b2:.2f}",
                    flush=True,
                )

            if fail_fast and abort_reason is not None:
                raise EarlyAbortError(
                    f"[ABORT @ Ep {ep}/{num_episodes}] {abort_reason}"
                )

    window = min(100, len(acc_history))
    final_acc = sum(acc_history[-window:]) / window
    if return_diagnostics:
        W_norm = model.W1 / (model.W1.norm(dim=-1, keepdim=True) + 1e-6)
        gram = torch.matmul(W_norm, W_norm.transpose(-1, -2))
        B = model.B
        off_diag_abs = (gram.abs().sum(dim=(-1, -2)) - B) / (B * (B - 1))
        mean_abs_cos = off_diag_abs.mean().item()
        cos_b1, cos_b2 = model.feedback_alignment_scores()
        l_active = model.L_lat.masked_select(model.tril_mask.bool())
        probe["sat_stats"] = {
            "W1_max_clamp_%": 100.0 * (model.W1.abs() >= 3.499).float().mean().item(),
            "theta_floor_%": 100.0 * (model.theta_v <= 0.351).float().mean().item(),
            "L_lat_ceil_%": 100.0 * (l_active >= 2.499).float().mean().item(),
            "cos_B1_W2T": cos_b1,
            "cos_B2_W3T": cos_b2,
        }
        return model, final_acc, acc_history, subspace_history, probe, mean_abs_cos
    return model, final_acc


# ==============================================================================
# 3. FAIR CONTINUOUS-STREAM BASELINES (Matched Coincidence Readout + Volley Hab-LTD)
# ==============================================================================
class ContinuousGatedRFLOBaseline:
    def __init__(
        self,
        M=48,
        d_in=48,
        use_hab_ltd=False,
        one_step_tbptt=False,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_hid = 48
        self.d_mlp = 128
        self.d_out = 2
        self.d_sst = 16
        self.shifts = [1, 2, 4, 8]
        self.d_feat = self.d_hid * (1 + len(self.shifts))
        self.use_hab_ltd = use_hab_ltd
        self.one_step_tbptt = one_step_tbptt
        self.device = device
        self.w_in_target_norm = 2.00

        W_in = torch.randn(M, self.d_hid, d_in, device=device)
        self.W_in = self.w_in_target_norm * W_in / (W_in.norm(dim=-1, keepdim=True) + 1e-6)
        self.W_rec = torch.randn(M, self.d_hid, self.d_hid, device=device) * (
            0.75 / math.sqrt(self.d_hid)
        )
        self.b_hid = (
            torch.linspace(-0.8, 0.8, self.d_hid, device=device)
            .unsqueeze(0)
            .expand(M, -1)
            .clone()
        )

        self.W_z_in = torch.randn(M, self.d_hid, d_in, device=device) / math.sqrt(d_in)
        self.W_z_rec = torch.randn(M, self.d_hid, self.d_hid, device=device) * (
            0.5 / math.sqrt(self.d_hid)
        )
        self.b_z = torch.full((M, self.d_hid), -2.2, device=device)

        self.W_ro1 = torch.randn(M, self.d_mlp, self.d_feat, device=device) * (
            2.20 / math.sqrt(self.d_feat)
        )
        self.b_ro1 = (
            torch.linspace(-1.40, -0.30, self.d_mlp, device=device)
            .unsqueeze(0)
            .expand(M, -1)
            .clone()
        )
        self.b_ro1_init = self.b_ro1.clone()
        self.e_ro1_ema = torch.sigmoid(2.2 * self.b_ro1).clone()

        self.W_out = torch.randn(M, self.d_out, self.d_mlp, device=device) * (
            0.25 / math.sqrt(self.d_mlp)
        )
        self.b_out = torch.zeros(M, self.d_out, device=device)

        self.B_fb_ro1 = torch.randn(M, self.d_mlp, self.d_out, device=device) * (
            0.45 / math.sqrt(self.d_out)
        )
        self.B_fb_hid = torch.randn(M, self.d_feat, self.d_mlp, device=device) / math.sqrt(
            self.d_mlp
        )

        self.M_sst = torch.randn(M, self.d_sst, self.d_out, device=device) * (
            1.2 / math.sqrt(self.d_out)
        )
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1)
        self.Q_sst = torch.zeros(M, self.d_mlp, self.d_sst, device=device)

        self.ema_x_energy = torch.full((M, 1, 1), 8.0, device=device)

        self.h = torch.zeros(M, self.d_hid, device=device)
        self.p_in = torch.zeros_like(self.W_in)
        self.p_rec = torch.zeros_like(self.W_rec)
        self.p_z_in = torch.zeros_like(self.W_z_in)
        self.p_z_rec = torch.zeros_like(self.W_z_rec)

        self.E_in = torch.zeros_like(self.W_in)
        self.E_rec = torch.zeros_like(self.W_rec)
        self.E_z_in = torch.zeros_like(self.W_z_in)
        self.E_z_rec = torch.zeros_like(self.W_z_rec)
        self.E_ro1 = torch.zeros_like(self.W_ro1)
        self.E_b_ro1 = torch.zeros_like(self.b_ro1)
        self.E_out = torch.zeros_like(self.W_out)
        self.E_b_out = torch.zeros_like(self.b_out)

        self.E_hab_in = torch.zeros_like(self.W_in)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.ep_count = 0

        if not self.one_step_tbptt:
            self.run_unipolar_sleep(n_ripples=16, burst_len=256)

    def run_unipolar_sleep(self, n_ripples=4, burst_len=256):
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_ro1_rms = 0.45 / math.sqrt(self.d_out)
        target_hid_rms = 2.20 / math.sqrt(self.d_feat)

        for _ in range(n_ripples):
            n_m = F.relu(torch.randn(self.M, self.d_mlp, R, device=self.device) + 0.25)
            o_m = torch.bmm(self.W_out, n_m)
            n_m_ac = n_m - n_m.mean(dim=-1, keepdim=True)
            o_m_ac = o_m - o_m.mean(dim=-1, keepdim=True)
            cov_ro1 = torch.bmm(n_m_ac, o_m_ac.transpose(-1, -2)) * inv_r
            rms_ro1 = cov_ro1.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B_fb_ro1 = torch.clamp(
                0.65 * self.B_fb_ro1 + 0.35 * (cov_ro1 * (target_ro1_rms / rms_ro1)), -3.0, 3.0
            )

            n_f = F.relu(torch.randn(self.M, self.d_feat, R, device=self.device) + 0.25)
            o_f = torch.bmm(self.W_ro1, n_f)
            n_f_ac = n_f - n_f.mean(dim=-1, keepdim=True)
            o_f_ac = o_f - o_f.mean(dim=-1, keepdim=True)
            cov_hid = torch.bmm(n_f_ac, o_f_ac.transpose(-1, -2)) * inv_r
            rms_hid = cov_hid.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B_fb_hid = torch.clamp(
                0.65 * self.B_fb_hid + 0.35 * (cov_hid * (target_hid_rms / rms_hid)), -3.0, 3.0
            )

        for _ in range(n_ripples * 3):
            spont_logits = torch.randn(self.M, self.d_out, device=self.device) * 1.1 + self.b_out
            e_s = 1.2 + torch.tanh(1.5 * spont_logits)
            rs_s = torch.sigmoid(
                torch.bmm(self.M_sst, e_s.unsqueeze(-1)).squeeze(-1) + self.b_sst
            )
            va_s = (
                torch.bmm(self.B_fb_ro1, e_s.unsqueeze(-1)).squeeze(-1)
                - torch.bmm(self.Q_sst, rs_s.unsqueeze(-1)).squeeze(-1)
            )
            rs_norm = rs_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
            dQ_s = (
                torch.bmm(va_s.unsqueeze(-1), rs_s.unsqueeze(1)) / rs_norm
                - 0.002 * self.Q_sst
            )
            self.Q_sst = torch.clamp(self.Q_sst + 0.40 * dQ_s, -6.0, 6.0)

    def step(self, x_t, neuromod_reset=0.0, is_decision=False, train=True):
        eff_keep = 1.0 - 0.85 * neuromod_reset
        h_prev = self.h * eff_keep
        z_pre = (
            torch.bmm(self.W_z_in, x_t.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(self.W_z_rec, h_prev.unsqueeze(-1)).squeeze(-1)
            + self.b_z
            - 4.0 * neuromod_reset
        )
        z = torch.sigmoid(z_pre)
        dz = (z * (1.0 - z)).unsqueeze(-1)

        v_in = torch.bmm(self.W_in, x_t.unsqueeze(-1)).squeeze(-1)
        v = v_in + torch.bmm(self.W_rec, h_prev.unsqueeze(-1)).squeeze(-1) + self.b_hid
        cand = torch.tanh(v)
        dcand = (1.0 - cand * cand).unsqueeze(-1)

        self.h = (1.0 - z) * h_prev + z * cand

        rolled_list = [torch.roll(self.h, shifts=s, dims=-1) for s in self.shifts]
        quad_list = [self.h * r for r in rolled_list]
        feats = torch.cat([self.h] + quad_list, dim=-1)

        ro1_pre = torch.bmm(self.W_ro1, feats.unsqueeze(-1)).squeeze(-1) + self.b_ro1
        sig_ro1 = torch.sigmoid(2.2 * ro1_pre)
        if train and neuromod_reset == 0.0:
            self.e_ro1_ema = 0.985 * self.e_ro1_ema + 0.015 * sig_ro1
        sfa_ro1 = sig_ro1 - self.e_ro1_ema
        e_ro1 = sfa_ro1 - sfa_ro1.mean(dim=-1, keepdim=True)
        slope_ro1 = 2.2 * sig_ro1 * (1.0 - sig_ro1)

        logits_raw = torch.bmm(self.W_out, e_ro1.unsqueeze(-1)).squeeze(-1) + self.b_out
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        if is_decision:
            self.last_act = (
                torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
            )

        if train:
            if neuromod_reset > 0.0:
                self.p_in = eff_keep * self.p_in
                self.p_rec = eff_keep * self.p_rec
                self.p_z_in = eff_keep * self.p_z_in
                self.p_z_rec = eff_keep * self.p_z_rec
                self.E_hab_in = (0.992 * eff_keep) * self.E_hab_in
            else:
                keep = 0.0 if self.one_step_tbptt else (1.0 - z).unsqueeze(-1)
                z_exp = z.unsqueeze(-1)
                diff_cand = (cand - h_prev).unsqueeze(-1)

                self.p_in = keep * self.p_in + z_exp * dcand * x_t.unsqueeze(1)
                self.p_rec = keep * self.p_rec + z_exp * dcand * h_prev.unsqueeze(1)
                self.p_z_in = keep * self.p_z_in + diff_cand * dz * x_t.unsqueeze(1)
                self.p_z_rec = keep * self.p_z_rec + diff_cand * dz * h_prev.unsqueeze(1)

                x_energy = x_t.pow(2).sum(dim=-1).view(self.M, 1, 1) + 1.0
                self.ema_x_energy = 0.995 * self.ema_x_energy + 0.005 * x_energy

                if self.use_hab_ltd:
                    x_norm = x_t.norm(dim=-1).view(self.M, 1, 1).clamp(min=1e-6)
                    volley_excess = F.relu(x_energy / (self.ema_x_energy + 1e-6) - 2.0)
                    hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 1.0)
                    hab_tag = (v_in.unsqueeze(-1) * hill_gain) * (x_t.unsqueeze(1) / (x_norm + 1.0))
                    self.E_hab_in = 0.992 * self.E_hab_in + hab_tag

                e_rate = 1.2 + torch.tanh(1.5 * logits)
                rs = torch.sigmoid(
                    torch.bmm(self.M_sst, e_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst
                )

                if is_decision:
                    err_out = F.one_hot(self.last_act, 2).float() - probs

                    if self.one_step_tbptt:
                        va_ro1 = torch.bmm(
                            self.W_out.transpose(-1, -2), err_out.unsqueeze(-1)
                        ).squeeze(-1)
                        d_ro1 = va_ro1 * slope_ro1
                        d_feat_fb = torch.bmm(
                            self.W_ro1.transpose(-1, -2), d_ro1.unsqueeze(-1)
                        ).squeeze(-1)
                    else:
                        u_top = e_rate + err_out
                        va_ro1 = (
                            torch.bmm(self.B_fb_ro1, u_top.unsqueeze(-1)).squeeze(-1)
                            - torch.bmm(self.Q_sst, rs.unsqueeze(-1)).squeeze(-1)
                        )
                        d_ro1 = va_ro1 * slope_ro1
                        d_feat_fb = torch.bmm(self.B_fb_hid, d_ro1.unsqueeze(-1)).squeeze(-1)

                    fb_h_vec = d_feat_fb[:, : self.d_hid].clone()
                    for idx_s, s in enumerate(self.shifts):
                        df_quad = d_feat_fb[:, (idx_s + 1) * self.d_hid : (idx_s + 2) * self.d_hid]
                        fb_h_vec = (
                            fb_h_vec
                            + df_quad * rolled_list[idx_s]
                            + torch.roll(df_quad * self.h, shifts=-s, dims=-1)
                        )
                    fb_h = fb_h_vec.unsqueeze(-1)

                    self.E_out = torch.bmm(err_out.unsqueeze(-1), e_ro1.unsqueeze(1))
                    self.E_b_out = err_out
                    self.E_ro1 = torch.bmm(d_ro1.unsqueeze(-1), feats.unsqueeze(1))
                    self.E_b_ro1 = d_ro1
                    self.E_in = fb_h * self.p_in
                    self.E_rec = fb_h * self.p_rec
                    self.E_z_in = fb_h * self.p_z_in
                    self.E_z_rec = fb_h * self.p_z_rec
                elif not self.one_step_tbptt:
                    va_tonic = (
                        torch.bmm(self.B_fb_ro1, e_rate.unsqueeze(-1)).squeeze(-1)
                        - torch.bmm(self.Q_sst, rs.unsqueeze(-1)).squeeze(-1)
                    )
                    rs_norm = rs.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ = (
                        torch.bmm(va_tonic.unsqueeze(-1), rs.unsqueeze(1)) / rs_norm
                        - 0.002 * self.Q_sst
                    )
                    self.Q_sst = torch.clamp(self.Q_sst + 0.35 * dQ, -6.0, 6.0)

    def apply_dopamine(self, target, sleep_interval=20):
        corr = (self.last_act == target).float()
        rew = corr * 2.0 - 1.0
        dop_raw = rew - self.r_bar
        self.r_bar = 0.96 * self.r_bar + 0.04 * rew
        self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop_raw.abs().clamp(min=0.25)
        warmup = min(1.0, (self.ep_count + 1) / 15.0)
        dop_3d = (warmup * torch.clamp(dop_raw / self.dop_scale, -1.5, 1.5)).view(self.M, 1, 1)
        dop_2d = dop_3d.squeeze(-1)

        dW_in = 0.28 * torch.clamp(dop_3d * self.E_in, -1.0, 1.0)
        if self.use_hab_ltd:
            unrew = F.relu(0.0 - dop_3d) * torch.clamp(self.E_hab_in, -1.5, 1.5)
            dW_in = dW_in - 0.24 * unrew

        self.W_out = torch.clamp(
            0.9985 * self.W_out + 0.022 * torch.clamp(dop_3d * self.E_out, -1.0, 1.0), -4.0, 4.0
        )
        self.b_out = torch.clamp(
            0.997 * self.b_out + 0.008 * torch.clamp(dop_2d * self.E_b_out, -1.0, 1.0), -2.0, 2.0
        )
        self.W_ro1 = torch.clamp(
            0.9995 * self.W_ro1 + 0.28 * torch.clamp(dop_3d * self.E_ro1, -1.0, 1.0), -4.0, 4.0
        )
        self.b_ro1 = torch.clamp(
            self.b_ro1_init
            + 0.999 * (self.b_ro1 - self.b_ro1_init)
            + 0.08 * torch.clamp(dop_2d * self.E_b_ro1, -1.0, 1.0),
            -2.8,
            2.8,
        )
        self.W_in = torch.clamp(self.W_in + dW_in, -3.5, 3.5)
        if self.use_hab_ltd:
            w_norms = self.W_in.norm(dim=-1, keepdim=True) + 1e-6
            self.W_in = self.W_in * (0.92 + 0.08 * (self.w_in_target_norm / w_norms))
        self.W_rec = torch.clamp(
            self.W_rec + 0.10 * torch.clamp(dop_3d * self.E_rec, -1.0, 1.0), -2.0, 2.0
        )
        self.W_z_in = torch.clamp(
            self.W_z_in + 0.18 * torch.clamp(dop_3d * self.E_z_in, -1.0, 1.0), -3.5, 3.5
        )
        self.W_z_rec = torch.clamp(
            self.W_z_rec + 0.08 * torch.clamp(dop_3d * self.E_z_rec, -1.0, 1.0), -2.0, 2.0
        )

        self.E_in *= 0.06
        self.E_rec *= 0.06
        self.E_z_in *= 0.06
        self.E_z_rec *= 0.06
        self.E_hab_in *= 0.06
        self.E_ro1 *= 0.06
        self.E_b_ro1 *= 0.06
        self.E_out *= 0.06
        self.E_b_out *= 0.06

        self.ep_count += 1
        if (not self.one_step_tbptt) and (self.ep_count % sleep_interval == 0):
            self.run_unipolar_sleep(n_ripples=4, burst_len=256)

        return corr.mean().item()


def run_rflo_stream(
    subspaces,
    model=None,
    M=48,
    num_episodes=1500,
    d_in=48,
    min_gap=3,
    max_gap=6,
    distractor_amp=2.65,
    sleep_interval=20,
    use_hab_ltd=False,
    one_step_tbptt=False,
    train=True,
    device="cpu",
):
    if model is None:
        model = ContinuousGatedRFLOBaseline(
            M=M,
            d_in=d_in,
            use_hab_ltd=use_hab_ltd,
            one_step_tbptt=one_step_tbptt,
            device=device,
        )

    acc_hist = []
    for _ in range(num_episodes):
        seq, targ, t_dec, reset_sched, _, _, _ = generate_streaming_episode(
            model.M,
            subspaces=subspaces,
            d_in=d_in,
            min_gap=min_gap,
            max_gap=max_gap,
            distractor_amp=distractor_amp,
            device=device,
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = (t_idx == t_dec)
            model.step(
                seq[t_idx],
                neuromod_reset=reset_sched[t_idx],
                is_decision=is_dec,
                train=train,
            )
            if is_dec:
                if train:
                    ep_acc = model.apply_dopamine(targ, sleep_interval=sleep_interval)
                else:
                    ep_acc = (model.last_act == targ).float().mean().item()
        acc_hist.append(ep_acc)

    window = min(100, len(acc_hist))
    p_c, p_e, p_d = measure_subspace_energy(model.W_in, subspaces)
    return model, sum(acc_hist[-window:]) / window, (p_c, p_e, p_d)


def main():
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    d_in = 48
    B_branches = 8
    K_trunks = 24
    w2_density = 0.50
    M_eval = 48
    T_episodes = 1500
    sleep_int = 20

    subspaces = make_random_subspaces(d_in=d_in, device=device, seed=2026)
    dend_params, rflo_params, dend_state = count_model_budgets(
        d_in=d_in, d_pyr=16, B=B_branches, K=K_trunks, w2_density=w2_density
    )

    print("=" * 124)
    print(
        "EXPERIMENT 1: CONTINUOUS-STREAM HIERARCHICAL UNIPOLAR DENDRITIC CIRCUIT "
        f"(48D Higher-Rank, B={B_branches}, Trunks={K_trunks}, ZERO Resets)"
    )
    print("=" * 124)
    print(
        f"  Local {int(100 * w2_density)}% 2-tree microcolumns (8x faster), resting-b2 homeostasis, soft-capped train logits,\n"
        "  un-damped volley Hill Hab-LTD (dop<0), deadlock-free WTA ODE, unipolar SWR sleep (R=256).\n"
        f"  Forward Budget -> Dendritic: {dend_params:,} active params (O(1) state={dend_state:,}) | "
        f"Gated RFLO: {rflo_params:,} params."
    )
    print("-" * 124)

    try:
        t_d0 = time.time()
        dend_model, full_acc, _, sub_hist, probe, mean_abs_cos = run_dendritic_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            mode="full",
            verbose_progress=True,
            return_diagnostics=True,
            log_interval=100,
            fail_fast=True,
            device=device,
        )
    except EarlyAbortError as err:
        print(f"\n  ! {err}", flush=True)
        print("  ! Running diagnostic trio (No-Hab-LTD, Hab-RFLO, 1-Step TBPTT @ 600 eps) before exit...\n", flush=True)
        diag_eps = 600
        _, nh_acc = run_dendritic_stream(
            subspaces=subspaces, M=M_eval, num_episodes=diag_eps, d_in=d_in,
            sleep_interval=sleep_int, mode="no_hab_ltd", verbose_progress=True,
            log_interval=200, fail_fast=False, device=device,
        )
        _, rh_acc, rh_e = run_rflo_stream(
            subspaces=subspaces, M=M_eval, num_episodes=diag_eps, d_in=d_in,
            sleep_interval=sleep_int, use_hab_ltd=True, device=device,
        )
        _, tb_acc, tb_e = run_rflo_stream(
            subspaces=subspaces, M=M_eval, num_episodes=diag_eps, d_in=d_in,
            sleep_interval=sleep_int, one_step_tbptt=True, device=device,
        )
        print(
            f"\n  DIAGNOSTIC SUMMARY (@{diag_eps} eps) -> "
            f"Dend(No-Hab): {100*nh_acc:5.1f}% | Hab-RFLO: {100*rh_acc:5.1f}% (Dist:{rh_e[2]:4.1f}%) | "
            f"1-Step TBPTT: {100*tb_acc:5.1f}% (Dist:{tb_e[2]:4.1f}%)",
            flush=True,
        )
        return

    t_dend = time.time() - t_d0
    sat = probe["sat_stats"]
    print("-" * 124)
    print(
        f"  * FULL HIERARCHICAL DENDRITIC STREAM (Zero Resets, Unipolar SWR)    : {100 * full_acc:5.1f}% "
        f"[|cos|:{mean_abs_cos:.2f} | cosB1:{sat['cos_B1_W2T']:.2f} B2:{sat['cos_B2_W3T']:.2f} | {t_dend:.1f}s]",
        flush=True,
    )

    t0 = time.time()
    nh_model, nh_acc = run_dendritic_stream(
        subspaces=subspaces,
        M=M_eval,
        num_episodes=T_episodes,
        d_in=d_in,
        sleep_interval=sleep_int,
        mode="no_hab_ltd",
        device=device,
    )
    _, _, nh_dist = measure_subspace_energy(nh_model.W1, subspaces)
    print(
        f"  0. Control: Dendritic Stream WITHOUT Hab-LTD (Pure Apical + Hebb)   : {100 * nh_acc:5.1f}% "
        f"[Dist Energy: {nh_dist:4.1f}% | {time.time() - t0:.1f}s]",
        flush=True,
    )

    t_r0 = time.time()
    rflo_hab_model, rflo_hab_acc, rflo_hab_e = run_rflo_stream(
        subspaces=subspaces,
        M=M_eval,
        num_episodes=T_episodes,
        d_in=d_in,
        sleep_interval=sleep_int,
        use_hab_ltd=True,
        device=device,
    )
    print(
        f"  1. Fair Gated RFLO + Identical Hill Hab-LTD (Continuous)            : {100 * rflo_hab_acc:5.1f}% "
        f"[Dist Energy: {rflo_hab_e[2]:4.1f}% | {time.time() - t_r0:.1f}s]",
        flush=True,
    )

    t0 = time.time()
    _, rflo_std_acc, rflo_std_e = run_rflo_stream(
        subspaces=subspaces,
        M=M_eval,
        num_episodes=T_episodes,
        d_in=d_in,
        sleep_interval=sleep_int,
        use_hab_ltd=False,
        device=device,
    )
    print(
        f"  2. Standard Gated RFLO / e-prop (Continuous Stream, No Hab-LTD)     : {100 * rflo_std_acc:5.1f}% "
        f"[Dist Energy: {rflo_std_e[2]:4.1f}% | {time.time() - t0:.1f}s]",
        flush=True,
    )

    t0 = time.time()
    _, tbptt_acc, tbptt_e = run_rflo_stream(
        subspaces=subspaces,
        M=M_eval,
        num_episodes=T_episodes,
        d_in=d_in,
        sleep_interval=sleep_int,
        one_step_tbptt=True,
        device=device,
    )
    print(
        f"  3. Online 1-Step Truncated BPTT (Exact W^T, O(1) Temporal Unroll)   : {100 * tbptt_acc:5.1f}% "
        f"[Dist Energy: {tbptt_e[2]:4.1f}% | {time.time() - t0:.1f}s]",
        flush=True,
    )

    ablation_specs = [
        ("no_trunk", "4. Ablation: Without Oblique Ca2+ Coincidence Trunks (Basal Only)  "),
        ("no_latch", "5. Ablation: Without Dendritic Plateau Write-Protection            "),
        ("no_sst", "6. Ablation: Without Martinotti SST Tonic Apical Cancellation      "),
        ("no_sleep", "7. Ablation: Without Strictly Unipolar Sleep Covariance Alignment  "),
        ("erased_hab", "8. Ablation: Latch-Erased Distractor Habituation Trace             "),
        ("naive_oja", "9. Classical Unsupervised Oja PCA (Captured by 4.5x Distractors)   "),
    ]
    for mode_key, label in ablation_specs:
        t0 = time.time()
        abl_model, abl_acc = run_dendritic_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            mode=mode_key,
            device=device,
        )
        _, _, abl_dist = measure_subspace_energy(abl_model.W1, subspaces)
        print(
            f"  {label}: {100 * abl_acc:5.1f}% [Dist Energy: {abl_dist:4.1f}% | {time.time() - t0:.1f}s]",
            flush=True,
        )

    print("\n" + "=" * 124)
    print(
        "EXPERIMENT 2: ZERO-SHOT LONG-HORIZON O(1) MEMORY SCALING "
        "(No Retraining - The BPTT / Transformer Bottleneck)"
    )
    print("-" * 124)
    print(
        "  Horizon | Gap Range | Avg Steps T | Dendritic Acc (O(1) Mem) | "
        "Hab-RFLO Acc | BPTT Tape Growth | Transformer Attn FLOPs"
    )
    print("-" * 124)
    horizons = [
        (" 1x (Train)", 3, 6),
        (" 3x Stretch", 10, 15),
        (" 8x Stretch", 25, 35),
        ("16x Stretch", 50, 70),
    ]
    base_T = 16.0
    for h_label, g_min, g_max in horizons:
        avg_T = 2.5 + 2.0 * (0.5 * (g_min + g_max)) + 4.5
        _, d_acc = run_dendritic_stream(
            subspaces=subspaces,
            model=dend_model,
            num_episodes=120,
            d_in=d_in,
            min_gap=g_min,
            max_gap=g_max,
            train=False,
            device=device,
        )
        _, r_acc, _ = run_rflo_stream(
            subspaces=subspaces,
            model=rflo_hab_model,
            num_episodes=120,
            d_in=d_in,
            min_gap=g_min,
            max_gap=g_max,
            train=False,
            device=device,
        )
        bptt_mult = avg_T / base_T
        attn_mult = bptt_mult ** 2
        print(
            f"  {h_label} | {g_min:2d}..{g_max:2d}    |    ~{avg_T:5.1f}   | "
            f"         {100 * d_acc:5.1f}%          |    {100 * r_acc:5.1f}%    | "
            f"    {bptt_mult:5.1f}x O(T)    |      {attn_mult:6.1f}x O(T^2)",
            flush=True,
        )

    print("\n" + "=" * 124)
    print(
        "EXPERIMENT 3: ADVERSARIAL MID-LIFETIME SUBSPACE SWAP "
        "(Old Distractors -> New Cues | Old Cues -> 4.5x Distractors | Zero Reset)"
    )
    print("-" * 124)
    swapped_subspaces = make_adversarial_swapped_subspaces(subspaces, device=device)
    _, swap_acc, _, _, _, _ = run_dendritic_stream(
        subspaces=swapped_subspaces,
        model=dend_model,
        num_episodes=900,
        d_in=d_in,
        sleep_interval=sleep_int,
        train=True,
        verbose_progress=True,
        return_diagnostics=True,
        log_interval=150,
        fail_fast=False,
        device=device,
    )
    p_c_s, p_e_s, p_d_s = measure_subspace_energy(dend_model.W1, swapped_subspaces)
    print("-" * 124)
    print(
        f"  * POST-SWAP ONLINE RECOVERY (Ep 900, Zero Reset): {100 * swap_acc:5.1f}% | "
        f"New Task Energy: {p_c_s + p_e_s:4.1f}% | New Distractor (Old Task) Suppressed to: {p_d_s:4.1f}%"
    )

    print("\n" + "=" * 124)
    print("EXP 1 TELEMETRY: UNIPOLAR ALIGNMENT, CLAMP SATURATION & CONTINUOUS STREAM TRACE")
    print("-" * 124)
    print(
        f"  Unipolar SWR Alignment -> cos(B1_fb, W2^T): {sat['cos_B1_W2T']:.3f} | "
        f"cos(B2_fb, W3^T): {sat['cos_B2_W3T']:.3f}"
    )
    print(
        f"  Clamp-Boundary Check   -> |W1|==3.5: {sat['W1_max_clamp_%']:.2f}% | "
        f"theta_v==0.35: {sat['theta_floor_%']:.2f}% | L_lat==2.5: {sat['L_lat_ceil_%']:.2f}%"
    )
    print("-" * 124)
    print(
        f"  SINGLE-EPISODE CONTINUOUS TRACE (Animal 0, Pyr 0, Ep {T_episodes}) | "
        f"Cues={probe['cues']} at t={probe['cue_times']} | t_dec={probe['t_dec']} | Target={probe['target']}"
    )
    print(
        "  t  | Sensory Event   | ReLU(W1.x) [b0..b7]                              | "
        "Unipolar Plateau m1 >= 0 [b0..b7]"
    )
    print("-" * 124)
    for t_i in range(len(probe["g1"])):
        if t_i == probe["cue_times"][0]:
            ev = f"CTX      ({probe['cues'][0]:+.0f})"
        elif t_i == probe["cue_times"][1]:
            ev = f"EVID_A   ({probe['cues'][1]:+.0f})"
        elif t_i == probe["cue_times"][2]:
            ev = f"EVID_B   ({probe['cues'][2]:+.0f})"
        elif t_i in probe["dist_times"]:
            ev = "4.5x DISTRACT!"
        elif t_i > probe["t_dec"]:
            ev = "ITI (sAHP rst)"
        else:
            ev = "background    "
        u_s = ", ".join(f"{v:4.2f}" for v in probe["u_pos"][t_i])
        m_s = ", ".join(f"{v:4.2f}" for v in probe["m1"][t_i])
        print(f" {t_i:2d}  | {ev:14s} | [{u_s}] | [{m_s}]")

    print(
        f"\nCompleted full zero-reset continuous-stream benchmark suite in "
        f"{time.time() - t_start:.1f}s on {device.upper()}."
    )


if __name__ == "__main__":
    main()
