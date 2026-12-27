import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology


def _st_clamp(x, lo=0.0, hi=1.0):
    """Straight-through clamp: exact [lo, hi] forward, identity gradient inside, leaky 0.1 outside."""
    clamped = torch.clamp(x, lo, hi)
    surrogate = torch.where((x >= lo) & (x <= hi), x, 0.1 * x)
    return clamped + (surrogate - surrogate.detach())


class SurrogateDendriticNet(nn.Module):
    """
    Differentiable Surrogate-Gradient BPTT twin of HierarchicalDendriticCircuit (v2).
    Preserves the exact forward biophysics (unipolar ReLU branches, dual self-shunt + L4 PV
    normalization, NMDA plateau latch + Grossberg shunting WTA ODE, oblique Ca2+ trunks,
    50%-sparse local 2-tree microcolumn L2/3 coincidence readout with SFA & local PV shunting,
    and endogenous calmodulin-SK n=4 Hill sAHP reset) while enabling full BPTT / surrogate
    gradient training for Cell (1,2) of the 2x2 Architecture-vs-Learning-Rule Attribution Matrix.
    """

    def __init__(self, d_in=48, d_pyr=16, B=8, w2_density=0.50, device="cpu"):
        super().__init__()
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.w2_density = w2_density

        C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.K = C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats
        self.units_per_col = 20
        self.d2 = d_pyr * self.units_per_col
        self.d3 = 2

        self.register_buffer("C_trunk_T", C_trunk.T.contiguous())
        self.register_buffer("cable_offset", torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B))

        w1_init = torch.randn(d_pyr, B, d_in, device=device)
        w1_init = 2.0 * w1_init / (w1_init.norm(dim=-1, keepdim=True) + 1e-6)
        self.W1 = nn.Parameter(w1_init)

        w2_mask = (torch.rand(d_pyr, self.units_per_col, self.col_feat_dim, device=device) < w2_density).float()
        self.register_buffer("W2_mask", w2_mask)
        fan_in = w2_density * self.col_feat_dim
        self.W2 = nn.Parameter(
            torch.randn(d_pyr, self.units_per_col, self.col_feat_dim, device=device)
            * (2.20 / math.sqrt(fan_in))
            * w2_mask
        )
        b2_init = torch.linspace(-1.40, -0.30, self.units_per_col, device=device).repeat(d_pyr)
        self.b2 = nn.Parameter(b2_init.clone())
        self.register_buffer("b2_init", b2_init.clone())

        self.W3 = nn.Parameter(torch.randn(self.d3, self.d2, device=device) * (0.25 / math.sqrt(self.d2)))
        self.b3 = nn.Parameter(torch.zeros(self.d3, device=device))

        # Learnable tree-level threshold (mirrors homeostatic theta_v)
        self.theta_v = nn.Parameter(torch.full((1, d_pyr, 1), 0.64, device=device))

        # Value head only used when training with PPO/A2C; excluded from forward param count when unused
        self.critic = nn.Linear(self.d2, 1)

    def count_active_forward_params(self):
        return (
            self.W1.numel()
            + int(self.W2_mask.sum().item())
            + self.b2.numel()
            + self.W3.numel()
            + self.b3.numel()
            + self.theta_v.numel()
        )

    def count_dense_forward_params(self):
        return (
            self.W1.numel()
            + self.W2.numel()
            + self.b2.numel()
            + self.W3.numel()
            + self.b3.numel()
            + self.theta_v.numel()
        )

    def init_state(self, batch_size, device):
        m1 = torch.zeros(batch_size, self.d_pyr, self.B, device=device)
        a_wta = torch.full((batch_size, self.d_pyr, self.B), 0.02, device=device)
        c_sahp = torch.zeros(batch_size, 1, 1, device=device)
        e2_ema = torch.sigmoid(2.2 * self.b2_init).unsqueeze(0).expand(batch_size, -1).clone()
        return m1, a_wta, c_sahp, e2_ema

    def step_tensor(self, x_t, state, is_decision=False):
        """One strictly causal differentiable step over batch [M, d_in]."""
        m1, a_wta, c_sahp, e2_ema = state
        M = x_t.shape[0]
        d_pyr, B = self.d_pyr, self.B

        # Smooth calmodulin-SK (n=4 Hill) sAHP reset conductance
        c4 = c_sahp.pow(4)
        r_reset = c4 / (c4 + 0.025)
        c_sahp_next = 0.62 * c_sahp
        eff_leak = 0.9985 * (1.0 - 0.85 * r_reset)

        # Dual dendritic self-shunt + L4 PV divisive normalization (fast matmul, 3x faster than einsum on CPU)
        u_branch = F.linear(x_t, self.W1.reshape(d_pyr * B, self.d_in)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)
        x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1) + 1.0
        pv_div = 0.75 + x_energy / 24.0
        v_eff = v_depol / ((1.0 + 0.35 * v_depol * v_depol) * pv_div)
        branch_drive = torch.tanh(0.85 * v_eff)

        # Unipolar NMDA gate + smooth Grossberg WTA ODE (surrogate straight-through clamp)
        branch_occ = m1
        theta = torch.clamp(self.theta_v, 0.35, 2.40)
        volt_exceed = F.relu(v_depol - theta)
        surprise_open = torch.sigmoid(-4.0 + 15.0 * volt_exceed - 8.0 * branch_occ)

        avail_score = (
            -4.5 * branch_occ
            + 2.60 * torch.tanh(1.10 * F.relu(v_depol - 0.65 * theta))
            + self.cable_offset
            - 0.75
        )
        drive = torch.sigmoid(3.5 * avail_score)
        # 1-step implicit differentiation: settle 6 WTA fixed-point steps no-grad, differentiate final step
        with torch.no_grad():
            a_cur = a_wta
            for _ in range(6):
                gaba_others = a_cur.sum(dim=-1, keepdim=True) - a_cur
                net_gain = F.relu(1.0 + 1.25 * a_cur - 1.85 * gaba_others)
                a_target = torch.clamp(drive.detach() * net_gain, 0.0, 1.0)
                a_cur = a_cur + 0.30 * (a_target - a_cur)
        gaba_others = a_cur.sum(dim=-1, keepdim=True) - a_cur
        net_gain = F.relu(1.0 + 1.25 * a_cur - 1.85 * gaba_others)
        a_target = _st_clamp(drive * net_gain, 0.0, 1.0)
        a_cur = a_cur + 0.30 * (a_target - a_cur)

        active_gate = 1.0 - r_reset
        a_wta_next = active_gate * a_cur + (1.0 - active_gate) * (0.20 * a_wta)
        g1 = active_gate * (surprise_open * a_cur)
        m1_next = (1.0 - g1) * (eff_leak * m1) + g1 * branch_drive

        # Oblique Ca2+ coincidence trunks
        m_clean = torch.tanh(2.5 * m1_next)
        z_trunk = torch.matmul(m_clean, self.C_trunk_T) - 1.35
        h_trunk = torch.sigmoid(4.5 * z_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

        # Masked local 2-tree microcolumn L2/3 readout + SFA + local PV shunting (batched matmul)
        W2_eff = self.W2 * self.W2_mask  # [d_pyr, 20, 64]
        vb2 = torch.matmul(col_feats.unsqueeze(2), W2_eff.transpose(-1, -2)).squeeze(2).reshape(M, self.d2) + self.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        e2_ema_next = 0.985 * e2_ema + 0.015 * sig2.detach()
        sfa2 = sig2 - e2_ema_next
        sfa2_col = sfa2.view(M, d_pyr, self.units_per_col)
        e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, self.d2)

        logits = F.linear(e2, self.W3, self.b3)
        value = self.critic(e2).squeeze(-1)

        if is_decision:
            c_sahp_next = torch.ones_like(c_sahp_next)

        return logits, value, (m1_next, a_wta_next, c_sahp_next, e2_ema_next)

    def forward_episode(self, seq, t_dec, state=None, reset_episode=False):
        M = seq.shape[1]
        if state is None or reset_episode:
            state = self.init_state(M, seq.device)
        else:
            state = tuple(s.detach() for s in state)

        logits_dec = None
        value_dec = None
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            if t <= t_dec:
                logits, value, state = self.step_tensor(seq[t], state, is_decision=is_dec)
                if is_dec:
                    logits_dec = logits
                    value_dec = value
            else:
                with torch.no_grad():
                    _, _, state = self.step_tensor(seq[t], state, is_decision=False)
        return logits_dec, value_dec, tuple(s.detach() for s in state)
