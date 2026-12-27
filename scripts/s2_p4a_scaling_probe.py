import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology

torch.set_num_threads(8)


def t_crit_95(n):
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262, 20: 2.093}.get(n, 1.96)


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mu = sum(s) / max(1, n)
    var = sum((x - mu) ** 2 for x in s) / max(1, n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    se = sd / math.sqrt(max(1, n))
    tc = t_crit_95(n)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "n": n, "mean": round(mu, 2), "std": round(sd, 2),
        "t_ci95": [round(mu - tc * se, 2), round(mu + tc * se, 2)],
        "median": round(med, 2), "per_seed": [round(x, 2) for x in vals],
    }


def make_multirule_128d_bank(n_rules=8, d_in=128, device="cpu", seed=5001):
    """
    Capacity-demanding Task 2: 8 simultaneous completely orthogonal 16D rule subspaces
    packed into d_in=128 (each rule uses 4D U_ctx, 4D U_eva, 4D U_evb, 4D U_dist -> 8x16=128).
    One random rule is drawn per episode with its own XOR/XNOR polarity.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(d_in, d_in, generator=gen).to(device))
    ds = torch.diagonal(R).sign()
    ds[ds == 0.0] = 1.0
    Q = Q * ds.unsqueeze(0)

    rules = []
    for r in range(n_rules):
        off = r * 16
        U_ctx = Q[:, off + 0 : off + 4]
        U_eva = Q[:, off + 4 : off + 8]
        U_evb = Q[:, off + 8 : off + 12]
        U_dist = Q[:, off + 12 : off + 16]
        v_ctx = U_ctx @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
        v_eva = U_eva @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
        v_evb = U_evb @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
        V_dist_bank = U_dist * 2.0
        rules.append({
            "U_ctx": U_ctx, "U_eva": U_eva, "U_evb": U_evb, "U_dist": U_dist,
            "v_ctx": v_ctx, "v_eva": v_eva, "v_evb": v_evb, "V_dist_bank": V_dist_bank,
            "invert": bool(r % 2 == 1),
        })
    return rules


def generate_multirule_128d_episode(M, rules, d_in=128, min_gap=3, max_gap=6, distractor_amp=2.65, device="cpu"):
    r_idx = int(torch.randint(0, len(rules), (1,)).item())
    rule = rules[r_idx]
    seq, target, t_dec, reset_sched, cue_times, dist_times, cues = generate_streaming_episode(
        M, rule, d_in=d_in, min_gap=min_gap, max_gap=max_gap, distractor_amp=distractor_amp, device=device
    )
    if rule["invert"]:
        target = 1 - target
    return seq, target, t_dec


class ScalableDendriticCircuit:
    """
    Width-scalable v2.1 circuit (with exact fan-in muP readout/feedback scaling and provisional L_lat cut)
    for testing 1-bit scalar reward vs richer local target error at ~18K, ~100K, and ~1M active forward params.
    """

    def __init__(
        self,
        M=4,
        d_in=48,
        d_pyr=16,
        units_per_col=20,
        B=8,
        n_graded=2,
        w2_density=0.50,
        feedback_signal="1bit_rl",  # "1bit_rl" or "local_vector_err" (branch fallback if 1-bit fails)
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.units_per_col = units_per_col
        self.B = B
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.w2_density = w2_density
        self.feedback_signal = feedback_signal
        self.device = device

        self.C_trunk = build_oblique_trunk_morphology(B=B, device=device)
        self.K = self.C_trunk.shape[0]
        self.n_tree_feats = B + self.K
        self.col_feat_dim = 2 * self.n_tree_feats
        self.d2 = d_pyr * units_per_col
        self.d3 = 2
        self.d_sst = 16

        # Exact fan-in muP width invariance relative to canonical d2=320, u=20
        self.w3_lr = 0.022 * (320.0 / float(self.d2))
        self.b1_width_scale = math.sqrt(20.0 / float(units_per_col))

        self.cable_offset = torch.linspace(0.18, -0.18, B, device=device).view(1, 1, B)
        W1 = torch.randn(M, d_pyr, B, d_in, device=device)
        self.W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)

        self.W2_mask = (torch.rand(M, d_pyr, units_per_col, self.col_feat_dim, device=device) < w2_density).float()
        self.B1_mask = self.W2_mask.transpose(-1, -2)
        self.B1_active_count = self.B1_mask.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1.0)

        fan_in = w2_density * self.col_feat_dim
        self.W2 = (torch.randn(M, d_pyr, units_per_col, self.col_feat_dim, device=device) * (2.20 / math.sqrt(fan_in))) * self.W2_mask
        self.b2 = torch.linspace(-1.40, -0.30, units_per_col, device=device).repeat(d_pyr).unsqueeze(0).expand(M, -1).clone()
        self.b2_init = self.b2.clone()
        self.e2_ema = torch.sigmoid(2.2 * self.b2).clone()

        self.W3 = torch.randn(M, self.d3, self.d2, device=device) * (0.25 / math.sqrt(self.d2))
        self.b3 = torch.zeros(M, self.d3, device=device)

        self.B1_fb = (torch.randn(M, d_pyr, self.col_feat_dim, units_per_col, device=device) * (self.b1_width_scale / math.sqrt(self.d2))) * self.B1_mask
        self.B2_fb = torch.randn(M, self.d2, self.d3, device=device) * (0.45 / math.sqrt(self.d3))

        self.M2_sst = torch.randn(M, self.d_sst, self.d3, device=device) * (1.2 / math.sqrt(self.d3))
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1).clone()
        self.Q2 = torch.zeros(M, self.d2, self.d_sst, device=device)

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
        self.E_W2 = torch.zeros_like(self.W2)
        self.E_b2 = torch.zeros_like(self.b2)
        self.E_W3 = torch.zeros_like(self.W3)
        self.E_b3 = torch.zeros_like(self.b3)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.last_probs = torch.full((M, self.d3), 0.5, device=device)
        self.ep_count = 0

        self.run_unipolar_sleep(n_ripples=12, burst_len=128)

    def count_active_forward_params(self):
        w1 = self.d_pyr * self.B * self.d_in
        w2 = int(self.W2_mask[0].sum().item())
        b2 = self.d2
        w3 = self.d3 * self.d2
        b3 = self.d3
        th = self.d_pyr
        return w1 + w2 + b2 + w3 + b3 + th

    def run_unipolar_sleep(self, n_ripples=4, burst_len=128):
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_b2_rms = 0.45 / math.sqrt(self.d3)
        target_b1_rms = (2.20 / math.sqrt(self.w2_density * self.col_feat_dim)) * self.b1_width_scale
        sleep_lr = 0.35

        for _ in range(n_ripples):
            n2_s = F.relu(torch.randn(self.d2, R, device=self.device) + 0.25)
            n2_ac = n2_s - n2_s.mean(dim=-1, keepdim=True)
            o3 = torch.matmul(self.W3, n2_s)
            o3_ac = o3 - o3.mean(dim=-1, keepdim=True)
            cov_b2 = torch.matmul(n2_ac.unsqueeze(0), o3_ac.transpose(-1, -2)) * inv_r
            cov_b2_rms = cov_b2.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B2_fb = torch.clamp((1.0 - sleep_lr) * self.B2_fb + sleep_lr * (cov_b2 * (target_b2_rms / cov_b2_rms)), -3.0, 3.0)

            r_col = F.relu(torch.randn(self.d_pyr, self.col_feat_dim, R, device=self.device) + 0.25)
            r_ac = r_col - r_col.mean(dim=-1, keepdim=True)
            o2 = torch.matmul(self.W2, r_col.unsqueeze(0))
            o2_ac = o2 - o2.mean(dim=-1, keepdim=True)
            cov_b1 = (torch.matmul(r_ac.unsqueeze(0), o2_ac.transpose(-1, -2)) * inv_r) * self.B1_mask
            cov_b1_rms = (cov_b1.pow(2).sum(dim=(-3, -2, -1), keepdim=True) / self.B1_active_count).sqrt() + 1e-6
            self.B1_fb = torch.clamp(((1.0 - sleep_lr) * self.B1_fb + sleep_lr * (cov_b1 * (target_b1_rms / cov_b1_rms))) * self.B1_mask, -3.0, 3.0) * self.B1_mask

        for _ in range(n_ripples * 3):
            spont_logits = torch.randn(self.M, self.d3, device=self.device) * 1.1 + self.b3
            e3_s = 1.2 + torch.tanh(1.5 * spont_logits)
            rs2_s = torch.sigmoid(torch.bmm(self.M2_sst, e3_s.unsqueeze(-1)).squeeze(-1) + self.b_sst)
            va2_s = torch.bmm(self.B2_fb, e3_s.unsqueeze(-1)).squeeze(-1) - torch.bmm(self.Q2, rs2_s.unsqueeze(-1)).squeeze(-1)
            rs2_norm = rs2_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
            dQ2_s = torch.bmm(va2_s.unsqueeze(-1), rs2_s.unsqueeze(1)) / rs2_norm - 0.002 * self.Q2
            self.Q2 = torch.clamp(self.Q2 + 0.40 * dQ2_s, -6.0, 6.0)

    def run_episode(self, seq, target, t_dec, train=True, sleep_interval=20, return_dw_stats=False):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        B_bin = self.n_bin
        T = len(seq)

        correct = None
        dw_stats = None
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

            u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
            v_depol = F.relu(u_branch)
            branch_drive = torch.tanh(0.85 * v_depol)
            branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

            branch_occ = self.m1
            self.a_wta = (1.0 - 0.80 * r_eff) * self.a_wta

            v_bin = v_depol[:, :, :B_bin]
            occ_bin = branch_occ[:, :, :B_bin]
            a_bin = self.a_wta[:, :, :B_bin]
            volt_exceed = F.relu(v_bin - self.theta_v)
            surprise_open = torch.sigmoid(-4.0 + 15.0 * volt_exceed - 8.0 * occ_bin)
            avail_score = -4.5 * occ_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * self.theta_v)) + self.cable_offset[:, :, :B_bin] - 0.75
            drive = torch.sigmoid(3.5 * avail_score)
            for _ in range(7):
                gaba_others = a_bin.sum(dim=-1, keepdim=True) - a_bin
                net_gain = F.relu(1.0 + 1.25 * a_bin - 1.85 * gaba_others)
                a_bin = a_bin + 0.30 * (torch.clamp(drive * net_gain, 0.0, 1.0) - a_bin)
            self.a_wta[:, :, :B_bin] = a_bin
            g1_bin = a_eff * (surprise_open * a_bin)

            m_bin = (1.0 - g1_bin) * (eff_leak * self.m1[:, :, :B_bin]) + g1_bin * branch_drive[:, :, :B_bin]
            v_gr = v_depol[:, :, B_bin:]
            gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(eff_leak * self.m1[:, :, B_bin:] + a_eff * (0.22 * gr_drive), 0.0, 1.8)
            self.m1 = torch.cat([m_bin, m_gr], dim=-1)

            if train:
                latched_bin = (g1_bin > 0.30).float()
                self.latch_ca = self.ca_decay * self.latch_ca + a_eff * latched_bin.sum(dim=-1, keepdim=True)
                self.theta_v = torch.clamp(self.theta_v + 0.00025 * a_eff * (self.latch_ca - self.target_latch_ca), 0.35, 2.40)

            if train or is_dec:
                m_clean = torch.tanh(2.5 * self.m1)
                z_trunk = torch.matmul(m_clean, self.C_trunk.T) - 1.35
                h_trunk = torch.sigmoid(4.5 * z_trunk)
                slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
                soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
                col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

                vb2 = torch.matmul(self.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, self.d2) + self.b2
                sig2 = torch.sigmoid(2.2 * vb2)
                if train:
                    a_ema = 0.015 * a_eff.squeeze(-1)
                    self.e2_ema = (1.0 - a_ema) * self.e2_ema + a_ema * sig2
                sfa2_col = (sig2 - self.e2_ema).view(M, d_pyr, self.units_per_col)
                e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, self.d2)
                slope2 = 2.2 * sig2 * (1.0 - sig2)

                logits_raw = torch.bmm(self.W3, e2.unsqueeze(-1)).squeeze(-1) + self.b3
                logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
                probs = F.softmax(logits, dim=-1)

            if is_dec:
                self.last_act = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
                self.last_probs = probs
                correct = (self.last_act == target).float()

            if train:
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
                volley_excess = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
                v2 = volley_excess.pow(2)
                hill_gain = v2 / (v2 + 0.10)
                hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
                self.E_hab_W1 = (0.992 * (1.0 - 0.85 * r4)) * self.E_hab_W1 + hab_tag

                hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
                w_hebb = torch.cat([g1_bin_exp, 0.22 * gr_active], dim=2) * a4
                self.E_hebb_W1 = ret_p * self.E_hebb_W1 + w_hebb * hebb_tag

                e3_rate = 1.2 + torch.tanh(1.5 * logits)
                rs2 = torch.sigmoid(torch.bmm(self.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst)
                sst_inh = torch.bmm(self.Q2, rs2.unsqueeze(-1)).squeeze(-1)

                e_dec4 = 0.06 * (1.0 - 0.85 * r4)
                e_dec2 = 0.06 * (1.0 - 0.85 * r_eff.squeeze(-1))
                if is_dec:
                    if self.feedback_signal == "local_vector_err":
                        va3 = F.one_hot(target, num_classes=self.d3).float() - probs
                    else:
                        va3 = F.one_hot(self.last_act, num_classes=self.d3).float() - probs
                    u3_td = e3_rate + 2.8 * va3
                    va2 = torch.bmm(self.B2_fb, u3_td.unsqueeze(-1)).squeeze(-1) - sst_inh
                    d_e2 = va2 * slope2
                    d_e2_col = d_e2.view(M, d_pyr, self.units_per_col)
                    va_col = torch.matmul(self.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
                    va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(va_col[:, :, self.n_tree_feats :], shifts=1, dims=1)
                    va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, self.C_trunk)

                    self.E_W1 = e_dec4 * self.E_W1 + va1_branch.unsqueeze(-1) * self.P_W1
                    self.E_W2 = e_dec4 * self.E_W2 + torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * self.W2_mask
                    self.E_b2 = e_dec2 * self.E_b2 + d_e2
                    self.E_W3 = e_dec2.unsqueeze(-1) * self.E_W3 + torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                    self.E_b3 = e_dec2 * self.E_b3 + va3

                    # Apply phasic dopamine IMMEDIATELY at decision step t_dec (matching v2.1 exactly, before ITI sAHP!)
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

                    dW1 = (
                        1.80 * (d4 * torch.clamp(self.E_W1, -1.4, 1.4))
                        + 0.045 * (d4 * torch.clamp(self.E_hebb_W1, -1.2, 1.2))
                        - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(self.E_hab_W1, -1.5, 1.5))
                    )
                    dW2 = 0.28 * (d4 * torch.clamp(self.E_W2, -1.0, 1.0)) * self.W2_mask

                    if return_dw_stats:
                        dw_stats = (dW1[0].detach().clone(), dW2[0].detach().clone())

                    self.W1 = self.W1 + dW1
                    w_norms = self.W1.norm(dim=-1, keepdim=True) + 1e-6
                    self.W1 = torch.clamp(self.W1 * (0.92 + 0.08 * (2.0 / w_norms)), -3.5, 3.5)
                    self.W2 = torch.clamp(0.9995 * self.W2 + dW2, -4.5, 4.5) * self.W2_mask
                    self.b2 = torch.clamp(self.b2_init + 0.999 * (self.b2 - self.b2_init) + 0.08 * (d2 * torch.clamp(self.E_b2, -1.0, 1.0)), -2.8, 2.8)
                    self.W3 = torch.clamp(0.9985 * self.W3 + self.w3_lr * (d3 * torch.clamp(self.E_W3, -1.0, 1.0)), -5.0, 5.0)
                    self.b3 = torch.clamp(0.997 * self.b3 + 0.008 * (d2 * torch.clamp(self.E_b3, -1.0, 1.0)), -2.0, 2.0)

                    self.E_W1 *= 0.06; self.E_hebb_W1 *= 0.06; self.E_hab_W1 *= 0.06
                    self.E_W2 *= 0.06; self.E_b2 *= 0.06; self.E_W3 *= 0.06; self.E_b3 *= 0.06
                    self.ep_count += 1
                    if self.ep_count % sleep_interval == 0:
                        self.run_unipolar_sleep(n_ripples=4, burst_len=128)
                else:
                    va2_t = torch.bmm(self.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                    rs2_n = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ2 = torch.bmm(va2_t.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_n - 0.002 * self.Q2
                    self.Q2 = torch.clamp(self.Q2 + (0.35 * a_eff) * dQ2, -6.0, 6.0)
                    self.E_W1 = e_dec4 * self.E_W1
                    self.E_W2 = e_dec4 * self.E_W2
                    self.E_b2 = e_dec2 * self.E_b2
                    self.E_W3 = e_dec2.unsqueeze(-1) * self.E_W3
                    self.E_b3 = e_dec2 * self.E_b3

            if is_dec:
                self.c_sahp.fill_(1.0)

        return correct.mean().item(), dw_stats


def eval_task1(model, subs, M, n_eval=25, min_gap=3, max_gap=6):
    ev = []
    for _ in range(n_eval):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, d_in=48, min_gap=min_gap, max_gap=max_gap, distractor_amp=2.65)
        acc, _ = model.run_episode(seq, target, t_dec, train=False)
        ev.append(acc)
    return 100.0 * sum(ev) / len(ev)


def eval_task2(model, rules, M, n_eval=40):
    ev = []
    for _ in range(n_eval):
        seq, target, t_dec = generate_multirule_128d_episode(M, rules, d_in=128, distractor_amp=2.65)
        acc, _ = model.run_episode(seq, target, t_dec, train=False)
        ev.append(acc)
    return 100.0 * sum(ev) / len(ev)


def compute_update_snr(dw_list):
    """Computes mean(|E[dW]|) / mean(Std[dW]) across sampled episodes (signal-to-noise ratio of synaptic updates)."""
    if len(dw_list) < 4:
        return 0.0, 0.0
    st = torch.stack(dw_list, dim=0)
    mu = st.mean(dim=0)
    sd = st.std(dim=0)
    active = sd > 1e-7
    if active.sum().item() == 0:
        return 0.0, 0.0
    snr = (mu[active].abs() / sd[active]).mean().item()
    var_mean = sd[active].pow(2).mean().item()
    return round(snr, 5), round(var_mean, 7)


def run_probe_for_signal(feedback_signal, seeds, proto):
    scales = proto["p4a_preregistered_probe"]["scales_active_forward_params"]
    res = {"feedback_signal": feedback_signal, "task1_48d_standard": {}, "task2_128d_capacity8x": {}}

    print(f"\n{'='*116}\nSTAGE 2 P4a SCALING PROBE | SIGNAL: {feedback_signal} | TUNING SEEDS {seeds}\n{'='*116}", flush=True)

    # TASK 1: Standard 48D 3-Event XOR (4.5x) - Sample Efficiency & Update SNR
    for sc in scales:
        label = sc["label"]
        d_pyr, u = sc["d_in_48"]["d_pyr"], sc["d_in_48"]["u"]
        M = 4 if label != "S3_1M" else 2
        t0 = time.time()
        ep80s, a1s, a16s, snr1s, snr2s, curves = [], [], [], [], [], []
        n_params = 0
        for s in seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = ScalableDendriticCircuit(M=M, d_in=48, d_pyr=d_pyr, units_per_col=u, feedback_signal=feedback_signal)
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
            ep80s.append(ep_to_80); a1s.append(a1); a16s.append(a16); snr1s.append(s1); snr2s.append(s2); curves.append(cv)

        res["task1_48d_standard"][label] = {
            "active_forward_params": n_params,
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
            f"  [Task1 48D | {label:7s} ({n_params:9,d} params)] ep80={r['ep_to_80']['mean']:6.1f} | "
            f"1x={r['1x']['mean']:5.1f}% | 16x={r['16x']['mean']:5.1f}% | "
            f"SNR(W1={r['w1_update_snr']['mean']:.4f}, W2={r['w2_update_snr']['mean']:.4f}) ({r['elapsed_s']:.0f}s)",
            flush=True,
        )

    # TASK 2: Capacity-Demanding 128D 8-Rule Simultaneous Delayed Binding
    for sc in scales:
        label = sc["label"]
        d_pyr, u = sc["d_in_128"]["d_pyr"], sc["d_in_128"]["u"]
        M = 4 if label != "S3_1M" else 2
        t0 = time.time()
        accs, curves = [], []
        n_params = 0
        for s in seeds:
            torch.manual_seed(s)
            rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
            m = ScalableDendriticCircuit(M=M, d_in=128, d_pyr=d_pyr, units_per_col=u, feedback_signal=feedback_signal)
            n_params = m.count_active_forward_params()
            cv = []
            for ep in range(1, 3001):
                seq, target, t_dec = generate_multirule_128d_episode(M, rules, d_in=128, distractor_amp=2.65)
                m.run_episode(seq, target, t_dec, train=True)
                if ep in (500, 1000, 2000, 3000):
                    cv.append([ep, round(eval_task2(m, rules, M, n_eval=40), 1)])
            accs.append(eval_task2(m, rules, M, n_eval=80))
            curves.append(cv)
        res["task2_128d_capacity8x"][label] = {
            "active_forward_params": n_params,
            "final_acc": summarize(accs),
            "curves": curves,
            "elapsed_s": round(time.time() - t0, 1),
        }
        r = res["task2_128d_capacity8x"][label]
        print(
            f"  [Task2 128D 8-Rule | {label:7s} ({n_params:9,d} params)] final_acc={r['final_acc']['mean']:5.1f}% +/- {r['final_acc']['std']:4.1f}% "
            f"(med {r['final_acc']['median']:5.1f}%) | seeds={r['final_acc']['per_seed']} ({r['elapsed_s']:.0f}s)",
            flush=True,
        )

    # Evaluate Pre-Registered Gate 2 Criteria
    t1_18 = res["task1_48d_standard"]["S1_18K"]
    t1_1m = res["task1_48d_standard"]["S3_1M"]
    param_decades = math.log10(t1_1m["active_forward_params"] / max(1.0, t1_18["active_forward_params"]))
    ep_ratio_total = t1_1m["ep_to_80"]["mean"] / max(1.0, t1_18["ep_to_80"]["mean"])
    ep_ratio_per_decade = ep_ratio_total ** (1.0 / max(0.1, param_decades))
    crit_a = (ep_ratio_per_decade < 3.0) and (t1_1m["1x"]["mean"] >= 85.0)

    t2_18 = res["task2_128d_capacity8x"]["S1_18K"]["final_acc"]["mean"]
    t2_100 = res["task2_128d_capacity8x"]["S2_100K"]["final_acc"]["mean"]
    t2_1m = res["task2_128d_capacity8x"]["S3_1M"]["final_acc"]["mean"]
    best_large_gain = max(t2_100, t2_1m) - t2_18
    crit_b = best_large_gain >= 3.0

    snr_18 = max(1e-6, t1_18["w1_update_snr"]["mean"])
    snr_1m = max(1e-6, t1_1m["w1_update_snr"]["mean"])
    snr_drop_per_decade = (snr_18 / snr_1m) ** (1.0 / max(0.1, param_decades))
    crit_c = snr_drop_per_decade <= 10.0

    res["gate2_evaluation"] = {
        "param_decades": round(param_decades, 3),
        "ep80_ratio_per_decade": round(ep_ratio_per_decade, 3),
        "crit_a_sample_efficiency_pass": crit_a,
        "task2_gain_over_18k": round(best_large_gain, 2),
        "crit_b_capacity_gain_pass": crit_b,
        "w1_snr_drop_per_decade": round(snr_drop_per_decade, 3),
        "crit_c_snr_pass": crit_c,
        "OVERALL_GATE2_PASS": bool(crit_a and crit_b and crit_c),
    }
    print(f"  ==> GATE 2 VERDICT ({feedback_signal}): {res['gate2_evaluation']}", flush=True)
    return res


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v3_p4a.json").read_text(encoding="utf-8"))
    seeds = proto["seed_partition"]["stage2_tuning_seeds"]  # 5001..5005
    out_path = ROOT / "results" / "s2_p4a_scaling_probe_tune5001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {"protocol": proto["protocol_version"], "seeds": seeds, "runs": {}}
    r_1bit = run_probe_for_signal("1bit_rl", seeds, proto)
    report["runs"]["1bit_rl"] = r_1bit
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not r_1bit["gate2_evaluation"]["OVERALL_GATE2_PASS"]:
        print("\n[GATE 2 BRANCH] 1-bit scalar reward did not pass all pre-registered criteria; testing richer local vector error...", flush=True)
        r_vec = run_probe_for_signal("local_vector_err", seeds, proto)
        report["runs"]["local_vector_err"] = r_vec
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved P4a scaling probe results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
