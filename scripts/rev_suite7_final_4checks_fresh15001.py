"""
Pre-Registered Suite 7 (Fresh Seeds 15001..15020):
Four Controlled Mechanistic Checks (in priority order):
  Check 3: Energy-gated Routed BRC & GRU on 1x 3-cue XOR (Gate a = fair x_t*(1-hill_gain); Gate b = upper-bound x_t*is_cue),
           strictly online from LDH's router ema_bg / ema_log_ev tracker. Tuned on 9501..9506, blind n=10 on 15001..15010.
  Check 4: Missing 2x2 cell - LDH local three-factor rule with exact local 1-bit reward-likelihood error va3
           feeding W3/b3, W2/b2 via B2_fb, and W1 via B1_fb + P_W1, with 1 tuned global lr_scale (auto-extending grid).
           Evaluated PAIRED on fresh 15001..15020 (n=20) against original LDH (ldh_pg) and Hybrid BP-LDH (reward_likelihood)
           on K2_xor (300/400/1x/2x), K2_randmap (1x/4x), plus 80-rule and_flip diagnostic (15001..15010, n=10).
  Check 1: Lower learning-rate boundary check (lr in {0.0003, 0.001, 0.003}) for Hybrid BP-LDH ldh_pg 1p (n=20 on 15001..15020),
           BRC reward_likelihood 1x 1p/4p (n=10 on 15001..15010), and BRC 1p CE matched-compute 34.76 GFLOPs (n=10 on 15001..15010).
  Check 2: True intra-episode theta_v freeze check: PyTorch LDH (step-wise theta_v) vs PyTorch LDH (theta_v frozen within
           each episode, updated once at episode end), n=10 on used seeds 11001..11010.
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
from dendritic_learning.stats_utils import summarize_exact_t
from rev_suite4_fresh12001_prereg import (
    Suite4RoutedNet, make_task_bank, gen_ep_with_oracle, paired_with_tost, apply_holm
)
from rev_diag_boolean6_and_thetav import enumerate_6_balanced_classes, gen_ep_fixed_code
from s2_p4a_scaling_probe import make_multirule_128d_bank


# ======================================================================================
# CHECK 3: Strictly Online Energy-Gated Routed BRC / GRU
# ======================================================================================
class EnergyGatedRoutedNet(Suite4RoutedNet):
    """Routed BRC / GRU receiving online loudness-gated inputs from LDH's own router energy tracker."""

    def __init__(self, d_in=128, n_hyper=38, K=2, arch="brc", d_hid=48, lr=0.003,
                 signal="reward_likelihood", col_batch=4, n_passes=1, gate_mode="gate_a_suppress", seed=0):
        super().__init__(
            d_in=d_in, n_hyper=n_hyper, K=K, arch=arch, d_hid=d_hid, lr=lr,
            signal=signal, col_batch=col_batch, n_passes=n_passes, seed=seed
        )
        self.gate_mode = gate_mode

    def _detect_and_gate(self, seq_t, td, train=True):
        seq_np = seq_t.numpy()
        xs = seq_np[: td + 1]
        es = np.einsum("td,td->t", xs, xs) + 1.0
        cues = []
        hgs = np.zeros(seq_np.shape[0], dtype=np.float32)
        ghs = np.zeros(seq_np.shape[0], dtype=np.float32)
        gate_w = np.zeros(seq_np.shape[0], dtype=np.float32) if self.gate_mode == "gate_b_cue_only" else np.ones(seq_np.shape[0], dtype=np.float32)
        locked = False
        for t in range(td + 1):
            e = float(es[t])
            if train:
                if not self.bg_seeded:
                    self.ema_bg = e
                    self.bg_seeded = True
                alpha = 0.05 if e < self.ema_bg else 0.005
                self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * e
                is_ev = e > 2.2 * self.ema_bg
                if is_ev:
                    self.event_n += 1.0
                    step = max(0.01, 1.0 / self.event_n)
                    self.ema_log_ev = (1.0 - step) * self.ema_log_ev + step * math.log(e)
            else:
                is_ev = e > 2.2 * self.ema_bg
            hg = 0.0
            is_cue_t = False
            if is_ev:
                ev_ref = math.exp(self.ema_log_ev)
                vex = max(0.0, e / (ev_ref + 1e-6) - 1.40)
                hg = (vex * vex) / (vex * vex + 0.10)
                hgs[t] = hg
                if hg < 0.10 and e < 1.35 * ev_ref:
                    xn = math.sqrt(max(e - 1.0, 0.0))
                    if xn > 1e-6:
                        cues.append(xs[t] / xn)
                        locked = True
                        is_cue_t = True
            if locked:
                ghs[t] = 1.0
            if self.gate_mode == "gate_a_suppress":
                gate_w[t] = 1.0 - hg
            elif self.gate_mode == "gate_b_cue_only":
                gate_w[t] = 1.0 if is_cue_t else 0.0
            else:
                raise ValueError(self.gate_mode)
        gated_sq = seq_t * torch.from_numpy(gate_w).unsqueeze(-1)
        return gated_sq, cues, hgs, ghs

    def eval_isolated(self, rules, task_kind="K2_xor", n_eval=800, eval_seed=999000):
        corr = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(eval_seed)
            with torch.no_grad():
                for _ in range(n_eval):
                    seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=self.d_in, distractor_amp=2.65)
                    sq = seq[:, 0]
                    gated_sq, cues, _, _ = self._detect_and_gate(sq, td, train=False)
                    h_a, _ = self._route(cues, train=False)
                    if self.cols[h_a] is None:
                        corr += int(0 == int(tgt[0].item()))
                        continue
                    col = self.cols[h_a]
                    col.eval()
                    lg, _ = col.forward_at_tdec(gated_sq.unsqueeze(1), torch.tensor([td], dtype=torch.long))
                    corr += int(int(lg[0].argmax().item()) == int(tgt[0].item()))
        return 100.0 * corr / n_eval

    def train_and_eval_ck(self, rules, task_kind, mults, n_eval=800, eval_seed=999000, extra_eps=None):
        ck_eps = {4800 * m: f"{m}x" for m in sorted(mults)}
        if extra_eps:
            for ep_n, lbl in extra_eps.items():
                ck_eps[ep_n] = lbl
        max_ep = max(ck_eps.keys())
        out = {}
        for ep in range(1, max_ep + 1):
            seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            gated_sq, cues, hgs, ghs = self._detect_and_gate(sq, td, train=True)
            h_a, routed = self._route(cues, train=True)
            if routed:
                h_home = self._home_column(cues, h_a)
                if h_home == h_a:
                    self._bufs[h_a].append((gated_sq, hgs, ghs, td, int(tgt[0].item())))
                    self.ep_count[h_a] += 1
                    self._update_router(cues, h_home)
                    if len(self._bufs[h_a]) >= self.col_batch:
                        self._flush_col(h_a)
                else:
                    self._update_router(cues, h_home)
            if ep in ck_eps:
                for h_i in range(self.H):
                    if self._bufs[h_i]:
                        self._flush_col(h_i)
                out[ck_eps[ep]] = round(self.eval_isolated(rules, task_kind=task_kind, n_eval=n_eval, eval_seed=eval_seed + ep), 2)
        return out


# ======================================================================================
# CHECK 4 & CHECK 2: PyTorch LDH Subclasses (zero edits to frozen v3.3 source!)
# ======================================================================================
class LDHVariantV3(CorticalHypercolumnNetworkV3):
    """
    Exact CorticalHypercolumnNetworkV3 with two clean opt-in experimental switches:
      - reward_likelihood_mode=True (Check 4): exact local 1-bit reward-likelihood error va3
        feeding W3/b3, W2/b2 (via B2_fb), and W1 (via B1_fb + P_W1), scaled by global lr_scale.
      - freeze_theta_in_ep=True (Check 2): holds theta_v fixed within each episode and writes
        accumulated homeostatic delta once at episode end (PyTorch vs PyTorch control).
    When both are False and lr_scale=1.0, bit-for-bit identical to CorticalHypercolumnNetworkV3.
    """

    def __init__(self, *args, reward_likelihood_mode=False, lr_scale=1.0, freeze_theta_in_ep=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_likelihood_mode = bool(reward_likelihood_mode)
        self.lr_scale = float(lr_scale)
        self.freeze_theta_in_ep = bool(freeze_theta_in_ep)

    @torch.no_grad()
    def run_episode(self, seq, target, t_dec, train=True, sleep_interval=20, return_dw_stats=False):
        if not self.reward_likelihood_mode and not self.freeze_theta_in_ep:
            return super().run_episode(seq, target, t_dec, train=train, sleep_interval=sleep_interval, return_dw_stats=return_dw_stats)

        T, M, d_in = seq.shape
        H, d_pyr, B, B_bin = self.H, self.d_pyr, self.B, self.n_bin
        m_idx = torch.arange(M, device=self.device)

        self.h_locked.zero_()
        correct = torch.zeros(M, device=self.device)
        cue_vecs_ep = []
        dw_stats = None

        th_frozen = None
        d_th_accum = None

        for t in range(T):
            x_t = seq[t]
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

            if H > 1:
                x_unit = x_t / x_norm.view(M, 1)
                need_route = is_cue & (~self.h_locked)
                if need_route.any():
                    proj = torch.matmul(self.R_sub, x_unit.view(M, 1, d_in, 1)).squeeze(-1)
                    sub_energy = proj.pow(2).sum(dim=-1)
                    score = sub_energy + (self.b_route if train else 0.0)
                    winner = score.argmax(dim=-1)
                    self.active_h = torch.where(need_route, winner, self.active_h)
                    self.h_locked = self.h_locked | need_route
                if train and is_cue.any():
                    cue_vecs_ep.append((x_unit.clone(), is_cue.clone()))

            gate_h = (self.h_locked.float().view(M, 1, 1) if H > 1 else 1.0)
            a_eff_h = a_eff * gate_h
            a4_h = a_eff_h.unsqueeze(-1)

            h_a = self.active_h
            W1_a = self.W1[m_idx, h_a]
            if self.freeze_theta_in_ep and train:
                if th_frozen is None and (H == 1 or self.h_locked.any()):
                    th_frozen = self.theta_v[m_idx, h_a].clone()
                    d_th_accum = torch.zeros_like(th_frozen)
                th_a = th_frozen if th_frozen is not None else self.theta_v[m_idx, h_a]
            else:
                th_a = self.theta_v[m_idx, h_a]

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
                lca_a = (1.0 - gate_h * (1.0 - self.ca_decay)) * self.latch_ca[m_idx, h_a] + a_eff_h * latched_bin.sum(dim=-1, keepdim=True)
                self.latch_ca[m_idx, h_a] = lca_a
                if self.freeze_theta_in_ep:
                    if d_th_accum is not None:
                        d_th_accum = d_th_accum + 0.00025 * a_eff_h * (lca_a - self.target_latch_ca)
                else:
                    th_new = torch.clamp(th_a + 0.00025 * a_eff_h * (lca_a - self.target_latch_ca), 0.35, 2.40)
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
                    if is_dec:
                        self.last_act = torch.multinomial(probs, 1).squeeze(-1)
                        correct = (self.last_act == target).float()

                        routed = self.h_locked.clone() if H > 1 else torch.ones(M, dtype=torch.bool, device=self.device)
                        h_home = self._home_column(cue_vecs_ep, h_a, routed) if (H > 1 and len(cue_vecs_ep) > 0) else h_a
                        learn = routed & (h_home == h_a)
                        l1, l2, l3 = learn.view(M, 1), learn.view(M, 1, 1), learn.view(M, 1, 1, 1)
                        self.unrouted_episodes += (~routed).long()

                        reward = correct * 2.0 - 1.0
                        rb_a = self.r_bar[m_idx, h_a]
                        ds_a = self.dop_scale[m_idx, h_a]
                        dop = reward - rb_a
                        self.r_bar[m_idx, h_a] = torch.where(learn, 0.96 * rb_a + 0.04 * reward, rb_a)
                        self.dop_scale[m_idx, h_a] = torch.where(learn, 0.95 * ds_a + 0.05 * dop.abs().clamp(min=0.25), ds_a)
                        ep_h = self.h_ep_count[m_idx, h_a] + learn.long()
                        self.h_ep_count[m_idx, h_a] = ep_h
                        warmup = (ep_h.float() / 15.0).clamp(max=1.0)
                        dop_signed = warmup * torch.clamp(dop / ds_a, -1.5, 1.5)
                        dop_ltd = F.relu(-dop_signed)

                        if self.reward_likelihood_mode:
                            # Exact local 1-bit reward-likelihood logit error:
                            #   hit (r=1):  +(oh_act - probs)
                            #   miss (r=0): p_act * (p_other_norm - oh_act)  [equals oh(1-a) - probs at K=2]
                            oh_act = F.one_hot(self.last_act, num_classes=self.d3).float()
                            p_act = probs.gather(-1, self.last_act.view(-1, 1))
                            p_other = probs * (1.0 - oh_act)
                            p_other_norm = p_other / p_other.sum(dim=-1, keepdim=True).clamp(min=1e-7)
                            va3 = torch.where(correct.view(M, 1) > 0.5, oh_act - probs, p_act * (p_other_norm - oh_act))
                            # Pure zero-mean error feedback (no tonic e3_rate DC offset since d_err > 0)
                            u3_td = 2.8 * va3
                            d_err = warmup * self.lr_scale
                            d_hebb = dop_signed
                        else:
                            e3_rate = 1.2 + torch.tanh(1.5 * logits)
                            va3 = F.one_hot(self.last_act, num_classes=self.d3).float() - probs
                            u3_td = e3_rate + 2.8 * va3
                            d_err = dop_signed
                            d_hebb = dop_signed

                        va2 = torch.bmm(B2_a, u3_td.unsqueeze(-1)).squeeze(-1)
                        d_e2 = va2 * slope2
                        d_e2_col = d_e2.view(M, d_pyr, self.units_per_col)
                        va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
                        va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(va_col[:, :, self.n_tree_feats :], shifts=1, dims=1)
                        va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, self.C_trunk)

                        de4 = d_err.view(M, 1, 1, 1)
                        de3 = d_err.view(M, 1, 1)
                        de2 = d_err.view(M, 1)

                        EW1 = va1_branch.unsqueeze(-1) * self.P_W1
                        dW1 = (
                            1.80 * (de4 * torch.clamp(EW1, -1.4, 1.4))
                            + 0.045 * (d_hebb.view(M, 1, 1, 1) * torch.clamp(self.E_hebb_W1, -1.2, 1.2))
                            - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(self.E_hab_W1, -1.5, 1.5))
                        )
                        EW2 = torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * W2m_a
                        dW2 = 0.28 * (de4 * torch.clamp(EW2, -1.0, 1.0)) * W2m_a
                        EW3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))

                        W1_new = W1_a + dW1
                        w_norms = W1_new.norm(dim=-1, keepdim=True) + 1e-6
                        W1_new = torch.clamp(W1_new * (0.92 + 0.08 * (2.0 / w_norms)), -3.5, 3.5)
                        W2_new = torch.clamp(0.9995 * W2_a + dW2, -4.5, 4.5) * W2m_a
                        b2_new = torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + 0.08 * (de2 * torch.clamp(d_e2, -1.0, 1.0)), -2.8, 2.8)
                        W3_new = torch.clamp(0.9985 * W3_a + self.w3_lr * (de3 * torch.clamp(EW3, -1.0, 1.0)), -5.0, 5.0)
                        b3_new = torch.clamp(0.997 * b3_a + 0.008 * (de2 * torch.clamp(va3, -1.0, 1.0)), -2.0, 2.0)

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
                        due = learn & (ep_h > 0) & ((ep_h % sleep_interval) == 0)
                        if due.any():
                            self.run_unipolar_sleep_selected(
                                h_a, n_ripples=4, burst_len=128, m_idx=due.nonzero(as_tuple=False).squeeze(-1)
                            )
                else:
                    if is_dec:
                        self.last_act = logits_raw.argmax(dim=-1)
                        correct = (self.last_act == target).float()

            if is_dec:
                self.c_sahp.fill_(1.0)

        if self.freeze_theta_in_ep and train and th_frozen is not None:
            self.theta_v[m_idx, self.active_h] = torch.clamp(th_frozen + d_th_accum, 0.35, 2.40)

        return correct.mean().item(), dw_stats


# ======================================================================================
# WORKERS
# ======================================================================================
def worker_check3(args):
    tag, arch, gate_mode, sig, h, lr, B, npa, mults, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank("K2_xor", seed=seed)
    m = EnergyGatedRoutedNet(128, 38, K=2, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, gate_mode=gate_mode, seed=seed)
    curve = m.train_and_eval_ck(rules, "K2_xor", mults, n_eval=n_eval, eval_seed=777000 + seed * 100)
    return {"tag": tag, "seed": seed, "curve": curve}


def worker_ldh_orig_cpp(args):
    task_kind, mults, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    ck_eps = {4800 * k: f"{k}x" for k in sorted(mults)}
    if task_kind == "K2_xor":
        ck_eps[2400] = "300_epr"
        ck_eps[3200] = "400_epr"
    max_ep = max(ck_eps.keys())
    curve = {}
    for ep in range(1, max_ep + 1):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in ck_eps:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(888000 + seed * 100 + ep)
                corr = 0.0
                for _ in range(n_eval):
                    es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind)
                    corr += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                curve[ck_eps[ep]] = round(100.0 * corr / n_eval, 2)
    return {"task_kind": task_kind, "seed": seed, "curve": curve}


def worker_ldh_rl(args):
    tag, task_kind, lr_scale, mults, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = LDHVariantV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
                     reward_likelihood_mode=True, lr_scale=lr_scale)
    ck_eps = {4800 * k: f"{k}x" for k in sorted(mults)}
    if task_kind == "K2_xor":
        ck_eps[2400] = "300_epr"
        ck_eps[3200] = "400_epr"
    max_ep = max(ck_eps.keys())
    curve = {}
    for ep in range(1, max_ep + 1):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind)
        m.run_episode(seq, tgt, td, train=True, sleep_interval=20)
        if ep in ck_eps:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(888000 + seed * 100 + ep)
                corr = 0.0
                for _ in range(n_eval):
                    es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind)
                    corr += m.run_episode(es, et, ed, train=False)[0]
                curve[ck_eps[ep]] = round(100.0 * corr / n_eval, 2)
    return {"tag": tag, "task_kind": task_kind, "seed": seed, "curve": curve}


def worker_and_flip_diag(args):
    mode, lr_scale, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    pool = enumerate_6_balanced_classes()["and_flip"]
    rng = np.random.default_rng(seed + 555)
    base = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    rules = []
    for r in base:
        rc = dict(r)
        rc["action_map"] = pool[int(rng.integers(0, len(pool)))]
        rules.append(rc)
    if mode == "ldh_pg_orig":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    else:
        m = LDHVariantV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
                         reward_likelihood_mode=True, lr_scale=lr_scale)
    out = {}
    for ep in range(1, 19201):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind="K2_randmap")
        if mode == "ldh_pg_orig":
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        else:
            m.run_episode(seq, tgt, td, train=True, sleep_interval=20)
        if ep in (4800, 19200):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(550000 + seed * 10 + ep)
                per_rule, per_pat = [], []
                for ri in range(8):
                    pa = []
                    for code in range(8):
                        c = 0.0
                        for _ in range(100):
                            es, et, ed = gen_ep_fixed_code(rules[ri], code)
                            if mode == "ldh_pg_orig":
                                c += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                            else:
                                c += m.run_episode(es, et, ed, train=False)[0]
                        pa.append(round(c, 1))
                    per_rule.append(round(float(np.mean(pa)), 2))
                    per_pat.append(pa)
                out["1x" if ep == 4800 else "4x"] = {"mean": round(float(np.mean(per_rule)), 2), "per_rule": per_rule, "per_rule_8patterns": per_pat}
    return {"mode": mode, "seed": seed, "out": out}


def worker_suite4_net(args):
    tag, task_kind, arch, eps_dict, sig, h, lr, B, npa, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = Suite4RoutedNet(128, 38, K=2, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    curve = m.train_and_eval_ck(rules, task_kind, [], n_eval=n_eval, eval_seed=888000 + seed * 100, extra_eps=eps_dict)
    return {"tag": tag, "seed": seed, "curve": curve}


def worker_check2_pytorch_thetav(args):
    freeze_flag, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank("K2_xor", seed=seed)
    m = LDHVariantV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
                     reward_likelihood_mode=False, freeze_theta_in_ep=freeze_flag)
    for _ in range(4800):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind="K2_xor")
        m.run_episode(seq, tgt, td, train=True, sleep_interval=20)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(440000 + seed)
        corr = 0.0
        for _ in range(800):
            es, _, et, ed = gen_ep_with_oracle(rules, task_kind="K2_xor")
            corr += m.run_episode(es, et, ed, train=False)[0]
    return {"freeze": freeze_flag, "seed": seed, "acc": round(100.0 * corr / 800, 2)}


def run_pool_progress(ex, fn, jobs, label, t0, step=20):
    res = []
    futs = [ex.submit(fn, j) for j in jobs]
    for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
        res.append(f.result())
        if i % step == 0 or i == len(futs):
            print(f"  [{label}] {i}/{len(futs)} ({time.time()-t0:.0f}s)", flush=True)
    return res


def main():
    t0 = time.time()
    s1_seeds = [9501, 9502, 9503]
    s2_seeds = [9504, 9505, 9506]
    fresh_n20 = list(range(15001, 15021))
    fresh_n10 = list(range(15001, 15011))
    used_n10 = list(range(11001, 11011))

    print("=" * 118, flush=True)
    print("PRE-REGISTERED FINAL SUITE 7 (FRESH 15001..15020): CHECK 3 -> CHECK 4 -> CHECK 1 -> CHECK 2", flush=True)
    print("=" * 118, flush=True)

    # 0. Fresh LDH (ldh_pg) references on 15001..15020 (C++ pool, ~10s total!)
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex_cpp:
        ref_jobs = [("K2_xor", [1, 2], s, 800) for s in fresh_n20] + [("K2_randmap", [1, 4], s, 800) for s in fresh_n20]
        ref_res = list(ex_cpp.map(worker_ldh_orig_cpp, ref_jobs))
    ldh_xor_rr = sorted([x for x in ref_res if x["task_kind"] == "K2_xor"], key=lambda x: x["seed"])
    ldh_rm_rr = sorted([x for x in ref_res if x["task_kind"] == "K2_randmap"], key=lambda x: x["seed"])
    ldh_xor_1x_n20 = [r["curve"]["1x"] for r in ldh_xor_rr]
    ldh_xor_1x_n10 = ldh_xor_1x_n20[:10]
    ldh_xor_300_n20 = [r["curve"]["300_epr"] for r in ldh_xor_rr]
    ldh_xor_400_n20 = [r["curve"]["400_epr"] for r in ldh_xor_rr]
    ldh_rm_1x_n20 = [r["curve"]["1x"] for r in ldh_rm_rr]
    ldh_rm_4x_n20 = [r["curve"]["4x"] for r in ldh_rm_rr]
    print(f"[Fresh LDH 15001..15020] K2_xor 1x={np.mean(ldh_xor_1x_n20):.2f}% (300={np.mean(ldh_xor_300_n20):.2f}%, 400={np.mean(ldh_xor_400_n20):.2f}%) | K2_randmap 1x={np.mean(ldh_rm_1x_n20):.2f}%, 4x={np.mean(ldh_rm_4x_n20):.2f}%", flush=True)

    out_all = {
        "protocol_ref": "configs/protocol_rev_suite7_fresh15001.json",
        "fresh_seeds_n20": fresh_n20,
        "fresh_seeds_n10": fresh_n10,
        "ldh_orig_fresh15001": {
            "K2_xor_300epr_n20": summarize_exact_t(ldh_xor_300_n20),
            "K2_xor_400epr_n20": summarize_exact_t(ldh_xor_400_n20),
            "K2_xor_1x_n20": summarize_exact_t(ldh_xor_1x_n20),
            "K2_xor_2x_n20": summarize_exact_t([r["curve"]["2x"] for r in ldh_xor_rr]),
            "K2_randmap_1x_n20": summarize_exact_t(ldh_rm_1x_n20),
            "K2_randmap_4x_n20": summarize_exact_t(ldh_rm_4x_n20),
        },
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        # ==============================================================================
        # CHECK 3 (FIRST PRIORITY): Energy-Gated Routed BRC & GRU (Gate a & Gate b)
        # ==============================================================================
        print("\n=== [CHECK 3] ENERGY-GATED BRC & GRU (Gate a = fair x*(1-hg); Gate b = upper-bound x*is_cue) ===", flush=True)
        c3_groups = {}
        for gate in ["gate_a_suppress", "gate_b_cue_only"]:
            for arch in ["brc", "gru"]:
                for sig in ["ldh_pg", "reward_likelihood"]:
                    g1 = f"{gate}_{arch}_{sig}_1p"
                    c3_groups[g1] = [
                        (f"{g1}_h{h}_lr{lr}_B{B}", arch, gate, sig, h, lr, B, 1)
                        for h in [48, 64] for lr in [0.0003, 0.001, 0.003, 0.01, 0.03] for B in [1, 4, 16]
                    ]
                    if sig == "reward_likelihood":
                        g4 = f"{gate}_{arch}_{sig}_4p"
                        c3_groups[g4] = [
                            (f"{g4}_h{h}_lr{lr}_B{B}", arch, gate, sig, h, lr, B, 4)
                            for h in [48, 64] for lr in [0.0003, 0.001, 0.003, 0.01, 0.03] for B in [8, 16]
                        ]
        c3_s1_jobs = [(*c, [1], s, 400) for cfgs in c3_groups.values() for c in cfgs for s in s1_seeds]
        c3_s1_res = run_pool_progress(ex, worker_check3, c3_s1_jobs, "C3 Stage1", t0, step=60)

        c3_grid, c3_top3_jobs, c3_top3_map = {}, [], {}
        for gk, cfgs in c3_groups.items():
            tbl = {c[0]: round(float(np.mean([r["curve"]["1x"] for r in c3_s1_res if r["tag"] == c[0]])), 2) for c in cfgs}
            c3_grid[gk] = tbl
            top3 = sorted(cfgs, key=lambda c: tbl[c[0]], reverse=True)[:3]
            c3_top3_map[gk] = top3
            for c in top3:
                for s in s2_seeds:
                    c3_top3_jobs.append((*c, [1], s, 400))
        c3_s2_res = run_pool_progress(ex, worker_check3, c3_top3_jobs, "C3 Stage2", t0, step=30)

        c3_winners, c3_blind_jobs = {}, []
        for gk, top3 in c3_top3_map.items():
            best_c, best_m = None, -1.0
            for c in top3:
                vals = [r["curve"]["1x"] for r in c3_s1_res if r["tag"] == c[0]] + [r["curve"]["1x"] for r in c3_s2_res if r["tag"] == c[0]]
                mu = float(np.mean(vals))
                if mu > best_m:
                    best_m, best_c = mu, c
            c3_winners[gk] = best_c
            print(f"  [C3 6-seed winner {gk:38s}] {best_c[0]} -> {best_m:6.2f}%", flush=True)
            for s in fresh_n10:
                c3_blind_jobs.append((gk, best_c[1], best_c[2], best_c[3], best_c[4], best_c[5], best_c[6], best_c[7], [1, 4], s, 800))

        c3_bres = run_pool_progress(ex, worker_check3, c3_blind_jobs, "C3 Blind n=10", t0, step=20)
        c3_sum, c3_paired = {}, {}
        for gk in c3_winners:
            rr = sorted([x for x in c3_bres if x["tag"] == gk], key=lambda x: x["seed"])
            c3_sum[gk] = {mk: summarize_exact_t([r["curve"][mk] for r in rr]) for mk in ["1x", "4x"]}
            c3_paired[gk] = paired_with_tost(ldh_xor_1x_n10, [r["curve"]["1x"] for r in rr], margin=2.0)
        apply_holm(c3_paired)
        print("\n--- CHECK 3 FRESH BLIND SUMMARY (n=10, 15001..15010) ---", flush=True)
        for gk in c3_winners:
            d, pt = c3_sum[gk], c3_paired[gk]
            print(f"  {gk:42s}: 1x={d['1x']['mean']:5.2f}% {d['1x']['t_ci95']} | 4x={d['4x']['mean']:5.2f}% | diff={pt['mean_diff']:+6.2f}% ci90={pt['diff_t_ci90']} p_t_h={pt['p_t_holm']:.2e} -> {pt['tost_outcome_2pct']}", flush=True)

        out_all["check3_energy_gated"] = {
            "selected": {k: v[0] for k, v in c3_winners.items()},
            "stage1_grid": c3_grid,
            "blind_n10": c3_sum,
            "paired_vs_ldh_1x": c3_paired,
        }
        (ROOT / "results" / "rev_suite7_partial_check3.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")
        print(f"Saved Check 3 checkpoint at {time.time()-t0:.1f}s.", flush=True)

        # ==============================================================================
        # CHECK 4: LDH Local Rule + Local 1-Bit Reward-Likelihood Error (Missing 2x2 Cell)
        # ==============================================================================
        print("\n=== [CHECK 4] LDH + LOCAL REWARD-LIKELIHOOD ERROR (1 global lr_scale, auto-extend grid) ===", flush=True)
        scales = [0.25, 0.50, 1.0, 1.5, 2.0, 3.0]
        c4_s1_jobs = [(f"ldh_rl_s{sc}", "K2_xor", sc, [1], s, 400) for sc in scales for s in s1_seeds]
        c4_s1_res = run_pool_progress(ex, worker_ldh_rl, c4_s1_jobs, "C4 Tune S1", t0, step=6)
        c4_tbl = {sc: round(float(np.mean([r["curve"]["1x"] for r in c4_s1_res if r["tag"] == f"ldh_rl_s{sc}"])), 2) for sc in scales}
        best_sc = max(scales, key=lambda sc: c4_tbl[sc])
        print(f"  C4 Stage 1 grid: {c4_tbl} (best={best_sc})", flush=True)

        # Auto-extend if winner hits either boundary!
        ext_scales = []
        if best_sc == min(scales):
            ext_scales = [0.10, 0.15]
        elif best_sc == max(scales):
            ext_scales = [4.5, 6.0]
        if ext_scales:
            print(f"  Boundary hit ({best_sc}) -> auto-extending grid to {ext_scales}...", flush=True)
            ext_res = run_pool_progress(ex, worker_ldh_rl, [(f"ldh_rl_s{sc}", "K2_xor", sc, [1], s, 400) for sc in ext_scales for s in s1_seeds], "C4 Ext", t0, step=6)
            c4_s1_res.extend(ext_res)
            for sc in ext_scales:
                c4_tbl[sc] = round(float(np.mean([r["curve"]["1x"] for r in c4_s1_res if r["tag"] == f"ldh_rl_s{sc}"])), 2)
            scales = sorted(scales + ext_scales)
            print(f"  C4 Extended grid: {c4_tbl}", flush=True)

        top3_sc = sorted(scales, key=lambda sc: c4_tbl[sc], reverse=True)[:3]
        c4_s2_res = run_pool_progress(ex, worker_ldh_rl, [(f"ldh_rl_s{sc}", "K2_xor", sc, [1], s, 400) for sc in top3_sc for s in s2_seeds], "C4 Tune S2", t0, step=9)
        c4_6seed = {}
        for sc in top3_sc:
            vals = [r["curve"]["1x"] for r in c4_s1_res if r["tag"] == f"ldh_rl_s{sc}"] + [r["curve"]["1x"] for r in c4_s2_res if r["tag"] == f"ldh_rl_s{sc}"]
            c4_6seed[sc] = round(float(np.mean(vals)), 2)
        win_sc = max(top3_sc, key=lambda sc: c4_6seed[sc])
        print(f"  [C4 6-seed winner] lr_scale={win_sc} -> {c4_6seed[win_sc]:.2f}% (top3={c4_6seed})", flush=True)

        # Fresh blind n=20 on 15001..15020: LDH_rl AND Hybrid_rl on EXACT same seeds (XOR + Random Maps)
        c4_ldh_jobs = (
            [("ldh_rl_xor", "K2_xor", win_sc, [1, 2], s, 800) for s in fresh_n20]
            + [("ldh_rl_rm", "K2_randmap", win_sc, [1, 4], s, 800) for s in fresh_n20]
        )
        c4_hyb_jobs = (
            [("hyb_rl_xor", "K2_xor", "hybrid_bp_ldh", {2400: "300_epr", 3200: "400_epr", 4800: "1x"}, "reward_likelihood", 0, 0.01, 4, 1, s, 800) for s in fresh_n20]
            + [("hyb_rl_rm", "K2_randmap", "hybrid_bp_ldh", {4800: "1x", 19200: "4x"}, "reward_likelihood", 0, 0.01, 4, 1, s, 800) for s in fresh_n20]
        )
        c4_ldh_res = run_pool_progress(ex, worker_ldh_rl, c4_ldh_jobs, "C4 LDH-RL Blind n=20", t0, step=10)
        c4_hyb_res = run_pool_progress(ex, worker_suite4_net, c4_hyb_jobs, "C4 Hyb-RL Blind n=20", t0, step=10)

        # Also 80-rule and_flip diagnostic on fresh 15001..15010 (LDH-RL vs LDH-orig)
        c4_af_jobs = [("ldh_rl", win_sc, s) for s in fresh_n10]
        c4_af_rl = run_pool_progress(ex, worker_and_flip_diag, c4_af_jobs, "C4 and_flip LDH-RL", t0, step=5)

        ldh_rl_xor = sorted([x for x in c4_ldh_res if x["tag"] == "ldh_rl_xor"], key=lambda x: x["seed"])
        ldh_rl_rm = sorted([x for x in c4_ldh_res if x["tag"] == "ldh_rl_rm"], key=lambda x: x["seed"])
        hyb_rl_xor = sorted([x for x in c4_hyb_res if x["tag"] == "hyb_rl_xor"], key=lambda x: x["seed"])
        hyb_rl_rm = sorted([x for x in c4_hyb_res if x["tag"] == "hyb_rl_rm"], key=lambda x: x["seed"])

        c4_paired = {
            "ldh_rl_vs_hyb_rl_xor_1x": paired_with_tost([r["curve"]["1x"] for r in ldh_rl_xor], [r["curve"]["1x"] for r in hyb_rl_xor], margin=2.0),
            "ldh_rl_vs_hyb_rl_xor_300epr": paired_with_tost([r["curve"]["300_epr"] for r in ldh_rl_xor], [r["curve"]["300_epr"] for r in hyb_rl_xor], margin=2.0),
            "ldh_rl_vs_hyb_rl_xor_400epr": paired_with_tost([r["curve"]["400_epr"] for r in ldh_rl_xor], [r["curve"]["400_epr"] for r in hyb_rl_xor], margin=2.0),
            "ldh_rl_vs_ldh_orig_xor_1x": paired_with_tost([r["curve"]["1x"] for r in ldh_rl_xor], ldh_xor_1x_n20, margin=2.0),
            "ldh_rl_vs_hyb_rl_rm_1x": paired_with_tost([r["curve"]["1x"] for r in ldh_rl_rm], [r["curve"]["1x"] for r in hyb_rl_rm], margin=2.0),
            "ldh_rl_vs_hyb_rl_rm_4x": paired_with_tost([r["curve"]["4x"] for r in ldh_rl_rm], [r["curve"]["4x"] for r in hyb_rl_rm], margin=2.0),
            "ldh_rl_vs_ldh_orig_rm_4x": paired_with_tost([r["curve"]["4x"] for r in ldh_rl_rm], ldh_rm_4x_n20, margin=2.0),
        }
        apply_holm(c4_paired)

        # Run LDH-orig and_flip in fast C++ pool
        with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex_cpp2:
            c4_af_orig = list(ex_cpp2.map(worker_and_flip_diag, [("ldh_pg_orig", 1.0, s) for s in fresh_n10]))

        def summarize_af(rr):
            rr = sorted(rr, key=lambda x: x["seed"])
            n7, n_lt95 = 0, 0
            for r in rr:
                for pr, p8 in zip(r["out"]["4x"]["per_rule"], r["out"]["4x"]["per_rule_8patterns"]):
                    if pr < 95.0:
                        n_lt95 += 1
                    if sum(1 for v in p8 if v >= 90.0) == 7 and sum(1 for v in p8 if v <= 10.0) == 1:
                        n7 += 1
            return {
                "1x": summarize_exact_t([r["out"]["1x"]["mean"] for r in rr]),
                "4x": summarize_exact_t([r["out"]["4x"]["mean"] for r in rr]),
                "n_rules_exact_7of8_4x": n7,
                "n_rules_below_95_4x": n_lt95,
            }

        af_rl_sum = summarize_af(c4_af_rl)
        af_orig_sum = summarize_af(c4_af_orig)
        af_paired = paired_with_tost(af_rl_sum["4x"]["per_unit"], af_orig_sum["4x"]["per_unit"], margin=2.0)

        print("\n--- CHECK 4 FRESH BLIND SUMMARY (n=20, 15001..15020) ---", flush=True)
        print(f"  LDH (orig PG)    XOR: 300={np.mean(ldh_xor_300_n20):.2f}%, 400={np.mean(ldh_xor_400_n20):.2f}%, 1x={np.mean(ldh_xor_1x_n20):.2f}% | RM: 1x={np.mean(ldh_rm_1x_n20):.2f}%, 4x={np.mean(ldh_rm_4x_n20):.2f}%", flush=True)
        print(f"  LDH (local RL)   XOR: 300={np.mean([r['curve']['300_epr'] for r in ldh_rl_xor]):.2f}%, 400={np.mean([r['curve']['400_epr'] for r in ldh_rl_xor]):.2f}%, 1x={np.mean([r['curve']['1x'] for r in ldh_rl_xor]):.2f}%, 2x={np.mean([r['curve']['2x'] for r in ldh_rl_xor]):.2f}% | RM: 1x={np.mean([r['curve']['1x'] for r in ldh_rl_rm]):.2f}%, 4x={np.mean([r['curve']['4x'] for r in ldh_rl_rm]):.2f}%", flush=True)
        print(f"  Hybrid BP-LDH RL XOR: 300={np.mean([r['curve']['300_epr'] for r in hyb_rl_xor]):.2f}%, 400={np.mean([r['curve']['400_epr'] for r in hyb_rl_xor]):.2f}%, 1x={np.mean([r['curve']['1x'] for r in hyb_rl_xor]):.2f}% | RM: 1x={np.mean([r['curve']['1x'] for r in hyb_rl_rm]):.2f}%, 4x={np.mean([r['curve']['4x'] for r in hyb_rl_rm]):.2f}%", flush=True)
        for k, pt in c4_paired.items():
            print(f"  PAIRED {k:30s}: diff={pt['mean_diff']:+6.2f}% ci90={pt['diff_t_ci90']} p_t_h={pt['p_t_holm']:.2e} -> {pt['tost_outcome_2pct']}", flush=True)
        print(f"  and_flip (n=10, 80 rules, 15001..15010): LDH-orig 4x={af_orig_sum['4x']['mean']:.2f}% (<95={af_orig_sum['n_rules_below_95_4x']}/80, 7/8={af_orig_sum['n_rules_exact_7of8_4x']}/80) vs LDH-RL 4x={af_rl_sum['4x']['mean']:.2f}% (<95={af_rl_sum['n_rules_below_95_4x']}/80, 7/8={af_rl_sum['n_rules_exact_7of8_4x']}/80) | diff={af_paired['mean_diff']:+.2f}%", flush=True)

        out_all["check4_ldh_reward_likelihood"] = {
            "lr_scale_stage1_grid": {str(k): v for k, v in c4_tbl.items()},
            "lr_scale_top3_6seed": {str(k): v for k, v in c4_6seed.items()},
            "selected_lr_scale": win_sc,
            "ldh_rl_blind_n20": {
                "K2_xor_300epr": summarize_exact_t([r["curve"]["300_epr"] for r in ldh_rl_xor]),
                "K2_xor_400epr": summarize_exact_t([r["curve"]["400_epr"] for r in ldh_rl_xor]),
                "K2_xor_1x": summarize_exact_t([r["curve"]["1x"] for r in ldh_rl_xor]),
                "K2_xor_2x": summarize_exact_t([r["curve"]["2x"] for r in ldh_rl_xor]),
                "K2_randmap_1x": summarize_exact_t([r["curve"]["1x"] for r in ldh_rl_rm]),
                "K2_randmap_4x": summarize_exact_t([r["curve"]["4x"] for r in ldh_rl_rm]),
            },
            "hybrid_rl_blind_n20": {
                "K2_xor_300epr": summarize_exact_t([r["curve"]["300_epr"] for r in hyb_rl_xor]),
                "K2_xor_400epr": summarize_exact_t([r["curve"]["400_epr"] for r in hyb_rl_xor]),
                "K2_xor_1x": summarize_exact_t([r["curve"]["1x"] for r in hyb_rl_xor]),
                "K2_randmap_1x": summarize_exact_t([r["curve"]["1x"] for r in hyb_rl_rm]),
                "K2_randmap_4x": summarize_exact_t([r["curve"]["4x"] for r in hyb_rl_rm]),
            },
            "paired_n20": c4_paired,
            "and_flip_80rules_fresh15001": {"ldh_orig": af_orig_sum, "ldh_rl": af_rl_sum, "paired_4x": af_paired},
        }
        (ROOT / "results" / "rev_suite7_partial_check34.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")

        # ==============================================================================
        # CHECK 1: Lower Learning-Rate Boundary (lr in {0.0003, 0.001, 0.003})
        # ==============================================================================
        print("\n=== [CHECK 1] LOWER LR BOUNDARY (0.0003, 0.001, 0.003) ===", flush=True)
        c1_hyb_cfgs = [(f"hyb_pg_lr{lr}_B{B}", "K2_xor", "hybrid_bp_ldh", {4800: "1x"}, "ldh_pg", 0, lr, B, 1) for lr in [0.0003, 0.001, 0.003] for B in [1, 4]]
        c1_brc1x_cfgs = [(f"brc1x_rl_1p_h{h}_lr{lr}_B{B}", "K2_xor", "brc", {4800: "1x"}, "reward_likelihood", h, lr, B, 1) for h in [48, 64] for lr in [0.0003, 0.001, 0.003] for B in [1, 8]]
        c1_brcmc_cfgs = [(f"brcmc_rl_1p_h48_lr{lr}_B8", "K2_xor", "brc", {21341: "mc"}, "reward_likelihood", 48, lr, 8, 1) for lr in [0.0003, 0.001, 0.003]]
        c1_tjobs = [(*c, s, 400) for c in (c1_hyb_cfgs + c1_brc1x_cfgs + c1_brcmc_cfgs) for s in s1_seeds]
        c1_tres = run_pool_progress(ex, worker_suite4_net, c1_tjobs, "C1 Tune S1", t0, step=20)

        def pick_c1(cfgs, key_ep):
            tbl = {c[0]: round(float(np.mean([r["curve"][key_ep] for r in c1_tres if r["tag"] == c[0]])), 2) for c in cfgs}
            best = max(cfgs, key=lambda c: tbl[c[0]])
            return best, tbl

        w_hyb_low, tbl_hyb_low = pick_c1(c1_hyb_cfgs, "1x")
        w_brc1x_low, tbl_brc1x_low = pick_c1(c1_brc1x_cfgs, "1x")
        w_brcmc_low, tbl_brcmc_low = pick_c1(c1_brcmc_cfgs, "mc")
        print(f"  C1 Hyb PG grid: {tbl_hyb_low} -> best={w_hyb_low[0]}", flush=True)
        print(f"  C1 BRC 1x best: {w_brc1x_low[0]} -> {tbl_brc1x_low[w_brc1x_low[0]]:.2f}%", flush=True)
        print(f"  C1 BRC MC grid: {tbl_brcmc_low} -> best={w_brcmc_low[0]}", flush=True)

        # Stage 2 6-seed confirmation for Hybrid PG top-3
        top3_hyb = sorted(c1_hyb_cfgs, key=lambda c: tbl_hyb_low[c[0]], reverse=True)[:3]
        c1_s2_hyb = run_pool_progress(ex, worker_suite4_net, [(*c, s, 400) for c in top3_hyb for s in s2_seeds], "C1 Hyb S2", t0, step=9)
        w_hyb_low = max(top3_hyb, key=lambda c: float(np.mean([r["curve"]["1x"] for r in c1_tres if r["tag"] == c[0]] + [r["curve"]["1x"] for r in c1_s2_hyb if r["tag"] == c[0]])))

        c1_bjobs = (
            [("hyb_pg_lowlr", "K2_xor", "hybrid_bp_ldh", {2400: "300_epr", 3200: "400_epr", 4800: "1x"}, "ldh_pg", 0, w_hyb_low[6], w_hyb_low[7], 1, s, 800) for s in fresh_n20]
            + [("brc1x_lowlr", "K2_xor", "brc", {4800: "1x"}, "reward_likelihood", w_brc1x_low[5], w_brc1x_low[6], w_brc1x_low[7], 1, s, 800) for s in fresh_n10]
            + [("brcmc_lowlr", "K2_xor", "brc", {4800: "1x", 21341: "mc"}, "reward_likelihood", w_brcmc_low[5], w_brcmc_low[6], w_brcmc_low[7], 1, s, 800) for s in fresh_n10]
        )
        c1_bres = run_pool_progress(ex, worker_suite4_net, c1_bjobs, "C1 Blind", t0, step=10)
        hyb_low_rr = sorted([x for x in c1_bres if x["tag"] == "hyb_pg_lowlr"], key=lambda x: x["seed"])
        brc1x_low_rr = sorted([x for x in c1_bres if x["tag"] == "brc1x_lowlr"], key=lambda x: x["seed"])
        brcmc_low_rr = sorted([x for x in c1_bres if x["tag"] == "brcmc_lowlr"], key=lambda x: x["seed"])
        c1_paired = {
            "ldh_orig_vs_hyb_pg_lowlr_n20": paired_with_tost(ldh_xor_1x_n20, [r["curve"]["1x"] for r in hyb_low_rr], margin=2.0),
            "ldh_orig_vs_brc1x_lowlr_n10": paired_with_tost(ldh_xor_1x_n10, [r["curve"]["1x"] for r in brc1x_low_rr], margin=2.0),
            "ldh_orig_vs_brcmc_lowlr_n10": paired_with_tost(ldh_xor_1x_n10, [r["curve"]["mc"] for r in brcmc_low_rr], margin=2.0),
        }
        apply_holm(c1_paired)
        print("\n--- CHECK 1 LOWER-LR BLIND SUMMARY (15001..15020) ---", flush=True)
        print(f"  hyb_pg_lowlr [{w_hyb_low[0]}] (n=20): 1x={np.mean([r['curve']['1x'] for r in hyb_low_rr]):.2f}% | diff={c1_paired['ldh_orig_vs_hyb_pg_lowlr_n20']['mean_diff']:+.2f}% ci90={c1_paired['ldh_orig_vs_hyb_pg_lowlr_n20']['diff_t_ci90']} -> {c1_paired['ldh_orig_vs_hyb_pg_lowlr_n20']['tost_outcome_2pct']}", flush=True)
        print(f"  brc1x_lowlr  [{w_brc1x_low[0]}] (n=10): 1x={np.mean([r['curve']['1x'] for r in brc1x_low_rr]):.2f}% | diff={c1_paired['ldh_orig_vs_brc1x_lowlr_n10']['mean_diff']:+.2f}%", flush=True)
        print(f"  brcmc_lowlr  [{w_brcmc_low[0]}] (n=10): mc={np.mean([r['curve']['mc'] for r in brcmc_low_rr]):.2f}% | diff={c1_paired['ldh_orig_vs_brcmc_lowlr_n10']['mean_diff']:+.2f}% ci90={c1_paired['ldh_orig_vs_brcmc_lowlr_n10']['diff_t_ci90']} -> {c1_paired['ldh_orig_vs_brcmc_lowlr_n10']['tost_outcome_2pct']}", flush=True)

        out_all["check1_lower_lr"] = {
            "selected": {"hyb_pg_lowlr": w_hyb_low[0], "brc1x_lowlr": w_brc1x_low[0], "brcmc_lowlr": w_brcmc_low[0]},
            "tuning_grids": {"hyb_pg": tbl_hyb_low, "brc1x": tbl_brc1x_low, "brcmc": tbl_brcmc_low},
            "blind": {
                "hyb_pg_lowlr_n20": {mk: summarize_exact_t([r["curve"][mk] for r in hyb_low_rr]) for mk in ["300_epr", "400_epr", "1x"]},
                "brc1x_lowlr_n10": summarize_exact_t([r["curve"]["1x"] for r in brc1x_low_rr]),
                "brcmc_lowlr_n10": {"1x": summarize_exact_t([r["curve"]["1x"] for r in brcmc_low_rr]), "mc": summarize_exact_t([r["curve"]["mc"] for r in brcmc_low_rr])},
            },
            "paired_vs_ldh_orig": c1_paired,
        }

        # ==============================================================================
        # CHECK 2: PyTorch LDH Standard vs PyTorch LDH Intra-Episode Frozen theta_v
        # ==============================================================================
        print("\n=== [CHECK 2] PYTORCH LDH vs PYTORCH LDH INTRA-EPISODE FROZEN theta_v (n=10, 11001..11010) ===", flush=True)
        c2_jobs = [(False, s) for s in used_n10] + [(True, s) for s in used_n10]
        c2_res = run_pool_progress(ex, worker_check2_pytorch_thetav, c2_jobs, "C2 PyTorch theta_v", t0, step=10)
        pt_std = [r["acc"] for r in sorted([x for x in c2_res if not x["freeze"]], key=lambda x: x["seed"])]
        pt_frz = [r["acc"] for r in sorted([x for x in c2_res if x["freeze"]], key=lambda x: x["seed"])]
        c2_paired = paired_with_tost(pt_std, pt_frz, margin=2.0)
        print(f"  PyTorch LDH step-wise: {np.mean(pt_std):.2f}% | intra-ep frozen: {np.mean(pt_frz):.2f}% | diff={c2_paired['mean_diff']:+.2f}% ci90={c2_paired['diff_t_ci90']} -> {c2_paired['tost_outcome_2pct']}", flush=True)
        out_all["check2_pytorch_thetav_freeze"] = {
            "seeds_used": used_n10,
            "pytorch_stepwise": summarize_exact_t(pt_std),
            "pytorch_intra_ep_frozen": summarize_exact_t(pt_frz),
            "paired_tost_2pct": c2_paired,
        }

    out_all["elapsed_s"] = round(time.time() - t0, 1)
    out_path = ROOT / "results" / "rev_suite7_final_4checks_fresh15001.json"
    out_path.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out_all['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
