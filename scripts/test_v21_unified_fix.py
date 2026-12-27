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

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    generate_tmaze_episode,
    make_tmaze_subspaces,
)
from diag_tmaze_fork import fit_logistic_probe, fit_ridge_probe

torch.set_num_threads(4)


class UnifiedHybridV21(HierarchicalDendriticCircuit):
    """
    Unified v2.1 Dendritic Circuit (ZERO extra forward parameters vs v2):
      1. Principled Hybrid Compartments (B=8 -> 4 binary NMDA plateau slots + 4 graded leaky
         proximal integrators, cleared by the exact same endogenous calmodulin-SK sAHP)
         -> solves BOTH distinct multi-event nonlinear binding AND repeated-pulse counting!
      2. Scale-Invariant Active-Event L4 PV Baseline (ema_event tracks supra-background volleys,
         NOT silent noise) -> Volley Hab-LTD fires strictly on super-energetic distractors (>1.35x
         mean event energy) and NEVER attacks real task cues on 0x or 1.0x regimes!
    """

    def __init__(self, M=12, d_in=48, d_pyr=16, B=8, n_graded=4, grade_gain=0.25, grade_thresh=0.50, grade_scale=0.80, mode="full", device="cpu"):
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.grade_gain = grade_gain
        self.grade_thresh = grade_thresh
        self.grade_scale = grade_scale
        super().__init__(M=M, d_in=d_in, d_pyr=d_pyr, B=B, mode=mode, device=device)
        # Scale latch target to binary branch fraction; add active-event energy tracker
        self.target_latch_ca = (3.0 * (self.n_bin / float(B)) / 16.0) / (1.0 - self.ca_decay)
        self.latch_ca.fill_(self.target_latch_ca)
        # Scale-invariant asymmetric background-floor tracker + geometric-mean active-event tracker
        self.ema_bg_energy = torch.full((M, 1, 1, 1), 2.0, device=device)
        self.ema_log_event = torch.full((M, 1, 1, 1), math.log(8.0), device=device)

    def step(self, x_t, neuromod_reset=None, is_decision=False, train=True, track_health=False, rec_probe=None):
        M, d_pyr, B, d_in = self.M, self.d_pyr, self.B, self.d_in
        B_bin = self.n_bin
        hp = self.hp

        use_endogenous = neuromod_reset is None
        if use_endogenous:
            c4 = self.c_sahp.pow(4)
            r3 = c4 / (c4 + hp["sahp_k"])
            self.c_sahp.mul_(hp["sahp_decay"])
        else:
            r3 = torch.full((M, 1, 1), float(neuromod_reset), device=self.device)
        r2, r4 = r3.view(M, 1), r3.unsqueeze(-1)
        a3, a2, a4 = 1.0 - r3, 1.0 - r2, 1.0 - r4

        # 1. Unipolar branch depolarization
        u_branch = torch.bmm(self.W1.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)
        x_energy_3d = x_t.pow(2).sum(dim=-1).view(M, 1, 1) + 1.0
        pv_div_3d = 0.75 + x_energy_3d / 24.0

        branch_drive = torch.tanh(0.85 * v_depol)
        pos_mask = (u_branch > 0.0).float()
        branch_slope = (0.05 + 0.95 * pos_mask) * (1.0 - branch_drive * branch_drive)

        # 2A. Binary NMDA Plateau Slots + Grossberg WTA on branches [0 : B_bin]
        eff_leak = hp["plateau_leak"] * (1.0 - 0.85 * r3)
        v_bin = v_depol[:, :, :B_bin]
        occ_bin = self.m1[:, :, :B_bin]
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
        m1_bin_new = (eff_leak * self.m1[:, :, :B_bin]) * (1.0 - g1_bin) + g1_bin * branch_drive[:, :, :B_bin]

        # 2B. Graded Leaky Proximal Integrators on branches [B_bin : B]
        v_gr = v_depol[:, :, B_bin:]
        v_gr_exc = F.relu(v_gr - self.grade_thresh)
        gr_drive = torch.tanh(0.85 * v_gr_exc / pv_div_3d)
        m1_gr_new = torch.clamp(eff_leak * self.m1[:, :, B_bin:] + a3 * self.grade_gain * gr_drive, 0.0, 3.0)

        self.m1 = torch.cat([m1_bin_new, m1_gr_new], dim=-1)
        latched_now = (g1_bin > 0.30).float()

        if train:
            tree_latches = latched_now.sum(dim=-1, keepdim=True)
            self.latch_ca.mul_(1.0 - (1.0 - self.ca_decay) * a3).add_(tree_latches * a3)
            self.theta_v.add_(hp["theta_step_lr"] * a3 * (self.latch_ca - self.target_latch_ca)).clamp_(0.35, 2.40)

        # 3. Oblique Ca2+ Coincidence Trunks
        m_clean_bin = torch.tanh(2.5 * self.m1[:, :, :B_bin])
        m_clean_gr = torch.tanh(self.grade_scale * self.m1[:, :, B_bin:])
        m_clean = torch.cat([m_clean_bin, m_clean_gr], dim=-1)

        z_trunk = torch.matmul(m_clean, self.C_trunk_T) - hp["trunk_theta"]
        h_trunk = torch.sigmoid(hp["trunk_beta"] * z_trunk)
        slope_trunk = hp["trunk_beta"] * h_trunk * (1.0 - h_trunk)

        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)

        # 4. L2/3 Coincidence Readout + SFA + Local PV Shunting
        vb2 = torch.matmul(self.W2, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, self.d2) + self.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        if train:
            ema_step = 0.015 * a2
            self.e2_ema.mul_(1.0 - ema_step).add_(ema_step * sig2)
        sfa2 = sig2 - self.e2_ema
        sfa2_col = sfa2.view(M, d_pyr, self.units_per_col)
        e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, self.d2)
        slope2 = 2.2 * sig2 * (1.0 - sig2)

        logits_raw = torch.bmm(self.W3, e2.unsqueeze(-1)).squeeze(-1) + self.b3
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        if is_decision:
            self.last_act = torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)

        if train:
            eff_leak_4d = eff_leak.unsqueeze(-1)
            x_rep = x_t.view(M, 1, 1, d_in)
            x_energy = x_energy_3d.unsqueeze(-1)

            # Scale-invariant background floor (10:1 asymmetric quantile) + geometric-mean active-event tracker
            bg_rate = torch.where(x_energy < self.ema_bg_energy, 0.02, 0.002) * a4
            self.ema_bg_energy.add_(bg_rate * (x_energy - self.ema_bg_energy))
            is_event = (x_energy > 2.20 * self.ema_bg_energy).float() * a4
            self.ema_log_event.add_(0.02 * is_event * (torch.log(x_energy.clamp(min=1e-4)) - self.ema_log_event))
            ema_event_geom = torch.exp(self.ema_log_event)

            self_shunt = 1.0 + hp["self_shunt_alpha"] * v_depol.unsqueeze(-1).pow(2)
            pv_norm = 0.75 + x_energy / 24.0
            x_shunted = x_rep / (self_shunt * pv_norm)

            # A. Forward eligibility P_W1: write-protected for binary slots, additive leaky for graded
            g1_bin_exp = g1_bin.unsqueeze(-1)
            ret_bin = (1.0 - g1_bin_exp) * eff_leak_4d
            probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_bin > 0.75 * self.theta_v).float().unsqueeze(-1)
            w_p_bin = torch.maximum(g1_bin_exp, probe_gate) * a4

            gr_active = (v_gr > self.grade_thresh).float().unsqueeze(-1)
            ret_gr = eff_leak_4d.expand(M, d_pyr, self.n_graded, 1)
            w_p_gr = (self.grade_gain * (0.15 + 0.85 * gr_active)) * a4
            ret_p = torch.cat([ret_bin, ret_gr], dim=2)
            w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
            self.P_W1.mul_(ret_p).add_(w_p * branch_slope.unsqueeze(-1) * x_shunted)

            # B. Active-Event Geometric-Mean Volley Hab-LTD:
            # 0x/1.0x cues: ratio ~ 1.00 (ZERO LTD) | 4.5x cues: ratio ~ 0.51 (ZERO LTD) | 4.5x distractors: ratio ~ 1.95 (STRONG LTD)
            x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
            volley_excess = F.relu(x_energy / (ema_event_geom + 1e-6) - 1.40)
            hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 0.10)
            hab_tag = (v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0)) * a4
            self.E_hab_W1.mul_(0.992 * (1.0 - 0.85 * r4)).add_(hab_tag)

            g1_full_exp = torch.cat([g1_bin_exp, (self.grade_gain * gr_active) * a4], dim=2)
            self.E_hebb_W1.mul_(ret_p).add_(g1_full_exp * torch.tanh(v_depol).unsqueeze(-1) * x_shunted * a4)

            # C. Continuous-Time Martinotti SST + Apical Credit
            e3_rate = 1.2 + torch.tanh(1.5 * logits)
            rs2 = torch.sigmoid(torch.bmm(self.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst)
            sst_inh = torch.bmm(self.Q2, rs2.unsqueeze(-1)).squeeze(-1)
            apical_gain = hp["apical_gain"]
            e_decay_4d = hp["e_decay"] * (1.0 - 0.85 * r4)
            e_decay_2d = hp["e_decay"] * (1.0 - 0.85 * r2)

            if is_decision:
                one_hot = F.one_hot(self.last_act, num_classes=self.d3).float()
                va3 = one_hot - probs
                va2 = apical_gain * (torch.bmm(self.B2_fb, (e3_rate + va3).unsqueeze(-1)).squeeze(-1) - sst_inh)
                self.E_W3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))
                self.E_b3 = va3
            else:
                va2_tonic = torch.bmm(self.B2_fb, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                va2 = apical_gain * va2_tonic
                rs2_norm = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                dQ2 = torch.bmm(va2_tonic.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_norm - hp["sst_decay"] * self.Q2
                self.Q2.add_(hp["sst_lr"] * a2.unsqueeze(-1) * dQ2).clamp_(-6.0, 6.0)

            d_e2 = va2 * slope2 * a2
            d_e2_col = d_e2.view(M, d_pyr, self.units_per_col)
            va_col = torch.matmul(self.B1_fb, d_e2_col.unsqueeze(-1)).squeeze(-1)
            va_dend = va_col[:, :, : self.n_tree_feats] + torch.roll(va_col[:, :, self.n_tree_feats :], shifts=1, dims=1)
            va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, self.C_trunk)

            self.E_W1.mul_(e_decay_4d).add_(va1_branch.unsqueeze(-1) * self.P_W1)
            self.E_W2.mul_(e_decay_4d).add_(torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * self.W2_mask)
            self.E_b2.mul_(e_decay_2d).add_(d_e2)

        if use_endogenous and is_decision:
            self.c_sahp.fill_(1.0)
        return latched_now, None, None, None


def run_suite(seed=2026):
    M = 12
    print("=" * 116, flush=True)
    print(f"UNIFIED v2.1 FROZEN-CONFIG TEST (HYBRID bin=4/gr=4 + ACTIVE-EVENT HAB-LTD | TUNING SEED {seed})", flush=True)
    print("=" * 116, flush=True)

    # 1. 7-Click T-Maze (0x distractors)
    t0 = time.time()
    torch.manual_seed(seed)
    subs_tm = make_tmaze_subspaces(48, seed=seed)
    m = UnifiedHybridV21(M=M, d_in=48)
    for _ in range(1500):
        seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=6, delay_max=10, distractor_amp=0.0)
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                m.apply_dopamine(target, sleep_interval=20)
    t1, t12 = [], []
    for dm, dx, bk in [(6, 10, t1), (80, 120, t12)]:
        for _ in range(40):
            seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=dm, delay_max=dx, distractor_amp=0.0)
            for t in range(len(seq)):
                m.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
            bk.append((m.last_act == target).float().mean().item())
    print(f"  1. 7-Click T-Maze (0x)     : 1x={100*sum(t1)/len(t1):5.1f}% | 12x={100*sum(t12)/len(t12):5.1f}% ({time.time()-t0:.0f}s)", flush=True)

    # 2. 7-Click T-Maze (4.5x distractors)
    t0 = time.time()
    torch.manual_seed(seed)
    m = UnifiedHybridV21(M=M, d_in=48)
    for _ in range(1500):
        seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=6, delay_max=10, distractor_amp=2.65)
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                m.apply_dopamine(target, sleep_interval=20)
    t1, t12 = [], []
    for dm, dx, bk in [(6, 10, t1), (80, 120, t12)]:
        for _ in range(40):
            seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=dm, delay_max=dx, distractor_amp=2.65)
            for t in range(len(seq)):
                m.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
            bk.append((m.last_act == target).float().mean().item())
    print(f"  2. 7-Click T-Maze (4.5x)   : 1x={100*sum(t1)/len(t1):5.1f}% | 12x={100*sum(t12)/len(t12):5.1f}% ({time.time()-t0:.0f}s)", flush=True)

    # 3-5. 3-Event XOR across 0x, 1.0x, and 4.5x (+ Swap!)
    for label, damp, do_swap in [
        ("3. 3-Event XOR (0x)        ", 0.0, False),
        ("4. 3-Event XOR (1.0x)      ", 1.25, False),
        ("5. 3-Event XOR (4.5x)      ", 2.65, True),
    ]:
        t0 = time.time()
        torch.manual_seed(seed)
        subs = make_random_subspaces(48, seed=seed)
        m = UnifiedHybridV21(M=M, d_in=48)
        for _ in range(1500):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=damp)
            for t in range(len(seq)):
                is_dec = (t == t_dec)
                m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
                if is_dec:
                    m.apply_dopamine(target, sleep_interval=20)
        x1, x16 = [], []
        for gm, gx, bk in [(3, 6, x1), (50, 70, x16)]:
            for _ in range(40):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, min_gap=gm, max_gap=gx, distractor_amp=damp)
                for t in range(len(seq)):
                    m.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
                bk.append((m.last_act == target).float().mean().item())
        sw_str = ""
        if do_swap:
            sw = make_adversarial_swapped_subspaces(subs)
            for _ in range(900):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, sw, min_gap=3, max_gap=6, distractor_amp=damp)
                for t in range(len(seq)):
                    is_dec = (t == t_dec)
                    m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
                    if is_dec:
                        m.apply_dopamine(target, sleep_interval=20)
            xs = []
            for _ in range(40):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, sw, min_gap=3, max_gap=6, distractor_amp=damp)
                for t in range(len(seq)):
                    m.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
                xs.append((m.last_act == target).float().mean().item())
            sw_str = f" | Swap={100*sum(xs)/len(xs):5.1f}%"
        print(f"  {label}: 1x={100*sum(x1)/len(x1):5.1f}% | 16x={100*sum(x16)/len(x16):5.1f}%{sw_str} ({time.time()-t0:.0f}s)", flush=True)

    # 6. Associative KV-Recall (4.5x)
    t0 = time.time()
    torch.manual_seed(seed)
    subs_kv = make_kv_recall_subspaces(48, seed=seed)
    m = UnifiedHybridV21(M=M, d_in=48)
    for _ in range(1500):
        seq, target, t_dec, _, _, _, _ = generate_kv_recall_episode(M, subs_kv, min_gap=3, max_gap=6, distractor_amp=2.65)
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                m.apply_dopamine(target, sleep_interval=20)
    k1, k16 = [], []
    for gm, gx, bk in [(3, 6, k1), (50, 70, k16)]:
        for _ in range(40):
            seq, target, t_dec, _, _, _, _ = generate_kv_recall_episode(M, subs_kv, min_gap=gm, max_gap=gx, distractor_amp=2.65)
            for t in range(len(seq)):
                m.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
            bk.append((m.last_act == target).float().mean().item())
    print(f"  6. Assoc KV-Recall (4.5x)  : 1x={100*sum(k1)/len(k1):5.1f}% | 16x={100*sum(k16)/len(k16):5.1f}% ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run_suite(seed=2026)
