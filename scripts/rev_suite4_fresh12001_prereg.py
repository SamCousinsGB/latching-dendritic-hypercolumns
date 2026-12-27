"""
Pre-Registered Revision Suite 4 (Amended v1 — Locked BEFORE Any Fresh-Seed Run):
Protocol: configs/protocol_rev_suite4_fresh12001.json

Key features:
  1. Primary comparison (n=20 fresh blind seeds 12001..12020, isolated eval RNG):
       LDH (1x, K=2 128D 8-Rule XOR) vs Hybrid Backprop-LDH (ldh_pg) AND Hybrid Backprop-LDH (reward_likelihood).
     Hybrid Backprop-LDH preserves LDH's EXACT subspace router, smooth differentiable latch gate,
     Hab-LTD (-0.24 * dop_ltd * E_hab_W1), latch-rate homeostasis (theta_v sliding), and W1 row renormalization,
     replacing ONLY the apical/eligibility feedback weight updates with exact PyTorch BPTT gradients!
     Gradients pass directly through the smooth sigmoid/ReLU/tanh/softmax latch gate (no discrete step threshold).
  2. TOST equivalence testing (90% t-CI inside [-2.0, +2.0]) with explicit four-way outcome:
       'equivalent', 'ldh_ahead', 'rival_ahead', 'inconclusive'.
  3. Secondary comparisons (n=10 fresh seeds 12001..12010, Holm-Bonferroni corrected):
       - Pure BP-LDH (without Hab-LTD/homeostasis) at K=2
       - Routed BRC (Vecoven 2021) & Routed GRU at K=2 (ldh_pg & reward_likelihood)
       - Oracle MLP & Oracle GRU at BOTH K=2 and K=8 (ldh_pg & reward_likelihood), using the EXACT 8-Rule generator.
  4. Strengthened 2-stage tuning:
       Stage 1 on 9501..9503 over lr in {0.003, 0.01, 0.03, 0.06, 0.10}, B in {1, 4, 8, 16}, h in {48, 64}.
       Auto-extend to lr in {0.15, 0.20} if winner sits at 0.10.
       Stage 2 re-tests top-3 configs on extra tuning seeds 9504..9506 and picks by 6-seed tuning mean.
       Saves complete tuning grids in JSON.
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.dendritic_circuit import build_oblique_trunk_morphology
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import generate_streaming_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns
from rev_suite1_oracle_and_raw_gru_retune import OracleMLPColumn
from rev_suite3_random_maps_and_bp_ldh import BackpropLDHColumn, BRCColumn


def paired_with_tost(a, b, margin=2.0):
    res = paired_tests(a, b)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    md = float(d.mean())
    se = float(d.std(ddof=1)) / math.sqrt(n)
    t90 = float(stats.t.ppf(0.95, df=n - 1))
    lo90, hi90 = round(md - t90 * se, 2), round(md + t90 * se, 2)
    res["diff_t_ci90"] = [lo90, hi90]
    if lo90 >= -margin and hi90 <= margin:
        outcome = "equivalent"
    elif lo90 > margin:
        outcome = "ldh_ahead"
    elif hi90 < -margin:
        outcome = "rival_ahead"
    elif hi90 < 0.0:
        outcome = "inconclusive (rival ahead, by less than the +/-2.0 margin can confirm)"
    else:
        outcome = "inconclusive"
    res["tost_outcome_2pct"] = outcome
    return res


def apply_holm(paired_map):
    if not paired_map:
        return
    pt_h = holm_bonferroni({k: v["p_paired_t"] for k, v in paired_map.items()})
    sf_h = holm_bonferroni({k: v["p_signflip"] for k, v in paired_map.items()})
    for k in paired_map:
        paired_map[k]["p_t_holm"] = pt_h[k]
        paired_map[k]["p_sf_holm"] = sf_h[k]


def make_task_bank(task_kind, seed, d_in=128, n_rules=8):
    """Exact 8-Rule 128D subspace bank for task_kind in {'K2_xor', 'K2_randmap', 'K8'}."""
    rules = make_multirule_128d_bank(n_rules=n_rules, d_in=d_in, seed=seed)
    if task_kind == "K2_xor":
        return rules
    rng = np.random.default_rng(seed + (7777 if task_kind == "K2_randmap" else 8888))
    out = []
    for r in rules:
        rc = dict(r)
        if task_kind == "K2_randmap":
            tt = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
            rng.shuffle(tt)
            rc["action_map"] = tt
        else:
            perm = np.arange(8, dtype=np.int64)
            rng.shuffle(perm)
            rc["action_map"] = perm
        out.append(rc)
    return out


def gen_ep_with_oracle(rules, task_kind="K2_xor", d_in=128, distractor_amp=2.65):
    """Exact 8-Rule generator (4.5x cue energy = 2.12x cue norm) + [T, 6] perfect oracle cue memory."""
    r_idx = int(torch.randint(0, len(rules), (1,)).item())
    rule = rules[r_idx]
    seq, tgt_xor, t_dec, _, cue_times, _, cues = generate_streaming_episode(
        1, rule, d_in=d_in, min_gap=3, max_gap=6, distractor_amp=distractor_amp
    )
    if task_kind == "K2_xor":
        tgt = (1 - tgt_xor) if rule["invert"] else tgt_xor
    else:
        b0 = 1 if float(cues[0][0].item()) > 0 else 0
        b1 = 1 if float(cues[1][0].item()) > 0 else 0
        b2 = 1 if float(cues[2][0].item()) > 0 else 0
        code = (b0 << 2) | (b1 << 1) | b2
        tgt = torch.tensor([int(rule["action_map"][code])], dtype=torch.long)
    T = seq.shape[0]
    oracle = torch.zeros(T, 6, dtype=torch.float32)
    for k in range(3):
        tk = int(cue_times[k])
        sgn = float(cues[k][0].item())
        oracle[tk:, 2 * k if sgn > 0 else 2 * k + 1] = 1.0
    return seq, oracle, tgt, t_dec


class HybridBackpropLDHColumn(nn.Module):
    """
    Exact Hybrid Backprop-LDH column:
      - Keeps LDH's exact W1, 6 binary + 2 graded branches, smooth differentiable 1-step WTA latch gate,
        K=24 oblique pairwise trunks (C_trunk), 50% sparse W2 (col_feat=64), W3, b2, b3, and per-column SFA.
      - Keeps LDH's exact Hab-LTD (-0.24 * dop_ltd * clamp(E_hab_W1, -1.5, 1.5)), latch-rate homeostasis
        (theta_v sliding toward target_latch_ca), and W1 row renormalization (0.92 + 0.08 * 2/norm).
      - Replaces ONLY the feedback-based weight updates (B1_fb, B2_fb, P_W1, E_hebb) with true PyTorch BPTT
        gradients flowing directly through the smooth sigmoid/ReLU/tanh/softmax latch gate.
    """
    def __init__(self, d_in=128, d_pyr=16, B=8, n_graded=2, units_per_col=20, w2_density=0.50, d_out=2):
        super().__init__()
        self.d_in = d_in
        self.d_pyr = d_pyr
        self.B = B
        self.n_graded = n_graded
        self.n_bin = B - n_graded
        self.units_per_col = units_per_col
        self.d2 = d_pyr * units_per_col

        W1 = torch.randn(d_pyr, B, d_in)
        W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)
        self.W1 = nn.Parameter(W1)

        # Homeostatic sliding threshold & latch calcium (non-grad buffers, updated identically to LDH!)
        self.ca_decay = 0.97
        bin_frac = self.n_bin / float(B)
        self.target_latch_ca = (3.0 * bin_frac / 16.0) / (1.0 - self.ca_decay)
        self.register_buffer("theta_v", torch.full((d_pyr, 1), 0.64))
        self.register_buffer("latch_ca", torch.full((d_pyr, 1), self.target_latch_ca))
        self.register_buffer("cable_offset", torch.linspace(0.18, -0.18, B).view(1, 1, B))
        C_trunk = build_oblique_trunk_morphology(B=B, device="cpu")
        self.register_buffer("C_trunk", C_trunk)
        self.K = C_trunk.shape[0]
        self.col_feat_dim = 2 * (B + self.K)

        mask = (torch.rand(d_pyr, units_per_col, self.col_feat_dim) < w2_density).float()
        self.register_buffer("W2_mask", mask)
        fan_in = w2_density * self.col_feat_dim
        self.W2 = nn.Parameter(torch.randn(d_pyr, units_per_col, self.col_feat_dim) * (2.20 / math.sqrt(fan_in)))
        b2_init = torch.linspace(-1.40, -0.30, units_per_col).repeat(d_pyr)
        self.b2 = nn.Parameter(b2_init.clone())
        self.register_buffer("e2_ema", torch.sigmoid(2.2 * b2_init))
        self.W3 = nn.Parameter(torch.randn(d_out, self.d2) * (0.25 / math.sqrt(self.d2)))
        self.b3 = nn.Parameter(torch.zeros(d_out))

    def forward_at_tdec(self, seq_pad, t_decs, return_aux=False, hill_gains=None, gate_hs=None):
        """
        seq_pad: [T_max, Bs, d_in], t_decs: [Bs].
        gate_hs (optional [T_max, Bs]): exact router lock mask (0 before first cue, 1 from first cue onward).
        hill_gains (optional [T_max, Bs]): exact router volley hill_gain for Hab-LTD computation.
        Bit-exact forward pass matching CorticalHypercolumnNetworkV3 (verified < 1e-5 unit test).
        """
        T_max, Bs, _ = seq_pad.shape
        m_bin = seq_pad.new_zeros(Bs, self.d_pyr, self.n_bin)
        m_gr = seq_pad.new_zeros(Bs, self.d_pyr, self.n_graded)
        W1_flat = self.W1.view(self.d_pyr * self.B, self.d_in)
        th = self.theta_v.unsqueeze(0)
        c_off = self.cable_offset[:, :, :self.n_bin]

        u_all = F.linear(seq_pad, W1_flat).view(T_max, Bs, self.d_pyr, self.B)
        v_all = F.relu(u_all)
        d_all = torch.tanh(0.85 * v_all)

        m_at_dec = seq_pad.new_zeros(Bs, self.d_pyr, self.B)
        e_hab_acc = seq_pad.new_zeros(Bs, self.d_pyr, self.B, self.d_in) if return_aux else None
        latched_seq = [] if return_aux else None
        sig2_seq = [] if return_aux else None
        W2_eff = self.W2 * self.W2_mask

        for t in range(T_max):
            gh = gate_hs[t].view(Bs, 1, 1) if gate_hs is not None else 1.0
            v = v_all[t]
            d = d_all[t]
            v_bin = v[:, :, :self.n_bin]
            surprise_open = torch.sigmoid(-4.0 + 15.0 * F.relu(v_bin - th) - 8.0 * m_bin)
            avail = -4.5 * m_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * th)) + c_off - 0.75
            g_bin = gh * surprise_open * torch.sigmoid(3.5 * avail) * torch.clamp(F.softmax(12.0 * avail, dim=-1) * 1.05, 0.0, 1.0)
            m_bin = (1.0 - g_bin) * (0.9985 * m_bin) + g_bin * d[:, :, :self.n_bin]

            v_gr = v[:, :, self.n_bin:]
            gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
            m_gr = torch.clamp(0.9985 * m_gr + gh * (0.22 * gr_drive), 0.0, 1.8)

            if return_aux:
                with torch.no_grad():
                    active = (t <= t_decs).float()
                    gh_s = (gate_hs[t] if gate_hs is not None else torch.ones(Bs)) * active
                    latched_seq.append((gh_s, (g_bin.detach() > 0.30).float().sum(dim=-1, keepdim=True)))
                    if hill_gains is not None:
                        hg_t = hill_gains[t] * gh_s
                        x_t = seq_pad[t]
                        xn = x_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        hab_tag = (hg_t.view(Bs, 1, 1, 1) * v.detach().unsqueeze(-1)) * (x_t / (xn + 1.0)).view(Bs, 1, 1, self.d_in)
                        e_hab_acc = torch.where(active.view(Bs, 1, 1, 1) > 0.5, 0.992 * e_hab_acc + hab_tag, e_hab_acc)
                    # Exact per-step sig2 for e2_ema matching CorticalHypercolumnNetworkV3
                    mc_t = torch.cat([torch.tanh(2.5 * m_bin.detach()), torch.tanh(0.80 * m_gr.detach())], dim=-1)
                    ht_t = torch.sigmoid(4.5 * (torch.matmul(mc_t, self.C_trunk.T) - 1.35))
                    s3_t = torch.cat([mc_t, ht_t], dim=-1)
                    cf_t = torch.cat([s3_t, torch.roll(s3_t, shifts=-1, dims=1)], dim=-1)
                    vb2_t = torch.einsum("puc,bpc->bpu", W2_eff.detach(), cf_t).reshape(Bs, self.d2) + self.b2.detach()
                    sig2_seq.append((gh_s, torch.sigmoid(2.2 * vb2_t)))

            hit = (t_decs == t)
            if hit.any():
                m_cur = torch.cat([m_bin, m_gr], dim=-1)
                m_at_dec = torch.where(hit.view(Bs, 1, 1), m_cur, m_at_dec)

        m_clean = torch.cat([
            torch.tanh(2.5 * m_at_dec[:, :, :self.n_bin]),
            torch.tanh(0.80 * m_at_dec[:, :, self.n_bin:]),
        ], dim=-1)
        h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, self.C_trunk.T) - 1.35))
        soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
        col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)
        vb2 = torch.einsum("puc,bpc->bpu", W2_eff, col_feats).reshape(Bs, self.d2) + self.b2
        sig2 = torch.sigmoid(2.2 * vb2)
        sfa2_col = (sig2 - self.e2_ema.unsqueeze(0)).view(Bs, self.d_pyr, self.units_per_col)
        e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(Bs, self.d2)
        logits_raw = F.linear(e2, self.W3, self.b3)
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if self.training else logits_raw
        if return_aux:
            return logits, sig2_seq, e_hab_acc, latched_seq
        return logits, None

    @torch.no_grad()
    def apply_ldh_auxiliary_updates(self, sig2_seq, e_hab_acc, latched_seq, t_decs, dop_ltd_vec):
        """Exact per-step LDH Hab-LTD, latch-rate homeostasis (theta_v), e2_ema, and W1 row renormalization."""
        Bs = t_decs.shape[0]
        # 1. Exact per-step homeostasis & e2_ema updates (matching CorticalHypercolumnNetworkV3)
        for bi in range(Bs):
            td_i = int(t_decs[bi].item())
            for t in range(td_i + 1):
                gh_s, lc_t = latched_seq[t]
                g_val = float(gh_s[bi].item())
                if g_val > 0.0:
                    self.latch_ca.mul_(1.0 - g_val * (1.0 - self.ca_decay)).add_(g_val * lc_t[bi])
                    self.theta_v.add_(0.00025 * g_val * (self.latch_ca - self.target_latch_ca)).clamp_(0.35, 2.40)
                    _, s2_t = sig2_seq[t]
                    a_ema = 0.015 * g_val
                    self.e2_ema.mul_(1.0 - a_ema).add_(a_ema * s2_t[bi])
        # 2. Exact Hab-LTD on negative RPE episodes
        hab_update = (-0.24 * (dop_ltd_vec.view(Bs, 1, 1, 1) * torch.clamp(e_hab_acc, -1.5, 1.5))).sum(dim=0)
        self.W1.data.add_(hab_update)
        # 3. Exact W1 row renormalization & weight clamps matching LDH
        w_norms = self.W1.data.norm(dim=-1, keepdim=True) + 1e-6
        self.W1.data.mul_(0.92 + 0.08 * (2.0 / w_norms)).clamp_(-3.5, 3.5)
        self.W2.data.mul_(self.W2_mask).clamp_(-4.5, 4.5)


class Suite4RoutedNet(FastRoutedGRUHypercolumns):
    """
    Identical v3.3 subspace router & write protection on raw 128D x_t.
    Supports arch in {'hybrid_bp_ldh', 'pure_bp_ldh', 'gru', 'brc', 'oracle_gru', 'oracle_mlp'},
    K in {2, 8}, and signal in {'ldh_pg', 'reward_likelihood'}.
    """
    def __init__(self, d_in=128, n_hyper=38, K=2, arch="hybrid_bp_ldh", d_hid=48, lr=1e-2, signal="ldh_pg", col_batch=4, n_passes=1, seed=0):
        self.K = int(K)
        self.arch = arch
        self.n_passes = int(n_passes)
        self.use_oracle = arch.startswith("oracle_")
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
        self.r_bar_col = np.zeros(n_hyper, dtype=np.float32)
        self.dop_scale_col = np.ones(n_hyper, dtype=np.float32)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            if self.arch == "hybrid_bp_ldh":
                c = HybridBackpropLDHColumn(self.d_in, d_out=self.K)
            elif self.arch == "pure_bp_ldh":
                c = BackpropLDHColumn(self.d_in, d_out=self.K)
            elif self.arch == "oracle_mlp":
                c = OracleMLPColumn(6, self.d_hid, self.K)
            elif self.arch == "oracle_gru":
                c = BatchedGRUColumn(6, self.d_hid, self.K)
            elif self.arch == "brc":
                c = BRCColumn(self.d_in, self.d_hid, self.K)
            else:
                c = BatchedGRUColumn(self.d_in, self.d_hid, self.K)
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr)
        return self.cols[h], self.opts[h]

    def _detect_cues_and_hill(self, seq_np, t_dec, train=False):
        xs = seq_np[: t_dec + 1]
        es = np.einsum("td,td->t", xs, xs) + 1.0
        cues = []
        hgs = np.zeros(seq_np.shape[0], dtype=np.float32)
        ghs = np.zeros(seq_np.shape[0], dtype=np.float32)
        locked = False
        for t in range(t_dec + 1):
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
            if locked:
                ghs[t] = 1.0
        return cues, hgs, ghs

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        B = len(buf)
        feat_d = 6 if self.use_oracle else self.d_in
        T_max = max(item[0].shape[0] for item in buf)
        S = torch.zeros(T_max, B, feat_d, dtype=torch.float32)
        HG = torch.zeros(T_max, B, dtype=torch.float32)
        GH = torch.zeros(T_max, B, dtype=torch.float32)
        t_decs = torch.zeros(B, dtype=torch.long)
        tgts = torch.zeros(B, dtype=torch.long)
        for bi, (inp, hg_np, gh_np, td, tg) in enumerate(buf):
            S[: inp.shape[0], bi] = inp
            HG[: hg_np.shape[0], bi] = torch.from_numpy(hg_np)
            GH[: gh_np.shape[0], bi] = torch.from_numpy(gh_np)
            t_decs[bi] = td
            tgts[bi] = tg

        col.train()
        with torch.enable_grad():
            with torch.no_grad():
                if self.arch == "hybrid_bp_ldh":
                    lg0, _ = col.forward_at_tdec(S, t_decs, gate_hs=GH)
                else:
                    lg0, _ = col.forward_at_tdec(S, t_decs)
                p0 = F.softmax(lg0, dim=-1)
                acts = torch.multinomial(p0, 1).squeeze(-1)
                correct = (acts == tgts).float()
                rews = correct * 2.0 - 1.0
                rb = float(self.r_bar_col[h_a])
                ds = float(self.dop_scale_col[h_a])
                dops, dop_ltds = [], []
                for ri in rews.tolist():
                    d = ri - rb
                    dn = max(-1.5, min(1.5, d / ds))
                    dops.append(dn)
                    dop_ltds.append(max(0.0, -dn))
                    rb = 0.96 * rb + 0.04 * ri
                    ds = 0.95 * ds + 0.05 * max(0.25, abs(d))
                self.r_bar_col[h_a] = rb
                self.dop_scale_col[h_a] = ds
                dop_t = torch.tensor(dops, dtype=torch.float32)
                dop_ltd_t = torch.tensor(dop_ltds, dtype=torch.float32)

            aux_cache = None
            for p_idx in range(self.n_passes):
                opt.zero_grad(set_to_none=True)
                if self.arch == "hybrid_bp_ldh" and p_idx == 0:
                    lg, sig2_det, e_hab_acc, latched_cnt = col.forward_at_tdec(S, t_decs, return_aux=True, hill_gains=HG, gate_hs=GH)
                    aux_cache = (sig2_det, e_hab_acc, latched_cnt)
                elif self.arch == "hybrid_bp_ldh":
                    lg, _ = col.forward_at_tdec(S, t_decs, gate_hs=GH)
                else:
                    lg, _ = col.forward_at_tdec(S, t_decs)
                if self.signal == "ldh_pg":
                    logp = F.log_softmax(lg, dim=-1).gather(1, acts.unsqueeze(1)).squeeze(1)
                    loss = -(logp * dop_t).mean()
                elif self.signal == "reward_likelihood":
                    probs = F.softmax(lg, dim=-1)
                    pa = probs.gather(1, acts.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0 - 1e-6)
                    loss = -(correct * torch.log(pa) + (1.0 - correct) * torch.log(1.0 - pa)).mean()
                else:
                    raise ValueError(self.signal)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                opt.step()

            if self.arch == "hybrid_bp_ldh" and aux_cache is not None:
                col.apply_ldh_auxiliary_updates(aux_cache[0], aux_cache[1], aux_cache[2], t_decs, dop_ltd_t)

    def eval_isolated(self, rules, task_kind="K2_xor", n_eval=800, eval_seed=999000):
        corr = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(eval_seed)
            with torch.no_grad():
                for _ in range(n_eval):
                    seq, o_seq, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=self.d_in, distractor_amp=2.65)
                    sq = seq[:, 0]
                    cues, _, ghs = self._detect_cues_and_hill(sq.numpy(), td, train=False)
                    h_a, _ = self._route(cues, train=False)
                    if self.cols[h_a] is None:
                        corr += int(0 == int(tgt[0].item()))
                        continue
                    col = self.cols[h_a]
                    col.eval()
                    inp = o_seq if self.use_oracle else sq
                    if self.arch == "hybrid_bp_ldh":
                        lg, _ = col.forward_at_tdec(inp.unsqueeze(1), torch.tensor([td], dtype=torch.long), gate_hs=torch.from_numpy(ghs).unsqueeze(1))
                    else:
                        lg, _ = col.forward_at_tdec(inp.unsqueeze(1), torch.tensor([td], dtype=torch.long))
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
            seq, o_seq, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues, hgs, ghs = self._detect_cues_and_hill(sq.numpy(), td, train=True)
            h_a, routed = self._route(cues, train=True)
            if routed:
                h_home = self._home_column(cues, h_a)
                if h_home == h_a:
                    inp = o_seq if self.use_oracle else sq
                    self._bufs[h_a].append((inp, hgs, ghs, td, int(tgt[0].item())))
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


def verify_forward_pass_equivalence():
    """Unit test: identical weights & inputs -> CorticalHypercolumnNetworkV3 and HybridBackpropLDHColumn match < 1e-5."""
    torch.manual_seed(42)
    rules = make_task_bank("K2_xor", seed=42)
    seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind="K2_xor")
    m_ldh = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    col = HybridBackpropLDHColumn(128, d_out=2)
    with torch.no_grad():
        col.W1.copy_(m_ldh.W1[0, 0])
        col.theta_v.copy_(m_ldh.theta_v[0, 0])
        col.W2_mask.copy_(m_ldh.W2_mask[0, 0])
        col.W2.copy_(m_ldh.W2[0, 0])
        col.b2.copy_(m_ldh.b2[0, 0])
        col.e2_ema.copy_(m_ldh.e2_ema[0, 0])
        col.W3.copy_(m_ldh.W3[0, 0])
        col.b3.copy_(m_ldh.b3[0, 0])
        # Compute LDH logits directly using its exact eval forward loop (H=1 -> gate_h = 1.0)
        m_ldh.m1.zero_()
        m_ldh.c_sahp.zero_()
        # Run through CorticalHypercolumnNetworkV3's own step math to capture logits_raw at td
        m_ldh.run_episode(seq, tgt, td, train=False)
        # Re-read logits_raw from m_ldh's state at td by running to td
        m_ldh.m1.zero_()
        m_ldh.c_sahp.zero_()
        m_ldh.run_episode(seq[: td + 1], tgt, td, train=False)
        m_clean = torch.cat([torch.tanh(2.5 * m_ldh.m1[:, :, :6]), torch.tanh(0.80 * m_ldh.m1[:, :, 6:])], dim=-1)
        h_tr = torch.sigmoid(4.5 * (torch.matmul(m_clean, m_ldh.C_trunk.T) - 1.35))
        s3 = torch.cat([m_clean, h_tr], dim=-1)
        cf = torch.cat([s3, torch.roll(s3, shifts=-1, dims=1)], dim=-1)
        vb2 = torch.matmul(m_ldh.W2[0, 0], cf[0].unsqueeze(-1)).squeeze(-1).reshape(1, m_ldh.d2) + m_ldh.b2[0, 0]
        s2 = torch.sigmoid(2.2 * vb2)
        sfa = (s2 - m_ldh.e2_ema[0, 0]).view(1, 16, 20)
        e2 = (sfa - sfa.mean(dim=-1, keepdim=True)).reshape(1, m_ldh.d2)
        lg_ldh = F.linear(e2, m_ldh.W3[0, 0], m_ldh.b3[0, 0])
        col.eval()
        lg_bp, _ = col.forward_at_tdec(seq[:, 0].unsqueeze(1), torch.tensor([td], dtype=torch.long), gate_hs=torch.ones(seq.shape[0], 1))
        diff = float((lg_ldh - lg_bp).abs().max().item())
        assert diff < 1e-5, f"Forward pass mismatch: {diff}"
    return diff


def worker_ldh_fresh(args):
    task_kind, mults, seed = args
    K = 8 if task_kind == "K8" else 2
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        w2_density=0.50, r_rank=3, d3=K, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    ck_eps = {4800 * ml: f"{ml}x" for ml in sorted(mults)}
    if task_kind == "K2_xor":
        ck_eps[2400] = "300_epr"
        ck_eps[3200] = "400_epr"
    max_ep = max(ck_eps.keys())
    curve = {}
    for ep in range(1, max_ep + 1):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in ck_eps:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(999000 + seed * 100 + ep)
                corr = 0.0
                for _ in range(800):
                    es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind, d_in=128, distractor_amp=2.65)
                    corr += run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0]
                curve[ck_eps[ep]] = round(100.0 * corr / 800, 2)
    return {"task_kind": task_kind, "seed": seed, "curve": curve, "wall_s": round(time.time() - t0, 1)}


def worker_s4(args):
    tag, task_kind, arch, mults, sig, h, lr, B, npa, seed, n_eval = args
    K = 8 if task_kind == "K8" else 2
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = Suite4RoutedNet(128, 38, K=K, arch=arch, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    extra = {2400: "300_epr", 3200: "400_epr"} if (task_kind == "K2_xor" and arch == "hybrid_bp_ldh" and n_eval == 800) else None
    curve = m.train_and_eval_ck(rules, task_kind, mults, n_eval=n_eval, eval_seed=999000 + seed * 100, extra_eps=extra)
    return {"tag": tag, "seed": seed, "curve": curve, "wall_s": round(time.time() - t0, 1)}


def two_stage_tune(ex, tune_groups, stage1_seeds, stage2_seeds, t0, label):
    """
    Stage 1 on stage1_seeds (9501..9503), auto-extend lr to {0.15, 0.20} if winner hits 0.10,
    then Stage 2 re-test of top-3 configs on stage2_seeds (9504..9506) -> pick by 6-seed mean.
    """
    jobs1 = [(*c, s, 400) for cfgs in tune_groups.values() for c in cfgs for s in stage1_seeds]
    print(f"\n[{label} Stage 1] {len(jobs1)} jobs on {stage1_seeds}...", flush=True)
    res1 = []
    for idx, f in enumerate(concurrent.futures.as_completed([ex.submit(worker_s4, j) for j in jobs1]), 1):
        res1.append(f.result())
        if idx % 80 == 0 or idx == len(jobs1):
            print(f"  {label} Stage 1 progress: {idx}/{len(jobs1)} ({time.time()-t0:.0f}s)", flush=True)

    full_grid = {}
    ext_groups = {}
    for gkey, cfgs in tune_groups.items():
        scores = {}
        for c in cfgs:
            scores[c[0]] = round(float(np.mean([r["curve"]["1x"] for r in res1 if r["tag"] == c[0]])), 2)
        full_grid[gkey] = scores
        best_c = max(cfgs, key=lambda c: scores[c[0]])
        # Auto-extend lr if winner sits at 0.10 boundary
        if abs(best_c[6] - 0.10) < 1e-6:
            ext_cfgs = [
                (f"{gkey}_h{best_c[5]}_lr{xlr}_B{best_c[7]}", best_c[1], best_c[2], best_c[3], best_c[4], best_c[5], xlr, best_c[7], best_c[8])
                for xlr in [0.15, 0.20]
            ]
            ext_groups[gkey] = ext_cfgs
            tune_groups[gkey] = cfgs + ext_cfgs

    if ext_groups:
        ejobs = [(*c, s, 400) for cfgs in ext_groups.values() for c in cfgs for s in stage1_seeds]
        print(f"  [{label} Auto-Extend lr=0.15,0.20] {len(ejobs)} jobs for {list(ext_groups.keys())}...", flush=True)
        eres = list(ex.map(worker_s4, ejobs))
        res1.extend(eres)
        for gkey, cfgs in ext_groups.items():
            for c in cfgs:
                full_grid[gkey][c[0]] = round(float(np.mean([r["curve"]["1x"] for r in res1 if r["tag"] == c[0]])), 2)

    # Stage 2: re-test top-3 configs per group on stage2_seeds (9504..9506)
    top3_map = {}
    jobs2 = []
    for gkey, cfgs in tune_groups.items():
        ranked = sorted(cfgs, key=lambda c: full_grid[gkey][c[0]], reverse=True)[:3]
        top3_map[gkey] = ranked
        for c in ranked:
            for s in stage2_seeds:
                jobs2.append((*c, s, 400))
    print(f"[{label} Stage 2 Top-3 Confirmation] {len(jobs2)} jobs on {stage2_seeds}...", flush=True)
    res2 = list(ex.map(worker_s4, jobs2))

    winners = {}
    top3_summary = {}
    for gkey, ranked in top3_map.items():
        s6 = {}
        for c in ranked:
            v1 = [r["curve"]["1x"] for r in res1 if r["tag"] == c[0]]
            v2 = [r["curve"]["1x"] for r in res2 if r["tag"] == c[0]]
            s6[c[0]] = round(float(np.mean(v1 + v2)), 2)
        top3_summary[gkey] = s6
        best_c = max(ranked, key=lambda c: s6[c[0]])
        winners[gkey] = best_c
        print(f"  [6-SEED WINNER {gkey:34s}] {best_c[0]:48s} -> 6-seed={s6[best_c[0]]:6.2f}% (s1={full_grid[gkey][best_c[0]]:6.2f}%)", flush=True)
    return winners, full_grid, top3_summary


def main():
    t0 = time.time()
    fwd_diff = verify_forward_pass_equivalence()
    print(f"[UNIT TEST PASS] Forward-pass max abs logit diff (LDH vs Hybrid BP-LDH) = {fwd_diff:.2e} (< 1e-5)", flush=True)

    s1_seeds = [9501, 9502, 9503]
    s2_seeds = [9504, 9505, 9506]
    fresh_n20 = list(range(12001, 12021))
    fresh_n10 = list(range(12001, 12011))
    print("=" * 118, flush=True)
    print("PRE-REGISTERED SUITE 4 (FINAL v2): FRESH SEEDS 12001..12020 (n=20 PRIMARY XOR & 1st SEC RANDMAP) + n=10 SEC", flush=True)
    print("=" * 118, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        # 1. Fresh-seed LDH references (n=20 for K2_xor and K2_randmap, n=10 for K8)
        print("\n[Phase 1] Fresh-seed LDH references (K2_xor n=20, K2_randmap n=20, K8 n=10)...", flush=True)
        ldh_jobs = (
            [("K2_xor", [1, 2], s) for s in fresh_n20]
            + [("K2_randmap", [1, 4], s) for s in fresh_n20]
            + [("K8", [1, 4], s) for s in fresh_n10]
        )
        ldh_res = list(ex.map(worker_ldh_fresh, ldh_jobs))
        ldh_xor_300_n20 = [r["curve"]["300_epr"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_xor"], key=lambda x: x["seed"])]
        ldh_xor_400_n20 = [r["curve"]["400_epr"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_xor"], key=lambda x: x["seed"])]
        ldh_xor_1x_n20 = [r["curve"]["1x"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_xor"], key=lambda x: x["seed"])]
        ldh_xor_2x_n20 = [r["curve"]["2x"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_xor"], key=lambda x: x["seed"])]
        ldh_xor_1x_n10 = ldh_xor_1x_n20[:10]
        ldh_rm_1x_n20 = [r["curve"]["1x"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_randmap"], key=lambda x: x["seed"])]
        ldh_rm_4x_n20 = [r["curve"]["4x"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K2_randmap"], key=lambda x: x["seed"])]
        ldh_k8_1x_n10 = [r["curve"]["1x"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K8"], key=lambda x: x["seed"])]
        ldh_k8_4x_n10 = [r["curve"]["4x"] for r in sorted([x for x in ldh_res if x["task_kind"] == "K8"], key=lambda x: x["seed"])]
        print(f"  Fresh LDH K2_xor     (n=20): 1x={np.mean(ldh_xor_1x_n20):.2f}% | 2x={np.mean(ldh_xor_2x_n20):.2f}%", flush=True)
        print(f"  Fresh LDH K2_randmap (n=20): 1x={np.mean(ldh_rm_1x_n20):.2f}% | 4x={np.mean(ldh_rm_4x_n20):.2f}%", flush=True)
        print(f"  Fresh LDH K8         (n=10): 1x={np.mean(ldh_k8_1x_n10):.2f}% | 4x={np.mean(ldh_k8_4x_n10):.2f}%", flush=True)

        # 2. Tune Raw arms:
        #    - K2_xor: Hybrid BP-LDH (primary), Pure BP-LDH, BRC, GRU
        #    - K2_randmap (first secondary): Hybrid BP-LDH, GRU
        raw_groups = {}
        for arch in ["hybrid_bp_ldh", "pure_bp_ldh", "brc", "gru"]:
            hs = [0] if arch.endswith("bp_ldh") else [48, 64]
            for sig in ["ldh_pg", "reward_likelihood"]:
                g1 = f"K2_xor_raw_{arch}_{sig}_1p"
                raw_groups[g1] = [
                    (f"{g1}_h{h}_lr{lr}_B{B}", "K2_xor", arch, [1], sig, h, lr, B, 1)
                    for h in hs for lr in [0.003, 0.01, 0.03, 0.06, 0.10] for B in [1, 4, 16]
                ]
                if arch in ("hybrid_bp_ldh", "brc", "gru"):
                    g4 = f"K2_xor_raw_{arch}_{sig}_4p"
                    raw_groups[g4] = [
                        (f"{g4}_h{h}_lr{lr}_B{B}", "K2_xor", arch, [1], sig, h, lr, B, 4)
                        for h in hs for lr in [0.003, 0.01, 0.03, 0.06, 0.10] for B in [8, 16]
                    ]
        for arch in ["hybrid_bp_ldh", "gru"]:
            hs = [0] if arch == "hybrid_bp_ldh" else [48, 64]
            for sig in ["ldh_pg", "reward_likelihood"]:
                g1 = f"K2_randmap_raw_{arch}_{sig}_1p"
                raw_groups[g1] = [
                    (f"{g1}_h{h}_lr{lr}_B{B}", "K2_randmap", arch, [1], sig, h, lr, B, 1)
                    for h in hs for lr in [0.003, 0.01, 0.03, 0.06, 0.10] for B in [1, 4, 16]
                ]
                g4 = f"K2_randmap_raw_{arch}_{sig}_4p"
                raw_groups[g4] = [
                    (f"{g4}_h{h}_lr{lr}_B{B}", "K2_randmap", arch, [1], sig, h, lr, B, 4)
                    for h in hs for lr in [0.003, 0.01, 0.03, 0.06, 0.10] for B in [8, 16]
                ]
        raw_winners, raw_grid, raw_top3 = two_stage_tune(ex, raw_groups, s1_seeds, s2_seeds, t0, "RAW")

        # 3. Tune Oracle MLP & Oracle GRU on BOTH K2_xor and K8 (exact 8-Rule generator)
        oracle_groups = {}
        for tk in ["K2_xor", "K8"]:
            for arch in ["oracle_mlp", "oracle_gru"]:
                for sig in ["ldh_pg", "reward_likelihood"]:
                    g1 = f"{tk}_{arch}_{sig}_1p"
                    oracle_groups[g1] = [
                        (f"{g1}_h{h}_lr{lr}_B{B}", tk, arch, [1], sig, h, lr, B, 1)
                        for h in [48, 64] for lr in [0.003, 0.01, 0.03, 0.06, 0.10] for B in [1, 4, 16]
                    ]
                    if arch == "oracle_gru" and sig == "reward_likelihood":
                        g4 = f"{tk}_{arch}_{sig}_4p"
                        oracle_groups[g4] = [
                            (f"{g4}_h{h}_lr{lr}_B{B}", tk, arch, [1], sig, h, lr, B, 4)
                            for h in [48, 64] for lr in [0.01, 0.02, 0.06, 0.10] for B in [8, 16]
                        ]
        oracle_winners, oracle_grid, oracle_top3 = two_stage_tune(ex, oracle_groups, s1_seeds, s2_seeds, t0, "ORACLE")

        # 4. Fresh blind evaluation
        blind_jobs = []
        for gkey, c in raw_winners.items():
            seeds_use = fresh_n20 if "hybrid_bp_ldh" in gkey else fresh_n10
            for s in seeds_use:
                blind_jobs.append((gkey, c[1], c[2], [1, 4], c[4], c[5], c[6], c[7], c[8], s, 800))
        for gkey, c in oracle_winners.items():
            for s in fresh_n10:
                blind_jobs.append((gkey, c[1], c[2], [1], c[4], c[5], c[6], c[7], c[8], s, 800))

        print(f"\n[Phase 4] Fresh-seed blind eval ({len(blind_jobs)} jobs: n=20 Hybrid BP-LDH, n=10 secondary)...", flush=True)
        bres = []
        for idx, f in enumerate(concurrent.futures.as_completed([ex.submit(worker_s4, j) for j in blind_jobs]), 1):
            bres.append(f.result())
            if idx % 30 == 0 or idx == len(blind_jobs):
                print(f"  Phase 4 progress: {idx}/{len(blind_jobs)} ({time.time()-t0:.0f}s)", flush=True)

    raw_sum, primary_test, sec_xor_p, sec_rm_p, sub_ceiling_p = {}, {}, {}, {}, {}
    for gkey in raw_winners:
        rr = sorted([x for x in bres if x["tag"] == gkey], key=lambda x: x["seed"])
        keys_avail = [mk for mk in ["300_epr", "400_epr", "1x", "4x"] if mk in rr[0]["curve"]]
        raw_sum[gkey] = {mk: summarize_exact_t([r["curve"][mk] for r in rr]) for mk in keys_avail}
        if gkey.startswith("K2_xor_"):
            ref = ldh_xor_1x_n20 if "hybrid_bp_ldh" in gkey else ldh_xor_1x_n10
            pt = paired_with_tost(ref, [r["curve"]["1x"] for r in rr], margin=2.0)
            if gkey == "K2_xor_raw_hybrid_bp_ldh_ldh_pg_1p":
                primary_test[gkey] = pt
            else:
                sec_xor_p[gkey] = pt
            if "300_epr" in keys_avail:
                sub_ceiling_p[f"{gkey}_300epr"] = paired_with_tost(ldh_xor_300_n20, [r["curve"]["300_epr"] for r in rr], margin=2.0)
                sub_ceiling_p[f"{gkey}_400epr"] = paired_with_tost(ldh_xor_400_n20, [r["curve"]["400_epr"] for r in rr], margin=2.0)
        else:
            ref = ldh_rm_1x_n20 if "hybrid_bp_ldh" in gkey else ldh_rm_1x_n20[:10]
            sec_rm_p[gkey] = paired_with_tost(ref, [r["curve"]["1x"] for r in rr], margin=2.0)
    apply_holm(sec_xor_p)
    apply_holm(sec_rm_p)
    apply_holm(sub_ceiling_p)

    oracle_sum, sec_orc_k2, sec_orc_k8 = {}, {}, {}
    for gkey in oracle_winners:
        rr = sorted([x for x in bres if x["tag"] == gkey], key=lambda x: x["seed"])
        vals = [r["curve"]["1x"] for r in rr]
        oracle_sum[gkey] = summarize_exact_t(vals)
        if gkey.startswith("K2_"):
            sec_orc_k2[gkey] = paired_with_tost(ldh_xor_1x_n10, vals, margin=2.0)
        else:
            sec_orc_k8[gkey] = paired_with_tost(ldh_k8_1x_n10, vals, margin=2.0)
    apply_holm(sec_orc_k2)
    apply_holm(sec_orc_k8)

    out = {
        "protocol_file": "configs/protocol_rev_suite4_fresh12001.json",
        "forward_pass_equivalence_max_abs_diff": fwd_diff,
        "primary_fresh_seeds_n20": fresh_n20,
        "secondary_fresh_seeds_n10": fresh_n10,
        "ldh_fresh_ref": {
            "K2_xor_300epr_n20": summarize_exact_t(ldh_xor_300_n20),
            "K2_xor_400epr_n20": summarize_exact_t(ldh_xor_400_n20),
            "K2_xor_1x_n20": summarize_exact_t(ldh_xor_1x_n20),
            "K2_xor_2x_n20": summarize_exact_t(ldh_xor_2x_n20),
            "K2_randmap_1x_n20": summarize_exact_t(ldh_rm_1x_n20),
            "K2_randmap_4x_n20": summarize_exact_t(ldh_rm_4x_n20),
            "K8_1x_n10": summarize_exact_t(ldh_k8_1x_n10),
            "K8_4x_n10": summarize_exact_t(ldh_k8_4x_n10),
        },
        "primary_comparison_n20": primary_test,
        "sub_ceiling_secondary_300_400epr_n20": sub_ceiling_p,
        "raw_selected": {k: v[0] for k, v in raw_winners.items()},
        "raw_top3_6seed": raw_top3,
        "raw_full_tuning_grid": raw_grid,
        "raw_blind": raw_sum,
        "secondary_raw_xor_paired_1x": sec_xor_p,
        "secondary_raw_randmap_paired_1x": sec_rm_p,
        "oracle_selected": {k: v[0] for k, v in oracle_winners.items()},
        "oracle_top3_6seed": oracle_top3,
        "oracle_full_tuning_grid": oracle_grid,
        "oracle_blind_n10": oracle_sum,
        "secondary_oracle_paired_K2": sec_orc_k2,
        "secondary_oracle_paired_K8": sec_orc_k8,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rev_suite4_fresh12001_prereg.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== SUITE 4 FRESH BLIND SUMMARY (12001..12020) ===", flush=True)
    print(f"  LDH K2_xor (n=20): 1x={out['ldh_fresh_ref']['K2_xor_1x_n20']['mean']:.2f}% | K2_randmap (n=20): 1x={out['ldh_fresh_ref']['K2_randmap_1x_n20']['mean']:.2f}% | K8 (n=10): 1x={out['ldh_fresh_ref']['K8_1x_n10']['mean']:.2f}%", flush=True)
    for gkey, d in raw_sum.items():
        pt = primary_test[gkey] if gkey in primary_test else (sec_xor_p[gkey] if gkey in sec_xor_p else sec_rm_p[gkey])
        tag = "[PRIMARY n=20]" if gkey in primary_test else "[SEC]"
        print(f"  {tag:14s} {gkey:42s}: 1x={d['1x']['mean']:5.2f}% 4x={d['4x']['mean']:5.2f}% | diff={pt['mean_diff']:+6.2f}% 90%CI={pt['diff_t_ci90']} -> {pt['tost_outcome_2pct']}", flush=True)
    for gkey, st in oracle_sum.items():
        pt = sec_orc_k2[gkey] if gkey.startswith("K2_") else sec_orc_k8[gkey]
        print(f"  [ORACLE n=10]  {gkey:42s}: 1x={st['mean']:5.2f}% | diff={pt['mean_diff']:+6.2f}% 90%CI={pt['diff_t_ci90']} -> {pt['tost_outcome_2pct']} p_t_h={pt['p_t_holm']:.2e}", flush=True)
    print(f"\nSaved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
