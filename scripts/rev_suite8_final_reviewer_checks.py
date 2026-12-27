"""
Pre-Registered Suite 8 - Mechanistic and Scaling Closure Checks (Fresh Seed Block 16001..16020)
==============================================================================================
Committed to git BEFORE executing any 16001..16020 seed. Frozen v3.3 kernel is untouched.

Checks & Pre-Registered Decision Rules:
  8.1 Tonic e3_rate ablation in original LDH (n=20 fresh 16001..16020, 128D 8-Rule 1x XOR & RM):
      Compare ldh_orig_pg (with e3_rate) vs ldh_pure_pg_no_e3 (ablation_flags=16|64, no e3_rate)
      vs ldh_likelihood (alpha=1.5).
      - If removing e3_rate drops 1x parity significantly (>2 pts, p_t < 0.05), the tonic term
        explains why original LDH survived confident mistakes where pure-PG Hybrid stalled.
      - If it stays equivalent within +/-2 pts, local PG beats backprop PG even without e3_rate.

  8.2 Matched-clip Hybrid BP-LDH (reward_likelihood, straight-through 1.50*tanh clip matching LDH):
      Tune lr in {0.001, 0.003, 0.01, 0.03} x B in {1, 4} on 9501..9503 + top-3 on 9504..9506
      (all Stage 1 & Stage 2 means saved). Evaluate paired n=20 on 16001..16020 at 300, 400, 600 epr
      parity and 600 epr random maps vs LDH-likelihood.
      - Keep "ahead early" ONLY if LDH-likelihood leads matched-clip Hybrid by >2 pts (p_t_holm < 0.05)
        at 300 or 400 epr; otherwise report that matching clip Jacobian handling closes the early gap.

  8.3 Full scope of LDH-likelihood + Gate (a) Routed BRC on 100-Shift Continual XOR:
      (a) All 6 Shepard et al. (1961) balanced 3-cue types (n=10 fresh 16001..16010, 4x, 80 rules/class).
      (b) Multi-action scaling K in {4, 8, 16} (n=5 fresh 16001..16005, clean 4.5x Test A, 1x/4x/8x),
          testing default 1.50 tanh clip AND wider 3.50 tanh clip (ablation_flags=16|128) on K=16.
      (c) 48D 100-Shift Continual XOR (1x = 450 eps/shift, n=10 fresh 16001..16010):
          original LDH (H=32, H=1), LDH-likelihood (H=32, H=1), and Gate (a) Routed BRC (H=32, 1x,
          reward_likelihood, tuned on 9501..9503 over lr in {0.003, 0.01, 0.03} x B in {1, 4}),
          measuring Shift 0, Q1, Q4, Novel Q4, in-capacity revisit savings, and post-capacity retention.

  8.4 Gate (a) GRU upper-LR grid extension (lr in {0.03, 0.06, 0.10} x h in {48, 64} x B in {4, 8, 16}
      for 4-pass and B in {1, 4, 16} for 1-pass on 9501..9506, saving full Stage 1 & Stage 2 grids,
      followed by n=10 fresh 16001..16010 blind evaluation of winners).
"""

import concurrent.futures
import ctypes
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
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
from dendritic_learning.benchmarks.continual_shifts import build_lifetime_shift_schedule, generate_shift_episode
from dendritic_learning.stats_utils import summarize_exact_t
from rev_suite4_fresh12001_prereg import (
    HybridBackpropLDHColumn, Suite4RoutedNet, make_task_bank, gen_ep_with_oracle,
    paired_with_tost, apply_holm
)
from rev_suite5_distractor_sweep_and_4p5x_testa import generate_multiaction_ep_scaled
from rev_suite7_final_4checks_fresh15001 import EnergyGatedRoutedNet
from rev_diag_boolean6_and_thetav import enumerate_6_balanced_classes, gen_ep_fixed_code
from s2_p4a_scaling_probe import make_multirule_128d_bank
from v33_diag_test_a_k16_and_plateau import make_diag_bank

_RL_LIB = None


def _get_rl_lib():
    global _RL_LIB
    if _RL_LIB is None:
        csrc = ROOT / "csrc"
        exts = (".dll", ".so", ".dylib") if sys.platform == "win32" else (".so", ".dylib", ".dll")
        lib_path = next((csrc / f"dendritic_v3_rl_kernel{e}" for e in exts if (csrc / f"dendritic_v3_rl_kernel{e}").exists()), None)
        if lib_path is None:
            raise FileNotFoundError(f"Compiled C++ kernel 'dendritic_v3_rl_kernel' not found in {csrc}. See README.md.")
        _RL_LIB = ctypes.CDLL(str(lib_path), winmode=0) if sys.platform == "win32" else ctypes.CDLL(str(lib_path))
        fn = _RL_LIB.dendritic_v3_run_episode
        fn.restype = None
        fn.argtypes = [ctypes.c_int] * 19 + [ctypes.c_float] * 6 + [ctypes.c_void_p] * 44
    return _RL_LIB


def run_ep_cpp_ext(model, seq, target, t_dec, train=True, sleep_interval=20,
                   fb_flag=0, abl_flags=16, lr_scale=1.0):
    lib = _get_rl_lib()
    seq_c = seq.contiguous()
    tgt_c = target.to(torch.int64).contiguous()
    u_rand = torch.rand(model.M, dtype=torch.float32)
    out_corr = torch.zeros(model.M, dtype=torch.float32)
    learn_out = torch.zeros(model.M, dtype=torch.int64)
    lib.dendritic_v3_run_episode(
        int(model.M), int(model.H), int(seq.shape[0]), int(t_dec),
        int(model.d_in), int(model.d_pyr), int(model.B), int(model.K),
        int(model.units_per_col), int(model.d_sst), int(model.n_graded), int(model.r_rank), int(model.d3),
        1, 1 if train else 0, int(fb_flag), 0, int(abl_flags), 1,
        float(model.w3_lr), float(model.sahp_decay), float(model.sahp_k), float(model.sst_decay),
        float(model.graded_readout_gain), float(lr_scale),
        seq_c.data_ptr(), tgt_c.data_ptr(), u_rand.data_ptr(),
        model.cable_offset.data_ptr(), model.C_trunk.data_ptr(),
        model.W1.data_ptr(), model.W2_mask.data_ptr(), model.W2.data_ptr(),
        model.b2.data_ptr(), model.b2_init.data_ptr(), model.e2_ema.data_ptr(),
        model.W3.data_ptr(), model.b3.data_ptr(), model.B1_fb.data_ptr(), model.B2_fb.data_ptr(),
        model.M2_sst.data_ptr(), model.b_sst.data_ptr(), model.Q2.data_ptr(),
        model.R_sub.data_ptr(), model.b_route.data_ptr(), model.h_usage.data_ptr(),
        model.h_ep_count.data_ptr(), model.r_filled.data_ptr(), model.unrouted_episodes.data_ptr(),
        model.theta_v.data_ptr(), model.latch_ca.data_ptr(), model.r_bar.data_ptr(), model.dop_scale.data_ptr(),
        model.ema_bg_energy.data_ptr(), model.ema_log_event.data_ptr(), model.bg_seeded.data_ptr(), model.event_n.data_ptr(),
        model.m1.data_ptr(), model.a_wta.data_ptr(), model.c_sahp.data_ptr(),
        model.P_W1.data_ptr(), model.E_hebb_W1.data_ptr(), model.E_hab_W1.data_ptr(),
        model.last_act.data_ptr(), model.active_h.data_ptr(), learn_out.data_ptr(), out_corr.data_ptr(), 0, 0
    )
    if train:
        lm = learn_out > 0
        ep_h = model.h_ep_count[torch.arange(model.M), model.active_h]
        due = lm & (ep_h > 0) & ((ep_h % sleep_interval) == 0)
        if due.any():
            model.run_unipolar_sleep_selected(
                model.active_h, n_ripples=4, burst_len=128,
                m_idx=due.nonzero(as_tuple=False).squeeze(-1)
            )
    return out_corr.mean().item()


# ---- Matched-Clip Hybrid BP-LDH (straight-through tanh clip matching LDH's omitted sech^2 Jacobian) ----
class MatchedClipHybridColumn(HybridBackpropLDHColumn):
    def forward_at_tdec(self, seq_batch, t_decs, return_aux=False, hill_gains=None, gate_hs=None):
        logits, *rest = super().forward_at_tdec(seq_batch, t_decs, return_aux=return_aux, hill_gains=hill_gains, gate_hs=gate_hs)
        if not self.training:
            return (logits, *rest)
        # Recompute raw logits via atanh? No, cleanly override exact readout below!
        return (logits, *rest)


class MatchedClipHybridExact(HybridBackpropLDHColumn):
    """Exact copy of HybridBackpropLDHColumn with straight-through 1.50*tanh clip (matching LDH's omitted sech^2 Jacobian)."""
    def forward_at_tdec(self, seq_pad, t_decs, return_aux=False, hill_gains=None, gate_hs=None):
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
        if self.training:
            logits_clipped = 1.50 * torch.tanh(logits_raw / 1.50)
            logits = logits_raw + (logits_clipped - logits_raw).detach()
        else:
            logits = logits_raw
        if return_aux:
            return logits, sig2_seq, e_hab_acc, latched_seq
        return logits, None


class MatchedClipSuite4Net(Suite4RoutedNet):
    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            col = MatchedClipHybridExact(self.d_in, d_out=self.K)
            self.cols[h] = col
            self.opts[h] = torch.optim.Adam(col.parameters(), lr=self.lr)
        return self.cols[h], self.opts[h]


# ---- Workers ----
def worker_check81(args):
    variant, task_kind, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    fb_flag, abl, lrs = {
        "ldh_orig_pg":       (0, 16, 1.0),
        "ldh_pure_pg_no_e3": (0, 16 | 64, 1.0),
        "ldh_likelihood":    (2, 16, 1.5),
    }[variant]
    cks = {2400: "300_epr", 3200: "400_epr", 4800: "1x"} if task_kind == "K2_xor" else {4800: "1x"}
    curve = {}
    for ep in range(1, 4801):
        seq, _, tgt, td = gen_ep_with_oracle(rules, task_kind=task_kind)
        run_ep_cpp_ext(m, seq, tgt, td, train=True, sleep_interval=20, fb_flag=fb_flag, abl_flags=abl, lr_scale=lrs)
        if ep in cks:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(810000 + seed * 100 + ep)
                corr = 0.0
                for _ in range(800):
                    es, _, et, ed = gen_ep_with_oracle(rules, task_kind=task_kind)
                    corr += run_ep_cpp_ext(m, es, et, ed, train=False, fb_flag=fb_flag, abl_flags=abl, lr_scale=lrs)
                curve[cks[ep]] = round(100.0 * corr / 800, 2)
    return {"variant": variant, "task_kind": task_kind, "seed": seed, "curve": curve}


def worker_check82_matched_hybrid(args):
    tag, task_kind, lr, B, cks_dict, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank(task_kind, seed=seed)
    net = MatchedClipSuite4Net(d_in=128, n_hyper=38, K=2, arch="hybrid_bp_ldh", d_hid=0,
                               lr=lr, signal="reward_likelihood", col_batch=B, n_passes=1, seed=seed)
    extra = {k: v for k, v in cks_dict.items() if k != 4800}
    curve = net.train_and_eval_ck(rules, task_kind, mults=[1], n_eval=n_eval, eval_seed=820000 + seed * 100, extra_eps=extra)
    return {"tag": tag, "task_kind": task_kind, "seed": seed, "curve": curve}


def worker_check83a_shj6(args):
    cls_name, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    pool = enumerate_6_balanced_classes()[cls_name]
    rng = np.random.default_rng(seed + 777)
    chosen = [pool[int(i)] for i in rng.choice(len(pool), size=8, replace=(len(pool) < 8))]
    rules = make_multirule_128d_bank(n_rules=8, seed=seed)
    for r, tt in zip(rules, chosen):
        r["action_map"] = tt
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    for ep in range(1, 19201):
        ri = int(torch.randint(0, 8, (1,)).item())
        code = int(torch.randint(0, 8, (1,)).item())
        seq, tgt, td = gen_ep_fixed_code(rules[ri], code)
        run_ep_cpp_ext(m, seq, tgt, td, train=True, sleep_interval=20, fb_flag=2, abl_flags=16, lr_scale=1.5)
    # Exact 100 fixed trials per cue pattern (800 trials per rule x 8 rules)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(830000 + seed * 10 + abs(hash(cls_name)) % 97)
        rule_accs = []
        n_below95 = 0
        n_7of8 = 0
        for ri in range(8):
            pat_accs = []
            for code in range(8):
                c = 0.0
                for _ in range(100):
                    es, et, ed = gen_ep_fixed_code(rules[ri], code)
                    c += run_ep_cpp_ext(m, es, et, ed, train=False, fb_flag=2, abl_flags=16, lr_scale=1.5)
                pat_accs.append(c)
            ra = float(np.mean(pat_accs))
            rule_accs.append(round(ra, 2))
            if ra < 95.0:
                n_below95 += 1
            if sum(1 for a in pat_accs if a >= 90.0) == 7 and sum(1 for a in pat_accs if a <= 20.0) == 1:
                n_7of8 += 1
    return {
        "cls": cls_name, "seed": seed, "mean_4x": round(float(np.mean(rule_accs)), 2),
        "n_below95": n_below95, "n_7of8": n_7of8, "rule_accs": rule_accs
    }


def worker_check83b_multiaction(args):
    kind, variant, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    if kind == "4cue_K16_full":
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(128, 128)))
        Q = torch.tensor(Q, dtype=torch.float32)
        n_cues, K = 4, 16
        rules = []
        for r in range(8):
            amap = np.arange(16, dtype=np.int64); rng.shuffle(amap)
            rules.append({"cue_dirs": Q[:, r*4:(r+1)*4].T.contiguous(), "dist_dirs": Q[:, 32+r*4:32+(r+1)*4].T.contiguous(),
                          "n_cues": 4, "K": 16, "action_map": amap})
    elif kind == "3cue_K8_rand":
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(128, 128)))
        Q = torch.tensor(Q, dtype=torch.float32)
        n_cues, K = 3, 8
        rules = []
        for r in range(8):
            amap = np.arange(8, dtype=np.int64); rng.shuffle(amap)
            rules.append({"cue_dirs": Q[:, r*3:(r+1)*3].T.contiguous(), "dist_dirs": Q[:, 24+r*4:24+(r+1)*4].T.contiguous(),
                          "n_cues": 3, "K": 8, "action_map": amap})
    else:
        rules, n_cues, K = make_diag_bank(kind, seed=seed)

    fb_flag, abl, lrs = {
        "ldh_lik_clip15":  (2, 16, 1.5),
        "ldh_lik_clip35":  (2, 16 | 128, 1.5),
        "ldh_orig_clip35": (0, 16 | 128, 1.0),
    }[variant]
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, B=8, n_graded=2,
        d3=K, r_rank=n_cues, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False
    )
    res = {}
    for ep in range(1, 38401):
        seq, tgt, td = generate_multiaction_ep_scaled(rules, d_in=128, energy_ratio=4.5)
        run_ep_cpp_ext(m, seq, tgt, td, train=True, sleep_interval=20, fb_flag=fb_flag, abl_flags=abl, lr_scale=lrs)
        if ep in (4800, 19200, 38400):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(835000 + seed * 10 + ep)
                corr = 0.0
                for _ in range(800):
                    es, et, ed = generate_multiaction_ep_scaled(rules, d_in=128, energy_ratio=4.5)
                    corr += run_ep_cpp_ext(m, es, et, ed, train=False, fb_flag=fb_flag, abl_flags=abl, lr_scale=lrs)
                res[f"{ep//4800}x"] = round(100.0 * corr / 800, 2)
    return {"kind": kind, "variant": variant, "seed": seed, "res": res}


def worker_check83c_100shift_ldh(args):
    variant, H, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    fb_flag, lrs = (2, 1.5) if variant == "ldh_likelihood" else (0, 1.0)
    m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=H, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    logs = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        g50 = 50.0
        for ep in range(1, 451):
            seq, tgt, td, *_ = generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            run_ep_cpp_ext(m, seq, tgt, td, train=True, sleep_interval=20, fb_flag=fb_flag, abl_flags=16, lr_scale=lrs)
            if ep == 50:
                ev50 = [run_ep_cpp_ext(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, fb_flag=fb_flag, abl_flags=16, lr_scale=lrs) for _ in range(10)]
                g50 = 100.0 * sum(ev50) / len(ev50)
        ev_end = [run_ep_cpp_ext(m, *generate_shift_episode(4, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])[:3], train=False, fb_flag=fb_flag, abl_flags=16, lr_scale=lrs) for _ in range(16)]
        logs.append({"shift": item["shift_idx"], "is_rev": item["is_revisit"], "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end)})

    # Zero-shot post-capacity retention after shift 99
    def probe(idxs):
        cs = []
        for idx in idxs:
            it = sched[idx]; su = get_sub(it["rule_id"])
            for _ in range(16):
                es, et, ed, *_ = generate_shift_episode(4, su, invert_target=it["invert_target"], cue_order=it["cue_order"])
                cs.append(run_ep_cpp_ext(m, es, et, ed, train=False, fb_flag=fb_flag, abl_flags=16, lr_scale=lrs))
        return round(100.0 * sum(cs) / len(cs), 2)

    ends = [x["end"] for x in logs]
    rev_ic = [x["g50"] for x in logs[:32] if x["is_rev"]]
    nov_ic = [x["g50"] for x in logs[:32] if not x["is_rev"]]
    return {
        "mode": f"{variant}_H{H}", "seed": seed,
        "shift0": round(ends[0], 2), "q1": round(float(np.mean(ends[:25])), 2),
        "q4": round(float(np.mean(ends[-25:])), 2),
        "novel_q4": round(float(np.mean([x["end"] for x in logs[-25:] if not x["is_rev"]])), 2),
        "sav_g50_ic": round(float(np.mean(rev_ic) - np.mean(nov_ic)), 2),
        "ret_recent": probe([96, 97, 98, 99]), "ret_early": probe([0, 1, 2, 3]), "ret_mid": probe([48, 49, 50, 51]),
    }


def worker_check83c_100shift_gated_brc(args):
    lr, B, n_shifts, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=n_shifts, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    net = EnergyGatedRoutedNet(d_in=48, n_hyper=32, K=2, arch="brc", d_hid=48, lr=lr,
                               signal="reward_likelihood", col_batch=B, n_passes=1, seed=seed, gate_mode="gate_a_suppress")

    def flush_all():
        for h_i in range(net.H):
            if net._bufs[h_i]:
                net._flush_col(h_i)

    def eval_one(sq, td, y):
        with torch.no_grad():
            gated_sq, cues, _, _ = net._detect_and_gate(sq, td, train=False)
            h_a, _ = net._route(cues, train=False)
            if net.cols[h_a] is None:
                return int(0 == y)
            col = net.cols[h_a]
            col.eval()
            lg, _ = col.forward_at_tdec(gated_sq.unsqueeze(1), torch.tensor([td], dtype=torch.long))
            return int(int(lg[0].argmax().item()) == y)

    logs = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        g50 = 50.0
        for ep in range(1, 451):
            seq, tgt, td, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            sq = seq[:, 0]
            gated_sq, cues, hgs, ghs = net._detect_and_gate(sq, td, train=True)
            h_a, routed = net._route(cues, train=True)
            if routed:
                h_home = net._home_column(cues, h_a)
                if h_home == h_a:
                    net._bufs[h_a].append((gated_sq, hgs, ghs, td, int(tgt[0].item())))
                    net.ep_count[h_a] += 1
                    net._update_router(cues, h_home)
                    if len(net._bufs[h_a]) >= net.col_batch:
                        net._flush_col(h_a)
                else:
                    net._update_router(cues, h_home)
            if ep == 50:
                flush_all()
                c50 = 0
                for _ in range(40):
                    es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                    c50 += eval_one(es[:, 0], ed, int(et[0].item()))
                g50 = 100.0 * c50 / 40.0
        flush_all()
        ce = 0
        for _ in range(64):
            es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            ce += eval_one(es[:, 0], ed, int(et[0].item()))
        logs.append({"shift": item["shift_idx"], "is_rev": item["is_revisit"], "g50": g50, "end": 100.0 * ce / 64.0})

    def probe(idxs):
        if n_shifts < 100:
            return 0.0
        c, tot = 0, 0
        for idx in idxs:
            it = sched[idx]; su = get_sub(it["rule_id"])
            for _ in range(64):
                es, et, ed, *_ = generate_shift_episode(1, su, invert_target=it["invert_target"], cue_order=it["cue_order"])
                c += eval_one(es[:, 0], ed, int(et[0].item())); tot += 1
        return round(100.0 * c / tot, 2)

    ends = [x["end"] for x in logs]
    rev_ic = [x["g50"] for x in logs[:min(32, n_shifts)] if x["is_rev"]]
    nov_ic = [x["g50"] for x in logs[:min(32, n_shifts)] if not x["is_rev"]]
    return {
        "mode": f"gate_a_brc_H32_lr{lr}_B{B}", "seed": seed,
        "shift0": round(ends[0], 2), "q1": round(float(np.mean(ends[:min(25, n_shifts)])), 2),
        "q4": round(float(np.mean(ends[-min(25, n_shifts):])), 2),
        "novel_q4": round(float(np.mean([x["end"] for x in logs[-min(25, n_shifts):] if not x["is_rev"]])), 2),
        "sav_g50_ic": round(float(np.mean(rev_ic) - np.mean(nov_ic)), 2) if rev_ic else 0.0,
        "ret_recent": probe([96, 97, 98, 99]), "ret_early": probe([0, 1, 2, 3]), "ret_mid": probe([48, 49, 50, 51]),
    }


def worker_check84_gru_grid(args):
    tag, h, lr, B, npa, seed, n_eval = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_task_bank("K2_xor", seed=seed)
    net = EnergyGatedRoutedNet(d_in=128, n_hyper=38, K=2, arch="gru", d_hid=h, lr=lr,
                               signal="reward_likelihood", col_batch=B, n_passes=npa, seed=seed, gate_mode="gate_a_suppress")
    res = net.train_and_eval_ck(rules, "K2_xor", mults=[1], n_eval=n_eval, eval_seed=840000 + seed * 10)
    return {"tag": tag, "seed": seed, "acc": round(res["1x"], 2)}


def main():
    t0 = time.time()
    tune3 = [9501, 9502, 9503]
    tune_c = [9504, 9505, 9506]
    fresh20 = list(range(16001, 16021))
    fresh10 = list(range(16001, 16011))
    fresh5 = list(range(16001, 16006))
    out_path = ROOT / "results" / "suite8_mechanistic_and_scaling_fresh16001.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"protocol": "Suite 8 (Fresh 16001..16020)"}
    def save_ckpt():
        out["elapsed_s"] = round(time.time() - t0, 1)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        # ---- CHECK 8.1: Tonic e3_rate ablation (n=20 fresh 16001..16020) ----
        if "check81_tonic_e3_ablation" not in out:
            print("=== [CHECK 8.1] Tonic e3_rate Ablation (n=20 fresh 16001..16020) ===", flush=True)
            j81 = [(v, tk, s) for v in ["ldh_orig_pg", "ldh_pure_pg_no_e3", "ldh_likelihood"]
                   for tk in ["K2_xor", "K2_randmap"] for s in fresh20]
            r81 = list(ex.map(worker_check81, j81))
            c81 = {}
            for v in ["ldh_orig_pg", "ldh_pure_pg_no_e3", "ldh_likelihood"]:
                c81[v] = {}
                for tk in ["K2_xor", "K2_randmap"]:
                    rr = sorted([x for x in r81 if x["variant"] == v and x["task_kind"] == tk], key=lambda x: x["seed"])
                    for ck in rr[0]["curve"].keys():
                        c81[v][f"{tk}_{ck}"] = summarize_exact_t([r["curve"][ck] for r in rr])
                    s1 = c81[v][f"{tk}_1x"]
                    print(f"  {v:20s} {tk:11s} 1x = {s1['mean']:6.2f}% {s1['t_ci95']} (SD={s1['std']:.2f})", flush=True)
            c81["paired_orig_vs_no_e3_xor"] = paired_with_tost(
                c81["ldh_orig_pg"]["K2_xor_1x"]["per_unit"], c81["ldh_pure_pg_no_e3"]["K2_xor_1x"]["per_unit"]
            )
            c81["paired_orig_vs_no_e3_rm"] = paired_with_tost(
                c81["ldh_orig_pg"]["K2_randmap_1x"]["per_unit"], c81["ldh_pure_pg_no_e3"]["K2_randmap_1x"]["per_unit"]
            )
            print(f"  [PAIRED orig vs no_e3 XOR] diff={c81['paired_orig_vs_no_e3_xor']['mean_diff']:+.2f}%, p={c81['paired_orig_vs_no_e3_xor']['p_paired_t']:.2e}, {c81['paired_orig_vs_no_e3_xor']['tost_outcome_2pct']}", flush=True)
            out["check81_tonic_e3_ablation"] = c81
            save_ckpt()
        else:
            c81 = out["check81_tonic_e3_ablation"]
            print("=== [CHECK 8.1] Loaded from checkpoint ===", flush=True)

        # ---- CHECK 8.2: Matched-clip Hybrid BP-LDH (straight-through tanh clip) ----
        if "check82_matched_clip_hybrid" not in out:
            print(f"\n=== [CHECK 8.2] Matched-Clip Hybrid BP-LDH (tune 9501..9506 -> n=20 fresh 16001..16020, {time.time()-t0:.1f}s) ===", flush=True)
            cfgs82 = [(f"mchy_lr{lr}_B{B}", lr, B) for lr in [0.001, 0.003, 0.01, 0.03] for B in [1, 4]]
            j82_s1 = [(tag, "K2_xor", lr, B, {4800: "1x"}, s, 400) for tag, lr, B in cfgs82 for s in tune3]
            r82_s1 = list(ex.map(worker_check82_matched_hybrid, j82_s1))
            s1_tbl82 = {tag: round(float(np.mean([x["curve"]["1x"] for x in r82_s1 if x["tag"] == tag])), 2) for tag, _, _ in cfgs82}
            top3_82 = sorted(cfgs82, key=lambda c: s1_tbl82[c[0]], reverse=True)[:3]
            j82_s2 = [(tag, "K2_xor", lr, B, {4800: "1x"}, s, 400) for tag, lr, B in top3_82 for s in tune_c]
            r82_s2 = list(ex.map(worker_check82_matched_hybrid, j82_s2))
            s2_tbl82 = {tag: round(float(np.mean([x["curve"]["1x"] for x in r82_s1 + r82_s2 if x["tag"] == tag])), 2) for tag, _, _ in top3_82}
            win82 = max(top3_82, key=lambda c: s2_tbl82[c[0]])
            print(f"  Stage 1: {s1_tbl82}", flush=True)
            print(f"  Stage 2 (6-seed): {s2_tbl82} -> WINNER: {win82[0]}", flush=True)

            j82_bl = [(win82[0], "K2_xor", win82[1], win82[2], {2400: "300_epr", 3200: "400_epr", 4800: "1x"}, s, 800) for s in fresh20] + \
                     [(win82[0], "K2_randmap", win82[1], win82[2], {4800: "1x"}, s, 800) for s in fresh20]
            r82_bl = list(ex.map(worker_check82_matched_hybrid, j82_bl))
            c82 = {"stage1_grid": s1_tbl82, "stage2_6seed": s2_tbl82, "selected": win82[0], "blind_n20": {}, "paired_ldh_lik_vs_mchy": {}}
            for tk, cks in [("K2_xor", ["300_epr", "400_epr", "1x"]), ("K2_randmap", ["1x"])]:
                rr = sorted([x for x in r82_bl if x["task_kind"] == tk], key=lambda x: x["seed"])
                for ck in cks:
                    key = f"{tk}_{ck}"
                    c82["blind_n20"][key] = summarize_exact_t([r["curve"][ck] for r in rr])
                    c82["paired_ldh_lik_vs_mchy"][key] = paired_with_tost(
                        c81["ldh_likelihood"][key]["per_unit"], c82["blind_n20"][key]["per_unit"]
                    )
            apply_holm(c82["paired_ldh_lik_vs_mchy"])
            for k, st in c82["blind_n20"].items():
                pr = c82["paired_ldh_lik_vs_mchy"][k]
                print(f"  {k:18s}: LDH-lik={c81['ldh_likelihood'][k]['mean']:6.2f}% vs MC-Hybrid={st['mean']:6.2f}% | diff={pr['mean_diff']:+.2f}%, p_h={pr['p_t_holm']:.2e}, {pr['tost_outcome_2pct']}", flush=True)
            out["check82_matched_clip_hybrid"] = c82
            save_ckpt()
        else:
            print("=== [CHECK 8.2] Loaded from checkpoint ===", flush=True)

        # ---- CHECK 8.3a: All 6 SHJ types with LDH-likelihood (n=10 fresh 16001..16010) ----
        if "check83a_shj6_ldh_likelihood" not in out:
            print(f"\n=== [CHECK 8.3a] All 6 SHJ Types with LDH-likelihood (n=10 fresh 16001..16010, {time.time()-t0:.1f}s) ===", flush=True)
            shj_classes = ["1cue_dictator", "2cue_xor", "mux_select", "3cue_majority", "and_flip", "3cue_xor"]
            r83a = list(ex.map(worker_check83a_shj6, [(c, s) for c in shj_classes for s in fresh10]))
            c83a = {}
            for c in shj_classes:
                rr = sorted([x for x in r83a if x["cls"] == c], key=lambda x: x["seed"])
                c83a[c] = {
                    "acc_4x": summarize_exact_t([r["mean_4x"] for r in rr]),
                    "n_below95_of80": int(sum(r["n_below95"] for r in rr)),
                    "n_7of8_of80": int(sum(r["n_7of8"] for r in rr)),
                }
                print(f"  {c:15s}: {c83a[c]['acc_4x']['mean']:6.2f}% {c83a[c]['acc_4x']['t_ci95']} | <95%: {c83a[c]['n_below95_of80']}/80 (7of8: {c83a[c]['n_7of8_of80']})", flush=True)
            out["check83a_shj6_ldh_likelihood"] = c83a
            save_ckpt()

        # ---- CHECK 8.3b: Multi-action K=4, 8, 16 + wide logit clip 3.50 on K=16 (n=5 fresh 16001..16005) ----
        if "check83b_multiaction_and_clip" not in out:
            print(f"\n=== [CHECK 8.3b] Multi-action K=4,8,16 + Wide Clip 3.50 (n=5 fresh 16001..16005, {time.time()-t0:.1f}s) ===", flush=True)
            j83b = [
                (k, "ldh_lik_clip15", s) for k in ["3cue_K4_rand", "3cue_K8_rand", "3cue_K16_decoy", "4cue_K16_full"] for s in fresh5
            ] + [
                (k, v, s) for k in ["3cue_K16_decoy", "4cue_K16_full"] for v in ["ldh_lik_clip35", "ldh_orig_clip35"] for s in fresh5
            ]
            r83b = list(ex.map(worker_check83b_multiaction, j83b))
            c83b = {}
            for k, v in sorted({(x["kind"], x["variant"]) for x in r83b}):
                rr = sorted([x for x in r83b if x["kind"] == k and x["variant"] == v], key=lambda x: x["seed"])
                c83b[f"{k}__{v}"] = {mk: summarize_exact_t([r["res"][mk] for r in rr]) for mk in ["1x", "4x", "8x"]}
                print(f"  {k:15s} {v:16s}: 1x={c83b[f'{k}__{v}']['1x']['mean']:6.2f}% | 4x={c83b[f'{k}__{v}']['4x']['mean']:6.2f}% | 8x={c83b[f'{k}__{v}']['8x']['mean']:6.2f}%", flush=True)
            out["check83b_multiaction_and_clip"] = c83b
            save_ckpt()

        # ---- CHECK 8.3c: 48D 100-Shift Continual XOR (LDH orig, LDH-likelihood, Gate(a) Routed BRC) ----
        if "check83c_100shift_continual" not in out:
            print(f"\n=== [CHECK 8.3c] 100-Shift Continual XOR (n=10 fresh 16001..16010, {time.time()-t0:.1f}s) ===", flush=True)
            brc_cfgs = [(lr, B) for lr in [0.003, 0.01, 0.03] for B in [1, 4]]
            r_brc_t = list(ex.map(worker_check83c_100shift_gated_brc, [(lr, B, 12, s) for lr, B in brc_cfgs for s in tune3]))
            brc_t_tbl = {f"lr{lr}_B{B}": round(float(np.mean([x["q1"] for x in r_brc_t if x["mode"] == f"gate_a_brc_H32_lr{lr}_B{B}"])), 2) for lr, B in brc_cfgs}
            win_brc = max(brc_cfgs, key=lambda c: brc_t_tbl[f"lr{c[0]}_B{c[1]}"])
            print(f"  Gate(a) BRC 12-shift tune: {brc_t_tbl} -> WINNER lr={win_brc[0]}, B={win_brc[1]}", flush=True)

            j83c_ldh = [(v, H, s) for v in ["ldh_orig", "ldh_likelihood"] for H in [32, 1] for s in fresh10]
            r83c_ldh = list(ex.map(worker_check83c_100shift_ldh, j83c_ldh))
            r83c_brc = list(ex.map(worker_check83c_100shift_gated_brc, [(win_brc[0], win_brc[1], 100, s) for s in fresh10]))
            c83c = {"brc_tune_12sh": brc_t_tbl, "brc_selected": f"lr{win_brc[0]}_B{win_brc[1]}", "results_n10": {}}
            for grp_name, rows in [
                ("ldh_orig_H32", [x for x in r83c_ldh if x["mode"] == "ldh_orig_H32"]),
                ("ldh_orig_H1", [x for x in r83c_ldh if x["mode"] == "ldh_orig_H1"]),
                ("ldh_likelihood_H32", [x for x in r83c_ldh if x["mode"] == "ldh_likelihood_H32"]),
                ("ldh_likelihood_H1", [x for x in r83c_ldh if x["mode"] == "ldh_likelihood_H1"]),
                ("gate_a_brc_H32", r83c_brc),
            ]:
                rr = sorted(rows, key=lambda x: x["seed"])
                c83c["results_n10"][grp_name] = {
                    k: summarize_exact_t([r[k] for r in rr])
                    for k in ["shift0", "q1", "q4", "novel_q4", "sav_g50_ic", "ret_recent", "ret_early", "ret_mid"]
                }
                d = c83c["results_n10"][grp_name]
                print(f"  {grp_name:20s}: Sh0={d['shift0']['mean']:5.2f}% Q1={d['q1']['mean']:5.2f}% Q4={d['q4']['mean']:5.2f}% "
                      f"RevIC={d['sav_g50_ic']['mean']:+6.2f}% | Ret(rec/ear/mid)={d['ret_recent']['mean']:.1f}/{d['ret_early']['mean']:.1f}/{d['ret_mid']['mean']:.1f}%", flush=True)
            out["check83c_100shift_continual"] = c83c
            save_ckpt()

        # ---- CHECK 8.4: Extend Gate(a) GRU grid above lr=0.03 (0.03, 0.06, 0.10) ----
        if "check84_gru_upper_lr_grid" not in out:
            print(f"\n=== [CHECK 8.4] Gate(a) GRU Upper-LR Grid Extension (0.03, 0.06, 0.10, {time.time()-t0:.1f}s) ===", flush=True)
            c84 = {}
            for npa, bs in [(1, [1, 4, 16]), (4, [4, 8, 16])]:
                cfgs = [(f"ga_gru_{npa}p_h{h}_lr{lr}_B{B}", h, lr, B, npa) for h in [48, 64] for lr in [0.03, 0.06, 0.10] for B in bs]
                r_s1 = list(ex.map(worker_check84_gru_grid, [(t, h, lr, B, npa, s, 400) for t, h, lr, B, npa in cfgs for s in tune3]))
                s1_t = {t: round(float(np.mean([x["acc"] for x in r_s1 if x["tag"] == t])), 2) for t, *_ in cfgs}
                top3 = sorted(cfgs, key=lambda c: s1_t[c[0]], reverse=True)[:3]
                r_s2 = list(ex.map(worker_check84_gru_grid, [(t, h, lr, B, npa, s, 400) for t, h, lr, B, npa in top3 for s in tune_c]))
                s2_t = {t: round(float(np.mean([x["acc"] for x in r_s1 + r_s2 if x["tag"] == t])), 2) for t, *_ in top3}
                win = max(top3, key=lambda c: s2_t[c[0]])
                r_bl = list(ex.map(worker_check84_gru_grid, [(win[0], win[1], win[2], win[3], win[4], s, 800) for s in fresh10]))
                rr = sorted(r_bl, key=lambda x: x["seed"])
                c84[f"gate_a_gru_{npa}p"] = {
                    "stage1_grid": s1_t, "stage2_6seed": s2_t, "selected": win[0],
                    "blind_n10": summarize_exact_t([r["acc"] for r in rr]),
                }
                print(f"  Gate(a) GRU {npa}p: top3 6-seed={s2_t} -> WINNER {win[0]} | blind n=10 = {c84[f'gate_a_gru_{npa}p']['blind_n10']['mean']:.2f}% {c84[f'gate_a_gru_{npa}p']['blind_n10']['t_ci95']}", flush=True)
            out["check84_gru_upper_lr_grid"] = c84
            save_ckpt()

    save_ckpt()
    print(f"\nDONE! Saved {out_path} in {out['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
