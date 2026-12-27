"""
Simple Linear Baselines + Shared-Projection Diagnostic Across All Streams.

Simple baselines implemented cleanly:
  1. ridge_last60:      Sliding-window Ridge regression refitted on the last 60 training trials.
  2. online_logreg:     Online logistic regression (1-trial SGD with L2 decay, zero replay buffer).
  3. linear_columns:    EXACT v3 subspace router (R_sub 1-shot novel imprint + Oja + b_route=0.20 +
                        write protection) paired with ONE online linear logistic model per column
                        ("our columns without the dendrites"!).
  4. v31_dendritic:     Reference v3.1 dendritic columns (1-bit scalar reward).

Streams tested (n=10 seeds 9601..9610):
  A. Pure unmodified 48D Real EEG 100-shift (S001..S050 alternating polarity, CAR 48D).
  B1. 100-shift Real EEG Revisit (32 humans, PER-SESSION orthonormal 8->128 projection - disclosed subspace cue).
  B2. 100-shift Real EEG Revisit (32 humans, SHARED projection - unmodified 48D CAR, NO per-session subspace).
  C. 100-shift Nonlinear 48D 3-Event XOR (4.5x distractors, 84% novel Haar rotations + 12% anchor revisits).
  D. 128D 8-Rule Nonlinear Multi-Context Capacity (H=38).
"""

import concurrent.futures
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import (
    make_random_subspaces,
    generate_streaming_episode,
)
from s2_p4a_scaling_probe import (
    make_multirule_128d_bank,
    generate_multirule_128d_episode,
)

CACHE_EEG = ROOT / "data" / "bci" / "physionet_s01_s50_fists_feet_48d.pt"
_EEG_SUBS = None


def get_eeg():
    global _EEG_SUBS
    if _EEG_SUBS is None:
        _EEG_SUBS = torch.load(CACHE_EEG, weights_only=False)
    return _EEG_SUBS


def summarize_t(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "n": n, "mean": round(mean, 2), "std": round(sd, 2), "se": round(se, 2),
        "median": round(float(np.median(arr)), 2),
        "t_ci95": [round(mean - tcrit * se, 2), round(mean + tcrit * se, 2)],
        "values": [round(float(v), 2) for v in arr],
    }


def extract_trial_vec(seq, t_dec):
    """Pool trial sequence [T, D] up to t_dec into a single feature vector [D] for linear models."""
    # Mean of active/pre-decision steps (or exact sum of cues)
    return seq[:t_dec].mean(dim=0).numpy().astype(np.float64)


class RidgeLast60:
    """Sliding-window Ridge regression refitted on the last W=60 training trials."""
    def __init__(self, d_in, window=60, lam=10.0):
        self.d_in = d_in
        self.window = window
        self.lam = lam
        self.buf_x = deque(maxlen=window)
        self.buf_y = deque(maxlen=window)
        self.w = np.zeros(d_in + 1, dtype=np.float64)
        self._dirty = False

    def _fit(self):
        if len(self.buf_x) < 4:
            return
        X = np.stack(self.buf_x, axis=0)  # [N, D]
        y = np.asarray(self.buf_y, dtype=np.float64) * 2.0 - 1.0
        A = np.concatenate([X, np.ones((len(X), 1))], axis=1)
        reg = self.lam * np.eye(self.d_in + 1)
        reg[-1, -1] = 0.0
        self.w = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self._dirty = False

    def predict(self, x):
        if self._dirty:
            self._fit()
        score = float(np.dot(x, self.w[:-1]) + self.w[-1])
        return 1 if score > 0.0 else 0

    def update(self, x, y):
        self.buf_x.append(x)
        self.buf_y.append(int(y))
        self._dirty = True


class OnlineLogReg:
    """Online logistic regression (1-trial SGD with L2 decay, zero replay buffer)."""
    def __init__(self, d_in, lr=0.15, wd=0.005):
        self.w = np.zeros(d_in, dtype=np.float64)
        self.b = 0.0
        self.lr = lr
        self.wd = wd

    def predict(self, x):
        z = float(np.dot(self.w, x) + self.b)
        return 1 if z > 0.0 else 0

    def update(self, x, y):
        z = float(np.clip(np.dot(self.w, x) + self.b, -20.0, 20.0))
        p = 1.0 / (1.0 + math.exp(-z))
        err = float(y) - p
        self.w = (1.0 - self.lr * self.wd) * self.w + self.lr * err * x
        self.b = (1.0 - self.lr * self.wd) * self.b + self.lr * err


class SubspaceLinearColumns:
    """
    EXACT v3.1 cortical subspace router (R_sub: r_rank=4 orthonormal rows, virgin bonus b_route=0.20,
    novel-residual 1-shot imprinting + Oja refinement, virgin-recruitment cancellation, write-protected
    column updates) paired with ONE online linear logistic model per column ("columns without dendrites").
    """
    def __init__(self, d_in, n_hyper=48, r_rank=4, lr=0.20, wd=0.002, seed=0):
        rng = np.random.default_rng(seed)
        self.d_in = d_in
        self.H = n_hyper
        self.r = r_rank
        self.lr = lr
        self.wd = wd
        # Orthonormal random initial router bases [H, r, d_in]
        R = rng.normal(size=(n_hyper, r_rank, d_in))
        self.R_sub = np.stack([self._orthonormalize(R[h]) for h in range(n_hyper)], axis=0)
        self.r_filled = np.zeros(n_hyper, dtype=np.int64)
        self.ep_count = np.zeros(n_hyper, dtype=np.int64)
        self.b_route = np.full(n_hyper, 0.14 if n_hyper > 1 else 0.0, dtype=np.float64)
        # Linear logistic model per column
        self.W = np.zeros((n_hyper, d_in), dtype=np.float64)
        self.B = np.zeros(n_hyper, dtype=np.float64)
        # Event-energy tracker matching v3.1 warm start
        self.ema_bg = 2.0
        self.bg_seeded = False

    @staticmethod
    def _orthonormalize(mat):
        # Gram-Schmidt on rows [r, D]
        out = mat.copy()
        for i in range(out.shape[0]):
            v = out[i]
            for j in range(i):
                v = v - np.dot(v, out[j]) * out[j]
            n = np.linalg.norm(v)
            out[i] = v / (n + 1e-8)
        return out

    def _detect_cues(self, seq_np, t_dec, train=False):
        cues = []
        for t in range(t_dec):
            x = seq_np[t]
            e = float(np.dot(x, x)) + 1.0
            if train:
                if not self.bg_seeded:
                    self.ema_bg = e
                    self.bg_seeded = True
                alpha = 0.05 if e < self.ema_bg else 0.005
                self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * e
            if e > 2.2 * self.ema_bg:
                xn = np.linalg.norm(x)
                if xn > 1e-6:
                    cues.append(x / xn)
        return cues

    def _route(self, cues):
        if self.H == 1 or len(cues) == 0:
            return 0, len(cues) > 0
        # Route on first cue (matching v3.1 lock-on-first-event)
        x0 = cues[0]
        # Energy: sum_k (R[h, k] . x0)^2
        proj = np.einsum("hrd,d->hr", self.R_sub, x0)
        scores = np.sum(proj ** 2, axis=-1) + self.b_route
        h_a = int(np.argmax(scores))
        return h_a, True

    def _home_column(self, cues, h_a):
        if self.H == 1 or self.ep_count[h_a] > 0:
            return h_a
        used = self.ep_count > 0
        if not np.any(used):
            return h_a
        best = np.zeros(self.H, dtype=np.float64)
        for xu in cues:
            proj = np.einsum("hrd,d->hr", self.R_sub, xu)
            en = np.sum(proj ** 2, axis=-1) * used.astype(np.float64)
            best = np.maximum(best, en)
        mh = int(np.argmax(best))
        return mh if best[mh] > 0.5 else h_a

    def _update_router(self, cues, h_home):
        R_a = self.R_sub[h_home].copy()
        nf = int(self.r_filled[h_home])
        for xu in cues:
            y = R_a @ xu  # [r]
            y_known = y.copy()
            y_known[nf:] = 0.0
            resid = xu - y_known @ R_a
            res_e = float(np.dot(resid, resid))
            if res_e > 0.5 and nf < self.r:
                R_a[nf] = resid / (math.sqrt(res_e) + 1e-6)
                R_a = self._orthonormalize(R_a)
                nf += 1
            else:
                recon = y @ R_a
                R_a = self._orthonormalize(R_a + 0.06 * np.outer(y, xu - recon))
        self.R_sub[h_home] = R_a
        self.r_filled[h_home] = nf
        self.b_route = np.where(self.ep_count == 0, 0.20, 0.0)

    def run_episode(self, seq_t, y, t_dec, train=True):
        seq_np = seq_t.numpy().astype(np.float64)
        cues = self._detect_cues(seq_np, t_dec, train=train)
        h_a, routed = self._route(cues)
        x_pool = seq_np[:t_dec].mean(axis=0)
        z = float(np.clip(np.dot(self.W[h_a], x_pool) + self.B[h_a], -20.0, 20.0))
        pred = 1 if z > 0.0 else 0
        corr = 1.0 if pred == int(y) else 0.0

        if train and (routed or self.H == 1):
            h_home = self._home_column(cues, h_a) if len(cues) > 0 else h_a
            if h_home == h_a:
                # Write-protected update ONLY to active column h_a!
                p = 1.0 / (1.0 + math.exp(-z))
                err = float(y) - p
                self.W[h_a] = (1.0 - self.lr * self.wd) * self.W[h_a] + self.lr * err * x_pool
                self.B[h_a] = (1.0 - self.lr * self.wd) * self.B[h_a] + self.lr * err
                self.ep_count[h_a] += 1
            if self.H > 1 and len(cues) > 0:
                self._update_router(cues, h_home)
        return corr


def fmt_eeg_48d(x2, gain=0.8, rng=None):
    seq = 0.08 * torch.randn(10, 48, generator=rng)
    for k, pos in enumerate([2, 4]):
        v = x2[k]
        seq[pos] = v / (v.norm() + 1e-6) * (3.0 * gain)
    return seq, 6


def fmt_eeg_128d(x2_8d, U_proj, gain=0.8, rng=None):
    seq = 0.05 * torch.randn(10, 128, generator=rng)
    for k, pos in enumerate([2, 4]):
        v = x2_8d[k] @ U_proj
        seq[pos] = v / (v.norm() + 1e-6) * (3.0 * gain)
    return seq, 6


# ---------- WORKER A: 100-Shift Pure Unmodified 48D EEG (S001..S050) ----------
def worker_eeg_100shift(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_eeg()
    rng = torch.Generator().manual_seed(seed + 101)
    eval_rng = torch.Generator().manual_seed(seed + 901)
    np_rng = np.random.default_rng(seed + 505)
    order = np_rng.permutation(np.arange(1, 51)).tolist() + np_rng.permutation(np.arange(1, 51)).tolist()
    shifts = [(s, k % 2) for k, s in enumerate(order)]
    n_passes = 8

    if mode == "ridge_last60":
        clf = RidgeLast60(48, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(48, lr=0.15, wd=0.005)
    elif mode == "linear_cols_H48":
        clf = SubspaceLinearColumns(48, n_hyper=48, lr=0.20, wd=0.002, seed=seed)
    elif mode == "v31_H1":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)

    accs = []
    for s, flip in shifts:
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        for _ in range(n_passes):
            for idx in torch.randperm(len(Xtr), generator=rng).tolist():
                sq, td = fmt_eeg_48d(Xtr[idx], rng=rng)
                if mode == "v31_H1":
                    run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[idx:idx+1], td, train=True, sleep_interval=20, n_threads=1)
                elif mode == "linear_cols_H48":
                    clf.run_episode(sq, int(ytr[idx]), td, train=True)
                else:
                    clf.update(extract_trial_vec(sq, td), int(ytr[idx]))
        cs = []
        for i in range(len(Xte)):
            sq, td = fmt_eeg_48d(Xte[i], rng=eval_rng)
            if mode == "v31_H1":
                c, _ = run_episode_v3_cpp(m, sq.unsqueeze(1), yte[i:i+1], td, train=False, n_threads=1)
            elif mode == "linear_cols_H48":
                c = clf.run_episode(sq, int(yte[i]), td, train=False)
            else:
                c = 1.0 if clf.predict(extract_trial_vec(sq, td)) == int(yte[i]) else 0.0
            cs.append(c)
        accs.append(100.0 * sum(cs) / len(cs))
    return {"mode": mode, "seed": seed, "all": np.mean(accs), "q1": np.mean(accs[:25]), "q4": np.mean(accs[75:])}


# ---------- WORKER B: 100-Shift EEG Revisit (Per-Session 128D vs Shared 48D!) ----------
def worker_eeg_revisit(args):
    mode, proj_type, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_eeg()
    rng = torch.Generator().manual_seed(seed + 3001)
    eval_rng = torch.Generator().manual_seed(seed + 8001)
    np_rng = np.random.default_rng(seed + 707)

    n_ctx = 32
    d_in = 128 if proj_type == "per_session_128d" else 48
    ctx_data = {}
    for cid in range(n_ctx):
        sid = cid + 1
        flip = int(cid % 2)
        if proj_type == "per_session_128d":
            Xtr48, Xte48 = subs[sid]["X_tr_car"], subs[sid]["X_te_car"]
            _, _, Vt = torch.linalg.svd(Xtr48.reshape(-1, 48), full_matrices=False)
            P8 = Vt[:8].T
            G = torch.randn(128, 8, generator=rng)
            Q, _ = torch.linalg.qr(G)
            ctx_data[cid] = {"Xtr": Xtr48 @ P8, "ytr": subs[sid]["y_tr"] ^ flip, "Xte": Xte48 @ P8, "yte": subs[sid]["y_te"] ^ flip, "U": Q.T.contiguous()}
        else:
            # SHARED projection: unmodified 48D CAR EEG for every person (ZERO per-session subspace cue!)
            ctx_data[cid] = {"Xtr": subs[sid]["X_tr_car"], "ytr": subs[sid]["y_tr"] ^ flip, "Xte": subs[sid]["X_te_car"], "yte": subs[sid]["y_te"] ^ flip, "U": None}

    order = np_rng.permutation(n_ctx).tolist()
    while len(order) < 100:
        nxt = np_rng.permutation(n_ctx).tolist()
        if nxt[0] == order[-1]:
            nxt[0], nxt[1] = nxt[1], nxt[0]
        order.extend(nxt)
    order = order[:100]

    if mode == "ridge_last60":
        clf = RidgeLast60(d_in, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(d_in, lr=0.25 if d_in == 128 else 0.15, wd=0.005)
    elif mode == "linear_cols_H48":
        clf = SubspaceLinearColumns(d_in, n_hyper=48, lr=0.35 if d_in == 128 else 0.20, wd=0.002, seed=seed)
    elif mode == "v31_H48":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=48, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)

    def fmt(x, U, g):
        return fmt_eeg_128d(x, U, rng=g) if proj_type == "per_session_128d" else fmt_eeg_48d(x, rng=g)

    def eval_ctx(cd):
        cs = []
        for i in range(len(cd["Xte"])):
            sq, td = fmt(cd["Xte"][i], cd["U"], eval_rng)
            if mode == "v31_H48":
                c, _ = run_episode_v3_cpp(m, sq.unsqueeze(1), cd["yte"][i:i+1], td, train=False, n_threads=1)
            elif mode == "linear_cols_H48":
                c = clf.run_episode(sq, int(cd["yte"][i]), td, train=False)
            else:
                c = 1.0 if clf.predict(extract_trial_vec(sq, td)) == int(cd["yte"][i]) else 0.0
            cs.append(c)
        return 100.0 * sum(cs) / len(cs)

    seen = set()
    accs, zs_nov, zs_rev, p1_nov, p1_rev = [], [], [], [], []
    for cid in order:
        cd = ctx_data[cid]
        is_rev = cid in seen
        zs = eval_ctx(cd)
        (zs_rev if is_rev else zs_nov).append(zs)
        for p_i in range(8):
            for idx in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                sq, td = fmt(cd["Xtr"][idx], cd["U"], rng)
                if mode == "v31_H48":
                    run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][idx:idx+1], td, train=True, sleep_interval=20, n_threads=1)
                elif mode == "linear_cols_H48":
                    clf.run_episode(sq, int(cd["ytr"][idx]), td, train=True)
                else:
                    clf.update(extract_trial_vec(sq, td), int(cd["ytr"][idx]))
            if p_i == 0:
                p1 = eval_ctx(cd)
                (p1_rev if is_rev else p1_nov).append(p1)
        accs.append(eval_ctx(cd))
        seen.add(cid)

    cols_used = int(np.sum(clf.ep_count > 0)) if mode == "linear_cols_H48" else (int((m.h_ep_count[0] > 0).sum().item()) if mode == "v31_H48" else 1)
    return {
        "mode": mode, "proj": proj_type, "seed": seed,
        "all": np.mean(accs), "q1": np.mean(accs[:25]), "q4": np.mean(accs[75:]),
        "zs_nov": np.mean(zs_nov), "zs_rev": np.mean(zs_rev), "zs_sav": np.mean(zs_rev) - np.mean(zs_nov),
        "p1_sav": np.mean(p1_rev) - np.mean(p1_nov), "cols_used": cols_used,
    }


# ---------- WORKER C: 100-Shift Nonlinear 48D 3-Event XOR (4.5x distractors) ----------
def worker_xor_100shift(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rule_cache = {}
    def get_rule(rid):
        if rid not in rule_cache:
            subs = make_random_subspaces(48, seed=seed + 7919 * (rid + 1))
            rule_cache[rid] = (subs, bool(rid % 2 == 1))
        return rule_cache[rid]

    sched = []
    nid = 4
    for sh in range(100):
        if sh < 4:
            sched.append((sh, sh, False))
        elif sh >= 20 and (sh % 20) < 4:
            sched.append((sh, sh % 20, True))
        else:
            sched.append((sh, nid, False))
            nid += 1

    if mode == "ridge_last60":
        clf = RidgeLast60(48, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(48, lr=0.15, wd=0.005)
    elif mode == "linear_cols_H32":
        clf = SubspaceLinearColumns(48, n_hyper=32, lr=0.20, wd=0.002, seed=seed)
    elif mode == "v31_H32":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=32, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)

    accs = []
    for sh, rid, _ in sched:
        subs, inv = get_rule(rid)
        for _ in range(450):
            seq, tgt, tdec, *_ = generate_streaming_episode(1, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            if inv:
                tgt = 1 - tgt
            if mode == "v31_H32":
                run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=1)
            elif mode == "linear_cols_H32":
                clf.run_episode(seq[:, 0], int(tgt[0].item()), tdec, train=True)
            else:
                clf.update(extract_trial_vec(seq[:, 0], tdec), int(tgt[0].item()))
        cs = []
        for _ in range(40):
            seq, tgt, tdec, *_ = generate_streaming_episode(1, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            if inv:
                tgt = 1 - tgt
            if mode == "v31_H32":
                c, _ = run_episode_v3_cpp(m, seq, tgt, tdec, train=False, n_threads=1)
            elif mode == "linear_cols_H32":
                c = clf.run_episode(seq[:, 0], int(tgt[0].item()), tdec, train=False)
            else:
                c = 1.0 if clf.predict(extract_trial_vec(seq[:, 0], tdec)) == int(tgt[0].item()) else 0.0
            cs.append(c)
        accs.append(100.0 * sum(cs) / len(cs))
    return {"mode": mode, "seed": seed, "all": np.mean(accs), "q1": np.mean(accs[:25]), "q4": np.mean(accs[75:])}


# ---------- WORKER D: 128D 8-Rule Nonlinear Multi-Context Capacity ----------
def worker_8rule_128d(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    if mode == "ridge_last60":
        clf = RidgeLast60(128, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(128, lr=0.15, wd=0.005)
    elif mode == "linear_cols_H38":
        clf = SubspaceLinearColumns(128, n_hyper=38, lr=0.25, wd=0.002, seed=seed)
    elif mode == "v31_H38":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)

    for _ in range(4800):
        seq, tgt, tdec = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        if mode == "v31_H38":
            run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=1)
        elif mode == "linear_cols_H38":
            clf.run_episode(seq[:, 0], int(tgt[0].item()), tdec, train=True)
        else:
            clf.update(extract_trial_vec(seq[:, 0], tdec), int(tgt[0].item()))

    cs = []
    for _ in range(160):
        seq, tgt, tdec = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        if mode == "v31_H38":
            c, _ = run_episode_v3_cpp(m, seq, tgt, tdec, train=False, n_threads=1)
        elif mode == "linear_cols_H38":
            c = clf.run_episode(seq[:, 0], int(tgt[0].item()), tdec, train=False)
        else:
            c = 1.0 if clf.predict(extract_trial_vec(seq[:, 0], tdec)) == int(tgt[0].item()) else 0.0
        cs.append(c)
    return {"mode": mode, "seed": seed, "acc": 100.0 * sum(cs) / len(cs)}


def main():
    t0 = time.time()
    seeds = list(range(9601, 9611))  # 10 fresh diagnostic seeds
    print("=" * 116, flush=True)
    print("SIMPLE BASELINES + SHARED-PROJECTION REVISIT CHECK (n=10 seeds 9601..9610)", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        # A: 100-Shift Pure 48D EEG
        modes_a = ["ridge_last60", "online_logreg", "linear_cols_H48", "v31_H1"]
        rows_a = list(ex.map(worker_eeg_100shift, [(m, s) for m in modes_a for s in seeds]))
        print("\n--- STREAM A: PURE UNMODIFIED 48D REAL EEG 100-SHIFT (S001..S050, n=10 seeds) ---", flush=True)
        res_a = {}
        for m in modes_a:
            mr = [r for r in rows_a if r["mode"] == m]
            sa, sq1, sq4 = summarize_t([r["all"] for r in mr]), summarize_t([r["q1"] for r in mr]), summarize_t([r["q4"] for r in mr])
            res_a[m] = {"all": sa, "q1": sq1, "q4": sq4}
            print(f"  [{m:16s}] All={sa['mean']:5.2f}% (+/-{sa['std']:4.2f}%) | Q1={sq1['mean']:5.2f}% -> Q4={sq4['mean']:5.2f}% (CI {sq4['t_ci95']})", flush=True)

        # B: 100-Shift EEG Revisit (Per-Session 128D vs Shared 48D)
        modes_b = ["ridge_last60", "online_logreg", "linear_cols_H48", "v31_H48"]
        rows_b = list(ex.map(worker_eeg_revisit, [(m, p, s) for p in ["per_session_128d", "shared_48d"] for m in modes_b for s in seeds]))
        res_b = {}
        for p in ["per_session_128d", "shared_48d"]:
            res_b[p] = {}
            print(f"\n--- STREAM B ({p}): 100-SHIFT EEG REVISIT (32 humans, n=10 seeds) ---", flush=True)
            for m in modes_b:
                mr = [r for r in rows_b if r["mode"] == m and r["proj"] == p]
                sa, sq4 = summarize_t([r["all"] for r in mr]), summarize_t([r["q4"] for r in mr])
                szr, szs = summarize_t([r["zs_rev"] for r in mr]), summarize_t([r["zs_sav"] for r in mr])
                sp1 = summarize_t([r["p1_sav"] for r in mr])
                cu = round(float(np.mean([r["cols_used"] for r in mr])), 1)
                res_b[p][m] = {"all": sa, "q4": sq4, "zs_rev": szr, "zs_sav": szs, "p1_sav": sp1, "cols_used": cu}
                print(
                    f"  [{m:16s}] Q4={sq4['mean']:5.2f}% (All={sa['mean']:5.2f}%) | "
                    f"ZS Revisit={szr['mean']:5.2f}% (Savings={szs['mean']:+5.2f}% CI {szs['t_ci95']}) | "
                    f"1-Pass Sav={sp1['mean']:+5.2f}% | Cols={cu}",
                    flush=True,
                )

        # C: 100-Shift Nonlinear 48D 3-Event XOR
        modes_c = ["ridge_last60", "online_logreg", "linear_cols_H32", "v31_H32"]
        rows_c = list(ex.map(worker_xor_100shift, [(m, s) for m in modes_c for s in seeds]))
        print("\n--- STREAM C: NONLINEAR 48D 3-EVENT XOR 100-SHIFT (4.5x distractors, n=10 seeds) ---", flush=True)
        res_c = {}
        for m in modes_c:
            mr = [r for r in rows_c if r["mode"] == m]
            sa, sq1, sq4 = summarize_t([r["all"] for r in mr]), summarize_t([r["q1"] for r in mr]), summarize_t([r["q4"] for r in mr])
            res_c[m] = {"all": sa, "q1": sq1, "q4": sq4}
            print(f"  [{m:16s}] All={sa['mean']:5.2f}% (+/-{sa['std']:4.2f}%) | Q1={sq1['mean']:5.2f}% -> Q4={sq4['mean']:5.2f}% (CI {sq4['t_ci95']})", flush=True)

        # D: 128D 8-Rule Nonlinear Multi-Context Capacity
        modes_d = ["ridge_last60", "online_logreg", "linear_cols_H38", "v31_H38"]
        rows_d = list(ex.map(worker_8rule_128d, [(m, s) for m in modes_d for s in seeds]))
        print("\n--- STREAM D: NONLINEAR 128D 8-RULE CAPACITY (@4.8k eps, n=10 seeds) ---", flush=True)
        res_d = {}
        for m in modes_d:
            mr = [r for r in rows_d if r["mode"] == m]
            sa = summarize_t([r["acc"] for r in mr])
            res_d[m] = sa
            print(f"  [{m:16s}] Acc={sa['mean']:5.2f}% (+/-{sa['std']:4.2f}%, med {sa['median']:5.2f}%, CI {sa['t_ci95']})", flush=True)

    out = {"seeds": seeds, "stream_a_eeg_100shift": res_a, "stream_b_eeg_revisit": res_b, "stream_c_xor_100shift": res_c, "stream_d_8rule_128d": res_d, "elapsed_s": round(time.time() - t0, 1)}
    out_path = ROOT / "results" / "cleanup_step2_simple_baselines.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Step 2 & 3 simple baselines in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
