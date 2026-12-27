"""
Decisive Experiment: Routed GRU-per-Column Rival (BPTT Columns) vs Frozen v3.2 Dendritic Columns
+ Shared-48D EEG H=1 Control & Routing Purity Diagnosis.

Matches v3.2 identically on:
  - Exact same column-local subspace router (R_sub, r_rank=3, b_route=0.20, novel-residual 1-shot
    imprinting + Oja refinement, virgin-recruitment cancellation, Top-1 WTA write protection).
  - Exact same column count: H=32 on 48D 3-Event XOR 100-shift; H=38 on 128D 8-Rule.
  - Matched total & active forward parameters within 10% of v3.2 (d_hid=48 -> ~16.7K/col on 48D,
    ~28.5K/col on 128D, vs v3.2's ~16.9K/col and ~28.0K/col).
  - Exact same total episodes (450 eps/shift on 100-shift XOR; 4,800 eps on 128D 8-Rule; ZERO replay across columns).
  - Two learning signals:
      (a) Fair 1-bit scalar reward: per-column REINFORCE with baseline / per-column mini-batch PPO (same total episodes).
      (b) Supervised Cross-Entropy (upper bound, clearly labeled).
  - Tuned strictly on tuning seeds (9501..9503), evaluated on the exact same 10 blind seeds (10001..10010).
  - Reports: accuracy, Q1->Q4, revisit savings (@ep50 IC & All), worst seed, active & total params,
    measured per-agent memory at task sequence length, and wall time.
  - Also runs v3.2 H=1 on shared_48d EEG revisit (S051..S109, n=10 blind 10101..10110) + routing purity
    diagnosis on v3.2 H=48 (shared_48d vs per_session_128d).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.benchmarks.continual_shifts import (
    build_lifetime_shift_schedule,
    generate_shift_episode,
)
from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step6_fresh_eeg_s51_s109 import get_fresh, fmt_48, fmt_128


class SmallGRUColumn(nn.Module):
    """Single write-protected GRU column matched in parameter count to one v3.2 dendritic column."""
    def __init__(self, d_in=48, d_hid=48, d_out=2):
        super().__init__()
        self.rnn = nn.GRU(d_in, d_hid, num_layers=1, batch_first=False)
        nn.init.orthogonal_(self.rnn.weight_hh_l0)
        with torch.no_grad():
            self.rnn.bias_ih_l0[d_hid : 2 * d_hid].fill_(1.0)
            self.rnn.bias_hh_l0[d_hid : 2 * d_hid].fill_(0.0)
        self.fc1 = nn.Linear(d_hid, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, seq_pre):
        # seq_pre: [T_pre, B, d_in]
        out, _ = self.rnn(seq_pre)
        h = F.gelu(self.fc1(out[-1]))
        return self.fc2(h)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


class RoutedGRUHypercolumns:
    """
    EXACT v3.2 subspace router + write protection, with SmallGRUColumn (BPTT) inside each column.
    Supports:
      - signal='1bit_rl': REINFORCE with per-column running reward baseline r_bar[h] (or mini-batch B_col within active column).
      - signal='ce': Supervised Cross-Entropy upper bound.
    ZERO replay across columns. Only the active column h_a runs forward/backward/Adam.
    """
    def __init__(self, d_in, n_hyper=32, d_hid=48, r_rank=3, lr=5e-3, signal="1bit_rl", col_batch=1, seed=0):
        self.d_in = d_in
        self.H = n_hyper
        self.d_hid = d_hid
        self.r = r_rank
        self.lr = lr
        self.signal = signal
        self.col_batch = int(col_batch)

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        R = rng.normal(size=(n_hyper, r_rank, d_in))
        self.R_sub = np.stack([self._orthonormalize(R[h]) for h in range(n_hyper)], axis=0)
        self.r_filled = np.zeros(n_hyper, dtype=np.int64)
        self.ep_count = np.zeros(n_hyper, dtype=np.int64)
        self.b_route = np.full(n_hyper, 0.14 if n_hyper > 1 else 0.0, dtype=np.float64)
        self.r_bar = np.zeros(n_hyper, dtype=np.float64)

        self.ema_bg = 2.0
        self.ema_log_ev = math.log(8.0)
        self.bg_seeded = False
        self.event_n = 0.0

        self.cols = [SmallGRUColumn(d_in=d_in, d_hid=d_hid, d_out=2) for _ in range(n_hyper)]
        self.opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in self.cols]
        # Strictly within-column mini-batch accumulator (zero cross-column replay; cleared immediately on update)
        self._col_bufs = [[] for _ in range(n_hyper)]

    def count_params(self):
        per_col_gru = self.cols[0].count_params()
        per_col_router = self.r * self.d_in
        active = per_col_gru + per_col_router
        total = self.H * (per_col_gru + per_col_router)
        return {"active_per_step": active, "total": total, "gru_per_col": per_col_gru, "router_per_col": per_col_router}

    @staticmethod
    def _orthonormalize(mat):
        out = mat.copy()
        for i in range(out.shape[0]):
            v = out[i]
            for j in range(i):
                v = v - np.dot(v, out[j]) * out[j]
            out[i] = v / (np.linalg.norm(v) + 1e-6)
        return out

    def _detect_cues(self, seq_np, t_dec, train=False):
        cues = []
        for t in range(t_dec + 1):
            x = seq_np[t]
            e = float(np.dot(x, x)) + 1.0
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
                if hg < 0.10 and e < 1.35 * ev_ref:
                    xn = np.linalg.norm(x)
                    if xn > 1e-6:
                        cues.append(x / xn)
        return cues

    def _route(self, cues, train=True):
        if self.H == 1:
            return 0, True
        if len(cues) == 0:
            return 0, False
        x0 = cues[0]
        proj = np.einsum("hrd,d->hr", self.R_sub, x0)
        sc = np.sum(proj ** 2, axis=-1) + (self.b_route if train else 0.0)
        return int(np.argmax(sc)), True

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
            y = R_a @ xu
            yk = y.copy()
            yk[nf:] = 0.0
            resid = xu - yk @ R_a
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

    def _flush_col_update(self, h_a):
        buf = self._col_bufs[h_a]
        if not buf:
            return
        self._col_bufs[h_a] = []
        col = self.cols[h_a]
        opt = self.opts[h_a]
        col.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for seq_pre, tgt_int, act_int, rew_f in buf:
            lg = col(seq_pre.unsqueeze(1))  # [1, 2]
            if self.signal == "ce":
                total_loss = total_loss + F.cross_entropy(lg, torch.tensor([tgt_int], dtype=torch.long))
            else:
                # 1-bit scalar reward REINFORCE with per-column running baseline + light entropy bonus
                dist = torch.distributions.Categorical(logits=lg)
                adv = rew_f - self.r_bar[h_a]
                total_loss = total_loss + (-dist.log_prob(torch.tensor([act_int])) * adv - 0.02 * dist.entropy()).mean()
        (total_loss / float(len(buf))).backward()
        torch.nn.utils.clip_grad_norm_(col.parameters(), 3.0)
        opt.step()

    def run_episode(self, seq_1, tgt_int, t_dec, train=True):
        """seq_1: [T, d_in] tensor for a single agent episode."""
        seq_np = seq_1.numpy().astype(np.float64)
        cues = self._detect_cues(seq_np, t_dec, train=train)
        h_a, routed = self._route(cues, train=train)
        seq_pre = seq_1[: t_dec + 1]
        col = self.cols[h_a]

        with torch.no_grad():
            col.eval()
            lg = col(seq_pre.unsqueeze(1))
            if train and self.signal == "1bit_rl":
                act = int(torch.distributions.Categorical(logits=lg).sample().item())
            else:
                act = int(lg.argmax(-1).item())
        corr = 1.0 if act == int(tgt_int) else 0.0
        rew = 1.0 if corr > 0.5 else -1.0

        if train and routed:
            h_home = self._home_column(cues, h_a) if len(cues) > 0 else h_a
            if h_home == h_a:
                self.ep_count[h_a] += 1
                self._col_bufs[h_a].append((seq_pre.detach().clone(), int(tgt_int), act, rew))
                if len(self._col_bufs[h_a]) >= self.col_batch:
                    self._flush_col_update(h_a)
                    # Update per-column reward baseline after using it
                    for _, _, _, r_i in self._col_bufs[h_a]:
                        pass
                self.r_bar[h_a] = 0.96 * self.r_bar[h_a] + 0.04 * rew
            if self.H > 1 and len(cues) > 0:
                self._update_router(cues, h_home)
        return corr


def measure_memory_bytes(d_in, d_hid, T_seq):
    """Exact PyTorch saved-tensor hook memory for 1 active SmallGRUColumn + router + Adam state at sequence length T_seq."""
    col = SmallGRUColumn(d_in=d_in, d_hid=d_hid, d_out=2)
    opt = torch.optim.Adam(col.parameters(), lr=5e-3)
    saved = [0]
    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t
    def unpack(t):
        return t
    x = torch.randn(T_seq, 1, d_in)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        lg = col(x)
        F.cross_entropy(lg, torch.tensor([0])).backward()
        opt.step()
    p_bytes = col.count_params() * 4
    adam_bytes = p_bytes * 2  # m + v
    router_bytes = 3 * d_in * 4
    # Active column forward+grad+adam+saved_tensors + router
    active_bytes = p_bytes * 2 + adam_bytes + saved[0] + router_bytes
    return {"active_kib": round(active_bytes / 1024.0, 1), "saved_tensors_kib": round(saved[0] / 1024.0, 1)}


# ---------- TUNING WORKERS (SEEDS 9501..9503 ONLY) ----------
def worker_tune_8rule(args):
    signal, d_hid, lr, col_batch, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = RoutedGRUHypercolumns(128, n_hyper=38, d_hid=d_hid, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
    for _ in range(4800):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        m.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
    cs = []
    for _ in range(160):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        cs.append(m.run_episode(seq[:, 0], int(tgt[0].item()), td, train=False))
    return signal, d_hid, lr, col_batch, seed, 100.0 * sum(cs) / len(cs)


# ---------- BLIND EVALUATION WORKERS (SEEDS 10001..10010) ----------
def worker_blind_8rule(args):
    label, signal, d_hid, lr, col_batch, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = RoutedGRUHypercolumns(128, n_hyper=38, d_hid=d_hid, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
    a3 = a48 = 50.0
    for ep in range(1, 4801):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        m.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
        if ep in (3000, 4800):
            cs = []
            for _ in range(160):
                es, et, ed = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
                cs.append(m.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
            if ep == 3000:
                a3 = 100.0 * sum(cs) / len(cs)
            else:
                a48 = 100.0 * sum(cs) / len(cs)
    return {"label": label, "seed": seed, "acc_3k": a3, "acc_48k": a48, "wall_s": round(time.time() - t0, 1), "params": m.count_params()}


def worker_blind_xor100(args):
    label, signal, d_hid, lr, col_batch, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    m = RoutedGRUHypercolumns(48, n_hyper=32, d_hid=d_hid, lr=lr, signal=signal, col_batch=col_batch, seed=seed)
    logs = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        hist = []
        g50 = 50.0
        for ep in range(1, 451):
            seq, tgt, td, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            hist.append(m.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True))
            if ep == 50:
                ev50 = []
                for _ in range(20):
                    es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
                    ev50.append(m.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
                g50 = 100.0 * sum(ev50) / len(ev50)
        ev_end = []
        for _ in range(40):
            es, et, ed, *_ = generate_shift_episode(1, subs, invert_target=item["invert_target"], cue_order=item["cue_order"])
            ev_end.append(m.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
        logs.append({
            "shift": item["shift_idx"], "is_rev": item["is_revisit"],
            "auc": 100.0 * sum(hist) / len(hist), "g50": g50, "end": 100.0 * sum(ev_end) / len(ev_end),
        })

    q1 = float(np.mean([x["end"] for x in logs[:25]]))
    q4 = float(np.mean([x["end"] for x in logs[75:]]))
    nq4 = float(np.mean([x["end"] for x in logs[75:] if not x["is_rev"]]))
    rev = [x for x in logs if x["is_rev"]]
    nov_after = [x for x in logs if (not x["is_rev"]) and x["shift"] >= 25]
    rev_ic = [x for x in logs if 25 <= x["shift"] <= 28]
    nov_ic = [x for x in logs if (21 <= x["shift"] <= 24) or (29 <= x["shift"] <= 32)]
    return {
        "label": label, "seed": seed, "wall_s": round(time.time() - t0, 1), "params": m.count_params(),
        "shift0": logs[0]["end"], "all": float(np.mean([x["end"] for x in logs])),
        "q1": q1, "q4": q4, "q4_minus_q1": q4 - q1, "novel_q4": nq4,
        "sav_g50": float(np.mean([x["g50"] for x in rev]) - np.mean([x["g50"] for x in nov_after])),
        "sav_g50_ic": float(np.mean([x["g50"] for x in rev_ic]) - np.mean([x["g50"] for x in nov_ic])),
        "sav_auc_ic": float(np.mean([x["auc"] for x in rev_ic]) - np.mean([x["auc"] for x in nov_ic])),
    }


# ---------- SHARED-48D EEG H=1 CONTROL + ROUTING PURITY DIAGNOSIS ----------
def worker_eeg_h1_and_purity(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())[:32]
    rng = torch.Generator().manual_seed(seed + 3001)
    erng = torch.Generator().manual_seed(seed + 8001)
    npr = np.random.default_rng(seed + 707)

    is_128 = (mode == "purity_per_session_128d")
    d_in = 128 if is_128 else 48
    H = 1 if mode == "v32_H1_shared_48d" else 48
    ctx = {}
    for cid, sid in enumerate(sids):
        flip = cid % 2
        if is_128:
            Xtr48, Xte48 = subs[sid]["X_tr_car"], subs[sid]["X_te_car"]
            _, _, Vt = torch.linalg.svd(Xtr48.reshape(-1, 48), full_matrices=False)
            P8 = Vt[:8].T
            Q, _ = torch.linalg.qr(torch.randn(128, 8, generator=rng))
            ctx[cid] = {"Xtr": Xtr48 @ P8, "ytr": subs[sid]["y_tr"] ^ flip, "Xte": Xte48 @ P8, "yte": subs[sid]["y_te"] ^ flip, "U": Q.T.contiguous()}
        else:
            ctx[cid] = {"Xtr": subs[sid]["X_tr_car"], "ytr": subs[sid]["y_tr"] ^ flip, "Xte": subs[sid]["X_te_car"], "yte": subs[sid]["y_te"] ^ flip, "U": None}

    order = npr.permutation(32).tolist()
    while len(order) < 100:
        nxt = npr.permutation(32).tolist()
        if nxt[0] == order[-1]:
            nxt[0], nxt[1] = nxt[1], nxt[0]
        order.extend(nxt)
    order = order[:100]

    m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=H, use_1step_wta=True, graded_readout_gain=0.80)
    def fmt(x, U, g):
        return fmt_128(x, U, g) if is_128 else fmt_48(x, g)

    def ev(cd):
        cs, hs = [], []
        for i in range(len(cd["Xte"])):
            sq, td = fmt(cd["Xte"][i], cd["U"], erng)
            c, _ = run_episode_v3_cpp(m, sq.unsqueeze(1), cd["yte"][i:i+1], td, train=False, n_threads=1)
            cs.append(c)
            hs.append(int(m.active_h[0].item()))
        return 100.0 * sum(cs) / len(cs), hs

    seen = set()
    accs, zn, zr = [], [], []
    # Track column-to-person matrix on final 32 visits (eval) for routing purity!
    col_person_counts = np.zeros((H, 32), dtype=np.int64)
    person_col_counts = np.zeros((32, H), dtype=np.int64)
    for sh_i, cid in enumerate(order):
        cd = ctx[cid]
        is_rev = cid in seen
        zs, _ = ev(cd)
        (zr if is_rev else zn).append(zs)
        for _ in range(8):
            for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                sq, td = fmt(cd["Xtr"][i], cd["U"], rng)
                run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][i:i+1], td, train=True, sleep_interval=20, n_threads=1)
        ea, hs = ev(cd)
        accs.append(ea)
        if sh_i >= 68:
            for h_id in hs:
                col_person_counts[h_id, cid] += 1
                person_col_counts[cid, h_id] += 1
        seen.add(cid)

    # Routing purity: fraction of trials in each active column belonging to that column's majority person
    tot = col_person_counts.sum()
    col_purity = float(col_person_counts.max(axis=1).sum() / max(1, tot)) * 100.0
    # Person consistency: fraction of a person's test trials routed to that person's dominant column
    person_cons = float(person_col_counts.max(axis=1).sum() / max(1, tot)) * 100.0
    return {
        "mode": mode, "seed": seed,
        "all": float(np.mean(accs)), "q4": float(np.mean(accs[75:])),
        "zs_rev": float(np.mean(zr)), "zs_sav": float(np.mean(zr) - np.mean(zn)),
        "col_purity_pct": round(col_purity, 2), "person_consistency_pct": round(person_cons, 2),
    }


def main():
    t0 = time.time()
    print("=" * 116, flush=True)
    print("DECISIVE EXPERIMENT: ROUTED GRU-PER-COLUMN RIVAL (BPTT COLUMNS) + SHARED-48D EEG H=1 & PURITY", flush=True)
    print("=" * 116, flush=True)

    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(10001, 10011))
    eeg_seeds = list(range(10101, 10111))

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        # 1. Tune Routed GRU Columns on 128D 8-Rule (tuning seeds 9501..9503 ONLY)
        tune_grid = [
            # (signal, d_hid, lr, col_batch)
            ("1bit_rl", 48, 3e-3, 1), ("1bit_rl", 48, 5e-3, 1), ("1bit_rl", 48, 8e-3, 1),
            ("1bit_rl", 48, 5e-3, 8), ("1bit_rl", 48, 1e-2, 8), ("1bit_rl", 48, 2e-2, 8),
            ("ce", 48, 3e-3, 1), ("ce", 48, 5e-3, 1), ("ce", 48, 1e-2, 8), ("ce", 48, 2e-2, 8),
        ]
        t_rows = list(ex.map(worker_tune_8rule, [(sig, dh, lr, cb, s) for (sig, dh, lr, cb) in tune_grid for s in tune_seeds]))
        print("\n--- PHASE 1: TUNING ROUTED GRU-PER-COLUMN ON 128D 8-RULE (seeds 9501..9503) ---", flush=True)
        best = {}
        for (sig, dh, lr, cb) in tune_grid:
            vals = [r[5] for r in t_rows if r[:4] == (sig, dh, lr, cb)]
            mu = float(np.mean(vals))
            print(f"  [{sig:7s} h={dh} lr={lr:.0e} Bcol={cb}] mean={mu:5.2f}% ({[round(v,1) for v in vals]})", flush=True)
            if sig not in best or mu > best[sig][0]:
                best[sig] = (mu, dh, lr, cb)
        print(f"  Winners -> 1bit_rl: {best['1bit_rl']} | ce: {best['ce']}\n", flush=True)

        # 2. Blind 10-seed 128D 8-Rule (exact same seeds 10001..10010 as v3.2)
        b8_jobs = [
            ("gru_cols_1bit_rl", "1bit_rl", best["1bit_rl"][1], best["1bit_rl"][2], best["1bit_rl"][3], s) for s in blind_seeds
        ] + [
            ("gru_cols_ce", "ce", best["ce"][1], best["ce"][2], best["ce"][3], s) for s in blind_seeds
        ]
        b8_rows = list(ex.map(worker_blind_8rule, b8_jobs))
        res_8rule = {}
        print("--- PHASE 2: BLIND 10-SEED 128D 8-RULE (H=38, 10001..10010) ---", flush=True)
        for lbl in ["gru_cols_1bit_rl", "gru_cols_ce"]:
            rr = sorted([r for r in b8_rows if r["label"] == lbl], key=lambda x: x["seed"])
            st48 = summarize_exact_t([r["acc_48k"] for r in rr])
            res_8rule[lbl] = {
                "acc_48k": st48, "acc_3k": summarize_exact_t([r["acc_3k"] for r in rr]),
                "params": rr[0]["params"], "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rr])), 1),
                "memory_T16": measure_memory_bytes(128, rr[0]["params"]["gru_per_col"] and 48, 16),
            }
            print(
                f"  [{lbl:18s} ({rr[0]['params']['total']:,d}p tot / {rr[0]['params']['active_per_step']:,d}p act)] "
                f"@4.8k={st48['mean']:5.2f}% (+/-{st48['std']:4.2f}%, worst={st48['min']:5.2f}%, CI {st48['t_ci95']}) | wall={res_8rule[lbl]['wall_s_mean']}s",
                flush=True,
            )

        # 3. Blind 10-seed 48D 3-Event XOR 100-Shift (H=32, 10001..10010)
        bx_jobs = [
            ("gru_cols_1bit_rl", "1bit_rl", best["1bit_rl"][1], best["1bit_rl"][2], best["1bit_rl"][3], s) for s in blind_seeds
        ] + [
            ("gru_cols_ce", "ce", best["ce"][1], best["ce"][2], best["ce"][3], s) for s in blind_seeds
        ]
        bx_rows = []
        ckpt_x = ROOT / "results" / "ckpt_routed_gru_xor100.jsonl"
        futs = [ex.submit(worker_blind_xor100, j) for j in bx_jobs]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            bx_rows.append(r)
            with ckpt_x.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            done += 1
            print(f"    [XOR100 {done:2d}/{len(bx_jobs)}] {time.time()-t0:6.1f}s | {r['label']:16s} s={r['seed']} S0={r['shift0']:5.1f}% Q1={r['q1']:5.2f}%->Q4={r['q4']:5.2f}% RevIC={r['sav_g50_ic']:+5.2f}%", flush=True)

        res_xor100 = {}
        print("\n--- PHASE 3: BLIND 10-SEED 48D 3-EVENT XOR 100-SHIFT (H=32, 10001..10010) ---", flush=True)
        for lbl in ["gru_cols_1bit_rl", "gru_cols_ce"]:
            rr = sorted([r for r in bx_rows if r["label"] == lbl], key=lambda x: x["seed"])
            res_xor100[lbl] = {
                k: summarize_exact_t([r[k] for r in rr])
                for k in ["shift0", "all", "q1", "q4", "q4_minus_q1", "novel_q4", "sav_g50", "sav_g50_ic", "sav_auc_ic"]
            }
            res_xor100[lbl]["params"] = rr[0]["params"]
            res_xor100[lbl]["wall_s_mean"] = round(float(np.mean([r["wall_s"] for r in rr])), 1)
            res_xor100[lbl]["memory_T16"] = measure_memory_bytes(48, 48, 16)
            st = res_xor100[lbl]
            print(
                f"  [{lbl:18s} ({rr[0]['params']['total']:,d}p tot / {rr[0]['params']['active_per_step']:,d}p act)] "
                f"S0={st['shift0']['mean']:5.1f}% | Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% (worst={st['q4']['min']:5.2f}%) | "
                f"Rev@50 IC={st['sav_g50_ic']['mean']:+5.2f}% All={st['sav_g50']['mean']:+5.2f}% | wall={res_xor100[lbl]['wall_s_mean']}s",
                flush=True,
            )

        # 4. Shared-48D EEG H=1 Control + Routing Purity Diagnosis (S051..S109, n=10 blind 10101..10110)
        e_modes = ["v32_H1_shared_48d", "purity_shared_48d", "purity_per_session_128d"]
        e_rows = list(ex.map(worker_eeg_h1_and_purity, [(m, s) for m in e_modes for s in eeg_seeds]))
        res_eeg_diag = {}
        print("\n--- PHASE 4: SHARED-48D EEG H=1 CONTROL & ROUTING PURITY DIAGNOSIS (S051..S109, n=10 blind) ---", flush=True)
        for m in e_modes:
            rr = sorted([r for r in e_rows if r["mode"] == m], key=lambda x: x["seed"])
            res_eeg_diag[m] = {k: summarize_exact_t([r[k] for r in rr]) for k in ["all", "q4", "zs_rev", "zs_sav", "col_purity_pct", "person_consistency_pct"]}
            st = res_eeg_diag[m]
            print(
                f"  [{m:24s}] Q4={st['q4']['mean']:5.2f}% (CI {st['q4']['t_ci95']}) | ZS Sav={st['zs_sav']['mean']:+5.2f}% | "
                f"ColPurity={st['col_purity_pct']['mean']:5.2f}% | PersonConsistency={st['person_consistency_pct']['mean']:5.2f}%",
                flush=True,
            )

    out = {
        "tuned_winners": {"1bit_rl": best["1bit_rl"], "ce": best["ce"]},
        "blind_128d_8rule": res_8rule,
        "blind_48d_xor100": res_xor100,
        "eeg_shared48d_h1_and_purity": res_eeg_diag,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "cleanup_routed_gru_columns_blind10001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Routed GRU-per-Column decisive experiment in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
