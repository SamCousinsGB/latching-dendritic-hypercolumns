"""
Stage 3E-2b: 50-Subject, 100-Shift Real Human 64-Channel Motor BCI Benchmark
Dataset: PhysioNet EEG Motor Movement/Imagery (eegmmidb v1.0.0, Schalk et al., IEEE TBME 2004).
All 50 real human subjects (S001..S050), Fists vs Feet (runs 5,6,9,10 train -> runs 13,14 strictly held-out test).
Features: 100% unsupervised Common Average Reference (CAR) + 24 sensorimotor ch mu (8-13Hz) & beta (13-30Hz)
log-bandpower (48D) across 2 physiological ERD/ERS windows (Prep 0.5-2.0s, Exec 2.0-3.5s). Linear Ridge ceiling = 73.27%.

ZERO changes to frozen Stage 1 (v2.1) or sealed Stage 2 (v3.1).
Fresh blind seeds: 9201..9205 (baseline LRs tuned separately on seed 9191, S001..S010 10-shift check).

Protocols:
  1. Within-Subject Real Human Decoding (all 50 real humans x 3 blind seeds 9201..9203, Clean & +4.5x EMG Burst):
     Ridge Linear Ceiling (supervised), GRU-CE (supervised, lr=3e-3), PPO-GRU (1-bit RL, lr=1e-3), v3.1 (H=1, 1-bit RL).
  2. Pure Unmodified 48D Real EEG 100-Shift Continual Plasticity Stream (n=5 blind seeds 9201..9205, Clean & +EMG):
     100 unbroken shifts cycling twice across all 50 real human brains with alternating brain-to-effector polarity
     (static population classifier = 50.0%; zero replay, zero shift notifications, zero extra context dimensions).
     Plus 50-human unflipped natural control stream (S001..S050).
  3. Real-Human Multi-Session Chronic BCI in 128D Frozen-Encoder Space + Revisit Retention (n=5 blind seeds 9201..9205):
     32 real human brains (causal unsupervised 8D PCA of 48D CAR EEG, preserving 71.2% Ridge ceiling) embedded via fixed
     orthonormal session projections into 128D, streamed over 100 unbroken shifts (~3 revisits/subject, zero labels, zero replay).
     Tests v3.1 H=48 (97.9% write-sparse, 1-bit RL) vs Plain GRU, GRU+CBP, GRU+S&P, PPO-GRU on Q1->Q4 & zero-shot revisit retention.
"""

import concurrent.futures
import json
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
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb
from s2_p4a_scaling_probe import summarize

CACHE_PATH = ROOT / "data" / "bci" / "physionet_s01_s50_fists_feet_48d.pt"

# Tuned on seed 9191 (10 real-human shifts, completely disjoint from blind 9201..9205)
TUNED_LR = {
    "gru_plain_ce": 3e-3,
    "gru_cbp_ce": 3e-3,
    "gru_sp_ce": 1e-2,
    "ppo_gru_rl": 1e-3,
}

_SUBS_CACHE = None


def get_subs():
    global _SUBS_CACHE
    if _SUBS_CACHE is None:
        _SUBS_CACHE = torch.load(CACHE_PATH, weights_only=False)
    return _SUBS_CACHE


def fmt_trial_48d(x2, gain=0.8, add_emg=False, rng=None):
    """
    Wrap 2 physiological ERD/ERS windows [2, 48] (Prep 0.5-2.0s, Exec 2.0-3.5s) into T=10 stream:
      t=0,1 quiet | t=2 Prep | t=3 quiet | t=4 Exec | t=5 quiet | t=6 decision | t=7..9 ITI.
    Optional 4.5x high-amplitude EMG blink/jaw artifact burst injected on t=3 or t=5.
    """
    seq = 0.08 * torch.randn(10, 48, generator=rng)
    for k, pos in enumerate([2, 4]):
        v = x2[k]
        seq[pos] = v / (v.norm() + 1e-6) * (3.0 * gain)
    if add_emg:
        td = 3 if int(torch.randint(0, 2, (1,), generator=rng).item()) == 0 else 5
        b = torch.randn(48, generator=rng)
        seq[td] = b / (b.norm() + 1e-6) * (3.0 * gain * 2.5)
    return seq, 6


def fmt_trial_128d(x2_8d, U_proj, gain=0.8, rng=None):
    """Embed causal unsupervised 8D real-EEG windows [2, 8] into 128D via fixed orthonormal session basis U_proj [8, 128]."""
    seq = 0.05 * torch.randn(10, 128, generator=rng)
    for k, pos in enumerate([2, 4]):
        v = x2_8d[k] @ U_proj  # [128]
        seq[pos] = v / (v.norm() + 1e-6) * (3.0 * gain)
    return seq, 6


def eval_v3_48d(model, Xte, yte, add_emg=False, rng=None):
    cs = []
    for i in range(len(Xte)):
        sq, td = fmt_trial_48d(Xte[i], add_emg=add_emg, rng=rng)
        c, _ = run_episode_v3_cpp(model, sq.unsqueeze(1), yte[i:i+1], td, train=False, n_threads=1)
        cs.append(c)
    return 100.0 * sum(cs) / len(cs)


def eval_gru_48d(net, Xte, yte, add_emg=False, rng=None):
    net.eval()
    cs = []
    with torch.no_grad():
        for i in range(len(Xte)):
            sq, td = fmt_trial_48d(Xte[i], add_emg=add_emg, rng=rng)
            lg, _, _ = net.forward_episode(sq.unsqueeze(1), td, reset_episode=True)
            cs.append(float((lg.argmax(-1) == yte[i:i+1]).item()))
    net.train()
    return 100.0 * sum(cs) / len(cs)


def eval_v3_128d(model, Xte8, yte, U_proj, rng=None):
    cs = []
    for i in range(len(Xte8)):
        sq, td = fmt_trial_128d(Xte8[i], U_proj, rng=rng)
        c, _ = run_episode_v3_cpp(model, sq.unsqueeze(1), yte[i:i+1], td, train=False, n_threads=1)
        cs.append(c)
    return 100.0 * sum(cs) / len(cs)


def eval_gru_128d(net, Xte8, yte, U_proj, rng=None):
    net.eval()
    cs = []
    with torch.no_grad():
        for i in range(len(Xte8)):
            sq, td = fmt_trial_128d(Xte8[i], U_proj, rng=rng)
            lg, _, _ = net.forward_episode(sq.unsqueeze(1), td, reset_episode=True)
            cs.append(float((lg.argmax(-1) == yte[i:i+1]).item()))
    net.train()
    return 100.0 * sum(cs) / len(cs)


def gru_train_pass(net, opt, mode, Xtr, ytr, fmt_fn, bs, rng, step_counter):
    perm = torch.randperm(len(Xtr), generator=rng)
    for b0 in range(0, len(Xtr), bs):
        bidx = perm[b0:b0+bs].tolist()
        seqs, tgts = [], []
        for idx in bidx:
            sq, td = fmt_fn(Xtr[idx])
            seqs.append(sq); tgts.append(ytr[idx])
        S = torch.stack(seqs, 1); Y = torch.stack(tgts)
        if mode == "ppo_gru_rl":
            with torch.no_grad():
                lg, val, _ = net.forward_episode(S, td, reset_episode=True)
                d1 = torch.distributions.Categorical(logits=lg)
                act = d1.sample(); lp = d1.log_prob(act)
                rew = (act == Y).float() * 2.0 - 1.0
            adv = (rew - val)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                lg2, val2, _ = net.forward_episode(S, td, reset_episode=True)
                d2 = torch.distributions.Categorical(logits=lg2)
                ratio = torch.exp(d2.log_prob(act) - lp)
                loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.5 * F.mse_loss(val2, rew) - 0.02 * d2.entropy().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        else:
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(S, td, reset_episode=True)
            F.cross_entropy(lg, Y).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            step_counter += 1
            if mode == "gru_cbp_ce":
                net.apply_cbp_step(opt)
            elif mode == "gru_sp_ce" and (step_counter % 5 == 0):
                apply_shrink_and_perturb(net, shrink_lambda=0.995, perturb_sigma=0.005)
    return step_counter


def worker_protocol1(args):
    mode, subj_id, seed, add_emg = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_subs()
    sd = subs[subj_id]
    Xtr, ytr, Xte, yte = sd["X_tr_car"], sd["y_tr"], sd["X_te_car"], sd["y_te"]
    rng = torch.Generator().manual_seed(seed + subj_id * 17)
    eval_rng = torch.Generator().manual_seed(seed + subj_id * 17 + 9999)
    n_passes = 8

    if mode == "v31_1bit_rl":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for _ in range(n_passes):
            for idx in torch.randperm(len(Xtr), generator=rng).tolist():
                sq, td = fmt_trial_48d(Xtr[idx], add_emg=add_emg, rng=rng)
                run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[idx:idx+1], td, train=True, sleep_interval=20, n_threads=1)
        return mode, subj_id, seed, add_emg, eval_v3_48d(m, Xte, yte, add_emg=add_emg, rng=eval_rng)
    else:
        net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0)
        opt = torch.optim.Adam(net.parameters(), lr=TUNED_LR[mode])
        bs = 16 if mode == "ppo_gru_rl" else 8
        sc = 0
        with torch.enable_grad():
            for _ in range(n_passes):
                sc = gru_train_pass(net, opt, mode, Xtr, ytr, lambda x: fmt_trial_48d(x, add_emg=add_emg, rng=rng), bs, rng, sc)
        return mode, subj_id, seed, add_emg, eval_gru_48d(net, Xte, yte, add_emg=add_emg, rng=eval_rng)


def worker_protocol2(args):
    """100-shift pure unmodified 48D real human EEG stream (or 50-shift unflipped natural control)."""
    mode, seed, add_emg, unflipped = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_subs()
    rng = torch.Generator().manual_seed(seed + 1001)
    eval_rng = torch.Generator().manual_seed(seed + 9001)
    np_rng = np.random.default_rng(seed + 505)

    if unflipped:
        # Pure natural unmodified 50-human stream, zero polarity flips
        order = np_rng.permutation(np.arange(1, 51)).tolist()
        shifts = [(s, 0) for s in order]
    else:
        # 100 unbroken shifts across all 50 real humans x 2 cycles with alternating polarity
        c1 = np_rng.permutation(np.arange(1, 51)).tolist()
        c2 = np_rng.permutation(np.arange(1, 51)).tolist()
        order = c1 + c2
        shifts = [(s, k % 2) for k, s in enumerate(order)]

    n_passes = 8
    accs = []
    if mode == "v31_1bit_rl":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for s, flip in shifts:
            Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
            Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
            for _ in range(n_passes):
                for idx in torch.randperm(len(Xtr), generator=rng).tolist():
                    sq, td = fmt_trial_48d(Xtr[idx], add_emg=add_emg, rng=rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[idx:idx+1], td, train=True, sleep_interval=20, n_threads=1)
            accs.append(eval_v3_48d(m, Xte, yte, add_emg=add_emg, rng=eval_rng))
    else:
        net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0, use_cbp=(mode == "gru_cbp_ce"))
        opt = torch.optim.Adam(net.parameters(), lr=TUNED_LR[mode])
        bs = 16 if mode == "ppo_gru_rl" else 8
        sc = 0
        with torch.enable_grad():
            for s, flip in shifts:
                Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
                Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
                for _ in range(n_passes):
                    sc = gru_train_pass(net, opt, mode, Xtr, ytr, lambda x: fmt_trial_48d(x, add_emg=add_emg, rng=rng), bs, rng, sc)
                accs.append(eval_gru_48d(net, Xte, yte, add_emg=add_emg, rng=eval_rng))

    n = len(accs)
    q = n // 4
    return {
        "mode": mode, "seed": seed, "add_emg": add_emg, "unflipped": unflipped,
        "all_mean": round(float(np.mean(accs)), 2),
        "q1": round(float(np.mean(accs[:q])), 2),
        "q2": round(float(np.mean(accs[q:2*q])), 2),
        "q3": round(float(np.mean(accs[2*q:3*q])), 2),
        "q4": round(float(np.mean(accs[3*q:])), 2),
        "q4_minus_q1": round(float(np.mean(accs[3*q:]) - np.mean(accs[:q])), 2),
    }


def worker_protocol3(args):
    """
    Protocol 3: 100-Shift Real-Human Multi-Session Chronic BCI in 128D Frozen-Encoder Space + Revisit Retention.
    32 real human brains (S001..S032), causal unsupervised 8D PCA (fit strictly on each subject's train runs)
    embedded into 128D via fixed per-session orthonormal basis U_s (with balanced random session polarity),
    streamed across 100 unbroken sessions (~3 visits per real human brain, zero shift labels, zero replay).
    """
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_subs()
    rng = torch.Generator().manual_seed(seed + 3001)
    eval_rng = torch.Generator().manual_seed(seed + 8001)
    np_rng = np.random.default_rng(seed + 707)

    # Prepare 32 real human subjects with strictly causal unsupervised 8D PCA + fixed orthonormal 8->128 session basis
    n_ctx = 32
    ctx_data = {}
    # Draw 32 session orthonormal 8x128 projections from seed-specific generator
    for cid in range(n_ctx):
        sid = cid + 1
        Xtr48 = subs[sid]["X_tr_car"]  # [N_tr, 2, 48]
        Xte48 = subs[sid]["X_te_car"]  # [N_te, 2, 48]
        # Unsupervised SVD strictly on train runs
        _, _, Vt = torch.linalg.svd(Xtr48.reshape(-1, 48), full_matrices=False)
        P8 = Vt[:8].T  # [48, 8]
        Xtr8 = Xtr48 @ P8
        Xte8 = Xte48 @ P8
        # Random orthonormal 8x128 session subspace
        G = torch.randn(128, 8, generator=rng)
        Q, _ = torch.linalg.qr(G)
        U_proj = Q.T.contiguous()  # [8, 128]
        flip = int(cid % 2)
        ctx_data[cid] = {
            "Xtr8": Xtr8, "ytr": subs[sid]["y_tr"] ^ flip,
            "Xte8": Xte8, "yte": subs[sid]["y_te"] ^ flip,
            "U": U_proj,
        }

    # Build 100-shift unbroken stream: visit all 32 real humans once (shifts 0..31), then 68 revisits (shifts 32..99)
    order = np_rng.permutation(n_ctx).tolist()
    while len(order) < 100:
        nxt = np_rng.permutation(n_ctx).tolist()
        if nxt[0] == order[-1]:
            nxt[0], nxt[1] = nxt[1], nxt[0]
        order.extend(nxt)
    order = order[:100]

    n_passes = 8
    seen = set()
    accs_all = []
    zs_novel, zs_revisit = [], []
    p1_novel, p1_revisit = [], []
    write_sparsity = 0.0

    if mode == "v31_H48_1bit_rl":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=48, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for cid in order:
            cd = ctx_data[cid]
            is_rev = cid in seen
            # Measure ZERO-SHOT accuracy right when this real human returns (before any training!)
            zs = eval_v3_128d(m, cd["Xte8"], cd["yte"], cd["U"], rng=eval_rng)
            if is_rev:
                zs_revisit.append(zs)
            else:
                zs_novel.append(zs)
            # Train 8 passes (measure after pass 1 for fast recovery!)
            for p_i in range(n_passes):
                for idx in torch.randperm(len(cd["Xtr8"]), generator=rng).tolist():
                    sq, td = fmt_trial_128d(cd["Xtr8"][idx], cd["U"], rng=rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][idx:idx+1], td, train=True, sleep_interval=20, n_threads=1)
                if p_i == 0:
                    p1 = eval_v3_128d(m, cd["Xte8"], cd["yte"], cd["U"], rng=eval_rng)
                    if is_rev:
                        p1_revisit.append(p1)
                    else:
                        p1_novel.append(p1)
            accs_all.append(eval_v3_128d(m, cd["Xte8"], cd["yte"], cd["U"], rng=eval_rng))
            seen.add(cid)
        write_sparsity = round(100.0 * (1.0 - 1.0 / 48.0), 2)
    else:
        net = TunedRecurrentBaseline("gru", d_in=128, d_hid=64, bias_retain=1.0, use_cbp=(mode == "gru_cbp_ce"))
        opt = torch.optim.Adam(net.parameters(), lr=TUNED_LR[mode])
        bs = 16 if mode == "ppo_gru_rl" else 8
        sc = 0
        with torch.enable_grad():
            for cid in order:
                cd = ctx_data[cid]
                is_rev = cid in seen
                zs = eval_gru_128d(net, cd["Xte8"], cd["yte"], cd["U"], rng=eval_rng)
                if is_rev:
                    zs_revisit.append(zs)
                else:
                    zs_novel.append(zs)
                for p_i in range(n_passes):
                    sc = gru_train_pass(net, opt, mode, cd["Xtr8"], cd["ytr"], lambda x: fmt_trial_128d(x, cd["U"], rng=rng), bs, rng, sc)
                    if p_i == 0:
                        p1 = eval_gru_128d(net, cd["Xte8"], cd["yte"], cd["U"], rng=eval_rng)
                        if is_rev:
                            p1_revisit.append(p1)
                        else:
                            p1_novel.append(p1)
                accs_all.append(eval_gru_128d(net, cd["Xte8"], cd["yte"], cd["U"], rng=eval_rng))
                seen.add(cid)

    return {
        "mode": mode, "seed": seed, "write_sparsity_pct": write_sparsity,
        "all_mean": round(float(np.mean(accs_all)), 2),
        "q1": round(float(np.mean(accs_all[:25])), 2),
        "q4": round(float(np.mean(accs_all[75:])), 2),
        "zs_novel": round(float(np.mean(zs_novel)), 2),
        "zs_revisit": round(float(np.mean(zs_revisit)), 2),
        "zs_savings": round(float(np.mean(zs_revisit) - np.mean(zs_novel)), 2),
        "p1_novel": round(float(np.mean(p1_novel)), 2),
        "p1_revisit": round(float(np.mean(p1_revisit)), 2),
        "p1_savings": round(float(np.mean(p1_revisit) - np.mean(p1_novel)), 2),
    }


def main():
    t0 = time.time()
    print("=" * 118, flush=True)
    print("STAGE 3E-2b: 50-SUBJECT, 100-SHIFT REAL HUMAN 64-CH MOTOR BCI BENCHMARK (PhysioNet S001..S050, CAR 48D)", flush=True)
    print("=" * 118, flush=True)

    subs = get_subs()
    # Compute exact 50-subject Ridge ceiling
    ridge_48, ridge_8 = [], []
    for s in range(1, 51):
        Xtr, ytr = subs[s]["X_tr_car"].mean(1), subs[s]["y_tr"].float() * 2.0 - 1.0
        Xte, yte = subs[s]["X_te_car"].mean(1), subs[s]["y_te"].float() * 2.0 - 1.0
        A = torch.cat([Xtr, torch.ones(len(Xtr), 1)], 1)
        B = torch.cat([Xte, torch.ones(len(Xte), 1)], 1)
        reg = 25.0 * torch.eye(A.shape[1]); reg[-1, -1] = 0.0
        w = torch.linalg.solve(A.T @ A + reg, A.T @ ytr)
        ridge_48.append(100.0 * (((B @ w) > 0) == (yte > 0)).float().mean().item())
        if s <= 32:
            _, _, Vt = torch.linalg.svd(subs[s]["X_tr_car"].reshape(-1, 48), full_matrices=False)
            P8 = Vt[:8].T
            A8 = torch.cat([(subs[s]["X_tr_car"] @ P8).mean(1), torch.ones(len(Xtr), 1)], 1)
            B8 = torch.cat([(subs[s]["X_te_car"] @ P8).mean(1), torch.ones(len(Xte), 1)], 1)
            r8 = 25.0 * torch.eye(A8.shape[1]); r8[-1, -1] = 0.0
            w8 = torch.linalg.solve(A8.T @ A8 + r8, A8.T @ ytr)
            ridge_8.append(100.0 * (((B8 @ w8) > 0) == (yte > 0)).float().mean().item())

    print(f"Supervised Ridge Linear Ceiling (50 real humans, CAR 48D): {np.mean(ridge_48):.2f}% (med {np.median(ridge_48):.2f}%)", flush=True)
    print(f"Supervised Ridge Linear Ceiling (32 real humans, causal 8D PCA): {np.mean(ridge_8):.2f}% (med {np.median(ridge_8):.2f}%)\n", flush=True)

    # ---------------- PROTOCOL 1: WITHIN-SUBJECT (50 REAL HUMANS x 3 BLIND SEEDS) ----------------
    p1_seeds = [9201, 9202, 9203]
    p1_modes = ["v31_1bit_rl", "gru_plain_ce", "ppo_gru_rl"]
    p1_jobs = [(m, s, sd, emg) for emg in [False, True] for m in p1_modes for s in range(1, 51) for sd in p1_seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        p1_rows = list(ex.map(worker_protocol1, p1_jobs))

    p1_summary = {}
    for emg_lbl, emg in [("clean_real_eeg", False), ("real_eeg_plus_emg", True)]:
        p1_summary[emg_lbl] = {}
        print(f"--- PROTOCOL 1: WITHIN-SUBJECT 50 REAL HUMANS ({emg_lbl}, n=50 subjects x 3 blind seeds) ---", flush=True)
        for m in p1_modes:
            subj_means = [np.mean([r[4] for r in p1_rows if r[0] == m and r[1] == sid and r[3] == emg]) for sid in range(1, 51)]
            st = summarize(subj_means)
            p1_summary[emg_lbl][m] = st
            print(f"  [{m:14s}] Mean={st['mean']:5.2f}% (+/-{st['std']:4.2f}%, med {st['median']:5.2f}%, 95% CI [{st['t_ci95'][0]:5.2f}, {st['t_ci95'][1]:5.2f}])", flush=True)
    print(f"  (Protocol 1 finished in {time.time()-t0:.1f}s)\n", flush=True)

    # ---------------- PROTOCOL 2: PURE 48D 100-SHIFT CONTINUAL PLASTICITY + 50-SHIFT NATURAL ----------------
    p2_seeds = [9201, 9202, 9203, 9204, 9205]
    p2_modes = ["v31_1bit_rl", "gru_plain_ce", "gru_cbp_ce", "gru_sp_ce", "ppo_gru_rl"]
    p2_jobs = (
        [(m, sd, False, False) for m in p2_modes for sd in p2_seeds] +
        [(m, sd, True, False) for m in p2_modes for sd in p2_seeds] +
        [(m, sd, False, True) for m in p2_modes for sd in p2_seeds]
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        p2_rows = list(ex.map(worker_protocol2, p2_jobs))

    p2_summary = {}
    for lbl, emg, unfl in [
        ("100shift_clean_48d", False, False),
        ("100shift_emg_48d", True, False),
        ("50shift_natural_unflipped_48d", False, True),
    ]:
        p2_summary[lbl] = {}
        print(f"--- PROTOCOL 2: PURE UNMODIFIED 48D REAL EEG ({lbl}, n=5 blind seeds 9201..9205) ---", flush=True)
        for m in p2_modes:
            mr = [r for r in p2_rows if r["mode"] == m and r["add_emg"] == emg and r["unflipped"] == unfl]
            st_all = summarize([r["all_mean"] for r in mr])
            st_q1 = summarize([r["q1"] for r in mr])
            st_q4 = summarize([r["q4"] for r in mr])
            st_d = summarize([r["q4_minus_q1"] for r in mr])
            p2_summary[lbl][m] = {"all_mean": st_all, "q1": st_q1, "q4": st_q4, "q4_minus_q1": st_d}
            print(
                f"  [{m:14s}] All={st_all['mean']:5.2f}% (+/-{st_all['std']:4.2f}%) | "
                f"Q1={st_q1['mean']:5.2f}% -> Q4={st_q4['mean']:5.2f}% (+/-{st_q4['std']:4.2f}%) | "
                f"Delta(Q4-Q1)={st_d['mean']:+5.2f}%",
                flush=True,
            )
    print(f"  (Protocol 2 finished in {time.time()-t0:.1f}s)\n", flush=True)

    # ---------------- PROTOCOL 3: 100-SHIFT REAL-HUMAN MULTI-SESSION 128D + REVISIT RETENTION ----------------
    p3_modes = ["v31_H48_1bit_rl", "gru_plain_ce", "gru_cbp_ce", "gru_sp_ce", "ppo_gru_rl"]
    p3_jobs = [(m, sd) for m in p3_modes for sd in p2_seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        p3_rows = list(ex.map(worker_protocol3, p3_jobs))

    p3_summary = {}
    print("--- PROTOCOL 3: 100-SHIFT REAL-HUMAN MULTI-SESSION 128D + REVISIT RETENTION (32 real humans, n=5 blind seeds) ---", flush=True)
    for m in p3_modes:
        mr = [r for r in p3_rows if r["mode"] == m]
        st_all = summarize([r["all_mean"] for r in mr])
        st_q1 = summarize([r["q1"] for r in mr])
        st_q4 = summarize([r["q4"] for r in mr])
        st_zsn = summarize([r["zs_novel"] for r in mr])
        st_zsr = summarize([r["zs_revisit"] for r in mr])
        st_zss = summarize([r["zs_savings"] for r in mr])
        st_p1s = summarize([r["p1_savings"] for r in mr])
        p3_summary[m] = {
            "all_mean": st_all, "q1": st_q1, "q4": st_q4,
            "zs_novel": st_zsn, "zs_revisit": st_zsr, "zs_savings": st_zss, "p1_savings": st_p1s,
        }
        print(
            f"  [{m:16s}] Q1={st_q1['mean']:5.2f}% -> Q4={st_q4['mean']:5.2f}% (All={st_all['mean']:5.2f}%) | "
            f"Zero-Shot Revisit={st_zsr['mean']:5.2f}% vs Novel={st_zsn['mean']:5.2f}% (Savings={st_zss['mean']:+5.2f}% +/-{st_zss['std']:4.2f}%) | "
            f"1-Pass Savings={st_p1s['mean']:+5.2f}%",
            flush=True,
        )

    out = {
        "dataset": "PhysioNet EEGBCI v1.0.0 S001..S050 (Fists vs Feet, runs 5,6,9,10 -> 13,14, 100% unsupervised CAR mu+beta 48D)",
        "tuning_seed_disjoint": 9191,
        "blind_seeds": p2_seeds,
        "tuned_baseline_lrs": TUNED_LR,
        "ridge_ceiling_50subj_48d": round(float(np.mean(ridge_48)), 2),
        "ridge_ceiling_32subj_causal8d": round(float(np.mean(ridge_8)), 2),
        "protocol1_within_subject_50humans": p1_summary,
        "protocol2_pure48d_100shifts": p2_summary,
        "protocol3_multisession_128d_revisit": p3_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "s3e2b_real_physionet_50subj_100shifts_blind9201.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full Stage 3E-2b results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
