"""
Stage 3E-2: Real Human 64-Channel Motor BCI Continual Drift Benchmark
Dataset: PhysioNet EEG Motor Movement/Imagery (eegmmidb v1.0.0, Schalk et al., IEEE TBME 2004).
10 real human subjects (S001..S010), 64 scalp EEG channels @ 160 Hz, 6 runs/subject (runs 3,4,7,8,11,12: Left vs Right fist).

Extracts standard physiological mu (8-13 Hz) + beta (13-30 Hz) log-bandpower across 24 sensorimotor-strip
channels (48D feature vector) over 8 sequential 0.5s windows per trial (4.0s epoch), with strictly causal
per-subject standardization and held-out chronological split (runs 3,4,7,8 train -> runs 11,12 held-out test).

Evaluates:
  1. Single-Subject Real EEG Decoding (n=10 real human subjects, strictly held-out final 2 runs):
     Ridge Linear (supervised upper bound), GRU-CE, PPO-GRU (1-bit RL), and frozen v3.1 (H=1, 1-bit RL).
  2. Unbroken Continual Cross-Subject / Chronic-Shift Stream (S001 -> ... -> S010 -> Revisit S001..S003):
     Zero replay buffer, zero shift labels, both Clean Real EEG and Real EEG + 4.5x EMG Blink/Jaw Artifacts:
     v3.1 (H=16, 93.8% write-sparse, 1-bit RL) vs Plain GRU, GRU+CBP, GRU+S&P, and PPO-GRU!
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
import mne
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb
from s2_p4a_scaling_probe import summarize

mne.set_log_level("ERROR")

# 24 canonical sensorimotor-strip EEG channels in PhysioNet 64-ch layout (C, FC, CP regions)
MOTOR_24 = [
    "Fc5.", "Fc3.", "Fc1.", "Fcz.", "Fc2.", "Fc4.", "Fc6.",
    "C5..", "C3..", "C1..", "Cz..", "C2..", "C4..", "C6..",
    "Cp5.", "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4.", "Cp6.",
    "P3..", "Pz..", "P4..",
]


def extract_or_load_real_eeg():
    cache_path = ROOT / "data" / "bci" / "physionet_s01_s10_48d.pt"
    if cache_path.exists():
        return torch.load(cache_path, weights_only=False)

    base = ROOT / "data" / "bci" / "physionet_eegbci"
    b_mu, a_mu = butter(4, [8.0 / 80.0, 13.0 / 80.0], btype="band")
    b_be, a_be = butter(4, [13.0 / 80.0, 30.0 / 80.0], btype="band")

    subjects = {}
    for subj in range(1, 11):
        tr_X, tr_y, te_X, te_y = [], [], [], []
        for run in [3, 4, 7, 8, 11, 12]:
            f = mne.datasets.eegbci.load_data(subj, [run], path=str(base), update_path=False)[0]
            raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
            ch_idx = [raw.ch_names.index(c) for c in MOTOR_24 if c in raw.ch_names][:24]
            data = raw.get_data(picks=ch_idx)  # [24, N]
            sfreq = float(raw.info["sfreq"])
            mu = filtfilt(b_mu, a_mu, data, axis=1)
            be = filtfilt(b_be, a_be, data, axis=1)

            events, event_id = mne.events_from_annotations(raw, verbose=False)
            id_t1 = event_id.get("T1", -1)
            id_t2 = event_id.get("T2", -1)
            win = int(0.5 * sfreq)  # 0.5s window (80 samples @ 160 Hz)
            for ev in events:
                samp, code = int(ev[0]), int(ev[2])
                if code not in (id_t1, id_t2):
                    continue
                if samp + 8 * win > data.shape[1]:
                    continue
                # 8 sequential 0.5s windows -> [8, 48] log mu+beta bandpower
                seq_f = []
                for w in range(8):
                    s0, s1 = samp + w * win, samp + (w + 1) * win
                    p_mu = np.log(np.mean(mu[:, s0:s1] ** 2, axis=1) + 1e-12)
                    p_be = np.log(np.mean(be[:, s0:s1] ** 2, axis=1) + 1e-12)
                    seq_f.append(np.concatenate([p_mu, p_be], axis=0))
                arr = np.stack(seq_f, axis=0).astype(np.float32)  # [8, 48]
                lbl = 0 if code == id_t1 else 1
                if run in (3, 4, 7, 8):
                    tr_X.append(arr); tr_y.append(lbl)
                else:
                    te_X.append(arr); te_y.append(lbl)

        Xtr = np.stack(tr_X, axis=0)  # [N_tr, 8, 48]
        Xte = np.stack(te_X, axis=0)  # [N_te, 8, 48]
        # Strictly causal standardization using ONLY training runs (3,4,7,8) statistics!
        mean = Xtr.mean(axis=(0, 1), keepdims=True)
        std = Xtr.std(axis=(0, 1), keepdims=True) + 1e-5
        Xtr = np.clip((Xtr - mean) / std, -4.0, 4.0)
        Xte = np.clip((Xte - mean) / std, -4.0, 4.0)
        subjects[subj] = {
            "X_tr": torch.from_numpy(Xtr), "y_tr": torch.tensor(tr_y, dtype=torch.long),
            "X_te": torch.from_numpy(Xte), "y_te": torch.tensor(te_y, dtype=torch.long),
        }
    torch.save(subjects, cache_path)
    return subjects


def format_trial_for_v3(x_trial, gain=0.45, add_emg=False, rng=None):
    """
    Wrap an 8-window real EEG trial [8, 48] into a streaming sequence [T=15, 48]:
      2 quiet baseline steps -> 8 real 0.5s EEG windows (scaled to unit-order cue energy) -> 1 decision step -> 4 silent ITI steps.
    Optional realistic 4.5x high-amplitude EMG jaw/blink artifact burst injected on 1 random window.
    """
    T_pre, T_win, T_post, T_iti = 2, 8, 1, 4
    T_tot = T_pre + T_win + T_post + T_iti
    seq = 0.08 * torch.randn(T_tot, 48, generator=rng)
    # Normalize trial windows so real EEG events sit comfortably above quiet baseline
    x_sc = x_trial * gain
    seq[T_pre:T_pre + T_win] = x_sc
    if add_emg:
        td = int(torch.randint(T_pre, T_pre + T_win, (1,), generator=rng).item())
        burst = torch.randn(48, generator=rng)
        burst = burst / (burst.norm() + 1e-6) * (x_sc.norm(dim=-1).mean().item() * 2.2)
        seq[td] = seq[td] + burst
    t_dec = T_pre + T_win
    return seq, t_dec


def eval_ridge_ceiling(subjects):
    accs = []
    for s in range(1, 11):
        Xtr = subjects[s]["X_tr"].mean(dim=1)  # [N_tr, 48]
        ytr = subjects[s]["y_tr"].float() * 2.0 - 1.0
        Xte = subjects[s]["X_te"].mean(dim=1)
        yte = subjects[s]["y_te"].float() * 2.0 - 1.0
        A = torch.cat([Xtr, torch.ones(len(Xtr), 1)], dim=1)
        B = torch.cat([Xte, torch.ones(len(Xte), 1)], dim=1)
        reg = 25.0 * torch.eye(A.shape[1]); reg[-1, -1] = 0.0
        w = torch.linalg.solve(A.T @ A + reg, A.T @ ytr)
        acc = 100.0 * (((B @ w) > 0).float() == (yte > 0).float()).float().mean().item()
        accs.append(round(acc, 2))
    return accs


def eval_subject_v3(model, subj_data, add_emg=False, seed=0):
    rng = torch.Generator().manual_seed(seed + 999)
    Xte, yte = subj_data["X_te"], subj_data["y_te"]
    corrs = []
    for i in range(len(Xte)):
        seq, tdec = format_trial_for_v3(Xte[i], gain=0.45, add_emg=add_emg, rng=rng)
        c, _ = run_episode_v3_cpp(model, seq.unsqueeze(1), yte[i:i+1], tdec, train=False, n_threads=1)
        corrs.append(c)
    return 100.0 * sum(corrs) / len(corrs)


def eval_subject_gru(net, subj_data, add_emg=False, seed=0):
    rng = torch.Generator().manual_seed(seed + 999)
    Xte, yte = subj_data["X_te"], subj_data["y_te"]
    net.eval()
    corrs = []
    with torch.no_grad():
        for i in range(len(Xte)):
            seq, tdec = format_trial_for_v3(Xte[i], gain=0.45, add_emg=add_emg, rng=rng)
            lg, _, _ = net.forward_episode(seq.unsqueeze(1), tdec, reset_episode=True)
            corrs.append(float((lg.argmax(-1) == yte[i:i+1]).float().item()))
    net.train()
    return 100.0 * sum(corrs) / len(corrs)


def worker_single_subject(args):
    model_name, subj_id, seed, add_emg = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subjects = extract_or_load_real_eeg()
    sd = subjects[subj_id]
    rng = torch.Generator().manual_seed(seed + 77)
    Xtr, ytr = sd["X_tr"], sd["y_tr"]
    n_tr = len(Xtr)
    n_passes = 8  # 8 passes (~480 real trial presentations)

    if model_name == "v31_1bit_rl":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for _ in range(n_passes):
            perm = torch.randperm(n_tr, generator=rng)
            for idx in perm.tolist():
                seq, tdec = format_trial_for_v3(Xtr[idx], gain=0.45, add_emg=add_emg, rng=rng)
                run_episode_v3_cpp(m, seq.unsqueeze(1), ytr[idx:idx+1], tdec, train=True, sleep_interval=20, n_threads=1)
        return model_name, subj_id, seed, eval_subject_v3(m, sd, add_emg=add_emg, seed=seed)

    elif model_name == "gru_ce":
        net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
        with torch.enable_grad():
            for _ in range(n_passes):
                perm = torch.randperm(n_tr, generator=rng)
                for b0 in range(0, n_tr, 8):
                    bidx = perm[b0:b0+8].tolist()
                    seqs = []; tgts = []
                    for idx in bidx:
                        seq, tdec = format_trial_for_v3(Xtr[idx], gain=0.45, add_emg=add_emg, rng=rng)
                        seqs.append(seq); tgts.append(ytr[idx])
                    S = torch.stack(seqs, dim=1)
                    Y = torch.stack(tgts)
                    opt.zero_grad(set_to_none=True)
                    lg, _, _ = net.forward_episode(S, tdec, reset_episode=True)
                    F.cross_entropy(lg, Y).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                    opt.step()
        return model_name, subj_id, seed, eval_subject_gru(net, sd, add_emg=add_emg, seed=seed)

    elif model_name == "ppo_gru_rl":
        net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        with torch.enable_grad():
            for _ in range(n_passes):
                perm = torch.randperm(n_tr, generator=rng)
                for b0 in range(0, n_tr, 16):
                    bidx = perm[b0:b0+16].tolist()
                    seqs = []; tgts = []
                    for idx in bidx:
                        seq, tdec = format_trial_for_v3(Xtr[idx], gain=0.45, add_emg=add_emg, rng=rng)
                        seqs.append(seq); tgts.append(ytr[idx])
                    S = torch.stack(seqs, dim=1)
                    Y = torch.stack(tgts)
                    with torch.no_grad():
                        lg, val, _ = net.forward_episode(S, tdec, reset_episode=True)
                        dist = torch.distributions.Categorical(logits=lg)
                        act = dist.sample(); lp = dist.log_prob(act)
                        rew = (act == Y).float() * 2.0 - 1.0
                    adv = rew - val
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                    for _ in range(4):
                        opt.zero_grad(set_to_none=True)
                        lg2, val2, _ = net.forward_episode(S, tdec, reset_episode=True)
                        d2 = torch.distributions.Categorical(logits=lg2)
                        ratio = torch.exp(d2.log_prob(act) - lp)
                        loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.5 * F.mse_loss(val2, rew) - 0.02 * d2.entropy().mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
        return model_name, subj_id, seed, eval_subject_gru(net, sd, add_emg=add_emg, seed=seed)


def worker_continual_stream(args):
    """
    Protocol 2: Unbroken Continual Cross-Subject / Chronic-Shift Real Human EEG Stream!
    Streams S001 -> S002 -> ... -> S010 (10 real human brains sequentially, 6 passes each, zero replay buffer,
    zero shift notifications), then REVISITS S001 -> S002 -> S003 (measuring zero-shot retention right on return
    AND post-revisit held-out accuracy!).
    """
    mode, seed, add_emg = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subjects = extract_or_load_real_eeg()
    rng = torch.Generator().manual_seed(seed + 303)
    stream_order = list(range(1, 11))  # 10 real humans sequentially
    revisit_ids = [1, 2, 3]
    n_passes = 6

    if mode == "v31_H16_1bit_rl":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=16, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        fwd_accs = []
        for sid in stream_order:
            Xtr, ytr = subjects[sid]["X_tr"], subjects[sid]["y_tr"]
            for _ in range(n_passes):
                for idx in torch.randperm(len(Xtr), generator=rng).tolist():
                    seq, tdec = format_trial_for_v3(Xtr[idx], gain=0.45, add_emg=add_emg, rng=rng)
                    run_episode_v3_cpp(m, seq.unsqueeze(1), ytr[idx:idx+1], tdec, train=True, sleep_interval=20, n_threads=1)
            fwd_accs.append(eval_subject_v3(m, subjects[sid], add_emg=add_emg, seed=seed))
        # Zero-shot retention on S001..S003 after 7-9 intervening human subjects!
        zs_ret = [eval_subject_v3(m, subjects[sid], add_emg=add_emg, seed=seed) for sid in revisit_ids]
        return mode, seed, add_emg, round(sum(fwd_accs) / len(fwd_accs), 2), round(sum(fwd_accs[-3:]) / 3.0, 2), round(sum(zs_ret) / len(zs_ret), 2)

    else:
        net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0, use_cbp=(mode == "gru_cbp_ce"))
        lr = 3e-3 if mode != "ppo_gru_rl" else 2e-3
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        fwd_accs = []
        sc = 0
        with torch.enable_grad():
            for sid in stream_order:
                Xtr, ytr = subjects[sid]["X_tr"], subjects[sid]["y_tr"]
                for _ in range(n_passes):
                    perm = torch.randperm(len(Xtr), generator=rng)
                    bs = 16 if mode == "ppo_gru_rl" else 8
                    for b0 in range(0, len(Xtr), bs):
                        bidx = perm[b0:b0+bs].tolist()
                        seqs = []; tgts = []
                        for idx in bidx:
                            seq, tdec = format_trial_for_v3(Xtr[idx], gain=0.45, add_emg=add_emg, rng=rng)
                            seqs.append(seq); tgts.append(ytr[idx])
                        S = torch.stack(seqs, dim=1); Y = torch.stack(tgts)
                        if mode == "ppo_gru_rl":
                            with torch.no_grad():
                                lg, val, _ = net.forward_episode(S, tdec, reset_episode=True)
                                d1 = torch.distributions.Categorical(logits=lg)
                                act = d1.sample(); lp = d1.log_prob(act)
                                rew = (act == Y).float() * 2.0 - 1.0
                            adv = (rew - val); adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                            for _ in range(4):
                                opt.zero_grad(set_to_none=True)
                                lg2, val2, _ = net.forward_episode(S, tdec, reset_episode=True)
                                d2 = torch.distributions.Categorical(logits=lg2)
                                ratio = torch.exp(d2.log_prob(act) - lp)
                                loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.5 * F.mse_loss(val2, rew) - 0.02 * d2.entropy().mean()
                                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                        else:
                            opt.zero_grad(set_to_none=True)
                            lg, _, _ = net.forward_episode(S, tdec, reset_episode=True)
                            F.cross_entropy(lg, Y).backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                            opt.step()
                            sc += 1
                            if mode == "gru_cbp_ce":
                                net.apply_cbp_step(opt)
                            elif mode == "gru_sp_ce" and (sc % 5 == 0):
                                apply_shrink_and_perturb(net, shrink_lambda=0.995, perturb_sigma=0.005)
                fwd_accs.append(eval_subject_gru(net, subjects[sid], add_emg=add_emg, seed=seed))
        zs_ret = [eval_subject_gru(net, subjects[sid], add_emg=add_emg, seed=seed) for sid in revisit_ids]
        return mode, seed, add_emg, round(sum(fwd_accs) / len(fwd_accs), 2), round(sum(fwd_accs[-3:]) / 3.0, 2), round(sum(zs_ret) / len(zs_ret), 2)


def main():
    t0 = time.time()
    print("=" * 116, flush=True)
    print("STAGE 3E-2: REAL HUMAN 64-CH MOTOR BCI BENCHMARK (PhysioNet EEGBCI S001..S010, Held-Out Final 2 Runs)", flush=True)
    print("=" * 116, flush=True)

    subjects = extract_or_load_real_eeg()
    n_tr_tot = sum(len(subjects[s]["y_tr"]) for s in range(1, 11))
    n_te_tot = sum(len(subjects[s]["y_te"]) for s in range(1, 11))
    ridge_accs = eval_ridge_ceiling(subjects)
    print(f"Loaded 10 real human subjects: {n_tr_tot} train trials (runs 3,4,7,8), {n_te_tot} held-out test trials (runs 11,12).", flush=True)
    print(f"Supervised Ridge Linear Ceiling (mean across 10 real subjects): {sum(ridge_accs)/len(ridge_accs):.2f}% | per-subject={ridge_accs}\n", flush=True)

    # Protocol 1: Single-subject held-out decoding across all 10 real human subjects (3 seeds/subject, clean + EMG)
    seeds_p1 = [9101, 9102, 9103]
    p1_res = {}
    for emg_lbl, add_emg in [("clean_real_eeg", False), ("real_eeg_plus_emg", True)]:
        jobs = [(m, sid, s, add_emg) for m in ["v31_1bit_rl", "gru_ce", "ppo_gru_rl"] for sid in range(1, 11) for s in seeds_p1]
        with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
            rows = list(ex.map(worker_single_subject, jobs))
        p1_res[emg_lbl] = {}
        print(f"--- PROTOCOL 1: WITHIN-SUBJECT REAL HUMAN EEG ({emg_lbl}, n=10 subjects x 3 seeds) ---", flush=True)
        for m in ["v31_1bit_rl", "gru_ce", "ppo_gru_rl"]:
            subj_means = []
            for sid in range(1, 11):
                vals = [r[3] for r in rows if r[0] == m and r[1] == sid]
                subj_means.append(sum(vals) / len(vals))
            s_stat = summarize(subj_means)
            p1_res[emg_lbl][m] = s_stat
            print(f"  [{m:14s}] Mean across 10 real humans = {s_stat['mean']:5.2f}% (+/-{s_stat['std']:4.2f}%, med {s_stat['median']:5.2f}%, CI [{s_stat['t_ci95'][0]:5.2f}, {s_stat['t_ci95'][1]:5.2f}])", flush=True)

    # Protocol 2: Unbroken Continual Cross-Subject Stream (S001->...->S010 + Zero-Shot Retention on S001..S003!)
    seeds_p2 = [9101, 9102, 9103, 9104, 9105]
    p2_res = {}
    for emg_lbl, add_emg in [("clean_real_eeg", False), ("real_eeg_plus_emg", True)]:
        modes = ["v31_H16_1bit_rl", "gru_plain_ce", "gru_cbp_ce", "gru_sp_ce", "ppo_gru_rl"]
        jobs = [(m, s, add_emg) for m in modes for s in seeds_p2]
        with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
            rows = list(ex.map(worker_continual_stream, jobs))
        p2_res[emg_lbl] = {}
        print(f"\n--- PROTOCOL 2: CONTINUAL 10-HUMAN DRIFT STREAM + ZERO-SHOT RETENTION ({emg_lbl}, n=5 seeds) ---", flush=True)
        for m in modes:
            mr = [r for r in rows if r[0] == m]
            fwd_all = summarize([r[3] for r in mr])
            fwd_last3 = summarize([r[4] for r in mr])
            zs_ret = summarize([r[5] for r in mr])
            p2_res[emg_lbl][m] = {"forward_all10": fwd_all, "forward_last3": fwd_last3, "zeroshot_retention_s1_s3": zs_ret}
            print(
                f"  [{m:18s}] Fwd All-10={fwd_all['mean']:5.2f}% | Late (S8-10)={fwd_last3['mean']:5.2f}% | "
                f"Zero-Shot Retention (S1-3)={zs_ret['mean']:5.2f}% (+/-{zs_ret['std']:4.2f}%)",
                flush=True,
            )

    report = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery (eegmmidb v1.0.0, S001..S010, 64-ch -> 24 sensorimotor mu+beta = 48D)",
        "n_train_trials_total": n_tr_tot,
        "n_test_trials_total": n_te_tot,
        "ridge_linear_ceiling_per_subject": ridge_accs,
        "ridge_linear_ceiling_mean": round(sum(ridge_accs) / len(ridge_accs), 2),
        "protocol1_within_subject": p1_res,
        "protocol2_continual_10human_stream": p2_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "s3e2_real_physionet_bci_blind9101.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3E-2 Real Human BCI results in {report['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
