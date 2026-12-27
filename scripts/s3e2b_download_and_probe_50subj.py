"""
Stage 3E-2b Prep: Parallel Download & Causal Feature/SNR Probe for 50 Real Human Subjects
Dataset: PhysioNet EEG Motor Movement/Imagery (eegmmidb v1.0.0, S001..S050, 64 scalp EEG ch @ 160 Hz).
Runs 5, 6, 9, 10 (train) -> Runs 13, 14 (strictly held-out chronological test): Both Fists vs Both Feet.

Computes and compares strictly causal feature pipelines (ZERO test-set leakage):
  1. CAR + 24 sensorimotor ch mu (8-13 Hz) + beta (13-30 Hz) log-bandpower (48D, 100% unsupervised).
  2. CAR + Filter-Bank CSP (FBCSP: 8-12, 12-16, 16-22, 22-30 Hz x 6 CSP filters = 24D + 24D CAR mu/beta = 48D,
     CSP fit STRICTLY on train runs 5,6,9,10 per subject; OR population-CSP fit strictly on disjoint subjects).
Checks both within-subject linear Ridge ceiling AND cross-subject zero-shot transfer (to verify genuine shift).
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mne
from scipy.linalg import eigh
from scipy.signal import butter, filtfilt

mne.set_log_level("ERROR")

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data" / "bci" / "physionet_eegbci"
CACHE_PATH = ROOT / "data" / "bci" / "physionet_s01_s50_fists_feet_48d.pt"

MOTOR_24 = [
    "Fc5.", "Fc3.", "Fc1.", "Fcz.", "Fc2.", "Fc4.", "Fc6.",
    "C5..", "C3..", "C1..", "Cz..", "C2..", "C4..", "C6..",
    "Cp5.", "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4.", "Cp6.",
    "P3..", "Pz..", "P4..",
]

# 4 physiological motor bands for FBCSP
FB_BANDS = [(8.0, 12.0), (12.0, 16.0), (16.0, 22.0), (22.0, 30.0)]
RUNS_TR = [5, 6, 9, 10]
RUNS_TE = [13, 14]
ALL_RUNS = RUNS_TR + RUNS_TE


def fit_csp(X0_epochs, X1_epochs, n_pairs=3, reg=1e-2):
    """
    Fit regularized Common Spatial Patterns strictly on training epochs.
    X0_epochs, X1_epochs: lists of [C, T] filtered EEG arrays.
    Returns W: [2*n_pairs, C] spatial filter matrix.
    """
    def mean_cov(ep_list):
        covs = []
        for ep in ep_list:
            c = ep @ ep.T
            tr = np.trace(c)
            if tr > 1e-12:
                covs.append(c / tr)
        return np.mean(covs, axis=0)

    C0 = mean_cov(X0_epochs)
    C1 = mean_cov(X1_epochs)
    C_dim = C0.shape[0]
    Cc = C0 + C1 + reg * np.eye(C_dim)
    evals, evecs = eigh(C0, Cc)
    # Pick top n_pairs (highest class 0 variance) and bottom n_pairs (highest class 1 variance)
    idx = np.concatenate([np.arange(n_pairs), np.arange(C_dim - n_pairs, C_dim)])
    W = evecs[:, idx].T  # [2*n_pairs, C]
    # Normalize each filter row
    W /= (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
    return W.astype(np.float32)


def process_one_subject(subj):
    try:
        # 1. Download all 6 runs (skips if cached)
        files = {}
        for run in ALL_RUNS:
            files[run] = mne.datasets.eegbci.load_data(
                subj, [run], path=str(BASE_DIR), update_path=False, verbose=False
            )[0]

        # Extract raw 64-ch CAR epochs [C=64, T_4s] + 24-ch motor indices
        raw_tr, y_tr, raw_te, y_te = [], [], [], []
        motor_idx = None
        sfreq_ref = None

        for run in ALL_RUNS:
            raw = mne.io.read_raw_edf(files[run], preload=True, verbose=False)
            sfreq = float(raw.info["sfreq"])
            if abs(sfreq - 160.0) > 1.0:
                return subj, None, f"unexpected sfreq={sfreq}"
            sfreq_ref = sfreq
            if motor_idx is None:
                motor_idx = [raw.ch_names.index(c) for c in MOTOR_24 if c in raw.ch_names][:24]
                if len(motor_idx) < 24:
                    return subj, None, f"missing motor channels ({len(motor_idx)})"
            data = raw.get_data()  # [64, N]
            if data.shape[0] < 64:
                return subj, None, f"only {data.shape[0]} channels"
            data = data[:64]
            # Common Average Reference (100% unsupervised, eliminates global volume-conduction noise)
            data = data - data.mean(axis=0, keepdims=True)

            events, event_id = mne.events_from_annotations(raw, verbose=False)
            id_t1 = event_id.get("T1", -1)
            id_t2 = event_id.get("T2", -1)
            n_samp = int(4.0 * sfreq)  # 640 samples (4.0s trial)
            for ev in events:
                samp, code = int(ev[0]), int(ev[2])
                if code not in (id_t1, id_t2):
                    continue
                if samp + n_samp > data.shape[1]:
                    continue
                ep = data[:, samp:samp + n_samp].astype(np.float64)
                lbl = 0 if code == id_t1 else 1
                if run in RUNS_TR:
                    raw_tr.append(ep); y_tr.append(lbl)
                else:
                    raw_te.append(ep); y_te.append(lbl)

        if len(raw_tr) < 30 or len(raw_te) < 15:
            return subj, None, f"too few trials tr={len(raw_tr)} te={len(raw_te)}"

        # Bandpass filter banks across all epochs
        fb_filters = [butter(4, [lo / (sfreq_ref / 2.0), hi / (sfreq_ref / 2.0)], btype="band") for lo, hi in FB_BANDS]
        b_mu, a_mu = butter(4, [8.0 / (sfreq_ref / 2.0), 13.0 / (sfreq_ref / 2.0)], btype="band")
        b_be, a_be = butter(4, [13.0 / (sfreq_ref / 2.0), 30.0 / (sfreq_ref / 2.0)], btype="band")

        def filter_epochs(ep_list, b, a):
            return [filtfilt(b, a, ep, axis=1) for ep in ep_list]

        # A) Unsupervised CAR 24-ch mu+beta (48D) over 2 windows: Prep [0.5-2.0s] & Exec [2.0-3.5s]
        # (and also full-trial 48D for Ridge check)
        mu_tr = filter_epochs(raw_tr, b_mu, a_mu)
        be_tr = filter_epochs(raw_tr, b_be, a_be)
        mu_te = filter_epochs(raw_te, b_mu, a_mu)
        be_te = filter_epochs(raw_te, b_be, a_be)

        wins = [(int(0.5 * sfreq_ref), int(2.0 * sfreq_ref)), (int(2.0 * sfreq_ref), int(3.5 * sfreq_ref))]

        def extract_car48(mu_list, be_list):
            out = []
            for m_ep, b_ep in zip(mu_list, be_list):
                w_feats = []
                for s0, s1 in wins:
                    pm = np.log(np.mean(m_ep[motor_idx, s0:s1] ** 2, axis=1) + 1e-12)
                    pb = np.log(np.mean(b_ep[motor_idx, s0:s1] ** 2, axis=1) + 1e-12)
                    w_feats.append(np.concatenate([pm, pb], axis=0))
                out.append(np.stack(w_feats, axis=0))  # [2, 48]
            return np.stack(out, axis=0).astype(np.float32)

        Xtr_car = extract_car48(mu_tr, be_tr)
        Xte_car = extract_car48(mu_te, be_te)

        # B) Strictly causal FBCSP (fit ONLY on training runs 5,6,9,10 -> 4 bands x 6 filters = 24D,
        # plus 4 bands x 6 = 24D on Prep/Exec -> or 4 bands x 12 filters = 48D!)
        # Using 4 bands x 12 filters (6 pairs per band) = 48D pure FBCSP features!
        fbcsp_tr_bands = []
        fbcsp_te_bands = []
        y_tr_np = np.array(y_tr)
        for (b, a) in fb_filters:
            f_tr = filter_epochs(raw_tr, b, a)
            f_te = filter_epochs(raw_te, b, a)
            # Fit CSP strictly on [0.5-3.5s] of TRAIN runs only
            s_a, s_b = int(0.5 * sfreq_ref), int(3.5 * sfreq_ref)
            ep0 = [f_tr[i][:, s_a:s_b] for i in range(len(f_tr)) if y_tr_np[i] == 0]
            ep1 = [f_tr[i][:, s_a:s_b] for i in range(len(f_tr)) if y_tr_np[i] == 1]
            W = fit_csp(ep0, ep1, n_pairs=6, reg=0.05)  # [12, 64]

            def proj_wins(f_list):
                arr = []
                for ep in f_list:
                    wf = []
                    for s0, s1 in wins:
                        z = W @ ep[:, s0:s1]  # [12, T_w]
                        p = np.var(z, axis=1)
                        p = np.log(p / (np.sum(p) + 1e-12) + 1e-12)
                        wf.append(p)
                    arr.append(np.stack(wf, axis=0))  # [2, 12]
                return np.stack(arr, axis=0)

            fbcsp_tr_bands.append(proj_wins(f_tr))
            fbcsp_te_bands.append(proj_wins(f_te))

        Xtr_csp = np.concatenate(fbcsp_tr_bands, axis=-1).astype(np.float32)  # [N_tr, 2, 48]
        Xte_csp = np.concatenate(fbcsp_te_bands, axis=-1).astype(np.float32)  # [N_te, 2, 48]

        # Strictly causal per-subject standardization using ONLY training runs!
        def std_causal(Xtr, Xte):
            mu = Xtr.mean(axis=(0, 1), keepdims=True)
            sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-5
            return np.clip((Xtr - mu) / sd, -4.0, 4.0), np.clip((Xte - mu) / sd, -4.0, 4.0)

        Xtr_car, Xte_car = std_causal(Xtr_car, Xte_car)
        Xtr_csp, Xte_csp = std_causal(Xtr_csp, Xte_csp)

        payload = {
            "X_tr_car": torch.from_numpy(Xtr_car), "X_te_car": torch.from_numpy(Xte_car),
            "X_tr_csp": torch.from_numpy(Xtr_csp), "X_te_csp": torch.from_numpy(Xte_csp),
            "y_tr": torch.tensor(y_tr, dtype=torch.long),
            "y_te": torch.tensor(y_te, dtype=torch.long),
        }
        return subj, payload, "ok"
    except Exception as e:
        return subj, None, str(e)


def ridge_acc(Xtr, ytr, Xte, yte, lam=25.0):
    Xtr = Xtr.mean(dim=1)
    Xte = Xte.mean(dim=1)
    ytr_f = ytr.float() * 2.0 - 1.0
    yte_f = yte.float() * 2.0 - 1.0
    A = torch.cat([Xtr, torch.ones(len(Xtr), 1)], dim=1)
    B = torch.cat([Xte, torch.ones(len(Xte), 1)], dim=1)
    reg = lam * torch.eye(A.shape[1]); reg[-1, -1] = 0.0
    w = torch.linalg.solve(A.T @ A + reg, A.T @ ytr_f)
    return 100.0 * (((B @ w) > 0).float() == (yte_f > 0).float()).float().mean().item()


def main():
    t0 = time.time()
    print("Downloading & extracting PhysioNet EEGBCI S001..S050 (Fists vs Feet, runs 5,6,9,10 -> 13,14)...", flush=True)
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    subjects = {}
    errors = {}
    # Download + preprocess in parallel across 12 workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(process_one_subject, s): s for s in range(1, 51)}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            subj, payload, msg = fut.result()
            done += 1
            if payload is not None:
                subjects[subj] = payload
            else:
                errors[subj] = msg
            if done % 10 == 0 or done == 50:
                print(f"  Progress: {done}/50 subjects processed ({len(subjects)} valid, {len(errors)} skipped) in {time.time()-t0:.1f}s", flush=True)

    torch.save(subjects, CACHE_PATH)
    sids = sorted(subjects.keys())
    car_accs = [ridge_acc(subjects[s]["X_tr_car"], subjects[s]["y_tr"], subjects[s]["X_te_car"], subjects[s]["y_te"], lam=25.0) for s in sids]
    csp_accs = [ridge_acc(subjects[s]["X_tr_csp"], subjects[s]["y_tr"], subjects[s]["X_te_csp"], subjects[s]["y_te"], lam=25.0) for s in sids]

    # Also check cross-subject transfer on CAR (train on S001..S010, test on S011..S050)
    X_pop = torch.cat([subjects[s]["X_tr_car"].mean(dim=1) for s in sids[:10]], dim=0)
    y_pop = torch.cat([subjects[s]["y_tr"] for s in sids[:10]], dim=0).float() * 2.0 - 1.0
    A = torch.cat([X_pop, torch.ones(len(X_pop), 1)], dim=1)
    reg = 50.0 * torch.eye(A.shape[1]); reg[-1, -1] = 0.0
    w_pop = torch.linalg.solve(A.T @ A + reg, A.T @ y_pop)
    xfer_accs = []
    for s in sids[10:]:
        B = torch.cat([subjects[s]["X_te_car"].mean(dim=1), torch.ones(len(subjects[s]["X_te_car"]), 1)], dim=1)
        yte_f = subjects[s]["y_te"].float() * 2.0 - 1.0
        xfer_accs.append(100.0 * (((B @ w_pop) > 0).float() == (yte_f > 0).float()).float().mean().item())

    n_ge70_car = sum(a >= 70.0 for a in car_accs)
    n_ge70_csp = sum(a >= 70.0 for a in csp_accs)
    n_ge80_csp = sum(a >= 80.0 for a in csp_accs)
    print(f"\nCached {len(subjects)} real human subjects to {CACHE_PATH} in {time.time()-t0:.1f}s")
    print(f"  Errors/skipped: {errors}")
    print(f"  [100% Unsupervised CAR 48D] Mean Ridge Ceiling = {np.mean(car_accs):.2f}% (med {np.median(car_accs):.2f}%, max {np.max(car_accs):.1f}%, >=70%: {n_ge70_car}/{len(sids)})")
    print(f"  [Causal FBCSP 48D]          Mean Ridge Ceiling = {np.mean(csp_accs):.2f}% (med {np.median(csp_accs):.2f}%, max {np.max(csp_accs):.1f}%, >=70%: {n_ge70_csp}/{len(sids)}, >=80%: {n_ge80_csp}/{len(sids)})")
    print(f"  [Zero-shot Pop Transfer CAR] S001..10 -> S011..50 = {np.mean(xfer_accs):.2f}% (med {np.median(xfer_accs):.2f}%)")


if __name__ == "__main__":
    main()
