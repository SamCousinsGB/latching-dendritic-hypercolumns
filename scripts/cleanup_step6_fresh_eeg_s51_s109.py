"""
Pre-Registered Fresh-Cohort EEG Evaluation (S051..S109, prior v3.2 SST-on cohort run)
Strictly obeys configs/protocol_eeg_s51_s109_prereg.json (locked BEFORE downloading S051..S109):
  - Excludes pre-registered corrupted/128Hz subjects: {88, 89, 92, 100, 104, 106}
  - Applies objective data-integrity filter only (sfreq==160Hz, 64ch, >=30 train, >=15 test; zero accuracy filtering)
  - Uses frozen v3.2 + simple baselines (ridge_last60, online_logreg, linear_cols_H48) + recurrent baselines
    (Plain GRU, GRU+CBP, GRU+S&P, GRU+L2-Init, GRU+LN+WD, PPO-GRU)
  - Runs:
      P1: Within-Person across all valid S051..S109 people (exact Student-t CI with t.ppf(0.975, df=N-1),
          across-person paired t-test & sign-flip permutation test with Holm-Bonferroni correction)
      P2: 100-Shift Pure Unmodified 48D EEG (n=10 seeds 10101..10110)
      P3a: 100-Shift Revisit (32 fresh people, PER-SESSION 128D orthonormal projection - disclosed subspace cue, n=10 seeds)
      P3b: 100-Shift Revisit (32 fresh people, ONE SHARED 48D projection - zero per-session subspace cue, n=10 seeds)
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import mne
from scipy.signal import butter, filtfilt

mne.set_log_level("ERROR")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb
from cleanup_step2_simple_baselines import RidgeLast60, OnlineLogReg, SubspaceLinearColumns, extract_trial_vec

BASE_DIR = ROOT / "data" / "bci" / "physionet_eegbci"
CACHE_FRESH = ROOT / "data" / "bci" / "physionet_s51_s109_prereg_fists_feet_48d.pt"

PREREG_EXCLUDE = {88, 89, 92, 100, 104, 106}
MOTOR_24 = [
    "Fc5.", "Fc3.", "Fc1.", "Fcz.", "Fc2.", "Fc4.", "Fc6.",
    "C5..", "C3..", "C1..", "Cz..", "C2..", "C4..", "C6..",
    "Cp5.", "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4.", "Cp6.",
    "P3..", "Pz..", "P4..",
]
RUNS_TR = [5, 6, 9, 10]
RUNS_TE = [13, 14]
ALL_RUNS = RUNS_TR + RUNS_TE

# Locked EEG baseline LRs (from S001..S050 seed-9191 tuning + standard L2-Init/LN+WD)
EEG_LR = {
    "plain": (3e-3, None),
    "cbp": (3e-3, None),
    "sp": (1e-2, [0.995, 0.005]),
    "l2_init": (3e-3, 1e-4),
    "ln_wd": (2e-3, 1e-3),
    "ppo": (1e-3, None),
}

_FRESH_CACHE = None


def get_fresh():
    global _FRESH_CACHE
    if _FRESH_CACHE is None:
        _FRESH_CACHE = torch.load(CACHE_FRESH, weights_only=False)
    return _FRESH_CACHE


def download_and_extract_one(subj):
    if subj in PREREG_EXCLUDE:
        return subj, None, "pre_registered_exclusion"
    try:
        files = {}
        for run in ALL_RUNS:
            files[run] = mne.datasets.eegbci.load_data(
                subj, [run], path=str(BASE_DIR), update_path=False, verbose=False
            )[0]
        raw_tr, y_tr, raw_te, y_te = [], [], [], []
        motor_idx = None
        for run in ALL_RUNS:
            raw = mne.io.read_raw_edf(files[run], preload=True, verbose=False)
            sfreq = float(raw.info["sfreq"])
            if abs(sfreq - 160.0) > 0.5:
                return subj, None, f"integrity_sfreq_{sfreq}"
            if motor_idx is None:
                motor_idx = [raw.ch_names.index(c) for c in MOTOR_24 if c in raw.ch_names][:24]
                if len(motor_idx) < 24:
                    return subj, None, f"integrity_motor_ch_{len(motor_idx)}"
            data = raw.get_data()
            if data.shape[0] < 64:
                return subj, None, f"integrity_ch_{data.shape[0]}"
            data = data[:64]
            data = data - data.mean(axis=0, keepdims=True)  # 100% unsupervised CAR
            events, event_id = mne.events_from_annotations(raw, verbose=False)
            id_t1, id_t2 = event_id.get("T1", -1), event_id.get("T2", -1)
            n_samp = int(4.0 * sfreq)
            for ev in events:
                samp, code = int(ev[0]), int(ev[2])
                if code not in (id_t1, id_t2) or samp + n_samp > data.shape[1]:
                    continue
                ep = data[:, samp:samp + n_samp].astype(np.float64)
                lbl = 0 if code == id_t1 else 1
                if run in RUNS_TR:
                    raw_tr.append(ep); y_tr.append(lbl)
                else:
                    raw_te.append(ep); y_te.append(lbl)
        if len(raw_tr) < 30 or len(raw_te) < 15:
            return subj, None, f"integrity_trials_tr{len(raw_tr)}_te{len(raw_te)}"

        b_mu, a_mu = butter(4, [8.0 / 80.0, 13.0 / 80.0], btype="band")
        b_be, a_be = butter(4, [13.0 / 80.0, 30.0 / 80.0], btype="band")
        wins = [(80, 320), (320, 560)]  # [0.5-2.0s], [2.0-3.5s] @ 160Hz

        def to_car48(ep_list):
            out = []
            for ep in ep_list:
                m_ep = filtfilt(b_mu, a_mu, ep[motor_idx], axis=1)
                b_ep = filtfilt(b_be, a_be, ep[motor_idx], axis=1)
                wf = []
                for s0, s1 in wins:
                    pm = np.log(np.mean(m_ep[:, s0:s1] ** 2, axis=1) + 1e-12)
                    pb = np.log(np.mean(b_ep[:, s0:s1] ** 2, axis=1) + 1e-12)
                    wf.append(np.concatenate([pm, pb], axis=0))
                out.append(np.stack(wf, axis=0))
            return np.stack(out, axis=0).astype(np.float32)

        Xtr, Xte = to_car48(raw_tr), to_car48(raw_te)
        mu = Xtr.mean(axis=(0, 1), keepdims=True)
        sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-5
        Xtr = np.clip((Xtr - mu) / sd, -4.0, 4.0)
        Xte = np.clip((Xte - mu) / sd, -4.0, 4.0)
        return subj, {
            "X_tr_car": torch.from_numpy(Xtr), "y_tr": torch.tensor(y_tr, dtype=torch.long),
            "X_te_car": torch.from_numpy(Xte), "y_te": torch.tensor(y_te, dtype=torch.long),
        }, "ok"
    except Exception as e:
        return subj, None, f"error_{e}"


def fmt_48(x2, rng=None):
    seq = 0.08 * torch.randn(10, 48, generator=rng)
    for k, pos in enumerate([2, 4]):
        v = x2[k]
        seq[pos] = v / (v.norm() + 1e-6) * 2.4
    return seq, 6


def fmt_128(x2_8, U, rng=None):
    seq = 0.05 * torch.randn(10, 128, generator=rng)
    for k, pos in enumerate([2, 4]):
        v = x2_8[k] @ U
        seq[pos] = v / (v.norm() + 1e-6) * 2.4
    return seq, 6


def make_gru_eeg(mode, d_in):
    lr, extra = EEG_LR[mode]
    net = TunedRecurrentBaseline("gru", d_in=d_in, d_hid=64, bias_retain=1.0, use_cbp=(mode == "cbp"), use_layernorm=(mode == "ln_wd"))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=extra) if mode == "ln_wd" else torch.optim.Adam(net.parameters(), lr=lr)
    return net, opt, extra


def gru_pass(net, opt, mode, extra, Xtr, ytr, fmt_fn, rng, sc):
    bs = 16 if mode == "ppo" else 8
    perm = torch.randperm(len(Xtr), generator=rng)
    for b0 in range(0, len(Xtr), bs):
        bidx = perm[b0:b0 + bs].tolist()
        seqs, tgts = [], []
        for i in bidx:
            sq, td = fmt_fn(Xtr[i])
            seqs.append(sq); tgts.append(ytr[i])
        S = torch.stack(seqs, 1); Y = torch.stack(tgts)
        if mode == "ppo":
            with torch.no_grad():
                lg, val, _ = net.forward_episode(S, td, reset_episode=True)
                d1 = torch.distributions.Categorical(logits=lg)
                act = d1.sample(); lp = d1.log_prob(act)
                rew = (act == Y).float() * 2.0 - 1.0
            adv = (rew - val); adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                lg2, val2, _ = net.forward_episode(S, td, reset_episode=True)
                d2 = torch.distributions.Categorical(logits=lg2)
                ratio = torch.exp(d2.log_prob(act) - lp)
                loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.5 * F.mse_loss(val2, rew) - 0.02 * d2.entropy().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        else:
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(S, td, reset_episode=True)
            loss = F.cross_entropy(lg, Y) + (net.l2_init_penalty(extra) if mode == "l2_init" else 0.0)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0); opt.step()
            sc += 1
            if mode == "cbp":
                net.apply_cbp_step(opt)
            elif mode == "sp" and sc % 5 == 0:
                apply_shrink_and_perturb(net, shrink_lambda=extra[0], perturb_sigma=extra[1])
    return sc


def worker_p1_person(args):
    mode, sid, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sd = get_fresh()[sid]
    Xtr, ytr, Xte, yte = sd["X_tr_car"], sd["y_tr"], sd["X_te_car"], sd["y_te"]
    rng = torch.Generator().manual_seed(seed + sid * 13)
    erng = torch.Generator().manual_seed(seed + sid * 13 + 7777)

    if mode == "ridge_last60":
        clf = RidgeLast60(48, window=60, lam=10.0)
        for _ in range(8):
            for i in torch.randperm(len(Xtr), generator=rng).tolist():
                sq, td = fmt_48(Xtr[i], rng)
                clf.update(extract_trial_vec(sq, td), int(ytr[i]))
        cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
    elif mode == "online_logreg":
        clf = OnlineLogReg(48, lr=0.15, wd=0.005)
        for _ in range(8):
            for i in torch.randperm(len(Xtr), generator=rng).tolist():
                sq, td = fmt_48(Xtr[i], rng)
                clf.update(extract_trial_vec(sq, td), int(ytr[i]))
        cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
    elif mode == "v32_H1":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80)
        for _ in range(8):
            for i in torch.randperm(len(Xtr), generator=rng).tolist():
                sq, td = fmt_48(Xtr[i], rng)
                run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[i:i+1], td, train=True, sleep_interval=20, n_threads=1)
        cs = []
        for i in range(len(Xte)):
            sq, td = fmt_48(Xte[i], erng)
            cs.append(run_episode_v3_cpp(m, sq.unsqueeze(1), yte[i:i+1], td, train=False, n_threads=1)[0])
    else:
        net, opt, extra = make_gru_eeg(mode, 48)
        sc = 0
        with torch.enable_grad():
            for _ in range(8):
                sc = gru_pass(net, opt, mode, extra, Xtr, ytr, lambda x: fmt_48(x, rng), rng, sc)
        net.eval()
        cs = []
        with torch.no_grad():
            for i in range(len(Xte)):
                sq, td = fmt_48(Xte[i], erng)
                cs.append(float((net.forward_episode(sq.unsqueeze(1), td, reset_episode=True)[0].argmax(-1) == yte[i:i+1]).item()))
    return mode, sid, seed, 100.0 * sum(cs) / len(cs)


def worker_p2_100shift(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())
    rng = torch.Generator().manual_seed(seed + 1001)
    erng = torch.Generator().manual_seed(seed + 9001)
    npr = np.random.default_rng(seed + 505)
    order = (npr.permutation(sids).tolist() + npr.permutation(sids).tolist())[:100]
    shifts = [(s, k % 2) for k, s in enumerate(order)]

    if mode == "ridge_last60":
        clf = RidgeLast60(48, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(48, lr=0.15, wd=0.005)
    elif mode == "v32_H1":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80)
    else:
        net, opt, extra = make_gru_eeg(mode, 48)
        sc = 0

    accs = []
    for s, flip in shifts:
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        if mode in ("ridge_last60", "online_logreg"):
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        elif mode == "v32_H1":
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    sq, td = fmt_48(Xtr[i], rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            cs = [run_episode_v3_cpp(m, fmt_48(Xte[i], erng)[0].unsqueeze(1), yte[i:i+1], 6, train=False, n_threads=1)[0] for i in range(len(Xte))]
        else:
            with torch.enable_grad():
                for _ in range(8):
                    sc = gru_pass(net, opt, mode, extra, Xtr, ytr, lambda x: fmt_48(x, rng), rng, sc)
            net.eval()
            with torch.no_grad():
                cs = [float((net.forward_episode(fmt_48(Xte[i], erng)[0].unsqueeze(1), 6, reset_episode=True)[0].argmax(-1) == yte[i:i+1]).item()) for i in range(len(Xte))]
            net.train()
        accs.append(100.0 * sum(cs) / len(cs))
    return {"mode": mode, "seed": seed, "all": float(np.mean(accs)), "q1": float(np.mean(accs[:25])), "q4": float(np.mean(accs[75:])), "d": float(np.mean(accs[75:]) - np.mean(accs[:25]))}


def worker_p3_revisit(args):
    mode, proj_type, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_fresh()
    sids = sorted(subs.keys())[:32]
    rng = torch.Generator().manual_seed(seed + 3001)
    erng = torch.Generator().manual_seed(seed + 8001)
    npr = np.random.default_rng(seed + 707)

    d_in = 128 if proj_type == "per_session_128d" else 48
    ctx = {}
    for cid, sid in enumerate(sids):
        flip = cid % 2
        if proj_type == "per_session_128d":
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

    if mode == "ridge_last60":
        clf = RidgeLast60(d_in, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(d_in, lr=0.25 if d_in == 128 else 0.15, wd=0.005)
    elif mode == "linear_cols_H48":
        clf = SubspaceLinearColumns(d_in, n_hyper=48, r_rank=3, lr=0.35 if d_in == 128 else 0.20, wd=0.002, seed=seed)
    elif mode == "v32_H48":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=48, use_1step_wta=True, graded_readout_gain=0.80)
    else:
        net, opt, extra = make_gru_eeg(mode, d_in)
        sc = 0

    def fmt(x, U, g):
        return fmt_128(x, U, g) if proj_type == "per_session_128d" else fmt_48(x, g)

    def ev(cd):
        if mode in ("ridge_last60", "online_logreg"):
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt(cd["Xte"][i], cd["U"], erng))) == int(cd["yte"][i]) else 0.0 for i in range(len(cd["Xte"]))]
        elif mode == "linear_cols_H48":
            cs = [clf.run_episode(fmt(cd["Xte"][i], cd["U"], erng)[0], int(cd["yte"][i]), 6, train=False) for i in range(len(cd["Xte"]))]
        elif mode == "v32_H48":
            cs = [run_episode_v3_cpp(m, fmt(cd["Xte"][i], cd["U"], erng)[0].unsqueeze(1), cd["yte"][i:i+1], 6, train=False, n_threads=1)[0] for i in range(len(cd["Xte"]))]
        else:
            net.eval()
            with torch.no_grad():
                cs = [float((net.forward_episode(fmt(cd["Xte"][i], cd["U"], erng)[0].unsqueeze(1), 6, reset_episode=True)[0].argmax(-1) == cd["yte"][i:i+1]).item()) for i in range(len(cd["Xte"]))]
            net.train()
        return 100.0 * sum(cs) / len(cs)

    seen = set()
    accs, zn, zr, p1n, p1r = [], [], [], [], []
    for cid in order:
        cd = ctx[cid]
        is_rev = cid in seen
        (zr if is_rev else zn).append(ev(cd))
        for pi in range(8):
            if mode in ("ridge_last60", "online_logreg"):
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt(cd["Xtr"][i], cd["U"], rng)), int(cd["ytr"][i]))
            elif mode == "linear_cols_H48":
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    clf.run_episode(fmt(cd["Xtr"][i], cd["U"], rng)[0], int(cd["ytr"][i]), 6, train=True)
            elif mode == "v32_H48":
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    sq, td = fmt(cd["Xtr"][i], cd["U"], rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            else:
                with torch.enable_grad():
                    sc = gru_pass(net, opt, mode, extra, cd["Xtr"], cd["ytr"], lambda x: fmt(x, cd["U"], rng), rng, sc)
            if pi == 0:
                (p1r if is_rev else p1n).append(ev(cd))
        accs.append(ev(cd))
        seen.add(cid)
    return {
        "mode": mode, "proj": proj_type, "seed": seed,
        "all": float(np.mean(accs)), "q4": float(np.mean(accs[75:])),
        "zs_nov": float(np.mean(zn)), "zs_rev": float(np.mean(zr)), "zs_sav": float(np.mean(zr) - np.mean(zn)),
        "p1_sav": float(np.mean(p1r) - np.mean(p1n)),
    }


def main():
    t0 = time.time()
    print("=" * 116, flush=True)
    print("ITEM 6 & 7: PRE-REGISTERED FRESH-COHORT EEG EVALUATION (S051..S109, RUN ONCE, n=10 SEEDS 10101..10110)", flush=True)
    print("=" * 116, flush=True)

    # 1. Download & extract S051..S109 strictly obeying pre-registered exclusions
    if CACHE_FRESH.exists():
        subs = torch.load(CACHE_FRESH, weights_only=False)
        exclusions = {"pre_registered": sorted(PREREG_EXCLUDE), "from_cache": True}
    else:
        subs = {}
        exclusions = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for subj, payload, msg in ex.map(download_and_extract_one, range(51, 110)):
                if payload is not None:
                    subs[subj] = payload
                else:
                    exclusions[subj] = msg
        torch.save(subs, CACHE_FRESH)

    sids = sorted(subs.keys())
    # Exact Ridge ceiling across fresh people
    r48 = []
    for s in sids:
        Xtr, ytr = subs[s]["X_tr_car"].mean(1), subs[s]["y_tr"].float() * 2.0 - 1.0
        Xte, yte = subs[s]["X_te_car"].mean(1), subs[s]["y_te"].float() * 2.0 - 1.0
        A = torch.cat([Xtr, torch.ones(len(Xtr), 1)], 1)
        B = torch.cat([Xte, torch.ones(len(Xte), 1)], 1)
        reg = 25.0 * torch.eye(A.shape[1]); reg[-1, -1] = 0.0
        w = torch.linalg.solve(A.T @ A + reg, A.T @ ytr)
        r48.append(100.0 * (((B @ w) > 0) == (yte > 0)).float().mean().item())
    r_stat = summarize_exact_t(r48)
    print(f"Valid fresh people (S051..S109): N={len(sids)} | Exclusions={exclusions}", flush=True)
    print(f"Supervised Ridge Ceiling (N={len(sids)} fresh people, CAR 48D): {r_stat['mean']:.2f}% (+/-{r_stat['std']:.2f}%, t_crit={r_stat['t_crit_95']}, t-CI {r_stat['t_ci95']})\n", flush=True)

    seeds10 = list(range(10101, 10111))
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        # P1: Within-person across ALL valid fresh people (3 seeds/person averaged -> exact across-person tests!)
        p1_modes = ["v32_H1", "ridge_last60", "online_logreg", "plain", "ppo"]
        p1_rows = list(ex.map(worker_p1_person, [(m, s, sd) for m in p1_modes for s in sids for sd in seeds10[:3]]))
        p1_summary = {}
        print(f"--- P1: WITHIN-PERSON ACROSS N={len(sids)} FRESH PEOPLE (exact Student-t CI + across-person paired tests) ---", flush=True)
        for m in p1_modes:
            per_person = [float(np.mean([r[3] for r in p1_rows if r[0] == m and r[1] == sid])) for sid in sids]
            st = summarize_exact_t(per_person)
            p1_summary[m] = st
            print(f"  [{m:14s}] Mean={st['mean']:5.2f}% (+/-{st['std']:5.2f}%, med {st['median']:5.2f}%, t_crit={st['t_crit_95']}, t-CI {st['t_ci95']})", flush=True)
        p1_stats = {}
        pt_m, psf_m = {}, {}
        for comp in ["ridge_last60", "online_logreg", "plain", "ppo"]:
            pt = paired_tests(p1_summary["v32_H1"]["per_unit"], p1_summary[comp]["per_unit"])
            p1_stats[f"v32_vs_{comp}"] = pt
            pt_m[f"v32_vs_{comp}"] = pt["p_paired_t"]
            psf_m[f"v32_vs_{comp}"] = pt["p_signflip"]
        ht, hsf = holm_bonferroni(pt_m), holm_bonferroni(psf_m)
        for k in p1_stats:
            p1_stats[k]["p_paired_t_holm"] = ht[k]
            p1_stats[k]["p_signflip_holm"] = hsf[k]
            print(f"  Across-person {k}: diff={p1_stats[k]['mean_diff']:+5.2f}% CI {p1_stats[k]['diff_t_ci95']} | p_t_holm={ht[k]} | p_sf_holm={hsf[k]}", flush=True)

        # P2: 100-Shift Pure Unmodified 48D EEG (n=10 seeds)
        p2_modes = ["v32_H1", "ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]
        p2_rows = list(ex.map(worker_p2_100shift, [(m, sd) for m in p2_modes for sd in seeds10]))
        p2_summary = {}
        print("\n--- P2: PURE UNMODIFIED 48D EEG 100-SHIFT (S051..S109, n=10 blind seeds 10101..10110) ---", flush=True)
        for m in p2_modes:
            mr = sorted([r for r in p2_rows if r["mode"] == m], key=lambda x: x["seed"])
            p2_summary[m] = {k: summarize_exact_t([r[k] for r in mr]) for k in ["all", "q1", "q4", "d"]}
            st = p2_summary[m]
            print(f"  [{m:14s}] All={st['all']['mean']:5.2f}% | Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% (d={st['d']['mean']:+5.2f}% CI {st['d']['t_ci95']})", flush=True)
        p2_stats = {}
        pt_m, psf_m = {}, {}
        for comp in ["ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]:
            pt = paired_tests(p2_summary["v32_H1"]["q4"]["per_unit"], p2_summary[comp]["q4"]["per_unit"])
            p2_stats[f"v32_vs_{comp}_Q4"] = pt
            pt_m[f"v32_vs_{comp}_Q4"] = pt["p_paired_t"]
            psf_m[f"v32_vs_{comp}_Q4"] = pt["p_signflip"]
        ht, hsf = holm_bonferroni(pt_m), holm_bonferroni(psf_m)
        for k in p2_stats:
            p2_stats[k]["p_paired_t_holm"] = ht[k]
            p2_stats[k]["p_signflip_holm"] = hsf[k]
            print(f"  Paired {k}: diff={p2_stats[k]['mean_diff']:+5.2f}% CI {p2_stats[k]['diff_t_ci95']} | p_t_holm={ht[k]} | p_sf_holm={hsf[k]}", flush=True)

        # P3: 100-Shift Revisit (32 fresh people, Per-Session 128D vs Shared 48D, n=10 seeds)
        p3_modes = ["v32_H48", "linear_cols_H48", "ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]
        p3_rows = list(ex.map(worker_p3_revisit, [(m, p, sd) for p in ["per_session_128d", "shared_48d"] for m in p3_modes for sd in seeds10]))
        p3_summary = {}
        p3_stats = {}
        for p in ["per_session_128d", "shared_48d"]:
            p3_summary[p] = {}
            p3_stats[p] = {}
            print(f"\n--- P3 ({p}): 100-SHIFT EEG REVISIT (32 FRESH PEOPLE S051..S109, n=10 blind seeds) ---", flush=True)
            for m in p3_modes:
                mr = sorted([r for r in p3_rows if r["mode"] == m and r["proj"] == p], key=lambda x: x["seed"])
                p3_summary[p][m] = {k: summarize_exact_t([r[k] for r in mr]) for k in ["all", "q4", "zs_nov", "zs_rev", "zs_sav", "p1_sav"]}
                st = p3_summary[p][m]
                print(
                    f"  [{m:16s}] Q4={st['q4']['mean']:5.2f}% | ZS Rev={st['zs_rev']['mean']:5.2f}% "
                    f"(Savings={st['zs_sav']['mean']:+5.2f}% CI {st['zs_sav']['t_ci95']}) | 1-Pass={st['p1_sav']['mean']:+5.2f}%",
                    flush=True,
                )
            pt_m, psf_m = {}, {}
            for comp in ["linear_cols_H48", "ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]:
                pt = paired_tests(p3_summary[p]["v32_H48"]["zs_sav"]["per_unit"], p3_summary[p][comp]["zs_sav"]["per_unit"])
                p3_stats[p][f"v32_vs_{comp}_zs_sav"] = pt
                pt_m[f"v32_vs_{comp}_zs_sav"] = pt["p_paired_t"]
                psf_m[f"v32_vs_{comp}_zs_sav"] = pt["p_signflip"]
            ht, hsf = holm_bonferroni(pt_m), holm_bonferroni(psf_m)
            for k in p3_stats[p]:
                p3_stats[p][k]["p_paired_t_holm"] = ht[k]
                p3_stats[p][k]["p_signflip_holm"] = hsf[k]
                print(f"  Paired {k}: diff={p3_stats[p][k]['mean_diff']:+5.2f}% CI {p3_stats[p][k]['diff_t_ci95']} | p_t_holm={ht[k]} | p_sf_holm={hsf[k]}", flush=True)

    out = {
        "protocol": "configs/protocol_eeg_s51_s109_prereg.json",
        "n_valid_people": len(sids),
        "valid_person_ids": sids,
        "exclusions": exclusions,
        "ridge_ceiling_48d": r_stat,
        "seeds": seeds10,
        "p1_within_person": p1_summary,
        "p1_paired_across_people": p1_stats,
        "p2_100shift_pure_48d": p2_summary,
        "p2_paired_stats": p2_stats,
        "p3_revisit_100shift": p3_summary,
        "p3_paired_stats": p3_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "cleanup_step6_fresh_eeg_s51_s109_blind10101.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved pre-registered S051..S109 fresh EEG evaluation in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
