"""
Full 53-Subject EEG Evaluation (PhysioNet EEGMMI S051..S109, excluding only pre-registered
{88, 89, 92, 100, 104, 106}) on seeds 11001..11010 (n=10).

Pre-run locked protocol:
  - Retries EDF downloads up to 3x and RAISES on any download/read failure (zero silent drops).
  - Logs explicit per-subject status and exclusion reason for all 59 subjects S051..S109.
  - Keeps frozen LDH (v3.3), prior SST-on LDH (v3.2), and all 6 GRU settings (EEG_LR) untouched.
  - Retunes the 3 linear baselines (Ridge, ExpRidge, OnlineLogReg) on tuning seeds 9501..9503
    over the exact same hyperparameter grids as the prior 49-person run.
  - Evaluates P1 (N=53 stationary), P2 (N=53 genuine 100-shift pure 48D), and P3 (first N=32
    sorted valid subjects, 100-shift revisit in both per_session_128d and shared_48d, plus
    exact routing purity), saving both seed-level (n=10) and across-person (N=53 / N=32) stats.
  - Reports all 53-person results unconditionally regardless of outcome.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import concurrent.futures
import json
import shutil
import sys
import time
from pathlib import Path
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from dendritic_learning.stats_utils import summarize_exact_t
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb
from cleanup_step2_simple_baselines import RidgeLast60, OnlineLogReg, SubspaceLinearColumns, extract_trial_vec

BASE_DIR = ROOT / "data" / "bci" / "physionet_eegbci"
CACHE_53 = ROOT / "data" / "bci" / "physionet_s51_s109_prereg53_fists_feet_48d.pt"
AUDIT_53 = ROOT / "data" / "bci" / "physionet_s51_s109_prereg53_audit.json"
OUT_JSON = ROOT / "results" / "v33_eeg_full53_blind11001.json"
CKPT_DIR = ROOT / "results" / ".ckpt_eeg53"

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

# Locked EEG baseline settings:
#   Tuned on S001..S010 (10 shifts, seed 9191): plain, cbp, sp, ppo.
#   Standard defaults (not tuned on EEG): l2_init, ln_wd.
EEG_LR = {
    "plain": (3e-3, None),
    "cbp": (3e-3, None),
    "sp": (1e-2, [0.995, 0.005]),
    "l2_init": (3e-3, 1e-4),
    "ln_wd": (2e-3, 1e-3),
    "ppo": (1e-3, None),
}

_SUBS53_CACHE = None


class DiscountedRidge:
    """Online exponentially-weighted Ridge regression."""
    def __init__(self, d_in=48, gamma=0.98, lam=10.0):
        self.d = d_in
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.A = np.zeros((d_in + 1, d_in + 1), dtype=np.float64)
        self.b = np.zeros(d_in + 1, dtype=np.float64)
        self.w = np.zeros(d_in + 1, dtype=np.float64)
        self._dirty = False

    def update(self, x, y):
        xb = np.empty(self.d + 1, dtype=np.float64)
        xb[: self.d] = x
        xb[self.d] = 1.0
        t = 1.0 if int(y) == 1 else -1.0
        self.A *= self.gamma
        self.b *= self.gamma
        self.A += np.outer(xb, xb)
        self.b += t * xb
        self._dirty = True

    def predict(self, x):
        if self._dirty:
            reg = np.eye(self.d + 1, dtype=np.float64) * self.lam
            reg[self.d, self.d] = 1e-4
            self.w = np.linalg.solve(self.A + reg, self.b)
            self._dirty = False
        s = float(np.dot(self.w[: self.d], x) + self.w[self.d])
        return 1 if s >= 0.0 else 0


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


def get_subs53():
    global _SUBS53_CACHE
    if _SUBS53_CACHE is None:
        _SUBS53_CACHE = torch.load(CACHE_53, weights_only=False)
    return _SUBS53_CACHE


def extract_one_strict(subj, max_retries=3):
    import mne
    from scipy.signal import butter, filtfilt
    mne.set_log_level("ERROR")

    if subj in PREREG_EXCLUDE:
        return subj, None, {"status": "excluded", "reason": "pre_registered_exclusion"}

    files = {}
    for run in ALL_RUNS:
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                files[run] = mne.datasets.eegbci.load_data(
                    subj, [run], path=str(BASE_DIR), update_path=False, verbose=False
                )[0]
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Download failed for S{subj:03d} run {run} after {max_retries} attempts: {last_err}")

    raw_tr, y_tr, raw_te, y_te = [], [], [], []
    motor_idx = None
    for run in ALL_RUNS:
        raw = mne.io.read_raw_edf(files[run], preload=True, verbose=False)
        sfreq = float(raw.info["sfreq"])
        if abs(sfreq - 160.0) > 0.5:
            return subj, None, {"status": "excluded", "reason": f"integrity_sfreq_{sfreq}"}
        if motor_idx is None:
            motor_idx = [raw.ch_names.index(c) for c in MOTOR_24 if c in raw.ch_names][:24]
            if len(motor_idx) < 24:
                return subj, None, {"status": "excluded", "reason": f"integrity_motor_ch_{len(motor_idx)}"}
        data = raw.get_data()
        if data.shape[0] < 64:
            return subj, None, {"status": "excluded", "reason": f"integrity_ch_{data.shape[0]}"}
        data = data[:64]
        data = data - data.mean(axis=0, keepdims=True)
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
        return subj, None, {"status": "excluded", "reason": f"integrity_trials_tr{len(raw_tr)}_te{len(raw_te)}"}

    b_mu, a_mu = butter(4, [8.0 / 80.0, 13.0 / 80.0], btype="band")
    b_be, a_be = butter(4, [13.0 / 80.0, 30.0 / 80.0], btype="band")
    wins = [(80, 320), (320, 560)]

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
    }, {"status": "included", "reason": "ok", "n_train": len(y_tr), "n_test": len(y_te)}


def build_cache53(rebuild=False):
    expected_sids = sorted(s for s in range(51, 110) if s not in PREREG_EXCLUDE)
    if CACHE_53.exists() and not rebuild:
        subs = torch.load(CACHE_53, weights_only=False)
        if sorted(subs.keys()) == expected_sids:
            if AUDIT_53.exists():
                audit = json.loads(AUDIT_53.read_text(encoding="utf-8"))
            else:
                audit = {}
                for sid in range(51, 110):
                    if sid in PREREG_EXCLUDE:
                        audit[f"S{sid:03d}"] = {"status": "excluded", "reason": "pre_registered_exclusion"}
                    else:
                        audit[f"S{sid:03d}"] = {
                            "status": "included", "reason": "ok",
                            "n_train": int(len(subs[sid]["y_tr"])),
                            "n_test": int(len(subs[sid]["y_te"])),
                        }
                AUDIT_53.write_text(json.dumps(audit, indent=2), encoding="utf-8")
            return subs, audit

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_53.parent.mkdir(parents=True, exist_ok=True)
    subs = {}
    audit = {}
    for sid in range(51, 110):
        s, dat, info = extract_one_strict(sid, max_retries=3)
        audit[f"S{s:03d}"] = info
        if dat is not None:
            subs[s] = dat
    if sorted(subs.keys()) != expected_sids:
        raise RuntimeError(f"Expected 53 valid subjects in S051..S109, got {len(subs)}")
    torch.save(subs, CACHE_53)
    AUDIT_53.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return subs, audit


def paired_across_units(ref_vec, rival_vec):
    a = np.asarray(ref_vec, dtype=np.float64)
    b = np.asarray(rival_vec, dtype=np.float64)
    diff = a - b
    n = len(diff)
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_res = stats.ttest_rel(a, b)
    p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    nz = diff[np.abs(diff) > 1e-12]
    p_w = float(stats.wilcoxon(nz, alternative="two-sided", method="auto").pvalue) if len(nz) > 0 else 1.0
    return {
        "n": n,
        "mean_diff": round(float(np.mean(diff)), 2),
        "diff_t_ci95": [round(float(np.mean(diff) - t_crit * se), 2), round(float(np.mean(diff) + t_crit * se), 2)],
        "p_paired_t": float(f"{p_t:.6g}"),
        "p_wilcoxon": float(f"{p_w:.6g}"),
    }


def add_holm(paired_dict):
    keys = list(paired_dict.keys())
    m = len(keys)
    for raw_k, out_k in [("p_paired_t", "p_t_holm"), ("p_wilcoxon", "p_wilcoxon_holm")]:
        order = sorted(range(m), key=lambda i: paired_dict[keys[i]][raw_k])
        mx = 0.0
        for rank, i in enumerate(order):
            val = min(1.0, paired_dict[keys[i]][raw_k] * (m - rank))
            mx = max(mx, val)
            paired_dict[keys[i]][out_k] = float(f"{mx:.6g}")


def worker_tune_linear_53(args):
    fam, cfg, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = get_subs53()
    sids = sorted(subs.keys())
    rng = torch.Generator().manual_seed(seed + 1001)
    erng = torch.Generator().manual_seed(seed + 9001)
    npr = np.random.default_rng(seed + 505)
    order = (npr.permutation(sids).tolist() + npr.permutation(sids).tolist())[:100]
    shifts = [(s, k % 2) for k, s in enumerate(order)]
    if fam == "ridge_win":
        clf = RidgeLast60(48, window=cfg["win"], lam=cfg["lam"])
    elif fam == "ridge_exp":
        clf = DiscountedRidge(48, gamma=cfg["gamma"], lam=cfg["lam"])
    else:
        clf = OnlineLogReg(48, lr=cfg["lr"], wd=cfg["wd"])
    accs = []
    for s, flip in shifts:
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        for _ in range(8):
            for i in torch.randperm(len(Xtr), generator=rng).tolist():
                clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
        cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        accs.append(100.0 * sum(cs) / len(cs))
    return {"fam": fam, "cfg": cfg, "seed": seed, "q4": float(np.mean(accs[75:]))}


def worker_p1_53(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    subs = get_subs53()
    sids = sorted(subs.keys())
    out = {}
    for sid in sids:
        torch.manual_seed(seed)
        Xtr, ytr = subs[sid]["X_tr_car"], subs[sid]["y_tr"]
        Xte, yte = subs[sid]["X_te_car"], subs[sid]["y_te"]
        rng = torch.Generator().manual_seed(seed + sid * 13)
        erng = torch.Generator().manual_seed(seed + sid * 13 + 7777)
        if mode == "ridge_last60":
            clf = RidgeLast60(48, window=60, lam=10.0)
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        elif mode == "online_logreg":
            clf = OnlineLogReg(48, lr=0.15, wd=0.005)
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        elif mode == "v33_H1":
            m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    sq, td = fmt_48(Xtr[i], rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), ytr[i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            cs = [run_episode_v3_cpp(m, fmt_48(Xte[i], erng)[0].unsqueeze(1), yte[i:i+1], 6, train=False, n_threads=1)[0] for i in range(len(Xte))]
        else:
            net, opt, extra = make_gru_eeg(mode, 48)
            sc = 0
            with torch.enable_grad():
                for _ in range(8):
                    sc = gru_pass(net, opt, mode, extra, Xtr, ytr, lambda x: fmt_48(x, rng), rng, sc)
            net.eval()
            with torch.no_grad():
                cs = [float((net.forward_episode(fmt_48(Xte[i], erng)[0].unsqueeze(1), 6, reset_episode=True)[0].argmax(-1) == yte[i:i+1]).item()) for i in range(len(Xte))]
        out[str(sid)] = 100.0 * sum(cs) / len(cs)
    return {"mode": mode, "seed": seed, "per_s": out}


def worker_p2_53(args):
    mode, cfg, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_subs53()
    sids = sorted(subs.keys())
    rng = torch.Generator().manual_seed(seed + 1001)
    erng = torch.Generator().manual_seed(seed + 9001)
    npr = np.random.default_rng(seed + 505)
    order = (npr.permutation(sids).tolist() + npr.permutation(sids).tolist())[:100]
    assert len(order) == 100
    shifts = [(s, k % 2) for k, s in enumerate(order)]

    if mode == "ridge_win_tuned":
        clf = RidgeLast60(48, window=cfg["win"], lam=cfg["lam"])
    elif mode == "ridge_exp_tuned":
        clf = DiscountedRidge(48, gamma=cfg["gamma"], lam=cfg["lam"])
    elif mode == "logreg_tuned":
        clf = OnlineLogReg(48, lr=cfg["lr"], wd=cfg["wd"])
    elif mode == "ridge_last60":
        clf = RidgeLast60(48, window=60, lam=10.0)
    elif mode == "online_logreg":
        clf = OnlineLogReg(48, lr=0.15, wd=0.005)
    elif mode == "v33_H1":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    elif mode == "v32_H1":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=True)
    else:
        net, opt, extra = make_gru_eeg(mode, 48)
        sc = 0

    accs = []
    per_s_all = {s: [] for s in sids}
    per_s_q4 = {s: [] for s in sids}
    for k, (s, flip) in enumerate(shifts):
        Xtr, ytr = subs[s]["X_tr_car"], subs[s]["y_tr"] ^ flip
        Xte, yte = subs[s]["X_te_car"], subs[s]["y_te"] ^ flip
        if mode in ("ridge_win_tuned", "ridge_exp_tuned", "logreg_tuned", "ridge_last60", "online_logreg"):
            for _ in range(8):
                for i in torch.randperm(len(Xtr), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt_48(Xtr[i], rng)), int(ytr[i]))
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt_48(Xte[i], erng))) == int(yte[i]) else 0.0 for i in range(len(Xte))]
        elif mode in ("v33_H1", "v32_H1"):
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
        a = 100.0 * sum(cs) / len(cs)
        accs.append(a)
        per_s_all[s].append(a)
        if k >= 75:
            per_s_q4[s].append(a)
    return {
        "mode": mode, "seed": seed, "n_shifts": len(accs),
        "all": float(np.mean(accs)), "q1": float(np.mean(accs[:25])), "q4": float(np.mean(accs[75:])),
        "per_s_all": {str(s): per_s_all[s] for s in sids},
        "per_s_q4": {str(s): per_s_q4[s] for s in sids},
    }


def worker_p3_53(args):
    mode, proj_type, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = get_subs53()
    sids = sorted(subs.keys())[:32]
    rng = torch.Generator().manual_seed(seed + 3001)
    erng = torch.Generator().manual_seed(seed + 8001)
    npr = np.random.default_rng(seed + 707)

    d_in = 128 if proj_type == "per_session_128d" else 48
    H = 1 if mode == "v33_H1" else 48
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
    elif mode in ("v33_H48", "v33_H1"):
        m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=H, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    elif mode == "v32_H48":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=d_in, n_hyper=48, use_1step_wta=True, graded_readout_gain=0.80, use_sst=True)
    else:
        raise ValueError(mode)

    def fmt(x, U, g):
        return fmt_128(x, U, g) if proj_type == "per_session_128d" else fmt_48(x, g)

    def ev(cd):
        hs = []
        if mode in ("ridge_last60", "online_logreg"):
            cs = [1.0 if clf.predict(extract_trial_vec(*fmt(cd["Xte"][i], cd["U"], erng))) == int(cd["yte"][i]) else 0.0 for i in range(len(cd["Xte"]))]
        elif mode == "linear_cols_H48":
            cs = [clf.run_episode(fmt(cd["Xte"][i], cd["U"], erng)[0], int(cd["yte"][i]), 6, train=False) for i in range(len(cd["Xte"]))]
        else:
            cs = []
            for i in range(len(cd["Xte"])):
                sq, td = fmt(cd["Xte"][i], cd["U"], erng)
                cs.append(run_episode_v3_cpp(m, sq.unsqueeze(1), cd["yte"][i:i+1], td, train=False, n_threads=1)[0])
                hs.append(int(m.active_h[0].item()))
        return 100.0 * sum(cs) / len(cs), hs

    seen = set()
    zs_nov, zs_rev, p1_nov, p1_rev, end_all = [], [], [], [], []
    per_c_all = {c: [] for c in range(32)}
    per_c_q4 = {c: [] for c in range(32)}
    per_c_zn = {c: [] for c in range(32)}
    per_c_zr = {c: [] for c in range(32)}

    for k, cid in enumerate(order):
        cd = ctx[cid]
        z_acc, _ = ev(cd)
        if cid in seen:
            zs_rev.append(z_acc); per_c_zr[cid].append(z_acc)
        else:
            zs_nov.append(z_acc); per_c_zn[cid].append(z_acc)
        for p in range(8):
            if mode in ("ridge_last60", "online_logreg"):
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    clf.update(extract_trial_vec(*fmt(cd["Xtr"][i], cd["U"], rng)), int(cd["ytr"][i]))
            elif mode == "linear_cols_H48":
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    clf.run_episode(fmt(cd["Xtr"][i], cd["U"], rng)[0], int(cd["ytr"][i]), 6, train=True)
            else:
                for i in torch.randperm(len(cd["Xtr"]), generator=rng).tolist():
                    sq, td = fmt(cd["Xtr"][i], cd["U"], rng)
                    run_episode_v3_cpp(m, sq.unsqueeze(1), cd["ytr"][i:i+1], td, train=True, sleep_interval=20, n_threads=1)
            if p == 0:
                p1_acc, _ = ev(cd)
                (p1_rev if cid in seen else p1_nov).append(p1_acc)
        e_acc, _ = ev(cd)
        end_all.append(e_acc)
        per_c_all[cid].append(e_acc)
        if k >= 75:
            per_c_q4[cid].append(e_acc)
        seen.add(cid)

    col_purity = None
    pers_cons = None
    if mode in ("v33_H48", "v32_H48"):
        col_counts = np.zeros((48, 32), dtype=np.int64)
        for cid in range(32):
            _, hs = ev(ctx[cid])
            for h in hs:
                col_counts[h, cid] += 1
        tot_tr = max(1, int(col_counts.sum()))
        col_purity = 100.0 * float(col_counts.max(axis=1).sum()) / tot_tr
        pers_cons = 100.0 * float(col_counts.max(axis=0).sum()) / tot_tr

    return {
        "mode": mode, "proj": proj_type, "seed": seed,
        "all": float(np.mean(end_all)), "q1": float(np.mean(end_all[:25])), "q4": float(np.mean(end_all[75:])),
        "zs_nov": float(np.mean(zs_nov)), "zs_rev": float(np.mean(zs_rev)),
        "zs_sav": float(np.mean(zs_rev) - np.mean(zs_nov)),
        "p1_sav": float(np.mean(p1_rev) - np.mean(p1_nov)),
        "col_purity": col_purity, "pers_cons": pers_cons,
        "per_c_all": {str(c): per_c_all[c] for c in range(32)},
        "per_c_q4": {str(c): per_c_q4[c] for c in range(32)},
        "per_c_zn": {str(c): per_c_zn[c] for c in range(32)},
        "per_c_zr": {str(c): per_c_zr[c] for c in range(32)},
    }


def _set_low_priority():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def run_pool_with_jsonl_ckpt(fn, jobs, key_fn, ckpt_jsonl: Path, label, n_workers=3):
    done_map = {}
    if ckpt_jsonl.exists():
        for line in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done_map[rec["_k"]] = rec["v"]
            except Exception:
                continue
    todo = [(j, key_fn(j)) for j in jobs if key_fn(j) not in done_map]
    if done_map:
        print(f"    [{label}] loaded {len(done_map)}/{len(jobs)} jobs from per-job checkpoint ({len(todo)} remaining)", flush=True)
    if todo:
        t0 = time.time()
        done_now = 0
        with open(ckpt_jsonl, "a", encoding="utf-8") as f:
            for b0 in range(0, len(todo), 30):
                batch = todo[b0:b0 + 30]
                with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_set_low_priority) as ex:
                    fut_to_k = {ex.submit(fn, j): k for j, k in batch}
                    for fut in concurrent.futures.as_completed(fut_to_k):
                        k = fut_to_k[fut]
                        res = fut.result()
                        done_map[k] = res
                        f.write(json.dumps({"_k": k, "v": res}) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                        done_now += 1
                        if done_now == len(todo) or done_now % 10 == 0:
                            el = time.time() - t0
                            eta = el * (len(todo) - done_now) / max(1, done_now)
                            print(f"    [{label}] {len(done_map)}/{len(jobs)} total ({done_now}/{len(todo)} new, {el:.1f}s elapsed, ~{eta:.0f}s left)", flush=True)
    return [done_map[key_fn(j)] for j in jobs]


def main():
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 100, flush=True)
    print("FULL 53-SUBJECT EEG EVALUATION (S051..S109 MINUS 6 PRE-REGISTERED EXCLUSIONS)", flush=True)
    print("=" * 100, flush=True)

    rebuild = "--rebuild-cache" in sys.argv
    subs, audit = build_cache53(rebuild=rebuild)
    sids = sorted(subs.keys())
    sids32 = sids[:32]
    print(f"Step 0: Ready 53-subject cache ({len(sids)} valid; first 32 for P3: {sids32[0]}..{sids32[-1]}) in {time.time()-t0:.1f}s", flush=True)

    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(11001, 11011))

    q4_counts = {s: 0 for s in sids}
    per_seed_twice = []
    for seed in blind_seeds:
        npr = np.random.default_rng(seed + 505)
        order = (npr.permutation(sids).tolist() + npr.permutation(sids).tolist())[:100]
        cnt = {s: order.count(s) for s in sids}
        per_seed_twice.append(sum(1 for v in cnt.values() if v == 2))
        for s in order[75:]:
            q4_counts[s] += 1
    assert all(v >= 1 for v in q4_counts.values()), "Some subject never reached Q4!"
    print(f"P2 coverage verified: {per_seed_twice[0]}/53 twice and {53-per_seed_twice[0]}/53 once per seed; min Q4 appearances across 10 seeds = {min(q4_counts.values())}", flush=True)

    grids = {
        "ridge_win": [{"win": w, "lam": l} for w in [30, 60, 120, 240] for l in [1.0, 10.0, 50.0]],
        "ridge_exp": [{"gamma": g, "lam": l} for g in [0.95, 0.98, 0.99, 0.995] for l in [1.0, 10.0, 50.0]],
        "logreg":    [{"lr": lr, "wd": wd} for lr in [0.03, 0.08, 0.15, 0.30, 0.60] for wd in [0.0, 0.002, 0.005, 0.02]],
    }

    n_workers = 3

    # 1. Tune linear rivals on 9501..9503
    ck1 = CKPT_DIR / "step1_tune.json"
    if ck1.exists():
        d1 = json.loads(ck1.read_text(encoding="utf-8"))
        winners, tune_grid_summary = d1["winners"], d1["grids"]
        print("Step 1 (Linear Tuning) loaded from checkpoint.", flush=True)
    else:
        t1 = time.time()
        tjobs = [(fam, cfg, s) for fam, cfgs in grids.items() for cfg in cfgs for s in tune_seeds]
        tres = run_pool_with_jsonl_ckpt(worker_tune_linear_53, tjobs, lambda j: f"{j[0]}|{json.dumps(j[1], sort_keys=True)}|{j[2]}", CKPT_DIR / "step1_tune_jobs.jsonl", "Step1-Tune", n_workers=n_workers)
        winners, tune_grid_summary = {}, {}
        for fam, cfgs in grids.items():
            best_c, best_q4 = None, -1.0
            rows = []
            for cfg in cfgs:
                mu = float(np.mean([r["q4"] for r in tres if r["fam"] == fam and r["cfg"] == cfg]))
                rows.append({"cfg": cfg, "tune_q4": round(mu, 2)})
                if mu > best_q4:
                    best_q4, best_c = mu, cfg
            winners[fam] = {"cfg": best_c, "tune_q4": round(best_q4, 2)}
            tune_grid_summary[fam] = rows
            print(f"  [TUNE 53-subj {fam:10s}] winner={best_c} -> tune Q4={best_q4:.2f}%", flush=True)
        ck1.write_text(json.dumps({"winners": winners, "grids": tune_grid_summary}, indent=2), encoding="utf-8")
        print(f"Step 1 (Linear Tuning) done in {time.time()-t1:.1f}s", flush=True)

    # 2. P1 Stationary (N=53, n=10 seeds)
    ck2 = CKPT_DIR / "step2_p1.json"
    p1_modes = ["v33_H1", "ridge_last60", "online_logreg", "plain", "cbp", "sp", "l2_init", "ln_wd", "ppo"]
    if ck2.exists():
        d2 = json.loads(ck2.read_text(encoding="utf-8"))
        p1_person, p1_paired = d2["p1_person"], d2["p1_paired"]
        print("Step 2 (P1 N=53) loaded from checkpoint.", flush=True)
    else:
        t2 = time.time()
        p1_jobs = [(m, s) for m in p1_modes for s in blind_seeds]
        p1_raw = run_pool_with_jsonl_ckpt(worker_p1_53, p1_jobs, lambda j: f"{j[0]}|{j[1]}", CKPT_DIR / "step2_p1_jobs.jsonl", "Step2-P1", n_workers=n_workers)
        p1_person = {}
        for m in p1_modes:
            rr = [r for r in p1_raw if r["mode"] == m]
            vec = [float(np.mean([r["per_s"][str(sid)] for r in rr])) for sid in sids]
            p1_person[m] = summarize_exact_t(vec)
        p1_paired = {f"v33_vs_{m}": paired_across_units(p1_person["v33_H1"]["per_unit"], p1_person[m]["per_unit"]) for m in p1_modes if m != "v33_H1"}
        add_holm(p1_paired)
        ck2.write_text(json.dumps({"p1_person": p1_person, "p1_paired": p1_paired}, indent=2), encoding="utf-8")
        print(f"Step 2 (P1 N=53) done in {time.time()-t2:.1f}s | v33={p1_person['v33_H1']['mean']:.2f}% plain={p1_person['plain']['mean']:.2f}% ridge={p1_person['ridge_last60']['mean']:.2f}% logreg={p1_person['online_logreg']['mean']:.2f}%", flush=True)

    # 3. P2 Pure 48D 100-Shift (N=53, n=10 seeds)
    ck3 = CKPT_DIR / "step3_p2.json"
    p2_specs = [
        ("v33_H1", None), ("v32_H1", None),
        ("ridge_win_tuned", winners["ridge_win"]["cfg"]),
        ("ridge_exp_tuned", winners["ridge_exp"]["cfg"]),
        ("logreg_tuned", winners["logreg"]["cfg"]),
        ("ridge_last60", None), ("online_logreg", None),
        ("cbp", None), ("sp", None), ("l2_init", None), ("ln_wd", None), ("plain", None), ("ppo", None),
    ]
    if ck3.exists():
        d3 = json.loads(ck3.read_text(encoding="utf-8"))
        p2_seed, p2_person_all, p2_person_q4, p2_paired_all, p2_paired_q4 = (
            d3["p2_seed"], d3["p2_person_all"], d3["p2_person_q4"], d3["p2_paired_all"], d3["p2_paired_q4"]
        )
        print("Step 3 (P2 N=53) loaded from checkpoint.", flush=True)
    else:
        t3 = time.time()
        p2_jobs = [(m, cfg, s) for m, cfg in p2_specs for s in blind_seeds]
        p2_raw = run_pool_with_jsonl_ckpt(worker_p2_53, p2_jobs, lambda j: f"{j[0]}|{j[2]}", CKPT_DIR / "step3_p2_jobs.jsonl", "Step3-P2", n_workers=n_workers)
        p2_seed, p2_person_all, p2_person_q4 = {}, {}, {}
        for m, _ in p2_specs:
            rr = [r for r in p2_raw if r["mode"] == m]
            p2_seed[m] = {
                "all": summarize_exact_t([r["all"] for r in rr]),
                "q1": summarize_exact_t([r["q1"] for r in rr]),
                "q4": summarize_exact_t([r["q4"] for r in rr]),
            }
            vec_all = [float(np.mean([float(np.mean(r["per_s_all"][str(sid)])) for r in rr])) for sid in sids]
            vec_q4 = [float(np.mean([x for r in rr for x in r["per_s_q4"][str(sid)]])) for sid in sids]
            p2_person_all[m] = summarize_exact_t(vec_all)
            p2_person_q4[m] = summarize_exact_t(vec_q4)
        p2_rivals = [m for m, _ in p2_specs if m not in ("v33_H1", "v32_H1")]
        p2_paired_all = {f"v33_vs_{m}": paired_across_units(p2_person_all["v33_H1"]["per_unit"], p2_person_all[m]["per_unit"]) for m in p2_rivals}
        p2_paired_q4 = {f"v33_vs_{m}": paired_across_units(p2_person_q4["v33_H1"]["per_unit"], p2_person_q4[m]["per_unit"]) for m in p2_rivals}
        add_holm(p2_paired_all)
        add_holm(p2_paired_q4)
        ck3.write_text(json.dumps({
            "p2_seed": p2_seed, "p2_person_all": p2_person_all, "p2_person_q4": p2_person_q4,
            "p2_paired_all": p2_paired_all, "p2_paired_q4": p2_paired_q4,
        }, indent=2), encoding="utf-8")
        print(f"Step 3 (P2 100-shift N=53) done in {time.time()-t3:.1f}s:", flush=True)
        for m, _ in p2_specs:
            print(f"  [{m:16s}] SeedQ4={p2_seed[m]['q4']['mean']:5.2f}% | PersonAll={p2_person_all[m]['mean']:5.2f}% | PersonQ4={p2_person_q4[m]['mean']:5.2f}%", flush=True)

    # 4. P3 100-Shift Revisit (first N=32 sorted valid subjects, n=10 seeds)
    t4 = time.time()
    p3_modes = ["v33_H48", "v33_H1", "v32_H48", "linear_cols_H48", "ridge_last60", "online_logreg"]
    p3_projs = ["per_session_128d", "shared_48d"]
    p3_jobs = [(m, pt, s) for pt in p3_projs for m in p3_modes for s in blind_seeds if not (m == "v33_H1" and pt == "per_session_128d")]
    p3_raw = run_pool_with_jsonl_ckpt(worker_p3_53, p3_jobs, lambda j: f"{j[0]}|{j[1]}|{j[2]}", CKPT_DIR / "step4_p3_jobs.jsonl", "Step4-P3", n_workers=n_workers)
    p3_seed = {pt: {} for pt in p3_projs}
    p3_person = {pt: {} for pt in p3_projs}
    p3_paired = {pt: {} for pt in p3_projs}
    for pt in p3_projs:
        for m in p3_modes:
            rr = [r for r in p3_raw if r["proj"] == pt and r["mode"] == m]
            if not rr:
                continue
            entry = {
                "all": summarize_exact_t([r["all"] for r in rr]),
                "q4": summarize_exact_t([r["q4"] for r in rr]),
                "zs_sav": summarize_exact_t([r["zs_sav"] for r in rr]),
                "p1_sav": summarize_exact_t([r["p1_sav"] for r in rr]),
            }
            if rr[0]["col_purity"] is not None:
                entry["col_purity"] = summarize_exact_t([r["col_purity"] for r in rr])
                entry["pers_cons"] = summarize_exact_t([r["pers_cons"] for r in rr])
            p3_seed[pt][m] = entry
            vec_all = [float(np.mean([float(np.mean(r["per_c_all"][str(c)])) for r in rr])) for c in range(32)]
            vec_q4 = [float(np.mean([x for r in rr for x in r["per_c_q4"][str(c)]])) for c in range(32)]
            vec_zs = [float(np.mean([float(np.mean(r["per_c_zr"][str(c)])) - float(np.mean(r["per_c_zn"][str(c)])) for r in rr])) for c in range(32)]
            p3_person[pt][m] = {
                "all": summarize_exact_t(vec_all),
                "q4": summarize_exact_t(vec_q4),
                "zs_sav": summarize_exact_t(vec_zs),
            }
        if pt == "shared_48d":
            p3_paired[pt]["v33H1_vs_v33H48_all"] = paired_across_units(p3_person[pt]["v33_H1"]["all"]["per_unit"], p3_person[pt]["v33_H48"]["all"]["per_unit"])
            p3_paired[pt]["v33H1_vs_linear_all"] = paired_across_units(p3_person[pt]["v33_H1"]["all"]["per_unit"], p3_person[pt]["linear_cols_H48"]["all"]["per_unit"])
        print(f"  [P3 {pt:16s}] v33_H48 PersonAll={p3_person[pt]['v33_H48']['all']['mean']:.2f}% ZS_sav(person/seed)={p3_person[pt]['v33_H48']['zs_sav']['mean']:+.2f}%/{p3_seed[pt]['v33_H48']['zs_sav']['mean']:+.2f}% purity={p3_seed[pt]['v33_H48']['col_purity']['mean']:.2f}%", flush=True)
        if "v32_H48" in p3_seed[pt]:
            print(f"    v32_H48 SeedZS_sav={p3_seed[pt]['v32_H48']['zs_sav']['mean']:+.2f}%", flush=True)
        if "v33_H1" in p3_person[pt]:
            print(f"    v33_H1  PersonAll={p3_person[pt]['v33_H1']['all']['mean']:.2f}% | linear_cols={p3_person[pt]['linear_cols_H48']['all']['mean']:.2f}%", flush=True)
    print(f"Step 4 (P3 N=32) done in {time.time()-t4:.1f}s", flush=True)

    payload = {
        "protocol": "PhysioNet EEGMMI S051..S109 full 53-subject evaluation (excluding only 6 pre-registered {88,89,92,100,104,106}); cohort third evaluation",
        "n_people_p1_p2": len(sids),
        "n_people_p3": len(sids32),
        "person_ids_p1_p2": sids,
        "person_ids_p3": sids32,
        "subject_audit_S051_S109": audit,
        "p2_coverage": {"n_shifts": 100, "n_twice_per_seed": per_seed_twice[0], "n_once_per_seed": 53 - per_seed_twice[0], "min_q4_appearances_across_10seeds": min(q4_counts.values())},
        "blind_seeds": blind_seeds,
        "linear_tuning_9501_9503": {"winners": winners, "grids": tune_grid_summary},
        "p1_person_N53": p1_person,
        "p1_paired_across_people_N53": p1_paired,
        "p2_seed_n10": p2_seed,
        "p2_person_all_N53": p2_person_all,
        "p2_person_q4_N53": p2_person_q4,
        "p2_paired_across_people_all_N53": p2_paired_all,
        "p2_paired_across_people_q4_N53": p2_paired_q4,
        "p3_seed_n10": p3_seed,
        "p3_person_N32": p3_person,
        "p3_paired_N32": p3_paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    shutil.rmtree(CKPT_DIR, ignore_errors=True)
    print(f"SEALED: {OUT_JSON} (total elapsed {payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
