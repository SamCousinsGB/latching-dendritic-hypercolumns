import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import HierarchicalDendriticCircuit
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    generate_tmaze_episode,
    make_tmaze_subspaces,
)

# Use 4 threads so this diagnostic runs lightly in parallel with task-629 (8 threads)
torch.set_num_threads(4)


def step1_analytic_ceilings(n_samples=200_000, n_cues=7):
    gen = torch.Generator().manual_seed(2026)
    cues = torch.randint(0, 2, (n_cues, n_samples), generator=gen)  # 0=L, 1=R
    n_r = cues.sum(dim=0)
    y = (n_r > (n_cues // 2)).long()

    maj3 = (cues[:3].sum(dim=0) >= 2).long()
    first1 = cues[0].long()

    # Optimal Bayes classifier given ONLY presence indicators (any_R, any_L)
    any_r = (n_r > 0).long()
    any_l = (n_r < n_cues).long()
    pres_code = any_r * 2 + any_l
    pres_correct = 0
    for code in range(4):
        mask = pres_code == code
        if mask.any():
            p1 = y[mask].float().mean().item()
            pred = 1 if p1 >= 0.5 else 0
            pres_correct += int((y[mask] == pred).sum().item())

    return {
        "n_samples": n_samples,
        "all_7_majority_pct": 100.0,
        "first_3_majority_pct": round(100.0 * (maj3 == y).float().mean().item(), 2),
        "first_1_click_pct": round(100.0 * (first1 == y).float().mean().item(), 2),
        "presence_only_anyR_anyL_pct": round(100.0 * pres_correct / n_samples, 2),
    }


def fit_logistic_probe(X_tr, y_tr, X_te, y_te, steps=400, lr=0.2):
    d = X_tr.shape[1]
    w = torch.zeros(d, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            lg = X_tr @ w + b
            loss = F.binary_cross_entropy_with_logits(lg, y_tr.float()) + 1e-3 * w.pow(2).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = 100.0 * (((X_te @ w + b) > 0).long() == y_te).float().mean().item()
    return round(acc, 2)


def fit_ridge_probe(X_tr, y_tr, X_te, y_te, lam=1.0):
    ones_tr = torch.ones(X_tr.shape[0], 1)
    ones_te = torch.ones(X_te.shape[0], 1)
    A = torch.cat([X_tr, ones_tr], dim=1)
    A_te = torch.cat([X_te, ones_te], dim=1)
    I = torch.eye(A.shape[1])
    I[-1, -1] = 0.0
    beta = torch.linalg.solve(A.T @ A + lam * I, A.T @ y_tr.float())
    pred = A_te @ beta
    mse = (pred - y_te.float()).pow(2).mean().item()
    var = y_te.float().var().item() + 1e-8
    r2 = 1.0 - mse / var
    mae = (pred - y_te.float()).abs().mean().item()
    return {"r2": round(r2, 4), "mae": round(mae, 3)}


def train_and_probe_v2(label, n_cues=7, target_latches=3.0, seed=2026, M=8, neps=1500):
    torch.manual_seed(seed)
    subs = make_tmaze_subspaces(48, seed=seed)
    m = HierarchicalDendriticCircuit(M=M, d_in=48, mode="full", device="cpu")
    if target_latches != 3.0:
        m.target_latch_ca = (target_latches / 16.0) / (1.0 - m.ca_decay)
        m.latch_ca.fill_(m.target_latch_ca)

    t0 = time.time()
    hist = []
    curve = {}
    for ep in range(1, neps + 1):
        seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(
            M, subs, n_cues=n_cues, delay_min=6, delay_max=10, distractor_amp=0.0
        )
        ep_acc = 0.0
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = m.apply_dopamine(target, sleep_interval=20)
        hist.append(ep_acc)
        if ep in (250, 500, 1000, 1500):
            curve[ep] = round(100.0 * sum(hist[-40:]) / min(40, len(hist)), 2)

    # Frozen eval + state dump over 500 episodes (take animal 0 for clean single-agent linear probes)
    n_probe_eps = 500
    X_m1 = []
    y_maj = []
    y_nr = []
    y_nl = []
    y_maj3 = []
    v2_accs = []
    active_latches_at_go = []

    # Track per-click new-branch latching on 1st R, 2nd R, 3rd+ R click (animal 0)
    click_latch_stats = {"1st_R": [], "2nd_R": [], "3rd+_R": [], "1st_L": [], "2nd_L": [], "3rd+_L": []}

    for ep_i in range(n_probe_eps):
        seq, target, t_dec, _, cue_times, _, cues_bin = generate_tmaze_episode(
            M, subs, n_cues=n_cues, delay_min=6, delay_max=10, distractor_amp=0.0
        )
        r_seen = 0
        l_seen = 0
        cue_map = {tc: k for k, tc in enumerate(cue_times)}
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            latched_now, _, _, _ = m.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=False)
            if t in cue_map:
                k = cue_map[t]
                is_r = int(cues_bin[k, 0].item()) == 1
                new_latches_per_tree = latched_now[0].sum(dim=-1).mean().item()
                if is_r:
                    r_seen += 1
                    key = "1st_R" if r_seen == 1 else ("2nd_R" if r_seen == 2 else "3rd+_R")
                else:
                    l_seen += 1
                    key = "1st_L" if l_seen == 1 else ("2nd_L" if l_seen == 2 else "3rd+_L")
                click_latch_stats[key].append(new_latches_per_tree)
            if is_dec:
                # Animal 0 frozen dendritic plateau state [d_pyr * B = 128]
                X_m1.append(m.m1[0].reshape(-1).clone())
                active_latches_at_go.append((m.m1[0] > 0.30).float().sum(dim=-1).mean().item())
                nr = int(cues_bin[:, 0].sum().item())
                y_nr.append(nr)
                y_nl.append(n_cues - nr)
                y_maj.append(int(target[0].item()))
                y_maj3.append(1 if int(cues_bin[: min(3, n_cues), 0].sum().item()) >= 2 else 0)
                v2_accs.append((m.last_act == target).float().mean().item())

    X = torch.stack(X_m1, dim=0)
    ym = torch.tensor(y_maj)
    ynr = torch.tensor(y_nr)
    ynl = torch.tensor(y_nl)
    ym3 = torch.tensor(y_maj3)

    split = 350
    probe_maj = fit_logistic_probe(X[:split], ym[:split], X[split:], ym[split:])
    probe_maj3 = fit_logistic_probe(X[:split], ym3[:split], X[split:], ym3[split:])
    probe_nr = fit_ridge_probe(X[:split], ynr[:split], X[split:], ynr[split:])
    probe_nl = fit_ridge_probe(X[:split], ynl[:split], X[split:], ynl[split:])

    click_summary = {
        k: round(sum(v) / max(1, len(v)), 3) for k, v in click_latch_stats.items()
    }
    res = {
        "label": label,
        "n_cues": n_cues,
        "target_latches": target_latches,
        "v2_eval_acc_pct": round(100.0 * sum(v2_accs) / len(v2_accs), 2),
        "train_curve": curve,
        "r_bar_mean": round(m.r_bar.mean().item(), 4),
        "theta_v_mean": round(m.theta_v.mean().item(), 3),
        "active_latches_at_go_per_tree": round(sum(active_latches_at_go) / len(active_latches_at_go), 3),
        "new_latches_per_tree_by_click_order": click_summary,
        "linear_probe_from_frozen_m1": {
            "majority_acc_pct": probe_maj,
            "first3_majority_acc_pct": probe_maj3,
            "count_R_ridge": probe_nr,
            "count_L_ridge": probe_nl,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"\n=== {label} (n_cues={n_cues}, target_latches={target_latches}, {res['elapsed_s']}s) ===", flush=True)
    print(f"  v2 Eval Acc: {res['v2_eval_acc_pct']:5.1f}% | train_curve={curve} | r_bar={res['r_bar_mean']} | theta_v={res['theta_v_mean']}", flush=True)
    print(f"  Active latches at Go: {res['active_latches_at_go_per_tree']:.2f}/tree | New latches by click: {click_summary}", flush=True)
    print(f"  FROZEN m1 PROBE -> Majority: {probe_maj:5.1f}% | First-3 Maj: {probe_maj3:5.1f}% | #R R2={probe_nr['r2']} (MAE {probe_nr['mae']}) | #L R2={probe_nl['r2']} (MAE {probe_nl['mae']})", flush=True)
    return res


def main():
    print("=" * 112, flush=True)
    print("T-MAZE DIAGNOSTIC FORK: STEPS 1, 2 & 3 (STRICTLY ON TUNING SEED 2026)", flush=True)
    print("=" * 112, flush=True)

    c = step1_analytic_ceilings()
    print(
        f"STEP 1 CEILINGS (7 fair clicks, n=200k): "
        f"All-7={c['all_7_majority_pct']}% | First-3 Maj={c['first_3_majority_pct']}% | "
        f"First-1={c['first_1_click_pct']}% | Presence-only (any R / any L)={c['presence_only_anyR_anyL_pct']}%",
        flush=True,
    )

    s2 = train_and_probe_v2("Step2: Untouched v2 on 7-click T-Maze", n_cues=7, target_latches=3.0)
    s3a = train_and_probe_v2("Step3A: Untouched v2 on 3-click T-Maze", n_cues=3, target_latches=3.0)
    s3b = train_and_probe_v2("Step3B: v2 budget=7.0 on 7-click T-Maze", n_cues=7, target_latches=7.0)

    out = ROOT / "results" / "diag_tmaze_fork.json"
    out.write_text(json.dumps({"step1_ceilings": c, "step2": s2, "step3a_3click": s3a, "step3b_budget7": s3b}, indent=2), encoding="utf-8")
    print(f"\nSaved T-Maze fork diagnostic to {out}", flush=True)


if __name__ == "__main__":
    main()
