"""
Stage 2 P4b Diagnostic Controls (Tuning Seeds 5001..5003):
  1. Frozen-Deep Top-Layer Held-Out Linear Probe:
     Tests whether XOR label information actually reaches the top readout layer through
     random frozen nonlinear layers, or whether random frozen layers simply scramble the signal.
  2. Shuffled-Reward Control:
     Runs the exact same 4L and 6L full stacks with randomly permuted (chance) rewards,
     comparing per-layer weight movement (dW/W) and held-out layer decodability against
     true-reward training to separate reward-driven learning from Hebbian/homeostatic drift.
"""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s2_p4b_deep_stack_and_freeze import DeepDendriticStackV3

torch.set_num_threads(8)


def extract_top_layer_features(model, subs, n_episodes=160, M=4, dist_amp=2.65):
    """Collect frozen top-layer features h_top (input to W_hid[-1]) and ground-truth labels."""
    feats, labels = [], []
    n_layers = len(model.W_hid)
    l_top = n_layers - 1
    with torch.no_grad():
        for _ in range(n_episodes):
            seq, target, t_dec, *_ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=dist_amp)
            # Step through episode with train=False, capturing h_cur at t == t_dec
            T = len(seq)
            for t in range(T):
                x_t = seq[t]
                is_dec = (t == t_dec)
                c4 = model.c_sahp.pow(4)
                r_eff = c4 / (c4 + 0.05)
                model.c_sahp = 0.56 * model.c_sahp
                a_eff = 1.0 - r_eff
                eff_leak = 0.9985 * (1.0 - 0.85 * r_eff)

                u_branch = torch.bmm(model.W1.view(M, model.d_pyr * model.B, model.d_in), x_t.unsqueeze(-1)).view(M, model.d_pyr, model.B)
                v_depol = F.relu(u_branch)
                branch_drive = torch.tanh(0.85 * v_depol)
                v_bin = v_depol[:, :, :model.n_bin]
                occ_bin = model.m1[:, :, :model.n_bin]
                ve = F.relu(v_bin - model.theta_v)
                surp = torch.sigmoid(-4.0 + 15.0 * ve - 8.0 * occ_bin)
                av = -4.5 * occ_bin + 2.60 * torch.tanh(1.10 * F.relu(v_bin - 0.65 * model.theta_v)) + model.cable_offset[:, :, :model.n_bin] - 0.75
                drv = torch.sigmoid(3.5 * av)
                wc = F.softmax(12.0 * av, dim=-1)
                g1_bin = a_eff * (surp * drv * torch.clamp(wc * 1.05, 0.0, 1.0))
                m_bin = (1.0 - g1_bin) * (eff_leak * occ_bin) + g1_bin * branch_drive[:, :, :model.n_bin]
                v_gr = v_depol[:, :, model.n_bin:]
                gr_d = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
                m_gr = torch.clamp(eff_leak * model.m1[:, :, model.n_bin:] + a_eff * (0.22 * gr_d), 0.0, 1.8)
                model.m1 = torch.cat([m_bin, m_gr], dim=-1)

                if is_dec:
                    m_clean = torch.tanh(2.5 * model.m1)
                    h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, model.C_trunk.T) - 1.35))
                    h_cur = torch.cat([m_clean, h_trunk], dim=-1).reshape(M, model.d1_out)
                    for l in range(l_top):
                        vb = torch.bmm(model.W_hid[l], h_cur.unsqueeze(-1)).squeeze(-1) + model.b_hid[l]
                        sig = torch.sigmoid(2.2 * vb)
                        sfa = sig - model.e_ema[l]
                        h_next = sfa - sfa.mean(dim=-1, keepdim=True)
                        h_std = h_next.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=0.15)
                        h_cur = h_next * (0.28 / h_std)
                    feats.append(h_cur[0].clone())
                    labels.append(target[0].item())
                    model.c_sahp.fill_(1.0)
    X = torch.stack(feats, dim=0)
    y = torch.tensor(labels, dtype=torch.float32) * 2.0 - 1.0
    return X, y


def fit_ridge_heldout_probe(X, y, l2=1.0):
    """50/50 chronological train/test split ridge linear probe -> held-out classification accuracy (%)."""
    n = X.shape[0]
    n_tr = n // 2
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_te, y_te = X[n_tr:], y[n_tr:]
    # Add bias column
    ones_tr = torch.ones(n_tr, 1)
    ones_te = torch.ones(n - n_tr, 1)
    A = torch.cat([X_tr, ones_tr], dim=1)
    B = torch.cat([X_te, ones_te], dim=1)
    d = A.shape[1]
    reg = l2 * torch.eye(d)
    reg[-1, -1] = 0.0
    w = torch.linalg.solve(A.T @ A + reg, A.T @ y_tr)
    pred_tr = ((A @ w) > 0).float() * 2.0 - 1.0
    pred_te = ((B @ w) > 0).float() * 2.0 - 1.0
    return round(100.0 * (pred_tr == y_tr).float().mean().item(), 2), round(100.0 * (pred_te == y_te).float().mean().item(), 2)


def run_condition(name, hidden_dims, seeds, freeze_deep=False, shuffle_rewards=False, n_train=1400):
    t0 = time.time()
    accs_1x, probes_tr, probes_te, moves = [], [], [], []
    for s in seeds:
        torch.manual_seed(s)
        subs = make_random_subspaces(48, seed=s)
        m = DeepDendriticStackV3(M=4, d_in=48, hidden_dims=hidden_dims, freeze_deep_layers=freeze_deep)
        for _ in range(n_train):
            seq, target, t_dec, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            tgt_train = torch.randint(0, 2, target.shape) if shuffle_rewards else target
            m.run_episode(seq, tgt_train, t_dec, train=True, sleep_interval=20)
        # Eval 1x
        ev = []
        for _ in range(40):
            seq, target, t_dec, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            ev.append(m.run_episode(seq, target, t_dec, train=False))
        accs_1x.append(round(100.0 * sum(ev) / len(ev), 2))
        moves.append([round(v, 3) for v in m.weight_movement_per_layer()])
        X, y = extract_top_layer_features(m, subs, n_episodes=240, M=4, dist_amp=2.65)
        ptr, pte = fit_ridge_heldout_probe(X, y, l2=1.0)
        probes_tr.append(ptr); probes_te.append(pte)

    avg_mv = [round(sum(mv[i] for mv in moves) / len(moves), 3) for i in range(len(moves[0]))]
    out = {
        "name": name,
        "depth": 2 + len(hidden_dims),
        "freeze_deep": freeze_deep,
        "shuffle_rewards": shuffle_rewards,
        "acc_1x_mean": round(sum(accs_1x) / len(accs_1x), 2),
        "acc_1x_per_seed": accs_1x,
        "top_probe_train_mean": round(sum(probes_tr) / len(probes_tr), 2),
        "top_probe_heldout_mean": round(sum(probes_te) / len(probes_te), 2),
        "top_probe_heldout_per_seed": probes_te,
        "avg_dW_over_W": avg_mv,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [{name:28s}] 1x={out['acc_1x_mean']:5.1f}% | top_probe(tr/held)={out['top_probe_train_mean']:5.1f}%/{out['top_probe_heldout_mean']:5.1f}% | "
        f"dW/W={out['avg_dW_over_W']} ({out['elapsed_s']:.0f}s)",
        flush=True,
    )
    return out


def main():
    seeds = [5001, 5002, 5003]
    print("=" * 112, flush=True)
    print(f"STAGE 2 P4b DIAGNOSTIC CONTROLS: FROZEN-DEEP TOP-LAYER PROBE + SHUFFLED-REWARD DRIFT | SEEDS {seeds}", flush=True)
    print("=" * 112, flush=True)
    res = {"seeds": seeds, "conditions": {}}
    for name, dims, frz, shuf in [
        ("4L_true_reward", (256, 192), False, False),
        ("4L_shuffled_reward", (256, 192), False, True),
        ("4L_frozen_deep", (256, 192), True, False),
        ("6L_true_reward", (256, 192, 160, 128), False, False),
        ("6L_shuffled_reward", (256, 192, 160, 128), False, True),
        ("6L_frozen_deep", (256, 192, 160, 128), True, False),
    ]:
        res["conditions"][name] = run_condition(name, dims, seeds, freeze_deep=frz, shuffle_rewards=shuf, n_train=1400)

    out_path = ROOT / "results" / "s2_p4b_probe_and_shuffle_tune5001.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved P4b diagnostic probe/shuffle results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
