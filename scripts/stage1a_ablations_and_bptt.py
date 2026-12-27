import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
    measure_subspace_energy,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from dendritic_learning.models.bptt_baselines import (
    BPTTGRUBaseline,
    BPTTTransformerBaseline,
    eval_bptt_horizon,
)


def save_progress(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def train_converged_bptt(
    model_type,
    subspaces,
    episode_fn,
    M=48,
    num_episodes=5000,
    lr=2e-3,
    loss_mode="supervised",
    seed=2026,
    device="cpu",
):
    torch.manual_seed(seed)
    if model_type == "gru":
        net = BPTTGRUBaseline(d_in=48, d_hid=64, d_out=2).to(device)
    else:
        net = BPTTTransformerBaseline(d_in=48, d_model=32, nhead=4, d_ff=64, num_layers=2, d_out=2).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_episodes, eta_min=lr * 0.1)
    h_state = None
    r_bar = torch.zeros(M, device=device)
    acc_hist = []

    with torch.enable_grad():
        net.train()
        for _ in range(num_episodes):
            seq, target, t_dec, _, _, _, _ = episode_fn(M, subspaces)
            opt.zero_grad(set_to_none=True)
            if model_type == "gru":
                logits, h_state = net.forward_episode(seq, t_dec, h_prev=h_state)
            else:
                logits = net.forward_episode(seq, t_dec)

            if loss_mode == "supervised":
                loss = F.cross_entropy(logits, target)
                acc = (logits.argmax(dim=-1) == target).float().mean().item()
            else:
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                act = dist.sample()
                correct = (act == target).float()
                rew = correct * 2.0 - 1.0
                adv = rew - r_bar
                r_bar = 0.96 * r_bar + 0.04 * rew
                loss = -(dist.log_prob(act) * adv.detach()).mean()
                acc = correct.mean().item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            acc_hist.append(acc)

    return net, h_state, acc_hist


def continue_bptt_swap_fresh_lr(net, h_state, model_type, swapped_subspaces, episode_fn, M=48, num_episodes=900, lr=2e-3, loss_mode="supervised", device="cpu"):
    # Give Adam a fresh full LR for online post-swap recovery (generous to BPTT!)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    r_bar = torch.zeros(M, device=device)
    acc_hist = []
    with torch.enable_grad():
        net.train()
        for _ in range(num_episodes):
            seq, target, t_dec, _, _, _, _ = episode_fn(M, swapped_subspaces)
            opt.zero_grad(set_to_none=True)
            if model_type == "gru":
                logits, h_state = net.forward_episode(seq, t_dec, h_prev=h_state)
            else:
                logits = net.forward_episode(seq, t_dec)
            if loss_mode == "supervised":
                loss = F.cross_entropy(logits, target)
                acc = (logits.argmax(dim=-1) == target).float().mean().item()
            else:
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                act = dist.sample()
                correct = (act == target).float()
                rew = correct * 2.0 - 1.0
                adv = rew - r_bar
                r_bar = 0.96 * r_bar + 0.04 * rew
                loss = -(dist.log_prob(act) * adv.detach()).mean()
                acc = correct.mean().item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            acc_hist.append(acc)
    return 100.0 * sum(acc_hist[-100:]) / 100.0


def run_v2_ablation(mode, subspaces, distractor_amp=2.65, num_episodes=1500, seed=2026):
    torch.manual_seed(seed)
    model = HierarchicalDendriticCircuit(M=48, d_in=48, mode=mode, device="cpu")
    acc_hist = []
    t0 = time.time()
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
            48, subspaces, 48, 3, 6, distractor_amp=distractor_amp
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=20)
        acc_hist.append(ep_acc)

    # Greedy eval on 100 fresh episodes at 1x and 16x
    def eval_gap(gmin, gmax):
        accs = []
        for _ in range(100):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
                48, subspaces, 48, gmin, gmax, distractor_amp=distractor_amp
            )
            for t_idx in range(len(seq)):
                is_dec = t_idx == t_dec
                model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=False)
                if is_dec:
                    accs.append((model.last_act == target).float().mean().item())
        return 100.0 * sum(accs) / len(accs)

    gr_1x = eval_gap(3, 6)
    gr_16x = eval_gap(50, 70)
    p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
    dt = time.time() - t0
    tr = 100.0 * sum(acc_hist[-100:]) / 100.0
    return {
        "mode": mode,
        "distractor_amp": distractor_amp,
        "train_acc": tr,
        "greedy_1x": gr_1x,
        "greedy_16x": gr_16x,
        "task_energy": p_c + p_e,
        "dist_energy": p_d,
        "elapsed_s": dt,
    }


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    out_path = "results/stage1a_ablations_bptt.json"
    results = {"converged_bptt_xor": [], "converged_bptt_kv": [], "ablations_4.5x": [], "ablations_1.0x": []}

    xor_subs = make_random_subspaces(48, "cpu", 2026)
    xor_swap = make_adversarial_swapped_subspaces(xor_subs, "cpu")
    kv_subs = make_kv_recall_subspaces(48, "cpu", 4041)

    # 1. Converged 5,000-step BPTT Baselines on 3-Event XOR (4.5x)
    print("=" * 124)
    print("STAGE 1A-1: CONVERGED 5,000-STEP ADAMW BPTT BASELINES ON 3-EVENT XOR (4.5x) + 16x STRETCH + SWAP")
    print("=" * 124)
    xor_train_fn = lambda M, s: generate_streaming_episode(M, s, 48, 3, 6, distractor_amp=2.65)
    horizons = [("1x", 3, 6), ("3x", 10, 15), ("8x", 25, 35), ("16x", 50, 70)]
    bptt_configs = [
        ("BPTT-GRU (5k, Sup-CE, lr=2e-3)", "gru", "supervised", 2e-3, 5000),
        ("BPTT-GRU (5k, RL, lr=2e-3)", "gru", "reinforce", 2e-3, 5000),
        ("BPTT-Transformer (5k, Sup-CE, lr=1.5e-3)", "transformer", "supervised", 1.5e-3, 5000),
        ("BPTT-Transformer (5k, RL, lr=1.5e-3)", "transformer", "reinforce", 1.5e-3, 5000),
    ]
    for lbl, mtype, lmode, lr, neps in bptt_configs:
        t0 = time.time()
        net, h_st, hist = train_converged_bptt(mtype, xor_subs, xor_train_fn, 48, neps, lr, lmode, 2026)
        h_res = {}
        for hlbl, g0, g1 in horizons:
            fn = lambda M, s, g0=g0, g1=g1: generate_streaming_episode(M, s, 48, g0, g1, distractor_amp=2.65)
            h_res[hlbl] = 100.0 * eval_bptt_horizon(net, mtype, xor_subs, fn, 48, 100)
        sw_tr = continue_bptt_swap_fresh_lr(net, h_st, mtype, xor_swap, xor_train_fn, 48, 900, lr, lmode)
        sw_gr = 100.0 * eval_bptt_horizon(net, mtype, xor_swap, xor_train_fn, 48, 100)
        dt = time.time() - t0
        row = {"label": lbl, "train_acc": 100.0 * sum(hist[-100:]) / 100.0, "horizons": h_res, "swap_train": sw_tr, "swap_greedy": sw_gr, "elapsed_s": dt}
        results["converged_bptt_xor"].append(row)
        save_progress(out_path, results)
        print(
            f"  {lbl:42s} | Tr:{row['train_acc']:5.1f}% | 1x:{h_res['1x']:5.1f}% | 3x:{h_res['3x']:5.1f}% | "
            f"8x:{h_res['8x']:5.1f}% | 16x:{h_res['16x']:5.1f}% | Swap:{sw_gr:5.1f}% | {dt:5.1f}s",
            flush=True,
        )

    # 2. Converged 3,000-step BPTT Baselines on KV-Recall (4.5x)
    print("\n" + "=" * 124)
    print("STAGE 1A-2: CONVERGED 3,000-STEP ADAMW BPTT BASELINES ON ASSOCIATIVE KV-RECALL (4.5x) + 16x STRETCH")
    print("=" * 124)
    kv_train_fn = lambda M, s: generate_kv_recall_episode(M, s, 48, 3, 6, distractor_amp=2.65)
    for lbl, mtype, lmode, lr, _ in bptt_configs:
        t0 = time.time()
        net, _, hist = train_converged_bptt(mtype, kv_subs, kv_train_fn, 48, 3000, lr, lmode, 2026)
        h_res = {}
        for hlbl, g0, g1 in horizons:
            fn = lambda M, s, g0=g0, g1=g1: generate_kv_recall_episode(M, s, 48, g0, g1, distractor_amp=2.65)
            h_res[hlbl] = 100.0 * eval_bptt_horizon(net, mtype, kv_subs, fn, 48, 100)
        dt = time.time() - t0
        row = {"label": lbl.replace("5k", "3k"), "train_acc": 100.0 * sum(hist[-100:]) / 100.0, "horizons": h_res, "elapsed_s": dt}
        results["converged_bptt_kv"].append(row)
        save_progress(out_path, results)
        print(
            f"  {row['label']:42s} | Tr:{row['train_acc']:5.1f}% | 1x:{h_res['1x']:5.1f}% | 3x:{h_res['3x']:5.1f}% | "
            f"8x:{h_res['8x']:5.1f}% | 16x:{h_res['16x']:5.1f}% | {dt:5.1f}s",
            flush=True,
        )

    # 3. Complete 10-Component v2 Ablation Matrix on 4.5x
    print("\n" + "=" * 124)
    print("STAGE 1A-3: COMPLETE 10-COMPONENT v2 ABLATION MATRIX ON 4.5x DISTRACTORS (1,500 eps, seed=2026)")
    print("=" * 124)
    abl_modes_45 = [
        ("full", "Full v2 Unified Dendritic"),
        ("no_self_shunt", "Abl: No Dendritic Self-Shunt (1+0.35v^2)"),
        ("no_pv_norm", "Abl: No L4 PV Divisive Norm"),
        ("no_sahp", "Abl: No Endogenous SK sAHP Reset"),
        ("no_sst", "Abl: No Martinotti SST Cancellation"),
        ("no_latch", "Abl: No NMDA Plateau Write-Protection"),
        ("no_trunk", "Abl: No Oblique Ca2+ Coincidence Trunks"),
        ("no_sleep", "Abl: No Unipolar SWR Sleep Alignment"),
        ("no_hab_ltd", "Abl: No Volley Hab-LTD"),
        ("no_lat_comp", "Abl: No Lateral Dendritic Competition"),
        ("no_theta_homeo", "Abl: No Adaptive Threshold Homeostasis"),
    ]
    for mode, desc in abl_modes_45:
        r = run_v2_ablation(mode, xor_subs, distractor_amp=2.65, num_episodes=1500, seed=2026)
        r["desc"] = desc
        results["ablations_4.5x"].append(r)
        save_progress(out_path, results)
        print(
            f"  {desc:42s} | Tr:{r['train_acc']:5.1f}% | 1x:{r['greedy_1x']:5.1f}% | 16x:{r['greedy_16x']:5.1f}% | "
            f"T:{r['task_energy']:4.1f}% D:{r['dist_energy']:4.1f}% | {r['elapsed_s']:5.1f}s",
            flush=True,
        )

    # 4. Key v2 Component Ablations on 1.0x Iso-Energetic Distractors
    print("\n" + "=" * 124)
    print("STAGE 1A-4: KEY v2 ABLATIONS ON 1.0x ISO-ENERGETIC DISTRACTORS (1,500 eps, seed=2026)")
    print("=" * 124)
    abl_modes_10 = [
        ("full", "Full v2 Unified (1.0x Iso-Energetic)"),
        ("no_self_shunt", "Abl: No Dendritic Self-Shunt (1.0x)"),
        ("no_sahp", "Abl: No Endogenous SK sAHP (1.0x)"),
        ("no_sst", "Abl: No Martinotti SST (1.0x)"),
        ("no_lat_comp", "Abl: No Lateral Competition (1.0x)"),
    ]
    for mode, desc in abl_modes_10:
        r = run_v2_ablation(mode, xor_subs, distractor_amp=1.25, num_episodes=1500, seed=2026)
        r["desc"] = desc
        results["ablations_1.0x"].append(r)
        save_progress(out_path, results)
        print(
            f"  {desc:42s} | Tr:{r['train_acc']:5.1f}% | 1x:{r['greedy_1x']:5.1f}% | 16x:{r['greedy_16x']:5.1f}% | "
            f"T:{r['task_energy']:4.1f}% D:{r['dist_energy']:4.1f}% | {r['elapsed_s']:5.1f}s",
            flush=True,
        )

    print(f"\nStage 1a complete! Saved all results to {out_path}")


if __name__ == "__main__":
    main()
