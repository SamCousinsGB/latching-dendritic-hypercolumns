import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_dms_episode,
    make_dms_subspaces,
)
from dendritic_learning.benchmarks.hard_memory_tasks import (
    generate_3slot_kv_episode,
    generate_4event_xor_episode,
    make_3slot_kv_subspaces,
    make_4event_xor_subspaces,
)
from dendritic_learning.models.bptt_baselines import eval_bptt_horizon, train_and_eval_bptt
from dendritic_learning.models.stacked_dendritic_v3 import StackedDendriticCortex


def eval_circuit(model, subspaces, ep_fn, num_episodes=100):
    accs = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(model.M, subspaces)
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], is_decision=is_dec, train=False)
            if is_dec:
                accs.append((model.last_act == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def train_circuit(model, subspaces, ep_fn, num_episodes=1800, sleep_interval=20):
    acc_hist = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(model.M, subspaces)
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], is_decision=is_dec, train=True)
            if is_dec:
                ep_acc = model.apply_dopamine(target, sleep_interval=sleep_interval)
        acc_hist.append(ep_acc)
    return 100.0 * sum(acc_hist[-100:]) / 100.0


def run_task_comparison(task_name, subspaces, make_ep_fn, g1x, g16x, num_episodes=1800, seed=2026):
    print("\n" + "=" * 124)
    print(f"STAGE 2 (v3) TASK: {task_name} ({num_episodes} eps)")
    print("=" * 124)
    fn_1x = make_ep_fn(*g1x)
    fn_16x = make_ep_fn(*g16x)
    rows = []

    # 1. v2 Single-Area Baseline
    t0 = time.time()
    torch.manual_seed(seed)
    m_v2 = HierarchicalDendriticCircuit(M=48, d_in=48, mode="full", device="cpu")
    tr = train_circuit(m_v2, subspaces, fn_1x, num_episodes=num_episodes)
    g1 = eval_circuit(m_v2, subspaces, fn_1x)
    g16 = eval_circuit(m_v2, subspaces, fn_16x)
    dt = time.time() - t0
    rows.append({"model": "v2 Single-Area Dendritic (RL)", "train": tr, "1x": g1, "16x": g16, "time_s": dt})
    print(f"  {'v2 Single-Area Dendritic (RL)':38s} | Tr:{tr:5.1f}% | 1x:{g1:5.1f}% | 16x:{g16:5.1f}% | {dt:5.1f}s", flush=True)

    # 2. v3 Stacked 2-Area Cortex (Cortico-Skip: Area1->Area2 + Area1->Motor)
    t0 = time.time()
    torch.manual_seed(seed)
    m_v3s = StackedDendriticCortex(M=48, d_in=48, use_cortico_skip=True, device="cpu")
    tr = train_circuit(m_v3s, subspaces, fn_1x, num_episodes=num_episodes)
    g1 = eval_circuit(m_v3s, subspaces, fn_1x)
    g16 = eval_circuit(m_v3s, subspaces, fn_16x)
    al_s = m_v3s.alignment_scores()
    dt = time.time() - t0
    rows.append({"model": "v3 Stacked 2-Area + Skip (RL)", "train": tr, "1x": g1, "16x": g16, "align": al_s, "time_s": dt})
    print(
        f"  {'v3 Stacked 2-Area + Skip (RL)':38s} | Tr:{tr:5.1f}% | 1x:{g1:5.1f}% | 16x:{g16:5.1f}% | {dt:5.1f}s | "
        f"cos(A1:{al_s['cos_a1']:.2f} A2:{al_s['cos_a2']:.2f} A2->A1:{al_s['cos_inter_a2_to_a1']:.2f} Out:{al_s['cos_out']:.2f})",
        flush=True,
    )

    # 3. v3 Pure Stacked 2-Area Cortex (NO Skip: pure 5-layer deep Area1->Area2->Motor!)
    t0 = time.time()
    torch.manual_seed(seed)
    m_v3p = StackedDendriticCortex(M=48, d_in=48, use_cortico_skip=False, device="cpu")
    tr = train_circuit(m_v3p, subspaces, fn_1x, num_episodes=num_episodes)
    g1 = eval_circuit(m_v3p, subspaces, fn_1x)
    g16 = eval_circuit(m_v3p, subspaces, fn_16x)
    al_p = m_v3p.alignment_scores()
    dt = time.time() - t0
    rows.append({"model": "v3 Pure 5-Layer Stacked (No Skip, RL)", "train": tr, "1x": g1, "16x": g16, "align": al_p, "time_s": dt})
    print(
        f"  {'v3 Pure 5-Layer Stacked (No Skip, RL)':38s} | Tr:{tr:5.1f}% | 1x:{g1:5.1f}% | 16x:{g16:5.1f}% | {dt:5.1f}s | "
        f"cos(A1:{al_p['cos_a1']:.2f} A2:{al_p['cos_a2']:.2f} A2->A1:{al_p['cos_inter_a2_to_a1']:.2f} Out:{al_p['cos_out']:.2f})",
        flush=True,
    )

    # 4. Supervised-Oracle BPTT-GRU & BPTT-Transformer (3,000 steps)
    for lbl, mtype, lr in [("BPTT-GRU (3k, Sup-CE Oracle)", "gru", 2e-3), ("BPTT-Transformer (3k, Sup-CE Oracle)", "transformer", 1.5e-3)]:
        t0 = time.time()
        net, _, _, hist = train_and_eval_bptt(mtype, subspaces, fn_1x, M=48, num_episodes=3000, lr=lr, seed=seed, loss_mode="supervised")
        g1 = 100.0 * eval_bptt_horizon(net, mtype, subspaces, fn_1x, 48, 100)
        g16 = 100.0 * eval_bptt_horizon(net, mtype, subspaces, fn_16x, 48, 100)
        dt = time.time() - t0
        tr = 100.0 * sum(hist[-100:]) / 100.0
        rows.append({"model": lbl, "train": tr, "1x": g1, "16x": g16, "time_s": dt})
        print(f"  {lbl:38s} | Tr:{tr:5.1f}% | 1x:{g1:5.1f}% | 16x:{g16:5.1f}% | {dt:5.1f}s", flush=True)

    return rows


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    out = Path("results/stage2_v3_stacked_cortex.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {}

    # 1. 4-Item Continuous DMS (tests adaptive homeostatic band on 2-cue task!)
    dms_subs = make_dms_subspaces(48, 4, "cpu", 3031)
    res["dms_4item"] = run_task_comparison(
        "4-Item Continuous Delayed Match-to-Sample (DMS, 4.5x Distractors)",
        dms_subs,
        lambda a, b: (lambda M, s: generate_dms_episode(M, s, 48, a, b, distractor_amp=2.65)),
        (4, 8),
        (60, 84),
        num_episodes=1500,
    )
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # 2. 3-Slot Associative Key-Value Recall (4 sequential events + 4.5x distractors!)
    kv3_subs = make_3slot_kv_subspaces(48, "cpu", 6061)
    res["kv_3slot"] = run_task_comparison(
        "3-Slot Continuous Associative Key-Value Recall (4 Events, 4.5x Distractors)",
        kv3_subs,
        lambda a, b: (lambda M, s: generate_3slot_kv_episode(M, s, 48, a, b, distractor_amp=2.65)),
        (2, 5),
        (35, 50),
        num_episodes=2000,
    )
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # 3. 4-Event Hierarchical Parity (A xor B xor C xor D, 4-way nonlinear temporal binding!)
    xor4_subs = make_4event_xor_subspaces(48, "cpu", 5051)
    res["xor_4event"] = run_task_comparison(
        "4-Event Nonlinear Temporal Parity (A xor B xor C xor D, 4.5x Distractors)",
        xor4_subs,
        lambda a, b: (lambda M, s: generate_4event_xor_episode(M, s, 48, a, b, distractor_amp=2.65)),
        (2, 5),
        (35, 50),
        num_episodes=2200,
    )
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\nStage 2 (v3) complete! Saved to {out}")


if __name__ == "__main__":
    main()
