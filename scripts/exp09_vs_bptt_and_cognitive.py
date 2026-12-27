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
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_dms_episode,
    generate_kv_recall_episode,
    make_dms_subspaces,
    make_kv_recall_subspaces,
)
from dendritic_learning.models.bptt_baselines import (
    eval_bptt_horizon,
    train_and_eval_bptt,
)


def run_dendritic_on_task(
    subspaces,
    episode_fn,
    model=None,
    M=48,
    num_episodes=1500,
    d_in=48,
    sleep_interval=20,
    train=True,
    seed=2026,
    device="cpu",
):
    if model is None:
        torch.manual_seed(seed)
        model = HierarchicalDendriticCircuit(M=M, d_in=d_in, mode="full", device=device)

    acc_hist = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = episode_fn(model.M, subspaces)
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], is_decision=is_dec, train=train)
            if is_dec:
                if train:
                    ep_acc = model.apply_dopamine(target, sleep_interval=sleep_interval)
                else:
                    ep_acc = (model.last_act == target).float().mean().item()
        acc_hist.append(ep_acc)

    win = min(100, len(acc_hist))
    return model, sum(acc_hist[-win:]) / win


def continue_bptt_swap(net, opt, h_state, model_type, swapped_subspaces, episode_fn, M=48, num_episodes=900, loss_mode="supervised", device="cpu"):
    import torch.nn.functional as F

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
    win = min(100, len(acc_hist))
    return sum(acc_hist[-win:]) / win


def benchmark_suite_on_task(task_name, subspaces, make_ep_fn, swapped_subspaces=None, num_episodes=1500, swap_episodes=900):
    print("\n" + "=" * 124)
    print(f"TASK: {task_name}")
    print("=" * 124)
    horizons = [("1x", 3, 6), ("3x", 10, 15), ("8x", 25, 35), ("16x", 50, 70)]
    if "DMS" in task_name:
        horizons = [("1x", 4, 8), ("3x", 12, 18), ("8x", 30, 42), ("16x", 60, 84)]

    train_ep_fn = make_ep_fn(horizons[0][1], horizons[0][2])
    rows = []

    # 1. v2 Dendritic Circuit (Zero BPTT, Zero Weight Transport, Zero External Reset, Scalar Reward, O(1) Mem)
    t0 = time.time()
    d_model, d_train = run_dendritic_on_task(subspaces, train_ep_fn, num_episodes=num_episodes, train=True, seed=2026)
    d_h = {}
    for h_lbl, gmin, gmax in horizons:
        _, h_acc = run_dendritic_on_task(subspaces, make_ep_fn(gmin, gmax), model=d_model, num_episodes=100, train=False)
        d_h[h_lbl] = 100.0 * h_acc
    d_swap = None
    if swapped_subspaces is not None:
        _, s_acc = run_dendritic_on_task(swapped_subspaces, train_ep_fn, model=d_model, num_episodes=swap_episodes, train=True)
        _, s_gr = run_dendritic_on_task(swapped_subspaces, train_ep_fn, model=d_model, num_episodes=100, train=False)
        d_swap = (100.0 * s_acc, 100.0 * s_gr)
    d_dt = time.time() - t0
    rows.append({"model": "v2 Dendritic (O(1), 0-BPTT, RL)", "train": 100.0 * d_train, "horizons": d_h, "swap": d_swap, "time_s": d_dt})

    # 2-5. Real PyTorch Autograd BPTT Baselines (GRU & Transformer, both REINFORCE RL and Supervised CE Oracle)
    bptt_specs = [
        ("BPTT-GRU (Adam, RL)", "gru", "reinforce", 3e-3),
        ("BPTT-GRU (Adam, Sup-CE Oracle)", "gru", "supervised", 3e-3),
        ("BPTT-Transformer (Adam, RL)", "transformer", "reinforce", 3e-3),
        ("BPTT-Transformer (Adam, Sup-CE)", "transformer", "supervised", 3e-3),
    ]
    for m_label, m_type, l_mode, lr in bptt_specs:
        t0 = time.time()
        net, opt, h_st, hist = train_and_eval_bptt(
            m_type, subspaces, train_ep_fn, M=48, num_episodes=num_episodes, lr=lr, seed=2026, loss_mode=l_mode
        )
        m_h = {}
        for h_lbl, gmin, gmax in horizons:
            m_h[h_lbl] = 100.0 * eval_bptt_horizon(net, m_type, subspaces, make_ep_fn(gmin, gmax), M=48, num_episodes=100)
        m_swap = None
        if swapped_subspaces is not None:
            s_tr = 100.0 * continue_bptt_swap(
                net, opt, h_st, m_type, swapped_subspaces, train_ep_fn, M=48, num_episodes=swap_episodes, loss_mode=l_mode
            )
            s_gr = 100.0 * eval_bptt_horizon(net, m_type, swapped_subspaces, train_ep_fn, M=48, num_episodes=100)
            m_swap = (s_tr, s_gr)
        dt = time.time() - t0
        rows.append({"model": m_label, "train": 100.0 * sum(hist[-100:]) / 100.0, "horizons": m_h, "swap": m_swap, "time_s": dt})

    hdr = "  Model                             | Train |  1x   |  3x   |  8x   |  16x  | Swap(Gr) | Time"
    print(hdr)
    print("-" * 124)
    for r in rows:
        h = r["horizons"]
        sw = f"{r['swap'][1]:5.1f}%" if r["swap"] is not None else "  N/A "
        print(
            f"  {r['model']:33s} | {r['train']:5.1f}% | {h['1x']:5.1f}% | {h['3x']:5.1f}% | "
            f"{h['8x']:5.1f}% | {h['16x']:5.1f}% |  {sw}  | {r['time_s']:5.1f}s",
            flush=True,
        )
    return rows


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)

    all_results = {}

    # 1. 48D 3-Event XOR (4.5x Distractors) + Adversarial Subspace Swap
    xor_subs = make_random_subspaces(48, "cpu", 2026)
    xor_swap = make_adversarial_swapped_subspaces(xor_subs, "cpu")
    all_results["xor_4.5x"] = benchmark_suite_on_task(
        "48D Continuous 3-Event XOR (4.5x Distractors + Adversarial Swap)",
        xor_subs,
        lambda gmin, gmax: (lambda M, s: generate_streaming_episode(M, s, 48, gmin, gmax, distractor_amp=2.65)),
        swapped_subspaces=xor_swap,
        num_episodes=1500,
        swap_episodes=900,
    )

    # 2. External Cognitive Benchmark 1: 4-Item Continuous Delayed Match-to-Sample (DMS)
    dms_subs = make_dms_subspaces(48, n_items=4, device="cpu", seed=3031)
    all_results["dms_4item"] = benchmark_suite_on_task(
        "External Cognitive Task 1: 4-Item Continuous Delayed Match-to-Sample (DMS, 4.5x Distractors)",
        dms_subs,
        lambda gmin, gmax: (lambda M, s: generate_dms_episode(M, s, 48, gmin, gmax, distractor_amp=2.65)),
        swapped_subspaces=None,
        num_episodes=1500,
    )

    # 3. External Cognitive Benchmark 2: Continuous Associative Key-Value Recall
    kv_subs = make_kv_recall_subspaces(48, device="cpu", seed=4041)
    all_results["kv_recall"] = benchmark_suite_on_task(
        "External Cognitive Task 2: Continuous Associative Key-Value Recall (4.5x Distractors)",
        kv_subs,
        lambda gmin, gmax: (lambda M, s: generate_kv_recall_episode(M, s, 48, gmin, gmax, distractor_amp=2.65)),
        swapped_subspaces=None,
        num_episodes=1500,
    )

    out = Path("results/exp09_vs_bptt_and_cognitive.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved full BPTT + Cognitive comparison to {out}")


if __name__ == "__main__":
    main()
