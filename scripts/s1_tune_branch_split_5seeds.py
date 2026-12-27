import json
import math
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
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    generate_tmaze_episode,
    make_tmaze_subspaces,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp

torch.set_num_threads(8)


def mean_std(vals):
    n = len(vals)
    mu = sum(vals) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, n - 1))
    return round(mu, 2), round(sd, 2)


def eval_split(n_graded, seeds=(2026, 2027, 2028, 2029, 2030), M=16, neps=1500):
    tag = f"{8 - n_graded}+{n_graded}"
    t0 = time.time()
    metrics = {
        "tmaze_0x_1x": [], "tmaze_0x_12x": [],
        "tmaze_4.5x_1x": [],
        "xor_0x_1x": [], "xor_0x_16x": [],
        "xor_1.0x_1x": [], "xor_1.0x_16x": [],
        "xor_4.5x_1x": [], "xor_4.5x_16x": [], "xor_4.5x_swap": [],
        "kv_4.5x_1x": [], "kv_4.5x_16x": [],
    }

    for s in seeds:
        # 1. T-Maze 0x
        torch.manual_seed(s)
        subs_tm = make_tmaze_subspaces(48, seed=s)
        m = HierarchicalDendriticCircuit(M=M, d_in=48, n_graded=n_graded, active_event_hab=True)
        for _ in range(neps):
            seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=6, delay_max=10, distractor_amp=0.0)
            run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        e1 = [run_episode_cpp(m, *generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=6, delay_max=10, distractor_amp=0.0)[:3], train=False, n_threads=8) for _ in range(40)]
        e12 = [run_episode_cpp(m, *generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=80, delay_max=120, distractor_amp=0.0)[:3], train=False, n_threads=8) for _ in range(40)]
        metrics["tmaze_0x_1x"].append(100.0 * sum(e1) / len(e1))
        metrics["tmaze_0x_12x"].append(100.0 * sum(e12) / len(e12))

        # 2. T-Maze 4.5x
        torch.manual_seed(s)
        m = HierarchicalDendriticCircuit(M=M, d_in=48, n_graded=n_graded, active_event_hab=True)
        for _ in range(neps):
            seq, target, t_dec, _, _, _, _ = generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=6, delay_max=10, distractor_amp=2.65)
            run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        e1 = [run_episode_cpp(m, *generate_tmaze_episode(M, subs_tm, n_cues=7, delay_min=6, delay_max=10, distractor_amp=2.65)[:3], train=False, n_threads=8) for _ in range(40)]
        metrics["tmaze_4.5x_1x"].append(100.0 * sum(e1) / len(e1))

        # 3. 3-Event XOR (0x, 1.0x, 4.5x + Swap)
        for key_p, damp, do_swap in [("xor_0x", 0.0, False), ("xor_1.0x", 1.25, False), ("xor_4.5x", 2.65, True)]:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = HierarchicalDendriticCircuit(M=M, d_in=48, n_graded=n_graded, active_event_hab=True)
            for _ in range(neps):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=damp)
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            e1 = [run_episode_cpp(m, *generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=damp)[:3], train=False, n_threads=8) for _ in range(40)]
            e16 = [run_episode_cpp(m, *generate_streaming_episode(M, subs, min_gap=50, max_gap=70, distractor_amp=damp)[:3], train=False, n_threads=8) for _ in range(40)]
            metrics[f"{key_p}_1x"].append(100.0 * sum(e1) / len(e1))
            metrics[f"{key_p}_16x"].append(100.0 * sum(e16) / len(e16))
            if do_swap:
                sw = make_adversarial_swapped_subspaces(subs)
                for _ in range(900):
                    seq, target, t_dec, _, _, _, _ = generate_streaming_episode(M, sw, min_gap=3, max_gap=6, distractor_amp=damp)
                    run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                esw = [run_episode_cpp(m, *generate_streaming_episode(M, sw, min_gap=3, max_gap=6, distractor_amp=damp)[:3], train=False, n_threads=8) for _ in range(40)]
                metrics["xor_4.5x_swap"].append(100.0 * sum(esw) / len(esw))

        # 4. Associative KV-Recall 4.5x
        torch.manual_seed(s)
        subs_kv = make_kv_recall_subspaces(48, seed=s)
        m = HierarchicalDendriticCircuit(M=M, d_in=48, n_graded=n_graded, active_event_hab=True)
        for _ in range(neps):
            seq, target, t_dec, _, _, _, _ = generate_kv_recall_episode(M, subs_kv, min_gap=3, max_gap=6, distractor_amp=2.65)
            run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        e1 = [run_episode_cpp(m, *generate_kv_recall_episode(M, subs_kv, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=8) for _ in range(40)]
        e16 = [run_episode_cpp(m, *generate_kv_recall_episode(M, subs_kv, min_gap=50, max_gap=70, distractor_amp=2.65)[:3], train=False, n_threads=8) for _ in range(40)]
        metrics["kv_4.5x_1x"].append(100.0 * sum(e1) / len(e1))
        metrics["kv_4.5x_16x"].append(100.0 * sum(e16) / len(e16))

    summary = {k: {"mean": mean_std(v)[0], "std": mean_std(v)[1], "per_seed": [round(x, 2) for x in v]} for k, v in metrics.items()}
    dt = time.time() - t0
    print(
        f"  Split {tag} ({dt:5.1f}s) | "
        f"TM0x: {summary['tmaze_0x_1x']['mean']:4.1f}%/{summary['tmaze_0x_12x']['mean']:4.1f}% | "
        f"TM4.5x: {summary['tmaze_4.5x_1x']['mean']:4.1f}% | "
        f"XOR0x: {summary['xor_0x_1x']['mean']:5.1f}%/{summary['xor_0x_16x']['mean']:5.1f}% | "
        f"XOR1x: {summary['xor_1.0x_1x']['mean']:4.1f}%/{summary['xor_1.0x_16x']['mean']:4.1f}% | "
        f"XOR4.5x: {summary['xor_4.5x_1x']['mean']:4.1f}%/{summary['xor_4.5x_16x']['mean']:4.1f}%/Sw:{summary['xor_4.5x_swap']['mean']:4.1f}% | "
        f"KV: {summary['kv_4.5x_1x']['mean']:4.1f}%/{summary['kv_4.5x_16x']['mean']:4.1f}%",
        flush=True,
    )
    return summary


def main():
    seeds = [2026, 2027, 2028, 2029, 2030]
    out_path = ROOT / "results" / "s1_tune_branch_split_5seeds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"tuning_seeds": seeds, "splits": {}}

    print("=" * 124, flush=True)
    print("STAGE 1 v2.1 BRANCH-SPLIT PARETO SWEEP (8+0, 6+2, 4+4, 2+6) | STRICTLY ON 5 TUNING SEEDS 2026..2030", flush=True)
    print("=" * 124, flush=True)

    for ng in [0, 2, 4, 6]:
        tag = f"{8 - ng}+{ng}"
        report["splits"][tag] = eval_split(ng, seeds=seeds)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved 5-seed tuning sweep to {out_path}", flush=True)


if __name__ == "__main__":
    main()
