import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.benchmarks.hard_memory_tasks import (
    generate_3slot_kv_episode,
    generate_4event_xor_episode,
    make_3slot_kv_subspaces,
    make_4event_xor_subspaces,
)
from dendritic_learning.models.stacked_dendritic_v3 import StackedDendriticCortex
from stage2_v3_stacked_cortex import eval_circuit, train_circuit


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    out = Path("results/stage2b_v31_verify.json")
    res = {}

    tasks = [
        (
            "kv_3slot",
            "3-Slot Associative Key-Value Recall (4 Events, 4.5x)",
            make_3slot_kv_subspaces(48, "cpu", 6061),
            lambda a, b: (lambda M, s: generate_3slot_kv_episode(M, s, 48, a, b, distractor_amp=2.65)),
            (2, 5),
            (35, 50),
            2000,
        ),
        (
            "xor_4event",
            "4-Event Nonlinear Parity (A xor B xor C xor D, 4.5x)",
            make_4event_xor_subspaces(48, "cpu", 5051),
            lambda a, b: (lambda M, s: generate_4event_xor_episode(M, s, 48, a, b, distractor_amp=2.65)),
            (2, 5),
            (35, 50),
            2200,
        ),
    ]

    print("=" * 124)
    print("STAGE 2B: v3.1 STACKED 2-AREA CORTEX (Sparse Unipolar Axons + Per-Area BAC Tuft Normalization)")
    print("=" * 124)
    for key, title, subs, make_fn, g1x, g16x, neps in tasks:
        print(f"\n--- {title} ({neps} eps) ---")
        fn_1x = make_fn(*g1x)
        fn_16x = make_fn(*g16x)
        res[key] = []
        for skip_flag, lbl in [
            (True, "v3.1 Stacked 2-Area + Skip (RL)"),
            (False, "v3.1 Pure 5-Layer Stacked (No Skip, RL)"),
        ]:
            t0 = time.time()
            torch.manual_seed(2026)
            m = StackedDendriticCortex(M=48, d_in=48, use_cortico_skip=skip_flag, device="cpu")
            tr = train_circuit(m, subs, fn_1x, num_episodes=neps)
            g1 = eval_circuit(m, subs, fn_1x)
            g16 = eval_circuit(m, subs, fn_16x)
            al = m.alignment_scores()
            dt = time.time() - t0
            res[key].append({"model": lbl, "train": tr, "1x": g1, "16x": g16, "align": al, "time_s": dt})
            print(
                f"  {lbl:40s} | Tr:{tr:5.1f}% | 1x:{g1:5.1f}% | 16x:{g16:5.1f}% | {dt:5.1f}s | "
                f"cos(A1:{al['cos_a1']:.2f} A2:{al['cos_a2']:.2f} A2->A1:{al['cos_inter_a2_to_a1']:.2f} Out:{al['cos_out']:.2f})",
                flush=True,
            )
            out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\nSaved v3.1 results to {out}")


if __name__ == "__main__":
    main()
