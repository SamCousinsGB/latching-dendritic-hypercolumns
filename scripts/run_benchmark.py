import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.runner import run_full_suite


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Hierarchical Unipolar Dendritic Circuit benchmark suite."
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--swap-episodes", type=int, default=900)
    parser.add_argument("--batch-animals", type=int, default=48, help="Number of parallel animals M.")
    parser.add_argument("--d-in", type=int, default=48)
    parser.add_argument("--sleep-interval", type=int, default=20)
    parser.add_argument("--core-only", action="store_true", help="Skip baselines and ablations.")
    parser.add_argument("--skip-ablations", action="store_true", help="Run baselines but skip ablations.")
    parser.add_argument("--no-fail-fast", action="store_true", help="Disable early abort on health check.")
    parser.add_argument("--device", type=str, default=None, help="Force cpu or cuda.")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU thread count.")
    parser.add_argument("--save-json", type=str, default=None, help="Path to write JSON telemetry.")
    return parser.parse_args()


def main():
    args = parse_args()
    run_full_suite(
        seed=args.seed,
        d_in=args.d_in,
        M_eval=args.batch_animals,
        T_episodes=args.episodes,
        swap_episodes=args.swap_episodes,
        sleep_int=args.sleep_interval,
        core_only=args.core_only,
        skip_ablations=args.skip_ablations,
        fail_fast=not args.no_fail_fast,
        save_json=args.save_json,
        device=args.device,
        num_threads=args.threads,
    )


if __name__ == "__main__":
    main()
