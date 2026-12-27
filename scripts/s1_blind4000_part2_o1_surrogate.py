import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from s1_p1_partB_20seeds_o1_and_surrogate import (
    run_batched_eprop_one_seed,
    run_batched_snap1_one_seed,
    run_rnn_3factor_one_seed,
    run_surrogate_dend_one_seed,
    summarize,
)

torch.set_num_threads(8)


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))
    seeds = proto["seed_partition"]["final_blind_eval_seeds"]
    out_path = ROOT / "results" / "s1_blind4000_part2_o1_and_surrogate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_results = {"blind_seeds": seeds, "models": {}}

    specs = [
        ("eprop_alif_sym_rl", "33,602", "1-bit RL (O(1) e-prop, B=48 Adam)", seeds, lambda s: run_batched_eprop_one_seed(s, "rl", 3e-3)),
        ("eprop_alif_sym_ce", "33,602", "Exact Labels (O(1) e-prop, B=48 Adam)", seeds, lambda s: run_batched_eprop_one_seed(s, "supervised", 3e-3)),
        ("snap1_gru_rl", "31,042", "1-bit RL (O(1) SnAp-1, B=48 Adam)", seeds, lambda s: run_batched_snap1_one_seed(s, "rl", 5e-3)),
        ("snap1_gru_ce", "31,042", "Exact Labels (O(1) SnAp-1, B=48 Adam)", seeds, lambda s: run_batched_snap1_one_seed(s, "supervised", 5e-3)),
        ("rnn_3factor_rflo_hab", "44,930", "1-bit RL (0-BPTT, Same 3-Factor)", seeds, lambda s: run_rnn_3factor_one_seed(s)),
        ("surrogate_dend_bptt_ce", "17,378 active", "Exact Labels (Surrogate-BPTT)", seeds, lambda s: run_surrogate_dend_one_seed(s, "supervised", 5e-3)),
        ("surrogate_dend_ppo_rl", "17,378 active", "1-bit RL (Surrogate-PPO)", seeds[:10], lambda s: run_surrogate_dend_one_seed(s, "ppo", 5e-3)),
    ]

    print("=" * 120, flush=True)
    print(f"FRESH BLIND EVALUATION PART 2 (SEEDS {seeds[0]}..{seeds[-1]}) | O(1) LEARNERS & 2x2 SURROGATE ATTRIBUTION", flush=True)
    print("=" * 120, flush=True)

    for key, p_str, sig_str, model_seeds, fn in specs:
        t0 = time.time()
        rows = []
        for idx, s in enumerate(model_seeds):
            rows.append(fn(s))
            if (idx + 1) % 5 == 0 or (idx + 1) == len(model_seeds):
                print(
                    f"  [{key:24s} | {idx+1:2d}/{len(model_seeds)}] med1x={summarize([x['1x'] for x in rows])['median']:5.1f}% "
                    f"med16x={summarize([x['16x'] for x in rows])['median']:5.1f}% "
                    f"medPerm={summarize([x['perm'] for x in rows])['median']:5.1f}% "
                    f"medSwap={summarize([x['swap'] for x in rows])['median']:5.1f}% ({time.time()-t0:.0f}s)",
                    flush=True,
                )
        summary = {
            "params": p_str,
            "signal": sig_str,
            "1x": summarize([x["1x"] for x in rows]),
            "16x": summarize([x["16x"] for x in rows]),
            "perm": summarize([x["perm"] for x in rows]),
            "swap": summarize([x["swap"] for x in rows]),
            "raw_seeds": rows,
        }
        all_results["models"][key] = summary
        out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(
            f"==> BLIND DONE {key:24s} | 1x: {summary['1x']['median']:5.1f}% (IQR {summary['1x']['iqr']}) | "
            f"16x: {summary['16x']['median']:5.1f}% | Perm: {summary['perm']['median']:5.1f}% | Swap: {summary['swap']['median']:5.1f}%",
            flush=True,
        )

    print(f"\nSaved fresh blind Part 2 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
