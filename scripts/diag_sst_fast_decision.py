"""Fast 6-core SST diagnosis (full vs no_sst vs pure_error_only) on 3 tuning seeds 9501..9503."""
import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
import diag_sst_v21_vs_v32 as ds


def worker(args):
    task, mode, s = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(s)
    if task == "1.0x":
        subs = make_random_subspaces(48, seed=s)
        m = CorticalHypercolumnNetworkV3(M=4, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80)
        if mode == "no_sst":
            m.ablation_flags = 16
            m.Q2.zero_()
        for _ in range(1500):
            seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=1.25)
            if mode == "pure_error_only":
                ds.run_v32_custom_va2(m, seq, tgt, td, mode="pure_error_only", train=True)
            else:
                run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        ev = [run_episode_v3_cpp(m, *generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=1.25)[:3], train=False, n_threads=1)[0] for _ in range(100)]
    else:
        rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=s)
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80)
        if mode == "no_sst":
            m.ablation_flags = 16
            m.Q2.zero_()
        for _ in range(4800):
            seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
            if mode == "pure_error_only":
                ds.run_v32_custom_va2(m, seq, tgt, td, mode="pure_error_only", train=True)
            else:
                run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        ev = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(400)]
    return task, mode, s, round(100.0 * sum(ev) / len(ev), 2)


def main():
    t0 = time.time()
    jobs = [(t, m, s) for t in ["1.0x", "8rule_1x"] for m in ["full", "no_sst", "pure_error_only"] for s in [9501, 9502, 9503]]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(worker, jobs))
    out = {}
    for t in ["1.0x", "8rule_1x"]:
        out[t] = {}
        print(f"=== {t} (3 tuning seeds 9501..9503) ===", flush=True)
        for m in ["full", "no_sst", "pure_error_only"]:
            vals = [r[3] for r in res if r[0] == t and r[1] == m]
            out[t][m] = {"mean": round(float(np.mean(vals)), 2), "per_seed": vals}
            print(f"  {m:16s}: mean={np.mean(vals):5.2f}%  per_seed={vals}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    (ROOT / "results" / "diag_sst_fast_decision_tune9501.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
