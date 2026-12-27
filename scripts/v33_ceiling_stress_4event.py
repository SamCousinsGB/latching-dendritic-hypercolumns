"""
v3.3 Ceiling Stress Test (Pre-Paper Review Item: show where v3.3 starts to struggle):
Since v3.3 reached 97.26% at 1x (600 eps/rule) on 3-Event XOR 8-Rule (and 99.70% at 2x),
we probe two harder scaling regimes on fresh blind seeds 11001..11005 (800-trial eval):
  1. 4-Event XOR 8-Rule Simultaneous Binding (H=38, r_rank=4, 16 parity combinations/rule, 4.5x distractors)
     at 1x (600/rule), 2x (1,200/rule), and 4x (2,400/rule) for v3.3 vs gru_cols (4-pass replay, 16x).
  2. 3-Event XOR 16-Rule Simultaneous Binding (H=64, 16 concurrent rules in 128D, 4.5x distractors)
     at 1x (600/rule) and 2x (1,200/rule) for v3.3.
"""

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
from dendritic_learning.stats_utils import summarize_exact_t
from cleanup_step4b_800eval_and_replay_arm import ReplayRoutedGRUHypercolumns


def make_hard_bank(n_rules=8, n_cues=4, d_in=128, seed=11001):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    Q = torch.tensor(Q, dtype=torch.float32)
    rules = []
    # Partition cues orthogonally; share distractor pool cleanly from remaining orthogonal dims
    c_end = n_rules * n_cues
    d_pool = Q[:, c_end:].T.contiguous()  # [d_in - c_end, d_in]
    for r in range(n_rules):
        cue_dirs = Q[:, r * n_cues : (r + 1) * n_cues].T.contiguous()
        # 4 distinct distractor directions per rule from remaining pool
        n_d = min(4, d_pool.shape[0])
        idxs = [(r * 3 + k) % d_pool.shape[0] for k in range(n_d)]
        dist_dirs = d_pool[idxs]
        rules.append({"cue_dirs": cue_dirs, "dist_dirs": dist_dirs, "n_cues": n_cues, "inv": int(r % 2)})
    return rules


def gen_hard_ep(rules, d_in=128, distractor_amp=2.65, min_gap=3, max_gap=5):
    r = rules[int(torch.randint(0, len(rules), (1,)).item())]
    nc = r["n_cues"]
    bits = torch.randint(0, 2, (nc,))
    tgt = int((bits.sum().item() + r["inv"]) % 2)
    gaps = [int(torch.randint(min_gap, max_gap + 1, (1,)).item()) for _ in range(nc)]
    T = nc + sum(gaps) + 3
    seq = torch.zeros(T, 1, d_in, dtype=torch.float32)
    t = 1
    cue_amp = 2.60
    for i in range(nc):
        sgn = 1.0 if int(bits[i].item()) == 1 else -1.0
        seq[t, 0] = sgn * cue_amp * r["cue_dirs"][i]
        g = gaps[i]
        if g >= 2:
            tdist = t + 1 + int(torch.randint(0, g - 1, (1,)).item())
            di = int(torch.randint(0, r["dist_dirs"].shape[0], (1,)).item())
            ds = 1.0 if float(torch.rand(1).item()) < 0.5 else -1.0
            seq[tdist, 0] = ds * (distractor_amp * cue_amp) * r["dist_dirs"][di]
        t += 1 + g
    return seq, torch.tensor([tgt], dtype=torch.long), t - 1


def worker_v33_hard(args):
    task_name, n_rules, n_cues, H, max_mult, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_hard_bank(n_rules=n_rules, n_cues=n_cues, d_in=128, seed=seed)
    m = CorticalHypercolumnNetworkV3(
        M=1, d_in=128, n_hyper=H, r_rank=n_cues,
        use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
    )
    cps = [1, 2, 4] if max_mult >= 4 else [1, 2]
    res = {}
    prev = 0
    for mult in cps:
        tot = n_rules * 600 * mult
        for _ in range(tot - prev):
            seq, tgt, td = gen_hard_ep(rules, d_in=128, distractor_amp=2.65)
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        prev = tot
        ev = [run_episode_v3_cpp(m, *gen_hard_ep(rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(800)]
        res[f"{mult}x"] = round(100.0 * sum(ev) / len(ev), 2)
    return {"task": task_name, "seed": seed, "accs": res, "wall_s": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    seeds = list(range(11001, 11006))
    print("=" * 114, flush=True)
    print("v3.3 CEILING STRESS TEST: 4-EVENT XOR 8-RULE & 3-EVENT XOR 16-RULE (n=5 BLIND 11001..11005, 800-TRIAL)", flush=True)
    print("=" * 114, flush=True)

    jobs = (
        [("4event_xor_8rule_H38", 8, 4, 38, 4, s) for s in seeds]
        + [("3event_xor_16rule_H64", 16, 3, 64, 2, s) for s in seeds]
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(worker_v33_hard, jobs))

    summary = {}
    for tname, mults in [("4event_xor_8rule_H38", ["1x", "2x", "4x"]), ("3event_xor_16rule_H64", ["1x", "2x"])]:
        rr = sorted([r for r in rows if r["task"] == tname], key=lambda x: x["seed"])
        summary[tname] = {}
        print(f"\n  [{tname}]", flush=True)
        for mk in mults:
            st = summarize_exact_t([r["accs"][mk] for r in rr])
            summary[tname][mk] = st
            print(f"    {mk}: {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']})", flush=True)

    out = {"model": "v3.3 (v3.2 minus SST)", "blind_seeds": seeds, "summary": summary, "elapsed_s": round(time.time() - t0, 1)}
    out_p = ROOT / "results" / "v33_ceiling_stress_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved ceiling stress test in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
