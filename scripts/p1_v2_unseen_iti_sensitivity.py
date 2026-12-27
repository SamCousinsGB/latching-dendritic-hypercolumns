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
    make_random_subspaces,
)
from p0_final_5seed_baselines import generate_unseen_structure_episode, mean_std


def eval_v2_stream(model, subs, ep_fn, num_episodes=100):
    accs = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(model.M, subs)
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=False)
            if is_dec:
                accs.append((model.last_act == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def eval_v2_random_iti(model, subs, num_episodes=100):
    accs = []
    for _ in range(num_episodes):
        iti = int(torch.randint(2, 9, (1,)).item())
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(
            model.M, subs, 48, 3, 6, distractor_amp=2.65, iti_len=iti
        )
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=False)
            if is_dec:
                accs.append((model.last_act == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def train_v2(subs, seed=2026, hp_overrides=None, num_episodes=1500):
    torch.manual_seed(seed)
    model = HierarchicalDendriticCircuit(M=48, d_in=48, mode="full", hp_overrides=hp_overrides, device="cpu")
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs, 48, 3, 6, distractor_amp=2.65)
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(seq[t_idx], neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                model.apply_dopamine(target, sleep_interval=20)
    return model


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    out_path = Path("results/p1_v2_unseen_iti_sensitivity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        res = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        res = {"unseen_and_iti": [], "unseen_summary": {}, "hp_sensitivity": []}
    done_unseen = {r["seed"] for r in res["unseen_and_iti"]}
    done_hp = {r["label"] for r in res["hp_sensitivity"]}

    # ==========================================================================
    # PART A: UNSEEN SEQUENCE STRUCTURES + VARIABLE ITI LENGTHS (5 SEEDS!)
    # ==========================================================================
    print("=" * 124)
    print("P1-A: ZERO-SHOT UNSEEN SEQUENCE STRUCTURES & VARIABLE ITI LENGTHS FOR v2 (5 SEEDS: 2026..2030)")
    print("=" * 124)
    seeds_a = [2026, 2027, 2028, 2029, 2030]
    for s in seeds_a:
        if s in done_unseen:
            row = next(r for r in res["unseen_and_iti"] if r["seed"] == s)
            print(
                f"  [cached] Seed {s} | 1x:{row['std_1x']:5.1f}% | Perm6:{row['perm_6orders']:5.1f}% | "
                f"Storm5:{row['storm_5x']:5.1f}% | Storm10:{row['storm_10x']:5.1f}% | "
                f"ITI(1/2/5/10/Rnd): {row['iti_1']:4.1f}/{row['iti_2']:4.1f}/{row['iti_5']:4.1f}/{row['iti_10']:4.1f}/{row['iti_rand_2_8']:4.1f}%",
                flush=True,
            )
            continue
        t0 = time.time()
        subs = make_random_subspaces(48, "cpu", seed=s)
        model = train_v2(subs, seed=s, num_episodes=1500)

        row = {
            "seed": s,
            "std_1x": eval_v2_stream(model, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65, iti_len=3)),
            "perm_6orders": eval_v2_stream(model, subs, lambda M, sub: generate_unseen_structure_episode(M, sub, 48, 3, 6, permute_cues=True)),
            "storm_5x": eval_v2_stream(model, subs, lambda M, sub: generate_unseen_structure_episode(M, sub, 48, 3, 6, storm_distractors=5)),
            "storm_10x": eval_v2_stream(model, subs, lambda M, sub: generate_unseen_structure_episode(M, sub, 48, 3, 6, storm_distractors=10)),
            "iti_1": eval_v2_stream(model, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65, iti_len=1)),
            "iti_2": eval_v2_stream(model, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65, iti_len=2)),
            "iti_5": eval_v2_stream(model, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65, iti_len=5)),
            "iti_10": eval_v2_stream(model, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65, iti_len=10)),
            "iti_rand_2_8": eval_v2_random_iti(model, subs),
            "elapsed_s": time.time() - t0,
        }
        res["unseen_and_iti"].append(row)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  Seed {s} | 1x:{row['std_1x']:5.1f}% | Perm6:{row['perm_6orders']:5.1f}% | "
            f"Storm5:{row['storm_5x']:5.1f}% | Storm10:{row['storm_10x']:5.1f}% | "
            f"ITI(1/2/5/10/Rnd): {row['iti_1']:4.1f}/{row['iti_2']:4.1f}/{row['iti_5']:4.1f}/{row['iti_10']:4.1f}/{row['iti_rand_2_8']:4.1f}% | {row['elapsed_s']:5.1f}s",
            flush=True,
        )

    print("\n  5-SEED UNSEEN STRUCTURES & VARIABLE ITI SUMMARY:")
    for k in ["std_1x", "perm_6orders", "storm_5x", "storm_10x", "iti_1", "iti_2", "iti_5", "iti_10", "iti_rand_2_8"]:
        mu, sd = mean_std([r[k] for r in res["unseen_and_iti"]])
        res["unseen_summary"][k] = {"mean": mu, "std": sd}
        print(f"    {k:15s}: {mu:5.2f}% +/- {sd:4.2f}%", flush=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # ==========================================================================
    # PART B: HYPERPARAMETER SENSITIVITY SWEEP (+/- 25% ON 6 CORE PARAMS, 2 SEEDS)
    # ==========================================================================
    print("\n" + "=" * 124)
    print("P1-B: HYPERPARAMETER SENSITIVITY SWEEP (+/- 25% PERTURBATIONS ON 6 CORE PARAMS, 2 SEEDS)")
    print("=" * 124)
    hp_tests = [
        ("apical_gain -25% (1.88)", {"apical_gain": 1.875}),
        ("apical_gain +25% (3.13)", {"apical_gain": 3.125}),
        ("e_decay -25% tau (0.85)", {"e_decay": 0.85}),
        ("e_decay +25% tau (0.94)", {"e_decay": 0.94}),
        ("self_shunt -25% (0.26)", {"self_shunt_alpha": 0.2625}),
        ("self_shunt +25% (0.44)", {"self_shunt_alpha": 0.4375}),
        ("hab_thresh -20% (2.10)", {"hab_volley_thresh": 2.10}),
        ("hab_thresh +20% (3.10)", {"hab_volley_thresh": 3.10}),
        ("sahp_k -25% (0.019)", {"sahp_k": 0.01875}),
        ("sahp_k +25% (0.031)", {"sahp_k": 0.03125}),
        ("theta_lr -25% (0.00019)", {"theta_step_lr": 0.0001875}),
        ("theta_lr +25% (0.00031)", {"theta_step_lr": 0.0003125}),
    ]
    hp_seeds = [2026, 2027]
    for lbl, ov in hp_tests:
        if lbl in done_hp:
            entry = next(r for r in res["hp_sensitivity"] if r["label"] == lbl)
            print(f"  [cached] {lbl:28s} | 1x: {entry['1x_mean']:5.1f}% +/- {entry['1x_std']:3.1f}% | 16x: {entry['16x_mean']:5.1f}% +/- {entry['16x_std']:3.1f}%", flush=True)
            continue
        t0 = time.time()
        a1s, a16s = [], []
        for s in hp_seeds:
            subs = make_random_subspaces(48, "cpu", seed=s)
            m = train_v2(subs, seed=s, hp_overrides=ov, num_episodes=1500)
            a1s.append(eval_v2_stream(m, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65)))
            a16s.append(eval_v2_stream(m, subs, lambda M, sub: generate_streaming_episode(M, sub, 48, 50, 70, distractor_amp=2.65)))
        m1, sd1 = mean_std(a1s)
        m16, sd16 = mean_std(a16s)
        entry = {"label": lbl, "override": ov, "1x_mean": m1, "1x_std": sd1, "16x_mean": m16, "16x_std": sd16, "seeds": list(zip(hp_seeds, a1s, a16s)), "elapsed_s": time.time() - t0}
        res["hp_sensitivity"].append(entry)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"  {lbl:28s} | 1x: {m1:5.1f}% +/- {sd1:3.1f}% | 16x: {m16:5.1f}% +/- {sd16:3.1f}% | {entry['elapsed_s']:5.1f}s", flush=True)

    print(f"\nSaved P1 robustness & sensitivity results to {out_path}")


if __name__ == "__main__":
    main()
