"""
Bulletproofing Step 4b:
  1. Unified 800-trial test protocol (100 trials/rule) for v3.2 H=38 learning curve up to 1,200 eps/rule
     (9,600 total eps) across all 10 blind seeds (10001..10010), showing exact 1x (600/rule) and 2x (1,200/rule) plateau.
  2. Within-Column Multi-Epoch Replay Arm for Routed GRU Columns (clearly labeled: 4 gradient passes over each
     column's own recent episodes - replay within a column, which v3.2 does NOT use) at 1x, 4x, 16x, and 48x
     for BOTH 1-bit RL (4-epoch PPO/REINFORCE) and CE (4 passes/batch), evaluated on the EXACT same 800-trial test set!
  3. Also re-evaluates no-replay gru_cols (1x, 4x, 16x, 48x) and linear_cols_H38 on the unified 800-trial test set
     so every 8-Rule paper table number shares the exact same 800-trial evaluation protocol.
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_step2_simple_baselines import SubspaceLinearColumns
from cleanup_step4_budget_sweep import FastRoutedGRUHypercolumns


class ReplayRoutedGRUHypercolumns(FastRoutedGRUHypercolumns):
    """Same routed GRU columns, but allows `n_passes` gradient passes over each column's own batch (within-column replay)."""
    def __init__(self, *args, n_passes=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_passes = int(n_passes)

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        B = len(buf)
        T_max = max(item[0].shape[0] for item in buf)
        S = torch.zeros(T_max, B, self.d_in, dtype=torch.float32)
        t_decs = torch.zeros(B, dtype=torch.long)
        tgts = torch.zeros(B, dtype=torch.long)
        for bi, (sq, td, y) in enumerate(buf):
            S[: sq.shape[0], bi] = sq
            t_decs[bi] = td
            tgts[bi] = y

        col.train()
        if self.signal == "ce":
            for _ in range(self.n_passes):
                opt.zero_grad(set_to_none=True)
                lg, _ = col.forward_at_tdec(S, t_decs)
                F.cross_entropy(lg, tgts).backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), 5.0)
                opt.step()
        else:
            # PPO with n_passes=4 gradient epochs on the column's own batch
            with torch.no_grad():
                lg0, val0 = col.forward_at_tdec(S, t_decs)
                d0 = torch.distributions.Categorical(logits=lg0)
                act = d0.sample()
                lp0 = d0.log_prob(act)
                rew = (act == tgts).float() * 2.0 - 1.0
            if B >= 16:
                adv = rew - val0
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, val = col.forward_at_tdec(S, t_decs)
                    d = torch.distributions.Categorical(logits=lg)
                    ratio = torch.exp(d.log_prob(act) - lp0)
                    loss = (
                        -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                        + 0.5 * F.mse_loss(val, rew)
                        - 0.02 * d.entropy().mean()
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 0.5)
                    opt.step()
            else:
                adv = rew - float(self.r_bar[h_a])
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, _ = col.forward_at_tdec(S, t_decs)
                    d = torch.distributions.Categorical(logits=lg)
                    ratio = torch.exp(d.log_prob(act) - lp0)
                    loss = (-torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv) - 0.02 * d.entropy()).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 3.0)
                    opt.step()
                self.r_bar[h_a] = 0.96 * self.r_bar[h_a] + 0.04 * float(rew.mean().item())


def worker_v32_curve_800(seed):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=38, use_1step_wta=True, graded_readout_gain=0.80)
    ms = [400, 800, 1200, 1600, 2400, 3200, 4000, 4800, 7200, 9600]
    curve = {}
    for ep in range(1, 9601):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        if ep in ms:
            # Exact unified 800-trial test set (100 trials/rule)
            ev = [run_episode_v3_cpp(m, *generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(800)]
            curve[ep] = round(100.0 * sum(ev) / len(ev), 2)
    return seed, curve


def worker_size_ctrl_800(args):
    variant, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    if variant == "v32_H1_28K":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True, graded_readout_gain=0.80)
        params = m.count_active_forward_params()
        clf = None
    elif variant == "v32_H1_wide_1M":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=128, n_hyper=1, d_pyr_per_h=128, units_per_col=220, use_1step_wta=True, graded_readout_gain=0.80)
        params = m.count_active_forward_params()
        clf = None
    elif variant == "linear_cols_H38":
        clf = SubspaceLinearColumns(128, n_hyper=38, r_rank=3, lr=0.25, wd=0.002, seed=seed)
        params = 38 * (128 + 1 + 3 * 128)
        m = None
    for _ in range(4800):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        if m is not None:
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        else:
            clf.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
    cs = []
    for _ in range(800):
        es, et, ed = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        if m is not None:
            cs.append(run_episode_v3_cpp(m, es, et, ed, train=False, n_threads=1)[0])
        else:
            cs.append(clf.run_episode(es[:, 0], int(et[0].item()), ed, train=False))
    return {"tag": variant, "mult": 1, "signal": "ctrl", "n_passes": 1, "seed": seed, "params": params, "acc": round(100.0 * sum(cs) / len(cs), 2), "wall_s": round(time.time() - t0, 1)}


def worker_gru_replay_800(args):
    tag, mult, signal, d_hid, lr, col_batch, n_passes, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    total_eps = 4800 * mult
    m = ReplayRoutedGRUHypercolumns(
        128, n_hyper=38, d_hid=d_hid, lr=lr, signal=signal, col_batch=col_batch, n_passes=n_passes, seed=seed
    )
    m.train_stream_batched(rules, total_eps)
    acc = m.eval_stream(rules, n_eval=800)  # Unified 800-trial test protocol!
    return {"tag": tag, "mult": mult, "signal": signal, "n_passes": n_passes, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    blind_seeds = list(range(10001, 10011))
    s4 = json.loads((ROOT / "results" / "cleanup_step4_budget_sweep_blind10001.json").read_text(encoding="utf-8"))
    print("=" * 116, flush=True)
    print("STEP 4b: UNIFIED 800-TRIAL EVAL (v3.2 UP TO 1,200 EPS/RULE + SIZE CONTROLS + GRU 4-PASS WITHIN-COLUMN REPLAY)", flush=True)
    print("=" * 116, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        # 1. v3.2 H=38 exact learning curve up to 1,200 eps/rule (9,600 total eps) with 800-trial test sets!
        v3_rows = list(ex.map(worker_v32_curve_800, blind_seeds))
        v3_rows.sort(key=lambda x: x[0])
        v3_ms = sorted(v3_rows[0][1].keys())
        v3_curve = {ep: summarize_exact_t([r[1][ep] for r in v3_rows]) for ep in v3_ms}
        print("\n--- v3.2 H=38 UNIFIED 800-TRIAL LEARNING CURVE UP TO 1,200 EPS/RULE (n=10 blind 10001..10010) ---", flush=True)
        for ep in v3_ms:
            st = v3_curve[ep]
            print(f"  Total={ep:5d} eps ({ep//8:4d} eps/rule): {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']})", flush=True)

        # 2. Size controls + Routed GRU Columns (standard online + 4-pass WITHIN-COLUMN REPLAY) on unified 800-trial eval!
        ctrl_jobs = [(v, s) for v in ["v32_H1_wide_1M", "v32_H1_28K", "linear_cols_H38"] for s in blind_seeds]
        gru_jobs = []
        for mult in [48, 16, 4, 1]:
            for sig in ["1bit_rl", "ce"]:
                cfg = s4["budget_sweep"][sig][f"{mult}x"]
                for s in blind_seeds:
                    gru_jobs.append((f"{sig}_replay4_{mult}x", mult, sig, cfg["tuned_h"], cfg["tuned_lr"], cfg["col_batch"], 4, s))
        for mult in [48, 16, 4, 1]:
            for sig in ["1bit_rl", "ce"]:
                cfg = s4["budget_sweep"][sig][f"{mult}x"]
                np_no = 2 if (sig == "1bit_rl" and cfg["col_batch"] >= 16) else 1
                for s in blind_seeds:
                    gru_jobs.append((f"{sig}_noreplay_{mult}x", mult, sig, cfg["tuned_h"], cfg["tuned_lr"], cfg["col_batch"], np_no, s))

        ckpt = ROOT / "results" / "ckpt_step4b_800eval.jsonl"
        rows = []
        done_keys = set()
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rows.append(rec)
                    done_keys.add((rec["tag"], rec["seed"]))
        rem_ctrl = [j for j in ctrl_jobs if (j[0], j[1]) not in done_keys]
        rem_gru = [j for j in gru_jobs if (j[0], j[7]) not in done_keys]
        total_jobs = len(ctrl_jobs) + len(gru_jobs)
        print(f"\n--- UNIFIED 800-TRIAL EVALUATION ({len(rem_ctrl)+len(rem_gru)}/{total_jobs} remaining) ---", flush=True)
        futs = [ex.submit(worker_size_ctrl_800, j) for j in rem_ctrl] + [ex.submit(worker_gru_replay_800, j) for j in rem_gru]
        done = len(done_keys)
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            with ckpt.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            done += 1
            if done % 10 == 0 or done == total_jobs:
                print(f"  [800-Eval {done:3d}/{total_jobs}] {time.time()-t0:6.1f}s | latest={r['tag']} s={r['seed']} acc={r['acc']}%", flush=True)

    v32_1x_arr = [r[1][4800] for r in v3_rows]
    target_1x = v3_curve[4800]["mean"]
    print(f"\n--- SUMMARY ON UNIFIED 800-TRIAL PROTOCOL (v3.2 1x = {target_1x:.2f}%, 2x = {v3_curve[9600]['mean']:.2f}%) ---", flush=True)

    # Size controls on 800-trial test set + Holm-Bonferroni paired tests vs v3.2 H=38 1x
    ctrl_summary = {}
    ctrl_tests = {}
    for v in ["v32_H1_wide_1M", "v32_H1_28K", "linear_cols_H38"]:
        rr = sorted([r for r in rows if r["tag"] == v], key=lambda x: x["seed"])
        arr = [r["acc"] for r in rr]
        ctrl_summary[v] = {"params": rr[0].get("params", 0), "acc": summarize_exact_t(arr), "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rr])), 1)}
        ctrl_tests[v] = paired_tests(v32_1x_arr, arr)
    ht_c = holm_bonferroni({k: v["p_paired_t"] for k, v in ctrl_tests.items()})
    hs_c = holm_bonferroni({k: v["p_signflip"] for k, v in ctrl_tests.items()})
    for k in ctrl_tests:
        ctrl_tests[k]["p_t_holm"] = ht_c[k]
        ctrl_tests[k]["p_sf_holm"] = hs_c[k]
    for v, st_d in ctrl_summary.items():
        st = st_d["acc"]
        pt = ctrl_tests[v]
        print(f"  [CTRL {v:16s}] Mean={st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']}) | diff={pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e} p_sf_holm={pt['p_sf_holm']:.4f}", flush=True)

    summary = {}
    gru_tests = {}
    for arm in ["noreplay", "replay4"]:
        summary[arm] = {}
        for sig in ["1bit_rl", "ce"]:
            summary[arm][sig] = {}
            first_hit = "not reached (even at 48x)"
            for mult in [1, 4, 16, 48]:
                tg = f"{sig}_{arm}_{mult}x"
                rr = sorted([r for r in rows if r["tag"] == tg], key=lambda x: x["seed"])
                arr = [r["acc"] for r in rr]
                st = summarize_exact_t(arr)
                summary[arm][sig][f"{mult}x"] = st
                gru_tests[tg] = paired_tests(v32_1x_arr, arr)
                if first_hit.startswith("not") and st["mean"] >= target_1x:
                    first_hit = f"{mult}x ({600*mult:,d} eps/rule)"
            summary[arm][sig]["smallest_budget_reaching_v32_1x"] = first_hit

    ht_g = holm_bonferroni({k: v["p_paired_t"] for k, v in gru_tests.items()})
    hs_g = holm_bonferroni({k: v["p_signflip"] for k, v in gru_tests.items()})
    for k in gru_tests:
        gru_tests[k]["p_t_holm"] = ht_g[k]
        gru_tests[k]["p_sf_holm"] = hs_g[k]
    for arm in ["noreplay", "replay4"]:
        for sig in ["1bit_rl", "ce"]:
            for mult in [1, 4, 16, 48]:
                tg = f"{sig}_{arm}_{mult}x"
                st = summary[arm][sig][f"{mult}x"]
                pt = gru_tests[tg]
                print(f"  [{tg:20s} | {600*mult:5d} eps/rule] Mean={st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']}) | vs v3.2 1x: {pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e} p_sf_holm={pt['p_sf_holm']:.4f}", flush=True)
            print(f"  ==> {arm} {sig}: smallest budget reaching v3.2 1x ({target_1x:.2f}%) = {summary[arm][sig]['smallest_budget_reaching_v32_1x']}\n", flush=True)

    out = {
        "eval_trials_per_seed": 800,
        "blind_seeds": blind_seeds,
        "v32_H38_curve_800eval": {str(k): v for k, v in v3_curve.items()},
        "size_controls_800eval": ctrl_summary,
        "size_controls_paired_vs_v32_1x": ctrl_tests,
        "gru_cols_800eval": summary,
        "gru_cols_paired_vs_v32_1x": gru_tests,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "cleanup_step4b_800eval_replay_blind10001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Step 4b unified 800-trial results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
