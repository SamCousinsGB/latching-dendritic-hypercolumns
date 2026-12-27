"""
Stage 2 P6 (v3.1 Clean Blind Seeds 7001..7003) - 24-Core i9-13900K Full-Concurrency Edition (~5-7 min total!).

Runs ALL 15 independent jobs SIMULTANEOUSLY across the i9-13900K's 24 cores / 32 threads:
  - 3 workers: v3.1 (H=32, M=2) x 1,000 unbroken days (Seeds 7001, 7002, 7003) with 50-ep vectorized encoder chunks
  - 12 workers: 4 frozen-encoder baselines (GRU+CBP, GRU+S&P, Plain GRU, PPO-GRU) x 3 seeds over 100 days
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from s2_p6_frozen_encoder_bci_drift import ChronicBCIDriftEnvironment, run_gru_bci_days
from s2_p4a_scaling_probe import summarize


@torch.no_grad()
def sample_chunk_batched(env, n_eps, M, manifold_id, min_gap=3, max_gap=6, emg_amp=3.15, iti_len=3):
    mf = env.get_day_manifold(manifold_id)
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g0 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g1 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())
    t0 = g_pre
    t1 = t0 + 1 + g0
    t2 = t1 + 1 + g1
    t_dec = t2 + g_post
    T_total = t_dec + 1 + iti_len

    Btot = n_eps * M
    ctx = torch.randint(0, 2, (Btot,)) * 2.0 - 1.0
    eva = torch.randint(0, 2, (Btot,)) * 2.0 - 1.0
    evb = torch.randint(0, 2, (Btot,)) * 2.0 - 1.0
    parity = (ctx * eva * evb) > 0
    target = (~parity if mf["invert"] else parity).long().view(n_eps, M)

    noise_std = 0.22 * math.sqrt(12.0 / env.d_raw)
    raw = noise_std * torch.randn(T_total, Btot, env.d_raw)
    raw[t0] += ctx.unsqueeze(-1) * mf["v_ctx"].unsqueeze(0) * 1.45 + 0.14 * (torch.randn(Btot, 4) @ mf["U_ctx"].T)
    raw[t1] += eva.unsqueeze(-1) * mf["v_eva"].unsqueeze(0) * 1.45 + 0.14 * (torch.randn(Btot, 4) @ mf["U_eva"].T)
    raw[t2] += evb.unsqueeze(-1) * mf["v_evb"].unsqueeze(0) * 1.45 + 0.14 * (torch.randn(Btot, 4) @ mf["U_evb"].T)

    emg_times = []
    if t0 > 1:
        emg_times.append(int(torch.randint(0, t0, (1,)).item()))
    for a, b in [(t0 + 1, t1), (t1 + 1, t2)]:
        if b > a:
            emg_times.append(int(torch.randint(a, b, (1,)).item()))
    for td in emg_times:
        ds = torch.randint(0, 2, (Btot,)) * 2.0 - 1.0
        di = torch.randint(0, 4, (Btot,))
        raw[td] += ds.unsqueeze(-1) * mf["V_emg"][:, di].T * emg_amp

    raw = raw * mf["alive"].view(1, 1, env.d_raw)
    lat = env.encoder(raw).view(T_total, n_eps, M, env.d_lat).permute(1, 0, 2, 3).contiguous()
    return lat, target, t_dec


def eval_v3_day_fast(model, env, mf_id, M, n_eval=16, n_threads=2):
    lat, tgt, t_dec = sample_chunk_batched(env, n_eval, M, mf_id)
    ev = [run_episode_v3_cpp(model, lat[i], tgt[i], t_dec, train=False, n_threads=n_threads)[0] for i in range(n_eval)]
    return 100.0 * sum(ev) / len(ev)


def worker_v31_bci_1000days(seed):
    torch.set_num_threads(2)
    n_days, eps_per_day, H, M = 1000, 600, 32, 2
    chunk = 50
    torch.manual_seed(seed)
    env = ChronicBCIDriftEnvironment(d_raw=64, d_lat=48, seed=seed)
    sched = env.build_schedule(n_days=n_days, n_anchors=4, revisit_period=50)
    m = CorticalHypercolumnNetworkV3(M=M, d_in=48, n_hyper=H, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)

    t0 = time.time()
    logs = []
    for item in sched:
        mf_id = item["manifold_id"]
        hist = []
        g50 = 50.0
        ep_done = 0
        for _ in range(eps_per_day // chunk):
            lat, tgt, t_dec = sample_chunk_batched(env, chunk, M, mf_id)
            for ci in range(chunk):
                acc, _ = run_episode_v3_cpp(m, lat[ci], tgt[ci], t_dec, train=True, sleep_interval=20, n_threads=2)
                hist.append(acc)
                ep_done += 1
                if ep_done == 50:
                    g50 = eval_v3_day_fast(m, env, mf_id, M, n_eval=10, n_threads=2)
        end_acc = eval_v3_day_fast(m, env, mf_id, M, n_eval=20, n_threads=2)
        logs.append({
            "day": item["day"], "is_revisit": item["is_revisit"],
            "auc": round(100.0 * sum(hist) / len(hist), 2),
            "g50": round(g50, 2), "end_acc": round(end_acc, 2),
        })
        if (item["day"] + 1) % 250 == 0:
            rec = logs[-250:]
            print(
                f"  [v3.1 BCI seed {seed} | Day {item['day']+1:4d}/{n_days}] "
                f"last250 end_acc={sum(x['end_acc'] for x in rec)/len(rec):5.1f}% | "
                f"auc={sum(x['auc'] for x in rec)/len(rec):5.1f}% ({time.time()-t0:.0f}s)",
                flush=True,
            )

    q = n_days // 4
    q1 = sum(x["end_acc"] for x in logs[:q]) / q
    q4 = sum(x["end_acc"] for x in logs[-q:]) / q
    nov_q4 = [x["end_acc"] for x in logs[-q:] if not x["is_revisit"]]
    revs = [x for x in logs if x["is_revisit"]]
    novs = [x for x in logs if (not x["is_revisit"]) and x["day"] >= 50]
    rev_g50 = sum(x["g50"] for x in revs) / max(1, len(revs))
    nov_g50 = sum(x["g50"] for x in novs) / max(1, len(novs))
    return ("v31", seed, {
        "seed": seed, "n_days": n_days, "H": H, "M": M, "params": m.count_active_forward_params(),
        "write_sparsity_pct": round(100.0 * (1.0 - 1.0 / H), 2),
        "unrouted_episodes": int(m.unrouted_episodes.sum().item()),
        "q1_end_acc": round(q1, 2), "q4_end_acc": round(q4, 2),
        "novel_q4_end_acc": round(sum(nov_q4) / max(1, len(nov_q4)), 2),
        "revisit_g50": round(rev_g50, 2), "novel_g50": round(nov_g50, 2),
        "revisit_g50_savings": round(rev_g50 - nov_g50, 2),
        "day_bins_end_acc": [round(sum(x["end_acc"] for x in logs[i:i+100]) / 100.0, 2) for i in range(0, n_days, 100)],
        "elapsed_s": round(time.time() - t0, 1),
    })


def worker_single_baseline(args):
    label, mode, lr, seed = args
    torch.set_num_threads(2)
    r = run_gru_bci_days(mode, seed, n_days=100, eps_per_day=600, lr=lr)
    return ("base", label, r)


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v31.json").read_text(encoding="utf-8"))
    blind_seeds = proto["seed_partition"]["stage2_v31_clean_blind"][:3]  # 7001, 7002, 7003
    out_path = ROOT / "results" / "s2_p6_v31_bci_drift_blind7001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116, flush=True)
    print(f"STAGE 2 P6 (v3.1 24-CORE i9-13900K FULL CONCURRENCY: 15 WORKERS) | SEEDS {blind_seeds}", flush=True)
    print("=" * 116, flush=True)

    t_all = time.time()
    res = {"version": "v3.1", "blind_seeds": blind_seeds, "v31_1000days": [], "baselines_100days": {}}
    base_raw = {k: [] for k in ["frozen_enc_gru_cbp_ce", "frozen_enc_gru_sp_ce", "frozen_enc_gru_plain_ce", "frozen_enc_ppo_gru_rl"]}

    # Launch ALL 3 v3.1 1,000-day seeds AND ALL 12 (baseline x seed) runs AT THE EXACT SAME TIME on 15 cores!
    with concurrent.futures.ProcessPoolExecutor(max_workers=15) as ex:
        futs = [ex.submit(worker_v31_bci_1000days, s) for s in blind_seeds]
        for label, mode, lr in [
            ("frozen_enc_gru_cbp_ce", "cbp", 1e-2),
            ("frozen_enc_gru_sp_ce", "sp", 8e-3),
            ("frozen_enc_gru_plain_ce", "plain", 8e-3),
            ("frozen_enc_ppo_gru_rl", "ppo", 3e-3),
        ]:
            for s in blind_seeds:
                futs.append(ex.submit(worker_single_baseline, (label, mode, lr, s)))

        for fut in concurrent.futures.as_completed(futs):
            kind, key, payload = fut.result()
            if kind == "v31":
                res["v31_1000days"].append(payload)
                print(
                    f"==> [v3.1 H=32 1,000-Day BCI | seed {payload['seed']}] Q1->Q4={payload['q1_end_acc']:5.1f}%->{payload['q4_end_acc']:5.1f}% "
                    f"(Novel Q4={payload['novel_q4_end_acc']:5.1f}%) | Revisit@ep50={payload['revisit_g50']:5.1f}% vs Novel={payload['novel_g50']:5.1f}% "
                    f"(Savings={payload['revisit_g50_savings']:+5.1f}%) ({payload['elapsed_s']:.0f}s)",
                    flush=True,
                )
            else:
                base_raw[key].append(payload)
                if len(base_raw[key]) == len(blind_seeds):
                    runs = sorted(base_raw[key], key=lambda x: x["seed"])
                    res["baselines_100days"][key] = {
                        "q1": summarize([x["q1_end_acc"] for x in runs]),
                        "q4": summarize([x["q4_end_acc"] for x in runs]),
                        "raw": runs,
                    }
                    b = res["baselines_100days"][key]
                    print(
                        f"==> [{key:24s} | 100-Day BCI, n=3] Q1={b['q1']['mean']:5.1f}% -> "
                        f"Q4={b['q4']['mean']:5.1f}% (+/-{b['q4']['std']:4.1f}%)",
                        flush=True,
                    )
            out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["v31_1000days"] = sorted(res["v31_1000days"], key=lambda x: x["seed"])
    res["v31_1000days_summary"] = {
        "q1_end_acc": summarize([x["q1_end_acc"] for x in res["v31_1000days"]]),
        "q4_end_acc": summarize([x["q4_end_acc"] for x in res["v31_1000days"]]),
        "novel_q4_end_acc": summarize([x["novel_q4_end_acc"] for x in res["v31_1000days"]]),
        "revisit_g50_savings": summarize([x["revisit_g50_savings"] for x in res["v31_1000days"]]),
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 P6 v3.1 BCI drift results in {time.time()-t_all:.1f}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
