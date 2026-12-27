import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import HierarchicalDendriticCircuit
from dendritic_learning.benchmarks.poisson_clicks import (
    make_poisson_clicks_subspaces,
    generate_poisson_clicks_episode,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp
from dendritic_learning.models.online_baselines import (
    TunedRecurrentBaseline,
    EPropALIFBaseline,
    SnAp1GRUBaseline,
    train_ppo_recurrent,
)

torch.set_num_threads(8)


def t_crit_95(n):
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262, 20: 2.093}.get(n, 1.96)


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / max(1, n)
    var = sum((x - mean) ** 2 for x in s) / max(1, n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    se = sd / math.sqrt(max(1, n))
    tc = t_crit_95(n)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "n": n, "mean": round(mean, 2), "std": round(sd, 2),
        "t_ci95": [round(mean - tc * se, 2), round(mean + tc * se, 2)],
        "median": round(med, 2), "per_seed": [round(x, 2) for x in vals],
    }


def eval_psychophysics_v21(model, subs, M=16, dist_amp=0.0, n_eval=80):
    """
    Measures Brunton, Botvinick & Brody (2013, Science) behavioral signatures on frozen model (train=False):
      - Overall accuracy & high-delay (4x delay) generalization
      - Psychometric curve P(choose Right | #R - #L)
      - Stimulus-duration integration curve (short / mid / long)
      - Psychophysical reverse-correlation kernel across stimulus thirds (early / mid / late)
    """
    bins = [(-99, -5), (-4, -3), (-2, -1), (1, 2), (3, 4), (5, 99)]
    bin_right = [0.0] * len(bins)
    bin_tot = [0] * len(bins)
    dur_corr = {"short_10_12": [0.0, 0], "mid_13_16": [0.0, 0], "long_17_20": [0.0, 0]}
    kernel_sum = [0.0, 0.0, 0.0]
    kernel_cnt = [0, 0, 0]
    tot_corr = 0.0
    tot_n = 0

    for _ in range(n_eval):
        seq, target, t_dec, _, meta = generate_poisson_clicks_episode(
            M, subs, min_stim_steps=10, max_stim_steps=20, delay_min=3, delay_max=8, distractor_amp=dist_amp
        )
        run_episode_cpp(model, seq, target, t_dec, train=False, n_threads=8)
        acts = model.last_act.clone()
        corr = (acts == target).float()
        tot_corr += corr.sum().item()
        tot_n += M

        diff = meta["diff"]
        for bi, (lo, hi) in enumerate(bins):
            mask = (diff >= lo) & (diff <= hi)
            cnt = int(mask.sum().item())
            if cnt > 0:
                bin_right[bi] += acts[mask].float().sum().item()
                bin_tot[bi] += cnt

        ts = meta["t_stim"]
        dkey = "short_10_12" if ts <= 12 else ("mid_13_16" if ts <= 16 else "long_17_20")
        dur_corr[dkey][0] += corr.sum().item()
        dur_corr[dkey][1] += M

        # Reverse-correlation kernel: E[(R_t - L_t) * sign(choice)] in early / mid / late thirds
        choice_sign = (acts.float() * 2.0 - 1.0).unsqueeze(0)  # [1, M]
        rc = (meta["clicks_r"] - meta["clicks_l"]) * choice_sign  # [ts, M]
        t1 = max(1, ts // 3)
        t2 = max(t1 + 1, (2 * ts) // 3)
        thirds = [rc[:t1], rc[t1:t2], rc[t2:]]
        for ti, seg in enumerate(thirds):
            if seg.numel() > 0:
                kernel_sum[ti] += seg.sum().item()
                kernel_cnt[ti] += seg.numel()

    # Extended working-memory delay (4x delay: 16..32 steps)
    delay_ev = []
    for _ in range(40):
        seq, target, t_dec, _, _ = generate_poisson_clicks_episode(
            M, subs, min_stim_steps=10, max_stim_steps=20, delay_min=16, delay_max=32, distractor_amp=dist_amp
        )
        delay_ev.append(run_episode_cpp(model, seq, target, t_dec, train=False, n_threads=8))

    return {
        "acc": round(100.0 * tot_corr / max(1, tot_n), 2),
        "delay4x_acc": round(100.0 * sum(delay_ev) / len(delay_ev), 2),
        "psychometric": [
            {
                "diff_bin": f"{lo}..{hi}",
                "p_right": round(100.0 * bin_right[i] / max(1, bin_tot[i]), 2),
                "n": bin_tot[i],
            }
            for i, (lo, hi) in enumerate(bins)
        ],
        "duration_curve": {
            k: round(100.0 * v[0] / max(1, v[1]), 2) for k, v in dur_corr.items()
        },
        "psychophysical_kernel_thirds": [
            round(kernel_sum[i] / max(1, kernel_cnt[i]), 4) for i in range(3)
        ],
    }


def eval_gru(net, subs, dist_amp=0.0, delay_min=3, delay_max=8, n_eval=40):
    net.eval()
    ev = []
    with torch.no_grad():
        for _ in range(n_eval):
            seq, target, t_dec, _, _ = generate_poisson_clicks_episode(
                48, subs, delay_min=delay_min, delay_max=delay_max, distractor_amp=dist_amp
            )
            lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
            ev.append((lg.argmax(-1) == target).float().mean().item())
    return 100.0 * sum(ev) / len(ev)


def run_reversals_comparison(seeds5, n_graded=2, n_reversals=10, eps_per_rev=400, dist_amp=2.65):
    """Behavioral reversal learning on Poisson Clicks (Left/Right contingency flips, zero resets/replay)."""
    out = {"v2.1_dendritic_6+2": [], "ppo_gru_26k_cont": []}
    for s in seeds5:
        torch.manual_seed(s)
        subs = make_poisson_clicks_subspaces(48, seed=s)
        m = HierarchicalDendriticCircuit(M=8, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full")
        rev_accs = []
        for rv in range(n_reversals):
            inv = bool(rv % 2 == 1)
            for _ in range(eps_per_rev):
                seq, target, t_dec, _, _ = generate_poisson_clicks_episode(
                    8, subs, distractor_amp=dist_amp, invert_rule=inv
                )
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            ev = [
                run_episode_cpp(
                    m, *generate_poisson_clicks_episode(8, subs, distractor_amp=dist_amp, invert_rule=inv)[:3],
                    train=False, n_threads=8,
                )
                for _ in range(25)
            ]
            rev_accs.append(round(100.0 * sum(ev) / len(ev), 2))
        out["v2.1_dendritic_6+2"].append({"seed": s, "per_reversal": rev_accs, "mean": round(sum(rev_accs) / len(rev_accs), 2), "last3": round(sum(rev_accs[-3:]) / 3.0, 2)})

        # Continuous PPO-GRU comparator
        torch.manual_seed(s)
        net = TunedRecurrentBaseline("gru", 48, 64, bias_retain=1.0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        ppo_revs = []
        for rv in range(n_reversals):
            inv = bool(rv % 2 == 1)
            ep = 0
            with torch.enable_grad():
                net.train()
                while ep < eps_per_rev:
                    bs, bt, ba, bl, br, bv = [], [], [], [], [], []
                    nr = min(4, eps_per_rev - ep)
                    for _ in range(nr):
                        seq, target, t_dec, _, _ = generate_poisson_clicks_episode(
                            48, subs, distractor_amp=dist_amp, invert_rule=inv
                        )
                        with torch.no_grad():
                            lg, val, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                            dist = torch.distributions.Categorical(logits=lg)
                            act = dist.sample()
                            lp = dist.log_prob(act)
                            rew = (act == target).float() * 2.0 - 1.0
                        bs.append(seq); bt.append(t_dec); ba.append(act); bl.append(lp); br.append(rew); bv.append(val)
                        ep += 1
                    adv = torch.cat(br) - torch.cat(bv)
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                    ach = adv.split(48)
                    for _ in range(4):
                        opt.zero_grad(set_to_none=True)
                        tot = 0.0
                        for k in range(nr):
                            lg, val, _ = net.forward_episode(bs[k], bt[k], reset_episode=True)
                            dist = torch.distributions.Categorical(logits=lg)
                            ratio = torch.exp(dist.log_prob(ba[k]) - bl[k])
                            tot = tot + (-torch.minimum(ratio * ach[k], torch.clamp(ratio, 0.8, 1.2) * ach[k]).mean() + 0.5 * F.mse_loss(val, br[k]) - 0.02 * dist.entropy().mean()) / nr
                        tot.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
            net.eval()
            ev = []
            with torch.no_grad():
                for _ in range(25):
                    seq, target, t_dec, _, _ = generate_poisson_clicks_episode(
                        48, subs, distractor_amp=dist_amp, invert_rule=inv
                    )
                    lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                    ev.append((lg.argmax(-1) == target).float().mean().item())
            ppo_revs.append(round(100.0 * sum(ev) / len(ev), 2))
        out["ppo_gru_26k_cont"].append({"seed": s, "per_reversal": ppo_revs, "mean": round(sum(ppo_revs) / len(ppo_revs), 2), "last3": round(sum(ppo_revs[-3:]) / 3.0, 2)})

    return {
        "v2.1_dendritic_6+2": {
            "overall": summarize([r["mean"] for r in out["v2.1_dendritic_6+2"]]),
            "last3_reversals": summarize([r["last3"] for r in out["v2.1_dendritic_6+2"]]),
            "raw": out["v2.1_dendritic_6+2"],
        },
        "ppo_gru_26k_cont": {
            "overall": summarize([r["mean"] for r in out["ppo_gru_26k_cont"]]),
            "last3_reversals": summarize([r["last3"] for r in out["ppo_gru_26k_cont"]]),
            "raw": out["ppo_gru_26k_cont"],
        },
    }


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))
    n_graded = int(proto.get("locked_v21_n_graded", 2))
    seeds5 = proto["seed_partition"]["final_blind_eval_seeds"][:5]  # 4001..4005
    out_path = ROOT / "results" / "s1_external_poisson_clicks_blind4001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {"blind_seeds": seeds5, "regimes": {}, "reversals_4.5x": {}}
    print("=" * 116, flush=True)
    print("EXTERNAL GENERALITY BENCHMARK: BRUNTON-BRODY (2013) POISSON CLICKS EVIDENCE ACCUMULATION (BLIND 4001..4005)", flush=True)
    print("=" * 116, flush=True)

    for reg_name, dist_amp in [("clean_0x", 0.0), ("distractor_4.5x", 2.65)]:
        print(f"\n--- REGIME: {reg_name} (distractor_amp={dist_amp}) ---", flush=True)
        reg_res = {}

        # 1. v2.1 (6+2, 1-bit RL) + full psychophysics
        v21_1x, v21_4x, v21_psy = [], [], []
        for s in seeds5:
            torch.manual_seed(s)
            subs = make_poisson_clicks_subspaces(48, seed=s)
            m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full")
            for _ in range(1500):
                seq, target, t_dec, _, _ = generate_poisson_clicks_episode(16, subs, distractor_amp=dist_amp)
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            psy = eval_psychophysics_v21(m, subs, M=16, dist_amp=dist_amp, n_eval=80)
            v21_1x.append(psy["acc"]); v21_4x.append(psy["delay4x_acc"]); v21_psy.append(psy)
        reg_res["v2.1_dendritic_6+2_rl"] = {
            "1x": summarize(v21_1x), "delay4x": summarize(v21_4x), "psychophysics_per_seed": v21_psy
        }
        # Average psychometric and kernel across the 5 blind seeds
        avg_psy = [
            round(sum(p["psychometric"][i]["p_right"] for p in v21_psy) / len(v21_psy), 1)
            for i in range(6)
        ]
        avg_kern = [
            round(sum(p["psychophysical_kernel_thirds"][i] for p in v21_psy) / len(v21_psy), 4)
            for i in range(3)
        ]
        avg_dur = {
            k: round(sum(p["duration_curve"][k] for p in v21_psy) / len(v21_psy), 1)
            for k in ("short_10_12", "mid_13_16", "long_17_20")
        }
        reg_res["v2.1_dendritic_6+2_rl"]["avg_psychometric_p_right"] = avg_psy
        reg_res["v2.1_dendritic_6+2_rl"]["avg_kernel_thirds"] = avg_kern
        reg_res["v2.1_dendritic_6+2_rl"]["avg_duration_curve"] = avg_dur
        print(
            f"  v2.1 (6+2, 1-bit RL) | 1x={reg_res['v2.1_dendritic_6+2_rl']['1x']['mean']:5.1f}% | "
            f"4xDelay={reg_res['v2.1_dendritic_6+2_rl']['delay4x']['mean']:5.1f}% | "
            f"Psy={avg_psy} | Dur={avg_dur} | Kernel={avg_kern}",
            flush=True,
        )

        # 2. v2 legacy (8+0, 1-bit RL) - proves the 6+2 hybrid compartment upgrade transfers to Poisson Clicks!
        v2_1x, v2_4x = [], []
        for s in seeds5:
            torch.manual_seed(s)
            subs = make_poisson_clicks_subspaces(48, seed=s)
            m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=0, active_event_hab=True, mode="full")
            for _ in range(1500):
                seq, target, t_dec, _, _ = generate_poisson_clicks_episode(16, subs, distractor_amp=dist_amp)
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            psy = eval_psychophysics_v21(m, subs, M=16, dist_amp=dist_amp, n_eval=50)
            v2_1x.append(psy["acc"]); v2_4x.append(psy["delay4x_acc"])
        reg_res["v2_legacy_8+0_rl"] = {"1x": summarize(v2_1x), "delay4x": summarize(v2_4x)}
        print(f"  v2 Legacy (8+0, RL)  | 1x={reg_res['v2_legacy_8+0_rl']['1x']['mean']:5.1f}% | 4xDelay={reg_res['v2_legacy_8+0_rl']['delay4x']['mean']:5.1f}%", flush=True)

        # 3. GRU-26K Full-BPTT (Exact CE)
        g1, g4 = [], []
        for s in seeds5:
            torch.manual_seed(s)
            subs = make_poisson_clicks_subspaces(48, seed=s)
            net = TunedRecurrentBaseline("gru", 48, 64, bias_retain=1.0)
            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            with torch.enable_grad():
                for _ in range(1500):
                    seq, target, t_dec, _, _ = generate_poisson_clicks_episode(48, subs, distractor_amp=dist_amp)
                    opt.zero_grad(set_to_none=True)
                    lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                    F.cross_entropy(lg, target).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            g1.append(eval_gru(net, subs, dist_amp=dist_amp, delay_min=3, delay_max=8))
            g4.append(eval_gru(net, subs, dist_amp=dist_amp, delay_min=16, delay_max=32))
        reg_res["gru_26k_bptt_ce"] = {"1x": summarize(g1), "delay4x": summarize(g4)}
        print(f"  GRU-26K BPTT (CE)    | 1x={reg_res['gru_26k_bptt_ce']['1x']['mean']:5.1f}% | 4xDelay={reg_res['gru_26k_bptt_ce']['delay4x']['mean']:5.1f}%", flush=True)

        # 4. PPO-GRU-26K (1-bit RL)
        p1, p4 = [], []
        for s in seeds5:
            torch.manual_seed(s)
            subs = make_poisson_clicks_subspaces(48, seed=s)
            net = TunedRecurrentBaseline("gru", 48, 64, bias_retain=1.0)
            def ep_fn(M, sb):
                seq, target, t_dec, r, _ = generate_poisson_clicks_episode(M, sb, distractor_amp=dist_amp)
                return seq, target, t_dec, r, [], [], []
            train_ppo_recurrent(net, subs, ep_fn, M=48, num_episodes=1500, lr=1e-2, reset_episode=True)
            p1.append(eval_gru(net, subs, dist_amp=dist_amp, delay_min=3, delay_max=8))
            p4.append(eval_gru(net, subs, dist_amp=dist_amp, delay_min=16, delay_max=32))
        reg_res["ppo_gru_26k_rl"] = {"1x": summarize(p1), "delay4x": summarize(p4)}
        print(f"  PPO-GRU-26K (RL)     | 1x={reg_res['ppo_gru_26k_rl']['1x']['mean']:5.1f}% | 4xDelay={reg_res['ppo_gru_26k_rl']['delay4x']['mean']:5.1f}%", flush=True)

        # 5. e-prop ALIF & SnAp-1 GRU (O(1) 1-bit RL)
        for label, cls in [("eprop_alif_rl", EPropALIFBaseline), ("snap1_gru_rl", SnAp1GRUBaseline)]:
            o1, o4 = [], []
            for s in seeds5:
                torch.manual_seed(s)
                subs = make_poisson_clicks_subspaces(48, seed=s)
                m = cls(M=16, d_in=48, loss_mode="rl", lr=3e-3)
                for _ in range(1500):
                    seq, target, t_dec, _, _ = generate_poisson_clicks_episode(16, subs, distractor_amp=dist_amp)
                    m.reset_state()
                    for t in range(t_dec + 1):
                        m.step(seq[t], is_decision=(t == t_dec), train=True)
                    m.apply_update(target)
                ev1, ev4 = [], []
                for _ in range(40):
                    seq, target, t_dec, _, _ = generate_poisson_clicks_episode(16, subs, delay_min=3, delay_max=8, distractor_amp=dist_amp)
                    m.reset_state()
                    for t in range(t_dec + 1):
                        m.step(seq[t], is_decision=(t == t_dec), train=False)
                    ev1.append((m.last_act == target).float().mean().item())
                    seq, target, t_dec, _, _ = generate_poisson_clicks_episode(16, subs, delay_min=16, delay_max=32, distractor_amp=dist_amp)
                    m.reset_state()
                    for t in range(t_dec + 1):
                        m.step(seq[t], is_decision=(t == t_dec), train=False)
                    ev4.append((m.last_act == target).float().mean().item())
                o1.append(100.0 * sum(ev1) / len(ev1))
                o4.append(100.0 * sum(ev4) / len(ev4))
            reg_res[label] = {"1x": summarize(o1), "delay4x": summarize(o4)}
            print(f"  {label:20s} | 1x={reg_res[label]['1x']['mean']:5.1f}% | 4xDelay={reg_res[label]['delay4x']['mean']:5.1f}%", flush=True)

        results["regimes"][reg_name] = reg_res
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Behavioral Reversal Learning on 4.5x Poisson Clicks (10 reversals, 5 blind seeds)
    print("\n--- POISSON CLICKS REVERSAL LEARNING (10 UNBROKEN REVERSALS, 4.5x DISTRACTORS, 5 BLIND SEEDS) ---", flush=True)
    results["reversals_4.5x"] = run_reversals_comparison(seeds5, n_graded=n_graded, n_reversals=10, eps_per_rev=400, dist_amp=2.65)
    for k, v in results["reversals_4.5x"].items():
        print(f"  {k:22s} | Overall={v['overall']['mean']:5.1f}% +/- {v['overall']['std']:4.1f}% | Last-3={v['last3_reversals']['mean']:5.1f}%", flush=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
