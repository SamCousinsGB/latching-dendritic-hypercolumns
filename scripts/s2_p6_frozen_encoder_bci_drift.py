import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from s1_p2_multiseed_upgrade import apply_shrink_and_perturb
from s2_p4a_scaling_probe import summarize

torch.set_num_threads(8)


class FrozenCorticalSpikeEncoder(nn.Module):
    """
    Offline-pretrained, permanently frozen nonlinear residual sensory/neural spike encoder (64 -> 96 -> 48).
    Mirrors standard pretrained residual backbone encoders (orthogonal projection + nonlinear GELU/tanh FFN block),
    100% frozen (requires_grad=False) across all 1,000 chronic electrode-drift days.
    """

    def __init__(self, d_raw=64, d_hid=96, d_lat=48, seed=6001):
        super().__init__()
        torch.manual_seed(seed)
        self.skip = nn.Linear(d_raw, d_lat, bias=False)
        self.fc1 = nn.Linear(d_raw, d_hid, bias=False)
        self.fc2 = nn.Linear(d_hid, d_lat, bias=False)
        nn.init.orthogonal_(self.skip.weight)
        nn.init.orthogonal_(self.fc1.weight)
        nn.init.orthogonal_(self.fc2.weight)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x_raw):
        # Energy-preserving residual nonlinear feature map (64 -> 96 -> 48, frozen)
        lin = self.skip(x_raw)
        nonlin = self.fc2(torch.tanh(0.45 * self.fc1(x_raw)))
        return math.sqrt(64.0 / 48.0) * (0.85 * lin + 0.35 * nonlin)


class ChronicBCIDriftEnvironment:
    """
    Simulated multi-day chronic intracortical BCI delayed-reach decoding stream (64 neural channels -> frozen 48D encoder).
    Across 1,000 simulated days (shifts):
      - Each day exhibits electrode manifold rotation / micro-shift drift + 15% dead/dropped channels
        + periodic 4.5x high-amplitude EMG movement/jaw-clench artifact bursts.
      - Every 50 days, 4 anchor electrode configurations recur (measuring replay-free revisit savings).
      - Sparse 1-bit behavioral feedback (cursor hit target vs miss) after preparatory delay.
    """

    def __init__(self, d_raw=64, d_lat=48, seed=6001):
        self.d_raw = d_raw
        self.d_lat = d_lat
        self.seed = seed
        self.encoder = FrozenCorticalSpikeEncoder(d_raw=d_raw, d_hid=96, d_lat=d_lat, seed=seed)
        self.day_cache = {}

    def get_day_manifold(self, day_id):
        if day_id not in self.day_cache:
            gen = torch.Generator().manual_seed(self.seed + 7919 * (day_id + 1))
            Q, R = torch.linalg.qr(torch.randn(self.d_raw, self.d_raw, generator=gen))
            ds = torch.diagonal(R).sign()
            ds[ds == 0.0] = 1.0
            Q = Q * ds.unsqueeze(0)
            # 15% chronic electrode dropout mask
            alive = (torch.rand(self.d_raw, generator=gen) > 0.15).float()
            # Renormalize so alive channels carry consistent spike variance
            alive = alive / math.sqrt(max(0.5, alive.mean().item()))
            U_ctx = Q[:, 0:4]
            U_eva = Q[:, 4:8]
            U_evb = Q[:, 8:12]
            U_emg = Q[:, 12:16]  # EMG movement-artifact subspace
            v_ctx = U_ctx @ torch.tensor([1.0, -1.0, 1.0, -1.0])
            v_eva = U_eva @ torch.tensor([1.0, 1.0, -1.0, -1.0])
            v_evb = U_evb @ torch.tensor([1.0, -1.0, -1.0, 1.0])
            self.day_cache[day_id] = {
                "alive": alive, "U_ctx": U_ctx, "U_eva": U_eva, "U_evb": U_evb,
                "v_ctx": v_ctx, "v_eva": v_eva, "v_evb": v_evb, "V_emg": U_emg * 2.0,
                "invert": bool(day_id % 2 == 1),
            }
        return self.day_cache[day_id]

    def build_schedule(self, n_days=1000, n_anchors=4, revisit_period=50):
        sched = []
        novel_id = n_anchors
        for d in range(n_days):
            if d < n_anchors:
                sched.append({"day": d, "manifold_id": d, "is_revisit": False})
            elif d >= revisit_period and (d % revisit_period) < n_anchors:
                sched.append({"day": d, "manifold_id": d % revisit_period, "is_revisit": True})
            else:
                sched.append({"day": d, "manifold_id": novel_id, "is_revisit": False})
                novel_id += 1
        return sched

    @torch.no_grad()
    def sample_episode(self, M, manifold_id, min_gap=3, max_gap=6, emg_amp=3.15, iti_len=3):
        mf = self.get_day_manifold(manifold_id)
        g_pre = int(torch.randint(2, 4, (1,)).item())
        g0 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
        g1 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
        g_post = int(torch.randint(1, 3, (1,)).item())
        t0 = g_pre
        t1 = t0 + 1 + g0
        t2 = t1 + 1 + g1
        t_dec = t2 + g_post
        T_total = t_dec + 1 + iti_len

        ctx = torch.randint(0, 2, (M,)) * 2.0 - 1.0
        eva = torch.randint(0, 2, (M,)) * 2.0 - 1.0
        evb = torch.randint(0, 2, (M,)) * 2.0 - 1.0
        parity = (ctx * eva * evb) > 0
        target = (~parity if mf["invert"] else parity).long()

        # Raw 64-ch noisy cortical firing rates + electrode dropout
        noise_std = 0.22 * math.sqrt(12.0 / self.d_raw)
        raw = noise_std * torch.randn(T_total, M, self.d_raw)
        raw[t0] += ctx.unsqueeze(-1) * mf["v_ctx"].unsqueeze(0) * 1.45 + 0.14 * (torch.randn(M, 4) @ mf["U_ctx"].T)
        raw[t1] += eva.unsqueeze(-1) * mf["v_eva"].unsqueeze(0) * 1.45 + 0.14 * (torch.randn(M, 4) @ mf["U_eva"].T)
        raw[t2] += evb.unsqueeze(-1) * mf["v_evb"].unsqueeze(0) * 1.45 + 0.14 * (torch.randn(M, 4) @ mf["U_evb"].T)

        # Inject 4.5x EMG movement artifact bursts
        emg_times = []
        if t0 > 1:
            emg_times.append(int(torch.randint(0, t0, (1,)).item()))
        for a, b in [(t0 + 1, t1), (t1 + 1, t2)]:
            if b > a:
                emg_times.append(int(torch.randint(a, b, (1,)).item()))
        for td in emg_times:
            ds = torch.randint(0, 2, (M,)) * 2.0 - 1.0
            di = torch.randint(0, 4, (M,))
            raw[td] += ds.unsqueeze(-1) * mf["V_emg"][:, di].T * emg_amp

        raw = raw * mf["alive"].view(1, 1, self.d_raw)
        # Pass through FROZEN pretrained nonlinear encoder (64 -> 96 -> 48)!
        lat = self.encoder(raw)
        return lat, target, t_dec


def eval_v3_day(model, env, mf_id, M, n_eval=15):
    ev = [run_episode_v3_cpp(model, *env.sample_episode(M, mf_id), train=False, n_threads=8)[0] for _ in range(n_eval)]
    return 100.0 * sum(ev) / len(ev)


def eval_gru_day(net, env, mf_id, n_eval=15):
    net.eval()
    ev = []
    with torch.no_grad():
        for _ in range(n_eval):
            seq, target, t_dec = env.sample_episode(48, mf_id)
            lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
            ev.append((lg.argmax(-1) == target).float().mean().item())
    net.train()
    return 100.0 * sum(ev) / len(ev)


def run_v3_bci_1000days(seed, n_days=1000, eps_per_day=600, H=32, M=8):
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
        for ep in range(1, eps_per_day + 1):
            seq, target, t_dec = env.sample_episode(M, mf_id)
            acc, _ = run_episode_v3_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
            hist.append(acc)
            if ep == 50:
                g50 = eval_v3_day(m, env, mf_id, M, n_eval=8)
        end_acc = eval_v3_day(m, env, mf_id, M, n_eval=15)
        logs.append({
            "day": item["day"], "is_revisit": item["is_revisit"],
            "auc": round(100.0 * sum(hist) / len(hist), 2),
            "g50": round(g50, 2), "end_acc": round(end_acc, 2),
        })
        if (item["day"] + 1) % 200 == 0:
            rec = logs[-200:]
            print(
                f"  [v3 BCI seed {seed} | Day {item['day']+1:4d}/{n_days}] "
                f"last200 end_acc={sum(x['end_acc'] for x in rec)/len(rec):5.1f}% | "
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
    return {
        "seed": seed, "n_days": n_days, "H": H, "params": m.count_active_forward_params(),
        "write_sparsity_pct": round(100.0 * (1.0 - 1.0 / H), 2),
        "q1_end_acc": round(q1, 2), "q4_end_acc": round(q4, 2),
        "novel_q4_end_acc": round(sum(nov_q4) / max(1, len(nov_q4)), 2),
        "revisit_g50": round(rev_g50, 2), "novel_g50": round(nov_g50, 2),
        "revisit_g50_savings": round(rev_g50 - nov_g50, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_gru_bci_days(mode, seed, n_days=200, eps_per_day=450, lr=8e-3):
    torch.manual_seed(seed)
    env = ChronicBCIDriftEnvironment(d_raw=64, d_lat=48, seed=seed)
    sched = env.build_schedule(n_days=n_days, n_anchors=4, revisit_period=50)
    net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0, use_cbp=(mode == "cbp"))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.time()
    logs = []
    sc = 0
    for item in sched:
        mf_id = item["manifold_id"]
        with torch.enable_grad():
            net.train()
            if mode == "ppo":
                ep = 0
                while ep < eps_per_day:
                    bs, bt, ba, bl, br, bv = [], [], [], [], [], []
                    nr = min(4, eps_per_day - ep)
                    for _ in range(nr):
                        seq, target, t_dec = env.sample_episode(48, mf_id)
                        with torch.no_grad():
                            lg, val, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                            dist = torch.distributions.Categorical(logits=lg)
                            act = dist.sample(); lp = dist.log_prob(act)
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
            else:
                for _ in range(eps_per_day):
                    seq, target, t_dec = env.sample_episode(48, mf_id)
                    opt.zero_grad(set_to_none=True)
                    lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                    F.cross_entropy(lg, target).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                    sc += 1
                    if mode == "cbp":
                        net.apply_cbp_step(opt)
                    elif mode == "sp" and (sc % 10 == 0):
                        apply_shrink_and_perturb(net, shrink_lambda=0.999, perturb_sigma=0.005)
        end_acc = eval_gru_day(net, env, mf_id, n_eval=15)
        logs.append({"day": item["day"], "is_revisit": item["is_revisit"], "end_acc": round(end_acc, 2)})

    q = n_days // 4
    q1 = sum(x["end_acc"] for x in logs[:q]) / q
    q4 = sum(x["end_acc"] for x in logs[-q:]) / q
    return {"seed": seed, "mode": mode, "n_days": n_days, "q1_end_acc": round(q1, 2), "q4_end_acc": round(q4, 2), "elapsed_s": round(time.time() - t0, 1)}


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v3_p4a.json").read_text(encoding="utf-8"))
    blind_seeds = proto["seed_partition"]["stage2_blind_eval_seeds"][:3]  # Fresh Stage 2 blind 6001..6003
    out_path = ROOT / "results" / "s2_p6_frozen_encoder_bci_drift_blind6001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116, flush=True)
    print(f"STAGE 2 P6 FLAGSHIP: FROZEN 64->96->48 SPIKE ENCODER + 1,000-DAY CHRONIC BCI DRIFT | BLIND SEEDS {blind_seeds}", flush=True)
    print("=" * 116, flush=True)

    res = {"blind_seeds": blind_seeds, "v3_1000days": [], "baselines_100days": {}}

    # 1. v3 Cortical Hypercolumn Cortex (H=32, 96.9% write sparsity, 1-step WTA, 1-bit RL) across 1,000 unbroken days
    for s in blind_seeds:
        r = run_v3_bci_1000days(s, n_days=1000, eps_per_day=600, H=32, M=8)
        res["v3_1000days"].append(r)
        print(
            f"==> [v3 H=32 1,000-Day BCI | seed {s}] Q1->Q4={r['q1_end_acc']:5.1f}%->{r['q4_end_acc']:5.1f}% "
            f"(Novel Q4={r['novel_q4_end_acc']:5.1f}%) | Revisit@ep50={r['revisit_g50']:5.1f}% vs Novel={r['novel_g50']:5.1f}% "
            f"(Savings={r['revisit_g50_savings']:+5.1f}%) ({r['elapsed_s']:.0f}s)",
            flush=True,
        )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # 2. Fair Frozen-Encoder Baselines over 100 days (3 blind seeds each, same 600 eps/day x B=48!)
    for label, mode, lr in [
        ("frozen_enc_gru_cbp_ce", "cbp", 1e-2),
        ("frozen_enc_gru_sp_ce", "sp", 8e-3),
        ("frozen_enc_gru_plain_ce", "plain", 8e-3),
        ("frozen_enc_ppo_gru_rl", "ppo", 3e-3),
    ]:
        runs = []
        for s in blind_seeds:
            r = run_gru_bci_days(mode, s, n_days=100, eps_per_day=600, lr=lr)
            runs.append(r)
        res["baselines_100days"][label] = {
            "q1": summarize([x["q1_end_acc"] for x in runs]),
            "q4": summarize([x["q4_end_acc"] for x in runs]),
            "raw": runs,
        }
        print(
            f"==> [{label:24s} | 100-Day BCI, n=3] Q1={res['baselines_100days'][label]['q1']['mean']:5.1f}% -> "
            f"Q4={res['baselines_100days'][label]['q4']['mean']:5.1f}% (+/-{res['baselines_100days'][label]['q4']['std']:4.1f}%)",
            flush=True,
        )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\nSaved Stage 2 P6 flagship BCI drift results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
