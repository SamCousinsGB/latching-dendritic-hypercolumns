"""
Bulletproofing Steps 2 & 3:
  Step 2: Sanity-check SmallGRUColumn & RoutedGRUHypercolumns(H=1) on ONE rule (48D 3-Event XOR, 4.5x distractors)
          up to 20,000+ episodes (CE B=1, CE B=8, CE B=48, 1-bit RL REINFORCE B=8, 1-bit RL PPO B=48) across
          3 tuning seeds (9501..9503), PLUS v3.2 exact learning curve (ep_to_75/85/90).
          Saves learning curves JSON + SVG plot (results/figures/diag_gru_column_sanity.svg).
  Step 3: Diagnose gru_cols_1bit_rl's 46.81% below-chance score on 128D 8-Rule (seeds 10001..10010):
          checks test-label balance, train-vs-test action/label alignment, per-seed & per-column action collapse
          fraction, and whether below-chance comes from a bug or single-action collapse + finite-sample noise.
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from s2_p4a_scaling_probe import make_multirule_128d_bank, generate_multirule_128d_episode
from cleanup_routed_gru_columns import SmallGRUColumn, RoutedGRUHypercolumns


def eval_small_gru(col, subs, n_ev=40):
    col.eval()
    cs = []
    with torch.no_grad():
        for _ in range(n_ev):
            seq, tgt, td, *_ = generate_streaming_episode(48, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            lg = col(seq[: td + 1])
            cs.append((lg.argmax(-1) == tgt).float().mean().item())
    col.train()
    return 100.0 * sum(cs) / len(cs)


def worker_step2(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    milestones = [250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000, 30000, 45000]
    curve = {}

    if mode == "v32_H1_1bit":
        m = CorticalHypercolumnNetworkV3(M=1, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80)
        v3_ms = [50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000, 3000]
        for ep in range(1, 3001):
            seq, tgt, td, *_ = generate_streaming_episode(1, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
            if ep in v3_ms:
                ev = [run_episode_v3_cpp(m, *generate_streaming_episode(1, subs, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=1)[0] for _ in range(160)]
                curve[ep] = round(100.0 * sum(ev) / len(ev), 2)
        return mode, seed, curve

    if mode in ("routed_H1_ce_B8", "routed_H1_rl_B8"):
        sig = "ce" if "ce" in mode else "1bit_rl"
        lr = 5e-3 if sig == "ce" else 1e-2
        m = RoutedGRUHypercolumns(48, n_hyper=1, d_hid=48, lr=lr, signal=sig, col_batch=8, seed=seed)
        for ep in range(1, 20001):
            seq, tgt, td, *_ = generate_streaming_episode(1, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            m.run_episode(seq[:, 0], int(tgt[0].item()), td, train=True)
            if ep in milestones and ep <= 20000:
                curve[ep] = round(eval_small_gru(m.cols[0], subs, n_ev=20), 2)
        return mode, seed, curve

    # Direct SmallGRUColumn with B=48 minibatches up to 45,000 episodes (938 updates!)
    col = SmallGRUColumn(d_in=48, d_hid=48, d_out=2)
    lr = 1e-2 if "ce" in mode else 3e-3
    opt = torch.optim.Adam(col.parameters(), lr=lr)
    r_bar = 0.0
    eps_seen = 0
    next_m_idx = 0
    while eps_seen < 45000:
        seq, tgt, td, *_ = generate_streaming_episode(48, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        eps_seen += 48
        if mode == "bare_gru_ce_B48":
            opt.zero_grad(set_to_none=True)
            lg = col(seq[: td + 1])
            F.cross_entropy(lg, tgt).backward()
            torch.nn.utils.clip_grad_norm_(col.parameters(), 5.0)
            opt.step()
        elif mode == "bare_gru_rl_B48":
            # REINFORCE with batch-mean advantage + entropy bonus (1-bit scalar reward)
            opt.zero_grad(set_to_none=True)
            lg = col(seq[: td + 1])
            dist = torch.distributions.Categorical(logits=lg)
            act = dist.sample()
            rew = (act == tgt).float() * 2.0 - 1.0
            adv = rew - rew.mean()
            loss = (-dist.log_prob(act) * adv.detach() - 0.02 * dist.entropy()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(col.parameters(), 3.0)
            opt.step()
        elif mode == "bare_gru_ppo_B48":
            with torch.no_grad():
                lg0 = col(seq[: td + 1])
                d0 = torch.distributions.Categorical(logits=lg0)
                act = d0.sample(); lp0 = d0.log_prob(act)
                rew = (act == tgt).float() * 2.0 - 1.0
            adv = (rew - rew.mean()) / (rew.std() + 1e-6)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                lg = col(seq[: td + 1])
                d = torch.distributions.Categorical(logits=lg)
                ratio = torch.exp(d.log_prob(act) - lp0)
                loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() - 0.02 * d.entropy().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(col.parameters(), 0.5); opt.step()
        while next_m_idx < len(milestones) and eps_seen >= milestones[next_m_idx]:
            curve[milestones[next_m_idx]] = round(eval_small_gru(col, subs, n_ev=20), 2)
            next_m_idx += 1
    return mode, seed, curve


def worker_step3_diag(seed):
    """Diagnose gru_cols_1bit_rl's 46.81% on 128D 8-Rule (exact test label balance, action collapse, mapping check)."""
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = RoutedGRUHypercolumns(128, n_hyper=38, d_hid=48, lr=1e-2, signal="1bit_rl", col_batch=8, seed=seed)
    train_tgt_1, train_act_1, train_corr = 0, 0, 0
    for _ in range(4800):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        y = int(tgt[0].item())
        train_tgt_1 += y
        c = m.run_episode(seq[:, 0], y, td, train=True)
        train_corr += c

    # Detailed eval diagnostics (800 eval eps for clean precision + exact 160-ep subset)
    tgts, acts, cols_used = [], [], []
    for _ in range(800):
        seq, tgt, td = generate_multirule_128d_episode(1, rules, d_in=128, distractor_amp=2.65)
        y = int(tgt[0].item())
        seq_np = seq[:, 0].numpy().astype(np.float64)
        cues = m._detect_cues(seq_np, td, train=False)
        h_a, _ = m._route(cues, train=False)
        with torch.no_grad():
            m.cols[h_a].eval()
            lg = m.cols[h_a](seq[: td + 1, 0].unsqueeze(1))
            a = int(lg.argmax(-1).item())
        tgts.append(y); acts.append(a); cols_used.append(h_a)

    tgts = np.array(tgts); acts = np.array(acts); cols_used = np.array(cols_used)
    acc160 = 100.0 * np.mean(acts[:160] == tgts[:160])
    acc800 = 100.0 * np.mean(acts == tgts)
    # Per-active-column action collapse (fraction of column's trials taking its majority action)
    col_collapse = []
    for h in np.unique(cols_used):
        sub_a = acts[cols_used == h]
        if len(sub_a) >= 5:
            col_collapse.append(max(np.mean(sub_a == 0), np.mean(sub_a == 1)))
    return {
        "seed": seed,
        "train_tgt1_frac": round(train_tgt_1 / 4800.0, 4),
        "test_tgt1_frac_160": round(float(np.mean(tgts[:160] == 1)), 4),
        "test_tgt1_frac_800": round(float(np.mean(tgts == 1)), 4),
        "test_act1_frac_800": round(float(np.mean(acts == 1)), 4),
        "acc_160": round(float(acc160), 2),
        "acc_800": round(float(acc800), 2),
        "n_eval_cols_used": int(len(np.unique(cols_used))),
        "per_col_majority_action_frac": round(float(np.mean(col_collapse)) * 100.0, 2) if col_collapse else 0.0,
    }


def write_svg_plot(curves_mean, out_svg):
    W, H = 760, 420
    pad_l, pad_r, pad_t, pad_b = 65, 210, 40, 55
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    max_x = 45000.0
    def sx(x): return pad_l + (math.log10(max(x, 50)) - math.log10(50)) / (math.log10(max_x) - math.log10(50)) * pw
    def sy(y): return pad_t + (100.0 - y) / 60.0 * ph

    colors = {
        "v32_H1_1bit": "#0f766e",
        "bare_gru_ce_B48": "#2563eb",
        "bare_gru_ppo_B48": "#d97706",
        "bare_gru_rl_B48": "#dc2626",
        "routed_H1_ce_B8": "#7c3aed",
        "routed_H1_rl_B8": "#6b7280",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="24" text-anchor="middle" font-family="Arial,sans-serif" font-size="14" font-weight="bold">Step 2 Sanity Check: Single SmallGRUColumn (h=48) vs v3.2 on 48D 3-Event XOR (4.5x)</text>',
    ]
    for y in [40, 50, 60, 70, 80, 90, 100]:
        yy = sy(y)
        dash = ' stroke-dasharray="4,4"' if y == 50 else ''
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"{dash}/>')
        lines.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="11" fill="#374151">{y}%</text>')
    for x in [50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000, 45000]:
        xx = sx(x)
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t+ph}" stroke="#f3f4f6" stroke-width="1"/>')
        lbl = f"{x//1000}k" if x >= 1000 else str(x)
        lines.append(f'<text x="{xx:.1f}" y="{pad_t+ph+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#374151">{lbl}</text>')
    lines.append(f'<text x="{pad_l+pw/2:.1f}" y="{H-12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#111827">Episodes Seen (log scale)</text>')
    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af"/>')

    ly = pad_t + 16
    for mode, pts in curves_mean.items():
        c = colors.get(mode, "#111827")
        xs = sorted(pts.keys())
        d = " ".join(f"{'M' if i==0 else 'L'}{sx(x):.1f},{sy(pts[x]):.1f}" for i, x in enumerate(xs))
        lines.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        for x in xs:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(pts[x]):.1f}" r="3" fill="{c}"/>')
        lines.append(f'<line x1="{pad_l+pw+12}" y1="{ly}" x2="{pad_l+pw+32}" y2="{ly}" stroke="{c}" stroke-width="2.5"/>')
        lines.append(f'<text x="{pad_l+pw+38}" y="{ly+4}" font-family="Arial,sans-serif" font-size="11" fill="#111827">{mode}</text>')
        ly += 22
    lines.append('</svg>')
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def main():
    t0 = time.time()
    print("=" * 112, flush=True)
    print("STEPS 2 & 3: SINGLE GRU-COLUMN SANITY CHECK (20k-45k EPS) + 46.81% BELOW-CHANCE DIAGNOSIS", flush=True)
    print("=" * 112, flush=True)

    tune_seeds = [9501, 9502, 9503]
    modes = ["v32_H1_1bit", "bare_gru_ce_B48", "bare_gru_ppo_B48", "bare_gru_rl_B48", "routed_H1_ce_B8", "routed_H1_rl_B8"]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        rows2 = list(ex.map(worker_step2, [(m, s) for m in modes for s in tune_seeds]))
        rows3 = list(ex.map(worker_step3_diag, list(range(10001, 10011))))

    print("\n--- STEP 2: SINGLE-RULE LEARNING CURVES (48D 3-Event XOR 4.5x, n=3 tuning seeds 9501..9503) ---", flush=True)
    curves_mean = {}
    curves_per_seed = {}
    for m in modes:
        mr = [r for r in rows2 if r[0] == m]
        ks = sorted(mr[0][2].keys())
        curves_mean[m] = {k: round(float(np.mean([r[2][k] for r in mr])), 2) for k in ks}
        curves_per_seed[m] = {r[1]: r[2] for r in mr}
        pts_str = " | ".join(f"@{k}={curves_mean[m][k]:.1f}%" for k in ks)
        print(f"  [{m:17s}] {pts_str}", flush=True)

    svg_path = ROOT / "results" / "figures" / "diag_gru_column_sanity.svg"
    write_svg_plot(curves_mean, svg_path)

    print("\n--- STEP 3: DIAGNOSIS OF gru_cols_1bit_rl 46.81% ON 128D 8-RULE (10 blind seeds 10001..10010) ---", flush=True)
    for r in rows3:
        print(
            f"  s={r['seed']}: acc@160={r['acc_160']:5.2f}% | acc@800={r['acc_800']:5.2f}% | "
            f"test_y1(160/800)={r['test_tgt1_frac_160']:.3f}/{r['test_tgt1_frac_800']:.3f} | "
            f"pred_a1={r['test_act1_frac_800']:.3f} | per_col_collapse={r['per_col_majority_action_frac']:5.1f}% ({r['n_eval_cols_used']} cols)",
            flush=True,
        )
    m160 = float(np.mean([r["acc_160"] for r in rows3]))
    m800 = float(np.mean([r["acc_800"] for r in rows3]))
    mcol = float(np.mean([r["per_col_majority_action_frac"] for r in rows3]))
    mtgt = float(np.mean([r["test_tgt1_frac_800"] for r in rows3]))
    print(f"  SUMMARY: mean acc@160={m160:.2f}% | mean acc@800={m800:.2f}% | mean test y=1 frac={mtgt:.4f} | mean per-col single-action collapse={mcol:.1f}%", flush=True)

    out = {
        "step2_curves_mean": curves_mean,
        "step2_curves_per_seed": curves_per_seed,
        "step2_svg": str(svg_path),
        "step3_diagnosis": rows3,
        "step3_summary": {"mean_acc_160": round(m160, 2), "mean_acc_800": round(m800, 2), "mean_test_y1_frac": round(mtgt, 4), "mean_per_col_collapse_pct": round(mcol, 2)},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "cleanup_gru_sanity_and_diag.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Steps 2 & 3 in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
