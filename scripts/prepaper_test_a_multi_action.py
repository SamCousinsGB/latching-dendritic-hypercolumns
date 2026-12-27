"""
Pre-Registered Test A: More Than Two Actions (`K = 2, 4, 8, 16`, 1-bit scalar reward ONLY).
Protocol locked in `configs/protocol_prepaper_tests_A_B1.json` BEFORE execution.

Benchmark:
  - 128D 8-Rule Simultaneous Binding (H=38, 4.5x distractors, no task labels).
  - K in {2, 4, 8}: 3 binary cues (8 combinations) mapped evenly to K actions per rule (r_rank=3).
  - K = 16: 4 binary cues (16 combinations) mapped 1-to-1 to 16 actions per rule (r_rank=4).
  - Chance accuracy = 1/K (50%, 25%, 12.5%, 6.25%). Feedback = 1-bit scalar reward ONLY (correct=+1, wrong=-1).

Targets fixed in advance:
  - Episodes per rule to first reach >= 85.0% and >= 95.0% on unified 800-trial evaluation (up to 48x = 28,800 eps/rule).
  - Arms: v3.2 H=38 (1-bit local), gru_cols H=38 (1-bit RL, online no-replay), gru_cols H=38 (1-bit RL, 4-pass within-col replay).
  - 5 blind seeds: 10001..10005. Saves JSON + SVG plot `results/figures/fig_test_a_multi_action_scaling.svg`.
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

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.stats_utils import summarize_exact_t
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns


def make_multiaction_128d_bank(n_rules=8, K=2, d_in=128, seed=10001):
    """Create `n_rules` orthogonal 128D subspaces, each with 3 cues (K<=8) or 4 cues (K=16) mapped evenly onto K actions."""
    rng = np.random.default_rng(seed)
    n_cues = 4 if K == 16 else 3
    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    Q = torch.tensor(Q, dtype=torch.float32)
    rules = []
    # Partition 128D cleanly: 8 rules * (n_cues + 2 dist) <= 48 dims, rest shared noise/dist
    cursor = 0
    for r in range(n_rules):
        cue_dirs = Q[:, cursor : cursor + n_cues].T.contiguous()  # [n_cues, d_in]
        cursor += n_cues
        # Distinct 4D distractor bank per rule drawn from remaining orthogonal columns
        d_start = n_rules * n_cues + r * 4
        dist_dirs = Q[:, d_start : d_start + 4].T.contiguous()  # [4, d_in]
        n_combos = 1 << n_cues
        # Balanced mapping of n_combos -> K actions (each action occurs exactly n_combos // K times)
        base_map = np.tile(np.arange(K, dtype=np.int64), n_combos // K)
        rng.shuffle(base_map)
        rules.append({
            "cue_dirs": cue_dirs,
            "dist_dirs": dist_dirs,
            "n_cues": n_cues,
            "K": K,
            "action_map": base_map,
        })
    return rules


def generate_multiaction_episode(rules, d_in=128, distractor_amp=2.65, min_gap=3, max_gap=5):
    """Generate one 128D multi-action temporal binding episode with 4.5x distractors."""
    r = rules[int(torch.randint(0, len(rules), (1,)).item())]
    n_cues = r["n_cues"]
    bits = torch.randint(0, 2, (n_cues,))
    idx = 0
    for i in range(n_cues):
        idx = (idx << 1) | int(bits[i].item())
    tgt = int(r["action_map"][idx])

    gaps = [int(torch.randint(min_gap, max_gap + 1, (1,)).item()) for _ in range(n_cues)]
    T = n_cues + sum(gaps) + 3  # +1 decision +2 ITI
    seq = torch.zeros(T, 1, d_in, dtype=torch.float32)
    t = 1
    cue_amp = 2.60
    for i in range(n_cues):
        sgn = 1.0 if int(bits[i].item()) == 1 else -1.0
        seq[t, 0] = sgn * cue_amp * r["cue_dirs"][i]
        # Place 1 loud distractor inside each gap
        g = gaps[i]
        if g >= 2:
            tdist = t + 1 + int(torch.randint(0, g - 1, (1,)).item())
            d_idx = int(torch.randint(0, r["dist_dirs"].shape[0], (1,)).item())
            d_sgn = 1.0 if float(torch.rand(1).item()) < 0.5 else -1.0
            seq[tdist, 0] = d_sgn * (distractor_amp * cue_amp) * r["dist_dirs"][d_idx]
        t += 1 + g
    t_dec = t - 1
    return seq, torch.tensor([tgt], dtype=torch.long), t_dec


class MultiActionRoutedGRU(FastRoutedGRUHypercolumns):
    """Exact v3.2 subspace router + write protection with K-action BatchedGRUColumn and 1-bit RL PPO."""
    def __init__(self, d_in=128, n_hyper=38, d_hid=64, d_out=2, r_rank=3, lr=6e-3, col_batch=48, n_passes=2, seed=0):
        self.d_out = int(d_out)
        self.n_passes = int(n_passes)
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=r_rank, lr=lr, signal="1bit_rl", col_batch=col_batch, seed=seed)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            c = BatchedGRUColumn(self.d_in, self.d_hid, self.d_out)
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr)
        return self.cols[h], self.opts[h]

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
        with torch.no_grad():
            lg0, val0 = col.forward_at_tdec(S, t_decs)
            d0 = torch.distributions.Categorical(logits=lg0)
            act = d0.sample()
            lp0 = d0.log_prob(act)
            rew = (act == tgts).float() * 2.0 - 1.0  # Strictly 1-bit scalar reward ONLY!
        adv = rew - val0
        if B >= 2:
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

    def eval_multiaction(self, rules, n_eval=800):
        by_col = {}
        for _ in range(n_eval):
            seq, tgt, td = generate_multiaction_episode(rules, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=False)
            h_a, _ = self._route(cues, train=False)
            by_col.setdefault(h_a, []).append((sq, td, int(tgt[0].item())))
        corr = 0
        with torch.no_grad():
            for h_a, items in by_col.items():
                if self.cols[h_a] is None:
                    corr += sum(1 for _, _, y in items if y == 0)
                    continue
                col = self.cols[h_a]
                col.eval()
                B = len(items)
                T_max = max(x[0].shape[0] for x in items)
                S = torch.zeros(T_max, B, self.d_in, dtype=torch.float32)
                tds = torch.zeros(B, dtype=torch.long)
                ys = torch.zeros(B, dtype=torch.long)
                for bi, (sq, td, y) in enumerate(items):
                    S[: sq.shape[0], bi] = sq
                    tds[bi] = td
                    ys[bi] = y
                lg, _ = col.forward_at_tdec(S, tds)
                corr += int((lg.argmax(dim=-1) == ys).sum().item())
        return 100.0 * corr / n_eval


CHECKPOINTS_PER_RULE = [300, 600, 900, 1200, 2400, 4800, 9600, 19200, 28800]


def worker_test_a(args):
    arm, K, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multiaction_128d_bank(n_rules=8, K=K, d_in=128, seed=seed)
    r_rank = 4 if K == 16 else 3

    curve = {}
    ep_to_85 = None
    ep_to_95 = None
    prev_tot = 0

    if arm == "v3.3":
        m = CorticalHypercolumnNetworkV3(
            M=1, d_in=128, n_hyper=38, d_pyr_per_h=16, units_per_col=20, d3=K,
            r_rank=r_rank, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False,
        )
        for epr in CHECKPOINTS_PER_RULE:
            tot = epr * 8
            for _ in range(tot - prev_tot):
                seq, tgt, td = generate_multiaction_episode(rules, d_in=128, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
            prev_tot = tot
            ev = [run_episode_v3_cpp(m, *generate_multiaction_episode(rules, d_in=128, distractor_amp=2.65), train=False, n_threads=1)[0] for _ in range(800)]
            acc = round(100.0 * sum(ev) / len(ev), 2)
            curve[str(epr)] = acc
            if ep_to_85 is None and acc >= 85.0:
                ep_to_85 = epr
            if ep_to_95 is None and acc >= 95.0:
                ep_to_95 = epr
                break  # Target 95% reached cleanly
    else:
        n_passes = 4 if arm == "gru_replay4" else 2
        m = MultiActionRoutedGRU(128, n_hyper=38, d_hid=64, d_out=K, r_rank=r_rank, lr=6e-3, col_batch=48, n_passes=n_passes, seed=seed)
        for epr in CHECKPOINTS_PER_RULE:
            tot = epr * 8
            for _ in range(tot - prev_tot):
                seq, tgt, td = generate_multiaction_episode(rules, d_in=128, distractor_amp=2.65)
                sq = seq[:, 0]
                cues = m._detect_first_cue_and_all(sq.numpy(), td, train=True)
                h_a, routed = m._route(cues, train=True)
                if not routed:
                    continue
                h_home = m._home_column(cues, h_a)
                if h_home == h_a:
                    m._bufs[h_a].append((sq, td, int(tgt[0].item())))
                    m.ep_count[h_a] += 1
                    m._update_router(cues, h_home)
                    if len(m._bufs[h_a]) >= m.col_batch:
                        m._flush_col(h_a)
                else:
                    m._update_router(cues, h_home)
            for h_i in range(m.H):
                if m._bufs[h_i]:
                    m._flush_col(h_i)
            prev_tot = tot
            acc = round(m.eval_multiaction(rules, n_eval=800), 2)
            curve[str(epr)] = acc
            if ep_to_85 is None and acc >= 85.0:
                ep_to_85 = epr
            if ep_to_95 is None and acc >= 95.0:
                ep_to_95 = epr
                break

    return {
        "arm": arm, "K": K, "seed": seed, "curve": curve,
        "ep_to_85": ep_to_85, "ep_to_95": ep_to_95,
        "final_acc": list(curve.values())[-1], "wall_s": round(time.time() - t0, 1),
    }


def make_svg_plot(summary, out_svg: Path):
    """Plot episodes-to-target (85% and 95%, log y-axis) against K in {2, 4, 8, 16}."""
    W, H = 820, 380
    Ks = [2, 4, 8, 16]
    arms = [("v3.3", "#1f77b4", "v3.3 (1-bit local, 0 replay)"),
            ("gru_noreplay", "#d62728", "gru_cols 1-bit RL (online)"),
            ("gru_replay4", "#ff7f0e", "gru_cols 1-bit RL (4-pass replay)")]
    y_min, y_max = math.log10(200.0), math.log10(40000.0)

    def panel(x0, title, key):
        pw, ph, py0 = 330, 250, 55
        s = [f'<rect x="{x0}" y="{py0}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/>']
        s.append(f'<text x="{x0+pw/2}" y="{py0-14}" text-anchor="middle" font-family="Arial" font-size="13" font-weight="bold">{title}</text>')
        for yv in [300, 600, 1200, 2400, 4800, 9600, 28800]:
            fy = (math.log10(yv) - y_min) / (y_max - y_min)
            yy = py0 + ph * (1.0 - fy)
            s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e5e5e5" stroke-dasharray="3,3"/>')
            s.append(f'<text x="{x0-6}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="10" fill="#555">{yv}</text>')
        for idx, k in enumerate(Ks):
            xx = x0 + 35 + idx * ((pw - 70) / 3.0)
            s.append(f'<text x="{xx:.1f}" y="{py0+ph+18}" text-anchor="middle" font-family="Arial" font-size="11">K={k}</text>')
        for arm_k, col, _ in arms:
            pts = []
            for idx, k in enumerate(Ks):
                xx = x0 + 35 + idx * ((pw - 70) / 3.0)
                med = summary[str(k)][arm_k][f"median_{key}"]
                reached = summary[str(k)][arm_k][f"n_reached_{key}"]
                if med is not None:
                    fy = (math.log10(med) - y_min) / (y_max - y_min)
                    yy = py0 + ph * (1.0 - fy)
                    pts.append(f"{xx:.1f},{yy:.1f}")
                    s.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="{col}"/>')
                    s.append(f'<text x="{xx:.1f}" y="{yy-8:.1f}" text-anchor="middle" font-family="Arial" font-size="9" fill="{col}">{int(med)}</text>')
                else:
                    yy = py0 + 10
                    s.append(f'<text x="{xx:.1f}" y="{yy+4:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="{col}">&gt;28.8k</text>')
            if len(pts) >= 2:
                s.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{" ".join(pts)}"/>')
        return "\n".join(s)

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    svg.append('<rect width="100%" height="100%" fill="white"/>')
    svg.append('<text x="410" y="24" text-anchor="middle" font-family="Arial" font-size="15" font-weight="bold">Test A (v3.3): Multi-Action Scaling (K=2, 4, 8, 16; 1-Bit Scalar Reward Only, n=5 Blind 11001..11005)</text>')
    svg.append(panel(65, "Median Eps/Rule to Reach 85%", "ep_to_85"))
    svg.append(panel(460, "Median Eps/Rule to Reach 95%", "ep_to_95"))
    # Legend
    lx = 110
    for _, col, lbl in arms:
        svg.append(f'<line x1="{lx}" y1="352" x2="{lx+22}" y2="352" stroke="{col}" stroke-width="2.5"/>')
        svg.append(f'<circle cx="{lx+11}" cy="352" r="4" fill="{col}"/>')
        svg.append(f'<text x="{lx+28}" y="356" font-family="Arial" font-size="11">{lbl}</text>')
        lx += 225
    svg.append('</svg>')
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def main():
    t0 = time.time()
    seeds = list(range(11001, 11006))
    Ks = [2, 4, 8, 16]
    arms = ["v3.3", "gru_noreplay", "gru_replay4"]
    jobs = [(arm, K, s) for K in [16, 8, 4, 2] for arm in arms for s in seeds]

    ckpt = ROOT / "results" / "ckpt_v33_test_a_multi_action.jsonl"
    rows = []
    done_keys = set()
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows.append(rec)
                done_keys.add((rec["arm"], rec["K"], rec["seed"]))
    rem = [j for j in jobs if j not in done_keys]

    print("=" * 116, flush=True)
    print(f"PRE-REGISTERED TEST A: MULTI-ACTION 1-BIT REWARD (K=2,4,8,16 | 800-TRIAL EVAL | {len(rem)}/{len(jobs)} remaining)", flush=True)
    print("=" * 116, flush=True)

    if rem:
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(worker_test_a, j) for j in rem]
            done = len(done_keys)
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                rows.append(r)
                with ckpt.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                done += 1
                print(f"  [TestA {done:2d}/{len(jobs)}] {time.time()-t0:6.1f}s | {r['arm']:12s} K={r['K']:2d} s={r['seed']} ep85={str(r['ep_to_85']):>6s} ep95={str(r['ep_to_95']):>6s} final={r['final_acc']}% ({r['wall_s']}s)", flush=True)

    summary = {}
    print("\n--- TEST A SUMMARY: EPISODES PER RULE TO REACH 85% & 95% (n=5 blind 11001..11005, max=28,800) ---", flush=True)
    for K in Ks:
        summary[str(K)] = {}
        print(f"\n  K = {K} actions (chance = {100.0/K:.2f}%):", flush=True)
        for arm in arms:
            rr = sorted([r for r in rows if r["K"] == K and r["arm"] == arm], key=lambda x: x["seed"])
            e85 = [r["ep_to_85"] for r in rr if r["ep_to_85"] is not None]
            e95 = [r["ep_to_95"] for r in rr if r["ep_to_95"] is not None]
            finals = [r["final_acc"] for r in rr]
            med85 = float(np.median(e85)) if len(e85) >= 3 else None
            med95 = float(np.median(e95)) if len(e95) >= 3 else None
            # Accuracy at key checkpoints (carry forward if early-stopped at >=95%)
            by_cp = {}
            for cp in CHECKPOINTS_PER_RULE:
                vals = []
                for r in rr:
                    if str(cp) in r["curve"]:
                        vals.append(r["curve"][str(cp)])
                    else:
                        vals.append(r["final_acc"])
                by_cp[str(cp)] = summarize_exact_t(vals)
            summary[str(K)][arm] = {
                "n_reached_ep_to_85": len(e85),
                "median_ep_to_85": med85,
                "per_seed_ep_to_85": [r["ep_to_85"] for r in rr],
                "n_reached_ep_to_95": len(e95),
                "median_ep_to_95": med95,
                "per_seed_ep_to_95": [r["ep_to_95"] for r in rr],
                "final_acc": summarize_exact_t(finals),
                "curve_by_epr": by_cp,
            }
            m85_s = f"{int(med85):5d}" if med85 is not None else " >28k"
            m95_s = f"{int(med95):5d}" if med95 is not None else " >28k"
            print(f"    [{arm:12s}] to 85%: {len(e85)}/5 (med={m85_s}) | to 95%: {len(e95)}/5 (med={m95_s}) | max_acc={summary[str(K)][arm]['final_acc']['mean']:5.2f}%", flush=True)

    svg_path = ROOT / "results" / "figures" / "fig_v33_test_a_multi_action_scaling.svg"
    make_svg_plot(summary, svg_path)
    out = {
        "protocol": "configs/protocol_v33_tests_A_B1.json",
        "model": "v3.3 (v3.2 minus SST)",
        "eval_trials_per_seed": 800,
        "blind_seeds": seeds,
        "checkpoints_eps_per_rule": CHECKPOINTS_PER_RULE,
        "summary_by_K": summary,
        "svg_plot": str(svg_path),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "v33_test_a_multi_action_blind11001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Test A results + SVG in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
