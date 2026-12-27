import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = RES / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_figure2_ablation_2x2():
    """
    Publication SVG Figure 2: 2x2 Mechanism x Distractor Double Dissociation
    Shows mean +/- 95% Student-t CI error bars and every individual blind seed point (n=10 / n=5)
    for key v2.1 mechanisms across 4.5x loud distractors vs 1.0x iso-energetic distractors.
    """
    p3_path = RES / "s1_p3_retuned_ablations_blind4001.json"
    if not p3_path.exists():
        print(f"Skipping Figure 2: {p3_path} not found.")
        return None
    d = json.loads(p3_path.read_text(encoding="utf-8"))
    r45 = d["regimes"]["dist_4.5x"]
    r10 = d["regimes"]["dist_1.0x"]

    # Ordered by mechanistic role: baseline -> collapses both -> 4.5x specialist -> 1.0x specialists -> prunable
    items = [
        ("full", "Full v2.1"),
        ("no_latch", "No Latch"),
        ("no_sahp", "No sAHP"),
        ("no_hab_ltd", "No Hab-LTD"),
        ("no_sst", "No SST"),
        ("no_traces", "No Traces"),
        ("no_theta_homeo", "No Theta"),
        ("no_sleep", "No Sleep"),
        ("no_trunk", "No Trunks"),
        ("no_shunt_no_pv", "No Shunt+PV"),
        ("no_lat_comp", "No LatComp"),
    ]

    W, H = 980, 480
    pad_l, pad_r, pad_t, pad_b = 72, 32, 68, 108
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    def y_of(val):
        # y-axis 40% to 105%
        frac = (val - 40.0) / 65.0
        return pad_t + ph * (1.0 - max(0.0, min(1.0, frac)))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="72" y="28" font-size="16" font-weight="700" fill="#111827">Figure 2. Mechanism x Distractor Double Dissociation (Retuned Ablations, Blind Seeds 4001..4010)</text>',
        '<text x="72" y="48" font-size="11.5" fill="#4b5563">1x accuracy (mean +/- 95% Student-t CI with per-seed points; n=10 headline, n=5 secondary). Hab-LTD drives 4.5x rejection; SST, traces, and sleep drive 1.0x.</text>',
    ]

    # Grid lines & y-axis ticks
    for tick in [40, 50, 60, 70, 80, 90, 100]:
        yy = y_of(tick)
        dash = ' stroke-dasharray="4,4" stroke="#ef4444"' if tick == 50 else ' stroke="#e5e7eb"'
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}"{dash} stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="#374151">{tick}%</text>')

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#111827" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{W - pad_r}" y2="{pad_t + ph}" stroke="#111827" stroke-width="1.2"/>')

    # Legend
    lx = W - 270
    lines.append(f'<rect x="{lx}" y="58" width="12" height="12" rx="2" fill="#2563eb"/>')
    lines.append(f'<text x="{lx + 18}" y="68" font-size="11.5" fill="#1f2937">4.5x Loud Distractors</text>')
    lines.append(f'<rect x="{lx + 152}" y="58" width="12" height="12" rx="2" fill="#d97706"/>')
    lines.append(f'<text x="{lx + 170}" y="68" font-size="11.5" fill="#1f2937">1.0x Iso-Energetic</text>')

    n_items = len(items)
    group_w = pw / n_items
    bar_w = group_w * 0.30

    for idx, (key, label) in enumerate(items):
        cx = pad_l + (idx + 0.5) * group_w
        for reg_idx, (reg_dict, col, dx) in enumerate([
            (r45, "#2563eb", -bar_w * 0.62),
            (r10, "#d97706", bar_w * 0.62),
        ]):
            stat = reg_dict[key]["1x"]
            mean = stat["mean"]
            lo, hi = stat["t_ci95"]
            bx = cx + dx
            y_m = y_of(mean)
            y_base = y_of(40.0)
            bh = max(1.0, y_base - y_m)
            lines.append(f'<rect x="{bx - bar_w/2:.1f}" y="{y_m:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.3" rx="2"/>')
            # Error bar (95% t-CI)
            y_lo, y_hi = y_of(lo), y_of(hi)
            lines.append(f'<line x1="{bx:.1f}" y1="{y_hi:.1f}" x2="{bx:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.4"/>')
            lines.append(f'<line x1="{bx - 4:.1f}" y1="{y_hi:.1f}" x2="{bx + 4:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.4"/>')
            lines.append(f'<line x1="{bx - 4:.1f}" y1="{y_lo:.1f}" x2="{bx + 4:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.4"/>')
            # Individual per-seed points (deterministic small horizontal jitter)
            pts = stat["per_seed"]
            for pi, pv in enumerate(pts):
                jit = ((pi % 5) - 2.0) * 2.2
                lines.append(f'<circle cx="{bx + jit:.1f}" cy="{y_of(pv):.1f}" r="2.2" fill="{col}" fill-opacity="0.88" stroke="#ffffff" stroke-width="0.4"/>')

        lines.append(
            f'<text x="{cx:.1f}" y="{pad_t + ph + 18:.1f}" font-size="11" text-anchor="end" '
            f'transform="rotate(-30 {cx:.1f} {pad_t + ph + 18:.1f})" fill="#111827">{esc(label)}</text>'
        )

    lines.append('<text x="20" y="245" font-size="12" font-weight="600" fill="#111827" transform="rotate(-90 20 245)" text-anchor="middle">1x Evaluation Accuracy (%)</text>')
    lines.append('</svg>')

    out = FIG_DIR / "fig2_ablation_double_dissociation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    return out


def make_figure3_continual_plasticity():
    """
    Publication SVG Figure 3: Multi-Seed 100-Shift Continual Plasticity Curve (20-shift bins, mean +/- SD)
    """
    p2_path = RES / "s1_p2_multiseed_blind4000.json"
    if not p2_path.exists():
        print(f"Skipping Figure 3: {p2_path} not found yet.")
        return None
    d = json.loads(p2_path.read_text(encoding="utf-8"))
    runs = d.get("continual_100shifts", {})
    if not runs:
        return None

    W, H = 860, 420
    pad_l, pad_r, pad_t, pad_b = 70, 220, 64, 58
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    def x_of(bin_idx):
        return pad_l + (bin_idx / 4.0) * pw

    def y_of(val):
        frac = (val - 45.0) / 58.0
        return pad_t + ph * (1.0 - max(0.0, min(1.0, frac)))

    palette = [
        ("v21_dendritic_6+2_10seeds", "v2.1 Dendritic (1-bit RL, n=10)", "#2563eb"),
        ("gru_26k_shrink_perturb_ce_5seeds", "GRU + Shrink & Perturb (CE, n=5)", "#059669"),
        ("gru_26k_cbp_ce_5seeds", "GRU + Continual BP (CE, n=5)", "#d97706"),
        ("gru_26k_bptt_ce_5seeds", "GRU Full-BPTT Tuned (CE, n=5)", "#6b7280"),
        ("ppo_gru_26k_cont_rl_5seeds", "PPO-GRU Continuous (1-bit RL, n=5)", "#dc2626"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="70" y="28" font-size="16" font-weight="700" fill="#111827">Figure 3. Multi-Seed 100-Shift Unbroken Continual Plasticity (Fresh Blind Seeds)</text>',
        '<text x="70" y="48" font-size="11.5" fill="#4b5563">Mean end-of-shift greedy accuracy (+/- 1 SD) across 20-shift bins. 84% of shifts are brand-new orthogonal Haar subspaces.</text>',
    ]

    for tick in [50, 60, 70, 80, 90, 100]:
        yy = y_of(tick)
        dash = ' stroke-dasharray="4,4" stroke="#ef4444"' if tick == 50 else ' stroke="#e5e7eb"'
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}"{dash} stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="#374151">{tick}%</text>')

    bin_labels = ["1-20", "21-40", "41-60", "61-80", "81-100"]
    for bi, bl in enumerate(bin_labels):
        xx = x_of(bi)
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#f3f4f6" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 20:.1f}" font-size="11" text-anchor="middle" fill="#374151">Shifts {bl}</text>')

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#111827" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#111827" stroke-width="1.2"/>')

    leg_y = pad_t + 16
    for key, label, col in palette:
        if key not in runs:
            continue
        bins = runs[key]["bins_20"]
        pts = []
        for bi, b in enumerate(bins):
            mu = b["end_acc"]["mean"]
            sd = b["end_acc"]["std"]
            xx = x_of(bi)
            yy = y_of(mu)
            pts.append(f"{xx:.1f},{yy:.1f}")
            lines.append(f'<line x1="{xx:.1f}" y1="{y_of(mu + sd):.1f}" x2="{xx:.1f}" y2="{y_of(mu - sd):.1f}" stroke="{col}" stroke-opacity="0.5" stroke-width="2"/>')
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{" ".join(pts)}"/>')
        for bi, b in enumerate(bins):
            lines.append(f'<circle cx="{x_of(bi):.1f}" cy="{y_of(b["end_acc"]["mean"]):.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

        lx = pad_l + pw + 18
        lines.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx + 18}" y2="{leg_y}" stroke="{col}" stroke-width="2.6"/>')
        lines.append(f'<text x="{lx + 24}" y="{leg_y + 4}" font-size="10.5" fill="#111827">{esc(label)}</text>')
        leg_y += 24

    lines.append('<text x="20" y="215" font-size="12" font-weight="600" fill="#111827" transform="rotate(-90 20 215)" text-anchor="middle">End-of-Shift Greedy Accuracy (%)</text>')
    lines.append('</svg>')

    out = FIG_DIR / "fig3_continual_plasticity_100shifts.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    return out


def make_figure4_stage2_v31():
    """
    Publication SVG Figure 4 (3 Panels): Stage 2 v3.1 Cortical Hypercolumns
      Panel A: 128D 8-Rule Capacity (28K vs 1.06M) & Stage 3A Replay-Free Revisit Savings (v2.1 vs v3.1)
      Panel B: AMD RX 7900 XTX (gfx1100) OpenCL LDS/SRAM Step Latency (us/agent-step, log scale)
      Panel C: 1,000-Day Simulated Chronic BCI Drift (v3.1 H=32 vs 100-Day Frozen-Encoder Baselines)
    """
    p_v31 = RES / "s2_v31_blind7000_final.json"
    p_gpu = RES / "s2_p5_rx7900xtx_gpu_bench.json"
    p_bci = RES / "s2_p6_v31_bci_drift_blind7001.json"
    if not (p_v31.exists() and p_gpu.exists() and p_bci.exists()):
        print("Skipping Figure 4: missing Stage 2 v3.1 JSONs.")
        return None
    d31 = json.loads(p_v31.read_text(encoding="utf-8"))
    dgpu = json.loads(p_gpu.read_text(encoding="utf-8"))
    dbci = json.loads(p_bci.read_text(encoding="utf-8"))

    W, H = 1120, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="36" y="28" font-size="16" font-weight="700" fill="#111827">Figure 4. Stage 2 (v3.1): 1.06M Hypercolumn Capacity, Replay-Free Savings, GPU SRAM Speed, and 1,000-Day Simulated BCI Drift</text>',
        '<text x="36" y="48" font-size="11.5" fill="#4b5563">Fresh blind seeds 7001..7020 (v3.1: 1-step WTA, Stage 1 hyperparams, 4 post-audit router/sleep fixes). Mean +/- 95% Student-t CI / SD.</text>',
    ]

    # --- Panel A (x=36..356): 8-Rule Capacity & Revisit Savings ---
    ax0, ay0, aw, ah = 62, 82, 285, 255
    lines.append(f'<text x="{ax0}" y="{ay0 - 10}" font-size="12.5" font-weight="700" fill="#111827">A. Capacity &amp; Replay-Free Savings</text>')

    def ya(v):
        return ay0 + ah * (1.0 - max(0.0, min(1.0, v / 105.0)))

    for tk in [0, 25, 50, 75, 100]:
        yy = ya(tk)
        dash = ' stroke-dasharray="3,3" stroke="#ef4444"' if tk == 50 else ' stroke="#e5e7eb"'
        lines.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + aw}" y2="{yy:.1f}"{dash} stroke-width="1"/>')
        lines.append(f'<text x="{ax0 - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#374151">{tk}%</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="#111827" stroke-width="1.2"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="#111827" stroke-width="1.2"/>')

    r8_1 = d31["v31_128d_8rule_10seeds"]["v31_28K_H1"]["acc_at_4800"]
    r8_38 = d31["v31_128d_8rule_10seeds"]["v31_1M_H38"]["acc_at_4800"]
    s3a = d31["stage3a_p2_revisit_100shifts"]
    bars_a = [
        ("8-Rule\n28K H=1", r8_1["mean"], r8_1["t_ci95"], "#9ca3af"),
        ("8-Rule\n1.06M H=38", r8_38["mean"], r8_38["t_ci95"], "#2563eb"),
        ("Novel\n@ep50", s3a["in_capacity_novel_g50"]["mean"], s3a["in_capacity_novel_g50"]["t_ci95"], "#d97706"),
        ("Revisit\n@ep50", s3a["in_capacity_revisit_g50"]["mean"], s3a["in_capacity_revisit_g50"]["t_ci95"], "#059669"),
    ]
    bw = aw / 4.0
    for i, (lbl, mu, ci, col) in enumerate(bars_a):
        cx = ax0 + (i + 0.5) * bw
        ym = ya(mu)
        yb = ya(0.0)
        lines.append(f'<rect x="{cx - 22:.1f}" y="{ym:.1f}" width="44" height="{max(1.0, yb - ym):.1f}" fill="{col}" fill-opacity="0.28" stroke="{col}" stroke-width="1.5" rx="2"/>')
        lines.append(f'<line x1="{cx:.1f}" y1="{ya(ci[1]):.1f}" x2="{cx:.1f}" y2="{ya(ci[0]):.1f}" stroke="#111827" stroke-width="1.4"/>')
        lines.append(f'<text x="{cx:.1f}" y="{ym - 7:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="#111827">{mu:.1f}%</text>')
        for li, part in enumerate(lbl.split("\n")):
            lines.append(f'<text x="{cx:.1f}" y="{ay0 + ah + 15 + li * 13:.1f}" font-size="10" text-anchor="middle" fill="#374151">{esc(part)}</text>')

    # --- Panel B (x=415..695): RX 7900 XTX OpenCL SRAM Latency ---
    bx0, by0, bw_p, bh_p = 420, 82, 265, 255
    lines.append(f'<text x="{bx0}" y="{by0 - 10}" font-size="12.5" font-weight="700" fill="#111827">B. RX 7900 XTX OpenCL SRAM Latency</text>')
    benches = dgpu["benchmarks"]

    def yb_log(us):
        # log10 from 0.5 us to 2000 us
        lo, hi = math.log10(0.5), math.log10(2500.0)
        f = (math.log10(max(0.5, us)) - lo) / (hi - lo)
        return by0 + bh_p * (1.0 - max(0.0, min(1.0, f)))

    for tk in [1, 10, 100, 1000]:
        yy = yb_log(tk)
        lines.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw_p}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{bx0 - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#374151">{tk} us</text>')
    # PyTorch CPU reference dashed line at 1800 us
    y_cpu = yb_log(1800.0)
    lines.append(f'<line x1="{bx0}" y1="{y_cpu:.1f}" x2="{bx0 + bw_p}" y2="{y_cpu:.1f}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.3"/>')
    lines.append(f'<text x="{bx0 + bw_p - 4}" y="{y_cpu - 5:.1f}" font-size="9.5" text-anchor="end" fill="#dc2626">PyTorch CPU loop (~1,800 us)</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh_p}" stroke="#111827" stroke-width="1.2"/>')
    lines.append(f'<line x1="{bx0}" y1="{by0 + bh_p}" x2="{bx0 + bw_p}" y2="{by0 + bh_p}" stroke="#111827" stroke-width="1.2"/>')

    pts_b = []
    for i, b in enumerate(benches):
        xx = bx0 + 24 + (i / max(1, len(benches) - 1)) * (bw_p - 48)
        yy = yb_log(b["us_per_agent_step"])
        pts_b.append(f"{xx:.1f},{yy:.1f}")
        lines.append(f'<text x="{xx:.1f}" y="{by0 + bh_p + 16:.1f}" font-size="10" text-anchor="middle" fill="#374151">{b["M_parallel_streams"]}</text>')
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{" ".join(pts_b)}"/>')
    for i, b in enumerate(benches):
        xx = bx0 + 24 + (i / max(1, len(benches) - 1)) * (bw_p - 48)
        yy = yb_log(b["us_per_agent_step"])
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="#2563eb" stroke="#ffffff" stroke-width="1"/>')
        if i in (0, 2, 4):
            lines.append(f'<text x="{xx:.1f}" y="{yy - 8:.1f}" font-size="9.5" font-weight="700" text-anchor="middle" fill="#1e40af">{b["us_per_agent_step"]:.2f}us</text>')
    lines.append(f'<text x="{bx0 + bw_p/2:.1f}" y="{by0 + bh_p + 34:.1f}" font-size="10.5" text-anchor="middle" fill="#374151">Parallel Agent Streams (M)</text>')

    # --- Panel C (x=755..1090): 1,000-Day Simulated BCI Drift ---
    cx0, cy0, cw, ch = 755, 82, 330, 255
    lines.append(f'<text x="{cx0}" y="{cy0 - 10}" font-size="12.5" font-weight="700" fill="#111827">C. 1,000-Day Simulated Chronic BCI Drift</text>')

    def yc(v):
        return cy0 + ch * (1.0 - max(0.0, min(1.0, (v - 45.0) / 57.0)))

    for tk in [50, 60, 70, 80, 90, 100]:
        yy = yc(tk)
        dash = ' stroke-dasharray="3,3" stroke="#ef4444"' if tk == 50 else ' stroke="#e5e7eb"'
        lines.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cw}" y2="{yy:.1f}"{dash} stroke-width="1"/>')
        lines.append(f'<text x="{cx0 - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#374151">{tk}%</text>')
    lines.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0 + ch}" stroke="#111827" stroke-width="1.2"/>')
    lines.append(f'<line x1="{cx0}" y1="{cy0 + ch}" x2="{cx0 + cw}" y2="{cy0 + ch}" stroke="#111827" stroke-width="1.2"/>')

    # v3.1 10x100-day bins mean across n=3 blind seeds
    bins_mean = [
        sum(r["day_bins_end_acc"][bi] for r in dbci["v31_1000days"]) / len(dbci["v31_1000days"])
        for bi in range(10)
    ]
    pts_c = []
    for bi, val in enumerate(bins_mean):
        xx = cx0 + 18 + (bi / 9.0) * (cw - 36)
        yy = yc(val)
        pts_c.append(f"{xx:.1f},{yy:.1f}")
        if bi in (0, 2, 4, 6, 9):
            lines.append(f'<text x="{xx:.1f}" y="{cy0 + ch + 16:.1f}" font-size="9.5" text-anchor="middle" fill="#374151">D{(bi+1)*100}</text>')
    lines.append(f'<polyline fill="none" stroke="#059669" stroke-width="2.6" points="{" ".join(pts_c)}"/>')
    for bi, val in enumerate(bins_mean):
        xx = cx0 + 18 + (bi / 9.0) * (cw - 36)
        lines.append(f'<circle cx="{xx:.1f}" cy="{yc(val):.1f}" r="3.5" fill="#059669" stroke="#ffffff" stroke-width="0.8"/>')
    lines.append(f'<text x="{cx0 + cw - 8}" y="{yc(bins_mean[-1]) - 9:.1f}" font-size="10" font-weight="700" text-anchor="end" fill="#047857">v3.1 H=32 (1,000d): {bins_mean[-1]:.1f}%</text>')

    # Plot 100-day baseline Q1 -> Q4 markers on the left (Day 25 -> Day 100)
    base_plot = [
        ("frozen_enc_gru_cbp_ce", "GRU+CBP (100d)", "#d97706"),
        ("frozen_enc_ppo_gru_rl", "PPO-GRU (100d)", "#dc2626"),
        ("frozen_enc_gru_sp_ce", "GRU+S&P (100d)", "#7c3aed"),
        ("frozen_enc_gru_plain_ce", "Plain GRU (100d)", "#6b7280"),
    ]
    leg_y = cy0 + 118
    for bkey, blbl, bcol in base_plot:
        b = dbci["baselines_100days"][bkey]
        q1m, q4m = b["q1"]["mean"], b["q4"]["mean"]
        x1, x2 = cx0 + 10, cx0 + 50
        lines.append(f'<line x1="{x1:.1f}" y1="{yc(q1m):.1f}" x2="{x2:.1f}" y2="{yc(q4m):.1f}" stroke="{bcol}" stroke-width="2.2"/>')
        lines.append(f'<circle cx="{x2:.1f}" cy="{yc(q4m):.1f}" r="3.2" fill="{bcol}"/>')
        lines.append(f'<line x1="{cx0 + 135}" y1="{leg_y}" x2="{cx0 + 151}" y2="{leg_y}" stroke="{bcol}" stroke-width="2.2"/>')
        lines.append(f'<text x="{cx0 + 157}" y="{leg_y + 3.5}" font-size="9.5" fill="#111827">{esc(blbl)}: {q1m:.0f}% -&gt; {q4m:.1f}%</text>')
        leg_y += 17

    lines.append(f'<text x="{cx0 + cw/2:.1f}" y="{cy0 + ch + 34:.1f}" font-size="10.5" text-anchor="middle" fill="#374151">Simulated Chronic Drift Day (100-Day Bins)</text>')
    lines.append('</svg>')

    out = FIG_DIR / "fig4_stage2_v31_scaling_gpu_bci.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    make_figure2_ablation_2x2()
    make_figure3_continual_plasticity()
    make_figure4_stage2_v31()
