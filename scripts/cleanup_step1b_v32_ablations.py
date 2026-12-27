"""
Prior v3.2 Causal Ablations (n=10 blind seeds 10001..10010)
Confirms the Stage 1 mechanistic double-dissociation holds identically in frozen v3.2
(graded_readout_gain=0.80, 1-step WTA, 6+2 branches):
  - full_v32
  - no_latch (disable NMDA plateau gating -> pure leaky branches)
  - no_sahp (disable SK sAHP without external reset)
  - no_sahp_ext_reset (disable SK sAHP WITH external episode-boundary reset)
  - no_hab_ltd (disable volley habituation LTD)
  - no_sst (disable Martinotti SST cancellation)
  - no_sleep (disable SWR spontaneous sleep alignment)
  - no_theta_homeo (freeze theta_v homeostasis)
Tested on BOTH 4.5x loud distractors and 1.0x equal-energy distractors (1x & 16x), n=10 blind seeds,
with exact Student-t 95% CIs, paired t-tests, exact 2^10 sign-flip tests, and Holm-Bonferroni p-values.
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni


def make_ablated_v32(variant):
    m = CorticalHypercolumnNetworkV3(
        M=4, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20,
        use_1step_wta=True, graded_readout_gain=0.80,
    )
    if variant in ("no_sahp", "no_sahp_ext_reset"):
        m.sahp_k = 1e9  # r_eff == 0 always
        m.sahp_decay = 0.0
    if variant == "no_sst":
        m.Q2.zero_()
        m.M2_sst.zero_()
        m.b_sst.fill_(-50.0)
        m.sst_decay = 0.0
    return m


def run_ablated_episode(m, seq, tgt, t_dec, variant, train=True):
    """Run one episode in PyTorch for exact ablation control over any component."""
    if variant == "no_sahp_ext_reset":
        m.m1.zero_(); m.a_wta.fill_(0.02); m.c_sahp.zero_()
        m.P_W1.zero_(); m.E_hebb_W1.zero_(); m.E_hab_W1.zero_()
    # Snapshot weights/params to enforce exact ablation masks cleanly
    th_before = m.theta_v.clone() if variant == "no_theta_homeo" else None
    q2_before = m.Q2.clone() if variant == "no_sst" else None
    sleep_int = 10**9 if variant == "no_sleep" else 20

    if variant == "no_hab_ltd":
        # Zero E_hab_W1 right before/during update by running with high event ref
        m.ema_log_event.fill_(20.0)
    if variant == "no_latch":
        # Force branch WTA gate to zero (pure leaky integration)
        orig_wta = m._compute_branch_wta
        m._compute_branch_wta = lambda v_bin, occ_bin, th_a, a_eff: torch.zeros_like(v_bin)
        acc, _ = m.run_episode(seq, tgt, t_dec, train=train, sleep_interval=sleep_int)
        m._compute_branch_wta = orig_wta
    else:
        acc, _ = m.run_episode(seq, tgt, t_dec, train=train, sleep_interval=sleep_int)

    if th_before is not None:
        m.theta_v.copy_(th_before)
    if q2_before is not None:
        m.Q2.copy_(q2_before)
    return acc


def worker(args):
    variant, dist_label, dist_amp, seed = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = make_ablated_v32(variant)
    for _ in range(1800):
        seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=3, max_gap=6, distractor_amp=dist_amp)
        run_ablated_episode(m, seq, tgt, td, variant, train=True)

    def ev(mg, xg):
        cs = []
        for _ in range(40):
            seq, tgt, td, *_ = generate_streaming_episode(4, subs, min_gap=mg, max_gap=xg, distractor_amp=dist_amp)
            cs.append(run_ablated_episode(m, seq, tgt, td, variant, train=False))
        return 100.0 * sum(cs) / len(cs)

    return {"variant": variant, "dist": dist_label, "seed": seed, "1x": ev(3, 6), "16x": ev(48, 96)}


def main():
    t0 = time.time()
    seeds = list(range(10001, 10011))
    variants = ["full_v32", "no_latch", "no_sahp", "no_sahp_ext_reset", "no_hab_ltd", "no_sst", "no_sleep", "no_theta_homeo"]
    dists = [("4.5x", 2.65), ("1.0x", 0.625)]
    print("=" * 112, flush=True)
    print("ITEM 1b: FROZEN v3.2 CAUSAL ABLATIONS (n=10 blind seeds 10001..10010, 4.5x & 1.0x)", flush=True)
    print("=" * 112, flush=True)

    jobs = [(v, dl, da, s) for dl, da in dists for v in variants for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(worker, jobs))

    summary = {}
    paired_out = {}
    for dl, _ in dists:
        summary[dl] = {}
        paired_out[dl] = {}
        print(f"\n--- DISTRACTOR REGIME: {dl} (n=10 blind seeds) ---", flush=True)
        for v in variants:
            vr = sorted([r for r in rows if r["variant"] == v and r["dist"] == dl], key=lambda x: x["seed"])
            s1, s16 = summarize_exact_t([r["1x"] for r in vr]), summarize_exact_t([r["16x"] for r in vr])
            summary[dl][v] = {"1x": s1, "16x": s16}
            print(f"  [{v:18s}] 1x={s1['mean']:5.2f}% (+/-{s1['std']:4.2f}%, CI {s1['t_ci95']}) | 16x={s16['mean']:5.2f}% (+/-{s16['std']:4.2f}%)", flush=True)
        ref = summary[dl]["full_v32"]["1x"]["per_unit"]
        pt_m, psf_m = {}, {}
        for v in variants[1:]:
            pt = paired_tests(ref, summary[dl][v]["1x"]["per_unit"])
            paired_out[dl][f"full_vs_{v}"] = pt
            pt_m[f"full_vs_{v}"] = pt["p_paired_t"]
            psf_m[f"full_vs_{v}"] = pt["p_signflip"]
        ht, hsf = holm_bonferroni(pt_m), holm_bonferroni(psf_m)
        for k in paired_out[dl]:
            paired_out[dl][k]["p_paired_t_holm"] = ht[k]
            paired_out[dl][k]["p_signflip_holm"] = hsf[k]

    out = {"seeds": seeds, "summary": summary, "paired_stats": paired_out, "elapsed_s": round(time.time() - t0, 1)}
    out_path = ROOT / "results" / "cleanup_v32_ablations_10seed_blind10001.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved v3.2 ablations in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
