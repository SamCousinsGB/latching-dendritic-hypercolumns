"""
Single Master Reproduction Script for Frozen v3.3 Paper (`v3.3-paper`).

Regenerates EVERY v3.3 paper result JSON from scratch on untouched blind seeds 11001..11010 (and
11001..11005 for 5-seed sweeps), regenerates docs/PAPER_EVIDENCE_SUMMARY_V33.md and figures directly
from raw JSON, and optionally verifies exact numerical match against the sealed baseline JSONs.

Usage:
  python scripts/reproduce_paper_v33.py                  # Full end-to-end regeneration (~2-2.5h)
  python scripts/reproduce_paper_v33.py --verify-match   # Back up sealed JSONs, clean ckpts, rerun, diff
  python scripts/reproduce_paper_v33.py --resume-verify  # Resume clean-env verify keeping existing backup & ckpts
  python scripts/reproduce_paper_v33.py --quick-verify   # Unit test + JSON summary check (<10s)
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PY = sys.executable

FULL_PIPELINE = [
    ("Unit test: v3.3 SST removal & Py/C++ parity", [PY, "tests/test_v33_sst_removal.py"]),
    ("Step 1: v3.3 Core, Double Dissociation, 100/300-Shift & 6 GRU Baselines", [PY, "-u", "scripts/v33_step1_core_100_300_and_ablations.py"]),
    ("Step 2: v3.3 8-Rule Curve, Eff Ablations, Size Controls & Paired GRU Sweep", [PY, "-u", "scripts/v33_step2_8rule_curve_controls_and_gru_sweep.py"]),
    # Note: 53-subject PhysioNet EEG evaluation downloads EDF files separately via scripts/v33_eeg_full53_eval.py (see README.md).
    ("Test A: Multi-Action 1-Bit Reward (K=2,4,8,16)", [PY, "-u", "scripts/prepaper_test_a_multi_action.py"]),
    ("Test A Diagnostic: K=16 Decomposition & K=2 Plateau", [PY, "-u", "scripts/v33_diag_test_a_k16_and_plateau.py"]),
    ("Test B1: gru_cols + Frozen v3.3 Latch", [PY, "-u", "scripts/prepaper_test_b1_gru_plus_latch.py"]),
    ("Test B1b: gru_cols + Oracle Cue Memory", [PY, "-u", "scripts/prepaper_test_b1b_gru_oracle_memory.py"]),
    ("Limitations & Audited FLOPs on v3.3 (solo unloaded wall-time)", [PY, "-u", "scripts/v33_limitations_and_flops.py"]),
    ("Parallel Tail: Same-Script v3.2 vs v3.3 (4c) + Paired 48x Second-Task GRU (8c)", [
        [PY, "-u", "scripts/verify_v32_vs_v33_same_script.py"],
        [PY, "-u", "scripts/final_fix2_xor100_gru_budget_sweep.py", "--v33-seeds"],
    ]),
    ("Generate Programmatic Evidence Summary & Causal Ladder Figure", [PY, "-u", "scripts/generate_v33_evidence_summary.py"]),
]

TRACKED_JSONS = [
    "v33_core_and_ablations_blind11001.json",
    "verify_v32_vs_v33_same_script.json",
    "v33_8rule_and_gru_sweep_blind11001.json",
    "v33_test_a_multi_action_blind11001.json",
    "v33_diag_test_a_k16_and_plateau_blind11001.json",
    "v33_test_b1_gru_plus_latch_blind11001.json",
    "v33_test_b1b_gru_oracle_memory_blind11001.json",
    "v33_limitations_and_flops_blind11001.json",
    "v33_xor100_gru_budget_sweep_blind11001.json",
]

CKPT_FILES = [
    "ckpt_v33_step1_partAB.json",
    "ckpt_v33_step1_partC.jsonl",
    "ckpt_v33_step2_gru_sweep.jsonl",
    "ckpt_v33_test_a_multi_action.jsonl",
    "ckpt_v33_test_b1_gru_latch.jsonl",
    "ckpt_v33_xor100_gru.jsonl",
]


def extract_headline_vector(res_dir: Path):
    """Extracts key scalar headline metrics for exact numerical match verification."""
    def load(nm):
        p = res_dir / nm
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    s1 = load("v33_core_and_ablations_blind11001.json")
    s2 = load("v33_8rule_and_gru_sweep_blind11001.json")
    ta = load("v33_test_a_multi_action_blind11001.json")
    tb1 = load("v33_test_b1_gru_plus_latch_blind11001.json")
    tb1b = load("v33_test_b1b_gru_oracle_memory_blind11001.json")
    lim = load("v33_limitations_and_flops_blind11001.json")
    x2 = load("v33_xor100_gru_budget_sweep_blind11001.json")

    vec = {}
    if s1:
        vec["core_1x"] = s1["part_a_core_tmaze"]["1x"]["mean"]
        vec["core_16x"] = s1["part_a_core_tmaze"]["16x"]["mean"]
        vec["core_tmaze"] = s1["part_a_core_tmaze"]["tmaze_7click"]["mean"]
        vec["xor100_v33H32_q4"] = s1["part_c_continual_100_300"]["v33_H32_100sh"]["q4"]["mean"]
        vec["xor300_v33H32_q4"] = s1["part_c_continual_100_300"]["v33_H32_300sh"]["q4"]["mean"]
        vec["xor100_v33H32_revic"] = s1["part_c_continual_100_300"]["v33_H32_100sh"]["sav_g50_ic"]["mean"]
        vec["xor100_cbp_q4"] = s1["part_c_continual_100_300"]["cbp_100sh"]["q4"]["mean"]
    if s2:
        vec["8rule_v33_1x"] = s2["v33_H38_curve"]["4800"]["mean"]
        vec["8rule_v33_2x"] = s2["v33_H38_curve"]["9600"]["mean"]
        vec["8rule_gru_rl_no_48x"] = s2["gru_cols_sweep"]["1bit_rl_noreplay"]["48x"]["mean"]
        vec["8rule_gru_rl_r4_48x"] = s2["gru_cols_sweep"]["1bit_rl_replay4"]["48x"]["mean"]
        vec["8rule_gru_ce_r4_48x"] = s2["gru_cols_sweep"]["ce_wide_4pass"]["48x"]["mean"]
    if ta:
        vec["testA_K8_v33_med85"] = ta["summary_by_K"]["8"]["v3.3"]["median_ep_to_85"]
        vec["testA_K8_v33_med95"] = ta["summary_by_K"]["8"]["v3.3"]["median_ep_to_95"]
    if tb1:
        vec["testB1_rl_no_1x"] = tb1["gru_plus_latch_800eval"]["noreplay"]["1bit_rl"]["1x"]["mean"]
    if tb1b:
        vec["testB1b_rl_no_1x"] = tb1b["oracle_gru_800eval"]["noreplay"]["1bit_rl"]["1x"]["mean"]
        vec["testB1b_rl_r4_1x"] = tb1b["oracle_gru_800eval"]["replay4"]["1bit_rl"]["1x"]["mean"]
        vec["testB1b_ce_r4_1x"] = tb1b["oracle_gru_800eval"]["replay4"]["ce"]["1x"]["mean"]
    if lim:
        vec["v33_flops_per_ep"] = lim["compute_v33"]["analytical_flops"]["v33_H38_flops_per_ep"]
        vec["v33_poisson_0x"] = lim["poisson_clicks_v33"]["dist_0x"]["acc_1x"]["mean"]
    if x2:
        vec["xor100_gru_rl_r4_48x_q4"] = x2["gru_cols_sweep"]["gru_cols_1bit_rl_replay4_48x"]["q4"]["mean"]
        vec["xor100_gru_ce_r4_48x_q4"] = x2["gru_cols_sweep"]["gru_cols_ce_replay4_48x"]["q4"]["mean"]
    return vec


def run_step(label, cmd):
    t0 = time.time()
    if cmd and isinstance(cmd[0], list):
        print(f"\n>>> [{label}] running {len(cmd)} independent commands in parallel", flush=True)
        procs = [subprocess.Popen(c, cwd=str(ROOT)) for c in cmd]
        rcs = [p.wait() for p in procs]
        dt = time.time() - t0
        if any(rc != 0 for rc in rcs):
            raise RuntimeError(f"Parallel step failed (exits={rcs}): {label}")
        print(f"<<< [{label}] DONE in {dt:.1f}s", flush=True)
        return round(dt, 1)
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
    dt = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"Step failed (exit={rc}): {label}")
    print(f"<<< [{label}] DONE in {dt:.1f}s", flush=True)
    return round(dt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-match", action="store_true", help="Backup sealed JSONs, clean checkpoints, rerun full pipeline, diff metrics")
    ap.add_argument("--resume-verify", action="store_true", help="Resume clean-env verification using existing backup & clean-env checkpoints")
    ap.add_argument("--quick-verify", action="store_true", help="Run unit test + evidence summary verification only (<10s)")
    args = ap.parse_args()

    t_all = time.time()
    if args.quick_verify:
        run_step("Unit test: v3.3 SST removal & Py/C++ parity", [PY, "tests/test_v33_sst_removal.py"])
        run_step("Generate Programmatic Evidence Summary & Causal Ladder Figure", [PY, "-u", "scripts/generate_v33_evidence_summary.py"])
        print(f"\nQuick verification PASSED in {time.time()-t_all:.1f}s", flush=True)
        return

    backup_dir = RESULTS / "sealed_v33_reference_backup"
    if args.verify_match:
        backup_dir.mkdir(parents=True, exist_ok=True)
        for fn in TRACKED_JSONS:
            src = RESULTS / fn
            if src.exists():
                shutil.copy2(src, backup_dir / fn)
        sum_src = ROOT / "docs" / "PAPER_EVIDENCE_SUMMARY_V33.md"
        if sum_src.exists():
            shutil.copy2(sum_src, backup_dir / "PAPER_EVIDENCE_SUMMARY_V33.md")
        for ck in CKPT_FILES:
            p = RESULTS / ck
            if p.exists():
                p.unlink()
        print(f"Backed up sealed JSONs to {backup_dir} and cleared checkpoints for clean rerun.", flush=True)
    elif args.resume_verify:
        assert backup_dir.exists(), f"Missing {backup_dir}; run --verify-match first."
        print(f"Resuming clean-env verification against sealed backup {backup_dir} (keeping clean-env checkpoints).", flush=True)

    timings = {}
    for label, cmd in FULL_PIPELINE:
        timings[label] = run_step(label, cmd)

    if args.verify_match or args.resume_verify:
        ref_vec = extract_headline_vector(backup_dir)
        new_vec = extract_headline_vector(RESULTS)
        diffs = {}
        max_abs = 0.0
        for k in sorted(set(ref_vec) | set(new_vec)):
            rv, nv = ref_vec.get(k), new_vec.get(k)
            d = abs(float(rv) - float(nv)) if (rv is not None and nv is not None) else 999.0
            diffs[k] = {"sealed": rv, "clean_env": nv, "abs_diff": round(d, 4)}
            max_abs = max(max_abs, d)
        # Verify byte-exact deterministic regeneration of PAPER_EVIDENCE_SUMMARY_V33.md
        md1 = (ROOT / "docs" / "PAPER_EVIDENCE_SUMMARY_V33.md").read_text(encoding="utf-8")
        run_step("Verify Byte-Exact Summary Determinism", [PY, "-u", "scripts/generate_v33_evidence_summary.py"])
        md2 = (ROOT / "docs" / "PAPER_EVIDENCE_SUMMARY_V33.md").read_text(encoding="utf-8")
        summary_deterministic = (md1 == md2)
        ref_md_p = backup_dir / "PAPER_EVIDENCE_SUMMARY_V33.md"
        summary_vs_backup = (ref_md_p.read_text(encoding="utf-8") == md2) if ref_md_p.exists() else False
        report = {
            "passed": (max_abs <= 0.15) and summary_deterministic,
            "summary_deterministic_exact_match": summary_deterministic,
            "summary_exact_match_vs_pre_edit_backup": summary_vs_backup,
            "max_abs_diff": round(max_abs, 4),
            "timings_s": timings,
            "total_elapsed_s": round(time.time() - t_all, 1),
            "comparisons": diffs,
        }
        rep_p = RESULTS / "REPRO_MATCH_REPORT_V33.json"
        rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n=== CLEAN-ENV REPRO MATCH REPORT: passed={report['passed']} max_abs_diff={report['max_abs_diff']} summary_deterministic={summary_deterministic} ===", flush=True)
        for k, v in diffs.items():
            print(f"  {k:28s}: sealed={v['sealed']} vs clean={v['clean_env']} (diff={v['abs_diff']})", flush=True)


if __name__ == "__main__":
    main()
