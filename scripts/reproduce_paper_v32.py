"""
Single Master Reproduction Script for the Frozen v3.2 Paper (Item 5).

Regenerates EVERY quantitative paper result from scratch using the current Python environment,
archives the fresh JSONs into `results/repro_clean_v32/` (isolated from the sealed reference JSONs),
and runs an automated numerical match audit confirming every headline number matches within tolerance.

Usage:
  python scripts/reproduce_paper_v32.py                 # Full clean-environment regeneration + verification
  python scripts/reproduce_paper_v32.py --verify-only   # Re-verify existing repro_clean_v32/ against results/
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPRO_DIR = RESULTS / "repro_clean_v32"

# Exact ordered pipeline of scripts that regenerate every paper table from scratch (using blind seeds & locked configs)
PIPELINE = [
    ("v32_core_100_300", "scripts/cleanup_step1_5_7_v32_core_suite.py", "cleanup_v32_core_10seed_blind10001.json",
     ["ckpt_v32_partA.jsonl", "ckpt_v32_partB.jsonl", "ckpt_v32_partC.jsonl"]),
    ("v32_eff_and_1x_abl", "scripts/final_fix3_v32_eff_and_1x_ablations.py", "final_fix3_v32_eff_and_1x_ablations_blind10001.json", []),
    ("v32_long_delay", "scripts/cleanup_step8_long_delay_curriculum.py", "cleanup_step8_long_delay_curriculum.json", []),
    ("routed_gru_core", "scripts/cleanup_routed_gru_columns.py", "cleanup_routed_gru_columns_blind10001.json",
     ["ckpt_routed_gru_xor100.jsonl"]),
    ("step4_budget", "scripts/cleanup_step4_budget_sweep.py", "cleanup_step4_budget_sweep_blind10001.json",
     ["ckpt_step4_budget_sweep.jsonl"]),
    ("step4b_800eval", "scripts/cleanup_step4b_800eval_and_replay_arm.py", "cleanup_step4b_800eval_replay_blind10001.json",
     ["ckpt_step4b_800eval.jsonl"]),
    ("step4c_ce_wide", "scripts/cleanup_step4c_ce_retune_and_compute.py", "cleanup_step4c_ce_wide_and_compute_blind10001.json",
     ["ckpt_step4c_ce_wide.jsonl"]),
    ("xor100_gru_sweep", "scripts/final_fix2_xor100_gru_budget_sweep.py", "final_fix2_xor100_gru_budget_sweep_blind10001.json",
     ["ckpt_final_fix2_xor100_gru.jsonl"]),
    ("fresh_eeg_s51_s109", "scripts/cleanup_step6_fresh_eeg_s51_s109.py", "cleanup_step6_fresh_eeg_s51_s109_blind10101.json", []),
]


def _get_path(d, keys):
    cur = d
    for k in keys:
        cur = cur[k]
    return float(cur)


# Every headline paper metric audited automatically between reference (`results/`) and clean rerun (`results/repro_clean_v32/`)
CHECKS = [
    ("v3.2 H=38 8-Rule 1x (800-trial)", "cleanup_step4b_800eval_replay_blind10001.json", ["v32_H38_curve_800eval", "4800", "mean"]),
    ("v3.2 H=38 8-Rule 2x (800-trial)", "cleanup_step4b_800eval_replay_blind10001.json", ["v32_H38_curve_800eval", "9600", "mean"]),
    ("v3.2 H=1 Wide 1.12M (800-trial)", "cleanup_step4b_800eval_replay_blind10001.json", ["size_controls_800eval", "v32_H1_wide_1M", "acc", "mean"]),
    ("GRU-Cols 1-bit RL 1x no-replay", "cleanup_step4b_800eval_replay_blind10001.json", ["gru_cols_800eval", "noreplay", "1bit_rl", "1x", "mean"]),
    ("GRU-Cols 1-bit RL 48x no-replay", "cleanup_step4b_800eval_replay_blind10001.json", ["gru_cols_800eval", "noreplay", "1bit_rl", "48x", "mean"]),
    ("GRU-Cols 1-bit RL 16x 4-pass", "cleanup_step4b_800eval_replay_blind10001.json", ["gru_cols_800eval", "replay4", "1bit_rl", "16x", "mean"]),
    ("GRU-Cols 1-bit RL 48x 4-pass", "cleanup_step4b_800eval_replay_blind10001.json", ["gru_cols_800eval", "replay4", "1bit_rl", "48x", "mean"]),
    ("GRU-Cols CE wide 16x 1-pass", "cleanup_step4c_ce_wide_and_compute_blind10001.json", ["blind_800eval_ce_wide", "1pass", "budgets", "16x", "mean"]),
    ("GRU-Cols CE wide 48x 1-pass", "cleanup_step4c_ce_wide_and_compute_blind10001.json", ["blind_800eval_ce_wide", "1pass", "budgets", "48x", "mean"]),
    ("GRU-Cols CE wide 16x 4-pass", "cleanup_step4c_ce_wide_and_compute_blind10001.json", ["blind_800eval_ce_wide", "4pass", "budgets", "16x", "mean"]),
    ("GRU-Cols CE wide 48x 4-pass", "cleanup_step4c_ce_wide_and_compute_blind10001.json", ["blind_800eval_ce_wide", "4pass", "budgets", "48x", "mean"]),
    ("v3.2 H=32 100-Shift Q4", "cleanup_v32_core_10seed_blind10001.json", ["part_c_continual_100_300", "v32_H32_100sh", "q4", "mean"]),
    ("v3.2 H=32 300-Shift Q4", "cleanup_v32_core_10seed_blind10001.json", ["part_c_continual_100_300", "v32_H32_300sh", "q4", "mean"]),
    ("GRU+CBP 100-Shift Q4", "cleanup_v32_core_10seed_blind10001.json", ["part_c_continual_100_300", "cbp_100sh", "q4", "mean"]),
    ("v3.2 8-Rule Eff Ablation no_latch 2x", "final_fix3_v32_eff_and_1x_ablations_blind10001.json", ["part_a_8rule_efficiency_ablations", "no_latch", "2x_1200", "mean"]),
    ("v3.2 8-Rule Eff Ablation no_hab_ltd 2x", "final_fix3_v32_eff_and_1x_ablations_blind10001.json", ["part_a_8rule_efficiency_ablations", "no_hab_ltd", "2x_1200", "mean"]),
    ("v3.2 Single-Model 1.0x full 1x", "final_fix3_v32_eff_and_1x_ablations_blind10001.json", ["part_b_single_model_ablations_45x_and_10x", "1.0x", "full_v32", "1x", "mean"]),
    ("v3.2 Single-Model 1.0x no_sst 1x", "final_fix3_v32_eff_and_1x_ablations_blind10001.json", ["part_b_single_model_ablations_45x_and_10x", "1.0x", "no_sst", "1x", "mean"]),
    ("XOR-100 GRU-Cols 1-bit RL 48x Q4", "final_fix2_xor100_gru_budget_sweep_blind10001.json", ["gru_cols_sweep", "gru_cols_1bit_rl_replay4_48x", "q4", "mean"]),
    ("XOR-100 GRU-Cols CE 48x Q4", "final_fix2_xor100_gru_budget_sweep_blind10001.json", ["gru_cols_sweep", "gru_cols_ce_replay4_48x", "q4", "mean"]),
    ("Fresh EEG S51-109 P2 v3.2 Q4", "cleanup_step6_fresh_eeg_s51_s109_blind10101.json", ["p2_100shift_pure_48d", "v32_H1", "q4", "mean"]),
    ("Fresh EEG S51-109 P3 per_session ZS_sav", "cleanup_step6_fresh_eeg_s51_s109_blind10101.json", ["p3_revisit_100shift", "per_session_128d", "v32_H48", "zs_sav", "mean"]),
    ("Fresh EEG S51-109 P3 shared_48d H=1 Q4", "cleanup_routed_gru_columns_blind10001.json", ["eeg_shared48d_h1_and_purity", "v32_H1_shared_48d", "q4", "mean"]),
]


def verify(ref_dir: Path, new_dir: Path, tol: float = 0.05):
    rows = []
    all_ok = True
    print("\n" + "=" * 108, flush=True)
    print(f"AUTOMATED REPRODUCIBILITY MATCH AUDIT (tol = +/-{tol:.2f} pct pts)", flush=True)
    print("=" * 108, flush=True)
    for label, fn, keys in CHECKS:
        p_ref = ref_dir / fn
        p_new = new_dir / fn
        if not p_ref.exists() or not p_new.exists():
            rows.append({"metric": label, "status": "MISSING", "file": fn})
            all_ok = False
            print(f"  [MISSING] {label:42s} ({fn})", flush=True)
            continue
        v_ref = _get_path(json.loads(p_ref.read_text(encoding="utf-8")), keys)
        v_new = _get_path(json.loads(p_new.read_text(encoding="utf-8")), keys)
        diff = round(v_new - v_ref, 4)
        ok = abs(diff) <= tol
        if not ok:
            all_ok = False
        rows.append({"metric": label, "ref": v_ref, "repro": v_new, "diff": diff, "match": ok})
        st = "MATCH" if ok else "DIFF "
        print(f"  [{st}] {label:42s} ref={v_ref:6.2f}%  repro={v_new:6.2f}%  diff={diff:+6.3f}%", flush=True)
    report = {"all_matched": all_ok, "tolerance_pct": tol, "checks": rows}
    (new_dir / "REPRO_MATCH_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nOVERALL REPRODUCIBILITY AUDIT: {'PASS (EXACT MATCH)' if all_ok else 'CHECK DIFFERENCES'}", flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()

    REPRO_DIR.mkdir(parents=True, exist_ok=True)
    ref_backup = RESULTS / "_sealed_ref_v32"

    if args.verify_only:
        ok = verify(ref_backup if ref_backup.exists() else RESULTS, REPRO_DIR, tol=args.tol)
        sys.exit(0 if ok else 1)

    # Snapshot every sealed reference JSON BEFORE regenerating so nothing is ever lost
    ref_backup.mkdir(parents=True, exist_ok=True)
    for _, _, out_json, _ in PIPELINE:
        src = RESULTS / out_json
        if src.exists() and not (ref_backup / out_json).exists():
            shutil.copy2(src, ref_backup / out_json)

    t_all = time.time()
    timings = {}
    for name, script_rel, out_json, ckpts in PIPELINE:
        print("\n" + "#" * 108, flush=True)
        print(f"# REPRODUCING STAGE: {name} ({script_rel})", flush=True)
        print("#" * 108, flush=True)
        # Clear checkpoints so regeneration is 100% from scratch (zero cached jobs!)
        for ck in ckpts:
            p_ck = RESULTS / ck
            if p_ck.exists():
                p_ck.unlink()
        t0 = time.time()
        cmd = [sys.executable, "-u", str(ROOT / script_rel)]
        res = subprocess.run(cmd, cwd=str(ROOT))
        dt = round(time.time() - t0, 1)
        timings[name] = dt
        if res.returncode != 0:
            print(f"ERROR: Stage {name} exited with code {res.returncode}", flush=True)
            sys.exit(res.returncode)
        shutil.copy2(RESULTS / out_json, REPRO_DIR / out_json)
        print(f"# FINISHED {name} in {dt}s -> copied to {REPRO_DIR / out_json}", flush=True)

    # Restore sealed reference JSONs if desired? Keep regenerated outputs in REPRO_DIR and verify against ref_backup!
    (REPRO_DIR / "repro_timings.json").write_text(json.dumps({"timings_s": timings, "total_s": round(time.time() - t_all, 1)}, indent=2), encoding="utf-8")
    ok = verify(ref_backup, REPRO_DIR, tol=args.tol)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
