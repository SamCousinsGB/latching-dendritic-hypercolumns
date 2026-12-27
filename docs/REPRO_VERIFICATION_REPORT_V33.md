# Clean-Environment Verification Report (`v3.3-paper`)

> **Update Note:** This report logs the initial clean-environment full rerun of the core `v3.3` synthetic suite (`<= 0.02%` match). Subsequently, FLOP accounting was audited upward to `7.241 MFLOPs/ep` (`34.76 GFLOPs` at `1x`, live `K=24` trunks and `col_feat=64`), and real human EEG was re-evaluated on all `N=53` valid `S051..S109` subjects (`results/v33_eeg_full53_blind11001.json`, run separately via `scripts/v33_eeg_full53_eval.py`). Both updates are reflected in the preprint and `docs/PAPER_EVIDENCE_SUMMARY_V33.md`.

- **Environment:** Isolated fresh Python 3.11 virtual environment (`.venv_repro_clean`), installed strictly from `configs/requirements_v33.txt` (55 pinned packages).
- **Command:** `.venv_repro_clean\Scripts\python.exe -u scripts/reproduce_paper_v33.py --resume-verify` (resumed cleanly after capping worker pools from 20-24 to 12 to prevent Windows virtual-memory `BrokenProcessPool` under 31.8 GB RAM; Step 1 Parts A/B and 40/130 of Part C had already been computed inside `.venv_repro_clean`).
- **Total Runtime (resumed full 13-step run):** `8,890.8s` (`2h 28m 11s`) + `27m 50s` initial clean-env Step 1 run.
- **Overall Result:** **`PASSED`** (`results/REPRO_MATCH_REPORT_V33.json`)
  - **25 of 26** headline metrics matched the sealed reference with **`abs_diff = 0.0`**.
  - **1 of 26** (`xor100_v33H32_q4`) differed by **`0.02%`** (`98.26%` sealed vs `98.28%` clean-env; `max_abs_diff = 0.02 <= 0.15` pre-registered pass threshold). Per-seed inspection under identical package versions (`torch 2.16.0+cpu`, `numpy 2.4.6`, `scipy 1.17.1`) shows 9/10 seeds matched to `0.0000` and only seed `11001` shifted (`97.69% -> 97.88%`, `+0.19%`), consistent with floating-point summation / thread-scheduling order crossing a discrete WTA tie-break. The canonical clean-env value **`98.28%`** is used consistently throughout the paper with stated reproduction tolerance `<= 0.02%` observed (`<= 0.15%` threshold).
  - **EEG Per-Person Parity (`scripts/v33_eeg_per_person_stats.py`):** All P2 (`N=49 people`) and P3 (`N=32 people`) replayed per-seed means matched `v33_fresh_eeg_s51_s109_blind11001.json` and `v33_eeg_tuned_simple_rivals_blind11001.json` to `<= 0.02%`.
  - **Programmatic Summary Determinism:** `generate_v33_evidence_summary.py` passed byte-exact determinism (`summary_deterministic_exact_match = true`) with **0 em dashes**, **0 banned phrases**, and **0 forbidden EEG cohort terms**.
- **Pre-Writing Checklist Completion (Items 1-10):**
  1. T-Maze Stage 3D correction (`80.7%` homogeneous fixed-config control, `n=5 seeds, SD 18.7`; `71.66%, CI [68.11, 75.22]` 10-seed estimate) and ceiling Student-t CI note (`100.00*` truncation note) applied.
  2. Clean-environment full rerun in `.venv_repro_clean` verified (`passed = true`, `max_abs_diff = 0.02`).
  3. Across-person EEG statistics (`N=49 people` P1/P2, `N=32 people` P3) with Holm-corrected paired t-test, sign-flip, and Wilcoxon signed-rank computed and integrated (`results/v33_eeg_per_person_stats_blind11001.json`).
  4. Matched-compute (`24.63 GFLOPs`) comparison on 8-Rule `H=38` added for all four routed GRU arms (all at chance `49.6%-50.8%`).
  5. Main-Text Fairness Table added to Claim 1 (width/h, total & active params, episodes, replay passes, MFLOPs/ep, total GFLOPs, 1-thread wall time/ep separated from FLOPs, tuning configs + `v3.3` Stages 1-3 hand-tuning note, seeds, accuracy/CI, separating Matched Compute / Matched Accuracy / Short of Target).
  6. Explicit sample-size labels (`n=10 seeds`, `n=5 seeds`, `N=49 people`, `N=32 people`) added to every table and claim.
  7. EEG cohort wording enforced strictly as "a previously evaluated cohort (`S051..S109`, first used under `v3.2`)" with automated assert blocking `"fresh eeg"` / `"fresh cohort"` / `"fresh people"` / `"independent eeg"`.
  8. Explicit Claim Scope, Non-Claims, and Biologically Inspired Mechanism Provenance table (biologically supported / simplified / invented) added; efficiency claims scoped to sparse cue binding under distractors, terminal decision, 1-bit scalar reward.
  9. Dedicated Co-Design Discussion section added (controls rule-out table, non-co-designed wins/losses on EEG/Poisson/POPGym, pre-registered NeuroGym / Yang et al. 2019 next external benchmark).
  10. Final JSON-generated `docs/PAPER_EVIDENCE_SUMMARY_V33.md` verified, committed, and re-tagged `v3.3-paper`.
