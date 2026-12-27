# Pre-Paper Methodological Disclosures (`v3.3`)

This document records all pre-registered methodological disclosures required for transparent peer review of the frozen **`v3.3`** release (`v3.2` minus Martinotti SST cancellation, `graded_readout_gain = 0.80`, `use_sst = False`).

## 1. SST Removal After `10001..10010` Ablation and Fresh Synthetic Blind Seeds (`11001..11010`)

- During the `v3.2` single-model ablation audit on synthetic blind seeds `10001..10010` (`n=10 seeds`), removing Martinotti SST cancellation (`no_sst`) improved accuracy across every episodic task (`+4.9%` on single-task `1.0x`, `+6.6%` on 8-Rule `1x`, `+7.9%` on 100-shift `H=32`, `+8.0%` on 100-shift `H=1`, 10/10 seeds).
- Before modifying the model, a 3-seed tuning diagnosis (`9501..9503`, `n=3 seeds`, `results/diag_sst_fast_decision_tune9501.json`) tested whether SST was miscalibrated or working as designed. Removing SST (`99.0%` at `1.0x`, `97.8%` on 8-Rule) beat even an idealized zero-tonic `pure_error_only` control (`94.7%`, `90.9%`), showing that under decision-only apical credit (`t_dec`), SST worked as designed yet subtracted helpful logit-aligned feedback.
- Per the pre-registered decision rule, **`v3.3 = v3.2 minus SST`** was created and unit-tested (`tests/test_v33_sst_removal.py`: `0.0` diff vs `v3.2` with `use_sst=False`).
- Because the SST decision followed inspection of `10001..10010`, **every synthetic `v3.3` headline claim, paired baseline, ablation, and efficiency multiplier was freshly evaluated on untouched synthetic blind seeds `11001..11010`** (`n=10 seeds` for main suites, `n=5 seeds` for Tests A, B1, B1b, second-task `48x` GRU sweep, and limitations). Complete `v3.2` (`10001..10010`) numbers are retained as a supplementary table in `docs/PAPER_EVIDENCE_SUMMARY_V33.md`.

## 2. Prior Evaluation History of the EEG Cohort (`S051..S109`)

- The PhysioNet EEG Motor Movement/Imagery dataset (Goldberger et al., 2000; Schalk et al., 2004) was split into an initial exploratory cohort (`S001..S050`, redesigned after weaker `S001..S010` results) and a held-out cohort (`S051..S109`, 59 subjects). Excluding only the 6 pre-registered corrupted/128 Hz recordings (`{88, 89, 92, 100, 104, 106}` in `configs/protocol_eeg_s51_s109_prereg.json`), all **53 remaining subjects** pass every objective integrity check (`N=53 people` for P1 and 100-shift P2; first `N=32` sorted valid subjects `S051..S082` for P3).
- **Disclosure:** Earlier `v3.2` (`10101..10110`) and `v3.3` (`11001..11010`) evaluations used 49 subjects because four valid subjects (`S078, S081, S084, S086`) were omitted by transient PhysioNet download failures (not integrity failures). After fixing extraction to retry downloads and raise on error (`scripts/v33_eeg_full53_eval.py`), all 53 valid subjects were evaluated unconditionally; this is therefore the **third evaluation of this EEG cohort**, never described as fresh or independent data, and kept strictly separate from fresh synthetic blind seeds.
- For EEG streams (P1/P2 `N=53 people`, P3 `N=32 people`), seed-based CIs (`n=10 seeds`) reflect training randomness on the same people; **across-person paired tests** (`N=53 people` / `N=32 people`, Holm-corrected paired t-test and Wilcoxon signed-rank) are what generalize to new people and are reported alongside seed-based tests.
- On P3 revisit streams, the `per_session_128d` projection embeds each of the 32 people's top-8 SVD features via an independent random orthonormal `128x8` basis (quasi-orthogonal 8D subspaces in `R^128`, expected pairwise overlap `8/128 = 6.25%`, acting as an implicit context cue) and is reported strictly as a disclosed condition alongside the primary `shared_48d` stream (where `v3.3 H=48` and `linear_cols_H48` both lose revisit savings due to input-subspace router collision, purity `14.6%`, while `v3.3 H=1` holds `68.93%`).

## 3. Tuning Effort Per Method

All automated hyperparameter tuning was performed strictly on dedicated tuning seeds (`9501..9503` or `9501..9505`), never on blind evaluation seeds (`11001..11010`):

- **`v3.3` (dendritic hypercolumns):** Inherited frozen Stage 1 morphology and plasticity constants (`sample_hyperparams`, which underwent iterative hand-design and development tuning across Stages 1-3 on synthetic streams), plus the Stage 3B graded readout fix (`graded_readout_gain = 0.80`) and SST removal (`use_sst = False`). Zero task-specific hyperparameter retuning on `11001..11010`.
- **Six 100-shift recurrent GRU baselines (`CBP`, `LN+WD`, `L2 Init`, `PPO-GRU`, `Plain GRU`, `Shrink & Perturb`):** Two-phase tuning on `n=5 seeds` (`9501..9505`, `configs/baselines_tuned_100shift.json`): Phase A screened Shift 0 learning (`1,200` steps, `B=48`), Phase B tuned across the full 100-shift horizon (11+ configs).
- **Routed GRU-per-Column (`gru_cols`, `H=38`, 8-Rule):**
  - 1-bit RL PPO: 12 configs tuned per budget (`h in {32,48,64} x lr x B`) on `n=3` tuning seeds (`9501..9503`, `results/cleanup_step4_budget_sweep_blind10001.json`).
  - Supervised (CE): wide 18-config tuning grid (12 1-pass + 6 4-pass) spanning `lr in [3e-3..3e-2]`, `h in [32..96]`, `B in [8..48]`, `grad_clip in {1.0, 5.0}`, Adam betas/eps, and 1-pass vs 4-pass replay on `n=3` tuning seeds (`9501..9503`, `results/cleanup_step4c_ce_wide_and_compute_blind10001.json`).
- **EEG recurrent GRU baselines (`P1`, `P2`):** `Plain`, `CBP`, `S&P`, and `PPO` learning rates were tuned on disjoint subjects `S001..S010` over 10 shifts (seed `9191`); `L2-Init` (`3e-3, 1e-4`) and `LN+WD` (`2e-3, 1e-3`) used standard defaults without EEG tuning.
- **Simple linear EEG rivals (`P2` pure 48D 100-shift, `N=53`):** Tuned on the test subjects `S051..S109` on separate tuning seeds (`9501..9503`, favoring the linear rivals) across 12 sliding-window Ridge configs (`win in {30, 60, 120, 240} x lam in {1, 10, 50}`, winner `win=240, lam=1.0`), 12 exponentially-discounted Ridge configs (`gamma in {0.95..0.995} x lam`, winner `gamma=0.99, lam=1.0`), and 20 online logistic regression configs (`lr in {0.03..0.60} x wd`, winner `lr=0.6, wd=0.002`).
- **Test B1 & B1b (`gru_cols + frozen latch` / `gru_cols + oracle cue memory`):** 8 configs tuned per test on `n=3` tuning seeds (`9501..9503`, 4 RL + 4 CE). Test B1b was tuned specifically at `1x` to maximize `1x` accuracy; its `16x` PPO-oracle drop (`80.0% -> 74.9%`) reflects `1x`-tuned aggressiveness (`lr = 2e-2`) and is excluded from conclusions.

## 4. Benchmark Co-Design Disclosure

- The synthetic streaming 3-Event XOR, 100/300-shift continual XOR, and 128D 8-Rule benchmarks were developed alongside the dendritic circuit to isolate sparse cue binding under loud distractors, terminal decisions, 1-bit scalar reward, and continual non-stationary shifts.
- Our controls rule out parameter count alone (`H=1 Wide 1.12M`), subspace routing / modularity alone (`linear_cols H=38`), architecture + routing alone (`gru_cols H=38`), and cue memory alone under 1-bit feedback (Test B1 / B1b causal ladder), but they do **not** rule out that the synthetic task structure is shaped to favor the dendritic latching mechanism.
- Non-co-designed tasks evaluated on the same frozen `v3.3` model include real human EEG (`S051..S109`, previously evaluated cohort: beats 6 recurrent baselines, matches tuned online LogReg, trails tuned second-order Ridge, fails shared-input routing), Brunton et al. (2013) Poisson clicks (85.15% clean, degrades to 68.93% under `4.5x` distractors), 7-click T-Maze (`71.66%`), and POPGym (fails all three tested tasks). A pre-registered external benchmark (**NeuroGym** or **Yang et al., 2019**) is the key next test.

## 5. Binary-Action (`K=2`) Reward Equivalence to Supervision

- With `K=2` actions, a deterministic scalar reward (`+1` correct, `-1` wrong) combined with knowledge of the chosen action uniquely determines the target label. Therefore we avoid claiming "zero label information" on binary tasks and write **"no task labels"** (1-bit scalar reward without context/task IDs).
- **Pre-Registered Test A (`K = 2, 4, 8, 16`, `n=5 seeds`)** directly tests true multi-action 1-bit RL where wrong guesses give zero information about which other action was correct. `v3.3` reaches 85% `3-11x` faster than routed GRU columns across `K = 2..8`, and reaches 95% `4x` faster than 4-pass replay at `K = 8` (`2,400` vs `9,600` eps/rule), while GRU columns reach 95% faster with random balanced maps at `K=2` and `K=4`, and `v3.3` fails at `K = 16` + 4 cues (`16.1%`).

## 6. Episode Budget Asymmetry on 100-Shift Baselines

- In the 100-shift continual XOR stream (`results/v33_core_and_ablations_blind11001.json`, `n=10 seeds`), the six tuned monolithic GRU baselines (`CBP`, `LN+WD`, `L2 Init`, `PPO`, `Plain`, `S&P`) received **`48x` more episodes per shift** (`B=48` episodes per step x `450` steps = `21,600` eps/shift, plus `1,200` Shift-0 warmup steps = `57,600` eps) so that every baseline learned Shift 0 (`70.0%-99.2%`) before continual plasticity loss was measured.
- By contrast, `v3.3` (`1x = 450` eps/shift) and the matched-episode architectural controls (`linear_cols_H32`, `gru_cols_1x`) received `450` episodes per shift (`48x` fewer). Because `gru_cols` stays at chance at `1x`, we also report the paired `16x` and `48x` 4-pass replay sweep on exact seeds `11001..11005` (`n=5 seeds`, `results/v33_xor100_gru_budget_sweep_blind11001.json`).

## 7. Terminology & Claim Discipline

- **Supported:** local learning rule, 1-bit scalar reward without task labels, no autograd, no weight transport, `O(1)` working-memory state that does not grow with sequence length.
- **Not claimed:** general superiority over gradient-based learning; biological plausibility as a scientific conclusion. The architecture is described strictly as **"biologically inspired"**, with each component categorized as biologically supported, simplified, or invented/engineered.
- Efficiency claims always name the task class (**sparse cue binding under distractors, terminal decision, 1-bit scalar reward**).
- Standard wording rules: "no autograd or weight transport" (not "zero backprop" or "strictly local"); "no task labels" (not "zero labels"); "no detectable plasticity loss" with 95% exact Student-t CI (not "zero plasticity loss"); "EEG from 53 people, real and imagined movement" (not "real human brains"); "48x the episodes, each replayed four times" (not "192x effective gradient passes"); "supports" (not "proves").
