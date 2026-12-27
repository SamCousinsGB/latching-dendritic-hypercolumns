# Final Paper Evidence Summary (`v3.3-paper`)

- **Frozen Model:** `v3.3 = v3.2 minus SST` (`CorticalHypercolumnNetworkV3(..., use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)`), release tag `v3.3-paper`.
- **Scope & Statistical Protocol:**
  - **Fresh blind synthetic seeds:** `11001..11010` (`n=10 seeds`) for main synthetic suites (Steps 1-2); `11001..11005` (`n=5 seeds`) for Tests A, B1, B1b, second-task `48x` GRU sweep, and unified limitations.
  - **Real EEG cohort (kept strictly separate from synthetic blind seeds):** a previously evaluated cohort (`S051..S109`, full `N=53 people` for P1/P2, first `N=32 people` `S051..S082` for P3; third cohort evaluation after earlier 49-subject `v3.2`/`v3.3` runs, never described as fresh or independent for `v3.3`).
  - **Confidence intervals & tests:** All intervals are exact Student-t 95% CIs (`t_crit = 2.262` for `n=10 seeds`, `2.776` for `n=5 seeds`, `2.007` for `N=53 people`, `2.040` for `N=32 people`). Symmetric t-intervals can exceed 100% near the accuracy ceiling; raw unbounded intervals are preserved in the source JSONs and displayed upper bounds are capped at `100.00*` where truncated. Paired tests report Holm-Bonferroni corrected paired t-test (`p_t_holm`), exact/MC sign-flip (`p_sf_holm`), and across-person Wilcoxon signed-rank (`p_W_holm`) on identical seeds or people.
  - **Note on follow-up suites:** This programmatic report covers the core `v3.3` baseline suite (`11001..11010`) and full 53-subject EEG rerun (`results/v33_eeg_full53_blind11001.json`); subsequent controlled decomposition suites (loudness-filtered BRC, `LDH-likelihood`, tonic `e3_rate` ablation, SHJ 6-type tests, and `12001..16020` fresh seed blocks) are verified directly in `scripts/verify_paper_numbers.py` (107 key-anchored checks).
- **Disclosures & Reproducibility Tolerance:** Complete disclosures in `docs/DISCLOSURES_V33.md`. Clean-environment verification (`results/REPRO_MATCH_REPORT_V33.json`, `.venv_repro_clean`, `torch 2.16.0+cpu`, `numpy 2.4.6`, `scipy 1.17.1`) matched **25/26** headline metrics to exact `0.0`; `xor100_v33H32_q4` differed by `0.02%` (`98.26%` sealed vs `98.28%` clean-env, driven by a single seed `11001` moving `97.69% -> 97.88%` from floating-point reduction / worker scheduling order crossing a discrete WTA tie-break). One canonical value (`98.28%`, clean-env verified) is used throughout; observed reproduction tolerance is `<= 0.02%` (pre-registered pass threshold `<= 0.15%`).

## Claim Scope, Explicit Non-Claims, and Biologically Inspired Mechanism Provenance

- **Supported claims:** local learning rule, 1-bit scalar reward without task labels, no autograd, no weight transport, and `O(1)` working-memory state that does not grow with sequence length. Efficiency claims apply strictly to **sparse cue binding under distractors, terminal decision, and 1-bit scalar reward**.
- **Explicitly NOT claimed:** general superiority over gradient-based learning; biological plausibility as a scientific conclusion. The architecture is described strictly as **biologically inspired**.

| Mechanism in `v3.3` | Status | Notes |
| :--- | :---: | :--- |
| Three-factor eligibility traces (`E_hebb`, `E_hab`) | Biologically supported | Neuromodulated synaptic tagging / eligibility traces |
| Homeostatic threshold sliding (`theta_v`) | Biologically supported | Intrinsic excitability homeostasis / BCM-like sliding threshold (Bienenstock et al., 1982) |
| Dendritic plateau latching (`m1`) | Simplified | Inspired by NMDA/Ca2+ plateau potentials; implemented as a thresholded leaky latch |
| Pairwise dendritic trunks (`C_trunk`) | Simplified | Inspired by nonlinear branch coincidence detection |
| Habituation LTD (`E_hab`) | Simplified | Anti-Hebbian depression under persistent distractors |
| SK-like sAHP (`c_sahp`) | Simplified | Ablation (`no_sahp_ext_reset`) confirms functional role is internal episode reset |
| Learned feedback weights (`B1_fb`, `B2_fb`), aligned during sleep (no weight transport) | Simplified | Updated via spontaneous-activity covariance against `W2`/`W3` during unipolar SWR sleep (cf. weight mirroring); no weight transport, not strictly single-synapse local |
| Unipolar SWR sleep alignment | Simplified | Inspired by sharp-wave ripples; runs covariance alignment of `B1_fb`/`B2_fb` at init and every 20 episodes (minor effect on single-task `1x` accuracy once init-aligned) |
| Oja-PCA + Gram-Schmidt router (`R_sub`) & Top-1 WTA write protection | Invented / engineered | Modular column-routing abstraction; Gram-Schmidt orthonormalization is non-local across basis rows |

## Claim 1: Sample & Compute Efficiency on Sparse Cue Binding Under Distractors (128D 8-Rule, H=38, `n=10 seeds`)

- **Matched accuracy:** On 8 simultaneous temporal-binding rules (`n=10 seeds`, blind `11001..11010`, 800-trial eval, source `results/v33_8rule_and_gru_sweep_blind11001.json`), `v3.3` reaches **97.26%** (`CI [96.03, 98.50]`, worst `94.25%`) at `1x` (`4,800` eps = `600`/rule, 0 replay, `34.76 GFLOPs`). Inside the identical router and write protection, the **only routed GRU arm that matches `v3.3` at `1x`** uses **`48x` the episodes, each replayed four times** (`97.92%`, `CI [96.70, 99.14]`, `p_t_holm = 0.185`), requiring **`~98x` more total FLOPs** (`3420.5` vs `34.76 GFLOPs`).
- **Matched compute (`34.76 GFLOPs`):** At `v3.3`'s total `1x` compute budget (`34.76 GFLOPs`), **every routed GRU arm remains near chance**: supervised CE 1-pass interpolates to **`49.92%`** at `24,368` eps (`5.08x`, between `4x = 27.4 GFLOPs: 49.84%` and `16x = 109.5 GFLOPs: 50.73%`); online 1-bit RL interpolates to **`49.90%`** (between `1x = 16.1 GFLOPs: 49.89%` and `4x = 157.2 GFLOPs: 49.97%`); and both 4-pass replay arms already exceed `34.76 GFLOPs` at `1x` (`48.9` and `64.5 GFLOPs`) while still at chance (`50.75%` and `49.64%`). Note: subsequent follow-up suites in the paper show that loudness-filtered BRC reaches `99.97%` at `8.00 GFLOPs`, so LDH offers local learning rather than lower compute.
- **Short of target (`48x`):** Other `48x` routed GRU arms use **`9-89x` more total FLOPs** and still fall `10-16` points short of `v3.3 1x`: online 1-bit RL `87.19%` (`+10.07%`, `p_t_holm = 9.97e-04`), 1-pass supervised CE `81.54%` (`+15.73%`, `p_t_holm = 9.97e-04`), and 4-pass supervised CE `87.61%` (`+9.65%`, `p_t_holm = 3.23e-03`).
- **Wall time (reported separately from FLOPs, unloaded 1-thread, `results/v33_limitations_and_flops_blind11001.json`):** `v3.3 H=38` C++ runs at **`0.858 ms/ep`** (PyTorch `17.60 ms/ep`) versus `gru_cols` PyTorch at **`0.419-2.059 ms/ep`**. Per-episode wall-clock speed is comparable; the compute advantage comes from sample efficiency and total FLOPs.
- **Learning curve (`v3.3 H=38`, `n=10 seeds`):** `50/rule = 50.26%`, `200 = 59.27%`, `300 = 72.39%`, `400 = 80.50%`, `500 = 92.11%`, `600 (1x) = 97.26%`, `900 (1.5x) = 99.46%`, `1,200 (2x) = 99.70%` (`CI [99.30, 100.00*]`).

### Main-Text Fairness Table (128D 8-Rule, `H=38`, Unified 800-Trial Eval, `n=10 seeds` `11001..11010`)

| Tier & Method | Width / `h` | Total / Active Params | Episodes | Replay Passes | MFLOPs/ep | Total GFLOPs | 1-Thread ms/ep (sep.) | Tuning Configs (`9501..9503`) | Seeds | Accuracy (95% t-CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[Ref]** `v3.3 H=38` (1-bit local) | `16x8` pyr | `1.06M` / `28.0K` | `4,800` (`1x`) | 0 (online) | 7.24 | **34.76** | 0.858 (C++) | 0 on task* | `n=10 seeds` | **97.26%** [96.03, 98.50] |
| **[Matched Compute]** `gru_cols` 1-bit RL online (interp `~34.8 GF`) | `h=48/64` | `1.08-1.60M` / `28.5-42.0K` | `~8.4k` (`~1.8x`) | 1-2 (online) | 3.36-8.19 | ~34.8 | 0.419 (`h=64`) | 12/budget | `n=10 seeds` | 49.90% (1x:49.89%, 4x:49.97%) |
| **[Matched Compute]** `gru_cols` CE 1-pass (interp `24,368` eps) | `h=32` | `0.65M` / `17.1K` | `24,368` (`5.1x`) | 1 (online) | 1.43 | ~34.8 | 2.059 | 18 (wide) | `n=10 seeds` | 49.92% (4x:49.84%, 16x:50.73%) |
| **[Matched Compute]** `gru_cols` 1-bit RL 4-pass (`<=1x` bound) | `h=48` | `1.08M` / `28.5K` | `<=4,800` (`<=1x`) | 4 (within-col) | 10.19 | `<=48.9` (`1x`) | 0.685 (`h=64`) | 12/budget | `n=10 seeds` | 50.75% [50.06, 51.43] |
| **[Matched Compute]** `gru_cols` CE 4-pass (`<=1x` bound) | `h=64` | `1.59M` / `41.9K` | `<=4,800` (`<=1x`) | 4 (within-col) | 13.44 | `<=64.5` (`1x`) | 0.691 | 18 (wide) | `n=10 seeds` | 49.64% [48.52, 50.75] |
| **[Matched Accuracy]** `gru_cols` 1-bit RL 4-pass (`48x`) | `h=64` | `1.60M` / `42.0K` | `230,400` (`48x`) | 4 (within-col) | 14.85 | **3420.5 (`98x`)** | 0.685 | 12/budget | `n=10 seeds` | **97.92%** [96.70, 99.14] (`p=0.185`) |
| **[Short of Target]** `gru_cols` 1-bit RL online (`48x`) | `h=64` | `1.60M` / `42.0K` | `230,400` (`48x`) | 2 (PPO ep.) | 8.19 | 1886.5 (`54x`) | 0.419 | 12/budget | `n=10 seeds` | 87.19% [83.20, 91.18] (`p=1.0e-03`) |
| **[Short of Target]** `gru_cols` CE 1-pass (`48x`) | `h=32` | `0.65M` / `17.1K` | `230,400` (`48x`) | 1 (online) | 1.43 | 328.6 (`9x`) | 2.059 | 18 (wide) | `n=10 seeds` | 81.54% [75.40, 87.67] (`p=1.0e-03`) |
| **[Short of Target]** `gru_cols` CE 4-pass (`48x`) | `h=64` | `1.59M` / `41.9K` | `230,400` (`48x`) | 4 (within-col) | 13.44 | 3096.8 (`89x`) | 0.691 | 18 (wide) | `n=10 seeds` | 87.61% [82.81, 92.41] (`p=3.2e-03`) |
| **[Control]** `v3.3 H=1 Wide` (matched total params) | `128x220` | `1.12M` / `1.12M` | `4,800` (`1x`) | 0 (online) | - | - | - | 0 (frozen) | `n=10 seeds` | 49.32% [48.20, 50.45] |
| **[Control]** `v3.3 H=1` (single column) | `16x8` pyr | `27.6K` / `27.6K` | `4,800` (`1x`) | 0 (online) | - | - | - | 0 (frozen) | `n=10 seeds` | 50.29% [49.42, 51.15] |
| **[Control]** `linear_cols H=38` (router, no dendrites) | linear | `19.5K` / `0.5K` | `4,800` (`1x`) | 0 (online) | - | - | - | 0 (fixed lr) | `n=10 seeds` | 50.41% [49.35, 51.48] |

*Row note on `v3.3` tuning history: While `v3.3` received zero task-specific tuning on `11001..11010`, its underlying morphology and plasticity constants (`sample_hyperparams`) were iteratively hand-tuned during Stages 1-3 on synthetic streams, followed by the Stage 3B graded readout fix (`0.80`) and SST removal (`use_sst=False`) after `10001..10010` ablations (`docs/DISCLOSURES_V33.md`). Note also that `gru_cols` at `48x` (`h=64`) uses `1.5x` more parameters than `v3.3` (`1.60M` vs `1.06M`) because per-budget tuning permitted `h in {32,48,64}`.

## Claim 2: Causal Mechanism Decomposition (Ablations `n=10 seeds`; Tests B1 & B1b `n=5 seeds`)

- **8-Rule efficiency ablations (`v3.3 H=38`, `1x / 2x`, `n=10 seeds`, `results/v33_8rule_and_gru_sweep_blind11001.json`):**
  - `no_latch`: `1x = 48.85%` (`CI [47.68, 50.02]`, `p_t_holm = 1.85e-12`) | `2x = 50.24%` (`CI [48.86, 51.61]`, `p_t_holm = 3.28e-13`)
  - `no_hab_ltd`: `1x = 57.71%` (`CI [55.42, 60.01]`, `p_t_holm = 1.48e-10`) | `2x = 80.02%` (`CI [77.11, 82.94]`, `p_t_holm = 3.56e-07`)
  - `no_traces`: `1x = 68.62%` (`CI [66.42, 70.83]`, `p_t_holm = 5.98e-10`) | `2x = 82.88%` (`CI [79.94, 85.82]`, `p_t_holm = 8.60e-07`)
  - `no_trunk`: `1x = 87.15%` (`CI [84.58, 89.73]`, `p_t_holm = 1.64e-05`) | `2x = 99.80%` (`CI [99.59, 100.00*]`, `p_t_holm = 5.98e-01`)
  - Removing dendritic trunks costs `10.1` points at `1x` (`97.26% -> 87.15%`, `p = 1.64e-05`) and `0` points at `2x` (`99.70%` vs `99.80%`, `p = 0.60`), supporting **coincidence detection speeding early learning**.
- **Single-model double dissociation (`v3.3 H=1`, `4.5x` vs `1.0x` distractors, `n=10 seeds`, `results/v33_core_and_ablations_blind11001.json`):**
  - `full_v33`: `99.94%` (`4.5x`) / `99.96%` (`1.0x`).
  - `no_hab_ltd`: **`67.07%`** at `4.5x` (`p = 3.50e-07`), vs **`99.79%`** at `1.0x` (`p = 3.23e-01`, no drop).
  - `no_traces`: `90.05%` at `4.5x` vs **`60.78%`** at `1.0x` (`p = 4.68e-09`).
  - `no_latch` (`49.46%` / `49.39%`) and `no_sahp` (`50.33%` / `50.33%`) collapse to chance; external reset (`no_sahp_ext_reset`: `99.95%` / `99.97%`) confirms sAHP acts as an internal episode reset.
- **Test B1 (`gru_cols + frozen v3.3 m1 latch`, `n=5 seeds` `11001..11005`, `results/v33_test_b1_gru_plus_latch_blind11001.json`):** At `1x`, best 1-bit RL = `49.33%` (`p = 1.46e-05`), best CE = `50.15%`; even at `48x`, `gru_cols + frozen latch` underperforms raw `gru_cols` (`59.9%` online RL, `70.6%` 4-pass RL) because an unlearned latch locks onto `4.5x` distractors.
- **Test B1b (`gru_cols + ORACLE cue memory`, `n=5 seeds` `11001..11005`, `results/v33_test_b1b_gru_oracle_memory_blind11001.json`):**
  - Under the **same 1-bit feedback**, `v3.3` (`97.70%`, `CI [95.22, 100.00*]`, raw noisy 128D) outperforms routed GRU columns given perfect distractor-free cue memory by `18-33` points: online 1-bit RL = **`65.00%`** (`CI [55.39, 74.61]`, `p_t_holm = 2.69e-03`), 4-pass 1-bit RL = **`80.00%`** (`CI [77.16, 82.84]`, `p_t_holm = 1.33e-03`).
  - With **full labels + 4-pass replay + perfect oracle memory**, supervised GRU columns roughly match `v3.3` (**`94.42%`**, `CI [88.13, 100.00*]`, `p_t_holm = 0.75`, not significantly different). *(Note: `16x` PPO-oracle dropped `80.0% -> 74.9%` due to tuning only at `1x` and is omitted from conclusions.)*
  - **Causal ladder (`results/figures/fig_v33_causal_ladder_b1_b1b.svg`, `n=5 seeds`):** Raw `gru_cols` (`49.9%`) -> `+ frozen latch` (`48.5%`) -> `+ perfect oracle memory` (`65.0%`) -> `v3.3` (`97.7%`). This supports a two-part bottleneck: learning what to latch under distractors, and learning efficiently from 1-bit reward.

## Claim 3: Continual Plasticity & Replay-Free Revisit Savings (100-Shift & Extended to 300 Shifts, `n=10 seeds` / `n=5 seeds`)

- **Shared opening shifts (`n=10 seeds`, blind `11001..11010`, `results/v33_core_and_ablations_blind11001.json`):** Because the 300-shift runs continue the identical deterministic seed schedules from the 100-shift runs, opening Q1 (shifts `0..24`) and in-capacity revisit savings (shifts `25..28` vs novel shifts in `0..31`) are shared: `v3.3 H=32` opening Q1 = **`92.38%`**, revisit savings = **`+44.94%`** (`CI [42.91, 46.96]`); `v3.3 H=1` opening Q1 = `93.85%`, revisit savings = `+0.42%` (confirming columns drive revisit savings).
- **100-shift Q4 & extension to 300 shifts (`n=10 seeds`):** `v3.3 H=32` reaches **`98.28%`** (`CI [97.96, 98.61]`, Novel Q4 `98.09%`) at 100 shifts and **`98.56%`** (`CI [98.12, 99.01]`, Novel Q4 `98.45%`) when the same runs are extended to 300 shifts (no detectable plasticity loss: `Q4 - Q1 = +6.18%`, `CI [5.19, 7.17]`). Single-column `v3.3 H=1` holds `93.98%` (100 shifts) and `93.87%` (extended to 300 shifts).
- **Six tuned GRU baselines (100 shifts, `48x` episodes/shift + 1,200-step Shift 0 warmup, `n=10 seeds` `11001..11010`):**
  - `cbp_100sh`: `S0 = 99.2%`, `Q1 = 90.50% -> Q4 = 75.12%` (`CI [69.04, 81.21]`, `RevIC = +1.94%`, vs `v3.3 H=32`: `+23.16%`, `p_t_holm = 2.19e-05`)
  - `ln_wd_100sh`: `S0 = 70.0%`, `Q1 = 56.40% -> Q4 = 67.02%` (`CI [58.87, 75.17]`, `RevIC = +0.46%`, vs `v3.3 H=32`: `+31.26%`, `p_t_holm = 2.19e-05`)
  - `l2_init_100sh`: `S0 = 79.3%`, `Q1 = 54.12% -> Q4 = 52.33%` (`CI [49.54, 55.11]`, `RevIC = +0.11%`, vs `v3.3 H=32`: `+45.96%`, `p_t_holm = 1.17e-10`)
  - `ppo_100sh`: `S0 = 72.7%`, `Q1 = 65.10% -> Q4 = 51.53%` (`CI [50.05, 53.00]`, `RevIC = -0.57%`, vs `v3.3 H=32`: `+46.76%`, `p_t_holm = 7.13e-13`)
  - `plain_100sh`: `S0 = 92.0%`, `Q1 = 56.73% -> Q4 = 50.04%` (`CI [49.66, 50.43]`, `RevIC = +0.25%`, vs `v3.3 H=32`: `+48.24%`, `p_t_holm = 9.23e-17`)
  - `sp_100sh`: `S0 = 95.2%`, `Q1 = 57.69% -> Q4 = 50.12%` (`CI [49.88, 50.36]`, `RevIC = -0.50%`, vs `v3.3 H=32`: `+48.16%`, `p_t_holm = 5.99e-17`)
- **Matched-episode (`1x`) architectural controls (never learn Shift 0, `n=10 seeds`):** `linear_cols_H32` = `50.65%`, `gru_cols_1bit_rl` = `49.54%`, `gru_cols_ce` = `50.90%`.
- **Second-task paired `gru_cols` budget sweep (`48D XOR 100-Shift`, `16x` & `48x`, 4-pass replay, `n=5 seeds` `11001..11005`, `results/v33_xor100_gru_budget_sweep_blind11001.json`):**
  - `gru_cols_1bit_rl_replay4_16x`: `S0 = 61.9%`, `Q1 = 68.68% -> Q4 = 75.24%` (`CI [67.28, 83.19]`, `RevIC = +16.87%`, vs `v3.3 1x` `98.14%`: `+22.90%`, `p_t_holm = 1.30e-03`)
  - `gru_cols_1bit_rl_replay4_48x`: `S0 = 81.2%`, `Q1 = 87.54% -> Q4 = 69.11%` (`CI [63.85, 74.38]`, `RevIC = +28.85%`, vs `v3.3 1x` `98.14%`: `+29.03%`, `p_t_holm = 2.71e-04`)
  - `gru_cols_ce_replay4_16x`: `S0 = 67.2%`, `Q1 = 61.08% -> Q4 = 59.82%` (`CI [55.25, 64.39]`, `RevIC = +13.31%`, vs `v3.3 1x` `98.14%`: `+38.32%`, `p_t_holm = 6.31e-05`)
  - `gru_cols_ce_replay4_48x`: `S0 = 69.1%`, `Q1 = 73.73% -> Q4 = 69.46%` (`CI [61.94, 76.98]`, `RevIC = +24.60%`, vs `v3.3 1x` `98.14%`: `+28.68%`, `p_t_holm = 8.81e-04`)
- **Same-script `v3.2` vs `v3.3` sanity check (`n=3 seeds` `11001..11003`, `results/verify_v32_vs_v33_same_script.json`):** Frozen `train=False` mutation = `0.0e+00` across all 19 tensors; exact same-script A/B confirms `v3.2` `90.69% -> v3.3 97.94%` (`+7.25%` at 100 shifts) and `91.75% -> 98.98%` (`+7.23%` extended to 300 shifts).

## Claim 4: Multi-Action 1-Bit Scalar Reward Scaling (Test A & Diagnostic, `n=5 seeds`)

- **Summary (`n=5 seeds` blind `11001..11005`, `results/v33_test_a_multi_action_blind11001.json`, `results/figures/fig_v33_test_a_multi_action_scaling.svg`):** Across `K = 2, 4, 8` actions (sparse cue binding under distractors, terminal decision, 1-bit scalar reward; where `K = 4` and `K = 8` wrong guesses give zero label information), `v3.3` reaches `85%` **`3-11x` faster** than routed GRU columns (`K=2`: `300` vs `900-1,200`; `K=4`: `900` vs `2,400-4,800`; `K=8`: `900` vs `4,800-9,600` eps/rule), and at `K=8` reaches `95%` `4x` faster even than 4-pass replay (`2,400` vs `9,600`, online GRU `>28.8k`).
- **Explicit boundaries (`n=5 seeds`, `results/v33_diag_test_a_k16_and_plateau_blind11001.json`):**
  - **Where GRU columns win on the 95% target (random mappings at `K=2` and `K=4`):** With random balanced maps, routed GRU columns reach `95%` faster than `v3.3` at `K=2` (`2400` replay / `4800` online vs `>28,800` for `v3.3`, where `v3.3` hits a true ceiling near `87.95%`, peaking `90.97%` at `1x` and drifting to `86.25%` at `16x`, whereas 3-XOR climbs to `93.63%`) and at `K=4` (`4800` for both GRU arms vs `19200` for `v3.3`).
  - **At `K=16` with 4 cues (`6.25%` chance):** `v3.3` fails (`16.10%`) while 4-pass replay PPO-GRU succeeds (`96.70%` at `19200`/rule). Decomposition supports **both** factors independently limiting `v3.3` (router purity stays `8.0/8.0` columns): `4cue_K2_xor` stalls at `66.28%` (pairwise trunks / 6 binary slots sized for 3 cues), and `3cue_K16_decoy` stalls at `65.30%` (sparse 1-bit exploration without critic/replay).

## Claim 5: Real Human EEG Streams (Third Cohort Evaluation `S051..S109`, Full `N=53 people` / `N=32 people`, Real and Imagined Movement)

- **Cohort & Statistical Scope Disclosure:** `S051..S109` (59 subjects minus only the 6 pre-registered exclusions `{88, 89, 92, 100, 104, 106}`) yields **53 valid subjects** (`results/v33_eeg_full53_blind11001.json`); this is the cohort's third evaluation following earlier 49-subject `v3.2` and `v3.3` runs where four valid subjects were dropped by transient download failures (`docs/DISCLOSURES_V33.md`). **Seed-based CIs (`n=10 seeds`) reflect training randomness on the same people; across-person tests (`N=53 people` for P1/P2, `N=32 people` for P3, Holm-corrected paired t-test and Wilcoxon signed-rank) are what generalize to new people.**

### P2 Pure 48D 100-Shift Stream: Seed-Based (`n=10 seeds`) AND Across-Person (`N=53 people`) Tests

| Method | Seed Q4 (`n=10 seeds`, 95% t-CI) | Person All (`N=53 people`, 95% t-CI) | Person Q4 (`N=53 people`, 95% t-CI) | Across-Person All (`v3.3 - rival`, `p_t_holm` / `p_W_holm`) | Across-Person Q4 (`v3.3 - rival`, `p_t_holm` / `p_W_holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v3.3 H=1 (0 stored trials) | 68.83% [67.64, 70.01] | 68.34% [64.95, 71.72] | 68.16% [64.76, 71.57] | reference | reference |
| Tuned Ridge (win=240, lam=1) | 72.40% [71.15, 73.65] | 71.88% [68.35, 75.41] | 71.75% [68.17, 75.33] | -3.54% (`7.18e-08` / `1.56e-06`) | -3.59% (`3.00e-05` / `6.84e-05`) |
| Tuned ExpRidge (g=0.99, lam=1) | 72.16% [70.72, 73.60] | 71.79% [68.31, 75.26] | 71.41% [67.85, 74.97] | -3.45% (`1.74e-08` / `5.06e-07`) | -3.24% (`1.56e-04` / `5.52e-04`) |
| Tuned Online LogReg (lr=0.6) | 68.60% [67.22, 69.98] | 68.44% [65.06, 71.81] | 67.83% [64.38, 71.27] | -0.10% (`7.98e-01` / `5.42e-01`) | +0.33% (`5.33e-01` / `9.96e-01`) |
| Default Ridge (win=60, lam=10) | 67.71% [66.33, 69.08] | 67.23% [63.70, 70.75] | 67.20% [63.65, 70.75] | +1.11% (`2.32e-01` / `3.00e-01`) | +0.96% (`4.46e-01` / `3.76e-01`) |
| Default Online LogReg | 66.75% [65.15, 68.35] | 66.47% [63.13, 69.82] | 66.04% [62.61, 69.46] | +1.86% (`7.49e-03` / `7.59e-03`) | +2.13% (`6.36e-03` / `7.95e-03`) |
| GRU + CBP | 65.95% [63.97, 67.93] | 66.85% [63.88, 69.82] | 65.19% [62.30, 68.09] | +1.48% (`1.23e-02` / `8.30e-03`) | +2.97% (`7.48e-04` / `1.47e-03`) |
| GRU + Shrink & Perturb | 64.76% [63.01, 66.51] | 64.90% [62.03, 67.77] | 64.55% [61.53, 67.57] | +3.43% (`4.30e-06` / `4.31e-05`) | +3.61% (`7.48e-04` / `1.58e-03`) |
| GRU + L2 Init | 61.97% [61.36, 62.59] | 63.45% [60.63, 66.27] | 61.54% [58.89, 64.19] | +4.89% (`3.08e-07` / `5.01e-06`) | +6.62% (`1.57e-07` / `3.44e-06`) |
| GRU + LN + WD | 60.76% [59.27, 62.25] | 63.06% [60.34, 65.78] | 60.19% [57.58, 62.80] | +5.28% (`1.15e-08` / `7.89e-07`) | +7.97% (`1.08e-09` / `8.18e-07`) |
| Plain GRU | 61.11% [60.22, 61.99] | 62.35% [59.67, 65.03] | 60.96% [58.37, 63.54] | +5.99% (`2.24e-09` / `5.06e-07`) | +7.21% (`7.98e-08` / `2.30e-06`) |
| PPO-GRU | 54.09% [51.71, 56.48] | 55.62% [54.00, 57.25] | 54.13% [52.46, 55.79] | +12.71% (`9.71e-14` / `1.05e-08`) | +14.04% (`1.58e-10` / `2.28e-07`) |

- **P1 Within-Person (`N=53 people`, averaged over `n=10 seeds`/person):** `v3.3 H=1` = `68.14%` (`CI [64.78, 71.51]`), no detectable difference from `ridge_last60` `67.09%` (`p_W_holm = 0.27`) or `online_logreg` `68.33%` (`p_W_holm = 0.84`), while trailing all six GRUs (`l2_init` `71.25%`, `plain`/`cbp` `71.20%`, `sp` `70.75%`, `ppo` `70.21%`, `ln_wd` `70.12%`; all `p_W_holm <= 2.18e-03`).

### P3 Revisit & Router Collision Diagnosis (`N=32 people` `S051..S082`, 100 shifts, `n=10 seeds`)

- **Primary `shared_48d` stream (`N=32 people`, `n=10 seeds`):** `v3.3 H=1` holds person All = **`68.93%`** (`CI [64.43, 73.44]`, seed Q4 `68.96%`), whereas `v3.3 H=48` drops to person All = **`56.57%`** (across-person `H=1 - H=48 = +12.36%`, `p_t = 8.87e-10`, `p_W = 1.16e-08`; column purity `14.57%`; seed/person `ZS_sav = +0.61%` / `+0.59%`) and `linear_cols_H48` drops identically to `54.26%` (across-person `H=1 - linear_cols = +14.67%`, `p_W = 3.26e-08`).
- **Disclosed `per_session_128d` condition (`N=32 people`, `n=10 seeds`, independent random orthonormal 8D subspaces in `R^128`, quasi-orthogonal with expected pairwise overlap `6.25%`):** `v3.3 H=48` achieves seed `ZS_sav = +14.97%` (`CI [13.72, 16.22]`, column purity `98.68%`) and across-person `ZS_sav = +14.82%` (`CI [10.39, 19.25]`).

## Claim 6: Core Temporal Generalization & Unified `v3.3` Limitations (Zero Version Mixing)

- **Core single-task (`v3.3 H=1`, `n=10 seeds`, `results/v33_core_and_ablations_blind11001.json`):** `1x = 100.00%`, `16x zero-shot delay = 99.99%` (`CI [99.96, 100.00*]`), `Perm = 99.91%`, `Swap = 99.45%`, `7-Click T-Maze = 71.66%` (`CI [68.11, 75.22]`, `n=10 seeds`). Note on Stage 3D: Stage 3D's `80.7%` was the homogeneous fixed-config control with the readout fix (`n=5 seeds`, `SD = 18.7`; best-of-3 reward-selected presets scored `92.2%`). Thus `80.7%` came from `5` seeds with very high variance; the 10-seed result (`71.66%`, `CI [68.11, 75.22]`) is the more reliable estimate.
- **Poisson Clicks (`v3.3`, `n=5 seeds`, `results/v33_limitations_and_flops_blind11001.json`):** Clean `0x` distractors = `85.15%` (`CI [78.08, 92.22]`, `4x` delay `83.83%`); `4.5x` distractors = `68.93%` (`4x` delay `59.65%`).
- **Long-Delay `1x -> 16x` Curriculum (`v3.3`, `n=5 seeds`):** Zero-shot `16x` after `1x` training = **`100.00%`**, whereas continuing training across `1x -> 16x` collapses under both step-timed (`50.50%`) and event-timed homeostasis (`51.05%`), and training from scratch at `16x` fails (`49.30%`).
- **POPGym (`v3.3`, `n=5 seeds`, 1,280 eps):** `v3.3` fails POPGym similarly to `v3.1` (SST removal neither caused nor fixed it): `RepeatFirstEasy` `MMER = -0.230` (native) / `-0.310` (1-bit) [vs `v3.1` `-0.20` / `-0.28`, `PPO-GRU` `+0.68`]; `HigherLowerEasy` `+0.120` / `+0.020`; `PositionOnlyCartPoleEasy` `+0.090` / `+0.090`.
- **Memory crossover (`v3.3 H=1`, `d_in=48`, `O(1)` vs profiled `GRU-26K` `O(T)` BPTT at `M=1`: `372.3 + 1.687*T KiB`):** Removing SST drops `20.19 KiB` (`M2_sst`, `b_sst`, `Q2`), and `v3.3` has no `L_lat` matrix, leaving **`307.3 KiB` (bool-masked)** -> smaller than `GRU-26K` from **`T = 1`**, or **`427.3 KiB` (fp32 masks)** -> crossover at **`T ~ 33`** (`447.5 KiB` / `T ~ 45` if unused SST tensors remain allocated as zero placeholders in Python; prior Stage 1 `v2.1` was `419.6 KiB` / `T ~ 28` bool-masked and `559.6 KiB` / `T ~ 111` fp32).

## Co-Design Discussion

- **Task co-design:** The synthetic 3-Event XOR, 100/300-shift continual XOR, and 128D 8-Rule tasks were developed alongside the dendritic circuit to study sparse cue binding under distractors, terminal decisions, and 1-bit scalar reward.
- **What our controls rule out vs. what they do not:**
  - *Ruled out:* total parameter count alone (`v3.3 H=1 Wide 1.12M = 49.32%`); modularity and subspace routing alone (`linear_cols H=38 = 50.41%`); recurrent capacity inside the identical router (`gru_cols H=38 = 49.4%-50.8%` at `1x`, needing `48x` episodes x 4 replay passes to match); and cue memory alone under 1-bit feedback (Test B1/B1b causal ladder: raw `49.9%` -> frozen latch `48.5%` -> perfect oracle memory `65.0%` online / `80.0%` 4-pass vs `v3.3 97.7%`).
  - *Not ruled out:* that the synthetic benchmark class itself (discrete sparse cues, loud zero-mean distractors, terminal 1-bit feedback) is shaped to favor the dendritic latching mechanism.
- **Performance on tasks NOT designed for the model (wins and losses):**
  - *Real human EEG (third cohort evaluation `S051..S109`, `N=53 people`):* **Wins** against all six recurrent backprop baselines on P2 100-shift without storing data (`v3.3 68.34%` Person All vs `CBP 66.85%` down to `PPO 55.62%`, across-person `p_W_holm <= 8.30e-03`); **shows no detectable difference** from tuned online logistic regression (`68.44%`, `p_W_holm = 0.54`); **loses** to tuned second-order Ridge (`71.88%` sliding window / `71.79%` discounted `gamma=0.99`, `p_W_holm <= 1.56e-06`) and to all six GRUs on stationary P1 (`68.14%` vs `70.12%-71.25%`); and **loses** revisit savings on `shared_48d` inputs (`56.57%` vs `68.93%` for `H=1`, `p_W = 1.16e-08`) due to input-subspace router collision.
  - *Poisson clicks (Brunton et al., 2013, `n=5 seeds`):* **Learns** clean clicks (`85.15%`) but **degrades** under `4.5x` distractors (`68.93%`).
  - *POPGym (`n=5 seeds`):* **Fails** all three tested tasks (`RepeatFirstEasy -0.230`, `HigherLowerEasy +0.120`, `PositionOnlyCartPoleEasy +0.090`).
- **Key next external test:** A pre-registered evaluation on an external cognitive benchmark not designed alongside this circuit, specifically **NeuroGym** or the **Yang et al. (2019)** multi-task cognitive benchmark suite.

## Appendix A: Exact Audited FLOP Counting Method (`128D 8-Rule, H=38, T_mean = 19`)

1. **`v3.3 H=38` (`7.241 MFLOPs/ep`, `34.76 GFLOPs` at `1x = 4,800` episodes; live `K=24` trunks, `col_feat=64`, `W2` counted dense conservatively):**
   - Router cue detection + `H*r*d_in` projection (`3` cue steps) + Oja update + Gram-Schmidt orthonormalization: **`131,072` FLOPs/ep** (`0.13 M`).
   - Per-step forward (`W1`: `32,768`, `C_trunk` `K=24`: `6,144`, `W2` dense conservative `2*320*64`: `40,960`, `W3`: `1,280`, WTA/sAHP/nonlinearities `12,592`) + all 3 per-step dendritic traces (`9*16,384 = 147,456` ops/step) x `19` steps: **`4,582,800` FLOPs/ep** (`4.58 M`).
   - Episode-end local credit (`B2_fb`, `B1_fb`) + `W1/W2/W3/b2/b3` updates and row renormalization: **`339,214` FLOPs/ep** (`0.34 M`).
   - Amortized SWR sleep (`1/20` episodes, `4` ripples x `128` bursts = `512` bursts, no SST/Q2 loop): **`2,188,000` FLOPs/ep** (`2.19 M`).
2. **Routed GRU arms (`H=38`, exact 1-layer BPTT + 2-layer head + amortized Adam):**
   - Forward/step: `2*3*(d_in*h + h^2) + 20*h` (3 gates GEMMs + elementwise gate ops) + readout head (`2*h^2 + 2*K*h`, plus critic for PPO).
   - Backward/step: `2*3*(d_in*h + 2*h^2) + 20*h` (`dW_ih`, `dW_hh`, `dh_{t-1}`, and gate backprop; omits `dx_t` since `x_t` is a fixed input leaf).
   - Optimizer: `14 * P_col / B` FLOPs/pass/ep (grad-clip L2 norm `2P` + Adam `m/v` updates `7P` + bias-corr/sqrt/step `5P`, amortized over `col_batch = B`). PPO adds 1 initial rollout forward pass per batch.

## Appendix B: Supplementary Table - Prior `v3.2` (With SST) Results

Retained transparently per disclosure of SST removal (`v3.2` had `use_sst=True` on synthetic seeds `10001..10010`, `n=10 seeds`; both EEG rows are paired on identical seeds `11001..11010` over full `N=53` / `N=32` valid `S051..S109` subjects):

| Benchmark | `v3.2` (SST ON) | `v3.3` (SST OFF) | Source JSONs |
| :--- | :---: | :---: | :--- |
| Single-task `1x` / `16x` (`n=10 seeds`) | 98.75% / 97.50% | 100.00% / 99.99% | `cleanup_v32_core_10seed_blind10001.json` / `v33_core_and_ablations_blind11001.json` |
| 7-Click T-Maze (`n=10 seeds`) | 69.53% | 71.66% | same |
| 48D XOR 100-Shift `H=32` Q4 (`n=10 seeds`) | 90.37% (RevIC +36.81%) | 98.28% (RevIC +44.94%) | same |
| 48D XOR Extended 300-Shift `H=32` Q4 (`n=10 seeds`) | 92.94% | 98.56% | same |
| 128D 8-Rule `H=38` `1x` / `2x` (`n=10 seeds`, 800-trial) | 87.74% / 97.90% | 97.26% / 99.70% | `cleanup_step4b_800eval_replay_blind10001.json` / `v33_8rule_and_gru_sweep_blind11001.json` |
| EEG `S051..S109` P2 Pure 48D 100-Shift Q4 (`n=10 seeds`, `N=53 people`, paired) | 66.49% | 68.83% | `v33_eeg_full53_blind11001.json` |
| EEG `S051..S109` P3 `per_session_128d` ZS_sav (`n=10 seeds`, `N=32 people`, paired) | +14.41% | +14.97% | `v33_eeg_full53_blind11001.json` |

## Appendix C: Machine-Traceable Source Index (Exact JSON File & Key Path)

| Claim / Metric | Sample Size | Exact Value | Source JSON | Exact Key Path |
| :--- | :---: | :---: | :--- | :--- |
| v3.3 8-Rule 1x (600/rule) | n=10 seeds | 97.26% | `v33_8rule_and_gru_sweep_blind11001.json` | `v33_H38_curve.4800.mean` |
| v3.3 8-Rule 2x (1,200/rule) | n=10 seeds | 99.70% | `v33_8rule_and_gru_sweep_blind11001.json` | `v33_H38_curve.9600.mean` |
| gru_cols 1-bit RL online 48x | n=10 seeds | 87.19% | `v33_8rule_and_gru_sweep_blind11001.json` | `gru_cols_sweep.1bit_rl_noreplay.48x.mean` |
| gru_cols 1-bit RL 4-pass 48x (matched) | n=10 seeds | 97.92% | `v33_8rule_and_gru_sweep_blind11001.json` | `gru_cols_sweep.1bit_rl_replay4.48x.mean` |
| gru_cols CE 1-pass / 4-pass 48x | n=10 seeds | 81.54% / 87.61% | `v33_8rule_and_gru_sweep_blind11001.json` | `gru_cols_sweep.ce_wide_{1pass,4pass}.48x.mean` |
| v3.3 H=1 Wide (1.12M) size control | n=10 seeds | 49.32% | `v33_8rule_and_gru_sweep_blind11001.json` | `size_controls.v33_H1_wide_1M.acc.mean` |
| 8-Rule no_trunk 1x / 2x | n=10 seeds | 87.15% / 99.80% | `v33_8rule_and_gru_sweep_blind11001.json` | `efficiency_ablations.no_trunk.{1x,2x}.mean` |
| v3.3 H=38 FLOPs/ep (audited, K=24, col_feat=64) | analytical | 7,241,086 | `paper Appendix A / Table 2` | `7,241,086 FLOPs/ep (34.76 GFLOPs at 1x)` |
| gru_cols PPO 4-pass FLOPs/ep | analytical | 14,845,988 | `v33_limitations_and_flops_blind11001.json` | `compute_v33.analytical_flops.gru_ppo_h64_4pass_replay_flops_per_ep` |
| v3.3 H=38 C++ 1-thread wall time | 480 eps | 0.858 ms/ep | `v33_limitations_and_flops_blind11001.json` | `compute_v33.wall_time_1thread.v33_H38_cpp_1thread_ms_per_ep` |
| Test B1: gru_cols + frozen latch 1x RL | n=5 seeds | 48.45% | `v33_test_b1_gru_plus_latch_blind11001.json` | `gru_plus_latch_800eval.noreplay.1bit_rl.1x.mean` |
| Test B1b: gru_cols + oracle 1x RL online / 4-pass | n=5 seeds | 65.00% / 80.00% | `v33_test_b1b_gru_oracle_memory_blind11001.json` | `oracle_gru_800eval.{noreplay,replay4}.1bit_rl.1x.mean` |
| Test B1b: gru_cols + oracle 1x CE 4-pass | n=5 seeds | 94.42% | `v33_test_b1b_gru_oracle_memory_blind11001.json` | `oracle_gru_800eval.replay4.ce.1x.mean` |
| v3.3 H=32 100-Shift Q4 / Extended 300-Shift Q4 | n=10 seeds | 98.28% / 98.56% | `v33_core_and_ablations_blind11001.json` | `part_c_continual_100_300.v33_H32_{100sh,300sh}.q4.mean` |
| v3.3 H=32 shared opening Q1 / RevIC | n=10 seeds | 92.38% / +44.94% | `v33_core_and_ablations_blind11001.json` | `part_c_continual_100_300.v33_H32_100sh.{q1,sav_g50_ic}.mean` |
| CBP 100-Shift Q4 (48x episodes) | n=10 seeds | 75.12% | `v33_core_and_ablations_blind11001.json` | `part_c_continual_100_300.cbp_100sh.q4.mean` |
| Second-task 48x gru_cols 100-Shift RL / CE Q4 | n=5 seeds | 69.11% / 69.46% | `v33_xor100_gru_budget_sweep_blind11001.json` | `gru_cols_sweep.gru_cols_{1bit_rl,ce}_replay4_48x.q4.mean` |
| Test A K=8 v3.3 med eps to 85% / 95% | n=5 seeds | 900 / 2400 | `v33_test_a_multi_action_blind11001.json` | `summary_by_K.8.v3.3.median_ep_to_{85,95}` |
| Test A K=16 v3.3 vs gru_replay4 final acc | n=5 seeds | 16.10% vs 96.70% | `v33_test_a_multi_action_blind11001.json` | `summary_by_K.16.{v3.3,gru_replay4}.final_acc.mean` |
| EEG P2 Pure 48D v3.3 H=1 seed Q4 / person All | n=10 seeds / N=53 people | 68.83% / 68.34% | `v33_eeg_full53_blind11001.json` | `p2_seed_n10.v33_H1.q4.mean / p2_person_all_N53.v33_H1.mean` |
| EEG P2 Tuned Ridge / ExpRidge / LogReg person All | N=53 people | 71.88% / 71.79% / 68.44% | `v33_eeg_full53_blind11001.json` | `p2_person_all_N53.{ridge_win_tuned,ridge_exp_tuned,logreg_tuned}.mean` |
| EEG P2 Across-Person All v3.3 vs Tuned Ridge / CBP (Wilcoxon) | N=53 people | p=1.56e-06 / p=8.30e-03 | `v33_eeg_full53_blind11001.json` | `p2_paired_across_people_all_N53.v33_vs_{ridge_win_tuned,cbp}.p_wilcoxon_holm` |
| EEG P3 shared_48d H=1 vs H=48 person All | N=32 people | 68.93% vs 56.57% | `v33_eeg_full53_blind11001.json` | `p3_person_N32.shared_48d.{v33_H1,v33_H48}.all.mean` |
| EEG P3 per_session_128d v3.3 H=48 person ZS_sav | N=32 people | +14.82% | `v33_eeg_full53_blind11001.json` | `p3_person_N32.per_session_128d.v33_H48.zs_sav.mean` |
| Poisson clicks v3.3 0x / 4.5x | n=5 seeds | 85.15% / 68.93% | `v33_limitations_and_flops_blind11001.json` | `poisson_clicks_v33.{dist_0x,dist_4.5x}.acc_1x.mean` |
| POPGym v3.3 RepeatFirst native / 1-bit MMER | n=5 seeds | -0.230 / -0.310 | `v33_limitations_and_flops_blind11001.json` | `popgym_v33.RepeatFirstEasy.{native_step_reward,collapsed_1bit_episodic}.mmer.mean` |

