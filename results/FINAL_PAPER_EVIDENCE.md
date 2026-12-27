# Stage 1 Final Paper Evidence (`v2.1` Locked, Fresh Blind Seeds `4001..4020`)

> **Protocol & Seed Hygiene:** All headline numbers below come strictly from the **20 untouched fresh blind seeds (`4001..4020`)** under the frozen config [protocol_v21.json](file:///configs/protocol_v21.json) (`v2.1 6+2`: 6 binary NMDA slots + 2 graded proximal integrators + active-event geometric-mean Hab-LTD). Architecture tuning used disjoint seeds `2026..2030`; earlier runs on `3001..3020` are transparently logged as development/failure-analysis seeds that uncovered two bugs in legacy `v2`.
>
> **One-Page Summary & Snapshot:** [STAGE1_SUMMARY.md](file:///docs/STAGE1_SUMMARY.md) | [stage1_snapshot_manifest.json](file:///configs/stage1_snapshot_manifest.json)

---

## 1. Audited Per-Agent Footprint & Online Training Memory (`M=1`, `fp32`)

Source: [s1_p0_protocol_audit.json](file:///results/s1_p0_protocol_audit.json), [s1_p2_tmaze_and_profiled_memory_blind4001.json](file:///results/s1_p2_tmaze_and_profiled_memory_blind4001.json).

- **v2.1 Exact Breakdown:** Forward active `17,810` (`71.2 KB`), forward dense `28,610` (`114.4 KB`), auxiliary learning circuit `B1_fb / B2_fb / Q2` `16,000` active / `26,240` dense (`105.0 KB`), eligibility traces `46,018` (`184.1 KB`, explicitly larger than forward weights), persistent neural state `613` (`2.5 KB`), replay buffer **`0 B`**. Total: **`419.6 KiB`** (`429,708 B`) with 1 shared `bool` mask, or **`559.6 KiB`** (`573,068 B`) with duplicate `fp32` masks.
- **SWR Sleep Verification:** AST-audited (`forbidden_state_attrs_touched: []`) to use strictly fresh non-negative spontaneous noise `ReLU(N(0.25, 1))` and local weights with `0 B` trajectory history (not experience replay).
- **Exact PyTorch Saved-Tensor Hook Memory Crossover (`M=1`):**

| Sequence Length `T` | `v2.1` Online `O(1)` | `GRU-26K` Full-BPTT (`M=1`) | Ratio (`GRU / v2.1`) | `GRU-26K` `B=48` OS `dRSS` |
|---:|---:|---:|---:|---:|
| `16` | `419.6 KiB` | `399.3 KiB` | `0.95x` (`GRU` smaller) | `1.5 MiB` |
| `130` | `419.6 KiB` | `591.6 KiB` | `1.41x` | `12.1 MiB` |
| `1,000` | `419.6 KiB` | `2,059.8 KiB` | `4.91x` | `137.4 MiB` |
| `5,000` | `419.6 KiB` | `8,809.8 KiB` | `21.00x` | `674.8 MiB` |

- **Unbroken `100,005`-step stream (`5,261` episodes, 0 resets):** `v2.1` held **97.64%** (`97.75%` first 100 vs `97.62%` last 100).
- **Honest Direct `T~260` Training Null Result:** All models fail from scratch at `T~260` (`v2.1`: `48.5%`, `GRU Full-BPTT`: `52.4%`, `GRU TBPTT(20)`: `51.6%`).

---

## 2. Headline 20-Seed Fresh Blind Benchmark & 2x2 Attribution (`4001..4020`)

Sources: [s1_blind4000_part1_headline_kv_ladder.json](file:///results/s1_blind4000_part1_headline_kv_ladder.json), [s1_blind4000_part2_o1_and_surrogate.json](file:///results/s1_blind4000_part2_o1_and_surrogate.json), [s1_p2_multiseed_blind4000.json](file:///results/s1_p2_multiseed_blind4000.json).

| Model (Fresh Blind `4001..4020`) | Signal | Seeds | 1x Med (Mean) | 16x Med | Perm Med | Swap Med | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **v2.1 Dendritic (`6+2`)** | **1-bit RL, O(1)** | 20 | **99.6% (99.0%)** | **99.1%** | **99.0%** | **98.1%** | 20/20 solved; worst seed 94.1% |
| v2 Legacy (`8+0`) | 1-bit RL, O(1) | 20 | 99.3% (98.9%) | 98.0% | 98.5% | 97.8% | Fails counting tasks |
| SurrogateDend + BPTT | Exact CE | 20 | 100.0% | 97.7% | 100.0% | 100.0% | 2x2 architecture control |
| SurrogateDend + PPO | 1-bit RL | 10 | 99.9% | 89.6% | 99.5% | 81.0% | 2x2 learning-rule control |
| Generic RNN + 3-Factor | 1-bit RL, O(1) | 20 | 50.4% | 49.6% | 49.8% | 50.2% | 2x2 generic-RNN control |
| GRU-26K Full-BPTT | Exact CE | 20 | 100.0% (92.6%) | 69.3% | 70.6% | 51.1% | 3/20 failed seeds at 1x |
| GRU-26K + Continual BP | Exact CE | 20 | 99.9% (99.8%) | 78.4% | 69.3% | 56.5% | 0/20 failed seeds at 1x |
| GRU-26K TBPTT (`K=4` / `K=8`) | Exact CE | 20 | 50.2% / 50.2% | 50.0% | 50.2% | 50.4% | Truncated inside cue gap |
| LSTM-108K Full-BPTT | Exact CE | 20 | 100.0% (87.4%) | 52.7% | 66.8% | 49.9% | 5/20 failed seeds at 1x |
| PPO-GRU-26K (cont opt) | 1-bit RL | 20 | 100.0% (98.0%) | 78.0% | 67.1% | 97.2% | 0/20 failed; dies on 100 shifts |
| PPO-LSTM-108K (cont opt) | 1-bit RL | 20 | 91.4% (90.6%) | 62.8% | 65.8% | 82.8% | 2/20 failed seeds at 1x |
| e-prop ALIF (sym) | 1-bit RL / CE | 20 | 50.1% / 78.2% | 50.6% / 49.6% | 50.4% / 59.8% | 49.7% / 50.4% | CE bimodal (IQR 50-84%) |
| SnAp-1 GRU | 1-bit RL / CE | 20 | 50.4% / 50.0% | 50.0% / 49.9% | 50.4% / 49.8% | 50.1% / 50.2% | Healthy on Rungs 1-3 |

**KV-Recall `4.5x` (`10` Fresh Blind Seeds `4001..4010`, Medians / Means):**
- `GRU-26K Full-BPTT (CE)`: `1x: 100.0% (100.0%)` | `16x: 61.1% (60.0%)` (wins at `1x`, collapses at `16x`)
- `PPO-GRU-26K (RL)`: `1x: 100.0% (97.6%)` | `16x: 77.3% (79.0%)`
- `v2 Legacy (8+0)`: `1x: 97.5% (97.4%)` | `16x: 97.6% (97.3%)`
- `v2.1 (6+2)`: `1x: 96.0% (96.3%)` | `16x: 94.8% (95.3%)`

**4-Rung Difficulty Ladder (`5` Fresh Blind Seeds `4001..4005`, Means):**

| Model | Rung 1: T-Maze `0x` | Rung 2: 2-XOR `0x` | Rung 3: 3-XOR `0x` | Rung 4: 3-XOR `4.5x` |
|---|---:|---:|---:|---:|
| **v2.1 (`6+2`, `B=1` RL)** | **63.8%** | **99.0%** | **98.8%** | **98.6%** |
| e-prop (`B=1` RL / `B=48` CE) | 61.6% / 81.8% | 63.4% / 78.9% | 50.6% / 54.0% | 49.3% / 71.4% |
| SnAp-1 (`B=1` RL / `B=48` RL / `B=48` CE) | 69.9% / 68.9% / 99.1% | 84.9% / 100.0% / 100.0% | 52.8% / 67.7% / 100.0% | 49.5% / 49.7% / **49.6%** |
| GRU-26K (`B=48` Exact CE) | 96.3% | 99.9% | 100.0% | 100.0% |

*Note on `e-prop CE` Rung 3 vs Rung 4 (`10`-seed blind check):* `52.3% +/- 5.3%` (`0x`) vs `73.6% +/- 16.6%` (`4.5x`). Loud `4.5x` pulses push silent ALIF units past firing threshold `v_th = 0.60`, activating surrogate derivatives on `7/10` seeds vs `1/10` on quiet `0x` delays.

---

## 3. Multi-Seed 100-Shift & 300-Shift Continual Plasticity (`4001..4010`)

Source: [s1_p2_multiseed_blind4000.json](file:///results/s1_p2_multiseed_blind4000.json) | Figure: [fig3_continual_plasticity_100shifts.svg](file:///results/figures/fig3_continual_plasticity_100shifts.svg).  
*Shift design:* `84%` of shifts generate brand-new Haar-rotated 48D orthogonal subspaces + polarity/order flips; `12%` revisit 4 anchor rules after 25 shifts. Budget: `450` single-agent episodes/shift for `v2.1` vs `450` `B=48` steps (`21,600` episodes/shift, `48x` more) for GRU/PPO baselines tuned on `2026..2030` across 10 shifts. (Matched `B=1` plain GRU stayed at `50.1%`.)

| Model (100 Unbroken Shifts) | Seeds | Shift 0 | Q1 -> Q4 End Acc | Novel-Only Q4 | AUC Q1 -> Q4 | Rev - Nov AUC |
|---|---:|---:|---:|---:|---:|---:|
| **v2.1 (`6+2`, 1-bit RL)** | 10 | 85.9% | **90.9% -> 91.8% (+/-1.1%)** | **91.9%** | **64.0% -> 64.6%** | +0.09% |
| PPO-GRU Continuous (1-bit RL, `lr=3e-3`) | 5 | 76.2% | 85.0% -> 57.0% (+/-5.8%) | 56.1% | 70.4% -> 52.9% | +7.00% |
| GRU + Continual BP (Exact CE, `lr=1e-2`) | 5 | 84.4% | 75.6% -> 66.4% (+/-1.9%) | 63.3% | 60.2% -> 56.7% | +9.49% |
| GRU + Shrink & Perturb (Exact CE) | 5 | 50.0% | 58.7% -> 52.3% (+/-4.7%) | 51.4% | 53.2% -> 50.9% | +0.38% |
| GRU Full-BPTT Tuned (Exact CE, `lr=8e-3`) | 5 | 49.4% | 57.9% -> 50.1% (+/-0.2%) | 50.1% | 53.1% -> 50.1% | +0.00% |
| **v2.1 300-Shift Endurance (`135k` eps)** | **5** | 84.6% | **91.6% -> 91.6% (+/-0.4%)** | **91.9%** | **64.4% -> 64.5%** | -0.00% |

*Budget ceiling check (`n=3` x 5 shifts):* `@ep450: 88.6% -> @ep1500: 98.8%`, confirming the ~92% ceiling is purely the 450-ep per-shift budget.

---

## 4. Causal Mechanistic Ablations (P3 Single-Task + P2 100-Shift + Controls)

Sources: [s1_p3_retuned_ablations_blind4001.json](file:///results/s1_p3_retuned_ablations_blind4001.json), [s1_p2_multiseed_blind4000.json](file:///results/s1_p2_multiseed_blind4000.json) | Figure: [fig2_ablation_double_dissociation.svg](file:///results/figures/fig2_ablation_double_dissociation.svg).

| Variant | P3 `4.5x` 1x / 16x (`n=10`/`5`) | P3 `1.0x` 1x / 16x (`n=10`/`5`) | P2 100-Shift Q4 (`n=3`) | Gate 1 Decision |
|---|---:|---:|---:|---|
| **Full `v2.1 (6+2)`** | **98.9% / 98.5%** | **97.1% / 93.5%** | **91.4%** | Baseline |
| Leaky-Integrator Control | 50.8% / 49.4% | 50.8% / 49.4% | - | Control (collapses) |
| No NMDA Latch (`no_latch`) | 50.0% / 50.1% | 50.7% / 49.7% | - | KEEP (core) |
| No SK sAHP (`no_sahp`) | 50.6% / 49.5% | 50.4% / 49.5% | - | KEEP (built-in reset) |
| `no_sahp + external_reset` | **98.8% / 97.0%** | - | **88.6%** | Causal reset control |
| No Volley Hab-LTD (`no_hab_ltd`) | **64.6% / 59.6%** | 98.4% / 95.2% | **50.0%** | KEEP (`4.5x` + P2 core) |
| No Martinotti SST (`no_sst`) | 88.3% / 83.7% | **58.5% / 54.9%** | **66.8%** | KEEP (`1.0x` + P2 core) |
| No Eligibility Traces (`no_traces`) | 83.2% / 72.4% | **59.6% / 51.9%** | - | KEEP (`1.0x` core) |
| `frozen_w1_total` / `hab_only` (`n=10`) | 50.0% / **87.3%** | 60.1% / 59.7% | - | Confirms reservoir split |
| No SWR Sleep (`no_sleep`) | 97.4% / 96.5% | 87.3% / 77.7% | **69.5%** | KEEP (critical for P2!) |
| No Threshold Homeo (`no_theta_homeo`) | 92.4% / 80.4% | 78.8% / 62.9% | **78.9%** | KEEP (`1.0x` + P2 core) |
| No Self-Shunt (`no_self_shunt`) | 99.4% / 98.7% | 95.7% / 92.2% | **84.3%** | KEEP (`-7.1%` on P2) |
| No Oblique Trunks (`no_trunk`) | 98.5% / 97.8% | 91.1% / 84.9% | **86.0%** | KEEP (`1.0x` + P2) |
| No L4 PV Norm (`no_pv_norm`) | 99.6% / 98.6% | 98.0% / 94.2% | **86.6%** | KEEP (`-4.8%` on P2) |
| **No Lateral Comp (`no_lat_comp`)** | **99.3% / 99.3%** | **98.4% / 94.9%** | **91.4%** | **Provisional cut (retest `n>=5` in `v3`)** |

---

## 5. External Generality & Hardware Quantization Realism (`4001..4010`)

- **Brunton-Brody (2013) Poisson Clicks (`n=5` blind, [s1_external_poisson_clicks_blind4001.json](file:///results/s1_external_poisson_clicks_blind4001.json)):**
  - `clean_0x`: `v2.1 (6+2)` **81.3% (1x) / 78.5% (4x delay)** vs legacy `v2 (8+0)` 51.0% / 51.9% and `e-prop RL` 61.9% / 51.4% (behind `SnAp-1 RL` 87.1%, `PPO-GRU` 96.6%, `GRU CE` 97.2%). Smooth psychometric `P(Right)`: `[7.5, 15.2, 27.4, 69.2, 81.5, 88.7]%`; flat reverse-correlation kernel `[0.216, 0.214, 0.209]`.
  - `distractor_4.5x`: `v2.1` **71.0% / 63.0%** vs legacy `v2` 50.0% / 50.5% and `e-prop RL` 62.6% / 52.1% (flat kernel `[0.149, 0.144, 0.144]`).
  - `10` unbroken reversals (`4.5x`): `v2.1` `66.8% +/- 1.6%` overall (`68.4%` last-3); `PPO-GRU` `77.3% +/- 8.7%` overall (`70.8%` last-3).
- **Quantization & Analog Mismatch (`n=10` blind, [s1_quantization_robustness_blind4001.json](file:///results/s1_quantization_robustness_blind4001.json)):**
  - Post-training inference: `INT6 + 5%` analog mismatch scores **98.9% / 98.2%** (`fp32`: 98.9% / 98.2%); `INT4` degrades gracefully to 82.6% / 73.9%.
  - Online quantized learning (weights + traces every episode): `INT8` clean **89.0% / 82.7%**, `INT8 + 2%` analog noise **88.1% / 82.6%**; `INT6` stalls at 49.3%.

---

## 6. Explicit Limitations

See Section 2 of [STAGE1_SUMMARY.md](file:///docs/STAGE1_SUMMARY.md) for the full 8-item Limitations list (T-Maze/Poisson counting behind `SnAp-1`/`GRU`, `T~260` direct-training failure across all models, `420 KiB` > `GRU` below `T~28` / `560 KiB` below `T~111`, legacy `v2` > `v2.1` on KV-Recall, SK `sAHP` as built-in internal reset, no revisit savings after 25 orthogonal shifts, synthetic core tasks & low-cardinality 1-bit reward, and time-agnostic plateau inductive bias).

---

# Stage 2 (`v3.1` Cortical Hypercolumns - Fresh Blind Seeds `7001..7020`)

Frozen protocol: [configs/protocol_v31.json](file:///configs/protocol_v31.json). Full calibrated summary and limitations: [docs/STAGE2_SUMMARY.md](file:///docs/STAGE2_SUMMARY.md). Publication figure: [fig4_stage2_v31_scaling_gpu_bci.svg](file:///results/figures/fig4_stage2_v31_scaling_gpu_bci.svg).

### Table S2-1. `v3.1` 1-Bit Scaling & Multi-Context Capacity (`7001..7020`, C++ AVX2)
| Benchmark | Model (`v3.1`, 1-step WTA) | Params | Write Sparsity | Headline Result (Mean +/- SD, Median, 95% t-CI) |
| :--- | :--- | :---: | :---: | :--- |
| **48D 3-Event XOR (`n=20`)** | `v3.1 H=1` | `17,374` | `0.0%` | 1x **99.81% +/- 0.71%** (med `100.0%`) \| 16x **98.52%** \| Perm **99.69%** \| Swap **96.17%** |
| **48D 3-Event XOR (`n=20`)** | `v3.1 H=60` | `1,050,538` | **98.33%** | 1x **98.80% +/- 2.21%** (med `100.0%`) \| 16x **97.48%** \| Perm **98.84%** \| Swap **94.11%** |
| **128D 8-Rule (`n=10`)** | `v3.1 H=1` | `27,686` | `0.0%` | `@3k: 50.44%` \| `@4.8k:` **51.25% +/- 3.08%** (`[49.04, 53.46]`) |
| **128D 8-Rule (`n=10`)** | `v3.1 H=38` | `1,063,413` | **97.37%** | `@3k: 79.03%` \| `@4.8k:` **91.69% +/- 1.92%** (med `91.25%`, `[90.31, 93.06]`, **`+40.44%`**) |

### Table S2-2. Stage 3A Replay-Free Revisit Savings (`n=5` blind `7001..7005`, 100 Shifts, Zero Replay Buffer)
| Model | Q1 -> Q4 End Acc | Novel Q4 | Revisit `@ep50` vs Novel | `@ep50` Savings (95% t-CI) | AUC Savings (95% t-CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1 `v2.1` (`H=1`, `n=10`) | `90.9% -> 91.8%` | `91.9%` | (overwritten) | ~`0%` | `+0.09%` |
| **`v3.1` (`H=32`, In-Capacity `<=32`)** | `89.3% -> 92.9%` | `92.3%` | **89.75%** vs `51.50%` | **`+38.25%`** (`[31.96, 44.54]`) | **`+24.24%`** (`[21.88, 26.60]`) |
| **`v3.1` (`H=32`, Full 100 Shifts)** | `89.3% -> 92.9%` | `92.3%` | **86.06%** vs `54.70%` | **`+31.37%`** (`[28.57, 34.16]`) | **`+18.73%`** (`[16.62, 20.85]`) |

### Table S2-3. Deep 3-to-6 Layer Zero-Skip Stacking & Diagnostic Controls (`5001..5005`)
| Architecture | 1x Acc | 16x Acc | Swap | Held-Out Top-Layer Ridge Probe (`n=3`) | Local SWR `cos` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `3L Full` (`138K`, `4.5x`, `n=5`) | **99.92%** | **98.33%** | **94.33%** | - | `[0.78, 0.87]` |
| `4L Full` (`187K`, `4.5x`, `n=5`) | **99.92%** | **99.33%** | **93.75%** | **100.0%** (vs `54.2%` shuffled / `53.3%` frozen) | `[0.78, 0.87, 0.90]` |
| `6L Full` (`239K`, `4.5x`, `n=5`) | **99.42%** | **98.08%** | **95.42%** | **100.0%** (vs `53.6%` shuffled / `48.9%` frozen) | `[0.78, 0.87, 0.90, 0.91, 0.93]` |
| `4L Full` (`187K`, `1.0x`, `n=5`) | **99.58%** | **85.25%** | `54.25%` | - | `[0.78, 0.87, 0.90]` |

### Table S2-4. P5 Hardware Speed & P6 Simulated Chronic BCI Drift (Archived - Omitted from Main Paper; `7001..7003`)
- **AMD RX 7900 XTX (`gfx1100`) OpenCL LDS/SRAM (`10.5 KiB`/WG):** `0.976 us/agent-step` (`56,946.2` eps/sec at `M=2,048`); end-to-end GPU learning (`M=20` parallel agents, `12.33s` train): **1x `98.75%` / 16x `95.32%` / Swap `99.58%` (`4.47s`)**.
- **P6 Simulated Chronic BCI Drift (Archived; dropped from paper in favor of real PhysioNet EEG; note baselines ran 100 days vs `v3.1`'s 1,000 days, `n=3` blind `7001..7003`):**
  - **`v3.1` (`H=32`, 1,000 days, `96.88%` sparse, 1-bit RL):** **`Q1 93.34% -> Q4 94.63% +/- 0.28%`** (`[93.95, 95.32]`, Novel Q4 `94.63%`, 1,000-day overloaded `@ep50` revisit savings **`+10.15% +/- 0.84%`**).
  - **`GRU + CBP` (100 days, `CE`, `B=48`):** `Q1 85.28% -> Q4 75.36% +/- 8.39%`.
  - **`PPO-GRU` (100 days, `RL`, `B=48`):** `Q1 76.33% -> Q4 56.86% +/- 8.06%`.
  - **`GRU + S&P` (100 days, `CE`, `B=48`):** `Q1 64.99% -> Q4 50.31% +/- 0.30%`.
  - **`Plain GRU` (100 days, `CE`, `B=48`):** `Q1 65.74% -> Q4 49.94% +/- 0.03%`.

---

# Stage 3 (`v3.1` Stress Tests, External POPGym Boundary, and Reward-Selected Presets)

Full calibrated Stage 3 report: [docs/STAGE3_SUMMARY.md](file:///docs/STAGE3_SUMMARY.md) (isolated `.venv_stage3`, blind seeds `8006..8015` & `9006..9015`).

- **Stage 3A (Replay-Free Revisit Savings, `n=5` blind `7001..7005`):** Included in Table S2-2 above (`+38.25%` `@ep50` / `+24.24%` AUC in-capacity; `+31.37%` `@ep50` / `+18.73%` AUC over 100 shifts vs Stage 1 `v2.1` `+0.09%`).
- **Stage 3E-1 (`POPGym` External Baseline, `n=10` blind `8006..8015`, honest negative boundary):**
  - `RepeatFirstEasy` (`4` acts): `PPO-GRU` **MMER `+0.680` / Final `+0.620`** (below published `1.00`, arXiv:2510.07151) vs frozen `v3.1` Native `-0.200 / -0.390`, 1-Bit `-0.280 / -0.490` (random `-0.50`).
  - `HigherLowerEasy` (`2` acts): `PPO-GRU` **MMER `+0.520` / Final `+0.490`** vs frozen `v3.1` Native `+0.100 / +0.060`, 1-Bit `+0.040 / +0.020` (random `0.00`).
  - `PositionOnlyCartPoleEasy` (`2` acts): `PPO-GRU` **MMER `+1.000` / Final `+0.990`** vs frozen `v3.1` Native `+0.080 / +0.070`, 1-Bit `+0.090 / +0.070` (random `+0.08`).
- **Stage 3B & 3D (T-Maze Readout Audit & Reward-Selected Presets, `n=10` / `n=5` blind `9006..9015`; 3D omitted from main paper):**
  - Stage 3B held-out ridge probe exposed `tanh(2.5)` squashing graded counts between `m1` (`68.1-70.6%`) and `e2` (`51.4-54.3%`).
  - Restoring `tanh(0.80 * m_gr)` lifted homogeneous `6+2` 7-click T-Maze to **`80.7%`** (`48D XOR 100.0% / 95.7%`).
  - Reward-selected presets (`k=3` pool) converged on `integrator_2+6` in `4/5` blind seeds and reached **`92.2% +/- 16.6%`** on 7-click T-Maze (above `SnAp-1` `69.9%` and `e-prop` `61.6%`), with high variance on `n=5` and an honest fixed-window (`W_sel=600`) trade-off on 3-Event XOR (`78.0%` vs `100.0%` homogeneous).
- **Stage 3C (Long-Delay `T=260` & `T=600` Training, `n=5` blind `9006..9010`, honest negative):** All 9 tested regimes (`v3.1` curriculum `45.6%`, `GRU Full-BPTT` curriculum `50.0%`, `TBPTT(20)` `49.7%`, event-timed homeostasis `47.8%`, event-timed SFA `52.2%` at `T=260` / `55.3%` at `T=600`) remained at chance.
- **Stage 3E-2 (EEG from 10 People, PhysioNet `eegmmidb` `S001..S010`, Pilot Omitted from Main Paper, Ridge ceiling `58.0%`):**
  - Within-person clean EEG: `v3.1` (`1-bit` RL) **`56.00%`** vs `GRU-CE` `57.11%` and `PPO-GRU` `60.00%` (with EMG bursts: `v3.1` `53.67%` vs `GRU-CE` `59.33%`).
  - Continual 10-person stream clean EEG (`All-10 / Late S8-10 / ZS Ret S1-3`): `v3.1 H=16` `55.2% / 52.0% / 54.7%` vs `PPO-GRU` `57.9% / 50.0% / 55.3%` and `Plain GRU` `57.6% / 46.2% / 54.7%` (with EMG bursts: `v3.1` drops to `50.7%` vs `GRU` `58.8%` - honest real-EEG boundary on dense 8-window trials).
- **Stage 3E-2b (EEG from 50 People, Real and Imagined Movement, PhysioNet `S001..S050`, Fists vs Feet, CAR 48D, Ridge ceiling `73.27%`, blind `9201..9205`, [s3e2b_real_physionet_50subj_100shifts_blind9201.json](file:///results/s3e2b_real_physionet_50subj_100shifts_blind9201.json)):**
  - **Protocol 2 (Pure 48D EEG, 100 Unbroken Shifts across 50 people, `n=5` blind):** Frozen `v3.1` (`1-bit` RL, no autograd or weight transport) shows no detectable plasticity loss (`Q1 66.75% -> Q4 66.88%`, `+0.13%`), outperforming `PPO-GRU` (`53.63%`) and `Plain GRU-CE` (`58.93%`), while tying simple linear decoders (`Ridge-60` `67.03%`, `Online-LogReg` `66.93%`) and `GRU+CBP` (`65.17%`). (Honest boundaries: supervised `GRU-CE` leads on stationary single-person decoding `72.0%` vs `67.9%`, unflipped control `71.5%` vs `67.6%`, and `+EMG` 48D `65.5%` CBP vs `61.2%` `v3.1` / `58.0%` `PPO-GRU`.)
  - **Protocol 3 (100-Shift Per-Session 128D vs Shared 48D Revisit Retention, `32` people, no task labels, `n=5` blind):** Under disclosed per-session 128D subspaces, `v3.1 H=48` (`97.9%` write-sparse) reaches `64.66%` zero-shot revisit (`+14.07% +/- 2.30%` savings), tying `linear_cols H=48` (`+15.85%`) and beating non-column baselines (`-1.34%` to `+4.43%`). Under one shared 48D projection, revisit savings vanish (`~0%`). See `docs/PAPER_EVIDENCE_SUMMARY_V32.md` for the unified frozen `v3.2` 10-seed + pre-registered `S051..S109` (`N=49` held-out people) paper tables.
