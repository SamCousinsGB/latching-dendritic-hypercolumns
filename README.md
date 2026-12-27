# Latching Dendritic Hypercolumns (LDH)

**Preprint (Zenodo DOI):** [10.5281/zenodo.25585724](https://doi.org/10.5281/zenodo.25585724)

Code, archived protocol files (`configs/protocol_*.json`), C++ AVX2/OpenMP kernels, and sealed JSON experimental logs for *Latching Dendritic Hypercolumns: Learning Parity Locally from One-Bit Reward*.

## 1. Environment Setup

Tested on Python 3.11 with CPU-only PyTorch (`configs/requirements_v33.txt`, pinning `torch 2.16.0+cpu` with CPU `MT19937`, `numpy 2.4.6`, and `scipy 1.17.1`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r configs/requirements_v33.txt
```

## 2. Building the C++ Kernels

LDH runs in pure PyTorch (`src/dendritic_learning/models/cortical_hypercolumns_v3.py`) or via drop-in C++ AVX2/OpenMP kernels in `csrc/` (`csrc/dendritic_v3_rl_kernel.cpp` matches PyTorch within `5.29e-7`). Python loaders automatically search for `.so`, `.dylib`, and `.dll` in `csrc/`.

### Linux (`g++`)

```bash
for k in dendritic_v21_kernel dendritic_v3_kernel dendritic_v3_rl_kernel; do
  g++ -O3 -mavx2 -mfma -fopenmp -shared -fPIC "-D__declspec(x)=" \
      "csrc/${k}.cpp" -o "csrc/${k}.so"
done
```

### macOS (`clang++` / Homebrew `g++`)

```bash
# On Apple Silicon remove -mavx2 -mfma; with Homebrew GCC (e.g. g++-14):
for k in dendritic_v21_kernel dendritic_v3_kernel dendritic_v3_rl_kernel; do
  g++-14 -O3 -fopenmp -shared -fPIC "-D__declspec(x)=" \
      "csrc/${k}.cpp" -o "csrc/${k}.dylib"
done
```

### Windows (MSVC Developer Prompt)

```cmd
cl /O2 /arch:AVX2 /openmp /LD csrc\dendritic_v21_kernel.cpp /Fe:csrc\dendritic_v21_kernel.dll
cl /O2 /arch:AVX2 /openmp /LD csrc\dendritic_v3_kernel.cpp /Fe:csrc\dendritic_v3_kernel.dll
cl /O2 /arch:AVX2 /openmp /LD csrc\dendritic_v3_rl_kernel.cpp /Fe:csrc\dendritic_v3_rl_kernel.dll
```

## 3. Instant Verification Against Sealed Logs (< 10 seconds)

### Check 107 headline and table metrics against named JSON keys (no C++ build needed, < 2s)

```bash
python scripts/verify_paper_numbers.py
```

### Run PyTorch/C++ parity unit test and summary determinism check (requires built `csrc/dendritic_v3_kernel`, fails loudly if unbuilt, < 10s)

```bash
python scripts/reproduce_paper_v33.py --quick-verify
```

### Regenerate all 5 publication figures and LaTeX tables from sealed JSONs

```bash
python scripts/generate_figures_and_tables.py
```

## 4. Full End-to-End Reproduction

### Real Human EEG Download and 53-Subject Evaluation

`scripts/v33_eeg_full53_eval.py` downloads PhysioNet EEGMMI (`S051..S109`, excluding the 6 corrupted/128 Hz subjects `{88, 89, 92, 100, 104, 106}`) via `mne.datasets.eegbci.load_data` with 3x retry (raising on any failed download, zero silent exclusions), caches the 53-subject 48D common-average-referenced features, retunes linear baselines on `9501..9503`, and runs P1 (`N=53`), P2 (`N=53`, 100 shifts), and P3 (`N=32`, 100 shifts):

```bash
python scripts/v33_eeg_full53_eval.py
```

### Core Synthetic Suite Verification (`--verify-match`, ~2 hours on multi-core CPU)

```bash
python scripts/reproduce_paper_v33.py --verify-match
```

In our clean-environment verification run on Windows with the pinned packages in `configs/requirements_v33.txt`, `--verify-match` matched within `<= 0.02%` (25/26 exact; 100-shift Q4 98.28% vs. 98.26%, tolerance `<= 0.15%`). Other operating systems, compilers, or PyTorch builds may differ slightly by seed. On the shared `11001..11010` seed block, original LDH 600-episode parity spans 97.01% (PyTorch step-wise), 97.26% (core C++ benchmark), and 97.61% (multi-checkpoint script) due to minor RNG call-order differences across harnesses and PyTorch vs. C++ float32 reduction order.

## 5. Complete Seed-Block, Script, and Sealed JSON Log Map

| Experiment Block / Paper Section | Seeds / Cohort | Script(s) | Sealed JSON Log(s) in `results/` |
|---|---|---|---|
| Core LDH, 100/300-shift, 28,800-ep GRU, single-task ablations, T-Maze, Poisson clicks, memory crossover (Fig. 4a, App. B) | `11001..11010` (`n=10/5`) | `scripts/v33_step1_core_100_300_and_ablations.py`, `scripts/v33_step2_8rule_curve_controls_and_gru_sweep.py`, `scripts/v33_limitations_and_flops.py`, `scripts/final_fix2_xor100_gru_budget_sweep.py`, `scripts/prepaper_test_a_multi_action.py` | `v33_core_and_ablations_blind11001.json`, `v33_8rule_and_gru_sweep_blind11001.json`, `v33_limitations_and_flops_blind11001.json`, `v33_xor100_gru_budget_sweep_blind11001.json`, `v33_test_a_multi_action_blind11001.json`, `verify_v32_vs_v33_same_script.json` |
| Extended 28,800-ep LDH, sleep ablation, retention, Shepard types, random maps, oracle/latch diagnostics (Fig. 3a/b, Fig. 4b, App. E) | `11001..11010` (`n=10/5`) | `scripts/rev_suite2_ldh_48x_sleep_and_retention.py`, `scripts/rev_suite3_randmap_bpldh_brc.py`, `scripts/rev_diag_boolean6_and_thetav.py` | `rev_suite2_ldh48x_sleep_retention_blind11001.json`, `rev_suite3_randmap_bpldh_brc_blind11001.json`, `rev_diag_boolean6_and_thetav_used11001.json`, `v33_diag_test_a_k16_and_plateau_blind11001.json`, `v33_test_b1_gru_plus_latch_blind11001.json`, `v33_test_b1b_gru_oracle_memory_blind11001.json` |
| Oracle controls, unfiltered 600-ep GRU/BRC/Pure Backprop-LDH (Table 2, Fig. 2a, App. E) | `12001..12020` (`n=10/20`) | `scripts/rev_suite4_fresh12001_prereg.py`, `scripts/rev_suite4b_sgd_fixed_ratio.py` | `rev_suite4_fresh12001_prereg.json`, `rev_suite4b_sgd_fixed_ratio_exploratory.json` |
| Distractor sweep (`1.0x`-`10.0x`), 4-cue `B=10` latch control (Fig. 5a, Sec. 5.7) | `13001..13010` (`n=10/5`) | `scripts/rev_suite5_distractor_sweep_and_4p5x_testa.py` | `rev_suite5_distractor_and_4p5x_fresh13001.json` |
| Unfiltered BRC 600-2,400 eps and matched compute (Table 2, Fig. 3a) | `14001..14010` (`n=10`) | `scripts/rev_suite6_brc_and_matched_compute.py` | `rev_suite6_brc_and_matched_compute_fresh14001.json` |
| Loudness Gate (a)/(b), lower-LR check, `LDH-likelihood`, Type V replication (Table 2, Fig. 2b, Sec. 5.2-5.5) | `15001..15020` (`n=10/20`) | `scripts/rev_suite7_final_4checks_fresh15001.py`, `scripts/rev_suite7_resume_fast.py` | `rev_suite7_final_4checks_fresh15001.json` |
| Tonic `e3_rate` ablation, Matched-Clip Hybrid, all 6 Shepard types, `K=4/8/16` + clip 3.50, 100-shift `LDH-likelihood` and Gate (a) BRC, GRU upper-LR grid (Table 2, Fig. 2a/b, Fig. 3a/b, Fig. 4a) | `16001..16020` (`n=5/10/20`) | `scripts/rev_suite8_final_reviewer_checks.py` | `suite8_mechanistic_and_scaling_fresh16001.json` |
| Real human EEG P1/P2/P3 (`N=53` / `N=32`, plus archived 49-subject logs) (Table 3, Fig. 5b, App. C) | `S051..S109`, `11001..11010` (`n=10`) | `scripts/v33_eeg_full53_eval.py` | `v33_eeg_full53_blind11001.json`; archived 49-subject logs: `v33_fresh_eeg_s51_s109_blind11001.json`, `v33_eeg_tuned_simple_rivals_blind11001.json`, `v33_eeg_per_person_stats_blind11001.json` |
| Martinotti SST-on vs. SST-off ablations and POPGym (App. B, App. C) | `10001..10010`, `8006..8010` | `scripts/final_fix3_v32_eff_and_1x_ablations.py`, `scripts/final_fix3b_no_sst_check.py`, `scripts/cleanup_step1_5_7_v32_core_suite.py` | `cleanup_v32_core_10seed_blind10001.json`, `cleanup_step4_budget_sweep_blind10001.json`, `cleanup_step4b_800eval_replay_blind10001.json`, `cleanup_step4c_ce_wide_and_compute_blind10001.json`, `cleanup_step6_fresh_eeg_s51_s109_blind10101.json`, `final_fix3_v32_eff_and_1x_ablations_blind10001.json`, `final_fix3b_no_sst_check_blind10001.json`, `s3_popgym_3e1_blind8006.json` |


## Citation

`ibtex
@misc{cousins2026ldh,
  title     = {Latching Dendritic Hypercolumns: Learning Parity Locally from One-Bit Reward},
  author    = {Cousins, Sam},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25585724},
  url       = {https://doi.org/10.5281/zenodo.25585724}
}
`

## License

MIT License (see `LICENSE`).
