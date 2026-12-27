"""
Key-Anchored Paper Number Verifier (zero training, <2s).

Verifies 107 key-anchored headline, table, and appendix metrics in the paper against their exact
named JSON files and key paths in results/ (no fuzzy value matching across logs).
"""

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
_CACHE = {}


def load_json(name):
    if name not in _CACHE:
        p = RES / name
        if not p.exists():
            raise FileNotFoundError(f"Missing sealed JSON log: {p}")
        _CACHE[name] = json.loads(p.read_text(encoding="utf-8"))
    return _CACHE[name]


def get_path(obj, path_tuple):
    cur = obj
    for part in path_tuple:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"Key path '{'/'.join(path_tuple)}' failed at '{part}'")
    return cur


# (label, json_filename, key_path_tuple, paper_value, tol)
CHECKS = [
    # --- Core parity & random maps (Section 5.1, Table 2) ---
    ("LDH orig 1x parity (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("v33_H38_curve", "4800", "mean"), 97.26, 0.01),
    ("LDH orig 2x parity (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("v33_H38_curve", "9600", "mean"), 99.70, 0.01),
    ("LDH orig 1x parity (12001, n=20)", "rev_suite4_fresh12001_prereg.json", ("ldh_fresh_ref", "K2_xor_1x_n20", "mean"), 95.36, 0.01),
    ("LDH orig 1x RM (12001, n=20)", "rev_suite4_fresh12001_prereg.json", ("ldh_fresh_ref", "K2_randmap_1x_n20", "mean"), 95.66, 0.01),
    ("LDH orig 1x parity (14001, n=10)", "rev_suite6_brc_and_matched_compute_fresh14001.json", ("ldh_fresh_14001", "K2_xor_1x", "mean"), 96.60, 0.01),
    ("LDH orig 1x parity (15001, n=20)", "rev_suite7_final_4checks_fresh15001.json", ("ldh_orig_fresh15001", "K2_xor_1x_n20", "mean"), 96.73, 0.01),
    ("LDH orig 1x RM (15001, n=20)", "rev_suite7_final_4checks_fresh15001.json", ("ldh_orig_fresh15001", "K2_randmap_1x_n20", "mean"), 93.96, 0.01),
    ("LDH orig 1x parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_orig_pg", "K2_xor_1x", "mean"), 95.99, 0.01),
    ("LDH orig 1x RM (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_orig_pg", "K2_randmap_1x", "mean"), 93.29, 0.01),
    ("LDH pure PG no e3_rate 1x parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_pure_pg_no_e3", "K2_xor_1x", "mean"), 89.36, 0.01),
    ("LDH pure PG no e3_rate 1x RM (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_pure_pg_no_e3", "K2_randmap_1x", "mean"), 91.98, 0.01),
    ("LDH-likelihood 1x parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_likelihood", "K2_xor_1x", "mean"), 99.96, 0.01),
    ("LDH-likelihood 1x parity (15001, n=20)", "rev_suite7_final_4checks_fresh15001.json", ("check4_ldh_reward_likelihood", "ldh_rl_blind_n20", "K2_xor_1x", "mean"), 99.98, 0.01),
    ("LDH-likelihood 300 epr parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_likelihood", "K2_xor_300_epr", "mean"), 93.18, 0.01),
    ("LDH-likelihood 400 epr parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_likelihood", "K2_xor_400_epr", "mean"), 99.16, 0.01),
    ("LDH-likelihood 1x RM (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_likelihood", "K2_randmap_1x", "mean"), 99.28, 0.01),
    ("LDH-likelihood 4x RM (15001, n=20)", "rev_suite7_final_4checks_fresh15001.json", ("check4_ldh_reward_likelihood", "ldh_rl_blind_n20", "K2_randmap_4x", "mean"), 99.03, 0.01),
    ("Standard Hybrid likelihood 4x RM (15001, n=20)", "rev_suite7_final_4checks_fresh15001.json", ("check4_ldh_reward_likelihood", "hybrid_rl_blind_n20", "K2_randmap_4x", "mean"), 99.99, 0.01),
    ("Matched-Clip Hybrid 300 epr parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check82_matched_clip_hybrid", "blind_n20", "K2_xor_300_epr", "mean"), 83.77, 0.01),
    ("Matched-Clip Hybrid 400 epr parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check82_matched_clip_hybrid", "blind_n20", "K2_xor_400_epr", "mean"), 94.34, 0.01),
    ("Matched-Clip Hybrid 1x parity (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check82_matched_clip_hybrid", "blind_n20", "K2_xor_1x", "mean"), 98.94, 0.01),
    ("Matched-Clip Hybrid 1x RM (16001, n=20)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check82_matched_clip_hybrid", "blind_n20", "K2_randmap_1x", "mean"), 98.52, 0.01),

    # --- Unfiltered & Gated Backprop Columns (Table 2, Section 5.1-5.2) ---
    ("Pure BP-LDH likelihood 1x parity (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("raw_blind", "K2_xor_raw_pure_bp_ldh_reward_likelihood_1p", "1x", "mean"), 51.60, 0.01),
    ("Unfiltered GRU 4p lik 1x parity (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("raw_blind", "K2_xor_raw_gru_reward_likelihood_4p", "1x", "mean"), 51.10, 0.01),
    ("Unfiltered GRU 1p lik 1x RM (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("raw_blind", "K2_randmap_raw_gru_reward_likelihood_1p", "1x", "mean"), 89.70, 0.01),
    ("Unfiltered GRU 4p lik 1x RM (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("raw_blind", "K2_randmap_raw_gru_reward_likelihood_4p", "1x", "mean"), 91.35, 0.01),
    ("Unfiltered BRC 1p lik 1x parity (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check1_lower_lr", "blind", "brc1x_lowlr_n10", "mean"), 50.26, 0.01),
    ("Unfiltered BRC 4p lik 1x parity (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("raw_blind", "K2_xor_raw_brc_reward_likelihood_4p", "1x", "mean"), 52.75, 0.01),
    ("Unfiltered BRC 1p CE matched GF (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check1_lower_lr", "blind", "brcmc_lowlr_n10", "mc", "mean"), 91.78, 0.01),
    ("Unfiltered BRC 4p CE 4x parity (14001, n=10)", "rev_suite6_brc_and_matched_compute_fresh14001.json", ("blind_results", "brc_ce_4pass_4x", "mean"), 97.75, 0.01),
    ("Unfiltered GRU 4p PPO 48x parity (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("gru_cols_sweep", "1bit_rl_replay4", "48x", "mean"), 97.92, 0.01),
    ("Hybrid BP-LDH PG 1x parity (15001, n=20)", "rev_suite7_final_4checks_fresh15001.json", ("check1_lower_lr", "blind", "hyb_pg_lowlr_n20", "1x", "mean"), 85.46, 0.01),
    ("Gate (a) BRC 1p lik 1x parity (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check3_energy_gated", "blind_n10", "gate_a_suppress_brc_reward_likelihood_1p", "1x", "mean"), 99.97, 0.01),
    ("Gate (a) BRC 1p PG 1x parity (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check3_energy_gated", "blind_n10", "gate_a_suppress_brc_ldh_pg_1p", "1x", "mean"), 81.80, 0.01),
    ("Gate (a) GRU 1p lik 1x parity (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check3_energy_gated", "blind_n10", "gate_a_suppress_gru_reward_likelihood_1p", "1x", "mean"), 80.22, 0.01),
    ("Gate (a) GRU 1p PG 1x parity (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check3_energy_gated", "blind_n10", "gate_a_suppress_gru_ldh_pg_1p", "1x", "mean"), 54.34, 0.01),
    ("Gate (a) GRU 4p lik 1x parity (16001, n=10)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check84_gru_upper_lr_grid", "gate_a_gru_4p", "blind_n10", "mean"), 97.44, 0.01),
    ("Wide single-col LDH H=1 1x parity (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("size_controls", "v33_H1_wide_1M", "acc", "mean"), 49.32, 0.01),
    ("Routed Linear H=38 1x parity (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("size_controls", "linear_cols_H38", "acc", "mean"), 50.41, 0.01),
    ("Routed Linear H=38 1x RM (11001, n=10)", "rev_suite3_randmap_bpldh_brc_blind11001.json", ("part_a_randmap_8rule", "routed_linear_1x", "mean"), 59.51, 0.01),

    # --- Ablations, Extended 48x, SHJ Types, Oracle (Section 5.2) ---
    ("LDH extended 48x parity (11001, n=10)", "rev_suite2_ldh48x_sleep_retention_blind11001.json", ("ldh_8rule_extended_curve_n10", "230400", "mean"), 99.89, 0.01),
    ("LDH no_hab_ltd 8-Rule 1x (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("efficiency_ablations", "no_hab_ltd", "1x", "mean"), 57.71, 0.01),
    ("LDH no_latch 8-Rule 1x (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("efficiency_ablations", "no_latch", "1x", "mean"), 48.85, 0.01),
    ("LDH no_trunk 8-Rule 1x (11001, n=10)", "v33_8rule_and_gru_sweep_blind11001.json", ("efficiency_ablations", "no_trunk", "1x", "mean"), 87.15, 0.01),
    ("Oracle MLP lik K=2 1x (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("oracle_blind_n10", "K2_xor_oracle_mlp_reward_likelihood_1p", "mean"), 100.00, 0.01),
    ("Oracle MLP lik K=8 1x (12001, n=10)", "rev_suite4_fresh12001_prereg.json", ("oracle_blind_n10", "K8_oracle_mlp_reward_likelihood_1p", "mean"), 99.79, 0.01),
    ("SHJ Type V orig LDH 4x (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check4_ldh_reward_likelihood", "and_flip_80rules_fresh15001", "ldh_orig", "4x", "mean"), 88.36, 0.01),
    ("SHJ Type V LDH-lik 4x (15001, n=10)", "rev_suite7_final_4checks_fresh15001.json", ("check4_ldh_reward_likelihood", "and_flip_80rules_fresh15001", "ldh_rl", "4x", "mean"), 99.16, 0.01),
    ("SHJ Type V LDH-lik 4x (16001, n=10)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83a_shj6_ldh_likelihood", "and_flip", "acc_4x", "mean"), 99.11, 0.01),
    ("SHJ Type VI LDH-lik 4x (16001, n=10)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83a_shj6_ldh_likelihood", "3cue_xor", "acc_4x", "mean"), 100.00, 0.01),

    # --- Continual 100/300 Shifts, Filtered BRC, Sleep (Section 5.3) ---
    ("100-shift orig LDH H=32 Q4 (11001, n=10)", "v33_core_and_ablations_blind11001.json", ("part_c_continual_100_300", "v33_H32_100sh", "q4", "mean"), 98.28, 0.01),
    ("300-shift orig LDH H=32 Q4 (11001, n=10)", "v33_core_and_ablations_blind11001.json", ("part_c_continual_100_300", "v33_H32_300sh", "q4", "mean"), 98.56, 0.01),
    ("100-shift CBP Q4 (11001, n=10)", "v33_core_and_ablations_blind11001.json", ("part_c_continual_100_300", "cbp_100sh", "q4", "mean"), 75.12, 0.01),
    ("100-shift 48x Routed GRU RL Q4 (11001, n=5)", "v33_xor100_gru_budget_sweep_blind11001.json", ("gru_cols_sweep", "gru_cols_1bit_rl_replay4_48x", "q4", "mean"), 69.11, 0.01),
    ("100-shift 48x Routed GRU CE Q4 (11001, n=5)", "v33_xor100_gru_budget_sweep_blind11001.json", ("gru_cols_sweep", "gru_cols_ce_replay4_48x", "q4", "mean"), 69.46, 0.01),
    ("100-shift LDH-lik H=32 Q4 (16001, n=10)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83c_100shift_continual", "results_n10", "ldh_likelihood_H32", "q4", "mean"), 99.83, 0.01),
    ("100-shift LDH-lik H=1 Q4 (16001, n=10)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83c_100shift_continual", "results_n10", "ldh_likelihood_H1", "q4", "mean"), 98.46, 0.01),
    ("100-shift Gate (a) BRC H=32 Q4 (16001, n=10)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83c_100shift_continual", "results_n10", "gate_a_brc_H32", "q4", "mean"), 94.41, 0.01),
    ("Sleep no_sleep 8-Rule 1x (11001, n=10)", "rev_suite2_ldh48x_sleep_retention_blind11001.json", ("sleep_ablation_8rule_n10", "no_sleep", "1x", "mean"), 74.40, 0.01),
    ("Sleep init_only 8-Rule 1x (11001, n=10)", "rev_suite2_ldh48x_sleep_retention_blind11001.json", ("sleep_ablation_8rule_n10", "init_only", "1x", "mean"), 94.18, 0.01),

    # --- Boundaries: Distractor Sweep, Multi-action, 4-cue, Extra Benchmarks (Section 5.4, App. B, Table 4) ---
    ("Distractor 1.0x LDH parity 1x (13001, n=10)", "rev_suite5_distractor_and_4p5x_fresh13001.json", ("distractor_energy_sweep", "ldh", "K2_xor", "1.0x", "1x", "mean"), 49.91, 0.01),
    ("Distractor 10.0x LDH parity 1x (13001, n=10)", "rev_suite5_distractor_and_4p5x_fresh13001.json", ("distractor_energy_sweep", "ldh", "K2_xor", "10.0x", "1x", "mean"), 65.00, 0.05),
    ("3-cue K=4 LDH-lik 8x (16001, n=5)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83b_multiaction_and_clip", "3cue_K4_rand__ldh_lik_clip15", "8x", "mean"), 100.00, 0.01),
    ("3-cue K=8 LDH-lik 8x (16001, n=5)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83b_multiaction_and_clip", "3cue_K8_rand__ldh_lik_clip15", "8x", "mean"), 99.42, 0.01),
    ("3-cue K=16 decoy orig clip 3.50 8x (16001, n=5)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83b_multiaction_and_clip", "3cue_K16_decoy__ldh_orig_clip35", "8x", "mean"), 78.77, 0.01),
    ("3-cue K=16 decoy LDH-lik clip 1.50 8x (16001, n=5)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83b_multiaction_and_clip", "3cue_K16_decoy__ldh_lik_clip15", "8x", "mean"), 88.95, 0.01),
    ("3-cue K=16 decoy LDH-lik clip 3.50 8x (16001, n=5)", "suite8_mechanistic_and_scaling_fresh16001.json", ("check83b_multiaction_and_clip", "3cue_K16_decoy__ldh_lik_clip35", "8x", "mean"), 99.67, 0.01),
    ("4-cue K=16 PPO-GRU 48x (11001, n=5)", "v33_test_a_multi_action_blind11001.json", ("summary_by_K", "16", "gru_replay4", "final_acc", "mean"), 96.70, 0.01),
    ("4-cue K=16 orig LDH 48x (11001, n=5)", "v33_test_a_multi_action_blind11001.json", ("summary_by_K", "16", "v3.3", "final_acc", "mean"), 16.10, 0.01),
    ("4-cue XOR B=10 6-latch 8x (13001, n=5)", "rev_suite5_distractor_and_4p5x_fresh13001.json", ("clean_4p5x_testa_and_latch_control", "4cue_K2_xor_B10g4_E4.5", "8x", "mean"), 99.40, 0.01),
    ("Single-task T-Maze 7-Click (11001, n=10)", "v33_core_and_ablations_blind11001.json", ("part_a_core_tmaze", "tmaze_7click", "mean"), 71.66, 0.01),
    ("Poisson clicks 0x (11001, n=5)", "v33_limitations_and_flops_blind11001.json", ("poisson_clicks_v33", "dist_0x", "acc_1x", "mean"), 85.15, 0.01),
    ("Poisson clicks 4.5x (11001, n=5)", "v33_limitations_and_flops_blind11001.json", ("poisson_clicks_v33", "dist_4.5x", "acc_1x", "mean"), 68.93, 0.01),
    ("Table 4 v3.2 100-shift Q4 (10001, n=10)", "cleanup_v32_core_10seed_blind10001.json", ("part_c_continual_100_300", "v32_H32_100sh", "q4", "mean"), 90.37, 0.01),
    ("Table 4 v3.2 8-Rule 1x (10001, n=10)", "final_fix3_v32_eff_and_1x_ablations_blind10001.json", ("part_a_8rule_efficiency_ablations", "full_v32", "1x_600", "mean"), 89.19, 0.01),
    ("App C SST-off 8-Rule 1x (10001, n=10)", "final_fix3b_no_sst_check_blind10001.json", ("8rule_no_sst", "1x", "mean"), 95.76, 0.01),

    # --- Full 53-Subject / 32-Subject EEG (Table 3, Table 4, Fig. 5b, Section 5.4) ---
    ("EEG P1 LDH H=1 (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "v33_H1", "mean"), 68.14, 0.01),
    ("EEG P1 Default Ridge (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "ridge_last60", "mean"), 67.09, 0.01),
    ("EEG P1 Online LogReg (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "online_logreg", "mean"), 68.33, 0.01),
    ("EEG P1 Plain GRU (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "plain", "mean"), 71.20, 0.01),
    ("EEG P1 GRU+CBP (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "cbp", "mean"), 71.20, 0.01),
    ("EEG P1 GRU+S&P (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "sp", "mean"), 70.75, 0.01),
    ("EEG P1 GRU+L2-Init (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "l2_init", "mean"), 71.25, 0.01),
    ("EEG P1 GRU+LN+WD (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "ln_wd", "mean"), 70.12, 0.01),
    ("EEG P1 PPO-GRU (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p1_person_N53", "ppo", "mean"), 70.21, 0.01),
    ("EEG P2 LDH H=1 Seed Q4 (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p2_seed_n10", "v33_H1", "q4", "mean"), 68.83, 0.01),
    ("EEG P2 v3.2 H=1 Seed Q4 (N=53, n=10)", "v33_eeg_full53_blind11001.json", ("p2_seed_n10", "v32_H1", "q4", "mean"), 66.49, 0.01),
    ("EEG P2 LDH H=1 Person All (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_all_N53", "v33_H1", "mean"), 68.34, 0.01),
    ("EEG P2 LDH H=1 Person Q4 (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_q4_N53", "v33_H1", "mean"), 68.16, 0.01),
    ("EEG P2 Tuned Ridge Person All (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_all_N53", "ridge_win_tuned", "mean"), 71.88, 0.01),
    ("EEG P2 Tuned ExpRidge Person All (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_all_N53", "ridge_exp_tuned", "mean"), 71.79, 0.01),
    ("EEG P2 Tuned LogReg Person All (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_all_N53", "logreg_tuned", "mean"), 68.44, 0.01),
    ("EEG P2 GRU+CBP Person All (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_all_N53", "cbp", "mean"), 66.85, 0.01),
    ("EEG P2 GRU+CBP Person Q4 (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_q4_N53", "cbp", "mean"), 65.19, 0.01),
    ("EEG P2 PPO-GRU Person All (N=53)", "v33_eeg_full53_blind11001.json", ("p2_person_all_N53", "ppo", "mean"), 55.62, 0.01),
    ("EEG P3 128D LDH H=48 Purity (N=32)", "v33_eeg_full53_blind11001.json", ("p3_seed_n10", "per_session_128d", "v33_H48", "col_purity", "mean"), 98.68, 0.01),
    ("EEG P3 128D LDH H=48 Person ZS_sav (N=32)", "v33_eeg_full53_blind11001.json", ("p3_person_N32", "per_session_128d", "v33_H48", "zs_sav", "mean"), 14.82, 0.01),
    ("EEG P3 128D LDH H=48 Seed ZS_sav (N=32)", "v33_eeg_full53_blind11001.json", ("p3_seed_n10", "per_session_128d", "v33_H48", "zs_sav", "mean"), 14.97, 0.01),
    ("EEG P3 128D v3.2 H=48 Seed ZS_sav (N=32)", "v33_eeg_full53_blind11001.json", ("p3_seed_n10", "per_session_128d", "v32_H48", "zs_sav", "mean"), 14.41, 0.01),
    ("EEG P3 Shared 48D LDH H=48 Purity (N=32)", "v33_eeg_full53_blind11001.json", ("p3_seed_n10", "shared_48d", "v33_H48", "col_purity", "mean"), 14.57, 0.01),
    ("EEG P3 Shared 48D LDH H=1 Person All (N=32)", "v33_eeg_full53_blind11001.json", ("p3_person_N32", "shared_48d", "v33_H1", "all", "mean"), 68.93, 0.01),
    ("EEG P3 Shared 48D LDH H=48 Person All (N=32)", "v33_eeg_full53_blind11001.json", ("p3_person_N32", "shared_48d", "v33_H48", "all", "mean"), 56.57, 0.01),
    ("EEG P3 Shared 48D Routed Linear Person All (N=32)", "v33_eeg_full53_blind11001.json", ("p3_person_N32", "shared_48d", "linear_cols_H48", "all", "mean"), 54.26, 0.01),
    ("EEG P3 Shared 48D LDH H=48 Seed ZS_sav (N=32)", "v33_eeg_full53_blind11001.json", ("p3_seed_n10", "shared_48d", "v33_H48", "zs_sav", "mean"), 0.61, 0.01),
    ("EEG P3 Shared 48D LDH H=48 Person ZS_sav (N=32)", "v33_eeg_full53_blind11001.json", ("p3_person_N32", "shared_48d", "v33_H48", "zs_sav", "mean"), 0.59, 0.01),
]


def main():
    failures = []
    for label, jf, keypath, expected, tol in CHECKS:
        val = float(get_path(load_json(jf), keypath))
        if abs(val - expected) > tol:
            failures.append((label, jf, "/".join(keypath), expected, val))
        else:
            print(f"  OK   {label:52s} = {val:8.2f}  ({jf} :: {'/'.join(keypath)})")

    # Verify exact 80-seed fresh parity aggregate across all 5 fresh blocks (12001..16020)
    blocks = [
        ("rev_suite4_fresh12001_prereg.json", ("ldh_fresh_ref", "K2_xor_1x_n20", "per_unit")),
        ("rev_suite5_distractor_and_4p5x_fresh13001.json", ("distractor_energy_sweep", "ldh", "K2_xor", "4.5x", "1x", "per_unit")),
        ("rev_suite6_brc_and_matched_compute_fresh14001.json", ("ldh_fresh_14001", "K2_xor_1x", "per_unit")),
        ("rev_suite7_final_4checks_fresh15001.json", ("ldh_orig_fresh15001", "K2_xor_1x_n20", "per_unit")),
        ("suite8_mechanistic_and_scaling_fresh16001.json", ("check81_tonic_e3_ablation", "ldh_orig_pg", "K2_xor_1x", "per_unit")),
    ]
    all80 = []
    for jf, kp in blocks:
        all80.extend(get_path(load_json(jf), kp))
    assert len(all80) == 80, f"Expected 80 fresh seeds, got {len(all80)}"
    m80, sd80 = float(np.mean(all80)), float(np.std(all80, ddof=1))
    assert abs(m80 - 96.22) <= 0.01 and abs(sd80 - 2.14) <= 0.01, f"80-seed mismatch: {m80:.2f} / {sd80:.2f}"
    print(f"  OK   {'80-seed fresh parity aggregate (mean / SD)':52s} = {m80:.2f}% / {sd80:.2f}%")

    all90 = list(get_path(load_json("v33_8rule_and_gru_sweep_blind11001.json"), ("v33_H38_curve", "4800", "per_unit"))) + all80
    assert len(all90) == 90
    m90 = float(np.mean(all90))
    assert abs(m90 - 96.34) <= 0.01, f"90-seed mismatch: {m90:.2f}"
    print(f"  OK   {'90-seed all-block parity aggregate (incl. 11001)':52s} = {m90:.2f}%")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print(f"\nALL {len(CHECKS) + 2} KEY-ANCHORED CHECKS PASSED.")


if __name__ == "__main__":
    main()
