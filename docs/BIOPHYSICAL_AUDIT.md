# Formal Biophysical Locality, Footprint & Protocol Audit (v2)

This document audits every tensor, state variable, forward computation, feedback pathway, and synaptic update in `HierarchicalDendriticCircuit` (`src/dendritic_learning/models/dendritic_circuit.py`). Automated verification lives in `tests/test_biophysical_proofs.py` and `scripts/s1_p0_protocol_audit.py` (output: `results/s1_p0_protocol_audit.json`).

**Scientific Calibration:** All neuroscience citations (Schiller et al. 2000; Larkum 2013; Murayama et al. 2009; Sacramento et al. 2018; Buzsaki 2015; Adelman et al. 2012; Carandini & Heeger 2012) serve as mechanistic design motivation rather than quantitative physiological validation of cortical neurons. Likewise, `torch.is_grad_enabled() == False` verifies that PyTorch autograd is disabled, not biological plausibility on its own.

---

## 1. Exact Parameter & Memory Footprint Reconciliation (`M = 1`, `float32`)

Total persistent tensor memory per agent is **`573,068` bytes** (`0` unaccounted tensors, `0 B` replay buffer). Previous shorthand reporting `17,810` active forward parameters alongside `386,536 B` (~96.6K `float32`) of weight/mask tensors is reconciled byte-for-byte below:

| Category | Tensors | Active Non-Zero | Dense `float32` | Bytes | Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Forward Trainable** | `W1, W2, b2, W3, b3, L_lat` (+ `theta_v` in state) | **17,810** | **28,610** | 114,440 B | Forward inference & working memory |
| **Aux Trainable Learning** | `B1_fb, B2_fb, Q2` | **16,000** | **26,240** | 104,960 B | Top-down apical credit & SST cancellation (zero forward inference path) |
| **Frozen Masks & Buffers** | `W2_mask, B1_mask, b2_init, M2_sst, b_sst, C_trunk/T, tril_mask, cable_offset, B1_active_count` | 20,866 | **41,785** | 167,140 B | Fixed microcolumn sparsity masks (`163,840 B` from storing `W2_mask` and duplicate `B1_mask` as `float32`) |
| **Dynamic Neural State** | `m1, a_wta, c_sahp, e2_ema, latch_ca, theta_v, ema_x_energy, r_bar, dop_scale, last_act` | - | 613 | 2,456 B | Persistent `O(1)` continuous-time state |
| **Eligibility Traces** | `P_W1, E_W1, E_hebb_W1, E_hab_W1, E_W2, E_b2, E_W3, E_b3` | - | 46,018 | 184,072 B | Strictly causal local three-factor tags |
| **Grand Total** | All persistent tensors (`0 B` replay buffer) | **33,810 trainable** | **54,850 trainable** | **573,068 B (`429.7 KB` bool-mask)** | **Note: eligibility traces (`184.1 KB`) exceed forward weights (`71.2 KB` active / `114.4 KB` dense)** |

**Honest Scaling Scope:** At `1x` training length (`T ~ 16`), `GRU-26K Full-BPTT` (`326.8 KiB` incl. Adam state and tape) uses *less* total per-agent memory than `v2` (`419.6 KiB` bool-masked / `559.6 KiB` current `fp32`), and `SnAp-1` uses `298.0 KiB`. The claim is therefore strictly about **scaling with sequence length `T`**: `v2`'s memory stays constant as `T` grows, overtaking `GRU-26K Full-BPTT` around `T ~ 100-130` (`469.3 KiB` at `T=130`) and `PPO-GRU` (`567.5 KiB` at `T=130`), and reaching `3.7x` to `5.5x` lower memory by `T = 1,000` (`1,556.8 KiB` / `2,307.5 KiB`). Stage 1 P2 tests this directly by **training** on long-delay sequences (not only evaluating zero-shot).

To ensure dense baselines cannot be disadvantaged by structural mask capacity, Stage 1 P1 matches dense comparators across `~18K`, `~34K`, and `~96K` footprints.

---

## 2. Reconciled Mechanism Inventory (10 Explicit Components in 6 Functional Groups)

Every mechanism implemented in v2 maps 1-to-1 to an explicit ablation key:

1. **Dendritic Plateau Memory:** (1) Unipolar NMDA plateau latch + Grossberg shunting WTA (`no_latch`).
2. **Dendritic Coincidence Morphology:** (2) Oblique `Ca2+` coincidence trunks `C_trunk` (`no_trunk`).
3. **Top-Down Apical Credit:** (3) Continuous-time Martinotti SST tonic cancellation `Q2` (`no_sst`); (4) Zero-buffer unipolar SWR sleep feedback alignment `B1_fb, B2_fb` (`no_sleep`).
4. **Endogenous Working-Memory Reset:** (5) Calmodulin-SK (`n=4` Hill) post-action sAHP reset (`no_sahp`).
5. **Homeostatic & Gain Stability:** (6) Tree-level adaptive threshold homeostasis `theta_v / latch_ca` (`no_theta_homeo`); (7) Dendritic reversal-potential self-shunt `1 + 0.35 * v^2` (`no_self_shunt`); (8) L4 PV divisive normalization `0.75 + E/24` (`no_pv_norm`).
6. **Distractor Rejection & Lateral Decorrelation:** (9) Volley-gated Hill habituation-LTD `E_hab_W1` on `dop < 0` (`no_hab_ltd`); (10) Lower-triangular lateral inhibition `L_lat` (`no_lat_comp`, flagged as redundant pruning candidate for Stage 2).

---

## 3. Verification of Structural Constraints

- **Zero Autograd / Zero BPTT:** `torch.set_grad_enabled(False)` is enforced globally; zero tensors have `requires_grad=True`; `.backward()` is never called. Temporal credit assignment runs strictly forward via `O(1)` local eligibility traces.
- **Zero Weight Transport:** Static inspection confirms `W2.transpose` and `W3.transpose` never appear in `step()`. Feedback travels strictly through separate synapses `B1_fb` and `B2_fb`.
- **Zero-Buffer SWR Sleep (Explicit Non-Replay Definition):** AST inspection (`scripts/s1_p0_protocol_audit.py`) verifies that *SWR sleep alignment uses strictly fresh local spontaneous non-negative noise (`ReLU(N(0.25, 1))`) passed through local forward weights (`W2, W3`) to estimate local covariance updates for `B1_fb`, `B2_fb`, and `Q2`, storing and replaying zero sensory inputs, actions, rewards, or episode trajectories.*
- **Strict Temporal Causality:** `test_strict_causal_invariance` verifies `max_diff == 0.0` across all states and traces at step `t` when perturbing `x[t+1:]`.
- **Scalar Reward Broadcast:** `apply_dopamine` broadcasts a single scalar `r in {-1, +1}` (converted to scalar RPE `dop_norm`) identically across all synapses (`1 bit/episode`, zero shaping, zero class-label vectors).
- **Frozen Evaluation Bit-Identity (`test_frozen_eval_bit_identical`):** Verified that `train=False` freezes all `32` parameter tensors and slowly-adapting plasticity/homeostatic buffers (`W1..b3, L_lat, B1_fb, B2_fb, Q2, theta_v, latch_ca, e2_ema, ema_x_energy, P_W1..E_b3, r_bar, dop_scale, ep_count`) bit-for-bit across multi-episode `16x` evaluation passes. Only fast inference working-memory states (`m1, a_wta, c_sahp, last_act`) evolve at test time.
- **Explicit Eval Reset Disclosure:** During evaluation, recurrent baselines (`GRU`, `LSTM`, `PPO`, `e-prop`, `SnAp-1`) receive hard hidden-state resets between test episodes (`reset_episode=True`), whereas `v2` and `SurrogateDend` run continuously across test episodes with zero external state resets.
- **Explicit Inductive Bias Disclosure:** `v2`'s unipolar NMDA plateau latch (`plateau_leak = 0.9985`) is a **time-agnostic working-memory inductive bias by design**. Retaining accuracy at `16x` delay stretch is therefore partly structural rather than purely learned; comparisons against `GRU`/`LSTM` should be read as comparing a circuit with a built-in plateau-memory bias against a general recurrent net trained at `1x`, not an equal-footing generalization test.

---

## 4. Honest Disclosure of Modeling Idealizations & Limitations
1. **Decision/Outcome Timing Signal (`is_decision`):** The harness signals when the trial readout is queried and reward is delivered (analogous to an external Go cue + outcome delivery). Apical eligibility integration (`E_W1`, `E_W2`, `E_b2`) runs continuously on every step rather than being gated by `is_decision`.
2. **L4 Population Normalization (`x_energy`):** Divisive input normalization and volley detection pool total L4 feedforward input energy `||x_t||^2`, modeling local Layer-4 PV basket-cell gain control.
3. **Action-Space Scope:** Pure `1-bit` scalar-reward three-factor learning is scoped to low-cardinality action spaces; high-dimensional continuous motor or large-vocabulary outputs require factored or structured readout policies.
4. **Empirical 3-Event XOR Information Structure:** Over `200,000` simulated trials (`results/s1_p0_protocol_audit.json`), single-cue and pairwise mutual information with reward are empirically zero (`I_1way <= 0.000001 bits`, `I_2way <= 0.000004 bits`), while joint 3-cue MI is `0.999997 bits`.
