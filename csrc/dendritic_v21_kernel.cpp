#ifndef _WIN32
#define __declspec(x)
#endif
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>

static inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float reluf(float x) {
    return x > 0.0f ? x : 0.0f;
}

// Mode bitmask flags (match HierarchicalDendriticCircuit modes exactly)
static constexpr uint32_t FLAG_NO_LATCH      = 1u << 0;
static constexpr uint32_t FLAG_LEAKY_CTRL    = 1u << 1;
static constexpr uint32_t FLAG_NO_TRACES     = 1u << 2;
static constexpr uint32_t FLAG_NO_SAHP       = 1u << 3;
static constexpr uint32_t FLAG_NO_HAB_LTD    = 1u << 4;
static constexpr uint32_t FLAG_NO_THETA_HOM  = 1u << 5;
static constexpr uint32_t FLAG_NO_SST        = 1u << 6;
static constexpr uint32_t FLAG_NO_SELF_SHUNT = 1u << 7;
static constexpr uint32_t FLAG_NO_PV_NORM    = 1u << 8;
static constexpr uint32_t FLAG_NO_TRUNK      = 1u << 9;
static constexpr uint32_t FLAG_NO_LAT_COMP   = 1u << 10;
static constexpr uint32_t FLAG_ERASED_HAB    = 1u << 11;
static constexpr uint32_t FLAG_ACTIVE_EV_HAB = 1u << 12;

struct HyperParamsC {
    float gate_bias;
    float gate_volt_gain;
    float gate_occ_pen;
    float wta_self_gain;
    float wta_inh_gain;
    float plateau_leak;
    float trunk_theta;
    float trunk_beta;
    float theta_step_lr;
    float lat_lr;
    float apical_gain;
    float e_decay;
    float apical_lr;
    float hebb_lr;
    float hab_ltd_lr;
    float hab_volley_thresh;
    float hab_volley_k;
    float hab_event_thresh;
    float hab_event_k;
    float grade_gain;
    float grade_thresh;
    float grade_scale;
    float self_shunt_alpha;
    float dop_ltd_thresh;
    float sahp_decay;
    float sahp_k;
    float w1_target_norm;
    float sst_lr;
    float sst_decay;
    float ca_decay;
    float target_latch_ca;
};

extern "C" {

__declspec(dllexport) void dendritic_run_episode(
    int M, int T, int t_dec, int d_in, int d_pyr, int B, int K,
    int units_per_col, int d_sst, int n_graded, uint32_t flags,
    int train_flag, int apply_dop_flag, int ep_count_start, int n_threads,
    const HyperParamsC* hp_ptr,
    const float* seq,          // [T, M, d_in]
    const int64_t* target,     // [M]
    const float* u_rand,       // [M] uniform [0,1) from PyTorch RNG for action sampling
    const float* cable_offset, // [B]
    const float* C_trunk,      // [K, B]
    const float* tril_mask,    // [B, B]
    // Mutable model tensors (all contiguous float32 / int64, M-major)
    float* W1,                 // [M, d_pyr, B, d_in]
    float* L_lat,              // [M, d_pyr, B, B]
    const float* W2_mask,      // [M, d_pyr, U, col_feat_dim]
    float* W2,                 // [M, d_pyr, U, col_feat_dim]
    float* b2,                 // [M, d2]
    const float* b2_init,      // [M, d2]
    float* e2_ema,             // [M, d2]
    float* W3,                 // [M, 2, d2]
    float* b3,                 // [M, 2]
    const float* B1_fb,        // [M, d_pyr, col_feat_dim, U]
    const float* B2_fb,        // [M, d2, 2]
    const float* M2_sst,       // [M, d_sst, 2]
    const float* b_sst,        // [M, d_sst]
    float* Q2,                 // [M, d2, d_sst]
    float* theta_v,            // [M, d_pyr]
    float* latch_ca,           // [M, d_pyr]
    float* ema_x_energy,       // [M]
    float* ema_bg_energy,      // [M]
    float* ema_log_event,      // [M]
    float* m1,                 // [M, d_pyr, B]
    float* a_wta,              // [M, d_pyr, B]
    float* c_sahp,             // [M]
    float* P_W1,               // [M, d_pyr, B, d_in]
    float* E_W1,               // [M, d_pyr, B, d_in]
    float* E_hebb_W1,          // [M, d_pyr, B, d_in]
    float* E_hab_W1,           // [M, d_pyr, B, d_in]
    float* E_W2,               // [M, d_pyr, U, col_feat_dim]
    float* E_b2,               // [M, d2]
    float* E_W3,               // [M, 2, d2]
    float* E_b3,               // [M, 2]
    float* r_bar,              // [M]
    float* dop_scale,          // [M]
    int64_t* last_act,         // [M]
    float* out_correct         // [M]
) {
    const HyperParamsC hp = *hp_ptr;
    const int n_tree_feats = B + K;            // 32
    const int col_feat_dim = 2 * n_tree_feats; // 64
    const int d2 = d_pyr * units_per_col;      // 320
    const int B_bin = B - n_graded;

    const bool no_latch      = (flags & FLAG_NO_LATCH) != 0;
    const bool leaky_ctrl    = (flags & FLAG_LEAKY_CTRL) != 0;
    const bool no_traces     = (flags & FLAG_NO_TRACES) != 0;
    const bool no_sahp       = (flags & FLAG_NO_SAHP) != 0;
    const bool no_hab_ltd    = (flags & FLAG_NO_HAB_LTD) != 0;
    const bool no_theta_hom  = (flags & FLAG_NO_THETA_HOM) != 0;
    const bool no_sst        = (flags & FLAG_NO_SST) != 0;
    const bool no_self_shunt = (flags & FLAG_NO_SELF_SHUNT) != 0;
    const bool no_pv_norm    = (flags & FLAG_NO_PV_NORM) != 0;
    const bool no_trunk      = (flags & FLAG_NO_TRUNK) != 0;
    const bool no_lat_comp   = (flags & FLAG_NO_LAT_COMP) != 0;
    const bool erased_hab    = (flags & FLAG_ERASED_HAB) != 0;
    const bool active_ev_hab = (flags & FLAG_ACTIVE_EV_HAB) != 0;
    const bool use_hybrid    = (n_graded > 0) && (!no_latch) && (!leaky_ctrl);

    // Pre-extract trunk pairs for fast O(K) trunk projection (each row of C_trunk has two 1.0s)
    int trunk_i[64], trunk_j[64];
    for (int k = 0; k < K; ++k) {
        int a = -1, b = -1;
        for (int bi = 0; bi < B; ++bi) {
            if (C_trunk[k * B + bi] > 0.5f) {
                if (a < 0) a = bi; else b = bi;
            }
        }
        trunk_i[k] = a;
        trunk_j[k] = b;
    }

    omp_set_num_threads(n_threads);

    // Strictly deterministic OpenMP: static schedule over independent agents m=0..M-1;
    // every inner operation for agent m runs in fixed sequential order -> 0.0 bit drift!
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const size_t off_W1   = (size_t)m * d_pyr * B * d_in;
        const size_t off_L    = (size_t)m * d_pyr * B * B;
        const size_t off_W2   = (size_t)m * d_pyr * units_per_col * col_feat_dim;
        const size_t off_d2   = (size_t)m * d2;
        const size_t off_W3   = (size_t)m * 2 * d2;
        const size_t off_b3   = (size_t)m * 2;
        const size_t off_B1   = (size_t)m * d_pyr * col_feat_dim * units_per_col;
        const size_t off_B2   = (size_t)m * d2 * 2;
        const size_t off_Msst = (size_t)m * d_sst * 2;
        const size_t off_bsst = (size_t)m * d_sst;
        const size_t off_Q2   = (size_t)m * d2 * d_sst;
        const size_t off_pyr  = (size_t)m * d_pyr;
        const size_t off_m1   = (size_t)m * d_pyr * B;

        float* m_W1     = W1 + off_W1;
        float* m_L      = L_lat + off_L;
        const float* m_W2m = W2_mask + off_W2;
        float* m_W2     = W2 + off_W2;
        float* m_b2     = b2 + off_d2;
        const float* m_b2i = b2_init + off_d2;
        float* m_e2ema  = e2_ema + off_d2;
        float* m_W3     = W3 + off_W3;
        float* m_b3     = b3 + off_b3;
        const float* m_B1 = B1_fb + off_B1;
        const float* m_B2 = B2_fb + off_B2;
        const float* m_Msst = M2_sst + off_Msst;
        const float* m_bsst = b_sst + off_bsst;
        float* m_Q2     = Q2 + off_Q2;
        float* m_th     = theta_v + off_pyr;
        float* m_lca    = latch_ca + off_pyr;
        float* m_m1     = m1 + off_m1;
        float* m_awta   = a_wta + off_m1;
        float* m_PW1    = P_W1 + off_W1;
        float* m_EW1    = E_W1 + off_W1;
        float* m_Ehebb  = E_hebb_W1 + off_W1;
        float* m_Ehab   = E_hab_W1 + off_W1;
        float* m_EW2    = E_W2 + off_W2;
        float* m_Eb2    = E_b2 + off_d2;
        float* m_EW3    = E_W3 + off_W3;
        float* m_Eb3    = E_b3 + off_b3;

        float c_s = c_sahp[m];
        float emax = ema_x_energy[m];
        float emabg = ema_bg_energy[m];
        float emalog = ema_log_event[m];

        // Stack-allocated L1-resident scratch buffers (zero heap allocation!)
        float v_depol[16 * 8];
        float b_drive[16 * 8];
        float b_slope[16 * 8];
        float occ_old[16 * 8];
        float g1_arr[16 * 8];
        float soma[16 * 32];
        float slp_trunk[16 * 24];
        float e2_arr[320];
        float slp2_arr[320];
        float de2_arr[320];
        float va_col[16 * 64];
        float rs2_arr[32];

        for (int t = 0; t < T; ++t) {
            const bool is_dec = (t == t_dec);
            const float* x = seq + ((size_t)t * M + m) * d_in;

            // 0. Endogenous calmodulin-SK (n=4 Hill) sAHP
            float c2 = c_s * c_s;
            float c4 = c2 * c2;
            float r_val = c4 / (c4 + hp.sahp_k);
            c_s *= hp.sahp_decay;
            float a_val = 1.0f - r_val;
            float eff_leak = hp.plateau_leak * (1.0f - 0.85f * r_val);

            // Input energy
            float x_sq_sum = 0.0f;
            for (int d = 0; d < d_in; ++d) x_sq_sum += x[d] * x[d];
            float x_energy = x_sq_sum + 1.0f;
            float x_norm = std::sqrt(x_sq_sum);
            if (x_norm < 1e-6f) x_norm = 1e-6f;
            float pv_div = (no_pv_norm || leaky_ctrl) ? 1.0f : (0.75f + x_energy / 24.0f);

            // 1 & 2. Dendritic branch projections + NMDA gate + WTA (+ graded branches)
            for (int p = 0; p < d_pyr; ++p) {
                const float th = m_th[p];
                float* p_m1 = m_m1 + p * B;
                float* p_aw = m_awta + p * B;
                float* p_vd = v_depol + p * B;
                float* p_bd = b_drive + p * B;
                float* p_bs = b_slope + p * B;
                float* p_oc = occ_old + p * B;
                float* p_g1 = g1_arr + p * B;

                for (int b = 0; b < B; ++b) {
                    const float* w_row = m_W1 + (p * B + b) * d_in;
                    float u = 0.0f;
                    for (int d = 0; d < d_in; ++d) u += w_row[d] * x[d];
                    float vd = u > 0.0f ? u : 0.0f;
                    float bd = std::tanh(0.85f * vd);
                    p_vd[b] = vd;
                    p_bd[b] = bd;
                    p_bs[b] = ((u > 0.0f) ? 1.0f : 0.05f) * (1.0f - bd * bd);
                    p_oc[b] = p_m1[b];
                }

                float tree_latches = 0.0f;
                if (use_hybrid) {
                    float surp[8], drv[8];
                    for (int b = 0; b < B_bin; ++b) {
                        float ve = reluf(p_vd[b] - th);
                        surp[b] = fast_sigmoid(hp.gate_bias + hp.gate_volt_gain * ve - hp.gate_occ_pen * p_oc[b] - 8.0f * r_val);
                        float av = -4.5f * p_oc[b] + 2.60f * std::tanh(1.10f * reluf(p_vd[b] - 0.65f * th)) + cable_offset[b] - 0.75f;
                        drv[b] = fast_sigmoid(3.5f * av) * a_val;
                        p_aw[b] *= (1.0f - 0.80f * r_val);
                    }
                    for (int it = 0; it < 7; ++it) {
                        float sum_a = 0.0f;
                        for (int b = 0; b < B_bin; ++b) sum_a += p_aw[b];
                        for (int b = 0; b < B_bin; ++b) {
                            float gaba = sum_a - p_aw[b];
                            float ng = reluf(1.0f + hp.wta_self_gain * p_aw[b] - hp.wta_inh_gain * gaba);
                            float at = clampf(drv[b] * ng, 0.0f, 1.0f);
                            p_aw[b] += 0.30f * (at - p_aw[b]);
                        }
                    }
                    for (int b = 0; b < B_bin; ++b) {
                        float g = surp[b] * p_aw[b] * a_val;
                        p_g1[b] = g;
                        p_m1[b] = (eff_leak * p_oc[b]) * (1.0f - g) + g * p_bd[b];
                        if (g > 0.30f) tree_latches += 1.0f;
                    }
                    for (int b = B_bin; b < B; ++b) {
                        p_g1[b] = 0.0f;
                        float vge = reluf(p_vd[b] - hp.grade_thresh);
                        float grd = std::tanh(0.85f * vge / pv_div);
                        p_m1[b] = clampf(eff_leak * p_oc[b] + a_val * hp.grade_gain * grd, 0.0f, 3.0f);
                    }
                } else {
                    if (no_latch) {
                        for (int b = 0; b < B; ++b) p_g1[b] = 0.45f * a_val;
                    } else if (leaky_ctrl) {
                        for (int b = 0; b < B; ++b) p_g1[b] = 0.08f * a_val;
                    } else {
                        float surp[8], drv[8];
                        for (int b = 0; b < B; ++b) {
                            float ve = reluf(p_vd[b] - th);
                            surp[b] = fast_sigmoid(hp.gate_bias + hp.gate_volt_gain * ve - hp.gate_occ_pen * p_oc[b] - 8.0f * r_val);
                            float av = -4.5f * p_oc[b] + 2.60f * std::tanh(1.10f * reluf(p_vd[b] - 0.65f * th)) + cable_offset[b] - 0.75f;
                            drv[b] = fast_sigmoid(3.5f * av) * a_val;
                            p_aw[b] *= (1.0f - 0.80f * r_val);
                        }
                        for (int it = 0; it < 7; ++it) {
                            float sum_a = 0.0f;
                            for (int b = 0; b < B; ++b) sum_a += p_aw[b];
                            for (int b = 0; b < B; ++b) {
                                float gaba = sum_a - p_aw[b];
                                float ng = reluf(1.0f + hp.wta_self_gain * p_aw[b] - hp.wta_inh_gain * gaba);
                                float at = clampf(drv[b] * ng, 0.0f, 1.0f);
                                p_aw[b] += 0.30f * (at - p_aw[b]);
                            }
                        }
                        for (int b = 0; b < B; ++b) p_g1[b] = surp[b] * p_aw[b] * a_val;
                    }
                    for (int b = 0; b < B; ++b) {
                        float g = p_g1[b];
                        p_m1[b] = (eff_leak * p_oc[b]) * (1.0f - g) + g * p_bd[b];
                        if (g > 0.30f) tree_latches += 1.0f;
                    }
                }

                if (train_flag && !no_theta_hom && !leaky_ctrl) {
                    m_lca[p] = m_lca[p] * (1.0f - (1.0f - hp.ca_decay) * a_val) + tree_latches * a_val;
                    m_th[p] = clampf(m_th[p] + hp.theta_step_lr * a_val * (m_lca[p] - hp.target_latch_ca), 0.35f, 2.40f);
                }

                // 3. Oblique Ca2+ coincidence trunks
                float* p_soma = soma + p * n_tree_feats;
                float* p_st = slp_trunk + p * K;
                for (int b = 0; b < B; ++b) {
                    float sc = (use_hybrid && b >= B_bin) ? hp.grade_scale : 2.5f;
                    p_soma[b] = std::tanh(sc * p_m1[b]);
                }
                if (no_trunk || leaky_ctrl) {
                    for (int k = 0; k < K; ++k) {
                        p_soma[B + k] = 0.0f;
                        p_st[k] = 0.0f;
                    }
                } else {
                    for (int k = 0; k < K; ++k) {
                        float z = p_soma[trunk_i[k]] + p_soma[trunk_j[k]] - hp.trunk_theta;
                        float h = fast_sigmoid(hp.trunk_beta * z);
                        p_soma[B + k] = h;
                        p_st[k] = hp.trunk_beta * h * (1.0f - h);
                    }
                }
            }

            // 4. L2/3 Coincidence Readout + SFA + Local PV Shunting
            float ema_step = 0.015f * a_val;
            for (int p = 0; p < d_pyr; ++p) {
                const float* s_cur = soma + p * n_tree_feats;
                const float* s_nxt = soma + ((p + 1) % d_pyr) * n_tree_feats;
                float sfa_col[32];
                float pv_sum = 0.0f;
                for (int u = 0; u < units_per_col; ++u) {
                    const int idx2 = p * units_per_col + u;
                    const float* w2_row = m_W2 + (p * units_per_col + u) * col_feat_dim;
                    float vb = m_b2[idx2];
                    for (int f = 0; f < n_tree_feats; ++f) vb += w2_row[f] * s_cur[f];
                    for (int f = 0; f < n_tree_feats; ++f) vb += w2_row[n_tree_feats + f] * s_nxt[f];
                    float sig = fast_sigmoid(2.2f * vb);
                    if (train_flag) {
                        m_e2ema[idx2] = m_e2ema[idx2] * (1.0f - ema_step) + ema_step * sig;
                    }
                    float sfa = sig - m_e2ema[idx2];
                    sfa_col[u] = sfa;
                    pv_sum += sfa;
                    slp2_arr[idx2] = 2.2f * sig * (1.0f - sig);
                }
                float pv_mean = pv_sum / (float)units_per_col;
                for (int u = 0; u < units_per_col; ++u) {
                    e2_arr[p * units_per_col + u] = sfa_col[u] - pv_mean;
                }
            }

            // Motor logits
            float lg_raw0 = m_b3[0], lg_raw1 = m_b3[1];
            for (int i = 0; i < d2; ++i) {
                lg_raw0 += m_W3[i] * e2_arr[i];
                lg_raw1 += m_W3[d2 + i] * e2_arr[i];
            }
            float lg0 = train_flag ? (1.50f * std::tanh(lg_raw0 / 1.50f)) : lg_raw0;
            float lg1 = train_flag ? (1.50f * std::tanh(lg_raw1 / 1.50f)) : lg_raw1;
            float mx = lg0 > lg1 ? lg0 : lg1;
            float ex0 = std::exp(lg0 - mx), ex1 = std::exp(lg1 - mx);
            float inv_s = 1.0f / (ex0 + ex1);
            float pr0 = ex0 * inv_s, pr1 = ex1 * inv_s;

            if (is_dec) {
                if (train_flag) {
                    last_act[m] = (u_rand[m] < pr0) ? 0 : 1;
                } else {
                    last_act[m] = (lg_raw1 > lg_raw0) ? 1 : 0;
                }
            }

            // 5. Online Plasticity & Eligibility Traces (ONLY when train_flag != 0)
            if (train_flag) {
                emax = emax * (1.0f - 0.005f * a_val) + 0.005f * a_val * x_energy;
                float ema_ev_geom = 8.0f;
                if (active_ev_hab) {
                    float bg_r = (x_energy < emabg ? 0.02f : 0.002f) * a_val;
                    emabg += bg_r * (x_energy - emabg);
                    if (x_energy > 2.20f * emabg) {
                        emalog += 0.02f * a_val * (std::log(x_energy > 1e-4f ? x_energy : 1e-4f) - emalog);
                    }
                    ema_ev_geom = std::exp(emalog);
                }

                float hill_gain = 0.0f;
                if (!no_hab_ltd && !leaky_ctrl) {
                    float v_exc = active_ev_hab
                        ? reluf(x_energy / (ema_ev_geom + 1e-6f) - hp.hab_event_thresh)
                        : reluf(x_energy / (emax + 1e-6f) - hp.hab_volley_thresh);
                    float hk = active_ev_hab ? hp.hab_event_k : hp.hab_volley_k;
                    float ve2 = v_exc * v_exc;
                    hill_gain = ve2 / (ve2 + hk);
                }
                float hab_dec_base = 0.992f * (1.0f - 0.85f * r_val);
                float inv_xnorm1 = 1.0f / (x_norm + 1.0f);

                // A & B: Update P_W1, E_hab_W1, L_lat, E_hebb_W1
                for (int p = 0; p < d_pyr; ++p) {
                    const float th = m_th[p];
                    const float* p_vd = v_depol + p * B;
                    const float* p_bs = b_slope + p * B;
                    const float* p_oc = occ_old + p * B;
                    const float* p_g1 = g1_arr + p * B;

                    float u_eff[8];
                    if (no_lat_comp || leaky_ctrl || n_graded > 0) {
                        for (int b = 0; b < B; ++b) u_eff[b] = p_vd[b];
                    } else {
                        float v_fp[8], fpg[8];
                        float vmax = 0.0f;
                        for (int b = 0; b < B; ++b) {
                            if (p_vd[b] > vmax) vmax = p_vd[b];
                            fpg[b] = (p_oc[b] < 0.35f) ? a_val : 0.0f;
                            v_fp[b] = p_vd[b] * fpg[b];
                        }
                        float* p_L = m_L + p * B * B;
                        for (int b = 0; b < B; ++b) {
                            float li = 0.0f;
                            for (int b2i = 0; b2i < b; ++b2i) li += p_L[b * B + b2i] * v_fp[b2i];
                            u_eff[b] = reluf(p_vd[b] - li);
                        }
                        if (vmax > 0.45f) {
                            for (int b = 0; b < B; ++b) {
                                for (int b2i = 0; b2i < b; ++b2i) {
                                    float fpm = fpg[b] * fpg[b2i];
                                    if (fpm > 0.0f) {
                                        float dL = u_eff[b] * v_fp[b2i] - 0.04f * p_L[b * B + b2i];
                                        p_L[b * B + b2i] = clampf(p_L[b * B + b2i] + hp.lat_lr * dL * fpm, 0.0f, 2.5f);
                                    }
                                }
                            }
                        }
                    }

                    for (int b = 0; b < B; ++b) {
                        float vd = p_vd[b];
                        float ss = (no_self_shunt || leaky_ctrl) ? 1.0f : (1.0f + hp.self_shunt_alpha * vd * vd);
                        float inv_sh = 1.0f / (ss * pv_div);

                        float ret_p, w_p, hebb_g;
                        if (no_latch) {
                            ret_p = 0.65f * (1.0f - 0.85f * r_val);
                            w_p = a_val;
                            hebb_g = p_g1[b];
                        } else if (leaky_ctrl) {
                            ret_p = 0.92f * (1.0f - 0.85f * r_val);
                            w_p = 0.08f * a_val;
                            hebb_g = p_g1[b];
                        } else if (use_hybrid && b >= B_bin) {
                            float gr_act = (vd > hp.grade_thresh) ? 1.0f : 0.0f;
                            ret_p = no_traces ? 0.0f : eff_leak;
                            w_p = hp.grade_gain * (0.15f + 0.85f * gr_act) * a_val;
                            hebb_g = hp.grade_gain * gr_act * a_val;
                        } else {
                            float g = p_g1[b];
                            ret_p = no_traces ? 0.0f : ((1.0f - g) * eff_leak);
                            float pg = (vd > 0.75f * th) ? (0.03f * (1.0f - p_oc[b])) : 0.0f;
                            w_p = (g > pg ? g : pg) * a_val;
                            hebb_g = g;
                        }

                        const size_t row_off = (size_t)(p * B + b) * d_in;
                        float* pw = m_PW1 + row_off;
                        float* ehb = m_Ehebb + row_off;
                        float* eha = m_Ehab + row_off;

                        const float p_scale = w_p * p_bs[b] * inv_sh;
                        const float h_scale = hebb_g * std::tanh(u_eff[b]) * inv_sh * a_val;
                        const float hab_dec = erased_hab ? ret_p : hab_dec_base;
                        const float hab_sc  = (!no_hab_ltd && !leaky_ctrl) ? (vd * hill_gain * inv_xnorm1 * a_val) : 0.0f;

                        for (int d = 0; d < d_in; ++d) {
                            float xd = x[d];
                            pw[d] = ret_p * pw[d] + p_scale * xd;
                            ehb[d] = ret_p * ehb[d] + h_scale * xd;
                            if (!no_hab_ltd && !leaky_ctrl) {
                                eha[d] = hab_dec * eha[d] + hab_sc * xd;
                            }
                        }
                    }
                }

                // C. Continuous-Time Martinotti SST Cancellation + Apical Credit
                float e3_0 = 1.2f + std::tanh(1.5f * lg0);
                float e3_1 = 1.2f + std::tanh(1.5f * lg1);
                float rs2_norm = 1.0f;
                for (int s = 0; s < d_sst; ++s) {
                    float rs = fast_sigmoid(m_Msst[s * 2] * e3_0 + m_Msst[s * 2 + 1] * e3_1 + m_bsst[s]);
                    rs2_arr[s] = rs;
                    rs2_norm += rs * rs;
                }
                float inv_rs2 = 1.0f / rs2_norm;

                float u3_0 = e3_0, u3_1 = e3_1;
                if (is_dec) {
                    float va3_0 = ((last_act[m] == 0) ? 1.0f : 0.0f) - pr0;
                    float va3_1 = ((last_act[m] == 1) ? 1.0f : 0.0f) - pr1;
                    u3_0 += va3_0;
                    u3_1 += va3_1;
                    for (int i = 0; i < d2; ++i) {
                        m_EW3[i] = va3_0 * e2_arr[i];
                        m_EW3[d2 + i] = va3_1 * e2_arr[i];
                    }
                    m_Eb3[0] = va3_0;
                    m_Eb3[1] = va3_1;
                }

                float e_dec_val = no_traces ? 0.0f : hp.e_decay;
                float e_dec_eff = e_dec_val * (1.0f - 0.85f * r_val);
                float q2_step = hp.sst_lr * a_val;

                for (int i = 0; i < d2; ++i) {
                    float sst_i = 0.0f;
                    if (!no_sst) {
                        const float* qrow = m_Q2 + i * d_sst;
                        for (int s = 0; s < d_sst; ++s) sst_i += qrow[s] * rs2_arr[s];
                    }
                    float b2_dot = m_B2[i * 2] * u3_0 + m_B2[i * 2 + 1] * u3_1;
                    float va2_raw = b2_dot - sst_i;
                    float va2 = hp.apical_gain * va2_raw;
                    if (!is_dec && !no_sst) {
                        float* qrow = m_Q2 + i * d_sst;
                        float sc = va2_raw * inv_rs2;
                        for (int s = 0; s < d_sst; ++s) {
                            float dq = sc * rs2_arr[s] - hp.sst_decay * qrow[s];
                            qrow[s] = clampf(qrow[s] + q2_step * dq, -6.0f, 6.0f);
                        }
                    }
                    float de2 = va2 * slp2_arr[i] * a_val;
                    de2_arr[i] = de2;
                    m_Eb2[i] = e_dec_eff * m_Eb2[i] + de2;
                }

                // Back-project d_e2 through B1_fb to microcolumn features & update E_W2
                for (int p = 0; p < d_pyr; ++p) {
                    const float* s_cur = soma + p * n_tree_feats;
                    const float* s_nxt = soma + ((p + 1) % d_pyr) * n_tree_feats;
                    const float* de2_p = de2_arr + p * units_per_col;
                    const float* b1_p = m_B1 + p * col_feat_dim * units_per_col;
                    float* vac_p = va_col + p * col_feat_dim;

                    for (int f = 0; f < col_feat_dim; ++f) {
                        const float* b1_row = b1_p + f * units_per_col;
                        float acc = 0.0f;
                        for (int u = 0; u < units_per_col; ++u) acc += b1_row[u] * de2_p[u];
                        vac_p[f] = acc;
                    }
                    for (int u = 0; u < units_per_col; ++u) {
                        const size_t r2 = (size_t)(p * units_per_col + u) * col_feat_dim;
                        float* ew2_r = m_EW2 + r2;
                        const float* wm_r = m_W2m + r2;
                        const float de_u = de2_p[u];
                        for (int f = 0; f < n_tree_feats; ++f) {
                            ew2_r[f] = e_dec_eff * ew2_r[f] + (de_u * s_cur[f]) * wm_r[f];
                        }
                        for (int f = 0; f < n_tree_feats; ++f) {
                            int fi = n_tree_feats + f;
                            ew2_r[fi] = e_dec_eff * ew2_r[fi] + (de_u * s_nxt[f]) * wm_r[fi];
                        }
                    }
                }

                // Combine microcolumn apical feedback + passive cable propagation down C_trunk -> update E_W1
                for (int p = 0; p < d_pyr; ++p) {
                    const int p_prev = (p + d_pyr - 1) % d_pyr;
                    const float* vac_cur = va_col + p * col_feat_dim;
                    const float* vac_prv = va_col + p_prev * col_feat_dim + n_tree_feats;
                    const float* p_st = slp_trunk + p * K;

                    float va1_b[8];
                    for (int b = 0; b < B; ++b) va1_b[b] = vac_cur[b] + vac_prv[b];
                    if (!no_trunk && !leaky_ctrl) {
                        for (int k = 0; k < K; ++k) {
                            float vt = (vac_cur[B + k] + vac_prv[B + k]) * p_st[k];
                            va1_b[trunk_i[k]] += vt;
                            va1_b[trunk_j[k]] += vt;
                        }
                    }
                    for (int b = 0; b < B; ++b) {
                        const size_t row_off = (size_t)(p * B + b) * d_in;
                        float* ew1 = m_EW1 + row_off;
                        const float* pw1 = m_PW1 + row_off;
                        const float v1 = va1_b[b];
                        for (int d = 0; d < d_in; ++d) {
                            ew1[d] = e_dec_eff * ew1[d] + v1 * pw1[d];
                        }
                    }
                }
            }

            // Trigger endogenous SK sAHP wave AFTER decision step
            if (is_dec && !no_sahp) {
                c_s = 1.0f;
            }

            // 6. Apply phasic dopamine RPE update right at t_dec if requested
            if (is_dec && train_flag && apply_dop_flag) {
                float corr = (last_act[m] == target[m]) ? 1.0f : 0.0f;
                out_correct[m] = corr;
                float rew = corr * 2.0f - 1.0f;
                float dop = rew - r_bar[m];
                r_bar[m] = 0.96f * r_bar[m] + 0.04f * rew;
                float ad = std::fabs(dop);
                if (ad < 0.25f) ad = 0.25f;
                dop_scale[m] = 0.95f * dop_scale[m] + 0.05f * ad;
                float wu = (float)(ep_count_start + 1) / 15.0f;
                if (wu > 1.0f) wu = 1.0f;
                float dn = wu * clampf(dop / dop_scale[m], -1.5f, 1.5f);
                float neg_rpe = reluf(hp.dop_ltd_thresh - dn);

                // Update W1 + soft norm homeostasis + decay tags
                for (int pb = 0; pb < d_pyr * B; ++pb) {
                    const size_t ro = (size_t)pb * d_in;
                    float* w1r = m_W1 + ro;
                    float* ew1 = m_EW1 + ro;
                    float* ehb = m_Ehebb + ro;
                    float* eha = m_Ehab + ro;
                    float sq = 0.0f;
                    for (int d = 0; d < d_in; ++d) {
                        float dw = hp.apical_lr * (dn * clampf(ew1[d], -1.4f, 1.4f))
                                 + hp.hebb_lr * (dn * clampf(ehb[d], -1.2f, 1.2f));
                        if (!no_hab_ltd && !leaky_ctrl) {
                            dw -= hp.hab_ltd_lr * (neg_rpe * clampf(eha[d], -1.5f, 1.5f));
                        }
                        float wn = w1r[d] + dw;
                        w1r[d] = wn;
                        sq += wn * wn;
                        ew1[d] *= 0.06f;
                        ehb[d] *= 0.06f;
                        eha[d] *= 0.06f;
                    }
                    float norm_sc = 0.92f + 0.08f * (hp.w1_target_norm / (std::sqrt(sq) + 1e-6f));
                    for (int d = 0; d < d_in; ++d) {
                        w1r[d] = clampf(w1r[d] * norm_sc, -3.5f, 3.5f);
                    }
                }

                // Update W2, b2, W3, b3 + tag consumption
                const size_t n_w2 = (size_t)d_pyr * units_per_col * col_feat_dim;
                for (size_t i = 0; i < n_w2; ++i) {
                    m_W2[i] = clampf(0.9995f * m_W2[i] + 0.28f * (dn * clampf(m_EW2[i], -1.0f, 1.0f)), -4.5f, 4.5f) * m_W2m[i];
                    m_EW2[i] *= 0.06f;
                }
                for (int i = 0; i < d2; ++i) {
                    m_b2[i] = clampf(m_b2i[i] + 0.999f * (m_b2[i] - m_b2i[i]) + 0.08f * (dn * clampf(m_Eb2[i], -1.0f, 1.0f)), -2.8f, 2.8f);
                    m_Eb2[i] *= 0.06f;
                }
                for (int i = 0; i < 2 * d2; ++i) {
                    m_W3[i] = clampf(0.9985f * m_W3[i] + 0.022f * (dn * clampf(m_EW3[i], -1.0f, 1.0f)), -5.0f, 5.0f);
                    m_EW3[i] *= 0.06f;
                }
                for (int i = 0; i < 2; ++i) {
                    m_b3[i] = clampf(0.997f * m_b3[i] + 0.008f * (dn * clampf(m_Eb3[i], -1.0f, 1.0f)), -2.0f, 2.0f);
                    m_Eb3[i] *= 0.06f;
                }
            } else if (is_dec) {
                out_correct[m] = (last_act[m] == target[m]) ? 1.0f : 0.0f;
            }
        }

        c_sahp[m] = c_s;
        ema_x_energy[m] = emax;
        ema_bg_energy[m] = emabg;
        ema_log_event[m] = emalog;
    }
}

} // extern "C"
