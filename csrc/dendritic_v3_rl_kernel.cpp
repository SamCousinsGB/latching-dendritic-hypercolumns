#ifndef _WIN32
#define __declspec(x)
#endif
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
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

static inline void orthonormalize_rows_inplace(float* R, int r_rank, int d_in) {
    for (int i = 0; i < r_rank; ++i) {
        float* vi = R + i * d_in;
        for (int j = 0; j < i; ++j) {
            const float* uj = R + j * d_in;
            float dot = 0.0f;
            for (int d = 0; d < d_in; ++d) dot += vi[d] * uj[d];
            for (int d = 0; d < d_in; ++d) vi[d] -= dot * uj[d];
        }
        float n2 = 0.0f;
        for (int d = 0; d < d_in; ++d) n2 += vi[d] * vi[d];
        float inv_n = 1.0f / (std::sqrt(n2) + 1e-6f);
        for (int d = 0; d < d_in; ++d) vi[d] *= inv_n;
    }
}

extern "C" {

__declspec(dllexport) void dendritic_v3_run_episode(
    int M, int H, int T, int t_dec, int d_in, int d_pyr, int B, int K,
    int units_per_col, int d_sst, int n_graded, int r_rank, int d3,
    int use_1step_wta, int train_flag, int feedback_vector_flag, int event_timed_homeo_flag, int ablation_flags, int n_threads,
    float w3_lr, float sahp_decay, float sahp_k, float sst_decay, float graded_readout_gain, float rl_lr_scale,
    const float* seq,          // [T, M, d_in]
    const int64_t* target,     // [M]
    const float* u_rand,       // [M] uniform [0,1)
    const float* cable_offset, // [B]
    const float* C_trunk,      // [K, B]
    // Hypercolumn-indexed weights [M, H, ...]
    float* W1,                 // [M, H, d_pyr, B, d_in]
    const float* W2_mask,      // [M, H, d_pyr, U, col_feat_dim]
    float* W2,                 // [M, H, d_pyr, U, col_feat_dim]
    float* b2,                 // [M, H, d2]
    const float* b2_init,      // [M, H, d2]
    float* e2_ema,             // [M, H, d2]
    float* W3,                 // [M, H, 2, d2]
    float* b3,                 // [M, H, 2]
    const float* B1_fb,        // [M, H, d_pyr, col_feat_dim, U]
    const float* B2_fb,        // [M, H, d2, 2]
    const float* M2_sst,       // [M, d_sst, 2]
    const float* b_sst,        // [M, d_sst]
    float* Q2,                 // [M, H, d2, d_sst]
    float* R_sub,              // [M, H, r_rank, d_in]
    float* b_route,            // [M, H]
    float* h_usage,            // [M, H]
    int64_t* h_ep_count,       // [M, H]
    int64_t* r_filled,         // [M, H]
    int64_t* unrouted_ep,      // [M]
    float* theta_v,            // [M, H, d_pyr]
    float* latch_ca,           // [M, H, d_pyr]
    float* r_bar,              // [M, H]
    float* dop_scale,          // [M, H]
    // Shared sensory trackers & episode working memory [M, ...]
    float* ema_bg_energy,      // [M]
    float* ema_log_event,      // [M]
    int64_t* bg_seeded,        // [M]
    float* event_n,            // [M]
    float* m1,                 // [M, d_pyr, B]
    float* a_wta,              // [M, d_pyr, B]
    float* c_sahp,             // [M]
    float* P_W1,               // [M, d_pyr, B, d_in]
    float* E_hebb_W1,          // [M, d_pyr, B, d_in]
    float* E_hab_W1,           // [M, d_pyr, B, d_in]
    int64_t* last_act,         // [M]
    int64_t* active_h_out,     // [M]
    int64_t* learn_out,        // [M] 1 if replica m performed a weight update on active_h_out[m]
    float* out_correct,        // [M]
    float* out_dw1_sample,     // optional [d_pyr * B * d_in] for m==0 (NULL if not requested)
    float* out_dw2_sample      // optional [d_pyr * U * col_feat_dim] for m==0 (NULL if not requested)
) {
    const int n_tree_feats = B + K;
    const int col_feat_dim = 2 * n_tree_feats;
    const int d2 = d_pyr * units_per_col;
    const int B_bin = B - n_graded;
    const bool abl_no_latch       = (ablation_flags & 1) != 0;
    const bool abl_no_hab_ltd     = (ablation_flags & 2) != 0;
    const bool abl_no_traces      = (ablation_flags & 4) != 0;
    const bool abl_no_trunk       = (ablation_flags & 8) != 0;
    const bool abl_no_sst         = (ablation_flags & 16) != 0;
    const bool abl_no_theta_homeo = (ablation_flags & 32) != 0;
    const bool abl_no_e3_rate     = (ablation_flags & 64) != 0;
    const bool abl_wide_clip      = (ablation_flags & 128) != 0;
    const float ca_decay = 0.97f;
    const float target_latch_ca = (3.0f * ((float)B_bin / (float)B) / 16.0f) / (1.0f - ca_decay);
    const float target_latch_ca_ev = (3.0f * ((float)B_bin / (float)B) / 5.0f) / (1.0f - ca_decay);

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

    const size_t sz_W1_h  = (size_t)d_pyr * B * d_in;
    const size_t sz_W2_h  = (size_t)d_pyr * units_per_col * col_feat_dim;
    const size_t sz_B1_h  = (size_t)d_pyr * col_feat_dim * units_per_col;
    const size_t sz_W3_h  = (size_t)d3 * d2;
    const size_t sz_B2_h  = (size_t)d2 * d3;
    const size_t sz_Q2_h  = (size_t)d2 * d_sst;
    const size_t sz_R_h   = (size_t)r_rank * d_in;

    omp_set_num_threads(n_threads);

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        std::vector<float> v_depol(d_pyr * B);
        std::vector<float> b_drive(d_pyr * B);
        std::vector<float> b_slope(d_pyr * B);
        std::vector<float> occ_old(d_pyr * B);
        std::vector<float> g1_arr(d_pyr * B);
        std::vector<float> soma(d_pyr * n_tree_feats);
        std::vector<float> slp_trunk(d_pyr * K);
        std::vector<float> e2_arr(d2);
        std::vector<float> slp2_arr(d2);
        std::vector<float> de2_arr(d2);
        std::vector<float> va_col(d_pyr * col_feat_dim);
        std::vector<float> sfa_buf(units_per_col);
        std::vector<float> x_unit(d_in);
        std::vector<float> cue_buf;
        cue_buf.reserve(8 * d_in);
        int n_cues_ep = 0;

        float* m_m1    = m1 + (size_t)m * d_pyr * B;
        float* m_awta  = a_wta + (size_t)m * d_pyr * B;
        float* m_PW1   = P_W1 + (size_t)m * sz_W1_h;
        float* m_Ehebb = E_hebb_W1 + (size_t)m * sz_W1_h;
        float* m_Ehab  = E_hab_W1 + (size_t)m * sz_W1_h;
        const float* m_Msst = M2_sst + (size_t)m * d_sst * d3;
        const float* m_bsst = b_sst + (size_t)m * d_sst;

        float c_s = c_sahp[m];
        float emabg = ema_bg_energy[m];
        float emalog = ema_log_event[m];
        int64_t seeded = bg_seeded[m];
        float ev_n = event_n[m];
        int h_a = (int)active_h_out[m];
        if (h_a < 0 || h_a >= H) h_a = 0;
        bool h_locked = (H == 1);
        int64_t did_learn = 0;

        float ep_corr = 0.0f;

        for (int t = 0; t < T; ++t) {
            const bool is_dec = (t == t_dec);
            const float* x = seq + ((size_t)t * M + m) * d_in;

            float c2 = c_s * c_s;
            float c4 = c2 * c2;
            float r_eff = c4 / (c4 + sahp_k);
            c_s *= sahp_decay;
            float a_eff = 1.0f - r_eff;
            float eff_leak = 0.9985f * (1.0f - 0.85f * r_eff);

            float x_sq = 0.0f;
            for (int d = 0; d < d_in; ++d) x_sq += x[d] * x[d];
            float x_energy = x_sq + 1.0f;
            float x_norm = std::sqrt(x_sq);
            if (x_norm < 1e-6f) x_norm = 1e-6f;

            float is_event = 0.0f;
            if (train_flag) {
                if (seeded == 0) {
                    emabg = x_energy;
                    seeded = 1;
                }
                float bg_alpha = (x_energy < emabg ? 0.05f : 0.005f) * a_eff;
                emabg = (1.0f - bg_alpha) * emabg + bg_alpha * x_energy;
                is_event = (x_energy > 2.2f * emabg) ? a_eff : 0.0f;
                float ev = (is_event > 0.5f) ? 1.0f : 0.0f;
                ev_n += ev;
                float ev_inv = ev / (ev_n > 1.0f ? ev_n : 1.0f);
                float ev_a = (0.01f * is_event > ev_inv) ? (0.01f * is_event) : ev_inv;
                emalog = (1.0f - ev_a) * emalog + ev_a * std::log(x_energy);
            } else {
                is_event = (x_energy > 2.2f * emabg) ? a_eff : 0.0f;
            }

            float event_ref = std::exp(emalog);
            float vex = reluf(x_energy / (event_ref + 1e-6f) - 1.40f) * is_event;
            float v2ex = vex * vex;
            float hill_gain = v2ex / (v2ex + 0.10f);
            bool is_cue = (is_event > 0.5f) && (hill_gain < 0.10f) && (x_energy < 1.35f * event_ref);

            // 1. Top-1 Winner-Take-All Cortical Hypercolumn Oja-Subspace Routing on first true cue
            if (H > 1 && is_cue) {
                float inv_xn = 1.0f / x_norm;
                for (int d = 0; d < d_in; ++d) x_unit[d] = x[d] * inv_xn;

                if (!h_locked) {
                    int best_h = 0;
                    float best_score = -1e9f;
                    const float* m_R_all = R_sub + (size_t)m * H * sz_R_h;
                    const float* m_br = b_route + (size_t)m * H;
                    for (int h = 0; h < H; ++h) {
                        const float* Rh = m_R_all + (size_t)h * sz_R_h;
                        float se = 0.0f;
                        for (int r = 0; r < r_rank; ++r) {
                            const float* row = Rh + r * d_in;
                            float dot = 0.0f;
                            for (int d = 0; d < d_in; ++d) dot += row[d] * x_unit[d];
                            se += dot * dot;
                        }
                        float sc = se + (train_flag ? m_br[h] : 0.0f);
                        if (sc > best_score) {
                            best_score = sc;
                            best_h = h;
                        }
                    }
                    h_a = best_h;
                    h_locked = true;
                }
                if (train_flag && n_cues_ep < 16) {
                    cue_buf.insert(cue_buf.end(), x_unit.begin(), x_unit.end());
                    n_cues_ep++;
                }
            }

            const float gate_h = h_locked ? 1.0f : 0.0f;
            const float a_eff_h = a_eff * gate_h;
            const size_t mh_idx = (size_t)m * H + (size_t)h_a;

            float* h_W1   = W1 + mh_idx * sz_W1_h;
            float* h_th   = theta_v + mh_idx * d_pyr;
            float* h_lca  = latch_ca + mh_idx * d_pyr;

            // 2. Branch depolarization + 1-step or 7-step WTA strictly on active hypercolumn h_a
            for (int p = 0; p < d_pyr; ++p) {
                const float th = h_th[p];
                float* p_m1 = m_m1 + p * B;
                float* p_aw = m_awta + p * B;
                float* p_vd = v_depol.data() + p * B;
                float* p_bd = b_drive.data() + p * B;
                float* p_bs = b_slope.data() + p * B;
                float* p_oc = occ_old.data() + p * B;
                float* p_g1 = g1_arr.data() + p * B;

                for (int b = 0; b < B; ++b) {
                    const float* w_row = h_W1 + (size_t)(p * B + b) * d_in;
                    float u = 0.0f;
                    for (int d = 0; d < d_in; ++d) u += w_row[d] * x[d];
                    float vd = u > 0.0f ? u : 0.0f;
                    float bd = std::tanh(0.85f * vd);
                    p_vd[b] = vd;
                    p_bd[b] = bd;
                    p_bs[b] = (u > 0.0f ? 1.0f : 0.05f) * (1.0f - bd * bd);
                    p_oc[b] = p_m1[b];
                    p_aw[b] *= (1.0f - 0.80f * r_eff);
                }

                float surp[16], drv[16], avs[16];
                for (int b = 0; b < B_bin; ++b) {
                    float ve = reluf(p_vd[b] - th);
                    surp[b] = fast_sigmoid(-4.0f + 15.0f * ve - 8.0f * p_oc[b]);
                    float av = -4.5f * p_oc[b] + 2.60f * std::tanh(1.10f * reluf(p_vd[b] - 0.65f * th)) + cable_offset[b] - 0.75f;
                    avs[b] = av;
                    drv[b] = fast_sigmoid(3.5f * av);
                }

                if (use_1step_wta) {
                    float max_z = -1e9f;
                    for (int b = 0; b < B_bin; ++b) {
                        float z = 12.0f * avs[b];
                        if (z > max_z) max_z = z;
                    }
                    float sum_e = 0.0f;
                    float exps[16];
                    for (int b = 0; b < B_bin; ++b) {
                        exps[b] = std::exp(12.0f * avs[b] - max_z);
                        sum_e += exps[b];
                    }
                    float inv_s = 1.05f / (sum_e + 1e-8f);
                    for (int b = 0; b < B_bin; ++b) {
                        p_aw[b] = drv[b] * clampf(exps[b] * inv_s, 0.0f, 1.0f);
                    }
                } else {
                    for (int it = 0; it < 7; ++it) {
                        float sum_a = 0.0f;
                        for (int b = 0; b < B_bin; ++b) sum_a += p_aw[b];
                        for (int b = 0; b < B_bin; ++b) {
                            float ng = reluf(1.0f + 1.25f * p_aw[b] - 1.85f * (sum_a - p_aw[b]));
                            p_aw[b] += 0.30f * (clampf(drv[b] * ng, 0.0f, 1.0f) - p_aw[b]);
                        }
                    }
                }

                float latched_sum = 0.0f;
                if (abl_no_latch) {
                    const float nl_leak = 0.65f * (1.0f - 0.85f * r_eff);
                    const float g1_nl = 0.45f * a_eff_h;
                    for (int b = 0; b < B; ++b) {
                        p_g1[b] = g1_nl;
                        p_m1[b] = (1.0f - g1_nl) * (nl_leak * p_oc[b]) + g1_nl * p_bd[b];
                    }
                } else {
                    for (int b = 0; b < B_bin; ++b) {
                        float g1 = a_eff_h * (surp[b] * p_aw[b]);
                        p_g1[b] = g1;
                        p_m1[b] = (1.0f - g1) * (eff_leak * p_oc[b]) + g1 * p_bd[b];
                        if (g1 > 0.30f) latched_sum += 1.0f;
                    }
                    for (int b = B_bin; b < B; ++b) {
                        p_g1[b] = 0.0f;
                        float gr_d = reluf(p_vd[b] - 0.55f) / (1.0f + 0.25f * p_vd[b]);
                        p_m1[b] = clampf(eff_leak * p_oc[b] + a_eff_h * (0.22f * gr_d), 0.0f, 1.8f);
                    }
                }

                if (train_flag && !abl_no_theta_homeo) {
                    if (event_timed_homeo_flag) {
                        if (is_event > 0.5f) {
                            float lca = (1.0f - gate_h * (1.0f - ca_decay)) * h_lca[p] + a_eff_h * latched_sum;
                            h_lca[p] = lca;
                            h_th[p] = clampf(th + 0.00025f * a_eff_h * (lca - target_latch_ca_ev), 0.35f, 2.40f);
                        }
                    } else {
                        float lca = (1.0f - gate_h * (1.0f - ca_decay)) * h_lca[p] + a_eff_h * latched_sum;
                        h_lca[p] = lca;
                        h_th[p] = clampf(th + 0.00025f * a_eff_h * (lca - target_latch_ca), 0.35f, 2.40f);
                    }
                }
            }

            // 3. Sensory eligibility traces on active hypercolumn
            if (train_flag) {
                float pv_div = 0.75f + x_energy / 24.0f;
                float inv_xn1 = 1.0f / (x_norm + 1.0f);
                float hab_dec = 0.992f * (1.0f - 0.85f * r_eff);
                for (int p = 0; p < d_pyr; ++p) {
                    float th = h_th[p];
                    for (int b = 0; b < B; ++b) {
                        int pb = p * B + b;
                        float vd = v_depol[pb];
                        float bs = b_slope[pb];
                        float g1 = g1_arr[pb];
                        float oc = occ_old[pb];
                        float inv_shunt = 1.0f / (pv_div * (1.0f + 0.35f * vd * vd));

                        float ret_p, w_p, w_hebb;
                        if (abl_no_latch) {
                            ret_p = abl_no_traces ? 0.0f : (0.65f * (1.0f - 0.85f * r_eff));
                            w_p = a_eff_h * bs * inv_shunt;
                            w_hebb = g1 * a_eff_h * std::tanh(vd) * inv_shunt;
                        } else if (b < B_bin) {
                            ret_p = abl_no_traces ? 0.0f : ((1.0f - g1) * eff_leak);
                            float pg = (vd > 0.75f * th) ? (0.03f * (1.0f - oc)) : 0.0f;
                            w_p = (g1 > pg ? g1 : pg) * a_eff_h * bs * inv_shunt;
                            w_hebb = g1 * a_eff_h * std::tanh(vd) * inv_shunt;
                        } else {
                            ret_p = abl_no_traces ? 0.0f : eff_leak;
                            float ga = (vd > 0.55f) ? 1.0f : 0.0f;
                            w_p = 0.22f * (0.15f + 0.85f * ga) * a_eff_h * bs * inv_shunt;
                            w_hebb = 0.22f * ga * a_eff_h * std::tanh(vd) * inv_shunt;
                        }
                        float hab_s = abl_no_hab_ltd ? 0.0f : (a_eff_h * vd * hill_gain * inv_xn1);

                        float* pw = m_PW1 + (size_t)pb * d_in;
                        float* ehb = m_Ehebb + (size_t)pb * d_in;
                        float* eha = m_Ehab + (size_t)pb * d_in;
                        for (int d = 0; d < d_in; ++d) {
                            float xd = x[d];
                            pw[d]  = ret_p * pw[d] + w_p * xd;
                            ehb[d] = ret_p * ehb[d] + w_hebb * xd;
                            eha[d] = hab_dec * eha[d] + hab_s * xd;
                        }
                    }
                }
            }

            // 4. L2/3 Readout & Plasticity ONLY on active hypercolumn h_a
            if (train_flag || is_dec) {
                const float* h_W2m  = W2_mask + mh_idx * sz_W2_h;
                float* h_W2         = W2 + mh_idx * sz_W2_h;
                float* h_b2         = b2 + mh_idx * d2;
                const float* h_b2i  = b2_init + mh_idx * d2;
                float* h_e2ema      = e2_ema + mh_idx * d2;
                float* h_W3         = W3 + mh_idx * sz_W3_h;
                float* h_b3         = b3 + mh_idx * d3;
                const float* h_B1   = B1_fb + mh_idx * sz_B1_h;
                const float* h_B2   = B2_fb + mh_idx * sz_B2_h;
                float* h_Q2         = Q2 + mh_idx * sz_Q2_h;

                for (int p = 0; p < d_pyr; ++p) {
                    float* s_row = soma.data() + p * n_tree_feats;
                    const float* pm = m_m1 + p * B;
                    for (int b = 0; b < B; ++b) {
                        float g_r = (b < B_bin) ? 2.5f : graded_readout_gain;
                        s_row[b] = std::tanh(g_r * pm[b]);
                    }
                    float* st_row = slp_trunk.data() + p * K;
                    if (abl_no_trunk) {
                        for (int k = 0; k < K; ++k) {
                            s_row[B + k] = 0.0f;
                            st_row[k] = 0.0f;
                        }
                    } else {
                        for (int k = 0; k < K; ++k) {
                            float z = s_row[trunk_i[k]] + s_row[trunk_j[k]] - 1.35f;
                            float ht = fast_sigmoid(4.5f * z);
                            s_row[B + k] = ht;
                            st_row[k] = 4.5f * ht * (1.0f - ht);
                        }
                    }
                }

                float a_ema = 0.015f * a_eff_h;
                if (event_timed_homeo_flag && !is_dec && !(is_event > 0.5f)) a_ema = 0.0f;
                for (int p = 0; p < d_pyr; ++p) {
                    int p_next = (p + 1 == d_pyr) ? 0 : (p + 1);
                    const float* f0 = soma.data() + p * n_tree_feats;
                    const float* f1 = soma.data() + p_next * n_tree_feats;
                    float pv_sum = 0.0f;
                    for (int u = 0; u < units_per_col; ++u) {
                        int idx2 = p * units_per_col + u;
                        const float* w_row = h_W2 + (size_t)idx2 * col_feat_dim;
                        float acc = h_b2[idx2];
                        for (int c = 0; c < n_tree_feats; ++c) acc += w_row[c] * f0[c];
                        for (int c = 0; c < n_tree_feats; ++c) acc += w_row[n_tree_feats + c] * f1[c];
                        float sig = fast_sigmoid(2.2f * acc);
                        if (train_flag) h_e2ema[idx2] = (1.0f - a_ema) * h_e2ema[idx2] + a_ema * sig;
                        float sfa = sig - h_e2ema[idx2];
                        sfa_buf[u] = sfa;
                        pv_sum += sfa;
                        slp2_arr[idx2] = 2.2f * sig * (1.0f - sig);
                    }
                    float pv_mean = pv_sum / (float)units_per_col;
                    for (int u = 0; u < units_per_col; ++u) {
                        e2_arr[p * units_per_col + u] = sfa_buf[u] - pv_mean;
                    }
                }

                float lg_raw[32], lg[32], pr[32];
                for (int o = 0; o < d3; ++o) {
                    float acc = h_b3[o];
                    const float* w3_o = h_W3 + (size_t)o * d2;
                    for (int i = 0; i < d2; ++i) acc += w3_o[i] * e2_arr[i];
                    lg_raw[o] = acc;
                    const float clip_c = abl_wide_clip ? 3.50f : 1.50f;
                    lg[o] = train_flag ? (clip_c * std::tanh(acc / clip_c)) : acc;
                }
                float mlg = lg[0];
                for (int o = 1; o < d3; ++o) if (lg[o] > mlg) mlg = lg[o];
                float sum_e = 0.0f;
                for (int o = 0; o < d3; ++o) { pr[o] = std::exp(lg[o] - mlg); sum_e += pr[o]; }
                float inv_se = 1.0f / sum_e;
                for (int o = 0; o < d3; ++o) pr[o] *= inv_se;

                if (train_flag) {
                    float e3_r[32];
                    for (int o = 0; o < d3; ++o) e3_r[o] = 1.2f + std::tanh(1.5f * lg[o]);
                    float rs2[32];
                    float rs2_sq = 1.0f;
                    for (int s = 0; s < d_sst; ++s) {
                        float v = m_bsst[s];
                        const float* ms_row = m_Msst + (size_t)s * d3;
                        for (int o = 0; o < d3; ++o) v += ms_row[o] * e3_r[o];
                        rs2[s] = fast_sigmoid(v);
                        rs2_sq += rs2[s] * rs2[s];
                    }

                    if (is_dec) {
                        float cdf = 0.0f;
                        int64_t act = d3 - 1;
                        float ur = u_rand[m];
                        for (int o = 0; o < d3; ++o) {
                            cdf += pr[o];
                            if (ur < cdf) { act = o; break; }
                        }
                        last_act[m] = act;
                        ep_corr = (act == target[m]) ? 1.0f : 0.0f;

                        // Write guard + _home_column virgin-recruitment cancellation
                        bool routed = (H == 1) || h_locked;
                        if (!routed) {
                            unrouted_ep[m] += 1;
                        }
                        int h_home = h_a;
                        if (H > 1 && routed && n_cues_ep > 0) {
                            const int64_t* m_ep = h_ep_count + (size_t)m * H;
                            if (m_ep[h_a] == 0) {
                                const float* m_R_all = R_sub + (size_t)m * H * sz_R_h;
                                float best_e = 0.0f;
                                int best_h = h_a;
                                for (int h = 0; h < H; ++h) {
                                    if (m_ep[h] <= 0) continue;
                                    const float* Rh = m_R_all + (size_t)h * sz_R_h;
                                    float max_h_e = 0.0f;
                                    for (int ci = 0; ci < n_cues_ep; ++ci) {
                                        const float* cu = cue_buf.data() + ci * d_in;
                                        float se = 0.0f;
                                        for (int r = 0; r < r_rank; ++r) {
                                            const float* row = Rh + r * d_in;
                                            float dot = 0.0f;
                                            for (int d = 0; d < d_in; ++d) dot += row[d] * cu[d];
                                            se += dot * dot;
                                        }
                                        if (se > max_h_e) max_h_e = se;
                                    }
                                    if (max_h_e > best_e) {
                                        best_e = max_h_e;
                                        best_h = h;
                                    }
                                }
                                if (best_e > 0.5f) {
                                    h_home = best_h;
                                }
                            }
                        }

                        bool learn = routed && (h_home == h_a);
                        did_learn = learn ? 1 : 0;

                        if (learn) {
                            float va3[32], u3_td[32];
                            if (feedback_vector_flag == 2) {
                                if (ep_corr > 0.5f) {
                                    for (int o = 0; o < d3; ++o) {
                                        va3[o] = ((act == o) ? 1.0f : 0.0f) - pr[o];
                                        u3_td[o] = 2.8f * va3[o];
                                    }
                                } else {
                                    float p_act = pr[act];
                                    float sum_other = 0.0f;
                                    for (int o = 0; o < d3; ++o) if (o != act) sum_other += pr[o];
                                    if (sum_other < 1e-7f) sum_other = 1e-7f;
                                    for (int o = 0; o < d3; ++o) {
                                        float p_on = (o == act) ? 0.0f : (pr[o] / sum_other);
                                        va3[o] = p_act * (p_on - ((o == act) ? 1.0f : 0.0f));
                                        u3_td[o] = 2.8f * va3[o];
                                    }
                                }
                            } else {
                                int64_t err_idx = feedback_vector_flag ? target[m] : act;
                                for (int o = 0; o < d3; ++o) {
                                    va3[o] = ((err_idx == o) ? 1.0f : 0.0f) - pr[o];
                                    u3_td[o] = (abl_no_e3_rate ? 0.0f : e3_r[o]) + 2.8f * va3[o];
                                }
                            }

                            for (int i = 0; i < d2; ++i) {
                                float sst = 0.0f;
                                if (!abl_no_sst) {
                                    const float* qrow = h_Q2 + (size_t)i * d_sst;
                                    for (int s = 0; s < d_sst; ++s) sst += qrow[s] * rs2[s];
                                }
                                const float* b2r = h_B2 + (size_t)i * d3;
                                float b2u = 0.0f;
                                for (int o = 0; o < d3; ++o) b2u += b2r[o] * u3_td[o];
                                float va2 = b2u - sst;
                                de2_arr[i] = va2 * slp2_arr[i];
                            }

                            for (int p = 0; p < d_pyr; ++p) {
                                const float* B1_p = h_B1 + (size_t)p * col_feat_dim * units_per_col;
                                const float* de2_p = de2_arr.data() + p * units_per_col;
                                float* vac = va_col.data() + p * col_feat_dim;
                                for (int c = 0; c < col_feat_dim; ++c) {
                                    const float* brow = B1_p + c * units_per_col;
                                    float sum = 0.0f;
                                    for (int u = 0; u < units_per_col; ++u) sum += brow[u] * de2_p[u];
                                    vac[c] = sum;
                                }
                            }

                            // Per-hypercolumn dopamine RPE
                            float reward = ep_corr * 2.0f - 1.0f;
                            float rb = r_bar[mh_idx];
                            float ds = dop_scale[mh_idx];
                            float dop = reward - rb;
                            r_bar[mh_idx] = 0.96f * rb + 0.04f * reward;
                            float ad = std::fabs(dop);
                            dop_scale[mh_idx] = 0.95f * ds + 0.05f * (ad > 0.25f ? ad : 0.25f);
                            int64_t ep_h = h_ep_count[mh_idx] + 1;
                            h_ep_count[mh_idx] = ep_h;
                            float warmup = (float)ep_h / 15.0f;
                            if (warmup > 1.0f) warmup = 1.0f;

                            float dop_signed = warmup * clampf(dop / ds, -1.5f, 1.5f);
                            float dop_norm = (feedback_vector_flag == 2) ? (warmup * rl_lr_scale) : (feedback_vector_flag ? warmup : dop_signed);
                            float dop_hebb = (feedback_vector_flag == 2) ? dop_signed : dop_norm;
                            float dop_ltd  = (feedback_vector_flag == 2) ? reluf(-dop_signed) : (feedback_vector_flag ? reluf(-dop / ds) : reluf(-dop_norm));

                            // Update W1 ONLY on active hypercolumn h_a
                            for (int p = 0; p < d_pyr; ++p) {
                                int p_prev = (p == 0) ? (d_pyr - 1) : (p - 1);
                                const float* v0 = va_col.data() + p * col_feat_dim;
                                const float* v1 = va_col.data() + p_prev * col_feat_dim + n_tree_feats;
                                float va_b[16];
                                for (int b = 0; b < B; ++b) va_b[b] = v0[b] + v1[b];
                                const float* st_row = slp_trunk.data() + p * K;
                                for (int k = 0; k < K; ++k) {
                                    float vt = (v0[B + k] + v1[B + k]) * st_row[k];
                                    va_b[trunk_i[k]] += vt;
                                    va_b[trunk_j[k]] += vt;
                                }
                                for (int b = 0; b < B; ++b) {
                                    int pb = p * B + b;
                                    float* wrow = h_W1 + (size_t)pb * d_in;
                                    const float* pw = m_PW1 + (size_t)pb * d_in;
                                    const float* ehb = m_Ehebb + (size_t)pb * d_in;
                                    const float* eha = m_Ehab + (size_t)pb * d_in;
                                    float va_val = va_b[b];
                                    float n2 = 0.0f;
                                    for (int d = 0; d < d_in; ++d) {
                                        float ew1 = clampf(va_val * pw[d], -1.4f, 1.4f);
                                        float dw = 1.80f * dop_norm * ew1
                                                 + 0.045f * dop_hebb * clampf(ehb[d], -1.2f, 1.2f)
                                                 - 0.24f * dop_ltd * clampf(eha[d], -1.5f, 1.5f);
                                        if (m == 0 && out_dw1_sample != nullptr) out_dw1_sample[pb * d_in + d] = dw;
                                        float nw = wrow[d] + dw;
                                        wrow[d] = nw;
                                        n2 += nw * nw;
                                    }
                                    float scale = 0.92f + 0.08f * (2.0f / (std::sqrt(n2) + 1e-6f));
                                    for (int d = 0; d < d_in; ++d) wrow[d] = clampf(wrow[d] * scale, -3.5f, 3.5f);
                                }
                            }

                            // Update W2, b2, W3, b3 ONLY on active hypercolumn h_a
                            for (int p = 0; p < d_pyr; ++p) {
                                int p_next = (p + 1 == d_pyr) ? 0 : (p + 1);
                                const float* f0 = soma.data() + p * n_tree_feats;
                                const float* f1 = soma.data() + p_next * n_tree_feats;
                                for (int u = 0; u < units_per_col; ++u) {
                                    int idx2 = p * units_per_col + u;
                                    float de2 = de2_arr[idx2];
                                    float* wrow = h_W2 + (size_t)idx2 * col_feat_dim;
                                    const float* mrow = h_W2m + (size_t)idx2 * col_feat_dim;
                                    for (int c = 0; c < n_tree_feats; ++c) {
                                        float dw = 0.28f * dop_norm * clampf(de2 * f0[c], -1.0f, 1.0f) * mrow[c];
                                        if (m == 0 && out_dw2_sample != nullptr) out_dw2_sample[(size_t)idx2 * col_feat_dim + c] = dw;
                                        wrow[c] = clampf(0.9995f * wrow[c] + dw, -4.5f, 4.5f) * mrow[c];
                                    }
                                    for (int c = 0; c < n_tree_feats; ++c) {
                                        int c2i = n_tree_feats + c;
                                        float dw = 0.28f * dop_norm * clampf(de2 * f1[c], -1.0f, 1.0f) * mrow[c2i];
                                        if (m == 0 && out_dw2_sample != nullptr) out_dw2_sample[(size_t)idx2 * col_feat_dim + c2i] = dw;
                                        wrow[c2i] = clampf(0.9995f * wrow[c2i] + dw, -4.5f, 4.5f) * mrow[c2i];
                                    }
                                    h_b2[idx2] = clampf(h_b2i[idx2] + 0.999f * (h_b2[idx2] - h_b2i[idx2]) + 0.08f * dop_norm * clampf(de2, -1.0f, 1.0f), -2.8f, 2.8f);
                                }
                            }

                            for (int o = 0; o < d3; ++o) {
                                float* w3_o = h_W3 + (size_t)o * d2;
                                float v3o = va3[o];
                                for (int i = 0; i < d2; ++i) {
                                    w3_o[i] = clampf(0.9985f * w3_o[i] + w3_lr * dop_norm * clampf(v3o * e2_arr[i], -1.0f, 1.0f), -5.0f, 5.0f);
                                }
                                h_b3[o] = clampf(0.997f * h_b3[o] + 0.008f * dop_norm * clampf(v3o, -1.0f, 1.0f), -2.0f, 2.0f);
                            }
                        }

                        // Update router basis of h_home with r_filled 1-shot residual imprinting + Oja refinement
                        if (H > 1 && routed && n_cues_ep > 0) {
                            const size_t home_idx = (size_t)m * H + (size_t)h_home;
                            float* Rh = R_sub + home_idx * sz_R_h;
                            int64_t nf = r_filled[home_idx];
                            std::vector<float> resid(d_in);
                            for (int ci = 0; ci < n_cues_ep; ++ci) {
                                const float* cu = cue_buf.data() + ci * d_in;
                                float y[16];
                                for (int r = 0; r < r_rank; ++r) {
                                    float dot = 0.0f;
                                    for (int d = 0; d < d_in; ++d) dot += Rh[r * d_in + d] * cu[d];
                                    y[r] = dot;
                                }
                                float res_e = 0.0f;
                                for (int d = 0; d < d_in; ++d) {
                                    float rec_k = 0.0f;
                                    for (int r = 0; r < (int)nf && r < r_rank; ++r) rec_k += y[r] * Rh[r * d_in + d];
                                    float rv = cu[d] - rec_k;
                                    resid[d] = rv;
                                    res_e += rv * rv;
                                }
                                if (res_e > 0.5f && nf < r_rank) {
                                    float inv_r = 1.0f / (std::sqrt(res_e) + 1e-6f);
                                    for (int d = 0; d < d_in; ++d) Rh[nf * d_in + d] = resid[d] * inv_r;
                                    orthonormalize_rows_inplace(Rh, r_rank, d_in);
                                    nf += 1;
                                } else {
                                    for (int d = 0; d < d_in; ++d) {
                                        float rec = 0.0f;
                                        for (int r = 0; r < r_rank; ++r) rec += y[r] * Rh[r * d_in + d];
                                        float err = cu[d] - rec;
                                        for (int r = 0; r < r_rank; ++r) Rh[r * d_in + d] += 0.06f * y[r] * err;
                                    }
                                    orthonormalize_rows_inplace(Rh, r_rank, d_in);
                                }
                            }
                            r_filled[home_idx] = nf;

                            float* m_us = h_usage + (size_t)m * H;
                            float* m_br = b_route + (size_t)m * H;
                            const int64_t* m_ep = h_ep_count + (size_t)m * H;
                            for (int h = 0; h < H; ++h) {
                                m_us[h] = 0.98f * m_us[h] + (h == h_home ? 0.02f : 0.0f);
                                m_br[h] = (m_ep[h] == 0) ? 0.20f : 0.0f;
                            }
                        }
                    } else if (!abl_no_sst) {
                        // Inter-step Normalized-LMS Martinotti SST update on active hypercolumn
                        float inv_rs2 = 1.0f / rs2_sq;
                        float sst_step = 0.35f * a_eff_h;
                        for (int i = 0; i < d2; ++i) {
                            float* qrow = h_Q2 + (size_t)i * d_sst;
                            float sst = 0.0f;
                            for (int s = 0; s < d_sst; ++s) sst += qrow[s] * rs2[s];
                            const float* b2r = h_B2 + (size_t)i * d3;
                            float b2e = 0.0f;
                            for (int o = 0; o < d3; ++o) b2e += b2r[o] * e3_r[o];
                            float va2_t = b2e - sst;
                            float fac = va2_t * inv_rs2;
                            for (int s = 0; s < d_sst; ++s) {
                                qrow[s] = clampf(qrow[s] + sst_step * (fac * rs2[s] - sst_decay * qrow[s]), -6.0f, 6.0f);
                            }
                        }
                    }
                } else {
                    if (is_dec) {
                        int64_t act = 0;
                        float best_l = lg_raw[0];
                        for (int o = 1; o < d3; ++o) {
                            if (lg_raw[o] > best_l) { best_l = lg_raw[o]; act = o; }
                        }
                        last_act[m] = act;
                        ep_corr = (act == target[m]) ? 1.0f : 0.0f;
                    }
                }
            }

            if (is_dec) c_s = 1.0f;
        }

        c_sahp[m] = c_s;
        ema_bg_energy[m] = emabg;
        ema_log_event[m] = emalog;
        bg_seeded[m] = seeded;
        event_n[m] = ev_n;
        active_h_out[m] = (int64_t)h_a;
        learn_out[m] = did_learn;
        out_correct[m] = ep_corr;
    }
}

} // extern "C"
