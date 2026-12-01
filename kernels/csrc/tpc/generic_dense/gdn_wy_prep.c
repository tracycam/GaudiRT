// SPDX-License-Identifier: Apache-2.0
// Chunkwise WY Pass 1 (C = 64): L2-normalize Q/K, compute segment-reset cumulative log-decay
// gamma, pre-weight Q*exp(gamma) and K*exp(gamma_end - gamma), and emit sequence membership.
#include "../common/tpc_math_safe.h"

static inline void store_f32_vec128(tensor dst, int row_i, int bc, int K, float64 v0, float64 v1) {
  const int c0 = s_i32_min(64, K) - 1;
  int5 p0 = {0, row_i, bc, 0, 0};
  if (c0 == 63) {
    v_f32_st_tnsr(p0, dst, v0);
  } else {
    v_f32_st_tnsr_partial(p0, dst, v0, (char)c0, 0);
  }
  if (K > 64) {
    const int c1 = K - 64 - 1;
    int5 p1 = {64, row_i, bc, 0, 0};
    if (c1 == 63) {
      v_f32_st_tnsr(p1, dst, v1);
    } else {
      v_f32_st_tnsr_partial(p1, dst, v1, (char)c1, 0);
    }
  }
}

void main(tensor q, tensor k, tensor v, tensor a_or_g, tensor b_or_beta,
          tensor A_log, tensor dt_bias, tensor query_start_loc, tensor cache_indices,
          tensor q_bf16, tensor k_bf16, tensor v_bf16,
          tensor q_gamma, tensor k_tilde, tensor gate_meta, tensor seq_meta,
          int batch_size, int fuse_gating, int pad_slot_id, int num_slots, float q_scale) {
  const int K = get_dim_size(q, 0);
  const int H = get_dim_size(q, 1);
  const int T_total = get_dim_size(q, 2);
  const int V = get_dim_size(v, 0);
  const int HV = get_dim_size(v, 1);
  const int N_c = T_total >> 6;
  const int gqa_ratio = HV / H;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();

  for (int hv = begin[1]; hv < end[1]; ++hv) {
    if (hv >= HV) continue;
    const int h_qk = hv / gqa_ratio;
    const float dtb_s =
        (fuse_gating != 0) ? s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, dt_bias)) : 0.0f;
    const float neg_exp_a_s =
        (fuse_gating != 0)
            ? -tpc_scalar_exp_f32_safe(s_f32_ld_g(gen_addr((int5){hv, 0, 0, 0, 0}, A_log)))
            : 0.0f;

    for (int c = begin[0]; c < end[0]; ++c) {
      if (c >= N_c) continue;
      const int bc = hv * N_c + c;
      const int t_base = c << 6;

      int full_covered = 0;
      for (int b = 0; b < batch_size; ++b) {
        const int s = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
        const int e = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
        if (e < 0) break;
        if (s <= t_base && e >= t_base + 64) {
          const int sl = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
          if (sl >= 0 && sl != pad_slot_id && sl < num_slots) full_covered = 1;
          break;
        }
      }

      if (!full_covered) {
        float128 zf = {(float64)0.0f, (float64)0.0f};
        bfloat128 zb = convert_float128_to_bfloat128(zf, SW_LINEAR | SW_RHNE);
        for (int i = 0; i < 64; ++i) {
          if (K == 128) {
            v_bf16_st_tnsr((int5){0, i, bc, 0, 0}, q_bf16, zb);
            v_bf16_st_tnsr((int5){0, i, bc, 0, 0}, k_bf16, zb);
          } else {
            v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, q_bf16, zb, (char)(K - 1), 0);
            v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, k_bf16, zb, (char)(K - 1), 0);
          }
          store_f32_vec128(q_gamma, i, bc, K, 0.0f, 0.0f);
          store_f32_vec128(k_tilde, i, bc, K, 0.0f, 0.0f);
          for (int vo = 0; vo < V; vo += 128) {
            const int vc = s_i32_min(128, V - vo);
            if (vc == 128) {
              v_bf16_st_tnsr((int5){vo, i, bc, 0, 0}, v_bf16, zb);
            } else {
              v_bf16_st_tnsr_partial((int5){vo, i, bc, 0, 0}, v_bf16, zb, (char)(vc - 1), 0);
            }
          }
        }
      }

      int64 seq_vec = -1;
      float64 gamma_vec = 0.0f;
      float64 beta_vec = 0.0f;
      float64 betag_vec = 0.0f;
      float64 expg_vec = 0.0f;

      for (int b = 0; b < batch_size; ++b) {
        const int s = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
        const int e = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
        if (e < 0) break;
        if (s >= e || e <= t_base || s >= t_base + 64) continue;
        const int sl = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
        if (sl < 0 || sl == pad_slot_id || sl >= num_slots) continue;

        const int i0 = s_i32_max(0, s - t_base);
        const int i1 = s_i32_min(64, e - t_base);
        int64 cand = v_i32_sel_less_i32_b(lane, i1, b, seq_vec);
        seq_vec = v_i32_sel_geq_i32_b(lane, i0, cand, seq_vec);

        float64 gamma_end = 0.0f;
        for (int i = i0; i < i1; ++i) {
          const int t = t_base + i;
          float64 ag_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, a_or_g));
          float64 gv = (fuse_gating != 0)
                           ? ((float64)neg_exp_a_s *
                              tpc_softplus_f32_safe(ag_v + dtb_s, 1.0f, 20.0f))
                           : ag_v;
          gamma_end = (i == i0) ? gv : (gamma_end + gv);
        }

        float64 gamma_cur = 0.0f;
        for (int i = i0; i < i1; ++i) {
          const int t = t_base + i;
          float64 ag_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, a_or_g));
          float64 bb_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, b_or_beta));
          float64 gv = (fuse_gating != 0)
                           ? ((float64)neg_exp_a_s *
                              tpc_softplus_f32_safe(ag_v + dtb_s, 1.0f, 20.0f))
                           : ag_v;
          float64 beta_v = (fuse_gating != 0) ? tpc_sigmoid_f32_safe(bb_v) : bb_v;
          gamma_cur = (i == i0) ? gv : (gamma_cur + gv);

          float64 exp_g = tpc_exp_f32_safe(gamma_cur);
          float64 rem_exp = tpc_exp_f32_safe(gamma_end - gamma_cur);

          gamma_vec = v_f32_sel_eq_i32_b(lane, i, gamma_cur, gamma_vec);
          beta_vec = v_f32_sel_eq_i32_b(lane, i, beta_v, beta_vec);
          betag_vec = v_f32_sel_eq_i32_b(lane, i, beta_v * exp_g, betag_vec);
          expg_vec = v_f32_sel_eq_i32_b(lane, i, exp_g, expg_vec);

          bfloat128 bq = (K == 128)
                             ? v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, q)
                             : v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, q, (char)(K - 1), 0);
          float128 fq = convert_bfloat128_to_float128(bq, SW_LINEAR);
          float64 q0 = (K < 64) ? v_f32_sel_less_i32_b(lane, K, fq.v1, 0.0f) : fq.v1;
          float64 q1 = (K == 128) ? fq.v2
                       : ((K > 64) ? v_f32_sel_less_i32_b(lane, K - 64, fq.v2, 0.0f) : (float64)0.0f);
          float64 q_mul = tpc_rsqrt_f32_safe(v_f32_reduce_add(q0 * q0 + q1 * q1) + 1e-6f) * q_scale;
          bfloat128 bq_n = convert_float128_to_bfloat128(
              (float128){q0 * q_mul, q1 * q_mul}, SW_LINEAR | SW_RHNE);

          bfloat128 bk = (K == 128)
                             ? v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, k)
                             : v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, k, (char)(K - 1), 0);
          float128 fk = convert_bfloat128_to_float128(bk, SW_LINEAR);
          float64 k0 = (K < 64) ? v_f32_sel_less_i32_b(lane, K, fk.v1, 0.0f) : fk.v1;
          float64 k1 = (K == 128) ? fk.v2
                       : ((K > 64) ? v_f32_sel_less_i32_b(lane, K - 64, fk.v2, 0.0f) : (float64)0.0f);
          float64 inv_nk = tpc_rsqrt_f32_safe(v_f32_reduce_add(k0 * k0 + k1 * k1) + 1e-6f);
          bfloat128 bk_n = convert_float128_to_bfloat128(
              (float128){k0 * inv_nk, k1 * inv_nk}, SW_LINEAR | SW_RHNE);

          if (K == 128) {
            v_bf16_st_tnsr((int5){0, i, bc, 0, 0}, q_bf16, bq_n);
            v_bf16_st_tnsr((int5){0, i, bc, 0, 0}, k_bf16, bk_n);
          } else {
            v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, q_bf16, bq_n, (char)(K - 1), 0);
            v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, k_bf16, bk_n, (char)(K - 1), 0);
          }

          float128 qn_f = convert_bfloat128_to_float128(bq_n, SW_LINEAR);
          float128 kn_f = convert_bfloat128_to_float128(bk_n, SW_LINEAR);
          store_f32_vec128(q_gamma, i, bc, K, qn_f.v1 * exp_g, qn_f.v2 * exp_g);
          store_f32_vec128(k_tilde, i, bc, K, kn_f.v1 * rem_exp, kn_f.v2 * rem_exp);

          for (int vo = 0; vo < V; vo += 128) {
            const int vc = s_i32_min(128, V - vo);
            if (vc == 128) {
              bfloat128 bv = v_bf16_ld_tnsr_b((int5){vo, hv, t, 0, 0}, v);
              v_bf16_st_tnsr((int5){vo, i, bc, 0, 0}, v_bf16, bv);
            } else {
              const char vcnt = (char)(vc - 1);
              bfloat128 bv = v_bf16_ld_tnsr_partial_b((int5){vo, hv, t, 0, 0}, v, vcnt, 0);
              v_bf16_st_tnsr_partial((int5){vo, i, bc, 0, 0}, v_bf16, bv, vcnt, 0);
            }
          }
        }
      }

      v_f32_st_tnsr((int5){0, 0, bc, 0, 0}, gate_meta, gamma_vec);
      v_f32_st_tnsr((int5){0, 1, bc, 0, 0}, gate_meta, beta_vec);
      v_f32_st_tnsr((int5){0, 2, bc, 0, 0}, gate_meta, betag_vec);
      v_f32_st_tnsr((int5){0, 3, bc, 0, 0}, gate_meta, expg_vec);
      v_i32_st_tnsr((int5){0, 0, bc, 0, 0}, seq_meta, seq_vec);
      v_i32_st_tnsr((int5){0, 1, bc, 0, 0}, seq_meta, lane);
    }
  }
}
