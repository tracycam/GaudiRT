// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Banded Sliding-Window Causal Softmax in 48 MiB SRAM (zero mask tensor!):
//   scores    : {k_pad, num_q_heads, qb} FP32  (from 2D MME Q_blk @ K_win^T; k_pad % 128 == 0)
//   attn_sink : {num_q_heads} FP32             (optional when has_sink != 0)
//   probs     : {k_pad, num_q_heads, qb} BF16  (normalized probabilities -> 2D MME P @ V_win)
//   out_lse   : has_lse==1 -> {total_rows} FP32; has_lse==2 -> {64, total_rows} FP32 SRAM scratch
//
// Each query token t in [0..qb-1] sits at relative window position q_rel = q_pos0_rel + t
// and attends strictly to columns c in [max(0, q_rel - (window_size - 1)), min(k_len - 1, q_rel)].
// Pure-VRF single-pass fastpath for k_pad == 256 (zero SRAM re-reads, zero VLM spills).
#include "tpc_math_safe.h"

#define SWA_SM_VLM_VECS 32  // 32 * 64 FP32 = 2048 elements = 8 KiB VLM

void main(tensor scores, tensor attn_sink, tensor probs, tensor out_lse,
          int k_pad, int num_q_heads, int qb,
          int q_pos0_rel, int window_size, int k_len,
          float scale, int has_sink, int has_lse,
          int lse_slot_base, int lse_box_r, int lse_spc) {
  const int total_rows = qb * num_q_heads;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], total_rows);

  const float neg_inf = -1.0f / 0.0f;
  const float64 scale_v = (float64)scale;
  const float64 log2e_v = (float64)TPC_LOG2E_F32;
  const float64 scale_l2 = (float64)(scale * TPC_LOG2E_F32);
  const uint64 lid_u = read_lane_id_4b_b();
  const int64 lid = (int64)lid_u;

  int t = beg[0] / num_q_heads;
  int h = beg[0] - t * num_q_heads;
  int lse_slot = (has_lse == 2) ? (lse_slot_base + (beg[0] / lse_box_r) * lse_spc) : 0;

  // Fast Pure-VRF single-read path for k_pad == 256 (4 float64 vectors live in VRF, 0 VLM spills!).
  if (k_pad == 256) {
    const int64 col0 = lid;
    const int64 col1 = lid + 64;
    const int64 col2 = lid + 128;
    const int64 col3 = lid + 192;
    float64 lse_max_buf = (float64)0.0f;
    float64 lse_sum_buf = (float64)0.0f;
    int lse_cnt = 0;
    int lse_base = beg[0];

    for (int row = beg[0]; row < r_end; ++row) {
      const int q_rel = q_pos0_rel + t;
      const int c_lo = (window_size > 0) ? s_i32_max(0, q_rel - (window_size - 1)) : 0;
      const int c_hi = s_i32_min(k_len - 1, q_rel);

      float64 v0 = v_f32_ld_tnsr_b((int5){  0, h, t, 0, 0}, scores) * scale_v;
      float64 v1 = v_f32_ld_tnsr_b((int5){ 64, h, t, 0, 0}, scores) * scale_v;
      float64 v2 = v_f32_ld_tnsr_b((int5){128, h, t, 0, 0}, scores) * scale_v;
      float64 v3 = v_f32_ld_tnsr_b((int5){192, h, t, 0, 0}, scores) * scale_v;

      v0 = v_f32_sel_leq_i32_b(col0, c_hi, v_f32_sel_geq_i32_b(col0, c_lo, v0, neg_inf), neg_inf);
      v1 = v_f32_sel_leq_i32_b(col1, c_hi, v_f32_sel_geq_i32_b(col1, c_lo, v1, neg_inf), neg_inf);
      v2 = v_f32_sel_leq_i32_b(col2, c_hi, v_f32_sel_geq_i32_b(col2, c_lo, v2, neg_inf), neg_inf);
      v3 = v_f32_sel_leq_i32_b(col3, c_hi, v_f32_sel_geq_i32_b(col3, c_lo, v3, neg_inf), neg_inf);

      float64 rmax = v_f32_reduce_nolut_max(v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3)));
      float64 sink_v = (float64)neg_inf;
      if (has_sink != 0) {
        sink_v = (float64)s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, attn_sink));
        rmax = v_f32_max_b(rmax, sink_v);
      }
      const float64 safe_rmax = v_f32_sel_eq_f32_b(rmax, neg_inf, 0.0f, rmax);
      const float64 neg_rmax_l2 = -(safe_rmax * log2e_v);

      float64 e0, e1, e2, e3;
      {
        const float64 d0 = v_f32_sel_eq_f32_b(v0, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v0, log2e_v, neg_rmax_l2, 0), 0.0f));
        const float64 d1 = v_f32_sel_eq_f32_b(v1, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v1, log2e_v, neg_rmax_l2, 0), 0.0f));
        TPC_EXP2_NEG_F32_PAIR(d0, d1, e0, e1);
        e0 = v_f32_sel_eq_f32_b(v0, neg_inf, 0.0f, e0);
        e1 = v_f32_sel_eq_f32_b(v1, neg_inf, 0.0f, e1);
      }
      {
        const float64 d2 = v_f32_sel_eq_f32_b(v2, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v2, log2e_v, neg_rmax_l2, 0), 0.0f));
        const float64 d3 = v_f32_sel_eq_f32_b(v3, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v3, log2e_v, neg_rmax_l2, 0), 0.0f));
        TPC_EXP2_NEG_F32_PAIR(d2, d3, e2, e3);
        e2 = v_f32_sel_eq_f32_b(v2, neg_inf, 0.0f, e2);
        e3 = v_f32_sel_eq_f32_b(v3, neg_inf, 0.0f, e3);
      }

      float64 sum_e = v_f32_reduce_nolut_add((e0 + e1) + (e2 + e3));
      if (has_sink != 0) {
        sum_e = sum_e + tpc_exp_f32_safe(sink_v - safe_rmax);
      }
      const float64 inv_sum = tpc_rcp_nonneg_f32(sum_e);

      if (has_lse != 0) {
        lse_max_buf = v_f32_sel_eq_u32_b(lid_u, (unsigned)lse_cnt, safe_rmax, lse_max_buf);
        lse_sum_buf = v_f32_sel_eq_u32_b(lid_u, (unsigned)lse_cnt, sum_e, lse_sum_buf);
        ++lse_cnt;
        if (lse_cnt == 64) {
          const float64 lse_vec = v_f32_sel_grt_f32_b(
              lse_sum_buf, 0.0f, lse_max_buf + tpc_log_f32_safe(lse_sum_buf), neg_inf);
          if (has_lse == 2) {
            v_f32_st_tnsr((int5){0, lse_slot, 0, 0, 0}, out_lse, lse_vec);
            ++lse_slot;
          } else {
            v_f32_st_tnsr((int5){lse_base, 0, 0, 0, 0}, out_lse, lse_vec);
            lse_base += 64;
          }
          lse_cnt = 0;
        }
      }

      v_bf16_st_tnsr((int5){  0, h, t, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){e0 * inv_sum, e1 * inv_sum}, SW_LINEAR | SW_RHNE));
      v_bf16_st_tnsr((int5){128, h, t, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){e2 * inv_sum, e3 * inv_sum}, SW_LINEAR | SW_RHNE));

      if (++h == num_q_heads) { h = 0; ++t; }
    }
    if (has_lse != 0 && lse_cnt > 0) {
      const float64 lse_vec = v_f32_sel_grt_f32_b(
          lse_sum_buf, 0.0f, lse_max_buf + tpc_log_f32_safe(lse_sum_buf), neg_inf);
      if (has_lse == 2) {
        v_f32_st_tnsr((int5){0, lse_slot, 0, 0, 0}, out_lse, lse_vec);
      } else {
        v_f32_st_tnsr_partial((int5){lse_base, 0, 0, 0, 0}, out_lse, lse_vec, (char)(lse_cnt - 1), 0);
      }
    }
    return;
  }

  // General path for arbitrary k_pad (e.g. 128, 384, 512, ...).
  const int use_vlm = (k_pad <= SWA_SM_VLM_VECS * 64);
  float64 e_vlm[SWA_SM_VLM_VECS];
  float64 lse_max_buf = (float64)0.0f;
  float64 lse_sum_buf = (float64)0.0f;
  int lse_cnt = 0;
  int lse_base = beg[0];

  for (int row = beg[0]; row < r_end; ++row) {
    const int q_rel = q_pos0_rel + t;
    const int c_lo = (window_size > 0) ? s_i32_max(0, q_rel - (window_size - 1)) : 0;
    const int c_hi = s_i32_min(k_len - 1, q_rel);

    float64 m0 = (float64)neg_inf;
    float64 m1 = (float64)neg_inf;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < k_pad; c += 128) {
      const float64 s0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores);
      const float64 s1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores);
      const int64 col0 = lid + c;
      const int64 col1 = lid + (c + 64);
      float64 v0 = v_f32_sel_geq_i32_b(col0, c_lo, s0 * scale_v, neg_inf);
      v0 = v_f32_sel_leq_i32_b(col0, c_hi, v0, neg_inf);
      float64 v1 = v_f32_sel_geq_i32_b(col1, c_lo, s1 * scale_v, neg_inf);
      v1 = v_f32_sel_leq_i32_b(col1, c_hi, v1, neg_inf);
      m0 = v_f32_max_b(m0, v0);
      m1 = v_f32_max_b(m1, v1);
    }
    float64 rmax = v_f32_reduce_nolut_max(v_f32_max_b(m0, m1));
    float64 sink_v = (float64)neg_inf;
    if (has_sink != 0) {
      sink_v = (float64)s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, attn_sink));
      rmax = v_f32_max_b(rmax, sink_v);
    }
    const float64 safe_rmax = v_f32_sel_eq_f32_b(rmax, neg_inf, 0.0f, rmax);
    const float64 neg_rmax_l2 = -(safe_rmax * log2e_v);

    float64 sum_v = 0.0f;
    int vi = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < k_pad; c += 128) {
      const float64 s0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores);
      const float64 s1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores);
      const int64 col0 = lid + c;
      const int64 col1 = lid + (c + 64);
      float64 d0 = v_f32_min_b(v_f32_mac_b(s0, scale_l2, neg_rmax_l2, 0), 0.0f);
      d0 = v_f32_sel_geq_i32_b(col0, c_lo, d0, -126.0f);
      d0 = v_f32_sel_leq_i32_b(col0, c_hi, d0, -126.0f);
      float64 d1 = v_f32_min_b(v_f32_mac_b(s1, scale_l2, neg_rmax_l2, 0), 0.0f);
      d1 = v_f32_sel_geq_i32_b(col1, c_lo, d1, -126.0f);
      d1 = v_f32_sel_leq_i32_b(col1, c_hi, d1, -126.0f);
      float64 e0, e1;
      TPC_EXP2_NEG_F32_PAIR(d0, d1, e0, e1);
      e0 = v_f32_sel_geq_i32_b(col0, c_lo, e0, 0.0f);
      e0 = v_f32_sel_leq_i32_b(col0, c_hi, e0, 0.0f);
      e1 = v_f32_sel_geq_i32_b(col1, c_lo, e1, 0.0f);
      e1 = v_f32_sel_leq_i32_b(col1, c_hi, e1, 0.0f);
      sum_v = sum_v + (e0 + e1);
      if (use_vlm) {
        e_vlm[vi + 0] = e0;
        e_vlm[vi + 1] = e1;
        vi += 2;
      }
    }
    float64 sum_e = v_f32_reduce_nolut_add(sum_v);
    if (has_sink != 0) {
      sum_e = sum_e + tpc_exp_f32_safe(sink_v - safe_rmax);
    }
    const float64 inv_sum = tpc_rcp_nonneg_f32(sum_e);

    if (has_lse != 0) {
      lse_max_buf = v_f32_sel_eq_u32_b(lid_u, (unsigned)lse_cnt, safe_rmax, lse_max_buf);
      lse_sum_buf = v_f32_sel_eq_u32_b(lid_u, (unsigned)lse_cnt, sum_e, lse_sum_buf);
      ++lse_cnt;
      if (lse_cnt == 64) {
        const float64 lse_vec = v_f32_sel_grt_f32_b(
            lse_sum_buf, 0.0f, lse_max_buf + tpc_log_f32_safe(lse_sum_buf), neg_inf);
        if (has_lse == 2) {
          v_f32_st_tnsr((int5){0, lse_slot, 0, 0, 0}, out_lse, lse_vec);
          ++lse_slot;
        } else {
          v_f32_st_tnsr((int5){lse_base, 0, 0, 0, 0}, out_lse, lse_vec);
          lse_base += 64;
        }
        lse_cnt = 0;
      }
    }

    if (use_vlm) {
      vi = 0;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < k_pad; c += 128) {
        const float64 p0 = e_vlm[vi + 0] * inv_sum;
        const float64 p1 = e_vlm[vi + 1] * inv_sum;
        vi += 2;
        v_bf16_st_tnsr((int5){c, h, t, 0, 0}, probs,
                       convert_float128_to_bfloat128((float128){p0, p1}, SW_LINEAR | SW_RHNE));
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < k_pad; c += 128) {
        const float64 s0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores);
        const float64 s1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores);
        const int64 col0 = lid + c;
        const int64 col1 = lid + (c + 64);
        float64 d0 = v_f32_min_b(v_f32_mac_b(s0, scale_l2, neg_rmax_l2, 0), 0.0f);
        d0 = v_f32_sel_geq_i32_b(col0, c_lo, d0, -126.0f);
        d0 = v_f32_sel_leq_i32_b(col0, c_hi, d0, -126.0f);
        float64 d1 = v_f32_min_b(v_f32_mac_b(s1, scale_l2, neg_rmax_l2, 0), 0.0f);
        d1 = v_f32_sel_geq_i32_b(col1, c_lo, d1, -126.0f);
        d1 = v_f32_sel_leq_i32_b(col1, c_hi, d1, -126.0f);
        float64 e0, e1;
        TPC_EXP2_NEG_F32_PAIR(d0, d1, e0, e1);
        e0 = v_f32_sel_geq_i32_b(col0, c_lo, e0, 0.0f);
        e0 = v_f32_sel_leq_i32_b(col0, c_hi, e0, 0.0f);
        e1 = v_f32_sel_geq_i32_b(col1, c_lo, e1, 0.0f);
        e1 = v_f32_sel_leq_i32_b(col1, c_hi, e1, 0.0f);
        v_bf16_st_tnsr((int5){c, h, t, 0, 0}, probs,
                       convert_float128_to_bfloat128((float128){e0 * inv_sum, e1 * inv_sum},
                                                     SW_LINEAR | SW_RHNE));
      }
    }

    if (++h == num_q_heads) { h = 0; ++t; }
  }
  if (has_lse != 0 && lse_cnt > 0) {
    const float64 lse_vec = v_f32_sel_grt_f32_b(
        lse_sum_buf, 0.0f, lse_max_buf + tpc_log_f32_safe(lse_sum_buf), neg_inf);
    if (has_lse == 2) {
      v_f32_st_tnsr((int5){0, lse_slot, 0, 0, 0}, out_lse, lse_vec);
    } else {
      v_f32_st_tnsr_partial((int5){lse_base, 0, 0, 0, 0}, out_lse, lse_vec, (char)(lse_cnt - 1), 0);
    }
  }
}
