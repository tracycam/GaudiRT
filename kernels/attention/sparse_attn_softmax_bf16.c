// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Masked Sparse Attention Softmax with Optional Attention Sink (48 MiB SRAM):
//   scores    : {k_pad, num_q_heads, ct} FP32  (from MME Q @ K^T; k_pad % 128 == 0)
//   mask      : {k_pad, ct} FP32               (0.0f valid, -inf invalid/padding)
//   attn_sink : {num_q_heads} FP32             (optional when has_sink != 0)
//   probs     : {k_pad, num_q_heads, ct} BF16  (normalized probabilities -> MME P @ V)
//   out_lse   : has_lse==1 -> {total_rows} FP32; has_lse==2 -> {64, total_rows} FP32 SRAM scratch
//
// Properties:
//   - 0 SFU LUTs (TPC_EXP2_NEG_F32_PAIR + tpc_exp_f32_safe + tpc_rcp_nonneg_f32).
//   - Single-pass Pure-VRF fastpath for k_pad == 512 (zero SRAM re-reads, zero VLM spills).
//   - VLM-cached path for other k_pad <= 2048; clean 3-pass fallback for k_pad > 2048.
//   - Strictly NaN-free even when every KV position is masked (all-zero probabilities).
//   - Exact 256B cache-line isolation per (t, h) row since k_pad % 128 == 0.
#include "tpc_math_safe.h"

#define SPARSE_SM_VLM_VECS 32  // 32 * 64 FP32 = 2048 elements = 8 KiB VLM

void main(tensor scores, tensor mask, tensor attn_sink, tensor probs, tensor out_lse,
          int k_pad, int num_q_heads, int ct, float scale, int has_sink, int has_lse,
          int lse_slot_base, int lse_box_r, int lse_spc) {
  const int total_rows = ct * num_q_heads;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], total_rows);

  const float neg_inf = -1.0f / 0.0f;
  const float64 scale_v = (float64)scale;
  const float64 log2e_v = (float64)TPC_LOG2E_F32;
  const float64 scale_l2 = (float64)(scale * TPC_LOG2E_F32);
  const uint64 lid_u = read_lane_id_4b_b();

  int t = beg[0] / num_q_heads;
  int h = beg[0] - t * num_q_heads;
  int lse_slot = (has_lse == 2) ? (lse_slot_base + (beg[0] / lse_box_r) * lse_spc) : 0;

  // Fast Pure-VRF single-read path for k_pad == 512 (8 float64 vectors live in VRF, 0 VLM spills!).
  if (k_pad == 512) {
    float64 lse_max_buf = (float64)0.0f;
    float64 lse_sum_buf = (float64)0.0f;
    int lse_cnt = 0;
    int lse_base = beg[0];

    for (int row = beg[0]; row < r_end; ++row) {
      const float64 k0 = v_f32_ld_tnsr_b((int5){  0, t, 0, 0, 0}, mask);
      const float64 k1 = v_f32_ld_tnsr_b((int5){ 64, t, 0, 0, 0}, mask);
      const float64 k2 = v_f32_ld_tnsr_b((int5){128, t, 0, 0, 0}, mask);
      const float64 k3 = v_f32_ld_tnsr_b((int5){192, t, 0, 0, 0}, mask);
      const float64 k4 = v_f32_ld_tnsr_b((int5){256, t, 0, 0, 0}, mask);
      const float64 k5 = v_f32_ld_tnsr_b((int5){320, t, 0, 0, 0}, mask);
      const float64 k6 = v_f32_ld_tnsr_b((int5){384, t, 0, 0, 0}, mask);
      const float64 k7 = v_f32_ld_tnsr_b((int5){448, t, 0, 0, 0}, mask);

      const float64 v0 = v_f32_sel_geq_f32_b(k0, 0.0f, v_f32_ld_tnsr_b((int5){  0, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v1 = v_f32_sel_geq_f32_b(k1, 0.0f, v_f32_ld_tnsr_b((int5){ 64, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v2 = v_f32_sel_geq_f32_b(k2, 0.0f, v_f32_ld_tnsr_b((int5){128, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v3 = v_f32_sel_geq_f32_b(k3, 0.0f, v_f32_ld_tnsr_b((int5){192, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v4 = v_f32_sel_geq_f32_b(k4, 0.0f, v_f32_ld_tnsr_b((int5){256, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v5 = v_f32_sel_geq_f32_b(k5, 0.0f, v_f32_ld_tnsr_b((int5){320, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v6 = v_f32_sel_geq_f32_b(k6, 0.0f, v_f32_ld_tnsr_b((int5){384, h, t, 0, 0}, scores) * scale_v, neg_inf);
      const float64 v7 = v_f32_sel_geq_f32_b(k7, 0.0f, v_f32_ld_tnsr_b((int5){448, h, t, 0, 0}, scores) * scale_v, neg_inf);

      float64 m01 = v_f32_max_b(v0, v1);
      float64 m23 = v_f32_max_b(v2, v3);
      float64 m45 = v_f32_max_b(v4, v5);
      float64 m67 = v_f32_max_b(v6, v7);
      float64 rmax = v_f32_reduce_nolut_max(v_f32_max_b(v_f32_max_b(m01, m23), v_f32_max_b(m45, m67)));
      float64 sink_v = (float64)neg_inf;
      if (has_sink != 0) {
        sink_v = (float64)s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, attn_sink));
        rmax = v_f32_max_b(rmax, sink_v);
      }
      const float64 safe_rmax = v_f32_sel_eq_f32_b(rmax, neg_inf, 0.0f, rmax);
      const float64 neg_rmax_l2 = -(safe_rmax * log2e_v);

      float64 e0, e1, e2, e3, e4, e5, e6, e7;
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
      {
        const float64 d4 = v_f32_sel_eq_f32_b(v4, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v4, log2e_v, neg_rmax_l2, 0), 0.0f));
        const float64 d5 = v_f32_sel_eq_f32_b(v5, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v5, log2e_v, neg_rmax_l2, 0), 0.0f));
        TPC_EXP2_NEG_F32_PAIR(d4, d5, e4, e5);
        e4 = v_f32_sel_eq_f32_b(v4, neg_inf, 0.0f, e4);
        e5 = v_f32_sel_eq_f32_b(v5, neg_inf, 0.0f, e5);
      }
      {
        const float64 d6 = v_f32_sel_eq_f32_b(v6, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v6, log2e_v, neg_rmax_l2, 0), 0.0f));
        const float64 d7 = v_f32_sel_eq_f32_b(v7, neg_inf, -126.0f, v_f32_min_b(v_f32_mac_b(v7, log2e_v, neg_rmax_l2, 0), 0.0f));
        TPC_EXP2_NEG_F32_PAIR(d6, d7, e6, e7);
        e6 = v_f32_sel_eq_f32_b(v6, neg_inf, 0.0f, e6);
        e7 = v_f32_sel_eq_f32_b(v7, neg_inf, 0.0f, e7);
      }

      const float64 sum_v = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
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

      v_bf16_st_tnsr((int5){  0, h, t, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){e0 * inv_sum, e1 * inv_sum}, SW_LINEAR | SW_RHNE));
      v_bf16_st_tnsr((int5){128, h, t, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){e2 * inv_sum, e3 * inv_sum}, SW_LINEAR | SW_RHNE));
      v_bf16_st_tnsr((int5){256, h, t, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){e4 * inv_sum, e5 * inv_sum}, SW_LINEAR | SW_RHNE));
      v_bf16_st_tnsr((int5){384, h, t, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){e6 * inv_sum, e7 * inv_sum}, SW_LINEAR | SW_RHNE));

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

  // General path for arbitrary k_pad (e.g. 128, 256, 640, >512).
  const int use_vlm = (k_pad <= SPARSE_SM_VLM_VECS * 64);
  float64 e_vlm[SPARSE_SM_VLM_VECS];
  float64 lse_max_buf = (float64)0.0f;
  float64 lse_sum_buf = (float64)0.0f;
  int lse_cnt = 0;
  int lse_base = beg[0];

  for (int row = beg[0]; row < r_end; ++row) {
    // Pass 1: row max across valid positions (strictly masking invalid lanes to -inf).
    float64 m0 = (float64)neg_inf;
    float64 m1 = (float64)neg_inf;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < k_pad; c += 128) {
      const float64 s0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores);
      const float64 s1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores);
      const float64 k0 = v_f32_ld_tnsr_b((int5){c,      t, 0, 0, 0}, mask);
      const float64 k1 = v_f32_ld_tnsr_b((int5){c + 64, t, 0, 0, 0}, mask);
      const float64 v0 = v_f32_sel_geq_f32_b(k0, 0.0f, s0 * scale_v, neg_inf);
      const float64 v1 = v_f32_sel_geq_f32_b(k1, 0.0f, s1 * scale_v, neg_inf);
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

    // Pass 2: base-2 exp2 and sum (cached in VLM for k_pad <= 2048).
    float64 sum_v = 0.0f;
    int vi = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < k_pad; c += 128) {
      const float64 s0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores);
      const float64 s1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores);
      const float64 k0 = v_f32_ld_tnsr_b((int5){c,      t, 0, 0, 0}, mask);
      const float64 k1 = v_f32_ld_tnsr_b((int5){c + 64, t, 0, 0, 0}, mask);
      const float64 d0 = v_f32_sel_geq_f32_b(
          k0, 0.0f, v_f32_min_b(v_f32_mac_b(s0, scale_l2, neg_rmax_l2, 0), 0.0f), -126.0f);
      const float64 d1 = v_f32_sel_geq_f32_b(
          k1, 0.0f, v_f32_min_b(v_f32_mac_b(s1, scale_l2, neg_rmax_l2, 0), 0.0f), -126.0f);
      float64 e0, e1;
      TPC_EXP2_NEG_F32_PAIR(d0, d1, e0, e1);
      e0 = v_f32_sel_geq_f32_b(k0, 0.0f, e0, 0.0f);
      e1 = v_f32_sel_geq_f32_b(k1, 0.0f, e1, 0.0f);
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

    // Pass 3: normalize to BF16 probabilities in SRAM.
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
        const float64 k0 = v_f32_ld_tnsr_b((int5){c,      t, 0, 0, 0}, mask);
        const float64 k1 = v_f32_ld_tnsr_b((int5){c + 64, t, 0, 0, 0}, mask);
        const float64 d0 = v_f32_sel_geq_f32_b(
            k0, 0.0f, v_f32_min_b(v_f32_mac_b(s0, scale_l2, neg_rmax_l2, 0), 0.0f), -126.0f);
        const float64 d1 = v_f32_sel_geq_f32_b(
            k1, 0.0f, v_f32_min_b(v_f32_mac_b(s1, scale_l2, neg_rmax_l2, 0), 0.0f), -126.0f);
        float64 e0, e1;
        TPC_EXP2_NEG_F32_PAIR(d0, d1, e0, e1);
        const float64 p0 = v_f32_sel_geq_f32_b(k0, 0.0f, e0, 0.0f) * inv_sum;
        const float64 p1 = v_f32_sel_geq_f32_b(k1, 0.0f, e1, 0.0f) * inv_sum;
        v_bf16_st_tnsr((int5){c, h, t, 0, 0}, probs,
                       convert_float128_to_bfloat128((float128){p0, p1}, SW_LINEAR | SW_RHNE));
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
