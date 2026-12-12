// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Masked Sparse Attention Softmax with Optional Attention Sink (48 MiB SRAM):
//   scores    : {k_pad, num_q_heads, ct} FP32  (from MME Q @ K^T; k_pad % 128 == 0)
//   mask      : {k_pad, ct} FP32               (0.0f valid, -inf invalid/padding)
//   attn_sink : {num_q_heads} FP32             (optional when has_sink != 0)
//   probs     : {k_pad, num_q_heads, ct} BF16  (normalized probabilities -> MME P @ V)
//
// Properties:
//   - 0 SFU LUTs (TPC_EXP2_NEG_F32_PAIR + tpc_exp_f32_safe + tpc_rcp_nonneg_f32).
//   - Caches exp values in 8 KiB VLM for k_pad <= 2048 (single exp pass); clean 3-pass fallback
//     for arbitrary k_pad > 2048.
//   - Strictly NaN-free even when every KV position is masked (all-zero probabilities).
//   - Exact 256B cache-line isolation per (t, h) row since k_pad % 128 == 0.
#include "tpc_math_safe.h"

#define SPARSE_SM_VLM_VECS 32  // 32 * 64 FP32 = 2048 elements = 8 KiB VLM

void main(tensor scores, tensor mask, tensor attn_sink, tensor probs,
          int k_pad, int num_q_heads, int ct, float scale, int has_sink) {
  const int total_rows = ct * num_q_heads;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], total_rows);

  const float neg_inf = -1.0f / 0.0f;
  const float64 scale_v = (float64)scale;
  const float64 scale_l2 = (float64)(scale * TPC_LOG2E_F32);
  const int use_vlm = (k_pad <= SPARSE_SM_VLM_VECS * 64);

  float64 e_vlm[SPARSE_SM_VLM_VECS];

  for (int row = beg[0]; row < r_end; ++row) {
    const int t = row / num_q_heads;
    const int h = row - t * num_q_heads;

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
    const float64 neg_rmax_l2 = -(safe_rmax * (float64)TPC_LOG2E_F32);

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
  }
}
