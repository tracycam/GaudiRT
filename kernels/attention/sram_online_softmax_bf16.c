// SPDX-License-Identifier: Apache-2.0
// SRAM-native online softmax tile kernel for Gaudi2 48 MiB SRAM FlashAttention:
//   scores   : [tile_k, tile_q, heads] (FP32, produced by MME Q @ K_tile^T in SRAM)
//   probs    : [tile_k, tile_q, heads] (BF16, written to SRAM for MME P @ V_tile)
//   tile_max : [1, tile_q, heads]      (FP32, per-row max; -inf if row fully masked)
//   tile_sum : [1, tile_q, heads]      (FP32, per-row sum of unnormalized exp)
//   SRFs     : scale (f32), softcap (f32, <=0 disables), q_start (i32),
//              k_start (i32), valid_keys (i32), causal (i32, 1=causal mask),
//              window_size (i32, <=0 disables sliding window)
// Pure-VPU (0 SFU LUTs, NaN-free on fully masked rows).
// Index space: {tile_q, heads}.
#include "tpc_math_safe.h"

void main(tensor scores, tensor probs, tensor tile_max, tensor tile_sum,
          float scale, float softcap, int q_start, int k_start,
          int valid_keys, int causal, int window_size) {
  const int tile_k = get_dim_size(scores, 0);
  const int tile_q = get_dim_size(scores, 1);
  const int heads = get_dim_size(scores, 2);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int64 lanes = (int64)read_lane_id_4b_b();
  const float neg_inf = -1.0f / 0.0f;
  const int use_softcap = (softcap > 0.0f);
  const float64 inv_softcap = use_softcap ? tpc_rcp_nonneg_f32((float64)softcap) : (float64)0.0f;

  // VLM cache for up to 1024 keys/tile (16 x float64 = 4 KiB << 64 KiB VLM).
  float64 s_buf[16];

  for (int h = begin[1]; h < end[1]; ++h) {
    if (h >= heads) continue;
    for (int r = begin[0]; r < end[0]; ++r) {
      if (r >= tile_q) continue;

      const int q_pos = q_start + r;
      int row_hi = s_i32_min(valid_keys, tile_k);
      // Intersection of causal mask (<= q_pos) and sliding window [q_pos - window + 1, q_pos]:
      // either flag bounds the right end at q_pos; window_size > 0 also bounds the left end.
      if (causal != 0 || window_size > 0) {
        row_hi = s_i32_min(row_hi, q_pos - k_start + 1);
      }
      int row_lo = 0;
      if (window_size > 0) {
        const int win_start = q_pos - window_size + 1;
        row_lo = s_i32_max(0, win_start - k_start);
      }
      if (row_hi <= row_lo) {
        // Fully masked row: emit exact zeros for P, -inf for max, 0 for sum.
        for (int c = 0; c < tile_k; c += 128) {
          v_bf16_st_tnsr((int5){c, r, h, 0, 0}, probs, (bfloat128)0);
        }
        v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_max, (float64)neg_inf);
        v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_sum, (float64)0.0f);
        continue;
      }

      // Pass 1: load, scale, optional softcap, mask outside [row_lo, row_hi) to -inf, compute max.
      float64 vmax0 = (float64)neg_inf, vmax1 = (float64)neg_inf;
      const int use_vlm = (tile_k <= 1024);
      int idx = 0;
      for (int c = 0; c < tile_k; c += 128) {
        float64 a = v_f32_ld_tnsr_b((int5){c, r, h, 0, 0}, scores) * scale;
        float64 b = v_f32_ld_tnsr_b((int5){c + 64, r, h, 0, 0}, scores) * scale;
        if (use_softcap) {
          a = tpc_tanh_f32_safe(a * inv_softcap) * softcap;
          b = tpc_tanh_f32_safe(b * inv_softcap) * softcap;
        }
        const int64 ca = lanes + c;
        const int64 cb = lanes + (c + 64);
        a = v_f32_sel_less_i32_b(ca, row_hi, a, neg_inf);
        b = v_f32_sel_less_i32_b(cb, row_hi, b, neg_inf);
        if (row_lo > 0) {
          a = v_f32_sel_geq_i32_b(ca, row_lo, a, neg_inf);
          b = v_f32_sel_geq_i32_b(cb, row_lo, b, neg_inf);
        }
        if (use_vlm) {
          s_buf[idx] = a;
          s_buf[idx + 1] = b;
          idx += 2;
        }
        vmax0 = v_f32_max_b(vmax0, a);
        vmax1 = v_f32_max_b(vmax1, b);
      }
      const float64 row_max = v_f32_reduce_nolut_max(v_f32_max_b(vmax0, vmax1));
      const float64 safe_max = v_f32_sel_eq_f32_b(row_max, neg_inf, 0.0f, row_max);

      // Pass 2: compute unnormalized exp(s - safe_max), accumulate sum, store BF16 P.
      float64 vsum0 = (float64)0.0f, vsum1 = (float64)0.0f;
      idx = 0;
      for (int c = 0; c < tile_k; c += 128) {
        const int64 ca = lanes + c;
        const int64 cb = lanes + (c + 64);
        float64 a, b;
        if (use_vlm) {
          a = s_buf[idx];
          b = s_buf[idx + 1];
          idx += 2;
        } else {
          a = v_f32_ld_tnsr_b((int5){c, r, h, 0, 0}, scores) * scale;
          b = v_f32_ld_tnsr_b((int5){c + 64, r, h, 0, 0}, scores) * scale;
          if (use_softcap) {
            a = tpc_tanh_f32_safe(a * inv_softcap) * softcap;
            b = tpc_tanh_f32_safe(b * inv_softcap) * softcap;
          }
          a = v_f32_sel_less_i32_b(ca, row_hi, a, neg_inf);
          b = v_f32_sel_less_i32_b(cb, row_hi, b, neg_inf);
          if (row_lo > 0) {
            a = v_f32_sel_geq_i32_b(ca, row_lo, a, neg_inf);
            b = v_f32_sel_geq_i32_b(cb, row_lo, b, neg_inf);
          }
        }
        float64 ea, eb;
        TPC_EXP_NEG_F32_PAIR(a - safe_max, b - safe_max, ea, eb);
        ea = v_f32_sel_less_i32_b(ca, row_hi, ea, 0.0f);
        eb = v_f32_sel_less_i32_b(cb, row_hi, eb, 0.0f);
        if (row_lo > 0) {
          ea = v_f32_sel_geq_i32_b(ca, row_lo, ea, 0.0f);
          eb = v_f32_sel_geq_i32_b(cb, row_lo, eb, 0.0f);
        }
        vsum0 += ea;
        vsum1 += eb;
        v_bf16_st_tnsr((int5){c, r, h, 0, 0}, probs,
                       convert_float128_to_bfloat128((float128){ea, eb}, SW_LINEAR | SW_RHNE));
      }
      const float64 row_sum = v_f32_reduce_nolut_add(vsum0 + vsum1);
      v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_max, row_max);
      v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_sum, row_sum);
    }
  }
}
