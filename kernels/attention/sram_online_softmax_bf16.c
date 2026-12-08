// SPDX-License-Identifier: Apache-2.0
// SRAM-native online softmax tile kernel for Gaudi2 48 MiB SRAM FlashAttention:
//   scores   : [tile_k, tile_q, heads] (FP32, produced by MME Q @ K_tile^T in SRAM)
//   probs    : [tile_k, tile_q, heads] (BF16, written to SRAM for MME P @ V_tile)
//   tile_max : [1, tile_q, heads]      (FP32, per-row max; -inf if row fully masked)
//   tile_sum : [1, tile_q, heads]      (FP32, per-row sum of unnormalized exp)
//   SRFs     : scale (f32), softcap (f32, <=0 disables), q_start (i32),
//              k_start (i32), valid_keys (i32), causal (i32, 1=causal mask)
// Pure-VPU (0 SFU LUTs, NaN-free on fully masked rows).
// Index space: {tile_q, heads}.
#include "tpc_math_safe.h"

static inline float64 _sm_reduce_add(float64 x) {
  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
  x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xffffffff,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                SW_DUAL_GROUP3_EN, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 _sm_reduce_max(float64 x) {
  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

void main(tensor scores, tensor probs, tensor tile_max, tensor tile_sum,
          float scale, float softcap, int q_start, int k_start,
          int valid_keys, int causal) {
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

      int row_limit = s_i32_min(valid_keys, tile_k);
      if (causal != 0) {
        const int causal_limit = (q_start + r) - k_start + 1;
        row_limit = s_i32_min(row_limit, causal_limit);
      }
      if (row_limit < 0) row_limit = 0;

      if (row_limit == 0) {
        // Fully masked row: emit exact zeros for P, -inf for max, 0 for sum.
        for (int c = 0; c < tile_k; c += 128) {
          v_bf16_st_tnsr((int5){c, r, h, 0, 0}, probs, (bfloat128)0);
        }
        v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_max, (float64)neg_inf);
        v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_sum, (float64)0.0f);
        continue;
      }

      // Pass 1: load, scale, optional softcap, mask >= row_limit to -inf, compute max.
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
        a = v_f32_sel_less_i32_b(lanes + c, row_limit, a, neg_inf);
        b = v_f32_sel_less_i32_b(lanes + (c + 64), row_limit, b, neg_inf);
        if (use_vlm) {
          s_buf[idx] = a;
          s_buf[idx + 1] = b;
          idx += 2;
        }
        vmax0 = v_f32_max_b(vmax0, a);
        vmax1 = v_f32_max_b(vmax1, b);
      }
      const float64 row_max = _sm_reduce_max(v_f32_max_b(vmax0, vmax1));
      const float64 safe_max = v_f32_sel_eq_f32_b(row_max, neg_inf, 0.0f, row_max);

      // Pass 2: compute unnormalized exp(s - safe_max), accumulate sum, store BF16 P.
      float64 vsum0 = (float64)0.0f, vsum1 = (float64)0.0f;
      idx = 0;
      for (int c = 0; c < tile_k; c += 128) {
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
          a = v_f32_sel_less_i32_b(lanes + c, row_limit, a, neg_inf);
          b = v_f32_sel_less_i32_b(lanes + (c + 64), row_limit, b, neg_inf);
        }
        float64 ea, eb;
        TPC_EXP_NEG_F32_PAIR(a - safe_max, b - safe_max, ea, eb);
        ea = v_f32_sel_less_i32_b(lanes + c, row_limit, ea, 0.0f);
        eb = v_f32_sel_less_i32_b(lanes + (c + 64), row_limit, eb, 0.0f);
        vsum0 += ea;
        vsum1 += eb;
        v_bf16_st_tnsr((int5){c, r, h, 0, 0}, probs,
                       convert_float128_to_bfloat128((float128){ea, eb}, SW_LINEAR | SW_RHNE));
      }
      const float64 row_sum = _sm_reduce_add(vsum0 + vsum1);
      v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_max, row_max);
      v_f32_st_tnsr((int5){0, r, h, 0, 0}, tile_sum, row_sum);
    }
  }
}
