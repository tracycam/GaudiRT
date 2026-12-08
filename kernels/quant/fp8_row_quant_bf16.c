// SPDX-License-Identifier: Apache-2.0
// Fast per-row dynamic IEEE-FP8 (Gaudi2 E4M3 bias 7, max 240.0) quantizer for BF16 inputs.
//
// Invariants:
// - 2D index space {T, 1} with mapped width (axis 1) and row (axis 0) -> 100% 24-core parallel.
// - Pure-VPU 4x-unrolled BF16 abs/max + 64-lane FP32 max reduction + FMA-exact scale/div
//   (P-NUM-39, 0 SFU lookup, 0 div, 0 compiler VRF spills, specialFunctionUsed = 0).
// - Single-pass HBM read via 32 KiB VLM buffer (bfloat128 x_buf[128]) for K <= 16384;
//   two-pass HBM fallback for 16384 < K <= 32768.
// - 2x-unrolled Pass 2 (512 elements -> 2x 256B v_f8_st_tnsr) hides 4-cycle VPU convert/mul
//   latency to saturate HBM bandwidth on large DiT/VLM/LLM sequences.
#include "tpc_math_safe.h"

static inline float64 reduce_max_f32_nolut(float64 x) {
  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

// Bit-exact IEEE FP32 division num / max_val via FMA remainder correction (P-NUM-39).
static inline float64 exact_div_const_f32(float64 num, float max_val, float inv_max) {
  float64 q = num * inv_max;
  float64 rem = v_f32_mac_b(-q, max_val, num, 0);
  return v_f32_mac_b(rem, inv_max, q, 0);
}

// Pure-VPU non-negative FP32 reciprocal with extra FMA NR refinement (<= 0.5 ULP, 0 -> 0).
static inline float64 exact_rcp_nonneg_f32(float64 s) {
  float64 r = tpc_rcp_nonneg_f32(s);
  return v_f32_mac_b(v_f32_mac_b(-s, r, 1.0f, 0), r, r, 0);
}

// Bit-exact IEEE FP32 division x / scale via FMA remainder correction (0 / 0 -> 0 when r == 0),
// followed by single-rounding FP32 -> E4M3 (bias 7, max max_val <= 240.0, subnormal step 2^-9).
// Because every E4M3 value is an exact subset of BF16, downstream f32->bf16->f8_143 has zero
// double-rounding error.
static inline float64 exact_div_round_e4m3(float64 x, float64 scale, float64 inv_scale,
                                           float max_val) {
  float64 q = x * inv_scale;
  float64 rem = v_f32_mac_b(-q, scale, x, 0);
  float64 z = v_f32_mac_b(rem, inv_scale, q, 0);
  float64 mag = v_f32_min_b((float64)((uint64)z & 0x7fffffffu), max_val);
  uint64 bits = (uint64)mag;
  float64 normal = (float64)((bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u);
  float64 sub = v_f32_sub_b(v_f32_add_b(mag, 16384.0f), 16384.0f);
  float64 val = v_f32_sel_less_f32_b(mag, 0.015625f, sub, normal);
  return (float64)(((uint64)val) | ((uint64)z & 0x80000000u));
}

static inline void quant_store_512(tensor x_fp8, int col, int row,
                                   bfloat128 b0, bfloat128 b1, bfloat128 b2, bfloat128 b3,
                                   float64 scale, float64 inv_scale, float max_val) {
  // v_convert_bf16_to_f32_all_b + convert_float128_to_bfloat128(..., SW_RHNE) are exact
  // inverses (1 op each, zero unpack/mov_dg/pack overhead) restoring linear BF16 [0..127].
  float128 f0 = v_convert_bf16_to_f32_all_b(b0);
  float128 f1 = v_convert_bf16_to_f32_all_b(b1);
  float128 f2 = v_convert_bf16_to_f32_all_b(b2);
  float128 f3 = v_convert_bf16_to_f32_all_b(b3);
  bfloat128 q0 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f0.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f0.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  bfloat128 q1 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f1.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f1.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  bfloat128 q2 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f2.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f2.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  bfloat128 q3 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f3.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f3.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  minifloat256 m0 = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  minifloat256 m1 = convert_bfloat256_to_minifloat256(
      (bfloat256){q2, q3}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){col, row, 0, 0, 0}, x_fp8, m0);
  v_f8_st_tnsr((int5){col + 256, row, 0, 0, 0}, x_fp8, m1);
}

static inline void quant_store_256(tensor x_fp8, int col, int row,
                                   bfloat128 b0, bfloat128 b1,
                                   float64 scale, float64 inv_scale, float max_val) {
  float128 f0 = v_convert_bf16_to_f32_all_b(b0);
  float128 f1 = v_convert_bf16_to_f32_all_b(b1);
  bfloat128 q0 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f0.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f0.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  bfloat128 q1 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f1.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f1.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  v_f8_st_tnsr((int5){col, row, 0, 0, 0}, x_fp8,
               convert_bfloat256_to_minifloat256(
                   (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
}

static inline void quant_store_128(tensor x_fp8, int col, int row,
                                   bfloat128 b0, float64 scale, float64 inv_scale, float max_val) {
  float128 f0 = v_convert_bf16_to_f32_all_b(b0);
  bfloat128 q0 = convert_float128_to_bfloat128(
      (float128){exact_div_round_e4m3(f0.v1, scale, inv_scale, max_val),
                 exact_div_round_e4m3(f0.v2, scale, inv_scale, max_val)},
      SW_RHNE);
  v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, x_fp8,
                       convert_bfloat256_to_minifloat256(
                           (bfloat256){q0, (bfloat128)0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP),
                       127, 0);
}

void main(tensor x_bf16, tensor x_fp8, tensor x_row_scale, float max_val, float inv_max) {
  const int width = get_dim_size(x_bf16, 0);
  const int rows = get_dim_size(x_bf16, 1);

  // 32 KiB VLM row cache (128 * 128 BF16 = 16384 elements); safe because 0 SFU LUTs are used.
  bfloat128 x_buf[128];

  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int width_512 = width & ~511;

  for (int r = begin[0]; r < end[0]; ++r) {
    if (r >= rows) continue;
    bfloat128 vmax0 = 0, vmax1 = 0, vmax2 = 0, vmax3 = 0;

    if (width <= 16384) {
      int idx = 0;
      for (int c = 0; c < width_512; c += 512) {
        bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16);
        bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, x_bf16);
        bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, x_bf16);
        bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, x_bf16);
        x_buf[idx] = x0;
        x_buf[idx + 1] = x1;
        x_buf[idx + 2] = x2;
        x_buf[idx + 3] = x3;
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(x0));
        vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(x1));
        vmax2 = v_bf16_max_b(vmax2, v_bf16_abs_b(x2));
        vmax3 = v_bf16_max_b(vmax3, v_bf16_abs_b(x3));
        idx += 4;
      }
      for (int c = width_512; c < width; c += 128) {
        bfloat128 x = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16);
        x_buf[idx] = x;
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(x));
        idx += 1;
      }
      bfloat128 vmax_bf = v_bf16_max_b(v_bf16_max_b(vmax0, vmax1), v_bf16_max_b(vmax2, vmax3));
      float128 vf = convert_bfloat128_to_float128(vmax_bf, SW_LINEAR);
      const float64 row_max = reduce_max_f32_nolut(v_f32_max_b(vf.v1, vf.v2));
      const float64 exact_sc = exact_div_const_f32(row_max, max_val, inv_max);
      const float64 scale = v_f32_sel_grt_f32_b(
          row_max, 0.0f, v_f32_max_b(exact_sc, 1.0e-30f), 0.0f);
      const float64 inv_scale = exact_rcp_nonneg_f32(scale);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_row_scale, scale);

      int q = 0;
      for (int c = 0; c < width_512; c += 512) {
        quant_store_512(x_fp8, c, r, x_buf[q], x_buf[q + 1], x_buf[q + 2], x_buf[q + 3],
                        scale, inv_scale, max_val);
        q += 4;
      }
      int rem_c = width_512;
      if (rem_c + 256 <= width) {
        quant_store_256(x_fp8, rem_c, r, x_buf[q], x_buf[q + 1], scale, inv_scale, max_val);
        rem_c += 256;
        q += 2;
      }
      if (rem_c < width) {
        quant_store_128(x_fp8, rem_c, r, x_buf[q], scale, inv_scale, max_val);
      }
    } else {
      for (int c = 0; c < width_512; c += 512) {
        bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16);
        bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, x_bf16);
        bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, x_bf16);
        bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, x_bf16);
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(x0));
        vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(x1));
        vmax2 = v_bf16_max_b(vmax2, v_bf16_abs_b(x2));
        vmax3 = v_bf16_max_b(vmax3, v_bf16_abs_b(x3));
      }
      for (int c = width_512; c < width; c += 128) {
        bfloat128 x = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16);
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(x));
      }
      bfloat128 vmax_bf = v_bf16_max_b(v_bf16_max_b(vmax0, vmax1), v_bf16_max_b(vmax2, vmax3));
      float128 vf = convert_bfloat128_to_float128(vmax_bf, SW_LINEAR);
      const float64 row_max = reduce_max_f32_nolut(v_f32_max_b(vf.v1, vf.v2));
      const float64 exact_sc = exact_div_const_f32(row_max, max_val, inv_max);
      const float64 scale = v_f32_sel_grt_f32_b(
          row_max, 0.0f, v_f32_max_b(exact_sc, 1.0e-30f), 0.0f);
      const float64 inv_scale = exact_rcp_nonneg_f32(scale);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_row_scale, scale);

      for (int c = 0; c < width_512; c += 512) {
        bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16);
        bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, x_bf16);
        bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, x_bf16);
        bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, x_bf16);
        quant_store_512(x_fp8, c, r, b0, b1, b2, b3, scale, inv_scale, max_val);
      }
      int rem_c = width_512;
      if (rem_c + 256 <= width) {
        bfloat128 b0 = v_bf16_ld_tnsr_b((int5){rem_c, r, 0, 0, 0}, x_bf16);
        bfloat128 b1 = v_bf16_ld_tnsr_b((int5){rem_c + 128, r, 0, 0, 0}, x_bf16);
        quant_store_256(x_fp8, rem_c, r, b0, b1, scale, inv_scale, max_val);
        rem_c += 256;
      }
      if (rem_c < width) {
        bfloat128 b0 = v_bf16_ld_tnsr_b((int5){rem_c, r, 0, 0, 0}, x_bf16);
        quant_store_128(x_fp8, rem_c, r, b0, scale, inv_scale, max_val);
      }
    }
  }
}
