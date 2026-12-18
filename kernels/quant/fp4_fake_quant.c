// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD block FP4 (E2M1) fake-quantization kernel for Gaudi2 TPC.
//   DATA_BF16 == 1 : quant/fp4_fake_quant_bf16.o  (src/dst: 1D {num_elems} BF16)
//   DATA_BF16 == 0 : quant/fp4_fake_quant_f32.o   (src/dst: 1D {num_elems} FP32)
//   scale_mode == 0 : OCP UE8M0 per-32 power-of-two scale (ceil_pow2(max(amax, 6*2^-126) / 6))
//   scale_mode == 1 : E4M3FN per-16 scale (clamp(amax / 6, 2^-9, 448) rounded RTNE to E4M3FN)
//   E2M1 rounding   : exact round-to-nearest-even on [-6, 6], 0 divisions on UE8M0 path.
// Index space: {ceil(num_elems / (DATA_BF16 ? 128 : 64)), 1, 1, 1, 1}.
// Requires num_elems % block_size == 0 (32 for mode 0, 16 for mode 1).
#include "tpc_math_safe.h"

#ifndef DATA_BF16
#define DATA_BF16 1
#endif

#define FP4FQ_ALL_DG \
  (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 fp4fq_swap_g01(float64 v) {
  return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | FP4FQ_ALL_DG, 0);
}

static inline float64 fp4fq_shuf8_all(float64 v, uchar256 mask) {
  const float64 sw = fp4fq_swap_g01(v);
  const float64 g0 = v_f32_shuffle_b(v, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | FP4FQ_ALL_DG, g0);
}

// Replicate per-16-lane (per-DualGroup) max across all 16 lanes of each DualGroup.
static inline float64 fp4fq_reduce16_max(float64 v,
                                         uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  v = v_f32_max_b(v, fp4fq_shuf8_all(v, mx1));
  v = v_f32_max_b(v, fp4fq_shuf8_all(v, mx2));
  v = v_f32_max_b(v, fp4fq_shuf8_all(v, mx4));
  return v_f32_max_b(v, fp4fq_swap_g01(v));
}

// Replicate per-32-lane max across lanes [0..31] and lanes [32..63].
static inline float64 fp4fq_reduce32_max(float64 v,
                                         uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  v = fp4fq_reduce16_max(v, mx1, mx2, mx4);
  const float64 pair_dg = v_f32_mov_dual_group_all_b(
      v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_max_b(v, pair_dg);
}

static inline float64 fp4fq_round_e2m1_rne(float64 scaled) {
  const float64 sc = v_f32_min_b(v_f32_max_b(scaled, -6.0f), 6.0f);
  const float64 mag = v_f32_abs_b(sc);
  const float64 inv_step = v_f32_sel_less_f32_b(
      mag, 2.0f, 2.0f, v_f32_sel_less_f32_b(mag, 4.0f, 1.0f, 0.5f));
  const float64 step = v_f32_sel_less_f32_b(
      mag, 2.0f, 0.5f, v_f32_sel_less_f32_b(mag, 4.0f, 1.0f, 2.0f));
  const int64 q_i = v_convert_f32_to_i32_b(mag * inv_step, SW_RHNE);
  const float64 q_mag = v_convert_i32_to_f32_b(q_i, SW_RHNE) * step;
  const uint64 sign = (uint64)sc & 0x80000000u;
  return v_f32_sel_eq_f32_b(q_mag, 0.0f, 0.0f, (float64)((uint64)q_mag | sign));
}

static inline float64 fp4fq_process_vec64(float64 x, int scale_mode,
                                          uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  const float64 ax = v_f32_abs_b(x);
  if (scale_mode == 0) {
    // Mode 0: per-32 UE8M0 power-of-two scale.
    const float64 amax = v_f32_max_b(fp4fq_reduce32_max(ax, mx1, mx2, mx4), 6.0f * 0x1p-126f);
    const float64 raw = amax * (1.0f / 6.0f);
    const float64 bounded = v_f32_min_b(v_f32_max_b(raw, 0x1p-126f), 0x1p126f);
    const int64 exp_bits = ((int64)bounded + 0x7fffff) & 0x7f800000;
    const float64 scale = (float64)exp_bits;
    const float64 inv_scale = (float64)((int64)0x7f000000 - exp_bits);
    return fp4fq_round_e2m1_rne(x * inv_scale) * scale;
  }
  // Mode 1: per-16 E4M3FN scale clamped to [2^-9, 448].
  const float64 amax = fp4fq_reduce16_max(ax, mx1, mx2, mx4);
  const float64 raw = v_f32_min_b(v_f32_max_b(amax * (1.0f / 6.0f), 0x1p-9f), 448.0f);
  const float64 scale = tpc_round_f32_to_e4m3(raw, 448.0f);
  const float64 r = tpc_rcp_nonneg_f32(scale);
  const float64 inv_scale = v_f32_mac_b(v_f32_mac_b(-scale, r, 1.0f, 0), r, r, 0);
  const float64 q = x * inv_scale;
  const float64 rem = v_f32_mac_b(-q, scale, x, 0);
  const float64 scaled = v_f32_mac_b(rem, inv_scale, q, 0);
  return fp4fq_round_e2m1_rne(scaled) * scale;
}

void main(tensor src, tensor dst, int num_elems, int scale_mode) {
  const uint64 lanes = read_lane_id_4b_b();
  const uint64 l8 = lanes & 7u;
  const uchar256 mx1 = (uchar256)((128u + (l8 ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (l8 ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (l8 ^ 4u)) * 0x01010101u);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
#if DATA_BF16
  const int num_chunks = (num_elems + 127) >> 7;
  const int c_end = s_i32_min(end[0], num_chunks);
  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int5 pos = {ch << 7, 0, 0, 0, 0};
    const bfloat128 raw = v_bf16_ld_tnsr_b(pos, src);
    const float128 f = convert_bfloat128_to_float128(raw, SW_LINEAR);
    const float64 y0 = fp4fq_process_vec64(f.v1, scale_mode, mx1, mx2, mx4);
    const float64 y1 = fp4fq_process_vec64(f.v2, scale_mode, mx1, mx2, mx4);
    const bfloat128 out = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
    v_bf16_st_tnsr(pos, dst, out);
  }
#else
  const int num_chunks = (num_elems + 63) >> 6;
  const int c_end = s_i32_min(end[0], num_chunks);
  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int5 pos = {ch << 6, 0, 0, 0, 0};
    const float64 x = v_f32_ld_tnsr_b(pos, src);
    const float64 y = fp4fq_process_vec64(x, scale_mode, mx1, mx2, mx4);
    v_f32_st_tnsr(pos, dst, y);
  }
#endif
}
