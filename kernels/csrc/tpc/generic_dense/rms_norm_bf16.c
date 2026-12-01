// SPDX-License-Identifier: Apache-2.0
#include "norm_math.h"

// BF16-output rsqrt: Gaudi2 v_rsqrt_f32 already provides ~22-23 bit FP32 accuracy
// (far beyond BF16's 7-bit mantissa) while avoiding the serial 5-op NR tail.
static inline float64 fast_bf16_rsqrt(float64 value) {
  float64 r = v_rsqrt_f32(value);
  return v_f32_sel_eq_f32_b(value, (float64)((uint64)0x7f800000), 0.f, r);
}

// Reduce 4 rows from 64 lanes down to full 64-lane sums replicated across all 16 lanes of each DG.
static inline float64 pack4_reduce(float64 s0, float64 s1, float64 s2, float64 s3,
                                   uchar256 m4, uchar256 m2, uchar256 m1) {
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);

  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);

  float64 p = s0;
  p = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p);
  p = v_f32_mov_dual_group_all_b(s2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p);
  p = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p);

  p = p + v_f32_mov_group_b(p, 0xffffffff,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  p = p + v_f32_shuffle_b(p, m4, 0, 0);
  p = p + v_f32_shuffle_b(p, m2, 0, 0);
  p = p + v_f32_shuffle_b(p, m1, 0, 0);
  return p;
}

// Interleaved 8-row reduction: packs rows 0..3 into group 0 and rows 4..7 into group 1 of one float64.
static inline float64 pack8_reduce(float64 s0, float64 s1, float64 s2, float64 s3,
                                   float64 s4, float64 s5, float64 s6, float64 s7,
                                   uchar256 m4, uchar256 m2, uchar256 m1) {
  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s4 = s4 + v_f32_mov_dual_group_all_b(s4, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s5 = s5 + v_f32_mov_dual_group_all_b(s5, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s6 = s6 + v_f32_mov_dual_group_all_b(s6, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s7 = s7 + v_f32_mov_dual_group_all_b(s7, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);

  s0 = s0 + v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s1 = s1 + v_f32_mov_dual_group_all_b(s1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s2 = s2 + v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s3 = s3 + v_f32_mov_dual_group_all_b(s3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s4 = s4 + v_f32_mov_dual_group_all_b(s4, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s5 = s5 + v_f32_mov_dual_group_all_b(s5, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s6 = s6 + v_f32_mov_dual_group_all_b(s6, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s7 = s7 + v_f32_mov_dual_group_all_b(s7, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);

  float64 p0 = s0, p1 = s4;
  p0 = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p0);
  p1 = v_f32_mov_dual_group_all_b(s5, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p1);
  p0 = v_f32_mov_dual_group_all_b(s2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p0);
  p1 = v_f32_mov_dual_group_all_b(s6, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p1);
  p0 = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p0);
  p1 = v_f32_mov_dual_group_all_b(s7, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p1);

  float64 g0 = v_f32_mov_group_b(p0, 0xffffffff,
                                 SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                     SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                 0);
  float64 g1 = v_f32_mov_group_b(p1, 0xffffffff,
                                 SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                     SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                 0);
  p0 = p0 + g0;
  p1 = p1 + g1;
  float64 t0 = v_f32_shuffle_b(p0, m4, 0, 0);
  float64 t1 = v_f32_shuffle_b(p1, m4, 0, 0);
  p0 = p0 + t0;
  p1 = p1 + t1;
  t0 = v_f32_shuffle_b(p0, m2, 0, 0);
  t1 = v_f32_shuffle_b(p1, m2, 0, 0);
  p0 = p0 + t0;
  p1 = p1 + t1;
  t0 = v_f32_shuffle_b(p0, m1, 0, 0);
  t1 = v_f32_shuffle_b(p1, m1, 0, 0);
  p0 = p0 + t0;
  p1 = p1 + t1;
  return v_f32_mov_group_b(p1, 0xffffffff,
                           SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                               SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                           p0);
}

static inline float64 pack4_reduce_rsqrt(float64 s0, float64 s1, float64 s2, float64 s3,
                                         float inv_w, float epsilon,
                                         uchar256 m4, uchar256 m2, uchar256 m1) {
  return fast_bf16_rsqrt(pack4_reduce(s0, s1, s2, s3, m4, m2, m1) * inv_w + epsilon);
}

static inline float64 reduce1_rsqrt(float64 s, float inv_w, float epsilon,
                                    uchar256 m4, uchar256 m2, uchar256 m1) {
  s = s + v_f32_mov_dual_group_all_b(s, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  s = s + v_f32_mov_dual_group_all_b(s, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s = s + v_f32_mov_group_b(s, 0xffffffff,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  s = s + v_f32_shuffle_b(s, m4, 0, 0);
  s = s + v_f32_shuffle_b(s, m2, 0, 0);
  s = s + v_f32_shuffle_b(s, m1, 0, 0);
  return fast_bf16_rsqrt(s * inv_w + epsilon);
}

static inline void norm_store_128(tensor norm_out, int row, bfloat128 x_raw,
                                  float64 inv, float64 w0, float64 w1) {
  float128 xf = v_convert_bf16_to_f32_all_b(x_raw);
  float128 out = {xf.v1 * inv * w0, xf.v2 * inv * w1};
  v_bf16_st_tnsr((int5){0, row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(out, SW_RHNE));
}

static inline void norm_store_64(tensor norm_out, int row, bfloat128 x_raw,
                                 float64 inv, float64 w0, float64 w1) {
  float128 xf = v_convert_bf16_to_f32_all_b(x_raw);
  float128 out = {xf.v1 * inv * w0, xf.v2 * inv * w1};
  v_bf16_st_tnsr_partial((int5){0, row, 0, 0, 0}, norm_out,
                         convert_float128_to_bfloat128(out, SW_RHNE), 63, 0);
}

void main(tensor x, tensor gamma, tensor norm_out, float epsilon, float weight_offset) {
  const int width = get_dim_size(x, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0];
  const int r_end = end[0];

  // Register-only 8-row batched fast path for width == 128 (QK-Norm, head_dim=128):
  // hoists gamma once outside the row loop, eliminates VLM saved[] traffic, and packs
  // 8 rows (one per 8-lane group) into a single SIMD v_rsqrt_f32 call.
  if (width == 128) {
    const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
    const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
    float128 wg = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gamma));
    const float64 w0 = wg.v1 + weight_offset;
    const float64 w1 = wg.v2 + weight_offset;

    int row = r_begin;
    const int r_end8 = r_begin + ((r_end - r_begin) & ~7);
    #pragma clang loop unroll(disable)
    for (; row < r_end8; row += 8) {
      bfloat128 x0 = v_bf16_ld_tnsr_b((int5){0, row, 0, 0, 0}, x);
      bfloat128 x1 = v_bf16_ld_tnsr_b((int5){0, row + 1, 0, 0, 0}, x);
      bfloat128 x2 = v_bf16_ld_tnsr_b((int5){0, row + 2, 0, 0, 0}, x);
      bfloat128 x3 = v_bf16_ld_tnsr_b((int5){0, row + 3, 0, 0, 0}, x);
      float128 ss0 = v_bf16_mac_acc32_b(x0, x0, (float128){0, 0});
      float128 ss1 = v_bf16_mac_acc32_b(x1, x1, (float128){0, 0});
      float128 ss2 = v_bf16_mac_acc32_b(x2, x2, (float128){0, 0});
      float128 ss3 = v_bf16_mac_acc32_b(x3, x3, (float128){0, 0});
      bfloat128 x4 = v_bf16_ld_tnsr_b((int5){0, row + 4, 0, 0, 0}, x);
      bfloat128 x5 = v_bf16_ld_tnsr_b((int5){0, row + 5, 0, 0, 0}, x);
      bfloat128 x6 = v_bf16_ld_tnsr_b((int5){0, row + 6, 0, 0, 0}, x);
      bfloat128 x7 = v_bf16_ld_tnsr_b((int5){0, row + 7, 0, 0, 0}, x);
      float128 ss4 = v_bf16_mac_acc32_b(x4, x4, (float128){0, 0});
      float128 ss5 = v_bf16_mac_acc32_b(x5, x5, (float128){0, 0});
      float128 ss6 = v_bf16_mac_acc32_b(x6, x6, (float128){0, 0});
      float128 ss7 = v_bf16_mac_acc32_b(x7, x7, (float128){0, 0});
      float64 q = pack8_reduce(ss0.v1 + ss0.v2, ss1.v1 + ss1.v2, ss2.v1 + ss2.v2, ss3.v1 + ss3.v2,
                               ss4.v1 + ss4.v2, ss5.v1 + ss5.v2, ss6.v1 + ss6.v2, ss7.v1 + ss7.v2,
                               m4, m2, m1);
      float64 inv_q = fast_bf16_rsqrt(q * (1.0f / 128.0f) + epsilon);
      float64 inv_lo = v_f32_mov_group_b(inv_q, 0xffffffff,
                                         SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                             SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                         inv_q);
      float64 inv_hi = v_f32_mov_group_b(inv_q, 0xffffffff,
                                         SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                             SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                         inv_q);

      float64 inv0 = v_f32_mov_dual_group_all_b(inv_lo, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      float64 inv1 = v_f32_mov_dual_group_all_b(inv_lo, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      float64 inv2 = v_f32_mov_dual_group_all_b(inv_lo, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      float64 inv3 = v_f32_mov_dual_group_all_b(inv_lo, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      norm_store_128(norm_out, row, x0, inv0, w0, w1);
      norm_store_128(norm_out, row + 1, x1, inv1, w0, w1);
      norm_store_128(norm_out, row + 2, x2, inv2, w0, w1);
      norm_store_128(norm_out, row + 3, x3, inv3, w0, w1);

      float64 inv4 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      float64 inv5 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      float64 inv6 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      float64 inv7 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      norm_store_128(norm_out, row + 4, x4, inv4, w0, w1);
      norm_store_128(norm_out, row + 5, x5, inv5, w0, w1);
      norm_store_128(norm_out, row + 6, x6, inv6, w0, w1);
      norm_store_128(norm_out, row + 7, x7, inv7, w0, w1);
    }
    for (; row < r_end; ++row) {
      bfloat128 x0 = v_bf16_ld_tnsr_b((int5){0, row, 0, 0, 0}, x);
      float128 ss0 = v_bf16_mac_acc32_b(x0, x0, (float128){0, 0});
      float64 inv0 = reduce1_rsqrt(ss0.v1 + ss0.v2, 1.0f / 128.0f, epsilon, m4, m2, m1);
      norm_store_128(norm_out, row, x0, inv0, w0, w1);
    }
    return;
  }

  // Register-only 4-row batched fast path for width == 64 (QK-Norm, head_dim=64).
  if (width == 64) {
    const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
    const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
    float128 wg = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, gamma, 63, 0));
    const float64 w0 = wg.v1 + weight_offset;
    const float64 w1 = wg.v2 + weight_offset;

    int row = r_begin;
    const int r_end4 = r_begin + ((r_end - r_begin) & ~3);
    #pragma clang loop unroll(disable)
    for (; row < r_end4; row += 4) {
      bfloat128 x0 = v_bf16_ld_tnsr_partial_b((int5){0, row, 0, 0, 0}, x, 63, 0);
      bfloat128 x1 = v_bf16_ld_tnsr_partial_b((int5){0, row + 1, 0, 0, 0}, x, 63, 0);
      bfloat128 x2 = v_bf16_ld_tnsr_partial_b((int5){0, row + 2, 0, 0, 0}, x, 63, 0);
      bfloat128 x3 = v_bf16_ld_tnsr_partial_b((int5){0, row + 3, 0, 0, 0}, x, 63, 0);
      float128 ss0 = v_bf16_mac_acc32_b(x0, x0, (float128){0, 0});
      float128 ss1 = v_bf16_mac_acc32_b(x1, x1, (float128){0, 0});
      float128 ss2 = v_bf16_mac_acc32_b(x2, x2, (float128){0, 0});
      float128 ss3 = v_bf16_mac_acc32_b(x3, x3, (float128){0, 0});
      float64 inv_p = pack4_reduce_rsqrt(ss0.v1 + ss0.v2, ss1.v1 + ss1.v2,
                                         ss2.v1 + ss2.v2, ss3.v1 + ss3.v2,
                                         1.0f / 64.0f, epsilon, m4, m2, m1);
      float64 inv0 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      float64 inv1 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      float64 inv2 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      float64 inv3 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      norm_store_64(norm_out, row, x0, inv0, w0, w1);
      norm_store_64(norm_out, row + 1, x1, inv1, w0, w1);
      norm_store_64(norm_out, row + 2, x2, inv2, w0, w1);
      norm_store_64(norm_out, row + 3, x3, inv3, w0, w1);
    }
    for (; row < r_end; ++row) {
      bfloat128 x0 = v_bf16_ld_tnsr_partial_b((int5){0, row, 0, 0, 0}, x, 63, 0);
      float128 ss0 = v_bf16_mac_acc32_b(x0, x0, (float128){0, 0});
      float64 inv0 = reduce1_rsqrt(ss0.v1 + ss0.v2, 1.0f / 64.0f, epsilon, m4, m2, m1);
      norm_store_64(norm_out, row, x0, inv0, w0, w1);
    }
    return;
  }

  // Register-only 4-row batched fast path for width == 256 (head_dim=256 QK-Norm).
  if (width == 256) {
    const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
    const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
    float128 wg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gamma));
    float128 wg1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, gamma));
    const float64 w0 = wg0.v1 + weight_offset;
    const float64 w1 = wg0.v2 + weight_offset;
    const float64 w2 = wg1.v1 + weight_offset;
    const float64 w3 = wg1.v2 + weight_offset;

    int row = r_begin;
    const int r_end4 = r_begin + ((r_end - r_begin) & ~3);
    #pragma clang loop unroll(disable)
    for (; row < r_end4; row += 4) {
      bfloat128 x0a = v_bf16_ld_tnsr_b((int5){0, row, 0, 0, 0}, x);
      bfloat128 x0b = v_bf16_ld_tnsr_b((int5){128, row, 0, 0, 0}, x);
      bfloat128 x1a = v_bf16_ld_tnsr_b((int5){0, row + 1, 0, 0, 0}, x);
      bfloat128 x1b = v_bf16_ld_tnsr_b((int5){128, row + 1, 0, 0, 0}, x);
      bfloat128 x2a = v_bf16_ld_tnsr_b((int5){0, row + 2, 0, 0, 0}, x);
      bfloat128 x2b = v_bf16_ld_tnsr_b((int5){128, row + 2, 0, 0, 0}, x);
      bfloat128 x3a = v_bf16_ld_tnsr_b((int5){0, row + 3, 0, 0, 0}, x);
      bfloat128 x3b = v_bf16_ld_tnsr_b((int5){128, row + 3, 0, 0, 0}, x);
      float128 ss0 = v_bf16_mac_acc32_b(x0b, x0b, v_bf16_mac_acc32_b(x0a, x0a, (float128){0, 0}));
      float128 ss1 = v_bf16_mac_acc32_b(x1b, x1b, v_bf16_mac_acc32_b(x1a, x1a, (float128){0, 0}));
      float128 ss2 = v_bf16_mac_acc32_b(x2b, x2b, v_bf16_mac_acc32_b(x2a, x2a, (float128){0, 0}));
      float128 ss3 = v_bf16_mac_acc32_b(x3b, x3b, v_bf16_mac_acc32_b(x3a, x3a, (float128){0, 0}));
      float64 inv_p = pack4_reduce_rsqrt(ss0.v1 + ss0.v2, ss1.v1 + ss1.v2,
                                         ss2.v1 + ss2.v2, ss3.v1 + ss3.v2,
                                         1.0f / 256.0f, epsilon, m4, m2, m1);
      float64 inv0 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      float64 inv1 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      float64 inv2 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      float64 inv3 = v_f32_mov_dual_group_all_b(inv_p, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      float128 f0a = v_convert_bf16_to_f32_all_b(x0a), f0b = v_convert_bf16_to_f32_all_b(x0b);
      v_bf16_st_tnsr((int5){0, row, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f0a.v1 * inv0 * w0, f0a.v2 * inv0 * w1}, SW_RHNE));
      v_bf16_st_tnsr((int5){128, row, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f0b.v1 * inv0 * w2, f0b.v2 * inv0 * w3}, SW_RHNE));
      float128 f1a = v_convert_bf16_to_f32_all_b(x1a), f1b = v_convert_bf16_to_f32_all_b(x1b);
      v_bf16_st_tnsr((int5){0, row + 1, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f1a.v1 * inv1 * w0, f1a.v2 * inv1 * w1}, SW_RHNE));
      v_bf16_st_tnsr((int5){128, row + 1, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f1b.v1 * inv1 * w2, f1b.v2 * inv1 * w3}, SW_RHNE));
      float128 f2a = v_convert_bf16_to_f32_all_b(x2a), f2b = v_convert_bf16_to_f32_all_b(x2b);
      v_bf16_st_tnsr((int5){0, row + 2, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f2a.v1 * inv2 * w0, f2a.v2 * inv2 * w1}, SW_RHNE));
      v_bf16_st_tnsr((int5){128, row + 2, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f2b.v1 * inv2 * w2, f2b.v2 * inv2 * w3}, SW_RHNE));
      float128 f3a = v_convert_bf16_to_f32_all_b(x3a), f3b = v_convert_bf16_to_f32_all_b(x3b);
      v_bf16_st_tnsr((int5){0, row + 3, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f3a.v1 * inv3 * w0, f3a.v2 * inv3 * w1}, SW_RHNE));
      v_bf16_st_tnsr((int5){128, row + 3, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f3b.v1 * inv3 * w2, f3b.v2 * inv3 * w3}, SW_RHNE));
    }
    for (; row < r_end; ++row) {
      bfloat128 x0a = v_bf16_ld_tnsr_b((int5){0, row, 0, 0, 0}, x);
      bfloat128 x0b = v_bf16_ld_tnsr_b((int5){128, row, 0, 0, 0}, x);
      float128 ss0 = v_bf16_mac_acc32_b(x0b, x0b, v_bf16_mac_acc32_b(x0a, x0a, (float128){0, 0}));
      float64 inv0 = reduce1_rsqrt(ss0.v1 + ss0.v2, 1.0f / 256.0f, epsilon, m4, m2, m1);
      float128 f0a = v_convert_bf16_to_f32_all_b(x0a), f0b = v_convert_bf16_to_f32_all_b(x0b);
      v_bf16_st_tnsr((int5){0, row, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f0a.v1 * inv0 * w0, f0a.v2 * inv0 * w1}, SW_RHNE));
      v_bf16_st_tnsr((int5){128, row, 0, 0, 0}, norm_out,
                     convert_float128_to_bfloat128((float128){f0b.v1 * inv0 * w2, f0b.v2 * inv0 * w3}, SW_RHNE));
    }
    return;
  }

  bfloat128 saved[64];
  if ((width & 127) == 0 && width <= 8192) {
    for (int row = r_begin; row < r_end; ++row) {
      float128 ss = {0, 0};
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        int5 pos = {k, row, 0, 0, 0};
        bfloat128 value = v_bf16_ld_tnsr_b(pos, x);
        saved[k >> 7] = value;
        ss = v_bf16_mac_acc32_b(value, value, ss);
      }
      float64 sum = norm_sum_squares(ss);
      float64 inverse = norm_refined_rsqrt(sum * (1.0f / (float)width) + epsilon);
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        int5 pos = {k, row, 0, 0, 0}, g = {k, 0, 0, 0, 0};
        float128 value = v_convert_bf16_to_f32_all_b(saved[k >> 7]);
        float128 weight = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(g, gamma));
        float128 normalized = {
            value.v1 * inverse * (weight.v1 + weight_offset),
            value.v2 * inverse * (weight.v2 + weight_offset),
        };
        v_bf16_st_tnsr(pos, norm_out, convert_float128_to_bfloat128(normalized, SW_RHNE));
      }
    }
    return;
  }
  for (int row = r_begin; row < r_end; ++row) {
    float128 ss = {0, 0};
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0};
      int count = s_i32_min(width - k, 128) - 1;
      bfloat128 value = v_bf16_ld_tnsr_partial_b(pos, x, (char)count, 0);
      saved[k / 128] = value;
      ss = v_bf16_mac_acc32_b(value, value, ss);
    }
    float64 sum = norm_sum_squares(ss);
    float64 inverse = norm_refined_rsqrt(sum * (1.0f / (float)width) + epsilon);
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0}, g = {k, 0, 0, 0, 0};
      int count = s_i32_min(width - k, 128) - 1;
      float128 value = v_convert_bf16_to_f32_all_b(saved[k / 128]);
      float128 weight = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(g, gamma, (char)count, 0));
      float128 normalized = {
          value.v1 * inverse * (weight.v1 + weight_offset),
          value.v2 * inverse * (weight.v2 + weight_offset),
      };
      v_bf16_st_tnsr_partial(pos, norm_out, convert_float128_to_bfloat128(normalized, SW_RHNE), (char)count, 0);
    }
  }
}
