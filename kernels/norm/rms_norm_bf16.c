// SPDX-License-Identifier: Apache-2.0
#include "norm_math.h"

// Pure-VPU BF16-output rsqrt (0 SFU LUTs -> specialFunctionUsed=0, full 64 KiB VLM).
static inline float64 fast_bf16_rsqrt(float64 value) {
  float64 r = tpc_rsqrt_f32_safe(value);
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

static inline void norm_store_128_pair(tensor norm_out, int row,
                                       bfloat128 xa, bfloat128 xb,
                                       float64 inva, float64 invb,
                                       float64 w0, float64 w1) {
  float128 fa = v_convert_bf16_to_f32_all_b(xa);
  float128 fb = v_convert_bf16_to_f32_all_b(xb);
  float64 a0 = fa.v1 * inva, b0 = fb.v1 * invb;
  float64 a1 = fa.v2 * inva, b1 = fb.v2 * invb;
  float128 oa = {a0 * w0, a1 * w1};
  float128 ob = {b0 * w0, b1 * w1};
  bfloat128 ba = convert_float128_to_bfloat128(oa, SW_RHNE);
  bfloat128 bb = convert_float128_to_bfloat128(ob, SW_RHNE);
  v_bf16_st_tnsr((int5){0, row, 0, 0, 0}, norm_out, ba);
  v_bf16_st_tnsr((int5){0, row + 1, 0, 0, 0}, norm_out, bb);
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
      norm_store_128_pair(norm_out, row, x0, x1, inv0, inv1, w0, w1);
      norm_store_128_pair(norm_out, row + 2, x2, x3, inv2, inv3, w0, w1);

      float64 inv4 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      float64 inv5 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
      float64 inv6 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
      float64 inv7 = v_f32_mov_dual_group_all_b(inv_hi, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
      norm_store_128_pair(norm_out, row + 4, x4, x5, inv4, inv5, w0, w1);
      norm_store_128_pair(norm_out, row + 6, x6, x7, inv6, inv7, w0, w1);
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

  if (r_begin >= r_end) return;

  // 48 KiB VLM (0 SFUs -> 64 KiB VLM):
  //   saved[64]      = 16 KiB BF16 row cache (eliminates 2nd HBM read of x)
  //   weight_vlm[64] = 32 KiB FP32 preloaded (gamma + weight_offset), hoisted once per core!
  bfloat128 saved[64];
  float128 weight_vlm[64];
  const float inv_w = 1.0f / (float)width;

  if ((width & 127) == 0 && width <= 8192) {
    for (int k = 0; k < width; k += 128) {
      float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, gamma));
      weight_vlm[k >> 7] = (float128){w.v1 + weight_offset, w.v2 + weight_offset};
    }
    const int w512 = width & ~511;
    for (int row = r_begin; row < r_end; ++row) {
      float128 ss0 = {0, 0}, ss1 = {0, 0}, ss2 = {0, 0}, ss3 = {0, 0};
      int k = 0;
      #pragma clang loop unroll(disable)
      for (; k < w512; k += 512) {
        int idx = k >> 7;
        bfloat128 v0 = v_bf16_ld_tnsr_b((int5){k,       row, 0, 0, 0}, x);
        bfloat128 v1 = v_bf16_ld_tnsr_b((int5){k + 128, row, 0, 0, 0}, x);
        bfloat128 v2 = v_bf16_ld_tnsr_b((int5){k + 256, row, 0, 0, 0}, x);
        bfloat128 v3 = v_bf16_ld_tnsr_b((int5){k + 384, row, 0, 0, 0}, x);
        saved[idx]     = v0;
        saved[idx + 1] = v1;
        saved[idx + 2] = v2;
        saved[idx + 3] = v3;
        ss0 = v_bf16_mac_acc32_b(v0, v0, ss0);
        ss1 = v_bf16_mac_acc32_b(v1, v1, ss1);
        ss2 = v_bf16_mac_acc32_b(v2, v2, ss2);
        ss3 = v_bf16_mac_acc32_b(v3, v3, ss3);
      }
      for (; k < width; k += 128) {
        bfloat128 v0 = v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, x);
        saved[k >> 7] = v0;
        ss0 = v_bf16_mac_acc32_b(v0, v0, ss0);
      }
      float64 sum = norm_sum_squares((float128){(ss0.v1 + ss1.v1) + (ss2.v1 + ss3.v1),
                                                (ss0.v2 + ss1.v2) + (ss2.v2 + ss3.v2)});
      float64 inverse = norm_refined_rsqrt(sum * inv_w + epsilon);
      k = 0;
      #pragma clang loop unroll(disable)
      for (; k < w512; k += 512) {
        int idx = k >> 7;
        float128 v0 = v_convert_bf16_to_f32_all_b(saved[idx]);
        float128 v1 = v_convert_bf16_to_f32_all_b(saved[idx + 1]);
        float128 w0 = weight_vlm[idx];
        float128 w1 = weight_vlm[idx + 1];
        float128 n0 = {(v0.v1 * inverse) * w0.v1, (v0.v2 * inverse) * w0.v2};
        float128 n1 = {(v1.v1 * inverse) * w1.v1, (v1.v2 * inverse) * w1.v2};
        v_bf16_st_tnsr((int5){k,       row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(n0, SW_RHNE));
        v_bf16_st_tnsr((int5){k + 128, row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(n1, SW_RHNE));
        float128 v2 = v_convert_bf16_to_f32_all_b(saved[idx + 2]);
        float128 v3 = v_convert_bf16_to_f32_all_b(saved[idx + 3]);
        float128 w2 = weight_vlm[idx + 2];
        float128 w3 = weight_vlm[idx + 3];
        float128 n2 = {(v2.v1 * inverse) * w2.v1, (v2.v2 * inverse) * w2.v2};
        float128 n3 = {(v3.v1 * inverse) * w3.v1, (v3.v2 * inverse) * w3.v2};
        v_bf16_st_tnsr((int5){k + 256, row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(n2, SW_RHNE));
        v_bf16_st_tnsr((int5){k + 384, row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(n3, SW_RHNE));
      }
      for (; k < width; k += 128) {
        int idx = k >> 7;
        float128 v0 = v_convert_bf16_to_f32_all_b(saved[idx]);
        float128 w0 = weight_vlm[idx];
        float128 n0 = {(v0.v1 * inverse) * w0.v1, (v0.v2 * inverse) * w0.v2};
        v_bf16_st_tnsr((int5){k, row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(n0, SW_RHNE));
      }
    }
    return;
  }
  for (int k = 0; k < width; k += 128) {
    int count = s_i32_min(width - k, 128) - 1;
    float128 w = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_partial_b((int5){k, 0, 0, 0, 0}, gamma, (char)count, 0));
    weight_vlm[k >> 7] = (float128){w.v1 + weight_offset, w.v2 + weight_offset};
  }
  for (int row = r_begin; row < r_end; ++row) {
    float128 ss = {0, 0};
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0};
      int count = s_i32_min(width - k, 128) - 1;
      bfloat128 value = v_bf16_ld_tnsr_partial_b(pos, x, (char)count, 0);
      saved[k >> 7] = value;
      ss = v_bf16_mac_acc32_b(value, value, ss);
    }
    float64 sum = norm_sum_squares(ss);
    float64 inverse = norm_refined_rsqrt(sum * inv_w + epsilon);
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0};
      int count = s_i32_min(width - k, 128) - 1;
      float128 value = v_convert_bf16_to_f32_all_b(saved[k >> 7]);
      float128 weight = weight_vlm[k >> 7];
      float128 normalized = {
          (value.v1 * inverse) * weight.v1,
          (value.v2 * inverse) * weight.v2,
      };
      v_bf16_st_tnsr_partial(pos, norm_out, convert_float128_to_bfloat128(normalized, SW_RHNE), (char)count, 0);
    }
  }
}
