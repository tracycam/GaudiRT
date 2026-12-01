// SPDX-License-Identifier: Apache-2.0
// Hardware LUT_256 + v_bf16_mac_acc32_b MXFP4 projection & dequant primitives
// for canonical {N, K/2, E} weights and {N, K/32, E} E8M0 scales.
//
// Weight contract:
//   w        u8   {N, K/2, E}   byte at (n, kp, e): low nibble -> k=2*kp, high -> k=2*kp+1
//   w_scale  u8   {N, K/32, E}  exact E8M0 exponent in [0, 254] (0 -> 2^-127)
//   lut      bf16 {512}         lut[2*b] = E2M1[b & 15], lut[2*b+1] = E2M1[b >> 4]
//   x        bf16 {K, rows}     BF16 activation rows
//
// Uses plain 256-byte v_u8_ld_tnsr_b + convert_uchar256_to_ushort256(..., SW_LINEAR)
// (full cache-line loads, immune to SW_UNPCK_8_TO_16 u8/fp8 divergence P-RT-194),
// pipelined v_bf16_ld_g activation broadcast loads (P-TPC-20), 1-cycle v_bf16_lookup_2c,
// and 128-lane v_bf16_mac_acc32_b with exact E8M0 FP32 scaling once per 32-K group.
#ifndef GAUDI_KERNELS_TPC_MXFP4_LUT_H_
#define GAUDI_KERNELS_TPC_MXFP4_LUT_H_

#include "../common/tpc_math_safe.h"

typedef struct {
  float128 v0, v1;
} tpc_mxfp4_256_t;

typedef struct {
  float128 g0, g1, u0, u1;
} tpc_mxfp4_2x256_t;

typedef struct {
  float128 t0_0, t0_1;
  float128 t1_0, t1_1;
} tpc_mxfp4_256x2_t;

typedef struct {
  float128 t0_0, t0_1;
  float128 t1_0, t1_1;
  float128 t2_0, t2_1;
  float128 t3_0, t3_1;
} tpc_mxfp4_256x4_t;

static inline float64 tpc_mxfp4_e8m0_f32(uint64 u) {
  float64 nan_f = (float64)(uint64)0x7fc00000u;
  float64 norm = (float64)(u << 23);
  float64 hi = v_f32_sel_grt_u32_b(u, 254u, nan_f, norm);
  return v_f32_sel_eq_u32_b(u, 0u, 5.877471754e-39f, hi);
}

static inline bfloat128 tpc_mxfp4_e8m0_bf16(ushort128 u) {
  ushort128 hi = v_u16_sel_grt_u16_b(u, (ushort128)254, (ushort128)0x7fc0, u << 7);
  ushort128 bits = v_u16_sel_eq_u16_b(u, (ushort128)0, (ushort128)0x0040, hi);
  return (bfloat128)bits;
}

// Compute 2^(s - ce) as exact finite BF16 power-of-2 for FP8 (E4M3, bias 7, max 240.0)
// dequantization. Clamps diff = s - ce + 127 to [0, 138] so extreme negative offsets
// flush cleanly to 0.0 and extreme positive offsets stay finite (2^11 = 2048.0),
// ensuring 0.0 * sc == 0.0 (never NaN) while nonzero E2M1 values saturate to +-240.0
// under SW_CLIP_FP.
static inline bfloat128 tpc_mxfp4_rel_exp_bf16(ushort128 s, ushort128 ce) {
  short128 d = (short128)s - (short128)ce + (short128)127;
  d = v_i16_max_b(d, (short128)0);
  d = v_i16_min_b(d, (short128)138);
  return (bfloat128)((ushort128)d << 7);
}

// Restore linear [0..63, 64..127] order from v_bf16_mac_acc32_b's even/odd
// dual-group accumulator layout (invoked once after the full K reduction).
static inline float128 tpc_mxfp4_linear_acc(float128 x) {
  uint64 lanes = read_lane_id_4b_b();
  uchar256 directions =
      (uchar256)((128 + ((lanes & 15) >> 1) + ((lanes & 16) << 1)) * 0x01010101);
  bool64 odd = v_u32_cmp_eq_b(lanes & 1, 1);
  float128 y;
  float64 a = v_f32_mov_dual_group_all_b(x.v1, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
  float64 b = v_f32_mov_dual_group_all_b(x.v2, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
  y.v1 = v_f32_shuffle_b(a, directions, 0, 0);
  y.v1 = v_f32_shuffle_vb(b, directions, 0, y.v1, odd);
  a = v_f32_mov_dual_group_all_b(x.v1, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
  b = v_f32_mov_dual_group_all_b(x.v2, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
  y.v2 = v_f32_shuffle_b(a, directions, 0, 0);
  y.v2 = v_f32_shuffle_vb(b, directions, 0, y.v2, odd);
  return y;
}

// Fused 2 x 256-column projection sharing activation loads (cnt == 1, full 256B loads).
// 2-stage software pipeline across j=0..13 (with peeled j=14,15) overlaps weight loads,
// u8->u16 converts, all 4 LUT lookups, and activation loads with the 8 BF16 MACs (0 spills).
static inline tpc_mxfp4_2x256_t tpc_mxfp4_proj2x256_cnt1(
    tensor x_bf16, tensor w, tensor w_scale,
    int le, int n0, int n1, int K, int r0) {
  const int k_groups = K >> 5;
  float128 ag0 = {0}, ag1 = {0}, au0 = {0}, au1 = {0};
  int5 wg = {n0, 0, le, 0, 0}, wu = {n1, 0, le, 0, 0};
  int5 sg_c = {n0, 0, le, 0, 0}, su_c = {n1, 0, le, 0, 0};
  int5 x0e = {0, r0, 0, 0, 0}, x0o = {1, r0, 0, 0, 0};
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 pg0 = {0}, pg1 = {0}, pu0 = {0}, pu1 = {0};
    uchar256 wg0 = v_u8_ld_tnsr_b(wg, w); wg[1] += 1;
    uchar256 wu0 = v_u8_ld_tnsr_b(wu, w); wu[1] += 1;
    uchar256 wg1 = v_u8_ld_tnsr_b(wg, w); wg[1] += 1;
    uchar256 wu1 = v_u8_ld_tnsr_b(wu, w); wu[1] += 1;
    ushort256 ig0 = convert_uchar256_to_ushort256(wg0, SW_LINEAR);
    ushort256 iu0 = convert_uchar256_to_ushort256(wu0, SW_LINEAR);
    ushort256 ig_next = convert_uchar256_to_ushort256(wg1, SW_LINEAR);
    ushort256 iu_next = convert_uchar256_to_ushort256(wu1, SW_LINEAR);
    bfloat256 qg0 = v_bf16_lookup_2c(ig0.v1, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat256 qg1 = v_bf16_lookup_2c(ig0.v2, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat256 qu0 = v_bf16_lookup_2c(iu0.v1, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat256 qu1 = v_bf16_lookup_2c(iu0.v2, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat128 xe = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
    bfloat128 xo = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 14; ++j) {
      uchar256 wg_next = v_u8_ld_tnsr_b(wg, w); wg[1] += 1;
      uchar256 wu_next = v_u8_ld_tnsr_b(wu, w); wu[1] += 1;
      bfloat128 xe_next = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      bfloat128 xo_next = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      pg0 = v_bf16_mac_acc32_b(qg0.v1, xe, pg0);
      pg0 = v_bf16_mac_acc32_b(qg0.v2, xo, pg0);
      qg0 = v_bf16_lookup_2c(ig_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      pg1 = v_bf16_mac_acc32_b(qg1.v1, xe, pg1);
      pg1 = v_bf16_mac_acc32_b(qg1.v2, xo, pg1);
      qg1 = v_bf16_lookup_2c(ig_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      pu0 = v_bf16_mac_acc32_b(qu0.v1, xe, pu0);
      pu0 = v_bf16_mac_acc32_b(qu0.v2, xo, pu0);
      qu0 = v_bf16_lookup_2c(iu_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      pu1 = v_bf16_mac_acc32_b(qu1.v1, xe, pu1);
      pu1 = v_bf16_mac_acc32_b(qu1.v2, xo, pu1);
      qu1 = v_bf16_lookup_2c(iu_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      ig_next = convert_uchar256_to_ushort256(wg_next, SW_LINEAR);
      iu_next = convert_uchar256_to_ushort256(wu_next, SW_LINEAR);
      xe = xe_next;
      xo = xo_next;
    }
    {
      bfloat128 xe_next = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      bfloat128 xo_next = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      pg0 = v_bf16_mac_acc32_b(qg0.v1, xe, pg0);
      pg0 = v_bf16_mac_acc32_b(qg0.v2, xo, pg0);
      qg0 = v_bf16_lookup_2c(ig_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      pg1 = v_bf16_mac_acc32_b(qg1.v1, xe, pg1);
      pg1 = v_bf16_mac_acc32_b(qg1.v2, xo, pg1);
      qg1 = v_bf16_lookup_2c(ig_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      pu0 = v_bf16_mac_acc32_b(qu0.v1, xe, pu0);
      pu0 = v_bf16_mac_acc32_b(qu0.v2, xo, pu0);
      qu0 = v_bf16_lookup_2c(iu_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      pu1 = v_bf16_mac_acc32_b(qu1.v1, xe, pu1);
      pu1 = v_bf16_mac_acc32_b(qu1.v2, xo, pu1);
      qu1 = v_bf16_lookup_2c(iu_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      pg0 = v_bf16_mac_acc32_b(qg0.v1, xe_next, pg0);
      pg0 = v_bf16_mac_acc32_b(qg0.v2, xo_next, pg0);
      pg1 = v_bf16_mac_acc32_b(qg1.v1, xe_next, pg1);
      pg1 = v_bf16_mac_acc32_b(qg1.v2, xo_next, pg1);
      pu0 = v_bf16_mac_acc32_b(qu0.v1, xe_next, pu0);
      pu0 = v_bf16_mac_acc32_b(qu0.v2, xo_next, pu0);
      pu1 = v_bf16_mac_acc32_b(qu1.v1, xe_next, pu1);
      pu1 = v_bf16_mac_acc32_b(qu1.v2, xo_next, pu1);
    }
    ushort256 sg = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(sg_c, w_scale), SW_LINEAR);
    ushort256 su = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(su_c, w_scale), SW_LINEAR);
    sg_c[1] += 1;
    su_c[1] += 1;
    uint128 ug0 = v_convert_u16_to_u32_all_b(sg.v1);
    uint128 ug1 = v_convert_u16_to_u32_all_b(sg.v2);
    uint128 uu0 = v_convert_u16_to_u32_all_b(su.v1);
    uint128 uu1 = v_convert_u16_to_u32_all_b(su.v2);
    ag0.v1 = v_f32_mac_b(pg0.v1, tpc_mxfp4_e8m0_f32(ug0.v1), ag0.v1);
    ag0.v2 = v_f32_mac_b(pg0.v2, tpc_mxfp4_e8m0_f32(ug0.v2), ag0.v2);
    ag1.v1 = v_f32_mac_b(pg1.v1, tpc_mxfp4_e8m0_f32(ug1.v1), ag1.v1);
    ag1.v2 = v_f32_mac_b(pg1.v2, tpc_mxfp4_e8m0_f32(ug1.v2), ag1.v2);
    au0.v1 = v_f32_mac_b(pu0.v1, tpc_mxfp4_e8m0_f32(uu0.v1), au0.v1);
    au0.v2 = v_f32_mac_b(pu0.v2, tpc_mxfp4_e8m0_f32(uu0.v2), au0.v2);
    au1.v1 = v_f32_mac_b(pu1.v1, tpc_mxfp4_e8m0_f32(uu1.v1), au1.v1);
    au1.v2 = v_f32_mac_b(pu1.v2, tpc_mxfp4_e8m0_f32(uu1.v2), au1.v2);
  }
  tpc_mxfp4_2x256_t out;
  out.g0 = tpc_mxfp4_linear_acc(ag0);
  out.g1 = tpc_mxfp4_linear_acc(ag1);
  out.u0 = tpc_mxfp4_linear_acc(au0);
  out.u1 = tpc_mxfp4_linear_acc(au1);
  return out;
}

// Single 256-column projection (cnt == 1, full 256B loads, zero spills).
// 2-stage software pipeline across j=0..13 (with peeled j=14,15) hides ld_tnsr,
// convert.u8, and lookup_2c latency across the 4 BF16 MACs.
static inline tpc_mxfp4_256_t tpc_mxfp4_proj1x256_cnt1(
    tensor x_bf16, tensor w, tensor w_scale,
    int le, int n0, int K, int r0) {
  const int k_groups = K >> 5;
  float128 a0 = {0}, a1 = {0};
  int5 wp = {n0, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0};
  int5 x0e = {0, r0, 0, 0, 0}, x0o = {1, r0, 0, 0, 0};
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 p0 = {0}, p1 = {0};
    uchar256 w0 = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    uchar256 w1 = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    ushort256 idx0 = convert_uchar256_to_ushort256(w0, SW_LINEAR);
    ushort256 idx_next = convert_uchar256_to_ushort256(w1, SW_LINEAR);
    bfloat256 q0 = v_bf16_lookup_2c(idx0.v1, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat256 q1 = v_bf16_lookup_2c(idx0.v2, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat128 xe = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
    bfloat128 xo = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
    #pragma clang loop unroll_count(2)
    for (int j = 0; j < 14; ++j) {
      uchar256 w_next = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
      bfloat128 xe_next = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      bfloat128 xo_next = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      p0 = v_bf16_mac_acc32_b(q0.v1, xe, p0);
      p0 = v_bf16_mac_acc32_b(q0.v2, xo, p0);
      q0 = v_bf16_lookup_2c(idx_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      p1 = v_bf16_mac_acc32_b(q1.v1, xe, p1);
      p1 = v_bf16_mac_acc32_b(q1.v2, xo, p1);
      q1 = v_bf16_lookup_2c(idx_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      idx_next = convert_uchar256_to_ushort256(w_next, SW_LINEAR);
      xe = xe_next;
      xo = xo_next;
    }
    {
      bfloat128 xe_next = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      bfloat128 xo_next = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      p0 = v_bf16_mac_acc32_b(q0.v1, xe, p0);
      p0 = v_bf16_mac_acc32_b(q0.v2, xo, p0);
      q0 = v_bf16_lookup_2c(idx_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      p1 = v_bf16_mac_acc32_b(q1.v1, xe, p1);
      p1 = v_bf16_mac_acc32_b(q1.v2, xo, p1);
      q1 = v_bf16_lookup_2c(idx_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      p0 = v_bf16_mac_acc32_b(q0.v1, xe_next, p0);
      p0 = v_bf16_mac_acc32_b(q0.v2, xo_next, p0);
      p1 = v_bf16_mac_acc32_b(q1.v1, xe_next, p1);
      p1 = v_bf16_mac_acc32_b(q1.v2, xo_next, p1);
    }
    ushort256 s16 = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(sp, w_scale), SW_LINEAR);
    sp[1] += 1;
    uint128 su0 = v_convert_u16_to_u32_all_b(s16.v1);
    uint128 su1 = v_convert_u16_to_u32_all_b(s16.v2);
    a0.v1 = v_f32_mac_b(p0.v1, tpc_mxfp4_e8m0_f32(su0.v1), a0.v1);
    a0.v2 = v_f32_mac_b(p0.v2, tpc_mxfp4_e8m0_f32(su0.v2), a0.v2);
    a1.v1 = v_f32_mac_b(p1.v1, tpc_mxfp4_e8m0_f32(su1.v1), a1.v1);
    a1.v2 = v_f32_mac_b(p1.v2, tpc_mxfp4_e8m0_f32(su1.v2), a1.v2);
  }
  tpc_mxfp4_256_t out;
  out.v0 = tpc_mxfp4_linear_acc(a0);
  out.v1 = tpc_mxfp4_linear_acc(a1);
  return out;
}

// Single 256-column projection for 2 tokens sharing one 256B weight load (zero spills).
// 2-stage software pipeline across j=0..13 (with peeled j=14,15) overlapping next weight
// load, convert.u8, LUT lookups, and activation loads with the 8 BF16 MACs.
static inline tpc_mxfp4_256x2_t tpc_mxfp4_proj1x256_cnt2(
    tensor x_bf16, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1) {
  const int k_groups = K >> 5;
  float128 a0_0 = {0}, a1_0 = {0}, a0_1 = {0}, a1_1 = {0};
  int5 wp = {n0, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0};
  int5 x0e = {0, r0, 0, 0, 0}, x0o = {1, r0, 0, 0, 0};
  int5 x1e = {0, r1, 0, 0, 0}, x1o = {1, r1, 0, 0, 0};
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 p0_0 = {0}, p1_0 = {0}, p0_1 = {0}, p1_1 = {0};
    uchar256 w0 = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    uchar256 w1 = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    ushort256 idx0 = convert_uchar256_to_ushort256(w0, SW_LINEAR);
    ushort256 idx_next = convert_uchar256_to_ushort256(w1, SW_LINEAR);
    bfloat256 q0 = v_bf16_lookup_2c(idx0.v1, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat256 q1 = v_bf16_lookup_2c(idx0.v2, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat128 xe0 = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
    bfloat128 xo0 = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
    bfloat128 xe1 = v_bf16_ld_g(gen_addr(x1e, x_bf16)); x1e[0] += 2;
    bfloat128 xo1 = v_bf16_ld_g(gen_addr(x1o, x_bf16)); x1o[0] += 2;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 14; ++j) {
      uchar256 w_next = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
      bfloat128 xe0_n = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      bfloat128 xo0_n = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      bfloat128 xe1_n = v_bf16_ld_g(gen_addr(x1e, x_bf16)); x1e[0] += 2;
      bfloat128 xo1_n = v_bf16_ld_g(gen_addr(x1o, x_bf16)); x1o[0] += 2;
      p0_0 = v_bf16_mac_acc32_b(q0.v1, xe0, p0_0); p0_0 = v_bf16_mac_acc32_b(q0.v2, xo0, p0_0);
      p0_1 = v_bf16_mac_acc32_b(q0.v1, xe1, p0_1); p0_1 = v_bf16_mac_acc32_b(q0.v2, xo1, p0_1);
      q0 = v_bf16_lookup_2c(idx_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      p1_0 = v_bf16_mac_acc32_b(q1.v1, xe0, p1_0); p1_0 = v_bf16_mac_acc32_b(q1.v2, xo0, p1_0);
      p1_1 = v_bf16_mac_acc32_b(q1.v1, xe1, p1_1); p1_1 = v_bf16_mac_acc32_b(q1.v2, xo1, p1_1);
      q1 = v_bf16_lookup_2c(idx_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      idx_next = convert_uchar256_to_ushort256(w_next, SW_LINEAR);
      xe0 = xe0_n; xo0 = xo0_n; xe1 = xe1_n; xo1 = xo1_n;
    }
    {
      bfloat128 xe0_n = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      bfloat128 xo0_n = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      bfloat128 xe1_n = v_bf16_ld_g(gen_addr(x1e, x_bf16)); x1e[0] += 2;
      bfloat128 xo1_n = v_bf16_ld_g(gen_addr(x1o, x_bf16)); x1o[0] += 2;
      p0_0 = v_bf16_mac_acc32_b(q0.v1, xe0, p0_0); p0_0 = v_bf16_mac_acc32_b(q0.v2, xo0, p0_0);
      p0_1 = v_bf16_mac_acc32_b(q0.v1, xe1, p0_1); p0_1 = v_bf16_mac_acc32_b(q0.v2, xo1, p0_1);
      q0 = v_bf16_lookup_2c(idx_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      p1_0 = v_bf16_mac_acc32_b(q1.v1, xe0, p1_0); p1_0 = v_bf16_mac_acc32_b(q1.v2, xo0, p1_0);
      p1_1 = v_bf16_mac_acc32_b(q1.v1, xe1, p1_1); p1_1 = v_bf16_mac_acc32_b(q1.v2, xo1, p1_1);
      q1 = v_bf16_lookup_2c(idx_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
      p0_0 = v_bf16_mac_acc32_b(q0.v1, xe0_n, p0_0); p0_0 = v_bf16_mac_acc32_b(q0.v2, xo0_n, p0_0);
      p0_1 = v_bf16_mac_acc32_b(q0.v1, xe1_n, p0_1); p0_1 = v_bf16_mac_acc32_b(q0.v2, xo1_n, p0_1);
      p1_0 = v_bf16_mac_acc32_b(q1.v1, xe0_n, p1_0); p1_0 = v_bf16_mac_acc32_b(q1.v2, xo0_n, p1_0);
      p1_1 = v_bf16_mac_acc32_b(q1.v1, xe1_n, p1_1); p1_1 = v_bf16_mac_acc32_b(q1.v2, xo1_n, p1_1);
    }
    ushort256 s16 = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(sp, w_scale), SW_LINEAR);
    sp[1] += 1;
    uint128 su0 = v_convert_u16_to_u32_all_b(s16.v1);
    uint128 su1 = v_convert_u16_to_u32_all_b(s16.v2);
    float64 s0e = tpc_mxfp4_e8m0_f32(su0.v1), s0o = tpc_mxfp4_e8m0_f32(su0.v2);
    float64 s1e = tpc_mxfp4_e8m0_f32(su1.v1), s1o = tpc_mxfp4_e8m0_f32(su1.v2);
    a0_0.v1 = v_f32_mac_b(p0_0.v1, s0e, a0_0.v1); a0_0.v2 = v_f32_mac_b(p0_0.v2, s0o, a0_0.v2);
    a1_0.v1 = v_f32_mac_b(p1_0.v1, s1e, a1_0.v1); a1_0.v2 = v_f32_mac_b(p1_0.v2, s1o, a1_0.v2);
    a0_1.v1 = v_f32_mac_b(p0_1.v1, s0e, a0_1.v1); a0_1.v2 = v_f32_mac_b(p0_1.v2, s0o, a0_1.v2);
    a1_1.v1 = v_f32_mac_b(p1_1.v1, s1e, a1_1.v1); a1_1.v2 = v_f32_mac_b(p1_1.v2, s1o, a1_1.v2);
  }
  tpc_mxfp4_256x2_t out;
  out.t0_0 = tpc_mxfp4_linear_acc(a0_0);
  out.t0_1 = tpc_mxfp4_linear_acc(a1_0);
  out.t1_0 = tpc_mxfp4_linear_acc(a0_1);
  out.t1_1 = tpc_mxfp4_linear_acc(a1_1);
  return out;
}

// Single 256-column projection for 3 or 4 tokens sharing one 256B weight load.
// Software-pipelines next weight load + convert + LUT lookup across the 16 BF16 MACs
// with persistent index registers and zero VRF spills in the inner K loop.
static inline tpc_mxfp4_256x4_t tpc_mxfp4_proj1x256_cnt4(
    tensor x_bf16, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int r2, int r3) {
  const int k_groups = K >> 5;
  float128 a0_0 = {0}, a1_0 = {0}, a0_1 = {0}, a1_1 = {0};
  float128 a0_2 = {0}, a1_2 = {0}, a0_3 = {0}, a1_3 = {0};
  int5 wp = {n0, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0};
  int5 x0e = {0, r0, 0, 0, 0}, x0o = {1, r0, 0, 0, 0};
  int5 x1e = {0, r1, 0, 0, 0}, x1o = {1, r1, 0, 0, 0};
  int5 x2e = {0, r2, 0, 0, 0}, x2o = {1, r2, 0, 0, 0};
  int5 x3e = {0, r3, 0, 0, 0}, x3o = {1, r3, 0, 0, 0};
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 p0_0 = {0}, p1_0 = {0}, p0_1 = {0}, p1_1 = {0};
    float128 p0_2 = {0}, p1_2 = {0}, p0_3 = {0}, p1_3 = {0};
    ushort256 idx0 = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(wp, w), SW_LINEAR);
    wp[1] += 1;
    bfloat256 q0 = v_bf16_lookup_2c(idx0.v1, 0, SW_LUT_PTR, (bfloat256){0});
    bfloat256 q1 = v_bf16_lookup_2c(idx0.v2, 0, SW_LUT_PTR, (bfloat256){0});
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      uchar256 w_next = v_u8_ld_tnsr_b(wp, w);
      wp[1] += 1;
      bfloat128 xe, xo;
      xe = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      p0_0 = v_bf16_mac_acc32_b(q0.v1, xe, p0_0); p0_0 = v_bf16_mac_acc32_b(q0.v2, xo, p0_0);
      p1_0 = v_bf16_mac_acc32_b(q1.v1, xe, p1_0); p1_0 = v_bf16_mac_acc32_b(q1.v2, xo, p1_0);
      xe = v_bf16_ld_g(gen_addr(x1e, x_bf16)); x1e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x1o, x_bf16)); x1o[0] += 2;
      p0_1 = v_bf16_mac_acc32_b(q0.v1, xe, p0_1); p0_1 = v_bf16_mac_acc32_b(q0.v2, xo, p0_1);
      p1_1 = v_bf16_mac_acc32_b(q1.v1, xe, p1_1); p1_1 = v_bf16_mac_acc32_b(q1.v2, xo, p1_1);
      ushort256 idx_next = convert_uchar256_to_ushort256(w_next, SW_LINEAR);
      xe = v_bf16_ld_g(gen_addr(x2e, x_bf16)); x2e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x2o, x_bf16)); x2o[0] += 2;
      p0_2 = v_bf16_mac_acc32_b(q0.v1, xe, p0_2); p0_2 = v_bf16_mac_acc32_b(q0.v2, xo, p0_2);
      p1_2 = v_bf16_mac_acc32_b(q1.v1, xe, p1_2); p1_2 = v_bf16_mac_acc32_b(q1.v2, xo, p1_2);
      xe = v_bf16_ld_g(gen_addr(x3e, x_bf16)); x3e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x3o, x_bf16)); x3o[0] += 2;
      p0_3 = v_bf16_mac_acc32_b(q0.v1, xe, p0_3); p0_3 = v_bf16_mac_acc32_b(q0.v2, xo, p0_3);
      q0 = v_bf16_lookup_2c(idx_next.v1, 0, SW_LUT_PTR, (bfloat256){0});
      p1_3 = v_bf16_mac_acc32_b(q1.v1, xe, p1_3); p1_3 = v_bf16_mac_acc32_b(q1.v2, xo, p1_3);
      q1 = v_bf16_lookup_2c(idx_next.v2, 0, SW_LUT_PTR, (bfloat256){0});
    }
    {
      bfloat128 xe, xo;
      xe = v_bf16_ld_g(gen_addr(x0e, x_bf16)); x0e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x0o, x_bf16)); x0o[0] += 2;
      p0_0 = v_bf16_mac_acc32_b(q0.v1, xe, p0_0); p0_0 = v_bf16_mac_acc32_b(q0.v2, xo, p0_0);
      p1_0 = v_bf16_mac_acc32_b(q1.v1, xe, p1_0); p1_0 = v_bf16_mac_acc32_b(q1.v2, xo, p1_0);
      xe = v_bf16_ld_g(gen_addr(x1e, x_bf16)); x1e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x1o, x_bf16)); x1o[0] += 2;
      p0_1 = v_bf16_mac_acc32_b(q0.v1, xe, p0_1); p0_1 = v_bf16_mac_acc32_b(q0.v2, xo, p0_1);
      p1_1 = v_bf16_mac_acc32_b(q1.v1, xe, p1_1); p1_1 = v_bf16_mac_acc32_b(q1.v2, xo, p1_1);
      xe = v_bf16_ld_g(gen_addr(x2e, x_bf16)); x2e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x2o, x_bf16)); x2o[0] += 2;
      p0_2 = v_bf16_mac_acc32_b(q0.v1, xe, p0_2); p0_2 = v_bf16_mac_acc32_b(q0.v2, xo, p0_2);
      p1_2 = v_bf16_mac_acc32_b(q1.v1, xe, p1_2); p1_2 = v_bf16_mac_acc32_b(q1.v2, xo, p1_2);
      xe = v_bf16_ld_g(gen_addr(x3e, x_bf16)); x3e[0] += 2;
      xo = v_bf16_ld_g(gen_addr(x3o, x_bf16)); x3o[0] += 2;
      p0_3 = v_bf16_mac_acc32_b(q0.v1, xe, p0_3); p0_3 = v_bf16_mac_acc32_b(q0.v2, xo, p0_3);
      p1_3 = v_bf16_mac_acc32_b(q1.v1, xe, p1_3); p1_3 = v_bf16_mac_acc32_b(q1.v2, xo, p1_3);
    }
    ushort256 s16 = convert_uchar256_to_ushort256(v_u8_ld_tnsr_b(sp, w_scale), SW_LINEAR);
    sp[1] += 1;
    uint128 su0 = v_convert_u16_to_u32_all_b(s16.v1);
    float64 s0e = tpc_mxfp4_e8m0_f32(su0.v1), s0o = tpc_mxfp4_e8m0_f32(su0.v2);
    a0_0.v1 = v_f32_mac_b(p0_0.v1, s0e, a0_0.v1); a0_0.v2 = v_f32_mac_b(p0_0.v2, s0o, a0_0.v2);
    a0_1.v1 = v_f32_mac_b(p0_1.v1, s0e, a0_1.v1); a0_1.v2 = v_f32_mac_b(p0_1.v2, s0o, a0_1.v2);
    a0_2.v1 = v_f32_mac_b(p0_2.v1, s0e, a0_2.v1); a0_2.v2 = v_f32_mac_b(p0_2.v2, s0o, a0_2.v2);
    a0_3.v1 = v_f32_mac_b(p0_3.v1, s0e, a0_3.v1); a0_3.v2 = v_f32_mac_b(p0_3.v2, s0o, a0_3.v2);
    uint128 su1 = v_convert_u16_to_u32_all_b(s16.v2);
    float64 s1e = tpc_mxfp4_e8m0_f32(su1.v1), s1o = tpc_mxfp4_e8m0_f32(su1.v2);
    a1_0.v1 = v_f32_mac_b(p1_0.v1, s1e, a1_0.v1); a1_0.v2 = v_f32_mac_b(p1_0.v2, s1o, a1_0.v2);
    a1_1.v1 = v_f32_mac_b(p1_1.v1, s1e, a1_1.v1); a1_1.v2 = v_f32_mac_b(p1_1.v2, s1o, a1_1.v2);
    a1_2.v1 = v_f32_mac_b(p1_2.v1, s1e, a1_2.v1); a1_2.v2 = v_f32_mac_b(p1_2.v2, s1o, a1_2.v2);
    a1_3.v1 = v_f32_mac_b(p1_3.v1, s1e, a1_3.v1); a1_3.v2 = v_f32_mac_b(p1_3.v2, s1o, a1_3.v2);
  }
  tpc_mxfp4_256x4_t out;
  out.t0_0 = tpc_mxfp4_linear_acc(a0_0); out.t0_1 = tpc_mxfp4_linear_acc(a1_0);
  out.t1_0 = tpc_mxfp4_linear_acc(a0_1); out.t1_1 = tpc_mxfp4_linear_acc(a1_1);
  out.t2_0 = tpc_mxfp4_linear_acc(a0_2); out.t2_1 = tpc_mxfp4_linear_acc(a1_2);
  out.t3_0 = tpc_mxfp4_linear_acc(a0_3); out.t3_1 = tpc_mxfp4_linear_acc(a1_3);
  return out;
}

// Tail projection for valid_n in [1, 255] (1 token at a time, zero VRF spills).
static inline tpc_mxfp4_256_t tpc_mxfp4_proj1x256_tail_cnt1(
    tensor x_bf16, tensor w, tensor w_scale,
    int le, int n0, int valid_n, int K, int r0) {
  const int k_groups = K >> 5;
  const char cnt_n = (char)(valid_n - 1);
  float128 a0 = {0}, a1 = {0};
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 p0 = {0}, p1 = {0};
    const int kp_base = kg << 4;
    #pragma clang loop unroll_count(2)
    for (int j = 0; j < 16; ++j) {
      const int kp = kp_base + j;
      const int ke = kp << 1;
      uchar256 raw = v_u8_ld_tnsr_partial_b((int5){n0, kp, le, 0, 0}, w, cnt_n, 0);
      ushort256 idx = convert_uchar256_to_ushort256(raw, SW_LINEAR);
      bfloat256 q0 = v_bf16_lookup_2c(idx.v1, 0, SW_LUT_PTR, (bfloat256){0});
      bfloat128 xe = v_bf16_ld_g(gen_addr((int5){ke, r0, 0, 0, 0}, x_bf16));
      bfloat128 xo = v_bf16_ld_g(gen_addr((int5){ke + 1, r0, 0, 0, 0}, x_bf16));
      p0 = v_bf16_mac_acc32_b(q0.v1, xe, p0);
      p0 = v_bf16_mac_acc32_b(q0.v2, xo, p0);
      if (valid_n > 128) {
        bfloat256 q1 = v_bf16_lookup_2c(idx.v2, 0, SW_LUT_PTR, (bfloat256){0});
        p1 = v_bf16_mac_acc32_b(q1.v1, xe, p1);
        p1 = v_bf16_mac_acc32_b(q1.v2, xo, p1);
      }
    }
    uchar256 sraw = v_u8_ld_tnsr_partial_b((int5){n0, kg, le, 0, 0}, w_scale, cnt_n, 0);
    ushort256 s16 = convert_uchar256_to_ushort256(sraw, SW_LINEAR);
    uint128 su0 = v_convert_u16_to_u32_all_b(s16.v1);
    a0.v1 = v_f32_mac_b(p0.v1, tpc_mxfp4_e8m0_f32(su0.v1), a0.v1);
    a0.v2 = v_f32_mac_b(p0.v2, tpc_mxfp4_e8m0_f32(su0.v2), a0.v2);
    if (valid_n > 128) {
      uint128 su1 = v_convert_u16_to_u32_all_b(s16.v2);
      a1.v1 = v_f32_mac_b(p1.v1, tpc_mxfp4_e8m0_f32(su1.v1), a1.v1);
      a1.v2 = v_f32_mac_b(p1.v2, tpc_mxfp4_e8m0_f32(su1.v2), a1.v2);
    }
  }
  tpc_mxfp4_256_t out = {0};
  out.v0 = tpc_mxfp4_linear_acc(a0);
  if (valid_n > 128) out.v1 = tpc_mxfp4_linear_acc(a1);
  return out;
}

static inline float64 tpc_mxfp4_gated_act(float64 g, float64 u, int act_mode,
                                          float clamp_limit, float64 rw, int pre_weight) {
  if (act_mode == 3) {
    // DeepSeek asymmetric clamped SwiGLU (gate clamped above, up clamped both sides).
    if (clamp_limit > 0.0f) {
      g = v_f32_min_b(g, clamp_limit);
      u = v_f32_min_b(v_f32_max_b(u, -clamp_limit), clamp_limit);
    }
    float64 y = g * tpc_sigmoid_f32_safe(g) * u;
    if (pre_weight) {
      y = rw * y;
      uint64 ws = ((uint64)rw) & 0x80000000u;
      y = (float64)(((uint64)y & 0x7fffffffu) | (((uint64)g ^ (uint64)u ^ ws) & 0x80000000u));
      y = v_f32_sel_eq_f32_b(rw, 0.0f, 0.0f, y);
    }
    return y;
  }
  if (act_mode == 4) {
    if (clamp_limit > 0.0f) {
      g = v_f32_min_b(g, clamp_limit);
      u = v_f32_min_b(v_f32_max_b(u, -clamp_limit), clamp_limit);
    }
    float64 y = (g * tpc_sigmoid_f32_safe(g * 1.702f)) * (u + 1.0f);
    return pre_weight ? (rw * y) : y;
  }
  float64 act;
  if (act_mode == 0) {
    act = g * tpc_sigmoid_f32_safe(g);
  } else if (act_mode == 1) {
    act = g * tpc_sigmoid_f32_safe(g * 1.702f);
  } else {
    float64 g3 = g * g * g;
    float64 inner = (g + 0.044715f * g3) * 0.7978845608028654f;
    act = 0.5f * g * (1.0f + tpc_tanh_f32_safe(inner));
  }
  float64 y = act * u;
  return pre_weight ? (rw * y) : y;
}

static inline void tpc_mxfp4_store_bf16_256(
    tensor dst, int col, int row, int valid_n, float128 v0, float128 v1) {
  bfloat128 b0 = convert_float128_to_bfloat128(v0, SW_LINEAR | SW_RHNE);
  if (valid_n >= 128) {
    v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, dst, b0);
  } else {
    v_bf16_st_tnsr_partial((int5){col, row, 0, 0, 0}, dst, b0, (char)(valid_n - 1), 0);
    return;
  }
  if (valid_n > 128) {
    bfloat128 b1 = convert_float128_to_bfloat128(v1, SW_LINEAR | SW_RHNE);
    if (valid_n >= 256) {
      v_bf16_st_tnsr((int5){col + 128, row, 0, 0, 0}, dst, b1);
    } else {
      v_bf16_st_tnsr_partial((int5){col + 128, row, 0, 0, 0}, dst, b1,
                             (char)(valid_n - 129), 0);
    }
  }
}

static inline void tpc_mxfp4_store_f32_256(
    tensor dst, int col, int row, int valid_n, float128 v0, float128 v1) {
  v_f32_st_tnsr((int5){col, row, 0, 0, 0}, dst, v0.v1);
  if (valid_n > 64) v_f32_st_tnsr((int5){col + 64, row, 0, 0, 0}, dst, v0.v2);
  if (valid_n > 128) v_f32_st_tnsr((int5){col + 128, row, 0, 0, 0}, dst, v1.v1);
  if (valid_n > 192) v_f32_st_tnsr((int5){col + 192, row, 0, 0, 0}, dst, v1.v2);
}

#endif  // GAUDI_KERNELS_TPC_MXFP4_LUT_H_
