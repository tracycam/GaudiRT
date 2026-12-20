// SPDX-License-Identifier: Apache-2.0
// Shared 0-LUT Pure-VPU SIMD-Packing Primitives for Gaudi2 TPC-C kernels:
//   - 4-row & 8-row SIMD-packed full-vector reductions (eliminating 66-cycle per-row NOP stalls)
//   - 4-way VPU-interleaved transcendental & NR math (saturating 4-cycle FMA pipe)
// Single source of truth across norm, router, attention, and stream-mix kernels.
#ifndef GAUDIRT_TPC_SIMD_PACK_H
#define GAUDIRT_TPC_SIMD_PACK_H

#include "tpc_math_safe.h"

#define TPC_PACK_SW_ALL_G                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                          \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Precompute intra-8-lane XOR shuffle masks once per kernel (0 LUTs, 3 VRF regs).
#define TPC_PACK_INIT_MASKS(m4, m2, m1)                                                           \
  const uint64 _tpc_lg = read_lane_id_4b_b() & 7u;                                                \
  const uchar256 m4 = (uchar256)((128u + (_tpc_lg ^ 4u)) * 0x01010101u);                          \
  const uchar256 m2 = (uchar256)((128u + (_tpc_lg ^ 2u)) * 0x01010101u);                          \
  const uchar256 m1 = (uchar256)((128u + (_tpc_lg ^ 1u)) * 0x01010101u)

// Parametric 4-row full-vector reduction tree: packs row 0..3 into DG0..DG3 of one vector
// (replicated across all 16 lanes of each dual-group).
#define TPC_PACK4_REDUCE_F32(OP, s0, s1, s2, s3, m4, m2, m1, out)                                 \
  do {                                                                                            \
    float64 _a0 = (s0), _a1 = (s1), _a2 = (s2), _a3 = (s3);                                       \
    _a0 = OP(_a0, v_f32_mov_dual_group_all_b(_a0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    _a1 = OP(_a1, v_f32_mov_dual_group_all_b(_a1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    _a2 = OP(_a2, v_f32_mov_dual_group_all_b(_a2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    _a3 = OP(_a3, v_f32_mov_dual_group_all_b(_a3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    _a0 = OP(_a0, v_f32_mov_dual_group_all_b(_a0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    _a1 = OP(_a1, v_f32_mov_dual_group_all_b(_a1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    _a2 = OP(_a2, v_f32_mov_dual_group_all_b(_a2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    _a3 = OP(_a3, v_f32_mov_dual_group_all_b(_a3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    float64 _p = _a0;                                                                             \
    _p = v_f32_mov_dual_group_all_b(_a1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), _p);          \
    _p = v_f32_mov_dual_group_all_b(_a2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), _p);          \
    _p = v_f32_mov_dual_group_all_b(_a3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), _p);          \
    _p = OP(_p, v_f32_mov_group_b(_p, 0xffffffff, TPC_PACK_SW_ALL_G, 0));                         \
    _p = OP(_p, v_f32_shuffle_b(_p, (m4), 0, 0));                                                 \
    _p = OP(_p, v_f32_shuffle_b(_p, (m2), 0, 0));                                                 \
    _p = OP(_p, v_f32_shuffle_b(_p, (m1), 0, 0));                                                 \
    (out) = _p;                                                                                   \
  } while (0)

#define TPC_ADD_OP(a, b) ((a) + (b))

static inline float64 tpc_pack4_reduce_add_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                               uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 p;
  TPC_PACK4_REDUCE_F32(TPC_ADD_OP, s0, s1, s2, s3, m4, m2, m1, p);
  return p;
}

static inline float64 tpc_pack4_reduce_max_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                               uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 p;
  TPC_PACK4_REDUCE_F32(v_f32_max_b, s0, s1, s2, s3, m4, m2, m1, p);
  return p;
}

static inline int64 tpc_pack4_reduce_min_i32(int64 s0, int64 s1, int64 s2, int64 s3,
                                             uchar256 m4, uchar256 m2, uchar256 m1) {
  s0 = v_i32_min_b(s0, (int64)v_f32_mov_dual_group_all_b((float64)s0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s1 = v_i32_min_b(s1, (int64)v_f32_mov_dual_group_all_b((float64)s1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s2 = v_i32_min_b(s2, (int64)v_f32_mov_dual_group_all_b((float64)s2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s3 = v_i32_min_b(s3, (int64)v_f32_mov_dual_group_all_b((float64)s3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s0 = v_i32_min_b(s0, (int64)v_f32_mov_dual_group_all_b((float64)s0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  s1 = v_i32_min_b(s1, (int64)v_f32_mov_dual_group_all_b((float64)s1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  s2 = v_i32_min_b(s2, (int64)v_f32_mov_dual_group_all_b((float64)s2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  s3 = v_i32_min_b(s3, (int64)v_f32_mov_dual_group_all_b((float64)s3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  float64 pf = (float64)s0;
  pf = v_f32_mov_dual_group_all_b((float64)s1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), pf);
  pf = v_f32_mov_dual_group_all_b((float64)s2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), pf);
  pf = v_f32_mov_dual_group_all_b((float64)s3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), pf);
  int64 p = (int64)pf;
  p = v_i32_min_b(p, (int64)v_f32_mov_group_b((float64)p, 0xffffffff, TPC_PACK_SW_ALL_G, 0));
  p = v_i32_min_b(p, (int64)v_f32_shuffle_b((float64)p, m4, 0, 0));
  p = v_i32_min_b(p, (int64)v_f32_shuffle_b((float64)p, m2, 0, 0));
  p = v_i32_min_b(p, (int64)v_f32_shuffle_b((float64)p, m1, 0, 0));
  return p;
}

// Interleaved 8-row full-vector sum reduction: packs rows 0..3 into group 0 and rows 4..7 into group 1.
static inline float64 tpc_pack8_reduce_add_f32(float64 s0, float64 s1, float64 s2, float64 s3,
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
  float64 g0 = v_f32_mov_group_b(p0, 0xffffffff, TPC_PACK_SW_ALL_G, 0);
  float64 g1 = v_f32_mov_group_b(p1, 0xffffffff, TPC_PACK_SW_ALL_G, 0);
  p0 = p0 + g0; p1 = p1 + g1;
  float64 t0 = v_f32_shuffle_b(p0, m4, 0, 0), t1 = v_f32_shuffle_b(p1, m4, 0, 0);
  p0 = p0 + t0; p1 = p1 + t1;
  t0 = v_f32_shuffle_b(p0, m2, 0, 0); t1 = v_f32_shuffle_b(p1, m2, 0, 0);
  p0 = p0 + t0; p1 = p1 + t1;
  t0 = v_f32_shuffle_b(p0, m1, 0, 0); t1 = v_f32_shuffle_b(p1, m1, 0, 0);
  p0 = p0 + t0; p1 = p1 + t1;
  return v_f32_mov_group_b(p1, 0xffffffff,
                           SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                               SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                           p0);
}

#define TPC_UNPACK_DG4_F32(p, r0, r1, r2, r3)                                                     \
  do {                                                                                            \
    (r0) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);         \
    (r1) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);         \
    (r2) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);         \
    (r3) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);         \
  } while (0)

#define TPC_UNPACK_DG4_I32(p, r0, r1, r2, r3)                                                     \
  do {                                                                                            \
    (r0) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    (r1) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    (r2) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0); \
    (r3) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0); \
  } while (0)

// Full-precision IEEE FP32 3-step NR rsqrt (<= 2 ULP, p99 = 1 ULP across [1e-35, 1e35], 0 LUTs).
static inline float64 tpc_rsqrt_f32_fast(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 xabs = xbits & 0x7fffffffu;
  float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, v_f32_sel_eq_u32_b(xbits, 0x7f800000u, 1.0f, x), 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)safe, 1));
  float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = v_f32_sel_eq_f32_b(x, 0.0f, (float64)(uint64)0x7f800000u, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7f800000u, 0.0f, y);
  y = v_f32_sel_less_f32_b(x, 0.0f, (float64)(uint64)0x7fc00000u, y);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, y);
}

// Single-exp sqrt(softplus(x)) (merges x < -30 -> exp(0.5*x) and x >= -30 -> exp(-|x|)).
static inline float64 tpc_sqrtsoftplus_f32_safe(float64 x) {
  float64 exp_arg = v_f32_sel_less_f32_b(x, -30.0f, 0.5f * x, -v_f32_abs_b(x));
  float64 e = tpc_exp_f32_safe(exp_arg);
  float64 lp = tpc_log1p_unit_f32_safe(e);
  float64 sp = v_f32_sel_grt_f32_b(x, 20.0f, x, v_f32_max_b(x, 0.0f) + lp);
  float64 rs = tpc_rsqrt_f32_fast(sp);
  float64 reg = v_f32_sel_eq_f32_b(sp, 0.0f, sp, sp * rs);
  reg = v_f32_sel_geq_u32_b((uint64)sp & 0x7fffffffu, 0x7f800000u, sp, reg);
  return v_f32_sel_less_f32_b(x, -30.0f, e, reg);
}

// 4-way VPU-interleaved exact exp/rcp/sigmoid/sqrtsoftplus (saturates 4-cycle FMA pipe).
#define TPC_EXP4_F32_SAFE(x0, x1, x2, x3, o0, o1, o2, o3)                                         \
  do {                                                                                            \
    float64 _xc0 = v_f32_min_b(v_f32_max_b((x0), -87.33654475f), 88.37626266f);                   \
    float64 _xc1 = v_f32_min_b(v_f32_max_b((x1), -87.33654475f), 88.37626266f);                   \
    float64 _xc2 = v_f32_min_b(v_f32_max_b((x2), -87.33654475f), 88.37626266f);                   \
    float64 _xc3 = v_f32_min_b(v_f32_max_b((x3), -87.33654475f), 88.37626266f);                   \
    int64 _n0 = v_convert_f32_to_i32_b(_xc0 * TPC_LOG2E_F32, SW_RHNE);                            \
    int64 _n1 = v_convert_f32_to_i32_b(_xc1 * TPC_LOG2E_F32, SW_RHNE);                            \
    int64 _n2 = v_convert_f32_to_i32_b(_xc2 * TPC_LOG2E_F32, SW_RHNE);                            \
    int64 _n3 = v_convert_f32_to_i32_b(_xc3 * TPC_LOG2E_F32, SW_RHNE);                            \
    float64 _nf0 = v_convert_i32_to_f32_b(_n0, SW_RHNE), _nf1 = v_convert_i32_to_f32_b(_n1, SW_RHNE); \
    float64 _nf2 = v_convert_i32_to_f32_b(_n2, SW_RHNE), _nf3 = v_convert_i32_to_f32_b(_n3, SW_RHNE); \
    float64 _r0 = v_f32_mac_b(_nf0, -TPC_LN2_HI_F32, _xc0, 0);                                    \
    float64 _r1 = v_f32_mac_b(_nf1, -TPC_LN2_HI_F32, _xc1, 0);                                    \
    float64 _r2 = v_f32_mac_b(_nf2, -TPC_LN2_HI_F32, _xc2, 0);                                    \
    float64 _r3 = v_f32_mac_b(_nf3, -TPC_LN2_HI_F32, _xc3, 0);                                    \
    _r0 = v_f32_mac_b(_nf0, -TPC_LN2_LO_F32, _r0, 0); _r1 = v_f32_mac_b(_nf1, -TPC_LN2_LO_F32, _r1, 0); \
    _r2 = v_f32_mac_b(_nf2, -TPC_LN2_LO_F32, _r2, 0); _r3 = v_f32_mac_b(_nf3, -TPC_LN2_LO_F32, _r3, 0); \
    _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23);                                       \
    _n2 = v_i32_shl_b(_n2, 23); _n3 = v_i32_shl_b(_n3, 23);                                       \
    float64 _s0 = _r0 * _r0, _s1 = _r1 * _r1, _s2 = _r2 * _r2, _s3 = _r3 * _r3;                   \
    float64 _f0 = _s0 * _s0, _f1 = _s1 * _s1, _f2 = _s2 * _s2, _f3 = _s3 * _s3;                   \
    float64 _q0 = v_f32_mac_b(_s0, 1.3875052100e-03f, _r0 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
    float64 _q1 = v_f32_mac_b(_s1, 1.3875052100e-03f, _r1 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
    float64 _q2 = v_f32_mac_b(_s2, 1.3875052100e-03f, _r2 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
    float64 _q3 = v_f32_mac_b(_s3, 1.3875052100e-03f, _r3 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
    float64 _p0 = v_f32_mac_b(_s0, _r0 * 1.6666479409e-01f + 4.9999994040e-01f, _r0 + 1.0f, 0);   \
    float64 _p1 = v_f32_mac_b(_s1, _r1 * 1.6666479409e-01f + 4.9999994040e-01f, _r1 + 1.0f, 0);   \
    float64 _p2 = v_f32_mac_b(_s2, _r2 * 1.6666479409e-01f + 4.9999994040e-01f, _r2 + 1.0f, 0);   \
    float64 _p3 = v_f32_mac_b(_s3, _r3 * 1.6666479409e-01f + 4.9999994040e-01f, _r3 + 1.0f, 0);   \
    _p0 = v_f32_mac_b(_f0, _q0, _p0, 0); _p1 = v_f32_mac_b(_f1, _q1, _p1, 0);                     \
    _p2 = v_f32_mac_b(_f2, _q2, _p2, 0); _p3 = v_f32_mac_b(_f3, _q3, _p3, 0);                     \
    (o0) = v_f32_sel_less_f32_b((x0), -87.33654475f, 0.0f, (float64)v_i32_add_b((int64)_p0, _n0));\
    (o1) = v_f32_sel_less_f32_b((x1), -87.33654475f, 0.0f, (float64)v_i32_add_b((int64)_p1, _n1));\
    (o2) = v_f32_sel_less_f32_b((x2), -87.33654475f, 0.0f, (float64)v_i32_add_b((int64)_p2, _n2));\
    (o3) = v_f32_sel_less_f32_b((x3), -87.33654475f, 0.0f, (float64)v_i32_add_b((int64)_p3, _n3));\
  } while (0)

#define TPC_RCP4_NONNEG_F32(x0, x1, x2, x3, o0, o1, o2, o3)                                       \
  do {                                                                                            \
    float64 _sf0 = v_f32_sel_grt_f32_b((x0), 0.0f, (x0), 1.0f);                                   \
    float64 _sf1 = v_f32_sel_grt_f32_b((x1), 0.0f, (x1), 1.0f);                                   \
    float64 _sf2 = v_f32_sel_grt_f32_b((x2), 0.0f, (x2), 1.0f);                                   \
    float64 _sf3 = v_f32_sel_grt_f32_b((x3), 0.0f, (x3), 1.0f);                                   \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf0);                           \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf1);                           \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf2);                           \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf3);                           \
    for (int _nr = 0; _nr < 3; ++_nr) {                                                           \
      _y0 = v_f32_mac_b(_y0, 1.0f - _sf0 * _y0, _y0, 0);                                          \
      _y1 = v_f32_mac_b(_y1, 1.0f - _sf1 * _y1, _y1, 0);                                          \
      _y2 = v_f32_mac_b(_y2, 1.0f - _sf2 * _y2, _y2, 0);                                          \
      _y3 = v_f32_mac_b(_y3, 1.0f - _sf3 * _y3, _y3, 0);                                          \
    }                                                                                             \
    (o0) = v_f32_sel_grt_f32_b((x0), 0.0f, _y0, 0.0f);                                            \
    (o1) = v_f32_sel_grt_f32_b((x1), 0.0f, _y1, 0.0f);                                            \
    (o2) = v_f32_sel_grt_f32_b((x2), 0.0f, _y2, 0.0f);                                            \
    (o3) = v_f32_sel_grt_f32_b((x3), 0.0f, _y3, 0.0f);                                            \
  } while (0)

#define TPC_SIGMOID4_F32_SAFE(x0, x1, x2, x3, o0, o1, o2, o3)                                     \
  do {                                                                                            \
    uint64 _xa0 = (uint64)(x0) & 0x7fffffffu, _xa1 = (uint64)(x1) & 0x7fffffffu;                  \
    uint64 _xa2 = (uint64)(x2) & 0x7fffffffu, _xa3 = (uint64)(x3) & 0x7fffffffu;                  \
    float64 _e0, _e1, _e2, _e3, _i0, _i1, _i2, _i3;                                               \
    TPC_EXP4_F32_SAFE(-(float64)_xa0, -(float64)_xa1, -(float64)_xa2, -(float64)_xa3,             \
                      _e0, _e1, _e2, _e3);                                                        \
    TPC_RCP4_NONNEG_F32(1.0f + _e0, 1.0f + _e1, 1.0f + _e2, 1.0f + _e3, _i0, _i1, _i2, _i3);      \
    (o0) = v_f32_sel_grt_u32_b(_xa0, 0x7f800000u, (x0), v_f32_sel_geq_f32_b((x0), 0.0f, _i0, _e0 * _i0)); \
    (o1) = v_f32_sel_grt_u32_b(_xa1, 0x7f800000u, (x1), v_f32_sel_geq_f32_b((x1), 0.0f, _i1, _e1 * _i1)); \
    (o2) = v_f32_sel_grt_u32_b(_xa2, 0x7f800000u, (x2), v_f32_sel_geq_f32_b((x2), 0.0f, _i2, _e2 * _i2)); \
    (o3) = v_f32_sel_grt_u32_b(_xa3, 0x7f800000u, (x3), v_f32_sel_geq_f32_b((x3), 0.0f, _i3, _e3 * _i3)); \
  } while (0)

#define TPC_SQRTSOFTPLUS4_F32_SAFE(x0, x1, x2, x3, o0, o1, o2, o3)                                \
  do {                                                                                            \
    float64 _ea0 = v_f32_sel_less_f32_b((x0), -30.0f, 0.5f * (x0), -v_f32_abs_b(x0));             \
    float64 _ea1 = v_f32_sel_less_f32_b((x1), -30.0f, 0.5f * (x1), -v_f32_abs_b(x1));             \
    float64 _ea2 = v_f32_sel_less_f32_b((x2), -30.0f, 0.5f * (x2), -v_f32_abs_b(x2));             \
    float64 _ea3 = v_f32_sel_less_f32_b((x3), -30.0f, 0.5f * (x3), -v_f32_abs_b(x3));             \
    float64 _e0, _e1, _e2, _e3, _r0, _r1, _r2, _r3;                                               \
    TPC_EXP4_F32_SAFE(_ea0, _ea1, _ea2, _ea3, _e0, _e1, _e2, _e3);                                \
    TPC_RCP4_NONNEG_F32(2.0f + _e0, 2.0f + _e1, 2.0f + _e2, 2.0f + _e3, _r0, _r1, _r2, _r3);      \
    float64 _s0 = _e0 * _r0, _s1 = _e1 * _r1, _s2 = _e2 * _r2, _s3 = _e3 * _r3;                   \
    float64 _u0 = _s0 * _s0, _u1 = _s1 * _s1, _u2 = _s2 * _s2, _u3 = _s3 * _s3;                   \
    float64 _p0 = 1.0f / 11.0f, _p1 = 1.0f / 11.0f, _p2 = 1.0f / 11.0f, _p3 = 1.0f / 11.0f;       \
    _p0 = v_f32_mac_b(_p0, _u0, 1.0f / 9.0f, 0); _p1 = v_f32_mac_b(_p1, _u1, 1.0f / 9.0f, 0);     \
    _p2 = v_f32_mac_b(_p2, _u2, 1.0f / 9.0f, 0); _p3 = v_f32_mac_b(_p3, _u3, 1.0f / 9.0f, 0);     \
    _p0 = v_f32_mac_b(_p0, _u0, 1.0f / 7.0f, 0); _p1 = v_f32_mac_b(_p1, _u1, 1.0f / 7.0f, 0);     \
    _p2 = v_f32_mac_b(_p2, _u2, 1.0f / 7.0f, 0); _p3 = v_f32_mac_b(_p3, _u3, 1.0f / 7.0f, 0);     \
    _p0 = v_f32_mac_b(_p0, _u0, 1.0f / 5.0f, 0); _p1 = v_f32_mac_b(_p1, _u1, 1.0f / 5.0f, 0);     \
    _p2 = v_f32_mac_b(_p2, _u2, 1.0f / 5.0f, 0); _p3 = v_f32_mac_b(_p3, _u3, 1.0f / 5.0f, 0);     \
    _p0 = v_f32_mac_b(_p0, _u0, 1.0f / 3.0f, 0); _p1 = v_f32_mac_b(_p1, _u1, 1.0f / 3.0f, 0);     \
    _p2 = v_f32_mac_b(_p2, _u2, 1.0f / 3.0f, 0); _p3 = v_f32_mac_b(_p3, _u3, 1.0f / 3.0f, 0);     \
    _p0 = v_f32_mac_b(_p0, _u0, 1.0f, 0); _p1 = v_f32_mac_b(_p1, _u1, 1.0f, 0);                   \
    _p2 = v_f32_mac_b(_p2, _u2, 1.0f, 0); _p3 = v_f32_mac_b(_p3, _u3, 1.0f, 0);                   \
    float64 _sp0 = v_f32_sel_grt_f32_b((x0), 20.0f, (x0), v_f32_max_b((x0), 0.0f) + (2.0f * _s0) * _p0); \
    float64 _sp1 = v_f32_sel_grt_f32_b((x1), 20.0f, (x1), v_f32_max_b((x1), 0.0f) + (2.0f * _s1) * _p1); \
    float64 _sp2 = v_f32_sel_grt_f32_b((x2), 20.0f, (x2), v_f32_max_b((x2), 0.0f) + (2.0f * _s2) * _p2); \
    float64 _sp3 = v_f32_sel_grt_f32_b((x3), 20.0f, (x3), v_f32_max_b((x3), 0.0f) + (2.0f * _s3) * _p3); \
    float64 _sf0 = v_f32_sel_grt_f32_b(_sp0, 0.0f, v_f32_sel_eq_u32_b((uint64)_sp0, 0x7f800000u, 1.0f, _sp0), 1.0f); \
    float64 _sf1 = v_f32_sel_grt_f32_b(_sp1, 0.0f, v_f32_sel_eq_u32_b((uint64)_sp1, 0x7f800000u, 1.0f, _sp1), 1.0f); \
    float64 _sf2 = v_f32_sel_grt_f32_b(_sp2, 0.0f, v_f32_sel_eq_u32_b((uint64)_sp2, 0x7f800000u, 1.0f, _sp2), 1.0f); \
    float64 _sf3 = v_f32_sel_grt_f32_b(_sp3, 0.0f, v_f32_sel_eq_u32_b((uint64)_sp3, 0x7f800000u, 1.0f, _sp3), 1.0f); \
    float64 _rs0 = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)_sf0, 1));          \
    float64 _rs1 = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)_sf1, 1));          \
    float64 _rs2 = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)_sf2, 1));          \
    float64 _rs3 = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)_sf3, 1));          \
    float64 _h0 = 0.5f * _sf0, _h1 = 0.5f * _sf1, _h2 = 0.5f * _sf2, _h3 = 0.5f * _sf3;           \
    for (int _nr = 0; _nr < 3; ++_nr) {                                                           \
      _rs0 = _rs0 * v_f32_mac_b(-_h0 * _rs0, _rs0, 1.5f, 0);                                      \
      _rs1 = _rs1 * v_f32_mac_b(-_h1 * _rs1, _rs1, 1.5f, 0);                                      \
      _rs2 = _rs2 * v_f32_mac_b(-_h2 * _rs2, _rs2, 1.5f, 0);                                      \
      _rs3 = _rs3 * v_f32_mac_b(-_h3 * _rs3, _rs3, 1.5f, 0);                                      \
    }                                                                                             \
    float64 _sq0 = v_f32_sel_geq_u32_b((uint64)_sp0 & 0x7fffffffu, 0x7f800000u, _sp0, v_f32_sel_eq_f32_b(_sp0, 0.0f, _sp0, _sp0 * _rs0)); \
    float64 _sq1 = v_f32_sel_geq_u32_b((uint64)_sp1 & 0x7fffffffu, 0x7f800000u, _sp1, v_f32_sel_eq_f32_b(_sp1, 0.0f, _sp1, _sp1 * _rs1)); \
    float64 _sq2 = v_f32_sel_geq_u32_b((uint64)_sp2 & 0x7fffffffu, 0x7f800000u, _sp2, v_f32_sel_eq_f32_b(_sp2, 0.0f, _sp2, _sp2 * _rs2)); \
    float64 _sq3 = v_f32_sel_geq_u32_b((uint64)_sp3 & 0x7fffffffu, 0x7f800000u, _sp3, v_f32_sel_eq_f32_b(_sp3, 0.0f, _sp3, _sp3 * _rs3)); \
    (o0) = v_f32_sel_less_f32_b((x0), -30.0f, _e0, _sq0);                                         \
    (o1) = v_f32_sel_less_f32_b((x1), -30.0f, _e1, _sq1);                                         \
    (o2) = v_f32_sel_less_f32_b((x2), -30.0f, _e2, _sq2);                                         \
    (o3) = v_f32_sel_less_f32_b((x3), -30.0f, _e3, _sq3);                                         \
  } while (0)

#endif
