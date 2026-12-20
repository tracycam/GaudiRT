// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT MoE router Top-K with softmax, sigmoid or sqrtsoftplus scoring and optional
// routing bias + renormalization. Supports both float32 and bf16 logits generically for E <= 2048.
// Uses 4-row SIMD-packed reductions (pack4_reduce_*) for E <= 512 to eliminate 66-cycle per-row
// reduction stalls and saturate Gaudi2's 4-cycle VPU pipeline.
#include "tpc_math_safe.h"

// 4-way VPU-interleaved exact tpc_exp_f32_safe (fills 4-cycle FMA pipe with 0 NOPs).
#define ROUTER_EXP_SAFE_QUAD(x0, x1, x2, x3, o0, o1, o2, o3)                                      \
  do {                                                                                            \
    float64 _xc0 = v_f32_min_b(v_f32_max_b((x0), -87.33654475f), 88.37626266f);                   \
    float64 _xc1 = v_f32_min_b(v_f32_max_b((x1), -87.33654475f), 88.37626266f);                   \
    float64 _xc2 = v_f32_min_b(v_f32_max_b((x2), -87.33654475f), 88.37626266f);                   \
    float64 _xc3 = v_f32_min_b(v_f32_max_b((x3), -87.33654475f), 88.37626266f);                   \
    int64 _n0 = v_convert_f32_to_i32_b(_xc0 * TPC_LOG2E_F32, SW_RHNE);                            \
    int64 _n1 = v_convert_f32_to_i32_b(_xc1 * TPC_LOG2E_F32, SW_RHNE);                            \
    int64 _n2 = v_convert_f32_to_i32_b(_xc2 * TPC_LOG2E_F32, SW_RHNE);                            \
    int64 _n3 = v_convert_f32_to_i32_b(_xc3 * TPC_LOG2E_F32, SW_RHNE);                            \
    float64 _nf0 = v_convert_i32_to_f32_b(_n0, SW_RHNE);                                          \
    float64 _nf1 = v_convert_i32_to_f32_b(_n1, SW_RHNE);                                          \
    float64 _nf2 = v_convert_i32_to_f32_b(_n2, SW_RHNE);                                          \
    float64 _nf3 = v_convert_i32_to_f32_b(_n3, SW_RHNE);                                          \
    float64 _r0 = v_f32_mac_b(_nf0, -TPC_LN2_HI_F32, _xc0, 0);                                    \
    float64 _r1 = v_f32_mac_b(_nf1, -TPC_LN2_HI_F32, _xc1, 0);                                    \
    float64 _r2 = v_f32_mac_b(_nf2, -TPC_LN2_HI_F32, _xc2, 0);                                    \
    float64 _r3 = v_f32_mac_b(_nf3, -TPC_LN2_HI_F32, _xc3, 0);                                    \
    _r0 = v_f32_mac_b(_nf0, -TPC_LN2_LO_F32, _r0, 0);                                             \
    _r1 = v_f32_mac_b(_nf1, -TPC_LN2_LO_F32, _r1, 0);                                             \
    _r2 = v_f32_mac_b(_nf2, -TPC_LN2_LO_F32, _r2, 0);                                             \
    _r3 = v_f32_mac_b(_nf3, -TPC_LN2_LO_F32, _r3, 0);                                             \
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

#define ROUTER_RCP_NONNEG_QUAD(x0, x1, x2, x3, o0, o1, o2, o3)                                    \
  do {                                                                                            \
    float64 _sf0 = v_f32_sel_grt_f32_b((x0), 0.0f, (x0), 1.0f);                                   \
    float64 _sf1 = v_f32_sel_grt_f32_b((x1), 0.0f, (x1), 1.0f);                                   \
    float64 _sf2 = v_f32_sel_grt_f32_b((x2), 0.0f, (x2), 1.0f);                                   \
    float64 _sf3 = v_f32_sel_grt_f32_b((x3), 0.0f, (x3), 1.0f);                                   \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf0);                           \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf1);                           \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf2);                           \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_sf3);                           \
    _y0 = v_f32_mac_b(_y0, 1.0f - _sf0 * _y0, _y0, 0);                                            \
    _y1 = v_f32_mac_b(_y1, 1.0f - _sf1 * _y1, _y1, 0);                                            \
    _y2 = v_f32_mac_b(_y2, 1.0f - _sf2 * _y2, _y2, 0);                                            \
    _y3 = v_f32_mac_b(_y3, 1.0f - _sf3 * _y3, _y3, 0);                                            \
    _y0 = v_f32_mac_b(_y0, 1.0f - _sf0 * _y0, _y0, 0);                                            \
    _y1 = v_f32_mac_b(_y1, 1.0f - _sf1 * _y1, _y1, 0);                                            \
    _y2 = v_f32_mac_b(_y2, 1.0f - _sf2 * _y2, _y2, 0);                                            \
    _y3 = v_f32_mac_b(_y3, 1.0f - _sf3 * _y3, _y3, 0);                                            \
    _y0 = v_f32_mac_b(_y0, 1.0f - _sf0 * _y0, _y0, 0);                                            \
    _y1 = v_f32_mac_b(_y1, 1.0f - _sf1 * _y1, _y1, 0);                                            \
    _y2 = v_f32_mac_b(_y2, 1.0f - _sf2 * _y2, _y2, 0);                                            \
    _y3 = v_f32_mac_b(_y3, 1.0f - _sf3 * _y3, _y3, 0);                                            \
    (o0) = v_f32_sel_grt_f32_b((x0), 0.0f, _y0, 0.0f);                                            \
    (o1) = v_f32_sel_grt_f32_b((x1), 0.0f, _y1, 0.0f);                                            \
    (o2) = v_f32_sel_grt_f32_b((x2), 0.0f, _y2, 0.0f);                                            \
    (o3) = v_f32_sel_grt_f32_b((x3), 0.0f, _y3, 0.0f);                                            \
  } while (0)

#define ROUTER_SIGMOID_QUAD(x0, x1, x2, x3, o0, o1, o2, o3)                                       \
  do {                                                                                            \
    uint64 _xa0 = (uint64)(x0) & 0x7fffffffu, _xa1 = (uint64)(x1) & 0x7fffffffu;                  \
    uint64 _xa2 = (uint64)(x2) & 0x7fffffffu, _xa3 = (uint64)(x3) & 0x7fffffffu;                  \
    float64 _e0, _e1, _e2, _e3, _i0, _i1, _i2, _i3;                                               \
    ROUTER_EXP_SAFE_QUAD(-(float64)_xa0, -(float64)_xa1, -(float64)_xa2, -(float64)_xa3,          \
                         _e0, _e1, _e2, _e3);                                                     \
    ROUTER_RCP_NONNEG_QUAD(1.0f + _e0, 1.0f + _e1, 1.0f + _e2, 1.0f + _e3, _i0, _i1, _i2, _i3);   \
    float64 _r0 = v_f32_sel_geq_f32_b((x0), 0.0f, _i0, _e0 * _i0);                                \
    float64 _r1 = v_f32_sel_geq_f32_b((x1), 0.0f, _i1, _e1 * _i1);                                \
    float64 _r2 = v_f32_sel_geq_f32_b((x2), 0.0f, _i2, _e2 * _i2);                                \
    float64 _r3 = v_f32_sel_geq_f32_b((x3), 0.0f, _i3, _e3 * _i3);                                \
    (o0) = v_f32_sel_grt_u32_b(_xa0, 0x7f800000u, (x0), _r0);                                     \
    (o1) = v_f32_sel_grt_u32_b(_xa1, 0x7f800000u, (x1), _r1);                                     \
    (o2) = v_f32_sel_grt_u32_b(_xa2, 0x7f800000u, (x2), _r2);                                     \
    (o3) = v_f32_sel_grt_u32_b(_xa3, 0x7f800000u, (x3), _r3);                                     \
  } while (0)

#define ROUTER_SQRTSOFTPLUS_QUAD(x0, x1, x2, x3, o0, o1, o2, o3)                                  \
  do {                                                                                            \
    float64 _ea0 = v_f32_sel_less_f32_b((x0), -30.0f, 0.5f * (x0), -v_f32_abs_b(x0));             \
    float64 _ea1 = v_f32_sel_less_f32_b((x1), -30.0f, 0.5f * (x1), -v_f32_abs_b(x1));             \
    float64 _ea2 = v_f32_sel_less_f32_b((x2), -30.0f, 0.5f * (x2), -v_f32_abs_b(x2));             \
    float64 _ea3 = v_f32_sel_less_f32_b((x3), -30.0f, 0.5f * (x3), -v_f32_abs_b(x3));             \
    float64 _e0, _e1, _e2, _e3, _r0, _r1, _r2, _r3;                                               \
    ROUTER_EXP_SAFE_QUAD(_ea0, _ea1, _ea2, _ea3, _e0, _e1, _e2, _e3);                             \
    ROUTER_RCP_NONNEG_QUAD(2.0f + _e0, 2.0f + _e1, 2.0f + _e2, 2.0f + _e3, _r0, _r1, _r2, _r3);   \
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
    _rs0 = _rs0 * v_f32_mac_b(-_h0 * _rs0, _rs0, 1.5f, 0);                                        \
    _rs1 = _rs1 * v_f32_mac_b(-_h1 * _rs1, _rs1, 1.5f, 0);                                        \
    _rs2 = _rs2 * v_f32_mac_b(-_h2 * _rs2, _rs2, 1.5f, 0);                                        \
    _rs3 = _rs3 * v_f32_mac_b(-_h3 * _rs3, _rs3, 1.5f, 0);                                        \
    _rs0 = _rs0 * v_f32_mac_b(-_h0 * _rs0, _rs0, 1.5f, 0);                                        \
    _rs1 = _rs1 * v_f32_mac_b(-_h1 * _rs1, _rs1, 1.5f, 0);                                        \
    _rs2 = _rs2 * v_f32_mac_b(-_h2 * _rs2, _rs2, 1.5f, 0);                                        \
    _rs3 = _rs3 * v_f32_mac_b(-_h3 * _rs3, _rs3, 1.5f, 0);                                        \
    _rs0 = _rs0 * v_f32_mac_b(-_h0 * _rs0, _rs0, 1.5f, 0);                                        \
    _rs1 = _rs1 * v_f32_mac_b(-_h1 * _rs1, _rs1, 1.5f, 0);                                        \
    _rs2 = _rs2 * v_f32_mac_b(-_h2 * _rs2, _rs2, 1.5f, 0);                                        \
    _rs3 = _rs3 * v_f32_mac_b(-_h3 * _rs3, _rs3, 1.5f, 0);                                        \
    _rs0 = _rs0 * v_f32_mac_b(-_h0 * _rs0, _rs0, 1.5f, 0);                                        \
    _rs1 = _rs1 * v_f32_mac_b(-_h1 * _rs1, _rs1, 1.5f, 0);                                        \
    _rs2 = _rs2 * v_f32_mac_b(-_h2 * _rs2, _rs2, 1.5f, 0);                                        \
    _rs3 = _rs3 * v_f32_mac_b(-_h3 * _rs3, _rs3, 1.5f, 0);                                        \
    float64 _sq0 = v_f32_sel_eq_f32_b(_sp0, 0.0f, _sp0, _sp0 * _rs0);                             \
    float64 _sq1 = v_f32_sel_eq_f32_b(_sp1, 0.0f, _sp1, _sp1 * _rs1);                             \
    float64 _sq2 = v_f32_sel_eq_f32_b(_sp2, 0.0f, _sp2, _sp2 * _rs2);                             \
    float64 _sq3 = v_f32_sel_eq_f32_b(_sp3, 0.0f, _sp3, _sp3 * _rs3);                             \
    _sq0 = v_f32_sel_geq_u32_b((uint64)_sp0 & 0x7fffffffu, 0x7f800000u, _sp0, _sq0);              \
    _sq1 = v_f32_sel_geq_u32_b((uint64)_sp1 & 0x7fffffffu, 0x7f800000u, _sp1, _sq1);              \
    _sq2 = v_f32_sel_geq_u32_b((uint64)_sp2 & 0x7fffffffu, 0x7f800000u, _sp2, _sq2);              \
    _sq3 = v_f32_sel_geq_u32_b((uint64)_sp3 & 0x7fffffffu, 0x7f800000u, _sp3, _sq3);              \
    (o0) = v_f32_sel_less_f32_b((x0), -30.0f, _e0, _sq0);                                         \
    (o1) = v_f32_sel_less_f32_b((x1), -30.0f, _e1, _sq1);                                         \
    (o2) = v_f32_sel_less_f32_b((x2), -30.0f, _e2, _sq2);                                         \
    (o3) = v_f32_sel_less_f32_b((x3), -30.0f, _e3, _sq3);                                         \
  } while (0)

// 4-row SIMD-packed full-vector reductions (returns DG0=r0, DG1=r1, DG2=r2, DG3=r3 replicated
// across all 16 lanes of each dual-group -> 3x-4x fewer NOP cycles than 4x v_*_reduce_nolut_*).
#define ROUTER_SW_ALL_G (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | \
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 pack4_reduce_max_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                           uchar256 m4, uchar256 m2, uchar256 m1) {
  s0 = v_f32_max_b(s0, v_f32_mov_dual_group_all_b(s0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s1 = v_f32_max_b(s1, v_f32_mov_dual_group_all_b(s1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s2 = v_f32_max_b(s2, v_f32_mov_dual_group_all_b(s2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s3 = v_f32_max_b(s3, v_f32_mov_dual_group_all_b(s3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  s0 = v_f32_max_b(s0, v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  s1 = v_f32_max_b(s1, v_f32_mov_dual_group_all_b(s1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  s2 = v_f32_max_b(s2, v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  s3 = v_f32_max_b(s3, v_f32_mov_dual_group_all_b(s3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  float64 p = s0;
  p = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), p);
  p = v_f32_mov_dual_group_all_b(s2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p);
  p = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p);
  p = v_f32_max_b(p, v_f32_mov_group_b(p, 0xffffffff, ROUTER_SW_ALL_G, 0));
  p = v_f32_max_b(p, v_f32_shuffle_b(p, m4, 0, 0));
  p = v_f32_max_b(p, v_f32_shuffle_b(p, m2, 0, 0));
  p = v_f32_max_b(p, v_f32_shuffle_b(p, m1, 0, 0));
  return p;
}

static inline float64 pack4_reduce_add_f32(float64 s0, float64 s1, float64 s2, float64 s3,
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
  p = p + v_f32_mov_group_b(p, 0xffffffff, ROUTER_SW_ALL_G, 0);
  p = p + v_f32_shuffle_b(p, m4, 0, 0);
  p = p + v_f32_shuffle_b(p, m2, 0, 0);
  p = p + v_f32_shuffle_b(p, m1, 0, 0);
  return p;
}

static inline int64 pack4_reduce_min_i32(int64 s0, int64 s1, int64 s2, int64 s3,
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
  p = v_i32_min_b(p, (int64)v_f32_mov_group_b((float64)p, 0xffffffff, ROUTER_SW_ALL_G, 0));
  p = v_i32_min_b(p, (int64)v_f32_shuffle_b((float64)p, m4, 0, 0));
  p = v_i32_min_b(p, (int64)v_f32_shuffle_b((float64)p, m2, 0, 0));
  p = v_i32_min_b(p, (int64)v_f32_shuffle_b((float64)p, m1, 0, 0));
  return p;
}

#define UNPACK_DG4_F32(p, r0, r1, r2, r3)                                                         \
  do {                                                                                            \
    (r0) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);         \
    (r1) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);         \
    (r2) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);         \
    (r3) = v_f32_mov_dual_group_all_b((p), 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);         \
  } while (0)

#define UNPACK_DG4_I32(p, r0, r1, r2, r3)                                                         \
  do {                                                                                            \
    (r0) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    (r1) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    (r2) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0); \
    (r3) = (int64)v_f32_mov_dual_group_all_b((float64)(p), 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0); \
  } while (0)

static inline float64 router_sqrtsoftplus_f32(float64 x) {
  float64 exp_arg = v_f32_sel_less_f32_b(x, -30.0f, 0.5f * x, -v_f32_abs_b(x));
  float64 e = tpc_exp_f32_safe(exp_arg);
  float64 lp = tpc_log1p_unit_f32_safe(e);
  float64 sp = v_f32_sel_grt_f32_b(x, 20.0f, x, v_f32_max_b(x, 0.0f) + lp);
  float64 reg = tpc_sqrt_f32_safe(sp);
  return v_f32_sel_less_f32_b(x, -30.0f, e, reg);
}

static inline float64 router_load_full(tensor logits, int col, int row) {
  int5 pos = {col, row, 0, 0, 0};
#ifdef MOE_TOPK_BF16
  return convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_partial_b(pos, logits, 63, 0), SW_LINEAR).v1;
#else
  return v_f32_ld_tnsr_b(pos, logits);
#endif
}

static inline float64 router_load_partial(tensor logits, int col, int row, char cnt) {
  int5 pos = {col, row, 0, 0, 0};
#ifdef MOE_TOPK_BF16
  return convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_partial_b(pos, logits, cnt, 0), SW_LINEAR).v1;
#else
  return v_f32_ld_tnsr_partial_b(pos, logits, cnt, 0);
#endif
}

void main(tensor logits, tensor correction_bias, tensor topk_weights, tensor topk_ids,
#ifdef MOE_TOPK_FUSE_GROUP_T1
          tensor group_meta, tensor pair_map,
#else
          tensor valid_rows_buf,
#endif
          int top_k, int scoring_mode, int renormalize, int has_bias, float routed_scale
#ifdef MOE_TOPK_FUSE_GROUP_T1
          , int local_begin, int local_experts
#else
          , int valid_rows_mode
#endif
          ) {
  const int num_experts = get_dim_size(logits, 0);
  const int rows = get_dim_size(logits, 1);
  const int full_chunks = num_experts >> 6;
  const int tail = num_experts & 63;
  const int num_chunks = full_chunks + (tail != 0 ? 1 : 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0];
  const int r_end = s_i32_min(end[0], rows);
  if (r_begin >= r_end) return;

  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const float neg_inf = -1.0f / 0.0f;
  const char out_cnt = (char)(top_k - 1);
#ifndef MOE_TOPK_FUSE_GROUP_T1
  int eff_rows = rows;
  if (valid_rows_mode != 0) {
    const int lo = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, valid_rows_buf));
    if (valid_rows_mode == 1) {
      eff_rows = s_i32_max(0, s_i32_min(rows, lo));
    } else {
      const int hi = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, valid_rows_buf));
      if (hi < 0) {
        eff_rows = 0;
      } else if (hi == 0 && lo >= 0 && lo < rows) {
        eff_rows = lo;
      }
    }
  }
#else
  const int eff_rows = rows;
#endif

  // 24 KiB VLM (0 SFUs -> 64 KiB VLM):
  //   - For E <= 512 (num_chunks <= 8): choice_vlm[32] & weight_vlm[32] hold 4 rows x 8 chunks!
  //   - For 512 < E <= 2048: choice_vlm[32] & weight_vlm[32] hold 1 row x 32 chunks!
  float64 choice_vlm[32];
  float64 weight_vlm[32];
  float64 bias_vlm[32];

  // Hoist correction_bias load once per core across all assigned rows.
  if (has_bias != 0 && r_begin < eff_rows) {
    for (int c = 0; c < full_chunks; ++c) {
      bias_vlm[c] = v_f32_ld_tnsr_b((int5){c * 64, 0, 0, 0, 0}, correction_bias);
    }
    if (tail != 0) {
      bias_vlm[full_chunks] = v_f32_ld_tnsr_partial_b(
          (int5){full_chunks * 64, 0, 0, 0, 0}, correction_bias, (char)(tail - 1), 0);
    }
  }

  const int need_weight_lookup = (has_bias != 0 || scoring_mode == 0);
  int row = r_begin;

#ifndef MOE_TOPK_FUSE_GROUP_T1
  // Generic 4-row SIMD-packed fast path for ALL E <= 512 (covers E=64..512, all 3 scoring modes).
  const int active_end = s_i32_min(r_end, eff_rows);
  if (num_chunks <= 8 && (active_end - row) >= 4) {
    const uint64 lane_in_g = lid & 7u;
    const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);

    for (; row + 4 <= active_end; row += 4) {
      if (scoring_mode == 0) {
        float64 mx0 = neg_inf, mx1 = neg_inf, mx2 = neg_inf, mx3 = neg_inf;
        for (int c = 0; c < num_chunks; ++c) {
          const int col = c * 64;
          float64 x0, x1, x2, x3;
          if (c < full_chunks) {
            x0 = router_load_full(logits, col, row + 0);
            x1 = router_load_full(logits, col, row + 1);
            x2 = router_load_full(logits, col, row + 2);
            x3 = router_load_full(logits, col, row + 3);
          } else {
            const char cnt = (char)(tail - 1);
            x0 = v_f32_sel_less_i32_b(lane, tail, router_load_partial(logits, col, row + 0, cnt), neg_inf);
            x1 = v_f32_sel_less_i32_b(lane, tail, router_load_partial(logits, col, row + 1, cnt), neg_inf);
            x2 = v_f32_sel_less_i32_b(lane, tail, router_load_partial(logits, col, row + 2, cnt), neg_inf);
            x3 = v_f32_sel_less_i32_b(lane, tail, router_load_partial(logits, col, row + 3, cnt), neg_inf);
          }
          weight_vlm[c] = x0; weight_vlm[8 + c] = x1;
          weight_vlm[16 + c] = x2; weight_vlm[24 + c] = x3;
          mx0 = v_f32_max_b(mx0, x0); mx1 = v_f32_max_b(mx1, x1);
          mx2 = v_f32_max_b(mx2, x2); mx3 = v_f32_max_b(mx3, x3);
        }
        float64 rmp = pack4_reduce_max_f32(mx0, mx1, mx2, mx3, m4, m2, m1);
        rmp = v_f32_sel_leq_f32_b(rmp, -3.4e38f, 0.0f, rmp);
        float64 sm0, sm1, sm2, sm3;
        UNPACK_DG4_F32(rmp, sm0, sm1, sm2, sm3);

        float64 su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
        for (int c = 0; c < num_chunks; ++c) {
          float64 x0 = weight_vlm[c], x1 = weight_vlm[8 + c];
          float64 x2 = weight_vlm[16 + c], x3 = weight_vlm[24 + c];
          float64 e0, e1, e2, e3;
          ROUTER_EXP_SAFE_QUAD(x0 - sm0, x1 - sm1, x2 - sm2, x3 - sm3, e0, e1, e2, e3);
          if (c == full_chunks) {
            e0 = v_f32_sel_less_i32_b(lane, tail, e0, 0.0f);
            e1 = v_f32_sel_less_i32_b(lane, tail, e1, 0.0f);
            e2 = v_f32_sel_less_i32_b(lane, tail, e2, 0.0f);
            e3 = v_f32_sel_less_i32_b(lane, tail, e3, 0.0f);
          }
          if (has_bias == 0) {
            choice_vlm[c] = x0; choice_vlm[8 + c] = x1;
            choice_vlm[16 + c] = x2; choice_vlm[24 + c] = x3;
          }
          weight_vlm[c] = e0; weight_vlm[8 + c] = e1;
          weight_vlm[16 + c] = e2; weight_vlm[24 + c] = e3;
          su0 = su0 + e0; su1 = su1 + e1; su2 = su2 + e2; su3 = su3 + e3;
        }
        float64 invp = tpc_rcp_nonneg_f32(pack4_reduce_add_f32(su0, su1, su2, su3, m4, m2, m1) + 1e-20f);
        float64 is0, is1, is2, is3;
        UNPACK_DG4_F32(invp, is0, is1, is2, is3);
        for (int c = 0; c < num_chunks; ++c) {
          float64 p0 = weight_vlm[c] * is0, p1 = weight_vlm[8 + c] * is1;
          float64 p2 = weight_vlm[16 + c] * is2, p3 = weight_vlm[24 + c] * is3;
          weight_vlm[c] = p0; weight_vlm[8 + c] = p1;
          weight_vlm[16 + c] = p2; weight_vlm[24 + c] = p3;
          if (has_bias != 0) {
            float64 bv = bias_vlm[c];
            float64 c0 = p0 + bv, c1 = p1 + bv, c2 = p2 + bv, c3 = p3 + bv;
            if (c == full_chunks) {
              c0 = v_f32_sel_less_i32_b(lane, tail, c0, neg_inf);
              c1 = v_f32_sel_less_i32_b(lane, tail, c1, neg_inf);
              c2 = v_f32_sel_less_i32_b(lane, tail, c2, neg_inf);
              c3 = v_f32_sel_less_i32_b(lane, tail, c3, neg_inf);
            }
            choice_vlm[c] = c0; choice_vlm[8 + c] = c1;
            choice_vlm[16 + c] = c2; choice_vlm[24 + c] = c3;
          }
        }
      } else {
        for (int c = 0; c < num_chunks; ++c) {
          const int col = c * 64;
          float64 x0, x1, x2, x3;
          if (c < full_chunks) {
            x0 = router_load_full(logits, col, row + 0);
            x1 = router_load_full(logits, col, row + 1);
            x2 = router_load_full(logits, col, row + 2);
            x3 = router_load_full(logits, col, row + 3);
          } else {
            const char cnt = (char)(tail - 1);
            x0 = router_load_partial(logits, col, row + 0, cnt);
            x1 = router_load_partial(logits, col, row + 1, cnt);
            x2 = router_load_partial(logits, col, row + 2, cnt);
            x3 = router_load_partial(logits, col, row + 3, cnt);
          }
          float64 s0, s1, s2, s3;
          if (scoring_mode == 1) {
            ROUTER_SIGMOID_QUAD(x0, x1, x2, x3, s0, s1, s2, s3);
          } else {
            ROUTER_SQRTSOFTPLUS_QUAD(x0, x1, x2, x3, s0, s1, s2, s3);
          }
          if (c == full_chunks) {
            s0 = v_f32_sel_less_i32_b(lane, tail, s0, 0.0f);
            s1 = v_f32_sel_less_i32_b(lane, tail, s1, 0.0f);
            s2 = v_f32_sel_less_i32_b(lane, tail, s2, 0.0f);
            s3 = v_f32_sel_less_i32_b(lane, tail, s3, 0.0f);
          }
          if (has_bias != 0) {
            float64 bv = bias_vlm[c];
            weight_vlm[c] = s0; weight_vlm[8 + c] = s1;
            weight_vlm[16 + c] = s2; weight_vlm[24 + c] = s3;
            float64 c0 = s0 + bv, c1 = s1 + bv, c2 = s2 + bv, c3 = s3 + bv;
            if (c == full_chunks) {
              c0 = v_f32_sel_less_i32_b(lane, tail, c0, neg_inf);
              c1 = v_f32_sel_less_i32_b(lane, tail, c1, neg_inf);
              c2 = v_f32_sel_less_i32_b(lane, tail, c2, neg_inf);
              c3 = v_f32_sel_less_i32_b(lane, tail, c3, neg_inf);
            }
            choice_vlm[c] = c0; choice_vlm[8 + c] = c1;
            choice_vlm[16 + c] = c2; choice_vlm[24 + c] = c3;
          } else {
            if (c == full_chunks) {
              s0 = v_f32_sel_less_i32_b(lane, tail, s0, neg_inf);
              s1 = v_f32_sel_less_i32_b(lane, tail, s1, neg_inf);
              s2 = v_f32_sel_less_i32_b(lane, tail, s2, neg_inf);
              s3 = v_f32_sel_less_i32_b(lane, tail, s3, neg_inf);
            }
            choice_vlm[c] = s0; choice_vlm[8 + c] = s1;
            choice_vlm[16 + c] = s2; choice_vlm[24 + c] = s3;
          }
        }
      }

      float64 ow0 = 0.0f, ow1 = 0.0f, ow2 = 0.0f, ow3 = 0.0f;
      int64 oi0 = 0, oi1 = 0, oi2 = 0, oi3 = 0;
      int64 pw0 = -1, pw1 = -1, pw2 = -1, pw3 = -1;

      for (int t = 0; t < top_k; ++t) {
        float64 bv0 = choice_vlm[0], bv1 = choice_vlm[8], bv2 = choice_vlm[16], bv3 = choice_vlm[24];
        if (t > 0) {
          bv0 = v_f32_sel_eq_i32_b(lane, pw0, neg_inf, bv0);
          bv1 = v_f32_sel_eq_i32_b(lane, pw1, neg_inf, bv1);
          bv2 = v_f32_sel_eq_i32_b(lane, pw2, neg_inf, bv2);
          bv3 = v_f32_sel_eq_i32_b(lane, pw3, neg_inf, bv3);
          choice_vlm[0] = bv0; choice_vlm[8] = bv1;
          choice_vlm[16] = bv2; choice_vlm[24] = bv3;
        }
        int64 bi0 = lane, bi1 = lane, bi2 = lane, bi3 = lane;
        for (int c = 1; c < num_chunks; ++c) {
          float64 v0 = choice_vlm[c], v1 = choice_vlm[8 + c];
          float64 v2 = choice_vlm[16 + c], v3 = choice_vlm[24 + c];
          int64 idx = lane + (c * 64);
          if (t > 0) {
            v0 = v_f32_sel_eq_i32_b(idx, pw0, neg_inf, v0);
            v1 = v_f32_sel_eq_i32_b(idx, pw1, neg_inf, v1);
            v2 = v_f32_sel_eq_i32_b(idx, pw2, neg_inf, v2);
            v3 = v_f32_sel_eq_i32_b(idx, pw3, neg_inf, v3);
            choice_vlm[c] = v0; choice_vlm[8 + c] = v1;
            choice_vlm[16 + c] = v2; choice_vlm[24 + c] = v3;
          }
          bi0 = v_i32_sel_grt_f32_b(v0, bv0, idx, bi0); bv0 = v_f32_max_b(bv0, v0);
          bi1 = v_i32_sel_grt_f32_b(v1, bv1, idx, bi1); bv1 = v_f32_max_b(bv1, v1);
          bi2 = v_i32_sel_grt_f32_b(v2, bv2, idx, bi2); bv2 = v_f32_max_b(bv2, v2);
          bi3 = v_i32_sel_grt_f32_b(v3, bv3, idx, bi3); bv3 = v_f32_max_b(bv3, v3);
        }

        float64 maxp = pack4_reduce_max_f32(bv0, bv1, bv2, bv3, m4, m2, m1);
        float64 mx0, mx1, mx2, mx3;
        UNPACK_DG4_F32(maxp, mx0, mx1, mx2, mx3);

        int64 c0 = v_i32_sel_eq_f32_b(bv0, mx0, bi0, 0x7fffffff);
        int64 c1 = v_i32_sel_eq_f32_b(bv1, mx1, bi1, 0x7fffffff);
        int64 c2 = v_i32_sel_eq_f32_b(bv2, mx2, bi2, 0x7fffffff);
        int64 c3 = v_i32_sel_eq_f32_b(bv3, mx3, bi3, 0x7fffffff);
        int64 winp = pack4_reduce_min_i32(c0, c1, c2, c3, m4, m2, m1);
        UNPACK_DG4_I32(winp, pw0, pw1, pw2, pw3);

        float64 ww0, ww1, ww2, ww3;
        if (need_weight_lookup == 0) {
          ww0 = v_f32_sel_less_i32_b(pw0, num_experts, mx0, 0.0f);
          ww1 = v_f32_sel_less_i32_b(pw1, num_experts, mx1, 0.0f);
          ww2 = v_f32_sel_less_i32_b(pw2, num_experts, mx2, 0.0f);
          ww3 = v_f32_sel_less_i32_b(pw3, num_experts, mx3, 0.0f);
        } else {
          float64 hw0 = 0.0f, hw1 = 0.0f, hw2 = 0.0f, hw3 = 0.0f;
          for (int c = 0; c < num_chunks; ++c) {
            int64 idx = lane + (c * 64);
            hw0 = v_f32_sel_eq_i32_b(idx, pw0, weight_vlm[c], hw0);
            hw1 = v_f32_sel_eq_i32_b(idx, pw1, weight_vlm[8 + c], hw1);
            hw2 = v_f32_sel_eq_i32_b(idx, pw2, weight_vlm[16 + c], hw2);
            hw3 = v_f32_sel_eq_i32_b(idx, pw3, weight_vlm[24 + c], hw3);
          }
          float64 wwp = pack4_reduce_add_f32(hw0, hw1, hw2, hw3, m4, m2, m1);
          UNPACK_DG4_F32(wwp, ww0, ww1, ww2, ww3);
        }

        ow0 = v_f32_sel_eq_i32_b(lane, t, ww0, ow0);
        ow1 = v_f32_sel_eq_i32_b(lane, t, ww1, ow1);
        ow2 = v_f32_sel_eq_i32_b(lane, t, ww2, ow2);
        ow3 = v_f32_sel_eq_i32_b(lane, t, ww3, ow3);
        oi0 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw0, num_experts, pw0, 0), oi0);
        oi1 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw1, num_experts, pw1, 0), oi1);
        oi2 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw2, num_experts, pw2, 0), oi2);
        oi3 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw3, num_experts, pw3, 0), oi3);
      }

      if (renormalize != 0) {
        float64 sump = pack4_reduce_add_f32(ow0, ow1, ow2, ow3, m4, m2, m1);
        float64 sc_p = routed_scale * tpc_rcp_nonneg_f32(sump + 1e-20f);
        float64 s0, s1, s2, s3;
        UNPACK_DG4_F32(sc_p, s0, s1, s2, s3);
        ow0 = ow0 * s0; ow1 = ow1 * s1; ow2 = ow2 * s2; ow3 = ow3 * s3;
      } else {
        ow0 = ow0 * routed_scale; ow1 = ow1 * routed_scale;
        ow2 = ow2 * routed_scale; ow3 = ow3 * routed_scale;
      }

      v_f32_st_tnsr_partial((int5){0, row + 0, 0, 0, 0}, topk_weights, ow0, out_cnt, 0);
      v_f32_st_tnsr_partial((int5){0, row + 1, 0, 0, 0}, topk_weights, ow1, out_cnt, 0);
      v_f32_st_tnsr_partial((int5){0, row + 2, 0, 0, 0}, topk_weights, ow2, out_cnt, 0);
      v_f32_st_tnsr_partial((int5){0, row + 3, 0, 0, 0}, topk_weights, ow3, out_cnt, 0);
      v_i32_st_tnsr_partial((int5){0, row + 0, 0, 0, 0}, topk_ids, oi0, out_cnt, 0);
      v_i32_st_tnsr_partial((int5){0, row + 1, 0, 0, 0}, topk_ids, oi1, out_cnt, 0);
      v_i32_st_tnsr_partial((int5){0, row + 2, 0, 0, 0}, topk_ids, oi2, out_cnt, 0);
      v_i32_st_tnsr_partial((int5){0, row + 3, 0, 0, 0}, topk_ids, oi3, out_cnt, 0);
    }
  }
#endif

  // General 1-row tail & large-E (512 < E <= 2048) / T1-fused path.
  for (; row < r_end; ++row) {
#ifndef MOE_TOPK_FUSE_GROUP_T1
    if (row >= eff_rows) {
      int5 out_pos = {0, row, 0, 0, 0};
      v_f32_st_tnsr_partial(out_pos, topk_weights, (float64)0.0f, out_cnt, 0);
      v_i32_st_tnsr_partial(out_pos, topk_ids, (int64)(-1), out_cnt, 0);
      continue;
    }
#endif

    if (scoring_mode == 0) {
      float64 max_vec = neg_inf;
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        float64 xv;
        if (c < full_chunks) {
          xv = router_load_full(logits, col, row);
        } else {
          xv = v_f32_sel_less_i32_b(
              lane, tail, router_load_partial(logits, col, row, (char)(tail - 1)), neg_inf);
        }
        weight_vlm[c] = xv;
        max_vec = v_f32_max_b(max_vec, xv);
      }
      float64 row_max = v_f32_reduce_nolut_max(max_vec);
      float64 safe_max = v_f32_sel_leq_f32_b(row_max, -3.4e38f, 0.0f, row_max);

      float64 sum_vec = 0.0f;
      for (int c = 0; c < num_chunks; ++c) {
        float64 xv = weight_vlm[c];
        float64 e = tpc_exp_f32_safe(xv - safe_max);
        if (c == full_chunks) e = v_f32_sel_less_i32_b(lane, tail, e, 0.0f);
        if (has_bias == 0) choice_vlm[c] = xv;
        weight_vlm[c] = e;
        sum_vec = sum_vec + e;
      }
      float64 inv_sum = tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(sum_vec) + 1e-20f);
      for (int c = 0; c < num_chunks; ++c) {
        float64 probs = weight_vlm[c] * inv_sum;
        weight_vlm[c] = probs;
        if (has_bias != 0) {
          float64 ch = probs + bias_vlm[c];
          if (c == full_chunks) ch = v_f32_sel_less_i32_b(lane, tail, ch, neg_inf);
          choice_vlm[c] = ch;
        }
      }
    } else {
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        float64 x = (c < full_chunks)
            ? router_load_full(logits, col, row)
            : router_load_partial(logits, col, row, (char)(tail - 1));
        float64 s = (scoring_mode == 1) ? tpc_sigmoid_f32_safe(x) : router_sqrtsoftplus_f32(x);
        if (c == full_chunks) s = v_f32_sel_less_i32_b(lane, tail, s, 0.0f);
        if (has_bias != 0) {
          weight_vlm[c] = s;
          float64 ch = s + bias_vlm[c];
          if (c == full_chunks) ch = v_f32_sel_less_i32_b(lane, tail, ch, neg_inf);
          choice_vlm[c] = ch;
        } else {
          if (c == full_chunks) s = v_f32_sel_less_i32_b(lane, tail, s, neg_inf);
          choice_vlm[c] = s;
        }
      }
    }

    float64 out_w = 0.0f;
    int64 out_id = 0;
#ifdef MOE_TOPK_FUSE_GROUP_T1
    int64 pm_vec = (int64)(-1);
#endif
    int64 prev_win = (int64)(-1);
    for (int t = 0; t < top_k; ++t) {
      float64 best_val = choice_vlm[0];
      if (t > 0) {
        best_val = v_f32_sel_eq_i32_b(lane, prev_win, neg_inf, best_val);
        choice_vlm[0] = best_val;
      }
      int64 best_idx = lane;
      for (int c = 1; c < num_chunks; ++c) {
        float64 v = choice_vlm[c];
        int64 idx = lane + (c * 64);
        if (t > 0) {
          v = v_f32_sel_eq_i32_b(idx, prev_win, neg_inf, v);
          choice_vlm[c] = v;
        }
        best_idx = v_i32_sel_grt_f32_b(v, best_val, idx, best_idx);
        best_val = v_f32_max_b(best_val, v);
      }

      float64 maximum = v_f32_reduce_nolut_max(best_val);
      int64 win_idx_v = v_i32_reduce_nolut_min(
          v_i32_sel_eq_f32_b(best_val, maximum, best_idx, 0x7fffffff));
      prev_win = win_idx_v;

      float64 win_w_v;
      if (need_weight_lookup == 0) {
        win_w_v = v_f32_sel_less_i32_b(win_idx_v, num_experts, maximum, 0.0f);
      } else {
        float64 hw = 0.0f;
        for (int c = 0; c < num_chunks; ++c) {
          hw = v_f32_sel_eq_i32_b(lane + (c * 64), win_idx_v, weight_vlm[c], hw);
        }
        win_w_v = v_f32_reduce_nolut_add(hw);
      }

      int64 fallback_idx = v_i32_sel_less_i32_b(win_idx_v, num_experts, win_idx_v, 0);
      out_w = v_f32_sel_eq_i32_b(lane, t, win_w_v, out_w);
      out_id = v_i32_sel_eq_i32_b(lane, t, fallback_idx, out_id);
#ifdef MOE_TOPK_FUSE_GROUP_T1
      if (row == 0) {
        const int64 le_v = fallback_idx - local_begin;
        const uint64 u_le = (uint64)le_v;
        const int64 loc_le  = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, le_v, -1);
        const int64 loc_cnt = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, 1, 0);
        const int64 loc_pm  = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, t, -1);
        pm_vec = v_i32_sel_eq_i32_b(lane, t, loc_pm, pm_vec);
        int64 gm = 0;
        gm = v_i32_sel_eq_i32_b(lane, 0, loc_le, gm);
        gm = v_i32_sel_eq_i32_b(lane, 1, loc_cnt, gm);
        gm = v_i32_sel_eq_i32_b(lane, 2, t, gm);
        gm = v_i32_sel_eq_i32_b(lane, 20, t, gm);
        if (t == 0) {
          gm = v_i32_sel_eq_i32_b(lane, 62, 1, gm);
          gm = v_i32_sel_eq_i32_b(lane, 63, top_k, gm);
        }
        v_i32_st_tnsr((int5){0, t, 0, 0, 0}, group_meta, gm);
      }
#endif
    }

    if (renormalize != 0) {
      float64 w_sum = v_f32_reduce_nolut_add(out_w);
      float64 inv_w = tpc_rcp_nonneg_f32(w_sum + 1e-20f);
      out_w = out_w * (routed_scale * inv_w);
    } else {
      out_w = out_w * routed_scale;
    }

    int5 out_pos = {0, row, 0, 0, 0};
    v_f32_st_tnsr_partial(out_pos, topk_weights, out_w, out_cnt, 0);
    v_i32_st_tnsr_partial(out_pos, topk_ids, out_id, out_cnt, 0);
#ifdef MOE_TOPK_FUSE_GROUP_T1
    if (row == 0) {
      v_i32_st_tnsr_partial(out_pos, pair_map, pm_vec, out_cnt, 0);
    }
#endif
  }
}
