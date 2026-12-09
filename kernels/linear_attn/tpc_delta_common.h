// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT DeltaRule vector helpers (4-row packed butterfly horizontal sum,
// full-128 and partial-K state row load/store, zero SFU LUTs).
#ifndef GAUDIRT_TPC_DELTA_COMMON_H
#define GAUDIRT_TPC_DELTA_COMMON_H

#include "tpc_math_safe.h"

// Full K==128 unconditional state row load/store (zero nested branches).
static inline float128 delta_load_state_k128(tensor ssm, int v_row, int hv, int slot) {
#ifdef DELTA_STATE_BF16
  bfloat128 bf = v_bf16_ld_tnsr_b((int5){0, v_row, hv, slot, 0}, ssm);
  return convert_bfloat128_to_float128(bf, SW_LINEAR);
#else
  float64 a = v_f32_ld_tnsr_b((int5){0, v_row, hv, slot, 0}, ssm);
  float64 b = v_f32_ld_tnsr_b((int5){64, v_row, hv, slot, 0}, ssm);
  return (float128){a, b};
#endif
}

static inline void delta_store_state_k128(tensor ssm, int v_row, int hv, int slot,
                                          float64 a, float64 b) {
#ifdef DELTA_STATE_BF16
  bfloat128 bf = convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE);
  v_bf16_st_tnsr((int5){0, v_row, hv, slot, 0}, ssm, bf);
#else
  v_f32_st_tnsr((int5){0, v_row, hv, slot, 0}, ssm, a);
  v_f32_st_tnsr((int5){64, v_row, hv, slot, 0}, ssm, b);
#endif
}

// General K in [1, 128] state row load/store (partial-only, zero full-vs-partial diamond).
static inline float128 delta_load_state_gen(tensor ssm, int v_row, int hv, int slot, int K,
                                            int64 lane) {
#ifdef DELTA_STATE_BF16
  bfloat128 bf = v_bf16_ld_tnsr_partial_b((int5){0, v_row, hv, slot, 0}, ssm, (char)(K - 1), 0);
  float128 r = convert_bfloat128_to_float128(bf, SW_LINEAR);
#else
  const int c0 = s_i32_min(64, K) - 1;
  float128 r;
  r.v1 = v_f32_ld_tnsr_partial_b((int5){0, v_row, hv, slot, 0}, ssm, (char)c0, 0);
  if (K > 64) {
    r.v2 = v_f32_ld_tnsr_partial_b((int5){64, v_row, hv, slot, 0}, ssm, (char)(K - 65), 0);
  } else {
    r.v2 = 0.0f;
  }
#endif
  if (K < 64) {
    r.v1 = v_f32_sel_less_i32_b(lane, K, r.v1, 0.0f);
    r.v2 = 0.0f;
  } else if (K < 128) {
    r.v2 = v_f32_sel_less_i32_b(lane, K - 64, r.v2, 0.0f);
  }
  return r;
}

static inline void delta_store_state_gen(tensor ssm, int v_row, int hv, int slot, int K,
                                         float64 a, float64 b) {
#ifdef DELTA_STATE_BF16
  bfloat128 bf = convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE);
  v_bf16_st_tnsr_partial((int5){0, v_row, hv, slot, 0}, ssm, bf, (char)(K - 1), 0);
#else
  const int c0 = s_i32_min(64, K) - 1;
  v_f32_st_tnsr_partial((int5){0, v_row, hv, slot, 0}, ssm, a, (char)c0, 0);
  if (K > 64) {
    v_f32_st_tnsr_partial((int5){64, v_row, hv, slot, 0}, ssm, b, (char)(K - 65), 0);
  }
#endif
}

// 4-way simultaneous 64-lane horizontal sum (0 SFU LUTs):
// Returns float64 where DG0=sum(s0), DG1=sum(s1), DG2=sum(s2), DG3=sum(s3).
static inline float64 delta_reduce4_f32(float64 s0, float64 s1, float64 s2, float64 s3,
                                        uchar256 m_xor4, uchar256 m_xor2, uchar256 m_xor1) {
  const int sw_swap = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  float64 a01 = v_f32_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0);
  float64 b01 = v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  float64 p01 = a01 + b01;

  float64 a23 = v_f32_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2);
  float64 b23 = v_f32_mov_dual_group_all_b(s2, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  float64 p23 = a23 + b23;

  float64 u = v_f32_mov_dual_group_all_b(p01, 0xffffffff, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u = v_f32_mov_dual_group_all_b(p23, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xffffffff, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w = v_f32_mov_dual_group_all_b(p23, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);
  float64 q = u + w;

  q = q + v_f32_mov_group_b(q, 0xffffffff, sw_swap, 0);
  q = q + v_f32_shuffle_b(q, m_xor4, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor2, 0, 0);
  q = q + v_f32_shuffle_b(q, m_xor1, 0, 0);
  return q;
}

// Pack [o0(DG0), o1(DG1), o2(DG2), o3(DG3)] into every 4-lane chunk [o0, o1, o2, o3].
static inline float64 delta_pack4_mod4(float64 o4, uint64 mod4) {
  float64 b0 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  float64 b1 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  float64 b2 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  float64 b3 = v_f32_mov_dual_group_all_b(o4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  float64 e = v_f32_sel_eq_u32_b(mod4, 0u, b0, b2);
  float64 o = v_f32_sel_eq_u32_b(mod4, 1u, b1, b3);
  return v_f32_sel_eq_u32_b(mod4 & 1u, 0u, e, o);
}

// Broadcast dual-group `dg` (in [0, 3]) across all 4 dual-groups of a 64-lane vector.
static inline float64 delta_select_dg_f32(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 delta_select_dg_i32(int64 v, int dg) {
  if (dg == 0) return v_i32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_i32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

#endif  // GAUDIRT_TPC_DELTA_COMMON_H
