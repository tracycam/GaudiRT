// SPDX-License-Identifier: Apache-2.0
// Output-parallel software-pipelined VPU FMA primitives for canonical {N, K, E}
// MoE weights (MOE_QUANT_MODE=0: BF16, MOE_QUANT_MODE=1: Block-FP8 128x128).
//
// Key hardware optimizations:
// - Full 256B cache-line weight loads for both BF16 (128 BF16 = 256B) and Block-FP8 (256 FP8 = 256B).
// - Block-FP8 uses 1-op v_convert_f8_to_bf16_all_b + 2x v_convert_bf16_to_f32_all_b inside
//   the K loop (eliminating 4x software unpack.bf16/mov_dg.unpack per k step); lanes [0..31]
//   (DG0..1) and [32..63] (DG2..3) map cleanly to 128-elem scale blocks A and B so one bs_vec
//   scales both blocks per 128-k step, and deinterleave_f32_256 runs once after K finishes.
// - Block-FP8 valid_n==128 gate+up tail (e.g. I=640 ib=2) packs gate[0..127] (DG0..1) and
//   up[0..127] (DG2..3) into one minifloat256 via a single mov_dg.all, sharing 1 convert +
//   1 scale multiply + unroll-2 accumulators across both projections with 0 RAW stalls.
// - Hoisting bs_vec and multiplying x*bs inside the K loop halves live accumulator VRF pressure
//   (8 regs instead of 16 in proj2x256_cnt1), eliminating hardware-loop phi-copy overhead and
//   removing VLM spills in cnt==4.
#ifndef GAUDI_KERNELS_TPC_MOE_N128_MAC_H_
#define GAUDI_KERNELS_TPC_MOE_N128_MAC_H_

#include "tpc_math_safe.h"

#ifndef MOE_QUANT_MODE
#define MOE_QUANT_MODE 0
#endif

static inline float64 tpc_moe_gated_act_vec(float64 g, float64 u, int act_mode, float clamp_limit) {
  if (clamp_limit > 0.0f) {
    g = v_f32_min_b(g, clamp_limit);
    u = v_f32_min_b(v_f32_max_b(u, -clamp_limit), clamp_limit);
  }
  float64 act;
  if (act_mode == 0) {
    act = g * tpc_sigmoid_f32_safe(g);
  } else if (act_mode == 1) {
    act = g * tpc_sigmoid_f32_safe(g * 1.702f);
    u = u + 1.0f;
  } else {
    float64 g3 = g * g * g;
    float64 inner = (g + 0.044715f * g3) * 0.7978845608028654f;
    act = 0.5f * g * (1.0f + tpc_tanh_f32_safe(inner));
  }
  return act * u;
}

typedef struct {
  float128 v0, v1;
} tpc_moe_256_t;

typedef struct {
  float128 g0, g1;
  float128 u0, u1;
} tpc_moe_2x256_t;

typedef struct {
  float128 t0_0, t0_1;
  float128 t1_0, t1_1;
} tpc_moe_256x2_t;

typedef struct {
  float128 t0_0, t0_1;
  float128 t1_0, t1_1;
  float128 t2_0, t2_1;
  float128 t3_0, t3_1;
} tpc_moe_256x4_t;

typedef struct {
  float128 g;
  float128 u;
} tpc_moe_2x128_t;

typedef struct {
  float128 t0, t1;
} tpc_moe_128x2_t;

typedef struct {
  float128 t0, t1, t2, t3;
} tpc_moe_128x4_t;

static inline void tpc_moe_store_f32_128(tensor dst, int n0, int row, int valid_n, float128 d) {
  v_f32_st_tnsr((int5){n0, row, 0, 0, 0}, dst, d.v1);
  if (valid_n > 64) v_f32_st_tnsr((int5){n0 + 64, row, 0, 0, 0}, dst, d.v2);
}

static inline void tpc_moe_store_f32_256(tensor dst, int n0, int row, int valid_n,
                                         float128 d0, float128 d1) {
  v_f32_st_tnsr((int5){n0, row, 0, 0, 0}, dst, d0.v1);
  if (valid_n > 64) v_f32_st_tnsr((int5){n0 + 64, row, 0, 0, 0}, dst, d0.v2);
  if (valid_n > 128) v_f32_st_tnsr((int5){n0 + 128, row, 0, 0, 0}, dst, d1.v1);
  if (valid_n > 192) v_f32_st_tnsr((int5){n0 + 192, row, 0, 0, 0}, dst, d1.v2);
}

#define TPC_MOE_MAC_F128(acc, w128, xv) do { \
  (acc).v1 = v_f32_mac_b((w128).v1, (xv), (acc).v1, 0); \
  (acc).v2 = v_f32_mac_b((w128).v2, (xv), (acc).v2, 0); \
} while (0)

#if MOE_QUANT_MODE == 1 || MOE_QUANT_MODE == 2

static inline float64 tpc_moe_blend4_mod4(float64 v0, float64 v1, float64 v2, float64 v3,
                                          uint64 mod4) {
  float64 e = v_f32_sel_eq_u32_b(mod4, 0u, v0, v2);
  float64 o = v_f32_sel_eq_u32_b(mod4, 1u, v1, v3);
  return v_f32_sel_eq_u32_b(mod4 & 1u, 0u, e, o);
}

// De-interleave (a0=[0,4,..], a1=[2,6,..], a2=[1,5,..], a3=[3,7,..]) -> linear [0..255].
static inline tpc_moe_256_t tpc_moe_deinterleave_f32_256(float128 a01, float128 a23) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 mod4 = lid & 3u;
  const uint64 q_lo = (lid & 15u) >> 2;
  const uchar256 m_lo = (uchar256)((128u + q_lo) * 0x01010101u);
  const uchar256 m_hi = (uchar256)((128u + (q_lo + 4u)) * 0x01010101u);
  const int sw_swap = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                      SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

  float64 a0 = a01.v1, a1 = a01.v2, a2 = a23.v1, a3 = a23.v2;
  float64 a0_g1 = v_f32_mov_group_b(a0, 0xffffffff, sw_swap, 0);
  float64 a1_g1 = v_f32_mov_group_b(a1, 0xffffffff, sw_swap, 0);
  float64 a2_g1 = v_f32_mov_group_b(a2, 0xffffffff, sw_swap, 0);
  float64 a3_g1 = v_f32_mov_group_b(a3, 0xffffffff, sw_swap, 0);

  float64 q0 = tpc_moe_blend4_mod4(v_f32_shuffle_b(a0, m_lo, 0, 0), v_f32_shuffle_b(a2, m_lo, 0, 0),
                                   v_f32_shuffle_b(a1, m_lo, 0, 0), v_f32_shuffle_b(a3, m_lo, 0, 0),
                                   mod4);
  float64 q1 = tpc_moe_blend4_mod4(v_f32_shuffle_b(a0, m_hi, 0, 0), v_f32_shuffle_b(a2, m_hi, 0, 0),
                                   v_f32_shuffle_b(a1, m_hi, 0, 0), v_f32_shuffle_b(a3, m_hi, 0, 0),
                                   mod4);
  float64 q2 = tpc_moe_blend4_mod4(v_f32_shuffle_b(a0_g1, m_lo, 0, 0), v_f32_shuffle_b(a2_g1, m_lo, 0, 0),
                                   v_f32_shuffle_b(a1_g1, m_lo, 0, 0), v_f32_shuffle_b(a3_g1, m_lo, 0, 0),
                                   mod4);
  float64 q3 = tpc_moe_blend4_mod4(v_f32_shuffle_b(a0_g1, m_hi, 0, 0), v_f32_shuffle_b(a2_g1, m_hi, 0, 0),
                                   v_f32_shuffle_b(a1_g1, m_hi, 0, 0), v_f32_shuffle_b(a3_g1, m_hi, 0, 0),
                                   mod4);

  tpc_moe_256_t r;
  float64 y0 = v_f32_mov_dual_group_all_b(q0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  y0 = v_f32_mov_dual_group_all_b(q1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), y0);
  y0 = v_f32_mov_dual_group_all_b(q2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), y0);
  y0 = v_f32_mov_dual_group_all_b(q3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), y0);

  float64 y1 = v_f32_mov_dual_group_all_b(q0, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  y1 = v_f32_mov_dual_group_all_b(q1, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 3, 0, 0), y1);
  y1 = v_f32_mov_dual_group_all_b(q2, 0xffffffff, 0, 0, 1, 0, MkWrA(0, 0, 3, 0), y1);
  y1 = v_f32_mov_dual_group_all_b(q3, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 0, 3), y1);

  float64 y2 = v_f32_mov_dual_group_all_b(q0, 0xffffffff, 2, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  y2 = v_f32_mov_dual_group_all_b(q1, 0xffffffff, 0, 2, 0, 0, MkWrA(0, 3, 0, 0), y2);
  y2 = v_f32_mov_dual_group_all_b(q2, 0xffffffff, 0, 0, 2, 0, MkWrA(0, 0, 3, 0), y2);
  y2 = v_f32_mov_dual_group_all_b(q3, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 0, 3), y2);

  float64 y3 = v_f32_mov_dual_group_all_b(q0, 0xffffffff, 3, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  y3 = v_f32_mov_dual_group_all_b(q1, 0xffffffff, 0, 3, 0, 0, MkWrA(0, 3, 0, 0), y3);
  y3 = v_f32_mov_dual_group_all_b(q2, 0xffffffff, 0, 0, 3, 0, MkWrA(0, 0, 3, 0), y3);
  y3 = v_f32_mov_dual_group_all_b(q3, 0xffffffff, 0, 0, 0, 3, MkWrA(0, 0, 0, 3), y3);

  r.v0 = (float128){y0, y1};
  r.v1 = (float128){y2, y3};
  return r;
}

#endif  // MOE_QUANT_MODE == 1 || MOE_QUANT_MODE == 2

#if MOE_QUANT_MODE == 1

// De-interleave 128 elements from raw v_f8_ld_tnsr_b -> v_convert_f8_to_bf16_all_b (DG0..1 only).
static inline float128 tpc_moe_deinterleave_f32_128_from_raw(float128 a01, float128 a23) {
  tpc_moe_256_t full = tpc_moe_deinterleave_f32_256(a01, a23);
  return full.v0;
}

// Load two 128-elem block scales (sbA, sbB) into one float64: DG0..1 = scale_A, DG2..3 = scale_B.
static inline float64 tpc_moe_load_fp8_scale_pair(tensor w_scale, int sbA, int sbB, int kb, int le) {
  float64 sa = v_f32_ld_g(gen_addr((int5){sbA, kb, le, 0, 0}, w_scale));
  float64 sb = v_f32_ld_g(gen_addr((int5){sbB, kb, le, 0, 0}, w_scale));
  return v_f32_mov_dual_group_all_b(sb, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 3), sa);
}

static inline float64 tpc_moe_load_fp8_scale256(tensor w_scale, int sb0, int kb, int le) {
  return tpc_moe_load_fp8_scale_pair(w_scale, sb0, sb0 + 1, kb, le);
}

// Fused gate + up N-256 projection for cnt == 1 (512 FP8 weights / k, 1 x load / k).
// Scales x by bsg/bsu inside the K loop so only 8 accumulator VRF regs stay live across K
// (zero loop-body phi copies, zero spills).
static inline tpc_moe_2x256_t tpc_moe_proj2x256_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int ng, int nu, int K, int r0) {
  float128 ga0 = {0}, ga1 = {0}, ua0 = {0}, ua1 = {0};
  const int sbg = ng >> 7;
  const int sbu = nu >> 7;
  int5 wgp = {ng, 0, le, 0, 0};
  int5 wup = {nu, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
    const int k_end = s_i32_min(K, k0 + 128);
    const float64 bsg = tpc_moe_load_fp8_scale256(w_scale, sbg, kb, le);
    const float64 bsu = tpc_moe_load_fp8_scale256(w_scale, sbu, kb, le);
    wgp[1] = k0;
    wup[1] = k0;
    xp[0] = k0;
    minifloat256 wg_c = v_f8_ld_tnsr_b(wgp, w);
    minifloat256 wu_c = v_f8_ld_tnsr_b(wup, w);
    float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));

    #pragma clang loop unroll(disable)
    for (int k = k0; k < k_end - 1; ++k) {
      wgp[1] += 1;
      wup[1] += 1;
      xp[0] += 1;
      minifloat256 wg_n = v_f8_ld_tnsr_b(wgp, w);
      minifloat256 wu_n = v_f8_ld_tnsr_b(wup, w);
      float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
      float64 xg = x_c * bsg;
      float64 xu = x_c * bsu;
      bfloat256 bfg = v_convert_f8_to_bf16_all_b(wg_c);
      bfloat256 bfu = v_convert_f8_to_bf16_all_b(wu_c);
      float128 fg0 = v_convert_bf16_to_f32_all_b(bfg.v1);
      float128 fg1 = v_convert_bf16_to_f32_all_b(bfg.v2);
      float128 fu0 = v_convert_bf16_to_f32_all_b(bfu.v1);
      float128 fu1 = v_convert_bf16_to_f32_all_b(bfu.v2);
      TPC_MOE_MAC_F128(ga0, fg0, xg);
      TPC_MOE_MAC_F128(ga1, fg1, xg);
      TPC_MOE_MAC_F128(ua0, fu0, xu);
      TPC_MOE_MAC_F128(ua1, fu1, xu);
      wg_c = wg_n;
      wu_c = wu_n;
      x_c = x_n;
    }
    {
      float64 xg = x_c * bsg;
      float64 xu = x_c * bsu;
      bfloat256 bfg = v_convert_f8_to_bf16_all_b(wg_c);
      bfloat256 bfu = v_convert_f8_to_bf16_all_b(wu_c);
      float128 fg0 = v_convert_bf16_to_f32_all_b(bfg.v1);
      float128 fg1 = v_convert_bf16_to_f32_all_b(bfg.v2);
      float128 fu0 = v_convert_bf16_to_f32_all_b(bfu.v1);
      float128 fu1 = v_convert_bf16_to_f32_all_b(bfu.v2);
      TPC_MOE_MAC_F128(ga0, fg0, xg);
      TPC_MOE_MAC_F128(ga1, fg1, xg);
      TPC_MOE_MAC_F128(ua0, fu0, xu);
      TPC_MOE_MAC_F128(ua1, fu1, xu);
    }
  }
  tpc_moe_256_t g_lin = tpc_moe_deinterleave_f32_256(ga0, ga1);
  tpc_moe_256_t u_lin = tpc_moe_deinterleave_f32_256(ua0, ua1);
  tpc_moe_2x256_t res;
  res.g0 = g_lin.v0; res.g1 = g_lin.v1;
  res.u0 = u_lin.v0; res.u1 = u_lin.v1;
  return res;
}

// Fused gate + up N-128 projection for cnt == 1 (e.g. I=640 ib=2 where valid_i == 128).
// Packs gate[0..127] (DG0..1) and up[0..127] (DG2..3) into a single minifloat256 so one
// f8->bf16->f32 conversion + unroll-2 dual accumulators compute both projections at 2x rate.
static inline tpc_moe_2x128_t tpc_moe_fp8_proj2x128_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int ng, int nu, int K, int r0) {
  float128 a0_e = {0}, a1_e = {0}, a0_o = {0}, a1_o = {0};
  const int sbg = ng >> 7;
  const int sbu = nu >> 7;
  int5 wgp = {ng, 0, le, 0, 0};
  int5 wup = {nu, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
    const int k_end = s_i32_min(K, k0 + 128);
    const float64 bs = tpc_moe_load_fp8_scale_pair(w_scale, sbg, sbu, kb, le);
    wgp[1] = k0;
    wup[1] = k0;
    xp[0] = k0;
    minifloat256 vg_c = v_f8_ld_tnsr_b(wgp, w);
    minifloat256 vu_c = v_f8_ld_tnsr_b(wup, w);
    float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));
    int k = k0;
    #pragma clang loop unroll(disable)
    for (; k + 2 < k_end; k += 2) {
      wgp[1] += 1; wup[1] += 1; xp[0] += 1;
      minifloat256 vg_1 = v_f8_ld_tnsr_b(wgp, w);
      minifloat256 vu_1 = v_f8_ld_tnsr_b(wup, w);
      float64 x_1 = v_f32_ld_g(gen_addr(xp, x_f32));
      wgp[1] += 1; wup[1] += 1; xp[0] += 1;
      minifloat256 vg_2 = v_f8_ld_tnsr_b(wgp, w);
      minifloat256 vu_2 = v_f8_ld_tnsr_b(wup, w);
      float64 x_2 = v_f32_ld_g(gen_addr(xp, x_f32));

      minifloat256 pk0 = (minifloat256)v_f32_mov_dual_group_all_b(
          (float64)vu_c, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), (float64)vg_c);
      minifloat256 pk1 = (minifloat256)v_f32_mov_dual_group_all_b(
          (float64)vu_1, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), (float64)vg_1);
      float64 xs0 = x_c * bs;
      float64 xs1 = x_1 * bs;
      bfloat256 bf0 = v_convert_f8_to_bf16_all_b(pk0);
      bfloat256 bf1 = v_convert_f8_to_bf16_all_b(pk1);
      float128 f00 = v_convert_bf16_to_f32_all_b(bf0.v1);
      float128 f01 = v_convert_bf16_to_f32_all_b(bf0.v2);
      float128 f10 = v_convert_bf16_to_f32_all_b(bf1.v1);
      float128 f11 = v_convert_bf16_to_f32_all_b(bf1.v2);
      TPC_MOE_MAC_F128(a0_e, f00, xs0);
      TPC_MOE_MAC_F128(a1_e, f01, xs0);
      TPC_MOE_MAC_F128(a0_o, f10, xs1);
      TPC_MOE_MAC_F128(a1_o, f11, xs1);
      vg_c = vg_2; vu_c = vu_2; x_c = x_2;
    }
    for (; k < k_end - 1; ++k) {
      wgp[1] += 1; wup[1] += 1; xp[0] += 1;
      minifloat256 vg_n = v_f8_ld_tnsr_b(wgp, w);
      minifloat256 vu_n = v_f8_ld_tnsr_b(wup, w);
      float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
      minifloat256 pk = (minifloat256)v_f32_mov_dual_group_all_b(
          (float64)vu_c, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), (float64)vg_c);
      float64 xs = x_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(pk);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_e, f0, xs);
      TPC_MOE_MAC_F128(a1_e, f1, xs);
      vg_c = vg_n; vu_c = vu_n; x_c = x_n;
    }
    {
      minifloat256 pk = (minifloat256)v_f32_mov_dual_group_all_b(
          (float64)vu_c, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), (float64)vg_c);
      float64 xs = x_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(pk);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_e, f0, xs);
      TPC_MOE_MAC_F128(a1_e, f1, xs);
    }
  }
  float128 s0 = {a0_e.v1 + a0_o.v1, a0_e.v2 + a0_o.v2};
  float128 s1 = {a1_e.v1 + a1_o.v1, a1_e.v2 + a1_o.v2};
  tpc_moe_256_t both = tpc_moe_deinterleave_f32_256(s0, s1);
  tpc_moe_2x128_t res;
  res.g = both.v0;
  res.u = both.v1;
  return res;
}

// Single N-256 projection for cnt == 1 (256 FP8 weights / k, unroll-2 pipelined).
static inline tpc_moe_256_t tpc_moe_proj1x256_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int K, int r0) {
  float128 a0_e = {0}, a1_e = {0}, a0_o = {0}, a1_o = {0};
  const int sb0 = n0 >> 7;
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
    const int k_end = s_i32_min(K, k0 + 128);
    const float64 bs = tpc_moe_load_fp8_scale256(w_scale, sb0, kb, le);
    wp[1] = k0;
    xp[0] = k0;
    minifloat256 w_c = v_f8_ld_tnsr_b(wp, w);
    float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));
    int k = k0;
    #pragma clang loop unroll(disable)
    for (; k + 2 < k_end; k += 2) {
      wp[1] += 1; xp[0] += 1;
      minifloat256 w_1 = v_f8_ld_tnsr_b(wp, w);
      float64 x_1 = v_f32_ld_g(gen_addr(xp, x_f32));
      wp[1] += 1; xp[0] += 1;
      minifloat256 w_2 = v_f8_ld_tnsr_b(wp, w);
      float64 x_2 = v_f32_ld_g(gen_addr(xp, x_f32));
      float64 xs0 = x_c * bs;
      float64 xs1 = x_1 * bs;
      bfloat256 bf0 = v_convert_f8_to_bf16_all_b(w_c);
      bfloat256 bf1 = v_convert_f8_to_bf16_all_b(w_1);
      float128 f00 = v_convert_bf16_to_f32_all_b(bf0.v1);
      float128 f01 = v_convert_bf16_to_f32_all_b(bf0.v2);
      float128 f10 = v_convert_bf16_to_f32_all_b(bf1.v1);
      float128 f11 = v_convert_bf16_to_f32_all_b(bf1.v2);
      TPC_MOE_MAC_F128(a0_e, f00, xs0);
      TPC_MOE_MAC_F128(a1_e, f01, xs0);
      TPC_MOE_MAC_F128(a0_o, f10, xs1);
      TPC_MOE_MAC_F128(a1_o, f11, xs1);
      w_c = w_2; x_c = x_2;
    }
    for (; k < k_end - 1; ++k) {
      wp[1] += 1; xp[0] += 1;
      minifloat256 w_n = v_f8_ld_tnsr_b(wp, w);
      float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
      float64 xs = x_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_e, f0, xs);
      TPC_MOE_MAC_F128(a1_e, f1, xs);
      w_c = w_n; x_c = x_n;
    }
    {
      float64 xs = x_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_e, f0, xs);
      TPC_MOE_MAC_F128(a1_e, f1, xs);
    }
  }
  float128 s0 = {a0_e.v1 + a0_o.v1, a0_e.v2 + a0_o.v2};
  float128 s1 = {a1_e.v1 + a1_o.v1, a1_e.v2 + a1_o.v2};
  return tpc_moe_deinterleave_f32_256(s0, s1);
}

// Single N-256 projection for cnt == 2 (256 FP8 weights x 2 tokens / k, 2-stage pipelined).
static inline tpc_moe_256x2_t tpc_moe_proj1x256_cnt2(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1) {
  float128 a0_0 = {0}, a0_1 = {0}, a1_0 = {0}, a1_1 = {0};
  const int sb0 = n0 >> 7;
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0};
  int5 xp1 = {0, r1, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
    const int k_end = s_i32_min(K, k0 + 128);
    const float64 bs = tpc_moe_load_fp8_scale256(w_scale, sb0, kb, le);
    wp[1] = k0; xp0[0] = k0; xp1[0] = k0;
    minifloat256 w_c = v_f8_ld_tnsr_b(wp, w);
    float64 x0_c = v_f32_ld_g(gen_addr(xp0, x_f32));
    float64 x1_c = v_f32_ld_g(gen_addr(xp1, x_f32));
    #pragma clang loop unroll(disable)
    for (int k = k0; k < k_end - 1; ++k) {
      wp[1] += 1; xp0[0] += 1; xp1[0] += 1;
      minifloat256 w_n = v_f8_ld_tnsr_b(wp, w);
      float64 x0_n = v_f32_ld_g(gen_addr(xp0, x_f32));
      float64 x1_n = v_f32_ld_g(gen_addr(xp1, x_f32));
      float64 xs0 = x0_c * bs;
      float64 xs1 = x1_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_0, f0, xs0);
      TPC_MOE_MAC_F128(a0_1, f1, xs0);
      TPC_MOE_MAC_F128(a1_0, f0, xs1);
      TPC_MOE_MAC_F128(a1_1, f1, xs1);
      w_c = w_n; x0_c = x0_n; x1_c = x1_n;
    }
    {
      float64 xs0 = x0_c * bs;
      float64 xs1 = x1_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_0, f0, xs0);
      TPC_MOE_MAC_F128(a0_1, f1, xs0);
      TPC_MOE_MAC_F128(a1_0, f0, xs1);
      TPC_MOE_MAC_F128(a1_1, f1, xs1);
    }
  }
  tpc_moe_256_t t0 = tpc_moe_deinterleave_f32_256(a0_0, a0_1);
  tpc_moe_256_t t1 = tpc_moe_deinterleave_f32_256(a1_0, a1_1);
  tpc_moe_256x2_t res;
  res.t0_0 = t0.v0; res.t0_1 = t0.v1;
  res.t1_0 = t1.v0; res.t1_1 = t1.v1;
  return res;
}

// Single N-256 projection for cnt == 3..4 (zero VLM spills: x*bs hoisted, 16 VRF accumulators).
static inline tpc_moe_256x4_t tpc_moe_proj1x256_cnt4(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int r2, int r3) {
  float128 a0_0 = {0}, a0_1 = {0}, a1_0 = {0}, a1_1 = {0};
  float128 a2_0 = {0}, a2_1 = {0}, a3_0 = {0}, a3_1 = {0};
  const int sb0 = n0 >> 7;
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};
  int5 xp2 = {0, r2, 0, 0, 0}, xp3 = {0, r3, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
    const int k_end = s_i32_min(K, k0 + 128);
    const float64 bs = tpc_moe_load_fp8_scale256(w_scale, sb0, kb, le);
    wp[1] = k0; xp0[0] = k0; xp1[0] = k0; xp2[0] = k0; xp3[0] = k0;
    minifloat256 w_c = v_f8_ld_tnsr_b(wp, w);
    float64 x0_c = v_f32_ld_g(gen_addr(xp0, x_f32));
    float64 x1_c = v_f32_ld_g(gen_addr(xp1, x_f32));
    float64 x2_c = v_f32_ld_g(gen_addr(xp2, x_f32));
    float64 x3_c = v_f32_ld_g(gen_addr(xp3, x_f32));
    #pragma clang loop unroll(disable)
    for (int k = k0; k < k_end - 1; ++k) {
      wp[1] += 1; xp0[0] += 1; xp1[0] += 1; xp2[0] += 1; xp3[0] += 1;
      minifloat256 w_n = v_f8_ld_tnsr_b(wp, w);
      float64 x0_n = v_f32_ld_g(gen_addr(xp0, x_f32));
      float64 x1_n = v_f32_ld_g(gen_addr(xp1, x_f32));
      float64 x2_n = v_f32_ld_g(gen_addr(xp2, x_f32));
      float64 x3_n = v_f32_ld_g(gen_addr(xp3, x_f32));
      float64 xs0 = x0_c * bs, xs1 = x1_c * bs, xs2 = x2_c * bs, xs3 = x3_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_0, f0, xs0); TPC_MOE_MAC_F128(a0_1, f1, xs0);
      TPC_MOE_MAC_F128(a1_0, f0, xs1); TPC_MOE_MAC_F128(a1_1, f1, xs1);
      TPC_MOE_MAC_F128(a2_0, f0, xs2); TPC_MOE_MAC_F128(a2_1, f1, xs2);
      TPC_MOE_MAC_F128(a3_0, f0, xs3); TPC_MOE_MAC_F128(a3_1, f1, xs3);
      w_c = w_n; x0_c = x0_n; x1_c = x1_n; x2_c = x2_n; x3_c = x3_n;
    }
    {
      float64 xs0 = x0_c * bs, xs1 = x1_c * bs, xs2 = x2_c * bs, xs3 = x3_c * bs;
      bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
      float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
      float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
      TPC_MOE_MAC_F128(a0_0, f0, xs0); TPC_MOE_MAC_F128(a0_1, f1, xs0);
      TPC_MOE_MAC_F128(a1_0, f0, xs1); TPC_MOE_MAC_F128(a1_1, f1, xs1);
      TPC_MOE_MAC_F128(a2_0, f0, xs2); TPC_MOE_MAC_F128(a2_1, f1, xs2);
      TPC_MOE_MAC_F128(a3_0, f0, xs3); TPC_MOE_MAC_F128(a3_1, f1, xs3);
    }
  }
  tpc_moe_256_t t0 = tpc_moe_deinterleave_f32_256(a0_0, a0_1);
  tpc_moe_256_t t1 = tpc_moe_deinterleave_f32_256(a1_0, a1_1);
  tpc_moe_256_t t2 = tpc_moe_deinterleave_f32_256(a2_0, a2_1);
  tpc_moe_256_t t3 = tpc_moe_deinterleave_f32_256(a3_0, a3_1);
  tpc_moe_256x4_t res;
  res.t0_0 = t0.v0; res.t0_1 = t0.v1;
  res.t1_0 = t1.v0; res.t1_1 = t1.v1;
  res.t2_0 = t2.v0; res.t2_1 = t2.v1;
  res.t3_0 = t3.v0; res.t3_1 = t3.v1;
  return res;
}

// Fast 128-elem aligned tail + arbitrary partial/unaligned tail for cnt==1 (0 software unpacks).
static inline float128 tpc_moe_proj1x128_tail_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int valid_n, int K, int r0) {
  const int sb_lo = n0 >> 7;
  const int sb_hi = (n0 + 64) >> 7;
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};
  if (valid_n == 128 && sb_lo == sb_hi) {
    float128 a0_e = {0}, a1_e = {0}, a0_o = {0}, a1_o = {0};
    #pragma clang loop unroll(disable)
    for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
      const int k_end = s_i32_min(K, k0 + 128);
      const float64 bs = v_f32_ld_g(gen_addr((int5){sb_lo, kb, le, 0, 0}, w_scale));
      wp[1] = k0; xp[0] = k0;
      minifloat256 w_c = v_f8_ld_tnsr_b(wp, w);
      float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));
      int k = k0;
      #pragma clang loop unroll(disable)
      for (; k + 2 < k_end; k += 2) {
        wp[1] += 1; xp[0] += 1;
        minifloat256 w_1 = v_f8_ld_tnsr_b(wp, w);
        float64 x_1 = v_f32_ld_g(gen_addr(xp, x_f32));
        wp[1] += 1; xp[0] += 1;
        minifloat256 w_2 = v_f8_ld_tnsr_b(wp, w);
        float64 x_2 = v_f32_ld_g(gen_addr(xp, x_f32));
        float64 xs0 = x_c * bs;
        float64 xs1 = x_1 * bs;
        bfloat256 bf0 = v_convert_f8_to_bf16_all_b(w_c);
        bfloat256 bf1 = v_convert_f8_to_bf16_all_b(w_1);
        float128 f00 = v_convert_bf16_to_f32_all_b(bf0.v1);
        float128 f01 = v_convert_bf16_to_f32_all_b(bf0.v2);
        float128 f10 = v_convert_bf16_to_f32_all_b(bf1.v1);
        float128 f11 = v_convert_bf16_to_f32_all_b(bf1.v2);
        TPC_MOE_MAC_F128(a0_e, f00, xs0); TPC_MOE_MAC_F128(a1_e, f01, xs0);
        TPC_MOE_MAC_F128(a0_o, f10, xs1); TPC_MOE_MAC_F128(a1_o, f11, xs1);
        w_c = w_2; x_c = x_2;
      }
      for (; k < k_end - 1; ++k) {
        wp[1] += 1; xp[0] += 1;
        minifloat256 w_n = v_f8_ld_tnsr_b(wp, w);
        float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
        float64 xs = x_c * bs;
        bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
        float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
        float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
        TPC_MOE_MAC_F128(a0_e, f0, xs); TPC_MOE_MAC_F128(a1_e, f1, xs);
        w_c = w_n; x_c = x_n;
      }
      {
        float64 xs = x_c * bs;
        bfloat256 bf = v_convert_f8_to_bf16_all_b(w_c);
        float128 f0 = v_convert_bf16_to_f32_all_b(bf.v1);
        float128 f1 = v_convert_bf16_to_f32_all_b(bf.v2);
        TPC_MOE_MAC_F128(a0_e, f0, xs); TPC_MOE_MAC_F128(a1_e, f1, xs);
      }
    }
    float128 s0 = {a0_e.v1 + a0_o.v1, a0_e.v2 + a0_o.v2};
    float128 s1 = {a1_e.v1 + a1_o.v1, a1_e.v2 + a1_o.v2};
    return tpc_moe_deinterleave_f32_128_from_raw(s0, s1);
  }

  // General partial or unaligned (<128 or crossing a 128-elem scale boundary):
  // Split into 64-elem halves so each half has one uniform scale block.
  float64 y0 = 0.0f, y1 = 0.0f;
  const int v0 = s_i32_min(64, valid_n);
  const int v1 = s_i32_max(0, valid_n - 64);
  const char c0 = (char)(v0 - 1);
  const char c1 = (char)(s_i32_max(1, v1) - 1);
  int5 wp0 = {n0, 0, le, 0, 0};
  int5 wp1 = {n0 + 64, 0, le, 0, 0};
  #pragma clang loop unroll(disable)
  for (int k0 = 0, kb = 0; k0 < K; k0 += 128, ++kb) {
    const int k_end = s_i32_min(K, k0 + 128);
    float64 b0 = 0.0f, b1 = 0.0f;
    wp0[1] = k0; wp1[1] = k0; xp[0] = k0;
    #pragma clang loop unroll(disable)
    for (int k = k0; k < k_end; ++k) {
      minifloat256 w0 = v_f8_ld_tnsr_partial_b(wp0, w, c0, 0, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
      float64 f0 = convert_bfloat128_to_float128(v_convert_f8_to_bf16_b(w0), SW_LINEAR).v1;
      float64 x_v = v_f32_ld_g(gen_addr(xp, x_f32));
      b0 = v_f32_mac_b(f0, x_v, b0, 0);
      if (v1 > 0) {
        minifloat256 w1 = v_f8_ld_tnsr_partial_b(wp1, w, c1, 0, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        float64 f1 = convert_bfloat128_to_float128(v_convert_f8_to_bf16_b(w1), SW_LINEAR).v1;
        b1 = v_f32_mac_b(f1, x_v, b1, 0);
      }
      wp0[1] += 1; wp1[1] += 1; xp[0] += 1;
    }
    float64 s0 = v_f32_ld_g(gen_addr((int5){sb_lo, kb, le, 0, 0}, w_scale));
    y0 = v_f32_mac_b(b0, s0, y0, 0);
    if (v1 > 0) {
      float64 s1 = v_f32_ld_g(gen_addr((int5){sb_hi, kb, le, 0, 0}, w_scale));
      y1 = v_f32_mac_b(b1, s1, y1, 0);
    }
  }
  return (float128){y0, y1};
}

static inline tpc_moe_256_t tpc_moe_proj1x256_tail_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int valid_n, int K, int r0) {
  tpc_moe_256_t res;
  res.v0 = tpc_moe_proj1x128_tail_cnt1(x_f32, w, w_scale, le, n0, s_i32_min(128, valid_n), K, r0);
  if (valid_n > 128) {
    res.v1 = tpc_moe_proj1x128_tail_cnt1(x_f32, w, w_scale, le, n0 + 128, valid_n - 128, K, r0);
  } else {
    res.v1 = (float128){(float64)0.0f, (float64)0.0f};
  }
  return res;
}

#elif MOE_QUANT_MODE == 0

// Fused gate + up N-128 BF16 projection for cnt == 1 (2x256B full cache lines / k,
// unroll-2 pipelined with 4 independent D-pair accumulators -> 0 RAW stalls, 0 software unpacks).
static inline tpc_moe_2x128_t tpc_moe_bf16_proj2x128_cnt1(
    tensor x_f32, tensor w, int le, int ng, int nu, int K, int r0) {
  float128 ag_e = {0}, au_e = {0}, ag_o = {0}, au_o = {0};
  int5 wgp = {ng, 0, le, 0, 0};
  int5 wup = {nu, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  bfloat128 wg_c = v_bf16_ld_tnsr_b(wgp, w);
  bfloat128 wu_c = v_bf16_ld_tnsr_b(wup, w);
  float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));

  int k = 0;
  #pragma clang loop unroll(disable)
  for (; k + 2 < K; k += 2) {
    wgp[1] += 1; wup[1] += 1; xp[0] += 1;
    bfloat128 wg_1 = v_bf16_ld_tnsr_b(wgp, w);
    bfloat128 wu_1 = v_bf16_ld_tnsr_b(wup, w);
    float64 x_1 = v_f32_ld_g(gen_addr(xp, x_f32));
    wgp[1] += 1; wup[1] += 1; xp[0] += 1;
    bfloat128 wg_2 = v_bf16_ld_tnsr_b(wgp, w);
    bfloat128 wu_2 = v_bf16_ld_tnsr_b(wup, w);
    float64 x_2 = v_f32_ld_g(gen_addr(xp, x_f32));
    float128 fg0 = convert_bfloat128_to_float128(wg_c, SW_LINEAR);
    float128 fu0 = convert_bfloat128_to_float128(wu_c, SW_LINEAR);
    float128 fg1 = convert_bfloat128_to_float128(wg_1, SW_LINEAR);
    float128 fu1 = convert_bfloat128_to_float128(wu_1, SW_LINEAR);
    TPC_MOE_MAC_F128(ag_e, fg0, x_c);
    TPC_MOE_MAC_F128(au_e, fu0, x_c);
    TPC_MOE_MAC_F128(ag_o, fg1, x_1);
    TPC_MOE_MAC_F128(au_o, fu1, x_1);
    wg_c = wg_2; wu_c = wu_2; x_c = x_2;
  }
  for (; k < K - 1; ++k) {
    wgp[1] += 1; wup[1] += 1; xp[0] += 1;
    bfloat128 wg_n = v_bf16_ld_tnsr_b(wgp, w);
    bfloat128 wu_n = v_bf16_ld_tnsr_b(wup, w);
    float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
    float128 fg = convert_bfloat128_to_float128(wg_c, SW_LINEAR);
    float128 fu = convert_bfloat128_to_float128(wu_c, SW_LINEAR);
    TPC_MOE_MAC_F128(ag_e, fg, x_c);
    TPC_MOE_MAC_F128(au_e, fu, x_c);
    wg_c = wg_n; wu_c = wu_n; x_c = x_n;
  }
  {
    float128 fg = convert_bfloat128_to_float128(wg_c, SW_LINEAR);
    float128 fu = convert_bfloat128_to_float128(wu_c, SW_LINEAR);
    TPC_MOE_MAC_F128(ag_e, fg, x_c);
    TPC_MOE_MAC_F128(au_e, fu, x_c);
  }
  tpc_moe_2x128_t res;
  res.g = (float128){ag_e.v1 + ag_o.v1, ag_e.v2 + ag_o.v2};
  res.u = (float128){au_e.v1 + au_o.v1, au_e.v2 + au_o.v2};
  return res;
}

// Fused gate + up N-128 BF16 projection for cnt == 2 (2x256B loads + 2 x loads, 4 accumulators).
// Returns {g_t0, g_t1, u_t0, u_t1}.
static inline tpc_moe_128x4_t tpc_moe_bf16_proj2x128_cnt2(
    tensor x_f32, tensor w, int le, int ng, int nu, int K, int r0, int r1) {
  float128 ag0 = {0}, ag1 = {0}, au0 = {0}, au1 = {0};
  int5 wgp = {ng, 0, le, 0, 0}, wup = {nu, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};

  bfloat128 wg_c = v_bf16_ld_tnsr_b(wgp, w);
  bfloat128 wu_c = v_bf16_ld_tnsr_b(wup, w);
  float64 x0_c = v_f32_ld_g(gen_addr(xp0, x_f32));
  float64 x1_c = v_f32_ld_g(gen_addr(xp1, x_f32));

  #pragma clang loop unroll(disable)
  for (int k = 0; k < K - 1; ++k) {
    wgp[1] += 1; wup[1] += 1; xp0[0] += 1; xp1[0] += 1;
    bfloat128 wg_n = v_bf16_ld_tnsr_b(wgp, w);
    bfloat128 wu_n = v_bf16_ld_tnsr_b(wup, w);
    float64 x0_n = v_f32_ld_g(gen_addr(xp0, x_f32));
    float64 x1_n = v_f32_ld_g(gen_addr(xp1, x_f32));
    float128 fg = convert_bfloat128_to_float128(wg_c, SW_LINEAR);
    float128 fu = convert_bfloat128_to_float128(wu_c, SW_LINEAR);
    TPC_MOE_MAC_F128(ag0, fg, x0_c); TPC_MOE_MAC_F128(au0, fu, x0_c);
    TPC_MOE_MAC_F128(ag1, fg, x1_c); TPC_MOE_MAC_F128(au1, fu, x1_c);
    wg_c = wg_n; wu_c = wu_n; x0_c = x0_n; x1_c = x1_n;
  }
  {
    float128 fg = convert_bfloat128_to_float128(wg_c, SW_LINEAR);
    float128 fu = convert_bfloat128_to_float128(wu_c, SW_LINEAR);
    TPC_MOE_MAC_F128(ag0, fg, x0_c); TPC_MOE_MAC_F128(au0, fu, x0_c);
    TPC_MOE_MAC_F128(ag1, fg, x1_c); TPC_MOE_MAC_F128(au1, fu, x1_c);
  }
  tpc_moe_128x4_t res;
  res.t0 = ag0; res.t1 = ag1; res.t2 = au0; res.t3 = au1;
  return res;
}

// Single N-128 BF16 projection for cnt == 3..4 (4 independent D-pair accumulators -> 0 spills).
static inline tpc_moe_128x4_t tpc_moe_bf16_proj1x128_cnt4(
    tensor x_f32, tensor w, int le, int n0, int K, int r0, int r1, int r2, int r3) {
  float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};
  int5 xp2 = {0, r2, 0, 0, 0}, xp3 = {0, r3, 0, 0, 0};

  bfloat128 w_c = v_bf16_ld_tnsr_b(wp, w);
  float64 x0_c = v_f32_ld_g(gen_addr(xp0, x_f32));
  float64 x1_c = v_f32_ld_g(gen_addr(xp1, x_f32));
  float64 x2_c = v_f32_ld_g(gen_addr(xp2, x_f32));
  float64 x3_c = v_f32_ld_g(gen_addr(xp3, x_f32));

  #pragma clang loop unroll(disable)
  for (int k = 0; k < K - 1; ++k) {
    wp[1] += 1; xp0[0] += 1; xp1[0] += 1; xp2[0] += 1; xp3[0] += 1;
    bfloat128 w_n = v_bf16_ld_tnsr_b(wp, w);
    float64 x0_n = v_f32_ld_g(gen_addr(xp0, x_f32));
    float64 x1_n = v_f32_ld_g(gen_addr(xp1, x_f32));
    float64 x2_n = v_f32_ld_g(gen_addr(xp2, x_f32));
    float64 x3_n = v_f32_ld_g(gen_addr(xp3, x_f32));
    float128 f = convert_bfloat128_to_float128(w_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0, f, x0_c);
    TPC_MOE_MAC_F128(a1, f, x1_c);
    TPC_MOE_MAC_F128(a2, f, x2_c);
    TPC_MOE_MAC_F128(a3, f, x3_c);
    w_c = w_n; x0_c = x0_n; x1_c = x1_n; x2_c = x2_n; x3_c = x3_n;
  }
  {
    float128 f = convert_bfloat128_to_float128(w_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0, f, x0_c);
    TPC_MOE_MAC_F128(a1, f, x1_c);
    TPC_MOE_MAC_F128(a2, f, x2_c);
    TPC_MOE_MAC_F128(a3, f, x3_c);
  }
  tpc_moe_128x4_t res;
  res.t0 = a0; res.t1 = a1; res.t2 = a2; res.t3 = a3;
  return res;
}

// Single N-128 BF16 projection for cnt == 1 (256B full line, unroll-2, 0 software unpacks).
static inline float128 tpc_moe_bf16_proj1x128_cnt1(
    tensor x_f32, tensor w, int le, int n0, int K, int r0) {
  float128 a_e = {0}, a_o = {0};
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  bfloat128 w_c = v_bf16_ld_tnsr_b(wp, w);
  float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));
  int k = 0;
  #pragma clang loop unroll(disable)
  for (; k + 2 < K; k += 2) {
    wp[1] += 1; xp[0] += 1;
    bfloat128 w_1 = v_bf16_ld_tnsr_b(wp, w);
    float64 x_1 = v_f32_ld_g(gen_addr(xp, x_f32));
    wp[1] += 1; xp[0] += 1;
    bfloat128 w_2 = v_bf16_ld_tnsr_b(wp, w);
    float64 x_2 = v_f32_ld_g(gen_addr(xp, x_f32));
    float128 f0 = convert_bfloat128_to_float128(w_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w_1, SW_LINEAR);
    TPC_MOE_MAC_F128(a_e, f0, x_c);
    TPC_MOE_MAC_F128(a_o, f1, x_1);
    w_c = w_2; x_c = x_2;
  }
  for (; k < K - 1; ++k) {
    wp[1] += 1; xp[0] += 1;
    bfloat128 w_n = v_bf16_ld_tnsr_b(wp, w);
    float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
    float128 f = convert_bfloat128_to_float128(w_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a_e, f, x_c);
    w_c = w_n; x_c = x_n;
  }
  {
    float128 f = convert_bfloat128_to_float128(w_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a_e, f, x_c);
  }
  return (float128){a_e.v1 + a_o.v1, a_e.v2 + a_o.v2};
}

// Partial (<128) BF16 projection for cnt == 1 (no ternary before convert so unpack stays clean).
static inline float128 tpc_moe_bf16_proj1x128_partial_cnt1(
    tensor x_f32, tensor w, int le, int n0, int valid_n, int K, int r0) {
  float128 a = {0};
  const char c0 = (char)(valid_n - 1);
  int5 wp = {n0, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int k = 0; k < K; ++k) {
    float128 f = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(wp, w, c0, 0), SW_LINEAR);
    float64 x0 = v_f32_ld_g(gen_addr(xp, x_f32));
    TPC_MOE_MAC_F128(a, f, x0);
    wp[1] += 1; xp[0] += 1;
  }
  return a;
}

// Single N-256 BF16 projection for cnt == 1 (unroll-2, 4 independent accumulators -> 0 RAW stalls).
static inline tpc_moe_256_t tpc_moe_proj1x256_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int K, int r0) {
  (void)w_scale;
  float128 a0_e = {0}, a1_e = {0}, a0_o = {0}, a1_o = {0};
  int5 wp0 = {n0, 0, le, 0, 0}, wp1 = {n0 + 128, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  bfloat128 w0_c = v_bf16_ld_tnsr_b(wp0, w);
  bfloat128 w1_c = v_bf16_ld_tnsr_b(wp1, w);
  float64 x_c = v_f32_ld_g(gen_addr(xp, x_f32));

  int k = 0;
  #pragma clang loop unroll(disable)
  for (; k + 2 < K; k += 2) {
    wp0[1] += 1; wp1[1] += 1; xp[0] += 1;
    bfloat128 w0_1 = v_bf16_ld_tnsr_b(wp0, w);
    bfloat128 w1_1 = v_bf16_ld_tnsr_b(wp1, w);
    float64 x_1 = v_f32_ld_g(gen_addr(xp, x_f32));
    wp0[1] += 1; wp1[1] += 1; xp[0] += 1;
    bfloat128 w0_2 = v_bf16_ld_tnsr_b(wp0, w);
    bfloat128 w1_2 = v_bf16_ld_tnsr_b(wp1, w);
    float64 x_2 = v_f32_ld_g(gen_addr(xp, x_f32));
    float128 f00 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f01 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    float128 f10 = convert_bfloat128_to_float128(w0_1, SW_LINEAR);
    float128 f11 = convert_bfloat128_to_float128(w1_1, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_e, f00, x_c);
    TPC_MOE_MAC_F128(a1_e, f01, x_c);
    TPC_MOE_MAC_F128(a0_o, f10, x_1);
    TPC_MOE_MAC_F128(a1_o, f11, x_1);
    w0_c = w0_2; w1_c = w1_2; x_c = x_2;
  }
  for (; k < K - 1; ++k) {
    wp0[1] += 1; wp1[1] += 1; xp[0] += 1;
    bfloat128 w0_n = v_bf16_ld_tnsr_b(wp0, w);
    bfloat128 w1_n = v_bf16_ld_tnsr_b(wp1, w);
    float64 x_n = v_f32_ld_g(gen_addr(xp, x_f32));
    float128 f0 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_e, f0, x_c);
    TPC_MOE_MAC_F128(a1_e, f1, x_c);
    w0_c = w0_n; w1_c = w1_n; x_c = x_n;
  }
  {
    float128 f0 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_e, f0, x_c);
    TPC_MOE_MAC_F128(a1_e, f1, x_c);
  }
  tpc_moe_256_t res;
  res.v0 = (float128){a0_e.v1 + a0_o.v1, a0_e.v2 + a0_o.v2};
  res.v1 = (float128){a1_e.v1 + a1_o.v1, a1_e.v2 + a1_o.v2};
  return res;
}

// Single N-256 BF16 projection for cnt == 2 (2-stage pipelined, 4 independent accumulators).
static inline tpc_moe_256x2_t tpc_moe_proj1x256_cnt2(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1) {
  (void)w_scale;
  float128 a0_0 = {0}, a0_1 = {0}, a1_0 = {0}, a1_1 = {0};
  int5 wp0 = {n0, 0, le, 0, 0}, wp1 = {n0 + 128, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};

  bfloat128 w0_c = v_bf16_ld_tnsr_b(wp0, w);
  bfloat128 w1_c = v_bf16_ld_tnsr_b(wp1, w);
  float64 x0_c = v_f32_ld_g(gen_addr(xp0, x_f32));
  float64 x1_c = v_f32_ld_g(gen_addr(xp1, x_f32));

  #pragma clang loop unroll(disable)
  for (int k = 0; k < K - 1; ++k) {
    wp0[1] += 1; wp1[1] += 1; xp0[0] += 1; xp1[0] += 1;
    bfloat128 w0_n = v_bf16_ld_tnsr_b(wp0, w);
    bfloat128 w1_n = v_bf16_ld_tnsr_b(wp1, w);
    float64 x0_n = v_f32_ld_g(gen_addr(xp0, x_f32));
    float64 x1_n = v_f32_ld_g(gen_addr(xp1, x_f32));
    float128 f0 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_0, f0, x0_c); TPC_MOE_MAC_F128(a0_1, f1, x0_c);
    TPC_MOE_MAC_F128(a1_0, f0, x1_c); TPC_MOE_MAC_F128(a1_1, f1, x1_c);
    w0_c = w0_n; w1_c = w1_n; x0_c = x0_n; x1_c = x1_n;
  }
  {
    float128 f0 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_0, f0, x0_c); TPC_MOE_MAC_F128(a0_1, f1, x0_c);
    TPC_MOE_MAC_F128(a1_0, f0, x1_c); TPC_MOE_MAC_F128(a1_1, f1, x1_c);
  }
  tpc_moe_256x2_t res;
  res.t0_0 = a0_0; res.t0_1 = a0_1; res.t1_0 = a1_0; res.t1_1 = a1_1;
  return res;
}

// Single N-256 BF16 projection for cnt == 3..4 (2-stage pipelined, 8 independent accumulators).
static inline tpc_moe_256x4_t tpc_moe_proj1x256_cnt4(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int r2, int r3) {
  (void)w_scale;
  float128 a0_0 = {0}, a0_1 = {0}, a1_0 = {0}, a1_1 = {0};
  float128 a2_0 = {0}, a2_1 = {0}, a3_0 = {0}, a3_1 = {0};
  int5 wp0 = {n0, 0, le, 0, 0}, wp1 = {n0 + 128, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};
  int5 xp2 = {0, r2, 0, 0, 0}, xp3 = {0, r3, 0, 0, 0};

  bfloat128 w0_c = v_bf16_ld_tnsr_b(wp0, w);
  bfloat128 w1_c = v_bf16_ld_tnsr_b(wp1, w);
  float64 x0_c = v_f32_ld_g(gen_addr(xp0, x_f32));
  float64 x1_c = v_f32_ld_g(gen_addr(xp1, x_f32));
  float64 x2_c = v_f32_ld_g(gen_addr(xp2, x_f32));
  float64 x3_c = v_f32_ld_g(gen_addr(xp3, x_f32));

  #pragma clang loop unroll(disable)
  for (int k = 0; k < K - 1; ++k) {
    wp0[1] += 1; wp1[1] += 1; xp0[0] += 1; xp1[0] += 1; xp2[0] += 1; xp3[0] += 1;
    bfloat128 w0_n = v_bf16_ld_tnsr_b(wp0, w);
    bfloat128 w1_n = v_bf16_ld_tnsr_b(wp1, w);
    float64 x0_n = v_f32_ld_g(gen_addr(xp0, x_f32));
    float64 x1_n = v_f32_ld_g(gen_addr(xp1, x_f32));
    float64 x2_n = v_f32_ld_g(gen_addr(xp2, x_f32));
    float64 x3_n = v_f32_ld_g(gen_addr(xp3, x_f32));
    float128 f0 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_0, f0, x0_c); TPC_MOE_MAC_F128(a0_1, f1, x0_c);
    TPC_MOE_MAC_F128(a1_0, f0, x1_c); TPC_MOE_MAC_F128(a1_1, f1, x1_c);
    TPC_MOE_MAC_F128(a2_0, f0, x2_c); TPC_MOE_MAC_F128(a2_1, f1, x2_c);
    TPC_MOE_MAC_F128(a3_0, f0, x3_c); TPC_MOE_MAC_F128(a3_1, f1, x3_c);
    w0_c = w0_n; w1_c = w1_n; x0_c = x0_n; x1_c = x1_n; x2_c = x2_n; x3_c = x3_n;
  }
  {
    float128 f0 = convert_bfloat128_to_float128(w0_c, SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(w1_c, SW_LINEAR);
    TPC_MOE_MAC_F128(a0_0, f0, x0_c); TPC_MOE_MAC_F128(a0_1, f1, x0_c);
    TPC_MOE_MAC_F128(a1_0, f0, x1_c); TPC_MOE_MAC_F128(a1_1, f1, x1_c);
    TPC_MOE_MAC_F128(a2_0, f0, x2_c); TPC_MOE_MAC_F128(a2_1, f1, x2_c);
    TPC_MOE_MAC_F128(a3_0, f0, x3_c); TPC_MOE_MAC_F128(a3_1, f1, x3_c);
  }
  tpc_moe_256x4_t res;
  res.t0_0 = a0_0; res.t0_1 = a0_1; res.t1_0 = a1_0; res.t1_1 = a1_1;
  res.t2_0 = a2_0; res.t2_1 = a2_1; res.t3_0 = a3_0; res.t3_1 = a3_1;
  return res;
}

static inline tpc_moe_256_t tpc_moe_proj1x256_tail_cnt1(
    tensor x_f32, tensor w, tensor w_scale,
    int le, int n0, int valid_n, int K, int r0) {
  (void)w_scale;
  tpc_moe_256_t res;
  if (valid_n >= 128) {
    res.v0 = tpc_moe_bf16_proj1x128_cnt1(x_f32, w, le, n0, K, r0);
    if (valid_n > 128) {
      res.v1 = tpc_moe_bf16_proj1x128_partial_cnt1(x_f32, w, le, n0 + 128, valid_n - 128, K, r0);
    } else {
      res.v1 = (float128){(float64)0.0f, (float64)0.0f};
    }
  } else {
    res.v0 = tpc_moe_bf16_proj1x128_partial_cnt1(x_f32, w, le, n0, valid_n, K, r0);
    res.v1 = (float128){(float64)0.0f, (float64)0.0f};
  }
  return res;
}

#elif MOE_QUANT_MODE == 2
#include "tpc_moe_mxfp4.h"
#else
#error "MOE_QUANT_MODE must be 0 (BF16), 1 (FP8), or 2 (MXFP4)"
#endif

#endif  // GAUDI_KERNELS_TPC_MOE_N128_MAC_H_
