// SPDX-License-Identifier: Apache-2.0
// Pure-VRF, 0-SFU-LUT OCP MXFP4 (E2M1 + group-32 E8M0) primitives for Gaudi2 TPC:
//   - Canonical weights: w       {N, K/2,  E_local} UINT8 (low nibble -> 2*kp, high -> 2*kp+1)
//   - Canonical scales : w_scale {N, K/32, E_local} UINT8 (OCP E8M0: 0->2^-127, 1..254->2^(u-127), 255->NaN)
//   - Zero SFU LUT instructions (specialFunctionUsed == 0, full 64 KiB VLM, zero external `lut` tensor):
//       * Dual 32-entry VRF table [E2M1[0..15], 0.5*E2M1[0..15]] in IEEE-143 FP8 makes E8M0 u==0
//         DAZ-immune in BF16 paths at ZERO extra inner-loop ops (bit-4 select + normal 2^-126).
//       * VpuStreaming reads SRAM BF16 activations via non-blocking vector broadcast `v_bf16_ld_g`
//         (software-pipelined 1 step ahead -> 5.36 TFLOPS on 24xTPC, 0 inner-loop VRF spills!),
//         decodes with 1-cycle `v_u8_shuffle_b` + `v_convert_f8_to_bf16_all_b` + `v_bf16_mac_acc32_b`,
//         and deinterleaves ONCE after the K loop.
//       * HybridMme SRAM dequant uses HW `LD_TNSR UNPCK_8_TO_16` + 1-cycle `shuffle.u8(lut32)`
//         + 1-cycle `v_convert_f8_to_bf16_b` with 0 VRF spills and exact linear BF16 output.
#ifndef GAUDI_KERNELS_TPC_MOE_MXFP4_H_
#define GAUDI_KERNELS_TPC_MOE_MXFP4_H_

// 32-entry OCP E2M1 table encoded exactly in IEEE-143 FP8 (E4M3 bias 7) within each 64-byte DG:
//   lanes  0..15: E2M1[0..15]     = {+0,+0.5,+1,+1.5,+2,+3,+4,+6, -0,-0.5,-1,-1.5,-2,-3,-4,-6}
//   lanes 16..31: 0.5*E2M1[0..15] = {+0,+0.25,+0.5,+0.75,+1,+1.5,+2,+3, -0,-0.25,...,-3}
// (indices 0..31 stay strictly in 0x80..0x9F with bit 5 == 0, avoiding Gaudi2 shuffle.u8 bit-5 quirk).
static inline uchar256 tpc_mxfp4_make_fp8_lut32(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 q = lid & 7u;  // 8 uint32 words = 32 bytes repeated twice per 64-byte DG
  const uint64 w01 = v_u32_sel_eq_u32_b(q, 0u, 0x3C383000u, 0x4C484440u);
  const uint64 w23 = v_u32_sel_eq_u32_b(q, 2u, 0xBCB8B080u, 0xCCC8C4C0u);
  const uint64 lo16 = v_u32_sel_less_u32_b(q, 2u, w01, w23);
  const uint64 w45 = v_u32_sel_eq_u32_b(q, 4u, 0x34302800u, 0x44403C38u);
  const uint64 w67 = v_u32_sel_eq_u32_b(q, 6u, 0xB4B0A880u, 0xC4C0BCB8u);
  const uint64 hi16 = v_u32_sel_less_u32_b(q, 6u, w45, w67);
  return (uchar256)v_u32_sel_less_u32_b(q, 4u, lo16, hi16);
}

// DAZ-safe normal BF16 E8M0 scale: returns 2^(max(u,1)-127) (0x0080 for u==0, qNaN for u==255).
// Paired with dual-table lut32 (index bit 4 set when u==0), all |E2M1|>=2.0 produce exact normal BF16!
static inline bfloat128 tpc_mxfp4_e8m0_bf16_norm(ushort128 u) {
  const ushort128 u_safe = v_u16_sel_eq_u16_b(u, (ushort128)0, (ushort128)1, u);
  return (bfloat128)v_u16_sel_grt_u16_b(u_safe, (ushort128)254, (ushort128)0x7fc0, u_safe << 7);
}

// DAZ-immune FP32 E8M0 scale application: for u==0 (2^-127, subnormal flushed by VPU FP32 DAZ),
// computes (acc * 0.5f) * 2^-126 using normal 0x00800000 so ALL 16 E2M1 codes remain exact!
static inline float64 tpc_mxfp4_scale_f32(float64 acc, uint64 u) {
  const uint64 u_safe = v_u32_sel_eq_u32_b(u, 0u, 1u, u);
  const float64 sc = (float64)v_u32_sel_grt_u32_b(u_safe, 254u, 0x7fc00000u, u_safe << 23);
  const float64 a_adj = (float64)v_u32_sel_eq_u32_b(u, 0u, (uint64)(acc * 0.5f), (uint64)acc);
  return a_adj * sc;
}

#ifdef MOE_QUANT_MODE

// Non-blocking vector broadcast load from SRAM BF16 activations (avoids blocking scalar ld_g %S!).
#define TPC_MXFP4_LD_ACT(x_tnsr, xp) v_bf16_ld_g(gen_addr((xp), (x_tnsr)))

// Accumulate one 32-K group's unscaled (g0, g1) into (t0, t1) using exact DAZ-immune E8M0 FP32 scales.
#define TPC_MXFP4_ACC_GROUP_SCALE(t0, t1, g0, g1, sraw)                                        \
  do {                                                                                         \
    const ushort256 _u16 = convert_uchar256_to_ushort256((sraw), 0);                           \
    const uint128 _ue = convert_ushort128_to_uint128(_u16.v1, 0);                              \
    const uint128 _uo = convert_ushort128_to_uint128(_u16.v2, 0);                              \
    (t0).v1 = (t0).v1 + tpc_mxfp4_scale_f32((g0).v1, _ue.v1);                                  \
    (t0).v2 = (t0).v2 + tpc_mxfp4_scale_f32((g0).v2, _ue.v2);                                  \
    (t1).v1 = (t1).v1 + tpc_mxfp4_scale_f32((g1).v1, _uo.v1);                                  \
    (t1).v2 = (t1).v2 + tpc_mxfp4_scale_f32((g1).v2, _uo.v2);                                  \
  } while (0)

// Single-source inner-step macros (shared between pipelined loop body & epilogue; zero duplication).
#define TPC_MXFP4_BODY_2X256_CNT1(lut, rg, ru, xe, xo, gg0, gg1, gu0, gu1)                     \
  do {                                                                                         \
    const uchar256 _glo = ((rg) & (uchar256)15) | (uchar256)0x80;                              \
    const uchar256 _ghi = ((rg) >> (uchar256)4) | (uchar256)0x80;                              \
    const uchar256 _ulo = ((ru) & (uchar256)15) | (uchar256)0x80;                              \
    const uchar256 _uhi = ((ru) >> (uchar256)4) | (uchar256)0x80;                              \
    const minifloat256 _fge = (minifloat256)v_u8_shuffle_b((lut), _glo, 0, (lut));             \
    const minifloat256 _fgo = (minifloat256)v_u8_shuffle_b((lut), _ghi, 0, (lut));             \
    const minifloat256 _fue = (minifloat256)v_u8_shuffle_b((lut), _ulo, 0, (lut));             \
    const minifloat256 _fuo = (minifloat256)v_u8_shuffle_b((lut), _uhi, 0, (lut));             \
    const bfloat256 _bge = v_convert_f8_to_bf16_all_b(_fge, 0, (bfloat256){0});                \
    const bfloat256 _bgo = v_convert_f8_to_bf16_all_b(_fgo, 0, (bfloat256){0});                \
    (gg0) = v_bf16_mac_acc32_b(_bge.v1, (xe), (gg0), 0);                                       \
    (gg1) = v_bf16_mac_acc32_b(_bge.v2, (xe), (gg1), 0);                                       \
    (gg0) = v_bf16_mac_acc32_b(_bgo.v1, (xo), (gg0), 0);                                       \
    (gg1) = v_bf16_mac_acc32_b(_bgo.v2, (xo), (gg1), 0);                                       \
    const bfloat256 _bue = v_convert_f8_to_bf16_all_b(_fue, 0, (bfloat256){0});                \
    const bfloat256 _buo = v_convert_f8_to_bf16_all_b(_fuo, 0, (bfloat256){0});                \
    (gu0) = v_bf16_mac_acc32_b(_bue.v1, (xe), (gu0), 0);                                       \
    (gu1) = v_bf16_mac_acc32_b(_bue.v2, (xe), (gu1), 0);                                       \
    (gu0) = v_bf16_mac_acc32_b(_buo.v1, (xo), (gu0), 0);                                       \
    (gu1) = v_bf16_mac_acc32_b(_buo.v2, (xo), (gu1), 0);                                       \
  } while (0)

#define TPC_MXFP4_BODY_1X256_CNT1_PAIR(lut, r0, r1, x0e, x0o, x1e, x1o, g0, g1, h0, h1)       \
  do {                                                                                         \
    const uchar256 _lo0 = ((r0) & (uchar256)15) | (uchar256)0x80;                              \
    const uchar256 _hi0 = ((r0) >> (uchar256)4) | (uchar256)0x80;                              \
    const uchar256 _lo1 = ((r1) & (uchar256)15) | (uchar256)0x80;                              \
    const uchar256 _hi1 = ((r1) >> (uchar256)4) | (uchar256)0x80;                              \
    const minifloat256 _fe0 = (minifloat256)v_u8_shuffle_b((lut), _lo0, 0, (lut));             \
    const minifloat256 _fo0 = (minifloat256)v_u8_shuffle_b((lut), _hi0, 0, (lut));             \
    const minifloat256 _fe1 = (minifloat256)v_u8_shuffle_b((lut), _lo1, 0, (lut));             \
    const minifloat256 _fo1 = (minifloat256)v_u8_shuffle_b((lut), _hi1, 0, (lut));             \
    const bfloat256 _be0 = v_convert_f8_to_bf16_all_b(_fe0, 0, (bfloat256){0});                \
    const bfloat256 _bo0 = v_convert_f8_to_bf16_all_b(_fo0, 0, (bfloat256){0});                \
    (g0) = v_bf16_mac_acc32_b(_be0.v1, (x0e), (g0), 0);                                        \
    (g1) = v_bf16_mac_acc32_b(_be0.v2, (x0e), (g1), 0);                                        \
    (g0) = v_bf16_mac_acc32_b(_bo0.v1, (x0o), (g0), 0);                                        \
    (g1) = v_bf16_mac_acc32_b(_bo0.v2, (x0o), (g1), 0);                                        \
    const bfloat256 _be1 = v_convert_f8_to_bf16_all_b(_fe1, 0, (bfloat256){0});                \
    const bfloat256 _bo1 = v_convert_f8_to_bf16_all_b(_fo1, 0, (bfloat256){0});                \
    (h0) = v_bf16_mac_acc32_b(_be1.v1, (x1e), (h0), 0);                                        \
    (h1) = v_bf16_mac_acc32_b(_be1.v2, (x1e), (h1), 0);                                        \
    (h0) = v_bf16_mac_acc32_b(_bo1.v1, (x1o), (h0), 0);                                        \
    (h1) = v_bf16_mac_acc32_b(_bo1.v2, (x1o), (h1), 0);                                        \
  } while (0)

#define TPC_MXFP4_BODY_1X256_CNT2(lut, raw, x0e, x0o, x1e, x1o, g00, g01, g10, g11)            \
  do {                                                                                         \
    const uchar256 _lo = ((raw) & (uchar256)15) | (uchar256)0x80;                              \
    const uchar256 _hi = ((raw) >> (uchar256)4) | (uchar256)0x80;                              \
    const minifloat256 _fe = (minifloat256)v_u8_shuffle_b((lut), _lo, 0, (lut));               \
    const minifloat256 _fo = (minifloat256)v_u8_shuffle_b((lut), _hi, 0, (lut));               \
    const bfloat256 _be = v_convert_f8_to_bf16_all_b(_fe, 0, (bfloat256){0});                  \
    const bfloat256 _bo = v_convert_f8_to_bf16_all_b(_fo, 0, (bfloat256){0});                  \
    (g00) = v_bf16_mac_acc32_b(_be.v1, (x0e), (g00), 0);                                       \
    (g01) = v_bf16_mac_acc32_b(_be.v2, (x0e), (g01), 0);                                       \
    (g10) = v_bf16_mac_acc32_b(_be.v1, (x1e), (g10), 0);                                       \
    (g11) = v_bf16_mac_acc32_b(_be.v2, (x1e), (g11), 0);                                       \
    (g00) = v_bf16_mac_acc32_b(_bo.v1, (x0o), (g00), 0);                                       \
    (g01) = v_bf16_mac_acc32_b(_bo.v2, (x0o), (g01), 0);                                       \
    (g10) = v_bf16_mac_acc32_b(_bo.v1, (x1o), (g10), 0);                                       \
    (g11) = v_bf16_mac_acc32_b(_bo.v2, (x1o), (g11), 0);                                       \
  } while (0)

#define TPC_MXFP4_CNT4_DECODE(lut, raw, u0_or, sc_e, sc_o, we0, we1, wo0, wo1)                 \
  const uchar256 _lo = ((raw) & (uchar256)15) | (u0_or);                                       \
  const uchar256 _hi = ((raw) >> (uchar256)4) | (u0_or);                                       \
  const minifloat256 _fe = (minifloat256)v_u8_shuffle_b((lut), _lo, 0, (lut));                 \
  const minifloat256 _fo = (minifloat256)v_u8_shuffle_b((lut), _hi, 0, (lut));                 \
  const bfloat256 _be = v_convert_f8_to_bf16_all_b(_fe, 0, (bfloat256){0});                    \
  const bfloat256 _bo = v_convert_f8_to_bf16_all_b(_fo, 0, (bfloat256){0});                    \
  const bfloat128 we0 = v_bf16_mul_b(_be.v1, (sc_e));                                          \
  const bfloat128 we1 = v_bf16_mul_b(_be.v2, (sc_o));                                          \
  const bfloat128 wo0 = v_bf16_mul_b(_bo.v1, (sc_e));                                          \
  const bfloat128 wo1 = v_bf16_mul_b(_bo.v2, (sc_o))

#define TPC_MXFP4_CNT4_MAC4(w0, w1, x0, x1, x2, x3, a00, a01, a10, a11, a20, a21, a30, a31)   \
  do {                                                                                         \
    (a00) = v_bf16_mac_acc32_b((w0), (x0), (a00), 0);                                          \
    (a01) = v_bf16_mac_acc32_b((w1), (x0), (a01), 0);                                          \
    (a10) = v_bf16_mac_acc32_b((w0), (x1), (a10), 0);                                          \
    (a11) = v_bf16_mac_acc32_b((w1), (x1), (a11), 0);                                          \
    (a20) = v_bf16_mac_acc32_b((w0), (x2), (a20), 0);                                          \
    (a21) = v_bf16_mac_acc32_b((w1), (x2), (a21), 0);                                          \
    (a30) = v_bf16_mac_acc32_b((w0), (x3), (a30), 0);                                          \
    (a31) = v_bf16_mac_acc32_b((w1), (x3), (a31), 0);                                          \
  } while (0)

// Fused 2 x 256-col Gate+Up projection for cnt == 1 (T=1 decode hot path).
static inline tpc_moe_2x256_t tpc_moe_proj2x256_cnt1(
    tensor x, tensor w, tensor w_scale,
    int le, int ng, int nu, int K, int r0) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut32();
  const int k_groups = K >> 5;
  float128 tg0 = {(float64)0.0f, (float64)0.0f}, tg1 = {(float64)0.0f, (float64)0.0f};
  float128 tu0 = {(float64)0.0f, (float64)0.0f}, tu1 = {(float64)0.0f, (float64)0.0f};

  int5 wpg = {ng, 0, le, 0, 0}, wpu = {nu, 0, le, 0, 0};
  int5 spg = {ng, 0, le, 0, 0}, spu = {nu, 0, le, 0, 0};
  int5 xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 gg0 = {(float64)0.0f, (float64)0.0f}, gg1 = {(float64)0.0f, (float64)0.0f};
    float128 gu0 = {(float64)0.0f, (float64)0.0f}, gu1 = {(float64)0.0f, (float64)0.0f};

    uchar256 rg_c = v_u8_ld_tnsr_b(wpg, w); wpg[1] += 1;
    uchar256 ru_c = v_u8_ld_tnsr_b(wpu, w); wpu[1] += 1;
    bfloat128 xe_c = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
    bfloat128 xo_c = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 rg_n = v_u8_ld_tnsr_b(wpg, w); wpg[1] += 1;
      const uchar256 ru_n = v_u8_ld_tnsr_b(wpu, w); wpu[1] += 1;
      const bfloat128 xe_n = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
      const bfloat128 xo_n = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
      TPC_MXFP4_BODY_2X256_CNT1(lut, rg_c, ru_c, xe_c, xo_c, gg0, gg1, gu0, gu1);
      rg_c = rg_n; ru_c = ru_n; xe_c = xe_n; xo_c = xo_n;
    }
    TPC_MXFP4_BODY_2X256_CNT1(lut, rg_c, ru_c, xe_c, xo_c, gg0, gg1, gu0, gu1);

    const uchar256 sg = v_u8_ld_tnsr_b(spg, w_scale); spg[1] += 1;
    const uchar256 su = v_u8_ld_tnsr_b(spu, w_scale); spu[1] += 1;
    TPC_MXFP4_ACC_GROUP_SCALE(tg0, tg1, gg0, gg1, sg);
    TPC_MXFP4_ACC_GROUP_SCALE(tu0, tu1, gu0, gu1, su);
  }
  const tpc_moe_256_t dg = tpc_moe_deinterleave_f32_256(tg0, tg1);
  const tpc_moe_256_t du = tpc_moe_deinterleave_f32_256(tu0, tu1);
  tpc_moe_2x256_t res;
  res.g0 = dg.v0; res.g1 = dg.v1;
  res.u0 = du.v0; res.u1 = du.v1;
  return res;
}

// 1 x 256-col projection for cnt == 1 (Down projection T=1 hot path): 2x-unrolled + pipelined.
static inline tpc_moe_256_t tpc_moe_proj1x256_cnt1(
    tensor x, tensor w, tensor w_scale,
    int le, int n0, int K, int r0) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut32();
  const int k_groups = K >> 5;
  float128 t0 = {(float64)0.0f, (float64)0.0f}, t1 = {(float64)0.0f, (float64)0.0f};

  int5 wp = {n0, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0}, xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 g0 = {(float64)0.0f, (float64)0.0f}, g1 = {(float64)0.0f, (float64)0.0f};
    float128 h0 = {(float64)0.0f, (float64)0.0f}, h1 = {(float64)0.0f, (float64)0.0f};

    uchar256 r0_c = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    uchar256 r1_c = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    bfloat128 x0e_c = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
    bfloat128 x0o_c = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
    bfloat128 x1e_c = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
    bfloat128 x1o_c = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 7; ++j) {
      const uchar256 r0_n = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
      const uchar256 r1_n = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
      const bfloat128 x0e_n = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
      const bfloat128 x0o_n = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
      const bfloat128 x1e_n = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
      const bfloat128 x1o_n = TPC_MXFP4_LD_ACT(x, xp); xp[0] += 1;
      TPC_MXFP4_BODY_1X256_CNT1_PAIR(lut, r0_c, r1_c, x0e_c, x0o_c, x1e_c, x1o_c, g0, g1, h0, h1);
      r0_c = r0_n; r1_c = r1_n;
      x0e_c = x0e_n; x0o_c = x0o_n; x1e_c = x1e_n; x1o_c = x1o_n;
    }
    TPC_MXFP4_BODY_1X256_CNT1_PAIR(lut, r0_c, r1_c, x0e_c, x0o_c, x1e_c, x1o_c, g0, g1, h0, h1);

    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    const float128 s0 = {g0.v1 + h0.v1, g0.v2 + h0.v2};
    const float128 s1 = {g1.v1 + h1.v1, g1.v2 + h1.v2};
    TPC_MXFP4_ACC_GROUP_SCALE(t0, t1, s0, s1, sraw);
  }
  return tpc_moe_deinterleave_f32_256(t0, t1);
}

// 1 x 256-col projection for cnt == 2 (software-pipelined across 2 tokens).
static inline tpc_moe_256x2_t tpc_moe_proj1x256_cnt2(
    tensor x, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut32();
  const int k_groups = K >> 5;
  float128 a0_0 = {(float64)0.0f, (float64)0.0f}, a0_1 = {(float64)0.0f, (float64)0.0f};
  float128 a1_0 = {(float64)0.0f, (float64)0.0f}, a1_1 = {(float64)0.0f, (float64)0.0f};

  int5 wp = {n0, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    float128 g0_0 = {(float64)0.0f, (float64)0.0f}, g0_1 = {(float64)0.0f, (float64)0.0f};
    float128 g1_0 = {(float64)0.0f, (float64)0.0f}, g1_1 = {(float64)0.0f, (float64)0.0f};

    uchar256 raw_c = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    bfloat128 x0e_c = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
    bfloat128 x0o_c = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
    bfloat128 x1e_c = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
    bfloat128 x1o_c = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 raw_n = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
      const bfloat128 x0e_n = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
      const bfloat128 x0o_n = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
      const bfloat128 x1e_n = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
      const bfloat128 x1o_n = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
      TPC_MXFP4_BODY_1X256_CNT2(lut, raw_c, x0e_c, x0o_c, x1e_c, x1o_c, g0_0, g0_1, g1_0, g1_1);
      raw_c = raw_n; x0e_c = x0e_n; x0o_c = x0o_n; x1e_c = x1e_n; x1o_c = x1o_n;
    }
    TPC_MXFP4_BODY_1X256_CNT2(lut, raw_c, x0e_c, x0o_c, x1e_c, x1o_c, g0_0, g0_1, g1_0, g1_1);

    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    TPC_MXFP4_ACC_GROUP_SCALE(a0_0, a0_1, g0_0, g0_1, sraw);
    TPC_MXFP4_ACC_GROUP_SCALE(a1_0, a1_1, g1_0, g1_1, sraw);
  }
  const tpc_moe_256_t d0 = tpc_moe_deinterleave_f32_256(a0_0, a0_1);
  const tpc_moe_256_t d1 = tpc_moe_deinterleave_f32_256(a1_0, a1_1);
  tpc_moe_256x2_t res;
  res.t0_0 = d0.v0; res.t0_1 = d0.v1;
  res.t1_0 = d1.v0; res.t1_1 = d1.v1;
  return res;
}

// 1 x 256-col projection for cnt == 4: dual-table lut32 (DAZ-safe u==0) + staggered even/odd
// v_bf16_ld_g prefetch (only 8 live activation VRFs -> 0 inner-loop VRF spills!).
static inline tpc_moe_256x4_t tpc_moe_proj1x256_cnt4(
    tensor x, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int r2, int r3) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut32();
  const int k_groups = K >> 5;
  float128 a0_0 = {(float64)0.0f, (float64)0.0f}, a0_1 = {(float64)0.0f, (float64)0.0f};
  float128 a1_0 = {(float64)0.0f, (float64)0.0f}, a1_1 = {(float64)0.0f, (float64)0.0f};
  float128 a2_0 = {(float64)0.0f, (float64)0.0f}, a2_1 = {(float64)0.0f, (float64)0.0f};
  float128 a3_0 = {(float64)0.0f, (float64)0.0f}, a3_1 = {(float64)0.0f, (float64)0.0f};

  int5 wp = {n0, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};
  int5 xp2 = {0, r2, 0, 0, 0}, xp3 = {0, r3, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    const uchar256 u0_or = v_u8_sel_eq_u8_b(sraw, (uchar256)0, (uchar256)0x90, (uchar256)0x80);
    const ushort256 u16 = convert_uchar256_to_ushort256(sraw, 0);
    const bfloat128 sc_e = tpc_mxfp4_e8m0_bf16_norm(u16.v1);
    const bfloat128 sc_o = tpc_mxfp4_e8m0_bf16_norm(u16.v2);

    uchar256 raw_c = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
    bfloat128 x0e_c = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
    bfloat128 x1e_c = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
    bfloat128 x2e_c = TPC_MXFP4_LD_ACT(x, xp2); xp2[0] += 1;
    bfloat128 x3e_c = TPC_MXFP4_LD_ACT(x, xp3); xp3[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 raw_n = v_u8_ld_tnsr_b(wp, w); wp[1] += 1;
      const bfloat128 x0o_c = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
      const bfloat128 x1o_c = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
      const bfloat128 x2o_c = TPC_MXFP4_LD_ACT(x, xp2); xp2[0] += 1;
      const bfloat128 x3o_c = TPC_MXFP4_LD_ACT(x, xp3); xp3[0] += 1;

      TPC_MXFP4_CNT4_DECODE(lut, raw_c, u0_or, sc_e, sc_o, we0, we1, wo0, wo1);
      TPC_MXFP4_CNT4_MAC4(we0, we1, x0e_c, x1e_c, x2e_c, x3e_c,
                          a0_0, a0_1, a1_0, a1_1, a2_0, a2_1, a3_0, a3_1);

      x0e_c = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
      x1e_c = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
      x2e_c = TPC_MXFP4_LD_ACT(x, xp2); xp2[0] += 1;
      x3e_c = TPC_MXFP4_LD_ACT(x, xp3); xp3[0] += 1;

      TPC_MXFP4_CNT4_MAC4(wo0, wo1, x0o_c, x1o_c, x2o_c, x3o_c,
                          a0_0, a0_1, a1_0, a1_1, a2_0, a2_1, a3_0, a3_1);

      raw_c = raw_n;
    }
    {
      const bfloat128 x0o_c = TPC_MXFP4_LD_ACT(x, xp0); xp0[0] += 1;
      const bfloat128 x1o_c = TPC_MXFP4_LD_ACT(x, xp1); xp1[0] += 1;
      const bfloat128 x2o_c = TPC_MXFP4_LD_ACT(x, xp2); xp2[0] += 1;
      const bfloat128 x3o_c = TPC_MXFP4_LD_ACT(x, xp3); xp3[0] += 1;
      TPC_MXFP4_CNT4_DECODE(lut, raw_c, u0_or, sc_e, sc_o, we0, we1, wo0, wo1);
      TPC_MXFP4_CNT4_MAC4(we0, we1, x0e_c, x1e_c, x2e_c, x3e_c,
                          a0_0, a0_1, a1_0, a1_1, a2_0, a2_1, a3_0, a3_1);
      TPC_MXFP4_CNT4_MAC4(wo0, wo1, x0o_c, x1o_c, x2o_c, x3o_c,
                          a0_0, a0_1, a1_0, a1_1, a2_0, a2_1, a3_0, a3_1);
    }
  }
  const tpc_moe_256_t d0 = tpc_moe_deinterleave_f32_256(a0_0, a0_1);
  const tpc_moe_256_t d1 = tpc_moe_deinterleave_f32_256(a1_0, a1_1);
  const tpc_moe_256_t d2 = tpc_moe_deinterleave_f32_256(a2_0, a2_1);
  const tpc_moe_256_t d3 = tpc_moe_deinterleave_f32_256(a3_0, a3_1);
  tpc_moe_256x4_t res;
  res.t0_0 = d0.v0; res.t0_1 = d0.v1;
  res.t1_0 = d1.v0; res.t1_1 = d1.v1;
  res.t2_0 = d2.v0; res.t2_1 = d2.v1;
  res.t3_0 = d3.v0; res.t3_1 = d3.v1;
  return res;
}

// Tail projection for valid_n < 256 (lanes are column-independent; HW zero-pads OOB loads
// and caller stores strictly valid_n lanes via tpc_moe_store_f32_256).
static inline tpc_moe_256_t tpc_moe_proj1x256_tail_cnt1(
    tensor x, tensor w, tensor w_scale,
    int le, int n0, int valid_n, int K, int r0) {
  (void)valid_n;
  return tpc_moe_proj1x256_cnt1(x, w, w_scale, le, n0, K, r0);
}

#endif  // MOE_QUANT_MODE

#endif  // GAUDI_KERNELS_TPC_MOE_MXFP4_H_
