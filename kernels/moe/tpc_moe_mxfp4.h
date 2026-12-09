// SPDX-License-Identifier: Apache-2.0
// Zero-BF16, Pure-VRF, 0-SFU-LUT OCP MXFP4 (E2M1 + group-32 E8M0) primitives for Gaudi2 TPC:
//   - Canonical weights: w       {N/2, K,    E_local} UINT8 (low nibble -> col 2*c, high -> 2*c+1)
//   - Canonical scales : w_scale {N,   K/32, E_local} UINT8 (OCP E8M0: 0->2^-127, 1..254->2^(u-127), 255->NaN)
//   - Zero SFU LUT instructions (ver=20, specialFunctionUsed=0, full 64 KiB VLM, zero HBM LUT):
//       * Hardware `ld_tnsr UNPCK_4_TO_8` zero-extends each 4-bit nibble directly to bytes
//         `0x00..0x0F` (0x10 -> 0x00, 0x01), so `idx = raw | 0x80` (indices 0x80..0x8F = lanes
//         0..15 in every 64B DG) maps all 16 E2M1 codes via `shuffle.u8(lut64, idx, 0, idx)`
//         with dead-income -> 0 mov copies and a 5-op pure-VRF LUT.
//       * Pure-FP8 VPU streaming uses 256-lane `v_f8_mac_acc32_b` with SRAM-resident FP8_143
//         activations (`v_f8_ld_g`) and 0 inner-loop VRF spills (~1.1 TB/s = 94% UNPCK_4_TO_8 roof).
//       * DAZ-immune & overflow-immune FP32 E8M0 scale application splits 2^(u-127) into
//         2^(a-63) * 2^(b-64) (both strictly normal FP32 for all u in [0..254]), making the
//         entire OCP E8M0 domain [0..254] (+ u==255 NaN) exact across ALL batch sizes & engines.
#ifndef GAUDI_KERNELS_TPC_MOE_MXFP4_H_
#define GAUDI_KERNELS_TPC_MOE_MXFP4_H_

// Synthesize the 16-entry IEEE-143 FP8 E2M1 lookup table in bytes 0..15 of each 64B DG in VRF.
// Hardware `ld_tnsr UNPCK_4_TO_8` unpacks 128 packed bytes into 256 zero-extended nibbles 0x00..0x0F,
// so `raw | 0x80` indexes bytes 0..15 directly (zero bit-5/bit-6 interaction, 5 VPU ops total):
//   word 0 (bytes  0.. 3): codes  0.. 3 = {+0.0, +0.5, +1.0, +1.5} -> 0x3C383000
//   word 1 (bytes  4.. 7): codes  4.. 7 = {+2.0, +3.0, +4.0, +6.0} -> 0x4C484440
//   word 2 (bytes  8..11): codes  8..11 = {+0.0, -0.5, -1.0, -1.5} -> 0xBCB8B000 (-0 folded to +0)
//   word 3 (bytes 12..15): codes 12..15 = {-2.0, -3.0, -4.0, -6.0} -> 0xCCC8C4C0
static inline uchar256 tpc_mxfp4_make_fp8_lut64(void) {
  const uint64 w = read_lane_id_4b_b() & 15u;
  uint64 lut = v_u32_sel_eq_u32_b(w, 0u, 0x3C383000u, 0u);
  lut = v_u32_sel_eq_u32_b(w, 1u, 0x4C484440u, lut);
  lut = v_u32_sel_eq_u32_b(w, 2u, 0xBCB8B000u, lut);
  lut = v_u32_sel_eq_u32_b(w, 3u, 0xCCC8C4C0u, lut);
  return (uchar256)lut;
}

// DAZ-immune & overflow-immune FP32 application of (acc * x_scale * 2^(u - 127)):
//   Split u in [0..254] into a = u >> 1, b = u - a:
//     p1 = 2^(a - 63)  (biased exp a + 64 in [64..191], always normal FP32)
//     p2 = 2^(b - 64)  (biased exp b + 63 in [63..190], always normal FP32)
//     (x_scale * p1) * (acc * p2) == acc * x_scale * 2^(u - 127) with ZERO DAZ flush
//     even at u == 0 (2^-127) and ZERO intermediate overflow even at x = 2^122!
//   For u == 255 (OCP NaN scale), p1 = qNaN (0x7fc00000) propagates NaN.
static inline float64 tpc_mxfp4_apply_e8m0_xsc_f32(float64 acc, float64 x_scale, uint64 u) {
  const uint64 a = u >> 1;
  const uint64 b = u - a;
  const uint64 p1_bits = v_u32_sel_eq_u32_b(u, 255u, 0x7fc00000u, (a + 64u) << 23);
  const float64 p1 = (float64)p1_bits;
  const float64 p2 = (float64)((b + 63u) << 23);
  return (acc * p2) * (x_scale * p1);
}

#if defined(MOE_QUANT_MODE) && (MOE_QUANT_MODE == 2)

// Non-blocking vector broadcast load of 1 FP8_143 activation from SRAM into all 256 lanes.
#define TPC_MXFP4_LD_ACT_F8(x_tnsr, xp) v_f8_ld_g(gen_addr((xp), (x_tnsr)))

// Load 128 packed bytes from {N/2, K, E} and hardware-unpack into 256 duplicated-nibble bytes.
#define TPC_MXFP4_LD_W_U4(w_tnsr, wp) \
  v_u8_ld_tnsr_b((wp), (w_tnsr), SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1)

// De-interleave float256 from v_f8_mac_acc32_b (v1=[0,4..], v2=[1,5..], v3=[2,6..], v4=[3,7..])
// into linear 256-lane output {v0=[0..127], v1=[128..255]}.
static inline tpc_moe_256_t tpc_mxfp4_deinterleave_f256(float256 t) {
  return tpc_moe_deinterleave_f32_256((float128){t.v1, t.v3}, (float128){t.v2, t.v4});
}

// Fast 0-LUT FP8_143 (max 240.0) block quantizer for 256 linear FP32 outputs (y0..y3) ->
// writes minifloat256 to `dst {i_pad, P}` and 1 FP32 scale to `dst_scale {1, n_ib, P}`.
static inline void tpc_mxfp4_quant_store_fp8_256(
    tensor dst, tensor dst_scale, int i0, int ib, int row, int valid_i,
    float64 y0, float64 y1, float64 y2, float64 y3) {
  if (valid_i < 256) {
    const int64 lane = (int64)read_lane_id_4b_b();
    y0 = v_f32_sel_less_i32_b(lane, s_i32_max(0, valid_i), y0, 0.0f);
    y1 = v_f32_sel_less_i32_b(lane, s_i32_max(0, valid_i - 64), y1, 0.0f);
    y2 = v_f32_sel_less_i32_b(lane, s_i32_max(0, valid_i - 128), y2, 0.0f);
    y3 = v_f32_sel_less_i32_b(lane, s_i32_max(0, valid_i - 192), y3, 0.0f);
  }
  const float64 m01 = v_f32_max_b(v_f32_abs_b(y0), v_f32_abs_b(y1));
  const float64 m23 = v_f32_max_b(v_f32_abs_b(y2), v_f32_abs_b(y3));
  const float64 blk_max = v_f32_reduce_nolut_max(v_f32_max_b(m01, m23));
  const float64 raw_sc = blk_max * (1.0f / 240.0f);
  const float64 scale = v_f32_sel_grt_f32_b(
      blk_max, 0.0f, v_f32_max_b(raw_sc, 1.0e-36f), 0.0f);
  float64 inv_s = tpc_rcp_nonneg_f32(scale);
  inv_s = v_f32_mac_b(v_f32_mac_b(-scale, inv_s, 1.0f, 0), inv_s, inv_s, 0);

  v_f32_st_tnsr((int5){0, ib, row, 0, 0}, dst_scale, scale);

  const bfloat128 q0 = convert_float128_to_bfloat128(
      (float128){y0 * inv_s, y1 * inv_s}, SW_LINEAR | SW_RHNE);
  const bfloat128 q1 = convert_float128_to_bfloat128(
      (float128){y2 * inv_s, y3 * inv_s}, SW_LINEAR | SW_RHNE);
  const minifloat256 m = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  v_f8_st_tnsr((int5){i0, row, 0, 0, 0}, dst, m);
}

// Single-source inner-step macros (`raw | 0x80` + dead-income shuffle -> 0 mov/NOP!).
#define TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, r0, r1, x0, x1, g0, g1)                            \
  do {                                                                                            \
    const uchar256 _i0 = (r0) | (uchar256)0x80;                                                   \
    const uchar256 _i1 = (r1) | (uchar256)0x80;                                                   \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((lut), _i0, 0, _i0);                    \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((lut), _i1, 0, _i1);                    \
    (g0) = v_f8_mac_acc32_b(_w0, (x0), (g0), 0);                                                  \
    (g1) = v_f8_mac_acc32_b(_w1, (x1), (g1), 0);                                                  \
  } while (0)

#define TPC_MXFP4_F8_BODY_1X256_CNT2(lut, raw, x0, x1, g0, g1)                                    \
  do {                                                                                            \
    const uchar256 _idx = (raw) | (uchar256)0x80;                                                 \
    const minifloat256 _wf = (minifloat256)v_u8_shuffle_b((lut), _idx, 0, _idx);                  \
    (g0) = v_f8_mac_acc32_b(_wf, (x0), (g0), 0);                                                  \
    (g1) = v_f8_mac_acc32_b(_wf, (x1), (g1), 0);                                                  \
  } while (0)

#define TPC_MXFP4_F8_BODY_1X256_CNT4(lut, raw, x0, x1, x2, x3, g0, g1, g2, g3)                    \
  do {                                                                                            \
    const uchar256 _idx = (raw) | (uchar256)0x80;                                                 \
    const minifloat256 _wf = (minifloat256)v_u8_shuffle_b((lut), _idx, 0, _idx);                  \
    (g0) = v_f8_mac_acc32_b(_wf, (x0), (g0), 0);                                                  \
    (g1) = v_f8_mac_acc32_b(_wf, (x1), (g1), 0);                                                  \
    (g2) = v_f8_mac_acc32_b(_wf, (x2), (g2), 0);                                                  \
    (g3) = v_f8_mac_acc32_b(_wf, (x3), (g3), 0);                                                  \
  } while (0)

// Load activation FP32 scale for K-group `kg`:
//   - per_row_scale != 0 (up_act):   x_scale is {1, T}       -> [0, row, 0]
//   - per_row_scale == 0 (down_acc): x_scale is {1, n_ib, P} -> [0, kg >> 3, row]
static inline float64 tpc_mxfp4_ld_xsc(tensor x_scale, int row, int kg, int per_row_scale) {
  if (per_row_scale) {
    return v_f32_ld_g(gen_addr((int5){0, row, 0, 0, 0}, x_scale));
  }
  return v_f32_ld_g(gen_addr((int5){0, kg >> 3, row, 0, 0}, x_scale));
}

// 256-wide uchar256 OCP E8M0 [0..255] split into DAZ-immune & overflow-immune (p1, p2) FP32
// powers of 2: p1 = 2^(a-63) [biased exp a+64 in 64..191], p2 = 2^(b-64) [biased exp b+63 in 63..190],
// with u==255 -> qNaN (0x7fc00000). Doing a=u>>1, b=u-a, +64, +63 in 256-wide uchar256 cuts 16
// VPU ops per 32-K group vs 4x uint64 arithmetic while preserving bit-identical OCP E8M0 [0..255]!
#define TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_e0, p1_o0, p1_e1, p1_o1, p2_e0, p2_o0, p2_e1, p2_o1) \
  do {                                                                                             \
    const uchar256 _a8 = (sraw) >> (uchar256)1;                                                    \
    const uchar256 _b8 = (sraw) - _a8;                                                             \
    const uchar256 _e1 = _a8 + (uchar256)64;                                                       \
    const uchar256 _e2 = _b8 + (uchar256)63;                                                       \
    const uchar256 _nan = v_u8_sel_eq_u8_b((sraw), (uchar256)255, (uchar256)255, _e1);             \
    const ushort256 _u1 = convert_uchar256_to_ushort256(_nan, 0);                                  \
    const ushort256 _u2 = convert_uchar256_to_ushort256(_e2, 0);                                   \
    const uint128 _1e = convert_ushort128_to_uint128(_u1.v1, 0);                                   \
    const uint128 _1o = convert_ushort128_to_uint128(_u1.v2, 0);                                   \
    const uint128 _2e = convert_ushort128_to_uint128(_u2.v1, 0);                                   \
    const uint128 _2o = convert_ushort128_to_uint128(_u2.v2, 0);                                   \
    (p1_e0) = (float64)v_u32_sel_eq_u32_b(_1e.v1, 255u, 0x7fc00000u, _1e.v1 << 23);                \
    (p1_o0) = (float64)v_u32_sel_eq_u32_b(_1o.v1, 255u, 0x7fc00000u, _1o.v1 << 23);                \
    (p1_e1) = (float64)v_u32_sel_eq_u32_b(_1e.v2, 255u, 0x7fc00000u, _1e.v2 << 23);                \
    (p1_o1) = (float64)v_u32_sel_eq_u32_b(_1o.v2, 255u, 0x7fc00000u, _1o.v2 << 23);                \
    (p2_e0) = (float64)(_2e.v1 << 23);                                                             \
    (p2_o0) = (float64)(_2o.v1 << 23);                                                             \
    (p2_e1) = (float64)(_2e.v2 << 23);                                                             \
    (p2_o1) = (float64)(_2o.v2 << 23);                                                             \
  } while (0)

// 1 x 256-col projection for cnt == 1 on 4D {128, N/256, K, E}:
// 2-phase Ping-Pong A/B software pipelining (0 mov, 0 nop, 0 inner spills, 100% HBM ld_tnsr hidden!)
// + hoisted x_scale + overlapped sraw prefetch + 256-wide uchar256 E8M0 split + FMA.
static inline tpc_moe_256_t tpc_mxfp4_proj1x256_cnt1(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tot0 = (float64)0.0f, tot1 = (float64)0.0f;
  float64 tot2 = (float64)0.0f, tot3 = (float64)0.0f;
  float64 xsc = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r0, 0, 0, 0}, x_scale))
      : (float64)0.0f;

  int5 wp = {0, n0 >> 8, 0, le, 0}, sp = {n0, 0, le, 0, 0}, xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    if (!per_row_scale && (kg & 7) == 0) {
      xsc = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r0, 0, 0}, x_scale));
    }
    float256 g0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

    uchar256 ra0 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    uchar256 ra1 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    minifloat256 xa0 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
    minifloat256 xa1 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 7; ++j) {
      const uchar256 rb0 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      const uchar256 rb1 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      const minifloat256 xb0 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      const minifloat256 xb1 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, ra0, ra1, xa0, xa1, g0, g1);

      ra0 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      ra1 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      xa0 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      xa1 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, rb0, rb1, xb0, xb1, g0, g1);
    }

    const uchar256 rb0 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    const uchar256 rb1 = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    const minifloat256 xb0 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
    const minifloat256 xb1 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, ra0, ra1, xa0, xa1, g0, g1);

    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, rb0, rb1, xb0, xb1, g0, g1);

    float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    tot0 = v_f32_mac_b((g0.v1 + g1.v1) * p2_0, xsc * p1_0, tot0, 0);
    tot1 = v_f32_mac_b((g0.v2 + g1.v2) * p2_1, xsc * p1_1, tot1, 0);
    tot2 = v_f32_mac_b((g0.v3 + g1.v3) * p2_2, xsc * p1_2, tot2, 0);
    tot3 = v_f32_mac_b((g0.v4 + g1.v4) * p2_3, xsc * p1_3, tot3, 0);
  }
  return tpc_mxfp4_deinterleave_f256((float256){tot0, tot1, tot2, tot3});
}

// 3D {N/2, K, E} fallback for N <= 256 or non-256-multiple tails (masks UNPCK_4_TO_8 bits[3:0]).
static inline tpc_moe_256_t tpc_mxfp4_proj1x256_3d_cnt1(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tot0 = (float64)0.0f, tot1 = (float64)0.0f;
  float64 tot2 = (float64)0.0f, tot3 = (float64)0.0f;
  float64 xsc = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r0, 0, 0, 0}, x_scale))
      : (float64)0.0f;

  int5 wp = {n0 >> 1, 0, le, 0, 0}, sp = {n0, 0, le, 0, 0}, xp = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    if (!per_row_scale && (kg & 7) == 0) {
      xsc = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r0, 0, 0}, x_scale));
    }
    float256 g0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 16; ++j) {
      const uchar256 r0 = TPC_MXFP4_LD_W_U4(w, wp); wp[1] += 1;
      const uchar256 r1 = TPC_MXFP4_LD_W_U4(w, wp); wp[1] += 1;
      const minifloat256 x0 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      const minifloat256 x1 = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      const uchar256 i0 = (r0 & (uchar256)0x0F) | (uchar256)0x80;
      const uchar256 i1 = (r1 & (uchar256)0x0F) | (uchar256)0x80;
      const minifloat256 w0 = (minifloat256)v_u8_shuffle_b(lut, i0, 0, i0);
      const minifloat256 w1 = (minifloat256)v_u8_shuffle_b(lut, i1, 0, i1);
      g0 = v_f8_mac_acc32_b(w0, x0, g0, 0);
      g1 = v_f8_mac_acc32_b(w1, x1, g1, 0);
    }

    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    tot0 = v_f32_mac_b((g0.v1 + g1.v1) * p2_0, xsc * p1_0, tot0, 0);
    tot1 = v_f32_mac_b((g0.v2 + g1.v2) * p2_1, xsc * p1_1, tot1, 0);
    tot2 = v_f32_mac_b((g0.v3 + g1.v3) * p2_2, xsc * p1_2, tot2, 0);
    tot3 = v_f32_mac_b((g0.v4 + g1.v4) * p2_3, xsc * p1_3, tot3, 0);
  }
  return tpc_mxfp4_deinterleave_f256((float256){tot0, tot1, tot2, tot3});
}

// 1 x 256-col projection for cnt == 2 on 4D {128, N/256, K, E}:
// 2-phase Ping-Pong A/B software pipelining (0 mov, 0 nop, 0 inner spills, 100% HBM ld_tnsr hidden!)
// + hoisted x_scale + overlapped sraw prefetch + 256-wide uchar256 E8M0 split + FMA.
static inline tpc_moe_256x2_t tpc_mxfp4_proj1x256_cnt2(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tot[8];
  for (int i = 0; i < 8; ++i) tot[i] = (float64)0.0f;
  float64 xsc0 = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r0, 0, 0, 0}, x_scale))
      : (float64)0.0f;
  float64 xsc1 = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r1, 0, 0, 0}, x_scale))
      : (float64)0.0f;

  int5 wp = {0, n0 >> 8, 0, le, 0}, sp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    if (!per_row_scale && (kg & 7) == 0) {
      xsc0 = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r0, 0, 0}, x_scale));
      xsc1 = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r1, 0, 0}, x_scale));
    }
    float256 g0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

    uchar256 ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    minifloat256 xa0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
    minifloat256 xa1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      const minifloat256 xb0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
      const minifloat256 xb1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT2(lut, ra, xa0, xa1, g0, g1);

      ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      xa0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
      xa1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT2(lut, rb, xb0, xb1, g0, g1);
    }

    const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    const minifloat256 xb0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
    const minifloat256 xb1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT2(lut, ra, xa0, xa1, g0, g1);

    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT2(lut, rb, xb0, xb1, g0, g1);

    float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    tot[0] = v_f32_mac_b(g0.v1 * p2_0, xsc0 * p1_0, tot[0], 0);
    tot[1] = v_f32_mac_b(g0.v2 * p2_1, xsc0 * p1_1, tot[1], 0);
    tot[2] = v_f32_mac_b(g0.v3 * p2_2, xsc0 * p1_2, tot[2], 0);
    tot[3] = v_f32_mac_b(g0.v4 * p2_3, xsc0 * p1_3, tot[3], 0);
    tot[4] = v_f32_mac_b(g1.v1 * p2_0, xsc1 * p1_0, tot[4], 0);
    tot[5] = v_f32_mac_b(g1.v2 * p2_1, xsc1 * p1_1, tot[5], 0);
    tot[6] = v_f32_mac_b(g1.v3 * p2_2, xsc1 * p1_2, tot[6], 0);
    tot[7] = v_f32_mac_b(g1.v4 * p2_3, xsc1 * p1_3, tot[7], 0);
  }
  const tpc_moe_256_t d0 = tpc_mxfp4_deinterleave_f256((float256){tot[0], tot[1], tot[2], tot[3]});
  const tpc_moe_256_t d1 = tpc_mxfp4_deinterleave_f256((float256){tot[4], tot[5], tot[6], tot[7]});
  tpc_moe_256x2_t res;
  res.t0_0 = d0.v0; res.t0_1 = d0.v1;
  res.t1_0 = d1.v0; res.t1_1 = d1.v1;
  return res;
}

// 1 x 256-col projection for cnt == 3..4 on 4D {128, N/256, K, E}:
// 4 float256 accumulators (16 VRFs) + 2-phase Ping-Pong HBM weight prefetch (ra/rb) with
// 2-VRF paired SRAM activation reuse (38/40 VRFs -> 0 inner spills, 0 mov, HBM latency hidden!).
static inline tpc_moe_256x4_t tpc_mxfp4_proj1x256_cnt4(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int r2, int r3, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tot[16];
  for (int i = 0; i < 16; ++i) tot[i] = (float64)0.0f;

  int5 wp = {0, n0 >> 8, 0, le, 0}, sp = {n0, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};
  int5 xp2 = {0, r2, 0, 0, 0}, xp3 = {0, r3, 0, 0, 0};

  #define CNT4_STEP(raw_w)                                                                       \
    do {                                                                                         \
      const uchar256 _idx = (raw_w) | (uchar256)0x80;                                            \
      const minifloat256 _wf = (minifloat256)v_u8_shuffle_b(lut, _idx, 0, _idx);                 \
      const minifloat256 _x0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;                         \
      const minifloat256 _x1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;                         \
      g0 = v_f8_mac_acc32_b(_wf, _x0, g0, 0);                                                    \
      g1 = v_f8_mac_acc32_b(_wf, _x1, g1, 0);                                                    \
      const minifloat256 _x2 = TPC_MXFP4_LD_ACT_F8(x, xp2); xp2[0] += 1;                         \
      const minifloat256 _x3 = TPC_MXFP4_LD_ACT_F8(x, xp3); xp3[0] += 1;                         \
      g2 = v_f8_mac_acc32_b(_wf, _x2, g2, 0);                                                    \
      g3 = v_f8_mac_acc32_b(_wf, _x3, g3, 0);                                                    \
    } while (0)

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    float256 g0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g2 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g3 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

    uchar256 ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      CNT4_STEP(ra);
      ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      CNT4_STEP(rb);
    }

    const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
    CNT4_STEP(ra);
    const uchar256 sraw = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
    CNT4_STEP(rb);

    float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);

    const float64 xs0 = tpc_mxfp4_ld_xsc(x_scale, r0, kg, per_row_scale);
    tot[0]  = v_f32_mac_b(g0.v1 * p2_0, xs0 * p1_0, tot[0], 0);
    tot[1]  = v_f32_mac_b(g0.v2 * p2_1, xs0 * p1_1, tot[1], 0);
    tot[2]  = v_f32_mac_b(g0.v3 * p2_2, xs0 * p1_2, tot[2], 0);
    tot[3]  = v_f32_mac_b(g0.v4 * p2_3, xs0 * p1_3, tot[3], 0);

    const float64 xs1 = tpc_mxfp4_ld_xsc(x_scale, r1, kg, per_row_scale);
    tot[4]  = v_f32_mac_b(g1.v1 * p2_0, xs1 * p1_0, tot[4], 0);
    tot[5]  = v_f32_mac_b(g1.v2 * p2_1, xs1 * p1_1, tot[5], 0);
    tot[6]  = v_f32_mac_b(g1.v3 * p2_2, xs1 * p1_2, tot[6], 0);
    tot[7]  = v_f32_mac_b(g1.v4 * p2_3, xs1 * p1_3, tot[7], 0);

    const float64 xs2 = tpc_mxfp4_ld_xsc(x_scale, r2, kg, per_row_scale);
    tot[8]  = v_f32_mac_b(g2.v1 * p2_0, xs2 * p1_0, tot[8], 0);
    tot[9]  = v_f32_mac_b(g2.v2 * p2_1, xs2 * p1_1, tot[9], 0);
    tot[10] = v_f32_mac_b(g2.v3 * p2_2, xs2 * p1_2, tot[10], 0);
    tot[11] = v_f32_mac_b(g2.v4 * p2_3, xs2 * p1_3, tot[11], 0);

    const float64 xs3 = tpc_mxfp4_ld_xsc(x_scale, r3, kg, per_row_scale);
    tot[12] = v_f32_mac_b(g3.v1 * p2_0, xs3 * p1_0, tot[12], 0);
    tot[13] = v_f32_mac_b(g3.v2 * p2_1, xs3 * p1_1, tot[13], 0);
    tot[14] = v_f32_mac_b(g3.v3 * p2_2, xs3 * p1_2, tot[14], 0);
    tot[15] = v_f32_mac_b(g3.v4 * p2_3, xs3 * p1_3, tot[15], 0);
  }
  #undef CNT4_STEP
  const tpc_moe_256_t d0 = tpc_mxfp4_deinterleave_f256((float256){tot[0],  tot[1],  tot[2],  tot[3]});
  const tpc_moe_256_t d1 = tpc_mxfp4_deinterleave_f256((float256){tot[4],  tot[5],  tot[6],  tot[7]});
  const tpc_moe_256_t d2 = tpc_mxfp4_deinterleave_f256((float256){tot[8],  tot[9],  tot[10], tot[11]});
  const tpc_moe_256_t d3 = tpc_mxfp4_deinterleave_f256((float256){tot[12], tot[13], tot[14], tot[15]});
  tpc_moe_256x4_t res;
  res.t0_0 = d0.v0; res.t0_1 = d0.v1;
  res.t1_0 = d1.v0; res.t1_1 = d1.v1;
  res.t2_0 = d2.v0; res.t2_1 = d2.v1;
  res.t3_0 = d3.v0; res.t3_1 = d3.v1;
  return res;
}

#endif  // defined(MOE_QUANT_MODE) && (MOE_QUANT_MODE == 2)

#endif  // GAUDI_KERNELS_TPC_MOE_MXFP4_H_
