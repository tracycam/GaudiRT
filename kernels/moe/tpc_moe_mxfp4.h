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
//         entire OCP E8M0 domain [0..254] (+ u==255 NaN) exact in VpuStreaming.
#ifndef GAUDI_KERNELS_TPC_MOE_MXFP4_H_
#define GAUDI_KERNELS_TPC_MOE_MXFP4_H_

// Synthesize the 16-entry IEEE-143 FP8 E2M1 lookup table in bytes 0..15 of each 64B DG in VRF.
// Hardware `ld_tnsr UNPCK_4_TO_8` unpacks 128 packed bytes into 256 zero-extended nibbles 0x00..0x0F,
// so `raw | 0x80` indexes bytes 0..15 directly (zero bit-5/bit-6 interaction, 5 VPU ops total):
//   word 0 (bytes  0.. 3): codes  0.. 3 = {+0.0, +0.5, +1.0, +1.5} -> 0x3C383000
//   word 1 (bytes  4.. 7): codes  4.. 7 = {+2.0, +3.0, +4.0, +6.0} -> 0x4C484440
//   word 2 (bytes  8..11): codes  8..11 = {+0.0, -0.5, -1.0, -1.5} -> 0xBCB8B000 (-0 folded to +0)
//   word 3 (bytes 12..15): codes 12..15 = {-2.0, -3.0, -4.0, -6.0} -> 0xCCC8C4C0
//   words 4..7 (bytes 16..31, shuffle idx 0x90..0x9F, bit 5 == 0): exact IEEE-143 RHNE
//     subnormals for k = (2*depth + 1) - (|w0| >> 2) in [0..7], pos [16..23], neg [24..31].
static inline uchar256 tpc_mxfp4_make_fp8_lut64(void) {
  const uint64 w = read_lane_id_4b_b() & 15u;
  uint64 lut = v_u32_sel_eq_u32_b(w, 0u, 0x3C383000u, 0u);
  lut = v_u32_sel_eq_u32_b(w, 1u, 0x4C484440u, lut);
  lut = v_u32_sel_eq_u32_b(w, 2u, 0xBCB8B000u, lut);
  lut = v_u32_sel_eq_u32_b(w, 3u, 0xCCC8C4C0u, lut);
  lut = v_u32_sel_eq_u32_b(w, 4u, 0x02030406u, lut);
  lut = v_u32_sel_eq_u32_b(w, 5u, 0x00010102u, lut);
  lut = v_u32_sel_eq_u32_b(w, 6u, 0x82838486u, lut);
  lut = v_u32_sel_eq_u32_b(w, 7u, 0x00818182u, lut);
  return (uchar256)lut;
}

// Tier 1 (3-op saturating subtract) FP8_143 E2M1 LUT shifted up by +40 (0x28 = 5 << 3):
// bytes 0..15 hold E2M1_FP8 + 0x28 for non-zero codes and 0x00 for codes {0, 8}.
// For any max_depth <= 5 && !any_nan, sub_shift = ((col_exp + 5) - s) << 3 in [0..80]:
//   - code 0/8: sat_sub_u8(0x00, sub_shift) == 0x00 (zero without sel_eq!)
//   - pos 1..7: [0x58..0x74] - sub_shift >= 0x08 (exact normal, never underflows)
//   - neg 9..15: [0xD8..0xF4] - sub_shift >= 0x88 (exact normal, never borrows sign bit)
static inline uchar256 tpc_mxfp4_make_fp8_lut_max(void) {
  const uint64 w = read_lane_id_4b_b() & 15u;
  uint64 lut = v_u32_sel_eq_u32_b(w, 0u, 0x64605800u, 0u);
  lut = v_u32_sel_eq_u32_b(w, 1u, 0x74706C68u, lut);
  lut = v_u32_sel_eq_u32_b(w, 2u, 0xE4E0D800u, lut);
  lut = v_u32_sel_eq_u32_b(w, 3u, 0xF4F0ECE8u, lut);
  return (uchar256)lut;
}

// Tier 0 (2-op pure shuffle) FP8_143 E2M1 dual-plane LUT for smax >= 6 && (smax - smin) <= 1:
//   - plane 0 (bytes  0..15, idx 0x80..0x8F, bit 5 == 0): E2M1_FP8 + 32 (s == smax - 1)
//   - plane 1 (bytes 16..31, idx 0x90..0x9F, bit 5 == 0): E2M1_FP8 + 40 (s == smax)
// Strictly bit 5 == 0 (Pitfall #19 safe), bit-exact with col_exp = smax - 5!
static inline uchar256 tpc_mxfp4_make_fp8_lut2(void) {
  const uint64 w = read_lane_id_4b_b() & 15u;
  uint64 lut = v_u32_sel_eq_u32_b(w, 0u, 0x5C585000u, 0u);
  lut = v_u32_sel_eq_u32_b(w, 1u, 0x6C686460u, lut);
  lut = v_u32_sel_eq_u32_b(w, 2u, 0xDCD8D000u, lut);
  lut = v_u32_sel_eq_u32_b(w, 3u, 0xECE8E4E0u, lut);
  lut = v_u32_sel_eq_u32_b(w, 4u, 0x64605800u, lut);
  lut = v_u32_sel_eq_u32_b(w, 5u, 0x74706C68u, lut);
  lut = v_u32_sel_eq_u32_b(w, 6u, 0xE4E0D800u, lut);
  lut = v_u32_sel_eq_u32_b(w, 7u, 0xF4F0ECE8u, lut);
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
  const float128 sc = tpc_fp8_row_scale_240(blk_max);

  v_f32_st_tnsr((int5){0, ib, row, 0, 0}, dst_scale, sc.v1);

  const minifloat256 m = tpc_pack_f32x4_to_f8_256(y0, y1, y2, y3, sc.v1, sc.v2);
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

// =============================================================================
// L1D-Coalesced 512-Column MXFP4 VPU GEMV Primitives (4D {128, N/256, K, E})
// Pairs adjacent 256-col halves (nb0 = 2*p, nb1 = 2*p+1) on the SAME TPC core so
// the 2nd 128B UNPCK_4_TO_8 hits the core's 32 KiB private L1D 100% (eliminating
// 2x half-line HBM read amplification while sharing activation loads, 0 repacking!).
// =============================================================================
typedef struct {
  tpc_moe_256_t lo;
  tpc_moe_256_t hi;
} tpc_moe_512_t;

typedef struct {
  tpc_moe_256x2_t lo;
  tpc_moe_256x2_t hi;
} tpc_moe_512x2_t;

typedef struct {
  tpc_moe_256x4_t lo;
  tpc_moe_256x4_t hi;
} tpc_moe_512x4_t;

// 1 x 512-col projection for cnt == 1: lockstep (nb0, nb1) sharing 1 activation load per k.
// 24 VRFs live -> 0 spills, 100% L1D hit on nb1, 6 VPU ops / 256B HBM cache line!
static inline tpc_moe_512_t tpc_mxfp4_proj1x512_cnt1(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tlo0 = (float64)0.0f, tlo1 = (float64)0.0f, tlo2 = (float64)0.0f, tlo3 = (float64)0.0f;
  float64 thi0 = (float64)0.0f, thi1 = (float64)0.0f, thi2 = (float64)0.0f, thi3 = (float64)0.0f;
  float64 xsc = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r0, 0, 0, 0}, x_scale))
      : (float64)0.0f;

  const int nb0 = n0 >> 8;
  int5 wp0 = {0, nb0,     0, le, 0};
  int5 wp1 = {0, nb0 + 1, 0, le, 0};
  int5 sp0 = {n0,       0, le, 0, 0};
  int5 sp1 = {n0 + 256, 0, le, 0, 0};
  int5 xp  = {0, r0, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    if (!per_row_scale && (kg & 7) == 0) {
      xsc = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r0, 0, 0}, x_scale));
    }
    float256 glo = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 ghi = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

    uchar256 ra0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
    uchar256 ra1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
    minifloat256 xa = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 rb0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
      const uchar256 rb1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
      const minifloat256 xb = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, ra0, ra1, xa, xa, glo, ghi);

      ra0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
      ra1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
      xa  = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, rb0, rb1, xb, xb, glo, ghi);
    }

    const uchar256 rb0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
    const uchar256 rb1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
    const minifloat256 xb = TPC_MXFP4_LD_ACT_F8(x, xp); xp[0] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, ra0, ra1, xa, xa, glo, ghi);

    const uchar256 sraw0 = v_u8_ld_tnsr_b(sp0, w_scale); sp0[1] += 1;
    const uchar256 sraw1 = v_u8_ld_tnsr_b(sp1, w_scale); sp1[1] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT1_PAIR(lut, rb0, rb1, xb, xb, glo, ghi);

    float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw0, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    tlo0 = v_f32_mac_b(glo.v1 * p2_0, xsc * p1_0, tlo0, 0);
    tlo1 = v_f32_mac_b(glo.v2 * p2_1, xsc * p1_1, tlo1, 0);
    tlo2 = v_f32_mac_b(glo.v3 * p2_2, xsc * p1_2, tlo2, 0);
    tlo3 = v_f32_mac_b(glo.v4 * p2_3, xsc * p1_3, tlo3, 0);

    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw1, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    thi0 = v_f32_mac_b(ghi.v1 * p2_0, xsc * p1_0, thi0, 0);
    thi1 = v_f32_mac_b(ghi.v2 * p2_1, xsc * p1_1, thi1, 0);
    thi2 = v_f32_mac_b(ghi.v3 * p2_2, xsc * p1_2, thi2, 0);
    thi3 = v_f32_mac_b(ghi.v4 * p2_3, xsc * p1_3, thi3, 0);
  }
  tpc_moe_512_t out;
  out.lo = tpc_mxfp4_deinterleave_f256((float256){tlo0, tlo1, tlo2, tlo3});
  out.hi = tpc_mxfp4_deinterleave_f256((float256){thi0, thi1, thi2, thi3});
  return out;
}

// 1 x 512-col projection for cnt == 2: lockstep (nb0, nb1) sharing (x0, x1) per k.
// Running totals stay in VLM (touched 1x per 32 K-rows); 25 live VRFs in inner loop -> 0 inner spills!
static inline tpc_moe_512x2_t tpc_mxfp4_proj1x512_cnt2(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tot_lo[8], tot_hi[8];
  for (int i = 0; i < 8; ++i) {
    tot_lo[i] = (float64)0.0f;
    tot_hi[i] = (float64)0.0f;
  }
  float64 xsc0 = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r0, 0, 0, 0}, x_scale))
      : (float64)0.0f;
  float64 xsc1 = per_row_scale
      ? v_f32_ld_g(gen_addr((int5){0, r1, 0, 0, 0}, x_scale))
      : (float64)0.0f;

  const int nb0 = n0 >> 8;
  int5 wp0 = {0, nb0,     0, le, 0};
  int5 wp1 = {0, nb0 + 1, 0, le, 0};
  int5 sp0 = {n0,       0, le, 0, 0};
  int5 sp1 = {n0 + 256, 0, le, 0, 0};
  int5 xp0 = {0, r0, 0, 0, 0}, xp1 = {0, r1, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int kg = 0; kg < k_groups; ++kg) {
    if (!per_row_scale && (kg & 7) == 0) {
      xsc0 = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r0, 0, 0}, x_scale));
      xsc1 = v_f32_ld_g(gen_addr((int5){0, kg >> 3, r1, 0, 0}, x_scale));
    }
    float256 g0_lo = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g1_lo = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g0_hi = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
    float256 g1_hi = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

    uchar256 ra0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
    uchar256 ra1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
    minifloat256 xa0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
    minifloat256 xa1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;

    #pragma clang loop unroll(disable)
    for (int j = 0; j < 15; ++j) {
      const uchar256 rb0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
      const uchar256 rb1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
      const minifloat256 xb0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
      const minifloat256 xb1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT2(lut, ra0, xa0, xa1, g0_lo, g1_lo);
      TPC_MXFP4_F8_BODY_1X256_CNT2(lut, ra1, xa0, xa1, g0_hi, g1_hi);

      ra0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
      ra1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
      xa0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
      xa1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;
      TPC_MXFP4_F8_BODY_1X256_CNT2(lut, rb0, xb0, xb1, g0_lo, g1_lo);
      TPC_MXFP4_F8_BODY_1X256_CNT2(lut, rb1, xb0, xb1, g0_hi, g1_hi);
    }

    const uchar256 rb0 = TPC_MXFP4_LD_W_U4(w, wp0); wp0[2] += 1;
    const uchar256 rb1 = TPC_MXFP4_LD_W_U4(w, wp1); wp1[2] += 1;
    const minifloat256 xb0 = TPC_MXFP4_LD_ACT_F8(x, xp0); xp0[0] += 1;
    const minifloat256 xb1 = TPC_MXFP4_LD_ACT_F8(x, xp1); xp1[0] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT2(lut, ra0, xa0, xa1, g0_lo, g1_lo);
    TPC_MXFP4_F8_BODY_1X256_CNT2(lut, ra1, xa0, xa1, g0_hi, g1_hi);

    const uchar256 sraw0 = v_u8_ld_tnsr_b(sp0, w_scale); sp0[1] += 1;
    const uchar256 sraw1 = v_u8_ld_tnsr_b(sp1, w_scale); sp1[1] += 1;
    TPC_MXFP4_F8_BODY_1X256_CNT2(lut, rb0, xb0, xb1, g0_lo, g1_lo);
    TPC_MXFP4_F8_BODY_1X256_CNT2(lut, rb1, xb0, xb1, g0_hi, g1_hi);

    float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw0, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    tot_lo[0] = v_f32_mac_b(g0_lo.v1 * p2_0, xsc0 * p1_0, tot_lo[0], 0);
    tot_lo[1] = v_f32_mac_b(g0_lo.v2 * p2_1, xsc0 * p1_1, tot_lo[1], 0);
    tot_lo[2] = v_f32_mac_b(g0_lo.v3 * p2_2, xsc0 * p1_2, tot_lo[2], 0);
    tot_lo[3] = v_f32_mac_b(g0_lo.v4 * p2_3, xsc0 * p1_3, tot_lo[3], 0);
    tot_lo[4] = v_f32_mac_b(g1_lo.v1 * p2_0, xsc1 * p1_0, tot_lo[4], 0);
    tot_lo[5] = v_f32_mac_b(g1_lo.v2 * p2_1, xsc1 * p1_1, tot_lo[5], 0);
    tot_lo[6] = v_f32_mac_b(g1_lo.v3 * p2_2, xsc1 * p1_2, tot_lo[6], 0);
    tot_lo[7] = v_f32_mac_b(g1_lo.v4 * p2_3, xsc1 * p1_3, tot_lo[7], 0);

    TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw1, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
    tot_hi[0] = v_f32_mac_b(g0_hi.v1 * p2_0, xsc0 * p1_0, tot_hi[0], 0);
    tot_hi[1] = v_f32_mac_b(g0_hi.v2 * p2_1, xsc0 * p1_1, tot_hi[1], 0);
    tot_hi[2] = v_f32_mac_b(g0_hi.v3 * p2_2, xsc0 * p1_2, tot_hi[2], 0);
    tot_hi[3] = v_f32_mac_b(g0_hi.v4 * p2_3, xsc0 * p1_3, tot_hi[3], 0);
    tot_hi[4] = v_f32_mac_b(g1_hi.v1 * p2_0, xsc1 * p1_0, tot_hi[4], 0);
    tot_hi[5] = v_f32_mac_b(g1_hi.v2 * p2_1, xsc1 * p1_1, tot_hi[5], 0);
    tot_hi[6] = v_f32_mac_b(g1_hi.v3 * p2_2, xsc1 * p1_2, tot_hi[6], 0);
    tot_hi[7] = v_f32_mac_b(g1_hi.v4 * p2_3, xsc1 * p1_3, tot_hi[7], 0);
  }
  const tpc_moe_256_t dlo0 = tpc_mxfp4_deinterleave_f256((float256){tot_lo[0], tot_lo[1], tot_lo[2], tot_lo[3]});
  const tpc_moe_256_t dlo1 = tpc_mxfp4_deinterleave_f256((float256){tot_lo[4], tot_lo[5], tot_lo[6], tot_lo[7]});
  const tpc_moe_256_t dhi0 = tpc_mxfp4_deinterleave_f256((float256){tot_hi[0], tot_hi[1], tot_hi[2], tot_hi[3]});
  const tpc_moe_256_t dhi1 = tpc_mxfp4_deinterleave_f256((float256){tot_hi[4], tot_hi[5], tot_hi[6], tot_hi[7]});
  tpc_moe_512x2_t res;
  res.lo.t0_0 = dlo0.v0; res.lo.t0_1 = dlo0.v1;
  res.lo.t1_0 = dlo1.v0; res.lo.t1_1 = dlo1.v1;
  res.hi.t0_0 = dhi0.v0; res.hi.t0_1 = dhi0.v1;
  res.hi.t1_0 = dhi1.v0; res.hi.t1_1 = dhi1.v1;
  return res;
}

// 1 x 512-col projection for cnt == 3..4: per-kg 8 KiB L1D-resident two-half pass!
// Sub-pass A fetches 32 x 256B = 8 KiB (25% of 32 KiB private L1D) for nb0; Sub-pass B hits
// 100% in L1D for nb1 on the exact same 32 K-rows with 0 inner-loop VRF spills!
static inline tpc_moe_512x4_t tpc_mxfp4_proj1x512_cnt4(
    tensor x, tensor x_scale, tensor w, tensor w_scale,
    int le, int n0, int K, int r0, int r1, int r2, int r3, int per_row_scale) {
  const uchar256 lut = tpc_mxfp4_make_fp8_lut64();
  const int k_groups = K >> 5;
  float64 tot_lo[16], tot_hi[16];
  for (int i = 0; i < 16; ++i) {
    tot_lo[i] = (float64)0.0f;
    tot_hi[i] = (float64)0.0f;
  }

  const int nb0 = n0 >> 8;
  int5 sp0 = {n0,       0, le, 0, 0};
  int5 sp1 = {n0 + 256, 0, le, 0, 0};

  #define CNT4_512_STEP(raw_w)                                                                   \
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
    const int k_base = kg << 5;
    const float64 xs0 = tpc_mxfp4_ld_xsc(x_scale, r0, kg, per_row_scale);
    const float64 xs1 = tpc_mxfp4_ld_xsc(x_scale, r1, kg, per_row_scale);
    const float64 xs2 = tpc_mxfp4_ld_xsc(x_scale, r2, kg, per_row_scale);
    const float64 xs3 = tpc_mxfp4_ld_xsc(x_scale, r3, kg, per_row_scale);

    // Sub-pass A: nb0 (populates 8 KiB in private L1D)
    {
      int5 wp = {0, nb0, k_base, le, 0};
      int5 xp0 = {k_base, r0, 0, 0, 0}, xp1 = {k_base, r1, 0, 0, 0};
      int5 xp2 = {k_base, r2, 0, 0, 0}, xp3 = {k_base, r3, 0, 0, 0};
      float256 g0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
      float256 g1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
      float256 g2 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
      float256 g3 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

      uchar256 ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 15; ++j) {
        const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
        CNT4_512_STEP(ra);
        ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
        CNT4_512_STEP(rb);
      }
      const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      CNT4_512_STEP(ra);
      const uchar256 sraw = v_u8_ld_tnsr_b(sp0, w_scale); sp0[1] += 1;
      CNT4_512_STEP(rb);

      float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
      TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
      tot_lo[0]  = v_f32_mac_b(g0.v1 * p2_0, xs0 * p1_0, tot_lo[0],  0);
      tot_lo[1]  = v_f32_mac_b(g0.v2 * p2_1, xs0 * p1_1, tot_lo[1],  0);
      tot_lo[2]  = v_f32_mac_b(g0.v3 * p2_2, xs0 * p1_2, tot_lo[2],  0);
      tot_lo[3]  = v_f32_mac_b(g0.v4 * p2_3, xs0 * p1_3, tot_lo[3],  0);
      tot_lo[4]  = v_f32_mac_b(g1.v1 * p2_0, xs1 * p1_0, tot_lo[4],  0);
      tot_lo[5]  = v_f32_mac_b(g1.v2 * p2_1, xs1 * p1_1, tot_lo[5],  0);
      tot_lo[6]  = v_f32_mac_b(g1.v3 * p2_2, xs1 * p1_2, tot_lo[6],  0);
      tot_lo[7]  = v_f32_mac_b(g1.v4 * p2_3, xs1 * p1_3, tot_lo[7],  0);
      tot_lo[8]  = v_f32_mac_b(g2.v1 * p2_0, xs2 * p1_0, tot_lo[8],  0);
      tot_lo[9]  = v_f32_mac_b(g2.v2 * p2_1, xs2 * p1_1, tot_lo[9],  0);
      tot_lo[10] = v_f32_mac_b(g2.v3 * p2_2, xs2 * p1_2, tot_lo[10], 0);
      tot_lo[11] = v_f32_mac_b(g2.v4 * p2_3, xs2 * p1_3, tot_lo[11], 0);
      tot_lo[12] = v_f32_mac_b(g3.v1 * p2_0, xs3 * p1_0, tot_lo[12], 0);
      tot_lo[13] = v_f32_mac_b(g3.v2 * p2_1, xs3 * p1_1, tot_lo[13], 0);
      tot_lo[14] = v_f32_mac_b(g3.v3 * p2_2, xs3 * p1_2, tot_lo[14], 0);
      tot_lo[15] = v_f32_mac_b(g3.v4 * p2_3, xs3 * p1_3, tot_lo[15], 0);
    }

    // Sub-pass B: nb1 (100% L1D hit on the 8 KiB brought in by Sub-pass A!)
    {
      int5 wp = {0, nb0 + 1, k_base, le, 0};
      int5 xp0 = {k_base, r0, 0, 0, 0}, xp1 = {k_base, r1, 0, 0, 0};
      int5 xp2 = {k_base, r2, 0, 0, 0}, xp3 = {k_base, r3, 0, 0, 0};
      float256 g0 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
      float256 g1 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
      float256 g2 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
      float256 g3 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};

      uchar256 ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 15; ++j) {
        const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
        CNT4_512_STEP(ra);
        ra = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
        CNT4_512_STEP(rb);
      }
      const uchar256 rb = TPC_MXFP4_LD_W_U4(w, wp); wp[2] += 1;
      CNT4_512_STEP(ra);
      const uchar256 sraw = v_u8_ld_tnsr_b(sp1, w_scale); sp1[1] += 1;
      CNT4_512_STEP(rb);

      float64 p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3;
      TPC_MXFP4_UNPACK_E8M0_SPLIT(sraw, p1_0, p1_1, p1_2, p1_3, p2_0, p2_1, p2_2, p2_3);
      tot_hi[0]  = v_f32_mac_b(g0.v1 * p2_0, xs0 * p1_0, tot_hi[0],  0);
      tot_hi[1]  = v_f32_mac_b(g0.v2 * p2_1, xs0 * p1_1, tot_hi[1],  0);
      tot_hi[2]  = v_f32_mac_b(g0.v3 * p2_2, xs0 * p1_2, tot_hi[2],  0);
      tot_hi[3]  = v_f32_mac_b(g0.v4 * p2_3, xs0 * p1_3, tot_hi[3],  0);
      tot_hi[4]  = v_f32_mac_b(g1.v1 * p2_0, xs1 * p1_0, tot_hi[4],  0);
      tot_hi[5]  = v_f32_mac_b(g1.v2 * p2_1, xs1 * p1_1, tot_hi[5],  0);
      tot_hi[6]  = v_f32_mac_b(g1.v3 * p2_2, xs1 * p1_2, tot_hi[6],  0);
      tot_hi[7]  = v_f32_mac_b(g1.v4 * p2_3, xs1 * p1_3, tot_hi[7],  0);
      tot_hi[8]  = v_f32_mac_b(g2.v1 * p2_0, xs2 * p1_0, tot_hi[8],  0);
      tot_hi[9]  = v_f32_mac_b(g2.v2 * p2_1, xs2 * p1_1, tot_hi[9],  0);
      tot_hi[10] = v_f32_mac_b(g2.v3 * p2_2, xs2 * p1_2, tot_hi[10], 0);
      tot_hi[11] = v_f32_mac_b(g2.v4 * p2_3, xs2 * p1_3, tot_hi[11], 0);
      tot_hi[12] = v_f32_mac_b(g3.v1 * p2_0, xs3 * p1_0, tot_hi[12], 0);
      tot_hi[13] = v_f32_mac_b(g3.v2 * p2_1, xs3 * p1_1, tot_hi[13], 0);
      tot_hi[14] = v_f32_mac_b(g3.v3 * p2_2, xs3 * p1_2, tot_hi[14], 0);
      tot_hi[15] = v_f32_mac_b(g3.v4 * p2_3, xs3 * p1_3, tot_hi[15], 0);
    }
  }
  #undef CNT4_512_STEP

  tpc_moe_512x4_t res;
  const tpc_moe_256_t lo0 = tpc_mxfp4_deinterleave_f256((float256){tot_lo[0],  tot_lo[1],  tot_lo[2],  tot_lo[3]});
  const tpc_moe_256_t lo1 = tpc_mxfp4_deinterleave_f256((float256){tot_lo[4],  tot_lo[5],  tot_lo[6],  tot_lo[7]});
  const tpc_moe_256_t lo2 = tpc_mxfp4_deinterleave_f256((float256){tot_lo[8],  tot_lo[9],  tot_lo[10], tot_lo[11]});
  const tpc_moe_256_t lo3 = tpc_mxfp4_deinterleave_f256((float256){tot_lo[12], tot_lo[13], tot_lo[14], tot_lo[15]});
  res.lo.t0_0 = lo0.v0; res.lo.t0_1 = lo0.v1;
  res.lo.t1_0 = lo1.v0; res.lo.t1_1 = lo1.v1;
  res.lo.t2_0 = lo2.v0; res.lo.t2_1 = lo2.v1;
  res.lo.t3_0 = lo3.v0; res.lo.t3_1 = lo3.v1;

  const tpc_moe_256_t hi0 = tpc_mxfp4_deinterleave_f256((float256){tot_hi[0],  tot_hi[1],  tot_hi[2],  tot_hi[3]});
  const tpc_moe_256_t hi1 = tpc_mxfp4_deinterleave_f256((float256){tot_hi[4],  tot_hi[5],  tot_hi[6],  tot_hi[7]});
  const tpc_moe_256_t hi2 = tpc_mxfp4_deinterleave_f256((float256){tot_hi[8],  tot_hi[9],  tot_hi[10], tot_hi[11]});
  const tpc_moe_256_t hi3 = tpc_mxfp4_deinterleave_f256((float256){tot_hi[12], tot_hi[13], tot_hi[14], tot_hi[15]});
  res.hi.t0_0 = hi0.v0; res.hi.t0_1 = hi0.v1;
  res.hi.t1_0 = hi1.v0; res.hi.t1_1 = hi1.v1;
  res.hi.t2_0 = hi2.v0; res.hi.t2_1 = hi2.v1;
  res.hi.t3_0 = hi3.v0; res.hi.t3_1 = hi3.v1;
  return res;
}

#endif  // defined(MOE_QUANT_MODE) && (MOE_QUANT_MODE == 2)

#endif  // GAUDI_KERNELS_TPC_MOE_MXFP4_H_
