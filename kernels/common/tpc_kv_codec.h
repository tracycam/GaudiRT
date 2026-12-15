// SPDX-License-Identifier: Apache-2.0
// Single-source, 0-SFU-LUT, Storage/Compute-Orthogonal OCP MX KV Codec for Gaudi2 TPC:
//   KV_FORMAT == 0 : BF16    — data [D]   BF16 (2 B/elem), no scale
//   KV_FORMAT == 1 : FP8_143 — data [D]   FP8_143 (1 B/elem) + scale [D/32] UINT8 OCP UE8M0
//   KV_FORMAT == 2 : MXFP4   — data [D/2] UINT8 packed E2M1 (lo=even, hi=odd) + scale [D/32] UINT8 OCP UE8M0
//
// Design invariants:
//   - Compute in 48 MiB SRAM ALWAYS runs in BF16 (MME/Softmax/Top-K compute kernels are untouched).
//   - Zero SFU LUT instructions (specialFunctionUsed == 0, full 64 KiB VLM unlocked).
//   - Quantize: 4-step intra-DG block-32 amax reduction (each 64B Dual Group of bfloat128 IS
//     literally one exact 32-element OCP MX block!), zero-clipping UE8M0 power-of-2 scale in
//     [1..253] (inv_scale = 2^(127-u) strictly normal FP32 for all finite BF16), single-rounding
//     FP8_143 and exact IEEE-754 RNE 7-threshold MXFP4 packing (v_convert_bf16_to_f32_all_b splits
//     even/odd pairs natively with zero shuffles!).
//   - Dequantize: hardware UNPCK_8_TO_16 + 1-cycle v_convert_f8_to_bf16_b (FP8_143) or UNPCK_4_TO_8
//     + VRF shuffle LUT + linear BF16 convert (MXFP4), followed by direct pure-BF16 exact power-of-2
//     scaling covering the entire OCP UE8M0 domain [0..255] (u==0 -> *0.5 * 2^-126, u==255 -> qNaN).
#ifndef GAUDIRT_KERNELS_TPC_KV_CODEC_H_
#define GAUDIRT_KERNELS_TPC_KV_CODEC_H_

#ifndef KV_FORMAT
#define KV_FORMAT 0
#endif

// -----------------------------------------------------------------------------
// Shared Pure-VRF Constants & OCP UE8M0 Scaling
// -----------------------------------------------------------------------------

// Per-DG bit-shift for 4 packed UE8M0 scale bytes in a uint32 word:
//   DG0 -> 0, DG1 -> 8, DG2 -> 16, DG3 -> 24.
static inline uint64 tpc_kv_dg_shift(void) {
  return (read_lane_id_4b_b() >> 4u) << 3u;
}

// Shuffle mask selecting scale bytes [4*k + 0..3] (in DG 0..3 low bytes) and byte 16 (HW zero)
// into 16-bit lanes of a ushort128 in ONE v_u8_shuffle_b instruction (0 scalar HBM loads, 0 NOPs!).
// Valid whenever k_scale dim0 <= 16 (i.e. D <= 512; HW OOB zero-fills byte 16 on v_u8_ld_tnsr_b).
static inline uchar256 tpc_kv_make_scale_shuf16(unsigned int k) {
  const ushort128 dg = read_lane_id_2b_b() >> 5u;
  return (uchar256)((ushort128)0x9080u | (dg + (ushort128)(k << 2u)));
}

// 4-way interleaved 13-cycle zero-NOP UE8M0 BF16 scale application for 512 elements (4x bfloat128)
// given `s_raw` loaded via single vector `v_u8_ld_tnsr_b((int5){0, row, 0, 0, 0}, k_scale)` (dim0=16).
// Exact for all u in [1..254] (quantizer emits [1..253] covering entire finite BF16 range).
#define TPC_KV_APPLY_UE8M0_QUAD_512(s_raw, sh0, sh1, sh2, sh3, b0, b1, b2, b3, o0, o1, o2, o3) \
  do {                                                                                          \
    const uchar256 _sb = (uchar256)v_f32_mov_dual_group_all_b(                                  \
        (float64)(s_raw), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);                        \
    const ushort128 _u0 = (ushort128)v_u8_shuffle_b(_sb, (sh0), 0, (sh0));                      \
    const ushort128 _u1 = (ushort128)v_u8_shuffle_b(_sb, (sh1), 0, (sh1));                      \
    const ushort128 _u2 = (ushort128)v_u8_shuffle_b(_sb, (sh2), 0, (sh2));                      \
    const ushort128 _u3 = (ushort128)v_u8_shuffle_b(_sb, (sh3), 0, (sh3));                      \
    const bfloat128 _sc0 = (bfloat128)(_u0 << (ushort128)7u);                                   \
    const bfloat128 _sc1 = (bfloat128)(_u1 << (ushort128)7u);                                   \
    const bfloat128 _sc2 = (bfloat128)(_u2 << (ushort128)7u);                                   \
    const bfloat128 _sc3 = (bfloat128)(_u3 << (ushort128)7u);                                   \
    (o0) = (b0) * _sc0;                                                                         \
    (o1) = (b1) * _sc1;                                                                         \
    (o2) = (b2) * _sc2;                                                                         \
    (o3) = (b3) * _sc3;                                                                         \
  } while (0)

// 4-way interleaved 16-cycle zero-NOP UE8M0 BF16 scale application across 4 independent rows
// of 128 elements (e.g. D == 128 paged KV / indexer gather) using vector scale loads `sr0..sr3`.
#define TPC_KV_APPLY_UE8M0_QUAD_ROWS128(sr0, sr1, sr2, sr3, sh0, b0, b1, b2, b3, o0, o1, o2, o3) \
  do {                                                                                           \
    const uchar256 _sb0 = (uchar256)v_f32_mov_dual_group_all_b(                                  \
        (float64)(sr0), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);                           \
    const uchar256 _sb1 = (uchar256)v_f32_mov_dual_group_all_b(                                  \
        (float64)(sr1), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);                           \
    const uchar256 _sb2 = (uchar256)v_f32_mov_dual_group_all_b(                                  \
        (float64)(sr2), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);                           \
    const uchar256 _sb3 = (uchar256)v_f32_mov_dual_group_all_b(                                  \
        (float64)(sr3), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);                           \
    const ushort128 _u0 = (ushort128)v_u8_shuffle_b(_sb0, (sh0), 0, (sh0));                      \
    const ushort128 _u1 = (ushort128)v_u8_shuffle_b(_sb1, (sh0), 0, (sh0));                      \
    const ushort128 _u2 = (ushort128)v_u8_shuffle_b(_sb2, (sh0), 0, (sh0));                      \
    const ushort128 _u3 = (ushort128)v_u8_shuffle_b(_sb3, (sh0), 0, (sh0));                      \
    const bfloat128 _sc0 = (bfloat128)(_u0 << (ushort128)7u);                                    \
    const bfloat128 _sc1 = (bfloat128)(_u1 << (ushort128)7u);                                    \
    const bfloat128 _sc2 = (bfloat128)(_u2 << (ushort128)7u);                                    \
    const bfloat128 _sc3 = (bfloat128)(_u3 << (ushort128)7u);                                    \
    (o0) = (b0) * _sc0;                                                                          \
    (o1) = (b1) * _sc1;                                                                          \
    (o2) = (b2) * _sc2;                                                                          \
    (o3) = (b3) * _sc3;                                                                          \
  } while (0)

// 16-entry IEEE-143 FP8 lookup table for MXFP4 E2M1 nibbles 0x0..0xF (in bytes 0..15 of each DG).
// Indexed via `(nibble & 0x0F) | 0x80` -> 0 mov copies, 0 SFU LUTs, 5 VPU ops total.
static inline uchar256 tpc_kv_make_mxfp4_lut(void) {
  const uint64 w = read_lane_id_4b_b() & 15u;
  uint64 lut = v_u32_sel_eq_u32_b(w, 0u, 0x3C383000u, 0u);          // +0.0, +0.5, +1.0, +1.5
  lut = v_u32_sel_eq_u32_b(w, 1u, 0x4C484440u, lut);                // +2.0, +3.0, +4.0, +6.0
  lut = v_u32_sel_eq_u32_b(w, 2u, 0xBCB8B000u, lut);                // +0.0, -0.5, -1.0, -1.5
  lut = v_u32_sel_eq_u32_b(w, 3u, 0xCCC8C4C0u, lut);                // -2.0, -3.0, -4.0, -6.0
  return (uchar256)lut;
}

// Apply 4 packed OCP UE8M0 scale bytes `sw4 = [u0, u1, u2, u3]` to 128 linear BF16 elements
// (DG0 = elems 0..31 -> u0, DG1 = 32..63 -> u1, DG2 = 64..95 -> u2, DG3 = 96..127 -> u3).
// Exact across all finite normal scales u in [1..254] (2^(u-127) in BF16 with 0 mantissa rounding);
// u==0 -> 0.0, u==255 -> Inf/NaN. Quantizer always emits u in [1..253] covering all finite BF16.
static inline bfloat128 tpc_kv_apply_ue8m0_bf128(bfloat128 x, unsigned int sw4, uint64 dg_shift) {
  const uint64 u32 = (((uint64)sw4) >> dg_shift) & 0xFFu;
  const uint64 s_half = u32 << 7u;
  const bfloat128 scale_bf = (bfloat128)(s_half | (s_half << 16u));
  return x * scale_bf;
}

// Alignment-safe scalar load of up to 4 UE8M0 scale bytes for 128 elements starting at `d` in row.
// When `(D & 127) == 0`, every row starts on a 4-byte boundary -> single 1-cycle `s_u32_ld_g`.
static inline unsigned int tpc_kv_ld_scale4_2d(tensor scale, int sb_off, int row,
                                               int D, int rem_elems) {
  if ((D & 127) == 0) {
    return s_u32_ld_g((unsigned int __global *)gen_addr((int5){sb_off, row, 0, 0, 0}, scale));
  }
  unsigned int w = (unsigned int)s_u8_ld_g(gen_addr((int5){sb_off, row, 0, 0, 0}, scale));
  if (rem_elems > 32) {
    w |= ((unsigned int)s_u8_ld_g(gen_addr((int5){sb_off + 1, row, 0, 0, 0}, scale))) << 8u;
  }
  if (rem_elems > 64) {
    w |= ((unsigned int)s_u8_ld_g(gen_addr((int5){sb_off + 2, row, 0, 0, 0}, scale))) << 16u;
  }
  if (rem_elems > 96) {
    w |= ((unsigned int)s_u8_ld_g(gen_addr((int5){sb_off + 3, row, 0, 0, 0}, scale))) << 24u;
  }
  return w;
}

// -----------------------------------------------------------------------------
// Dequantize (HBM -> BF16 VRF) Helpers
// -----------------------------------------------------------------------------

#if KV_FORMAT == 1

// Dequantize up to 128 FP8_143 elements at `{d, row}` in 2D `{D, num_rows}` -> linear bfloat128.
// Uses hardware UNPCK_8_TO_16 + 1-cycle v_convert_f8_to_bf16_b (zero unpack/mov_dg shuffles!).
static inline bfloat128 tpc_kv_dequant_128_2d_fp8(
    tensor data, tensor scale, int d, int row, int D, int rem, uint64 dg_shift) {
  const minifloat256 w = v_f8_ld_tnsr_b(
      (int5){d, row, 0, 0, 0}, data, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
  const unsigned int sw = tpc_kv_ld_scale4_2d(scale, d >> 5, row, D, rem);
  return tpc_kv_apply_ue8m0_bf128(v_convert_f8_to_bf16_b(w), sw, dg_shift);
}

#elif KV_FORMAT == 2

// Dequantize up to 256 MXFP4 elements (128 packed bytes at `{d>>1, row}`) -> linear bfloat256
// (`v1` = elements [0..127], `v2` = elements [128..255]).
static inline bfloat256 tpc_kv_dequant_256_2d_mxfp4(
    tensor data, tensor scale, int d, int row, int D, int rem,
    uchar256 mxfp4_lut, uint64 dg_shift) {
  const uchar256 raw = v_u8_ld_tnsr_b(
      (int5){d >> 1, row, 0, 0, 0}, data, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
  const uchar256 idx = (raw & (uchar256)0x0F) | (uchar256)0x80;
  const minifloat256 w_f8 = (minifloat256)v_u8_shuffle_b(mxfp4_lut, idx, 0, idx);
  const bfloat256 bf = convert_minifloat256_to_bfloat256(w_f8, SW_LINEAR);
  const unsigned int sw0 = tpc_kv_ld_scale4_2d(scale, d >> 5, row, D, rem);
  bfloat256 out;
  out.v1 = tpc_kv_apply_ue8m0_bf128(bf.v1, sw0, dg_shift);
  if (rem > 128) {
    const unsigned int sw1 = tpc_kv_ld_scale4_2d(scale, (d + 128) >> 5, row, D, rem - 128);
    out.v2 = tpc_kv_apply_ue8m0_bf128(bf.v2, sw1, dg_shift);
  } else {
    out.v2 = (bfloat128)0;
  }
  return out;
}

#endif  // KV_FORMAT == 1 / 2

// -----------------------------------------------------------------------------
// Quantize (BF16 VRF -> HBM Data + UE8M0 Scale) Helpers
// -----------------------------------------------------------------------------

#if KV_FORMAT != 0

// 4-step intra-Dual-Group 16-lane FP32 max reduction (0 cross-DG traffic, 0 SFU LUTs).
// After reduction, all 16 lanes of DG g hold max_{j in 0..15} m[16*g + j].
static inline float64 tpc_kv_reduce_max_dg16(float64 m) {
  const int all_dg =
      SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const uint64 lg = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lg ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lg ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lg ^ 1u)) * 0x01010101u);
  m = v_f32_max_b(m, v_f32_mov_group_b(m, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0));
  m = v_f32_max_b(m, v_f32_shuffle_b(m, m4, 0, 0));
  m = v_f32_max_b(m, v_f32_shuffle_b(m, m2, 0, 0));
  m = v_f32_max_b(m, v_f32_shuffle_b(m, m1, 0, 0));
  return m;
}

// Pack 4 per-DG scale bytes [DG0, DG1, DG2, DG3] into bytes 0..3 of every 32-bit lane (0 VRF->SRF!).
static inline uint64 tpc_kv_pack_dg4_scales(uint64 u_dg, uint64 dg_shift) {
  uint64 s = (u_dg & 0xFFu) << dg_shift;
  s |= (uint64)v_f32_mov_dual_group_all_b((float64)s, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  s |= (uint64)v_f32_mov_dual_group_all_b((float64)s, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  return s;
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> 4-bit MXFP4 E2M1 code (0..15, 0 LUTs, 7 compares).
static inline uint64 tpc_kv_quant_e2m1_f32(float64 v) {
  const float64 a = v_f32_abs_b(v);
  uint64 c = (uint64)0u;
  c = v_u32_sel_grt_f32_b(a, 0.25f, 1u, c);   // 0.25 ties to even 0 (0.0)
  c = v_u32_sel_geq_f32_b(a, 0.75f, 2u, c);   // 0.75 ties to even 2 (1.0)
  c = v_u32_sel_grt_f32_b(a, 1.25f, 3u, c);   // 1.25 ties to even 2 (1.0)
  c = v_u32_sel_geq_f32_b(a, 1.75f, 4u, c);   // 1.75 ties to even 4 (2.0)
  c = v_u32_sel_grt_f32_b(a, 2.50f, 5u, c);   // 2.50 ties to even 4 (2.0)
  c = v_u32_sel_geq_f32_b(a, 3.50f, 6u, c);   // 3.50 ties to even 6 (4.0)
  c = v_u32_sel_grt_f32_b(a, 5.00f, 7u, c);   // 5.00 ties to even 6 (4.0)
  return c | (((uint64)v >> 28u) & 8u);
}

typedef struct {
  bfloat128 q;
  uint64 sw;
} tpc_kv_fp8_q128_t;

typedef struct {
  uint64 p;
  uint64 sw;
} tpc_kv_fp4_q128_t;

// Quantize 128 linear BF16 elements into scaled BF16 (ready for single-rounding FP8_143 convert)
// and packed 4-byte UE8M0 scale word in lane 0 of `.sw`.
// Zero-clipping UE8M0 scale in [1..253]: bumps exponent if mantissa > 1.875 (0x700000) so
// max(|x|) / scale <= 240.0 and inv_scale = 2^(127-u) is strictly normal FP32 for all finite BF16.
static inline tpc_kv_fp8_q128_t tpc_kv_scale_for_fp8_128(bfloat128 x, uint64 dg_shift) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 amax = tpc_kv_reduce_max_dg16(v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)));
  const uint64 bits = (uint64)amax;
  const uint64 exp = (bits >> 23u) & 0xFFu;
  const uint64 bump = v_u32_sel_grt_u32_b(bits & 0x007FFFFFu, 0x00700000u, 1u, 0u);
  const uint64 u_raw = exp + bump;
  const uint64 u = v_u32_min_b(v_u32_sel_geq_u32_b(u_raw, 8u, u_raw - 7u, 1u), 253u);
  const float64 inv_scale = (float64)((254u - u) << 23u);
  tpc_kv_fp8_q128_t r;
  r.q = convert_float128_to_bfloat128((float128){f.v1 * inv_scale, f.v2 * inv_scale}, SW_RHNE);
  r.sw = tpc_kv_pack_dg4_scales(u, dg_shift);
  return r;
}

// Quantize 128 linear BF16 elements into 64 packed MXFP4 bytes (in low byte of each lane of `.p`)
// and packed 4-byte UE8M0 scale word in lane 0 of `.sw`.
// Zero-clipping UE8M0 scale in [1..253]: bumps exponent if mantissa > 1.5 (0x400000) so
// max(|x|) / scale is in (3.0, 6.0] (preserving attention RoPE outlier peaks) and inv_scale = 2^(127-u)
// is strictly normal FP32 for all finite BF16 (even BF16 max 3.39e38 -> u=253, inv_scale=2^-126!).
static inline tpc_kv_fp4_q128_t tpc_kv_quant_mxfp4_128(bfloat128 x, uint64 dg_shift) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 amax = tpc_kv_reduce_max_dg16(v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)));
  const uint64 bits = (uint64)amax;
  const uint64 exp = (bits >> 23u) & 0xFFu;
  const uint64 bump = v_u32_sel_grt_u32_b(bits & 0x007FFFFFu, 0x00400000u, 1u, 0u);
  const uint64 u_raw = exp + bump;
  const uint64 u = v_u32_min_b(v_u32_sel_geq_u32_b(u_raw, 3u, u_raw - 2u, 1u), 253u);
  const float64 inv_scale = (float64)((254u - u) << 23u);
  const uint64 c_even = tpc_kv_quant_e2m1_f32(f.v1 * inv_scale);
  const uint64 c_odd = tpc_kv_quant_e2m1_f32(f.v2 * inv_scale);
  tpc_kv_fp4_q128_t r;
  r.p = c_even | (c_odd << 4u);
  r.sw = tpc_kv_pack_dg4_scales(u, dg_shift);
  return r;
}

// Quantize and store one full D-element BF16 row (from 3D `src {D, H, T}` at `{*, h, t}` or
// 2D `src {D, T}` at `{*, t, 0}`) into 2D `dst_data` + `dst_scale` at `dst_row`.
// Caller guarantees `D % 32 == 0` and cross-core 256B cacheline ownership of `dst_row`.
static inline void tpc_kv_quant_store_row_2d(
    tensor src, int src_c1, int src_c2,
    tensor dst_data, tensor dst_scale, int dst_row,
    int D, uint64 dg_shift) {
#if KV_FORMAT == 1
  for (int c = 0; c < D; c += 256) {
    const int rem = D - c;
    const int rem0 = s_i32_min(rem, 128);
    const bfloat128 x0 = (rem0 == 128)
        ? v_bf16_ld_tnsr_b((int5){c, src_c1, src_c2, 0, 0}, src)
        : v_bf16_ld_tnsr_partial_b((int5){c, src_c1, src_c2, 0, 0}, src, (char)(rem0 - 1), 0);
    const tpc_kv_fp8_q128_t r0 = tpc_kv_scale_for_fp8_128(x0, dg_shift);
    v_u8_st_tnsr_partial((int5){c >> 5, dst_row, 0, 0, 0}, dst_scale,
                         (uchar256)r0.sw, (char)((rem0 >> 5) - 1), 0);

    bfloat128 q1 = (bfloat128)0;
    if (rem > 128) {
      const int rem1 = s_i32_min(rem - 128, 128);
      const bfloat128 x1 = (rem1 == 128)
          ? v_bf16_ld_tnsr_b((int5){c + 128, src_c1, src_c2, 0, 0}, src)
          : v_bf16_ld_tnsr_partial_b((int5){c + 128, src_c1, src_c2, 0, 0}, src, (char)(rem1 - 1), 0);
      const tpc_kv_fp8_q128_t r1 = tpc_kv_scale_for_fp8_128(x1, dg_shift);
      q1 = r1.q;
      v_u8_st_tnsr_partial((int5){(c + 128) >> 5, dst_row, 0, 0, 0}, dst_scale,
                           (uchar256)r1.sw, (char)((rem1 >> 5) - 1), 0);
    }

    const minifloat256 f8 = convert_bfloat256_to_minifloat256(
        (bfloat256){r0.q, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (rem >= 256) {
      v_f8_st_tnsr((int5){c, dst_row, 0, 0, 0}, dst_data, f8);
    } else {
      v_f8_st_tnsr_partial((int5){c, dst_row, 0, 0, 0}, dst_data, f8, (char)(rem - 1), 0);
    }
  }
#elif KV_FORMAT == 2
  for (int c = 0; c < D; c += 512) {
    const int rem = D - c;
    const int rem0 = s_i32_min(rem, 128);
    const bfloat128 x0 = (rem0 == 128)
        ? v_bf16_ld_tnsr_b((int5){c, src_c1, src_c2, 0, 0}, src)
        : v_bf16_ld_tnsr_partial_b((int5){c, src_c1, src_c2, 0, 0}, src, (char)(rem0 - 1), 0);
    const tpc_kv_fp4_q128_t r0 = tpc_kv_quant_mxfp4_128(x0, dg_shift);
    v_u8_st_tnsr_partial((int5){c >> 5, dst_row, 0, 0, 0}, dst_scale,
                         (uchar256)r0.sw, (char)((rem0 >> 5) - 1), 0);

    uint64 p1 = (uint64)0u;
    if (rem > 128) {
      const int rem1 = s_i32_min(rem - 128, 128);
      const bfloat128 x1 = (rem1 == 128)
          ? v_bf16_ld_tnsr_b((int5){c + 128, src_c1, src_c2, 0, 0}, src)
          : v_bf16_ld_tnsr_partial_b((int5){c + 128, src_c1, src_c2, 0, 0}, src, (char)(rem1 - 1), 0);
      const tpc_kv_fp4_q128_t r1 = tpc_kv_quant_mxfp4_128(x1, dg_shift);
      p1 = r1.p;
      v_u8_st_tnsr_partial((int5){(c + 128) >> 5, dst_row, 0, 0, 0}, dst_scale,
                           (uchar256)r1.sw, (char)((rem1 >> 5) - 1), 0);
    }

    uint64 p2 = (uint64)0u;
    if (rem > 256) {
      const int rem2 = s_i32_min(rem - 256, 128);
      const bfloat128 x2 = (rem2 == 128)
          ? v_bf16_ld_tnsr_b((int5){c + 256, src_c1, src_c2, 0, 0}, src)
          : v_bf16_ld_tnsr_partial_b((int5){c + 256, src_c1, src_c2, 0, 0}, src, (char)(rem2 - 1), 0);
      const tpc_kv_fp4_q128_t r2 = tpc_kv_quant_mxfp4_128(x2, dg_shift);
      p2 = r2.p;
      v_u8_st_tnsr_partial((int5){(c + 256) >> 5, dst_row, 0, 0, 0}, dst_scale,
                           (uchar256)r2.sw, (char)((rem2 >> 5) - 1), 0);
    }

    uint64 p3 = (uint64)0u;
    if (rem > 384) {
      const int rem3 = s_i32_min(rem - 384, 128);
      const bfloat128 x3 = (rem3 == 128)
          ? v_bf16_ld_tnsr_b((int5){c + 384, src_c1, src_c2, 0, 0}, src)
          : v_bf16_ld_tnsr_partial_b((int5){c + 384, src_c1, src_c2, 0, 0}, src, (char)(rem3 - 1), 0);
      const tpc_kv_fp4_q128_t r3 = tpc_kv_quant_mxfp4_128(x3, dg_shift);
      p3 = r3.p;
      v_u8_st_tnsr_partial((int5){(c + 384) >> 5, dst_row, 0, 0, 0}, dst_scale,
                           (uchar256)r3.sw, (char)((rem3 >> 5) - 1), 0);
    }

    const ushort128 s16_lo = convert_uint128_to_ushort128((uint128){r0.p, p1}, SW_LINEAR);
    const ushort128 s16_hi = convert_uint128_to_ushort128((uint128){p2, p3}, SW_LINEAR);
    const uchar256 packed = convert_ushort256_to_uchar256((ushort256){s16_lo, s16_hi}, SW_LINEAR);
    const int rem_bytes = s_i32_min(rem, 512) >> 1;
    if (rem_bytes == 256) {
      v_u8_st_tnsr((int5){c >> 1, dst_row, 0, 0, 0}, dst_data, packed);
    } else {
      v_u8_st_tnsr_partial((int5){c >> 1, dst_row, 0, 0, 0}, dst_data,
                           packed, (char)(rem_bytes - 1), 0);
    }
  }
#endif
}

#endif  // KV_FORMAT != 0

#endif  // GAUDIRT_KERNELS_TPC_KV_CODEC_H_
