// SPDX-License-Identifier: Apache-2.0
// Zero-BF16, Pure-VRF OCP MXFP4 -> IEEE-143 FP8 weight dequantizer into 48 MiB SRAM.
//   - Canonical weights: w_mxfp4    {N/2, K, E_local} UINT8 (or 4D {128, N/256, K, E_local})
//   - Canonical scales : w_scale    {N, K/32, E_local} UINT8 (OCP E8M0: 0..254, 255=NaN)
//   - Virtual tile map : tile_exp   {V_max} INT32 (maps virtual tile v -> local expert le, or -1 skip)
//   - Pre-scanned flags: tile_flags {stride, E_local} INT32 (from moe_mxfp4_scan_scales; SOB-ordered!)
//                        use_tile_flags==0 defaults safely to exact 12-op decode for standalone callers.
//   - Outputs          : w_fp8 {N, K, v_count} FP8_143 + col_scale {N, v_count} FP32
//                        (col_exp = max(smax - 5, 1), col_scale = 2^(col_exp - 127) >= 2^-126):
//       * Tier 0 (flag == 2: smax >= 6 && smax-smin <= 1 && !nan): 2-VPU-op dual-plane lut2!
//       * Tier 1 (flag == 0: max_depth <= 5 && !nan): 3-VPU-op lut_max + saturating sub.u8!
//       * Tier 2 (flag == 1: max_depth >= 6 || any_nan): 12-op exact IEEE-143 RHNE subnormal + 0x7F NaN!
//   - L1D-Coalesced 512-Col Pairing + Wave-Optimal Adaptive K-Split:
//       When 4D and n_nb is even, pairs adjacent 256-col halves (2*p, 2*p+1) on the SAME core
//       in lockstep per K-row so the 2nd 128B UNPCK_4_TO_8 is a 100% private-L1D hit (eliminating
//       2x half-line HBM read amplification), with adaptive k_splits in {1..4} balancing all 24 cores.
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

// Emit linear FP32 col_scale = 2^(col_exp - 127) for 256 columns at [n0, e_off].
static inline void tpc_mxfp4_store_col_scale(tensor col_scale_out, int n0, int e_off,
                                             uchar256 col_exp) {
  const ushort256 ce16 = convert_uchar256_to_ushort256(col_exp, 0);
  const uint128 ce_e = convert_ushort128_to_uint128(ce16.v1, 0);
  const uint128 ce_o = convert_ushort128_to_uint128(ce16.v2, 0);
  const tpc_moe_256_t cs = tpc_mxfp4_deinterleave_f256((float256){
      (float64)(ce_e.v1 << 23), (float64)(ce_o.v1 << 23),
      (float64)(ce_e.v2 << 23), (float64)(ce_o.v2 << 23)});
  v_f32_st_tnsr((int5){n0,       e_off, 0, 0, 0}, col_scale_out, cs.v0.v1);
  v_f32_st_tnsr((int5){n0 + 64,  e_off, 0, 0, 0}, col_scale_out, cs.v0.v2);
  v_f32_st_tnsr((int5){n0 + 128, e_off, 0, 0, 0}, col_scale_out, cs.v1.v1);
  v_f32_st_tnsr((int5){n0 + 192, e_off, 0, 0, 0}, col_scale_out, cs.v1.v2);
}

// 2-way pipelined Pass 1 column-wise max E8M0 scale (eliminates 6-NOP serial load stalls).
static inline uchar256 tpc_mxfp4_scan_smax_256(tensor w_scale, int n0, int le,
                                               int k_groups, int may_have_nan) {
  uchar256 smax = (uchar256)0;
  int5 sp = {n0, 0, le, 0, 0};
  int kg = 0;
  if (!may_have_nan) {
    #pragma clang loop unroll(disable)
    for (; kg + 2 <= k_groups; kg += 2) {
      const uchar256 s0 = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
      const uchar256 s1 = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
      smax = v_u8_max_b(smax, v_u8_max_b(s0, s1));
    }
    if (kg < k_groups) {
      smax = v_u8_max_b(smax, v_u8_ld_tnsr_b(sp, w_scale));
    }
  } else {
    #pragma clang loop unroll(disable)
    for (; kg + 2 <= k_groups; kg += 2) {
      const uchar256 s0 = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
      const uchar256 s1 = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
      const uchar256 f0 = v_u8_sel_eq_u8_b(s0, (uchar256)255, (uchar256)0, s0);
      const uchar256 f1 = v_u8_sel_eq_u8_b(s1, (uchar256)255, (uchar256)0, s1);
      smax = v_u8_max_b(smax, v_u8_max_b(f0, f1));
    }
    if (kg < k_groups) {
      const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
      smax = v_u8_max_b(smax, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)0, s));
    }
  }
  return smax;
}

// Tier 0 (2-VPU-op) single-tile 4-row store: lut2 bytes 0..15 (smax-1), 16..31 (smax).
#define MXFP4_T0_STORE_4(lut2, i0, i1, i2, i3, plane, op, w_fp8)                                  \
  do {                                                                                            \
    const uchar256 _k0 = (i0) | (plane);                                                          \
    const uchar256 _k1 = (i1) | (plane);                                                          \
    const uchar256 _k2 = (i2) | (plane);                                                          \
    const uchar256 _k3 = (i3) | (plane);                                                          \
    v_u8_st_tnsr((op), (w_fp8), v_u8_shuffle_b((lut2), _k0, 0, _k0)); (op)[1] += 1;               \
    v_u8_st_tnsr((op), (w_fp8), v_u8_shuffle_b((lut2), _k1, 0, _k1)); (op)[1] += 1;               \
    v_u8_st_tnsr((op), (w_fp8), v_u8_shuffle_b((lut2), _k2, 0, _k2)); (op)[1] += 1;               \
    v_u8_st_tnsr((op), (w_fp8), v_u8_shuffle_b((lut2), _k3, 0, _k3)); (op)[1] += 1;               \
  } while (0)

// Tier 0 (2-VPU-op) paired 512-col (2 rows x 2 halves) lockstep store: 100% L1D hit on nb1!
#define MXFP4_T0_PAIR_STORE_2(lut2, a0, a1, a2, a3, p0, p1, op0, op1, w_fp8)                      \
  do {                                                                                            \
    const uchar256 _k0 = (a0) | (p0);                                                             \
    const uchar256 _k1 = (a1) | (p1);                                                             \
    const uchar256 _k2 = (a2) | (p0);                                                             \
    const uchar256 _k3 = (a3) | (p1);                                                             \
    v_u8_st_tnsr((op0), (w_fp8), v_u8_shuffle_b((lut2), _k0, 0, _k0)); (op0)[1] += 1;             \
    v_u8_st_tnsr((op1), (w_fp8), v_u8_shuffle_b((lut2), _k1, 0, _k1)); (op1)[1] += 1;             \
    v_u8_st_tnsr((op0), (w_fp8), v_u8_shuffle_b((lut2), _k2, 0, _k2)); (op0)[1] += 1;             \
    v_u8_st_tnsr((op1), (w_fp8), v_u8_shuffle_b((lut2), _k3, 0, _k3)); (op1)[1] += 1;             \
  } while (0)

// Tier 1 (3-VPU-op) single-tile 4-row store: lut_max + saturating sub.u8 (0 stays 0!).
#define MXFP4_T1_STORE_4(lut_m, i0, i1, i2, i3, sub_sh, op, w_fp8)                                \
  do {                                                                                            \
    const uchar256 _w0 = v_u8_shuffle_b((lut_m), (i0), 0, (i0));                                  \
    const uchar256 _w1 = v_u8_shuffle_b((lut_m), (i1), 0, (i1));                                  \
    const uchar256 _w2 = v_u8_shuffle_b((lut_m), (i2), 0, (i2));                                  \
    const uchar256 _w3 = v_u8_shuffle_b((lut_m), (i3), 0, (i3));                                  \
    v_u8_st_tnsr((op), (w_fp8), v_u8_sub_b(_w0, (sub_sh), SW_SAT)); (op)[1] += 1;                 \
    v_u8_st_tnsr((op), (w_fp8), v_u8_sub_b(_w1, (sub_sh), SW_SAT)); (op)[1] += 1;                 \
    v_u8_st_tnsr((op), (w_fp8), v_u8_sub_b(_w2, (sub_sh), SW_SAT)); (op)[1] += 1;                 \
    v_u8_st_tnsr((op), (w_fp8), v_u8_sub_b(_w3, (sub_sh), SW_SAT)); (op)[1] += 1;                 \
  } while (0)

// Tier 1 (3-VPU-op) paired 512-col (2 rows x 2 halves) lockstep store: 100% L1D hit on nb1!
#define MXFP4_T1_PAIR_STORE_2(lut_m, a0, a1, a2, a3, sub0, sub1, op0, op1, w_fp8)                 \
  do {                                                                                            \
    const uchar256 _i0 = (a0) | (uchar256)0x80;                                                   \
    const uchar256 _i1 = (a1) | (uchar256)0x80;                                                   \
    const uchar256 _i2 = (a2) | (uchar256)0x80;                                                   \
    const uchar256 _i3 = (a3) | (uchar256)0x80;                                                   \
    const uchar256 _w0 = v_u8_shuffle_b((lut_m), _i0, 0, _i0);                                    \
    const uchar256 _w1 = v_u8_shuffle_b((lut_m), _i1, 0, _i1);                                    \
    const uchar256 _w2 = v_u8_shuffle_b((lut_m), _i2, 0, _i2);                                    \
    const uchar256 _w3 = v_u8_shuffle_b((lut_m), _i3, 0, _i3);                                    \
    v_u8_st_tnsr((op0), (w_fp8), v_u8_sub_b(_w0, (sub0), SW_SAT)); (op0)[1] += 1;                 \
    v_u8_st_tnsr((op1), (w_fp8), v_u8_sub_b(_w1, (sub1), SW_SAT)); (op1)[1] += 1;                 \
    v_u8_st_tnsr((op0), (w_fp8), v_u8_sub_b(_w2, (sub0), SW_SAT)); (op0)[1] += 1;                 \
    v_u8_st_tnsr((op1), (w_fp8), v_u8_sub_b(_w3, (sub1), SW_SAT)); (op1)[1] += 1;                 \
  } while (0)

// Tier 2 (12-op exact path): branchless IEEE-143 FP8 normal + RHNE subnormal + canonical 0x7F NaN.
#define MXFP4_DECODE_STORE_4(lut, i0, i1, i2, i3, d2_16, min_mag, nan_mask, shift, op, w_fp8)     \
  do {                                                                                            \
    const uchar256 _g0 = (i0) & (uchar256)0x88;                                                   \
    const uchar256 _g1 = (i1) & (uchar256)0x88;                                                   \
    const uchar256 _g2 = (i2) & (uchar256)0x88;                                                   \
    const uchar256 _g3 = (i3) & (uchar256)0x88;                                                   \
    const uchar256 _w0 = v_u8_shuffle_b((lut), (i0), 0, (i0));                                    \
    const uchar256 _w1 = v_u8_shuffle_b((lut), (i1), 0, (i1));                                    \
    const uchar256 _w2 = v_u8_shuffle_b((lut), (i2), 0, (i2));                                    \
    const uchar256 _w3 = v_u8_shuffle_b((lut), (i3), 0, (i3));                                    \
    const uchar256 _a0 = _w0 & (uchar256)0x7F;                                                    \
    const uchar256 _a1 = _w1 & (uchar256)0x7F;                                                    \
    const uchar256 _a2 = _w2 & (uchar256)0x7F;                                                    \
    const uchar256 _a3 = _w3 & (uchar256)0x7F;                                                    \
    const uchar256 _s0 = v_u8_min_b((d2_16) - (_a0 >> (uchar256)2), (uchar256)23) | _g0;          \
    const uchar256 _s1 = v_u8_min_b((d2_16) - (_a1 >> (uchar256)2), (uchar256)23) | _g1;          \
    const uchar256 _s2 = v_u8_min_b((d2_16) - (_a2 >> (uchar256)2), (uchar256)23) | _g2;          \
    const uchar256 _s3 = v_u8_min_b((d2_16) - (_a3 >> (uchar256)2), (uchar256)23) | _g3;          \
    const uchar256 _u0 = v_u8_shuffle_b((lut), _s0, 0, _s0) | (nan_mask);                         \
    const uchar256 _u1 = v_u8_shuffle_b((lut), _s1, 0, _s1) | (nan_mask);                         \
    const uchar256 _u2 = v_u8_shuffle_b((lut), _s2, 0, _s2) | (nan_mask);                         \
    const uchar256 _u3 = v_u8_shuffle_b((lut), _s3, 0, _s3) | (nan_mask);                         \
    const uchar256 _o0 = v_u8_sel_less_u8_b(_a0, (min_mag), _u0, _w0 + (shift));                  \
    const uchar256 _o1 = v_u8_sel_less_u8_b(_a1, (min_mag), _u1, _w1 + (shift));                  \
    const uchar256 _o2 = v_u8_sel_less_u8_b(_a2, (min_mag), _u2, _w2 + (shift));                  \
    const uchar256 _o3 = v_u8_sel_less_u8_b(_a3, (min_mag), _u3, _w3 + (shift));                  \
    v_u8_st_tnsr((op), (w_fp8), _o0); (op)[1] += 1;                                               \
    v_u8_st_tnsr((op), (w_fp8), _o1); (op)[1] += 1;                                               \
    v_u8_st_tnsr((op), (w_fp8), _o2); (op)[1] += 1;                                               \
    v_u8_st_tnsr((op), (w_fp8), _o3); (op)[1] += 1;                                               \
  } while (0)

// Exact 12-op decode for 1 kg-block (32 rows) of a single 4D 256-col tile `nb`.
static inline void tpc_mxfp4_decode_exact_4d_kg(
    tensor w_mxfp4, tensor w_scale, tensor w_fp8, uchar256 lut64, uchar256 col_exp,
    int nb, int n0, int le, int e_off, int kg) {
  const uchar256 s = v_u8_ld_tnsr_b((int5){n0, kg, le, 0, 0}, w_scale);
  const uchar256 is_nan = v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)1, (uchar256)0);
  const uchar256 nan_mask = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x7F, (uchar256)0);
  const uchar256 depth = v_u8_sel_less_u8_b(s, col_exp, col_exp - s, (uchar256)0);
  const uchar256 mid_mag = (depth + (uchar256)1) << (uchar256)3;
  uchar256 min_mag = v_u8_sel_less_u8_b(depth, (uchar256)6, (uchar256)0x08, mid_mag);
  min_mag = v_u8_sel_grt_u8_b(depth, (uchar256)12, (uchar256)0x80, min_mag);
  min_mag = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x80, min_mag);
  uchar256 d2_16 = v_u8_sel_less_u8_b(
      depth, (uchar256)6, (uchar256)43, (depth << (uchar256)1) + (uchar256)17);
  d2_16 = v_u8_sel_grt_u8_b(depth, (uchar256)12, (uchar256)43, d2_16);
  d2_16 = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)43, d2_16);
  const uchar256 shift = (s - col_exp) << (uchar256)3;

  const int k0 = kg << 5;
  int5 wp = {0, nb, k0, le, 0};
  int5 op = {n0, k0, e_off, 0, 0};

  uchar256 a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  uchar256 a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  uchar256 a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  uchar256 a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;

  #pragma clang loop unroll(disable)
  for (int j = 0; j < 3; ++j) {
    const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    MXFP4_DECODE_STORE_4(lut64, a0 | (uchar256)0x80, a1 | (uchar256)0x80,
                         a2 | (uchar256)0x80, a3 | (uchar256)0x80,
                         d2_16, min_mag, nan_mask, shift, op, w_fp8);

    a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
    MXFP4_DECODE_STORE_4(lut64, b0 | (uchar256)0x80, b1 | (uchar256)0x80,
                         b2 | (uchar256)0x80, b3 | (uchar256)0x80,
                         d2_16, min_mag, nan_mask, shift, op, w_fp8);
  }
  const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
  MXFP4_DECODE_STORE_4(lut64, a0 | (uchar256)0x80, a1 | (uchar256)0x80,
                       a2 | (uchar256)0x80, a3 | (uchar256)0x80,
                       d2_16, min_mag, nan_mask, shift, op, w_fp8);
  MXFP4_DECODE_STORE_4(lut64, b0 | (uchar256)0x80, b1 | (uchar256)0x80,
                       b2 | (uchar256)0x80, b3 | (uchar256)0x80,
                       d2_16, min_mag, nan_mask, shift, op, w_fp8);
}

void main(tensor w_mxfp4, tensor w_scale, tensor tile_exp, tensor tile_flags,
          tensor tile_col_exp, tensor w_fp8, tensor col_scale_out,
          int v_start, int v_count, int use_tile_flags) {
  const int N = get_dim_size(w_fp8, 0);
  const int K = get_dim_size(w_fp8, 1);
  const int is_4d = (get_dim_size(w_mxfp4, 0) == 128) && ((N >> 1) > 128);
  const int k_groups = K >> 5;
  const int n_nb = (N + 255) >> 8;
  const int wid = get_index_space_offset()[0];
  const int nw = 24;

  // ===========================================================================
  // Path A: L1D-Coalesced 512-Col Pairing (4D & even n_nb) + Wave-Optimal K-Split
  // ===========================================================================
  if (is_4d && ((n_nb & 1) == 0)) {
    const int n_pairs = n_nb >> 1;
    const int base_tiles = v_count * n_pairs;
    int k_splits = 1;
    if (k_groups >= 8 && base_tiles < nw) {
      int best_w = (base_tiles + nw - 1) / nw;
      for (int s = 2; s <= 4; ++s) {
        if ((s << 1) > k_groups) break;
        const int ws = (base_tiles * s + nw - 1) / nw;
        // Accept split s only if it cuts wave time by >= 10% (amortizing Pass 1 scale scan).
        if (ws * k_splits * 10 < best_w * s * 9) {
          best_w = ws;
          k_splits = s;
        }
      }
    }
    const int total_tasks = base_tiles * k_splits;

    for (int t = wid; t < total_tasks; t += nw) {
      int rem = t;
      int ks = 0;
      if (k_splits > 1) {
        while (rem >= base_tiles) {
          rem -= base_tiles;
          ++ks;
        }
      }
      int e_off = 0;
      while (rem >= n_pairs) {
        rem -= n_pairs;
        ++e_off;
      }
      const int pair = rem;
      const int nb0 = pair << 1;
      const int nb1 = nb0 + 1;
      const int n0 = nb0 << 8;
      const int n1 = nb1 << 8;

      const int le = s_i32_ld_g(gen_addr((int5){v_start + e_off, 0, 0, 0, 0}, tile_exp));
      if (le < 0) continue;

      const int f0 = (use_tile_flags != 0)
          ? s_i32_ld_g(gen_addr((int5){nb0, le, 0, 0, 0}, tile_flags))
          : 1;
      const int f1 = (use_tile_flags != 0)
          ? s_i32_ld_g(gen_addr((int5){nb1, le, 0, 0, 0}, tile_flags))
          : 1;

      const int kg_per = (k_groups + k_splits - 1) / k_splits;
      const int kg_beg = ks * kg_per;
      const int kg_end = s_i32_min(k_groups, kg_beg + kg_per);
      if (kg_beg >= kg_end) continue;

      // Load pre-scanned col_exp (1x 256B SRAM hit) when use_tile_flags != 0, skipping the
      // redundant Pass-1 w_scale scan across all k_groups and k_splits.
      uchar256 col_exp0, col_exp1;
      if (use_tile_flags != 0) {
        col_exp0 = v_u8_ld_tnsr_b((int5){n0, le, 0, 0, 0}, tile_col_exp);
        col_exp1 = v_u8_ld_tnsr_b((int5){n1, le, 0, 0, 0}, tile_col_exp);
      } else {
        const uchar256 smax0 = tpc_mxfp4_scan_smax_256(w_scale, n0, le, k_groups, 1);
        const uchar256 smax1 = tpc_mxfp4_scan_smax_256(w_scale, n1, le, k_groups, 1);
        col_exp0 = v_u8_sel_less_u8_b(smax0, (uchar256)6, (uchar256)1, smax0 - (uchar256)5);
        col_exp1 = v_u8_sel_less_u8_b(smax1, (uchar256)6, (uchar256)1, smax1 - (uchar256)5);
      }
      if (ks == 0) {
        tpc_mxfp4_store_col_scale(col_scale_out, n0, e_off, col_exp0);
        tpc_mxfp4_store_col_scale(col_scale_out, n1, e_off, col_exp1);
      }

      const int k_start = kg_beg << 5;
      int5 sp0 = {n0, kg_beg, le, 0, 0};
      int5 sp1 = {n1, kg_beg, le, 0, 0};
      int5 wp0 = {0, nb0, k_start, le, 0};
      int5 wp1 = {0, nb1, k_start, le, 0};
      int5 op0 = {n0, k_start, e_off, 0, 0};
      int5 op1 = {n1, k_start, e_off, 0, 0};

      if (f0 == 2 && f1 == 2) {
        // Tier 0 (2-VPU-op dual-plane lut2) + lockstep L1D-coalesced 512-col Ping-Pong!
        // Tier 0 guarantees smax >= 6, so col_exp == smax - 5 and smax - 1 == col_exp + 4.
        const uchar256 lut2 = tpc_mxfp4_make_fp8_lut2();
        const uchar256 smax0_m1 = col_exp0 + (uchar256)4;
        const uchar256 smax1_m1 = col_exp1 + (uchar256)4;
        #pragma clang loop unroll(disable)
        for (int kg = kg_beg; kg < kg_end; ++kg) {
          const uchar256 s0 = v_u8_ld_tnsr_b(sp0, w_scale); sp0[1] += 1;
          const uchar256 s1 = v_u8_ld_tnsr_b(sp1, w_scale); sp1[1] += 1;
          const uchar256 p0 = (uchar256)0x80 | ((s0 - smax0_m1) << (uchar256)4);
          const uchar256 p1 = (uchar256)0x80 | ((s1 - smax1_m1) << (uchar256)4);

          uchar256 a0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          uchar256 a1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
          uchar256 a2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          uchar256 a3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;

          #pragma clang loop unroll(disable)
          for (int j = 0; j < 7; ++j) {
            const uchar256 b0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            const uchar256 b1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            const uchar256 b2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            const uchar256 b3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            MXFP4_T0_PAIR_STORE_2(lut2, a0, a1, a2, a3, p0, p1, op0, op1, w_fp8);

            a0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            a1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            a2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            a3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            MXFP4_T0_PAIR_STORE_2(lut2, b0, b1, b2, b3, p0, p1, op0, op1, w_fp8);
          }
          const uchar256 b0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          const uchar256 b1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
          const uchar256 b2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          const uchar256 b3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
          MXFP4_T0_PAIR_STORE_2(lut2, a0, a1, a2, a3, p0, p1, op0, op1, w_fp8);
          MXFP4_T0_PAIR_STORE_2(lut2, b0, b1, b2, b3, p0, p1, op0, op1, w_fp8);
        }
      } else if (f0 != 1 && f1 != 1) {
        // Tier 1 (3-VPU-op lut_max + saturating sub.u8) + lockstep L1D-coalesced 512-col Ping-Pong!
        const uchar256 lut_m = tpc_mxfp4_make_fp8_lut_max();
        const uchar256 c0_p5 = col_exp0 + (uchar256)5;
        const uchar256 c1_p5 = col_exp1 + (uchar256)5;
        #pragma clang loop unroll(disable)
        for (int kg = kg_beg; kg < kg_end; ++kg) {
          const uchar256 s0 = v_u8_ld_tnsr_b(sp0, w_scale); sp0[1] += 1;
          const uchar256 s1 = v_u8_ld_tnsr_b(sp1, w_scale); sp1[1] += 1;
          const uchar256 sub0 = (c0_p5 - s0) << (uchar256)3;
          const uchar256 sub1 = (c1_p5 - s1) << (uchar256)3;

          uchar256 a0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          uchar256 a1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
          uchar256 a2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          uchar256 a3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;

          #pragma clang loop unroll(disable)
          for (int j = 0; j < 7; ++j) {
            const uchar256 b0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            const uchar256 b1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            const uchar256 b2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            const uchar256 b3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            MXFP4_T1_PAIR_STORE_2(lut_m, a0, a1, a2, a3, sub0, sub1, op0, op1, w_fp8);

            a0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            a1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            a2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
            a3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
            MXFP4_T1_PAIR_STORE_2(lut_m, b0, b1, b2, b3, sub0, sub1, op0, op1, w_fp8);
          }
          const uchar256 b0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          const uchar256 b1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
          const uchar256 b2 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp0[2] += 1;
          const uchar256 b3 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp1[2] += 1;
          MXFP4_T1_PAIR_STORE_2(lut_m, a0, a1, a2, a3, sub0, sub1, op0, op1, w_fp8);
          MXFP4_T1_PAIR_STORE_2(lut_m, b0, b1, b2, b3, sub0, sub1, op0, op1, w_fp8);
        }
      } else {
        // Tier 2 (12-op exact RHNE subnormal + 0x7F NaN): per-kg 8 KiB L1D-resident pair!
        const uchar256 lut64 = tpc_mxfp4_make_fp8_lut64();
        #pragma clang loop unroll(disable)
        for (int kg = kg_beg; kg < kg_end; ++kg) {
          tpc_mxfp4_decode_exact_4d_kg(w_mxfp4, w_scale, w_fp8, lut64, col_exp0,
                                       nb0, n0, le, e_off, kg);
          tpc_mxfp4_decode_exact_4d_kg(w_mxfp4, w_scale, w_fp8, lut64, col_exp1,
                                       nb1, n1, le, e_off, kg);
        }
      }
    }
    return;
  }

  // ===========================================================================
  // Path B: Single 256-col tile fallback (3D for N <= 256 / non-256 tail, or 4D odd n_nb)
  // ===========================================================================
  const int total_tiles = v_count * n_nb;
  const uchar256 lut64 = tpc_mxfp4_make_fp8_lut64();
  const uchar256 lut_m = tpc_mxfp4_make_fp8_lut_max();
  const uchar256 lut2  = tpc_mxfp4_make_fp8_lut2();

  for (int t = wid; t < total_tiles; t += nw) {
    int rem = t;
    int e_off = 0;
    while (rem >= n_nb) {
      rem -= n_nb;
      ++e_off;
    }
    const int nb = rem;
    const int n0 = nb << 8;
    const int le = s_i32_ld_g(gen_addr((int5){v_start + e_off, 0, 0, 0, 0}, tile_exp));
    if (le < 0) continue;

    const int flag = (use_tile_flags != 0)
        ? s_i32_ld_g(gen_addr((int5){nb, le, 0, 0, 0}, tile_flags))
        : 1;

    uchar256 col_exp;
    if (use_tile_flags != 0) {
      col_exp = v_u8_ld_tnsr_b((int5){n0, le, 0, 0, 0}, tile_col_exp);
    } else {
      const uchar256 smax = tpc_mxfp4_scan_smax_256(w_scale, n0, le, k_groups, 1);
      col_exp = v_u8_sel_less_u8_b(smax, (uchar256)6, (uchar256)1, smax - (uchar256)5);
    }
    tpc_mxfp4_store_col_scale(col_scale_out, n0, e_off, col_exp);

    int5 sp = {n0, 0, le, 0, 0};
    int5 op = {n0, 0, e_off, 0, 0};

    if (is_4d) {
      int5 wp = {0, nb, 0, le, 0};
      if (flag == 2) {
        const uchar256 smax_m1 = col_exp + (uchar256)4;
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
          const uchar256 plane = (uchar256)0x80 | ((s - smax_m1) << (uchar256)4);
          uchar256 a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          uchar256 a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          uchar256 a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          uchar256 a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 3; ++j) {
            const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            MXFP4_T0_STORE_4(lut2, a0, a1, a2, a3, plane, op, w_fp8);
            a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            MXFP4_T0_STORE_4(lut2, b0, b1, b2, b3, plane, op, w_fp8);
          }
          const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          MXFP4_T0_STORE_4(lut2, a0, a1, a2, a3, plane, op, w_fp8);
          MXFP4_T0_STORE_4(lut2, b0, b1, b2, b3, plane, op, w_fp8);
        }
      } else if (flag == 0) {
        const uchar256 c_p5 = col_exp + (uchar256)5;
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
          const uchar256 sub_sh = (c_p5 - s) << (uchar256)3;
          uchar256 a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          uchar256 a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          uchar256 a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          uchar256 a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 3; ++j) {
            const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            MXFP4_T1_STORE_4(lut_m, a0 | (uchar256)0x80, a1 | (uchar256)0x80,
                             a2 | (uchar256)0x80, a3 | (uchar256)0x80, sub_sh, op, w_fp8);
            a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            MXFP4_T1_STORE_4(lut_m, b0 | (uchar256)0x80, b1 | (uchar256)0x80,
                             b2 | (uchar256)0x80, b3 | (uchar256)0x80, sub_sh, op, w_fp8);
          }
          const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          MXFP4_T1_STORE_4(lut_m, a0 | (uchar256)0x80, a1 | (uchar256)0x80,
                           a2 | (uchar256)0x80, a3 | (uchar256)0x80, sub_sh, op, w_fp8);
          MXFP4_T1_STORE_4(lut_m, b0 | (uchar256)0x80, b1 | (uchar256)0x80,
                           b2 | (uchar256)0x80, b3 | (uchar256)0x80, sub_sh, op, w_fp8);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          tpc_mxfp4_decode_exact_4d_kg(w_mxfp4, w_scale, w_fp8, lut64, col_exp,
                                       nb, n0, le, e_off, kg);
        }
      }
    } else {
      // 3D fallback {N/2, K, E}: mask UNPCK_4_TO_8 bits[3:0] cleanly.
      int5 wp = {n0 >> 1, 0, le, 0, 0};
      if (flag == 2) {
        const uchar256 smax_m1 = col_exp + (uchar256)4;
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
          const uchar256 plane = (uchar256)0x80 | ((s - smax_m1) << (uchar256)4);
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 8; ++j) {
            const uchar256 r0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            MXFP4_T0_STORE_4(lut2, r0 & (uchar256)0x0F, r1 & (uchar256)0x0F,
                             r2 & (uchar256)0x0F, r3 & (uchar256)0x0F, plane, op, w_fp8);
          }
        }
      } else if (flag == 0) {
        const uchar256 c_p5 = col_exp + (uchar256)5;
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
          const uchar256 sub_sh = (c_p5 - s) << (uchar256)3;
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 8; ++j) {
            const uchar256 r0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            MXFP4_T1_STORE_4(lut_m, (r0 & (uchar256)0x0F) | (uchar256)0x80,
                             (r1 & (uchar256)0x0F) | (uchar256)0x80,
                             (r2 & (uchar256)0x0F) | (uchar256)0x80,
                             (r3 & (uchar256)0x0F) | (uchar256)0x80, sub_sh, op, w_fp8);
          }
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale); sp[1] += 1;
          const uchar256 is_nan = v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)1, (uchar256)0);
          const uchar256 nan_mask = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x7F, (uchar256)0);
          const uchar256 depth = v_u8_sel_less_u8_b(s, col_exp, col_exp - s, (uchar256)0);
          const uchar256 mid_mag = (depth + (uchar256)1) << (uchar256)3;
          uchar256 min_mag = v_u8_sel_less_u8_b(depth, (uchar256)6, (uchar256)0x08, mid_mag);
          min_mag = v_u8_sel_grt_u8_b(depth, (uchar256)12, (uchar256)0x80, min_mag);
          min_mag = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x80, min_mag);
          uchar256 d2_16 = v_u8_sel_less_u8_b(
              depth, (uchar256)6, (uchar256)43, (depth << (uchar256)1) + (uchar256)17);
          d2_16 = v_u8_sel_grt_u8_b(depth, (uchar256)12, (uchar256)43, d2_16);
          d2_16 = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)43, d2_16);
          const uchar256 shift = (s - col_exp) << (uchar256)3;

          #pragma clang loop unroll(disable)
          for (int j = 0; j < 8; ++j) {
            const uchar256 r0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            MXFP4_DECODE_STORE_4(lut64, (r0 & (uchar256)0x0F) | (uchar256)0x80,
                                 (r1 & (uchar256)0x0F) | (uchar256)0x80,
                                 (r2 & (uchar256)0x0F) | (uchar256)0x80,
                                 (r3 & (uchar256)0x0F) | (uchar256)0x80,
                                 d2_16, min_mag, nan_mask, shift, op, w_fp8);
          }
        }
      }
    }
  }
}
