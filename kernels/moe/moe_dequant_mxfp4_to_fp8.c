// SPDX-License-Identifier: Apache-2.0
// 24-core Zero-BF16, Pure-VRF OCP MXFP4 -> IEEE-143 FP8 weight dequantizer into 48 MiB SRAM.
//   - Canonical weights: w_mxfp4    {N/2, K, E_local} UINT8 (low nibble -> col 2*c, high -> 2*c+1)
//   - Canonical scales : w_scale    {N, K/32, E_local} UINT8 (OCP E8M0: 0..254, 255=NaN)
//   - Virtual tile map : tile_exp   {V_max} INT32 (maps virtual tile v -> local expert le, or -1 skip)
//   - Pre-scanned flags: tile_flags {stride, E_local} INT32 (from moe_mxfp4_scan_scales; SOB-ordered!)
//                        use_tile_flags==0 defaults safely to exact 12-op decode for standalone callers.
//   - Outputs          : w_fp8 {N, K, v_count} FP8_143 + col_scale {N, v_count} FP32
//                        (col_exp = max(smax - 5, 1), col_scale = 2^(col_exp - 127) >= 2^-126,
//                         always strictly normal FP32 even at u==0):
//       * Fast path (tile_flags[nb,le] == 0: max_depth <= 5 && !nan): 4-op A/B Ping-Pong!
//       * Exact path (tile_flags[nb,le] != 0): 12-op A/B Ping-Pong exact IEEE-143 normal +
//         RHNE subnormals through depth=12 / smax-s <= 17 + canonical 0x7F NaN!
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

// 4-op fast path (when max_depth <= 5 && !any_nan): all 14 non-zero E2M1 codes map strictly to
// normal FP8_143 (e_out in [1..14]), and 0x00 maps to 0x00.
#define MXFP4_FAST_STORE_4(lut, i0, i1, i2, i3, shift, op, w_fp8)                                 \
  do {                                                                                            \
    const uchar256 _w0 = v_u8_shuffle_b((lut), (i0), 0, (i0));                                    \
    const uchar256 _w1 = v_u8_shuffle_b((lut), (i1), 0, (i1));                                    \
    const uchar256 _w2 = v_u8_shuffle_b((lut), (i2), 0, (i2));                                    \
    const uchar256 _w3 = v_u8_shuffle_b((lut), (i3), 0, (i3));                                    \
    const uchar256 _o0 = v_u8_sel_eq_u8_b(_w0, (uchar256)0, (uchar256)0, _w0 + (shift));          \
    const uchar256 _o1 = v_u8_sel_eq_u8_b(_w1, (uchar256)0, (uchar256)0, _w1 + (shift));          \
    const uchar256 _o2 = v_u8_sel_eq_u8_b(_w2, (uchar256)0, (uchar256)0, _w2 + (shift));          \
    const uchar256 _o3 = v_u8_sel_eq_u8_b(_w3, (uchar256)0, (uchar256)0, _w3 + (shift));          \
    v_u8_st_tnsr((op), (w_fp8), _o0); (op)[1] += 1;                                               \
    v_u8_st_tnsr((op), (w_fp8), _o1); (op)[1] += 1;                                               \
    v_u8_st_tnsr((op), (w_fp8), _o2); (op)[1] += 1;                                               \
    v_u8_st_tnsr((op), (w_fp8), _o3); (op)[1] += 1;                                               \
  } while (0)

// 12-op exact path: branchless IEEE-143 FP8 normal + RHNE subnormal (bytes 16..31 of lut64,
// idx 0x90..0x9F safe per Pitfall #19) + canonical 0x7F NaN.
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

void main(tensor w_mxfp4, tensor w_scale, tensor tile_exp, tensor tile_flags,
          tensor w_fp8, tensor col_scale_out,
          int v_start, int v_count, int use_tile_flags) {
  const int N = get_dim_size(w_fp8, 0);
  const int K = get_dim_size(w_fp8, 1);
  const int is_4d = (get_dim_size(w_mxfp4, 0) == 128) && ((N >> 1) > 128);
  const int k_groups = K >> 5;
  const int n_nb = (N + 255) >> 8;
  const int total_tiles = v_count * n_nb;
  const int wid = get_index_space_offset()[0];

  const uchar256 lut64 = tpc_mxfp4_make_fp8_lut64();

  for (int t = wid; t < total_tiles; t += 24) {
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

    // SOB-ordered pre-scanned flag (0 = all normal fast path, !=0 = exact subnormal/NaN path).
    const int any_slow = (use_tile_flags != 0)
        ? s_i32_ld_g(gen_addr((int5){nb, le, 0, 0, 0}, tile_flags))
        : 1;

    // Pass 1: on-the-fly column-wise max finite E8M0 scale -> col_exp = max(smax - 5, 1).
    // Floor at 1 keeps col_scale = 2^(col_exp - 127) >= 2^-126 strictly normal FP32 even at u==0.
    uchar256 smax = (uchar256)0;
    int5 sp = {n0, 0, le, 0, 0};
    #pragma clang loop unroll(disable)
    for (int kg = 0; kg < k_groups; ++kg) {
      const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
      sp[1] += 1;
      const uchar256 s_fin = v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)0, s);
      smax = v_u8_max_b(smax, s_fin);
    }
    const uchar256 col_exp = v_u8_sel_less_u8_b(
        smax, (uchar256)6, (uchar256)1, smax - (uchar256)5);

    // Emit linear FP32 col_scale = 2^(col_exp - 127) directly (col_exp in [1..249] -> normal FP32!)
    {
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

    // Pass 2: 2-phase Ping-Pong A/B software-pipelined UNPCK_4_TO_8 -> FP8_143 store.
    sp[1] = 0;
    int5 op = {n0, 0, e_off, 0, 0};

    if (is_4d) {
      int5 wp = {0, nb, 0, le, 0};
      if (!any_slow) {
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
          sp[1] += 1;
          const uchar256 shift = (s - col_exp) << (uchar256)3;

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
            MXFP4_FAST_STORE_4(lut64, a0 | (uchar256)0x80, a1 | (uchar256)0x80,
                               a2 | (uchar256)0x80, a3 | (uchar256)0x80, shift, op, w_fp8);

            a0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            a3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
            MXFP4_FAST_STORE_4(lut64, b0 | (uchar256)0x80, b1 | (uchar256)0x80,
                               b2 | (uchar256)0x80, b3 | (uchar256)0x80, shift, op, w_fp8);
          }
          const uchar256 b0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 b3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          MXFP4_FAST_STORE_4(lut64, a0 | (uchar256)0x80, a1 | (uchar256)0x80,
                             a2 | (uchar256)0x80, a3 | (uchar256)0x80, shift, op, w_fp8);
          MXFP4_FAST_STORE_4(lut64, b0 | (uchar256)0x80, b1 | (uchar256)0x80,
                             b2 | (uchar256)0x80, b3 | (uchar256)0x80, shift, op, w_fp8);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
          sp[1] += 1;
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
      }
    } else {
      // 3D fallback {N/2, K, E} for N <= 256 or non-256-multiple tails: mask bits[3:0] cleanly.
      int5 wp = {n0 >> 1, 0, le, 0, 0};
      if (!any_slow) {
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
          sp[1] += 1;
          const uchar256 shift = (s - col_exp) << (uchar256)3;
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 8; ++j) {
            const uchar256 r0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            const uchar256 r3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
            MXFP4_FAST_STORE_4(lut64, (r0 & (uchar256)0x0F) | (uchar256)0x80,
                               (r1 & (uchar256)0x0F) | (uchar256)0x80,
                               (r2 & (uchar256)0x0F) | (uchar256)0x80,
                               (r3 & (uchar256)0x0F) | (uchar256)0x80,
                               shift, op, w_fp8);
          }
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int kg = 0; kg < k_groups; ++kg) {
          const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
          sp[1] += 1;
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
