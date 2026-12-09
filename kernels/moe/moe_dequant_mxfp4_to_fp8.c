// SPDX-License-Identifier: Apache-2.0
// 24-core Zero-BF16, Pure-VRF OCP MXFP4 -> IEEE-143 FP8 weight dequantizer into 48 MiB SRAM.
//   - Canonical weights: w_mxfp4 {N/2, K, E_local} UINT8 (low nibble -> col 2*c, high -> 2*c+1)
//   - Canonical scales : w_scale {N, K/32, E_local} UINT8 (OCP E8M0: 0..254, 255=NaN)
//   - Virtual tile map : tile_exp {V_max} INT32 (maps virtual tile v -> local expert le, or -1 skip)
//   - Outputs          : w_fp8 {N, K, v_count} FP8_143 + col_scale_2x {N, v_count} FP32
//                        (col_scale_2x = 2 * 2^(col_exp-127) = 2^(col_exp-126), always normal
//                         FP32 even at u==0; shared with BlockFP8_128 FP8-MME consumers!)
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

void main(tensor w_mxfp4, tensor w_scale, tensor tile_exp,
          tensor w_fp8, tensor col_scale_out,
          int v_start, int v_count) {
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

    // Pass 1: on-the-fly column-wise max finite E8M0 scale -> col_exp = max(smax - 5, 0).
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
        smax, (uchar256)5, (uchar256)0, smax - (uchar256)5);
    // Emit linear FP32 col_scale_2x = 2^(col_exp - 126) directly (col_exp in [0..249] -> always normal FP32!)
    {
      const ushort256 ce16 = convert_uchar256_to_ushort256(col_exp, 0);
      const uint128 ce_e = convert_ushort128_to_uint128(ce16.v1, 0);
      const uint128 ce_o = convert_ushort128_to_uint128(ce16.v2, 0);
      const tpc_moe_256_t cs = tpc_mxfp4_deinterleave_f256((float256){
          (float64)((ce_e.v1 + 1u) << 23), (float64)((ce_o.v1 + 1u) << 23),
          (float64)((ce_e.v2 + 1u) << 23), (float64)((ce_o.v2 + 1u) << 23)});
      v_f32_st_tnsr((int5){n0,       e_off, 0, 0, 0}, col_scale_out, cs.v0.v1);
      v_f32_st_tnsr((int5){n0 + 64,  e_off, 0, 0, 0}, col_scale_out, cs.v0.v2);
      v_f32_st_tnsr((int5){n0 + 128, e_off, 0, 0, 0}, col_scale_out, cs.v1.v1);
      v_f32_st_tnsr((int5){n0 + 192, e_off, 0, 0, 0}, col_scale_out, cs.v1.v2);
    }

    // Pass 2: 4x-unrolled UNPCK_4_TO_8 -> lut64 -> branchless 5-op exact FP8_143 store.
    sp[1] = 0;
    int5 op = {n0, 0, e_off, 0, 0};

    if (is_4d) {
      // 4D view {128, N/256, K, E}: HW OOB zero-pad guarantees UNPCK_4_TO_8 outputs 0x00..0x0F!
      int5 wp = {0, nb, 0, le, 0};
      #pragma clang loop unroll(disable)
      for (int kg = 0; kg < k_groups; ++kg) {
        const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
        sp[1] += 1;
        const uchar256 is_nan = v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)1, (uchar256)0);
        const uchar256 fallback_val =
            v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x7F, (uchar256)0);
        const uchar256 depth = v_u8_sel_less_u8_b(s, col_exp, col_exp - s, (uchar256)0);
        const uchar256 mid_mag = (depth + (uchar256)1) << (uchar256)3;
        uchar256 min_mag = v_u8_sel_less_u8_b(depth, (uchar256)6, (uchar256)0x08, mid_mag);
        min_mag = v_u8_sel_grt_u8_b(depth, (uchar256)8, (uchar256)0x80, min_mag);
        min_mag = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x80, min_mag);
        const uchar256 shift = (s - col_exp) << (uchar256)3;

        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
          const uchar256 r0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 r1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 r2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;
          const uchar256 r3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[2] += 1;

          const uchar256 i0 = r0 | (uchar256)0x80;
          const uchar256 i1 = r1 | (uchar256)0x80;
          const uchar256 i2 = r2 | (uchar256)0x80;
          const uchar256 i3 = r3 | (uchar256)0x80;

          const uchar256 w0 = v_u8_shuffle_b(lut64, i0, 0, i0);
          const uchar256 w1 = v_u8_shuffle_b(lut64, i1, 0, i1);
          const uchar256 w2 = v_u8_shuffle_b(lut64, i2, 0, i2);
          const uchar256 w3 = v_u8_shuffle_b(lut64, i3, 0, i3);

          const uchar256 a0 = w0 & (uchar256)0x7F;
          const uchar256 a1 = w1 & (uchar256)0x7F;
          const uchar256 a2 = w2 & (uchar256)0x7F;
          const uchar256 a3 = w3 & (uchar256)0x7F;

          const uchar256 o0 = v_u8_sel_less_u8_b(a0, min_mag, fallback_val, w0 + shift);
          const uchar256 o1 = v_u8_sel_less_u8_b(a1, min_mag, fallback_val, w1 + shift);
          const uchar256 o2 = v_u8_sel_less_u8_b(a2, min_mag, fallback_val, w2 + shift);
          const uchar256 o3 = v_u8_sel_less_u8_b(a3, min_mag, fallback_val, w3 + shift);

          v_u8_st_tnsr(op, w_fp8, o0); op[1] += 1;
          v_u8_st_tnsr(op, w_fp8, o1); op[1] += 1;
          v_u8_st_tnsr(op, w_fp8, o2); op[1] += 1;
          v_u8_st_tnsr(op, w_fp8, o3); op[1] += 1;
        }
      }
    } else {
      // 3D fallback {N/2, K, E} for N <= 256 or non-256-multiple tails: mask bits[3:0] cleanly.
      int5 wp = {n0 >> 1, 0, le, 0, 0};
      #pragma clang loop unroll(disable)
      for (int kg = 0; kg < k_groups; ++kg) {
        const uchar256 s = v_u8_ld_tnsr_b(sp, w_scale);
        sp[1] += 1;
        const uchar256 is_nan = v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)1, (uchar256)0);
        const uchar256 fallback_val =
            v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x7F, (uchar256)0);
        const uchar256 depth = v_u8_sel_less_u8_b(s, col_exp, col_exp - s, (uchar256)0);
        const uchar256 mid_mag = (depth + (uchar256)1) << (uchar256)3;
        uchar256 min_mag = v_u8_sel_less_u8_b(depth, (uchar256)6, (uchar256)0x08, mid_mag);
        min_mag = v_u8_sel_grt_u8_b(depth, (uchar256)8, (uchar256)0x80, min_mag);
        min_mag = v_u8_sel_eq_u8_b(is_nan, (uchar256)1, (uchar256)0x80, min_mag);
        const uchar256 shift = (s - col_exp) << (uchar256)3;

        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
          const uchar256 r0 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
          const uchar256 r1 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
          const uchar256 r2 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;
          const uchar256 r3 = v_u8_ld_tnsr_b(wp, w_mxfp4, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1); wp[1] += 1;

          const uchar256 i0 = (r0 & (uchar256)0x0F) | (uchar256)0x80;
          const uchar256 i1 = (r1 & (uchar256)0x0F) | (uchar256)0x80;
          const uchar256 i2 = (r2 & (uchar256)0x0F) | (uchar256)0x80;
          const uchar256 i3 = (r3 & (uchar256)0x0F) | (uchar256)0x80;

          const uchar256 w0 = v_u8_shuffle_b(lut64, i0, 0, i0);
          const uchar256 w1 = v_u8_shuffle_b(lut64, i1, 0, i1);
          const uchar256 w2 = v_u8_shuffle_b(lut64, i2, 0, i2);
          const uchar256 w3 = v_u8_shuffle_b(lut64, i3, 0, i3);

          const uchar256 a0 = w0 & (uchar256)0x7F;
          const uchar256 a1 = w1 & (uchar256)0x7F;
          const uchar256 a2 = w2 & (uchar256)0x7F;
          const uchar256 a3 = w3 & (uchar256)0x7F;

          const uchar256 o0 = v_u8_sel_less_u8_b(a0, min_mag, fallback_val, w0 + shift);
          const uchar256 o1 = v_u8_sel_less_u8_b(a1, min_mag, fallback_val, w1 + shift);
          const uchar256 o2 = v_u8_sel_less_u8_b(a2, min_mag, fallback_val, w2 + shift);
          const uchar256 o3 = v_u8_sel_less_u8_b(a3, min_mag, fallback_val, w3 + shift);

          v_u8_st_tnsr(op, w_fp8, o0); op[1] += 1;
          v_u8_st_tnsr(op, w_fp8, o1); op[1] += 1;
          v_u8_st_tnsr(op, w_fp8, o2); op[1] += 1;
          v_u8_st_tnsr(op, w_fp8, o3); op[1] += 1;
        }
      }
    }
  }
}
