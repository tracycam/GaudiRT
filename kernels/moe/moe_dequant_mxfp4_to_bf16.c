// SPDX-License-Identifier: Apache-2.0
// 24-core Pure-VRF OCP MXFP4 -> BF16 weight dequantizer into 48 MiB SRAM (0-LUT, 0 spills).
// Uses Gaudi2 hardware LD_TNSR UNPCK_8_TO_16 (zero VPU unpack ops!) + 1-cycle shuffle.u8(lut32)
// + 1-cycle v_convert_f8_to_bf16_b to dequantize `e_count` consecutive experts from canonical:
//   w_mxfp4 : {N, K/2,  E_local} UINT8 (low nibble -> 2*kp, high nibble -> 2*kp+1)
//   w_scale : {N, K/32, E_local} UINT8 (exact OCP E8M0; DAZ-safe u==0 via dual-table lut32)
// into linear w_bf16 {N, K, e_count} BF16 for 2-slot SRAM Ping-Pong overlapped with 2xMME.
#include "tpc_moe_mxfp4.h"

void main(tensor w_mxfp4, tensor w_scale, tensor w_bf16, int e_start, int e_count) {
  const int N = get_dim_size(w_mxfp4, 0);
  const int K_half = get_dim_size(w_mxfp4, 1);
  const int k_groups = K_half >> 4;
  const int n_nb = (N + 255) >> 8;
  // Tile unit: (expert, kg_chunk of 4 K-groups = 128 K-rows, 256-col block) for 24-core balance.
  const int n_kblk = (k_groups + 3) >> 2;
  const int tiles_per_e = n_kblk * n_nb;
  const int total_tiles = e_count * tiles_per_e;
  const int wid = get_index_space_offset()[0];

  const uchar256 lut_fp8 = tpc_mxfp4_make_fp8_lut32();

  for (int t = wid; t < total_tiles; t += 24) {
    int rem = t;
    int e_off = 0;
    while (rem >= tiles_per_e) { rem -= tiles_per_e; ++e_off; }
    int kblk = 0;
    while (rem >= n_nb) { rem -= n_nb; ++kblk; }
    const int nb = rem;
    const int n0 = nb << 8;
    const int valid_n = s_i32_min(256, N - n0);
    const int le = e_start + e_off;
    const int kg0 = kblk << 2;
    const int kg_end = s_i32_min(k_groups, kg0 + 4);

    int5 sp0 = {n0,       kg0,      le,    0, 0};
    int5 sp1 = {n0 + 128, kg0,      le,    0, 0};
    int5 wp0 = {n0,       kg0 << 4, le,    0, 0};
    int5 wp1 = {n0 + 128, kg0 << 4, le,    0, 0};
    int5 dp0 = {n0,       kg0 << 5, e_off, 0, 0};
    int5 dp1 = {n0 + 128, kg0 << 5, e_off, 0, 0};

    if (valid_n == 256) {
      #pragma clang loop unroll(disable)
      for (int kg = kg0; kg < kg_end; ++kg) {
        const uchar256 s0 = v_u8_ld_tnsr_b(sp0, w_scale, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 s1 = v_u8_ld_tnsr_b(sp1, w_scale, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        sp0[1] += 1; sp1[1] += 1;
        const bfloat128 sc0 = tpc_mxfp4_e8m0_bf16_norm((ushort128)s0 & (ushort128)255);
        const bfloat128 sc1 = tpc_mxfp4_e8m0_bf16_norm((ushort128)s1 & (ushort128)255);
        const uchar256 u0_or0 = v_u8_sel_eq_u8_b(s0, (uchar256)0, (uchar256)0x90, (uchar256)0x80);
        const uchar256 u0_or1 = v_u8_sel_eq_u8_b(s1, (uchar256)0, (uchar256)0x90, (uchar256)0x80);

        #pragma loop_unroll(2)
        for (int j = 0; j < 16; ++j) {
          const uchar256 r0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
          const uchar256 r1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
          wp0[1] += 1; wp1[1] += 1;

          const uchar256 e0 = (r0 & (uchar256)15) | u0_or0;
          const uchar256 e1 = (r1 & (uchar256)15) | u0_or1;
          const uchar256 o0 = (r0 >> (uchar256)4) | u0_or0;
          const uchar256 o1 = (r1 >> (uchar256)4) | u0_or1;

          const minifloat256 fe0 = (minifloat256)v_u8_shuffle_b(lut_fp8, e0, 0, 0);
          const minifloat256 fe1 = (minifloat256)v_u8_shuffle_b(lut_fp8, e1, 0, 0);
          const minifloat256 fo0 = (minifloat256)v_u8_shuffle_b(lut_fp8, o0, 0, 0);
          const minifloat256 fo1 = (minifloat256)v_u8_shuffle_b(lut_fp8, o1, 0, 0);

          v_bf16_st_tnsr(dp0, w_bf16, v_bf16_mul_b(v_convert_f8_to_bf16_b(fe0), sc0));
          v_bf16_st_tnsr(dp1, w_bf16, v_bf16_mul_b(v_convert_f8_to_bf16_b(fe1), sc1));
          dp0[1] += 1; dp1[1] += 1;
          v_bf16_st_tnsr(dp0, w_bf16, v_bf16_mul_b(v_convert_f8_to_bf16_b(fo0), sc0));
          v_bf16_st_tnsr(dp1, w_bf16, v_bf16_mul_b(v_convert_f8_to_bf16_b(fo1), sc1));
          dp0[1] += 1; dp1[1] += 1;
        }
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int kg = kg0; kg < kg_end; ++kg) {
        const uchar256 s0 = v_u8_ld_tnsr_b(sp0, w_scale, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 s1 = v_u8_ld_tnsr_b(sp1, w_scale, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        sp0[1] += 1; sp1[1] += 1;
        const bfloat128 sc0 = tpc_mxfp4_e8m0_bf16_norm((ushort128)s0 & (ushort128)255);
        const bfloat128 sc1 = tpc_mxfp4_e8m0_bf16_norm((ushort128)s1 & (ushort128)255);
        const uchar256 u0_or0 = v_u8_sel_eq_u8_b(s0, (uchar256)0, (uchar256)0x90, (uchar256)0x80);
        const uchar256 u0_or1 = v_u8_sel_eq_u8_b(s1, (uchar256)0, (uchar256)0x90, (uchar256)0x80);

        #pragma clang loop unroll(disable)
        for (int j = 0; j < 16; ++j) {
          const uchar256 r0 = v_u8_ld_tnsr_b(wp0, w_mxfp4, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
          const uchar256 r1 = v_u8_ld_tnsr_b(wp1, w_mxfp4, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
          wp0[1] += 1; wp1[1] += 1;

          const bfloat128 be0 = v_bf16_mul_b(
              v_convert_f8_to_bf16_b((minifloat256)v_u8_shuffle_b(
                  lut_fp8, (r0 & (uchar256)15) | u0_or0, 0, 0)), sc0);
          const bfloat128 be1 = v_bf16_mul_b(
              v_convert_f8_to_bf16_b((minifloat256)v_u8_shuffle_b(
                  lut_fp8, (r1 & (uchar256)15) | u0_or1, 0, 0)), sc1);
          const bfloat128 bo0 = v_bf16_mul_b(
              v_convert_f8_to_bf16_b((minifloat256)v_u8_shuffle_b(
                  lut_fp8, (r0 >> (uchar256)4) | u0_or0, 0, 0)), sc0);
          const bfloat128 bo1 = v_bf16_mul_b(
              v_convert_f8_to_bf16_b((minifloat256)v_u8_shuffle_b(
                  lut_fp8, (r1 >> (uchar256)4) | u0_or1, 0, 0)), sc1);

          if (valid_n >= 128) {
            v_bf16_st_tnsr(dp0, w_bf16, be0);
            if (valid_n > 128) v_bf16_st_tnsr_partial(dp1, w_bf16, be1, (char)(valid_n - 129), 0);
            dp0[1] += 1; dp1[1] += 1;
            v_bf16_st_tnsr(dp0, w_bf16, bo0);
            if (valid_n > 128) v_bf16_st_tnsr_partial(dp1, w_bf16, bo1, (char)(valid_n - 129), 0);
            dp0[1] += 1; dp1[1] += 1;
          } else {
            v_bf16_st_tnsr_partial(dp0, w_bf16, be0, (char)(valid_n - 1), 0);
            dp0[1] += 1;
            v_bf16_st_tnsr_partial(dp0, w_bf16, bo0, (char)(valid_n - 1), 0);
            dp0[1] += 1;
          }
        }
      }
    }
  }
}
