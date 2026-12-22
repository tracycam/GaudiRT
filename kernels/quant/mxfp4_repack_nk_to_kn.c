// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT pure on-device OCP MXFP4 weight repacking (NK -> canonical KN):
//   src : {K/2, N, B} UINT8  (row-major [B, N, K/2], lo=even k, hi=odd k)
//   dst : {N/2, K, B} UINT8  (row-major [B, K, N/2], lo=even n, hi=odd n)
// Index space: {ceil((N/2) / 256), ceil((K/2) / 64), B}.
// Uses 32 KiB VLM (tile_even[64] + tile_odd[64]) to perform fused 2x2 nibble transpose
// and 256B-aligned output cacheline stores with zero D2H/H2D round-trips.
#include "tpc_transpose_u8_common.h"

void main(tensor src, tensor dst) {
  const int half_k = get_dim_size(src, 0);
  const int B = get_dim_size(src, 2);
  const int half_n = get_dim_size(dst, 0);
  const int num_c = (half_n + 255) >> 8;
  const int num_kh = (half_k + 63) >> 6;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_c);
  const int kh_end = s_i32_min(end[1], num_kh);
  const int b_end = s_i32_min(end[2], B);

  uint64 tile_e[64];
  uint64 tile_o[64];

  for (int b = beg[2]; b < b_end; ++b) {
    for (int khb = beg[1]; khb < kh_end; ++khb) {
      const int kh0 = khb << 6;
      const int valid_kh = s_i32_min(64, half_k - kh0);
      const char load_cnt = (char)(valid_kh - 1);

      for (int cb = beg[0]; cb < c_end; ++cb) {
        const int c0 = cb << 8;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 64; ++k) {
          const int c_base = c0 + (k << 2);
          if (c_base >= half_n) {
            tile_e[k] = (uint64)0;
            tile_o[k] = (uint64)0;
            continue;
          }

          uchar256 ke0 = (uchar256)0, ko0 = (uchar256)0;
          uchar256 ke1 = (uchar256)0, ko1 = (uchar256)0;
          uchar256 ke2 = (uchar256)0, ko2 = (uchar256)0;
          uchar256 ke3 = (uchar256)0, ko3 = (uchar256)0;

          {
            const int n_row = c_base << 1;
            const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row,     b, 0, 0}, src, load_cnt, 0);
            const uchar256 a1 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row + 1, b, 0, 0}, src, load_cnt, 0);
            ke0 = (a0 & (uchar256)0x0F) | ((a1 & (uchar256)0x0F) << (uchar256)4);
            ko0 = (a0 >> (uchar256)4)   | (a1 & (uchar256)0xF0);
          }
          if (c_base + 1 < half_n) {
            const int n_row = (c_base + 1) << 1;
            const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row,     b, 0, 0}, src, load_cnt, 0);
            const uchar256 a1 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row + 1, b, 0, 0}, src, load_cnt, 0);
            ke1 = (a0 & (uchar256)0x0F) | ((a1 & (uchar256)0x0F) << (uchar256)4);
            ko1 = (a0 >> (uchar256)4)   | (a1 & (uchar256)0xF0);
          }
          if (c_base + 2 < half_n) {
            const int n_row = (c_base + 2) << 1;
            const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row,     b, 0, 0}, src, load_cnt, 0);
            const uchar256 a1 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row + 1, b, 0, 0}, src, load_cnt, 0);
            ke2 = (a0 & (uchar256)0x0F) | ((a1 & (uchar256)0x0F) << (uchar256)4);
            ko2 = (a0 >> (uchar256)4)   | (a1 & (uchar256)0xF0);
          }
          if (c_base + 3 < half_n) {
            const int n_row = (c_base + 3) << 1;
            const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row,     b, 0, 0}, src, load_cnt, 0);
            const uchar256 a1 = v_u8_ld_tnsr_partial_b((int5){kh0, n_row + 1, b, 0, 0}, src, load_cnt, 0);
            ke3 = (a0 & (uchar256)0x0F) | ((a1 & (uchar256)0x0F) << (uchar256)4);
            ko3 = (a0 >> (uchar256)4)   | (a1 & (uchar256)0xF0);
          }

          tile_e[k] = tpc_pack_4x4_dg0((uint64)ke0, (uint64)ke1, (uint64)ke2, (uint64)ke3);
          tile_o[k] = tpc_pack_4x4_dg0((uint64)ko0, (uint64)ko1, (uint64)ko2, (uint64)ko3);
        }

        tpc_transpose_64x64_u32(tile_e);
        #pragma clang loop unroll(disable)
        for (int q = 0; q < 4; ++q) {
          const int base = q << 4;
          for (int j = 0; j < 16; ++j) {
            const int kh_off = (j << 2) + q;
            if (kh_off < valid_kh) {
              v_u8_st_tnsr((int5){c0, (kh0 + kh_off) << 1, b, 0, 0}, dst, (uchar256)tile_e[base + j]);
            }
          }
        }

        tpc_transpose_64x64_u32(tile_o);
        #pragma clang loop unroll(disable)
        for (int q = 0; q < 4; ++q) {
          const int base = q << 4;
          for (int j = 0; j < 16; ++j) {
            const int kh_off = (j << 2) + q;
            if (kh_off < valid_kh) {
              v_u8_st_tnsr((int5){c0, ((kh0 + kh_off) << 1) + 1, b, 0, 0}, dst, (uchar256)tile_o[base + j]);
            }
          }
        }
      }
    }
  }
}
