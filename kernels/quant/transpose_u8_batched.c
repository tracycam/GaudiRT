// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT vectorized batched 1-byte transpose:
//   src : {N, M, B} UINT8  (row-major [B, M, N])
//   dst : {M, N, B} UINT8  (row-major [B, N, M])
// Index space: {ceil(M / 256), ceil(N / 128), B}.
// Uses 32 KiB VLM (two 64x64 u32 tiles) to issue 128B input loads and full 256B aligned output stores.
#include "tpc_transpose_u8_common.h"

void main(tensor src, tensor dst) {
  const int N = get_dim_size(src, 0);
  const int M = get_dim_size(src, 1);
  const int B = get_dim_size(src, 2);
  const int num_m = (M + 255) >> 8;
  const int num_n = (N + 127) >> 7;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int m_end = s_i32_min(end[0], num_m);
  const int n_end = s_i32_min(end[1], num_n);
  const int b_end = s_i32_min(end[2], B);

  uint64 tile0[64];
  uint64 tile1[64];

  for (int b = beg[2]; b < b_end; ++b) {
    for (int nb = beg[1]; nb < n_end; ++nb) {
      const int n0 = nb << 7;
      const int valid_n = s_i32_min(128, N - n0);
      const int need_hi = (valid_n > 64) ? 1 : 0;
      const char load_cnt = (char)(valid_n - 1);

      for (int mb = beg[0]; mb < m_end; ++mb) {
        const int m0 = mb << 8;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 64; ++k) {
          const int mr = m0 + (k << 2);
          if (mr >= M) {
            tile0[k] = (uint64)0;
            if (need_hi) tile1[k] = (uint64)0;
            continue;
          }
          const uint64 r0 = (uint64)v_u8_ld_tnsr_partial_b((int5){n0, mr, b, 0, 0}, src, load_cnt, 0);
          const uint64 r1 = (mr + 1 < M)
              ? (uint64)v_u8_ld_tnsr_partial_b((int5){n0, mr + 1, b, 0, 0}, src, load_cnt, 0)
              : (uint64)0;
          const uint64 r2 = (mr + 2 < M)
              ? (uint64)v_u8_ld_tnsr_partial_b((int5){n0, mr + 2, b, 0, 0}, src, load_cnt, 0)
              : (uint64)0;
          const uint64 r3 = (mr + 3 < M)
              ? (uint64)v_u8_ld_tnsr_partial_b((int5){n0, mr + 3, b, 0, 0}, src, load_cnt, 0)
              : (uint64)0;
          const uint128 packed = tpc_pack_4x4_dg0_dg1(r0, r1, r2, r3, need_hi);
          tile0[k] = packed.v1;
          if (need_hi) tile1[k] = packed.v2;
        }

        tpc_transpose_64x64_u32(tile0);
        const int lim0 = s_i32_min(64, valid_n);
        #pragma clang loop unroll(disable)
        for (int q = 0; q < 4; ++q) {
          const int base = q << 4;
          for (int j = 0; j < 16; ++j) {
            const int n_off = (j << 2) + q;
            if (n_off < lim0) {
              v_u8_st_tnsr((int5){m0, n0 + n_off, b, 0, 0}, dst, (uchar256)tile0[base + j]);
            }
          }
        }

        if (need_hi) {
          tpc_transpose_64x64_u32(tile1);
          const int lim1 = valid_n - 64;
          #pragma clang loop unroll(disable)
          for (int q = 0; q < 4; ++q) {
            const int base = q << 4;
            for (int j = 0; j < 16; ++j) {
              const int n_off = (j << 2) + q;
              if (n_off < lim1) {
                v_u8_st_tnsr((int5){m0, n0 + 64 + n_off, b, 0, 0}, dst, (uchar256)tile1[base + j]);
              }
            }
          }
        }
      }
    }
  }
}
