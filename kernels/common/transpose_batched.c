// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD vectorized batched 2D transpose:
//   ELEM_BYTES == 2  : common/transpose_batched_u16.o  (128x128 u16, 32 KiB VLM)
//   ELEM_BYTES == 4  : common/transpose_batched_u32.o  ( 64x64  u32, 16 KiB VLM)
//   ELEM_BYTES == 8  : common/transpose_batched_u64.o  ( 32x32  u64,  8 KiB VLM)
//   ELEM_BYTES == 16 : common/transpose_batched_u128.o ( 16x16 u128,  4 KiB VLM)
// Logical row-major tensors:
//   src : [B, M, N] -> dst : [B, N, M] (100% 256B vector loads and stores, zero scalar ops).
#include "../quant/tpc_transpose_u8_common.h"

#ifndef ELEM_BYTES
#define ELEM_BYTES 4
#endif

#if ELEM_BYTES == 2

void main(tensor src, tensor dst) {
  const int N = get_dim_size(src, 0);
  const int M = get_dim_size(src, 1);
  const int B = get_dim_size(src, 2);
  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 127) >> 7;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int m_end = s_i32_min(end[0], num_m);
  const int n_end = s_i32_min(end[1], num_n);
  const int b_end = s_i32_min(end[2], B);

  uint64 tile0[64];
  uint64 tile1[64];
  const uint64 lo16 = 0x0000FFFFu;
  const uint64 hi16 = 0xFFFF0000u;

  for (int b = beg[2]; b < b_end; ++b) {
    for (int nb = beg[1]; nb < n_end; ++nb) {
      const int n0 = nb << 7;
      const int valid_n = s_i32_min(128, N - n0);
      const int pairs_n = (valid_n + 1) >> 1;
      const int need_odd = (valid_n > 1) ? 1 : 0;

      for (int mb = beg[0]; mb < m_end; ++mb) {
        const int m0 = mb << 7;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 64; ++k) {
          const int mr = m0 + (k << 1);
          if (mr >= M) {
            tile0[k] = (uint64)0u;
            if (need_odd) tile1[k] = (uint64)0u;
            continue;
          }
          const uint64 r0 = (uint64)v_u16_ld_tnsr_b((int5){n0, mr, b, 0, 0}, src);
          const uint64 r1 = (mr + 1 < M)
              ? (uint64)v_u16_ld_tnsr_b((int5){n0, mr + 1, b, 0, 0}, src)
              : (uint64)0u;
          tile0[k] = (r0 & lo16) | ((r1 & lo16) << 16u);
          if (need_odd) {
            tile1[k] = (r0 >> 16u) | (r1 & hi16);
          }
        }

        tpc_transpose_64x64_u32(tile0);
        if (need_odd) {
          tpc_transpose_64x64_u32(tile1);
        }

        #pragma clang loop unroll(disable)
        for (int j = 0; j < pairs_n; ++j) {
          const int n_even = n0 + (j << 1);
          v_u16_st_tnsr((int5){m0, n_even, b, 0, 0}, dst, (ushort128)tile0[j]);
          if (n_even + 1 < N) {
            v_u16_st_tnsr((int5){m0, n_even + 1, b, 0, 0}, dst, (ushort128)tile1[j]);
          }
        }
      }
    }
  }
}

#elif ELEM_BYTES == 4

void main(tensor src, tensor dst) {
  const int N = get_dim_size(src, 0);
  const int M = get_dim_size(src, 1);
  const int B = get_dim_size(src, 2);
  const int num_m = (M + 63) >> 6;
  const int num_n = (N + 63) >> 6;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int m_end = s_i32_min(end[0], num_m);
  const int n_end = s_i32_min(end[1], num_n);
  const int b_end = s_i32_min(end[2], B);

  uint64 tile[64];

  for (int b = beg[2]; b < b_end; ++b) {
    for (int nb = beg[1]; nb < n_end; ++nb) {
      const int n0 = nb << 6;
      const int lim = s_i32_min(64, N - n0);

      for (int mb = beg[0]; mb < m_end; ++mb) {
        const int m0 = mb << 6;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 64; ++k) {
          const int mr = m0 + k;
          tile[k] = (mr < M)
              ? (uint64)v_i32_ld_tnsr_b((int5){n0, mr, b, 0, 0}, src)
              : (uint64)0u;
        }

        tpc_transpose_64x64_u32(tile);

        #pragma clang loop unroll(disable)
        for (int j = 0; j < lim; ++j) {
          v_i32_st_tnsr((int5){m0, n0 + j, b, 0, 0}, dst, (int64)tile[j]);
        }
      }
    }
  }
}

#elif ELEM_BYTES == 8

void main(tensor src, tensor dst) {
  const int N = get_dim_size(src, 0) >> 1;
  const int M = get_dim_size(src, 1);
  const int B = get_dim_size(src, 2);
  const int num_m = (M + 31) >> 5;
  const int num_n = (N + 31) >> 5;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int m_end = s_i32_min(end[0], num_m);
  const int n_end = s_i32_min(end[1], num_n);
  const int b_end = s_i32_min(end[2], B);

  uint64 tile[32];

  for (int b = beg[2]; b < b_end; ++b) {
    for (int nb = beg[1]; nb < n_end; ++nb) {
      const int n0 = nb << 5;
      const int lim = s_i32_min(32, N - n0);

      for (int mb = beg[0]; mb < m_end; ++mb) {
        const int m0 = mb << 5;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 32; ++k) {
          const int mr = m0 + k;
          tile[k] = (mr < M)
              ? (uint64)v_i32_ld_tnsr_b((int5){n0 << 1, mr, b, 0, 0}, src)
              : (uint64)0u;
        }

        tpc_transpose_32x32_u64(tile);

        #pragma clang loop unroll(disable)
        for (int j = 0; j < lim; ++j) {
          v_i32_st_tnsr((int5){m0 << 1, n0 + j, b, 0, 0}, dst, (int64)tile[j]);
        }
      }
    }
  }
}

#elif ELEM_BYTES == 16

void main(tensor src, tensor dst) {
  const int N = get_dim_size(src, 0) >> 2;
  const int M = get_dim_size(src, 1);
  const int B = get_dim_size(src, 2);
  const int num_m = (M + 15) >> 4;
  const int num_n = (N + 15) >> 4;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int m_end = s_i32_min(end[0], num_m);
  const int n_end = s_i32_min(end[1], num_n);
  const int b_end = s_i32_min(end[2], B);

  uint64 tile[16];

  for (int b = beg[2]; b < b_end; ++b) {
    for (int nb = beg[1]; nb < n_end; ++nb) {
      const int n0 = nb << 4;
      const int lim = s_i32_min(16, N - n0);

      for (int mb = beg[0]; mb < m_end; ++mb) {
        const int m0 = mb << 4;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < 16; ++k) {
          const int mr = m0 + k;
          tile[k] = (mr < M)
              ? (uint64)v_i32_ld_tnsr_b((int5){n0 << 2, mr, b, 0, 0}, src)
              : (uint64)0u;
        }

        tpc_transpose_16x16_u128(tile);

        #pragma clang loop unroll(disable)
        for (int j = 0; j < lim; ++j) {
          v_i32_st_tnsr((int5){m0 << 2, n0 + j, b, 0, 0}, dst, (int64)tile[j]);
        }
      }
    }
  }
}

#else
#error "ELEM_BYTES must be 2, 4, 8, or 16"
#endif
