// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-coalesced packed small-M batched transpose for 4-byte elements:
//   src : 3D {N, M, B} INT32  (row-major [B, M, N])
//   dst : 2D {N * M, B} INT32 (row-major [B, N, M] flattened along inner N*M)
// Supports every power-of-2 M in {2, 4, 8, 16, 32} (s = log2(M) in {1..5}).
// Packs (64 / M) output rows per 256B vector so every 64-col strip executes
// ONLY M full 256B loads + 6 bit-swap stages on M vectors + M full 256B stores
// (zero partial-cacheline RMW traffic, zero wasted butterfly compute on zeros).
#include "../quant/tpc_transpose_u8_common.h"

static inline void swap_g8(uint64 tile[32], int M, int stride,
                           uchar256 mask, uint64 lane_bit) {
  const int step = stride << 1;
  #pragma clang loop unroll(disable)
  for (int g = 0; g < M; g += step) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < stride; ++i) {
      const int r = g + i;
      const uint64 a = tile[r];
      const uint64 b = tile[r + stride];
      const uint64 as = tpc_perm_g8_u32(a, mask);
      const uint64 bs = tpc_perm_g8_u32(b, mask);
      tile[r]          = v_u32_sel_eq_u32_b(lane_bit, 0u, a, bs);
      tile[r + stride] = v_u32_sel_eq_u32_b(lane_bit, 0u, as, b);
    }
  }
}

static inline void swap_group(uint64 tile[32], int M, int stride) {
  const int step = stride << 1;
  #pragma clang loop unroll(disable)
  for (int g = 0; g < M; g += step) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < stride; ++i) {
      const int r = g + i;
      const int64 a = (int64)tile[r];
      const int64 b = (int64)tile[r + stride];
      tile[r]          = (uint64)v_i32_mov_group_b(b, 0xffffffff, TPC_T_G1, a);
      tile[r + stride] = (uint64)v_i32_mov_group_b(a, 0xffffffff, TPC_T_G0, b);
    }
  }
}

static inline void swap_dg0(uint64 tile[32], int M, int stride) {
  const int step = stride << 1;
  #pragma clang loop unroll(disable)
  for (int g = 0; g < M; g += step) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < stride; ++i) {
      const int r = g + i;
      const float64 a = (float64)tile[r];
      const float64 b = (float64)tile[r + stride];
      tile[r]          = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), a);
      tile[r + stride] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), b);
    }
  }
}

static inline void swap_dg1(uint64 tile[32], int M, int stride) {
  const int step = stride << 1;
  #pragma clang loop unroll(disable)
  for (int g = 0; g < M; g += step) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < stride; ++i) {
      const int r = g + i;
      const float64 a = (float64)tile[r];
      const float64 b = (float64)tile[r + stride];
      tile[r]          = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a);
      tile[r + stride] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b);
    }
  }
}

void main(tensor src, tensor dst, int log2_m) {
  const int N = get_dim_size(src, 0);
  const int M = get_dim_size(src, 1);
  const int B = get_dim_size(src, 2);
  const int num_n = (N + 63) >> 6;
  const int out_total = N * M;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_end = s_i32_min(end[1], num_n);
  const int b_end = s_i32_min(end[2], B);

  const uint64 lid = read_lane_id_4b_b();
  const uchar256 m1 = (uchar256)((0x80u | ((lid & 7u) ^ 1u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | ((lid & 7u) ^ 2u)) * 0x01010101u);
  const uchar256 m4 = (uchar256)((0x80u | ((lid & 7u) ^ 4u)) * 0x01010101u);
  const uint64 bit0 = lid & 1u;
  const uint64 bit1 = lid & 2u;
  const uint64 bit2 = lid & 4u;

  // Precompute bit-swap strides (1 << (lane_bit % log2_m)) for all 6 lane bits.
  int vb0 = 0;
  int vb1 = (1 >= log2_m) ? (1 - log2_m) : 1;
  int vb2 = 2; while (vb2 >= log2_m) vb2 -= log2_m;
  int vb3 = 3; while (vb3 >= log2_m) vb3 -= log2_m;
  int vb4 = 4; while (vb4 >= log2_m) vb4 -= log2_m;
  int vb5 = 5; while (vb5 >= log2_m) vb5 -= log2_m;
  const int st0 = 1 << vb0;
  const int st1 = 1 << vb1;
  const int st2 = 1 << vb2;
  const int st3 = 1 << vb3;
  const int st4 = 1 << vb4;
  const int st5 = 1 << vb5;

  // Output slot rotation: rot = 6 % log2_m (0 for M=2,4,8; 2 for M=16; 1 for M=32).
  int rot = 6;
  while (rot >= log2_m) rot -= log2_m;
  const int rot_mask = (1 << rot) - 1;
  const int rot_sh = log2_m - rot;

  uint64 tile[32];

  for (int b = beg[2]; b < b_end; ++b) {
    for (int nb = beg[1]; nb < n_end; ++nb) {
      const int n0 = nb << 6;
      const int out_base = n0 * M;

      #pragma clang loop unroll(disable)
      for (int m = 0; m < M; ++m) {
        tile[m] = (uint64)v_i32_ld_tnsr_b((int5){n0, m, b, 0, 0}, src);
      }

      swap_g8(tile, M, st0, m1, bit0);
      swap_g8(tile, M, st1, m2, bit1);
      swap_g8(tile, M, st2, m4, bit2);
      swap_group(tile, M, st3);
      swap_dg0(tile, M, st4);
      swap_dg1(tile, M, st5);

      #pragma clang loop unroll(disable)
      for (int g = 0; g < M; ++g) {
        const int og = (rot == 0) ? g : (((g & rot_mask) << rot_sh) | (g >> rot));
        const int off = out_base + (og << 6);
        if (off < out_total) {
          v_i32_st_tnsr((int5){off, b, 0, 0, 0}, dst, (int64)tile[g]);
        }
      }
    }
  }
}
