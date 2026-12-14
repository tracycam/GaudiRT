// SPDX-License-Identifier: Apache-2.0
// Shared 0-LUT Gaudi2 TPC vectorized 1-byte transpose primitives (16 KiB VLM 64x64 u32):
//   - tpc_pack_4x4_dg0 / tpc_pack_4x4_dg0_dg1: 12-op 4x4 byte transpose across 64 u32 lanes,
//     packing byte-columns {0,1,2,3} from DG0 (and optionally DG1) into one (or two) uint64 rows.
//   - tpc_transpose_64x64_u32: 6-stage radix-2 butterfly transpose of uint64 tile[64] (16 KiB VLM)
//     using Group-0-safe shuffle (Pitfall #25) + 1-cycle mov_group + 1-cycle mov_dual_group.
//   - Zero SFU LUTs (specialFunctionUsed == 0), zero variable shifts (Pitfall #22).
#ifndef GAUDI_KERNELS_TPC_TRANSPOSE_U8_COMMON_H_
#define GAUDI_KERNELS_TPC_TRANSPOSE_U8_COMMON_H_

#define TPC_T_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define TPC_T_SWAP   (SW_GROUP0_EN | SW_GROUP1_EN | TPC_T_ALL_DG)
#define TPC_T_G1     (SW_GROUP1_EN | TPC_T_ALL_DG)
#define TPC_T_G0     (SW_GROUP0_EN | TPC_T_ALL_DG)

// Permute 32-bit lanes within each 8-lane Group (G0 and G1 of all 4 Dual Groups).
// Pitfall #25: SHUFFLE.I32 sources G0 of each Dual Group; swap G1->G0 and merge back into G1.
static inline uint64 tpc_perm_g8_u32(uint64 x, uchar256 mask) {
  const int64 ix = (int64)x;
  const int64 s0 = v_i32_shuffle_b(ix, mask, 0, 0);
  const int64 x1 = v_i32_mov_group_b(ix, 0xffffffff, TPC_T_SWAP, 0);
  const int64 s1 = v_i32_shuffle_b(x1, mask, 0, 0);
  return (uint64)v_i32_mov_group_b(s1, 0xffffffff, TPC_T_G1, s0);
}

// 4x4 byte transpose across 4 consecutive rows (r0..r3) for DG0 (bytes 0..63), packing
// byte-columns {4*j+0, 4*j+1, 4*j+2, 4*j+3} (j=0..15) into DG0..DG3 of one uint64 row.
static inline uint64 tpc_pack_4x4_dg0(uint64 r0, uint64 r1, uint64 r2, uint64 r3) {
  const uint64 m8   = 0x00FF00FFu;
  const uint64 m8h  = 0xFF00FF00u;
  const uint64 m16  = 0x0000FFFFu;
  const uint64 m16h = 0xFFFF0000u;
  const uint64 t0 = (r0 & m8) | ((r1 & m8) << 8);
  const uint64 t1 = ((r0 >> 8) & m8) | (r1 & m8h);
  const uint64 t2 = (r2 & m8) | ((r3 & m8) << 8);
  const uint64 t3 = ((r2 >> 8) & m8) | (r3 & m8h);
  const uint64 c0 = (t0 & m16) | ((t2 & m16) << 16);
  const uint64 c1 = (t1 & m16) | ((t3 & m16) << 16);
  const uint64 c2 = (t0 >> 16) | (t2 & m16h);
  const uint64 c3 = (t1 >> 16) | (t3 & m16h);

  float64 res = (float64)c0;
  res = v_f32_mov_dual_group_all_b((float64)c1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), res);
  res = v_f32_mov_dual_group_all_b((float64)c2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), res);
  res = v_f32_mov_dual_group_all_b((float64)c3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), res);
  return (uint64)res;
}

// Same 4x4 byte transpose for both DG0 (bytes 0..63) and DG1 (bytes 64..127) simultaneously.
static inline uint128 tpc_pack_4x4_dg0_dg1(uint64 r0, uint64 r1, uint64 r2, uint64 r3,
                                           int need_dg1) {
  const uint64 m8   = 0x00FF00FFu;
  const uint64 m8h  = 0xFF00FF00u;
  const uint64 m16  = 0x0000FFFFu;
  const uint64 m16h = 0xFFFF0000u;
  const uint64 t0 = (r0 & m8) | ((r1 & m8) << 8);
  const uint64 t1 = ((r0 >> 8) & m8) | (r1 & m8h);
  const uint64 t2 = (r2 & m8) | ((r3 & m8) << 8);
  const uint64 t3 = ((r2 >> 8) & m8) | (r3 & m8h);
  const uint64 c0 = (t0 & m16) | ((t2 & m16) << 16);
  const uint64 c1 = (t1 & m16) | ((t3 & m16) << 16);
  const uint64 c2 = (t0 >> 16) | (t2 & m16h);
  const uint64 c3 = (t1 >> 16) | (t3 & m16h);

  float64 res0 = (float64)c0;
  res0 = v_f32_mov_dual_group_all_b((float64)c1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), res0);
  res0 = v_f32_mov_dual_group_all_b((float64)c2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), res0);
  res0 = v_f32_mov_dual_group_all_b((float64)c3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), res0);

  uint128 out;
  out.v1 = (uint64)res0;
  if (need_dg1) {
    float64 res1 = v_f32_mov_dual_group_all_b((float64)c0, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
    res1 = v_f32_mov_dual_group_all_b((float64)c1, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 3, 0, 0), res1);
    res1 = v_f32_mov_dual_group_all_b((float64)c2, 0xffffffff, 0, 0, 1, 0, MkWrA(0, 0, 3, 0), res1);
    res1 = v_f32_mov_dual_group_all_b((float64)c3, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 0, 3), res1);
    out.v2 = (uint64)res1;
  } else {
    out.v2 = (uint64)0;
  }
  return out;
}

// In-place 6-stage radix-2 transpose of a 64x64 uint32 matrix (16 KiB VLM).
static inline void tpc_transpose_64x64_u32(uint64 tile[64]) {
  const uint64 lid = read_lane_id_4b_b();
  const uchar256 m1 = (uchar256)((0x80u | ((lid & 7u) ^ 1u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | ((lid & 7u) ^ 2u)) * 0x01010101u);
  const uchar256 m4 = (uchar256)((0x80u | ((lid & 7u) ^ 4u)) * 0x01010101u);
  const uint64 bit0 = lid & 1u;
  const uint64 bit1 = lid & 2u;
  const uint64 bit2 = lid & 4u;

  // Stage 0 (stride 1): swap bit 0 of row and col.
  #pragma clang loop unroll(disable)
  for (int r = 0; r < 64; r += 2) {
    const uint64 a = tile[r];
    const uint64 b = tile[r + 1];
    const uint64 as = tpc_perm_g8_u32(a, m1);
    const uint64 bs = tpc_perm_g8_u32(b, m1);
    tile[r]     = v_u32_sel_eq_u32_b(bit0, 0u, a, bs);
    tile[r + 1] = v_u32_sel_eq_u32_b(bit0, 0u, as, b);
  }
  // Stage 1 (stride 2): swap bit 1 of row and col.
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 64; g += 4) {
    for (int i = 0; i < 2; ++i) {
      const int r = g + i;
      const uint64 a = tile[r];
      const uint64 b = tile[r + 2];
      const uint64 as = tpc_perm_g8_u32(a, m2);
      const uint64 bs = tpc_perm_g8_u32(b, m2);
      tile[r]     = v_u32_sel_eq_u32_b(bit1, 0u, a, bs);
      tile[r + 2] = v_u32_sel_eq_u32_b(bit1, 0u, as, b);
    }
  }
  // Stage 2 (stride 4): swap bit 2 of row and col.
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 64; g += 8) {
    for (int i = 0; i < 4; ++i) {
      const int r = g + i;
      const uint64 a = tile[r];
      const uint64 b = tile[r + 4];
      const uint64 as = tpc_perm_g8_u32(a, m4);
      const uint64 bs = tpc_perm_g8_u32(b, m4);
      tile[r]     = v_u32_sel_eq_u32_b(bit2, 0u, a, bs);
      tile[r + 4] = v_u32_sel_eq_u32_b(bit2, 0u, as, b);
    }
  }
  // Stage 3 (stride 8): swap bit 3 of row with Group (G0 <-> G1).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 64; g += 16) {
    for (int i = 0; i < 8; ++i) {
      const int r = g + i;
      const int64 a = (int64)tile[r];
      const int64 b = (int64)tile[r + 8];
      tile[r]     = (uint64)v_i32_mov_group_b(b, 0xffffffff, TPC_T_G1, a);
      tile[r + 8] = (uint64)v_i32_mov_group_b(a, 0xffffffff, TPC_T_G0, b);
    }
  }
  // Stage 4 (stride 16): swap bit 4 of row with DG bit 0 (DG0<->DG1, DG2<->DG3).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 64; g += 32) {
    for (int i = 0; i < 16; ++i) {
      const int r = g + i;
      const float64 a = (float64)tile[r];
      const float64 b = (float64)tile[r + 16];
      tile[r]      = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), a);
      tile[r + 16] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), b);
    }
  }
  // Stage 5 (stride 32): swap bit 5 of row with DG bit 1 ({DG0,DG1} <-> {DG2,DG3}).
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 32; ++i) {
    const float64 a = (float64)tile[i];
    const float64 b = (float64)tile[i + 32];
    tile[i]      = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a);
    tile[i + 32] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b);
  }
}

// In-place 5-stage radix-2 transpose of a 32x32 uint64 matrix (each u64 = 2 adjacent u32 lanes, 8 KiB VLM).
static inline void tpc_transpose_32x32_u64(uint64 tile[32]) {
  const uint64 lid = read_lane_id_4b_b();
  const uchar256 m2 = (uchar256)((0x80u | ((lid & 7u) ^ 2u)) * 0x01010101u);
  const uchar256 m4 = (uchar256)((0x80u | ((lid & 7u) ^ 4u)) * 0x01010101u);
  const uint64 bit1 = lid & 2u;
  const uint64 bit2 = lid & 4u;

  // Stage 0 (stride 1): swap bit 0 of row with pair bit 0 (lane bit 1).
  #pragma clang loop unroll(disable)
  for (int r = 0; r < 32; r += 2) {
    const uint64 a = tile[r];
    const uint64 b = tile[r + 1];
    const uint64 as = tpc_perm_g8_u32(a, m2);
    const uint64 bs = tpc_perm_g8_u32(b, m2);
    tile[r]     = v_u32_sel_eq_u32_b(bit1, 0u, a, bs);
    tile[r + 1] = v_u32_sel_eq_u32_b(bit1, 0u, as, b);
  }
  // Stage 1 (stride 2): swap bit 1 of row with pair bit 1 (lane bit 2).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 32; g += 4) {
    for (int i = 0; i < 2; ++i) {
      const int r = g + i;
      const uint64 a = tile[r];
      const uint64 b = tile[r + 2];
      const uint64 as = tpc_perm_g8_u32(a, m4);
      const uint64 bs = tpc_perm_g8_u32(b, m4);
      tile[r]     = v_u32_sel_eq_u32_b(bit2, 0u, a, bs);
      tile[r + 2] = v_u32_sel_eq_u32_b(bit2, 0u, as, b);
    }
  }
  // Stage 2 (stride 4): swap bit 2 of row with Group (G0 <-> G1).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 32; g += 8) {
    for (int i = 0; i < 4; ++i) {
      const int r = g + i;
      const int64 a = (int64)tile[r];
      const int64 b = (int64)tile[r + 4];
      tile[r]     = (uint64)v_i32_mov_group_b(b, 0xffffffff, TPC_T_G1, a);
      tile[r + 4] = (uint64)v_i32_mov_group_b(a, 0xffffffff, TPC_T_G0, b);
    }
  }
  // Stage 3 (stride 8): swap bit 3 of row with DG bit 0 (DG0<->DG1, DG2<->DG3).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 32; g += 16) {
    for (int i = 0; i < 8; ++i) {
      const int r = g + i;
      const float64 a = (float64)tile[r];
      const float64 b = (float64)tile[r + 8];
      tile[r]     = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), a);
      tile[r + 8] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), b);
    }
  }
  // Stage 4 (stride 16): swap bit 4 of row with DG bit 1 ({DG0,DG1} <-> {DG2,DG3}).
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 16; ++i) {
    const float64 a = (float64)tile[i];
    const float64 b = (float64)tile[i + 16];
    tile[i]      = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a);
    tile[i + 16] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b);
  }
}

// In-place 4-stage radix-2 transpose of a 16x16 uint128 matrix (each u128 = 4 adjacent u32 lanes, 4 KiB VLM).
static inline void tpc_transpose_16x16_u128(uint64 tile[16]) {
  const uint64 lid = read_lane_id_4b_b();
  const uchar256 m4 = (uchar256)((0x80u | ((lid & 7u) ^ 4u)) * 0x01010101u);
  const uint64 bit2 = lid & 4u;

  // Stage 0 (stride 1): swap bit 0 of row with quad bit 0 (lane bit 2).
  #pragma clang loop unroll(disable)
  for (int r = 0; r < 16; r += 2) {
    const uint64 a = tile[r];
    const uint64 b = tile[r + 1];
    const uint64 as = tpc_perm_g8_u32(a, m4);
    const uint64 bs = tpc_perm_g8_u32(b, m4);
    tile[r]     = v_u32_sel_eq_u32_b(bit2, 0u, a, bs);
    tile[r + 1] = v_u32_sel_eq_u32_b(bit2, 0u, as, b);
  }
  // Stage 1 (stride 2): swap bit 1 of row with Group (G0 <-> G1).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 16; g += 4) {
    for (int i = 0; i < 2; ++i) {
      const int r = g + i;
      const int64 a = (int64)tile[r];
      const int64 b = (int64)tile[r + 2];
      tile[r]     = (uint64)v_i32_mov_group_b(b, 0xffffffff, TPC_T_G1, a);
      tile[r + 2] = (uint64)v_i32_mov_group_b(a, 0xffffffff, TPC_T_G0, b);
    }
  }
  // Stage 2 (stride 4): swap bit 2 of row with DG bit 0 (DG0<->DG1, DG2<->DG3).
  #pragma clang loop unroll(disable)
  for (int g = 0; g < 16; g += 8) {
    for (int i = 0; i < 4; ++i) {
      const int r = g + i;
      const float64 a = (float64)tile[r];
      const float64 b = (float64)tile[r + 4];
      tile[r]     = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), a);
      tile[r + 4] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), b);
    }
  }
  // Stage 3 (stride 8): swap bit 3 of row with DG bit 1 ({DG0,DG1} <-> {DG2,DG3}).
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 8; ++i) {
    const float64 a = (float64)tile[i];
    const float64 b = (float64)tile[i + 8];
    tile[i]     = (uint64)v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), a);
    tile[i + 8] = (uint64)v_f32_mov_dual_group_all_b(a, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), b);
  }
}

#endif  // GAUDI_KERNELS_TPC_TRANSPOSE_U8_COMMON_H_
