// SPDX-License-Identifier: Apache-2.0
// General 256B-SIMD Byte / Boolean Logic Primitives (0 SFU LUTs, full 256B vector ALU):
//   op codes:
//     0 = BoolNot  : out = (a == 0) ? 1 : 0      (unary)
//     1 = BoolOr   : out = ((a | b) != 0) ? 1 : 0
//     2 = BoolAnd  : out = ((a != 0) & (b != 0)) ? 1 : 0
//     3 = BoolXor  : out = ((a != 0) ^ (b != 0)) ? 1 : 0
//     4 = U8Or     : out = a | b
//     5 = U8And    : out = a & b
//     6 = U8Xor    : out = a ^ b
//
//   BYTE_LOGIC_MODE == 0 : Full 1D contiguous (256 bytes/vec, 2x unrolled = 512 bytes/iter)
//                          a, b (unused for op=0), out : {N} UINT8
//   BYTE_LOGIC_MODE == 1 : Row-broadcast binary ([rows, cols] op [rows, 1])
//                          a, out : {cols * rows} UINT8 (packed paths) or {cols, rows} UINT8
//                          b      : {rows} UINT8
//                          swap_ab != 0 swaps operand order (for commutative ops, identical)
#ifndef BYTE_LOGIC_MODE
#define BYTE_LOGIC_MODE 0
#endif

static inline uchar256 apply_byte_op(uchar256 a, uchar256 b, int op) {
  if (op == 0) {
    return v_u8_xor_b(v_u8_min_b(a, (unsigned char)1), (unsigned char)1);
  }
  if (op == 1) {
    return v_u8_min_b(v_u8_or_b(a, b), (unsigned char)1);
  }
  if (op == 2) {
    return v_u8_and_b(v_u8_min_b(a, (unsigned char)1), v_u8_min_b(b, (unsigned char)1));
  }
  if (op == 3) {
    return v_u8_xor_b(v_u8_min_b(a, (unsigned char)1), v_u8_min_b(b, (unsigned char)1));
  }
  if (op == 4) {
    return v_u8_or_b(a, b);
  }
  if (op == 5) {
    return v_u8_and_b(a, b);
  }
  return v_u8_xor_b(a, b);
}

#if BYTE_LOGIC_MODE == 0

void main(tensor a, tensor b, tensor out, int N, int op) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int vb_beg = beg[0];
  const int vb_end = end[0];
  const int vb_full_end = s_i32_min(vb_end, N >> 8);
  const uchar256 z = (uchar256)0;

  int vb = vb_beg;
  if (op == 0) {
    #pragma clang loop unroll(disable)
    for (; vb + 1 < vb_full_end; vb += 2) {
      const int c0 = vb << 8;
      const int c1 = c0 + 256;
      const uchar256 a0 = v_u8_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, a);
      const uchar256 a1 = v_u8_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, a);
      v_u8_st_tnsr((int5){c0, 0, 0, 0, 0}, out,
                   v_u8_xor_b(v_u8_min_b(a0, (unsigned char)1), (unsigned char)1));
      v_u8_st_tnsr((int5){c1, 0, 0, 0, 0}, out,
                   v_u8_xor_b(v_u8_min_b(a1, (unsigned char)1), (unsigned char)1));
    }
    for (; vb < vb_full_end; ++vb) {
      const int c0 = vb << 8;
      const uchar256 a0 = v_u8_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, a);
      v_u8_st_tnsr((int5){c0, 0, 0, 0, 0}, out,
                   v_u8_xor_b(v_u8_min_b(a0, (unsigned char)1), (unsigned char)1));
    }
    if (vb < vb_end) {
      const int c0 = vb << 8;
      const int rem = N - c0;
      if (rem > 0) {
        const char cnt = (char)(rem - 1);
        const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){c0, 0, 0, 0, 0}, a, cnt, 0);
        v_u8_st_tnsr_partial((int5){c0, 0, 0, 0, 0}, out, apply_byte_op(a0, z, 0), cnt, 0);
      }
    }
    return;
  }

  #pragma clang loop unroll(disable)
  for (; vb + 1 < vb_full_end; vb += 2) {
    const int c0 = vb << 8;
    const int c1 = c0 + 256;
    const uchar256 a0 = v_u8_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, a);
    const uchar256 b0 = v_u8_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, b);
    const uchar256 a1 = v_u8_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, a);
    const uchar256 b1 = v_u8_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, b);
    v_u8_st_tnsr((int5){c0, 0, 0, 0, 0}, out, apply_byte_op(a0, b0, op));
    v_u8_st_tnsr((int5){c1, 0, 0, 0, 0}, out, apply_byte_op(a1, b1, op));
  }
  for (; vb < vb_full_end; ++vb) {
    const int c0 = vb << 8;
    const uchar256 a0 = v_u8_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, a);
    const uchar256 b0 = v_u8_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, b);
    v_u8_st_tnsr((int5){c0, 0, 0, 0, 0}, out, apply_byte_op(a0, b0, op));
  }
  if (vb < vb_end) {
    const int c0 = vb << 8;
    const int rem = N - c0;
    if (rem > 0) {
      const char cnt = (char)(rem - 1);
      const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){c0, 0, 0, 0, 0}, a, cnt, 0);
      const uchar256 b0 = v_u8_ld_tnsr_partial_b((int5){c0, 0, 0, 0, 0}, b, cnt, 0);
      v_u8_st_tnsr_partial((int5){c0, 0, 0, 0, 0}, out, apply_byte_op(a0, b0, op), cnt, 0);
    }
  }
}

#elif BYTE_LOGIC_MODE == 1

#define BL_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 bl_swap_g01(float64 v) {
  return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | BL_ALL_DG, 0);
}

// Replicate lanes [0..31] of `v` 2x -> [0,0,1,1,...,31,31] in 64 uint32 lanes.
static inline uint64 bl_dup2_lo32(uint64 v, uchar256 m_lo, uchar256 m_hi) {
  const float64 fv = (float64)v;
  // Move DG0 -> DG0 & DG1, DG1 -> DG2 & DG3 so each DG has its source 8-lane group in G0 or G1!
  const float64 dg_lo = v_f32_mov_dual_group_all_b(fv, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
  // DG0 needs G0->dup2(0..3 in G0, 4..7 in G1), DG1 needs G1->dup2(8..11 in G0, 12..15 in G1), etc.
  const float64 dg_sw = bl_swap_g01(dg_lo);
  // Select the 8 source lanes into G0 of each DG: DG0<-G0(0..7), DG1<-G1(8..15), DG2<-G0(16..23), DG3<-G1(24..31).
  const float64 src_g0 = v_f32_mov_dual_group_all_b(
      dg_sw, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 1, 0, 1), dg_lo);
  // In every DG, src_g0.G0 holds 8 lanes [x0..x7]; m_lo -> [x0,x0,x1,x1,x2,x2,x3,x3], m_hi -> [x4,x4,x5,x5,x6,x6,x7,x7].
  const float64 out_g0 = v_f32_shuffle_b(src_g0, m_lo, 0, 0);
  const float64 out_g1 = v_f32_shuffle_b(src_g0, m_hi, 0, 0);
  return (uint64)v_f32_mov_group_b(out_g1, 0xffffffff, SW_GROUP1_EN | BL_ALL_DG, out_g0);
}

static inline uint64 bl_rep4_bytes(uint64 b_raw, int op) {
  if (op <= 3) {
    return v_u32_sel_eq_u32_b(b_raw & 0xffu, 0u, 0u, 0x01010101u);
  }
  const uint64 b0 = b_raw & 0xffu;
  const uint64 b1 = b0 | (b0 << 8u);
  return b1 | (b1 << 16u);
}

// Row-broadcast: a_flat {rows * cols}, b {rows}, out_flat {rows * cols} UINT8.
// Index space {rows}: box[0] aligned to cacheline row multiple (e.g. 64 rows for cols == 4/8).
void main(tensor a, tensor b, tensor out, int rows, int cols, int op) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], rows);
  int r = beg[0];

  // Fast 256B-coalesced packed path for cols == 8 (64 rows = 512 bytes per iter!).
  if (cols == 8) {
    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uchar256 m_lo = (uchar256)((128u + (l8 >> 1u)) * 0x01010101u);
    const uchar256 m_hi = (uchar256)((128u + 4u + (l8 >> 1u)) * 0x01010101u);

    #pragma clang loop unroll(disable)
    for (; r + 64 <= r_end; r += 64) {
      // Load 64 bytes of b directly unpacked into 64 uint32 lanes, replicate each byte 4x into u32!
      const uint64 b_raw = (uint64)v_u8_ld_tnsr_b((int5){r, 0, 0, 0, 0}, b, SW_UNPACK | SW_UNPCK_8_TO_32, 0, 1);
      const uint64 b_rep4 = bl_rep4_bytes(b_raw, op);
      const uint64 b_hi_in = (uint64)v_f32_mov_dual_group_all_b(
          (float64)b_rep4, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
      const uchar256 b0 = (uchar256)bl_dup2_lo32(b_rep4, m_lo, m_hi);
      const uchar256 b1 = (uchar256)bl_dup2_lo32(b_hi_in, m_lo, m_hi);
      const uchar256 a0 = v_u8_ld_tnsr_b((int5){r * 8,       0, 0, 0, 0}, a);
      const uchar256 a1 = v_u8_ld_tnsr_b((int5){r * 8 + 256, 0, 0, 0, 0}, a);
      v_u8_st_tnsr((int5){r * 8,       0, 0, 0, 0}, out, apply_byte_op(a0, b0, op));
      v_u8_st_tnsr((int5){r * 8 + 256, 0, 0, 0, 0}, out, apply_byte_op(a1, b1, op));
    }
    for (; r < r_end; ++r) {
      const unsigned char bv = s_u8_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, b));
      const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){r * 8, 0, 0, 0, 0}, a, 7, 0);
      v_u8_st_tnsr_partial((int5){r * 8, 0, 0, 0, 0}, out, apply_byte_op(a0, (uchar256)bv, op), 7, 0);
    }
    return;
  }

  // Fast 256B-coalesced packed path for cols == 4 (64 rows = 256 bytes per iter!).
  if (cols == 4) {
    #pragma clang loop unroll(disable)
    for (; r + 64 <= r_end; r += 64) {
      const uint64 b_raw = (uint64)v_u8_ld_tnsr_b((int5){r, 0, 0, 0, 0}, b, SW_UNPACK | SW_UNPCK_8_TO_32, 0, 1);
      const uchar256 b0 = (uchar256)bl_rep4_bytes(b_raw, op);
      const uchar256 a0 = v_u8_ld_tnsr_b((int5){r * 4, 0, 0, 0, 0}, a);
      v_u8_st_tnsr((int5){r * 4, 0, 0, 0, 0}, out, apply_byte_op(a0, b0, op));
    }
    for (; r < r_end; ++r) {
      const unsigned char bv = s_u8_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, b));
      const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){r * 4, 0, 0, 0, 0}, a, 3, 0);
      v_u8_st_tnsr_partial((int5){r * 4, 0, 0, 0, 0}, out, apply_byte_op(a0, (uchar256)bv, op), 3, 0);
    }
    return;
  }

  // Fast 256B-coalesced packed path for cols == 16 (32 rows = 512 bytes per iter!).
  if (cols == 16) {
    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uchar256 m_lo = (uchar256)((128u + (l8 >> 1u)) * 0x01010101u);
    const uchar256 m_hi = (uchar256)((128u + 4u + (l8 >> 1u)) * 0x01010101u);
    #pragma clang loop unroll(disable)
    for (; r + 32 <= r_end; r += 32) {
      const uint64 b_raw = (uint64)v_u8_ld_tnsr_b((int5){r, 0, 0, 0, 0}, b, SW_UNPACK | SW_UNPCK_8_TO_32, 0, 1);
      const uint64 b_rep4 = bl_rep4_bytes(b_raw, op);
      const uint64 b_dup2 = bl_dup2_lo32(b_rep4, m_lo, m_hi);
      const uint64 b_dup2_hi = (uint64)v_f32_mov_dual_group_all_b(
          (float64)b_dup2, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
      const uchar256 b0 = (uchar256)bl_dup2_lo32(b_dup2, m_lo, m_hi);
      const uchar256 b1 = (uchar256)bl_dup2_lo32(b_dup2_hi, m_lo, m_hi);
      const uchar256 a0 = v_u8_ld_tnsr_b((int5){r * 16,       0, 0, 0, 0}, a);
      const uchar256 a1 = v_u8_ld_tnsr_b((int5){r * 16 + 256, 0, 0, 0, 0}, a);
      v_u8_st_tnsr((int5){r * 16,       0, 0, 0, 0}, out, apply_byte_op(a0, b0, op));
      v_u8_st_tnsr((int5){r * 16 + 256, 0, 0, 0, 0}, out, apply_byte_op(a1, b1, op));
    }
    for (; r < r_end; ++r) {
      const unsigned char bv = s_u8_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, b));
      const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){r * 16, 0, 0, 0, 0}, a, 15, 0);
      v_u8_st_tnsr_partial((int5){r * 16, 0, 0, 0, 0}, out, apply_byte_op(a0, (uchar256)bv, op), 15, 0);
    }
    return;
  }

  // General row-broadcast path for arbitrary cols (256B vectors along cols!).
  for (; r < r_end; ++r) {
    const uchar256 bv = (uchar256)s_u8_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, b));
    const int row_base = r * cols;
    int c = 0;
    #pragma clang loop unroll(disable)
    for (; c + 256 <= cols; c += 256) {
      const uchar256 a0 = v_u8_ld_tnsr_b((int5){row_base + c, 0, 0, 0, 0}, a);
      v_u8_st_tnsr((int5){row_base + c, 0, 0, 0, 0}, out, apply_byte_op(a0, bv, op));
    }
    if (c < cols) {
      const char cnt = (char)(cols - c - 1);
      const uchar256 a0 = v_u8_ld_tnsr_partial_b((int5){row_base + c, 0, 0, 0, 0}, a, cnt, 0);
      v_u8_st_tnsr_partial((int5){row_base + c, 0, 0, 0, 0}, out, apply_byte_op(a0, bv, op), cnt, 0);
    }
  }
}

#undef BL_ALL_DG
#endif
