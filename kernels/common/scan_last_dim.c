// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD associative prefix scan along the last dimension.
// Supports:
//   SCAN_DTYPE == 0 : FP32  (64-lane SIMD)
//   SCAN_DTYPE == 1 : BF16  (128-lane BF16 -> 2x64-lane FP32 SIMD, FP32 block totals)
//   SCAN_DTYPE == 2 : INT32 (64-lane SIMD)
//   SCAN_DTYPE == 3 : INT64 (64-lane deinterleaved lo/hi SIMD, exact 64-bit arithmetic)
//   SCAN_DTYPE == 4 : UINT8 (256B/4x64-lane u8 <-> u32 SIMD; exact bool prefix-AND for Prod)
//
// op codes:
//   0 = Sum  (identity 0)
//   1 = Prod (identity 1)
//   2 = Max  (identity -Inf / INT_MIN / 0 for u8; IEEE NaN-propagating for float)
//
// phase codes (zero host loops / zero host sync; SRAM-resident 256B-spaced blk_buf):
//   0 = single-pass full row scan [0, cols) -> out
//   1 = multi-block phase 1: compute block totals [blk*blk_cols ..) -> blk_buf[0, blk, r]
//   2 = multi-block phase 2: exclusive scan over blk_buf[0, 0..num_blocks-1, r] in-place
//   3 = multi-block phase 3: scan [blk*blk_cols ..) with carry = blk_buf[0, blk, r] -> out

#ifndef SCAN_DTYPE
#define SCAN_DTYPE 0
#endif

#define SC_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 sc_swap_g01(float64 v) {
  return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SC_ALL_DG, 0);
}

static inline float64 sc_shuf8_all(float64 v, uchar256 mask) {
  const float64 sw = sc_swap_g01(v);
  const float64 g0 = v_f32_shuffle_b(v, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, g0);
}

// Broadcast each 16-lane dual-group's lane 15 across all 16 lanes of that dual-group.
static inline float64 sc_bcast_dg_last(float64 v, uchar256 m_bcast7) {
  const float64 sw = sc_swap_g01(v);
  const float64 t = v_f32_shuffle_b(sw, m_bcast7, 0, 0);
  return v_f32_mov_group_b(t, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, t);
}

// Broadcast lane 63 across all 64 lanes.
static inline float64 sc_bcast_lane63(float64 v, uchar256 m_bcast7) {
  const float64 dg_last = sc_bcast_dg_last(v, m_bcast7);
  return v_f32_mov_dual_group_all_b(dg_last, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

// Shift 64-lane vector right by 1 lane, inserting carry_in (replicated) into lane 0.
static inline float64 sc_shift_right1(float64 v, float64 carry_in,
                                      uint64 lid, uchar256 m_sh1, uchar256 m_bcast7) {
  const uint64 l16 = lid & 15u;
  const float64 sh = sc_shuf8_all(v, m_sh1);
  // Lane 8 of each DG receives lane 7 of that DG's G0.
  const float64 g0_7 = v_f32_shuffle_b(v, m_bcast7, 0, 0);
  const float64 g0_in_g1 = v_f32_mov_group_b(g0_7, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, 0);
  const float64 with_g1 = v_f32_sel_eq_u32_b(l16, 8u, g0_in_g1, sh);
  // Lane 0 of DG1/DG2/DG3 receives lane 15 of DG0/DG1/DG2; lane 0 of DG0 receives carry_in.
  const float64 dg_last = sc_bcast_dg_last(v, m_bcast7);
  const float64 prev_dg = v_f32_mov_dual_group_all_b(
      dg_last, 0xffffffff, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), carry_in);
  return v_f32_sel_eq_u32_b(l16, 0u, prev_dg, with_g1);
}

#if SCAN_DTYPE == 0 || SCAN_DTYPE == 1

static inline float sc_f32_id_scalar(int op) {
  if (op == 1) return 1.0f;
  if (op == 2) return -1.0f / 0.0f;
  return 0.0f;
}

static inline float64 sc_f32_combine(float64 a, float64 b, int op) {
  if (op == 0) return a + b;
  if (op == 1) return a * b;
  const float64 m = v_f32_max_b(a, b);
  const uint64 a_nan = v_u32_sel_grt_u32_b(((uint64)a) & 0x7FFFFFFFu, 0x7F800000u, (uint64)1u, (uint64)0u);
  const uint64 b_nan = v_u32_sel_grt_u32_b(((uint64)b) & 0x7FFFFFFFu, 0x7F800000u, (uint64)1u, (uint64)0u);
  return (float64)v_u32_sel_eq_u32_b(a_nan | b_nan, 0u, (uint64)m, (uint64)0x7FC00000u);
}

static inline float64 sc_f32_scan64(float64 v, int op, uint64 lid, uint64 l8, uint64 l16,
                                    uchar256 m_sh1, uchar256 m_sh2, uchar256 m_sh4,
                                    uchar256 m_bcast7) {
  float64 s = sc_shuf8_all(v, m_sh1);
  v = v_f32_sel_geq_u32_b(l8, 1u, sc_f32_combine(v, s, op), v);
  s = sc_shuf8_all(v, m_sh2);
  v = v_f32_sel_geq_u32_b(l8, 2u, sc_f32_combine(v, s, op), v);
  s = sc_shuf8_all(v, m_sh4);
  v = v_f32_sel_geq_u32_b(l8, 4u, sc_f32_combine(v, s, op), v);

  const float64 g0_7 = v_f32_shuffle_b(v, m_bcast7, 0, 0);
  const float64 g0_in_g1 = v_f32_mov_group_b(g0_7, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, 0);
  v = v_f32_sel_geq_u32_b(l16, 8u, sc_f32_combine(v, g0_in_g1, op), v);

  const float64 dg_last = sc_bcast_dg_last(v, m_bcast7);
  const float64 from_0_2 = v_f32_mov_dual_group_all_b(
      dg_last, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), 0);
  v = v_f32_sel_eq_u32_b(lid & 16u, 16u, sc_f32_combine(v, from_0_2, op), v);

  const float64 dg_last2 = sc_bcast_dg_last(v, m_bcast7);
  const float64 from_1 = v_f32_mov_dual_group_all_b(
      dg_last2, 0xffffffff, 1, 1, 1, 1, MkWrA(0, 0, 3, 3), 0);
  v = v_f32_sel_geq_u32_b(lid, 32u, sc_f32_combine(v, from_1, op), v);
  return v;
}

void main(tensor in, tensor out, tensor blk_buf,
          int op, int exclusive, int phase,
          int cols, int rows, int blk_cols, int num_blocks) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uint64 l16 = lid & 15u;
  const uchar256 m_sh1 = (uchar256)((128u + ((l8 - 1u) & 7u)) * 0x01010101u);
  const uchar256 m_sh2 = (uchar256)((128u + ((l8 - 2u) & 7u)) * 0x01010101u);
  const uchar256 m_sh4 = (uchar256)((128u + ((l8 - 4u) & 7u)) * 0x01010101u);
  const uchar256 m_bcast7 = (uchar256)((128u + 7u) * 0x01010101u);
  const float id_s = sc_f32_id_scalar(op);
  const float64 id_v = (float64)id_s;

  const int r_end = s_i32_min(end[1], rows);
  if (phase == 2) {
    // Exclusive scan over num_blocks 256B-spaced scalar slots in SRAM per row.
    for (int r = beg[1]; r < r_end; ++r) {
      float64 carry = id_v;
      #pragma clang loop unroll(disable)
      for (int b = 0; b < num_blocks; ++b) {
        const float64 val = v_f32_ld_tnsr_b((int5){0, b, r, 0, 0}, blk_buf);
        v_f32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, carry);
        carry = sc_f32_combine(carry, val, op);
      }
    }
    return;
  }

  const int b_beg = (phase == 0) ? 0 : beg[0];
  const int b_end = (phase == 0) ? 1 : s_i32_min(end[0], num_blocks);

  for (int r = beg[1]; r < r_end; ++r) {
    for (int b = b_beg; b < b_end; ++b) {
      const int c_beg = (phase == 0) ? 0 : (b * blk_cols);
      const int c_end = (phase == 0) ? cols : s_i32_min(cols, c_beg + blk_cols);
      if (c_beg >= c_end) {
        if (phase == 1) v_f32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, id_v);
        continue;
      }

      float64 carry = id_v;
      if (phase == 3) {
        carry = v_f32_ld_tnsr_b((int5){0, b, r, 0, 0}, blk_buf);
      }

#if SCAN_DTYPE == 0
      #pragma clang loop unroll(disable)
      for (int c = c_beg; c < c_end; c += 64) {
        float64 x = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, in);
        const int rem = c_end - c;
        if (rem < 64) {
          x = v_f32_sel_less_u32_b(lid, (unsigned int)rem, x, id_v);
        }
        const float64 loc = sc_f32_scan64(x, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const float64 incl = sc_f32_combine(carry, loc, op);
        if (phase != 1) {
          const float64 res = (exclusive != 0)
                                  ? sc_shift_right1(incl, carry, lid, m_sh1, m_bcast7)
                                  : incl;
          v_f32_st_tnsr((int5){c, r, 0, 0, 0}, out, res);
        }
        carry = sc_bcast_lane63(incl, m_bcast7);
      }
#else
      // BF16: 128 elements (256B) per load/store, scanned in FP32 for full precision.
      #pragma clang loop unroll(disable)
      for (int c = c_beg; c < c_end; c += 128) {
        const bfloat128 raw = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in);
        const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
        const int rem = c_end - c;
        float64 x0 = xf.v1;
        float64 x1 = xf.v2;
        if (rem < 64) {
          x0 = v_f32_sel_less_u32_b(lid, (unsigned int)rem, x0, id_v);
          x1 = id_v;
        } else if (rem < 128) {
          x1 = v_f32_sel_less_u32_b(lid, (unsigned int)(rem - 64), x1, id_v);
        }
        const float64 loc0 = sc_f32_scan64(x0, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const float64 incl0 = sc_f32_combine(carry, loc0, op);
        const float64 mid_carry = sc_bcast_lane63(incl0, m_bcast7);
        const float64 loc1 = sc_f32_scan64(x1, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const float64 incl1 = sc_f32_combine(mid_carry, loc1, op);
        if (phase != 1) {
          const float64 o0 = (exclusive != 0)
                                 ? sc_shift_right1(incl0, carry, lid, m_sh1, m_bcast7)
                                 : incl0;
          const float64 o1 = (exclusive != 0)
                                 ? sc_shift_right1(incl1, mid_carry, lid, m_sh1, m_bcast7)
                                 : incl1;
          v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE));
        }
        carry = sc_bcast_lane63(incl1, m_bcast7);
      }
#endif
      if (phase == 1) {
        v_f32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, carry);
      }
    }
  }
}

#elif SCAN_DTYPE == 2 || SCAN_DTYPE == 4

static inline int sc_i32_id_scalar(int op) {
  if (op == 1) return 1;
#if SCAN_DTYPE == 4
  if (op == 2) return 0;
#else
  if (op == 2) return (int)0x80000000u;
#endif
  return 0;
}

static inline int64 sc_i32_combine(int64 a, int64 b, int op) {
  if (op == 0) return a + b;
  if (op == 1) return a * b;
#if SCAN_DTYPE == 4
  return (int64)v_u32_max_b((uint64)a, (uint64)b);
#else
  return v_i32_max_b(a, b);
#endif
}

static inline int64 sc_i32_scan64(int64 v, int op, uint64 lid, uint64 l8, uint64 l16,
                                  uchar256 m_sh1, uchar256 m_sh2, uchar256 m_sh4,
                                  uchar256 m_bcast7) {
  int64 s = (int64)sc_shuf8_all((float64)v, m_sh1);
  v = v_i32_sel_geq_u32_b(l8, 1u, sc_i32_combine(v, s, op), v);
  s = (int64)sc_shuf8_all((float64)v, m_sh2);
  v = v_i32_sel_geq_u32_b(l8, 2u, sc_i32_combine(v, s, op), v);
  s = (int64)sc_shuf8_all((float64)v, m_sh4);
  v = v_i32_sel_geq_u32_b(l8, 4u, sc_i32_combine(v, s, op), v);

  const float64 g0_7 = v_f32_shuffle_b((float64)v, m_bcast7, 0, 0);
  const int64 g0_in_g1 = (int64)v_f32_mov_group_b(g0_7, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, 0);
  v = v_i32_sel_geq_u32_b(l16, 8u, sc_i32_combine(v, g0_in_g1, op), v);

  const float64 dg_last = sc_bcast_dg_last((float64)v, m_bcast7);
  const int64 from_0_2 = (int64)v_f32_mov_dual_group_all_b(
      dg_last, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), 0);
  v = v_i32_sel_eq_u32_b(lid & 16u, 16u, sc_i32_combine(v, from_0_2, op), v);

  const float64 dg_last2 = sc_bcast_dg_last((float64)v, m_bcast7);
  const int64 from_1 = (int64)v_f32_mov_dual_group_all_b(
      dg_last2, 0xffffffff, 1, 1, 1, 1, MkWrA(0, 0, 3, 3), 0);
  v = v_i32_sel_geq_u32_b(lid, 32u, sc_i32_combine(v, from_1, op), v);
  return v;
}

void main(tensor in, tensor out, tensor blk_buf,
          int op, int exclusive, int phase,
          int cols, int rows, int blk_cols, int num_blocks) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uint64 l16 = lid & 15u;
  const uchar256 m_sh1 = (uchar256)((128u + ((l8 - 1u) & 7u)) * 0x01010101u);
  const uchar256 m_sh2 = (uchar256)((128u + ((l8 - 2u) & 7u)) * 0x01010101u);
  const uchar256 m_sh4 = (uchar256)((128u + ((l8 - 4u) & 7u)) * 0x01010101u);
  const uchar256 m_bcast7 = (uchar256)((128u + 7u) * 0x01010101u);
  const int id_s = sc_i32_id_scalar(op);
  const int64 id_v = (int64)id_s;

  const int r_end = s_i32_min(end[1], rows);
  if (phase == 2) {
    for (int r = beg[1]; r < r_end; ++r) {
      int64 carry = id_v;
      #pragma clang loop unroll(disable)
      for (int b = 0; b < num_blocks; ++b) {
        const int64 val = v_i32_ld_tnsr_b((int5){0, b, r, 0, 0}, blk_buf);
        v_i32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, carry);
        carry = sc_i32_combine(carry, val, op);
#if SCAN_DTYPE == 4
        carry = carry & 0xFF;
#endif
      }
    }
    return;
  }

  const int b_beg = (phase == 0) ? 0 : beg[0];
  const int b_end = (phase == 0) ? 1 : s_i32_min(end[0], num_blocks);

  for (int r = beg[1]; r < r_end; ++r) {
    for (int b = b_beg; b < b_end; ++b) {
      const int c_beg = (phase == 0) ? 0 : (b * blk_cols);
      const int c_end = (phase == 0) ? cols : s_i32_min(cols, c_beg + blk_cols);
      if (c_beg >= c_end) {
        if (phase == 1) v_i32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, id_v);
        continue;
      }

      int64 carry = id_v;
      if (phase == 3) {
        carry = v_i32_ld_tnsr_b((int5){0, b, r, 0, 0}, blk_buf);
      }

#if SCAN_DTYPE == 2
      #pragma clang loop unroll(disable)
      for (int c = c_beg; c < c_end; c += 64) {
        int64 x = v_i32_ld_tnsr_b((int5){c, r, 0, 0, 0}, in);
        const int rem = c_end - c;
        if (rem < 64) {
          x = v_i32_sel_less_u32_b(lid, (unsigned int)rem, x, id_v);
        }
        const int64 loc = sc_i32_scan64(x, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const int64 incl = sc_i32_combine(carry, loc, op);
        if (phase != 1) {
          const int64 res = (exclusive != 0)
                                ? (int64)sc_shift_right1((float64)incl, (float64)carry, lid, m_sh1, m_bcast7)
                                : incl;
          v_i32_st_tnsr((int5){c, r, 0, 0, 0}, out, res);
        }
        carry = (int64)sc_bcast_lane63((float64)incl, m_bcast7);
      }
#else
      // UINT8: 256 elements (256B) per load/store, 4 x 64-lane u32 scans.
      #pragma clang loop unroll(disable)
      for (int c = c_beg; c < c_end; c += 256) {
        const uchar256 raw = v_u8_ld_tnsr_b((int5){c, r, 0, 0, 0}, in);
        const uint256 xu = convert_uchar256_to_uint256(raw, SW_LINEAR);
        const int rem = c_end - c;
        int64 x0 = (int64)xu.v1;
        int64 x1 = (int64)xu.v2;
        int64 x2 = (int64)xu.v3;
        int64 x3 = (int64)xu.v4;
        if (rem < 256) {
          const int r0 = s_i32_max(0, s_i32_min(64, rem));
          const int r1 = s_i32_max(0, s_i32_min(64, rem - 64));
          const int r2 = s_i32_max(0, s_i32_min(64, rem - 128));
          const int r3 = s_i32_max(0, s_i32_min(64, rem - 192));
          x0 = v_i32_sel_less_u32_b(lid, (unsigned int)r0, x0, id_v);
          x1 = v_i32_sel_less_u32_b(lid, (unsigned int)r1, x1, id_v);
          x2 = v_i32_sel_less_u32_b(lid, (unsigned int)r2, x2, id_v);
          x3 = v_i32_sel_less_u32_b(lid, (unsigned int)r3, x3, id_v);
        }
        const int64 l0 = sc_i32_scan64(x0, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const int64 i0 = sc_i32_combine(carry, l0, op) & 0xFF;
        const int64 c1 = (int64)sc_bcast_lane63((float64)i0, m_bcast7);
        const int64 l1 = sc_i32_scan64(x1, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const int64 i1 = sc_i32_combine(c1, l1, op) & 0xFF;
        const int64 c2 = (int64)sc_bcast_lane63((float64)i1, m_bcast7);
        const int64 l2 = sc_i32_scan64(x2, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const int64 i2 = sc_i32_combine(c2, l2, op) & 0xFF;
        const int64 c3 = (int64)sc_bcast_lane63((float64)i2, m_bcast7);
        const int64 l3 = sc_i32_scan64(x3, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const int64 i3 = sc_i32_combine(c3, l3, op) & 0xFF;
        if (phase != 1) {
          const int64 o0 = (exclusive != 0)
                               ? (int64)sc_shift_right1((float64)i0, (float64)carry, lid, m_sh1, m_bcast7)
                               : i0;
          const int64 o1 = (exclusive != 0)
                               ? (int64)sc_shift_right1((float64)i1, (float64)c1, lid, m_sh1, m_bcast7)
                               : i1;
          const int64 o2 = (exclusive != 0)
                               ? (int64)sc_shift_right1((float64)i2, (float64)c2, lid, m_sh1, m_bcast7)
                               : i2;
          const int64 o3 = (exclusive != 0)
                               ? (int64)sc_shift_right1((float64)i3, (float64)c3, lid, m_sh1, m_bcast7)
                               : i3;
          const uint256 ou = {(uint64)o0, (uint64)o1, (uint64)o2, (uint64)o3};
          v_u8_st_tnsr((int5){c, r, 0, 0, 0}, out, convert_uint256_to_uchar256(ou, SW_LINEAR));
        }
        carry = (int64)sc_bcast_lane63((float64)i3, m_bcast7);
      }
#endif
      if (phase == 1) {
        v_i32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, carry);
      }
    }
  }
}

#elif SCAN_DTYPE == 3

// Exact 64-lane INT64 SIMD scan (deinterleaved lo/hi uint64 pairs).
// Tensors `in` and `out` are 2D {2 * cols, rows} INT32 (little-endian int64).
// `blk_buf` is 3D {64, num_blocks, rows} INT32 (256B-spaced; lane 0 = lo, lane 1 = hi).

static inline float64 sc_i64_extract_half(float64 x, uchar256 mask, uint64 lanes) {
  const float64 lo = v_f32_shuffle_b(x, mask, 0, 0);
  const float64 hi = v_f32_shuffle_b(sc_swap_g01(x), mask, 0, 0);
  return v_f32_sel_eq_u32_b(lanes & 4u, 0u, lo, hi);
}

static inline uint64 sc_i64_deinterleave(float64 raw0, float64 raw1,
                                         uchar256 mask, uint64 lanes) {
  const float64 a = sc_i64_extract_half(raw0, mask, lanes);
  const float64 b = sc_i64_extract_half(raw1, mask, lanes);
  float64 v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
  v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), v);
  return (uint64)v;
}

static inline uint64 sc_i64_interleave_half(float64 lo_pairs, float64 hi_pairs,
                                            uchar256 dup, uint64 lanes) {
  const float64 src_lo = v_f32_sel_eq_u32_b(lanes & 16u, 0u, lo_pairs, sc_swap_g01(lo_pairs));
  const float64 src_hi = v_f32_sel_eq_u32_b(lanes & 16u, 0u, hi_pairs, sc_swap_g01(hi_pairs));
  const uint64 lv = (uint64)v_f32_shuffle_b(src_lo, dup, 0, 0);
  const uint64 hv = (uint64)v_f32_shuffle_b(src_hi, dup, 0, 0);
  return v_u32_sel_eq_u32_b(lanes & 1u, 0u, lv, hv);
}

static inline uint128 sc_i64_combine(uint64 alo, uint64 ahi,
                                     uint64 blo, uint64 bhi, int op) {
  uint128 r;
  if (op == 0) {
    const uint64 olo = alo + blo;
    const uint64 cy = v_u32_sel_less_u32_b(olo, alo, (uint64)1u, (uint64)0u);
    r.v1 = olo;
    r.v2 = ahi + bhi + cy;
    return r;
  }
  if (op == 1) {
    const uint64 a0 = alo & 0xFFFFu;
    const uint64 a1 = alo >> 16u;
    const uint64 b0 = blo & 0xFFFFu;
    const uint64 b1 = blo >> 16u;
    const uint64 p00 = a0 * b0;
    const uint64 p01 = a0 * b1;
    const uint64 p10 = a1 * b0;
    const uint64 p11 = a1 * b1;
    const uint64 mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    r.v1 = (p00 & 0xFFFFu) | (mid << 16u);
    r.v2 = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u) + (alo * bhi) + (ahi * blo);
    return r;
  }
  // Max (signed 64-bit)
  const uint64 hi_lt = v_u32_sel_less_i32_b((int64)ahi, (int64)bhi, (uint64)1u, (uint64)0u);
  const uint64 hi_eq = v_u32_sel_eq_u32_b(ahi, bhi, (uint64)1u, (uint64)0u);
  const uint64 lo_lt = v_u32_sel_less_u32_b(alo, blo, (uint64)1u, (uint64)0u);
  const uint64 a_lt_b = hi_lt | (hi_eq & lo_lt);
  r.v1 = v_u32_sel_eq_u32_b(a_lt_b, 1u, blo, alo);
  r.v2 = v_u32_sel_eq_u32_b(a_lt_b, 1u, bhi, ahi);
  return r;
}

static inline uint128 sc_i64_scan64(uint64 vlo, uint64 vhi, int op,
                                    uint64 lid, uint64 l8, uint64 l16,
                                    uchar256 m_sh1, uchar256 m_sh2, uchar256 m_sh4,
                                    uchar256 m_bcast7) {
  uint64 slo = (uint64)sc_shuf8_all((float64)vlo, m_sh1);
  uint64 shi = (uint64)sc_shuf8_all((float64)vhi, m_sh1);
  uint128 c = sc_i64_combine(vlo, vhi, slo, shi, op);
  vlo = v_u32_sel_geq_u32_b(l8, 1u, c.v1, vlo);
  vhi = v_u32_sel_geq_u32_b(l8, 1u, c.v2, vhi);

  slo = (uint64)sc_shuf8_all((float64)vlo, m_sh2);
  shi = (uint64)sc_shuf8_all((float64)vhi, m_sh2);
  c = sc_i64_combine(vlo, vhi, slo, shi, op);
  vlo = v_u32_sel_geq_u32_b(l8, 2u, c.v1, vlo);
  vhi = v_u32_sel_geq_u32_b(l8, 2u, c.v2, vhi);

  slo = (uint64)sc_shuf8_all((float64)vlo, m_sh4);
  shi = (uint64)sc_shuf8_all((float64)vhi, m_sh4);
  c = sc_i64_combine(vlo, vhi, slo, shi, op);
  vlo = v_u32_sel_geq_u32_b(l8, 4u, c.v1, vlo);
  vhi = v_u32_sel_geq_u32_b(l8, 4u, c.v2, vhi);

  const float64 g0_lo7 = v_f32_shuffle_b((float64)vlo, m_bcast7, 0, 0);
  const float64 g0_hi7 = v_f32_shuffle_b((float64)vhi, m_bcast7, 0, 0);
  slo = (uint64)v_f32_mov_group_b(g0_lo7, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, 0);
  shi = (uint64)v_f32_mov_group_b(g0_hi7, 0xffffffff, SW_GROUP1_EN | SC_ALL_DG, 0);
  c = sc_i64_combine(vlo, vhi, slo, shi, op);
  vlo = v_u32_sel_geq_u32_b(l16, 8u, c.v1, vlo);
  vhi = v_u32_sel_geq_u32_b(l16, 8u, c.v2, vhi);

  const float64 dgl_lo = sc_bcast_dg_last((float64)vlo, m_bcast7);
  const float64 dgl_hi = sc_bcast_dg_last((float64)vhi, m_bcast7);
  slo = (uint64)v_f32_mov_dual_group_all_b(dgl_lo, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), 0);
  shi = (uint64)v_f32_mov_dual_group_all_b(dgl_hi, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), 0);
  c = sc_i64_combine(vlo, vhi, slo, shi, op);
  vlo = v_u32_sel_eq_u32_b(lid & 16u, 16u, c.v1, vlo);
  vhi = v_u32_sel_eq_u32_b(lid & 16u, 16u, c.v2, vhi);

  const float64 dgl_lo2 = sc_bcast_dg_last((float64)vlo, m_bcast7);
  const float64 dgl_hi2 = sc_bcast_dg_last((float64)vhi, m_bcast7);
  slo = (uint64)v_f32_mov_dual_group_all_b(dgl_lo2, 0xffffffff, 1, 1, 1, 1, MkWrA(0, 0, 3, 3), 0);
  shi = (uint64)v_f32_mov_dual_group_all_b(dgl_hi2, 0xffffffff, 1, 1, 1, 1, MkWrA(0, 0, 3, 3), 0);
  c = sc_i64_combine(vlo, vhi, slo, shi, op);
  vlo = v_u32_sel_geq_u32_b(lid, 32u, c.v1, vlo);
  vhi = v_u32_sel_geq_u32_b(lid, 32u, c.v2, vhi);

  uint128 out = {vlo, vhi};
  return out;
}

void main(tensor in, tensor out, tensor blk_buf,
          int op, int exclusive, int phase,
          int cols, int rows, int blk_cols, int num_blocks) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uint64 l16 = lid & 15u;
  const uchar256 m_sh1 = (uchar256)((128u + ((l8 - 1u) & 7u)) * 0x01010101u);
  const uchar256 m_sh2 = (uchar256)((128u + ((l8 - 2u) & 7u)) * 0x01010101u);
  const uchar256 m_sh4 = (uchar256)((128u + ((l8 - 4u) & 7u)) * 0x01010101u);
  const uchar256 m_bcast7 = (uchar256)((128u + 7u) * 0x01010101u);
  const uchar256 even_m = (uchar256)((128u + ((lid & 3u) << 1u)) * 0x01010101u);
  const uchar256 odd_m  = (uchar256)((128u + (((lid & 3u) << 1u) | 1u)) * 0x01010101u);
  const uchar256 dup_m  = (uchar256)((128u + ((lid & 15u) >> 1u)) * 0x01010101u);

  const uint64 id_lo = (op == 1) ? (uint64)1u : (uint64)0u;
  const uint64 id_hi = (op == 2) ? (uint64)0x80000000u : (uint64)0u;

  const int r_end = s_i32_min(end[1], rows);
  if (phase == 2) {
    for (int r = beg[1]; r < r_end; ++r) {
      uint64 clo = id_lo;
      uint64 chi = id_hi;
      #pragma clang loop unroll(disable)
      for (int b = 0; b < num_blocks; ++b) {
        const unsigned int v_lo_s = (unsigned int)s_i32_ld_g(gen_addr((int5){0, b, r, 0, 0}, blk_buf));
        const unsigned int v_hi_s = (unsigned int)s_i32_ld_g(gen_addr((int5){1, b, r, 0, 0}, blk_buf));
        const uint64 pair = v_u32_sel_eq_u32_b(lid & 1u, 0u, clo, chi);
        v_u32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, pair);
        const uint128 nxt = sc_i64_combine(clo, chi, (uint64)v_lo_s, (uint64)v_hi_s, op);
        clo = nxt.v1;
        chi = nxt.v2;
      }
    }
    return;
  }

  const int b_beg = (phase == 0) ? 0 : beg[0];
  const int b_end = (phase == 0) ? 1 : s_i32_min(end[0], num_blocks);

  for (int r = beg[1]; r < r_end; ++r) {
    for (int b = b_beg; b < b_end; ++b) {
      const int c_beg = (phase == 0) ? 0 : (b * blk_cols);
      const int c_end = (phase == 0) ? cols : s_i32_min(cols, c_beg + blk_cols);
      if (c_beg >= c_end) {
        if (phase == 1) {
          const uint64 pair = v_u32_sel_eq_u32_b(lid & 1u, 0u, id_lo, id_hi);
          v_u32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, pair);
        }
        continue;
      }

      uint64 clo = id_lo;
      uint64 chi = id_hi;
      if (phase == 3) {
        clo = (uint64)(unsigned int)s_i32_ld_g(gen_addr((int5){0, b, r, 0, 0}, blk_buf));
        chi = (uint64)(unsigned int)s_i32_ld_g(gen_addr((int5){1, b, r, 0, 0}, blk_buf));
      }

      #pragma clang loop unroll(disable)
      for (int c = c_beg; c < c_end; c += 64) {
        const int w0 = c << 1;
        const int5 p0 = {w0, r, 0, 0, 0};
        const int5 p1 = {w0 + 64, r, 0, 0, 0};
        const float64 ra0 = (float64)v_u32_ld_tnsr_b(p0, in);
        const float64 ra1 = (float64)v_u32_ld_tnsr_b(p1, in);
        uint64 xlo = sc_i64_deinterleave(ra0, ra1, even_m, lid);
        uint64 xhi = sc_i64_deinterleave(ra0, ra1, odd_m, lid);
        const int rem = c_end - c;
        if (rem < 64) {
          xlo = v_u32_sel_less_u32_b(lid, (unsigned int)rem, xlo, id_lo);
          xhi = v_u32_sel_less_u32_b(lid, (unsigned int)rem, xhi, id_hi);
        }
        const uint128 loc = sc_i64_scan64(xlo, xhi, op, lid, l8, l16, m_sh1, m_sh2, m_sh4, m_bcast7);
        const uint128 incl = sc_i64_combine(clo, chi, loc.v1, loc.v2, op);
        if (phase != 1) {
          const uint64 rlo = (exclusive != 0)
                                 ? (uint64)sc_shift_right1((float64)incl.v1, (float64)clo, lid, m_sh1, m_bcast7)
                                 : incl.v1;
          const uint64 rhi = (exclusive != 0)
                                 ? (uint64)sc_shift_right1((float64)incl.v2, (float64)chi, lid, m_sh1, m_bcast7)
                                 : incl.v2;
          const float64 flo = (float64)rlo;
          const float64 fhi = (float64)rhi;
          const float64 lo_h0 = v_f32_mov_dual_group_all_b(flo, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
          const float64 hi_h0 = v_f32_mov_dual_group_all_b(fhi, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
          v_u32_st_tnsr(p0, out, sc_i64_interleave_half(lo_h0, hi_h0, dup_m, lid));
          if (rem > 32) {
            const float64 lo_h1 = v_f32_mov_dual_group_all_b(flo, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
            const float64 hi_h1 = v_f32_mov_dual_group_all_b(fhi, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
            v_u32_st_tnsr(p1, out, sc_i64_interleave_half(lo_h1, hi_h1, dup_m, lid));
          }
        }
        clo = (uint64)sc_bcast_lane63((float64)incl.v1, m_bcast7);
        chi = (uint64)sc_bcast_lane63((float64)incl.v2, m_bcast7);
      }
      if (phase == 1) {
        const uint64 pair = v_u32_sel_eq_u32_b(lid & 1u, 0u, clo, chi);
        v_u32_st_tnsr((int5){0, b, r, 0, 0}, blk_buf, pair);
      }
    }
  }
}

#endif
#undef SC_ALL_DG
