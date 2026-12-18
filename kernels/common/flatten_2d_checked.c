// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD fused 2D checked index flatten for Gaudi2 TPC.
// Wraps negative indices in [-size_d, -1] -> [0, size_d - 1] with exact 32/64-bit
// bounds checks (never truncating high 32-bit OOB words), then computes:
//   out[r, c] = (valid0 && valid1) ? (w0 * size1 + w1) : -1   (INT32).
// Supports 2D broadcast modes for each index operand without host-side expand/clone:
//   mode == 0 : full 2D {cols, rows}
//   mode == 1 : column-broadcast {1, rows} (scalar per row r)
//   mode == 2 : row-broadcast {cols, 1}    (shared across all rows)
//   mode == 3 : scalar {1, 1}
// Compile-time macros:
//   I0_WIDE (0=INT32, 1=INT64), I1_WIDE (0=INT32, 1=INT64).
// Index space: {ceil(cols / 64), rows, 1, 1, 1}.

#ifndef I0_WIDE
#define I0_WIDE 0
#endif
#ifndef I1_WIDE
#define I1_WIDE 0
#endif

#define F2D_ALL_DG \
  (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 f2d_swap_groups(float64 x) {
  return v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | F2D_ALL_DG, 0);
}

static inline float64 f2d_extract_half(float64 x, uchar256 mask, uint64 lanes) {
  const float64 lo = v_f32_shuffle_b(x, mask, 0, 0);
  const float64 hi = v_f32_shuffle_b(f2d_swap_groups(x), mask, 0, 0);
  return v_f32_sel_eq_u32_b(lanes & 4u, 0u, lo, hi);
}

static inline uint64 f2d_deinterleave_64(float64 raw0, float64 raw1,
                                         uchar256 mask, uint64 lanes) {
  const float64 a = f2d_extract_half(raw0, mask, lanes);
  const float64 b = f2d_extract_half(raw1, mask, lanes);
  float64 v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
  v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), v);
  return (uint64)v;
}

// Wrap negative signed 32-bit index and check [0, size). Returns wrapped value in .v1,
// valid mask (1 = in bounds, 0 = OOB) in .v2.
static inline uint128 f2d_wrap_check_i32(int64 x, int size) {
  const uint64 u_size = (uint64)(unsigned int)size;
  const int64 wrapped = v_i32_sel_less_i32_b(x, 0, x + size, x);
  const uint64 valid = v_u32_sel_less_u32_b((uint64)wrapped, u_size, (uint64)1u, (uint64)0u);
  return (uint128){(uint64)wrapped, valid};
}

// Exact 64-bit signed wrap + bounds check against 32-bit non-negative size (never truncates hi).
static inline uint128 f2d_wrap_check_i64(uint64 lo, uint64 hi, int size) {
  const uint64 u_size = (uint64)(unsigned int)size;
  const uint64 is_neg = v_u32_sel_less_i32_b((int64)hi, 0, (uint64)1u, (uint64)0u);
  const uint64 add_lo = lo + u_size;
  const uint64 carry = v_u32_sel_less_u32_b(add_lo, lo, (uint64)1u, (uint64)0u);
  const uint64 wlo = v_u32_sel_eq_u32_b(is_neg, 1u, add_lo, lo);
  const uint64 whi = v_u32_sel_eq_u32_b(is_neg, 1u, hi + carry, hi);
  const uint64 hi_ok = v_u32_sel_eq_u32_b(whi, 0u, (uint64)1u, (uint64)0u);
  const uint64 lo_ok = v_u32_sel_less_u32_b(wlo, u_size, (uint64)1u, (uint64)0u);
  return (uint128){wlo, hi_ok & lo_ok};
}

static inline uint128 f2d_load_i32(tensor t, int mode, int c0, int r, int size) {
  int64 x;
  if (mode == 0) {
    x = v_i32_ld_tnsr_b((int5){c0, r, 0, 0, 0}, t);
  } else if (mode == 1) {
    const int s = s_i32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t));
    x = (int64)s;
  } else if (mode == 2) {
    x = v_i32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, t);
  } else {
    const int s = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, t));
    x = (int64)s;
  }
  return f2d_wrap_check_i32(x, size);
}

static inline uint128 f2d_load_i64(tensor t, int mode, int c0, int r, int size,
                                   uchar256 even_m, uchar256 odd_m, uint64 lanes) {
  uint64 lo, hi;
  if (mode == 0 || mode == 2) {
    const int rr = (mode == 0) ? r : 0;
    const int w0 = c0 << 1;
    const float64 raw0 = (float64)v_u32_ld_tnsr_b((int5){w0,      rr, 0, 0, 0}, t);
    const float64 raw1 = (float64)v_u32_ld_tnsr_b((int5){w0 + 64, rr, 0, 0, 0}, t);
    lo = f2d_deinterleave_64(raw0, raw1, even_m, lanes);
    hi = f2d_deinterleave_64(raw0, raw1, odd_m, lanes);
  } else {
    const int rr = (mode == 1) ? r : 0;
    const unsigned int slo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, rr, 0, 0, 0}, t));
    const unsigned int shi = (unsigned int)s_i32_ld_g(gen_addr((int5){1, rr, 0, 0, 0}, t));
    lo = (uint64)slo;
    hi = (uint64)shi;
  }
  return f2d_wrap_check_i64(lo, hi, size);
}

void main(tensor idx0, tensor idx1, tensor out,
          int rows, int cols, int size0, int size1, int mode0, int mode1) {
  const uint64 lanes = read_lane_id_4b_b();
  const uchar256 even_m = (uchar256)((128u + ((lanes & 3u) << 1u)) * 0x01010101u);
  const uchar256 odd_m  = (uchar256)((128u + (((lanes & 3u) << 1u) | 1u)) * 0x01010101u);

  const int num_c_chunks = (cols + 63) >> 6;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_c_chunks);
  const int r_end = s_i32_min(end[1], rows);

  for (int r = beg[1]; r < r_end; ++r) {
    for (int ch = beg[0]; ch < c_end; ++ch) {
      const int c0 = ch << 6;
#if I0_WIDE
      const uint128 a = f2d_load_i64(idx0, mode0, c0, r, size0, even_m, odd_m, lanes);
#else
      const uint128 a = f2d_load_i32(idx0, mode0, c0, r, size0);
#endif
#if I1_WIDE
      const uint128 b = f2d_load_i64(idx1, mode1, c0, r, size1, even_m, odd_m, lanes);
#else
      const uint128 b = f2d_load_i32(idx1, mode1, c0, r, size1);
#endif
      const int64 flat = (int64)a.v1 * size1 + (int64)b.v1;
      const uint64 ok = a.v2 & b.v2;
      const int64 res = v_i32_sel_eq_u32_b(ok, 1u, flat, -1);
      v_i32_st_tnsr((int5){c0, r, 0, 0, 0}, out, res);
    }
  }
}
