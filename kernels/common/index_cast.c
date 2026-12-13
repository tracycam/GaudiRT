// SPDX-License-Identifier: Apache-2.0
// Each work item transposes 64 consecutive little-endian indices inside
// the register file. No scalar HBM traffic, scatter stores or temporary buffer.
static inline float64 swap_groups(float64 x) {
  return v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN |
      SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, 0);
}

#if WIDEN
static inline uint64 extend(float64 pairs, uchar256 dup, uint64 lanes) {
  // Adjacent dual groups consume the even/odd source groups respectively.
  float64 src = v_f32_sel_eq_u32_b(lanes & 16u, 0u, pairs, swap_groups(pairs));
  uint64 lo = (uint64)v_f32_shuffle_b(src, dup, 0, 0);
  return v_u32_sel_eq_u32_b(lanes & 1u, 0u, lo, 0u - (lo >> 31u));
}
#else
static inline float64 low_words(float64 x, uchar256 even, uint64 lanes) {
  float64 lo = v_f32_shuffle_b(x, even, 0, 0);
  float64 hi = v_f32_shuffle_b(swap_groups(x), even, 0, 0);
  return v_f32_sel_eq_u32_b(lanes & 4u, 0u, lo, hi);
}
#endif

void main(tensor src, tensor dst) {
  int5 beg = get_index_space_offset(), end = beg + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
#if WIDEN
  const uchar256 dup = (uchar256)((128u + ((lanes & 15u) >> 1u)) * 0x01010101u);
#else
  const uchar256 even = (uchar256)((128u + ((lanes & 3u) << 1u)) * 0x01010101u);
#endif
  for (int t = beg[0]; t < end[0]; ++t) {
    int5 p = {64 * t, 0, 0, 0, 0};
    int5 q = {128 * t, 0, 0, 0, 0};
    int5 r = {128 * t + 64, 0, 0, 0, 0};
#if WIDEN
    float64 v = (float64)v_u32_ld_tnsr_b(p, src);
    float64 a = v_f32_mov_dual_group_all_b(v, 0xffffffff, 0,0,1,1, MkWrA(3,3,3,3), 0);
    float64 b = v_f32_mov_dual_group_all_b(v, 0xffffffff, 2,2,3,3, MkWrA(3,3,3,3), 0);
    v_u32_st_tnsr(q, dst, extend(a, dup, lanes));
    v_u32_st_tnsr(r, dst, extend(b, dup, lanes));
#else
    float64 a = low_words((float64)v_u32_ld_tnsr_b(q, src), even, lanes);
    float64 b = low_words((float64)v_u32_ld_tnsr_b(r, src), even, lanes);
    float64 v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 0,2,0,0, MkWrA(1,1,0,0), 0);
    v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1,3,0,0, MkWrA(2,2,0,0), v);
    v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0,0,0,2, MkWrA(0,0,1,1), v);
    v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0,0,1,3, MkWrA(0,0,2,2), v);
    v_u32_st_tnsr(p, dst, (uint64)v);
#endif
  }
}
