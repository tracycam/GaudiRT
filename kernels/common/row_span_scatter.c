// SPDX-License-Identifier: Apache-2.0
// The exclusive scan maps each disjoint destination interval to its
// contiguous slice in the packed input. A work item owns the entire row.
// When src_words == 2 (little-endian int64), low 32-bit words are extracted
// directly in VRF registers with zero SRAM scratch.
// When row_words == 2 (little-endian int64), nonzero high words are rejected
// instead of silently truncating into another row.
static inline float64 swap_groups(float64 x) {
  return v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN |
      SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, 0);
}

static inline float64 low_words(float64 x, uchar256 even, uint64 lanes) {
  float64 lo = v_f32_shuffle_b(x, even, 0, 0);
  float64 hi = v_f32_shuffle_b(swap_groups(x), even, 0, 0);
  return v_f32_sel_eq_u32_b(lanes & 4u, 0u, lo, hi);
}

void main(tensor src, tensor rows, tensor starts, tensor ends, tensor offsets,
          tensor dst, int row_words, int src_words) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int height = get_dim_size(dst, 1);
  const uint64 lanes = read_lane_id_4b_b();
  const uchar256 even = (uchar256)((128u + ((lanes & 3u) << 1u)) * 0x01010101u);
  for (int i = begin[0]; i < end[0]; ++i) {
    int5 p = {i, 0, 0, 0, 0};
    int first = s_i32_ld_g(gen_addr(p, starts));
    int last = s_i32_ld_g(gen_addr(p, ends));
    int base = s_i32_ld_g(gen_addr(p, offsets));
    int row = s_i32_ld_g(gen_addr((int5){row_words * i, 0, 0, 0, 0}, rows));
    if (row_words == 2) {
      int row_hi = s_i32_ld_g(gen_addr((int5){row_words * i + 1, 0, 0, 0, 0}, rows));
      if (row_hi != 0) continue;
    }
    if (row < 0 || row >= height) continue;
    for (int j = 0; j < last - first; j += 64) {
      int64 data;
      if (src_words == 2) {
        int word_off = (base + j) * 2;
        float64 a = low_words((float64)v_u32_ld_tnsr_b((int5){word_off, 0, 0, 0, 0}, src), even, lanes);
        float64 b = low_words((float64)v_u32_ld_tnsr_b((int5){word_off + 64, 0, 0, 0, 0}, src), even, lanes);
        float64 v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
        v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), v);
        v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), v);
        v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), v);
        data = (int64)v;
      } else {
        data = v_i32_ld_tnsr_b((int5){base + j, 0, 0, 0, 0}, src);
      }
      int count = s_i32_min(last - first - j, 64);
      v_i32_st_tnsr_partial((int5){first + j, row, 0, 0, 0}, dst, data, (char)(count - 1), 0);
    }
  }
}
