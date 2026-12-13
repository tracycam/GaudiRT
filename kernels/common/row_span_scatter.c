// SPDX-License-Identifier: Apache-2.0
// The exclusive scan maps each disjoint destination interval to its
// contiguous slice in the packed input. A work item owns the entire row.
void main(tensor src, tensor rows, tensor starts, tensor ends, tensor offsets,
          tensor dst, int row_words) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int i = begin[0]; i < end[0]; ++i) {
    int5 p = {i, 0, 0, 0, 0};
    int first = s_i32_ld_g(gen_addr(p, starts));
    int last = s_i32_ld_g(gen_addr(p, ends));
    int base = s_i32_ld_g(gen_addr(p, offsets));
    int row = s_i32_ld_g(gen_addr((int5){row_words * i, 0, 0, 0, 0}, rows));
    for (int j = 0; j < last - first; j += 64) {
      int64 data = v_i32_ld_tnsr_b((int5){base + j, 0, 0, 0, 0}, src);
      int count = s_i32_min(last - first - j, 64);
      v_i32_st_tnsr_partial((int5){first + j, row, 0, 0, 0}, dst, data, (char)(count - 1), 0);
    }
  }
}
