// SPDX-License-Identifier: Apache-2.0
void main(tensor table, tensor indices, tensor output) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int slot = begin[1]; slot < end[1]; ++slot) {
    int source = s_i32_ld_g(gen_addr((int5){slot, 0, 0, 0, 0}, indices));
    if (source == -1) continue;
    for (int block = begin[0]; block < end[0]; ++block) {
      int col = block * 64;
      float64 data = v_f32_ld_tnsr_b((int5){col, source, 0, 0, 0}, table);
      v_f32_st_tnsr((int5){col, slot, 0, 0, 0}, output, data);
    }
  }
}
