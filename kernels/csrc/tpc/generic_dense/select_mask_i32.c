// SPDX-License-Identifier: Apache-2.0
// Turn a selection of compressed-cache rows into what a gather and a masked
// softmax need: gather[row,t] = max(selection, 0) and mask[row,t] = 0 for a used
// slot, -1 for an unused one. One unit covers 64 slots of one token, i.e. one
// 256-byte line of each int32 tensor.
void main(tensor selection, tensor gather, tensor mask) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int row = begin[1]; row < end[1]; ++row)
    for (int block = begin[0]; block < end[0]; ++block) {
      const int5 p = {block * 64, row, 0, 0, 0};
      const int64 chosen = v_i32_ld_tnsr_b(p, selection);
      v_i32_st_tnsr(p, gather, v_i32_sel_geq_i32_b(chosen, 0, chosen, (int64)0));
      v_i32_st_tnsr(p, mask, v_i32_sel_geq_i32_b(chosen, 0, (int64)0, (int64)(-1)));
    }
}
