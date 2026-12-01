// SPDX-License-Identifier: Apache-2.0
// Masks padding rows (seq_slot < 0) in router top-k ids (-1) and weights (0.0f).
// One work item owns 32 rows (64 if top_k is odd) so no two cores write the same
// 256-byte cache line (P-TPC-25).
void main(tensor ids_in, tensor weights_in, tensor seq_slot, tensor ids_out,
          tensor weights_out) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int top_k = get_dim_size(ids_in, 0);
  const int rows = get_dim_size(ids_in, 1);
  const int rows_per_item = (top_k & 1) ? 64 : 32;
  for (int r = begin[0] * rows_per_item;
       r < end[0] * rows_per_item && r < rows; ++r) {
    const int slot = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, seq_slot));
    for (int i = 0; i < top_k; ++i) {
      if (slot < 0) {
        s_i32_st_g(gen_addr((int5){i, r, 0, 0, 0}, ids_out), -1);
        s_f32_st_g(gen_addr((int5){i, r, 0, 0, 0}, weights_out), 0.0f);
      } else {
        s_i32_st_g(gen_addr((int5){i, r, 0, 0, 0}, ids_out),
                   s_i32_ld_g(gen_addr((int5){i, r, 0, 0, 0}, ids_in)));
        s_f32_st_g(gen_addr((int5){i, r, 0, 0, 0}, weights_out),
                   s_f32_ld_g(gen_addr((int5){i, r, 0, 0, 0}, weights_in)));
      }
    }
  }
}
