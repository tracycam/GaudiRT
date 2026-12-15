// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 2D Indirect Strided Table Gather (256B cacheline-safe):
//   table    : {table_cols, num_table_rows} INT32
//   row_ids  : {batch} INT32
//   col_ids  : {out_cols, batch} INT32
//   row_lens : {batch} INT32 (ignored when has_row_lens == 0)
//   out      : {out_cols, batch} INT32
//
// For each b in [0, batch), j in [0, out_cols):
//   c = col_ids[b, j]
//   if c < 0 || (has_row_lens && c >= row_lens[b]) || (c * col_stride >= table_cols):
//       out[b, j] = -1
//   else:
//       v = table[row_ids[b], c * col_stride]
//       out[b, j] = (v < 0) ? -1 : (v >> val_shift)
//
// 2D index space {ceil(out_cols / 64), batch} when out_cols % 64 == 0, or row-grouped
// {1, batch} when out_cols % 64 != 0 to guarantee zero cross-core cacheline RMW races.

void main(tensor table, tensor row_ids, tensor col_ids, tensor row_lens, tensor out,
          int batch, int out_cols, int num_table_rows, int table_cols,
          int col_stride, int val_shift, int has_row_lens) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int b_end = s_i32_min(end[1], batch);
  const int n_cb = (out_cols + 63) >> 6;
  const int cb_beg = beg[0];
  const int cb_end = s_i32_min(end[0], n_cb);
  const int full_col_lim = table_cols / col_stride;

  for (int b = beg[1]; b < b_end; ++b) {
    const int r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_ids));
    const int r_ok = (r >= 0 && r < num_table_rows);
    int rlen = full_col_lim;
    if (has_row_lens != 0) {
      const int rl = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
      rlen = s_i32_min(rlen, s_i32_max(0, rl));
    }
    if (!r_ok) rlen = 0;

    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int j0 = cb << 6;
      const int j_end = s_i32_min(j0 + 64, out_cols);
      int j = j0;
      #pragma clang loop unroll(disable)
      for (; j + 4 <= j_end; j += 4) {
        const int c0 = s_i32_ld_g(gen_addr((int5){j + 0, b, 0, 0, 0}, col_ids));
        const int c1 = s_i32_ld_g(gen_addr((int5){j + 1, b, 0, 0, 0}, col_ids));
        const int c2 = s_i32_ld_g(gen_addr((int5){j + 2, b, 0, 0, 0}, col_ids));
        const int c3 = s_i32_ld_g(gen_addr((int5){j + 3, b, 0, 0, 0}, col_ids));
        int v0 = -1, v1 = -1, v2 = -1, v3 = -1;
        if (c0 >= 0 && c0 < rlen) {
          const int raw = s_i32_ld_g(gen_addr((int5){c0 * col_stride, r, 0, 0, 0}, table));
          v0 = (raw < 0) ? -1 : (raw >> val_shift);
        }
        if (c1 >= 0 && c1 < rlen) {
          const int raw = s_i32_ld_g(gen_addr((int5){c1 * col_stride, r, 0, 0, 0}, table));
          v1 = (raw < 0) ? -1 : (raw >> val_shift);
        }
        if (c2 >= 0 && c2 < rlen) {
          const int raw = s_i32_ld_g(gen_addr((int5){c2 * col_stride, r, 0, 0, 0}, table));
          v2 = (raw < 0) ? -1 : (raw >> val_shift);
        }
        if (c3 >= 0 && c3 < rlen) {
          const int raw = s_i32_ld_g(gen_addr((int5){c3 * col_stride, r, 0, 0, 0}, table));
          v3 = (raw < 0) ? -1 : (raw >> val_shift);
        }
        s_i32_st_g(gen_addr((int5){j + 0, b, 0, 0, 0}, out), v0);
        s_i32_st_g(gen_addr((int5){j + 1, b, 0, 0, 0}, out), v1);
        s_i32_st_g(gen_addr((int5){j + 2, b, 0, 0, 0}, out), v2);
        s_i32_st_g(gen_addr((int5){j + 3, b, 0, 0, 0}, out), v3);
      }
      for (; j < j_end; ++j) {
        const int c0 = s_i32_ld_g(gen_addr((int5){j, b, 0, 0, 0}, col_ids));
        int v0 = -1;
        if (c0 >= 0 && c0 < rlen) {
          const int raw = s_i32_ld_g(gen_addr((int5){c0 * col_stride, r, 0, 0, 0}, table));
          v0 = (raw < 0) ? -1 : (raw >> val_shift);
        }
        s_i32_st_g(gen_addr((int5){j, b, 0, 0, 0}, out), v0);
      }
    }
  }
}
