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
  const int64 lid = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);

  for (int b = beg[1]; b < b_end; ++b) {
    const int r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_ids));
    const int r_ok = (r >= 0 && r < num_table_rows);
    int rlen = full_col_lim;
    if (has_row_lens != 0) {
      const int rl = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
      rlen = s_i32_min(rlen, s_i32_max(0, rl));
    }
    if (!r_ok) rlen = 0;
    const unsigned u_rlen = (unsigned)rlen;

    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int j0 = cb << 6;
      const int j_end = s_i32_min(j0 + 64, out_cols);
      if (j0 + 64 <= out_cols) {
        if (rlen == 0) {
          v_i32_st_tnsr((int5){j0, b, 0, 0, 0}, out, neg1);
          continue;
        }
        if (cb + 2 < cb_end) {
          prefetch(gen_addr((int5){(cb + 2) << 6, b, 0, 0, 0}, col_ids));
        }
        int64 out_v = neg1;
        const unsigned base_c = (unsigned)s_i32_ld_g(gen_addr((int5){j0, b, 0, 0, 0}, col_ids));
        unsigned contig_diff = (col_stride == 1 && base_c < u_rlen && (u_rlen - base_c) >= 64u)
                                   ? 0u
                                   : 1u;
        if (contig_diff == 0u) {
          #pragma clang loop unroll(disable)
          for (int o = 0; o < 64; o += 4) {
            const unsigned c0 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 0, b, 0, 0, 0}, col_ids));
            const unsigned c1 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 1, b, 0, 0, 0}, col_ids));
            const unsigned c2 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 2, b, 0, 0, 0}, col_ids));
            const unsigned c3 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 3, b, 0, 0, 0}, col_ids));
            contig_diff |= (c0 ^ (base_c + (unsigned)(o + 0))) |
                           (c1 ^ (base_c + (unsigned)(o + 1))) |
                           (c2 ^ (base_c + (unsigned)(o + 2))) |
                           (c3 ^ (base_c + (unsigned)(o + 3)));
          }
          if (contig_diff == 0u) {
            const int64 raw = v_i32_ld_tnsr_b((int5){(int)base_c, r, 0, 0, 0}, table);
            out_v = v_i32_sel_less_i32_b(raw, 0, -1, raw >> val_shift);
            v_i32_st_tnsr((int5){j0, b, 0, 0, 0}, out, out_v);
            continue;
          }
        }
        // Single-pass 4-way scan + non-blocking table prefetch + single 256B vector store.
        #pragma clang loop unroll(disable)
        for (int o = 0; o < 64; o += 4) {
          const unsigned c0 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 0, b, 0, 0, 0}, col_ids));
          const unsigned c1 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 1, b, 0, 0, 0}, col_ids));
          const unsigned c2 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 2, b, 0, 0, 0}, col_ids));
          const unsigned c3 = (unsigned)s_i32_ld_g(gen_addr((int5){j0 + o + 3, b, 0, 0, 0}, col_ids));
          const unsigned m01 = (c0 < c1) ? c0 : c1;
          const unsigned m23 = (c2 < c3) ? c2 : c3;
          const unsigned mn = (m01 < m23) ? m01 : m23;
          if (mn < u_rlen) {
            if (col_stride >= 4) {
              if (c0 < u_rlen) prefetch(gen_addr((int5){(int)c0 * col_stride, r, 0, 0, 0}, table));
              if (c1 < u_rlen) prefetch(gen_addr((int5){(int)c1 * col_stride, r, 0, 0, 0}, table));
              if (c2 < u_rlen) prefetch(gen_addr((int5){(int)c2 * col_stride, r, 0, 0, 0}, table));
              if (c3 < u_rlen) prefetch(gen_addr((int5){(int)c3 * col_stride, r, 0, 0, 0}, table));
            }
            if (c0 < u_rlen) {
              const int raw = s_i32_ld_g(gen_addr((int5){(int)c0 * col_stride, r, 0, 0, 0}, table));
              if (raw >= 0) out_v = v_i32_sel_eq_i32_b(lid, (int64)(o + 0), (int64)(raw >> val_shift), out_v);
            }
            if (c1 < u_rlen) {
              const int raw = s_i32_ld_g(gen_addr((int5){(int)c1 * col_stride, r, 0, 0, 0}, table));
              if (raw >= 0) out_v = v_i32_sel_eq_i32_b(lid, (int64)(o + 1), (int64)(raw >> val_shift), out_v);
            }
            if (c2 < u_rlen) {
              const int raw = s_i32_ld_g(gen_addr((int5){(int)c2 * col_stride, r, 0, 0, 0}, table));
              if (raw >= 0) out_v = v_i32_sel_eq_i32_b(lid, (int64)(o + 2), (int64)(raw >> val_shift), out_v);
            }
            if (c3 < u_rlen) {
              const int raw = s_i32_ld_g(gen_addr((int5){(int)c3 * col_stride, r, 0, 0, 0}, table));
              if (raw >= 0) out_v = v_i32_sel_eq_i32_b(lid, (int64)(o + 3), (int64)(raw >> val_shift), out_v);
            }
          }
        }
        v_i32_st_tnsr((int5){j0, b, 0, 0, 0}, out, out_v);
        continue;
      }
      for (int j = j0; j < j_end; ++j) {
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
