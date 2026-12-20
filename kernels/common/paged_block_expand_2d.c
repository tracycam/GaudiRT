// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 2D Paged Block-to-Element Expansion & Table Gather (256B cacheline-safe):
//   table         : {table_cols, num_table_rows} INT32 (or {table_cols, 1} when has_row_ids == 0)
//   row_ids       : {batch} INT32 (dummy when has_row_ids == 0)
//   blocks        : {k_blocks, batch} INT32 (selected block IDs, < 0 for invalid)
//   row_lens      : {batch} INT32 (valid element count per row)
//   out_slots     : {k_blocks * block_size, batch} INT32 (-1 for invalid)
//   out_cols      : {k_blocks * block_size, batch} INT32 (invalid_col_val for invalid)
//   out_cand_lens : {batch} INT32 (optional when emit_cand_lens != 0)
//
// For each row b in [0, batch), block j in [0, k_blocks), offset o in [0, block_size):
//   blk = blocks[b, j]; col = blk * block_size + o
//   valid = (blk >= 0) && (col < min(row_lens[b], max_cols))
//   if contiguous-page fast path (page_size > 0 && page_size % (block_size * col_stride) == 0):
//     base = table[r, blk * block_size * col_stride] >> val_shift   (1 lookup per block!)
//     slot = (valid && base >= 0) ? (base + o) : -1
//   else:
//     raw  = table[r, col * col_stride]
//     slot = (valid && raw >= 0) ? (raw >> val_shift) : -1
//   out_slots[b, j * block_size + o] = slot
//   out_cols[b, j * block_size + o]  = (slot >= 0) ? col : invalid_col_val
//
// 2D launch {k_blocks, batch} with cacheline-aligned block box (and batch box when emit_cand_lens!=0).

void main(tensor table, tensor row_ids, tensor blocks, tensor row_lens,
          tensor out_slots, tensor out_cols, tensor out_cand_lens,
          int batch, int k_blocks, int block_size, int max_cols,
          int num_table_rows, int table_cols, int col_stride, int val_shift,
          int page_size, int has_row_ids, int invalid_col_val, int emit_cand_lens) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int j_beg = beg[0];
  const int j_end = s_i32_min(end[0], k_blocks);
  const int b_beg = beg[1];
  const int b_end = s_i32_min(end[1], batch);
  if (j_beg >= j_end || b_beg >= b_end) return;

  const int block_stride = block_size * col_stride;
  const int fast_contig = (page_size > 0 && (page_size % block_stride) == 0) ? 1 : 0;
  const int table_col_lim = table_cols / col_stride;
  const int64 lid = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);
  const int64 inv_col_v = (int64)invalid_col_val;

  // Optional out_cand_lens[b] = min(ceil_div(len, block_size), k_blocks) * block_size.
  // Host guarantees either j_beg == 0 is the sole owner of [b_beg, b_end) or b_beg is 64-aligned.
  if (emit_cand_lens != 0 && j_beg == 0) {
    for (int b = b_beg; b < b_end; ++b) {
      const int rl = s_i32_max(0, s_i32_min(max_cols, s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens))));
      const int vb = (rl + block_size - 1) / block_size;
      const int cl = s_i32_min(vb, k_blocks) * block_size;
      s_i32_st_g(gen_addr((int5){b, 0, 0, 0, 0}, out_cand_lens), cl);
    }
  }

  // Vectorized 64-element-packed fast path when block_size divides 64 (e.g. 1, 2, 4, 8, 16, 32, 64).
  const int blks_per_vec = (block_size <= 64 && (64 % block_size) == 0) ? (64 / block_size) : 0;

  for (int b = b_beg; b < b_end; ++b) {
    const int r = (has_row_ids != 0) ? s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_ids)) : 0;
    const int r_ok = (r >= 0 && r < num_table_rows);
    int rlen = s_i32_min(max_cols, table_col_lim);
    rlen = s_i32_min(rlen, s_i32_max(0, s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens))));
    if (!r_ok) rlen = 0;
    const int max_blk = (rlen > 0) ? ((rlen - 1) / block_size) : -1;

    int j = j_beg;
    if (blks_per_vec > 0 && fast_contig != 0) {
      const int64 blk_in_v = lid / block_size;
      const int64 off_in_b = lid - blk_in_v * block_size;
      for (; j + blks_per_vec <= j_end; j += blks_per_vec) {
        int64 base_v = neg1;
        int64 col_base_v = neg1;
        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < blks_per_vec; ++bi) {
          const int blk = s_i32_ld_g(gen_addr((int5){j + bi, b, 0, 0, 0}, blocks));
          if (blk >= 0 && blk <= max_blk) {
            const int raw = s_i32_ld_g(gen_addr((int5){blk * block_stride, r, 0, 0, 0}, table));
            if (raw >= 0) {
              base_v = v_i32_sel_eq_i32_b(blk_in_v, (int64)bi, (int64)(raw >> val_shift), base_v);
              col_base_v = v_i32_sel_eq_i32_b(blk_in_v, (int64)bi, (int64)(blk * block_size), col_base_v);
            }
          }
        }
        const int64 col_v = col_base_v + off_in_b;
        const int64 ok = v_i32_sel_geq_i32_b(
            base_v, 0, v_i32_sel_less_i32_b(col_v, rlen, 1, 0), 0);
        const int64 slot_v = v_i32_sel_eq_i32_b(ok, 1, base_v + off_in_b, neg1);
        const int64 out_c_v = v_i32_sel_eq_i32_b(ok, 1, col_v, inv_col_v);
        const int out_pos = j * block_size;
        v_i32_st_tnsr((int5){out_pos, b, 0, 0, 0}, out_slots, slot_v);
        v_i32_st_tnsr((int5){out_pos, b, 0, 0, 0}, out_cols, out_c_v);
      }
    }

    // Scalar fallback for tail blocks, non-power-of-two block_size, or non-contiguous page layout.
    for (; j < j_end; ++j) {
      const int blk = s_i32_ld_g(gen_addr((int5){j, b, 0, 0, 0}, blocks));
      const int blk_ok = (blk >= 0 && blk <= max_blk);
      const int c0 = blk_ok ? (blk * block_size) : 0;
      const int out_base = j * block_size;
      int blk_base = -1;
      if (fast_contig != 0 && blk_ok) {
        const int raw = s_i32_ld_g(gen_addr((int5){blk * block_stride, r, 0, 0, 0}, table));
        if (raw >= 0) blk_base = raw >> val_shift;
      }
      for (int o = 0; o < block_size; ++o) {
        const int col = c0 + o;
        int slot = -1;
        if (blk_ok && col < rlen) {
          if (fast_contig != 0) {
            if (blk_base >= 0) slot = blk_base + o;
          } else {
            const int raw = s_i32_ld_g(gen_addr((int5){col * col_stride, r, 0, 0, 0}, table));
            if (raw >= 0) slot = raw >> val_shift;
          }
        }
        s_i32_st_g(gen_addr((int5){out_base + o, b, 0, 0, 0}, out_slots), slot);
        s_i32_st_g(gen_addr((int5){out_base + o, b, 0, 0, 0}, out_cols), (slot >= 0) ? col : invalid_col_val);
      }
    }
  }
}
