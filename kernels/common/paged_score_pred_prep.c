// SPDX-License-Identifier: Apache-2.0
// 1-core 0-LUT Predicate Preparation for Unified MME-Tiled Paged Weighted Score + Top-K:
//   row_lens   : {batch} INT32              (used when has_row_lens != 0)
//   req_rows   : {batch} INT32              (used when indirect != 0)
//   pred_lines : {64, num_pred_lines} INT32 (256B SRAM QMAN predicate lines, 14 pairs/line)
//
// Predicate slot layout (14 complement pairs per 256B line: slots 3/4 .. 29/30;
// slots 0..2 always remain 0 for Gaudi2 SCAL Engine ARC Pitfall #24 hygiene):
//   Pair 0 (line 0, slots 3/4) : pred_fast       (1 iff any row uses zero-score fast path)
//   Pair 1 (line 0, slots 5/6) : pred_any_scored (1 iff max_scored_len > 0)
//   Pair 2+t (t=0..num_tiles-1): pred_tile[t]    (1 iff max_scored_len > t * tile_k)

void main(tensor row_lens, tensor req_rows, tensor pred_lines,
          int batch, int max_cols, int k, int has_row_lens, int indirect,
          int num_table_rows, int emit_vals, int emit_bmax,
          int tile_k, int num_tiles) {
  const int5 beg = get_index_space_offset();
  if (beg[0] != 0) return;

  int any_fast = 0;
  int max_scored_len = 0;
  const int allow_short = (emit_vals == 0) && (emit_bmax == 0);

  for (int b = 0; b < batch; ++b) {
    int eff_len = max_cols;
    if (has_row_lens != 0) {
      eff_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
      eff_len = s_i32_min(max_cols, s_i32_max(0, eff_len));
    }
    if (indirect != 0) {
      const int req_r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, req_rows));
      if (req_r < 0 || req_r >= num_table_rows) {
        eff_len = 0;
      }
    }
    const int is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
    if (is_fast) {
      any_fast = 1;
    } else if (eff_len > max_scored_len) {
      max_scored_len = eff_len;
    }
  }

  const int total_pairs = 2 + num_tiles;
  const int num_lines = (total_pairs + 13) / 14;
  const uint64 lid = read_lane_id_4b_b();

  for (int li = 0; li < num_lines; ++li) {
    uint64 line_v = (uint64)0u;
    const int p_beg = li * 14;
    const int p_end = s_i32_min(total_pairs, p_beg + 14);
    for (int p = p_beg; p < p_end; ++p) {
      int active = 0;
      if (p == 0) {
        active = any_fast;
      } else if (p == 1) {
        active = (max_scored_len > 0) ? 1 : 0;
      } else {
        const int t = p - 2;
        active = (max_scored_len > t * tile_k) ? 1 : 0;
      }
      const unsigned slot = (unsigned)(3 + 2 * (p - p_beg));
      line_v = v_u32_sel_eq_u32_b(lid, slot, (unsigned)active, line_v);
      line_v = v_u32_sel_eq_u32_b(lid, slot + 1u, (unsigned)(1 - active), line_v);
    }
    v_u32_st_tnsr((int5){0, li, 0, 0, 0}, pred_lines, line_v);
  }
}
