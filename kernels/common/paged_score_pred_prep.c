// SPDX-License-Identifier: Apache-2.0
// 1-core 0-LUT Predicate & Per-Tile Active-Row Compaction Prep for Unified MME-Tiled
// Paged Weighted Score + Top-K:
//   row_lens   : {batch} INT32              (used when has_row_lens != 0)
//   req_rows   : {batch} INT32              (used when indirect != 0)
//   pred_lines : {64, num_pred_lines} INT32 (256B SRAM QMAN predicate lines, 14 pairs/line)
//   tile_meta  : {meta_stride, num_tiles} INT32 (used when use_compact != 0):
//                [0] = active_b(t), [1] = dyn_splits(t), [2 + r] = orig_b for r in [0, active_b)
//
// Predicate slot layout (slots 3..31 = 29 usable slots per 256B line;
// slots 0..2 always remain 0 for Gaudi2 SCAL Engine ARC Pitfall #24 hygiene):
//   Line 0 slots 3/4 : pred_fast / !pred_fast
//   Line 0 slots 5/6 : pred_any_scored / !pred_any_scored
//   Whole-tile slot packing (no mid-tile line straddling; slots_per_tile = 2 + num_buckets when
//   use_compact != 0 else 2; line 0 holds t0 = 25 / S tiles, lines 1.. hold tp = 29 / S tiles):
//     When use_compact == 0:
//       +0/+1 : pred_tile[t] / !pred_tile[t]
//     When use_compact != 0:
//       +0/+1  : pred_tile_any[t] / !pred_tile_any[t] (group_pred_id / group_comp_pred_id)
//       +2+bi  : pred_tile_mme[t][bi] (single-slot mutex bucket predicate, no complement needed)

void main(tensor row_lens, tensor req_rows, tensor pred_lines, tensor tile_meta,
          int batch, int max_cols, int k, int has_row_lens, int indirect,
          int num_table_rows, int emit_vals, int emit_bmax,
          int tile_k, int num_tiles, int use_compact, int num_buckets,
          int n_units, int force_row_grouped_bmax) {
  const int5 beg = get_index_space_offset();
  if (beg[0] != 0) return;

  int any_fast = 0;
  int max_scored_len = 0;
  const int allow_short = (emit_vals == 0) && (emit_bmax == 0);

  int row_eff[256];
  int row_fast[256];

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
    if (use_compact != 0 && b < 256) {
      row_eff[b] = eff_len;
      row_fast[b] = is_fast;
    }
    if (is_fast) {
      any_fast = 1;
    } else if (eff_len > max_scored_len) {
      max_scored_len = eff_len;
    }
  }

  int b_buckets[10];
  int tile_active_b[64];
  int tile_match_bi[64];

  if (use_compact != 0) {
    int nb = 0;
    int bv = 1;
    while (bv < batch && nb < 9) {
      b_buckets[nb++] = bv;
      bv <<= 1;
    }
    b_buckets[nb++] = batch;

    for (int t = 0; t < num_tiles; ++t) {
      const int col0 = t * tile_k;
      int act = 0;
      if (max_scored_len > col0) {
        for (int b = 0; b < batch; ++b) {
          if (row_fast[b] == 0 && row_eff[b] > col0) {
            s_i32_st_g(gen_addr((int5){2 + act, t, 0, 0, 0}, tile_meta), b);
            ++act;
          }
        }
      }
      int sp = 0;
      int match_bi = -1;
      if (act > 0) {
        if (force_row_grouped_bmax != 0 || act >= 12 || n_units < 2) {
          sp = 1;
        } else {
          // Prune-ratio & single-pass VLM merge cap: keep each split >= max(512, 2*k) columns
          // and (1 + sp) * ceil(k/64) <= 64 vectors so k_merge finishes in ONE VLM prune pass.
          const int n_keep = (k + 63) >> 6;
          const int max_merge_sp = s_i32_max(1, (64 / s_i32_max(1, n_keep)) - 1);
          const int max_useful_sp = s_i32_max(1, tile_k / s_i32_max(512, 2 * k));
          sp = s_i32_min(s_i32_min(24 / act, n_units), s_i32_min(max_merge_sp, max_useful_sp));
          if (sp < 1) sp = 1;
        }
        for (int bi = 0; bi < num_buckets; ++bi) {
          if (b_buckets[bi] >= act) {
            match_bi = bi;
            break;
          }
        }
      }
      s_i32_st_g(gen_addr((int5){0, t, 0, 0, 0}, tile_meta), act);
      s_i32_st_g(gen_addr((int5){1, t, 0, 0, 0}, tile_meta), sp);
      if (t < 64) {
        tile_active_b[t] = act;
        tile_match_bi[t] = match_bi;
      }
    }
  }

  const int slots_per_tile = (use_compact != 0) ? (2 + num_buckets) : 2;
  const int tiles_line0 = 25 / slots_per_tile;
  const int tiles_per_line = 29 / slots_per_tile;
  const int num_lines = (num_tiles <= tiles_line0)
      ? 1
      : (1 + (num_tiles - tiles_line0 + tiles_per_line - 1) / tiles_per_line);
  const uint64 lid = read_lane_id_4b_b();

  for (int li = 0; li < num_lines; ++li) {
    uint64 line_v = (uint64)0u;
    int t_beg = 0;
    int t_end = 0;
    int base_slot = 3;
    if (li == 0) {
      // Slots 3/4 = pred_fast, slots 5/6 = pred_any_scored.
      line_v = v_u32_sel_eq_u32_b(lid, 3u, (unsigned)any_fast, line_v);
      line_v = v_u32_sel_eq_u32_b(lid, 4u, (unsigned)(1 - any_fast), line_v);
      const int any_sc = (max_scored_len > 0) ? 1 : 0;
      line_v = v_u32_sel_eq_u32_b(lid, 5u, (unsigned)any_sc, line_v);
      line_v = v_u32_sel_eq_u32_b(lid, 6u, (unsigned)(1 - any_sc), line_v);
      t_beg = 0;
      t_end = s_i32_min(num_tiles, tiles_line0);
      base_slot = 7;
    } else {
      t_beg = tiles_line0 + (li - 1) * tiles_per_line;
      t_end = s_i32_min(num_tiles, t_beg + tiles_per_line);
      base_slot = 3;
    }
    for (int t = t_beg; t < t_end; ++t) {
      const unsigned s0 = (unsigned)(base_slot + (t - t_beg) * slots_per_tile);
      if (use_compact == 0) {
        const int act_t = (max_scored_len > t * tile_k) ? 1 : 0;
        line_v = v_u32_sel_eq_u32_b(lid, s0, (unsigned)act_t, line_v);
        line_v = v_u32_sel_eq_u32_b(lid, s0 + 1u, (unsigned)(1 - act_t), line_v);
      } else {
        const int act = (t < 64) ? tile_active_b[t]
                                 : s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, tile_meta));
        const int any_t = (act > 0) ? 1 : 0;
        int mbi = -1;
        if (t < 64) {
          mbi = tile_match_bi[t];
        } else if (act > 0) {
          for (int kbi = 0; kbi < num_buckets; ++kbi) {
            if (b_buckets[kbi] >= act) {
              mbi = kbi;
              break;
            }
          }
        }
        line_v = v_u32_sel_eq_u32_b(lid, s0, (unsigned)any_t, line_v);
        line_v = v_u32_sel_eq_u32_b(lid, s0 + 1u, (unsigned)(1 - any_t), line_v);
        for (int bi = 0; bi < num_buckets; ++bi) {
          const int hit = (act > 0 && bi == mbi) ? 1 : 0;
          line_v = v_u32_sel_eq_u32_b(lid, s0 + 2u + (unsigned)bi, (unsigned)hit, line_v);
        }
      }
    }
    v_u32_st_tnsr((int5){0, li, 0, 0, 0}, pred_lines, line_v);
  }
}
