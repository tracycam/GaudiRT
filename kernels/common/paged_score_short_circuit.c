// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Zero-Score Short-Circuit Kernel for Unified Paged Weighted Score + Top-K:
// Handles rows where mathematically zero scoring is required:
//   (eff_len == 0) || (emit_vals == 0 && emit_bmax == 0 && eff_len <= k).
// Reads only `slot_table` (zero K-pool HBM traffic), left-packing valid column indices
// in ascending order into `out_idx` with `-1` tail (and `-inf` into `out_vals` if empty
// row with `emit_vals != 0`). Non-fast rows are left untouched for the MME pipeline.

#include "topk_stream_vlm.h"

static inline int sc_lookup_slot(tensor slot_table, int indirect, int req_r, int b,
                                 int col, int slot_stride, int slot_shift,
                                 int table_cols, int num_pool_rows) {
  int raw = -1;
  if (indirect != 0) {
    const int tc = col * slot_stride;
    if (req_r >= 0 && tc < table_cols) {
      raw = s_i32_ld_g(gen_addr((int5){tc, req_r, 0, 0, 0}, slot_table));
      if (raw >= 0) raw = raw >> slot_shift;
    }
  } else {
    raw = s_i32_ld_g(gen_addr((int5){col, b, 0, 0, 0}, slot_table));
  }
  return (raw >= 0 && raw < num_pool_rows) ? raw : -1;
}

static inline int64 sc_load_slots_vec64(
    tensor slot_table, int indirect, int req_r, int b, int c0, int n_valid_c,
    int slot_stride, int slot_shift, int table_cols, int num_pool_rows,
    uint64 lid, uchar256 mr1, uchar256 mr2, uchar256 mr4,
    uchar256 ml1, uchar256 ml2, uchar256 ml4) {
  int64 raw = (int64)-1;
  if (indirect == 0) {
    if (n_valid_c == 64) {
      raw = (int64)v_u32_ld_tnsr_b((int5){c0, b, 0, 0, 0}, slot_table);
    } else if (n_valid_c > 0) {
      raw = (int64)v_u32_ld_tnsr_partial_b((int5){c0, b, 0, 0, 0}, slot_table,
                                           (char)(n_valid_c - 1), 0);
    }
    raw = v_i32_sel_less_u32_b(lid, (unsigned)n_valid_c, raw, -1);
  } else if (req_r >= 0 && slot_stride == 1) {
    const int n_eff = s_i32_min(n_valid_c, s_i32_max(0, table_cols - c0));
    if (n_eff == 64) {
      raw = (int64)v_u32_ld_tnsr_b((int5){c0, req_r, 0, 0, 0}, slot_table);
    } else if (n_eff > 0) {
      raw = (int64)v_u32_ld_tnsr_partial_b((int5){c0, req_r, 0, 0, 0}, slot_table,
                                           (char)(n_eff - 1), 0);
    }
    raw = v_i32_sel_less_u32_b(lid, (unsigned)n_eff, raw, -1);
    const int64 shifted = (int64)v_u32_shr_b((uint64)raw, (unsigned)slot_shift);
    raw = v_i32_sel_geq_i32_b(raw, 0, shifted, -1);
  } else if (req_r >= 0 && slot_stride == 2) {
    const int tc0 = c0 * 2;
    const int n0 = s_i32_min(64, s_i32_max(0, table_cols - tc0));
    const int tc1 = tc0 + 64;
    const int n1 = s_i32_min(64, s_i32_max(0, table_cols - tc1));
    int64 v0 = (int64)-1;
    int64 v1 = (int64)-1;
    if (n0 == 64) {
      v0 = (int64)v_u32_ld_tnsr_b((int5){tc0, req_r, 0, 0, 0}, slot_table);
    } else if (n0 > 0) {
      v0 = (int64)v_u32_ld_tnsr_partial_b((int5){tc0, req_r, 0, 0, 0}, slot_table,
                                          (char)(n0 - 1), 0);
      v0 = v_i32_sel_less_u32_b(lid, (unsigned)n0, v0, -1);
    }
    if (n1 == 64) {
      v1 = (int64)v_u32_ld_tnsr_b((int5){tc1, req_r, 0, 0, 0}, slot_table);
    } else if (n1 > 0) {
      v1 = (int64)v_u32_ld_tnsr_partial_b((int5){tc1, req_r, 0, 0, 0}, slot_table,
                                          (char)(n1 - 1), 0);
      v1 = v_i32_sel_less_u32_b(lid, (unsigned)n1, v1, -1);
    }
    const uint64 even_m = v_u32_sel_eq_u32_b(lid & 1u, 0u, 1u, 0u);
    const StPacked64 p0 = st_left_pack_64((uint64)v0, lid, even_m, lid,
                                          mr1, mr2, mr4, ml1, ml2, ml4);
    const StPacked64 p1 = st_left_pack_64((uint64)v1, lid, even_m, lid,
                                          mr1, mr2, mr4, ml1, ml2, ml4);
    raw = (int64)v_u32_sel_less_u32_b(lid, 32u, p0.val, st_rot_r32_u32(p1.val));
    raw = v_i32_sel_less_u32_b(lid, (unsigned)n_valid_c, raw, -1);
    const int64 shifted = (int64)v_u32_shr_b((uint64)raw, (unsigned)slot_shift);
    raw = v_i32_sel_geq_i32_b(raw, 0, shifted, -1);
  } else if (req_r >= 0) {
    for (int j = 0; j < n_valid_c; ++j) {
      const int sl = sc_lookup_slot(slot_table, 1, req_r, b, c0 + j,
                                    slot_stride, slot_shift, table_cols, num_pool_rows);
      raw = v_i32_sel_eq_u32_b(lid, (unsigned)j, sl, raw);
    }
    return raw;
  }
  const uint64 ok = v_u32_sel_geq_i32_b(
      raw, 0, v_u32_sel_less_i32_b(raw, num_pool_rows, 1u, 0u), 0u);
  return v_i32_sel_eq_u32_b(ok, 1u, raw, -1);
}

void main(tensor slot_table, tensor req_rows, tensor row_lens,
          tensor out_vals, tensor out_idx,
          int batch, int num_pool_rows, int max_cols, int k,
          int indirect, int slot_stride, int slot_shift,
          int has_row_lens, int emit_vals, int emit_bmax) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int b_end = s_i32_min(end[0], batch);

  const int table_cols = get_dim_size(slot_table, 0);
  const int num_table_rows = get_dim_size(slot_table, 1);
  const int n_keep = (k + 63) >> 6;
  const int allow_short = (emit_vals == 0) && (emit_bmax == 0);

  const uint64 neg_inf_v = (uint64)0xff800000u;
  const uint64 neg_one_v = (uint64)0xffffffffu;
  const uint64 lid = read_lane_id_4b_b();
  const uchar256 mr1 = (uchar256)((128u + ((lid - 1u) & 7u)) * 0x01010101u);
  const uchar256 mr2 = (uchar256)((128u + ((lid - 2u) & 7u)) * 0x01010101u);
  const uchar256 mr4 = (uchar256)((128u + ((lid - 4u) & 7u)) * 0x01010101u);
  const uchar256 ml1 = (uchar256)((128u + ((lid + 1u) & 7u)) * 0x01010101u);
  const uchar256 ml2 = (uchar256)((128u + ((lid + 2u) & 7u)) * 0x01010101u);
  const uchar256 ml4 = (uchar256)((128u + ((lid + 4u) & 7u)) * 0x01010101u);

  uint64 oi_vlm[ST_MAX_K_VECS];

  for (int b = beg[0]; b < b_end; ++b) {
    int req_r = b;
    if (indirect != 0) {
      req_r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, req_rows));
      if (req_r < 0 || req_r >= num_table_rows) req_r = -1;
    }
    int eff_len = max_cols;
    if (has_row_lens != 0) {
      eff_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
      eff_len = s_i32_min(max_cols, s_i32_max(0, eff_len));
    }
    if (indirect != 0 && req_r < 0) eff_len = 0;

    const int is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
    if (!is_fast) continue;

    if (eff_len == 0) {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (c >= k) break;
        const int rem = s_i32_min(64, k - c);
        const int5 pos = {c, b, 0, 0, 0};
        if (rem == 64) {
          if (emit_vals != 0) v_u32_st_tnsr(pos, out_vals, neg_inf_v);
          v_u32_st_tnsr(pos, out_idx, neg_one_v);
        } else {
          if (emit_vals != 0) v_u32_st_tnsr_partial(pos, out_vals, neg_inf_v, (char)(rem - 1), 0);
          v_u32_st_tnsr_partial(pos, out_idx, neg_one_v, (char)(rem - 1), 0);
        }
      }
      continue;
    }

    for (int bi = 0; bi < n_keep; ++bi) oi_vlm[bi] = neg_one_v;
    uint64 out_pos = 0u;
    const int n_tiles = (eff_len + 63) >> 6;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_tiles; ++t) {
      const int c0 = t << 6;
      const int n_valid_c = s_i32_min(64, eff_len - c0);
      const int64 slots = sc_load_slots_vec64(
          slot_table, indirect, req_r, b, c0, n_valid_c,
          slot_stride, slot_shift, table_cols, num_pool_rows,
          lid, mr1, mr2, mr4, ml1, ml2, ml4);
      const uint64 ok = v_u32_sel_geq_i32_b(slots, 0, 1u, 0u);
      const uint64 cols = lid + (unsigned)c0;
      const StPacked64 pk = st_left_pack_64(cols, cols, ok, lid,
                                            mr1, mr2, mr4, ml1, ml2, ml4);
      const uint64 fill = out_pos & 63u;
      const uint64 b0 = out_pos >> 6u;
      const uint64 b1 = b0 + 1u;
      const uint64 end_fill = fill + pk.cnt;
      const uint64 ri = st_rot_right_var_u32(pk.idx, fill, lid);
      const uint64 in_b0 = v_u32_sel_geq_u32_b(
          lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u);
      const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u);
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < n_keep; ++bi) {
        const uint64 m = v_u32_sel_eq_u32_b(
            b0, (unsigned)bi, in_b0,
            v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u));
        oi_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, oi_vlm[bi]);
      }
      out_pos = out_pos + pk.cnt;
    }
    for (int bi = 0; bi < n_keep; ++bi) {
      const int c = bi << 6;
      if (c >= k) break;
      const int rem = s_i32_min(64, k - c);
      const int5 pos = {c, b, 0, 0, 0};
      if (rem == 64) {
        v_u32_st_tnsr(pos, out_idx, oi_vlm[bi]);
      } else {
        v_u32_st_tnsr_partial(pos, out_idx, oi_vlm[bi], (char)(rem - 1), 0);
      }
    }
  }
}
