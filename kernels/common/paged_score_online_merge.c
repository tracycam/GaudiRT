// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Online Streaming Merge & Finalize for Unified MME-Tiled Paged Score Top-K:
//   row_lens   : {batch} INT32
//   req_rows   : {batch} INT32              (used when indirect != 0)
//   part_vals  : {k_aligned, num_splits, batch} FP32 (tile split partials, mode == 0)
//   part_idx   : {k_aligned, num_splits, batch} INT32
//   run_vals   : {k_aligned, 1, batch} FP32          (running SRAM Top-K state)
//   run_idx    : {k_aligned, 1, batch} INT32
//   out_vals   : {k, batch} FP32                     (final HBM outputs)
//   out_idx    : {k, batch} INT32
//
// Modes:
//   mode == 0: Merge tile `tile_idx` splits `0..num_splits-1` (plus prior `run` when
//              tile_idx > 0) in strictly ascending column order into `run` (or straight
//              into `out_vals/out_idx` when `direct_out != 0`).
//   mode == 1: Finalize copy `run` -> `out_vals/out_idx` for all non-fast scored rows.

#define ST_MAX_K_VECS   16
#define ST_MAX_BUF_VECS 64
#include "topk_stream_vlm.h"

void main(tensor row_lens, tensor req_rows,
          tensor part_vals, tensor part_idx,
          tensor run_vals, tensor run_idx,
          tensor out_vals, tensor out_idx,
          tensor tile_meta,
          int batch, int max_cols, int k, int num_splits,
          int tile_col0, int tile_idx, int has_row_lens, int indirect,
          int num_table_rows, int emit_vals, int emit_bmax,
          int mode, int direct_out, int use_compact) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int b_end = s_i32_min(end[0], batch);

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

  uint64 buf_val[ST_MAX_BUF_VECS];
  uint64 buf_idx[ST_MAX_BUF_VECS];
  uint64 tmp_val[ST_MAX_K_VECS];
  uint64 tmp_idx[ST_MAX_K_VECS];

  if (mode == 0 && use_compact != 0) {
    const int cid = beg[0];
    if (cid < 0 || cid >= 24) return;
    const int active_b = s_i32_ld_g(gen_addr((int5){0, tile_idx, 0, 0, 0}, tile_meta));
    const int dyn_splits = s_i32_ld_g(gen_addr((int5){1, tile_idx, 0, 0, 0}, tile_meta));
    if (active_b <= 0 || dyn_splits <= 1) return;

    for (int r = cid; r < active_b; r += 24) {
      const int orig_b = s_i32_ld_g(gen_addr((int5){2 + r, tile_idx, 0, 0, 0}, tile_meta));
      int buf_vecs = 0;
      int needs_final_prune = 0;
      uint64 thresh_k = (uint64)0xffffffffu;

      if (tile_idx > 0) {
        for (int bi = 0; bi < n_keep; ++bi) {
          const int c = bi << 6;
          if (s_i32_ld_g(gen_addr((int5){c, 0, orig_b, 0, 0}, run_idx)) < 0) break;
          const int5 rpos = {c, 0, orig_b, 0, 0};
          buf_val[buf_vecs] = v_u32_ld_tnsr_b(rpos, run_vals);
          buf_idx[buf_vecs] = v_u32_ld_tnsr_b(rpos, run_idx);
          ++buf_vecs;
        }
        if (buf_vecs > 0) needs_final_prune = 1;
      }

      const int wi_base = r * dyn_splits;
      for (int s = 0; s < dyn_splits; ++s) {
        const int wi = wi_base + s;
        if (s_i32_ld_g(gen_addr((int5){0, wi, 0, 0, 0}, part_idx)) < 0) continue;
        for (int bi = 0; bi < n_keep; ++bi) {
          const int c = bi << 6;
          if (bi > 0 && s_i32_ld_g(gen_addr((int5){c, wi, 0, 0, 0}, part_idx)) < 0) break;
          const int5 pos = {c, wi, 0, 0, 0};
          const uint64 pv = v_u32_ld_tnsr_b(pos, part_vals);
          const uint64 pi = v_u32_ld_tnsr_b(pos, part_idx);
          const uint64 pk = st_encode_f32_desc_u32(pv, (int64)pi);
          const uint64 keep = v_u32_sel_less_u32_b(pk, thresh_k, 1u, 0u);
          buf_val[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, pv, neg_inf_v);
          buf_idx[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, pi, neg_one_v);
          ++buf_vecs;
          needs_final_prune = 1;
          if (buf_vecs == ST_MAX_BUF_VECS) {
            thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                         tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
            buf_vecs = n_keep;
            needs_final_prune = 0;
          }
        }
      }

      if (buf_vecs > 0) {
        if (needs_final_prune != 0) {
          thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                       tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
        }
      } else {
        for (int bi = 0; bi < n_keep; ++bi) {
          buf_val[bi] = neg_inf_v;
          buf_idx[bi] = neg_one_v;
        }
      }

      for (int bi = 0; bi < n_keep; ++bi) {
        const int5 rpos = {bi << 6, 0, orig_b, 0, 0};
        v_u32_st_tnsr(rpos, run_vals, buf_val[bi]);
        v_u32_st_tnsr(rpos, run_idx, buf_idx[bi]);
      }
    }
    return;
  }

  for (int b = beg[0]; b < b_end; ++b) {
    int eff_len = max_cols;
    if (has_row_lens != 0) {
      eff_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
      eff_len = s_i32_min(max_cols, s_i32_max(0, eff_len));
    }
    if (indirect != 0) {
      const int req_r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, req_rows));
      if (req_r < 0 || req_r >= num_table_rows) eff_len = 0;
    }
    const int is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
    if (is_fast) continue;

    if (mode != 0) {
      // Finalize: copy SRAM `run` -> HBM `out_vals/out_idx`.
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (c >= k) break;
        const int rem = s_i32_min(64, k - c);
        const int5 spos = {c, 0, b, 0, 0};
        const int5 dpos = {c, b, 0, 0, 0};
        const uint64 pi = v_u32_ld_tnsr_b(spos, run_idx);
        if (rem == 64) {
          if (emit_vals != 0) {
            const uint64 pv = v_u32_ld_tnsr_b(spos, run_vals);
            v_u32_st_tnsr(dpos, out_vals, pv);
          }
          v_u32_st_tnsr(dpos, out_idx, pi);
        } else {
          if (emit_vals != 0) {
            const uint64 pv = v_u32_ld_tnsr_b(spos, run_vals);
            v_u32_st_tnsr_partial(dpos, out_vals, pv, (char)(rem - 1), 0);
          }
          v_u32_st_tnsr_partial(dpos, out_idx, pi, (char)(rem - 1), 0);
        }
      }
      continue;
    }

    // mode == 0: tile merge across splits 0..num_splits-1 (plus prior `run` if tile_idx > 0).
    if (tile_col0 >= eff_len) continue;

    int buf_vecs = 0;
    int needs_final_prune = 0;
    uint64 thresh_k = (uint64)0xffffffffu;

    if (tile_idx > 0) {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (s_i32_ld_g(gen_addr((int5){c, 0, b, 0, 0}, run_idx)) < 0) break;
        const int5 rpos = {c, 0, b, 0, 0};
        buf_val[buf_vecs] = v_u32_ld_tnsr_b(rpos, run_vals);
        buf_idx[buf_vecs] = v_u32_ld_tnsr_b(rpos, run_idx);
        ++buf_vecs;
      }
      if (buf_vecs > 0) needs_final_prune = 1;
    }

    for (int s = 0; s < num_splits; ++s) {
      if (s_i32_ld_g(gen_addr((int5){0, s, b, 0, 0}, part_idx)) < 0) continue;
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (bi > 0 && s_i32_ld_g(gen_addr((int5){c, s, b, 0, 0}, part_idx)) < 0) break;
        const int5 pos = {c, s, b, 0, 0};
        const uint64 pv = v_u32_ld_tnsr_b(pos, part_vals);
        const uint64 pi = v_u32_ld_tnsr_b(pos, part_idx);
        const uint64 pk = st_encode_f32_desc_u32(pv, (int64)pi);
        const uint64 keep = v_u32_sel_less_u32_b(pk, thresh_k, 1u, 0u);
        buf_val[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, pv, neg_inf_v);
        buf_idx[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, pi, neg_one_v);
        ++buf_vecs;
        needs_final_prune = 1;
        if (buf_vecs == ST_MAX_BUF_VECS) {
          thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                       tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
          buf_vecs = n_keep;
          needs_final_prune = 0;
        }
      }
    }

    if (buf_vecs > 0) {
      if (needs_final_prune != 0) {
        thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                     tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
      }
    } else {
      for (int bi = 0; bi < n_keep; ++bi) {
        buf_val[bi] = neg_inf_v;
        buf_idx[bi] = neg_one_v;
      }
    }

    if (direct_out != 0) {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (c >= k) break;
        const int rem = s_i32_min(64, k - c);
        const int5 dpos = {c, b, 0, 0, 0};
        if (rem == 64) {
          if (emit_vals != 0) v_u32_st_tnsr(dpos, out_vals, buf_val[bi]);
          v_u32_st_tnsr(dpos, out_idx, buf_idx[bi]);
        } else {
          if (emit_vals != 0) v_u32_st_tnsr_partial(dpos, out_vals, buf_val[bi], (char)(rem - 1), 0);
          v_u32_st_tnsr_partial(dpos, out_idx, buf_idx[bi], (char)(rem - 1), 0);
        }
      }
    } else {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int5 rpos = {bi << 6, 0, b, 0, 0};
        v_u32_st_tnsr(rpos, run_vals, buf_val[bi]);
        v_u32_st_tnsr(rpos, run_idx, buf_idx[bi]);
      }
    }
  }
}
