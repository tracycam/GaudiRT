// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Stage-2 Merge for Composable Paged Multi-Head Scoring Top-K:
//   part_vals  : {k_aligned, num_splits, batch} FP32  (SRAM partials from Stage 1)
//   part_idx   : {k_aligned, num_splits, batch} INT32 (logical cols, ascending per split, -1 pad)
//   out_vals   : {k, batch} FP32
//   out_idx    : {k, batch} INT32 (logical cols, ascending order, -1 pad)
//
// Streams splits 0 .. num_splits - 1 in ascending split order through `st_vlm_prune_topk`,
// preserving exact global ascending column order and deterministic smallest-index tie-breaking
// for arbitrary num_splits <= 24 and k <= 2048 using 52 KiB VLM (12 KiB spill headroom) and 0 LUTs.

#define ST_MAX_K_VECS   32
#define ST_MAX_BUF_VECS 48
#include "topk_stream_vlm.h"

void main(tensor part_vals, tensor part_idx, tensor out_vals, tensor out_idx,
          int batch, int num_splits, int k, int emit_vals) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int b_end = s_i32_min(end[0], batch);

  const int n_keep = (k + 63) >> 6;
  const int cap_vecs = ST_MAX_BUF_VECS;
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

  for (int b = beg[0]; b < b_end; ++b) {
    // Fast pre-scan over SRAM split headers: Stage 1 left-packs valid entries starting at lane 0,
    // so lane 0 < 0 iff split is empty. When <= 1 split is non-empty (e.g., short-circuit or
    // empty row), bypass all radix-select and key encoding completely.
    int non_empty_splits = 0;
    int first_s = -1;
    for (int s = 0; s < num_splits; ++s) {
      if (s_i32_ld_g(gen_addr((int5){0, s, b, 0, 0}, part_idx)) >= 0) {
        if (first_s < 0) first_s = s;
        ++non_empty_splits;
      }
    }

    if (non_empty_splits == 0) {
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

    if (non_empty_splits == 1) {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (c >= k) break;
        const int rem = s_i32_min(64, k - c);
        const int5 spos = {c, first_s, b, 0, 0};
        const int5 dpos = {c, b, 0, 0, 0};
        const uint64 pi = v_u32_ld_tnsr_b(spos, part_idx);
        if (rem == 64) {
          if (emit_vals != 0) {
            const uint64 pv = v_u32_ld_tnsr_b(spos, part_vals);
            v_u32_st_tnsr(dpos, out_vals, pv);
          }
          v_u32_st_tnsr(dpos, out_idx, pi);
        } else {
          if (emit_vals != 0) {
            const uint64 pv = v_u32_ld_tnsr_b(spos, part_vals);
            v_u32_st_tnsr_partial(dpos, out_vals, pv, (char)(rem - 1), 0);
          }
          v_u32_st_tnsr_partial(dpos, out_idx, pi, (char)(rem - 1), 0);
        }
      }
      continue;
    }

    int buf_vecs = 0;
    uint64 thresh_k = (uint64)0xffffffffu;

    for (int s = first_s; s < num_splits; ++s) {
      if (s_i32_ld_g(gen_addr((int5){0, s, b, 0, 0}, part_idx)) < 0) continue;
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        // Stage 1 left-packs valid entries per split; lane 0 < 0 ends this split cleanly.
        if (bi > 0 && s_i32_ld_g(gen_addr((int5){c, s, b, 0, 0}, part_idx)) < 0) break;
        const int5 pos = {c, s, b, 0, 0};
        const uint64 pv = v_u32_ld_tnsr_b(pos, part_vals);
        const uint64 pi = v_u32_ld_tnsr_b(pos, part_idx);
        const uint64 pk = st_encode_f32_desc_u32(pv, (int64)pi);
        const uint64 keep = v_u32_sel_less_u32_b(pk, thresh_k, 1u, 0u);
        buf_val[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, pv, neg_inf_v);
        buf_idx[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, pi, neg_one_v);
        ++buf_vecs;
        if (buf_vecs == cap_vecs) {
          thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                       tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
          buf_vecs = n_keep;
        }
      }
    }

    thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                 tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);

    for (int bi = 0; bi < n_keep; ++bi) {
      const int c = bi << 6;
      if (c >= k) break;
      const int rem = s_i32_min(64, k - c);
      const int5 pos = {c, b, 0, 0, 0};
      if (rem == 64) {
        if (emit_vals != 0) v_u32_st_tnsr(pos, out_vals, buf_val[bi]);
        v_u32_st_tnsr(pos, out_idx, buf_idx[bi]);
      } else {
        if (emit_vals != 0) v_u32_st_tnsr_partial(pos, out_vals, buf_val[bi], (char)(rem - 1), 0);
        v_u32_st_tnsr_partial(pos, out_idx, buf_idx[bi], (char)(rem - 1), 0);
      }
    }
  }
}
