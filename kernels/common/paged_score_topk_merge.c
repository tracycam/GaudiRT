// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Stage-2 Merge for Composable Paged Multi-Head Scoring Top-K:
//   part_vals  : {k_aligned, num_splits, batch} FP32  (SRAM partials from Stage 1)
//   part_idx   : {k_aligned, num_splits, batch} INT32 (logical cols, ascending per split, -1 pad)
//   out_vals   : {k, batch} FP32
//   out_idx    : {k, batch} INT32 (logical cols, ascending order, -1 pad)
//
// Streams splits 0 .. num_splits - 1 in ascending split order through `st_vlm_prune_topk`,
// preserving exact global ascending column order and deterministic smallest-index tie-breaking
// for arbitrary num_splits <= 24 and k <= 1024 using only 24 KiB VLM and 0 SFU LUTs.

#define ST_MAX_BUF_VECS 64
#include "topk_stream_vlm.h"

void main(tensor part_vals, tensor part_idx, tensor out_vals, tensor out_idx,
          int batch, int num_splits, int k) {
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
    int buf_vecs = 0;
    int non_empty_splits = 0;
    uint64 thresh_k = (uint64)0xffffffffu;

    for (int s = 0; s < num_splits; ++s) {
      // Stage 1 left-packs valid entries starting at lane 0, so lane 0 < 0 iff split is empty.
      if (s_i32_ld_g(gen_addr((int5){0, s, b, 0, 0}, part_idx)) < 0) continue;
      ++non_empty_splits;
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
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

    if (non_empty_splits == 0) {
      for (int bi = 0; bi < n_keep; ++bi) {
        buf_val[bi] = neg_inf_v;
        buf_idx[bi] = neg_one_v;
      }
    } else if (non_empty_splits > 1) {
      thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                   tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
    }

    for (int bi = 0; bi < n_keep; ++bi) {
      const int c = bi << 6;
      if (c >= k) break;
      const int rem = s_i32_min(64, k - c);
      const int5 pos = {c, b, 0, 0, 0};
      if (rem == 64) {
        v_u32_st_tnsr(pos, out_vals, buf_val[bi]);
        v_u32_st_tnsr(pos, out_idx,  buf_idx[bi]);
      } else {
        v_u32_st_tnsr_partial(pos, out_vals, buf_val[bi], (char)(rem - 1), 0);
        v_u32_st_tnsr_partial(pos, out_idx,  buf_idx[bi], (char)(rem - 1), 0);
      }
    }
  }
}
