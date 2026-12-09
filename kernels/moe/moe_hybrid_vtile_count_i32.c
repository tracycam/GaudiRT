// SPDX-License-Identifier: Apache-2.0
// Stage 1a (24-core vectorized, 0-LUT): Expert-partitioned token count into `mme_tok[0, le]`.
// Reads flat `topk_ids {total_pairs}` in 64-int vector chunks (~64 vector loads for T=512, K=8
// -> ~3 us on 24 cores!) and writes each expert's total hit count via a single 256B aligned
// vector store to its disjoint row in `mme_tok` (zero false sharing, overwritten by Stage 1c).
#include "tpc_math_safe.h"

void main(tensor topk_flat, tensor mme_tok,
          int local_begin, int local_experts) {
  const int total_pairs = get_dim_size(topk_flat, 0);
  const int wid = get_index_space_offset()[0];
  const int e_per_core = (local_experts + 23) / 24;
  const int e_beg = wid * e_per_core;
  const int e_end = s_i32_min(local_experts, e_beg + e_per_core);
  if (e_beg >= e_end) return;

  const int64 lane = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);

  for (int eb = e_beg; eb < e_end; eb += 8) {
    const int elen = s_i32_min(8, e_end - eb);
    const int64 g0 = (int64)(local_begin + eb + 0);
    const int64 g1 = (int64)(local_begin + eb + 1);
    const int64 g2 = (int64)(local_begin + eb + 2);
    const int64 g3 = (int64)(local_begin + eb + 3);
    const int64 g4 = (int64)(local_begin + eb + 4);
    const int64 g5 = (int64)(local_begin + eb + 5);
    const int64 g6 = (int64)(local_begin + eb + 6);
    const int64 g7 = (int64)(local_begin + eb + 7);

    int64 c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    int5 rp = {0, 0, 0, 0, 0};

    int p = 0;
    #pragma clang loop unroll(disable)
    for (; p + 64 <= total_pairs; p += 64) {
      const int64 v = v_i32_ld_tnsr_b(rp, topk_flat);
      rp[0] += 64;
      c0 += v_i32_sel_eq_i32_b(v, g0, 1, 0);
      c1 += v_i32_sel_eq_i32_b(v, g1, 1, 0);
      c2 += v_i32_sel_eq_i32_b(v, g2, 1, 0);
      c3 += v_i32_sel_eq_i32_b(v, g3, 1, 0);
      c4 += v_i32_sel_eq_i32_b(v, g4, 1, 0);
      c5 += v_i32_sel_eq_i32_b(v, g5, 1, 0);
      c6 += v_i32_sel_eq_i32_b(v, g6, 1, 0);
      c7 += v_i32_sel_eq_i32_b(v, g7, 1, 0);
    }
    if (p < total_pairs) {
      const int rem = total_pairs - p;
      const int64 raw = v_i32_ld_tnsr_b(rp, topk_flat);
      const int64 v = v_i32_sel_less_i32_b(lane, rem, raw, neg1);
      c0 += v_i32_sel_eq_i32_b(v, g0, 1, 0);
      c1 += v_i32_sel_eq_i32_b(v, g1, 1, 0);
      c2 += v_i32_sel_eq_i32_b(v, g2, 1, 0);
      c3 += v_i32_sel_eq_i32_b(v, g3, 1, 0);
      c4 += v_i32_sel_eq_i32_b(v, g4, 1, 0);
      c5 += v_i32_sel_eq_i32_b(v, g5, 1, 0);
      c6 += v_i32_sel_eq_i32_b(v, g6, 1, 0);
      c7 += v_i32_sel_eq_i32_b(v, g7, 1, 0);
    }

    if (elen > 0) v_i32_st_tnsr((int5){0, eb + 0, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c0));
    if (elen > 1) v_i32_st_tnsr((int5){0, eb + 1, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c1));
    if (elen > 2) v_i32_st_tnsr((int5){0, eb + 2, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c2));
    if (elen > 3) v_i32_st_tnsr((int5){0, eb + 3, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c3));
    if (elen > 4) v_i32_st_tnsr((int5){0, eb + 4, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c4));
    if (elen > 5) v_i32_st_tnsr((int5){0, eb + 5, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c5));
    if (elen > 6) v_i32_st_tnsr((int5){0, eb + 6, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c6));
    if (elen > 7) v_i32_st_tnsr((int5){0, eb + 7, 0, 0, 0}, mme_tok, v_i32_reduce_nolut_add(c7));
  }
}
