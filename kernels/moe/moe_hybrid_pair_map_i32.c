// SPDX-License-Identifier: Apache-2.0
// Stage 1b (24-core parallel, 0-LUT): Token-partitioned MME slot lookup & pair_map init.
// Each core owns disjoint tokens [beg[0]..end[0]) and writes 256B-aligned rows
// {64, T} of `mme_pair_slot` and `ovf_pair_map` via single vector stores (zero false sharing).
#include "tpc_math_safe.h"

void main(tensor topk_ids, tensor mme_tok,
#ifdef MOE_PAIR_MAP_VTILE
          tensor exp_plan,
#endif
          tensor mme_pair_slot, tensor ovf_pair_map,
          int local_begin, int local_experts, int mme_cap) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  const unsigned u_local_experts = (unsigned)local_experts;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const int64 lane_ids = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);
  const int64 cap_v = (int64)mme_cap;

  for (int tok = beg[0]; tok < end[0]; ++tok) {
    if (tok >= num_tokens) break;
    int64 v_slots = neg1;
    int5 rp = {0, tok, 0, 0, 0};

    for (int k = 0; k < top_k; ++k) {
      const int eid = s_i32_ld_g(gen_addr(rp, topk_ids));
      rp[0] += 1;
      const int le = eid - local_begin;
      if ((unsigned)le < u_local_experts) {
        const int64 key_v = (int64)((tok << 6) | k);
#ifdef MOE_PAIR_MAP_VTILE
        const int packed   = s_i32_ld_g(gen_addr((int5){0, le, 0, 0, 0}, exp_plan));
        const int rem_v    = s_i32_ld_g(gen_addr((int5){1, le, 0, 0, 0}, exp_plan));
        const int full_v0  = packed & 0xFFFF;
        const int full_cnt = (int)((unsigned)packed >> 16);
        int64 slot_val = neg1;
        for (int ti = 0; ti < full_cnt; ++ti) {
          const int dv = full_v0 + ti;
          int64 found_v = cap_v;
          for (int s0 = 0; s0 < mme_cap; s0 += 64) {
            int64 v = v_i32_ld_tnsr_b((int5){s0, dv, 0, 0, 0}, mme_tok);
            int64 m = v_i32_sel_eq_i32_b(v, key_v, lane_ids + (int64)s0, cap_v);
            found_v = v_i32_min_b(found_v, v_i32_reduce_nolut_min(m));
          }
          slot_val = v_i32_sel_less_i32_b(found_v, cap_v,
                                          (int64)(dv * mme_cap) + found_v, slot_val);
        }
        if (rem_v >= 0) {
          int64 found_v = cap_v;
          for (int s0 = 0; s0 < mme_cap; s0 += 64) {
            int64 v = v_i32_ld_tnsr_b((int5){s0, rem_v, 0, 0, 0}, mme_tok);
            int64 m = v_i32_sel_eq_i32_b(v, key_v, lane_ids + (int64)s0, cap_v);
            found_v = v_i32_min_b(found_v, v_i32_reduce_nolut_min(m));
          }
          slot_val = v_i32_sel_less_i32_b(found_v, cap_v,
                                          (int64)(rem_v * mme_cap) + found_v, slot_val);
        }
#else
        int64 found_v = cap_v;
        for (int s0 = 0; s0 < mme_cap; s0 += 64) {
          int64 v = v_i32_ld_tnsr_b((int5){s0, le, 0, 0, 0}, mme_tok);
          int64 m = v_i32_sel_eq_i32_b(v, key_v, lane_ids + (int64)s0, cap_v);
          found_v = v_i32_min_b(found_v, v_i32_reduce_nolut_min(m));
        }
        int64 slot_val = v_i32_sel_less_i32_b(found_v, cap_v,
                                              (int64)(le * mme_cap) + found_v, neg1);
#endif
        v_slots = v_i32_sel_eq_i32_b(lane_ids, (int64)k, slot_val, v_slots);
      }
    }

    // 2 single 256B vector stores per token (zero scalar store stalls, zero false sharing)!
    v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, mme_pair_slot, v_slots);
    v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, ovf_pair_map, neg1);
  }
}
