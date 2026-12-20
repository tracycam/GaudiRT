// SPDX-License-Identifier: Apache-2.0
// Stage 1d (24-core parallel, 0-LUT): Token-partitioned MME slot lookup & pair_map init.
// Each core owns disjoint tokens and writes 256B-aligned rows {64, T} of `mme_pair_slot` and
// `ovf_pair_map` via single vector stores (zero L1D false sharing).
// In MOE_PAIR_MAP_VTILE mode (for E <= 512), reads per-core exclusive prefix offsets `part_off`
// from Stage 1b and computes exact virtual-tile slot indices in O(1) per pair (zero mme_tok scan,
// zero division inside the token loop!).
#include "tpc_math_safe.h"

void main(tensor topk_ids, tensor mme_tok,
#ifdef MOE_PAIR_MAP_VTILE
          tensor part_off, tensor exp_plan,
#endif
          tensor mme_pair_slot, tensor ovf_pair_map,
          int local_begin, int local_experts, int mme_cap
#ifdef MOE_PAIR_MAP_VTILE
          , int init_ovf_map, int valid_tokens
#endif
          ) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int raw_T = get_dim_size(topk_ids, 1);
#ifdef MOE_PAIR_MAP_VTILE
  const int num_tokens = (valid_tokens > 0 && valid_tokens < raw_T) ? valid_tokens : raw_T;
#else
  const int num_tokens = raw_T;
#endif
  const unsigned u_local_experts = (unsigned)local_experts;
  const int64 lane_ids = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);

#ifdef MOE_PAIR_MAP_VTILE
  // Exact same 24-core [t_beg..t_end) token partition as Stage 1a (vtile_count).
  const int wid = get_index_space_offset()[0];
  const int t_per_core = (num_tokens + 23) / 24;
  const int t_beg = wid * t_per_core;
  const int t_end = s_i32_min(num_tokens, t_beg + t_per_core);
  if (t_beg >= t_end) return;

  if (local_experts <= 512) {
    int cur_ti[512];
    int cur_s[512];
    int exp_p0[512];
    int exp_p1[512];

    int cap_shift = -1;
    if ((mme_cap & (mme_cap - 1)) == 0) {
      cap_shift = 0;
      int tmp = mme_cap;
      while (tmp > 1) { tmp >>= 1; cap_shift += 1; }
    }
    const int cap_mask = mme_cap - 1;

    for (int e = 0; e < local_experts; ++e) {
      int pos = s_i32_ld_g(gen_addr((int5){e, wid, 0, 0, 0}, part_off));
      if (cap_shift >= 0) {
        cur_ti[e] = pos >> cap_shift;
        cur_s[e]  = pos & cap_mask;
      } else {
        int ti = 0;
        while (pos >= mme_cap) { pos -= mme_cap; ti += 1; }
        cur_ti[e] = ti;
        cur_s[e]  = pos;
      }
      exp_p0[e] = s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, exp_plan));
      exp_p1[e] = s_i32_ld_g(gen_addr((int5){1, e, 0, 0, 0}, exp_plan));
    }

    #define MAP_EID_O1(eid_val, k_idx)                                                            \
      do {                                                                                        \
        const int _le = (eid_val) - local_begin;                                                  \
        if ((unsigned)_le < u_local_experts) {                                                    \
          const int _ti = cur_ti[_le];                                                            \
          const int _s  = cur_s[_le];                                                             \
          const int _sn = _s + 1;                                                                 \
          if (_sn == mme_cap) { cur_s[_le] = 0; cur_ti[_le] = _ti + 1; }                          \
          else                { cur_s[_le] = _sn; }                                               \
          const int _p0 = exp_p0[_le];                                                            \
          const int _rv = exp_p1[_le];                                                            \
          const int _fc = (int)((unsigned)_p0 >> 16);                                             \
          const int _mt = _fc + (_rv >= 0 ? 1 : 0);                                               \
          if (_ti < _mt) {                                                                        \
            const int _dv = (_ti < _fc) ? ((_p0 & 0xFFFF) + _ti) : _rv;                           \
            v_slots = v_i32_sel_eq_i32_b(lane_ids, (int64)(k_idx),                                \
                                         (int64)(_dv * mme_cap + _s), v_slots);                   \
          }                                                                                       \
        }                                                                                         \
      } while (0)

    if (top_k == 8) {
      for (int tok = t_beg; tok < t_end; ++tok) {
        int64 v_slots = neg1;
        const int e0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, topk_ids));
        const int e1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, topk_ids));
        const int e2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, topk_ids));
        const int e3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, topk_ids));
        const int e4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, topk_ids));
        const int e5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, topk_ids));
        const int e6 = s_i32_ld_g(gen_addr((int5){6, tok, 0, 0, 0}, topk_ids));
        const int e7 = s_i32_ld_g(gen_addr((int5){7, tok, 0, 0, 0}, topk_ids));
        MAP_EID_O1(e0, 0); MAP_EID_O1(e1, 1); MAP_EID_O1(e2, 2); MAP_EID_O1(e3, 3);
        MAP_EID_O1(e4, 4); MAP_EID_O1(e5, 5); MAP_EID_O1(e6, 6); MAP_EID_O1(e7, 7);
        v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, mme_pair_slot, v_slots);
        if (init_ovf_map != 0) {
          v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, ovf_pair_map, neg1);
        }
      }
    } else {
      for (int tok = t_beg; tok < t_end; ++tok) {
        int64 v_slots = neg1;
        int k = 0;
        for (; k + 4 <= top_k; k += 4) {
          const int e0 = s_i32_ld_g(gen_addr((int5){k + 0, tok, 0, 0, 0}, topk_ids));
          const int e1 = s_i32_ld_g(gen_addr((int5){k + 1, tok, 0, 0, 0}, topk_ids));
          const int e2 = s_i32_ld_g(gen_addr((int5){k + 2, tok, 0, 0, 0}, topk_ids));
          const int e3 = s_i32_ld_g(gen_addr((int5){k + 3, tok, 0, 0, 0}, topk_ids));
          MAP_EID_O1(e0, k + 0); MAP_EID_O1(e1, k + 1);
          MAP_EID_O1(e2, k + 2); MAP_EID_O1(e3, k + 3);
        }
        for (; k < top_k; ++k) {
          const int e0 = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
          MAP_EID_O1(e0, k);
        }
        v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, mme_pair_slot, v_slots);
        if (init_ovf_map != 0) {
          v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, ovf_pair_map, neg1);
        }
      }
    }
    #undef MAP_EID_O1
    return;
  }

  // Fallback for E > 512 (Stage 1b assigns <= 1 tile per active expert in exp_plan[1, le]).
  const int64 cap_v = (int64)mme_cap;
  for (int tok = t_beg; tok < t_end; ++tok) {
    int64 v_slots = neg1;
    for (int k = 0; k < top_k; ++k) {
      const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
      const int le = eid - local_begin;
      if ((unsigned)le < u_local_experts) {
        const int rem_v = s_i32_ld_g(gen_addr((int5){1, le, 0, 0, 0}, exp_plan));
        if (rem_v >= 0) {
          const int64 key_v = (int64)((tok << 6) | k);
          int64 found_v = cap_v;
          for (int s0 = 0; s0 < mme_cap; s0 += 64) {
            int64 v = v_i32_ld_tnsr_b((int5){s0, rem_v, 0, 0, 0}, mme_tok);
            int64 m = v_i32_sel_eq_i32_b(v, key_v, lane_ids + (int64)s0, cap_v);
            found_v = v_i32_min_b(found_v, v_i32_reduce_nolut_min(m));
          }
          int64 slot_val = v_i32_sel_less_i32_b(found_v, cap_v,
                                                (int64)(rem_v * mme_cap) + found_v, neg1);
          v_slots = v_i32_sel_eq_i32_b(lane_ids, (int64)k, slot_val, v_slots);
        }
      }
    }
    v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, mme_pair_slot, v_slots);
    if (init_ovf_map != 0) {
      v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, ovf_pair_map, neg1);
    }
  }
#else
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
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
        int64 found_v = cap_v;
        for (int s0 = 0; s0 < mme_cap; s0 += 64) {
          int64 v = v_i32_ld_tnsr_b((int5){s0, le, 0, 0, 0}, mme_tok);
          int64 m = v_i32_sel_eq_i32_b(v, key_v, lane_ids + (int64)s0, cap_v);
          found_v = v_i32_min_b(found_v, v_i32_reduce_nolut_min(m));
        }
        int64 slot_val = v_i32_sel_less_i32_b(found_v, cap_v,
                                              (int64)(le * mme_cap) + found_v, neg1);
        v_slots = v_i32_sel_eq_i32_b(lane_ids, (int64)k, slot_val, v_slots);
      }
    }

    // 2 single 256B vector stores per token (zero scalar store stalls, zero false sharing)!
    v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, mme_pair_slot, v_slots);
    v_i32_st_tnsr((int5){0, tok, 0, 0, 0}, ovf_pair_map, neg1);
  }
#endif
}
