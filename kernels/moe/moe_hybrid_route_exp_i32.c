// SPDX-License-Identifier: Apache-2.0
// Stage 1a (24-core parallel, 0-LUT): Expert-partitioned Hybrid MME slot assignment.
// Each core owns a contiguous slice of local experts [e_beg .. e_end) and writes
// ONLY its own 256B-aligned rows in `mme_tok {mme_tok_stride, E_local}` (zero false sharing).
// Stores unique key `(tok << 6) | k` in slots [0..mme_cap-1] (-1 if unused) and total
// expert pair count `cnt` at `mme_tok[mme_cap, le]`.
void main(tensor topk_ids, tensor mme_tok,
          int local_begin, int local_experts, int mme_cap) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  const int wid = get_index_space_offset()[0];

  const int e_per_core = (local_experts + 23) / 24;
  const int e_beg = wid * e_per_core;
  const int e_end = s_i32_min(local_experts, e_beg + e_per_core);
  if (e_beg >= e_end) return;

  const int64 lane_ids = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);

  // Process owned experts in sub-batches of up to 8 so 8 x int64 slot vectors fit cleanly in VRF.
  for (int eb = e_beg; eb < e_end; eb += 8) {
    const int elen = s_i32_min(8, e_end - eb);
    const int base_gid = local_begin + eb;
    const unsigned u_elen = (unsigned)elen;

    int cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (mme_cap <= 64) {
      int64 v0 = neg1, v1 = neg1, v2 = neg1, v3 = neg1;
      int64 v4 = neg1, v5 = neg1, v6 = neg1, v7 = neg1;

      for (int tok = 0; tok < num_tokens; ++tok) {
        int5 rp = {0, tok, 0, 0, 0};
        for (int k = 0; k < top_k; ++k) {
          const int eid = s_i32_ld_g(gen_addr(rp, topk_ids));
          rp[0] += 1;
          const int el = eid - base_gid;
          if ((unsigned)el < u_elen) {
            const int s = cnt[el];
            cnt[el] = s + 1;
            if (s < mme_cap) {
              const int64 key_v = (int64)((tok << 6) | k);
              const int64 s_v = (int64)s;
              if (el == 0)      v0 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v0);
              else if (el == 1) v1 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v1);
              else if (el == 2) v2 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v2);
              else if (el == 3) v3 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v3);
              else if (el == 4) v4 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v4);
              else if (el == 5) v5 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v5);
              else if (el == 6) v6 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v6);
              else              v7 = v_i32_sel_eq_i32_b(lane_ids, s_v, key_v, v7);
            }
          }
        }
      }

      // Pure Tensor Store path (zero s_i32_st_g mixing on the same address / Pitfall #23):
      // when mme_cap < 64, fold cnt[el] into lane mme_cap of v_el and emit one 256B store;
      // when mme_cap == 64, lane 64 lies in the next 256B cacheline and uses partial Tensor Store.
      const int64 cap_v = (int64)mme_cap;
      if (mme_cap < 64) {
        if (elen > 0) {
          v0 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[0], v0);
          v_i32_st_tnsr((int5){0, eb + 0, 0, 0, 0}, mme_tok, v0);
        }
        if (elen > 1) {
          v1 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[1], v1);
          v_i32_st_tnsr((int5){0, eb + 1, 0, 0, 0}, mme_tok, v1);
        }
        if (elen > 2) {
          v2 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[2], v2);
          v_i32_st_tnsr((int5){0, eb + 2, 0, 0, 0}, mme_tok, v2);
        }
        if (elen > 3) {
          v3 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[3], v3);
          v_i32_st_tnsr((int5){0, eb + 3, 0, 0, 0}, mme_tok, v3);
        }
        if (elen > 4) {
          v4 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[4], v4);
          v_i32_st_tnsr((int5){0, eb + 4, 0, 0, 0}, mme_tok, v4);
        }
        if (elen > 5) {
          v5 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[5], v5);
          v_i32_st_tnsr((int5){0, eb + 5, 0, 0, 0}, mme_tok, v5);
        }
        if (elen > 6) {
          v6 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[6], v6);
          v_i32_st_tnsr((int5){0, eb + 6, 0, 0, 0}, mme_tok, v6);
        }
        if (elen > 7) {
          v7 = v_i32_sel_eq_i32_b(lane_ids, cap_v, (int64)cnt[7], v7);
          v_i32_st_tnsr((int5){0, eb + 7, 0, 0, 0}, mme_tok, v7);
        }
      } else {
        if (elen > 0) {
          v_i32_st_tnsr((int5){0, eb + 0, 0, 0, 0}, mme_tok, v0);
          v_i32_st_tnsr_partial((int5){64, eb + 0, 0, 0, 0}, mme_tok, (int64)cnt[0], 0, 0);
        }
        if (elen > 1) {
          v_i32_st_tnsr((int5){0, eb + 1, 0, 0, 0}, mme_tok, v1);
          v_i32_st_tnsr_partial((int5){64, eb + 1, 0, 0, 0}, mme_tok, (int64)cnt[1], 0, 0);
        }
        if (elen > 2) {
          v_i32_st_tnsr((int5){0, eb + 2, 0, 0, 0}, mme_tok, v2);
          v_i32_st_tnsr_partial((int5){64, eb + 2, 0, 0, 0}, mme_tok, (int64)cnt[2], 0, 0);
        }
        if (elen > 3) {
          v_i32_st_tnsr((int5){0, eb + 3, 0, 0, 0}, mme_tok, v3);
          v_i32_st_tnsr_partial((int5){64, eb + 3, 0, 0, 0}, mme_tok, (int64)cnt[3], 0, 0);
        }
        if (elen > 4) {
          v_i32_st_tnsr((int5){0, eb + 4, 0, 0, 0}, mme_tok, v4);
          v_i32_st_tnsr_partial((int5){64, eb + 4, 0, 0, 0}, mme_tok, (int64)cnt[4], 0, 0);
        }
        if (elen > 5) {
          v_i32_st_tnsr((int5){0, eb + 5, 0, 0, 0}, mme_tok, v5);
          v_i32_st_tnsr_partial((int5){64, eb + 5, 0, 0, 0}, mme_tok, (int64)cnt[5], 0, 0);
        }
        if (elen > 6) {
          v_i32_st_tnsr((int5){0, eb + 6, 0, 0, 0}, mme_tok, v6);
          v_i32_st_tnsr_partial((int5){64, eb + 6, 0, 0, 0}, mme_tok, (int64)cnt[6], 0, 0);
        }
        if (elen > 7) {
          v_i32_st_tnsr((int5){0, eb + 7, 0, 0, 0}, mme_tok, v7);
          v_i32_st_tnsr_partial((int5){64, eb + 7, 0, 0, 0}, mme_tok, (int64)cnt[7], 0, 0);
        }
      }
    } else {
      // General path for mme_cap > 64: pure scalar s_i32_st_g (no v_i32_st_tnsr mixing on
      // the same address; every slot in [0..mme_cap] is written exactly once).
      for (int tok = 0; tok < num_tokens; ++tok) {
        int5 rp = {0, tok, 0, 0, 0};
        for (int k = 0; k < top_k; ++k) {
          const int eid = s_i32_ld_g(gen_addr(rp, topk_ids));
          rp[0] += 1;
          const int el = eid - base_gid;
          if ((unsigned)el < u_elen) {
            const int s = cnt[el];
            cnt[el] = s + 1;
            if (s < mme_cap) {
              s_i32_st_g(gen_addr((int5){s, eb + el, 0, 0, 0}, mme_tok), (tok << 6) | k);
            }
          }
        }
      }
      for (int el = 0; el < elen; ++el) {
        const int filled = s_i32_min(cnt[el], mme_cap);
        for (int s = filled; s < mme_cap; ++s) {
          s_i32_st_g(gen_addr((int5){s, eb + el, 0, 0, 0}, mme_tok), -1);
        }
        s_i32_st_g(gen_addr((int5){mme_cap, eb + el, 0, 0, 0}, mme_tok), cnt[el]);
      }
    }
  }
}
