// SPDX-License-Identifier: Apache-2.0
// Single-pass EP token dispatch planner: computes exact per-rank unique token counts,
// exact per-rank valid (token, expert) pair counts, rank send offsets, and per-(token, rank)
// rank-local slot indices for deduplicated AllToAllV token dispatch.
//
// Inputs:
//   topk_ids      : [top_k, num_tokens] INT32 (global expert IDs in [0, num_experts), or <0 pad)
// Outputs:
//   send_meta     : [ep_size, 3] INT32
//                     row 0 = send_tok_counts[0..ep_size-1]
//                     row 1 = send_pair_counts[0..ep_size-1]
//                     row 2 = send_tok_offsets[0..ep_size-1] (exclusive prefix sum of row 0)
//   tok_rank_slot : [ep_size, num_tokens] INT32
//                     rank-local slot in [0, send_tok_counts[r]) if token hits rank r, else -1.
//
// Supports 1 <= ep_size <= 64, 1 <= top_k <= 64, 1 <= num_experts <= 2048 (num_experts % ep_size == 0).
void main(tensor topk_ids, tensor send_meta, tensor tok_rank_slot,
          int num_tokens, int num_experts, int ep_size, int local_experts, int recip_q20) {
  const int top_k = get_dim_size(topk_ids, 0);

  int tok_cnt[64];
  int pair_cnt[64];
  for (int r = 0; r < ep_size; ++r) {
    tok_cnt[r] = 0;
    pair_cnt[r] = 0;
  }

  const unsigned u_num_experts = (unsigned)num_experts;
  const unsigned u_recip = (unsigned)recip_q20;
  const int u_le = local_experts;

  for (int tok = 0; tok < num_tokens; ++tok) {
    unsigned mask_lo = 0u;
    unsigned mask_hi = 0u;
    int5 id_c = {0, tok, 0, 0, 0};
    for (int k = 0; k < top_k; ++k) {
      const int eid = s_i32_ld_g(gen_addr(id_c, topk_ids));
      id_c[0] += 1;
      if ((unsigned)eid < u_num_experts) {
        int r = (int)(((unsigned)eid * u_recip) >> 20);
        if ((r + 1) * u_le <= eid) ++r;
        if (r * u_le > eid) --r;
        pair_cnt[r] += 1;
        if (r < 32) {
          mask_lo |= (1u << (unsigned)r);
        } else {
          mask_hi |= (1u << (unsigned)(r - 32));
        }
      }
    }

    int5 sl_c = {0, tok, 0, 0, 0};
    for (int r = 0; r < ep_size; ++r) {
      const unsigned hit = (r < 32) ? ((mask_lo >> (unsigned)r) & 1u)
                                    : ((mask_hi >> (unsigned)(r - 32)) & 1u);
      int slot = -1;
      if (hit != 0u) {
        slot = tok_cnt[r];
        tok_cnt[r] = slot + 1;
      }
      s_i32_st_g(gen_addr(sl_c, tok_rank_slot), slot);
      sl_c[0] += 1;
    }
  }

  int off = 0;
  for (int r = 0; r < ep_size; ++r) {
    const int tc = tok_cnt[r];
    s_i32_st_g(gen_addr((int5){r, 0, 0, 0, 0}, send_meta), tc);
    s_i32_st_g(gen_addr((int5){r, 1, 0, 0, 0}, send_meta), pair_cnt[r]);
    s_i32_st_g(gen_addr((int5){r, 2, 0, 0, 0}, send_meta), off);
    off += tc;
  }
}
