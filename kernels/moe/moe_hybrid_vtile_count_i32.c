// SPDX-License-Identifier: Apache-2.0
// Stage 1a (24-core token-partitioned radix bucketizer, 0-LUT):
// Each core `wid` owns disjoint tokens [t_beg..t_end) (~T/24 tokens), counts per-expert hits
// into `part_cnt {e_stride, 24}`, records local bucket start offsets in `part_loc {e_stride, 24}`,
// and scatters `(tok << 6) | k` keys into its own disjoint row `part_keys {k_stride, 24}`!
// Total work across all 24 cores is O(P) instead of O(24 * P), with strictly 256B-aligned
// per-core rows -> zero cross-core L1D coherence hazards!
void main(tensor topk_ids, tensor part_cnt, tensor part_loc, tensor part_keys,
          int local_begin, int local_experts, int valid_tokens) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int raw_T = get_dim_size(topk_ids, 1);
  const int num_tokens = (valid_tokens > 0 && valid_tokens < raw_T) ? valid_tokens : raw_T;
  const int wid = get_index_space_offset()[0];
  const int t_per_core = (num_tokens + 23) / 24;
  const int t_beg = wid * t_per_core;
  const int t_end = s_i32_min(num_tokens, t_beg + t_per_core);

  int lcnt[512];
  int loc_off[512];
  int core_total = 0;

  // Unified chunked SLM loop supports any local_experts <= 2048 with 4 KiB SLM.
  for (int eb = 0; eb < local_experts; eb += 512) {
    const int elen = s_i32_min(512, local_experts - eb);
    const int base_gid = local_begin + eb;
    const unsigned u_elen = (unsigned)elen;

    for (int e = 0; e < elen; ++e) lcnt[e] = 0;

    // Pass 1: count local expert hits across [t_beg..t_end) (8-way overlapped loads for K==8)
    if (t_beg < t_end) {
      if (top_k == 8) {
        for (int tok = t_beg; tok < t_end; ++tok) {
          const int e0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e6 = s_i32_ld_g(gen_addr((int5){6, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e7 = s_i32_ld_g(gen_addr((int5){7, tok, 0, 0, 0}, topk_ids)) - base_gid;
          if ((unsigned)e0 < u_elen) lcnt[e0] += 1;
          if ((unsigned)e1 < u_elen) lcnt[e1] += 1;
          if ((unsigned)e2 < u_elen) lcnt[e2] += 1;
          if ((unsigned)e3 < u_elen) lcnt[e3] += 1;
          if ((unsigned)e4 < u_elen) lcnt[e4] += 1;
          if ((unsigned)e5 < u_elen) lcnt[e5] += 1;
          if ((unsigned)e6 < u_elen) lcnt[e6] += 1;
          if ((unsigned)e7 < u_elen) lcnt[e7] += 1;
        }
      } else {
        for (int tok = t_beg; tok < t_end; ++tok) {
          int k = 0;
          for (; k + 4 <= top_k; k += 4) {
            const int e0 = s_i32_ld_g(gen_addr((int5){k + 0, tok, 0, 0, 0}, topk_ids)) - base_gid;
            const int e1 = s_i32_ld_g(gen_addr((int5){k + 1, tok, 0, 0, 0}, topk_ids)) - base_gid;
            const int e2 = s_i32_ld_g(gen_addr((int5){k + 2, tok, 0, 0, 0}, topk_ids)) - base_gid;
            const int e3 = s_i32_ld_g(gen_addr((int5){k + 3, tok, 0, 0, 0}, topk_ids)) - base_gid;
            if ((unsigned)e0 < u_elen) lcnt[e0] += 1;
            if ((unsigned)e1 < u_elen) lcnt[e1] += 1;
            if ((unsigned)e2 < u_elen) lcnt[e2] += 1;
            if ((unsigned)e3 < u_elen) lcnt[e3] += 1;
          }
          for (; k < top_k; ++k) {
            const int e0 = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids)) - base_gid;
            if ((unsigned)e0 < u_elen) lcnt[e0] += 1;
          }
        }
      }
    }

    // Write disjoint 256B-aligned row `wid` of part_cnt & part_loc; compute local bucket cursors.
    int chunk_hits = 0;
    for (int e = 0; e < elen; ++e) {
      const int c = lcnt[e];
      loc_off[e] = core_total;
      s_i32_st_g(gen_addr((int5){eb + e, wid, 0, 0, 0}, part_cnt), c);
      s_i32_st_g(gen_addr((int5){eb + e, wid, 0, 0, 0}, part_loc), core_total);
      core_total += c;
      chunk_hits += c;
    }

    // Pass 2: scatter this core's hits into its own disjoint bucket row `part_keys[:, wid]`.
    if (chunk_hits > 0 && t_beg < t_end) {
      if (top_k == 8) {
        for (int tok = t_beg; tok < t_end; ++tok) {
          const int e0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e6 = s_i32_ld_g(gen_addr((int5){6, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e7 = s_i32_ld_g(gen_addr((int5){7, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int tb = tok << 6;
          if ((unsigned)e0 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e0]++, wid, 0, 0, 0}, part_keys), tb | 0); }
          if ((unsigned)e1 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e1]++, wid, 0, 0, 0}, part_keys), tb | 1); }
          if ((unsigned)e2 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e2]++, wid, 0, 0, 0}, part_keys), tb | 2); }
          if ((unsigned)e3 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e3]++, wid, 0, 0, 0}, part_keys), tb | 3); }
          if ((unsigned)e4 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e4]++, wid, 0, 0, 0}, part_keys), tb | 4); }
          if ((unsigned)e5 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e5]++, wid, 0, 0, 0}, part_keys), tb | 5); }
          if ((unsigned)e6 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e6]++, wid, 0, 0, 0}, part_keys), tb | 6); }
          if ((unsigned)e7 < u_elen) { s_i32_st_g(gen_addr((int5){loc_off[e7]++, wid, 0, 0, 0}, part_keys), tb | 7); }
        }
      } else {
        for (int tok = t_beg; tok < t_end; ++tok) {
          const int tb = tok << 6;
          for (int k = 0; k < top_k; ++k) {
            const int el = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids)) - base_gid;
            if ((unsigned)el < u_elen) {
              s_i32_st_g(gen_addr((int5){loc_off[el]++, wid, 0, 0, 0}, part_keys), tb | k);
            }
          }
        }
      }
    }
  }
}
