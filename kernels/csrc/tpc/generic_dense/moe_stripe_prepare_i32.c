// SPDX-License-Identifier: Apache-2.0
// 24-core SPU-SLM token-stripe histogram builder (zero global RMWs, zero linked lists).
void main(tensor topk_ids, tensor stripe_counts,
          int local_begin, int local_experts, int num_stripes) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int s = begin[0]; s < end[0]; ++s) {
    if (s >= num_stripes) continue;
    int tok0 = 0;
    int tok1 = num_tokens;
    if (num_stripes > 1) {
      const int total_blk64 = (num_tokens + 63) >> 6;
      const int blk_per_s = (total_blk64 + num_stripes - 1) / num_stripes;
      tok0 = s * blk_per_s * 64;
      tok1 = s_i32_min(num_tokens, (s + 1) * blk_per_s * 64);
    }

    for (int eb0 = 0; eb0 < local_experts; eb0 += 512) {
      const int eb_len = s_i32_min(512, local_experts - eb0);
      int l_counts[512];
      for (int e = 0; e < eb_len; ++e) {
        l_counts[e] = 0;
      }
      const int lo = local_begin + eb0;
      const int hi = lo + eb_len;
      for (int tok = tok0; tok < tok1; ++tok) {
        for (int k = 0; k < top_k; ++k) {
          const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
          if (eid >= lo && eid < hi) {
            l_counts[eid - lo] += 1;
          }
        }
      }
      for (int e = 0; e < eb_len; ++e) {
        s_i32_st_g(gen_addr((int5){eb0 + e, s, 0, 0, 0}, stripe_counts), l_counts[e]);
      }
    }
  }
}
