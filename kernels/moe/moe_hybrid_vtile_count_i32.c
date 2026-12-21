// SPDX-License-Identifier: Apache-2.0
// Stage 1a (24-core cacheline-aligned token-partitioned radix bucketizer, 0-LUT):
// Each core `wid` owns disjoint cacheline-aligned tokens [t_beg..t_end) matching Stage 1d
// (compact power-of-2 pair_stride in Hot SRAM), counts per-expert hits into `part_cnt`,
// records local bucket offsets in `part_loc`, and scatters `(tok << 6) | k` keys into its
// own disjoint row `part_keys {k_stride, 24}` from 1-cycle SLM hit cache (single HBM pass!).
#define VTILE_SLM_HIT_CAP 1024

void main(tensor topk_ids, tensor part_cnt, tensor part_loc, tensor part_keys,
          int local_begin, int local_experts, int valid_tokens) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int raw_T = get_dim_size(topk_ids, 1);
  const int num_tokens = (valid_tokens > 0 && valid_tokens < raw_T) ? valid_tokens : raw_T;
  const int wid = get_index_space_offset()[0];

  int k_shift = 0;
  while ((1 << k_shift) < top_k) ++k_shift;
  const int cl_shift = 6 - k_shift;
  const int toks_per_cl = 1 << cl_shift;
  const int n_cl = (num_tokens + toks_per_cl - 1) >> cl_shift;
  const int cl_per_core = (n_cl + 23) / 24;
  const int t_beg = (wid * cl_per_core) << cl_shift;
  const int t_end = s_i32_min(num_tokens, ((wid + 1) * cl_per_core) << cl_shift);

  int lcnt[512];
  int loc_off[512];
  int hit_le[VTILE_SLM_HIT_CAP];
  int hit_key[VTILE_SLM_HIT_CAP];
  int core_total = 0;

  // Unified chunked SLM loop supports any local_experts <= 2048 within 12 KiB SLM.
  for (int eb = 0; eb < local_experts; eb += 512) {
    const int elen = s_i32_min(512, local_experts - eb);
    const int base_gid = local_begin + eb;
    const unsigned u_elen = (unsigned)elen;

    for (int e = 0; e < elen; ++e) lcnt[e] = 0;

    // Pass 1: single HBM scan over [t_beg..t_end), counting hits & caching local hits in SLM.
    int n_cached = 0;
    int cache_ovf = 0;
    #define RECORD_LOCAL(el_val, tok_val, k_idx)                                                \
      do {                                                                                      \
        if ((unsigned)(el_val) < u_elen) {                                                      \
          lcnt[(el_val)] += 1;                                                                  \
          if (n_cached < VTILE_SLM_HIT_CAP) {                                                   \
            hit_le[n_cached] = (el_val);                                                        \
            hit_key[n_cached] = ((tok_val) << 6) | (k_idx);                                     \
            n_cached += 1;                                                                      \
          } else {                                                                              \
            cache_ovf = 1;                                                                      \
          }                                                                                     \
        }                                                                                       \
      } while (0)

    if (t_beg < t_end) {
      for (int tok = t_beg; tok < t_end; ++tok) {
        int k = 0;
        for (; k + 4 <= top_k; k += 4) {
          const int e0 = s_i32_ld_g(gen_addr((int5){k + 0, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e1 = s_i32_ld_g(gen_addr((int5){k + 1, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e2 = s_i32_ld_g(gen_addr((int5){k + 2, tok, 0, 0, 0}, topk_ids)) - base_gid;
          const int e3 = s_i32_ld_g(gen_addr((int5){k + 3, tok, 0, 0, 0}, topk_ids)) - base_gid;
          RECORD_LOCAL(e0, tok, k + 0);
          RECORD_LOCAL(e1, tok, k + 1);
          RECORD_LOCAL(e2, tok, k + 2);
          RECORD_LOCAL(e3, tok, k + 3);
        }
        for (; k < top_k; ++k) {
          const int e0 = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids)) - base_gid;
          RECORD_LOCAL(e0, tok, k);
        }
      }
    }
    #undef RECORD_LOCAL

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
      if (!cache_ovf) {
        for (int i = 0; i < n_cached; ++i) {
          const int el = hit_le[i];
          s_i32_st_g(gen_addr((int5){loc_off[el]++, wid, 0, 0, 0}, part_keys), hit_key[i]);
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
