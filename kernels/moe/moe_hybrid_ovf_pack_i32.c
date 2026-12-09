// SPDX-License-Identifier: Apache-2.0
// Stage 1c (1-core fast-exit, 0-LUT): Packs ONLY overflow pairs (cnt[le] > mme_cap)
// into compact `ovf_group_meta` + `ovf_pair_map` for zero-drop Phase 3 VPU fallback.
// When no expert exceeded `mme_cap`, exits in ~2 us (128 SRAM count reads + 2 stores).
void main(tensor topk_ids, tensor mme_tok, tensor mme_pair_slot,
          tensor scratch, tensor ovf_group_meta, tensor ovf_pair_map,
          int local_begin, int local_experts, int mme_cap) {
  // Fast check: did ANY local expert overflow into Phase 3?
  //   - Standard mode: scan mme_tok[mme_cap, le] > mme_cap
  //   - Virtual-tile mode (MOE_OVF_VTILE): `mme_tok` parameter receives `mme_tile_exp` where
  //     index [local_experts] holds precomputed `any_ovf` flag -> 1-read instant exit (~0.5 us)!
#ifdef MOE_OVF_VTILE
  const int v_max = get_dim_size(mme_tok, 0) - 2;
  const int any_ovf = s_i32_ld_g(gen_addr((int5){v_max, 0, 0, 0, 0}, mme_tok));
#else
  int any_ovf = 0;
  for (int le = 0; le < local_experts; ++le) {
    const int c = s_i32_ld_g(gen_addr((int5){mme_cap, le, 0, 0, 0}, mme_tok));
    if (c > mme_cap) {
      any_ovf = 1;
      break;
    }
  }
#endif
  if (!any_ovf) {
    s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, ovf_group_meta), 1);
    s_i32_st_g(gen_addr((int5){63, 0, 0, 0, 0}, ovf_group_meta), 0);
    return;
  }

  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  const int max_groups = get_dim_size(ovf_group_meta, 1);
  const int max_pairs = top_k * num_tokens;
  const unsigned u_local_experts = (unsigned)local_experts;

  const int head_base = 0;
  const int next_base = local_experts;
  const int tok_base  = local_experts + max_pairs;
  const int slot_base = local_experts + 2 * max_pairs;

  for (int e = 0; e < local_experts; ++e) {
    s_i32_st_g(gen_addr((int5){head_base + e, 0, 0, 0, 0}, scratch), -1);
  }

  int ovf_cnt = 0;
  for (int tok = num_tokens - 1; tok >= 0; --tok) {
    for (int k = top_k - 1; k >= 0; --k) {
      const int mme_sl = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, mme_pair_slot));
      if (mme_sl >= 0) continue;
      const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
      const int le = eid - local_begin;
      if ((unsigned)le < u_local_experts) {
        const int idx = ovf_cnt++;
        int __global__* ph = gen_addr((int5){head_base + le, 0, 0, 0, 0}, scratch);
        const int prev = s_i32_ld_g(ph);
        s_i32_st_g(gen_addr((int5){next_base + idx, 0, 0, 0, 0}, scratch), prev);
        s_i32_st_g(gen_addr((int5){tok_base + idx, 0, 0, 0, 0}, scratch), tok);
        s_i32_st_g(gen_addr((int5){slot_base + idx, 0, 0, 0, 0}, scratch), k);
        s_i32_st_g(ph, idx);
      }
    }
  }

  int g = 0;
  int row_base = 0;
  for (int le = 0; le < local_experts; ++le) {
    int cur = s_i32_ld_g(gen_addr((int5){head_base + le, 0, 0, 0, 0}, scratch));
    while (cur >= 0 && g < max_groups) {
      int cnt = 0;
      while (cur >= 0 && cnt < 4) {
        const int tk = s_i32_ld_g(gen_addr((int5){tok_base + cur, 0, 0, 0, 0}, scratch));
        const int sl = s_i32_ld_g(gen_addr((int5){slot_base + cur, 0, 0, 0, 0}, scratch));
        s_i32_st_g(gen_addr((int5){4 + cnt, g, 0, 0, 0}, ovf_group_meta), tk);
        s_i32_st_g(gen_addr((int5){20 + cnt, g, 0, 0, 0}, ovf_group_meta), sl);
        s_i32_st_g(gen_addr((int5){sl, tk, 0, 0, 0}, ovf_pair_map), row_base + cnt);
        cnt += 1;
        cur = s_i32_ld_g(gen_addr((int5){next_base + cur, 0, 0, 0, 0}, scratch));
      }
      s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, ovf_group_meta), le);
      s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, ovf_group_meta), cnt);
      s_i32_st_g(gen_addr((int5){2, g, 0, 0, 0}, ovf_group_meta), row_base);
      row_base += cnt;
      g += 1;
    }
  }
  s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, ovf_group_meta), 1);
  s_i32_st_g(gen_addr((int5){63, 0, 0, 0, 0}, ovf_group_meta), g);
}
