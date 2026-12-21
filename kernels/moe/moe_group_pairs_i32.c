// SPDX-License-Identifier: Apache-2.0
// O(local_experts + max_pairs) expert grouper for small/medium MoE batches.
// Keeps the linked list in on-core SLM (10 KiB <= 16 KiB Gaudi2 SLM) whenever
// local_experts <= 512 and max_pairs <= 2048 (packing next+1, tok, and slot into
// a single 32-bit node), avoiding ~4,000+ dependent scalar HBM roundtrips; falls
// back to HBM scratch only for larger dimensions.
// Legacy mode (layout_mode == 0, max_cnt == 4):
//   group_meta[0, g] = le, [1, g] = cnt (1..4), [2..5, g] = tok, [6..9, g] = slot,
//   [15, 0] = active_groups, [62, 0] = 0; pair_map[sl, tk] = (g << 2) + m.
// Compact mode (layout_mode == 1, 1 <= max_cnt <= 16):
//   group_meta[0, g] = le, [1, g] = cnt (1..max_cnt), [2, g] = row_base,
//   [4..4+cnt-1, g] = tok, [20..20+cnt-1, g] = slot,
//   [62, 0] = 1, [63, 0] = active_groups; pair_map[sl, tk] = row_base + m.
#define SLM_MAX_EXPERTS 512
#define SLM_MAX_PAIRS 2048

void main(tensor topk_ids, tensor scratch, tensor group_meta, tensor pair_map,
          int local_begin, int local_experts, int max_cnt, int layout_mode) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  const int max_groups = get_dim_size(group_meta, 1);
  const int max_pairs = top_k * num_tokens;

  // Ultra-fast decode fast path (T == 1, compact mode): skip SLM histogram init completely
  // and emit 1 single-token group per local top-k slot directly.
  if (num_tokens == 1 && layout_mode != 0) {
    const unsigned u_local_experts = (unsigned)local_experts;
    int g = 0;
    for (int k = 0; k < top_k; ++k) {
      const int eid = s_i32_ld_g(gen_addr((int5){k, 0, 0, 0, 0}, topk_ids));
      const int le = eid - local_begin;
      if ((unsigned)le < u_local_experts && g < max_groups) {
        s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta), le);
        s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta), 1);
        s_i32_st_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta), g);
        s_i32_st_g(gen_addr((int5){4, g, 0, 0, 0}, group_meta), 0);
        s_i32_st_g(gen_addr((int5){20, g, 0, 0, 0}, group_meta), k);
        s_i32_st_g(gen_addr((int5){k, 0, 0, 0, 0}, pair_map), g);
        g += 1;
      } else {
        s_i32_st_g(gen_addr((int5){k, 0, 0, 0, 0}, pair_map), -1);
      }
    }
    s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta), 1);
    s_i32_st_g(gen_addr((int5){63, 0, 0, 0, 0}, group_meta), g);
    return;
  }

  if (local_experts <= SLM_MAX_EXPERTS && max_pairs <= SLM_MAX_PAIRS &&
      num_tokens <= 2048 && top_k <= 64) {
    // 2 KiB head + 8 KiB packed nodes + 256B row_eids = 10.25 KiB SLM (<= 16 KiB Gaudi2 SLM).
    // Node bits: [5:0]=slot (0..63), [16:6]=tok (0..2047), [28:17]=next+1 (0..2048).
    int head[SLM_MAX_EXPERTS];
    int nodes[SLM_MAX_PAIRS];
    int row_eids[64];
    const unsigned u_local_experts = (unsigned)local_experts;

    #pragma clang loop unroll_count(4)
    for (int e = 0; e < local_experts; ++e) {
      head[e] = -1;
    }

    // Reverse walk so linked-list LIFO pops in deterministic ascending (tok, k) order.
    int pair_cnt = 0;
    for (int tok = num_tokens - 1; tok >= 0; --tok) {
      int5 rp = {0, tok, 0, 0, 0};
      #pragma clang loop unroll_count(4)
      for (int k = 0; k < top_k; ++k) {
        row_eids[k] = s_i32_ld_g(gen_addr(rp, topk_ids));
        rp[0] += 1;
      }
      int5 mp = {top_k - 1, tok, 0, 0, 0};
      for (int k = top_k - 1; k >= 0; --k) {
        const int le = row_eids[k] - local_begin;
        if ((unsigned)le < u_local_experts) {
          const int idx = pair_cnt++;
          const int prev = head[le];
          nodes[idx] = ((prev + 1) << 17) | (tok << 6) | k;
          head[le] = idx;
        } else {
          s_i32_st_g(gen_addr(mp, pair_map), -1);
        }
        mp[0] -= 1;
      }
    }

    int g = 0;
    if (layout_mode) {
      int row_base = 0;
      if (max_cnt == 2) {
        // Two-pass deterministic emit: full cnt==2 groups first, then cnt==1 groups.
        // Paired with g-outer cyclic scheduling across 24 cores, this guarantees exact
        // min-max work balance for any routing skew with zero gcd(24, G) hotspot pinning.
        int single_e[SLM_MAX_EXPERTS];
        int single_node[SLM_MAX_EXPERTS];
        int n_single = 0;
        for (int le = 0; le < local_experts; ++le) {
          int cur = head[le];
          while (cur >= 0 && g < max_groups) {
            const int n0 = nodes[cur];
            const int next0 = (n0 >> 17) - 1;
            if (next0 < 0) {
              single_e[n_single] = le;
              single_node[n_single] = n0;
              n_single += 1;
              break;
            }
            const int n1 = nodes[next0];
            const int sl0 = n0 & 63, tk0 = (n0 >> 6) & 2047;
            const int sl1 = n1 & 63, tk1 = (n1 >> 6) & 2047;
            s_i32_st_g(gen_addr((int5){4, g, 0, 0, 0}, group_meta), tk0);
            s_i32_st_g(gen_addr((int5){5, g, 0, 0, 0}, group_meta), tk1);
            s_i32_st_g(gen_addr((int5){20, g, 0, 0, 0}, group_meta), sl0);
            s_i32_st_g(gen_addr((int5){21, g, 0, 0, 0}, group_meta), sl1);
            s_i32_st_g(gen_addr((int5){sl0, tk0, 0, 0, 0}, pair_map), row_base);
            s_i32_st_g(gen_addr((int5){sl1, tk1, 0, 0, 0}, pair_map), row_base + 1);
            s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta), le);
            s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta), 2);
            s_i32_st_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta), row_base);
            row_base += 2;
            g += 1;
            cur = (n1 >> 17) - 1;
          }
        }
        for (int i = 0; i < n_single && g < max_groups; ++i) {
          const int n0 = single_node[i];
          const int sl0 = n0 & 63, tk0 = (n0 >> 6) & 2047;
          s_i32_st_g(gen_addr((int5){4, g, 0, 0, 0}, group_meta), tk0);
          s_i32_st_g(gen_addr((int5){20, g, 0, 0, 0}, group_meta), sl0);
          s_i32_st_g(gen_addr((int5){sl0, tk0, 0, 0, 0}, pair_map), row_base);
          s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta), single_e[i]);
          s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta), 1);
          s_i32_st_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta), row_base);
          row_base += 1;
          g += 1;
        }
      } else {
        for (int le = 0; le < local_experts; ++le) {
          int cur = head[le];
          while (cur >= 0 && g < max_groups) {
            int cnt = 0;
            int5 gm_t = {4, g, 0, 0, 0};
            int5 gm_s = {20, g, 0, 0, 0};
            while (cur >= 0 && cnt < max_cnt) {
              const int node = nodes[cur];
              const int sl = node & 63;
              const int tk = (node >> 6) & 2047;
              int __global__* pt = gen_addr(gm_t, group_meta);
              int __global__* ps = gen_addr(gm_s, group_meta);
              int __global__* pp = gen_addr((int5){sl, tk, 0, 0, 0}, pair_map);
              s_i32_st_g(pt, tk);
              s_i32_st_g(ps, sl);
              s_i32_st_g(pp, row_base + cnt);
              gm_t[0] += 1;
              gm_s[0] += 1;
              cnt += 1;
              cur = (node >> 17) - 1;
            }
            int __global__* p0 = gen_addr((int5){0, g, 0, 0, 0}, group_meta);
            int __global__* p1 = gen_addr((int5){1, g, 0, 0, 0}, group_meta);
            int __global__* p2 = gen_addr((int5){2, g, 0, 0, 0}, group_meta);
            s_i32_st_g(p0, le);
            s_i32_st_g(p1, cnt);
            s_i32_st_g(p2, row_base);
            row_base += cnt;
            g += 1;
          }
        }
      }
      s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta), 1);
      s_i32_st_g(gen_addr((int5){63, 0, 0, 0, 0}, group_meta), g);
    } else {
      for (int le = 0; le < local_experts; ++le) {
        int cur = head[le];
        while (cur >= 0 && g < max_groups) {
          int cnt = 0;
          int toks[4] = {0, 0, 0, 0};
          int slots[4] = {0, 0, 0, 0};
          while (cur >= 0 && cnt < 4) {
            const int node = nodes[cur];
            const int sl = node & 63;
            const int tk = (node >> 6) & 2047;
            toks[cnt] = tk;
            slots[cnt] = sl;
            s_i32_st_g(gen_addr((int5){sl, tk, 0, 0, 0}, pair_map), (g << 2) + cnt);
            cnt += 1;
            cur = (node >> 17) - 1;
          }
          s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta), le);
          s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta), cnt);
          for (int m = 0; m < 4; ++m) {
            s_i32_st_g(gen_addr((int5){2 + m, g, 0, 0, 0}, group_meta), toks[m]);
            s_i32_st_g(gen_addr((int5){6 + m, g, 0, 0, 0}, group_meta), slots[m]);
          }
          g += 1;
        }
      }
      s_i32_st_g(gen_addr((int5){15, 0, 0, 0, 0}, group_meta), g);
      s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta), 0);
    }
    return;
  }

  const int next_base = local_experts;
  const int tok_base = local_experts + max_pairs;
  const int slot_base = local_experts + 2 * max_pairs;

  for (int e = 0; e < local_experts; ++e) {
    s_i32_st_g(gen_addr((int5){e, 0, 0, 0, 0}, scratch), -1);
  }

  // Reverse walk so linked-list LIFO pops in deterministic ascending (tok, k) order.
  int pair_cnt = 0;
  for (int tok = num_tokens - 1; tok >= 0; --tok) {
    for (int k = top_k - 1; k >= 0; --k) {
      const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
      const int le = eid - local_begin;
      if (eid >= 0 && le >= 0 && le < local_experts) {
        const int idx = pair_cnt++;
        const int prev = s_i32_ld_g(gen_addr((int5){le, 0, 0, 0, 0}, scratch));
        s_i32_st_g(gen_addr((int5){next_base + idx, 0, 0, 0, 0}, scratch), prev);
        s_i32_st_g(gen_addr((int5){tok_base + idx, 0, 0, 0, 0}, scratch), tok);
        s_i32_st_g(gen_addr((int5){slot_base + idx, 0, 0, 0, 0}, scratch), k);
        s_i32_st_g(gen_addr((int5){le, 0, 0, 0, 0}, scratch), idx);
      } else {
        s_i32_st_g(gen_addr((int5){k, tok, 0, 0, 0}, pair_map), -1);
      }
    }
  }

  int g = 0;
  if (layout_mode) {
    int row_base = 0;
    for (int le = 0; le < local_experts; ++le) {
      int cur = s_i32_ld_g(gen_addr((int5){le, 0, 0, 0, 0}, scratch));
      while (cur >= 0 && g < max_groups) {
        int cnt = 0;
        while (cur >= 0 && cnt < max_cnt) {
          const int tk = s_i32_ld_g(gen_addr((int5){tok_base + cur, 0, 0, 0, 0}, scratch));
          const int sl = s_i32_ld_g(gen_addr((int5){slot_base + cur, 0, 0, 0, 0}, scratch));
          s_i32_st_g(gen_addr((int5){4 + cnt, g, 0, 0, 0}, group_meta), tk);
          s_i32_st_g(gen_addr((int5){20 + cnt, g, 0, 0, 0}, group_meta), sl);
          s_i32_st_g(gen_addr((int5){sl, tk, 0, 0, 0}, pair_map), row_base + cnt);
          cnt += 1;
          cur = s_i32_ld_g(gen_addr((int5){next_base + cur, 0, 0, 0, 0}, scratch));
        }
        s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta), le);
        s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta), cnt);
        s_i32_st_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta), row_base);
        row_base += cnt;
        g += 1;
      }
    }
    s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta), 1);
    s_i32_st_g(gen_addr((int5){63, 0, 0, 0, 0}, group_meta), g);
  } else {
    for (int le = 0; le < local_experts; ++le) {
      int cur = s_i32_ld_g(gen_addr((int5){le, 0, 0, 0, 0}, scratch));
      while (cur >= 0 && g < max_groups) {
        int cnt = 0;
        int toks[4] = {0, 0, 0, 0};
        int slots[4] = {0, 0, 0, 0};
        while (cur >= 0 && cnt < 4) {
          const int tk = s_i32_ld_g(gen_addr((int5){tok_base + cur, 0, 0, 0, 0}, scratch));
          const int sl = s_i32_ld_g(gen_addr((int5){slot_base + cur, 0, 0, 0, 0}, scratch));
          toks[cnt] = tk;
          slots[cnt] = sl;
          s_i32_st_g(gen_addr((int5){sl, tk, 0, 0, 0}, pair_map), (g << 2) + cnt);
          cnt += 1;
          cur = s_i32_ld_g(gen_addr((int5){next_base + cur, 0, 0, 0, 0}, scratch));
        }
        s_i32_st_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta), le);
        s_i32_st_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta), cnt);
        for (int m = 0; m < 4; ++m) {
          s_i32_st_g(gen_addr((int5){2 + m, g, 0, 0, 0}, group_meta), toks[m]);
          s_i32_st_g(gen_addr((int5){6 + m, g, 0, 0, 0}, group_meta), slots[m]);
        }
        g += 1;
      }
    }
    s_i32_st_g(gen_addr((int5){15, 0, 0, 0, 0}, group_meta), g);
    s_i32_st_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta), 0);
  }
}
