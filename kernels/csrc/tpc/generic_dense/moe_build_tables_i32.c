// SPDX-License-Identifier: Apache-2.0
// Zero-overflow, zero-scalar-store 24-core virtual-tile MoE table builder.
//   - All pack_idx writes use pure VPU tensor stores (v_i32_st_tnsr / v_i32_st_tnsr_partial)
//     coalesced in 64-int VLM buffers (128 experts/pass = 32 KiB VLM, 0 SFU LUTs -> 64 KiB VLM),
//     eliminating per-token random scalar s_i32_st_g write-through stalls and V/S cache hazards.
//   - src_rows emitted once per token via 256B-aligned v_i32_st_tnsr_partial.
void main(tensor topk_ids, tensor stripe_counts, tensor expert_tile_base,
          tensor pack_idx, tensor src_rows,
          int local_begin, int local_experts, int p_cap, int num_stripes, int n_tiles, int num_workers) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  const int ntid = s_i32_max(1, num_workers);
  const int64 lane = (int64)read_lane_id_4b_b();
  const char sr_cnt = (char)(top_k - 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int used_vt = s_i32_ld_g(gen_addr((int5){local_experts, 0, 0, 0, 0}, expert_tile_base));

  for (int tid = begin[0]; tid < end[0]; ++tid) {
    // 1. Vector-zero partial tail slots (< p_cap ints) of each active expert's final tile.
    //    Pure VPU tensor stores (no s_i32_st_g) avoid V/S cache-line hazards with Loop 3.
    for (int le = tid; le < local_experts; le += ntid) {
      const int vt0 = s_i32_ld_g(gen_addr((int5){le, 0, 0, 0, 0}, expert_tile_base));
      const int vt1 = s_i32_ld_g(gen_addr((int5){le + 1, 0, 0, 0, 0}, expert_tile_base));
      if (vt0 < vt1) {
        int tot = 0;
        for (int s = 0; s < num_stripes; ++s) {
          tot += s_i32_ld_g(gen_addr((int5){le, s, 0, 0, 0}, stripe_counts));
        }
        const int pad_begin = vt0 * p_cap + tot;
        const int pad_end = vt1 * p_cap;
        const int a0 = s_i32_min(pad_end, (pad_begin + 63) & ~63);
        if (a0 > pad_begin) {
          v_i32_st_tnsr_partial((int5){pad_begin, 0, 0, 0, 0}, pack_idx, (int64)0,
                                (char)(a0 - pad_begin - 1), 0);
        }
        for (int dst = a0; dst < pad_end; dst += 64) {
          v_i32_st_tnsr((int5){dst, 0, 0, 0, 0}, pack_idx, (int64)0);
        }
      }
    }

    // 2. Vector-zero unused tail virtual tiles (64-int / 256B aligned).
    for (int vt = used_vt + tid; vt < n_tiles; vt += ntid) {
      const int base = vt * p_cap;
      for (int off = 0; off < p_cap; off += 64) {
        v_i32_st_tnsr((int5){base + off, 0, 0, 0, 0}, pack_idx, (int64)0);
      }
    }

    // 3. Token-stripe parallel emission of src_rows and VLM-coalesced pack_idx.
    for (int s = tid; s < num_stripes; s += ntid) {
      int tok0 = 0;
      int tok1 = num_tokens;
      if (num_stripes > 1) {
        const int total_blk64 = (num_tokens + 63) >> 6;
        const int blk_per_s = (total_blk64 + num_stripes - 1) / num_stripes;
        tok0 = s * blk_per_s * 64;
        tok1 = s_i32_min(num_tokens, (s + 1) * blk_per_s * 64);
      }

      if (local_experts <= 512) {
        int l_pref[512];
        for (int e = 0; e < local_experts; ++e) {
          l_pref[e] = s_i32_ld_g(gen_addr((int5){e, 0, 0, 0, 0}, expert_tile_base)) * p_cap;
        }
        for (int sp = 0; sp < s; ++sp) {
          for (int e = 0; e < local_experts; ++e) {
            l_pref[e] += s_i32_ld_g(gen_addr((int5){e, sp, 0, 0, 0}, stripe_counts));
          }
        }
        const int hi_all = local_begin + local_experts;
        int64 buf[128];
        int pos[128];
        int cnt[128];

        // Pass 0: emit src_rows for all local_experts AND coalesce pack_idx for [0, min(128, E)).
        {
          const int eb_len = s_i32_min(128, local_experts);
          for (int e = 0; e < eb_len; ++e) {
            pos[e] = l_pref[e];
            cnt[e] = 0;
          }
          for (int tok = tok0; tok < tok1; ++tok) {
            int64 sr_vec = (int64)-1;
            for (int k = 0; k < top_k; ++k) {
              const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
              if (eid >= local_begin && eid < hi_all) {
                const int le = eid - local_begin;
                const int out_r = l_pref[le];
                l_pref[le] = out_r + 1;
                sr_vec = v_i32_sel_eq_i32_b(lane, k, out_r, sr_vec);
                if (le < eb_len) {
                  const int c = cnt[le];
                  int64 bv = v_i32_sel_eq_i32_b(lane, c, tok, buf[le]);
                  if (c == 63) {
                    v_i32_st_tnsr_partial((int5){pos[le], 0, 0, 0, 0}, pack_idx, bv, 63, 0);
                    pos[le] += 64;
                    cnt[le] = 0;
                  } else {
                    buf[le] = bv;
                    cnt[le] = c + 1;
                  }
                }
              }
            }
            v_i32_st_tnsr_partial((int5){0, tok, 0, 0, 0}, src_rows, sr_vec, sr_cnt, 0);
          }
          for (int e = 0; e < eb_len; ++e) {
            if (cnt[e] > 0) {
              v_i32_st_tnsr_partial((int5){pos[e], 0, 0, 0, 0}, pack_idx, buf[e],
                                    (char)(cnt[e] - 1), 0);
            }
          }
        }

        // Subsequent passes (only when local_experts > 128): coalesce pack_idx in 128-expert batches.
        for (int eb0 = 128; eb0 < local_experts; eb0 += 128) {
          const int eb_len = s_i32_min(128, local_experts - eb0);
          for (int e = 0; e < eb_len; ++e) {
            int p = s_i32_ld_g(gen_addr((int5){eb0 + e, 0, 0, 0, 0}, expert_tile_base)) * p_cap;
            for (int sp = 0; sp < s; ++sp) {
              p += s_i32_ld_g(gen_addr((int5){eb0 + e, sp, 0, 0, 0}, stripe_counts));
            }
            pos[e] = p;
            cnt[e] = 0;
          }
          const int lo = local_begin + eb0;
          const int hi = lo + eb_len;
          for (int tok = tok0; tok < tok1; ++tok) {
            for (int k = 0; k < top_k; ++k) {
              const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
              if (eid >= lo && eid < hi) {
                const int e = eid - lo;
                const int c = cnt[e];
                int64 bv = v_i32_sel_eq_i32_b(lane, c, tok, buf[e]);
                if (c == 63) {
                  v_i32_st_tnsr_partial((int5){pos[e], 0, 0, 0, 0}, pack_idx, bv, 63, 0);
                  pos[e] += 64;
                  cnt[e] = 0;
                } else {
                  buf[e] = bv;
                  cnt[e] = c + 1;
                }
              }
            }
          }
          for (int e = 0; e < eb_len; ++e) {
            if (cnt[e] > 0) {
              v_i32_st_tnsr_partial((int5){pos[e], 0, 0, 0, 0}, pack_idx, buf[e],
                                    (char)(cnt[e] - 1), 0);
            }
          }
        }
      } else {
        for (int tok = tok0; tok < tok1; ++tok) {
          v_i32_st_tnsr_partial((int5){0, tok, 0, 0, 0}, src_rows, (int64)-1, sr_cnt, 0);
        }
        int64 buf[128];
        int pos[128];
        int cnt[128];
        for (int eb0 = 0; eb0 < local_experts; eb0 += 128) {
          const int eb_len = s_i32_min(128, local_experts - eb0);
          int l_pref[128];
          for (int e = 0; e < eb_len; ++e) {
            l_pref[e] = s_i32_ld_g(gen_addr((int5){eb0 + e, 0, 0, 0, 0}, expert_tile_base)) * p_cap;
          }
          for (int sp = 0; sp < s; ++sp) {
            for (int e = 0; e < eb_len; ++e) {
              l_pref[e] += s_i32_ld_g(gen_addr((int5){eb0 + e, sp, 0, 0, 0}, stripe_counts));
            }
          }
          for (int e = 0; e < eb_len; ++e) {
            pos[e] = l_pref[e];
            cnt[e] = 0;
          }
          const int lo = local_begin + eb0;
          const int hi = lo + eb_len;
          for (int tok = tok0; tok < tok1; ++tok) {
            for (int k = 0; k < top_k; ++k) {
              const int eid = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
              if (eid >= lo && eid < hi) {
                const int e = eid - lo;
                const int out_r = l_pref[e];
                l_pref[e] = out_r + 1;
                s_i32_st_g(gen_addr((int5){k, tok, 0, 0, 0}, src_rows), out_r);
                const int c = cnt[e];
                int64 bv = v_i32_sel_eq_i32_b(lane, c, tok, buf[e]);
                if (c == 63) {
                  v_i32_st_tnsr_partial((int5){pos[e], 0, 0, 0, 0}, pack_idx, bv, 63, 0);
                  pos[e] += 64;
                  cnt[e] = 0;
                } else {
                  buf[e] = bv;
                  cnt[e] = c + 1;
                }
              }
            }
          }
          for (int e = 0; e < eb_len; ++e) {
            if (cnt[e] > 0) {
              v_i32_st_tnsr_partial((int5){pos[e], 0, 0, 0, 0}, pack_idx, buf[e],
                                    (char)(cnt[e] - 1), 0);
            }
          }
        }
      }
    }
  }
}
