// SPDX-License-Identifier: Apache-2.0
// Stage 1c (24-core parallel, 0-LUT): Expert-partitioned Virtual-Tile `mme_tok` scatter!
// Issues 8 overlapped `s_i32_ld_g` loads per token (top_k==8 fast path; 4x unrolled general)
// to hide SRAM scalar load latency, plus VRF-resident int64 accumulators (1 256B store/tile).
void main(tensor topk_ids, tensor mme_tile_exp, tensor exp_plan, tensor mme_tok,
          int local_begin, int local_experts, int mme_cap) {
  const int top_k = get_dim_size(topk_ids, 0);
  const int num_tokens = get_dim_size(topk_ids, 1);
  const int wid = get_index_space_offset()[0];
  const int64 lane_ids = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);

  // Cyclic 24-core initialization of unused virtual tiles [v_used .. local_experts) to -1.
  const int v_used = s_i32_ld_g(gen_addr((int5){local_experts + 1, 0, 0, 0, 0}, mme_tile_exp));
  for (int v = v_used + wid; v < local_experts; v += 24) {
    for (int s0 = 0; s0 < mme_cap; s0 += 64) {
      v_i32_st_tnsr((int5){s0, v, 0, 0, 0}, mme_tok, neg1);
    }
  }

  const int e_per_core = (local_experts + 23) / 24;
  const int e_beg = wid * e_per_core;
  const int e_end = s_i32_min(local_experts, e_beg + e_per_core);
  if (e_beg >= e_end) return;

  for (int eb = e_beg; eb < e_end; eb += 8) {
    const int elen = s_i32_min(8, e_end - eb);
    const int base_gid = local_begin + eb;
    const unsigned u_elen = (unsigned)elen;

    int full_v0[8], full_cnt[8], rem_v[8], max_tiles[8];
    int tile_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int slot_in[8]  = {0, 0, 0, 0, 0, 0, 0, 0};
    int any_active = 0;
    for (int el = 0; el < elen; ++el) {
      const int packed = s_i32_ld_g(gen_addr((int5){0, eb + el, 0, 0, 0}, exp_plan));
      const int rv     = s_i32_ld_g(gen_addr((int5){1, eb + el, 0, 0, 0}, exp_plan));
      full_v0[el]   = packed & 0xFFFF;
      full_cnt[el]  = (int)((unsigned)packed >> 16);
      rem_v[el]     = rv;
      max_tiles[el] = full_cnt[el] + (rv >= 0 ? 1 : 0);
      if (max_tiles[el] > 0) any_active = 1;
    }
    if (!any_active) continue;

    if (mme_cap <= 64) {
      int64 v0 = neg1, v1 = neg1, v2 = neg1, v3 = neg1;
      int64 v4 = neg1, v5 = neg1, v6 = neg1, v7 = neg1;

      #define PROCESS_EID_V64(eid_val, tok_val, k_val)                                            \
        do {                                                                                      \
          const int _el = (eid_val) - base_gid;                                                   \
          if ((unsigned)_el < u_elen) {                                                           \
            const int _ti = tile_idx[_el];                                                        \
            if (_ti < max_tiles[_el]) {                                                           \
              const int _s = slot_in[_el];                                                        \
              const int64 _kv = (int64)(((tok_val) << 6) | (k_val));                              \
              const int64 _sv = (int64)_s;                                                        \
              if (_el == 0)      v0 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v0);                 \
              else if (_el == 1) v1 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v1);                 \
              else if (_el == 2) v2 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v2);                 \
              else if (_el == 3) v3 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v3);                 \
              else if (_el == 4) v4 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v4);                 \
              else if (_el == 5) v5 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v5);                 \
              else if (_el == 6) v6 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v6);                 \
              else               v7 = v_i32_sel_eq_i32_b(lane_ids, _sv, _kv, v7);                 \
              const int _sn = _s + 1;                                                             \
              if (_sn == mme_cap) {                                                               \
                const int _dv = (_ti < full_cnt[_el]) ? (full_v0[_el] + _ti) : rem_v[_el];        \
                if (_el == 0)      { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v0); v0 = neg1; } \
                else if (_el == 1) { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v1); v1 = neg1; } \
                else if (_el == 2) { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v2); v2 = neg1; } \
                else if (_el == 3) { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v3); v3 = neg1; } \
                else if (_el == 4) { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v4); v4 = neg1; } \
                else if (_el == 5) { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v5); v5 = neg1; } \
                else if (_el == 6) { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v6); v6 = neg1; } \
                else               { v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, v7); v7 = neg1; } \
                tile_idx[_el] = _ti + 1;                                                          \
                slot_in[_el] = 0;                                                                 \
              } else {                                                                            \
                slot_in[_el] = _sn;                                                               \
              }                                                                                   \
            }                                                                                     \
          }                                                                                       \
        } while (0)

      if (top_k == 8) {
        // 8-way overlapped scalar loads per token: hides 8x SRAM load latency!
        for (int tok = 0; tok < num_tokens; ++tok) {
          const int e0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, topk_ids));
          const int e1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, topk_ids));
          const int e2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, topk_ids));
          const int e3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, topk_ids));
          const int e4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, topk_ids));
          const int e5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, topk_ids));
          const int e6 = s_i32_ld_g(gen_addr((int5){6, tok, 0, 0, 0}, topk_ids));
          const int e7 = s_i32_ld_g(gen_addr((int5){7, tok, 0, 0, 0}, topk_ids));
          PROCESS_EID_V64(e0, tok, 0);
          PROCESS_EID_V64(e1, tok, 1);
          PROCESS_EID_V64(e2, tok, 2);
          PROCESS_EID_V64(e3, tok, 3);
          PROCESS_EID_V64(e4, tok, 4);
          PROCESS_EID_V64(e5, tok, 5);
          PROCESS_EID_V64(e6, tok, 6);
          PROCESS_EID_V64(e7, tok, 7);
        }
      } else {
        for (int tok = 0; tok < num_tokens; ++tok) {
          int k = 0;
          for (; k + 4 <= top_k; k += 4) {
            const int e0 = s_i32_ld_g(gen_addr((int5){k + 0, tok, 0, 0, 0}, topk_ids));
            const int e1 = s_i32_ld_g(gen_addr((int5){k + 1, tok, 0, 0, 0}, topk_ids));
            const int e2 = s_i32_ld_g(gen_addr((int5){k + 2, tok, 0, 0, 0}, topk_ids));
            const int e3 = s_i32_ld_g(gen_addr((int5){k + 3, tok, 0, 0, 0}, topk_ids));
            PROCESS_EID_V64(e0, tok, k + 0);
            PROCESS_EID_V64(e1, tok, k + 1);
            PROCESS_EID_V64(e2, tok, k + 2);
            PROCESS_EID_V64(e3, tok, k + 3);
          }
          for (; k < top_k; ++k) {
            const int e0 = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_ids));
            PROCESS_EID_V64(e0, tok, k);
          }
        }
      }
      #undef PROCESS_EID_V64

      // Flush final partial remainder tile (if any) for each expert in this sub-batch!
      #define FLUSH_REM(idx, vec)                                                                 \
        if (elen > (idx) && tile_idx[idx] < max_tiles[idx]) {                                     \
          const int _dv = (tile_idx[idx] < full_cnt[idx]) ? (full_v0[idx] + tile_idx[idx])        \
                                                          : rem_v[idx];                           \
          v_i32_st_tnsr((int5){0, _dv, 0, 0, 0}, mme_tok, (vec));                                 \
        }
      FLUSH_REM(0, v0); FLUSH_REM(1, v1); FLUSH_REM(2, v2); FLUSH_REM(3, v3);
      FLUSH_REM(4, v4); FLUSH_REM(5, v5); FLUSH_REM(6, v6); FLUSH_REM(7, v7);
      #undef FLUSH_REM
    } else {
      // General path for mme_cap > 64: initialize own assigned virtual tiles to -1, then scatter.
      for (int el = 0; el < elen; ++el) {
        for (int ti = 0; ti < full_cnt[el]; ++ti) {
          const int dv = full_v0[el] + ti;
          for (int s0 = 0; s0 < mme_cap; s0 += 64) v_i32_st_tnsr((int5){s0, dv, 0, 0, 0}, mme_tok, neg1);
        }
        if (rem_v[el] >= 0) {
          const int dv = rem_v[el];
          for (int s0 = 0; s0 < mme_cap; s0 += 64) v_i32_st_tnsr((int5){s0, dv, 0, 0, 0}, mme_tok, neg1);
        }
      }
      for (int tok = 0; tok < num_tokens; ++tok) {
        int5 rp = {0, tok, 0, 0, 0};
        for (int k = 0; k < top_k; ++k) {
          const int eid = s_i32_ld_g(gen_addr(rp, topk_ids));
          rp[0] += 1;
          const int el = eid - base_gid;
          if ((unsigned)el < u_elen) {
            const int ti = tile_idx[el];
            if (ti < max_tiles[el]) {
              const int s = slot_in[el];
              const int dv = (ti < full_cnt[el]) ? (full_v0[el] + ti) : rem_v[el];
              s_i32_st_g(gen_addr((int5){s, dv, 0, 0, 0}, mme_tok), (tok << 6) | k);
              if (s + 1 == mme_cap) {
                tile_idx[el] = ti + 1;
                slot_in[el] = 0;
              } else {
                slot_in[el] = s + 1;
              }
            }
          }
        }
      }
    }
  }
}
