// SPDX-License-Identifier: Apache-2.0
// Deterministic 24-core token-parallel weighted scatter-accumulate for Hybrid MME chunks.
// Compile modes via -DMOE_SCATTER_MODE:
//   0: intermediate chunk -> updates out_acc [H, T] FP32 (is_first=1 starts from 0.0)
//   1: final chunk -> reads out_acc (unless is_first=1) + chunk_dn (+ optional residual) -> out [H, T] BF16
//   2: final chunk -> reads out_acc (unless is_first=1) + chunk_dn (+ optional residual) -> out [H, T] FP32
// Optional -DMOE_SCATTER_FP8_SCALE (shared by MXFP4 & BlockFP8_128):
//   Applies overflow/DAZ-immune split-exponent scaling: (d * p2) * (topk_w * act_scale) * p1
//   where chunk_cs2[h, b_id] = p1 * p2 is exact normal FP32 col_scale.
#ifndef MOE_SCATTER_MODE
#define MOE_SCATTER_MODE 0
#endif
#ifdef MOE_SCATTER_FP8_SCALE
#include "tpc_math_safe.h"
#endif

void main(tensor chunk_dn, tensor mme_pair_slot, tensor topk_weights,
          tensor out_acc,
#ifdef MOE_SCATTER_FP8_SCALE
          tensor chunk_act_scale, tensor chunk_cs2, tensor mme_tile_exp,
#endif
#if MOE_SCATTER_MODE != 0
          tensor res_buf, tensor out_buf,
#endif
          int slot_begin, int slot_end, int is_first, int hb_per_tile
#ifdef MOE_SCATTER_FP8_SCALE
          , int mme_cap
#endif
#if MOE_SCATTER_MODE != 0
          , int res_mode
#endif
          , int valid_tokens
          ) {
#ifdef MOE_SCATTER_FP8_SCALE
  const int v_max = get_dim_size(mme_tile_exp, 0) - 2;
  const int v_used = s_i32_ld_g(gen_addr((int5){v_max + 1, 0, 0, 0, 0}, mme_tile_exp));
  const int active_end = v_used * mme_cap;
  const int chunk_empty = (slot_begin >= active_end);
#if MOE_SCATTER_MODE == 0
  if (chunk_empty && is_first == 0) return;
#endif
  // When v_used == 0, chunk 0's scatter_acc was hardware-predicated off; never read
  // uninitialized out_acc in scatter_final (emit 0 + residual cleanly).
  const int load_acc = (is_first == 0) && (v_used > 0);
#else
  const int load_acc = (is_first == 0);
#endif
  const int H = get_dim_size(chunk_dn, 0);
  const int raw_T = get_dim_size(topk_weights, 1);
  const int T = (valid_tokens > 0 && valid_tokens < raw_T) ? valid_tokens : raw_T;
  const int K = get_dim_size(topk_weights, 0);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

#ifdef MOE_SCATTER_FP8_SCALE
  int cap_shift = -1;
  if ((mme_cap & (mme_cap - 1)) == 0) {
    cap_shift = 0;
    int t = mme_cap;
    while (t > 1) { t >>= 1; cap_shift += 1; }
  }
#endif

  for (int tok = beg[1]; tok < end[1]; ++tok) {
    if (tok >= T) break;

    int local_rows[64];
#ifdef MOE_SCATTER_FP8_SCALE
    int local_tiles[64];
    int any_extreme_w = 0;
#endif
    float local_ws[64];
    int n_hit = 0;

    #define RECORD_HIT(sl_val, k_idx)                                                              \
      do {                                                                                         \
        if ((sl_val) >= slot_begin && (sl_val) < slot_end) {                                       \
          const int _lr = (sl_val) - slot_begin;                                                   \
          local_rows[n_hit] = _lr;                                                                 \
          const float _tw = s_f32_ld_g(gen_addr((int5){(k_idx), tok, 0, 0, 0}, topk_weights));     \
          RECORD_HIT_SCALE(_lr, _tw);                                                              \
          n_hit += 1;                                                                              \
        }                                                                                          \
      } while (0)

#ifdef MOE_SCATTER_FP8_SCALE
    #define RECORD_HIT_SCALE(lr_val, tw_val)                                                       \
      do {                                                                                         \
        int _bid = 0;                                                                              \
        if (cap_shift >= 0) {                                                                      \
          _bid = (lr_val) >> cap_shift;                                                            \
        } else {                                                                                   \
          int _rem = (lr_val);                                                                     \
          while (_rem >= mme_cap) { _rem -= mme_cap; _bid += 1; }                                  \
        }                                                                                          \
        local_tiles[n_hit] = _bid;                                                                 \
        const float _ws = (tw_val) *                                                               \
            s_f32_ld_g(gen_addr((int5){0, (lr_val), 0, 0, 0}, chunk_act_scale));                   \
        local_ws[n_hit] = _ws;                                                                     \
        const float _aw = (_ws < 0.0f) ? -_ws : _ws;                                               \
        if (_aw > 0.0f && (_aw > 1.0e25f || _aw < 1.0e-25f)) any_extreme_w = 1;                    \
      } while (0)
#else
    #define RECORD_HIT_SCALE(lr_val, tw_val) do { local_ws[n_hit] = (tw_val); } while (0)
#endif

#ifdef MOE_SCATTER_FP8_SCALE
    if (!chunk_empty) {
#endif
    if (K == 8) {
      // 8-way overlapped scalar loads hide SRAM mme_pair_slot latency!
      const int s0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, mme_pair_slot));
      const int s1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, mme_pair_slot));
      const int s2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, mme_pair_slot));
      const int s3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, mme_pair_slot));
      const int s4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, mme_pair_slot));
      const int s5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, mme_pair_slot));
      const int s6 = s_i32_ld_g(gen_addr((int5){6, tok, 0, 0, 0}, mme_pair_slot));
      const int s7 = s_i32_ld_g(gen_addr((int5){7, tok, 0, 0, 0}, mme_pair_slot));
      RECORD_HIT(s0, 0); RECORD_HIT(s1, 1); RECORD_HIT(s2, 2); RECORD_HIT(s3, 3);
      RECORD_HIT(s4, 4); RECORD_HIT(s5, 5); RECORD_HIT(s6, 6); RECORD_HIT(s7, 7);
    } else {
      for (int k = 0; k < K; ++k) {
        const int sl = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, mme_pair_slot));
        RECORD_HIT(sl, k);
      }
    }
#ifdef MOE_SCATTER_FP8_SCALE
    }
#endif
    #undef RECORD_HIT_SCALE
    #undef RECORD_HIT

#if MOE_SCATTER_MODE == 0
    if (n_hit == 0 && is_first == 0) continue;
#endif

    for (int hb_tile = beg[0]; hb_tile < end[0]; ++hb_tile) {
      const int b_start = hb_tile * hb_per_tile;
      const int b_end = b_start + hb_per_tile;
      for (int b = b_start; b < b_end; ++b) {
        const int h0 = b << 8;
        if (h0 >= H) break;
        const int valid_h = s_i32_min(256, H - h0);

        if (valid_h == 256) {
          float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          if (load_acc) {
            a0 = v_f32_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, out_acc);
            a1 = v_f32_ld_tnsr_b((int5){h0 + 64, tok, 0, 0, 0}, out_acc);
            a2 = v_f32_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, out_acc);
            a3 = v_f32_ld_tnsr_b((int5){h0 + 192, tok, 0, 0, 0}, out_acc);
          }
#ifdef MOE_SCATTER_FP8_SCALE
          if (!any_extreme_w) {
            // Fast 2-op path hoisted outside hit loop: (d * w) * cs is overflow/DAZ-free for
            // |w| in [1e-25, 1e25] & ALL normal FP32 cs in [2^-126, FLT_MAX].
            for (int i = 0; i < n_hit; ++i) {
              const int r = local_rows[i];
              const int b_id = local_tiles[i];
              const float64 w = (float64)local_ws[i];
              const float64 d0 = v_f32_ld_tnsr_b((int5){h0,       r, 0, 0, 0}, chunk_dn);
              const float64 d1 = v_f32_ld_tnsr_b((int5){h0 + 64,  r, 0, 0, 0}, chunk_dn);
              const float64 d2 = v_f32_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, chunk_dn);
              const float64 d3 = v_f32_ld_tnsr_b((int5){h0 + 192, r, 0, 0, 0}, chunk_dn);
              const float64 cs0 = v_f32_ld_tnsr_b((int5){h0,       b_id, 0, 0, 0}, chunk_cs2);
              const float64 cs1 = v_f32_ld_tnsr_b((int5){h0 + 64,  b_id, 0, 0, 0}, chunk_cs2);
              const float64 cs2 = v_f32_ld_tnsr_b((int5){h0 + 128, b_id, 0, 0, 0}, chunk_cs2);
              const float64 cs3 = v_f32_ld_tnsr_b((int5){h0 + 192, b_id, 0, 0, 0}, chunk_cs2);
              a0 = v_f32_mac_b(d0 * w, cs0, a0, 0);
              a1 = v_f32_mac_b(d1 * w, cs1, a1, 0);
              a2 = v_f32_mac_b(d2 * w, cs2, a2, 0);
              a3 = v_f32_mac_b(d3 * w, cs3, a3, 0);
            }
          } else {
            for (int i = 0; i < n_hit; ++i) {
              const int r = local_rows[i];
              const int b_id = local_tiles[i];
              const float64 w = (float64)local_ws[i];
              const float64 d0 = v_f32_ld_tnsr_b((int5){h0,       r, 0, 0, 0}, chunk_dn);
              const float64 d1 = v_f32_ld_tnsr_b((int5){h0 + 64,  r, 0, 0, 0}, chunk_dn);
              const float64 d2 = v_f32_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, chunk_dn);
              const float64 d3 = v_f32_ld_tnsr_b((int5){h0 + 192, r, 0, 0, 0}, chunk_dn);
              const float64 cs0 = v_f32_ld_tnsr_b((int5){h0,       b_id, 0, 0, 0}, chunk_cs2);
              const float64 cs1 = v_f32_ld_tnsr_b((int5){h0 + 64,  b_id, 0, 0, 0}, chunk_cs2);
              const float64 cs2 = v_f32_ld_tnsr_b((int5){h0 + 128, b_id, 0, 0, 0}, chunk_cs2);
              const float64 cs3 = v_f32_ld_tnsr_b((int5){h0 + 192, b_id, 0, 0, 0}, chunk_cs2);
              a0 = tpc_split_scale_mac_f32(d0, w, cs0, a0);
              a1 = tpc_split_scale_mac_f32(d1, w, cs1, a1);
              a2 = tpc_split_scale_mac_f32(d2, w, cs2, a2);
              a3 = tpc_split_scale_mac_f32(d3, w, cs3, a3);
            }
          }
#else
          for (int i = 0; i < n_hit; ++i) {
            const int r = local_rows[i];
            const float64 w = (float64)local_ws[i];
            const float64 d0 = v_f32_ld_tnsr_b((int5){h0,       r, 0, 0, 0}, chunk_dn);
            const float64 d1 = v_f32_ld_tnsr_b((int5){h0 + 64,  r, 0, 0, 0}, chunk_dn);
            const float64 d2 = v_f32_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, chunk_dn);
            const float64 d3 = v_f32_ld_tnsr_b((int5){h0 + 192, r, 0, 0, 0}, chunk_dn);
            a0 = v_f32_mac_b(d0, w, a0, 0);
            a1 = v_f32_mac_b(d1, w, a1, 0);
            a2 = v_f32_mac_b(d2, w, a2, 0);
            a3 = v_f32_mac_b(d3, w, a3, 0);
          }
#endif
#if MOE_SCATTER_MODE == 0
          v_f32_st_tnsr((int5){h0, tok, 0, 0, 0}, out_acc, a0);
          v_f32_st_tnsr((int5){h0 + 64, tok, 0, 0, 0}, out_acc, a1);
          v_f32_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_acc, a2);
          v_f32_st_tnsr((int5){h0 + 192, tok, 0, 0, 0}, out_acc, a3);
#elif MOE_SCATTER_MODE == 1
          if (res_mode == 1) {
            float128 e0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, out_buf), SW_LINEAR);
            float128 e1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, out_buf), SW_LINEAR);
            a0 += e0.v1; a1 += e0.v2; a2 += e1.v1; a3 += e1.v2;
          } else if (res_mode == 2) {
            float128 e0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, res_buf), SW_LINEAR);
            float128 e1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, res_buf), SW_LINEAR);
            a0 += e0.v1; a1 += e0.v2; a2 += e1.v1; a3 += e1.v2;
          }
          v_bf16_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE));
          v_bf16_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128((float128){a2, a3}, SW_LINEAR | SW_RHNE));
#else
          if (res_mode == 1) {
            a0 += v_f32_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, out_buf);
            a1 += v_f32_ld_tnsr_b((int5){h0 + 64, tok, 0, 0, 0}, out_buf);
            a2 += v_f32_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, out_buf);
            a3 += v_f32_ld_tnsr_b((int5){h0 + 192, tok, 0, 0, 0}, out_buf);
          } else if (res_mode == 2) {
            a0 += v_f32_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, res_buf);
            a1 += v_f32_ld_tnsr_b((int5){h0 + 64, tok, 0, 0, 0}, res_buf);
            a2 += v_f32_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, res_buf);
            a3 += v_f32_ld_tnsr_b((int5){h0 + 192, tok, 0, 0, 0}, res_buf);
          }
          v_f32_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf, a0);
          v_f32_st_tnsr((int5){h0 + 64, tok, 0, 0, 0}, out_buf, a1);
          v_f32_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf, a2);
          v_f32_st_tnsr((int5){h0 + 192, tok, 0, 0, 0}, out_buf, a3);
#endif
        } else {
          for (int sub = 0; sub < valid_h; sub += 128) {
            const int col = h0 + sub;
            const int rem = s_i32_min(128, valid_h - sub);
            float64 a0 = 0.0f, a1 = 0.0f;
            if (load_acc) {
              a0 = v_f32_ld_tnsr_b((int5){col, tok, 0, 0, 0}, out_acc);
              if (rem > 64) a1 = v_f32_ld_tnsr_b((int5){col + 64, tok, 0, 0, 0}, out_acc);
            }
            for (int i = 0; i < n_hit; ++i) {
              const int r = local_rows[i];
              const float64 w = (float64)local_ws[i];
#ifdef MOE_SCATTER_FP8_SCALE
              const int b_id = local_tiles[i];
              const float64 d0 = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, chunk_dn);
              const float64 cs0 = v_f32_ld_tnsr_b((int5){col, b_id, 0, 0, 0}, chunk_cs2);
              a0 = tpc_split_scale_mac_f32(d0, w, cs0, a0);
              if (rem > 64) {
                const float64 d1 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, chunk_dn);
                const float64 cs1 = v_f32_ld_tnsr_b((int5){col + 64, b_id, 0, 0, 0}, chunk_cs2);
                a1 = tpc_split_scale_mac_f32(d1, w, cs1, a1);
              }
#else
              a0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, chunk_dn), w, a0, 0);
              if (rem > 64) {
                a1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, chunk_dn), w, a1, 0);
              }
#endif
            }
#if MOE_SCATTER_MODE == 0
            v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, out_acc, a0);
            if (rem > 64) v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, out_acc, a1);
#elif MOE_SCATTER_MODE == 1
            if (res_mode == 1) {
              float128 e0 = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, out_buf), SW_LINEAR);
              a0 += e0.v1; a1 += e0.v2;
            } else if (res_mode == 2) {
              float128 e0 = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, res_buf), SW_LINEAR);
              a0 += e0.v1; a1 += e0.v2;
            }
            v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out_buf,
                           convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE));
#else
            if (res_mode == 1) {
              a0 += v_f32_ld_tnsr_b((int5){col, tok, 0, 0, 0}, out_buf);
              if (rem > 64) a1 += v_f32_ld_tnsr_b((int5){col + 64, tok, 0, 0, 0}, out_buf);
            } else if (res_mode == 2) {
              a0 += v_f32_ld_tnsr_b((int5){col, tok, 0, 0, 0}, res_buf);
              if (rem > 64) a1 += v_f32_ld_tnsr_b((int5){col + 64, tok, 0, 0, 0}, res_buf);
            }
            v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, out_buf, a0);
            if (rem > 64) v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, out_buf, a1);
#endif
          }
        }
      }
    }
  }
}
