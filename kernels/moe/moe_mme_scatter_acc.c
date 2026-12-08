// SPDX-License-Identifier: Apache-2.0
// Deterministic 24-core token-parallel weighted scatter-accumulate for Hybrid MME chunks.
// Compile modes via -DMOE_SCATTER_MODE:
//   0: intermediate chunk -> updates out_acc [H, T] FP32 (is_first=1 starts from 0.0)
//   1: final chunk -> reads out_acc (unless is_first=1) + chunk_dn (+ optional residual) -> out [H, T] BF16
//   2: final chunk -> reads out_acc (unless is_first=1) + chunk_dn (+ optional residual) -> out [H, T] FP32
//
// Final-chunk res_mode (MOE_SCATTER_MODE != 0):
//   0: no residual
//   1: in-place residual (residual == out_buf -> reads out_buf before overwriting)
//   2: separate residual (reads res_buf -> writes out_buf)
#ifndef MOE_SCATTER_MODE
#define MOE_SCATTER_MODE 0
#endif

void main(tensor chunk_dn, tensor mme_pair_slot, tensor topk_weights,
          tensor out_acc,
#if MOE_SCATTER_MODE != 0
          tensor res_buf, tensor out_buf,
#endif
          int slot_begin, int slot_end, int is_first, int hb_per_tile
#if MOE_SCATTER_MODE != 0
          , int res_mode
#endif
          ) {
  const int H = get_dim_size(chunk_dn, 0);
  const int T = get_dim_size(topk_weights, 1);
  const int K = get_dim_size(topk_weights, 0);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  for (int tok = beg[1]; tok < end[1]; ++tok) {
    if (tok >= T) break;

    int local_rows[64];
    float local_ws[64];
    int n_hit = 0;
    int5 pm = {0, tok, 0, 0, 0};
    for (int k = 0; k < K; ++k) {
      const int sl = s_i32_ld_g(gen_addr(pm, mme_pair_slot));
      if (sl >= slot_begin && sl < slot_end) {
        local_rows[n_hit] = sl - slot_begin;
        local_ws[n_hit] = s_f32_ld_g(gen_addr(pm, topk_weights));
        n_hit += 1;
      }
      pm[0] += 1;
    }

#if MOE_SCATTER_MODE == 0
    // Intermediate chunk with no hits for this token: skip reading/writing out_acc unless
    // this is the very first chunk (which must zero-initialize out_acc).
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
          if (is_first == 0) {
            a0 = v_f32_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, out_acc);
            a1 = v_f32_ld_tnsr_b((int5){h0 + 64, tok, 0, 0, 0}, out_acc);
            a2 = v_f32_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, out_acc);
            a3 = v_f32_ld_tnsr_b((int5){h0 + 192, tok, 0, 0, 0}, out_acc);
          }
          for (int i = 0; i < n_hit; ++i) {
            const int r = local_rows[i];
            const float64 w = (float64)local_ws[i];
            a0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){h0, r, 0, 0, 0}, chunk_dn), w, a0, 0);
            a1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){h0 + 64, r, 0, 0, 0}, chunk_dn), w, a1, 0);
            a2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, chunk_dn), w, a2, 0);
            a3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){h0 + 192, r, 0, 0, 0}, chunk_dn), w, a3, 0);
          }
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
            if (is_first == 0) {
              a0 = v_f32_ld_tnsr_b((int5){col, tok, 0, 0, 0}, out_acc);
              if (rem > 64) a1 = v_f32_ld_tnsr_b((int5){col + 64, tok, 0, 0, 0}, out_acc);
            }
            for (int i = 0; i < n_hit; ++i) {
              const int r = local_rows[i];
              const float64 w = (float64)local_ws[i];
              a0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, chunk_dn), w, a0, 0);
              if (rem > 64) {
                a1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, chunk_dn), w, a1, 0);
              }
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
