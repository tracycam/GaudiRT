// SPDX-License-Identifier: Apache-2.0
// Deterministic token-parallel accumulator for expert-grouped stream outputs -> BF16 or FP32 [hidden, num_tokens].
// Processes 256-float blocks per inner iteration (4 parallel 64-float vector loads)
// and amortizes pair_map scalar reads across h_blocks_per_tile blocks per tile.
//
// res_mode:
//   0: overwrite out_buf = sum(pair_out) (no residual)
//   1: in-place additive out_buf += sum(pair_out) (residual == out OR HybridMme overflow merge);
//      tokens with zero valid pair_map entries skip touching out_buf completely.
//   2: separate residual out_buf = res_buf + sum(pair_out)
static inline int moe_acc_choose_split_k(int base_tasks, int k_groups,
                                         int max_split_k, int num_workers) {
  if (max_split_k <= 1 || base_tasks <= 0 || k_groups < 16) return 1;
  int best_s = 1;
  int best_w = (base_tasks + num_workers - 1) / num_workers;
  for (int s = 2; s <= max_split_k; ++s) {
    if (k_groups < (s << 3)) break;
    const int tot = base_tasks * s;
    const int w = (tot + num_workers - 1) / num_workers;
    if (w * best_s < best_w * s) {
      best_s = s;
      best_w = w;
    }
  }
  return best_s;
}

void main(tensor pair_out, tensor pair_map, tensor res_buf, tensor out_buf, tensor group_meta,
          int h_blocks_per_tile, int res_mode, int top_k,
          int max_split_k, int valid_inter, int max_pairs, int num_workers) {
  const int hidden = get_dim_size(out_buf, 0);
  const int num_tokens = get_dim_size(out_buf, 1);
  int split_k = 1;
  if (max_split_k > 1 && (hidden & 511) == 0 && hidden >= 512) {
    const int max_groups = get_dim_size(group_meta, 1);
    const int compact_layout = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
    const int raw_groups = s_i32_ld_g(gen_addr((int5){compact_layout ? 63 : 15, 0, 0, 0, 0},
                                               group_meta));
    const int active_groups = s_i32_min(max_groups, raw_groups);
    if (active_groups > 0) {
      split_k = moe_acc_choose_split_k(
          active_groups * (hidden >> 9), valid_inter >> 5, max_split_k, num_workers);
    }
  }
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int tok = begin[1]; tok < end[1]; ++tok) {
    if (tok >= num_tokens) continue;
    int rows[64];
    int n_hit = 0;
    int5 pm = {0, tok, 0, 0, 0};
    for (int k = 0; k < top_k; ++k) {
      const int r = s_i32_ld_g(gen_addr(pm, pair_map));
      pm[0] += 1;
      if (r >= 0) rows[n_hit++] = r;
    }
    if (res_mode == 1 && n_hit == 0) continue;

    for (int hb_tile = begin[0]; hb_tile < end[0]; ++hb_tile) {
      const int b_start = hb_tile * h_blocks_per_tile;
      const int b_end = b_start + h_blocks_per_tile;
      for (int b = b_start; b < b_end; ++b) {
        const int h0 = b << 8;
        if (h0 >= hidden) break;
        const int valid_h = s_i32_min(256, hidden - h0);

        if (valid_h == 256) {
          float64 a0 = 0.0f;
          float64 a1 = 0.0f;
          float64 a2 = 0.0f;
          float64 a3 = 0.0f;
          if (res_mode == 1) {
#ifdef MOE_ACC_F32
            a0 = v_f32_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, out_buf);
            a1 = v_f32_ld_tnsr_b((int5){h0 + 64, tok, 0, 0, 0}, out_buf);
            a2 = v_f32_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, out_buf);
            a3 = v_f32_ld_tnsr_b((int5){h0 + 192, tok, 0, 0, 0}, out_buf);
#else
            float128 e0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, out_buf), SW_LINEAR);
            float128 e1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, out_buf), SW_LINEAR);
            a0 = e0.v1; a1 = e0.v2; a2 = e1.v1; a3 = e1.v2;
#endif
          } else if (res_mode == 2) {
#ifdef MOE_ACC_F32
            a0 = v_f32_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, res_buf);
            a1 = v_f32_ld_tnsr_b((int5){h0 + 64, tok, 0, 0, 0}, res_buf);
            a2 = v_f32_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, res_buf);
            a3 = v_f32_ld_tnsr_b((int5){h0 + 192, tok, 0, 0, 0}, res_buf);
#else
            float128 e0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, res_buf), SW_LINEAR);
            float128 e1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, res_buf), SW_LINEAR);
            a0 = e0.v1; a1 = e0.v2; a2 = e1.v1; a3 = e1.v2;
#endif
          }
          for (int ks = 0; ks < split_k; ++ks) {
            const int row_off = ks * max_pairs;
            #pragma clang loop unroll_count(2)
            for (int i = 0; i < n_hit; ++i) {
              const int r = rows[i] + row_off;
              a0 += v_f32_ld_tnsr_b((int5){h0, r, 0, 0, 0}, pair_out);
              a1 += v_f32_ld_tnsr_b((int5){h0 + 64, r, 0, 0, 0}, pair_out);
              a2 += v_f32_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, pair_out);
              a3 += v_f32_ld_tnsr_b((int5){h0 + 192, r, 0, 0, 0}, pair_out);
            }
          }
#ifdef MOE_ACC_F32
          v_f32_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf, a0);
          v_f32_st_tnsr((int5){h0 + 64, tok, 0, 0, 0}, out_buf, a1);
          v_f32_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf, a2);
          v_f32_st_tnsr((int5){h0 + 192, tok, 0, 0, 0}, out_buf, a3);
#else
          float128 p0 = {a0, a1};
          float128 p1 = {a2, a3};
          v_bf16_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128(p0, SW_LINEAR | SW_RHNE));
          v_bf16_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128(p1, SW_LINEAR | SW_RHNE));
#endif
        } else {
          for (int sub = 0; sub < valid_h; sub += 128) {
            const int col = h0 + sub;
            const int rem = s_i32_min(128, valid_h - sub);
            float64 a0 = 0.0f;
            float64 a1 = 0.0f;
            if (res_mode == 1) {
#ifdef MOE_ACC_F32
              a0 = v_f32_ld_tnsr_b((int5){col, tok, 0, 0, 0}, out_buf);
              if (rem > 64) {
                a1 = v_f32_ld_tnsr_b((int5){col + 64, tok, 0, 0, 0}, out_buf);
              }
#else
              float128 e0 = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, out_buf), SW_LINEAR);
              a0 = e0.v1; a1 = e0.v2;
#endif
            } else if (res_mode == 2) {
#ifdef MOE_ACC_F32
              a0 = v_f32_ld_tnsr_b((int5){col, tok, 0, 0, 0}, res_buf);
              if (rem > 64) {
                a1 = v_f32_ld_tnsr_b((int5){col + 64, tok, 0, 0, 0}, res_buf);
              }
#else
              float128 e0 = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, res_buf), SW_LINEAR);
              a0 = e0.v1; a1 = e0.v2;
#endif
            }
            for (int i = 0; i < n_hit; ++i) {
              const int r = rows[i];
              a0 += v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, pair_out);
              if (rem > 64) {
                a1 += v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, pair_out);
              }
            }
#ifdef MOE_ACC_F32
            if (rem >= 64) {
              v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, out_buf, a0);
            } else {
              v_f32_st_tnsr_partial((int5){col, tok, 0, 0, 0}, out_buf, a0, (char)(rem - 1), 0);
            }
            if (rem > 64) {
              if (rem >= 128) {
                v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, out_buf, a1);
              } else {
                v_f32_st_tnsr_partial((int5){col + 64, tok, 0, 0, 0}, out_buf, a1,
                                      (char)(rem - 65), 0);
              }
            }
#else
            float128 pair = {a0, a1};
            bfloat128 bf = convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
            if (rem == 128) {
              v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out_buf, bf);
            } else {
              v_bf16_st_tnsr_partial((int5){col, tok, 0, 0, 0}, out_buf, bf, (char)(rem - 1), 0);
            }
#endif
          }
        }
      }
    }
  }
}
