// SPDX-License-Identifier: Apache-2.0
// Pure-VPU MoE router Top-K with softmax, sigmoid or sqrtsoftplus scoring and optional
// routing bias + renormalization. Supports both float32 and bf16 logits.
#include "tpc_math_safe.h"

void main(tensor logits, tensor correction_bias, tensor topk_weights, tensor topk_ids,
#ifdef MOE_TOPK_FUSE_GROUP_T1
          tensor group_meta, tensor pair_map,
#else
          tensor valid_rows_buf,
#endif
          int top_k, int scoring_mode, int renormalize, int has_bias, float routed_scale
#ifdef MOE_TOPK_FUSE_GROUP_T1
          , int local_begin, int local_experts
#else
          , int valid_rows_mode
#endif
          ) {
  const int num_experts = get_dim_size(logits, 0);
  const int rows = get_dim_size(logits, 1);
  const int num_chunks = (num_experts + 63) / 64;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();
  const float neg_inf = -1.0f / 0.0f;
  const char out_cnt = (char)(top_k - 1);
#ifndef MOE_TOPK_FUSE_GROUP_T1
  int eff_rows = rows;
  if (valid_rows_mode != 0) {
    const int lo = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, valid_rows_buf));
    if (valid_rows_mode == 1) {
      eff_rows = s_i32_max(0, s_i32_min(rows, lo));
    } else {
      const int hi = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, valid_rows_buf));
      if (hi < 0) {
        eff_rows = 0;
      } else if (hi == 0 && lo >= 0 && lo < rows) {
        eff_rows = lo;
      }
    }
  }
#endif

  // Pure-VPU state in VLM (0 SFUs -> max 16 KiB frame used for E<=2048).
  float64 choice_vlm[32];
  float64 weight_vlm[32];

  // Register-only fast path for sigmoid scoring with E == 256:
  // preloads bias once into choice_vlm[0..3] (zero extra frame bytes), pipelines 2x exp+rcp in VRF,
  // and keeps all 4 choice + weight vectors in VRF registers across the top_k loop.
  if (scoring_mode == 1 && num_experts == 256) {
    if (has_bias != 0) {
      choice_vlm[0] = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, correction_bias);
      choice_vlm[1] = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, correction_bias);
      choice_vlm[2] = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, correction_bias);
      choice_vlm[3] = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, correction_bias);
    }
    for (int row = begin[0]; row < end[0]; ++row) {
      if (row >= rows) continue;
#ifndef MOE_TOPK_FUSE_GROUP_T1
      if (row >= eff_rows) {
        int5 out_pos = {0, row, 0, 0, 0};
        v_f32_st_tnsr_partial(out_pos, topk_weights, (float64)0.0f, out_cnt, 0);
        v_i32_st_tnsr_partial(out_pos, topk_ids, (int64)(-1), out_cnt, 0);
        continue;
      }
#endif
      for (int c = 0; c < 4; ++c) {
        int5 pos = {c * 64, row, 0, 0, 0};
#ifdef MOE_TOPK_BF16
        float64 x = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b(pos, logits, 63, 0), SW_LINEAR).v1;
#else
        float64 x = v_f32_ld_tnsr_b(pos, logits);
#endif
        float64 w = tpc_sigmoid_f32_safe(x);
        weight_vlm[c] = w;
        choice_vlm[4 + c] = (has_bias != 0) ? (w + choice_vlm[c]) : w;
      }

      float64 out_w = 0.0f;
      int64 out_id = 0;
#ifdef MOE_TOPK_FUSE_GROUP_T1
      int64 pm_vec = (int64)(-1);
#endif
      for (int t = 0; t < top_k; ++t) {
        float64 c0 = choice_vlm[4], c1 = choice_vlm[5];
        float64 best_val = v_f32_max_b(c0, c1);
        int64 best_idx = v_i32_sel_grt_f32_b(c1, c0, lane + 64, lane);
        float64 c2 = choice_vlm[6], c3 = choice_vlm[7];
        float64 bv23 = v_f32_max_b(c2, c3);
        int64 bi23 = v_i32_sel_grt_f32_b(c3, c2, lane + 192, lane + 128);
        best_idx = v_i32_sel_grt_f32_b(bv23, best_val, bi23, best_idx);
        best_val = v_f32_max_b(best_val, bv23);

        float64 maximum = v_f32_reduce_nolut_max(best_val);
        int64 win_idx_v = v_i32_reduce_nolut_min(
            v_i32_sel_eq_f32_b(best_val, maximum, best_idx, 0x7fffffff));

        float64 win_w_v;
        if (has_bias == 0) {
          win_w_v = maximum;
          choice_vlm[4] = v_f32_sel_eq_i32_b(lane, win_idx_v, neg_inf, choice_vlm[4]);
          choice_vlm[5] = v_f32_sel_eq_i32_b(lane + 64, win_idx_v, neg_inf, choice_vlm[5]);
          choice_vlm[6] = v_f32_sel_eq_i32_b(lane + 128, win_idx_v, neg_inf, choice_vlm[6]);
          choice_vlm[7] = v_f32_sel_eq_i32_b(lane + 192, win_idx_v, neg_inf, choice_vlm[7]);
        } else {
          float64 hw = v_f32_sel_eq_i32_b(lane, win_idx_v, weight_vlm[0], 0.0f);
          hw = v_f32_sel_eq_i32_b(lane + 64, win_idx_v, weight_vlm[1], hw);
          hw = v_f32_sel_eq_i32_b(lane + 128, win_idx_v, weight_vlm[2], hw);
          hw = v_f32_sel_eq_i32_b(lane + 192, win_idx_v, weight_vlm[3], hw);
          choice_vlm[4] = v_f32_sel_eq_i32_b(lane, win_idx_v, neg_inf, choice_vlm[4]);
          choice_vlm[5] = v_f32_sel_eq_i32_b(lane + 64, win_idx_v, neg_inf, choice_vlm[5]);
          choice_vlm[6] = v_f32_sel_eq_i32_b(lane + 128, win_idx_v, neg_inf, choice_vlm[6]);
          choice_vlm[7] = v_f32_sel_eq_i32_b(lane + 192, win_idx_v, neg_inf, choice_vlm[7]);
          win_w_v = v_f32_reduce_nolut_add(hw);
        }
        int64 fallback_idx = v_i32_sel_less_i32_b(win_idx_v, 256, win_idx_v, 0);
        out_w = v_f32_sel_eq_i32_b(lane, t, win_w_v, out_w);
        out_id = v_i32_sel_eq_i32_b(lane, t, fallback_idx, out_id);
#ifdef MOE_TOPK_FUSE_GROUP_T1
        if (row == 0) {
          const int64 le_v = fallback_idx - local_begin;
          const uint64 u_le = (uint64)le_v;
          const int64 loc_le  = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, le_v, -1);
          const int64 loc_cnt = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, 1, 0);
          const int64 loc_pm  = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, t, -1);
          pm_vec = v_i32_sel_eq_i32_b(lane, t, loc_pm, pm_vec);
          int64 gm = 0;
          gm = v_i32_sel_eq_i32_b(lane, 0, loc_le, gm);
          gm = v_i32_sel_eq_i32_b(lane, 1, loc_cnt, gm);
          gm = v_i32_sel_eq_i32_b(lane, 2, t, gm);
          gm = v_i32_sel_eq_i32_b(lane, 20, t, gm);
          if (t == 0) {
            gm = v_i32_sel_eq_i32_b(lane, 62, 1, gm);
            gm = v_i32_sel_eq_i32_b(lane, 63, top_k, gm);
          }
          v_i32_st_tnsr((int5){0, t, 0, 0, 0}, group_meta, gm);
        }
#endif
      }

      if (renormalize != 0) {
        float64 w_sum = v_f32_reduce_nolut_add(out_w);
        float64 inv_w = tpc_rcp_nonneg_f32(w_sum + 1e-20f);
        out_w = out_w * (routed_scale * inv_w);
      } else {
        out_w = out_w * routed_scale;
      }

      int5 out_pos = {0, row, 0, 0, 0};
      v_f32_st_tnsr_partial(out_pos, topk_weights, out_w, out_cnt, 0);
      v_i32_st_tnsr_partial(out_pos, topk_ids, out_id, out_cnt, 0);
#ifdef MOE_TOPK_FUSE_GROUP_T1
      if (row == 0) {
        v_i32_st_tnsr_partial(out_pos, pair_map, pm_vec, out_cnt, 0);
      }
#endif
    }
    return;
  }

  for (int row = begin[0]; row < end[0]; ++row) {
    if (row >= rows) continue;
#ifndef MOE_TOPK_FUSE_GROUP_T1
    if (row >= eff_rows) {
      int5 out_pos = {0, row, 0, 0, 0};
      v_f32_st_tnsr_partial(out_pos, topk_weights, (float64)0.0f, out_cnt, 0);
      v_i32_st_tnsr_partial(out_pos, topk_ids, (int64)(-1), out_cnt, 0);
      continue;
    }
#endif

    if (scoring_mode == 0) {
      // Softmax scoring: pass 1 finds row max and caches raw logits in weight_vlm.
      float64 max_vec = neg_inf;
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        const char cnt = (char)(valid - 1);
        int5 pos = {col, row, 0, 0, 0};
#ifdef MOE_TOPK_BF16
        float64 x = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b(pos, logits, cnt, 0), SW_LINEAR).v1;
#else
        float64 x = v_f32_ld_tnsr_partial_b(pos, logits, cnt, 0);
#endif
        float64 x_valid = v_f32_sel_less_i32_b(lane, valid, x, neg_inf);
        weight_vlm[c] = x_valid;
        max_vec = v_f32_max_b(max_vec, x_valid);
      }
      float64 row_max = v_f32_reduce_nolut_max(max_vec);
      // Guard against all -Inf row so exp(-Inf - (-Inf)) does not form NaN.
      float64 safe_max = v_f32_sel_leq_f32_b(row_max, -3.4e38f, 0.0f, row_max);

      float64 sum_vec = 0.0f;
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        float64 x_valid = weight_vlm[c];
        float64 diff = x_valid - safe_max;
        float64 e = tpc_exp_f32_safe(diff);
        e = v_f32_sel_less_i32_b(lane, valid, e, 0.0f);
        if (has_bias == 0) {
          // Rank raw logits when unbiased to preserve strict ordering even under exp underflow.
          choice_vlm[c] = x_valid;
        }
        weight_vlm[c] = e;
        sum_vec = sum_vec + e;
      }
      float64 inv_sum = tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(sum_vec) + 1e-20f);
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        float64 probs = weight_vlm[c] * inv_sum;
        weight_vlm[c] = probs;
        if (has_bias != 0) {
          const char cnt = (char)(valid - 1);
          int5 bpos = {col, 0, 0, 0, 0};
          float64 b = v_f32_ld_tnsr_partial_b(bpos, correction_bias, cnt, 0);
          float64 ch = probs + b;
          choice_vlm[c] = v_f32_sel_less_i32_b(lane, valid, ch, neg_inf);
        }
      }
    } else {
      // Sigmoid or sqrtsoftplus scoring: single pass loads logits + optional bias.
      for (int c = 0; c < num_chunks; ++c) {
        const int col = c * 64;
        const int valid = s_i32_min(64, num_experts - col);
        const char cnt = (char)(valid - 1);
        int5 pos = {col, row, 0, 0, 0};
#ifdef MOE_TOPK_BF16
        float64 x = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b(pos, logits, cnt, 0), SW_LINEAR).v1;
#else
        float64 x = v_f32_ld_tnsr_partial_b(pos, logits, cnt, 0);
#endif
        float64 s;
        if (scoring_mode == 1) {
          s = tpc_sigmoid_f32_safe(x);
        } else {
          // For x < -30, sqrt(softplus(x)) ~= exp(x/2), avoiding FP32
          // softplus underflow. Below about -174 the score itself flushes to
          // zero on device (P-NUM-03).
          float64 regular = tpc_sqrt_f32_safe(tpc_softplus_f32_safe(x, 1.0f, 20.0f));
          s = v_f32_sel_less_f32_b(x, -30.0f, tpc_exp_f32_safe(0.5f * x), regular);
        }
        s = v_f32_sel_less_i32_b(lane, valid, s, 0.0f);
        weight_vlm[c] = s;
        float64 ch = s;
        if (has_bias != 0) {
          int5 bpos = {col, 0, 0, 0, 0};
          ch = ch + v_f32_ld_tnsr_partial_b(bpos, correction_bias, cnt, 0);
        }
        choice_vlm[c] = v_f32_sel_less_i32_b(lane, valid, ch, neg_inf);
      }
    }

    float64 out_w = 0.0f;
    int64 out_id = 0;
#ifdef MOE_TOPK_FUSE_GROUP_T1
    int64 pm_vec = (int64)(-1);
#endif
    for (int t = 0; t < top_k; ++t) {
      float64 best_val = neg_inf;
      int64 best_idx = 0x7fffffff;
      for (int c = 0; c < num_chunks; ++c) {
        float64 v = choice_vlm[c];
        int64 idx = lane + (c * 64);
        best_idx = v_i32_sel_grt_f32_b(v, best_val, idx, best_idx);
        best_val = v_f32_max_b(best_val, v);
      }
      float64 maximum = v_f32_reduce_nolut_max(best_val);
      int64 win_idx_v = v_i32_reduce_nolut_min(
          v_i32_sel_eq_f32_b(best_val, maximum, best_idx, 0x7fffffff));
      float64 win_w_v = 0.0f;
      for (int c = 0; c < num_chunks; ++c) {
        int64 idx = lane + (c * 64);
        int64 hit = v_i32_sel_eq_i32_b(idx, win_idx_v, 1, 0);
        win_w_v = win_w_v + v_f32_sel_eq_i32_b(hit, 1, weight_vlm[c], 0.0f);
        choice_vlm[c] = v_f32_sel_eq_i32_b(hit, 1, neg_inf, choice_vlm[c]);
      }
      win_w_v = v_f32_reduce_nolut_add(win_w_v);
      int64 fallback_idx = v_i32_sel_less_i32_b(win_idx_v, num_experts, win_idx_v, 0);
      out_w = v_f32_sel_eq_i32_b(lane, t, win_w_v, out_w);
      out_id = v_i32_sel_eq_i32_b(lane, t, fallback_idx, out_id);
#ifdef MOE_TOPK_FUSE_GROUP_T1
      if (row == 0) {
        const int64 le_v = fallback_idx - local_begin;
        const uint64 u_le = (uint64)le_v;
        const int64 loc_le  = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, le_v, -1);
        const int64 loc_cnt = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, 1, 0);
        const int64 loc_pm  = v_i32_sel_less_u32_b(u_le, (uint64)local_experts, t, -1);
        pm_vec = v_i32_sel_eq_i32_b(lane, t, loc_pm, pm_vec);
        int64 gm = 0;
        gm = v_i32_sel_eq_i32_b(lane, 0, loc_le, gm);
        gm = v_i32_sel_eq_i32_b(lane, 1, loc_cnt, gm);
        gm = v_i32_sel_eq_i32_b(lane, 2, t, gm);
        gm = v_i32_sel_eq_i32_b(lane, 20, t, gm);
        if (t == 0) {
          gm = v_i32_sel_eq_i32_b(lane, 62, 1, gm);
          gm = v_i32_sel_eq_i32_b(lane, 63, top_k, gm);
        }
        v_i32_st_tnsr((int5){0, t, 0, 0, 0}, group_meta, gm);
      }
#endif
    }

    if (renormalize != 0) {
      float64 w_sum = v_f32_reduce_nolut_add(out_w);
      float64 inv_w = tpc_rcp_nonneg_f32(w_sum + 1e-20f);
      out_w = out_w * (routed_scale * inv_w);
    } else {
      out_w = out_w * routed_scale;
    }

    int5 out_pos = {0, row, 0, 0, 0};
    v_f32_st_tnsr_partial(out_pos, topk_weights, out_w, out_cnt, 0);
    v_i32_st_tnsr_partial(out_pos, topk_ids, out_id, out_cnt, 0);
#ifdef MOE_TOPK_FUSE_GROUP_T1
    if (row == 0) {
      v_i32_st_tnsr_partial(out_pos, pair_map, pm_vec, out_cnt, 0);
    }
#endif
  }
}
