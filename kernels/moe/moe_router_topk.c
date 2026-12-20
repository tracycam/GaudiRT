// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT MoE router Top-K with softmax, sigmoid or sqrtsoftplus scoring and optional
// routing bias + renormalization. Supports float32/bf16 logits generically for all E <= 2048.
// Uses ONE clamped 4-row SIMD-packed path (tpc_simd_pack.h) for all E <= 512 (zero tail copy)
// and a compact 1-row fallback only for 512 < E <= 2048.
#include "tpc_simd_pack.h"

static inline float64 router_load_chunk(tensor logits, int col, int row, int valid) {
  int5 pos = {col, row, 0, 0, 0};
#ifdef MOE_TOPK_BF16
  return convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_partial_b(pos, logits, (char)(valid - 1), 0), SW_LINEAR).v1;
#else
  return (valid == 64) ? v_f32_ld_tnsr_b(pos, logits)
                       : v_f32_ld_tnsr_partial_b(pos, logits, (char)(valid - 1), 0);
#endif
}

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
  const int full_chunks = num_experts >> 6;
  const int tail = num_experts & 63;
  const int num_chunks = full_chunks + (tail != 0 ? 1 : 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0];
  const int r_end = s_i32_min(end[0], rows);
  if (r_begin >= r_end) return;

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
      if (hi < 0) eff_rows = 0;
      else if (hi == 0 && lo >= 0 && lo < rows) eff_rows = lo;
    }
  }
#else
  const int eff_rows = rows;
#endif
  const int active_end = s_i32_min(r_end, eff_rows);

  // 24 KiB VLM (0 SFUs -> 64 KiB VLM): 4 rows x 8 chunks for E <= 512, or 1 row x 32 for E <= 2048.
  float64 choice_vlm[32];
  float64 weight_vlm[32];
  float64 bias_vlm[32];

  if (has_bias != 0 && r_begin < active_end) {
    for (int c = 0; c < num_chunks; ++c) {
      const int valid = (c < full_chunks) ? 64 : tail;
      bias_vlm[c] = (valid == 64)
          ? v_f32_ld_tnsr_b((int5){c * 64, 0, 0, 0, 0}, correction_bias)
          : v_f32_ld_tnsr_partial_b((int5){c * 64, 0, 0, 0, 0}, correction_bias, (char)(valid - 1), 0);
    }
  }

  const int need_weight_lookup = (has_bias != 0 || scoring_mode == 0);
  int row = r_begin;

#ifndef MOE_TOPK_FUSE_GROUP_T1
  // Single unified clamped 4-row SIMD-packed loop for ALL E <= 512 (handles any row count with 0 tail copy!).
  if (num_chunks <= 8 && row < active_end) {
    TPC_PACK_INIT_MASKS(m4, m2, m1);
    const int last_row = active_end - 1;
    for (; row < active_end; row += 4) {
      const int r0 = row;
      const int r1 = s_i32_min(row + 1, last_row);
      const int r2 = s_i32_min(row + 2, last_row);
      const int r3 = s_i32_min(row + 3, last_row);

      if (scoring_mode == 0) {
        float64 mx0 = neg_inf, mx1 = neg_inf, mx2 = neg_inf, mx3 = neg_inf;
        for (int c = 0; c < num_chunks; ++c) {
          const int col = c * 64, valid = (c < full_chunks) ? 64 : tail;
          float64 x0 = router_load_chunk(logits, col, r0, valid);
          float64 x1 = router_load_chunk(logits, col, r1, valid);
          float64 x2 = router_load_chunk(logits, col, r2, valid);
          float64 x3 = router_load_chunk(logits, col, r3, valid);
          if (valid < 64) {
            x0 = v_f32_sel_less_i32_b(lane, tail, x0, neg_inf);
            x1 = v_f32_sel_less_i32_b(lane, tail, x1, neg_inf);
            x2 = v_f32_sel_less_i32_b(lane, tail, x2, neg_inf);
            x3 = v_f32_sel_less_i32_b(lane, tail, x3, neg_inf);
          }
          weight_vlm[c] = x0; weight_vlm[8 + c] = x1;
          weight_vlm[16 + c] = x2; weight_vlm[24 + c] = x3;
          mx0 = v_f32_max_b(mx0, x0); mx1 = v_f32_max_b(mx1, x1);
          mx2 = v_f32_max_b(mx2, x2); mx3 = v_f32_max_b(mx3, x3);
        }
        float64 rmp = tpc_pack4_reduce_max_f32(mx0, mx1, mx2, mx3, m4, m2, m1);
        rmp = v_f32_sel_leq_f32_b(rmp, -3.4e38f, 0.0f, rmp);
        float64 sm0, sm1, sm2, sm3;
        TPC_UNPACK_DG4_F32(rmp, sm0, sm1, sm2, sm3);

        float64 su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
        for (int c = 0; c < num_chunks; ++c) {
          float64 x0 = weight_vlm[c], x1 = weight_vlm[8 + c];
          float64 x2 = weight_vlm[16 + c], x3 = weight_vlm[24 + c];
          float64 e0, e1, e2, e3;
          TPC_EXP4_F32_SAFE(x0 - sm0, x1 - sm1, x2 - sm2, x3 - sm3, e0, e1, e2, e3);
          if (c == full_chunks) {
            e0 = v_f32_sel_less_i32_b(lane, tail, e0, 0.0f);
            e1 = v_f32_sel_less_i32_b(lane, tail, e1, 0.0f);
            e2 = v_f32_sel_less_i32_b(lane, tail, e2, 0.0f);
            e3 = v_f32_sel_less_i32_b(lane, tail, e3, 0.0f);
          }
          if (has_bias == 0) {
            choice_vlm[c] = x0; choice_vlm[8 + c] = x1;
            choice_vlm[16 + c] = x2; choice_vlm[24 + c] = x3;
          }
          weight_vlm[c] = e0; weight_vlm[8 + c] = e1;
          weight_vlm[16 + c] = e2; weight_vlm[24 + c] = e3;
          su0 = su0 + e0; su1 = su1 + e1; su2 = su2 + e2; su3 = su3 + e3;
        }
        float64 invp = tpc_rcp_nonneg_f32(tpc_pack4_reduce_add_f32(su0, su1, su2, su3, m4, m2, m1) + 1e-20f);
        float64 is0, is1, is2, is3;
        TPC_UNPACK_DG4_F32(invp, is0, is1, is2, is3);
        for (int c = 0; c < num_chunks; ++c) {
          float64 p0 = weight_vlm[c] * is0, p1 = weight_vlm[8 + c] * is1;
          float64 p2 = weight_vlm[16 + c] * is2, p3 = weight_vlm[24 + c] * is3;
          weight_vlm[c] = p0; weight_vlm[8 + c] = p1;
          weight_vlm[16 + c] = p2; weight_vlm[24 + c] = p3;
          if (has_bias != 0) {
            float64 bv = bias_vlm[c];
            float64 c0 = p0 + bv, c1 = p1 + bv, c2 = p2 + bv, c3 = p3 + bv;
            if (c == full_chunks) {
              c0 = v_f32_sel_less_i32_b(lane, tail, c0, neg_inf);
              c1 = v_f32_sel_less_i32_b(lane, tail, c1, neg_inf);
              c2 = v_f32_sel_less_i32_b(lane, tail, c2, neg_inf);
              c3 = v_f32_sel_less_i32_b(lane, tail, c3, neg_inf);
            }
            choice_vlm[c] = c0; choice_vlm[8 + c] = c1;
            choice_vlm[16 + c] = c2; choice_vlm[24 + c] = c3;
          }
        }
      } else {
        for (int c = 0; c < num_chunks; ++c) {
          const int col = c * 64, valid = (c < full_chunks) ? 64 : tail;
          float64 x0 = router_load_chunk(logits, col, r0, valid);
          float64 x1 = router_load_chunk(logits, col, r1, valid);
          float64 x2 = router_load_chunk(logits, col, r2, valid);
          float64 x3 = router_load_chunk(logits, col, r3, valid);
          float64 s0, s1, s2, s3;
          if (scoring_mode == 1) {
            TPC_SIGMOID4_F32_SAFE(x0, x1, x2, x3, s0, s1, s2, s3);
          } else {
            TPC_SQRTSOFTPLUS4_F32_SAFE(x0, x1, x2, x3, s0, s1, s2, s3);
          }
          if (valid < 64) {
            s0 = v_f32_sel_less_i32_b(lane, tail, s0, 0.0f);
            s1 = v_f32_sel_less_i32_b(lane, tail, s1, 0.0f);
            s2 = v_f32_sel_less_i32_b(lane, tail, s2, 0.0f);
            s3 = v_f32_sel_less_i32_b(lane, tail, s3, 0.0f);
          }
          float64 bv = (has_bias != 0) ? bias_vlm[c] : (float64)0.0f;
          if (has_bias != 0) {
            weight_vlm[c] = s0; weight_vlm[8 + c] = s1;
            weight_vlm[16 + c] = s2; weight_vlm[24 + c] = s3;
          }
          float64 c0 = s0 + bv, c1 = s1 + bv, c2 = s2 + bv, c3 = s3 + bv;
          if (valid < 64) {
            c0 = v_f32_sel_less_i32_b(lane, tail, c0, neg_inf);
            c1 = v_f32_sel_less_i32_b(lane, tail, c1, neg_inf);
            c2 = v_f32_sel_less_i32_b(lane, tail, c2, neg_inf);
            c3 = v_f32_sel_less_i32_b(lane, tail, c3, neg_inf);
          }
          choice_vlm[c] = c0; choice_vlm[8 + c] = c1;
          choice_vlm[16 + c] = c2; choice_vlm[24 + c] = c3;
        }
      }

      float64 ow0 = 0.0f, ow1 = 0.0f, ow2 = 0.0f, ow3 = 0.0f;
      int64 oi0 = 0, oi1 = 0, oi2 = 0, oi3 = 0;
      int64 pw0 = -1, pw1 = -1, pw2 = -1, pw3 = -1;

      for (int t = 0; t < top_k; ++t) {
        float64 bv0 = choice_vlm[0], bv1 = choice_vlm[8], bv2 = choice_vlm[16], bv3 = choice_vlm[24];
        if (t > 0) {
          bv0 = v_f32_sel_eq_i32_b(lane, pw0, neg_inf, bv0); choice_vlm[0] = bv0;
          bv1 = v_f32_sel_eq_i32_b(lane, pw1, neg_inf, bv1); choice_vlm[8] = bv1;
          bv2 = v_f32_sel_eq_i32_b(lane, pw2, neg_inf, bv2); choice_vlm[16] = bv2;
          bv3 = v_f32_sel_eq_i32_b(lane, pw3, neg_inf, bv3); choice_vlm[24] = bv3;
        }
        int64 bi0 = lane, bi1 = lane, bi2 = lane, bi3 = lane;
        for (int c = 1; c < num_chunks; ++c) {
          float64 v0 = choice_vlm[c], v1 = choice_vlm[8 + c];
          float64 v2 = choice_vlm[16 + c], v3 = choice_vlm[24 + c];
          int64 idx = lane + (c * 64);
          if (t > 0) {
            v0 = v_f32_sel_eq_i32_b(idx, pw0, neg_inf, v0); choice_vlm[c] = v0;
            v1 = v_f32_sel_eq_i32_b(idx, pw1, neg_inf, v1); choice_vlm[8 + c] = v1;
            v2 = v_f32_sel_eq_i32_b(idx, pw2, neg_inf, v2); choice_vlm[16 + c] = v2;
            v3 = v_f32_sel_eq_i32_b(idx, pw3, neg_inf, v3); choice_vlm[24 + c] = v3;
          }
          bi0 = v_i32_sel_grt_f32_b(v0, bv0, idx, bi0); bv0 = v_f32_max_b(bv0, v0);
          bi1 = v_i32_sel_grt_f32_b(v1, bv1, idx, bi1); bv1 = v_f32_max_b(bv1, v1);
          bi2 = v_i32_sel_grt_f32_b(v2, bv2, idx, bi2); bv2 = v_f32_max_b(bv2, v2);
          bi3 = v_i32_sel_grt_f32_b(v3, bv3, idx, bi3); bv3 = v_f32_max_b(bv3, v3);
        }

        float64 mx0, mx1, mx2, mx3;
        TPC_UNPACK_DG4_F32(tpc_pack4_reduce_max_f32(bv0, bv1, bv2, bv3, m4, m2, m1), mx0, mx1, mx2, mx3);
        int64 winp = tpc_pack4_reduce_min_i32(
            v_i32_sel_eq_f32_b(bv0, mx0, bi0, 0x7fffffff),
            v_i32_sel_eq_f32_b(bv1, mx1, bi1, 0x7fffffff),
            v_i32_sel_eq_f32_b(bv2, mx2, bi2, 0x7fffffff),
            v_i32_sel_eq_f32_b(bv3, mx3, bi3, 0x7fffffff), m4, m2, m1);
        TPC_UNPACK_DG4_I32(winp, pw0, pw1, pw2, pw3);

        float64 ww0, ww1, ww2, ww3;
        if (need_weight_lookup == 0) {
          ww0 = v_f32_sel_less_i32_b(pw0, num_experts, mx0, 0.0f);
          ww1 = v_f32_sel_less_i32_b(pw1, num_experts, mx1, 0.0f);
          ww2 = v_f32_sel_less_i32_b(pw2, num_experts, mx2, 0.0f);
          ww3 = v_f32_sel_less_i32_b(pw3, num_experts, mx3, 0.0f);
        } else {
          float64 hw0 = 0.0f, hw1 = 0.0f, hw2 = 0.0f, hw3 = 0.0f;
          for (int c = 0; c < num_chunks; ++c) {
            int64 idx = lane + (c * 64);
            hw0 = v_f32_sel_eq_i32_b(idx, pw0, weight_vlm[c], hw0);
            hw1 = v_f32_sel_eq_i32_b(idx, pw1, weight_vlm[8 + c], hw1);
            hw2 = v_f32_sel_eq_i32_b(idx, pw2, weight_vlm[16 + c], hw2);
            hw3 = v_f32_sel_eq_i32_b(idx, pw3, weight_vlm[24 + c], hw3);
          }
          TPC_UNPACK_DG4_F32(tpc_pack4_reduce_add_f32(hw0, hw1, hw2, hw3, m4, m2, m1), ww0, ww1, ww2, ww3);
        }

        ow0 = v_f32_sel_eq_i32_b(lane, t, ww0, ow0);
        ow1 = v_f32_sel_eq_i32_b(lane, t, ww1, ow1);
        ow2 = v_f32_sel_eq_i32_b(lane, t, ww2, ow2);
        ow3 = v_f32_sel_eq_i32_b(lane, t, ww3, ow3);
        oi0 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw0, num_experts, pw0, 0), oi0);
        oi1 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw1, num_experts, pw1, 0), oi1);
        oi2 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw2, num_experts, pw2, 0), oi2);
        oi3 = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_i32_b(pw3, num_experts, pw3, 0), oi3);
      }

      if (renormalize != 0) {
        float64 sc_p = routed_scale * tpc_rcp_nonneg_f32(
            tpc_pack4_reduce_add_f32(ow0, ow1, ow2, ow3, m4, m2, m1) + 1e-20f);
        float64 s0, s1, s2, s3;
        TPC_UNPACK_DG4_F32(sc_p, s0, s1, s2, s3);
        ow0 = ow0 * s0; ow1 = ow1 * s1; ow2 = ow2 * s2; ow3 = ow3 * s3;
      } else {
        ow0 = ow0 * routed_scale; ow1 = ow1 * routed_scale;
        ow2 = ow2 * routed_scale; ow3 = ow3 * routed_scale;
      }

      v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, topk_weights, ow0, out_cnt, 0);
      v_i32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, topk_ids, oi0, out_cnt, 0);
      if (row + 1 < active_end) {
        v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, topk_weights, ow1, out_cnt, 0);
        v_i32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, topk_ids, oi1, out_cnt, 0);
      }
      if (row + 2 < active_end) {
        v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, topk_weights, ow2, out_cnt, 0);
        v_i32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, topk_ids, oi2, out_cnt, 0);
      }
      if (row + 3 < active_end) {
        v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, topk_weights, ow3, out_cnt, 0);
        v_i32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, topk_ids, oi3, out_cnt, 0);
      }
    }
    row = active_end;
  }
#endif

  // Compact 1-row path: only reached for padded rows (>= eff_rows), E > 512, or T1-fused.
  for (; row < r_end; ++row) {
#ifndef MOE_TOPK_FUSE_GROUP_T1
    if (row >= eff_rows) {
      int5 out_pos = {0, row, 0, 0, 0};
      v_f32_st_tnsr_partial(out_pos, topk_weights, (float64)0.0f, out_cnt, 0);
      v_i32_st_tnsr_partial(out_pos, topk_ids, (int64)(-1), out_cnt, 0);
      continue;
    }
#endif
    if (scoring_mode == 0) {
      float64 max_vec = neg_inf;
      for (int c = 0; c < num_chunks; ++c) {
        const int valid = (c < full_chunks) ? 64 : tail;
        float64 xv = router_load_chunk(logits, c * 64, row, valid);
        if (valid < 64) xv = v_f32_sel_less_i32_b(lane, tail, xv, neg_inf);
        weight_vlm[c] = xv;
        max_vec = v_f32_max_b(max_vec, xv);
      }
      float64 row_max = v_f32_reduce_nolut_max(max_vec);
      float64 safe_max = v_f32_sel_leq_f32_b(row_max, -3.4e38f, 0.0f, row_max);
      float64 sum_vec = 0.0f;
      for (int c = 0; c < num_chunks; ++c) {
        float64 xv = weight_vlm[c];
        float64 e = tpc_exp_f32_safe(xv - safe_max);
        if (c == full_chunks) e = v_f32_sel_less_i32_b(lane, tail, e, 0.0f);
        if (has_bias == 0) choice_vlm[c] = xv;
        weight_vlm[c] = e;
        sum_vec = sum_vec + e;
      }
      float64 inv_sum = tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(sum_vec) + 1e-20f);
      for (int c = 0; c < num_chunks; ++c) {
        float64 probs = weight_vlm[c] * inv_sum;
        weight_vlm[c] = probs;
        if (has_bias != 0) {
          float64 ch = probs + bias_vlm[c];
          if (c == full_chunks) ch = v_f32_sel_less_i32_b(lane, tail, ch, neg_inf);
          choice_vlm[c] = ch;
        }
      }
    } else {
      for (int c = 0; c < num_chunks; ++c) {
        const int valid = (c < full_chunks) ? 64 : tail;
        float64 x = router_load_chunk(logits, c * 64, row, valid);
        float64 s = (scoring_mode == 1) ? tpc_sigmoid_f32_safe(x) : tpc_sqrtsoftplus_f32_safe(x);
        if (valid < 64) s = v_f32_sel_less_i32_b(lane, tail, s, 0.0f);
        if (has_bias != 0) weight_vlm[c] = s;
        float64 ch = (has_bias != 0) ? (s + bias_vlm[c]) : s;
        if (valid < 64) ch = v_f32_sel_less_i32_b(lane, tail, ch, neg_inf);
        choice_vlm[c] = ch;
      }
    }

    float64 out_w = 0.0f;
    int64 out_id = 0, prev_win = -1;
#ifdef MOE_TOPK_FUSE_GROUP_T1
    int64 pm_vec = -1;
#endif
    for (int t = 0; t < top_k; ++t) {
      float64 best_val = choice_vlm[0];
      if (t > 0) { best_val = v_f32_sel_eq_i32_b(lane, prev_win, neg_inf, best_val); choice_vlm[0] = best_val; }
      int64 best_idx = lane;
      for (int c = 1; c < num_chunks; ++c) {
        float64 v = choice_vlm[c];
        int64 idx = lane + (c * 64);
        if (t > 0) { v = v_f32_sel_eq_i32_b(idx, prev_win, neg_inf, v); choice_vlm[c] = v; }
        best_idx = v_i32_sel_grt_f32_b(v, best_val, idx, best_idx);
        best_val = v_f32_max_b(best_val, v);
      }
      float64 maximum = v_f32_reduce_nolut_max(best_val);
      int64 win_idx_v = v_i32_reduce_nolut_min(v_i32_sel_eq_f32_b(best_val, maximum, best_idx, 0x7fffffff));
      prev_win = win_idx_v;
      float64 win_w_v;
      if (need_weight_lookup == 0) {
        win_w_v = v_f32_sel_less_i32_b(win_idx_v, num_experts, maximum, 0.0f);
      } else {
        float64 hw = 0.0f;
        for (int c = 0; c < num_chunks; ++c) hw = v_f32_sel_eq_i32_b(lane + (c * 64), win_idx_v, weight_vlm[c], hw);
        win_w_v = v_f32_reduce_nolut_add(hw);
      }
      int64 fallback_idx = v_i32_sel_less_i32_b(win_idx_v, num_experts, win_idx_v, 0);
      out_w = v_f32_sel_eq_i32_b(lane, t, win_w_v, out_w);
      out_id = v_i32_sel_eq_i32_b(lane, t, fallback_idx, out_id);
#ifdef MOE_TOPK_FUSE_GROUP_T1
      if (row == 0) {
        const int64 le_v = fallback_idx - local_begin;
        const uint64 u_le = (uint64)le_v;
        pm_vec = v_i32_sel_eq_i32_b(lane, t, v_i32_sel_less_u32_b(u_le, (uint64)local_experts, t, -1), pm_vec);
        int64 gm = 0;
        gm = v_i32_sel_eq_i32_b(lane, 0, v_i32_sel_less_u32_b(u_le, (uint64)local_experts, le_v, -1), gm);
        gm = v_i32_sel_eq_i32_b(lane, 1, v_i32_sel_less_u32_b(u_le, (uint64)local_experts, 1, 0), gm);
        gm = v_i32_sel_eq_i32_b(lane, 2, t, gm);
        gm = v_i32_sel_eq_i32_b(lane, 20, t, gm);
        if (t == 0) { gm = v_i32_sel_eq_i32_b(lane, 62, 1, gm); gm = v_i32_sel_eq_i32_b(lane, 63, top_k, gm); }
        v_i32_st_tnsr((int5){0, t, 0, 0, 0}, group_meta, gm);
      }
#endif
    }

    out_w = (renormalize != 0)
        ? (out_w * (routed_scale * tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(out_w) + 1e-20f)))
        : (out_w * routed_scale);
    int5 out_pos = {0, row, 0, 0, 0};
    v_f32_st_tnsr_partial(out_pos, topk_weights, out_w, out_cnt, 0);
    v_i32_st_tnsr_partial(out_pos, topk_ids, out_id, out_cnt, 0);
#ifdef MOE_TOPK_FUSE_GROUP_T1
    if (row == 0) v_i32_st_tnsr_partial(out_pos, pair_map, pm_vec, out_cnt, 0);
#endif
  }
}
