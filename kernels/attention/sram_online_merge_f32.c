// SPDX-License-Identifier: Apache-2.0
// SRAM-native true in-place online-softmax state merge (FlashAttention-2):
//   run_max  : [total_rows]    (FP32, ReadWrite; flat cur_q * cur_q_heads)
//   run_sum  : [total_rows]    (FP32, ReadWrite)
//   run_acc  : [D, total_rows] (FP32, ReadWrite)
//   tile_max : [total_rows]    (FP32, Read)
//   tile_sum : [total_rows]    (FP32, Read)
//   tile_pv  : [D, total_rows] (FP32, Read)
//   is_first : int (1 => copy tile state into running state; 0 => rescale & merge)
// Index space: {ceil(total_rows / 64)} — 256B cacheline-aligned across all 24 TPC cores!
#include "tpc_math_safe.h"

void main(tensor run_max, tensor run_sum, tensor run_acc,
          tensor tile_max, tensor tile_sum, tensor tile_pv,
          int is_first) {
  const int width = get_dim_size(run_acc, 0);
  const int total_rows = get_dim_size(run_acc, 1);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const float neg_inf = -1.0f / 0.0f;

  for (int block = begin[0]; block < end[0]; ++block) {
    const int first = block * 64;
    if (first >= total_rows) continue;
    const int last = s_i32_min(total_rows - first, 64);
    int5 stat = {first, 0, 0, 0, 0};

    if (is_first != 0) {
      float64 tm = v_f32_ld_tnsr_b(stat, tile_max);
      float64 ts = v_f32_ld_tnsr_b(stat, tile_sum);
      v_f32_st_tnsr(stat, run_max, tm);
      v_f32_st_tnsr(stat, run_sum, ts);
      if (width == 128) {
        for (int item = 0; item < last; ++item) {
          int5 p0 = {0, first + item, 0, 0, 0};
          int5 p1 = {64, first + item, 0, 0, 0};
          float64 v0 = v_f32_ld_tnsr_b(p0, tile_pv);
          float64 v1 = v_f32_ld_tnsr_b(p1, tile_pv);
          v_f32_st_tnsr(p0, run_acc, v0);
          v_f32_st_tnsr(p1, run_acc, v1);
        }
      } else {
        for (int item = 0; item < last; ++item) {
          for (int col = 0; col < width; col += 64) {
            int5 p = {col, first + item, 0, 0, 0};
            v_f32_st_tnsr(p, run_acc, v_f32_ld_tnsr_b(p, tile_pv));
          }
        }
      }
      continue;
    }

    float64 m_old = v_f32_ld_tnsr_b(stat, run_max);
    float64 s_old = v_f32_ld_tnsr_b(stat, run_sum);
    float64 m_tile = v_f32_ld_tnsr_b(stat, tile_max);
    float64 s_tile = v_f32_ld_tnsr_b(stat, tile_sum);

    float64 m_new = v_f32_max_b(m_old, m_tile);
    float64 m_safe = v_f32_sel_eq_f32_b(m_new, neg_inf, 0.0f, m_new);
    float64 wa = v_f32_sel_eq_f32_b(m_old, neg_inf, 0.0f, tpc_exp_f32_safe(m_old - m_safe));
    float64 wb = v_f32_sel_eq_f32_b(m_tile, neg_inf, 0.0f, tpc_exp_f32_safe(m_tile - m_safe));
    float64 s_new = wa * s_old + wb * s_tile;

    v_f32_st_tnsr(stat, run_max, m_new);
    v_f32_st_tnsr(stat, run_sum, s_new);

    if (width == 128) {
      int item = 0;
      for (; item + 1 < last; item += 2) {
        float64 aa0 = v_broadcast_element_f32(wa, item);
        float64 bb0 = v_broadcast_element_f32(wb, item);
        float64 aa1 = v_broadcast_element_f32(wa, item + 1);
        float64 bb1 = v_broadcast_element_f32(wb, item + 1);
        int5 p0 = {0, first + item, 0, 0, 0};
        int5 p1 = {0, first + item + 1, 0, 0, 0};
        float64 x0_lo = v_f32_ld_tnsr_b(p0, run_acc), y0_lo = v_f32_ld_tnsr_b(p0, tile_pv);
        p0[0] = 64;
        float64 x0_hi = v_f32_ld_tnsr_b(p0, run_acc), y0_hi = v_f32_ld_tnsr_b(p0, tile_pv);
        float64 x1_lo = v_f32_ld_tnsr_b(p1, run_acc), y1_lo = v_f32_ld_tnsr_b(p1, tile_pv);
        p1[0] = 64;
        float64 x1_hi = v_f32_ld_tnsr_b(p1, run_acc), y1_hi = v_f32_ld_tnsr_b(p1, tile_pv);
        p0[0] = 0;  v_f32_st_tnsr(p0, run_acc, aa0 * x0_lo + bb0 * y0_lo);
        p0[0] = 64; v_f32_st_tnsr(p0, run_acc, aa0 * x0_hi + bb0 * y0_hi);
        p1[0] = 0;  v_f32_st_tnsr(p1, run_acc, aa1 * x1_lo + bb1 * y1_lo);
        p1[0] = 64; v_f32_st_tnsr(p1, run_acc, aa1 * x1_hi + bb1 * y1_hi);
      }
      for (; item < last; ++item) {
        float64 aa = v_broadcast_element_f32(wa, item);
        float64 bb = v_broadcast_element_f32(wb, item);
        int5 p = {0, first + item, 0, 0, 0};
        float64 x_lo = v_f32_ld_tnsr_b(p, run_acc), y_lo = v_f32_ld_tnsr_b(p, tile_pv);
        p[0] = 64;
        float64 x_hi = v_f32_ld_tnsr_b(p, run_acc), y_hi = v_f32_ld_tnsr_b(p, tile_pv);
        p[0] = 0;  v_f32_st_tnsr(p, run_acc, aa * x_lo + bb * y_lo);
        p[0] = 64; v_f32_st_tnsr(p, run_acc, aa * x_hi + bb * y_hi);
      }
    } else {
      for (int item = 0; item < last; ++item) {
        float64 aa = v_broadcast_element_f32(wa, item);
        float64 bb = v_broadcast_element_f32(wb, item);
        for (int col = 0; col < width; col += 64) {
          int5 p = {col, first + item, 0, 0, 0};
          float64 x = v_f32_ld_tnsr_b(p, run_acc);
          float64 y = v_f32_ld_tnsr_b(p, tile_pv);
          v_f32_st_tnsr(p, run_acc, aa * x + bb * y);
        }
      }
    }
  }
}
