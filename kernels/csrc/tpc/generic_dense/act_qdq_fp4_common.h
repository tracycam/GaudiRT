// SPDX-License-Identifier: Apache-2.0
#include "../block_fp8_framework/activation_quant_common.h"

static inline float64 fp4_block_max(float64 x, int64 lane, int block_width) {
  float64 a = (float64)((uint64)x & 0x7fffffffu);
  int64 group = lane >> (block_width == 32 ? 5 : 4);
  float64 m0 = v_f32_reduce_max(v_f32_sel_eq_i32_b(group, 0, a, 0.0f));
  float64 m1 = v_f32_reduce_max(v_f32_sel_eq_i32_b(group, 1, a, 0.0f));
  float64 result = v_f32_sel_eq_i32_b(group, 0, m0, m1);
  if (block_width == 16) {
    float64 m2 = v_f32_reduce_max(v_f32_sel_eq_i32_b(group, 2, a, 0.0f));
    float64 m3 = v_f32_reduce_max(v_f32_sel_eq_i32_b(group, 3, a, 0.0f));
    result = v_f32_sel_eq_i32_b(group, 2, m2, result);
    result = v_f32_sel_eq_i32_b(group, 3, m3, result);
  }
  return result;
}

static inline float64 fp4_quant_dequant(float64 x, float64 s, float64 a, float64 threshold_scale) {
  float64 v = v_f32_sel_leq_f32_b(a, threshold_scale * 0.25f, 0.0f, 0.5f);
  v = v_f32_sel_less_f32_b(a, threshold_scale * 0.75f, v, 1.0f);
  v = v_f32_sel_leq_f32_b(a, threshold_scale * 1.25f, v, 1.5f);
  v = v_f32_sel_less_f32_b(a, threshold_scale * 1.75f, v, 2.0f);
  v = v_f32_sel_leq_f32_b(a, threshold_scale * 2.5f, v, 3.0f);
  v = v_f32_sel_less_f32_b(a, threshold_scale * 3.5f, v, 4.0f);
  v = v_f32_sel_leq_f32_b(a, threshold_scale * 5.0f, v, 6.0f);
  float64 y = v * s;
  return (float64)(((uint64)y & 0x7fffffffu) | ((uint64)x & 0x80000000u));
}
