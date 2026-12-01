// SPDX-License-Identifier: Apache-2.0
// Clamped SwiGLU (BF16): I is divisible by 256.
// If |reference FP32 result| >= 2^-60, output is within one BF16 step;
// otherwise its magnitude is below 2^-59.
#include "../common/tpc_math_safe.h"

static inline float64 silu(float64 g) {
  return g * tpc_sigmoid_f32_safe(g);
}

void main(tensor gate_up, tensor output, float limit) {
  int width = get_dim_size(output, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int tile = begin[0]; tile < end[0]; ++tile) {
      int col = tile * 128;
      int5 p = {col, row, 0, 0, 0}, up = {col + width, row, 0, 0, 0};
      float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p, gate_up));
      float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(up, gate_up));
      if (limit > 0) {
        g.v1 = v_f32_min_b(g.v1, limit);
        g.v2 = v_f32_min_b(g.v2, limit);
        u.v1 = v_f32_min_b(v_f32_max_b(u.v1, -limit), limit);
        u.v2 = v_f32_min_b(v_f32_max_b(u.v2, -limit), limit);
      }
      float128 y = {silu(g.v1) * u.v1, silu(g.v2) * u.v2};
      y.v1 = (float64)(((uint64)y.v1 & 0x7fffffffu) | (((uint64)g.v1 ^ (uint64)u.v1) & 0x80000000u));
      y.v2 = (float64)(((uint64)y.v2 & 0x7fffffffu) | (((uint64)g.v2 ^ (uint64)u.v2) & 0x80000000u));
      v_bf16_st_tnsr(p, output, convert_float128_to_bfloat128(y, SW_RHNE));
    }
  }
}
