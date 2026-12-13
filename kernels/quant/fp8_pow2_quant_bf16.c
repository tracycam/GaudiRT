// SPDX-License-Identifier: Apache-2.0
// Scale each BF16 row by a binary exponent before the one E4M3 rounding.
// This producer writes a broadcast scale line per row into SRAM.
#include "tpc_math_safe.h"

void main(tensor x, tensor quantized, tensor scales, float limit, float inv_limit) {
  const int k = get_dim_size(x, 0), m = get_dim_size(x, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int r = begin[0]; r < end[0] && r < m; ++r) {
    bfloat128 a = 0, b = 0, c = 0, d = 0;
    for (int j = 0; j < k; j += 512) {
      const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){j, r}, x);
      const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){j+128, r}, x);
      const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){j+256, r}, x);
      const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){j+384, r}, x);
      a = v_bf16_max_b(a, v_bf16_abs_b(x0));
      b = v_bf16_max_b(b, v_bf16_abs_b(x1));
      c = v_bf16_max_b(c, v_bf16_abs_b(x2));
      d = v_bf16_max_b(d, v_bf16_abs_b(x3));
    }
    a = v_bf16_max_b(a,c);
    b = v_bf16_max_b(b,d);
    const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_max_b(a, b));
    const float64 peak = v_f32_reduce_nolut_max(v_f32_max_b(f.v1, f.v2));
    const float64 raw = tpc_exact_div_const_f32(peak, limit, inv_limit);
    // Round upward to a power of two. Both scale and reciprocal must
    // remain normal BF16 numbers, including for an all-zero row.
    const float64 bounded = v_f32_min_b(v_f32_max_b(raw, 0x1p-126f), 0x1p126f);
    const int64 bits = ((int64)bounded + 0x7fffff) & 0x7f800000;
    const float64 inv = (float64)((int64)0x7f000000 - bits);
    const bfloat128 gain = convert_float128_to_bfloat128((float128){inv, inv}, SW_RHNE);
    v_f32_st_tnsr((int5){0, r}, scales, (float64)bits);
    #pragma loop_unroll(4)
    for (int j = 0; j < k; j += 256) {
      const bfloat128 u = v_bf16_ld_tnsr_b((int5){j, r}, x) * gain;
      const bfloat128 v = v_bf16_ld_tnsr_b((int5){j+128, r}, x) * gain;
      const minifloat256 q = convert_bfloat256_to_minifloat256(
          (bfloat256){u, v}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_f8_st_tnsr((int5){j, r}, quantized, q);
    }
  }
}
