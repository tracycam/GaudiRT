// SPDX-License-Identifier: Apache-2.0
// Raw projection is [48, T]: 24 high-weight products followed by 24 low.
// Add each pair in FP32 before normalization; the contiguous axis is tokens.
#include "../common/tpc_math_safe.h"

void main(tensor mixes_raw, tensor ms, tensor scale, tensor base,
          tensor pre, tensor post, tensor comb) {
  const int tokens = get_dim_size(ms, 0);
  float s[3], b[24];
  for (int i = 0; i < 3; ++i)
    s[i] = s_f32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, scale));
  for (int i = 0; i < 24; ++i)
    b[i] = s_f32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, base));
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int tile = begin[0]; tile < end[0]; ++tile) {
    const int t = tile * 64;
    const char count = (char)(s_i32_min(64, tokens - t) - 1);
    float64 inv = tpc_rsqrt_f32_safe(v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, ms, count, 0) + 1e-20f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      float64 p = (v_f32_ld_tnsr_partial_b((int5){t, i, 0, 0, 0}, mixes_raw, count, 0) + v_f32_ld_tnsr_partial_b((int5){t, i + 24, 0, 0, 0}, mixes_raw, count, 0)) * inv;
      float64 q = (v_f32_ld_tnsr_partial_b((int5){t, i + 4, 0, 0, 0}, mixes_raw, count, 0) + v_f32_ld_tnsr_partial_b((int5){t, i + 4 + 24, 0, 0, 0}, mixes_raw, count, 0)) * inv;
      p = tpc_sigmoid_f32_safe(p * s[0] + b[i]) + 1e-6f;
      q = 2.0f * tpc_sigmoid_f32_safe(q * s[1] + b[i + 4]);
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, pre, p, count, 0);
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, post, q, count, 0);
    }
    float64 c[16];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      c[i] = ((v_f32_ld_tnsr_partial_b((int5){t, i + 8, 0, 0, 0}, mixes_raw, count, 0) + v_f32_ld_tnsr_partial_b((int5){t, i + 8 + 24, 0, 0, 0}, mixes_raw, count, 0)) * inv) * s[2] + b[i + 8];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      float64 m = v_f32_max_b(v_f32_max_b(c[j*4], c[j*4+1]), v_f32_max_b(c[j*4+2], c[j*4+3]));
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) c[j*4+k] = tpc_exp_f32_safe(c[j*4+k] - m);
      float64 r = tpc_rcp_nonneg_f32(((c[j*4] + c[j*4+1]) + c[j*4+2]) + c[j*4+3]);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) c[j*4+k] = c[j*4+k] * r + 1e-6f;
    }
    for (int iter = 0; iter < 20; ++iter) {
      if (iter != 0) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          float64 r = tpc_rcp_nonneg_f32(((c[j*4] + c[j*4+1]) + c[j*4+2]) + c[j*4+3] + 1e-6f);
          #pragma clang loop unroll(full)
          for (int k = 0; k < 4; ++k) c[j*4+k] = c[j*4+k] * r;
        }
      }
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        float64 r = tpc_rcp_nonneg_f32(((c[k] + c[4+k]) + c[8+k]) + c[12+k] + 1e-6f);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) c[j*4+k] = c[j*4+k] * r;
      }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, comb, c[i], count, 0);
  }
}
