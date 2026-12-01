// SPDX-License-Identifier: Apache-2.0
// Parameterized 4-stream mHC Sinkhorn coefficient kernel (zero HBM intermediate across all iterations).
// mixes_t is FP32 Synapse {T, 24} (PyTorch [24, T], direct MME output fn @ x^T).
// pre_t, post_t: FP32 Synapse {T, 4}; comb_t: FP32 Synapse {T, 16}.
// 64-token tiles own exact 256B cache lines per feature row in all outputs (pure 64-lane V-pipe).
#include "../common/tpc_math_safe.h"

void main(tensor mixes_t, tensor ms, tensor scale, tensor base,
          tensor pre_t, tensor post_t, tensor comb_t,
          float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
          float post_mult, int sinkhorn_iters) {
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
    float64 inv = tpc_rsqrt_f32_safe(v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, ms, count, 0) + rms_eps);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      float64 p = v_f32_ld_tnsr_partial_b((int5){t, i, 0, 0, 0}, mixes_t, count, 0) * inv;
      float64 q = v_f32_ld_tnsr_partial_b((int5){t, i + 4, 0, 0, 0}, mixes_t, count, 0) * inv;
      p = tpc_sigmoid_f32_safe(p * s[0] + b[i]) + hc_pre_eps;
      q = post_mult * tpc_sigmoid_f32_safe(q * s[1] + b[i + 4]);
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, pre_t, p, count, 0);
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, post_t, q, count, 0);
    }
    float64 c[16];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      c[i] = (v_f32_ld_tnsr_partial_b((int5){t, i + 8, 0, 0, 0}, mixes_t, count, 0) * inv) * s[2] + b[i + 8];
    const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
    if (use_entry_floor) {
      // Per-row softmax + additive entry floor (hc_pre_eps > 0) convention.
      for (int j = 0; j < 4; ++j) {
        float64 m = v_f32_max_b(v_f32_max_b(c[j * 4], c[j * 4 + 1]), v_f32_max_b(c[j * 4 + 2], c[j * 4 + 3]));
        for (int k = 0; k < 4; ++k) c[j * 4 + k] = tpc_exp_f32_safe(c[j * 4 + k] - m);
        float64 r = tpc_rcp_nonneg_f32(((c[j * 4] + c[j * 4 + 1]) + c[j * 4 + 2]) + c[j * 4 + 3]);
        for (int k = 0; k < 4; ++k) c[j * 4 + k] = c[j * 4 + k] * r + hc_pre_eps;
      }
    } else {
      // Standard Sinkhorn-Knopp: global 4x4 max stabilization and exp(c - max)
      // with zero additive floor on matrix entries (preserving wide dynamic ranges like [-30, +18]).
      float64 m0 = v_f32_max_b(v_f32_max_b(c[0], c[1]), v_f32_max_b(c[2], c[3]));
      float64 m1 = v_f32_max_b(v_f32_max_b(c[4], c[5]), v_f32_max_b(c[6], c[7]));
      float64 m2 = v_f32_max_b(v_f32_max_b(c[8], c[9]), v_f32_max_b(c[10], c[11]));
      float64 m3 = v_f32_max_b(v_f32_max_b(c[12], c[13]), v_f32_max_b(c[14], c[15]));
      float64 m = v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3));
      for (int i = 0; i < 16; ++i) c[i] = tpc_exp_f32_safe(c[i] - m);
    }
    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
      if (iter != 0 || !use_entry_floor) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          float64 r = tpc_rcp_nonneg_f32(((c[j * 4] + c[j * 4 + 1]) + c[j * 4 + 2]) + c[j * 4 + 3] + hc_sinkhorn_eps);
          #pragma clang loop unroll(full)
          for (int k = 0; k < 4; ++k) c[j * 4 + k] = c[j * 4 + k] * r;
        }
      }
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        float64 r = tpc_rcp_nonneg_f32(((c[k] + c[4 + k]) + c[8 + k]) + c[12 + k] + hc_sinkhorn_eps);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) c[j * 4 + k] = c[j * 4 + k] * r;
      }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      v_f32_st_tnsr_partial((int5){t, i, 0, 0, 0}, comb_t, c[i], count, 0);
  }
}
