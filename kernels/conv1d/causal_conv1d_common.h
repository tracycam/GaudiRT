// SPDX-License-Identifier: Apache-2.0
#ifndef GAUDIRT_CAUSAL_CONV1D_COMMON_H
#define GAUDIRT_CAUSAL_CONV1D_COMMON_H

#include "tpc_math_safe.h"

#ifdef CONV_W_BF16
// Pure-BF16 channel-wise FIR is lane-order-invariant: omit SW_LINEAR for 1-cycle convert.all_lanes.
#define CONV_BF16_SW 0
#else
#define CONV_BF16_SW SW_LINEAR
#endif

static inline float128 conv_load_w_full128(tensor src, int d0, int row_y) {
#ifdef CONV_W_BF16
  bfloat128 bw = v_bf16_ld_tnsr_b((int5){d0, row_y, 0, 0, 0}, src);
  return convert_bfloat128_to_float128(bw, CONV_BF16_SW);
#else
  float128 r;
  r.v1 = v_f32_ld_tnsr_b((int5){d0, row_y, 0, 0, 0}, src);
  r.v2 = v_f32_ld_tnsr_b((int5){d0 + 64, row_y, 0, 0, 0}, src);
  return r;
#endif
}

static inline float128 conv_load_w_tail(tensor src, int d0, int row_y, int ch_cnt) {
#ifdef CONV_W_BF16
  bfloat128 bw = v_bf16_ld_tnsr_partial_b((int5){d0, row_y, 0, 0, 0}, src,
                                          (char)(ch_cnt - 1), 0);
  return convert_bfloat128_to_float128(bw, CONV_BF16_SW);
#else
  float128 r;
  const int c0 = s_i32_min(64, ch_cnt) - 1;
  r.v1 = v_f32_ld_tnsr_partial_b((int5){d0, row_y, 0, 0, 0}, src, (char)c0, 0);
  if (ch_cnt > 64) {
    const int c1 = ch_cnt - 64 - 1;
    r.v2 = v_f32_ld_tnsr_partial_b((int5){d0 + 64, row_y, 0, 0, 0}, src, (char)c1, 0);
  } else {
    r.v2 = 0.0f;
  }
  return r;
#endif
}

static inline bfloat128 conv_load_bf16_full128(tensor src, int d0, int d1, int d2) {
  return v_bf16_ld_tnsr_b((int5){d0, d1, d2, 0, 0}, src);
}

static inline void conv_store_bf16_full128(tensor dst, int d0, int d1, int d2, bfloat128 v) {
  v_bf16_st_tnsr((int5){d0, d1, d2, 0, 0}, dst, v);
}

static inline bfloat128 conv_load_bf16_tail(tensor src, int d0, int d1, int d2, int ch_cnt) {
  return v_bf16_ld_tnsr_partial_b((int5){d0, d1, d2, 0, 0}, src, (char)(ch_cnt - 1), 0);
}

static inline void conv_store_bf16_tail(tensor dst, int d0, int d1, int d2, int ch_cnt,
                                        bfloat128 v) {
  v_bf16_st_tnsr_partial((int5){d0, d1, d2, 0, 0}, dst, v, (char)(ch_cnt - 1), 0);
}

#endif  // GAUDIRT_CAUSAL_CONV1D_COMMON_H
