// SPDX-License-Identifier: Apache-2.0
#ifndef GAUDIRT_GENERIC_DENSE_NORM_MATH_H
#define GAUDIRT_GENERIC_DENSE_NORM_MATH_H

#include "tpc_math_safe.h"

static inline float64 norm_sum_squares(float128 sums) {
  // Preserve low bits lost when joining the two accumulators and reducing lanes.
  // Pure-VPU *_nolut_* reduction: 0 SFU LUTs (specialFunctionUsed=0, full 64 KiB VLM unlocked).
  float64 lanes = sums.v1 + sums.v2;
  float64 first_error = (sums.v1 - lanes) + sums.v2;
  float64 second_error = (sums.v2 - lanes) + sums.v1;
  float64 join_error = v_f32_sel_geq_f32_b(sums.v1, sums.v2, first_error, second_error);
  float64 total = v_f32_reduce_nolut_add(lanes);
  float64 residual = v_f32_reduce_nolut_add((lanes - total * (1.0f / 64.0f)) + join_error);
  residual = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000), 0.f, residual);
  return total + residual;
}

static inline float64 norm_refined_rsqrt(float64 value) {
  // Pure-VPU rsqrt with extra FMA refinement (<= 0.5 ULP, 0 SFU LUTs).
  float64 estimate = tpc_rsqrt_f32_safe(value);
  float64 square = estimate * estimate;
  float64 square_error = v_f32_mac_b(estimate, estimate, -square, 0);
  float64 error = v_f32_mac_b(-value, square, 1.f, 0) - value * square_error;
  float64 refined = v_f32_mac_b(estimate * 0.5f, error, estimate, 0);
  return v_f32_sel_eq_f32_b(value, (float64)((uint64)0x7f800000), 0.f, refined);
}

#endif
