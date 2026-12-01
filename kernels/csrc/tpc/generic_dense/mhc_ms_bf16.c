// SPDX-License-Identifier: Apache-2.0
// Mean-square of BF16 [T, total_width] (total_width % 128 == 0) into FP32 [T].
// 64-token tiles own exact 256B cache lines in ms, preventing cross-core write overlap.
#include "../common/tpc_math_safe.h"

void main(tensor x, tensor ms) {
  const int width = get_dim_size(x, 0);
  const int tokens = get_dim_size(ms, 0);
  const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
  const int64 lane = (int64)read_lane_id_4b_b();
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int tile = begin[0]; tile < end[0]; ++tile) {
    const int start = tile * 64;
    const int count = s_i32_min(64, tokens - start);
    float64 means = 0.0f;
    for (int row = 0; row < count; ++row) {
      const int t = start + row;
      float64 sums0 = 0.0f, sums1 = 0.0f;
      for (int k = 0; k < width; k += 128) {
        float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, x), SW_LINEAR);
        sums0 = v_f32_mac_b(v.v1, v.v1, sums0, 0);
        sums1 = v_f32_mac_b(v.v2, v.v2, sums1, 0);
      }
      float64 mean = v_f32_reduce_add(sums0 + sums1) * inv_width;
      means = v_f32_sel_eq_i32_b(lane, row, mean, means);
    }
    v_f32_st_tnsr_partial((int5){start, 0, 0, 0, 0}, ms, means, (char)(count - 1), 0);
  }
}
