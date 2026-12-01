// SPDX-License-Identifier: Apache-2.0
// x is [T, 4 * width]: four contiguous width-wide streams (width % 128 == 0).
// A 64-token tile owns each mean-square cache line, avoiding cross-core writes.
#include "../common/tpc_math_safe.h"

void main(tensor x, tensor pre, tensor y, tensor ms) {
  const int width = get_dim_size(y, 0);
  const int w2 = width * 2;
  const int w3 = width * 3;
  const float64 inv_total = tpc_rcp_nonneg_f32((float64)(float)(width * 4));
  const int tokens = get_dim_size(ms, 0);
  const int64 lane = (int64)read_lane_id_4b_b();
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int tile = begin[0]; tile < end[0]; ++tile) {
    int start = tile * 64, count = s_i32_min(64, tokens - start);
    float64 means = 0.0f;
    for (int row = 0; row < count; ++row) {
      int t = start + row;
      float p0 = s_f32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, pre));
      float p1 = s_f32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, pre));
      float p2 = s_f32_ld_g(gen_addr((int5){t, 2, 0, 0, 0}, pre));
      float p3 = s_f32_ld_g(gen_addr((int5){t, 3, 0, 0, 0}, pre));
      float64 sums0 = 0.0f, sums1 = 0.0f;
      for (int k = 0; k < width; k += 128) {
        float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, x), SW_LINEAR);
        float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){width + k, t, 0, 0, 0}, x), SW_LINEAR);
        float128 c = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){w2 + k, t, 0, 0, 0}, x), SW_LINEAR);
        float128 d = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){w3 + k, t, 0, 0, 0}, x), SW_LINEAR);
        sums0 = sums0 + ((a.v1*a.v1 + b.v1*b.v1) + (c.v1*c.v1 + d.v1*d.v1));
        sums1 = sums1 + ((a.v2*a.v2 + b.v2*b.v2) + (c.v2*c.v2 + d.v2*d.v2));
        float128 out = {((a.v1*p0 + b.v1*p1) + c.v1*p2) + d.v1*p3,
                        ((a.v2*p0 + b.v2*p1) + c.v2*p2) + d.v2*p3};
        v_bf16_st_tnsr((int5){k, t, 0, 0, 0}, y, convert_float128_to_bfloat128(out, SW_LINEAR | SW_RHNE));
      }
      float64 mean = v_f32_reduce_add(sums0 + sums1) * inv_total;
      means = v_f32_sel_eq_i32_b(lane, row, mean, means);
    }
    v_f32_st_tnsr_partial((int5){start, 0, 0, 0, 0}, ms, means, (char)(count - 1), 0);
  }
}
