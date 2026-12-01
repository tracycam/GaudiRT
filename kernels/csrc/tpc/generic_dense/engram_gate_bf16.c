// SPDX-License-Identifier: Apache-2.0
// Engram residual write: gate the n-gram value into every hyper-connection
// copy of a token. One work item owns one (token, stream) pair, so a token
// spreads over four cores and each core writes whole 256 B lines.
//
// kv is the wkv output [T, 5*width]: stream s owns columns [s*width, (s+1)*width)
// and the shared value row is the last width columns. product is the FP32
// product q_weight*k_weight, [4, width]. gate is [4, width] padded float: every
// work item stores the whole 64-lane vector (all lanes carry the gate) so no two
// cores share a line (P-TPC-25); consumers read lane 0.
//
//   rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps)
//   dot  = sum(h*product*key) * rstd * width^-0.5
//   gate = sigmoid(copysign(sqrt(max(|dot|, clamp)), dot))
//   out  = bf16(h + gate*value)
//
// Matches reference model.py Engram.forward lines 357-365 (fp32 arithmetic,
// signed sqrt before the sigmoid). FP32 subnormals flush on device.
#include "../common/tpc_math_safe.h"

void main(tensor streams, tensor kv, tensor product, tensor gate, tensor out,
          float epsilon, float clamp_value, float inv_sqrt_dim) {
  const int width = get_dim_size(streams, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[0]; t < end[0]; ++t) {
    for (int s = begin[1]; s < end[1]; ++s) {
      float128 square_stream = {0, 0}, square_key = {0, 0}, dot_sum = {0, 0};
      for (int k = 0; k < width; k += 128) {
        float128 h = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, s, t, 0, 0}, streams), SW_LINEAR);
        float128 key = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){s * width + k, t, 0, 0, 0}, kv), SW_LINEAR);
        float64 p0 = v_f32_ld_tnsr_b((int5){k, s, 0, 0, 0}, product);
        float64 p1 = v_f32_ld_tnsr_b((int5){k + 64, s, 0, 0, 0}, product);
        square_stream.v1 = square_stream.v1 + h.v1 * h.v1;
        square_stream.v2 = square_stream.v2 + h.v2 * h.v2;
        square_key.v1 = square_key.v1 + key.v1 * key.v1;
        square_key.v2 = square_key.v2 + key.v2 * key.v2;
        dot_sum.v1 = dot_sum.v1 + (h.v1 * p0) * key.v1;
        dot_sum.v2 = dot_sum.v2 + (h.v2 * p1) * key.v2;
      }
      const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
      float64 scale = v_f32_reduce_add(square_stream.v1 + square_stream.v2) * inv_width;
      float64 key_scale = v_f32_reduce_add(square_key.v1 + square_key.v2) * inv_width;
      float64 rstd = tpc_rsqrt_f32_safe(scale + epsilon) * tpc_rsqrt_f32_safe(key_scale + epsilon);
      float64 dot = v_f32_reduce_add(dot_sum.v1 + dot_sum.v2) * rstd * inv_sqrt_dim;
      float64 magnitude = tpc_sqrt_f32_safe(v_f32_max_b(v_f32_abs_b(dot), clamp_value));
      float64 signed_magnitude = (float64)(((uint64)dot & 0x80000000u) | ((uint64)magnitude & 0x7fffffffu));
      float64 weight = tpc_sigmoid_f32_safe(signed_magnitude);
      v_f32_st_tnsr((int5){0, s, t, 0, 0}, gate, weight);
      for (int k = 0; k < width; k += 128) {
        float128 h = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, s, t, 0, 0}, streams), SW_LINEAR);
        float128 value = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){4 * width + k, t, 0, 0, 0}, kv), SW_LINEAR);
        float128 result = {h.v1 + weight * value.v1, h.v2 + weight * value.v2};
        v_bf16_st_tnsr((int5){k, s, t, 0, 0}, out, convert_float128_to_bfloat128(result, SW_LINEAR | SW_RHNE));
      }
    }
  }
}
