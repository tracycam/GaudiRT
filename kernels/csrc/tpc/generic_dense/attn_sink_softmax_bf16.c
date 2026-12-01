// SPDX-License-Identifier: Apache-2.0
#include "../common/tpc_math_safe.h"

// Scores and probabilities: {keys, heads, tokens} with keys % 128 == 0.
void main(tensor scores, tensor indices, tensor sink, tensor probabilities, float scale) {
  const int keys = get_dim_size(scores, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int token = begin[1]; token < end[1]; ++token) {
    for (int head = begin[0]; head < end[0]; ++head) {
      const float sink_value = s_f32_ld_g(gen_addr((int5){head, 0, 0, 0, 0}, sink));
      float64 maximum = sink_value;
      for (int key = 0; key < keys; key += 64) {
        int5 p = {key, head, token, 0, 0};
        int5 i = {key, token, 0, 0, 0};
        int64 ids = v_i32_ld_tnsr_b(i, indices);
        float64 s = v_f32_ld_tnsr_b(p, scores) * scale;
        maximum = v_f32_max_b(maximum, v_f32_sel_grt_i32_b(ids, -1, s, -1.0f / 0.0f));
      }
      maximum = v_f32_reduce_max(maximum);
      float64 sum = 0.f;
      for (int key = 0; key < keys; key += 64) {
        int5 p = {key, head, token, 0, 0};
        int5 i = {key, token, 0, 0, 0};
        int64 ids = v_i32_ld_tnsr_b(i, indices);
        float64 s = v_f32_ld_tnsr_b(p, scores) * scale;
        float64 e = tpc_exp_f32_safe(s - maximum);
        sum += v_f32_sel_grt_i32_b(ids, -1, e, 0.f);
      }
      sum = v_f32_reduce_add(sum) + tpc_exp_f32_safe((float64)sink_value - maximum);
      float64 inv = tpc_rcp_nonneg_f32(sum);
      for (int key = 0; key < keys; key += 128) {
        int5 p = {key, head, token, 0, 0};
        int5 i = {key, token, 0, 0, 0};
        int64 id0 = v_i32_ld_tnsr_b(i, indices);
        float64 s0 = v_f32_ld_tnsr_b(p, scores) * scale;
        p[0] += 64; i[0] += 64;
        int64 id1 = v_i32_ld_tnsr_b(i, indices);
        float64 s1 = v_f32_ld_tnsr_b(p, scores) * scale;
        float64 a = v_f32_sel_grt_i32_b(id0, -1, tpc_exp_f32_safe(s0 - maximum) * inv, 0.f);
        float64 b = v_f32_sel_grt_i32_b(id1, -1, tpc_exp_f32_safe(s1 - maximum) * inv, 0.f);
        float128 pair = {a, b};
        p[0] = key;
        v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE));
      }
    }
  }
}
