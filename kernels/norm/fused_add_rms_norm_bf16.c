// SPDX-License-Identifier: Apache-2.0
#include "norm_math.h"
// Both outputs consume the same BF16 residual boundary.
void main(tensor x, tensor residual, tensor gamma, tensor residual_out, tensor norm_out,
          float epsilon, float weight_offset) {
  const int width = get_dim_size(x, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0], r_end = end[0];
  if (r_begin >= r_end) return;

  // 48 KiB VLM (0 SFUs -> 64 KiB VLM): hoist (gamma + weight_offset) once per core!
  bfloat128 saved[64];
  float128 weight_vlm[64];
  const float inv_w = 1.0f / (float)width;

  if ((width & 127) == 0 && width <= 8192) {
    for (int k = 0; k < width; k += 128) {
      float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, gamma));
      weight_vlm[k >> 7] = (float128){w.v1 + weight_offset, w.v2 + weight_offset};
    }
    const int w256 = width & ~255;
    for (int row = r_begin; row < r_end; ++row) {
      float128 ss0 = {0, 0}, ss1 = {0, 0};
      int k = 0;
      #pragma clang loop unroll(disable)
      for (; k < w256; k += 256) {
        int5 p0 = {k, row, 0, 0, 0}, p1 = {k + 128, row, 0, 0, 0};
        bfloat128 x0 = v_bf16_ld_tnsr_b(p0, x), r0 = v_bf16_ld_tnsr_b(p0, residual);
        bfloat128 x1 = v_bf16_ld_tnsr_b(p1, x), r1 = v_bf16_ld_tnsr_b(p1, residual);
        float128 a0 = v_convert_bf16_to_f32_all_b(x0), b0 = v_convert_bf16_to_f32_all_b(r0);
        float128 a1 = v_convert_bf16_to_f32_all_b(x1), b1 = v_convert_bf16_to_f32_all_b(r1);
        bfloat128 rd0 = convert_float128_to_bfloat128((float128){a0.v1 + b0.v1, a0.v2 + b0.v2}, SW_RHNE);
        bfloat128 rd1 = convert_float128_to_bfloat128((float128){a1.v1 + b1.v1, a1.v2 + b1.v2}, SW_RHNE);
        saved[k >> 7] = rd0;
        saved[(k >> 7) + 1] = rd1;
        v_bf16_st_tnsr(p0, residual_out, rd0);
        v_bf16_st_tnsr(p1, residual_out, rd1);
        ss0 = v_bf16_mac_acc32_b(rd0, rd0, ss0);
        ss1 = v_bf16_mac_acc32_b(rd1, rd1, ss1);
      }
      if (k < width) {
        int5 p0 = {k, row, 0, 0, 0};
        float128 a0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, x));
        float128 b0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, residual));
        bfloat128 rd0 = convert_float128_to_bfloat128((float128){a0.v1 + b0.v1, a0.v2 + b0.v2}, SW_RHNE);
        saved[k >> 7] = rd0;
        v_bf16_st_tnsr(p0, residual_out, rd0);
        ss0 = v_bf16_mac_acc32_b(rd0, rd0, ss0);
      }
      float64 sum = norm_sum_squares((float128){ss0.v1 + ss1.v1, ss0.v2 + ss1.v2});
      float64 inverse = norm_refined_rsqrt(sum * inv_w + epsilon);
      k = 0;
      #pragma clang loop unroll(disable)
      for (; k < w256; k += 256) {
        int idx = k >> 7;
        float128 v0 = v_convert_bf16_to_f32_all_b(saved[idx]);
        float128 v1 = v_convert_bf16_to_f32_all_b(saved[idx + 1]);
        float128 w0 = weight_vlm[idx];
        float128 w1 = weight_vlm[idx + 1];
        float128 n0 = {(v0.v1 * inverse) * w0.v1, (v0.v2 * inverse) * w0.v2};
        float128 n1 = {(v1.v1 * inverse) * w1.v1, (v1.v2 * inverse) * w1.v2};
        bfloat128 o0 = convert_float128_to_bfloat128(n0, SW_RHNE);
        bfloat128 o1 = convert_float128_to_bfloat128(n1, SW_RHNE);
        v_bf16_st_tnsr((int5){k, row, 0, 0, 0}, norm_out, o0);
        v_bf16_st_tnsr((int5){k + 128, row, 0, 0, 0}, norm_out, o1);
      }
      if (k < width) {
        int idx = k >> 7;
        float128 v0 = v_convert_bf16_to_f32_all_b(saved[idx]);
        float128 w0 = weight_vlm[idx];
        float128 n0 = {(v0.v1 * inverse) * w0.v1, (v0.v2 * inverse) * w0.v2};
        v_bf16_st_tnsr((int5){k, row, 0, 0, 0}, norm_out, convert_float128_to_bfloat128(n0, SW_RHNE));
      }
    }
    return;
  }
  for (int k = 0; k < width; k += 128) {
    int count = s_i32_min(width - k, 128) - 1;
    float128 w = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_partial_b((int5){k, 0, 0, 0, 0}, gamma, (char)count, 0));
    weight_vlm[k >> 7] = (float128){w.v1 + weight_offset, w.v2 + weight_offset};
  }
  for (int row = r_begin; row < r_end; ++row) {
    float128 ss = {0, 0};
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0};
      int count = s_i32_min(width - k, 128) - 1;
      float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(pos, x, (char)count, 0));
      float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(pos, residual, (char)count, 0));
      float128 sum = {a.v1 + b.v1, a.v2 + b.v2};
      bfloat128 rounded = convert_float128_to_bfloat128(sum, SW_RHNE);
      saved[k >> 7] = rounded;
      v_bf16_st_tnsr_partial(pos, residual_out, rounded, (char)count, 0);
      ss = v_bf16_mac_acc32_b(rounded, rounded, ss);
    }
    float64 sum = norm_sum_squares(ss);
    float64 inverse = norm_refined_rsqrt(sum * inv_w + epsilon);
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0};
      int count = s_i32_min(width - k, 128) - 1;
      float128 value = v_convert_bf16_to_f32_all_b(saved[k >> 7]);
      float128 weight = weight_vlm[k >> 7];
      float128 normalized = {
          (value.v1 * inverse) * weight.v1,
          (value.v2 * inverse) * weight.v2,
      };
      v_bf16_st_tnsr_partial(pos, norm_out, convert_float128_to_bfloat128(normalized, SW_RHNE), (char)count, 0);
    }
  }
}
