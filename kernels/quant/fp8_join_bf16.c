// SPDX-License-Identifier: Apache-2.0
// Undo the activation split in FP32, then apply the two scales once.
void main(tensor acc, tensor row_scale, tensor col_scale, tensor bias,
          tensor residual, tensor out, int bias_bytes, int add_res) {
  const int m = get_dim_size(out, 1), n = get_dim_size(out, 0);
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_end = s_i32_min(end[1] * 4, m);
  const int c_end = s_i32_min(end[0] * 128, n);
  for (int j = begin[0] * 128; j < c_end; j += 128) {
    const float64 ws0 = v_f32_ld_tnsr_b((int5){j}, col_scale);
    const float64 ws1 = v_f32_ld_tnsr_b((int5){j+64}, col_scale);
    float128 b = {0,0};
    if (bias_bytes == 4) {
      b.v1 = v_f32_ld_tnsr_b((int5){j}, bias);
      b.v2 = v_f32_ld_tnsr_b((int5){j+64}, bias);
    } else if (bias_bytes == 2) {
      b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){j}, bias), SW_LINEAR);
    }
    #pragma loop_unroll(4)
    for (int r = begin[1] * 4; r < r_end; ++r) {
      const float64 rs = v_f32_ld_tnsr_b((int5){0,r}, row_scale);
      const float64 h0 = v_f32_ld_tnsr_b((int5){j,r}, acc);
      const float64 h1 = v_f32_ld_tnsr_b((int5){j+64,r}, acc);
      const float64 l0 = v_f32_ld_tnsr_b((int5){j,r+m}, acc);
      const float64 l1 = v_f32_ld_tnsr_b((int5){j+64,r+m}, acc);
      float64 y0 = v_f32_mac_b(l0, 0.0625f, h0, 0) * rs * ws0 + b.v1;
      float64 y1 = v_f32_mac_b(l1, 0.0625f, h1, 0) * rs * ws1 + b.v2;
      if (add_res) {
        float128 z = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){j,r}, residual), SW_LINEAR);
        y0 += z.v1;
        y1 += z.v2;
      }
      v_bf16_st_tnsr((int5){j,r}, out,
          convert_float128_to_bfloat128((float128){y0,y1}, SW_LINEAR | SW_RHNE));
    }
  }
}
