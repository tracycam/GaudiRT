// SPDX-License-Identifier: Apache-2.0
// SRAM-bundlable per-row x per-column FP32 scaling + bias epilogue for FP8 GEMM BF16 outputs:
//   y_out[n, m] = bf16_rhne(f32(y_raw[n, m]) * (x_row_scale[0, m] * w_col_scale[n]) + bias[n])
//
// Invariants:
// - 3D index space {ceil(N/256), ceil(M/8), 1} matches Synapse SRAM-bundling tile contract.
// - Loads w_col_scale and bias once per col_tile across all rows owned by the core.
// - Pure VPU (0 SFU lookup, 0 div, 0 VRF spills, specialFunctionUsed = 0, unsetSmallVLM = 0).

void main(tensor y_raw, tensor x_row_scale, tensor w_col_scale, tensor bias, tensor y_out) {
  const int width = get_dim_size(y_raw, 0);
  const int rows = get_dim_size(y_raw, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  const int r_begin = begin[1] << 3;
  const int r_end = s_i32_min(rows, end[1] << 3);

  for (int col_tile = begin[0]; col_tile < end[0]; ++col_tile) {
    const int c0 = col_tile << 8;
    if (c0 >= width) break;
    const int full_256 = (c0 + 256 <= width);

    float64 w0 = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, w_col_scale);
    float64 w1 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, w_col_scale);
    float64 b0 = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, bias);
    float64 b1 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, bias);

    if (full_256) {
      float64 w2 = v_f32_ld_tnsr_b((int5){c0 + 128, 0, 0, 0, 0}, w_col_scale);
      float64 w3 = v_f32_ld_tnsr_b((int5){c0 + 192, 0, 0, 0, 0}, w_col_scale);
      float64 b2 = v_f32_ld_tnsr_b((int5){c0 + 128, 0, 0, 0, 0}, bias);
      float64 b3 = v_f32_ld_tnsr_b((int5){c0 + 192, 0, 0, 0, 0}, bias);
      #pragma clang loop unroll_count(2)
      for (int r = r_begin; r < r_end; ++r) {
        float64 x_sc = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, x_row_scale);
        bfloat128 raw0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_raw);
        bfloat128 raw1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, y_raw);
        float128 f0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
        float128 f1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
        float64 o0 = v_f32_mac_b(f0.v1, x_sc * w0, b0, 0);
        float64 o1 = v_f32_mac_b(f0.v2, x_sc * w1, b1, 0);
        float64 o2 = v_f32_mac_b(f1.v1, x_sc * w2, b2, 0);
        float64 o3 = v_f32_mac_b(f1.v2, x_sc * w3, b3, 0);
        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, y_out,
                       convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE));
        v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, y_out,
                       convert_float128_to_bfloat128((float128){o2, o3}, SW_LINEAR | SW_RHNE));
      }
    } else {
      #pragma clang loop unroll_count(2)
      for (int r = r_begin; r < r_end; ++r) {
        float64 x_sc = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, x_row_scale);
        bfloat128 raw0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_raw);
        float128 f0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
        float64 o0 = v_f32_mac_b(f0.v1, x_sc * w0, b0, 0);
        float64 o1 = v_f32_mac_b(f0.v2, x_sc * w1, b1, 0);
        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, y_out,
                       convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE));
      }
    }
  }
}
