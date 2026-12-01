// SPDX-License-Identifier: Apache-2.0
// Division-free 2D/3D mapped GeGLU activation (supports both exact erf and tanh approximation).
#include "../common/tpc_math_safe.h"

void main(tensor input, tensor output, int approximate) {
  const int hidden = get_dim_size(output, 0);
  const int rows = get_dim_size(output, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int b_end = s_i32_max(begin[2] + 1, end[2]);

  for (int b = begin[2]; b < b_end; ++b) {
    for (int rb = begin[1]; rb < end[1]; ++rb) {
      const int r0 = rb * 8;
      const int r_end = s_i32_min(r0 + 8, rows);
      if (r0 >= rows) continue;
      for (int cb = begin[0]; cb < end[0]; ++cb) {
        const int c0 = cb * 512;
        const int c_end = s_i32_min(c0 + 512, hidden);
        if (c0 >= hidden) continue;
        if (approximate != 0) {
          for (int row = r0; row < r_end; ++row) {
            for (int col = c0; col < c_end; col += 128) {
              const int valid = s_i32_min(128, c_end - col);
              const char cnt = (char)(valid - 1);
              int5 gpos = {col, row, b, 0, 0};
              int5 upos = {hidden + col, row, b, 0, 0};
              float128 gate = convert_bfloat128_to_float128(
                  (valid == 128) ? v_bf16_ld_tnsr_b(gpos, input)
                                 : v_bf16_ld_tnsr_partial_b(gpos, input, cnt, 0),
                  SW_LINEAR);
              float128 up = convert_bfloat128_to_float128(
                  (valid == 128) ? v_bf16_ld_tnsr_b(upos, input)
                                 : v_bf16_ld_tnsr_partial_b(upos, input, cnt, 0),
                  SW_LINEAR);
              float128 prod = {
                  tpc_gelu_tanh_f32_safe(gate.v1) * up.v1,
                  tpc_gelu_tanh_f32_safe(gate.v2) * up.v2,
              };
              bfloat128 out_v = convert_float128_to_bfloat128(prod, SW_LINEAR | SW_RHNE);
              if (valid == 128) {
                v_bf16_st_tnsr(gpos, output, out_v);
              } else {
                v_bf16_st_tnsr_partial(gpos, output, out_v, cnt, 0);
              }
            }
          }
        } else {
          for (int row = r0; row < r_end; ++row) {
            for (int col = c0; col < c_end; col += 128) {
              const int valid = s_i32_min(128, c_end - col);
              const char cnt = (char)(valid - 1);
              int5 gpos = {col, row, b, 0, 0};
              int5 upos = {hidden + col, row, b, 0, 0};
              float128 gate = convert_bfloat128_to_float128(
                  (valid == 128) ? v_bf16_ld_tnsr_b(gpos, input)
                                 : v_bf16_ld_tnsr_partial_b(gpos, input, cnt, 0),
                  SW_LINEAR);
              float128 up = convert_bfloat128_to_float128(
                  (valid == 128) ? v_bf16_ld_tnsr_b(upos, input)
                                 : v_bf16_ld_tnsr_partial_b(upos, input, cnt, 0),
                  SW_LINEAR);
              float128 prod = {
                  tpc_gelu_erf_f32_safe(gate.v1) * up.v1,
                  tpc_gelu_erf_f32_safe(gate.v2) * up.v2,
              };
              bfloat128 out_v = convert_float128_to_bfloat128(prod, SW_LINEAR | SW_RHNE);
              if (valid == 128) {
                v_bf16_st_tnsr(gpos, output, out_v);
              } else {
                v_bf16_st_tnsr_partial(gpos, output, out_v, cnt, 0);
              }
            }
          }
        }
      }
    }
  }
}
