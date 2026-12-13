// SPDX-License-Identifier: Apache-2.0
// Batched MME products [block, row, column] live in SRAM. Each TPC
// owns 128 output columns, reducing K blocks in order in FP32 registers.
#include "tpc_math_safe.h"

static inline float64 weight_scales(tensor scales, int kb, int col, int width, int block_n) {
  int b = col / block_n;
  float64 result = v_f32_ld_g(gen_addr((int5){kb, b, 0, 0, 0}, scales));
  unsigned boundary = (unsigned)block_n - (unsigned)(col - b * block_n);
  for (; boundary < (unsigned)width; boundary += (unsigned)block_n) {
    ++b;
    float64 next = v_f32_ld_g(gen_addr((int5){kb, b, 0, 0, 0}, scales));
    result = v_f32_sel_less_u32_b(read_lane_id_4b_b(), boundary, result, next);
  }
  return result;
}

void main(tensor partial, tensor x_scale, tensor w_scale, tensor bias,
          tensor residual, tensor out, int block_n, int flags, int first_col) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int blocks = get_dim_size(partial, 2);
  const int n = get_dim_size(out, 0);
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int chunk = begin[0]; chunk < end[0]; ++chunk) {
      int local_col = chunk * 128, col = first_col + local_col;
      int width = s_i32_min(n - col, 128);
      float64 lo = 0, hi = 0;
      // Vector broadcasts avoid the blocking scalar load scoreboard.
      if (block_n == 128) {
        for (int kb = 0; kb < blocks; ++kb) {
          float64 sx = v_f32_ld_g(gen_addr((int5){kb, row, 0, 0, 0}, x_scale));
          float64 sw = v_f32_ld_g(gen_addr((int5){kb, col >> 7, 0, 0, 0}, w_scale));
          float64 factor = sx * sw;
          lo = v_f32_mac_b(v_f32_ld_tnsr_b((int5){local_col, row, kb, 0, 0}, partial), factor, lo, 0);
          hi = v_f32_mac_b(v_f32_ld_tnsr_b((int5){local_col + 64, row, kb, 0, 0}, partial), factor, hi, 0);
        }
      } else {
        for (int kb = 0; kb < blocks; ++kb) {
          float64 sx = v_f32_ld_g(gen_addr((int5){kb, row, 0, 0, 0}, x_scale));
          float64 s0 = weight_scales(w_scale, kb, col, s_i32_min(64, width), block_n) * sx;
          lo = v_f32_mac_b(v_f32_ld_tnsr_b((int5){local_col, row, kb, 0, 0}, partial), s0, lo, 0);
          if (width > 64) {
            float64 s1 = weight_scales(w_scale, kb, col + 64, width - 64, block_n) * sx;
            hi = v_f32_mac_b(v_f32_ld_tnsr_b((int5){local_col + 64, row, kb, 0, 0}, partial), s1, hi, 0);
          }
        }
      }
      if (flags & 1) {
        if (flags & 2) {
          lo += v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, bias);
          if (width > 64) hi += v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, bias);
        } else {
          float128 b = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, bias), SW_LINEAR);
          lo += b.v1;
          hi += b.v2;
        }
      }
      int5 p = {col, row, 0, 0, 0};
      if (flags & 4) {
        float128 res = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p, residual), SW_LINEAR);
        lo += res.v1;
        hi += res.v2;
      }
      bfloat128 y = convert_float128_to_bfloat128((float128){lo, hi}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial(p, out, y, (char)(width - 1), 0);
    }
  }
}
