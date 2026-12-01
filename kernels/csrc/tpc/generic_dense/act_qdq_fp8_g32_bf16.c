// SPDX-License-Identifier: Apache-2.0
#include "../block_fp8_framework/activation_quant_common.h"

static inline float64 quant_half(float64 x, int64 lane) {
  float64 mag = (float64)((uint64)x & 0x7fffffffu);
  float64 lo = v_f32_reduce_max(v_f32_sel_less_i32_b(lane, 32, mag, 0.0f));
  float64 hi = v_f32_reduce_max(v_f32_sel_less_i32_b(lane, 32, 0.0f, mag));
  float64 a = v_f32_max_b(v_f32_sel_less_i32_b(lane, 32, lo, hi), 1.0e-4f);
  float64 t = a * 0.0022321429569274187f;
  float64 s = (float64)(((uint64)t + 0x007fffffu) & 0x7f800000u);
  float64 y = fp8_ocp_quant_val_vec(x, s, fp8_pow2_exact_rcp(s)) * s;
  return (float64)(((uint64)y & 0x7fffffffu) | ((uint64)x & 0x80000000u));
}

void main(tensor input, tensor output) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  int64 lane = (int64)read_lane_id_4b_b();
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int g = begin[0]; g < end[0]; ++g) {
      int5 p = {g * 128, row, 0, 0, 0};
      float128 x = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p, input), SW_LINEAR);
      float128 y = {quant_half(x.v1, lane), quant_half(x.v2, lane)};
      v_bf16_st_tnsr(p, output, convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE));
    }
  }
}
