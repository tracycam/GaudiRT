// SPDX-License-Identifier: Apache-2.0
#include "act_qdq_fp4_common.h"

static inline float64 quant_half(float64 x, int64 lane) {
  float64 a = v_f32_max_b(fp4_block_max(x, lane, 16), 0.01171875f);
  float64 q0 = a * 0.1666666716337204f;
  float64 r = (a - 4.0f * q0) - 2.0f * q0;
  float64 q = q0 + r * 0.1666666716337204f;
  float64 s = fp8_ocp_quant_val_vec(q, 1.0f, 1.0f);
  return fp4_quant_dequant(x, s, (float64)((uint64)x & 0x7fffffffu), s);
}
void main(tensor input, tensor output) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  int64 lane = (int64)read_lane_id_4b_b();
  for (int row = begin[1]; row < end[1]; ++row)
    for (int g = begin[0]; g < end[0]; ++g) {
      int5 p = {g * 128, row, 0, 0, 0};
      float128 x = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p, input), SW_LINEAR);
      float128 y = {quant_half(x.v1, lane), quant_half(x.v2, lane)};
      v_bf16_st_tnsr(p, output, convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE));
    }
}
