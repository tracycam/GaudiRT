// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Online-Softmax Attention Output Merge (BF16, supports in-place out == out_a or out_b):
//   out_a : {D, rows} BF16   (rows = T * H_q)
//   lse_a : {rows}    FP32   (log-sum-exp of branch A; -inf if branch A empty)
//   out_b : {D, rows} BF16
//   lse_b : {rows}    FP32   (log-sum-exp of branch B; -inf if branch B empty)
//   out   : {D, rows} BF16   = bf16(wa * out_a + wb * out_b), wa = sigmoid(lse_a - lse_b), wb = 1 - wa
#include "tpc_math_safe.h"

void main(tensor out_a, tensor lse_a, tensor out_b, tensor lse_b, tensor out) {
  const int D = get_dim_size(out, 0);
  const int rows = get_dim_size(out, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[1], rows);
  const int cb_beg = beg[0];
  const int cb_end = end[0];
  const int cb_full_end = s_i32_min(cb_end, D >> 7);

  for (int r = beg[1]; r < r_end; ++r) {
    const float la = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, lse_a));
    const float lb = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, lse_b));

    // Exact overflow/NaN-free merge weights (handles -inf on either or both branches cleanly).
    float64 wa_v, wb_v;
    if (lb <= -1.0e30f) {
      wa_v = (float64)1.0f;
      wb_v = (float64)0.0f;
    } else if (la <= -1.0e30f) {
      wa_v = (float64)0.0f;
      wb_v = (float64)1.0f;
    } else {
      wa_v = tpc_sigmoid_f32_safe((float64)(la - lb));
      wb_v = (float64)1.0f - wa_v;
    }

    int cb = cb_beg;
    #pragma clang loop unroll(disable)
    for (; cb + 1 < cb_full_end; cb += 2) {
      const int c0 = cb << 7;
      const int c1 = c0 + 128;
      // Lane-independent scalar weights -> omit SW_LINEAR for zero unpack/pack shuffle overhead!
      const float128 a0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, out_a), 0);
      const float128 b0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, out_b), 0);
      const float128 a1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, out_a), 0);
      const float128 b1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, out_b), 0);
      const float64 o00 = v_f32_mac_b(b0.v1, wb_v, a0.v1 * wa_v, 0);
      const float64 o01 = v_f32_mac_b(b0.v2, wb_v, a0.v2 * wa_v, 0);
      const float64 o10 = v_f32_mac_b(b1.v1, wb_v, a1.v1 * wa_v, 0);
      const float64 o11 = v_f32_mac_b(b1.v2, wb_v, a1.v2 * wa_v, 0);
      v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){o00, o01}, SW_RHNE));
      v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){o10, o11}, SW_RHNE));
    }
    for (; cb < cb_full_end; ++cb) {
      const int c0 = cb << 7;
      const float128 a0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, out_a), 0);
      const float128 b0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, out_b), 0);
      const float64 o00 = v_f32_mac_b(b0.v1, wb_v, a0.v1 * wa_v, 0);
      const float64 o01 = v_f32_mac_b(b0.v2, wb_v, a0.v2 * wa_v, 0);
      v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out,
                     convert_float128_to_bfloat128((float128){o00, o01}, SW_RHNE));
    }
    if (cb < cb_end) {
      const int c0 = cb << 7;
      const int rem = D - c0;
      if (rem > 0) {
        const char cnt = (char)(rem - 1);
        const float128 a0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c0, r, 0, 0, 0}, out_a, cnt, 0), 0);
        const float128 b0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c0, r, 0, 0, 0}, out_b, cnt, 0), 0);
        const float64 o00 = v_f32_mac_b(b0.v1, wb_v, a0.v1 * wa_v, 0);
        const float64 o01 = v_f32_mac_b(b0.v2, wb_v, a0.v2 * wa_v, 0);
        v_bf16_st_tnsr_partial((int5){c0, r, 0, 0, 0}, out,
                               convert_float128_to_bfloat128((float128){o00, o01}, SW_RHNE), cnt, 0);
      }
    }
  }
}
