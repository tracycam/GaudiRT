// SPDX-License-Identifier: Apache-2.0
// Pure-VPU FusedRMSNormGated (0 SFU/LUTs): supports SiLU (gate_mode=0) or Sigmoid (gate_mode=1),
// norm_before_gate (1 or 0), and BF16 or F32 gamma (-DRMS_NORM_W_F32).
#include "tpc_math_safe.h"
#include "norm_math.h"

#ifdef RMS_NORM_W_F32
#define RMS_BF16_SW SW_LINEAR
#else
#define RMS_BF16_SW 0
#endif

static inline float64 gate_act_f32(float64 g, int gate_mode) {
  float64 sig = tpc_sigmoid_f32_safe(g);
  return (gate_mode == 0) ? (g * sig) : sig;
}

void main(tensor x, tensor gate, tensor gamma, tensor out,
          float epsilon, int gate_mode, int norm_before_gate) {
  const int width = get_dim_size(x, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  bfloat128 saved_x[64];
  const float inv_width = 1.0f / (float)width;

  for (int row = begin[0]; row < end[0]; ++row) {
    float128 ss = {0, 0};
    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0};
      const int valid = s_i32_min(128, width - k);
      const char cnt = (char)(valid - 1);
      bfloat128 bx = (valid == 128)
                         ? v_bf16_ld_tnsr_b(pos, x)
                         : v_bf16_ld_tnsr_partial_b(pos, x, cnt, 0);
      saved_x[k >> 7] = bx;
      if (norm_before_gate != 0) {
        ss = v_bf16_mac_acc32_b(bx, bx, ss);
      } else {
        bfloat128 bg = (valid == 128)
                           ? v_bf16_ld_tnsr_b(pos, gate)
                           : v_bf16_ld_tnsr_partial_b(pos, gate, cnt, 0);
        float128 fx = convert_bfloat128_to_float128(bx, 0);
        float128 fg = convert_bfloat128_to_float128(bg, 0);
        float64 a1 = fx.v1 * gate_act_f32(fg.v1, gate_mode);
        float64 a2 = fx.v2 * gate_act_f32(fg.v2, gate_mode);
        ss.v1 = v_f32_mac_b(a1, a1, ss.v1, 0);
        ss.v2 = v_f32_mac_b(a2, a2, ss.v2, 0);
      }
    }
    float64 sum = norm_sum_squares(ss);
    float64 inverse = tpc_rsqrt_f32_safe(sum * inv_width + epsilon);

    for (int k = 0; k < width; k += 128) {
      int5 pos = {k, row, 0, 0, 0}, gp0 = {k, 0, 0, 0, 0};
      const int valid = s_i32_min(128, width - k);
      const char cnt = (char)(valid - 1);
      float128 fx = convert_bfloat128_to_float128(saved_x[k >> 7], RMS_BF16_SW);
      bfloat128 bg = (valid == 128)
                         ? v_bf16_ld_tnsr_b(pos, gate)
                         : v_bf16_ld_tnsr_partial_b(pos, gate, cnt, 0);
      float128 fg = convert_bfloat128_to_float128(bg, RMS_BF16_SW);
      float128 fw;
#ifdef RMS_NORM_W_F32
      const int c0 = s_i32_min(64, valid) - 1;
      fw.v1 = (c0 == 63) ? v_f32_ld_tnsr_b(gp0, gamma)
                         : v_f32_ld_tnsr_partial_b(gp0, gamma, (char)c0, 0);
      if (valid > 64) {
        int5 gp1 = {k + 64, 0, 0, 0, 0};
        const int c1 = valid - 64 - 1;
        fw.v2 = (c1 == 63) ? v_f32_ld_tnsr_b(gp1, gamma)
                           : v_f32_ld_tnsr_partial_b(gp1, gamma, (char)c1, 0);
      } else {
        fw.v2 = (float64)0.0f;
      }
#else
      bfloat128 bw = (valid == 128)
                         ? v_bf16_ld_tnsr_b(gp0, gamma)
                         : v_bf16_ld_tnsr_partial_b(gp0, gamma, cnt, 0);
      fw = convert_bfloat128_to_float128(bw, RMS_BF16_SW);
#endif
      float64 g1 = gate_act_f32(fg.v1, gate_mode);
      float64 g2 = gate_act_f32(fg.v2, gate_mode);
      float128 y;
      y.v1 = (fx.v1 * inverse) * fw.v1 * g1;
      y.v2 = (fx.v2 * inverse) * fw.v2 * g2;
      bfloat128 out_bf = convert_float128_to_bfloat128(y, RMS_BF16_SW | SW_RHNE);
      if (valid == 128) {
        v_bf16_st_tnsr(pos, out, out_bf);
      } else {
        v_bf16_st_tnsr_partial(pos, out, out_bf, cnt, 0);
      }
    }
  }
}
