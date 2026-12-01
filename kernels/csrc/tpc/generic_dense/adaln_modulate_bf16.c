// SPDX-License-Identifier: Apache-2.0
// Fused AdaLN RMSNorm + Modulation (BF16) for DiT / Video-Transformer blocks.
// Computes per-row RMSNorm in FP32 (optional affine gamma) followed by
// y[t, d] = bf16(normed[t, d] * (1 + scale[adaln_idx[t], d]) + shift[adaln_idx[t], d]).
//
// Invariants:
// - D = get_dim_size(x, 0) is a multiple of 128 (256B cache-line aligned per row).
// - Uses two-pass over D (no VLM row buffer), pure-VPU butterfly sum reduction,
//   and LUT-free pure-VPU rsqrt & rcp from tpc_math_safe.h (zero SFU lookup,
//   zero div, specialFunctionUsed = 0, st_l_v = 0, ld_l_v = 0).
#include "../common/tpc_math_safe.h"

static inline float64 adaln_reduce_add_f32_nolut(float64 x, uchar256 m4,
                                                 uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xffffffff,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 adaln_sum_squares(float128 sums, uchar256 m4,
                                        uchar256 m2, uchar256 m1) {
  float64 lanes = sums.v1 + sums.v2;
  float64 first_error = (sums.v1 - lanes) + sums.v2;
  float64 second_error = (sums.v2 - lanes) + sums.v1;
  float64 join_error = v_f32_sel_geq_f32_b(sums.v1, sums.v2, first_error, second_error);
  float64 total = adaln_reduce_add_f32_nolut(lanes, m4, m2, m1);
  float64 residual = adaln_reduce_add_f32_nolut(
      (lanes - total * (1.0f / 64.0f)) + join_error, m4, m2, m1);
  residual = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7f800000), 0.f, residual);
  return total + residual;
}

void main(tensor x, tensor mod_table, tensor adaln_idx, tensor gamma, tensor y,
          float epsilon, int shift_chunk, int scale_chunk, int has_gamma) {
  const int width = get_dim_size(x, 0);
  const int shift_off = shift_chunk * width;
  const int scale_off = scale_chunk * width;
  const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  if (has_gamma) {
    for (int row = begin[0]; row < end[0]; ++row) {
      const int m_idx = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, adaln_idx));
      float128 ss = {0, 0};
      int5 xp = {0, row, 0, 0, 0};
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        bfloat128 xv = v_bf16_ld_tnsr_b(xp, x);
        xp[0] += 128;
        ss = v_bf16_mac_acc32_b(xv, xv, ss);
      }
      float64 sum = adaln_sum_squares(ss, m4, m2, m1);
      float64 inv_rms = tpc_rsqrt_f32_safe(v_f32_mac_b(sum, inv_width, (float64)epsilon, 0));

      xp[0] = 0;
      int5 sp = {shift_off, m_idx, 0, 0, 0};
      int5 cp = {scale_off, m_idx, 0, 0, 0};
      int5 gp = {0, 0, 0, 0, 0};
      int5 yp = {0, row, 0, 0, 0};
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        float128 xv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xp, x));
        float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sp, mod_table));
        float128 cv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cp, mod_table));
        float128 gv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gp, gamma));
        xp[0] += 128;
        sp[0] += 128;
        cp[0] += 128;
        gp[0] += 128;
        float128 out = {
            v_f32_mac_b((xv.v1 * inv_rms) * gv.v1, 1.0f + cv.v1, sv.v1, 0),
            v_f32_mac_b((xv.v2 * inv_rms) * gv.v2, 1.0f + cv.v2, sv.v2, 0),
        };
        v_bf16_st_tnsr(yp, y, convert_float128_to_bfloat128(out, SW_RHNE));
        yp[0] += 128;
      }
    }
  } else {
    for (int row = begin[0]; row < end[0]; ++row) {
      const int m_idx = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, adaln_idx));
      float128 ss = {0, 0};
      int5 xp = {0, row, 0, 0, 0};
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        bfloat128 xv = v_bf16_ld_tnsr_b(xp, x);
        xp[0] += 128;
        ss = v_bf16_mac_acc32_b(xv, xv, ss);
      }
      float64 sum = adaln_sum_squares(ss, m4, m2, m1);
      float64 inv_rms = tpc_rsqrt_f32_safe(v_f32_mac_b(sum, inv_width, (float64)epsilon, 0));

      xp[0] = 0;
      int5 sp = {shift_off, m_idx, 0, 0, 0};
      int5 cp = {scale_off, m_idx, 0, 0, 0};
      int5 yp = {0, row, 0, 0, 0};
      #pragma clang loop unroll_count(2)
      for (int k = 0; k < width; k += 128) {
        float128 xv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xp, x));
        float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sp, mod_table));
        float128 cv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cp, mod_table));
        xp[0] += 128;
        sp[0] += 128;
        cp[0] += 128;
        float128 out = {
            v_f32_mac_b(xv.v1 * inv_rms, 1.0f + cv.v1, sv.v1, 0),
            v_f32_mac_b(xv.v2 * inv_rms, 1.0f + cv.v2, sv.v2, 0),
        };
        v_bf16_st_tnsr(yp, y, convert_float128_to_bfloat128(out, SW_RHNE));
        yp[0] += 128;
      }
    }
  }
}
