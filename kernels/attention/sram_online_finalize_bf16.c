// SPDX-License-Identifier: Apache-2.0
// SRAM-native online-softmax finalization:
//   run_sum : [tile_q, heads]    (FP32, SRAM)
//   run_acc : [D, tile_q, heads] (FP32, SRAM)
//   result  : if out_is_nhd == 0 -> [D, S_q, heads] (BF16, HND)
//             if out_is_nhd != 0 -> [D, heads, S_q] (BF16, NHD)
//   out_row_offset : starting query token index in `result`
//   out_is_nhd     : 0 = HND [H, S_q, D], 1 = NHD [S_q, H, D]
// Index space: {ceil(tile_q/64), heads}.
#include "tpc_math_safe.h"

void main(tensor run_sum, tensor run_acc, tensor result,
          int out_row_offset, int head_offset, int out_is_nhd) {
  const int width = get_dim_size(run_acc, 0);
  const int rows = get_dim_size(run_acc, 1);
  const int heads = get_dim_size(run_acc, 2);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  for (int h = begin[1]; h < end[1]; ++h) {
    if (h >= heads) continue;
    const int hd = head_offset + h;
    for (int block = begin[0]; block < end[0]; ++block) {
      const int first = block * 64;
      if (first >= rows) continue;
      int5 stat = {first, h, 0, 0, 0};
      float64 denom = v_f32_ld_tnsr_b(stat, run_sum);
      float64 inv = tpc_rcp_nonneg_f32(denom);
      const int last = s_i32_min(rows - first, 64);

      if (width == 128) {
        int item = 0;
        for (; item + 1 < last; item += 2) {
          float64 r0 = v_broadcast_element_f32(inv, item);
          float64 r1 = v_broadcast_element_f32(inv, item + 1);
          const int q0 = first + item;
          const int q1 = first + item + 1;
          int5 s0 = {0, q0, h, 0, 0};
          int5 s1 = {0, q1, h, 0, 0};
          float64 a0 = v_f32_ld_tnsr_b(s0, run_acc); s0[0] = 64;
          float64 b0 = v_f32_ld_tnsr_b(s0, run_acc);
          float64 a1 = v_f32_ld_tnsr_b(s1, run_acc); s1[0] = 64;
          float64 b1 = v_f32_ld_tnsr_b(s1, run_acc);
          int5 d0 = (out_is_nhd != 0) ? (int5){0, hd, out_row_offset + q0, 0, 0}
                                      : (int5){0, out_row_offset + q0, hd, 0, 0};
          int5 d1 = (out_is_nhd != 0) ? (int5){0, hd, out_row_offset + q1, 0, 0}
                                      : (int5){0, out_row_offset + q1, hd, 0, 0};
          v_bf16_st_tnsr(d0, result,
                         convert_float128_to_bfloat128((float128){a0 * r0, b0 * r0},
                                                       SW_LINEAR | SW_RHNE));
          v_bf16_st_tnsr(d1, result,
                         convert_float128_to_bfloat128((float128){a1 * r1, b1 * r1},
                                                       SW_LINEAR | SW_RHNE));
        }
        for (; item < last; ++item) {
          float64 r = v_broadcast_element_f32(inv, item);
          const int q = first + item;
          int5 s = {0, q, h, 0, 0};
          float64 a = v_f32_ld_tnsr_b(s, run_acc); s[0] = 64;
          float64 b = v_f32_ld_tnsr_b(s, run_acc);
          int5 d = (out_is_nhd != 0) ? (int5){0, hd, out_row_offset + q, 0, 0}
                                     : (int5){0, out_row_offset + q, hd, 0, 0};
          v_bf16_st_tnsr(d, result,
                         convert_float128_to_bfloat128((float128){a * r, b * r},
                                                       SW_LINEAR | SW_RHNE));
        }
      } else if (width == 256) {
        for (int item = 0; item < last; ++item) {
          float64 r = v_broadcast_element_f32(inv, item);
          const int q = first + item;
          int5 s0 = {0, q, h, 0, 0}, s1 = {64, q, h, 0, 0};
          int5 s2 = {128, q, h, 0, 0}, s3 = {192, q, h, 0, 0};
          int5 d0 = (out_is_nhd != 0) ? (int5){0, hd, out_row_offset + q, 0, 0}
                                      : (int5){0, out_row_offset + q, hd, 0, 0};
          int5 d2 = (out_is_nhd != 0) ? (int5){128, hd, out_row_offset + q, 0, 0}
                                      : (int5){128, out_row_offset + q, hd, 0, 0};
          v_bf16_st_tnsr(d0, result,
                         convert_float128_to_bfloat128(
                             (float128){v_f32_ld_tnsr_b(s0, run_acc) * r,
                                        v_f32_ld_tnsr_b(s1, run_acc) * r},
                             SW_LINEAR | SW_RHNE));
          v_bf16_st_tnsr(d2, result,
                         convert_float128_to_bfloat128(
                             (float128){v_f32_ld_tnsr_b(s2, run_acc) * r,
                                        v_f32_ld_tnsr_b(s3, run_acc) * r},
                             SW_LINEAR | SW_RHNE));
        }
      } else {
        for (int item = 0; item < last; ++item) {
          float64 r = v_broadcast_element_f32(inv, item);
          const int q = first + item;
          for (int col = 0; col < width; col += 128) {
            const char cnt = (char)(s_i32_min(128, width - col) - 1);
            int5 s0 = {col, q, h, 0, 0};
            int5 s1 = {col + 64, q, h, 0, 0};
            float64 a = v_f32_ld_tnsr_b(s0, run_acc) * r;
            float64 b = (col + 64 < width) ? (v_f32_ld_tnsr_b(s1, run_acc) * r) : (float64)0.0f;
            int5 d0 = (out_is_nhd != 0) ? (int5){col, hd, out_row_offset + q, 0, 0}
                                        : (int5){col, out_row_offset + q, hd, 0, 0};
            v_bf16_st_tnsr_partial(
                d0, result,
                convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE),
                cnt, 0);
          }
        }
      }
    }
  }
}
