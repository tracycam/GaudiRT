// SPDX-License-Identifier: Apache-2.0
// 24-core SRAM K-block scale-accumulate + fused final bias/residual/BF16 epilogue for Block-FP8 Linear.
//   partial_f32 : {N, cm} FP32 (SRAM, output of 2xMME K-block GEMM)
//   acc_f32     : {N, cm} FP32 (SRAM, running FP32 accumulator across K-blocks)
//   x_scale     : {x_sc_stride, cm} FP32 (SRAM)
//   w_scale     : {ceil(K/128), ceil(N/block_n)} FP32 (HBM)
//   bias        : {N} BF16 or FP32 (ignored unless is_last && has_bias)
//   residual    : {N, cm} BF16 (ignored unless is_last && has_res)
//   out_bf16    : {N, cm} BF16 (written only when is_last)
// Flags: bit0=is_first, bit1=is_last, bit2=has_bias, bit3=bias_is_f32, bit4=has_res.
// 24 cores partition (row, 128-col chunk) so every core owns disjoint 256B BF16 / 512B FP32 CLs.
#include "tpc_math_safe.h"

void main(tensor partial_f32, tensor acc_f32, tensor x_scale, tensor w_scale,
          tensor bias, tensor residual, tensor out_bf16,
          int cm, int N, int kb, int block_n, int flags) {
  const int wid = get_index_space_offset()[0];
  const int n_chunks = (N + 127) >> 7;
  const int is_first = (flags & 1);
  const int is_last  = (flags & 2);
  const int has_bias = (flags & 4);
  const int bias_f32 = (flags & 8);
  const int has_res  = (flags & 16);
  const uint64 lanes = read_lane_id_4b_b();

  int r = 0;
  int chunk = wid;
  while (chunk >= n_chunks) {
    chunk -= n_chunks;
    ++r;
  }
  while (r < cm) {
    const int n0 = chunk << 7;
    const int valid_n = s_i32_min(128, N - n0);

    const float sx = s_f32_ld_g(gen_addr((int5){kb, r, 0, 0, 0}, x_scale));
    float64 p0 = v_f32_ld_tnsr_b((int5){n0, r, 0, 0, 0}, partial_f32);
    float64 p1 = (valid_n > 64) ? v_f32_ld_tnsr_b((int5){n0 + 64, r, 0, 0, 0}, partial_f32) : (float64)0.0f;

    // Fast path for standard block_n == 128 (or 64-aligned): scalar broadcast per 64 lanes.
    float64 sc0, sc1;
    if (block_n == 128) {
      const float sw = s_f32_ld_g(gen_addr((int5){kb, chunk, 0, 0, 0}, w_scale));
      sc0 = (float64)(sx * sw);
      sc1 = sc0;
    } else if ((block_n & 63) == 0) {
      const float sw0 = s_f32_ld_g(gen_addr((int5){kb, n0 / block_n, 0, 0, 0}, w_scale));
      sc0 = (float64)(sx * sw0);
      if (valid_n > 64) {
        const float sw1 = s_f32_ld_g(gen_addr((int5){kb, (n0 + 64) / block_n, 0, 0, 0}, w_scale));
        sc1 = (float64)(sx * sw1);
      } else {
        sc1 = (float64)0.0f;
      }
    } else {
      sc0 = (float64)0.0f;
      sc1 = (float64)0.0f;
      for (int i = 0; i < s_i32_min(64, valid_n); ++i) {
        const float sw = s_f32_ld_g(gen_addr((int5){kb, (n0 + i) / block_n, 0, 0, 0}, w_scale));
        sc0 = v_f32_sel_eq_u32_b(lanes, (unsigned)i, (float64)(sx * sw), sc0);
      }
      for (int i = 64; i < valid_n; ++i) {
        const float sw = s_f32_ld_g(gen_addr((int5){kb, (n0 + i) / block_n, 0, 0, 0}, w_scale));
        sc1 = v_f32_sel_eq_u32_b(lanes, (unsigned)(i - 64), (float64)(sx * sw), sc1);
      }
    }

    float64 a0, a1;
    if (is_first) {
      a0 = p0 * sc0;
      a1 = p1 * sc1;
    } else {
      a0 = v_f32_ld_tnsr_b((int5){n0, r, 0, 0, 0}, acc_f32);
      a1 = (valid_n > 64) ? v_f32_ld_tnsr_b((int5){n0 + 64, r, 0, 0, 0}, acc_f32) : (float64)0.0f;
      a0 = v_f32_mac_b(p0, sc0, a0, 0);
      a1 = v_f32_mac_b(p1, sc1, a1, 0);
    }

    if (!is_last) {
      v_f32_st_tnsr((int5){n0, r, 0, 0, 0}, acc_f32, a0);
      if (valid_n > 64) {
        v_f32_st_tnsr((int5){n0 + 64, r, 0, 0, 0}, acc_f32, a1);
      }
    } else {
      if (has_bias) {
        if (bias_f32) {
          a0 = a0 + v_f32_ld_tnsr_b((int5){n0, 0, 0, 0, 0}, bias);
          if (valid_n > 64) {
            a1 = a1 + v_f32_ld_tnsr_b((int5){n0 + 64, 0, 0, 0, 0}, bias);
          }
        } else {
          bfloat128 b = v_bf16_ld_tnsr_b((int5){n0, 0, 0, 0, 0}, bias);
          float128 bf = convert_bfloat128_to_float128(b, SW_LINEAR);
          a0 = a0 + bf.v1;
          a1 = a1 + bf.v2;
        }
      }
      if (has_res) {
        bfloat128 rv = v_bf16_ld_tnsr_b((int5){n0, r, 0, 0, 0}, residual);
        float128 rf = convert_bfloat128_to_float128(rv, SW_LINEAR);
        a0 = a0 + rf.v1;
        a1 = a1 + rf.v2;
      }
      bfloat128 ob = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
      if (valid_n >= 128) {
        v_bf16_st_tnsr((int5){n0, r, 0, 0, 0}, out_bf16, ob);
      } else {
        v_bf16_st_tnsr_partial((int5){n0, r, 0, 0, 0}, out_bf16, ob, (char)(valid_n - 1), 0);
      }
    }

    chunk += 24;
    while (chunk >= n_chunks) {
      chunk -= n_chunks;
      ++r;
    }
  }
}
