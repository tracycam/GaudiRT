// SPDX-License-Identifier: Apache-2.0
// 24-core BF16 -> IEEE-143 FP8 (max 240.0) per-row power-of-two dynamic quantizer (3 VPU ops/256).
//   - conditional == 0: unconditional (MXFP4/BlockFP8 x_fp8 + x_scale staging)
//   - conditional != 0: early-exits when ovf_group_meta[63, 0] <= 0 (HybridMme Phase 3 backup
//                       emitted BEFORE scatter_final overwrites `out`, preserving x == res == out!)
#include "tpc_math_safe.h"

void main(tensor x_bf16, tensor ovf_group_meta, tensor x_fp8, tensor x_scale,
          int conditional, int valid_tokens) {
  if (conditional != 0) {
    const int ovf_groups = s_i32_ld_g(gen_addr((int5){63, 0, 0, 0, 0}, ovf_group_meta));
    if (ovf_groups <= 0) return;
  }

  const int H = get_dim_size(x_bf16, 0);
  const int raw_T = get_dim_size(x_bf16, 1);
  const int T = (valid_tokens > 0 && valid_tokens < raw_T) ? valid_tokens : raw_T;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int H_512 = H & ~511;

  bfloat128 x_buf[128];

  for (int r = beg[0]; r < end[0]; ++r) {
    if (r >= T) break;
    bfloat128 vmax0 = (bfloat128)(bf16)0.0f;
    bfloat128 vmax1 = (bfloat128)(bf16)0.0f;
    bfloat128 vmax2 = (bfloat128)(bf16)0.0f;
    bfloat128 vmax3 = (bfloat128)(bf16)0.0f;

    if (H <= 16384) {
      int idx = 0;
      int5 sp = {0, r, 0, 0, 0};
      #pragma clang loop unroll(disable)
      for (int c = 0; c < H_512; c += 512) {
        const bfloat128 x0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 x1 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 x2 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 x3 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        x_buf[idx]     = x0;
        x_buf[idx + 1] = x1;
        x_buf[idx + 2] = x2;
        x_buf[idx + 3] = x3;
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(x0));
        vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(x1));
        vmax2 = v_bf16_max_b(vmax2, v_bf16_abs_b(x2));
        vmax3 = v_bf16_max_b(vmax3, v_bf16_abs_b(x3));
        idx += 4;
      }
      for (int c = H_512; c < H; c += 128) {
        const bfloat128 x0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        x_buf[idx++] = x0;
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(x0));
      }
      const bfloat128 vmax_bf = v_bf16_max_b(v_bf16_max_b(vmax0, vmax1),
                                             v_bf16_max_b(vmax2, vmax3));
      const float128 vf = convert_bfloat128_to_float128(vmax_bf, 0);
      const float64 row_max = v_f32_reduce_nolut_max(v_f32_max_b(vf.v1, vf.v2));
      const float128 sc = tpc_fp8_pow2_scale_240(row_max);
      const bfloat128 gain = convert_float128_to_bfloat128((float128){sc.v2, sc.v2}, SW_RHNE);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_scale, sc.v1);

      int q = 0;
      int c = 0;
      #pragma clang loop unroll(disable)
      for (; c < H_512; c += 512) {
        const bfloat128 u0 = x_buf[q]     * gain;
        const bfloat128 u1 = x_buf[q + 1] * gain;
        const bfloat128 u2 = x_buf[q + 2] * gain;
        const bfloat128 u3 = x_buf[q + 3] * gain;
        const minifloat256 m0 = convert_bfloat256_to_minifloat256(
            (bfloat256){u0, u1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        const minifloat256 m1 = convert_bfloat256_to_minifloat256(
            (bfloat256){u2, u3}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr((int5){c,       r, 0, 0, 0}, x_fp8, m0);
        v_f8_st_tnsr((int5){c + 256, r, 0, 0, 0}, x_fp8, m1);
        q += 4;
      }
      for (; c + 256 <= H; c += 256) {
        v_f8_st_tnsr((int5){c, r, 0, 0, 0}, x_fp8,
                     tpc_pack_bf16x2_pow2_to_f8_256(x_buf[q], x_buf[q + 1], gain));
        q += 2;
      }
      if (c < H) {
        const bfloat128 b1 = (c + 128 < H) ? x_buf[q + 1] : (bfloat128)(bf16)0.0f;
        v_f8_st_tnsr((int5){c, r, 0, 0, 0}, x_fp8,
                     tpc_pack_bf16x2_pow2_to_f8_256(x_buf[q], b1, gain));
      }
    } else {
      int5 sp = {0, r, 0, 0, 0};
      for (int c = 0; c < H_512; c += 512) {
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(v_bf16_ld_tnsr_b(sp, x_bf16))); sp[0] += 128;
        vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(v_bf16_ld_tnsr_b(sp, x_bf16))); sp[0] += 128;
        vmax2 = v_bf16_max_b(vmax2, v_bf16_abs_b(v_bf16_ld_tnsr_b(sp, x_bf16))); sp[0] += 128;
        vmax3 = v_bf16_max_b(vmax3, v_bf16_abs_b(v_bf16_ld_tnsr_b(sp, x_bf16))); sp[0] += 128;
      }
      for (int c = H_512; c < H; c += 128) {
        vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(v_bf16_ld_tnsr_b(sp, x_bf16))); sp[0] += 128;
      }
      const bfloat128 vmax_bf = v_bf16_max_b(v_bf16_max_b(vmax0, vmax1),
                                             v_bf16_max_b(vmax2, vmax3));
      const float128 vf = convert_bfloat128_to_float128(vmax_bf, 0);
      const float64 row_max = v_f32_reduce_nolut_max(v_f32_max_b(vf.v1, vf.v2));
      const float128 sc = tpc_fp8_pow2_scale_240(row_max);
      const bfloat128 gain = convert_float128_to_bfloat128((float128){sc.v2, sc.v2}, SW_RHNE);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_scale, sc.v1);

      sp[0] = 0;
      int c = 0;
      for (; c + 256 <= H; c += 256) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 b1 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        v_f8_st_tnsr((int5){c, r, 0, 0, 0}, x_fp8,
                     tpc_pack_bf16x2_pow2_to_f8_256(b0, b1, gain));
      }
      if (c < H) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 b1 = (c + 128 < H) ? v_bf16_ld_tnsr_b(sp, x_bf16) : (bfloat128)(bf16)0.0f;
        v_f8_st_tnsr((int5){c, r, 0, 0, 0}, x_fp8,
                     tpc_pack_bf16x2_pow2_to_f8_256(b0, b1, gain));
      }
    }
  }
}
