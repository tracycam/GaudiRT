// SPDX-License-Identifier: Apache-2.0
// 24-core BF16 -> IEEE-143 FP8 (max 240.0) per-row dynamic quantizer into SRAM workspace.
//   - conditional == 0: unconditional (MXFP4 VpuStreaming HBM -> SRAM x_fp8 + x_scale)
//   - conditional != 0: early-exits when ovf_group_meta[63, 0] <= 0 (HybridMme Phase 3 backup
//                       emitted BEFORE scatter_final overwrites `out`, preserving x == res == out!)
#include "tpc_math_safe.h"

static inline void tpc_ovf_quant_256(tensor dst, int col, int row,
                                     bfloat128 b0, bfloat128 b1,
                                     float64 scale, float64 inv_s) {
  v_f8_st_tnsr((int5){col, row, 0, 0, 0}, dst,
               tpc_pack_bf16x2_to_f8_256(b0, b1, scale, inv_s));
}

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
      const float128 sc = tpc_fp8_row_scale_240(row_max);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_scale, sc.v1);

      int q = 0;
      int c = 0;
      #pragma clang loop unroll(disable)
      for (; c + 256 <= H; c += 256) {
        tpc_ovf_quant_256(x_fp8, c, r, x_buf[q], x_buf[q + 1], sc.v1, sc.v2);
        q += 2;
      }
      if (c < H) {
        const bfloat128 b1 = (c + 128 < H) ? x_buf[q + 1] : (bfloat128)(bf16)0.0f;
        tpc_ovf_quant_256(x_fp8, c, r, x_buf[q], b1, sc.v1, sc.v2);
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
      const float128 sc = tpc_fp8_row_scale_240(row_max);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_scale, sc.v1);

      sp[0] = 0;
      int c = 0;
      for (; c + 256 <= H; c += 256) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 b1 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        tpc_ovf_quant_256(x_fp8, c, r, b0, b1, sc.v1, sc.v2);
      }
      if (c < H) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        const bfloat128 b1 = (c + 128 < H) ? v_bf16_ld_tnsr_b(sp, x_bf16) : (bfloat128)(bf16)0.0f;
        tpc_ovf_quant_256(x_fp8, c, r, b0, b1, sc.v1, sc.v2);
      }
    }
  }
}
