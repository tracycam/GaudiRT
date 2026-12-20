// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT BF16 Fused Add + RMSNorm (tpc_simd_pack.h):
// Both outputs consume the same BF16 residual boundary; 4-row SIMD-packed path for width <= 5120
// shares 1 gamma load/convert + 1 reduce + 1 rsqrt across 4 rows.
#include "tpc_simd_pack.h"
#include "norm_math.h"

static inline bfloat128 farn_add_bf16(bfloat128 x, bfloat128 r) {
  float128 a = v_convert_bf16_to_f32_all_b(x), b = v_convert_bf16_to_f32_all_b(r);
  return convert_float128_to_bfloat128((float128){a.v1 + b.v1, a.v2 + b.v2}, SW_RHNE);
}

static inline bfloat128 farn_scale_bf16(bfloat128 x_raw, float64 inv, float64 w0, float64 w1) {
  float128 xf = v_convert_bf16_to_f32_all_b(x_raw);
  return convert_float128_to_bfloat128((float128){(xf.v1 * inv) * w0, (xf.v2 * inv) * w1}, SW_RHNE);
}

void main(tensor x, tensor residual, tensor gamma, tensor residual_out, tensor norm_out,
          float epsilon, float weight_offset) {
  const int width = get_dim_size(x, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0], r_end = end[0];
  if (r_begin >= r_end) return;

  bfloat128 vlm[200];
  const int nvec = (width + 127) >> 7;
  const float inv_w = 1.0f / (float)width;
  const int aligned128 = ((width & 127) == 0);
  TPC_PACK_INIT_MASKS(m4, m2, m1);

  for (int v = 0; v < nvec; ++v) {
    const int k = v << 7, rem = width - k;
    vlm[v] = (rem >= 128) ? v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, gamma)
                          : v_bf16_ld_tnsr_partial_b((int5){k, 0, 0, 0, 0}, gamma, (char)(rem - 1), 0);
  }

  if (aligned128 && nvec <= 40) {
    const int last_row = r_end - 1;
    const int base0 = nvec, base1 = 2 * nvec, base2 = 3 * nvec, base3 = 4 * nvec;
    for (int row = r_begin; row < r_end; row += 4) {
      const int r0 = row, r1 = s_i32_min(row + 1, last_row);
      const int r2 = s_i32_min(row + 2, last_row), r3 = s_i32_min(row + 3, last_row);
      const int store_all4 = (row + 3 < r_end);
      float128 ss0 = {0, 0}, ss1 = {0, 0}, ss2 = {0, 0}, ss3 = {0, 0};
      #pragma clang loop unroll(disable)
      for (int v = 0; v < nvec; ++v) {
        const int k = v << 7;
        bfloat128 rd0 = farn_add_bf16(v_bf16_ld_tnsr_b((int5){k, r0, 0, 0, 0}, x),
                                      v_bf16_ld_tnsr_b((int5){k, r0, 0, 0, 0}, residual));
        bfloat128 rd1 = farn_add_bf16(v_bf16_ld_tnsr_b((int5){k, r1, 0, 0, 0}, x),
                                      v_bf16_ld_tnsr_b((int5){k, r1, 0, 0, 0}, residual));
        bfloat128 rd2 = farn_add_bf16(v_bf16_ld_tnsr_b((int5){k, r2, 0, 0, 0}, x),
                                      v_bf16_ld_tnsr_b((int5){k, r2, 0, 0, 0}, residual));
        bfloat128 rd3 = farn_add_bf16(v_bf16_ld_tnsr_b((int5){k, r3, 0, 0, 0}, x),
                                      v_bf16_ld_tnsr_b((int5){k, r3, 0, 0, 0}, residual));
        vlm[base0 + v] = rd0; vlm[base1 + v] = rd1;
        vlm[base2 + v] = rd2; vlm[base3 + v] = rd3;
        v_bf16_st_tnsr((int5){k, r0, 0, 0, 0}, residual_out, rd0);
        if (store_all4) {
          v_bf16_st_tnsr((int5){k, r1, 0, 0, 0}, residual_out, rd1);
          v_bf16_st_tnsr((int5){k, r2, 0, 0, 0}, residual_out, rd2);
          v_bf16_st_tnsr((int5){k, r3, 0, 0, 0}, residual_out, rd3);
        } else {
          if (row + 1 < r_end) v_bf16_st_tnsr((int5){k, r1, 0, 0, 0}, residual_out, rd1);
          if (row + 2 < r_end) v_bf16_st_tnsr((int5){k, r2, 0, 0, 0}, residual_out, rd2);
        }
        ss0 = v_bf16_mac_acc32_b(rd0, rd0, ss0);
        ss1 = v_bf16_mac_acc32_b(rd1, rd1, ss1);
        ss2 = v_bf16_mac_acc32_b(rd2, rd2, ss2);
        ss3 = v_bf16_mac_acc32_b(rd3, rd3, ss3);
      }
      float64 inv_p = tpc_rsqrt_f32_fast(tpc_pack4_reduce_add_f32(
          ss0.v1 + ss0.v2, ss1.v1 + ss1.v2, ss2.v1 + ss2.v2, ss3.v1 + ss3.v2, m4, m2, m1) * inv_w + epsilon);
      float64 i0, i1, i2, i3;
      TPC_UNPACK_DG4_F32(inv_p, i0, i1, i2, i3);
      #pragma clang loop unroll(disable)
      for (int v = 0; v < nvec; ++v) {
        const int k = v << 7;
        float128 gw = v_convert_bf16_to_f32_all_b(vlm[v]);
        float64 w0 = gw.v1 + weight_offset, w1 = gw.v2 + weight_offset;
        bfloat128 o0 = farn_scale_bf16(vlm[base0 + v], i0, w0, w1);
        bfloat128 o1 = farn_scale_bf16(vlm[base1 + v], i1, w0, w1);
        bfloat128 o2 = farn_scale_bf16(vlm[base2 + v], i2, w0, w1);
        bfloat128 o3 = farn_scale_bf16(vlm[base3 + v], i3, w0, w1);
        v_bf16_st_tnsr((int5){k, r0, 0, 0, 0}, norm_out, o0);
        if (store_all4) {
          v_bf16_st_tnsr((int5){k, r1, 0, 0, 0}, norm_out, o1);
          v_bf16_st_tnsr((int5){k, r2, 0, 0, 0}, norm_out, o2);
          v_bf16_st_tnsr((int5){k, r3, 0, 0, 0}, norm_out, o3);
        } else {
          if (row + 1 < r_end) v_bf16_st_tnsr((int5){k, r1, 0, 0, 0}, norm_out, o1);
          if (row + 2 < r_end) v_bf16_st_tnsr((int5){k, r2, 0, 0, 0}, norm_out, o2);
        }
      }
    }
    return;
  }

  const int sbase = nvec;
  for (int row = r_begin; row < r_end; ++row) {
    float128 ss = {0, 0};
    for (int v = 0; v < nvec; ++v) {
      const int k = v << 7, rem = width - k;
      int5 pos = {k, row, 0, 0, 0};
      bfloat128 xv = (rem >= 128) ? v_bf16_ld_tnsr_b(pos, x) : v_bf16_ld_tnsr_partial_b(pos, x, (char)(rem - 1), 0);
      bfloat128 rv = (rem >= 128) ? v_bf16_ld_tnsr_b(pos, residual) : v_bf16_ld_tnsr_partial_b(pos, residual, (char)(rem - 1), 0);
      bfloat128 rd = farn_add_bf16(xv, rv);
      vlm[sbase + v] = rd;
      if (rem >= 128) v_bf16_st_tnsr(pos, residual_out, rd);
      else v_bf16_st_tnsr_partial(pos, residual_out, rd, (char)(rem - 1), 0);
      ss = v_bf16_mac_acc32_b(rd, rd, ss);
    }
    float64 inv = tpc_rsqrt_f32_fast(norm_sum_squares(ss) * inv_w + epsilon);
    for (int v = 0; v < nvec; ++v) {
      const int k = v << 7, rem = width - k;
      float128 gw = v_convert_bf16_to_f32_all_b(vlm[v]);
      bfloat128 ob = farn_scale_bf16(vlm[sbase + v], inv, gw.v1 + weight_offset, gw.v2 + weight_offset);
      if (rem >= 128) v_bf16_st_tnsr((int5){k, row, 0, 0, 0}, norm_out, ob);
      else v_bf16_st_tnsr_partial((int5){k, row, 0, 0, 0}, norm_out, ob, (char)(rem - 1), 0);
    }
  }
}
