// SPDX-License-Identifier: Apache-2.0
// Fast per-128-K-group dynamic IEEE-143 FP8 (bias 7, max 240.0) quantizer for BF16 inputs.
//   x_bf16  : {K, M} BF16
//   x_fp8   : {K, M} FP8_143
//   x_scale : {x_sc_stride, M} FP32  (x_sc_stride = align_up(ceil(K/128), 64) for 256B CL isolation)
// 0 SFU LUTs, single-pass, 24-core parallel over rows with zero cross-core cache-line sharing.
#include "tpc_math_safe.h"

static inline float64 exact_rcp_nonneg_f32(float64 s) {
  float64 r = tpc_rcp_nonneg_f32(s);
  return v_f32_mac_b(v_f32_mac_b(-s, r, 1.0f, 0), r, r, 0);
}

static inline bfloat128 quant_group_128(bfloat128 b, float max_val, float inv_max,
                                        tensor x_scale, int kb, int r) {
  float128 f = v_convert_bf16_to_f32_all_b(b);
  float64 vmax = v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2));
  float64 rmax = v_f32_reduce_nolut_max(vmax);
  float64 esc = tpc_exact_div_const_f32(rmax, max_val, inv_max);
  float64 sc = v_f32_sel_grt_f32_b(rmax, 0.0f, v_f32_max_b(esc, 1.0e-30f), 0.0f);
  float64 isc = exact_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){kb, r, 0, 0, 0}, x_scale, sc, 0, 0);
  return convert_float128_to_bfloat128(
      (float128){tpc_exact_div_round_e4m3(f.v1, sc, isc, max_val),
                 tpc_exact_div_round_e4m3(f.v2, sc, isc, max_val)},
      SW_RHNE);
}

void main(tensor x_bf16, tensor x_fp8, tensor x_scale, float max_val, float inv_max) {
  const int K = get_dim_size(x_bf16, 0);
  const int M = get_dim_size(x_bf16, 1);
  const int n_kb = (K + 127) >> 7;
  int5 begin = get_index_space_offset();
  int5 end = begin + get_index_space_size();

  for (int r = begin[0]; r < end[0]; ++r) {
    if (r >= M) continue;
    for (int kb = 0; kb < n_kb; kb += 2) {
      const int k0 = kb << 7;
      bfloat128 b0 = v_bf16_ld_tnsr_b((int5){k0, r, 0, 0, 0}, x_bf16);
      bfloat128 q0 = quant_group_128(b0, max_val, inv_max, x_scale, kb, r);

      if (kb + 1 < n_kb) {
        bfloat128 b1 = v_bf16_ld_tnsr_b((int5){k0 + 128, r, 0, 0, 0}, x_bf16);
        bfloat128 q1 = quant_group_128(b1, max_val, inv_max, x_scale, kb + 1, r);

        if (k0 + 256 <= K) {
          minifloat256 m = convert_bfloat256_to_minifloat256(
              (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
          v_f8_st_tnsr((int5){k0, r, 0, 0, 0}, x_fp8, m);
        } else {
          minifloat256 m0 = convert_bfloat256_to_minifloat256(
              (bfloat256){q0, (bfloat128)0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
          v_f8_st_tnsr_partial((int5){k0, r, 0, 0, 0}, x_fp8, m0, 127, 0);
          const int rem = K - (k0 + 128);
          minifloat256 m1 = convert_bfloat256_to_minifloat256(
              (bfloat256){q1, (bfloat128)0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
          v_f8_st_tnsr_partial((int5){k0 + 128, r, 0, 0, 0}, x_fp8, m1, (char)(rem - 1), 0);
        }
      } else {
        const int rem = s_i32_min(128, K - k0);
        minifloat256 m0 = convert_bfloat256_to_minifloat256(
            (bfloat256){q0, (bfloat128)0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr_partial((int5){k0, r, 0, 0, 0}, x_fp8, m0, (char)(rem - 1), 0);
      }
    }
  }
}
