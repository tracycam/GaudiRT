// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Normalized-Dot Gated Multi-Stream Residual Update:
//   x        : {D, M, T} BF16
//   kv       : {D, M + 1, T} BF16  (kv[:, 0..M-1, t] = keys, kv[:, M, t] = shared value)
//   q_weight : {D, M} BF16
//   k_weight : {D, M} BF16
//   mask_ids : {T} INT32 (or {2, T} INT32 little-endian INT64; dummy when has_mask == 0)
//   out      : {D, M, T} BF16 (safe for in-place out == x)
//
// Per (token t, stream m):
//   if (has_mask && mask_ids[t] == skip_id): out[t, m, :] = x[t, m, :]
//   else:
//     rstd_x = rsqrt(mean(x^2) + eps), rstd_k = rsqrt(mean(key^2) + eps)
//     dot    = sum((x * (q_w * k_w)) * key) * (rstd_x * rstd_k) * inv_sqrt_dim
//     gate   = sigmoid(copysign(sqrt(max(|dot|, clamp_value)), dot))
//     out    = bf16(x + gate * value)
#include "norm_math.h"

void main(tensor x, tensor kv, tensor q_weight, tensor k_weight, tensor mask_ids, tensor out,
          int D, int M, int T,
          float eps, float clamp_value, float inv_sqrt_dim, float inv_dim,
          int has_mask, int mask_is_i64, int skip_lo, int skip_hi) {
  const int total_rows = T * M;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], total_rows);

  // 16 KiB VLM cache for x when D <= 8192 (eliminates second HBM read of x!).
  bfloat128 x_vlm[64];
  const int cache_x = (D <= 8192);

  for (int row = beg[0]; row < r_end; ++row) {
    const int t = row / M;
    const int m = row - t * M;

    int skip = 0;
    if (has_mask != 0) {
      if (mask_is_i64 != 0) {
        const int lo = s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, mask_ids));
        const int hi = s_i32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, mask_ids));
        skip = (lo == skip_lo && hi == skip_hi);
      } else {
        const int id = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, mask_ids));
        skip = (id == skip_lo);
      }
    }

    if (skip != 0) {
      for (int c = 0; c < D; c += 128) {
        const int rem = D - c;
        if (rem >= 128) {
          const bfloat128 xb = v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, x);
          v_bf16_st_tnsr((int5){c, m, t, 0, 0}, out, xb);
        } else {
          const char cnt = (char)(rem - 1);
          const bfloat128 xb = v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, x, cnt, 0);
          v_bf16_st_tnsr_partial((int5){c, m, t, 0, 0}, out, xb, cnt, 0);
        }
      }
      continue;
    }

    float64 sx0 = 0.0f, sx1 = 0.0f;
    float64 sk0 = 0.0f, sk1 = 0.0f;
    float64 sd0 = 0.0f, sd1 = 0.0f;
    int vc = 0;

    #pragma clang loop unroll(disable)
    for (int c = 0; c < D; c += 128) {
      const int rem = D - c;
      bfloat128 xb, kb, qwb, kwb;
      if (rem >= 128) {
        xb  = v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, x);
        kb  = v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, kv);
        qwb = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, q_weight);
        kwb = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, k_weight);
      } else {
        const char cnt = (char)(rem - 1);
        xb  = v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, x, cnt, 0);
        kb  = v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, kv, cnt, 0);
        qwb = v_bf16_ld_tnsr_partial_b((int5){c, m, 0, 0, 0}, q_weight, cnt, 0);
        kwb = v_bf16_ld_tnsr_partial_b((int5){c, m, 0, 0, 0}, k_weight, cnt, 0);
      }
      if (cache_x) x_vlm[vc++] = xb;

      const float128 xf  = convert_bfloat128_to_float128(xb, SW_LINEAR);
      const float128 kf  = convert_bfloat128_to_float128(kb, SW_LINEAR);
      const float128 qwf = convert_bfloat128_to_float128(qwb, SW_LINEAR);
      const float128 kwf = convert_bfloat128_to_float128(kwb, SW_LINEAR);

      sx0 = v_f32_mac_b(xf.v1, xf.v1, sx0, 0);
      sx1 = v_f32_mac_b(xf.v2, xf.v2, sx1, 0);
      sk0 = v_f32_mac_b(kf.v1, kf.v1, sk0, 0);
      sk1 = v_f32_mac_b(kf.v2, kf.v2, sk1, 0);

      const float64 w0 = qwf.v1 * kwf.v1;
      const float64 w1 = qwf.v2 * kwf.v2;
      sd0 = v_f32_mac_b(xf.v1 * w0, kf.v1, sd0, 0);
      sd1 = v_f32_mac_b(xf.v2 * w1, kf.v2, sd1, 0);
    }

    const float64 sum_x2 = norm_sum_squares((float128){sx0, sx1});
    const float64 sum_k2 = norm_sum_squares((float128){sk0, sk1});
    const float64 sum_d  = v_f32_reduce_nolut_add(sd0 + sd1);

    const float64 rstd_x = norm_refined_rsqrt(sum_x2 * inv_dim + eps);
    const float64 rstd_k = norm_refined_rsqrt(sum_k2 * inv_dim + eps);
    const float64 dot = sum_d * (rstd_x * rstd_k) * inv_sqrt_dim;

    const float64 mag = tpc_sqrt_f32_safe(v_f32_max_b(v_f32_abs_b(dot), clamp_value));
    const float64 signed_mag = (float64)(((uint64)dot & 0x80000000u) | ((uint64)mag & 0x7fffffffu));
    const float64 gate = tpc_sigmoid_f32_safe(signed_mag);

    vc = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < D; c += 128) {
      const int rem = D - c;
      bfloat128 xb, vb;
      if (rem >= 128) {
        xb = cache_x ? x_vlm[vc++] : v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, x);
        vb = v_bf16_ld_tnsr_b((int5){c, M, t, 0, 0}, kv);
      } else {
        const char cnt = (char)(rem - 1);
        xb = cache_x ? x_vlm[vc++] : v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, x, cnt, 0);
        vb = v_bf16_ld_tnsr_partial_b((int5){c, M, t, 0, 0}, kv, cnt, 0);
      }
      const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
      const float128 vf = convert_bfloat128_to_float128(vb, SW_LINEAR);
      const float64 y0 = v_f32_mac_b(vf.v1, gate, xf.v1, 0);
      const float64 y1 = v_f32_mac_b(vf.v2, gate, xf.v2, 0);
      const bfloat128 ob = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
      if (rem >= 128) {
        v_bf16_st_tnsr((int5){c, m, t, 0, 0}, out, ob);
      } else {
        v_bf16_st_tnsr_partial((int5){c, m, t, 0, 0}, out, ob, (char)(rem - 1), 0);
      }
    }
  }
}
