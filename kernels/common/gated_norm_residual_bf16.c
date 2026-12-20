// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Normalized-Dot Gated Multi-Stream Residual Update:
//   x        : {D, M, T} BF16
//   kv       : {D, M + 1, T} BF16  (kv[:, 0..M-1, t] = keys, kv[:, M, t] = shared value)
//   q_weight : {D, M} BF16
//   k_weight : {D, M} BF16
//   mask_ids : {T} INT32 (or {2, T} INT32 little-endian INT64; dummy when has_mask == 0)
//   out      : {D, M, T} BF16 (safe for in-place out == x)
//
// 2D launch index space: dim0 = stream m in [0, M), dim1 = token t in [0, T).
// Outer m-loop hoists w = q_weight[:, m] * k_weight[:, m] into VLM once per stream,
// eliminating 100% of repeated weight HBM reads and row/M integer divisions.
#include "norm_math.h"

void main(tensor x, tensor kv, tensor q_weight, tensor k_weight, tensor mask_ids, tensor out,
          int D, int M, int T,
          float eps, float clamp_value, float inv_sqrt_dim, float inv_dim,
          int has_mask, int mask_is_i64, int skip_lo, int skip_hi) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int m_beg = beg[0];
  const int m_end = s_i32_min(end[0], M);
  const int t_beg = beg[1];
  const int t_end = s_i32_min(end[1], T);
  if (m_beg >= m_end || t_beg >= t_end) return;

  // 48 KiB VLM (0 SFUs -> 64 KiB VLM):
  //   x_vlm[64] = 16 KiB BF16 cache of x[:, m, t] (eliminates 2nd HBM read of x)
  //   w_vlm[64] = 32 KiB FP32 cache of q_weight[:, m] * k_weight[:, m] (hoisted per stream m)
  bfloat128 x_vlm[64];
  float128 w_vlm[64];
  const int cache_vlm = (D <= 8192);
  const int d_full256 = D & ~255;

  for (int m = m_beg; m < m_end; ++m) {
    if (cache_vlm) {
      int vc = 0;
      for (int c = 0; c < D; c += 128) {
        const int rem = D - c;
        bfloat128 qwb, kwb;
        if (rem >= 128) {
          qwb = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, q_weight);
          kwb = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, k_weight);
        } else {
          const char cnt = (char)(rem - 1);
          qwb = v_bf16_ld_tnsr_partial_b((int5){c, m, 0, 0, 0}, q_weight, cnt, 0);
          kwb = v_bf16_ld_tnsr_partial_b((int5){c, m, 0, 0, 0}, k_weight, cnt, 0);
        }
        const float128 qwf = convert_bfloat128_to_float128(qwb, 0);
        const float128 kwf = convert_bfloat128_to_float128(kwb, 0);
        w_vlm[vc++] = (float128){qwf.v1 * kwf.v1, qwf.v2 * kwf.v2};
      }
    }

    for (int t = t_beg; t < t_end; ++t) {
      if (has_mask != 0) {
        int skip = 0;
        if (mask_is_i64 != 0) {
          const int lo = s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, mask_ids));
          const int hi = s_i32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, mask_ids));
          skip = (lo == skip_lo && hi == skip_hi);
        } else {
          const int id = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, mask_ids));
          skip = (id == skip_lo);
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
      }

      float128 sx = {0.0f, 0.0f};
      float128 sk = {0.0f, 0.0f};
      float64 sd0 = 0.0f, sd1 = 0.0f;

      if (cache_vlm) {
        int vc = 0;
        int c = 0;
        #pragma clang loop unroll(disable)
        for (; c < d_full256; c += 256) {
          const bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){c,       m, t, 0, 0}, x);
          const bfloat128 kb0 = v_bf16_ld_tnsr_b((int5){c,       m, t, 0, 0}, kv);
          const bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){c + 128, m, t, 0, 0}, x);
          const bfloat128 kb1 = v_bf16_ld_tnsr_b((int5){c + 128, m, t, 0, 0}, kv);
          x_vlm[vc]     = xb0;
          x_vlm[vc + 1] = xb1;
          const float128 w0 = w_vlm[vc];
          const float128 w1 = w_vlm[vc + 1];
          vc += 2;

          sx = v_bf16_mac_acc32_b(xb0, xb0, sx);
          sk = v_bf16_mac_acc32_b(kb0, kb0, sk);
          sx = v_bf16_mac_acc32_b(xb1, xb1, sx);
          sk = v_bf16_mac_acc32_b(kb1, kb1, sk);

          const float128 xf0 = convert_bfloat128_to_float128(xb0, 0);
          const float128 kf0 = convert_bfloat128_to_float128(kb0, 0);
          const float128 xf1 = convert_bfloat128_to_float128(xb1, 0);
          const float128 kf1 = convert_bfloat128_to_float128(kb1, 0);

          sd0 = v_f32_mac_b(xf0.v1 * w0.v1, kf0.v1, sd0, 0);
          sd1 = v_f32_mac_b(xf0.v2 * w0.v2, kf0.v2, sd1, 0);
          sd0 = v_f32_mac_b(xf1.v1 * w1.v1, kf1.v1, sd0, 0);
          sd1 = v_f32_mac_b(xf1.v2 * w1.v2, kf1.v2, sd1, 0);
        }
        for (; c < D; c += 128) {
          const int rem = D - c;
          bfloat128 xb, kb;
          if (rem >= 128) {
            xb = v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, x);
            kb = v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, kv);
          } else {
            const char cnt = (char)(rem - 1);
            xb = v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, x, cnt, 0);
            kb = v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, kv, cnt, 0);
          }
          x_vlm[vc] = xb;
          const float128 w = w_vlm[vc++];
          sx = v_bf16_mac_acc32_b(xb, xb, sx);
          sk = v_bf16_mac_acc32_b(kb, kb, sk);
          const float128 xf = convert_bfloat128_to_float128(xb, 0);
          const float128 kf = convert_bfloat128_to_float128(kb, 0);
          sd0 = v_f32_mac_b(xf.v1 * w.v1, kf.v1, sd0, 0);
          sd1 = v_f32_mac_b(xf.v2 * w.v2, kf.v2, sd1, 0);
        }
      } else {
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
          sx = v_bf16_mac_acc32_b(xb, xb, sx);
          sk = v_bf16_mac_acc32_b(kb, kb, sk);
          const float128 xf  = convert_bfloat128_to_float128(xb, 0);
          const float128 kf  = convert_bfloat128_to_float128(kb, 0);
          const float128 qwf = convert_bfloat128_to_float128(qwb, 0);
          const float128 kwf = convert_bfloat128_to_float128(kwb, 0);
          sd0 = v_f32_mac_b(xf.v1 * (qwf.v1 * kwf.v1), kf.v1, sd0, 0);
          sd1 = v_f32_mac_b(xf.v2 * (qwf.v2 * kwf.v2), kf.v2, sd1, 0);
        }
      }

      const float64 sum_x2 = norm_sum_squares(sx);
      const float64 sum_k2 = norm_sum_squares(sk);
      const float64 sum_d  = v_f32_reduce_nolut_add(sd0 + sd1);

      const float64 rstd_x = norm_refined_rsqrt(sum_x2 * inv_dim + eps);
      const float64 rstd_k = norm_refined_rsqrt(sum_k2 * inv_dim + eps);
      const float64 dot = sum_d * (rstd_x * rstd_k) * inv_sqrt_dim;

      const float64 mag = tpc_sqrt_f32_safe(v_f32_max_b(v_f32_abs_b(dot), clamp_value));
      const float64 signed_mag = (float64)(((uint64)dot & 0x80000000u) | ((uint64)mag & 0x7fffffffu));
      const float64 gate = tpc_sigmoid_f32_safe(signed_mag);

      int vc = 0;
      int c = 0;
      if (cache_vlm) {
        #pragma clang loop unroll(disable)
        for (; c < d_full256; c += 256) {
          const bfloat128 vb0 = v_bf16_ld_tnsr_b((int5){c,       M, t, 0, 0}, kv);
          const bfloat128 vb1 = v_bf16_ld_tnsr_b((int5){c + 128, M, t, 0, 0}, kv);
          const float128 xf0 = convert_bfloat128_to_float128(x_vlm[vc],     0);
          const float128 xf1 = convert_bfloat128_to_float128(x_vlm[vc + 1], 0);
          vc += 2;
          const float128 vf0 = convert_bfloat128_to_float128(vb0, 0);
          const float128 vf1 = convert_bfloat128_to_float128(vb1, 0);
          const float64 y00 = v_f32_mac_b(vf0.v1, gate, xf0.v1, 0);
          const float64 y01 = v_f32_mac_b(vf0.v2, gate, xf0.v2, 0);
          const float64 y10 = v_f32_mac_b(vf1.v1, gate, xf1.v1, 0);
          const float64 y11 = v_f32_mac_b(vf1.v2, gate, xf1.v2, 0);
          v_bf16_st_tnsr((int5){c,       m, t, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){y00, y01}, SW_RHNE));
          v_bf16_st_tnsr((int5){c + 128, m, t, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){y10, y11}, SW_RHNE));
        }
      }
      for (; c < D; c += 128) {
        const int rem = D - c;
        bfloat128 xb, vb;
        if (rem >= 128) {
          xb = cache_vlm ? x_vlm[vc++] : v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, x);
          vb = v_bf16_ld_tnsr_b((int5){c, M, t, 0, 0}, kv);
        } else {
          const char cnt = (char)(rem - 1);
          xb = cache_vlm ? x_vlm[vc++] : v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, x, cnt, 0);
          vb = v_bf16_ld_tnsr_partial_b((int5){c, M, t, 0, 0}, kv, cnt, 0);
        }
        const float128 xf = convert_bfloat128_to_float128(xb, 0);
        const float128 vf = convert_bfloat128_to_float128(vb, 0);
        const float64 y0 = v_f32_mac_b(vf.v1, gate, xf.v1, 0);
        const float64 y1 = v_f32_mac_b(vf.v2, gate, xf.v2, 0);
        const bfloat128 ob = convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE);
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){c, m, t, 0, 0}, out, ob);
        } else {
          v_bf16_st_tnsr_partial((int5){c, m, t, 0, 0}, out, ob, (char)(rem - 1), 0);
        }
      }
    }
  }
}
