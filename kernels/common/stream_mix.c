// SPDX-License-Identifier: Apache-2.0
// General Multi-Stream Residual Mixing Primitives (0 SFU LUTs, 256B cache-line safe, pure VRF):
//   STREAM_MIX_OP == 0 : stream_mix_combine_bf16
//                        out[t, h] = bf16(sum_{m=0}^{M-1} weights[t, m] * x[t, m, h])
//   STREAM_MIX_OP == 1 : stream_mix_post_bf16
//                        out[t, i, h] = bf16(post[t, i] * y[t, h] + sum_j comb[t, j, i] * residual[t, j, h])
//                        (safe for in-place out == residual)
//   STREAM_MIX_OP == 2 : stream_mix_proj_f32
//                        RMS-normalized BF16->FP32 linear projection into 256B-aligned SRAM
//   STREAM_MIX_OP == 3 : stream_mix_sinkhorn_f32
//                        Sinkhorn doubly-stochastic projection + pre/post coefficient generation
//                        (with optional split-D SRAM reduction + RMS scaling when num_parts > 0)
#ifndef STREAM_MIX_OP
#define STREAM_MIX_OP 0
#endif

#include "norm_math.h"
#include "tpc_simd_pack.h"

#if STREAM_MIX_OP == 0

void main(tensor x, tensor weights, tensor out) {
  const int H = get_dim_size(out, 0);
  const int T = get_dim_size(out, 1);
  const int M = get_dim_size(weights, 0);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_end = s_i32_min(end[1], T);
  const int cb_beg = beg[0];
  const int cb_end = end[0];

  if (M == 4) {
    for (int t = beg[1]; t < t_end; ++t) {
      const float64 w0 = (float64)s_f32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, weights));
      const float64 w1 = (float64)s_f32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, weights));
      const float64 w2 = (float64)s_f32_ld_g(gen_addr((int5){2, t, 0, 0, 0}, weights));
      const float64 w3 = (float64)s_f32_ld_g(gen_addr((int5){3, t, 0, 0, 0}, weights));

      int cb = cb_beg;
      #pragma clang loop unroll(disable)
      for (; cb + 1 < cb_end; cb += 2) {
        const int c0 = cb << 7;
        const int c1 = c0 + 128;
        if (c1 + 128 > H) break;
        const float128 x00 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 0, t, 0, 0}, x), 0);
        const float128 x10 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 0, t, 0, 0}, x), 0);
        float64 a0 = x00.v1 * w0, a1 = x00.v2 * w0;
        float64 b0 = x10.v1 * w0, b1 = x10.v2 * w0;

        const float128 x01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 1, t, 0, 0}, x), 0);
        const float128 x11 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 1, t, 0, 0}, x), 0);
        a0 = v_f32_mac_b(x01.v1, w1, a0, 0); a1 = v_f32_mac_b(x01.v2, w1, a1, 0);
        b0 = v_f32_mac_b(x11.v1, w1, b0, 0); b1 = v_f32_mac_b(x11.v2, w1, b1, 0);

        const float128 x02 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 2, t, 0, 0}, x), 0);
        const float128 x12 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 2, t, 0, 0}, x), 0);
        a0 = v_f32_mac_b(x02.v1, w2, a0, 0); a1 = v_f32_mac_b(x02.v2, w2, a1, 0);
        b0 = v_f32_mac_b(x12.v1, w2, b0, 0); b1 = v_f32_mac_b(x12.v2, w2, b1, 0);

        const float128 x03 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 3, t, 0, 0}, x), 0);
        const float128 x13 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 3, t, 0, 0}, x), 0);
        a0 = v_f32_mac_b(x03.v1, w3, a0, 0); a1 = v_f32_mac_b(x03.v2, w3, a1, 0);
        b0 = v_f32_mac_b(x13.v1, w3, b0, 0); b1 = v_f32_mac_b(x13.v2, w3, b1, 0);

        v_bf16_st_tnsr((int5){c0, t, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE));
        v_bf16_st_tnsr((int5){c1, t, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){b0, b1}, SW_RHNE));
      }
      for (; cb < cb_end; ++cb) {
        const int c = cb << 7;
        if (c >= H) break;
        const int rem = H - c;
        const char cnt = (char)(s_i32_min(128, rem) - 1);
        const float128 x0 = convert_bfloat128_to_float128(
            rem >= 128 ? v_bf16_ld_tnsr_b((int5){c, 0, t, 0, 0}, x)
                       : v_bf16_ld_tnsr_partial_b((int5){c, 0, t, 0, 0}, x, cnt, 0), 0);
        const float128 x1 = convert_bfloat128_to_float128(
            rem >= 128 ? v_bf16_ld_tnsr_b((int5){c, 1, t, 0, 0}, x)
                       : v_bf16_ld_tnsr_partial_b((int5){c, 1, t, 0, 0}, x, cnt, 0), 0);
        const float128 x2 = convert_bfloat128_to_float128(
            rem >= 128 ? v_bf16_ld_tnsr_b((int5){c, 2, t, 0, 0}, x)
                       : v_bf16_ld_tnsr_partial_b((int5){c, 2, t, 0, 0}, x, cnt, 0), 0);
        const float128 x3 = convert_bfloat128_to_float128(
            rem >= 128 ? v_bf16_ld_tnsr_b((int5){c, 3, t, 0, 0}, x)
                       : v_bf16_ld_tnsr_partial_b((int5){c, 3, t, 0, 0}, x, cnt, 0), 0);
        float64 a0 = x0.v1 * w0, a1 = x0.v2 * w0;
        a0 = v_f32_mac_b(x1.v1, w1, a0, 0); a1 = v_f32_mac_b(x1.v2, w1, a1, 0);
        a0 = v_f32_mac_b(x2.v1, w2, a0, 0); a1 = v_f32_mac_b(x2.v2, w2, a1, 0);
        a0 = v_f32_mac_b(x3.v1, w3, a0, 0); a1 = v_f32_mac_b(x3.v2, w3, a1, 0);
        const bfloat128 ob = convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE);
        if (rem >= 128) v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, ob);
        else v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, ob, cnt, 0);
      }
    }
    return;
  }

  for (int t = beg[1]; t < t_end; ++t) {
    float w_slm[16];
    for (int m = 0; m < M; ++m) {
      w_slm[m] = s_f32_ld_g(gen_addr((int5){m, t, 0, 0, 0}, weights));
    }

    #pragma clang loop unroll(disable)
    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int c = cb << 7;
      if (c >= H) break;
      const int rem = H - c;
      float64 acc0 = 0.0f, acc1 = 0.0f;
      for (int m = 0; m < M; ++m) {
        const float64 wm = (float64)w_slm[m];
        const bfloat128 xm = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){c, m, t, 0, 0}, x)
            : v_bf16_ld_tnsr_partial_b((int5){c, m, t, 0, 0}, x, (char)(rem - 1), 0);
        const float128 xf = convert_bfloat128_to_float128(xm, 0);
        acc0 = v_f32_mac_b(xf.v1, wm, acc0, 0);
        acc1 = v_f32_mac_b(xf.v2, wm, acc1, 0);
      }
      const bfloat128 ob = convert_float128_to_bfloat128((float128){acc0, acc1}, SW_RHNE);
      if (rem >= 128) {
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, ob);
      } else {
        v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, ob, (char)(rem - 1), 0);
      }
    }
  }
}

#elif STREAM_MIX_OP == 1

void main(tensor y, tensor residual, tensor post_w, tensor comb, tensor out) {
  const int H = get_dim_size(y, 0);
  const int T = get_dim_size(y, 1);
  const int M = get_dim_size(post_w, 0);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_end = s_i32_min(end[1], T);
  const int cb_beg = beg[0];
  const int cb_end = end[0];

  if (M == 4) {
    for (int t = beg[1]; t < t_end; ++t) {
      // Keep all 20 scalar weights strictly in SRF/SLM (passing scalar float directly to v_f32_mac_b
      // uses the hardware SRF broadcast port with ZERO VRF register pressure!).
      const float p0 = s_f32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, post_w));
      const float p1 = s_f32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, post_w));
      const float p2 = s_f32_ld_g(gen_addr((int5){2, t, 0, 0, 0}, post_w));
      const float p3 = s_f32_ld_g(gen_addr((int5){3, t, 0, 0, 0}, post_w));
      // comb FCD-first {M_out, M_in, T}: coord (i_out, j_in, t).
      const float c00 = s_f32_ld_g(gen_addr((int5){0, 0, t, 0, 0}, comb));
      const float c10 = s_f32_ld_g(gen_addr((int5){0, 1, t, 0, 0}, comb));
      const float c20 = s_f32_ld_g(gen_addr((int5){0, 2, t, 0, 0}, comb));
      const float c30 = s_f32_ld_g(gen_addr((int5){0, 3, t, 0, 0}, comb));
      const float c01 = s_f32_ld_g(gen_addr((int5){1, 0, t, 0, 0}, comb));
      const float c11 = s_f32_ld_g(gen_addr((int5){1, 1, t, 0, 0}, comb));
      const float c21 = s_f32_ld_g(gen_addr((int5){1, 2, t, 0, 0}, comb));
      const float c31 = s_f32_ld_g(gen_addr((int5){1, 3, t, 0, 0}, comb));
      const float c02 = s_f32_ld_g(gen_addr((int5){2, 0, t, 0, 0}, comb));
      const float c12 = s_f32_ld_g(gen_addr((int5){2, 1, t, 0, 0}, comb));
      const float c22 = s_f32_ld_g(gen_addr((int5){2, 2, t, 0, 0}, comb));
      const float c32 = s_f32_ld_g(gen_addr((int5){2, 3, t, 0, 0}, comb));
      const float c03 = s_f32_ld_g(gen_addr((int5){3, 0, t, 0, 0}, comb));
      const float c13 = s_f32_ld_g(gen_addr((int5){3, 1, t, 0, 0}, comb));
      const float c23 = s_f32_ld_g(gen_addr((int5){3, 2, t, 0, 0}, comb));
      const float c33 = s_f32_ld_g(gen_addr((int5){3, 3, t, 0, 0}, comb));

      const int cb_full_end = s_i32_min(cb_end, H >> 7);
      int cb = cb_beg;
      #pragma clang loop unroll(disable)
      for (; cb < cb_full_end; ++cb) {
        const int c = cb << 7;
        // Full 128-BF16 branchless fast path (zero partial-load if-conversion, zero SW_LINEAR shuffles!).
        const float128 yf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, y), 0);
        const float128 r0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, t, 0, 0}, residual), 0);
        const float128 r1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 1, t, 0, 0}, residual), 0);
        const float128 r2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 2, t, 0, 0}, residual), 0);
        const float128 r3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 3, t, 0, 0}, residual), 0);

        {
          float64 a0 = yf.v1 * p0, a1 = yf.v2 * p0;
          a0 = v_f32_mac_b(r0.v1, c00, a0, 0); a1 = v_f32_mac_b(r0.v2, c00, a1, 0);
          a0 = v_f32_mac_b(r1.v1, c10, a0, 0); a1 = v_f32_mac_b(r1.v2, c10, a1, 0);
          a0 = v_f32_mac_b(r2.v1, c20, a0, 0); a1 = v_f32_mac_b(r2.v2, c20, a1, 0);
          a0 = v_f32_mac_b(r3.v1, c30, a0, 0); a1 = v_f32_mac_b(r3.v2, c30, a1, 0);
          v_bf16_st_tnsr((int5){c, 0, t, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE));
        }
        {
          float64 a0 = yf.v1 * p1, a1 = yf.v2 * p1;
          a0 = v_f32_mac_b(r0.v1, c01, a0, 0); a1 = v_f32_mac_b(r0.v2, c01, a1, 0);
          a0 = v_f32_mac_b(r1.v1, c11, a0, 0); a1 = v_f32_mac_b(r1.v2, c11, a1, 0);
          a0 = v_f32_mac_b(r2.v1, c21, a0, 0); a1 = v_f32_mac_b(r2.v2, c21, a1, 0);
          a0 = v_f32_mac_b(r3.v1, c31, a0, 0); a1 = v_f32_mac_b(r3.v2, c31, a1, 0);
          v_bf16_st_tnsr((int5){c, 1, t, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE));
        }
        {
          float64 a0 = yf.v1 * p2, a1 = yf.v2 * p2;
          a0 = v_f32_mac_b(r0.v1, c02, a0, 0); a1 = v_f32_mac_b(r0.v2, c02, a1, 0);
          a0 = v_f32_mac_b(r1.v1, c12, a0, 0); a1 = v_f32_mac_b(r1.v2, c12, a1, 0);
          a0 = v_f32_mac_b(r2.v1, c22, a0, 0); a1 = v_f32_mac_b(r2.v2, c22, a1, 0);
          a0 = v_f32_mac_b(r3.v1, c32, a0, 0); a1 = v_f32_mac_b(r3.v2, c32, a1, 0);
          v_bf16_st_tnsr((int5){c, 2, t, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE));
        }
        {
          float64 a0 = yf.v1 * p3, a1 = yf.v2 * p3;
          a0 = v_f32_mac_b(r0.v1, c03, a0, 0); a1 = v_f32_mac_b(r0.v2, c03, a1, 0);
          a0 = v_f32_mac_b(r1.v1, c13, a0, 0); a1 = v_f32_mac_b(r1.v2, c13, a1, 0);
          a0 = v_f32_mac_b(r2.v1, c23, a0, 0); a1 = v_f32_mac_b(r2.v2, c23, a1, 0);
          a0 = v_f32_mac_b(r3.v1, c33, a0, 0); a1 = v_f32_mac_b(r3.v2, c33, a1, 0);
          v_bf16_st_tnsr((int5){c, 3, t, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE));
        }
      }
      if (cb < cb_end) {
        const int c = cb << 7;
        const int rem = H - c;
        if (rem > 0) {
          const char cnt = (char)(rem - 1);
          const float128 yf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c, t, 0, 0, 0}, y, cnt, 0), 0);
          const float128 r0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c, 0, t, 0, 0}, residual, cnt, 0), 0);
          const float128 r1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c, 1, t, 0, 0}, residual, cnt, 0), 0);
          const float128 r2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c, 2, t, 0, 0}, residual, cnt, 0), 0);
          const float128 r3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){c, 3, t, 0, 0}, residual, cnt, 0), 0);
          {
            float64 a0 = yf.v1 * p0, a1 = yf.v2 * p0;
            a0 = v_f32_mac_b(r0.v1, c00, a0, 0); a1 = v_f32_mac_b(r0.v2, c00, a1, 0);
            a0 = v_f32_mac_b(r1.v1, c10, a0, 0); a1 = v_f32_mac_b(r1.v2, c10, a1, 0);
            a0 = v_f32_mac_b(r2.v1, c20, a0, 0); a1 = v_f32_mac_b(r2.v2, c20, a1, 0);
            a0 = v_f32_mac_b(r3.v1, c30, a0, 0); a1 = v_f32_mac_b(r3.v2, c30, a1, 0);
            v_bf16_st_tnsr_partial((int5){c, 0, t, 0, 0}, out,
                                   convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), cnt, 0);
          }
          {
            float64 a0 = yf.v1 * p1, a1 = yf.v2 * p1;
            a0 = v_f32_mac_b(r0.v1, c01, a0, 0); a1 = v_f32_mac_b(r0.v2, c01, a1, 0);
            a0 = v_f32_mac_b(r1.v1, c11, a0, 0); a1 = v_f32_mac_b(r1.v2, c11, a1, 0);
            a0 = v_f32_mac_b(r2.v1, c21, a0, 0); a1 = v_f32_mac_b(r2.v2, c21, a1, 0);
            a0 = v_f32_mac_b(r3.v1, c31, a0, 0); a1 = v_f32_mac_b(r3.v2, c31, a1, 0);
            v_bf16_st_tnsr_partial((int5){c, 1, t, 0, 0}, out,
                                   convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), cnt, 0);
          }
          {
            float64 a0 = yf.v1 * p2, a1 = yf.v2 * p2;
            a0 = v_f32_mac_b(r0.v1, c02, a0, 0); a1 = v_f32_mac_b(r0.v2, c02, a1, 0);
            a0 = v_f32_mac_b(r1.v1, c12, a0, 0); a1 = v_f32_mac_b(r1.v2, c12, a1, 0);
            a0 = v_f32_mac_b(r2.v1, c22, a0, 0); a1 = v_f32_mac_b(r2.v2, c22, a1, 0);
            a0 = v_f32_mac_b(r3.v1, c32, a0, 0); a1 = v_f32_mac_b(r3.v2, c32, a1, 0);
            v_bf16_st_tnsr_partial((int5){c, 2, t, 0, 0}, out,
                                   convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), cnt, 0);
          }
          {
            float64 a0 = yf.v1 * p3, a1 = yf.v2 * p3;
            a0 = v_f32_mac_b(r0.v1, c03, a0, 0); a1 = v_f32_mac_b(r0.v2, c03, a1, 0);
            a0 = v_f32_mac_b(r1.v1, c13, a0, 0); a1 = v_f32_mac_b(r1.v2, c13, a1, 0);
            a0 = v_f32_mac_b(r2.v1, c23, a0, 0); a1 = v_f32_mac_b(r2.v2, c23, a1, 0);
            a0 = v_f32_mac_b(r3.v1, c33, a0, 0); a1 = v_f32_mac_b(r3.v2, c33, a1, 0);
            v_bf16_st_tnsr_partial((int5){c, 3, t, 0, 0}, out,
                                   convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), cnt, 0);
          }
        }
      }
    }
    return;
  }

  float p_slm[16];
  float c_slm[16][16];
  float128 r_vlm[16];

  for (int t = beg[1]; t < t_end; ++t) {
    for (int i = 0; i < M; ++i) {
      p_slm[i] = s_f32_ld_g(gen_addr((int5){i, t, 0, 0, 0}, post_w));
      for (int j = 0; j < M; ++j) {
        // comb row-major [T, M_in, M_out] -> TPC FCD-first {M_out, M_in, T}: coord (i_out, j_in, t).
        c_slm[j][i] = s_f32_ld_g(gen_addr((int5){i, j, t, 0, 0}, comb));
      }
    }

    #pragma clang loop unroll(disable)
    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int c = cb << 7;
      if (c >= H) break;
      const int rem = H - c;
      const char cnt = (char)(s_i32_min(128, rem) - 1);

      const bfloat128 yb = (rem >= 128)
          ? v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, y)
          : v_bf16_ld_tnsr_partial_b((int5){c, t, 0, 0, 0}, y, cnt, 0);
      const float128 yf = convert_bfloat128_to_float128(yb, 0);

      // Load all M residual streams before writing any output stream -> safe for in-place out == residual!
      for (int j = 0; j < M; ++j) {
        const bfloat128 rb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){c, j, t, 0, 0}, residual)
            : v_bf16_ld_tnsr_partial_b((int5){c, j, t, 0, 0}, residual, cnt, 0);
        r_vlm[j] = convert_bfloat128_to_float128(rb, 0);
      }

      for (int i = 0; i < M; ++i) {
        const float64 pi = (float64)p_slm[i];
        float64 a0 = yf.v1 * pi;
        float64 a1 = yf.v2 * pi;
        for (int j = 0; j < M; ++j) {
          const float64 cij = (float64)c_slm[j][i];
          a0 = v_f32_mac_b(r_vlm[j].v1, cij, a0, 0);
          a1 = v_f32_mac_b(r_vlm[j].v2, cij, a1, 0);
        }
        const bfloat128 ob = convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE);
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){c, i, t, 0, 0}, out, ob);
        } else {
          v_bf16_st_tnsr_partial((int5){c, i, t, 0, 0}, out, ob, cnt, 0);
        }
      }
    }
  }
}

#elif STREAM_MIX_OP == 2

// Helper: insert broadcast scalar vector `val` at slot `idx` (0..127) across {ov0, ov1}.
#define SET_SLOT_128(ov0, ov1, lid, idx, val)                                 \
  do {                                                                        \
    if ((idx) < 64) {                                                         \
      (ov0) = v_f32_sel_eq_u32_b((lid), (unsigned)(idx), (val), (ov0));       \
    } else {                                                                  \
      (ov1) = v_f32_sel_eq_u32_b((lid), (unsigned)((idx) - 64), (val), (ov1));\
    }                                                                         \
  } while (0)

// Step 1 of stream_mix_stats (supports C = (2+M)*M <= 120, i.e. M <= 10):
//   x_bf16  : {D, T} BF16
//   fn_f32  : {D, C} FP32
//   partials: {sram_stride, T, num_parts} FP32 (sram_stride = align_up(C + 1, 64), slot C = sum_sq)
void main(tensor x_bf16, tensor fn_f32, tensor partials,
          int D, int T, int C, int d_chunk, int split_d) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const int need_hi = (C >= 64);

  if (split_d == 2) {
    // Fast single-pass 4x-unrolled BF16-MAC sum_sq for MME-backed prefill (runs concurrently with MME).
    const int t_end = s_i32_min(end[0], T);
    for (int t = beg[0]; t < t_end; ++t) {
      float128 s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
      int d = 0;
      #pragma clang loop unroll(disable)
      for (; d + 512 <= D; d += 512) {
        const bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){d,       t, 0, 0, 0}, x_bf16);
        const bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, x_bf16);
        const bfloat128 xb2 = v_bf16_ld_tnsr_b((int5){d + 256, t, 0, 0, 0}, x_bf16);
        const bfloat128 xb3 = v_bf16_ld_tnsr_b((int5){d + 384, t, 0, 0, 0}, x_bf16);
        s0 = v_bf16_mac_acc32_b(xb0, xb0, s0);
        s1 = v_bf16_mac_acc32_b(xb1, xb1, s1);
        s2 = v_bf16_mac_acc32_b(xb2, xb2, s2);
        s3 = v_bf16_mac_acc32_b(xb3, xb3, s3);
      }
      for (; d < D; d += 128) {
        const int rem = D - d;
        const bfloat128 xb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
            : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
        s0 = v_bf16_mac_acc32_b(xb, xb, s0);
      }
      const float128 stot = {(s0.v1 + s1.v1) + (s2.v1 + s3.v1),
                             (s0.v2 + s1.v2) + (s2.v2 + s3.v2)};
      const float64 ssq = norm_sum_squares(stot);
      v_f32_st_tnsr((int5){0, t, 0, 0, 0}, partials, ssq);
    }
    return;
  }

  if (split_d != 0) {
    const int p = beg[0];
    const int d_beg = p * d_chunk;
    const int d_end = s_i32_min(D, d_beg + d_chunk);
    const int d_len = d_end - d_beg;
    if (d_len <= 0) {
      for (int t = 0; t < T; ++t) {
        v_f32_st_tnsr((int5){0, t, p, 0, 0}, partials, (float64)0.0f);
        if (need_hi) v_f32_st_tnsr((int5){64, t, p, 0, 0}, partials, (float64)0.0f);
      }
      return;
    }

    // Weight-stationary split-D projection: cache up to 8 tokens of linear FP32 x slices
    // in 48 KiB VLM (0 SFUs -> 64 KiB VLM), read FP32 fn_f32 ONCE across all tokens in the
    // micro-batch with ZERO branches inside the hot `d` loop, ZERO RAW stalls, and packed
    // 4-way / 8-way horizontal reductions!
    TPC_PACK_INIT_MASKS(m4, m2, m1);
    float128 x_vlm[96];
    const int n_tiles = (d_len + 127) >> 7;
    const int max_tb = (n_tiles <= 96) ? s_i32_min(8, 96 / n_tiles) : 0;

    if (max_tb >= 1 && !need_hi) {
      for (int t0 = 0; t0 < T; t0 += max_tb) {
        const int cm = s_i32_min(max_tb, T - t0);

        // Pass A: single-pass sum_sq + linear FP32 VLM cache for all `cm` tokens.
        float64 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float64 o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        for (int j = 0; j < cm; ++j) {
          float128 ssq_acc = {0.0f, 0.0f};
          const int base = j * n_tiles;
          int vc = 0;
          #pragma clang loop unroll(disable)
          for (int d = d_beg; d < d_end; d += 128) {
            const int rem = d_end - d;
            const bfloat128 xb = (rem >= 128)
                ? v_bf16_ld_tnsr_b((int5){d, t0 + j, 0, 0, 0}, x_bf16)
                : v_bf16_ld_tnsr_partial_b((int5){d, t0 + j, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
            ssq_acc = v_bf16_mac_acc32_b(xb, xb, ssq_acc);
            x_vlm[base + vc++] = convert_bfloat128_to_float128(xb, SW_LINEAR);
          }
          const float64 ssq = norm_sum_squares(ssq_acc);
          if (j == 0) o0 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o0);
          else if (j == 1) o1 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o1);
          else if (j == 2) o2 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o2);
          else if (j == 3) o3 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o3);
          else if (j == 4) o4 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o4);
          else if (j == 5) o5 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o5);
          else if (j == 6) o6 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o6);
          else o7 = v_f32_sel_eq_u32_b(lid, (unsigned)C, ssq, o7);
        }

        // Pass B: branchless weight-stationary streaming of fn_f32 ONCE across `cm` tokens.
        // Keep hot paths compact (< 32 KiB combined I-cache with k_sink); tail D % 128 != 0
        // and odd-C tails use tiny non-unrolled loops so they never bloat .text.
        const int d_full_end = d_beg + ((d_len >> 7) << 7);
        const int has_d_tail = (d_full_end < d_end);
        const int tail_rem = d_end - d_full_end;
        const char tail_r0 = has_d_tail ? (char)(s_i32_min(64, tail_rem) - 1) : (char)0;
        const int tail_rem1 = has_d_tail ? s_i32_max(0, tail_rem - 64) : 0;

        if (cm == 1) {
          int c = 0;
          for (; c + 4 <= C; c += 4) {
            float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float64 b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            int vc = 0;
            #pragma clang loop unroll(disable)
            for (int d = d_beg; d < d_full_end; d += 128) {
              const float128 xf = x_vlm[vc++];
              a0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 0, 0, 0, 0}, fn_f32), a0, 0);
              b0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 0, 0, 0, 0}, fn_f32), b0, 0);
              a1 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 1, 0, 0, 0}, fn_f32), a1, 0);
              b1 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 1, 0, 0, 0}, fn_f32), b1, 0);
              a2 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 2, 0, 0, 0}, fn_f32), a2, 0);
              b2 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 2, 0, 0, 0}, fn_f32), b2, 0);
              a3 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 3, 0, 0, 0}, fn_f32), a3, 0);
              b3 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 3, 0, 0, 0}, fn_f32), b3, 0);
            }
            if (has_d_tail) {
              const float128 xf = x_vlm[vc];
              a0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d_full_end, c + 0, 0, 0, 0}, fn_f32, tail_r0, 0), a0, 0);
              a1 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d_full_end, c + 1, 0, 0, 0}, fn_f32, tail_r0, 0), a1, 0);
              a2 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d_full_end, c + 2, 0, 0, 0}, fn_f32, tail_r0, 0), a2, 0);
              a3 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d_full_end, c + 3, 0, 0, 0}, fn_f32, tail_r0, 0), a3, 0);
              if (tail_rem1 > 0) {
                const char r1c = (char)(tail_rem1 - 1);
                b0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c + 0, 0, 0, 0}, fn_f32, r1c, 0), b0, 0);
                b1 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c + 1, 0, 0, 0}, fn_f32, r1c, 0), b1, 0);
                b2 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c + 2, 0, 0, 0}, fn_f32, r1c, 0), b2, 0);
                b3 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c + 3, 0, 0, 0}, fn_f32, r1c, 0), b3, 0);
              }
            }
            float64 rp = tpc_pack4_reduce_add_f32(a0 + b0, a1 + b1, a2 + b2, a3 + b3, m4, m2, m1);
            float64 r0, r1, r2, r3;
            TPC_UNPACK_DG4_F32(rp, r0, r1, r2, r3);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 0), r0, o0);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 1), r1, o0);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 2), r2, o0);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 3), r3, o0);
          }
          #pragma clang loop unroll(disable)
          for (; c < C; ++c) {
            float64 a0 = 0.0f;
            int vc = 0;
            #pragma clang loop unroll(disable)
            for (int d = d_beg; d < d_end; d += 128) {
              const int rem = d_end - d;
              const float128 xf = x_vlm[vc++];
              const float64 wl = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d, c, 0, 0, 0}, fn_f32)
                  : v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(s_i32_min(64, rem) - 1), 0);
              a0 = v_f32_mac_b(xf.v1, wl, a0, 0);
              if (rem > 64) {
                const float64 wh = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32)
                    : v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(rem - 65), 0);
                a0 = v_f32_mac_b(xf.v2, wh, a0, 0);
              }
            }
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)c, v_f32_reduce_nolut_add(a0), o0);
          }
        } else if (cm <= 4) {
          // Branchless 2-channel x 4-token (8 independent FMAs, 0 RAW stalls, 0 VLM spills!)
          const int x1_off = n_tiles;
          const int x2_off = (cm > 2) ? (2 * n_tiles) : 0;
          const int x3_off = (cm > 3) ? (3 * n_tiles) : 0;
          int c = 0;
          for (; c + 2 <= C; c += 2) {
            float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float64 b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            int vc = 0;
            #pragma clang loop unroll(disable)
            for (int d = d_beg; d < d_full_end; d += 128) {
              const float64 w0_lo = v_f32_ld_tnsr_b((int5){d,      c + 0, 0, 0, 0}, fn_f32);
              const float64 w0_hi = v_f32_ld_tnsr_b((int5){d + 64, c + 0, 0, 0, 0}, fn_f32);
              const float64 w1_lo = v_f32_ld_tnsr_b((int5){d,      c + 1, 0, 0, 0}, fn_f32);
              const float64 w1_hi = v_f32_ld_tnsr_b((int5){d + 64, c + 1, 0, 0, 0}, fn_f32);
              const float128 xf0 = x_vlm[vc];
              const float128 xf1 = x_vlm[x1_off + vc];
              const float128 xf2 = x_vlm[x2_off + vc];
              const float128 xf3 = x_vlm[x3_off + vc];
              ++vc;
              a0 = v_f32_mac_b(xf0.v1, w0_lo, a0, 0); b0 = v_f32_mac_b(xf0.v1, w1_lo, b0, 0);
              a1 = v_f32_mac_b(xf1.v1, w0_lo, a1, 0); b1 = v_f32_mac_b(xf1.v1, w1_lo, b1, 0);
              a2 = v_f32_mac_b(xf2.v1, w0_lo, a2, 0); b2 = v_f32_mac_b(xf2.v1, w1_lo, b2, 0);
              a3 = v_f32_mac_b(xf3.v1, w0_lo, a3, 0); b3 = v_f32_mac_b(xf3.v1, w1_lo, b3, 0);
              a0 = v_f32_mac_b(xf0.v2, w0_hi, a0, 0); b0 = v_f32_mac_b(xf0.v2, w1_hi, b0, 0);
              a1 = v_f32_mac_b(xf1.v2, w0_hi, a1, 0); b1 = v_f32_mac_b(xf1.v2, w1_hi, b1, 0);
              a2 = v_f32_mac_b(xf2.v2, w0_hi, a2, 0); b2 = v_f32_mac_b(xf2.v2, w1_hi, b2, 0);
              a3 = v_f32_mac_b(xf3.v2, w0_hi, a3, 0); b3 = v_f32_mac_b(xf3.v2, w1_hi, b3, 0);
            }
            if (has_d_tail) {
              const float64 w0_lo = v_f32_ld_tnsr_partial_b((int5){d_full_end, c + 0, 0, 0, 0}, fn_f32, tail_r0, 0);
              const float64 w1_lo = v_f32_ld_tnsr_partial_b((int5){d_full_end, c + 1, 0, 0, 0}, fn_f32, tail_r0, 0);
              const float64 w0_hi = (tail_rem1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c + 0, 0, 0, 0}, fn_f32, (char)(tail_rem1 - 1), 0) : (float64)0.0f;
              const float64 w1_hi = (tail_rem1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c + 1, 0, 0, 0}, fn_f32, (char)(tail_rem1 - 1), 0) : (float64)0.0f;
              const float128 xf0 = x_vlm[vc], xf1 = x_vlm[x1_off + vc];
              const float128 xf2 = x_vlm[x2_off + vc], xf3 = x_vlm[x3_off + vc];
              a0 = v_f32_mac_b(xf0.v1, w0_lo, a0, 0); b0 = v_f32_mac_b(xf0.v1, w1_lo, b0, 0);
              a1 = v_f32_mac_b(xf1.v1, w0_lo, a1, 0); b1 = v_f32_mac_b(xf1.v1, w1_lo, b1, 0);
              a2 = v_f32_mac_b(xf2.v1, w0_lo, a2, 0); b2 = v_f32_mac_b(xf2.v1, w1_lo, b2, 0);
              a3 = v_f32_mac_b(xf3.v1, w0_lo, a3, 0); b3 = v_f32_mac_b(xf3.v1, w1_lo, b3, 0);
              a0 = v_f32_mac_b(xf0.v2, w0_hi, a0, 0); b0 = v_f32_mac_b(xf0.v2, w1_hi, b0, 0);
              a1 = v_f32_mac_b(xf1.v2, w0_hi, a1, 0); b1 = v_f32_mac_b(xf1.v2, w1_hi, b1, 0);
              a2 = v_f32_mac_b(xf2.v2, w0_hi, a2, 0); b2 = v_f32_mac_b(xf2.v2, w1_hi, b2, 0);
              a3 = v_f32_mac_b(xf3.v2, w0_hi, a3, 0); b3 = v_f32_mac_b(xf3.v2, w1_hi, b3, 0);
            }
            float64 pa = tpc_pack4_reduce_add_f32(a0, a1, a2, a3, m4, m2, m1);
            float64 pb = tpc_pack4_reduce_add_f32(b0, b1, b2, b3, m4, m2, m1);
            float64 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
            TPC_UNPACK_DG4_F32(pa, ra0, ra1, ra2, ra3);
            TPC_UNPACK_DG4_F32(pb, rb0, rb1, rb2, rb3);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 0), ra0, o0);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 1), rb0, o0);
            o1 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 0), ra1, o1);
            o1 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 1), rb1, o1);
            o2 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 0), ra2, o2);
            o2 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 1), rb2, o2);
            o3 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 0), ra3, o3);
            o3 = v_f32_sel_eq_u32_b(lid, (unsigned)(c + 1), rb3, o3);
          }
          if (c < C) {
            float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            int vc = 0;
            #pragma clang loop unroll(disable)
            for (int d = d_beg; d < d_end; d += 128) {
              const int rem = d_end - d;
              const float64 w_lo = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d, c, 0, 0, 0}, fn_f32)
                  : v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(s_i32_min(64, rem) - 1), 0);
              const float64 w_hi = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32)
                  : ((rem > 64) ? v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(rem - 65), 0) : (float64)0.0f);
              const float128 xf0 = x_vlm[vc], xf1 = x_vlm[x1_off + vc];
              const float128 xf2 = x_vlm[x2_off + vc], xf3 = x_vlm[x3_off + vc];
              ++vc;
              a0 = v_f32_mac_b(xf0.v1, w_lo, a0, 0); a1 = v_f32_mac_b(xf1.v1, w_lo, a1, 0);
              a2 = v_f32_mac_b(xf2.v1, w_lo, a2, 0); a3 = v_f32_mac_b(xf3.v1, w_lo, a3, 0);
              a0 = v_f32_mac_b(xf0.v2, w_hi, a0, 0); a1 = v_f32_mac_b(xf1.v2, w_hi, a1, 0);
              a2 = v_f32_mac_b(xf2.v2, w_hi, a2, 0); a3 = v_f32_mac_b(xf3.v2, w_hi, a3, 0);
            }
            float64 pa = tpc_pack4_reduce_add_f32(a0, a1, a2, a3, m4, m2, m1);
            float64 ra0, ra1, ra2, ra3;
            TPC_UNPACK_DG4_F32(pa, ra0, ra1, ra2, ra3);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)c, ra0, o0);
            o1 = v_f32_sel_eq_u32_b(lid, (unsigned)c, ra1, o1);
            o2 = v_f32_sel_eq_u32_b(lid, (unsigned)c, ra2, o2);
            o3 = v_f32_sel_eq_u32_b(lid, (unsigned)c, ra3, o3);
          }
        } else {
          // Branchless 1-channel x 8-token (`5 <= cm <= 8`):
          // 1x HBM read of fn_f32, 8 independent FMAs (0 RAW stalls), 1x tpc_pack8 per channel!
          const int x1_off = 1 * n_tiles, x2_off = 2 * n_tiles, x3_off = 3 * n_tiles;
          const int x4_off = 4 * n_tiles;
          const int x5_off = (cm > 5) ? (5 * n_tiles) : 0;
          const int x6_off = (cm > 6) ? (6 * n_tiles) : 0;
          const int x7_off = (cm > 7) ? (7 * n_tiles) : 0;
          for (int c = 0; c < C; ++c) {
            float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float64 a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            int vc = 0;
            #pragma clang loop unroll(disable)
            for (int d = d_beg; d < d_full_end; d += 128) {
              const float64 w_lo = v_f32_ld_tnsr_b((int5){d,      c, 0, 0, 0}, fn_f32);
              const float64 w_hi = v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32);
              const float128 xf0 = x_vlm[vc];
              const float128 xf1 = x_vlm[x1_off + vc];
              const float128 xf2 = x_vlm[x2_off + vc];
              const float128 xf3 = x_vlm[x3_off + vc];
              a0 = v_f32_mac_b(xf0.v1, w_lo, a0, 0); a1 = v_f32_mac_b(xf1.v1, w_lo, a1, 0);
              a2 = v_f32_mac_b(xf2.v1, w_lo, a2, 0); a3 = v_f32_mac_b(xf3.v1, w_lo, a3, 0);
              a0 = v_f32_mac_b(xf0.v2, w_hi, a0, 0); a1 = v_f32_mac_b(xf1.v2, w_hi, a1, 0);
              a2 = v_f32_mac_b(xf2.v2, w_hi, a2, 0); a3 = v_f32_mac_b(xf3.v2, w_hi, a3, 0);
              const float128 xf4 = x_vlm[x4_off + vc];
              const float128 xf5 = x_vlm[x5_off + vc];
              const float128 xf6 = x_vlm[x6_off + vc];
              const float128 xf7 = x_vlm[x7_off + vc];
              ++vc;
              a4 = v_f32_mac_b(xf4.v1, w_lo, a4, 0); a5 = v_f32_mac_b(xf5.v1, w_lo, a5, 0);
              a6 = v_f32_mac_b(xf6.v1, w_lo, a6, 0); a7 = v_f32_mac_b(xf7.v1, w_lo, a7, 0);
              a4 = v_f32_mac_b(xf4.v2, w_hi, a4, 0); a5 = v_f32_mac_b(xf5.v2, w_hi, a5, 0);
              a6 = v_f32_mac_b(xf6.v2, w_hi, a6, 0); a7 = v_f32_mac_b(xf7.v2, w_hi, a7, 0);
            }
            if (has_d_tail) {
              const float64 w_lo = v_f32_ld_tnsr_partial_b((int5){d_full_end, c, 0, 0, 0}, fn_f32, tail_r0, 0);
              const float64 w_hi = (tail_rem1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d_full_end + 64, c, 0, 0, 0}, fn_f32, (char)(tail_rem1 - 1), 0) : (float64)0.0f;
              const float128 xf0 = x_vlm[vc], xf1 = x_vlm[x1_off + vc];
              const float128 xf2 = x_vlm[x2_off + vc], xf3 = x_vlm[x3_off + vc];
              a0 = v_f32_mac_b(xf0.v1, w_lo, a0, 0); a1 = v_f32_mac_b(xf1.v1, w_lo, a1, 0);
              a2 = v_f32_mac_b(xf2.v1, w_lo, a2, 0); a3 = v_f32_mac_b(xf3.v1, w_lo, a3, 0);
              a0 = v_f32_mac_b(xf0.v2, w_hi, a0, 0); a1 = v_f32_mac_b(xf1.v2, w_hi, a1, 0);
              a2 = v_f32_mac_b(xf2.v2, w_hi, a2, 0); a3 = v_f32_mac_b(xf3.v2, w_hi, a3, 0);
              const float128 xf4 = x_vlm[x4_off + vc], xf5 = x_vlm[x5_off + vc];
              const float128 xf6 = x_vlm[x6_off + vc], xf7 = x_vlm[x7_off + vc];
              a4 = v_f32_mac_b(xf4.v1, w_lo, a4, 0); a5 = v_f32_mac_b(xf5.v1, w_lo, a5, 0);
              a6 = v_f32_mac_b(xf6.v1, w_lo, a6, 0); a7 = v_f32_mac_b(xf7.v1, w_lo, a7, 0);
              a4 = v_f32_mac_b(xf4.v2, w_hi, a4, 0); a5 = v_f32_mac_b(xf5.v2, w_hi, a5, 0);
              a6 = v_f32_mac_b(xf6.v2, w_hi, a6, 0); a7 = v_f32_mac_b(xf7.v2, w_hi, a7, 0);
            }
            const float64 p8 = tpc_pack8_reduce_add_f32(a0, a1, a2, a3, a4, a5, a6, a7, m4, m2, m1);
            const float64 p_lo = v_f32_mov_group_b(p8, 0xffffffff,
                SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, p8);
            const float64 p_hi = v_f32_mov_group_b(p8, 0xffffffff,
                SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, p8);
            float64 r0, r1, r2, r3, r4, r5, r6, r7;
            TPC_UNPACK_DG4_F32(p_lo, r0, r1, r2, r3);
            TPC_UNPACK_DG4_F32(p_hi, r4, r5, r6, r7);
            o0 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r0, o0);
            o1 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r1, o1);
            o2 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r2, o2);
            o3 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r3, o3);
            o4 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r4, o4);
            o5 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r5, o5);
            o6 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r6, o6);
            o7 = v_f32_sel_eq_u32_b(lid, (unsigned)c, r7, o7);
          }
        }

        v_f32_st_tnsr((int5){0, t0 + 0, p, 0, 0}, partials, o0);
        if (cm > 1) v_f32_st_tnsr((int5){0, t0 + 1, p, 0, 0}, partials, o1);
        if (cm > 2) v_f32_st_tnsr((int5){0, t0 + 2, p, 0, 0}, partials, o2);
        if (cm > 3) v_f32_st_tnsr((int5){0, t0 + 3, p, 0, 0}, partials, o3);
        if (cm > 4) v_f32_st_tnsr((int5){0, t0 + 4, p, 0, 0}, partials, o4);
        if (cm > 5) v_f32_st_tnsr((int5){0, t0 + 5, p, 0, 0}, partials, o5);
        if (cm > 6) v_f32_st_tnsr((int5){0, t0 + 6, p, 0, 0}, partials, o6);
        if (cm > 7) v_f32_st_tnsr((int5){0, t0 + 7, p, 0, 0}, partials, o7);
      }
      return;
    }

    // Compact cold fallback for C >= 64 (M >= 8) or extreme D > 294,912.
    #pragma clang loop unroll(disable)
    for (int t = 0; t < T; ++t) {
      float64 ov0 = 0.0f, ov1 = 0.0f;
      float128 ssq_acc = {0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (int d = d_beg; d < d_end; d += 128) {
        const int rem = d_end - d;
        const bfloat128 xb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
            : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
        ssq_acc = v_bf16_mac_acc32_b(xb, xb, ssq_acc);
      }
      SET_SLOT_128(ov0, ov1, lid, C, norm_sum_squares(ssq_acc));
      #pragma clang loop unroll(disable)
      for (int c = 0; c < C; ++c) {
        float64 a0 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int d = d_beg; d < d_end; d += 128) {
          const int rem = d_end - d;
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          const float64 wl = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d, c, 0, 0, 0}, fn_f32)
              : v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(s_i32_min(64, rem) - 1), 0);
          a0 = v_f32_mac_b(xf.v1, wl, a0, 0);
          if (rem > 64) {
            const float64 wh = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32)
                : v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(rem - 65), 0);
            a0 = v_f32_mac_b(xf.v2, wh, a0, 0);
          }
        }
        SET_SLOT_128(ov0, ov1, lid, c, v_f32_reduce_nolut_add(a0));
      }
      v_f32_st_tnsr((int5){0, t, p, 0, 0}, partials, ov0);
      if (need_hi) v_f32_st_tnsr((int5){64, t, p, 0, 0}, partials, ov1);
    }
    return;
  }

  // Compact cold fallback for split_d == 0 (only when T > 16 and SRAM is too tight for MME).
  const int t_end = s_i32_min(end[0], T);
  #pragma clang loop unroll(disable)
  for (int t = beg[0]; t < t_end; ++t) {
    float64 ov0 = 0.0f, ov1 = 0.0f;
    float128 ssq_acc = {0.0f, 0.0f};
    #pragma clang loop unroll(disable)
    for (int d = 0; d < D; d += 128) {
      const int rem = D - d;
      const bfloat128 xb = (rem >= 128)
          ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
          : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
      ssq_acc = v_bf16_mac_acc32_b(xb, xb, ssq_acc);
    }
    SET_SLOT_128(ov0, ov1, lid, C, norm_sum_squares(ssq_acc));
    #pragma clang loop unroll(disable)
    for (int c = 0; c < C; ++c) {
      float64 a0 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int d = 0; d < D; d += 128) {
        const int rem = D - d;
        const bfloat128 xb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
            : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
        const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
        const float64 wl = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d, c, 0, 0, 0}, fn_f32)
            : v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(s_i32_min(64, rem) - 1), 0);
        a0 = v_f32_mac_b(xf.v1, wl, a0, 0);
        if (rem > 64) {
          const float64 wh = (rem >= 128) ? v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32)
              : v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(rem - 65), 0);
          a0 = v_f32_mac_b(xf.v2, wh, a0, 0);
        }
      }
      SET_SLOT_128(ov0, ov1, lid, c, v_f32_reduce_nolut_add(a0));
    }
    v_f32_st_tnsr((int5){0, t, 0, 0, 0}, partials, ov0);
    if (need_hi) v_f32_st_tnsr((int5){64, t, 0, 0, 0}, partials, ov1);
  }
}

#undef SET_SLOT_128

#elif STREAM_MIX_OP == 3

// Broadcast lane `idx` (0..127) from {v0, v1} into all 64 lanes (pure VRF, 0 LUTs).
static inline float64 bcast_slot_128(float64 v0, float64 v1, uint64 lid, int idx) {
  if (idx < 64) {
    return v_f32_reduce_nolut_add(v_f32_sel_eq_u32_b(lid, (unsigned)idx, v0, 0.0f));
  }
  return v_f32_reduce_nolut_add(v_f32_sel_eq_u32_b(lid, (unsigned)(idx - 64), v1, 0.0f));
}

// Extract M consecutive slots [off .. off + M - 1] from {v0, v1} into lanes [0 .. M - 1].
static inline float64 slice_slots_128(float64 v0, float64 v1, uint64 lid, int off, int M) {
  float64 out = 0.0f;
  for (int k = 0; k < M; ++k) {
    const float64 b = bcast_slot_128(v0, v1, lid, off + k);
    out = v_f32_sel_eq_u32_b(lid, (unsigned)k, b, out);
  }
  return out;
}

#define SINK_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 sink_swap_g01(float64 v) {
  return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SINK_ALL_DG, 0);
}

static inline float64 sink_shuf8_all(float64 v, uchar256 mask) {
  const float64 sw = sink_swap_g01(v);
  const float64 g0 = v_f32_shuffle_b(v, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | SINK_ALL_DG, g0);
}

static inline float64 sink_load_mv_m4_raw(tensor mixes_in, int t, int num_parts) {
  float64 mv;
  if (num_parts < 0) {
    mv = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, mixes_in);
    if (num_parts == -2) {
      // Horizontal dual-BF16 packed in plane 0: lanes [0..23] = hi, [24..47] = lo.
      const float64 sw = sink_swap_g01(mv);
      float64 lo = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 1, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
      lo = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 2, 0, 0, 0, MkWrA(2, 0, 0, 0), lo);
      mv = mv + lo;
    }
  } else if (num_parts > 0) {
    mv = 0.0f;
    #pragma clang loop unroll(disable)
    for (int p = 0; p < num_parts; ++p) {
      mv = mv + v_f32_ld_tnsr_b((int5){0, t, p, 0, 0}, mixes_in);
    }
  } else {
    mv = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, mixes_in, 23, 0);
  }
  return mv;
}

typedef struct {
  float64 pre32;
  float64 post32;
  float64 comb_lo;
  float64 comb_hi;
} Sink8Out;

// Compute up to 8 tokens (`1 <= n_toks <= 8`) in parallel across all 64 FP32 SIMD lanes for M == 4.
// Single non-unrolled token-pack loop + single batched 8-token rsqrt keeps .text tiny (< 32 KiB I-cache!).
static inline Sink8Out sink_run8_m4(tensor mixes_in, int t0, int n_toks, int num_parts,
                                    int sinkhorn_iters, float inv_D, float rms_eps, float eps,
                                    float64 s_pre_post, float64 s2,
                                    float64 bp_vec, float64 bc01_vec, float64 bc23_vec,
                                    uint64 lid, uint64 lane_mod8,
                                    uchar256 mask_xor1, uchar256 mask_xor2, uchar256 mask_xor4) {
  Sink8Out res;
  float64 P = 0.0f, C01 = 0.0f, C23 = 0.0f, sq8 = 0.0f;

  // Pack up to 8 tokens' [G0=(pre,post), G1=(c0,c1), G2=(c2,c3)] + sum_sq into 4 64-lane vectors
  // using ONE loop (1 inlined copy of sink_load_mv_m4_raw instead of 8 -> 10x smaller I-cache!).
  #pragma clang loop unroll(disable)
  for (int k = 0; k < n_toks; ++k) {
    const float64 mv = sink_load_mv_m4_raw(mixes_in, t0 + k, num_parts);
    const float64 sw = sink_swap_g01(mv);
    float64 sq = 0.0f;
    if (num_parts < 0) {
      sq = v_f32_ld_tnsr_b((int5){0, t0 + k, 1, 0, 0}, mixes_in);
    } else if (num_parts > 0) {
      // Lane 24 holds sum_sq (DG1, G1, lane 0). Broadcast lane 24 across all lanes of `sq`.
      sq = v_f32_reduce_nolut_add(v_f32_sel_eq_u32_b(lid, 24u, mv, 0.0f));
    }
    if (k == 0) {
      P   = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(1, 0, 0, 0), P);
      C01 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(1, 0, 0, 0), C01);
      C23 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 1, 0, 0, 0, MkWrA(1, 0, 0, 0), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(1, 0, 0, 0), sq8);
    } else if (k == 1) {
      P   = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), P);
      C01 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), C01);
      C23 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 1, 0, 0, 0, MkWrA(2, 0, 0, 0), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), sq8);
    } else if (k == 2) {
      P   = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 1, 0, 0), P);
      C01 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 1, 0, 0), C01);
      C23 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 1, 0, 0), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 1, 0, 0), sq8);
    } else if (k == 3) {
      P   = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 2, 0, 0), P);
      C01 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 2, 0, 0), C01);
      C23 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 2, 0, 0), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 2, 0, 0), sq8);
    } else if (k == 4) {
      P   = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 1, 0), P);
      C01 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 1, 0), C01);
      C23 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 1, 0, MkWrA(0, 0, 1, 0), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 1, 0), sq8);
    } else if (k == 5) {
      P   = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 2, 0), P);
      C01 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 2, 0), C01);
      C23 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 1, 0, MkWrA(0, 0, 2, 0), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 2, 0), sq8);
    } else if (k == 6) {
      P   = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 1), P);
      C01 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 1), C01);
      C23 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 0, 1), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 1), sq8);
    } else {
      P   = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 2), P);
      C01 = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 2), C01);
      C23 = v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 0, 2), C23);
      sq8 = v_f32_mov_dual_group_all_b(sq, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 2), sq8);
    }
  }

  // Single batched 8-token SIMD rsqrt for BOTH split-D (num_parts > 0) and MME (num_parts < 0)!
  if (num_parts != 0) {
    const float64 rs8 = norm_refined_rsqrt(sq8 * inv_D + rms_eps);
    P   = P   * rs8;
    C01 = C01 * rs8;
    C23 = C23 * rs8;
  }

  // pre & post for all 8 tokens in one SIMD sigmoid.
  {
    const float64 sp = tpc_sigmoid_f32_safe(v_f32_mac_b(P, s_pre_post, bp_vec, 0));
    const float64 po = v_f32_sel_less_u32_b(lane_mod8, 4u, sp + eps, 2.0f * sp);
    const float64 po_sw = sink_swap_g01(po);
    const float64 g1_x4 = v_f32_shuffle_b(po_sw, mask_xor4, 0, 0);
    const float64 g0_x4 = v_f32_shuffle_b(po, mask_xor4, 0, 0);
    const float64 pre_p  = v_f32_sel_less_u32_b(lane_mod8, 4u, po, g1_x4);
    const float64 post_p = v_f32_sel_less_u32_b(lane_mod8, 4u, g0_x4, po_sw);
    const float64 sw_pre  = sink_swap_g01(pre_p);
    const float64 sw_post = sink_swap_g01(post_p);
    float64 pre32 = v_f32_mov_dual_group_all_b(pre_p, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
    pre32 = v_f32_mov_dual_group_all_b(sw_pre, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), pre32);
    float64 post32 = v_f32_mov_dual_group_all_b(post_p, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
    post32 = v_f32_mov_dual_group_all_b(sw_post, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), post32);
    res.pre32 = pre32;
    res.post32 = post32;
  }

  // Initial stabilized 4-lane row softmax + eps, then first 4-row column normalization.
  {
    const float64 l01 = v_f32_mac_b(C01, s2, bc01_vec, 0);
    const float64 l23 = v_f32_mac_b(C23, s2, bc23_vec, 0);
    float64 m01 = v_f32_max_b(l01, sink_shuf8_all(l01, mask_xor1));
    m01 = v_f32_max_b(m01, sink_shuf8_all(m01, mask_xor2));
    float64 m23 = v_f32_max_b(l23, sink_shuf8_all(l23, mask_xor1));
    m23 = v_f32_max_b(m23, sink_shuf8_all(m23, mask_xor2));
    const float64 e01 = tpc_exp_f32_safe(l01 - m01);
    const float64 e23 = tpc_exp_f32_safe(l23 - m23);
    float64 r01 = e01 + sink_shuf8_all(e01, mask_xor1);
    r01 = r01 + sink_shuf8_all(r01, mask_xor2);
    float64 r23 = e23 + sink_shuf8_all(e23, mask_xor1);
    r23 = r23 + sink_shuf8_all(r23, mask_xor2);
    C01 = e01 * tpc_rcp_nonneg_f32(r01) + eps;
    C23 = e23 * tpc_rcp_nonneg_f32(r23) + eps;
    float64 cs = C01 + C23;
    cs = cs + sink_shuf8_all(cs, mask_xor4);
    const float64 inv_c = tpc_rcp_nonneg_f32(cs + eps);
    C01 = C01 * inv_c;
    C23 = C23 * inv_c;
  }

  // Remaining (sinkhorn_iters - 1) iterations: 100% pure VRF across 8 tokens (16 rows/vec).
  #pragma clang loop unroll(disable)
  for (int it = 1; it < sinkhorn_iters; ++it) {
    float64 r01 = C01 + sink_shuf8_all(C01, mask_xor1);
    r01 = r01 + sink_shuf8_all(r01, mask_xor2);
    float64 r23 = C23 + sink_shuf8_all(C23, mask_xor1);
    r23 = r23 + sink_shuf8_all(r23, mask_xor2);
    C01 = C01 * tpc_rcp_nonneg_f32(r01 + eps);
    C23 = C23 * tpc_rcp_nonneg_f32(r23 + eps);
    float64 cs = C01 + C23;
    cs = cs + sink_shuf8_all(cs, mask_xor4);
    const float64 inv_c = tpc_rcp_nonneg_f32(cs + eps);
    C01 = C01 * inv_c;
    C23 = C23 * inv_c;
  }

  // Interleave (C01, C23) into 2 contiguous 4-token vectors [tok 0..3] and [tok 4..7].
  const float64 sw01 = sink_swap_g01(C01);
  const float64 sw23 = sink_swap_g01(C23);
  float64 clo = v_f32_mov_dual_group_all_b(C01,  0xffffffff, 0, 0, 1, 0, MkWrA(1, 0, 1, 0), 0);
  clo = v_f32_mov_dual_group_all_b(sw01, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 1, 0, 1), clo);
  clo = v_f32_mov_dual_group_all_b(sw23, 0xffffffff, 0, 0, 1, 0, MkWrA(2, 0, 2, 0), clo);
  clo = v_f32_mov_dual_group_all_b(C23,  0xffffffff, 0, 0, 0, 1, MkWrA(0, 2, 0, 2), clo);

  float64 chi = v_f32_mov_dual_group_all_b(C01,  0xffffffff, 2, 0, 3, 0, MkWrA(1, 0, 1, 0), 0);
  chi = v_f32_mov_dual_group_all_b(sw01, 0xffffffff, 0, 2, 0, 3, MkWrA(0, 1, 0, 1), chi);
  chi = v_f32_mov_dual_group_all_b(sw23, 0xffffffff, 2, 0, 3, 0, MkWrA(2, 0, 2, 0), chi);
  chi = v_f32_mov_dual_group_all_b(C23,  0xffffffff, 0, 2, 0, 3, MkWrA(0, 2, 0, 2), chi);

  res.comb_lo = clo;
  res.comb_hi = chi;
  return res;
}

// Step 2 of stream_mix_stats (or standalone stream_mix_sinkhorn when num_parts == 0):
//   mixes_in : {sram_stride, T, num_parts} FP32 (when num_parts > 0; slot C holds sum_sq)
//              or {C, T, 1} FP32 (when num_parts == 0)
//   scale    : {3} FP32
//   base     : {C} FP32
//   out_pre  : {M * T} FP32 (flat 1D contiguous)
//   out_post : {M * T} FP32 (flat 1D contiguous)
//   out_comb : {M * M * T} FP32 (flat 1D contiguous)
void main(tensor mixes_in, tensor scale, tensor base,
          tensor out_pre, tensor out_post, tensor out_comb,
          int T, int M, int num_parts, int sinkhorn_iters,
          float inv_D, float rms_eps, float eps) {
  const int C = (2 + M) * M;
  const int need_hi = (C >= 64);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_end = s_i32_min(end[0], T);
  const uint64 lid = read_lane_id_4b_b();
  const float neg_inf = -1.0f / 0.0f;
  const char m_cnt = (char)(M - 1);

  const float64 s0 = (float64)s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float64 s1 = (float64)s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float64 s2 = (float64)s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));

  int t = beg[0];
  if (t >= t_end) return;

  // Fast vectorized path for M == 4 across ALL token counts (16-tok loop + 8-tok + 1..7-tok tail).
  if (M == 4) {
    const uint64 lane_mod8 = lid & 7u;
    const uchar256 mask_xor1 = (uchar256)((128u + (lane_mod8 ^ 1u)) * 0x01010101u);
    const uchar256 mask_xor2 = (uchar256)((128u + (lane_mod8 ^ 2u)) * 0x01010101u);
    const uchar256 mask_xor4 = (uchar256)((128u + (lane_mod8 ^ 4u)) * 0x01010101u);

    const float64 b_raw = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, base, 23, 0);
    const float64 b_sw  = sink_swap_g01(b_raw);
    const float64 bp_pair   = v_f32_mov_dual_group_all_b(b_sw,  0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), b_raw);
    const float64 bp_vec    = v_f32_mov_dual_group_all_b(bp_pair, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 bc01_pair = v_f32_mov_dual_group_all_b(b_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), b_sw);
    const float64 bc01_vec  = v_f32_mov_dual_group_all_b(bc01_pair, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    float64 bc23_pair       = v_f32_mov_dual_group_all_b(b_raw, 0xffffffff, 1, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    bc23_pair               = v_f32_mov_dual_group_all_b(b_sw,  0xffffffff, 1, 0, 0, 0, MkWrA(2, 0, 0, 0), bc23_pair);
    const float64 bc23_vec  = v_f32_mov_dual_group_all_b(bc23_pair, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 s_pre_post = v_f32_sel_less_u32_b(lane_mod8, 4u, s0, s1);

    // Single call site to sink_run8_m4 (1 inlined copy instead of 3 -> fits inside 32 KiB I-cache!)
    // Pairs consecutive 8-token chunks into full 256B stores for out_pre/out_post when >= 16 tokens.
    float64 prev_pre32 = 0.0f, prev_post32 = 0.0f;
    int has_prev = 0;
    #pragma clang loop unroll(disable)
    for (; t < t_end; t += 8) {
      const int rem = s_i32_min(8, t_end - t);
      const Sink8Out a = sink_run8_m4(
          mixes_in, t, rem, num_parts, sinkhorn_iters, inv_D, rms_eps, eps,
          s_pre_post, s2, bp_vec, bc01_vec, bc23_vec,
          lid, lane_mod8, mask_xor1, mask_xor2, mask_xor4);

      if (rem == 8 && !has_prev && (t + 16 <= t_end)) {
        prev_pre32 = a.pre32;
        prev_post32 = a.post32;
        has_prev = 1;
      } else if (has_prev) {
        const float64 pre64  = v_f32_mov_dual_group_all_b(a.pre32,  0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), prev_pre32);
        const float64 post64 = v_f32_mov_dual_group_all_b(a.post32, 0xffffffff, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), prev_post32);
        v_f32_st_tnsr((int5){(t - 8) * 4, 0, 0, 0, 0}, out_pre, pre64);
        v_f32_st_tnsr((int5){(t - 8) * 4, 0, 0, 0, 0}, out_post, post64);
        has_prev = 0;
      } else {
        const char p_cnt = (char)(rem * 4 - 1);
        v_f32_st_tnsr_partial((int5){t * 4, 0, 0, 0, 0}, out_pre, a.pre32, p_cnt, 0);
        v_f32_st_tnsr_partial((int5){t * 4, 0, 0, 0, 0}, out_post, a.post32, p_cnt, 0);
      }

      if (rem <= 4) {
        v_f32_st_tnsr_partial((int5){t * 16, 0, 0, 0, 0}, out_comb, a.comb_lo,
                              (char)(rem * 16 - 1), 0);
      } else {
        v_f32_st_tnsr((int5){t * 16, 0, 0, 0, 0}, out_comb, a.comb_lo);
        if (rem == 8) {
          v_f32_st_tnsr((int5){t * 16 + 64, 0, 0, 0, 0}, out_comb, a.comb_hi);
        } else {
          v_f32_st_tnsr_partial((int5){t * 16 + 64, 0, 0, 0, 0}, out_comb, a.comb_hi,
                                (char)((rem - 4) * 16 - 1), 0);
        }
      }
    }
    return;
  }

  const float64 base_pre  = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, base, m_cnt, 0);
  const float64 base_post = v_f32_ld_tnsr_partial_b((int5){M, 0, 0, 0, 0}, base, m_cnt, 0);
  float64 base_comb[16];
  for (int j = 0; j < M; ++j) {
    base_comb[j] = v_f32_ld_tnsr_partial_b((int5){2 * M + j * M, 0, 0, 0, 0}, base, m_cnt, 0);
  }

  float64 crow[16];

  for (; t < t_end; ++t) {
    float64 mv0 = 0.0f, mv1 = 0.0f;
    if (num_parts > 0) {
      for (int p = 0; p < num_parts; ++p) {
        mv0 = mv0 + v_f32_ld_tnsr_b((int5){0, t, p, 0, 0}, mixes_in);
        if (need_hi) mv1 = mv1 + v_f32_ld_tnsr_b((int5){64, t, p, 0, 0}, mixes_in);
      }
      const float64 sum_sq = bcast_slot_128(mv0, mv1, lid, C);
      const float64 rsqrt_v = norm_refined_rsqrt(sum_sq * inv_D + rms_eps);
      mv0 = mv0 * rsqrt_v;
      if (need_hi) mv1 = mv1 * rsqrt_v;
    } else if (num_parts < 0) {
      // MME-backed prefill: plane 0 holds MME FP32 mixes (or [hi; lo] when num_parts == -2),
      // plane 1 holds broadcast sum_sq.
      mv0 = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, mixes_in);
      if (need_hi) mv1 = v_f32_ld_tnsr_b((int5){64, t, 0, 0, 0}, mixes_in);
      if (num_parts == -2) {
        mv0 = mv0 + slice_slots_128(mv0, mv1, lid, C, C);
      }
      const float64 sum_sq = v_f32_ld_tnsr_b((int5){0, t, 1, 0, 0}, mixes_in);
      const float64 rsqrt_v = norm_refined_rsqrt(sum_sq * inv_D + rms_eps);
      mv0 = mv0 * rsqrt_v;
      if (need_hi) mv1 = mv1 * rsqrt_v;
    } else {
      const int n_lo = s_i32_min(64, C);
      mv0 = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, mixes_in, (char)(n_lo - 1), 0);
      if (C > 64) {
        mv1 = v_f32_ld_tnsr_partial_b((int5){64, t, 0, 0, 0}, mixes_in, (char)(C - 65), 0);
      }
    }

    // pre uses lanes [0..M-1] directly from mv0!
    const float64 pre_v  = tpc_sigmoid_f32_safe(v_f32_mac_b(mv0, s0, base_pre, 0)) + eps;
    const float64 mp_q   = slice_slots_128(mv0, mv1, lid, M, M);
    const float64 post_v = 2.0f * tpc_sigmoid_f32_safe(v_f32_mac_b(mp_q, s1, base_post, 0));
    v_f32_st_tnsr_partial((int5){t * M, 0, 0, 0, 0}, out_pre, pre_v, m_cnt, 0);
    v_f32_st_tnsr_partial((int5){t * M, 0, 0, 0, 0}, out_post, post_v, m_cnt, 0);

    // Initial stabilized row softmax + eps, then first column normalization.
    float64 col_sum = 0.0f;
    for (int j = 0; j < M; ++j) {
      const float64 mc = slice_slots_128(mv0, mv1, lid, 2 * M + j * M, M);
      const float64 logits = v_f32_mac_b(mc, s2, base_comb[j], 0);
      const float64 masked = v_f32_sel_less_u32_b(lid, (unsigned)M, logits, neg_inf);
      const float64 rmax = v_f32_reduce_nolut_max(masked);
      float64 e = tpc_exp_f32_safe(logits - rmax);
      e = v_f32_sel_less_u32_b(lid, (unsigned)M, e, 0.0f);
      const float64 rsum = v_f32_reduce_nolut_add(e);
      float64 r = e * tpc_rcp_nonneg_f32(rsum) + eps;
      r = v_f32_sel_less_u32_b(lid, (unsigned)M, r, 0.0f);
      crow[j] = r;
      col_sum = col_sum + r;
    }
    {
      const float64 inv_c = tpc_rcp_nonneg_f32(col_sum + eps);
      for (int j = 0; j < M; ++j) {
        crow[j] = v_f32_sel_less_u32_b(lid, (unsigned)M, crow[j] * inv_c, 0.0f);
      }
    }

    // Remaining (sinkhorn_iters - 1) Sinkhorn row/column normalization iterations.
    #pragma clang loop unroll(disable)
    for (int it = 1; it < sinkhorn_iters; ++it) {
      float64 cs = 0.0f;
      for (int j = 0; j < M; ++j) {
        const float64 rsum = v_f32_reduce_nolut_add(crow[j]);
        float64 r = crow[j] * tpc_rcp_nonneg_f32(rsum + eps);
        r = v_f32_sel_less_u32_b(lid, (unsigned)M, r, 0.0f);
        crow[j] = r;
        cs = cs + r;
      }
      const float64 inv_c = tpc_rcp_nonneg_f32(cs + eps);
      for (int j = 0; j < M; ++j) {
        crow[j] = v_f32_sel_less_u32_b(lid, (unsigned)M, crow[j] * inv_c, 0.0f);
      }
    }

    for (int j = 0; j < M; ++j) {
      v_f32_st_tnsr_partial((int5){(t * M + j) * M, 0, 0, 0, 0}, out_comb, crow[j], m_cnt, 0);
    }
  }
}

#undef SINK_ALL_DG

#elif STREAM_MIX_OP == 4

// Exact dual-BF16 weight split for MME-backed FP32 projection (16-bit mantissa accuracy):
//   fn_f32 : {D, C} FP32
//   w_hi   : {D, C} BF16 = bf16(fn_f32)
//   w_lo   : {D, C} BF16 = bf16(fn_f32 - float(w_hi))
void main(tensor fn_f32, tensor w_hi, tensor w_lo) {
  const int D = get_dim_size(fn_f32, 0);
  const int C = get_dim_size(fn_f32, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[1], C);
  const int cb_beg = beg[0];
  const int cb_end = end[0];

  for (int c = beg[1]; c < c_end; ++c) {
    #pragma clang loop unroll(disable)
    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int d = cb << 7;
      if (d >= D) break;
      const int rem = D - d;
      float64 f0, f1;
      if (rem >= 128) {
        f0 = v_f32_ld_tnsr_b((int5){d,      c, 0, 0, 0}, fn_f32);
        f1 = v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32);
      } else {
        const int r0 = s_i32_min(64, rem);
        const int r1 = s_i32_max(0, rem - 64);
        f0 = v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(r0 - 1), 0);
        f1 = (r1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(r1 - 1), 0)
                      : (float64)0.0f;
      }
      const bfloat128 hi_bf = convert_float128_to_bfloat128((float128){f0, f1}, SW_LINEAR | SW_RHNE);
      const float128 hi_f = convert_bfloat128_to_float128(hi_bf, SW_LINEAR);
      const bfloat128 lo_bf = convert_float128_to_bfloat128(
          (float128){f0 - hi_f.v1, f1 - hi_f.v2}, SW_LINEAR | SW_RHNE);
      if (rem >= 128) {
        v_bf16_st_tnsr((int5){d, c, 0, 0, 0}, w_hi, hi_bf);
        v_bf16_st_tnsr((int5){d, c, 0, 0, 0}, w_lo, lo_bf);
      } else {
        const char cnt = (char)(rem - 1);
        v_bf16_st_tnsr_partial((int5){d, c, 0, 0, 0}, w_hi, hi_bf, cnt, 0);
        v_bf16_st_tnsr_partial((int5){d, c, 0, 0, 0}, w_lo, lo_bf, cnt, 0);
      }
    }
  }
}

#endif
