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
        const float128 xf = convert_bfloat128_to_float128(xm, SW_LINEAR);
        acc0 = v_f32_mac_b(xf.v1, wm, acc0, 0);
        acc1 = v_f32_mac_b(xf.v2, wm, acc1, 0);
      }
      const bfloat128 ob = convert_float128_to_bfloat128((float128){acc0, acc1}, SW_LINEAR | SW_RHNE);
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

  float p_slm[16];
  float c_slm[16][16];
  float128 r_vlm[16];

  for (int t = beg[1]; t < t_end; ++t) {
    for (int i = 0; i < M; ++i) {
      p_slm[i] = s_f32_ld_g(gen_addr((int5){i, t, 0, 0, 0}, post_w));
      for (int j = 0; j < M; ++j) {
        // comb PyTorch [T, M_in, M_out] -> TPC FCD-first {M_out, M_in, T}: coord (i_out, j_in, t).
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
      const float128 yf = convert_bfloat128_to_float128(yb, SW_LINEAR);

      // Load all M residual streams before writing any output stream -> safe for in-place out == residual!
      for (int j = 0; j < M; ++j) {
        const bfloat128 rb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){c, j, t, 0, 0}, residual)
            : v_bf16_ld_tnsr_partial_b((int5){c, j, t, 0, 0}, residual, cnt, 0);
        r_vlm[j] = convert_bfloat128_to_float128(rb, SW_LINEAR);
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
        const bfloat128 ob = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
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
    // Fast single-pass sum_sq for MME-backed prefill (runs in parallel with 2xMME projection!).
    const int t_end = s_i32_min(end[0], T);
    for (int t = beg[0]; t < t_end; ++t) {
      float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      int d = 0;
      #pragma clang loop unroll(disable)
      for (; d + 256 <= D; d += 256) {
        const bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){d,       t, 0, 0, 0}, x_bf16);
        const bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, x_bf16);
        const float128 xf0 = convert_bfloat128_to_float128(xb0, SW_LINEAR);
        const float128 xf1 = convert_bfloat128_to_float128(xb1, SW_LINEAR);
        s0 = v_f32_mac_b(xf0.v1, xf0.v1, s0, 0);
        s1 = v_f32_mac_b(xf0.v2, xf0.v2, s1, 0);
        s2 = v_f32_mac_b(xf1.v1, xf1.v1, s2, 0);
        s3 = v_f32_mac_b(xf1.v2, xf1.v2, s3, 0);
      }
      for (; d < D; d += 128) {
        const int rem = D - d;
        const bfloat128 xb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
            : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
        const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
        s0 = v_f32_mac_b(xf.v1, xf.v1, s0, 0);
        s1 = v_f32_mac_b(xf.v2, xf.v2, s1, 0);
      }
      const float64 ssq = norm_sum_squares((float128){s0 + s2, s1 + s3});
      v_f32_st_tnsr((int5){0, t, 0, 0, 0}, partials, ssq);
    }
    return;
  }

  if (split_d != 0) {
    const int p = beg[0];
    const int d_beg = p * d_chunk;
    const int d_end = s_i32_min(D, d_beg + d_chunk);

    for (int t = 0; t < T; ++t) {
      if (d_beg >= d_end) {
        v_f32_st_tnsr((int5){0, t, p, 0, 0}, partials, (float64)0.0f);
        if (need_hi) v_f32_st_tnsr((int5){64, t, p, 0, 0}, partials, (float64)0.0f);
        continue;
      }

      float64 ov0 = 0.0f, ov1 = 0.0f;

      // Pass A: sum_sq across [d_beg, d_end)
      float64 ssq0 = 0.0f, ssq1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int d = d_beg; d < d_end; d += 128) {
        const int rem = d_end - d;
        const bfloat128 xb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
            : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
        const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
        ssq0 = v_f32_mac_b(xf.v1, xf.v1, ssq0, 0);
        ssq1 = v_f32_mac_b(xf.v2, xf.v2, ssq1, 0);
      }
      const float64 ssq = norm_sum_squares((float128){ssq0, ssq1});
      SET_SLOT_128(ov0, ov1, lid, C, ssq);

      // Pass B: dot(x, fn[c]) in 4-row tiles of fn.
      int c = 0;
      for (; c + 4 <= C; c += 4) {
        float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float64 b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int d = d_beg; d < d_end; d += 128) {
          const int rem = d_end - d;
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          if (rem >= 128) {
            a0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 0, 0, 0, 0}, fn_f32), a0, 0);
            b0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 0, 0, 0, 0}, fn_f32), b0, 0);
            a1 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 1, 0, 0, 0}, fn_f32), a1, 0);
            b1 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 1, 0, 0, 0}, fn_f32), b1, 0);
            a2 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 2, 0, 0, 0}, fn_f32), a2, 0);
            b2 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 2, 0, 0, 0}, fn_f32), b2, 0);
            a3 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c + 3, 0, 0, 0}, fn_f32), a3, 0);
            b3 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c + 3, 0, 0, 0}, fn_f32), b3, 0);
          } else {
            const int rem0 = s_i32_min(64, rem);
            const int rem1 = s_i32_max(0, rem - 64);
            const char r0c = (char)(rem0 - 1);
            a0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d, c + 0, 0, 0, 0}, fn_f32, r0c, 0), a0, 0);
            a1 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d, c + 1, 0, 0, 0}, fn_f32, r0c, 0), a1, 0);
            a2 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d, c + 2, 0, 0, 0}, fn_f32, r0c, 0), a2, 0);
            a3 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d, c + 3, 0, 0, 0}, fn_f32, r0c, 0), a3, 0);
            if (rem1 > 0) {
              const char r1c = (char)(rem1 - 1);
              b0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d + 64, c + 0, 0, 0, 0}, fn_f32, r1c, 0), b0, 0);
              b1 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d + 64, c + 1, 0, 0, 0}, fn_f32, r1c, 0), b1, 0);
              b2 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d + 64, c + 2, 0, 0, 0}, fn_f32, r1c, 0), b2, 0);
              b3 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d + 64, c + 3, 0, 0, 0}, fn_f32, r1c, 0), b3, 0);
            }
          }
        }
        SET_SLOT_128(ov0, ov1, lid, c + 0, v_f32_reduce_nolut_add(a0 + b0));
        SET_SLOT_128(ov0, ov1, lid, c + 1, v_f32_reduce_nolut_add(a1 + b1));
        SET_SLOT_128(ov0, ov1, lid, c + 2, v_f32_reduce_nolut_add(a2 + b2));
        SET_SLOT_128(ov0, ov1, lid, c + 3, v_f32_reduce_nolut_add(a3 + b3));
      }
      for (; c < C; ++c) {
        float64 a0 = 0.0f, b0 = 0.0f;
        for (int d = d_beg; d < d_end; d += 128) {
          const int rem = d_end - d;
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          if (rem >= 128) {
            a0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){d,      c, 0, 0, 0}, fn_f32), a0, 0);
            b0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32), b0, 0);
          } else {
            const int rem0 = s_i32_min(64, rem);
            const int rem1 = s_i32_max(0, rem - 64);
            a0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(rem0 - 1), 0), a0, 0);
            if (rem1 > 0) {
              b0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(rem1 - 1), 0), b0, 0);
            }
          }
        }
        SET_SLOT_128(ov0, ov1, lid, c, v_f32_reduce_nolut_add(a0 + b0));
      }

      v_f32_st_tnsr((int5){0, t, p, 0, 0}, partials, ov0);
      if (need_hi) v_f32_st_tnsr((int5){64, t, p, 0, 0}, partials, ov1);
    }
    return;
  }

  // Large-T mode (split_d == 0): parallelize over tokens in 4-token micro-batches to reuse fn 4x!
  const int t_end = s_i32_min(end[0], T);

  for (int t0 = beg[0]; t0 < t_end; t0 += 4) {
    const int cm = s_i32_min(4, t_end - t0);
    float64 ov0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float64 ov1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = 0; j < cm; ++j) {
      float64 ssq0 = 0.0f, ssq1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int d = 0; d < D; d += 128) {
        const int rem = D - d;
        const bfloat128 xb = (rem >= 128)
            ? v_bf16_ld_tnsr_b((int5){d, t0 + j, 0, 0, 0}, x_bf16)
            : v_bf16_ld_tnsr_partial_b((int5){d, t0 + j, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
        const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
        ssq0 = v_f32_mac_b(xf.v1, xf.v1, ssq0, 0);
        ssq1 = v_f32_mac_b(xf.v2, xf.v2, ssq1, 0);
      }
      const float64 ssq = norm_sum_squares((float128){ssq0, ssq1});
      SET_SLOT_128(ov0[j], ov1[j], lid, C, ssq);
    }

    int c = 0;
    for (; c + 2 <= C; c += 2) {
      float64 a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
      float64 a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int d = 0; d < D; d += 128) {
        const int rem = D - d;
        float64 w0_lo, w0_hi, w1_lo, w1_hi;
        if (rem >= 128) {
          w0_lo = v_f32_ld_tnsr_b((int5){d,      c + 0, 0, 0, 0}, fn_f32);
          w0_hi = v_f32_ld_tnsr_b((int5){d + 64, c + 0, 0, 0, 0}, fn_f32);
          w1_lo = v_f32_ld_tnsr_b((int5){d,      c + 1, 0, 0, 0}, fn_f32);
          w1_hi = v_f32_ld_tnsr_b((int5){d + 64, c + 1, 0, 0, 0}, fn_f32);
        } else {
          const int rem0 = s_i32_min(64, rem);
          const int rem1 = s_i32_max(0, rem - 64);
          const char r0c = (char)(rem0 - 1);
          w0_lo = v_f32_ld_tnsr_partial_b((int5){d, c + 0, 0, 0, 0}, fn_f32, r0c, 0);
          w1_lo = v_f32_ld_tnsr_partial_b((int5){d, c + 1, 0, 0, 0}, fn_f32, r0c, 0);
          w0_hi = (rem1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d + 64, c + 0, 0, 0, 0}, fn_f32, (char)(rem1 - 1), 0) : (float64)0.0f;
          w1_hi = (rem1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d + 64, c + 1, 0, 0, 0}, fn_f32, (char)(rem1 - 1), 0) : (float64)0.0f;
        }
        {
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t0 + 0, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t0 + 0, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          a00 = v_f32_mac_b(xf.v1, w0_lo, a00, 0); a00 = v_f32_mac_b(xf.v2, w0_hi, a00, 0);
          a01 = v_f32_mac_b(xf.v1, w1_lo, a01, 0); a01 = v_f32_mac_b(xf.v2, w1_hi, a01, 0);
        }
        if (cm > 1) {
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t0 + 1, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t0 + 1, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          a10 = v_f32_mac_b(xf.v1, w0_lo, a10, 0); a10 = v_f32_mac_b(xf.v2, w0_hi, a10, 0);
          a11 = v_f32_mac_b(xf.v1, w1_lo, a11, 0); a11 = v_f32_mac_b(xf.v2, w1_hi, a11, 0);
        }
        if (cm > 2) {
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t0 + 2, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t0 + 2, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          a20 = v_f32_mac_b(xf.v1, w0_lo, a20, 0); a20 = v_f32_mac_b(xf.v2, w0_hi, a20, 0);
          a21 = v_f32_mac_b(xf.v1, w1_lo, a21, 0); a21 = v_f32_mac_b(xf.v2, w1_hi, a21, 0);
        }
        if (cm > 3) {
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t0 + 3, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t0 + 3, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          a30 = v_f32_mac_b(xf.v1, w0_lo, a30, 0); a30 = v_f32_mac_b(xf.v2, w0_hi, a30, 0);
          a31 = v_f32_mac_b(xf.v1, w1_lo, a31, 0); a31 = v_f32_mac_b(xf.v2, w1_hi, a31, 0);
        }
      }
      SET_SLOT_128(ov0[0], ov1[0], lid, c + 0, v_f32_reduce_nolut_add(a00));
      SET_SLOT_128(ov0[0], ov1[0], lid, c + 1, v_f32_reduce_nolut_add(a01));
      if (cm > 1) {
        SET_SLOT_128(ov0[1], ov1[1], lid, c + 0, v_f32_reduce_nolut_add(a10));
        SET_SLOT_128(ov0[1], ov1[1], lid, c + 1, v_f32_reduce_nolut_add(a11));
      }
      if (cm > 2) {
        SET_SLOT_128(ov0[2], ov1[2], lid, c + 0, v_f32_reduce_nolut_add(a20));
        SET_SLOT_128(ov0[2], ov1[2], lid, c + 1, v_f32_reduce_nolut_add(a21));
      }
      if (cm > 3) {
        SET_SLOT_128(ov0[3], ov1[3], lid, c + 0, v_f32_reduce_nolut_add(a30));
        SET_SLOT_128(ov0[3], ov1[3], lid, c + 1, v_f32_reduce_nolut_add(a31));
      }
    }
    for (; c < C; ++c) {
      float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int d = 0; d < D; d += 128) {
        const int rem = D - d;
        const int rem0 = s_i32_min(64, rem);
        const int rem1 = s_i32_max(0, rem - 64);
        const float64 w_lo = (rem >= 128)
            ? v_f32_ld_tnsr_b((int5){d, c, 0, 0, 0}, fn_f32)
            : v_f32_ld_tnsr_partial_b((int5){d, c, 0, 0, 0}, fn_f32, (char)(rem0 - 1), 0);
        const float64 w_hi = (rem >= 128)
            ? v_f32_ld_tnsr_b((int5){d + 64, c, 0, 0, 0}, fn_f32)
            : ((rem1 > 0) ? v_f32_ld_tnsr_partial_b((int5){d + 64, c, 0, 0, 0}, fn_f32, (char)(rem1 - 1), 0) : (float64)0.0f);
        for (int j = 0; j < cm; ++j) {
          const bfloat128 xb = (rem >= 128)
              ? v_bf16_ld_tnsr_b((int5){d, t0 + j, 0, 0, 0}, x_bf16)
              : v_bf16_ld_tnsr_partial_b((int5){d, t0 + j, 0, 0, 0}, x_bf16, (char)(rem - 1), 0);
          const float128 xf = convert_bfloat128_to_float128(xb, SW_LINEAR);
          if (j == 0) { a0 = v_f32_mac_b(xf.v1, w_lo, a0, 0); a0 = v_f32_mac_b(xf.v2, w_hi, a0, 0); }
          else if (j == 1) { a1 = v_f32_mac_b(xf.v1, w_lo, a1, 0); a1 = v_f32_mac_b(xf.v2, w_hi, a1, 0); }
          else if (j == 2) { a2 = v_f32_mac_b(xf.v1, w_lo, a2, 0); a2 = v_f32_mac_b(xf.v2, w_hi, a2, 0); }
          else { a3 = v_f32_mac_b(xf.v1, w_lo, a3, 0); a3 = v_f32_mac_b(xf.v2, w_hi, a3, 0); }
        }
      }
      SET_SLOT_128(ov0[0], ov1[0], lid, c, v_f32_reduce_nolut_add(a0));
      if (cm > 1) SET_SLOT_128(ov0[1], ov1[1], lid, c, v_f32_reduce_nolut_add(a1));
      if (cm > 2) SET_SLOT_128(ov0[2], ov1[2], lid, c, v_f32_reduce_nolut_add(a2));
      if (cm > 3) SET_SLOT_128(ov0[3], ov1[3], lid, c, v_f32_reduce_nolut_add(a3));
    }

    for (int j = 0; j < cm; ++j) {
      v_f32_st_tnsr((int5){0, t0 + j, 0, 0, 0}, partials, ov0[j]);
      if (need_hi) v_f32_st_tnsr((int5){64, t0 + j, 0, 0, 0}, partials, ov1[j]);
    }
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

// Step 2 of stream_mix_stats (or standalone stream_mix_sinkhorn when num_parts == 0):
//   mixes_in : {sram_stride, T, num_parts} FP32 (when num_parts > 0; slot C holds sum_sq)
//              or {C, T, 1} FP32 (when num_parts == 0)
//   scale    : {3} FP32
//   base     : {C} FP32
//   out_pre  : {M, T} FP32
//   out_post : {M, T} FP32
//   out_comb : {M, M, T} FP32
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
  const float64 base_pre  = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, base, m_cnt, 0);
  const float64 base_post = v_f32_ld_tnsr_partial_b((int5){M, 0, 0, 0, 0}, base, m_cnt, 0);
  float64 base_comb[16];
  for (int j = 0; j < M; ++j) {
    base_comb[j] = v_f32_ld_tnsr_partial_b((int5){2 * M + j * M, 0, 0, 0, 0}, base, m_cnt, 0);
  }

  float64 crow[16];

  for (int t = beg[0]; t < t_end; ++t) {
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
      // MME-backed prefill: plane 0 holds MME FP32 mixes, plane 1 holds broadcast sum_sq.
      mv0 = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, mixes_in);
      if (need_hi) mv1 = v_f32_ld_tnsr_b((int5){64, t, 0, 0, 0}, mixes_in);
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
    v_f32_st_tnsr_partial((int5){0, t, 0, 0, 0}, out_pre, pre_v, m_cnt, 0);
    v_f32_st_tnsr_partial((int5){0, t, 0, 0, 0}, out_post, post_v, m_cnt, 0);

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
      v_f32_st_tnsr_partial((int5){0, j, t, 0, 0}, out_comb, crow[j], m_cnt, 0);
    }
  }
}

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
