// SPDX-License-Identifier: Apache-2.0
// 24-core Exact Block-FP8 (block_k=128, arbitrary block_n) W8A8 VPU Streaming Linear (decode M <= 16).
//   x_fp8    : {K, M} FP8_143 (SRAM-resident)
//   x_scale  : {x_sc_stride, M} FP32 (SRAM-resident)
//   w_fp8    : {K, N} FP8_143 (HBM, 256B sequential cache-line loads along FCD K)
//   w_scale  : {ceil(K/128), ceil(N/block_n)} FP32
//   bias     : {N} BF16 or FP32 (ignored when !(flags & 1))
//   residual : {N, M} BF16 (ignored when !(flags & 4))
//   out_bf16 : {N, M} BF16
// Hoists per-chunk w_scale & per-row x_scale into 1-cycle SLM (eliminating inner-loop scalar HBM
// stalls) and software-pipelines 4x 256B weight loads ahead of `v_f8_mac_acc32_b` to saturate HBM2e.
#include "tpc_math_safe.h"

#define MAX_SLM_KB 256

static inline float64 make_dg01_dg23_f32(float lo, float hi) {
  float64 vlo = (float64)lo;
  float64 vhi = (float64)hi;
  return v_f32_mov_dual_group_all_b(vhi, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 3), vlo);
}

static inline void epilogue_store_128(tensor bias, tensor residual, tensor out_bf16,
                                      int n0, int row, int valid_n, int flags,
                                      float64 y0, float64 y1) {
  if (flags & 1) {
    if (flags & 2) {
      y0 = y0 + v_f32_ld_tnsr_b((int5){n0, 0, 0, 0, 0}, bias);
      y1 = y1 + v_f32_ld_tnsr_b((int5){n0 + 64, 0, 0, 0, 0}, bias);
    } else {
      bfloat128 b = v_bf16_ld_tnsr_b((int5){n0, 0, 0, 0, 0}, bias);
      float128 bf = convert_bfloat128_to_float128(b, SW_LINEAR);
      y0 = y0 + bf.v1;
      y1 = y1 + bf.v2;
    }
  }
  if (flags & 4) {
    bfloat128 r = v_bf16_ld_tnsr_b((int5){n0, row, 0, 0, 0}, residual);
    float128 rf = convert_bfloat128_to_float128(r, SW_LINEAR);
    y0 = y0 + rf.v1;
    y1 = y1 + rf.v2;
  }
  bfloat128 ob = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
  if (valid_n >= 128) {
    v_bf16_st_tnsr((int5){n0, row, 0, 0, 0}, out_bf16, ob);
  } else {
    v_bf16_st_tnsr_partial((int5){n0, row, 0, 0, 0}, out_bf16, ob, (char)(valid_n - 1), 0);
  }
}

void main(tensor x_fp8, tensor x_scale, tensor w_fp8, tensor w_scale,
          tensor bias, tensor residual, tensor out_bf16,
          int M, int N, int K, int block_n, int flags) {
  const int wid = get_index_space_offset()[0];
  const int n_chunks = (N + 127) >> 7;
  const int n_kb = (K + 127) >> 7;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  const uint64 lanes = read_lane_id_4b_b();

  // 4 KiB SLM scale cache (zero inner-loop HBM scalar stalls on w_scale / x_scale).
  float sw_slm[MAX_SLM_KB];
  float sx_slm[4][MAX_SLM_KB];
  const int use_slm = (block_n == 128 && n_kb <= MAX_SLM_KB);

  for (int chunk = wid; chunk < n_chunks; chunk += 24) {
    const int n0 = chunk << 7;
    const int valid_n = s_i32_min(128, N - n0);

    if (use_slm) {
      for (int kb = 0; kb < n_kb; ++kb) {
        sw_slm[kb] = s_f32_ld_g(gen_addr((int5){kb, chunk, 0, 0, 0}, w_scale));
      }
      if (n_kb & 1) sw_slm[n_kb] = 0.0f;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
      const int cm = s_i32_min(4, M - m0);
      if (use_slm) {
        for (int j = 0; j < cm; ++j) {
          for (int kb = 0; kb < n_kb; ++kb) {
            sx_slm[j][kb] = s_f32_ld_g(gen_addr((int5){kb, m0 + j, 0, 0, 0}, x_scale)) * sw_slm[kb];
          }
          if (n_kb & 1) sx_slm[j][n_kb] = 0.0f;
        }
      }

      float64 out0_lo = 0.0f, out0_hi = 0.0f;
      float64 out1_lo = 0.0f, out1_hi = 0.0f;
      float64 out2_lo = 0.0f, out2_hi = 0.0f;
      float64 out3_lo = 0.0f, out3_hi = 0.0f;

      if (cm == 1 && use_slm) {
        // Software-pipelined 4-row-parallel HBM streaming path (zero inner-loop scalar HBM loads).
        int i = 0;
        for (; i + 4 <= valid_n; i += 4) {
          const int nr = n0 + i;
          float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int5 xp = {0, m0, 0, 0, 0};
          int5 w0p = {0, nr + 0, 0, 0, 0};
          int5 w1p = {0, nr + 1, 0, 0, 0};
          int5 w2p = {0, nr + 2, 0, 0, 0};
          int5 w3p = {0, nr + 3, 0, 0, 0};

          minifloat256 xv_c = v_f8_ld_tnsr_b(xp, x_fp8);
          minifloat256 w0_c = v_f8_ld_tnsr_b(w0p, w_fp8);
          minifloat256 w1_c = v_f8_ld_tnsr_b(w1p, w_fp8);
          minifloat256 w2_c = v_f8_ld_tnsr_b(w2p, w_fp8);
          minifloat256 w3_c = v_f8_ld_tnsr_b(w3p, w_fp8);

          #pragma clang loop unroll(disable)
          for (int kb = 0; kb + 2 < n_kb; kb += 2) {
            xp[0] += 256;
            w0p[0] += 256;
            w1p[0] += 256;
            w2p[0] += 256;
            w3p[0] += 256;
            const minifloat256 xv_n = v_f8_ld_tnsr_b(xp, x_fp8);
            const minifloat256 w0_n = v_f8_ld_tnsr_b(w0p, w_fp8);
            const minifloat256 w1_n = v_f8_ld_tnsr_b(w1p, w_fp8);
            const minifloat256 w2_n = v_f8_ld_tnsr_b(w2p, w_fp8);
            const minifloat256 w3_n = v_f8_ld_tnsr_b(w3p, w_fp8);

            const float64 scv = make_dg01_dg23_f32(sx_slm[0][kb], sx_slm[0][kb + 1]);
            const float256 p0 = v_f8_mac_acc32_b(w0_c, xv_c, z256, 0);
            const float256 p1 = v_f8_mac_acc32_b(w1_c, xv_c, z256, 0);
            const float256 p2 = v_f8_mac_acc32_b(w2_c, xv_c, z256, 0);
            const float256 p3 = v_f8_mac_acc32_b(w3_c, xv_c, z256, 0);

            a0 = v_f32_mac_b((p0.v1 + p0.v2) + (p0.v3 + p0.v4), scv, a0, 0);
            a1 = v_f32_mac_b((p1.v1 + p1.v2) + (p1.v3 + p1.v4), scv, a1, 0);
            a2 = v_f32_mac_b((p2.v1 + p2.v2) + (p2.v3 + p2.v4), scv, a2, 0);
            a3 = v_f32_mac_b((p3.v1 + p3.v2) + (p3.v3 + p3.v4), scv, a3, 0);

            xv_c = xv_n;
            w0_c = w0_n;
            w1_c = w1_n;
            w2_c = w2_n;
            w3_c = w3_n;
          }
          // Epilogue iteration for final kb pair
          {
            const int kb_last = (n_kb - 1) & ~1;
            const float64 scv = make_dg01_dg23_f32(sx_slm[0][kb_last], sx_slm[0][kb_last + 1]);
            const float256 p0 = v_f8_mac_acc32_b(w0_c, xv_c, z256, 0);
            const float256 p1 = v_f8_mac_acc32_b(w1_c, xv_c, z256, 0);
            const float256 p2 = v_f8_mac_acc32_b(w2_c, xv_c, z256, 0);
            const float256 p3 = v_f8_mac_acc32_b(w3_c, xv_c, z256, 0);
            a0 = v_f32_mac_b((p0.v1 + p0.v2) + (p0.v3 + p0.v4), scv, a0, 0);
            a1 = v_f32_mac_b((p1.v1 + p1.v2) + (p1.v3 + p1.v4), scv, a1, 0);
            a2 = v_f32_mac_b((p2.v1 + p2.v2) + (p2.v3 + p2.v4), scv, a2, 0);
            a3 = v_f32_mac_b((p3.v1 + p3.v2) + (p3.v3 + p3.v4), scv, a3, 0);
          }

          const float64 r0 = v_f32_reduce_nolut_add(a0);
          const float64 r1 = v_f32_reduce_nolut_add(a1);
          const float64 r2 = v_f32_reduce_nolut_add(a2);
          const float64 r3 = v_f32_reduce_nolut_add(a3);
          if (i < 64) {
            out0_lo = v_f32_sel_eq_u32_b(lanes, (unsigned)(i + 0), r0, out0_lo);
            out0_lo = v_f32_sel_eq_u32_b(lanes, (unsigned)(i + 1), r1, out0_lo);
            out0_lo = v_f32_sel_eq_u32_b(lanes, (unsigned)(i + 2), r2, out0_lo);
            out0_lo = v_f32_sel_eq_u32_b(lanes, (unsigned)(i + 3), r3, out0_lo);
          } else {
            const unsigned hi = (unsigned)(i - 64);
            out0_hi = v_f32_sel_eq_u32_b(lanes, hi + 0u, r0, out0_hi);
            out0_hi = v_f32_sel_eq_u32_b(lanes, hi + 1u, r1, out0_hi);
            out0_hi = v_f32_sel_eq_u32_b(lanes, hi + 2u, r2, out0_hi);
            out0_hi = v_f32_sel_eq_u32_b(lanes, hi + 3u, r3, out0_hi);
          }
        }
        for (; i < valid_n; ++i) {
          const int nr = n0 + i;
          float64 a0 = 0.0f;
          int5 xp = {0, m0, 0, 0, 0};
          int5 wp = {0, nr, 0, 0, 0};
          for (int kb = 0; kb < n_kb; kb += 2) {
            const minifloat256 xv = v_f8_ld_tnsr_b(xp, x_fp8);
            const minifloat256 wv = v_f8_ld_tnsr_b(wp, w_fp8);
            xp[0] += 256;
            wp[0] += 256;
            const float256 p = v_f8_mac_acc32_b(wv, xv, z256, 0);
            a0 = v_f32_mac_b((p.v1 + p.v2) + (p.v3 + p.v4),
                             make_dg01_dg23_f32(sx_slm[0][kb], sx_slm[0][kb + 1]), a0, 0);
          }
          const float64 r0 = v_f32_reduce_nolut_add(a0);
          if (i < 64) {
            out0_lo = v_f32_sel_eq_u32_b(lanes, (unsigned)i, r0, out0_lo);
          } else {
            out0_hi = v_f32_sel_eq_u32_b(lanes, (unsigned)(i - 64), r0, out0_hi);
          }
        }
        epilogue_store_128(bias, residual, out_bf16, n0, m0, valid_n, flags, out0_lo, out0_hi);
      } else if (use_slm) {
        // cm in {2, 3, 4} with SLM-cached combined scales and 2-stage weight prefetch.
        for (int i = 0; i < valid_n; ++i) {
          const int nr = n0 + i;
          float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int5 wp = {0, nr, 0, 0, 0};
          minifloat256 w_c = v_f8_ld_tnsr_b(wp, w_fp8);

          #pragma clang loop unroll(disable)
          for (int kb = 0; kb < n_kb; kb += 2) {
            const int k0 = kb << 7;
            minifloat256 w_n = w_c;
            if (kb + 2 < n_kb) {
              wp[0] += 256;
              w_n = v_f8_ld_tnsr_b(wp, w_fp8);
            }
            {
              const minifloat256 x0 = v_f8_ld_tnsr_b((int5){k0, m0 + 0, 0, 0, 0}, x_fp8);
              const float256 p = v_f8_mac_acc32_b(w_c, x0, z256, 0);
              a0 = v_f32_mac_b((p.v1 + p.v2) + (p.v3 + p.v4),
                               make_dg01_dg23_f32(sx_slm[0][kb], sx_slm[0][kb + 1]), a0, 0);
            }
            {
              const minifloat256 x1 = v_f8_ld_tnsr_b((int5){k0, m0 + 1, 0, 0, 0}, x_fp8);
              const float256 p = v_f8_mac_acc32_b(w_c, x1, z256, 0);
              a1 = v_f32_mac_b((p.v1 + p.v2) + (p.v3 + p.v4),
                               make_dg01_dg23_f32(sx_slm[1][kb], sx_slm[1][kb + 1]), a1, 0);
            }
            if (cm > 2) {
              const minifloat256 x2 = v_f8_ld_tnsr_b((int5){k0, m0 + 2, 0, 0, 0}, x_fp8);
              const float256 p = v_f8_mac_acc32_b(w_c, x2, z256, 0);
              a2 = v_f32_mac_b((p.v1 + p.v2) + (p.v3 + p.v4),
                               make_dg01_dg23_f32(sx_slm[2][kb], sx_slm[2][kb + 1]), a2, 0);
            }
            if (cm > 3) {
              const minifloat256 x3 = v_f8_ld_tnsr_b((int5){k0, m0 + 3, 0, 0, 0}, x_fp8);
              const float256 p = v_f8_mac_acc32_b(w_c, x3, z256, 0);
              a3 = v_f32_mac_b((p.v1 + p.v2) + (p.v3 + p.v4),
                               make_dg01_dg23_f32(sx_slm[3][kb], sx_slm[3][kb + 1]), a3, 0);
            }
            w_c = w_n;
          }
          const float64 r0 = v_f32_reduce_nolut_add(a0);
          const float64 r1 = v_f32_reduce_nolut_add(a1);
          const float64 r2 = (cm > 2) ? v_f32_reduce_nolut_add(a2) : (float64)0.0f;
          const float64 r3 = (cm > 3) ? v_f32_reduce_nolut_add(a3) : (float64)0.0f;
          if (i < 64) {
            const unsigned li = (unsigned)i;
            out0_lo = v_f32_sel_eq_u32_b(lanes, li, r0, out0_lo);
            out1_lo = v_f32_sel_eq_u32_b(lanes, li, r1, out1_lo);
            if (cm > 2) out2_lo = v_f32_sel_eq_u32_b(lanes, li, r2, out2_lo);
            if (cm > 3) out3_lo = v_f32_sel_eq_u32_b(lanes, li, r3, out3_lo);
          } else {
            const unsigned hi = (unsigned)(i - 64);
            out0_hi = v_f32_sel_eq_u32_b(lanes, hi, r0, out0_hi);
            out1_hi = v_f32_sel_eq_u32_b(lanes, hi, r1, out1_hi);
            if (cm > 2) out2_hi = v_f32_sel_eq_u32_b(lanes, hi, r2, out2_hi);
            if (cm > 3) out3_hi = v_f32_sel_eq_u32_b(lanes, hi, r3, out3_hi);
          }
        }
        epilogue_store_128(bias, residual, out_bf16, n0, m0 + 0, valid_n, flags, out0_lo, out0_hi);
        epilogue_store_128(bias, residual, out_bf16, n0, m0 + 1, valid_n, flags, out1_lo, out1_hi);
        if (cm > 2) epilogue_store_128(bias, residual, out_bf16, n0, m0 + 2, valid_n, flags, out2_lo, out2_hi);
        if (cm > 3) epilogue_store_128(bias, residual, out_bf16, n0, m0 + 3, valid_n, flags, out3_lo, out3_hi);
      } else {
        // General fallback for non-128 block_n or K > 32768.
        for (int i = 0; i < valid_n; ++i) {
          const int nr = n0 + i;
          const int nb = nr / block_n;
          float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int5 wp = {0, nr, 0, 0, 0};
          for (int kb = 0; kb < n_kb; kb += 2) {
            const int k0 = kb << 7;
            const int has_hi = (kb + 1 < n_kb);
            const minifloat256 wv = v_f8_ld_tnsr_b(wp, w_fp8);
            wp[0] += 256;
            const float sw0 = s_f32_ld_g(gen_addr((int5){kb, nb, 0, 0, 0}, w_scale));
            const float sw1 = has_hi ? s_f32_ld_g(gen_addr((int5){kb + 1, nb, 0, 0, 0}, w_scale)) : 0.0f;
            for (int j = 0; j < cm; ++j) {
              const minifloat256 xj = v_f8_ld_tnsr_b((int5){k0, m0 + j, 0, 0, 0}, x_fp8);
              const float sx0 = s_f32_ld_g(gen_addr((int5){kb, m0 + j, 0, 0, 0}, x_scale));
              const float sx1 = has_hi ? s_f32_ld_g(gen_addr((int5){kb + 1, m0 + j, 0, 0, 0}, x_scale)) : 0.0f;
              const float256 p = v_f8_mac_acc32_b(wv, xj, z256, 0);
              const float64 s64 = (p.v1 + p.v2) + (p.v3 + p.v4);
              const float64 scv = make_dg01_dg23_f32(sx0 * sw0, sx1 * sw1);
              if (j == 0) a0 = v_f32_mac_b(s64, scv, a0, 0);
              else if (j == 1) a1 = v_f32_mac_b(s64, scv, a1, 0);
              else if (j == 2) a2 = v_f32_mac_b(s64, scv, a2, 0);
              else a3 = v_f32_mac_b(s64, scv, a3, 0);
            }
          }
          const float64 r0 = v_f32_reduce_nolut_add(a0);
          const float64 r1 = (cm > 1) ? v_f32_reduce_nolut_add(a1) : (float64)0.0f;
          const float64 r2 = (cm > 2) ? v_f32_reduce_nolut_add(a2) : (float64)0.0f;
          const float64 r3 = (cm > 3) ? v_f32_reduce_nolut_add(a3) : (float64)0.0f;
          if (i < 64) {
            const unsigned li = (unsigned)i;
            out0_lo = v_f32_sel_eq_u32_b(lanes, li, r0, out0_lo);
            if (cm > 1) out1_lo = v_f32_sel_eq_u32_b(lanes, li, r1, out1_lo);
            if (cm > 2) out2_lo = v_f32_sel_eq_u32_b(lanes, li, r2, out2_lo);
            if (cm > 3) out3_lo = v_f32_sel_eq_u32_b(lanes, li, r3, out3_lo);
          } else {
            const unsigned hi = (unsigned)(i - 64);
            out0_hi = v_f32_sel_eq_u32_b(lanes, hi, r0, out0_hi);
            if (cm > 1) out1_hi = v_f32_sel_eq_u32_b(lanes, hi, r1, out1_hi);
            if (cm > 2) out2_hi = v_f32_sel_eq_u32_b(lanes, hi, r2, out2_hi);
            if (cm > 3) out3_hi = v_f32_sel_eq_u32_b(lanes, hi, r3, out3_hi);
          }
        }
        epilogue_store_128(bias, residual, out_bf16, n0, m0 + 0, valid_n, flags, out0_lo, out0_hi);
        if (cm > 1) epilogue_store_128(bias, residual, out_bf16, n0, m0 + 1, valid_n, flags, out1_lo, out1_hi);
        if (cm > 2) epilogue_store_128(bias, residual, out_bf16, n0, m0 + 2, valid_n, flags, out2_lo, out2_hi);
        if (cm > 3) epilogue_store_128(bias, residual, out_bf16, n0, m0 + 3, valid_n, flags, out3_lo, out3_hi);
      }
    }
  }
}
