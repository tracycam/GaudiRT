// SPDX-License-Identifier: Apache-2.0
// 24-core Zero-BF16, 0-LUT Block-FP8 128x128 -> SRAM FP8_143 rescaler + FP32 col_scale.
// Unifies BlockFP8_128 HybridMme onto the exact same 1B FP8_143 2-slot SRAM Ping-Pong,
// 24-core Virtual-Tile skew splitting, and FP32 col_scale pipeline as MXFP4!
//   - Inputs : w_fp8    {N, K, E_local}                      FP8_143
//              w_scale  {ceil(N/128), ceil(K/128), E_local}  FP32
//              tile_exp {E_local + 2}                        INT32 (v -> local expert le, or -1 skip)
//   - Outputs: w_sram   {N, K, v_count}                      FP8_143 (256B full-line HBM->SRAM)
//              col_sc   {N, v_count}                         FP32    (max_kb |w_scale[nb,kb,le]|)
#include "tpc_math_safe.h"

#define FP8_RESCALE_4(w0, w1, w2, w3, r_bf, dp, w_sram)                                      \
  do {                                                                                       \
    bfloat256 _b0 = v_convert_f8_to_bf16_all_b((w0));                                        \
    bfloat256 _b1 = v_convert_f8_to_bf16_all_b((w1));                                        \
    bfloat256 _b2 = v_convert_f8_to_bf16_all_b((w2));                                        \
    bfloat256 _b3 = v_convert_f8_to_bf16_all_b((w3));                                        \
    _b0.v1 = _b0.v1 * (r_bf); _b0.v2 = _b0.v2 * (r_bf);                                      \
    _b1.v1 = _b1.v1 * (r_bf); _b1.v2 = _b1.v2 * (r_bf);                                      \
    _b2.v1 = _b2.v1 * (r_bf); _b2.v2 = _b2.v2 * (r_bf);                                      \
    _b3.v1 = _b3.v1 * (r_bf); _b3.v2 = _b3.v2 * (r_bf);                                      \
    const minifloat256 _o0 = convert_bfloat256_to_minifloat256(_b0, SW_RHNE | SW_CLIP_FP);   \
    const minifloat256 _o1 = convert_bfloat256_to_minifloat256(_b1, SW_RHNE | SW_CLIP_FP);   \
    const minifloat256 _o2 = convert_bfloat256_to_minifloat256(_b2, SW_RHNE | SW_CLIP_FP);   \
    const minifloat256 _o3 = convert_bfloat256_to_minifloat256(_b3, SW_RHNE | SW_CLIP_FP);   \
    v_f8_st_tnsr((dp), (w_sram), _o0); (dp)[1] += 1;                                         \
    v_f8_st_tnsr((dp), (w_sram), _o1); (dp)[1] += 1;                                         \
    v_f8_st_tnsr((dp), (w_sram), _o2); (dp)[1] += 1;                                         \
    v_f8_st_tnsr((dp), (w_sram), _o3); (dp)[1] += 1;                                         \
  } while (0)

void main(tensor w_fp8, tensor w_scale, tensor tile_exp,
          tensor w_sram, tensor col_scale_out,
          int v_start, int v_count) {
  const int N = get_dim_size(w_sram, 0);
  const int K = get_dim_size(w_sram, 1);
  const int n_nb2 = (N + 255) >> 8;
  const int n_kb = (K + 127) >> 7;
  const int total_tiles = v_count * n_nb2;
  const int wid = get_index_space_offset()[0];
  const minifloat256 zero_f8 = (minifloat256)(minifloat)0.0f;

  for (int t = wid; t < total_tiles; t += 24) {
    int rem = t;
    int e_off = 0;
    while (rem >= n_nb2) {
      rem -= n_nb2;
      ++e_off;
    }
    const int nb2 = rem;
    const int nb0 = nb2 << 1;
    const int n0 = nb0 << 7;
    const int has_hi = (n0 + 128 < N);

    const int le = s_i32_ld_g(gen_addr((int5){v_start + e_off, 0, 0, 0, 0}, tile_exp));
    if (le < 0) continue;

    // Pass 1: find column-block peak |w_scale| along K (only 6..16 scalar loads per 128-col strip!).
    float smax0 = 0.0f;
    float smax1 = 0.0f;
    for (int kb = 0; kb < n_kb; ++kb) {
      const float s0 = s_f32_ld_g(gen_addr((int5){nb0, kb, le, 0, 0}, w_scale));
      const float a0 = (s0 < 0.0f) ? -s0 : s0;
      if (a0 > smax0) smax0 = a0;
      if (has_hi) {
        const float s1 = s_f32_ld_g(gen_addr((int5){nb0 + 1, kb, le, 0, 0}, w_scale));
        const float a1 = (s1 < 0.0f) ? -s1 : s1;
        if (a1 > smax1) smax1 = a1;
      }
    }

    // Store exact col_scale = smax (no 2x factor -> zero overflow even at smax = 2^127!).
    const float64 cs0 = (float64)smax0;
    v_f32_st_tnsr((int5){n0, e_off, 0, 0, 0}, col_scale_out, cs0);
    if (n0 + 64 < N) {
      v_f32_st_tnsr((int5){n0 + 64, e_off, 0, 0, 0}, col_scale_out, cs0);
    }
    if (has_hi) {
      const float64 cs1 = (float64)smax1;
      v_f32_st_tnsr((int5){n0 + 128, e_off, 0, 0, 0}, col_scale_out, cs1);
      if (n0 + 192 < N) {
        v_f32_st_tnsr((int5){n0 + 192, e_off, 0, 0, 0}, col_scale_out, cs1);
      }
    }

    // Power-of-2 pre-scale (0.25 when smax > 1.0) guarantees inv = 1 / (smax * pre) is ALWAYS
    // strictly normal FP32 even at smax = 2^127..FLT_MAX (preventing VPU DAZ flush on inv0/inv1!).
    const float pre0 = (smax0 > 1.0f) ? 0.25f : 1.0f;
    const float pre1 = (smax1 > 1.0f) ? 0.25f : 1.0f;
    const float64 inv0 = (smax0 > 0.0f) ? tpc_rcp_f32_safe((float64)(smax0 * pre0)) : (float64)0.0f;
    const float64 inv1 = (smax1 > 0.0f) ? tpc_rcp_f32_safe((float64)(smax1 * pre1)) : (float64)0.0f;

    // Pass 2: 2-phase Ping-Pong A/B software-pipelined full-256B rescale (hardware loop, 0 spills,
    // 100% HBM load latency hidden behind 16-op VPU convert+mul+pack + 4x SRAM stores!).
    int5 sp = {n0, 0, le, 0, 0};
    int5 dp = {n0, 0, e_off, 0, 0};
    for (int kb = 0; kb < n_kb; ++kb) {
      const int k0 = kb << 7;
      const int k_end = s_i32_min(K, k0 + 128);
      const int blk_k = k_end - k0;
      sp[1] = k0;
      dp[1] = k0;

      const float s0 = s_f32_ld_g(gen_addr((int5){nb0, kb, le, 0, 0}, w_scale));
      const float s1 = has_hi ? s_f32_ld_g(gen_addr((int5){nb0 + 1, kb, le, 0, 0}, w_scale)) : 0.0f;

      const int z0 = (smax0 == 0.0f || s0 == 0.0f);
      const int z1 = (!has_hi || smax1 == 0.0f || s1 == 0.0f);
      const int id0 = (smax0 > 0.0f && s0 == smax0);
      const int id1 = (!has_hi || (smax1 > 0.0f && s1 == smax1));

      if (z0 && z1) {
        if (blk_k == 128) {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 32; ++j) {
            v_f8_st_tnsr(dp, w_sram, zero_f8); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, zero_f8); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, zero_f8); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, zero_f8); dp[1] += 1;
          }
        } else {
          for (int k = 0; k < blk_k; ++k) {
            v_f8_st_tnsr(dp, w_sram, zero_f8); dp[1] += 1;
          }
        }
      } else if (id0 && id1) {
        if (blk_k == 128) {
          minifloat256 a0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          minifloat256 a1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          minifloat256 a2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          minifloat256 a3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 15; ++j) {
            const minifloat256 b0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            const minifloat256 b1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            const minifloat256 b2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            const minifloat256 b3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, a0); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, a1); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, a2); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, a3); dp[1] += 1;

            a0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            a1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            a2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            a3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, b0); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, b1); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, b2); dp[1] += 1;
            v_f8_st_tnsr(dp, w_sram, b3); dp[1] += 1;
          }
          const minifloat256 b0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          const minifloat256 b1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          const minifloat256 b2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          const minifloat256 b3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, a0); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, a1); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, a2); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, a3); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, b0); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, b1); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, b2); dp[1] += 1;
          v_f8_st_tnsr(dp, w_sram, b3); dp[1] += 1;
        } else {
          for (int k = 0; k < blk_k; ++k) {
            v_f8_st_tnsr(dp, w_sram, v_f8_ld_tnsr_b(sp, w_fp8));
            sp[1] += 1;
            dp[1] += 1;
          }
        }
      } else {
        // DG0..1 = (bf16)(s0 / smax0) for nb0 [0..127], DG2..3 = (bf16)(s1 / smax1) for nb1 [128..255].
        // v_convert_f8_to_bf16_all_b(raw) preserves DG0..1 / DG2..3 ownership across even(v1)/odd(v2),
        // and convert_bfloat256_to_minifloat256(bf, SW_RHNE | SW_CLIP_FP) is its exact 1-op inverse!
        const float64 r0_f32 = (float64)(s0 * pre0) * inv0;
        const float64 r1_f32 = (float64)(s1 * pre1) * inv1;
        const bfloat128 r_bf = convert_float128_to_bfloat128(
            (float128){r0_f32, r1_f32}, SW_LINEAR | SW_RHNE);

        if (blk_k == 128) {
          minifloat256 a0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          minifloat256 a1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          minifloat256 a2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          minifloat256 a3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;

          #pragma clang loop unroll(disable)
          for (int j = 0; j < 15; ++j) {
            const minifloat256 b0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            const minifloat256 b1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            const minifloat256 b2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            const minifloat256 b3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            FP8_RESCALE_4(a0, a1, a2, a3, r_bf, dp, w_sram);

            a0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            a1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            a2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            a3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            FP8_RESCALE_4(b0, b1, b2, b3, r_bf, dp, w_sram);
          }

          const minifloat256 b0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          const minifloat256 b1 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          const minifloat256 b2 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          const minifloat256 b3 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
          FP8_RESCALE_4(a0, a1, a2, a3, r_bf, dp, w_sram);
          FP8_RESCALE_4(b0, b1, b2, b3, r_bf, dp, w_sram);
        } else {
          for (int k = 0; k < blk_k; ++k) {
            const minifloat256 w0 = v_f8_ld_tnsr_b(sp, w_fp8); sp[1] += 1;
            bfloat256 b0 = v_convert_f8_to_bf16_all_b(w0);
            b0.v1 = b0.v1 * r_bf;
            b0.v2 = b0.v2 * r_bf;
            v_f8_st_tnsr(dp, w_sram, convert_bfloat256_to_minifloat256(b0, SW_RHNE | SW_CLIP_FP));
            dp[1] += 1;
          }
        }
      }
    }
  }
}
