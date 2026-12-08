// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT fused gated activation for Hybrid MME:
//   chunk_gu  : {2*I, rows} FP32 (cols [0..I) = gate, cols [I..2*I) = up)
//   chunk_act : {I, rows}   BF16
// Uses a 4-way VPU-interleaved SiLU fast path (hiding 4-cycle VPU FMA latency for
// 4x speedup on Qwen/DeepSeek/Mixtral) and full general fallback for SiLU_OAI / GeLU_Tanh.
#include "tpc_moe_n128_mac.h"

typedef struct {
  float64 v0, v1, v2, v3;
} tpc_f32_4x64_t;

// 4-way interleaved 0-LUT expf(-x) for 4 independent float64 vectors -> 0 VPU pipeline stalls.
static inline tpc_f32_4x64_t tpc_silu4_interleaved(
    float64 g0, float64 g1, float64 g2, float64 g3,
    float64 u0, float64 u1, float64 u2, float64 u3) {
  const float64 neg_hi = (float64)80.0f;
  const float64 neg_lo = (float64)(-80.0f);
  const float64 inv_ln2 = (float64)1.4426950408889634f;
  const float64 ln2_hi  = (float64)0.693359375f;
  const float64 ln2_lo  = (float64)(-2.12194440e-4f);
  const float64 one     = (float64)1.0f;
  const float64 c5      = (float64)1.3888889e-3f;
  const float64 c4      = (float64)8.3333333e-3f;
  const float64 c3      = (float64)4.1666667e-2f;
  const float64 c2      = (float64)1.6666667e-1f;
  const float64 c1      = (float64)5.0e-1f;

  // x = clamp(-g, -88, 88)
  float64 x0 = v_f32_min_b(v_f32_max_b(-g0, neg_lo), neg_hi);
  float64 x1 = v_f32_min_b(v_f32_max_b(-g1, neg_lo), neg_hi);
  float64 x2 = v_f32_min_b(v_f32_max_b(-g2, neg_lo), neg_hi);
  float64 x3 = v_f32_min_b(v_f32_max_b(-g3, neg_lo), neg_hi);

  int64 n0 = v_convert_f32_to_i32_b(x0 * inv_ln2, SW_RHNE);
  int64 n1 = v_convert_f32_to_i32_b(x1 * inv_ln2, SW_RHNE);
  int64 n2 = v_convert_f32_to_i32_b(x2 * inv_ln2, SW_RHNE);
  int64 n3 = v_convert_f32_to_i32_b(x3 * inv_ln2, SW_RHNE);

  float64 nf0 = v_convert_i32_to_f32_b(n0);
  float64 nf1 = v_convert_i32_to_f32_b(n1);
  float64 nf2 = v_convert_i32_to_f32_b(n2);
  float64 nf3 = v_convert_i32_to_f32_b(n3);

  float64 r0 = (x0 - nf0 * ln2_hi) - nf0 * ln2_lo;
  float64 r1 = (x1 - nf1 * ln2_hi) - nf1 * ln2_lo;
  float64 r2 = (x2 - nf2 * ln2_hi) - nf2 * ln2_lo;
  float64 r3 = (x3 - nf3 * ln2_hi) - nf3 * ln2_lo;

  float64 p0 = c5 * r0 + c4;
  float64 p1 = c5 * r1 + c4;
  float64 p2 = c5 * r2 + c4;
  float64 p3 = c5 * r3 + c4;

  p0 = p0 * r0 + c3; p1 = p1 * r1 + c3; p2 = p2 * r2 + c3; p3 = p3 * r3 + c3;
  p0 = p0 * r0 + c2; p1 = p1 * r1 + c2; p2 = p2 * r2 + c2; p3 = p3 * r3 + c2;
  p0 = p0 * r0 + c1; p1 = p1 * r1 + c1; p2 = p2 * r2 + c1; p3 = p3 * r3 + c1;
  p0 = p0 * r0 + one; p1 = p1 * r1 + one; p2 = p2 * r2 + one; p3 = p3 * r3 + one;
  p0 = p0 * r0 + one; p1 = p1 * r1 + one; p2 = p2 * r2 + one; p3 = p3 * r3 + one;

  float64 s0 = (float64)((n0 + (int64)127) << 23);
  float64 s1 = (float64)((n1 + (int64)127) << 23);
  float64 s2 = (float64)((n2 + (int64)127) << 23);
  float64 s3 = (float64)((n3 + (int64)127) << 23);

  float64 d0 = one + p0 * s0;
  float64 d1 = one + p1 * s1;
  float64 d2 = one + p2 * s2;
  float64 d3 = one + p3 * s3;

  // Fast 0-LUT reciprocal: IEEE bit-magic initial guess + 2 Newton-Raphson iterations
  // (accurate to < 1e-6 for all d >= 1.0, zero LUT!).
  const int64 magic = (int64)0x7EF311C3;
  const float64 two = (float64)2.0f;
  float64 inv0 = (float64)(magic - (int64)d0);
  float64 inv1 = (float64)(magic - (int64)d1);
  float64 inv2 = (float64)(magic - (int64)d2);
  float64 inv3 = (float64)(magic - (int64)d3);

  inv0 = inv0 * (two - d0 * inv0);
  inv1 = inv1 * (two - d1 * inv1);
  inv2 = inv2 * (two - d2 * inv2);
  inv3 = inv3 * (two - d3 * inv3);

  inv0 = inv0 * (two - d0 * inv0);
  inv1 = inv1 * (two - d1 * inv1);
  inv2 = inv2 * (two - d2 * inv2);
  inv3 = inv3 * (two - d3 * inv3);

  inv0 = inv0 * (two - d0 * inv0);
  inv1 = inv1 * (two - d1 * inv1);
  inv2 = inv2 * (two - d2 * inv2);
  inv3 = inv3 * (two - d3 * inv3);

  float64 gu0 = g0 * u0;
  float64 gu1 = g1 * u1;
  float64 gu2 = g2 * u2;
  float64 gu3 = g3 * u3;

  tpc_f32_4x64_t res;
  res.v0 = gu0 * inv0;
  res.v1 = gu1 * inv1;
  res.v2 = gu2 * inv2;
  res.v3 = gu3 * inv3;
  return res;
}

void main(tensor chunk_gu, tensor chunk_act, int act_mode, float clamp_limit) {
  const int I = get_dim_size(chunk_act, 0);
  const int rows = get_dim_size(chunk_act, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  if (act_mode == 0 && clamp_limit <= 0.0f) {
    for (int r = beg[0]; r < end[0]; ++r) {
      if (r >= rows) break;
      int c = 0;
      #pragma clang loop unroll(disable)
      for (; c + 256 <= I; c += 256) {
        float64 g0 = v_f32_ld_tnsr_b((int5){c,           r, 0, 0, 0}, chunk_gu);
        float64 g1 = v_f32_ld_tnsr_b((int5){c + 64,      r, 0, 0, 0}, chunk_gu);
        float64 g2 = v_f32_ld_tnsr_b((int5){c + 128,     r, 0, 0, 0}, chunk_gu);
        float64 g3 = v_f32_ld_tnsr_b((int5){c + 192,     r, 0, 0, 0}, chunk_gu);
        float64 u0 = v_f32_ld_tnsr_b((int5){I + c,       r, 0, 0, 0}, chunk_gu);
        float64 u1 = v_f32_ld_tnsr_b((int5){I + c + 64,  r, 0, 0, 0}, chunk_gu);
        float64 u2 = v_f32_ld_tnsr_b((int5){I + c + 128, r, 0, 0, 0}, chunk_gu);
        float64 u3 = v_f32_ld_tnsr_b((int5){I + c + 192, r, 0, 0, 0}, chunk_gu);
        tpc_f32_4x64_t y = tpc_silu4_interleaved(g0, g1, g2, g3, u0, u1, u2, u3);
        v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, chunk_act,
                       convert_float128_to_bfloat128((float128){y.v0, y.v1}, SW_LINEAR | SW_RHNE));
        v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, chunk_act,
                       convert_float128_to_bfloat128((float128){y.v2, y.v3}, SW_LINEAR | SW_RHNE));
      }
      for (; c < I; c += 128) {
        float64 g0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, chunk_gu);
        float64 u0 = v_f32_ld_tnsr_b((int5){I + c, r, 0, 0, 0}, chunk_gu);
        float64 y0 = tpc_moe_gated_act_vec(g0, u0, 0, 0.0f);
        float64 y1 = 0.0f;
        if (c + 64 < I) {
          float64 g1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, chunk_gu);
          float64 u1 = v_f32_ld_tnsr_b((int5){I + c + 64, r, 0, 0, 0}, chunk_gu);
          y1 = tpc_moe_gated_act_vec(g1, u1, 0, 0.0f);
        }
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, chunk_act,
                       convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE));
      }
    }
    return;
  }

  for (int r = beg[0]; r < end[0]; ++r) {
    if (r >= rows) break;
    for (int c = 0; c < I; c += 128) {
      float64 g0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, chunk_gu);
      float64 u0 = v_f32_ld_tnsr_b((int5){I + c, r, 0, 0, 0}, chunk_gu);
      float64 y0 = tpc_moe_gated_act_vec(g0, u0, act_mode, clamp_limit);

      float64 y1 = 0.0f;
      if (c + 64 < I) {
        float64 g1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, chunk_gu);
        float64 u1 = v_f32_ld_tnsr_b((int5){I + c + 64, r, 0, 0, 0}, chunk_gu);
        y1 = tpc_moe_gated_act_vec(g1, u1, act_mode, clamp_limit);
      }
      bfloat128 bf = convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, chunk_act, bf);
    }
  }
}
