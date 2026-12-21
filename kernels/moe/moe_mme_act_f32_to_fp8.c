// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT fused dequant-scale + gated activation + per-row dynamic FP8_143 quantizer
// for Zero-BF16 Hybrid MME (shared across MXFP4 & BlockFP8_128):
//   Inputs : chunk_gu      {2*I, rows} FP32 (raw FP8 MME accumulators)
//            chunk_x_scale {1,   rows} FP32 (< 0.0f sentinel for padding slots -> fast zero exit!)
//            chunk_cs13    {2*I, B}    FP32 (per-column normal FP32 col_scale, shared MXFP4/FP8)
//   Outputs: chunk_act_fp8 {I,   rows} FP8_143 (single-rounding IEEE-143 RHNE)
//            chunk_act_sc  {1,   rows} FP32
// Uses 4-way VPU-interleaved base-2 Estrin SiLU (2-step NR < 1e-6) + 32 KiB VLM row cache!
#include "tpc_moe_n128_mac.h"

typedef struct {
  float64 v0, v1, v2, v3;
} tpc_f32_4x64_t;

// 4-way interleaved base-2 Estrin degree-5 SiLU(g) + 2-step NR (< 1e-6 accuracy, 0 LUT!).
// Returning silu(g) before loading `u` keeps u0..u3 out of VRF during SiLU -> 0 inner spills!
static inline tpc_f32_4x64_t tpc_silu4_only_fp8(
    float64 g0, float64 g1, float64 g2, float64 g3) {
  const float64 neg_log2e = (float64)(-1.4426950408889634f);
  const float64 t_lo = (float64)(-126.0f);
  const float64 t_hi = (float64)126.0f;
  const float64 one  = (float64)1.0f;

  float64 t0 = v_f32_min_b(v_f32_max_b(g0 * neg_log2e, t_lo), t_hi);
  float64 t1 = v_f32_min_b(v_f32_max_b(g1 * neg_log2e, t_lo), t_hi);
  float64 t2 = v_f32_min_b(v_f32_max_b(g2 * neg_log2e, t_lo), t_hi);
  float64 t3 = v_f32_min_b(v_f32_max_b(g3 * neg_log2e, t_lo), t_hi);

  int64 n0 = v_convert_f32_to_i32_b(t0, SW_RHNE);
  int64 n1 = v_convert_f32_to_i32_b(t1, SW_RHNE);
  int64 n2 = v_convert_f32_to_i32_b(t2, SW_RHNE);
  int64 n3 = v_convert_f32_to_i32_b(t3, SW_RHNE);

  float64 f0 = t0 - v_convert_i32_to_f32_b(n0, SW_RHNE);
  float64 f1 = t1 - v_convert_i32_to_f32_b(n1, SW_RHNE);
  float64 f2 = t2 - v_convert_i32_to_f32_b(n2, SW_RHNE);
  float64 f3 = t3 - v_convert_i32_to_f32_b(n3, SW_RHNE);

  n0 = v_i32_shl_b(n0 + (int64)127, 23);
  n1 = v_i32_shl_b(n1 + (int64)127, 23);
  n2 = v_i32_shl_b(n2 + (int64)127, 23);
  n3 = v_i32_shl_b(n3 + (int64)127, 23);

  float64 s0 = f0 * f0, s1 = f1 * f1, s2 = f2 * f2, s3 = f3 * f3;
  float64 a0 = v_f32_mac_b(f0, 1.321867248e-03f, 9.671697938e-03f, 0);
  float64 a1 = v_f32_mac_b(f1, 1.321867248e-03f, 9.671697938e-03f, 0);
  float64 a2 = v_f32_mac_b(f2, 1.321867248e-03f, 9.671697938e-03f, 0);
  float64 a3 = v_f32_mac_b(f3, 1.321867248e-03f, 9.671697938e-03f, 0);
  float64 b0 = v_f32_mac_b(f0, 5.550892952e-02f, 2.402223800e-01f, 0);
  float64 b1 = v_f32_mac_b(f1, 5.550892952e-02f, 2.402223800e-01f, 0);
  float64 b2 = v_f32_mac_b(f2, 5.550892952e-02f, 2.402223800e-01f, 0);
  float64 b3 = v_f32_mac_b(f3, 5.550892952e-02f, 2.402223800e-01f, 0);
  float64 p0 = v_f32_mac_b(f0, 6.931468559e-01f, one, 0);
  float64 p1 = v_f32_mac_b(f1, 6.931468559e-01f, one, 0);
  float64 p2 = v_f32_mac_b(f2, 6.931468559e-01f, one, 0);
  float64 p3 = v_f32_mac_b(f3, 6.931468559e-01f, one, 0);
  b0 = v_f32_mac_b(s0, a0, b0, 0); b1 = v_f32_mac_b(s1, a1, b1, 0);
  b2 = v_f32_mac_b(s2, a2, b2, 0); b3 = v_f32_mac_b(s3, a3, b3, 0);
  p0 = v_f32_mac_b(s0, b0, p0, 0); p1 = v_f32_mac_b(s1, b1, p1, 0);
  p2 = v_f32_mac_b(s2, b2, p2, 0); p3 = v_f32_mac_b(s3, b3, p3, 0);

  float64 d0 = v_f32_mac_b(p0, (float64)n0, one, 0);
  float64 d1 = v_f32_mac_b(p1, (float64)n1, one, 0);
  float64 d2 = v_f32_mac_b(p2, (float64)n2, one, 0);
  float64 d3 = v_f32_mac_b(p3, (float64)n3, one, 0);

  const int64 magic = (int64)0x7EF311C3;
  const float64 two = (float64)2.0f;
  float64 inv0 = (float64)(magic - (int64)d0);
  float64 inv1 = (float64)(magic - (int64)d1);
  float64 inv2 = (float64)(magic - (int64)d2);
  float64 inv3 = (float64)(magic - (int64)d3);

  inv0 = inv0 * (two - d0 * inv0); inv1 = inv1 * (two - d1 * inv1);
  inv2 = inv2 * (two - d2 * inv2); inv3 = inv3 * (two - d3 * inv3);
  inv0 = inv0 * (two - d0 * inv0); inv1 = inv1 * (two - d1 * inv1);
  inv2 = inv2 * (two - d2 * inv2); inv3 = inv3 * (two - d3 * inv3);

  tpc_f32_4x64_t res;
  res.v0 = g0 * inv0;
  res.v1 = g1 * inv1;
  res.v2 = g2 * inv2;
  res.v3 = g3 * inv3;
  return res;
}

static inline void tpc_store_fp8_quad(tensor dst, int col, int row,
                                      float64 y0, float64 y1, float64 y2, float64 y3,
                                      float64 inv_s) {
  v_f8_st_tnsr((int5){col, row, 0, 0, 0}, dst,
               tpc_pack_f32x4_pow2_to_f8_256(y0, y1, y2, y3, inv_s));
}

void main(tensor chunk_gu, tensor chunk_x_scale, tensor chunk_cs13, tensor mme_tile_exp,
          tensor chunk_act_fp8, tensor chunk_act_scale,
          int act_mode, float clamp_limit, int mme_cap, int v_start) {
  const int v_max = get_dim_size(mme_tile_exp, 0) - 2;
  const int v_used = s_i32_ld_g(gen_addr((int5){v_max + 1, 0, 0, 0, 0}, mme_tile_exp));
  if (v_start >= v_used) return;
  const int I = get_dim_size(chunk_act_fp8, 0);
  const int raw_rows = get_dim_size(chunk_act_fp8, 1);
  const int rows = s_i32_min(raw_rows, (v_used - v_start) * mme_cap);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();
  const int fast_silu = (act_mode == 0);
  const int has_clamp = (clamp_limit > 0.0f);
  const float64 v_lim = (float64)clamp_limit;
  const float64 v_nlim = (float64)(-clamp_limit);

  float64 y_buf[128];

  int b_cur = 0;
  int rem_r = beg[0];
  while (rem_r >= mme_cap) {
    rem_r -= mme_cap;
    b_cur += 1;
  }

  for (int r = beg[0]; r < end[0]; ++r) {
    if (r >= rows) break;
    const int b = b_cur;
    rem_r += 1;
    if (rem_r >= mme_cap) {
      rem_r = 0;
      b_cur += 1;
    }

    const float x_sc_s = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, chunk_x_scale));
    if (x_sc_s < 0.0f) {
      // Unused padding row / empty virtual tile (-1.0f sentinel): scatter never reads padding
      // rows from chunk_dn or chunk_act_scale -> instant skip with 0 wasted HBM/SRAM writes!
      continue;
    }

    const float64 x_sc = (float64)x_sc_s;
    // When x_sc_s in {0} U [1e-25, 1e25], (d * x_sc) * col_scale CANNOT overflow or DAZ-underflow
    // for ANY FP8 MME dot product d and ANY normal FP32 col_scale in [2^-126, FLT_MAX] (2 ops!).
    // Extreme activation scales (e.g. x = 2^122) fall back to split-exponent scaling automatically.
    const int safe_xsc = (x_sc_s == 0.0f) || (x_sc_s >= 1.0e-25f && x_sc_s <= 1.0e25f);
    float64 vmax0 = 0.0f, vmax1 = 0.0f, vmax2 = 0.0f, vmax3 = 0.0f;

    if (I <= 8192) {
      int n_vec = 0;
      int c = 0;
      if (fast_silu && safe_xsc) {
        #pragma clang loop unroll(disable)
        for (; c + 256 <= I; c += 256) {
          const float64 rg0 = v_f32_ld_tnsr_b((int5){c,       r, 0, 0, 0}, chunk_gu);
          const float64 rg1 = v_f32_ld_tnsr_b((int5){c + 64,  r, 0, 0, 0}, chunk_gu);
          const float64 rg2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, chunk_gu);
          const float64 rg3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, chunk_gu);
          const float64 cg0 = v_f32_ld_tnsr_b((int5){c,       b, 0, 0, 0}, chunk_cs13);
          const float64 cg1 = v_f32_ld_tnsr_b((int5){c + 64,  b, 0, 0, 0}, chunk_cs13);
          const float64 cg2 = v_f32_ld_tnsr_b((int5){c + 128, b, 0, 0, 0}, chunk_cs13);
          const float64 cg3 = v_f32_ld_tnsr_b((int5){c + 192, b, 0, 0, 0}, chunk_cs13);
          float64 g0 = (rg0 * x_sc) * cg0;
          float64 g1 = (rg1 * x_sc) * cg1;
          float64 g2 = (rg2 * x_sc) * cg2;
          float64 g3 = (rg3 * x_sc) * cg3;
          if (has_clamp) {
            g0 = v_f32_min_b(g0, v_lim);
            g1 = v_f32_min_b(g1, v_lim);
            g2 = v_f32_min_b(g2, v_lim);
            g3 = v_f32_min_b(g3, v_lim);
          }

          tpc_f32_4x64_t sg = tpc_silu4_only_fp8(g0, g1, g2, g3);

          const float64 ru0 = v_f32_ld_tnsr_b((int5){I + c,       r, 0, 0, 0}, chunk_gu);
          const float64 ru1 = v_f32_ld_tnsr_b((int5){I + c + 64,  r, 0, 0, 0}, chunk_gu);
          const float64 ru2 = v_f32_ld_tnsr_b((int5){I + c + 128, r, 0, 0, 0}, chunk_gu);
          const float64 ru3 = v_f32_ld_tnsr_b((int5){I + c + 192, r, 0, 0, 0}, chunk_gu);
          const float64 cu0 = v_f32_ld_tnsr_b((int5){I + c,       b, 0, 0, 0}, chunk_cs13);
          const float64 cu1 = v_f32_ld_tnsr_b((int5){I + c + 64,  b, 0, 0, 0}, chunk_cs13);
          const float64 cu2 = v_f32_ld_tnsr_b((int5){I + c + 128, b, 0, 0, 0}, chunk_cs13);
          const float64 cu3 = v_f32_ld_tnsr_b((int5){I + c + 192, b, 0, 0, 0}, chunk_cs13);
          float64 u0 = (ru0 * x_sc) * cu0;
          float64 u1 = (ru1 * x_sc) * cu1;
          float64 u2 = (ru2 * x_sc) * cu2;
          float64 u3 = (ru3 * x_sc) * cu3;
          if (has_clamp) {
            u0 = v_f32_min_b(v_f32_max_b(u0, v_nlim), v_lim);
            u1 = v_f32_min_b(v_f32_max_b(u1, v_nlim), v_lim);
            u2 = v_f32_min_b(v_f32_max_b(u2, v_nlim), v_lim);
            u3 = v_f32_min_b(v_f32_max_b(u3, v_nlim), v_lim);
          }
          const float64 y0 = sg.v0 * u0;
          const float64 y1 = sg.v1 * u1;
          const float64 y2 = sg.v2 * u2;
          const float64 y3 = sg.v3 * u3;

          y_buf[n_vec]     = y0;
          y_buf[n_vec + 1] = y1;
          y_buf[n_vec + 2] = y2;
          y_buf[n_vec + 3] = y3;
          vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y0));
          vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(y1));
          vmax2 = v_f32_max_b(vmax2, v_f32_abs_b(y2));
          vmax3 = v_f32_max_b(vmax3, v_f32_abs_b(y3));
          n_vec += 4;
        }
      }
      for (; c < I; c += 64) {
        const int valid = s_i32_min(64, I - c);
        const float64 g = tpc_split_scale_mul_f32(
            v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, chunk_gu),
            x_sc, v_f32_ld_tnsr_b((int5){c, b, 0, 0, 0}, chunk_cs13));
        const float64 u = tpc_split_scale_mul_f32(
            v_f32_ld_tnsr_b((int5){I + c, r, 0, 0, 0}, chunk_gu),
            x_sc, v_f32_ld_tnsr_b((int5){I + c, b, 0, 0, 0}, chunk_cs13));
        float64 y = tpc_moe_gated_act_vec(g, u, act_mode, clamp_limit);
        if (valid < 64) y = v_f32_sel_less_i32_b(lane, valid, y, 0.0f);
        y_buf[n_vec++] = y;
        vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y));
      }

      const float64 row_max = v_f32_reduce_nolut_max(
          v_f32_max_b(v_f32_max_b(vmax0, vmax1), v_f32_max_b(vmax2, vmax3)));
      const float128 sc = tpc_fp8_pow2_scale_240(row_max);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, chunk_act_scale, sc.v1);

      int q = 0;
      for (int co = 0; co < I; co += 256) {
        const float64 y0 = y_buf[q];
        const float64 y1 = (q + 1 < n_vec) ? y_buf[q + 1] : (float64)0.0f;
        const float64 y2 = (q + 2 < n_vec) ? y_buf[q + 2] : (float64)0.0f;
        const float64 y3 = (q + 3 < n_vec) ? y_buf[q + 3] : (float64)0.0f;
        tpc_store_fp8_quad(chunk_act_fp8, co, r, y0, y1, y2, y3, sc.v2);
        q += 4;
      }
    } else {
      for (int c = 0; c < I; c += 64) {
        const int valid = s_i32_min(64, I - c);
        const float64 g = tpc_split_scale_mul_f32(
            v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, chunk_gu),
            x_sc, v_f32_ld_tnsr_b((int5){c, b, 0, 0, 0}, chunk_cs13));
        const float64 u = tpc_split_scale_mul_f32(
            v_f32_ld_tnsr_b((int5){I + c, r, 0, 0, 0}, chunk_gu),
            x_sc, v_f32_ld_tnsr_b((int5){I + c, b, 0, 0, 0}, chunk_cs13));
        float64 y = tpc_moe_gated_act_vec(g, u, act_mode, clamp_limit);
        if (valid < 64) y = v_f32_sel_less_i32_b(lane, valid, y, 0.0f);
        vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y));
      }
      const float64 row_max = v_f32_reduce_nolut_max(vmax0);
      const float128 sc = tpc_fp8_pow2_scale_240(row_max);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, chunk_act_scale, sc.v1);

      for (int c = 0; c < I; c += 256) {
        float64 ys[4] = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
        for (int k = 0; k < 4; ++k) {
          const int col = c + (k << 6);
          if (col >= I) break;
          const int valid = s_i32_min(64, I - col);
          const float64 g = tpc_split_scale_mul_f32(
              v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, chunk_gu),
              x_sc, v_f32_ld_tnsr_b((int5){col, b, 0, 0, 0}, chunk_cs13));
          const float64 u = tpc_split_scale_mul_f32(
              v_f32_ld_tnsr_b((int5){I + col, r, 0, 0, 0}, chunk_gu),
              x_sc, v_f32_ld_tnsr_b((int5){I + col, b, 0, 0, 0}, chunk_cs13));
          float64 y = tpc_moe_gated_act_vec(g, u, act_mode, clamp_limit);
          if (valid < 64) y = v_f32_sel_less_i32_b(lane, valid, y, 0.0f);
          ys[k] = y;
        }
        tpc_store_fp8_quad(chunk_act_fp8, c, r, ys[0], ys[1], ys[2], ys[3], sc.v2);
      }
    }
  }
}
