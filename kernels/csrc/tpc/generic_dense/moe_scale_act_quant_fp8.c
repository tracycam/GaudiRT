// SPDX-License-Identifier: Apache-2.0
// Fused w13 dequant-scale + gated activation (SiLU / QuickGELU / GELU-tanh /
// DeepSeek clamped SwiGLU) + per-row dynamic IEEE-FP8 (E4M3 bias 7, max 240.0)
// quantization between w13 and w2 3D FP8 SRAM-MME batch_gemm nodes.
//
// Invariants:
// - 2D index space {chunk_mme, 1} with mapped width (axis 1) and row (axis 0) enables
//   full 24-core parallelism; tile = r >> p_shift eliminates integer division (p_cap pow2).
// - Skips empty tiles and padded slots exactly via cached per-tile valid_end =
//   (expert_tile_base[le] << p_shift) + sum_s stripe_counts[le, s].
// - Hoisted act_mode with 2-way interleaved pure-VPU exp/NR-rcp hides 4-cycle VPU latency
//   (0 SFU lookup, 0 div, 0 compiler VRF spills, specialFunctionUsed = 0).
// - Applies exact power-of-2 w13_col_exp in 128-wide BF16 before FP32 x_row_scale multiply,
//   eliminating u16->u32 linear unpack stalls in the hot loop.
// - Single-pass HBM read via 32 KiB VLM y_buf[128] for I <= 8192; two-pass fallback for
//   8192 < I <= 16384.
#include "tpc_mxfp4_lut.h"

static inline float64 reduce_max_f32_nolut(float64 x) {
  const uint64 lane_in_g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (lane_in_g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (lane_in_g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (lane_in_g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

typedef struct {
  float64 y0, y1;
} f32_pair_t;

// 2-way interleaved pure-VPU sigmoid(x) (0 LUTs, exact NaN/Inf safe, hides 4-cycle VPU latency).
static inline f32_pair_t sigmoid_f32_pair(float64 x0, float64 x1) {
  uint64 a0 = (uint64)x0 & 0x7fffffffu;
  uint64 a1 = (uint64)x1 & 0x7fffffffu;
  float64 nx0 = -(float64)a0;
  float64 nx1 = -(float64)a1;
  float64 e0, e1;
  TPC_EXP_NEG_F32_PAIR(nx0, nx1, e0, e1);
  e0 = v_f32_sel_less_f32_b(nx0, -87.33654475f, 0.0f, e0);
  e1 = v_f32_sel_less_f32_b(nx1, -87.33654475f, 0.0f, e1);
  // d0, d1 in [1.0f, 2.0f] -> 3-step interleaved NR rcp (< 1 ULP, no zero guard).
  float64 d0 = 1.0f + e0;
  float64 d1 = 1.0f + e1;
  float64 r0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d0);
  float64 r1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d1);
  r0 = v_f32_mac_b(r0, 1.0f - d0 * r0, r0, 0);
  r1 = v_f32_mac_b(r1, 1.0f - d1 * r1, r1, 0);
  r0 = v_f32_mac_b(r0, 1.0f - d0 * r0, r0, 0);
  r1 = v_f32_mac_b(r1, 1.0f - d1 * r1, r1, 0);
  r0 = v_f32_mac_b(r0, 1.0f - d0 * r0, r0, 0);
  r1 = v_f32_mac_b(r1, 1.0f - d1 * r1, r1, 0);
  float64 s0 = v_f32_sel_geq_f32_b(x0, 0.0f, r0, e0 * r0);
  float64 s1 = v_f32_sel_geq_f32_b(x1, 0.0f, r1, e1 * r1);
  f32_pair_t out;
  out.y0 = v_f32_sel_grt_u32_b(a0, 0x7f800000u, x0, s0);
  out.y1 = v_f32_sel_grt_u32_b(a1, 0x7f800000u, x1, s1);
  return out;
}

// Unified 2-way interleaved gated SiLU / QuickGELU / DeepSeek-clamped / OAI SwiGLU (act_mode 0, 1, 3, 4).
static inline f32_pair_t gated_silu_pair(float64 g0, float64 g1, float64 u0, float64 u1,
                                         float beta, int do_clamp, float clamp_limit,
                                         float up_bias) {
  if (do_clamp) {
    g0 = v_f32_min_b(g0, clamp_limit);
    g1 = v_f32_min_b(g1, clamp_limit);
    u0 = v_f32_min_b(v_f32_max_b(u0, -clamp_limit), clamp_limit);
    u1 = v_f32_min_b(v_f32_max_b(u1, -clamp_limit), clamp_limit);
  }
  f32_pair_t sig = sigmoid_f32_pair(g0 * beta, g1 * beta);
  f32_pair_t out;
  out.y0 = (g0 * sig.y0) * (u0 + up_bias);
  out.y1 = (g1 * sig.y1) * (u1 + up_bias);
  return out;
}

// Scale 128 BF16 elements by exact power-of-2 col_exp in BF16 (0 mantissa loss), then convert
// via 1-op all_lanes (interleaved even/odd, matched by convert_float128_to_bfloat128(..., SW_RHNE)
// on store -> zero unpack/mov_dg/pack overhead) and apply x_row_scale.
static inline f32_pair_t scale_bf16_128(bfloat128 b, ushort128 ce16, float64 x_sc) {
  bfloat128 sc = tpc_mxfp4_e8m0_bf16(ce16);
  float128 f = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(b, sc));
  f32_pair_t out;
  out.y0 = f.v1 * x_sc;
  out.y1 = f.v2 * x_sc;
  return out;
}

static inline void quant_store_quad(tensor act_fp8, int col, int row,
                                    float64 y0, float64 y1, float64 y2, float64 y3,
                                    float64 inv_scale) {
  bfloat128 b0 = convert_float128_to_bfloat128(
      (float128){y0 * inv_scale, y1 * inv_scale}, SW_RHNE);
  bfloat128 b1 = convert_float128_to_bfloat128(
      (float128){y2 * inv_scale, y3 * inv_scale}, SW_RHNE);
  v_f8_st_tnsr((int5){col, row, 0, 0, 0}, act_fp8,
               convert_bfloat256_to_minifloat256(
                   (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
}

static inline void quant_store_tail(tensor act_fp8, int col, int row, int valid_n,
                                    float64 y0, float64 y1, float64 y2, float64 y3,
                                    float64 inv_scale) {
  bfloat128 b0 = convert_float128_to_bfloat128(
      (float128){y0 * inv_scale, y1 * inv_scale}, SW_RHNE);
  bfloat128 b1 = convert_float128_to_bfloat128(
      (float128){y2 * inv_scale, y3 * inv_scale}, SW_RHNE);
  v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, act_fp8,
                       convert_bfloat256_to_minifloat256(
                           (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP),
                       (char)(valid_n - 1), 0);
}

void main(tensor h13_bf16, tensor x_row_scale, tensor pack_idx, tensor w13_col_exp,
          tensor tile_experts, tensor stripe_counts, tensor expert_tile_base,
          tensor act_fp8, tensor act_row_scale,
          int act_mode, float clamp_limit, int p_shift, int tile_offset) {
  const int inter = get_dim_size(act_fp8, 0);
  const int chunk_mme = get_dim_size(act_fp8, 1);
  const int num_tokens = get_dim_size(x_row_scale, 1);
  const int local_experts = get_dim_size(w13_col_exp, 1);
  const int num_stripes = get_dim_size(stripe_counts, 1);
  const int inter_256 = inter & ~255;
  const int tail_n = inter - inter_256;

  const float beta = (act_mode == 1 || act_mode == 4) ? 1.702f : 1.0f;
  const int do_clamp = ((act_mode == 3 || act_mode == 4) && clamp_limit > 0.0f) ? 1 : 0;
  const float up_bias = (act_mode == 4) ? 1.0f : 0.0f;

  // 32 KiB VLM row buffer (128 * 64 = 8192 FP32 elements); safe because 0 SFU LUTs are used.
  float64 y_buf[128];

  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int base_mme_row = tile_offset << p_shift;

  int prev_b = -1;
  int cached_le = -1;
  int cached_valid_end = 0;

  for (int r = begin[0]; r < end[0]; ++r) {
    if (r >= chunk_mme) continue;
    const int b = r >> p_shift;
    if (b != prev_b) {
      prev_b = b;
      cached_le = s_i32_ld_g(gen_addr((int5){tile_offset + b, 0, 0, 0, 0}, tile_experts));
      if (cached_le >= 0 && cached_le < local_experts) {
        const int vt0 = s_i32_ld_g(gen_addr((int5){cached_le, 0, 0, 0, 0}, expert_tile_base));
        int tot = 0;
        for (int s = 0; s < num_stripes; ++s) {
          tot += s_i32_ld_g(gen_addr((int5){cached_le, s, 0, 0, 0}, stripe_counts));
        }
        cached_valid_end = (vt0 << p_shift) + tot;
      } else {
        cached_valid_end = 0;
      }
    }

    const int mme_row = base_mme_row + r;
    const int le = cached_le;
    const int tok =
        (le >= 0 && le < local_experts && mme_row < cached_valid_end)
            ? s_i32_ld_g(gen_addr((int5){mme_row, 0, 0, 0, 0}, pack_idx))
            : -1;

    if (tok < 0 || tok >= num_tokens) {
      minifloat256 z = 0;
      for (int c = 0; c < inter_256; c += 256) {
        v_f8_st_tnsr((int5){c, r, 0, 0, 0}, act_fp8, z);
      }
      if (tail_n > 0) {
        v_f8_st_tnsr_partial((int5){inter_256, r, 0, 0, 0}, act_fp8, z, (char)(tail_n - 1), 0);
      }
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, act_row_scale, (float64)0.0f);
      continue;
    }

    const float64 x_sc = v_f32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, x_row_scale));
    float64 vmax0 = 0.0f;
    float64 vmax1 = 0.0f;

    if (inter <= 8192) {
      int q_base = 0;
      if (act_mode != 2) {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < inter_256; c += 256) {
          ushort256 cg = convert_uchar256_to_ushort256(
              v_u8_ld_tnsr_b((int5){c, le, 0, 0, 0}, w13_col_exp), SW_LINEAR);
          ushort256 cu = convert_uchar256_to_ushort256(
              v_u8_ld_tnsr_b((int5){inter + c, le, 0, 0, 0}, w13_col_exp), SW_LINEAR);
          #pragma clang loop unroll(disable)
          for (int h = 0; h < 2; ++h) {
            const int off = h << 7;
            bfloat128 bg = v_bf16_ld_tnsr_b((int5){c + off, r, 0, 0, 0}, h13_bf16);
            bfloat128 bu = v_bf16_ld_tnsr_b((int5){inter + c + off, r, 0, 0, 0}, h13_bf16);
            f32_pair_t gv = scale_bf16_128(bg, (h == 0) ? cg.v1 : cg.v2, x_sc);
            f32_pair_t uv = scale_bf16_128(bu, (h == 0) ? cu.v1 : cu.v2, x_sc);
            f32_pair_t y = gated_silu_pair(gv.y0, gv.y1, uv.y0, uv.y1, beta, do_clamp, clamp_limit, up_bias);
            y_buf[q_base] = y.y0;
            y_buf[q_base + 1] = y.y1;
            vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y.y0));
            vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(y.y1));
            q_base += 2;
          }
        }
        if (tail_n > 0) {
          const char cnt = (char)(tail_n - 1);
          ushort256 cg = convert_uchar256_to_ushort256(
              v_u8_ld_tnsr_partial_b((int5){inter_256, le, 0, 0, 0}, w13_col_exp, cnt, 0), SW_LINEAR);
          ushort256 cu = convert_uchar256_to_ushort256(
              v_u8_ld_tnsr_partial_b((int5){inter + inter_256, le, 0, 0, 0}, w13_col_exp, cnt, 0), SW_LINEAR);
          bfloat128 bg0 = (tail_n >= 128)
                              ? v_bf16_ld_tnsr_b((int5){inter_256, r, 0, 0, 0}, h13_bf16)
                              : v_bf16_ld_tnsr_partial_b((int5){inter_256, r, 0, 0, 0}, h13_bf16, cnt, 0);
          bfloat128 bu0 = (tail_n >= 128)
                              ? v_bf16_ld_tnsr_b((int5){inter + inter_256, r, 0, 0, 0}, h13_bf16)
                              : v_bf16_ld_tnsr_partial_b((int5){inter + inter_256, r, 0, 0, 0}, h13_bf16, cnt, 0);
          f32_pair_t gv0 = scale_bf16_128(bg0, cg.v1, x_sc);
          f32_pair_t uv0 = scale_bf16_128(bu0, cu.v1, x_sc);
          f32_pair_t y0 = gated_silu_pair(gv0.y0, gv0.y1, uv0.y0, uv0.y1, beta, do_clamp, clamp_limit, up_bias);
          y_buf[q_base] = y0.y0;
          y_buf[q_base + 1] = y0.y1;
          vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y0.y0));
          vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(y0.y1));
          if (tail_n > 128) {
            const char cnt2 = (char)(tail_n - 129);
            bfloat128 bg1 = v_bf16_ld_tnsr_partial_b((int5){inter_256 + 128, r, 0, 0, 0}, h13_bf16, cnt2, 0);
            bfloat128 bu1 = v_bf16_ld_tnsr_partial_b((int5){inter + inter_256 + 128, r, 0, 0, 0}, h13_bf16, cnt2, 0);
            f32_pair_t gv1 = scale_bf16_128(bg1, cg.v2, x_sc);
            f32_pair_t uv1 = scale_bf16_128(bu1, cu.v2, x_sc);
            f32_pair_t y1 = gated_silu_pair(gv1.y0, gv1.y1, uv1.y0, uv1.y1, beta, do_clamp, clamp_limit, up_bias);
            y_buf[q_base + 2] = y1.y0;
            y_buf[q_base + 3] = y1.y1;
            vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y1.y0));
            vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(y1.y1));
          }
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < inter; c += 128) {
          const int valid = s_i32_min(128, inter - c);
          const char cnt = (char)(valid - 1);
          bfloat128 bg = (valid == 128)
                             ? v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, h13_bf16)
                             : v_bf16_ld_tnsr_partial_b((int5){c, r, 0, 0, 0}, h13_bf16, cnt, 0);
          bfloat128 bu = (valid == 128)
                             ? v_bf16_ld_tnsr_b((int5){inter + c, r, 0, 0, 0}, h13_bf16)
                             : v_bf16_ld_tnsr_partial_b((int5){inter + c, r, 0, 0, 0}, h13_bf16, cnt, 0);
          ushort256 cg = convert_uchar256_to_ushort256(
              v_u8_ld_tnsr_partial_b((int5){c, le, 0, 0, 0}, w13_col_exp, cnt, 0), SW_LINEAR);
          ushort256 cu = convert_uchar256_to_ushort256(
              v_u8_ld_tnsr_partial_b((int5){inter + c, le, 0, 0, 0}, w13_col_exp, cnt, 0), SW_LINEAR);
          f32_pair_t gv = scale_bf16_128(bg, cg.v1, x_sc);
          f32_pair_t uv = scale_bf16_128(bu, cu.v1, x_sc);
          float64 y0 = tpc_mxfp4_gated_act(gv.y0, uv.y0, 2, 0.0f, 1.0f, 0);
          float64 y1 = tpc_mxfp4_gated_act(gv.y1, uv.y1, 2, 0.0f, 1.0f, 0);
          y_buf[q_base] = y0;
          y_buf[q_base + 1] = y1;
          vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y0));
          vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(y1));
          q_base += 2;
        }
      }

      const float64 row_max = reduce_max_f32_nolut(v_f32_max_b(vmax0, vmax1));
      const float64 scale = v_f32_sel_grt_f32_b(
          row_max, 0.0f, v_f32_max_b(row_max * (1.0f / 240.0f), 1.0e-30f), 0.0f);
      const float64 inv_scale = tpc_rcp_nonneg_f32(scale);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, act_row_scale, scale);

      int q_off = 0;
      for (int c = 0; c < inter_256; c += 256) {
        quant_store_quad(act_fp8, c, r, y_buf[q_off], y_buf[q_off + 1],
                         y_buf[q_off + 2], y_buf[q_off + 3], inv_scale);
        q_off += 4;
      }
      if (tail_n > 0) {
        float64 y0 = y_buf[q_off];
        float64 y1 = y_buf[q_off + 1];
        float64 y2 = (tail_n > 128) ? y_buf[q_off + 2] : (float64)0.0f;
        float64 y3 = (tail_n > 128) ? y_buf[q_off + 3] : (float64)0.0f;
        quant_store_tail(act_fp8, inter_256, r, tail_n, y0, y1, y2, y3, inv_scale);
      }
    } else {
      // Two-pass fallback for I > 8192 (up to 16384): zero extra VLM required.
      #pragma clang loop unroll(disable)
      for (int c = 0; c < inter; c += 128) {
        const int valid = s_i32_min(128, inter - c);
        const char cnt = (char)(valid - 1);
        bfloat128 bg = (valid == 128)
                           ? v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, h13_bf16)
                           : v_bf16_ld_tnsr_partial_b((int5){c, r, 0, 0, 0}, h13_bf16, cnt, 0);
        bfloat128 bu = (valid == 128)
                           ? v_bf16_ld_tnsr_b((int5){inter + c, r, 0, 0, 0}, h13_bf16)
                           : v_bf16_ld_tnsr_partial_b((int5){inter + c, r, 0, 0, 0}, h13_bf16, cnt, 0);
        ushort256 cg = convert_uchar256_to_ushort256(
            v_u8_ld_tnsr_partial_b((int5){c, le, 0, 0, 0}, w13_col_exp, cnt, 0), SW_LINEAR);
        ushort256 cu = convert_uchar256_to_ushort256(
            v_u8_ld_tnsr_partial_b((int5){inter + c, le, 0, 0, 0}, w13_col_exp, cnt, 0), SW_LINEAR);
        f32_pair_t gv = scale_bf16_128(bg, cg.v1, x_sc);
        f32_pair_t uv = scale_bf16_128(bu, cu.v1, x_sc);
        f32_pair_t y;
        if (act_mode != 2) {
          y = gated_silu_pair(gv.y0, gv.y1, uv.y0, uv.y1, beta, do_clamp, clamp_limit, up_bias);
        } else {
          y.y0 = tpc_mxfp4_gated_act(gv.y0, uv.y0, 2, 0.0f, 1.0f, 0);
          y.y1 = tpc_mxfp4_gated_act(gv.y1, uv.y1, 2, 0.0f, 1.0f, 0);
        }
        vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(y.y0));
        vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(y.y1));
      }
      const float64 row_max = reduce_max_f32_nolut(v_f32_max_b(vmax0, vmax1));
      const float64 scale = v_f32_sel_grt_f32_b(
          row_max, 0.0f, v_f32_max_b(row_max * (1.0f / 240.0f), 1.0e-30f), 0.0f);
      const float64 inv_scale = tpc_rcp_nonneg_f32(scale);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, act_row_scale, scale);

      #pragma clang loop unroll(disable)
      for (int c = 0; c < inter; c += 256) {
        const int valid = s_i32_min(256, inter - c);
        const char cnt = (char)(valid - 1);
        ushort256 cg = convert_uchar256_to_ushort256(
            (valid == 256) ? v_u8_ld_tnsr_b((int5){c, le, 0, 0, 0}, w13_col_exp)
                           : v_u8_ld_tnsr_partial_b((int5){c, le, 0, 0, 0}, w13_col_exp, cnt, 0),
            SW_LINEAR);
        ushort256 cu = convert_uchar256_to_ushort256(
            (valid == 256) ? v_u8_ld_tnsr_b((int5){inter + c, le, 0, 0, 0}, w13_col_exp)
                           : v_u8_ld_tnsr_partial_b((int5){inter + c, le, 0, 0, 0}, w13_col_exp, cnt, 0),
            SW_LINEAR);
        bfloat128 bg0 = (valid >= 128)
                            ? v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, h13_bf16)
                            : v_bf16_ld_tnsr_partial_b((int5){c, r, 0, 0, 0}, h13_bf16, cnt, 0);
        bfloat128 bu0 = (valid >= 128)
                            ? v_bf16_ld_tnsr_b((int5){inter + c, r, 0, 0, 0}, h13_bf16)
                            : v_bf16_ld_tnsr_partial_b((int5){inter + c, r, 0, 0, 0}, h13_bf16, cnt, 0);
        f32_pair_t gv0 = scale_bf16_128(bg0, cg.v1, x_sc);
        f32_pair_t uv0 = scale_bf16_128(bu0, cu.v1, x_sc);
        f32_pair_t p0;
        if (act_mode != 2) {
          p0 = gated_silu_pair(gv0.y0, gv0.y1, uv0.y0, uv0.y1, beta, do_clamp, clamp_limit, up_bias);
        } else {
          p0.y0 = tpc_mxfp4_gated_act(gv0.y0, uv0.y0, 2, 0.0f, 1.0f, 0);
          p0.y1 = tpc_mxfp4_gated_act(gv0.y1, uv0.y1, 2, 0.0f, 1.0f, 0);
        }
        float64 y2 = 0.0f, y3 = 0.0f;
        if (valid > 128) {
          const char cnt2 = (char)(valid - 129);
          bfloat128 bg1 = (valid == 256)
                              ? v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, h13_bf16)
                              : v_bf16_ld_tnsr_partial_b((int5){c + 128, r, 0, 0, 0}, h13_bf16, cnt2, 0);
          bfloat128 bu1 = (valid == 256)
                              ? v_bf16_ld_tnsr_b((int5){inter + c + 128, r, 0, 0, 0}, h13_bf16)
                              : v_bf16_ld_tnsr_partial_b((int5){inter + c + 128, r, 0, 0, 0}, h13_bf16, cnt2, 0);
          f32_pair_t gv1 = scale_bf16_128(bg1, cg.v2, x_sc);
          f32_pair_t uv1 = scale_bf16_128(bu1, cu.v2, x_sc);
          if (act_mode != 2) {
            f32_pair_t p1 = gated_silu_pair(gv1.y0, gv1.y1, uv1.y0, uv1.y1, beta, do_clamp, clamp_limit, up_bias);
            y2 = p1.y0;
            y3 = p1.y1;
          } else {
            y2 = tpc_mxfp4_gated_act(gv1.y0, uv1.y0, 2, 0.0f, 1.0f, 0);
            y3 = tpc_mxfp4_gated_act(gv1.y1, uv1.y1, 2, 0.0f, 1.0f, 0);
          }
        }
        if (valid == 256) {
          quant_store_quad(act_fp8, c, r, p0.y0, p0.y1, y2, y3, inv_scale);
        } else {
          quant_store_tail(act_fp8, c, r, valid, p0.y0, p0.y1, y2, y3, inv_scale);
        }
      }
    }
  }
}
