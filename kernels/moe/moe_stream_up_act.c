// SPDX-License-Identifier: Apache-2.0
// 24-core cyclic MoE up-projection + gated activation (BF16 N-128 & Block-FP8 N-256).
// Uses ib-outer, active_groups-inner scheduling so partial tail tiles (e.g. I=640 ib=2)
// balance across cores instead of stacking two full tiles onto core 0.
#include "tpc_moe_n128_mac.h"

void main(tensor x,
#if MOE_QUANT_MODE == 2
          tensor x_scale,
#endif
          tensor w13, tensor w13_scale, tensor group_meta, tensor inter_act,
#if MOE_QUANT_MODE == 2
          tensor inter_scale,
#endif
          int act_mode, float clamp_limit, int num_workers) {
  const tensor x_f32 = x;
  const int H = get_dim_size(x_f32, 0);
#if MOE_QUANT_MODE == 2
  // w13_scale is always 3D {2*I, H/32, E} (w13 may be 4D {128, N13/256, H, E} when I%256==0).
  const int inter = get_dim_size(w13_scale, 0) >> 1;
  const int w13_is_4d = (get_dim_size(w13, 0) == 128) && (inter > 128);
#else
  const int inter = get_dim_size(w13, 0) >> 1;
#endif
  const int max_groups = get_dim_size(group_meta, 1);

  const int compact_layout = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
  const int raw_groups = s_i32_ld_g(gen_addr((int5){compact_layout ? 63 : 15, 0, 0, 0, 0},
                                             group_meta));
  const int active_groups = s_i32_min(max_groups, raw_groups);
  if (active_groups <= 0) return;

#if MOE_QUANT_MODE == 0
  const int n_ib = (inter + 127) >> 7;
  // 4 KiB VLM buffer for a 4-token micro-batch (gate[0..3][0..1], up[0..3][0..1]).
  float64 gu_save[16];
#else
  const int n_ib = (inter + 255) >> 8;
  // 8 KiB VLM buffer for a 4-token micro-batch (gate[0..3][0..3], up[0..3][0..3]).
  float64 gu_save[32];
#endif

  const int total_tasks = active_groups * n_ib;
  const int5 beg = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int w_end = beg[0] + sz[0];

  for (int wid = beg[0]; wid < w_end; ++wid) {
    int ib = 0;
    int g = wid;
    while (g >= active_groups) {
      g -= active_groups;
      ib += 1;
    }

    for (int task = wid; task < total_tasks; task += num_workers) {
      const int le = s_i32_ld_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta));
      const int cnt_total = s_i32_ld_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta));
      if (le >= 0 && cnt_total > 0) {
        const int row_base = compact_layout
                                 ? s_i32_ld_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta))
                                 : (g << 2);
        const int tok_off = compact_layout ? 4 : 2;
        const int m_limit = compact_layout ? cnt_total : s_i32_min(4, cnt_total);

#if MOE_QUANT_MODE == 0
        const int i0 = ib << 7;
        const int valid_i = s_i32_min(128, inter - i0);
        const int ng = i0;
        const int nu = inter + i0;
        const int n_chunks = (valid_i + 63) >> 6;

        #pragma clang loop unroll(disable)
        for (int m_base = 0; m_base < m_limit; m_base += 4) {
          const int cnt = s_i32_min(4, m_limit - m_base);
          int toks[4];
          for (int m = 0; m < cnt; ++m) {
            toks[m] = s_i32_ld_g(gen_addr((int5){tok_off + m_base + m, g, 0, 0, 0}, group_meta));
          }
          for (int m = cnt; m < 4; ++m) toks[m] = toks[cnt - 1];

          if (valid_i == 128 && cnt == 1) {
            tpc_moe_2x128_t gu = tpc_moe_bf16_proj2x128_cnt1(x_f32, w13, le, ng, nu, H, toks[0]);
            gu_save[0] = gu.g.v1; gu_save[1] = gu.g.v2;
            gu_save[8] = gu.u.v1; gu_save[9] = gu.u.v2;
          } else if (valid_i == 128 && cnt == 2) {
            tpc_moe_128x4_t gu = tpc_moe_bf16_proj2x128_cnt2(
                x_f32, w13, le, ng, nu, H, toks[0], toks[1]);
            gu_save[0] = gu.t0.v1; gu_save[1] = gu.t0.v2;
            gu_save[2] = gu.t1.v1; gu_save[3] = gu.t1.v2;
            gu_save[8] = gu.t2.v1; gu_save[9] = gu.t2.v2;
            gu_save[10] = gu.t3.v1; gu_save[11] = gu.t3.v2;
          } else if (valid_i == 128) {
            tpc_moe_128x4_t pg = tpc_moe_bf16_proj1x128_cnt4(
                x_f32, w13, le, ng, H, toks[0], toks[1], toks[2], toks[3]);
            gu_save[0] = pg.t0.v1; gu_save[1] = pg.t0.v2;
            gu_save[2] = pg.t1.v1; gu_save[3] = pg.t1.v2;
            gu_save[4] = pg.t2.v1; gu_save[5] = pg.t2.v2;
            gu_save[6] = pg.t3.v1; gu_save[7] = pg.t3.v2;
            tpc_moe_128x4_t pu = tpc_moe_bf16_proj1x128_cnt4(
                x_f32, w13, le, nu, H, toks[0], toks[1], toks[2], toks[3]);
            gu_save[8]  = pu.t0.v1; gu_save[9]  = pu.t0.v2;
            gu_save[10] = pu.t1.v1; gu_save[11] = pu.t1.v2;
            gu_save[12] = pu.t2.v1; gu_save[13] = pu.t2.v2;
            gu_save[14] = pu.t3.v1; gu_save[15] = pu.t3.v2;
          } else {
            #pragma clang loop unroll(disable)
            for (int m = 0; m < cnt; ++m) {
              float128 pg = tpc_moe_bf16_proj1x128_partial_cnt1(
                  x_f32, w13, le, ng, valid_i, H, toks[m]);
              float128 pu = tpc_moe_bf16_proj1x128_partial_cnt1(
                  x_f32, w13, le, nu, valid_i, H, toks[m]);
              gu_save[m * 2 + 0] = pg.v1; gu_save[m * 2 + 1] = pg.v2;
              gu_save[8 + m * 2 + 0] = pu.v1; gu_save[8 + m * 2 + 1] = pu.v2;
            }
          }

          #pragma clang loop unroll(disable)
          for (int m = 0; m < cnt; ++m) {
            const int row = row_base + m_base + m;
            #pragma clang loop unroll(disable)
            for (int c = 0; c < n_chunks; ++c) {
              float64 y = tpc_moe_gated_act_vec(gu_save[m * 2 + c], gu_save[8 + m * 2 + c],
                                                act_mode, clamp_limit);
              v_f32_st_tnsr((int5){i0 + (c << 6), row, 0, 0, 0}, inter_act, y);
            }
          }
        }
#else
        const int i0 = ib << 8;
        const int valid_i = s_i32_min(256, inter - i0);
        const int ng = i0;
        const int nu = inter + i0;
#if MOE_QUANT_MODE == 2
        const int fast_full256 = (valid_i == 256) && w13_is_4d;
#else
        const int fast_full256 = (valid_i == 256) && ((inter & 127) == 0);
        const int fast_half128 = (valid_i == 128) && ((inter & 127) == 0);
#endif
        const int n_chunks = (valid_i + 63) >> 6;

        #pragma clang loop unroll(disable)
        for (int m_base = 0; m_base < m_limit; m_base += 4) {
          const int cnt = s_i32_min(4, m_limit - m_base);
          int toks[4];
          for (int m = 0; m < cnt; ++m) {
            toks[m] = s_i32_ld_g(gen_addr((int5){tok_off + m_base + m, g, 0, 0, 0}, group_meta));
          }
          for (int m = cnt; m < 4; ++m) toks[m] = toks[cnt - 1];

          if (fast_full256 && cnt == 1) {
#if MOE_QUANT_MODE == 2
            // Call zero-spill 1x256 cnt1 twice (x_fp8 is 2 KiB in SRAM; saturates 1.1 TB/s Load roof!).
            tpc_moe_256_t pg = tpc_mxfp4_proj1x256_cnt1(
                x_f32, x_scale, w13, w13_scale, le, ng, H, toks[0], 1);
            gu_save[0] = pg.v0.v1; gu_save[1] = pg.v0.v2;
            gu_save[2] = pg.v1.v1; gu_save[3] = pg.v1.v2;
            tpc_moe_256_t pu = tpc_mxfp4_proj1x256_cnt1(
                x_f32, x_scale, w13, w13_scale, le, nu, H, toks[0], 1);
            gu_save[16] = pu.v0.v1; gu_save[17] = pu.v0.v2;
            gu_save[18] = pu.v1.v1; gu_save[19] = pu.v1.v2;
#else
            tpc_moe_2x256_t gu = tpc_moe_proj2x256_cnt1(
                x_f32, w13, w13_scale, le, ng, nu, H, toks[0]);
            gu_save[0] = gu.g0.v1; gu_save[1] = gu.g0.v2;
            gu_save[2] = gu.g1.v1; gu_save[3] = gu.g1.v2;
            gu_save[16] = gu.u0.v1; gu_save[17] = gu.u0.v2;
            gu_save[18] = gu.u1.v1; gu_save[19] = gu.u1.v2;
#endif
#if MOE_QUANT_MODE == 1
          } else if (fast_half128 && cnt == 1) {
            tpc_moe_2x128_t gu = tpc_moe_fp8_proj2x128_cnt1(
                x_f32, w13, w13_scale, le, ng, nu, H, toks[0]);
            gu_save[0] = gu.g.v1; gu_save[1] = gu.g.v2;
            gu_save[16] = gu.u.v1; gu_save[17] = gu.u.v2;
#endif
          } else if (fast_full256 && cnt == 2) {
#if MOE_QUANT_MODE == 2
            tpc_moe_256x2_t pg = tpc_mxfp4_proj1x256_cnt2(
                x_f32, x_scale, w13, w13_scale, le, ng, H, toks[0], toks[1], 1);
            gu_save[0] = pg.t0_0.v1; gu_save[1] = pg.t0_0.v2;
            gu_save[2] = pg.t0_1.v1; gu_save[3] = pg.t0_1.v2;
            gu_save[4] = pg.t1_0.v1; gu_save[5] = pg.t1_0.v2;
            gu_save[6] = pg.t1_1.v1; gu_save[7] = pg.t1_1.v2;
            tpc_moe_256x2_t pu = tpc_mxfp4_proj1x256_cnt2(
                x_f32, x_scale, w13, w13_scale, le, nu, H, toks[0], toks[1], 1);
            gu_save[16] = pu.t0_0.v1; gu_save[17] = pu.t0_0.v2;
            gu_save[18] = pu.t0_1.v1; gu_save[19] = pu.t0_1.v2;
            gu_save[20] = pu.t1_0.v1; gu_save[21] = pu.t1_0.v2;
            gu_save[22] = pu.t1_1.v1; gu_save[23] = pu.t1_1.v2;
#else
            tpc_moe_256x2_t pg = tpc_moe_proj1x256_cnt2(
                x_f32, w13, w13_scale, le, ng, H, toks[0], toks[1]);
            gu_save[0] = pg.t0_0.v1; gu_save[1] = pg.t0_0.v2;
            gu_save[2] = pg.t0_1.v1; gu_save[3] = pg.t0_1.v2;
            gu_save[4] = pg.t1_0.v1; gu_save[5] = pg.t1_0.v2;
            gu_save[6] = pg.t1_1.v1; gu_save[7] = pg.t1_1.v2;
            tpc_moe_256x2_t pu = tpc_moe_proj1x256_cnt2(
                x_f32, w13, w13_scale, le, nu, H, toks[0], toks[1]);
            gu_save[16] = pu.t0_0.v1; gu_save[17] = pu.t0_0.v2;
            gu_save[18] = pu.t0_1.v1; gu_save[19] = pu.t0_1.v2;
            gu_save[20] = pu.t1_0.v1; gu_save[21] = pu.t1_0.v2;
            gu_save[22] = pu.t1_1.v1; gu_save[23] = pu.t1_1.v2;
#endif
          } else if (fast_full256) {
#if MOE_QUANT_MODE == 2
            tpc_moe_256x4_t pg = tpc_mxfp4_proj1x256_cnt4(
                x_f32, x_scale, w13, w13_scale, le, ng, H, toks[0], toks[1], toks[2], toks[3], 1);
            gu_save[0]  = pg.t0_0.v1; gu_save[1]  = pg.t0_0.v2;
            gu_save[2]  = pg.t0_1.v1; gu_save[3]  = pg.t0_1.v2;
            gu_save[4]  = pg.t1_0.v1; gu_save[5]  = pg.t1_0.v2;
            gu_save[6]  = pg.t1_1.v1; gu_save[7]  = pg.t1_1.v2;
            gu_save[8]  = pg.t2_0.v1; gu_save[9]  = pg.t2_0.v2;
            gu_save[10] = pg.t2_1.v1; gu_save[11] = pg.t2_1.v2;
            gu_save[12] = pg.t3_0.v1; gu_save[13] = pg.t3_0.v2;
            gu_save[14] = pg.t3_1.v1; gu_save[15] = pg.t3_1.v2;
            tpc_moe_256x4_t pu = tpc_mxfp4_proj1x256_cnt4(
                x_f32, x_scale, w13, w13_scale, le, nu, H, toks[0], toks[1], toks[2], toks[3], 1);
            gu_save[16] = pu.t0_0.v1; gu_save[17] = pu.t0_0.v2;
            gu_save[18] = pu.t0_1.v1; gu_save[19] = pu.t0_1.v2;
            gu_save[20] = pu.t1_0.v1; gu_save[21] = pu.t1_0.v2;
            gu_save[22] = pu.t1_1.v1; gu_save[23] = pu.t1_1.v2;
            gu_save[24] = pu.t2_0.v1; gu_save[25] = pu.t2_0.v2;
            gu_save[26] = pu.t2_1.v1; gu_save[27] = pu.t2_1.v2;
            gu_save[28] = pu.t3_0.v1; gu_save[29] = pu.t3_0.v2;
            gu_save[30] = pu.t3_1.v1; gu_save[31] = pu.t3_1.v2;
#else
            tpc_moe_256x4_t pg = tpc_moe_proj1x256_cnt4(
                x_f32, w13, w13_scale, le, ng, H, toks[0], toks[1], toks[2], toks[3]);
            gu_save[0]  = pg.t0_0.v1; gu_save[1]  = pg.t0_0.v2;
            gu_save[2]  = pg.t0_1.v1; gu_save[3]  = pg.t0_1.v2;
            gu_save[4]  = pg.t1_0.v1; gu_save[5]  = pg.t1_0.v2;
            gu_save[6]  = pg.t1_1.v1; gu_save[7]  = pg.t1_1.v2;
            gu_save[8]  = pg.t2_0.v1; gu_save[9]  = pg.t2_0.v2;
            gu_save[10] = pg.t2_1.v1; gu_save[11] = pg.t2_1.v2;
            gu_save[12] = pg.t3_0.v1; gu_save[13] = pg.t3_0.v2;
            gu_save[14] = pg.t3_1.v1; gu_save[15] = pg.t3_1.v2;
            tpc_moe_256x4_t pu = tpc_moe_proj1x256_cnt4(
                x_f32, w13, w13_scale, le, nu, H, toks[0], toks[1], toks[2], toks[3]);
            gu_save[16] = pu.t0_0.v1; gu_save[17] = pu.t0_0.v2;
            gu_save[18] = pu.t0_1.v1; gu_save[19] = pu.t0_1.v2;
            gu_save[20] = pu.t1_0.v1; gu_save[21] = pu.t1_0.v2;
            gu_save[22] = pu.t1_1.v1; gu_save[23] = pu.t1_1.v2;
            gu_save[24] = pu.t2_0.v1; gu_save[25] = pu.t2_0.v2;
            gu_save[26] = pu.t2_1.v1; gu_save[27] = pu.t2_1.v2;
            gu_save[28] = pu.t3_0.v1; gu_save[29] = pu.t3_0.v2;
            gu_save[30] = pu.t3_1.v1; gu_save[31] = pu.t3_1.v2;
#endif
          } else {
            #pragma clang loop unroll(disable)
            for (int m = 0; m < cnt; ++m) {
#if MOE_QUANT_MODE == 2
              tpc_moe_256_t pg = tpc_mxfp4_proj1x256_3d_cnt1(
                  x_f32, x_scale, w13, w13_scale, le, ng, H, toks[m], 1);
              gu_save[m * 4 + 0] = pg.v0.v1; gu_save[m * 4 + 1] = pg.v0.v2;
              gu_save[m * 4 + 2] = pg.v1.v1; gu_save[m * 4 + 3] = pg.v1.v2;
              tpc_moe_256_t pu = tpc_mxfp4_proj1x256_3d_cnt1(
                  x_f32, x_scale, w13, w13_scale, le, nu, H, toks[m], 1);
              gu_save[16 + m * 4 + 0] = pu.v0.v1; gu_save[16 + m * 4 + 1] = pu.v0.v2;
              gu_save[16 + m * 4 + 2] = pu.v1.v1; gu_save[16 + m * 4 + 3] = pu.v1.v2;
#else
              tpc_moe_256_t pg = tpc_moe_proj1x256_tail_cnt1(
                  x_f32, w13, w13_scale, le, ng, valid_i, H, toks[m]);
              gu_save[m * 4 + 0] = pg.v0.v1; gu_save[m * 4 + 1] = pg.v0.v2;
              gu_save[m * 4 + 2] = pg.v1.v1; gu_save[m * 4 + 3] = pg.v1.v2;
              tpc_moe_256_t pu = tpc_moe_proj1x256_tail_cnt1(
                  x_f32, w13, w13_scale, le, nu, valid_i, H, toks[m]);
              gu_save[16 + m * 4 + 0] = pu.v0.v1; gu_save[16 + m * 4 + 1] = pu.v0.v2;
              gu_save[16 + m * 4 + 2] = pu.v1.v1; gu_save[16 + m * 4 + 3] = pu.v1.v2;
#endif
            }
          }

          #pragma clang loop unroll(disable)
          for (int m = 0; m < cnt; ++m) {
            const int row = row_base + m_base + m;
#if MOE_QUANT_MODE == 2
            // Zero-BF16 MXFP4: quantize 256-col block directly to FP8_143 + per-block FP32 scale!
            const float64 y0 = tpc_moe_gated_act_vec(
                gu_save[m * 4 + 0], gu_save[16 + m * 4 + 0], act_mode, clamp_limit);
            const float64 y1 = (n_chunks > 1)
                ? tpc_moe_gated_act_vec(gu_save[m * 4 + 1], gu_save[16 + m * 4 + 1],
                                        act_mode, clamp_limit)
                : (float64)0.0f;
            const float64 y2 = (n_chunks > 2)
                ? tpc_moe_gated_act_vec(gu_save[m * 4 + 2], gu_save[16 + m * 4 + 2],
                                        act_mode, clamp_limit)
                : (float64)0.0f;
            const float64 y3 = (n_chunks > 3)
                ? tpc_moe_gated_act_vec(gu_save[m * 4 + 3], gu_save[16 + m * 4 + 3],
                                        act_mode, clamp_limit)
                : (float64)0.0f;
            tpc_mxfp4_quant_store_fp8_256(inter_act, inter_scale, i0, ib, row, valid_i,
                                          y0, y1, y2, y3);
#else
            #pragma clang loop unroll(disable)
            for (int c = 0; c < n_chunks; ++c) {
              float64 y = tpc_moe_gated_act_vec(gu_save[m * 4 + c], gu_save[16 + m * 4 + c],
                                                act_mode, clamp_limit);
              v_f32_st_tnsr((int5){i0 + (c << 6), row, 0, 0, 0}, inter_act, y);
            }
#endif
          }
        }
#endif
      }

      g += num_workers;
      while (g >= active_groups) {
        g -= active_groups;
        ib += 1;
      }
    }
  }
}
