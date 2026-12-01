// SPDX-License-Identifier: Apache-2.0
// Hardware LUT_256 + v_bf16_mac_acc32_b MoE Gate+Up + Gated Activation kernel
// for canonical {2*I, K/2, E} MXFP4 weights and {2*I, K/32, E} E8M0 scales.
// Uses division-free 1D 24-core cyclic scheduling over (g, ib256) with zero VRF spills.
#include "tpc_mxfp4_lut.h"

static inline float64 load_rw(tensor group_meta, tensor topk_weights,
                              int g, int m, int tok_off, int slot_off, int pre_weight) {
  if (!pre_weight) return 1.0f;
  const int tok = s_i32_ld_g(gen_addr((int5){tok_off + m, g, 0, 0, 0}, group_meta));
  const int sl = s_i32_ld_g(gen_addr((int5){slot_off + m, g, 0, 0, 0}, group_meta));
  return v_f32_ld_g(gen_addr((int5){sl, tok, 0, 0, 0}, topk_weights));
}

#define SAVE_256(arr, off, a, b)   \
  do {                             \
    (arr)[(off) + 0] = (a).v1;     \
    (arr)[(off) + 1] = (a).v2;     \
    (arr)[(off) + 2] = (b).v1;     \
    (arr)[(off) + 3] = (b).v2;     \
  } while (0)

void main(tensor x, tensor w13, tensor w13_scale, tensor lut,
          tensor group_meta, tensor topk_weights, tensor inter_act,
          int act_mode, float clamp_limit, int pre_weight,
          int num_workers, int step_g, int step_ib) {
  const int compact = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
  const int active_groups =
      s_i32_ld_g(gen_addr((int5){compact ? 63 : 15, 0, 0, 0, 0}, group_meta));
  if (active_groups <= 0) return;

  set_lut_256(lut);
  const int hidden = get_dim_size(x, 0);
  const int n13 = get_dim_size(w13, 0);
  const int inter = n13 >> 1;
  const int n_ib = (inter + 255) >> 8;
  const int tok_off = compact ? 4 : 2;
  const int slot_off = compact ? 20 : 6;
  (void)num_workers;
  // 8 KiB gu_save ([0..15]=gate, [16..31]=up) + 1 KiB y_tmp = 9 KiB VLM
  // (<= 16 KiB LUT VLM limit per P-TPC-03), touched ONLY in projection epilogues.
  float64 gu_save[32];
  float64 y_tmp[4];
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int tid = begin[0]; tid < end[0]; ++tid) {
    int g = 0;
    int ib = tid;
    while (ib >= n_ib) {
      ib -= n_ib;
      ++g;
    }
    while (g < active_groups) {
      const int le = s_i32_ld_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta));
      const int i0 = ib << 8;
      if (le >= 0 && i0 < inter) {
        const int cnt = s_i32_ld_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta));
        const int row_base =
            compact ? s_i32_ld_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta)) : (g << 2);
        const int valid_i = s_i32_min(256, inter - i0);
        const int step = (valid_i == 256) ? 4 : 1;
        const int nq = (valid_i > 128) ? 4 : 2;

        for (int mb = 0; mb < cnt; mb += step) {
          const int sub = s_i32_min(step, cnt - mb);
          if (valid_i == 256 && sub == 1) {
            const int ta = s_i32_ld_g(gen_addr((int5){tok_off + mb, g, 0, 0, 0}, group_meta));
            tpc_mxfp4_2x256_t gu = tpc_mxfp4_proj2x256_cnt1(
                x, w13, w13_scale, le, i0, inter + i0, hidden, ta);
            SAVE_256(gu_save, 0, gu.g0, gu.g1);
            SAVE_256(gu_save, 16, gu.u0, gu.u1);
          } else if (valid_i < 256) {
            const int ta = s_i32_ld_g(gen_addr((int5){tok_off + mb, g, 0, 0, 0}, group_meta));
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 2; ++p) {
              tpc_mxfp4_256_t v = tpc_mxfp4_proj1x256_tail_cnt1(
                  x, w13, w13_scale, le, p ? (inter + i0) : i0, valid_i, hidden, ta);
              SAVE_256(gu_save, p << 4, v.v0, v.v1);
            }
          } else if (sub == 2) {
            const int ta = s_i32_ld_g(gen_addr((int5){tok_off + mb, g, 0, 0, 0}, group_meta));
            const int tb =
                s_i32_ld_g(gen_addr((int5){tok_off + mb + 1, g, 0, 0, 0}, group_meta));
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 2; ++p) {
              tpc_mxfp4_256x2_t v = tpc_mxfp4_proj1x256_cnt2(
                  x, w13, w13_scale, le, p ? (inter + i0) : i0, hidden, ta, tb);
              const int base = p << 4;
              SAVE_256(gu_save, base + 0, v.t0_0, v.t0_1);
              SAVE_256(gu_save, base + 4, v.t1_0, v.t1_1);
            }
          } else {
            const int ta = s_i32_ld_g(gen_addr((int5){tok_off + mb, g, 0, 0, 0}, group_meta));
            const int tb =
                s_i32_ld_g(gen_addr((int5){tok_off + mb + 1, g, 0, 0, 0}, group_meta));
            const int tc =
                s_i32_ld_g(gen_addr((int5){tok_off + mb + 2, g, 0, 0, 0}, group_meta));
            const int td = (sub > 3)
                               ? s_i32_ld_g(gen_addr((int5){tok_off + mb + 3, g, 0, 0, 0},
                                                     group_meta))
                               : tc;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 2; ++p) {
              tpc_mxfp4_256x4_t v = tpc_mxfp4_proj1x256_cnt4(
                  x, w13, w13_scale, le, p ? (inter + i0) : i0, hidden, ta, tb, tc, td);
              const int base = p << 4;
              SAVE_256(gu_save, base + 0, v.t0_0, v.t0_1);
              SAVE_256(gu_save, base + 4, v.t1_0, v.t1_1);
              SAVE_256(gu_save, base + 8, v.t2_0, v.t2_1);
              SAVE_256(gu_save, base + 12, v.t3_0, v.t3_1);
            }
          }

          #pragma clang loop unroll(disable)
          for (int m = 0; m < sub; ++m) {
            float64 rwm =
                load_rw(group_meta, topk_weights, g, mb + m, tok_off, slot_off, pre_weight);
            #pragma clang loop unroll(disable)
            for (int c = 0; c < nq; ++c) {
              y_tmp[c] = tpc_mxfp4_gated_act(gu_save[4 * m + c], gu_save[16 + 4 * m + c],
                                             act_mode, clamp_limit, rwm, pre_weight);
            }
            float128 y0 = {y_tmp[0], y_tmp[1]};
            float128 y1 = (valid_i > 128) ? (float128){y_tmp[2], y_tmp[3]} : (float128){0};
            tpc_mxfp4_store_bf16_256(inter_act, i0, row_base + mb + m, valid_i, y0, y1);
          }
        }
      }
      g += step_g;
      ib += step_ib;
      if (ib >= n_ib) {
        ib -= n_ib;
        ++g;
      }
    }
  }
}
