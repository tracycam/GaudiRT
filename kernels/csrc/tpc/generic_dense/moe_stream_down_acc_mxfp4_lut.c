// SPDX-License-Identifier: Apache-2.0
// Hardware LUT_256 + v_bf16_mac_acc32_b MoE Down-projection + optional routing
// weight scaling for canonical {H, I/2, E} MXFP4 weights and {H, I/32, E} E8M0 scales.
// Uses division-free 1D 24-core cyclic scheduling over (g, hb256) with zero VRF spills.
#include "tpc_mxfp4_lut.h"

static inline float64 load_post_rw(tensor group_meta, tensor topk_weights,
                                   int g, int m, int tok_off, int slot_off, int pre_weight) {
  if (pre_weight) return 1.0f;
  const int tok = s_i32_ld_g(gen_addr((int5){tok_off + m, g, 0, 0, 0}, group_meta));
  const int sl = s_i32_ld_g(gen_addr((int5){slot_off + m, g, 0, 0, 0}, group_meta));
  return v_f32_ld_g(gen_addr((int5){sl, tok, 0, 0, 0}, topk_weights));
}

static inline void store_down_row(tensor pair_out, int h0, int row, int valid_h,
                                  float128 d0, float128 d1, float64 rw, int pre_weight) {
  if (!pre_weight) {
    d0.v1 = d0.v1 * rw;
    d0.v2 = d0.v2 * rw;
    if (valid_h > 128) {
      d1.v1 = d1.v1 * rw;
      d1.v2 = d1.v2 * rw;
    }
  }
  tpc_mxfp4_store_f32_256(pair_out, h0, row, valid_h, d0, d1);
}

void main(tensor inter_act, tensor w2, tensor w2_scale, tensor lut,
          tensor group_meta, tensor topk_weights, tensor pair_out,
          int valid_inter, int pre_weight,
          int num_workers, int step_g, int step_hb) {
  const int compact = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
  const int active_groups =
      s_i32_ld_g(gen_addr((int5){compact ? 63 : 15, 0, 0, 0, 0}, group_meta));
  if (active_groups <= 0) return;

  set_lut_256(lut);
  const int hidden = get_dim_size(w2, 0);
  const int n_hb = (hidden + 255) >> 8;
  const int tok_off = compact ? 4 : 2;
  const int slot_off = compact ? 20 : 6;
  (void)num_workers;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int tid = begin[0]; tid < end[0]; ++tid) {
    int g = 0;
    int hb = tid;
    while (hb >= n_hb) {
      hb -= n_hb;
      ++g;
    }
    while (g < active_groups) {
      const int le = s_i32_ld_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta));
      const int h0 = hb << 8;
      if (le >= 0 && h0 < hidden) {
        const int cnt = s_i32_ld_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta));
        const int r0 =
            compact ? s_i32_ld_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta)) : (g << 2);
        const int valid_h = s_i32_min(256, hidden - h0);

        if (valid_h == 256) {
          for (int mb = 0; mb < cnt; mb += 4) {
            const int sub = s_i32_min(4, cnt - mb);
            const int rb = r0 + mb;
            if (sub == 1) {
              tpc_mxfp4_256_t d = tpc_mxfp4_proj1x256_cnt1(
                  inter_act, w2, w2_scale, le, h0, valid_inter, rb);
              float64 rw0 =
                  load_post_rw(group_meta, topk_weights, g, mb, tok_off, slot_off, pre_weight);
              store_down_row(pair_out, h0, rb, 256, d.v0, d.v1, rw0, pre_weight);
            } else if (sub == 2) {
              tpc_mxfp4_256x2_t d = tpc_mxfp4_proj1x256_cnt2(
                  inter_act, w2, w2_scale, le, h0, valid_inter, rb, rb + 1);
              float64 rw0 =
                  load_post_rw(group_meta, topk_weights, g, mb, tok_off, slot_off, pre_weight);
              store_down_row(pair_out, h0, rb, 256, d.t0_0, d.t0_1, rw0, pre_weight);
              float64 rw1 =
                  load_post_rw(group_meta, topk_weights, g, mb + 1, tok_off, slot_off, pre_weight);
              store_down_row(pair_out, h0, rb + 1, 256, d.t1_0, d.t1_1, rw1, pre_weight);
            } else {
              const int r3 = (sub > 3) ? (rb + 3) : (rb + 2);
              tpc_mxfp4_256x4_t d = tpc_mxfp4_proj1x256_cnt4(
                  inter_act, w2, w2_scale, le, h0, valid_inter, rb, rb + 1, rb + 2, r3);
              float64 rw0 =
                  load_post_rw(group_meta, topk_weights, g, mb, tok_off, slot_off, pre_weight);
              store_down_row(pair_out, h0, rb, 256, d.t0_0, d.t0_1, rw0, pre_weight);
              float64 rw1 =
                  load_post_rw(group_meta, topk_weights, g, mb + 1, tok_off, slot_off, pre_weight);
              store_down_row(pair_out, h0, rb + 1, 256, d.t1_0, d.t1_1, rw1, pre_weight);
              float64 rw2 =
                  load_post_rw(group_meta, topk_weights, g, mb + 2, tok_off, slot_off, pre_weight);
              store_down_row(pair_out, h0, rb + 2, 256, d.t2_0, d.t2_1, rw2, pre_weight);
              if (sub > 3) {
                float64 rw3 =
                    load_post_rw(group_meta, topk_weights, g, mb + 3, tok_off, slot_off, pre_weight);
                store_down_row(pair_out, h0, rb + 3, 256, d.t3_0, d.t3_1, rw3, pre_weight);
              }
            }
          }
        } else {
          for (int m = 0; m < cnt; ++m) {
            tpc_mxfp4_256_t d = tpc_mxfp4_proj1x256_tail_cnt1(
                inter_act, w2, w2_scale, le, h0, valid_h, valid_inter, r0 + m);
            float64 rwm = load_post_rw(group_meta, topk_weights, g, m, tok_off, slot_off, pre_weight);
            store_down_row(pair_out, h0, r0 + m, valid_h, d.v0, d.v1, rwm, pre_weight);
          }
        }
      }
      g += step_g;
      hb += step_hb;
      if (hb >= n_hb) {
        hb -= n_hb;
        ++g;
      }
    }
  }
}
