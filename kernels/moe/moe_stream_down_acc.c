// SPDX-License-Identifier: Apache-2.0
// 24-core cyclic N-256 MoE down-projection + routing weight scaling (BF16 & Block-FP8).
// Uses hb-outer, active_groups-inner scheduling for optimal 24-core balance across all T.
#include "tpc_moe_n128_mac.h"

static inline void tpc_moe_down_scale_store256(tensor pair_out, int h0, int row, int valid_h,
                                               float64 rw, float128 d0, float128 d1) {
  d0.v1 = d0.v1 * rw;
  d0.v2 = d0.v2 * rw;
  d1.v1 = d1.v1 * rw;
  d1.v2 = d1.v2 * rw;
  tpc_moe_store_f32_256(pair_out, h0, row, valid_h, d0, d1);
}

void main(tensor inter_act,
#if MOE_QUANT_MODE == 2
          tensor inter_scale,
#endif
          tensor w2, tensor w2_scale, tensor group_meta, tensor topk_weights,
          tensor pair_out, int valid_inter, int num_workers
#if MOE_QUANT_MODE == 2
          , int max_split_k, int max_pairs
#endif
          ) {
  const tensor topk_w = topk_weights;
#if MOE_QUANT_MODE == 2
  // w2_scale is always 3D {H, I/32, E}; w2 is 4D {128, H/256, I, E} iff H >= 512 && H % 512 == 0.
  const int H = get_dim_size(w2_scale, 0);
  const int w2_is_4d = (get_dim_size(w2, 0) == 128) && ((H & 511) == 0) && (H >= 512);
#else
  const int H = get_dim_size(w2, 0);
#endif
  const int max_groups = get_dim_size(group_meta, 1);

  const int compact_layout = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
  const int raw_groups = s_i32_ld_g(gen_addr((int5){compact_layout ? 63 : 15, 0, 0, 0, 0},
                                             group_meta));
  const int active_groups = s_i32_min(max_groups, raw_groups);
  if (active_groups <= 0) return;

  const int n_hb = (H + 255) >> 8;
#if MOE_QUANT_MODE == 2
  const int use_512 = w2_is_4d;
  const int n_blk = use_512 ? (n_hb >> 1) : n_hb;
  const int k_groups = valid_inter >> 5;
  const int split_k = use_512
      ? tpc_moe_choose_split_k(active_groups * n_blk, k_groups, max_split_k, num_workers)
      : 1;
  const int per_g = n_blk * split_k;
  const int total_tasks = active_groups * per_g;
#else
  const int total_tasks = active_groups * n_hb;
#endif
  const int5 beg = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int w_end = beg[0] + sz[0];

  for (int wid = beg[0]; wid < w_end; ++wid) {
#if MOE_QUANT_MODE == 2
    int g = 0;
    int rem = wid;
    while (rem >= per_g) {
      rem -= per_g;
      g += 1;
    }
    int hb = 0;
    int ks = rem;
    while (ks >= split_k) {
      ks -= split_k;
      hb += 1;
    }
#else
    int hb = 0;
    int g = wid;
    while (g >= active_groups) {
      g -= active_groups;
      hb += 1;
    }
#endif

    for (int task = wid; task < total_tasks; task += num_workers) {
      const int le = s_i32_ld_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta));
      const int cnt_total = s_i32_ld_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta));
      if (le >= 0 && cnt_total > 0) {
#if MOE_QUANT_MODE == 2
        const int h0 = use_512 ? (hb << 9) : (hb << 8);
        const int kg_beg = (ks * k_groups) / split_k;
        const int kg_end = ((ks + 1) * k_groups) / split_k;
        const int slice_row_off = ks * max_pairs;
#else
        const int h0 = hb << 8;
#endif
        const int valid_h = s_i32_min(256, H - h0);
        const int row_base = compact_layout
                                 ? s_i32_ld_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta))
                                 : (g << 2);
        const int tok_off = compact_layout ? 4 : 2;
        const int slot_off = compact_layout ? 20 : 6;
        const int m_limit = compact_layout ? cnt_total : s_i32_min(4, cnt_total);

#if MOE_QUANT_MODE == 2
        const int m_step = use_512 ? 2 : 4;
#else
        const int m_step = 4;
#endif
        #pragma clang loop unroll(disable)
        for (int m_base = 0; m_base < m_limit; m_base += m_step) {
          const int cnt = s_i32_min(m_step, m_limit - m_base);
          int rows[4];
          float64 rws[4];
          for (int m = 0; m < cnt; ++m) {
            const int tk = s_i32_ld_g(gen_addr((int5){tok_off + m_base + m, g, 0, 0, 0}, group_meta));
            const int sl = s_i32_ld_g(gen_addr((int5){slot_off + m_base + m, g, 0, 0, 0}, group_meta));
            rows[m] = row_base + m_base + m;
            rws[m] = v_f32_ld_g(gen_addr((int5){sl, tk, 0, 0, 0}, topk_w));
          }
          for (int m = cnt; m < 4; ++m) rows[m] = rows[cnt - 1];

#if MOE_QUANT_MODE == 2
          if (use_512) {
            const int out_r0 = rows[0] + slice_row_off;
            if (cnt == 1) {
              tpc_moe_512_t d = tpc_mxfp4_proj1x512_cnt1_krange(
                  inter_act, inter_scale, w2, w2_scale, le, h0, kg_beg, kg_end, rows[0], 0);
              tpc_moe_down_scale_store256(pair_out, h0,       out_r0, 256, rws[0], d.lo.v0, d.lo.v1);
              tpc_moe_down_scale_store256(pair_out, h0 + 256, out_r0, 256, rws[0], d.hi.v0, d.hi.v1);
            } else {
              const int out_r1 = rows[1] + slice_row_off;
              tpc_moe_512x2_t d = tpc_mxfp4_proj1x512_cnt2_krange(
                  inter_act, inter_scale, w2, w2_scale, le, h0, kg_beg, kg_end, rows[0], rows[1], 0);
              tpc_moe_down_scale_store256(pair_out, h0,       out_r0, 256, rws[0], d.lo.t0_0, d.lo.t0_1);
              tpc_moe_down_scale_store256(pair_out, h0,       out_r1, 256, rws[1], d.lo.t1_0, d.lo.t1_1);
              tpc_moe_down_scale_store256(pair_out, h0 + 256, out_r0, 256, rws[0], d.hi.t0_0, d.hi.t0_1);
              tpc_moe_down_scale_store256(pair_out, h0 + 256, out_r1, 256, rws[1], d.hi.t1_0, d.hi.t1_1);
            }
          } else {
            #pragma clang loop unroll(disable)
            for (int m = 0; m < cnt; ++m) {
              tpc_moe_256_t d = tpc_mxfp4_proj1x256_3d_cnt1(
                  inter_act, inter_scale, w2, w2_scale, le, h0, valid_inter, rows[m], 0);
              tpc_moe_down_scale_store256(pair_out, h0, rows[m], valid_h, rws[m], d.v0, d.v1);
            }
          }
#else
          const int fast_h256 = (valid_h == 256);
          if (fast_h256 && cnt == 1) {
            tpc_moe_256_t d = tpc_moe_proj1x256_cnt1(
                inter_act, w2, w2_scale, le, h0, valid_inter, rows[0]);
            tpc_moe_down_scale_store256(pair_out, h0, rows[0], 256, rws[0], d.v0, d.v1);
          } else if (fast_h256 && cnt == 2) {
            tpc_moe_256x2_t d = tpc_moe_proj1x256_cnt2(
                inter_act, w2, w2_scale, le, h0, valid_inter, rows[0], rows[1]);
            tpc_moe_down_scale_store256(pair_out, h0, rows[0], 256, rws[0], d.t0_0, d.t0_1);
            tpc_moe_down_scale_store256(pair_out, h0, rows[1], 256, rws[1], d.t1_0, d.t1_1);
          } else if (fast_h256) {
            tpc_moe_256x4_t d = tpc_moe_proj1x256_cnt4(
                inter_act, w2, w2_scale, le, h0, valid_inter, rows[0], rows[1], rows[2], rows[3]);
            tpc_moe_down_scale_store256(pair_out, h0, rows[0], 256, rws[0], d.t0_0, d.t0_1);
            tpc_moe_down_scale_store256(pair_out, h0, rows[1], 256, rws[1], d.t1_0, d.t1_1);
            tpc_moe_down_scale_store256(pair_out, h0, rows[2], 256, rws[2], d.t2_0, d.t2_1);
            if (cnt == 4) {
              tpc_moe_down_scale_store256(pair_out, h0, rows[3], 256, rws[3], d.t3_0, d.t3_1);
            }
          } else {
            #pragma clang loop unroll(disable)
            for (int m = 0; m < cnt; ++m) {
              tpc_moe_256_t d = tpc_moe_proj1x256_tail_cnt1(
                  inter_act, w2, w2_scale, le, h0, valid_h, valid_inter, rows[m]);
              tpc_moe_down_scale_store256(pair_out, h0, rows[m], valid_h, rws[m], d.v0, d.v1);
            }
          }
#endif
        }
      }

#if MOE_QUANT_MODE == 2
      ks += num_workers;
      while (ks >= split_k) {
        ks -= split_k;
        hb += 1;
        if (hb >= n_blk) {
          hb -= n_blk;
          g += 1;
        }
      }
#else
      g += num_workers;
      while (g >= active_groups) {
        g -= active_groups;
        hb += 1;
      }
#endif
    }
  }
}
