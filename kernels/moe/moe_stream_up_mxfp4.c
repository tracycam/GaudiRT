// SPDX-License-Identifier: Apache-2.0
// 24-core cyclic MXFP4 Gate+Up projection (uniform [2*I, H] -> SRAM gu_f32 [2*i_pad, max_pairs]).
// Treating Gate and Up as 2 * n_ib independent 256-col blocks (always even for I % 256 == 0)
// doubles small-batch core parallelism (eliminating idle cores at hits=1..3) and unlocks
// 100% L1D-coalesced 512-col reads for ALL I % 256 == 0 (both even and odd n_ib = I/256).
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

void main(tensor x_fp8, tensor x_scale,
          tensor w13, tensor w13_scale,
          tensor group_meta, tensor gu_f32,
          int num_workers) {
  const int H = get_dim_size(x_fp8, 0);
  const int n13 = get_dim_size(w13_scale, 0);  // 2 * inter
  const int w13_is_4d = (get_dim_size(w13, 0) == 128) && (n13 >= 512);
  const int max_groups = get_dim_size(group_meta, 1);

  const int compact_layout = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
  const int raw_groups = s_i32_ld_g(gen_addr((int5){compact_layout ? 63 : 15, 0, 0, 0, 0},
                                             group_meta));
  const int active_groups = s_i32_min(max_groups, raw_groups);
  if (active_groups <= 0) return;

  const int n_gu = (n13 + 255) >> 8;  // always even for inter % 256 == 0
  const int tasks_256 = active_groups * n_gu;
  const int tasks_512 = active_groups * (n_gu >> 1);
  const int waves_256 = (tasks_256 + num_workers - 1) / num_workers;
  const int waves_512 = (tasks_512 + num_workers - 1) / num_workers;
  // Exact physical dominance: 512-col coalesces both 128B halves of each 256B HBM cacheline
  // (2x useful weights per cacheline), so 512-col strictly dominates iff 2 * waves_512 <= waves_256
  // (<= same per-core VPU work with half the HBM cacheline traffic; otherwise maximize 24-core occupancy).
  const int use_512 = w13_is_4d && ((n_gu & 1) == 0) && ((waves_512 << 1) <= waves_256);
  const int total_tasks = use_512 ? tasks_512 : tasks_256;

  const int5 beg = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int w_end = beg[0] + sz[0];

  for (int wid = beg[0]; wid < w_end; ++wid) {
    int nb = 0;
    int g = wid;
    while (g >= active_groups) {
      g -= active_groups;
      nb += 1;
    }

    for (int task = wid; task < total_tasks; task += num_workers) {
      const int le = s_i32_ld_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta));
      const int cnt_total = s_i32_ld_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta));
      if (le >= 0 && cnt_total > 0) {
        const int n0 = use_512 ? (nb << 9) : (nb << 8);
        const int row_base = compact_layout
                                 ? s_i32_ld_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta))
                                 : (g << 2);
        const int tok_off = compact_layout ? 4 : 2;
        const int m_limit = compact_layout ? cnt_total : s_i32_min(4, cnt_total);

        const int m_step = use_512 ? 2 : 4;
        #pragma clang loop unroll(disable)
        for (int m_base = 0; m_base < m_limit; m_base += m_step) {
          const int cnt = s_i32_min(m_step, m_limit - m_base);
          int toks[4];
          for (int m = 0; m < cnt; ++m) {
            toks[m] = s_i32_ld_g(gen_addr((int5){tok_off + m_base + m, g, 0, 0, 0}, group_meta));
          }
          for (int m = cnt; m < 4; ++m) toks[m] = toks[cnt - 1];

          const int r0 = row_base + m_base;
          if (use_512) {
            if (cnt == 1) {
              tpc_moe_512_t pr = tpc_mxfp4_proj1x512_cnt1(
                  x_fp8, x_scale, w13, w13_scale, le, n0, H, toks[0], 1);
              tpc_moe_store_f32_256(gu_f32, n0,       r0, 256, pr.lo.v0, pr.lo.v1);
              tpc_moe_store_f32_256(gu_f32, n0 + 256, r0, 256, pr.hi.v0, pr.hi.v1);
            } else {
              tpc_moe_512x2_t pr = tpc_mxfp4_proj1x512_cnt2(
                  x_fp8, x_scale, w13, w13_scale, le, n0, H, toks[0], toks[1], 1);
              tpc_moe_store_f32_256(gu_f32, n0,       r0,     256, pr.lo.t0_0, pr.lo.t0_1);
              tpc_moe_store_f32_256(gu_f32, n0,       r0 + 1, 256, pr.lo.t1_0, pr.lo.t1_1);
              tpc_moe_store_f32_256(gu_f32, n0 + 256, r0,     256, pr.hi.t0_0, pr.hi.t0_1);
              tpc_moe_store_f32_256(gu_f32, n0 + 256, r0 + 1, 256, pr.hi.t1_0, pr.hi.t1_1);
            }
          } else {
            if (cnt == 1) {
              tpc_moe_256_t pr = tpc_mxfp4_proj1x256_cnt1(
                  x_fp8, x_scale, w13, w13_scale, le, n0, H, toks[0], 1);
              tpc_moe_store_f32_256(gu_f32, n0, r0, 256, pr.v0, pr.v1);
            } else if (cnt == 2) {
              tpc_moe_256x2_t pr = tpc_mxfp4_proj1x256_cnt2(
                  x_fp8, x_scale, w13, w13_scale, le, n0, H, toks[0], toks[1], 1);
              tpc_moe_store_f32_256(gu_f32, n0, r0,     256, pr.t0_0, pr.t0_1);
              tpc_moe_store_f32_256(gu_f32, n0, r0 + 1, 256, pr.t1_0, pr.t1_1);
            } else {
              tpc_moe_256x4_t pr = tpc_mxfp4_proj1x256_cnt4(
                  x_fp8, x_scale, w13, w13_scale, le, n0, H,
                  toks[0], toks[1], toks[2], toks[3], 1);
              tpc_moe_store_f32_256(gu_f32, n0, r0,     256, pr.t0_0, pr.t0_1);
              tpc_moe_store_f32_256(gu_f32, n0, r0 + 1, 256, pr.t1_0, pr.t1_1);
              tpc_moe_store_f32_256(gu_f32, n0, r0 + 2, 256, pr.t2_0, pr.t2_1);
              if (cnt == 4) {
                tpc_moe_store_f32_256(gu_f32, n0, r0 + 3, 256, pr.t3_0, pr.t3_1);
              }
            }
          }
        }
      }

      g += num_workers;
      while (g >= active_groups) {
        g -= active_groups;
        nb += 1;
      }
    }
  }
}
