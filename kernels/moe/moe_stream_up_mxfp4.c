// SPDX-License-Identifier: Apache-2.0
// 24-core balanced MXFP4 Gate+Up projection with adaptive SRAM Split-K.
// Uses 100% L1D-coalesced 512-col reads (4D {128, 2*I/256, H, E}) when I >= 256 && I % 256 == 0,
// and falls back to 3D {I, H, E} 256-col reads for arbitrary I % 32 == 0 shapes.
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

void main(tensor x_fp8, tensor x_scale,
          tensor w13, tensor w13_scale,
          tensor group_meta, tensor gu_f32,
          int num_workers, int max_split_k, int max_pairs) {
  const int H = get_dim_size(x_fp8, 0);
  const int n13 = get_dim_size(w13_scale, 0);  // 2 * inter (always multiple of 64)
  const int use_512 = (get_dim_size(w13, 0) == 128) && ((n13 & 511) == 0) && (n13 >= 512);
  const int max_groups = get_dim_size(group_meta, 1);

  const int raw_groups = s_i32_ld_g(gen_addr((int5){63, 0, 0, 0, 0}, group_meta));
  const int active_groups = s_i32_min(max_groups, raw_groups);
  if (active_groups <= 0) return;

  const int n_blk = use_512 ? (n13 >> 9) : ((n13 + 255) >> 8);
  const int k_groups = H >> 5;
  const int split_k = use_512
      ? tpc_moe_choose_split_k(active_groups * n_blk, k_groups, max_split_k, num_workers)
      : 1;
  const int per_g = n_blk * split_k;
  const int total_tasks = active_groups * per_g;

  const int5 beg = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int w_end = beg[0] + sz[0];

  for (int wid = beg[0]; wid < w_end; ++wid) {
    // g-outer, (nb, ks)-inner cyclic decomposition: keeps cnt==2 groups spread evenly
    // across all 24 cores with zero gcd(24, active_groups) hotspot pinning.
    int g = 0;
    int rem = wid;
    while (rem >= per_g) {
      rem -= per_g;
      g += 1;
    }
    int nb = 0;
    int ks = rem;
    while (ks >= split_k) {
      ks -= split_k;
      nb += 1;
    }

    for (int task = wid; task < total_tasks; task += num_workers) {
      const int le = s_i32_ld_g(gen_addr((int5){0, g, 0, 0, 0}, group_meta));
      const int cnt_total = s_i32_ld_g(gen_addr((int5){1, g, 0, 0, 0}, group_meta));
      if (le >= 0 && cnt_total > 0) {
        const int row_base = s_i32_ld_g(gen_addr((int5){2, g, 0, 0, 0}, group_meta));
        if (use_512) {
          const int n0 = nb << 9;
          const int kg_beg = (ks * k_groups) / split_k;
          const int kg_end = ((ks + 1) * k_groups) / split_k;
          const int slice_row_off = ks * max_pairs;

          #pragma clang loop unroll(disable)
          for (int m_base = 0; m_base < cnt_total; m_base += 2) {
            const int cnt = s_i32_min(2, cnt_total - m_base);
            const int t0 = s_i32_ld_g(gen_addr((int5){4 + m_base, g, 0, 0, 0}, group_meta));
            const int r0 = row_base + m_base + slice_row_off;
            if (cnt == 1) {
              tpc_moe_512_t pr = tpc_mxfp4_proj1x512_cnt1_krange(
                  x_fp8, x_scale, w13, w13_scale, le, n0, kg_beg, kg_end, t0, 1);
              tpc_moe_store_f32_256(gu_f32, n0,       r0, 256, pr.lo.v0, pr.lo.v1);
              tpc_moe_store_f32_256(gu_f32, n0 + 256, r0, 256, pr.hi.v0, pr.hi.v1);
            } else {
              const int t1 = s_i32_ld_g(gen_addr((int5){4 + m_base + 1, g, 0, 0, 0}, group_meta));
              tpc_moe_512x2_t pr = tpc_mxfp4_proj1x512_cnt2_krange(
                  x_fp8, x_scale, w13, w13_scale, le, n0, kg_beg, kg_end, t0, t1, 1);
              tpc_moe_store_f32_256(gu_f32, n0,       r0,     256, pr.lo.t0_0, pr.lo.t0_1);
              tpc_moe_store_f32_256(gu_f32, n0,       r0 + 1, 256, pr.lo.t1_0, pr.lo.t1_1);
              tpc_moe_store_f32_256(gu_f32, n0 + 256, r0,     256, pr.hi.t0_0, pr.hi.t0_1);
              tpc_moe_store_f32_256(gu_f32, n0 + 256, r0 + 1, 256, pr.hi.t1_0, pr.hi.t1_1);
            }
          }
        } else {
          const int n0 = nb << 8;
          const int valid_n = s_i32_min(256, n13 - n0);
          #pragma clang loop unroll(disable)
          for (int m = 0; m < cnt_total; ++m) {
            const int tk = s_i32_ld_g(gen_addr((int5){4 + m, g, 0, 0, 0}, group_meta));
            tpc_moe_256_t pr = tpc_mxfp4_proj1x256_3d_cnt1(
                x_fp8, x_scale, w13, w13_scale, le, n0, H, tk, 1);
            tpc_moe_store_f32_256(gu_f32, n0, row_base + m, valid_n, pr.v0, pr.v1);
          }
        }
      }

      ks += num_workers;
      while (ks >= split_k) {
        ks -= split_k;
        nb += 1;
        if (nb >= n_blk) {
          nb -= n_blk;
          g += 1;
        }
      }
    }
  }
}
