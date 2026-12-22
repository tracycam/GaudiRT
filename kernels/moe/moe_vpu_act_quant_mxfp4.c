// SPDX-License-Identifier: Apache-2.0
// 24-core SRAM-resident Split-K reduction + gated activation + per-256-col FP8_143 quantization.
// Reads active rows of gu_f32 [2*I, max_pairs * max_split_k] from on-chip SRAM, reduces split_k
// K-slices in registers, and emits inter_act [I, max_pairs] + inter_scale [1, I/256, max_pairs].
// Uses an unroll-disabled 4-vector loop so .text stays ~8 KiB (well below 32 KiB TPC I-cache!).
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

void main(tensor gu_f32, tensor group_meta,
          tensor inter_act, tensor inter_scale,
          int act_mode, float clamp_limit, int num_workers,
          int max_split_k, int hidden_dim, int max_pairs) {
  const int inter = get_dim_size(gu_f32, 0) >> 1;
  const int max_groups = get_dim_size(group_meta, 1);

  const int raw_groups = s_i32_ld_g(gen_addr((int5){63, 0, 0, 0, 0}, group_meta));
  const int active_groups = s_i32_min(max_groups, raw_groups);
  if (active_groups <= 0) return;

  const int last_g = active_groups - 1;
  const int active_pairs = s_i32_ld_g(gen_addr((int5){2, last_g, 0, 0, 0}, group_meta)) +
                           s_i32_ld_g(gen_addr((int5){1, last_g, 0, 0, 0}, group_meta));
  if (active_pairs <= 0) return;

  const int n_ib = (inter + 255) >> 8;
  const int use_512 = ((inter & 255) == 0) && (inter >= 256);
  const int split_k = use_512
      ? tpc_moe_choose_split_k(active_groups * (inter >> 8), hidden_dim >> 5, max_split_k, num_workers)
      : 1;
  const int total_tasks = active_pairs * n_ib;
  const int5 beg = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int w_end = beg[0] + sz[0];

  for (int wid = beg[0]; wid < w_end; ++wid) {
    int ib = 0;
    int row = wid;
    while (row >= active_pairs) {
      row -= active_pairs;
      ib += 1;
    }

    for (int task = wid; task < total_tasks; task += num_workers) {
      const int g0 = ib << 8;
      const int u0 = inter + g0;
      const int valid_i = s_i32_min(256, inter - g0);
      float64 yv[4];
      #pragma clang loop unroll(disable)
      for (int v = 0; v < 4; ++v) {
        const int off = v << 6;
        if (off < valid_i) {
          float64 ga = v_f32_ld_tnsr_b((int5){g0 + off, row, 0, 0, 0}, gu_f32);
          float64 up = v_f32_ld_tnsr_b((int5){u0 + off, row, 0, 0, 0}, gu_f32);
          for (int ks = 1; ks < split_k; ++ks) {
            const int sr = row + ks * max_pairs;
            ga += v_f32_ld_tnsr_b((int5){g0 + off, sr, 0, 0, 0}, gu_f32);
            up += v_f32_ld_tnsr_b((int5){u0 + off, sr, 0, 0, 0}, gu_f32);
          }
          yv[v] = tpc_moe_gated_act_vec(ga, up, act_mode, clamp_limit);
        } else {
          yv[v] = (float64)0.0f;
        }
      }
      tpc_mxfp4_quant_store_fp8_256(inter_act, inter_scale, g0, ib, row, valid_i,
                                    yv[0], yv[1], yv[2], yv[3]);

      row += num_workers;
      while (row >= active_pairs) {
        row -= active_pairs;
        ib += 1;
      }
    }
  }
}
