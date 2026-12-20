// SPDX-License-Identifier: Apache-2.0
// 24-core SRAM-resident gated activation + per-256-col FP8_143 quantization for MXFP4 VpuStreaming.
// Reads active rows of gu_f32 [2*I, max_pairs] from on-chip SRAM and emits inter_act [I, max_pairs]
// + inter_scale [1, I/256, max_pairs] with zero HBM traffic and zero inactive-row work.
#define MOE_QUANT_MODE 2
#include "tpc_moe_n128_mac.h"

void main(tensor gu_f32, tensor group_meta,
          tensor inter_act, tensor inter_scale,
          int act_mode, float clamp_limit, int num_workers) {
  const int inter = get_dim_size(gu_f32, 0) >> 1;
  const int max_groups = get_dim_size(group_meta, 1);

  const int compact_layout = s_i32_ld_g(gen_addr((int5){62, 0, 0, 0, 0}, group_meta));
  const int raw_groups = s_i32_ld_g(gen_addr((int5){compact_layout ? 63 : 15, 0, 0, 0, 0},
                                             group_meta));
  const int active_groups = s_i32_min(max_groups, raw_groups);
  if (active_groups <= 0) return;

  const int last_g = active_groups - 1;
  const int active_pairs = compact_layout
      ? (s_i32_ld_g(gen_addr((int5){2, last_g, 0, 0, 0}, group_meta)) +
         s_i32_ld_g(gen_addr((int5){1, last_g, 0, 0, 0}, group_meta)))
      : (active_groups << 2);
  if (active_pairs <= 0) return;

  const int n_ib = inter >> 8;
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
      const float64 ga0 = v_f32_ld_tnsr_b((int5){g0,       row, 0, 0, 0}, gu_f32);
      const float64 ga1 = v_f32_ld_tnsr_b((int5){g0 + 64,  row, 0, 0, 0}, gu_f32);
      const float64 ga2 = v_f32_ld_tnsr_b((int5){g0 + 128, row, 0, 0, 0}, gu_f32);
      const float64 ga3 = v_f32_ld_tnsr_b((int5){g0 + 192, row, 0, 0, 0}, gu_f32);
      const float64 up0 = v_f32_ld_tnsr_b((int5){u0,       row, 0, 0, 0}, gu_f32);
      const float64 up1 = v_f32_ld_tnsr_b((int5){u0 + 64,  row, 0, 0, 0}, gu_f32);
      const float64 up2 = v_f32_ld_tnsr_b((int5){u0 + 128, row, 0, 0, 0}, gu_f32);
      const float64 up3 = v_f32_ld_tnsr_b((int5){u0 + 192, row, 0, 0, 0}, gu_f32);
      const float64 y0 = tpc_moe_gated_act_vec(ga0, up0, act_mode, clamp_limit);
      const float64 y1 = tpc_moe_gated_act_vec(ga1, up1, act_mode, clamp_limit);
      const float64 y2 = tpc_moe_gated_act_vec(ga2, up2, act_mode, clamp_limit);
      const float64 y3 = tpc_moe_gated_act_vec(ga3, up3, act_mode, clamp_limit);
      tpc_mxfp4_quant_store_fp8_256(inter_act, inter_scale, g0, ib, row, 256, y0, y1, y2, y3);

      row += num_workers;
      while (row >= active_pairs) {
        row -= active_pairs;
        ib += 1;
      }
    }
  }
}
