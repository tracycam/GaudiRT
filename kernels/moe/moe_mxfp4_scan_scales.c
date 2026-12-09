// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT OCP MXFP4 E8M0 scale pre-scanner for HybridMme (runs once per layer,
// overlapped with Router GEMM on MME in moe_block -> ~0 us exposed wall-clock cost!).
// Classifies every 256-col tile (nb, le) of w13_scale and w2_scale into:
//   0 = normal fast path (max_depth <= 5 && no NaN -> 4-op Ping-Pong in moe_dequant_mxfp4_to_fp8)
//   1 = exact slow path  (max_depth >= 6 || any NaN -> 12-op RHNE subnormal + 0x7F NaN decode)
// Dispatched with contiguous experts [beg[0]..end[0]) + 256B vector stores -> 0 false sharing!
#include "tpc_math_safe.h"

static inline void tpc_scan_mxfp4_scale_expert(tensor w_sc, tensor flags_out, int le) {
  const int N = get_dim_size(w_sc, 0);
  const int k_groups = get_dim_size(w_sc, 1);
  const int n_nb = (N + 255) >> 8;
  const int64 lane = (int64)read_lane_id_4b_b();

  for (int nb_base = 0; nb_base < n_nb; nb_base += 64) {
    const int nb_end = s_i32_min(n_nb, nb_base + 64);
    int64 row_flags = (int64)0;
    for (int nb = nb_base; nb < nb_end; ++nb) {
      const int n0 = nb << 8;
      uchar256 smax = (uchar256)0;
      uchar256 smin = (uchar256)255;
      uchar256 any_nan = (uchar256)0;
      int5 sp = {n0, 0, le, 0, 0};
      #pragma clang loop unroll(disable)
      for (int kg = 0; kg < k_groups; ++kg) {
        const uchar256 s = v_u8_ld_tnsr_b(sp, w_sc);
        sp[1] += 1;
        any_nan = v_u8_max_b(any_nan, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)1, (uchar256)0));
        smax = v_u8_max_b(smax, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)0, s));
        smin = v_u8_min_b(smin, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)255, s));
      }
      const uchar256 col_exp = v_u8_sel_less_u8_b(
          smax, (uchar256)6, (uchar256)1, smax - (uchar256)5);
      const uchar256 max_depth = v_u8_sel_less_u8_b(smin, col_exp, col_exp - smin, (uchar256)0);
      const uchar256 slow_lane = v_u8_max_b(
          any_nan, v_u8_sel_grt_u8_b(max_depth, (uchar256)5, (uchar256)1, (uchar256)0));
      const int64 slow_any = v_i32_reduce_nolut_max(
          v_i32_sel_eq_u32_b((uint64)slow_lane, 0u, 0, 1));
      row_flags = v_i32_sel_eq_i32_b(lane, (int64)(nb - nb_base), slow_any, row_flags);
    }
    v_i32_st_tnsr((int5){nb_base, le, 0, 0, 0}, flags_out, row_flags);
  }
}

void main(tensor w13_scale, tensor w2_scale, tensor flags13, tensor flags2) {
  const int E = get_dim_size(w13_scale, 2);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  for (int le = beg[0]; le < end[0]; ++le) {
    if (le >= E) break;
    tpc_scan_mxfp4_scale_expert(w13_scale, flags13, le);
    tpc_scan_mxfp4_scale_expert(w2_scale, flags2, le);
  }
}
