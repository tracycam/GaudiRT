// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT OCP MXFP4 E8M0 scale pre-scanner for HybridMme (runs once per layer,
// overlapped with Router GEMM on MME in moe_block -> ~0 us exposed wall-clock cost!).
// Classifies every 256-col tile (nb, le) of w13_scale and w2_scale into 3 bit-exact tiers:
//   2 = Tier 0 ultra-fast path (smax >= 6 && smax - smin <= 1 && !any_nan -> 2-op dual-plane lut2)
//   0 = Tier 1 fast path       (max_depth <= 5 && !any_nan -> 3-op lut_max + saturating sub.u8)
//   1 = Tier 2 exact path      (max_depth >= 6 || any_nan -> 12-op RHNE subnormal + 0x7F NaN)
// Dispatched with contiguous experts [beg[0]..end[0]) + 256B vector stores -> 0 false sharing!
#include "tpc_math_safe.h"

static inline void tpc_scan_mxfp4_scale_expert(tensor w_sc, tensor flags_out,
                                               tensor ce_out, int le) {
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
      int kg = 0;
      #pragma clang loop unroll(disable)
      for (; kg + 2 <= k_groups; kg += 2) {
        const uchar256 s0 = v_u8_ld_tnsr_b(sp, w_sc); sp[1] += 1;
        const uchar256 s1 = v_u8_ld_tnsr_b(sp, w_sc); sp[1] += 1;
        any_nan = v_u8_max_b(any_nan, v_u8_sel_eq_u8_b(s0, (uchar256)255, (uchar256)1, (uchar256)0));
        any_nan = v_u8_max_b(any_nan, v_u8_sel_eq_u8_b(s1, (uchar256)255, (uchar256)1, (uchar256)0));
        smax = v_u8_max_b(smax, v_u8_sel_eq_u8_b(s0, (uchar256)255, (uchar256)0, s0));
        smax = v_u8_max_b(smax, v_u8_sel_eq_u8_b(s1, (uchar256)255, (uchar256)0, s1));
        smin = v_u8_min_b(smin, v_u8_sel_eq_u8_b(s0, (uchar256)255, (uchar256)255, s0));
        smin = v_u8_min_b(smin, v_u8_sel_eq_u8_b(s1, (uchar256)255, (uchar256)255, s1));
      }
      if (kg < k_groups) {
        const uchar256 s = v_u8_ld_tnsr_b(sp, w_sc);
        any_nan = v_u8_max_b(any_nan, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)1, (uchar256)0));
        smax = v_u8_max_b(smax, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)0, s));
        smin = v_u8_min_b(smin, v_u8_sel_eq_u8_b(s, (uchar256)255, (uchar256)255, s));
      }
      const uchar256 col_exp = v_u8_sel_less_u8_b(
          smax, (uchar256)6, (uchar256)1, smax - (uchar256)5);
      // Persist col_exp so moe_dequant_mxfp4_to_fp8 skips redundant Pass-1 scale scans.
      v_u8_st_tnsr((int5){n0, le, 0, 0, 0}, ce_out, col_exp);
      const uchar256 max_depth = v_u8_sel_less_u8_b(smin, col_exp, col_exp - smin, (uchar256)0);
      const uchar256 slow_lane = v_u8_max_b(
          any_nan, v_u8_sel_grt_u8_b(max_depth, (uchar256)5, (uchar256)1, (uchar256)0));
      const int64 slow_any = v_i32_reduce_nolut_max(
          v_i32_sel_eq_u32_b((uint64)slow_lane, 0u, 0, 1));
      const uchar256 span = smax - smin;
      const uchar256 not_t0 = v_u8_max_b(
          slow_lane,
          v_u8_max_b(v_u8_sel_less_u8_b(smax, (uchar256)6, (uchar256)1, (uchar256)0),
                     v_u8_sel_grt_u8_b(span, (uchar256)1, (uchar256)1, (uchar256)0)));
      const int64 not_t0_any = v_i32_reduce_nolut_max(
          v_i32_sel_eq_u32_b((uint64)not_t0, 0u, 0, 1));
      const int64 flag = v_i32_sel_eq_i32_b(
          slow_any, 0, v_i32_sel_eq_i32_b(not_t0_any, 0, 2, 0), 1);
      row_flags = v_i32_sel_eq_i32_b(lane, (int64)(nb - nb_base), flag, row_flags);
    }
    v_i32_st_tnsr((int5){nb_base, le, 0, 0, 0}, flags_out, row_flags);
  }
}

void main(tensor w13_scale, tensor w2_scale, tensor flags13, tensor flags2,
          tensor ce13, tensor ce2) {
  const int E = get_dim_size(w13_scale, 2);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  for (int le = beg[0]; le < end[0]; ++le) {
    if (le >= E) break;
    tpc_scan_mxfp4_scale_expert(w13_scale, flags13, ce13, le);
    tpc_scan_mxfp4_scale_expert(w2_scale, flags2, ce2, le);
  }
}
