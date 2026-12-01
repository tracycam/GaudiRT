// SPDX-License-Identifier: Apache-2.0
// Derive per-column E8M0 exponent offset col_exp[n, e] = clamp(max_kg scales[n, kg, e] - 5, 0, 254)
// from canonical 3D MXFP4 scale table {N, K_groups, E_local} -> {N, E_local}.
// Hoists valid_n == 256 outside the K-group reduction for zero partial ops and zero VRF spills.
void main(tensor scales, tensor col_exp) {
  const int N = get_dim_size(scales, 0);
  const int k_groups = get_dim_size(scales, 1);
  const int local_experts = get_dim_size(scales, 2);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int e_end = s_i32_min(end[1], local_experts);

  for (int le = begin[1]; le < e_end; ++le) {
    for (int nb = begin[0]; nb < end[0]; ++nb) {
      const int n0 = nb << 8;
      if (n0 >= N) continue;
      const int valid_n = s_i32_min(256, N - n0);
      int5 sp = {n0, 0, le, 0, 0};

      if (valid_n == 256) {
        uchar256 vmax = 0;
        #pragma clang loop unroll_count(4)
        for (int kg = 0; kg < k_groups; ++kg) {
          uchar256 s = v_u8_ld_tnsr_b(sp, scales);
          sp[1] += 1;
          vmax = v_u8_max_b(vmax, s);
        }
        // Saturating max(vmax - 5, 0); since vmax <= 255, result is in [0, 250] <= 254.
        uchar256 ce = v_u8_sub_b(v_u8_max_b(vmax, (uchar256)5), (uchar256)5);
        v_u8_st_tnsr((int5){n0, le, 0, 0, 0}, col_exp, ce);
      } else {
        const char cnt_n = (char)(valid_n - 1);
        uchar256 vmax = 0;
        for (int kg = 0; kg < k_groups; ++kg) {
          uchar256 s = v_u8_ld_tnsr_partial_b(sp, scales, cnt_n, 0);
          sp[1] += 1;
          vmax = v_u8_max_b(vmax, s);
        }
        uchar256 ce = v_u8_sub_b(v_u8_max_b(vmax, (uchar256)5), (uchar256)5);
        v_u8_st_tnsr_partial((int5){n0, le, 0, 0, 0}, col_exp, ce, cnt_n, 0);
      }
    }
  }
}
