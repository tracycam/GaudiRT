// SPDX-License-Identifier: Apache-2.0
// Chunkwise WY Pass 3b (C = 64): 24-core parallel 64x64 unit-lower-triangular WY inverse
// (I + M_strict) L_inv = I in on-core VLM (< 16 KiB, 0 SFUs/LUTs, 0 cross-lane reductions).

void main(tensor m_strict, tensor gate_meta, tensor seq_meta,
          tensor l_beta, tensor l_beta_g) {
  const int B_c = get_dim_size(m_strict, 2);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  float64 vlm_linv[63];

  for (int bc = begin[0]; bc < end[0]; ++bc) {
    if (bc >= B_c) continue;
    int64 lane = v_i32_ld_tnsr_b((int5){0, 1, bc, 0, 0}, seq_meta);
    float64 beta_j = v_f32_ld_tnsr_b((int5){0, 1, bc, 0, 0}, gate_meta);
    float64 betag_j = v_f32_ld_tnsr_b((int5){0, 2, bc, 0, 0}, gate_meta);

    for (int i = 0; i < 64; ++i) {
      float64 row_i = v_f32_sel_eq_i32_b(lane, i, 1.0f, 0.0f);
      for (int k = 0; k < i; ++k) {
        float64 m_ik = v_f32_ld_g(gen_addr((int5){k, i, bc, 0, 0}, m_strict));
        row_i = v_f32_mac_b(vlm_linv[k], -m_ik, row_i, 0);
      }
      if (i < 63) {
        vlm_linv[i] = row_i;
      }
      bfloat128 lb_bf = convert_float128_to_bfloat128(
          (float128){row_i * beta_j, 0.0f}, SW_LINEAR | SW_RHNE);
      bfloat128 lbg_bf = convert_float128_to_bfloat128(
          (float128){row_i * betag_j, 0.0f}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, l_beta, lb_bf, 63, 0);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, l_beta_g, lbg_bf, 63, 0);
    }
  }
}
