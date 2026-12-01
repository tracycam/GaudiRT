// SPDX-License-Identifier: Apache-2.0
// Fused AdaLN Gated Residual Add (BF16) for DiT / Video-Transformer blocks.
// Computes out[t, d] = bf16(residual[t, d] + gate[adaln_idx[t], d] * sub[t, d]) in FP32.
//
// Invariants:
// - D = get_dim_size(residual, 0) is a multiple of 128 (256B cache-line aligned).
// - 2D index space (D/128, L): each work item writes 256B-aligned tiles with zero
//   cross-core cache-line overlap, zero VLM spills (st_l_v = 0, ld_l_v = 0),
//   zero SFU lookups, and zero divides.
void main(tensor residual, tensor sub, tensor mod_table, tensor adaln_idx, tensor out,
          int gate_chunk) {
  const int width = get_dim_size(residual, 0);
  const int gate_off = gate_chunk * width;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int col_begin = begin[0] << 7;
  const int col_end = end[0] << 7;

  for (int row = begin[1]; row < end[1]; ++row) {
    const int m_idx = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, adaln_idx));
    int5 rp = {col_begin, row, 0, 0, 0};
    int5 sp = {col_begin, row, 0, 0, 0};
    int5 gp = {gate_off + col_begin, m_idx, 0, 0, 0};
    int5 op = {col_begin, row, 0, 0, 0};
    #pragma clang loop unroll_count(2)
    for (int col = col_begin; col < col_end; col += 128) {
      float128 rv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rp, residual));
      float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sp, sub));
      float128 gv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gp, mod_table));
      rp[0] += 128;
      sp[0] += 128;
      gp[0] += 128;
      float128 yv = {
          v_f32_mac_b(gv.v1, sv.v1, rv.v1, 0),
          v_f32_mac_b(gv.v2, sv.v2, rv.v2, 0),
      };
      v_bf16_st_tnsr(op, out, convert_float128_to_bfloat128(yv, SW_RHNE));
      op[0] += 128;
    }
  }
}
