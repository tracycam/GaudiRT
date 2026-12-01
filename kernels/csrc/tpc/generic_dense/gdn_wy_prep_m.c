// SPDX-License-Identifier: Apache-2.0
// Chunkwise WY Pass 3a (C = 64): Apply sequence-isolated decay masks to MME K@K^T and Q@K^T.
#include "../common/tpc_math_safe.h"

void main(tensor kkt_f32, tensor qkt_f32, tensor gate_meta, tensor seq_meta,
          tensor m_strict, tensor a_causal) {
  const int B_c = get_dim_size(kkt_f32, 2);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int bc = begin[0]; bc < end[0]; ++bc) {
    if (bc >= B_c) continue;
    float64 gamma_j = v_f32_ld_tnsr_b((int5){0, 0, bc, 0, 0}, gate_meta);
    int64 seq_j = v_i32_ld_tnsr_b((int5){0, 0, bc, 0, 0}, seq_meta);
    int64 lane = v_i32_ld_tnsr_b((int5){0, 1, bc, 0, 0}, seq_meta);

    for (int i = 0; i < 64; ++i) {
      int64 seq_i = v_i32_ld_g(gen_addr((int5){i, 0, bc, 0, 0}, seq_meta));
      float64 gamma_i = v_f32_ld_g(gen_addr((int5){i, 0, bc, 0, 0}, gate_meta));
      float64 beta_i = v_f32_ld_g(gen_addr((int5){i, 1, bc, 0, 0}, gate_meta));

      int64 valid_seq = v_i32_sel_geq_i32_b(seq_i, 0, 1, 0);
      int64 same_seq = v_i32_sel_eq_i32_b(seq_j, seq_i, valid_seq, 0);
      int64 mask_c = v_i32_sel_leq_i32_b(lane, i, same_seq, 0);
      int64 mask_s = v_i32_sel_less_i32_b(lane, i, same_seq, 0);

      float64 diff = v_f32_sel_eq_i32_b(mask_c, 1, gamma_i - gamma_j, 0.0f);
      float64 exp_d = tpc_exp_f32_safe(diff);
      float64 g_causal = v_f32_sel_eq_i32_b(mask_c, 1, exp_d, 0.0f);
      float64 g_strict = v_f32_sel_eq_i32_b(mask_s, 1, exp_d, 0.0f);

      float64 kkt_row = v_f32_ld_tnsr_b((int5){0, i, bc, 0, 0}, kkt_f32);
      float64 qkt_row = v_f32_ld_tnsr_b((int5){0, i, bc, 0, 0}, qkt_f32);

      float64 m_row = beta_i * g_strict * kkt_row;
      float64 a_row = g_causal * qkt_row;

      v_f32_st_tnsr((int5){0, i, bc, 0, 0}, m_strict, m_row);
      bfloat128 a_bf = convert_float128_to_bfloat128((float128){a_row, 0.0f}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, a_causal, a_bf, 63, 0);
    }
  }
}
