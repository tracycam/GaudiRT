// SPDX-License-Identifier: Apache-2.0
// Single-pass 24-core token-parallel MoE accumulator over unified virtual-tile 3D MME BF16 outputs.
void main(tensor mme_out, tensor src_rows, tensor topk_weights,
          tensor out_bf16, int active_mme_rows) {
  const int width = get_dim_size(out_bf16, 0);
  const int num_tokens = get_dim_size(out_bf16, 1);
  const int num_slots = get_dim_size(src_rows, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int tok = begin[0]; tok < end[0]; ++tok) {
    if (tok >= num_tokens) continue;

    int mme_r[64];
    float mme_w[64];
    int n_mme = 0;

    for (int k = 0; k < num_slots; ++k) {
      const int code = s_i32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, src_rows));
      if (code >= 0 && code < active_mme_rows) {
        mme_r[n_mme] = code;
        mme_w[n_mme] = s_f32_ld_g(gen_addr((int5){k, tok, 0, 0, 0}, topk_weights));
        n_mme += 1;
      }
    }

    for (int col = 0; col < width; col += 128) {
      const int valid = s_i32_min(128, width - col);
      const char cb = (char)(valid - 1);
      float64 a0 = 0.0f;
      float64 a1 = 0.0f;

      for (int i = 0; i < n_mme; ++i) {
        const int r = mme_r[i];
        const float w = mme_w[i];
        int5 sp = {col, r, 0, 0, 0};
        bfloat128 bf = (valid == 128) ? v_bf16_ld_tnsr_b(sp, mme_out)
                                      : v_bf16_ld_tnsr_partial_b(sp, mme_out, cb, 0);
        float128 x = convert_bfloat128_to_float128(bf, SW_LINEAR);
        a0 = v_f32_mac_b(x.v1, w, a0, 0);
        if (valid > 64) {
          a1 = v_f32_mac_b(x.v2, w, a1, 0);
        }
      }

      float128 pair = {a0, a1};
      bfloat128 out_v = convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
      int5 dp = {col, tok, 0, 0, 0};
      if (valid == 128) {
        v_bf16_st_tnsr(dp, out_bf16, out_v);
      } else {
        v_bf16_st_tnsr_partial(dp, out_bf16, out_v, cb, 0);
      }
    }
  }
}
