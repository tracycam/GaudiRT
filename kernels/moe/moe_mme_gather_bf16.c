// SPDX-License-Identifier: Apache-2.0
// 24-core BF16 input gather for Hybrid MME expert chunk [e_start .. e_start + e_count).
// Reads packed key `(tok << 6) | k` from `mme_tok[s, e_start + b]` (-1 if unused),
// copies x_bf16[:, tok] -> chunk_x[:, b * mme_cap + s] with unroll-4 256B loads/stores,
// or stores exact 0.0 for unused slots.
void main(tensor x_bf16, tensor mme_tok, tensor chunk_x,
          int e_start, int e_count, int mme_cap) {
  const int H = get_dim_size(x_bf16, 0);
  const int total_rows = e_count * mme_cap;
  const int wid = get_index_space_offset()[0];
  const bfloat128 zero_v = (bfloat128)(bf16)0.0f;

  for (int r = wid; r < total_rows; r += 24) {
    int b = 0;
    int s = r;
    while (s >= mme_cap) {
      s -= mme_cap;
      b += 1;
    }
    const int raw = s_i32_ld_g(gen_addr((int5){s, e_start + b, 0, 0, 0}, mme_tok));
    int5 dp = {0, r, 0, 0, 0};

    if (raw >= 0) {
      const int tok = raw >> 6;
      int5 sp = {0, tok, 0, 0, 0};
      int c = 0;
      #pragma clang loop unroll(disable)
      for (; c + 512 <= H; c += 512) {
        bfloat128 v0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        bfloat128 v1 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        bfloat128 v2 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        bfloat128 v3 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, v0); dp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, v1); dp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, v2); dp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, v3); dp[0] += 128;
      }
      for (; c < H; c += 128) {
        bfloat128 v0 = v_bf16_ld_tnsr_b(sp, x_bf16); sp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, v0); dp[0] += 128;
      }
    } else {
      int c = 0;
      #pragma clang loop unroll(disable)
      for (; c + 512 <= H; c += 512) {
        v_bf16_st_tnsr(dp, chunk_x, zero_v); dp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, zero_v); dp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, zero_v); dp[0] += 128;
        v_bf16_st_tnsr(dp, chunk_x, zero_v); dp[0] += 128;
      }
      for (; c < H; c += 128) {
        v_bf16_st_tnsr(dp, chunk_x, zero_v); dp[0] += 128;
      }
    }
  }
}
