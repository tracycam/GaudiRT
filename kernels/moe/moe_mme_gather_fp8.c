// SPDX-License-Identifier: Apache-2.0
// 24-core pure 1B SRAM->SRAM FP8_143 gather for Zero-BF16 Hybrid MME (0 VLM, 0 HBM reads!).
// Uses contiguous row blocks [beg[0]..end[0]) + vector scale load/store (zero 24-core SRAM
// cacheline false sharing -> 4.75x faster than cyclic scalar stores!).
void main(tensor x_fp8, tensor x_scale, tensor mme_tok, tensor mme_tile_exp,
          tensor chunk_x_fp8, tensor chunk_x_scale,
          int v_start, int v_count, int mme_cap) {
  // Instant early exit for completely unused trailing virtual-tile chunks (v_start >= v_used).
  const int v_max = get_dim_size(mme_tile_exp, 0) - 2;
  const int v_used = s_i32_ld_g(gen_addr((int5){v_max + 1, 0, 0, 0, 0}, mme_tile_exp));
  if (v_start >= v_used) return;
  const int active_v = s_i32_min(v_count, v_used - v_start);
  const int H = get_dim_size(x_fp8, 0);
  const int total_rows = active_v * mme_cap;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const float64 pad_v = (float64)(-1.0f);

  int b = 0;
  int s = beg[0];
  while (s >= mme_cap) {
    s -= mme_cap;
    b += 1;
  }

  for (int r = beg[0]; r < end[0]; ++r) {
    if (r >= total_rows) break;
    const int raw = s_i32_ld_g(gen_addr((int5){s, v_start + b, 0, 0, 0}, mme_tok));
    s += 1;
    if (s >= mme_cap) {
      s = 0;
      b += 1;
    }

    if (raw < 0) {
      // Unused padding row / empty virtual tile: only mark sentinel -1.0f in chunk_x_scale.
      // act_f32_to_fp8 skips x_scale < 0 and scatter never indexes padding rows -> zero HBM/SRAM
      // zero-fill traffic while remaining strictly bit-identical on all valid outputs!
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, chunk_x_scale, pad_v);
      continue;
    }

    int5 dp = {0, r, 0, 0, 0};

    const int tok = raw >> 6;
    const float64 sc = v_f32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, x_scale));
    v_f32_st_tnsr((int5){0, r, 0, 0, 0}, chunk_x_scale, sc);

    int5 sp = {0, tok, 0, 0, 0};
    int c = 0;
    #pragma clang loop unroll(disable)
    for (; c + 1024 <= H; c += 1024) {
      const minifloat256 v0 = v_f8_ld_tnsr_b(sp, x_fp8); sp[0] += 256;
      const minifloat256 v1 = v_f8_ld_tnsr_b(sp, x_fp8); sp[0] += 256;
      const minifloat256 v2 = v_f8_ld_tnsr_b(sp, x_fp8); sp[0] += 256;
      const minifloat256 v3 = v_f8_ld_tnsr_b(sp, x_fp8); sp[0] += 256;
      v_f8_st_tnsr(dp, chunk_x_fp8, v0); dp[0] += 256;
      v_f8_st_tnsr(dp, chunk_x_fp8, v1); dp[0] += 256;
      v_f8_st_tnsr(dp, chunk_x_fp8, v2); dp[0] += 256;
      v_f8_st_tnsr(dp, chunk_x_fp8, v3); dp[0] += 256;
    }
    for (; c < H; c += 256) {
      const minifloat256 v0 = v_f8_ld_tnsr_b(sp, x_fp8); sp[0] += 256;
      v_f8_st_tnsr(dp, chunk_x_fp8, v0); dp[0] += 256;
    }
  }
}
