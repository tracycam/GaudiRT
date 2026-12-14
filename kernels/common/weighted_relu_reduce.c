// SPDX-License-Identifier: Apache-2.0
// 24-core Fused Weighted-ReLU Head Reduction (0 SFU LUTs, single HBM pass):
//   scores  : {width, num_heads, rows} BF16
//   weights : {num_heads, rows}        BF16 (weights_bf16 != 0) or FP32 (weights_bf16 == 0)
//   out     : {width, rows}            FP32
//   Computes out[r, c] = sum_{h=0}^{H-1} max(scores[r, h, c], 0.0f) * weights[r, h]
//   with 4-way interleaved FP32 accumulation and separate full/tail loops (no partial if-conv).

void main(tensor scores, tensor weights, tensor out, int weights_bf16) {
  const int W = get_dim_size(out, 0);
  const int R = get_dim_size(out, 1);
  const int H = get_dim_size(scores, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[1], R);
  const int cb_beg = beg[0];
  const int cb_end = end[0];
  const int cb_full_end = s_i32_min(cb_end, W >> 7);

  float w_slm[128];

  for (int r = beg[1]; r < r_end; ++r) {
    // Load weights[r, 0..H-1] into scalar SLM once per row (supports arbitrary H <= 128).
    if (weights_bf16 != 0) {
      for (int h = 0; h < H; ++h) {
        w_slm[h] = (float)s_bf16_ld_g(gen_addr((int5){h, r, 0, 0, 0}, weights));
      }
    } else {
      for (int h = 0; h < H; ++h) {
        w_slm[h] = s_f32_ld_g(gen_addr((int5){h, r, 0, 0, 0}, weights));
      }
    }

    int cb = cb_beg;
    // Full 128-element branchless loop (zero partial load/store if-conversion!).
    #pragma clang loop unroll(disable)
    for (; cb < cb_full_end; ++cb) {
      const int c = cb << 7;
      float64 a0 = 0.0f, b0 = 0.0f;
      float64 a1 = 0.0f, b1 = 0.0f;
      float64 a2 = 0.0f, b2 = 0.0f;
      float64 a3 = 0.0f, b3 = 0.0f;
      int h = 0;
      #pragma clang loop unroll(disable)
      for (; h + 4 <= H; h += 4) {
        const float w0 = w_slm[h + 0];
        const float w1 = w_slm[h + 1];
        const float w2 = w_slm[h + 2];
        const float w3 = w_slm[h + 3];
        const float128 s0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, h + 0, r, 0, 0}, scores), SW_LINEAR);
        const float128 s1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, h + 1, r, 0, 0}, scores), SW_LINEAR);
        const float128 s2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, h + 2, r, 0, 0}, scores), SW_LINEAR);
        const float128 s3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, h + 3, r, 0, 0}, scores), SW_LINEAR);
        a0 = v_f32_mac_b(v_f32_max_b(s0.v1, 0.0f), w0, a0, 0);
        b0 = v_f32_mac_b(v_f32_max_b(s0.v2, 0.0f), w0, b0, 0);
        a1 = v_f32_mac_b(v_f32_max_b(s1.v1, 0.0f), w1, a1, 0);
        b1 = v_f32_mac_b(v_f32_max_b(s1.v2, 0.0f), w1, b1, 0);
        a2 = v_f32_mac_b(v_f32_max_b(s2.v1, 0.0f), w2, a2, 0);
        b2 = v_f32_mac_b(v_f32_max_b(s2.v2, 0.0f), w2, b2, 0);
        a3 = v_f32_mac_b(v_f32_max_b(s3.v1, 0.0f), w3, a3, 0);
        b3 = v_f32_mac_b(v_f32_max_b(s3.v2, 0.0f), w3, b3, 0);
      }
      float64 acc0 = ((a0 + a1) + a2) + a3;
      float64 acc1 = ((b0 + b1) + b2) + b3;
      for (; h < H; ++h) {
        const float wh = w_slm[h];
        const float128 sh = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, h, r, 0, 0}, scores), SW_LINEAR);
        acc0 = v_f32_mac_b(v_f32_max_b(sh.v1, 0.0f), wh, acc0, 0);
        acc1 = v_f32_mac_b(v_f32_max_b(sh.v2, 0.0f), wh, acc1, 0);
      }
      v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out, acc0);
      v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out, acc1);
    }

    // Tail < 128 elements (runs at most once per row).
    if (cb < cb_end) {
      const int c = cb << 7;
      const int rem = W - c;
      if (rem > 0) {
        const char cnt = (char)(rem - 1);
        float64 acc0 = 0.0f, acc1 = 0.0f;
        for (int h = 0; h < H; ++h) {
          const float wh = w_slm[h];
          const float128 sh = convert_bfloat128_to_float128(
              v_bf16_ld_tnsr_partial_b((int5){c, h, r, 0, 0}, scores, cnt, 0), SW_LINEAR);
          acc0 = v_f32_mac_b(v_f32_max_b(sh.v1, 0.0f), wh, acc0, 0);
          acc1 = v_f32_mac_b(v_f32_max_b(sh.v2, 0.0f), wh, acc1, 0);
        }
        const int r0 = s_i32_min(64, rem);
        const int r1 = s_i32_max(0, rem - 64);
        v_f32_st_tnsr_partial((int5){c, r, 0, 0, 0}, out, acc0, (char)(r0 - 1), 0);
        if (r1 > 0) {
          v_f32_st_tnsr_partial((int5){c + 64, r, 0, 0, 0}, out, acc1, (char)(r1 - 1), 0);
        }
      }
    }
  }
}
