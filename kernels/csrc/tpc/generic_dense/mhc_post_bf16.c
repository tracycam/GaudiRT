// SPDX-License-Identifier: Apache-2.0
// 24-core single-read 4-stream mHC post-mix:
// out[t, s, k] = post[t, s] * x[t, k] + sum_{j=0..3} comb[t, j*4 + s] * residual[t, j, k].
// x: BF16 {H, T}, residual: BF16 {H, 4, T}, post: FP32 {4, T}, comb: FP32 {16, T}, out: BF16 {H, 4, T}.
// Reads x and all 4 residual streams ONCE per 128-BF16 tile (5 loads, 4 stores -> 4x less HBM read traffic).
void main(tensor x, tensor residual, tensor post, tensor comb, tensor out) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[1]; t < end[1]; ++t) {
    float p[4], c[16];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
      p[i] = s_f32_ld_g(gen_addr((int5){i, t, 0, 0, 0}, post));
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i)
      c[i] = s_f32_ld_g(gen_addr((int5){i, t, 0, 0, 0}, comb));
    for (int kt = begin[0]; kt < end[0]; ++kt) {
      const int k = kt * 128;
      float128 q = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, x), SW_LINEAR);
      float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 0, t, 0, 0}, residual), SW_LINEAR);
      float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 1, t, 0, 0}, residual), SW_LINEAR);
      float128 c_s = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 2, t, 0, 0}, residual), SW_LINEAR);
      float128 d = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, 3, t, 0, 0}, residual), SW_LINEAR);
      #pragma clang loop unroll(full)
      for (int s = 0; s < 4; ++s) {
        float128 res = {
            q.v1 * p[s] + (((a.v1 * c[s] + b.v1 * c[4 + s]) + c_s.v1 * c[8 + s]) + d.v1 * c[12 + s]),
            q.v2 * p[s] + (((a.v2 * c[s] + b.v2 * c[4 + s]) + c_s.v2 * c[8 + s]) + d.v2 * c[12 + s]),
        };
        v_bf16_st_tnsr((int5){k, s, t, 0, 0}, out,
                       convert_float128_to_bfloat128(res, SW_LINEAR | SW_RHNE));
      }
    }
  }
}
