// SPDX-License-Identifier: Apache-2.0
// Residual and output are [T, 4 * width] (width % 128 == 0); comb[j,k] weights stream j into k.
void main(tensor x, tensor residual, tensor post, tensor comb, tensor out) {
  const int width = get_dim_size(x, 0);
  const int w2 = width * 2;
  const int w3 = width * 3;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[0]; t < end[0]; ++t) {
    for (int stream = 0; stream < 4; ++stream) {
      float p = s_f32_ld_g(gen_addr((int5){t, stream, 0, 0, 0}, post));
      float c0 = s_f32_ld_g(gen_addr((int5){t, stream, 0, 0, 0}, comb));
      float c1 = s_f32_ld_g(gen_addr((int5){t, 4+stream, 0, 0, 0}, comb));
      float c2 = s_f32_ld_g(gen_addr((int5){t, 8+stream, 0, 0, 0}, comb));
      float c3 = s_f32_ld_g(gen_addr((int5){t, 12+stream, 0, 0, 0}, comb));
      const int stream_off = stream * width;
      for (int k = 0; k < width; k += 128) {
        float128 q = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, x), SW_LINEAR);
        float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k, t, 0, 0, 0}, residual), SW_LINEAR);
        float128 b = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){width + k, t, 0, 0, 0}, residual), SW_LINEAR);
        float128 c = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){w2 + k, t, 0, 0, 0}, residual), SW_LINEAR);
        float128 d = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){w3 + k, t, 0, 0, 0}, residual), SW_LINEAR);
        float128 result = {q.v1*p + (((a.v1*c0 + b.v1*c1) + c.v1*c2) + d.v1*c3),
                           q.v2*p + (((a.v2*c0 + b.v2*c1) + c.v2*c2) + d.v2*c3)};
        v_bf16_st_tnsr((int5){stream_off + k, t, 0, 0, 0}, out, convert_float128_to_bfloat128(result, SW_LINEAR | SW_RHNE));
      }
    }
  }
}
