// SPDX-License-Identifier: Apache-2.0
// 24-core Block-FP8 128x128 -> BF16 weight dequantizer into SRAM (0-LUT).
// Dequantizes `e_count` consecutive experts starting at `e_start` from canonical
// w_fp8 {N, K, E_local} + w_scale {ceil(N/128), ceil(K/128), E_local} into
// w_bf16 {N, K, e_count} for 2-slot SRAM Ping-Pong overlapped with 2xMME GEMMs.
void main(tensor w_fp8, tensor w_scale, tensor w_bf16, int e_start, int e_count) {
  const int N = get_dim_size(w_fp8, 0);
  const int K = get_dim_size(w_fp8, 1);
  const int n_nb2 = (N + 255) >> 8;
  const int n_kb = (K + 127) >> 7;
  const int tiles_per_e = n_kb * n_nb2;
  const int total_tiles = e_count * tiles_per_e;
  const int wid = get_index_space_offset()[0];

  for (int t = wid; t < total_tiles; t += 24) {
    int rem = t;
    int e_off = 0;
    while (rem >= tiles_per_e) { rem -= tiles_per_e; ++e_off; }
    int kb = 0;
    while (rem >= n_nb2) { rem -= n_nb2; ++kb; }
    const int nb2 = rem;
    const int nb0 = nb2 << 1;
    const int n0  = nb0 << 7;
    const int has_hi = (n0 + 128 < N);

    const int le = e_start + e_off;
    const int k0 = kb << 7;
    const int k_end = s_i32_min(K, k0 + 128);

    const bfloat128 sc0 = (bfloat128)(bf16)s_f32_ld_g(gen_addr((int5){nb0, kb, le, 0, 0}, w_scale));
    const bfloat128 sc1 = has_hi
        ? (bfloat128)(bf16)s_f32_ld_g(gen_addr((int5){nb0 + 1, kb, le, 0, 0}, w_scale))
        : sc0;

    int5 sp0 = {n0, k0, le, 0, 0};
    int5 sp1 = {n0 + 128, k0, le, 0, 0};
    int5 dp0 = {n0, k0, e_off, 0, 0};
    int5 dp1 = {n0 + 128, k0, e_off, 0, 0};

    int k = k0;
    if (has_hi) {
      #pragma clang loop unroll(disable)
      for (; k + 4 <= k_end; k += 4) {
        minifloat256 a0 = v_f8_ld_tnsr_b(sp0, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp0[1] += 1;
        minifloat256 b0 = v_f8_ld_tnsr_b(sp1, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp1[1] += 1;
        minifloat256 a1 = v_f8_ld_tnsr_b(sp0, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp0[1] += 1;
        minifloat256 b1 = v_f8_ld_tnsr_b(sp1, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp1[1] += 1;
        minifloat256 a2 = v_f8_ld_tnsr_b(sp0, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp0[1] += 1;
        minifloat256 b2 = v_f8_ld_tnsr_b(sp1, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp1[1] += 1;
        minifloat256 a3 = v_f8_ld_tnsr_b(sp0, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp0[1] += 1;
        minifloat256 b3 = v_f8_ld_tnsr_b(sp1, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp1[1] += 1;

        bfloat128 fa0 = v_convert_f8_to_bf16_b(a0);
        bfloat128 fb0 = v_convert_f8_to_bf16_b(b0);
        bfloat128 fa1 = v_convert_f8_to_bf16_b(a1);
        bfloat128 fb1 = v_convert_f8_to_bf16_b(b1);
        bfloat128 fa2 = v_convert_f8_to_bf16_b(a2);
        bfloat128 fb2 = v_convert_f8_to_bf16_b(b2);
        bfloat128 fa3 = v_convert_f8_to_bf16_b(a3);
        bfloat128 fb3 = v_convert_f8_to_bf16_b(b3);

        v_bf16_st_tnsr(dp0, w_bf16, fa0 * sc0); dp0[1] += 1;
        v_bf16_st_tnsr(dp1, w_bf16, fb0 * sc1); dp1[1] += 1;
        v_bf16_st_tnsr(dp0, w_bf16, fa1 * sc0); dp0[1] += 1;
        v_bf16_st_tnsr(dp1, w_bf16, fb1 * sc1); dp1[1] += 1;
        v_bf16_st_tnsr(dp0, w_bf16, fa2 * sc0); dp0[1] += 1;
        v_bf16_st_tnsr(dp1, w_bf16, fb2 * sc1); dp1[1] += 1;
        v_bf16_st_tnsr(dp0, w_bf16, fa3 * sc0); dp0[1] += 1;
        v_bf16_st_tnsr(dp1, w_bf16, fb3 * sc1); dp1[1] += 1;
      }
      for (; k < k_end; ++k) {
        minifloat256 a0 = v_f8_ld_tnsr_b(sp0, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp0[1] += 1;
        minifloat256 b0 = v_f8_ld_tnsr_b(sp1, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp1[1] += 1;
        v_bf16_st_tnsr(dp0, w_bf16, v_convert_f8_to_bf16_b(a0) * sc0); dp0[1] += 1;
        v_bf16_st_tnsr(dp1, w_bf16, v_convert_f8_to_bf16_b(b0) * sc1); dp1[1] += 1;
      }
    } else {
      for (; k < k_end; ++k) {
        minifloat256 a0 = v_f8_ld_tnsr_b(sp0, w_fp8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1); sp0[1] += 1;
        v_bf16_st_tnsr(dp0, w_bf16, v_convert_f8_to_bf16_b(a0) * sc0); dp0[1] += 1;
      }
    }
  }
}
