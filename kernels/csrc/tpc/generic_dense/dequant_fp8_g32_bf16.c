// SPDX-License-Identifier: Apache-2.0
// Pure-VPU OCP FP8 (E4M3FN) [K, N] + UE8M0 [K/32, N/32] -> BF16 [K, N] dequantizer.
// Matches PyTorch CPU (w_fp8.float32() * s_e8m0.float32()).bfloat16() bit-for-bit,
// including all OCP E4M3FN subnormals, +-0.0, and UE8M0 e == 0 (2^-127).
static inline float e8m0_to_f32_normal(int u) {
  union {
    unsigned bits;
    float f;
  } cvt;
  // For u == 0 (2^-127), emit normal 2^-126 here and pair with a 0.5f pre-scale
  // so Gaudi2 VPU FTZ never flushes the subnormal 2^-127 scale input to zero.
  cvt.bits = (u == 0) ? 0x00800000u : ((u >= 255) ? 0x7fc00000u : ((unsigned)u << 23));
  return cvt.f;
}

static inline float64 decode_ocp_e4m3_64(uint64 b) {
  uint64 sign = (b & 0x80u) << 24;
  uint64 exp4 = (b >> 3) & 0xFu;
  uint64 mant = b & 0x7u;
  uint64 norm_bits = sign | ((exp4 + 120u) << 23) | (mant << 20);
  float64 sub_mag = v_convert_i32_to_f32_b((int64)mant, SW_RHNE) * (1.0f / 512.0f);
  uint64 sub_bits = sign | ((uint64)sub_mag & 0x7fffffffu);
  return (float64)v_u32_sel_eq_u32_b(exp4, 0u, sub_bits, norm_bits);
}

void main(tensor weight_u8, tensor scales_u8, tensor dst_bf16) {
  const int K = get_dim_size(weight_u8, 0);
  const int N = get_dim_size(weight_u8, 1);
  const int k_groups = get_dim_size(scales_u8, 0);
  const int n_blocks = get_dim_size(scales_u8, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();
  const int nb_end = s_i32_min(end[1], n_blocks);
  const int k_aligned_128 = ((K & 127) == 0);
  const int kb_begin = k_aligned_128 ? begin[0] : 0;
  const int kb_end = k_aligned_128 ? end[0] : ((K + 127) >> 7);

  for (int nb = begin[1]; nb < nb_end; ++nb) {
    const int row0 = nb << 5;
    if (row0 >= N) continue;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
      const int k0 = kb << 7;
      if (k0 >= K) continue;
      const int valid_k = s_i32_min(128, K - k0);
      const int grp0 = kb << 2;
      int u0 = (int)s_u8_ld_g(gen_addr((int5){grp0, nb, 0, 0, 0}, scales_u8));
      int u1 = (grp0 + 1 < k_groups)
                   ? (int)s_u8_ld_g(gen_addr((int5){grp0 + 1, nb, 0, 0, 0}, scales_u8))
                   : -1;
      int u2 = (grp0 + 2 < k_groups)
                   ? (int)s_u8_ld_g(gen_addr((int5){grp0 + 2, nb, 0, 0, 0}, scales_u8))
                   : -1;
      int u3 = (grp0 + 3 < k_groups)
                   ? (int)s_u8_ld_g(gen_addr((int5){grp0 + 3, nb, 0, 0, 0}, scales_u8))
                   : -1;
      float s0 = e8m0_to_f32_normal(u0);
      float s1 = (u1 >= 0) ? e8m0_to_f32_normal(u1) : 0.0f;
      float s2 = (u2 >= 0) ? e8m0_to_f32_normal(u2) : 0.0f;
      float s3 = (u3 >= 0) ? e8m0_to_f32_normal(u3) : 0.0f;
      float h0 = (u0 == 0) ? 0.5f : 1.0f;
      float h1 = (u1 == 0) ? 0.5f : 1.0f;
      float h2 = (u2 == 0) ? 0.5f : 1.0f;
      float h3 = (u3 == 0) ? 0.5f : 1.0f;
      float64 sc_lo = v_f32_sel_less_i32_b(lane, 32, s0, s1);
      float64 sc_hi = v_f32_sel_less_i32_b(lane, 32, s2, s3);
      float64 hf_lo = v_f32_sel_less_i32_b(lane, 32, h0, h1);
      float64 hf_hi = v_f32_sel_less_i32_b(lane, 32, h2, h3);

      const char cnt = (char)(valid_k - 1);
      int5 pos = {k0, row0, 0, 0, 0};
      #pragma clang loop unroll_count(2)
      for (int r = 0; r < 32; ++r) {
        uchar256 raw_u8 = v_u8_ld_tnsr_partial_b(pos, weight_u8, cnt, 0);
        ushort256 u16 = convert_uchar256_to_ushort256(raw_u8, SW_LINEAR);
        uint128 u = convert_ushort128_to_uint128(u16.v1, SW_LINEAR);
        float128 y = {(decode_ocp_e4m3_64(u.v1) * hf_lo) * sc_lo,
                      (decode_ocp_e4m3_64(u.v2) * hf_hi) * sc_hi};
        bfloat128 bf = convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE);
        if (valid_k == 128) {
          v_bf16_st_tnsr(pos, dst_bf16, bf);
        } else {
          v_bf16_st_tnsr_partial(pos, dst_bf16, bf, cnt, 0);
        }
        pos[1] += 1;
      }
    }
  }
}
