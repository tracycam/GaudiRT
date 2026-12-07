// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 128-wide BF16 OCP FP8 (E4M3FN) [K, N] + UE8M0 [K/32, N/32] -> BF16 [K, N] dequantizer.
// Matches PyTorch CPU (w_fp8.float32() * s_e8m0.float32()).bfloat16() bit-for-bit across all
// 65,536 (weight_u8, scale_u8) combinations, including OCP E4M3FN subnormals, +-0.0, NaN, and
// UE8M0 e == 0 (2^-127).
//
// Hot path (K % 256 == 0): full 256-byte aligned v_u8_ld_tnsr_b -> two 128-wide pure-BF16
// decodes + v_bf16_mul_b -> two full 256-byte v_bf16_st_tnsr (zero partial loads/stores,
// zero FP32 conversions, zero inner branches).

static inline unsigned short e8m0_to_bf16_bits(int u) {
  if (u == 0) return (unsigned short)0x0080u;      // 2^-126 (paired with 0.5x pre-scale)
  if (u >= 255) return (unsigned short)0x7FC0u;    // NaN
  return (unsigned short)((unsigned)u << 7);       // exact power of 2: 2^(u - 127)
}

static inline bfloat128 build_scale_vec_128(ushort128 grp_id, int u0, int u1, int u2, int u3) {
  unsigned short b0 = e8m0_to_bf16_bits(u0);
  unsigned short b1 = e8m0_to_bf16_bits(u1);
  unsigned short b2 = e8m0_to_bf16_bits(u2);
  unsigned short b3 = e8m0_to_bf16_bits(u3);
  ushort128 lo = v_u16_sel_eq_u16_b(grp_id, (unsigned short)0u, b0, b1);
  ushort128 hi = v_u16_sel_eq_u16_b(grp_id, (unsigned short)2u, b2, b3);
  return (bfloat128)v_u16_sel_less_u16_b(grp_id, (unsigned short)2u, lo, hi);
}

static inline bfloat128 build_half_vec_128(ushort128 grp_id, int u0, int u1, int u2, int u3) {
  unsigned short h0 = (u0 == 0) ? (unsigned short)0x3F00u : (unsigned short)0x3F80u;
  unsigned short h1 = (u1 == 0) ? (unsigned short)0x3F00u : (unsigned short)0x3F80u;
  unsigned short h2 = (u2 == 0) ? (unsigned short)0x3F00u : (unsigned short)0x3F80u;
  unsigned short h3 = (u3 == 0) ? (unsigned short)0x3F00u : (unsigned short)0x3F80u;
  ushort128 lo = v_u16_sel_eq_u16_b(grp_id, (unsigned short)0u, h0, h1);
  ushort128 hi = v_u16_sel_eq_u16_b(grp_id, (unsigned short)2u, h2, h3);
  return (bfloat128)v_u16_sel_less_u16_b(grp_id, (unsigned short)2u, lo, hi);
}

static inline bfloat128 decode_ocp_e4m3_bf16_128(ushort128 u) {
  // Gaudi2 hardware v_convert_f8_to_bf16_b decodes all 240 codes in 0x00..0x77 / 0x80..0xF7
  // (including -0.0 and all E4M3 subnormals) plus NaN (0x7F/0xFF) in 1 VPU cycle.
  // Only the 14 finite OCP codes with exp4==15 (0x78..0x7E / 0xF8..0xFE = +-256..+-448)
  // differ from IEEE f8_143 and are patched via unsigned wraparound (lo7 - 0x78 < 7).
  bfloat128 w = v_convert_f8_to_bf16_b((minifloat256)u);
  ushort128 lo7 = u & (unsigned short)0x7Fu;
  ushort128 hi_bf = ((u & (unsigned short)0x80u) << (unsigned short)8) |
                    ((lo7 << (unsigned short)4) + (unsigned short)0x3C00u);
  return (bfloat128)v_u16_sel_less_u16_b(lo7 - (unsigned short)0x78u, (unsigned short)7u,
                                         hi_bf, (ushort128)w);
}

void main(tensor weight_u8, tensor scales_u8, tensor dst_bf16) {
  const int K = get_dim_size(weight_u8, 0);
  const int N = get_dim_size(weight_u8, 1);
  const int k_groups = get_dim_size(scales_u8, 0);
  const int n_blocks = get_dim_size(scales_u8, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const ushort128 grp_id = (ushort128)read_lane_id_2b_b() >> (unsigned short)5;  // 0,1,2,3 across 128 lanes
  const int nb_end = s_i32_min(end[1], n_blocks);

  if ((K & 255) == 0) {
    const int kb_end = s_i32_min(end[0], K >> 8);
    for (int nb = begin[1]; nb < nb_end; ++nb) {
      const int row0 = nb << 5;
      if (row0 >= N) continue;
      for (int kb = begin[0]; kb < kb_end; ++kb) {
        const int k0 = kb << 8;
        const int grp0 = kb << 3;
        int u0 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 0, nb, 0, 0, 0}, scales_u8));
        int u1 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 1, nb, 0, 0, 0}, scales_u8));
        int u2 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 2, nb, 0, 0, 0}, scales_u8));
        int u3 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 3, nb, 0, 0, 0}, scales_u8));
        int u4 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 4, nb, 0, 0, 0}, scales_u8));
        int u5 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 5, nb, 0, 0, 0}, scales_u8));
        int u6 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 6, nb, 0, 0, 0}, scales_u8));
        int u7 = (int)s_u8_ld_g(gen_addr((int5){grp0 + 7, nb, 0, 0, 0}, scales_u8));
        bfloat128 sc0 = build_scale_vec_128(grp_id, u0, u1, u2, u3);
        bfloat128 sc1 = build_scale_vec_128(grp_id, u4, u5, u6, u7);
        const int any_zero = ((u0 == 0) | (u1 == 0) | (u2 == 0) | (u3 == 0) |
                              (u4 == 0) | (u5 == 0) | (u6 == 0) | (u7 == 0));
        int5 pos0 = {k0, row0, 0, 0, 0};
        int5 pos1 = {k0 + 128, row0, 0, 0, 0};
        if (!any_zero) {
          #pragma clang loop unroll_count(4)
          for (int r = 0; r < 32; ++r) {
            uchar256 raw = v_u8_ld_tnsr_b(pos0, weight_u8);
            ushort256 u16 = convert_uchar256_to_ushort256(raw, SW_LINEAR);
            bfloat128 y0 = v_bf16_mul_b(decode_ocp_e4m3_bf16_128(u16.v1), sc0);
            bfloat128 y1 = v_bf16_mul_b(decode_ocp_e4m3_bf16_128(u16.v2), sc1);
            v_bf16_st_tnsr(pos0, dst_bf16, y0);
            v_bf16_st_tnsr(pos1, dst_bf16, y1);
            pos0[1] += 1;
            pos1[1] += 1;
          }
        } else {
          bfloat128 hf0 = build_half_vec_128(grp_id, u0, u1, u2, u3);
          bfloat128 hf1 = build_half_vec_128(grp_id, u4, u5, u6, u7);
          #pragma clang loop unroll_count(2)
          for (int r = 0; r < 32; ++r) {
            uchar256 raw = v_u8_ld_tnsr_b(pos0, weight_u8);
            ushort256 u16 = convert_uchar256_to_ushort256(raw, SW_LINEAR);
            bfloat128 y0 = v_bf16_mul_b(v_bf16_mul_b(decode_ocp_e4m3_bf16_128(u16.v1), hf0), sc0);
            bfloat128 y1 = v_bf16_mul_b(v_bf16_mul_b(decode_ocp_e4m3_bf16_128(u16.v2), hf1), sc1);
            v_bf16_st_tnsr(pos0, dst_bf16, y0);
            v_bf16_st_tnsr(pos1, dst_bf16, y1);
            pos0[1] += 1;
            pos1[1] += 1;
          }
        }
      }
    }
    return;
  }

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
                   : 127;
      int u2 = (grp0 + 2 < k_groups)
                   ? (int)s_u8_ld_g(gen_addr((int5){grp0 + 2, nb, 0, 0, 0}, scales_u8))
                   : 127;
      int u3 = (grp0 + 3 < k_groups)
                   ? (int)s_u8_ld_g(gen_addr((int5){grp0 + 3, nb, 0, 0, 0}, scales_u8))
                   : 127;
      bfloat128 sc = build_scale_vec_128(grp_id, u0, u1, u2, u3);
      bfloat128 hf = build_half_vec_128(grp_id, u0, u1, u2, u3);
      const char cnt = (char)(valid_k - 1);
      int5 pos = {k0, row0, 0, 0, 0};
      #pragma clang loop unroll_count(2)
      for (int r = 0; r < 32; ++r) {
        uchar256 raw_u8 = v_u8_ld_tnsr_partial_b(pos, weight_u8, cnt, 0);
        ushort256 u16 = convert_uchar256_to_ushort256(raw_u8, SW_LINEAR);
        bfloat128 bf = v_bf16_mul_b(v_bf16_mul_b(decode_ocp_e4m3_bf16_128(u16.v1), hf), sc);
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
