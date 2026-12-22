// SPDX-License-Identifier: Apache-2.0
// Pure on-device 24-core 0-LUT bit-exact OCP UE8M0 block-FP8 -> channel-scaled Gaudi2 IEEE-143 FP8
// packer (zero D2H, zero CPU loop, zero H2D).
//
// Inputs:
//   src     : {K, N} UINT8   (row-major [N, K] float8_e4m3fn raw bits, including e=15 finite 256..448)
//   scale   : {kb, nb} UINT8 (row-major [ceil(N/bn), ceil(K/bk)] float8_e8m0fnu raw exponent bytes)
// Outputs:
//   dst     : {K, N} UINT8   (row-major [N, K] Gaudi2 IEEE-143 FP8, max magnitude <= 240.0)
//   channel : {N} FP32       (exact power-of-2 channel scales 2^e_ch, or 1.0f for all-zero rows)
//
// Supported bk: 16, 32, 64, or any positive multiple of 128. Any positive bn >= 1 is supported.
// Exact bit-for-bit parity with IEEE-754 FP32 `(w * 2^(es - 127)) / 2^e_ch` round-to-nearest-even.

static inline short128 load_es_vec_128(tensor scale, int sr, int k, int bk, int kb,
                                       int sb_large, short128 lid) {
  if (bk == 32) {
    const int sb = k >> 5;
    const short s0 = (sb < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb, sr, 0, 0, 0}, scale)) : (short)0;
    const short s1 = (sb + 1 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 1, sr, 0, 0, 0}, scale)) : (short)0;
    const short s2 = (sb + 2 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 2, sr, 0, 0, 0}, scale)) : (short)0;
    const short s3 = (sb + 3 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 3, sr, 0, 0, 0}, scale)) : (short)0;
    const short128 lo = v_i16_sel_less_i16_b(lid, 32, (short128)s0, (short128)s1);
    const short128 hi = v_i16_sel_less_i16_b(lid, 96, (short128)s2, (short128)s3);
    return v_i16_sel_less_i16_b(lid, 64, lo, hi);
  }
  if (bk == 64) {
    const int sb = k >> 6;
    const short s0 = (sb < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb, sr, 0, 0, 0}, scale)) : (short)0;
    const short s1 = (sb + 1 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 1, sr, 0, 0, 0}, scale)) : (short)0;
    return v_i16_sel_less_i16_b(lid, 64, (short128)s0, (short128)s1);
  }
  if (bk == 16) {
    const int sb = k >> 4;
    const short s0 = (sb < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb, sr, 0, 0, 0}, scale)) : (short)0;
    const short s1 = (sb + 1 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 1, sr, 0, 0, 0}, scale)) : (short)0;
    const short s2 = (sb + 2 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 2, sr, 0, 0, 0}, scale)) : (short)0;
    const short s3 = (sb + 3 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 3, sr, 0, 0, 0}, scale)) : (short)0;
    const short s4 = (sb + 4 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 4, sr, 0, 0, 0}, scale)) : (short)0;
    const short s5 = (sb + 5 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 5, sr, 0, 0, 0}, scale)) : (short)0;
    const short s6 = (sb + 6 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 6, sr, 0, 0, 0}, scale)) : (short)0;
    const short s7 = (sb + 7 < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb + 7, sr, 0, 0, 0}, scale)) : (short)0;
    const short128 p01 = v_i16_sel_less_i16_b(lid, 16, (short128)s0, (short128)s1);
    const short128 p23 = v_i16_sel_less_i16_b(lid, 48, (short128)s2, (short128)s3);
    const short128 p45 = v_i16_sel_less_i16_b(lid, 80, (short128)s4, (short128)s5);
    const short128 p67 = v_i16_sel_less_i16_b(lid, 112, (short128)s6, (short128)s7);
    const short128 lo = v_i16_sel_less_i16_b(lid, 32, p01, p23);
    const short128 hi = v_i16_sel_less_i16_b(lid, 96, p45, p67);
    return v_i16_sel_less_i16_b(lid, 64, lo, hi);
  }
  const short s0 = (sb_large < kb) ? (short)s_u8_ld_g(gen_addr((int5){sb_large, sr, 0, 0, 0}, scale)) : (short)0;
  return (short128)s0;
}

void main(tensor src, tensor scale, tensor dst, tensor channel, int bn, int bk, int kb) {
  const int K = get_dim_size(src, 0);
  const int N = get_dim_size(src, 1);

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_beg = beg[0];
  const int r_end = s_i32_min(end[0], N);
  if (r_beg >= r_end) return;

  const short128 lid = (short128)read_lane_id_2b_b();

  int sr = 0;
  int next_sr_row = bn;
  while (next_sr_row <= r_beg) {
    ++sr;
    next_sr_row += bn;
  }

  for (int r = r_beg; r < r_end; ++r) {
    if (r >= next_sr_row) {
      ++sr;
      next_sr_row += bn;
    }

    // Pass 1: find exact maximum (e_norm + es) across all nonzero elements in row r.
    short128 vmax = (short128)(short)(-1000);
    int sb_large = 0;
    int next_sb_k = bk;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < K; k += 128) {
      if (bk >= 128 && k >= next_sb_k) {
        ++sb_large;
        next_sb_k += bk;
      }
      const short128 raw = (short128)v_u8_ld_tnsr_b(
          (int5){k, r, 0, 0, 0}, src, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
      const short128 a = raw & (short128)(short)0x7F;
      short128 e_norm = a >> 3;
      e_norm = v_i16_sel_less_i16_b(a, 8, (short128)(short)0, e_norm);
      e_norm = v_i16_sel_less_i16_b(a, 4, (short128)(short)(-1), e_norm);
      e_norm = v_i16_sel_less_i16_b(a, 2, (short128)(short)(-2), e_norm);
      e_norm = v_i16_sel_eq_i16_b(a, 0, (short128)(short)(-1000), e_norm);

      const short128 es = load_es_vec_128(scale, sr, k, bk, kb, sb_large, lid);
      // Exclude zero (a == 0) and NaN inputs (E4M3FN a == 0x7F or UE8M0 es == 255) from max_e_v.
      short128 ev = v_i16_sel_eq_i16_b(a, 0, (short128)(short)(-1000), e_norm + es);
      ev = v_i16_sel_eq_i16_b(a, 0x7F, (short128)(short)(-1000), ev);
      ev = v_i16_sel_eq_i16_b(es, 255, (short128)(short)(-1000), ev);
      vmax = v_i16_max_b(vmax, ev);
    }

    // Reduce short128 vmax -> exact broadcast int64 max_e_v (all lanes identical, in [-1000, 269]).
    const int64 vmax_i32 = (int64)vmax;
    const int64 lo_i32 = (vmax_i32 << 16) >> 16;
    const int64 hi_i32 = vmax_i32 >> 16;
    const int64 vm = v_i32_max_b(lo_i32, hi_i32);
    const float64 mf = v_f32_reduce_nolut_max(v_convert_i32_to_f32_b(vm, SW_RHNE));
    const int64 max_e_v = v_convert_f32_to_i32_b(mf, SW_RHNE);

    // Clamp e_ch_nz to [-126, 127] so `(e_ch_nz + 127) << 23` stays finite FP32 (max 2^127),
    // preventing es == 254 (e_norm == 15 -> max_e_v == 269) from overflowing channel scale to +Inf.
    const int64 e_ch_nz = v_i32_min_b(v_i32_max_b(max_e_v - 141, -126), 127);
    const int64 e_ch_v = v_i32_sel_grt_i32_b(max_e_v, -500, e_ch_nz, 0);
    const uint64 ch_bits_nz = ((uint64)(e_ch_nz + 127)) << 23u;
    const uint64 ch_bits_v = v_u32_sel_grt_i32_b(max_e_v, -500, ch_bits_nz, 0x3F800000u);
    v_u32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, channel, ch_bits_v, 0, 0);

    // Broadcast 16-bit (127 + e_ch) to all 128 lanes of short128 (zero scalar extraction).
    const int64 bias_lo = (e_ch_v + 127) & 0xFFFF;
    const short128 ch_bias = (short128)(bias_lo | (bias_lo << 16));

    // Pass 2: exact bit-exact rescaling (w * 2^(es - 127)) / 2^e_ch with RNE subnormal rounding.
    sb_large = 0;
    next_sb_k = bk;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < K; k += 128) {
      if (bk >= 128 && k >= next_sb_k) {
        ++sb_large;
        next_sb_k += bk;
      }
      const short128 raw = (short128)v_u8_ld_tnsr_b(
          (int5){k, r, 0, 0, 0}, src, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
      const short128 sign = raw & (short128)(short)0x80;
      const short128 a = raw & (short128)(short)0x7F;

      // Normalize nonzero OCP E4M3FN magnitude into (e_norm in [-2..15], m_norm in [0..7]).
      short128 e_norm = a >> 3;
      e_norm = v_i16_sel_less_i16_b(a, 8, (short128)(short)0, e_norm);
      e_norm = v_i16_sel_less_i16_b(a, 4, (short128)(short)(-1), e_norm);
      e_norm = v_i16_sel_less_i16_b(a, 2, (short128)(short)(-2), e_norm);

      short128 m_norm = a & (short128)(short)7;
      m_norm = v_i16_sel_less_i16_b(a, 8, (a & (short128)(short)3) << 1, m_norm);
      m_norm = v_i16_sel_less_i16_b(a, 4, (a & (short128)(short)1) << 2, m_norm);
      m_norm = v_i16_sel_less_i16_b(a, 2, (short128)(short)0, m_norm);

      const short128 es = load_es_vec_128(scale, sr, k, bk, kb, sb_large, lid);
      const short128 e_new = e_norm + (es - ch_bias);

      // Normal path (e_new >= 1): saturate e_new >= 15 (only possible at es==254, e_ch==127)
      // to max finite IEEE-143 magnitude 0x77 (240.0) so finite values never spill to Inf/NaN.
      const short128 mag_norm = v_i16_sel_grt_i16_b(
          e_new, 14, (short128)(short)0x77, (e_new << 3) | m_norm);

      // Subnormal/underflow path (e_new <= 0, sh = 1 - e_new >= 1): exact RNE rounding.
      const short128 sig = m_norm + (short128)(short)8;
      const short128 sh = (short128)(short)1 - e_new;

      const short128 q1 = sig >> 1;
      const short128 r1 = q1 + (sig & (short128)(short)1 & q1);

      const short128 q2 = sig >> 2;
      const short128 rem2 = sig & (short128)(short)3;
      const short128 rup2_gt = v_i16_sel_grt_i16_b(rem2, 2, (short128)(short)1, (short128)(short)0);
      const short128 rup2_eq = v_i16_sel_eq_i16_b(rem2, 2, q2 & (short128)(short)1, (short128)(short)0);
      const short128 r2 = q2 + (rup2_gt | rup2_eq);

      const short128 r3 = v_i16_sel_less_i16_b(sig, 12, (short128)(short)1, (short128)(short)2);
      const short128 r4 = v_i16_sel_grt_i16_b(sig, 8, (short128)(short)1, (short128)(short)0);

      short128 mag_sub = (short128)(short)0;
      mag_sub = v_i16_sel_eq_i16_b(sh, 4, r4, mag_sub);
      mag_sub = v_i16_sel_eq_i16_b(sh, 3, r3, mag_sub);
      mag_sub = v_i16_sel_eq_i16_b(sh, 2, r2, mag_sub);
      mag_sub = v_i16_sel_eq_i16_b(sh, 1, r1, mag_sub);

      short128 mag_out = v_i16_sel_grt_i16_b(e_new, 0, mag_norm, mag_sub);
      mag_out = v_i16_sel_eq_i16_b(a, 0, (short128)(short)0, mag_out);
      // Preserve E4M3FN NaN (a == 0x7F) and UE8M0 NaN (es == 255) as IEEE-143 NaN (0x7F).
      mag_out = v_i16_sel_eq_i16_b(a, 0x7F, (short128)(short)0x7F, mag_out);
      mag_out = v_i16_sel_eq_i16_b(es, 255, (short128)(short)0x7F, mag_out);
      const short128 out128 = sign | mag_out;

      v_u16_st_tnsr((int5){k, r, 0, 0, 0}, dst, (ushort128)out128, SW_PACK | SW_PCK_16_TO_8);
    }
  }
}
