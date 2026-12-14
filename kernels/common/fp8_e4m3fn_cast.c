// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT bit-exact OCP E4M3FN <-> FP32 conversion for Gaudi2 TPC.
//   TO_FP8 == 1 : common/f32_to_fp8_e4m3fn.o  (src: {num_elems} FP32  -> dst: {num_elems} UINT8)
//   TO_FP8 == 0 : common/fp8_e4m3fn_to_f32.o  (src: {num_elems} UINT8 -> dst: {num_elems} FP32)
// Index space: {ceil(num_elems / 256), 1, 1, 1, 1} (256 u8 = 256B = 1 cacheline).
// Matches IEEE-754 / PyTorch c10::Float8_e4m3fn (1-4-3, bias 7, max 448, RTNE, 0x7f/0xff NaN).

#ifndef TO_FP8
#define TO_FP8 1
#endif

#if TO_FP8 == 1

static inline unsigned int f32_bits_to_e4m3fn(unsigned int u) {
  const unsigned int sign = (u >> 24) & 0x80u;
  const unsigned int mag = u & 0x7FFFFFFFu;
  if (mag >= 0x7F800000u) {
    // Inf and NaN both map to signed NaN in OCP E4M3FN.
    return sign | 0x7Fu;
  }
  if (mag < 0x3C800000u) {
    // Subnormal E4M3FN range (|x| < 2^-6): round |x| * 2^9 to [0..8] via RTNE.
    // Values below 2^-10 round to 0; 2^-10 ties to even (0); >= 2^-6 - 2^-10 rounds up to 0x08 (2^-6).
    const unsigned int exp_f = mag >> 23;
    if (exp_f < 116u) {
      return sign;  // < 2^-11 strictly rounds to 0
    }
    const unsigned int mant_full = 0x800000u | (mag & 0x7FFFFFu);  // 24-bit significand
    // Value is mant_full * 2^(exp_f - 127 - 23) = mant_full * 2^(exp_f - 150).
    // In units of 2^-9, value is mant_full / 2^(141 - exp_f).
    const unsigned int sh = 141u - exp_f;  // in [15..25]
    const unsigned int q = mant_full >> sh;
    const unsigned int rem = mant_full & ((1u << sh) - 1u);
    const unsigned int half_bit = 1u << (sh - 1u);
    const unsigned int inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return sign | (q + inc);
  }
  if (mag > 0x43E80000u) {
    // Strictly > 464.0 rounds past 448 (0x7e) into NaN (0x7f), matching PyTorch Float8_e4m3fn.
    return sign | 0x7Fu;
  }
  const unsigned int f8_exp = (mag >> 23) - 120u;  // in [1..15]
  const unsigned int m23 = mag & 0x7FFFFFu;
  const unsigned int round_bias = 0x7FFFFu + ((m23 >> 20) & 1u);
  const unsigned int code = (((f8_exp << 23) | m23) + round_bias) >> 20;
  return sign | ((code >= 0x7Fu) ? 0x7Fu : code);
}

void main(tensor src, tensor dst, int num_elems) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;
    const int e1 = s_i32_min(num_elems, e0 + 256);
    #pragma clang loop unroll(disable)
    for (int e = e0; e < e1; ++e) {
      const unsigned int u = (unsigned int)s_i32_ld_g(gen_addr((int5){e, 0, 0, 0, 0}, src));
      const unsigned char b = (unsigned char)f32_bits_to_e4m3fn(u);
      s_u8_st_g(gen_addr((int5){e, 0, 0, 0, 0}, dst), b);
    }
  }
}

#else

static inline unsigned int e4m3fn_to_f32_bits(unsigned int b) {
  const unsigned int sign = (b & 0x80u) << 24;
  const unsigned int exp = (b >> 3) & 0x0Fu;
  const unsigned int mant = b & 0x07u;
  if (exp == 15u && mant == 7u) {
    return sign | 0x7FC00000u;
  }
  if (exp == 0u) {
    if (mant == 0u) return sign;
    if (mant >= 4u) {
      return sign | (120u << 23) | ((mant & 3u) << 21);
    }
    if (mant >= 2u) {
      return sign | (119u << 23) | ((mant & 1u) << 22);
    }
    return sign | (118u << 23);
  }
  return sign | ((exp + 120u) << 23) | (mant << 20);
}

void main(tensor src, tensor dst, int num_elems) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;
    const int e1 = s_i32_min(num_elems, e0 + 256);
    #pragma clang loop unroll(disable)
    for (int e = e0; e < e1; ++e) {
      const unsigned int b = (unsigned int)s_u8_ld_g(gen_addr((int5){e, 0, 0, 0, 0}, src));
      const unsigned int u = e4m3fn_to_f32_bits(b);
      s_i32_st_g(gen_addr((int5){e, 0, 0, 0, 0}, dst), (int)u);
    }
  }
}

#endif
