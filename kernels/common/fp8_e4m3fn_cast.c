// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD bit-exact OCP E4M3FN <-> FP32 conversion for Gaudi2 TPC.
//   TO_FP8 == 1 : common/f32_to_fp8_e4m3fn.o  (src: {num_elems} FP32  -> dst: {num_elems} UINT8)
//   TO_FP8 == 0 : common/fp8_e4m3fn_to_f32.o  (src: {num_elems} UINT8 -> dst: {num_elems} FP32)
// Index space: {ceil(num_elems / 256), 1, 1, 1, 1} (256 u8 = 256B = 1 cacheline per chunk).
// 100% 64-lane/256-lane SIMD vector loads/stores, zero scalar element loops, zero SFU LUTs.
// Matches PyTorch c10::Float8_e4m3fn (1-4-3, bias 7, max 448, RTNE, >464->0x7f NaN) bit-for-bit.

#ifndef TO_FP8
#define TO_FP8 1
#endif

#if TO_FP8 == 1

static inline uint64 f32_vec64_to_e4m3fn(uint64 u) {
  const uint64 sign = (u >> 24u) & 0x80u;
  const uint64 mag  = u & 0x7FFFFFFFu;

  // Subnormal range (|x| < 2^-6 = 0x3C800000):
  // Adding 2^14 = 16384.0f (0x46800000, LSB weight = 2^-9) rounds |x| * 2^9 to [0..8]
  // using hardware IEEE-754 RTNE in a single F32 vector add (zero variable shifts!).
  const float64 mag_f = (float64)mag;
  const uint64 sub_code = ((uint64)(mag_f + (float64)16384.0f)) - 0x46800000u;

  // Normal range (2^-6 <= |x| <= 464.0 = 0x43E80000): RTNE to 3-bit mantissa.
  const uint64 biased = mag - (120u << 23u);
  const uint64 round_bias = 0x7FFFFu + ((mag >> 20u) & 1u);
  const uint64 norm_code = (biased + round_bias) >> 20u;

  uint64 code = v_u32_sel_less_u32_b(mag, 0x3C800000u, sub_code, norm_code);
  code = v_u32_sel_grt_u32_b(mag, 0x43E80000u, (uint64)0x7Fu, code);
  code = v_u32_sel_geq_u32_b(code, 0x7Fu, (uint64)0x7Fu, code);
  return sign | code;
}

void main(tensor src, tensor dst, int num_elems) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;
    const uint64 u0 = (uint64)v_i32_ld_tnsr_b((int5){e0,       0, 0, 0, 0}, src);
    const uint64 u1 = (uint64)v_i32_ld_tnsr_b((int5){e0 + 64,  0, 0, 0, 0}, src);
    const uint64 u2 = (uint64)v_i32_ld_tnsr_b((int5){e0 + 128, 0, 0, 0, 0}, src);
    const uint64 u3 = (uint64)v_i32_ld_tnsr_b((int5){e0 + 192, 0, 0, 0, 0}, src);

    const uint64 b0 = f32_vec64_to_e4m3fn(u0);
    const uint64 b1 = f32_vec64_to_e4m3fn(u1);
    const uint64 b2 = f32_vec64_to_e4m3fn(u2);
    const uint64 b3 = f32_vec64_to_e4m3fn(u3);

    uint128 p01 = {b0, b1};
    uint128 p23 = {b2, b3};
    const ushort128 s01 = convert_uint128_to_ushort128(p01, SW_LINEAR);
    const ushort128 s23 = convert_uint128_to_ushort128(p23, SW_LINEAR);
    ushort256 s0123 = {s01, s23};
    const uchar256 packed = convert_ushort256_to_uchar256(s0123, SW_LINEAR);
    v_u8_st_tnsr((int5){e0, 0, 0, 0, 0}, dst, packed);
  }
}

#else

static inline uint64 e4m3fn_vec64_to_f32(uint64 b) {
  const uint64 sign = (b & 0x80u) << 24u;
  const uint64 mag  = b & 0x7Fu;
  // Subnormal (mag in [0..7]): exact value is mag * 2^-9.
  const float64 sub_f = v_convert_u32_to_f32_b(mag, SW_RHNE) * (float64)0.001953125f;
  const uint64 sub_bits = (uint64)sub_f;
  // Normal (mag in [8..126]): exp_f32 = exp_fp8 + 120, mant_f32 = mant_fp8 << 20.
  const uint64 norm_bits = (mag + (120u << 3u)) << 20u;

  uint64 code = v_u32_sel_less_u32_b(mag, 8u, sub_bits, norm_bits);
  code = v_u32_sel_eq_u32_b(mag, 0x7Fu, (uint64)0x7FF00000u, code);
  return sign | code;
}

void main(tensor src, tensor dst, int num_elems) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;
    const uchar256 raw = v_u8_ld_tnsr_b((int5){e0, 0, 0, 0, 0}, src);
    const ushort256 s0123 = convert_uchar256_to_ushort256(raw, SW_LINEAR);
    const uint128 p01 = convert_ushort128_to_uint128(s0123.v1, SW_LINEAR);
    const uint128 p23 = convert_ushort128_to_uint128(s0123.v2, SW_LINEAR);

    v_i32_st_tnsr((int5){e0,       0, 0, 0, 0}, dst, (int64)e4m3fn_vec64_to_f32(p01.v1));
    v_i32_st_tnsr((int5){e0 + 64,  0, 0, 0, 0}, dst, (int64)e4m3fn_vec64_to_f32(p01.v2));
    v_i32_st_tnsr((int5){e0 + 128, 0, 0, 0, 0}, dst, (int64)e4m3fn_vec64_to_f32(p23.v1));
    v_i32_st_tnsr((int5){e0 + 192, 0, 0, 0, 0}, dst, (int64)e4m3fn_vec64_to_f32(p23.v2));
  }
}

#endif
