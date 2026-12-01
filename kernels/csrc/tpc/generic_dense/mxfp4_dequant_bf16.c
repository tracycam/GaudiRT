// SPDX-License-Identifier: Apache-2.0
// Pure-VPU MXFP4 (E2M1 nibbles + E8M0 group-32 scale) dequantization to BF16.
// Nibble order: low nibble (byte & 0xF) -> even weight, high nibble (byte >> 4) -> odd weight.
// E8M0: u == 0 -> 2^-127, 1..254 -> 2^(u-127), u == 255 -> NaN.
#include "../common/tpc_math_safe.h"

static inline float mxfp4_e8m0_to_f32_scalar(int u) {
  if (u == 0) return 5.877471754e-39f;  // 2^-127
  union {
    unsigned bits;
    float f;
  } cvt;
  cvt.bits = (u >= 255) ? 0x7fc00000u : ((unsigned)u << 23);
  return cvt.f;
}

static inline float64 mxfp4_e2m1_decode(uint64 nib) {
  uint64 sign = (nib & 8u) << 28;
  uint64 mag = nib & 7u;
  uint64 e = mag >> 1;
  uint64 m = mag & 1u;
  uint64 normal_bits = ((e + 126u) << 23) | (m << 22);
  float64 sub_val = v_f32_sel_eq_u32_b(mag, 0u, 0.0f, 0.5f);
  float64 abs_val = v_f32_sel_less_u32_b(mag, 2u, sub_val, (float64)normal_bits);
  return (float64)((uint64)abs_val | sign);
}

static inline void dequant_64bytes_to_128bf16(uint64 packed_64, int col_bf16, int row,
                                            int valid_bytes, int grp_base,
                                            tensor scales, tensor dst_bf16,
                                            int64 lane_grp) {
  const int valid_groups = (valid_bytes + 15) >> 4;
  float s0 = mxfp4_e8m0_to_f32_scalar((int)s_u8_ld_g(gen_addr((int5){grp_base, row, 0, 0, 0}, scales)));
  float s1 = (valid_groups > 1)
                 ? mxfp4_e8m0_to_f32_scalar((int)s_u8_ld_g(gen_addr((int5){grp_base + 1, row, 0, 0, 0}, scales)))
                 : 0.0f;
  float s2 = (valid_groups > 2)
                 ? mxfp4_e8m0_to_f32_scalar((int)s_u8_ld_g(gen_addr((int5){grp_base + 2, row, 0, 0, 0}, scales)))
                 : 0.0f;
  float s3 = (valid_groups > 3)
                 ? mxfp4_e8m0_to_f32_scalar((int)s_u8_ld_g(gen_addr((int5){grp_base + 3, row, 0, 0, 0}, scales)))
                 : 0.0f;

  float64 sc = v_f32_sel_eq_i32_b(lane_grp, 0, s0,
               v_f32_sel_eq_i32_b(lane_grp, 1, s1,
               v_f32_sel_eq_i32_b(lane_grp, 2, s2, s3)));

  float64 w_even = mxfp4_e2m1_decode(packed_64 & 0xFu) * sc;
  float64 w_odd = mxfp4_e2m1_decode((packed_64 >> 4) & 0xFu) * sc;
  float128 out_pair = {w_even, w_odd};
  // Omit SW_LINEAR so hardware st_tnsr interleaves .v1 (even) and .v2 (odd) directly.
  bfloat128 bf = convert_float128_to_bfloat128(out_pair, SW_RHNE);
  int5 out_pos = {col_bf16, row, 0, 0, 0};
  if (valid_bytes == 64) {
    v_bf16_st_tnsr(out_pos, dst_bf16, bf);
  } else {
    v_bf16_st_tnsr_partial(out_pos, dst_bf16, bf, (char)(valid_bytes * 2 - 1), 0);
  }
}

void main(tensor packed_w, tensor scales, tensor dst_bf16) {
  const int k_half = get_dim_size(packed_w, 0);
  const int rows = get_dim_size(packed_w, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int64 lane_grp = (int64)(read_lane_id_4b_b() >> 4);

  for (int row = begin[1]; row < end[1]; ++row) {
    if (row >= rows) continue;
    for (int blk = begin[0]; blk < end[0]; ++blk) {
      const int packed_col = blk * 256;
      if (packed_col >= k_half) continue;
      const int rem_bytes = s_i32_min(256, k_half - packed_col);
      int5 src_pos = {packed_col, row, 0, 0, 0};
      uchar256 raw_u8 = (rem_bytes == 256)
                            ? v_u8_ld_tnsr_b(src_pos, packed_w)
                            : v_u8_ld_tnsr_partial_b(src_pos, packed_w, (char)(rem_bytes - 1), 0);
      uint256 u = convert_uchar256_to_uint256(raw_u8, SW_LINEAR);
      const int grp_base = packed_col >> 4;
      const int out_col = packed_col * 2;
      if (rem_bytes > 0) {
        dequant_64bytes_to_128bf16(u.v1, out_col, row, s_i32_min(64, rem_bytes),
                                   grp_base, scales, dst_bf16, lane_grp);
      }
      if (rem_bytes > 64) {
        dequant_64bytes_to_128bf16(u.v2, out_col + 128, row, s_i32_min(64, rem_bytes - 64),
                                   grp_base + 4, scales, dst_bf16, lane_grp);
      }
      if (rem_bytes > 128) {
        dequant_64bytes_to_128bf16(u.v3, out_col + 256, row, s_i32_min(64, rem_bytes - 128),
                                   grp_base + 8, scales, dst_bf16, lane_grp);
      }
      if (rem_bytes > 192) {
        dequant_64bytes_to_128bf16(u.v4, out_col + 384, row, rem_bytes - 192,
                                   grp_base + 12, scales, dst_bf16, lane_grp);
      }
    }
  }
}
