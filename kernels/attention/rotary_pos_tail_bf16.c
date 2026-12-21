// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Complex Tail-Slice RoPE (Forward + Inverse, Safe In-Place):
//   x             : {head_dim, num_heads, num_tokens} BF16
//   freqs_cos_sin : {rope_dim, max_pos} FP32 (interleaved [cos_0, sin_0, cos_1, sin_1, ...])
//   positions     : {num_tokens} INT32 (positions_are_i64 == 0)
//                   or {2, num_tokens} INT32 little-endian INT64 (positions_are_i64 != 0)
//   out           : {head_dim, num_heads, num_tokens} BF16 (in-place out == x only writes tail!)
//
// Rotates the last `rope_dim` elements `[head_dim - rope_dim .. head_dim)` of each (t, h) row:
//   forward (inverse == 0): y_{2i} = x_{2i}*c - x_{2i+1}*s,  y_{2i+1} = x_{2i}*s + x_{2i+1}*c
//   inverse (inverse != 0): y_{2i} = x_{2i}*c + x_{2i+1}*s,  y_{2i+1} = x_{2i+1}*c - x_{2i}*s
// 100% pure-VRF, zero SFU LUTs, 256B cache-line safe via host row_mult launch.

// Pitfall #25: SHUFFLE.F32 sources Group 0 (lanes 0..7) of each dual-group for both G0 and G1.
// Swap Group 1 into Group 0 via mov_group (compile-time constant switch) and merge back into G1.
#define ROPE_SW_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define ROPE_SW_SWAP   (SW_GROUP0_EN | SW_GROUP1_EN | ROPE_SW_ALL_DG)
#define ROPE_SW_G1     (SW_GROUP1_EN | ROPE_SW_ALL_DG)

static inline float64 rope_shuf_g8(float64 x, uchar256 mask) {
  float64 s0 = v_f32_shuffle_b(x, mask, 0, 0);
  float64 x1 = v_f32_mov_group_b(x, 0xffffffff, ROPE_SW_SWAP, 0);
  float64 s1 = v_f32_shuffle_b(x1, mask, 0, 0);
  return v_f32_mov_group_b(s1, 0xffffffff, ROPE_SW_G1, s0);
}

void main(tensor x, tensor freqs_cos_sin, tensor positions, tensor out,
          int head_dim, int rope_dim, int num_heads, int num_tokens,
          int max_pos, int inverse, int inplace, int positions_are_i64) {
  const int total_rows = num_tokens * num_heads;
  const int rope_off = head_dim - rope_dim;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], total_rows);

  // Within each 8-lane FP32 group (32B), swap adjacent even/odd lanes (2k <-> 2k+1).
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd = lid & 1u;
  const uchar256 swap_idx = (uchar256)((0x80u | ((lid & 7u) ^ 1u)) * 0x01010101u);

  const int r0 = beg[0];
  if (r0 >= r_end) return;

  // Incremental (t, h) tracking eliminates per-head integer division and hoists
  // positions[t] + cos/sin vectors into VRF once per token across all heads.
  int t = r0 / num_heads;
  int h = r0 - t * num_heads;
  int cached_t = -1;
  int pos = 0;
  const int hoist_cs = (rope_dim <= 128);
  float64 c_rep0 = 0.0f, s_sgn0 = 0.0f;
  float64 c_rep1 = 0.0f, s_sgn1 = 0.0f;

  for (int row = r0; row < r_end; ++row) {
    if (t != cached_t) {
      cached_t = t;
      pos = (positions_are_i64 != 0)
          ? s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, positions))
          : s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
      pos = s_i32_max(0, s_i32_min(pos, max_pos - 1));
      if (hoist_cs) {
        const int rem0 = s_i32_min(64, rope_dim);
        const float64 cs0 = (rem0 >= 64)
            ? v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, freqs_cos_sin)
            : v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, freqs_cos_sin, (char)(rem0 - 1), 0);
        const float64 cs0_sw = rope_shuf_g8(cs0, swap_idx);
        c_rep0 = v_f32_sel_eq_u32_b(odd, 0u, cs0, cs0_sw);
        const float64 s0 = v_f32_sel_eq_u32_b(odd, 0u, cs0_sw, cs0);
        s_sgn0 = (inverse != 0)
            ? v_f32_sel_eq_u32_b(odd, 0u, s0, -s0)
            : v_f32_sel_eq_u32_b(odd, 0u, -s0, s0);
        if (rope_dim > 64) {
          const int rem1 = rope_dim - 64;
          const float64 cs1 = (rem1 >= 64)
              ? v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, freqs_cos_sin)
              : v_f32_ld_tnsr_partial_b((int5){64, pos, 0, 0, 0}, freqs_cos_sin, (char)(rem1 - 1), 0);
          const float64 cs1_sw = rope_shuf_g8(cs1, swap_idx);
          c_rep1 = v_f32_sel_eq_u32_b(odd, 0u, cs1, cs1_sw);
          const float64 s1 = v_f32_sel_eq_u32_b(odd, 0u, cs1_sw, cs1);
          s_sgn1 = (inverse != 0)
              ? v_f32_sel_eq_u32_b(odd, 0u, s1, -s1)
              : v_f32_sel_eq_u32_b(odd, 0u, -s1, s1);
        }
      }
    }

    // When out-of-place, copy the unrotated head prefix [0 .. rope_off).
    if (inplace == 0) {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < rope_off; c += 128) {
        const int rem = rope_off - c;
        if (rem >= 128) {
          const bfloat128 v = v_bf16_ld_tnsr_b((int5){c, h, t, 0, 0}, x);
          v_bf16_st_tnsr((int5){c, h, t, 0, 0}, out, v);
        } else {
          const char cnt = (char)(rem - 1);
          const bfloat128 v = v_bf16_ld_tnsr_partial_b((int5){c, h, t, 0, 0}, x, cnt, 0);
          v_bf16_st_tnsr_partial((int5){c, h, t, 0, 0}, out, v, cnt, 0);
        }
      }
    }

    // Rotate tail [rope_off .. head_dim) in 64-element (32 complex pair) FP32 chunks.
    if (hoist_cs) {
      const int rem0 = s_i32_min(64, rope_dim);
      const char cnt0 = (char)(rem0 - 1);
      const bfloat128 xb0 = v_bf16_ld_tnsr_partial_b((int5){rope_off, h, t, 0, 0}, x, cnt0, 0);
      const float64 xf0 = convert_bfloat128_to_float128(xb0, SW_LINEAR).v1;
      const float64 yf0 = v_f32_mac_b(rope_shuf_g8(xf0, swap_idx), s_sgn0, xf0 * c_rep0, 0);
      v_bf16_st_tnsr_partial((int5){rope_off, h, t, 0, 0}, out,
                             convert_float128_to_bfloat128((float128){yf0, (float64)0.0f},
                                                           SW_LINEAR | SW_RHNE),
                             cnt0, 0);
      if (rope_dim > 64) {
        const int rem1 = rope_dim - 64;
        const char cnt1 = (char)(rem1 - 1);
        const bfloat128 xb1 = v_bf16_ld_tnsr_partial_b((int5){rope_off + 64, h, t, 0, 0}, x, cnt1, 0);
        const float64 xf1 = convert_bfloat128_to_float128(xb1, SW_LINEAR).v1;
        const float64 yf1 = v_f32_mac_b(rope_shuf_g8(xf1, swap_idx), s_sgn1, xf1 * c_rep1, 0);
        v_bf16_st_tnsr_partial((int5){rope_off + 64, h, t, 0, 0}, out,
                               convert_float128_to_bfloat128((float128){yf1, (float64)0.0f},
                                                             SW_LINEAR | SW_RHNE),
                               cnt1, 0);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < rope_dim; c += 64) {
        const int rem = s_i32_min(64, rope_dim - c);
        const char cnt = (char)(rem - 1);
        const bfloat128 xb = v_bf16_ld_tnsr_partial_b((int5){rope_off + c, h, t, 0, 0}, x, cnt, 0);
        const float64 xf = convert_bfloat128_to_float128(xb, SW_LINEAR).v1;
        const float64 cs = (rem >= 64)
            ? v_f32_ld_tnsr_b((int5){c, pos, 0, 0, 0}, freqs_cos_sin)
            : v_f32_ld_tnsr_partial_b((int5){c, pos, 0, 0, 0}, freqs_cos_sin, cnt, 0);

        const float64 xf_sw = rope_shuf_g8(xf, swap_idx);
        const float64 cs_sw = rope_shuf_g8(cs, swap_idx);
        const float64 c_rep = v_f32_sel_eq_u32_b(odd, 0u, cs, cs_sw);
        const float64 s_rep = v_f32_sel_eq_u32_b(odd, 0u, cs_sw, cs);
        const float64 s_sgn = (inverse != 0)
            ? v_f32_sel_eq_u32_b(odd, 0u, s_rep, -s_rep)
            : v_f32_sel_eq_u32_b(odd, 0u, -s_rep, s_rep);
        const float64 yf = v_f32_mac_b(xf_sw, s_sgn, xf * c_rep, 0);

        const bfloat128 yb = convert_float128_to_bfloat128((float128){yf, (float64)0.0f},
                                                           SW_LINEAR | SW_RHNE);
        v_bf16_st_tnsr_partial((int5){rope_off + c, h, t, 0, 0}, out, yb, cnt, 0);
      }
    }

    if (++h == num_heads) {
      h = 0;
      ++t;
    }
  }
}
