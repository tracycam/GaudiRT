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

static inline float128 rope_prep_cs(tensor freqs_cos_sin, int c, int pos, int rem,
                                    uint64 odd, uchar256 swap_idx, int inverse) {
  const float64 cs = (rem >= 64)
      ? v_f32_ld_tnsr_b((int5){c, pos, 0, 0, 0}, freqs_cos_sin)
      : v_f32_ld_tnsr_partial_b((int5){c, pos, 0, 0, 0}, freqs_cos_sin, (char)(rem - 1), 0);
  const float64 cs_sw = rope_shuf_g8(cs, swap_idx);
  const float64 c_rep = v_f32_sel_eq_u32_b(odd, 0u, cs, cs_sw);
  const float64 s_rep = v_f32_sel_eq_u32_b(odd, 0u, cs_sw, cs);
  const float64 s_sgn = (inverse != 0)
      ? v_f32_sel_eq_u32_b(odd, 0u, s_rep, -s_rep)
      : v_f32_sel_eq_u32_b(odd, 0u, -s_rep, s_rep);
  return (float128){c_rep, s_sgn};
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
  // positions[t] + cos/sin into pure VRFs (zero VLM array spills!) for rope_dim <= 128.
  int t = r0 / num_heads;
  int h = r0 - t * num_heads;
  int cached_t = -1;
  int pos = 0;
  const int hoist_cs = (rope_dim <= 128);
  float128 cs_pair0 = {0.0f, 0.0f};
  float128 cs_pair1 = {0.0f, 0.0f};

  for (int row = r0; row < r_end; ++row) {
    if (t != cached_t) {
      cached_t = t;
      if (positions_are_i64 != 0) {
        const int lo = s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, positions));
        const int hi = s_i32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, positions));
        if (hi < 0) {
          pos = 0;
        } else if (hi > 0 || lo < 0) {
          pos = max_pos - 1;
        } else {
          pos = s_i32_min(lo, max_pos - 1);
        }
      } else {
        pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
        pos = s_i32_max(0, s_i32_min(pos, max_pos - 1));
      }
      if (hoist_cs) {
        cs_pair0 = rope_prep_cs(freqs_cos_sin, 0, pos, s_i32_min(64, rope_dim),
                                odd, swap_idx, inverse);
        if (rope_dim > 64) {
          cs_pair1 = rope_prep_cs(freqs_cos_sin, 64, pos, rope_dim - 64,
                                  odd, swap_idx, inverse);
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
    #pragma clang loop unroll(disable)
    for (int c = 0; c < rope_dim; c += 64) {
      const int rem = s_i32_min(64, rope_dim - c);
      const char cnt = (char)(rem - 1);
      const bfloat128 xb = v_bf16_ld_tnsr_partial_b((int5){rope_off + c, h, t, 0, 0}, x, cnt, 0);
      const float64 xf = convert_bfloat128_to_float128(xb, SW_LINEAR).v1;
      const float128 cp = hoist_cs
          ? ((c == 0) ? cs_pair0 : cs_pair1)
          : rope_prep_cs(freqs_cos_sin, c, pos, rem, odd, swap_idx, inverse);
      const float64 yf = v_f32_mac_b(rope_shuf_g8(xf, swap_idx), cp.v2, xf * cp.v1, 0);
      const bfloat128 yb = convert_float128_to_bfloat128((float128){yf, (float64)0.0f},
                                                         SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){rope_off + c, h, t, 0, 0}, out, yb, cnt, 0);
    }

    if (++h == num_heads) {
      h = 0;
      ++t;
    }
  }
}
