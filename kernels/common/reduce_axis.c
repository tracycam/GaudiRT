// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD general axis reduction:
//   in [outer, reduce_dim, inner] -> out [outer, inner]
// Supports:
//   REDUCE_DTYPE == 0 : FP32  (64-lane SIMD)
//   REDUCE_DTYPE == 1 : BF16  (128-lane BF16 -> 2x64-lane FP32 SIMD; FP32 SRAM partials)
//   REDUCE_DTYPE == 2 : INT32 (64-lane SIMD)
//   REDUCE_DTYPE == 3 : INT64 (64-lane deinterleaved lo/hi SIMD, exact 64-bit arithmetic)
//
// op codes:
//   0 = Sum   (identity 0)
//   1 = Min   (identity +Inf / INT_MAX; IEEE NaN-propagating for float)
//   2 = Max   (identity -Inf / INT_MIN; IEEE NaN-propagating for float)
//   3 = Prod  (identity 1)
//   4 = Mean  (FP32/BF16 only: Sum * inv_count on final stage)
//
// mode / stage_flags:
//   mode == 0 (inner > 1, non-last axis):
//     stage_flags == 0 : single-stage in[inner, reduce_dim, outer] -> out[inner, outer]
//     stage_flags == 1 : 2-stage S1   in[inner, reduce_dim, outer] -> sram_out[inner_pad, num_parts, outer]
//     stage_flags == 2 : 2-stage S2   sram_in[inner_pad, num_parts, outer] -> out[inner, outer]
//   mode == 1 (inner == 1, last axis):
//     stage_flags == 0 : single-stage in[reduce_dim, outer] -> out[outer] (256B-coalesced row slabs)
//     stage_flags == 1 : 2-stage S1   in[reduce_dim, outer] -> sram_out[64, num_parts, outer]
//     stage_flags == 2 : 2-stage S2   sram_in[64, num_parts, outer] -> out[outer]

#ifndef REDUCE_DTYPE
#define REDUCE_DTYPE 0
#endif

#define RA_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 ra_swap_g01(float64 v) {
  return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | RA_ALL_DG, 0);
}

static inline float64 ra_shuf8_all(float64 v, uchar256 mask) {
  const float64 sw = ra_swap_g01(v);
  const float64 g0 = v_f32_shuffle_b(v, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | RA_ALL_DG, g0);
}

#if REDUCE_DTYPE == 0 || REDUCE_DTYPE == 1

static inline float ra_f32_id_scalar(int op) {
  if (op == 1) return 1.0f / 0.0f;
  if (op == 2) return -1.0f / 0.0f;
  if (op == 3) return 1.0f;
  return 0.0f;
}

static inline float64 ra_f32_combine(float64 a, float64 b, int op) {
  if (op == 0 || op == 4) return a + b;
  if (op == 3) return a * b;
  const float64 m = (op == 1) ? v_f32_min_b(a, b) : v_f32_max_b(a, b);
  const uint64 a_nan = v_u32_sel_grt_u32_b(((uint64)a) & 0x7FFFFFFFu, 0x7F800000u, (uint64)1u, (uint64)0u);
  const uint64 b_nan = v_u32_sel_grt_u32_b(((uint64)b) & 0x7FFFFFFFu, 0x7F800000u, (uint64)1u, (uint64)0u);
  return (float64)v_u32_sel_eq_u32_b(a_nan | b_nan, 0u, (uint64)m, (uint64)0x7FC00000u);
}

// Horizontal 64-lane reduction -> exact scalar result replicated in all 64 lanes.
static inline float64 ra_f32_horiz64(float64 v, int op,
                                     uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  v = ra_f32_combine(v, ra_shuf8_all(v, mx1), op);
  v = ra_f32_combine(v, ra_shuf8_all(v, mx2), op);
  v = ra_f32_combine(v, ra_shuf8_all(v, mx4), op);
  v = ra_f32_combine(v, ra_swap_g01(v), op);
  const float64 d02 = v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  v = ra_f32_combine(v, d02, op);
  const float64 d_hi = v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 0, 0, MkWrA(3, 3, 3, 3), 0);
  return ra_f32_combine(v, d_hi, op);
}

static inline float64 ra_f32_reduce_row_range(tensor in, int o, int k_beg, int k_end,
                                              int op, float64 id_v, uint64 lid,
                                              uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  float64 acc = id_v;
#if REDUCE_DTYPE == 0
  #pragma clang loop unroll(disable)
  for (int k = k_beg; k < k_end; k += 64) {
    float64 v = v_f32_ld_tnsr_b((int5){k, o, 0, 0, 0}, in);
    const int rem = k_end - k;
    if (rem < 64) {
      v = v_f32_sel_less_u32_b(lid, (unsigned int)rem, v, id_v);
    }
    acc = ra_f32_combine(acc, v, op);
  }
#else
  float64 acc1 = id_v;
  #pragma clang loop unroll(disable)
  for (int k = k_beg; k < k_end; k += 128) {
    const bfloat128 raw = v_bf16_ld_tnsr_b((int5){k, o, 0, 0, 0}, in);
    const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
    const int rem = k_end - k;
    float64 v0 = xf.v1;
    float64 v1 = xf.v2;
    if (rem < 64) {
      v0 = v_f32_sel_less_u32_b(lid, (unsigned int)rem, v0, id_v);
      v1 = id_v;
    } else if (rem < 128) {
      v1 = v_f32_sel_less_u32_b(lid, (unsigned int)(rem - 64), v1, id_v);
    }
    acc = ra_f32_combine(acc, v0, op);
    acc1 = ra_f32_combine(acc1, v1, op);
  }
  acc = ra_f32_combine(acc, acc1, op);
#endif
  return ra_f32_horiz64(acc, op, mx1, mx2, mx4);
}

void main(tensor in, tensor out,
          int op, int mode, int stage_flags,
          int outer, int reduce_dim, int inner,
          int part_len, int num_parts, float inv_count) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uchar256 mx1 = (uchar256)((128u + (l8 ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (l8 ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (l8 ^ 4u)) * 0x01010101u);
  const float64 id_v = (float64)ra_f32_id_scalar(op);
  const float64 inv_v = (float64)inv_count;

  if (mode == 0) {
    // Non-last axis: in[inner, reduce_dim, outer] -> out[inner, outer] (or SRAM partials)
    const int o_end = s_i32_min(end[2], outer);
    const int p_beg = (stage_flags == 1) ? beg[1] : 0;
    const int p_end = (stage_flags == 1) ? s_i32_min(end[1], num_parts) : 1;
#if REDUCE_DTYPE == 0
    const int n_ib = (inner + 63) >> 6;
    const int ib_end = s_i32_min(end[0], n_ib);
    for (int o = beg[2]; o < o_end; ++o) {
      for (int p = p_beg; p < p_end; ++p) {
        const int k_beg = (stage_flags == 1) ? (p * part_len) : 0;
        const int k_end = (stage_flags == 1) ? s_i32_min(reduce_dim, k_beg + part_len) : reduce_dim;
        for (int ib = beg[0]; ib < ib_end; ++ib) {
          const int c = ib << 6;
          float64 acc = id_v;
          #pragma clang loop unroll(disable)
          for (int k = k_beg; k < k_end; ++k) {
            const float64 v = v_f32_ld_tnsr_b((int5){c, k, o, 0, 0}, in);
            acc = ra_f32_combine(acc, v, op);
          }
          if (op == 4 && stage_flags != 1) acc = acc * inv_v;
          if (stage_flags == 1) {
            v_f32_st_tnsr((int5){c, p, o, 0, 0}, out, acc);
          } else {
            v_f32_st_tnsr((int5){c, o, 0, 0, 0}, out, acc);
          }
        }
      }
    }
#else
    // BF16: 128 elements (256B) per inner block, FP32 accumulation & FP32 SRAM partials.
    const int n_ib = (inner + 127) >> 7;
    const int ib_end = s_i32_min(end[0], n_ib);
    for (int o = beg[2]; o < o_end; ++o) {
      for (int p = p_beg; p < p_end; ++p) {
        const int k_beg = (stage_flags == 1) ? (p * part_len) : 0;
        const int k_end = (stage_flags == 1) ? s_i32_min(reduce_dim, k_beg + part_len) : reduce_dim;
        for (int ib = beg[0]; ib < ib_end; ++ib) {
          const int c = ib << 7;
          float64 acc0 = id_v;
          float64 acc1 = id_v;
          if (stage_flags == 2) {
            #pragma clang loop unroll(disable)
            for (int k = k_beg; k < k_end; ++k) {
              const float64 v0 = v_f32_ld_tnsr_b((int5){c,      k, o, 0, 0}, in);
              const float64 v1 = v_f32_ld_tnsr_b((int5){c + 64, k, o, 0, 0}, in);
              acc0 = ra_f32_combine(acc0, v0, op);
              acc1 = ra_f32_combine(acc1, v1, op);
            }
          } else {
            #pragma clang loop unroll(disable)
            for (int k = k_beg; k < k_end; ++k) {
              const bfloat128 raw = v_bf16_ld_tnsr_b((int5){c, k, o, 0, 0}, in);
              const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
              acc0 = ra_f32_combine(acc0, xf.v1, op);
              acc1 = ra_f32_combine(acc1, xf.v2, op);
            }
          }
          if (stage_flags == 1) {
            v_f32_st_tnsr((int5){c,      p, o, 0, 0}, out, acc0);
            v_f32_st_tnsr((int5){c + 64, p, o, 0, 0}, out, acc1);
          } else {
            if (op == 4) {
              acc0 = acc0 * inv_v;
              acc1 = acc1 * inv_v;
            }
            v_bf16_st_tnsr((int5){c, o, 0, 0, 0}, out,
                           convert_float128_to_bfloat128((float128){acc0, acc1}, SW_LINEAR | SW_RHNE));
          }
        }
      }
    }
#endif
    return;
  }

  // mode == 1 (last axis, inner == 1)
  if (stage_flags == 1) {
    // Stage 1: grid = {num_parts, outer}, write 256B-spaced FP32 partial to SRAM out[0, p, o].
    const int p_end = s_i32_min(end[0], num_parts);
    const int o_end = s_i32_min(end[1], outer);
    for (int o = beg[1]; o < o_end; ++o) {
      for (int p = beg[0]; p < p_end; ++p) {
        const int k_beg = p * part_len;
        const int k_end = s_i32_min(reduce_dim, k_beg + part_len);
        const float64 res = (k_beg < k_end)
                                ? ra_f32_reduce_row_range(in, o, k_beg, k_end, op, id_v, lid, mx1, mx2, mx4)
                                : id_v;
        v_f32_st_tnsr((int5){0, p, o, 0, 0}, out, res);
      }
    }
    return;
  }

  // Final stage (stage_flags == 0 single-stage OR stage_flags == 2 SRAM finalize):
  // Partition outer rows into 256B-aligned output cacheline slabs (64 FP32 / 128 BF16).
#if REDUCE_DTYPE == 0
  const int n_slabs = (outer + 63) >> 6;
  const int s_end = s_i32_min(end[0], n_slabs);
  for (int s = beg[0]; s < s_end; ++s) {
    const int r0 = s << 6;
    const int cnt = s_i32_min(64, outer - r0);
    float64 out_v = (float64)0.0f;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < cnt; ++j) {
      const int o = r0 + j;
      float64 val = id_v;
      if (stage_flags == 2) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < num_parts; ++p) {
          const float64 pv = v_f32_ld_tnsr_b((int5){0, p, o, 0, 0}, in);
          val = ra_f32_combine(val, pv, op);
        }
      } else {
        val = ra_f32_reduce_row_range(in, o, 0, reduce_dim, op, id_v, lid, mx1, mx2, mx4);
      }
      if (op == 4) val = val * inv_v;
      out_v = v_f32_sel_eq_u32_b(lid, (unsigned int)j, val, out_v);
    }
    v_f32_st_tnsr((int5){r0, 0, 0, 0, 0}, out, out_v);
  }
#else
  const int n_slabs = (outer + 127) >> 7;
  const int s_end = s_i32_min(end[0], n_slabs);
  for (int s = beg[0]; s < s_end; ++s) {
    const int r0 = s << 7;
    const int cnt = s_i32_min(128, outer - r0);
    float64 out0 = (float64)0.0f;
    float64 out1 = (float64)0.0f;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < cnt; ++j) {
      const int o = r0 + j;
      float64 val = id_v;
      if (stage_flags == 2) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < num_parts; ++p) {
          const float64 pv = v_f32_ld_tnsr_b((int5){0, p, o, 0, 0}, in);
          val = ra_f32_combine(val, pv, op);
        }
      } else {
        val = ra_f32_reduce_row_range(in, o, 0, reduce_dim, op, id_v, lid, mx1, mx2, mx4);
      }
      if (op == 4) val = val * inv_v;
      if (j < 64) {
        out0 = v_f32_sel_eq_u32_b(lid, (unsigned int)j, val, out0);
      } else {
        out1 = v_f32_sel_eq_u32_b(lid, (unsigned int)(j - 64), val, out1);
      }
    }
    v_bf16_st_tnsr((int5){r0, 0, 0, 0, 0}, out,
                   convert_float128_to_bfloat128((float128){out0, out1}, SW_LINEAR | SW_RHNE));
  }
#endif
}

#elif REDUCE_DTYPE == 2

static inline int ra_i32_id_scalar(int op) {
  if (op == 1) return 0x7FFFFFFF;
  if (op == 2) return (int)0x80000000u;
  if (op == 3) return 1;
  return 0;
}

static inline int64 ra_i32_combine(int64 a, int64 b, int op) {
  if (op == 0) return a + b;
  if (op == 1) return v_i32_min_b(a, b);
  if (op == 2) return v_i32_max_b(a, b);
  return a * b;
}

static inline int64 ra_i32_horiz64(int64 v, int op,
                                   uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  v = ra_i32_combine(v, (int64)ra_shuf8_all((float64)v, mx1), op);
  v = ra_i32_combine(v, (int64)ra_shuf8_all((float64)v, mx2), op);
  v = ra_i32_combine(v, (int64)ra_shuf8_all((float64)v, mx4), op);
  v = ra_i32_combine(v, (int64)ra_swap_g01((float64)v), op);
  const int64 d02 = (int64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  v = ra_i32_combine(v, d02, op);
  const int64 d_hi = (int64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 2, 2, 0, 0, MkWrA(3, 3, 3, 3), 0);
  return ra_i32_combine(v, d_hi, op);
}

static inline int64 ra_i32_reduce_row_range(tensor in, int o, int k_beg, int k_end,
                                            int op, int64 id_v, uint64 lid,
                                            uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  int64 acc = id_v;
  #pragma clang loop unroll(disable)
  for (int k = k_beg; k < k_end; k += 64) {
    int64 v = v_i32_ld_tnsr_b((int5){k, o, 0, 0, 0}, in);
    const int rem = k_end - k;
    if (rem < 64) {
      v = v_i32_sel_less_u32_b(lid, (unsigned int)rem, v, id_v);
    }
    acc = ra_i32_combine(acc, v, op);
  }
  return ra_i32_horiz64(acc, op, mx1, mx2, mx4);
}

void main(tensor in, tensor out,
          int op, int mode, int stage_flags,
          int outer, int reduce_dim, int inner,
          int part_len, int num_parts, float inv_count) {
  (void)inv_count;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uchar256 mx1 = (uchar256)((128u + (l8 ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (l8 ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (l8 ^ 4u)) * 0x01010101u);
  const int64 id_v = (int64)ra_i32_id_scalar(op);

  if (mode == 0) {
    const int n_ib = (inner + 63) >> 6;
    const int ib_end = s_i32_min(end[0], n_ib);
    const int o_end = s_i32_min(end[2], outer);
    const int p_beg = (stage_flags == 1) ? beg[1] : 0;
    const int p_end = (stage_flags == 1) ? s_i32_min(end[1], num_parts) : 1;
    for (int o = beg[2]; o < o_end; ++o) {
      for (int p = p_beg; p < p_end; ++p) {
        const int k_beg = (stage_flags == 1) ? (p * part_len) : 0;
        const int k_end = (stage_flags == 1) ? s_i32_min(reduce_dim, k_beg + part_len) : reduce_dim;
        for (int ib = beg[0]; ib < ib_end; ++ib) {
          const int c = ib << 6;
          int64 acc = id_v;
          #pragma clang loop unroll(disable)
          for (int k = k_beg; k < k_end; ++k) {
            const int64 v = v_i32_ld_tnsr_b((int5){c, k, o, 0, 0}, in);
            acc = ra_i32_combine(acc, v, op);
          }
          if (stage_flags == 1) {
            v_i32_st_tnsr((int5){c, p, o, 0, 0}, out, acc);
          } else {
            v_i32_st_tnsr((int5){c, o, 0, 0, 0}, out, acc);
          }
        }
      }
    }
    return;
  }

  if (stage_flags == 1) {
    const int p_end = s_i32_min(end[0], num_parts);
    const int o_end = s_i32_min(end[1], outer);
    for (int o = beg[1]; o < o_end; ++o) {
      for (int p = beg[0]; p < p_end; ++p) {
        const int k_beg = p * part_len;
        const int k_end = s_i32_min(reduce_dim, k_beg + part_len);
        const int64 res = (k_beg < k_end)
                              ? ra_i32_reduce_row_range(in, o, k_beg, k_end, op, id_v, lid, mx1, mx2, mx4)
                              : id_v;
        v_i32_st_tnsr((int5){0, p, o, 0, 0}, out, res);
      }
    }
    return;
  }

  const int n_slabs = (outer + 63) >> 6;
  const int s_end = s_i32_min(end[0], n_slabs);
  for (int s = beg[0]; s < s_end; ++s) {
    const int r0 = s << 6;
    const int cnt = s_i32_min(64, outer - r0);
    int64 out_v = (int64)0;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < cnt; ++j) {
      const int o = r0 + j;
      int64 val = id_v;
      if (stage_flags == 2) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < num_parts; ++p) {
          const int64 pv = v_i32_ld_tnsr_b((int5){0, p, o, 0, 0}, in);
          val = ra_i32_combine(val, pv, op);
        }
      } else {
        val = ra_i32_reduce_row_range(in, o, 0, reduce_dim, op, id_v, lid, mx1, mx2, mx4);
      }
      out_v = v_i32_sel_eq_u32_b(lid, (unsigned int)j, val, out_v);
    }
    v_i32_st_tnsr((int5){r0, 0, 0, 0, 0}, out, out_v);
  }
}

#elif REDUCE_DTYPE == 3

// Exact 64-lane INT64 SIMD reduction (little-endian int64 stored as {2*inner, ...} INT32).
static inline float64 ra_i64_extract_half(float64 x, uchar256 mask, uint64 lanes) {
  const float64 lo = v_f32_shuffle_b(x, mask, 0, 0);
  const float64 hi = v_f32_shuffle_b(ra_swap_g01(x), mask, 0, 0);
  return v_f32_sel_eq_u32_b(lanes & 4u, 0u, lo, hi);
}

static inline uint64 ra_i64_deinterleave(float64 raw0, float64 raw1,
                                         uchar256 mask, uint64 lanes) {
  const float64 a = ra_i64_extract_half(raw0, mask, lanes);
  const float64 b = ra_i64_extract_half(raw1, mask, lanes);
  float64 v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
  v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), v);
  return (uint64)v;
}

static inline uint64 ra_i64_interleave_half(float64 lo_pairs, float64 hi_pairs,
                                            uchar256 dup, uint64 lanes) {
  const float64 src_lo = v_f32_sel_eq_u32_b(lanes & 16u, 0u, lo_pairs, ra_swap_g01(lo_pairs));
  const float64 src_hi = v_f32_sel_eq_u32_b(lanes & 16u, 0u, hi_pairs, ra_swap_g01(hi_pairs));
  const uint64 lv = (uint64)v_f32_shuffle_b(src_lo, dup, 0, 0);
  const uint64 hv = (uint64)v_f32_shuffle_b(src_hi, dup, 0, 0);
  return v_u32_sel_eq_u32_b(lanes & 1u, 0u, lv, hv);
}

static inline uint128 ra_i64_combine(uint64 alo, uint64 ahi,
                                     uint64 blo, uint64 bhi, int op) {
  uint128 r;
  if (op == 0) {
    const uint64 olo = alo + blo;
    const uint64 cy = v_u32_sel_less_u32_b(olo, alo, (uint64)1u, (uint64)0u);
    r.v1 = olo;
    r.v2 = ahi + bhi + cy;
    return r;
  }
  if (op == 3) {
    const uint64 a0 = alo & 0xFFFFu;
    const uint64 a1 = alo >> 16u;
    const uint64 b0 = blo & 0xFFFFu;
    const uint64 b1 = blo >> 16u;
    const uint64 p00 = a0 * b0;
    const uint64 p01 = a0 * b1;
    const uint64 p10 = a1 * b0;
    const uint64 p11 = a1 * b1;
    const uint64 mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    r.v1 = (p00 & 0xFFFFu) | (mid << 16u);
    r.v2 = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u) + (alo * bhi) + (ahi * blo);
    return r;
  }
  const uint64 hi_lt = v_u32_sel_less_i32_b((int64)ahi, (int64)bhi, (uint64)1u, (uint64)0u);
  const uint64 hi_eq = v_u32_sel_eq_u32_b(ahi, bhi, (uint64)1u, (uint64)0u);
  const uint64 lo_lt = v_u32_sel_less_u32_b(alo, blo, (uint64)1u, (uint64)0u);
  const uint64 a_lt_b = hi_lt | (hi_eq & lo_lt);
  if (op == 1) {
    r.v1 = v_u32_sel_eq_u32_b(a_lt_b, 1u, alo, blo);
    r.v2 = v_u32_sel_eq_u32_b(a_lt_b, 1u, ahi, bhi);
  } else {
    r.v1 = v_u32_sel_eq_u32_b(a_lt_b, 1u, blo, alo);
    r.v2 = v_u32_sel_eq_u32_b(a_lt_b, 1u, bhi, ahi);
  }
  return r;
}

static inline uint128 ra_i64_horiz64(uint64 vlo, uint64 vhi, int op,
                                     uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  uint128 c = ra_i64_combine(vlo, vhi, (uint64)ra_shuf8_all((float64)vlo, mx1),
                             (uint64)ra_shuf8_all((float64)vhi, mx1), op);
  c = ra_i64_combine(c.v1, c.v2, (uint64)ra_shuf8_all((float64)c.v1, mx2),
                     (uint64)ra_shuf8_all((float64)c.v2, mx2), op);
  c = ra_i64_combine(c.v1, c.v2, (uint64)ra_shuf8_all((float64)c.v1, mx4),
                     (uint64)ra_shuf8_all((float64)c.v2, mx4), op);
  c = ra_i64_combine(c.v1, c.v2, (uint64)ra_swap_g01((float64)c.v1),
                     (uint64)ra_swap_g01((float64)c.v2), op);
  const uint64 d02_lo = (uint64)v_f32_mov_dual_group_all_b((float64)c.v1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  const uint64 d02_hi = (uint64)v_f32_mov_dual_group_all_b((float64)c.v2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  c = ra_i64_combine(c.v1, c.v2, d02_lo, d02_hi, op);
  const uint64 dhi_lo = (uint64)v_f32_mov_dual_group_all_b((float64)c.v1, 0xffffffff, 2, 2, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const uint64 dhi_hi = (uint64)v_f32_mov_dual_group_all_b((float64)c.v2, 0xffffffff, 2, 2, 0, 0, MkWrA(3, 3, 3, 3), 0);
  return ra_i64_combine(c.v1, c.v2, dhi_lo, dhi_hi, op);
}

static inline uint128 ra_i64_reduce_row_range(tensor in, int o, int k_beg, int k_end,
                                              int op, uint64 id_lo, uint64 id_hi,
                                              uint64 lid, uchar256 even_m, uchar256 odd_m,
                                              uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  uint64 alo = id_lo;
  uint64 ahi = id_hi;
  #pragma clang loop unroll(disable)
  for (int k = k_beg; k < k_end; k += 64) {
    const int w0 = k << 1;
    const float64 ra0 = (float64)v_u32_ld_tnsr_b((int5){w0,      o, 0, 0, 0}, in);
    const float64 ra1 = (float64)v_u32_ld_tnsr_b((int5){w0 + 64, o, 0, 0, 0}, in);
    uint64 xlo = ra_i64_deinterleave(ra0, ra1, even_m, lid);
    uint64 xhi = ra_i64_deinterleave(ra0, ra1, odd_m, lid);
    const int rem = k_end - k;
    if (rem < 64) {
      xlo = v_u32_sel_less_u32_b(lid, (unsigned int)rem, xlo, id_lo);
      xhi = v_u32_sel_less_u32_b(lid, (unsigned int)rem, xhi, id_hi);
    }
    const uint128 nxt = ra_i64_combine(alo, ahi, xlo, xhi, op);
    alo = nxt.v1;
    ahi = nxt.v2;
  }
  return ra_i64_horiz64(alo, ahi, op, mx1, mx2, mx4);
}

void main(tensor in, tensor out,
          int op, int mode, int stage_flags,
          int outer, int reduce_dim, int inner,
          int part_len, int num_parts, float inv_count) {
  (void)inv_count;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uchar256 mx1 = (uchar256)((128u + (l8 ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (l8 ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (l8 ^ 4u)) * 0x01010101u);
  const uchar256 even_m = (uchar256)((128u + ((lid & 3u) << 1u)) * 0x01010101u);
  const uchar256 odd_m  = (uchar256)((128u + (((lid & 3u) << 1u) | 1u)) * 0x01010101u);
  const uchar256 dup_m  = (uchar256)((128u + ((lid & 15u) >> 1u)) * 0x01010101u);

  const uint64 id_lo = (op == 1) ? (uint64)0xFFFFFFFFu : ((op == 3) ? (uint64)1u : (uint64)0u);
  const uint64 id_hi = (op == 1) ? (uint64)0x7FFFFFFFu : ((op == 2) ? (uint64)0x80000000u : (uint64)0u);

  if (mode == 0) {
    const int n_ib = (inner + 63) >> 6;
    const int ib_end = s_i32_min(end[0], n_ib);
    const int o_end = s_i32_min(end[2], outer);
    const int p_beg = (stage_flags == 1) ? beg[1] : 0;
    const int p_end = (stage_flags == 1) ? s_i32_min(end[1], num_parts) : 1;
    for (int o = beg[2]; o < o_end; ++o) {
      for (int p = p_beg; p < p_end; ++p) {
        const int k_beg = (stage_flags == 1) ? (p * part_len) : 0;
        const int k_end = (stage_flags == 1) ? s_i32_min(reduce_dim, k_beg + part_len) : reduce_dim;
        for (int ib = beg[0]; ib < ib_end; ++ib) {
          const int c = ib << 6;
          const int w0 = c << 1;
          const int rem = inner - c;
          uint64 alo = id_lo;
          uint64 ahi = id_hi;
          #pragma clang loop unroll(disable)
          for (int k = k_beg; k < k_end; ++k) {
            const float64 ra0 = (float64)v_u32_ld_tnsr_b((int5){w0,      k, o, 0, 0}, in);
            const float64 ra1 = (float64)v_u32_ld_tnsr_b((int5){w0 + 64, k, o, 0, 0}, in);
            const uint64 xlo = ra_i64_deinterleave(ra0, ra1, even_m, lid);
            const uint64 xhi = ra_i64_deinterleave(ra0, ra1, odd_m, lid);
            const uint128 nxt = ra_i64_combine(alo, ahi, xlo, xhi, op);
            alo = nxt.v1;
            ahi = nxt.v2;
          }
          const float64 lo_h0 = v_f32_mov_dual_group_all_b((float64)alo, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
          const float64 hi_h0 = v_f32_mov_dual_group_all_b((float64)ahi, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
          const uint64 out0 = ra_i64_interleave_half(lo_h0, hi_h0, dup_m, lid);
          if (stage_flags == 1) {
            v_u32_st_tnsr((int5){w0, p, o, 0, 0}, out, out0);
            if (rem > 32) {
              const float64 lo_h1 = v_f32_mov_dual_group_all_b((float64)alo, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
              const float64 hi_h1 = v_f32_mov_dual_group_all_b((float64)ahi, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
              v_u32_st_tnsr((int5){w0 + 64, p, o, 0, 0}, out, ra_i64_interleave_half(lo_h1, hi_h1, dup_m, lid));
            }
          } else {
            v_u32_st_tnsr((int5){w0, o, 0, 0, 0}, out, out0);
            if (rem > 32) {
              const float64 lo_h1 = v_f32_mov_dual_group_all_b((float64)alo, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
              const float64 hi_h1 = v_f32_mov_dual_group_all_b((float64)ahi, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
              v_u32_st_tnsr((int5){w0 + 64, o, 0, 0, 0}, out, ra_i64_interleave_half(lo_h1, hi_h1, dup_m, lid));
            }
          }
        }
      }
    }
    return;
  }

  if (stage_flags == 1) {
    const int p_end = s_i32_min(end[0], num_parts);
    const int o_end = s_i32_min(end[1], outer);
    for (int o = beg[1]; o < o_end; ++o) {
      for (int p = beg[0]; p < p_end; ++p) {
        const int k_beg = p * part_len;
        const int k_end = s_i32_min(reduce_dim, k_beg + part_len);
        uint128 res = {id_lo, id_hi};
        if (k_beg < k_end) {
          res = ra_i64_reduce_row_range(in, o, k_beg, k_end, op, id_lo, id_hi, lid, even_m, odd_m, mx1, mx2, mx4);
        }
        const uint64 pair = v_u32_sel_eq_u32_b(lid & 1u, 0u, res.v1, res.v2);
        v_u32_st_tnsr((int5){0, p, o, 0, 0}, out, pair);
      }
    }
    return;
  }

  // Final stage (inner == 1): 32 int64 (64 int32 words = 256B) per output cacheline slab.
  const int n_slabs = (outer + 31) >> 5;
  const int s_end = s_i32_min(end[0], n_slabs);
  for (int s = beg[0]; s < s_end; ++s) {
    const int r0 = s << 5;
    const int cnt = s_i32_min(32, outer - r0);
    uint64 out_w = (uint64)0u;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < cnt; ++j) {
      const int o = r0 + j;
      uint128 val = {id_lo, id_hi};
      if (stage_flags == 2) {
        #pragma clang loop unroll(disable)
        for (int p = 0; p < num_parts; ++p) {
          const unsigned int plo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, p, o, 0, 0}, in));
          const unsigned int phi = (unsigned int)s_i32_ld_g(gen_addr((int5){1, p, o, 0, 0}, in));
          val = ra_i64_combine(val.v1, val.v2, (uint64)plo, (uint64)phi, op);
        }
      } else {
        val = ra_i64_reduce_row_range(in, o, 0, reduce_dim, op, id_lo, id_hi, lid, even_m, odd_m, mx1, mx2, mx4);
      }
      const unsigned int w_lo_lane = (unsigned int)(j << 1);
      out_w = v_u32_sel_eq_u32_b(lid, w_lo_lane,      val.v1, out_w);
      out_w = v_u32_sel_eq_u32_b(lid, w_lo_lane + 1u, val.v2, out_w);
    }
    v_u32_st_tnsr((int5){r0 << 1, 0, 0, 0, 0}, out, out_w);
  }
}

#endif
#undef RA_ALL_DG
