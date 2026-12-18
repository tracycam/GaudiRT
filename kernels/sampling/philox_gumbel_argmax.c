// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD fused logits-bias + optional Philox4x32-10 Gumbel-max / argmax.
//   PG_MODE == 0 : partial kernel (sampling/philox_gumbel_partial_{bf16,f32}.o)
//     Adds optional bias to base_logits, rounds to step_dtype (0=FP32, 1=BF16), optionally
//     writes logits_out, and optionally computes per-part (max_val, bitcast_f32(global_idx))
//     with exact Philox4x32-10 Gumbel-max when temperature[row] != 0 (skipping Philox
//     completely when temperature[row] == 0 or sample_enabled == 0).
//     Matches PyTorch/Triton lowest-NaN and lowest-index tie-breaking bit-for-bit.
//     Index space: {parts, rows, 1, 1, 1}.
//   PG_MODE == 1 : finish kernel (sampling/philox_gumbel_finish.o)
//     Reduces [world * rows, parts * 2] FP32 partials -> [rows] INT64 (2 x INT32).
//     Index space: {rows, 1, 1, 1, 1}.
#include "tpc_math_safe.h"

#ifndef PG_MODE
#define PG_MODE 0
#endif
#ifndef BASE_BF16
#define BASE_BF16 1
#endif

#if PG_MODE == 0

#define PG_ALL_DG \
  (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline uint64 pg_swap_g01(uint64 v) {
  return (uint64)v_f32_mov_group_b(
      (float64)v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | PG_ALL_DG, 0);
}

// Exact 32x32 -> (hi, lo) unsigned multiply in 32-bit vector ALU (zero 64-bit emulation).
static inline uint128 pg_mul32_hi_lo(uint64 a, unsigned int b) {
  const unsigned int blo = b & 0xFFFFu;
  const unsigned int bhi = b >> 16u;
  const uint64 alo = a & 0xFFFFu;
  const uint64 ahi = v_u32_shr_b(a, 16u);
  const uint64 p0 = alo * blo;
  const uint64 p1 = alo * bhi;
  const uint64 p2 = ahi * blo;
  const uint64 p3 = ahi * bhi;
  const uint64 mid = v_u32_shr_b(p0, 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  const uint64 lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
  const uint64 hi = p3 + v_u32_shr_b(p1, 16u) + v_u32_shr_b(p2, 16u) + v_u32_shr_b(mid, 16u);
  return (uint128){hi, lo};
}

// Exact 32x32 -> (hi, lo) unsigned multiply on the scalar unit (used for lane-invariant
// Philox Round 0 pb and Round 1 pa, avoiding both redundant VPU work and tpc-clang's
// miscompilation of loop-hoisted vector `mul nuw` on splatted scalars).
#define PG_SMUL32_HI_LO(a_val, b_val, out_hi, out_lo) do { \
  const unsigned int _a = (unsigned int)(a_val); \
  const unsigned int _b = (unsigned int)(b_val); \
  const unsigned int _alo = _a & 0xFFFFu; \
  const unsigned int _ahi = _a >> 16u; \
  const unsigned int _blo = _b & 0xFFFFu; \
  const unsigned int _bhi = _b >> 16u; \
  const unsigned int _p0 = _alo * _blo; \
  const unsigned int _p1 = _alo * _bhi; \
  const unsigned int _p2 = _ahi * _blo; \
  const unsigned int _p3 = _ahi * _bhi; \
  const unsigned int _mid = (_p0 >> 16u) + (_p1 & 0xFFFFu) + (_p2 & 0xFFFFu); \
  (out_lo) = (_p0 & 0xFFFFu) | ((_mid & 0xFFFFu) << 16u); \
  (out_hi) = _p3 + (_p1 >> 16u) + (_p2 >> 16u) + (_mid >> 16u); \
} while (0)

// Expand DualGroup k (16 quads) of w across 64 lanes where lane i gets quad 16*k + (i >> 2).
static inline uint64 pg_expand_dg_quad(uint64 w, int k,
                                       uchar256 m_lo, uchar256 m_hi, uint64 dg_hi) {
  float64 wk;
  if (k == 0) {
    wk = v_f32_mov_dual_group_all_b((float64)w, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  } else if (k == 1) {
    wk = v_f32_mov_dual_group_all_b((float64)w, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  } else if (k == 2) {
    wk = v_f32_mov_dual_group_all_b((float64)w, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  } else {
    wk = v_f32_mov_dual_group_all_b((float64)w, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
  }
  const float64 sw = (float64)pg_swap_g01((uint64)wk);
  const float64 src = v_f32_sel_eq_u32_b(dg_hi, 0u, wk, sw);
  const float64 g0 = v_f32_shuffle_b(src, m_lo, 0, 0);
  const float64 g1 = v_f32_shuffle_b(src, m_hi, 0, 0);
  return (uint64)v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | PG_ALL_DG, g0);
}

static inline uint64 pg_interleave_quad_chunk(uint64 w0, uint64 w1, uint64 w2, uint64 w3,
                                              int k, uchar256 m_lo, uchar256 m_hi,
                                              uint64 dg_hi, uint64 l_mod4) {
  const uint64 r0 = pg_expand_dg_quad(w0, k, m_lo, m_hi, dg_hi);
  const uint64 r1 = pg_expand_dg_quad(w1, k, m_lo, m_hi, dg_hi);
  const uint64 r2 = pg_expand_dg_quad(w2, k, m_lo, m_hi, dg_hi);
  const uint64 r3 = pg_expand_dg_quad(w3, k, m_lo, m_hi, dg_hi);
  const uint64 p01 = v_u32_sel_eq_u32_b(l_mod4 & 1u, 0u, r0, r1);
  const uint64 p23 = v_u32_sel_eq_u32_b(l_mod4 & 1u, 0u, r2, r3);
  return v_u32_sel_eq_u32_b(l_mod4 & 2u, 0u, p01, p23);
}

// Pure-VPU exact -log1p(-u) for u in (0, 1) (0 LUTs, < 1 ULP even for tiny u ~ 2^-33).
static inline float64 pg_neg_log1p_neg(float64 u) {
  const float64 s = u * tpc_rcp_nonneg_f32(2.0f - u);
  const float64 s2 = s * s;
  float64 poly = (1.0f / 11.0f);
  poly = v_f32_mac_b(poly, s2, 1.0f / 9.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f, 0);
  const float64 small_res = (2.0f * s) * poly;
  const float64 large_res = -tpc_log_f32_safe(1.0f - u);
  return v_f32_sel_leq_f32_b(u, 0.5f, small_res, large_res);
}

static inline float64 pg_apply_gumbel(float64 val, uint64 bits, float temp, float inv_temp) {
  const float64 u = (v_convert_u32_to_f32_b(bits, SW_RHNE) + 0.5f) * 2.3283064365386963e-10f;
  const float64 exp_noise = pg_neg_log1p_neg(u);
  const float64 scaled = tpc_exact_div_const_f32(val, temp, inv_temp);
  return scaled - tpc_log_f32_safe(exp_noise);
}

static inline float64 pg_round_step(float64 v, int step_is_bf16) {
  if (!step_is_bf16) return v;
  const bfloat128 b = convert_float128_to_bfloat128((float128){v, (float64)0.0f}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(b, SW_LINEAR).v1;
}

static inline float64 pg_load_vec64(tensor t, int c0, int r, int is_bf16) {
  if (is_bf16) {
    return convert_bfloat128_to_float128(
               v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, t), SW_LINEAR)
        .v1;
  }
  return v_f32_ld_tnsr_b((int5){c0, r, 0, 0, 0}, t);
}

void main(tensor base_logits, tensor bias, tensor temperatures, tensor offset_buf,
          tensor logits_out, tensor partials,
          int rows, int width, int padded, int vocab_start, int blocks_per_part,
          int key_lo, int key_hi, int step,
          int flags) {
  // flags bits:
  //   bit 0 : has_bias (bias tensor valid; width <= padded)
  //   bit 1 : bias_is_bf16
  //   bit 2 : step_is_bf16 (also dtype of logits_out when store_logits=1)
  //   bit 3 : store_logits (write [padded, rows] to logits_out)
  //   bit 4 : do_select (compute partials [2, parts, rows])
  //   bit 5 : sample_enabled (read temperature[row]; if 0, force greedy)
  const int has_bias       = (flags & 1);
  const int bias_is_bf16   = (flags >> 1) & 1;
  const int step_is_bf16   = (flags >> 2) & 1;
  const int store_logits   = (flags >> 3) & 1;
  const int do_select      = (flags >> 4) & 1;
  const int sample_enabled = (flags >> 5) & 1;

  const uint64 lanes = read_lane_id_4b_b();
  const uint64 dg = lanes >> 4u;
  const uint64 j = lanes & 15u;
  const uint64 dg_hi = dg >> 1u;
  const uint64 l_mod4 = lanes & 3u;
  const uint64 l8 = lanes & 7u;
  const uchar256 m_lo = (uchar256)((128u + (((dg & 1u) << 2u) + (l8 >> 2u))) * 0x01010101u);
  const uchar256 m_hi = (uchar256)((128u + (((dg & 1u) << 2u) + 2u + (l8 >> 2u))) * 0x01010101u);

  const float neg_inf = -1.0f / 0.0f;
  const float nan_f32 = 0.0f / 0.0f;
  const int total_blocks = (padded > 0) ? ((padded + 255) >> 8) : 0;
  const unsigned int off_lo =
      sample_enabled ? (unsigned int)s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, offset_buf)) : 0u;
  unsigned int r0_pb_hi = 0u, r0_pb_lo = 0u;
  if (do_select && sample_enabled) {
    PG_SMUL32_HI_LO((unsigned int)step, 0xCD9E8D57u, r0_pb_hi, r0_pb_lo);
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[1], rows);

  for (int row = beg[1]; row < r_end; ++row) {
    const float temp = sample_enabled
        ? s_f32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, temperatures))
        : 0.0f;
    const int use_philox = (do_select && sample_enabled && temp != 0.0f);
    const float inv_temp = use_philox ? (1.0f / temp) : 1.0f;
    unsigned int r1_pa_hi = 0u, r1_pa_lo = 0u;
    const unsigned int r0_c0_s = r0_pb_hi ^ (unsigned int)row ^ (unsigned int)key_lo;
    if (use_philox) {
      PG_SMUL32_HI_LO(r0_c0_s, 0xD2511F53u, r1_pa_hi, r1_pa_lo);
    }

    for (int part = beg[0]; part < end[0]; ++part) {
      float64 best = neg_inf;
      int64 best_idx = 2147483647;
      int64 first_nan = 2147483647;

      const int first_blk = part * blocks_per_part;
      const int last_blk = s_i32_min(first_blk + blocks_per_part, total_blocks);

      for (int blk = first_blk; blk < last_blk; ++blk) {
        const int c_base = blk << 8;

        // Load 256 elements (4 x float64) from base_logits + optional bias.
#if BASE_BF16
        const float128 b01 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){c_base, row, 0, 0, 0}, base_logits), SW_LINEAR);
        const float128 b23 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){c_base + 128, row, 0, 0, 0}, base_logits), SW_LINEAR);
        float64 v0 = b01.v1, v1 = b01.v2, v2 = b23.v1, v3 = b23.v2;
#else
        float64 v0 = v_f32_ld_tnsr_b((int5){c_base,       row, 0, 0, 0}, base_logits);
        float64 v1 = v_f32_ld_tnsr_b((int5){c_base + 64,  row, 0, 0, 0}, base_logits);
        float64 v2 = v_f32_ld_tnsr_b((int5){c_base + 128, row, 0, 0, 0}, base_logits);
        float64 v3 = v_f32_ld_tnsr_b((int5){c_base + 192, row, 0, 0, 0}, base_logits);
#endif
        if (has_bias) {
          // Out-of-bounds lanes beyond width read 0 from bias tensor (dim0 == width).
          if (c_base < width) {
            if (bias_is_bf16) {
              const float128 d01 = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){c_base, row, 0, 0, 0}, bias), SW_LINEAR);
              v0 = v0 + d01.v1;
              v1 = v1 + d01.v2;
              if (c_base + 128 < width) {
                const float128 d23 = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){c_base + 128, row, 0, 0, 0}, bias), SW_LINEAR);
                v2 = v2 + d23.v1;
                v3 = v3 + d23.v2;
              }
            } else {
              v0 = v0 + v_f32_ld_tnsr_b((int5){c_base, row, 0, 0, 0}, bias);
              if (c_base + 64 < width)  v1 = v1 + v_f32_ld_tnsr_b((int5){c_base + 64,  row, 0, 0, 0}, bias);
              if (c_base + 128 < width) v2 = v2 + v_f32_ld_tnsr_b((int5){c_base + 128, row, 0, 0, 0}, bias);
              if (c_base + 192 < width) v3 = v3 + v_f32_ld_tnsr_b((int5){c_base + 192, row, 0, 0, 0}, bias);
            }
          }
        }

        if (step_is_bf16) {
          const bfloat128 q01 = convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
          const bfloat128 q23 = convert_float128_to_bfloat128((float128){v2, v3}, SW_LINEAR | SW_RHNE);
          if (store_logits) {
            v_bf16_st_tnsr((int5){c_base, row, 0, 0, 0}, logits_out, q01);
            if (c_base + 128 < padded) {
              v_bf16_st_tnsr((int5){c_base + 128, row, 0, 0, 0}, logits_out, q23);
            }
          }
          if (do_select) {
            const float128 r01 = convert_bfloat128_to_float128(q01, SW_LINEAR);
            const float128 r23 = convert_bfloat128_to_float128(q23, SW_LINEAR);
            v0 = r01.v1; v1 = r01.v2; v2 = r23.v1; v3 = r23.v2;
          }
        } else if (store_logits) {
          v_f32_st_tnsr((int5){c_base, row, 0, 0, 0}, logits_out, v0);
          if (c_base + 64 < padded)  v_f32_st_tnsr((int5){c_base + 64,  row, 0, 0, 0}, logits_out, v1);
          if (c_base + 128 < padded) v_f32_st_tnsr((int5){c_base + 128, row, 0, 0, 0}, logits_out, v2);
          if (c_base + 192 < padded) v_f32_st_tnsr((int5){c_base + 192, row, 0, 0, 0}, logits_out, v3);
        }

        if (do_select && c_base < width) {
          if (use_philox) {
            // 64 quads = 256 tokens in one Philox4x32-10 evaluation!
            // Round 0 pb and Round 1 pa are lane-invariant scalars precomputed above.
            uint64 c0 = (uint64)(unsigned int)((vocab_start + c_base) >> 2) + lanes;
            unsigned int k0 = (unsigned int)key_lo;
            unsigned int k1 = (unsigned int)key_hi;

            // Round 0
            const uint128 pa0 = pg_mul32_hi_lo(c0, 0xD2511F53u);
            uint64 c2 = pa0.v1 ^ (uint64)(off_lo ^ k1);
            uint64 c3 = pa0.v2;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;

            // Round 1
            const uint128 pb1 = pg_mul32_hi_lo(c2, 0xCD9E8D57u);
            c0 = pb1.v1 ^ (uint64)(r0_pb_lo ^ k0);
            uint64 c1 = pb1.v2;
            c2 = (uint64)(r1_pa_hi ^ k1) ^ c3;
            c3 = (uint64)r1_pa_lo;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;

            // Rounds 2..9 (all 4 words are lane-dependent vectors)
            #pragma clang loop unroll(full)
            for (int rnd = 2; rnd < 10; ++rnd) {
              const uint128 pb = pg_mul32_hi_lo(c2, 0xCD9E8D57u);
              const uint128 pa = pg_mul32_hi_lo(c0, 0xD2511F53u);
              c0 = pb.v1 ^ c1 ^ (uint64)k0;
              c1 = pb.v2;
              c2 = pa.v1 ^ c3 ^ (uint64)k1;
              c3 = pa.v2;
              k0 += 0x9E3779B9u;
              k1 += 0xBB67AE85u;
            }
            const uint64 b0 = pg_interleave_quad_chunk(c0, c1, c2, c3, 0, m_lo, m_hi, dg_hi, l_mod4);
            const uint64 b1 = pg_interleave_quad_chunk(c0, c1, c2, c3, 1, m_lo, m_hi, dg_hi, l_mod4);
            const uint64 b2 = pg_interleave_quad_chunk(c0, c1, c2, c3, 2, m_lo, m_hi, dg_hi, l_mod4);
            const uint64 b3 = pg_interleave_quad_chunk(c0, c1, c2, c3, 3, m_lo, m_hi, dg_hi, l_mod4);
            v0 = pg_apply_gumbel(v0, b0, temp, inv_temp);
            v1 = pg_apply_gumbel(v1, b1, temp, inv_temp);
            v2 = pg_apply_gumbel(v2, b2, temp, inv_temp);
            v3 = pg_apply_gumbel(v3, b3, temp, inv_temp);
          }

#define PG_UPDATE(val, off) do { \
          const uint64 col = lanes + (unsigned int)(c_base + (off)); \
          const int64 gidx = (int64)(col + (unsigned int)vocab_start); \
          const int64 vidx = v_i32_sel_less_u32_b(col, (unsigned int)width, gidx, 2147483647); \
          const uint64 mag = (uint64)(val) & 0x7FFFFFFFu; \
          const int64 nidx = v_i32_sel_grt_u32_b(mag, 0x7F800000u, vidx, 2147483647); \
          first_nan = v_i32_min_b(first_nan, nidx); \
          float64 clean = v_f32_sel_grt_u32_b(mag, 0x7F800000u, neg_inf, (val)); \
          clean = v_f32_sel_less_u32_b(col, (unsigned int)width, clean, neg_inf); \
          best_idx = v_i32_sel_grt_f32_b(clean, best, vidx, best_idx); \
          best_idx = v_i32_sel_eq_f32_b(clean, best, v_i32_min_b(vidx, best_idx), best_idx); \
          best = v_f32_max_b(best, clean); \
        } while (0)
          PG_UPDATE(v0, 0);
          PG_UPDATE(v1, 64);
          PG_UPDATE(v2, 128);
          PG_UPDATE(v3, 192);
#undef PG_UPDATE
        }
      }

      if (do_select) {
        const float64 max_v = v_f32_reduce_nolut_max(best);
        const int64 win_idx = v_i32_reduce_nolut_min(
            v_i32_sel_eq_f32_b(best, max_v, best_idx, 2147483647));
        const int64 nan_idx = v_i32_reduce_nolut_min(first_nan);
        const float64 out_val = v_f32_sel_eq_i32_b(nan_idx, 2147483647, max_v, nan_f32);
        const int64 out_idx = v_i32_sel_eq_i32_b(nan_idx, 2147483647, win_idx, nan_idx);
        // partials layout: {64, parts, rows} FP32 (1 cacheline per (part, row) for 24-core isolation).
        // Lane 0 holds out_val (f32), lane 1 holds bitcast_f32(out_idx).
        const float64 out_line = v_f32_sel_eq_u32_b(lanes, 1u, (float64)out_idx, out_val);
        v_f32_st_tnsr((int5){0, part, row, 0, 0}, partials, out_line);
      }
    }
  }
}

#else

// Reduce gathered partials {64, parts, rows, world} FP32 -> result {2, rows} INT32 (INT64).
// Host launcher aligns row box to multiples of 32 (32 * 8B = 256B cacheline disjoint).
void main(tensor gathered, tensor result, int rows, int parts, int world) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], rows);
  const float neg_inf = -1.0f / 0.0f;

  for (int row = beg[0]; row < r_end; ++row) {
    float best = neg_inf;
    int best_idx = 2147483647;
    int first_nan = 2147483647;
    for (int r = 0; r < world; ++r) {
      for (int p = 0; p < parts; ++p) {
        const float val = s_f32_ld_g(gen_addr((int5){0, p, row, r, 0}, gathered));
        const int idx = s_i32_ld_g(gen_addr((int5){1, p, row, r, 0}, gathered)) & 2147483647;
        if (idx == 2147483647) continue;
        if (val != val) {
          first_nan = s_i32_min(first_nan, idx);
        } else if (val > best || (val == best && idx < best_idx)) {
          best = val;
          best_idx = idx;
        }
      }
    }
    const int win = (first_nan != 2147483647) ? first_nan : best_idx;
    s_i32_st_g(gen_addr((int5){0, row, 0, 0, 0}, result), win);
    s_i32_st_g(gen_addr((int5){1, row, 0, 0, 0}, result), 0);
  }
}

#endif
