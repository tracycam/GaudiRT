// SPDX-License-Identifier: Apache-2.0
// Stage 1 of 2-stage 24-core vocab sampler (gk_sample_vocab_mark_{bf16,f32}_v1):
//   - Grid: [num_slices, rows] (up to 24 TPC cores across slices & batch rows).
//   - Every slice starts on a 2048-token boundary (= 64 uint32s = 256B cache line
//     in ge_bits), and slice_meta / ge_summary use 256B-aligned rows per (s, row)
//     for strict zero cross-core cache-line overlap.
//   - Pass 1: slice max, argmax, first_nan, min_ord, max_ord. Early-exit if greedy.
//   - If eff_top_k <= 256 (mark_mode=1) or (eff_top_k == vocab_size && 0<top_p<1 && min_p<=0, mark_mode=2):
//       finds local Top-K (K = min(eff_top_k, 256, slice_len)) via pure-VPU
//       radix-4 (BF16, 8 passes) / 7-pivot (FP32, 11 passes), emits exact 2-level
//       bitmask (ge_bits + ge_summary) with <= 256 bits set per slice.
//       For mark_mode=2, also computes slice_total_w = sum(exp((v - slice_max)/temp)).
#include "../common/tpc_math_safe.h"

#define MARK_SLM_BUDGET 1024
#define MARK_TOPP_LOCAL_K 64

static inline uint64 float_to_ord_u32(float64 v) {
  uint64 b = (uint64)v;
  return v_u32_sel_grt_u32_b(b, 0x80000000u, b ^ 0xffffffffu, b | 0x80000000u);
}

#ifdef SAMPLE_BF16
static inline ushort128 bf16_to_ord_u16(bfloat128 raw, int nan_to_neg_inf) {
  ushort128 b = (ushort128)raw;
  if (nan_to_neg_inf != 0) {
    b = v_u16_sel_grt_u16_b(b & (unsigned short)0x7fffu, (unsigned short)0x7f80u,
                            (unsigned short)0xff80u, b);
  }
  return v_u16_sel_grt_u16_b(b, (unsigned short)0x8000u,
                             b ^ (unsigned short)0xffffu,
                             b | (unsigned short)0x8000u);
}

static inline ushort128 bcast_u32_to_u16(uint64 u) {
  return (ushort128)(u | v_u32_shl_b(u, 16));
}

static inline int64 reduce_add_u16(ushort128 acc) {
  uint128 u = convert_ushort128_to_uint128(acc, SW_LINEAR);
  return v_i32_reduce_nolut_add((int64)u.v1 + (int64)u.v2);
}
#endif

#ifdef SAMPLE_BF16
#define LOAD_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    float128 _pair = convert_bfloat128_to_float128( \
        v_bf16_ld_tnsr_b((int5){(BASE), (ROW), 0, 0, 0}, logits), SW_LINEAR); \
    (V0) = _pair.v1; \
    (V1) = _pair.v2; \
  } while (0)

#define LOAD_PAIR_TAIL(BASE, ROW, STOP, NI, V0, V1) \
  do { \
    const int _rem = s_i32_min(128, (STOP) - (BASE)); \
    float128 _pair = convert_bfloat128_to_float128( \
        v_bf16_ld_tnsr_partial_b((int5){(BASE), (ROW), 0, 0, 0}, logits, \
                                 (char)(_rem - 1), 0), SW_LINEAR); \
    (V0) = _pair.v1; \
    (V1) = _pair.v2; \
  } while (0)
#else
#define LOAD_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    (V0) = v_f32_ld_tnsr_b((int5){(BASE), (ROW), 0, 0, 0}, logits); \
    (V1) = v_f32_ld_tnsr_b((int5){(BASE) + 64, (ROW), 0, 0, 0}, logits); \
  } while (0)

#define LOAD_PAIR_TAIL(BASE, ROW, STOP, NI, V0, V1) \
  do { \
    const int _rem0 = s_i32_min(64, (STOP) - (BASE)); \
    (V0) = v_f32_ld_tnsr_partial_b((int5){(BASE), (ROW), 0, 0, 0}, logits, \
                                   (char)(_rem0 - 1), 0); \
    if ((STOP) - (BASE) > 64) { \
      const int _rem1 = s_i32_min(64, (STOP) - (BASE) - 64); \
      (V1) = v_f32_ld_tnsr_partial_b((int5){(BASE) + 64, (ROW), 0, 0, 0}, logits, \
                                     (char)(_rem1 - 1), 0); \
    } else { \
      (V1) = (NI); \
    } \
  } while (0)
#endif

#define SANITIZE_FULL(NAN_FLAG, NI, V0, V1) \
  do { \
    if ((NAN_FLAG) != 0) { \
      (V0) = v_f32_sel_grt_u32_b((uint64)(V0) & 0x7fffffffu, 0x7f800000u, (NI), (V0)); \
      (V1) = v_f32_sel_grt_u32_b((uint64)(V1) & 0x7fffffffu, 0x7f800000u, (NI), (V1)); \
    } \
  } while (0)

#define SANITIZE_TAIL(BASE, STOP, NAN_FLAG, NI, LANES, V0, V1, VAL0, VAL1) \
  do { \
    const int _val0 = s_i32_max(0, s_i32_min(64, (STOP) - (BASE))); \
    const int _val1 = s_i32_max(0, s_i32_min(64, (STOP) - ((BASE) + 64))); \
    (VAL0) = (unsigned int)_val0; \
    (VAL1) = (unsigned int)_val1; \
    if ((NAN_FLAG) != 0) { \
      (V0) = v_f32_sel_grt_u32_b((uint64)(V0) & 0x7fffffffu, 0x7f800000u, (NI), (V0)); \
      (V1) = v_f32_sel_grt_u32_b((uint64)(V1) & 0x7fffffffu, 0x7f800000u, (NI), (V1)); \
    } \
    (V0) = v_f32_sel_less_u32_b((LANES), (VAL0), (V0), (NI)); \
    (V1) = v_f32_sel_less_u32_b((LANES), (VAL1), (V1), (NI)); \
  } while (0)

void main(tensor logits, tensor temperatures, tensor top_ps, tensor top_ks,
          tensor min_ps, tensor slice_meta, tensor ge_bits, tensor ge_summary,
          int vocab_size, int nan_to_neg_inf, int num_slices, int slice_tokens) {
  const int rows = get_dim_size(logits, 1);
  const int sum_stride = get_dim_size(ge_summary, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const float ni = -1.0f / 0.0f;
  const int64 bit_w32 = (int64)((uint64)1u << (lanes & 31u));

#ifdef SAMPLE_BF16
  ushort128 cur_eq_blk[16];
  ushort128 win_eq_blk[16];
  const ushort128 lanes128 = (ushort128)read_lane_id_2b_b();
#else
  int64 cur_eq_blk[16];
  int64 win_eq_blk[16];
#endif

  for (int row = begin[1]; row < end[1]; ++row) {
    if (row >= rows) continue;
    int5 rpos = {row, 0, 0, 0, 0};
    const float temp = s_f32_ld_g(gen_addr(rpos, temperatures));
    const float top_p = s_f32_ld_g(gen_addr(rpos, top_ps));
    const int top_k_raw = s_i32_ld_g(gen_addr(rpos, top_ks));
    const float min_p = s_f32_ld_g(gen_addr(rpos, min_ps));
    const int eff_top_k = (top_k_raw <= 0 || top_k_raw > vocab_size) ? vocab_size : top_k_raw;

    const int max_local_k = MARK_SLM_BUDGET / num_slices;
    int mark_mode = 3;
    if (temp <= 0.0f || eff_top_k == 1) {
      mark_mode = 0;
    } else if (eff_top_k <= max_local_k) {
      mark_mode = 1;
    } else if (eff_top_k == vocab_size && top_p > 0.0f && top_p < 1.0f && min_p <= 0.0f) {
      mark_mode = 2;
    }

    for (int s = begin[0]; s < end[0]; ++s) {
      if (s >= num_slices) continue;
      const int start = s * slice_tokens;
      const int stop = s_i32_min(vocab_size, start + slice_tokens);
      const int slice_len = s_i32_max(0, stop - start);

      if (slice_len <= 0) {
        int64 meta = 0;
        meta = v_i32_sel_eq_u32_b(lanes, 0u, (int64)(uint64)0xff800000u, meta);
        meta = v_i32_sel_eq_u32_b(lanes, 1u, 2147483647, meta);
        meta = v_i32_sel_eq_u32_b(lanes, 2u, 2147483647, meta);
#ifdef SAMPLE_BF16
        meta = v_i32_sel_eq_u32_b(lanes, 3u, 0x0000ffff, meta);
#else
        meta = v_i32_sel_eq_u32_b(lanes, 3u, (int64)(uint64)0xffffffffu, meta);
#endif
        meta = v_i32_sel_eq_u32_b(lanes, 4u, 0, meta);
        meta = v_i32_sel_eq_u32_b(lanes, 5u, 0, meta);
        meta = v_i32_sel_eq_u32_b(lanes, 6u, 0, meta);
        meta = v_i32_sel_eq_u32_b(lanes, 7u, mark_mode, meta);
        meta = v_i32_sel_eq_u32_b(lanes, 8u, 0, meta);
        v_i32_st_tnsr((int5){0, s, row, 0, 0}, slice_meta, meta);
        continue;
      }

      const int full_end = start + ((slice_len) & ~127);
      const int has_tail = (full_end < stop);

      // -----------------------------------------------------------------------
      // Pass 1: slice max, argmax, first_nan, min_ord, max_ord.
      // -----------------------------------------------------------------------
      float64 best_val = ni;
      int64 best_idx = 2147483647;
      int64 first_nan = 2147483647;
#ifdef SAMPLE_BF16
      ushort128 min_ord16 = (unsigned short)0xffffu;
      ushort128 max_ord16 = (unsigned short)0x0000u;
#else
      uint64 min_ord32 = 0xffffffffu;
      uint64 max_ord32 = 0x00000000u;
#endif

      for (int base = start; base < full_end; base += 128) {
#ifdef SAMPLE_BF16
        bfloat128 raw = v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, logits);
        ushort128 ou = bf16_to_ord_u16(raw, nan_to_neg_inf);
        min_ord16 = v_u16_min_b(min_ord16, ou);
        max_ord16 = v_u16_max_b(max_ord16, ou);
        float128 pair = convert_bfloat128_to_float128(raw, SW_LINEAR);
        float64 v0 = pair.v1, v1 = pair.v2;
        SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
#else
        float64 v0, v1;
        LOAD_PAIR_FULL(base, row, v0, v1);
        SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        min_ord32 = v_u32_min_b(min_ord32, v_u32_min_b(o0, o1));
        max_ord32 = v_u32_max_b(max_ord32, v_u32_max_b(o0, o1));
#endif
        int64 idx0 = (int64)lanes + base;
        int64 idx1 = (int64)lanes + (base + 64);

        if (nan_to_neg_inf == 0) {
          int64 nan0 = v_i32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, idx0, 2147483647);
          int64 nan1 = v_i32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, idx1, 2147483647);
          first_nan = v_i32_min_b(first_nan, v_i32_min_b(nan0, nan1));
        }

        int64 b_idx = v_i32_sel_grt_f32_b(
            v0, best_val, idx0,
            v_i32_sel_eq_f32_b(v0, best_val, v_i32_min_b(best_idx, idx0), best_idx));
        float64 b_val = v_f32_max_b(best_val, v0);

        best_idx = v_i32_sel_grt_f32_b(
            v1, b_val, idx1,
            v_i32_sel_eq_f32_b(v1, b_val, v_i32_min_b(b_idx, idx1), b_idx));
        best_val = v_f32_max_b(b_val, v1);
      }

      if (has_tail) {
        const int base = full_end;
        float64 v0, v1;
        LOAD_PAIR_TAIL(base, row, stop, ni, v0, v1);
        unsigned int val0, val1;
        SANITIZE_TAIL(base, stop, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);

        int64 idx0 = v_i32_sel_less_u32_b(lanes, val0, (int64)lanes + base, 2147483647);
        int64 idx1 = v_i32_sel_less_u32_b(lanes, val1, (int64)lanes + (base + 64), 2147483647);

        if (nan_to_neg_inf == 0) {
          int64 nan0 = v_i32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, idx0, 2147483647);
          int64 nan1 = v_i32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, idx1, 2147483647);
          first_nan = v_i32_min_b(first_nan, v_i32_min_b(nan0, nan1));
        }

        int64 b_idx = v_i32_sel_grt_f32_b(
            v0, best_val, idx0,
            v_i32_sel_eq_f32_b(v0, best_val, v_i32_min_b(best_idx, idx0), best_idx));
        float64 b_val = v_f32_max_b(best_val, v0);

        best_idx = v_i32_sel_grt_f32_b(
            v1, b_val, idx1,
            v_i32_sel_eq_f32_b(v1, b_val, v_i32_min_b(b_idx, idx1), b_idx));
        best_val = v_f32_max_b(b_val, v1);

#ifdef SAMPLE_BF16
        const int rem = stop - base;
        bfloat128 raw_t = v_bf16_ld_tnsr_partial_b((int5){base, row, 0, 0, 0}, logits,
                                                   (char)(rem - 1), 0);
        ushort128 ou_t = bf16_to_ord_u16(raw_t, nan_to_neg_inf);
        min_ord16 = v_u16_min_b(min_ord16, v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                                                ou_t, (unsigned short)0xffffu));
        max_ord16 = v_u16_max_b(max_ord16, v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                                                ou_t, (unsigned short)0x0000u));
#else
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        min_ord32 = v_u32_min_b(min_ord32, v_u32_sel_less_u32_b(lanes, val0, o0, 0xffffffffu));
        min_ord32 = v_u32_min_b(min_ord32, v_u32_sel_less_u32_b(lanes, val1, o1, 0xffffffffu));
        max_ord32 = v_u32_max_b(max_ord32, v_u32_sel_less_u32_b(lanes, val0, o0, 0x00000000u));
        max_ord32 = v_u32_max_b(max_ord32, v_u32_sel_less_u32_b(lanes, val1, o1, 0x00000000u));
#endif
      }

      float64 max_vec = v_f32_reduce_nolut_max(best_val);
      int64 argmax_vec = v_i32_reduce_nolut_min(
          v_i32_sel_eq_f32_b(best_val, max_vec, best_idx, 2147483647));
      int64 nan_idx = (nan_to_neg_inf == 0) ? v_i32_reduce_nolut_min(first_nan) : (int64)2147483647;

#ifdef SAMPLE_BF16
      uint128 mn16_u32 = convert_ushort128_to_uint128(min_ord16, SW_LINEAR);
      uint128 mx16_u32 = convert_ushort128_to_uint128(max_ord16, SW_LINEAR);
      uint64 min_ord_u = (uint64)v_i32_reduce_nolut_min(
          v_i32_min_b((int64)mn16_u32.v1, (int64)mn16_u32.v2));
      uint64 max_ord_u = (uint64)v_i32_reduce_nolut_max(
          v_i32_max_b((int64)mx16_u32.v1, (int64)mx16_u32.v2));
#else
      uint64 min_ord_u = (uint64)v_i32_reduce_nolut_min(
          (int64)(min_ord32 ^ 0x80000000u)) ^ 0x80000000u;
      uint64 max_ord_u = (uint64)v_i32_reduce_nolut_max(
          (int64)(max_ord32 ^ 0x80000000u)) ^ 0x80000000u;
#endif

      uint64 thresh_u = min_ord_u;
      float64 slice_total_w = 0.0f;
      int64 gt_hi_cnt = 0;

      if (mark_mode == 1 || mark_mode == 2) {
        const int target_k = (mark_mode == 1) ? eff_top_k : MARK_TOPP_LOCAL_K;
        const int local_k = s_i32_min(target_k, slice_len);
        int64 cutoff_tie_idx = stop;

        if (local_k < slice_len) {
          uint64 lo_u = min_ord_u;
          uint64 hi_u = max_ord_u;

#ifdef SAMPLE_BF16
          const int full_end2 = start + ((slice_len) & ~255);
          for (int step = 0; step < 8; ++step) {
            uint64 span = hi_u - lo_u;
            uint64 q = (span + 3u) >> 2;
            uint64 m1_32 = v_u32_min_b(hi_u, lo_u + q);
            uint64 m2_32 = v_u32_min_b(hi_u, lo_u + (q << 1));
            uint64 m3_32 = v_u32_min_b(hi_u, lo_u + q + (q << 1));

            ushort128 m1 = bcast_u32_to_u16(m1_32);
            ushort128 m2 = bcast_u32_to_u16(m2_32);
            ushort128 m3 = bcast_u32_to_u16(m3_32);

            ushort128 c1 = (unsigned short)0;
            ushort128 c2 = (unsigned short)0;
            ushort128 c3 = (unsigned short)0;

            for (int base = start; base < full_end2; base += 256) {
              bfloat128 r0 = v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, logits);
              bfloat128 r1 = v_bf16_ld_tnsr_b((int5){base + 128, row, 0, 0, 0}, logits);
              ushort128 o0 = bf16_to_ord_u16(r0, nan_to_neg_inf);
              ushort128 o1 = bf16_to_ord_u16(r1, nan_to_neg_inf);
              c1 += v_u16_sel_geq_u16_b(o0, m1, (unsigned short)1, (unsigned short)0);
              c2 += v_u16_sel_geq_u16_b(o0, m2, (unsigned short)1, (unsigned short)0);
              c3 += v_u16_sel_geq_u16_b(o0, m3, (unsigned short)1, (unsigned short)0);
              c1 += v_u16_sel_geq_u16_b(o1, m1, (unsigned short)1, (unsigned short)0);
              c2 += v_u16_sel_geq_u16_b(o1, m2, (unsigned short)1, (unsigned short)0);
              c3 += v_u16_sel_geq_u16_b(o1, m3, (unsigned short)1, (unsigned short)0);
            }
            for (int base = full_end2; base < stop; base += 128) {
              const int rem = s_i32_min(128, stop - base);
              bfloat128 rt = (rem == 128)
                  ? v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, logits)
                  : v_bf16_ld_tnsr_partial_b((int5){base, row, 0, 0, 0}, logits, (char)(rem - 1), 0);
              ushort128 ot = bf16_to_ord_u16(rt, nan_to_neg_inf);
              c1 += v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                         v_u16_sel_geq_u16_b(ot, m1, (unsigned short)1, (unsigned short)0),
                                         (unsigned short)0);
              c2 += v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                         v_u16_sel_geq_u16_b(ot, m2, (unsigned short)1, (unsigned short)0),
                                         (unsigned short)0);
              c3 += v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                         v_u16_sel_geq_u16_b(ot, m3, (unsigned short)1, (unsigned short)0),
                                         (unsigned short)0);
            }

            int64 t1 = reduce_add_u16(c1);
            int64 t2 = reduce_add_u16(c2);
            int64 t3 = reduce_add_u16(c3);

            uint64 nlo = v_u32_sel_geq_i32_b(t3, local_k, m3_32,
                           v_u32_sel_geq_i32_b(t2, local_k, m2_32,
                             v_u32_sel_geq_i32_b(t1, local_k, m1_32, lo_u)));
            uint64 nhi = v_u32_sel_less_i32_b(t1, local_k, m1_32 - 1u,
                           v_u32_sel_less_i32_b(t2, local_k, m2_32 - 1u,
                             v_u32_sel_less_i32_b(t3, local_k, m3_32 - 1u, hi_u)));
            int64 ngt = v_i32_sel_less_i32_b(t1, local_k, t1,
                          v_i32_sel_less_i32_b(t2, local_k, t2,
                            v_i32_sel_less_i32_b(t3, local_k, t3, gt_hi_cnt)));

            lo_u = v_u32_sel_eq_u32_b(span, 0u, lo_u, nlo);
            hi_u = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_max_b(nlo, nhi));
            gt_hi_cnt = v_i32_sel_eq_u32_b(span, 0u, gt_hi_cnt, ngt);
          }

          thresh_u = lo_u;
          int64 tie_quota = (int64)local_k - gt_hi_cnt;
          ushort128 th16 = bcast_u32_to_u16(thresh_u);

          int64 running_ties = 0;
          int64 blk_found = 0;
          int64 win_blk_base = start;
          int64 win_blk_prev = 0;
          for (int c = 0; c < 16; ++c) win_eq_blk[c] = (unsigned short)0;

          for (int blk = start; blk < stop; blk += 2048) {
            ushort128 eq_acc = (unsigned short)0;
            const int blk_end = s_i32_min(stop, blk + 2048);
            int c = 0;
            for (int base = blk; base < blk_end; base += 128, ++c) {
              const int rem = s_i32_min(128, blk_end - base);
              bfloat128 r = (rem == 128)
                  ? v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, logits)
                  : v_bf16_ld_tnsr_partial_b((int5){base, row, 0, 0, 0}, logits, (char)(rem - 1), 0);
              ushort128 o = bf16_to_ord_u16(r, nan_to_neg_inf);
              ushort128 eq = v_u16_sel_eq_u16_b(o, th16, (unsigned short)1, (unsigned short)0);
              if (rem < 128) {
                eq = v_u16_sel_less_u16_b(lanes128, (unsigned short)rem, eq, (unsigned short)0);
              }
              cur_eq_blk[c] = eq;
              eq_acc += eq;
            }
            for (; c < 16; ++c) cur_eq_blk[c] = (unsigned short)0;

            int64 next_ties = running_ties + reduce_add_u16(eq_acc);
            int64 hit = v_i32_sel_eq_i32_b(blk_found, 0,
                                           v_i32_sel_geq_i32_b(next_ties, tie_quota, 1, 0), 0);
            ushort128 hit16 = bcast_u32_to_u16((uint64)hit);
            win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
            win_blk_prev = v_i32_sel_eq_i32_b(hit, 1, running_ties, win_blk_prev);
            blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
            for (int j = 0; j < 16; ++j) {
              win_eq_blk[j] = v_u16_sel_eq_u16_b(hit16, (unsigned short)1,
                                                 cur_eq_blk[j], win_eq_blk[j]);
            }
            running_ties = next_ties;
          }

          int64 sub_run = win_blk_prev;
          int64 tie_found = 0, tie_base = start, tie_prev = 0, tie_vec = 0;
          for (int c = 0; c < 16; ++c) {
            uint128 eu = convert_ushort128_to_uint128(win_eq_blk[c], SW_LINEAR);
            int64 m0 = (int64)eu.v1;
            int64 next0 = sub_run + v_i32_reduce_nolut_add(m0);
            int64 h0 = v_i32_sel_eq_i32_b(tie_found, 0,
                                          v_i32_sel_geq_i32_b(next0, tie_quota, 1, 0), 0);
            tie_base = v_i32_sel_eq_i32_b(h0, 1, win_blk_base + (c * 128), tie_base);
            tie_prev = v_i32_sel_eq_i32_b(h0, 1, sub_run, tie_prev);
            tie_vec = v_i32_sel_eq_i32_b(h0, 1, m0, tie_vec);
            tie_found = v_i32_sel_eq_i32_b(h0, 1, 1, tie_found);
            sub_run = next0;

            int64 m1 = (int64)eu.v2;
            int64 next1 = sub_run + v_i32_reduce_nolut_add(m1);
            int64 h1 = v_i32_sel_eq_i32_b(tie_found, 0,
                                          v_i32_sel_geq_i32_b(next1, tie_quota, 1, 0), 0);
            tie_base = v_i32_sel_eq_i32_b(h1, 1, win_blk_base + (c * 128 + 64), tie_base);
            tie_prev = v_i32_sel_eq_i32_b(h1, 1, sub_run, tie_prev);
            tie_vec = v_i32_sel_eq_i32_b(h1, 1, m1, tie_vec);
            tie_found = v_i32_sel_eq_i32_b(h1, 1, 1, tie_found);
            sub_run = next1;
          }
          int64 l0 = 0, l1 = 63;
          for (int b = 0; b < 6; ++b) {
            int64 mid = (l0 + l1) >> 1;
            int64 pref = v_i32_reduce_nolut_add(v_i32_sel_leq_i32_b((int64)lanes, mid, tie_vec, 0));
            int64 cum = tie_prev + pref;
            l1 = v_i32_sel_geq_i32_b(cum, tie_quota, mid, l1);
            l0 = v_i32_sel_less_i32_b(cum, tie_quota, mid + 1, l0);
          }
          cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, stop);
#else
          for (int step = 0; step < 11; ++step) {
            uint64 span = hi_u - lo_u;
            uint64 q = (span >> 3) + v_u32_sel_eq_u32_b(span & 7u, 0u, 0u, 1u);
            uint64 m1 = v_u32_sel_grt_u32_b(hi_u - lo_u, q, lo_u + q, hi_u);
            uint64 m2 = v_u32_sel_grt_u32_b(hi_u - m1, q, m1 + q, hi_u);
            uint64 m3 = v_u32_sel_grt_u32_b(hi_u - m2, q, m2 + q, hi_u);
            uint64 m4 = v_u32_sel_grt_u32_b(hi_u - m3, q, m3 + q, hi_u);
            uint64 m5 = v_u32_sel_grt_u32_b(hi_u - m4, q, m4 + q, hi_u);
            uint64 m6 = v_u32_sel_grt_u32_b(hi_u - m5, q, m5 + q, hi_u);
            uint64 m7 = v_u32_sel_grt_u32_b(hi_u - m6, q, m6 + q, hi_u);

            int64 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            for (int base = start; base < full_end; base += 128) {
              float64 v0, v1;
              LOAD_PAIR_FULL(base, row, v0, v1);
              SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
              uint64 o0 = float_to_ord_u32(v0);
              uint64 o1 = float_to_ord_u32(v1);
              c1 += v_i32_sel_geq_u32_b(o0, m1, 1, 0) + v_i32_sel_geq_u32_b(o1, m1, 1, 0);
              c2 += v_i32_sel_geq_u32_b(o0, m2, 1, 0) + v_i32_sel_geq_u32_b(o1, m2, 1, 0);
              c3 += v_i32_sel_geq_u32_b(o0, m3, 1, 0) + v_i32_sel_geq_u32_b(o1, m3, 1, 0);
              c4 += v_i32_sel_geq_u32_b(o0, m4, 1, 0) + v_i32_sel_geq_u32_b(o1, m4, 1, 0);
              c5 += v_i32_sel_geq_u32_b(o0, m5, 1, 0) + v_i32_sel_geq_u32_b(o1, m5, 1, 0);
              c6 += v_i32_sel_geq_u32_b(o0, m6, 1, 0) + v_i32_sel_geq_u32_b(o1, m6, 1, 0);
              c7 += v_i32_sel_geq_u32_b(o0, m7, 1, 0) + v_i32_sel_geq_u32_b(o1, m7, 1, 0);
            }
            if (has_tail) {
              const int base = full_end;
              float64 v0, v1;
              LOAD_PAIR_TAIL(base, row, stop, ni, v0, v1);
              unsigned int val0, val1;
              SANITIZE_TAIL(base, stop, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);
              uint64 o0 = float_to_ord_u32(v0);
              uint64 o1 = float_to_ord_u32(v1);
              c1 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m1, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m1, 1, 0), 0);
              c2 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m2, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m2, 1, 0), 0);
              c3 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m3, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m3, 1, 0), 0);
              c4 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m4, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m4, 1, 0), 0);
              c5 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m5, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m5, 1, 0), 0);
              c6 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m6, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m6, 1, 0), 0);
              c7 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m7, 1, 0), 0)
                  + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m7, 1, 0), 0);
            }

            int64 t1 = v_i32_reduce_nolut_add(c1);
            int64 t2 = v_i32_reduce_nolut_add(c2);
            int64 t3 = v_i32_reduce_nolut_add(c3);
            int64 t4 = v_i32_reduce_nolut_add(c4);
            int64 t5 = v_i32_reduce_nolut_add(c5);
            int64 t6 = v_i32_reduce_nolut_add(c6);
            int64 t7 = v_i32_reduce_nolut_add(c7);

            int64 ge7 = v_i32_sel_geq_i32_b(t7, local_k, 1, 0);
            int64 ge6 = v_i32_sel_geq_i32_b(t6, local_k, 1, 0);
            int64 ge5 = v_i32_sel_geq_i32_b(t5, local_k, 1, 0);
            int64 ge4 = v_i32_sel_geq_i32_b(t4, local_k, 1, 0);
            int64 ge3 = v_i32_sel_geq_i32_b(t3, local_k, 1, 0);
            int64 ge2 = v_i32_sel_geq_i32_b(t2, local_k, 1, 0);
            int64 ge1 = v_i32_sel_geq_i32_b(t1, local_k, 1, 0);

            uint64 nlo = v_u32_sel_eq_i32_b(ge7, 1, m7,
                           v_u32_sel_eq_i32_b(ge6, 1, m6,
                             v_u32_sel_eq_i32_b(ge5, 1, m5,
                               v_u32_sel_eq_i32_b(ge4, 1, m4,
                                 v_u32_sel_eq_i32_b(ge3, 1, m3,
                                   v_u32_sel_eq_i32_b(ge2, 1, m2,
                                     v_u32_sel_eq_i32_b(ge1, 1, m1, lo_u)))))));
            uint64 nhi = v_u32_sel_eq_i32_b(ge1, 0, m1 - 1u,
                           v_u32_sel_eq_i32_b(ge2, 0, m2 - 1u,
                             v_u32_sel_eq_i32_b(ge3, 0, m3 - 1u,
                               v_u32_sel_eq_i32_b(ge4, 0, m4 - 1u,
                                 v_u32_sel_eq_i32_b(ge5, 0, m5 - 1u,
                                   v_u32_sel_eq_i32_b(ge6, 0, m6 - 1u,
                                     v_u32_sel_eq_i32_b(ge7, 0, m7 - 1u, hi_u)))))));
            int64 ngt = v_i32_sel_eq_i32_b(ge1, 0, t1,
                          v_i32_sel_eq_i32_b(ge2, 0, t2,
                            v_i32_sel_eq_i32_b(ge3, 0, t3,
                              v_i32_sel_eq_i32_b(ge4, 0, t4,
                                v_i32_sel_eq_i32_b(ge5, 0, t5,
                                  v_i32_sel_eq_i32_b(ge6, 0, t6,
                                    v_i32_sel_eq_i32_b(ge7, 0, t7, gt_hi_cnt)))))));

            lo_u = v_u32_sel_eq_u32_b(span, 0u, lo_u, nlo);
            hi_u = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_max_b(nlo, nhi));
            gt_hi_cnt = v_i32_sel_eq_u32_b(span, 0u, gt_hi_cnt, ngt);
          }

          thresh_u = lo_u;
          int64 tie_quota = (int64)local_k - gt_hi_cnt;

          int64 running_ties = 0, blk_found = 0, win_blk_base = start, win_blk_prev = 0;
          for (int j = 0; j < 16; ++j) win_eq_blk[j] = 0;

          for (int blk = start; blk < stop; blk += 1024) {
            int64 eq_acc = 0;
            const int blk_end = s_i32_min(stop, blk + 1024);
            int j = 0;
            for (int base = blk; base < blk_end; base += 128, j += 2) {
              float64 v0, v1;
              unsigned int val0 = 64u, val1 = 64u;
              if (base + 128 <= blk_end) {
                LOAD_PAIR_FULL(base, row, v0, v1);
                SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
              } else {
                LOAD_PAIR_TAIL(base, row, stop, ni, v0, v1);
                SANITIZE_TAIL(base, stop, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);
              }
              uint64 o0 = float_to_ord_u32(v0);
              uint64 o1 = float_to_ord_u32(v1);
              int64 m0 = v_i32_sel_eq_u32_b(o0, thresh_u, 1, 0);
              int64 m1 = v_i32_sel_eq_u32_b(o1, thresh_u, 1, 0);
              if (base + 128 > blk_end) {
                m0 = v_i32_sel_less_u32_b(lanes, val0, m0, 0);
                m1 = v_i32_sel_less_u32_b(lanes, val1, m1, 0);
              }
              cur_eq_blk[j] = m0;
              cur_eq_blk[j + 1] = m1;
              eq_acc += m0 + m1;
            }
            for (; j < 16; ++j) cur_eq_blk[j] = 0;

            int64 next_ties = running_ties + v_i32_reduce_nolut_add(eq_acc);
            int64 hit = v_i32_sel_eq_i32_b(blk_found, 0,
                                           v_i32_sel_geq_i32_b(next_ties, tie_quota, 1, 0), 0);
            win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
            win_blk_prev = v_i32_sel_eq_i32_b(hit, 1, running_ties, win_blk_prev);
            blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
            for (int k = 0; k < 16; ++k) {
              win_eq_blk[k] = v_i32_sel_eq_i32_b(hit, 1, cur_eq_blk[k], win_eq_blk[k]);
            }
            running_ties = next_ties;
          }

          int64 sub_run = win_blk_prev;
          int64 tie_found = 0, tie_base = start, tie_prev = 0, tie_vec = 0;
          for (int k = 0; k < 16; ++k) {
            int64 mk = win_eq_blk[k];
            int64 nextk = sub_run + v_i32_reduce_nolut_add(mk);
            int64 hk = v_i32_sel_eq_i32_b(tie_found, 0,
                                          v_i32_sel_geq_i32_b(nextk, tie_quota, 1, 0), 0);
            tie_base = v_i32_sel_eq_i32_b(hk, 1, win_blk_base + (k * 64), tie_base);
            tie_prev = v_i32_sel_eq_i32_b(hk, 1, sub_run, tie_prev);
            tie_vec = v_i32_sel_eq_i32_b(hk, 1, mk, tie_vec);
            tie_found = v_i32_sel_eq_i32_b(hk, 1, 1, tie_found);
            sub_run = nextk;
          }
          int64 l0 = 0, l1 = 63;
          for (int b = 0; b < 6; ++b) {
            int64 mid = (l0 + l1) >> 1;
            int64 pref = v_i32_reduce_nolut_add(v_i32_sel_leq_i32_b((int64)lanes, mid, tie_vec, 0));
            int64 cum = tie_prev + pref;
            l1 = v_i32_sel_geq_i32_b(cum, tie_quota, mid, l1);
            l0 = v_i32_sel_less_i32_b(cum, tie_quota, mid + 1, l0);
          }
          cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, stop);
#endif
        }

        // ---------------------------------------------------------------------
        // Pass 2c: Emit 2-level bitmask (ge_bits + ge_summary) AND (for mark_mode=2)
        // simultaneously accumulate slice_total_w = sum(exp((v - slice_max)/temp))!
        // Each 2048-token block writes 1 full 256B line (64 uint32 words) to ge_bits.
        // ---------------------------------------------------------------------
        const float inv_temp = 1.0f / temp;
        float64 tw_acc = 0.0f;
#ifdef SAMPLE_BF16
        ushort128 th16 = bcast_u32_to_u16(thresh_u);
#endif
        const int slice_blocks = (slice_len + 2047) / 2048;
        int64 sum_vec = 0;
        int sum_vec_base = 0;

        for (int b = 0; b < slice_blocks; ++b) {
          const int blk_start = start + b * 2048;
          const int blk_end = s_i32_min(stop, blk_start + 2048);
          int64 bits_out = 0;

          for (int c = 0; c < 16; ++c) {
            const int base = blk_start + c * 128;
            if (base >= blk_end) break;
            const int rem = s_i32_min(128, blk_end - base);
            int64 keep0 = 0, keep1 = 0;

#ifdef SAMPLE_BF16
            bfloat128 raw = (rem == 128)
                ? v_bf16_ld_tnsr_b((int5){base, row, 0, 0, 0}, logits)
                : v_bf16_ld_tnsr_partial_b((int5){base, row, 0, 0, 0}, logits, (char)(rem - 1), 0);
            ushort128 ou = bf16_to_ord_u16(raw, nan_to_neg_inf);
            ushort128 gt16 = v_u16_sel_grt_u16_b(ou, th16, (unsigned short)1, (unsigned short)0);
            ushort128 eq16 = v_u16_sel_eq_u16_b(ou, th16, (unsigned short)1, (unsigned short)0);
            if (rem < 128) {
              gt16 = v_u16_sel_less_u16_b(lanes128, (unsigned short)rem, gt16, (unsigned short)0);
              eq16 = v_u16_sel_less_u16_b(lanes128, (unsigned short)rem, eq16, (unsigned short)0);
            }
            uint128 gt32 = convert_ushort128_to_uint128(gt16, SW_LINEAR);
            uint128 eq32 = convert_ushort128_to_uint128(eq16, SW_LINEAR);
            int64 i0 = (int64)lanes + base;
            int64 i1 = (int64)lanes + (base + 64);
            keep0 = v_i32_sel_eq_i32_b((int64)gt32.v1, 1, 1,
                      v_i32_sel_eq_i32_b((int64)eq32.v1, 1,
                        v_i32_sel_leq_i32_b(i0, cutoff_tie_idx, 1, 0), 0));
            keep1 = v_i32_sel_eq_i32_b((int64)gt32.v2, 1, 1,
                      v_i32_sel_eq_i32_b((int64)eq32.v2, 1,
                        v_i32_sel_leq_i32_b(i1, cutoff_tie_idx, 1, 0), 0));
            if (mark_mode == 2) {
              float128 pair = convert_bfloat128_to_float128(raw, SW_LINEAR);
              float64 v0 = pair.v1, v1 = pair.v2;
              if (rem == 128) {
                SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
              } else {
                unsigned int val0, val1;
                SANITIZE_TAIL(base, stop, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);
              }
              float64 d0 = (v0 - max_vec) * inv_temp;
              float64 d1 = (v1 - max_vec) * inv_temp;
              float64 w0, w1;
              TPC_EXP_NEG_F32_PAIR(d0, d1, w0, w1);
              w0 = v_f32_sel_less_f32_b(d0, -87.33654475f, 0.0f, w0);
              w1 = v_f32_sel_less_f32_b(d1, -87.33654475f, 0.0f, w1);
              w0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(v0, ni, 0.0f, w0));
              w1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(v1, ni, 0.0f, w1));
              if (rem < 128) {
                unsigned int val0 = (unsigned int)s_i32_min(64, rem);
                unsigned int val1 = (unsigned int)s_i32_max(0, rem - 64);
                w0 = v_f32_sel_less_u32_b(lanes, val0, w0, 0.0f);
                w1 = v_f32_sel_less_u32_b(lanes, val1, w1, 0.0f);
              }
              tw_acc += w0 + w1;
            }
#else
            float64 v0, v1;
            unsigned int val0 = 64u, val1 = 64u;
            if (rem == 128) {
              LOAD_PAIR_FULL(base, row, v0, v1);
              SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
            } else {
              LOAD_PAIR_TAIL(base, row, stop, ni, v0, v1);
              SANITIZE_TAIL(base, stop, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);
            }
            uint64 o0 = float_to_ord_u32(v0);
            uint64 o1 = float_to_ord_u32(v1);
            int64 i0 = (int64)lanes + base;
            int64 i1 = (int64)lanes + (base + 64);
            keep0 = v_i32_sel_grt_u32_b(o0, thresh_u, 1,
                      v_i32_sel_eq_u32_b(o0, thresh_u, v_i32_sel_leq_i32_b(i0, cutoff_tie_idx, 1, 0), 0));
            keep1 = v_i32_sel_grt_u32_b(o1, thresh_u, 1,
                      v_i32_sel_eq_u32_b(o1, thresh_u, v_i32_sel_leq_i32_b(i1, cutoff_tie_idx, 1, 0), 0));
            if (rem < 128) {
              keep0 = v_i32_sel_less_u32_b(lanes, val0, keep0, 0);
              keep1 = v_i32_sel_less_u32_b(lanes, val1, keep1, 0);
            }
            if (mark_mode == 2) {
              float64 d0 = (v0 - max_vec) * inv_temp;
              float64 d1 = (v1 - max_vec) * inv_temp;
              float64 w0, w1;
              TPC_EXP_NEG_F32_PAIR(d0, d1, w0, w1);
              w0 = v_f32_sel_less_f32_b(d0, -87.33654475f, 0.0f, w0);
              w1 = v_f32_sel_less_f32_b(d1, -87.33654475f, 0.0f, w1);
              w0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(v0, ni, 0.0f, w0));
              w1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(v1, ni, 0.0f, w1));
              if (rem < 128) {
                w0 = v_f32_sel_less_u32_b(lanes, val0, w0, 0.0f);
                w1 = v_f32_sel_less_u32_b(lanes, val1, w1, 0.0f);
              }
              tw_acc += w0 + w1;
            }
#endif
            // Pack keep0 (64 bits -> 2 uint32 words) and keep1 (64 bits -> 2 uint32 words)
            // into lanes 4*c .. 4*c+3 of bits_out.
            int64 b0 = v_i32_sel_eq_i32_b(keep0, 1, bit_w32, 0);
            int64 b1 = v_i32_sel_eq_i32_b(keep1, 1, bit_w32, 0);
            int64 w0_lo = v_i32_reduce_nolut_add(v_i32_sel_less_u32_b(lanes, 32u, b0, 0));
            int64 w0_hi = v_i32_reduce_nolut_add(v_i32_sel_geq_u32_b(lanes, 32u, b0, 0));
            int64 w1_lo = v_i32_reduce_nolut_add(v_i32_sel_less_u32_b(lanes, 32u, b1, 0));
            int64 w1_hi = v_i32_reduce_nolut_add(v_i32_sel_geq_u32_b(lanes, 32u, b1, 0));
            const unsigned int wd = (unsigned int)(c * 4);
            bits_out = v_i32_sel_eq_u32_b(lanes, wd + 0u, w0_lo, bits_out);
            bits_out = v_i32_sel_eq_u32_b(lanes, wd + 1u, w0_hi, bits_out);
            bits_out = v_i32_sel_eq_u32_b(lanes, wd + 2u, w1_lo, bits_out);
            bits_out = v_i32_sel_eq_u32_b(lanes, wd + 3u, w1_hi, bits_out);
          }

          // Store 64 uint32 words (= 256B full cache line) to ge_bits.
          v_i32_st_tnsr((int5){blk_start >> 5, row, 0, 0, 0}, ge_bits, bits_out);

          // Pack 2 summary uint32 words for this 2048-token block (lanes 0..31 and 32..63).
          int64 nz_w = v_i32_sel_neq_i32_b(bits_out, 0, bit_w32, 0);
          int64 sum_lo = v_i32_reduce_nolut_add(v_i32_sel_less_u32_b(lanes, 32u, nz_w, 0));
          int64 sum_hi = v_i32_reduce_nolut_add(v_i32_sel_geq_u32_b(lanes, 32u, nz_w, 0));
          const unsigned int sl = (unsigned int)((b * 2) & 63);
          sum_vec = v_i32_sel_eq_u32_b(lanes, sl + 0u, sum_lo, sum_vec);
          sum_vec = v_i32_sel_eq_u32_b(lanes, sl + 1u, sum_hi, sum_vec);
          if (sl == 62u || b == slice_blocks - 1) {
            v_i32_st_tnsr((int5){sum_vec_base, s, row, 0, 0}, ge_summary, sum_vec);
            sum_vec = 0;
            sum_vec_base += 64;
          }
        }
        // Zero any remaining summary cache lines up to sum_stride (optional, finish uses slice_blocks).
        if (mark_mode == 2) {
          slice_total_w = v_f32_reduce_nolut_add(tw_acc);
        }
      }

      // Write 256B slice_meta cache line for (s, row).
      int64 meta = 0;
      meta = v_i32_sel_eq_u32_b(lanes, 0u, (int64)max_vec, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 1u, argmax_vec, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 2u, nan_idx, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 3u, (int64)min_ord_u, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 4u, (int64)max_ord_u, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 5u, (int64)thresh_u, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 6u, (int64)slice_total_w, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 7u, mark_mode, meta);
      meta = v_i32_sel_eq_u32_b(lanes, 8u, slice_len, meta);
      v_i32_st_tnsr((int5){0, s, row, 0, 0}, slice_meta, meta);
    }
  }
}
