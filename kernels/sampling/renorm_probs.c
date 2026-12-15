// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT Gaudi2 Top-K and Top-P (nucleus) probability renormalization:
//   - Zero SFU LUTs (full 64 KiB VLM unlocked), 24-core row-parallel.
//   - Bit-exact IEEE-754 monotonic ordinal 7-pivot (FP32) / radix-4 (BF16) threshold search
//     with exact deterministic lowest-index tie-breaking (identical to torch.topk / torch.sort).
//   - Zero sorting, zero host sync, zero temporary HBM buffers.
// Compile modes:
//   default      : FP32 probs_in / probs_out (sampling/renorm_probs_f32.o)
//   -DRENORM_BF16: BF16 probs_in / probs_out (sampling/renorm_probs_bf16.o)
// Runtime SRF `mode`:
//   0 = top_k_renorm_prob (params: {rows} INT32 top_k)
//   1 = top_p_renorm_prob (params: {rows} FP32  top_p)
#include "tpc_math_safe.h"

static inline uint64 float_to_ord_u32(float64 v) {
  uint64 b = (uint64)v;
  return v_u32_sel_grt_u32_b(b, 0x80000000u, b ^ 0xffffffffu, b | 0x80000000u);
}

static inline float64 ord_u32_to_float(uint64 o) {
  uint64 b = v_u32_sel_geq_u32_b(o, 0x80000000u, o ^ 0x80000000u, o ^ 0xffffffffu);
  return (float64)b;
}

#ifdef RENORM_BF16
#define LOAD_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    float128 _pair = convert_bfloat128_to_float128( \
        v_bf16_ld_tnsr_b((int5){(BASE), (ROW), 0, 0, 0}, probs_in), SW_LINEAR); \
    (V0) = _pair.v1; \
    (V1) = _pair.v2; \
  } while (0)

#define LOAD_PAIR_TAIL(BASE, ROW, VOCAB, V0, V1, VAL0, VAL1) \
  do { \
    const int _rem = s_i32_min(128, (VOCAB) - (BASE)); \
    (VAL0) = (unsigned int)s_i32_max(0, s_i32_min(64, _rem)); \
    (VAL1) = (unsigned int)s_i32_max(0, s_i32_min(64, _rem - 64)); \
    float128 _pair = convert_bfloat128_to_float128( \
        v_bf16_ld_tnsr_partial_b((int5){(BASE), (ROW), 0, 0, 0}, probs_in, \
                                 (char)(_rem - 1), 0), SW_LINEAR); \
    (V0) = v_f32_sel_less_u32_b(lanes, (VAL0), _pair.v1, 0.0f); \
    (V1) = v_f32_sel_less_u32_b(lanes, (VAL1), _pair.v2, 0.0f); \
  } while (0)

#define STORE_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    bfloat128 _out = convert_float128_to_bfloat128((float128){(V0), (V1)}, SW_RHNE | SW_LINEAR); \
    v_bf16_st_tnsr((int5){(BASE), (ROW), 0, 0, 0}, probs_out, _out); \
  } while (0)

#define STORE_PAIR_TAIL(BASE, ROW, VOCAB, V0, V1) \
  do { \
    const int _rem = s_i32_min(128, (VOCAB) - (BASE)); \
    bfloat128 _out = convert_float128_to_bfloat128((float128){(V0), (V1)}, SW_RHNE | SW_LINEAR); \
    v_bf16_st_tnsr_partial((int5){(BASE), (ROW), 0, 0, 0}, probs_out, _out, \
                           (char)(_rem - 1), 0); \
  } while (0)
#else
#define LOAD_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    (V0) = v_f32_ld_tnsr_b((int5){(BASE), (ROW), 0, 0, 0}, probs_in); \
    (V1) = v_f32_ld_tnsr_b((int5){(BASE) + 64, (ROW), 0, 0, 0}, probs_in); \
  } while (0)

#define LOAD_PAIR_TAIL(BASE, ROW, VOCAB, V0, V1, VAL0, VAL1) \
  do { \
    const int _rem0 = s_i32_min(64, (VOCAB) - (BASE)); \
    (VAL0) = (unsigned int)s_i32_max(0, _rem0); \
    (V0) = v_f32_ld_tnsr_partial_b((int5){(BASE), (ROW), 0, 0, 0}, probs_in, \
                                   (char)(_rem0 - 1), 0); \
    (V0) = v_f32_sel_less_u32_b(lanes, (VAL0), (V0), 0.0f); \
    if ((VOCAB) - (BASE) > 64) { \
      const int _rem1 = s_i32_min(64, (VOCAB) - (BASE) - 64); \
      (VAL1) = (unsigned int)s_i32_max(0, _rem1); \
      (V1) = v_f32_ld_tnsr_partial_b((int5){(BASE) + 64, (ROW), 0, 0, 0}, probs_in, \
                                     (char)(_rem1 - 1), 0); \
      (V1) = v_f32_sel_less_u32_b(lanes, (VAL1), (V1), 0.0f); \
    } else { \
      (VAL1) = 0u; \
      (V1) = 0.0f; \
    } \
  } while (0)

#define STORE_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    v_f32_st_tnsr((int5){(BASE), (ROW), 0, 0, 0}, probs_out, (V0)); \
    v_f32_st_tnsr((int5){(BASE) + 64, (ROW), 0, 0, 0}, probs_out, (V1)); \
  } while (0)

#define STORE_PAIR_TAIL(BASE, ROW, VOCAB, V0, V1) \
  do { \
    const int _rem0 = s_i32_min(64, (VOCAB) - (BASE)); \
    v_f32_st_tnsr_partial((int5){(BASE), (ROW), 0, 0, 0}, probs_out, (V0), \
                          (char)(_rem0 - 1), 0); \
    if ((VOCAB) - (BASE) > 64) { \
      const int _rem1 = s_i32_min(64, (VOCAB) - (BASE) - 64); \
      v_f32_st_tnsr_partial((int5){(BASE) + 64, (ROW), 0, 0, 0}, probs_out, (V1), \
                            (char)(_rem1 - 1), 0); \
    } \
  } while (0)
#endif

void main(tensor probs_in, tensor params, tensor probs_out,
          int vocab_size, int mode) {
  const int rows = get_dim_size(probs_in, 1);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const int full_end = vocab_size & ~127;
  const int has_tail = (full_end < vocab_size);

  int64 cur_eq_blk[16];
  int64 win_eq_blk[16];

  for (int row = begin[0]; row < end[0]; ++row) {
    if (row >= rows || vocab_size <= 0) continue;
    int5 rpos = {row, 0, 0, 0, 0};

    if (mode == 0) {
      // =======================================================================
      // Mode 0: Top-K Probability Renormalization
      // =======================================================================
      const int k_raw = s_i32_ld_g(gen_addr(rpos, params));
      if (k_raw <= 0 || k_raw >= vocab_size) {
        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1;
          LOAD_PAIR_FULL(base, row, v0, v1);
          STORE_PAIR_FULL(base, row, v0, v1);
        }
        if (has_tail) {
          float64 v0, v1;
          unsigned int val0, val1;
          LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
          STORE_PAIR_TAIL(full_end, row, vocab_size, v0, v1);
        }
        continue;
      }

      // Pass 1: find [min_ord, max_ord] in exact monotonic uint32 space.
      uint64 min_ord = 0xffffffffu;
      uint64 max_ord = 0x00000000u;
      for (int base = 0; base < full_end; base += 128) {
        float64 v0, v1;
        LOAD_PAIR_FULL(base, row, v0, v1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        min_ord = v_u32_min_b(min_ord, v_u32_min_b(o0, o1));
        max_ord = v_u32_max_b(max_ord, v_u32_max_b(o0, o1));
      }
      if (has_tail) {
        float64 v0, v1;
        unsigned int val0, val1;
        LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        min_ord = v_u32_min_b(min_ord, v_u32_sel_less_u32_b(lanes, val0, o0, 0xffffffffu));
        min_ord = v_u32_min_b(min_ord, v_u32_sel_less_u32_b(lanes, val1, o1, 0xffffffffu));
        max_ord = v_u32_max_b(max_ord, v_u32_sel_less_u32_b(lanes, val0, o0, 0x00000000u));
        max_ord = v_u32_max_b(max_ord, v_u32_sel_less_u32_b(lanes, val1, o1, 0x00000000u));
      }
      uint64 lo_u = (uint64)v_i32_reduce_nolut_min(
          (int64)(min_ord ^ 0x80000000u)) ^ 0x80000000u;
      uint64 hi_u = (uint64)v_i32_reduce_nolut_max(
          (int64)(max_ord ^ 0x80000000u)) ^ 0x80000000u;
      int64 gt_hi_cnt = 0;

      // Pass 2: 11-step 7-pivot (8-way, 33 bits) overflow-safe exact ordinal search.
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
        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1;
          LOAD_PAIR_FULL(base, row, v0, v1);
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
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
          float64 v0, v1;
          unsigned int val0, val1;
          LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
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

        int64 ge7 = v_i32_sel_geq_i32_b(t7, k_raw, 1, 0);
        int64 ge6 = v_i32_sel_geq_i32_b(t6, k_raw, 1, 0);
        int64 ge5 = v_i32_sel_geq_i32_b(t5, k_raw, 1, 0);
        int64 ge4 = v_i32_sel_geq_i32_b(t4, k_raw, 1, 0);
        int64 ge3 = v_i32_sel_geq_i32_b(t3, k_raw, 1, 0);
        int64 ge2 = v_i32_sel_geq_i32_b(t2, k_raw, 1, 0);
        int64 ge1 = v_i32_sel_geq_i32_b(t1, k_raw, 1, 0);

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

      uint64 thresh_u = lo_u;
      int64 tie_quota = (int64)k_raw - gt_hi_cnt;

      // Pass 3: Block-buffered lowest-index tie cutoff + kept mass accumulation.
      int64 running_ties = 0;
      int64 blk_found = 0;
      int64 win_blk_base = 0;
      int64 win_blk_prev = 0;
      for (int j = 0; j < 16; ++j) win_eq_blk[j] = 0;
      float64 gt_sum_acc = 0.0f;

      for (int blk = 0; blk < vocab_size; blk += 1024) {
        int64 eq_acc = 0;
        const int blk_end = s_i32_min(vocab_size, blk + 1024);
        int j = 0;
        for (int base = blk; base < blk_end; base += 128, j += 2) {
          float64 v0, v1;
          unsigned int val0 = 64u, val1 = 64u;
          if (base + 128 <= blk_end) {
            LOAD_PAIR_FULL(base, row, v0, v1);
          } else {
            LOAD_PAIR_TAIL(base, row, vocab_size, v0, v1, val0, val1);
          }
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
          uint64 o0 = float_to_ord_u32(v0);
          uint64 o1 = float_to_ord_u32(v1);
          gt_sum_acc += v_f32_sel_grt_u32_b(o0, thresh_u, v0, 0.0f)
                      + v_f32_sel_grt_u32_b(o1, thresh_u, v1, 0.0f);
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
      int64 tie_found = 0;
      int64 tie_base = 0;
      int64 tie_prev = 0;
      int64 tie_vec = 0;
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
      int64 cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, vocab_size);
      float64 tau_f = ord_u32_to_float(thresh_u);
      float64 eq_kept = v_convert_i32_to_f32_b(v_i32_min_b(tie_quota, running_ties), SW_RHNE) * tau_f;
      float64 denom = v_f32_max_b(v_f32_reduce_nolut_add(gt_sum_acc) + eq_kept, 1.0e-12f);
      float64 inv_denom = tpc_rcp_nonneg_f32(denom);

      // Pass 4: mask & normalize -> probs_out.
      for (int base = 0; base < full_end; base += 128) {
        float64 v0, v1;
        LOAD_PAIR_FULL(base, row, v0, v1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        int64 i0 = (int64)lanes + base;
        int64 i1 = (int64)lanes + (base + 64);
        int64 keep0 = v_i32_sel_grt_u32_b(o0, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o0, thresh_u, v_i32_sel_leq_i32_b(i0, cutoff_tie_idx, 1, 0), 0));
        int64 keep1 = v_i32_sel_grt_u32_b(o1, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o1, thresh_u, v_i32_sel_leq_i32_b(i1, cutoff_tie_idx, 1, 0), 0));
        float64 r0 = v_f32_sel_eq_i32_b(keep0, 1, v0 * inv_denom, 0.0f);
        float64 r1 = v_f32_sel_eq_i32_b(keep1, 1, v1 * inv_denom, 0.0f);
        STORE_PAIR_FULL(base, row, r0, r1);
      }
      if (has_tail) {
        float64 v0, v1;
        unsigned int val0, val1;
        LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        int64 i0 = (int64)lanes + full_end;
        int64 i1 = (int64)lanes + (full_end + 64);
        int64 keep0 = v_i32_sel_grt_u32_b(o0, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o0, thresh_u, v_i32_sel_leq_i32_b(i0, cutoff_tie_idx, 1, 0), 0));
        int64 keep1 = v_i32_sel_grt_u32_b(o1, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o1, thresh_u, v_i32_sel_leq_i32_b(i1, cutoff_tie_idx, 1, 0), 0));
        float64 r0 = v_f32_sel_eq_i32_b(keep0, 1, v0 * inv_denom, 0.0f);
        float64 r1 = v_f32_sel_eq_i32_b(keep1, 1, v1 * inv_denom, 0.0f);
        STORE_PAIR_TAIL(full_end, row, vocab_size, r0, r1);
      }
    } else {
      // =======================================================================
      // Mode 1: Top-P (Nucleus) Probability Renormalization
      // Matches: keep = (cumsum(sorted_p) - sorted_p) < top_p; keep[..., 0] = True
      // =======================================================================
      const float tp = s_f32_ld_g(gen_addr(rpos, params));

      // Pass 1: total_p, max_p, lowest-index argmax, and [min_ord, max_ord].
      float64 total_acc = 0.0f;
      float64 best_val = -1.0f / 0.0f;
      int64 best_idx = 2147483647;
      uint64 min_ord = 0xffffffffu;
      uint64 max_ord = 0x00000000u;

      for (int base = 0; base < full_end; base += 128) {
        float64 v0, v1;
        LOAD_PAIR_FULL(base, row, v0, v1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        total_acc += v0 + v1;
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        min_ord = v_u32_min_b(min_ord, v_u32_min_b(o0, o1));
        max_ord = v_u32_max_b(max_ord, v_u32_max_b(o0, o1));
        int64 idx0 = (int64)lanes + base;
        int64 idx1 = (int64)lanes + (base + 64);
        int64 b_idx = v_i32_sel_grt_f32_b(v0, best_val, idx0,
                        v_i32_sel_eq_f32_b(v0, best_val, v_i32_min_b(best_idx, idx0), best_idx));
        float64 b_val = v_f32_max_b(best_val, v0);
        best_idx = v_i32_sel_grt_f32_b(v1, b_val, idx1,
                     v_i32_sel_eq_f32_b(v1, b_val, v_i32_min_b(b_idx, idx1), b_idx));
        best_val = v_f32_max_b(b_val, v1);
      }
      if (has_tail) {
        float64 v0, v1;
        unsigned int val0, val1;
        LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        total_acc += v0 + v1;
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        min_ord = v_u32_min_b(min_ord, v_u32_sel_less_u32_b(lanes, val0, o0, 0xffffffffu));
        min_ord = v_u32_min_b(min_ord, v_u32_sel_less_u32_b(lanes, val1, o1, 0xffffffffu));
        max_ord = v_u32_max_b(max_ord, v_u32_sel_less_u32_b(lanes, val0, o0, 0x00000000u));
        max_ord = v_u32_max_b(max_ord, v_u32_sel_less_u32_b(lanes, val1, o1, 0x00000000u));
        float64 ni = -1.0f / 0.0f;
        float64 tv0 = v_f32_sel_less_u32_b(lanes, val0, v0, ni);
        float64 tv1 = v_f32_sel_less_u32_b(lanes, val1, v1, ni);
        int64 idx0 = v_i32_sel_less_u32_b(lanes, val0, (int64)lanes + full_end, 2147483647);
        int64 idx1 = v_i32_sel_less_u32_b(lanes, val1, (int64)lanes + (full_end + 64), 2147483647);
        int64 b_idx = v_i32_sel_grt_f32_b(tv0, best_val, idx0,
                        v_i32_sel_eq_f32_b(tv0, best_val, v_i32_min_b(best_idx, idx0), best_idx));
        float64 b_val = v_f32_max_b(best_val, tv0);
        best_idx = v_i32_sel_grt_f32_b(tv1, b_val, idx1,
                     v_i32_sel_eq_f32_b(tv1, b_val, v_i32_min_b(b_idx, idx1), b_idx));
        best_val = v_f32_max_b(b_val, tv1);
      }

      float64 total_p_vec = v_f32_reduce_nolut_add(total_acc);
      float64 max_p_vec = v_f32_reduce_nolut_max(best_val);
      int64 argmax_vec = v_i32_reduce_nolut_min(
          v_i32_sel_eq_f32_b(best_val, max_p_vec, best_idx, 2147483647));

      if (tp >= 1.0f) {
        float64 inv_d = tpc_rcp_nonneg_f32(v_f32_max_b(total_p_vec, 1.0e-12f));
        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1;
          LOAD_PAIR_FULL(base, row, v0, v1);
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
          STORE_PAIR_FULL(base, row, v0 * inv_d, v1 * inv_d);
        }
        if (has_tail) {
          float64 v0, v1;
          unsigned int val0, val1;
          LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
          STORE_PAIR_TAIL(full_end, row, vocab_size, v0 * inv_d, v1 * inv_d);
        }
        continue;
      }

      if (tp <= 0.0f) {
        // Keep only argmax token (matches keep[..., 0] = True).
        float64 inv_d = tpc_rcp_nonneg_f32(v_f32_max_b(max_p_vec, 1.0e-12f));
        float64 top1_val = max_p_vec * inv_d;
        for (int base = 0; base < full_end; base += 128) {
          int64 i0 = (int64)lanes + base;
          int64 i1 = (int64)lanes + (base + 64);
          float64 r0 = v_f32_sel_eq_i32_b(i0, argmax_vec, top1_val, 0.0f);
          float64 r1 = v_f32_sel_eq_i32_b(i1, argmax_vec, top1_val, 0.0f);
          STORE_PAIR_FULL(base, row, r0, r1);
        }
        if (has_tail) {
          int64 i0 = (int64)lanes + full_end;
          int64 i1 = (int64)lanes + (full_end + 64);
          float64 r0 = v_f32_sel_eq_i32_b(i0, argmax_vec, top1_val, 0.0f);
          float64 r1 = v_f32_sel_eq_i32_b(i1, argmax_vec, top1_val, 0.0f);
          STORE_PAIR_TAIL(full_end, row, vocab_size, r0, r1);
        }
        continue;
      }

      // Pass 2: 11-step 7-pivot overflow-safe ordinal search for largest thresh_u with sum(p >= thresh_u) >= tp.
      uint64 lo_u = (uint64)v_i32_reduce_nolut_min(
          (int64)(min_ord ^ 0x80000000u)) ^ 0x80000000u;
      uint64 hi_u = (uint64)v_i32_reduce_nolut_max(
          (int64)(max_ord ^ 0x80000000u)) ^ 0x80000000u;
      float64 gt_sum_vec = 0.0f;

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

        float64 a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1;
          LOAD_PAIR_FULL(base, row, v0, v1);
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
          uint64 o0 = float_to_ord_u32(v0);
          uint64 o1 = float_to_ord_u32(v1);
          a1 += v_f32_sel_geq_u32_b(o0, m1, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m1, v1, 0.0f);
          a2 += v_f32_sel_geq_u32_b(o0, m2, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m2, v1, 0.0f);
          a3 += v_f32_sel_geq_u32_b(o0, m3, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m3, v1, 0.0f);
          a4 += v_f32_sel_geq_u32_b(o0, m4, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m4, v1, 0.0f);
          a5 += v_f32_sel_geq_u32_b(o0, m5, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m5, v1, 0.0f);
          a6 += v_f32_sel_geq_u32_b(o0, m6, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m6, v1, 0.0f);
          a7 += v_f32_sel_geq_u32_b(o0, m7, v0, 0.0f) + v_f32_sel_geq_u32_b(o1, m7, v1, 0.0f);
        }
        if (has_tail) {
          float64 v0, v1;
          unsigned int val0, val1;
          LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
          uint64 o0 = float_to_ord_u32(v0);
          uint64 o1 = float_to_ord_u32(v1);
          a1 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m1, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m1, v1, 0.0f), 0.0f);
          a2 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m2, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m2, v1, 0.0f), 0.0f);
          a3 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m3, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m3, v1, 0.0f), 0.0f);
          a4 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m4, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m4, v1, 0.0f), 0.0f);
          a5 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m5, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m5, v1, 0.0f), 0.0f);
          a6 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m6, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m6, v1, 0.0f), 0.0f);
          a7 += v_f32_sel_less_u32_b(lanes, val0, v_f32_sel_geq_u32_b(o0, m7, v0, 0.0f), 0.0f)
              + v_f32_sel_less_u32_b(lanes, val1, v_f32_sel_geq_u32_b(o1, m7, v1, 0.0f), 0.0f);
        }

        float64 r1 = v_f32_reduce_nolut_add(a1);
        float64 r2 = v_f32_reduce_nolut_add(a2);
        float64 r3 = v_f32_reduce_nolut_add(a3);
        float64 r4 = v_f32_reduce_nolut_add(a4);
        float64 r5 = v_f32_reduce_nolut_add(a5);
        float64 r6 = v_f32_reduce_nolut_add(a6);
        float64 r7 = v_f32_reduce_nolut_add(a7);

        int64 ge7 = v_i32_sel_geq_f32_b(r7, tp, 1, 0);
        int64 ge6 = v_i32_sel_geq_f32_b(r6, tp, 1, 0);
        int64 ge5 = v_i32_sel_geq_f32_b(r5, tp, 1, 0);
        int64 ge4 = v_i32_sel_geq_f32_b(r4, tp, 1, 0);
        int64 ge3 = v_i32_sel_geq_f32_b(r3, tp, 1, 0);
        int64 ge2 = v_i32_sel_geq_f32_b(r2, tp, 1, 0);
        int64 ge1 = v_i32_sel_geq_f32_b(r1, tp, 1, 0);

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
        float64 ngt = v_f32_sel_eq_i32_b(ge1, 0, r1,
                        v_f32_sel_eq_i32_b(ge2, 0, r2,
                          v_f32_sel_eq_i32_b(ge3, 0, r3,
                            v_f32_sel_eq_i32_b(ge4, 0, r4,
                              v_f32_sel_eq_i32_b(ge5, 0, r5,
                                v_f32_sel_eq_i32_b(ge6, 0, r6,
                                  v_f32_sel_eq_i32_b(ge7, 0, r7, gt_sum_vec)))))));

        lo_u = v_u32_sel_eq_u32_b(span, 0u, lo_u, nlo);
        hi_u = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_max_b(nlo, nhi));
        gt_sum_vec = v_f32_sel_eq_u32_b(span, 0u, gt_sum_vec, ngt);
      }

      uint64 thresh_u = lo_u;
      float64 tau_f = ord_u32_to_float(thresh_u);
      float64 tp_v = (float64)tp;
      float64 rem_f = v_f32_max_b(tp_v - gt_sum_vec, 0.0f);
      float64 rcp_tau_v = tpc_rcp_nonneg_f32(tau_f);
      float64 q_est = v_f32_min_b(rem_f * rcp_tau_v, (float)vocab_size);
      int64 q_i = v_convert_f32_to_i32_b(q_est, SW_RHNE);
      int64 q_m1 = v_i32_max_b(q_i - 1, 0);
      q_i = v_i32_sel_geq_f32_b(
          gt_sum_vec + v_convert_i32_to_f32_b(q_m1, SW_RHNE) * tau_f, tp_v, q_m1, q_i);
      q_i = v_i32_sel_less_f32_b(
          gt_sum_vec + v_convert_i32_to_f32_b(q_i, SW_RHNE) * tau_f, tp_v, q_i + 1, q_i);
      q_i = v_i32_sel_less_f32_b(
          gt_sum_vec + v_convert_i32_to_f32_b(q_i, SW_RHNE) * tau_f, tp_v, q_i + 1, q_i);
      int64 zero_tau_q = v_i32_sel_leq_f32_b(
          total_p_vec, tp_v, vocab_size,
          v_i32_sel_leq_f32_b(gt_sum_vec, 0.0f, 1, 0));
      int64 pos_tau_q = v_i32_sel_grt_f32_b(rem_f, 0.0f, v_i32_max_b(q_i, 1), 0);
      int64 tie_quota = v_i32_sel_leq_f32_b(
          total_p_vec, tp_v, vocab_size,
          v_i32_min_b(v_i32_sel_grt_f32_b(tau_f, 0.0f, pos_tau_q, zero_tau_q), vocab_size));

      // Pass 3: Block-buffered tie cutoff for elements with ord == thresh_u.
      int64 running_ties = 0;
      int64 blk_found = 0;
      int64 win_blk_base = 0;
      int64 win_blk_prev = 0;
      for (int j = 0; j < 16; ++j) win_eq_blk[j] = 0;

      for (int blk = 0; blk < vocab_size; blk += 1024) {
        int64 eq_acc = 0;
        const int blk_end = s_i32_min(vocab_size, blk + 1024);
        int j = 0;
        for (int base = blk; base < blk_end; base += 128, j += 2) {
          float64 v0, v1;
          unsigned int val0 = 64u, val1 = 64u;
          if (base + 128 <= blk_end) {
            LOAD_PAIR_FULL(base, row, v0, v1);
          } else {
            LOAD_PAIR_TAIL(base, row, vocab_size, v0, v1, val0, val1);
          }
          v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
          v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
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
      int64 tie_found = 0;
      int64 tie_base = 0;
      int64 tie_prev = 0;
      int64 tie_vec = 0;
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
      int64 cutoff_tie_idx = v_i32_sel_leq_i32_b(
          tie_quota, 0, -1,
          v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, vocab_size));

      float64 eq_kept = v_convert_i32_to_f32_b(v_i32_min_b(tie_quota, running_ties), SW_RHNE) * tau_f;
      float64 denom = v_f32_sel_leq_f32_b(
          total_p_vec, tp_v, v_f32_max_b(total_p_vec, 1.0e-12f),
          v_f32_max_b(gt_sum_vec + eq_kept, 1.0e-12f));
      float64 inv_denom = tpc_rcp_nonneg_f32(denom);

      // Pass 4: mask & normalize -> probs_out.
      for (int base = 0; base < full_end; base += 128) {
        float64 v0, v1;
        LOAD_PAIR_FULL(base, row, v0, v1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        int64 i0 = (int64)lanes + base;
        int64 i1 = (int64)lanes + (base + 64);
        int64 keep0 = v_i32_sel_grt_u32_b(o0, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o0, thresh_u, v_i32_sel_leq_i32_b(i0, cutoff_tie_idx, 1, 0), 0));
        int64 keep1 = v_i32_sel_grt_u32_b(o1, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o1, thresh_u, v_i32_sel_leq_i32_b(i1, cutoff_tie_idx, 1, 0), 0));
        float64 r0 = v_f32_sel_eq_i32_b(keep0, 1, v0 * inv_denom, 0.0f);
        float64 r1 = v_f32_sel_eq_i32_b(keep1, 1, v1 * inv_denom, 0.0f);
        STORE_PAIR_FULL(base, row, r0, r1);
      }
      if (has_tail) {
        float64 v0, v1;
        unsigned int val0, val1;
        LOAD_PAIR_TAIL(full_end, row, vocab_size, v0, v1, val0, val1);
        v0 = v_f32_sel_grt_u32_b((uint64)v0 & 0x7fffffffu, 0x7f800000u, 0.0f, v0);
        v1 = v_f32_sel_grt_u32_b((uint64)v1 & 0x7fffffffu, 0x7f800000u, 0.0f, v1);
        uint64 o0 = float_to_ord_u32(v0);
        uint64 o1 = float_to_ord_u32(v1);
        int64 i0 = (int64)lanes + full_end;
        int64 i1 = (int64)lanes + (full_end + 64);
        int64 keep0 = v_i32_sel_grt_u32_b(o0, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o0, thresh_u, v_i32_sel_leq_i32_b(i0, cutoff_tie_idx, 1, 0), 0));
        int64 keep1 = v_i32_sel_grt_u32_b(o1, thresh_u, 1,
                        v_i32_sel_eq_u32_b(o1, thresh_u, v_i32_sel_leq_i32_b(i1, cutoff_tie_idx, 1, 0), 0));
        float64 r0 = v_f32_sel_eq_i32_b(keep0, 1, v0 * inv_denom, 0.0f);
        float64 r1 = v_f32_sel_eq_i32_b(keep1, 1, v1 * inv_denom, 0.0f);
        STORE_PAIR_TAIL(full_end, row, vocab_size, r0, r1);
      }
    }
  }
}
