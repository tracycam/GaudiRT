// SPDX-License-Identifier: Apache-2.0
// Optimized Gaudi2 pure-VPU vocab sampler (gk_sample_vocab_{bf16,f32}_v1):
//   - Zero SFU LUTs (all reductions use *_nolut_* -> full 64 KiB VLM unlocked)
//   - Branch-free interior full-line 256B loads (tail handled once outside loop)
//   - BF16 Top-K: 8-pass 128-lane uint16 radix-4 (2x unrolled, zero bf16->f32,
//     tracks gt_hi_cnt so zero extra gt_cnt pass)
//   - FP32 Top-K: 11-pass 7-pivot (8-way) search with exact gt_hi_cnt
//   - Top-P: 7-pivot (8-way) search fused into Pass 3 (BF16: 6 passes total in
//     ord_u16 space; FP32: 8 passes total in [0,1]), tracks kept_w so zero extra
//     kept_w pass (down from 26 full expf passes -> 6/8 passes!)
//   - Block-buffered tie-cutoff and Philox-4x32-10 CDF scans: 32x-64x fewer
//     cross-lane reductions (121/242 vs 3,880/7,760 for V=248,320)
#include "tpc_math_safe.h"

// Maps any non-NaN IEEE-754 FP32 value to a strictly monotonic unsigned uint32
// across [-Inf, +Inf] with -0.0f == +0.0f == 0x80000000u.
static inline uint64 float_to_ord_u32(float64 v) {
  uint64 b = (uint64)v;
  return v_u32_sel_grt_u32_b(b, 0x80000000u, b ^ 0xffffffffu, b | 0x80000000u);
}

#ifdef SAMPLE_BF16
// Maps 128 BF16 values directly to strictly monotonic unsigned uint16 keys in
// [0x0000, 0xffff] with -0.0 == +0.0 == 0x8000u (zero bf16->f32 conversion).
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

// Replicates a broadcast uint32 key (in [0, 0xffff]) across all 128 uint16 lanes.
static inline ushort128 bcast_u32_to_u16(uint64 u) {
  return (ushort128)(u | v_u32_shl_b(u, 16));
}

// Inverse of bf16_to_ord_u16: converts a broadcast uint32 key in [0, 0xffff]
// back to its exact FP32 value (called once per pass outside inner loops).
static inline float64 ord_u16_to_f32(uint64 ord) {
  uint64 bf = v_u32_sel_geq_u32_b(ord, 0x8000u, ord ^ 0x8000u, ord ^ 0xffffu);
  return (float64)v_u32_shl_b(bf, 16);
}

static inline int64 reduce_add_u16(ushort128 acc) {
  uint128 u = convert_ushort128_to_uint128(acc, SW_LINEAR);
  return v_i32_reduce_nolut_add((int64)u.v1 + (int64)u.v2);
}
#endif

#define MULHILO32(A, B, LO, HI) \
  do { \
    const unsigned int _a = (A); \
    const unsigned int _b = (B); \
    const unsigned int _a0 = _a & 0xffffu; \
    const unsigned int _a1 = _a >> 16; \
    const unsigned int _b0 = _b & 0xffffu; \
    const unsigned int _b1 = _b >> 16; \
    const unsigned int _p00 = _a0 * _b0; \
    const unsigned int _p01 = _a0 * _b1; \
    const unsigned int _p10 = _a1 * _b0; \
    const unsigned int _p11 = _a1 * _b1; \
    const unsigned int _mid = (_p00 >> 16) + (_p01 & 0xffffu) + (_p10 & 0xffffu); \
    (LO) = (_p00 & 0xffffu) | ((_mid & 0xffffu) << 16); \
    (HI) = _p11 + (_p01 >> 16) + (_p10 >> 16) + (_mid >> 16); \
  } while (0)

static inline float philox_uniform_f32(unsigned int c0, unsigned int k0, unsigned int k1) {
  unsigned int c1 = 0u, c2 = 0u, c3 = 0u;
  #pragma clang loop unroll(disable)
  for (int r = 0; r < 10; ++r) {
    unsigned int lo0, hi0, lo1, hi1;
    MULHILO32(0xD2511F53u, c0, lo0, hi0);
    MULHILO32(0xCD9E8D57u, c2, lo1, hi1);
    const unsigned int nc0 = hi1 ^ c1 ^ k0;
    const unsigned int nc1 = lo1;
    const unsigned int nc2 = hi0 ^ c3 ^ k1;
    const unsigned int nc3 = lo0;
    c0 = nc0;
    c1 = nc1;
    c2 = nc2;
    c3 = nc3;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

#ifdef SAMPLE_BF16
#define LOAD_PAIR_FULL(BASE, ROW, V0, V1) \
  do { \
    float128 _pair = convert_bfloat128_to_float128( \
        v_bf16_ld_tnsr_b((int5){(BASE), (ROW), 0, 0, 0}, logits), SW_LINEAR); \
    (V0) = _pair.v1; \
    (V1) = _pair.v2; \
  } while (0)

#define LOAD_PAIR_TAIL(BASE, ROW, VOCAB, NI, V0, V1) \
  do { \
    const int _rem = s_i32_min(128, (VOCAB) - (BASE)); \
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

#define LOAD_PAIR_TAIL(BASE, ROW, VOCAB, NI, V0, V1) \
  do { \
    const int _rem0 = s_i32_min(64, (VOCAB) - (BASE)); \
    (V0) = v_f32_ld_tnsr_partial_b((int5){(BASE), (ROW), 0, 0, 0}, logits, \
                                   (char)(_rem0 - 1), 0); \
    if ((VOCAB) - (BASE) > 64) { \
      const int _rem1 = s_i32_min(64, (VOCAB) - (BASE) - 64); \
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

#define SANITIZE_TAIL(BASE, VOCAB, NAN_FLAG, NI, LANES, V0, V1, VAL0, VAL1) \
  do { \
    const int _val0 = s_i32_max(0, s_i32_min(64, (VOCAB) - (BASE))); \
    const int _val1 = s_i32_max(0, s_i32_min(64, (VOCAB) - ((BASE) + 64))); \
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
          tensor min_ps, tensor seeds, tensor output_ids,
          tensor output_chosen_logit, tensor output_logsumexp,
          int vocab_size, int nan_to_neg_inf, int stats_mode) {
  const int rows = get_dim_size(logits, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const float ni = -1.0f / 0.0f;
  const int full_end = vocab_size & ~127;
  const int has_tail = (full_end < vocab_size);

  // VLM block buffers (all 0 LUTs -> 64 KiB VLM unlocked; max 8 KiB used here).
#ifdef SAMPLE_BF16
  ushort128 cur_eq_blk[16];
  ushort128 win_eq_blk[16];
#else
  int64 cur_eq_blk[16];
  int64 win_eq_blk[16];
#endif
  float64 cur_w_blk[16];
  float64 win_w_blk[16];
  float64 cur_v_blk[16];
  float64 win_v_blk[16];

  for (int row = begin[0]; row < end[0]; ++row) {
    if (row >= rows) continue;
    int5 rpos = {row, 0, 0, 0, 0};
    int5 out_pos = {row, 0, 0, 0, 0};
    if (vocab_size <= 0) {
      int64 z = 0;
      float64 zf = 0.0f;
      v_i32_st_tnsr_partial(out_pos, output_ids, z, 0, 0);
      if (stats_mode != 0) {
        v_f32_st_tnsr_partial(out_pos, output_chosen_logit, zf, 0, 0);
        v_f32_st_tnsr_partial(out_pos, output_logsumexp, zf, 0, 0);
      }
      continue;
    }

    const float temp = s_f32_ld_g(gen_addr(rpos, temperatures));
    const float top_p = s_f32_ld_g(gen_addr(rpos, top_ps));
    const int top_k_raw = s_i32_ld_g(gen_addr(rpos, top_ks));
    const float min_p = s_f32_ld_g(gen_addr(rpos, min_ps));
    int5 spos0 = {0, row, 0, 0, 0};
    int5 spos1 = {1, row, 0, 0, 0};
    const unsigned int seed0 = (unsigned int)s_i32_ld_g(gen_addr(spos0, seeds));
    const unsigned int seed1 = (unsigned int)s_i32_ld_g(gen_addr(spos1, seeds));
    const int eff_top_k = (top_k_raw <= 0 || top_k_raw > vocab_size) ? vocab_size : top_k_raw;

    // -------------------------------------------------------------------------
    // Pass 1: max logit, lowest-index argmax, first NaN, and [min_ord, max_ord].
    // -------------------------------------------------------------------------
    float64 best_val = ni;
    int64 best_idx = 2147483647;
    int64 first_nan = 2147483647;
#ifdef SAMPLE_BF16
    ushort128 min_ord16 = (unsigned short)0xffffu;
    ushort128 max_ord16 = (unsigned short)0x0000u;
    const ushort128 lanes128 = (ushort128)read_lane_id_2b_b();
#else
    uint64 min_ord32 = 0xffffffffu;
    uint64 max_ord32 = 0x00000000u;
#endif

    for (int base = 0; base < full_end; base += 128) {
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
      LOAD_PAIR_TAIL(base, row, vocab_size, ni, v0, v1);
      unsigned int val0, val1;
      SANITIZE_TAIL(base, vocab_size, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);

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
      const int rem = vocab_size - base;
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
    if (nan_to_neg_inf == 0) {
      int64 nan_idx = v_i32_reduce_nolut_min(first_nan);
      argmax_vec = v_i32_sel_less_i32_b(nan_idx, vocab_size, nan_idx, argmax_vec);
    }

    // Helper: emit optional 12B scalar stats (chosen_logit, logsumexp) in FP32 with 0 SFU LUTs.
    // Reuses Pass-3 full-vocab sum_exp and Pass-5 captured chosen logit when available (0 extra
    // HBM passes, 100% pure VPU with zero VRF->SRF scalar transfer).
    #define EMIT_SCALAR_STATS(CHOSEN_ID_VEC, HAVE_CHOSEN_RAW, CHOSEN_RAW_VEC, HAVE_FULL_SUM, FULL_SUM_VEC) \
      do { \
        if (stats_mode != 0) { \
          const float _sinv = (stats_mode == 1 && temp > 0.0f) ? (1.0f / temp) : 1.0f; \
          float64 _craw = (CHOSEN_RAW_VEC); \
          float64 _fsum = (FULL_SUM_VEC); \
          if (!(HAVE_FULL_SUM) || !(HAVE_CHOSEN_RAW)) { \
            float64 _sacc = 0.0f; \
            float64 _cacc = ni; \
            for (int _b = 0; _b < full_end; _b += 128) { \
              float64 _v0, _v1; \
              LOAD_PAIR_FULL(_b, row, _v0, _v1); \
              SANITIZE_FULL(nan_to_neg_inf, ni, _v0, _v1); \
              if (!(HAVE_CHOSEN_RAW)) { \
                _cacc = v_f32_sel_eq_i32_b((int64)lanes + _b, (CHOSEN_ID_VEC), _v0, _cacc); \
                _cacc = v_f32_sel_eq_i32_b((int64)lanes + (_b + 64), (CHOSEN_ID_VEC), _v1, _cacc); \
              } \
              if (!(HAVE_FULL_SUM)) { \
                float64 _d0 = (_v0 - max_vec) * _sinv; \
                float64 _d1 = (_v1 - max_vec) * _sinv; \
                float64 _e0, _e1; \
                TPC_EXP_NEG_F32_PAIR(_d0, _d1, _e0, _e1); \
                _e0 = v_f32_sel_less_f32_b(_d0, -87.33654475f, 0.0f, _e0); \
                _e1 = v_f32_sel_less_f32_b(_d1, -87.33654475f, 0.0f, _e1); \
                _e0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(_v0, ni, 0.0f, _e0)); \
                _e1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(_v1, ni, 0.0f, _e1)); \
                _sacc += _e0 + _e1; \
              } \
            } \
            if (has_tail) { \
              float64 _v0, _v1; \
              unsigned int _sval0, _sval1; \
              LOAD_PAIR_TAIL(full_end, row, vocab_size, ni, _v0, _v1); \
              SANITIZE_TAIL(full_end, vocab_size, nan_to_neg_inf, ni, lanes, _v0, _v1, _sval0, _sval1); \
              if (!(HAVE_CHOSEN_RAW)) { \
                _cacc = v_f32_sel_eq_i32_b((int64)lanes + full_end, (CHOSEN_ID_VEC), _v0, _cacc); \
                _cacc = v_f32_sel_eq_i32_b((int64)lanes + (full_end + 64), (CHOSEN_ID_VEC), _v1, _cacc); \
              } \
              if (!(HAVE_FULL_SUM)) { \
                float64 _d0 = (_v0 - max_vec) * _sinv; \
                float64 _d1 = (_v1 - max_vec) * _sinv; \
                float64 _e0, _e1; \
                TPC_EXP_NEG_F32_PAIR(_d0, _d1, _e0, _e1); \
                _e0 = v_f32_sel_less_f32_b(_d0, -87.33654475f, 0.0f, _e0); \
                _e1 = v_f32_sel_less_f32_b(_d1, -87.33654475f, 0.0f, _e1); \
                _e0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(_v0, ni, 0.0f, _e0)); \
                _e1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b(_v1, ni, 0.0f, _e1)); \
                _e0 = v_f32_sel_less_u32_b(lanes, _sval0, _e0, 0.0f); \
                _e1 = v_f32_sel_less_u32_b(lanes, _sval1, _e1, 0.0f); \
                _sacc += _e0 + _e1; \
              } \
            } \
            if (!(HAVE_CHOSEN_RAW)) _craw = v_f32_reduce_nolut_max(_cacc); \
            if (!(HAVE_FULL_SUM)) _fsum = v_f32_reduce_nolut_add(_sacc); \
          } \
          float64 _safe_sum = v_f32_sel_grt_f32_b(_fsum, 0.0f, _fsum, 1.0f); \
          float64 _log_sum = v_f32_sel_grt_f32_b(_fsum, 0.0f, tpc_log_f32_safe(_safe_sum), 0.0f); \
          float64 _lse = v_f32_sel_eq_f32_b(max_vec, ni, ni, max_vec * _sinv + _log_sum); \
          float64 _clog = v_f32_sel_eq_f32_b(_craw, ni, ni, _craw * _sinv); \
          v_f32_st_tnsr_partial(out_pos, output_chosen_logit, _clog, 0, 0); \
          v_f32_st_tnsr_partial(out_pos, output_logsumexp, _lse, 0, 0); \
        } \
      } while (0)

    int64 final_out_id = argmax_vec;
    int final_have_chosen_raw = (nan_to_neg_inf != 0);
    float64 final_chosen_raw = max_vec;
    int final_have_full_sum = 0;
    float64 final_full_sum = (float64)0.0f;

    if (temp > 0.0f && eff_top_k > 1) {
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

    // -------------------------------------------------------------------------
    // Pass 2: Exact Top-K threshold + tie cutoff (zero extra gt_cnt pass!).
    // -------------------------------------------------------------------------
    const int do_topk = (eff_top_k < vocab_size);
    uint64 thresh_u = min_ord_u;
#ifdef SAMPLE_BF16
    float64 thresh_f = ni;
#endif
    int64 cutoff_tie_idx = vocab_size;

    if (do_topk) {
      uint64 lo_u = min_ord_u;
      uint64 hi_u = max_ord_u;
      int64 gt_hi_cnt = 0;

#ifdef SAMPLE_BF16
      // Pure 128-lane uint16 3-pivot (4-way, 2 bits/pass = 8 passes max).
      // Maintains: count(ord >= lo) >= eff_top_k, count(ord > hi) == gt_hi_cnt < eff_top_k.
      const int full_end2 = vocab_size & ~255;
      #pragma clang loop unroll(disable)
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

        for (int base = 0; base < full_end2; base += 256) {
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
        for (int base = full_end2; base < vocab_size; base += 128) {
          const int rem = s_i32_min(128, vocab_size - base);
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

        uint64 nlo = v_u32_sel_geq_i32_b(t3, eff_top_k, m3_32,
                       v_u32_sel_geq_i32_b(t2, eff_top_k, m2_32,
                         v_u32_sel_geq_i32_b(t1, eff_top_k, m1_32, lo_u)));
        uint64 nhi = v_u32_sel_less_i32_b(t1, eff_top_k, m1_32 - 1u,
                       v_u32_sel_less_i32_b(t2, eff_top_k, m2_32 - 1u,
                         v_u32_sel_less_i32_b(t3, eff_top_k, m3_32 - 1u, hi_u)));
        int64 ngt = v_i32_sel_less_i32_b(t1, eff_top_k, t1,
                      v_i32_sel_less_i32_b(t2, eff_top_k, t2,
                        v_i32_sel_less_i32_b(t3, eff_top_k, t3, gt_hi_cnt)));

        lo_u = v_u32_sel_eq_u32_b(span, 0u, lo_u, nlo);
        hi_u = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_max_b(nlo, nhi));
        gt_hi_cnt = v_i32_sel_eq_u32_b(span, 0u, gt_hi_cnt, ngt);
      }

      thresh_u = lo_u;
      thresh_f = ord_u16_to_f32(thresh_u);
      int64 tie_quota = (int64)eff_top_k - gt_hi_cnt;

      // Pass 2b (BF16): 16-chunk (2048-token) block-buffered tie cutoff.
      ushort128 th16 = bcast_u32_to_u16(thresh_u);
      int64 running_ties = 0;
      int64 blk_found = 0;
      int64 win_blk_base = 0;
      int64 win_blk_prev = 0;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 16; ++c) win_eq_blk[c] = (unsigned short)0;

      #pragma clang loop unroll(disable)
      for (int blk = 0; blk < vocab_size; blk += 2048) {
        ushort128 eq_acc = (unsigned short)0;
        const int blk_end = s_i32_min(vocab_size, blk + 2048);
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
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 16; ++j) {
          win_eq_blk[j] = v_u16_sel_eq_u16_b(hit16, (unsigned short)1,
                                             cur_eq_blk[j], win_eq_blk[j]);
        }
        running_ties = next_ties;
      }

      // Narrow within the winning 16 chunks (32 x 64-lane vectors) + 6-step lane search.
      int64 sub_run = win_blk_prev;
      int64 tie_found = 0;
      int64 tie_base = 0;
      int64 tie_prev = 0;
      int64 tie_vec = 0;
      #pragma clang loop unroll(disable)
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
      #pragma clang loop unroll(disable)
      for (int b = 0; b < 6; ++b) {
        int64 mid = (l0 + l1) >> 1;
        int64 pref = v_i32_reduce_nolut_add(v_i32_sel_leq_i32_b((int64)lanes, mid, tie_vec, 0));
        int64 cum = tie_prev + pref;
        l1 = v_i32_sel_geq_i32_b(cum, tie_quota, mid, l1);
        l0 = v_i32_sel_less_i32_b(cum, tie_quota, mid + 1, l0);
      }
      cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, vocab_size);
#else
      // FP32: 11-pass 7-pivot (8-way, 3 bits/pass) overflow-safe search over uint32 ord.
      #pragma clang loop unroll(disable)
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
          LOAD_PAIR_TAIL(base, row, vocab_size, ni, v0, v1);
          unsigned int val0, val1;
          SANITIZE_TAIL(base, vocab_size, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);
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

        uint64 nlo = lo_u, nhi = hi_u;
        int64 ngt = gt_hi_cnt;
        #define UPD_TOPK_PIVOT(TK, MK) \
          do { \
            int64 _ge = v_i32_sel_geq_i32_b((TK), eff_top_k, 1, 0); \
            nlo = v_u32_sel_eq_i32_b(_ge, 1, (MK), nlo); \
            nhi = v_u32_sel_eq_i32_b(_ge, 0, (MK) - 1u, nhi); \
            ngt = v_i32_sel_eq_i32_b(_ge, 0, (TK), ngt); \
          } while (0)
        // Walk from highest to lowest for nhi/ngt, lowest to highest for nlo:
        // Wait: walk 7 down to 1 cleanly:
        int64 ge7 = v_i32_sel_geq_i32_b(t7, eff_top_k, 1, 0);
        int64 ge6 = v_i32_sel_geq_i32_b(t6, eff_top_k, 1, 0);
        int64 ge5 = v_i32_sel_geq_i32_b(t5, eff_top_k, 1, 0);
        int64 ge4 = v_i32_sel_geq_i32_b(t4, eff_top_k, 1, 0);
        int64 ge3 = v_i32_sel_geq_i32_b(t3, eff_top_k, 1, 0);
        int64 ge2 = v_i32_sel_geq_i32_b(t2, eff_top_k, 1, 0);
        int64 ge1 = v_i32_sel_geq_i32_b(t1, eff_top_k, 1, 0);
        #undef UPD_TOPK_PIVOT

        nlo = v_u32_sel_eq_i32_b(ge7, 1, m7,
                v_u32_sel_eq_i32_b(ge6, 1, m6,
                  v_u32_sel_eq_i32_b(ge5, 1, m5,
                    v_u32_sel_eq_i32_b(ge4, 1, m4,
                      v_u32_sel_eq_i32_b(ge3, 1, m3,
                        v_u32_sel_eq_i32_b(ge2, 1, m2,
                          v_u32_sel_eq_i32_b(ge1, 1, m1, lo_u)))))));
        nhi = v_u32_sel_eq_i32_b(ge1, 0, m1 - 1u,
                v_u32_sel_eq_i32_b(ge2, 0, m2 - 1u,
                  v_u32_sel_eq_i32_b(ge3, 0, m3 - 1u,
                    v_u32_sel_eq_i32_b(ge4, 0, m4 - 1u,
                      v_u32_sel_eq_i32_b(ge5, 0, m5 - 1u,
                        v_u32_sel_eq_i32_b(ge6, 0, m6 - 1u,
                          v_u32_sel_eq_i32_b(ge7, 0, m7 - 1u, hi_u)))))));
        ngt = v_i32_sel_eq_i32_b(ge1, 0, t1,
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
      int64 tie_quota = (int64)eff_top_k - gt_hi_cnt;

      // Pass 2b (FP32): 8-chunk (1024-token) block-buffered tie cutoff.
      int64 running_ties = 0;
      int64 blk_found = 0;
      int64 win_blk_base = 0;
      int64 win_blk_prev = 0;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 16; ++j) win_eq_blk[j] = 0;

      #pragma clang loop unroll(disable)
      for (int blk = 0; blk < vocab_size; blk += 1024) {
        int64 eq_acc = 0;
        const int blk_end = s_i32_min(vocab_size, blk + 1024);
        int j = 0;
        for (int base = blk; base < blk_end; base += 128, j += 2) {
          float64 v0, v1;
          unsigned int val0 = 64u, val1 = 64u;
          if (base + 128 <= blk_end) {
            LOAD_PAIR_FULL(base, row, v0, v1);
            SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
          } else {
            LOAD_PAIR_TAIL(base, row, vocab_size, ni, v0, v1);
            SANITIZE_TAIL(base, vocab_size, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1);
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
        #pragma clang loop unroll(disable)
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
      #pragma clang loop unroll(disable)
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
      #pragma clang loop unroll(disable)
      for (int b = 0; b < 6; ++b) {
        int64 mid = (l0 + l1) >> 1;
        int64 pref = v_i32_reduce_nolut_add(v_i32_sel_leq_i32_b((int64)lanes, mid, tie_vec, 0));
        int64 cum = tie_prev + pref;
        l1 = v_i32_sel_geq_i32_b(cum, tie_quota, mid, l1);
        l0 = v_i32_sel_less_i32_b(cum, tie_quota, mid + 1, l0);
      }
      cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, vocab_size);
#endif
    }

    const float inv_temp = 1.0f / temp;
    const int do_minp = (min_p > 0.0f);

    // Helper: compute unnormalized weights (W0, W1) for 128 elements at BASE,
    // also exposing sanitized floats (V0, V1) for BF16 Top-P comparisons.
    #define COMPUTE_WEIGHTS_FULL(BASE, V0, V1, W0, W1) \
      do { \
        LOAD_PAIR_FULL((BASE), row, (V0), (V1)); \
        SANITIZE_FULL(nan_to_neg_inf, ni, (V0), (V1)); \
        float64 _d0 = ((V0) - max_vec) * inv_temp; \
        float64 _d1 = ((V1) - max_vec) * inv_temp; \
        float64 _w0, _w1; \
        TPC_EXP_NEG_F32_PAIR(_d0, _d1, _w0, _w1); \
        _w0 = v_f32_sel_less_f32_b(_d0, -87.33654475f, 0.0f, _w0); \
        _w1 = v_f32_sel_less_f32_b(_d1, -87.33654475f, 0.0f, _w1); \
        _w0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V0), ni, 0.0f, _w0)); \
        _w1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V1), ni, 0.0f, _w1)); \
        if (do_topk) { \
          int64 _i0 = (int64)lanes + (BASE); \
          int64 _i1 = (int64)lanes + ((BASE) + 64); \
          int64 _keep0, _keep1; \
          APPLY_TOPK_MASK((V0), (V1), _i0, _i1, _keep0, _keep1); \
          _w0 = v_f32_sel_eq_i32_b(_keep0, 1, _w0, 0.0f); \
          _w1 = v_f32_sel_eq_i32_b(_keep1, 1, _w1, 0.0f); \
        } \
        if (do_minp) { \
          _w0 = v_f32_sel_geq_f32_b(_w0, min_p, _w0, 0.0f); \
          _w1 = v_f32_sel_geq_f32_b(_w1, min_p, _w1, 0.0f); \
        } \
        (W0) = _w0; \
        (W1) = _w1; \
      } while (0)

    #define COMPUTE_WEIGHTS_TAIL(BASE, V0, V1, W0, W1, VAL0, VAL1) \
      do { \
        LOAD_PAIR_TAIL((BASE), row, vocab_size, ni, (V0), (V1)); \
        SANITIZE_TAIL((BASE), vocab_size, nan_to_neg_inf, ni, lanes, (V0), (V1), (VAL0), (VAL1)); \
        float64 _d0 = ((V0) - max_vec) * inv_temp; \
        float64 _d1 = ((V1) - max_vec) * inv_temp; \
        float64 _w0, _w1; \
        TPC_EXP_NEG_F32_PAIR(_d0, _d1, _w0, _w1); \
        _w0 = v_f32_sel_less_f32_b(_d0, -87.33654475f, 0.0f, _w0); \
        _w1 = v_f32_sel_less_f32_b(_d1, -87.33654475f, 0.0f, _w1); \
        _w0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V0), ni, 0.0f, _w0)); \
        _w1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V1), ni, 0.0f, _w1)); \
        _w0 = v_f32_sel_less_u32_b(lanes, (VAL0), _w0, 0.0f); \
        _w1 = v_f32_sel_less_u32_b(lanes, (VAL1), _w1, 0.0f); \
        if (do_topk) { \
          int64 _i0 = (int64)lanes + (BASE); \
          int64 _i1 = (int64)lanes + ((BASE) + 64); \
          int64 _keep0, _keep1; \
          APPLY_TOPK_MASK((V0), (V1), _i0, _i1, _keep0, _keep1); \
          _w0 = v_f32_sel_eq_i32_b(_keep0, 1, _w0, 0.0f); \
          _w1 = v_f32_sel_eq_i32_b(_keep1, 1, _w1, 0.0f); \
        } \
        if (do_minp) { \
          _w0 = v_f32_sel_geq_f32_b(_w0, min_p, _w0, 0.0f); \
          _w1 = v_f32_sel_geq_f32_b(_w1, min_p, _w1, 0.0f); \
        } \
        (W0) = _w0; \
        (W1) = _w1; \
      } while (0)

#ifdef SAMPLE_BF16
    #define APPLY_TOPK_MASK(V0, V1, I0, I1, K0, K1) \
      do { \
        (K0) = v_i32_sel_grt_f32_b((V0), thresh_f, 1, \
                  v_i32_sel_eq_f32_b((V0), thresh_f, v_i32_sel_leq_i32_b((I0), cutoff_tie_idx, 1, 0), 0)); \
        (K1) = v_i32_sel_grt_f32_b((V1), thresh_f, 1, \
                  v_i32_sel_eq_f32_b((V1), thresh_f, v_i32_sel_leq_i32_b((I1), cutoff_tie_idx, 1, 0), 0)); \
      } while (0)
#else
    #define APPLY_TOPK_MASK(V0, V1, I0, I1, K0, K1) \
      do { \
        uint64 _o0 = float_to_ord_u32((V0)); \
        uint64 _o1 = float_to_ord_u32((V1)); \
        (K0) = v_i32_sel_grt_u32_b(_o0, thresh_u, 1, \
                  v_i32_sel_eq_u32_b(_o0, thresh_u, v_i32_sel_leq_i32_b((I0), cutoff_tie_idx, 1, 0), 0)); \
        (K1) = v_i32_sel_grt_u32_b(_o1, thresh_u, 1, \
                  v_i32_sel_eq_u32_b(_o1, thresh_u, v_i32_sel_leq_i32_b((I1), cutoff_tie_idx, 1, 0), 0)); \
      } while (0)
#endif

    // -------------------------------------------------------------------------
    // Pass 3 + Pass 4: Total weight + 7-pivot (8-way) Top-P search!
    //   - top_p >= 1.0: 1 pass total.
    //   - top_p <= 0.0: 1 pass total (keeps only w >= 1.0f / v == max_vec).
    //   - 0 < top_p < 1.0:
    //       BF16: 6 passes total in ord_u16 space (Step 0 fused with total_w,
    //             maintains kept_w so 0 extra kept_w pass! Down from 26 -> 6).
    //       FP32: 8 passes total in [0, 1] (Step 0 fused with total_w,
    //             maintains kept_w so 0 extra kept_w pass! Down from 26 -> 8).
    // -------------------------------------------------------------------------
    float64 kept_w = 0.0f;
    float64 pass3_total_w = 0.0f;
    int pass3_has_total_w = 0;
#ifdef SAMPLE_BF16
    float64 tau_f = ni;
    const int filter_by_tau = (top_p < 1.0f);
#else
    float64 tau_p = 0.0f;
#endif

    if (top_p >= 1.0f) {
      float64 sum_acc = 0.0f;
      for (int base = 0; base < full_end; base += 128) {
        float64 v0, v1, w0, w1;
        COMPUTE_WEIGHTS_FULL(base, v0, v1, w0, w1);
        sum_acc += w0 + w1;
      }
      if (has_tail) {
        float64 v0, v1, w0, w1;
        unsigned int val0, val1;
        COMPUTE_WEIGHTS_TAIL(full_end, v0, v1, w0, w1, val0, val1);
        sum_acc += w0 + w1;
      }
      kept_w = v_f32_reduce_nolut_add(sum_acc);
      pass3_total_w = kept_w;
      pass3_has_total_w = 1;
    } else if (top_p <= 0.0f) {
#ifdef SAMPLE_BF16
      tau_f = max_vec;
#else
      tau_p = 1.0f;
#endif
      float64 k_acc = 0.0f;
      for (int base = 0; base < full_end; base += 128) {
        float64 v0, v1, w0, w1;
        COMPUTE_WEIGHTS_FULL(base, v0, v1, w0, w1);
#ifdef SAMPLE_BF16
        k_acc += v_f32_sel_geq_f32_b(v0, tau_f, w0, 0.0f)
               + v_f32_sel_geq_f32_b(v1, tau_f, w1, 0.0f);
#else
        k_acc += v_f32_sel_geq_f32_b(w0, 1.0f, w0, 0.0f)
               + v_f32_sel_geq_f32_b(w1, 1.0f, w1, 0.0f);
#endif
      }
      if (has_tail) {
        float64 v0, v1, w0, w1;
        unsigned int val0, val1;
        COMPUTE_WEIGHTS_TAIL(full_end, v0, v1, w0, w1, val0, val1);
#ifdef SAMPLE_BF16
        k_acc += v_f32_sel_geq_f32_b(v0, tau_f, w0, 0.0f)
               + v_f32_sel_geq_f32_b(v1, tau_f, w1, 0.0f);
#else
        k_acc += v_f32_sel_geq_f32_b(w0, 1.0f, w0, 0.0f)
               + v_f32_sel_geq_f32_b(w1, 1.0f, w1, 0.0f);
#endif
      }
      kept_w = v_f32_reduce_nolut_add(k_acc);
    } else {
      // 0.0f < top_p < 1.0f
#ifdef SAMPLE_BF16
      uint64 lo_p = do_topk ? thresh_u : min_ord_u;
      uint64 hi_p = max_ord_u;
      float64 target_mass = 0.0f;

      #pragma clang loop unroll(disable)
      for (int step = 0; step < 6; ++step) {
        uint64 span = hi_p - lo_p;
        uint64 q = (span + 7u) >> 3;
        uint64 m1 = v_u32_min_b(hi_p, lo_p + q);
        uint64 m2 = v_u32_min_b(hi_p, lo_p + (q << 1));
        uint64 m3 = v_u32_min_b(hi_p, lo_p + q * 3u);
        uint64 m4 = v_u32_min_b(hi_p, lo_p + (q << 2));
        uint64 m5 = v_u32_min_b(hi_p, lo_p + q * 5u);
        uint64 m6 = v_u32_min_b(hi_p, lo_p + q * 6u);
        uint64 m7 = v_u32_min_b(hi_p, lo_p + q * 7u);

        float64 p1 = ord_u16_to_f32(m1);
        float64 p2 = ord_u16_to_f32(m2);
        float64 p3 = ord_u16_to_f32(m3);
        float64 p4 = ord_u16_to_f32(m4);
        float64 p5 = ord_u16_to_f32(m5);
        float64 p6 = ord_u16_to_f32(m6);
        float64 p7 = ord_u16_to_f32(m7);

        float64 s0 = 0.0f;
        float64 a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1, w0, w1;
          COMPUTE_WEIGHTS_FULL(base, v0, v1, w0, w1);
          if (step == 0) s0 += w0 + w1;
          a1 += v_f32_sel_geq_f32_b(v0, p1, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p1, w1, 0.0f);
          a2 += v_f32_sel_geq_f32_b(v0, p2, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p2, w1, 0.0f);
          a3 += v_f32_sel_geq_f32_b(v0, p3, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p3, w1, 0.0f);
          a4 += v_f32_sel_geq_f32_b(v0, p4, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p4, w1, 0.0f);
          a5 += v_f32_sel_geq_f32_b(v0, p5, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p5, w1, 0.0f);
          a6 += v_f32_sel_geq_f32_b(v0, p6, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p6, w1, 0.0f);
          a7 += v_f32_sel_geq_f32_b(v0, p7, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p7, w1, 0.0f);
        }
        if (has_tail) {
          float64 v0, v1, w0, w1;
          unsigned int val0, val1;
          COMPUTE_WEIGHTS_TAIL(full_end, v0, v1, w0, w1, val0, val1);
          if (step == 0) s0 += w0 + w1;
          a1 += v_f32_sel_geq_f32_b(v0, p1, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p1, w1, 0.0f);
          a2 += v_f32_sel_geq_f32_b(v0, p2, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p2, w1, 0.0f);
          a3 += v_f32_sel_geq_f32_b(v0, p3, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p3, w1, 0.0f);
          a4 += v_f32_sel_geq_f32_b(v0, p4, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p4, w1, 0.0f);
          a5 += v_f32_sel_geq_f32_b(v0, p5, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p5, w1, 0.0f);
          a6 += v_f32_sel_geq_f32_b(v0, p6, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p6, w1, 0.0f);
          a7 += v_f32_sel_geq_f32_b(v0, p7, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, p7, w1, 0.0f);
        }

        if (step == 0) {
          float64 total_w = v_f32_reduce_nolut_add(s0);
          target_mass = total_w * top_p;
          kept_w = total_w;
          pass3_total_w = total_w;
          pass3_has_total_w = 1;
        }

        float64 r1 = v_f32_reduce_nolut_add(a1);
        float64 r2 = v_f32_reduce_nolut_add(a2);
        float64 r3 = v_f32_reduce_nolut_add(a3);
        float64 r4 = v_f32_reduce_nolut_add(a4);
        float64 r5 = v_f32_reduce_nolut_add(a5);
        float64 r6 = v_f32_reduce_nolut_add(a6);
        float64 r7 = v_f32_reduce_nolut_add(a7);

        int64 g7 = v_i32_sel_geq_f32_b(r7, target_mass, 1, 0);
        int64 g6 = v_i32_sel_geq_f32_b(r6, target_mass, 1, 0);
        int64 g5 = v_i32_sel_geq_f32_b(r5, target_mass, 1, 0);
        int64 g4 = v_i32_sel_geq_f32_b(r4, target_mass, 1, 0);
        int64 g3 = v_i32_sel_geq_f32_b(r3, target_mass, 1, 0);
        int64 g2 = v_i32_sel_geq_f32_b(r2, target_mass, 1, 0);
        int64 g1 = v_i32_sel_geq_f32_b(r1, target_mass, 1, 0);

        uint64 nlo = v_u32_sel_eq_i32_b(g7, 1, m7,
                       v_u32_sel_eq_i32_b(g6, 1, m6,
                         v_u32_sel_eq_i32_b(g5, 1, m5,
                           v_u32_sel_eq_i32_b(g4, 1, m4,
                             v_u32_sel_eq_i32_b(g3, 1, m3,
                               v_u32_sel_eq_i32_b(g2, 1, m2,
                                 v_u32_sel_eq_i32_b(g1, 1, m1, lo_p)))))));
        float64 nkw = v_f32_sel_eq_i32_b(g7, 1, r7,
                        v_f32_sel_eq_i32_b(g6, 1, r6,
                          v_f32_sel_eq_i32_b(g5, 1, r5,
                            v_f32_sel_eq_i32_b(g4, 1, r4,
                              v_f32_sel_eq_i32_b(g3, 1, r3,
                                v_f32_sel_eq_i32_b(g2, 1, r2,
                                  v_f32_sel_eq_i32_b(g1, 1, r1, kept_w)))))));
        uint64 nhi = v_u32_sel_eq_i32_b(g1, 0, m1 - 1u,
                       v_u32_sel_eq_i32_b(g2, 0, m2 - 1u,
                         v_u32_sel_eq_i32_b(g3, 0, m3 - 1u,
                           v_u32_sel_eq_i32_b(g4, 0, m4 - 1u,
                             v_u32_sel_eq_i32_b(g5, 0, m5 - 1u,
                               v_u32_sel_eq_i32_b(g6, 0, m6 - 1u,
                                 v_u32_sel_eq_i32_b(g7, 0, m7 - 1u, hi_p)))))));

        lo_p = v_u32_sel_eq_u32_b(span, 0u, lo_p, nlo);
        hi_p = v_u32_sel_eq_u32_b(span, 0u, hi_p, v_u32_max_b(nlo, nhi));
        kept_w = v_f32_sel_eq_u32_b(span, 0u, kept_w, nkw);
      }
      tau_f = ord_u16_to_f32(lo_p);
#else
      // FP32: 8-pass 7-pivot (8-way, 3 bits/pass = 24 bits) in [0.0f, 1.0f].
      float64 lo_p = 0.0f, hi_p = 1.0f;
      float64 target_mass = 0.0f;

      #pragma clang loop unroll(disable)
      for (int step = 0; step < 8; ++step) {
        float64 d = (hi_p - lo_p) * 0.125f;
        float64 p1 = lo_p + d;
        float64 p2 = lo_p + d * 2.0f;
        float64 p3 = lo_p + d * 3.0f;
        float64 p4 = lo_p + d * 4.0f;
        float64 p5 = lo_p + d * 5.0f;
        float64 p6 = lo_p + d * 6.0f;
        float64 p7 = lo_p + d * 7.0f;

        float64 s0 = 0.0f;
        float64 a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1, w0, w1;
          COMPUTE_WEIGHTS_FULL(base, v0, v1, w0, w1);
          if (step == 0) s0 += w0 + w1;
          a1 += v_f32_sel_geq_f32_b(w0, p1, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p1, w1, 0.0f);
          a2 += v_f32_sel_geq_f32_b(w0, p2, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p2, w1, 0.0f);
          a3 += v_f32_sel_geq_f32_b(w0, p3, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p3, w1, 0.0f);
          a4 += v_f32_sel_geq_f32_b(w0, p4, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p4, w1, 0.0f);
          a5 += v_f32_sel_geq_f32_b(w0, p5, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p5, w1, 0.0f);
          a6 += v_f32_sel_geq_f32_b(w0, p6, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p6, w1, 0.0f);
          a7 += v_f32_sel_geq_f32_b(w0, p7, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p7, w1, 0.0f);
        }
        if (has_tail) {
          float64 v0, v1, w0, w1;
          unsigned int val0, val1;
          COMPUTE_WEIGHTS_TAIL(full_end, v0, v1, w0, w1, val0, val1);
          if (step == 0) s0 += w0 + w1;
          a1 += v_f32_sel_geq_f32_b(w0, p1, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p1, w1, 0.0f);
          a2 += v_f32_sel_geq_f32_b(w0, p2, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p2, w1, 0.0f);
          a3 += v_f32_sel_geq_f32_b(w0, p3, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p3, w1, 0.0f);
          a4 += v_f32_sel_geq_f32_b(w0, p4, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p4, w1, 0.0f);
          a5 += v_f32_sel_geq_f32_b(w0, p5, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p5, w1, 0.0f);
          a6 += v_f32_sel_geq_f32_b(w0, p6, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p6, w1, 0.0f);
          a7 += v_f32_sel_geq_f32_b(w0, p7, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, p7, w1, 0.0f);
        }

        if (step == 0) {
          float64 total_w = v_f32_reduce_nolut_add(s0);
          target_mass = total_w * top_p;
          kept_w = total_w;
          pass3_total_w = total_w;
          pass3_has_total_w = 1;
        }

        float64 r1 = v_f32_reduce_nolut_add(a1);
        float64 r2 = v_f32_reduce_nolut_add(a2);
        float64 r3 = v_f32_reduce_nolut_add(a3);
        float64 r4 = v_f32_reduce_nolut_add(a4);
        float64 r5 = v_f32_reduce_nolut_add(a5);
        float64 r6 = v_f32_reduce_nolut_add(a6);
        float64 r7 = v_f32_reduce_nolut_add(a7);

        int64 g7 = v_i32_sel_geq_f32_b(r7, target_mass, 1, 0);
        int64 g6 = v_i32_sel_geq_f32_b(r6, target_mass, 1, 0);
        int64 g5 = v_i32_sel_geq_f32_b(r5, target_mass, 1, 0);
        int64 g4 = v_i32_sel_geq_f32_b(r4, target_mass, 1, 0);
        int64 g3 = v_i32_sel_geq_f32_b(r3, target_mass, 1, 0);
        int64 g2 = v_i32_sel_geq_f32_b(r2, target_mass, 1, 0);
        int64 g1 = v_i32_sel_geq_f32_b(r1, target_mass, 1, 0);

        float64 nlo = v_f32_sel_eq_i32_b(g7, 1, p7,
                        v_f32_sel_eq_i32_b(g6, 1, p6,
                          v_f32_sel_eq_i32_b(g5, 1, p5,
                            v_f32_sel_eq_i32_b(g4, 1, p4,
                              v_f32_sel_eq_i32_b(g3, 1, p3,
                                v_f32_sel_eq_i32_b(g2, 1, p2,
                                  v_f32_sel_eq_i32_b(g1, 1, p1, lo_p)))))));
        float64 nkw = v_f32_sel_eq_i32_b(g7, 1, r7,
                        v_f32_sel_eq_i32_b(g6, 1, r6,
                          v_f32_sel_eq_i32_b(g5, 1, r5,
                            v_f32_sel_eq_i32_b(g4, 1, r4,
                              v_f32_sel_eq_i32_b(g3, 1, r3,
                                v_f32_sel_eq_i32_b(g2, 1, r2,
                                  v_f32_sel_eq_i32_b(g1, 1, r1, kept_w)))))));
        float64 nhi = v_f32_sel_eq_i32_b(g1, 0, p1,
                        v_f32_sel_eq_i32_b(g2, 0, p2,
                          v_f32_sel_eq_i32_b(g3, 0, p3,
                            v_f32_sel_eq_i32_b(g4, 0, p4,
                              v_f32_sel_eq_i32_b(g5, 0, p5,
                                v_f32_sel_eq_i32_b(g6, 0, p6,
                                  v_f32_sel_eq_i32_b(g7, 0, p7, hi_p)))))));

        lo_p = nlo;
        hi_p = nhi;
        kept_w = nkw;
      }
      tau_p = lo_p;
#endif
    }

    // -------------------------------------------------------------------------
    // Pass 5: Deterministic Philox-4x32-10 CDF scan (8-chunk = 1024-token block
    // buffering eliminates ~7,500 cross-lane reductions for V=248,320).
    // -------------------------------------------------------------------------
    const float u = philox_uniform_f32(0u, seed0, seed1);
    float64 target_u = kept_w * u;
    float64 running_sum = 0.0f;
    int64 blk_found = 0;
    int64 win_blk_base = 0;
    float64 win_blk_prev = 0.0f;
    int64 last_nz_vec = -1;
    float64 last_nz_v = ni;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 16; ++k) {
      win_w_blk[k] = 0.0f;
      win_v_blk[k] = ni;
    }

    #pragma clang loop unroll(disable)
    for (int blk = 0; blk < vocab_size; blk += 1024) {
      float64 blk_sum = 0.0f;
      const int blk_end = s_i32_min(vocab_size, blk + 1024);
      int j = 0;
      for (int base = blk; base < blk_end; base += 128, j += 2) {
        float64 v0, v1, w0, w1;
        if (base + 128 <= blk_end) {
          COMPUTE_WEIGHTS_FULL(base, v0, v1, w0, w1);
        } else {
          unsigned int val0, val1;
          COMPUTE_WEIGHTS_TAIL(base, v0, v1, w0, w1, val0, val1);
        }
#ifdef SAMPLE_BF16
        if (filter_by_tau) {
          w0 = v_f32_sel_geq_f32_b(v0, tau_f, w0, 0.0f);
          w1 = v_f32_sel_geq_f32_b(v1, tau_f, w1, 0.0f);
        }
#else
        w0 = v_f32_sel_geq_f32_b(w0, tau_p, w0, 0.0f);
        w1 = v_f32_sel_geq_f32_b(w1, tau_p, w1, 0.0f);
#endif
        int64 nz0 = v_i32_sel_grt_f32_b(w0, 0.0f, (int64)lanes + base, -1);
        last_nz_v = v_f32_sel_grt_i32_b(nz0, last_nz_vec, v0, last_nz_v);
        last_nz_vec = v_i32_max_b(last_nz_vec, nz0);
        int64 nz1 = v_i32_sel_grt_f32_b(w1, 0.0f, (int64)lanes + (base + 64), -1);
        last_nz_v = v_f32_sel_grt_i32_b(nz1, last_nz_vec, v1, last_nz_v);
        last_nz_vec = v_i32_max_b(last_nz_vec, nz1);
        cur_w_blk[j] = w0;
        cur_w_blk[j + 1] = w1;
        if (stats_mode != 0) {
          cur_v_blk[j] = v0;
          cur_v_blk[j + 1] = v1;
        }
        blk_sum += w0 + w1;
      }
      for (; j < 16; ++j) {
        cur_w_blk[j] = 0.0f;
        if (stats_mode != 0) cur_v_blk[j] = ni;
      }

      float64 next_sum = running_sum + v_f32_reduce_nolut_add(blk_sum);
      int64 hit = v_i32_sel_eq_i32_b(blk_found, 0,
                                     v_i32_sel_grt_f32_b(next_sum, target_u, 1, 0), 0);
      win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
      win_blk_prev = v_f32_sel_eq_i32_b(hit, 1, running_sum, win_blk_prev);
      blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
      #pragma clang loop unroll(disable)
      for (int k = 0; k < 16; ++k) {
        win_w_blk[k] = v_f32_sel_eq_i32_b(hit, 1, cur_w_blk[k], win_w_blk[k]);
        if (stats_mode != 0) {
          win_v_blk[k] = v_f32_sel_eq_i32_b(hit, 1, cur_v_blk[k], win_v_blk[k]);
        }
      }
      running_sum = next_sum;
    }

    // Narrow within the winning 1024-token block (16 x 64-lane vectors) + 6-step lane search.
    float64 sub_sum = win_blk_prev;
    int64 found = 0;
    int64 win_base = 0;
    float64 win_prev = 0.0f;
    float64 win_w = 0.0f;
    float64 win_v = ni;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 16; ++k) {
      float64 wk = win_w_blk[k];
      float64 nextk = sub_sum + v_f32_reduce_nolut_add(wk);
      int64 hk = v_i32_sel_eq_i32_b(found, 0,
                                    v_i32_sel_grt_f32_b(nextk, target_u, 1, 0), 0);
      win_base = v_i32_sel_eq_i32_b(hk, 1, win_blk_base + (k * 64), win_base);
      win_prev = v_f32_sel_eq_i32_b(hk, 1, sub_sum, win_prev);
      win_w = v_f32_sel_eq_i32_b(hk, 1, wk, win_w);
      if (stats_mode != 0) {
        win_v = v_f32_sel_eq_i32_b(hk, 1, win_v_blk[k], win_v);
      }
      found = v_i32_sel_eq_i32_b(hk, 1, 1, found);
      sub_sum = nextk;
    }

    int64 l0 = 0, l1 = 63;
    #pragma clang loop unroll(disable)
    for (int b = 0; b < 6; ++b) {
      int64 mid = (l0 + l1) >> 1;
      float64 pref = v_f32_reduce_nolut_add(v_f32_sel_leq_i32_b((int64)lanes, mid, win_w, 0.0f));
      float64 cum = win_prev + pref;
      l1 = v_i32_sel_grt_f32_b(cum, target_u, mid, l1);
      l0 = v_i32_sel_leq_f32_b(cum, target_u, mid + 1, l0);
    }

    int64 last_nz = v_i32_reduce_nolut_max(last_nz_vec);
    int64 fallback_id = v_i32_sel_geq_i32_b(last_nz, 0, last_nz, argmax_vec);
    final_out_id = v_i32_sel_eq_i32_b(found, 1, win_base + l0, fallback_id);
    if (stats_mode != 0) {
      float64 found_v = v_f32_reduce_nolut_max(v_f32_sel_eq_i32_b((int64)lanes, l0, win_v, ni));
      float64 fb_nz_v = v_f32_reduce_nolut_max(
          v_f32_sel_eq_i32_b(last_nz_vec, last_nz, last_nz_v, ni));
      float64 fb_v = v_f32_sel_geq_i32_b(last_nz, 0, fb_nz_v, max_vec);
      final_chosen_raw = v_f32_sel_eq_i32_b(found, 1, found_v, fb_v);
      final_have_chosen_raw = 1;
      final_have_full_sum =
          (stats_mode == 1) && (!do_topk) && (!do_minp) && pass3_has_total_w;
      final_full_sum = pass3_total_w;
    }
    }  // end (temp > 0.0f && eff_top_k > 1)

    v_i32_st_tnsr_partial(out_pos, output_ids, final_out_id, 0, 0);
    EMIT_SCALAR_STATS(final_out_id, final_have_chosen_raw, final_chosen_raw,
                      final_have_full_sum, final_full_sum);

    #undef EMIT_SCALAR_STATS
    #undef APPLY_TOPK_MASK
    #undef COMPUTE_WEIGHTS_FULL
    #undef COMPUTE_WEIGHTS_TAIL
  }
}
