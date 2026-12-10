// SPDX-License-Identifier: Apache-2.0
// SRAM-native online softmax tile kernel for Gaudi2 48 MiB SRAM FlashAttention:
//   scores   : [tile_k, total_rows] (FP32, flat [cur_q * cur_q_heads] from MME Q @ K^T)
//   probs    : [tile_k, total_rows] (BF16, written to SRAM for MME P @ V)
//   tile_max : [1, total_rows]      (FP32, per-row max in natural-log scale; -inf if masked)
//   tile_sum : [1, total_rows]      (FP32, per-row sum of unnormalized exp)
//   SRFs     : scale (f32), softcap (f32, <=0 disables), q_start (i32),
//              k_start (i32), valid_keys (i32), causal (i32, 1=causal mask),
//              window_size (i32, <=0 disables sliding window), tile_q (i32)
// Compile-time variants:
//   - default            : fast base-2 EXP2_NEG_QUAD (0 VLM spills, 0 SFU LUTs)
//   - -DSOFTMAX_SOFTCAP  : tanh softcap variant (0 SFU LUTs)
// Index space: {ceil(total_rows / 64)} — 256B cacheline-aligned across all 24 TPC cores!
#include "tpc_math_safe.h"

#ifndef SOFTMAX_SOFTCAP

// Single-source 2-row EXP2_NEG_QUAD Pass-2 body (called twice per 4-row group so VRF
// pressure stays <= 32 regs with 0 VLM spills). MASKED is a compile-time 0/1 constant.
#define SOFTMAX_PASS2_PAIR(r_base, c_lo_, c_hi_, sr_a, sr_b, hi_a, hi_b, lo_a, lo_b, sa, sb, MASKED) \
  do {                                                                                                \
    const float64 _nrm_a = -((sr_a) * scale_l2);                                                      \
    const float64 _nrm_b = -((sr_b) * scale_l2);                                                      \
    for (int _c = (c_lo_); _c < (c_hi_); _c += 128) {                                                 \
      float64 _aa = v_f32_ld_tnsr_b((int5){_c,      (r_base) + 0, 0, 0, 0}, scores);                  \
      float64 _ab = v_f32_ld_tnsr_b((int5){_c + 64, (r_base) + 0, 0, 0, 0}, scores);                  \
      float64 _ba = v_f32_ld_tnsr_b((int5){_c,      (r_base) + 1, 0, 0, 0}, scores);                  \
      float64 _bb = v_f32_ld_tnsr_b((int5){_c + 64, (r_base) + 1, 0, 0, 0}, scores);                  \
      float64 _ea0, _ea1, _eb0, _eb1;                                                                 \
      TPC_EXP2_NEG_F32_QUAD(v_f32_mac_b(_aa, scale_l2, _nrm_a, 0),                                    \
                            v_f32_mac_b(_ab, scale_l2, _nrm_a, 0),                                    \
                            v_f32_mac_b(_ba, scale_l2, _nrm_b, 0),                                    \
                            v_f32_mac_b(_bb, scale_l2, _nrm_b, 0),                                    \
                            _ea0, _ea1, _eb0, _eb1);                                                  \
      if (MASKED) {                                                                                   \
        const int64 _ca = lanes + _c;                                                                 \
        const int64 _cb = lanes + (_c + 64);                                                          \
        _ea0 = v_f32_sel_geq_i32_b(_ca, (lo_a), v_f32_sel_less_i32_b(_ca, (hi_a), _ea0, 0.0f), 0.0f); \
        _ea1 = v_f32_sel_geq_i32_b(_cb, (lo_a), v_f32_sel_less_i32_b(_cb, (hi_a), _ea1, 0.0f), 0.0f); \
        _eb0 = v_f32_sel_geq_i32_b(_ca, (lo_b), v_f32_sel_less_i32_b(_ca, (hi_b), _eb0, 0.0f), 0.0f); \
        _eb1 = v_f32_sel_geq_i32_b(_cb, (lo_b), v_f32_sel_less_i32_b(_cb, (hi_b), _eb1, 0.0f), 0.0f); \
      }                                                                                               \
      (sa) += _ea0 + _ea1;                                                                            \
      (sb) += _eb0 + _eb1;                                                                            \
      v_bf16_st_tnsr((int5){_c, (r_base) + 0, 0, 0, 0}, probs,                                        \
                     convert_float128_to_bfloat128((float128){_ea0, _ea1}, SW_LINEAR | SW_RHNE));     \
      v_bf16_st_tnsr((int5){_c, (r_base) + 1, 0, 0, 0}, probs,                                        \
                     convert_float128_to_bfloat128((float128){_eb0, _eb1}, SW_LINEAR | SW_RHNE));     \
    }                                                                                                 \
  } while (0)

#define SOFTMAX_4ROW_BODY(r_, c_lo_, c_hi_, hi0_, hi1_, hi2_, hi3_, lo0_, lo1_, lo2_, lo3_, MASKED) \
  do {                                                                                              \
    float64 _m0 = (float64)neg_inf, _m1 = (float64)neg_inf;                                         \
    float64 _m2 = (float64)neg_inf, _m3 = (float64)neg_inf;                                         \
    for (int _c = (c_lo_); _c < (c_hi_); _c += 64) {                                                \
      float64 _a0 = v_f32_ld_tnsr_b((int5){_c, (r_) + 0, 0, 0, 0}, scores);                         \
      float64 _a1 = v_f32_ld_tnsr_b((int5){_c, (r_) + 1, 0, 0, 0}, scores);                         \
      float64 _a2 = v_f32_ld_tnsr_b((int5){_c, (r_) + 2, 0, 0, 0}, scores);                         \
      float64 _a3 = v_f32_ld_tnsr_b((int5){_c, (r_) + 3, 0, 0, 0}, scores);                         \
      if (MASKED) {                                                                                 \
        const int64 _cv = lanes + _c;                                                               \
        _a0 = v_f32_sel_geq_i32_b(_cv, (lo0_), v_f32_sel_less_i32_b(_cv, (hi0_), _a0, neg_inf), neg_inf); \
        _a1 = v_f32_sel_geq_i32_b(_cv, (lo1_), v_f32_sel_less_i32_b(_cv, (hi1_), _a1, neg_inf), neg_inf); \
        _a2 = v_f32_sel_geq_i32_b(_cv, (lo2_), v_f32_sel_less_i32_b(_cv, (hi2_), _a2, neg_inf), neg_inf); \
        _a3 = v_f32_sel_geq_i32_b(_cv, (lo3_), v_f32_sel_less_i32_b(_cv, (hi3_), _a3, neg_inf), neg_inf); \
      }                                                                                             \
      _m0 = v_f32_max_b(_m0, _a0);                                                                  \
      _m1 = v_f32_max_b(_m1, _a1);                                                                  \
      _m2 = v_f32_max_b(_m2, _a2);                                                                  \
      _m3 = v_f32_max_b(_m3, _a3);                                                                  \
    }                                                                                               \
    float64 _r0 = v_f32_reduce_nolut_max(_m0);                                                      \
    float64 _r1 = v_f32_reduce_nolut_max(_m1);                                                      \
    float64 _r2 = v_f32_reduce_nolut_max(_m2);                                                      \
    float64 _r3 = v_f32_reduce_nolut_max(_m3);                                                      \
    const float64 _tm0 = (MASKED) ? v_f32_sel_eq_f32_b(_r0, neg_inf, neg_inf, _r0 * scale) : (_r0 * scale); \
    const float64 _tm1 = (MASKED) ? v_f32_sel_eq_f32_b(_r1, neg_inf, neg_inf, _r1 * scale) : (_r1 * scale); \
    const float64 _tm2 = (MASKED) ? v_f32_sel_eq_f32_b(_r2, neg_inf, neg_inf, _r2 * scale) : (_r2 * scale); \
    const float64 _tm3 = (MASKED) ? v_f32_sel_eq_f32_b(_r3, neg_inf, neg_inf, _r3 * scale) : (_r3 * scale); \
    v_f32_st_tnsr((int5){0, (r_) + 0, 0, 0, 0}, tile_max, _tm0);                                    \
    v_f32_st_tnsr((int5){0, (r_) + 1, 0, 0, 0}, tile_max, _tm1);                                    \
    v_f32_st_tnsr((int5){0, (r_) + 2, 0, 0, 0}, tile_max, _tm2);                                    \
    v_f32_st_tnsr((int5){0, (r_) + 3, 0, 0, 0}, tile_max, _tm3);                                    \
    float64 _sr0 = (MASKED) ? v_f32_sel_eq_f32_b(_r0, neg_inf, 0.0f, _r0) : _r0;                    \
    float64 _sr1 = (MASKED) ? v_f32_sel_eq_f32_b(_r1, neg_inf, 0.0f, _r1) : _r1;                    \
    float64 _sr2 = (MASKED) ? v_f32_sel_eq_f32_b(_r2, neg_inf, 0.0f, _r2) : _r2;                    \
    float64 _sr3 = (MASKED) ? v_f32_sel_eq_f32_b(_r3, neg_inf, 0.0f, _r3) : _r3;                    \
    if (MASKED) {                                                                                   \
      for (int _c = 0; _c < (c_lo_); _c += 128) {                                                   \
        v_bf16_st_tnsr((int5){_c, (r_) + 0, 0, 0, 0}, probs, (bfloat128)0);                         \
        v_bf16_st_tnsr((int5){_c, (r_) + 1, 0, 0, 0}, probs, (bfloat128)0);                         \
        v_bf16_st_tnsr((int5){_c, (r_) + 2, 0, 0, 0}, probs, (bfloat128)0);                         \
        v_bf16_st_tnsr((int5){_c, (r_) + 3, 0, 0, 0}, probs, (bfloat128)0);                         \
      }                                                                                             \
    }                                                                                               \
    float64 _s0 = 0.0f, _s1 = 0.0f, _s2 = 0.0f, _s3 = 0.0f;                                         \
    SOFTMAX_PASS2_PAIR((r_) + 0, (c_lo_), (c_hi_), _sr0, _sr1, (hi0_), (hi1_), (lo0_), (lo1_), _s0, _s1, MASKED); \
    SOFTMAX_PASS2_PAIR((r_) + 2, (c_lo_), (c_hi_), _sr2, _sr3, (hi2_), (hi3_), (lo2_), (lo3_), _s2, _s3, MASKED); \
    if (MASKED) {                                                                                   \
      for (int _c = (c_hi_); _c < tile_k; _c += 128) {                                              \
        v_bf16_st_tnsr((int5){_c, (r_) + 0, 0, 0, 0}, probs, (bfloat128)0);                         \
        v_bf16_st_tnsr((int5){_c, (r_) + 1, 0, 0, 0}, probs, (bfloat128)0);                         \
        v_bf16_st_tnsr((int5){_c, (r_) + 2, 0, 0, 0}, probs, (bfloat128)0);                         \
        v_bf16_st_tnsr((int5){_c, (r_) + 3, 0, 0, 0}, probs, (bfloat128)0);                         \
      }                                                                                             \
    }                                                                                               \
    float64 _rs0 = v_f32_reduce_nolut_add(_s0);                                                     \
    float64 _rs1 = v_f32_reduce_nolut_add(_s1);                                                     \
    float64 _rs2 = v_f32_reduce_nolut_add(_s2);                                                     \
    float64 _rs3 = v_f32_reduce_nolut_add(_s3);                                                     \
    v_f32_st_tnsr((int5){0, (r_) + 0, 0, 0, 0}, tile_sum, _rs0);                                    \
    v_f32_st_tnsr((int5){0, (r_) + 1, 0, 0, 0}, tile_sum, _rs1);                                    \
    v_f32_st_tnsr((int5){0, (r_) + 2, 0, 0, 0}, tile_sum, _rs2);                                    \
    v_f32_st_tnsr((int5){0, (r_) + 3, 0, 0, 0}, tile_sum, _rs3);                                    \
  } while (0)

#define SOFTMAX_1ROW_BODY(r_, c_lo_, c_hi_, hi_, lo_, MASKED)                                       \
  do {                                                                                              \
    float64 _m0 = (float64)neg_inf, _m1 = (float64)neg_inf;                                         \
    for (int _c = (c_lo_); _c < (c_hi_); _c += 128) {                                               \
      float64 _a = v_f32_ld_tnsr_b((int5){_c,      (r_), 0, 0, 0}, scores);                         \
      float64 _b = v_f32_ld_tnsr_b((int5){_c + 64, (r_), 0, 0, 0}, scores);                         \
      if (MASKED) {                                                                                 \
        const int64 _ca = lanes + _c;                                                               \
        const int64 _cb = lanes + (_c + 64);                                                        \
        _a = v_f32_sel_geq_i32_b(_ca, (lo_), v_f32_sel_less_i32_b(_ca, (hi_), _a, neg_inf), neg_inf); \
        _b = v_f32_sel_geq_i32_b(_cb, (lo_), v_f32_sel_less_i32_b(_cb, (hi_), _b, neg_inf), neg_inf); \
      }                                                                                             \
      _m0 = v_f32_max_b(_m0, _a);                                                                   \
      _m1 = v_f32_max_b(_m1, _b);                                                                   \
    }                                                                                               \
    const float64 _raw = v_f32_reduce_nolut_max(v_f32_max_b(_m0, _m1));                             \
    const float64 _sraw = (MASKED) ? v_f32_sel_eq_f32_b(_raw, neg_inf, 0.0f, _raw) : _raw;          \
    const float64 _nrm = -(_sraw * scale_l2);                                                       \
    if (MASKED) {                                                                                   \
      for (int _c = 0; _c < (c_lo_); _c += 128) {                                                   \
        v_bf16_st_tnsr((int5){_c, (r_), 0, 0, 0}, probs, (bfloat128)0);                             \
      }                                                                                             \
    }                                                                                               \
    float64 _s0 = 0.0f, _s1 = 0.0f;                                                                 \
    for (int _c = (c_lo_); _c < (c_hi_); _c += 128) {                                               \
      float64 _a = v_f32_ld_tnsr_b((int5){_c,      (r_), 0, 0, 0}, scores);                         \
      float64 _b = v_f32_ld_tnsr_b((int5){_c + 64, (r_), 0, 0, 0}, scores);                         \
      float64 _ea, _eb;                                                                             \
      TPC_EXP2_NEG_F32_PAIR(v_f32_mac_b(_a, scale_l2, _nrm, 0),                                     \
                            v_f32_mac_b(_b, scale_l2, _nrm, 0), _ea, _eb);                          \
      if (MASKED) {                                                                                 \
        const int64 _ca = lanes + _c;                                                               \
        const int64 _cb = lanes + (_c + 64);                                                        \
        _ea = v_f32_sel_geq_i32_b(_ca, (lo_), v_f32_sel_less_i32_b(_ca, (hi_), _ea, 0.0f), 0.0f);   \
        _eb = v_f32_sel_geq_i32_b(_cb, (lo_), v_f32_sel_less_i32_b(_cb, (hi_), _eb, 0.0f), 0.0f);   \
      }                                                                                             \
      _s0 += _ea;                                                                                   \
      _s1 += _eb;                                                                                   \
      v_bf16_st_tnsr((int5){_c, (r_), 0, 0, 0}, probs,                                              \
                     convert_float128_to_bfloat128((float128){_ea, _eb}, SW_LINEAR | SW_RHNE));     \
    }                                                                                               \
    if (MASKED) {                                                                                   \
      for (int _c = (c_hi_); _c < tile_k; _c += 128) {                                              \
        v_bf16_st_tnsr((int5){_c, (r_), 0, 0, 0}, probs, (bfloat128)0);                             \
      }                                                                                             \
    }                                                                                               \
    const float64 _tm = (MASKED) ? v_f32_sel_eq_f32_b(_raw, neg_inf, neg_inf, _raw * scale) : (_raw * scale); \
    v_f32_st_tnsr((int5){0, (r_), 0, 0, 0}, tile_max, _tm);                                         \
    v_f32_st_tnsr((int5){0, (r_), 0, 0, 0}, tile_sum, v_f32_reduce_nolut_add(_s0 + _s1));           \
  } while (0)

#endif  // !SOFTMAX_SOFTCAP

#ifdef DYN_KV_META
void main(tensor scores, tensor probs, tensor tile_max, tensor tile_sum,
          tensor seq_len_t,
          float scale, float softcap, int q_start, int k_start,
          int q_len_total, int causal, int window_size, int tile_q,
          int qr_start, int derive_q_start, int max_kv_len) {
#else
void main(tensor scores, tensor probs, tensor tile_max, tensor tile_sum,
          float scale, float softcap, int q_start, int k_start,
          int valid_keys, int causal, int window_size, int tile_q) {
#endif
  const int tile_k = get_dim_size(scores, 0);
  const int total_rows = get_dim_size(scores, 1);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const float neg_inf = -1.0f / 0.0f;

  const int row_begin = begin[0] * 64;
  const int row_end = s_i32_min(end[0] * 64, total_rows);
  if (row_begin >= row_end) return;

#ifdef DYN_KV_META
  const int raw_kv_len = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, seq_len_t));
  const int dyn_kv_len = s_i32_min(s_i32_max(raw_kv_len, 0), max_kv_len);
  const int valid_keys = s_i32_min(s_i32_max(dyn_kv_len - k_start, 0), tile_k);
  const int eff_q_start =
      (derive_q_start != 0) ? (s_i32_max(dyn_kv_len - q_len_total, 0) + qr_start) : q_start;
  if (valid_keys <= 0) {
    for (int r = row_begin; r < row_end; ++r) {
      for (int c = 0; c < tile_k; c += 128) {
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, probs, (bfloat128)0);
      }
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_max, (float64)neg_inf);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_sum, (float64)0.0f);
    }
    return;
  }
#else
  const int eff_q_start = q_start;
#endif

#ifndef SOFTMAX_SOFTCAP
  (void)softcap;
  const float scale_l2 = scale * TPC_LOG2E_F32;
  const int64 lanes = (int64)read_lane_id_4b_b();
  const int all_unmasked =
      (window_size <= 0) && (valid_keys >= tile_k) &&
      ((causal == 0) || (eff_q_start >= k_start + tile_k - 1));

  if (all_unmasked) {
    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
      SOFTMAX_4ROW_BODY(r, 0, tile_k, tile_k, tile_k, tile_k, tile_k, 0, 0, 0, 0, 0);
    }
    for (; r < row_end; ++r) {
      SOFTMAX_1ROW_BODY(r, 0, tile_k, tile_k, 0, 0);
    }
    return;
  }

  int local_r = row_begin % tile_q;
  int r = row_begin;
  while (r < row_end) {
    if (r + 3 < row_end && local_r + 3 < tile_q) {
      const int qp0 = eff_q_start + local_r;
      local_r += 4;
      if (local_r == tile_q) local_r = 0;

      const int lim = s_i32_min(valid_keys, tile_k);
      int hi0 = lim, hi1 = lim, hi2 = lim, hi3 = lim;
      if (causal != 0 || window_size > 0) {
        hi0 = s_i32_min(lim, qp0 - k_start + 1);
        hi1 = s_i32_min(lim, qp0 - k_start + 2);
        hi2 = s_i32_min(lim, qp0 - k_start + 3);
        hi3 = s_i32_min(lim, qp0 - k_start + 4);
      }
      int lo0 = 0, lo1 = 0, lo2 = 0, lo3 = 0;
      if (window_size > 0) {
        lo0 = s_i32_max(0, qp0 - window_size + 1 - k_start);
        lo1 = s_i32_max(0, qp0 - window_size + 2 - k_start);
        lo2 = s_i32_max(0, qp0 - window_size + 3 - k_start);
        lo3 = s_i32_max(0, qp0 - window_size + 4 - k_start);
      }
      if (!((hi0 > lo0) | (hi1 > lo1) | (hi2 > lo2) | (hi3 > lo3))) {
        for (int c = 0; c < tile_k; c += 128) {
          for (int k = 0; k < 4; ++k) v_bf16_st_tnsr((int5){c, r + k, 0, 0, 0}, probs, (bfloat128)0);
        }
        for (int k = 0; k < 4; ++k) {
          v_f32_st_tnsr((int5){0, r + k, 0, 0, 0}, tile_max, (float64)neg_inf);
          v_f32_st_tnsr((int5){0, r + k, 0, 0, 0}, tile_sum, (float64)0.0f);
        }
      } else {
        const int c_lo = (s_i32_min(s_i32_min(lo0, lo1), s_i32_min(lo2, lo3)) >> 7) << 7;
        const int c_hi = s_i32_min(tile_k, ((s_i32_max(s_i32_max(hi0, hi1), s_i32_max(hi2, hi3)) + 127) >> 7) << 7);
        SOFTMAX_4ROW_BODY(r, c_lo, c_hi, hi0, hi1, hi2, hi3, lo0, lo1, lo2, lo3, 1);
      }
      r += 4;
      continue;
    }

    const int q_pos = eff_q_start + local_r;
    if (++local_r == tile_q) local_r = 0;
    int row_hi = s_i32_min(valid_keys, tile_k);
    if (causal != 0 || window_size > 0) row_hi = s_i32_min(row_hi, q_pos - k_start + 1);
    int row_lo = (window_size > 0) ? s_i32_max(0, q_pos - window_size + 1 - k_start) : 0;
    if (row_hi <= row_lo) {
      for (int c = 0; c < tile_k; c += 128) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, probs, (bfloat128)0);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_max, (float64)neg_inf);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_sum, (float64)0.0f);
    } else {
      const int c_lo = (row_lo >> 7) << 7;
      const int c_hi = s_i32_min(tile_k, ((row_hi + 127) >> 7) << 7);
      SOFTMAX_1ROW_BODY(r, c_lo, c_hi, row_hi, row_lo, 1);
    }
    ++r;
  }
#else
  // Softcap (tanh) compile-time variant: zero VRF bloat on the non-softcap fast kernel.
  const int64 lanes = (int64)read_lane_id_4b_b();
  const float64 inv_softcap = tpc_rcp_nonneg_f32((float64)softcap);
  float64 s_buf[16];
  const int use_vlm = (tile_k <= 1024);
  int local_r = row_begin % tile_q;

  for (int r = row_begin; r < row_end; ++r) {
    const int q_pos = eff_q_start + local_r;
    if (++local_r == tile_q) local_r = 0;

    int row_hi = s_i32_min(valid_keys, tile_k);
    if (causal != 0 || window_size > 0) row_hi = s_i32_min(row_hi, q_pos - k_start + 1);
    int row_lo = (window_size > 0) ? s_i32_max(0, q_pos - window_size + 1 - k_start) : 0;
    if (row_hi <= row_lo) {
      for (int c = 0; c < tile_k; c += 128) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, probs, (bfloat128)0);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_max, (float64)neg_inf);
      v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_sum, (float64)0.0f);
      continue;
    }

    float64 vmax0 = (float64)neg_inf, vmax1 = (float64)neg_inf;
    int idx = 0;
    for (int c = 0; c < tile_k; c += 128) {
      float64 a = tpc_tanh_f32_safe(v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, scores) * scale * inv_softcap) * softcap;
      float64 b = tpc_tanh_f32_safe(v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, scores) * scale * inv_softcap) * softcap;
      const int64 ca = lanes + c, cb = lanes + (c + 64);
      a = v_f32_sel_geq_i32_b(ca, row_lo, v_f32_sel_less_i32_b(ca, row_hi, a, neg_inf), neg_inf);
      b = v_f32_sel_geq_i32_b(cb, row_lo, v_f32_sel_less_i32_b(cb, row_hi, b, neg_inf), neg_inf);
      if (use_vlm) { s_buf[idx] = a; s_buf[idx + 1] = b; idx += 2; }
      vmax0 = v_f32_max_b(vmax0, a);
      vmax1 = v_f32_max_b(vmax1, b);
    }
    const float64 row_max = v_f32_reduce_nolut_max(v_f32_max_b(vmax0, vmax1));
    const float64 safe_max = v_f32_sel_eq_f32_b(row_max, neg_inf, 0.0f, row_max);

    float64 vsum0 = 0.0f, vsum1 = 0.0f;
    idx = 0;
    for (int c = 0; c < tile_k; c += 128) {
      const int64 ca = lanes + c, cb = lanes + (c + 64);
      float64 a, b;
      if (use_vlm) {
        a = s_buf[idx]; b = s_buf[idx + 1]; idx += 2;
      } else {
        a = tpc_tanh_f32_safe(v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, scores) * scale * inv_softcap) * softcap;
        b = tpc_tanh_f32_safe(v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, scores) * scale * inv_softcap) * softcap;
        a = v_f32_sel_geq_i32_b(ca, row_lo, v_f32_sel_less_i32_b(ca, row_hi, a, neg_inf), neg_inf);
        b = v_f32_sel_geq_i32_b(cb, row_lo, v_f32_sel_less_i32_b(cb, row_hi, b, neg_inf), neg_inf);
      }
      float64 ea, eb;
      TPC_EXP_NEG_F32_PAIR(a - safe_max, b - safe_max, ea, eb);
      ea = v_f32_sel_geq_i32_b(ca, row_lo, v_f32_sel_less_i32_b(ca, row_hi, ea, 0.0f), 0.0f);
      eb = v_f32_sel_geq_i32_b(cb, row_lo, v_f32_sel_less_i32_b(cb, row_hi, eb, 0.0f), 0.0f);
      vsum0 += ea; vsum1 += eb;
      v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, probs,
                     convert_float128_to_bfloat128((float128){ea, eb}, SW_LINEAR | SW_RHNE));
    }
    v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_max, row_max);
    v_f32_st_tnsr((int5){0, r, 0, 0, 0}, tile_sum, v_f32_reduce_nolut_add(vsum0 + vsum1));
  }
#endif
}
