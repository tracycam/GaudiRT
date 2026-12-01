// SPDX-License-Identifier: Apache-2.0
// Stage 2 of 2-stage 24-core vocab sampler (gk_sample_vocab_finish_{bf16,f32}_v1):
//   - Grid: [rows].
//   - Reduces per-slice metadata in SPU (~20 cycles).
//   - Greedy (mark_mode=0): writes global_argmax immediately.
//   - Fast SLM path (mark_mode=1: eff_top_k <= 256, or mark_mode=2: top_k=-1 &
//     0<top_p<1 & min_p<=0 when nucleus fits in S*256 local top-256 candidates):
//       scans 2-level summary bitmask via s_u32_find_first, gathers <= 1024
//       candidates into 8 KiB SLM in strictly ascending token-ID order, and runs
//       exact Top-K tie-break + expf + min_p + Top-P + Philox-4x32-10 CDF in ~10 us!
//   - Exact pure-VPU full-vocab fallback for eff_top_k > 256 or flat distributions.
#include "../common/tpc_math_safe.h"

#define MAX_SLM_CAND 1024
#define MAX_SLICES 16
#define MARK_TOPP_LOCAL_K 64

static inline uint64 float_to_ord_u32(float64 v) {
  uint64 b = (uint64)v;
  return v_u32_sel_grt_u32_b(b, 0x80000000u, b ^ 0xffffffffu, b | 0x80000000u);
}

static inline unsigned int scalar_float_to_ord_u32(float v) {
  union { float f; unsigned int u; } x;
  x.f = v;
  unsigned int b = x.u;
  return (b > 0x80000000u) ? (b ^ 0xffffffffu) : (b | 0x80000000u);
}

static inline float scalar_bits_to_f32(unsigned int u) {
  union { float f; unsigned int u; } x;
  x.u = u;
  return x.f;
}

static inline unsigned int scalar_f32_to_bits(float f) {
  union { float f; unsigned int u; } x;
  x.f = f;
  return x.u;
}

static inline int scalar_is_nan(float f) {
  return (scalar_f32_to_bits(f) & 0x7fffffffu) > 0x7f800000u;
}

static inline float scalar_exp_neg_safe(float dx) {
  if (dx < -87.33654475f) return 0.0f;
  return tpc_scalar_exp_f32_safe(dx);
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

static inline float64 ord_u16_to_f32(uint64 ord) {
  uint64 bf = v_u32_sel_geq_u32_b(ord, 0x8000u, ord ^ 0x8000u, ord ^ 0xffffu);
  return (float64)v_u32_shl_b(bf, 16);
}

static inline float scalar_ord_to_f32(unsigned int ord) {
  unsigned int bf = (ord >= 0x8000u) ? (ord ^ 0x8000u) : (ord ^ 0xffffu);
  return scalar_bits_to_f32(bf << 16);
}

static inline int64 reduce_add_u16(ushort128 acc) {
  uint128 u = convert_ushort128_to_uint128(acc, SW_LINEAR);
  return v_i32_reduce_nolut_add((int64)u.v1 + (int64)u.v2);
}
#else
static inline float scalar_ord_to_f32(unsigned int ord) {
  unsigned int b = (ord >= 0x80000000u) ? (ord ^ 0x80000000u) : (ord ^ 0xffffffffu);
  return scalar_bits_to_f32(b);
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
          tensor min_ps, tensor seeds, tensor slice_meta, tensor ge_bits,
          tensor ge_summary, tensor output_ids,
          int vocab_size, int nan_to_neg_inf, int num_slices, int slice_tokens) {
  const int rows = get_dim_size(logits, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const float ni = -1.0f / 0.0f;
  const int full_end = vocab_size & ~127;
  const int has_tail = (full_end < vocab_size);

  // 12 KiB SLM for fast candidate compaction (<= 16 KiB Gaudi2 SLM).
  float cand_v[MAX_SLM_CAND];
  int cand_id[MAX_SLM_CAND];
  unsigned int cand_ord[MAX_SLM_CAND];
  float sl_max[MAX_SLICES];
  float sl_tw[MAX_SLICES];
  unsigned int sl_thresh[MAX_SLICES];
  int sl_len[MAX_SLICES];

  // VLM block buffers for exact full-vocab fallback (0 LUTs -> 64 KiB VLM).
#ifdef SAMPLE_BF16
  ushort128 cur_eq_blk[16];
  ushort128 win_eq_blk[16];
  const ushort128 lanes128 = (ushort128)read_lane_id_2b_b();
#else
  int64 cur_eq_blk[16];
  int64 win_eq_blk[16];
#endif
  float64 cur_w_blk[16];
  float64 win_w_blk[16];

  for (int row = begin[0]; row < end[0]; ++row) {
    if (row >= rows) continue;
    int5 rpos = {row, 0, 0, 0, 0};
    int5 out_pos = {row, 0, 0, 0, 0};
    if (vocab_size <= 0) {
      int64 z = 0;
      v_i32_st_tnsr_partial(out_pos, output_ids, z, 0, 0);
      continue;
    }

    const float temp = s_f32_ld_g(gen_addr(rpos, temperatures));
    const float top_p = s_f32_ld_g(gen_addr(rpos, top_ps));
    const int top_k_raw = s_i32_ld_g(gen_addr(rpos, top_ks));
    const float min_p = s_f32_ld_g(gen_addr(rpos, min_ps));
    const unsigned int seed0 = (unsigned int)s_i32_ld_g(gen_addr((int5){0, row, 0, 0, 0}, seeds));
    const unsigned int seed1 = (unsigned int)s_i32_ld_g(gen_addr((int5){1, row, 0, 0, 0}, seeds));
    const int eff_top_k = (top_k_raw <= 0 || top_k_raw > vocab_size) ? vocab_size : top_k_raw;

    // Reduce slice metadata in SPU (~20 cycles).
    float global_max = ni;
    int global_argmax = 2147483647;
    int global_nan = 2147483647;
#ifdef SAMPLE_BF16
    unsigned int global_min_ord = 0x0000ffffu;
#else
    unsigned int global_min_ord = 0xffffffffu;
#endif
    unsigned int global_max_ord = 0u;
    int mark_mode = 3;

    for (int s = 0; s < num_slices; ++s) {
      const float smax = scalar_bits_to_f32((unsigned int)s_i32_ld_g(gen_addr((int5){0, s, row, 0, 0}, slice_meta)));
      const int sarg = s_i32_ld_g(gen_addr((int5){1, s, row, 0, 0}, slice_meta));
      const int snan = s_i32_ld_g(gen_addr((int5){2, s, row, 0, 0}, slice_meta));
      const unsigned int smin = (unsigned int)s_i32_ld_g(gen_addr((int5){3, s, row, 0, 0}, slice_meta));
      const unsigned int smxo = (unsigned int)s_i32_ld_g(gen_addr((int5){4, s, row, 0, 0}, slice_meta));
      const unsigned int sth = (unsigned int)s_i32_ld_g(gen_addr((int5){5, s, row, 0, 0}, slice_meta));
      const float stw = scalar_bits_to_f32((unsigned int)s_i32_ld_g(gen_addr((int5){6, s, row, 0, 0}, slice_meta)));
      const int smode = s_i32_ld_g(gen_addr((int5){7, s, row, 0, 0}, slice_meta));
      const int slen = s_i32_ld_g(gen_addr((int5){8, s, row, 0, 0}, slice_meta));
      sl_max[s] = smax;
      sl_tw[s] = stw;
      sl_thresh[s] = sth;
      sl_len[s] = slen;
      if (s == 0) mark_mode = smode;
      if (slen > 0) {
        if (smax > global_max || (smax == global_max && sarg < global_argmax)) {
          global_max = smax;
          global_argmax = sarg;
        }
        if (snan < global_nan) global_nan = snan;
        if (smin < global_min_ord) global_min_ord = smin;
        if (smxo > global_max_ord) global_max_ord = smxo;
      }
    }
    if (nan_to_neg_inf == 0 && global_nan < vocab_size) {
      global_argmax = global_nan;
    }

    if (temp <= 0.0f || eff_top_k == 1 || mark_mode == 0) {
      int64 out_v = global_argmax;
      v_i32_st_tnsr_partial(out_pos, output_ids, out_v, 0, 0);
      continue;
    }

    const float inv_temp = 1.0f / temp;
    const int do_minp = (min_p > 0.0f);

    // =========================================================================
    // FAST SLM PATH (mark_mode == 1 or mark_mode == 2): ~10-20 us!
    // =========================================================================
    int handled_in_slm = 0;
    if (mark_mode == 1 || mark_mode == 2) {
      // Pre-compute exact pruning lower bound across slices before gathering.
      unsigned int prune_ord = 0u;
      int prune_strict = 0;
      int any_trunc = 0;
      if (mark_mode == 1) {
        int has_lb = 0;
        for (int s = 0; s < num_slices; ++s) {
          if (sl_len[s] >= eff_top_k) {
            if (!has_lb || sl_thresh[s] > prune_ord) prune_ord = sl_thresh[s];
            has_lb = 1;
          }
        }
        if (!has_lb) prune_ord = 0u;
      } else {
        for (int s = 0; s < num_slices; ++s) {
          if (sl_len[s] > MARK_TOPP_LOCAL_K) {
            if (!any_trunc || sl_thresh[s] > prune_ord) prune_ord = sl_thresh[s];
            any_trunc = 1;
          }
        }
        prune_strict = any_trunc;
      }

      // Phase A: Collect all marked token IDs into cand_id[] with 4x unrolled
      // summary & bitmask loads (eliminates dependent 3-hop pointer chasing!).
      int raw_n = 0;
      for (int s = 0; s < num_slices; ++s) {
        const int slen = sl_len[s];
        if (slen <= 0) continue;
        const int n_sum_words = (slen + 1023) >> 10;
        const int base_word = (s * slice_tokens) >> 5;
        int sw = 0;
        for (; sw + 3 < n_sum_words; sw += 4) {
          unsigned int sm0 = (unsigned int)s_i32_ld_g(gen_addr((int5){sw + 0, s, row, 0, 0}, ge_summary));
          unsigned int sm1 = (unsigned int)s_i32_ld_g(gen_addr((int5){sw + 1, s, row, 0, 0}, ge_summary));
          unsigned int sm2 = (unsigned int)s_i32_ld_g(gen_addr((int5){sw + 2, s, row, 0, 0}, ge_summary));
          unsigned int sm3 = (unsigned int)s_i32_ld_g(gen_addr((int5){sw + 3, s, row, 0, 0}, ge_summary));
          unsigned int sms[4] = {sm0, sm1, sm2, sm3};
          for (int u = 0; u < 4; ++u) {
            unsigned int sm = sms[u];
            while (sm != 0u) {
              unsigned int sb = s_u32_find_first(sm, SW_FIND_ONE | SW_LSB);
              sm &= (sm - 1u);
              const int word_idx = base_word + ((sw + u) << 5) + (int)sb;
              unsigned int bm = (unsigned int)s_i32_ld_g(gen_addr((int5){word_idx, row, 0, 0, 0}, ge_bits));
              while (bm != 0u) {
                unsigned int bit = s_u32_find_first(bm, SW_FIND_ONE | SW_LSB);
                bm &= (bm - 1u);
                const int tok_id = (word_idx << 5) + (int)bit;
                if (tok_id < vocab_size && raw_n < MAX_SLM_CAND) {
                  cand_id[raw_n++] = tok_id;
                }
              }
            }
          }
        }
        for (; sw < n_sum_words; ++sw) {
          unsigned int sm = (unsigned int)s_i32_ld_g(gen_addr((int5){sw, s, row, 0, 0}, ge_summary));
          while (sm != 0u) {
            unsigned int sb = s_u32_find_first(sm, SW_FIND_ONE | SW_LSB);
            sm &= (sm - 1u);
            const int word_idx = base_word + (sw << 5) + (int)sb;
            unsigned int bm = (unsigned int)s_i32_ld_g(gen_addr((int5){word_idx, row, 0, 0, 0}, ge_bits));
            while (bm != 0u) {
              unsigned int bit = s_u32_find_first(bm, SW_FIND_ONE | SW_LSB);
              bm &= (bm - 1u);
              const int tok_id = (word_idx << 5) + (int)bit;
              if (tok_id < vocab_size && raw_n < MAX_SLM_CAND) {
                cand_id[raw_n++] = tok_id;
              }
            }
          }
        }
      }

      // Phase B: Batch-load logits for all raw_n candidates with 8x unrolling
      // (8 independent HBM loads in flight simultaneously!) and prune on the fly.
      int n_cand = 0;
      int ri = 0;
      for (; ri + 7 < raw_n; ri += 8) {
        const int id0 = cand_id[ri + 0], id1 = cand_id[ri + 1];
        const int id2 = cand_id[ri + 2], id3 = cand_id[ri + 3];
        const int id4 = cand_id[ri + 4], id5 = cand_id[ri + 5];
        const int id6 = cand_id[ri + 6], id7 = cand_id[ri + 7];
#ifdef SAMPLE_BF16
        unsigned short r0 = s_u16_ld_g(gen_addr((int5){id0, row, 0, 0, 0}, logits));
        unsigned short r1 = s_u16_ld_g(gen_addr((int5){id1, row, 0, 0, 0}, logits));
        unsigned short r2 = s_u16_ld_g(gen_addr((int5){id2, row, 0, 0, 0}, logits));
        unsigned short r3 = s_u16_ld_g(gen_addr((int5){id3, row, 0, 0, 0}, logits));
        unsigned short r4 = s_u16_ld_g(gen_addr((int5){id4, row, 0, 0, 0}, logits));
        unsigned short r5 = s_u16_ld_g(gen_addr((int5){id5, row, 0, 0, 0}, logits));
        unsigned short r6 = s_u16_ld_g(gen_addr((int5){id6, row, 0, 0, 0}, logits));
        unsigned short r7 = s_u16_ld_g(gen_addr((int5){id7, row, 0, 0, 0}, logits));
        unsigned int rs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        int ids[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
        for (int u = 0; u < 8; ++u) {
          unsigned int raw16 = rs[u];
          if (nan_to_neg_inf != 0 && ((raw16 & 0x7fffu) > 0x7f80u)) raw16 = 0xff80u;
          unsigned int ord = (raw16 > 0x8000u) ? (raw16 ^ 0xffffu) : (raw16 | 0x8000u);
          if (prune_strict ? (ord <= prune_ord) : (ord < prune_ord)) continue;
          cand_v[n_cand] = scalar_bits_to_f32(raw16 << 16);
          cand_ord[n_cand] = ord;
          cand_id[n_cand] = ids[u];
          ++n_cand;
        }
#else
        float f0 = s_f32_ld_g(gen_addr((int5){id0, row, 0, 0, 0}, logits));
        float f1 = s_f32_ld_g(gen_addr((int5){id1, row, 0, 0, 0}, logits));
        float f2 = s_f32_ld_g(gen_addr((int5){id2, row, 0, 0, 0}, logits));
        float f3 = s_f32_ld_g(gen_addr((int5){id3, row, 0, 0, 0}, logits));
        float f4 = s_f32_ld_g(gen_addr((int5){id4, row, 0, 0, 0}, logits));
        float f5 = s_f32_ld_g(gen_addr((int5){id5, row, 0, 0, 0}, logits));
        float f6 = s_f32_ld_g(gen_addr((int5){id6, row, 0, 0, 0}, logits));
        float f7 = s_f32_ld_g(gen_addr((int5){id7, row, 0, 0, 0}, logits));
        float fs[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
        int ids[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
        for (int u = 0; u < 8; ++u) {
          float val = fs[u];
          if (nan_to_neg_inf != 0 && scalar_is_nan(val)) val = ni;
          unsigned int ord = scalar_float_to_ord_u32(val);
          if (prune_strict ? (ord <= prune_ord) : (ord < prune_ord)) continue;
          cand_v[n_cand] = val;
          cand_ord[n_cand] = ord;
          cand_id[n_cand] = ids[u];
          ++n_cand;
        }
#endif
      }
      for (; ri < raw_n; ++ri) {
        const int tok_id = cand_id[ri];
#ifdef SAMPLE_BF16
        unsigned short raw16 = s_u16_ld_g(gen_addr((int5){tok_id, row, 0, 0, 0}, logits));
        if (nan_to_neg_inf != 0 && ((raw16 & 0x7fffu) > 0x7f80u)) raw16 = 0xff80u;
        unsigned int ord = (raw16 > 0x8000u) ? (unsigned int)(raw16 ^ 0xffffu)
                                             : (unsigned int)(raw16 | 0x8000u);
        if (prune_strict ? (ord <= prune_ord) : (ord < prune_ord)) continue;
        cand_v[n_cand] = scalar_bits_to_f32(((unsigned int)raw16) << 16);
        cand_ord[n_cand] = ord;
        cand_id[n_cand] = tok_id;
        ++n_cand;
#else
        float val = s_f32_ld_g(gen_addr((int5){tok_id, row, 0, 0, 0}, logits));
        if (nan_to_neg_inf != 0 && scalar_is_nan(val)) val = ni;
        unsigned int ord = scalar_float_to_ord_u32(val);
        if (prune_strict ? (ord <= prune_ord) : (ord < prune_ord)) continue;
        cand_v[n_cand] = val;
        cand_ord[n_cand] = ord;
        cand_id[n_cand] = tok_id;
        ++n_cand;
#endif
      }

      if (mark_mode == 1) {
        // Exact global Top-K compaction over pre-pruned candidates (ascending cand_id).
        if (n_cand > eff_top_k) {
          unsigned int lo_o = prune_ord;
          unsigned int hi_o = global_max_ord;
          int gt_hi = 0;
          while (lo_o < hi_o) {
            unsigned int mid = lo_o + ((hi_o - lo_o + 1u) >> 1);
            int cnt = 0;
            for (int i = 0; i < n_cand; ++i) {
              if ((unsigned int)cand_ord[i] >= mid) ++cnt;
            }
            if (cnt >= eff_top_k) {
              lo_o = mid;
            } else {
              hi_o = mid - 1u;
              gt_hi = cnt;
            }
          }
          const int tie_quota = eff_top_k - gt_hi;
          int ties_taken = 0;
          int w_idx = 0;
          for (int i = 0; i < n_cand; ++i) {
            unsigned int o = (unsigned int)cand_ord[i];
            if (o > lo_o) {
              cand_v[w_idx] = cand_v[i];
              cand_id[w_idx] = cand_id[i];
              ++w_idx;
            } else if (o == lo_o && ties_taken < tie_quota) {
              cand_v[w_idx] = cand_v[i];
              cand_id[w_idx] = cand_id[i];
              ++w_idx;
              ++ties_taken;
            }
          }
          n_cand = w_idx;
        }

        // Compute exact weights in SLM + min_p.
        float total_w = 0.0f;
        for (int i = 0; i < n_cand; ++i) {
          float v = cand_v[i];
          float w = 0.0f;
          if (global_max != ni && v != ni && !scalar_is_nan(v)) {
            w = scalar_exp_neg_safe((v - global_max) * inv_temp);
          }
          if (do_minp && w < min_p) w = 0.0f;
          cand_v[i] = w;
          total_w += w;
        }

        // Top-P binary search in SLM.
        float tau_p = 0.0f;
        float kept_w = total_w;
        if (top_p <= 0.0f) {
          tau_p = 1.0f;
          kept_w = 0.0f;
          for (int i = 0; i < n_cand; ++i) {
            if (cand_v[i] >= 1.0f) kept_w += cand_v[i];
          }
        } else if (top_p < 1.0f) {
          const float target_mass = total_w * top_p;
          float lo_p = 0.0f, hi_p = 1.0f;
          for (int step = 0; step < 24; ++step) {
            float mid_p = 0.5f * (lo_p + hi_p);
            float m_tot = 0.0f;
            for (int i = 0; i < n_cand; ++i) {
              if (cand_v[i] >= mid_p) m_tot += cand_v[i];
            }
            if (m_tot >= target_mass) lo_p = mid_p;
            else hi_p = mid_p;
          }
          tau_p = lo_p;
          kept_w = 0.0f;
          for (int i = 0; i < n_cand; ++i) {
            if (cand_v[i] >= tau_p) kept_w += cand_v[i];
          }
        }

        // Philox-4x32-10 CDF scan in SLM (cand_id is strictly ascending!).
        const float u = philox_uniform_f32(0u, seed0, seed1);
        const float target_u = kept_w * u;
        float run = 0.0f;
        int sampled = -1;
        int last_nz = -1;
        for (int i = 0; i < n_cand; ++i) {
          float w = (cand_v[i] >= tau_p) ? cand_v[i] : 0.0f;
          if (w > 0.0f) last_nz = cand_id[i];
          run += w;
          if (sampled < 0 && run > target_u) sampled = cand_id[i];
        }
        if (sampled < 0) sampled = (last_nz >= 0) ? last_nz : global_argmax;
        int64 out_v = sampled;
        v_i32_st_tnsr_partial(out_pos, output_ids, out_v, 0, 0);
        handled_in_slm = 1;
      } else {
        // mark_mode == 2: eff_top_k == vocab_size && 0 < top_p < 1 && min_p <= 0.
        float global_total_w = 0.0f;
        for (int s = 0; s < num_slices; ++s) {
          if (sl_len[s] <= 0) continue;
          if (global_max != ni && sl_max[s] != ni) {
            float dx = (sl_max[s] - global_max) * inv_temp;
            if (dx >= -87.33654475f) {
              global_total_w += sl_tw[s] * tpc_scalar_exp_f32_safe(dx);
            }
          }
        }
        float u_w = -1.0f;
        if (any_trunc) {
          float u_val = scalar_ord_to_f32(prune_ord);
          u_w = (global_max != ni && u_val != ni && !scalar_is_nan(u_val))
              ? scalar_exp_neg_safe((u_val - global_max) * inv_temp)
              : 0.0f;
        }
        float strict_above_mass = 0.0f;
        for (int i = 0; i < n_cand; ++i) {
          float v = cand_v[i];
          float w = 0.0f;
          if (global_max != ni && v != ni && !scalar_is_nan(v)) {
            w = scalar_exp_neg_safe((v - global_max) * inv_temp);
          }
          cand_v[i] = w;
          if (!any_trunc || w > u_w) strict_above_mass += w;
        }
        const float target_mass = global_total_w * top_p;
        if (global_total_w <= 0.0f || !any_trunc || strict_above_mass >= target_mass) {
          float lo_p = 0.0f, hi_p = 1.0f;
          for (int step = 0; step < 24; ++step) {
            float mid_p = 0.5f * (lo_p + hi_p);
            float m_tot = 0.0f;
            for (int i = 0; i < n_cand; ++i) {
              if (cand_v[i] >= mid_p) m_tot += cand_v[i];
            }
            if (m_tot >= target_mass) lo_p = mid_p;
            else hi_p = mid_p;
          }
          float tau_p = lo_p;
          float kept_w = 0.0f;
          for (int i = 0; i < n_cand; ++i) {
            if (cand_v[i] >= tau_p) kept_w += cand_v[i];
          }
          const float u = philox_uniform_f32(0u, seed0, seed1);
          const float target_u = kept_w * u;
          float run = 0.0f;
          int sampled = -1;
          int last_nz = -1;
          for (int i = 0; i < n_cand; ++i) {
            float w = (cand_v[i] >= tau_p) ? cand_v[i] : 0.0f;
            if (w > 0.0f) last_nz = cand_id[i];
            run += w;
            if (sampled < 0 && run > target_u) sampled = cand_id[i];
          }
          if (sampled < 0) sampled = (last_nz >= 0) ? last_nz : global_argmax;
          int64 out_v = sampled;
          v_i32_st_tnsr_partial(out_pos, output_ids, out_v, 0, 0);
          handled_in_slm = 1;
        }
      }
    }

    if (handled_in_slm) continue;

    // =========================================================================
    // EXACT PURE-VPU FULL-VOCAB FALLBACK (eff_top_k > 256 or flat distribution).
    // Already knows global_max, global_argmax, global_min_ord, global_max_ord!
    // =========================================================================
    float64 max_vec = global_max;
    int64 argmax_vec = global_argmax;
    uint64 min_ord_u = global_min_ord;
    uint64 max_ord_u = global_max_ord;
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
      const int full_end2 = vocab_size & ~255;
      for (int step = 0; step < 8; ++step) {
        uint64 span = hi_u - lo_u;
        uint64 q = (span + 3u) >> 2;
        uint64 m1_32 = v_u32_min_b(hi_u, lo_u + q);
        uint64 m2_32 = v_u32_min_b(hi_u, lo_u + (q << 1));
        uint64 m3_32 = v_u32_min_b(hi_u, lo_u + q + (q << 1));

        ushort128 m1 = bcast_u32_to_u16(m1_32);
        ushort128 m2 = bcast_u32_to_u16(m2_32);
        ushort128 m3 = bcast_u32_to_u16(m3_32);
        ushort128 c1 = (unsigned short)0, c2 = (unsigned short)0, c3 = (unsigned short)0;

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
                                     v_u16_sel_geq_u16_b(ot, m1, (unsigned short)1, (unsigned short)0), (unsigned short)0);
          c2 += v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                     v_u16_sel_geq_u16_b(ot, m2, (unsigned short)1, (unsigned short)0), (unsigned short)0);
          c3 += v_u16_sel_less_u16_b(lanes128, (unsigned short)rem,
                                     v_u16_sel_geq_u16_b(ot, m3, (unsigned short)1, (unsigned short)0), (unsigned short)0);
        }

        int64 t1 = reduce_add_u16(c1), t2 = reduce_add_u16(c2), t3 = reduce_add_u16(c3);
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
      ushort128 th16 = bcast_u32_to_u16(thresh_u);
      int64 running_ties = 0, blk_found = 0, win_blk_base = 0, win_blk_prev = 0;
      for (int c = 0; c < 16; ++c) win_eq_blk[c] = (unsigned short)0;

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
          if (rem < 128) eq = v_u16_sel_less_u16_b(lanes128, (unsigned short)rem, eq, (unsigned short)0);
          cur_eq_blk[c] = eq;
          eq_acc += eq;
        }
        for (; c < 16; ++c) cur_eq_blk[c] = (unsigned short)0;
        int64 next_ties = running_ties + reduce_add_u16(eq_acc);
        int64 hit = v_i32_sel_eq_i32_b(blk_found, 0, v_i32_sel_geq_i32_b(next_ties, tie_quota, 1, 0), 0);
        ushort128 hit16 = bcast_u32_to_u16((uint64)hit);
        win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
        win_blk_prev = v_i32_sel_eq_i32_b(hit, 1, running_ties, win_blk_prev);
        blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
        for (int j = 0; j < 16; ++j) win_eq_blk[j] = v_u16_sel_eq_u16_b(hit16, (unsigned short)1, cur_eq_blk[j], win_eq_blk[j]);
        running_ties = next_ties;
      }

      int64 sub_run = win_blk_prev, tie_found = 0, tie_base = 0, tie_prev = 0, tie_vec = 0;
      for (int c = 0; c < 16; ++c) {
        uint128 eu = convert_ushort128_to_uint128(win_eq_blk[c], SW_LINEAR);
        int64 m0 = (int64)eu.v1;
        int64 next0 = sub_run + v_i32_reduce_nolut_add(m0);
        int64 h0 = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(next0, tie_quota, 1, 0), 0);
        tie_base = v_i32_sel_eq_i32_b(h0, 1, win_blk_base + (c * 128), tie_base);
        tie_prev = v_i32_sel_eq_i32_b(h0, 1, sub_run, tie_prev);
        tie_vec = v_i32_sel_eq_i32_b(h0, 1, m0, tie_vec);
        tie_found = v_i32_sel_eq_i32_b(h0, 1, 1, tie_found);
        sub_run = next0;
        int64 m1 = (int64)eu.v2;
        int64 next1 = sub_run + v_i32_reduce_nolut_add(m1);
        int64 h1 = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(next1, tie_quota, 1, 0), 0);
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
      cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, vocab_size);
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
        for (int base = 0; base < full_end; base += 128) {
          float64 v0, v1;
          LOAD_PAIR_FULL(base, row, v0, v1);
          SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1);
          uint64 o0 = float_to_ord_u32(v0), o1 = float_to_ord_u32(v1);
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
          uint64 o0 = float_to_ord_u32(v0), o1 = float_to_ord_u32(v1);
          c1 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m1, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m1, 1, 0), 0);
          c2 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m2, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m2, 1, 0), 0);
          c3 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m3, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m3, 1, 0), 0);
          c4 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m4, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m4, 1, 0), 0);
          c5 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m5, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m5, 1, 0), 0);
          c6 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m6, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m6, 1, 0), 0);
          c7 += v_i32_sel_less_u32_b(lanes, val0, v_i32_sel_geq_u32_b(o0, m7, 1, 0), 0) + v_i32_sel_less_u32_b(lanes, val1, v_i32_sel_geq_u32_b(o1, m7, 1, 0), 0);
        }
        int64 t1 = v_i32_reduce_nolut_add(c1), t2 = v_i32_reduce_nolut_add(c2), t3 = v_i32_reduce_nolut_add(c3);
        int64 t4 = v_i32_reduce_nolut_add(c4), t5 = v_i32_reduce_nolut_add(c5), t6 = v_i32_reduce_nolut_add(c6), t7 = v_i32_reduce_nolut_add(c7);
        int64 ge7 = v_i32_sel_geq_i32_b(t7, eff_top_k, 1, 0), ge6 = v_i32_sel_geq_i32_b(t6, eff_top_k, 1, 0);
        int64 ge5 = v_i32_sel_geq_i32_b(t5, eff_top_k, 1, 0), ge4 = v_i32_sel_geq_i32_b(t4, eff_top_k, 1, 0);
        int64 ge3 = v_i32_sel_geq_i32_b(t3, eff_top_k, 1, 0), ge2 = v_i32_sel_geq_i32_b(t2, eff_top_k, 1, 0);
        int64 ge1 = v_i32_sel_geq_i32_b(t1, eff_top_k, 1, 0);
        uint64 nlo = v_u32_sel_eq_i32_b(ge7, 1, m7, v_u32_sel_eq_i32_b(ge6, 1, m6, v_u32_sel_eq_i32_b(ge5, 1, m5, v_u32_sel_eq_i32_b(ge4, 1, m4, v_u32_sel_eq_i32_b(ge3, 1, m3, v_u32_sel_eq_i32_b(ge2, 1, m2, v_u32_sel_eq_i32_b(ge1, 1, m1, lo_u)))))));
        uint64 nhi = v_u32_sel_eq_i32_b(ge1, 0, m1 - 1u, v_u32_sel_eq_i32_b(ge2, 0, m2 - 1u, v_u32_sel_eq_i32_b(ge3, 0, m3 - 1u, v_u32_sel_eq_i32_b(ge4, 0, m4 - 1u, v_u32_sel_eq_i32_b(ge5, 0, m5 - 1u, v_u32_sel_eq_i32_b(ge6, 0, m6 - 1u, v_u32_sel_eq_i32_b(ge7, 0, m7 - 1u, hi_u)))))));
        int64 ngt = v_i32_sel_eq_i32_b(ge1, 0, t1, v_i32_sel_eq_i32_b(ge2, 0, t2, v_i32_sel_eq_i32_b(ge3, 0, t3, v_i32_sel_eq_i32_b(ge4, 0, t4, v_i32_sel_eq_i32_b(ge5, 0, t5, v_i32_sel_eq_i32_b(ge6, 0, t6, v_i32_sel_eq_i32_b(ge7, 0, t7, gt_hi_cnt)))))));
        lo_u = v_u32_sel_eq_u32_b(span, 0u, lo_u, nlo);
        hi_u = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_max_b(nlo, nhi));
        gt_hi_cnt = v_i32_sel_eq_u32_b(span, 0u, gt_hi_cnt, ngt);
      }
      thresh_u = lo_u;
      int64 tie_quota = (int64)eff_top_k - gt_hi_cnt;
      int64 running_ties = 0, blk_found = 0, win_blk_base = 0, win_blk_prev = 0;
      for (int j = 0; j < 16; ++j) win_eq_blk[j] = 0;
      for (int blk = 0; blk < vocab_size; blk += 1024) {
        int64 eq_acc = 0;
        const int blk_end = s_i32_min(vocab_size, blk + 1024);
        int j = 0;
        for (int base = blk; base < blk_end; base += 128, j += 2) {
          float64 v0, v1;
          unsigned int val0 = 64u, val1 = 64u;
          if (base + 128 <= blk_end) { LOAD_PAIR_FULL(base, row, v0, v1); SANITIZE_FULL(nan_to_neg_inf, ni, v0, v1); }
          else { LOAD_PAIR_TAIL(base, row, vocab_size, ni, v0, v1); SANITIZE_TAIL(base, vocab_size, nan_to_neg_inf, ni, lanes, v0, v1, val0, val1); }
          uint64 o0 = float_to_ord_u32(v0), o1 = float_to_ord_u32(v1);
          int64 m0 = v_i32_sel_eq_u32_b(o0, thresh_u, 1, 0), m1 = v_i32_sel_eq_u32_b(o1, thresh_u, 1, 0);
          if (base + 128 > blk_end) { m0 = v_i32_sel_less_u32_b(lanes, val0, m0, 0); m1 = v_i32_sel_less_u32_b(lanes, val1, m1, 0); }
          cur_eq_blk[j] = m0; cur_eq_blk[j + 1] = m1; eq_acc += m0 + m1;
        }
        for (; j < 16; ++j) cur_eq_blk[j] = 0;
        int64 next_ties = running_ties + v_i32_reduce_nolut_add(eq_acc);
        int64 hit = v_i32_sel_eq_i32_b(blk_found, 0, v_i32_sel_geq_i32_b(next_ties, tie_quota, 1, 0), 0);
        win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
        win_blk_prev = v_i32_sel_eq_i32_b(hit, 1, running_ties, win_blk_prev);
        blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
        for (int k = 0; k < 16; ++k) win_eq_blk[k] = v_i32_sel_eq_i32_b(hit, 1, cur_eq_blk[k], win_eq_blk[k]);
        running_ties = next_ties;
      }
      int64 sub_run = win_blk_prev, tie_found = 0, tie_base = 0, tie_prev = 0, tie_vec = 0;
      for (int k = 0; k < 16; ++k) {
        int64 mk = win_eq_blk[k];
        int64 nextk = sub_run + v_i32_reduce_nolut_add(mk);
        int64 hk = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(nextk, tie_quota, 1, 0), 0);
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
      cutoff_tie_idx = v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, vocab_size);
#endif
    }

#ifdef SAMPLE_BF16
    #define APPLY_TOPK_MASK(V0, V1, I0, I1, K0, K1) \
      do { \
        (K0) = v_i32_sel_grt_f32_b((V0), thresh_f, 1, v_i32_sel_eq_f32_b((V0), thresh_f, v_i32_sel_leq_i32_b((I0), cutoff_tie_idx, 1, 0), 0)); \
        (K1) = v_i32_sel_grt_f32_b((V1), thresh_f, 1, v_i32_sel_eq_f32_b((V1), thresh_f, v_i32_sel_leq_i32_b((I1), cutoff_tie_idx, 1, 0), 0)); \
      } while (0)
#else
    #define APPLY_TOPK_MASK(V0, V1, I0, I1, K0, K1) \
      do { \
        uint64 _o0 = float_to_ord_u32((V0)), _o1 = float_to_ord_u32((V1)); \
        (K0) = v_i32_sel_grt_u32_b(_o0, thresh_u, 1, v_i32_sel_eq_u32_b(_o0, thresh_u, v_i32_sel_leq_i32_b((I0), cutoff_tie_idx, 1, 0), 0)); \
        (K1) = v_i32_sel_grt_u32_b(_o1, thresh_u, 1, v_i32_sel_eq_u32_b(_o1, thresh_u, v_i32_sel_leq_i32_b((I1), cutoff_tie_idx, 1, 0), 0)); \
      } while (0)
#endif

    #define COMPUTE_WEIGHTS_FULL(BASE, V0, V1, W0, W1) \
      do { \
        LOAD_PAIR_FULL((BASE), row, (V0), (V1)); \
        SANITIZE_FULL(nan_to_neg_inf, ni, (V0), (V1)); \
        float64 _d0 = ((V0) - max_vec) * inv_temp, _d1 = ((V1) - max_vec) * inv_temp; \
        float64 _w0, _w1; \
        TPC_EXP_NEG_F32_PAIR(_d0, _d1, _w0, _w1); \
        _w0 = v_f32_sel_less_f32_b(_d0, -87.33654475f, 0.0f, _w0); \
        _w1 = v_f32_sel_less_f32_b(_d1, -87.33654475f, 0.0f, _w1); \
        _w0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V0), ni, 0.0f, _w0)); \
        _w1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V1), ni, 0.0f, _w1)); \
        if (do_topk) { \
          int64 _i0 = (int64)lanes + (BASE), _i1 = (int64)lanes + ((BASE) + 64), _k0, _k1; \
          APPLY_TOPK_MASK((V0), (V1), _i0, _i1, _k0, _k1); \
          _w0 = v_f32_sel_eq_i32_b(_k0, 1, _w0, 0.0f); _w1 = v_f32_sel_eq_i32_b(_k1, 1, _w1, 0.0f); \
        } \
        if (do_minp) { \
          _w0 = v_f32_sel_geq_f32_b(_w0, min_p, _w0, 0.0f); _w1 = v_f32_sel_geq_f32_b(_w1, min_p, _w1, 0.0f); \
        } \
        (W0) = _w0; (W1) = _w1; \
      } while (0)

    #define COMPUTE_WEIGHTS_TAIL(BASE, V0, V1, W0, W1, VAL0, VAL1) \
      do { \
        LOAD_PAIR_TAIL((BASE), row, vocab_size, ni, (V0), (V1)); \
        SANITIZE_TAIL((BASE), vocab_size, nan_to_neg_inf, ni, lanes, (V0), (V1), (VAL0), (VAL1)); \
        float64 _d0 = ((V0) - max_vec) * inv_temp, _d1 = ((V1) - max_vec) * inv_temp; \
        float64 _w0, _w1; \
        TPC_EXP_NEG_F32_PAIR(_d0, _d1, _w0, _w1); \
        _w0 = v_f32_sel_less_f32_b(_d0, -87.33654475f, 0.0f, _w0); \
        _w1 = v_f32_sel_less_f32_b(_d1, -87.33654475f, 0.0f, _w1); \
        _w0 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V0), ni, 0.0f, _w0)); \
        _w1 = v_f32_sel_eq_f32_b(max_vec, ni, 0.0f, v_f32_sel_eq_f32_b((V1), ni, 0.0f, _w1)); \
        _w0 = v_f32_sel_less_u32_b(lanes, (VAL0), _w0, 0.0f); \
        _w1 = v_f32_sel_less_u32_b(lanes, (VAL1), _w1, 0.0f); \
        if (do_topk) { \
          int64 _i0 = (int64)lanes + (BASE), _i1 = (int64)lanes + ((BASE) + 64), _k0, _k1; \
          APPLY_TOPK_MASK((V0), (V1), _i0, _i1, _k0, _k1); \
          _w0 = v_f32_sel_eq_i32_b(_k0, 1, _w0, 0.0f); _w1 = v_f32_sel_eq_i32_b(_k1, 1, _w1, 0.0f); \
        } \
        if (do_minp) { \
          _w0 = v_f32_sel_geq_f32_b(_w0, min_p, _w0, 0.0f); _w1 = v_f32_sel_geq_f32_b(_w1, min_p, _w1, 0.0f); \
        } \
        (W0) = _w0; (W1) = _w1; \
      } while (0)

    float64 kept_w = 0.0f;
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
        float64 v0, v1, w0, w1; unsigned int val0, val1;
        COMPUTE_WEIGHTS_TAIL(full_end, v0, v1, w0, w1, val0, val1);
        sum_acc += w0 + w1;
      }
      kept_w = v_f32_reduce_nolut_add(sum_acc);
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
        k_acc += v_f32_sel_geq_f32_b(v0, tau_f, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, tau_f, w1, 0.0f);
#else
        k_acc += v_f32_sel_geq_f32_b(w0, 1.0f, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, 1.0f, w1, 0.0f);
#endif
      }
      if (has_tail) {
        float64 v0, v1, w0, w1; unsigned int val0, val1;
        COMPUTE_WEIGHTS_TAIL(full_end, v0, v1, w0, w1, val0, val1);
#ifdef SAMPLE_BF16
        k_acc += v_f32_sel_geq_f32_b(v0, tau_f, w0, 0.0f) + v_f32_sel_geq_f32_b(v1, tau_f, w1, 0.0f);
#else
        k_acc += v_f32_sel_geq_f32_b(w0, 1.0f, w0, 0.0f) + v_f32_sel_geq_f32_b(w1, 1.0f, w1, 0.0f);
#endif
      }
      kept_w = v_f32_reduce_nolut_add(k_acc);
    } else {
#ifdef SAMPLE_BF16
      uint64 lo_p = do_topk ? thresh_u : min_ord_u;
      uint64 hi_p = max_ord_u;
      float64 target_mass = 0.0f;
      for (int step = 0; step < 6; ++step) {
        uint64 span = hi_p - lo_p;
        uint64 q = (span + 7u) >> 3;
        uint64 m1 = v_u32_min_b(hi_p, lo_p + q), m2 = v_u32_min_b(hi_p, lo_p + (q << 1));
        uint64 m3 = v_u32_min_b(hi_p, lo_p + q * 3u), m4 = v_u32_min_b(hi_p, lo_p + (q << 2));
        uint64 m5 = v_u32_min_b(hi_p, lo_p + q * 5u), m6 = v_u32_min_b(hi_p, lo_p + q * 6u);
        uint64 m7 = v_u32_min_b(hi_p, lo_p + q * 7u);
        float64 p1 = ord_u16_to_f32(m1), p2 = ord_u16_to_f32(m2), p3 = ord_u16_to_f32(m3);
        float64 p4 = ord_u16_to_f32(m4), p5 = ord_u16_to_f32(m5), p6 = ord_u16_to_f32(m6), p7 = ord_u16_to_f32(m7);
        float64 s0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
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
          float64 v0, v1, w0, w1; unsigned int val0, val1;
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
        if (step == 0) { float64 total_w = v_f32_reduce_nolut_add(s0); target_mass = total_w * top_p; kept_w = total_w; }
        float64 r1 = v_f32_reduce_nolut_add(a1), r2 = v_f32_reduce_nolut_add(a2), r3 = v_f32_reduce_nolut_add(a3);
        float64 r4 = v_f32_reduce_nolut_add(a4), r5 = v_f32_reduce_nolut_add(a5), r6 = v_f32_reduce_nolut_add(a6), r7 = v_f32_reduce_nolut_add(a7);
        int64 g7 = v_i32_sel_geq_f32_b(r7, target_mass, 1, 0), g6 = v_i32_sel_geq_f32_b(r6, target_mass, 1, 0);
        int64 g5 = v_i32_sel_geq_f32_b(r5, target_mass, 1, 0), g4 = v_i32_sel_geq_f32_b(r4, target_mass, 1, 0);
        int64 g3 = v_i32_sel_geq_f32_b(r3, target_mass, 1, 0), g2 = v_i32_sel_geq_f32_b(r2, target_mass, 1, 0);
        int64 g1 = v_i32_sel_geq_f32_b(r1, target_mass, 1, 0);
        uint64 nlo = v_u32_sel_eq_i32_b(g7, 1, m7, v_u32_sel_eq_i32_b(g6, 1, m6, v_u32_sel_eq_i32_b(g5, 1, m5, v_u32_sel_eq_i32_b(g4, 1, m4, v_u32_sel_eq_i32_b(g3, 1, m3, v_u32_sel_eq_i32_b(g2, 1, m2, v_u32_sel_eq_i32_b(g1, 1, m1, lo_p)))))));
        float64 nkw = v_f32_sel_eq_i32_b(g7, 1, r7, v_f32_sel_eq_i32_b(g6, 1, r6, v_f32_sel_eq_i32_b(g5, 1, r5, v_f32_sel_eq_i32_b(g4, 1, r4, v_f32_sel_eq_i32_b(g3, 1, r3, v_f32_sel_eq_i32_b(g2, 1, r2, v_f32_sel_eq_i32_b(g1, 1, r1, kept_w)))))));
        uint64 nhi = v_u32_sel_eq_i32_b(g1, 0, m1 - 1u, v_u32_sel_eq_i32_b(g2, 0, m2 - 1u, v_u32_sel_eq_i32_b(g3, 0, m3 - 1u, v_u32_sel_eq_i32_b(g4, 0, m4 - 1u, v_u32_sel_eq_i32_b(g5, 0, m5 - 1u, v_u32_sel_eq_i32_b(g6, 0, m6 - 1u, v_u32_sel_eq_i32_b(g7, 0, m7 - 1u, hi_p)))))));
        lo_p = v_u32_sel_eq_u32_b(span, 0u, lo_p, nlo);
        hi_p = v_u32_sel_eq_u32_b(span, 0u, hi_p, v_u32_max_b(nlo, nhi));
        kept_w = v_f32_sel_eq_u32_b(span, 0u, kept_w, nkw);
      }
      tau_f = ord_u16_to_f32(lo_p);
#else
      float64 lo_p = 0.0f, hi_p = 1.0f, target_mass = 0.0f;
      for (int step = 0; step < 8; ++step) {
        float64 d = (hi_p - lo_p) * 0.125f;
        float64 p1 = lo_p + d, p2 = lo_p + d * 2.0f, p3 = lo_p + d * 3.0f, p4 = lo_p + d * 4.0f;
        float64 p5 = lo_p + d * 5.0f, p6 = lo_p + d * 6.0f, p7 = lo_p + d * 7.0f;
        float64 s0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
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
          float64 v0, v1, w0, w1; unsigned int val0, val1;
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
        if (step == 0) { float64 total_w = v_f32_reduce_nolut_add(s0); target_mass = total_w * top_p; kept_w = total_w; }
        float64 r1 = v_f32_reduce_nolut_add(a1), r2 = v_f32_reduce_nolut_add(a2), r3 = v_f32_reduce_nolut_add(a3);
        float64 r4 = v_f32_reduce_nolut_add(a4), r5 = v_f32_reduce_nolut_add(a5), r6 = v_f32_reduce_nolut_add(a6), r7 = v_f32_reduce_nolut_add(a7);
        int64 g7 = v_i32_sel_geq_f32_b(r7, target_mass, 1, 0), g6 = v_i32_sel_geq_f32_b(r6, target_mass, 1, 0);
        int64 g5 = v_i32_sel_geq_f32_b(r5, target_mass, 1, 0), g4 = v_i32_sel_geq_f32_b(r4, target_mass, 1, 0);
        int64 g3 = v_i32_sel_geq_f32_b(r3, target_mass, 1, 0), g2 = v_i32_sel_geq_f32_b(r2, target_mass, 1, 0);
        int64 g1 = v_i32_sel_geq_f32_b(r1, target_mass, 1, 0);
        lo_p = v_f32_sel_eq_i32_b(g7, 1, p7, v_f32_sel_eq_i32_b(g6, 1, p6, v_f32_sel_eq_i32_b(g5, 1, p5, v_f32_sel_eq_i32_b(g4, 1, p4, v_f32_sel_eq_i32_b(g3, 1, p3, v_f32_sel_eq_i32_b(g2, 1, p2, v_f32_sel_eq_i32_b(g1, 1, p1, lo_p)))))));
        kept_w = v_f32_sel_eq_i32_b(g7, 1, r7, v_f32_sel_eq_i32_b(g6, 1, r6, v_f32_sel_eq_i32_b(g5, 1, r5, v_f32_sel_eq_i32_b(g4, 1, r4, v_f32_sel_eq_i32_b(g3, 1, r3, v_f32_sel_eq_i32_b(g2, 1, r2, v_f32_sel_eq_i32_b(g1, 1, r1, kept_w)))))));
        hi_p = v_f32_sel_eq_i32_b(g1, 0, p1, v_f32_sel_eq_i32_b(g2, 0, p2, v_f32_sel_eq_i32_b(g3, 0, p3, v_f32_sel_eq_i32_b(g4, 0, p4, v_f32_sel_eq_i32_b(g5, 0, p5, v_f32_sel_eq_i32_b(g6, 0, p6, v_f32_sel_eq_i32_b(g7, 0, p7, hi_p)))))));
      }
      tau_p = lo_p;
#endif
    }

    const float u = philox_uniform_f32(0u, seed0, seed1);
    float64 target_u = kept_w * u;
    float64 running_sum = 0.0f, win_blk_prev = 0.0f;
    int64 blk_found = 0, win_blk_base = 0, last_nz_vec = -1;
    for (int k = 0; k < 16; ++k) win_w_blk[k] = 0.0f;

    for (int blk = 0; blk < vocab_size; blk += 1024) {
      float64 blk_sum = 0.0f;
      const int blk_end = s_i32_min(vocab_size, blk + 1024);
      int j = 0;
      for (int base = blk; base < blk_end; base += 128, j += 2) {
        float64 v0, v1, w0, w1;
        if (base + 128 <= blk_end) { COMPUTE_WEIGHTS_FULL(base, v0, v1, w0, w1); }
        else { unsigned int val0, val1; COMPUTE_WEIGHTS_TAIL(base, v0, v1, w0, w1, val0, val1); }
#ifdef SAMPLE_BF16
        if (filter_by_tau) { w0 = v_f32_sel_geq_f32_b(v0, tau_f, w0, 0.0f); w1 = v_f32_sel_geq_f32_b(v1, tau_f, w1, 0.0f); }
#else
        w0 = v_f32_sel_geq_f32_b(w0, tau_p, w0, 0.0f); w1 = v_f32_sel_geq_f32_b(w1, tau_p, w1, 0.0f);
#endif
        last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w0, 0.0f, (int64)lanes + base, -1));
        last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w1, 0.0f, (int64)lanes + (base + 64), -1));
        cur_w_blk[j] = w0; cur_w_blk[j + 1] = w1; blk_sum += w0 + w1;
      }
      for (; j < 16; ++j) cur_w_blk[j] = 0.0f;
      float64 next_sum = running_sum + v_f32_reduce_nolut_add(blk_sum);
      int64 hit = v_i32_sel_eq_i32_b(blk_found, 0, v_i32_sel_grt_f32_b(next_sum, target_u, 1, 0), 0);
      win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
      win_blk_prev = v_f32_sel_eq_i32_b(hit, 1, running_sum, win_blk_prev);
      blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
      for (int k = 0; k < 16; ++k) win_w_blk[k] = v_f32_sel_eq_i32_b(hit, 1, cur_w_blk[k], win_w_blk[k]);
      running_sum = next_sum;
    }

    float64 sub_sum = win_blk_prev, win_prev = 0.0f, win_w = 0.0f;
    int64 found = 0, win_base = 0;
    for (int k = 0; k < 16; ++k) {
      float64 wk = win_w_blk[k];
      float64 nextk = sub_sum + v_f32_reduce_nolut_add(wk);
      int64 hk = v_i32_sel_eq_i32_b(found, 0, v_i32_sel_grt_f32_b(nextk, target_u, 1, 0), 0);
      win_base = v_i32_sel_eq_i32_b(hk, 1, win_blk_base + (k * 64), win_base);
      win_prev = v_f32_sel_eq_i32_b(hk, 1, sub_sum, win_prev);
      win_w = v_f32_sel_eq_i32_b(hk, 1, wk, win_w);
      found = v_i32_sel_eq_i32_b(hk, 1, 1, found);
      sub_sum = nextk;
    }
    int64 l0 = 0, l1 = 63;
    for (int b = 0; b < 6; ++b) {
      int64 mid = (l0 + l1) >> 1;
      float64 pref = v_f32_reduce_nolut_add(v_f32_sel_leq_i32_b((int64)lanes, mid, win_w, 0.0f));
      float64 cum = win_prev + pref;
      l1 = v_i32_sel_grt_f32_b(cum, target_u, mid, l1);
      l0 = v_i32_sel_leq_f32_b(cum, target_u, mid + 1, l0);
    }
    int64 last_nz = v_i32_reduce_nolut_max(last_nz_vec);
    int64 fallback_id = v_i32_sel_geq_i32_b(last_nz, 0, last_nz, argmax_vec);
    int64 sampled_id = v_i32_sel_eq_i32_b(found, 1, win_base + l0, fallback_id);
    v_i32_st_tnsr_partial(out_pos, output_ids, sampled_id, 0, 0);

    #undef APPLY_TOPK_MASK
    #undef COMPUTE_WEIGHTS_FULL
    #undef COMPUTE_WEIGHTS_TAIL
  }
}
