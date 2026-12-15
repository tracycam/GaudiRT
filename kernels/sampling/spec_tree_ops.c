// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT Gaudi2 device-side tree construction & verification primitives
// (zero host sync, zero SFU LUTs, zero L1D false sharing via st_tnsr_partial).
// Compile modes via -DTREE_OP:
//   0: build_verify_tree_i32  (constructs tree positions, retrieve links & ancestor mask)
//   1: verify_tree_greedy_i32 (greedy tree/chain verification)
//   2: verify_tree_sample_f32 (stochastic target-only & rejection-sampling tree verification)
#include "tpc_math_safe.h"

#ifndef TREE_OP
#define TREE_OP 0
#endif

static inline int udiv_small_pos(int num, int den) {
  if (den <= 1) return num;
  if ((den & (den - 1)) == 0) {
    int sh = 0;
    int t = den;
    while (t > 1) { t >>= 1; sh += 1; }
    return num >> sh;
  }
  unsigned int u = (unsigned int)num;
  unsigned int d = (unsigned int)den;
  unsigned int q = 0u, rem = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    rem = (rem << 1) | ((u >> bit) & 1u);
    if (rem >= d) {
      rem -= d;
      q |= (1u << bit);
    }
  }
  return (int)q;
}

static inline void st_i32_1(tensor t, int c0, int c1, int val) {
  v_i32_st_tnsr_partial((int5){c0, c1, 0, 0, 0}, t, (int64)val, 0, 0);
}

static inline void st_u8_1(tensor t, int c0, int c1, unsigned char val) {
  v_u8_st_tnsr_partial((int5){c0, c1, 0, 0, 0}, t, (uchar256)val, 0, 0);
}

#if TREE_OP == 0
// =============================================================================
// Op 0: build_verify_tree_i32
//   top_scores_index    : {k - 1, bs} INT32
//   parent_list         : {parent_len, bs} INT32 (ignored if has_parent_list == 0)
//   seq_lens            : {bs} INT32
//   out_positions       : {k, bs} INT32
//   out_retrieve_index  : {k, bs} INT32
//   out_retrieve_next   : {k, bs} INT32
//   out_retrieve_sib    : {k, bs} INT32
//   out_tree_mask       : {k * k, bs} UINT8 (written iff write_mask != 0)
// =============================================================================
void main(tensor top_scores_index, tensor parent_list, tensor seq_lens,
          tensor out_positions, tensor out_retrieve_index,
          tensor out_retrieve_next, tensor out_retrieve_sib,
          tensor out_tree_mask,
          int topk, int spec_steps, int k, int has_parent_list, int write_mask) {
  const int bs = get_dim_size(seq_lens, 0);
  const int parent_len = get_dim_size(parent_list, 0);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  int sel_vals[256];
  int parent_of[256];
  int ret_next[256];
  int ret_sib[256];

  for (int b = beg[0]; b < end[0]; ++b) {
    if (b >= bs) break;
    const int sl = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, seq_lens));
    const int base_idx = b * k;

    for (int i = 0; i < k; ++i) {
      parent_of[i] = -1;
      ret_next[i] = -1;
      ret_sib[i] = -1;
      st_i32_1(out_retrieve_index, i, b, base_idx + i);
    }
    for (int i = 0; i < k - 1; ++i) {
      sel_vals[i] = s_i32_ld_g(gen_addr((int5){i, b, 0, 0, 0}, top_scores_index));
    }

    // Build parent / first-child / next-sibling linked lists in descending index order
    // (exact match to upstream verify tree builder).
    for (int i = k - 1; i >= 1; --i) {
      const int parent_tb_idx = udiv_small_pos(sel_vals[i - 1], topk);
      int p_pos = 0;
      if (parent_tb_idx != 0 && has_parent_list != 0 && parent_tb_idx < parent_len) {
        const int p_tok_idx = s_i32_ld_g(gen_addr((int5){parent_tb_idx, b, 0, 0, 0}, parent_list));
        for (int pp = 0; pp < k - 1; ++pp) {
          if (sel_vals[pp] == p_tok_idx) {
            p_pos = pp + 1;
            break;
          }
        }
      }
      parent_of[i] = p_pos;
      const int prev_child = ret_next[p_pos];
      ret_next[p_pos] = i;
      if (prev_child != -1) {
        ret_sib[i] = prev_child;
      }
    }

    for (int i = 0; i < k; ++i) {
      st_i32_1(out_retrieve_next, i, b, ret_next[i]);
      st_i32_1(out_retrieve_sib, i, b, ret_sib[i]);
    }

    // Emit positions and optional [k, k] ancestor mask.
    st_i32_1(out_positions, 0, b, sl);
    if (write_mask != 0) {
      const int kk = k * k;
      for (int m = 0; m < kk; ++m) {
        st_u8_1(out_tree_mask, m, b, (unsigned char)0u);
      }
      st_u8_1(out_tree_mask, 0, b, (unsigned char)1u);
    }
    for (int i = 1; i < k; ++i) {
      int cur = i;
      int depth = 0;
      if (write_mask != 0) {
        st_u8_1(out_tree_mask, i * k + 0, b, (unsigned char)1u);
      }
      while (cur > 0 && depth < spec_steps) {
        if (write_mask != 0) {
          st_u8_1(out_tree_mask, i * k + cur, b, (unsigned char)1u);
        }
        cur = parent_of[cur];
        depth += 1;
      }
      st_i32_1(out_positions, i, b, sl + depth);
    }
  }
}

#elif TREE_OP == 1
// =============================================================================
// Op 1: verify_tree_greedy_i32
//   candidates          : {k, bs} INT32
//   retrieve_index      : {k, bs} INT32
//   retrieve_next_token : {k, bs} INT32
//   retrieve_next_sib   : {k, bs} INT32
//   target_predict      : {k, bs} INT32
//   out_predicts        : {bs * k} INT32
//   out_accept_index    : {max_accept, bs} INT32
//   out_accept_num      : {bs} INT32
// =============================================================================
void main(tensor candidates, tensor retrieve_index,
          tensor retrieve_next_token, tensor retrieve_next_sib,
          tensor target_predict,
          tensor out_predicts, tensor out_accept_index, tensor out_accept_num,
          int k, int max_accept) {
  const int bs = get_dim_size(candidates, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  for (int b = beg[0]; b < end[0]; ++b) {
    if (b >= bs) break;
    const int base = b * k;
    for (int i = 0; i < k; ++i) {
      st_i32_1(out_predicts, base + i, 0, 0);
    }
    for (int i = 0; i < max_accept; ++i) {
      st_i32_1(out_accept_index, i, b, -1);
    }

    int last_accept = s_i32_ld_g(gen_addr((int5){0, b, 0, 0, 0}, retrieve_index));
    st_i32_1(out_accept_index, 0, b, last_accept);
    int num_acc = 0;
    int cur = 0;

    for (int step = 1; step < max_accept; ++step) {
      cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_next_token));
      const int t_row = udiv_small_pos(last_accept, k);
      const int t_col = last_accept - t_row * k;
      const int t_tok = s_i32_ld_g(gen_addr((int5){t_col, t_row, 0, 0, 0}, target_predict));
      int matched = 0;
      while (cur != -1) {
        const int cand = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, candidates));
        if (cand == t_tok) {
          st_i32_1(out_predicts, last_accept, 0, t_tok);
          num_acc += 1;
          last_accept = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_index));
          st_i32_1(out_accept_index, num_acc, b, last_accept);
          matched = 1;
          break;
        }
        cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_next_sib));
      }
      if (!matched) break;
    }

    st_i32_1(out_accept_num, b, 0, num_acc);
    const int t_row = udiv_small_pos(last_accept, k);
    const int t_col = last_accept - t_row * k;
    const int final_tok = s_i32_ld_g(gen_addr((int5){t_col, t_row, 0, 0, 0}, target_predict));
    st_i32_1(out_predicts, last_accept, 0, final_tok);
  }
}

#else
// =============================================================================
// Op 2: verify_tree_sample_f32
//   candidates          : {k, bs} INT32
//   retrieve_index      : {k, bs} INT32
//   retrieve_next_token : {k, bs} INT32
//   retrieve_next_sib   : {k, bs} INT32
//   uniform_samples     : {k, bs} FP32
//   final_uniform       : {bs} FP32
//   target_probs        : {vocab, k, bs} FP32
//   draft_probs         : {vocab, dp_cols, bs} FP32 (ignored if use_rejection == 0)
//   out_predicts        : {bs * k} INT32
//   out_accept_index    : {max_accept, bs} INT32
//   out_accept_num      : {bs} INT32
// =============================================================================
void main(tensor candidates, tensor retrieve_index,
          tensor retrieve_next_token, tensor retrieve_next_sib,
          tensor uniform_samples, tensor final_uniform,
          tensor target_probs, tensor draft_probs,
          tensor out_predicts, tensor out_accept_index, tensor out_accept_num,
          int k, int max_accept, int vocab_size,
          float threshold_single, int use_rejection) {
  const int bs = get_dim_size(candidates, 1);
  const int dp_cols = get_dim_size(draft_probs, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const int full_end = vocab_size & ~127;
  const int has_tail = (full_end < vocab_size);

  int rej_toks[64];
  float64 cur_w_blk[16];
  float64 win_w_blk[16];

  #define LOAD_DIST_PAIR_FULL(BASE, COL, B_ROW, B_IDX, USE_REJ, REJ_D, N_REJ, T0, T1, W0, W1) \
    do { \
      float64 _p0 = v_f32_ld_tnsr_b((int5){(BASE), (COL), (B_ROW), 0, 0}, target_probs); \
      float64 _p1 = v_f32_ld_tnsr_b((int5){(BASE) + 64, (COL), (B_ROW), 0, 0}, target_probs); \
      (T0) = _p0; \
      (T1) = _p1; \
      float64 _w0 = _p0; \
      float64 _w1 = _p1; \
      if ((USE_REJ)) { \
        float64 _q0 = v_f32_ld_tnsr_b((int5){(BASE), (REJ_D), (B_IDX), 0, 0}, draft_probs); \
        float64 _q1 = v_f32_ld_tnsr_b((int5){(BASE) + 64, (REJ_D), (B_IDX), 0, 0}, draft_probs); \
        _w0 = v_f32_max_b(_p0 - _q0, 0.0f); \
        _w1 = v_f32_max_b(_p1 - _q1, 0.0f); \
      } else if ((N_REJ) > 0) { \
        int64 _i0 = (int64)lanes + (BASE); \
        int64 _i1 = (int64)lanes + ((BASE) + 64); \
        for (int _r = 0; _r < (N_REJ); ++_r) { \
          int _rt = rej_toks[_r]; \
          _w0 = v_f32_sel_eq_i32_b(_i0, (int64)_rt, 0.0f, _w0); \
          _w1 = v_f32_sel_eq_i32_b(_i1, (int64)_rt, 0.0f, _w1); \
        } \
      } \
      (W0) = _w0; \
      (W1) = _w1; \
    } while (0)

  #define LOAD_DIST_PAIR_TAIL(BASE, COL, B_ROW, B_IDX, USE_REJ, REJ_D, N_REJ, T0, T1, W0, W1) \
    do { \
      const int _rem0 = s_i32_min(64, vocab_size - (BASE)); \
      float64 _p0 = v_f32_ld_tnsr_partial_b((int5){(BASE), (COL), (B_ROW), 0, 0}, \
                                            target_probs, (char)(_rem0 - 1), 0); \
      float64 _p1 = 0.0f; \
      int _rem1 = 0; \
      if (vocab_size - (BASE) > 64) { \
        _rem1 = s_i32_min(64, vocab_size - (BASE) - 64); \
        _p1 = v_f32_ld_tnsr_partial_b((int5){(BASE) + 64, (COL), (B_ROW), 0, 0}, \
                                      target_probs, (char)(_rem1 - 1), 0); \
      } \
      _p0 = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem0, _p0, 0.0f); \
      _p1 = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem1, _p1, 0.0f); \
      (T0) = _p0; \
      (T1) = _p1; \
      float64 _w0 = _p0; \
      float64 _w1 = _p1; \
      if ((USE_REJ)) { \
        float64 _q0 = v_f32_ld_tnsr_partial_b((int5){(BASE), (REJ_D), (B_IDX), 0, 0}, \
                                              draft_probs, (char)(_rem0 - 1), 0); \
        _w0 = v_f32_max_b(_p0 - _q0, 0.0f); \
        if (_rem1 > 0) { \
          float64 _q1 = v_f32_ld_tnsr_partial_b((int5){(BASE) + 64, (REJ_D), (B_IDX), 0, 0}, \
                                                draft_probs, (char)(_rem1 - 1), 0); \
          _w1 = v_f32_max_b(_p1 - _q1, 0.0f); \
        } \
      } else if ((N_REJ) > 0) { \
        int64 _i0 = (int64)lanes + (BASE); \
        int64 _i1 = (int64)lanes + ((BASE) + 64); \
        for (int _r = 0; _r < (N_REJ); ++_r) { \
          int _rt = rej_toks[_r]; \
          _w0 = v_f32_sel_eq_i32_b(_i0, (int64)_rt, 0.0f, _w0); \
          _w1 = v_f32_sel_eq_i32_b(_i1, (int64)_rt, 0.0f, _w1); \
        } \
      } \
      (W0) = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem0, _w0, 0.0f); \
      (W1) = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem1, _w1, 0.0f); \
    } while (0)

  for (int b = beg[0]; b < end[0]; ++b) {
    if (b >= bs) break;
    const int base_idx = b * k;
    for (int i = 0; i < k; ++i) {
      st_i32_1(out_predicts, base_idx + i, 0, 0);
    }
    for (int i = 0; i < max_accept; ++i) {
      st_i32_1(out_accept_index, i, b, -1);
    }

    int last_accept = s_i32_ld_g(gen_addr((int5){0, b, 0, 0, 0}, retrieve_index));
    st_i32_1(out_accept_index, 0, b, last_accept);
    int num_acc = 0;
    int cur = 0;
    int has_rej = 0;
    int rej_col = 0;
    int rej_depth = 0;
    int n_rej = 0;

    for (int depth = 1; depth < max_accept; ++depth) {
      cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_next_token));
      const int t_row = udiv_small_pos(last_accept, k);
      const int t_col = last_accept - t_row * k;
      int matched = 0;
      int local_n_rej = 0;
      while (cur != -1) {
        const int tok = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, candidates));
        const float coin = s_f32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, uniform_samples));
        const float p_tok = (tok >= 0 && tok < vocab_size)
            ? s_f32_ld_g(gen_addr((int5){tok, t_col, t_row, 0, 0}, target_probs))
            : 0.0f;
        int accepted = 0;
        if (use_rejection != 0) {
          const float q_tok = (tok >= 0 && tok < vocab_size && (depth - 1) < dp_cols)
              ? s_f32_ld_g(gen_addr((int5){tok, depth - 1, b, 0, 0}, draft_probs))
              : 0.0f;
          accepted = (coin * q_tok < p_tok) ? 1 : 0;
        } else {
          accepted = (coin < p_tok * threshold_single) ? 1 : 0;
        }
        if (accepted) {
          st_i32_1(out_predicts, last_accept, 0, tok);
          num_acc += 1;
          last_accept = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_index));
          st_i32_1(out_accept_index, num_acc, b, last_accept);
          has_rej = 0;
          n_rej = 0;
          matched = 1;
          break;
        }
        has_rej = 1;
        rej_col = t_col;
        rej_depth = depth - 1;
        if (use_rejection == 0 && local_n_rej < 64) {
          rej_toks[local_n_rej++] = tok;
          n_rej = local_n_rej;
        }
        cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_next_sib));
      }
      if (!matched) break;
    }

    st_i32_1(out_accept_num, b, 0, num_acc);

    const int f_row = udiv_small_pos(last_accept, k);
    const int sample_col = last_accept - f_row * k;
    const int eff_use_rej = (has_rej && use_rejection != 0 && rej_depth < dp_cols) ? 1 : 0;
    const int eff_n_rej = (has_rej && use_rejection == 0) ? n_rej : 0;

    // Pass A: compute both rejected and fallback target mass + argmax in ONE pass (0 VRF->SRF).
    float64 sum_rej_acc = 0.0f;
    float64 sum_tgt_acc = 0.0f;
    float64 best_rej_val = -1.0f;
    int64 best_rej_idx = 0;
    float64 best_tgt_val = -1.0f;
    int64 best_tgt_idx = 0;
    for (int base = 0; base < full_end; base += 128) {
      float64 t0, t1, w0, w1;
      LOAD_DIST_PAIR_FULL(base, sample_col, f_row, b, eff_use_rej, rej_depth, eff_n_rej,
                          t0, t1, w0, w1);
      sum_rej_acc += w0 + w1;
      sum_tgt_acc += t0 + t1;
      int64 i0 = (int64)lanes + base;
      int64 i1 = (int64)lanes + (base + 64);
      int64 bri = v_i32_sel_grt_f32_b(w0, best_rej_val, i0, best_rej_idx);
      float64 brv = v_f32_max_b(best_rej_val, w0);
      best_rej_idx = v_i32_sel_grt_f32_b(w1, brv, i1, bri);
      best_rej_val = v_f32_max_b(brv, w1);
      int64 bti = v_i32_sel_grt_f32_b(t0, best_tgt_val, i0, best_tgt_idx);
      float64 btv = v_f32_max_b(best_tgt_val, t0);
      best_tgt_idx = v_i32_sel_grt_f32_b(t1, btv, i1, bti);
      best_tgt_val = v_f32_max_b(btv, t1);
    }
    if (has_tail) {
      float64 t0, t1, w0, w1;
      LOAD_DIST_PAIR_TAIL(full_end, sample_col, f_row, b, eff_use_rej, rej_depth, eff_n_rej,
                          t0, t1, w0, w1);
      sum_rej_acc += w0 + w1;
      sum_tgt_acc += t0 + t1;
      int64 i0 = (int64)lanes + full_end;
      int64 i1 = (int64)lanes + (full_end + 64);
      int64 bri = v_i32_sel_grt_f32_b(w0, best_rej_val, i0, best_rej_idx);
      float64 brv = v_f32_max_b(best_rej_val, w0);
      best_rej_idx = v_i32_sel_grt_f32_b(w1, brv, i1, bri);
      best_rej_val = v_f32_max_b(brv, w1);
      int64 bti = v_i32_sel_grt_f32_b(t0, best_tgt_val, i0, best_tgt_idx);
      float64 btv = v_f32_max_b(best_tgt_val, t0);
      best_tgt_idx = v_i32_sel_grt_f32_b(t1, btv, i1, bti);
      best_tgt_val = v_f32_max_b(btv, t1);
    }
    float64 total_rej_vec = v_f32_reduce_nolut_add(sum_rej_acc);
    float64 total_tgt_vec = v_f32_reduce_nolut_add(sum_tgt_acc);
    int64 use_fallback = (has_rej != 0)
        ? v_i32_sel_leq_f32_b(total_rej_vec, 1.0e-12f, 1, 0)
        : (int64)0;
    float64 total_vec = v_f32_sel_eq_i32_b(use_fallback, 1, total_tgt_vec, total_rej_vec);
    float64 best_val = v_f32_sel_eq_i32_b(use_fallback, 1, best_tgt_val, best_rej_val);
    int64 best_idx = v_i32_sel_eq_i32_b(use_fallback, 1, best_tgt_idx, best_rej_idx);

    float64 max_bv = v_f32_reduce_nolut_max(best_val);
    int64 argmax_vec = v_i32_reduce_nolut_min(
        v_i32_sel_eq_f32_b(best_val, max_bv, best_idx, 2147483647));

    // Pass B: 1024-token block-buffered CDF inverse sampling (0 LUTs, deterministic).
    float u = s_f32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, final_uniform));
    if (u < 0.0f) u = 0.0f;
    if (u > 1.0f - 1.0e-7f) u = 1.0f - 1.0e-7f;
    float64 target_u = total_vec * u;
    float64 running_sum = 0.0f;
    int64 blk_found = 0;
    int64 win_blk_base = 0;
    float64 win_blk_prev = 0.0f;
    int64 last_nz_vec = -1;
    for (int j = 0; j < 16; ++j) win_w_blk[j] = 0.0f;

    for (int blk = 0; blk < vocab_size; blk += 1024) {
      float64 blk_sum = 0.0f;
      const int blk_end = s_i32_min(vocab_size, blk + 1024);
      int j = 0;
      for (int base = blk; base < blk_end; base += 128, j += 2) {
        float64 t0, t1, rw0, rw1;
        if (base + 128 <= blk_end) {
          LOAD_DIST_PAIR_FULL(base, sample_col, f_row, b, eff_use_rej, rej_depth, eff_n_rej,
                              t0, t1, rw0, rw1);
        } else {
          LOAD_DIST_PAIR_TAIL(base, sample_col, f_row, b, eff_use_rej, rej_depth, eff_n_rej,
                              t0, t1, rw0, rw1);
        }
        float64 w0 = v_f32_sel_eq_i32_b(use_fallback, 1, t0, rw0);
        float64 w1 = v_f32_sel_eq_i32_b(use_fallback, 1, t1, rw1);
        last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w0, 0.0f, (int64)lanes + base, -1));
        last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w1, 0.0f, (int64)lanes + (base + 64), -1));
        cur_w_blk[j] = w0;
        cur_w_blk[j + 1] = w1;
        blk_sum += w0 + w1;
      }
      for (; j < 16; ++j) cur_w_blk[j] = 0.0f;

      float64 next_sum = running_sum + v_f32_reduce_nolut_add(blk_sum);
      int64 hit = v_i32_sel_eq_i32_b(blk_found, 0,
                                     v_i32_sel_geq_f32_b(next_sum, target_u, 1, 0), 0);
      win_blk_base = v_i32_sel_eq_i32_b(hit, 1, blk, win_blk_base);
      win_blk_prev = v_f32_sel_eq_i32_b(hit, 1, running_sum, win_blk_prev);
      blk_found = v_i32_sel_eq_i32_b(hit, 1, 1, blk_found);
      for (int j2 = 0; j2 < 16; ++j2) {
        win_w_blk[j2] = v_f32_sel_eq_i32_b(hit, 1, cur_w_blk[j2], win_w_blk[j2]);
      }
      running_sum = next_sum;
    }

    float64 sub_sum = win_blk_prev;
    int64 found = 0;
    int64 win_base = 0;
    float64 win_prev = 0.0f;
    float64 win_w = 0.0f;
    for (int j = 0; j < 16; ++j) {
      float64 wk = win_w_blk[j];
      float64 nextk = sub_sum + v_f32_reduce_nolut_add(wk);
      int64 hk = v_i32_sel_eq_i32_b(found, 0,
                                    v_i32_sel_geq_f32_b(nextk, target_u, 1, 0), 0);
      win_base = v_i32_sel_eq_i32_b(hk, 1, win_blk_base + (j * 64), win_base);
      win_prev = v_f32_sel_eq_i32_b(hk, 1, sub_sum, win_prev);
      win_w = v_f32_sel_eq_i32_b(hk, 1, wk, win_w);
      found = v_i32_sel_eq_i32_b(hk, 1, 1, found);
      sub_sum = nextk;
    }

    int64 l0 = 0, l1 = 63;
    for (int bit = 0; bit < 6; ++bit) {
      int64 mid = (l0 + l1) >> 1;
      float64 pref = v_f32_reduce_nolut_add(v_f32_sel_leq_i32_b((int64)lanes, mid, win_w, 0.0f));
      float64 cum = win_prev + pref;
      l1 = v_i32_sel_geq_f32_b(cum, target_u, mid, l1);
      l0 = v_i32_sel_less_f32_b(cum, target_u, mid + 1, l0);
    }

    int64 last_nz = v_i32_reduce_nolut_max(last_nz_vec);
    int64 fallback_id = v_i32_sel_geq_i32_b(last_nz, 0, last_nz, argmax_vec);
    int64 sampled_id = v_i32_sel_eq_i32_b(found, 1, win_base + l0, fallback_id);
    int64 final_id = v_i32_sel_leq_f32_b(
        total_vec, 0.0f, argmax_vec, v_i32_min_b(sampled_id, vocab_size - 1));
    v_i32_st_tnsr_partial((int5){last_accept, 0, 0, 0, 0}, out_predicts, final_id, 0, 0);
  }
  #undef LOAD_DIST_PAIR_FULL
  #undef LOAD_DIST_PAIR_TAIL
}
#endif
