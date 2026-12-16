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
//   Exact device implementation of both:
//     (a) Target-only tree speculative sampling (`use_rejection == 0`):
//         Per-level cumulative sibling target probability `prob_acc`, parent-indexed
//         shared `coin = uniform_samples[b, cur_row]`, accept iff
//         `p_tok > 0 && (coin * eff_thresh_acc < prob_acc || p_tok >= threshold_single)`.
//         Final bonus/residual distribution at `(b, cur_row)` subtracts optional
//         `draft_probs[b, cur_row]` (when `num_acc < max_accept - 1`) and zeroes all
//         rejected child tokens, then samples via strict `cum > u` CDF inversion.
//     (b) Classic chain rejection sampling (`use_rejection != 0`):
//         Step `s = 1 .. max_accept - 1` uses `coin = uniform_samples[b, s - 1]`,
//         accepts iff `0 < q <= 1 && coin * q < p`, then samples final residual
//         `max(p - q_safe, 0)` (or pure `p` on all-accepted bonus) via strict `cum > u`.
//
//   candidates          : {k, bs} INT32
//   retrieve_index      : {k, bs} INT32
//   retrieve_next_token : {k, bs} INT32
//   retrieve_next_sib   : {k, bs} INT32
//   uniform_samples     : {k, bs} FP32
//   final_uniform       : {bs} FP32
//   target_probs        : {vocab, k, bs} FP32
//   draft_probs         : {vocab, dp_cols, bs} FP32 (ignored if has_draft_probs == 0)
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
          float threshold_single, float threshold_acc,
          int use_rejection, int has_draft_probs) {
  const int bs = get_dim_size(candidates, 1);
  const int dp_cols = get_dim_size(draft_probs, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const int full_end = vocab_size & ~127;
  const int has_tail = (full_end < vocab_size);
  const float eff_thresh_acc = (threshold_acc > 1.0e-9f) ? threshold_acc : 1.0e-9f;

  int rej_toks[128];
  float64 cur_w_blk[16];
  float64 win_w_blk[16];

  #define SANITIZE_Q_VEC(Q) \
    v_f32_sel_leq_f32_b((Q), 1.0f, v_f32_sel_geq_f32_b((Q), 0.0f, (Q), 0.0f), 0.0f)

  #define LOAD_DIST_PAIR_FULL(BASE, COL, B_IDX, SUB_DP, USE_REJ, N_REJ, FIRST_REJ, W0, W1) \
    do { \
      float64 _p0 = v_f32_ld_tnsr_b((int5){(BASE), (COL), (B_IDX), 0, 0}, target_probs); \
      float64 _p1 = v_f32_ld_tnsr_b((int5){(BASE) + 64, (COL), (B_IDX), 0, 0}, target_probs); \
      float64 _w0 = _p0; \
      float64 _w1 = _p1; \
      if ((SUB_DP)) { \
        float64 _q0 = v_f32_ld_tnsr_b((int5){(BASE), (COL), (B_IDX), 0, 0}, draft_probs); \
        float64 _q1 = v_f32_ld_tnsr_b((int5){(BASE) + 64, (COL), (B_IDX), 0, 0}, draft_probs); \
        if ((USE_REJ)) { \
          _q0 = SANITIZE_Q_VEC(_q0); \
          _q1 = SANITIZE_Q_VEC(_q1); \
        } \
        _w0 = v_f32_max_b(_p0 - _q0, 0.0f); \
        _w1 = v_f32_max_b(_p1 - _q1, 0.0f); \
      } \
      if ((N_REJ) > 0) { \
        int64 _i0 = (int64)lanes + (BASE); \
        int64 _i1 = (int64)lanes + ((BASE) + 64); \
        if ((N_REJ) <= 128) { \
          for (int _r = 0; _r < (N_REJ); ++_r) { \
            int _rt = rej_toks[_r]; \
            _w0 = v_f32_sel_eq_i32_b(_i0, (int64)_rt, 0.0f, _w0); \
            _w1 = v_f32_sel_eq_i32_b(_i1, (int64)_rt, 0.0f, _w1); \
          } \
        } else { \
          int _ch = (FIRST_REJ); \
          while (_ch != -1) { \
            int _rt = s_i32_ld_g(gen_addr((int5){_ch, (B_IDX), 0, 0, 0}, candidates)); \
            _w0 = v_f32_sel_eq_i32_b(_i0, (int64)_rt, 0.0f, _w0); \
            _w1 = v_f32_sel_eq_i32_b(_i1, (int64)_rt, 0.0f, _w1); \
            _ch = s_i32_ld_g(gen_addr((int5){_ch, (B_IDX), 0, 0, 0}, retrieve_next_sib)); \
          } \
        } \
      } \
      (W0) = v_f32_max_b(_w0, 0.0f); \
      (W1) = v_f32_max_b(_w1, 0.0f); \
    } while (0)

  #define LOAD_DIST_PAIR_TAIL(BASE, COL, B_IDX, SUB_DP, USE_REJ, N_REJ, FIRST_REJ, W0, W1) \
    do { \
      const int _rem0 = s_i32_min(64, vocab_size - (BASE)); \
      float64 _p0 = v_f32_ld_tnsr_partial_b((int5){(BASE), (COL), (B_IDX), 0, 0}, \
                                            target_probs, (char)(_rem0 - 1), 0); \
      float64 _p1 = 0.0f; \
      int _rem1 = 0; \
      if (vocab_size - (BASE) > 64) { \
        _rem1 = s_i32_min(64, vocab_size - (BASE) - 64); \
        _p1 = v_f32_ld_tnsr_partial_b((int5){(BASE) + 64, (COL), (B_IDX), 0, 0}, \
                                      target_probs, (char)(_rem1 - 1), 0); \
      } \
      _p0 = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem0, _p0, 0.0f); \
      _p1 = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem1, _p1, 0.0f); \
      float64 _w0 = _p0; \
      float64 _w1 = _p1; \
      if ((SUB_DP)) { \
        float64 _q0 = v_f32_ld_tnsr_partial_b((int5){(BASE), (COL), (B_IDX), 0, 0}, \
                                              draft_probs, (char)(_rem0 - 1), 0); \
        if ((USE_REJ)) _q0 = SANITIZE_Q_VEC(_q0); \
        _w0 = v_f32_max_b(_p0 - _q0, 0.0f); \
        if (_rem1 > 0) { \
          float64 _q1 = v_f32_ld_tnsr_partial_b((int5){(BASE) + 64, (COL), (B_IDX), 0, 0}, \
                                                draft_probs, (char)(_rem1 - 1), 0); \
          if ((USE_REJ)) _q1 = SANITIZE_Q_VEC(_q1); \
          _w1 = v_f32_max_b(_p1 - _q1, 0.0f); \
        } \
      } \
      if ((N_REJ) > 0) { \
        int64 _i0 = (int64)lanes + (BASE); \
        int64 _i1 = (int64)lanes + ((BASE) + 64); \
        if ((N_REJ) <= 128) { \
          for (int _r = 0; _r < (N_REJ); ++_r) { \
            int _rt = rej_toks[_r]; \
            _w0 = v_f32_sel_eq_i32_b(_i0, (int64)_rt, 0.0f, _w0); \
            _w1 = v_f32_sel_eq_i32_b(_i1, (int64)_rt, 0.0f, _w1); \
          } \
        } else { \
          int _ch = (FIRST_REJ); \
          while (_ch != -1) { \
            int _rt = s_i32_ld_g(gen_addr((int5){_ch, (B_IDX), 0, 0, 0}, candidates)); \
            _w0 = v_f32_sel_eq_i32_b(_i0, (int64)_rt, 0.0f, _w0); \
            _w1 = v_f32_sel_eq_i32_b(_i1, (int64)_rt, 0.0f, _w1); \
            _ch = s_i32_ld_g(gen_addr((int5){_ch, (B_IDX), 0, 0, 0}, retrieve_next_sib)); \
          } \
        } \
      } \
      (W0) = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem0, v_f32_max_b(_w0, 0.0f), 0.0f); \
      (W1) = v_f32_sel_less_u32_b(lanes, (unsigned int)_rem1, v_f32_max_b(_w1, 0.0f), 0.0f); \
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
    int cur_row = 0;
    int n_rej = 0;
    int first_rejected = -1;

    if (use_rejection != 0) {
      // Classic chain rejection sampling: step 1..max_accept-1, coin indexed by (step - 1).
      const int max_step = (max_accept < k) ? max_accept : k;
      for (int step = 1; step < max_step; ++step) {
        const int tok = s_i32_ld_g(gen_addr((int5){step, b, 0, 0, 0}, candidates));
        const float coin = s_f32_ld_g(gen_addr((int5){step - 1, b, 0, 0, 0}, uniform_samples));
        const float p_tok = (tok >= 0 && tok < vocab_size)
            ? s_f32_ld_g(gen_addr((int5){tok, cur_row, b, 0, 0}, target_probs))
            : 0.0f;
        const float q_tok = (has_draft_probs != 0 && tok >= 0 && tok < vocab_size && cur_row < dp_cols)
            ? s_f32_ld_g(gen_addr((int5){tok, cur_row, b, 0, 0}, draft_probs))
            : 0.0f;
        const int q_is_prob = (q_tok > 0.0f && q_tok <= 1.0f) ? 1 : 0;
        if (q_is_prob && (coin * q_tok < p_tok)) {
          st_i32_1(out_predicts, last_accept, 0, tok);
          num_acc += 1;
          cur_row = step;
          last_accept = s_i32_ld_g(gen_addr((int5){step, b, 0, 0, 0}, retrieve_index));
          st_i32_1(out_accept_index, num_acc, b, last_accept);
        } else {
          break;
        }
      }
    } else {
      // Target-only tree speculative sampling: parent-shared `coin`, cumulative `prob_acc`.
      float prob_acc = 0.0f;
      float coin = s_f32_ld_g(gen_addr((int5){0, b, 0, 0, 0}, uniform_samples));
      int cur = 0;
      for (int depth = 1; depth < max_accept; ++depth) {
        cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_next_token));
        const int level_first = cur;
        int local_n_rej = 0;
        while (cur != -1) {
          const int draft_idx = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_index));
          const int tok = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, candidates));
          const float p_tok = (tok >= 0 && tok < vocab_size)
              ? s_f32_ld_g(gen_addr((int5){tok, cur_row, b, 0, 0}, target_probs))
              : 0.0f;
          prob_acc += p_tok;
          const int has_mass = (p_tok > 0.0f) ? 1 : 0;
          if (has_mass && ((coin * eff_thresh_acc < prob_acc) || (p_tok >= threshold_single))) {
            prob_acc = 0.0f;
            cur_row = cur;
            coin = s_f32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, uniform_samples));
            st_i32_1(out_predicts, last_accept, 0, tok);
            num_acc += 1;
            st_i32_1(out_accept_index, num_acc, b, draft_idx);
            last_accept = draft_idx;
            n_rej = 0;
            first_rejected = -1;
            break;
          } else {
            if (local_n_rej < 128) {
              rej_toks[local_n_rej] = tok;
            }
            local_n_rej += 1;
            n_rej = local_n_rej;
            first_rejected = level_first;
            cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, retrieve_next_sib));
          }
        }
        if (cur == -1) break;
      }
    }

    st_i32_1(out_accept_num, b, 0, num_acc);

    const int use_draft = (num_acc != max_accept - 1) ? 1 : 0;
    const int eff_sub_dp = (use_draft && has_draft_probs != 0 && cur_row < dp_cols) ? 1 : 0;
    const int eff_n_rej = (use_draft && use_rejection == 0) ? n_rej : 0;
    const int eff_first_rej = (eff_n_rej > 0) ? first_rejected : -1;

    // Pass A: compute residual normalization mass and last positive-weight vocab index.
    float64 sum_acc = 0.0f;
    int64 last_nz_vec = -1;
    for (int base = 0; base < full_end; base += 128) {
      float64 w0, w1;
      LOAD_DIST_PAIR_FULL(base, cur_row, b, eff_sub_dp, use_rejection,
                          eff_n_rej, eff_first_rej, w0, w1);
      sum_acc += w0 + w1;
      last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w0, 0.0f, (int64)lanes + base, -1));
      last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w1, 0.0f, (int64)lanes + (base + 64), -1));
    }
    if (has_tail) {
      float64 w0, w1;
      LOAD_DIST_PAIR_TAIL(full_end, cur_row, b, eff_sub_dp, use_rejection,
                          eff_n_rej, eff_first_rej, w0, w1);
      sum_acc += w0 + w1;
      last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w0, 0.0f, (int64)lanes + full_end, -1));
      last_nz_vec = v_i32_max_b(last_nz_vec, v_i32_sel_grt_f32_b(w1, 0.0f, (int64)lanes + (full_end + 64), -1));
    }
    float64 total_vec = v_f32_reduce_nolut_add(sum_acc);

    // Pass B: 1024-token block-buffered strict `cum > u` CDF inversion (0 LUTs, deterministic).
    const float u = s_f32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, final_uniform));
    float64 target_u = total_vec * u;
    float64 running_sum = 0.0f;
    int64 blk_found = 0;
    int64 win_blk_base = 0;
    float64 win_blk_prev = 0.0f;
    for (int j = 0; j < 16; ++j) win_w_blk[j] = 0.0f;

    for (int blk = 0; blk < vocab_size; blk += 1024) {
      float64 blk_sum = 0.0f;
      const int blk_end = s_i32_min(vocab_size, blk + 1024);
      int j = 0;
      for (int base = blk; base < blk_end; base += 128, j += 2) {
        float64 w0, w1;
        if (base + 128 <= blk_end) {
          LOAD_DIST_PAIR_FULL(base, cur_row, b, eff_sub_dp, use_rejection,
                              eff_n_rej, eff_first_rej, w0, w1);
        } else {
          LOAD_DIST_PAIR_TAIL(base, cur_row, b, eff_sub_dp, use_rejection,
                              eff_n_rej, eff_first_rej, w0, w1);
        }
        cur_w_blk[j] = w0;
        cur_w_blk[j + 1] = w1;
        blk_sum += w0 + w1;
      }
      for (; j < 16; ++j) cur_w_blk[j] = 0.0f;

      float64 next_sum = running_sum + v_f32_reduce_nolut_add(blk_sum);
      int64 hit = v_i32_sel_eq_i32_b(blk_found, 0,
                                     v_i32_sel_grt_f32_b(next_sum, target_u, 1, 0), 0);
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
                                    v_i32_sel_grt_f32_b(nextk, target_u, 1, 0), 0);
      win_base = v_i32_sel_eq_i32_b(hk, 1, win_blk_base + (j * 64), win_base);
      win_prev = v_f32_sel_eq_i32_b(hk, 1, sub_sum, win_prev);
      win_w = v_f32_sel_eq_i32_b(hk, 1, wk, win_w);
      found = v_i32_sel_eq_i32_b(hk, 1, 1, found);
      sub_sum = nextk;
    }

    // Strict `cum > target_u` binary search guarantees the selected lane has `win_w[lane] > 0`.
    int64 l0 = 0, l1 = 63;
    for (int bit = 0; bit < 6; ++bit) {
      int64 mid = (l0 + l1) >> 1;
      float64 pref = v_f32_reduce_nolut_add(v_f32_sel_leq_i32_b((int64)lanes, mid, win_w, 0.0f));
      float64 cum = win_prev + pref;
      l1 = v_i32_sel_grt_f32_b(cum, target_u, mid, l1);
      l0 = v_i32_sel_leq_f32_b(cum, target_u, mid + 1, l0);
    }

    int64 last_nz = v_i32_reduce_nolut_max(last_nz_vec);
    int64 fallback_id = v_i32_sel_geq_i32_b(last_nz, 0, last_nz, vocab_size - 1);
    int64 sampled_id = v_i32_sel_eq_i32_b(found, 1, win_base + l0, fallback_id);
    int64 final_id = v_i32_min_b(sampled_id, vocab_size - 1);
    v_i32_st_tnsr_partial((int5){last_accept, 0, 0, 0, 0}, out_predicts, final_id, 0, 0);
  }
  #undef SANITIZE_Q_VEC
  #undef LOAD_DIST_PAIR_FULL
  #undef LOAD_DIST_PAIR_TAIL
}
#endif
