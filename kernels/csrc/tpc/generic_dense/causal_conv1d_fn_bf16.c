// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 24-core varlen causal_conv1d_fn (128-BF16 = 256B cache-line channel blocks,
// 128-token parallel FIR chunk striping, hoisted width=4 fast loops, RMW-safe state_out).
// Never touches state_out when slot < 0 or slot == pad_slot_id.
#include "../common/tpc_math_safe.h"

static inline float128 load_f32_128(tensor src, int d0, int row_y, int ch_cnt) {
  float128 r;
  if (ch_cnt == 128) {
    r.v1 = v_f32_ld_tnsr_b((int5){d0, row_y, 0, 0, 0}, src);
    r.v2 = v_f32_ld_tnsr_b((int5){d0 + 64, row_y, 0, 0, 0}, src);
  } else {
    const int c0 = s_i32_min(64, ch_cnt) - 1;
    r.v1 = (c0 == 63) ? v_f32_ld_tnsr_b((int5){d0, row_y, 0, 0, 0}, src)
                      : v_f32_ld_tnsr_partial_b((int5){d0, row_y, 0, 0, 0}, src, (char)c0, 0);
    if (ch_cnt > 64) {
      const int c1 = ch_cnt - 64 - 1;
      r.v2 = v_f32_ld_tnsr_partial_b((int5){d0 + 64, row_y, 0, 0, 0}, src, (char)c1, 0);
    } else {
      r.v2 = 0.0f;
    }
  }
  return r;
}

static inline float128 load_x_bf16_128(tensor x, int d0, int t, int ch_cnt) {
  bfloat128 bx = (ch_cnt == 128)
                     ? v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, x)
                     : v_bf16_ld_tnsr_partial_b((int5){d0, t, 0, 0, 0}, x, (char)(ch_cnt - 1), 0);
  return convert_bfloat128_to_float128(bx, SW_LINEAR);
}

static inline void store_out_bf16_128(tensor out, int d0, int t, int ch_cnt, float64 a, float64 b) {
  bfloat128 bo = convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE);
  if (ch_cnt == 128) {
    v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, out, bo);
  } else {
    v_bf16_st_tnsr_partial((int5){d0, t, 0, 0, 0}, out, bo, (char)(ch_cnt - 1), 0);
  }
}

void main(tensor x, tensor weight_t, tensor bias, tensor query_start_loc,
          tensor cache_indices, tensor has_initial_state, tensor state_in,
          tensor state_out, tensor out, int batch_size, int has_bias,
          int apply_silu, int pad_slot_id, int num_workers) {
  const int dim = get_dim_size(x, 0);
  const int state_len = get_dim_size(state_in, 0);
  const int num_slots = get_dim_size(state_in, 2);
  const int width = get_dim_size(weight_t, 1);
  const int hist_len = width - 1;
  const int hist_off = state_len - hist_len;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();

  for (int blk = begin[0]; blk < end[0]; ++blk) {
    const int d0 = blk << 7;
    const int ch_cnt = s_i32_min(128, dim - d0);
    if (ch_cnt <= 0) continue;

    float128 bias_v = (has_bias != 0) ? load_f32_128(bias, d0, 0, ch_cnt)
                                      : (float128){(float64)0.0f, (float64)0.0f};

    if (ch_cnt == 128 && hist_len == 3) {
      // Dedicated zero-spill fast path for standard width=4 GDN layers:
      // keeps only bias_v + w0..w3 + h0..h2 (16 float64 VRF regs << 32).
      float128 w0 = load_f32_128(weight_t, d0, 0, 128);
      float128 w1 = load_f32_128(weight_t, d0, 1, 128);
      float128 w2 = load_f32_128(weight_t, d0, 2, 128);
      float128 w3 = load_f32_128(weight_t, d0, 3, 128);

      for (int w_id = begin[1]; w_id < end[1]; ++w_id) {
        int next_seq_owner = 0;
        for (int b = 0; b < batch_size; ++b) {
          const int start = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
          const int seq_end = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
          if (seq_end < 0) break;
          const int seq_len = seq_end - start;
          const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
          const int has_init = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, has_initial_state));
          const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;
          if (!valid_slot && seq_len <= 0) continue;

          const int n_seq_chunks = (seq_len > 0) ? ((seq_len + 127) >> 7) : 1;
          const int seq_owner = next_seq_owner;
          int first_cid = w_id - seq_owner;
          if (first_cid < 0) first_cid += num_workers;
          int adv = seq_owner + n_seq_chunks;
          const int nw8 = num_workers << 3;
          while (adv >= nw8) adv -= nw8;
          while (adv >= num_workers) adv -= num_workers;
          next_seq_owner = adv;

          if (!valid_slot) {
            bfloat128 zb = convert_float128_to_bfloat128((float128){0.0f, 0.0f}, SW_LINEAR | SW_RHNE);
            for (int cid = first_cid; cid < n_seq_chunks; cid += num_workers) {
              const int c_start = start + (cid << 7);
              const int c_end = s_i32_min(seq_end, c_start + 128);
              int t = c_start;
              for (; t + 1 < c_end; t += 2) {
                v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, out, zb);
                v_bf16_st_tnsr((int5){d0, t + 1, 0, 0, 0}, out, zb);
              }
              if (t < c_end) {
                v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, out, zb);
              }
            }
            continue;
          }

          if (seq_len > 0) {
            for (int cid = first_cid; cid < n_seq_chunks; cid += num_workers) {
              const int c_start = start + (cid << 7);
              const int c_end = s_i32_min(seq_end, c_start + 128);

              float128 h0 = {0.0f, 0.0f}, h1 = {0.0f, 0.0f}, h2 = {0.0f, 0.0f};
              if (cid == 0 && has_init != -2) {
                if (has_init != 0) {
                  for (int tw = 0; tw < 3; ++tw) {
                    const int s_idx = hist_off + tw;
                    float64 hva = 0.0f, hvb = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                      float v = s_bf16_ld_g(gen_addr((int5){s_idx, d0 + i, slot, 0, 0}, state_in));
                      hva = v_f32_sel_eq_i32_b(lane, i, v, hva);
                    }
                    for (int i = 64; i < 128; ++i) {
                      float v = s_bf16_ld_g(gen_addr((int5){s_idx, d0 + i, slot, 0, 0}, state_in));
                      hvb = v_f32_sel_eq_i32_b(lane, i - 64, v, hvb);
                    }
                    float128 hv = {hva, hvb};
                    if (tw == 0) h0 = hv;
                    else if (tw == 1) h1 = hv;
                    else h2 = hv;
                  }
                }
              } else {
                const int x_hist_base = c_start - 3;
                h0 = load_x_bf16_128(x, d0, x_hist_base + 0, 128);
                h1 = load_x_bf16_128(x, d0, x_hist_base + 1, 128);
                h2 = load_x_bf16_128(x, d0, x_hist_base + 2, 128);
              }

              if (apply_silu != 0) {
                for (int t = c_start; t < c_end; ++t) {
                  float128 xt = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, x), SW_LINEAR);
                  float64 aa = v_f32_mac_b(h0.v1, w0.v1, bias_v.v1, 0);
                  float64 ab = v_f32_mac_b(h0.v2, w0.v2, bias_v.v2, 0);
                  aa = v_f32_mac_b(h1.v1, w1.v1, aa, 0);
                  ab = v_f32_mac_b(h1.v2, w1.v2, ab, 0);
                  aa = v_f32_mac_b(h2.v1, w2.v1, aa, 0);
                  ab = v_f32_mac_b(h2.v2, w2.v2, ab, 0);
                  aa = v_f32_mac_b(xt.v1, w3.v1, aa, 0);
                  ab = v_f32_mac_b(xt.v2, w3.v2, ab, 0);
                  h0 = h1; h1 = h2; h2 = xt;
                  aa = aa * tpc_sigmoid_f32_safe(aa);
                  ab = ab * tpc_sigmoid_f32_safe(ab);
                  v_bf16_st_tnsr(
                      (int5){d0, t, 0, 0, 0}, out,
                      convert_float128_to_bfloat128((float128){aa, ab}, SW_LINEAR | SW_RHNE));
                }
              } else {
                for (int t = c_start; t < c_end; ++t) {
                  float128 xt = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, x), SW_LINEAR);
                  float64 aa = v_f32_mac_b(h0.v1, w0.v1, bias_v.v1, 0);
                  float64 ab = v_f32_mac_b(h0.v2, w0.v2, bias_v.v2, 0);
                  aa = v_f32_mac_b(h1.v1, w1.v1, aa, 0);
                  ab = v_f32_mac_b(h1.v2, w1.v2, ab, 0);
                  aa = v_f32_mac_b(h2.v1, w2.v1, aa, 0);
                  ab = v_f32_mac_b(h2.v2, w2.v2, ab, 0);
                  aa = v_f32_mac_b(xt.v1, w3.v1, aa, 0);
                  ab = v_f32_mac_b(xt.v2, w3.v2, ab, 0);
                  h0 = h1; h1 = h2; h2 = xt;
                  v_bf16_st_tnsr(
                      (int5){d0, t, 0, 0, 0}, out,
                      convert_float128_to_bfloat128((float128){aa, ab}, SW_LINEAR | SW_RHNE));
                }
              }
            }
          }

          if (w_id == seq_owner && state_len > 0) {
            if (seq_len >= state_len || has_init == -2) {
              const int x_base = seq_end - state_len;
              for (int i = 0; i < 128; ++i) {
                const int ch = d0 + i;
                for (int s = 0; s < state_len; ++s) {
                  bf16 xv = (bf16)s_bf16_ld_g(gen_addr((int5){ch, x_base + s, 0, 0, 0}, x));
                  s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), xv);
                }
              }
            } else if (seq_len > 0) {
              const int old_keep = state_len - seq_len;
              for (int i = 0; i < 128; ++i) {
                const int ch = d0 + i;
                for (int s = 0; s < old_keep; ++s) {
                  bf16 ov = (has_init != 0)
                                ? (bf16)s_bf16_ld_g(
                                      gen_addr((int5){s + seq_len, ch, slot, 0, 0}, state_in))
                                : (bf16)0.0f;
                  s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), ov);
                }
                for (int s = 0; s < seq_len; ++s) {
                  bf16 xv = (bf16)s_bf16_ld_g(gen_addr((int5){ch, start + s, 0, 0, 0}, x));
                  s_bf16_st_g(gen_addr((int5){old_keep + s, ch, slot, 0, 0}, state_out), xv);
                }
              }
            } else if (has_init == 0) {
              for (int i = 0; i < 128; ++i) {
                const int ch = d0 + i;
                for (int s = 0; s < state_len; ++s) {
                  s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), (bf16)0.0f);
                }
              }
            }
          }
        }
      }
      continue;
    }

    float128 w0 = (width > 0) ? load_f32_128(weight_t, d0, 0, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w1 = (width > 1) ? load_f32_128(weight_t, d0, 1, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w2 = (width > 2) ? load_f32_128(weight_t, d0, 2, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w3 = (width > 3) ? load_f32_128(weight_t, d0, 3, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w4 = (width > 4) ? load_f32_128(weight_t, d0, 4, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w5 = (width > 5) ? load_f32_128(weight_t, d0, 5, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w6 = (width > 6) ? load_f32_128(weight_t, d0, 6, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w7 = (width > 7) ? load_f32_128(weight_t, d0, 7, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w8 = (width > 8) ? load_f32_128(weight_t, d0, 8, ch_cnt) : (float128){0.0f, 0.0f};
    float128 w9 = (width > 9) ? load_f32_128(weight_t, d0, 9, ch_cnt) : (float128){0.0f, 0.0f};

    for (int w_id = begin[1]; w_id < end[1]; ++w_id) {
      int next_seq_owner = 0;
      for (int b = 0; b < batch_size; ++b) {
        const int start = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
        const int seq_end = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
        if (seq_end < 0) break;
        const int seq_len = seq_end - start;
        const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
        const int has_init = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, has_initial_state));
        const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;
        if (!valid_slot && seq_len <= 0) continue;

        const int n_seq_chunks = (seq_len > 0) ? ((seq_len + 127) >> 7) : 1;
        const int seq_owner = next_seq_owner;
        int first_cid = w_id - seq_owner;
        if (first_cid < 0) first_cid += num_workers;
        int adv = seq_owner + n_seq_chunks;
        const int nw8 = num_workers << 3;
        while (adv >= nw8) adv -= nw8;
        while (adv >= num_workers) adv -= num_workers;
        next_seq_owner = adv;

        if (!valid_slot) {
          bfloat128 zb = convert_float128_to_bfloat128((float128){0.0f, 0.0f}, SW_LINEAR | SW_RHNE);
          const char cnt = (char)(ch_cnt - 1);
          for (int cid = first_cid; cid < n_seq_chunks; cid += num_workers) {
            const int c_start = start + (cid << 7);
            const int c_end = s_i32_min(seq_end, c_start + 128);
            int t = c_start;
            for (; t + 1 < c_end; t += 2) {
              if (ch_cnt == 128) {
                v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, out, zb);
                v_bf16_st_tnsr((int5){d0, t + 1, 0, 0, 0}, out, zb);
              } else {
                v_bf16_st_tnsr_partial((int5){d0, t, 0, 0, 0}, out, zb, cnt, 0);
                v_bf16_st_tnsr_partial((int5){d0, t + 1, 0, 0, 0}, out, zb, cnt, 0);
              }
            }
            if (t < c_end) {
              if (ch_cnt == 128) {
                v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, out, zb);
              } else {
                v_bf16_st_tnsr_partial((int5){d0, t, 0, 0, 0}, out, zb, cnt, 0);
              }
            }
          }
          continue;
        }

        if (seq_len > 0) {
          for (int cid = first_cid; cid < n_seq_chunks; cid += num_workers) {
            const int c_start = start + (cid << 7);
            const int c_end = s_i32_min(seq_end, c_start + 128);

            float128 h0 = {0.0f, 0.0f}, h1 = {0.0f, 0.0f}, h2 = {0.0f, 0.0f}, h3 = {0.0f, 0.0f};
            float128 h4 = {0.0f, 0.0f}, h5 = {0.0f, 0.0f}, h6 = {0.0f, 0.0f}, h7 = {0.0f, 0.0f};
            float128 h8 = {0.0f, 0.0f};

            if (cid == 0 && has_init != -2) {
              if (has_init != 0) {
                const int n0 = s_i32_min(64, ch_cnt);
                for (int tw = 0; tw < hist_len; ++tw) {
                  const int s_idx = hist_off + tw;
                  float64 hva = 0.0f, hvb = 0.0f;
                  for (int i = 0; i < n0; ++i) {
                    float v = s_bf16_ld_g(gen_addr((int5){s_idx, d0 + i, slot, 0, 0}, state_in));
                    hva = v_f32_sel_eq_i32_b(lane, i, v, hva);
                  }
                  for (int i = 64; i < ch_cnt; ++i) {
                    float v = s_bf16_ld_g(gen_addr((int5){s_idx, d0 + i, slot, 0, 0}, state_in));
                    hvb = v_f32_sel_eq_i32_b(lane, i - 64, v, hvb);
                  }
                  float128 hv = {hva, hvb};
                  if (tw == 0) h0 = hv;
                  else if (tw == 1) h1 = hv;
                  else if (tw == 2) h2 = hv;
                  else if (tw == 3) h3 = hv;
                  else if (tw == 4) h4 = hv;
                  else if (tw == 5) h5 = hv;
                  else if (tw == 6) h6 = hv;
                  else if (tw == 7) h7 = hv;
                  else if (tw == 8) h8 = hv;
                }
              }
            } else {
              const int x_hist_base = c_start - hist_len;
              if (hist_len > 0) h0 = load_x_bf16_128(x, d0, x_hist_base + 0, ch_cnt);
              if (hist_len > 1) h1 = load_x_bf16_128(x, d0, x_hist_base + 1, ch_cnt);
              if (hist_len > 2) h2 = load_x_bf16_128(x, d0, x_hist_base + 2, ch_cnt);
              if (hist_len > 3) h3 = load_x_bf16_128(x, d0, x_hist_base + 3, ch_cnt);
              if (hist_len > 4) h4 = load_x_bf16_128(x, d0, x_hist_base + 4, ch_cnt);
              if (hist_len > 5) h5 = load_x_bf16_128(x, d0, x_hist_base + 5, ch_cnt);
              if (hist_len > 6) h6 = load_x_bf16_128(x, d0, x_hist_base + 6, ch_cnt);
              if (hist_len > 7) h7 = load_x_bf16_128(x, d0, x_hist_base + 7, ch_cnt);
              if (hist_len > 8) h8 = load_x_bf16_128(x, d0, x_hist_base + 8, ch_cnt);
            }

            float128 w_cur = (width == 1) ? w0 : (width == 2) ? w1 : (width == 3) ? w2
                           : (width == 4) ? w3 : (width == 5) ? w4 : (width == 6) ? w5
                           : (width == 7) ? w6 : (width == 8) ? w7 : (width == 9) ? w8 : w9;
            for (int t = c_start; t < c_end; ++t) {
              float128 xt = load_x_bf16_128(x, d0, t, ch_cnt);
              float64 aa = bias_v.v1, ab = bias_v.v2;
              if (hist_len > 0) { aa = v_f32_mac_b(h0.v1, w0.v1, aa, 0); ab = v_f32_mac_b(h0.v2, w0.v2, ab, 0); }
              if (hist_len > 1) { aa = v_f32_mac_b(h1.v1, w1.v1, aa, 0); ab = v_f32_mac_b(h1.v2, w1.v2, ab, 0); }
              if (hist_len > 2) { aa = v_f32_mac_b(h2.v1, w2.v1, aa, 0); ab = v_f32_mac_b(h2.v2, w2.v2, ab, 0); }
              if (hist_len > 3) { aa = v_f32_mac_b(h3.v1, w3.v1, aa, 0); ab = v_f32_mac_b(h3.v2, w3.v2, ab, 0); }
              if (hist_len > 4) { aa = v_f32_mac_b(h4.v1, w4.v1, aa, 0); ab = v_f32_mac_b(h4.v2, w4.v2, ab, 0); }
              if (hist_len > 5) { aa = v_f32_mac_b(h5.v1, w5.v1, aa, 0); ab = v_f32_mac_b(h5.v2, w5.v2, ab, 0); }
              if (hist_len > 6) { aa = v_f32_mac_b(h6.v1, w6.v1, aa, 0); ab = v_f32_mac_b(h6.v2, w6.v2, ab, 0); }
              if (hist_len > 7) { aa = v_f32_mac_b(h7.v1, w7.v1, aa, 0); ab = v_f32_mac_b(h7.v2, w7.v2, ab, 0); }
              if (hist_len > 8) { aa = v_f32_mac_b(h8.v1, w8.v1, aa, 0); ab = v_f32_mac_b(h8.v2, w8.v2, ab, 0); }
              aa = v_f32_mac_b(xt.v1, w_cur.v1, aa, 0);
              ab = v_f32_mac_b(xt.v2, w_cur.v2, ab, 0);
              if (hist_len == 1) { h0 = xt; }
              else if (hist_len == 2) { h0 = h1; h1 = xt; }
              else if (hist_len == 3) { h0 = h1; h1 = h2; h2 = xt; }
              else if (hist_len == 4) { h0 = h1; h1 = h2; h2 = h3; h3 = xt; }
              else if (hist_len == 5) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = xt; }
              else if (hist_len == 6) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = xt; }
              else if (hist_len == 7) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = xt; }
              else if (hist_len == 8) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = xt; }
              else if (hist_len >= 9) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xt; }

              if (apply_silu != 0) {
                aa = aa * tpc_sigmoid_f32_safe(aa);
                if (ch_cnt > 64) ab = ab * tpc_sigmoid_f32_safe(ab);
              }
              store_out_bf16_128(out, d0, t, ch_cnt, aa, ab);
            }
          }
        }

        // Only seq_owner persists final state_len taps into state_out (zero cross-worker RMW hazard).
        if (w_id == seq_owner && state_len > 0) {
          if (seq_len >= state_len || has_init == -2) {
            const int x_base = seq_end - state_len;
            for (int i = 0; i < ch_cnt; ++i) {
              const int ch = d0 + i;
              for (int s = 0; s < state_len; ++s) {
                bf16 xv = (bf16)s_bf16_ld_g(gen_addr((int5){ch, x_base + s, 0, 0, 0}, x));
                s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), xv);
              }
            }
          } else if (seq_len > 0) {
            const int old_keep = state_len - seq_len;
            for (int i = 0; i < ch_cnt; ++i) {
              const int ch = d0 + i;
              for (int s = 0; s < old_keep; ++s) {
                bf16 ov = (has_init != 0)
                              ? (bf16)s_bf16_ld_g(
                                    gen_addr((int5){s + seq_len, ch, slot, 0, 0}, state_in))
                              : (bf16)0.0f;
                s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), ov);
              }
              for (int s = 0; s < seq_len; ++s) {
                bf16 xv = (bf16)s_bf16_ld_g(gen_addr((int5){ch, start + s, 0, 0, 0}, x));
                s_bf16_st_g(gen_addr((int5){old_keep + s, ch, slot, 0, 0}, state_out), xv);
              }
            }
          } else if (has_init == 0) {
            for (int i = 0; i < ch_cnt; ++i) {
              const int ch = d0 + i;
              for (int s = 0; s < state_len; ++s) {
                s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), (bf16)0.0f);
              }
            }
          }
        }
      }
    }
  }
}
