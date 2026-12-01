// SPDX-License-Identifier: Apache-2.0
// Chunkwise WY Pass 5 (C = 64): B_V = 8 single-pass VRF inter-chunk state scan with 256B
// coalesced tensor loads (0 HBM workspace tensors).
#include "gdn_recurrent_common.h"

static inline float128 load_vec128_f32(tensor src, int row_i, int bc, int K) {
  float128 res;
  if (K == 128) {
    res.v1 = v_f32_ld_tnsr_b((int5){0, row_i, bc, 0, 0}, src);
    res.v2 = v_f32_ld_tnsr_b((int5){64, row_i, bc, 0, 0}, src);
  } else {
    const int c0 = s_i32_min(64, K) - 1;
    res.v1 = (c0 == 63) ? v_f32_ld_tnsr_b((int5){0, row_i, bc, 0, 0}, src)
                        : v_f32_ld_tnsr_partial_b((int5){0, row_i, bc, 0, 0}, src, (char)c0, 0);
    if (K > 64) {
      const int c1 = K - 64 - 1;
      res.v2 = v_f32_ld_tnsr_partial_b((int5){64, row_i, bc, 0, 0}, src, (char)c1, 0);
    } else {
      res.v2 = 0.0f;
    }
  }
  return res;
}

void main(tensor q_eff_f32, tensor w_f32, tensor k_tilde, tensor u_f32, tensor o_intra_f32,
          tensor gate_meta, tensor query_start_loc, tensor cache_indices,
          tensor has_initial_state, tensor ssm_in,
          tensor ssm_out, tensor out,
          int batch_size, int pad_slot_id, int n_chunks) {
  const int K = get_dim_size(q_eff_f32, 0);
  const int V = get_dim_size(out, 0);
  const int HV = get_dim_size(out, 1);
  const int num_slots = get_dim_size(ssm_in, 3);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();

  for (int hv = begin[1]; hv < end[1]; ++hv) {
    if (hv >= HV) continue;
    for (int vb = begin[0]; vb < end[0]; ++vb) {
      const int v0 = vb << 3;
      const int v_cnt = s_i32_min(8, V - v0);
      if (v_cnt <= 0) continue;
      const char out_cnt = (char)(v_cnt - 1);

      float64 h0a = 0.0f, h0b = 0.0f;
      float64 h1a = 0.0f, h1b = 0.0f;
      float64 h2a = 0.0f, h2b = 0.0f;
      float64 h3a = 0.0f, h3b = 0.0f;
      float64 h4a = 0.0f, h4b = 0.0f;
      float64 h5a = 0.0f, h5b = 0.0f;
      float64 h6a = 0.0f, h6b = 0.0f;
      float64 h7a = 0.0f, h7b = 0.0f;

      for (int b = 0; b < batch_size; ++b) {
        const int start = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
        const int seq_end = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
        if (seq_end < 0) break;
        const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
        const int has_init = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, has_initial_state));
        const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;

        if (!valid_slot) {
          float128 z = {(float64)0.0f, (float64)0.0f};
          bfloat128 bz = convert_float128_to_bfloat128(z, SW_LINEAR | SW_RHNE);
          for (int t = start; t < seq_end; ++t) {
            v_bf16_st_tnsr_partial((int5){v0, hv, t, 0, 0}, out, bz, out_cnt, 0);
          }
          continue;
        }

        if (start >= seq_end) {
          if (has_init == 0) {
            for (int r = 0; r < v_cnt; ++r) {
              store_state_row_128(ssm_out, v0 + r, hv, slot, K, 0.0f, 0.0f);
            }
          }
          continue;
        }

        // has_init == -2 continues directly from the previous segment's VRF state
        // (in-kernel mid-extend Mamba checkpoint split with zero extra HBM read).
        if (has_init != -2) {
          h0a = 0.0f; h0b = 0.0f;
          h1a = 0.0f; h1b = 0.0f;
          h2a = 0.0f; h2b = 0.0f;
          h3a = 0.0f; h3b = 0.0f;
          h4a = 0.0f; h4b = 0.0f;
          h5a = 0.0f; h5b = 0.0f;
          h6a = 0.0f; h6b = 0.0f;
          h7a = 0.0f; h7b = 0.0f;
          GDN_LOAD_INIT_STATE_8ROWS();
          if (K < 64) {
            h0a = v_f32_sel_less_i32_b(lane, K, h0a, 0.0f);
            h1a = v_f32_sel_less_i32_b(lane, K, h1a, 0.0f);
            h2a = v_f32_sel_less_i32_b(lane, K, h2a, 0.0f);
            h3a = v_f32_sel_less_i32_b(lane, K, h3a, 0.0f);
            h4a = v_f32_sel_less_i32_b(lane, K, h4a, 0.0f);
            h5a = v_f32_sel_less_i32_b(lane, K, h5a, 0.0f);
            h6a = v_f32_sel_less_i32_b(lane, K, h6a, 0.0f);
            h7a = v_f32_sel_less_i32_b(lane, K, h7a, 0.0f);
          } else if (K > 64 && K < 128) {
            const int kh = K - 64;
            h0b = v_f32_sel_less_i32_b(lane, kh, h0b, 0.0f);
            h1b = v_f32_sel_less_i32_b(lane, kh, h1b, 0.0f);
            h2b = v_f32_sel_less_i32_b(lane, kh, h2b, 0.0f);
            h3b = v_f32_sel_less_i32_b(lane, kh, h3b, 0.0f);
            h4b = v_f32_sel_less_i32_b(lane, kh, h4b, 0.0f);
            h5b = v_f32_sel_less_i32_b(lane, kh, h5b, 0.0f);
            h6b = v_f32_sel_less_i32_b(lane, kh, h6b, 0.0f);
            h7b = v_f32_sel_less_i32_b(lane, kh, h7b, 0.0f);
          }
        }

        const int c_first = start >> 6;
        const int c_last = (seq_end - 1) >> 6;
        for (int c = c_first; c <= c_last; ++c) {
          if (c >= n_chunks) break;
          const int t_base = c << 6;
          const int i0 = s_i32_max(0, start - t_base);
          const int i1 = s_i32_min(64, seq_end - t_base);
          const int bc = hv * n_chunks + c;

          float64 g0a = 0.0f, g0b = 0.0f;
          float64 g1a = 0.0f, g1b = 0.0f;
          float64 g2a = 0.0f, g2b = 0.0f;
          float64 g3a = 0.0f, g3b = 0.0f;
          float64 g4a = 0.0f, g4b = 0.0f;
          float64 g5a = 0.0f, g5b = 0.0f;
          float64 g6a = 0.0f, g6b = 0.0f;
          float64 g7a = 0.0f, g7b = 0.0f;

          if (v_cnt == 8 && K == 128) {
            for (int i = i0; i < i1; ++i) {
              float64 q0 = v_f32_ld_tnsr_b((int5){0, i, bc, 0, 0}, q_eff_f32);
              float64 q1 = v_f32_ld_tnsr_b((int5){64, i, bc, 0, 0}, q_eff_f32);
              float64 oi = v_f32_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, o_intra_f32, 7, 0);

              float64 o0 = v_f32_reduce_add(v_f32_mac_b(h0b, q1, h0a * q0, 0));
              float64 o1 = v_f32_reduce_add(v_f32_mac_b(h1b, q1, h1a * q0, 0));
              float64 o2 = v_f32_reduce_add(v_f32_mac_b(h2b, q1, h2a * q0, 0));
              float64 o3 = v_f32_reduce_add(v_f32_mac_b(h3b, q1, h3a * q0, 0));
              float64 o4 = v_f32_reduce_add(v_f32_mac_b(h4b, q1, h4a * q0, 0));
              float64 o5 = v_f32_reduce_add(v_f32_mac_b(h5b, q1, h5a * q0, 0));
              float64 o6 = v_f32_reduce_add(v_f32_mac_b(h6b, q1, h6a * q0, 0));
              float64 o7 = v_f32_reduce_add(v_f32_mac_b(h7b, q1, h7a * q0, 0));

              float64 ov = o0;
              ov = v_f32_sel_eq_i32_b(lane, 1, o1, ov);
              ov = v_f32_sel_eq_i32_b(lane, 2, o2, ov);
              ov = v_f32_sel_eq_i32_b(lane, 3, o3, ov);
              ov = v_f32_sel_eq_i32_b(lane, 4, o4, ov);
              ov = v_f32_sel_eq_i32_b(lane, 5, o5, ov);
              ov = v_f32_sel_eq_i32_b(lane, 6, o6, ov);
              ov = v_f32_sel_eq_i32_b(lane, 7, o7, ov);
              v_bf16_st_tnsr_partial((int5){v0, hv, t_base + i, 0, 0}, out,
                                     convert_float128_to_bfloat128((float128){oi + ov, 0.0f}, SW_LINEAR | SW_RHNE),
                                     7, 0);

              float64 w0 = v_f32_ld_tnsr_b((int5){0, i, bc, 0, 0}, w_f32);
              float64 w1 = v_f32_ld_tnsr_b((int5){64, i, bc, 0, 0}, w_f32);
              float64 kt0 = v_f32_ld_tnsr_b((int5){0, i, bc, 0, 0}, k_tilde);
              float64 kt1 = v_f32_ld_tnsr_b((int5){64, i, bc, 0, 0}, k_tilde);

              float64 d0 = v_f32_ld_g(gen_addr((int5){v0 + 0, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h0b, w1, h0a * w0, 0));
              float64 d1 = v_f32_ld_g(gen_addr((int5){v0 + 1, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h1b, w1, h1a * w0, 0));
              float64 d2 = v_f32_ld_g(gen_addr((int5){v0 + 2, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h2b, w1, h2a * w0, 0));
              float64 d3 = v_f32_ld_g(gen_addr((int5){v0 + 3, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h3b, w1, h3a * w0, 0));
              float64 d4 = v_f32_ld_g(gen_addr((int5){v0 + 4, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h4b, w1, h4a * w0, 0));
              float64 d5 = v_f32_ld_g(gen_addr((int5){v0 + 5, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h5b, w1, h5a * w0, 0));
              float64 d6 = v_f32_ld_g(gen_addr((int5){v0 + 6, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h6b, w1, h6a * w0, 0));
              float64 d7 = v_f32_ld_g(gen_addr((int5){v0 + 7, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h7b, w1, h7a * w0, 0));

              g0a = v_f32_mac_b(kt0, d0, g0a, 0); g0b = v_f32_mac_b(kt1, d0, g0b, 0);
              g1a = v_f32_mac_b(kt0, d1, g1a, 0); g1b = v_f32_mac_b(kt1, d1, g1b, 0);
              g2a = v_f32_mac_b(kt0, d2, g2a, 0); g2b = v_f32_mac_b(kt1, d2, g2b, 0);
              g3a = v_f32_mac_b(kt0, d3, g3a, 0); g3b = v_f32_mac_b(kt1, d3, g3b, 0);
              g4a = v_f32_mac_b(kt0, d4, g4a, 0); g4b = v_f32_mac_b(kt1, d4, g4b, 0);
              g5a = v_f32_mac_b(kt0, d5, g5a, 0); g5b = v_f32_mac_b(kt1, d5, g5b, 0);
              g6a = v_f32_mac_b(kt0, d6, g6a, 0); g6b = v_f32_mac_b(kt1, d6, g6b, 0);
              g7a = v_f32_mac_b(kt0, d7, g7a, 0); g7b = v_f32_mac_b(kt1, d7, g7b, 0);
            }
          } else {
            for (int i = i0; i < i1; ++i) {
              float128 qv = load_vec128_f32(q_eff_f32, i, bc, K);
              float128 wv = load_vec128_f32(w_f32, i, bc, K);
              float128 ktv = load_vec128_f32(k_tilde, i, bc, K);
              float64 q0 = qv.v1, q1 = qv.v2, w0 = wv.v1, w1 = wv.v2, kt0 = ktv.v1, kt1 = ktv.v2;
              float64 oi = v_f32_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, o_intra_f32, out_cnt, 0);
              float64 ov = 0.0f;
              if (v_cnt > 0) { ov = v_f32_sel_eq_i32_b(lane, 0, v_f32_reduce_add(v_f32_mac_b(h0b, q1, h0a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 0, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h0b, w1, h0a * w0, 0)); g0a = v_f32_mac_b(kt0, d, g0a, 0); g0b = v_f32_mac_b(kt1, d, g0b, 0); }
              if (v_cnt > 1) { ov = v_f32_sel_eq_i32_b(lane, 1, v_f32_reduce_add(v_f32_mac_b(h1b, q1, h1a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 1, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h1b, w1, h1a * w0, 0)); g1a = v_f32_mac_b(kt0, d, g1a, 0); g1b = v_f32_mac_b(kt1, d, g1b, 0); }
              if (v_cnt > 2) { ov = v_f32_sel_eq_i32_b(lane, 2, v_f32_reduce_add(v_f32_mac_b(h2b, q1, h2a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 2, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h2b, w1, h2a * w0, 0)); g2a = v_f32_mac_b(kt0, d, g2a, 0); g2b = v_f32_mac_b(kt1, d, g2b, 0); }
              if (v_cnt > 3) { ov = v_f32_sel_eq_i32_b(lane, 3, v_f32_reduce_add(v_f32_mac_b(h3b, q1, h3a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 3, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h3b, w1, h3a * w0, 0)); g3a = v_f32_mac_b(kt0, d, g3a, 0); g3b = v_f32_mac_b(kt1, d, g3b, 0); }
              if (v_cnt > 4) { ov = v_f32_sel_eq_i32_b(lane, 4, v_f32_reduce_add(v_f32_mac_b(h4b, q1, h4a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 4, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h4b, w1, h4a * w0, 0)); g4a = v_f32_mac_b(kt0, d, g4a, 0); g4b = v_f32_mac_b(kt1, d, g4b, 0); }
              if (v_cnt > 5) { ov = v_f32_sel_eq_i32_b(lane, 5, v_f32_reduce_add(v_f32_mac_b(h5b, q1, h5a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 5, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h5b, w1, h5a * w0, 0)); g5a = v_f32_mac_b(kt0, d, g5a, 0); g5b = v_f32_mac_b(kt1, d, g5b, 0); }
              if (v_cnt > 6) { ov = v_f32_sel_eq_i32_b(lane, 6, v_f32_reduce_add(v_f32_mac_b(h6b, q1, h6a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 6, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h6b, w1, h6a * w0, 0)); g6a = v_f32_mac_b(kt0, d, g6a, 0); g6b = v_f32_mac_b(kt1, d, g6b, 0); }
              if (v_cnt > 7) { ov = v_f32_sel_eq_i32_b(lane, 7, v_f32_reduce_add(v_f32_mac_b(h7b, q1, h7a * q0, 0)), ov); float64 d = v_f32_ld_g(gen_addr((int5){v0 + 7, i, bc, 0, 0}, u_f32)) - v_f32_reduce_add(v_f32_mac_b(h7b, w1, h7a * w0, 0)); g7a = v_f32_mac_b(kt0, d, g7a, 0); g7b = v_f32_mac_b(kt1, d, g7b, 0); }
              v_bf16_st_tnsr_partial((int5){v0, hv, t_base + i, 0, 0}, out,
                                     convert_float128_to_bfloat128((float128){oi + ov, 0.0f}, SW_LINEAR | SW_RHNE),
                                     out_cnt, 0);
            }
          }

          float64 seg_decay = v_f32_ld_g(gen_addr((int5){i1 - 1, 3, bc, 0, 0}, gate_meta));
          h0a = v_f32_mac_b(h0a, seg_decay, g0a, 0); h0b = v_f32_mac_b(h0b, seg_decay, g0b, 0);
          h1a = v_f32_mac_b(h1a, seg_decay, g1a, 0); h1b = v_f32_mac_b(h1b, seg_decay, g1b, 0);
          h2a = v_f32_mac_b(h2a, seg_decay, g2a, 0); h2b = v_f32_mac_b(h2b, seg_decay, g2b, 0);
          h3a = v_f32_mac_b(h3a, seg_decay, g3a, 0); h3b = v_f32_mac_b(h3b, seg_decay, g3b, 0);
          h4a = v_f32_mac_b(h4a, seg_decay, g4a, 0); h4b = v_f32_mac_b(h4b, seg_decay, g4b, 0);
          h5a = v_f32_mac_b(h5a, seg_decay, g5a, 0); h5b = v_f32_mac_b(h5b, seg_decay, g5b, 0);
          h6a = v_f32_mac_b(h6a, seg_decay, g6a, 0); h6b = v_f32_mac_b(h6b, seg_decay, g6b, 0);
          h7a = v_f32_mac_b(h7a, seg_decay, g7a, 0); h7b = v_f32_mac_b(h7b, seg_decay, g7b, 0);
        }

        GDN_STORE_FINAL_STATE_8ROWS();
      }
    }
  }
}
