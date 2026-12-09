// SPDX-License-Identifier: Apache-2.0
// Scalar WY Chunked Prefill Stage 5 (C = 64, 0-LUT):
// VRF-resident 8-row inter-chunk recurrence scan across [c_begin, c_begin + c_cnt) with
// 4-way packed delta_reduce4_f32 horizontal sums (0 SFU LUTs) and true in-place ssm_state.
#include "tpc_delta_common.h"

static inline float128 wy_load_f32_k_gen(tensor src, int row_i, int bc, int K, int64 lane) {
  const int c0 = s_i32_min(64, K) - 1;
  float128 r;
  r.v1 = v_f32_ld_tnsr_partial_b((int5){0, row_i, bc, 0, 0}, src, (char)c0, 0);
  if (K > 64) {
    r.v2 = v_f32_ld_tnsr_partial_b((int5){64, row_i, bc, 0, 0}, src, (char)(K - 65), 0);
  } else {
    r.v2 = 0.0f;
  }
  if (K < 64) {
    r.v1 = v_f32_sel_less_i32_b(lane, K, r.v1, 0.0f);
    r.v2 = 0.0f;
  } else if (K < 128) {
    r.v2 = v_f32_sel_less_i32_b(lane, K - 64, r.v2, 0.0f);
  }
  return r;
}

static inline float128 wy_load_bf16_k_gen(tensor src, int row_i, int bc, int K, int64 lane) {
  float128 r = convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_partial_b((int5){0, row_i, bc, 0, 0}, src, (char)(K - 1), 0), SW_LINEAR);
  if (K < 64) {
    r.v1 = v_f32_sel_less_i32_b(lane, K, r.v1, 0.0f);
    r.v2 = 0.0f;
  } else if (K < 128) {
    r.v2 = v_f32_sel_less_i32_b(lane, K - 64, r.v2, 0.0f);
  }
  return r;
}

void main(tensor q_eff_f32, tensor w_bf16, tensor k_tilde, tensor u_bf16, tensor o_intra_f32,
          tensor gate_meta, tensor query_start_loc, tensor cache_indices,
          tensor has_initial_state, tensor ssm_state, tensor out,
          int batch_size, int pad_slot_id,
          int hk_begin, int hk_cnt, int gqa_ratio, int c_begin, int c_cnt, int v_tiles) {
  const int K         = get_dim_size(q_eff_f32, 0);
  const int V         = get_dim_size(out, 0);
  const int T_total   = get_dim_size(out, 2);
  const int num_slots = get_dim_size(ssm_state, 3);
  const int B_hk      = hk_cnt * c_cnt;
  const int hv_cnt    = hk_cnt * gqa_ratio;
  const int c_end     = c_begin + c_cnt;
  const int total_work = hv_cnt * v_tiles;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 mod4 = lid & 3u;
  const uint64 g8   = lid & 7u;
  const uint64 dg_id = (lid >> 4) & 3u;
  const uchar256 m_xor4  = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2  = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1  = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_v0123 = (uchar256)((128u + dg_id) * 0x01010101u);
  const uchar256 m_v4567 = (uchar256)((128u + (dg_id + 4u)) * 0x01010101u);
  const int sw_g1_all_dg = SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                           SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

  for (int wid = begin[0]; wid < end[0]; ++wid) {
    if (wid >= total_work) continue;
    const int hv_loc = wid / v_tiles;
    const int vb     = wid - hv_loc * v_tiles;
    const int hk_loc = hv_loc / gqa_ratio;
    const int g      = hv_loc - hk_loc * gqa_ratio;
    const int hv     = (hk_begin + hk_loc) * gqa_ratio + g;

    const int v0    = vb << 3;
    const int v_cnt = s_i32_min(8, V - v0);
    if (v_cnt <= 0) continue;
    const char out_cnt = (char)(v_cnt - 1);

    #pragma clang loop unroll(disable)
    for (int b = 0; b < batch_size; ++b) {
      const int start    = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
      const int seq_end0 = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
      const int seq_end  = s_i32_min(seq_end0, T_total);
      const int slot     = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
      const int has_init = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, has_initial_state));
      const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;

      if (start >= seq_end) {
        if (c_begin == 0 && valid_slot && has_init == 0) {
          float64 z = 0.0f;
          #pragma clang loop unroll(disable)
          for (int r = 0; r < v_cnt; ++r) {
            delta_store_state_gen(ssm_state, v0 + r, hv, slot, K, z, z);
          }
        }
        continue;
      }

      const int seq_c_first = start >> 6;
      const int seq_c_last  = (seq_end - 1) >> 6;
      const int cs = s_i32_max(seq_c_first, c_begin);
      const int ce = s_i32_min(seq_c_last, c_end - 1);
      if (cs > ce) continue;

      if (!valid_slot) {
        bfloat128 bz = (bfloat128)0.0bf;
        const int t0 = s_i32_max(start, cs << 6);
        const int t1 = s_i32_min(seq_end, (ce + 1) << 6);
        #pragma clang loop unroll(disable)
        for (int t = t0; t < t1; ++t) {
          v_bf16_st_tnsr_partial((int5){v0, hv, t, 0, 0}, out, bz, out_cnt, 0);
        }
        continue;
      }

      const int eff_init = (cs > seq_c_first) ? 1 : has_init;
      float64 h0a = 0.0f, h0b = 0.0f, h1a = 0.0f, h1b = 0.0f;
      float64 h2a = 0.0f, h2b = 0.0f, h3a = 0.0f, h3b = 0.0f;
      float64 h4a = 0.0f, h4b = 0.0f, h5a = 0.0f, h5b = 0.0f;
      float64 h6a = 0.0f, h6b = 0.0f, h7a = 0.0f, h7b = 0.0f;
      if (eff_init != 0) {
        if (K == 128 && v_cnt == 8) {
          float128 r0 = delta_load_state_k128(ssm_state, v0 + 0, hv, slot); h0a = r0.v1; h0b = r0.v2;
          float128 r1 = delta_load_state_k128(ssm_state, v0 + 1, hv, slot); h1a = r1.v1; h1b = r1.v2;
          float128 r2 = delta_load_state_k128(ssm_state, v0 + 2, hv, slot); h2a = r2.v1; h2b = r2.v2;
          float128 r3 = delta_load_state_k128(ssm_state, v0 + 3, hv, slot); h3a = r3.v1; h3b = r3.v2;
          float128 r4 = delta_load_state_k128(ssm_state, v0 + 4, hv, slot); h4a = r4.v1; h4b = r4.v2;
          float128 r5 = delta_load_state_k128(ssm_state, v0 + 5, hv, slot); h5a = r5.v1; h5b = r5.v2;
          float128 r6 = delta_load_state_k128(ssm_state, v0 + 6, hv, slot); h6a = r6.v1; h6b = r6.v2;
          float128 r7 = delta_load_state_k128(ssm_state, v0 + 7, hv, slot); h7a = r7.v1; h7b = r7.v2;
        } else {
          if (v_cnt > 0) { float128 r = delta_load_state_gen(ssm_state, v0 + 0, hv, slot, K, lane); h0a = r.v1; h0b = r.v2; }
          if (v_cnt > 1) { float128 r = delta_load_state_gen(ssm_state, v0 + 1, hv, slot, K, lane); h1a = r.v1; h1b = r.v2; }
          if (v_cnt > 2) { float128 r = delta_load_state_gen(ssm_state, v0 + 2, hv, slot, K, lane); h2a = r.v1; h2b = r.v2; }
          if (v_cnt > 3) { float128 r = delta_load_state_gen(ssm_state, v0 + 3, hv, slot, K, lane); h3a = r.v1; h3b = r.v2; }
          if (v_cnt > 4) { float128 r = delta_load_state_gen(ssm_state, v0 + 4, hv, slot, K, lane); h4a = r.v1; h4b = r.v2; }
          if (v_cnt > 5) { float128 r = delta_load_state_gen(ssm_state, v0 + 5, hv, slot, K, lane); h5a = r.v1; h5b = r.v2; }
          if (v_cnt > 6) { float128 r = delta_load_state_gen(ssm_state, v0 + 6, hv, slot, K, lane); h6a = r.v1; h6b = r.v2; }
          if (v_cnt > 7) { float128 r = delta_load_state_gen(ssm_state, v0 + 7, hv, slot, K, lane); h7a = r.v1; h7b = r.v2; }
        }
      }

      #pragma clang loop unroll(disable)
      for (int c = cs; c <= ce; ++c) {
        const int c_loc  = c - c_begin;
        const int bc     = g * B_hk + c_loc * hk_cnt + hk_loc;
        const int t_base = c << 6;
        const int i0     = s_i32_max(0, start - t_base);
        const int i1     = s_i32_min(64, seq_end - t_base);

        float64 g0a = 0.0f, g0b = 0.0f, g1a = 0.0f, g1b = 0.0f;
        float64 g2a = 0.0f, g2b = 0.0f, g3a = 0.0f, g3b = 0.0f;
        float64 g4a = 0.0f, g4b = 0.0f, g5a = 0.0f, g5b = 0.0f;
        float64 g6a = 0.0f, g6b = 0.0f, g7a = 0.0f, g7b = 0.0f;

        if (K == 128) {
          #pragma clang loop unroll(disable)
          for (int i = i0; i < i1; ++i) {
            float64 q0  = v_f32_ld_tnsr_b((int5){0,  i, bc, 0, 0}, q_eff_f32);
            float64 q1  = v_f32_ld_tnsr_b((int5){64, i, bc, 0, 0}, q_eff_f32);
            float128 wv = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, i, bc, 0, 0}, w_bf16), SW_LINEAR);
            float64 w0 = wv.v1, w1 = wv.v2;
            float64 kt0 = v_f32_ld_tnsr_b((int5){0,  i, bc, 0, 0}, k_tilde);
            float64 kt1 = v_f32_ld_tnsr_b((int5){64, i, bc, 0, 0}, k_tilde);

            float64 oi = v_f32_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, o_intra_f32, out_cnt, 0);
            float64 u_raw = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, u_bf16, out_cnt, 0), SW_LINEAR).v1;
            float64 u_dg = v_f32_mov_dual_group_all_b(
                u_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            u_dg = v_f32_mov_group_b(u_dg, 0xffffffff, sw_g1_all_dg, u_dg);
            float64 u03 = v_f32_shuffle_b(u_dg, m_v0123, 0, 0);
            float64 u47 = v_f32_shuffle_b(u_dg, m_v4567, 0, 0);

            float64 o03 = delta_reduce4_f32(
                v_f32_mac_b(h0b, q1, h0a * q0, 0),
                v_f32_mac_b(h1b, q1, h1a * q0, 0),
                v_f32_mac_b(h2b, q1, h2a * q0, 0),
                v_f32_mac_b(h3b, q1, h3a * q0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 o47 = delta_reduce4_f32(
                v_f32_mac_b(h4b, q1, h4a * q0, 0),
                v_f32_mac_b(h5b, q1, h5a * q0, 0),
                v_f32_mac_b(h6b, q1, h6a * q0, 0),
                v_f32_mac_b(h7b, q1, h7a * q0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 o_lo = delta_pack4_mod4(o03, mod4);
            float64 o_hi = delta_pack4_mod4(o47, mod4);
            float64 ov = v_f32_sel_less_i32_b(lane, 4, o_lo, o_hi);
            v_bf16_st_tnsr_partial(
                (int5){v0, hv, t_base + i, 0, 0}, out,
                convert_float128_to_bfloat128((float128){oi + ov, 0.0f}, SW_LINEAR | SW_RHNE),
                out_cnt, 0);

            float64 d03 = u03 - delta_reduce4_f32(
                v_f32_mac_b(h0b, w1, h0a * w0, 0),
                v_f32_mac_b(h1b, w1, h1a * w0, 0),
                v_f32_mac_b(h2b, w1, h2a * w0, 0),
                v_f32_mac_b(h3b, w1, h3a * w0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 d47 = u47 - delta_reduce4_f32(
                v_f32_mac_b(h4b, w1, h4a * w0, 0),
                v_f32_mac_b(h5b, w1, h5a * w0, 0),
                v_f32_mac_b(h6b, w1, h6a * w0, 0),
                v_f32_mac_b(h7b, w1, h7a * w0, 0),
                m_xor4, m_xor2, m_xor1);

            float64 d0 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 d1 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            float64 d2 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            float64 d3 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
            float64 d4 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 d5 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            float64 d6 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            float64 d7 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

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
          #pragma clang loop unroll(disable)
          for (int i = i0; i < i1; ++i) {
            float128 qv  = wy_load_f32_k_gen(q_eff_f32, i, bc, K, lane);
            float128 wv  = wy_load_bf16_k_gen(w_bf16, i, bc, K, lane);
            float128 ktv = wy_load_f32_k_gen(k_tilde, i, bc, K, lane);
            float64 q0 = qv.v1, q1 = qv.v2;
            float64 w0 = wv.v1, w1 = wv.v2;
            float64 kt0 = ktv.v1, kt1 = ktv.v2;

            float64 oi = v_f32_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, o_intra_f32, out_cnt, 0);
            float64 u_raw = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, u_bf16, out_cnt, 0), SW_LINEAR).v1;
            float64 u_dg = v_f32_mov_dual_group_all_b(
                u_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            u_dg = v_f32_mov_group_b(u_dg, 0xffffffff, sw_g1_all_dg, u_dg);
            float64 u03 = v_f32_shuffle_b(u_dg, m_v0123, 0, 0);
            float64 u47 = v_f32_shuffle_b(u_dg, m_v4567, 0, 0);

            float64 o03 = delta_reduce4_f32(
                v_f32_mac_b(h0b, q1, h0a * q0, 0),
                v_f32_mac_b(h1b, q1, h1a * q0, 0),
                v_f32_mac_b(h2b, q1, h2a * q0, 0),
                v_f32_mac_b(h3b, q1, h3a * q0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 o47 = delta_reduce4_f32(
                v_f32_mac_b(h4b, q1, h4a * q0, 0),
                v_f32_mac_b(h5b, q1, h5a * q0, 0),
                v_f32_mac_b(h6b, q1, h6a * q0, 0),
                v_f32_mac_b(h7b, q1, h7a * q0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 o_lo = delta_pack4_mod4(o03, mod4);
            float64 o_hi = delta_pack4_mod4(o47, mod4);
            float64 ov = v_f32_sel_less_i32_b(lane, 4, o_lo, o_hi);
            v_bf16_st_tnsr_partial(
                (int5){v0, hv, t_base + i, 0, 0}, out,
                convert_float128_to_bfloat128((float128){oi + ov, 0.0f}, SW_LINEAR | SW_RHNE),
                out_cnt, 0);

            float64 d03 = u03 - delta_reduce4_f32(
                v_f32_mac_b(h0b, w1, h0a * w0, 0),
                v_f32_mac_b(h1b, w1, h1a * w0, 0),
                v_f32_mac_b(h2b, w1, h2a * w0, 0),
                v_f32_mac_b(h3b, w1, h3a * w0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 d47 = u47 - delta_reduce4_f32(
                v_f32_mac_b(h4b, w1, h4a * w0, 0),
                v_f32_mac_b(h5b, w1, h5a * w0, 0),
                v_f32_mac_b(h6b, w1, h6a * w0, 0),
                v_f32_mac_b(h7b, w1, h7a * w0, 0),
                m_xor4, m_xor2, m_xor1);

            float64 d0 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 d1 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            float64 d2 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            float64 d3 = v_f32_mov_dual_group_all_b(d03, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
            float64 d4 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 d5 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            float64 d6 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            float64 d7 = v_f32_mov_dual_group_all_b(d47, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

            g0a = v_f32_mac_b(kt0, d0, g0a, 0); g0b = v_f32_mac_b(kt1, d0, g0b, 0);
            g1a = v_f32_mac_b(kt0, d1, g1a, 0); g1b = v_f32_mac_b(kt1, d1, g1b, 0);
            g2a = v_f32_mac_b(kt0, d2, g2a, 0); g2b = v_f32_mac_b(kt1, d2, g2b, 0);
            g3a = v_f32_mac_b(kt0, d3, g3a, 0); g3b = v_f32_mac_b(kt1, d3, g3b, 0);
            g4a = v_f32_mac_b(kt0, d4, g4a, 0); g4b = v_f32_mac_b(kt1, d4, g4b, 0);
            g5a = v_f32_mac_b(kt0, d5, g5a, 0); g5b = v_f32_mac_b(kt1, d5, g5b, 0);
            g6a = v_f32_mac_b(kt0, d6, g6a, 0); g6b = v_f32_mac_b(kt1, d6, g6b, 0);
            g7a = v_f32_mac_b(kt0, d7, g7a, 0); g7b = v_f32_mac_b(kt1, d7, g7b, 0);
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

      if (K == 128 && v_cnt == 8) {
        delta_store_state_k128(ssm_state, v0 + 0, hv, slot, h0a, h0b);
        delta_store_state_k128(ssm_state, v0 + 1, hv, slot, h1a, h1b);
        delta_store_state_k128(ssm_state, v0 + 2, hv, slot, h2a, h2b);
        delta_store_state_k128(ssm_state, v0 + 3, hv, slot, h3a, h3b);
        delta_store_state_k128(ssm_state, v0 + 4, hv, slot, h4a, h4b);
        delta_store_state_k128(ssm_state, v0 + 5, hv, slot, h5a, h5b);
        delta_store_state_k128(ssm_state, v0 + 6, hv, slot, h6a, h6b);
        delta_store_state_k128(ssm_state, v0 + 7, hv, slot, h7a, h7b);
      } else {
        if (v_cnt > 0) delta_store_state_gen(ssm_state, v0 + 0, hv, slot, K, h0a, h0b);
        if (v_cnt > 1) delta_store_state_gen(ssm_state, v0 + 1, hv, slot, K, h1a, h1b);
        if (v_cnt > 2) delta_store_state_gen(ssm_state, v0 + 2, hv, slot, K, h2a, h2b);
        if (v_cnt > 3) delta_store_state_gen(ssm_state, v0 + 3, hv, slot, K, h3a, h3b);
        if (v_cnt > 4) delta_store_state_gen(ssm_state, v0 + 4, hv, slot, K, h4a, h4b);
        if (v_cnt > 5) delta_store_state_gen(ssm_state, v0 + 5, hv, slot, K, h5a, h5b);
        if (v_cnt > 6) delta_store_state_gen(ssm_state, v0 + 6, hv, slot, K, h6a, h6b);
        if (v_cnt > 7) delta_store_state_gen(ssm_state, v0 + 7, hv, slot, K, h7a, h7b);
      }
    }
  }
}
