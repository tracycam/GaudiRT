// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT 24-core speculative-verify DeltaRule kernel:
//   - DELTA_IS_PERKEY == 0 : Scalar decay (GDN, log_decay [T, HV] FP32)
//   - DELTA_IS_PERKEY == 1 : Per-Key decay (KDA, log_decay [T, HV, K] FP32)
//   - DELTA_STATE_BF16     : BF16 ssm_state / inter_ssm (default FP32)
// Reads persistent `ssm_state [num_slots, HV, V, K]` READ-ONLY (never mutates it!),
// keeps 4 state rows resident in VRF across all `draft_tokens` steps for linear chains
// (or replays the short read-only ancestor path from `ssm_state` on tree branch switches
// when `has_parent != 0`, keeping `inter_ssm` strictly write-only with zero L1 RAW hazard),
// writes `out [B * draft_tokens, HV, V]` and `inter_ssm [inter_slots * draft_tokens, HV, V, K]`.
#include "tpc_delta_common.h"

static inline float128 delta_v_load_qk_gen(tensor src, int h_qk, int t, int K, int64 lane) {
  bfloat128 b = v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, src, (char)(K - 1), 0);
  float128 f = convert_bfloat128_to_float128(b, SW_LINEAR);
  if (K < 64) {
    f.v1 = v_f32_sel_less_i32_b(lane, K, f.v1, 0.0f);
    f.v2 = 0.0f;
  } else if (K < 128) {
    f.v2 = v_f32_sel_less_i32_b(lane, K - 64, f.v2, 0.0f);
  }
  return f;
}

static inline float128 delta_v_load_decay_k128(tensor log_decay, int hv, int t) {
#if DELTA_IS_PERKEY
  float64 g0 = v_f32_ld_tnsr_b((int5){0, hv, t, 0, 0}, log_decay);
  float64 g1 = v_f32_ld_tnsr_b((int5){64, hv, t, 0, 0}, log_decay);
  return (float128){tpc_exp_f32_safe(g0), tpc_exp_f32_safe(g1)};
#else
  float64 g = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, log_decay));
  float64 d = tpc_exp_f32_safe(g);
  return (float128){d, d};
#endif
}

static inline float128 delta_v_load_decay_gen(tensor log_decay, int hv, int t, int K, int64 lane) {
#if DELTA_IS_PERKEY
  const int c0 = s_i32_min(64, K) - 1;
  float64 g0 = v_f32_ld_tnsr_partial_b((int5){0, hv, t, 0, 0}, log_decay, (char)c0, 0);
  float64 g1 = 0.0f;
  if (K > 64) {
    g1 = v_f32_ld_tnsr_partial_b((int5){64, hv, t, 0, 0}, log_decay, (char)(K - 65), 0);
  }
  if (K < 64) {
    g0 = v_f32_sel_less_i32_b(lane, K, g0, 0.0f);
  } else if (K < 128) {
    g1 = v_f32_sel_less_i32_b(lane, K - 64, g1, 0.0f);
  }
  return (float128){tpc_exp_f32_safe(g0), tpc_exp_f32_safe(g1)};
#else
  (void)K;
  (void)lane;
  float64 g = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, log_decay));
  float64 d = tpc_exp_f32_safe(g);
  return (float128){d, d};
#endif
}

void main(tensor q, tensor k, tensor v, tensor log_decay, tensor beta,
          tensor cache_indices, tensor ssm_state, tensor inter_ssm, tensor out, tensor parent_idx,
          int l2_norm_qk, float q_scale, int pad_slot_id, int v_blocks,
          int draft_tokens, int has_parent) {
  const int K         = get_dim_size(q, 0);
  const int H_k       = get_dim_size(q, 1);
  const int V         = get_dim_size(v, 0);
  const int H_v       = get_dim_size(v, 1);
  const int num_slots = get_dim_size(ssm_state, 3);
  const int gqa_ratio = H_v / H_k;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 mod4 = lid & 3u;
  const uint64 g8 = lid & 7u;
  const uint64 dg_id = (lid >> 4) & 3u;
  const uchar256 m_xor4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_v0123 = (uchar256)((128u + dg_id) * 0x01010101u);

  const int work_per_seq = H_v * v_blocks;

  for (int work_id = begin[0]; work_id < end[0]; ++work_id) {
    const int b_idx = work_id / work_per_seq;
    const int rem_w = work_id - b_idx * work_per_seq;
    const int hv    = rem_w / v_blocks;
    const int vb    = rem_w - hv * v_blocks;
    const int h_qk  = hv / gqa_ratio;

    const int slot = s_i32_ld_g(gen_addr((int5){b_idx, 0, 0, 0, 0}, cache_indices));
    const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;
    const int t_base = b_idx * draft_tokens;

    const int v_tile_beg = (v_blocks > 1) ? (vb << 7) : 0;
    const int v_tile_end = (v_blocks > 1) ? s_i32_min(V, v_tile_beg + 128) : V;

    #pragma clang loop unroll(disable)
    for (int v0 = v_tile_beg; v0 < v_tile_end; v0 += 128) {
      const int v_cnt = s_i32_min(128, v_tile_end - v0);

      if (!valid_slot) {
        bfloat128 bz = (bfloat128)0.0bf;
        if (v_cnt == 128) {
          #pragma clang loop unroll(disable)
          for (int s = 0; s < draft_tokens; ++s) {
            v_bf16_st_tnsr((int5){v0, hv, t_base + s, 0, 0}, out, bz);
          }
        } else {
          const char oc = (char)(v_cnt - 1);
          #pragma clang loop unroll(disable)
          for (int s = 0; s < draft_tokens; ++s) {
            v_bf16_st_tnsr_partial((int5){v0, hv, t_base + s, 0, 0}, out, bz, oc, 0);
          }
        }
        continue;
      }

      // Fast K==128 aligned 4-row path: keeps 4 state rows resident in VRF across
      // all `draft_tokens` steps, reading persistent `ssm_state[slot]` ONCE and
      // storing each step's snapshot to `inter_ssm[t_base + s]`.
      if (K == 128 && (v_cnt & 3) == 0) {
        #pragma clang loop unroll(disable)
        for (int vr = 0; vr < v_cnt; vr += 4) {
          const int row = v0 + vr;
          float128 r0 = delta_load_state_k128(ssm_state, row + 0, hv, slot);
          float128 r1 = delta_load_state_k128(ssm_state, row + 1, hv, slot);
          float128 r2 = delta_load_state_k128(ssm_state, row + 2, hv, slot);
          float128 r3 = delta_load_state_k128(ssm_state, row + 3, hv, slot);
          float64 h0a = r0.v1, h0b = r0.v2;
          float64 h1a = r1.v1, h1b = r1.v2;
          float64 h2a = r2.v1, h2b = r2.v2;
          float64 h3a = r3.v1, h3b = r3.v2;
          int prev_step = -1;

          #pragma clang loop unroll(disable)
          for (int s = 0; s < draft_tokens; ++s) {
            const int p = (has_parent != 0)
                              ? s_i32_ld_g(gen_addr((int5){s, b_idx, 0, 0, 0}, parent_idx))
                              : (s - 1);
            if (p != prev_step) {
              r0 = delta_load_state_k128(ssm_state, row + 0, hv, slot);
              r1 = delta_load_state_k128(ssm_state, row + 1, hv, slot);
              r2 = delta_load_state_k128(ssm_state, row + 2, hv, slot);
              r3 = delta_load_state_k128(ssm_state, row + 3, hv, slot);
              h0a = r0.v1; h0b = r0.v2;
              h1a = r1.v1; h1b = r1.v2;
              h2a = r2.v1; h2b = r2.v2;
              h3a = r3.v1; h3b = r3.v2;
              if (p >= 0) {
                int anc[64];
                int n_anc = 0;
                int cur = p;
                #pragma clang loop unroll(disable)
                while (cur >= 0 && n_anc < 64) {
                  anc[n_anc++] = cur;
                  cur = s_i32_ld_g(gen_addr((int5){cur, b_idx, 0, 0, 0}, parent_idx));
                }
                #pragma clang loop unroll(disable)
                for (int ai = n_anc - 1; ai >= 0; --ai) {
                  const int ta = t_base + anc[ai];
                  float128 fk_a = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_b((int5){0, h_qk, ta, 0, 0}, k), SW_LINEAR);
                  float64 k0a = fk_a.v1, k1a = fk_a.v2;
                  if (l2_norm_qk != 0) {
                    float64 ska = v_f32_reduce_nolut_add(k0a * k0a + k1a * k1a);
                    float64 kma = tpc_rsqrt_f32_safe(ska + 1e-6f);
                    k0a *= kma;
                    k1a *= kma;
                  }
                  float128 dec_a = delta_v_load_decay_k128(log_decay, hv, ta);
                  float64 d0a = dec_a.v1, d1a = dec_a.v2;
                  float64 beta_a = v_f32_ld_g(gen_addr((int5){hv, ta, 0, 0, 0}, beta));
                  h0a *= d0a; h0b *= d1a;
                  h1a *= d0a; h1b *= d1a;
                  h2a *= d0a; h2b *= d1a;
                  h3a *= d0a; h3b *= d1a;
                  float64 p4a = delta_reduce4_f32(
                      v_f32_mac_b(h0b, k1a, h0a * k0a, 0),
                      v_f32_mac_b(h1b, k1a, h1a * k0a, 0),
                      v_f32_mac_b(h2b, k1a, h2a * k0a, 0),
                      v_f32_mac_b(h3b, k1a, h3a * k0a, 0),
                      m_xor4, m_xor2, m_xor1);
                  float64 vr_a = convert_bfloat128_to_float128(
                      v_bf16_ld_tnsr_partial_b((int5){row, hv, ta, 0, 0}, v, 3, 0), SW_LINEAR).v1;
                  float64 vdg_a = v_f32_mov_dual_group_all_b(
                      vr_a, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                  float64 v4a = v_f32_shuffle_b(vdg_a, m_v0123, 0, 0);
                  float64 d4a = (v4a - p4a) * beta_a;
                  float64 da0 = v_f32_mov_dual_group_all_b(d4a, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                  float64 da1 = v_f32_mov_dual_group_all_b(d4a, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                  float64 da2 = v_f32_mov_dual_group_all_b(d4a, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                  float64 da3 = v_f32_mov_dual_group_all_b(d4a, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
                  h0a = v_f32_mac_b(k0a, da0, h0a, 0); h0b = v_f32_mac_b(k1a, da0, h0b, 0);
                  h1a = v_f32_mac_b(k0a, da1, h1a, 0); h1b = v_f32_mac_b(k1a, da1, h1b, 0);
                  h2a = v_f32_mac_b(k0a, da2, h2a, 0); h2b = v_f32_mac_b(k1a, da2, h2b, 0);
                  h3a = v_f32_mac_b(k0a, da3, h3a, 0); h3b = v_f32_mac_b(k1a, da3, h3b, 0);
                }
              }
            }

            const int t = t_base + s;
            float128 fq = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, q), SW_LINEAR);
            float128 fk = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, h_qk, t, 0, 0}, k), SW_LINEAR);
            float64 q0 = fq.v1, q1 = fq.v2;
            float64 k0 = fk.v1, k1 = fk.v2;

            if (l2_norm_qk != 0) {
              float64 sq = v_f32_reduce_nolut_add(q0 * q0 + q1 * q1);
              float64 q_mul = tpc_rsqrt_f32_safe(sq + 1e-6f) * q_scale;
              q0 *= q_mul;
              q1 *= q_mul;
              float64 sk = v_f32_reduce_nolut_add(k0 * k0 + k1 * k1);
              float64 k_mul = tpc_rsqrt_f32_safe(sk + 1e-6f);
              k0 *= k_mul;
              k1 *= k_mul;
            } else {
              q0 *= q_scale;
              q1 *= q_scale;
            }

            float128 dec = delta_v_load_decay_k128(log_decay, hv, t);
            float64 decay0 = dec.v1, decay1 = dec.v2;
            float64 beta_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, beta));

            h0a *= decay0; h0b *= decay1;
            h1a *= decay0; h1b *= decay1;
            h2a *= decay0; h2b *= decay1;
            h3a *= decay0; h3b *= decay1;

            float64 p4 = delta_reduce4_f32(
                v_f32_mac_b(h0b, k1, h0a * k0, 0),
                v_f32_mac_b(h1b, k1, h1a * k0, 0),
                v_f32_mac_b(h2b, k1, h2a * k0, 0),
                v_f32_mac_b(h3b, k1, h3a * k0, 0),
                m_xor4, m_xor2, m_xor1);

            float64 v_raw = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_partial_b((int5){row, hv, t, 0, 0}, v, 3, 0), SW_LINEAR).v1;
            float64 v_dg = v_f32_mov_dual_group_all_b(
                v_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 v4 = v_f32_shuffle_b(v_dg, m_v0123, 0, 0);
            float64 d4 = (v4 - p4) * beta_v;
            float64 d0 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 d1 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            float64 d2 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            float64 d3 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

            h0a = v_f32_mac_b(k0, d0, h0a, 0); h0b = v_f32_mac_b(k1, d0, h0b, 0);
            h1a = v_f32_mac_b(k0, d1, h1a, 0); h1b = v_f32_mac_b(k1, d1, h1b, 0);
            h2a = v_f32_mac_b(k0, d2, h2a, 0); h2b = v_f32_mac_b(k1, d2, h2b, 0);
            h3a = v_f32_mac_b(k0, d3, h3a, 0); h3b = v_f32_mac_b(k1, d3, h3b, 0);

            delta_store_state_k128(inter_ssm, row + 0, hv, t, h0a, h0b);
            delta_store_state_k128(inter_ssm, row + 1, hv, t, h1a, h1b);
            delta_store_state_k128(inter_ssm, row + 2, hv, t, h2a, h2b);
            delta_store_state_k128(inter_ssm, row + 3, hv, t, h3a, h3b);

            float64 o4 = delta_reduce4_f32(
                v_f32_mac_b(h0b, q1, h0a * q0, 0),
                v_f32_mac_b(h1b, q1, h1a * q0, 0),
                v_f32_mac_b(h2b, q1, h2a * q0, 0),
                v_f32_mac_b(h3b, q1, h3a * q0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 out_v = delta_pack4_mod4(o4, mod4);
            bfloat128 obf = convert_float128_to_bfloat128(
                (float128){out_v, (float64)0.0f}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){row, hv, t, 0, 0}, out, obf, 3, 0);

            prev_step = s;
          }
        }
        continue;
      }

      // General K in [1, 128], any V >= 1 fallback path.
      #pragma clang loop unroll(disable)
      for (int vr = 0; vr < v_cnt; vr += 4) {
        const int rem = s_i32_min(4, v_cnt - vr);
        const int row = v0 + vr;
        float64 h0a = 0.0f, h0b = 0.0f, h1a = 0.0f, h1b = 0.0f;
        float64 h2a = 0.0f, h2b = 0.0f, h3a = 0.0f, h3b = 0.0f;
        if (rem > 0) { float128 r = delta_load_state_gen(ssm_state, row + 0, hv, slot, K, lane); h0a = r.v1; h0b = r.v2; }
        if (rem > 1) { float128 r = delta_load_state_gen(ssm_state, row + 1, hv, slot, K, lane); h1a = r.v1; h1b = r.v2; }
        if (rem > 2) { float128 r = delta_load_state_gen(ssm_state, row + 2, hv, slot, K, lane); h2a = r.v1; h2b = r.v2; }
        if (rem > 3) { float128 r = delta_load_state_gen(ssm_state, row + 3, hv, slot, K, lane); h3a = r.v1; h3b = r.v2; }
        int prev_step = -1;

        #pragma clang loop unroll(disable)
        for (int s = 0; s < draft_tokens; ++s) {
          const int p = (has_parent != 0)
                            ? s_i32_ld_g(gen_addr((int5){s, b_idx, 0, 0, 0}, parent_idx))
                            : (s - 1);
          if (p != prev_step) {
            if (rem > 0) { float128 r = delta_load_state_gen(ssm_state, row + 0, hv, slot, K, lane); h0a = r.v1; h0b = r.v2; }
            if (rem > 1) { float128 r = delta_load_state_gen(ssm_state, row + 1, hv, slot, K, lane); h1a = r.v1; h1b = r.v2; }
            if (rem > 2) { float128 r = delta_load_state_gen(ssm_state, row + 2, hv, slot, K, lane); h2a = r.v1; h2b = r.v2; }
            if (rem > 3) { float128 r = delta_load_state_gen(ssm_state, row + 3, hv, slot, K, lane); h3a = r.v1; h3b = r.v2; }
            if (p >= 0) {
              int anc[64];
              int n_anc = 0;
              int cur = p;
              #pragma clang loop unroll(disable)
              while (cur >= 0 && n_anc < 64) {
                anc[n_anc++] = cur;
                cur = s_i32_ld_g(gen_addr((int5){cur, b_idx, 0, 0, 0}, parent_idx));
              }
              #pragma clang loop unroll(disable)
              for (int ai = n_anc - 1; ai >= 0; --ai) {
                const int ta = t_base + anc[ai];
                float128 fk_a = delta_v_load_qk_gen(k, h_qk, ta, K, lane);
                float64 k0a = fk_a.v1, k1a = fk_a.v2;
                if (l2_norm_qk != 0) {
                  float64 ska = v_f32_reduce_nolut_add(k0a * k0a + k1a * k1a);
                  float64 kma = tpc_rsqrt_f32_safe(ska + 1e-6f);
                  k0a *= kma;
                  k1a *= kma;
                }
                float128 dec_a = delta_v_load_decay_gen(log_decay, hv, ta, K, lane);
                float64 d0a = dec_a.v1, d1a = dec_a.v2;
                float64 beta_a = v_f32_ld_g(gen_addr((int5){hv, ta, 0, 0, 0}, beta));
                if (rem > 0) {
                  h0a *= d0a; h0b *= d1a;
                  float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h0b, k1a, h0a * k0a, 0));
                  float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 0, hv, ta, 0, 0}, v));
                  float64 dl = (vr_v - pr) * beta_a;
                  h0a = v_f32_mac_b(k0a, dl, h0a, 0); h0b = v_f32_mac_b(k1a, dl, h0b, 0);
                }
                if (rem > 1) {
                  h1a *= d0a; h1b *= d1a;
                  float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h1b, k1a, h1a * k0a, 0));
                  float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 1, hv, ta, 0, 0}, v));
                  float64 dl = (vr_v - pr) * beta_a;
                  h1a = v_f32_mac_b(k0a, dl, h1a, 0); h1b = v_f32_mac_b(k1a, dl, h1b, 0);
                }
                if (rem > 2) {
                  h2a *= d0a; h2b *= d1a;
                  float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h2b, k1a, h2a * k0a, 0));
                  float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 2, hv, ta, 0, 0}, v));
                  float64 dl = (vr_v - pr) * beta_a;
                  h2a = v_f32_mac_b(k0a, dl, h2a, 0); h2b = v_f32_mac_b(k1a, dl, h2b, 0);
                }
                if (rem > 3) {
                  h3a *= d0a; h3b *= d1a;
                  float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h3b, k1a, h3a * k0a, 0));
                  float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 3, hv, ta, 0, 0}, v));
                  float64 dl = (vr_v - pr) * beta_a;
                  h3a = v_f32_mac_b(k0a, dl, h3a, 0); h3b = v_f32_mac_b(k1a, dl, h3b, 0);
                }
              }
            }
          }

          const int t = t_base + s;
          float128 fq = delta_v_load_qk_gen(q, h_qk, t, K, lane);
          float128 fk = delta_v_load_qk_gen(k, h_qk, t, K, lane);
          float64 q0 = fq.v1, q1 = fq.v2;
          float64 k0 = fk.v1, k1 = fk.v2;

          if (l2_norm_qk != 0) {
            float64 sq = v_f32_reduce_nolut_add(q0 * q0 + q1 * q1);
            float64 q_mul = tpc_rsqrt_f32_safe(sq + 1e-6f) * q_scale;
            q0 *= q_mul;
            q1 *= q_mul;
            float64 sk = v_f32_reduce_nolut_add(k0 * k0 + k1 * k1);
            float64 k_mul = tpc_rsqrt_f32_safe(sk + 1e-6f);
            k0 *= k_mul;
            k1 *= k_mul;
          } else {
            q0 *= q_scale;
            q1 *= q_scale;
          }

          float128 dec = delta_v_load_decay_gen(log_decay, hv, t, K, lane);
          float64 decay0 = dec.v1, decay1 = dec.v2;
          float64 beta_v = v_f32_ld_g(gen_addr((int5){hv, t, 0, 0, 0}, beta));

          if (rem == 4) {
            h0a *= decay0; h0b *= decay1;
            h1a *= decay0; h1b *= decay1;
            h2a *= decay0; h2b *= decay1;
            h3a *= decay0; h3b *= decay1;
            float64 p4 = delta_reduce4_f32(
                v_f32_mac_b(h0b, k1, h0a * k0, 0),
                v_f32_mac_b(h1b, k1, h1a * k0, 0),
                v_f32_mac_b(h2b, k1, h2a * k0, 0),
                v_f32_mac_b(h3b, k1, h3a * k0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 v_raw = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_partial_b((int5){row, hv, t, 0, 0}, v, 3, 0), SW_LINEAR).v1;
            float64 v_dg = v_f32_mov_dual_group_all_b(
                v_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 v4 = v_f32_shuffle_b(v_dg, m_v0123, 0, 0);
            float64 d4 = (v4 - p4) * beta_v;
            float64 d0 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            float64 d1 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            float64 d2 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            float64 d3 = v_f32_mov_dual_group_all_b(d4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
            h0a = v_f32_mac_b(k0, d0, h0a, 0); h0b = v_f32_mac_b(k1, d0, h0b, 0);
            h1a = v_f32_mac_b(k0, d1, h1a, 0); h1b = v_f32_mac_b(k1, d1, h1b, 0);
            h2a = v_f32_mac_b(k0, d2, h2a, 0); h2b = v_f32_mac_b(k1, d2, h2b, 0);
            h3a = v_f32_mac_b(k0, d3, h3a, 0); h3b = v_f32_mac_b(k1, d3, h3b, 0);
            delta_store_state_gen(inter_ssm, row + 0, hv, t, K, h0a, h0b);
            delta_store_state_gen(inter_ssm, row + 1, hv, t, K, h1a, h1b);
            delta_store_state_gen(inter_ssm, row + 2, hv, t, K, h2a, h2b);
            delta_store_state_gen(inter_ssm, row + 3, hv, t, K, h3a, h3b);
            float64 o4 = delta_reduce4_f32(
                v_f32_mac_b(h0b, q1, h0a * q0, 0),
                v_f32_mac_b(h1b, q1, h1a * q0, 0),
                v_f32_mac_b(h2b, q1, h2a * q0, 0),
                v_f32_mac_b(h3b, q1, h3a * q0, 0),
                m_xor4, m_xor2, m_xor1);
            float64 out_v = delta_pack4_mod4(o4, mod4);
            bfloat128 obf = convert_float128_to_bfloat128(
                (float128){out_v, (float64)0.0f}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){row, hv, t, 0, 0}, out, obf, 3, 0);
          } else {
            float64 out_v = 0.0f;
            if (rem > 0) {
              h0a *= decay0; h0b *= decay1;
              float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h0b, k1, h0a * k0, 0));
              float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 0, hv, t, 0, 0}, v));
              float64 dl = (vr_v - pr) * beta_v;
              h0a = v_f32_mac_b(k0, dl, h0a, 0); h0b = v_f32_mac_b(k1, dl, h0b, 0);
              delta_store_state_gen(inter_ssm, row + 0, hv, t, K, h0a, h0b);
              out_v = v_f32_sel_eq_i32_b(lane, 0, v_f32_reduce_nolut_add(v_f32_mac_b(h0b, q1, h0a * q0, 0)), out_v);
            }
            if (rem > 1) {
              h1a *= decay0; h1b *= decay1;
              float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h1b, k1, h1a * k0, 0));
              float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 1, hv, t, 0, 0}, v));
              float64 dl = (vr_v - pr) * beta_v;
              h1a = v_f32_mac_b(k0, dl, h1a, 0); h1b = v_f32_mac_b(k1, dl, h1b, 0);
              delta_store_state_gen(inter_ssm, row + 1, hv, t, K, h1a, h1b);
              out_v = v_f32_sel_eq_i32_b(lane, 1, v_f32_reduce_nolut_add(v_f32_mac_b(h1b, q1, h1a * q0, 0)), out_v);
            }
            if (rem > 2) {
              h2a *= decay0; h2b *= decay1;
              float64 pr = v_f32_reduce_nolut_add(v_f32_mac_b(h2b, k1, h2a * k0, 0));
              float64 vr_v = (float64)s_bf16_ld_g(gen_addr((int5){row + 2, hv, t, 0, 0}, v));
              float64 dl = (vr_v - pr) * beta_v;
              h2a = v_f32_mac_b(k0, dl, h2a, 0); h2b = v_f32_mac_b(k1, dl, h2b, 0);
              delta_store_state_gen(inter_ssm, row + 2, hv, t, K, h2a, h2b);
              out_v = v_f32_sel_eq_i32_b(lane, 2, v_f32_reduce_nolut_add(v_f32_mac_b(h2b, q1, h2a * q0, 0)), out_v);
            }
            bfloat128 obf = convert_float128_to_bfloat128(
                (float128){out_v, (float64)0.0f}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){row, hv, t, 0, 0}, out, obf, (char)(rem - 1), 0);
          }
          prev_step = s;
        }
      }
    }
  }
}
