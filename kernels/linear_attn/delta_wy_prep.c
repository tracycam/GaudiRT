// SPDX-License-Identifier: Apache-2.0
// Scalar WY Chunked Prefill Stage 1 (C = 64, 0-LUT, High-Throughput):
// Processes one SRAM stripe covering hk_cnt key-heads x c_cnt chunks:
//   hkc = c_loc * hk_cnt + hk_loc  (so chunk c_loc's heads are contiguous!)
//   bc  = g * B_hk + hkc
// Optimizations:
//   - Hoists active varlen segments once per hkc (zero repeated HBM metadata scans)
//   - 4-token batched delta_reduce4_f32 + 1x tpc_rsqrt_f32_safe for Q & K L2-norm
//   - 2x vector tpc_exp_f32_safe (14 cyc/64 tok) instead of 192 scalar exp calls
//   - 32 KiB VLM bfloat128 q_vlm[64]/k_vlm[64] shared across gqa_ratio value heads
#include "tpc_delta_common.h"

static inline float64 wy_prep_select_dg(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline void wy_store_f32_k_gen(tensor dst, int row_i, int bc, int K,
                                      float64 v0, float64 v1) {
  const int c0 = s_i32_min(64, K) - 1;
  v_f32_st_tnsr_partial((int5){0, row_i, bc, 0, 0}, dst, v0, (char)c0, 0);
  if (K > 64) {
    v_f32_st_tnsr_partial((int5){64, row_i, bc, 0, 0}, dst, v1, (char)(K - 65), 0);
  }
}

static inline void wy_store_bf16_k_gen(tensor dst, int row_i, int bc, int K, bfloat128 v) {
  v_bf16_st_tnsr_partial((int5){0, row_i, bc, 0, 0}, dst, v, (char)(K - 1), 0);
}

static inline void wy_store_bf16_v_zero(tensor dst, int row_i, int bc, int V) {
  bfloat128 zb = (bfloat128)0.0bf;
  #pragma clang loop unroll(disable)
  for (int vo = 0; vo < V; vo += 128) {
    const int vc = s_i32_min(128, V - vo);
    v_bf16_st_tnsr_partial((int5){vo, row_i, bc, 0, 0}, dst, zb, (char)(vc - 1), 0);
  }
}

void main(tensor q, tensor k, tensor v, tensor log_decay, tensor beta,
          tensor query_start_loc, tensor cache_indices,
          tensor q_bf16, tensor k_bf16, tensor v_bf16,
          tensor q_gamma, tensor k_tilde, tensor gate_meta, tensor seq_meta,
          int batch_size, int num_slots, int pad_slot_id,
          int l2_norm_qk, float q_scale,
          int hk_begin, int hk_cnt, int c_begin, int gqa_ratio, int B_hk) {
  const int K       = get_dim_size(q, 0);
  const int T_total = get_dim_size(q, 2);
  const int V       = get_dim_size(v, 0);
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const uint64 lid = read_lane_id_4b_b();
  const int64 lane = (int64)lid;
  const uint64 g8  = lid & 7u;
  const uchar256 m_xor4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const uchar256 sh0 = (uchar256)((uint64)(128u * 0x01010101u));
  const uchar256 sh1 = (uchar256)((uint64)(129u * 0x01010101u));
  const uchar256 sh2 = (uchar256)((uint64)(130u * 0x01010101u));
  const uchar256 sh3 = (uchar256)((uint64)(131u * 0x01010101u));
  const uchar256 sh4 = (uchar256)((uint64)(132u * 0x01010101u));
  const uchar256 sh5 = (uchar256)((uint64)(133u * 0x01010101u));
  const uchar256 sh6 = (uchar256)((uint64)(134u * 0x01010101u));
  const uchar256 sh7 = (uchar256)((uint64)(135u * 0x01010101u));
  const int sw_all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                        SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

  // 32 KiB VLM (50% of 64 KiB VLM): shared normalized q/k across gqa_ratio value heads.
  bfloat128 q_vlm[64];
  bfloat128 k_vlm[64];

  // Small SLM buffers (512 B total) for hoisted active varlen segments.
  int seg_i0[64];
  int seg_i1[64];

  for (int hkc = begin[0]; hkc < end[0]; ++hkc) {
    if (hkc >= B_hk) continue;
    const int c_loc  = hkc / hk_cnt;
    const int hk_loc = hkc - c_loc * hk_cnt;
    const int h_qk   = hk_begin + hk_loc;
    const int c_glob = c_begin + c_loc;
    const int t_base = c_glob << 6;

    // 1. Scan active varlen segments ONCE per hkc & emit seq_meta once per c_loc.
    int64 seq_vec = -1;
    int full_covered = 0;
    int n_segs = 0;
    #pragma clang loop unroll(disable)
    for (int b = 0; b < batch_size; ++b) {
      const int s = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));
      const int e = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
      if (s >= e || e <= t_base || s >= t_base + 64) continue;
      const int sl = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));
      if (sl < 0 || sl == pad_slot_id || sl >= num_slots) continue;

      const int i0 = s_i32_max(0, s - t_base);
      const int i1 = s_i32_min(64, s_i32_min(e, T_total) - t_base);
      if (i0 >= i1) continue;
      if (i0 == 0 && i1 == 64) full_covered = 1;
      if (n_segs < 64) {
        seg_i0[n_segs] = i0;
        seg_i1[n_segs] = i1;
        ++n_segs;
      }
      int64 cand = v_i32_sel_less_i32_b(lane, i1, b, seq_vec);
      seq_vec = v_i32_sel_geq_i32_b(lane, i0, cand, seq_vec);
    }

    if (hk_loc == 0) {
      v_i32_st_tnsr((int5){0, c_loc, 0, 0, 0}, seq_meta, seq_vec);
    }

    // 2. Zero-pad uncovered rows & L2-normalize Q/K ONCE (4-token batched fast path for K==128).
    if (!full_covered) {
      bfloat128 zb = (bfloat128)0.0bf;
      #pragma clang loop unroll(disable)
      for (int i = 0; i < 64; ++i) {
        wy_store_bf16_k_gen(q_bf16, i, hkc, K, zb);
        wy_store_bf16_k_gen(k_bf16, i, hkc, K, zb);
        q_vlm[i] = zb;
        k_vlm[i] = zb;
      }
    }

    const char k_cnt_m1 = (char)(K - 1);
    #pragma clang loop unroll(disable)
    for (int sg = 0; sg < n_segs; ++sg) {
      const int i0 = seg_i0[sg];
      const int i1 = seg_i1[sg];
      int i = i0;

      if (K == 128) {
        // 4-token batched Q/K L2-norm: 2x delta_reduce4_f32 + 2x rsqrt for 4 tokens!
        #pragma clang loop unroll(disable)
        for (; i + 4 <= i1; i += 4) {
          const int t = t_base + i;
          float128 fq0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 0, 0, 0}, q), SW_LINEAR);
          float128 fq1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 1, 0, 0}, q), SW_LINEAR);
          float128 fq2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 2, 0, 0}, q), SW_LINEAR);
          float128 fq3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 3, 0, 0}, q), SW_LINEAR);
          float128 fk0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 0, 0, 0}, k), SW_LINEAR);
          float128 fk1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 1, 0, 0}, k), SW_LINEAR);
          float128 fk2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 2, 0, 0}, k), SW_LINEAR);
          float128 fk3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, h_qk, t + 3, 0, 0}, k), SW_LINEAR);

          float64 qm0, qm1, qm2, qm3, km0, km1, km2, km3;
          if (l2_norm_qk != 0) {
            float64 sq4 = delta_reduce4_f32(
                v_f32_mac_b(fq0.v2, fq0.v2, fq0.v1 * fq0.v1, 0),
                v_f32_mac_b(fq1.v2, fq1.v2, fq1.v1 * fq1.v1, 0),
                v_f32_mac_b(fq2.v2, fq2.v2, fq2.v1 * fq2.v1, 0),
                v_f32_mac_b(fq3.v2, fq3.v2, fq3.v1 * fq3.v1, 0),
                m_xor4, m_xor2, m_xor1);
            float64 qm4 = tpc_rsqrt_f32_safe(sq4 + 1e-6f) * q_scale;
            qm0 = v_f32_mov_dual_group_all_b(qm4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            qm1 = v_f32_mov_dual_group_all_b(qm4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            qm2 = v_f32_mov_dual_group_all_b(qm4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            qm3 = v_f32_mov_dual_group_all_b(qm4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

            float64 sk4 = delta_reduce4_f32(
                v_f32_mac_b(fk0.v2, fk0.v2, fk0.v1 * fk0.v1, 0),
                v_f32_mac_b(fk1.v2, fk1.v2, fk1.v1 * fk1.v1, 0),
                v_f32_mac_b(fk2.v2, fk2.v2, fk2.v1 * fk2.v1, 0),
                v_f32_mac_b(fk3.v2, fk3.v2, fk3.v1 * fk3.v1, 0),
                m_xor4, m_xor2, m_xor1);
            float64 km4 = tpc_rsqrt_f32_safe(sk4 + 1e-6f);
            km0 = v_f32_mov_dual_group_all_b(km4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            km1 = v_f32_mov_dual_group_all_b(km4, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            km2 = v_f32_mov_dual_group_all_b(km4, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            km3 = v_f32_mov_dual_group_all_b(km4, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
          } else {
            qm0 = q_scale; qm1 = q_scale; qm2 = q_scale; qm3 = q_scale;
            km0 = 1.0f;    km1 = 1.0f;    km2 = 1.0f;    km3 = 1.0f;
          }

          bfloat128 qb0 = convert_float128_to_bfloat128((float128){fq0.v1 * qm0, fq0.v2 * qm0}, SW_LINEAR | SW_RHNE);
          bfloat128 qb1 = convert_float128_to_bfloat128((float128){fq1.v1 * qm1, fq1.v2 * qm1}, SW_LINEAR | SW_RHNE);
          bfloat128 qb2 = convert_float128_to_bfloat128((float128){fq2.v1 * qm2, fq2.v2 * qm2}, SW_LINEAR | SW_RHNE);
          bfloat128 qb3 = convert_float128_to_bfloat128((float128){fq3.v1 * qm3, fq3.v2 * qm3}, SW_LINEAR | SW_RHNE);
          bfloat128 kb0 = convert_float128_to_bfloat128((float128){fk0.v1 * km0, fk0.v2 * km0}, SW_LINEAR | SW_RHNE);
          bfloat128 kb1 = convert_float128_to_bfloat128((float128){fk1.v1 * km1, fk1.v2 * km1}, SW_LINEAR | SW_RHNE);
          bfloat128 kb2 = convert_float128_to_bfloat128((float128){fk2.v1 * km2, fk2.v2 * km2}, SW_LINEAR | SW_RHNE);
          bfloat128 kb3 = convert_float128_to_bfloat128((float128){fk3.v1 * km3, fk3.v2 * km3}, SW_LINEAR | SW_RHNE);
          q_vlm[i + 0] = qb0; q_vlm[i + 1] = qb1; q_vlm[i + 2] = qb2; q_vlm[i + 3] = qb3;
          k_vlm[i + 0] = kb0; k_vlm[i + 1] = kb1; k_vlm[i + 2] = kb2; k_vlm[i + 3] = kb3;
          v_bf16_st_tnsr((int5){0, i + 0, hkc, 0, 0}, q_bf16, qb0);
          v_bf16_st_tnsr((int5){0, i + 1, hkc, 0, 0}, q_bf16, qb1);
          v_bf16_st_tnsr((int5){0, i + 2, hkc, 0, 0}, q_bf16, qb2);
          v_bf16_st_tnsr((int5){0, i + 3, hkc, 0, 0}, q_bf16, qb3);
          v_bf16_st_tnsr((int5){0, i + 0, hkc, 0, 0}, k_bf16, kb0);
          v_bf16_st_tnsr((int5){0, i + 1, hkc, 0, 0}, k_bf16, kb1);
          v_bf16_st_tnsr((int5){0, i + 2, hkc, 0, 0}, k_bf16, kb2);
          v_bf16_st_tnsr((int5){0, i + 3, hkc, 0, 0}, k_bf16, kb3);
        }
      }

      // Tail tokens (or general K < 128).
      #pragma clang loop unroll(disable)
      for (; i < i1; ++i) {
        const int t = t_base + i;
        float128 fq = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, q, k_cnt_m1, 0), SW_LINEAR);
        float128 fk = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){0, h_qk, t, 0, 0}, k, k_cnt_m1, 0), SW_LINEAR);
        float64 q0 = fq.v1, q1 = fq.v2, k0 = fk.v1, k1 = fk.v2;
        if (K < 64) {
          q0 = v_f32_sel_less_i32_b(lane, K, q0, 0.0f); q1 = 0.0f;
          k0 = v_f32_sel_less_i32_b(lane, K, k0, 0.0f); k1 = 0.0f;
        } else if (K < 128) {
          q1 = v_f32_sel_less_i32_b(lane, K - 64, q1, 0.0f);
          k1 = v_f32_sel_less_i32_b(lane, K - 64, k1, 0.0f);
        }
        if (l2_norm_qk != 0) {
          float64 sq = v_f32_reduce_nolut_add(v_f32_mac_b(q1, q1, q0 * q0, 0));
          float64 qm = tpc_rsqrt_f32_safe(sq + 1e-6f) * q_scale;
          q0 *= qm; q1 *= qm;
          float64 sk = v_f32_reduce_nolut_add(v_f32_mac_b(k1, k1, k0 * k0, 0));
          float64 km = tpc_rsqrt_f32_safe(sk + 1e-6f);
          k0 *= km; k1 *= km;
        } else {
          q0 *= q_scale; q1 *= q_scale;
        }
        bfloat128 qb = convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE);
        bfloat128 kb = convert_float128_to_bfloat128((float128){k0, k1}, SW_LINEAR | SW_RHNE);
        q_vlm[i] = qb; k_vlm[i] = kb;
        wy_store_bf16_k_gen(q_bf16, i, hkc, K, qb);
        wy_store_bf16_k_gen(k_bf16, i, hkc, K, kb);
      }
    }

    // 3. For each paired value head g in [0, gqa_ratio):
    //    compute cumulative gamma in SLM + 2x vector tpc_exp_f32_safe + emit q_gamma, k_tilde, v_bf16.
    #pragma clang loop unroll(disable)
    for (int g = 0; g < gqa_ratio; ++g) {
      const int hv = h_qk * gqa_ratio + g;
      const int bc = g * B_hk + hkc;

      if (!full_covered) {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 64; ++i) {
          wy_store_f32_k_gen(q_gamma, i, bc, K, 0.0f, 0.0f);
          wy_store_f32_k_gen(k_tilde, i, bc, K, 0.0f, 0.0f);
          wy_store_bf16_v_zero(v_bf16, i, bc, V);
        }
      }

      float64 gamma_vec     = 0.0f;
      float64 beta_vec      = 0.0f;
      float64 gamma_end_vec = 0.0f;

      // Pass 3a: vector tensor loads (v_f32_ld_tnsr_partial_b) of log_decay & beta
      // (avoids Gaudi2 scalar ld_g HBM MSHR bottleneck -> 12x faster than s_f32_ld_g!).
      #pragma clang loop unroll(disable)
      for (int sg = 0; sg < n_segs; ++sg) {
        const int i0 = seg_i0[sg];
        const int i1 = seg_i1[sg];
        float64 g_acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (int j = i0; j < i1; ++j) {
          const int t = t_base + j;
          float64 gv = v_f32_ld_tnsr_partial_b((int5){hv, t, 0, 0, 0}, log_decay, 0, 0);
          float64 bv = v_f32_ld_tnsr_partial_b((int5){hv, t, 0, 0, 0}, beta, 0, 0);
          g_acc += gv;
          float64 gd = v_f32_mov_dual_group_all_b(g_acc, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
          float64 bd = v_f32_mov_dual_group_all_b(bv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
          gamma_vec = v_f32_sel_eq_i32_b(lane, j, v_f32_shuffle_b(gd, sh0, 0, 0), gamma_vec);
          beta_vec  = v_f32_sel_eq_i32_b(lane, j, v_f32_shuffle_b(bd, sh0, 0, 0), beta_vec);
        }
        float64 ge = v_f32_mov_dual_group_all_b(g_acc, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        ge = v_f32_shuffle_b(ge, sh0, 0, 0);
        int64 in_seg = v_i32_sel_less_i32_b(lane, i1, 1, 0);
        in_seg = v_i32_sel_geq_i32_b(lane, i0, in_seg, 0);
        gamma_end_vec = v_f32_sel_eq_i32_b(in_seg, 1, ge, gamma_end_vec);
      }

      // Compute ALL 64 exp(gamma_i) and ALL 64 exp(gamma_end - gamma_i) in 2 vector calls!
      float64 expg_vec  = tpc_exp_f32_safe(gamma_vec);
      float64 betag_vec = beta_vec * expg_vec;
      float64 expr_vec  = tpc_exp_f32_safe(gamma_end_vec - gamma_vec);

      v_f32_st_tnsr((int5){0, 0, bc, 0, 0}, gate_meta, gamma_vec);
      v_f32_st_tnsr((int5){0, 1, bc, 0, 0}, gate_meta, beta_vec);
      v_f32_st_tnsr((int5){0, 2, bc, 0, 0}, gate_meta, betag_vec);
      v_f32_st_tnsr((int5){0, 3, bc, 0, 0}, gate_meta, expg_vec);

      // Pass 3b: emit q_gamma, k_tilde, and v_bf16 using pure-VRF eg/er broadcasts.
      if (full_covered && K == 128 && V == 128) {
        // Fast path (99% of prefill chunks): 8-token unrolled full-vector stores!
        #pragma clang loop unroll(disable)
        for (int blk = 0; blk < 64; blk += 8) {
          const int dg = blk >> 4;
          float64 eg_dg = wy_prep_select_dg(expg_vec, dg);
          float64 er_dg = wy_prep_select_dg(expr_vec, dg);
          float64 eg_g = ((blk & 8) == 0)
                             ? v_f32_mov_group_b(eg_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, eg_dg)
                             : v_f32_mov_group_b(eg_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, eg_dg);
          float64 er_g = ((blk & 8) == 0)
                             ? v_f32_mov_group_b(er_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, er_dg)
                             : v_f32_mov_group_b(er_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, er_dg);

          #define EMIT_ROW_128(off, sh_mask) do { \
            const int r = blk + (off); \
            float64 eg = v_f32_shuffle_b(eg_g, (sh_mask), 0, 0); \
            float64 er = v_f32_shuffle_b(er_g, (sh_mask), 0, 0); \
            float128 qf = convert_bfloat128_to_float128(q_vlm[r], SW_LINEAR); \
            float128 kf = convert_bfloat128_to_float128(k_vlm[r], SW_LINEAR); \
            bfloat128 bv = v_bf16_ld_tnsr_b((int5){0, hv, t_base + r, 0, 0}, v); \
            v_f32_st_tnsr((int5){0,  r, bc, 0, 0}, q_gamma, qf.v1 * eg); \
            v_f32_st_tnsr((int5){64, r, bc, 0, 0}, q_gamma, qf.v2 * eg); \
            v_f32_st_tnsr((int5){0,  r, bc, 0, 0}, k_tilde, kf.v1 * er); \
            v_f32_st_tnsr((int5){64, r, bc, 0, 0}, k_tilde, kf.v2 * er); \
            v_bf16_st_tnsr((int5){0, r, bc, 0, 0}, v_bf16, bv); \
          } while (0)
          EMIT_ROW_128(0, sh0);
          EMIT_ROW_128(1, sh1);
          EMIT_ROW_128(2, sh2);
          EMIT_ROW_128(3, sh3);
          EMIT_ROW_128(4, sh4);
          EMIT_ROW_128(5, sh5);
          EMIT_ROW_128(6, sh6);
          EMIT_ROW_128(7, sh7);
          #undef EMIT_ROW_128
        }
      } else {
        // General partial-chunk / non-128 K,V path (partial-only helpers, zero nested diamonds).
        #pragma clang loop unroll(disable)
        for (int sg = 0; sg < n_segs; ++sg) {
          const int i0 = seg_i0[sg];
          const int i1 = seg_i1[sg];
          #pragma clang loop unroll(disable)
          for (int i = i0; i < i1; ++i) {
            const int dg = i >> 4;
            float64 eg_dg = wy_prep_select_dg(expg_vec, dg);
            float64 er_dg = wy_prep_select_dg(expr_vec, dg);
            float64 eg_g = ((i & 8) == 0)
                               ? v_f32_mov_group_b(eg_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, eg_dg)
                               : v_f32_mov_group_b(eg_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, eg_dg);
            float64 er_g = ((i & 8) == 0)
                               ? v_f32_mov_group_b(er_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, er_dg)
                               : v_f32_mov_group_b(er_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, er_dg);
            uchar256 shm  = (uchar256)((uint64)((128u + (unsigned)(i & 7)) * 0x01010101u));
            float64 eg = v_f32_shuffle_b(eg_g, shm, 0, 0);
            float64 er = v_f32_shuffle_b(er_g, shm, 0, 0);

            float128 qf = convert_bfloat128_to_float128(q_vlm[i], SW_LINEAR);
            float128 kf = convert_bfloat128_to_float128(k_vlm[i], SW_LINEAR);
            wy_store_f32_k_gen(q_gamma, i, bc, K, qf.v1 * eg, qf.v2 * eg);
            wy_store_f32_k_gen(k_tilde, i, bc, K, kf.v1 * er, kf.v2 * er);

            const int t = t_base + i;
            #pragma clang loop unroll(disable)
            for (int vo = 0; vo < V; vo += 128) {
              const int vc = s_i32_min(128, V - vo);
              bfloat128 bv = v_bf16_ld_tnsr_partial_b((int5){vo, hv, t, 0, 0}, v, (char)(vc - 1), 0);
              v_bf16_st_tnsr_partial((int5){vo, i, bc, 0, 0}, v_bf16, bv, (char)(vc - 1), 0);
            }
          }
        }
      }
    }
  }
}
