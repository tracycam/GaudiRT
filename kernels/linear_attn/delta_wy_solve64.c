// SPDX-License-Identifier: Apache-2.0
// Scalar WY Chunked Prefill Stage 3 (C = 64, 0-LUT, High-Throughput Fused prep_m + solve64):
// Computes sequence-isolated decay masks + 64x64 unit-lower-triangular WY inverse
// (I + M_strict) L_inv = I strictly in VRF + 16 KiB VLM with:
//   - ZERO m_strict SRAM roundtrip
//   - ZERO scalar global/SRAM loads inside the 64-row loop (pure-VRF broadcast!)
//   - 8-way unrolled 4-accumulator (acc0..acc3) forward substitution hiding FMA latency
#include "tpc_delta_common.h"

static inline float64 wy_select_dg_f32(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 wy_select_dg_i32(int64 v, int dg) {
  if (dg == 0) return v_i32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_i32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

void main(tensor kkt_f32, tensor qkt_f32, tensor gate_meta, tensor seq_meta,
          tensor a_causal, tensor neg_a_causal, tensor l_beta, tensor l_beta_g,
          int B_hk, int hk_cnt) {
  const int B_hv = get_dim_size(a_causal, 2);
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();
  const int sw_all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                        SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

  const uchar256 sh0 = (uchar256)((uint64)(128u * 0x01010101u));
  const uchar256 sh1 = (uchar256)((uint64)(129u * 0x01010101u));
  const uchar256 sh2 = (uchar256)((uint64)(130u * 0x01010101u));
  const uchar256 sh3 = (uchar256)((uint64)(131u * 0x01010101u));
  const uchar256 sh4 = (uchar256)((uint64)(132u * 0x01010101u));
  const uchar256 sh5 = (uchar256)((uint64)(133u * 0x01010101u));
  const uchar256 sh6 = (uchar256)((uint64)(134u * 0x01010101u));
  const uchar256 sh7 = (uchar256)((uint64)(135u * 0x01010101u));

  float64 vlm_linv[63];

  for (int bc = begin[0]; bc < end[0]; ++bc) {
    if (bc >= B_hv) continue;
    const int g     = bc / B_hk;
    const int hkc   = bc - g * B_hk;
    const int c_loc = hkc / hk_cnt;

    float64 gamma_j = v_f32_ld_tnsr_b((int5){0, 0, bc, 0, 0}, gate_meta);
    float64 beta_j  = v_f32_ld_tnsr_b((int5){0, 1, bc, 0, 0}, gate_meta);
    float64 betag_j = v_f32_ld_tnsr_b((int5){0, 2, bc, 0, 0}, gate_meta);
    int64   seq_j   = v_i32_ld_tnsr_b((int5){0, c_loc, 0, 0, 0}, seq_meta);

    #pragma clang loop unroll(disable)
    for (int i = 0; i < 64; ++i) {
      // Broadcast seq_i, gamma_i, beta_i purely in VRF (zero scalar SRAM loads!).
      const int idg = i >> 4;
      const uchar256 sh_i = (uchar256)((uint64)((128u + (unsigned)(i & 7)) * 0x01010101u));

      int64 seq_dg = wy_select_dg_i32(seq_j, idg);
      int64 seq_g  = ((i & 8) == 0)
                         ? v_i32_mov_group_b(seq_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, seq_dg)
                         : v_i32_mov_group_b(seq_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, seq_dg);
      int64 seq_i  = v_i32_shuffle_b(seq_g, sh_i, 0, 0);

      float64 gam_dg  = wy_select_dg_f32(gamma_j, idg);
      float64 gam_g   = ((i & 8) == 0)
                            ? v_f32_mov_group_b(gam_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, gam_dg)
                            : v_f32_mov_group_b(gam_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, gam_dg);
      float64 gamma_i = v_f32_shuffle_b(gam_g, sh_i, 0, 0);

      float64 bet_dg  = wy_select_dg_f32(beta_j, idg);
      float64 bet_g   = ((i & 8) == 0)
                            ? v_f32_mov_group_b(bet_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, bet_dg)
                            : v_f32_mov_group_b(bet_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, bet_dg);
      float64 beta_i  = v_f32_shuffle_b(bet_g, sh_i, 0, 0);

      int64 valid_seq = v_i32_sel_geq_i32_b(seq_i, 0, 1, 0);
      int64 same_seq  = v_i32_sel_eq_i32_b(seq_j, seq_i, valid_seq, 0);
      int64 mask_c    = v_i32_sel_leq_i32_b(lane, i, same_seq, 0);
      int64 mask_s    = v_i32_sel_less_i32_b(lane, i, same_seq, 0);

      float64 diff     = v_f32_sel_eq_i32_b(mask_c, 1, gamma_i - gamma_j, 0.0f);
      float64 exp_d    = tpc_exp_f32_safe(diff);
      float64 g_causal = v_f32_sel_eq_i32_b(mask_c, 1, exp_d, 0.0f);
      float64 g_strict = v_f32_sel_eq_i32_b(mask_s, 1, exp_d, 0.0f);

      float64 kkt_row = v_f32_ld_tnsr_b((int5){0, i, hkc, 0, 0}, kkt_f32);
      float64 qkt_row = v_f32_ld_tnsr_b((int5){0, i, hkc, 0, 0}, qkt_f32);

      float64 nm_row = -(beta_i * g_strict * kkt_row);
      float64 a_row  = g_causal * qkt_row;

      bfloat128 a_bf  = convert_float128_to_bfloat128((float128){a_row, 0.0f}, SW_LINEAR | SW_RHNE);
      bfloat128 na_bf = convert_float128_to_bfloat128((float128){-a_row, 0.0f}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, a_causal, a_bf, 63, 0);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, neg_a_causal, na_bf, 63, 0);

      // 8-way unrolled 4-accumulator forward substitution hiding Gaudi2's 4-cycle FMA latency!
      float64 acc0 = v_f32_sel_eq_i32_b(lane, i, 1.0f, 0.0f);
      float64 acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      const int full_end = i & ~7;

      #pragma clang loop unroll(disable)
      for (int k_blk = 0; k_blk < full_end; k_blk += 8) {
        float64 m_dg = wy_select_dg_f32(nm_row, k_blk >> 4);
        float64 m_g  = ((k_blk & 8) == 0)
                           ? v_f32_mov_group_b(m_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, m_dg)
                           : v_f32_mov_group_b(m_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, m_dg);
        float64 m0 = v_f32_shuffle_b(m_g, sh0, 0, 0);
        float64 m1 = v_f32_shuffle_b(m_g, sh1, 0, 0);
        float64 m2 = v_f32_shuffle_b(m_g, sh2, 0, 0);
        float64 m3 = v_f32_shuffle_b(m_g, sh3, 0, 0);
        acc0 = v_f32_mac_b(vlm_linv[k_blk + 0], m0, acc0, 0);
        acc1 = v_f32_mac_b(vlm_linv[k_blk + 1], m1, acc1, 0);
        acc2 = v_f32_mac_b(vlm_linv[k_blk + 2], m2, acc2, 0);
        acc3 = v_f32_mac_b(vlm_linv[k_blk + 3], m3, acc3, 0);
        float64 m4 = v_f32_shuffle_b(m_g, sh4, 0, 0);
        float64 m5 = v_f32_shuffle_b(m_g, sh5, 0, 0);
        float64 m6 = v_f32_shuffle_b(m_g, sh6, 0, 0);
        float64 m7 = v_f32_shuffle_b(m_g, sh7, 0, 0);
        acc0 = v_f32_mac_b(vlm_linv[k_blk + 4], m4, acc0, 0);
        acc1 = v_f32_mac_b(vlm_linv[k_blk + 5], m5, acc1, 0);
        acc2 = v_f32_mac_b(vlm_linv[k_blk + 6], m6, acc2, 0);
        acc3 = v_f32_mac_b(vlm_linv[k_blk + 7], m7, acc3, 0);
      }

      if (full_end < i) {
        float64 m_dg = wy_select_dg_f32(nm_row, full_end >> 4);
        float64 m_g  = ((full_end & 8) == 0)
                           ? v_f32_mov_group_b(m_dg, 0xffffffff, SW_GROUP1_EN | sw_all_dg, m_dg)
                           : v_f32_mov_group_b(m_dg, 0xffffffff, SW_GROUP0_EN | sw_all_dg, m_dg);
        const int rem = i - full_end;
        if (rem > 0) acc0 = v_f32_mac_b(vlm_linv[full_end + 0], v_f32_shuffle_b(m_g, sh0, 0, 0), acc0, 0);
        if (rem > 1) acc1 = v_f32_mac_b(vlm_linv[full_end + 1], v_f32_shuffle_b(m_g, sh1, 0, 0), acc1, 0);
        if (rem > 2) acc2 = v_f32_mac_b(vlm_linv[full_end + 2], v_f32_shuffle_b(m_g, sh2, 0, 0), acc2, 0);
        if (rem > 3) acc3 = v_f32_mac_b(vlm_linv[full_end + 3], v_f32_shuffle_b(m_g, sh3, 0, 0), acc3, 0);
        if (rem > 4) acc0 = v_f32_mac_b(vlm_linv[full_end + 4], v_f32_shuffle_b(m_g, sh4, 0, 0), acc0, 0);
        if (rem > 5) acc1 = v_f32_mac_b(vlm_linv[full_end + 5], v_f32_shuffle_b(m_g, sh5, 0, 0), acc1, 0);
        if (rem > 6) acc2 = v_f32_mac_b(vlm_linv[full_end + 6], v_f32_shuffle_b(m_g, sh6, 0, 0), acc2, 0);
      }

      float64 row_i = (acc0 + acc1) + (acc2 + acc3);
      if (i < 63) {
        vlm_linv[i] = row_i;
      }

      bfloat128 lb_bf = convert_float128_to_bfloat128(
          (float128){row_i * beta_j, 0.0f}, SW_LINEAR | SW_RHNE);
      bfloat128 lbg_bf = convert_float128_to_bfloat128(
          (float128){row_i * betag_j, 0.0f}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, l_beta, lb_bf, 63, 0);
      v_bf16_st_tnsr_partial((int5){0, i, bc, 0, 0}, l_beta_g, lbg_bf, 63, 0);
    }
  }
}
