// SPDX-License-Identifier: Apache-2.0
// Scalar WY MME-Scan Post-Chunk Epilogue & Pure-VRF 64x64 Transpose (0-LUT):
// Fuses all post-GEMM-A/B chunk work into ONE 24-core dispatch (hv_cnt * ceil(V/64) tiles):
//   1. Coalesced 64-BF16 (128B) write of `out = bf16(o_intra[c_loc])` for active tokens [i0, i1)
//   2. Computes `d = u_bf16[c_loc] - ws_f32` (zeroed outside [i0, i1)) and transposes
//      [64, vc] -> [vc, 64] purely in VRF + 16 KiB VLM -> `d_t_bf16[hv_s, v0..v0+vc-1, 0..63]`
//   3. Scales `S_f32[hv_s, v0..v0+vc-1, K] *= exp(gamma_end)` in-place ready for MME GEMM C RMW!
#include "tpc_delta_common.h"

static inline float64 wy_post_select_dg(float64 v, int dg) {
  if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 wy_shuf_g8(float64 x, uchar256 mask, int sw_swap, int sw_g1) {
  float64 s0 = v_f32_shuffle_b(x, mask, 0, 0);
  float64 x1 = v_f32_mov_group_b(x, 0xffffffff, sw_swap, 0);
  float64 s1 = v_f32_shuffle_b(x1, mask, 0, 0);
  return v_f32_mov_group_b(s1, 0xffffffff, sw_g1, s0);
}

static inline float64 wy_post_load_row(tensor o_intra, tensor u_bf16, tensor ws_f32, tensor out,
                                       int v0, int hv, int hv_s, int bc, int t_base,
                                       int i, int i0, int i1, char vc_m1) {
  if (i < i0 || i >= i1) {
    return 0.0f;
  }
  float64 oi = v_f32_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, o_intra, vc_m1, 0);
  v_bf16_st_tnsr_partial((int5){v0, hv, t_base + i, 0, 0}, out,
                         convert_float128_to_bfloat128((float128){oi, 0.0f}, SW_LINEAR | SW_RHNE),
                         vc_m1, 0);
  float64 uv = convert_bfloat128_to_float128(
      v_bf16_ld_tnsr_partial_b((int5){v0, i, bc, 0, 0}, u_bf16, vc_m1, 0), SW_LINEAR).v1;
  float64 wv = v_f32_ld_tnsr_partial_b((int5){v0, i, hv_s, 0, 0}, ws_f32, vc_m1, 0);
  return uv - wv;
}

void main(tensor o_intra, tensor u_bf16, tensor ws_f32, tensor gate_meta,
          tensor query_start_loc, tensor cache_indices,
          tensor s_f32, tensor d_t_bf16, tensor out,
          int num_slots, int pad_slot_id,
          int hk_begin, int hk_cnt, int gqa_ratio, int B_hk,
          int c_begin, int c_loc, int v_blks) {
  const int K       = get_dim_size(s_f32, 0);
  const int V       = get_dim_size(out, 0);
  const int T_total = get_dim_size(out, 2);
  const int hv_cnt  = hk_cnt * gqa_ratio;
  const int total_tiles = hv_cnt * v_blks;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 b0  = lid & 1u;
  const uint64 b1  = lid & 2u;
  const uint64 b2  = lid & 4u;
  const uchar256 m_xor1 = (uchar256)((128u + (g8 ^ 1u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((128u + (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor4 = (uchar256)((128u + (g8 ^ 4u)) * 0x01010101u);
  const uchar256 sh0    = (uchar256)((uint64)(128u * 0x01010101u));
  const int sw_all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                        SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const int sw_swap = SW_GROUP0_EN | SW_GROUP1_EN | sw_all_dg;
  const int sw_g1   = SW_GROUP1_EN | sw_all_dg;

  const int start    = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, query_start_loc));
  const int seq_end0 = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, query_start_loc));
  const int seq_end  = s_i32_min(seq_end0, T_total);
  const int slot     = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cache_indices));
  const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;

  const int t_base = (c_begin + c_loc) << 6;
  const int i0 = s_i32_max(0, start - t_base);
  const int i1 = s_i32_min(64, seq_end - t_base);
  const char c0_k = (char)(s_i32_min(64, K) - 1);
  const char c1_k = (char)(s_i32_max(1, K - 64) - 1);

  // 16 KiB VLM holding 8x8-transposed blocks z[tb*8 + k] (tb=0..7, k=0..7).
  float64 vlm_t[64];

  for (int tid = begin[0]; tid < end[0]; ++tid) {
    if (tid >= total_tiles) continue;
    const int hv_s   = tid / v_blks;
    const int vb     = tid - hv_s * v_blks;
    const int g      = hv_s / hk_cnt;
    const int hk_loc = hv_s - g * hk_cnt;
    const int hv     = (hk_begin + hk_loc) * gqa_ratio + g;
    const int bc     = g * B_hk + c_loc * hk_cnt + hk_loc;

    const int v0 = vb << 6;
    const int vc = s_i32_min(64, V - v0);
    if (vc <= 0) continue;
    const char vc_m1 = (char)(vc - 1);

    if (!valid_slot || i0 >= i1) {
      bfloat128 zb = (bfloat128)0.0bf;
      if (!valid_slot && i0 < i1) {
        #pragma clang loop unroll(disable)
        for (int i = i0; i < i1; ++i) {
          v_bf16_st_tnsr_partial((int5){v0, hv, t_base + i, 0, 0}, out, zb, vc_m1, 0);
        }
      }
      #pragma clang loop unroll(disable)
      for (int c = 0; c < vc; ++c) {
        v_bf16_st_tnsr_partial((int5){0, v0 + c, hv_s, 0, 0}, d_t_bf16, zb, 63, 0);
      }
      continue;
    }

    // Phase 1: load o_intra -> store out, compute d = u - ws, and run 8x8 in-VRF block transpose.
    #pragma clang loop unroll(disable)
    for (int tb = 0; tb < 8; ++tb) {
      const int ib = tb << 3;
      float64 r0 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 0, i0, i1, vc_m1);
      float64 r1 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 1, i0, i1, vc_m1);
      float64 r2 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 2, i0, i1, vc_m1);
      float64 r3 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 3, i0, i1, vc_m1);
      float64 r4 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 4, i0, i1, vc_m1);
      float64 r5 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 5, i0, i1, vc_m1);
      float64 r6 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 6, i0, i1, vc_m1);
      float64 r7 = wy_post_load_row(o_intra, u_bf16, ws_f32, out, v0, hv, hv_s, bc, t_base, ib + 7, i0, i1, vc_m1);

      // Stage A: 2x2 transpose across all 8 groups simultaneously
      float64 p0 = v_f32_sel_eq_u32_b(b0, 0u, r0, wy_shuf_g8(r1, m_xor1, sw_swap, sw_g1));
      float64 p1 = v_f32_sel_eq_u32_b(b0, 0u, wy_shuf_g8(r0, m_xor1, sw_swap, sw_g1), r1);
      float64 p2 = v_f32_sel_eq_u32_b(b0, 0u, r2, wy_shuf_g8(r3, m_xor1, sw_swap, sw_g1));
      float64 p3 = v_f32_sel_eq_u32_b(b0, 0u, wy_shuf_g8(r2, m_xor1, sw_swap, sw_g1), r3);
      float64 p4 = v_f32_sel_eq_u32_b(b0, 0u, r4, wy_shuf_g8(r5, m_xor1, sw_swap, sw_g1));
      float64 p5 = v_f32_sel_eq_u32_b(b0, 0u, wy_shuf_g8(r4, m_xor1, sw_swap, sw_g1), r5);
      float64 p6 = v_f32_sel_eq_u32_b(b0, 0u, r6, wy_shuf_g8(r7, m_xor1, sw_swap, sw_g1));
      float64 p7 = v_f32_sel_eq_u32_b(b0, 0u, wy_shuf_g8(r6, m_xor1, sw_swap, sw_g1), r7);

      // Stage B: 4x4 transpose across all 8 groups simultaneously
      float64 q0 = v_f32_sel_eq_u32_b(b1, 0u, p0, wy_shuf_g8(p2, m_xor2, sw_swap, sw_g1));
      float64 q2 = v_f32_sel_eq_u32_b(b1, 0u, wy_shuf_g8(p0, m_xor2, sw_swap, sw_g1), p2);
      float64 q1 = v_f32_sel_eq_u32_b(b1, 0u, p1, wy_shuf_g8(p3, m_xor2, sw_swap, sw_g1));
      float64 q3 = v_f32_sel_eq_u32_b(b1, 0u, wy_shuf_g8(p1, m_xor2, sw_swap, sw_g1), p3);
      float64 q4 = v_f32_sel_eq_u32_b(b1, 0u, p4, wy_shuf_g8(p6, m_xor2, sw_swap, sw_g1));
      float64 q6 = v_f32_sel_eq_u32_b(b1, 0u, wy_shuf_g8(p4, m_xor2, sw_swap, sw_g1), p6);
      float64 q5 = v_f32_sel_eq_u32_b(b1, 0u, p5, wy_shuf_g8(p7, m_xor2, sw_swap, sw_g1));
      float64 q7 = v_f32_sel_eq_u32_b(b1, 0u, wy_shuf_g8(p5, m_xor2, sw_swap, sw_g1), p7);

      // Stage C: 8x8 transpose across all 8 groups simultaneously -> VLM
      vlm_t[ib + 0] = v_f32_sel_eq_u32_b(b2, 0u, q0, wy_shuf_g8(q4, m_xor4, sw_swap, sw_g1));
      vlm_t[ib + 4] = v_f32_sel_eq_u32_b(b2, 0u, wy_shuf_g8(q0, m_xor4, sw_swap, sw_g1), q4);
      vlm_t[ib + 1] = v_f32_sel_eq_u32_b(b2, 0u, q1, wy_shuf_g8(q5, m_xor4, sw_swap, sw_g1));
      vlm_t[ib + 5] = v_f32_sel_eq_u32_b(b2, 0u, wy_shuf_g8(q1, m_xor4, sw_swap, sw_g1), q5);
      vlm_t[ib + 2] = v_f32_sel_eq_u32_b(b2, 0u, q2, wy_shuf_g8(q6, m_xor4, sw_swap, sw_g1));
      vlm_t[ib + 6] = v_f32_sel_eq_u32_b(b2, 0u, wy_shuf_g8(q2, m_xor4, sw_swap, sw_g1), q6);
      vlm_t[ib + 3] = v_f32_sel_eq_u32_b(b2, 0u, q3, wy_shuf_g8(q7, m_xor4, sw_swap, sw_g1));
      vlm_t[ib + 7] = v_f32_sel_eq_u32_b(b2, 0u, wy_shuf_g8(q3, m_xor4, sw_swap, sw_g1), q7);
    }

    // Phase 2: assemble transposed rows d_t_bf16[hv_s, v0 + c, 0..63] from VLM!
    #pragma clang loop unroll(disable)
    for (int c = 0; c < vc; ++c) {
      const int grp = c >> 3;
      const int k   = c & 7;
      const int dg  = grp >> 1;
      const int sg  = grp & 1;

      float64 e0 = wy_post_select_dg(vlm_t[0 * 8 + k], dg);
      float64 o1 = wy_post_select_dg(vlm_t[1 * 8 + k], dg);
      float64 e2 = wy_post_select_dg(vlm_t[2 * 8 + k], dg);
      float64 o3 = wy_post_select_dg(vlm_t[3 * 8 + k], dg);
      float64 e4 = wy_post_select_dg(vlm_t[4 * 8 + k], dg);
      float64 o5 = wy_post_select_dg(vlm_t[5 * 8 + k], dg);
      float64 e6 = wy_post_select_dg(vlm_t[6 * 8 + k], dg);
      float64 o7 = wy_post_select_dg(vlm_t[7 * 8 + k], dg);

      float64 pr01, pr23, pr45, pr67;
      if (sg == 0) {
        pr01 = v_f32_mov_group_b(o1, 0xffffffff, SW_GROUP1_EN | sw_all_dg, e0);
        pr23 = v_f32_mov_group_b(o3, 0xffffffff, SW_GROUP1_EN | sw_all_dg, e2);
        pr45 = v_f32_mov_group_b(o5, 0xffffffff, SW_GROUP1_EN | sw_all_dg, e4);
        pr67 = v_f32_mov_group_b(o7, 0xffffffff, SW_GROUP1_EN | sw_all_dg, e6);
      } else {
        pr01 = v_f32_mov_group_b(e0, 0xffffffff, SW_GROUP0_EN | sw_all_dg, o1);
        pr23 = v_f32_mov_group_b(e2, 0xffffffff, SW_GROUP0_EN | sw_all_dg, o3);
        pr45 = v_f32_mov_group_b(e4, 0xffffffff, SW_GROUP0_EN | sw_all_dg, o5);
        pr67 = v_f32_mov_group_b(e6, 0xffffffff, SW_GROUP0_EN | sw_all_dg, o7);
      }

      float64 row = v_f32_mov_dual_group_all_b(pr23, 0xffffffff, 0, 1, 0, 0, MkWrA(0, 3, 0, 0), pr01);
      row = v_f32_mov_dual_group_all_b(pr45, 0xffffffff, 0, 0, 2, 0, MkWrA(0, 0, 3, 0), row);
      row = v_f32_mov_dual_group_all_b(pr67, 0xffffffff, 0, 0, 0, 3, MkWrA(0, 0, 0, 3), row);

      bfloat128 rbf = convert_float128_to_bfloat128((float128){row, 0.0f}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){0, v0 + c, hv_s, 0, 0}, d_t_bf16, rbf, 63, 0);
    }

    // Phase 3: decay S_f32[hv_s, v0..v0+vc-1, K] in-place before MME GEMM C RMW!
    float64 sd_raw = v_f32_ld_tnsr_partial_b((int5){i1 - 1, 3, bc, 0, 0}, gate_meta, 0, 0);
    float64 sd_dg  = v_f32_mov_dual_group_all_b(sd_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    float64 seg_decay = v_f32_shuffle_b(sd_dg, sh0, 0, 0);
    if (K == 128) {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < vc; ++c) {
        const int vr = v0 + c;
        float64 s0 = v_f32_ld_tnsr_b((int5){0,  vr, hv_s, 0, 0}, s_f32) * seg_decay;
        float64 s1 = v_f32_ld_tnsr_b((int5){64, vr, hv_s, 0, 0}, s_f32) * seg_decay;
        v_f32_st_tnsr((int5){0,  vr, hv_s, 0, 0}, s_f32, s0);
        v_f32_st_tnsr((int5){64, vr, hv_s, 0, 0}, s_f32, s1);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < vc; ++c) {
        const int vr = v0 + c;
        float64 s0 = v_f32_ld_tnsr_partial_b((int5){0, vr, hv_s, 0, 0}, s_f32, c0_k, 0) * seg_decay;
        v_f32_st_tnsr_partial((int5){0, vr, hv_s, 0, 0}, s_f32, s0, c0_k, 0);
        if (K > 64) {
          float64 s1 = v_f32_ld_tnsr_partial_b((int5){64, vr, hv_s, 0, 0}, s_f32, c1_k, 0) * seg_decay;
          v_f32_st_tnsr_partial((int5){64, vr, hv_s, 0, 0}, s_f32, s1, c1_k, 0);
        }
      }
    }
  }
}
