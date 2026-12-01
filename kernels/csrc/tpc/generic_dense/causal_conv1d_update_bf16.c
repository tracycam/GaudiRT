// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 128-channel (256B cache-line aligned) causal_conv1d_update with
// slot-indexed RMW state update.
// - Fast path (ch_cnt == 128, width == 4, state_len == 3 || 4): packs 4 channels
//   across the 4 dual groups (i, i+32, i+64, i+96) using vector v_bf16_ld_tnsr_b /
//   v_bf16_st_tnsr (zero blocking scalar s_bf16_ld_g/s_bf16_st_g, zero cross-core
//   cache-line conflicts on out or state_out).
// - Never writes to state_out when slot < 0 or slot == pad_slot_id.
#include "../common/tpc_math_safe.h"

static inline float128 conv_load_f32_128(tensor src, int d0, int row_y, int ch_cnt) {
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
      r.v2 = (float64)0.0f;
    }
  }
  return r;
}

typedef struct {
  bfloat128 h0, h1, h2;
} conv_h3_t;

// Extract one 16-channel group across all 4 dual groups (64 channels total:
// base_off + {0, 32, 64, 96} + i for i = 0..15) using pure vector ld_tnsr/st_tnsr.
static inline conv_h3_t conv_state_update_g16x4(
    tensor state_in, tensor state_out, int slot, int base_ch,
    int hist_off, int state_len, bfloat128 x_grp,
    ushort128 lane_mod32, uchar256 m_h0, uchar256 m_h1, uchar256 m_h2, uchar256 m_shift) {
  bfloat128 h0 = (bfloat128)0.0bf;
  bfloat128 h1 = (bfloat128)0.0bf;
  bfloat128 h2 = (bfloat128)0.0bf;
  const unsigned short last_s = (unsigned short)(state_len - 1);
  int5 p0 = {0, base_ch + 0, slot, 0, 0};
  int5 p1 = {0, base_ch + 32, slot, 0, 0};
  int5 p2 = {0, base_ch + 64, slot, 0, 0};
  int5 p3 = {0, base_ch + 96, slot, 0, 0};

  #pragma clang loop unroll(disable)
  for (int i = 0; i < 16; ++i) {
    bfloat128 s0 = v_bf16_ld_tnsr_b(p0, state_in);
    bfloat128 s1 = v_bf16_ld_tnsr_b(p1, state_in);
    bfloat128 s2 = v_bf16_ld_tnsr_b(p2, state_in);
    bfloat128 s3 = v_bf16_ld_tnsr_b(p3, state_in);

    bfloat128 quad = v_bf16_mov_dual_group_all_b(s1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), s0);
    quad = v_bf16_mov_dual_group_all_b(s2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), quad);
    quad = v_bf16_mov_dual_group_all_b(s3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), quad);

    bfloat128 v_h0 = v_bf16_shuffle_b(quad, m_h0, 0, 0);
    bfloat128 v_h1 = v_bf16_shuffle_b(quad, m_h1, 0, 0);
    bfloat128 v_h2 = v_bf16_shuffle_b(quad, m_h2, 0, 0);
    const unsigned short iu = (unsigned short)i;
    h0 = (bfloat128)v_u16_sel_eq_u16_b(lane_mod32, iu, (ushort128)v_h0, (ushort128)h0);
    h1 = (bfloat128)v_u16_sel_eq_u16_b(lane_mod32, iu, (ushort128)v_h1, (ushort128)h1);
    h2 = (bfloat128)v_u16_sel_eq_u16_b(lane_mod32, iu, (ushort128)v_h2, (ushort128)h2);

    bfloat128 shifted = v_bf16_shuffle_b(quad, m_shift, 0, 0);
    uchar256 m_xi = (uchar256)(unsigned char)(128 + i);
    bfloat128 x_i = v_bf16_shuffle_b(x_grp, m_xi, 0, 0);
    bfloat128 nxt = (bfloat128)v_u16_sel_eq_u16_b(
        lane_mod32, last_s, (ushort128)x_i, (ushort128)shifted);

    bfloat128 o1 = v_bf16_mov_dual_group_all_b(nxt, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
    bfloat128 o2 = v_bf16_mov_dual_group_all_b(nxt, 0xffffffff, 2, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
    bfloat128 o3 = v_bf16_mov_dual_group_all_b(nxt, 0xffffffff, 3, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
    v_bf16_st_tnsr(p0, state_out, nxt);
    v_bf16_st_tnsr(p1, state_out, o1);
    v_bf16_st_tnsr(p2, state_out, o2);
    v_bf16_st_tnsr(p3, state_out, o3);

    p0[1] += 1; p1[1] += 1; p2[1] += 1; p3[1] += 1;
  }
  (void)hist_off;
  conv_h3_t res;
  res.h0 = h0; res.h1 = h1; res.h2 = h2;
  return res;
}

void main(tensor x, tensor weight_t, tensor bias, tensor state_indices,
          tensor state_in, tensor state_out, tensor out,
          int has_bias, int apply_silu, int pad_slot_id) {
  const int dim = get_dim_size(x, 0);
  const int state_len = get_dim_size(state_in, 0);
  const int num_slots = get_dim_size(state_in, 2);
  const int width = get_dim_size(weight_t, 1);
  const int hist_len = width - 1;
  const int hist_off = state_len - hist_len;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  const ushort128 lid16 = read_lane_id_2b_b();
  const ushort128 lane_mod32 = lid16 & (unsigned short)31;
  const int sw_swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                        SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

  // Build shuffle masks for fast width==4, state_len in {3, 4} path (bit 7 = enable).
  const uchar256 m_h0 = (uchar256)(unsigned char)(128 + hist_off + 0);
  const uchar256 m_h1 = (uchar256)(unsigned char)(128 + hist_off + 1);
  const uchar256 m_h2 = (uchar256)(unsigned char)(128 + hist_off + 2);
  // Shift lane k <- lane k+1 within 16-lane group (clamped to 15), bit 7 = enable.
  const ushort128 next_l = v_u16_min_b((lid16 & (unsigned short)15) + (unsigned short)1, (unsigned short)15) | (unsigned short)128;
  const uchar256 m_shift = (uchar256)((next_l << 8) | next_l);

  const int fast_w4 = (width == 4 && (state_len == 3 || state_len == 4)) ? 1 : 0;

  for (int b = begin[1]; b < end[1]; ++b) {
    const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, state_indices));
    const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;

    for (int blk = begin[0]; blk < end[0]; ++blk) {
      const int d0 = blk << 7;
      const int ch_cnt = s_i32_min(128, dim - d0);
      if (ch_cnt <= 0) continue;

      if (!valid_slot) {
        bfloat128 bz = (bfloat128)0.0bf;
        if (ch_cnt == 128) {
          v_bf16_st_tnsr((int5){d0, b, 0, 0, 0}, out, bz);
        } else {
          v_bf16_st_tnsr_partial((int5){d0, b, 0, 0, 0}, out, bz, (char)(ch_cnt - 1), 0);
        }
        continue;
      }

      if (ch_cnt == 128 && fast_w4 != 0) {
        bfloat128 x_bf = v_bf16_ld_tnsr_b((int5){d0, b, 0, 0, 0}, x);
        bfloat128 x_g1 = v_bf16_mov_group_b(x_bf, 0xffffffff, sw_swap_g, 0);

        conv_h3_t g0 = conv_state_update_g16x4(state_in, state_out, slot, d0, hist_off, state_len,
                                               x_bf, lane_mod32, m_h0, m_h1, m_h2, m_shift);
        conv_h3_t g1 = conv_state_update_g16x4(state_in, state_out, slot, d0 + 16, hist_off, state_len,
                                               x_g1, lane_mod32, m_h0, m_h1, m_h2, m_shift);

        // Merge group 0 (from g0) and group 1 (from g1 swapped into group 1).
        bfloat128 h0_bf = v_bf16_mov_group_b(g1.h0, 0xffffffff,
            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
            SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g0.h0);
        bfloat128 h1_bf = v_bf16_mov_group_b(g1.h1, 0xffffffff,
            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
            SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g0.h1);
        bfloat128 h2_bf = v_bf16_mov_group_b(g1.h2, 0xffffffff,
            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
            SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g0.h2);

        float128 h0 = convert_bfloat128_to_float128(h0_bf, SW_LINEAR);
        float128 h1 = convert_bfloat128_to_float128(h1_bf, SW_LINEAR);
        float128 h2 = convert_bfloat128_to_float128(h2_bf, SW_LINEAR);
        float128 xv = convert_bfloat128_to_float128(x_bf, SW_LINEAR);

        float128 acc = (has_bias != 0)
                           ? conv_load_f32_128(bias, d0, 0, 128)
                           : (float128){(float64)0.0f, (float64)0.0f};
        float128 w0 = conv_load_f32_128(weight_t, d0, 0, 128);
        float128 w1 = conv_load_f32_128(weight_t, d0, 1, 128);
        float128 w2 = conv_load_f32_128(weight_t, d0, 2, 128);
        float128 w3 = conv_load_f32_128(weight_t, d0, 3, 128);

        acc.v1 = v_f32_mac_b(h0.v1, w0.v1, acc.v1, 0);
        acc.v2 = v_f32_mac_b(h0.v2, w0.v2, acc.v2, 0);
        acc.v1 = v_f32_mac_b(h1.v1, w1.v1, acc.v1, 0);
        acc.v2 = v_f32_mac_b(h1.v2, w1.v2, acc.v2, 0);
        acc.v1 = v_f32_mac_b(h2.v1, w2.v1, acc.v1, 0);
        acc.v2 = v_f32_mac_b(h2.v2, w2.v2, acc.v2, 0);
        acc.v1 = v_f32_mac_b(xv.v1, w3.v1, acc.v1, 0);
        acc.v2 = v_f32_mac_b(xv.v2, w3.v2, acc.v2, 0);

        if (apply_silu != 0) {
          acc.v1 = acc.v1 * tpc_sigmoid_f32_safe(acc.v1);
          acc.v2 = acc.v2 * tpc_sigmoid_f32_safe(acc.v2);
        }
        v_bf16_st_tnsr((int5){d0, b, 0, 0, 0}, out,
                       convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE));
        continue;
      }

      // General path: arbitrary width <= 9, state_len, or partial ch_cnt < 128.
      const int64 lane = (int64)read_lane_id_4b_b();
      bfloat128 x_bf = (ch_cnt == 128)
                           ? v_bf16_ld_tnsr_b((int5){d0, b, 0, 0, 0}, x)
                           : v_bf16_ld_tnsr_partial_b((int5){d0, b, 0, 0, 0}, x, (char)(ch_cnt - 1), 0);
      float128 xv = convert_bfloat128_to_float128(x_bf, SW_LINEAR);
      float128 acc = (has_bias != 0)
                         ? conv_load_f32_128(bias, d0, 0, ch_cnt)
                         : (float128){(float64)0.0f, (float64)0.0f};
      const int n0 = s_i32_min(64, ch_cnt);
      for (int t_w = 0; t_w < hist_len; ++t_w) {
        const int s_idx = hist_off + t_w;
        float64 h_a = 0.0f, h_b = 0.0f;
        for (int i = 0; i < n0; ++i) {
          float s_val = s_bf16_ld_g(gen_addr((int5){s_idx, d0 + i, slot, 0, 0}, state_in));
          h_a = v_f32_sel_eq_i32_b(lane, i, s_val, h_a);
        }
        for (int i = 64; i < ch_cnt; ++i) {
          float s_val = s_bf16_ld_g(gen_addr((int5){s_idx, d0 + i, slot, 0, 0}, state_in));
          h_b = v_f32_sel_eq_i32_b(lane, i - 64, s_val, h_b);
        }
        float128 w_v = conv_load_f32_128(weight_t, d0, t_w, ch_cnt);
        acc.v1 = v_f32_mac_b(h_a, w_v.v1, acc.v1, 0);
        acc.v2 = v_f32_mac_b(h_b, w_v.v2, acc.v2, 0);
      }
      {
        float128 w_last = conv_load_f32_128(weight_t, d0, hist_len, ch_cnt);
        acc.v1 = v_f32_mac_b(xv.v1, w_last.v1, acc.v1, 0);
        acc.v2 = v_f32_mac_b(xv.v2, w_last.v2, acc.v2, 0);
      }
      if (apply_silu != 0) {
        acc.v1 = acc.v1 * tpc_sigmoid_f32_safe(acc.v1);
        acc.v2 = acc.v2 * tpc_sigmoid_f32_safe(acc.v2);
      }
      bfloat128 obf = convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE);
      if (ch_cnt == 128) {
        v_bf16_st_tnsr((int5){d0, b, 0, 0, 0}, out, obf);
      } else {
        v_bf16_st_tnsr_partial((int5){d0, b, 0, 0, 0}, out, obf, (char)(ch_cnt - 1), 0);
      }
      if (state_len > 0) {
        for (int i = 0; i < ch_cnt; ++i) {
          const int ch = d0 + i;
          for (int s = 0; s < state_len - 1; ++s) {
            bf16 nxt = (bf16)s_bf16_ld_g(gen_addr((int5){s + 1, ch, slot, 0, 0}, state_in));
            s_bf16_st_g(gen_addr((int5){s, ch, slot, 0, 0}, state_out), nxt);
          }
          bf16 cur_x = (bf16)s_bf16_ld_g(gen_addr((int5){ch, b, 0, 0, 0}, x));
          s_bf16_st_g(gen_addr((int5){state_len - 1, ch, slot, 0, 0}, state_out), cur_x);
        }
      }
    }
  }
}
