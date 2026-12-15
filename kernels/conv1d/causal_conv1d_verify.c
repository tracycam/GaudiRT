// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT 24-core speculative-verify causal Conv1d kernel.
// Reads persistent `conv_state [num_slots, state_len, dim]` READ-ONLY (never mutates it!),
// evaluates `draft_tokens` steps per sequence (linear chain or general tree via optional
// `parent_idx [batch_size, draft_tokens]`), writes `out [batch_size * draft_tokens, dim]`
// and per-step updated windows into `inter_conv [inter_slots, draft_tokens, state_len, dim]`.
#include "causal_conv1d_common.h"

#define CONV_VERIFY_BLOCK(LOAD_W, LOAD_BF16, STORE_BF16)                                    \
  do {                                                                                      \
    float128 bias_v = (has_bias != 0) ? LOAD_W(bias, d0, 0)                                 \
                                      : (float128){(float64)0.0f, (float64)0.0f};           \
    if (width == 4 && (state_len == 3 || state_len == 4)) {                                 \
      float128 w0 = LOAD_W(weight, d0, 0);                                                  \
      float128 w1 = LOAD_W(weight, d0, 1);                                                  \
      float128 w2 = LOAD_W(weight, d0, 2);                                                  \
      float128 w3 = LOAD_W(weight, d0, 3);                                                  \
      for (int b = begin[1]; b < end[1]; ++b) {                                             \
        const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, state_indices));        \
        if (slot < 0 || slot == pad_slot_id || slot >= num_slots) {                         \
          _Pragma("clang loop unroll(disable)")                                             \
          for (int s = 0; s < draft_tokens; ++s) {                                          \
            STORE_BF16(out, d0, b * draft_tokens + s, 0, (bfloat128)0.0bf);                 \
          }                                                                                 \
          continue;                                                                         \
        }                                                                                   \
        bfloat128 init_h0 = LOAD_BF16(conv_state, d0, hist_off + 0, slot);                  \
        bfloat128 init_h1 = LOAD_BF16(conv_state, d0, hist_off + 1, slot);                  \
        bfloat128 init_h2 = LOAD_BF16(conv_state, d0, hist_off + 2, slot);                  \
        bfloat128 h0_bf = init_h0;                                                          \
        bfloat128 h1_bf = init_h1;                                                          \
        bfloat128 h2_bf = init_h2;                                                          \
        int prev_step = -1;                                                                 \
        _Pragma("clang loop unroll(disable)")                                               \
        for (int s = 0; s < draft_tokens; ++s) {                                            \
          const int p = (has_parent != 0)                                                   \
                            ? s_i32_ld_g(gen_addr((int5){s, b, 0, 0, 0}, parent_idx))       \
                            : (s - 1);                                                      \
          if (p != prev_step) {                                                             \
            if (p < 0) {                                                                    \
              h0_bf = init_h0;                                                              \
              h1_bf = init_h1;                                                              \
              h2_bf = init_h2;                                                              \
            } else {                                                                        \
              h2_bf = LOAD_BF16(x, d0, b * draft_tokens + p, 0);                            \
              const int p2 = s_i32_ld_g(gen_addr((int5){p, b, 0, 0, 0}, parent_idx));       \
              if (p2 < 0) {                                                                 \
                h0_bf = init_h1;                                                            \
                h1_bf = init_h2;                                                            \
              } else {                                                                      \
                h1_bf = LOAD_BF16(x, d0, b * draft_tokens + p2, 0);                         \
                const int p3 = s_i32_ld_g(gen_addr((int5){p2, b, 0, 0, 0}, parent_idx));    \
                if (p3 < 0) {                                                               \
                  h0_bf = init_h2;                                                          \
                } else {                                                                    \
                  h0_bf = LOAD_BF16(x, d0, b * draft_tokens + p3, 0);                       \
                }                                                                           \
              }                                                                             \
            }                                                                               \
          }                                                                                 \
          const int t_idx = b * draft_tokens + s;                                           \
          bfloat128 x_bf = LOAD_BF16(x, d0, t_idx, 0);                                      \
          float128 h0 = convert_bfloat128_to_float128(h0_bf, CONV_BF16_SW);                 \
          float128 h1 = convert_bfloat128_to_float128(h1_bf, CONV_BF16_SW);                 \
          float128 h2 = convert_bfloat128_to_float128(h2_bf, CONV_BF16_SW);                 \
          float128 xv = convert_bfloat128_to_float128(x_bf, CONV_BF16_SW);                  \
          float64 a1 = v_f32_mac_b(h0.v1, w0.v1, bias_v.v1, 0);                             \
          float64 a2 = v_f32_mac_b(h0.v2, w0.v2, bias_v.v2, 0);                             \
          a1 = v_f32_mac_b(h1.v1, w1.v1, a1, 0);                                            \
          a2 = v_f32_mac_b(h1.v2, w1.v2, a2, 0);                                            \
          a1 = v_f32_mac_b(h2.v1, w2.v1, a1, 0);                                            \
          a2 = v_f32_mac_b(h2.v2, w2.v2, a2, 0);                                            \
          a1 = v_f32_mac_b(xv.v1, w3.v1, a1, 0);                                            \
          a2 = v_f32_mac_b(xv.v2, w3.v2, a2, 0);                                            \
          if (apply_silu != 0) {                                                            \
            a1 = a1 * tpc_sigmoid_f32_safe(a1);                                             \
            a2 = a2 * tpc_sigmoid_f32_safe(a2);                                             \
          }                                                                                 \
          STORE_BF16(out, d0, t_idx, 0,                                                     \
                     convert_float128_to_bfloat128((float128){a1, a2}, CONV_BF16_SW | SW_RHNE)); \
          if (state_len == 3) {                                                             \
            STORE_BF16(inter_conv, d0, 0, t_idx, h1_bf);                                    \
            STORE_BF16(inter_conv, d0, 1, t_idx, h2_bf);                                    \
            STORE_BF16(inter_conv, d0, 2, t_idx, x_bf);                                     \
          } else {                                                                          \
            STORE_BF16(inter_conv, d0, 0, t_idx, h0_bf);                                    \
            STORE_BF16(inter_conv, d0, 1, t_idx, h1_bf);                                    \
            STORE_BF16(inter_conv, d0, 2, t_idx, h2_bf);                                    \
            STORE_BF16(inter_conv, d0, 3, t_idx, x_bf);                                     \
          }                                                                                 \
          h0_bf = h1_bf;                                                                    \
          h1_bf = h2_bf;                                                                    \
          h2_bf = x_bf;                                                                     \
          prev_step = s;                                                                    \
        }                                                                                   \
      }                                                                                     \
    } else {                                                                                \
      for (int b = begin[1]; b < end[1]; ++b) {                                             \
        const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, state_indices));        \
        if (slot < 0 || slot == pad_slot_id || slot >= num_slots) {                         \
          _Pragma("clang loop unroll(disable)")                                             \
          for (int s = 0; s < draft_tokens; ++s) {                                          \
            STORE_BF16(out, d0, b * draft_tokens + s, 0, (bfloat128)0.0bf);                 \
          }                                                                                 \
          continue;                                                                         \
        }                                                                                   \
        bfloat128 st_buf[64];                                                               \
        _Pragma("clang loop unroll(disable)")                                               \
        for (int r = 0; r < state_len; ++r) {                                               \
          st_buf[r] = LOAD_BF16(conv_state, d0, r, slot);                                   \
        }                                                                                   \
        int prev_step = -1;                                                                 \
        _Pragma("clang loop unroll(disable)")                                               \
        for (int s = 0; s < draft_tokens; ++s) {                                            \
          const int p = (has_parent != 0)                                                   \
                            ? s_i32_ld_g(gen_addr((int5){s, b, 0, 0, 0}, parent_idx))       \
                            : (s - 1);                                                      \
          if (p != prev_step) {                                                             \
            int anc[64];                                                                    \
            int n_anc = 0;                                                                  \
            int cur = p;                                                                    \
            _Pragma("clang loop unroll(disable)")                                           \
            while (cur >= 0 && n_anc < state_len) {                                         \
              anc[n_anc++] = cur;                                                           \
              cur = s_i32_ld_g(gen_addr((int5){cur, b, 0, 0, 0}, parent_idx));              \
            }                                                                               \
            const int n_init = state_len - n_anc;                                           \
            _Pragma("clang loop unroll(disable)")                                           \
            for (int r = 0; r < n_init; ++r) {                                              \
              st_buf[r] = LOAD_BF16(conv_state, d0, r + n_anc, slot);                       \
            }                                                                               \
            _Pragma("clang loop unroll(disable)")                                           \
            for (int a = 0; a < n_anc; ++a) {                                               \
              st_buf[state_len - 1 - a] = LOAD_BF16(x, d0, b * draft_tokens + anc[a], 0);   \
            }                                                                               \
          }                                                                                 \
          const int t_idx = b * draft_tokens + s;                                           \
          bfloat128 x_bf = LOAD_BF16(x, d0, t_idx, 0);                                      \
          float64 a1 = bias_v.v1;                                                           \
          float64 a2 = bias_v.v2;                                                           \
          _Pragma("clang loop unroll(disable)")                                             \
          for (int k = 0; k < hist_len; ++k) {                                              \
            float128 hv = convert_bfloat128_to_float128(st_buf[hist_off + k], CONV_BF16_SW); \
            float128 wv = LOAD_W(weight, d0, k);                                            \
            a1 = v_f32_mac_b(hv.v1, wv.v1, a1, 0);                                          \
            a2 = v_f32_mac_b(hv.v2, wv.v2, a2, 0);                                          \
          }                                                                                 \
          float128 xv = convert_bfloat128_to_float128(x_bf, CONV_BF16_SW);                  \
          float128 wl = LOAD_W(weight, d0, hist_len);                                       \
          a1 = v_f32_mac_b(xv.v1, wl.v1, a1, 0);                                            \
          a2 = v_f32_mac_b(xv.v2, wl.v2, a2, 0);                                            \
          if (apply_silu != 0) {                                                            \
            a1 = a1 * tpc_sigmoid_f32_safe(a1);                                             \
            a2 = a2 * tpc_sigmoid_f32_safe(a2);                                             \
          }                                                                                 \
          STORE_BF16(out, d0, t_idx, 0,                                                     \
                     convert_float128_to_bfloat128((float128){a1, a2}, CONV_BF16_SW | SW_RHNE)); \
          _Pragma("clang loop unroll(disable)")                                             \
          for (int r = 0; r + 1 < state_len; ++r) {                                         \
            st_buf[r] = st_buf[r + 1];                                                      \
            STORE_BF16(inter_conv, d0, r, t_idx, st_buf[r]);                                \
          }                                                                                 \
          st_buf[state_len - 1] = x_bf;                                                     \
          STORE_BF16(inter_conv, d0, state_len - 1, t_idx, x_bf);                           \
          prev_step = s;                                                                    \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  } while (0)

void main(tensor x, tensor weight, tensor bias, tensor state_indices,
          tensor conv_state, tensor inter_conv, tensor out, tensor parent_idx,
          int has_bias, int apply_silu, int pad_slot_id, int draft_tokens, int has_parent) {
  const int dim       = get_dim_size(x, 0);
  const int width     = get_dim_size(weight, 1);
  const int state_len = get_dim_size(conv_state, 1);
  const int num_slots = get_dim_size(conv_state, 2);
  const int hist_len  = width - 1;
  const int hist_off  = state_len - hist_len;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  for (int blk = begin[0]; blk < end[0]; ++blk) {
    const int d0 = blk << 7;
    const int ch_cnt = s_i32_min(128, dim - d0);
    if (ch_cnt <= 0) continue;

    if (ch_cnt == 128) {
#define LW_F(t, c, r)          conv_load_w_full128((t), (c), (r))
#define LB_F(t, c, r, s)       conv_load_bf16_full128((t), (c), (r), (s))
#define SB_F(t, c, r, s, v)    conv_store_bf16_full128((t), (c), (r), (s), (v))
      CONV_VERIFY_BLOCK(LW_F, LB_F, SB_F);
#undef LW_F
#undef LB_F
#undef SB_F
    } else {
#define LW_T(t, c, r)          conv_load_w_tail((t), (c), (r), ch_cnt)
#define LB_T(t, c, r, s)       conv_load_bf16_tail((t), (c), (r), (s), ch_cnt)
#define SB_T(t, c, r, s, v)    conv_store_bf16_tail((t), (c), (r), (s), ch_cnt, (v))
      CONV_VERIFY_BLOCK(LW_T, LB_T, SB_T);
#undef LW_T
#undef LB_T
#undef SB_T
    }
  }
}
