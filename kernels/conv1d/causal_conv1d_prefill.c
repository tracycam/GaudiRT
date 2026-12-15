// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT 24-core variable-length causal Conv1d prefill with true in-place
// conv_state [num_slots, state_len, dim] BF16 (FCD = dim, 256B coalesced).
// Separates full-128 and partial-tail paths to avoid tpc-clang if-conversion predicate
// hazards, and separates read/write phases on in-place conv_state with TPC_COMPILER_BARRIER.
#include "causal_conv1d_common.h"

#define CONV_PREFILL_SAVE_STATE(LOAD_BF16, STORE_BF16)                                     \
  do {                                                                                      \
    const int seq_len = seq_end - start;                                                    \
    if (seq_len <= 0) {                                                                     \
      if (has_init == 0) {                                                                  \
        bfloat128 zb = (bfloat128)0.0bf;                                                    \
        for (int s = 0; s < state_len; ++s) {                                               \
          STORE_BF16(conv_state, d0, s, slot, zb);                                          \
        }                                                                                   \
      }                                                                                     \
    } else {                                                                                \
      /* Phase A: load all final state rows BEFORE writing any row to conv_state. */        \
      bfloat128 st_buf[64];                                                                 \
      _Pragma("clang loop unroll(disable)")                                                 \
      for (int s = 0; s < state_len; ++s) {                                                 \
        const int t_src = seq_end - state_len + s;                                          \
        if (t_src >= start) {                                                               \
          st_buf[s] = LOAD_BF16(x, d0, t_src, 0);                                           \
        } else if (has_init != 0) {                                                         \
          st_buf[s] = LOAD_BF16(conv_state, d0, s + seq_len, slot);                         \
        } else {                                                                            \
          st_buf[s] = (bfloat128)0.0bf;                                                     \
        }                                                                                   \
      }                                                                                     \
      /* Phase B: write all final state rows back to conv_state in-place. */                \
      _Pragma("clang loop unroll(disable)")                                                 \
      for (int s = 0; s < state_len; ++s) {                                                 \
        STORE_BF16(conv_state, d0, s, slot, st_buf[s]);                                     \
      }                                                                                     \
    }                                                                                       \
  } while (0)

#define CONV_PREFILL_BLOCK(LOAD_W, LOAD_BF16, STORE_BF16)                                   \
  do {                                                                                      \
    float128 bias_v = (has_bias != 0) ? LOAD_W(bias, d0, 0)                                 \
                                      : (float128){(float64)0.0f, (float64)0.0f};           \
    if (width == 4) {                                                                       \
      float128 w0 = LOAD_W(weight, d0, 0);                                                  \
      float128 w1 = LOAD_W(weight, d0, 1);                                                  \
      float128 w2 = LOAD_W(weight, d0, 2);                                                  \
      float128 w3 = LOAD_W(weight, d0, 3);                                                  \
      for (int b = begin[1]; b < end[1]; ++b) {                                             \
        const int start    = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));  \
        const int seq_end  = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc)); \
        const int slot     = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));    \
        const int has_init = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, has_initial_state));\
        const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0; \
        if (!valid_slot) {                                                                  \
          bfloat128 zb = (bfloat128)0.0bf;                                                  \
          for (int t = start; t < seq_end; ++t) {                                           \
            STORE_BF16(out, d0, t, 0, zb);                                                  \
          }                                                                                 \
          continue;                                                                         \
        }                                                                                   \
        float128 h0 = {(float64)0.0f, (float64)0.0f};                                       \
        float128 h1 = {(float64)0.0f, (float64)0.0f};                                       \
        float128 h2 = {(float64)0.0f, (float64)0.0f};                                       \
        if (has_init != 0 && start < seq_end) {                                             \
          h0 = convert_bfloat128_to_float128(                                               \
              LOAD_BF16(conv_state, d0, hist_off + 0, slot), CONV_BF16_SW);                 \
          h1 = convert_bfloat128_to_float128(                                               \
              LOAD_BF16(conv_state, d0, hist_off + 1, slot), CONV_BF16_SW);                 \
          h2 = convert_bfloat128_to_float128(                                               \
              LOAD_BF16(conv_state, d0, hist_off + 2, slot), CONV_BF16_SW);                 \
        }                                                                                   \
        for (int t = start; t < seq_end; ++t) {                                             \
          float128 xv = convert_bfloat128_to_float128(LOAD_BF16(x, d0, t, 0), CONV_BF16_SW); \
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
          STORE_BF16(out, d0, t, 0,                                                         \
                     convert_float128_to_bfloat128((float128){a1, a2}, CONV_BF16_SW | SW_RHNE)); \
          h0 = h1;                                                                          \
          h1 = h2;                                                                          \
          h2 = xv;                                                                          \
        }                                                                                   \
        CONV_PREFILL_SAVE_STATE(LOAD_BF16, STORE_BF16);                                     \
      }                                                                                     \
    } else {                                                                                \
      for (int k = 0; k < width; ++k) {                                                     \
        w_vlm[k] = LOAD_W(weight, d0, k);                                                   \
      }                                                                                     \
      for (int b = begin[1]; b < end[1]; ++b) {                                             \
        const int start    = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, query_start_loc));  \
        const int seq_end  = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc)); \
        const int slot     = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cache_indices));    \
        const int has_init = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, has_initial_state));\
        const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0; \
        if (!valid_slot) {                                                                  \
          bfloat128 zb = (bfloat128)0.0bf;                                                  \
          for (int t = start; t < seq_end; ++t) {                                           \
            STORE_BF16(out, d0, t, 0, zb);                                                  \
          }                                                                                 \
          continue;                                                                         \
        }                                                                                   \
        if (start < seq_end) {                                                              \
          for (int k = 0; k < hist_len; ++k) {                                              \
            if (has_init != 0) {                                                            \
              h_ring[k] = convert_bfloat128_to_float128(                                    \
                  LOAD_BF16(conv_state, d0, hist_off + k, slot), CONV_BF16_SW);             \
            } else {                                                                        \
              h_ring[k] = (float128){(float64)0.0f, (float64)0.0f};                         \
            }                                                                               \
          }                                                                                 \
          int head = 0;                                                                     \
          for (int t = start; t < seq_end; ++t) {                                           \
            float128 xv = convert_bfloat128_to_float128(LOAD_BF16(x, d0, t, 0), CONV_BF16_SW); \
            float64 a1 = bias_v.v1;                                                         \
            float64 a2 = bias_v.v2;                                                         \
            for (int k = 0; k < hist_len; ++k) {                                            \
              int idx = head + k;                                                           \
              if (idx >= hist_len) idx -= hist_len;                                         \
              float128 hk = h_ring[idx];                                                    \
              float128 wk = w_vlm[k];                                                       \
              a1 = v_f32_mac_b(hk.v1, wk.v1, a1, 0);                                        \
              a2 = v_f32_mac_b(hk.v2, wk.v2, a2, 0);                                        \
            }                                                                               \
            float128 wl = w_vlm[hist_len];                                                  \
            a1 = v_f32_mac_b(xv.v1, wl.v1, a1, 0);                                          \
            a2 = v_f32_mac_b(xv.v2, wl.v2, a2, 0);                                          \
            if (apply_silu != 0) {                                                          \
              a1 = a1 * tpc_sigmoid_f32_safe(a1);                                           \
              a2 = a2 * tpc_sigmoid_f32_safe(a2);                                           \
            }                                                                               \
            STORE_BF16(out, d0, t, 0,                                                       \
                       convert_float128_to_bfloat128((float128){a1, a2}, CONV_BF16_SW | SW_RHNE)); \
            h_ring[head] = xv;                                                              \
            head += 1;                                                                      \
            if (head == hist_len) head = 0;                                                 \
          }                                                                                 \
        }                                                                                   \
        CONV_PREFILL_SAVE_STATE(LOAD_BF16, STORE_BF16);                                     \
      }                                                                                     \
    }                                                                                       \
  } while (0)

void main(tensor x, tensor weight, tensor bias,
          tensor query_start_loc, tensor cache_indices, tensor has_initial_state,
          tensor conv_state, tensor out,
          int has_bias, int apply_silu, int pad_slot_id) {
  const int dim       = get_dim_size(x, 0);
  const int width     = get_dim_size(weight, 1);
  const int state_len = get_dim_size(conv_state, 1);
  const int num_slots = get_dim_size(conv_state, 2);
  const int hist_len  = width - 1;
  const int hist_off  = state_len - hist_len;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  float128 w_vlm[16];
  float128 h_ring[15];

  for (int blk = begin[0]; blk < end[0]; ++blk) {
    const int d0 = blk << 7;
    const int ch_cnt = s_i32_min(128, dim - d0);
    if (ch_cnt <= 0) continue;

    if (ch_cnt == 128) {
#define LW_F(t, c, r)          conv_load_w_full128((t), (c), (r))
#define LB_F(t, c, r, s)       conv_load_bf16_full128((t), (c), (r), (s))
#define SB_F(t, c, r, s, v)    conv_store_bf16_full128((t), (c), (r), (s), (v))
      CONV_PREFILL_BLOCK(LW_F, LB_F, SB_F);
#undef LW_F
#undef LB_F
#undef SB_F
    } else {
#define LW_T(t, c, r)          conv_load_w_tail((t), (c), (r), ch_cnt)
#define LB_T(t, c, r, s)       conv_load_bf16_tail((t), (c), (r), (s), ch_cnt)
#define SB_T(t, c, r, s, v)    conv_store_bf16_tail((t), (c), (r), (s), ch_cnt, (v))
      CONV_PREFILL_BLOCK(LW_T, LB_T, SB_T);
#undef LW_T
#undef LB_T
#undef SB_T
    }
  }
}
