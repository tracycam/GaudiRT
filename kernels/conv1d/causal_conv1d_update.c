// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT 24-core single-step causal Conv1d decode update with true in-place
// conv_state [num_slots, state_len, dim] BF16 (FCD = dim, 256B coalesced).
// Separates full-128 and partial-tail paths and strictly orders Read -> Compute/Out -> Write
// on in-place conv_state with TPC_COMPILER_BARRIER so tpc-clang never reorders st_tnsr before ld_tnsr.
#include "causal_conv1d_common.h"

#define CONV_UPDATE_BLOCK(LOAD_W, LOAD_BF16, STORE_BF16)                                    \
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
          STORE_BF16(out, d0, b, 0, (bfloat128)0.0bf);                                      \
          continue;                                                                         \
        }                                                                                   \
        /* Phase 1: read x and conv_state history completely BEFORE any conv_state write */ \
        bfloat128 x_bf  = LOAD_BF16(x, d0, b, 0);                                           \
        bfloat128 h0_bf = LOAD_BF16(conv_state, d0, hist_off + 0, slot);                    \
        bfloat128 h1_bf = LOAD_BF16(conv_state, d0, hist_off + 1, slot);                    \
        bfloat128 h2_bf = LOAD_BF16(conv_state, d0, hist_off + 2, slot);                    \
        /* Phase 2: compute FIR + optional SiLU and write out */                            \
        float128 h0 = convert_bfloat128_to_float128(h0_bf, CONV_BF16_SW);                   \
        float128 h1 = convert_bfloat128_to_float128(h1_bf, CONV_BF16_SW);                   \
        float128 h2 = convert_bfloat128_to_float128(h2_bf, CONV_BF16_SW);                   \
        float128 xv = convert_bfloat128_to_float128(x_bf, CONV_BF16_SW);                    \
        float64 a1 = v_f32_mac_b(h0.v1, w0.v1, bias_v.v1, 0);                               \
        float64 a2 = v_f32_mac_b(h0.v2, w0.v2, bias_v.v2, 0);                               \
        a1 = v_f32_mac_b(h1.v1, w1.v1, a1, 0);                                              \
        a2 = v_f32_mac_b(h1.v2, w1.v2, a2, 0);                                              \
        a1 = v_f32_mac_b(h2.v1, w2.v1, a1, 0);                                              \
        a2 = v_f32_mac_b(h2.v2, w2.v2, a2, 0);                                              \
        a1 = v_f32_mac_b(xv.v1, w3.v1, a1, 0);                                              \
        a2 = v_f32_mac_b(xv.v2, w3.v2, a2, 0);                                              \
        if (apply_silu != 0) {                                                              \
          a1 = a1 * tpc_sigmoid_f32_safe(a1);                                               \
          a2 = a2 * tpc_sigmoid_f32_safe(a2);                                               \
        }                                                                                   \
        STORE_BF16(out, d0, b, 0,                                                           \
                   convert_float128_to_bfloat128((float128){a1, a2}, CONV_BF16_SW | SW_RHNE)); \
        /* Phase 3: write left-shifted conv_state strictly AFTER all reads completed */     \
        if (state_len == 3) {                                                               \
          STORE_BF16(conv_state, d0, 0, slot, h1_bf);                                       \
          STORE_BF16(conv_state, d0, 1, slot, h2_bf);                                       \
          STORE_BF16(conv_state, d0, 2, slot, x_bf);                                        \
        } else {                                                                            \
          STORE_BF16(conv_state, d0, 0, slot, h0_bf);                                       \
          STORE_BF16(conv_state, d0, 1, slot, h1_bf);                                       \
          STORE_BF16(conv_state, d0, 2, slot, h2_bf);                                       \
          STORE_BF16(conv_state, d0, 3, slot, x_bf);                                        \
        }                                                                                   \
      }                                                                                     \
    } else {                                                                                \
      for (int b = begin[1]; b < end[1]; ++b) {                                             \
        const int slot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, state_indices));        \
        if (slot < 0 || slot == pad_slot_id || slot >= num_slots) {                         \
          STORE_BF16(out, d0, b, 0, (bfloat128)0.0bf);                                      \
          continue;                                                                         \
        }                                                                                   \
        bfloat128 x_bf = LOAD_BF16(x, d0, b, 0);                                            \
        bfloat128 st_buf[64];                                                               \
        _Pragma("clang loop unroll(disable)")                                               \
        for (int s = 0; s < state_len; ++s) {                                               \
          st_buf[s] = LOAD_BF16(conv_state, d0, s, slot);                                   \
        }                                                                                   \
        float64 a1 = bias_v.v1;                                                             \
        float64 a2 = bias_v.v2;                                                             \
        _Pragma("clang loop unroll(disable)")                                               \
        for (int k = 0; k < hist_len; ++k) {                                                \
          float128 hv = convert_bfloat128_to_float128(st_buf[hist_off + k], CONV_BF16_SW);  \
          float128 wv = LOAD_W(weight, d0, k);                                              \
          a1 = v_f32_mac_b(hv.v1, wv.v1, a1, 0);                                            \
          a2 = v_f32_mac_b(hv.v2, wv.v2, a2, 0);                                            \
        }                                                                                   \
        float128 xv = convert_bfloat128_to_float128(x_bf, CONV_BF16_SW);                    \
        float128 wl = LOAD_W(weight, d0, hist_len);                                         \
        a1 = v_f32_mac_b(xv.v1, wl.v1, a1, 0);                                              \
        a2 = v_f32_mac_b(xv.v2, wl.v2, a2, 0);                                              \
        if (apply_silu != 0) {                                                              \
          a1 = a1 * tpc_sigmoid_f32_safe(a1);                                               \
          a2 = a2 * tpc_sigmoid_f32_safe(a2);                                               \
        }                                                                                   \
        STORE_BF16(out, d0, b, 0,                                                           \
                   convert_float128_to_bfloat128((float128){a1, a2}, CONV_BF16_SW | SW_RHNE)); \
        _Pragma("clang loop unroll(disable)")                                               \
        for (int s = 0; s + 1 < state_len; ++s) {                                           \
          STORE_BF16(conv_state, d0, s, slot, st_buf[s + 1]);                               \
        }                                                                                   \
        STORE_BF16(conv_state, d0, state_len - 1, slot, x_bf);                              \
      }                                                                                     \
    }                                                                                       \
  } while (0)

void main(tensor x, tensor weight, tensor bias, tensor state_indices,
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

  for (int blk = begin[0]; blk < end[0]; ++blk) {
    const int d0 = blk << 7;
    const int ch_cnt = s_i32_min(128, dim - d0);
    if (ch_cnt <= 0) continue;

    if (ch_cnt == 128) {
#define LW_F(t, c, r)          conv_load_w_full128((t), (c), (r))
#define LB_F(t, c, r, s)       conv_load_bf16_full128((t), (c), (r), (s))
#define SB_F(t, c, r, s, v)    conv_store_bf16_full128((t), (c), (r), (s), (v))
      CONV_UPDATE_BLOCK(LW_F, LB_F, SB_F);
#undef LW_F
#undef LB_F
#undef SB_F
    } else {
#define LW_T(t, c, r)          conv_load_w_tail((t), (c), (r), ch_cnt)
#define LB_T(t, c, r, s)       conv_load_bf16_tail((t), (c), (r), (s), ch_cnt)
#define SB_T(t, c, r, s, v)    conv_store_bf16_tail((t), (c), (r), (s), ch_cnt, (v))
      CONV_UPDATE_BLOCK(LW_T, LB_T, SB_T);
#undef LW_T
#undef LB_T
#undef SB_T
    }
  }
}
