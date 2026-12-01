// SPDX-License-Identifier: Apache-2.0
// Compressed-key pooling for compress_ratio > 1: one key per `ratio`
// consecutive tokens, gated per channel by a softmax over the ratio scores.
// kv/score are FP32 [T, W]; state is FP32 [S, ratio, W] and is read only for
// slots the current token did not write (the just-written slot is pooled from
// registers, never read back; see P-TPC-21).
// One index-space unit per token row. Rows of one row-tile never write the
// same state element; the row scalars emitted/rope_pos are one int32 each.
//
// `capacity` is the cache rows one sequence slot owns: a group that closes at
// position p of slot s is emitted as the absolute cache row s*capacity+p/ratio,
// so a multi-slot cache keeps every slot's groups in its own row range. A
// padding row (seq_slot < 0) emits -1 and writes no state.
#include "../common/tpc_math_safe.h"

void main(tensor kv, tensor score, tensor seq_slot, tensor positions, tensor first_pos,
          tensor kv_state_in, tensor score_state_in,
          tensor kv_state_out, tensor score_state_out,
          tensor pooled, tensor emitted, tensor rope_pos, int ratio, int capacity) {
  const int tokens = get_dim_size(kv, 1);
  const int width = get_dim_size(kv, 0);
  const int lead = ratio - 1;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[0]; t < end[0]; ++t) {
    const int s = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, seq_slot));
    const int p = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
    const int first = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, first_pos));
    const int prev = t > 0 ? s_i32_ld_g(gen_addr((int5){t - 1, 0, 0, 0, 0}, seq_slot)) : -1;
    const int next = t + 1 < tokens ? s_i32_ld_g(gen_addr((int5){t + 1, 0, 0, 0, 0}, seq_slot)) : -1;
    const int slot = p % ratio;
    const int emits = slot == lead;
    s_i32_st_g(gen_addr((int5){t, 0, 0, 0, 0}, rope_pos), p - lead);
    if (s < 0) {
      // Padding row: no group and no state. `pooled` is zeroed so the row is
      // deterministic, and nothing consumes it (emitted is -1).
      s_i32_st_g(gen_addr((int5){t, 0, 0, 0, 0}, emitted), -1);
      const float128 zero = {0.0f, 0.0f};
      const bfloat128 empty = convert_float128_to_bfloat128(zero, SW_LINEAR | SW_RHNE);
      for (int c = 0; c < width; c += 128)
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, pooled, empty);
      continue;
    }
    s_i32_st_g(gen_addr((int5){t, 0, 0, 0, 0}, emitted),
               emits ? s * capacity + p / ratio : -1);
    if (p == first && prev != s && next != s) {
      // One token: fill its slot, and pool the whole group when it closes.
      for (int c = 0; c < width; c += 128) {
        int5 q = {c, t, 0, 0, 0};
        float64 k1 = v_f32_ld_tnsr_b(q, kv), g1 = v_f32_ld_tnsr_b(q, score);
        q[0] = c + 64;
        float64 k2 = v_f32_ld_tnsr_b(q, kv), g2 = v_f32_ld_tnsr_b(q, score);
        int5 st = {c, slot, s, 0, 0};
        v_f32_st_tnsr(st, kv_state_out, k1);
        v_f32_st_tnsr(st, score_state_out, g1);
        st[0] = c + 64;
        v_f32_st_tnsr(st, kv_state_out, k2);
        v_f32_st_tnsr(st, score_state_out, g2);
        if (emits) {
          float64 m1 = g1, m2 = g2;
          for (int i = 0; i < slot; ++i) {
            float64 a = v_f32_ld_tnsr_b((int5){c, i, s, 0, 0}, score_state_in);
            float64 b = v_f32_ld_tnsr_b((int5){c + 64, i, s, 0, 0}, score_state_in);
            m1 = v_f32_max_b(m1, a);
            m2 = v_f32_max_b(m2, b);
          }
          for (int i = slot + 1; i < ratio; ++i) {
            float64 a = v_f32_ld_tnsr_b((int5){c, i, s, 0, 0}, score_state_in);
            float64 b = v_f32_ld_tnsr_b((int5){c + 64, i, s, 0, 0}, score_state_in);
            m1 = v_f32_max_b(m1, a);
            m2 = v_f32_max_b(m2, b);
          }
          float64 se1 = 0.0f, se2 = 0.0f, ac1 = 0.0f, ac2 = 0.0f;
          for (int i = 0; i < slot; ++i) {
            float64 ea = tpc_exp_f32_safe(v_f32_ld_tnsr_b((int5){c, i, s, 0, 0}, score_state_in) - m1);
            float64 eb = tpc_exp_f32_safe(v_f32_ld_tnsr_b((int5){c + 64, i, s, 0, 0}, score_state_in) - m2);
            se1 = se1 + ea;
            se2 = se2 + eb;
            ac1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c, i, s, 0, 0}, kv_state_in), ea, ac1);
            ac2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c + 64, i, s, 0, 0}, kv_state_in), eb, ac2);
          }
          {
            float64 ea = tpc_exp_f32_safe(g1 - m1), eb = tpc_exp_f32_safe(g2 - m2);
            se1 = se1 + ea;
            se2 = se2 + eb;
            ac1 = v_f32_mac_b(k1, ea, ac1);
            ac2 = v_f32_mac_b(k2, eb, ac2);
          }
          for (int i = slot + 1; i < ratio; ++i) {
            float64 ea = tpc_exp_f32_safe(v_f32_ld_tnsr_b((int5){c, i, s, 0, 0}, score_state_in) - m1);
            float64 eb = tpc_exp_f32_safe(v_f32_ld_tnsr_b((int5){c + 64, i, s, 0, 0}, score_state_in) - m2);
            se1 = se1 + ea;
            se2 = se2 + eb;
            ac1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c, i, s, 0, 0}, kv_state_in), ea, ac1);
            ac2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c + 64, i, s, 0, 0}, kv_state_in), eb, ac2);
          }
          float128 y = {ac1 * tpc_rcp_nonneg_f32(se1), ac2 * tpc_rcp_nonneg_f32(se2)};
          v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, pooled,
                         convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE));
        } else {
          float128 zero = {0.0f, 0.0f};
          v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, pooled,
                         convert_float128_to_bfloat128(zero, SW_LINEAR | SW_RHNE));
        }
      }
    } else if (emits) {
      // Prefill row that closes a group: pool this run's ratio rows in place.
      const int start = t - lead;
      for (int c = 0; c < width; c += 128) {
        float64 m1 = v_f32_ld_tnsr_b((int5){c, start, 0, 0, 0}, score);
        float64 m2 = v_f32_ld_tnsr_b((int5){c + 64, start, 0, 0, 0}, score);
        for (int i = 1; i < ratio; ++i) {
          m1 = v_f32_max_b(m1, v_f32_ld_tnsr_b((int5){c, start + i, 0, 0, 0}, score));
          m2 = v_f32_max_b(m2, v_f32_ld_tnsr_b((int5){c + 64, start + i, 0, 0, 0}, score));
        }
        float64 se1 = 0.0f, se2 = 0.0f, ac1 = 0.0f, ac2 = 0.0f;
        for (int i = 0; i < ratio; ++i) {
          int5 q = {c, start + i, 0, 0, 0};
          float64 ea = tpc_exp_f32_safe(v_f32_ld_tnsr_b(q, score) - m1);
          q[0] = c + 64;
          float64 eb = tpc_exp_f32_safe(v_f32_ld_tnsr_b(q, score) - m2);
          q[0] = c;
          float64 ka = v_f32_ld_tnsr_b(q, kv);
          q[0] = c + 64;
          float64 kb = v_f32_ld_tnsr_b(q, kv);
          se1 = se1 + ea;
          se2 = se2 + eb;
          ac1 = v_f32_mac_b(ka, ea, ac1);
          ac2 = v_f32_mac_b(kb, eb, ac2);
        }
        float128 y = {ac1 * tpc_rcp_nonneg_f32(se1), ac2 * tpc_rcp_nonneg_f32(se2)};
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, pooled, convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE));
      }
    } else {
      // Group still filling. A tail row whose group never completes inside this
      // run keeps its kv/score in the state slot of the reference implementation.
      const int complete = t + (lead - slot);
      const int owner = complete < tokens ? s_i32_ld_g(gen_addr((int5){complete, 0, 0, 0, 0}, seq_slot)) : -1;
      if (owner != s) {
        for (int c = 0; c < width; c += 128) {
          int5 q = {c, t, 0, 0, 0};
          int5 st = {c, slot, s, 0, 0};
          v_f32_st_tnsr(st, kv_state_out, v_f32_ld_tnsr_b(q, kv));
          v_f32_st_tnsr(st, score_state_out, v_f32_ld_tnsr_b(q, score));
          q[0] = c + 64;
          st[0] = c + 64;
          v_f32_st_tnsr(st, kv_state_out, v_f32_ld_tnsr_b(q, kv));
          v_f32_st_tnsr(st, score_state_out, v_f32_ld_tnsr_b(q, score));
        }
      }
      float128 zero = {0.0f, 0.0f};
      const bfloat128 empty = convert_float128_to_bfloat128(zero, SW_LINEAR | SW_RHNE);
      for (int c = 0; c < width; c += 128)
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, pooled, empty);
    }
  }
}
