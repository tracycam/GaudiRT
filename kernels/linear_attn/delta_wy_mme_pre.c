// SPDX-License-Identifier: Apache-2.0
// Scalar WY MME-Scan Pre-Chunk Cast (0-LUT):
// Fuses all BF16 operand casts for chunk `c_loc` into ONE 24-core dispatch:
//   - q_eff_f32[bc, 0..63, K] -> q_eff_bf16[hv_s, 0..63, K]
//   - k_tilde[bc, 0..63, K]   -> kt_bf16[hv_s, 0..63, K]
//   - (when cast_state != 0): S_f32[hv_s, V, K] -> S_bf16[hv_s, V, K]
// Work units: hv_cnt * 16 (each tile casts 4 token rows of q_eff/k_tilde and V/16 rows of S).
#include "tpc_delta_common.h"

void main(tensor q_eff_f32, tensor k_tilde, tensor s_f32,
          tensor q_eff_bf16, tensor kt_bf16, tensor s_bf16,
          int hk_cnt, int gqa_ratio, int B_hk, int c_loc, int cast_state) {
  const int K      = get_dim_size(q_eff_f32, 0);
  const int V      = get_dim_size(s_f32, 1);
  const int hv_cnt = hk_cnt * gqa_ratio;
  const int total_tiles = hv_cnt * 16;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const char c0 = (char)(s_i32_min(64, K) - 1);
  const char c1 = (char)(s_i32_max(1, K - 64) - 1);
  const char ck = (char)(K - 1);
  const int v_step = (V + 15) >> 4;

  if (K == 128) {
    #pragma clang loop unroll(disable)
    for (int tid = begin[0]; tid < end[0]; ++tid) {
      if (tid >= total_tiles) continue;
      const int hv_s   = tid >> 4;
      const int sub    = tid & 15;
      const int g      = hv_s / hk_cnt;
      const int hk_loc = hv_s - g * hk_cnt;
      const int bc     = g * B_hk + c_loc * hk_cnt + hk_loc;
      const int r0     = sub << 2;

      #pragma clang loop unroll(disable)
      for (int r = r0; r < r0 + 4; ++r) {
        float64 q0 = v_f32_ld_tnsr_b((int5){0,  r, bc, 0, 0}, q_eff_f32);
        float64 q1 = v_f32_ld_tnsr_b((int5){64, r, bc, 0, 0}, q_eff_f32);
        float64 k0 = v_f32_ld_tnsr_b((int5){0,  r, bc, 0, 0}, k_tilde);
        float64 k1 = v_f32_ld_tnsr_b((int5){64, r, bc, 0, 0}, k_tilde);
        v_bf16_st_tnsr((int5){0, r, hv_s, 0, 0}, q_eff_bf16,
                       convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE));
        v_bf16_st_tnsr((int5){0, r, hv_s, 0, 0}, kt_bf16,
                       convert_float128_to_bfloat128((float128){k0, k1}, SW_LINEAR | SW_RHNE));
      }

      if (cast_state != 0) {
        const int vs = sub * v_step;
        const int ve = s_i32_min(V, vs + v_step);
        #pragma clang loop unroll(disable)
        for (int vr = vs; vr < ve; ++vr) {
          float64 s0 = v_f32_ld_tnsr_b((int5){0,  vr, hv_s, 0, 0}, s_f32);
          float64 s1 = v_f32_ld_tnsr_b((int5){64, vr, hv_s, 0, 0}, s_f32);
          v_bf16_st_tnsr((int5){0, vr, hv_s, 0, 0}, s_bf16,
                         convert_float128_to_bfloat128((float128){s0, s1}, SW_LINEAR | SW_RHNE));
        }
      }
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int tid = begin[0]; tid < end[0]; ++tid) {
      if (tid >= total_tiles) continue;
      const int hv_s   = tid >> 4;
      const int sub    = tid & 15;
      const int g      = hv_s / hk_cnt;
      const int hk_loc = hv_s - g * hk_cnt;
      const int bc     = g * B_hk + c_loc * hk_cnt + hk_loc;
      const int r0     = sub << 2;

      #pragma clang loop unroll(disable)
      for (int r = r0; r < r0 + 4; ++r) {
        float64 q0 = v_f32_ld_tnsr_partial_b((int5){0, r, bc, 0, 0}, q_eff_f32, c0, 0);
        float64 q1 = (K > 64) ? v_f32_ld_tnsr_partial_b((int5){64, r, bc, 0, 0}, q_eff_f32, c1, 0) : 0.0f;
        float64 k0 = v_f32_ld_tnsr_partial_b((int5){0, r, bc, 0, 0}, k_tilde, c0, 0);
        float64 k1 = (K > 64) ? v_f32_ld_tnsr_partial_b((int5){64, r, bc, 0, 0}, k_tilde, c1, 0) : 0.0f;
        v_bf16_st_tnsr_partial(
            (int5){0, r, hv_s, 0, 0}, q_eff_bf16,
            convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE), ck, 0);
        v_bf16_st_tnsr_partial(
            (int5){0, r, hv_s, 0, 0}, kt_bf16,
            convert_float128_to_bfloat128((float128){k0, k1}, SW_LINEAR | SW_RHNE), ck, 0);
      }

      if (cast_state != 0) {
        const int vs = sub * v_step;
        const int ve = s_i32_min(V, vs + v_step);
        #pragma clang loop unroll(disable)
        for (int vr = vs; vr < ve; ++vr) {
          float64 s0 = v_f32_ld_tnsr_partial_b((int5){0, vr, hv_s, 0, 0}, s_f32, c0, 0);
          float64 s1 = (K > 64) ? v_f32_ld_tnsr_partial_b((int5){64, vr, hv_s, 0, 0}, s_f32, c1, 0) : 0.0f;
          v_bf16_st_tnsr_partial(
              (int5){0, vr, hv_s, 0, 0}, s_bf16,
              convert_float128_to_bfloat128((float128){s0, s1}, SW_LINEAR | SW_RHNE), ck, 0);
        }
      }
    }
  }
}
