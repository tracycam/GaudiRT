// SPDX-License-Identifier: Apache-2.0
// Scalar WY MME-Scan State Load/Store (0-LUT):
//   mode == 0: load ssm_state[slot] (FP32 or BF16) -> SRAM S_f32 & S_bf16 [hv_cnt, V, K]
//              (zeroes both if !valid_slot or has_init == 0)
//   mode == 1: store SRAM S_f32 [hv_cnt, V, K] -> ssm_state[slot] (FP32 or BF16)
//              (skips untouched if !valid_slot)
// SRAM head index ordering: hv_s = g * hk_cnt + hk_loc (contiguous per GQA group g).
#include "tpc_delta_common.h"

void main(tensor ssm_state, tensor s_f32, tensor s_bf16,
          tensor cache_indices, tensor has_initial_state,
          int num_slots, int pad_slot_id,
          int hk_begin, int hk_cnt, int gqa_ratio, int mode) {
  const int K      = get_dim_size(s_f32, 0);
  const int V      = get_dim_size(s_f32, 1);
  const int hv_cnt = hk_cnt * gqa_ratio;
  const int total_rows = hv_cnt * V;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int64 lane = (int64)read_lane_id_4b_b();

  const int slot     = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cache_indices));
  const int has_init = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, has_initial_state));
  const int valid_slot = (slot >= 0 && slot != pad_slot_id && slot < num_slots) ? 1 : 0;

  if (mode != 0 && !valid_slot) {
    return;
  }

  const char c0 = (char)(s_i32_min(64, K) - 1);
  const char c1 = (char)(s_i32_max(1, K - 64) - 1);
  const char ck = (char)(K - 1);

  if (mode == 0) {
    const int do_load = (valid_slot && has_init != 0) ? 1 : 0;
    if (K == 128) {
      #pragma clang loop unroll(disable)
      for (int row = begin[0]; row < end[0]; ++row) {
        if (row >= total_rows) continue;
        const int hv_s   = row / V;
        const int vr     = row - hv_s * V;
        const int g      = hv_s / hk_cnt;
        const int hk_loc = hv_s - g * hk_cnt;
        const int hv     = (hk_begin + hk_loc) * gqa_ratio + g;

        float64 a = 0.0f, b = 0.0f;
        if (do_load) {
          float128 r = delta_load_state_k128(ssm_state, vr, hv, slot);
          a = r.v1; b = r.v2;
        }
        v_f32_st_tnsr((int5){0,  vr, hv_s, 0, 0}, s_f32, a);
        v_f32_st_tnsr((int5){64, vr, hv_s, 0, 0}, s_f32, b);
        v_bf16_st_tnsr((int5){0, vr, hv_s, 0, 0}, s_bf16,
                       convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE));
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int row = begin[0]; row < end[0]; ++row) {
        if (row >= total_rows) continue;
        const int hv_s   = row / V;
        const int vr     = row - hv_s * V;
        const int g      = hv_s / hk_cnt;
        const int hk_loc = hv_s - g * hk_cnt;
        const int hv     = (hk_begin + hk_loc) * gqa_ratio + g;

        float64 a = 0.0f, b = 0.0f;
        if (do_load) {
          float128 r = delta_load_state_gen(ssm_state, vr, hv, slot, K, lane);
          a = r.v1; b = r.v2;
        }
        v_f32_st_tnsr_partial((int5){0, vr, hv_s, 0, 0}, s_f32, a, c0, 0);
        if (K > 64) v_f32_st_tnsr_partial((int5){64, vr, hv_s, 0, 0}, s_f32, b, c1, 0);
        v_bf16_st_tnsr_partial(
            (int5){0, vr, hv_s, 0, 0}, s_bf16,
            convert_float128_to_bfloat128((float128){a, b}, SW_LINEAR | SW_RHNE), ck, 0);
      }
    }
  } else {
    if (K == 128) {
      #pragma clang loop unroll(disable)
      for (int row = begin[0]; row < end[0]; ++row) {
        if (row >= total_rows) continue;
        const int hv_s   = row / V;
        const int vr     = row - hv_s * V;
        const int g      = hv_s / hk_cnt;
        const int hk_loc = hv_s - g * hk_cnt;
        const int hv     = (hk_begin + hk_loc) * gqa_ratio + g;

        float64 a = v_f32_ld_tnsr_b((int5){0,  vr, hv_s, 0, 0}, s_f32);
        float64 b = v_f32_ld_tnsr_b((int5){64, vr, hv_s, 0, 0}, s_f32);
        delta_store_state_k128(ssm_state, vr, hv, slot, a, b);
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int row = begin[0]; row < end[0]; ++row) {
        if (row >= total_rows) continue;
        const int hv_s   = row / V;
        const int vr     = row - hv_s * V;
        const int g      = hv_s / hk_cnt;
        const int hk_loc = hv_s - g * hk_cnt;
        const int hv     = (hk_begin + hk_loc) * gqa_ratio + g;

        float64 a = v_f32_ld_tnsr_partial_b((int5){0, vr, hv_s, 0, 0}, s_f32, c0, 0);
        float64 b = (K > 64) ? v_f32_ld_tnsr_partial_b((int5){64, vr, hv_s, 0, 0}, s_f32, c1, 0) : 0.0f;
        delta_store_state_gen(ssm_state, vr, hv, slot, K, a, b);
      }
    }
  }
}
