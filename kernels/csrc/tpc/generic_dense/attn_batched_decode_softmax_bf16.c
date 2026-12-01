// SPDX-License-Identifier: Apache-2.0
#include "../common/tpc_math_safe.h"

// Single-node batched decode softmax across 3D scores[kv, heads, batch] with
// per-sequence valid_keys[batch] (128 <= kv <= 8192, kv % 128 == 0).
// Pure-VPU reductions (*_nolut_*) guarantee 0 SFU LUTs and unlock full 64 KiB VLM:
//   - kv <= 512: register-resident single-pass softmax (0 VLM traffic on plain path)
//   - 512 < kv <= 8192: on-core VLM exp_buf[128] (32 KiB < 64 KiB VLM), eliminating
//     any intermediate HBM/SRAM exponent or sum tensors.
void main(tensor scores, tensor valid_keys, tensor probabilities,
          float scale, float softcap) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int keys = get_dim_size(scores, 0);
  const uint64 lanes = read_lane_id_4b_b();
  const float ni = -1.0f / 0.0f;
  const bfloat128 zero_bf16 = (bfloat128)0;

  if (keys <= 512 && softcap <= 0.0f) {
    for (int b = begin[1]; b < end[1]; ++b) {
      int5 vc = {b, 0, 0, 0, 0};
      const int visible = s_i32_max(0, s_i32_min(keys, s_i32_ld_g(gen_addr(vc, valid_keys))));
      if (visible == 0) {
        for (int head = begin[0]; head < end[0]; ++head) {
          for (int i = 0; i < keys; i += 128) {
            int5 p = {i, head, b, 0, 0};
            v_bf16_st_tnsr(p, probabilities, zero_bf16);
          }
        }
        continue;
      }
      const int active128 = s_i32_min(keys, (visible + 127) & ~127);
      for (int head = begin[0]; head < end[0]; ++head) {
        int5 p = {0, head, b, 0, 0};
        float64 a0 = v_f32_ld_tnsr_b(p, scores) * scale; p[0] = 64;
        float64 a1 = v_f32_ld_tnsr_b(p, scores) * scale;
        float64 max0 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible)), a0, ni);
        float64 max1 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 64)), a1, ni);

        float64 a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        if (active128 > 128) {
          p[0] = 128; a2 = v_f32_ld_tnsr_b(p, scores) * scale;
          p[0] = 192; a3 = v_f32_ld_tnsr_b(p, scores) * scale;
          max0 = v_f32_max_b(max0, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 128)), a2, ni));
          max1 = v_f32_max_b(max1, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 192)), a3, ni));
        }
        if (active128 > 256) {
          p[0] = 256; a4 = v_f32_ld_tnsr_b(p, scores) * scale;
          p[0] = 320; a5 = v_f32_ld_tnsr_b(p, scores) * scale;
          max0 = v_f32_max_b(max0, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 256)), a4, ni));
          max1 = v_f32_max_b(max1, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 320)), a5, ni));
        }
        if (active128 > 384) {
          p[0] = 384; a6 = v_f32_ld_tnsr_b(p, scores) * scale;
          p[0] = 448; a7 = v_f32_ld_tnsr_b(p, scores) * scale;
          max0 = v_f32_max_b(max0, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 384)), a6, ni));
          max1 = v_f32_max_b(max1, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 448)), a7, ni));
        }

        float64 m = v_f32_reduce_nolut_max(v_f32_max_b(max0, max1));
        float64 origin = v_f32_sel_eq_f32_b(m, ni, 0.f, m);

        TPC_EXP_NEG_F32_PAIR(a0 - origin, a1 - origin, a0, a1);
        a0 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible)), a0, 0.f);
        a1 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 64)), a1, 0.f);
        float64 sum0 = a0, sum1 = a1;

        if (active128 > 128) {
          TPC_EXP_NEG_F32_PAIR(a2 - origin, a3 - origin, a2, a3);
          a2 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 128)), a2, 0.f);
          a3 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 192)), a3, 0.f);
          sum0 += a2; sum1 += a3;
        }
        if (active128 > 256) {
          TPC_EXP_NEG_F32_PAIR(a4 - origin, a5 - origin, a4, a5);
          a4 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 256)), a4, 0.f);
          a5 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 320)), a5, 0.f);
          sum0 += a4; sum1 += a5;
        }
        if (active128 > 384) {
          TPC_EXP_NEG_F32_PAIR(a6 - origin, a7 - origin, a6, a7);
          a6 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 384)), a6, 0.f);
          a7 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - 448)), a7, 0.f);
          sum0 += a6; sum1 += a7;
        }

        float64 inv = tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(sum0 + sum1));
        float128 p0 = {a0 * inv, a1 * inv};
        p[0] = 0; v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(p0, SW_LINEAR | SW_RHNE));
        if (keys > 128) {
          if (active128 > 128) {
            float128 p1 = {a2 * inv, a3 * inv};
            p[0] = 128; v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(p1, SW_LINEAR | SW_RHNE));
          } else {
            p[0] = 128; v_bf16_st_tnsr(p, probabilities, zero_bf16);
          }
        }
        if (keys > 256) {
          if (active128 > 256) {
            float128 p2 = {a4 * inv, a5 * inv};
            p[0] = 256; v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(p2, SW_LINEAR | SW_RHNE));
          } else {
            p[0] = 256; v_bf16_st_tnsr(p, probabilities, zero_bf16);
          }
        }
        if (keys > 384) {
          if (active128 > 384) {
            float128 p3 = {a6 * inv, a7 * inv};
            p[0] = 384; v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(p3, SW_LINEAR | SW_RHNE));
          } else {
            p[0] = 384; v_bf16_st_tnsr(p, probabilities, zero_bf16);
          }
        }
      }
    }
    return;
  }

  // General & long decode path (512 < keys <= 8192 or softcap > 0):
  // store exp(score - max) in 32 KiB VLM (half of 64 KiB VLM).
  float64 exp_buf[128];
  const int has_softcap = (softcap > 0.0f);
  const float pre_scale = has_softcap ? (scale / softcap) : scale;

  for (int b = begin[1]; b < end[1]; ++b) {
    int5 vc = {b, 0, 0, 0, 0};
    const int visible = s_i32_max(0, s_i32_min(keys, s_i32_ld_g(gen_addr(vc, valid_keys))));
    if (visible == 0) {
      for (int head = begin[0]; head < end[0]; ++head) {
        for (int i = 0; i < keys; i += 128) {
          int5 p = {i, head, b, 0, 0};
          v_bf16_st_tnsr(p, probabilities, zero_bf16);
        }
      }
      continue;
    }
    const int full256 = visible & ~255;
    const int active128 = s_i32_min(keys, (visible + 127) & ~127);

    if (!has_softcap) {
      for (int head = begin[0]; head < end[0]; ++head) {
        float64 max0 = ni, max1 = ni;
        int i = 0;
        #pragma clang loop unroll(disable)
        for (; i < full256; i += 256) {
          int5 p = {i, head, b, 0, 0};
          float64 a0 = v_f32_ld_tnsr_b(p, scores) * scale; p[0] = i + 64;
          float64 a1 = v_f32_ld_tnsr_b(p, scores) * scale; p[0] = i + 128;
          float64 a2 = v_f32_ld_tnsr_b(p, scores) * scale; p[0] = i + 192;
          float64 a3 = v_f32_ld_tnsr_b(p, scores) * scale;
          max0 = v_f32_max_b(max0, v_f32_max_b(a0, a2));
          max1 = v_f32_max_b(max1, v_f32_max_b(a1, a3));
        }
        #pragma clang loop unroll(disable)
        for (; i < active128; i += 128) {
          int5 p = {i, head, b, 0, 0};
          float64 a0 = v_f32_ld_tnsr_b(p, scores) * scale; p[0] = i + 64;
          float64 a1 = v_f32_ld_tnsr_b(p, scores) * scale;
          max0 = v_f32_max_b(max0, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i)), a0, ni));
          max1 = v_f32_max_b(max1, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i - 64)), a1, ni));
        }

        float64 m = v_f32_reduce_nolut_max(v_f32_max_b(max0, max1));
        float64 origin = v_f32_sel_eq_f32_b(m, ni, 0.f, m);
        float64 sum0 = 0.f, sum1 = 0.f;

        i = 0;
        #pragma clang loop unroll(disable)
        for (; i < full256; i += 256) {
          int5 p = {i, head, b, 0, 0};
          float64 a0 = v_f32_ld_tnsr_b(p, scores) * scale - origin; p[0] = i + 64;
          float64 a1 = v_f32_ld_tnsr_b(p, scores) * scale - origin; p[0] = i + 128;
          float64 a2 = v_f32_ld_tnsr_b(p, scores) * scale - origin; p[0] = i + 192;
          float64 a3 = v_f32_ld_tnsr_b(p, scores) * scale - origin;
          float64 e0, e1, e2, e3;
          TPC_EXP_NEG_F32_QUAD(a0, a1, a2, a3, e0, e1, e2, e3);
          sum0 += e0 + e2;
          sum1 += e1 + e3;
          int idx = i >> 6;
          exp_buf[idx] = e0;
          exp_buf[idx + 1] = e1;
          exp_buf[idx + 2] = e2;
          exp_buf[idx + 3] = e3;
        }
        #pragma clang loop unroll(disable)
        for (; i < active128; i += 128) {
          int5 p = {i, head, b, 0, 0};
          float64 a0 = v_f32_ld_tnsr_b(p, scores) * scale - origin; p[0] = i + 64;
          float64 a1 = v_f32_ld_tnsr_b(p, scores) * scale - origin;
          float64 e0, e1;
          TPC_EXP_NEG_F32_PAIR(a0, a1, e0, e1);
          e0 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i)), e0, 0.f);
          e1 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i - 64)), e1, 0.f);
          sum0 += e0;
          sum1 += e1;
          int idx = i >> 6;
          exp_buf[idx] = e0;
          exp_buf[idx + 1] = e1;
        }

        float64 inv = tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(sum0 + sum1));
        i = 0;
        #pragma clang loop unroll(disable)
        for (; i < active128; i += 128) {
          int idx = i >> 6;
          float128 prob = {exp_buf[idx] * inv, exp_buf[idx + 1] * inv};
          int5 p = {i, head, b, 0, 0};
          v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(prob, SW_LINEAR | SW_RHNE));
        }
        #pragma clang loop unroll(disable)
        for (; i < keys; i += 128) {
          int5 p = {i, head, b, 0, 0};
          v_bf16_st_tnsr(p, probabilities, zero_bf16);
        }
      }
    } else {
      for (int head = begin[0]; head < end[0]; ++head) {
        float64 max0 = ni, max1 = ni;
        int i = 0;
        #pragma clang loop unroll(disable)
        for (; i < active128; i += 128) {
          int5 p = {i, head, b, 0, 0};
          float64 a0 = tpc_tanh_f32_safe(v_f32_ld_tnsr_b(p, scores) * pre_scale) * softcap; p[0] = i + 64;
          float64 a1 = tpc_tanh_f32_safe(v_f32_ld_tnsr_b(p, scores) * pre_scale) * softcap;
          max0 = v_f32_max_b(max0, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i)), a0, ni));
          max1 = v_f32_max_b(max1, v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i - 64)), a1, ni));
        }

        float64 m = v_f32_reduce_nolut_max(v_f32_max_b(max0, max1));
        float64 origin = v_f32_sel_eq_f32_b(m, ni, 0.f, m);
        float64 sum0 = 0.f, sum1 = 0.f;

        i = 0;
        #pragma clang loop unroll(disable)
        for (; i < active128; i += 128) {
          int5 p = {i, head, b, 0, 0};
          float64 a0 = tpc_tanh_f32_safe(v_f32_ld_tnsr_b(p, scores) * pre_scale) * softcap - origin; p[0] = i + 64;
          float64 a1 = tpc_tanh_f32_safe(v_f32_ld_tnsr_b(p, scores) * pre_scale) * softcap - origin;
          float64 e0, e1;
          TPC_EXP_NEG_F32_PAIR(a0, a1, e0, e1);
          e0 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i)), e0, 0.f);
          e1 = v_f32_sel_less_u32_b(lanes, s_i32_max(0, s_i32_min(64, visible - i - 64)), e1, 0.f);
          sum0 += e0;
          sum1 += e1;
          int idx = i >> 6;
          exp_buf[idx] = e0;
          exp_buf[idx + 1] = e1;
        }

        float64 inv = tpc_rcp_nonneg_f32(v_f32_reduce_nolut_add(sum0 + sum1));
        i = 0;
        #pragma clang loop unroll(disable)
        for (; i < active128; i += 128) {
          int idx = i >> 6;
          float128 prob = {exp_buf[idx] * inv, exp_buf[idx + 1] * inv};
          int5 p = {i, head, b, 0, 0};
          v_bf16_st_tnsr(p, probabilities, convert_float128_to_bfloat128(prob, SW_LINEAR | SW_RHNE));
        }
        #pragma clang loop unroll(disable)
        for (; i < keys; i += 128) {
          int5 p = {i, head, b, 0, 0};
          v_bf16_st_tnsr(p, probabilities, zero_bf16);
        }
      }
    }
  }
}
