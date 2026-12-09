// SPDX-License-Identifier: Apache-2.0
// 24-core T=1 MoE Router GEMV (x_bf16 [1, H] @ w_router_bf16 [E, H]^T -> logits [1, E] FP32)
// fused with x_bf16 SRAM staging:
//   - fuse_x_mode == 1 (MXFP4): Core 0 quantizes x_bf16 -> (x_dst FP8_143, x_scale FP32)
//   - fuse_x_mode == 2 (BF16/BlockFP8): Core 0 casts x_bf16 -> x_dst FP32
// Avoids wasting 99.2% of Gaudi2's 128x128 BF16 MME systolic array on M=1 and eliminates
// the separate x-staging kernel + barrier on decode (~5 us end-to-end for E=128, H=2048).
#include "tpc_math_safe.h"

void main(tensor x_bf16, tensor w_router_bf16, tensor logits,
          tensor x_dst, tensor x_scale, int fuse_x_mode) {
  const int H = get_dim_size(x_bf16, 0);
  const int E = get_dim_size(w_router_bf16, 1);
  const int wid = get_index_space_offset()[0];
  const int e_per_core = (E + 23) / 24;
  const int e_beg = wid * e_per_core;
  const int e_end = s_i32_min(E, e_beg + e_per_core);

  const int n_vec = (H + 127) >> 7;
  bfloat128 x_buf[128];  // 32 KiB VLM (covers H <= 16384 in one HBM read!)

  if (H <= 16384) {
    // Load x_bf16 once into VLM for cores that have work (or Core 0 for x-staging).
    if (e_beg >= e_end && (wid != 0 || fuse_x_mode == 0)) return;
    int5 xp = {0, 0, 0, 0, 0};
    bfloat128 vmax = (bfloat128)(bf16)0.0f;
    for (int v = 0; v < n_vec; ++v) {
      const bfloat128 xv = v_bf16_ld_tnsr_b(xp, x_bf16);
      xp[0] += 128;
      x_buf[v] = xv;
      if (wid == 0 && fuse_x_mode == 1) {
        vmax = v_bf16_max_b(vmax, v_bf16_abs_b(xv));
      }
    }

    // Core 0 fuses x_bf16 -> SRAM staging directly from VLM (zero extra HBM reads!).
    if (wid == 0 && fuse_x_mode == 1) {
      const float128 vf = convert_bfloat128_to_float128(vmax, SW_LINEAR);
      const float64 row_max = v_f32_reduce_nolut_max(v_f32_max_b(vf.v1, vf.v2));
      const float64 raw_sc = row_max * (1.0f / 240.0f);
      const float64 scale = v_f32_sel_grt_f32_b(
          row_max, 0.0f, v_f32_max_b(raw_sc, 1.0e-36f), 0.0f);
      float64 inv_s = tpc_rcp_nonneg_f32(scale);
      inv_s = v_f32_mac_b(v_f32_mac_b(-scale, inv_s, 1.0f, 0), inv_s, inv_s, 0);
      v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, x_scale, scale);

      for (int v = 0; v < n_vec; v += 2) {
        const float128 f0 = v_convert_bf16_to_f32_all_b(x_buf[v]);
        const bfloat128 q0 = convert_float128_to_bfloat128(
            (float128){f0.v1 * inv_s, f0.v2 * inv_s}, SW_RHNE);
        bfloat128 q1 = (bfloat128)(bf16)0.0f;
        if (v + 1 < n_vec) {
          const float128 f1 = v_convert_bf16_to_f32_all_b(x_buf[v + 1]);
          q1 = convert_float128_to_bfloat128(
              (float128){f1.v1 * inv_s, f1.v2 * inv_s}, SW_RHNE);
        }
        v_f8_st_tnsr((int5){v << 7, 0, 0, 0, 0}, x_dst,
                     convert_bfloat256_to_minifloat256(
                         (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
      }
    } else if (wid == 0 && fuse_x_mode == 2) {
      for (int v = 0; v < n_vec; ++v) {
        const float128 f = convert_bfloat128_to_float128(x_buf[v], SW_LINEAR);
        const int col = v << 7;
        v_f32_st_tnsr((int5){col, 0, 0, 0, 0}, x_dst, f.v1);
        if (col + 64 < H) {
          v_f32_st_tnsr((int5){col + 64, 0, 0, 0, 0}, x_dst, f.v2);
        }
      }
    }

    // 2x-unrolled BF16->FP32 MAC over assigned experts [e_beg .. e_end).
    for (int e = e_beg; e < e_end; ++e) {
      float128 s0 = {(float64)0.0f, (float64)0.0f};
      float128 s1 = {(float64)0.0f, (float64)0.0f};
      int5 wp = {0, e, 0, 0, 0};
      int v = 0;
      #pragma clang loop unroll(disable)
      for (; v + 2 <= n_vec; v += 2) {
        const bfloat128 w0 = v_bf16_ld_tnsr_b(wp, w_router_bf16); wp[0] += 128;
        const bfloat128 w1 = v_bf16_ld_tnsr_b(wp, w_router_bf16); wp[0] += 128;
        s0 = v_bf16_mac_acc32_b(w0, x_buf[v], s0, 0);
        s1 = v_bf16_mac_acc32_b(w1, x_buf[v + 1], s1, 0);
      }
      if (v < n_vec) {
        const bfloat128 w0 = v_bf16_ld_tnsr_b(wp, w_router_bf16);
        s0 = v_bf16_mac_acc32_b(w0, x_buf[v], s0, 0);
      }
      const float64 total = v_f32_reduce_nolut_add((s0.v1 + s0.v2) + (s1.v1 + s1.v2));
      v_f32_st_tnsr_partial((int5){e, 0, 0, 0, 0}, logits, total, 0, 0);
    }
  } else {
    // Streaming fallback for H > 16384.
    if (wid == 0 && fuse_x_mode == 1) {
      bfloat128 vmax = (bfloat128)(bf16)0.0f;
      int5 xp = {0, 0, 0, 0, 0};
      for (int c = 0; c < H; c += 128) {
        vmax = v_bf16_max_b(vmax, v_bf16_abs_b(v_bf16_ld_tnsr_b(xp, x_bf16)));
        xp[0] += 128;
      }
      const float128 vf = convert_bfloat128_to_float128(vmax, SW_LINEAR);
      const float64 row_max = v_f32_reduce_nolut_max(v_f32_max_b(vf.v1, vf.v2));
      const float64 raw_sc = row_max * (1.0f / 240.0f);
      const float64 scale = v_f32_sel_grt_f32_b(
          row_max, 0.0f, v_f32_max_b(raw_sc, 1.0e-36f), 0.0f);
      float64 inv_s = tpc_rcp_nonneg_f32(scale);
      inv_s = v_f32_mac_b(v_f32_mac_b(-scale, inv_s, 1.0f, 0), inv_s, inv_s, 0);
      v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, x_scale, scale);

      xp[0] = 0;
      for (int c = 0; c < H; c += 256) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b(xp, x_bf16); xp[0] += 128;
        const bfloat128 b1 = (c + 128 < H) ? v_bf16_ld_tnsr_b(xp, x_bf16) : (bfloat128)(bf16)0.0f;
        xp[0] += 128;
        const float128 f0 = v_convert_bf16_to_f32_all_b(b0);
        const float128 f1 = v_convert_bf16_to_f32_all_b(b1);
        const bfloat128 q0 = convert_float128_to_bfloat128(
            (float128){f0.v1 * inv_s, f0.v2 * inv_s}, SW_RHNE);
        const bfloat128 q1 = convert_float128_to_bfloat128(
            (float128){f1.v1 * inv_s, f1.v2 * inv_s}, SW_RHNE);
        v_f8_st_tnsr((int5){c, 0, 0, 0, 0}, x_dst,
                     convert_bfloat256_to_minifloat256(
                         (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
      }
    } else if (wid == 0 && fuse_x_mode == 2) {
      int5 xp = {0, 0, 0, 0, 0};
      for (int c = 0; c < H; c += 128) {
        const float128 f = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(xp, x_bf16), SW_LINEAR);
        xp[0] += 128;
        v_f32_st_tnsr((int5){c, 0, 0, 0, 0}, x_dst, f.v1);
        if (c + 64 < H) v_f32_st_tnsr((int5){c + 64, 0, 0, 0, 0}, x_dst, f.v2);
      }
    }
    for (int e = e_beg; e < e_end; ++e) {
      float128 s0 = {(float64)0.0f, (float64)0.0f};
      int5 xp = {0, 0, 0, 0, 0};
      int5 wp = {0, e, 0, 0, 0};
      for (int c = 0; c < H; c += 128) {
        s0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(wp, w_router_bf16),
                                v_bf16_ld_tnsr_b(xp, x_bf16), s0, 0);
        wp[0] += 128;
        xp[0] += 128;
      }
      const float64 total = v_f32_reduce_nolut_add(s0.v1 + s0.v2);
      v_f32_st_tnsr_partial((int5){e, 0, 0, 0, 0}, logits, total, 0, 0);
    }
  }
}
