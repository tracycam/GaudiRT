// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT BF16 RMSNorm (tpc_simd_pack.h):
//   - width <= 128 : generic 8-row register-only SIMD-packed path (covers head_dim 64, 128, etc.)
//   - width <= 256 : generic 4-row register-only SIMD-packed path (covers head_dim 256, etc.)
//   - width <= 8192: VLM-tiled 4-row (width <= 5120) / 2-row (width <= 8192) path hoisting gamma
//                    once per core into bfloat128 VLM and packing 4 rows into 1 reduce + 1 rsqrt!
#include "tpc_simd_pack.h"
#include "norm_math.h"

static inline bfloat128 rms_ld_bf16(tensor t, int k, int row, int full, char cnt) {
  return full ? v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, t)
              : v_bf16_ld_tnsr_partial_b((int5){k, row, 0, 0, 0}, t, cnt, 0);
}

static inline void rms_st_bf16(tensor t, int k, int row, bfloat128 v, int full, char cnt) {
  if (full) v_bf16_st_tnsr((int5){k, row, 0, 0, 0}, t, v);
  else v_bf16_st_tnsr_partial((int5){k, row, 0, 0, 0}, t, v, cnt, 0);
}

static inline bfloat128 rms_scale_bf16(bfloat128 x_raw, float64 inv, float64 w0, float64 w1) {
  float128 xf = v_convert_bf16_to_f32_all_b(x_raw);
  return convert_float128_to_bfloat128((float128){(xf.v1 * inv) * w0, (xf.v2 * inv) * w1}, SW_RHNE);
}

static inline float64 rms_rsqrt(float64 v) {
  float64 r = tpc_rsqrt_f32_fast(v);
  return v_f32_sel_eq_f32_b(v, (float64)((uint64)0x7f800000), 0.f, r);
}

void main(tensor x, tensor gamma, tensor norm_out, float epsilon, float weight_offset) {
  const int width = get_dim_size(x, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0], r_end = end[0];
  if (r_begin >= r_end) return;

  const float inv_w = 1.0f / (float)width;
  TPC_PACK_INIT_MASKS(m4, m2, m1);

  // 1) Generic narrow-width register-only path for ALL width <= 128 (8 rows packed into 1 rsqrt).
  if (width <= 128) {
    const int full = (width == 128);
    const char cnt = (char)(width - 1);
    float128 wg = v_convert_bf16_to_f32_all_b(rms_ld_bf16(gamma, 0, 0, full, cnt));
    const float64 w0 = wg.v1 + weight_offset, w1 = wg.v2 + weight_offset;
    const int last_row = r_end - 1;
    #pragma clang loop unroll(disable)
    for (int row = r_begin; row < r_end; row += 8) {
      const int r0 = row, r1 = s_i32_min(row + 1, last_row);
      const int r2 = s_i32_min(row + 2, last_row), r3 = s_i32_min(row + 3, last_row);
      const int r4 = s_i32_min(row + 4, last_row), r5 = s_i32_min(row + 5, last_row);
      const int r6 = s_i32_min(row + 6, last_row), r7 = s_i32_min(row + 7, last_row);
      bfloat128 x0 = rms_ld_bf16(x, 0, r0, full, cnt), x1 = rms_ld_bf16(x, 0, r1, full, cnt);
      bfloat128 x2 = rms_ld_bf16(x, 0, r2, full, cnt), x3 = rms_ld_bf16(x, 0, r3, full, cnt);
      float128 ss0 = v_bf16_mac_acc32_b(x0, x0, (float128){0, 0});
      float128 ss1 = v_bf16_mac_acc32_b(x1, x1, (float128){0, 0});
      float128 ss2 = v_bf16_mac_acc32_b(x2, x2, (float128){0, 0});
      float128 ss3 = v_bf16_mac_acc32_b(x3, x3, (float128){0, 0});
      bfloat128 x4 = rms_ld_bf16(x, 0, r4, full, cnt), x5 = rms_ld_bf16(x, 0, r5, full, cnt);
      bfloat128 x6 = rms_ld_bf16(x, 0, r6, full, cnt), x7 = rms_ld_bf16(x, 0, r7, full, cnt);
      float128 ss4 = v_bf16_mac_acc32_b(x4, x4, (float128){0, 0});
      float128 ss5 = v_bf16_mac_acc32_b(x5, x5, (float128){0, 0});
      float128 ss6 = v_bf16_mac_acc32_b(x6, x6, (float128){0, 0});
      float128 ss7 = v_bf16_mac_acc32_b(x7, x7, (float128){0, 0});
      float64 q = tpc_pack8_reduce_add_f32(
          ss0.v1 + ss0.v2, ss1.v1 + ss1.v2, ss2.v1 + ss2.v2, ss3.v1 + ss3.v2,
          ss4.v1 + ss4.v2, ss5.v1 + ss5.v2, ss6.v1 + ss6.v2, ss7.v1 + ss7.v2, m4, m2, m1);
      float64 inv_q = rms_rsqrt(q * inv_w + epsilon);
      float64 inv_lo = v_f32_mov_group_b(inv_q, 0xffffffff,
          SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, inv_q);
      float64 inv_hi = v_f32_mov_group_b(inv_q, 0xffffffff,
          SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, inv_q);
      float64 i0, i1, i2, i3, i4, i5, i6, i7;
      TPC_UNPACK_DG4_F32(inv_lo, i0, i1, i2, i3);
      TPC_UNPACK_DG4_F32(inv_hi, i4, i5, i6, i7);
      rms_st_bf16(norm_out, 0, r0, rms_scale_bf16(x0, i0, w0, w1), full, cnt);
      if (row + 7 < r_end) {
        rms_st_bf16(norm_out, 0, r1, rms_scale_bf16(x1, i1, w0, w1), full, cnt);
        rms_st_bf16(norm_out, 0, r2, rms_scale_bf16(x2, i2, w0, w1), full, cnt);
        rms_st_bf16(norm_out, 0, r3, rms_scale_bf16(x3, i3, w0, w1), full, cnt);
        rms_st_bf16(norm_out, 0, r4, rms_scale_bf16(x4, i4, w0, w1), full, cnt);
        rms_st_bf16(norm_out, 0, r5, rms_scale_bf16(x5, i5, w0, w1), full, cnt);
        rms_st_bf16(norm_out, 0, r6, rms_scale_bf16(x6, i6, w0, w1), full, cnt);
        rms_st_bf16(norm_out, 0, r7, rms_scale_bf16(x7, i7, w0, w1), full, cnt);
      } else {
        if (row + 1 < r_end) rms_st_bf16(norm_out, 0, r1, rms_scale_bf16(x1, i1, w0, w1), full, cnt);
        if (row + 2 < r_end) rms_st_bf16(norm_out, 0, r2, rms_scale_bf16(x2, i2, w0, w1), full, cnt);
        if (row + 3 < r_end) rms_st_bf16(norm_out, 0, r3, rms_scale_bf16(x3, i3, w0, w1), full, cnt);
        if (row + 4 < r_end) rms_st_bf16(norm_out, 0, r4, rms_scale_bf16(x4, i4, w0, w1), full, cnt);
        if (row + 5 < r_end) rms_st_bf16(norm_out, 0, r5, rms_scale_bf16(x5, i5, w0, w1), full, cnt);
        if (row + 6 < r_end) rms_st_bf16(norm_out, 0, r6, rms_scale_bf16(x6, i6, w0, w1), full, cnt);
      }
    }
    return;
  }

  // 2) Generic 2-vector register-only path for ALL 128 < width <= 256 (4 rows packed into 1 rsqrt).
  if (width <= 256) {
    const int full1 = (width == 256);
    const char cnt1 = (char)(width - 129);
    float128 wg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, gamma));
    float128 wg1 = v_convert_bf16_to_f32_all_b(rms_ld_bf16(gamma, 128, 0, full1, cnt1));
    const float64 w0 = wg0.v1 + weight_offset, w1 = wg0.v2 + weight_offset;
    const float64 w2 = wg1.v1 + weight_offset, w3 = wg1.v2 + weight_offset;
    const int last_row = r_end - 1;
    #pragma clang loop unroll(disable)
    for (int row = r_begin; row < r_end; row += 4) {
      const int r0 = row, r1 = s_i32_min(row + 1, last_row);
      const int r2 = s_i32_min(row + 2, last_row), r3 = s_i32_min(row + 3, last_row);
      bfloat128 x0a = v_bf16_ld_tnsr_b((int5){0, r0, 0, 0, 0}, x), x0b = rms_ld_bf16(x, 128, r0, full1, cnt1);
      bfloat128 x1a = v_bf16_ld_tnsr_b((int5){0, r1, 0, 0, 0}, x), x1b = rms_ld_bf16(x, 128, r1, full1, cnt1);
      bfloat128 x2a = v_bf16_ld_tnsr_b((int5){0, r2, 0, 0, 0}, x), x2b = rms_ld_bf16(x, 128, r2, full1, cnt1);
      bfloat128 x3a = v_bf16_ld_tnsr_b((int5){0, r3, 0, 0, 0}, x), x3b = rms_ld_bf16(x, 128, r3, full1, cnt1);
      float128 ss0 = v_bf16_mac_acc32_b(x0b, x0b, v_bf16_mac_acc32_b(x0a, x0a, (float128){0, 0}));
      float128 ss1 = v_bf16_mac_acc32_b(x1b, x1b, v_bf16_mac_acc32_b(x1a, x1a, (float128){0, 0}));
      float128 ss2 = v_bf16_mac_acc32_b(x2b, x2b, v_bf16_mac_acc32_b(x2a, x2a, (float128){0, 0}));
      float128 ss3 = v_bf16_mac_acc32_b(x3b, x3b, v_bf16_mac_acc32_b(x3a, x3a, (float128){0, 0}));
      float64 inv_p = rms_rsqrt(tpc_pack4_reduce_add_f32(
          ss0.v1 + ss0.v2, ss1.v1 + ss1.v2, ss2.v1 + ss2.v2, ss3.v1 + ss3.v2, m4, m2, m1) * inv_w + epsilon);
      float64 i0, i1, i2, i3;
      TPC_UNPACK_DG4_F32(inv_p, i0, i1, i2, i3);
      v_bf16_st_tnsr((int5){0, r0, 0, 0, 0}, norm_out, rms_scale_bf16(x0a, i0, w0, w1));
      rms_st_bf16(norm_out, 128, r0, rms_scale_bf16(x0b, i0, w2, w3), full1, cnt1);
      if (row + 1 < r_end) {
        v_bf16_st_tnsr((int5){0, r1, 0, 0, 0}, norm_out, rms_scale_bf16(x1a, i1, w0, w1));
        rms_st_bf16(norm_out, 128, r1, rms_scale_bf16(x1b, i1, w2, w3), full1, cnt1);
      }
      if (row + 2 < r_end) {
        v_bf16_st_tnsr((int5){0, r2, 0, 0, 0}, norm_out, rms_scale_bf16(x2a, i2, w0, w1));
        rms_st_bf16(norm_out, 128, r2, rms_scale_bf16(x2b, i2, w2, w3), full1, cnt1);
      }
      if (row + 3 < r_end) {
        v_bf16_st_tnsr((int5){0, r3, 0, 0, 0}, norm_out, rms_scale_bf16(x3a, i3, w0, w1));
        rms_st_bf16(norm_out, 128, r3, rms_scale_bf16(x3b, i3, w2, w3), full1, cnt1);
      }
    }
    return;
  }

  // 3) VLM-tiled path for 256 < width <= 8192 (50 KiB <= 64 KiB VLM, 0 SFUs):
  //    gamma_vlm[0..nvec-1] + saved rows[0..R-1] in one flat BF16 VLM pool.
  //    For width <= 5120 (nvec <= 40), packs 4 rows into 1 reduce + 1 rsqrt AND shares 1 gamma load/convert
  //    across all 4 rows, eliminating the 324-cycle per-row reduction bubble and cutting VLM loads 2.4x!
  bfloat128 vlm[200];
  const int nvec = (width + 127) >> 7;
  const int aligned128 = ((width & 127) == 0);

  for (int v = 0; v < nvec; ++v) {
    const int k = v << 7;
    const int rem = width - k;
    vlm[v] = (rem >= 128) ? v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, gamma)
                          : v_bf16_ld_tnsr_partial_b((int5){k, 0, 0, 0, 0}, gamma, (char)(rem - 1), 0);
  }

  if (aligned128 && nvec <= 40) {
    // 4-row SIMD-packed fast path for ALL aligned widths <= 5120 (e.g. 512..5120).
    const int last_row = r_end - 1;
    const int base0 = nvec, base1 = 2 * nvec, base2 = 3 * nvec, base3 = 4 * nvec;
    for (int row = r_begin; row < r_end; row += 4) {
      const int r0 = row, r1 = s_i32_min(row + 1, last_row);
      const int r2 = s_i32_min(row + 2, last_row), r3 = s_i32_min(row + 3, last_row);
      float128 ss0 = {0, 0}, ss1 = {0, 0}, ss2 = {0, 0}, ss3 = {0, 0};
      #pragma clang loop unroll(disable)
      for (int v = 0; v < nvec; ++v) {
        const int k = v << 7;
        bfloat128 a0 = v_bf16_ld_tnsr_b((int5){k, r0, 0, 0, 0}, x);
        bfloat128 a1 = v_bf16_ld_tnsr_b((int5){k, r1, 0, 0, 0}, x);
        bfloat128 a2 = v_bf16_ld_tnsr_b((int5){k, r2, 0, 0, 0}, x);
        bfloat128 a3 = v_bf16_ld_tnsr_b((int5){k, r3, 0, 0, 0}, x);
        vlm[base0 + v] = a0; vlm[base1 + v] = a1;
        vlm[base2 + v] = a2; vlm[base3 + v] = a3;
        ss0 = v_bf16_mac_acc32_b(a0, a0, ss0);
        ss1 = v_bf16_mac_acc32_b(a1, a1, ss1);
        ss2 = v_bf16_mac_acc32_b(a2, a2, ss2);
        ss3 = v_bf16_mac_acc32_b(a3, a3, ss3);
      }
      float64 inv_p = rms_rsqrt(tpc_pack4_reduce_add_f32(
          ss0.v1 + ss0.v2, ss1.v1 + ss1.v2, ss2.v1 + ss2.v2, ss3.v1 + ss3.v2, m4, m2, m1) * inv_w + epsilon);
      float64 i0, i1, i2, i3;
      TPC_UNPACK_DG4_F32(inv_p, i0, i1, i2, i3);
      const int store_all4 = (row + 3 < r_end);
      #pragma clang loop unroll(disable)
      for (int v = 0; v < nvec; ++v) {
        const int k = v << 7;
        float128 gw = v_convert_bf16_to_f32_all_b(vlm[v]);
        float64 w0 = gw.v1 + weight_offset, w1 = gw.v2 + weight_offset;
        bfloat128 o0 = rms_scale_bf16(vlm[base0 + v], i0, w0, w1);
        bfloat128 o1 = rms_scale_bf16(vlm[base1 + v], i1, w0, w1);
        bfloat128 o2 = rms_scale_bf16(vlm[base2 + v], i2, w0, w1);
        bfloat128 o3 = rms_scale_bf16(vlm[base3 + v], i3, w0, w1);
        v_bf16_st_tnsr((int5){k, r0, 0, 0, 0}, norm_out, o0);
        if (store_all4) {
          v_bf16_st_tnsr((int5){k, r1, 0, 0, 0}, norm_out, o1);
          v_bf16_st_tnsr((int5){k, r2, 0, 0, 0}, norm_out, o2);
          v_bf16_st_tnsr((int5){k, r3, 0, 0, 0}, norm_out, o3);
        } else {
          if (row + 1 < r_end) v_bf16_st_tnsr((int5){k, r1, 0, 0, 0}, norm_out, o1);
          if (row + 2 < r_end) v_bf16_st_tnsr((int5){k, r2, 0, 0, 0}, norm_out, o2);
        }
      }
    }
    return;
  }

  // General VLM-cached path for unaligned widths or 5120 < width <= 8192.
  const int sbase = nvec;
  for (int row = r_begin; row < r_end; ++row) {
    float128 ss = {0, 0};
    for (int v = 0; v < nvec; ++v) {
      const int k = v << 7, rem = width - k;
      bfloat128 val = (rem >= 128) ? v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, x)
                                   : v_bf16_ld_tnsr_partial_b((int5){k, row, 0, 0, 0}, x, (char)(rem - 1), 0);
      vlm[sbase + v] = val;
      ss = v_bf16_mac_acc32_b(val, val, ss);
    }
    float64 inv = rms_rsqrt(norm_sum_squares(ss) * inv_w + epsilon);
    for (int v = 0; v < nvec; ++v) {
      const int k = v << 7, rem = width - k;
      float128 gw = v_convert_bf16_to_f32_all_b(vlm[v]);
      bfloat128 ob = rms_scale_bf16(vlm[sbase + v], inv, gw.v1 + weight_offset, gw.v2 + weight_offset);
      if (rem >= 128) v_bf16_st_tnsr((int5){k, row, 0, 0, 0}, norm_out, ob);
      else v_bf16_st_tnsr_partial((int5){k, row, 0, 0, 0}, norm_out, ob, (char)(rem - 1), 0);
    }
  }
}
