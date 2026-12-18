// SPDX-License-Identifier: Apache-2.0
// 24-core Storage/Compute-Orthogonal Banded Sliding-Window KV Gather into 48 MiB BF16 SRAM:
//   KV_FORMAT == 0 : k_cache {D, num_slots} BF16
//   KV_FORMAT == 1 : k_cache {D, num_slots} FP8_143 + k_scale {D/32, num_slots} UINT8 OCP UE8M0
//   KV_FORMAT == 2 : k_cache {D/2, num_slots} UINT8 E2M1 + k_scale {D/32, num_slots} UINT8 OCP UE8M0
//   kv_slots : {total_kv} INT32 (optional when has_slots == 0 -> identity slot = kv_start + k)
//   kv_sram  : {D, k_pad} BF16  (rows [0..k_len-1] gathered & unpacked, [k_len..k_pad-1] zero-filled)
//
// 1D index space {k_pad}: each work unit owns whole D-element rows (D % 32 == 0).
// When D % 128 == 0, every row is an exact multiple of 256B cache lines.

#include "tpc_kv_codec.h"

#if KV_FORMAT == 0
void main(tensor k_cache, tensor kv_slots, tensor kv_sram,
          int D, int num_slots, int kv_start, int k_len, int k_pad, int has_slots) {
#else
void main(tensor k_cache, tensor k_scale, tensor kv_slots, tensor kv_sram,
          int D, int num_slots, int kv_start, int k_len, int k_pad, int has_slots) {
#endif
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int k_end = s_i32_min(end[0], k_pad);
  const bfloat128 z128 = (bfloat128)0;
#if KV_FORMAT != 0
  const uint64 dg_shift = tpc_kv_dg_shift();
  const uchar256 sh0 = tpc_kv_make_scale_shuf16(0u);
  const uchar256 sh1 = tpc_kv_make_scale_shuf16(1u);
  const uchar256 sh2 = tpc_kv_make_scale_shuf16(2u);
  const uchar256 sh3 = tpc_kv_make_scale_shuf16(3u);
#endif
#if KV_FORMAT == 2
  const uchar256 mxfp4_lut = tpc_kv_make_mxfp4_lut();
#endif

  int k = beg[0];
#if KV_FORMAT == 0
  // 4-row cross-iteration A/B software-pipelined fastpath for D == 512 BF16:
  // keeps 4 KiB/core (96 KiB across 24 cores) in flight on HBM instead of draining every 1 row.
  if (D == 512) {
    #pragma clang loop unroll(disable)
    for (; k + 4 <= k_end; k += 4) {
      int s0 = (k + 0 < k_len) ? (has_slots ? s_i32_ld_g(gen_addr((int5){kv_start + k + 0, 0, 0, 0, 0}, kv_slots)) : (kv_start + k + 0)) : -1;
      int s1 = (k + 1 < k_len) ? (has_slots ? s_i32_ld_g(gen_addr((int5){kv_start + k + 1, 0, 0, 0, 0}, kv_slots)) : (kv_start + k + 1)) : -1;
      int s2 = (k + 2 < k_len) ? (has_slots ? s_i32_ld_g(gen_addr((int5){kv_start + k + 2, 0, 0, 0, 0}, kv_slots)) : (kv_start + k + 2)) : -1;
      int s3 = (k + 3 < k_len) ? (has_slots ? s_i32_ld_g(gen_addr((int5){kv_start + k + 3, 0, 0, 0, 0}, kv_slots)) : (kv_start + k + 3)) : -1;
      const int v0 = (s0 >= 0 && s0 < num_slots);
      const int v1 = (s1 >= 0 && s1 < num_slots);
      const int v2 = (s2 >= 0 && s2 < num_slots);
      const int v3 = (s3 >= 0 && s3 < num_slots);
      if (v0 && v1 && v2 && v3) {
        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_cache);
        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, s0, 0, 0, 0}, k_cache);
        const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){256, s0, 0, 0, 0}, k_cache);
        const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){384, s0, 0, 0, 0}, k_cache);
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_cache);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, s1, 0, 0, 0}, k_cache);
        const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, s1, 0, 0, 0}, k_cache);
        const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, s1, 0, 0, 0}, k_cache);
        const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_cache);
        const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, s2, 0, 0, 0}, k_cache);
        const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){256, s2, 0, 0, 0}, k_cache);
        const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){384, s2, 0, 0, 0}, k_cache);
        const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_cache);
        const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, s3, 0, 0, 0}, k_cache);
        const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){256, s3, 0, 0, 0}, k_cache);
        const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){384, s3, 0, 0, 0}, k_cache);
        v_bf16_st_tnsr((int5){  0, k + 0, 0, 0, 0}, kv_sram, a0);
        v_bf16_st_tnsr((int5){128, k + 0, 0, 0, 0}, kv_sram, a1);
        v_bf16_st_tnsr((int5){256, k + 0, 0, 0, 0}, kv_sram, a2);
        v_bf16_st_tnsr((int5){384, k + 0, 0, 0, 0}, kv_sram, a3);
        v_bf16_st_tnsr((int5){  0, k + 1, 0, 0, 0}, kv_sram, b0);
        v_bf16_st_tnsr((int5){128, k + 1, 0, 0, 0}, kv_sram, b1);
        v_bf16_st_tnsr((int5){256, k + 1, 0, 0, 0}, kv_sram, b2);
        v_bf16_st_tnsr((int5){384, k + 1, 0, 0, 0}, kv_sram, b3);
        v_bf16_st_tnsr((int5){  0, k + 2, 0, 0, 0}, kv_sram, c0);
        v_bf16_st_tnsr((int5){128, k + 2, 0, 0, 0}, kv_sram, c1);
        v_bf16_st_tnsr((int5){256, k + 2, 0, 0, 0}, kv_sram, c2);
        v_bf16_st_tnsr((int5){384, k + 2, 0, 0, 0}, kv_sram, c3);
        v_bf16_st_tnsr((int5){  0, k + 3, 0, 0, 0}, kv_sram, d0);
        v_bf16_st_tnsr((int5){128, k + 3, 0, 0, 0}, kv_sram, d1);
        v_bf16_st_tnsr((int5){256, k + 3, 0, 0, 0}, kv_sram, d2);
        v_bf16_st_tnsr((int5){384, k + 3, 0, 0, 0}, kv_sram, d3);
        continue;
      }
      break;
    }
  }
#endif

  for (; k < k_end; ++k) {
    int slot = -1;
    if (k < k_len) {
      slot = (has_slots != 0)
          ? s_i32_ld_g(gen_addr((int5){kv_start + k, 0, 0, 0, 0}, kv_slots))
          : (kv_start + k);
    }
    const int valid = (slot >= 0 && slot < num_slots);
    if (valid) {
#if KV_FORMAT == 0
      int d = 0;
      #pragma clang loop unroll(disable)
      for (; d + 512 <= D; d += 512) {
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){d,       slot, 0, 0, 0}, k_cache);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){d + 128, slot, 0, 0, 0}, k_cache);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){d + 256, slot, 0, 0, 0}, k_cache);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){d + 384, slot, 0, 0, 0}, k_cache);
        v_bf16_st_tnsr((int5){d,       k, 0, 0, 0}, kv_sram, v0);
        v_bf16_st_tnsr((int5){d + 128, k, 0, 0, 0}, kv_sram, v1);
        v_bf16_st_tnsr((int5){d + 256, k, 0, 0, 0}, kv_sram, v2);
        v_bf16_st_tnsr((int5){d + 384, k, 0, 0, 0}, kv_sram, v3);
      }
      for (; d < D; d += 128) {
        const int rem = D - d;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){d, k, 0, 0, 0}, kv_sram,
                         v_bf16_ld_tnsr_b((int5){d, slot, 0, 0, 0}, k_cache));
        } else {
          const char cnt = (char)(rem - 1);
          v_bf16_st_tnsr_partial((int5){d, k, 0, 0, 0}, kv_sram,
                                 v_bf16_ld_tnsr_partial_b((int5){d, slot, 0, 0, 0}, k_cache, cnt, 0),
                                 cnt, 0);
        }
      }
#elif KV_FORMAT == 1
      if (D == 512) {
        const minifloat256 w0 = v_f8_ld_tnsr_b((int5){  0, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 w1 = v_f8_ld_tnsr_b((int5){128, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 w2 = v_f8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 w3 = v_f8_ld_tnsr_b((int5){384, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 s_raw = v_u8_ld_tnsr_b((int5){0, slot, 0, 0, 0}, k_scale);
        bfloat128 o0, o1, o2, o3;
        TPC_KV_APPLY_UE8M0_QUAD_512(s_raw, sh0, sh1, sh2, sh3,
                                    v_convert_f8_to_bf16_b(w0), v_convert_f8_to_bf16_b(w1),
                                    v_convert_f8_to_bf16_b(w2), v_convert_f8_to_bf16_b(w3),
                                    o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, k, 0, 0, 0}, kv_sram, o0);
        v_bf16_st_tnsr((int5){128, k, 0, 0, 0}, kv_sram, o1);
        v_bf16_st_tnsr((int5){256, k, 0, 0, 0}, kv_sram, o2);
        v_bf16_st_tnsr((int5){384, k, 0, 0, 0}, kv_sram, o3);
      } else {
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; d += 128) {
          const int rem = D - d;
          const bfloat128 v = tpc_kv_dequant_128_2d_fp8(k_cache, k_scale, d, slot, D, rem, dg_shift);
          if (rem >= 128) {
            v_bf16_st_tnsr((int5){d, k, 0, 0, 0}, kv_sram, v);
          } else {
            v_bf16_st_tnsr_partial((int5){d, k, 0, 0, 0}, kv_sram, v, (char)(rem - 1), 0);
          }
        }
      }
#elif KV_FORMAT == 2
      if (D == 512) {
        const uchar256 r0 = v_u8_ld_tnsr_b((int5){  0, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 r1 = v_u8_ld_tnsr_b((int5){128, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 s_raw = v_u8_ld_tnsr_b((int5){0, slot, 0, 0, 0}, k_scale);
        const uchar256 i0 = (r0 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 i1 = (r1 & (uchar256)0x0F) | (uchar256)0x80;
        const bfloat256 b0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i0, 0, i0), SW_LINEAR);
        const bfloat256 b1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i1, 0, i1), SW_LINEAR);
        bfloat128 o0, o1, o2, o3;
        TPC_KV_APPLY_UE8M0_QUAD_512(s_raw, sh0, sh1, sh2, sh3, b0.v1, b0.v2, b1.v1, b1.v2, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, k, 0, 0, 0}, kv_sram, o0);
        v_bf16_st_tnsr((int5){128, k, 0, 0, 0}, kv_sram, o1);
        v_bf16_st_tnsr((int5){256, k, 0, 0, 0}, kv_sram, o2);
        v_bf16_st_tnsr((int5){384, k, 0, 0, 0}, kv_sram, o3);
      } else {
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; d += 256) {
          const int rem = D - d;
          const bfloat256 v = tpc_kv_dequant_256_2d_mxfp4(
              k_cache, k_scale, d, slot, D, rem, mxfp4_lut, dg_shift);
          const int rem0 = s_i32_min(rem, 128);
          if (rem0 >= 128) {
            v_bf16_st_tnsr((int5){d, k, 0, 0, 0}, kv_sram, v.v1);
          } else {
            v_bf16_st_tnsr_partial((int5){d, k, 0, 0, 0}, kv_sram, v.v1, (char)(rem0 - 1), 0);
          }
          if (rem > 128) {
            const int rem1 = s_i32_min(rem - 128, 128);
            if (rem1 >= 128) {
              v_bf16_st_tnsr((int5){d + 128, k, 0, 0, 0}, kv_sram, v.v2);
            } else {
              v_bf16_st_tnsr_partial((int5){d + 128, k, 0, 0, 0}, kv_sram, v.v2, (char)(rem1 - 1), 0);
            }
          }
        }
      }
#endif
    } else {
      int d = 0;
      #pragma clang loop unroll(disable)
      for (; d + 512 <= D; d += 512) {
        v_bf16_st_tnsr((int5){d,       k, 0, 0, 0}, kv_sram, z128);
        v_bf16_st_tnsr((int5){d + 128, k, 0, 0, 0}, kv_sram, z128);
        v_bf16_st_tnsr((int5){d + 256, k, 0, 0, 0}, kv_sram, z128);
        v_bf16_st_tnsr((int5){d + 384, k, 0, 0, 0}, kv_sram, z128);
      }
      for (; d < D; d += 128) {
        const int rem = D - d;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){d, k, 0, 0, 0}, kv_sram, z128);
        } else {
          v_bf16_st_tnsr_partial((int5){d, k, 0, 0, 0}, kv_sram, z128, (char)(rem - 1), 0);
        }
      }
    }
  }
}
