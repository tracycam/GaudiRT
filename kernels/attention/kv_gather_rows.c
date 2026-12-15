// SPDX-License-Identifier: Apache-2.0
// Storage/Compute-Orthogonal 2D Row KV Gather + Dequant (0 SFU LUTs, 256B L1D Coherent):
//   KV_FORMAT == 0 : BF16    — src_data {D, max_slots} BF16
//   KV_FORMAT == 1 : FP8_143 — src_data {D, max_slots} FP8_143 + src_scale {D/32, max_slots} UINT8
//   KV_FORMAT == 2 : MXFP4   — src_data {D/2, max_slots} UINT8 + src_scale {D/32, max_slots} UINT8
//   slots : {num_tokens} INT32 (negative or >= max_slots zero-filled cleanly)
//   dst   : {D, num_tokens} BF16
//
// Each work unit owns `rows_per_blk` consecutive destination rows whose byte span is a multiple of
// 256B when `dst` is 256B-aligned, guaranteeing zero cross-core cacheline sharing across all 24
// TPC cores (Pitfall #9).

#include "tpc_kv_codec.h"

static inline void kv_gather_zero_row(tensor dst, int D, int t, bfloat128 z128) {
  for (int d = 0; d < D; d += 128) {
    const int rem = D - d;
    if (rem >= 128) {
      v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, dst, z128);
    } else {
      v_bf16_st_tnsr_partial((int5){d, t, 0, 0, 0}, dst, z128, (char)(rem - 1), 0);
    }
  }
}

#if KV_FORMAT == 0

void main(tensor src_data, tensor slots, tensor dst,
          int D, int num_tokens, int max_slots, int rows_per_blk) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const bfloat128 z128 = (bfloat128)0;

  for (int blk = beg[0]; blk < end[0]; ++blk) {
    const int t0 = blk * rows_per_blk;
    const int t1 = s_i32_min(t0 + rows_per_blk, num_tokens);
    for (int t = t0; t < t1; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0 || slot >= max_slots) {
        kv_gather_zero_row(dst, D, t, z128);
        continue;
      }
      for (int d = 0; d < D; d += 128) {
        const int rem = D - d;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, dst,
                         v_bf16_ld_tnsr_b((int5){d, slot, 0, 0, 0}, src_data));
        } else {
          const char cnt = (char)(rem - 1);
          v_bf16_st_tnsr_partial(
              (int5){d, t, 0, 0, 0}, dst,
              v_bf16_ld_tnsr_partial_b((int5){d, slot, 0, 0, 0}, src_data, cnt, 0),
              cnt, 0);
        }
      }
    }
  }
}

#elif KV_FORMAT == 1

void main(tensor src_data, tensor src_scale, tensor slots, tensor dst,
          int D, int num_tokens, int max_slots, int rows_per_blk) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const bfloat128 z128 = (bfloat128)0;
  const uint64 dg_shift = tpc_kv_dg_shift();

  for (int blk = beg[0]; blk < end[0]; ++blk) {
    const int t0 = blk * rows_per_blk;
    const int t1 = s_i32_min(t0 + rows_per_blk, num_tokens);
    for (int t = t0; t < t1; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0 || slot >= max_slots) {
        kv_gather_zero_row(dst, D, t, z128);
        continue;
      }
      for (int d = 0; d < D; d += 128) {
        const int rem = D - d;
        const bfloat128 v = tpc_kv_dequant_128_2d_fp8(
            src_data, src_scale, d, slot, D, rem, dg_shift);
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, dst, v);
        } else {
          v_bf16_st_tnsr_partial((int5){d, t, 0, 0, 0}, dst, v, (char)(rem - 1), 0);
        }
      }
    }
  }
}

#else  // KV_FORMAT == 2 (MXFP4)

void main(tensor src_data, tensor src_scale, tensor slots, tensor dst,
          int D, int num_tokens, int max_slots, int rows_per_blk) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const bfloat128 z128 = (bfloat128)0;
  const uint64 dg_shift = tpc_kv_dg_shift();
  const uchar256 mxfp4_lut = tpc_kv_make_mxfp4_lut();

  for (int blk = beg[0]; blk < end[0]; ++blk) {
    const int t0 = blk * rows_per_blk;
    const int t1 = s_i32_min(t0 + rows_per_blk, num_tokens);
    for (int t = t0; t < t1; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0 || slot >= max_slots) {
        kv_gather_zero_row(dst, D, t, z128);
        continue;
      }
      for (int d = 0; d < D; d += 256) {
        const int rem = D - d;
        const bfloat256 v = tpc_kv_dequant_256_2d_mxfp4(
            src_data, src_scale, d, slot, D, rem, mxfp4_lut, dg_shift);
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, dst, v.v1);
        } else {
          v_bf16_st_tnsr_partial((int5){d, t, 0, 0, 0}, dst, v.v1, (char)(rem - 1), 0);
        }
        if (rem > 128) {
          const int rem2 = rem - 128;
          if (rem2 >= 128) {
            v_bf16_st_tnsr((int5){d + 128, t, 0, 0, 0}, dst, v.v2);
          } else {
            v_bf16_st_tnsr_partial((int5){d + 128, t, 0, 0, 0}, dst, v.v2, (char)(rem2 - 1), 0);
          }
        }
      }
    }
  }
}

#endif
