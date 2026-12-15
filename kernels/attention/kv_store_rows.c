// SPDX-License-Identifier: Apache-2.0
// Storage/Compute-Orthogonal 2D Row KV Scatter Store (0 SFU LUTs, 256B L1D Coherent):
//   KV_FORMAT == 0 : BF16    — dst_data {D, max_slots} BF16
//   KV_FORMAT == 1 : FP8_143 — dst_data {D, max_slots} FP8_143 + dst_scale {D/32, max_slots} UINT8
//   KV_FORMAT == 2 : MXFP4   — dst_data {D/2, max_slots} UINT8 + dst_scale {D/32, max_slots} UINT8
//   src   : {D, num_tokens} BF16
//   slots : {num_tokens} INT32 (negative or >= max_slots skipped cleanly)
//
// Cacheline-ownership partitioning (Pitfall #9):
//   Index space {num_cores} where num_cores in {1, 16} (cl_mask = num_cores - 1).
//   Core `wid` owns every destination row with `((slot >> cl_shift) & cl_mask) == wid`, guaranteeing
//   that no two TPC cores ever write bytes inside the same 256B cacheline of `dst_data` or `dst_scale`
//   even under arbitrary scattered `slots`.
//   When `KV_FORMAT == 0` and `cl_shift == 0` (D*2 % 256 == 0, 256B-aligned base), `direct_mode != 0`
//   partitions tokens directly across all 24 cores via `{num_tokens}` with zero slot rescan.

#include "tpc_kv_codec.h"

#if KV_FORMAT == 0

void main(tensor src, tensor slots, tensor dst_data,
          int D, int num_tokens, int max_slots,
          int cl_shift, int cl_mask, int direct_mode) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  if (direct_mode != 0) {
    const int t_end = s_i32_min(end[0], num_tokens);
    for (int t = beg[0]; t < t_end; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0 || slot >= max_slots) continue;
      for (int c = 0; c < D; c += 128) {
        const int rem = D - c;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){c, slot, 0, 0, 0}, dst_data,
                         v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, src));
        } else {
          const char cnt = (char)(rem - 1);
          v_bf16_st_tnsr_partial((int5){c, slot, 0, 0, 0}, dst_data,
                                 v_bf16_ld_tnsr_partial_b((int5){c, t, 0, 0, 0}, src, cnt, 0),
                                 cnt, 0);
        }
      }
    }
    return;
  }

  for (int wid = beg[0]; wid < end[0]; ++wid) {
    for (int t = 0; t < num_tokens; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0 || slot >= max_slots) continue;
      if (((slot >> cl_shift) & cl_mask) != wid) continue;
      for (int c = 0; c < D; c += 128) {
        const int rem = D - c;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){c, slot, 0, 0, 0}, dst_data,
                         v_bf16_ld_tnsr_b((int5){c, t, 0, 0, 0}, src));
        } else {
          const char cnt = (char)(rem - 1);
          v_bf16_st_tnsr_partial((int5){c, slot, 0, 0, 0}, dst_data,
                                 v_bf16_ld_tnsr_partial_b((int5){c, t, 0, 0, 0}, src, cnt, 0),
                                 cnt, 0);
        }
      }
    }
  }
}

#else  // KV_FORMAT == 1 (FP8_143) || KV_FORMAT == 2 (MXFP4)

void main(tensor src, tensor slots, tensor dst_data, tensor dst_scale,
          int D, int num_tokens, int max_slots,
          int cl_shift, int cl_mask) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 dg_shift = tpc_kv_dg_shift();

  for (int wid = beg[0]; wid < end[0]; ++wid) {
    for (int t = 0; t < num_tokens; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0 || slot >= max_slots) continue;
      if (((slot >> cl_shift) & cl_mask) != wid) continue;
      tpc_kv_quant_store_row_2d(src, t, 0, dst_data, dst_scale, slot, D, dg_shift);
    }
  }
}

#endif
