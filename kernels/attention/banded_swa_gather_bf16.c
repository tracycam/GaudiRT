// SPDX-License-Identifier: Apache-2.0
// 24-core Banded Sliding-Window KV Gather into 48 MiB SRAM (256B CL safe):
//   k_cache  : {D, num_slots} BF16
//   kv_slots : {total_kv} INT32 (optional when has_slots == 0 -> identity slot = kv_start + k)
//   kv_sram  : {D, k_pad} BF16  (rows [0..k_len-1] gathered, [k_len..k_pad-1] zero-filled)
//
// 1D index space {k_pad}: each work unit owns whole D-element rows (D % 32 == 0).
// When D % 128 == 0, every row is an exact multiple of 256B cache lines.

void main(tensor k_cache, tensor kv_slots, tensor kv_sram,
          int D, int num_slots, int kv_start, int k_len, int k_pad, int has_slots) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int k_end = s_i32_min(end[0], k_pad);
  const bfloat128 z128 = (bfloat128)0;

  for (int k = beg[0]; k < k_end; ++k) {
    int slot = -1;
    if (k < k_len) {
      slot = (has_slots != 0)
          ? s_i32_ld_g(gen_addr((int5){kv_start + k, 0, 0, 0, 0}, kv_slots))
          : (kv_start + k);
    }
    const int valid = (slot >= 0 && slot < num_slots);
    if (valid) {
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
