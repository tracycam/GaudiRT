// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Storage/Compute-Orthogonal Dual-Source Sparse Indexed KV Gather into 48 MiB BF16 SRAM:
//   KV_FORMAT == 0 : k_cache_{a,b} {D,   num_slots} BF16
//   KV_FORMAT == 1 : k_cache_{a,b} {D,   num_slots} FP8_143 + k_scale_{a,b} {D/32, num_slots} UINT8
//   KV_FORMAT == 2 : k_cache_{a,b} {D/2, num_slots} UINT8   + k_scale_{a,b} {D/32, num_slots} UINT8
//   indices_a : {k_a, ct} INT32        (slots into k_cache_a; <0 or >=num_slots_a masked)
//   lengths_a : {ct} INT32             (optional; masked when j >= lengths_a[t])
//   indices_b : {k_b, ct} INT32        (optional when k_b == 0)
//   lengths_b : {ct} INT32             (optional)
//   kv_sram   : {D, k_pad, ct} BF16    (k_pad = align_up(k_a + k_b, 128), zero-filled on invalid)
//   mask_sram : {k_pad, ct} FP32       (0.0f valid, -inf invalid/padding)
//
// 2D index space {k_pad / 64, ct}: each work unit owns an exact 64-slot block (256B of
// mask_sram and 64*D*2 bytes of kv_sram -> zero cross-core cache-line sharing even at ct == 1!).

#include "tpc_kv_codec.h"

static inline void zero_sram_row(tensor kv_sram, int D, int j, int t, bfloat128 z128) {
  int d = 0;
  #pragma clang loop unroll(disable)
  for (; d + 512 <= D; d += 512) {
    v_bf16_st_tnsr((int5){d,       j, t, 0, 0}, kv_sram, z128);
    v_bf16_st_tnsr((int5){d + 128, j, t, 0, 0}, kv_sram, z128);
    v_bf16_st_tnsr((int5){d + 256, j, t, 0, 0}, kv_sram, z128);
    v_bf16_st_tnsr((int5){d + 384, j, t, 0, 0}, kv_sram, z128);
  }
  for (; d < D; d += 128) {
    const int rem = D - d;
    if (rem >= 128) {
      v_bf16_st_tnsr((int5){d, j, t, 0, 0}, kv_sram, z128);
    } else {
      v_bf16_st_tnsr_partial((int5){d, j, t, 0, 0}, kv_sram, z128, (char)(rem - 1), 0);
    }
  }
}

#if KV_FORMAT == 0

static inline void copy_row_full_or_zero(tensor k_cache, tensor kv_sram,
                                         int slot, int valid, int D, int j, int t, bfloat128 z128) {
  if (!valid) {
    zero_sram_row(kv_sram, D, j, t, z128);
    return;
  }
  int d = 0;
  #pragma clang loop unroll(disable)
  for (; d + 512 <= D; d += 512) {
    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){d,       slot, 0, 0, 0}, k_cache);
    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){d + 128, slot, 0, 0, 0}, k_cache);
    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){d + 256, slot, 0, 0, 0}, k_cache);
    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){d + 384, slot, 0, 0, 0}, k_cache);
    v_bf16_st_tnsr((int5){d,       j, t, 0, 0}, kv_sram, v0);
    v_bf16_st_tnsr((int5){d + 128, j, t, 0, 0}, kv_sram, v1);
    v_bf16_st_tnsr((int5){d + 256, j, t, 0, 0}, kv_sram, v2);
    v_bf16_st_tnsr((int5){d + 384, j, t, 0, 0}, kv_sram, v3);
  }
  for (; d < D; d += 128) {
    const int rem = D - d;
    if (rem >= 128) {
      v_bf16_st_tnsr((int5){d, j, t, 0, 0}, kv_sram,
                     v_bf16_ld_tnsr_b((int5){d, slot, 0, 0, 0}, k_cache));
    } else {
      const char cnt = (char)(rem - 1);
      v_bf16_st_tnsr_partial((int5){d, j, t, 0, 0}, kv_sram,
                             v_bf16_ld_tnsr_partial_b((int5){d, slot, 0, 0, 0}, k_cache, cnt, 0),
                             cnt, 0);
    }
  }
}

static inline void gather_block64_pool(tensor k_cache, tensor indices, tensor kv_sram, tensor mask_sram,
                                       int D, int num_slots, int lim, int idx_base, int j0, int t,
                                       int64 lid_i, bfloat128 z128, float neg_inf) {
  const int64 slots_v = v_i32_ld_tnsr_b((int5){idx_base, t, 0, 0, 0}, indices);
  const int64 idx_v = lid_i + idx_base;
  float64 mvec = v_f32_sel_less_i32_b(idx_v, lim, 0.0f, neg_inf);
  mvec = v_f32_sel_geq_i32_b(slots_v, 0, mvec, neg_inf);
  mvec = v_f32_sel_less_i32_b(slots_v, num_slots, mvec, neg_inf);
  v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);

  const int n_lim = s_i32_min(64, s_i32_max(0, lim - idx_base));
  if (idx_base + 64 < lim) {
    prefetch(gen_addr((int5){idx_base + 64, t, 0, 0, 0}, indices));
  }
  int o = 0;

  if (D == 512) {
    // True cross-iteration 4-row-in-flight software pipeline (16 VRF regs, 0 VRF copies):
    // Buffer A (a0..b3) and Buffer B (c0..d3) alternate so 2 rows are always returning from HBM
    // while the previous 2 rows drain to 48 MiB SRAM, hiding HBM random-row latency continuously
    // across the entire 64-slot block instead of draining every 2 rows.
    int has_a = 0;
    int aj = 0;
    bfloat128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
    bfloat128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;

    #pragma clang loop unroll(disable)
    for (; o + 4 <= n_lim; o += 4) {
      const int s0 = s_i32_ld_g(gen_addr((int5){idx_base + o + 0, t, 0, 0, 0}, indices));
      const int s1 = s_i32_ld_g(gen_addr((int5){idx_base + o + 1, t, 0, 0, 0}, indices));
      const int s2 = s_i32_ld_g(gen_addr((int5){idx_base + o + 2, t, 0, 0, 0}, indices));
      const int s3 = s_i32_ld_g(gen_addr((int5){idx_base + o + 3, t, 0, 0, 0}, indices));
      const int v0_ok = (s0 >= 0 && s0 < num_slots);
      const int v1_ok = (s1 >= 0 && s1 < num_slots);
      const int v2_ok = (s2 >= 0 && s2 < num_slots);
      const int v3_ok = (s3 >= 0 && s3 < num_slots);
      if (v0_ok & v1_ok & v2_ok & v3_ok) {
        // Issue B (rows o+0, o+1) while previous A (rows o-2, o-1) is ready -> 4 rows in flight!
        const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_cache);
        const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, s0, 0, 0, 0}, k_cache);
        const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){256, s0, 0, 0, 0}, k_cache);
        const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){384, s0, 0, 0, 0}, k_cache);
        const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_cache);
        const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, s1, 0, 0, 0}, k_cache);
        const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){256, s1, 0, 0, 0}, k_cache);
        const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){384, s1, 0, 0, 0}, k_cache);
        if (has_a) {
          v_bf16_st_tnsr((int5){  0, aj + 0, t, 0, 0}, kv_sram, a0);
          v_bf16_st_tnsr((int5){128, aj + 0, t, 0, 0}, kv_sram, a1);
          v_bf16_st_tnsr((int5){256, aj + 0, t, 0, 0}, kv_sram, a2);
          v_bf16_st_tnsr((int5){384, aj + 0, t, 0, 0}, kv_sram, a3);
          v_bf16_st_tnsr((int5){  0, aj + 1, t, 0, 0}, kv_sram, b0);
          v_bf16_st_tnsr((int5){128, aj + 1, t, 0, 0}, kv_sram, b1);
          v_bf16_st_tnsr((int5){256, aj + 1, t, 0, 0}, kv_sram, b2);
          v_bf16_st_tnsr((int5){384, aj + 1, t, 0, 0}, kv_sram, b3);
        }
        // Issue next A (rows o+2, o+3) BEFORE storing B (rows o+0, o+1) -> stays 4 rows in flight!
        a0 = v_bf16_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_cache);
        a1 = v_bf16_ld_tnsr_b((int5){128, s2, 0, 0, 0}, k_cache);
        a2 = v_bf16_ld_tnsr_b((int5){256, s2, 0, 0, 0}, k_cache);
        a3 = v_bf16_ld_tnsr_b((int5){384, s2, 0, 0, 0}, k_cache);
        b0 = v_bf16_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_cache);
        b1 = v_bf16_ld_tnsr_b((int5){128, s3, 0, 0, 0}, k_cache);
        b2 = v_bf16_ld_tnsr_b((int5){256, s3, 0, 0, 0}, k_cache);
        b3 = v_bf16_ld_tnsr_b((int5){384, s3, 0, 0, 0}, k_cache);

        v_bf16_st_tnsr((int5){  0, j0 + o + 0, t, 0, 0}, kv_sram, c0);
        v_bf16_st_tnsr((int5){128, j0 + o + 0, t, 0, 0}, kv_sram, c1);
        v_bf16_st_tnsr((int5){256, j0 + o + 0, t, 0, 0}, kv_sram, c2);
        v_bf16_st_tnsr((int5){384, j0 + o + 0, t, 0, 0}, kv_sram, c3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 1, t, 0, 0}, kv_sram, d0);
        v_bf16_st_tnsr((int5){128, j0 + o + 1, t, 0, 0}, kv_sram, d1);
        v_bf16_st_tnsr((int5){256, j0 + o + 1, t, 0, 0}, kv_sram, d2);
        v_bf16_st_tnsr((int5){384, j0 + o + 1, t, 0, 0}, kv_sram, d3);
        aj = j0 + o + 2;
        has_a = 1;
      } else {
        if (has_a) {
          v_bf16_st_tnsr((int5){  0, aj + 0, t, 0, 0}, kv_sram, a0);
          v_bf16_st_tnsr((int5){128, aj + 0, t, 0, 0}, kv_sram, a1);
          v_bf16_st_tnsr((int5){256, aj + 0, t, 0, 0}, kv_sram, a2);
          v_bf16_st_tnsr((int5){384, aj + 0, t, 0, 0}, kv_sram, a3);
          v_bf16_st_tnsr((int5){  0, aj + 1, t, 0, 0}, kv_sram, b0);
          v_bf16_st_tnsr((int5){128, aj + 1, t, 0, 0}, kv_sram, b1);
          v_bf16_st_tnsr((int5){256, aj + 1, t, 0, 0}, kv_sram, b2);
          v_bf16_st_tnsr((int5){384, aj + 1, t, 0, 0}, kv_sram, b3);
          has_a = 0;
        }
        copy_row_full_or_zero(k_cache, kv_sram, s0, v0_ok, 512, j0 + o + 0, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s1, v1_ok, 512, j0 + o + 1, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s2, v2_ok, 512, j0 + o + 2, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s3, v3_ok, 512, j0 + o + 3, t, z128);
      }
    }
    if (has_a) {
      v_bf16_st_tnsr((int5){  0, aj + 0, t, 0, 0}, kv_sram, a0);
      v_bf16_st_tnsr((int5){128, aj + 0, t, 0, 0}, kv_sram, a1);
      v_bf16_st_tnsr((int5){256, aj + 0, t, 0, 0}, kv_sram, a2);
      v_bf16_st_tnsr((int5){384, aj + 0, t, 0, 0}, kv_sram, a3);
      v_bf16_st_tnsr((int5){  0, aj + 1, t, 0, 0}, kv_sram, b0);
      v_bf16_st_tnsr((int5){128, aj + 1, t, 0, 0}, kv_sram, b1);
      v_bf16_st_tnsr((int5){256, aj + 1, t, 0, 0}, kv_sram, b2);
      v_bf16_st_tnsr((int5){384, aj + 1, t, 0, 0}, kv_sram, b3);
    }
    for (; o < n_lim; ++o) {
      const int s = s_i32_ld_g(gen_addr((int5){idx_base + o, t, 0, 0, 0}, indices));
      copy_row_full_or_zero(k_cache, kv_sram, s, (s >= 0 && s < num_slots), 512, j0 + o, t, z128);
    }
    #pragma clang loop unroll(disable)
    for (; o < 64; ++o) {
      v_bf16_st_tnsr((int5){  0, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){128, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){256, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){384, j0 + o, t, 0, 0}, kv_sram, z128);
    }
    return;
  }

  if (D == 256) {
    // 8-row-in-flight software pipeline for D == 256 (16 VRF regs, 4 KiB/core in flight).
    int has_a = 0;
    int aj = 0;
    bfloat128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
    bfloat128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;

    #pragma clang loop unroll(disable)
    for (; o + 4 <= n_lim; o += 4) {
      const int s0 = s_i32_ld_g(gen_addr((int5){idx_base + o + 0, t, 0, 0, 0}, indices));
      const int s1 = s_i32_ld_g(gen_addr((int5){idx_base + o + 1, t, 0, 0, 0}, indices));
      const int s2 = s_i32_ld_g(gen_addr((int5){idx_base + o + 2, t, 0, 0, 0}, indices));
      const int s3 = s_i32_ld_g(gen_addr((int5){idx_base + o + 3, t, 0, 0, 0}, indices));
      const int v0_ok = (s0 >= 0 && s0 < num_slots);
      const int v1_ok = (s1 >= 0 && s1 < num_slots);
      const int v2_ok = (s2 >= 0 && s2 < num_slots);
      const int v3_ok = (s3 >= 0 && s3 < num_slots);
      if (v0_ok & v1_ok & v2_ok & v3_ok) {
        const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_cache);
        const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, s0, 0, 0, 0}, k_cache);
        const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_cache);
        const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){128, s1, 0, 0, 0}, k_cache);
        const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_cache);
        const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, s2, 0, 0, 0}, k_cache);
        const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_cache);
        const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){128, s3, 0, 0, 0}, k_cache);
        if (has_a) {
          v_bf16_st_tnsr((int5){  0, aj + 0, t, 0, 0}, kv_sram, a0);
          v_bf16_st_tnsr((int5){128, aj + 0, t, 0, 0}, kv_sram, a1);
          v_bf16_st_tnsr((int5){  0, aj + 1, t, 0, 0}, kv_sram, a2);
          v_bf16_st_tnsr((int5){128, aj + 1, t, 0, 0}, kv_sram, a3);
          v_bf16_st_tnsr((int5){  0, aj + 2, t, 0, 0}, kv_sram, b0);
          v_bf16_st_tnsr((int5){128, aj + 2, t, 0, 0}, kv_sram, b1);
          v_bf16_st_tnsr((int5){  0, aj + 3, t, 0, 0}, kv_sram, b2);
          v_bf16_st_tnsr((int5){128, aj + 3, t, 0, 0}, kv_sram, b3);
        }
        a0 = c0; a1 = c1; a2 = c2; a3 = c3;
        b0 = d0; b1 = d1; b2 = d2; b3 = d3;
        aj = j0 + o;
        has_a = 1;
      } else {
        if (has_a) {
          v_bf16_st_tnsr((int5){  0, aj + 0, t, 0, 0}, kv_sram, a0);
          v_bf16_st_tnsr((int5){128, aj + 0, t, 0, 0}, kv_sram, a1);
          v_bf16_st_tnsr((int5){  0, aj + 1, t, 0, 0}, kv_sram, a2);
          v_bf16_st_tnsr((int5){128, aj + 1, t, 0, 0}, kv_sram, a3);
          v_bf16_st_tnsr((int5){  0, aj + 2, t, 0, 0}, kv_sram, b0);
          v_bf16_st_tnsr((int5){128, aj + 2, t, 0, 0}, kv_sram, b1);
          v_bf16_st_tnsr((int5){  0, aj + 3, t, 0, 0}, kv_sram, b2);
          v_bf16_st_tnsr((int5){128, aj + 3, t, 0, 0}, kv_sram, b3);
          has_a = 0;
        }
        copy_row_full_or_zero(k_cache, kv_sram, s0, v0_ok, 256, j0 + o + 0, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s1, v1_ok, 256, j0 + o + 1, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s2, v2_ok, 256, j0 + o + 2, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s3, v3_ok, 256, j0 + o + 3, t, z128);
      }
    }
    if (has_a) {
      v_bf16_st_tnsr((int5){  0, aj + 0, t, 0, 0}, kv_sram, a0);
      v_bf16_st_tnsr((int5){128, aj + 0, t, 0, 0}, kv_sram, a1);
      v_bf16_st_tnsr((int5){  0, aj + 1, t, 0, 0}, kv_sram, a2);
      v_bf16_st_tnsr((int5){128, aj + 1, t, 0, 0}, kv_sram, a3);
      v_bf16_st_tnsr((int5){  0, aj + 2, t, 0, 0}, kv_sram, b0);
      v_bf16_st_tnsr((int5){128, aj + 2, t, 0, 0}, kv_sram, b1);
      v_bf16_st_tnsr((int5){  0, aj + 3, t, 0, 0}, kv_sram, b2);
      v_bf16_st_tnsr((int5){128, aj + 3, t, 0, 0}, kv_sram, b3);
    }
    for (; o < n_lim; ++o) {
      const int s = s_i32_ld_g(gen_addr((int5){idx_base + o, t, 0, 0, 0}, indices));
      copy_row_full_or_zero(k_cache, kv_sram, s, (s >= 0 && s < num_slots), 256, j0 + o, t, z128);
    }
    #pragma clang loop unroll(disable)
    for (; o < 64; ++o) {
      v_bf16_st_tnsr((int5){  0, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){128, j0 + o, t, 0, 0}, kv_sram, z128);
    }
    return;
  }

  for (; o < n_lim; ++o) {
    const int s = s_i32_ld_g(gen_addr((int5){idx_base + o, t, 0, 0, 0}, indices));
    copy_row_full_or_zero(k_cache, kv_sram, s, (s >= 0 && s < num_slots), D, j0 + o, t, z128);
  }
  for (; o < 64; ++o) {
    zero_sram_row(kv_sram, D, j0 + o, t, z128);
  }
}

void main(tensor k_cache_a, tensor indices_a, tensor lengths_a,
          tensor k_cache_b, tensor indices_b, tensor lengths_b,
          tensor kv_sram, tensor mask_sram,
          int D, int num_slots_a, int k_a, int has_len_a,
          int num_slots_b, int k_b, int has_len_b, int k_pad, int ct) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_end = s_i32_min(end[1], ct);
  const int jb_beg = beg[0];
  const int jb_end = s_i32_min(end[0], k_pad >> 6);

  const uint64 lid = read_lane_id_4b_b();
  const int64 lid_i = (int64)lid;
  const bfloat128 z128 = (bfloat128)0;
  const float neg_inf = -1.0f / 0.0f;
  const int k_ab = k_a + k_b;

  for (int t = beg[1]; t < t_end; ++t) {
    const int lim_a = (has_len_a != 0)
        ? s_i32_min(k_a, s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, lengths_a)))
        : k_a;
    const int lim_b = (has_len_b != 0)
        ? s_i32_min(k_b, s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, lengths_b)))
        : k_b;

    for (int jb = jb_beg; jb < jb_end; ++jb) {
      const int j0 = jb << 6;
      if (j0 + 64 <= k_a) {
        gather_block64_pool(k_cache_a, indices_a, kv_sram, mask_sram,
                            D, num_slots_a, lim_a, j0, j0, t, lid_i, z128, neg_inf);
        continue;
      }
      if (j0 >= k_a && j0 + 64 <= k_ab) {
        gather_block64_pool(k_cache_b, indices_b, kv_sram, mask_sram,
                            D, num_slots_b, lim_b, j0 - k_a, j0, t, lid_i, z128, neg_inf);
        continue;
      }

      float64 mvec = (float64)neg_inf;
      for (int o = 0; o < 64; ++o) {
        const int j = j0 + o;
        int valid = 0;
        int is_b = 0;
        int slot = -1;
        if (j < k_a) {
          if (j < lim_a) {
            slot = s_i32_ld_g(gen_addr((int5){j, t, 0, 0, 0}, indices_a));
            valid = (slot >= 0 && slot < num_slots_a);
          }
        } else if (j < k_ab) {
          const int jb_i = j - k_a;
          if (jb_i < lim_b) {
            slot = s_i32_ld_g(gen_addr((int5){jb_i, t, 0, 0, 0}, indices_b));
            valid = (slot >= 0 && slot < num_slots_b);
            is_b = 1;
          }
        }

        if (valid) {
          mvec = v_f32_sel_eq_u32_b(lid, (unsigned)o, 0.0f, mvec);
          if (is_b == 0) {
            copy_row_full_or_zero(k_cache_a, kv_sram, slot, 1, D, j, t, z128);
          } else {
            copy_row_full_or_zero(k_cache_b, kv_sram, slot, 1, D, j, t, z128);
          }
        } else {
          zero_sram_row(kv_sram, D, j, t, z128);
        }
      }
      v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);
    }
  }
}

#else  // KV_FORMAT == 1 (FP8_143) || KV_FORMAT == 2 (MXFP4)

static inline void dequant_row_or_zero(
    tensor k_cache, tensor k_scale, tensor kv_sram,
    int slot, int valid, int D, int j, int t,
    bfloat128 z128, uint64 dg_shift, uchar256 mxfp4_lut) {
  (void)mxfp4_lut;
  if (!valid) {
    zero_sram_row(kv_sram, D, j, t, z128);
    return;
  }
#if KV_FORMAT == 1
  if (D == 512) {
    const minifloat256 w0 = v_f8_ld_tnsr_b((int5){  0, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
    const minifloat256 w1 = v_f8_ld_tnsr_b((int5){128, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
    const minifloat256 w2 = v_f8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
    const minifloat256 w3 = v_f8_ld_tnsr_b((int5){384, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
    const unsigned int s0 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){ 0, slot, 0, 0, 0}, k_scale));
    const unsigned int s1 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){ 4, slot, 0, 0, 0}, k_scale));
    const unsigned int s2 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){ 8, slot, 0, 0, 0}, k_scale));
    const unsigned int s3 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){12, slot, 0, 0, 0}, k_scale));
    v_bf16_st_tnsr((int5){  0, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(v_convert_f8_to_bf16_b(w0), s0, dg_shift));
    v_bf16_st_tnsr((int5){128, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(v_convert_f8_to_bf16_b(w1), s1, dg_shift));
    v_bf16_st_tnsr((int5){256, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(v_convert_f8_to_bf16_b(w2), s2, dg_shift));
    v_bf16_st_tnsr((int5){384, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(v_convert_f8_to_bf16_b(w3), s3, dg_shift));
    return;
  }
  #pragma clang loop unroll(disable)
  for (int d = 0; d < D; d += 128) {
    const int rem = D - d;
    const bfloat128 v = tpc_kv_dequant_128_2d_fp8(k_cache, k_scale, d, slot, D, rem, dg_shift);
    if (rem >= 128) {
      v_bf16_st_tnsr((int5){d, j, t, 0, 0}, kv_sram, v);
    } else {
      v_bf16_st_tnsr_partial((int5){d, j, t, 0, 0}, kv_sram, v, (char)(rem - 1), 0);
    }
  }
#else
  if (D == 512) {
    const uchar256 r0 = v_u8_ld_tnsr_b((int5){  0, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
    const uchar256 r1 = v_u8_ld_tnsr_b((int5){128, slot, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
    const unsigned int s0 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){ 0, slot, 0, 0, 0}, k_scale));
    const unsigned int s1 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){ 4, slot, 0, 0, 0}, k_scale));
    const unsigned int s2 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){ 8, slot, 0, 0, 0}, k_scale));
    const unsigned int s3 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){12, slot, 0, 0, 0}, k_scale));
    const uchar256 i0 = (r0 & (uchar256)0x0F) | (uchar256)0x80;
    const uchar256 i1 = (r1 & (uchar256)0x0F) | (uchar256)0x80;
    const bfloat256 b0 = convert_minifloat256_to_bfloat256(
        (minifloat256)v_u8_shuffle_b(mxfp4_lut, i0, 0, i0), SW_LINEAR);
    const bfloat256 b1 = convert_minifloat256_to_bfloat256(
        (minifloat256)v_u8_shuffle_b(mxfp4_lut, i1, 0, i1), SW_LINEAR);
    v_bf16_st_tnsr((int5){  0, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(b0.v1, s0, dg_shift));
    v_bf16_st_tnsr((int5){128, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(b0.v2, s1, dg_shift));
    v_bf16_st_tnsr((int5){256, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(b1.v1, s2, dg_shift));
    v_bf16_st_tnsr((int5){384, j, t, 0, 0}, kv_sram, tpc_kv_apply_ue8m0_bf128(b1.v2, s3, dg_shift));
    return;
  }
  #pragma clang loop unroll(disable)
  for (int d = 0; d < D; d += 256) {
    const int rem = D - d;
    const bfloat256 v = tpc_kv_dequant_256_2d_mxfp4(
        k_cache, k_scale, d, slot, D, rem, mxfp4_lut, dg_shift);
    const int rem0 = s_i32_min(rem, 128);
    if (rem0 >= 128) {
      v_bf16_st_tnsr((int5){d, j, t, 0, 0}, kv_sram, v.v1);
    } else {
      v_bf16_st_tnsr_partial((int5){d, j, t, 0, 0}, kv_sram, v.v1, (char)(rem0 - 1), 0);
    }
    if (rem > 128) {
      const int rem1 = s_i32_min(rem - 128, 128);
      if (rem1 >= 128) {
        v_bf16_st_tnsr((int5){d + 128, j, t, 0, 0}, kv_sram, v.v2);
      } else {
        v_bf16_st_tnsr_partial((int5){d + 128, j, t, 0, 0}, kv_sram, v.v2, (char)(rem1 - 1), 0);
      }
    }
  }
#endif
}

static inline void gather_block64_pool_q(
    tensor k_cache, tensor k_scale, tensor indices, tensor kv_sram, tensor mask_sram,
    int D, int num_slots, int lim, int idx_base, int j0, int t,
    int64 lid_i, bfloat128 z128, float neg_inf, uint64 dg_shift, uchar256 mxfp4_lut) {
  const int64 slots_v = v_i32_ld_tnsr_b((int5){idx_base, t, 0, 0, 0}, indices);
  const int64 idx_v = lid_i + idx_base;
  float64 mvec = v_f32_sel_less_i32_b(idx_v, lim, 0.0f, neg_inf);
  mvec = v_f32_sel_geq_i32_b(slots_v, 0, mvec, neg_inf);
  mvec = v_f32_sel_less_i32_b(slots_v, num_slots, mvec, neg_inf);
  v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);

  const int n_lim = s_i32_min(64, s_i32_max(0, lim - idx_base));
  if (idx_base + 64 < lim) {
    prefetch(gen_addr((int5){idx_base + 64, t, 0, 0, 0}, indices));
  }
  int o = 0;

  // Software-pipelined 2-row Ping-Pong D == 512 hot path:
  // Issues next row's HBM data + vector scale loads BEFORE decoding current row -> 0 scalar HBM
  // stalls, 0 VPU NOPs (4-way interleaved UE8M0 scale apply), 100% HBM read latency hidden!
  if (D == 512) {
    const uchar256 sh0 = tpc_kv_make_scale_shuf16(0u);
    const uchar256 sh1 = tpc_kv_make_scale_shuf16(1u);
    const uchar256 sh2 = tpc_kv_make_scale_shuf16(2u);
    const uchar256 sh3 = tpc_kv_make_scale_shuf16(3u);

    #pragma clang loop unroll(disable)
    for (; o + 4 <= n_lim; o += 4) {
      const int s0 = s_i32_ld_g(gen_addr((int5){idx_base + o + 0, t, 0, 0, 0}, indices));
      const int s1 = s_i32_ld_g(gen_addr((int5){idx_base + o + 1, t, 0, 0, 0}, indices));
      const int s2 = s_i32_ld_g(gen_addr((int5){idx_base + o + 2, t, 0, 0, 0}, indices));
      const int s3 = s_i32_ld_g(gen_addr((int5){idx_base + o + 3, t, 0, 0, 0}, indices));
      const int v0_ok = (s0 >= 0 && s0 < num_slots);
      const int v1_ok = (s1 >= 0 && s1 < num_slots);
      const int v2_ok = (s2 >= 0 && s2 < num_slots);
      const int v3_ok = (s3 >= 0 && s3 < num_slots);
      if (v0_ok & v1_ok & v2_ok & v3_ok) {
#if KV_FORMAT == 1
        // Row 0 + Row 1 loads issued concurrently (10 outstanding HBM requests)
        const minifloat256 a0 = v_f8_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 a1 = v_f8_ld_tnsr_b((int5){128, s0, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 a2 = v_f8_ld_tnsr_b((int5){256, s0, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 a3 = v_f8_ld_tnsr_b((int5){384, s0, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 sa = v_u8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, k_scale);

        const minifloat256 b0 = v_f8_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 b1 = v_f8_ld_tnsr_b((int5){128, s1, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 b2 = v_f8_ld_tnsr_b((int5){256, s1, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 b3 = v_f8_ld_tnsr_b((int5){384, s1, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 sb = v_u8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, k_scale);

        // Decode & store Row 0 while Row 1 returns from HBM
        bfloat128 oa0, oa1, oa2, oa3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sa, sh0, sh1, sh2, sh3,
                                    v_convert_f8_to_bf16_b(a0), v_convert_f8_to_bf16_b(a1),
                                    v_convert_f8_to_bf16_b(a2), v_convert_f8_to_bf16_b(a3),
                                    oa0, oa1, oa2, oa3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 0, t, 0, 0}, kv_sram, oa0);
        v_bf16_st_tnsr((int5){128, j0 + o + 0, t, 0, 0}, kv_sram, oa1);
        v_bf16_st_tnsr((int5){256, j0 + o + 0, t, 0, 0}, kv_sram, oa2);
        v_bf16_st_tnsr((int5){384, j0 + o + 0, t, 0, 0}, kv_sram, oa3);

        // Prefetch Row 2 BEFORE decoding Row 1
        const minifloat256 c0 = v_f8_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 c1 = v_f8_ld_tnsr_b((int5){128, s2, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 c2 = v_f8_ld_tnsr_b((int5){256, s2, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 c3 = v_f8_ld_tnsr_b((int5){384, s2, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 sc = v_u8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, k_scale);

        bfloat128 ob0, ob1, ob2, ob3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sb, sh0, sh1, sh2, sh3,
                                    v_convert_f8_to_bf16_b(b0), v_convert_f8_to_bf16_b(b1),
                                    v_convert_f8_to_bf16_b(b2), v_convert_f8_to_bf16_b(b3),
                                    ob0, ob1, ob2, ob3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 1, t, 0, 0}, kv_sram, ob0);
        v_bf16_st_tnsr((int5){128, j0 + o + 1, t, 0, 0}, kv_sram, ob1);
        v_bf16_st_tnsr((int5){256, j0 + o + 1, t, 0, 0}, kv_sram, ob2);
        v_bf16_st_tnsr((int5){384, j0 + o + 1, t, 0, 0}, kv_sram, ob3);

        // Prefetch Row 3 BEFORE decoding Row 2
        const minifloat256 d0 = v_f8_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 d1 = v_f8_ld_tnsr_b((int5){128, s3, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 d2 = v_f8_ld_tnsr_b((int5){256, s3, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 d3 = v_f8_ld_tnsr_b((int5){384, s3, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const uchar256 sd = v_u8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, k_scale);

        bfloat128 oc0, oc1, oc2, oc3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sc, sh0, sh1, sh2, sh3,
                                    v_convert_f8_to_bf16_b(c0), v_convert_f8_to_bf16_b(c1),
                                    v_convert_f8_to_bf16_b(c2), v_convert_f8_to_bf16_b(c3),
                                    oc0, oc1, oc2, oc3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 2, t, 0, 0}, kv_sram, oc0);
        v_bf16_st_tnsr((int5){128, j0 + o + 2, t, 0, 0}, kv_sram, oc1);
        v_bf16_st_tnsr((int5){256, j0 + o + 2, t, 0, 0}, kv_sram, oc2);
        v_bf16_st_tnsr((int5){384, j0 + o + 2, t, 0, 0}, kv_sram, oc3);

        bfloat128 od0, od1, od2, od3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sd, sh0, sh1, sh2, sh3,
                                    v_convert_f8_to_bf16_b(d0), v_convert_f8_to_bf16_b(d1),
                                    v_convert_f8_to_bf16_b(d2), v_convert_f8_to_bf16_b(d3),
                                    od0, od1, od2, od3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 3, t, 0, 0}, kv_sram, od0);
        v_bf16_st_tnsr((int5){128, j0 + o + 3, t, 0, 0}, kv_sram, od1);
        v_bf16_st_tnsr((int5){256, j0 + o + 3, t, 0, 0}, kv_sram, od2);
        v_bf16_st_tnsr((int5){384, j0 + o + 3, t, 0, 0}, kv_sram, od3);
#else  // KV_FORMAT == 2 (MXFP4: 2x 128B UNPCK_4_TO_8 + 16B scale = 1+1 CL/row!)
        const uchar256 ra0 = v_u8_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 ra1 = v_u8_ld_tnsr_b((int5){128, s0, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 sa  = v_u8_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_scale);
        const uchar256 rb0 = v_u8_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 rb1 = v_u8_ld_tnsr_b((int5){128, s1, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 sb  = v_u8_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_scale);

        const uchar256 ia0 = (ra0 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 ia1 = (ra1 & (uchar256)0x0F) | (uchar256)0x80;
        const bfloat256 ba0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, ia0, 0, ia0), SW_LINEAR);
        const bfloat256 ba1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, ia1, 0, ia1), SW_LINEAR);
        bfloat128 oa0, oa1, oa2, oa3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sa, sh0, sh1, sh2, sh3, ba0.v1, ba0.v2, ba1.v1, ba1.v2, oa0, oa1, oa2, oa3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 0, t, 0, 0}, kv_sram, oa0);
        v_bf16_st_tnsr((int5){128, j0 + o + 0, t, 0, 0}, kv_sram, oa1);
        v_bf16_st_tnsr((int5){256, j0 + o + 0, t, 0, 0}, kv_sram, oa2);
        v_bf16_st_tnsr((int5){384, j0 + o + 0, t, 0, 0}, kv_sram, oa3);

        const uchar256 rc0 = v_u8_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 rc1 = v_u8_ld_tnsr_b((int5){128, s2, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 sc  = v_u8_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_scale);

        const uchar256 ib0 = (rb0 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 ib1 = (rb1 & (uchar256)0x0F) | (uchar256)0x80;
        const bfloat256 bb0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, ib0, 0, ib0), SW_LINEAR);
        const bfloat256 bb1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, ib1, 0, ib1), SW_LINEAR);
        bfloat128 ob0, ob1, ob2, ob3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sb, sh0, sh1, sh2, sh3, bb0.v1, bb0.v2, bb1.v1, bb1.v2, ob0, ob1, ob2, ob3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 1, t, 0, 0}, kv_sram, ob0);
        v_bf16_st_tnsr((int5){128, j0 + o + 1, t, 0, 0}, kv_sram, ob1);
        v_bf16_st_tnsr((int5){256, j0 + o + 1, t, 0, 0}, kv_sram, ob2);
        v_bf16_st_tnsr((int5){384, j0 + o + 1, t, 0, 0}, kv_sram, ob3);

        const uchar256 rd0 = v_u8_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 rd1 = v_u8_ld_tnsr_b((int5){128, s3, 0, 0, 0}, k_cache, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 sd  = v_u8_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_scale);

        const uchar256 ic0 = (rc0 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 ic1 = (rc1 & (uchar256)0x0F) | (uchar256)0x80;
        const bfloat256 bc0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, ic0, 0, ic0), SW_LINEAR);
        const bfloat256 bc1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, ic1, 0, ic1), SW_LINEAR);
        bfloat128 oc0, oc1, oc2, oc3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sc, sh0, sh1, sh2, sh3, bc0.v1, bc0.v2, bc1.v1, bc1.v2, oc0, oc1, oc2, oc3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 2, t, 0, 0}, kv_sram, oc0);
        v_bf16_st_tnsr((int5){128, j0 + o + 2, t, 0, 0}, kv_sram, oc1);
        v_bf16_st_tnsr((int5){256, j0 + o + 2, t, 0, 0}, kv_sram, oc2);
        v_bf16_st_tnsr((int5){384, j0 + o + 2, t, 0, 0}, kv_sram, oc3);

        const uchar256 id0 = (rd0 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 id1 = (rd1 & (uchar256)0x0F) | (uchar256)0x80;
        const bfloat256 bd0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, id0, 0, id0), SW_LINEAR);
        const bfloat256 bd1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, id1, 0, id1), SW_LINEAR);
        bfloat128 od0, od1, od2, od3;
        TPC_KV_APPLY_UE8M0_QUAD_512(sd, sh0, sh1, sh2, sh3, bd0.v1, bd0.v2, bd1.v1, bd1.v2, od0, od1, od2, od3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 3, t, 0, 0}, kv_sram, od0);
        v_bf16_st_tnsr((int5){128, j0 + o + 3, t, 0, 0}, kv_sram, od1);
        v_bf16_st_tnsr((int5){256, j0 + o + 3, t, 0, 0}, kv_sram, od2);
        v_bf16_st_tnsr((int5){384, j0 + o + 3, t, 0, 0}, kv_sram, od3);
#endif
      } else {
        dequant_row_or_zero(k_cache, k_scale, kv_sram, s0, v0_ok, 512, j0 + o + 0, t, z128, dg_shift, mxfp4_lut);
        dequant_row_or_zero(k_cache, k_scale, kv_sram, s1, v1_ok, 512, j0 + o + 1, t, z128, dg_shift, mxfp4_lut);
        dequant_row_or_zero(k_cache, k_scale, kv_sram, s2, v2_ok, 512, j0 + o + 2, t, z128, dg_shift, mxfp4_lut);
        dequant_row_or_zero(k_cache, k_scale, kv_sram, s3, v3_ok, 512, j0 + o + 3, t, z128, dg_shift, mxfp4_lut);
      }
    }
    for (; o < n_lim; ++o) {
      const int s = s_i32_ld_g(gen_addr((int5){idx_base + o, t, 0, 0, 0}, indices));
      dequant_row_or_zero(k_cache, k_scale, kv_sram, s, (s >= 0 && s < num_slots),
                          512, j0 + o, t, z128, dg_shift, mxfp4_lut);
    }
    #pragma clang loop unroll(disable)
    for (; o < 64; ++o) {
      v_bf16_st_tnsr((int5){  0, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){128, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){256, j0 + o, t, 0, 0}, kv_sram, z128);
      v_bf16_st_tnsr((int5){384, j0 + o, t, 0, 0}, kv_sram, z128);
    }
    return;
  }

  #pragma clang loop unroll(disable)
  for (; o < n_lim; ++o) {
    const int s = s_i32_ld_g(gen_addr((int5){idx_base + o, t, 0, 0, 0}, indices));
    dequant_row_or_zero(k_cache, k_scale, kv_sram, s, (s >= 0 && s < num_slots),
                        D, j0 + o, t, z128, dg_shift, mxfp4_lut);
  }
  #pragma clang loop unroll(disable)
  for (; o < 64; ++o) {
    zero_sram_row(kv_sram, D, j0 + o, t, z128);
  }
}

void main(tensor k_cache_a, tensor k_scale_a, tensor indices_a, tensor lengths_a,
          tensor k_cache_b, tensor k_scale_b, tensor indices_b, tensor lengths_b,
          tensor kv_sram, tensor mask_sram,
          int D, int num_slots_a, int k_a, int has_len_a,
          int num_slots_b, int k_b, int has_len_b, int k_pad, int ct) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_end = s_i32_min(end[1], ct);
  const int jb_beg = beg[0];
  const int jb_end = s_i32_min(end[0], k_pad >> 6);

  const uint64 lid = read_lane_id_4b_b();
  const int64 lid_i = (int64)lid;
  const bfloat128 z128 = (bfloat128)0;
  const float neg_inf = -1.0f / 0.0f;
  const int k_ab = k_a + k_b;
  const uint64 dg_shift = tpc_kv_dg_shift();
#if KV_FORMAT == 2
  const uchar256 mxfp4_lut = tpc_kv_make_mxfp4_lut();
#else
  const uchar256 mxfp4_lut = (uchar256)0;
#endif

  for (int t = beg[1]; t < t_end; ++t) {
    const int lim_a = (has_len_a != 0)
        ? s_i32_min(k_a, s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, lengths_a)))
        : k_a;
    const int lim_b = (has_len_b != 0)
        ? s_i32_min(k_b, s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, lengths_b)))
        : k_b;

    for (int jb = jb_beg; jb < jb_end; ++jb) {
      const int j0 = jb << 6;
      if (j0 + 64 <= k_a) {
        gather_block64_pool_q(k_cache_a, k_scale_a, indices_a, kv_sram, mask_sram,
                              D, num_slots_a, lim_a, j0, j0, t, lid_i, z128, neg_inf,
                              dg_shift, mxfp4_lut);
        continue;
      }
      if (j0 >= k_a && j0 + 64 <= k_ab) {
        gather_block64_pool_q(k_cache_b, k_scale_b, indices_b, kv_sram, mask_sram,
                              D, num_slots_b, lim_b, j0 - k_a, j0, t, lid_i, z128, neg_inf,
                              dg_shift, mxfp4_lut);
        continue;
      }

      float64 mvec = (float64)neg_inf;
      for (int o = 0; o < 64; ++o) {
        const int j = j0 + o;
        int valid = 0;
        int is_b = 0;
        int slot = -1;
        if (j < k_a) {
          if (j < lim_a) {
            slot = s_i32_ld_g(gen_addr((int5){j, t, 0, 0, 0}, indices_a));
            valid = (slot >= 0 && slot < num_slots_a);
          }
        } else if (j < k_ab) {
          const int jb_i = j - k_a;
          if (jb_i < lim_b) {
            slot = s_i32_ld_g(gen_addr((int5){jb_i, t, 0, 0, 0}, indices_b));
            valid = (slot >= 0 && slot < num_slots_b);
            is_b = 1;
          }
        }

        if (valid) {
          mvec = v_f32_sel_eq_u32_b(lid, (unsigned)o, 0.0f, mvec);
          if (is_b == 0) {
            dequant_row_or_zero(k_cache_a, k_scale_a, kv_sram, slot, 1, D, j, t,
                                z128, dg_shift, mxfp4_lut);
          } else {
            dequant_row_or_zero(k_cache_b, k_scale_b, kv_sram, slot, 1, D, j, t,
                                z128, dg_shift, mxfp4_lut);
          }
        } else {
          zero_sram_row(kv_sram, D, j, t, z128);
        }
      }
      v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);
    }
  }
}

#endif
