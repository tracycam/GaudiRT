// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Dual-Source Sparse Indexed KV Gather into 48 MiB SRAM (256B CL safe):
//   k_cache_a : {D, num_slots_a} BF16
//   indices_a : {k_a, ct} INT32        (slots into k_cache_a; <0 or >=num_slots_a masked)
//   lengths_a : {ct} INT32             (optional; masked when j >= lengths_a[t])
//   k_cache_b : {D, num_slots_b} BF16  (optional when k_b == 0)
//   indices_b : {k_b, ct} INT32        (optional when k_b == 0)
//   lengths_b : {ct} INT32             (optional)
//   kv_sram   : {D, k_pad, ct} BF16    (k_pad = align_up(k_a + k_b, 128), zero-filled on invalid)
//   mask_sram : {k_pad, ct} FP32       (0.0f valid, -inf invalid/padding)
//
// 2D index space {k_pad / 64, ct}: each work unit owns an exact 64-slot block (256B of
// mask_sram and 64*D*2 bytes of kv_sram -> zero cross-core cache-line sharing even at ct == 1!).
// Uses vectorized mask computation + 4-row prefetched HBM loads to hide index & KV HBM latency.

static inline void copy_row_full_or_zero(tensor k_cache, tensor kv_sram,
                                         int slot, int valid, int D, int j, int t, bfloat128 z128) {
  if (valid) {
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
  } else {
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
}

// Fast 64-slot block gather for a single source pool (vectorized mask + 2-row overlapped D=512 loads).
static inline void gather_block64_pool(tensor k_cache, tensor indices, tensor kv_sram, tensor mask_sram,
                                       int D, int num_slots, int lim, int idx_base, int j0, int t,
                                       int64 lid_i, bfloat128 z128, float neg_inf) {
  // Vectorized 64-lane mask computation (1 vector load + 3 vector compares instead of 64 serial sels!).
  const int64 slots_v = v_i32_ld_tnsr_b((int5){idx_base, t, 0, 0, 0}, indices);
  const int64 idx_v = lid_i + idx_base;
  float64 mvec = v_f32_sel_less_i32_b(idx_v, lim, 0.0f, neg_inf);
  mvec = v_f32_sel_geq_i32_b(slots_v, 0, mvec, neg_inf);
  mvec = v_f32_sel_less_i32_b(slots_v, num_slots, mvec, neg_inf);
  v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);

  const int n_lim = s_i32_min(64, s_i32_max(0, lim - idx_base));
  int o = 0;

  if (D == 512) {
    // 4-slot scalar prefetch + 2-row overlapped vector HBM loads (8 outstanding 256B loads in flight!).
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
        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){  0, s0, 0, 0, 0}, k_cache);
        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, s0, 0, 0, 0}, k_cache);
        const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){256, s0, 0, 0, 0}, k_cache);
        const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){384, s0, 0, 0, 0}, k_cache);
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){  0, s1, 0, 0, 0}, k_cache);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, s1, 0, 0, 0}, k_cache);
        const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, s1, 0, 0, 0}, k_cache);
        const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, s1, 0, 0, 0}, k_cache);
        v_bf16_st_tnsr((int5){  0, j0 + o + 0, t, 0, 0}, kv_sram, a0);
        v_bf16_st_tnsr((int5){128, j0 + o + 0, t, 0, 0}, kv_sram, a1);
        v_bf16_st_tnsr((int5){256, j0 + o + 0, t, 0, 0}, kv_sram, a2);
        v_bf16_st_tnsr((int5){384, j0 + o + 0, t, 0, 0}, kv_sram, a3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 1, t, 0, 0}, kv_sram, b0);
        v_bf16_st_tnsr((int5){128, j0 + o + 1, t, 0, 0}, kv_sram, b1);
        v_bf16_st_tnsr((int5){256, j0 + o + 1, t, 0, 0}, kv_sram, b2);
        v_bf16_st_tnsr((int5){384, j0 + o + 1, t, 0, 0}, kv_sram, b3);

        const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){  0, s2, 0, 0, 0}, k_cache);
        const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, s2, 0, 0, 0}, k_cache);
        const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){256, s2, 0, 0, 0}, k_cache);
        const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){384, s2, 0, 0, 0}, k_cache);
        const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){  0, s3, 0, 0, 0}, k_cache);
        const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, s3, 0, 0, 0}, k_cache);
        const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){256, s3, 0, 0, 0}, k_cache);
        const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){384, s3, 0, 0, 0}, k_cache);
        v_bf16_st_tnsr((int5){  0, j0 + o + 2, t, 0, 0}, kv_sram, c0);
        v_bf16_st_tnsr((int5){128, j0 + o + 2, t, 0, 0}, kv_sram, c1);
        v_bf16_st_tnsr((int5){256, j0 + o + 2, t, 0, 0}, kv_sram, c2);
        v_bf16_st_tnsr((int5){384, j0 + o + 2, t, 0, 0}, kv_sram, c3);
        v_bf16_st_tnsr((int5){  0, j0 + o + 3, t, 0, 0}, kv_sram, d0);
        v_bf16_st_tnsr((int5){128, j0 + o + 3, t, 0, 0}, kv_sram, d1);
        v_bf16_st_tnsr((int5){256, j0 + o + 3, t, 0, 0}, kv_sram, d2);
        v_bf16_st_tnsr((int5){384, j0 + o + 3, t, 0, 0}, kv_sram, d3);
      } else {
        copy_row_full_or_zero(k_cache, kv_sram, s0, v0_ok, 512, j0 + o + 0, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s1, v1_ok, 512, j0 + o + 1, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s2, v2_ok, 512, j0 + o + 2, t, z128);
        copy_row_full_or_zero(k_cache, kv_sram, s3, v3_ok, 512, j0 + o + 3, t, z128);
      }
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

  for (; o < n_lim; ++o) {
    const int s = s_i32_ld_g(gen_addr((int5){idx_base + o, t, 0, 0, 0}, indices));
    copy_row_full_or_zero(k_cache, kv_sram, s, (s >= 0 && s < num_slots), D, j0 + o, t, z128);
  }
  for (; o < 64; ++o) {
    copy_row_full_or_zero(k_cache, kv_sram, -1, 0, D, j0 + o, t, z128);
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

      // Fast pure-pool-A block (covers all 64-aligned k_a blocks, e.g. 128 or 512!).
      if (j0 + 64 <= k_a) {
        gather_block64_pool(k_cache_a, indices_a, kv_sram, mask_sram,
                            D, num_slots_a, lim_a, j0, j0, t, lid_i, z128, neg_inf);
        continue;
      }
      // Fast pure-pool-B block (covers all 64-aligned k_b blocks when k_a % 64 == 0!).
      if (j0 >= k_a && j0 + 64 <= k_ab) {
        gather_block64_pool(k_cache_b, indices_b, kv_sram, mask_sram,
                            D, num_slots_b, lim_b, j0 - k_a, j0, t, lid_i, z128, neg_inf);
        continue;
      }

      // General mixed / padding block fallback.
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
          copy_row_full_or_zero(k_cache_a, kv_sram, -1, 0, D, j, t, z128);
        }
      }
      v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);
    }
  }
}
