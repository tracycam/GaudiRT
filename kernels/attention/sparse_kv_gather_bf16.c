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
            int d = 0;
            #pragma clang loop unroll(disable)
            for (; d + 512 <= D; d += 512) {
              const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){d,       slot, 0, 0, 0}, k_cache_a);
              const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){d + 128, slot, 0, 0, 0}, k_cache_a);
              const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){d + 256, slot, 0, 0, 0}, k_cache_a);
              const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){d + 384, slot, 0, 0, 0}, k_cache_a);
              v_bf16_st_tnsr((int5){d,       j, t, 0, 0}, kv_sram, v0);
              v_bf16_st_tnsr((int5){d + 128, j, t, 0, 0}, kv_sram, v1);
              v_bf16_st_tnsr((int5){d + 256, j, t, 0, 0}, kv_sram, v2);
              v_bf16_st_tnsr((int5){d + 384, j, t, 0, 0}, kv_sram, v3);
            }
            for (; d < D; d += 128) {
              const int rem = D - d;
              if (rem >= 128) {
                const bfloat128 v = v_bf16_ld_tnsr_b((int5){d, slot, 0, 0, 0}, k_cache_a);
                v_bf16_st_tnsr((int5){d, j, t, 0, 0}, kv_sram, v);
              } else {
                const char cnt = (char)(rem - 1);
                const bfloat128 v = v_bf16_ld_tnsr_partial_b((int5){d, slot, 0, 0, 0}, k_cache_a, cnt, 0);
                v_bf16_st_tnsr_partial((int5){d, j, t, 0, 0}, kv_sram, v, cnt, 0);
              }
            }
          } else {
            int d = 0;
            #pragma clang loop unroll(disable)
            for (; d + 512 <= D; d += 512) {
              const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){d,       slot, 0, 0, 0}, k_cache_b);
              const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){d + 128, slot, 0, 0, 0}, k_cache_b);
              const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){d + 256, slot, 0, 0, 0}, k_cache_b);
              const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){d + 384, slot, 0, 0, 0}, k_cache_b);
              v_bf16_st_tnsr((int5){d,       j, t, 0, 0}, kv_sram, v0);
              v_bf16_st_tnsr((int5){d + 128, j, t, 0, 0}, kv_sram, v1);
              v_bf16_st_tnsr((int5){d + 256, j, t, 0, 0}, kv_sram, v2);
              v_bf16_st_tnsr((int5){d + 384, j, t, 0, 0}, kv_sram, v3);
            }
            for (; d < D; d += 128) {
              const int rem = D - d;
              if (rem >= 128) {
                const bfloat128 v = v_bf16_ld_tnsr_b((int5){d, slot, 0, 0, 0}, k_cache_b);
                v_bf16_st_tnsr((int5){d, j, t, 0, 0}, kv_sram, v);
              } else {
                const char cnt = (char)(rem - 1);
                const bfloat128 v = v_bf16_ld_tnsr_partial_b((int5){d, slot, 0, 0, 0}, k_cache_b, cnt, 0);
                v_bf16_st_tnsr_partial((int5){d, j, t, 0, 0}, kv_sram, v, cnt, 0);
              }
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
      v_f32_st_tnsr((int5){j0, t, 0, 0, 0}, mask_sram, mvec);
    }
  }
}
