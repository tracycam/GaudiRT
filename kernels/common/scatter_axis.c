// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD single-launch axis scatter (index_copy along any dim).
// Copies src[o, i, :] -> dst[o, indices[i], :] for all outer slices o in [0, outer)
// and all i in [0, idx_len).
// Tensors:
//   src     : 3D {inner_bytes, idx_len, outer} UINT8
//   indices : 1D {idx_len} INT32 (idx_is_i64 == 0) or 2D {2, idx_len} INT32 (idx_is_i64 == 1)
//   dst     : 3D {inner_bytes, dim_size, outer} UINT8
// Index space: {outer, 1, 1, 1, 1} (partitioned by gcd-aligned 256B outer slabs).

void main(tensor src, tensor indices, tensor dst, tensor oob_flag,
          int outer, int idx_len, int dim_size, int inner_bytes,
          int idx_is_i64, int check_oob) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int o_end = s_i32_min(end[0], outer);
  int any_oob = 0;

  for (int o = beg[0]; o < o_end; ++o) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < idx_len; ++i) {
      int d_idx = 0;
      if (idx_is_i64 != 0) {
        d_idx = s_i32_ld_g(gen_addr((int5){0, i, 0, 0, 0}, indices));
        const int hi = s_i32_ld_g(gen_addr((int5){1, i, 0, 0, 0}, indices));
        if (hi != 0) {
          any_oob = 1;
          continue;
        }
      } else {
        d_idx = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, indices));
      }
      if (d_idx < 0 || d_idx >= dim_size) {
        any_oob = 1;
        continue;
      }

      #pragma clang loop unroll(disable)
      for (int c = 0; c < inner_bytes; c += 256) {
        const uchar256 v = v_u8_ld_tnsr_b((int5){c, i, o, 0, 0}, src);
        v_u8_st_tnsr((int5){c, d_idx, o, 0, 0}, dst, v);
      }
    }
  }
  if (check_oob != 0 && any_oob != 0) {
    const int slot = (int)((unsigned int)beg[0] & 31u);
    s_i32_st_g(gen_addr((int5){0, slot, 0, 0, 0}, oob_flag), 1);
  }
}
