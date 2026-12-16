// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD single-launch axis block gather for Gaudi2 TPC.
// Copies src[o, indices[o, k], :] -> dst[o, k, :] for all outer slices o in [0, outer)
// and all k in [0, out_dim). Supports arbitrary inner_bytes (including 8B for exact 2D int64
// gather and 32B/64B/... for broadcast block gathers with zero transposes or temp buffers).
// Tensors:
//   src     : 3D {inner_bytes, src_dim, outer} UINT8
//   indices : 2D {out_dim, outer} INT32 (idx_is_i64 == 0) or 3D {2, out_dim, outer} INT32 (idx_is_i64 == 1)
//   dst     : 3D {inner_bytes, out_dim, outer} UINT8
// Index space: {outer, 1, 1, 1, 1} (partitioned by gcd-aligned 256B outer slabs).

void main(tensor src, tensor indices, tensor dst, tensor oob_flag,
          int outer, int src_dim, int out_dim, int inner_bytes,
          int idx_is_i64, int check_oob) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int o_end = s_i32_min(end[0], outer);
  const uchar256 z256 = (uchar256)0;
  int any_oob = 0;

  for (int o = beg[0]; o < o_end; ++o) {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < out_dim; ++k) {
      int s_idx = 0;
      int valid = 1;
      if (idx_is_i64 != 0) {
        s_idx = s_i32_ld_g(gen_addr((int5){0, k, o, 0, 0}, indices));
        const int hi = s_i32_ld_g(gen_addr((int5){1, k, o, 0, 0}, indices));
        if (hi != 0) valid = 0;
      } else {
        s_idx = s_i32_ld_g(gen_addr((int5){k, o, 0, 0, 0}, indices));
      }
      if (s_idx < 0 || s_idx >= src_dim) valid = 0;
      if (valid == 0) any_oob = 1;

      if (inner_bytes <= 256) {
        const uchar256 v = (valid != 0)
            ? v_u8_ld_tnsr_b((int5){0, s_idx, o, 0, 0}, src)
            : z256;
        v_u8_st_tnsr((int5){0, k, o, 0, 0}, dst, v);
      } else {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < inner_bytes; c += 256) {
          const uchar256 v = (valid != 0)
              ? v_u8_ld_tnsr_b((int5){c, s_idx, o, 0, 0}, src)
              : z256;
          v_u8_st_tnsr((int5){c, k, o, 0, 0}, dst, v);
        }
      }
    }
  }
  if (check_oob != 0 && any_oob != 0) {
    const int slot = (int)((unsigned int)beg[0] & 31u);
    s_i32_st_g(gen_addr((int5){0, slot, 0, 0, 0}, oob_flag), 1);
  }
}
