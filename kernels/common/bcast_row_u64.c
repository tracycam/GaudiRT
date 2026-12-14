// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD 64-bit row-vector broadcast:
//   src : 1D {2 * R} INT32 (R little-endian u64/i64 values)
//   dst : 2D {2 * C, R} INT32 (when packed == 0) or 1D {2 * R * C} INT32 (when packed != 0)
// Repeats each 64-bit element src[r] C times into row r of dst with zero temp buffers.
// When packed != 0 (C in {2, 4, 8, 16}), packs P = 32 / C rows into each full 256B vector store.

void main(tensor src, tensor dst, int R, int C, int packed, int shift_2c) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  const uint64 odd = lanes & 1u;

  if (packed != 0) {
    // Packed 256B-coalesced path: each chunk produces P = 64 >> shift_2c rows (1 full 256B store).
    const int P = 64 >> shift_2c;
    const int num_chunks = (R + P - 1) / P;
    const int c_end = s_i32_min(end[0], num_chunks);
    const uint64 grp = lanes >> (unsigned int)shift_2c;

    for (int ch = beg[0]; ch < c_end; ++ch) {
      const int r0 = ch * P;
      const int lim = s_i32_min(P, R - r0);
      uint64 out_v = (uint64)0u;
      #pragma clang loop unroll(disable)
      for (int p = 0; p < lim; ++p) {
        const int w = (r0 + p) << 1;
        const uint64 vlo = (uint64)(unsigned int)s_i32_ld_g(gen_addr((int5){w, 0, 0, 0, 0}, src));
        const uint64 vhi = (uint64)(unsigned int)s_i32_ld_g(gen_addr((int5){w + 1, 0, 0, 0, 0}, src));
        const uint64 pair = v_u32_sel_eq_u32_b(odd, 0u, vlo, vhi);
        out_v = v_u32_sel_eq_u32_b(grp, (unsigned int)p, pair, out_v);
      }
      v_u32_st_tnsr((int5){ch << 6, 0, 0, 0, 0}, dst, out_v);
    }
    return;
  }

  // General 2D path: each row r writes 2*C int32 words in 256B (64-word) vector stores.
  const int r_end = s_i32_min(end[0], R);
  const int row_words = C << 1;
  for (int r = beg[0]; r < r_end; ++r) {
    const int w = r << 1;
    const uint64 vlo = (uint64)(unsigned int)s_i32_ld_g(gen_addr((int5){w, 0, 0, 0, 0}, src));
    const uint64 vhi = (uint64)(unsigned int)s_i32_ld_g(gen_addr((int5){w + 1, 0, 0, 0, 0}, src));
    const uint64 pair = v_u32_sel_eq_u32_b(odd, 0u, vlo, vhi);
    #pragma clang loop unroll(disable)
    for (int c = 0; c < row_words; c += 64) {
      v_u32_st_tnsr((int5){c, r, 0, 0, 0}, dst, pair);
    }
  }
}
