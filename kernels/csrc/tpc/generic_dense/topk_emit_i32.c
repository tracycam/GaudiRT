// SPDX-License-Identifier: Apache-2.0
// Scalar work is restricted to compact bitmaps, never the score table.
void main(tensor gt, tensor eq, tensor out, int k, int offset) {
  const int words = get_dim_size(gt, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int row = begin[0]; row < end[0]; ++row) {
    int greater = 0;
    for (int w = 0; w < words; ++w)
      greater += s_u32_popcnt((unsigned)s_i32_ld_g(gen_addr((int5){w,row,0,0,0}, gt)), SW_COUNT_ONES);
    int ties = k - greater, written = 0;
    for (int w = 0; w < words && written < k; ++w) {
      unsigned a = (unsigned)s_i32_ld_g(gen_addr((int5){w,row,0,0,0}, gt));
      unsigned b = (unsigned)s_i32_ld_g(gen_addr((int5){w,row,0,0,0}, eq));
      while ((a || (b && ties > 0)) && written < k) {
        unsigned bit_a = a ? s_u32_find_first(a, SW_FIND_ONE | SW_LSB) : 32;
        unsigned bit_b = b && ties > 0 ? s_u32_find_first(b, SW_FIND_ONE | SW_LSB) : 32;
        unsigned bit;
        if (bit_b < bit_a) { bit = bit_b; --ties; b &= b - 1; }
        else { bit = bit_a; a &= a - 1; }
        s_i32_st_g(gen_addr((int5){written++,row,0,0,0}, out), w * 32 + bit + offset);
      }
    }
    while (written < k) s_i32_st_g(gen_addr((int5){written++,row,0,0,0}, out), -1);
  }
}
