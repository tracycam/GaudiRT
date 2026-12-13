// SPDX-License-Identifier: Apache-2.0
// One cache line per work item. In the wide case adjacent lanes produce
// little-endian halves of the same element, with no intermediate tensor.
void main(tensor out, unsigned start, unsigned step, unsigned start_hi, unsigned step_hi) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 lanes = read_lane_id_4b_b();
  for (int block = beg[0]; block < end[0]; ++block) {
    const int word = block << 6;
    const uint64 i = (lanes + (unsigned)word) >> WIDE;
    const uint64 lo = i * step + start;
#if WIDE
    // High half of i * step via 16-bit limbs. Carry out of each partial
    // sum is bounded, even for negative strides encoded modulo 2^64.
    const uint64 a = i & 65535u, b = i >> 16u;
    const unsigned c = step & 65535u, d = step >> 16u;
    const uint64 t = b * c + ((a * c) >> 16u);
    const uint64 u = a * d + (t & 65535u);
    const uint64 hi = start_hi + i * step_hi + b * d + (t >> 16u) + (u >> 16u)
        + v_u32_sel_less_u32_b(lo, start, 1u, (uint64)0u);
    const uint64 value = v_u32_sel_eq_u32_b(lanes & 1u, 0u, lo, hi);
#else
    const uint64 value = lo;
#endif
    v_i32_st_tnsr((int5){word, 0, 0, 0, 0}, out, (int64)value);
  }
}
