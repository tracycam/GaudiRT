// SPDX-License-Identifier: Apache-2.0
// Per-token selection scalars and the key-window gather of a multi-slot cache.
// limits[t] = (positions[t] + 1) / ratio, the row's own reach in compressed
// rows; base[t] = seq_slot[t] * capacity, the first cache row of the row's
// slot; rows[j, t] = base[t] + j, the `bucket` cache rows the row scores
// against. Slot s owns rows [s*capacity, (s+1)*capacity), so every gathered row
// of a token lies inside that token's own slot (the part requires bucket <=
// capacity). A padding row (seq_slot < 0) gets limits 0 and base 0: its
// selection comes out empty (-1) and its gather reads row 0, which nothing
// consumes.
//
// One index-space unit covers 64 columns of one token, i.e. one 256-byte line of
// the gather tensor, so no two cores write the same line; base and limits are
// written only by the unit that owns column 0.
void main(tensor positions, tensor seq_slot, tensor limits, tensor base, tensor rows,
          int ratio, int capacity, int bucket) {
  const int tokens = get_dim_size(positions, 0);
  const int64 lanes = (int64)read_lane_id_4b_b();
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[1]; t < end[1]; ++t) {
    const int s = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, seq_slot));
    const int first = s >= 0 ? s * capacity : 0;
    if (begin[0] == 0) {
      s_i32_st_g(gen_addr((int5){t, 0, 0, 0, 0}, base), first);
      s_i32_st_g(gen_addr((int5){t, 0, 0, 0, 0}, limits),
                 s >= 0 ? (s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions)) + 1) / ratio : 0);
    }
    for (int unit = begin[0]; unit < end[0]; ++unit) {
      const int col = unit * 64;
      if (col < bucket)
        v_i32_st_tnsr((int5){col, t, 0, 0, 0}, rows, lanes + (col + first));
    }
  }
}
