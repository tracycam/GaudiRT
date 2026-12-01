// SPDX-License-Identifier: Apache-2.0
// compress_ratio == 1: every token opens its own group, so the compressed row
// of a token is its slot's base plus its position. Only the boundary
// representation is built.
//
// `capacity` is the cache rows one sequence slot owns, so slot s emits into
// [s*capacity, (s+1)*capacity). A padding row (seq_slot < 0) emits -1: it has
// no cache row and nothing may write one.
//
// One index-space unit owns 64 tokens, which is one 256-byte line of int32, so
// no two cores ever write into the same line; the tail is written by the same
// core that owns its line.
void main(tensor positions, tensor seq_slot, tensor emitted, int capacity) {
  const int tokens = get_dim_size(positions, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int unit = begin[0]; unit < end[0]; ++unit) {
    const int base = unit * 64, last = s_i32_min(base + 64, tokens);
    for (int t = base; t < last; ++t) {
      const int s = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, seq_slot));
      const int p = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
      s_i32_st_g(gen_addr((int5){t, 0, 0, 0, 0}, emitted),
                 s >= 0 ? s * capacity + p : -1);
    }
  }
}
