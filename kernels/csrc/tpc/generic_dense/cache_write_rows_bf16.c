// SPDX-License-Identifier: Apache-2.0
// Scatter source rows into a persistent cache: row t goes to cache row rows[t],
// a negative rows[t] keeps nothing. Source {W,T}, rows I32 {T}, cache {W,C}.
// `cache_in` is the cache before this node and is never read: it is the reuse
// source the glue binds the output to, so every row this node does not write
// keeps its value (P-RT-67). Without it the compiler may materialise the output
// from a temporary and lose the rows of earlier steps.
// One index-space unit covers 128 values of one row, i.e. one 256-byte line, and
// each cache row is written by exactly one token, so no two cores share a line.
void main(tensor src, tensor rows, tensor cache_in, tensor cache) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int t = begin[1]; t < end[1]; ++t) {
    const int row = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, rows));
    if (row < 0) continue;
    for (int block = begin[0]; block < end[0]; ++block) {
      const int c = block * 128;
      int5 ip = {c, t, 0, 0, 0};
      v_bf16_st_tnsr((int5){c, row, 0, 0, 0}, cache, v_bf16_ld_tnsr_b(ip, src));
    }
  }
}
