// SPDX-License-Identifier: Apache-2.0
// Device-side BF16 Embedding Gather supporting both INT32 and INT64 token indices:
//   weight  : [hidden_dim, vocab_size] BF16 (FCD = hidden_dim)
//   indices : [num_tokens] INT32 (when indices_are_i64 == 0) or
//             [2, num_tokens] INT32 little-endian INT64 (when indices_are_i64 != 0)
//   out     : [hidden_dim, num_tokens] BF16 (FCD = hidden_dim)
//
// Properties:
//   - Zero host readback/scatter; works identically in Eager and GraphExec capture.
//   - 2D index space {ceil(hidden_dim / 128), num_tokens}: spreads even T=1 decode across
//     multiple TPC cores when hidden_dim is 256B-aligned, and keeps cacheline-aligned rows
//     per core when hidden_dim % 128 != 0.
//   - Out-of-range indices (< 0, >= vocab_size, or non-zero high 32-bit word for INT64)
//     never issue HBM reads from `weight` and write 0 cleanly.
void main(tensor weight, tensor indices, tensor out, tensor oob_flag,
          int vocab_size, int indices_are_i64, int check_oob) {
  const int hidden_dim = get_dim_size(out, 0);
  const int num_tokens = get_dim_size(out, 1);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int t_end = s_i32_min(end[1], num_tokens);
  const int cb_begin = begin[0];
  const int cb_end = end[0];
  const int full_cols = (hidden_dim & ~127);
  const bfloat128 z128 = (bfloat128)0;
  int any_oob = 0;

  for (int t = begin[1]; t < t_end; ++t) {
    int id;
    int valid;
    if (indices_are_i64 != 0) {
      const int lo = s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, indices));
      const int hi = s_i32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, indices));
      id = lo;
      valid = (hi == 0) && (lo >= 0) && (lo < vocab_size);
    } else {
      id = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, indices));
      valid = (id >= 0) && (id < vocab_size);
    }

    if (!valid) {
      any_oob = 1;
      for (int cb = cb_begin; cb < cb_end; ++cb) {
        const int c = cb * 128;
        if (c >= hidden_dim) break;
        const int rem = hidden_dim - c;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, z128);
        } else {
          v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, z128, (char)(rem - 1), 0);
        }
      }
      continue;
    }

    int cb = cb_begin;
    // Fast path: 4x unrolled outstanding 256B loads (512 BF16 = 1 KiB per iteration).
    #pragma clang loop unroll(disable)
    for (; cb + 3 < cb_end; cb += 4) {
      const int c0 = cb * 128;
      if (c0 + 512 > full_cols) break;
      int5 sp0 = {c0,       id, 0, 0, 0};
      int5 sp1 = {c0 + 128, id, 0, 0, 0};
      int5 sp2 = {c0 + 256, id, 0, 0, 0};
      int5 sp3 = {c0 + 384, id, 0, 0, 0};
      bfloat128 v0 = v_bf16_ld_tnsr_b(sp0, weight);
      bfloat128 v1 = v_bf16_ld_tnsr_b(sp1, weight);
      bfloat128 v2 = v_bf16_ld_tnsr_b(sp2, weight);
      bfloat128 v3 = v_bf16_ld_tnsr_b(sp3, weight);
      v_bf16_st_tnsr((int5){c0,       t, 0, 0, 0}, out, v0);
      v_bf16_st_tnsr((int5){c0 + 128, t, 0, 0, 0}, out, v1);
      v_bf16_st_tnsr((int5){c0 + 256, t, 0, 0, 0}, out, v2);
      v_bf16_st_tnsr((int5){c0 + 384, t, 0, 0, 0}, out, v3);
    }
    for (; cb < cb_end; ++cb) {
      const int c = cb * 128;
      if (c >= hidden_dim) break;
      const int rem = hidden_dim - c;
      if (rem >= 128) {
        bfloat128 v = v_bf16_ld_tnsr_b((int5){c, id, 0, 0, 0}, weight);
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, v);
      } else {
        const char cnt = (char)(rem - 1);
        bfloat128 v = v_bf16_ld_tnsr_partial_b((int5){c, id, 0, 0, 0}, weight, cnt, 0);
        v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, v, cnt, 0);
      }
    }
  }
  if (check_oob != 0 && any_oob != 0) {
    const int slot = (int)(((unsigned int)begin[0] * 17u + (unsigned int)begin[1] * 31u) & 31u);
    s_i32_st_g(gen_addr((int5){0, slot, 0, 0, 0}, oob_flag), 1);
  }
}
