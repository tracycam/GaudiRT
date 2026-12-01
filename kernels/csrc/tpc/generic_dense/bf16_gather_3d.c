// SPDX-License-Identifier: Apache-2.0
// 24-core 3D BF16 virtual-tile expert gather {width, rows, local_experts} -> {width, rows, eb}.
// Skips HBM weight reads completely when tile_experts[tile_offset + b] < 0 (unused virtual tile).
void main(tensor src_bf16, tensor tile_experts, tensor dst_bf16, int tile_offset) {
  const int width = get_dim_size(src_bf16, 0);
  const int rows = get_dim_size(src_bf16, 1);
  const int local_experts = get_dim_size(src_bf16, 2);
  const int eb = get_dim_size(dst_bf16, 2);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int b = begin[2]; b < end[2]; ++b) {
    if (b >= eb) continue;
    const int le = s_i32_ld_g(gen_addr((int5){tile_offset + b, 0, 0, 0, 0}, tile_experts));
    for (int r_blk = begin[1]; r_blk < end[1]; ++r_blk) {
      const int row0 = r_blk * 64;
      const int row_end = s_i32_min(row0 + 64, rows);
      if (row0 >= rows) continue;
      for (int c_blk = begin[0]; c_blk < end[0]; ++c_blk) {
        const int col0 = c_blk * 128;
        const int valid_cols = s_i32_min(128, width - col0);
        if (valid_cols <= 0) continue;
        const char cnt = (char)(valid_cols - 1);
        if (le < 0 || le >= local_experts) {
          bfloat128 z = 0;
          for (int row = row0; row < row_end; ++row) {
            int5 dp = {col0, row, b, 0, 0};
            if (valid_cols == 128) {
              v_bf16_st_tnsr(dp, dst_bf16, z);
            } else {
              v_bf16_st_tnsr_partial(dp, dst_bf16, z, cnt, 0);
            }
          }
        } else {
          #pragma clang loop unroll_count(2)
          for (int row = row0; row < row_end; ++row) {
            int5 sp = {col0, row, le, 0, 0};
            int5 dp = {col0, row, b, 0, 0};
            bfloat128 v = (valid_cols == 128) ? v_bf16_ld_tnsr_b(sp, src_bf16)
                                             : v_bf16_ld_tnsr_partial_b(sp, src_bf16, cnt, 0);
            if (valid_cols == 128) {
              v_bf16_st_tnsr(dp, dst_bf16, v);
            } else {
              v_bf16_st_tnsr_partial(dp, dst_bf16, v, cnt, 0);
            }
          }
        }
      }
    }
  }
}
