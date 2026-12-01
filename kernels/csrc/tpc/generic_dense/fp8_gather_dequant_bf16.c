// SPDX-License-Identifier: Apache-2.0
// Pure-VPU fused virtual-tile expert gather + Block-128x128 FP8 to BF16 dequantization.
// Skips HBM FP8 weight and scale reads completely when tile_experts[tile_offset + b] < 0.
void main(tensor weight_f8, tensor scales, tensor tile_experts, tensor dst_bf16, int tile_offset) {
  const int width = get_dim_size(weight_f8, 0);
  const int rows = get_dim_size(weight_f8, 1);
  const int local_experts = get_dim_size(weight_f8, 2);
  const int eb = get_dim_size(dst_bf16, 2);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int b = begin[2]; b < end[2]; ++b) {
    if (b >= eb) continue;
    const int le = s_i32_ld_g(gen_addr((int5){tile_offset + b, 0, 0, 0, 0}, tile_experts));
    for (int n_blk = begin[1]; n_blk < end[1]; ++n_blk) {
      const int row0 = n_blk * 128;
      const int row_end = s_i32_min(row0 + 128, rows);
      if (row0 >= rows) continue;
      for (int k_blk = begin[0]; k_blk < end[0]; ++k_blk) {
        const int col0 = k_blk * 128;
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
          const float blk_scale = s_f32_ld_g(gen_addr((int5){k_blk, n_blk, le, 0, 0}, scales));
          #pragma clang loop unroll_count(2)
          for (int row = row0; row < row_end; ++row) {
            int5 sp = {col0, row, le, 0, 0};
            int5 dp = {col0, row, b, 0, 0};
            minifloat256 packed = (valid_cols == 128)
                                      ? v_f8_ld_tnsr_b(sp, weight_f8, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1)
                                      : v_f8_ld_tnsr_partial_b(sp, weight_f8, cnt, 0,
                                                               SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
            float128 ws = v_convert_bf16_to_f32_all_b(v_convert_f8_to_bf16_b(packed));
            ws.v1 *= blk_scale;
            ws.v2 *= blk_scale;
            bfloat128 out_bf = convert_float128_to_bfloat128(ws, SW_RHNE);
            if (valid_cols == 128) {
              v_bf16_st_tnsr(dp, dst_bf16, out_bf);
            } else {
              v_bf16_st_tnsr_partial(dp, dst_bf16, out_bf, cnt, 0);
            }
          }
        }
      }
    }
  }
}
