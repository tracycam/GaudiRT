// SPDX-License-Identifier: Apache-2.0
// Reduce world_size contiguous 2D rank slices {width, out_rows * W} -> {width, out_rows}
// in canonical rank order for BucketProgram super-graph prologues. When actual rows
// m < out_rows, rank r starts at row r * m in gathered and padded rows [m, out_rows)
// are zeroed.

void main(tensor gathered, tensor row_count, tensor dst,
          int world_size, int use_row_count, int num_workers) {
  const int width = get_dim_size(dst, 0);
  const int out_rows = get_dim_size(dst, 1);
  int rank_rows = out_rows;
  if (use_row_count != 0) {
    const int rc = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, row_count));
    if (rc > 0 && rc < out_rows) rank_rows = rc;
  }

#ifdef RANK_SUM_BF16
  const int step = 128;
#else
  const int step = 64;
#endif
  const int col_chunks = (width + step - 1) / step;
  const int total_chunks = out_rows * col_chunks;

  const int tid0 = get_index_space_offset()[0];
  const int ntid = s_i32_max(1, num_workers);
  const int tid1 = s_i32_min(ntid, tid0 + get_index_space_size()[0]);
  if (tid0 >= tid1) return;
  const int per = total_chunks / ntid;
  const int rem = total_chunks % ntid;
  const int start = tid0 * per + s_i32_min(tid0, rem);
  const int end = tid1 * per + s_i32_min(tid1, rem);

  for (int idx = start; idx < end; ++idx) {
    if (idx >= total_chunks) break;
    const int row = idx / col_chunks;
    const int col = (idx - row * col_chunks) * step;
    const int valid = s_i32_min(step, width - col);

    if (row >= rank_rows) {
#ifdef RANK_SUM_BF16
      bfloat128 zb = convert_float128_to_bfloat128((float128){0.0f, 0.0f}, SW_LINEAR | SW_RHNE);
      if (valid == 128) {
        v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, dst, zb);
      } else {
        v_bf16_st_tnsr_partial((int5){col, row, 0, 0, 0}, dst, zb, (char)(valid - 1), 0);
      }
#else
      if (valid == 64) {
        v_f32_st_tnsr((int5){col, row, 0, 0, 0}, dst, 0.0f);
      } else {
        v_f32_st_tnsr_partial((int5){col, row, 0, 0, 0}, dst, 0.0f, (char)(valid - 1), 0);
      }
#endif
      continue;
    }

#ifdef RANK_SUM_BF16
    if (valid == 128) {
      float128 acc = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, gathered), SW_LINEAR);
      for (int r = 1; r < world_size; ++r) {
        float128 v = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, r * rank_rows + row, 0, 0, 0}, gathered), SW_LINEAR);
        acc.v1 = acc.v1 + v.v1;
        acc.v2 = acc.v2 + v.v2;
      }
      v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, dst,
                     convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE));
    } else {
      const char cnt = (char)(valid - 1);
      float128 acc = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, gathered, cnt, 0), SW_LINEAR);
      for (int r = 1; r < world_size; ++r) {
        float128 v = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){col, r * rank_rows + row, 0, 0, 0}, gathered, cnt, 0),
            SW_LINEAR);
        acc.v1 = acc.v1 + v.v1;
        acc.v2 = acc.v2 + v.v2;
      }
      v_bf16_st_tnsr_partial((int5){col, row, 0, 0, 0}, dst,
                             convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE), cnt, 0);
    }
#else
    if (valid == 64) {
      float64 acc = v_f32_ld_tnsr_b((int5){col, row, 0, 0, 0}, gathered);
      for (int r = 1; r < world_size; ++r) {
        acc = acc + v_f32_ld_tnsr_b((int5){col, r * rank_rows + row, 0, 0, 0}, gathered);
      }
      v_f32_st_tnsr((int5){col, row, 0, 0, 0}, dst, acc);
    } else {
      const char cnt = (char)(valid - 1);
      float64 acc = v_f32_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, gathered, cnt, 0);
      for (int r = 1; r < world_size; ++r) {
        acc = acc + v_f32_ld_tnsr_partial_b((int5){col, r * rank_rows + row, 0, 0, 0}, gathered, cnt, 0);
      }
      v_f32_st_tnsr_partial((int5){col, row, 0, 0, 0}, dst, acc, cnt, 0);
    }
#endif
  }
}
