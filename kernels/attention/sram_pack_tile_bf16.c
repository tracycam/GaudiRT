// SPDX-License-Identifier: Apache-2.0
// Stage a contiguous sequence slice from HBM (HND [D, S, H] or NHD [D, H, S]) into
// 48 MiB SRAM head-major tile [D, pad_len, cur_H] BF16, zero-padding rows [valid_len, pad_len).
// Index space: {pad_len, cur_H}.
void main(tensor src, tensor dst, int seq_start, int valid_len, int head_offset, int src_is_nhd) {
  const int d = get_dim_size(dst, 0);
  const int pad_len = get_dim_size(dst, 1);
  const int heads = get_dim_size(dst, 2);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  for (int h = begin[1]; h < end[1]; ++h) {
    if (h >= heads) continue;
    const int hs = head_offset + h;
    for (int t = begin[0]; t < end[0]; ++t) {
      if (t >= pad_len) continue;
      if (d == 128) {
        int5 dp = {0, t, h, 0, 0};
        if (t < valid_len) {
          int5 sp = (src_is_nhd != 0) ? (int5){0, hs, seq_start + t, 0, 0}
                                      : (int5){0, seq_start + t, hs, 0, 0};
          v_bf16_st_tnsr(dp, dst, v_bf16_ld_tnsr_b(sp, src));
        } else {
          v_bf16_st_tnsr(dp, dst, (bfloat128)0);
        }
      } else if (d == 256) {
        int5 dp0 = {0, t, h, 0, 0}, dp1 = {128, t, h, 0, 0};
        if (t < valid_len) {
          int5 sp0 = (src_is_nhd != 0) ? (int5){0, hs, seq_start + t, 0, 0}
                                       : (int5){0, seq_start + t, hs, 0, 0};
          int5 sp1 = (src_is_nhd != 0) ? (int5){128, hs, seq_start + t, 0, 0}
                                       : (int5){128, seq_start + t, hs, 0, 0};
          v_bf16_st_tnsr(dp0, dst, v_bf16_ld_tnsr_b(sp0, src));
          v_bf16_st_tnsr(dp1, dst, v_bf16_ld_tnsr_b(sp1, src));
        } else {
          v_bf16_st_tnsr(dp0, dst, (bfloat128)0);
          v_bf16_st_tnsr(dp1, dst, (bfloat128)0);
        }
      } else {
        for (int c = 0; c < d; c += 128) {
          const char cnt = (char)(s_i32_min(128, d - c) - 1);
          int5 dp = {c, t, h, 0, 0};
          if (t < valid_len) {
            int5 sp = (src_is_nhd != 0) ? (int5){c, hs, seq_start + t, 0, 0}
                                        : (int5){c, seq_start + t, hs, 0, 0};
            v_bf16_st_tnsr_partial(dp, dst, v_bf16_ld_tnsr_partial_b(sp, src, cnt, 0), cnt, 0);
          } else {
            v_bf16_st_tnsr_partial(dp, dst, (bfloat128)0, cnt, 0);
          }
        }
      }
    }
  }
}
