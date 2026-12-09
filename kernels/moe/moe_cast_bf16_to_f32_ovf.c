// SPDX-License-Identifier: Apache-2.0
// 24-core BF16 -> FP32 cast (conditional on ovf_group_meta[63,0] > 0) OR BF16 copy
// (when COPY_BF16_ONLY=1; conditional when `conditional != 0` for HybridMme overflow,
//  unconditional when `conditional == 0` for MXFP4 VpuStreaming HBM -> SRAM prefetch).
#ifdef COPY_BF16_ONLY
void main(tensor x_bf16, tensor ovf_group_meta, tensor x_dst, int conditional) {
  if (conditional != 0) {
    const int ovf_groups = s_i32_ld_g(gen_addr((int5){63, 0, 0, 0, 0}, ovf_group_meta));
    if (ovf_groups <= 0) return;
  }
#else
void main(tensor x_bf16, tensor ovf_group_meta, tensor x_dst) {
  const int ovf_groups = s_i32_ld_g(gen_addr((int5){63, 0, 0, 0, 0}, ovf_group_meta));
  if (ovf_groups <= 0) return;
#endif

  const int H = get_dim_size(x_bf16, 0);
  const int T = get_dim_size(x_bf16, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  for (int r = beg[0]; r < end[0]; ++r) {
    if (r >= T) break;
    for (int c = 0; c < H; c += 128) {
#ifdef COPY_BF16_ONLY
      const int rem = s_i32_min(128, H - c);
      if (rem == 128) {
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, x_dst,
                       v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16));
      } else {
        const char cnt = (char)(rem - 1);
        v_bf16_st_tnsr_partial((int5){c, r, 0, 0, 0}, x_dst,
                               v_bf16_ld_tnsr_partial_b((int5){c, r, 0, 0, 0}, x_bf16, cnt, 0),
                               cnt, 0);
      }
#else
      float128 f = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16), SW_LINEAR);
      v_f32_st_tnsr((int5){c, r, 0, 0, 0}, x_dst, f.v1);
      if (c + 64 < H) {
        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, x_dst, f.v2);
      }
#endif
    }
  }
}
