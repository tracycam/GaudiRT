// SPDX-License-Identifier: Apache-2.0
// 24-core conditional BF16 -> FP32 cast for HybridMme Phase 3 overflow fallback (BF16 & BlockFP8).
// Early-exits in ~1 us when ovf_group_meta[63, 0] <= 0.
void main(tensor x_bf16, tensor ovf_group_meta, tensor x_dst) {
  const int ovf_groups = s_i32_ld_g(gen_addr((int5){63, 0, 0, 0, 0}, ovf_group_meta));
  if (ovf_groups <= 0) return;

  const int H = get_dim_size(x_bf16, 0);
  const int T = get_dim_size(x_bf16, 1);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  for (int r = beg[0]; r < end[0]; ++r) {
    if (r >= T) break;
    for (int c = 0; c < H; c += 128) {
      float128 f = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, x_bf16), SW_LINEAR);
      v_f32_st_tnsr((int5){c, r, 0, 0, 0}, x_dst, f.v1);
      if (c + 64 < H) {
        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, x_dst, f.v2);
      }
    }
  }
}
