// SPDX-License-Identifier: Apache-2.0
// Conditional 24-core BF16 -> FP32 cast for Hybrid MME overflow fallback (0-LUT).
// Exits immediately when ovf_group_meta[63, 0] <= 0 so zero-overflow runs pay ~1 us.
void main(tensor x_bf16, tensor ovf_group_meta, tensor x_f32) {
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
      v_f32_st_tnsr((int5){c, r, 0, 0, 0}, x_f32, f.v1);
      if (c + 64 < H) {
        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, x_f32, f.v2);
      }
    }
  }
}
