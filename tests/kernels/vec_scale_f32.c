// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 TPC-C test kernel: out[r, c] = alpha * in[r, c] (FP32)
void main(tensor in_t, tensor out_t, float alpha) {
  const int5 start = get_index_space_offset();
  const int5 end = start + get_index_space_size();
  int5 coord = {0, 0, 0, 0, 0};

  for (int r = start[1]; r < end[1]; ++r) {
    coord[1] = r;
    for (int c = start[0]; c < end[0]; ++c) {
      coord[0] = c * 64;
      float64 v = v_f32_ld_tnsr_b(coord, in_t);
      v_f32_st_tnsr(coord, out_t, v * alpha);
    }
  }
}
