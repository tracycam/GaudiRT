// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 TPC-C test kernel: out[r, c] = a[r, c] + b[r, c] (FP32)
void main(tensor a, tensor b, tensor out) {
  const int5 start = get_index_space_offset();
  const int5 end = start + get_index_space_size();
  int5 coord = {0, 0, 0, 0, 0};

  for (int r = start[1]; r < end[1]; ++r) {
    coord[1] = r;
    for (int c = start[0]; c < end[0]; ++c) {
      coord[0] = c * 64;
      float64 va = v_f32_ld_tnsr_b(coord, a);
      float64 vb = v_f32_ld_tnsr_b(coord, b);
      v_f32_st_tnsr(coord, out, va + vb);
    }
  }
}
