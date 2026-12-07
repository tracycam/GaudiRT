// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 TPC-C fused epilogue kernel:
// Reads BF16 directly from 48 MiB on-chip SRAM (produced by MME), applies FP32
// affine transform y = alpha * x + beta, and stores BF16 to HBM (128 elems/iter).
void main(tensor in_sram, tensor out_hbm, float alpha, float beta) {
  const int5 start = get_index_space_offset();
  const int5 end = start + get_index_space_size();
  int5 coord = {0, 0, 0, 0, 0};

  for (int r = start[1]; r < end[1]; ++r) {
    coord[1] = r;
    for (int c = start[0]; c < end[0]; ++c) {
      coord[0] = c * 128;
      bfloat128 raw = v_bf16_ld_tnsr_b(coord, in_sram);
      float128 pair = convert_bfloat128_to_float128(raw, SW_LINEAR);
      pair.v1 = pair.v1 * alpha + beta;
      pair.v2 = pair.v2 * alpha + beta;
      bfloat128 out = convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr(coord, out_hbm, out);
    }
  }
}
