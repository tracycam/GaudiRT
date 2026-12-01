// SPDX-License-Identifier: Apache-2.0
// Parameterized BF16 MoE packet builder for data-parallel steps (no FP8 fold).
//
// Row layout (byte offset inside each 256B-aligned row):
//   0                 width * 2    BF16 activations (width % 128 == 0 -> 256B-aligned)
//   width * 2         top_k * 4    INT32 top-k ids
//   width*2+top_k*4   top_k * 4    FP32 top-k weights
//   trailing padding to a 256-byte line multiple.
//
// Parallelism: one work item owns 32 consecutive rows (or 64 if top_k is odd),
// so every core writes disjoint 256-byte cache lines of every tensor (P-TPC-25).
void main(tensor x, tensor ids, tensor weights, tensor packet) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int rows = get_dim_size(packet, 1);
  const int width = get_dim_size(x, 0);
  const int top_k = get_dim_size(ids, 0);
  const int ids_off = width * 2;
  const int weights_off = ids_off + top_k * 4;
  const int rows_per_item = (top_k & 1) ? 64 : 32;

  for (int r = begin[0] * rows_per_item;
       r < end[0] * rows_per_item && r < rows; ++r) {
    for (int col = 0; col < width; col += 128) {
      bfloat128 data = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, x);
      v_u8_st_tnsr((int5){col * 2, r, 0, 0, 0}, packet, (uchar256)data);
    }
    for (int i = 0; i < top_k; ++i) {
      const int iv = s_i32_ld_g(gen_addr((int5){i, r, 0, 0, 0}, ids));
      union { int i; float f; } wv;
      wv.f = s_f32_ld_g(gen_addr((int5){i, r, 0, 0, 0}, weights));
      for (int b = 0; b < 4; ++b) {
        s_u8_st_g(gen_addr((int5){ids_off + i * 4 + b, r, 0, 0, 0}, packet),
                  (iv >> (8 * b)) & 0xff);
        s_u8_st_g(gen_addr((int5){weights_off + i * 4 + b, r, 0, 0, 0}, packet),
                  (wv.i >> (8 * b)) & 0xff);
      }
    }
  }
}
