// SPDX-License-Identifier: Apache-2.0
// Parameterized BF16 MoE packet unpacker for data-parallel steps (inverse of packet_pack_bf16.c).
void main(tensor packet, tensor x, tensor ids, tensor weights) {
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
      uchar256 data = v_u8_ld_tnsr_b((int5){col * 2, r, 0, 0, 0}, packet);
      v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, x, (bfloat128)data);
    }
    for (int i = 0; i < top_k; ++i) {
      int iv = 0, wv = 0;
      for (int b = 0; b < 4; ++b) {
        iv = iv | (((int)s_u8_ld_g(gen_addr((int5){ids_off + i * 4 + b, r, 0, 0, 0}, packet)))
                   << (8 * b));
        wv = wv | (((int)s_u8_ld_g(gen_addr((int5){weights_off + i * 4 + b, r, 0, 0, 0}, packet)))
                   << (8 * b));
      }
      union { int i; float f; } wf;
      wf.i = wv;
      s_i32_st_g(gen_addr((int5){i, r, 0, 0, 0}, ids), iv);
      s_f32_st_g(gen_addr((int5){i, r, 0, 0, 0}, weights), wf.f);
    }
  }
}
