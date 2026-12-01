// SPDX-License-Identifier: Apache-2.0
// Rotary embedding of the last 64 values of every row, at that row's position:
// the reference's apply_rotary_emb (model.py:392-406), which takes adjacent
// element pairs as complex numbers. input/output are {W, heads, groups, T} BF16
// with W % 128 == 0 (W == 512 for the attention projections, 128 for the index
// query and key); the other values of the row are copied.
//
// table is FP32 {128, positions} in the pair layout of
// gaudirt_prep/compressor.prepare_rope_pairs: columns 0..63 hold cosine and
// 64..127 sine of the 32 pairs, each value duplicated into the two lanes of its
// pair. Lane j therefore needs cos[j/2] and sin[j/2] without a lane shuffle:
// element B+2i takes A*cos - next*sin and element B+2i+1 takes A*cos + prev*sin
// with B = W-64, `next` = x[B+2i+1] and `prev` = x[B+2i].
void main(tensor input, tensor positions, tensor table, tensor output) {
  const int width = get_dim_size(input, 0);
  const int head_width = width - 64;
  // odd is 0 on even lanes and -1 on odd lanes: lane - 2*(lane >> 1).
  const int64 lane = (int64)read_lane_id_4b_b();
  const int64 odd = v_i32_sub_b(v_i32_shl_b(v_i32_shr_b(lane, 1), 1), lane);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int group = begin[2]; group < end[2]; ++group)
    for (int row = begin[1]; row < end[1]; ++row) {
      const int pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const float64 cosine = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, table);
      const float64 sine = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);
      for (int head = begin[0]; head < end[0]; ++head) {
        for (int col = 0; col < head_width; col += 128) {
          const int5 p = {col, head, group, row, 0};
          v_bf16_st_tnsr_partial(p, output, v_bf16_ld_tnsr_b(p, input),
                                 (char)(s_i32_min(128, head_width - col) - 1), 0);
        }
        const int5 here = {head_width, head, group, row, 0};
        const int5 next = {head_width + 1, head, group, row, 0};
        const int5 prev = {head_width - 1, head, group, row, 0};
        const float64 at = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(here, input, 63, 0), SW_LINEAR).v1;
        const float64 ahead = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(next, input, 62, 0), SW_LINEAR).v1;
        const float64 behind = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(prev, input, 63, 0), SW_LINEAR).v1;
        const float64 rotated_even = at * cosine - ahead * sine;
        const float64 rotated_odd = at * cosine + behind * sine;
        const float64 y = v_f32_sel_less_i32_b(odd, 0, rotated_odd, rotated_even);
        v_bf16_st_tnsr_partial(here, output,
                               convert_float128_to_bfloat128((float128){y, y}, SW_LINEAR | SW_RHNE), 63, 0);
      }
    }
}
