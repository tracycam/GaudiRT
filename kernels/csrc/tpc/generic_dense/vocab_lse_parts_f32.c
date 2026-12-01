// SPDX-License-Identifier: Apache-2.0
// Part pass of the head's log-probability: per (part, row) the maximum and the
// sum of exp(x - maximum) over that part's 128-wide blocks.
//
// Same block coverage as the vocabulary argmax parts (`argmax_parts.h`), so the
// two kernels can share one parts/blocks choice and the finish pass can trust
// that every column of the row is in exactly one (part, lane) slot.
#include "../common/tpc_math_safe.h"

void main(tensor input, tensor part_max, tensor part_sum, int width, int blocks_per_part) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const uint64 lane = read_lane_id_4b_b();
  const float negative_infinity = -1.f / 0.f;
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int part = begin[0]; part < end[0]; ++part) {
      const int first = part * blocks_per_part;
      const int last = s_i32_min(first + blocks_per_part, (width + 127) / 128);
      float64 best = negative_infinity;
      for (int block = first; block < last; ++block) {
        int5 position = {block * 128, row, 0, 0, 0};
        float64 left = v_f32_ld_tnsr_b(position, input);
        position[0] += 64;
        float64 right = v_f32_ld_tnsr_b(position, input);
        const uint64 left_column = lane + (unsigned)(block * 128);
        const uint64 right_column = left_column + 64;
        left = v_f32_sel_less_u32_b(left_column, (unsigned)width, left, negative_infinity);
        right = v_f32_sel_less_u32_b(right_column, (unsigned)width, right, negative_infinity);
        best = v_f32_max_b(best, left);
        best = v_f32_max_b(best, right);
      }
      // Every lane holds the same reduced maximum; the store below writes it to
      // all 64 lanes of the part's slot, as the argmax parts kernel does.
      const float64 maximum = v_f32_reduce_max(best);
      float64 total = 0;
      for (int block = first; block < last; ++block) {
        int5 position = {block * 128, row, 0, 0, 0};
        float64 left = v_f32_ld_tnsr_b(position, input);
        position[0] += 64;
        float64 right = v_f32_ld_tnsr_b(position, input);
        const uint64 left_column = lane + (unsigned)(block * 128);
        const uint64 right_column = left_column + 64;
        left = v_f32_sel_less_u32_b(left_column, (unsigned)width, left, negative_infinity);
        right = v_f32_sel_less_u32_b(right_column, (unsigned)width, right, negative_infinity);
        total += tpc_exp_f32_safe(left - maximum);
        total += tpc_exp_f32_safe(right - maximum);
      }
      const float64 sum = v_f32_reduce_add(total);
      int5 output = {0, part, row, 0, 0};
      v_f32_st_tnsr(output, part_max, maximum);
      v_f32_st_tnsr(output, part_sum, sum);
    }
  }
}
