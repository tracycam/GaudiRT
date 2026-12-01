// SPDX-License-Identifier: Apache-2.0
// Ordered BF16 keys: negative encodings are complemented, nonnegative ones
// have their sign bit flipped. Negative zero precedes positive zero.
static inline uint64 ordered(uint64 bits) {
  return v_u32_sel_geq_u32_b(bits, 0x8000u, bits ^ 0xffffu, bits ^ 0x8000u);
}

void main(tensor scores, tensor limit, tensor gt, tensor eq, int k) {
  const int length = get_dim_size(scores, 0);
  const int words = get_dim_size(gt, 0);
  const int64 lane = (int64)read_lane_id_4b_b();
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int row = begin[0]; row < end[0]; ++row) {
    const int reach = s_i32_ld_g(gen_addr((int5){row,0,0,0,0}, limit));
    uint64 threshold = 0, min_key = 0xffffu;
    int64 total = 0;
    for (int bit = 15; bit >= 0; --bit) {
      uint64 candidate = threshold | (1u << bit);
      int64 counts = 0;
      for (int base = 0; base < length; base += 64) {
        const int n = s_i32_min(64, length - base);
        bfloat128 bf = v_bf16_ld_tnsr_partial_b((int5){base,row,0,0,0}, scores, (char)(n-1), 0);
        uint64 bits = convert_ushort128_to_uint128((ushort128)bf, SW_LINEAR).v1;
        uint64 key = ordered(bits);
        int64 valid = v_i32_sel_less_i32_b(lane + base, reach, 1, 0);
        valid = v_i32_sel_less_i32_b(lane, n, valid, 0);
        valid = v_i32_sel_eq_u32_b(bits, 0xff80u, 0, valid);
        counts += v_i32_sel_eq_i32_b(valid, 1, v_i32_sel_geq_u32_b(key, candidate, 1, 0), 0);
        if (bit == 15) {
          total += valid;
          min_key = v_u32_min_b(min_key, v_u32_sel_eq_i32_b(valid, 1, key, 0xffffu));
        }
      }
      int64 count = v_i32_reduce_add(counts);
      threshold = v_u32_sel_geq_i32_b(count, k, candidate, threshold);
    }
    threshold = v_u32_sel_less_i32_b(v_i32_reduce_add(total), k, (uint64)v_i32_reduce_min((int64)min_key), threshold);
    int64 gt_out = 0, eq_out = 0;
    for (int base = 0; base < length; base += 64) {
      const int n = s_i32_min(64, length - base);
      bfloat128 bf = v_bf16_ld_tnsr_partial_b((int5){base,row,0,0,0}, scores, (char)(n-1), 0);
      uint64 bits = convert_ushort128_to_uint128((ushort128)bf, SW_LINEAR).v1;
      uint64 key = ordered(bits);
      int64 valid = v_i32_sel_less_i32_b(lane + base, reach, 1, 0);
      valid = v_i32_sel_less_i32_b(lane, n, valid, 0);
      valid = v_i32_sel_eq_u32_b(bits, 0xff80u, 0, valid);
      int64 weights = (int64)((uint64)1u << ((uint64)lane & 31u));
      int64 a = v_i32_sel_eq_i32_b(valid, 1, v_i32_sel_grt_u32_b(key, threshold, weights, 0), 0);
      int64 b = v_i32_sel_eq_i32_b(valid, 1, v_i32_sel_eq_u32_b(key, threshold, weights, 0), 0);
      int word = (base / 32) & 63;
      int64 ag0 = v_i32_reduce_add(v_i32_sel_less_i32_b(lane, 32, a, 0));
      int64 bg0 = v_i32_reduce_add(v_i32_sel_less_i32_b(lane, 32, b, 0));
      gt_out = v_i32_sel_eq_i32_b(lane, word, ag0, gt_out);
      eq_out = v_i32_sel_eq_i32_b(lane, word, bg0, eq_out);
      if (base + 32 < length) {
        int64 ag1 = v_i32_reduce_add(v_i32_sel_geq_i32_b(lane, 32, a, 0));
        int64 bg1 = v_i32_reduce_add(v_i32_sel_geq_i32_b(lane, 32, b, 0));
        gt_out = v_i32_sel_eq_i32_b(lane, word + 1, ag1, gt_out);
        eq_out = v_i32_sel_eq_i32_b(lane, word + 1, bg1, eq_out);
      }
      if ((base & 2047) == 1984 || base + 64 >= length) {
        int first = (base / 2048) * 64;
        int nwords = s_i32_min(64, words - first);
        int5 p = {first,row,0,0,0};
        v_i32_st_tnsr_partial(p, gt, gt_out, (char)(nwords-1), 0);
        v_i32_st_tnsr_partial(p, eq, eq_out, (char)(nwords-1), 0);
        gt_out = 0; eq_out = 0;
      }
    }
  }
}
