// SPDX-License-Identifier: Apache-2.0
// Lexicographically ascending (ordered IEEE key, source column). Each tile
// owns whole vectors. Only the final store converts back to row-major layout.
typedef struct { uint64 key, id; } Run;

static inline Run first(Run a, Run b) {
  uint64 id = v_u32_sel_less_u32_b(a.key, b.key, a.id, b.id);
  id = v_u32_sel_eq_u32_b(a.key, b.key, v_u32_min_b(a.id, b.id), id);
  return (Run){v_u32_min_b(a.key, b.key), id};
}

static inline Run other(Run a, Run b, Run lo) {
  return (Run){a.key ^ b.key ^ lo.key, a.id ^ b.id ^ lo.id};
}

static inline uint64 permute(uint64 v, unsigned distance) {
  if (distance == 32)
    return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 2,3,0,1, MkWrA(3,3,3,3), 0);
  if (distance == 16)
    return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 1,0,3,2, MkWrA(3,3,3,3), 0);
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const float64 swapped = v_f32_mov_group_b((float64)v, 0xffffffff,
      SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  if (distance == 8) return (uint64)swapped;
  // SHUFFLE.F32 addresses group 0 of each dual group. Bring group 1
  // into its own source position before reassembling the two groups.
  uint64 src = (read_lane_id_4b_b() & 7u) ^ distance;
  uchar256 mask = (uchar256)((128u + src) * 0x01010101u);
  float64 g0 = v_f32_shuffle_b((float64)v, mask, 0, 0);
  float64 g1 = v_f32_shuffle_b(swapped, mask, 0, 0);
  return (uint64)v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | all_dg, g0);
}

// Compare across XOR partners. Every pair selects opposite halves of
// the same total order, even for repeated scores and masked -infinity.
static inline Run stage(Run a, unsigned span, unsigned dist) {
  const uint64 lane = read_lane_id_4b_b();
  const uint64 down = v_u32_sel_eq_u32_b(lane & span, 0u, lane & dist, (lane & dist) ^ dist);
  Run b = {permute(a.key, dist), permute(a.id, dist)};
  Run lo = first(a, b), hi = other(a, b, lo);
  return (Run){v_u32_sel_eq_u32_b(down, 0u, lo.key, hi.key),
               v_u32_sel_eq_u32_b(down, 0u, lo.id, hi.id)};
}

static inline Run merge64(Run a) {
  a = stage(a, 64, 32);
  a = stage(a, 64, 16);
  a = stage(a, 64, 8);
  a = stage(a, 64, 4);
  a = stage(a, 64, 2);
  return stage(a, 64, 1);
}

static inline uint64 reverse64(uint64 x) {
  x = (uint64)v_f32_mov_dual_group_all_b((float64)x, 0xffffffff, 3,2,1,0, MkWrA(3,3,3,3), 0);
  return permute(permute(x, 8), 7);
}

#ifdef SORT_LEAVES
void main(tensor input, tensor keys, tensor ids, unsigned flip, int bf16) {
  int5 beg = get_index_space_offset(), end = beg + get_index_space_size();
  const unsigned cols = get_dim_size(input, 0);
  for (int r = beg[1]; r < end[1]; ++r) {
    for (int t = beg[0]; t < end[0]; ++t) {
      const int5 pos = {t * 64, r, 0, 0, 0};
      const uint64 idx = read_lane_id_4b_b() + (unsigned)(t * 64);
      // BF16 has the same sign and exponent layout as the upper FP32
      // half-word. Unpack 64 elements directly to the key registers.
      const uint64 raw = bf16
          ? ((uint64)v_u16_ld_tnsr_b(pos, input, SW_UNPACK | SW_UNPCK_16_TO_32, 0, 1) << 16u)
          : v_u32_ld_tnsr_b(pos, input);
      const uint64 mag = raw & 0x7fffffffu;
      // Signed zeros compare equal. Save the sign in the spare low id bit.
      const uint64 sign = v_u32_sel_eq_u32_b(mag, 0u, raw >> 31u, 0u);
      const uint64 bits = v_u32_sel_eq_u32_b(mag, 0u, (uint64)0u, raw);
      uint64 key = bits ^ ((0u - (bits >> 31u)) | 0x80000000u);
      key = v_u32_sel_less_u32_b(mag, 0x7f800001u, key, 0xffffffffu) ^ flip;
      Run a = {v_u32_sel_less_u32_b(idx, cols, key, 0xffffffffu),
               v_u32_sel_less_u32_b(idx, cols, idx * 2u + sign, 0xffffffffu)};
      for (unsigned span = 2; span < 64; span *= 2) {
        for (unsigned d = span / 2; d > 0; d >>= 1) a = stage(a, span, d);
      }
      a = merge64(a);
      v_u32_st_tnsr(pos, keys, a.key);
      v_u32_st_tnsr(pos, ids, a.id);
    }
  }
}
#else
void main(tensor keys, tensor ids, tensor out_keys, tensor out_ids,
          int half_vecs, int keep_vecs, int last, unsigned flip, int bf16) {
  // Each core merges two sorted runs. VLM holds at most 4096 pairs.
  Run tile[64];
  int5 beg = get_index_space_offset(), end = beg + get_index_space_size();
  const int width = get_dim_size(keys, 0);
  for (int r = beg[1]; r < end[1]; ++r) {
    for (int t = beg[0]; t < end[0]; ++t) {
      const int base = t * 2 * half_vecs;
      for (int j = 0; j < half_vecs; ++j) {
        int5 p = {(base + j) * 64, r, 0, 0, 0};
        int5 q = {(base + 2 * half_vecs - 1 - j) * 64, r, 0, 0, 0};
        Run a = {v_u32_ld_tnsr_b(p, keys), v_u32_ld_tnsr_b(p, ids)};
        Run b = {(uint64)0xffffffffu, (uint64)0xffffffffu};
        if (q[0] < width) {
          b.key = reverse64(v_u32_ld_tnsr_b(q, keys));
          b.id = reverse64(v_u32_ld_tnsr_b(q, ids));
        }
        Run lo = first(a, b);
        tile[j] = lo;
        if (keep_vecs > half_vecs) tile[j + half_vecs] = other(a, b, lo);
      }
      // The discarded half cannot outrank any member of the retained half.
      for (int d = half_vecs / 2; d > 0; d >>= 1) {
        for (int j = 0; j < keep_vecs / 2; ++j) {
          int l = j + (j & -d);
          Run a = tile[l], b = tile[l + d];
          Run lo = first(a, b);
          tile[l] = lo;
          tile[l + d] = other(a, b, lo);
        }
      }
      for (int j = 0; j < keep_vecs; ++j) {
        int5 pos = {(t * keep_vecs + j) * 64, r, 0, 0, 0};
        Run a = merge64(tile[j]);
        if (last) {
          uint64 key = a.key ^ flip;
          a.key = key ^ ((key >> 31u) - 1u | 0x80000000u) ^ (a.id << 31u);
          a.id >>= 1u;
        }
        if (last && bf16) {
          v_u32_st_tnsr(pos, out_keys, a.key >> 16u, SW_PACK | SW_PCK_32_TO_16);
        } else {
          v_u32_st_tnsr(pos, out_keys, a.key);
        }
        v_u32_st_tnsr(pos, out_ids, a.id);
      }
    }
  }
}
#endif
