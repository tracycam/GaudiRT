// SPDX-License-Identifier: Apache-2.0
// Shared 0-LUT 64-lane VRF/VLM streaming Top-K primitives for Gaudi2 TPC:
//   - Exact monotonic descending FP32 key encoding (NaN -> 0, +inf -> 0x007fffff,
//     -inf -> 0xff800000, invalid/empty sentinel -> 0xffffffff).
//   - 6-step Pure-VRF Nassimi-Sahni monotonic concentrator `st_left_pack_64`.
//   - Buffered in-VLM exact radix-select pruner `st_vlm_prune_topk` supporting
//     k in [1, 1024] and up to 2048 buffered candidates (32 vectors), strictly
//     preserving ascending column order and deterministic smallest-index tie-breaking
//     with zero VRF->SRF transfers and zero SFU LUTs.
#ifndef GAUDI_KERNELS_TOPK_STREAM_VLM_H_
#define GAUDI_KERNELS_TOPK_STREAM_VLM_H_

#include "tpc_math_safe.h"

#ifndef ST_MAX_K_VECS
#define ST_MAX_K_VECS    16   // up to k = 1024
#endif
#ifndef ST_MAX_BUF_VECS
#define ST_MAX_BUF_VECS  32   // up to 2048 buffered candidates (chunk default; merge uses 64)
#endif

static inline uint64 st_encode_f32_desc_u32(uint64 raw, int64 idx) {
  const uint64 mag = raw & 0x7fffffffu;
  const uint64 bits = v_u32_sel_eq_u32_b(mag, 0u, (uint64)0u, raw);
  uint64 key = bits ^ ((0u - (bits >> 31u)) | 0x80000000u);
  key = v_u32_sel_less_u32_b(mag, 0x7f800001u, key, 0xffffffffu) ^ 0xffffffffu;
  // Invalid entries (idx < 0) always map to 0xffffffffu (strictly worse than any valid score).
  return v_u32_sel_geq_i32_b(idx, 0, key, 0xffffffffu);
}

static inline uint64 st_shuf8_u32(uint64 v, uchar256 mask) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const float64 fv = (float64)v;
  const float64 sw = v_f32_mov_group_b(fv, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  const float64 g0 = v_f32_shuffle_b(fv, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return (uint64)v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | all_dg, g0);
}

static inline uint64 st_rot_r32_u32(uint64 v) {
  return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 st_rot_r16_u32(uint64 v) {
  return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 3, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 st_rot_l16_u32(uint64 v) {
  return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 st_rot_r8_u32(uint64 v, uint64 lid) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const uint64 sw = (uint64)v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  return v_u32_sel_eq_u32_b(lid & 8u, 0u, st_rot_r16_u32(sw), sw);
}

static inline uint64 st_rot_l8_u32(uint64 v, uint64 lid) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const uint64 sw = (uint64)v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  return v_u32_sel_eq_u32_b(lid & 8u, 0u, sw, st_rot_l16_u32(sw));
}

static inline uint64 st_shr_small_u32(uint64 v, unsigned d, uint64 lid, uchar256 mask) {
  const uint64 a = st_shuf8_u32(v, mask);
  const uint64 b = st_shuf8_u32(st_rot_r8_u32(v, lid), mask);
  const uint64 rot = v_u32_sel_less_u32_b(lid & 7u, d, b, a);
  return v_u32_sel_geq_u32_b(lid, d, rot, 0u);
}

static inline uint64 st_shl_small_u32(uint64 v, unsigned d, uint64 lid, uchar256 mask) {
  const uint64 a = st_shuf8_u32(v, mask);
  const uint64 b = st_shuf8_u32(st_rot_l8_u32(v, lid), mask);
  const uint64 rot = v_u32_sel_geq_u32_b(lid & 7u, 8u - d, b, a);
  return v_u32_sel_less_u32_b(lid, 64u - d, rot, 0u);
}

static inline uint64 st_bcast_lane63_u32(uint64 v) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const float64 sw = v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | all_dg, 0);
  const uchar256 m7 = (uchar256)((128u + 7u) * 0x01010101u);
  const float64 b0 = v_f32_shuffle_b(sw, m7, 0, 0);
  const float64 both = v_f32_mov_group_b(b0, 0xffffffff, SW_GROUP1_EN | all_dg, b0);
  return (uint64)v_f32_mov_dual_group_all_b(both, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 st_rot_right_var_u32(uint64 v, uint64 r, uint64 lid) {
  const uint64 r7 = r & 7u;
  const uint64 src = (lid - r7) & 7u;
  const uchar256 mask = (uchar256)((128u + src) * 0x01010101u);
  const uint64 a = st_shuf8_u32(v, mask);
  const uint64 b = st_shuf8_u32(st_rot_r8_u32(v, lid), mask);
  uint64 res = v_u32_sel_less_u32_b(lid & 7u, r7, b, a);
  res = v_u32_sel_eq_u32_b(r & 8u, 0u, res, st_rot_r8_u32(res, lid));
  res = v_u32_sel_eq_u32_b(r & 16u, 0u, res, st_rot_r16_u32(res));
  res = v_u32_sel_eq_u32_b(r & 32u, 0u, res, st_rot_r32_u32(res));
  return res;
}

typedef struct {
  uint64 val;
  uint64 idx;
  uint64 cnt;
} StPacked64;

static inline StPacked64 st_left_pack_64(uint64 val, uint64 idx, uint64 sel, uint64 lid,
                                         uchar256 mr1, uchar256 mr2, uchar256 mr4,
                                         uchar256 ml1, uchar256 ml2, uchar256 ml4) {
  uint64 ps = sel;
  ps = ps + st_shr_small_u32(ps, 1u, lid, mr1);
  ps = ps + st_shr_small_u32(ps, 2u, lid, mr2);
  ps = ps + st_shr_small_u32(ps, 4u, lid, mr4);
  ps = ps + v_u32_sel_geq_u32_b(lid, 8u, st_rot_r8_u32(ps, lid), 0u);
  ps = ps + v_u32_sel_geq_u32_b(lid, 16u, st_rot_r16_u32(ps), 0u);
  ps = ps + v_u32_sel_geq_u32_b(lid, 32u, st_rot_r32_u32(ps), 0u);

  const uint64 cnt = st_bcast_lane63_u32(ps);
  const uint64 rank = ps - sel;
  uint64 delta = lid - rank;
  uint64 act = sel;

  #define ST_CONC_SMALL(D, ML) do { \
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & (D), 0u, 0u, 1u), 0u); \
    const uint64 in_mv = st_shl_small_u32(mv, (D), lid, (ML)); \
    const uint64 stay = act & (1u - mv); \
    val   = v_u32_sel_eq_u32_b(in_mv, 1u, st_shl_small_u32(val,   (D), lid, (ML)), val); \
    idx   = v_u32_sel_eq_u32_b(in_mv, 1u, st_shl_small_u32(idx,   (D), lid, (ML)), idx); \
    delta = v_u32_sel_eq_u32_b(in_mv, 1u, st_shl_small_u32(delta, (D), lid, (ML)), delta); \
    act   = in_mv | stay; \
  } while (0)

  ST_CONC_SMALL(1u, ml1);
  ST_CONC_SMALL(2u, ml2);
  ST_CONC_SMALL(4u, ml4);
  #undef ST_CONC_SMALL

  {
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & 8u, 0u, 0u, 1u), 0u);
    const uint64 in_mv = v_u32_sel_less_u32_b(lid, 56u, st_rot_l8_u32(mv, lid), 0u);
    const uint64 stay = act & (1u - mv);
    val   = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_l8_u32(val,   lid), val);
    idx   = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_l8_u32(idx,   lid), idx);
    delta = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_l8_u32(delta, lid), delta);
    act   = in_mv | stay;
  }
  {
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & 16u, 0u, 0u, 1u), 0u);
    const uint64 in_mv = v_u32_sel_less_u32_b(lid, 48u, st_rot_l16_u32(mv), 0u);
    const uint64 stay = act & (1u - mv);
    val   = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_l16_u32(val),   val);
    idx   = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_l16_u32(idx),   idx);
    delta = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_l16_u32(delta), delta);
    act   = in_mv | stay;
  }
  {
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & 32u, 0u, 0u, 1u), 0u);
    const uint64 in_mv = v_u32_sel_less_u32_b(lid, 32u, st_rot_r32_u32(mv), 0u);
    val = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_r32_u32(val), val);
    idx = v_u32_sel_eq_u32_b(in_mv, 1u, st_rot_r32_u32(idx), idx);
  }

  return (StPacked64){val, idx, cnt};
}

// Prune `n_vecs` vectors (`n_vecs * 64` slots in `buf_val`, `buf_idx`) down to exact top-`k`
// valid entries packed into `buf_val[0..n_keep-1]` / `buf_idx[0..n_keep-1]`, with remaining
// lanes set to `(-inf, -1)`. Updates `*thresh_k_io` to the exact k-th descending key (or
// 0xffffffffu if fewer than k valid entries exist).
// Precondition: valid entries (idx >= 0) across buf[0..n_vecs-1] are in strictly ascending
// logical column order; k in [1, 1024]; n_keep == (k + 63) >> 6; n_vecs <= ST_MAX_BUF_VECS.
static inline uint64 st_vlm_prune_topk(
    uint64 buf_val[ST_MAX_BUF_VECS],
    uint64 buf_idx[ST_MAX_BUF_VECS],
    int n_vecs,
    int k,
    int n_keep,
    uint64 tmp_val[ST_MAX_K_VECS],
    uint64 tmp_idx[ST_MAX_K_VECS],
    uint64 lid,
    uchar256 mr1, uchar256 mr2, uchar256 mr4,
    uchar256 ml1, uchar256 ml2, uchar256 ml4) {
  // Pass 0: [min_key, max_key] over all n_vecs vectors.
  uint64 min_k = (uint64)0xffffffffu;
  uint64 max_k = (uint64)0x00000000u;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < n_vecs; ++v) {
    const uint64 key = st_encode_f32_desc_u32(buf_val[v], (int64)buf_idx[v]);
    min_k = v_u32_min_b(min_k, key);
    max_k = v_u32_max_b(max_k, key);
  }
  uint64 lo_u = (uint64)v_i32_reduce_nolut_min((int64)(min_k ^ 0x80000000u)) ^ 0x80000000u;
  uint64 hi_u = (uint64)v_i32_reduce_nolut_max((int64)(max_k ^ 0x80000000u)) ^ 0x80000000u;

  // Pass 1: 16-step 4-way (3-pivot, 2 bits/step) exact radix search over [lo_u, hi_u].
  int64 lt_lo_cnt = 0;
  for (int step = 0; step < 16; ++step) {
    const uint64 span = hi_u - lo_u;
    const uint64 q1 = span >> 2u;
    const uint64 q2 = span >> 1u;
    const uint64 q3 = q2 + q1 + v_u32_sel_eq_u32_b(span & 3u, 3u, 1u, 0u);
    const uint64 m1 = lo_u + q1;
    const uint64 m2 = lo_u + q2;
    const uint64 m3 = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_min_b(hi_u - 1u, lo_u + q3));

    int64 c1 = 0, c2 = 0, c3 = 0;
    #pragma clang loop unroll(disable)
    for (int v = 0; v < n_vecs; ++v) {
      const uint64 key = st_encode_f32_desc_u32(buf_val[v], (int64)buf_idx[v]);
      c1 += v_i32_sel_leq_u32_b(key, m1, 1, 0);
      c2 += v_i32_sel_leq_u32_b(key, m2, 1, 0);
      c3 += v_i32_sel_leq_u32_b(key, m3, 1, 0);
    }
    const int64 t1 = v_i32_reduce_nolut_add(c1);
    const int64 t2 = v_i32_reduce_nolut_add(c2);
    const int64 t3 = v_i32_reduce_nolut_add(c3);

    const int64 ge1 = v_i32_sel_geq_i32_b(t1, k, 1, 0);
    const int64 ge2 = v_i32_sel_geq_i32_b(t2, k, 1, 0);
    const int64 ge3 = v_i32_sel_geq_i32_b(t3, k, 1, 0);

    const uint64 nhi = v_u32_sel_eq_i32_b(ge1, 1, m1,
                         v_u32_sel_eq_i32_b(ge2, 1, m2,
                           v_u32_sel_eq_i32_b(ge3, 1, m3, hi_u)));
    const uint64 nlo = v_u32_sel_eq_i32_b(ge3, 0, m3 + 1u,
                         v_u32_sel_eq_i32_b(ge2, 0, m2 + 1u,
                           v_u32_sel_eq_i32_b(ge1, 0, m1 + 1u, lo_u)));
    const int64 nlt = v_i32_sel_eq_i32_b(ge3, 0, t3,
                        v_i32_sel_eq_i32_b(ge2, 0, t2,
                          v_i32_sel_eq_i32_b(ge1, 0, t1, lt_lo_cnt)));

    lo_u = v_u32_sel_eq_u32_b(span, 0u, lo_u, v_u32_min_b(nhi, nlo));
    hi_u = v_u32_sel_eq_u32_b(span, 0u, hi_u, nhi);
    lt_lo_cnt = v_i32_sel_eq_u32_b(span, 0u, lt_lo_cnt, nlt);
  }

  const uint64 pivot_k = hi_u;
  const int64 tie_quota = (int64)k - lt_lo_cnt;

  // Pass 2: Exact smallest-position tie cutoff (valid entries are in ascending column order).
  int64 sub_run = 0;
  int64 tie_found = 0;
  int64 tie_base = 0;
  int64 tie_prev = 0;
  int64 tie_vec = 0;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < n_vecs; ++v) {
    const uint64 key = st_encode_f32_desc_u32(buf_val[v], (int64)buf_idx[v]);
    const int64 eq = v_i32_sel_eq_u32_b(key, pivot_k, 1, 0);
    const int64 cnt = v_i32_reduce_nolut_add(eq);
    const int64 nxt = sub_run + cnt;
    const int64 hit = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(nxt, tie_quota, 1, 0), 0);
    tie_base  = v_i32_sel_eq_i32_b(hit, 1, v << 6, tie_base);
    tie_prev  = v_i32_sel_eq_i32_b(hit, 1, sub_run, tie_prev);
    tie_vec   = v_i32_sel_eq_i32_b(hit, 1, eq, tie_vec);
    tie_found = v_i32_sel_eq_i32_b(hit, 1, 1, tie_found);
    sub_run = nxt;
  }

  int64 l0 = 0, l1 = 63;
  for (int b = 0; b < 6; ++b) {
    const int64 mid = (l0 + l1) >> 1;
    const int64 pref = v_i32_reduce_nolut_add(v_i32_sel_leq_i32_b((int64)lid, mid, tie_vec, 0));
    const int64 cum = tie_prev + pref;
    l1 = v_i32_sel_geq_i32_b(cum, tie_quota, mid, l1);
    l0 = v_i32_sel_less_i32_b(cum, tie_quota, mid + 1, l0);
  }
  const uint64 cutoff_pos = (uint64)v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, n_vecs << 6);

  // Pass 3: Stable left-pack of ONLY valid kept entries (idx >= 0) into tmp_val / tmp_idx.
  // Output bank is pre-filled with (-inf, -1), so < k valid entries stay packed at [0..m-1]
  // with zero interleaved -1 holes!
  const uint64 neg_inf_bits = (uint64)0xff800000u;
  const uint64 neg_one_bits = (uint64)0xffffffffu;
  for (int bi = 0; bi < n_keep; ++bi) {
    tmp_val[bi] = neg_inf_bits;
    tmp_idx[bi] = neg_one_bits;
  }
  uint64 out_pos = 0u;

  #pragma clang loop unroll(disable)
  for (int v = 0; v < n_vecs; ++v) {
    const uint64 raw = buf_val[v];
    const uint64 idx = buf_idx[v];
    const uint64 key = st_encode_f32_desc_u32(raw, (int64)idx);
    const uint64 pos = lid + (unsigned)(v << 6);
    const uint64 keep = v_u32_sel_less_u32_b(
        key, pivot_k, 1u,
        v_u32_sel_eq_u32_b(key, pivot_k, v_u32_sel_leq_u32_b(pos, cutoff_pos, 1u, 0u), 0u));
    const uint64 sel = v_u32_sel_geq_i32_b((int64)idx, 0, keep, 0u);
    const StPacked64 pk = st_left_pack_64(raw, idx, sel, lid, mr1, mr2, mr4, ml1, ml2, ml4);

    const uint64 fill = out_pos & 63u;
    const uint64 b0 = out_pos >> 6u;
    const uint64 b1 = b0 + 1u;
    const uint64 end_fill = fill + pk.cnt;
    const uint64 rv = st_rot_right_var_u32(pk.val, fill, lid);
    const uint64 ri = st_rot_right_var_u32(pk.idx, fill, lid);
    const uint64 in_b0 = v_u32_sel_geq_u32_b(lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u);
    const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u);
    #pragma clang loop unroll(disable)
    for (int bi = 0; bi < n_keep; ++bi) {
      const uint64 m = v_u32_sel_eq_u32_b(b0, (unsigned)bi, in_b0,
                                          v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u));
      tmp_val[bi] = v_u32_sel_eq_u32_b(m, 1u, rv, tmp_val[bi]);
      tmp_idx[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, tmp_idx[bi]);
    }
    out_pos = out_pos + pk.cnt;
  }

  #pragma clang loop unroll(disable)
  for (int bi = 0; bi < n_keep; ++bi) {
    buf_val[bi] = tmp_val[bi];
    buf_idx[bi] = tmp_idx[bi];
  }
  return pivot_k;
}

#endif  // GAUDI_KERNELS_TOPK_STREAM_VLM_H_
