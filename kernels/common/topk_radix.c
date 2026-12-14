// SPDX-License-Identifier: Apache-2.0
// 24-core 0-SRAM Pure-VPU Multi-Split Radix-Select Top-K (sorted == false, k <= 512):
//   input       : {cols, rows} FP32 or BF16
//   out_values  : {k, rows}    FP32 or BF16 (exact original bit patterns preserved, incl. -0.0)
//   out_indices : {k, rows}    INT32        (exact smallest-index tie-breaking, ascending col order)
//
// Properties:
//   - 0 SFU LUTs -> full 64 KiB per-core VLM unlocked (caches encoded keys up to cols=12288!).
//   - 0 SRAM bytes, 0 VRF->SRF transfers, 1 single TPC launch.
//   - Pass 1: 2x-unrolled 4-way (3-pivot, 2 bits/pass) search over [min_key, max_key].
//   - Pass 2: Single-pass exact smallest-index tie cutoff `cutoff_tie_idx`.
//   - Pass 3: 6-step Pure-VRF Nassimi-Sahni Monotonic Concentrator + 64-lane barrel rotate
//             into VLM output bank -> coalesced 256B stores.
#include "tpc_math_safe.h"

#define TOPK_RADIX_VLM_VECS 192  // 192 * 64 = 12288 elements = 48 KiB (out of 64 KiB 0-LUT VLM)

static inline uint64 encode_key_u32(uint64 raw, unsigned flip, int bf16) {
  const uint64 mag = raw & 0x7fffffffu;
  const uint64 bits = v_u32_sel_eq_u32_b(mag, 0u, (uint64)0u, raw);
  uint64 key = bits ^ ((0u - (bits >> 31u)) | 0x80000000u);
  // Matches topk.c & PyTorch: NaN -> 0xffffffff ^ flip (first when largest=1, last when largest=0).
  key = v_u32_sel_less_u32_b(mag, 0x7f800001u, key, 0xffffffffu) ^ flip;
  return bf16 ? (key >> 16u) : key;
}

static inline uint64 load_raw_u32_full(tensor input, int c, int r, int bf16) {
  const int5 pos = {c, r, 0, 0, 0};
  return bf16
      ? ((uint64)v_u16_ld_tnsr_b(pos, input, SW_UNPACK | SW_UNPCK_16_TO_32, 0, 1) << 16u)
      : v_u32_ld_tnsr_b(pos, input);
}

static inline uint64 load_raw_u32_tail(tensor input, int c, int r, int rem, int bf16) {
  const int5 pos = {c, r, 0, 0, 0};
  if (bf16) {
    return (uint64)v_u16_ld_tnsr_b(pos, input, SW_UNPACK | SW_UNPCK_16_TO_32, 0, 1) << 16u;
  }
  return v_u32_ld_tnsr_partial_b(pos, input, (char)(rem - 1), 0);
}

// --- 64-lane Pure-VRF Shift / Rotate Primitives ---
static inline uint64 shuf8_u32(uint64 v, uchar256 mask) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const float64 fv = (float64)v;
  const float64 sw = v_f32_mov_group_b(fv, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  const float64 g0 = v_f32_shuffle_b(fv, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return (uint64)v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | all_dg, g0);
}

static inline uint64 rot_r32_u32(uint64 v) {
  return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 rot_r16_u32(uint64 v) {
  return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 3, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 rot_l16_u32(uint64 v) {
  return (uint64)v_f32_mov_dual_group_all_b((float64)v, 0xffffffff, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 rot_r8_u32(uint64 v, uint64 lid) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const uint64 sw = (uint64)v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  return v_u32_sel_eq_u32_b(lid & 8u, 0u, rot_r16_u32(sw), sw);
}

static inline uint64 rot_l8_u32(uint64 v, uint64 lid) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const uint64 sw = (uint64)v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  return v_u32_sel_eq_u32_b(lid & 8u, 0u, sw, rot_l16_u32(sw));
}

static inline uint64 shr_small_u32(uint64 v, unsigned d, uint64 lid, uchar256 mask) {
  const uint64 a = shuf8_u32(v, mask);
  const uint64 b = shuf8_u32(rot_r8_u32(v, lid), mask);
  const uint64 rot = v_u32_sel_less_u32_b(lid & 7u, d, b, a);
  return v_u32_sel_geq_u32_b(lid, d, rot, 0u);
}

static inline uint64 shl_small_u32(uint64 v, unsigned d, uint64 lid, uchar256 mask) {
  const uint64 a = shuf8_u32(v, mask);
  const uint64 b = shuf8_u32(rot_l8_u32(v, lid), mask);
  const uint64 rot = v_u32_sel_geq_u32_b(lid & 7u, 8u - d, b, a);
  return v_u32_sel_less_u32_b(lid, 64u - d, rot, 0u);
}

static inline uint64 bcast_lane63_u32(uint64 v) {
  const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
  const float64 sw = v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | all_dg, 0);
  const uchar256 m7 = (uchar256)((128u + 7u) * 0x01010101u);
  const float64 b0 = v_f32_shuffle_b(sw, m7, 0, 0);
  const float64 both = v_f32_mov_group_b(b0, 0xffffffff, SW_GROUP1_EN | all_dg, b0);
  return (uint64)v_f32_mov_dual_group_all_b(both, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 rot_right_var_u32(uint64 v, uint64 r, uint64 lid) {
  const uint64 r7 = r & 7u;
  const uint64 src = (lid - r7) & 7u;
  const uchar256 mask = (uchar256)((128u + src) * 0x01010101u);
  const uint64 a = shuf8_u32(v, mask);
  const uint64 b = shuf8_u32(rot_r8_u32(v, lid), mask);
  uint64 res = v_u32_sel_less_u32_b(lid & 7u, r7, b, a);
  res = v_u32_sel_eq_u32_b(r & 8u, 0u, res, rot_r8_u32(res, lid));
  res = v_u32_sel_eq_u32_b(r & 16u, 0u, res, rot_r16_u32(res));
  res = v_u32_sel_eq_u32_b(r & 32u, 0u, res, rot_r32_u32(res));
  return res;
}

typedef struct {
  uint64 val;
  uint64 idx;
  uint64 cnt;
} Packed64;

static inline Packed64 left_pack_64(uint64 val, uint64 idx, uint64 sel, uint64 lid,
                                    uchar256 mr1, uchar256 mr2, uchar256 mr4,
                                    uchar256 ml1, uchar256 ml2, uchar256 ml4) {
  uint64 ps = sel;
  ps = ps + shr_small_u32(ps, 1u, lid, mr1);
  ps = ps + shr_small_u32(ps, 2u, lid, mr2);
  ps = ps + shr_small_u32(ps, 4u, lid, mr4);
  ps = ps + v_u32_sel_geq_u32_b(lid, 8u, rot_r8_u32(ps, lid), 0u);
  ps = ps + v_u32_sel_geq_u32_b(lid, 16u, rot_r16_u32(ps), 0u);
  ps = ps + v_u32_sel_geq_u32_b(lid, 32u, rot_r32_u32(ps), 0u);

  const uint64 cnt = bcast_lane63_u32(ps);
  const uint64 rank = ps - sel;
  uint64 delta = lid - rank;
  uint64 act = sel;

  #define CONC_STEP_SMALL(D, ML) do { \
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & (D), 0u, 0u, 1u), 0u); \
    const uint64 in_mv = shl_small_u32(mv, (D), lid, (ML)); \
    const uint64 stay = act & (1u - mv); \
    val   = v_u32_sel_eq_u32_b(in_mv, 1u, shl_small_u32(val,   (D), lid, (ML)), val); \
    idx   = v_u32_sel_eq_u32_b(in_mv, 1u, shl_small_u32(idx,   (D), lid, (ML)), idx); \
    delta = v_u32_sel_eq_u32_b(in_mv, 1u, shl_small_u32(delta, (D), lid, (ML)), delta); \
    act   = in_mv | stay; \
  } while (0)

  CONC_STEP_SMALL(1u, ml1);
  CONC_STEP_SMALL(2u, ml2);
  CONC_STEP_SMALL(4u, ml4);
  #undef CONC_STEP_SMALL

  {
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & 8u, 0u, 0u, 1u), 0u);
    const uint64 in_mv = v_u32_sel_less_u32_b(lid, 56u, rot_l8_u32(mv, lid), 0u);
    const uint64 stay = act & (1u - mv);
    val   = v_u32_sel_eq_u32_b(in_mv, 1u, rot_l8_u32(val,   lid), val);
    idx   = v_u32_sel_eq_u32_b(in_mv, 1u, rot_l8_u32(idx,   lid), idx);
    delta = v_u32_sel_eq_u32_b(in_mv, 1u, rot_l8_u32(delta, lid), delta);
    act   = in_mv | stay;
  }
  {
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & 16u, 0u, 0u, 1u), 0u);
    const uint64 in_mv = v_u32_sel_less_u32_b(lid, 48u, rot_l16_u32(mv), 0u);
    const uint64 stay = act & (1u - mv);
    val   = v_u32_sel_eq_u32_b(in_mv, 1u, rot_l16_u32(val),   val);
    idx   = v_u32_sel_eq_u32_b(in_mv, 1u, rot_l16_u32(idx),   idx);
    delta = v_u32_sel_eq_u32_b(in_mv, 1u, rot_l16_u32(delta), delta);
    act   = in_mv | stay;
  }
  {
    const uint64 mv = v_u32_sel_eq_u32_b(act, 1u, v_u32_sel_eq_u32_b(delta & 32u, 0u, 0u, 1u), 0u);
    const uint64 in_mv = v_u32_sel_less_u32_b(lid, 32u, rot_r32_u32(mv), 0u);
    val = v_u32_sel_eq_u32_b(in_mv, 1u, rot_r32_u32(val), val);
    idx = v_u32_sel_eq_u32_b(in_mv, 1u, rot_r32_u32(idx), idx);
  }

  return (Packed64){val, idx, cnt};
}

static inline void store_out_vec(tensor out_val, tensor out_idx, int c, int r, int k,
                                 uint64 val_u32, uint64 idx_u32, int bf16) {
  if (c >= k) return;
  const int rem = s_i32_min(64, k - c);
  const int5 pos = {c, r, 0, 0, 0};
  if (bf16) {
    v_u32_st_tnsr(pos, out_val, val_u32 >> 16u, SW_PACK | SW_PCK_32_TO_16);
  } else if (rem == 64) {
    v_u32_st_tnsr(pos, out_val, val_u32);
  } else {
    v_u32_st_tnsr_partial(pos, out_val, val_u32, (char)(rem - 1), 0);
  }
  if (rem == 64) {
    v_u32_st_tnsr(pos, out_idx, idx_u32);
  } else {
    v_u32_st_tnsr_partial(pos, out_idx, idx_u32, (char)(rem - 1), 0);
  }
}

void main(tensor input, tensor out_values, tensor out_indices,
          int rows, int cols, int k, unsigned flip, int bf16) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], rows);

  const uint64 lid = read_lane_id_4b_b();
  const int full_end = cols & ~63;
  const int full_end2 = cols & ~127;
  const int tail_rem = cols - full_end;
  const int use_vlm = (cols <= TOPK_RADIX_VLM_VECS * 64);
  const int n_banks = (k + 63) >> 6;

  uint64 ord_vlm[TOPK_RADIX_VLM_VECS];  // 48 KiB VLM (caches encoded keys up to cols=12288)
  uint64 ov_vlm[8];                     //  2 KiB VLM (clean output value bank, 0 VRF pressure)
  uint64 oi_vlm[8];                     //  2 KiB VLM (clean output index bank, 0 VRF pressure)

  for (int r = beg[0]; r < r_end; ++r) {
    // -------------------------------------------------------------------------
    // Pass 0: Compute [min_key, max_key] (and populate ord_vlm if cols <= 12288).
    // -------------------------------------------------------------------------
    uint64 min_k = (uint64)0xffffffffu;
    uint64 max_k = (uint64)0x00000000u;
    int vi = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < full_end2; c += 128) {
      const uint64 k0 = encode_key_u32(load_raw_u32_full(input, c,      r, bf16), flip, bf16);
      const uint64 k1 = encode_key_u32(load_raw_u32_full(input, c + 64, r, bf16), flip, bf16);
      min_k = v_u32_min_b(min_k, v_u32_min_b(k0, k1));
      max_k = v_u32_max_b(max_k, v_u32_max_b(k0, k1));
      if (use_vlm) { ord_vlm[vi] = k0; ord_vlm[vi + 1] = k1; vi += 2; }
    }
    if (full_end > full_end2) {
      const uint64 k0 = encode_key_u32(load_raw_u32_full(input, full_end2, r, bf16), flip, bf16);
      min_k = v_u32_min_b(min_k, k0);
      max_k = v_u32_max_b(max_k, k0);
      if (use_vlm) { ord_vlm[vi++] = k0; }
    }
    if (tail_rem > 0) {
      const uint64 key = encode_key_u32(load_raw_u32_tail(input, full_end, r, tail_rem, bf16), flip, bf16);
      min_k = v_u32_min_b(min_k, v_u32_sel_less_u32_b(lid, (unsigned)tail_rem, key, 0xffffffffu));
      max_k = v_u32_max_b(max_k, v_u32_sel_less_u32_b(lid, (unsigned)tail_rem, key, 0x00000000u));
      if (use_vlm) { ord_vlm[vi++] = key; }
    }
    uint64 lo_u = (uint64)v_i32_reduce_nolut_min((int64)(min_k ^ 0x80000000u)) ^ 0x80000000u;
    uint64 hi_u = (uint64)v_i32_reduce_nolut_max((int64)(max_k ^ 0x80000000u)) ^ 0x80000000u;

    // -------------------------------------------------------------------------
    // Pass 1: 2x-unrolled 4-way (3-pivot, 2 bits/pass) search over [lo_u, hi_u].
    // -------------------------------------------------------------------------
    int64 lt_lo_cnt = 0;
    const int n_steps = bf16 ? 8 : 16;
    const int full_vecs2 = full_end2 >> 6;
    for (int step = 0; step < n_steps; ++step) {
      const uint64 span = hi_u - lo_u;
      const uint64 q1 = span >> 2u;
      const uint64 q2 = span >> 1u;
      const uint64 q3 = q2 + q1 + v_u32_sel_eq_u32_b(span & 3u, 3u, 1u, 0u);
      const uint64 m1 = lo_u + q1;
      const uint64 m2 = lo_u + q2;
      const uint64 m3 = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_min_b(hi_u - 1u, lo_u + q3));

      int64 c1 = 0, c2 = 0, c3 = 0;
      if (use_vlm) {
        #pragma clang loop unroll(disable)
        for (int j = 0; j < full_vecs2; j += 2) {
          const uint64 k0 = ord_vlm[j];
          const uint64 k1 = ord_vlm[j + 1];
          c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0) + v_i32_sel_leq_u32_b(k1, m1, 1, 0);
          c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0) + v_i32_sel_leq_u32_b(k1, m2, 1, 0);
          c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0) + v_i32_sel_leq_u32_b(k1, m3, 1, 0);
        }
        int j = full_vecs2;
        if (full_end > full_end2) {
          const uint64 k0 = ord_vlm[j++];
          c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0);
          c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0);
          c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0);
        }
        if (tail_rem > 0) {
          const uint64 key = ord_vlm[j];
          c1 += v_i32_sel_less_u32_b(lid, (unsigned)tail_rem, v_i32_sel_leq_u32_b(key, m1, 1, 0), 0);
          c2 += v_i32_sel_less_u32_b(lid, (unsigned)tail_rem, v_i32_sel_leq_u32_b(key, m2, 1, 0), 0);
          c3 += v_i32_sel_less_u32_b(lid, (unsigned)tail_rem, v_i32_sel_leq_u32_b(key, m3, 1, 0), 0);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < full_end2; c += 128) {
          const uint64 k0 = encode_key_u32(load_raw_u32_full(input, c,      r, bf16), flip, bf16);
          const uint64 k1 = encode_key_u32(load_raw_u32_full(input, c + 64, r, bf16), flip, bf16);
          c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0) + v_i32_sel_leq_u32_b(k1, m1, 1, 0);
          c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0) + v_i32_sel_leq_u32_b(k1, m2, 1, 0);
          c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0) + v_i32_sel_leq_u32_b(k1, m3, 1, 0);
        }
        if (full_end > full_end2) {
          const uint64 k0 = encode_key_u32(load_raw_u32_full(input, full_end2, r, bf16), flip, bf16);
          c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0);
          c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0);
          c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0);
        }
        if (tail_rem > 0) {
          const uint64 key = encode_key_u32(load_raw_u32_tail(input, full_end, r, tail_rem, bf16), flip, bf16);
          c1 += v_i32_sel_less_u32_b(lid, (unsigned)tail_rem, v_i32_sel_leq_u32_b(key, m1, 1, 0), 0);
          c2 += v_i32_sel_less_u32_b(lid, (unsigned)tail_rem, v_i32_sel_leq_u32_b(key, m2, 1, 0), 0);
          c3 += v_i32_sel_less_u32_b(lid, (unsigned)tail_rem, v_i32_sel_leq_u32_b(key, m3, 1, 0), 0);
        }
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

    const uint64 thresh_k = hi_u;
    const int64 tie_quota = (int64)k - lt_lo_cnt;

    // -------------------------------------------------------------------------
    // Pass 2: Exact smallest-index tie cutoff `cutoff_tie_idx` (single scan).
    // -------------------------------------------------------------------------
    int64 sub_run = 0;
    int64 tie_found = 0;
    int64 tie_base = 0;
    int64 tie_prev = 0;
    int64 tie_vec = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < full_end; c += 64) {
      const uint64 key = use_vlm ? ord_vlm[c >> 6] : encode_key_u32(load_raw_u32_full(input, c, r, bf16), flip, bf16);
      const int64 eq = v_i32_sel_eq_u32_b(key, thresh_k, 1, 0);
      const int64 cnt = v_i32_reduce_nolut_add(eq);
      const int64 nxt = sub_run + cnt;
      const int64 hit = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(nxt, tie_quota, 1, 0), 0);
      tie_base = v_i32_sel_eq_i32_b(hit, 1, c, tie_base);
      tie_prev = v_i32_sel_eq_i32_b(hit, 1, sub_run, tie_prev);
      tie_vec  = v_i32_sel_eq_i32_b(hit, 1, eq, tie_vec);
      tie_found = v_i32_sel_eq_i32_b(hit, 1, 1, tie_found);
      sub_run = nxt;
    }
    if (tail_rem > 0) {
      const uint64 key = use_vlm ? ord_vlm[full_end >> 6]
                                 : encode_key_u32(load_raw_u32_tail(input, full_end, r, tail_rem, bf16), flip, bf16);
      const int64 eq = v_i32_sel_less_u32_b(lid, (unsigned)tail_rem,
                                            v_i32_sel_eq_u32_b(key, thresh_k, 1, 0), 0);
      const int64 cnt = v_i32_reduce_nolut_add(eq);
      const int64 nxt = sub_run + cnt;
      const int64 hit = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(nxt, tie_quota, 1, 0), 0);
      tie_base = v_i32_sel_eq_i32_b(hit, 1, full_end, tie_base);
      tie_prev = v_i32_sel_eq_i32_b(hit, 1, sub_run, tie_prev);
      tie_vec  = v_i32_sel_eq_i32_b(hit, 1, eq, tie_vec);
      tie_found = v_i32_sel_eq_i32_b(hit, 1, 1, tie_found);
    }

    int64 l0 = 0, l1 = 63;
    for (int b = 0; b < 6; ++b) {
      const int64 mid = (l0 + l1) >> 1;
      const int64 pref = v_i32_reduce_nolut_add(v_i32_sel_leq_i32_b((int64)lid, mid, tie_vec, 0));
      const int64 cum = tie_prev + pref;
      l1 = v_i32_sel_geq_i32_b(cum, tie_quota, mid, l1);
      l0 = v_i32_sel_less_i32_b(cum, tie_quota, mid + 1, l0);
    }
    const uint64 cutoff_tie_idx = (uint64)v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, cols);

    // -------------------------------------------------------------------------
    // Pass 3: Pure-VRF Monotonic Concentrator + Barrel Rotate into clean VLM output bank!
    // -------------------------------------------------------------------------
    const uchar256 mr1 = (uchar256)((128u + ((lid - 1u) & 7u)) * 0x01010101u);
    const uchar256 mr2 = (uchar256)((128u + ((lid - 2u) & 7u)) * 0x01010101u);
    const uchar256 mr4 = (uchar256)((128u + ((lid - 4u) & 7u)) * 0x01010101u);
    const uchar256 ml1 = (uchar256)((128u + ((lid + 1u) & 7u)) * 0x01010101u);
    const uchar256 ml2 = (uchar256)((128u + ((lid + 2u) & 7u)) * 0x01010101u);
    const uchar256 ml4 = (uchar256)((128u + ((lid + 4u) & 7u)) * 0x01010101u);

    for (int bi = 0; bi < n_banks; ++bi) {
      ov_vlm[bi] = (uint64)0u;
      oi_vlm[bi] = (uint64)0u;
    }
    uint64 out_pos = 0u;

    #define APPEND_PACKED(PK) do { \
      const uint64 fill = out_pos & 63u; \
      const uint64 b0 = out_pos >> 6u; \
      const uint64 b1 = b0 + 1u; \
      const uint64 end_fill = fill + (PK).cnt; \
      const uint64 rv = rot_right_var_u32((PK).val, fill, lid); \
      const uint64 ri = rot_right_var_u32((PK).idx, fill, lid); \
      const uint64 in_b0 = v_u32_sel_geq_u32_b(lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u); \
      const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u); \
      _Pragma("clang loop unroll(disable)") \
      for (int bi = 0; bi < n_banks; ++bi) { \
        const uint64 m = v_u32_sel_eq_u32_b(b0, (unsigned)bi, in_b0, \
                                            v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u)); \
        ov_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, rv, ov_vlm[bi]); \
        oi_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, oi_vlm[bi]); \
      } \
      out_pos = out_pos + (PK).cnt; \
    } while (0)

    #pragma clang loop unroll(disable)
    for (int c = 0; c < full_end; c += 64) {
      const uint64 raw = load_raw_u32_full(input, c, r, bf16);
      const uint64 key = use_vlm ? ord_vlm[c >> 6] : encode_key_u32(raw, flip, bf16);
      const uint64 col = lid + (unsigned)c;
      const uint64 sel = v_u32_sel_less_u32_b(
          key, thresh_k, 1u,
          v_u32_sel_eq_u32_b(key, thresh_k, v_u32_sel_leq_u32_b(col, cutoff_tie_idx, 1u, 0u), 0u));
      const Packed64 pk = left_pack_64(raw, col, sel, lid, mr1, mr2, mr4, ml1, ml2, ml4);
      APPEND_PACKED(pk);
    }
    if (tail_rem > 0) {
      const uint64 raw = load_raw_u32_tail(input, full_end, r, tail_rem, bf16);
      const uint64 key = use_vlm ? ord_vlm[full_end >> 6] : encode_key_u32(raw, flip, bf16);
      const uint64 col = lid + (unsigned)full_end;
      const uint64 sel_raw = v_u32_sel_less_u32_b(
          key, thresh_k, 1u,
          v_u32_sel_eq_u32_b(key, thresh_k, v_u32_sel_leq_u32_b(col, cutoff_tie_idx, 1u, 0u), 0u));
      const uint64 sel = v_u32_sel_less_u32_b(lid, (unsigned)tail_rem, sel_raw, 0u);
      const Packed64 pk = left_pack_64(raw, col, sel, lid, mr1, mr2, mr4, ml1, ml2, ml4);
      APPEND_PACKED(pk);
    }
    #undef APPEND_PACKED

    for (int bi = 0; bi < n_banks; ++bi) {
      store_out_vec(out_values, out_indices, bi << 6, r, k, ov_vlm[bi], oi_vlm[bi], bf16);
    }
  }
}
