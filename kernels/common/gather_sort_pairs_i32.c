// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 2D Indexed Gather + In-VLM Ascending-Key Bitonic Sort (k <= 2048):
//   keys     : {in_width, batch} INT32 (sort key per candidate; values >= invalid_key -> invalid)
//   vals     : {in_width, batch} INT32 (payload value per candidate)
//   picks    : {k, batch} INT32 (optional indices in [0, in_width), < 0 -> invalid; dummy if has_picks == 0)
//   out_vals : {k, batch} INT32 (sorted values ascending by key, invalid -1 at tail)
//   out_keys : {k, batch} INT32 (optional when emit_keys != 0, INT_MAX at tail)
//
// Zero HBM scratch, zero SFU LUTs (24 KiB VLM for k <= 2048).
// Deterministic tie-breaking by original pick position j in [0, k).
#define ST_MAX_K_VECS 32
#include "topk_stream_vlm.h"

static inline uint64 gsp_permute(uint64 v, unsigned dist,
                                 uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  if (dist == 32u) return st_rot_r32_u32(v);
  if (dist == 16u) {
    return (uint64)v_f32_mov_dual_group_all_b(
        (float64)v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  }
  if (dist == 8u) {
    const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    return (uint64)v_f32_mov_group_b((float64)v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
  }
  if (dist == 4u) return st_shuf8_u32(v, mx4);
  if (dist == 2u) return st_shuf8_u32(v, mx2);
  return st_shuf8_u32(v, mx1);
}

void main(tensor keys, tensor vals, tensor picks, tensor out_vals, tensor out_keys,
          int batch, int in_width, int k, int has_picks, int emit_keys, int invalid_key) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  // Mode has_picks == 2: 24-core 2D {ceil(k/64), batch} parallel gather into SRAM (out_keys, out_vals).
  if (has_picks == 2) {
    const int n_cb = (k + 63) >> 6;
    const int c_beg = beg[0];
    const int c_end = s_i32_min(end[0], n_cb);
    const int b_beg = beg[1];
    const int b_end = s_i32_min(end[1], batch);
    if (c_beg >= c_end || b_beg >= b_end) return;
    const uint64 lid = read_lane_id_4b_b();
    const int64 inv_v = (int64)invalid_key;
    const int64 neg1_v = (int64)(-1);
    for (int b = b_beg; b < b_end; ++b) {
      for (int cb = c_beg; cb < c_end; ++cb) {
        const int j0 = cb << 6;
        const int rem = s_i32_min(64, k - j0);
        int64 kv = inv_v;
        int64 vv = neg1_v;
        #pragma clang loop unroll(disable)
        for (int o = 0; o < rem; ++o) {
          const int p = s_i32_ld_g(gen_addr((int5){j0 + o, b, 0, 0, 0}, picks));
          if (p >= 0 && p < in_width) {
            const int rk = s_i32_ld_g(gen_addr((int5){p, b, 0, 0, 0}, keys));
            if (rk < invalid_key) {
              const int rv = s_i32_ld_g(gen_addr((int5){p, b, 0, 0, 0}, vals));
              kv = v_i32_sel_eq_u32_b(lid, (unsigned)o, (int64)rk, kv);
              vv = v_i32_sel_eq_u32_b(lid, (unsigned)o, (int64)rv, vv);
            }
          }
        }
        if (rem == 64) {
          v_i32_st_tnsr((int5){j0, b, 0, 0, 0}, out_keys, kv);
          v_i32_st_tnsr((int5){j0, b, 0, 0, 0}, out_vals, vv);
        } else {
          const char cnt = (char)(rem - 1);
          v_i32_st_tnsr_partial((int5){j0, b, 0, 0, 0}, out_keys, kv, cnt, 0);
          v_i32_st_tnsr_partial((int5){j0, b, 0, 0, 0}, out_vals, vv, cnt, 0);
        }
      }
    }
    return;
  }

  const int b_beg = beg[0];
  const int b_end = s_i32_min(end[0], batch);
  if (b_beg >= b_end || k <= 0) return;

  const uint64 lid = read_lane_id_4b_b();
  const uint64 lg = lid & 7u;
  const uchar256 mx1 = (uchar256)((128u + (lg ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (lg ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (lg ^ 4u)) * 0x01010101u);

  const int k_vecs = (k + 63) >> 6;
  int p2_vecs = 1;
  while (p2_vecs < k_vecs) p2_vecs <<= 1;

  // 24 KiB VLM: ascending signed int32 key encoded as unsigned (key ^ 0x80000000u),
  // tie-broken by original position pos_vlm, carrying payload val_vlm.
  uint64 key_vlm[ST_MAX_K_VECS];
  uint64 pos_vlm[ST_MAX_K_VECS];
  uint64 val_vlm[ST_MAX_K_VECS];

  const uint64 max_u32 = (uint64)0xffffffffu;  // encodes INT_MAX (0x7fffffff ^ 0x80000000)
  const uint64 neg1_u32 = (uint64)0xffffffffu;

  for (int b = b_beg; b < b_end; ++b) {
    // 1. Gather (key, val) for j in [0, k), padding [k, p2_vecs*64) with (INT_MAX, -1).
    for (int v = 0; v < k_vecs; ++v) {
      const int j0 = v << 6;
      const int rem = s_i32_min(64, k - j0);
      uint64 kv = max_u32;
      uint64 vv = neg1_u32;
      if (has_picks == 0) {
        const int n_in = s_i32_min(rem, s_i32_max(0, in_width - j0));
        if (n_in > 0) {
          const int64 rk = (n_in == 64)
              ? v_i32_ld_tnsr_b((int5){j0, b, 0, 0, 0}, keys)
              : v_i32_ld_tnsr_partial_b((int5){j0, b, 0, 0, 0}, keys, (char)(n_in - 1), 0);
          const int64 rv = (n_in == 64)
              ? v_i32_ld_tnsr_b((int5){j0, b, 0, 0, 0}, vals)
              : v_i32_ld_tnsr_partial_b((int5){j0, b, 0, 0, 0}, vals, (char)(n_in - 1), 0);
          const uint64 ok = v_u32_sel_less_u32_b(
              lid, (unsigned)n_in,
              (uint64)v_i32_sel_less_i32_b(rk, invalid_key, 1, 0), 0u);
          kv = v_u32_sel_eq_u32_b(ok, 1u, (uint64)rk ^ 0x80000000u, max_u32);
          vv = v_u32_sel_eq_u32_b(ok, 1u, (uint64)rv, neg1_u32);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int o = 0; o < rem; ++o) {
          const int p = s_i32_ld_g(gen_addr((int5){j0 + o, b, 0, 0, 0}, picks));
          if (p >= 0 && p < in_width) {
            const int rk = s_i32_ld_g(gen_addr((int5){p, b, 0, 0, 0}, keys));
            if (rk < invalid_key) {
              const int rv = s_i32_ld_g(gen_addr((int5){p, b, 0, 0, 0}, vals));
              kv = v_u32_sel_eq_u32_b(lid, (unsigned)o, (unsigned)rk ^ 0x80000000u, kv);
              vv = v_u32_sel_eq_u32_b(lid, (unsigned)o, (unsigned)rv, vv);
            }
          }
        }
      }
      key_vlm[v] = kv;
      pos_vlm[v] = lid + (unsigned)j0;
      val_vlm[v] = vv;
    }
    for (int v = k_vecs; v < p2_vecs; ++v) {
      key_vlm[v] = max_u32;
      pos_vlm[v] = lid + ((unsigned)v << 6u);
      val_vlm[v] = neg1_u32;
    }

    // 2. Pure-VRF/VLM ascending bitonic sort over p2_vecs * 64 elements.
    const unsigned total_n = (unsigned)(p2_vecs << 6);
    for (unsigned sz = 2u; sz <= total_n; sz <<= 1u) {
      for (unsigned d = sz >> 1u; d >= 1u; d >>= 1u) {
        if (d >= 64u) {
          const int dv = (int)(d >> 6u);
          #pragma clang loop unroll(disable)
          for (int v = 0; v < p2_vecs; ++v) {
            if ((v & dv) != 0) continue;
            const int vh = v | dv;
            const unsigned desc = (((unsigned)v << 6u) & sz) != 0u ? 1u : 0u;
            const uint64 ak = key_vlm[v], bk = key_vlm[vh];
            const uint64 ap = pos_vlm[v], bp = pos_vlm[vh];
            const uint64 av = val_vlm[v], bv = val_vlm[vh];
            const uint64 a_lt_b = v_u32_sel_less_u32_b(
                ak, bk, 1u,
                v_u32_sel_eq_u32_b(ak, bk, v_u32_sel_less_u32_b(ap, bp, 1u, 0u), 0u));
            const uint64 lo_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, ak, bk);
            const uint64 hi_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, bk, ak);
            const uint64 lo_p = v_u32_sel_eq_u32_b(a_lt_b, 1u, ap, bp);
            const uint64 hi_p = v_u32_sel_eq_u32_b(a_lt_b, 1u, bp, ap);
            const uint64 lo_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, av, bv);
            const uint64 hi_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, bv, av);
            if (desc == 0u) {
              key_vlm[v] = lo_k; pos_vlm[v] = lo_p; val_vlm[v] = lo_v;
              key_vlm[vh] = hi_k; pos_vlm[vh] = hi_p; val_vlm[vh] = hi_v;
            } else {
              key_vlm[v] = hi_k; pos_vlm[v] = hi_p; val_vlm[v] = hi_v;
              key_vlm[vh] = lo_k; pos_vlm[vh] = lo_p; val_vlm[vh] = lo_v;
            }
          }
        } else {
          const uint64 hi_lane = v_u32_sel_eq_u32_b(lid & d, 0u, 0u, 1u);
          #pragma clang loop unroll(disable)
          for (int v = 0; v < p2_vecs; ++v) {
            const uint64 g = lid + ((unsigned)v << 6u);
            const uint64 desc = v_u32_sel_eq_u32_b(g & sz, 0u, 0u, 1u);
            const uint64 take_hi = desc ^ hi_lane;
            const uint64 ak = key_vlm[v], ap = pos_vlm[v], av = val_vlm[v];
            const uint64 bk = gsp_permute(ak, d, mx1, mx2, mx4);
            const uint64 bp = gsp_permute(ap, d, mx1, mx2, mx4);
            const uint64 bv = gsp_permute(av, d, mx1, mx2, mx4);
            const uint64 a_lt_b = v_u32_sel_less_u32_b(
                ak, bk, 1u,
                v_u32_sel_eq_u32_b(ak, bk, v_u32_sel_less_u32_b(ap, bp, 1u, 0u), 0u));
            const uint64 lo_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, ak, bk);
            const uint64 hi_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, bk, ak);
            const uint64 lo_p = v_u32_sel_eq_u32_b(a_lt_b, 1u, ap, bp);
            const uint64 hi_p = v_u32_sel_eq_u32_b(a_lt_b, 1u, bp, ap);
            const uint64 lo_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, av, bv);
            const uint64 hi_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, bv, av);
            key_vlm[v] = v_u32_sel_eq_u32_b(take_hi, 1u, hi_k, lo_k);
            pos_vlm[v] = v_u32_sel_eq_u32_b(take_hi, 1u, hi_p, lo_p);
            val_vlm[v] = v_u32_sel_eq_u32_b(take_hi, 1u, hi_v, lo_v);
          }
        }
      }
    }

    // 3. Store sorted out_vals (and optional out_keys).
    for (int v = 0; v < k_vecs; ++v) {
      const int j0 = v << 6;
      const int rem = s_i32_min(64, k - j0);
      if (rem == 64) {
        v_u32_st_tnsr((int5){j0, b, 0, 0, 0}, out_vals, val_vlm[v]);
        if (emit_keys != 0) {
          v_u32_st_tnsr((int5){j0, b, 0, 0, 0}, out_keys, key_vlm[v] ^ 0x80000000u);
        }
      } else {
        const char cnt = (char)(rem - 1);
        v_u32_st_tnsr_partial((int5){j0, b, 0, 0, 0}, out_vals, val_vlm[v], cnt, 0);
        if (emit_keys != 0) {
          v_u32_st_tnsr_partial((int5){j0, b, 0, 0, 0}, out_keys, key_vlm[v] ^ 0x80000000u, cnt, 0);
        }
      }
    }
  }
}
