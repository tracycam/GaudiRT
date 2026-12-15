// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Device-Dynamic-Length Per-Row Top-K (FP32 or BF16, k <= 2048):
//   input       : {max_cols, rows} FP32 or BF16 (BF16 when is_bf16 != 0)
//   row_lens    : {rows} INT32 (used when has_row_lens != 0; clamped to [0, max_cols])
//   out_vals    : {k_stride, num_splits, rows} FP32 or BF16 (skipped when emit_vals == 0 && num_splits == 1)
//   out_idx     : {k_stride, num_splits, rows} INT32 (-1 past valid count)
//
// Properties:
//   - Strictly O(row_len[r]): inspects ONLY columns [0, row_len[r]).
//   - Direct 1-pass 4-way (3-pivot, 2 bits/step) exact radix-select over [0, row_len[r]) with
//     32 KiB VLM key caching (ord_vlm[128] => up to 8,192 elements per split read once!).
//     Eliminates repeated buffered pruning on long rows (up to 100x fewer radix passes at 128K).
//   - Mathematical short-circuit when sorted == 0 && row_len <= k (zero radix-select).
//   - Optional `invalid_sentinel_mode != 0` (FP32 only): raw bit pattern 0xff800001u marks invalid
//     slots (idx = -1, val = -inf) while preserving valid -inf and canonical NaN (0x7fc00000).
//   - Optional exact descending value sort (`sorted != 0`, smallest-index tie-break, invalid last)
//     via 0-LUT in-VLM bitonic sort over <= 32 vectors (k <= 2048).

#define ST_MAX_K_VECS   32
#define ST_MAX_BUF_VECS 64
#include "topk_stream_vlm.h"

#define TDL_INVALID_SENTINEL 0xff800001u
#define TDL_ORD_VLM_VECS     128  // 32 KiB VLM (caches encoded keys up to 8,192 cols/split)

static inline uint64 tdl_load_raw_u32(tensor input, int c0, int r, int n_valid, int is_bf16) {
  const int5 pos = {c0, r, 0, 0, 0};
  if (is_bf16 != 0) {
    return (uint64)v_u16_ld_tnsr_b(pos, input, SW_UNPACK | SW_UNPCK_16_TO_32, 0, 1) << 16u;
  }
  if (n_valid == 64) {
    return v_u32_ld_tnsr_b(pos, input);
  }
  return v_u32_ld_tnsr_partial_b(pos, input, (char)(n_valid - 1), 0);
}

static inline uint64 tdl_encode_tile_key(tensor input, int c0, int r, int row_len,
                                         int is_bf16, int invalid_sentinel_mode,
                                         uint64 lid) {
  const int n_valid = s_i32_min(64, row_len - c0);
  const uint64 raw = tdl_load_raw_u32(input, c0, r, n_valid, is_bf16);
  uint64 ok = v_u32_sel_less_u32_b(lid, (unsigned)n_valid, 1u, 0u);
  if (invalid_sentinel_mode != 0) {
    ok = v_u32_sel_eq_u32_b(raw, TDL_INVALID_SENTINEL, 0u, ok);
  }
  const int64 idx_in = v_i32_sel_eq_u32_b(ok, 1u, 0, -1);
  return st_encode_f32_desc_u32(raw, idx_in);
}

static inline uint64 tdl_permute(uint64 v, unsigned dist,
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

static inline void tdl_bitonic_sort_vlm(
    uint64 key_vlm[TDL_ORD_VLM_VECS],
    uint64 idx_vlm[ST_MAX_K_VECS],
    uint64 val_vlm[ST_MAX_K_VECS],
    int p2_vecs,
    uint64 lid,
    uchar256 mx1, uchar256 mx2, uchar256 mx4) {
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
          const uint64 ak = key_vlm[v],  bk = key_vlm[vh];
          const uint64 ai = idx_vlm[v],  bi = idx_vlm[vh];
          const uint64 av = val_vlm[v],  bv = val_vlm[vh];
          const uint64 a_lt_b = v_u32_sel_less_u32_b(
              ak, bk, 1u,
              v_u32_sel_eq_u32_b(ak, bk, v_u32_sel_less_u32_b(ai, bi, 1u, 0u), 0u));
          const uint64 lo_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, ak, bk);
          const uint64 hi_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, bk, ak);
          const uint64 lo_i = v_u32_sel_eq_u32_b(a_lt_b, 1u, ai, bi);
          const uint64 hi_i = v_u32_sel_eq_u32_b(a_lt_b, 1u, bi, ai);
          const uint64 lo_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, av, bv);
          const uint64 hi_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, bv, av);
          if (desc == 0u) {
            key_vlm[v] = lo_k; idx_vlm[v] = lo_i; val_vlm[v] = lo_v;
            key_vlm[vh] = hi_k; idx_vlm[vh] = hi_i; val_vlm[vh] = hi_v;
          } else {
            key_vlm[v] = hi_k; idx_vlm[v] = hi_i; val_vlm[v] = hi_v;
            key_vlm[vh] = lo_k; idx_vlm[vh] = lo_i; val_vlm[vh] = lo_v;
          }
        }
      } else {
        const uint64 hi_lane = v_u32_sel_eq_u32_b(lid & d, 0u, 0u, 1u);
        #pragma clang loop unroll(disable)
        for (int v = 0; v < p2_vecs; ++v) {
          const uint64 g = lid + ((unsigned)v << 6u);
          const uint64 desc = v_u32_sel_eq_u32_b(g & sz, 0u, 0u, 1u);
          const uint64 take_hi = desc ^ hi_lane;
          const uint64 ak = key_vlm[v];
          const uint64 ai = idx_vlm[v];
          const uint64 av = val_vlm[v];
          const uint64 bk = tdl_permute(ak, d, mx1, mx2, mx4);
          const uint64 bi = tdl_permute(ai, d, mx1, mx2, mx4);
          const uint64 bv = tdl_permute(av, d, mx1, mx2, mx4);
          const uint64 a_lt_b = v_u32_sel_less_u32_b(
              ak, bk, 1u,
              v_u32_sel_eq_u32_b(ak, bk, v_u32_sel_less_u32_b(ai, bi, 1u, 0u), 0u));
          const uint64 lo_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, ak, bk);
          const uint64 hi_k = v_u32_sel_eq_u32_b(a_lt_b, 1u, bk, ak);
          const uint64 lo_i = v_u32_sel_eq_u32_b(a_lt_b, 1u, ai, bi);
          const uint64 hi_i = v_u32_sel_eq_u32_b(a_lt_b, 1u, bi, ai);
          const uint64 lo_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, av, bv);
          const uint64 hi_v = v_u32_sel_eq_u32_b(a_lt_b, 1u, bv, av);
          key_vlm[v] = v_u32_sel_eq_u32_b(take_hi, 1u, hi_k, lo_k);
          idx_vlm[v] = v_u32_sel_eq_u32_b(take_hi, 1u, hi_i, lo_i);
          val_vlm[v] = v_u32_sel_eq_u32_b(take_hi, 1u, hi_v, lo_v);
        }
      }
    }
  }
}

static inline void tdl_store_split_vec(tensor out_vals, tensor out_idx,
                                       int c, int s, int r, int k_out,
                                       uint64 val_u32, uint64 idx_u32,
                                       int is_bf16, int store_vals) {
  if (c >= k_out) return;
  const int rem = s_i32_min(64, k_out - c);
  const int5 pos = {c, s, r, 0, 0};
  if (store_vals != 0) {
    if (is_bf16 != 0) {
      v_u32_st_tnsr(pos, out_vals, val_u32 >> 16u, SW_PACK | SW_PCK_32_TO_16);
    } else if (rem == 64) {
      v_u32_st_tnsr(pos, out_vals, val_u32);
    } else {
      v_u32_st_tnsr_partial(pos, out_vals, val_u32, (char)(rem - 1), 0);
    }
  }
  if (rem == 64) {
    v_u32_st_tnsr(pos, out_idx, idx_u32);
  } else {
    v_u32_st_tnsr_partial(pos, out_idx, idx_u32, (char)(rem - 1), 0);
  }
}

void main(tensor input, tensor row_lens, tensor out_vals, tensor out_idx,
          int rows, int max_cols, int k, int num_splits,
          int is_bf16, int has_row_lens, int sorted, int emit_vals,
          int invalid_sentinel_mode) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[1], rows);
  const int s_end = s_i32_min(end[0], num_splits);

  const int n_keep = (k + 63) >> 6;
  int p2_vecs = 1;
  while (p2_vecs < n_keep) p2_vecs <<= 1;

  const uint64 neg_inf_v = (uint64)0xff800000u;
  const uint64 neg_one_v = (uint64)0xffffffffu;
  const uint64 lid = read_lane_id_4b_b();
  const uchar256 mr1 = (uchar256)((128u + ((lid - 1u) & 7u)) * 0x01010101u);
  const uchar256 mr2 = (uchar256)((128u + ((lid - 2u) & 7u)) * 0x01010101u);
  const uchar256 mr4 = (uchar256)((128u + ((lid - 4u) & 7u)) * 0x01010101u);
  const uchar256 ml1 = (uchar256)((128u + ((lid + 1u) & 7u)) * 0x01010101u);
  const uchar256 ml2 = (uchar256)((128u + ((lid + 2u) & 7u)) * 0x01010101u);
  const uchar256 ml4 = (uchar256)((128u + ((lid + 4u) & 7u)) * 0x01010101u);
  const uchar256 mx1 = (uchar256)((128u + ((lid & 7u) ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + ((lid & 7u) ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + ((lid & 7u) ^ 4u)) * 0x01010101u);

  // 48 KiB VLM total (out of 64 KiB 0-LUT VLM):
  //   ord_vlm[128] = 32 KiB (key cache up to 8,192 cols/split, reused as sort keys)
  //   ov_vlm[32]   =  8 KiB (output values up to k=2048)
  //   oi_vlm[32]   =  8 KiB (output indices up to k=2048)
  uint64 ord_vlm[TDL_ORD_VLM_VECS];
  uint64 ov_vlm[ST_MAX_K_VECS];
  uint64 oi_vlm[ST_MAX_K_VECS];

  const int k_out = (num_splits > 1) ? (n_keep << 6) : k;
  const int store_vals = (num_splits > 1) || (emit_vals != 0);

  for (int r = beg[1]; r < r_end; ++r) {
    int row_len = max_cols;
    if (has_row_lens != 0) {
      row_len = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, row_lens));
      row_len = s_i32_min(max_cols, s_i32_max(0, row_len));
    }

    const int n_tiles = (row_len + 63) >> 6;

    // Short-circuit 1: unsorted, all [0, row_len) valid, row_len <= k -> direct copy.
    if (sorted == 0 && invalid_sentinel_mode == 0 && row_len <= k) {
      for (int s = beg[0]; s < s_end; ++s) {
        if (s > 0) {
          v_u32_st_tnsr((int5){0, s, r, 0, 0}, out_idx, neg_one_v);
          continue;
        }
        for (int bi = 0; bi < n_keep; ++bi) {
          const int c0 = bi << 6;
          uint64 v = neg_inf_v;
          uint64 ix = neg_one_v;
          if (c0 < row_len) {
            const int n_valid = s_i32_min(64, row_len - c0);
            const uint64 raw = tdl_load_raw_u32(input, c0, r, n_valid, is_bf16);
            const uint64 in_m = v_u32_sel_less_u32_b(lid, (unsigned)n_valid, 1u, 0u);
            v = v_u32_sel_eq_u32_b(in_m, 1u, raw, neg_inf_v);
            ix = v_u32_sel_eq_u32_b(in_m, 1u, lid + (unsigned)c0, neg_one_v);
          }
          tdl_store_split_vec(out_vals, out_idx, c0, s, r, k_out, v, ix,
                              is_bf16, emit_vals != 0 ? 1 : 0);
        }
      }
      continue;
    }

    // Short-circuit 2: unsorted sentinel mode, row_len <= k -> single-pass left-pack.
    if (sorted == 0 && invalid_sentinel_mode != 0 && row_len <= k) {
      for (int s = beg[0]; s < s_end; ++s) {
        if (s > 0) {
          v_u32_st_tnsr((int5){0, s, r, 0, 0}, out_idx, neg_one_v);
          continue;
        }
        for (int bi = 0; bi < n_keep; ++bi) {
          ov_vlm[bi] = neg_inf_v;
          oi_vlm[bi] = neg_one_v;
        }
        uint64 out_pos = 0u;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_tiles; ++t) {
          const int c0 = t << 6;
          const int n_valid = s_i32_min(64, row_len - c0);
          const uint64 raw = tdl_load_raw_u32(input, c0, r, n_valid, 0);
          const uint64 ok = v_u32_sel_less_u32_b(
              lid, (unsigned)n_valid,
              v_u32_sel_eq_u32_b(raw, TDL_INVALID_SENTINEL, 0u, 1u), 0u);
          const uint64 cols = lid + (unsigned)c0;
          const StPacked64 pk = st_left_pack_64(raw, cols, ok, lid,
                                                mr1, mr2, mr4, ml1, ml2, ml4);
          const uint64 fill = out_pos & 63u;
          const uint64 b0 = out_pos >> 6u;
          const uint64 b1 = b0 + 1u;
          const uint64 end_fill = fill + pk.cnt;
          const uint64 rv = st_rot_right_var_u32(pk.val, fill, lid);
          const uint64 ri = st_rot_right_var_u32(pk.idx, fill, lid);
          const uint64 in_b0 = v_u32_sel_geq_u32_b(
              lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u);
          const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u);
          #pragma clang loop unroll(disable)
          for (int bi = 0; bi < n_keep; ++bi) {
            const uint64 m = v_u32_sel_eq_u32_b(
                b0, (unsigned)bi, in_b0,
                v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u));
            ov_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, rv, ov_vlm[bi]);
            oi_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, oi_vlm[bi]);
          }
          out_pos = out_pos + pk.cnt;
        }
        for (int bi = 0; bi < n_keep; ++bi) {
          tdl_store_split_vec(out_vals, out_idx, bi << 6, s, r, k_out,
                              ov_vlm[bi], oi_vlm[bi], is_bf16,
                              emit_vals != 0 ? 1 : 0);
        }
      }
      continue;
    }

    // General O(row_len) direct 1-pass radix-select across splits.
    for (int s = beg[0]; s < s_end; ++s) {
      const int t_beg = (n_tiles * s) / num_splits;
      const int t_end = (n_tiles * (s + 1)) / num_splits;
      const int n_st = t_end - t_beg;

      if (n_st <= 0) {
        if (num_splits > 1) {
          v_u32_st_tnsr((int5){0, s, r, 0, 0}, out_idx, neg_one_v);
        } else {
          for (int bi = 0; bi < n_keep; ++bi) {
            tdl_store_split_vec(out_vals, out_idx, bi << 6, s, r, k_out,
                                neg_inf_v, neg_one_v, is_bf16, store_vals);
          }
        }
        continue;
      }

      // Sorted-only short-circuit when single split and row_len <= k: load directly and sort.
      if (sorted != 0 && num_splits == 1 && row_len <= k) {
        for (int bi = 0; bi < p2_vecs; ++bi) {
          ov_vlm[bi] = neg_inf_v;
          oi_vlm[bi] = neg_one_v;
        }
        for (int t = 0; t < n_tiles; ++t) {
          const int c0 = t << 6;
          const int n_valid = s_i32_min(64, row_len - c0);
          const uint64 raw = tdl_load_raw_u32(input, c0, r, n_valid, is_bf16);
          uint64 ok = v_u32_sel_less_u32_b(lid, (unsigned)n_valid, 1u, 0u);
          if (invalid_sentinel_mode != 0) {
            ok = v_u32_sel_eq_u32_b(raw, TDL_INVALID_SENTINEL, 0u, ok);
          }
          ov_vlm[t] = v_u32_sel_eq_u32_b(ok, 1u, raw, neg_inf_v);
          oi_vlm[t] = v_u32_sel_eq_u32_b(ok, 1u, lid + (unsigned)c0, neg_one_v);
        }
        for (int bi = 0; bi < p2_vecs; ++bi) {
          ord_vlm[bi] = st_encode_f32_desc_u32(ov_vlm[bi], (int64)oi_vlm[bi]);
        }
        tdl_bitonic_sort_vlm(ord_vlm, oi_vlm, ov_vlm, p2_vecs, lid, mx1, mx2, mx4);
        for (int bi = 0; bi < n_keep; ++bi) {
          tdl_store_split_vec(out_vals, out_idx, bi << 6, s, r, k_out,
                              ov_vlm[bi], oi_vlm[bi], is_bf16, store_vals);
        }
        continue;
      }

      // Fast split-compact when split already has <= k columns (unsorted multi-split):
      // skip 16-step radix search completely and just left-pack valid lanes!
      if (sorted == 0 && (n_st << 6) <= k) {
        for (int bi = 0; bi < n_keep; ++bi) {
          ov_vlm[bi] = neg_inf_v;
          oi_vlm[bi] = neg_one_v;
        }
        uint64 out_pos = 0u;
        #pragma clang loop unroll(disable)
        for (int t = t_beg; t < t_end; ++t) {
          const int c0 = t << 6;
          const int n_valid = s_i32_min(64, row_len - c0);
          const uint64 raw = tdl_load_raw_u32(input, c0, r, n_valid, is_bf16);
          uint64 ok = v_u32_sel_less_u32_b(lid, (unsigned)n_valid, 1u, 0u);
          if (invalid_sentinel_mode != 0) {
            ok = v_u32_sel_eq_u32_b(raw, TDL_INVALID_SENTINEL, 0u, ok);
          }
          const uint64 cols = lid + (unsigned)c0;
          const StPacked64 pk = st_left_pack_64(raw, cols, ok, lid,
                                                mr1, mr2, mr4, ml1, ml2, ml4);
          const uint64 fill = out_pos & 63u;
          const uint64 b0 = out_pos >> 6u;
          const uint64 b1 = b0 + 1u;
          const uint64 end_fill = fill + pk.cnt;
          const uint64 rv = st_rot_right_var_u32(pk.val, fill, lid);
          const uint64 ri = st_rot_right_var_u32(pk.idx, fill, lid);
          const uint64 in_b0 = v_u32_sel_geq_u32_b(
              lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u);
          const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u);
          #pragma clang loop unroll(disable)
          for (int bi = 0; bi < n_keep; ++bi) {
            const uint64 m = v_u32_sel_eq_u32_b(
                b0, (unsigned)bi, in_b0,
                v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u));
            ov_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, rv, ov_vlm[bi]);
            oi_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, oi_vlm[bi]);
          }
          out_pos = out_pos + pk.cnt;
        }
        for (int bi = 0; bi < n_keep; ++bi) {
          tdl_store_split_vec(out_vals, out_idx, bi << 6, s, r, k_out,
                              ov_vlm[bi], oi_vlm[bi], is_bf16, store_vals);
        }
        continue;
      }

      const int use_vlm = (n_st <= TDL_ORD_VLM_VECS);

      // Pass 0: [min_k, max_k] over split tiles (caching keys in ord_vlm if n_st <= 128).
      uint64 min_k = (uint64)0xffffffffu;
      uint64 max_k = (uint64)0x00000000u;
      #pragma clang loop unroll(disable)
      for (int vi = 0; vi < n_st; ++vi) {
        const int c0 = (t_beg + vi) << 6;
        const uint64 key = tdl_encode_tile_key(
            input, c0, r, row_len, is_bf16, invalid_sentinel_mode, lid);
        min_k = v_u32_min_b(min_k, key);
        max_k = v_u32_max_b(max_k, key);
        if (use_vlm != 0) ord_vlm[vi] = key;
      }
      uint64 lo_u = (uint64)v_i32_reduce_nolut_min((int64)(min_k ^ 0x80000000u)) ^ 0x80000000u;
      uint64 hi_u = (uint64)v_i32_reduce_nolut_max((int64)(max_k ^ 0x80000000u)) ^ 0x80000000u;

      // Pass 1: 16-step 4-way (3-pivot, 2 bits/step) exact radix search over [lo_u, hi_u].
      int64 lt_lo_cnt = 0;
      const int n_st2 = n_st & ~1;
      for (int step = 0; step < 16; ++step) {
        const uint64 span = hi_u - lo_u;
        const uint64 q1 = span >> 2u;
        const uint64 q2 = span >> 1u;
        const uint64 q3 = q2 + q1 + v_u32_sel_eq_u32_b(span & 3u, 3u, 1u, 0u);
        const uint64 m1 = lo_u + q1;
        const uint64 m2 = lo_u + q2;
        const uint64 m3 = v_u32_sel_eq_u32_b(span, 0u, hi_u, v_u32_min_b(hi_u - 1u, lo_u + q3));

        int64 c1 = 0, c2 = 0, c3 = 0;
        if (use_vlm != 0) {
          #pragma clang loop unroll(disable)
          for (int vi = 0; vi < n_st2; vi += 2) {
            const uint64 k0 = ord_vlm[vi + 0];
            const uint64 k1 = ord_vlm[vi + 1];
            c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0) + v_i32_sel_leq_u32_b(k1, m1, 1, 0);
            c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0) + v_i32_sel_leq_u32_b(k1, m2, 1, 0);
            c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0) + v_i32_sel_leq_u32_b(k1, m3, 1, 0);
          }
          if (n_st > n_st2) {
            const uint64 k0 = ord_vlm[n_st2];
            c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0);
            c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0);
            c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0);
          }
        } else {
          #pragma clang loop unroll(disable)
          for (int vi = 0; vi < n_st2; vi += 2) {
            const uint64 k0 = tdl_encode_tile_key(
                input, (t_beg + vi + 0) << 6, r, row_len, is_bf16, invalid_sentinel_mode, lid);
            const uint64 k1 = tdl_encode_tile_key(
                input, (t_beg + vi + 1) << 6, r, row_len, is_bf16, invalid_sentinel_mode, lid);
            c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0) + v_i32_sel_leq_u32_b(k1, m1, 1, 0);
            c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0) + v_i32_sel_leq_u32_b(k1, m2, 1, 0);
            c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0) + v_i32_sel_leq_u32_b(k1, m3, 1, 0);
          }
          if (n_st > n_st2) {
            const uint64 k0 = tdl_encode_tile_key(
                input, (t_beg + n_st2) << 6, r, row_len, is_bf16, invalid_sentinel_mode, lid);
            c1 += v_i32_sel_leq_u32_b(k0, m1, 1, 0);
            c2 += v_i32_sel_leq_u32_b(k0, m2, 1, 0);
            c3 += v_i32_sel_leq_u32_b(k0, m3, 1, 0);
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

      const uint64 pivot_k = hi_u;
      const int64 tie_quota = (int64)k - lt_lo_cnt;

      // Pass 2: Exact smallest-index tie cutoff within split.
      int64 sub_run = 0;
      int64 tie_found = 0;
      int64 tie_base = 0;
      int64 tie_prev = 0;
      int64 tie_vec = 0;
      #pragma clang loop unroll(disable)
      for (int vi = 0; vi < n_st; ++vi) {
        const uint64 key = (use_vlm != 0)
            ? ord_vlm[vi]
            : tdl_encode_tile_key(
                  input, (t_beg + vi) << 6, r, row_len, is_bf16, invalid_sentinel_mode, lid);
        const int64 eq = v_i32_sel_eq_u32_b(key, pivot_k, 1, 0);
        const int64 cnt = v_i32_reduce_nolut_add(eq);
        const int64 nxt = sub_run + cnt;
        const int64 hit = v_i32_sel_eq_i32_b(tie_found, 0, v_i32_sel_geq_i32_b(nxt, tie_quota, 1, 0), 0);
        tie_base  = v_i32_sel_eq_i32_b(hit, 1, vi << 6, tie_base);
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
      const uint64 cutoff_pos = (uint64)v_i32_sel_eq_i32_b(tie_found, 1, tie_base + l0, n_st << 6);

      // Pass 3: Stable left-pack of ONLY valid kept entries into ov_vlm / oi_vlm.
      for (int bi = 0; bi < n_keep; ++bi) {
        ov_vlm[bi] = neg_inf_v;
        oi_vlm[bi] = neg_one_v;
      }
      uint64 out_pos = 0u;

      #pragma clang loop unroll(disable)
      for (int vi = 0; vi < n_st; ++vi) {
        const int c0 = (t_beg + vi) << 6;
        const int n_valid = s_i32_min(64, row_len - c0);
        const uint64 raw = tdl_load_raw_u32(input, c0, r, n_valid, is_bf16);
        uint64 ok = v_u32_sel_less_u32_b(lid, (unsigned)n_valid, 1u, 0u);
        if (invalid_sentinel_mode != 0) {
          ok = v_u32_sel_eq_u32_b(raw, TDL_INVALID_SENTINEL, 0u, ok);
        }
        const uint64 v_in = v_u32_sel_eq_u32_b(ok, 1u, raw, neg_inf_v);
        const int64 idx_in = v_i32_sel_eq_u32_b(ok, 1u, (int64)(lid + (unsigned)c0), -1);
        const uint64 key = (use_vlm != 0) ? ord_vlm[vi] : st_encode_f32_desc_u32(v_in, idx_in);
        const uint64 local_pos = lid + (unsigned)(vi << 6);
        const uint64 keep = v_u32_sel_less_u32_b(
            key, pivot_k, 1u,
            v_u32_sel_eq_u32_b(key, pivot_k, v_u32_sel_leq_u32_b(local_pos, cutoff_pos, 1u, 0u), 0u));
        const uint64 sel = v_u32_sel_eq_u32_b(ok, 1u, keep, 0u);
        const StPacked64 pk = st_left_pack_64(v_in, (uint64)idx_in, sel, lid,
                                              mr1, mr2, mr4, ml1, ml2, ml4);

        const uint64 fill = out_pos & 63u;
        const uint64 b0 = out_pos >> 6u;
        const uint64 b1 = b0 + 1u;
        const uint64 end_fill = fill + pk.cnt;
        const uint64 rv = st_rot_right_var_u32(pk.val, fill, lid);
        const uint64 ri = st_rot_right_var_u32(pk.idx, fill, lid);
        const uint64 in_b0 = v_u32_sel_geq_u32_b(
            lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u);
        const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u);
        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < n_keep; ++bi) {
          const uint64 m = v_u32_sel_eq_u32_b(
              b0, (unsigned)bi, in_b0,
              v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u));
          ov_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, rv, ov_vlm[bi]);
          oi_vlm[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, oi_vlm[bi]);
        }
        out_pos = out_pos + pk.cnt;
      }

      if (sorted != 0 && num_splits == 1) {
        for (int bi = n_keep; bi < p2_vecs; ++bi) {
          ov_vlm[bi] = neg_inf_v;
          oi_vlm[bi] = neg_one_v;
        }
        for (int bi = 0; bi < p2_vecs; ++bi) {
          ord_vlm[bi] = st_encode_f32_desc_u32(ov_vlm[bi], (int64)oi_vlm[bi]);
        }
        tdl_bitonic_sort_vlm(ord_vlm, oi_vlm, ov_vlm, p2_vecs, lid, mx1, mx2, mx4);
      }

      for (int bi = 0; bi < n_keep; ++bi) {
        tdl_store_split_vec(out_vals, out_idx, bi << 6, s, r, k_out,
                            ov_vlm[bi], oi_vlm[bi], is_bf16, store_vals);
      }
    }
  }
}
