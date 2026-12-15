// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Composable Block-Streaming Paged Multi-Head Scoring, Block-Max Reduction,
// and Deterministic Streaming Top-K (Stage 1 / Single-Stage):
//
//   q             : {D/2, H, batch} UINT32         (packed BF16 pairs of [batch, H, D])
//   weights       : {H, batch} BF16 or FP32        (weights_bf16 != 0 => BF16)
//   k_pool        : {D/2, num_pool_rows} UINT32    (packed BF16 pairs of [num_pool_rows, D])
//   slot_table    : {table_cols, num_table_rows} INT32 (indirect) OR {max_cols, batch} INT32 (direct)
//   req_rows      : {batch} INT32                  (used when indirect != 0)
//   row_lens      : {batch} INT32                  (used when has_row_lens != 0)
//   out_vals      : {k_stride, num_splits, batch} FP32  (num_splits==1 => direct output {k, 1, batch})
//   out_idx       : {k_stride, num_splits, batch} INT32 (logical column indices, ascending order, -1 pad)
//   out_block_max : {max_blocks, batch} FP32       (written only when block_size > 0)
//
// Properties:
//   - Zero [batch, max_cols] HBM score materialization; zero [batch, max_cols, D] key gather.
//   - Runtime-length-orthogonal: reads `row_lens[b]` on device and scores ONLY [0, row_lens[b]).
//   - 64-key SIMD tile transposed in 16 KiB VLM via 0-LUT 6-stage `tpc_transpose_64x64_u32`,
//     accumulating 4 heads x 64 keys in full FP32 with zero horizontal reductions.
//   - Exact smallest-index tie-breaking via in-VLM buffered radix-select (`st_vlm_prune_topk`).
//   - Optional compact per-block max reduction (`block_size` in {1,2,4,8,16,32,64}) aligned to
//     64-block (256B) super-tiles for zero cross-core cacheline sharing and coalesced stores.

#include "topk_stream_vlm.h"
#include "../quant/tpc_transpose_u8_common.h"

#ifndef D_WIDE
#define D_WIDE 0
#endif

static inline float st_u32_as_f32(unsigned u) {
  union { unsigned u; float f; } x;
  x.u = u;
  return x.f;
}

static inline int lookup_slot_scalar(tensor slot_table, int indirect, int req_r, int b,
                                     int col, int slot_stride, int slot_shift,
                                     int table_cols, int num_pool_rows) {
  int raw = -1;
  if (indirect != 0) {
    const int tc = col * slot_stride;
    if (req_r >= 0 && tc < table_cols) {
      raw = s_i32_ld_g(gen_addr((int5){tc, req_r, 0, 0, 0}, slot_table));
      if (raw >= 0) raw = raw >> slot_shift;
    }
  } else {
    raw = s_i32_ld_g(gen_addr((int5){col, b, 0, 0, 0}, slot_table));
  }
  return (raw >= 0 && raw < num_pool_rows) ? raw : -1;
}

static inline float64 reduce_tile_block_max(float64 s, int block_size,
                                            uchar256 mx1, uchar256 mx2, uchar256 mx4,
                                            uint64 lid) {
  float64 m = s;
  if (block_size >= 2) m = v_f32_max_b(m, (float64)st_shuf8_u32((uint64)m, mx1));
  if (block_size >= 4) m = v_f32_max_b(m, (float64)st_shuf8_u32((uint64)m, mx2));
  if (block_size >= 8) m = v_f32_max_b(m, (float64)st_shuf8_u32((uint64)m, mx4));
  if (block_size >= 16) {
    const float64 sw = v_f32_mov_group_b(m, 0xffffffff, TPC_T_SWAP, 0);
    m = v_f32_max_b(m, sw);
  }
  if (block_size >= 32) {
    const float64 dg_sw = v_f32_mov_dual_group_all_b(m, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    m = v_f32_max_b(m, dg_sw);
  }
  if (block_size >= 64) {
    const float64 dg_hi = v_f32_mov_dual_group_all_b(m, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    m = v_f32_max_b(m, dg_hi);
  }
  // Compact the (64 / block_size) block maxima (located at lanes 0, block_size, 2*block_size, ...)
  // into lanes [0 .. (64 / block_size) - 1] via pure-VRF left_pack_64!
  (void)lid;
  return m;
}

static inline int64 load_slots_vec64(
    tensor slot_table, int indirect, int req_r, int b, int c0, int n_valid_c,
    int slot_stride, int slot_shift, int table_cols, int num_pool_rows,
    uint64 lid, uchar256 mr1, uchar256 mr2, uchar256 mr4,
    uchar256 ml1, uchar256 ml2, uchar256 ml4, int slots_slm[64]) {
  int64 raw = (int64)-1;
  if (indirect == 0) {
    if (n_valid_c == 64) {
      raw = (int64)v_u32_ld_tnsr_b((int5){c0, b, 0, 0, 0}, slot_table);
    } else if (n_valid_c > 0) {
      raw = (int64)v_u32_ld_tnsr_partial_b((int5){c0, b, 0, 0, 0}, slot_table,
                                           (char)(n_valid_c - 1), 0);
    }
    raw = v_i32_sel_less_u32_b(lid, (unsigned)n_valid_c, raw, -1);
  } else if (req_r >= 0 && slot_stride == 1) {
    const int n_eff = s_i32_min(n_valid_c, s_i32_max(0, table_cols - c0));
    if (n_eff == 64) {
      raw = (int64)v_u32_ld_tnsr_b((int5){c0, req_r, 0, 0, 0}, slot_table);
    } else if (n_eff > 0) {
      raw = (int64)v_u32_ld_tnsr_partial_b((int5){c0, req_r, 0, 0, 0}, slot_table,
                                           (char)(n_eff - 1), 0);
    }
    raw = v_i32_sel_less_u32_b(lid, (unsigned)n_eff, raw, -1);
    const int64 shifted = (int64)v_u32_shr_b((uint64)raw, (unsigned)slot_shift);
    raw = v_i32_sel_geq_i32_b(raw, 0, shifted, -1);
  } else if (req_r >= 0 && slot_stride == 2) {
    const int tc0 = c0 * 2;
    const int n0 = s_i32_min(64, s_i32_max(0, table_cols - tc0));
    const int tc1 = tc0 + 64;
    const int n1 = s_i32_min(64, s_i32_max(0, table_cols - tc1));
    int64 v0 = (int64)-1;
    int64 v1 = (int64)-1;
    if (n0 == 64) {
      v0 = (int64)v_u32_ld_tnsr_b((int5){tc0, req_r, 0, 0, 0}, slot_table);
    } else if (n0 > 0) {
      v0 = (int64)v_u32_ld_tnsr_partial_b((int5){tc0, req_r, 0, 0, 0}, slot_table,
                                          (char)(n0 - 1), 0);
      v0 = v_i32_sel_less_u32_b(lid, (unsigned)n0, v0, -1);
    }
    if (n1 == 64) {
      v1 = (int64)v_u32_ld_tnsr_b((int5){tc1, req_r, 0, 0, 0}, slot_table);
    } else if (n1 > 0) {
      v1 = (int64)v_u32_ld_tnsr_partial_b((int5){tc1, req_r, 0, 0, 0}, slot_table,
                                          (char)(n1 - 1), 0);
      v1 = v_i32_sel_less_u32_b(lid, (unsigned)n1, v1, -1);
    }
    const uint64 even_m = v_u32_sel_eq_u32_b(lid & 1u, 0u, 1u, 0u);
    const StPacked64 p0 = st_left_pack_64((uint64)v0, lid, even_m, lid,
                                          mr1, mr2, mr4, ml1, ml2, ml4);
    const StPacked64 p1 = st_left_pack_64((uint64)v1, lid, even_m, lid,
                                          mr1, mr2, mr4, ml1, ml2, ml4);
    raw = (int64)v_u32_sel_less_u32_b(lid, 32u, p0.val, st_rot_r32_u32(p1.val));
    raw = v_i32_sel_less_u32_b(lid, (unsigned)n_valid_c, raw, -1);
    const int64 shifted = (int64)v_u32_shr_b((uint64)raw, (unsigned)slot_shift);
    raw = v_i32_sel_geq_i32_b(raw, 0, shifted, -1);
  } else if (req_r >= 0) {
    for (int j = 0; j < n_valid_c; ++j) {
      slots_slm[j] = lookup_slot_scalar(slot_table, 1, req_r, b, c0 + j,
                                        slot_stride, slot_shift, table_cols, num_pool_rows);
    }
    for (int j = 0; j < n_valid_c; ++j) {
      raw = v_i32_sel_eq_u32_b(lid, (unsigned)j, slots_slm[j], raw);
    }
    return raw;
  }
  const uint64 ok = v_u32_sel_geq_i32_b(
      raw, 0, v_u32_sel_less_i32_b(raw, num_pool_rows, 1u, 0u), 0u);
  return v_i32_sel_eq_u32_b(ok, 1u, raw, -1);
}

void main(tensor q, tensor weights, tensor k_pool, tensor slot_table,
          tensor req_rows, tensor row_lens,
          tensor out_vals, tensor out_idx, tensor out_block_max,
          int batch, int H, int D, int num_pool_rows, int max_cols, int k,
          int num_splits, int weights_bf16, int indirect, int slot_stride,
          int slot_shift, int has_row_lens, int block_size, int max_blocks,
          int emit_vals, int bmax_skip_thresh) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int b_end = s_i32_min(end[1], batch);
  const int s_end = s_i32_min(end[0], num_splits);

  const int table_cols = get_dim_size(slot_table, 0);
  const int num_table_rows = get_dim_size(slot_table, 1);
  const int n_keep = (k + 63) >> 6;
  const int cap_vecs = ST_MAX_BUF_VECS;
  const int d_pairs = D >> 1;
  const int d_chunks = (D + 127) >> 7;
  const float neg_inf_f = -1.0f / 0.0f;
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

  // VLM allocations (0 SFU LUTs -> 64 KiB VLM):
  //   k_tile[64] = 16 KiB, buf_val[32] = 8 KiB, buf_idx[32] = 8 KiB,
  //   tmp_val[16] = 4 KiB, tmp_idx[16] = 4 KiB -> 40 KiB total (+16 KiB dot_vlm if D_WIDE).
  uint64 k_tile[64];
  uint64 buf_val[ST_MAX_BUF_VECS];
  uint64 buf_idx[ST_MAX_BUF_VECS];
  uint64 tmp_val[ST_MAX_K_VECS];
  uint64 tmp_idx[ST_MAX_K_VECS];
#if D_WIDE
  float64 dot_vlm[64];
#endif

  // SLM allocations (~11 KiB out of 16 KiB SLM):
  //   - When H * (D / 2) <= 2048 (e.g., H=32, D=128 -> 8 KiB packed BF16 pairs), cache all Q[b] once!
  //   - Otherwise stream 4 heads x 64 pairs into q_slm[4][64] (1 KiB).
  float w_slm[128];
  unsigned int q_cache_slm[2048];
  unsigned int q_slm[4][64];
  int slots_slm[64];
  const int cache_all_q = (H * d_pairs <= 2048);

  for (int b = beg[1]; b < b_end; ++b) {
    int req_r = b;
    if (indirect != 0) {
      req_r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, req_rows));
      if (req_r < 0 || req_r >= num_table_rows) req_r = -1;
    }

    int row_len = max_cols;
    if (has_row_lens != 0) {
      row_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
      row_len = s_i32_min(max_cols, s_i32_max(0, row_len));
    }
    if (indirect != 0 && req_r < 0) row_len = 0;

    const int valid_blocks = (block_size > 0) ? ((row_len + block_size - 1) / block_size) : 0;
    // Mathematical short-circuit: when scores are not requested and row_len <= k (and either
    // block_max is disabled or all valid_blocks fit inside caller's bmax_skip_thresh), every
    // valid candidate in [0, row_len) is selected unconditionally without loading Q, W, or K.
    const int short_circuit =
        (emit_vals == 0) && (row_len <= k) &&
        ((block_size == 0) || (valid_blocks <= bmax_skip_thresh));

    const int k_out = (num_splits > 1) ? (n_keep << 6) : k;
    if (short_circuit != 0) {
      for (int s = beg[0]; s < s_end; ++s) {
        if (s > 0) {
          // Stage-2 merge tests lane 0 < 0 to skip empty splits in O(1).
          v_u32_st_tnsr((int5){0, s, b, 0, 0}, out_idx, neg_one_v);
          continue;
        }
        for (int bi = 0; bi < n_keep; ++bi) {
          buf_idx[bi] = neg_one_v;
        }
        uint64 out_pos = 0u;
        const int n_valid_tiles = (row_len + 63) >> 6;
        const int unit_tiles_sc = (block_size > 0) ? block_size : 1;
        uint64 bmax_acc = neg_inf_v;
        uint64 bmax_pos = 0u;
        int u_sc = 0;
        int ut_sc = 0;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_valid_tiles; ++t) {
          const int c0 = t << 6;
          const int n_valid_c = s_i32_min(64, row_len - c0);
          const int64 slots = load_slots_vec64(
              slot_table, indirect, req_r, b, c0, n_valid_c,
              slot_stride, slot_shift, table_cols, num_pool_rows,
              lid, mr1, mr2, mr4, ml1, ml2, ml4, slots_slm);
          const uint64 ok = v_u32_sel_geq_i32_b(slots, 0, 1u, 0u);
          const uint64 cols = lid + (unsigned)c0;
          const StPacked64 pk = st_left_pack_64(cols, cols, ok, lid,
                                                mr1, mr2, mr4, ml1, ml2, ml4);
          const uint64 fill = out_pos & 63u;
          const uint64 b0 = out_pos >> 6u;
          const uint64 b1 = b0 + 1u;
          const uint64 end_fill = fill + pk.cnt;
          const uint64 ri = st_rot_right_var_u32(pk.val, fill, lid);
          const uint64 in_b0 = v_u32_sel_geq_u32_b(
              lid, fill, v_u32_sel_less_u32_b(lid, end_fill, 1u, 0u), 0u);
          const uint64 in_b1 = v_u32_sel_less_u32_b(lid + 64u, end_fill, 1u, 0u);
          #pragma clang loop unroll(disable)
          for (int bi = 0; bi < n_keep; ++bi) {
            const uint64 m = v_u32_sel_eq_u32_b(
                b0, (unsigned)bi, in_b0,
                v_u32_sel_eq_u32_b(b1, (unsigned)bi, in_b1, 0u));
            buf_idx[bi] = v_u32_sel_eq_u32_b(m, 1u, ri, buf_idx[bi]);
          }
          out_pos = out_pos + pk.cnt;

          if (block_size > 0) {
            if (ut_sc == 0) {
              bmax_acc = neg_inf_v;
              bmax_pos = 0u;
            }
            const float64 flag_f = v_f32_sel_eq_u32_b(ok, 1u, 0.0f, neg_inf_f);
            const float64 bm = reduce_tile_block_max(flag_f, block_size, mx1, mx2, mx4, lid);
            const uint64 is_head = v_u32_sel_eq_u32_b(lid & (unsigned)(block_size - 1), 0u, 1u, 0u);
            const StPacked64 pk_bm = st_left_pack_64((uint64)bm, lid, is_head, lid,
                                                     mr1, mr2, mr4, ml1, ml2, ml4);
            const uint64 rv = st_rot_right_var_u32(pk_bm.val, bmax_pos, lid);
            const uint64 end_p = bmax_pos + pk_bm.cnt;
            const uint64 in_m = v_u32_sel_geq_u32_b(
                lid, bmax_pos, v_u32_sel_less_u32_b(lid, end_p, 1u, 0u), 0u);
            bmax_acc = v_u32_sel_eq_u32_b(in_m, 1u, rv, bmax_acc);
            bmax_pos = end_p;
            ++ut_sc;
            if (ut_sc == unit_tiles_sc || t == n_valid_tiles - 1) {
              const int blk0 = u_sc << 6;
              if (blk0 < valid_blocks) {
                const int rem_b = valid_blocks - blk0;
                if (rem_b >= 64) {
                  v_f32_st_tnsr((int5){blk0, b, 0, 0, 0}, out_block_max, (float64)bmax_acc);
                } else {
                  v_f32_st_tnsr_partial((int5){blk0, b, 0, 0, 0}, out_block_max,
                                        (float64)bmax_acc, (char)(rem_b - 1), 0);
                }
              }
              ++u_sc;
              ut_sc = 0;
            }
          }
        }
        for (int bi = 0; bi < n_keep; ++bi) {
          const int c = bi << 6;
          if (c >= k_out) break;
          const int rem = s_i32_min(64, k_out - c);
          const int5 pos = {c, s, b, 0, 0};
          if (rem == 64) {
            v_u32_st_tnsr(pos, out_idx, buf_idx[bi]);
          } else {
            v_u32_st_tnsr_partial(pos, out_idx, buf_idx[bi], (char)(rem - 1), 0);
          }
        }
      }
      continue;
    }

    // Load head weights W[b, 0..H-1] and optional Q[b] cache into SLM only when scoring.
    if (weights_bf16 != 0) {
      for (int h = 0; h < H; ++h) {
        w_slm[h] = (float)s_bf16_ld_g(gen_addr((int5){h, b, 0, 0, 0}, weights));
      }
    } else {
      for (int h = 0; h < H; ++h) {
        w_slm[h] = s_f32_ld_g(gen_addr((int5){h, b, 0, 0, 0}, weights));
      }
    }
    if (cache_all_q != 0) {
      for (int h = 0; h < H; ++h) {
        const int base = h * d_pairs;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < d_pairs; p += 4) {
          q_cache_slm[base + p + 0] = s_u32_ld_g(gen_addr((int5){p + 0, h, b, 0, 0}, q));
          q_cache_slm[base + p + 1] = s_u32_ld_g(gen_addr((int5){p + 1, h, b, 0, 0}, q));
          q_cache_slm[base + p + 2] = s_u32_ld_g(gen_addr((int5){p + 2, h, b, 0, 0}, q));
          q_cache_slm[base + p + 3] = s_u32_ld_g(gen_addr((int5){p + 3, h, b, 0, 0}, q));
        }
      }
    }

    // Tile / super-tile granularity:
    //   - Without block_max: 64-key tiles (unit_tiles = 1).
    //   - With block_max: super-tile of `block_size` tiles = 64 * block_size keys = 64 blocks
    //     (exact 256B cache line of out_block_max -> zero cross-core cacheline sharing!).
    const int unit_tiles = (block_size > 0) ? block_size : 1;
    const int unit_cols = unit_tiles << 6;
    const int n_active_units = (row_len + unit_cols - 1) / unit_cols;
    (void)max_blocks;

    for (int s = beg[0]; s < s_end; ++s) {
      const int u_beg = (n_active_units * s) / num_splits;
      const int u_end = (n_active_units * (s + 1)) / num_splits;

      // Initialize streaming Top-K VLM buffer.
      int buf_vecs = 0;
      uint64 thresh_k = (uint64)0xffffffffu;

      for (int u = u_beg; u < u_end; ++u) {
        uint64 bmax_acc = neg_inf_v;
        uint64 bmax_pos = 0u;
        const int t_base = u * unit_tiles;

        for (int ut = 0; ut < unit_tiles; ++ut) {
          const int c0 = (t_base + ut) << 6;
          float64 score64 = (float64)neg_inf_f;
          int64 idx64 = (int64)-1;

          if (c0 < row_len) {
            const int n_valid_c = s_i32_min(64, row_len - c0);
            int any_valid = 0;
            int all_valid = (n_valid_c == 64) ? 1 : 0;
            int j = 0;
            #pragma clang loop unroll(disable)
            for (; j + 4 <= n_valid_c; j += 4) {
              const int s0 = lookup_slot_scalar(slot_table, indirect, req_r, b,
                                                c0 + j + 0, slot_stride, slot_shift,
                                                table_cols, num_pool_rows);
              const int s1 = lookup_slot_scalar(slot_table, indirect, req_r, b,
                                                c0 + j + 1, slot_stride, slot_shift,
                                                table_cols, num_pool_rows);
              const int s2 = lookup_slot_scalar(slot_table, indirect, req_r, b,
                                                c0 + j + 2, slot_stride, slot_shift,
                                                table_cols, num_pool_rows);
              const int s3 = lookup_slot_scalar(slot_table, indirect, req_r, b,
                                                c0 + j + 3, slot_stride, slot_shift,
                                                table_cols, num_pool_rows);
              slots_slm[j + 0] = s0; slots_slm[j + 1] = s1;
              slots_slm[j + 2] = s2; slots_slm[j + 3] = s3;
              if ((s0 >= 0) | (s1 >= 0) | (s2 >= 0) | (s3 >= 0)) any_valid = 1;
              if ((s0 < 0) | (s1 < 0) | (s2 < 0) | (s3 < 0)) all_valid = 0;
            }
            for (; j < n_valid_c; ++j) {
              const int sl = lookup_slot_scalar(slot_table, indirect, req_r, b,
                                                c0 + j, slot_stride, slot_shift,
                                                table_cols, num_pool_rows);
              slots_slm[j] = sl;
              if (sl >= 0) any_valid = 1;
              else all_valid = 0;
            }
            for (j = n_valid_c; j < 64; ++j) {
              slots_slm[j] = -1;
            }

            if (any_valid != 0) {
              uint64 valid_mask = (uint64)1u;
              if (all_valid == 0) {
                valid_mask = (uint64)0u;
                for (int jj = 0; jj < n_valid_c; ++jj) {
                  const unsigned ok = (slots_slm[jj] >= 0) ? 1u : 0u;
                  valid_mask = v_u32_sel_eq_u32_b(lid, (unsigned)jj, ok, valid_mask);
                }
              }
              idx64 = v_i32_sel_eq_u32_b(valid_mask, 1u, (int64)(lid + (unsigned)c0), -1);

#if D_WIDE
              if (d_chunks > 1) {
                for (int h = 0; h < H; ++h) dot_vlm[h] = (float64)0.0f;
                for (int dc = 0; dc < d_chunks; ++dc) {
                  const int dp0 = dc << 6;
                  const int dp_rem = s_i32_min(64, d_pairs - dp0);
                  #pragma clang loop unroll(disable)
                  for (int j = 0; j < 64; ++j) {
                    const int sl = slots_slm[j];
                    if (sl >= 0) {
                      if (dp_rem == 64) {
                        k_tile[j] = v_u32_ld_tnsr_b((int5){dp0, sl, 0, 0, 0}, k_pool);
                      } else {
                        k_tile[j] = v_u32_ld_tnsr_partial_b((int5){dp0, sl, 0, 0, 0}, k_pool, (char)(dp_rem - 1), 0);
                      }
                    } else {
                      k_tile[j] = (uint64)0u;
                    }
                  }
                  tpc_transpose_64x64_u32(k_tile);

                  int h0 = 0;
                  #pragma clang loop unroll(disable)
                  for (; h0 + 4 <= H; h0 += 4) {
                    for (int hi = 0; hi < 4; ++hi) {
                      for (int p = 0; p < dp_rem; ++p) {
                        q_slm[hi][p] = s_u32_ld_g(gen_addr((int5){dp0 + p, h0 + hi, b, 0, 0}, q));
                      }
                    }
                    float64 a0 = dot_vlm[h0 + 0], a1 = dot_vlm[h0 + 1];
                    float64 a2 = dot_vlm[h0 + 2], a3 = dot_vlm[h0 + 3];
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < dp_rem; ++p) {
                      const uint64 pair = k_tile[p];
                      const float64 ke = (float64)(pair << 16u);
                      const float64 ko = (float64)(pair & 0xffff0000u);
                      const unsigned qp0 = q_slm[0][p], qp1 = q_slm[1][p];
                      const unsigned qp2 = q_slm[2][p], qp3 = q_slm[3][p];
                      a0 = v_f32_mac_b(ke, st_u32_as_f32(qp0 << 16u),       a0, 0);
                      a1 = v_f32_mac_b(ke, st_u32_as_f32(qp1 << 16u),       a1, 0);
                      a2 = v_f32_mac_b(ke, st_u32_as_f32(qp2 << 16u),       a2, 0);
                      a3 = v_f32_mac_b(ke, st_u32_as_f32(qp3 << 16u),       a3, 0);
                      a0 = v_f32_mac_b(ko, st_u32_as_f32(qp0 & 0xffff0000u), a0, 0);
                      a1 = v_f32_mac_b(ko, st_u32_as_f32(qp1 & 0xffff0000u), a1, 0);
                      a2 = v_f32_mac_b(ko, st_u32_as_f32(qp2 & 0xffff0000u), a2, 0);
                      a3 = v_f32_mac_b(ko, st_u32_as_f32(qp3 & 0xffff0000u), a3, 0);
                    }
                    dot_vlm[h0 + 0] = a0; dot_vlm[h0 + 1] = a1;
                    dot_vlm[h0 + 2] = a2; dot_vlm[h0 + 3] = a3;
                  }
                  for (; h0 < H; ++h0) {
                    for (int p = 0; p < dp_rem; ++p) {
                      q_slm[0][p] = s_u32_ld_g(gen_addr((int5){dp0 + p, h0, b, 0, 0}, q));
                    }
                    float64 a0 = dot_vlm[h0];
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < dp_rem; ++p) {
                      const uint64 pair = k_tile[p];
                      const unsigned qp0 = q_slm[0][p];
                      a0 = v_f32_mac_b((float64)(pair << 16u),       st_u32_as_f32(qp0 << 16u),       a0, 0);
                      a0 = v_f32_mac_b((float64)(pair & 0xffff0000u), st_u32_as_f32(qp0 & 0xffff0000u), a0, 0);
                    }
                    dot_vlm[h0] = a0;
                  }
                }
                float64 acc = (float64)0.0f;
                for (int h = 0; h < H; ++h) {
                  acc = v_f32_mac_b(v_f32_max_b(dot_vlm[h], 0.0f), w_slm[h], acc, 0);
                }
                score64 = v_f32_sel_eq_u32_b(valid_mask, 1u, acc, neg_inf_f);
              } else
#endif
              {
                // Fast single-chunk path (D <= 128, zero dot_vlm pressure, supports H <= 128).
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 64; ++j) {
                  const int sl = slots_slm[j];
                  if (sl >= 0) {
                    if (d_pairs == 64) {
                      k_tile[j] = v_u32_ld_tnsr_b((int5){0, sl, 0, 0, 0}, k_pool);
                    } else {
                      k_tile[j] = v_u32_ld_tnsr_partial_b((int5){0, sl, 0, 0, 0}, k_pool, (char)(d_pairs - 1), 0);
                    }
                  } else {
                    k_tile[j] = (uint64)0u;
                  }
                }
                tpc_transpose_64x64_u32(k_tile);

                float64 acc0 = (float64)0.0f, acc1 = (float64)0.0f;
                float64 acc2 = (float64)0.0f, acc3 = (float64)0.0f;
                int h0 = 0;
                #pragma clang loop unroll(disable)
                for (; h0 + 4 <= H; h0 += 4) {
                  float64 d0 = (float64)0.0f, d1 = (float64)0.0f;
                  float64 d2 = (float64)0.0f, d3 = (float64)0.0f;
                  if (cache_all_q != 0) {
                    const int qb0 = (h0 + 0) * d_pairs;
                    const int qb1 = (h0 + 1) * d_pairs;
                    const int qb2 = (h0 + 2) * d_pairs;
                    const int qb3 = (h0 + 3) * d_pairs;
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < d_pairs; ++p) {
                      const uint64 pair = k_tile[p];
                      const float64 ke = (float64)(pair << 16u);
                      const float64 ko = (float64)(pair & 0xffff0000u);
                      const unsigned qp0 = q_cache_slm[qb0 + p];
                      const unsigned qp1 = q_cache_slm[qb1 + p];
                      const unsigned qp2 = q_cache_slm[qb2 + p];
                      const unsigned qp3 = q_cache_slm[qb3 + p];
                      d0 = v_f32_mac_b(ke, st_u32_as_f32(qp0 << 16u),       d0, 0);
                      d1 = v_f32_mac_b(ke, st_u32_as_f32(qp1 << 16u),       d1, 0);
                      d2 = v_f32_mac_b(ke, st_u32_as_f32(qp2 << 16u),       d2, 0);
                      d3 = v_f32_mac_b(ke, st_u32_as_f32(qp3 << 16u),       d3, 0);
                      d0 = v_f32_mac_b(ko, st_u32_as_f32(qp0 & 0xffff0000u), d0, 0);
                      d1 = v_f32_mac_b(ko, st_u32_as_f32(qp1 & 0xffff0000u), d1, 0);
                      d2 = v_f32_mac_b(ko, st_u32_as_f32(qp2 & 0xffff0000u), d2, 0);
                      d3 = v_f32_mac_b(ko, st_u32_as_f32(qp3 & 0xffff0000u), d3, 0);
                    }
                  } else {
                    for (int hi = 0; hi < 4; ++hi) {
                      for (int p = 0; p < d_pairs; ++p) {
                        q_slm[hi][p] = s_u32_ld_g(gen_addr((int5){p, h0 + hi, b, 0, 0}, q));
                      }
                    }
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < d_pairs; ++p) {
                      const uint64 pair = k_tile[p];
                      const float64 ke = (float64)(pair << 16u);
                      const float64 ko = (float64)(pair & 0xffff0000u);
                      const unsigned qp0 = q_slm[0][p], qp1 = q_slm[1][p];
                      const unsigned qp2 = q_slm[2][p], qp3 = q_slm[3][p];
                      d0 = v_f32_mac_b(ke, st_u32_as_f32(qp0 << 16u),       d0, 0);
                      d1 = v_f32_mac_b(ke, st_u32_as_f32(qp1 << 16u),       d1, 0);
                      d2 = v_f32_mac_b(ke, st_u32_as_f32(qp2 << 16u),       d2, 0);
                      d3 = v_f32_mac_b(ke, st_u32_as_f32(qp3 << 16u),       d3, 0);
                      d0 = v_f32_mac_b(ko, st_u32_as_f32(qp0 & 0xffff0000u), d0, 0);
                      d1 = v_f32_mac_b(ko, st_u32_as_f32(qp1 & 0xffff0000u), d1, 0);
                      d2 = v_f32_mac_b(ko, st_u32_as_f32(qp2 & 0xffff0000u), d2, 0);
                      d3 = v_f32_mac_b(ko, st_u32_as_f32(qp3 & 0xffff0000u), d3, 0);
                    }
                  }
                  acc0 = v_f32_mac_b(v_f32_max_b(d0, 0.0f), w_slm[h0 + 0], acc0, 0);
                  acc1 = v_f32_mac_b(v_f32_max_b(d1, 0.0f), w_slm[h0 + 1], acc1, 0);
                  acc2 = v_f32_mac_b(v_f32_max_b(d2, 0.0f), w_slm[h0 + 2], acc2, 0);
                  acc3 = v_f32_mac_b(v_f32_max_b(d3, 0.0f), w_slm[h0 + 3], acc3, 0);
                }
                float64 acc = ((acc0 + acc1) + acc2) + acc3;
                for (; h0 < H; ++h0) {
                  float64 d0 = (float64)0.0f;
                  if (cache_all_q != 0) {
                    const int qb0 = h0 * d_pairs;
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < d_pairs; ++p) {
                      const uint64 pair = k_tile[p];
                      const unsigned qp0 = q_cache_slm[qb0 + p];
                      d0 = v_f32_mac_b((float64)(pair << 16u),       st_u32_as_f32(qp0 << 16u),       d0, 0);
                      d0 = v_f32_mac_b((float64)(pair & 0xffff0000u), st_u32_as_f32(qp0 & 0xffff0000u), d0, 0);
                    }
                  } else {
                    for (int p = 0; p < d_pairs; ++p) {
                      q_slm[0][p] = s_u32_ld_g(gen_addr((int5){p, h0, b, 0, 0}, q));
                    }
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < d_pairs; ++p) {
                      const uint64 pair = k_tile[p];
                      const unsigned qp0 = q_slm[0][p];
                      d0 = v_f32_mac_b((float64)(pair << 16u),       st_u32_as_f32(qp0 << 16u),       d0, 0);
                      d0 = v_f32_mac_b((float64)(pair & 0xffff0000u), st_u32_as_f32(qp0 & 0xffff0000u), d0, 0);
                    }
                  }
                  acc = v_f32_mac_b(v_f32_max_b(d0, 0.0f), w_slm[h0], acc, 0);
                }
                score64 = v_f32_sel_eq_u32_b(valid_mask, 1u, acc, neg_inf_f);
              }
            }
          }

          // Optional compact block-max reduction into super-tile 64-lane accumulator.
          if (block_size > 0) {
            const float64 bm = reduce_tile_block_max(score64, block_size, mx1, mx2, mx4, lid);
            const uint64 is_head = v_u32_sel_eq_u32_b(lid & (unsigned)(block_size - 1), 0u, 1u, 0u);
            const StPacked64 pk_bm = st_left_pack_64((uint64)bm, lid, is_head, lid,
                                                     mr1, mr2, mr4, ml1, ml2, ml4);
            const uint64 rv = st_rot_right_var_u32(pk_bm.val, bmax_pos, lid);
            const uint64 end_p = bmax_pos + pk_bm.cnt;
            const uint64 in_m = v_u32_sel_geq_u32_b(lid, bmax_pos,
                                                    v_u32_sel_less_u32_b(lid, end_p, 1u, 0u), 0u);
            bmax_acc = v_u32_sel_eq_u32_b(in_m, 1u, rv, bmax_acc);
            bmax_pos = end_p;
          }

          // Append tile to VLM streaming Top-K buffer (mask out candidates that cannot beat thresh_k).
          if (c0 < row_len) {
            const uint64 tile_key = st_encode_f32_desc_u32((uint64)score64, idx64);
            const uint64 keep_cand = v_u32_sel_less_u32_b(tile_key, thresh_k, 1u, 0u);
            const uint64 cand_val = v_u32_sel_eq_u32_b(keep_cand, 1u, (uint64)score64, neg_inf_v);
            const uint64 cand_idx = v_u32_sel_eq_u32_b(keep_cand, 1u, (uint64)idx64, neg_one_v);
            buf_val[buf_vecs] = cand_val;
            buf_idx[buf_vecs] = cand_idx;
            ++buf_vecs;
            if (buf_vecs == cap_vecs) {
              thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                           tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
              buf_vecs = n_keep;
            }
          }
        }

        // Flush super-tile's active block maxima only (strictly O(valid_blocks), zero trailing -inf).
        if (block_size > 0) {
          const int blk0 = u << 6;
          if (blk0 < valid_blocks) {
            const int rem = valid_blocks - blk0;
            if (rem >= 64) {
              v_f32_st_tnsr((int5){blk0, b, 0, 0, 0}, out_block_max, (float64)bmax_acc);
            } else {
              v_f32_st_tnsr_partial((int5){blk0, b, 0, 0, 0}, out_block_max, (float64)bmax_acc,
                                    (char)(rem - 1), 0);
            }
          }
        }
      }

      // Finalize split Top-K into buf_val[0..n_keep-1] / buf_idx[0..n_keep-1].
      if (buf_vecs == 0) {
        for (int bi = 0; bi < n_keep; ++bi) {
          buf_val[bi] = neg_inf_v;
          buf_idx[bi] = neg_one_v;
        }
      } else {
        // Always run final prune so even buf_vecs <= n_keep compacts out invalid (-1) holes
        // and enforces exact k-length padding.
        thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                     tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
      }

      // Store split outputs (either SRAM partials when num_splits > 1, or direct final output).
      const int store_vals = (num_splits > 1) || (emit_vals != 0);
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (c >= k_out) break;
        const int rem = s_i32_min(64, k_out - c);
        const int5 pos = {c, s, b, 0, 0};
        if (rem == 64) {
          if (store_vals != 0) v_u32_st_tnsr(pos, out_vals, buf_val[bi]);
          v_u32_st_tnsr(pos, out_idx, buf_idx[bi]);
        } else {
          if (store_vals != 0) v_u32_st_tnsr_partial(pos, out_vals, buf_val[bi], (char)(rem - 1), 0);
          v_u32_st_tnsr_partial(pos, out_idx, buf_idx[bi], (char)(rem - 1), 0);
        }
      }
    }
  }
}
