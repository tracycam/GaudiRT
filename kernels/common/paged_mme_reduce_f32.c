// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Head-Weighted Reduction & Block-Max Epilogue for MME-Tiled Paged Scoring:
//   dots_sram     : {tile_k, H, batch} FP32      (MME output with hardware ReLU already applied!)
//   weights       : {H, batch} BF16 or FP32      (weights_bf16 != 0 => BF16)
//   mask_sram     : {tile_k, batch} INT32        (logical col c if valid, else -1)
//   row_lens      : {batch} INT32                (used when has_row_lens != 0)
//   reduced_sram  : {reduced_cols, batch} UINT32 (FP32 bits if valid, 0xff800001u sentinel if invalid)
//   out_block_max : {max_blocks, batch} FP32     (written only when block_size > 0 && blk < valid_blocks)
//
// Properties:
//   - 4x-unrolled pure SRAM vector FMAs (32 FMAs per 64 keys vs 4096 in TPC-only scoring).
//   - Zero trailing -inf writes past valid_blocks (strictly O(row_len[b])).
//   - Cacheline-disjoint super-tile partitioning (`unit_tiles = block_size` when block_size > 0).

#include "topk_stream_vlm.h"

#define PMR_INVALID_SENTINEL 0xff800001u

static inline float64 pmr_reduce_tile_block_max(float64 s, int block_size,
                                                uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  float64 m = s;
  if (block_size >= 2) m = v_f32_max_b(m, (float64)st_shuf8_u32((uint64)m, mx1));
  if (block_size >= 4) m = v_f32_max_b(m, (float64)st_shuf8_u32((uint64)m, mx2));
  if (block_size >= 8) m = v_f32_max_b(m, (float64)st_shuf8_u32((uint64)m, mx4));
  if (block_size >= 16) {
    const int all_dg = SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const float64 sw = v_f32_mov_group_b(m, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | all_dg, 0);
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
  return m;
}

void main(tensor dots_sram, tensor weights, tensor mask_sram, tensor row_lens,
          tensor reduced_sram, tensor out_block_max,
          int batch, int H, int max_cols, int tile_col0, int tile_k,
          int weights_bf16, int has_row_lens, int k, int block_size,
          int emit_vals, int bmax_skip_thresh) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const int unit_tiles = (block_size > 0) ? block_size : 1;
  const int n_units = tile_k / (unit_tiles << 6);
  const int total_items = batch * n_units;
  const int i_end = s_i32_min(end[0], total_items);

  const float neg_inf_f = -1.0f / 0.0f;
  const uint64 neg_inf_v = (uint64)0xff800000u;
  const uint64 inv_sent_v = (uint64)PMR_INVALID_SENTINEL;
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

  float w_slm[128];
  int cached_b = -1;
  int row_len = 0;
  int valid_blocks = 0;
  int short_circuit = 0;

  for (int item = beg[0]; item < i_end; ++item) {
    const int b = item / n_units;
    const int u = item - b * n_units;
    if (b != cached_b) {
      cached_b = b;
      row_len = max_cols;
      if (has_row_lens != 0) {
        row_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
        row_len = s_i32_min(max_cols, s_i32_max(0, row_len));
      }
      valid_blocks = (block_size > 0) ? ((row_len + block_size - 1) / block_size) : 0;
      short_circuit =
          (emit_vals == 0) && (row_len <= k) &&
          ((block_size == 0) || (valid_blocks <= bmax_skip_thresh));
      if (tile_col0 < row_len && short_circuit == 0) {
        if (weights_bf16 != 0) {
          for (int h = 0; h < H; ++h) {
            w_slm[h] = (float)s_bf16_ld_g(gen_addr((int5){h, b, 0, 0, 0}, weights));
          }
        } else {
          for (int h = 0; h < H; ++h) {
            w_slm[h] = s_f32_ld_g(gen_addr((int5){h, b, 0, 0, 0}, weights));
          }
        }
      }
    }
    if (tile_col0 >= row_len) continue;
    const int u_col0 = tile_col0 + ((u * unit_tiles) << 6);
    if (u_col0 >= row_len) continue;

    uint64 bmax_acc = neg_inf_v;
    uint64 bmax_pos = 0u;

    for (int ut = 0; ut < unit_tiles; ++ut) {
      const int tc0 = (u * unit_tiles + ut) << 6;
      const int c0 = tile_col0 + tc0;
      float64 score64 = (float64)neg_inf_f;

      if (c0 < row_len) {
        const int64 idx64 = (int64)v_u32_ld_tnsr_b((int5){tc0, b, 0, 0, 0}, mask_sram);
        if (short_circuit != 0) {
          score64 = v_f32_sel_geq_i32_b(idx64, 0, 0.0f, neg_inf_f);
          const uint64 red_u32 = v_u32_sel_geq_i32_b(idx64, 0, 0u, inv_sent_v);
          v_u32_st_tnsr((int5){c0, b, 0, 0, 0}, reduced_sram, red_u32);
        } else {
          float64 acc0 = (float64)0.0f, acc1 = (float64)0.0f;
          float64 acc2 = (float64)0.0f, acc3 = (float64)0.0f;
          int h = 0;
          #pragma clang loop unroll(disable)
          for (; h + 4 <= H; h += 4) {
            const float64 d0 = v_f32_ld_tnsr_b((int5){tc0, h + 0, b, 0, 0}, dots_sram);
            const float64 d1 = v_f32_ld_tnsr_b((int5){tc0, h + 1, b, 0, 0}, dots_sram);
            const float64 d2 = v_f32_ld_tnsr_b((int5){tc0, h + 2, b, 0, 0}, dots_sram);
            const float64 d3 = v_f32_ld_tnsr_b((int5){tc0, h + 3, b, 0, 0}, dots_sram);
            acc0 = v_f32_mac_b(d0, w_slm[h + 0], acc0, 0);
            acc1 = v_f32_mac_b(d1, w_slm[h + 1], acc1, 0);
            acc2 = v_f32_mac_b(d2, w_slm[h + 2], acc2, 0);
            acc3 = v_f32_mac_b(d3, w_slm[h + 3], acc3, 0);
          }
          float64 acc = ((acc0 + acc1) + acc2) + acc3;
          for (; h < H; ++h) {
            const float64 d0 = v_f32_ld_tnsr_b((int5){tc0, h, b, 0, 0}, dots_sram);
            acc = v_f32_mac_b(d0, w_slm[h], acc, 0);
          }
          score64 = v_f32_sel_geq_i32_b(idx64, 0, acc, neg_inf_f);
          const uint64 red_u32 = v_u32_sel_geq_i32_b(idx64, 0, (uint64)acc, inv_sent_v);
          v_u32_st_tnsr((int5){c0, b, 0, 0, 0}, reduced_sram, red_u32);
        }
      }

      if (block_size > 0) {
        const float64 bm = pmr_reduce_tile_block_max(score64, block_size, mx1, mx2, mx4);
        const uint64 is_head = v_u32_sel_eq_u32_b(lid & (unsigned)(block_size - 1), 0u, 1u, 0u);
        const StPacked64 pk_bm = st_left_pack_64((uint64)bm, lid, is_head, lid,
                                                 mr1, mr2, mr4, ml1, ml2, ml4);
        const uint64 rv = st_rot_right_var_u32(pk_bm.val, bmax_pos, lid);
        const uint64 end_p = bmax_pos + pk_bm.cnt;
        const uint64 in_m = v_u32_sel_geq_u32_b(
            lid, bmax_pos, v_u32_sel_less_u32_b(lid, end_p, 1u, 0u), 0u);
        bmax_acc = v_u32_sel_eq_u32_b(in_m, 1u, rv, bmax_acc);
        bmax_pos = end_p;
      }
    }

    if (block_size > 0) {
      const int blk0 = (tile_col0 / block_size) + (u << 6);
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
}
