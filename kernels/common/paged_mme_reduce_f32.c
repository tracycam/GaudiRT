// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Fused Head-Weighted Reduction, Block-Max & Online Streaming Top-K
// for Unified MME-Tiled Paged Scoring (zero [B, max_cols] score materialization!):
//   dots_sram     : {tile_k, H, batch} FP32          (MME output with hardware ReLU applied)
//   weights       : {H, batch} BF16 or FP32          (weights_bf16 != 0 => BF16)
//   mask_sram     : {tile_k, batch} INT32            (logical col c if valid, else -1)
//   row_lens      : {batch} INT32                    (used when has_row_lens != 0)
//   req_rows      : {batch} INT32                    (used when indirect != 0)
//   out_vals_sram : {k_aligned, num_splits, batch} FP32  (running state when is_running!=0, else tile split partial)
//   out_idx_sram  : {k_aligned, num_splits, batch} INT32
//   out_block_max : {max_blocks, batch} FP32         (written only when block_size > 0 && blk < valid_blocks)
//
// Properties:
//   - Strictly O(B * (tile_k * (D + H) + num_splits * k)) SRAM: independent of max_cols!
//   - 4x-unrolled pure SRAM vector FMAs + in-VLM 0-LUT streaming Top-K (`st_vlm_prune_topk`).
//   - Preserves exact ascending logical column order and deterministic smallest-index tie-breaking.
//   - Zero trailing -inf writes past valid_blocks (strictly O(row_len[b])).

#define ST_MAX_K_VECS   16
#define ST_MAX_BUF_VECS 32
#include "topk_stream_vlm.h"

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

void main(tensor dots_sram, tensor weights, tensor mask_sram,
          tensor row_lens, tensor req_rows,
          tensor out_vals_sram, tensor out_idx_sram, tensor out_block_max,
          tensor tile_meta, tensor part_vals_sram, tensor part_idx_sram,
          int batch, int H, int max_cols, int tile_col0, int tile_k, int tile_idx,
          int k, int num_splits, int weights_bf16, int has_row_lens,
          int indirect, int num_table_rows, int block_size,
          int emit_vals, int is_running, int use_compact) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const int unit_tiles = (block_size > 0) ? block_size : 1;
  const int n_units = tile_k / (unit_tiles << 6);
  const int n_keep = (k + 63) >> 6;
  const int allow_short = (emit_vals == 0) && (block_size == 0);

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

  float w_slm[128];
  uint64 buf_val[ST_MAX_BUF_VECS];
  uint64 buf_idx[ST_MAX_BUF_VECS];
  uint64 tmp_val[ST_MAX_K_VECS];
  uint64 tmp_idx[ST_MAX_K_VECS];

  // Unified iteration:
  //   use_compact == 0: outer loop over (b in [beg[1], b_end), s in [beg[0], s_end)), compact_r = b
  //   use_compact != 0: persistent work loop over wi in [0, active_b * dyn_splits) across
  //                     n_workers = get_dim_size_grid (1 when force_row_grouped_bmax else 24)
  int total_work = 0;
  int w_start = 0;
  int w_step = 1;
  int eff_splits = num_splits;
  int s_end_nc = s_i32_min(end[0], num_splits);
  int b_end_nc = s_i32_min(end[1], batch);

  if (use_compact != 0) {
    const int active_b = s_i32_ld_g(gen_addr((int5){0, tile_idx, 0, 0, 0}, tile_meta));
    eff_splits = s_i32_ld_g(gen_addr((int5){1, tile_idx, 0, 0, 0}, tile_meta));
    if (active_b <= 0 || eff_splits <= 0) return;
    total_work = active_b * eff_splits;
    w_start = beg[0];
    // Launch grid[0] is 1 when force_row_grouped_bmax (box={1}), else 24 (box={1}).
    // `num_splits` carries n_workers (1 or 24) in compact mode!
    w_step = (num_splits > 0) ? num_splits : 24;
    if (w_start < 0 || w_start >= w_step) return;
  } else {
    const int nb_loc = s_i32_max(0, b_end_nc - beg[1]);
    const int ns_loc = s_i32_max(0, s_end_nc - beg[0]);
    total_work = nb_loc * ns_loc;
  }

  int cached_orig_b = -1;
  int eff_len = 0;
  int valid_blocks = 0;
  int is_fast = 0;

  for (int wi = w_start; wi < total_work; wi += w_step) {
    int compact_r = 0;
    int orig_b = 0;
    int s = 0;
    int write_to_part = 0;
    if (use_compact != 0) {
      compact_r = wi / eff_splits;
      s = wi - compact_r * eff_splits;
      orig_b = s_i32_ld_g(gen_addr((int5){2 + compact_r, tile_idx, 0, 0, 0}, tile_meta));
      write_to_part = (eff_splits > 1) ? 1 : 0;
    } else {
      const int ns_loc = s_end_nc - beg[0];
      const int lb = wi / ns_loc;
      const int ls = wi - lb * ns_loc;
      orig_b = beg[1] + lb;
      compact_r = orig_b;
      s = beg[0] + ls;
      write_to_part = (is_running == 0) ? 1 : 0;
    }

    if (orig_b != cached_orig_b) {
      cached_orig_b = orig_b;
      eff_len = max_cols;
      if (has_row_lens != 0) {
        eff_len = s_i32_ld_g(gen_addr((int5){orig_b, 0, 0, 0, 0}, row_lens));
        eff_len = s_i32_min(max_cols, s_i32_max(0, eff_len));
      }
      if (indirect != 0) {
        const int req_r = s_i32_ld_g(gen_addr((int5){orig_b, 0, 0, 0, 0}, req_rows));
        if (req_r < 0 || req_r >= num_table_rows) eff_len = 0;
      }
      is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
      valid_blocks = (block_size > 0) ? ((eff_len + block_size - 1) / block_size) : 0;
      if (is_fast == 0 && tile_col0 < eff_len) {
        if (weights_bf16 != 0) {
          for (int h = 0; h < H; ++h) {
            w_slm[h] = (float)s_bf16_ld_g(gen_addr((int5){h, orig_b, 0, 0, 0}, weights));
          }
        } else {
          for (int h = 0; h < H; ++h) {
            w_slm[h] = s_f32_ld_g(gen_addr((int5){h, orig_b, 0, 0, 0}, weights));
          }
        }
      }
    }

    if (is_fast != 0) continue;

    if (tile_col0 >= eff_len) {
      if (write_to_part != 0) {
        if (use_compact != 0) {
          v_u32_st_tnsr((int5){0, wi, 0, 0, 0}, part_idx_sram, neg_one_v);
        } else {
          v_u32_st_tnsr((int5){0, s, orig_b, 0, 0}, out_idx_sram, neg_one_v);
        }
      }
      continue;
    }

    const int u_beg = (n_units * s) / eff_splits;
    const int u_end = (n_units * (s + 1)) / eff_splits;
    const int first_col = tile_col0 + ((u_beg * unit_tiles) << 6);

    if (u_beg >= u_end || first_col >= eff_len) {
      if (write_to_part != 0) {
        if (use_compact != 0) {
          v_u32_st_tnsr((int5){0, wi, 0, 0, 0}, part_idx_sram, neg_one_v);
        } else {
          v_u32_st_tnsr((int5){0, s, orig_b, 0, 0}, out_idx_sram, neg_one_v);
        }
      }
      continue;
    }

    int buf_vecs = 0;
    int needs_final_prune = 0;
    uint64 thresh_k = (uint64)0xffffffffu;

    if (write_to_part == 0 && tile_idx > 0) {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int c = bi << 6;
        if (s_i32_ld_g(gen_addr((int5){c, 0, orig_b, 0, 0}, out_idx_sram)) < 0) break;
        const int5 rpos = {c, 0, orig_b, 0, 0};
        buf_val[buf_vecs] = v_u32_ld_tnsr_b(rpos, out_vals_sram);
        buf_idx[buf_vecs] = v_u32_ld_tnsr_b(rpos, out_idx_sram);
        ++buf_vecs;
      }
      if (buf_vecs > 0) needs_final_prune = 1;
    }

    // Unified loop with trailing `u == u_end` final-prune iteration so `st_vlm_prune_topk`
    // is inlined once instead of twice (keeps `.text` under 64 KiB I-cache, 0 change to FMA loop).
    #pragma clang loop unroll(disable)
    for (int u = u_beg; u <= u_end; ++u) {
      const int is_final_pass = (u == u_end);
      if (!is_final_pass) {
        const int u_col0 = tile_col0 + ((u * unit_tiles) << 6);
        if (u_col0 >= eff_len) {
          u = u_end - 1;
          continue;
        }
      }

      uint64 bmax_acc = neg_inf_v;
      uint64 bmax_pos = 0u;
      const int ut_lim = is_final_pass ? 1 : unit_tiles;

      #pragma clang loop unroll(disable)
      for (int ut = 0; ut < ut_lim; ++ut) {
        int need_prune = 0;
        float64 score64 = (float64)neg_inf_f;

        if (!is_final_pass) {
          const int tc0 = (u * unit_tiles + ut) << 6;
          const int c0 = tile_col0 + tc0;

          if (c0 < eff_len) {
            const int64 idx64 = (int64)v_u32_ld_tnsr_b((int5){tc0, compact_r, 0, 0, 0}, mask_sram);
            float64 acc0 = (float64)0.0f, acc1 = (float64)0.0f;
            float64 acc2 = (float64)0.0f, acc3 = (float64)0.0f;
            int h = 0;
            #pragma clang loop unroll(disable)
            for (; h + 4 <= H; h += 4) {
              const float64 d0 = v_f32_ld_tnsr_b((int5){tc0, h + 0, compact_r, 0, 0}, dots_sram);
              const float64 d1 = v_f32_ld_tnsr_b((int5){tc0, h + 1, compact_r, 0, 0}, dots_sram);
              const float64 d2 = v_f32_ld_tnsr_b((int5){tc0, h + 2, compact_r, 0, 0}, dots_sram);
              const float64 d3 = v_f32_ld_tnsr_b((int5){tc0, h + 3, compact_r, 0, 0}, dots_sram);
              acc0 = v_f32_mac_b(d0, w_slm[h + 0], acc0, 0);
              acc1 = v_f32_mac_b(d1, w_slm[h + 1], acc1, 0);
              acc2 = v_f32_mac_b(d2, w_slm[h + 2], acc2, 0);
              acc3 = v_f32_mac_b(d3, w_slm[h + 3], acc3, 0);
            }
            float64 acc = ((acc0 + acc1) + acc2) + acc3;
            #pragma clang loop unroll(disable)
            for (; h < H; ++h) {
              const float64 d0 = v_f32_ld_tnsr_b((int5){tc0, h, compact_r, 0, 0}, dots_sram);
              acc = v_f32_mac_b(d0, w_slm[h], acc, 0);
            }
            score64 = v_f32_sel_geq_i32_b(idx64, 0, acc, neg_inf_f);

            const uint64 raw_u = (uint64)score64;
            const uint64 key = st_encode_f32_desc_u32(raw_u, idx64);
            const uint64 keep = v_u32_sel_less_u32_b(key, thresh_k, 1u, 0u);
            buf_val[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, raw_u, neg_inf_v);
            buf_idx[buf_vecs] = v_u32_sel_eq_u32_b(keep, 1u, (uint64)idx64, neg_one_v);
            ++buf_vecs;
            needs_final_prune = 1;
            if (buf_vecs == ST_MAX_BUF_VECS) {
              need_prune = 1;
            }
          }
        } else {
          if (buf_vecs > 0 && needs_final_prune != 0) {
            need_prune = 1;
          }
        }

        if (need_prune != 0) {
          thresh_k = st_vlm_prune_topk(buf_val, buf_idx, buf_vecs, k, n_keep,
                                       tmp_val, tmp_idx, lid, mr1, mr2, mr4, ml1, ml2, ml4);
          buf_vecs = n_keep;
          needs_final_prune = 0;
        }

        if (!is_final_pass && block_size > 0) {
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

      if (!is_final_pass && block_size > 0) {
        const int blk0 = (tile_col0 / block_size) + (u << 6);
        if (blk0 < valid_blocks) {
          const int rem = valid_blocks - blk0;
          if (rem >= 64) {
            v_f32_st_tnsr((int5){blk0, orig_b, 0, 0, 0}, out_block_max, (float64)bmax_acc);
          } else {
            v_f32_st_tnsr_partial((int5){blk0, orig_b, 0, 0, 0}, out_block_max, (float64)bmax_acc,
                                  (char)(rem - 1), 0);
          }
        }
      }
    }

    if (buf_vecs == 0) {
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < n_keep; ++bi) {
        buf_val[bi] = neg_inf_v;
        buf_idx[bi] = neg_one_v;
      }
    }

    if (use_compact != 0 && write_to_part != 0) {
      for (int bi = 0; bi < n_keep; ++bi) {
        const int5 pos = {bi << 6, wi, 0, 0, 0};
        v_u32_st_tnsr(pos, part_vals_sram, buf_val[bi]);
        v_u32_st_tnsr(pos, part_idx_sram, buf_idx[bi]);
      }
    } else {
      const int dst_s = (write_to_part != 0) ? s : 0;
      for (int bi = 0; bi < n_keep; ++bi) {
        const int5 pos = {bi << 6, dst_s, orig_b, 0, 0};
        v_u32_st_tnsr(pos, out_vals_sram, buf_val[bi]);
        v_u32_st_tnsr(pos, out_idx_sram, buf_idx[bi]);
      }
    }
  }
}
