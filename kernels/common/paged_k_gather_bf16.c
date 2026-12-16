// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Storage/Compute-Orthogonal Paged Key Tile Gather into On-Chip BF16 SRAM:
//   KV_FORMAT == 0 : k_pool {D/2, num_pool_rows} UINT32 (packed BF16 pairs), k_sram {D/2, tile_k, batch} UINT32
//   KV_FORMAT == 1 : k_pool {D,   num_pool_rows} FP8_143 + k_scale {D/32, num_pool_rows} UINT8,
//                    k_sram {D, tile_k, batch} BF16
//   KV_FORMAT == 2 : k_pool {D/2, num_pool_rows} UINT8 + k_scale {D/32, num_pool_rows} UINT8,
//                    k_sram {D, tile_k, batch} BF16
//   slot_table : {table_cols, num_table_rows} INT32 (indirect) OR {max_cols, batch} INT32 (direct)
//   req_rows   : {batch} INT32                (used when indirect != 0)
//   row_lens   : {batch} INT32                (used when has_row_lens != 0)
//   mask_sram  : {tile_k, batch} INT32        (logical col c if valid, else -1)
//
// Properties:
//   - 1D flattened (batch * n_chunks) grid saturating all 24 TPC cores for any batch size.
//   - Device-side row_len skip and mathematical short-circuit (0 HBM key reads when short-circuited).

#include "topk_stream_vlm.h"
#include "tpc_kv_codec.h"

static inline int pg_lookup_slot(tensor slot_table, int indirect, int req_r, int b,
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

static inline void pg_compact_copy_q(tensor q_in, tensor q_compact, tensor tile_meta,
                                     int cid, int active_b, int num_heads, int d_pairs,
                                     int tile_idx) {
  const int total_qh = active_b * num_heads;
  for (int qi = cid; qi < total_qh; qi += 24) {
    const int r = qi / num_heads;
    const int h = qi - r * num_heads;
    const int orig_b = s_i32_ld_g(gen_addr((int5){2 + r, tile_idx, 0, 0, 0}, tile_meta));
    for (int dp = 0; dp < d_pairs; dp += 64) {
      const int rem_d = s_i32_min(64, d_pairs - dp);
      if (rem_d == 64) {
        const uint64 qv = v_u32_ld_tnsr_b((int5){dp, h, orig_b, 0, 0}, q_in);
        v_u32_st_tnsr((int5){dp, h, r, 0, 0}, q_compact, qv);
      } else {
        const char cnt = (char)(rem_d - 1);
        const uint64 qv = v_u32_ld_tnsr_partial_b((int5){dp, h, orig_b, 0, 0}, q_in, cnt, 0);
        v_u32_st_tnsr_partial((int5){dp, h, r, 0, 0}, q_compact, qv, cnt, 0);
      }
    }
  }
}

#if KV_FORMAT == 0

void main(tensor k_pool, tensor slot_table, tensor req_rows, tensor row_lens,
          tensor k_sram, tensor mask_sram,
          tensor q_in, tensor q_compact, tensor tile_meta,
          int batch, int D, int num_pool_rows, int max_cols,
          int tile_col0, int tile_k, int indirect, int slot_stride,
          int slot_shift, int has_row_lens, int k, int block_size,
          int emit_vals, int use_compact, int tile_idx, int num_heads) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_chunks = tile_k >> 6;
  const int d_pairs = D >> 1;

  int i_beg = beg[0];
  int i_end = s_i32_min(end[0], batch * n_chunks);
  if (use_compact != 0) {
    const int cid = beg[0];
    if (cid < 0 || cid >= 24) return;
    const int active_b = s_i32_ld_g(gen_addr((int5){0, tile_idx, 0, 0, 0}, tile_meta));
    if (active_b <= 0) return;
    pg_compact_copy_q(q_in, q_compact, tile_meta, cid, active_b, num_heads, d_pairs, tile_idx);
    const int total_items = active_b * n_chunks;
    i_beg = (total_items * cid) / 24;
    i_end = (total_items * (cid + 1)) / 24;
  }

  const int table_cols = get_dim_size(slot_table, 0);
  const int num_table_rows = get_dim_size(slot_table, 1);
  const int allow_short = (emit_vals == 0) && (block_size == 0);
  const uint64 lid = read_lane_id_4b_b();
  const uint64 neg_one_v = (uint64)0xffffffffu;

  int slots_slm[64];
  int cached_r = -1;
  int orig_b = -1;
  int req_r = -1;
  int eff_len = 0;
  int is_fast = 0;

  for (int item = i_beg; item < i_end; ++item) {
    const int r = item / n_chunks;
    const int tc = item - r * n_chunks;
    if (r != cached_r) {
      cached_r = r;
      orig_b = (use_compact != 0)
                   ? s_i32_ld_g(gen_addr((int5){2 + r, tile_idx, 0, 0, 0}, tile_meta))
                   : r;
      req_r = orig_b;
      if (indirect != 0) {
        req_r = s_i32_ld_g(gen_addr((int5){orig_b, 0, 0, 0, 0}, req_rows));
        if (req_r < 0 || req_r >= num_table_rows) req_r = -1;
      }
      int row_len = max_cols;
      if (has_row_lens != 0) {
        row_len = s_i32_ld_g(gen_addr((int5){orig_b, 0, 0, 0, 0}, row_lens));
        row_len = s_i32_min(max_cols, s_i32_max(0, row_len));
      }
      eff_len = (indirect != 0 && req_r < 0) ? 0 : row_len;
      is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
    }

    const int tc0 = tc << 6;
    const int c0 = tile_col0 + tc0;
    if (is_fast != 0 || c0 >= eff_len) {
      v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, neg_one_v);
      continue;
    }

    const int n_valid_c = s_i32_min(64, eff_len - c0);

    if (d_pairs == 64 && n_valid_c == 64 && indirect == 0) {
      int all_valid = 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 64; j += 4) {
        int5 sc = {c0 + j, orig_b, 0, 0, 0};
        int s0 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] = c0 + j + 1;
        int s1 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] = c0 + j + 2;
        int s2 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] = c0 + j + 3;
        int s3 = s_i32_ld_g(gen_addr(sc, slot_table));
        if ((unsigned)s0 >= (unsigned)num_pool_rows) { s0 = -1; all_valid = 0; }
        if ((unsigned)s1 >= (unsigned)num_pool_rows) { s1 = -1; all_valid = 0; }
        if ((unsigned)s2 >= (unsigned)num_pool_rows) { s2 = -1; all_valid = 0; }
        if ((unsigned)s3 >= (unsigned)num_pool_rows) { s3 = -1; all_valid = 0; }
        slots_slm[j + 0] = s0; slots_slm[j + 1] = s1;
        slots_slm[j + 2] = s2; slots_slm[j + 3] = s3;

        int5 kp = {0, s0, 0, 0, 0};
        const uint64 k0 = v_u32_ld_tnsr_b(kp, k_pool); kp[1] = s1;
        const uint64 k1 = v_u32_ld_tnsr_b(kp, k_pool); kp[1] = s2;
        const uint64 k2 = v_u32_ld_tnsr_b(kp, k_pool); kp[1] = s3;
        const uint64 k3 = v_u32_ld_tnsr_b(kp, k_pool);

        int5 op = {0, tc0 + j, r, 0, 0};
        v_u32_st_tnsr(op, k_sram, k0); op[1] = tc0 + j + 1;
        v_u32_st_tnsr(op, k_sram, k1); op[1] = tc0 + j + 2;
        v_u32_st_tnsr(op, k_sram, k2); op[1] = tc0 + j + 3;
        v_u32_st_tnsr(op, k_sram, k3);
      }
      int64 mask_v = (int64)(lid + (unsigned)c0);
      if (all_valid == 0) {
        uint64 vm = (uint64)0u;
        for (int jj = 0; jj < 64; ++jj) {
          const unsigned ok = (slots_slm[jj] >= 0) ? 1u : 0u;
          vm = v_u32_sel_eq_u32_b(lid, (unsigned)jj, ok, vm);
        }
        mask_v = v_i32_sel_eq_u32_b(vm, 1u, mask_v, -1);
      }
      v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, (uint64)mask_v);
      continue;
    }

    if (d_pairs == 64 && n_valid_c == 64 && indirect != 0 && ((c0 + 63) * slot_stride < table_cols)) {
      int all_valid = 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 64; j += 4) {
        int5 sc = {(c0 + j) * slot_stride, req_r, 0, 0, 0};
        int s0 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] += slot_stride;
        int s1 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] += slot_stride;
        int s2 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] += slot_stride;
        int s3 = s_i32_ld_g(gen_addr(sc, slot_table));
        s0 = (s0 >= 0) ? (s0 >> slot_shift) : -1;
        s1 = (s1 >= 0) ? (s1 >> slot_shift) : -1;
        s2 = (s2 >= 0) ? (s2 >> slot_shift) : -1;
        s3 = (s3 >= 0) ? (s3 >> slot_shift) : -1;
        if ((unsigned)s0 >= (unsigned)num_pool_rows) { s0 = -1; all_valid = 0; }
        if ((unsigned)s1 >= (unsigned)num_pool_rows) { s1 = -1; all_valid = 0; }
        if ((unsigned)s2 >= (unsigned)num_pool_rows) { s2 = -1; all_valid = 0; }
        if ((unsigned)s3 >= (unsigned)num_pool_rows) { s3 = -1; all_valid = 0; }
        slots_slm[j + 0] = s0; slots_slm[j + 1] = s1;
        slots_slm[j + 2] = s2; slots_slm[j + 3] = s3;

        int5 kp = {0, s0, 0, 0, 0};
        const uint64 k0 = v_u32_ld_tnsr_b(kp, k_pool); kp[1] = s1;
        const uint64 k1 = v_u32_ld_tnsr_b(kp, k_pool); kp[1] = s2;
        const uint64 k2 = v_u32_ld_tnsr_b(kp, k_pool); kp[1] = s3;
        const uint64 k3 = v_u32_ld_tnsr_b(kp, k_pool);

        int5 op = {0, tc0 + j, r, 0, 0};
        v_u32_st_tnsr(op, k_sram, k0); op[1] = tc0 + j + 1;
        v_u32_st_tnsr(op, k_sram, k1); op[1] = tc0 + j + 2;
        v_u32_st_tnsr(op, k_sram, k2); op[1] = tc0 + j + 3;
        v_u32_st_tnsr(op, k_sram, k3);
      }
      int64 mask_v = (int64)(lid + (unsigned)c0);
      if (all_valid == 0) {
        uint64 vm = (uint64)0u;
        for (int jj = 0; jj < 64; ++jj) {
          const unsigned ok = (slots_slm[jj] >= 0) ? 1u : 0u;
          vm = v_u32_sel_eq_u32_b(lid, (unsigned)jj, ok, vm);
        }
        mask_v = v_i32_sel_eq_u32_b(vm, 1u, mask_v, -1);
      }
      v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, (uint64)mask_v);
      continue;
    }

    int all_valid = (n_valid_c == 64) ? 1 : 0;
    for (int j = 0; j < n_valid_c; ++j) {
      const int sl = pg_lookup_slot(slot_table, indirect, req_r, orig_b, c0 + j,
                                    slot_stride, slot_shift, table_cols, num_pool_rows);
      slots_slm[j] = sl;
      if (sl < 0) all_valid = 0;
      for (int dp = 0; dp < d_pairs; dp += 64) {
        const int rem_d = s_i32_min(64, d_pairs - dp);
        const char cnt = (char)(rem_d - 1);
        const uint64 kv = (rem_d == 64)
            ? v_u32_ld_tnsr_b((int5){dp, sl, 0, 0, 0}, k_pool)
            : v_u32_ld_tnsr_partial_b((int5){dp, sl, 0, 0, 0}, k_pool, cnt, 0);
        if (rem_d == 64) {
          v_u32_st_tnsr((int5){dp, tc0 + j, r, 0, 0}, k_sram, kv);
        } else {
          v_u32_st_tnsr_partial((int5){dp, tc0 + j, r, 0, 0}, k_sram, kv, cnt, 0);
        }
      }
    }

    int64 mask_v = (int64)(lid + (unsigned)c0);
    if (all_valid == 0) {
      uint64 vm = (uint64)0u;
      for (int jj = 0; jj < n_valid_c; ++jj) {
        const unsigned ok = (slots_slm[jj] >= 0) ? 1u : 0u;
        vm = v_u32_sel_eq_u32_b(lid, (unsigned)jj, ok, vm);
      }
      mask_v = v_i32_sel_eq_u32_b(vm, 1u, mask_v, -1);
    }
    v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, (uint64)mask_v);
  }
}

#else  // KV_FORMAT == 1 (FP8_143) || KV_FORMAT == 2 (MXFP4)

static inline void pg_dequant_store_bf16(
    tensor k_pool, tensor k_scale, tensor k_sram,
    int sl, int D, int dst_j, int b,
    bfloat128 z128, uint64 dg_shift, uchar256 mxfp4_lut) {
  (void)mxfp4_lut;
  if (sl < 0) {
    for (int d = 0; d < D; d += 128) {
      const int rem = D - d;
      if (rem >= 128) {
        v_bf16_st_tnsr((int5){d, dst_j, b, 0, 0}, k_sram, z128);
      } else {
        v_bf16_st_tnsr_partial((int5){d, dst_j, b, 0, 0}, k_sram, z128, (char)(rem - 1), 0);
      }
    }
    return;
  }
#if KV_FORMAT == 1
  for (int d = 0; d < D; d += 128) {
    const int rem = D - d;
    const bfloat128 v = tpc_kv_dequant_128_2d_fp8(k_pool, k_scale, d, sl, D, rem, dg_shift);
    if (rem >= 128) {
      v_bf16_st_tnsr((int5){d, dst_j, b, 0, 0}, k_sram, v);
    } else {
      v_bf16_st_tnsr_partial((int5){d, dst_j, b, 0, 0}, k_sram, v, (char)(rem - 1), 0);
    }
  }
#else
  for (int d = 0; d < D; d += 256) {
    const int rem = D - d;
    const bfloat256 v = tpc_kv_dequant_256_2d_mxfp4(
        k_pool, k_scale, d, sl, D, rem, mxfp4_lut, dg_shift);
    const int rem0 = s_i32_min(rem, 128);
    if (rem0 >= 128) {
      v_bf16_st_tnsr((int5){d, dst_j, b, 0, 0}, k_sram, v.v1);
    } else {
      v_bf16_st_tnsr_partial((int5){d, dst_j, b, 0, 0}, k_sram, v.v1, (char)(rem0 - 1), 0);
    }
    if (rem > 128) {
      const int rem1 = s_i32_min(rem - 128, 128);
      if (rem1 >= 128) {
        v_bf16_st_tnsr((int5){d + 128, dst_j, b, 0, 0}, k_sram, v.v2);
      } else {
        v_bf16_st_tnsr_partial((int5){d + 128, dst_j, b, 0, 0}, k_sram, v.v2, (char)(rem1 - 1), 0);
      }
    }
  }
#endif
}

void main(tensor k_pool, tensor k_scale, tensor slot_table, tensor req_rows, tensor row_lens,
          tensor k_sram, tensor mask_sram,
          tensor q_in, tensor q_compact, tensor tile_meta,
          int batch, int D, int num_pool_rows, int max_cols,
          int tile_col0, int tile_k, int indirect, int slot_stride,
          int slot_shift, int has_row_lens, int k, int block_size,
          int emit_vals, int use_compact, int tile_idx, int num_heads) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_chunks = tile_k >> 6;
  const int d_pairs = D >> 1;

  int i_beg = beg[0];
  int i_end = s_i32_min(end[0], batch * n_chunks);
  if (use_compact != 0) {
    const int cid = beg[0];
    if (cid < 0 || cid >= 24) return;
    const int active_b = s_i32_ld_g(gen_addr((int5){0, tile_idx, 0, 0, 0}, tile_meta));
    if (active_b <= 0) return;
    pg_compact_copy_q(q_in, q_compact, tile_meta, cid, active_b, num_heads, d_pairs, tile_idx);
    const int total_items = active_b * n_chunks;
    i_beg = (total_items * cid) / 24;
    i_end = (total_items * (cid + 1)) / 24;
  }

  const int table_cols = get_dim_size(slot_table, 0);
  const int num_table_rows = get_dim_size(slot_table, 1);
  const int allow_short = (emit_vals == 0) && (block_size == 0);
  const uint64 lid = read_lane_id_4b_b();
  const uint64 neg_one_v = (uint64)0xffffffffu;
  const bfloat128 z128 = (bfloat128)0;
  const uint64 dg_shift = tpc_kv_dg_shift();
  const uchar256 sh0 = tpc_kv_make_scale_shuf16(0u);
#if KV_FORMAT == 2
  const uchar256 mxfp4_lut = tpc_kv_make_mxfp4_lut();
#else
  const uchar256 mxfp4_lut = (uchar256)0;
#endif

  int slots_slm[64];
  int cached_r = -1;
  int orig_b = -1;
  int req_r = -1;
  int eff_len = 0;
  int is_fast = 0;

  for (int item = i_beg; item < i_end; ++item) {
    const int r = item / n_chunks;
    const int tc = item - r * n_chunks;
    if (r != cached_r) {
      cached_r = r;
      orig_b = (use_compact != 0)
                   ? s_i32_ld_g(gen_addr((int5){2 + r, tile_idx, 0, 0, 0}, tile_meta))
                   : r;
      req_r = orig_b;
      if (indirect != 0) {
        req_r = s_i32_ld_g(gen_addr((int5){orig_b, 0, 0, 0, 0}, req_rows));
        if (req_r < 0 || req_r >= num_table_rows) req_r = -1;
      }
      int row_len = max_cols;
      if (has_row_lens != 0) {
        row_len = s_i32_ld_g(gen_addr((int5){orig_b, 0, 0, 0, 0}, row_lens));
        row_len = s_i32_min(max_cols, s_i32_max(0, row_len));
      }
      eff_len = (indirect != 0 && req_r < 0) ? 0 : row_len;
      is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
    }

    const int tc0 = tc << 6;
    const int c0 = tile_col0 + tc0;
    if (is_fast != 0 || c0 >= eff_len) {
      v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, neg_one_v);
      continue;
    }

    const int n_valid_c = s_i32_min(64, eff_len - c0);

    // 4-row unrolled branchless D == 128 hot path (relying on HW OOB zero-fill for slot == -1!).
    if (D == 128 && n_valid_c == 64 &&
        (indirect == 0 || ((c0 + 63) * slot_stride < table_cols))) {
      int all_valid = 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 64; j += 4) {
        int s0, s1, s2, s3;
        if (indirect == 0) {
          int5 sc = {c0 + j, orig_b, 0, 0, 0};
          s0 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] = c0 + j + 1;
          s1 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] = c0 + j + 2;
          s2 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] = c0 + j + 3;
          s3 = s_i32_ld_g(gen_addr(sc, slot_table));
        } else {
          int5 sc = {(c0 + j) * slot_stride, req_r, 0, 0, 0};
          s0 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] += slot_stride;
          s1 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] += slot_stride;
          s2 = s_i32_ld_g(gen_addr(sc, slot_table)); sc[0] += slot_stride;
          s3 = s_i32_ld_g(gen_addr(sc, slot_table));
          s0 = (s0 >= 0) ? (s0 >> slot_shift) : -1;
          s1 = (s1 >= 0) ? (s1 >> slot_shift) : -1;
          s2 = (s2 >= 0) ? (s2 >> slot_shift) : -1;
          s3 = (s3 >= 0) ? (s3 >> slot_shift) : -1;
        }
        if ((unsigned)s0 >= (unsigned)num_pool_rows) { s0 = -1; all_valid = 0; }
        if ((unsigned)s1 >= (unsigned)num_pool_rows) { s1 = -1; all_valid = 0; }
        if ((unsigned)s2 >= (unsigned)num_pool_rows) { s2 = -1; all_valid = 0; }
        if ((unsigned)s3 >= (unsigned)num_pool_rows) { s3 = -1; all_valid = 0; }
        slots_slm[j + 0] = s0; slots_slm[j + 1] = s1;
        slots_slm[j + 2] = s2; slots_slm[j + 3] = s3;

        const uchar256 sr0 = v_u8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, k_scale);
        const uchar256 sr1 = v_u8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, k_scale);
        const uchar256 sr2 = v_u8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, k_scale);
        const uchar256 sr3 = v_u8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, k_scale);
#if KV_FORMAT == 1
        const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
        const bfloat128 b0 = v_convert_f8_to_bf16_b(a0);
        const bfloat128 b1 = v_convert_f8_to_bf16_b(a1);
        const bfloat128 b2 = v_convert_f8_to_bf16_b(a2);
        const bfloat128 b3 = v_convert_f8_to_bf16_b(a3);
#else
        const uchar256 r0 = v_u8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 r1 = v_u8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 r2 = v_u8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 r3 = v_u8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, k_pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
        const uchar256 i0 = (r0 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 i1 = (r1 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 i2 = (r2 & (uchar256)0x0F) | (uchar256)0x80;
        const uchar256 i3 = (r3 & (uchar256)0x0F) | (uchar256)0x80;
        const bfloat128 b0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i0, 0, i0), SW_LINEAR).v1;
        const bfloat128 b1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i1, 0, i1), SW_LINEAR).v1;
        const bfloat128 b2 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i2, 0, i2), SW_LINEAR).v1;
        const bfloat128 b3 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i3, 0, i3), SW_LINEAR).v1;
#endif
        bfloat128 o0, o1, o2, o3;
        TPC_KV_APPLY_UE8M0_QUAD_ROWS128(sr0, sr1, sr2, sr3, sh0, b0, b1, b2, b3, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){0, tc0 + j + 0, r, 0, 0}, k_sram, o0);
        v_bf16_st_tnsr((int5){0, tc0 + j + 1, r, 0, 0}, k_sram, o1);
        v_bf16_st_tnsr((int5){0, tc0 + j + 2, r, 0, 0}, k_sram, o2);
        v_bf16_st_tnsr((int5){0, tc0 + j + 3, r, 0, 0}, k_sram, o3);
      }
      int64 mask_v = (int64)(lid + (unsigned)c0);
      if (all_valid == 0) {
        uint64 vm = (uint64)0u;
        for (int jj = 0; jj < 64; ++jj) {
          const unsigned ok = (slots_slm[jj] >= 0) ? 1u : 0u;
          vm = v_u32_sel_eq_u32_b(lid, (unsigned)jj, ok, vm);
        }
        mask_v = v_i32_sel_eq_u32_b(vm, 1u, mask_v, -1);
      }
      v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, (uint64)mask_v);
      continue;
    }

    int all_valid = (n_valid_c == 64) ? 1 : 0;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < n_valid_c; ++j) {
      const int sl = pg_lookup_slot(slot_table, indirect, req_r, orig_b, c0 + j,
                                    slot_stride, slot_shift, table_cols, num_pool_rows);
      slots_slm[j] = sl;
      if (sl < 0) all_valid = 0;
      pg_dequant_store_bf16(k_pool, k_scale, k_sram, sl, D, tc0 + j, r,
                            z128, dg_shift, mxfp4_lut);
    }

    int64 mask_v = (int64)(lid + (unsigned)c0);
    if (all_valid == 0) {
      uint64 vm = (uint64)0u;
      for (int jj = 0; jj < n_valid_c; ++jj) {
        const unsigned ok = (slots_slm[jj] >= 0) ? 1u : 0u;
        vm = v_u32_sel_eq_u32_b(lid, (unsigned)jj, ok, vm);
      }
      mask_v = v_i32_sel_eq_u32_b(vm, 1u, mask_v, -1);
    }
    v_u32_st_tnsr((int5){tc0, r, 0, 0, 0}, mask_sram, (uint64)mask_v);
  }
}

#endif
