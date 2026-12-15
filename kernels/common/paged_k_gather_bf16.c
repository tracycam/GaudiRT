// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Paged Key Tile Gather into On-Chip SRAM for MME Batched QK^T:
//   k_pool     : {D/2, num_pool_rows} UINT32  (packed BF16 pairs of [num_pool_rows, D])
//   slot_table : {table_cols, num_table_rows} INT32 (indirect) OR {max_cols, batch} INT32 (direct)
//   req_rows   : {batch} INT32                (used when indirect != 0)
//   row_lens   : {batch} INT32                (used when has_row_lens != 0)
//   k_sram     : {D/2, tile_k, batch} UINT32  (packed BF16 pairs of [batch, tile_k, D] in SRAM)
//   mask_sram  : {tile_k, batch} INT32        (logical col c if valid, else -1)
//
// Properties:
//   - 1D flattened (batch * n_chunks) grid saturating all 24 TPC cores for any batch size.
//   - Branchless 4x-unrolled HBM -> SRAM 256B row gather relying on Gaudi2 TPC HW OOB zero-fill
//     for negative coordinates (-1) to keep 4 concurrent 256B HBM loads in flight per core.
//   - Device-side row_len skip and mathematical short-circuit (0 HBM key reads when short-circuited).

#include "topk_stream_vlm.h"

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

void main(tensor k_pool, tensor slot_table, tensor req_rows, tensor row_lens,
          tensor k_sram, tensor mask_sram,
          int batch, int D, int num_pool_rows, int max_cols,
          int tile_col0, int tile_k, int indirect, int slot_stride,
          int slot_shift, int has_row_lens, int k, int block_size,
          int emit_vals) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_chunks = tile_k >> 6;
  const int total_items = batch * n_chunks;
  const int i_end = s_i32_min(end[0], total_items);

  const int table_cols = get_dim_size(slot_table, 0);
  const int num_table_rows = get_dim_size(slot_table, 1);
  const int d_pairs = D >> 1;
  const int allow_short = (emit_vals == 0) && (block_size == 0);
  const uint64 lid = read_lane_id_4b_b();
  const uint64 neg_one_v = (uint64)0xffffffffu;

  int slots_slm[64];
  int cached_b = -1;
  int req_r = -1;
  int eff_len = 0;
  int is_fast = 0;

  for (int item = beg[0]; item < i_end; ++item) {
    const int b = item / n_chunks;
    const int tc = item - b * n_chunks;
    if (b != cached_b) {
      cached_b = b;
      req_r = b;
      if (indirect != 0) {
        req_r = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, req_rows));
        if (req_r < 0 || req_r >= num_table_rows) req_r = -1;
      }
      int row_len = max_cols;
      if (has_row_lens != 0) {
        row_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, row_lens));
        row_len = s_i32_min(max_cols, s_i32_max(0, row_len));
      }
      eff_len = (indirect != 0 && req_r < 0) ? 0 : row_len;
      is_fast = (eff_len == 0) || (allow_short && (eff_len <= k));
    }

    const int tc0 = tc << 6;
    const int c0 = tile_col0 + tc0;
    if (is_fast != 0 || c0 >= eff_len) {
      v_u32_st_tnsr((int5){tc0, b, 0, 0, 0}, mask_sram, neg_one_v);
      continue;
    }

    const int n_valid_c = s_i32_min(64, eff_len - c0);

    // Fast hoisted branchless D == 128 hot path (4 concurrent 256B HBM loads in flight).
    // Negative slot coordinates (-1) automatically zero-pad in Gaudi2 TPC tensor hardware.
    if (d_pairs == 64 && n_valid_c == 64 && indirect == 0) {
      int all_valid = 1;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 64; j += 4) {
        int5 sc = {c0 + j, b, 0, 0, 0};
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

        int5 op = {0, tc0 + j, b, 0, 0};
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
      v_u32_st_tnsr((int5){tc0, b, 0, 0, 0}, mask_sram, (uint64)mask_v);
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

        int5 op = {0, tc0 + j, b, 0, 0};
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
      v_u32_st_tnsr((int5){tc0, b, 0, 0, 0}, mask_sram, (uint64)mask_v);
      continue;
    }

    // General tail / arbitrary D <= 256 path.
    int all_valid = (n_valid_c == 64) ? 1 : 0;
    for (int j = 0; j < n_valid_c; ++j) {
      const int sl = pg_lookup_slot(slot_table, indirect, req_r, b, c0 + j,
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
          v_u32_st_tnsr((int5){dp, tc0 + j, b, 0, 0}, k_sram, kv);
        } else {
          v_u32_st_tnsr_partial((int5){dp, tc0 + j, b, 0, 0}, k_sram, kv, cnt, 0);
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
    v_u32_st_tnsr((int5){tc0, b, 0, 0, 0}, mask_sram, (uint64)mask_v);
  }
}
