// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD device-driven dynamic slice copy along dim 0.
// Reads (offset, size) directly from device scalar buffers (int32 or int64),
// clamps safely with full 64-bit semantics (negative/zero/OOB -> no-op),
// and copies only the valid row interval with zero temporary allocations and
// zero host sync:
//   offset_src != 0 : src[offset + j, :] -> dst[j, :]        for valid j
//   offset_src == 0 : src[j - offset, :] -> dst[j, :]        for valid j
//
// Tensors:
//   src     : 2D {row_bytes, src_rows} UINT8
//   dst     : 2D {row_bytes, dst_rows} UINT8
//   off_buf : 1D {1 or 2} INT32 (little-endian int64 when off_is_i64 != 0)
//   sz_buf  : 1D {1 or 2} INT32 (little-endian int64 when sz_is_i64  != 0)
//
// SRFs:
//   row_bytes  : bytes per row (> 0)
//   src_rows   : total rows in src (> 0)
//   dst_rows   : total rows in dst (> 0)
//   offset_src : 1 => offset applies to src; 0 => offset applies to dst
//   off_is_i64 : 1 => off_buf holds 64-bit signed int; 0 => 32-bit signed int
//   sz_is_i64  : 1 => sz_buf  holds 64-bit signed int; 0 => 32-bit signed int
//   r_group_shift : < 0 => row_bytes % 256 == 0 and dst 256B-aligned (full 2D block split);
//                  >= 0 => 256B-aligned row-slab log2 size (r_group = 1 << r_group_shift)
//   num_cores     : active core count in grid[0] (24 when dst 256B-aligned, else 1)

void main(tensor src, tensor dst, tensor off_buf, tensor sz_buf,
          int row_bytes, int src_rows, int dst_rows,
          int offset_src, int off_is_i64, int sz_is_i64,
          int r_group_shift, int num_cores) {
  const int5 beg = get_index_space_offset();
  const int cid = beg[0];
  if (cid >= num_cores || row_bytes <= 0 || src_rows <= 0 || dst_rows <= 0) {
    return;
  }

  const int off_lo_s = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, off_buf));
  const unsigned int off_lo = (unsigned int)off_lo_s;
  const int off_hi = (off_is_i64 != 0)
                         ? s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, off_buf))
                         : ((off_lo_s < 0) ? -1 : 0);

  const int sz_lo_s = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, sz_buf));
  const unsigned int sz_lo = (unsigned int)sz_lo_s;
  const int sz_hi = (sz_is_i64 != 0)
                        ? s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, sz_buf))
                        : ((sz_lo_s < 0) ? -1 : 0);

  // Clamp 64-bit signed sz into [0, max_rows].
  if (sz_hi < 0) return;
  const int max_rows = s_i32_max(src_rows, dst_rows);
  int sz = max_rows;
  if (sz_hi == 0) {
    if (sz_lo == 0u) return;
    if (sz_lo < (unsigned int)max_rows) {
      sz = (int)sz_lo;
    }
  }

  // Compute exact non-overflowing destination row range [j_start, j_end)
  // and corresponding starting source row `src_start_row` for j == j_start.
  // For any j in [j_start, j_end), src_row = src_start_row + (j - j_start).
  int j_start = 0;
  int j_end = 0;
  int src_start_row = 0;

  if (offset_src != 0) {
    // src[off + j] -> dst[j]
    if (off_hi > 0) return;
    if (off_hi == 0) {
      if (off_lo >= (unsigned int)src_rows) return;
      const int off = (int)off_lo;
      const int avail_src = src_rows - off;
      const int cnt = s_i32_min(s_i32_min(sz, dst_rows), avail_src);
      if (cnt <= 0) return;
      j_start = 0;
      j_end = cnt;
      src_start_row = off;
    } else if (off_hi == -1) {
      const unsigned int neg_off = 0u - off_lo;  // magnitude |off| in [1, 2^32]
      const int dst_cap = s_i32_min(sz, dst_rows);
      if (neg_off >= (unsigned int)dst_cap) return;
      j_start = (int)neg_off;
      const int cnt = s_i32_min(dst_cap - j_start, src_rows);
      if (cnt <= 0) return;
      j_end = j_start + cnt;
      src_start_row = 0;
    } else {
      return;
    }
  } else {
    // src[j - off] -> dst[j]
    const int src_lim = s_i32_min(sz, src_rows);
    if (src_lim <= 0) return;
    if (off_hi > 0) return;
    if (off_hi == 0) {
      if (off_lo >= (unsigned int)dst_rows) return;
      const int off = (int)off_lo;
      const int cnt = s_i32_min(dst_rows - off, src_lim);
      if (cnt <= 0) return;
      j_start = off;
      j_end = off + cnt;
      src_start_row = 0;
    } else if (off_hi == -1) {
      const unsigned int neg_off = 0u - off_lo;
      if (neg_off >= (unsigned int)src_lim) return;
      const int skip_src = (int)neg_off;
      const int cnt = s_i32_min(dst_rows, src_lim - skip_src);
      if (cnt <= 0) return;
      j_start = 0;
      j_end = cnt;
      src_start_row = skip_src;
    } else {
      return;
    }
  }

  const int n_rows = j_end - j_start;
  if (n_rows <= 0) return;

  if (num_cores <= 1) {
    for (int rel = 0; rel < n_rows; ++rel) {
      const int dj = j_start + rel;
      const int sj = src_start_row + rel;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < row_bytes; c += 256) {
        const uchar256 v = v_u8_ld_tnsr_b((int5){c, sj, 0, 0, 0}, src);
        v_u8_st_tnsr((int5){c, dj, 0, 0, 0}, dst, v);
      }
    }
    return;
  }

  // Parallel path always uses 24 cores (compile-time constant divisor -> zero software div).
  const int kCores = 24;
  if (cid >= kCores) return;

  if (r_group_shift < 0) {
    // Fast path: row_bytes % 256 == 0 and dst is 256B-aligned.
    // Every (col_block, row) is an independent 256B cacheline.
    const int col_blocks = row_bytes >> 8;
    if (n_rows >= kCores) {
      const int base_r = n_rows / kCores;
      const int rem_r = n_rows - base_r * kCores;
      const int lo = cid * base_r + s_i32_min(cid, rem_r);
      const int hi = lo + base_r + ((cid < rem_r) ? 1 : 0);
      for (int rel = lo; rel < hi; ++rel) {
        const int dj = j_start + rel;
        const int sj = src_start_row + rel;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < row_bytes; c += 256) {
          const uchar256 v = v_u8_ld_tnsr_b((int5){c, sj, 0, 0, 0}, src);
          v_u8_st_tnsr((int5){c, dj, 0, 0, 0}, dst, v);
        }
      }
    } else {
      // Few active rows (1 <= n_rows < 24): partition total 256B blocks
      // across all 24 cores so even single-row dynamic copies saturate all cores.
      const int total_blocks = n_rows * col_blocks;
      const int base_b = total_blocks / kCores;
      const int rem_b = total_blocks - base_b * kCores;
      const int b0 = cid * base_b + s_i32_min(cid, rem_b);
      const int b1 = b0 + base_b + ((cid < rem_b) ? 1 : 0);
      if (b0 >= b1) return;

      // Convert b0 -> (rel, cb) with at most (n_rows - 1) < 24 subtractions (zero div).
      int rel = 0;
      int cb = b0;
      #pragma clang loop unroll(disable)
      while (cb >= col_blocks) {
        cb -= col_blocks;
        ++rel;
      }
      const int cnt = b1 - b0;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < cnt; ++k) {
        const int c = cb << 8;
        const uchar256 v = v_u8_ld_tnsr_b((int5){c, src_start_row + rel, 0, 0, 0}, src);
        v_u8_st_tnsr((int5){c, j_start + rel, 0, 0, 0}, dst, v);
        ++cb;
        if (cb == col_blocks) {
          cb = 0;
          ++rel;
        }
      }
    }
    return;
  }

  // General 24-core path: split destination rows on 256B-aligned (1 << r_group_shift) slabs.
  // Hardware AGU masks trailing dim0 bytes without touching adjacent cachelines.
  const int r_group = 1 << r_group_shift;
  const int slab_beg = j_start >> r_group_shift;
  const int slab_end = (j_end + r_group - 1) >> r_group_shift;
  const int n_slabs = slab_end - slab_beg;
  const int base_s = n_slabs / kCores;
  const int rem_s = n_slabs - base_s * kCores;
  const int s0 = slab_beg + cid * base_s + s_i32_min(cid, rem_s);
  const int s1 = s0 + base_s + ((cid < rem_s) ? 1 : 0);
  const int r0 = s_i32_max(j_start, s0 << r_group_shift);
  const int r1 = s_i32_min(j_end, s1 << r_group_shift);
  for (int dj = r0; dj < r1; ++dj) {
    const int sj = src_start_row + (dj - j_start);
    #pragma clang loop unroll(disable)
    for (int c = 0; c < row_bytes; c += 256) {
      const uchar256 v = v_u8_ld_tnsr_b((int5){c, sj, 0, 0, 0}, src);
      v_u8_st_tnsr((int5){c, dj, 0, 0, 0}, dst, v);
    }
  }
}
