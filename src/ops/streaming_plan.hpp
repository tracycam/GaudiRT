// SPDX-License-Identifier: Apache-2.0
// Pure-host deterministic planners for B2.0 generic streaming primitives:
//   - slice_copy_dynamic
//   - scan_last_dim
//   - reduce_axis
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>

#include "gaudirt/types.hpp"

namespace gaudirt::ops::detail {

inline constexpr uint32_t kStreamingNumTpcCores = 24u;

inline uint32_t streaming_div_ceil(uint32_t a, uint32_t b) noexcept {
  return (a + b - 1u) / b;
}

inline uint32_t streaming_pow2_log2(uint32_t p) noexcept {
  uint32_t sh = 0u;
  while (p > 1u) {
    p >>= 1u;
    ++sh;
  }
  return sh;
}

// -----------------------------------------------------------------------------
// 1. Dynamic Slice Copy Planner
// -----------------------------------------------------------------------------
struct SliceCopyDynamicPlan {
  int32_t r_group_shift = 0;   // <0 => row_bytes % 256 == 0 (full 2D block split)
  uint32_t num_cores = 1;      // 24 when dst is 256B-aligned, else 1
};

inline SliceCopyDynamicPlan plan_slice_copy_dynamic(uint32_t row_bytes,
                                                    bool dst_aligned_256) noexcept {
  SliceCopyDynamicPlan p{};
  if (!dst_aligned_256 || row_bytes == 0u) {
    p.num_cores = 1u;
    p.r_group_shift = 0;
    return p;
  }
  p.num_cores = kStreamingNumTpcCores;
  if ((row_bytes % 256u) == 0u) {
    p.r_group_shift = -1;
    return p;
  }
  const uint32_t g = std::gcd(row_bytes, 256u);
  const uint32_t r_group = 256u / std::max(1u, g);  // always a power of 2 in [2, 256]
  p.r_group_shift = static_cast<int32_t>(streaming_pow2_log2(r_group));
  return p;
}

// -----------------------------------------------------------------------------
// 2. Associative Prefix Scan Planner (scan_last_dim)
// -----------------------------------------------------------------------------
struct ScanLastDimPlan {
  bool use_multiblock = false;
  uint32_t blk_cols = 0;
  uint32_t num_blocks = 1;
  uint32_t row_mult = 1;
  size_t sram_bytes = 0;
};

inline ScanLastDimPlan plan_scan_last_dim(uint32_t rows, uint32_t cols,
                                          DType dtype, bool is_i64,
                                          bool out_aligned_256,
                                          size_t sram_used,
                                          size_t sram_remaining) noexcept {
  ScanLastDimPlan p{};
  if (rows == 0u || cols == 0u) return p;

  const uint32_t esz = is_i64 ? 8u : static_cast<uint32_t>(dtype_size(dtype));
  if (esz == 0u) return p;
  const uint64_t row_bytes = static_cast<uint64_t>(cols) * esz;
  if (out_aligned_256) {
    const uint64_t g = std::gcd<uint64_t>(row_bytes, 256ull);
    p.row_mult = static_cast<uint32_t>(256ull / std::max<uint64_t>(1ull, g));
  } else {
    p.row_mult = rows;  // unaligned output -> keep all rows on single core
  }

  // Vector chunk width per iteration (always a multiple of 256B:
  // FP32/INT32: 64*4=256B, BF16: 128*2=256B, INT64: 64*8=512B, UINT8: 256*1=256B).
  const uint32_t vec_w = is_i64
                             ? 64u
                             : ((dtype == DType::BF16)
                                    ? 128u
                                    : ((dtype == DType::UINT8) ? 256u : 64u));
  const bool row_256_aligned = (rows == 1u) || ((row_bytes % 256ull) == 0ull);
  const uint32_t min_cols_for_split = std::max<uint32_t>(4096u, vec_w * 16u);

  if (rows < kStreamingNumTpcCores && cols >= min_cols_for_split &&
      out_aligned_256 && row_256_aligned && sram_remaining > 0u) {
    // Target enough blocks across rows so all 24 TPC cores are saturated.
    uint32_t target_blocks = streaming_div_ceil(kStreamingNumTpcCores, rows);
    if (rows == 1u && cols >= 65536u) {
      target_blocks = kStreamingNumTpcCores;  // 1 block per core -> minimal Phase 2 scan (24 items)
    }
    const uint32_t max_useful_blocks =
        std::max<uint32_t>(1u, cols / (vec_w * 8u));
    const uint32_t num_blocks = std::min<uint32_t>(target_blocks, max_useful_blocks);
    if (num_blocks >= 2u) {
      // Each block total slot is 256B-spaced ({64, num_blocks, rows}) to prevent L1 races.
      const size_t pad = (-sram_used) & 255u;
      const size_t need = static_cast<size_t>(rows) * num_blocks * 256u;
      if (sram_remaining >= pad && (sram_remaining - pad) >= need) {
        const uint32_t raw_blk = streaming_div_ceil(cols, num_blocks);
        const uint32_t blk_cols = streaming_div_ceil(raw_blk, vec_w) * vec_w;
        const uint32_t eff_blocks = streaming_div_ceil(cols, blk_cols);
        if (eff_blocks >= 2u) {
          p.use_multiblock = true;
          p.blk_cols = blk_cols;
          p.num_blocks = eff_blocks;
          p.sram_bytes = static_cast<size_t>(rows) * eff_blocks * 256u;
        }
      }
    }
  }
  return p;
}

// -----------------------------------------------------------------------------
// 3. General Axis Reduction Planner (reduce_axis)
// -----------------------------------------------------------------------------
struct ReduceAxisPlan {
  uint32_t mode = 0;           // 0 = non-last axis (inner > 1), 1 = last axis (inner == 1)
  bool use_two_stage = false;
  uint32_t inner_blocks = 1;
  uint32_t inner_pad = 0;      // SRAM partial inner stride (mode == 0 two-stage)
  uint32_t part_len = 0;
  uint32_t num_parts = 1;
  uint32_t outer_group = 1;    // 256B cacheline-safe outer slab multiplier (mode == 0)
  uint32_t out_slabs = 1;      // 256B output cacheline slabs (mode == 1)
  size_t sram_bytes = 0;
};

inline ReduceAxisPlan plan_reduce_axis(uint32_t outer, uint32_t reduce_dim,
                                       uint32_t inner, DType dtype, bool is_i64,
                                       bool out_aligned_256,
                                       size_t sram_used,
                                       size_t sram_remaining) noexcept {
  ReduceAxisPlan p{};
  if (outer == 0u || reduce_dim == 0u || inner == 0u) return p;

  const uint32_t esz = is_i64 ? 8u : static_cast<uint32_t>(dtype_size(dtype));
  if (esz == 0u) return p;
  const uint32_t vec_w = (!is_i64 && dtype == DType::BF16) ? 128u : 64u;
  const uint32_t line_elems = 256u / esz;  // 64 f32/i32, 128 bf16, 32 i64
  const size_t pad = (-sram_used) & 255u;

  if (inner == 1u) {
    p.mode = 1u;
    p.out_slabs = streaming_div_ceil(outer, line_elems);
    // Split reduce_dim across 24 cores in SRAM when outer has too few slabs to fill 24 cores.
    if (p.out_slabs < kStreamingNumTpcCores && outer < kStreamingNumTpcCores &&
        reduce_dim >= 1024u && sram_remaining > 0u) {
      const uint32_t target_parts = streaming_div_ceil(kStreamingNumTpcCores, outer);
      const uint32_t max_parts = std::max<uint32_t>(1u, reduce_dim / (vec_w * 4u));
      const uint32_t num_parts = std::min<uint32_t>(target_parts, max_parts);
      if (num_parts >= 2u) {
        const size_t need = static_cast<size_t>(outer) * num_parts * 256u;
        if (sram_remaining >= pad && (sram_remaining - pad) >= need) {
          const uint32_t raw_pl = streaming_div_ceil(reduce_dim, num_parts);
          const uint32_t part_len = streaming_div_ceil(raw_pl, vec_w) * vec_w;
          const uint32_t eff_parts = streaming_div_ceil(reduce_dim, part_len);
          if (eff_parts >= 2u) {
            p.use_two_stage = true;
            p.part_len = part_len;
            p.num_parts = eff_parts;
            p.sram_bytes = static_cast<size_t>(outer) * eff_parts * 256u;
          }
        }
      }
    }
    return p;
  }

  // Non-last axis (inner > 1)
  p.mode = 0u;
  p.inner_blocks = streaming_div_ceil(inner, vec_w);
  const uint64_t slice_bytes = static_cast<uint64_t>(inner) * esz;
  if (!out_aligned_256) {
    p.outer_group = outer;
  } else if (outer == 1u || (slice_bytes % 256ull) == 0ull) {
    p.outer_group = 1u;
  } else {
    const uint64_t g = std::gcd<uint64_t>(slice_bytes, 256ull);
    p.outer_group = static_cast<uint32_t>(256ull / std::max<uint64_t>(1ull, g));
  }

  // Parallel work units in single-stage and Stage-1 (ib, o) footprint:
  const uint64_t io_units = static_cast<uint64_t>(p.inner_blocks) * outer;
  const uint64_t single_units = (p.outer_group == 1u)
                                    ? io_units
                                    : static_cast<uint64_t>(streaming_div_ceil(outer, p.outer_group));
  if (io_units < kStreamingNumTpcCores && single_units < kStreamingNumTpcCores &&
      reduce_dim >= 128u && sram_remaining > 0u) {
    const uint32_t target_parts = streaming_div_ceil(
        kStreamingNumTpcCores, static_cast<uint32_t>(std::max<uint64_t>(1ull, io_units)));
    const uint32_t max_parts = std::max<uint32_t>(1u, reduce_dim / 16u);
    const uint32_t num_parts = std::min<uint32_t>(target_parts, max_parts);
    if (num_parts >= 2u) {
      // SRAM partial stores FP32 for BF16 (no intermediate rounding) and native dtype otherwise.
      const uint32_t part_esz = (!is_i64 && dtype == DType::BF16) ? 4u : esz;
      const uint32_t inner_pad = p.inner_blocks * vec_w;
      const uint64_t need64 =
          static_cast<uint64_t>(outer) * num_parts * inner_pad * part_esz;
      if (need64 <= sram_remaining && sram_remaining >= pad &&
          (sram_remaining - pad) >= static_cast<size_t>(need64)) {
        const uint32_t part_len = streaming_div_ceil(reduce_dim, num_parts);
        const uint32_t eff_parts = streaming_div_ceil(reduce_dim, part_len);
        if (eff_parts >= 2u) {
          p.use_two_stage = true;
          p.inner_pad = inner_pad;
          p.part_len = part_len;
          p.num_parts = eff_parts;
          p.sram_bytes = static_cast<size_t>(outer) * eff_parts * inner_pad * part_esz;
        }
      }
    }
  }
  return p;
}

// -----------------------------------------------------------------------------
// 4. Composable Block-Streaming Paged Multi-Head Score + Top-K Planner
// -----------------------------------------------------------------------------
struct PagedScoreTopKPlan {
  uint32_t num_splits = 1;
  uint32_t k_aligned = 64;
  size_t part_vals_bytes = 0;
  size_t part_idx_bytes = 0;
  size_t sram_bytes = 0;
  bool force_row_grouped_single = false;
};

inline PagedScoreTopKPlan plan_paged_score_topk(uint32_t batch,
                                                uint32_t max_cols,
                                                uint32_t k,
                                                uint32_t block_size,
                                                uint32_t max_blocks,
                                                bool outputs_aligned_256,
                                                size_t sram_used,
                                                size_t sram_remaining) noexcept {
  PagedScoreTopKPlan p{};
  if (batch == 0u || max_cols == 0u || k == 0u) return p;

  p.k_aligned = streaming_div_ceil(k, 64u) * 64u;
  const uint32_t unit_cols = 64u * ((block_size > 0u) ? block_size : 1u);
  const uint32_t max_units = streaming_div_ceil(max_cols, unit_cols);
  const bool bmax_row_unaligned =
      (block_size > 0u) && (batch > 1u) && ((max_blocks % 64u) != 0u);
  p.force_row_grouped_single = bmax_row_unaligned || !outputs_aligned_256;

  if (p.force_row_grouped_single || batch >= kStreamingNumTpcCores ||
      max_units < 2u || sram_remaining == 0u) {
    return p;
  }

  const uint32_t target_splits = kStreamingNumTpcCores / batch;
  const uint32_t splits = std::min<uint32_t>(target_splits, max_units);
  if (splits < 2u) return p;

  const size_t pad = (-sram_used) & 255u;
  const size_t half =
      static_cast<size_t>(batch) * splits * p.k_aligned * sizeof(uint32_t);
  const size_t half_aligned = (half + 255u) & ~size_t(255u);
  const size_t total = half_aligned * 2u;
  if (sram_remaining >= pad && (sram_remaining - pad) >= total) {
    p.num_splits = splits;
    p.part_vals_bytes = half_aligned;
    p.part_idx_bytes = half_aligned;
    p.sram_bytes = total;
  }
  return p;
}

}  // namespace gaudirt::ops::detail
