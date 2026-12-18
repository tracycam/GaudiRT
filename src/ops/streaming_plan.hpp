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
// Minimum column slice per core (8 VPU vectors = 512 cols) to amortize split + merge overhead.
inline constexpr uint32_t kStreamingMinSplitWorkCols = 512u;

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
                                          size_t sram_available_aligned) noexcept {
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
      out_aligned_256 && row_256_aligned && sram_available_aligned > 0u) {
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
      const size_t need = static_cast<size_t>(rows) * num_blocks * 256u;
      if (sram_available_aligned >= need) {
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
                                       size_t sram_available_aligned) noexcept {
  ReduceAxisPlan p{};
  if (outer == 0u || reduce_dim == 0u || inner == 0u) return p;

  const uint32_t esz = is_i64 ? 8u : static_cast<uint32_t>(dtype_size(dtype));
  if (esz == 0u) return p;
  const uint32_t vec_w = (!is_i64 && dtype == DType::BF16) ? 128u : 64u;
  const uint32_t line_elems = 256u / esz;  // 64 f32/i32, 128 bf16, 32 i64

  if (inner == 1u) {
    p.mode = 1u;
    p.out_slabs = streaming_div_ceil(outer, line_elems);
    // Split reduce_dim across 24 cores in SRAM when outer has too few slabs to fill 24 cores.
    if (p.out_slabs < kStreamingNumTpcCores && outer < kStreamingNumTpcCores &&
        reduce_dim >= 1024u && sram_available_aligned > 0u) {
      const uint32_t target_parts = streaming_div_ceil(kStreamingNumTpcCores, outer);
      const uint32_t max_parts = std::max<uint32_t>(1u, reduce_dim / (vec_w * 4u));
      const uint32_t num_parts = std::min<uint32_t>(target_parts, max_parts);
      if (num_parts >= 2u) {
        const size_t need = static_cast<size_t>(outer) * num_parts * 256u;
        if (sram_available_aligned >= need) {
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
      reduce_dim >= 128u && sram_available_aligned > 0u) {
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
      if (need64 <= sram_available_aligned) {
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
// 4. Device-Dynamic-Length Per-Row Top-K Planner (row_topk_dynamic)
// -----------------------------------------------------------------------------
struct RowTopkDynamicPlan {
  uint32_t num_splits = 1;
  uint32_t k_aligned = 64;
  size_t part_vals_bytes = 0;
  size_t part_idx_bytes = 0;
  size_t sram_bytes = 0;
};

inline RowTopkDynamicPlan plan_row_topk_dynamic(uint32_t rows,
                                                uint32_t max_cols,
                                                uint32_t k,
                                                bool is_bf16,
                                                bool sorted,
                                                bool outputs_aligned_256,
                                                size_t sram_available_aligned) noexcept {
  RowTopkDynamicPlan p{};
  if (rows == 0u || max_cols == 0u || k == 0u) return p;

  p.k_aligned = streaming_div_ceil(k, 64u) * 64u;
  if (is_bf16 || sorted || !outputs_aligned_256 || rows >= kStreamingNumTpcCores ||
      max_cols < 4096u || sram_available_aligned == 0u) {
    return p;
  }

  const uint32_t max_tiles = streaming_div_ceil(max_cols, 64u);
  const uint32_t n_keep = p.k_aligned / 64u;
  // Cap splits so Stage-2 merge fits all splits in a single 64-vec VLM radix pass
  // and each split has meaningful work (>= 2*k columns) without inflating merge volume.
  const uint32_t max_merge_splits = std::max<uint32_t>(1u, 64u / std::max<uint32_t>(1u, n_keep));
  const uint32_t max_useful_splits =
      std::max<uint32_t>(1u, max_cols / std::max<uint32_t>(512u, 2u * k));
  const uint32_t target_splits = kStreamingNumTpcCores / rows;
  const uint32_t splits = std::min<uint32_t>(
      target_splits, std::min<uint32_t>(max_tiles, std::min<uint32_t>(max_merge_splits, max_useful_splits)));
  if (splits < 2u) return p;

  const size_t half =
      static_cast<size_t>(rows) * splits * p.k_aligned * sizeof(uint32_t);
  const size_t half_aligned = (half + 255u) & ~size_t(255u);
  const size_t total = half_aligned * 2u;
  if (sram_available_aligned >= total) {
    p.num_splits = splits;
    p.part_vals_bytes = half_aligned;
    p.part_idx_bytes = half_aligned;
    p.sram_bytes = total;
  }
  return p;
}

// -----------------------------------------------------------------------------
// 5. Unified SRAM MME-Tiled + Hardware-Predicated Online Top-K Planner
// -----------------------------------------------------------------------------
// Single-trunk planner for `paged_weighted_score_topk` with O(batch_chunk *
// (tile_k * (D + H) + k)) SRAM footprint (independent of max_cols):
//   - Zero [B, max_cols] score materialization in HBM or SRAM.
//   - Prefers 2-slot SRAM double-buffering whenever num_tiles <= 24; switches to
//     1-slot larger tile_k when 2-slot would create > 24 predicated tiles, and
//     micro-batches `batch_chunk` if a huge batch cannot fit even 1 unit tile.
struct PagedScorePlan {
  bool supported = false;
  bool use_compact = false;
  uint32_t batch_chunk = 0;
  uint32_t tile_k = 0;
  uint32_t num_tiles = 0;
  uint32_t num_slots = 1;
  uint32_t max_tile_splits = 1;        // Single-source-of-truth per-tile split ceiling (passed to device prep)
  uint32_t max_compact_merge_rows = 0; // Max active rows that can ever split (>1) in compact mode (0 or <= 12)
  uint32_t num_splits = 1;
  uint32_t k_aligned = 64;
  uint32_t num_buckets = 0;
  uint32_t b_buckets[10] = {};
  uint32_t meta_stride = 0;
  uint32_t num_pred_lines = 0;
  bool force_row_grouped_bmax = false;
  size_t pred_bytes = 0;
  size_t tile_meta_bytes = 0;
  size_t run_vals_bytes = 0;
  size_t run_idx_bytes = 0;
  size_t part_vals_bytes = 0;
  size_t part_idx_bytes = 0;
  size_t q_slot_bytes = 0;
  size_t k_slot_bytes = 0;
  size_t dots_slot_bytes = 0;
  size_t mask_slot_bytes = 0;
  size_t sram_bytes = 0;
};

// Geometric factor-4 active-row MME bucket ladder (shared with paged_score_pred_prep.c):
// {1, 4, 16, 64, ..., bc} bounds active-row padding <= 4x (keeping bucket 1 exact for
// single-long-row tails) while cutting predicated MME ops ~40% vs factor-2 at high batch.
inline uint32_t fill_paged_score_buckets(uint32_t bc, uint32_t out_buckets[10]) noexcept {
  uint32_t nb = 0u;
  uint32_t b = 1u;
  while (b < bc && nb < 9u) {
    out_buckets[nb++] = b;
    b <<= 2u;
  }
  out_buckets[nb++] = bc;
  return nb;
}

// Whole-tile slot-level predicate line packing (slots 3..31 = 29 slots per 256B line;
// slots 3..6 on line 0 hold `pred_fast` + `pred_any_scored` + complements, leaving 25 slots):
// guarantees every tile's `pred_tile_any` (+ complement = 2 slots) and ALL `num_buckets`
// single-slot mutually-exclusive MME predicates (`comp_pred_id = 0`) reside on the SAME 256B line!
inline uint32_t paged_score_pred_line_count(uint32_t num_tiles,
                                            uint32_t slots_per_tile) noexcept {
  const uint32_t t0 = 25u / slots_per_tile;
  if (num_tiles <= t0) return 1u;
  const uint32_t tp = 29u / slots_per_tile;
  return 1u + streaming_div_ceil(num_tiles - t0, tp);
}

inline void paged_score_tile_pred_slot(uint32_t t, uint32_t slots_per_tile,
                                       uint32_t& out_line,
                                       uint8_t& out_slot_in_line) noexcept {
  const uint32_t t0 = 25u / slots_per_tile;
  if (t < t0) {
    out_line = 0u;
    out_slot_in_line = static_cast<uint8_t>(7u + t * slots_per_tile);
  } else {
    const uint32_t tp = 29u / slots_per_tile;
    const uint32_t rel = t - t0;
    out_line = 1u + rel / tp;
    out_slot_in_line = static_cast<uint8_t>(3u + (rel % tp) * slots_per_tile);
  }
}

// Single source of truth for per-tile split ceiling used by BOTH static planning
// (`plan_paged_score_topk`) and dynamic device execution (`paged_score_pred_prep.c`):
//   1. Never split when `force_row_grouped_bmax` or `n_units < 2`.
//   2. Keep each split >= max(kStreamingMinSplitWorkCols, 2 * k) columns so every worker
//      achieves >= 2x pruning ratio and saturates vector pipelines.
inline uint32_t compute_paged_score_max_tile_splits(uint32_t tile_k,
                                                    uint32_t n_units,
                                                    uint32_t k,
                                                    bool force_row_grouped_bmax) noexcept {
  if (force_row_grouped_bmax || n_units < 2u || k == 0u || tile_k == 0u) return 1u;
  const uint32_t min_cols_per_split = std::max<uint32_t>(kStreamingMinSplitWorkCols, 2u * k);
  const uint32_t max_work_sp = std::max<uint32_t>(1u, tile_k / min_cols_per_split);
  return std::max<uint32_t>(1u, std::min(n_units, max_work_sp));
}

// Identical dynamic/static active-row split assignment:
//   sp = max(1, min(kStreamingNumTpcCores / active_rows, max_tile_splits))
// Automatically yields sp == 1 whenever active_rows > kStreamingNumTpcCores / 2 (12)
// or max_tile_splits == 1, with zero duplicated threshold branches.
inline uint32_t compute_paged_score_splits(uint32_t active_rows,
                                           uint32_t max_tile_splits) noexcept {
  if (active_rows == 0u || max_tile_splits <= 1u) return 1u;
  return std::max<uint32_t>(1u, std::min(kStreamingNumTpcCores / active_rows, max_tile_splits));
}

inline PagedScorePlan plan_paged_score_topk(uint32_t batch,
                                            uint32_t num_heads,
                                            uint32_t head_dim,
                                            uint32_t max_cols,
                                            uint32_t k,
                                            uint32_t block_size,
                                            uint32_t max_blocks,
                                            bool has_row_lens,
                                            bool outputs_aligned_256,
                                            size_t sram_available_aligned) noexcept {
  PagedScorePlan p{};
  if (batch == 0u || num_heads == 0u || head_dim == 0u || max_cols == 0u || k == 0u ||
      sram_available_aligned == 0u) {
    return p;
  }

  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
  const uint32_t unit_cols = (block_size > 0u) ? (64u * block_size) : 64u;
  const uint32_t max_units_needed = streaming_div_ceil(max_cols, unit_cols);
  const uint32_t k_aligned = streaming_div_ceil(k, 64u) * 64u;
  const bool bmax_row_unaligned =
      (block_size > 0u) && (batch > 1u) && ((max_blocks % 64u) != 0u);
  const bool force_row_grouped_bmax = bmax_row_unaligned || !outputs_aligned_256;

  const size_t avail = sram_available_aligned;

  // Cap per-tile columns at 32768 so MME batched QK^T stays within hardware ROI limits.
  const uint32_t max_tile_units = std::max<uint32_t>(1u, 32768u / unit_cols);
  const uint32_t cap_units = std::min(max_units_needed, max_tile_units);

  auto try_config = [&](uint32_t bc, uint32_t req_slots, uint32_t units,
                        PagedScorePlan& out) -> bool {
    if (bc == 0u || units == 0u) return false;
    const uint32_t tk = units * unit_cols;
    const uint32_t num_tiles = streaming_div_ceil(max_cols, tk);
    const uint32_t num_slots = (num_tiles >= 2u) ? req_slots : 1u;
    // Active-row compaction + mutually exclusive factor-4 MME buckets activate whenever
    // dynamic row lengths are present with multi-row chunks (bc in [2, 256]).
    const bool use_compact = has_row_lens && (bc > 1u) && (bc <= 256u);
    uint32_t buckets[10]{};
    const uint32_t num_buckets = use_compact ? fill_paged_score_buckets(bc, buckets) : 0u;
    const uint32_t slots_per_tile = use_compact ? (2u + num_buckets) : 2u;
    const uint32_t num_pred_lines =
        has_row_lens ? paged_score_pred_line_count(num_tiles, slots_per_tile) : 0u;
    const size_t pred_b = static_cast<size_t>(num_pred_lines) * 256u;
    const uint32_t meta_stride = use_compact ? (streaming_div_ceil(2u + bc, 64u) * 64u) : 0u;
    const size_t meta_b =
        use_compact ? align256(static_cast<size_t>(num_tiles) * meta_stride * sizeof(int32_t)) : 0u;

    const uint32_t max_tile_splits =
        compute_paged_score_max_tile_splits(tk, units, k, force_row_grouped_bmax);
    const uint32_t splits = use_compact ? 1u : compute_paged_score_splits(bc, max_tile_splits);
    const uint32_t max_compact_merge_rows =
        (use_compact && max_tile_splits >= 2u)
            ? std::min<uint32_t>(bc, kStreamingNumTpcCores / 2u)
            : 0u;

    const uint64_t run_h64 = static_cast<uint64_t>(bc) * k_aligned * sizeof(uint32_t);
    // Compact mode dynamically splits across all 24 TPC cores whenever active_b <= 12 and
    // max_tile_splits >= 2; total partial slots across all active rows is strictly <= 24.
    const uint64_t part_h64 = (max_compact_merge_rows > 0u)
        ? (static_cast<uint64_t>(kStreamingNumTpcCores) * k_aligned * sizeof(uint32_t))
        : ((splits > 1u) ? (static_cast<uint64_t>(bc) * splits * k_aligned * sizeof(uint32_t)) : 0ull);
    const uint64_t q_b64 = use_compact
        ? (static_cast<uint64_t>(bc) * num_heads * head_dim * 2ull)
        : 0ull;
    const uint64_t k_b64 = static_cast<uint64_t>(bc) * tk * head_dim * 2ull;
    const uint64_t d_b64 = static_cast<uint64_t>(bc) * num_heads * tk * 4ull;
    const uint64_t m_b64 = static_cast<uint64_t>(bc) * tk * 4ull;
    if (run_h64 > avail || part_h64 > avail || q_b64 > avail || k_b64 > avail ||
        d_b64 > avail || m_b64 > avail) {
      return false;
    }

    const size_t run_h = align256(static_cast<size_t>(run_h64));
    const size_t part_h = align256(static_cast<size_t>(part_h64));
    const size_t q_b = align256(static_cast<size_t>(q_b64));
    const size_t k_b = align256(static_cast<size_t>(k_b64));
    const size_t d_b = align256(static_cast<size_t>(d_b64));
    const size_t m_b = align256(static_cast<size_t>(m_b64));
    const size_t total =
        pred_b + meta_b + run_h * 2u + part_h * 2u + (q_b + k_b + d_b + m_b) * num_slots;
    if (total > avail) return false;

    out = PagedScorePlan{};
    out.supported = true;
    out.use_compact = use_compact;
    out.batch_chunk = bc;
    out.tile_k = tk;
    out.num_tiles = num_tiles;
    out.num_slots = num_slots;
    out.max_tile_splits = max_tile_splits;
    out.max_compact_merge_rows = max_compact_merge_rows;
    out.num_splits = splits;
    out.k_aligned = k_aligned;
    out.num_buckets = num_buckets;
    for (uint32_t i = 0u; i < num_buckets; ++i) out.b_buckets[i] = buckets[i];
    out.meta_stride = meta_stride;
    out.num_pred_lines = num_pred_lines;
    out.force_row_grouped_bmax = force_row_grouped_bmax;
    out.pred_bytes = pred_b;
    out.tile_meta_bytes = meta_b;
    out.run_vals_bytes = run_h;
    out.run_idx_bytes = run_h;
    out.part_vals_bytes = part_h;
    out.part_idx_bytes = part_h;
    out.q_slot_bytes = q_b;
    out.k_slot_bytes = k_b;
    out.dots_slot_bytes = d_b;
    out.mask_slot_bytes = m_b;
    out.sram_bytes = total;
    return true;
  };

  auto best_units_for = [&](uint32_t bc, uint32_t req_slots, PagedScorePlan& best) -> bool {
    // Exact reverse scan for the largest unit count in [1, cap_units] that fits in `avail`.
    // SRAM cost is non-monotonic in `units` (larger `units` reduces `num_tiles` and therefore
    // shrinks `pred_bytes` + `tile_meta_bytes`, while growing `k_slot_bytes` + `dots_slot_bytes`),
    // so binary search is mathematically unsound.
    for (uint32_t u = cap_units; u >= 1u; --u) {
      PagedScorePlan cand{};
      if (try_config(bc, req_slots, u, cand)) {
        best = cand;
        return true;
      }
    }
    return false;
  };

  // Start with full batch; return immediately for 2-slot plans with <= 24 tiles (or any
  // static-length plan). When dynamic-length capture exceeds 24 predicated tiles, search
  // batch_chunk halvings to minimize total emitted predicated ops (preventing small-tile,
  // high-bucket QMAN skip & compile-time explosions at large batch x max_cols, e.g. 128 x 1M).
  auto total_pred_ops = [&](const PagedScorePlan& cand) -> uint64_t {
    const uint64_t n_chk = streaming_div_ceil(batch, cand.batch_chunk);
    const uint64_t mme_pt = cand.use_compact ? cand.num_buckets : 1u;
    const uint64_t tpc_pt = (cand.max_compact_merge_rows > 0u || cand.num_splits > 1u) ? 3u : 2u;
    return n_chk * (3ull + static_cast<uint64_t>(cand.num_tiles) * (mme_pt + tpc_pt));
  };
  bool have_best = false;
  PagedScorePlan best_dyn{};
  uint64_t best_ops = UINT64_MAX;
  for (uint32_t bc = batch; bc >= 1u;) {
    PagedScorePlan plan2{};
    const bool ok2 = best_units_for(bc, 2u, plan2);
    if (ok2 && (!has_row_lens || (!have_best && plan2.num_tiles <= 24u))) {
      return plan2;
    }
    PagedScorePlan plan1{};
    const bool ok1 = best_units_for(bc, 1u, plan1);
    if (!has_row_lens) {
      if (ok1) return plan1;
    } else {
      PagedScorePlan pick{};
      bool ok = false;
      if (ok1 && ok2 && plan2.num_tiles <= plan1.num_tiles) {
        pick = plan2;
        ok = true;
      } else if (ok1) {
        pick = plan1;
        ok = true;
      } else if (ok2) {
        pick = plan2;
        ok = true;
      }
      if (ok) {
        const uint64_t ops = total_pred_ops(pick);
        if (!have_best || ops < best_ops) {
          have_best = true;
          best_dyn = pick;
          best_ops = ops;
        }
      }
    }
    if (bc == 1u) break;
    bc = std::max<uint32_t>(1u, bc / 2u);
  }
  return have_best ? best_dyn : p;
}

}  // namespace gaudirt::ops::detail
