// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gaudirt::ops {

// Tensor layout for Attention Q / K / V / Out:
//   HND : [num_heads, seq_len, head_dim]  (TPC FCD-first {D, S, H})
//   NHD : [seq_len, num_heads, head_dim]  (TPC FCD-first {D, H, S}, FlashInfer/vLLM native)
enum class KvLayout : uint8_t {
  HND = 0,
  NHD = 1,
};

struct AttentionConfig {
  uint32_t num_q_heads = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t q_len = 0;
  uint32_t kv_len = 0;

  // Tile sizes for 48 MiB SRAM FlashAttention (tile_k must be a multiple of 128).
  uint32_t tile_q = 256;
  uint32_t tile_k = 256;

  float scale = 0.0f;    // <= 0 => auto 1.0f / sqrt(head_dim)
  float softcap = 0.0f;  // <= 0 => disabled (Gemma2 / Grok softcap: softcap * tanh(s / softcap))
  bool causal = true;
  uint32_t q_start_offset = 0;  // Global token index of query[0] (e.g. kv_len - q_len in decode)

  KvLayout q_layout = KvLayout::HND;
  KvLayout kv_layout = KvLayout::HND;
  KvLayout out_layout = KvLayout::HND;
};

struct AttentionTileRange {
  uint32_t start = 0;
  uint32_t len = 0;
};

// Pure-host FlashInfer-aligned SRAM Attention execution plan.
// Computes exact Q/KV tiles, causal skip bounds, KV head-group batching,
// exact 48 MiB SRAM budget, and flat paged KV gather index buffers.
struct AttentionPlan {
  AttentionConfig cfg{};
  uint32_t gqa_group_size = 1;
  uint32_t head_groups_per_pass = 1;  // KV head groups resident simultaneously in SRAM
  uint32_t tile_q = 0;
  uint32_t tile_k = 0;
  float effective_scale = 0.0f;

  std::vector<AttentionTileRange> q_tiles;
  std::vector<AttentionTileRange> kv_tiles;
  size_t sram_bytes_required = 0;

  // Compute an SRAM-safe execution plan; fails fast if even 1 KV head group exceeds SRAM.
  static AttentionPlan plan(const AttentionConfig& cfg,
                            size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);

  // Number of active KV tiles for Q-tile index `qt` (applies causal early-skip).
  uint32_t active_kv_tiles_for_q_tile(uint32_t qt) const;

  // Total int32 elements in the paged KV gather index buffer:
  //   [num_kv_tiles, num_kv_heads, tile_k]
  size_t paged_gather_index_count() const;

  // Build flat paged KV gather indices for NHD paged KV cache [max_slots, num_kv_heads, head_dim].
  // `page_table` maps logical page `p` -> physical page id (slot = page * page_size + off).
  // Padding slots beyond `kv_len` safely alias logical slot 0 (masked out in softmax).
  std::vector<int32_t> build_paged_gather_indices(
      const std::vector<int32_t>& page_table,
      uint32_t page_size,
      uint32_t max_slots) const;
};

// Exact device workspace size in bytes required by ops::argmax(rows, cols).
struct ArgmaxPlan {
  uint32_t parts = 1;
  uint32_t blocks_per_part = 1;
  size_t maxima_offset = 0;
  size_t indices_offset = 0;
  size_t nan_indices_offset = 0;
  size_t total_bytes = 0;
};

ArgmaxPlan plan_argmax(uint32_t rows, uint32_t cols);
size_t argmax_workspace_bytes(uint32_t rows, uint32_t cols);

}  // namespace gaudirt::ops
