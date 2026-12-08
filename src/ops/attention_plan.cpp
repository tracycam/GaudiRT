// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/attention_plan.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace gaudirt::ops {

namespace {

constexpr size_t kSramAlign = 256u;

size_t align_up(size_t n, size_t align) {
  return (n + align - 1u) & ~(align - 1u);
}

// Compute exact aligned SRAM byte requirement for `kv_groups` KV head groups
// (`q_heads = kv_groups * gqa_group_size`) running concurrently in SRAM.
size_t compute_sram_bytes(uint32_t kv_groups, uint32_t gqa_group_size,
                          uint32_t head_dim, uint32_t tile_q, uint32_t tile_k,
                          bool need_running_state) {
  const size_t q_heads = static_cast<size_t>(kv_groups) * gqa_group_size;
  const size_t tq = tile_q;
  const size_t tk = tile_k;
  const size_t d = head_dim;

  size_t total = 0;
  total += align_up(q_heads * tq * d * 2u, kSramAlign);            // q_sram (BF16)
  total += align_up(static_cast<size_t>(kv_groups) * tk * d * 2u, kSramAlign);  // k_sram (BF16)
  total += align_up(static_cast<size_t>(kv_groups) * tk * d * 2u, kSramAlign);  // v_sram (BF16)
  total += align_up(q_heads * tq * tk * 4u, kSramAlign);           // scores_sram (FP32)
  total += align_up(q_heads * tq * tk * 2u, kSramAlign);           // probs_sram (BF16)
  total += align_up(q_heads * tq * d * 4u, kSramAlign);            // tile_pv_sram (FP32)
  total += align_up(q_heads * tq * 4u, kSramAlign);                // tile_max_sram (FP32)
  total += align_up(q_heads * tq * 4u, kSramAlign);                // tile_sum_sram (FP32)
  if (need_running_state) {
    total += align_up(q_heads * tq * d * 4u, kSramAlign);          // run_acc_sram (FP32)
    total += align_up(q_heads * tq * 4u, kSramAlign);              // run_max_sram (FP32)
    total += align_up(q_heads * tq * 4u, kSramAlign);              // run_sum_sram (FP32)
  }
  return total;
}

}  // namespace

AttentionPlan AttentionPlan::plan(const AttentionConfig& cfg,
                                  size_t sram_capacity_bytes) {
  if (cfg.num_q_heads == 0 || cfg.num_kv_heads == 0) {
    throw std::invalid_argument("AttentionPlan: num_q_heads and num_kv_heads must be > 0");
  }
  if (cfg.num_q_heads % cfg.num_kv_heads != 0) {
    throw std::invalid_argument("AttentionPlan: num_q_heads must be divisible by num_kv_heads");
  }
  if (cfg.head_dim == 0 || (cfg.head_dim % 64u) != 0) {
    throw std::invalid_argument("AttentionPlan: head_dim must be a positive multiple of 64");
  }
  if (cfg.q_len == 0 || cfg.kv_len == 0) {
    throw std::invalid_argument("AttentionPlan: q_len and kv_len must be > 0");
  }
  if (cfg.tile_q == 0) {
    throw std::invalid_argument("AttentionPlan: tile_q must be > 0");
  }
  if (cfg.tile_k == 0 || (cfg.tile_k % 128u) != 0) {
    throw std::invalid_argument("AttentionPlan: tile_k must be a positive multiple of 128");
  }
  if (!std::isfinite(cfg.scale) || !std::isfinite(cfg.softcap)) {
    throw std::invalid_argument("AttentionPlan: scale and softcap must be finite");
  }
  if (sram_capacity_bytes < 64ull * 1024ull) {
    throw std::invalid_argument("AttentionPlan: sram_capacity_bytes too small");
  }

  AttentionPlan p{};
  p.cfg = cfg;
  p.gqa_group_size = cfg.num_q_heads / cfg.num_kv_heads;
  p.tile_q = std::min(cfg.tile_q, cfg.q_len);
  p.tile_k = cfg.tile_k;
  p.effective_scale =
      (cfg.scale > 0.0f) ? cfg.scale
                         : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));

  for (uint32_t qs = 0; qs < cfg.q_len; qs += p.tile_q) {
    p.q_tiles.push_back(AttentionTileRange{qs, std::min(p.tile_q, cfg.q_len - qs)});
  }
  for (uint32_t ks = 0; ks < cfg.kv_len; ks += p.tile_k) {
    p.kv_tiles.push_back(AttentionTileRange{ks, std::min(p.tile_k, cfg.kv_len - ks)});
  }

  const bool need_running_state = (p.kv_tiles.size() > 1u);

  // Choose the largest number of KV head groups (up to num_kv_heads) that fits in SRAM.
  uint32_t chosen_groups = 0;
  size_t chosen_bytes = 0;
  for (uint32_t g = cfg.num_kv_heads; g >= 1u; --g) {
    const size_t req = compute_sram_bytes(
        g, p.gqa_group_size, cfg.head_dim, p.tile_q, p.tile_k, need_running_state);
    if (req <= sram_capacity_bytes) {
      chosen_groups = g;
      chosen_bytes = req;
      break;
    }
  }
  if (chosen_groups == 0) {
    const size_t min_req = compute_sram_bytes(
        1u, p.gqa_group_size, cfg.head_dim, p.tile_q, p.tile_k, need_running_state);
    std::ostringstream oss;
    oss << "AttentionPlan: even 1 KV head group (G=" << p.gqa_group_size
        << ", tile_q=" << p.tile_q << ", tile_k=" << p.tile_k
        << ", D=" << cfg.head_dim << ") requires " << min_req
        << " bytes > SRAM capacity " << sram_capacity_bytes
        << " bytes; reduce tile_q or tile_k";
    throw std::invalid_argument(oss.str());
  }

  p.head_groups_per_pass = chosen_groups;
  p.sram_bytes_required = chosen_bytes;
  return p;
}

uint32_t AttentionPlan::active_kv_tiles_for_q_tile(uint32_t qt) const {
  if (qt >= q_tiles.size()) {
    throw std::out_of_range("AttentionPlan::active_kv_tiles_for_q_tile: invalid q_tile index");
  }
  if (!cfg.causal) {
    return static_cast<uint32_t>(kv_tiles.size());
  }
  const uint64_t max_q_pos =
      static_cast<uint64_t>(cfg.q_start_offset) + q_tiles[qt].start + q_tiles[qt].len - 1ull;
  uint32_t count = 0;
  for (const auto& kt : kv_tiles) {
    if (static_cast<uint64_t>(kt.start) <= max_q_pos) {
      ++count;
    }
  }
  // Always run at least 1 KV tile so fully masked query rows cleanly emit finite zeros.
  return std::max(1u, count);
}

size_t AttentionPlan::paged_gather_index_count() const {
  return kv_tiles.size() * static_cast<size_t>(cfg.num_kv_heads) * tile_k;
}

std::vector<int32_t> AttentionPlan::build_paged_gather_indices(
    const std::vector<int32_t>& page_table,
    uint32_t page_size,
    uint32_t max_slots) const {
  if (page_size == 0) {
    throw std::invalid_argument("build_paged_gather_indices: page_size must be > 0");
  }
  const uint32_t needed_pages = (cfg.kv_len + page_size - 1u) / page_size;
  if (page_table.size() < needed_pages) {
    throw std::invalid_argument("build_paged_gather_indices: page_table too short for kv_len");
  }
  if (page_table[0] < 0 ||
      static_cast<uint64_t>(page_table[0]) * page_size >= max_slots) {
    throw std::invalid_argument("build_paged_gather_indices: page_table[0] out of range");
  }
  const uint32_t safe_slot0 = static_cast<uint32_t>(page_table[0]) * page_size;

  std::vector<int32_t> out(paged_gather_index_count(), 0);
  const uint32_t n_kv_heads = cfg.num_kv_heads;
  for (size_t kt = 0; kt < kv_tiles.size(); ++kt) {
    const auto& tr = kv_tiles[kt];
    const size_t tile_base = kt * n_kv_heads * tile_k;
    for (uint32_t j = 0; j < tile_k; ++j) {
      uint32_t slot = safe_slot0;
      if (j < tr.len) {
        const uint32_t k_pos = tr.start + j;
        const int32_t page = page_table[k_pos / page_size];
        if (page < 0) {
          throw std::invalid_argument("build_paged_gather_indices: negative physical page id");
        }
        const uint64_t s64 = static_cast<uint64_t>(page) * page_size + (k_pos % page_size);
        if (s64 >= max_slots) {
          throw std::invalid_argument("build_paged_gather_indices: resolved slot >= max_slots");
        }
        slot = static_cast<uint32_t>(s64);
      }
      for (uint32_t h = 0; h < n_kv_heads; ++h) {
        const uint64_t flat = static_cast<uint64_t>(slot) * n_kv_heads + h;
        if (flat > static_cast<uint64_t>(INT32_MAX)) {
          throw std::invalid_argument("build_paged_gather_indices: flat index exceeds INT32_MAX");
        }
        out[tile_base + static_cast<size_t>(h) * tile_k + j] = static_cast<int32_t>(flat);
      }
    }
  }
  return out;
}

ArgmaxPlan plan_argmax(uint32_t rows, uint32_t cols) {
  if (rows == 0 || cols == 0) {
    throw std::invalid_argument("plan_argmax: rows and cols must be > 0");
  }
  const uint32_t num_blocks = (cols + 127u) / 128u;
  uint32_t parts = 1u;
  if (rows < 24u) {
    parts = std::min(num_blocks, std::max(1u, (24u + rows - 1u) / rows));
  }
  const uint32_t blocks_per_part = (num_blocks + parts - 1u) / parts;
  const size_t array_bytes = align_up(static_cast<size_t>(rows) * parts * sizeof(uint32_t), 256u);

  ArgmaxPlan p{};
  p.parts = parts;
  p.blocks_per_part = blocks_per_part;
  p.maxima_offset = 0u;
  p.indices_offset = array_bytes;
  p.nan_indices_offset = array_bytes * 2u;
  p.total_bytes = array_bytes * 3u;
  return p;
}

size_t argmax_workspace_bytes(uint32_t rows, uint32_t cols) {
  return plan_argmax(rows, cols).total_bytes;
}

}  // namespace gaudirt::ops
