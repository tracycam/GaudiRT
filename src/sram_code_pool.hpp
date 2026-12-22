// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

#include "gaudirt/types.hpp"
#include "runtime_guards.hpp"

namespace gaudirt::detail {

using ::gaudirt::kDefaultSramCodePoolBytes;
inline constexpr size_t kSramCodePoolAlign = 256u;

struct SramCodePoolPlan {
  uint32_t data_sram_size = 0u;
  uint64_t code_base = 0ull;
  uint32_t code_size = 0u;
};

// Carves a disjoint top-of-SRAM reservation for TPC kernel code while keeping
// `[raw_sram_base, raw_sram_base + data_sram_size)` strictly aligned and available
// as the single source of truth for data SRAM (`SramArena` / `sram_promote`).
inline SramCodePoolPlan compute_sram_code_pool_plan(
    uint64_t raw_sram_base, uint32_t raw_sram_size,
    uint32_t target_code_bytes = kDefaultSramCodePoolBytes) noexcept {
  SramCodePoolPlan plan{};
  plan.data_sram_size = raw_sram_size;
  if (raw_sram_base == 0ull || raw_sram_size < static_cast<uint32_t>(kSramCodePoolAlign * 4u) ||
      target_code_bytes == 0u) {
    return plan;
  }
  if (raw_sram_base > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(raw_sram_size)) {
    return plan;
  }
  constexpr uint32_t kAlignMask = static_cast<uint32_t>(kSramCodePoolAlign - 1u);
  const uint32_t raw_aligned = raw_sram_size & ~kAlignMask;
  // Never reserve more than 25% of total SRAM (on 48 MiB Gaudi2, cap is 12 MiB >= 4 MiB).
  const uint32_t max_code = (raw_aligned / 4u) & ~kAlignMask;
  const uint32_t code_size = std::min(target_code_bytes & ~kAlignMask, max_code);
  if (code_size == 0u || code_size >= raw_aligned) {
    return plan;
  }
  const uint32_t data_size = raw_aligned - code_size;
  const uint64_t code_base = raw_sram_base + static_cast<uint64_t>(data_size);
  if ((code_base & static_cast<uint64_t>(kAlignMask)) != 0ull ||
      !same_4g_window(code_base, static_cast<size_t>(code_size))) {
    return plan;
  }
  plan.data_sram_size = data_size;
  plan.code_base = code_base;
  plan.code_size = code_size;
  return plan;
}

// Thread-safe, address-ordered coalescing free-list allocator over the top-of-SRAM
// TPC kernel code slice. Owned via `std::shared_ptr` so deferred `TpcKernel` /
// `GraphExec` / in-flight `Stream` release never touches a destroyed `Device`.
class SramCodePool {
 public:
  SramCodePool(uint64_t base, size_t capacity) : base_(base), capacity_(capacity) {
    if (base_ != 0ull && capacity_ > 0u) {
      free_blocks_.push_back(Block{0u, capacity_});
    }
  }

  uint64_t base() const noexcept { return base_; }
  size_t capacity() const noexcept { return capacity_; }

  size_t used() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return used_;
  }

  size_t peak_used() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return peak_used_;
  }

  uint64_t spill_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return spill_count_;
  }

  uint64_t spill_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return spill_bytes_;
  }

  void record_spill(size_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    ++spill_count_;
    spill_bytes_ += static_cast<uint64_t>(bytes);
  }

  size_t free_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return capacity_ - used_;
  }

  size_t free_block_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return free_blocks_.size();
  }

  bool contains(uint64_t addr) const noexcept {
    return capacity_ > 0u && addr >= base_ && (addr - base_) < capacity_;
  }

  // Allocates `align_up(bytes, 256)` bytes from the SRAM code pool (first-fit).
  // Returns `0` when the pool cannot satisfy the request (caller falls back to HBM).
  uint64_t try_alloc(size_t bytes) noexcept {
    if (bytes == 0u || capacity_ == 0u) return 0ull;
    if (bytes > std::numeric_limits<size_t>::max() - (kSramCodePoolAlign - 1u)) return 0ull;
    const size_t aligned = (bytes + (kSramCodePoolAlign - 1u)) & ~(kSramCodePoolAlign - 1u);
    if (aligned > capacity_) return 0ull;

    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
      if (it->size >= aligned) {
        const size_t off = it->offset;
        if (it->size == aligned) {
          free_blocks_.erase(it);
        } else {
          it->offset += aligned;
          it->size -= aligned;
        }
        used_ += aligned;
        if (used_ > peak_used_) peak_used_ = used_;
        return base_ + static_cast<uint64_t>(off);
      }
    }
    return 0ull;
  }

  // Returns a previously allocated slice to the pool and coalesces adjacent free blocks.
  void free(uint64_t addr, size_t bytes) noexcept {
    if (bytes == 0u || capacity_ == 0u || addr < base_) return;
    if (bytes > std::numeric_limits<size_t>::max() - (kSramCodePoolAlign - 1u)) return;
    const size_t aligned = (bytes + (kSramCodePoolAlign - 1u)) & ~(kSramCodePoolAlign - 1u);
    const uint64_t rel_u64 = addr - base_;
    if (rel_u64 > static_cast<uint64_t>(capacity_)) return;
    const size_t off = static_cast<size_t>(rel_u64);
    if ((off & (kSramCodePoolAlign - 1u)) != 0u || aligned > capacity_ - off) return;

    std::lock_guard<std::mutex> lk(mu_);
    auto it = std::lower_bound(
        free_blocks_.begin(), free_blocks_.end(), off,
        [](const Block& b, size_t o) { return b.offset < o; });
    // Guard against double-free / overlapping free in release builds.
    if (it != free_blocks_.end() && off + aligned > it->offset) return;
    if (it != free_blocks_.begin()) {
      auto prev = std::prev(it);
      if (prev->offset + prev->size > off) return;
    }

    const bool merge_prev =
        (it != free_blocks_.begin()) &&
        (std::prev(it)->offset + std::prev(it)->size == off);
    const bool merge_next =
        (it != free_blocks_.end()) &&
        (off + aligned == it->offset);

    if (merge_prev && merge_next) {
      auto prev = std::prev(it);
      prev->size += aligned + it->size;
      free_blocks_.erase(it);
    } else if (merge_prev) {
      std::prev(it)->size += aligned;
    } else if (merge_next) {
      it->offset = off;
      it->size += aligned;
    } else {
      free_blocks_.insert(it, Block{off, aligned});
    }
    used_ = (used_ >= aligned) ? (used_ - aligned) : 0u;
  }

 private:
  struct Block {
    size_t offset = 0u;
    size_t size = 0u;
  };

  uint64_t base_ = 0ull;
  size_t capacity_ = 0u;
  mutable std::mutex mu_;
  size_t used_ = 0u;
  size_t peak_used_ = 0u;
  uint64_t spill_count_ = 0ull;
  uint64_t spill_bytes_ = 0ull;
  std::vector<Block> free_blocks_;
};

}  // namespace gaudirt::detail
