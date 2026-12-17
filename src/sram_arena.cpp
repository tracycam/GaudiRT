// SPDX-License-Identifier: Apache-2.0
// Pure-host SramArena bump allocator (shared between libgaudirt and host unit tests).
#include "gaudirt/device.hpp"

#include <limits>
#include <stdexcept>
#include <string>

#include "runtime_guards.hpp"

namespace gaudirt {

namespace {

// Returns the byte padding needed to advance `base + offset` to a multiple of `alignment`.
// Precondition: `alignment` is a non-zero power of two, and `offset <= capacity`.
// Returns false if the aligned address overflows or exceeds `base + capacity`.
bool compute_aligned_offset(uint64_t base, size_t capacity, size_t offset,
                            size_t alignment, size_t& aligned_off_out) {
  if (!detail::is_power_of_two_u64(alignment)) {
    throw std::invalid_argument(
        "SramArena: alignment must be a non-zero power of two (got " +
        std::to_string(alignment) + ")");
  }
  const uint64_t mask = static_cast<uint64_t>(alignment - 1u);
  const uint64_t cur_addr = base + static_cast<uint64_t>(offset);
  const uint64_t pad64 = (static_cast<uint64_t>(alignment) - (cur_addr & mask)) & mask;
  const size_t rem = capacity - offset;
  if (pad64 > static_cast<uint64_t>(rem)) {
    return false;
  }
  aligned_off_out = offset + static_cast<size_t>(pad64);
  return true;
}

}  // namespace

SramArena::SramArena(uint64_t base_addr, size_t capacity_bytes)
    : SramArena(base_addr, capacity_bytes, /*device_uid=*/0ull) {}

SramArena::SramArena(uint64_t base_addr, size_t capacity_bytes, uint64_t device_uid)
    : base_(base_addr), capacity_(capacity_bytes), offset_(0u), device_uid_(device_uid) {
  if (capacity_bytes > 0u) {
    if (base_addr == 0ull) {
      throw std::invalid_argument("SramArena: non-empty arena requires non-zero base_addr");
    }
    if (static_cast<uint64_t>(capacity_bytes) >
        std::numeric_limits<uint64_t>::max() - base_addr) {
      throw std::invalid_argument(
          "SramArena: [base_addr, base_addr + capacity_bytes) overflows 64-bit address space");
    }
  }
}

size_t SramArena::available_aligned(size_t alignment) const {
  size_t aligned_off = 0u;
  if (!compute_aligned_offset(base_, capacity_, offset_, alignment, aligned_off)) {
    return 0u;
  }
  return capacity_ - aligned_off;
}

bool SramArena::can_fit(size_t bytes, size_t alignment) const {
  size_t aligned_off = 0u;
  if (!compute_aligned_offset(base_, capacity_, offset_, alignment, aligned_off)) {
    return false;
  }
  return bytes <= (capacity_ - aligned_off);
}

SramSlice SramArena::alloc(size_t bytes, size_t alignment) {
  size_t aligned_off = 0u;
  const bool align_ok =
      compute_aligned_offset(base_, capacity_, offset_, alignment, aligned_off);
  const size_t avail_after_align = align_ok ? (capacity_ - aligned_off) : 0u;
  if (!align_ok || bytes > avail_after_align) {
    throw std::runtime_error(
        "SramArena OOM: requested " + std::to_string(bytes) +
        " B (align=" + std::to_string(alignment) +
        "), remaining " + std::to_string(avail_after_align) +
        " B after alignment (" + std::to_string(capacity_ - offset_) +
        " B raw) of " + std::to_string(capacity_) +
        " B (explicit SRAM budget exceeded; never silently spills to HBM)");
  }
  offset_ = aligned_off + bytes;
  return SramSlice{base_ + static_cast<uint64_t>(aligned_off), bytes};
}

void SramArena::restore(size_t mark) {
  if (mark > offset_) {
    throw std::invalid_argument(
        "SramArena::restore: mark (" + std::to_string(mark) +
        ") exceeds current used offset (" + std::to_string(offset_) + ")");
  }
  offset_ = mark;
}

}  // namespace gaudirt
