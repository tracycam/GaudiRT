// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaudirt::detail {

// Patch target records inside `patched_blobs` for zero-recompile hot updates.
struct AddrPatchTarget {
  uint32_t patch_id = 0;
  int64_t byte_offset = 0;
  size_t lo_word_off = 0;  // Byte offset of 32-bit addr_lo inside patched_blobs
  size_t hi_word_off = 0;  // Byte offset of 32-bit addr_hi inside patched_blobs
};

struct SrfPatchTarget {
  uint32_t patch_id = 0;
  size_t val_word_off = 0;  // Byte offset of 32-bit SRF value inside patched_blobs
};

// Precomputed compile-time [min_offset, max_offset] per PatchSlot so set_addr()
// validates all derived target addresses atomically in O(1) BEFORE mutating any
// descriptor byte (strong exception guarantee).
struct SlotOffsetBounds {
  bool has_targets = false;
  int64_t min_offset = std::numeric_limits<int64_t>::max();
  int64_t max_offset = std::numeric_limits<int64_t>::min();
};

inline uint64_t apply_signed_offset(uint64_t base, int64_t offset) {
  if (offset < 0) {
    // Unsigned negation avoids signed overflow UB even for INT64_MIN.
    const uint64_t mag = 0ull - static_cast<uint64_t>(offset);
    if (mag > base) {
      throw std::invalid_argument(
          "PatchSlot negative offset underflows base address");
    }
    return base - mag;
  }
  const uint64_t pos = static_cast<uint64_t>(offset);
  if (base > UINT64_MAX - pos) {
    throw std::invalid_argument(
        "PatchSlot offset overflows 64-bit address space");
  }
  return base + pos;
}

inline std::vector<SlotOffsetBounds> build_slot_offset_bounds(
    size_t num_slots, const std::vector<AddrPatchTarget>& patches) {
  std::vector<SlotOffsetBounds> out(num_slots);
  for (const auto& t : patches) {
    if (t.patch_id >= num_slots) {
      throw std::logic_error("AddrPatchTarget patch_id out of range");
    }
    auto& b = out[t.patch_id];
    if (!b.has_targets) {
      b.has_targets = true;
      b.min_offset = t.byte_offset;
      b.max_offset = t.byte_offset;
    } else {
      if (t.byte_offset < b.min_offset) b.min_offset = t.byte_offset;
      if (t.byte_offset > b.max_offset) b.max_offset = t.byte_offset;
    }
  }
  return out;
}

// Atomically validate [min_offset, max_offset] and patch all targets for `patch_id`.
// Strong exception guarantee: if any derived address underflows, overflows, or
// resolves to 0, ZERO bytes of `blob` are modified.
inline void apply_addr_patches_atomic(
    std::vector<uint8_t>& blob, uint32_t patch_id, uint64_t new_base_addr,
    const SlotOffsetBounds& bounds,
    const std::vector<AddrPatchTarget>& patches) {
  if (new_base_addr == 0) {
    throw std::invalid_argument(
        "GraphExec::set_addr requires non-zero device address");
  }
  if (!bounds.has_targets) return;

  // Phase 1: Validate extreme bounds before writing a single byte.
  const uint64_t lo_addr = apply_signed_offset(new_base_addr, bounds.min_offset);
  (void)apply_signed_offset(new_base_addr, bounds.max_offset);
  if (lo_addr == 0) {
    throw std::invalid_argument(
        "PatchSlot offset resolves to invalid zero device address");
  }

  // Phase 2: All derived offsets are proven in [1, UINT64_MAX]; commit writes.
  uint8_t* base = blob.data();
  for (const auto& t : patches) {
    if (t.patch_id != patch_id) continue;
    const uint64_t val = apply_signed_offset(new_base_addr, t.byte_offset);
    const uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(val >> 32);
    std::memcpy(base + t.lo_word_off, &lo, sizeof(lo));
    std::memcpy(base + t.hi_word_off, &hi, sizeof(hi));
  }
}

// Physical SCAL queue ownership & fault quarantine state machine.
enum class QueueSlotState : uint8_t {
  Free = 0,
  Owned = 1,
  Faulted = 2,  // Permanently quarantined after failed ~Stream() drain
};

template <size_t N>
class QueueSlotTable {
 public:
  void acquire(int slot, const char* name) {
    if (slot < 0 || static_cast<size_t>(slot) >= N) {
      throw std::invalid_argument("Invalid physical stream slot");
    }
    std::lock_guard<std::mutex> lk(mu_);
    const QueueSlotState st = slots_[static_cast<size_t>(slot)];
    if (st == QueueSlotState::Owned) {
      throw std::runtime_error(
          std::string("Physical Gaudi2 queue '") + name +
          "' is already owned by an active Stream");
    }
    if (st == QueueSlotState::Faulted) {
      throw std::runtime_error(
          std::string("Physical Gaudi2 queue '") + name +
          "' is permanently faulted after an unsuccessful drain and cannot be reused");
    }
    slots_[static_cast<size_t>(slot)] = QueueSlotState::Owned;
  }

  void release_clean(int slot) noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (slots_[static_cast<size_t>(slot)] == QueueSlotState::Owned) {
      slots_[static_cast<size_t>(slot)] = QueueSlotState::Free;
    }
  }

  void mark_faulted(int slot) noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return;
    std::lock_guard<std::mutex> lk(mu_);
    slots_[static_cast<size_t>(slot)] = QueueSlotState::Faulted;
  }

  QueueSlotState state(int slot) const noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return QueueSlotState::Faulted;
    std::lock_guard<std::mutex> lk(mu_);
    return slots_[static_cast<size_t>(slot)];
  }

 private:
  mutable std::mutex mu_;
  std::array<QueueSlotState, N> slots_{};
};

// Destructor drain coordinator shared by Stream::Impl::~Impl() and host tests:
//   - Only calls `on_clean_release()` if `drain_fn()` completes without error.
//   - On timeout/driver failure, reports a fatal diagnostic and calls
//     `on_fault_quarantine()` to pin in-flight device buffers and quarantine the
//     physical queue slot (preventing device UAF and unsafe queue reuse).
template <typename DrainFn, typename CleanReleaseFn, typename FaultQuarantineFn>
bool finalize_stream_drain(bool has_pending_work,
                           const char* queue_label,
                           DrainFn&& drain_fn,
                           CleanReleaseFn&& on_clean_release,
                           FaultQuarantineFn&& on_fault_quarantine) noexcept {
  bool drained = true;
  if (has_pending_work) {
    try {
      drain_fn();
    } catch (const std::exception& e) {
      drained = false;
      std::fprintf(
          stderr,
          "[GaudiRT FATAL] ~Stream() failed to drain queue '%s': %s; "
          "quarantining in-flight device resources and disabling queue reuse\n",
          queue_label ? queue_label : "unknown", e.what());
    } catch (...) {
      drained = false;
      std::fprintf(
          stderr,
          "[GaudiRT FATAL] ~Stream() failed to drain queue '%s' (unknown error); "
          "quarantining in-flight device resources and disabling queue reuse\n",
          queue_label ? queue_label : "unknown");
    }
  }
  if (drained) {
    on_clean_release();
  } else {
    on_fault_quarantine();
  }
  return drained;
}

}  // namespace gaudirt::detail
