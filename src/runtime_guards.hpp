// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gaudirt/types.hpp"

namespace gaudirt::detail {

// Selects which patched descriptor blob an AddrPatchTarget lives inside.
enum class PatchBlobKind : uint8_t {
  Compute = 0,  // MME/TPC patched blob (zero-PDMA host_shared ring)
  Edma = 1,     // EDMA patched blob (hbm_shared ring; EDMA QMAN cannot read PCIe)
};

// Patch target records inside `patched_blobs` for zero-recompile hot updates.
struct AddrPatchTarget {
  uint32_t patch_id = 0;
  int64_t byte_offset = 0;
  size_t lo_word_off = 0;  // Byte offset of 32-bit addr_lo inside target patched blob
  size_t hi_word_off = 0;  // Byte offset of 32-bit addr_hi inside target patched blob
  PatchBlobKind target_blob = PatchBlobKind::Compute;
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

// Atomically validate [min_offset, max_offset] and patch all targets for `patch_id`
// across compute and/or EDMA patched descriptor blobs.
// Strong exception guarantee: if any derived address underflows, overflows, or
// resolves to 0, ZERO bytes of either blob are modified.
inline void apply_addr_patches_atomic(
    std::vector<uint8_t>& compute_blob, std::vector<uint8_t>* edma_blob,
    uint32_t patch_id, uint64_t new_base_addr,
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
  for (const auto& t : patches) {
    if (t.patch_id != patch_id) continue;
    uint8_t* base = nullptr;
    if (t.target_blob == PatchBlobKind::Edma) {
      if (!edma_blob) {
        throw std::logic_error("EDMA AddrPatchTarget requires non-null edma_blob");
      }
      base = edma_blob->data();
    } else {
      base = compute_blob.data();
    }
    const uint64_t val = apply_signed_offset(new_base_addr, t.byte_offset);
    const uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(val >> 32);
    std::memcpy(base + t.lo_word_off, &lo, sizeof(lo));
    std::memcpy(base + t.hi_word_off, &hi, sizeof(hi));
  }
}

inline void apply_addr_patches_atomic(
    std::vector<uint8_t>& blob, uint32_t patch_id, uint64_t new_base_addr,
    const SlotOffsetBounds& bounds,
    const std::vector<AddrPatchTarget>& patches) {
  apply_addr_patches_atomic(blob, nullptr, patch_id, new_base_addr, bounds, patches);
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

  // Atomically acquires the lowest-index Free slot in [first_slot, last_slot_inclusive].
  int acquire_first_free(int first_slot, int last_slot_inclusive, const char* family_name) {
    if (first_slot < 0 || last_slot_inclusive < first_slot ||
        static_cast<size_t>(last_slot_inclusive) >= N) {
      throw std::invalid_argument("Invalid physical stream slot range");
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (int s = first_slot; s <= last_slot_inclusive; ++s) {
      if (slots_[static_cast<size_t>(s)] == QueueSlotState::Free) {
        slots_[static_cast<size_t>(s)] = QueueSlotState::Owned;
        return s;
      }
    }
    throw std::runtime_error(
        std::string("All physical Gaudi2 queues in family '") + family_name +
        "' are currently owned or faulted");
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

// Strong-exception-safe lazy initialization of a coupled RAII pair (e.g. device
// ring buffer + host staging buffer). Neither target member is modified unless
// BOTH allocations succeed; if the second allocation throws, the first temporary
// is automatically released and a subsequent retry on the same object succeeds.
template <typename First, typename Second, typename AllocFirst, typename AllocSecond>
void ensure_pair_initialized(First& first, Second& second,
                             AllocFirst&& alloc_first,
                             AllocSecond&& alloc_second) {
  if (first && second) return;
  First tmp_first = alloc_first();
  Second tmp_second = alloc_second();
  first = std::move(tmp_first);
  second = std::move(tmp_second);
}

// Pre-allocated single-node quarantine carrier. Allocates its std::list node up
// front during normal resource construction so committing resources into a
// device-wide quarantine list on destructor drain failure is strictly noexcept
// and performs ZERO heap allocations (immune to std::bad_alloc).
template <typename Bundle>
class QuarantineSlot {
 public:
  QuarantineSlot() { node_.emplace_back(); }

  Bundle& bundle() noexcept { return node_.front(); }

  void commit_into(std::mutex& mu, std::list<Bundle>& dst) noexcept {
    if (node_.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    dst.splice(dst.end(), node_);
  }

 private:
  std::list<Bundle> node_;
};

// Pure-host EDMA 1D/2D planning and checked 32-bit box_offset calculation
// shared between src/graph.cpp and host unit tests (single source of truth).
constexpr uint32_t kEdmaComputeEngines = 5u;
constexpr size_t kEdmaMaxLinearChunk = 1024ull * 1024ull * 1024ull;

struct EdmaOpPlan {
  AddrRef dst{};
  AddrRef src{};
  uint32_t row_bytes = 0;   // Linear: total bytes; 2D: bytes per row
  uint32_t rows = 1;        // Linear: 1; 2D: number of rows
  uint32_t dst_stride = 0;  // 2D only
  uint32_t src_stride = 0;  // 2D only
  bool is_2d = false;
};

inline uint32_t checked_edma_u32(uint64_t val, const char* what) {
  if (val > UINT32_MAX) {
    throw std::invalid_argument(
        std::string("Gaudi2 EDMA descriptor 32-bit overflow in ") + what +
        " (value=" + std::to_string(val) + ")");
  }
  return static_cast<uint32_t>(val);
}

inline std::vector<EdmaOpPlan> plan_edma_linear_ops(AddrRef dst, AddrRef src,
                                                    size_t bytes) {
  if (bytes == 0) {
    throw std::invalid_argument("edma_copy bytes must be > 0");
  }
  if ((!dst.is_patched() && dst.addr == 0) || (!src.is_patched() && src.addr == 0)) {
    throw std::invalid_argument("edma_copy fixed addresses must be non-zero");
  }
  std::vector<EdmaOpPlan> ops;
  for (size_t off = 0; off < bytes; off += kEdmaMaxLinearChunk) {
    if (off > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::invalid_argument("edma_copy byte offset exceeds int64_t range");
    }
    const uint32_t len =
        static_cast<uint32_t>(std::min(kEdmaMaxLinearChunk, bytes - off));
    EdmaOpPlan rec{};
    rec.dst = dst + static_cast<int64_t>(off);
    rec.src = src + static_cast<int64_t>(off);
    rec.row_bytes = len;
    rec.rows = 1u;
    rec.is_2d = false;
    ops.push_back(rec);
  }
  return ops;
}

inline std::vector<EdmaOpPlan> plan_edma_2d_ops(AddrRef dst, AddrRef src,
                                                uint32_t row_bytes, uint32_t rows,
                                                uint32_t dst_stride, uint32_t src_stride,
                                                size_t& src_span_out,
                                                size_t& dst_span_out) {
  if (row_bytes == 0 || rows == 0) {
    throw std::invalid_argument("edma_copy_2d row_bytes and rows must be > 0");
  }
  if ((!dst.is_patched() && dst.addr == 0) || (!src.is_patched() && src.addr == 0)) {
    throw std::invalid_argument("edma_copy_2d fixed addresses must be non-zero");
  }

  // Single-row 2D copy never advances by stride; delegate directly to 1D linear copy.
  if (rows == 1u) {
    src_span_out = row_bytes;
    dst_span_out = row_bytes;
    return plan_edma_linear_ops(dst, src, row_bytes);
  }

  const uint32_t eff_src_stride = src_stride ? src_stride : row_bytes;
  const uint32_t eff_dst_stride = dst_stride ? dst_stride : row_bytes;
  if (eff_src_stride < row_bytes || eff_dst_stride < row_bytes) {
    throw std::invalid_argument(
        "edma_copy_2d strides must be >= row_bytes when rows > 1");
  }

  const uint64_t src_span64 =
      static_cast<uint64_t>(rows - 1u) * eff_src_stride + row_bytes;
  const uint64_t dst_span64 =
      static_cast<uint64_t>(rows - 1u) * eff_dst_stride + row_bytes;
  src_span_out = static_cast<size_t>(src_span64);
  dst_span_out = static_cast<size_t>(dst_span64);

  const uint64_t max_stride = std::max<uint64_t>(eff_src_stride, eff_dst_stride);
  std::vector<EdmaOpPlan> ops;

  // If 4 * max_stride exceeds uint32_t, a 5-engine 2D tensor WD cannot represent
  // box_offset[4] = 4 * rows_per_eng * max_stride in 32 bits. Lower row-by-row to
  // 1D linear copies using full 64-bit base offsets so valid large-stride copies work.
  if (4ull * max_stride > UINT32_MAX) {
    for (uint32_t r = 0; r < rows; ++r) {
      const uint64_t s_off = static_cast<uint64_t>(r) * eff_src_stride;
      const uint64_t d_off = static_cast<uint64_t>(r) * eff_dst_stride;
      auto row_ops = plan_edma_linear_ops(dst + static_cast<int64_t>(d_off),
                                          src + static_cast<int64_t>(s_off),
                                          row_bytes);
      ops.insert(ops.end(), row_ops.begin(), row_ops.end());
    }
    return ops;
  }

  // Largest chunk such that 4 * ceil(r_cnt / 5) * max_stride <= UINT32_MAX.
  const uint64_t max_rows_per_eng = UINT32_MAX / (4ull * max_stride);
  const uint32_t max_rows_per_op = static_cast<uint32_t>(
      std::min<uint64_t>(UINT32_MAX, max_rows_per_eng * kEdmaComputeEngines));

  for (uint32_t r0 = 0; r0 < rows; r0 += max_rows_per_op) {
    const uint32_t r_cnt = std::min(max_rows_per_op, rows - r0);
    const uint64_t s_off = static_cast<uint64_t>(r0) * eff_src_stride;
    const uint64_t d_off = static_cast<uint64_t>(r0) * eff_dst_stride;
    if (r_cnt == 1u) {
      auto row_ops = plan_edma_linear_ops(dst + static_cast<int64_t>(d_off),
                                          src + static_cast<int64_t>(s_off),
                                          row_bytes);
      ops.insert(ops.end(), row_ops.begin(), row_ops.end());
      continue;
    }
    EdmaOpPlan rec{};
    rec.dst = dst + static_cast<int64_t>(d_off);
    rec.src = src + static_cast<int64_t>(s_off);
    rec.row_bytes = row_bytes;
    rec.rows = r_cnt;
    rec.src_stride = eff_src_stride;
    rec.dst_stride = eff_dst_stride;
    rec.is_2d = true;
    ops.push_back(rec);
  }
  return ops;
}

inline void compute_edma_box_offsets(
    const EdmaOpPlan& op, uint32_t& per_eng_span_out,
    std::array<uint32_t, kEdmaComputeEngines>& src_offsets_out,
    std::array<uint32_t, kEdmaComputeEngines>& dst_offsets_out) {
  if (!op.is_2d) {
    const uint64_t raw_chunk =
        (static_cast<uint64_t>(op.row_bytes) + kEdmaComputeEngines - 1ull) /
        kEdmaComputeEngines;
    const uint64_t chunk =
        (op.row_bytes >= kEdmaComputeEngines * 128u)
            ? ((raw_chunk + 127ull) & ~127ull)
            : static_cast<uint64_t>(op.row_bytes);
    per_eng_span_out = checked_edma_u32(chunk, "linear box_size[0]");
    for (uint32_t e = 0; e < kEdmaComputeEngines; ++e) {
      const uint32_t off =
          checked_edma_u32(static_cast<uint64_t>(e) * chunk, "linear box_offset");
      src_offsets_out[e] = off;
      dst_offsets_out[e] = off;
    }
  } else {
    const uint64_t rows_per_eng =
        (static_cast<uint64_t>(op.rows) + kEdmaComputeEngines - 1ull) /
        kEdmaComputeEngines;
    per_eng_span_out = checked_edma_u32(rows_per_eng, "2D box_size[1]");
    for (uint32_t e = 0; e < kEdmaComputeEngines; ++e) {
      src_offsets_out[e] = checked_edma_u32(
          static_cast<uint64_t>(e) * rows_per_eng * op.src_stride,
          "2D src box_offset");
      dst_offsets_out[e] = checked_edma_u32(
          static_cast<uint64_t>(e) * rows_per_eng * op.dst_stride,
          "2D dst box_offset");
    }
  }
}

}  // namespace gaudirt::detail
