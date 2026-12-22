// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#include "gaudirt/types.hpp"

namespace gaudirt::detail {

// Selects which engine group's patched static descriptor blob an AddrPatchTarget lives in.
// Gaudi2 Engine ARCs (MME, TPC, EDMA) maintain independent static CQ base registers
// (CQ_PTR_HI), so separating all 3 domains keeps unpatched engine descriptors in HBM.
enum class PatchBlobKind : uint8_t {
  Mme  = 0,  // MME patched blob (zero-PDMA host_shared ring)
  Tpc  = 1,  // TPC patched blob (zero-PDMA host_shared ring)
  Edma = 2,  // EDMA patched blob (hbm_shared ring; EDMA QMAN cannot read PCIe)
};

inline constexpr size_t kNumEngineBlobDomains = 3u;

// Patch target records inside per-engine patched descriptor blobs for zero-recompile updates.
struct AddrPatchTarget {
  uint32_t patch_id = 0;
  int64_t byte_offset = 0;
  size_t lo_word_off = 0;  // Byte offset of 32-bit addr_lo inside target patched blob
  size_t hi_word_off = 0;  // Byte offset of 32-bit addr_hi inside target patched blob
  PatchBlobKind target_blob = PatchBlobKind::Tpc;
  size_t access_bytes = 0;  // Bounding access length in bytes (0 = base-byte only)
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
  bool touches_edma = false;
  int64_t min_offset = std::numeric_limits<int64_t>::max();
  int64_t max_offset = std::numeric_limits<int64_t>::min();
  // Exact inclusive max end byte `offset + access_bytes - 1` across ALL target blobs
  // (catches 64-bit wraparound for patched MME/TPC/predicate targets, not only EDMA).
  int64_t max_end_i64 = std::numeric_limits<int64_t>::min();
  uint64_t max_end_extra = 0;
  // Exact inclusive [edma_min_offset, edma_max_end_i64 + edma_max_end_extra] byte bounds
  // across all EDMA targets (captures `offset + access_bytes - 1` even past INT64_MAX).
  int64_t edma_min_offset = std::numeric_limits<int64_t>::max();
  int64_t edma_max_end_i64 = std::numeric_limits<int64_t>::min();
  uint64_t edma_max_end_extra = 0;
};

// Per-PatchSlot congruence constraint: (base_addr + offset) % align == 0,
// normalized to `base_addr % align == required_base_mod` for power-of-two align >= 1.
struct SlotAlignmentConstraint {
  uint64_t align = 1ull;              // Power of two (>= 1); 1 means unconstrained
  uint64_t required_base_mod = 0ull;  // In [0, align)
};

inline constexpr bool is_power_of_two_u64(uint64_t v) noexcept {
  return v != 0ull && (v & (v - 1ull)) == 0ull;
}

inline size_t checked_align_up_sz(size_t v, size_t align) {
  if (!is_power_of_two_u64(align)) {
    throw std::invalid_argument("checked_align_up_sz: alignment must be a non-zero power of two");
  }
  const size_t mask = align - 1u;
  if (v > std::numeric_limits<size_t>::max() - mask) {
    throw std::overflow_error("checked_align_up_sz: size overflow");
  }
  return (v + mask) & ~mask;
}

inline std::string format_hex_u64(uint64_t v) {
  char buf[20];
  std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}

inline void validate_host_ptr(const void* ptr, size_t bytes, const char* what) {
  if (bytes > 0u && ptr == nullptr) {
    throw std::invalid_argument(std::string(what) + ": null host pointer for non-zero transfer");
  }
}

inline void validate_dma_range(uint64_t addr, size_t bytes, const char* what) {
  if (bytes == 0u) return;
  if (addr == 0ull) {
    throw std::invalid_argument(std::string(what) + ": null device address for non-zero transfer");
  }
  if (static_cast<uint64_t>(bytes) > std::numeric_limits<uint64_t>::max() - addr) {
    throw std::invalid_argument(std::string(what) + ": address range overflows 64-bit address space");
  }
}

inline constexpr size_t kPdmaMaxChunkBytes = 1024ull * 1024ull * 1024ull;  // 1 GiB

template <typename Fn>
inline void for_each_pdma_chunk(size_t bytes, Fn&& fn) {
  size_t off = 0u;
  while (off < bytes) {
    const size_t chunk = std::min(kPdmaMaxChunkBytes, bytes - off);
    fn(off, chunk);
    off += chunk;
  }
}

inline SlotAlignmentConstraint make_slot_alignment(int64_t patch_offset, uint64_t align) {
  if (!is_power_of_two_u64(align)) {
    throw std::invalid_argument("Alignment must be a non-zero power of two");
  }
  if (align == 1ull) return SlotAlignmentConstraint{1ull, 0ull};
  const uint64_t mask = align - 1ull;
  // Two's complement unsigned arithmetic avoids signed overflow UB even for INT64_MIN.
  const uint64_t off_mod = static_cast<uint64_t>(patch_offset) & mask;
  const uint64_t req_mod = (0ull - off_mod) & mask;
  return SlotAlignmentConstraint{align, req_mod};
}

inline bool slot_alignment_compatible(const SlotAlignmentConstraint& a,
                                      const SlotAlignmentConstraint& b) noexcept {
  const uint64_t common_mask = std::min(a.align, b.align) - 1ull;
  return ((a.required_base_mod ^ b.required_base_mod) & common_mask) == 0ull;
}

inline bool merge_slot_alignment(SlotAlignmentConstraint& dst,
                                 const SlotAlignmentConstraint& req) noexcept {
  if (!slot_alignment_compatible(dst, req)) return false;
  if (req.align > dst.align) {
    dst = req;
  }
  return true;
}

inline bool addr_satisfies_alignment(uint64_t base_addr,
                                     const SlotAlignmentConstraint& c) noexcept {
  if (c.align <= 1ull) return true;
  return (base_addr & (c.align - 1ull)) == c.required_base_mod;
}

inline void validate_addr_slot_alignment(uint64_t new_base_addr,
                                         const SlotAlignmentConstraint& c) {
  if (!addr_satisfies_alignment(new_base_addr, c)) {
    throw std::invalid_argument(
        "GraphExec::set_addr: address violates PatchSlot " + std::to_string(c.align) +
        "-byte alignment contract (base mod " + std::to_string(c.align) + " = " +
        std::to_string(new_base_addr & (c.align - 1ull)) + ", required " +
        std::to_string(c.required_base_mod) + ")");
  }
}

// Gaudi2 Host PMMU device VAs (4 KiB pool, 2 MiB hugepage pool, SCAL host_shared)
// all live in 0xfff0_0000_0000_0000 .. 0xfff0_ffff_ffff_ffff.
// TPC and MME can read/write Host PMMU directly over PCIe, whereas Compute EDMA
// cannot cross PCIe (Pitfall #10).
inline constexpr bool is_gaudi2_host_pmmu_addr(uint64_t addr) noexcept {
  return (addr >> 48) == 0xfff0ull;
}

inline constexpr bool range_touches_host_pmmu(uint64_t lo_addr,
                                              uint64_t hi_addr) noexcept {
  constexpr uint64_t kPmmuLo = 0xfff0000000000000ull;
  constexpr uint64_t kPmmuHi = 0xfff0ffffffffffffull;
  return lo_addr <= kPmmuHi && hi_addr >= kPmmuLo;
}

inline void require_edma_non_host_pmmu(uint64_t lo_addr, uint64_t hi_addr,
                                       const char* context) {
  if (range_touches_host_pmmu(lo_addr, hi_addr)) {
    throw std::invalid_argument(
        std::string(context) +
        ": Gaudi2 Compute EDMA cannot access Host PMMU PCIe addresses (0xfff0_...); "
        "use PDMA (copy_h2d / copy_d2h) or direct TPC/MME loads instead");
  }
}

// Gaudi2 Engine ARC static CQ (ECB_CMD_STATIC_DESC_V2) programs CQ_PTR_HI once
// from recipe_base[0] >> 32 and computes CQ_PTR_LO as a 32-bit addition
// `(uint32_t)base[idx] + addr_offset` with NO carry into CQ_PTR_HI (Pitfall #35).
// Every static-CQ recipe descriptor buffer must therefore reside strictly inside
// a single 4 GiB VA window: `(addr >> 32) == ((addr + bytes - 1) >> 32)`.
inline constexpr bool same_4g_window(uint64_t addr, size_t bytes) noexcept {
  if (bytes == 0u) return true;
  if (bytes > (1ull << 32)) return false;
  const uint64_t last_off = static_cast<uint64_t>(bytes - 1u);
  if (addr > UINT64_MAX - last_off) return false;
  return (addr >> 32) == ((addr + last_off) >> 32);
}

inline void require_same_4g_window(uint64_t addr, size_t bytes, const char* context) {
  if (!same_4g_window(addr, bytes)) {
    throw std::logic_error(
        std::string(context) + ": recipe buffer [" +
        format_hex_u64(addr) + ", +" + std::to_string(bytes) +
        " B) straddles a 4 GiB boundary (violates Gaudi2 32-bit static CQ_PTR_LO)");
  }
}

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

inline bool checked_mul_u64_val(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool checked_add_u64_val(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline uint64_t monotonic_now_ns() noexcept {
#ifdef __linux__
  struct timespec ts{};
  if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0) {
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
  }
#endif
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline uint64_t checked_add_u64_offset(uint64_t base, uint64_t delta, const char* what) {
  if (base > std::numeric_limits<uint64_t>::max() - delta) {
    throw std::overflow_error(std::string(what ? what : "checked_add_u64_offset") +
                              ": unsigned 64-bit address offset overflow");
  }
  return base + delta;
}

inline int64_t checked_add_u64_to_i64(int64_t base_off, uint64_t delta, const char* what) {
  const uint64_t room = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                        static_cast<uint64_t>(base_off);
  if (delta > room) {
    throw std::overflow_error(std::string(what ? what : "checked_add_u64_to_i64") +
                              ": signed 64-bit patch offset overflow");
  }
  return static_cast<int64_t>(static_cast<uint64_t>(base_off) + delta);
}

// Returns true iff `hi >= lo`, storing the exact unsigned distance `hi - lo` with zero UB
// even when `lo == INT64_MIN` and `hi == INT64_MAX`.
inline bool checked_diff_i64_u64(int64_t hi, int64_t lo, uint64_t& diff_out) noexcept {
  if (hi < lo) return false;
  diff_out = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
  return true;
}

inline uint32_t checked_narrow_u32(size_t v, const char* what) {
  if (v > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::overflow_error(std::string(what ? what : "checked_narrow_u32") +
                              ": value exceeds 32-bit unsigned range");
  }
  return static_cast<uint32_t>(v);
}

inline void normalize_signed_plus_span(int64_t offset, uint64_t extra,
                                       int64_t& out_i64, uint64_t& out_extra) noexcept {
  const uint64_t room = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                        static_cast<uint64_t>(offset);
  if (extra <= room) {
    out_i64 = static_cast<int64_t>(static_cast<uint64_t>(offset) + extra);
    out_extra = 0ull;
  } else {
    out_i64 = std::numeric_limits<int64_t>::max();
    out_extra = extra - room;
  }
}

inline bool normalized_end_greater(int64_t a_i64, uint64_t a_extra,
                                   int64_t b_i64, uint64_t b_extra) noexcept {
  return (a_i64 != b_i64) ? (a_i64 > b_i64) : (a_extra > b_extra);
}

inline void record_slot_target_bounds(SlotOffsetBounds& b,
                                      int64_t offset,
                                      size_t access_bytes) noexcept {
  const uint64_t tail = (access_bytes > 0u) ? static_cast<uint64_t>(access_bytes - 1u) : 0ull;
  int64_t end_i64 = 0;
  uint64_t end_extra = 0;
  normalize_signed_plus_span(offset, tail, end_i64, end_extra);
  if (!b.has_targets) {
    b.has_targets = true;
    b.min_offset = offset;
    b.max_offset = offset;
    b.max_end_i64 = end_i64;
    b.max_end_extra = end_extra;
  } else {
    if (offset < b.min_offset) b.min_offset = offset;
    if (offset > b.max_offset) b.max_offset = offset;
    if (normalized_end_greater(end_i64, end_extra, b.max_end_i64, b.max_end_extra)) {
      b.max_end_i64 = end_i64;
      b.max_end_extra = end_extra;
    }
  }
}

inline void record_edma_span(SlotOffsetBounds& b, int64_t offset, size_t access_bytes) noexcept {
  const uint64_t tail = (access_bytes > 0u) ? static_cast<uint64_t>(access_bytes - 1u) : 0ull;
  int64_t end_i64 = 0;
  uint64_t end_extra = 0;
  normalize_signed_plus_span(offset, tail, end_i64, end_extra);
  if (!b.touches_edma) {
    b.touches_edma = true;
    b.edma_min_offset = offset;
    b.edma_max_end_i64 = end_i64;
    b.edma_max_end_extra = end_extra;
  } else {
    if (offset < b.edma_min_offset) b.edma_min_offset = offset;
    if (normalized_end_greater(end_i64, end_extra, b.edma_max_end_i64, b.edma_max_end_extra)) {
      b.edma_max_end_i64 = end_i64;
      b.edma_max_end_extra = end_extra;
    }
  }
}

inline void merge_slot_offset_bounds(std::vector<SlotOffsetBounds>& dst,
                                     const std::vector<SlotOffsetBounds>& src) noexcept {
  for (size_t i = 0; i < src.size() && i < dst.size(); ++i) {
    if (!src[i].has_targets) continue;
    if (!dst[i].has_targets) {
      dst[i] = src[i];
      continue;
    }
    dst[i].min_offset = std::min(dst[i].min_offset, src[i].min_offset);
    dst[i].max_offset = std::max(dst[i].max_offset, src[i].max_offset);
    if (normalized_end_greater(src[i].max_end_i64, src[i].max_end_extra,
                               dst[i].max_end_i64, dst[i].max_end_extra)) {
      dst[i].max_end_i64 = src[i].max_end_i64;
      dst[i].max_end_extra = src[i].max_end_extra;
    }
    if (src[i].touches_edma) {
      if (!dst[i].touches_edma) {
        dst[i].touches_edma = true;
        dst[i].edma_min_offset = src[i].edma_min_offset;
        dst[i].edma_max_end_i64 = src[i].edma_max_end_i64;
        dst[i].edma_max_end_extra = src[i].edma_max_end_extra;
      } else {
        dst[i].edma_min_offset = std::min(dst[i].edma_min_offset, src[i].edma_min_offset);
        if (normalized_end_greater(src[i].edma_max_end_i64, src[i].edma_max_end_extra,
                                   dst[i].edma_max_end_i64, dst[i].edma_max_end_extra)) {
          dst[i].edma_max_end_i64 = src[i].edma_max_end_i64;
          dst[i].edma_max_end_extra = src[i].edma_max_end_extra;
        }
      }
    }
  }
}

inline std::vector<SlotOffsetBounds> build_slot_offset_bounds(
    size_t num_slots, const std::vector<AddrPatchTarget>& patches) {
  std::vector<SlotOffsetBounds> out(num_slots);
  for (const auto& t : patches) {
    if (t.patch_id >= num_slots) {
      throw std::logic_error("AddrPatchTarget patch_id out of range");
    }
    auto& b = out[t.patch_id];
    if (t.target_blob == PatchBlobKind::Edma) {
      record_edma_span(b, t.byte_offset, t.access_bytes);
    }
    const uint64_t tail =
        (t.access_bytes > 0u) ? static_cast<uint64_t>(t.access_bytes - 1u) : 0ull;
    int64_t end_i64 = 0;
    uint64_t end_extra = 0;
    normalize_signed_plus_span(t.byte_offset, tail, end_i64, end_extra);
    if (!b.has_targets) {
      b.has_targets = true;
      b.min_offset = t.byte_offset;
      b.max_offset = t.byte_offset;
      b.max_end_i64 = end_i64;
      b.max_end_extra = end_extra;
    } else {
      if (t.byte_offset < b.min_offset) b.min_offset = t.byte_offset;
      if (t.byte_offset > b.max_offset) b.max_offset = t.byte_offset;
      if (normalized_end_greater(end_i64, end_extra, b.max_end_i64, b.max_end_extra)) {
        b.max_end_i64 = end_i64;
        b.max_end_extra = end_extra;
      }
    }
  }
  return out;
}

inline void validate_addr_slot_bounds(uint64_t new_base_addr,
                                      const SlotOffsetBounds& bounds) {
  if (new_base_addr == 0) {
    throw std::invalid_argument(
        "GraphExec::set_addr requires non-zero device address");
  }
  if (!bounds.has_targets) return;
  const uint64_t lo_addr = apply_signed_offset(new_base_addr, bounds.min_offset);
  const uint64_t hi_addr = apply_signed_offset(new_base_addr, bounds.max_offset);
  if (lo_addr == 0) {
    throw std::invalid_argument(
        "PatchSlot offset resolves to invalid zero device address");
  }
  if (bounds.min_offset <= bounds.max_end_i64) {
    const uint64_t end_base = apply_signed_offset(new_base_addr, bounds.max_end_i64);
    if (bounds.max_end_extra > std::numeric_limits<uint64_t>::max() - end_base) {
      throw std::invalid_argument(
          "GraphExec::set_addr: patched operand access span overflows 64-bit address space");
    }
  }
  if (bounds.touches_edma) {
    uint64_t edma_lo = lo_addr;
    uint64_t edma_hi = hi_addr;
    if (bounds.edma_min_offset <= bounds.edma_max_end_i64) {
      edma_lo = apply_signed_offset(new_base_addr, bounds.edma_min_offset);
      edma_hi = apply_signed_offset(new_base_addr, bounds.edma_max_end_i64);
      if (bounds.edma_max_end_extra > std::numeric_limits<uint64_t>::max() - edma_hi) {
        throw std::invalid_argument(
            "GraphExec::set_addr: EDMA transfer span overflows 64-bit address space");
      }
      edma_hi += bounds.edma_max_end_extra;
    }
    require_edma_non_host_pmmu(edma_lo, edma_hi, "GraphExec::set_addr");
  }
}

// Atomically validate [min_offset, max_offset] and patch all targets for `patch_id`
// across MME, TPC, and EDMA patched descriptor blobs.
// Strong exception guarantee: if any derived address underflows, overflows, resolves
// to 0, or binds an EDMA target to Host PMMU, ZERO bytes of any blob are modified.
inline void apply_addr_patches_atomic(
    const std::array<std::vector<uint8_t>*, kNumEngineBlobDomains>& blobs,
    uint32_t patch_id, uint64_t new_base_addr,
    const SlotOffsetBounds& bounds,
    const std::vector<AddrPatchTarget>& patches) {
  if (new_base_addr == 0) {
    throw std::invalid_argument(
        "GraphExec::set_addr requires non-zero device address");
  }
  if (!bounds.has_targets) return;

  // Phase 1: Validate extreme bounds & EDMA domain constraints before writing a single byte.
  validate_addr_slot_bounds(new_base_addr, bounds);

  // Phase 2: All derived offsets are proven in [1, UINT64_MAX]; commit writes.
  for (const auto& t : patches) {
    if (t.patch_id != patch_id) continue;
    const size_t dom = static_cast<size_t>(t.target_blob);
    if (dom >= kNumEngineBlobDomains || !blobs[dom]) {
      throw std::logic_error("AddrPatchTarget references missing engine blob domain");
    }
    uint8_t* base = blobs[dom]->data();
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
  std::array<std::vector<uint8_t>*, kNumEngineBlobDomains> blobs{&blob, &blob, &blob};
  apply_addr_patches_atomic(blobs, patch_id, new_base_addr, bounds, patches);
}

// -----------------------------------------------------------------------------
// Host NUMA locality helpers for device-facing DMA / host_shared allocations.
// Zero external dependencies (no libnuma): uses sysfs + raw Linux mempolicy syscalls,
// never overrides an explicit caller mempolicy (only activates on MPOL_DEFAULT),
// and gracefully degrades to a no-op under seccomp/containers/non-Linux hosts.
// -----------------------------------------------------------------------------
inline constexpr int32_t kMaxSupportedNumaNodes = 1024;

inline int32_t parse_numa_node_string(const std::string& raw) noexcept {
  size_t pos = 0;
  while (pos < raw.size() &&
         (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == '\r' || raw[pos] == '\n')) {
    ++pos;
  }
  if (pos == raw.size()) return -1;
  char* end = nullptr;
  errno = 0;
  const long val = std::strtol(raw.c_str() + pos, &end, 10);
  if (errno != 0 || end == raw.c_str() + pos) return -1;
  while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
  if (*end != '\0') return -1;
  if (val < 0 || val >= static_cast<long>(kMaxSupportedNumaNodes)) return -1;
  return static_cast<int32_t>(val);
}

inline int32_t read_pci_numa_node(
    const char* pci_bus_id,
    const char* sysfs_pci_root = "/sys/bus/pci/devices") noexcept {
  if (!pci_bus_id || pci_bus_id[0] == '\0' || !sysfs_pci_root || sysfs_pci_root[0] == '\0') {
    return -1;
  }
  try {
    const std::string path =
        std::string(sysfs_pci_root) + "/" + pci_bus_id + "/numa_node";
    std::ifstream ifs(path);
    if (!ifs.is_open()) return -1;
    std::string content;
    std::getline(ifs, content);
    return parse_numa_node_string(content);
  } catch (...) {
    return -1;
  }
}

class ScopedNumaPreferred {
 public:
  explicit ScopedNumaPreferred(int32_t target_node) noexcept {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
    constexpr int kMpolDefault = 0;
    constexpr int kMpolPreferred = 1;
    if (target_node < 0 || target_node >= kMaxSupportedNumaNodes) return;

    int cur_mode = -1;
    if (::syscall(SYS_get_mempolicy, &cur_mode, nullptr, 0UL, nullptr, 0UL) != 0) {
      return;
    }
    // Strictly respect any explicit caller mempolicy (e.g. numactl --membind).
    if (cur_mode != kMpolDefault) return;

    constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8u;
    constexpr size_t kMaskWords =
        (static_cast<size_t>(kMaxSupportedNumaNodes) + kBitsPerWord - 1u) / kBitsPerWord;
    std::array<unsigned long, kMaskWords> mask{};
    const size_t idx = static_cast<size_t>(target_node);
    mask[idx / kBitsPerWord] = 1UL << (idx % kBitsPerWord);
    const unsigned long maxnode = static_cast<unsigned long>(idx + 2u);
    if (::syscall(SYS_set_mempolicy, kMpolPreferred, mask.data(), maxnode) == 0) {
      active_ = true;
    }
#else
    (void)target_node;
#endif
  }

  ~ScopedNumaPreferred() noexcept {
#if defined(__linux__) && defined(SYS_set_mempolicy)
    if (active_) {
      constexpr int kMpolDefault = 0;
      (void)::syscall(SYS_set_mempolicy, kMpolDefault, nullptr, 0UL);
    }
#endif
  }

  ScopedNumaPreferred(const ScopedNumaPreferred&) = delete;
  ScopedNumaPreferred& operator=(const ScopedNumaPreferred&) = delete;

  bool active() const noexcept { return active_; }

 private:
  bool active_ = false;
};

// When the submitting CPU thread runs on a different NUMA socket than `dev_numa`,
// write-back stores into device-local `host_shared` memory leave Modified cachelines
// on the remote socket, forcing two-hop cross-UPI directory snoops when all 24 TPCs
// + 2 MMEs DMA-read descriptors. Flushing those lines out of the remote socket cache
// avoids the snoop storm while keeping the fast path (cur_numa == dev_numa) a pure
// ~12 ns vDSO check with zero flushes (preserving local LLC / Intel DDIO hits).
inline bool cpu_has_clflushopt() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (__get_cpuid_max(0u, nullptr) < 7u) return false;
    __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
    return (ebx & (1u << 23)) != 0u;  // CPUID.(EAX=7,ECX=0):EBX[23] = CLFLUSHOPT
  }();
  return supported;
#else
  return false;
#endif
}

inline bool flush_host_dma_if_remote_numa(const void* ptr, size_t bytes,
                                          int32_t dev_numa) noexcept {
  if (!ptr || bytes == 0u || dev_numa < 0) return false;
#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
  unsigned cpu = 0u, cur_node = 0u;
  if (::getcpu(&cpu, &cur_node) != 0) return false;
  if (static_cast<int32_t>(cur_node) == dev_numa) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(63u);
  const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
#if defined(__GNUC__) || defined(__clang__)
  if (cpu_has_clflushopt()) {
    // Pipelined CLFLUSHOPT avoids serializing every 64B cacheline (~10x faster than CLFLUSH).
    for (uintptr_t p = base; p < end; p += 64u) {
      asm volatile("clflushopt (%0)" : : "r"(p) : "memory");
    }
    _mm_sfence();
    return true;
  }
#endif
  for (uintptr_t p = base; p < end; p += 64u) {
    _mm_clflush(reinterpret_cast<const void*>(p));
  }
  _mm_sfence();
  return true;
#else
  (void)ptr;
  (void)bytes;
  (void)dev_numa;
  return false;
#endif
}

}  // namespace gaudirt::detail

namespace gaudirt {

// Strict unique-Device lifetime & external-child registration state.
// Holds ZERO pointers back to Device, SCAL, or child resources (cycle-free by construction).
// Ownership separation:
//   - Each public handle (Buffer, HostBuffer, HostMapping, Stream, TpcKernel, GraphExec,
//     Comm, StreamProfiler) acquires its own explicit lease at construction and releases it
//     when the public handle is destroyed.
//   - Internal storage buffers and in-flight hardware keepalive references (e.g. Stream
//     rings, TpcKernel code buffers, GraphExec blobs, quarantined tickets) are NOT tracked
//     as external handles, so quarantine requires zero graph traversal or use_count guessing.
//   - Synchronous Device operations acquire an ActiveOp lease so concurrent Device::close()
//     cannot tear down SCAL/fd while an operation is executing.
enum class DeviceResourceKind : uint8_t {
  Buffer = 0,
  HostBuffer = 1,
  HostMapping = 2,
  Stream = 3,
  TpcKernel = 4,
  GraphExec = 5,
  Comm = 6,
  Profiler = 7,
  ActiveOp = 8,
  Count = 9,
};

inline constexpr size_t kDeviceResourceKindCount =
    static_cast<size_t>(DeviceResourceKind::Count);

enum class DeviceExecState : uint8_t {
  Healthy = 0,
  Faulted = 1,  // Sticky fail-stop: post-submit/indeterminate/drain/unmap fault occurred.
};

enum class DeviceLifeState : uint8_t {
  Open = 0,
  Closing = 1,            // close() / ~Device() tearing down; new external leases rejected.
  Closed = 2,             // scal_destroy + transport close + hlthunk_close == 0 confirmed.
  ClosedUnconfirmed = 3,  // Teardown skipped (leaked external) or driver close failed.
};

// Intrusive singly-linked retirement node (16 B, zero allocation on push/drain).
struct RetireNode {
  RetireNode* next = nullptr;
  void (*reclaim)(RetireNode*, bool hw_stopped) noexcept = nullptr;
};

// Single device-wide intrusive retirement list. Push and drain are strictly noexcept
// and perform zero heap allocations.
class RetireList {
 public:
  void push(RetireNode* node) noexcept {
    if (!node) return;
    std::lock_guard<std::mutex> lk(mu_);
    node->next = head_;
    head_ = node;
  }

  size_t drain(bool hw_stopped) noexcept {
    RetireNode* cur = nullptr;
    {
      std::lock_guard<std::mutex> lk(mu_);
      cur = std::exchange(head_, nullptr);
    }
    size_t count = 0u;
    while (cur) {
      RetireNode* next = cur->next;
      cur->next = nullptr;
      if (cur->reclaim) {
        cur->reclaim(cur, hw_stopped);
      }
      cur = next;
      ++count;
    }
    return count;
  }

  bool empty() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return head_ == nullptr;
  }

  ~RetireList() noexcept {
    // Only reachable if DeviceLifetimeState was destroyed without calling drain().
    (void)drain(/*hw_stopped=*/false);
  }

 private:
  mutable std::mutex mu_;
  RetireNode* head_ = nullptr;
};

struct DeviceLifetimeState {
  uint64_t device_uid = 0;
  std::atomic<uint8_t> exec_state{static_cast<uint8_t>(DeviceExecState::Healthy)};
  std::atomic<uint8_t> life_state{static_cast<uint8_t>(DeviceLifeState::Open)};
  std::atomic<bool> scal_destroyed{false};
  std::atomic<bool> fd_closed{false};
  std::array<std::atomic<size_t>, kDeviceResourceKindCount> counts{};
  RetireList retire_list;
  std::atomic<size_t> retired_buffers{0u};
  std::atomic<size_t> retired_host_mappings{0u};
  std::atomic<size_t> retired_host_buffers{0u};
  std::atomic<size_t> unconfirmed_host_buffers{0u};
  mutable std::mutex close_mu;

  DeviceExecState exec() const noexcept {
    return static_cast<DeviceExecState>(exec_state.load(std::memory_order_acquire));
  }
  DeviceLifeState life() const noexcept {
    return static_cast<DeviceLifeState>(life_state.load(std::memory_order_acquire));
  }
  bool is_open() const noexcept { return life() == DeviceLifeState::Open; }
  bool is_faulted() const noexcept { return exec() == DeviceExecState::Faulted; }
  bool is_healthy() const noexcept { return is_open() && !is_faulted(); }
  bool is_closed() const noexcept { return life() == DeviceLifeState::Closed; }
  bool is_close_unconfirmed() const noexcept {
    return life() == DeviceLifeState::ClosedUnconfirmed;
  }
  bool is_alive_for_teardown() const noexcept {
    const auto l = life();
    return l == DeviceLifeState::Open || l == DeviceLifeState::Closing;
  }
  void mark_faulted() noexcept {
    exec_state.store(static_cast<uint8_t>(DeviceExecState::Faulted),
                     std::memory_order_release);
  }

  explicit DeviceLifetimeState(uint64_t uid) noexcept : device_uid(uid) {
    for (auto& c : counts) c.store(0u, std::memory_order_relaxed);
  }

  void acquire_external(DeviceResourceKind kind, const char* what) {
    auto& c = counts[static_cast<size_t>(kind)];
    c.fetch_add(1u, std::memory_order_seq_cst);
    if (life_state.load(std::memory_order_seq_cst) !=
        static_cast<uint8_t>(DeviceLifeState::Open)) {
      c.fetch_sub(1u, std::memory_order_seq_cst);
      throw std::logic_error(std::string(what) + ": Device is closed");
    }
  }

  void release_external(DeviceResourceKind kind) noexcept {
    auto& c = counts[static_cast<size_t>(kind)];
    const size_t prev = c.fetch_sub(1u, std::memory_order_seq_cst);
    if (prev == 0u) {
      std::fprintf(stderr,
                   "[GaudiRT FATAL] DeviceLifetimeState(uid=%llu) counter underflow (kind=%u)\n",
                   static_cast<unsigned long long>(device_uid),
                   static_cast<unsigned>(kind));
      std::abort();
    }
  }

  size_t count(DeviceResourceKind kind) const noexcept {
    return counts[static_cast<size_t>(kind)].load(std::memory_order_seq_cst);
  }

  std::array<size_t, kDeviceResourceKindCount> snapshot_counts() const noexcept {
    std::array<size_t, kDeviceResourceKindCount> out{};
    for (size_t i = 0u; i < kDeviceResourceKindCount; ++i) {
      out[i] = counts[i].load(std::memory_order_seq_cst);
    }
    return out;
  }

  static size_t sum_counts(const std::array<size_t, kDeviceResourceKindCount>& c) noexcept {
    size_t total = 0u;
    for (size_t v : c) total += v;
    return total;
  }

  static std::string format_counts(const std::array<size_t, kDeviceResourceKindCount>& c) {
    return "buffers=" + std::to_string(c[0]) +
           ", host_buffers=" + std::to_string(c[1]) +
           ", host_mappings=" + std::to_string(c[2]) +
           ", streams=" + std::to_string(c[3]) +
           ", kernels=" + std::to_string(c[4]) +
           ", graphs=" + std::to_string(c[5]) +
           ", comms=" + std::to_string(c[6]) +
           ", profilers=" + std::to_string(c[7]) +
           ", active_ops=" + std::to_string(c[8]);
  }
};

}  // namespace gaudirt

namespace gaudirt {

// Cycle-free Event completion & Stream destructor-drain coordination state (F4).
// State transitions: Live -> Draining -> Completed | Failed (monotonic).
// Stream::~Stream() / move-assignment ALWAYS calls `begin_drain()` BEFORE dropping its
// shared_ptr<Stream::Impl>, so weak_ptr::lock() in Event::is_complete()/sync() can never
// observe null while phase is still Live (closes the destructor-window false-complete race).
// Holds zero pointers back to Stream, Device, or SCAL handles.
enum class StreamLifecyclePhase : uint8_t {
  Live = 0,
  Draining = 1,
  Completed = 2,
  Failed = 3,
};

struct EventCompletionState {
  std::atomic<uint64_t> completed_target{0};
  std::atomic<uint8_t> phase{static_cast<uint8_t>(StreamLifecyclePhase::Live)};
  mutable std::mutex mu;
  mutable std::condition_variable cv;

  void advance_completed(uint64_t target) noexcept {
    uint64_t cur = completed_target.load(std::memory_order_acquire);
    while (target > cur) {
      if (completed_target.compare_exchange_weak(
              cur, target, std::memory_order_acq_rel, std::memory_order_acquire)) {
        break;
      }
    }
  }

  void begin_drain() noexcept {
    std::lock_guard<std::mutex> lk(mu);
    const auto p = static_cast<StreamLifecyclePhase>(phase.load(std::memory_order_relaxed));
    if (p == StreamLifecyclePhase::Live) {
      phase.store(static_cast<uint8_t>(StreamLifecyclePhase::Draining),
                  std::memory_order_release);
    }
  }

  void mark_completed_and_close(uint64_t final_target) noexcept {
    advance_completed(final_target);
    {
      std::lock_guard<std::mutex> lk(mu);
      const auto p = static_cast<StreamLifecyclePhase>(phase.load(std::memory_order_relaxed));
      if (p != StreamLifecyclePhase::Failed) {
        phase.store(static_cast<uint8_t>(StreamLifecyclePhase::Completed),
                    std::memory_order_release);
      }
    }
    cv.notify_all();
  }

  void mark_failed() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu);
      phase.store(static_cast<uint8_t>(StreamLifecyclePhase::Failed),
                  std::memory_order_release);
    }
    cv.notify_all();
  }

  StreamLifecyclePhase current_phase() const noexcept {
    return static_cast<StreamLifecyclePhase>(phase.load(std::memory_order_acquire));
  }

  StreamLifecyclePhase wait_terminal(uint64_t timeout_us) const {
    std::unique_lock<std::mutex> lk(mu);
    auto is_terminal = [&]() noexcept {
      const auto p = static_cast<StreamLifecyclePhase>(phase.load(std::memory_order_acquire));
      return p == StreamLifecyclePhase::Completed || p == StreamLifecyclePhase::Failed;
    };
    if (is_terminal() || timeout_us == 0u) {
      return static_cast<StreamLifecyclePhase>(phase.load(std::memory_order_acquire));
    }
    const uint64_t capped_us =
        std::min<uint64_t>(timeout_us, 3'600'000'000ULL);
    (void)cv.wait_for(lk, std::chrono::microseconds(capped_us), is_terminal);
    return static_cast<StreamLifecyclePhase>(phase.load(std::memory_order_acquire));
  }
};

}  // namespace gaudirt

namespace gaudirt::detail {

using gaudirt::EventCompletionState;
using gaudirt::StreamLifecyclePhase;

// Torn-free, bounded-retry read of a 4-limb 60-bit Gaudi2 Long SO register (15 bits/limb).
// Verifies upper limbs h3, h2, h1 before and after reading l0 (catching multi-limb carries),
// rejects the raw 0xFFFFFFFF PCIe error sentinel, and bounds retry count (L0-17).
template <typename ReadLimbFn>
inline uint64_t read_60bit_long_so_checked(ReadLimbFn&& read_limb,
                                           uint32_t max_retries = 1024u) {
  auto read_checked = [&](uint32_t k) -> uint32_t {
    const uint32_t raw = static_cast<uint32_t>(read_limb(k));
    if (raw == 0xFFFFFFFFu) {
      throw std::runtime_error(
          "read_60bit_long_so_checked: PCIe error sentinel 0xFFFFFFFF on limb " +
          std::to_string(k));
    }
    return raw & 0x7FFFu;
  };
  for (uint32_t attempt = 0u; attempt < max_retries; ++attempt) {
    const uint32_t h3a = read_checked(3u);
    const uint32_t h2a = read_checked(2u);
    const uint32_t h1a = read_checked(1u);
    const uint32_t l0  = read_checked(0u);
    const uint32_t h1b = read_checked(1u);
    const uint32_t h2b = read_checked(2u);
    const uint32_t h3b = read_checked(3u);
    if (h1a == h1b && h2a == h2b && h3a == h3b) {
      return static_cast<uint64_t>(l0) |
             (static_cast<uint64_t>(h1a) << 15) |
             (static_cast<uint64_t>(h2a) << 30) |
             (static_cast<uint64_t>(h3a) << 45);
    }
  }
  throw std::runtime_error(
      "read_60bit_long_so_checked: Long SO limbs failed to stabilize within retry bound");
}

using gaudirt::DeviceExecState;
using gaudirt::DeviceLifeState;
using gaudirt::DeviceLifetimeState;
using gaudirt::DeviceResourceKind;
using gaudirt::RetireList;
using gaudirt::RetireNode;

// RAII scoped/transferable registration lease against a DeviceLifetimeState.
class DeviceLease {
 public:
  DeviceLease() noexcept = default;
  DeviceLease(std::shared_ptr<DeviceLifetimeState> lt,
              DeviceResourceKind kind,
              const char* what)
      : lt_(std::move(lt)), kind_(kind) {
    if (!lt_) {
      throw std::logic_error(std::string(what) + ": Device is closed");
    }
    lt_->acquire_external(kind_, what);
  }
  DeviceLease(const DeviceLease&) = delete;
  DeviceLease& operator=(const DeviceLease&) = delete;
  DeviceLease(DeviceLease&& other) noexcept
      : lt_(std::move(other.lt_)), kind_(other.kind_) {}
  DeviceLease& operator=(DeviceLease&& other) noexcept {
    if (this != &other) {
      reset();
      lt_ = std::move(other.lt_);
      kind_ = other.kind_;
    }
    return *this;
  }
  ~DeviceLease() noexcept { reset(); }

  void reset() noexcept {
    if (lt_) {
      lt_->release_external(kind_);
      lt_.reset();
    }
  }

  std::shared_ptr<DeviceLifetimeState> release() noexcept { return std::move(lt_); }
  const std::shared_ptr<DeviceLifetimeState>& state() const noexcept { return lt_; }
  explicit operator bool() const noexcept { return lt_ != nullptr; }

 private:
  std::shared_ptr<DeviceLifetimeState> lt_;
  DeviceResourceKind kind_ = DeviceResourceKind::ActiveOp;
};

// Fallible close coordinator: if any external child resource or active synchronous
// operation remains live, restores `Open` (Device remains open & valid) and throws.
// `teardown()` returns `true` iff driver teardown confirmed hardware stopped.
// Repeated calls after `Closed` are idempotent; repeated calls after `ClosedUnconfirmed`
// keep throwing without re-running teardown or double-closing the fd.
template <typename TeardownFn>
inline void finalize_device_close(DeviceLifetimeState& st, TeardownFn&& teardown) {
  std::lock_guard<std::mutex> lk(st.close_mu);
  const auto cur = st.life();
  if (cur == DeviceLifeState::Closed) {
    return;
  }
  if (cur == DeviceLifeState::ClosedUnconfirmed) {
    throw std::runtime_error(
        "Device::close(uid=" + std::to_string(st.device_uid) +
        "): previous close could not confirm hardware stopped; retired host memory "
        "remains retained");
  }
  st.life_state.store(static_cast<uint8_t>(DeviceLifeState::Closing),
                      std::memory_order_seq_cst);
  const auto rem = st.snapshot_counts();
  const size_t total = DeviceLifetimeState::sum_counts(rem);
  if (total > 0u) {
    st.life_state.store(static_cast<uint8_t>(DeviceLifeState::Open),
                        std::memory_order_seq_cst);
    throw std::runtime_error(
        "Device::close(uid=" + std::to_string(st.device_uid) + "): cannot close while " +
        std::to_string(total) + " external resource(s) remain active (" +
        DeviceLifetimeState::format_counts(rem) + "); Device remains open");
  }
  bool hw_stopped = false;
  try {
    hw_stopped = static_cast<bool>(teardown());
  } catch (...) {
    st.life_state.store(static_cast<uint8_t>(DeviceLifeState::ClosedUnconfirmed),
                        std::memory_order_release);
    (void)st.retire_list.drain(/*hw_stopped=*/false);
    throw;
  }
  st.life_state.store(
      static_cast<uint8_t>(hw_stopped ? DeviceLifeState::Closed
                                      : DeviceLifeState::ClosedUnconfirmed),
      std::memory_order_release);
  (void)st.retire_list.drain(hw_stopped);
  if (!hw_stopped) {
    throw std::runtime_error(
        "Device::close(uid=" + std::to_string(st.device_uid) +
        "): driver close did not confirm hardware stopped; retired host memory "
        "remains retained");
  }
}

// Noexcept destructor coordinator: returns true iff `Device::Impl` may be destroyed
// (teardown executed or already ran); returns false iff external resources leaked (in
// which case `life_state` becomes `ClosedUnconfirmed` and teardown is skipped to prevent
// dangling-handle UAF).
template <typename TeardownFn>
inline bool finalize_device_destroy(DeviceLifetimeState& st, TeardownFn&& teardown) noexcept {
  std::lock_guard<std::mutex> lk(st.close_mu);
  const auto cur = st.life();
  if (cur == DeviceLifeState::Closed || cur == DeviceLifeState::ClosedUnconfirmed) {
    return true;
  }
  st.life_state.store(static_cast<uint8_t>(DeviceLifeState::Closing),
                      std::memory_order_seq_cst);
  const auto rem = st.snapshot_counts();
  const size_t total = DeviceLifetimeState::sum_counts(rem);
  if (total > 0u) {
    std::fprintf(
        stderr,
        "[GaudiRT FATAL] ~Device(uid=%llu) destroyed with %zu active external resource(s) "
        "(buffers=%zu, host_buffers=%zu, host_mappings=%zu, streams=%zu, kernels=%zu, "
        "graphs=%zu, comms=%zu, profilers=%zu, active_ops=%zu); "
        "skipping destructive teardown to prevent use-after-free. "
        "Destroy or Device::retire() all child handles, or call Device::close() first.\n",
        static_cast<unsigned long long>(st.device_uid),
        total, rem[0], rem[1], rem[2], rem[3], rem[4], rem[5], rem[6], rem[7], rem[8]);
    st.life_state.store(static_cast<uint8_t>(DeviceLifeState::ClosedUnconfirmed),
                        std::memory_order_release);
    return false;
  }
  const bool hw_stopped = static_cast<bool>(teardown());
  st.life_state.store(
      static_cast<uint8_t>(hw_stopped ? DeviceLifeState::Closed
                                      : DeviceLifeState::ClosedUnconfirmed),
      std::memory_order_release);
  (void)st.retire_list.drain(hw_stopped);
  if (!hw_stopped) {
    std::fprintf(
        stderr,
        "[GaudiRT WARN] ~Device(uid=%llu): driver close did not confirm hardware stopped; "
        "retired host memory remains retained to prevent DMA use-after-free\n",
        static_cast<unsigned long long>(st.device_uid));
  }
  return true;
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
  uint64_t acquire(int slot, const char* name) {
    if (slot < 0 || static_cast<size_t>(slot) >= N) {
      throw std::invalid_argument("Invalid physical stream slot");
    }
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(slot);
    const QueueSlotState st = slots_[idx];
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
    const uint64_t tok = next_token_++;
    if (next_token_ == 0u) next_token_ = 1u;
    slots_[idx] = QueueSlotState::Owned;
    owners_[idx] = tok;
    return tok;
  }

  // Atomically acquires the lowest-index Free slot in [first_slot, last_slot_inclusive].
  int acquire_first_free(int first_slot, int last_slot_inclusive, const char* family_name,
                         uint64_t* out_token = nullptr) {
    if (first_slot < 0 || last_slot_inclusive < first_slot ||
        static_cast<size_t>(last_slot_inclusive) >= N) {
      throw std::invalid_argument("Invalid physical stream slot range");
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (int s = first_slot; s <= last_slot_inclusive; ++s) {
      const size_t idx = static_cast<size_t>(s);
      if (slots_[idx] == QueueSlotState::Free) {
        const uint64_t tok = next_token_++;
        if (next_token_ == 0u) next_token_ = 1u;
        slots_[idx] = QueueSlotState::Owned;
        owners_[idx] = tok;
        if (out_token) *out_token = tok;
        return s;
      }
    }
    throw std::runtime_error(
        std::string("All physical Gaudi2 queues in family '") + family_name +
        "' are currently owned or faulted");
  }

  // Releases an Owned slot back to Free. When `token != 0`, releases ONLY if `token`
  // matches the active acquisition token (preventing a stale/double release from
  // stealing a slot concurrently re-acquired by another thread).
  bool release_clean(int slot, uint64_t token = 0u) noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(slot);
    if (slots_[idx] != QueueSlotState::Owned) return false;
    if (token != 0u && owners_[idx] != token) return false;
    slots_[idx] = QueueSlotState::Free;
    owners_[idx] = 0u;
    return true;
  }

  void mark_faulted(int slot) noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(slot);
    slots_[idx] = QueueSlotState::Faulted;
    owners_[idx] = 0u;
  }

  QueueSlotState state(int slot) const noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return QueueSlotState::Faulted;
    std::lock_guard<std::mutex> lk(mu_);
    return slots_[static_cast<size_t>(slot)];
  }

  uint64_t owner_token(int slot) const noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= N) return 0u;
    std::lock_guard<std::mutex> lk(mu_);
    return owners_[static_cast<size_t>(slot)];
  }

 private:
  mutable std::mutex mu_;
  uint64_t next_token_ = 1u;
  std::array<QueueSlotState, N> slots_{};
  std::array<uint64_t, N> owners_{};
};

// Pure-host arbitration state machine for a single shared Static-CQ physical execution
// resource (cmpt_stream_index=3, FENCE3) across multiple Compute streams (compute0/1).
// Caller holds the owning StaticCqResource mutex strictly while encoding/publishing
// CCB commands (never across blocking hardware waits).
template <typename LongSoRefT>
class StaticCqArbiter {
 public:
  bool begin_epoch(int owner_slot, LongSoRefT& wait_lso_out) const {
    if (faulted_) {
      throw std::runtime_error(
          "Static-CQ physical resource is faulted after an unsuccessful drain "
          "on its previous owner stream");
    }
    if (last_owner_slot_ >= 0 && last_owner_slot_ != owner_slot &&
        last_completion_lso_.valid()) {
      wait_lso_out = last_completion_lso_;
      return true;
    }
    wait_lso_out = LongSoRefT{};
    return false;
  }

  void publish_epoch(int owner_slot, const LongSoRefT& done_lso,
                     bool configured_pipe_mons) noexcept {
    last_owner_slot_ = owner_slot;
    last_completion_lso_ = done_lso;
    if (configured_pipe_mons) {
      pipe_mons_configured_ = true;
    }
  }

  void note_stream_completed(int owner_slot, uint64_t completed_target) noexcept {
    if (last_owner_slot_ == owner_slot &&
        (!last_completion_lso_.valid() || completed_target >= last_completion_lso_.target)) {
      last_owner_slot_ = -1;
      last_completion_lso_ = LongSoRefT{};
    }
  }

  void mark_faulted() noexcept { faulted_ = true; }

  void mark_faulted_if_owner(int owner_slot) noexcept {
    if (owner_slot >= 0 && last_owner_slot_ == owner_slot) {
      faulted_ = true;
    }
  }

  // Fail-stop: if the owning stream is not already faulted, faults it.
  bool pipe_mons_configured() const noexcept { return pipe_mons_configured_; }
  bool is_faulted() const noexcept { return faulted_; }
  int last_owner_slot() const noexcept { return last_owner_slot_; }
  void reset() noexcept {
    last_owner_slot_ = -1;
    last_completion_lso_ = LongSoRefT{};
    pipe_mons_configured_ = false;
    faulted_ = false;
  }

 private:
  int last_owner_slot_ = -1;
  LongSoRefT last_completion_lso_{};
  bool pipe_mons_configured_ = false;
  bool faulted_ = false;
};

// Unified CCB capacity and PDMA batch-chunking constants & pure-host helpers (F3).
inline constexpr uint32_t kCcbSafetyMarginBytes = 8192u;
inline constexpr size_t kPdmaMaxDescsPerPacket = 7u;

inline void validate_ccb_request_size(size_t need_bytes, uint32_t ccb_size, const char* what) {
  if (!is_power_of_two_u64(ccb_size)) {
    throw std::logic_error(std::string(what) + ": CCB size must be a power of two");
  }
  const size_t usable = (ccb_size > kCcbSafetyMarginBytes)
                            ? static_cast<size_t>(ccb_size - kCcbSafetyMarginBytes)
                            : 0u;
  if (need_bytes >= usable) {
    throw std::runtime_error(
        std::string(what) + ": requested CCB reservation (" + std::to_string(need_bytes) +
        " B) exceeds usable CCB capacity (" + std::to_string(usable) +
        " B of " + std::to_string(ccb_size) + " B)");
  }
}

// Maximum PDMA descriptors packed into one `submit_pdma_batch` command sequence so the
// encoded packets (each 156 B, aligned inside `cmd_align` chunks) strictly fit within
// `ccb_size - kCcbSafetyMarginBytes - 1024`.
inline size_t compute_pdma_batch_max_descs(uint32_t ccb_size, uint32_t cmd_align,
                                           size_t max_packet_bytes = 156u) {
  if (!is_power_of_two_u64(ccb_size) || !is_power_of_two_u64(cmd_align) ||
      max_packet_bytes > cmd_align) {
    throw std::invalid_argument("compute_pdma_batch_max_descs: invalid CCB/alignment geometry");
  }
  constexpr uint32_t kOverhead = 1024u;
  if (ccb_size <= kCcbSafetyMarginBytes + kOverhead) {
    throw std::invalid_argument("compute_pdma_batch_max_descs: CCB too small");
  }
  const uint32_t budget = ccb_size - kCcbSafetyMarginBytes - kOverhead;
  const size_t packets_per_chunk = std::max<size_t>(1u, cmd_align / max_packet_bytes);
  const size_t chunks = budget / cmd_align;
  if (chunks == 0u) {
    throw std::invalid_argument("compute_pdma_batch_max_descs: CCB budget < cmd_align");
  }
  return chunks * packets_per_chunk * kPdmaMaxDescsPerPacket;
}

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

// Per-physical-queue irreversible commit-point guard (F7 / P0-1).
// Rewinds unsubmitted `pi` and `expected_target` on scope exit ONLY when:
//   1. `commit()` was not called, AND
//   2. `stream_faulted` is false (no indeterminate doorbell failure), AND
//   3. `submit_epoch` has not advanced (no doorbell succeeded on this queue), AND
//   4. `submitted_expected_target <= saved_expected` (no CG counter was raised past saved).
// Once a doorbell succeeds or becomes indeterminate, software state is never rewound
// even if a subsequent sibling-queue flush or profiler callback throws.
struct QueueTxGuard {
  uint32_t& pi;
  uint64_t& expected_target;
  const uint64_t& submitted_expected_target;
  const uint64_t& submit_epoch;
  const bool& stream_faulted;
  uint32_t saved_pi;
  uint64_t saved_expected;
  uint64_t saved_submit_epoch;
  void (*on_rollback_fn)(void*) noexcept = nullptr;
  void* on_rollback_ctx = nullptr;
  // Notifies the caller on commit (or when unwinding after hardware visibility) whether
  // `expected_target` strictly advanced past `saved_expected`.
  void (*on_commit_fn)(void*, bool target_advanced) noexcept = nullptr;
  void* on_commit_ctx = nullptr;
  bool armed = true;

  QueueTxGuard(uint32_t& pi_ref,
               uint64_t& exp_ref,
               const uint64_t& sub_exp_ref,
               const uint64_t& epoch_ref,
               const bool& faulted_ref,
               void (*rollback_fn)(void*) noexcept = nullptr,
               void* rollback_ctx = nullptr,
               void (*commit_fn)(void*, bool) noexcept = nullptr,
               void* commit_ctx = nullptr) noexcept
      : pi(pi_ref),
        expected_target(exp_ref),
        submitted_expected_target(sub_exp_ref),
        submit_epoch(epoch_ref),
        stream_faulted(faulted_ref),
        saved_pi(pi_ref),
        saved_expected(exp_ref),
        saved_submit_epoch(epoch_ref),
        on_rollback_fn(rollback_fn),
        on_rollback_ctx(rollback_ctx),
        on_commit_fn(commit_fn),
        on_commit_ctx(commit_ctx) {}

  QueueTxGuard(const QueueTxGuard&) = delete;
  QueueTxGuard& operator=(const QueueTxGuard&) = delete;

  bool hardware_visible() const noexcept {
    return stream_faulted ||
           submit_epoch != saved_submit_epoch ||
           submitted_expected_target > saved_expected;
  }

  void commit() noexcept {
    if (!armed) return;
    armed = false;
    if (on_commit_fn) on_commit_fn(on_commit_ctx, expected_target > saved_expected);
  }

  ~QueueTxGuard() noexcept {
    if (!armed) return;
    if (!hardware_visible()) {
      pi = saved_pi;
      expected_target = saved_expected;
      if (on_rollback_fn) on_rollback_fn(on_rollback_ctx);
    } else if (on_commit_fn) {
      on_commit_fn(on_commit_ctx, expected_target > saved_expected);
    }
  }
};

// Device-level fail-stop multi-queue composite flush coordinator.
// Flushes Compute then each registered Comm queue at most once per dirty batch.
// On ANY failure, latches `any_failed = true`, calls `fault_domain()` (which marks the
// Device Faulted and faults Compute plus all registered Comm queues — including queues
// already submitted earlier in the same batch), skips flushing all remaining queues,
// and rethrows. Subsequent `flush()` calls (e.g. during unwind) are guaranteed no-ops.
struct FailStopFlushCoordinator {
  size_t num_comms = 0;
  bool any_failed = false;

  explicit FailStopFlushCoordinator(size_t n = 0) noexcept : num_comms(n) {}

  template <typename FaultDomainFn>
  void abort_domain(FaultDomainFn&& fault_domain) noexcept {
    if (any_failed) return;
    any_failed = true;
    fault_domain();
  }

  template <typename SubmitComputeFn, typename FlushCommFn, typename FaultDomainFn>
  void flush(SubmitComputeFn&& submit_compute,
             FlushCommFn&& flush_comm,
             FaultDomainFn&& fault_domain) {
    if (any_failed) {
      return;
    }
    try {
      submit_compute();
      for (size_t k = 0; k < num_comms; ++k) {
        flush_comm(k);
      }
    } catch (...) {
      any_failed = true;
      fault_domain();
      throw;
    }
  }
};

// Cycle-free, thread-safe eager Comm fork attribution table shared between
// StreamProfiler::Impl and its attached Compute Stream::Impl (F7.2).
// Holds zero pointers back to Stream, Device, StreamProfiler, or SCAL handles, so
// concurrent Comm-stream `Stream::wait(compute_ev)` can safely record a fork even
// while the Compute thread concurrently submits, resets, or destroys StreamProfiler.
struct ProfilerForkState {
  struct Entry {
    int32_t fork_submit_idx = -1;
    uint64_t host_ns = 0;
    uint64_t comm_bytes = 0;
  };

  mutable std::mutex mu;
  std::atomic<bool> active{false};
  std::atomic<int32_t> last_submit_idx{-1};
  std::unordered_map<uint64_t, Entry> pending;

  static uint64_t monotonic_now_ns() noexcept {
    return ::gaudirt::detail::monotonic_now_ns();
  }

  void set_active(bool on) noexcept {
    active.store(on, std::memory_order_release);
  }

  void set_last_submit_idx(int32_t idx) noexcept {
    last_submit_idx.store(idx, std::memory_order_release);
  }

  void record_fork(uint64_t token, uint64_t comm_bytes, uint64_t host_ns,
                   int32_t fork_idx) {
    if (!active.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu);
    if (!active.load(std::memory_order_acquire)) return;
    pending[token] = Entry{fork_idx, host_ns, comm_bytes};
  }

  void record_fork_latest(uint64_t token, uint64_t comm_bytes,
                          uint64_t host_ns = 0ull) {
    if (!active.load(std::memory_order_acquire)) return;
    const uint64_t ts = (host_ns != 0ull) ? host_ns : monotonic_now_ns();
    std::lock_guard<std::mutex> lk(mu);
    if (!active.load(std::memory_order_acquire)) return;
    const int32_t idx = last_submit_idx.load(std::memory_order_acquire);
    pending[token] = Entry{idx, ts, comm_bytes};
  }

  bool has_fork(uint64_t token) const noexcept {
    std::lock_guard<std::mutex> lk(mu);
    return pending.find(token) != pending.end();
  }

  bool take_fork(uint64_t token, Entry& out) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    auto it = pending.find(token);
    if (it == pending.end()) return false;
    out = it->second;
    pending.erase(it);
    return true;
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lk(mu);
    pending.clear();
    last_submit_idx.store(-1, std::memory_order_release);
  }
};

// Explicit 4-state outcome for DMA submissions (distinguishing memory safety from
// partial destination modification).
enum class DmaCommitOutcome : uint8_t {
  NotSubmitted = 0,    // 0 chunks visible to HW; caller keeps memory; dst untouched.
  PartialDrained = 1,  // Earlier chunk(s) submitted & proved drained; caller keeps memory,
                       // but destination bytes for completed chunks were already modified.
  Accepted = 2,        // All chunks submitted (and drained if wait_after_submit); runtime owns pin.
  Indeterminate = 3,   // Hardware may still access source/dest; Device transitions to Faulted
                       // and memory/pins remain retained until confirmed Device close.
};

// Unified 4-state DMA commit coordinator shared by synchronous system DMA uploads and
// C-ABI async DMA paths. All fallible pre-submit setup (ticket/pin allocation,
// consumer-wait preparation) must complete before entering this helper.
template <typename GetEpochFn, typename IsFaultedFn, typename SubmitFn,
          typename TryDrainFn, typename CommitFn, typename QuarantineFn,
          typename ReapFn>
inline DmaCommitOutcome run_dma_commit(
    bool wait_after_submit,
    GetEpochFn&& get_epoch,
    IsFaultedFn&& is_faulted,
    SubmitFn&& submit_fn,
    TryDrainFn&& try_drain_fn,
    CommitFn&& commit_accepted_noexcept,
    QuarantineFn&& quarantine_indeterminate_noexcept,
    ReapFn&& reap_fn,
    std::exception_ptr* out_error = nullptr) noexcept {
  const uint64_t pre_epoch = get_epoch();
  const bool pre_faulted = is_faulted();
  std::exception_ptr err;
  bool submit_ok = false;
  try {
    submit_fn();
    submit_ok = true;
  } catch (...) {
    err = std::current_exception();
  }
  if (submit_ok && wait_after_submit) {
    try {
      try_drain_fn();
    } catch (...) {
      // Never retry drain a second time after a timeout/error (avoids 2x timeout).
      err = std::current_exception();
      if (out_error) *out_error = err;
      quarantine_indeterminate_noexcept();
      return DmaCommitOutcome::Indeterminate;
    }
  }
  if (submit_ok) {
    commit_accepted_noexcept();
    try {
      reap_fn();
    } catch (...) {
    }
    return DmaCommitOutcome::Accepted;
  }
  if (out_error) *out_error = err;
  bool still_in_flight = (!pre_faulted && is_faulted());
  if (!still_in_flight && get_epoch() != pre_epoch) {
    // Earlier chunk(s) were accepted before a later chunk failed pre-doorbell; probe
    // drain once. Draining cleanly makes host memory safe, but dst is partially written.
    try {
      try_drain_fn();
      return DmaCommitOutcome::PartialDrained;
    } catch (...) {
      still_in_flight = true;
    }
  }
  if (still_in_flight) {
    quarantine_indeterminate_noexcept();
    return DmaCommitOutcome::Indeterminate;
  }
  return DmaCommitOutcome::NotSubmitted;
}

// Pure-host C-ABI external-pin commit helper (P0-C):
// Enforces the exact biconditional `returns normally <=> ownership committed to pin`.
// Any throw during `enqueue_fn` leaves `pin` unarmed, runs `rollback_fn`, and rethrows
// the original exception so callers retain ownership and receive the exact error code;
// any throw during post-commit `reap_fn` is swallowed so a committed call never fails.
template <typename PinT, typename EnqueueFn, typename RollbackFn, typename CommitFn,
          typename ReapFn>
inline void run_external_pin_commit(PinT& pin,
                                    EnqueueFn&& enqueue_fn,
                                    RollbackFn&& rollback_fn,
                                    CommitFn&& commit_noexcept_fn,
                                    ReapFn&& reap_fn) {
  try {
    enqueue_fn();
  } catch (...) {
    rollback_fn();
    throw;
  }
  commit_noexcept_fn(pin);
  try {
    reap_fn();
  } catch (...) {
  }
}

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

inline size_t edma_op_src_span(const EdmaOpPlan& op) noexcept {
  if (!op.is_2d || op.rows <= 1u) return op.row_bytes;
  const uint32_t stride = op.src_stride ? op.src_stride : op.row_bytes;
  return static_cast<size_t>(static_cast<uint64_t>(op.rows - 1u) * stride + op.row_bytes);
}

inline size_t edma_op_dst_span(const EdmaOpPlan& op) noexcept {
  if (!op.is_2d || op.rows <= 1u) return op.row_bytes;
  const uint32_t stride = op.dst_stride ? op.dst_stride : op.row_bytes;
  return static_cast<size_t>(static_cast<uint64_t>(op.rows - 1u) * stride + op.row_bytes);
}

inline uint32_t checked_edma_u32(uint64_t val, const char* what) {
  if (val > UINT32_MAX) {
    throw std::invalid_argument(
        std::string("Gaudi2 EDMA descriptor 32-bit overflow in ") + what +
        " (value=" + std::to_string(val) + ")");
  }
  return static_cast<uint32_t>(val);
}

template <typename Fn>
inline void for_each_edma_linear_chunk(AddrRef dst, AddrRef src, size_t bytes, Fn&& fn) {
  if (bytes == 0) {
    throw std::invalid_argument("edma_copy bytes must be > 0");
  }
  if ((!dst.is_patched() && dst.addr == 0) || (!src.is_patched() && src.addr == 0)) {
    throw std::invalid_argument("edma_copy fixed addresses must be non-zero");
  }
  if ((!dst.is_patched() && bytes > std::numeric_limits<uint64_t>::max() - dst.addr) ||
      (!src.is_patched() && bytes > std::numeric_limits<uint64_t>::max() - src.addr)) {
    throw std::invalid_argument("edma_copy fixed address range overflows 64-bit address space");
  }
  if (!dst.is_patched()) {
    require_edma_non_host_pmmu(dst.addr, dst.addr + (bytes - 1u), "edma_copy dst");
  } else if (dst.addr != 0) {
    const uint64_t hi = (bytes - 1u <= std::numeric_limits<uint64_t>::max() - dst.addr)
                            ? (dst.addr + (bytes - 1u))
                            : std::numeric_limits<uint64_t>::max();
    require_edma_non_host_pmmu(dst.addr, hi, "edma_copy dst PatchSlot initial addr");
  }
  if (!src.is_patched()) {
    require_edma_non_host_pmmu(src.addr, src.addr + (bytes - 1u), "edma_copy src");
  } else if (src.addr != 0) {
    const uint64_t hi = (bytes - 1u <= std::numeric_limits<uint64_t>::max() - src.addr)
                            ? (src.addr + (bytes - 1u))
                            : std::numeric_limits<uint64_t>::max();
    require_edma_non_host_pmmu(src.addr, hi, "edma_copy src PatchSlot initial addr");
  }
  size_t off = 0u;
  for (;;) {
    if (off > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::invalid_argument("edma_copy byte offset exceeds int64_t range");
    }
    const size_t rem = bytes - off;
    const uint32_t len = static_cast<uint32_t>(std::min(kEdmaMaxLinearChunk, rem));
    fn(dst + static_cast<int64_t>(off), src + static_cast<int64_t>(off), len);
    if (rem <= kEdmaMaxLinearChunk) break;
    off += kEdmaMaxLinearChunk;
  }
}

inline size_t count_edma_linear_ops(AddrRef dst, AddrRef src, size_t bytes) {
  size_t count = 0u;
  for_each_edma_linear_chunk(dst, src, bytes,
                             [&](const AddrRef&, const AddrRef&, uint32_t) { ++count; });
  return count;
}

inline std::vector<EdmaOpPlan> plan_edma_linear_ops(AddrRef dst, AddrRef src,
                                                    size_t bytes) {
  std::vector<EdmaOpPlan> ops;
  for_each_edma_linear_chunk(dst, src, bytes,
                             [&](const AddrRef& d, const AddrRef& s, uint32_t len) {
                               EdmaOpPlan rec{};
                               rec.dst = d;
                               rec.src = s;
                               rec.row_bytes = len;
                               rec.rows = 1u;
                               rec.is_2d = false;
                               ops.push_back(rec);
                             });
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
  if ((!src.is_patched() && src_span64 > std::numeric_limits<uint64_t>::max() - src.addr) ||
      (!dst.is_patched() && dst_span64 > std::numeric_limits<uint64_t>::max() - dst.addr)) {
    throw std::invalid_argument("edma_copy_2d fixed address range overflows 64-bit address space");
  }
  if (!src.is_patched()) {
    require_edma_non_host_pmmu(src.addr, src.addr + (src_span64 - 1u), "edma_copy_2d src");
  } else if (src.addr != 0) {
    const uint64_t hi = (src_span64 - 1u <= std::numeric_limits<uint64_t>::max() - src.addr)
                            ? (src.addr + (src_span64 - 1u))
                            : std::numeric_limits<uint64_t>::max();
    require_edma_non_host_pmmu(src.addr, hi, "edma_copy_2d src PatchSlot initial addr");
  }
  if (!dst.is_patched()) {
    require_edma_non_host_pmmu(dst.addr, dst.addr + (dst_span64 - 1u), "edma_copy_2d dst");
  } else if (dst.addr != 0) {
    const uint64_t hi = (dst_span64 - 1u <= std::numeric_limits<uint64_t>::max() - dst.addr)
                            ? (dst.addr + (dst_span64 - 1u))
                            : std::numeric_limits<uint64_t>::max();
    require_edma_non_host_pmmu(dst.addr, hi, "edma_copy_2d dst PatchSlot initial addr");
  }
  src_span_out = static_cast<size_t>(src_span64);
  dst_span_out = static_cast<size_t>(dst_span64);

  auto checked_add_u64 = [](const AddrRef& base, uint64_t off) -> AddrRef {
    if (off > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      throw std::invalid_argument("edma_copy_2d byte offset exceeds int64_t range");
    }
    return base + static_cast<int64_t>(off);
  };

  const uint64_t max_stride = std::max<uint64_t>(eff_src_stride, eff_dst_stride);
  std::vector<EdmaOpPlan> ops;

  // If 4 * max_stride exceeds uint32_t, a 5-engine 2D tensor WD cannot represent
  // box_offset[4] = 4 * rows_per_eng * max_stride in 32 bits. Lower row-by-row to
  // 1D linear copies using full 64-bit base offsets so valid large-stride copies work.
  if (4ull * max_stride > UINT32_MAX) {
    for (uint32_t r = 0; r < rows; ++r) {
      const uint64_t s_off = static_cast<uint64_t>(r) * eff_src_stride;
      const uint64_t d_off = static_cast<uint64_t>(r) * eff_dst_stride;
      auto row_ops = plan_edma_linear_ops(checked_add_u64(dst, d_off),
                                          checked_add_u64(src, s_off),
                                          row_bytes);
      ops.insert(ops.end(), row_ops.begin(), row_ops.end());
    }
    return ops;
  }

  // Largest chunk such that 4 * ceil(r_cnt / 5) * max_stride <= UINT32_MAX.
  const uint64_t max_rows_per_eng = UINT32_MAX / (4ull * max_stride);
  const uint32_t max_rows_per_op = static_cast<uint32_t>(
      std::min<uint64_t>(UINT32_MAX, max_rows_per_eng * kEdmaComputeEngines));

  for (uint64_t r0 = 0; r0 < rows;) {
    const uint32_t r_cnt = static_cast<uint32_t>(
        std::min<uint64_t>(max_rows_per_op, static_cast<uint64_t>(rows) - r0));
    const uint64_t s_off = r0 * eff_src_stride;
    const uint64_t d_off = r0 * eff_dst_stride;
    r0 += r_cnt;
    if (r_cnt == 1u) {
      auto row_ops = plan_edma_linear_ops(checked_add_u64(dst, d_off),
                                          checked_add_u64(src, s_off),
                                          row_bytes);
      ops.insert(ops.end(), row_ops.begin(), row_ops.end());
      continue;
    }
    EdmaOpPlan rec{};
    rec.dst = checked_add_u64(dst, d_off);
    rec.src = checked_add_u64(src, s_off);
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

// Pure-host linear EDMA dynamic work-descriptor geometry & empty-op completion contract.
// For `actual_bytes > 0`, mirrors `compute_edma_box_offsets` across all 5 EDMA compute engines.
// For `actual_bytes == 0`, sets `grid_size0 = 0`, `box_size0 = 1`, `box_offset = {0,1,2,3,4}`
// so every engine satisfies `box_offset[e] >= grid_size0` (zero bytes transferred) while
// preserving `EDMA_OP_MEMCPY_LINEAR`, `sig_inc_value = 1`, and Virtual SOB dependencies.
struct EdmaBytesPatchTarget {
  uint32_t patch_id = 0;
  uint32_t max_bytes = 0;
  size_t wd_byte_offset = 0;  // byte offset of `edma_wd_ctxt_t` inside `dynamic_wds`
};

struct EdmaLinearWdDims {
  uint32_t grid_size0 = 0;
  uint32_t box_size0 = 1;
  std::array<uint32_t, kEdmaComputeEngines> box_offset{0u, 1u, 2u, 3u, 4u};
};

inline EdmaLinearWdDims compute_edma_linear_wd_dims(uint32_t actual_bytes) {
  EdmaLinearWdDims d{};
  if (actual_bytes == 0u) {
    d.grid_size0 = 0u;
    d.box_size0 = 1u;
    for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
      d.box_offset[e] = e;
    }
    return d;
  }
  EdmaOpPlan tmp{};
  tmp.row_bytes = actual_bytes;
  tmp.rows = 1u;
  tmp.is_2d = false;
  std::array<uint32_t, kEdmaComputeEngines> dst_off{};
  d.grid_size0 = actual_bytes;
  compute_edma_box_offsets(tmp, d.box_size0, d.box_offset, dst_off);
  return d;
}

inline void validate_edma_bytes_update(size_t actual_bytes,
                                       uint32_t max_bytes,
                                       uint32_t patch_id) {
  if (actual_bytes > static_cast<size_t>(max_bytes)) {
    throw std::invalid_argument(
        "GraphExec::set_edma_bytes(): actual_bytes (" + std::to_string(actual_bytes) +
        ") exceeds captured max_bytes (" + std::to_string(max_bytes) +
        ") for PatchSlot " + std::to_string(patch_id));
  }
}

}  // namespace gaudirt::detail
