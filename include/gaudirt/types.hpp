// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace gaudirt {

enum class DType : uint8_t {
  INT8 = 0,
  INT16 = 1,
  INT32 = 2,
  UINT8 = 3,
  UINT16 = 4,
  UINT32 = 5,
  BF16 = 6,
  FP32 = 7,
  FP16 = 8,
  FP8_143 = 10,  // Gaudi2 IEEE E4M3 (default bias 7)
  FP8_152 = 11,  // Gaudi2 IEEE E5M2 (bias 15)
};

inline constexpr size_t dtype_size_or_zero(DType dt) noexcept {
  switch (dt) {
    case DType::INT8:
    case DType::UINT8:
    case DType::FP8_143:
    case DType::FP8_152:
      return 1u;
    case DType::INT16:
    case DType::UINT16:
    case DType::BF16:
    case DType::FP16:
      return 2u;
    case DType::INT32:
    case DType::UINT32:
    case DType::FP32:
      return 4u;
  }
  return 0u;
}

inline size_t dtype_size(DType dt) {
  const size_t sz = dtype_size_or_zero(dt);
  if (sz == 0u) throw std::invalid_argument("Unknown DType");
  return sz;
}

enum class Access : uint8_t {
  Read = 0,
  Write = 1,
  ReadWrite = 2,
};

enum class StreamKind : uint8_t {
  Compute = 0,
  DmaH2D = 1,
  DmaD2H = 2,
  Comm = 3,  // Logical communication stream owned by Comm (obtain via Comm::stream())
};

// Handle identifying a hot-patchable parameter slot bound to a specific Graph/GraphExec.
struct PatchSlot {
  uint64_t graph_id = 0;
  uint32_t id = 0;
  constexpr bool valid() const { return graph_id != 0 && id != 0; }
};

// Device address reference: either a fixed HBM/SRAM address or a PatchSlot + byte offset.
struct AddrRef {
  uint64_t addr = 0;         // Concrete device address (initial value if patched)
  uint64_t graph_id = 0;     // Owning Graph id when patched (0 if fixed)
  uint32_t patch_id = 0;     // 0 = fixed; >0 = bound to PatchSlot
  int64_t patch_offset = 0;  // Byte offset relative to patched base

  constexpr AddrRef() = default;
  constexpr AddrRef(uint64_t fixed_addr) : addr(fixed_addr) {}
  constexpr AddrRef(uint64_t initial_addr, uint64_t gid, uint32_t pid,
                    int64_t off)
      : addr(initial_addr), graph_id(gid), patch_id(pid), patch_offset(off) {}

  constexpr AddrRef operator+(int64_t byte_off) const {
    if (!is_patched()) {
      if (byte_off >= 0) {
        const uint64_t pos = static_cast<uint64_t>(byte_off);
        if (addr > std::numeric_limits<uint64_t>::max() - pos) {
          throw std::invalid_argument("AddrRef fixed address overflows 64-bit address space");
        }
        return AddrRef(addr + pos, 0, 0, 0);
      }
      const uint64_t mag = 0ull - static_cast<uint64_t>(byte_off);
      if (mag > addr) {
        throw std::invalid_argument("AddrRef fixed address underflows 0");
      }
      return AddrRef(addr - mag, 0, 0, 0);
    }
    if (byte_off > 0 && patch_offset > std::numeric_limits<int64_t>::max() - byte_off) {
      throw std::invalid_argument("AddrRef PatchSlot offset overflows int64_t");
    }
    if (byte_off < 0 && patch_offset < std::numeric_limits<int64_t>::min() - byte_off) {
      throw std::invalid_argument("AddrRef PatchSlot offset underflows int64_t");
    }
    // For patched AddrRefs, `addr` is an unsigned-wrapping preview field; runtime
    // resolution always computes `patch_base + patch_offset` via apply_signed_offset().
    return AddrRef(addr + static_cast<uint64_t>(byte_off),
                   graph_id, patch_id, patch_offset + byte_off);
  }

  constexpr bool is_patched() const { return patch_id != 0; }
  constexpr PatchSlot slot() const { return PatchSlot{graph_id, patch_id}; }
};

// TPC scalar register argument: either a fixed 32-bit constant or a PatchSlot.
struct SrfArg {
  uint32_t value = 0;
  uint64_t graph_id = 0;
  uint32_t patch_id = 0;

  constexpr SrfArg() = default;
  constexpr SrfArg(uint32_t fixed_val) : value(fixed_val) {}
  constexpr SrfArg(uint32_t initial_val, uint64_t gid, uint32_t pid)
      : value(initial_val), graph_id(gid), patch_id(pid) {}

  static SrfArg f32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return SrfArg(bits);
  }

  constexpr bool is_patched() const { return patch_id != 0; }
  constexpr PatchSlot slot() const { return PatchSlot{graph_id, patch_id}; }
};

// Dynamic EDMA linear byte count argument (fixed or hot-patchable EdmaBytes PatchSlot).
// Preserves exact GraphExec topology and Virtual SOB completion signaling for all
// actual_bytes in [0, max_bytes] (including actual_bytes == 0).
struct EdmaBytesArg {
  size_t max_bytes = 0;       // Capture-time maximum byte capacity (<= 1 GiB)
  uint64_t graph_id = 0;      // Owning Graph id when patched (0 if fixed)
  uint32_t patch_id = 0;      // 0 = fixed; >0 = bound to EdmaBytes PatchSlot

  constexpr EdmaBytesArg() = default;
  constexpr EdmaBytesArg(size_t fixed_bytes) : max_bytes(fixed_bytes) {}
  constexpr EdmaBytesArg(size_t max_b, uint64_t gid, uint32_t pid)
      : max_bytes(max_b), graph_id(gid), patch_id(pid) {}

  constexpr bool is_patched() const { return patch_id != 0; }
  constexpr PatchSlot slot() const { return PatchSlot{graph_id, patch_id}; }
};

// Dynamic variable-length collective split specification in BYTES (fixed or hot-patchable
// CommSlices PatchSlot). Preserves exact GraphExec topology, Phase 0 RTR consensus, and
// LongSO completion signaling across all valid byte splits in [0, max_*_bytes] (including
// empty edges / all-zero). Typed reduction collectives additionally bind an element-byte
// alignment unit on the slot so set_comm_slices() rejects unaligned byte counts fail-fast.
struct CommSliceArg {
  uint32_t world_size = 0;
  std::array<size_t, 8> max_send_bytes{};
  std::array<size_t, 8> max_recv_bytes{};
  uint64_t graph_id = 0;
  uint32_t patch_id = 0;

  constexpr bool is_patched() const { return patch_id != 0; }
  constexpr PatchSlot slot() const { return PatchSlot{graph_id, patch_id}; }
};

// Gaudi2 QMAN 32-bit hardware predicate reference (loaded via PACKET_LOAD_AND_EXE).
// `line` points to a 128B-aligned (256B recommended for TPC writes) device line of
// int32_t pred[64] where bit 0 of pred[pred_id] controls execution (0 = hardware skip
// in ~0.05 us with zero HBM traffic; 1 = execute).
// pred_id == 0 denotes unconditional execution; valid hardware predicate IDs are [3, 31]
// (IDs 1 and 2 are reserved by Gaudi2 SCAL Engine ARC firmware).
// Optional `comp_pred_id` (in [3, 31], != pred_id) names a complement slot on the same
// line that holds `!line[pred_id]`, enabling zero-ARC-stall inline QMAN fences across
// consumers with different predicates or unconditional post-stages.
// Optional `group_pred_id` (in [3, 31], != pred_id) marks a mutually-exclusive dispatch
// group on the SAME `line`: all ops sharing `(line, group_pred_id)` with distinct
// `pred_id`s are mutually exclusive at runtime (exactly one `pred_id` is 1 iff
// `line[group_pred_id] == 1`). Members of a group have zero inter-member WAW hazards,
// share ONE completion SOB, and act under effective predicate `(line, group_pred_id,
// group_comp_pred_id)`.
struct PredicateRef {
  AddrRef line{};
  uint8_t pred_id = 0;
  uint8_t comp_pred_id = 0;
  uint8_t group_pred_id = 0;
  uint8_t group_comp_pred_id = 0;

  constexpr PredicateRef() = default;
  constexpr PredicateRef(AddrRef pred_line, uint8_t id, uint8_t comp_id = 0u,
                         uint8_t grp_id = 0u, uint8_t grp_comp_id = 0u)
      : line(pred_line),
        pred_id(id),
        comp_pred_id(comp_id),
        group_pred_id(grp_id),
        group_comp_pred_id(grp_comp_id) {}

  constexpr bool active() const noexcept { return pred_id != 0u; }
  constexpr bool has_complement() const noexcept { return pred_id != 0u && comp_pred_id != 0u; }
  constexpr bool is_grouped() const noexcept { return pred_id != 0u && group_pred_id != 0u; }
  constexpr PredicateRef effective() const noexcept {
    return is_grouped() ? PredicateRef(line, group_pred_id, group_comp_pred_id) : *this;
  }
};

// Explicit TPC compute core sub-range [lo, hi) within Gaudi2's 24 compute TPC cores.
// Default {0, 24} targets all 24 compute cores via the Dynamic+Static Virtual SOB path;
// sub-ranges (e.g. {0, 12} and {12, 24}) execute concurrently on disjoint cores via
// Static-CQ ECB dispatch.
struct CoreRange {
  uint8_t lo = 0;
  uint8_t hi = 24;

  constexpr CoreRange() = default;
  constexpr CoreRange(uint8_t begin_core, uint8_t end_core)
      : lo(begin_core), hi(end_core) {}

  constexpr uint8_t count() const noexcept {
    return (hi > lo) ? static_cast<uint8_t>(hi - lo) : 0u;
  }
  constexpr bool valid() const noexcept { return lo < hi && hi <= 24u; }
  constexpr bool is_full() const noexcept { return lo == 0u && hi == 24u; }
  constexpr bool overlaps(const CoreRange& o) const noexcept {
    return lo < o.hi && o.lo < hi;
  }
};

// Default Gaudi2 48 MiB on-chip SRAM split (single source of truth across L0 & L1):
//   - Top 2 MiB reserved for the resident TPC kernel code pool (same 0x1000ffff HI
//     window as SCAL's SRAM tpc_nop_kernel; ~39% faster cold I-cache refills).
//   - Remaining 46 MiB default data SRAM budget preserves full 2-slot FP8 W13 Ping-Pong
//     (45.00 MiB for large-expert H=5120, N13=4608) in MXFP4 Split-SRAM HybridMme.
//     Callers with a live Device should still pass `SramArena::available_aligned(256u)`.
inline constexpr uint32_t kDefaultSramCodePoolBytes = 2u * 1024u * 1024u;
inline constexpr size_t kDefaultDataSramCapacityBytes = 46ull * 1024ull * 1024ull;

// Published physical ASIC hardware ceilings (single source of truth for both
// roofline metrology and execution planners; strictly separated from measured
// kernel efficiency factors and algorithm necessary work).
struct HardwareSpec {
  uint32_t tpc_cores = 24u;
  uint32_t mme_cores = 2u;
  uint32_t mme_native_m = 64u;
  uint32_t tpc_vpu_fp32_fma_per_cycle = 64u;   // 256B VRF = 64 FP32 FMAs/cycle/core
  uint32_t tpc_vpu_bf16_fma_per_cycle = 128u;  // 256B VRF = 128 BF16 FMAs/cycle/core
  uint32_t tpc_vpu_fp8_fma_per_cycle  = 256u;  // 256B VRF = 256 FP8 FMAs/cycle/core
  double tpc_clock_hz = 2.0e9;
  double hbm_peak_bytes_per_sec = 2450.0e9;
  double sram_peak_bytes_per_sec = 3072.0e9;   // 24 TPC aggregate on-chip SRAM BW ceiling
  double mme_bf16_peak_flops_per_sec = 432.0e12;
  double mme_fp8_peak_flops_per_sec  = 865.0e12;
  size_t sram_capacity_bytes = kDefaultDataSramCapacityBytes;

  constexpr double vpu_fp32_peak_flops_per_sec() const noexcept {
    return static_cast<double>(tpc_cores) * tpc_vpu_fp32_fma_per_cycle * 2.0 * tpc_clock_hz;
  }
  constexpr double vpu_bf16_peak_flops_per_sec() const noexcept {
    return static_cast<double>(tpc_cores) * tpc_vpu_bf16_fma_per_cycle * 2.0 * tpc_clock_hz;
  }
  constexpr double vpu_fp8_peak_flops_per_sec() const noexcept {
    return static_cast<double>(tpc_cores) * tpc_vpu_fp8_fma_per_cycle * 2.0 * tpc_clock_hz;
  }
  constexpr double tpc_core_cycles_per_sec() const noexcept {
    return static_cast<double>(tpc_cores) * tpc_clock_hz;
  }

  static constexpr HardwareSpec gaudi2() noexcept { return HardwareSpec{}; }
};

}  // namespace gaudirt
