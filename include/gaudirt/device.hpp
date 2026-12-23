// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "gaudirt/types.hpp"

namespace gaudirt {

class Device;
class Stream;
struct BufferAccess;
struct HostBufferAccess;
struct HostMappingAccess;
struct DeviceLifetimeState;
struct RetireNode;

// RAII device HBM / shared-pool allocation (zero vendor header exposure).
// Must be destroyed — or transferred to the owning Device via `Device::retire()` after a
// fault — before the owning Device closes or is destroyed.
struct Buffer {
  uint64_t dev_addr = 0;
  uint32_t core_addr = 0;
  void* host_ptr = nullptr;
  size_t size = 0;

  Buffer() noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;
  ~Buffer() noexcept;

  void reset() noexcept;
  uint64_t addr() const noexcept { return dev_addr; }
  uint64_t device_uid() const noexcept { return device_uid_; }
  explicit operator bool() const noexcept { return handle_ != nullptr; }

 private:
  friend class Device;
  friend struct BufferAccess;
  void* handle_ = nullptr;
  uint64_t device_uid_ = 0;
  bool tracked_external_ = false;
  std::shared_ptr<DeviceLifetimeState> lifetime_;
};

// Page-locked, device-mapped host memory for zero-copy PDMA transfers.
// Must be destroyed — or transferred to the owning Device via `Device::retire()` after a
// fault — before the owning Device closes or is destroyed.
struct HostBuffer {
  void* host_ptr = nullptr;
  uint64_t dev_addr = 0;
  size_t size = 0;

  HostBuffer() noexcept;
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;
  HostBuffer(HostBuffer&& other) noexcept;
  HostBuffer& operator=(HostBuffer&& other) noexcept;
  ~HostBuffer() noexcept;

  void reset() noexcept;
  uint64_t device_uid() const noexcept { return device_uid_; }
  bool is_hugepage_mapped() const noexcept {
    // Gaudi2 PMMU 2 MiB hugepage pool starts at 0xfff0_8000_0000_0000
    // (4 KiB pool is 0xfff0_0000_0000_0000 .. 0xfff0_7fff_ffff_ffff).
    return (dev_addr >> 47) == 0x1ffe1ull;
  }
  explicit operator bool() const noexcept { return host_ptr != nullptr; }

 private:
  friend class Device;
  friend struct HostBufferAccess;
  int fd_ = -1;
  uint64_t device_uid_ = 0;
  bool tracked_external_ = false;
  RetireNode* retire_node_ = nullptr;
  std::shared_ptr<DeviceLifetimeState> lifetime_;
};

// Non-owning RAII mapping of caller-provided host memory into Gaudi2 PMMU VA space.
// Caller retains ownership of `host_ptr` and must keep it mapped until ~HostMapping()
// (or reset()) completes. Safe for direct TPC/MME PCIe reads and zero-copy PDMA.
// Must be destroyed — or transferred to the owning Device via `Device::retire()` after a
// fault — before the owning Device closes or is destroyed.
struct HostMapping {
  void* host_ptr = nullptr;
  uint64_t dev_addr = 0;
  size_t size = 0;

  HostMapping() noexcept;
  HostMapping(const HostMapping&) = delete;
  HostMapping& operator=(const HostMapping&) = delete;
  HostMapping(HostMapping&& other) noexcept;
  HostMapping& operator=(HostMapping&& other) noexcept;
  ~HostMapping() noexcept;

  void reset() noexcept;
  uint64_t addr() const noexcept { return dev_addr; }
  uint64_t device_uid() const noexcept { return device_uid_; }
  bool is_hugepage_mapped() const noexcept {
    return (dev_addr >> 47) == 0x1ffe1ull;
  }
  explicit operator bool() const noexcept { return dev_addr != 0; }

 private:
  friend class Device;
  friend struct HostMappingAccess;
  int fd_ = -1;
  uint64_t unmap_dev_addr_ = 0;
  uint64_t device_uid_ = 0;
  bool tracked_external_ = false;
  std::shared_ptr<DeviceLifetimeState> lifetime_;
};

// Explicit slice inside the 48 MiB on-chip SRAM.
struct SramSlice {
  uint64_t addr = 0;
  size_t bytes = 0;

  constexpr operator uint64_t() const { return addr; }
  constexpr operator AddrRef() const { return AddrRef(addr); }
};

// Explicit 48 MiB on-chip SRAM bump allocator. Fail-fast on OOM; never spills to HBM.
// Base-address contract:
//   - For `capacity_bytes > 0`, `base_addr` must be non-zero and `base_addr + capacity_bytes`
//     must not overflow `uint64_t`.
//   - `base_addr` is not required to be aligned to any particular granularity; `alloc()` and
//     `can_fit()` always align the actual returned physical address (`base_ + offset_`) up to
//     the requested power-of-two `alignment`, never merely `offset_`.
//   - `restore(mark)` rejects `mark > used()` with `std::invalid_argument`.
//   - Arenas obtained from `Device::sram_arena()` carry the owning `device_uid()`; manually
//     constructed arenas have `device_uid() == 0` (unbound to any Device).
class SramArena {
 public:
  SramArena(uint64_t base_addr, size_t capacity_bytes);

  SramSlice alloc(size_t bytes, size_t alignment = 256);
  // Returns the maximum byte count that can be allocated at the requested power-of-two
  // `alignment` starting from the current physical address (`base_ + offset_`), or 0 if
  // even the alignment padding exceeds `remaining()`.
  size_t available_aligned(size_t alignment = 256) const;
  bool can_fit(size_t bytes, size_t alignment = 256) const;
  void reset() noexcept { offset_ = 0; }
  void restore(size_t mark);
  size_t mark() const noexcept { return offset_; }

  uint64_t base() const noexcept { return base_; }
  size_t capacity() const noexcept { return capacity_; }
  size_t used() const noexcept { return offset_; }
  size_t remaining() const noexcept { return capacity_ - offset_; }
  uint64_t device_uid() const noexcept { return device_uid_; }

 private:
  friend class Device;
  SramArena(uint64_t base_addr, size_t capacity_bytes, uint64_t device_uid);
  uint64_t base_ = 0;
  size_t capacity_ = 0;
  size_t offset_ = 0;
  uint64_t device_uid_ = 0;
};

struct SramCodePoolStats {
  uint32_t capacity_bytes = 0;         // Total reserved on-chip SRAM code pool capacity
  uint32_t used_bytes = 0;             // Current live SRAM bytes occupied by unique TPC kernels
  uint32_t peak_bytes = 0;             // High-water mark of live SRAM bytes
  uint32_t live_unique_kernels = 0;    // Current live unique TPC kernels (SRAM + HBM)
  uint32_t live_hbm_spill_count = 0;   // Current live unique kernels spilled to HBM
  uint64_t live_hbm_spill_bytes = 0;   // Current live HBM bytes of spilled kernels
  uint64_t total_hbm_spill_count = 0;  // Cumulative HBM spill allocations over Device lifetime
  uint64_t total_hbm_spill_bytes = 0;  // Cumulative HBM spill bytes over Device lifetime
  uint64_t dedup_hits = 0;             // Cumulative content-addressed dedup hits (0 alloc, 0 H2D)
};

struct DeviceProps {
  uint32_t module_id = 0;
  int32_t numa_node = -1;  // Host PCIe NUMA node from sysfs (-1 if unavailable)
  uint64_t dram_base = 0;
  uint64_t dram_size = 0;
  uint64_t sram_base = 0;
  uint32_t sram_size = 0;
  uint32_t sram_code_pool_size = 0;  // Top-of-SRAM resident TPC kernel code pool (disjoint from sram_size)
  uint64_t tpc_mask = 0;
  uint32_t num_tpc = 0;
  uint32_t num_mme = 0;
  uint32_t num_mme_completions = 0;
  bool arc_cond_dispatch = false;  // True when Engine ARC FW supports ECB_CMD_COND_DESC(9)/WAIT_SOB(10)
  uint32_t num_edma = 0;
  uint32_t num_rotator = 0;
  uint32_t barrier_target_all = 0;
};

// Bare-metal Intel Gaudi2 device handle (links only libhl-thunk + libscal).
// Strict unique ownership contract:
//   - All externally owned child resources (Buffer, HostBuffer, HostMapping, Stream,
//     TpcKernel, GraphExec, Comm, StreamProfiler) must be destroyed before close() or ~Device().
//   - `close()` is idempotent and fallible: if any external resource remains active, it throws
//     `std::runtime_error` naming the active counts and leaves the Device open and valid.
//   - `~Device()` is `noexcept`: if external resources remain active on destruction, it emits
//     a deterministic fatal diagnostic to stderr, marks the lifetime dead, and skips
//     destructive teardown so dangling child destructors do not cause use-after-free.
class Device {
 public:
  static std::unique_ptr<Device> open(uint32_t module_id);
  ~Device() noexcept;

  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  void close();
  // Lock-free atomic state queries:
  //   - `is_open()`: true iff Device is currently Open (not Closing/Closed/ClosedUnconfirmed).
  //   - `is_faulted()`: true iff Device entered sticky fail-stop after a post-submit,
  //     indeterminate, drain, or unmap failure. Pre-submit rejections leave it false.
  //   - `is_close_unconfirmed()`: true iff a prior close() could not confirm hardware stopped
  //     (e.g. driver close failed); retired host memory remains retained.
  bool is_open() const noexcept;
  bool is_faulted() const noexcept;
  bool is_close_unconfirmed() const noexcept;

  // Transfers an externally owned memory handle to Device retirement without freeing or
  // unmapping it until Device::close() confirms hardware stopped (zero allocation on the
  // call; detaches the external ownership count immediately so close() can proceed).
  // Empty handles are a no-op; throws std::invalid_argument if owned by another Device.
  void retire(Buffer&& buf) const;
  void retire(HostBuffer&& buf) const;
  void retire(HostMapping&& mapping) const;
  uint64_t uid() const noexcept;
  const DeviceProps& props() const;

  // Query live global HBM pool free and total byte capacity (excludes SCAL/FW reserved HBM).
  void mem_get_info(uint64_t& free_bytes, uint64_t& total_bytes) const;
  // Query live on-chip SRAM TPC kernel code pool residency and HBM spill telemetry.
  SramCodePoolStats sram_code_pool_stats() const;

  // Explicit memory domain allocations (RAII).
  Buffer alloc_hbm(size_t bytes, size_t alignment = 256) const;
  HostBuffer alloc_host_pinned(size_t bytes) const;
  // Map caller-owned host memory [host_ptr, host_ptr + bytes) into Gaudi2 PMMU VA space.
  // Internally page-aligns down to 4 KiB while preserving 2 MiB THP alignment when provided.
  HostMapping register_host_memory(void* host_ptr, size_t bytes) const;
  SramArena sram_arena() const;

  // Create a typed hardware stream (zero SCAL/completion-queue string leakage).
  Stream create_stream(StreamKind kind = StreamKind::Compute,
                       uint32_t index = 0) const;

  // Convenience synchronous host <-> device transfers via internal system DMA streams.
  // On DMA fault/timeout, Device transitions to fail-stop (`is_faulted() == true`) and
  // retires its internal staging buffer until `Device::close()`. Because Device does not
  // own raw caller addresses, if a call throws and `is_faulted()` is true, callers should
  // transfer any referenced `Buffer` / `HostBuffer` / `HostMapping` via `Device::retire()`
  // before calling `Device::close()` (keeping memory pinned until close confirms stop).
  void copy_h2d(uint64_t dst_dev, const void* src_host, size_t bytes) const;
  void copy_d2h(void* dst_host, uint64_t src_dev, size_t bytes) const;
  void copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes) const;
  void memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes) const;

  struct Impl;
  Impl& impl() const { return *impl_; }

 private:
  explicit Device(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaudirt
