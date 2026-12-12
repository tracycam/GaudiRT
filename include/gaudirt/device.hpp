// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "gaudirt/types.hpp"

namespace gaudirt {

class Device;
class Stream;

// RAII device HBM / shared-pool allocation (zero vendor header exposure).
struct Buffer {
  uint64_t dev_addr = 0;
  uint32_t core_addr = 0;
  void* host_ptr = nullptr;
  size_t size = 0;

  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;
  ~Buffer();

  void reset();
  uint64_t addr() const { return dev_addr; }
  explicit operator bool() const { return handle_ != nullptr; }

 private:
  friend class Device;
  friend struct BufferAccess;
  void* handle_ = nullptr;
};

// Page-locked, device-mapped host memory for zero-copy PDMA transfers.
struct HostBuffer {
  void* host_ptr = nullptr;
  uint64_t dev_addr = 0;
  size_t size = 0;

  HostBuffer() = default;
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;
  HostBuffer(HostBuffer&& other) noexcept;
  HostBuffer& operator=(HostBuffer&& other) noexcept;
  ~HostBuffer();

  void reset();
  bool is_hugepage_mapped() const noexcept {
    // Gaudi2 PMMU 2 MiB hugepage pool starts at 0xfff0_8000_0000_0000
    // (4 KiB pool is 0xfff0_0000_0000_0000 .. 0xfff0_7fff_ffff_ffff).
    return (dev_addr >> 47) == 0x1ffe1ull;
  }
  explicit operator bool() const { return host_ptr != nullptr; }

 private:
  friend class Device;
  int fd_ = -1;
};

// Non-owning RAII mapping of caller-provided host memory into Gaudi2 PMMU VA space.
// Caller retains ownership of `host_ptr` and must keep it mapped until ~HostMapping()
// (or reset()) completes. Safe for direct TPC/MME PCIe reads and zero-copy PDMA.
struct HostMapping {
  void* host_ptr = nullptr;
  uint64_t dev_addr = 0;
  size_t size = 0;

  HostMapping() = default;
  HostMapping(const HostMapping&) = delete;
  HostMapping& operator=(const HostMapping&) = delete;
  HostMapping(HostMapping&& other) noexcept;
  HostMapping& operator=(HostMapping&& other) noexcept;
  ~HostMapping();

  void reset();
  uint64_t addr() const { return dev_addr; }
  bool is_hugepage_mapped() const noexcept {
    return (dev_addr >> 47) == 0x1ffe1ull;
  }
  explicit operator bool() const { return dev_addr != 0; }

 private:
  friend class Device;
  int fd_ = -1;
  uint64_t unmap_dev_addr_ = 0;
};

// Explicit slice inside the 48 MiB on-chip SRAM.
struct SramSlice {
  uint64_t addr = 0;
  size_t bytes = 0;

  constexpr operator uint64_t() const { return addr; }
  constexpr operator AddrRef() const { return AddrRef(addr); }
};

// Explicit 48 MiB on-chip SRAM bump allocator. Fail-fast on OOM; never spills to HBM.
class SramArena {
 public:
  SramArena(uint64_t base_addr, size_t capacity_bytes)
      : base_(base_addr), capacity_(capacity_bytes), offset_(0) {}

  SramSlice alloc(size_t bytes, size_t alignment = 256);
  void reset() { offset_ = 0; }
  void restore(size_t mark) { offset_ = mark; }
  size_t mark() const { return offset_; }

  uint64_t base() const { return base_; }
  size_t capacity() const { return capacity_; }
  size_t used() const { return offset_; }
  size_t remaining() const { return capacity_ - offset_; }

 private:
  uint64_t base_;
  size_t capacity_;
  size_t offset_;
};

struct DeviceProps {
  uint32_t module_id = 0;
  int32_t numa_node = -1;  // Host PCIe NUMA node from sysfs (-1 if unavailable)
  uint64_t dram_base = 0;
  uint64_t dram_size = 0;
  uint64_t sram_base = 0;
  uint32_t sram_size = 0;
  uint64_t tpc_mask = 0;
  uint32_t num_tpc = 0;
  uint32_t num_mme = 0;
  uint32_t num_mme_completions = 0;
  uint32_t num_edma = 0;
  uint32_t num_rotator = 0;
  uint32_t barrier_target_all = 0;
};

// Bare-metal Intel Gaudi2 device handle (links only libhl-thunk + libscal).
class Device {
 public:
  static std::unique_ptr<Device> open(uint32_t module_id);
  ~Device();

  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  const DeviceProps& props() const;

  // Query live global HBM pool free and total byte capacity (excludes SCAL/FW reserved HBM).
  void mem_get_info(uint64_t& free_bytes, uint64_t& total_bytes) const;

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
