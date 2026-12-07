// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "gaudirt/hw/scal.h"

namespace gaudirt {

class Device;

struct HbmBuffer {
  scal_buffer_handle_t handle = nullptr;
  uint64_t dev_addr = 0;
  uint32_t core_addr = 0;
  void* host_ptr = nullptr;
  size_t size = 0;

  HbmBuffer() = default;
  HbmBuffer(const HbmBuffer&) = delete;
  HbmBuffer& operator=(const HbmBuffer&) = delete;
  HbmBuffer(HbmBuffer&& other) noexcept;
  HbmBuffer& operator=(HbmBuffer&& other) noexcept;
  ~HbmBuffer();

  void reset();
  explicit operator bool() const { return handle != nullptr; }
};

struct HostBuffer {
  int fd = -1;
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
  explicit operator bool() const { return host_ptr != nullptr; }
};

// Explicit 48 MiB on-chip SRAM/DCache arena. Zero hidden spills to HBM.
class SramArena {
 public:
  SramArena(uint64_t base_addr, size_t capacity_bytes)
      : base_(base_addr), capacity_(capacity_bytes), offset_(0) {}

  uint64_t alloc(size_t bytes, size_t alignment = 256);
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
  uint32_t barrier_target_all = 0;  // MME + TPC + EDMA + RTR completions
};

class Device {
 public:
  static std::unique_ptr<Device> open(uint32_t module_id);
  ~Device();

  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  int fd() const { return fd_; }
  scal_handle_t scal() const { return scal_; }
  const DeviceProps& props() const { return props_; }

  // Explicit memory domain allocations (RAII)
  HbmBuffer alloc_hbm(size_t bytes, size_t alignment = 256) const;
  HbmBuffer alloc_hbm_shared(size_t bytes, size_t alignment = 256) const;
  HbmBuffer alloc_host_shared(size_t bytes, size_t alignment = 256) const;
  HostBuffer alloc_host_pinned(size_t bytes) const;

  SramArena make_sram_arena() const {
    return SramArena(props_.sram_base, props_.sram_size);
  }

 private:
  Device() = default;
  HbmBuffer alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                            size_t alignment) const;

  int fd_ = -1;
  scal_handle_t scal_ = nullptr;
  scal_pool_handle_t pool_hbm_ = nullptr;
  scal_pool_handle_t pool_hbm_shared_ = nullptr;
  scal_pool_handle_t pool_host_shared_ = nullptr;
  DeviceProps props_{};
};

}  // namespace gaudirt
