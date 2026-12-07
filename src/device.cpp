// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/device.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include <hlthunk.h>

namespace gaudirt {

namespace {

size_t align_up(size_t v, size_t align) {
  if (align <= 1) return v;
  return (v + align - 1) & ~(align - 1);
}

[[noreturn]] void throw_rc(const char* what, int rc) {
  throw std::runtime_error(std::string(what) + " failed (rc=" +
                           std::to_string(rc) + ")");
}

}  // namespace

HbmBuffer::HbmBuffer(HbmBuffer&& other) noexcept
    : handle(std::exchange(other.handle, nullptr)),
      dev_addr(std::exchange(other.dev_addr, 0)),
      core_addr(std::exchange(other.core_addr, 0)),
      host_ptr(std::exchange(other.host_ptr, nullptr)),
      size(std::exchange(other.size, 0)) {}

HbmBuffer& HbmBuffer::operator=(HbmBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    handle = std::exchange(other.handle, nullptr);
    dev_addr = std::exchange(other.dev_addr, 0);
    core_addr = std::exchange(other.core_addr, 0);
    host_ptr = std::exchange(other.host_ptr, nullptr);
    size = std::exchange(other.size, 0);
  }
  return *this;
}

HbmBuffer::~HbmBuffer() { reset(); }

void HbmBuffer::reset() {
  if (handle) {
    scal_free_buffer(handle);
    handle = nullptr;
  }
  dev_addr = 0;
  core_addr = 0;
  host_ptr = nullptr;
  size = 0;
}

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : fd(std::exchange(other.fd, -1)),
      host_ptr(std::exchange(other.host_ptr, nullptr)),
      dev_addr(std::exchange(other.dev_addr, 0)),
      size(std::exchange(other.size, 0)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    fd = std::exchange(other.fd, -1);
    host_ptr = std::exchange(other.host_ptr, nullptr);
    dev_addr = std::exchange(other.dev_addr, 0);
    size = std::exchange(other.size, 0);
  }
  return *this;
}

HostBuffer::~HostBuffer() { reset(); }

void HostBuffer::reset() {
  if (fd >= 0 && dev_addr != 0) {
    hlthunk_memory_unmap(fd, dev_addr);
  }
  if (host_ptr) {
    std::free(host_ptr);
  }
  fd = -1;
  host_ptr = nullptr;
  dev_addr = 0;
  size = 0;
}

uint64_t SramArena::alloc(size_t bytes, size_t alignment) {
  const size_t aligned = align_up(offset_, alignment);
  if (aligned + bytes > capacity_) {
    throw std::runtime_error(
        "SramArena OOM: requested " + std::to_string(bytes) +
        " B, remaining " + std::to_string(capacity_ - aligned) +
        " B of " + std::to_string(capacity_) +
        " B (explicit SRAM budget exceeded; never silently spills to HBM)");
  }
  offset_ = aligned + bytes;
  return base_ + aligned;
}

std::unique_ptr<Device> Device::open(uint32_t module_id) {
  auto dev = std::unique_ptr<Device>(new Device());
  dev->props_.module_id = module_id;

  dev->fd_ = hlthunk_open_by_module_id(module_id);
  if (dev->fd_ < 0) {
    throw_rc("hlthunk_open_by_module_id", dev->fd_);
  }

  hlthunk_hw_ip_info hw_ip{};
  int rc = hlthunk_get_hw_ip_info(dev->fd_, &hw_ip);
  if (rc != 0) {
    hlthunk_close(dev->fd_);
    dev->fd_ = -1;
    throw_rc("hlthunk_get_hw_ip_info", rc);
  }

  // Gaudi2 ARC firmware configuration passed to scal_init (copied 64 bytes into
  // engine_config_t + 0x6c..0xab by libscal.so).
  // Word 0 = sync_scheme_mode:
  //   0 = legacy (firmware predicates OFF MME/TPC WD_FENCE_AND_EXE sync-scheme packets)
  //   1 = ARC_FW_GAUDI2_SYNC_SCHEME (enables hardware Virtual SOBs & MME/TPC commits)
  struct alignas(16) Gaudi2ArcFwConfig {
    uint32_t sync_scheme_mode = 1u;
    uint32_t reserved[15] = {};
  };
  static_assert(sizeof(Gaudi2ArcFwConfig) == 64,
                "Gaudi2 ARC firmware config block must be 64 bytes");
  Gaudi2ArcFwConfig fw_cfg{};

  rc = scal_init(dev->fd_, ":/default.json", &dev->scal_,
                 reinterpret_cast<scal_arc_fw_config_handle_t>(&fw_cfg));
  if (rc != SCAL_SUCCESS) {
    hlthunk_close(dev->fd_);
    dev->fd_ = -1;
    throw_rc("scal_init(:/default.json)", rc);
  }

  dev->props_.dram_base = hw_ip.dram_base_address;
  dev->props_.dram_size = hw_ip.dram_size;
  dev->props_.sram_base = hw_ip.sram_base_address;
  dev->props_.sram_size = scal_get_sram_size(dev->scal_);
  dev->props_.tpc_mask = hw_ip.tpc_enabled_mask_ext;

  if (scal_get_pool_handle_by_name(dev->scal_, "global_hbm",
                                   &dev->pool_hbm_) != SCAL_SUCCESS ||
      scal_get_pool_handle_by_name(dev->scal_, "hbm_shared",
                                   &dev->pool_hbm_shared_) != SCAL_SUCCESS ||
      scal_get_pool_handle_by_name(dev->scal_, "host_shared",
                                   &dev->pool_host_shared_) != SCAL_SUCCESS) {
    throw std::runtime_error("Failed to query SCAL memory pools");
  }

  auto query_cluster = [&](const char* name, uint32_t& eng, uint32_t& comp) {
    scal_cluster_handle_t cl = nullptr;
    if (scal_get_cluster_handle_by_name(dev->scal_, name, &cl) ==
            SCAL_SUCCESS &&
        cl) {
      scal_cluster_info_t info{};
      if (scal_cluster_get_info(cl, &info) == SCAL_SUCCESS) {
        eng = info.numEngines;
        comp = info.numCompletions;
      }
    }
  };

  uint32_t tpc_comp = 0, edma_comp = 0, rtr_comp = 0;
  query_cluster("compute_tpc", dev->props_.num_tpc, tpc_comp);
  query_cluster("mme", dev->props_.num_mme, dev->props_.num_mme_completions);
  query_cluster("compute_edma", dev->props_.num_edma, edma_comp);
  query_cluster("rotator", dev->props_.num_rotator, rtr_comp);
  dev->props_.barrier_target_all =
      dev->props_.num_mme_completions + tpc_comp + edma_comp + rtr_comp;

  return dev;
}

Device::~Device() {
  if (scal_) {
    scal_destroy(scal_);
    scal_ = nullptr;
  }
  if (fd_ >= 0) {
    hlthunk_close(fd_);
    fd_ = -1;
  }
}

HbmBuffer Device::alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                                  size_t alignment) const {
  if (bytes == 0) return {};
  HbmBuffer buf;
  const int rc = scal_allocate_aligned_buffer(pool, bytes, alignment, &buf.handle);
  if (rc != SCAL_SUCCESS || !buf.handle) {
    throw_rc("scal_allocate_aligned_buffer", rc);
  }
  scal_buffer_info_t info{};
  const int irc = scal_buffer_get_info(buf.handle, &info);
  if (irc != SCAL_SUCCESS) {
    buf.reset();
    throw_rc("scal_buffer_get_info", irc);
  }
  buf.dev_addr = info.device_address;
  buf.core_addr = info.core_address;
  buf.host_ptr = info.host_address;
  buf.size = bytes;
  return buf;
}

HbmBuffer Device::alloc_hbm(size_t bytes, size_t alignment) const {
  return alloc_from_pool(pool_hbm_, bytes, alignment);
}

HbmBuffer Device::alloc_hbm_shared(size_t bytes, size_t alignment) const {
  return alloc_from_pool(pool_hbm_shared_, bytes, alignment);
}

HbmBuffer Device::alloc_host_shared(size_t bytes, size_t alignment) const {
  return alloc_from_pool(pool_host_shared_, bytes, alignment);
}

HostBuffer Device::alloc_host_pinned(size_t bytes) const {
  if (bytes == 0) return {};
  const size_t alloc_bytes = align_up(bytes, 4096);
  void* ptr = std::aligned_alloc(4096, alloc_bytes);
  if (!ptr) {
    throw std::bad_alloc();
  }
  std::memset(ptr, 0, alloc_bytes);
  uint64_t dev_va = hlthunk_host_memory_map(fd_, ptr, 0, alloc_bytes);
  if (dev_va == 0) {
    std::free(ptr);
    throw std::runtime_error("hlthunk_host_memory_map failed");
  }
  HostBuffer buf;
  buf.fd = fd_;
  buf.host_ptr = ptr;
  buf.dev_addr = dev_va;
  buf.size = bytes;
  return buf;
}

}  // namespace gaudirt
