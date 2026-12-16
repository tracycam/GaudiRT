// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/device.hpp"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef __linux__
#include <sys/mman.h>
#endif

#include <hlthunk.h>

#include "comm/hbl_transport.hpp"
#include "internal.hpp"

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

// -----------------------------------------------------------------------------
// Buffer (RAII SCAL buffer handle — zero scal.h exposure in public header)
// -----------------------------------------------------------------------------
Buffer::Buffer(Buffer&& other) noexcept
    : dev_addr(std::exchange(other.dev_addr, 0)),
      core_addr(std::exchange(other.core_addr, 0)),
      host_ptr(std::exchange(other.host_ptr, nullptr)),
      size(std::exchange(other.size, 0)),
      handle_(std::exchange(other.handle_, nullptr)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    reset();
    dev_addr = std::exchange(other.dev_addr, 0);
    core_addr = std::exchange(other.core_addr, 0);
    host_ptr = std::exchange(other.host_ptr, nullptr);
    size = std::exchange(other.size, 0);
    handle_ = std::exchange(other.handle_, nullptr);
  }
  return *this;
}

Buffer::~Buffer() { reset(); }

void Buffer::reset() {
  if (handle_) {
    scal_free_buffer(static_cast<scal_buffer_handle_t>(handle_));
    handle_ = nullptr;
  }
  dev_addr = 0;
  core_addr = 0;
  host_ptr = nullptr;
  size = 0;
}

// -----------------------------------------------------------------------------
// HostBuffer (RAII pinned host memory mapped into device VA space)
// -----------------------------------------------------------------------------
HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : host_ptr(std::exchange(other.host_ptr, nullptr)),
      dev_addr(std::exchange(other.dev_addr, 0)),
      size(std::exchange(other.size, 0)),
      fd_(std::exchange(other.fd_, -1)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    host_ptr = std::exchange(other.host_ptr, nullptr);
    dev_addr = std::exchange(other.dev_addr, 0);
    size = std::exchange(other.size, 0);
    fd_ = std::exchange(other.fd_, -1);
  }
  return *this;
}

HostBuffer::~HostBuffer() { reset(); }

void HostBuffer::reset() {
  if (fd_ >= 0 && dev_addr != 0) {
    hlthunk_memory_unmap(fd_, dev_addr);
  }
  if (host_ptr) {
    std::free(host_ptr);
  }
  fd_ = -1;
  host_ptr = nullptr;
  dev_addr = 0;
  size = 0;
}

// -----------------------------------------------------------------------------
// HostMapping (Non-owning RAII PMMU mapping of caller-owned host memory)
// -----------------------------------------------------------------------------
HostMapping::HostMapping(HostMapping&& other) noexcept
    : host_ptr(std::exchange(other.host_ptr, nullptr)),
      dev_addr(std::exchange(other.dev_addr, 0)),
      size(std::exchange(other.size, 0)),
      fd_(std::exchange(other.fd_, -1)),
      unmap_dev_addr_(std::exchange(other.unmap_dev_addr_, 0)) {}

HostMapping& HostMapping::operator=(HostMapping&& other) noexcept {
  if (this != &other) {
    reset();
    host_ptr = std::exchange(other.host_ptr, nullptr);
    dev_addr = std::exchange(other.dev_addr, 0);
    size = std::exchange(other.size, 0);
    fd_ = std::exchange(other.fd_, -1);
    unmap_dev_addr_ = std::exchange(other.unmap_dev_addr_, 0);
  }
  return *this;
}

HostMapping::~HostMapping() { reset(); }

void HostMapping::reset() {
  if (fd_ >= 0 && unmap_dev_addr_ != 0) {
    hlthunk_memory_unmap(fd_, unmap_dev_addr_);
  }
  fd_ = -1;
  host_ptr = nullptr;
  dev_addr = 0;
  size = 0;
  unmap_dev_addr_ = 0;
}

// -----------------------------------------------------------------------------
// SramArena (Explicit 48 MiB on-chip SRAM; fail-fast OOM, zero HBM spills)
// -----------------------------------------------------------------------------
SramSlice SramArena::alloc(size_t bytes, size_t alignment) {
  const size_t aligned = align_up(offset_, alignment);
  if (aligned + bytes > capacity_) {
    throw std::runtime_error(
        "SramArena OOM: requested " + std::to_string(bytes) +
        " B, remaining " + std::to_string(capacity_ - aligned) +
        " B of " + std::to_string(capacity_) +
        " B (explicit SRAM budget exceeded; never silently spills to HBM)");
  }
  offset_ = aligned + bytes;
  return SramSlice{base_ + aligned, bytes};
}

// -----------------------------------------------------------------------------
// Device::Impl
// -----------------------------------------------------------------------------
detail::SyncPool& Device::Impl::sync_pool() const {
  std::lock_guard<std::mutex> lk(sync_pool_mu);
  if (!sync_pool_ptr) {
    auto sp = std::make_unique<detail::SyncPool>();
    sp->init_from_scal(scal);
    sync_pool_ptr = std::move(sp);
  }
  return *sync_pool_ptr;
}

detail::HblTransport& Device::Impl::hbl_transport() const {
  std::lock_guard<std::mutex> lk(hbl_mu);
  if (!hbl_transport_ptr) {
    auto tr = std::make_unique<detail::HblTransport>();
    const std::string ib_name = detail::HblTransport::resolve_ib_dev_name(fd);
    tr->open(ib_name, fd);
    hbl_transport_ptr = std::move(tr);
  }
  return *hbl_transport_ptr;
}

uint64_t Device::Impl::zero_pred_line_addr(const Device& dev) const {
  std::lock_guard<std::mutex> lk(static_cq_mu);
  if (!zero_pred_line_buf) {
    Buffer buf = dev.alloc_hbm(256u, 256u);
    std::array<uint8_t, 256u> zeros{};
    dev.copy_h2d(buf.dev_addr, zeros.data(), zeros.size());
    zero_pred_line_buf = std::move(buf);
  }
  return zero_pred_line_buf.dev_addr;
}

detail::SobRef Device::Impl::static_seg_done_sob() const {
  std::lock_guard<std::mutex> lk(static_cq_mu);
  if (!static_seg_done_sob_ref.valid()) {
    static_seg_done_sob_ref = sync_pool().alloc_sob(detail::SyncDomain::ComputeDcore0, 1u);
  }
  return static_seg_done_sob_ref;
}

const Device::Impl::StaticPipeSync& Device::Impl::static_pipe_sync() const {
  std::lock_guard<std::mutex> lk(static_cq_mu);
  if (!static_pipe_sync_res.valid) {
    auto& sp = sync_pool();
    StaticPipeSync res{};
    constexpr uint32_t kNumPipeSobs = StaticPipeSync::kNumPipeSobs;
    res.pipe_sobs = sp.alloc_sob(detail::SyncDomain::ComputeDcore0, kNumPipeSobs);
    if ((res.pipe_sobs.so_idx >> 11) != ((res.pipe_sobs.so_idx + kNumPipeSobs - 1u) >> 11)) {
      sp.free_sob(res.pipe_sobs, kNumPipeSobs);
      throw std::runtime_error(
          "StaticPipeSync: allocated ComputeDcore0 SOB pool straddles a 2048-SOB monitor group");
    }
    for (uint32_t c = 0u; c < 24u; ++c) {
      res.tpc_mons[c] = sp.alloc_mon(detail::SyncDomain::ComputeDcore0, 1u);
    }
    for (uint32_t m = 0u; m < 2u; ++m) {
      res.mme_mons[m] = sp.alloc_mon(detail::SyncDomain::ComputeDcore0, 1u);
    }
    res.valid = true;
    static_pipe_sync_res = res;
  }
  return static_pipe_sync_res;
}

Buffer Device::Impl::alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                                     size_t alignment) const {
  if (bytes == 0) return {};
  scal_buffer_handle_t h = nullptr;
  const int rc = scal_allocate_aligned_buffer(pool, bytes, alignment, &h);
  if (rc != SCAL_SUCCESS || !h) {
    throw_rc("scal_allocate_aligned_buffer", rc);
  }
  scal_buffer_info_t info{};
  const int irc = scal_buffer_get_info(h, &info);
  if (irc != SCAL_SUCCESS) {
    scal_free_buffer(h);
    throw_rc("scal_buffer_get_info", irc);
  }
  Buffer buf;
  BufferAccess::set(buf, h);
  buf.dev_addr = info.device_address;
  buf.core_addr = info.core_address;
  buf.host_ptr = info.host_address;
  buf.size = bytes;
  return buf;
}

Buffer Device::Impl::alloc_from_pool_within_4g(scal_pool_handle_t pool, size_t bytes,
                                               size_t alignment) const {
  if (bytes == 0u) return {};
  if (bytes > (1ull << 32)) {
    throw std::invalid_argument(
        "alloc_from_pool_within_4g: requested size (" + std::to_string(bytes) +
        " B) exceeds 4 GiB Gaudi2 static CQ window");
  }
  // If SCAL returns a slice straddling a 4 GiB boundary, hold it temporarily
  // so SCAL advances past the boundary on the retry, then release via RAII.
  std::vector<Buffer> held;
  constexpr size_t kMaxRetries = 64u;
  for (size_t attempt = 0u; attempt < kMaxRetries; ++attempt) {
    Buffer buf = alloc_from_pool(pool, bytes, alignment);
    if (detail::same_4g_window(buf.dev_addr, buf.size)) {
      return buf;
    }
    held.push_back(std::move(buf));
  }
  throw std::runtime_error(
      "alloc_from_pool_within_4g: failed to allocate " + std::to_string(bytes) +
      " B within a single 4 GiB VA window after " + std::to_string(kMaxRetries) + " retries");
}

Buffer Device::Impl::alloc_hbm_within_4g(size_t bytes, size_t alignment) const {
  return alloc_from_pool_within_4g(pool_hbm, bytes, alignment);
}

Buffer Device::Impl::alloc_hbm_shared(size_t bytes, size_t alignment) const {
  return alloc_from_pool_within_4g(pool_hbm_shared, bytes, alignment);
}

Buffer Device::Impl::alloc_host_shared(size_t bytes, size_t alignment) const {
  return alloc_from_pool_within_4g(pool_host_shared, bytes, alignment);
}

void Device::Impl::acquire_stream_slot(int slot, const char* name) const {
  queue_slots.acquire(slot, name);
}

int Device::Impl::acquire_first_free_comm_slot() const {
  return queue_slots.acquire_first_free(6, 6 + static_cast<int>(kMaxCommStreamsPerDevice) - 1,
                                        "scaleout_send");
}

void Device::Impl::release_stream_slot(int slot) const noexcept {
  queue_slots.release_clean(slot);
}

void Device::Impl::fault_stream_slot(int slot) const noexcept {
  queue_slots.mark_faulted(slot);
}

void Device::Impl::quarantine_stream(
    detail::QuarantineSlot<QuarantinedStream>& slot) const noexcept {
  slot.commit_into(quarantine_mu, quarantined_streams);
}

Stream& Device::Impl::get_sys_tx(const Device& dev) const {
  if (!sys_tx) {
    sys_tx = std::make_unique<Stream>(
        StreamInternalAccess::create_internal(dev, StreamKind::DmaH2D, /*index=*/1));
  }
  return *sys_tx;
}

Stream& Device::Impl::get_sys_rx(const Device& dev) const {
  if (!sys_rx) {
    sys_rx = std::make_unique<Stream>(
        StreamInternalAccess::create_internal(dev, StreamKind::DmaD2H, /*index=*/1));
  }
  return *sys_rx;
}

HostBuffer& Device::Impl::get_dma_stage(const Device& dev) const {
  if (!dma_stage) {
    dma_stage = dev.alloc_host_pinned(kPersistentDmaStageBytes);
  }
  return dma_stage;
}

// -----------------------------------------------------------------------------
// Device
// -----------------------------------------------------------------------------
Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::unique_ptr<Device> Device::open(uint32_t module_id) {
  static std::atomic<uint64_t> g_next_device_uid{1};
  auto impl = std::make_unique<Impl>();
  impl->device_uid = g_next_device_uid.fetch_add(1, std::memory_order_relaxed);
  impl->props.module_id = module_id;

  impl->fd = hlthunk_open_by_module_id(module_id);
  if (impl->fd < 0) {
    throw_rc("hlthunk_open_by_module_id", impl->fd);
  }

  hlthunk_hw_ip_info hw_ip{};
  int rc = hlthunk_get_hw_ip_info(impl->fd, &hw_ip);
  if (rc != 0) {
    hlthunk_close(impl->fd);
    impl->fd = -1;
    throw_rc("hlthunk_get_hw_ip_info", rc);
  }

  // Query this card's PCIe NUMA node so SCAL host_shared hugepages and pinned DMA
  // staging buffers land on the socket directly wired to this accelerator.
  char pci_bus_id[32]{};
  if (hlthunk_get_pci_bus_id_from_fd(impl->fd, pci_bus_id, sizeof(pci_bus_id)) == 0) {
    impl->props.numa_node = detail::read_pci_numa_node(pci_bus_id);
  }

  // Gaudi2 ARC firmware configuration passed to scal_init (64 bytes copied into
  // engine_config_t + 0x6c..0xab by libscal.so).
  // Word 0 = sync_scheme_mode:
  //   0 = legacy (firmware predicates OFF MME/TPC WD_FENCE_AND_EXE sync packets)
  //   1 = ARC_FW_GAUDI2_SYNC_SCHEME (enables hardware Virtual SOBs & MME/TPC commits)
  struct alignas(16) Gaudi2ArcFwConfig {
    uint32_t sync_scheme_mode = 1u;
    uint32_t reserved[15] = {};
  };
  static_assert(sizeof(Gaudi2ArcFwConfig) == 64,
                "Gaudi2 ARC firmware config block must be 64 bytes");
  Gaudi2ArcFwConfig fw_cfg{};

  {
    detail::ScopedNumaPreferred numa_guard(impl->props.numa_node);
    rc = scal_init(impl->fd, ":/default.json", &impl->scal,
                   reinterpret_cast<scal_arc_fw_config_handle_t>(&fw_cfg));
  }
  if (rc != SCAL_SUCCESS) {
    hlthunk_close(impl->fd);
    impl->fd = -1;
    throw_rc("scal_init(:/default.json)", rc);
  }

  impl->props.dram_base = hw_ip.dram_base_address;
  impl->props.dram_size = hw_ip.dram_size;
  impl->props.sram_base = hw_ip.sram_base_address;
  impl->props.sram_size = scal_get_sram_size(impl->scal);
  impl->props.tpc_mask = hw_ip.tpc_enabled_mask_ext;

  if (scal_get_pool_handle_by_name(impl->scal, "global_hbm",
                                   &impl->pool_hbm) != SCAL_SUCCESS ||
      scal_get_pool_handle_by_name(impl->scal, "hbm_shared",
                                   &impl->pool_hbm_shared) != SCAL_SUCCESS ||
      scal_get_pool_handle_by_name(impl->scal, "host_shared",
                                   &impl->pool_host_shared) != SCAL_SUCCESS) {
    scal_destroy(impl->scal);
    hlthunk_close(impl->fd);
    throw std::runtime_error("Failed to query SCAL memory pools");
  }

  auto query_cluster = [&](const char* name, uint32_t& eng, uint32_t& comp) {
    scal_cluster_handle_t cl = nullptr;
    if (scal_get_cluster_handle_by_name(impl->scal, name, &cl) ==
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
  query_cluster("compute_tpc", impl->props.num_tpc, tpc_comp);
  query_cluster("mme", impl->props.num_mme, impl->props.num_mme_completions);
  query_cluster("compute_edma", impl->props.num_edma, edma_comp);
  query_cluster("rotator", impl->props.num_rotator, rtr_comp);
  impl->props.barrier_target_all =
      impl->props.num_mme_completions + tpc_comp + edma_comp + rtr_comp;

  return std::unique_ptr<Device>(new Device(std::move(impl)));
}

Device::~Device() {
  if (!impl_) return;
  // Destroy internal DMA streams before tearing down SCAL.
  impl_->sys_tx.reset();
  impl_->sys_rx.reset();
  // Release any quarantined in-flight resources & persistent queue CCBs right
  // before destroying SCAL (no new allocations can occur during teardown).
  {
    std::lock_guard<std::mutex> lk(impl_->quarantine_mu);
    impl_->quarantined_streams.clear();
  }
  for (auto& pq : impl_->physical_queues) {
    if (impl_->sync_pool_ptr) {
      if (pq.hw_long_mon.valid()) {
        impl_->sync_pool_ptr->free_mon(pq.hw_long_mon);
        pq.hw_long_mon = {};
      }
      if (pq.hw_gp_mon_d1.valid()) {
        impl_->sync_pool_ptr->free_mon(pq.hw_gp_mon_d1);
        pq.hw_gp_mon_d1 = {};
      }
      if (pq.hw_gp_mon_d2.valid()) {
        impl_->sync_pool_ptr->free_mon(pq.hw_gp_mon_d2);
        pq.hw_gp_mon_d2 = {};
      }
      if (pq.comm_long_so.valid()) {
        impl_->sync_pool_ptr->free_sob(pq.comm_long_so, 8u);
        pq.comm_long_so = {};
      }
    }
    pq.ccb_buf.reset();
    pq.ccb_host = nullptr;
    pq.initialized = false;
  }
  impl_->zero_pred_line_buf.reset();
  if (impl_->sync_pool_ptr && impl_->static_seg_done_sob_ref.valid()) {
    impl_->sync_pool_ptr->free_sob(impl_->static_seg_done_sob_ref, 1u);
    impl_->static_seg_done_sob_ref = {};
  }
  if (impl_->sync_pool_ptr && impl_->static_pipe_sync_res.valid) {
    impl_->sync_pool_ptr->free_sob(impl_->static_pipe_sync_res.pipe_sobs,
                                   Device::Impl::StaticPipeSync::kNumPipeSobs);
    for (auto& m : impl_->static_pipe_sync_res.tpc_mons) {
      if (m.valid()) impl_->sync_pool_ptr->free_mon(m);
      m = {};
    }
    for (auto& m : impl_->static_pipe_sync_res.mme_mons) {
      if (m.valid()) impl_->sync_pool_ptr->free_mon(m);
      m = {};
    }
    impl_->static_pipe_sync_res.pipe_sobs = {};
    impl_->static_pipe_sync_res.valid = false;
  }
  impl_->hbl_transport_ptr.reset();
  impl_->sync_pool_ptr.reset();
  if (impl_->scal) {
    scal_destroy(impl_->scal);
    impl_->scal = nullptr;
  }
  // Unmap persistent pinned DMA staging buffer after SCAL teardown and before closing fd.
  impl_->dma_stage.reset();
  if (impl_->fd >= 0) {
    hlthunk_close(impl_->fd);
    impl_->fd = -1;
  }
}

const DeviceProps& Device::props() const { return impl_->props; }

void Device::mem_get_info(uint64_t& free_bytes, uint64_t& total_bytes) const {
  scal_memory_pool_info pinfo{};
  const int rc = scal_pool_get_info(impl_->pool_hbm, &pinfo);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_pool_get_info(global_hbm)", rc);
  }
  free_bytes = pinfo.freeSize;
  total_bytes = pinfo.totalSize;
}

Buffer Device::alloc_hbm(size_t bytes, size_t alignment) const {
  return impl_->alloc_from_pool(impl_->pool_hbm, bytes, alignment);
}

HostBuffer Device::alloc_host_pinned(size_t bytes) const {
  if (bytes == 0) return {};
  detail::ScopedNumaPreferred numa_guard(impl_->props.numa_node);
  constexpr size_t kPageAlign = 4096u;
  constexpr size_t kHugeAlign = 2ull * 1024ull * 1024ull;
  const bool use_huge = (bytes >= kHugeAlign);
  const size_t align = use_huge ? kHugeAlign : kPageAlign;
  if (bytes > std::numeric_limits<size_t>::max() - (align - 1u)) {
    throw std::bad_alloc();
  }
  const size_t alloc_bytes = align_up(bytes, align);
  void* ptr = std::aligned_alloc(align, alloc_bytes);
  if (!ptr) {
    throw std::bad_alloc();
  }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (use_huge) {
    (void)::madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
  }
#endif
  std::memset(ptr, 0, alloc_bytes);
  uint64_t dev_va = hlthunk_host_memory_map(impl_->fd, ptr, 0, alloc_bytes);
  if (dev_va == 0) {
    const int err = errno;
    std::free(ptr);
    throw std::runtime_error("hlthunk_host_memory_map failed (errno=" +
                             std::to_string(err) + ")");
  }
  HostBuffer buf;
  buf.fd_ = impl_->fd;
  buf.host_ptr = ptr;
  buf.dev_addr = dev_va;
  buf.size = bytes;
  return buf;
}

HostMapping Device::register_host_memory(void* host_ptr, size_t bytes) const {
  if (bytes == 0) return {};
  if (!host_ptr) {
    throw std::invalid_argument("Device::register_host_memory: host_ptr is null");
  }
  constexpr uintptr_t kPageMask = uintptr_t{4096u} - 1u;
  const uintptr_t raw = reinterpret_cast<uintptr_t>(host_ptr);
  const uintptr_t aligned_base = raw & ~kPageMask;
  const size_t lead = static_cast<size_t>(raw - aligned_base);
  if (bytes > std::numeric_limits<size_t>::max() - lead) {
    throw std::invalid_argument("Device::register_host_memory: size overflow");
  }
  const size_t span = lead + bytes;
  if (span > std::numeric_limits<size_t>::max() - 4095u) {
    throw std::invalid_argument("Device::register_host_memory: aligned size overflow");
  }
  const size_t map_bytes = align_up(span, 4096u);
  const uint64_t base_va = hlthunk_host_memory_map(
      impl_->fd, reinterpret_cast<void*>(aligned_base), 0, map_bytes);
  if (base_va == 0) {
    const int err = errno;
    throw std::runtime_error(
        "Device::register_host_memory: hlthunk_host_memory_map failed (errno=" +
        std::to_string(err) + ")");
  }
  HostMapping mapping;
  mapping.fd_ = impl_->fd;
  mapping.host_ptr = host_ptr;
  mapping.dev_addr = base_va + lead;
  mapping.size = bytes;
  mapping.unmap_dev_addr_ = base_va;
  return mapping;
}

SramArena Device::sram_arena() const {
  return SramArena(impl_->props.sram_base, impl_->props.sram_size);
}

Stream Device::create_stream(StreamKind kind, uint32_t index) const {
  return Stream(*this, kind, index);
}

void Device::copy_h2d(uint64_t dst_dev, const void* src_host,
                      size_t bytes) const {
  if (bytes == 0) return;
  if (bytes <= Impl::kPersistentDmaStageBytes) {
    std::lock_guard<std::mutex> lk(impl_->dma_mu);
    HostBuffer& stage = impl_->get_dma_stage(*this);
    std::memcpy(stage.host_ptr, src_host, bytes);
    Stream& tx = impl_->get_sys_tx(*this);
    tx.copy_h2d(dst_dev, stage.dev_addr, bytes);
    tx.sync();
    return;
  }
  auto stage = alloc_host_pinned(bytes);
  std::memcpy(stage.host_ptr, src_host, bytes);
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  Stream& tx = impl_->get_sys_tx(*this);
  tx.copy_h2d(dst_dev, stage.dev_addr, bytes);
  tx.sync();
}

void Device::copy_d2h(void* dst_host, uint64_t src_dev, size_t bytes) const {
  if (bytes == 0) return;
  if (bytes <= Impl::kPersistentDmaStageBytes) {
    std::lock_guard<std::mutex> lk(impl_->dma_mu);
    HostBuffer& stage = impl_->get_dma_stage(*this);
    Stream& rx = impl_->get_sys_rx(*this);
    rx.copy_d2h(stage.dev_addr, src_dev, bytes);
    rx.sync();
    std::memcpy(dst_host, stage.host_ptr, bytes);
    return;
  }
  auto stage = alloc_host_pinned(bytes);
  {
    std::lock_guard<std::mutex> lk(impl_->dma_mu);
    Stream& rx = impl_->get_sys_rx(*this);
    rx.copy_d2h(stage.dev_addr, src_dev, bytes);
    rx.sync();
  }
  std::memcpy(dst_host, stage.host_ptr, bytes);
}

void Device::copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes) const {
  if (bytes == 0) return;
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  Stream& tx = impl_->get_sys_tx(*this);
  tx.copy_d2d(dst_dev, src_dev, bytes);
  tx.sync();
}

void Device::memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes) const {
  if (bytes == 0) return;
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  Stream& tx = impl_->get_sys_tx(*this);
  tx.memset_u32(dst_dev, value, bytes);
  tx.sync();
}

}  // namespace gaudirt
