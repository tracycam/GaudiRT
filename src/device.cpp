// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/device.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
#include "l0_internal_bridge.hpp"

namespace gaudirt {

namespace {

[[noreturn]] void throw_rc(const char* what, int rc) {
  throw std::runtime_error(std::string(what) + " failed (rc=" +
                           std::to_string(rc) + ")");
}

void release_lifetime_ref(std::shared_ptr<detail::DeviceLifetimeState>& lt,
                          bool& tracked,
                          detail::DeviceResourceKind kind) noexcept {
  if (tracked && lt) {
    lt->release_external(kind);
    tracked = false;
  }
  lt.reset();
}

void validate_memset_u32_args(uint64_t dst_dev, size_t bytes, const char* what) {
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_dev, bytes, what);
  if ((bytes & 3u) != 0u || (dst_dev & 3u) != 0u) {
    throw std::invalid_argument(
        std::string(what) + ": dst_dev and bytes must be 4-byte aligned for 32-bit memset");
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Buffer (RAII SCAL buffer handle — zero scal.h exposure in public header)
// -----------------------------------------------------------------------------
Buffer::Buffer() noexcept = default;

Buffer::Buffer(Buffer&& other) noexcept
    : dev_addr(std::exchange(other.dev_addr, 0)),
      core_addr(std::exchange(other.core_addr, 0)),
      host_ptr(std::exchange(other.host_ptr, nullptr)),
      size(std::exchange(other.size, 0)),
      handle_(std::exchange(other.handle_, nullptr)),
      device_uid_(std::exchange(other.device_uid_, 0)),
      tracked_external_(std::exchange(other.tracked_external_, false)),
      lifetime_(std::move(other.lifetime_)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    reset();
    dev_addr = std::exchange(other.dev_addr, 0);
    core_addr = std::exchange(other.core_addr, 0);
    host_ptr = std::exchange(other.host_ptr, nullptr);
    size = std::exchange(other.size, 0);
    handle_ = std::exchange(other.handle_, nullptr);
    device_uid_ = std::exchange(other.device_uid_, 0);
    tracked_external_ = std::exchange(other.tracked_external_, false);
    lifetime_ = std::move(other.lifetime_);
  }
  return *this;
}

Buffer::~Buffer() noexcept { reset(); }

namespace {

struct HostBufRetireNode final : RetireNode {
  void* host_ptr = nullptr;
  std::atomic<size_t>* unconfirmed_counter = nullptr;

  static void reclaim_fn(RetireNode* base, bool hw_stopped) noexcept {
    auto* self = static_cast<HostBufRetireNode*>(base);
    if (self->host_ptr) {
      if (hw_stopped) {
        std::free(self->host_ptr);
      } else if (self->unconfirmed_counter) {
        self->unconfirmed_counter->fetch_add(1u, std::memory_order_relaxed);
      }
    }
    delete self;
  }

  explicit HostBufRetireNode(void* p = nullptr,
                               std::atomic<size_t>* unconf = nullptr) noexcept
      : host_ptr(p), unconfirmed_counter(unconf) {
    reclaim = &reclaim_fn;
  }
};

}  // namespace

void Buffer::reset() noexcept {
  if (handle_) {
    const auto life = lifetime_ ? lifetime_->life() : DeviceLifeState::Open;
    const bool scal_gone =
        lifetime_ && lifetime_->scal_destroyed.load(std::memory_order_acquire);
    const bool can_free =
        !scal_gone &&
        (life == DeviceLifeState::Open || life == DeviceLifeState::Closing);
    if (can_free) {
      const int rc = scal_free_buffer(static_cast<scal_buffer_handle_t>(handle_));
      if (rc != SCAL_SUCCESS && lifetime_) {
        lifetime_->mark_faulted();
      }
    } else if (tracked_external_) {
      std::fprintf(stderr,
                   "[GaudiRT FATAL] ~Buffer(uid=%llu, addr=0x%llx, size=%zu) outlived "
                   "owning Device; skipping scal_free_buffer to prevent UAF\n",
                   static_cast<unsigned long long>(device_uid_),
                   static_cast<unsigned long long>(dev_addr), size);
    }
    handle_ = nullptr;
  }
  release_lifetime_ref(lifetime_, tracked_external_, detail::DeviceResourceKind::Buffer);
  dev_addr = 0;
  core_addr = 0;
  host_ptr = nullptr;
  size = 0;
  device_uid_ = 0;
}

// -----------------------------------------------------------------------------
// HostBuffer (RAII pinned host memory mapped into device VA space)
// -----------------------------------------------------------------------------
HostBuffer::HostBuffer() noexcept = default;

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : host_ptr(std::exchange(other.host_ptr, nullptr)),
      dev_addr(std::exchange(other.dev_addr, 0)),
      size(std::exchange(other.size, 0)),
      fd_(std::exchange(other.fd_, -1)),
      device_uid_(std::exchange(other.device_uid_, 0)),
      tracked_external_(std::exchange(other.tracked_external_, false)),
      retire_node_(std::exchange(other.retire_node_, nullptr)),
      lifetime_(std::move(other.lifetime_)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    host_ptr = std::exchange(other.host_ptr, nullptr);
    dev_addr = std::exchange(other.dev_addr, 0);
    size = std::exchange(other.size, 0);
    fd_ = std::exchange(other.fd_, -1);
    device_uid_ = std::exchange(other.device_uid_, 0);
    tracked_external_ = std::exchange(other.tracked_external_, false);
    retire_node_ = std::exchange(other.retire_node_, nullptr);
    lifetime_ = std::move(other.lifetime_);
  }
  return *this;
}

HostBuffer::~HostBuffer() noexcept { reset(); }

void HostBuffer::reset() noexcept {
  auto* rnode = static_cast<HostBufRetireNode*>(std::exchange(retire_node_, nullptr));
  const auto life = lifetime_ ? lifetime_->life() : DeviceLifeState::Open;
  bool free_host_now = false;
  if (fd_ >= 0 && dev_addr != 0) {
    const bool fd_gone =
        lifetime_ && lifetime_->fd_closed.load(std::memory_order_acquire);
    const bool can_unmap =
        !fd_gone &&
        (life == DeviceLifeState::Open || life == DeviceLifeState::Closing);
    if (can_unmap) {
      const int rc = hlthunk_memory_unmap(fd_, dev_addr);
      if (rc == 0) {
        free_host_now = true;
      } else {
        // Cannot prove PMMU unmapped; mark Device faulted and defer free until Closed.
        if (lifetime_) lifetime_->mark_faulted();
        if (rnode && host_ptr && lifetime_) {
          rnode->host_ptr = host_ptr;
          rnode->unconfirmed_counter = &lifetime_->unconfirmed_host_buffers;
          lifetime_->retired_host_buffers.fetch_add(1u, std::memory_order_relaxed);
          lifetime_->retire_list.push(rnode);
          rnode = nullptr;
        }
      }
    } else if (life == DeviceLifeState::Closed) {
      if (tracked_external_) {
        std::fprintf(stderr,
                     "[GaudiRT FATAL] ~HostBuffer(uid=%llu, dev_addr=0x%llx, size=%zu) outlived "
                     "owning Device; skipping hlthunk_memory_unmap\n",
                     static_cast<unsigned long long>(device_uid_),
                     static_cast<unsigned long long>(dev_addr), size);
      }
      // hlthunk_close(fd) == 0 confirmed hardware stopped; safe to free CPU backing store.
      free_host_now = true;
    } else {
      // ClosedUnconfirmed (or Closing with tracked_external_): never free host_ptr.
      if (tracked_external_) {
        std::fprintf(stderr,
                     "[GaudiRT FATAL] ~HostBuffer(uid=%llu, dev_addr=0x%llx, size=%zu) outlived "
                     "owning Device; skipping hlthunk_memory_unmap and free to prevent DMA UAF\n",
                     static_cast<unsigned long long>(device_uid_),
                     static_cast<unsigned long long>(dev_addr), size);
      }
      if (host_ptr && lifetime_) {
        lifetime_->unconfirmed_host_buffers.fetch_add(1u, std::memory_order_relaxed);
      }
    }
  } else {
    free_host_now = true;
  }
  if (free_host_now && host_ptr) {
    std::free(host_ptr);
  }
  delete rnode;
  release_lifetime_ref(lifetime_, tracked_external_, detail::DeviceResourceKind::HostBuffer);
  fd_ = -1;
  host_ptr = nullptr;
  dev_addr = 0;
  size = 0;
  device_uid_ = 0;
}

// -----------------------------------------------------------------------------
// HostMapping (Non-owning RAII PMMU mapping of caller-owned host memory)
// -----------------------------------------------------------------------------
HostMapping::HostMapping() noexcept = default;

HostMapping::HostMapping(HostMapping&& other) noexcept
    : host_ptr(std::exchange(other.host_ptr, nullptr)),
      dev_addr(std::exchange(other.dev_addr, 0)),
      size(std::exchange(other.size, 0)),
      fd_(std::exchange(other.fd_, -1)),
      unmap_dev_addr_(std::exchange(other.unmap_dev_addr_, 0)),
      device_uid_(std::exchange(other.device_uid_, 0)),
      tracked_external_(std::exchange(other.tracked_external_, false)),
      lifetime_(std::move(other.lifetime_)) {}

HostMapping& HostMapping::operator=(HostMapping&& other) noexcept {
  if (this != &other) {
    reset();
    host_ptr = std::exchange(other.host_ptr, nullptr);
    dev_addr = std::exchange(other.dev_addr, 0);
    size = std::exchange(other.size, 0);
    fd_ = std::exchange(other.fd_, -1);
    unmap_dev_addr_ = std::exchange(other.unmap_dev_addr_, 0);
    device_uid_ = std::exchange(other.device_uid_, 0);
    tracked_external_ = std::exchange(other.tracked_external_, false);
    lifetime_ = std::move(other.lifetime_);
  }
  return *this;
}

HostMapping::~HostMapping() noexcept { reset(); }

void HostMapping::reset() noexcept {
  if (fd_ >= 0 && unmap_dev_addr_ != 0) {
    const auto life = lifetime_ ? lifetime_->life() : DeviceLifeState::Open;
    const bool fd_gone =
        lifetime_ && lifetime_->fd_closed.load(std::memory_order_acquire);
    const bool can_unmap =
        !fd_gone &&
        (life == DeviceLifeState::Open || life == DeviceLifeState::Closing);
    if (can_unmap) {
      const int rc = hlthunk_memory_unmap(fd_, unmap_dev_addr_);
      if (rc != 0 && lifetime_) {
        lifetime_->mark_faulted();
      }
    } else if (tracked_external_) {
      std::fprintf(stderr,
                   "[GaudiRT FATAL] ~HostMapping(uid=%llu, dev_addr=0x%llx, size=%zu) outlived "
                   "owning Device; skipping hlthunk_memory_unmap to prevent fd-reuse hazard\n",
                   static_cast<unsigned long long>(device_uid_),
                   static_cast<unsigned long long>(unmap_dev_addr_), size);
    }
  }
  release_lifetime_ref(lifetime_, tracked_external_, detail::DeviceResourceKind::HostMapping);
  fd_ = -1;
  host_ptr = nullptr;
  dev_addr = 0;
  size = 0;
  unmap_dev_addr_ = 0;
  device_uid_ = 0;
}

// -----------------------------------------------------------------------------
// Device::Impl
// -----------------------------------------------------------------------------
detail::SyncPool& Device::Impl::sync_pool() const {
  std::lock_guard<std::mutex> lk(sync_pool_mu);
  if (!sync_pool_ptr) {
    auto sp = std::make_unique<detail::SyncPool>();
    sp->init_from_scal(scal, device_uid);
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
  {
    std::lock_guard<std::mutex> lk(static_cq.mu);
    if (static_cq.zero_pred_line_buf) {
      return static_cq.zero_pred_line_buf.dev_addr;
    }
  }
  // Allocate and upload strictly outside `static_cq.mu` so blocking PDMA sync never
  // stalls concurrent compute dispatch (internal.hpp contract).
  Buffer buf = alloc_from_pool(pool_hbm, 256u, 256u, /*track_external=*/false);
  std::array<uint8_t, 256u> zeros{};
  copy_h2d_with_dst_quarantine(dev, buf, zeros.data(), zeros.size());
  Buffer discard;
  uint64_t addr = 0;
  {
    std::lock_guard<std::mutex> lk(static_cq.mu);
    if (!static_cq.zero_pred_line_buf) {
      static_cq.zero_pred_line_buf = std::move(buf);
    } else {
      discard = std::move(buf);
    }
    addr = static_cq.zero_pred_line_buf.dev_addr;
  }
  // `discard` frees outside `static_cq.mu` if another thread raced and published first.
  return addr;
}

detail::SobRef Device::Impl::static_seg_done_sob() const {
  std::lock_guard<std::mutex> lk(static_cq.mu);
  if (!static_cq.done_sob.valid()) {
    static_cq.done_sob = sync_pool().alloc_sob(detail::SyncDomain::ComputeDcore0, 1u);
  }
  return static_cq.done_sob;
}

const Device::Impl::StaticPipeSync& Device::Impl::static_pipe_sync_locked() const {
  if (!static_cq.pipe_sync.valid) {
    auto& sp = sync_pool();
    StaticPipeSync res{};
    constexpr uint32_t kNumPipeSobs = StaticPipeSync::kNumPipeSobs;
    struct Rollback {
      detail::SyncPool* pool = nullptr;
      StaticPipeSync* res = nullptr;
      bool armed = true;
      ~Rollback() noexcept {
        if (!armed || !pool || !res) return;
        try {
          if (res->pipe_sobs.valid()) {
            pool->free_sob(res->pipe_sobs, kNumPipeSobs);
          }
          for (const auto& m : res->tpc_mons) {
            if (m.valid()) pool->free_mon(m);
          }
          for (const auto& m : res->mme_mons) {
            if (m.valid()) pool->free_mon(m);
          }
        } catch (...) {
        }
      }
    } guard{&sp, &res, /*armed=*/true};

    res.pipe_sobs = sp.alloc_sob(detail::SyncDomain::ComputeDcore0, kNumPipeSobs);
    if ((res.pipe_sobs.so_idx >> 11) != ((res.pipe_sobs.so_idx + kNumPipeSobs - 1u) >> 11)) {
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
    static_cq.pipe_sync = res;
    guard.armed = false;
  }
  return static_cq.pipe_sync;
}

const Device::Impl::StaticPipeSync& Device::Impl::static_pipe_sync() const {
  std::lock_guard<std::mutex> lk(static_cq.mu);
  return static_pipe_sync_locked();
}

void Device::Impl::static_cq_note_completed(int owner_slot,
                                            uint64_t completed_target) const noexcept {
  if (owner_slot < 0) return;
  std::lock_guard<std::mutex> lk(static_cq.mu);
  static_cq.arbiter.note_stream_completed(owner_slot, completed_target);
}

void Device::Impl::static_cq_mark_faulted_if_owner(int owner_slot) const noexcept {
  if (owner_slot < 0) return;
  std::lock_guard<std::mutex> lk(static_cq.mu);
  static_cq.arbiter.mark_faulted_if_owner(owner_slot);
}

bool Device::Impl::is_open() const noexcept {
  return lifetime && lifetime->is_open();
}

Buffer Device::Impl::alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                                     size_t alignment, bool track_external) const {
  if (!detail::is_power_of_two_u64(alignment)) {
    throw std::invalid_argument(
        "alloc_from_pool: alignment must be a non-zero power of two (got " +
        std::to_string(alignment) + ")");
  }
  if (bytes == 0u) return {};
  detail::DeviceLease lease(
      lifetime,
      track_external ? detail::DeviceResourceKind::Buffer
                     : detail::DeviceResourceKind::ActiveOp,
      "Device::alloc");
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
  BufferAccess::set(buf, h, device_uid, track_external,
                    track_external ? lease.release() : lifetime);
  buf.dev_addr = info.device_address;
  buf.core_addr = info.core_address;
  buf.host_ptr = info.host_address;
  buf.size = bytes;
  return buf;
}

Buffer Device::Impl::alloc_from_pool_within_4g(scal_pool_handle_t pool, size_t bytes,
                                               size_t alignment, bool track_external) const {
  if (!detail::is_power_of_two_u64(alignment)) {
    throw std::invalid_argument(
        "alloc_from_pool_within_4g: alignment must be a non-zero power of two");
  }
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
    Buffer buf = alloc_from_pool(pool, bytes, alignment, track_external);
    if (detail::same_4g_window(buf.dev_addr, buf.size)) {
      return buf;
    }
    held.push_back(std::move(buf));
  }
  throw std::runtime_error(
      "alloc_from_pool_within_4g: failed to allocate " + std::to_string(bytes) +
      " B within a single 4 GiB VA window after " + std::to_string(kMaxRetries) + " retries");
}

Buffer Device::Impl::alloc_hbm_within_4g(size_t bytes, size_t alignment,
                                         bool track_external) const {
  return alloc_from_pool_within_4g(pool_hbm, bytes, alignment, track_external);
}

TpcCodeAlloc::~TpcCodeAlloc() noexcept {
  if (dedup_id != 0ull) {
    if (auto tbl = dedup_table.lock()) {
      tbl->erase(dedup_hash, dedup_id);
    }
  }
  const bool faulted = lifetime && lifetime->is_faulted();
  if (in_sram) {
    // Quarantine SRAM slice if Device entered fail-stop so in-flight PDMA/TPC never aliases.
    if (sram_pool && dev_addr != 0ull && !faulted) {
      sram_pool->free(dev_addr, size);
    }
    return;
  }
  if (sram_pool && spill_recorded && size > 0u) {
    sram_pool->release_hbm_spill(size);
  }
  if (hbm_buf && faulted) {
    BufferAccess::release_without_free(hbm_buf);
    lifetime->retired_buffers.fetch_add(1u, std::memory_order_relaxed);
  }
}

std::shared_ptr<TpcCodeAlloc> Device::Impl::load_or_get_tpc_code(
    const Device& dev, std::vector<uint8_t> padded) const {
  const uint64_t hash = detail::hash_tpc_code_bytes(padded.data(), padded.size());
  if (code_dedup) {
    if (auto hit = code_dedup->find_live(hash, padded.data(), padded.size())) {
      return hit;
    }
  }

  auto alloc = std::make_shared<TpcCodeAlloc>();
  alloc->size = padded.size();
  alloc->sram_pool = sram_code_pool;
  alloc->lifetime = lifetime;

  const uint64_t sram_addr =
      sram_code_pool ? sram_code_pool->try_alloc(padded.size()) : 0ull;
  if (sram_addr != 0ull) {
    alloc->dev_addr = sram_addr;
    alloc->in_sram = true;
  } else {
    alloc->hbm_buf =
        alloc_hbm_within_4g(padded.size(), detail::kSramCodePoolAlign, /*track_external=*/false);
    alloc->dev_addr = alloc->hbm_buf.dev_addr;
    alloc->in_sram = false;
    if (sram_code_pool) {
      sram_code_pool->record_hbm_spill(padded.size());
      alloc->spill_recorded = true;
    }
  }

  // On DMA fault, `alloc` is never published to `code_dedup`, and `~TpcCodeAlloc()`
  // atomically quarantines either the SRAM slice or the fallback HBM Buffer.
  dev.copy_h2d(alloc->dev_addr, padded.data(), padded.size());

  if (!code_dedup) return alloc;
  return code_dedup->publish_or_get(
      hash, std::move(padded), alloc,
      [&](uint64_t id) noexcept {
        alloc->dedup_table = code_dedup;
        alloc->dedup_hash = hash;
        alloc->dedup_id = id;
      });
}

Buffer Device::Impl::alloc_hbm_shared(size_t bytes, size_t alignment,
                                      bool track_external) const {
  return alloc_from_pool_within_4g(pool_hbm_shared, bytes, alignment, track_external);
}

Buffer Device::Impl::alloc_host_shared(size_t bytes, size_t alignment,
                                       bool track_external) const {
  return alloc_from_pool_within_4g(pool_host_shared, bytes, alignment, track_external);
}

uint64_t Device::Impl::acquire_stream_slot(int slot, const char* name) const {
  return queue_slots.acquire(slot, name);
}

std::pair<int, uint64_t> Device::Impl::acquire_first_free_comm_slot() const {
  uint64_t tok = 0u;
  const int slot = queue_slots.acquire_first_free(
      6, 6 + static_cast<int>(kMaxCommStreamsPerDevice) - 1, "scaleout_send", &tok);
  return {slot, tok};
}

bool Device::Impl::release_stream_slot(int slot, uint64_t token) const noexcept {
  return queue_slots.release_clean(slot, token);
}

void Device::Impl::fault_stream_slot(int slot) const noexcept {
  queue_slots.mark_faulted(slot);
}

void Device::Impl::retire_buffer_unchecked(Buffer& buf) const noexcept {
  if (!buf) return;
  BufferAccess::release_without_free(buf);
  if (lifetime) {
    lifetime->retired_buffers.fetch_add(1u, std::memory_order_relaxed);
  }
}

void Device::Impl::retire_host_buffer_unchecked(HostBuffer& buf) const noexcept {
  if (!buf) return;
  RetireNode* raw_node = nullptr;
  void* p = HostBufferAccess::release_raw_host_ptr_without_unmap(buf, &raw_node);
  auto* rnode = static_cast<HostBufRetireNode*>(raw_node);
  if (!p) {
    delete rnode;
    return;
  }
  if (!lifetime || lifetime->is_closed()) {
    std::free(p);
    delete rnode;
    return;
  }
  if (lifetime->is_close_unconfirmed()) {
    lifetime->unconfirmed_host_buffers.fetch_add(1u, std::memory_order_relaxed);
    delete rnode;
    return;
  }
  lifetime->retired_host_buffers.fetch_add(1u, std::memory_order_relaxed);
  if (rnode) {
    rnode->host_ptr = p;
    rnode->unconfirmed_counter = &lifetime->unconfirmed_host_buffers;
    lifetime->retire_list.push(rnode);
  } else {
    // Should never occur (alloc_host_pinned_internal always allocates rnode); never free early.
    lifetime->unconfirmed_host_buffers.fetch_add(1u, std::memory_order_relaxed);
  }
}

void Device::Impl::retire_host_mapping_unchecked(HostMapping& mapping) const noexcept {
  if (!mapping) return;
  HostMappingAccess::release_without_unmap(mapping);
  if (lifetime) {
    lifetime->retired_host_mappings.fetch_add(1u, std::memory_order_relaxed);
  }
}

void Device::Impl::copy_h2d_with_dst_quarantine(const Device& dev, Buffer& dst,
                                                const void* src_host,
                                                size_t bytes) const {
  try {
    dev.copy_h2d(dst.dev_addr, src_host, bytes);
  } catch (...) {
    if (dst && is_faulted()) {
      retire_buffer_unchecked(dst);
    }
    throw;
  }
}

void Device::Impl::memset_u32_with_dst_quarantine(const Device& dev, Buffer& dst,
                                                  uint32_t value,
                                                  size_t bytes) const {
  try {
    dev.memset_u32(dst.dev_addr, value, bytes);
  } catch (...) {
    if (dst && is_faulted()) {
      retire_buffer_unchecked(dst);
    }
    throw;
  }
}

Stream& Device::Impl::get_sys_tx(const Device& dev) const {
  if (!sys_tx) {
    sys_tx = std::make_unique<Stream>(StreamInternalAccess::create_internal(
        dev, StreamKind::DmaH2D, /*index=*/1, /*track_external=*/false));
  }
  return *sys_tx;
}

Stream& Device::Impl::get_sys_rx(const Device& dev) const {
  if (!sys_rx) {
    sys_rx = std::make_unique<Stream>(StreamInternalAccess::create_internal(
        dev, StreamKind::DmaD2H, /*index=*/1, /*track_external=*/false));
  }
  return *sys_rx;
}

HostBuffer& Device::Impl::get_dma_stage(const Device& dev) const {
  (void)dev;
  if (!dma_stage) {
    dma_stage = alloc_host_pinned_internal(kPersistentDmaStageBytes, /*track_external=*/false);
  }
  return dma_stage;
}

// -----------------------------------------------------------------------------
// Device
// -----------------------------------------------------------------------------
Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

namespace {

bool verify_arc_cond_fw_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  uint32_t hbm_off = 0u;
  ifs.seekg(0x20, std::ios::beg);
  ifs.read(reinterpret_cast<char*>(&hbm_off), sizeof(hbm_off));
  if (!ifs || hbm_off != 0x802Cu) return false;
  struct CapRecord {
    char magic[8];
    uint32_t version;
    uint32_t flags;
  } cap{};
  static_assert(sizeof(CapRecord) == 16u, "Unexpected CapRecord size");
  ifs.seekg(static_cast<std::streamoff>(hbm_off) + 0x5FF0, std::ios::beg);
  ifs.read(reinterpret_cast<char*>(&cap), sizeof(cap));
  if (!ifs) return false;
  return std::memcmp(cap.magic, "GRT_ARC1", 8) == 0 &&
         cap.version == 2u &&
         (cap.flags & 0x7u) == 0x7u;
}

bool detect_arc_cond_dispatch_fw() {
  const char* override_env = std::getenv("GAUDIRT_ARC_COND");
  const bool explicit_disable =
      (override_env != nullptr && std::strcmp(override_env, "0") == 0);
  const char* req_env = std::getenv("GAUDIRT_REQUIRE_ARC_COND");
  const bool required = (req_env != nullptr && std::strcmp(req_env, "1") == 0);

  const char* bin_dir = std::getenv("HABANA_SCAL_BIN_PATH");
  const std::string dir = (bin_dir != nullptr && bin_dir[0] != '\0')
                              ? std::string(bin_dir)
                              : std::string("/opt/habanalabs/engines_fw");
  const bool supported =
      verify_arc_cond_fw_file(dir + "/eng_tpc_cmpt.bin") &&
      verify_arc_cond_fw_file(dir + "/eng_mme_cmpt.bin");

  if (required && (!supported || explicit_disable)) {
    throw std::runtime_error(
        "GAUDIRT_REQUIRE_ARC_COND=1 set, but Engine ARC firmware in '" + dir +
        "' does not provide GRT_ARC1 v2 conditional dispatch (or GAUDIRT_ARC_COND=0)");
  }
  return supported && !explicit_disable;
}

}  // namespace

std::unique_ptr<Device> Device::open(uint32_t module_id) {
  static std::atomic<uint64_t> g_next_device_uid{1};
  auto impl = std::make_unique<Impl>();
  impl->device_uid = g_next_device_uid.fetch_add(1, std::memory_order_relaxed);
  impl->lifetime = std::make_shared<detail::DeviceLifetimeState>(impl->device_uid);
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

  // RAII guard ensures scal_destroy() and hlthunk_close() always run on any exception
  // thrown during post-scal_init setup (e.g. bad_alloc or cluster query failure).
  struct OpenCleanupGuard {
    Device::Impl* impl = nullptr;
    bool armed = true;
    ~OpenCleanupGuard() noexcept {
      if (!armed || !impl) return;
      if (impl->scal) {
        scal_destroy(impl->scal);
        impl->scal = nullptr;
      }
      if (impl->fd >= 0) {
        hlthunk_close(impl->fd);
        impl->fd = -1;
      }
    }
  } open_guard{impl.get(), true};

  impl->props.dram_base = hw_ip.dram_base_address;
  impl->props.dram_size = hw_ip.dram_size;
  impl->props.sram_base = hw_ip.sram_base_address;
  const uint32_t raw_sram_size = scal_get_sram_size(impl->scal);
  const detail::SramCodePoolPlan sram_plan =
      detail::compute_sram_code_pool_plan(impl->props.sram_base, raw_sram_size);
  impl->props.sram_size = sram_plan.data_sram_size;
  impl->props.sram_code_pool_size = sram_plan.code_size;
  impl->sram_code_pool =
      std::make_shared<detail::SramCodePool>(sram_plan.code_base, sram_plan.code_size);
  impl->code_dedup =
      std::make_shared<detail::TpcCodeDedupTable<TpcCodeAlloc>>();
  impl->props.tpc_mask = hw_ip.tpc_enabled_mask_ext;
  impl->props.arc_cond_dispatch = detect_arc_cond_dispatch_fw();

  if (scal_get_pool_handle_by_name(impl->scal, "global_hbm",
                                   &impl->pool_hbm) != SCAL_SUCCESS ||
      scal_get_pool_handle_by_name(impl->scal, "hbm_shared",
                                   &impl->pool_hbm_shared) != SCAL_SUCCESS ||
      scal_get_pool_handle_by_name(impl->scal, "host_shared",
                                   &impl->pool_host_shared) != SCAL_SUCCESS) {
    throw std::runtime_error("Failed to query SCAL memory pools");
  }

  auto query_cluster = [&](const char* name, uint32_t& eng, uint32_t& comp) {
    scal_cluster_handle_t cl = nullptr;
    const int qrc = scal_get_cluster_handle_by_name(impl->scal, name, &cl);
    if (qrc != SCAL_SUCCESS || !cl) {
      throw_rc((std::string("scal_get_cluster_handle_by_name(") + name + ")").c_str(), qrc);
    }
    scal_cluster_info_t info{};
    const int irc = scal_cluster_get_info(cl, &info);
    if (irc != SCAL_SUCCESS) {
      throw_rc((std::string("scal_cluster_get_info(") + name + ")").c_str(), irc);
    }
    eng = info.numEngines;
    comp = info.numCompletions;
  };

  uint32_t tpc_comp = 0, edma_comp = 0, rtr_comp = 0;
  query_cluster("compute_tpc", impl->props.num_tpc, tpc_comp);
  query_cluster("mme", impl->props.num_mme, impl->props.num_mme_completions);
  query_cluster("compute_edma", impl->props.num_edma, edma_comp);
  query_cluster("rotator", impl->props.num_rotator, rtr_comp);
  impl->props.barrier_target_all =
      impl->props.num_mme_completions + tpc_comp + edma_comp + rtr_comp;
  if (impl->props.num_tpc == 0u || impl->props.num_mme == 0u ||
      impl->props.num_edma == 0u || impl->props.barrier_target_all == 0u) {
    throw std::runtime_error("Device::open: invalid zero-engine SCAL cluster geometry");
  }

  auto dev = std::unique_ptr<Device>(new Device(std::move(impl)));
  open_guard.armed = false;
  return dev;
}

bool Device::Impl::teardown_locked() noexcept {
  // Destroy internal DMA and profiler observer streams before tearing down SCAL.
  sys_tx.reset();
  sys_rx.reset();
  detail::profiler_hw_teardown_streams(*this, is_faulted());
  // Re-read after obs_stream teardown in case draining pdma_tx2 latched a fault.
  const bool faulted = is_faulted();
  // Release sync objects and non-faulted persistent queue CCBs before scal_destroy()
  // only while the Device is still Healthy. Under fail-stop Faulted, defer freeing
  // all CCBs and zero_pred_line_buf until strictly after scal_destroy() + hlthunk_close().
  for (size_t qi = 0; qi < physical_queues.size(); ++qi) {
    auto& pq = physical_queues[qi];
    const bool slot_faulted =
        faulted || (queue_slots.state(static_cast<int>(qi)) == detail::QueueSlotState::Faulted);
    if (!slot_faulted && sync_pool_ptr) {
      try {
        if (pq.hw_long_mon.valid()) {
          sync_pool_ptr->free_mon(pq.hw_long_mon);
          pq.hw_long_mon = {};
        }
        if (pq.hw_gp_mon_d0.valid()) {
          sync_pool_ptr->free_mon(pq.hw_gp_mon_d0);
          pq.hw_gp_mon_d0 = {};
        }
        if (pq.comm_long_so.valid()) {
          sync_pool_ptr->free_sob(pq.comm_long_so, 8u);
          pq.comm_long_so = {};
        }
      } catch (...) {
      }
    }
    if (!slot_faulted) {
      pq.ccb_buf.reset();
    }
    pq.ccb_host = nullptr;
    pq.initialized = false;
  }
  if (!faulted) {
    static_cq.zero_pred_line_buf.reset();
    try {
      if (sync_pool_ptr && static_cq.done_sob.valid()) {
        sync_pool_ptr->free_sob(static_cq.done_sob, 1u);
        static_cq.done_sob = {};
      }
      if (sync_pool_ptr && static_cq.pipe_sync.valid) {
        sync_pool_ptr->free_sob(static_cq.pipe_sync.pipe_sobs,
                                Device::Impl::StaticPipeSync::kNumPipeSobs);
        for (auto& m : static_cq.pipe_sync.tpc_mons) {
          if (m.valid()) sync_pool_ptr->free_mon(m);
          m = {};
        }
        for (auto& m : static_cq.pipe_sync.mme_mons) {
          if (m.valid()) sync_pool_ptr->free_mon(m);
          m = {};
        }
        static_cq.pipe_sync.pipe_sobs = {};
        static_cq.pipe_sync.valid = false;
      }
    } catch (...) {
    }
  }
  static_cq.arbiter.reset();
  sync_pool_ptr.reset();
  if (scal) {
    if (lifetime) {
      lifetime->scal_destroyed.store(true, std::memory_order_release);
    }
    scal_destroy(scal);
    scal = nullptr;
  }
  // Tear down HblTransport strictly AFTER scal_destroy() (so scaleout_send ARC is halted
  // before QPs/USR_FIFOs/ibv_context close) and BEFORE hlthunk_close(fd) (core_fd valid).
  bool hbl_ok = true;
  if (hbl_transport_ptr) {
    hbl_ok = hbl_transport_ptr->close();
    hbl_transport_ptr.reset();
  }
  // Unmap persistent pinned DMA staging buffer before closing fd when Healthy;
  // retire it if Faulted so host_ptr is only freed after confirmed close.
  if (dma_stage) {
    if (!faulted && !is_faulted()) {
      dma_stage.reset();
    } else {
      retire_host_buffer_unchecked(dma_stage);
    }
  }
  detail::profiler_hw_unmap_pools(*this);
  bool fd_ok = true;
  if (fd >= 0) {
    if (lifetime) {
      lifetime->fd_closed.store(true, std::memory_order_release);
    }
    fd_ok = (hlthunk_close(fd) == 0);
    fd = -1;
  }
  const bool hw_stopped = hbl_ok && fd_ok;
  // Publish terminal life_state BEFORE clearing remaining Buffers or draining RetireList
  // so nested Buffer/HostBuffer destructors observe Closed vs ClosedUnconfirmed accurately.
  if (lifetime) {
    lifetime->life_state.store(
        static_cast<uint8_t>(hw_stopped ? DeviceLifeState::Closed
                                        : DeviceLifeState::ClosedUnconfirmed),
        std::memory_order_release);
  }
  for (auto& pq : physical_queues) {
    pq.ccb_buf.reset();
  }
  static_cq.zero_pred_line_buf.reset();
  profiler_hw.pred_snap_buf.reset();
  if (lifetime) {
    (void)lifetime->retire_list.drain(hw_stopped);
  }
  return hw_stopped;
}

void Device::Impl::close() {
  if (!lifetime) return;
  detail::finalize_device_close(*lifetime, [&]() noexcept { return teardown_locked(); });
}

bool Device::Impl::destroy_noexcept() noexcept {
  if (!lifetime) return true;
  return detail::finalize_device_destroy(*lifetime, [&]() noexcept { return teardown_locked(); });
}

Device::~Device() noexcept {
  if (!impl_) return;
  if (!impl_->destroy_noexcept()) {
    // External child handles are still alive; intentionally refrain from freeing Impl
    // so dangling child destructors never touch freed SCAL/fd state.
    (void)impl_.release();
  }
}

void Device::close() {
  if (impl_) impl_->close();
}

bool Device::is_open() const noexcept {
  return impl_ && impl_->is_open();
}

bool Device::is_faulted() const noexcept {
  return impl_ && impl_->is_faulted();
}

bool Device::is_close_unconfirmed() const noexcept {
  return impl_ && impl_->is_close_unconfirmed();
}

void Device::retire(Buffer&& buf) const {
  if (!buf) return;
  if (!impl_ || buf.device_uid() != impl_->device_uid) {
    throw std::invalid_argument("Device::retire(Buffer): handle belongs to a different Device");
  }
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::retire(Buffer)");
  impl_->retire_buffer_unchecked(buf);
}

void Device::retire(HostBuffer&& buf) const {
  if (!buf) return;
  if (!impl_ || buf.device_uid() != impl_->device_uid) {
    throw std::invalid_argument("Device::retire(HostBuffer): handle belongs to a different Device");
  }
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::retire(HostBuffer)");
  impl_->retire_host_buffer_unchecked(buf);
}

void Device::retire(HostMapping&& mapping) const {
  if (!mapping) return;
  if (!impl_ || mapping.device_uid() != impl_->device_uid) {
    throw std::invalid_argument("Device::retire(HostMapping): handle belongs to a different Device");
  }
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::retire(HostMapping)");
  impl_->retire_host_mapping_unchecked(mapping);
}

uint64_t Device::uid() const noexcept {
  return impl_ ? impl_->device_uid : 0ull;
}

const DeviceProps& Device::props() const { return impl_->props; }

SramCodePoolStats Device::sram_code_pool_stats() const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::sram_code_pool_stats");
  SramCodePoolStats st{};
  if (impl_->sram_code_pool) {
    const auto snap = impl_->sram_code_pool->snapshot();
    st.capacity_bytes = snap.capacity_bytes;
    st.used_bytes = snap.used_bytes;
    st.peak_bytes = snap.peak_bytes;
    st.live_hbm_spill_count = snap.live_hbm_spill_count;
    st.live_hbm_spill_bytes = snap.live_hbm_spill_bytes;
    st.total_hbm_spill_count = snap.total_hbm_spill_count;
    st.total_hbm_spill_bytes = snap.total_hbm_spill_bytes;
  }
  if (impl_->code_dedup) {
    const auto dsnap = impl_->code_dedup->snapshot();
    st.live_unique_kernels = dsnap.live_unique_kernels;
    st.dedup_hits = dsnap.dedup_hits;
  }
  return st;
}

void Device::mem_get_info(uint64_t& free_bytes, uint64_t& total_bytes) const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::mem_get_info");
  scal_memory_pool_info pinfo{};
  const int rc = scal_pool_get_info(impl_->pool_hbm, &pinfo);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_pool_get_info(global_hbm)", rc);
  }
  free_bytes = pinfo.freeSize;
  total_bytes = pinfo.totalSize;
}

Buffer Device::alloc_hbm(size_t bytes, size_t alignment) const {
  return impl_->alloc_from_pool(impl_->pool_hbm, bytes, alignment, /*track_external=*/true);
}

HostBuffer Device::Impl::alloc_host_pinned_internal(size_t bytes, bool track_external) const {
  if (bytes == 0u) return {};
  detail::DeviceLease lease(
      lifetime,
      track_external ? detail::DeviceResourceKind::HostBuffer
                     : detail::DeviceResourceKind::ActiveOp,
      "Device::alloc_host_pinned");
  detail::ScopedNumaPreferred numa_guard(props.numa_node);
  constexpr size_t kPageAlign = 4096u;
  constexpr size_t kHugeAlign = 2ull * 1024ull * 1024ull;
  const bool use_huge = (bytes >= kHugeAlign);
  const size_t align = use_huge ? kHugeAlign : kPageAlign;
  if (bytes > std::numeric_limits<size_t>::max() - (align - 1u)) {
    throw std::bad_alloc();
  }
  const size_t alloc_bytes = detail::checked_align_up_sz(bytes, align);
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
  std::unique_ptr<HostBufRetireNode> rnode;
  try {
    rnode = std::make_unique<HostBufRetireNode>(ptr);
  } catch (...) {
    std::free(ptr);
    throw;
  }
  const uint64_t dev_va = hlthunk_host_memory_map(fd, ptr, 0, alloc_bytes);
  if (dev_va == 0) {
    const int err = errno;
    std::free(ptr);
    throw std::runtime_error("hlthunk_host_memory_map failed (errno=" +
                             std::to_string(err) + ")");
  }
  HostBuffer buf;
  buf.fd_ = fd;
  buf.host_ptr = ptr;
  buf.dev_addr = dev_va;
  buf.size = bytes;
  buf.device_uid_ = device_uid;
  buf.tracked_external_ = track_external;
  buf.retire_node_ = rnode.release();
  buf.lifetime_ = track_external ? lease.release() : lifetime;
  return buf;
}

HostBuffer Device::alloc_host_pinned(size_t bytes) const {
  return impl_->alloc_host_pinned_internal(bytes, /*track_external=*/true);
}

HostMapping Device::register_host_memory(void* host_ptr, size_t bytes) const {
  if (bytes == 0u) return {};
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
  const size_t map_bytes = detail::checked_align_up_sz(span, 4096u);
  detail::DeviceLease lease(impl_->lifetime, detail::DeviceResourceKind::HostMapping,
                            "Device::register_host_memory");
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
  mapping.device_uid_ = impl_->device_uid;
  mapping.tracked_external_ = true;
  mapping.lifetime_ = lease.release();
  return mapping;
}

SramArena Device::sram_arena() const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::sram_arena");
  return SramArena(impl_->props.sram_base, impl_->props.sram_size, impl_->device_uid);
}

Stream Device::create_stream(StreamKind kind, uint32_t index) const {
  return Stream(*this, kind, index);
}

void Device::copy_h2d(uint64_t dst_dev, const void* src_host,
                      size_t bytes) const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::copy_h2d");
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_dev, bytes, "Device::copy_h2d(dst)");
  detail::validate_host_ptr(src_host, bytes, "Device::copy_h2d(src)");
  if (impl_->is_faulted()) {
    throw std::runtime_error(
        "Device::copy_h2d: Device is permanently faulted (fail-stop); retire buffers and close");
  }
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  HostBuffer& stage = impl_->get_dma_stage(*this);
  const auto* src_p = static_cast<const uint8_t*>(src_host);
  auto* stage_p = static_cast<uint8_t*>(stage.host_ptr);
  impl_->run_sys_dma_staged_locked(*this, /*is_tx=*/true, stage, [&](Stream& tx) {
    if (bytes <= Impl::kPersistentDmaStageChunkBytes) {
      std::memcpy(stage_p, src_p, bytes);
      tx.copy_h2d(dst_dev, stage.dev_addr, bytes);
      return;
    }
    Event slot_ev[2];
    size_t off = 0u;
    size_t slot = 0u;
    while (off < bytes) {
      const size_t chunk = std::min(bytes - off, Impl::kPersistentDmaStageChunkBytes);
      if (slot_ev[slot].valid()) {
        slot_ev[slot].sync();
      }
      const size_t slot_off = slot * Impl::kPersistentDmaStageChunkBytes;
      std::memcpy(stage_p + slot_off, src_p + off, chunk);
      tx.copy_h2d(dst_dev + off, stage.dev_addr + slot_off, chunk);
      off += chunk;
      if (off < bytes) {
        slot_ev[slot] = tx.record();
      }
      slot ^= 1u;
    }
  });
}

void Device::copy_d2h(void* dst_host, uint64_t src_dev, size_t bytes) const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::copy_d2h");
  if (bytes == 0u) return;
  detail::validate_host_ptr(dst_host, bytes, "Device::copy_d2h(dst)");
  detail::validate_dma_range(src_dev, bytes, "Device::copy_d2h(src)");
  if (impl_->is_faulted()) {
    throw std::runtime_error(
        "Device::copy_d2h: Device is permanently faulted (fail-stop); retire buffers and close");
  }
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  HostBuffer& stage = impl_->get_dma_stage(*this);
  auto* dst_p = static_cast<uint8_t*>(dst_host);
  const auto* stage_p = static_cast<const uint8_t*>(stage.host_ptr);
  size_t last_slot = 0u;
  size_t last_off = 0u;
  size_t last_len = 0u;
  impl_->run_sys_dma_staged_locked(*this, /*is_tx=*/false, stage, [&](Stream& rx) {
    if (bytes <= Impl::kPersistentDmaStageChunkBytes) {
      rx.copy_d2h(stage.dev_addr, src_dev, bytes);
      last_slot = 0u;
      last_off = 0u;
      last_len = bytes;
      return;
    }
    Event prev_ev;
    size_t prev_slot = 0u;
    size_t prev_off = 0u;
    size_t prev_len = 0u;
    size_t off = 0u;
    size_t slot = 0u;
    while (off < bytes) {
      const size_t chunk = std::min(bytes - off, Impl::kPersistentDmaStageChunkBytes);
      const size_t slot_off = slot * Impl::kPersistentDmaStageChunkBytes;
      rx.copy_d2h(stage.dev_addr + slot_off, src_dev + off, chunk);
      const size_t next_off = off + chunk;
      Event cur_ev;
      if (next_off < bytes) {
        cur_ev = rx.record();
      }
      if (prev_ev.valid()) {
        prev_ev.sync();
        std::memcpy(dst_p + prev_off,
                    stage_p + prev_slot * Impl::kPersistentDmaStageChunkBytes,
                    prev_len);
      }
      prev_ev = std::move(cur_ev);
      prev_slot = slot;
      prev_off = off;
      prev_len = chunk;
      off = next_off;
      slot ^= 1u;
    }
    last_slot = prev_slot;
    last_off = prev_off;
    last_len = prev_len;
  });
  if (last_len > 0u) {
    std::memcpy(dst_p + last_off,
                stage_p + last_slot * Impl::kPersistentDmaStageChunkBytes,
                last_len);
  }
}

void Device::copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes) const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::copy_d2d");
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_dev, bytes, "Device::copy_d2d(dst)");
  detail::validate_dma_range(src_dev, bytes, "Device::copy_d2d(src)");
  HostBuffer no_stage;
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  impl_->run_sys_dma_staged_locked(*this, /*is_tx=*/true, no_stage, [&](Stream& tx) {
    tx.copy_d2d(dst_dev, src_dev, bytes);
  });
}

void Device::memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes) const {
  detail::DeviceLease op_guard(
      impl_->lifetime, detail::DeviceResourceKind::ActiveOp, "Device::memset_u32");
  if (bytes == 0u) return;
  validate_memset_u32_args(dst_dev, bytes, "Device::memset_u32");
  HostBuffer no_stage;
  std::lock_guard<std::mutex> lk(impl_->dma_mu);
  impl_->run_sys_dma_staged_locked(*this, /*is_tx=*/true, no_stage, [&](Stream& tx) {
    tx.memset_u32(dst_dev, value, bytes);
  });
}

namespace detail {

void device_detach_external_buffer(Buffer& buf) noexcept {
  BufferAccess::detach_external(buf);
}
void device_detach_external_host_buffer(HostBuffer& buf) noexcept {
  HostBufferAccess::detach_external(buf);
}
void device_detach_external_host_mapping(HostMapping& mapping) noexcept {
  HostMappingAccess::detach_external(mapping);
}
void device_mark_faulted(const Device& dev) noexcept {
  dev.impl().mark_faulted();
}

}  // namespace detail

}  // namespace gaudirt
