// SPDX-License-Identifier: Apache-2.0
// Single-source L3a Shared Native Execution Runtime implementation (libgaudirt_c.so).
// Owns ref-counted Device/Stream/KernelCache/SramArena contexts, async-deferred HBM buffers,
// external host owner pinning, exclusive address-range leases, and composable outer GraphExec
// capture & hot-patched replay. Zero Python, zero Torch, zero vendor headers.
#include "gaudirt/c_api.h"
#include "gaudirt/c_interop.hpp"
#include "gaudirt/comm.hpp"
#include "gaudirt/profiler.hpp"
#include "c_api/gaudirt_c_internal.hpp"
#include "l0_internal_bridge.hpp"
#include "runtime_guards.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_last_error;
std::atomic<uint64_t> g_next_context_id{1ull};
std::atomic<uint64_t> g_next_capture_id{1ull};

constexpr size_t kMaxInflightSubmissions = 512u;
constexpr size_t kAsyncTxRingBytes = 8u * 1024u * 1024u;  // 8 MiB pinned H2D staging ring
constexpr size_t kAsyncRxRingBytes = 4u * 1024u * 1024u;  // 4 MiB pinned D2H staging ring
constexpr size_t kMaxPendingH2DBatch = 28u;               // 4 x 7 PDMA_BATCH_TRANSFER chunks
constexpr size_t kMaxPendingD2HBatch = 28u;               // 4 x 7 PDMA_BATCH_TRANSFER chunks

inline size_t align_up_64(size_t v) noexcept {
  return (v + 63u) & ~size_t{63u};
}

void clear_last_error() noexcept {
  g_last_error.clear();
}

void set_last_error(const std::string& msg) noexcept {
  g_last_error = msg;
}

struct UnsupportedError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

int32_t translate_exception(const std::exception& e) noexcept {
  set_last_error(e.what());
  if (dynamic_cast<const UnsupportedError*>(&e) != nullptr) {
    return GRT_ERR_UNSUPPORTED;
  }
  if (dynamic_cast<const std::invalid_argument*>(&e) != nullptr ||
      dynamic_cast<const std::out_of_range*>(&e) != nullptr) {
    return GRT_ERR_INVALID_ARG;
  }
  return GRT_ERR_RUNTIME;
}

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len,
                                  uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  const uint64_t a_end = (a_len > std::numeric_limits<uint64_t>::max() - a0)
                             ? std::numeric_limits<uint64_t>::max()
                             : (a0 + a_len);
  const uint64_t b_end = (b_len > std::numeric_limits<uint64_t>::max() - b0)
                             ? std::numeric_limits<uint64_t>::max()
                             : (b0 + b_len);
  return a0 < b_end && b0 < a_end;
}

inline size_t checked_add_sz(size_t a, size_t b, const char* what) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    throw std::invalid_argument(std::string(what) + ": byte size overflow");
  }
  return a + b;
}

struct ExternalPin {
  void* opaque = nullptr;
  grt_release_fn_t release_fn = nullptr;

  ExternalPin(void* opq, grt_release_fn_t fn) noexcept
      : opaque(opq), release_fn(fn) {}
  ExternalPin(const ExternalPin&) = delete;
  ExternalPin& operator=(const ExternalPin&) = delete;

  ~ExternalPin() noexcept {
    if (release_fn) {
      try {
        release_fn(opaque);
      } catch (...) {
      }
    }
  }
};

struct GrtLeaseState {
  std::atomic<uint64_t> topology_epoch{1ull};
  std::atomic<bool> alive{true};
  uint64_t addr = 0;
  size_t bytes = 0;
};

struct RecordedLeaseDep {
  std::weak_ptr<GrtLeaseState> lease;
  uint64_t expected_epoch = 0;
};

struct GrtContextImpl;

struct GrtBufferImpl {
  std::weak_ptr<GrtContextImpl> owner_weak;
  gaudirt::Buffer buf;
  // Pre-allocated single-node quarantine slot so teardown drain failure can hand
  // `buf` to Device quarantine with zero heap allocations.
  gaudirt::detail::QuarantineSlot<gaudirt::Buffer> qslot;
  uint64_t base_addr = 0;
  size_t size = 0;
  uint64_t last_compute_write_seq = 0;
  uint64_t last_compute_use_seq = 0;
  // Secondary stream events (populated only by async Comm-stream ops; zero alloc on Compute).
  std::vector<gaudirt::Event> comm_write_evs;
  std::vector<gaudirt::Event> comm_use_evs;

  GrtBufferImpl(std::weak_ptr<GrtContextImpl> owner, gaudirt::Buffer b)
      : owner_weak(std::move(owner)),
        buf(std::move(b)),
        base_addr(buf.addr()),
        size(buf.size) {}

  static void push_comm_ev(std::vector<gaudirt::Event>& evs, const gaudirt::Event& ev) {
    evs.erase(std::remove_if(evs.begin(), evs.end(),
                             [](const gaudirt::Event& e) {
                               return !e.valid() || e.is_complete();
                             }),
              evs.end());
    if (ev.valid()) evs.push_back(ev);
  }

  static void drain_evs(std::vector<gaudirt::Event>& evs) {
    for (auto& e : evs) {
      if (e.valid()) e.sync();
    }
    evs.clear();
  }

  ~GrtBufferImpl();
};

void push_unique_buf(std::vector<std::shared_ptr<GrtBufferImpl>>& dst,
                     std::shared_ptr<GrtBufferImpl> sp) {
  if (!sp) return;
  for (const auto& cur : dst) {
    if (cur.get() == sp.get()) return;
  }
  dst.push_back(std::move(sp));
}

size_t managed_avail_bytes(const std::shared_ptr<GrtBufferImpl>& buf, uint64_t addr) noexcept {
  if (!buf || addr < buf->base_addr) return 0u;
  const uint64_t off = addr - buf->base_addr;
  return (off < buf->size) ? static_cast<size_t>(buf->size - off) : 0u;
}

struct LiveBufEntry {
  const GrtBufferImpl* tag = nullptr;
  std::weak_ptr<GrtBufferImpl> wp;
};

struct ActiveLeaseClaim {
  const GrtLeaseState* owner = nullptr;
  uint64_t addr = 0;
  size_t bytes = 0;
};

struct FixedGraphRefs {
  std::vector<std::shared_ptr<GrtBufferImpl>> unique_bufs;
  std::vector<GrtBufferImpl*> read_only_ptrs;
  std::vector<GrtBufferImpl*> write_ptrs;
  std::vector<std::shared_ptr<ExternalPin>> fixed_exts;
};

struct InflightSubmission {
  uint64_t seq = 0;
  bool is_comm = false;
  gaudirt::Event ev;
  std::shared_ptr<const FixedGraphRefs> keep_graph_refs;
  std::vector<std::shared_ptr<GrtBufferImpl>> keep_buffers;
  std::vector<std::shared_ptr<ExternalPin>> keep_externals;
  std::vector<gaudirt::Buffer> temp_buffers;
  gaudirt::detail::QuarantineSlot<std::vector<gaudirt::Buffer>> temp_bufs_qslot{};
};

struct TrackedPatchSlot {
  gaudirt::PatchSlot slot{};
  uint64_t current_addr = 0;
  size_t bound_bytes = 0;
  size_t min_required_bytes = 0;
  std::shared_ptr<GrtBufferImpl> bound_buf;
  std::shared_ptr<ExternalPin> bound_ext;
  bool is_write = false;
  bool touched = false;
};

struct ActiveCaptureState {
  uint64_t capture_id = 0;
  size_t peak_sram_bytes = 0;
  bool uses_oob_flag = false;
  std::vector<std::shared_ptr<GrtBufferImpl>> fixed_read_bufs;
  std::vector<std::shared_ptr<GrtBufferImpl>> fixed_write_bufs;
  std::unordered_set<const GrtBufferImpl*> fixed_read_set;
  std::unordered_set<const GrtBufferImpl*> fixed_write_set;
  std::vector<std::shared_ptr<ExternalPin>> fixed_exts;
  std::vector<RecordedLeaseDep> recorded_leases;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;
  std::unordered_map<uint32_t, gaudirt::CommSliceArg> comm_slice_args;

  void add_fixed_read(std::shared_ptr<GrtBufferImpl> buf) {
    if (!buf) return;
    if (fixed_read_set.insert(buf.get()).second) {
      fixed_read_bufs.push_back(std::move(buf));
    }
  }

  void add_fixed_write(std::shared_ptr<GrtBufferImpl> buf) {
    if (!buf) return;
    if (fixed_write_set.insert(buf.get()).second) {
      fixed_write_bufs.push_back(std::move(buf));
    }
  }

  std::shared_ptr<FixedGraphRefs> finalize_fixed_refs() {
    auto refs = std::make_shared<FixedGraphRefs>();
    refs->unique_bufs.reserve(fixed_write_bufs.size() + fixed_read_bufs.size());
    refs->write_ptrs.reserve(fixed_write_bufs.size());
    refs->read_only_ptrs.reserve(fixed_read_bufs.size());
    for (auto& b : fixed_write_bufs) {
      refs->write_ptrs.push_back(b.get());
      refs->unique_bufs.push_back(std::move(b));
    }
    for (auto& b : fixed_read_bufs) {
      if (fixed_write_set.find(b.get()) != fixed_write_set.end()) continue;
      refs->read_only_ptrs.push_back(b.get());
      refs->unique_bufs.push_back(std::move(b));
    }
    refs->fixed_exts = std::move(fixed_exts);
    return refs;
  }

  void reset() noexcept {
    capture_id = 0;
    peak_sram_bytes = 0;
    uses_oob_flag = false;
    fixed_read_bufs.clear();
    fixed_write_bufs.clear();
    fixed_read_set.clear();
    fixed_write_set.clear();
    fixed_exts.clear();
    recorded_leases.clear();
    patches.clear();
    comm_slice_args.clear();
  }
};

struct PendingH2DEntry {
  uint64_t src_host_dev_va = 0;
  uint64_t dst_dev_addr = 0;
  size_t bytes = 0;
  size_t ring_lo = 0;
  size_t ring_hi = 0;
  std::shared_ptr<GrtBufferImpl> dst_buf;
};

struct TxTicket {
  size_t ring_lo = 0;
  size_t ring_hi = 0;
  gaudirt::Event ev;
  std::vector<std::shared_ptr<GrtBufferImpl>> keep_bufs;
  std::vector<std::shared_ptr<ExternalPin>> keep_exts;
};

struct PendingD2HBatchEntry {
  uint64_t seq = 0;
  uint64_t dst_host_dev_va = 0;
  uint64_t src_dev_addr = 0;
  size_t bytes = 0;
  size_t ring_lo = 0;
  size_t ring_hi = 0;
  void* dst_ptr = nullptr;
  std::shared_ptr<ExternalPin> dst_pin;
  std::shared_ptr<GrtBufferImpl> keep_src_buf;
};

struct PendingD2H {
  uint64_t seq = 0;
  size_t ring_lo = 0;
  size_t ring_hi = 0;
  void* dst_ptr = nullptr;
  size_t bytes = 0;
  gaudirt::Event ev;
  std::shared_ptr<ExternalPin> dst_pin;
  std::shared_ptr<GrtBufferImpl> keep_src_buf;
};

struct GrtContextImpl {
  uint64_t context_id = 0;
  uint32_t module_id = 0;
  std::atomic<uint32_t> handle_refcount{1u};
  // Per-context reentrant mutex serializing Stream, KernelCache, SramArena, pending DMA,
  // buffer registry, and capture state across concurrent host threads.
  // Telemetry/state counters read by external caching allocators (`hbm_*`, `submit_seq`,
  // `completed_seq`, `active_capture_id`) are lock-free atomics to prevent lock inversions.
  mutable std::recursive_mutex ctx_mu;

  // Declared BEFORE `dev` so if any stream fails to drain or an async PDMA enters
  // `Indeterminate`, tickets/submissions splice in O(1) with ZERO heap allocations
  // and their ExternalPin release callbacks run strictly AFTER `~Device()` closes fd.
  std::list<TxTicket> deferred_tx_tickets;
  std::list<PendingD2H> deferred_pending_d2h;
  std::list<PendingD2HBatchEntry> deferred_pending_d2h_batch;
  std::list<InflightSubmission> deferred_inflight;
  bool any_dma_quarantined = false;

  std::unique_ptr<gaudirt::Device> dev;
  gaudirt::Stream stream;
  std::unique_ptr<gaudirt::StreamProfiler> profiler;
  std::atomic<bool> profiler_enabled{false};
  gaudirt::ops::KernelCache cache;
  gaudirt::SramArena sram;
  // Per-context 8 KiB (32 x 256B cache lines) sticky OOB error buffer for public indexing ops.
  static constexpr size_t kOobFlagLines = 32u;
  static constexpr size_t kOobFlagBytes = kOobFlagLines * 256u;
  gaudirt::detail::QuarantineSlot<gaudirt::Buffer> oob_flag_qslot;
  gaudirt::Buffer oob_flag_buf;
  std::atomic<bool> oob_armed{false};
  // Pinned DMA rings declared BEFORE `h2d_stream`/`d2h_stream` so reverse-order
  // C++ destruction tears down DMA streams strictly before rings.
  gaudirt::detail::QuarantineSlot<gaudirt::HostBuffer> tx_ring_qslot;
  gaudirt::HostBuffer tx_ring;
  size_t tx_ring_head = 0;
  gaudirt::detail::QuarantineSlot<gaudirt::HostBuffer> rx_ring_qslot;
  gaudirt::HostBuffer rx_ring;
  size_t rx_ring_head = 0;
  std::unique_ptr<gaudirt::Stream> h2d_stream;
  std::unique_ptr<gaudirt::Stream> d2h_stream;

  std::map<uint64_t, LiveBufEntry> live_buffers;
  std::atomic<size_t> hbm_allocated_bytes{0u};
  std::atomic<size_t> hbm_peak_bytes{0u};

  std::vector<ActiveLeaseClaim> active_leases;
  ActiveCaptureState capture;
  std::atomic<uint64_t> active_capture_id{0ull};

  std::list<InflightSubmission> inflight;
  std::atomic<uint64_t> submit_seq{0ull};
  std::atomic<uint64_t> completed_seq{0ull};
  gaudirt::Event last_compute_ev;
  std::vector<gaudirt::Event> last_comm_evs;

  std::vector<PendingH2DEntry> pending_h2d;
  std::list<TxTicket> tx_tickets;
  gaudirt::Event last_h2d_ev;

  std::list<PendingD2HBatchEntry> pending_d2h_batch;
  std::list<PendingD2H> pending_d2h;
  uint64_t d2h_submit_seq = 0;
  uint64_t d2h_flushed_seq = 0;
  gaudirt::Event last_d2h_ev;

  void quarantine_grt_buf(const std::shared_ptr<GrtBufferImpl>& b) noexcept {
    if (dev && b && b->buf) {
      b->qslot.bundle() = std::move(b->buf);
      gaudirt::detail::device_quarantine_buffer(*dev, b->qslot);
    }
  }

  GrtContextImpl(uint32_t mod_id, gaudirt::ops::KernelCacheOptions opts)
      : context_id(g_next_context_id.fetch_add(1ull, std::memory_order_relaxed)),
        module_id(mod_id),
        dev(gaudirt::Device::open(mod_id)),
        stream(*dev, gaudirt::StreamKind::Compute, 0u),
        cache(*dev, std::move(opts)),
        sram(dev->sram_arena()),
        oob_flag_buf(dev->alloc_hbm(kOobFlagBytes, 256u)) {
    try {
      dev->memset_u32(oob_flag_buf.addr(), 0u, kOobFlagBytes);
    } catch (...) {
      if (oob_flag_buf) {
        oob_flag_qslot.bundle() = std::move(oob_flag_buf);
        gaudirt::detail::device_quarantine_buffer(*dev, oob_flag_qslot);
      }
      throw;
    }
  }

  ~GrtContextImpl() {
    bool any_drain_failed = false;
    auto run_drain = [&](auto&& fn) noexcept {
      try {
        fn();
      } catch (...) {
        any_drain_failed = true;
      }
    };
    run_drain([&]() {
      if (stream.is_capturing()) stream.abort_capture();
    });
    capture.reset();
    active_capture_id.store(0ull, std::memory_order_release);
    run_drain([&]() { flush_pending_dma(); });
    run_drain([&]() { stream.sync(); });
    run_drain([&]() {
      if (h2d_stream) h2d_stream->sync();
    });
    run_drain([&]() {
      if (d2h_stream) d2h_stream->sync();
    });
    run_drain([&]() { flush_pending_d2h_up_to(d2h_submit_seq); });
    for (auto& sub : inflight) {
      run_drain([&]() {
        if (sub.ev.valid()) sub.ev.sync();
      });
    }
    run_drain([&]() { GrtBufferImpl::drain_evs(last_comm_evs); });

    const bool h2d_faulted =
        h2d_stream && gaudirt::detail::stream_is_faulted(*h2d_stream);
    const bool d2h_faulted =
        d2h_stream && gaudirt::detail::stream_is_faulted(*d2h_stream);
    // Destroy DMA streams strictly BEFORE touching tx_ring / rx_ring (F7.3).
    h2d_stream.reset();
    d2h_stream.reset();

    if (any_drain_failed) {
      // Zero-alloc O(1) splices keep all ExternalPins alive until after ~Device().
      deferred_tx_tickets.splice(deferred_tx_tickets.end(), tx_tickets);
      deferred_pending_d2h.splice(deferred_pending_d2h.end(), pending_d2h);
      deferred_pending_d2h_batch.splice(deferred_pending_d2h_batch.end(), pending_d2h_batch);
      deferred_inflight.splice(deferred_inflight.end(), inflight);
      for (const auto& e : pending_h2d) {
        quarantine_grt_buf(e.dst_buf);
      }
      if (dev && oob_flag_buf) {
        oob_flag_qslot.bundle() = std::move(oob_flag_buf);
        gaudirt::detail::device_quarantine_buffer(*dev, oob_flag_qslot);
      }
    } else {
      completed_seq.store(submit_seq.load(std::memory_order_relaxed), std::memory_order_release);
      tx_tickets.clear();
      pending_d2h_batch.clear();
      pending_d2h.clear();
      inflight.clear();
    }
    pending_h2d.clear();

    // Transfer all SCAL device Buffers referenced by deferred entries into Device
    // quarantine (zero-alloc, detaching external leases) so ~Device() closes cleanly
    // while keeping both device Buffers and ExternalPins pinned past hlthunk_close().
    for (const auto& t : deferred_tx_tickets) {
      for (const auto& b : t.keep_bufs) quarantine_grt_buf(b);
    }
    for (const auto& p : deferred_pending_d2h) {
      quarantine_grt_buf(p.keep_src_buf);
    }
    for (const auto& p : deferred_pending_d2h_batch) {
      quarantine_grt_buf(p.keep_src_buf);
    }
    for (auto& sub : deferred_inflight) {
      for (const auto& b : sub.keep_buffers) quarantine_grt_buf(b);
      if (sub.keep_graph_refs) {
        for (const auto& b : sub.keep_graph_refs->unique_bufs) quarantine_grt_buf(b);
      }
      if (dev && !sub.temp_buffers.empty()) {
        sub.temp_bufs_qslot.bundle() = std::move(sub.temp_buffers);
        gaudirt::detail::device_quarantine_buffers(*dev, sub.temp_bufs_qslot);
      }
    }

    const bool keep_tx_ring =
        any_drain_failed || h2d_faulted || any_dma_quarantined || !deferred_tx_tickets.empty();
    const bool keep_rx_ring =
        any_drain_failed || d2h_faulted || any_dma_quarantined ||
        !deferred_pending_d2h.empty() || !deferred_pending_d2h_batch.empty();
    if (dev && tx_ring && keep_tx_ring) {
      tx_ring_qslot.bundle() = std::move(tx_ring);
      gaudirt::detail::device_quarantine_host_buffer(*dev, tx_ring_qslot);
    } else {
      tx_ring.reset();
    }
    if (dev && rx_ring && keep_rx_ring) {
      rx_ring_qslot.bundle() = std::move(rx_ring);
      gaudirt::detail::device_quarantine_host_buffer(*dev, rx_ring_qslot);
    } else {
      rx_ring.reset();
    }

    last_h2d_ev = {};
    last_d2h_ev = {};
    last_compute_ev = {};
    profiler_enabled.store(false, std::memory_order_release);
    profiler.reset();
    oob_flag_buf.reset();
    oob_armed.store(false, std::memory_order_release);
    live_buffers.clear();
    hbm_allocated_bytes.store(0u, std::memory_order_release);
  }

  void ensure_h2d_stream() {
    if (!h2d_stream) {
      h2d_stream = std::make_unique<gaudirt::Stream>(*dev, gaudirt::StreamKind::DmaH2D, 0u);
    }
  }

  void ensure_h2d_resources() {
    ensure_h2d_stream();
    if (!tx_ring) {
      tx_ring = dev->alloc_host_pinned(kAsyncTxRingBytes);
      tx_ring_head = 0u;
    }
  }

  void ensure_d2h_stream() {
    if (!d2h_stream) {
      d2h_stream = std::make_unique<gaudirt::Stream>(*dev, gaudirt::StreamKind::DmaD2H, 0u);
    }
  }

  void ensure_d2h_resources() {
    ensure_d2h_stream();
    if (!rx_ring) {
      rx_ring = dev->alloc_host_pinned(kAsyncRxRingBytes);
      rx_ring_head = 0u;
    }
  }

  void reap_tx_tickets() {
    while (!tx_tickets.empty() && tx_tickets.front().ev.is_complete()) {
      tx_tickets.pop_front();
    }
  }

  void materialize_d2h_front() noexcept {
    PendingD2H item = std::move(pending_d2h.front());
    pending_d2h.pop_front();
    std::atomic_thread_fence(std::memory_order_acquire);
    if (item.bytes > 0u && item.dst_ptr && rx_ring.host_ptr) {
      std::memcpy(item.dst_ptr,
                  static_cast<const uint8_t*>(rx_ring.host_ptr) + item.ring_lo,
                  item.bytes);
    }
    d2h_flushed_seq = item.seq;
    // item.dst_pin & item.keep_src_buf release automatically here after DMA/memcpy completes.
  }

  void reap_completed_d2h_nonblocking() {
    while (!pending_d2h.empty() && pending_d2h.front().ev.is_complete()) {
      materialize_d2h_front();
    }
  }

  void flush_pending_d2h_up_to(uint64_t target_seq) {
    if (target_seq == 0ull || target_seq <= d2h_flushed_seq) {
      reap_completed_d2h_nonblocking();
      return;
    }
    if (!pending_d2h_batch.empty() && pending_d2h_batch.front().seq <= target_seq) {
      flush_pending_d2h_batch();
    }
    while (!pending_d2h.empty() && pending_d2h.front().seq <= target_seq) {
      if (pending_d2h.front().ev.valid()) {
        pending_d2h.front().ev.sync();
      }
      materialize_d2h_front();
    }
    reap_completed_d2h_nonblocking();
  }

  void flush_pending_d2h_batch() {
    if (pending_d2h_batch.empty()) return;
    ensure_d2h_resources();

    // Hardware-order DmaD2H AFTER active Compute, H2D, and Comm work (zero CPU blocking).
    d2h_stream->wait(stream.record());
    if (last_h2d_ev.valid() && !last_h2d_ev.is_complete()) {
      d2h_stream->wait(last_h2d_ev);
    }
    for (const auto& ce : last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        d2h_stream->wait(ce);
      }
    }

    std::vector<gaudirt::Stream::PdmaCopyDesc> descs;
    descs.reserve(pending_d2h_batch.size());
    std::list<PendingD2H> staged;
    for (const auto& e : pending_d2h_batch) {
      descs.push_back(gaudirt::Stream::PdmaCopyDesc{
          e.src_dev_addr, e.dst_host_dev_va, static_cast<uint32_t>(e.bytes)});
      staged.emplace_back();
    }
    gaudirt::detail::stream_prepare_wait_producer(stream, *d2h_stream);

    auto populate_staged = [&](const gaudirt::Event& ev) noexcept {
      auto dst_it = staged.begin();
      for (auto& e : pending_d2h_batch) {
        *dst_it = PendingD2H{
            e.seq, e.ring_lo, e.ring_hi, e.dst_ptr, e.bytes, ev,
            std::move(e.dst_pin), std::move(e.keep_src_buf)};
        ++dst_it;
      }
      pending_d2h_batch.clear();
    };
    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_staged_dma_commit(
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*d2h_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*d2h_stream); },
        [&]() { d2h_stream->copy_d2h_batch(descs.data(), descs.size()); },
        [&]() { d2h_stream->sync(); },
        [&]() noexcept {
          // Hardware WAR fence on Compute so subsequent ops cannot overwrite src_dev_addr.
          gaudirt::Event rx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*d2h_stream, stream);
          last_d2h_ev = rx_ev;
          populate_staged(rx_ev);
          pending_d2h.splice(pending_d2h.end(), staged);
        },
        [&]() noexcept {
          gaudirt::detail::stream_fault_and_quarantine(*d2h_stream);
          populate_staged(gaudirt::Event{});
          deferred_pending_d2h.splice(deferred_pending_d2h.end(), staged);
          any_dma_quarantined = true;
        },
        [&]() { reap_completed_d2h_nonblocking(); },
        &err);
    if (outcome != gaudirt::detail::DmaCommitOutcome::Accepted && err) {
      std::rethrow_exception(err);
    }
  }

  void flush_pending_h2d() {
    if (pending_h2d.empty()) return;
    if (!pending_d2h_batch.empty()) {
      flush_pending_d2h_batch();
    }
    ensure_h2d_resources();
    std::atomic_thread_fence(std::memory_order_release);

    // Hardware-order DmaH2D AFTER active Compute, Comm, and DmaD2H work (zero CPU blocking)
    // so overwriting static graph input buffers can never race with an in-flight prior step.
    gaudirt::Event comp_ev = stream.record();
    h2d_stream->wait(comp_ev);
    for (const auto& ce : last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        h2d_stream->wait(ce);
      }
    }
    if (last_d2h_ev.valid() && !last_d2h_ev.is_complete()) {
      h2d_stream->wait(last_d2h_ev);
    }

    std::vector<gaudirt::Stream::PdmaCopyDesc> descs;
    descs.reserve(pending_h2d.size());
    std::vector<std::shared_ptr<GrtBufferImpl>> keep_bufs;
    const size_t batch_lo = pending_h2d.front().ring_lo;
    size_t batch_hi = batch_lo;
    for (const auto& e : pending_h2d) {
      descs.push_back(gaudirt::Stream::PdmaCopyDesc{
          e.src_host_dev_va, e.dst_dev_addr, static_cast<uint32_t>(e.bytes)});
      if (e.ring_hi > batch_hi) batch_hi = e.ring_hi;
      if (e.dst_buf) push_unique_buf(keep_bufs, e.dst_buf);
    }
    std::list<TxTicket> staged;
    staged.emplace_back();
    gaudirt::detail::stream_prepare_wait_producer(stream, *h2d_stream);

    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_staged_dma_commit(
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*h2d_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*h2d_stream); },
        [&]() { h2d_stream->copy_h2d_batch(descs.data(), descs.size()); },
        [&]() { h2d_stream->sync(); },
        [&]() noexcept {
          // Hardware-order subsequent Compute / Graph / Comm ops AFTER this H2D batch completes.
          gaudirt::Event tx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*h2d_stream, stream);
          last_h2d_ev = tx_ev;
          staged.front() = TxTicket{batch_lo, batch_hi, std::move(tx_ev), std::move(keep_bufs), {}};
          tx_tickets.splice(tx_tickets.end(), staged);
          pending_h2d.clear();
        },
        [&]() noexcept {
          gaudirt::detail::stream_fault_and_quarantine(*h2d_stream);
          staged.front() =
              TxTicket{batch_lo, batch_hi, gaudirt::Event{}, std::move(keep_bufs), {}};
          deferred_tx_tickets.splice(deferred_tx_tickets.end(), staged);
          pending_h2d.clear();
          any_dma_quarantined = true;
        },
        [&]() { reap_tx_tickets(); },
        &err);
    if (outcome != gaudirt::detail::DmaCommitOutcome::Accepted && err) {
      std::rethrow_exception(err);
    }
  }

  // `pending_h2d` and `pending_d2h_batch` are mutually exclusive (each enqueue flushes the opposite
  // direction first), so flushing both preserves strict program order.
  void flush_pending_dma() {
    flush_pending_h2d();
    flush_pending_d2h_batch();
  }

  std::pair<size_t, size_t> reserve_tx_ring_slice(size_t bytes) {
    ensure_h2d_resources();
    if (gaudirt::detail::stream_is_faulted(*h2d_stream)) {
      throw std::runtime_error(
          "grt_copy_h2d_async: H2D DMA stream is permanently faulted; TX ring is quarantined");
    }
    const size_t snap = align_up_64(bytes);
    if (tx_ring_head + snap > tx_ring.size) {
      // Flush active batch before wrapping so every TxTicket owns one contiguous slice.
      if (!pending_h2d.empty()) {
        flush_pending_h2d();
      }
      tx_ring_head = 0u;
    }
    const size_t lo = tx_ring_head;
    const size_t hi = lo + snap;
    reap_tx_tickets();
    while (!tx_tickets.empty()) {
      bool overlap = false;
      for (const auto& t : tx_tickets) {
        if (t.ring_lo < hi && lo < t.ring_hi) {
          overlap = true;
          break;
        }
      }
      if (!overlap) break;
      if (tx_tickets.front().ev.valid()) tx_tickets.front().ev.sync();
      tx_tickets.pop_front();
      reap_tx_tickets();
    }
    tx_ring_head = hi;
    return {lo, hi};
  }

  std::pair<size_t, size_t> reserve_rx_ring_slice(size_t bytes) {
    ensure_d2h_resources();
    if (gaudirt::detail::stream_is_faulted(*d2h_stream)) {
      throw std::runtime_error(
          "grt_copy_d2h_async: D2H DMA stream is permanently faulted; RX ring is quarantined");
    }
    const size_t snap = align_up_64(bytes);
    if (rx_ring_head + snap > rx_ring.size) {
      if (!pending_d2h_batch.empty()) {
        flush_pending_d2h_batch();
      }
      rx_ring_head = 0u;
    }
    const size_t lo = rx_ring_head;
    const size_t hi = lo + snap;
    reap_completed_d2h_nonblocking();
    uint64_t need_seq = 0ull;
    for (const auto& p : pending_d2h) {
      if (p.ring_lo < hi && lo < p.ring_hi && p.seq > need_seq) {
        need_seq = p.seq;
      }
    }
    if (need_seq > 0ull) {
      flush_pending_d2h_up_to(need_seq);
    }
    rx_ring_head = hi;
    return {lo, hi};
  }

  void unregister_buffer(uint64_t addr, size_t bytes, const GrtBufferImpl* tag) noexcept {
    auto it = live_buffers.find(addr);
    if (it != live_buffers.end() && it->second.tag == tag) {
      live_buffers.erase(it);
    }
    const size_t cur = hbm_allocated_bytes.load(std::memory_order_relaxed);
    hbm_allocated_bytes.store((cur >= bytes) ? (cur - bytes) : 0u, std::memory_order_release);
  }

  std::vector<std::shared_ptr<GrtBufferImpl>> find_overlapping_buffers(
      uint64_t addr, size_t bytes) {
    std::vector<std::shared_ptr<GrtBufferImpl>> out;
    if (addr == 0ull || bytes == 0u || live_buffers.empty()) return out;
    const uint64_t end = (bytes > std::numeric_limits<uint64_t>::max() - addr)
                             ? std::numeric_limits<uint64_t>::max()
                             : (addr + bytes);
    auto it = live_buffers.upper_bound(addr);
    if (it != live_buffers.begin()) --it;
    while (it != live_buffers.end() && it->first < end) {
      if (auto sp = it->second.wp.lock()) {
        if (intervals_overlap_u64(sp->base_addr, sp->size, addr, bytes)) {
          out.push_back(std::move(sp));
        }
        ++it;
      } else {
        it = live_buffers.erase(it);
      }
    }
    return out;
  }

  std::shared_ptr<GrtBufferImpl> find_containing_buffer(uint64_t addr) {
    auto hits = find_overlapping_buffers(addr, 1u);
    return hits.empty() ? nullptr : std::move(hits.front());
  }

  bool has_active_lease_overlap(uint64_t addr, size_t bytes,
                                const GrtLeaseState* ignore_owner = nullptr) const {
    for (const auto& c : active_leases) {
      if (c.owner == ignore_owner) continue;
      if (intervals_overlap_u64(c.addr, c.bytes, addr, bytes)) return true;
    }
    return false;
  }

  void release_lease_claim(const GrtLeaseState* owner) noexcept {
    active_leases.erase(
        std::remove_if(active_leases.begin(), active_leases.end(),
                       [owner](const ActiveLeaseClaim& c) { return c.owner == owner; }),
        active_leases.end());
  }

  void update_lease_claim(const GrtLeaseState* owner, uint64_t addr, size_t bytes) {
    release_lease_claim(owner);
    if (bytes > 0u) {
      active_leases.push_back(ActiveLeaseClaim{owner, addr, bytes});
    }
  }

  void reap_completed() {
    while (!inflight.empty() && inflight.front().ev.is_complete()) {
      completed_seq.store(inflight.front().seq, std::memory_order_release);
      inflight.pop_front();
    }
  }

  void wait_for_compute_seq(uint64_t seq) {
    if (seq == 0ull || seq <= completed_seq.load(std::memory_order_acquire)) return;
    reap_completed();
    if (seq <= completed_seq.load(std::memory_order_acquire)) return;
    auto it = std::lower_bound(
        inflight.begin(), inflight.end(), seq,
        [](const InflightSubmission& s, uint64_t target) { return s.seq < target; });
    if (it != inflight.end() && !it->is_comm && it->ev.valid()) {
      it->ev.sync();
    } else if (last_compute_ev.valid()) {
      last_compute_ev.sync();
    }
    reap_completed();
  }

  void wait_for_readback(uint64_t addr, size_t bytes) {
    flush_pending_dma();
    if (last_h2d_ev.valid() && !last_h2d_ev.is_complete()) {
      last_h2d_ev.sync();
      reap_tx_tickets();
    }
    auto bufs = find_overlapping_buffers(addr, bytes);
    if (!bufs.empty()) {
      uint64_t max_seq = 0ull;
      for (const auto& b : bufs) {
        if (b->last_compute_write_seq > max_seq) max_seq = b->last_compute_write_seq;
        GrtBufferImpl::drain_evs(b->comm_write_evs);
      }
      wait_for_compute_seq(max_seq);
    } else {
      if (last_compute_ev.valid()) last_compute_ev.sync();
      GrtBufferImpl::drain_evs(last_comm_evs);
      reap_completed();
    }
  }

  void wait_for_host_write(uint64_t addr, size_t bytes) {
    flush_pending_dma();
    if (last_h2d_ev.valid() && !last_h2d_ev.is_complete()) {
      last_h2d_ev.sync();
      reap_tx_tickets();
    }
    if (!pending_d2h.empty()) {
      flush_pending_d2h_up_to(d2h_submit_seq);
    }
    auto bufs = find_overlapping_buffers(addr, bytes);
    if (!bufs.empty()) {
      uint64_t max_seq = 0ull;
      for (const auto& b : bufs) {
        if (b->last_compute_use_seq > max_seq) max_seq = b->last_compute_use_seq;
        GrtBufferImpl::drain_evs(b->comm_use_evs);
      }
      wait_for_compute_seq(max_seq);
    } else {
      if (last_compute_ev.valid()) last_compute_ev.sync();
      GrtBufferImpl::drain_evs(last_comm_evs);
      reap_completed();
    }
  }

  gaudirt::Event record_submission_on_stream(gaudirt::Stream& target_stream,
                                             bool is_comm_stream,
                                             const std::vector<uint64_t>& read_addrs,
                                             const std::vector<uint64_t>& write_addrs,
                                             std::vector<gaudirt::Buffer> temp_bufs = {}) {
    gaudirt::Event ev = target_stream.record();
    const uint64_t seq = submit_seq.load(std::memory_order_relaxed) + 1ull;
    submit_seq.store(seq, std::memory_order_release);
    if (is_comm_stream) {
      GrtBufferImpl::push_comm_ev(last_comm_evs, ev);
    } else {
      last_compute_ev = ev;
    }

    std::vector<std::shared_ptr<GrtBufferImpl>> kept;
    auto retain_addr = [&](uint64_t addr, bool is_write) {
      if (addr == 0ull) return;
      if (auto sp = find_containing_buffer(addr)) {
        if (is_comm_stream) {
          GrtBufferImpl::push_comm_ev(sp->comm_use_evs, ev);
          if (is_write) GrtBufferImpl::push_comm_ev(sp->comm_write_evs, ev);
        } else {
          sp->last_compute_use_seq = seq;
          if (is_write) sp->last_compute_write_seq = seq;
        }
        push_unique_buf(kept, std::move(sp));
      }
    };
    for (uint64_t a : read_addrs) retain_addr(a, /*is_write=*/false);
    for (uint64_t a : write_addrs) retain_addr(a, /*is_write=*/true);

    inflight.push_back(InflightSubmission{
        seq, is_comm_stream, ev, {}, std::move(kept), {}, std::move(temp_bufs)});
    reap_completed();
    if (inflight.size() > kMaxInflightSubmissions) {
      if (inflight.front().ev.valid()) inflight.front().ev.sync();
      reap_completed();
    }
    return ev;
  }

  gaudirt::Event record_submission(const std::vector<uint64_t>& read_addrs,
                                   const std::vector<uint64_t>& write_addrs,
                                   std::vector<gaudirt::Buffer> temp_bufs = {}) {
    return record_submission_on_stream(stream, /*is_comm_stream=*/false,
                                       read_addrs, write_addrs, std::move(temp_bufs));
  }

  gaudirt::Event record_graph_submission(
      const std::shared_ptr<const FixedGraphRefs>& fixed_refs,
      const std::unordered_map<uint32_t, TrackedPatchSlot>& patches) {
    gaudirt::Event ev = stream.record();
    const uint64_t seq = submit_seq.load(std::memory_order_relaxed) + 1ull;
    submit_seq.store(seq, std::memory_order_release);
    last_compute_ev = ev;

    if (fixed_refs) {
      for (GrtBufferImpl* b : fixed_refs->read_only_ptrs) {
        b->last_compute_use_seq = seq;
      }
      for (GrtBufferImpl* b : fixed_refs->write_ptrs) {
        b->last_compute_use_seq = seq;
        b->last_compute_write_seq = seq;
      }
    }

    std::vector<std::shared_ptr<GrtBufferImpl>> kept_patched;
    std::vector<std::shared_ptr<ExternalPin>> kept_patched_exts;
    if (!patches.empty()) {
      for (const auto& kv : patches) {
        const auto& ps = kv.second;
        std::shared_ptr<GrtBufferImpl> sp = ps.bound_buf;
        if (!sp && ps.current_addr != 0ull) {
          sp = find_containing_buffer(ps.current_addr);
        }
        if (sp) {
          sp->last_compute_use_seq = seq;
          if (ps.is_write) sp->last_compute_write_seq = seq;
          push_unique_buf(kept_patched, std::move(sp));
        }
        if (ps.bound_ext) {
          kept_patched_exts.push_back(ps.bound_ext);
        }
      }
    }

    inflight.push_back(InflightSubmission{
        seq, /*is_comm=*/false, ev, fixed_refs,
        std::move(kept_patched), std::move(kept_patched_exts), {}});
    reap_completed();
    if (inflight.size() > kMaxInflightSubmissions) {
      if (inflight.front().ev.valid()) inflight.front().ev.sync();
      reap_completed();
    }
    return ev;
  }

  void track_op_operands(const grt_operand_span_t* read_spans, size_t num_reads,
                         const grt_operand_span_t* write_spans, size_t num_writes,
                         size_t op_sram_bytes) {
    if (stream.is_capturing()) {
      capture.peak_sram_bytes = std::max(capture.peak_sram_bytes, sram.used() + op_sram_bytes);
      auto track_one = [&](const grt_operand_span_t& sp, bool is_write) {
        const grt_addr_t& r = sp.addr;
        if (r.patch_id != 0u) {
          if (r.patch_offset < 0ll) {
            throw std::invalid_argument("PatchParam byte offset must be >= 0");
          }
          auto it = capture.patches.find(r.patch_id);
          if (it != capture.patches.end()) {
            it->second.touched = true;
            if (is_write) it->second.is_write = true;
            const size_t need = checked_add_sz(
                static_cast<size_t>(r.patch_offset), sp.bytes, "PatchParam span");
            if (need > it->second.min_required_bytes) {
              it->second.min_required_bytes = need;
            }
          }
        } else if (r.addr != 0ull) {
          if (auto buf = find_containing_buffer(r.addr)) {
            if (is_write) {
              capture.add_fixed_write(std::move(buf));
            } else {
              capture.add_fixed_read(std::move(buf));
            }
          }
        }
      };
      for (size_t i = 0; i < num_reads; ++i) track_one(read_spans[i], /*is_write=*/false);
      for (size_t i = 0; i < num_writes; ++i) track_one(write_spans[i], /*is_write=*/true);
      return;
    }

    std::vector<uint64_t> reads;
    std::vector<uint64_t> writes;
    reads.reserve(num_reads);
    writes.reserve(num_writes);
    for (size_t i = 0; i < num_reads; ++i) {
      if (read_spans[i].addr.addr != 0ull) reads.push_back(read_spans[i].addr.addr);
    }
    for (size_t i = 0; i < num_writes; ++i) {
      if (write_spans[i].addr.addr != 0ull) writes.push_back(write_spans[i].addr.addr);
    }
    record_submission(reads, writes);
  }

  void sync() {
    flush_pending_dma();
    stream.sync();
    if (h2d_stream) h2d_stream->sync();
    if (d2h_stream) d2h_stream->sync();
    flush_pending_d2h_up_to(d2h_submit_seq);
    for (auto& sub : inflight) {
      if (sub.ev.valid()) sub.ev.sync();
    }
    GrtBufferImpl::drain_evs(last_comm_evs);
    completed_seq.store(submit_seq.load(std::memory_order_relaxed), std::memory_order_release);
    inflight.clear();
    tx_tickets.clear();
  }
};

GrtBufferImpl::~GrtBufferImpl() {
  if (auto sp = owner_weak.lock()) {
    std::lock_guard<std::recursive_mutex> lk(sp->ctx_mu);
    sp->unregister_buffer(base_addr, size, this);
    buf.reset();
  }
}

}  // namespace

struct grt_context_t {
  std::shared_ptr<GrtContextImpl> impl;
};

struct grt_buffer_t {
  std::shared_ptr<GrtContextImpl> owner;
  std::shared_ptr<GrtBufferImpl> impl;
};

struct grt_host_mapping_t {
  std::shared_ptr<GrtContextImpl> owner;
  bool owned_buf = false;
  gaudirt::HostBuffer owned;
  gaudirt::HostMapping borrowed;
  gaudirt::detail::QuarantineSlot<gaudirt::HostBuffer> owned_qslot;
  gaudirt::detail::QuarantineSlot<gaudirt::HostMapping> borrowed_qslot;
};

struct grt_lease_t {
  std::shared_ptr<GrtContextImpl> owner;
  std::shared_ptr<GrtBufferImpl> pinned_buf;
  std::shared_ptr<GrtLeaseState> state;

  ~grt_lease_t() {
    if (state) {
      state->alive.store(false, std::memory_order_release);
    }
    if (owner && state) {
      std::lock_guard<std::recursive_mutex> lk(owner->ctx_mu);
      if (state->addr != 0ull && state->bytes > 0u) {
        try {
          owner->wait_for_host_write(state->addr, state->bytes);
        } catch (...) {
        }
      }
      owner->release_lease_claim(state.get());
      try {
        owner->reap_completed();
      } catch (...) {
      }
    }
  }
};

struct grt_graph_t {
  std::shared_ptr<GrtContextImpl> owner;
  gaudirt::GraphExec exec;
  size_t peak_capture_sram_bytes = 0;
  std::shared_ptr<const FixedGraphRefs> fixed_refs;
  std::vector<RecordedLeaseDep> recorded_leases;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;
  std::unordered_map<uint32_t, gaudirt::CommSliceArg> comm_slice_args;
  bool uses_oob_flag = false;
};

struct grt_event_t {
  std::shared_ptr<GrtContextImpl> owner;
  gaudirt::Event ev;
  gaudirt::Event h2d_ev;
  gaudirt::Event d2h_ev;
  uint64_t d2h_seq = 0;
};

struct grt_p2p_work_t {
  std::shared_ptr<GrtContextImpl> owner;
  gaudirt::P2pWork work;
};

struct grt_comm_t {
  std::shared_ptr<GrtContextImpl> owner;
  std::unique_ptr<gaudirt::Comm> comm;
  // Keeps managed grt_buffer_t allocations alive while registered on this Comm so
  // remote peers can never reference a freed HBM mapping.
  std::unordered_map<uint64_t, std::shared_ptr<GrtBufferImpl>> registered_bufs;

  ~grt_comm_t() {
    if (owner) {
      std::lock_guard<std::recursive_mutex> lk(owner->ctx_mu);
      try {
        owner->sync();
      } catch (...) {
      }
      comm.reset();
      registered_bufs.clear();
      return;
    }
    comm.reset();
    registered_bufs.clear();
  }
};

// =============================================================================
// C++20 Peer Frontend Interop Bridge (`gaudirt/c_interop.hpp`)
// =============================================================================

namespace gaudirt::capi {

namespace {
GrtContextImpl& require_ctx(grt_context_t* ctx, const char* fn) {
  if (!ctx || !ctx->impl) {
    throw std::invalid_argument(std::string(fn) + ": grt_context_t is null");
  }
  return *ctx->impl;
}
}  // namespace

ContextLock::ContextLock(grt_context_t* ctx) {
  auto& c = require_ctx(ctx, "gaudirt::capi::ContextLock");
  c.ctx_mu.lock();
  mu_ = &c.ctx_mu;
}

ContextLock::~ContextLock() noexcept {
  if (mu_) {
    static_cast<std::recursive_mutex*>(mu_)->unlock();
    mu_ = nullptr;
  }
}

ContextLock::ContextLock(ContextLock&& other) noexcept
    : mu_(std::exchange(other.mu_, nullptr)) {}

ContextLock& ContextLock::operator=(ContextLock&& other) noexcept {
  if (this != &other) {
    if (mu_) {
      static_cast<std::recursive_mutex*>(mu_)->unlock();
    }
    mu_ = std::exchange(other.mu_, nullptr);
  }
  return *this;
}

Device& device(grt_context_t* ctx) {
  return *require_ctx(ctx, "gaudirt::capi::device").dev;
}

Stream& stream(grt_context_t* ctx) {
  auto& c = require_ctx(ctx, "gaudirt::capi::stream");
  std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
  if (!c.stream.is_capturing()) {
    c.flush_pending_dma();
  }
  return c.stream;
}

ops::KernelCache& kernel_cache(grt_context_t* ctx) {
  return require_ctx(ctx, "gaudirt::capi::kernel_cache").cache;
}

SramArena& sram_arena(grt_context_t* ctx) {
  return require_ctx(ctx, "gaudirt::capi::sram_arena").sram;
}

Event record_submission(grt_context_t* ctx,
                        const std::vector<uint64_t>& read_addrs,
                        const std::vector<uint64_t>& write_addrs,
                        std::vector<Buffer> temp_bufs) {
  auto& c = require_ctx(ctx, "gaudirt::capi::record_submission");
  std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
  return c.record_submission(read_addrs, write_addrs, std::move(temp_bufs));
}

void track_op(grt_context_t* ctx,
              const std::vector<grt_operand_span_t>& read_spans,
              const std::vector<grt_operand_span_t>& write_spans,
              size_t op_sram_bytes) {
  auto& c = require_ctx(ctx, "gaudirt::capi::track_op");
  std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
  c.track_op_operands(read_spans.data(), read_spans.size(),
                      write_spans.data(), write_spans.size(),
                      op_sram_bytes);
}

void wait_for_host_write(grt_context_t* ctx, uint64_t addr, size_t bytes) {
  auto& c = require_ctx(ctx, "gaudirt::capi::wait_for_host_write");
  std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
  c.wait_for_host_write(addr, bytes);
}

void wait_for_readback(grt_context_t* ctx, uint64_t addr, size_t bytes) {
  auto& c = require_ctx(ctx, "gaudirt::capi::wait_for_readback");
  std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
  c.wait_for_readback(addr, bytes);
}

}  // namespace gaudirt::capi

namespace gaudirt::capi_internal {

void clear_error() noexcept { clear_last_error(); }
void set_error(const char* msg) noexcept { set_last_error(msg ? msg : ""); }
int32_t translate_exc(const std::exception& e) noexcept { return translate_exception(e); }

gaudirt::Stream& stream_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  auto& c = *ctx->impl;
  if (!c.stream.is_capturing()) {
    c.flush_pending_dma();
  }
  return c.stream;
}

gaudirt::ops::KernelCache& cache_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  return ctx->impl->cache;
}

gaudirt::SramArena& sram_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  return ctx->impl->sram;
}

gaudirt::AddrRef arm_oob_flag_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  auto& c = *ctx->impl;
  if (c.stream.is_capturing()) {
    c.capture.uses_oob_flag = true;
  } else {
    c.oob_armed.store(true, std::memory_order_release);
  }
  return gaudirt::AddrRef(c.oob_flag_buf.addr());
}

}  // namespace gaudirt::capi_internal

// =============================================================================
// Pure C11 Shared Native Runtime ABI (`gaudirt/c_api.h`)
// =============================================================================

extern "C" {

uint32_t grt_c_api_version(void) {
  return GRT_C_API_VERSION;
}

size_t grt_dtype_size(uint32_t dtype) {
  switch (dtype) {
    case GRT_DTYPE_FP32:
    case GRT_DTYPE_INT32:
      return 4u;
    case GRT_DTYPE_BF16:
    case GRT_DTYPE_FP16:
      return 2u;
    case GRT_DTYPE_FP8_143:
    case GRT_DTYPE_FP8_152:
    case GRT_DTYPE_UINT8:
      return 1u;
    default:
      return 0u;
  }
}

const char* grt_last_error(void) {
  return g_last_error.c_str();
}

int32_t grt_context_create(uint32_t module_id,
                           const char* aot_dir,
                           const char* include_dir,
                           const char* cache_dir,
                           grt_context_t** out_ctx) {
  clear_last_error();
  if (!out_ctx) {
    set_last_error("grt_context_create: out_ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  try {
    gaudirt::ops::KernelCacheOptions opts{};
    if (aot_dir && aot_dir[0] != '\0') opts.aot_kernel_dir = aot_dir;
    if (include_dir && include_dir[0] != '\0') opts.include_dir = include_dir;
    if (cache_dir && cache_dir[0] != '\0') opts.jit_cache_dir = cache_dir;
    auto impl = std::make_shared<GrtContextImpl>(module_id, std::move(opts));
    *out_ctx = new grt_context_t{std::move(impl)};
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_context_retain(grt_context_t* ctx, grt_context_t** out_ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_ctx) {
    set_last_error("grt_context_retain: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  try {
    ctx->impl->handle_refcount.fetch_add(1u, std::memory_order_relaxed);
    *out_ctx = new grt_context_t{ctx->impl};
    return GRT_OK;
  } catch (const std::exception& e) {
    ctx->impl->handle_refcount.fetch_sub(1u, std::memory_order_relaxed);
    return translate_exception(e);
  }
}

void grt_context_destroy(grt_context_t* ctx) {
  if (!ctx) return;
  if (ctx->impl) {
    const uint32_t prev = ctx->impl->handle_refcount.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev == 1u) {
      try {
        std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
        if (ctx->impl->stream.is_capturing()) {
          ctx->impl->stream.abort_capture();
          ctx->impl->capture.reset();
        }
        ctx->impl->active_capture_id.store(0ull, std::memory_order_release);
        ctx->impl->sync();
      } catch (...) {
      }
    }
  }
  delete ctx;
}

uint64_t grt_context_id(const grt_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->context_id : 0ull;
}

uint32_t grt_context_module_id(const grt_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->module_id : 0u;
}

uint32_t grt_context_handle_count(const grt_context_t* ctx) {
  return (ctx && ctx->impl)
             ? ctx->impl->handle_refcount.load(std::memory_order_acquire)
             : 0u;
}

void grt_context_lock(grt_context_t* ctx) {
  if (ctx && ctx->impl) {
    ctx->impl->ctx_mu.lock();
  }
}

void grt_context_unlock(grt_context_t* ctx) {
  if (ctx && ctx->impl) {
    ctx->impl->ctx_mu.unlock();
  }
}

int32_t grt_context_sync(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_context_sync: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    ctx->impl->sync();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_context_check_and_clear_oob(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_context_check_and_clear_oob: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  auto& c = *ctx->impl;
  // Lock-free, zero-PDMA fast path when no OOB-checked indexing op ran since last check.
  if (!c.oob_armed.load(std::memory_order_acquire)) {
    return GRT_OK;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      return GRT_OK;
    }
    if (!c.oob_armed.load(std::memory_order_acquire)) {
      return GRT_OK;
    }
    c.flush_pending_dma();
    c.stream.sync();
    uint32_t words[GrtContextImpl::kOobFlagLines * 64u];
    c.dev->copy_d2h(words, c.oob_flag_buf.addr(), sizeof(words));
    bool tripped = false;
    for (size_t line = 0u; line < GrtContextImpl::kOobFlagLines; ++line) {
      if (words[line * 64u] != 0u) {
        tripped = true;
        break;
      }
    }
    c.oob_armed.store(false, std::memory_order_release);
    if (tripped) {
      c.dev->memset_u32(c.oob_flag_buf.addr(), 0u, sizeof(words));
      set_last_error("device indexing operation encountered an out-of-bounds index");
      return GRT_ERR_OUT_OF_RANGE;
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t grt_context_sram_base_addr(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  return ctx->impl->sram.base();
}

uint64_t grt_context_last_submit_seq(const grt_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->submit_seq.load(std::memory_order_acquire) : 0ull;
}

uint64_t grt_context_poll_completed_seq(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) return 0ull;
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    ctx->impl->reap_completed();
  } catch (const std::exception& e) {
    set_last_error(e.what());
  } catch (...) {
    set_last_error("grt_context_poll_completed_seq: unknown error");
  }
  return ctx->impl->completed_seq.load(std::memory_order_acquire);
}

uint64_t grt_context_sram_capacity(const grt_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->sram.capacity()) : 0ull;
}

uint64_t grt_context_sram_used(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  return static_cast<uint64_t>(ctx->impl->sram.used());
}

int32_t grt_sram_mark(const grt_context_t* ctx, size_t* out_mark) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_mark) {
    set_last_error("grt_sram_mark: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  *out_mark = ctx->impl->sram.mark();
  return GRT_OK;
}

int32_t grt_sram_restore(grt_context_t* ctx, size_t mark) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_sram_restore: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    ctx->impl->sram.restore(mark);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_sram_prefetch(grt_context_t* ctx,
                          grt_addr_t hbm_src,
                          size_t bytes,
                          size_t alignment,
                          uint64_t* out_sram_addr) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_sram_addr) {
    set_last_error("grt_sram_prefetch: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_sram_addr = 0ull;
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      c.flush_pending_dma();
    }
    const size_t eff_align = (alignment == 0u) ? 256u : alignment;
    const gaudirt::AddrRef src_ref(
        hbm_src.addr, hbm_src.graph_id, hbm_src.patch_id, hbm_src.patch_offset);
    const gaudirt::SramSlice sl =
        c.stream.prefetch_to_sram(c.sram, src_ref, bytes, eff_align);
    if (bytes > 0u) {
      const grt_operand_span_t rd{hbm_src, bytes};
      // prefetch_to_sram() already advanced c.sram.used(); pass 0 so track_op_operands
      // does not double-count sram.used() when computing capture.peak_sram_bytes.
      c.track_op_operands(&rd, 1u, nullptr, 0u, 0u);
    }
    *out_sram_addr = sl.addr;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t grt_context_hbm_allocated_bytes(const grt_context_t* ctx) {
  return (ctx && ctx->impl)
             ? static_cast<uint64_t>(ctx->impl->hbm_allocated_bytes.load(std::memory_order_acquire))
             : 0ull;
}

uint64_t grt_context_hbm_peak_bytes(const grt_context_t* ctx) {
  return (ctx && ctx->impl)
             ? static_cast<uint64_t>(ctx->impl->hbm_peak_bytes.load(std::memory_order_acquire))
             : 0ull;
}

int32_t grt_context_hbm_mem_info(grt_context_t* ctx,
                                 uint64_t* out_free_bytes,
                                 uint64_t* out_total_bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_free_bytes || !out_total_bytes) {
    set_last_error("grt_context_hbm_mem_info: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    ctx->impl->reap_completed();
    uint64_t free_b = 0ull, total_b = 0ull;
    ctx->impl->dev->mem_get_info(free_b, total_b);
    *out_free_bytes = free_b;
    *out_total_bytes = total_b;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_context_is_capturing(const grt_context_t* ctx) {
  return (ctx && ctx->impl &&
          ctx->impl->active_capture_id.load(std::memory_order_acquire) != 0ull)
             ? 1
             : 0;
}

int32_t grt_context_is_eager_batching(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0;
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  return ctx->impl->stream.is_eager_batching() ? 1 : 0;
}

uint64_t grt_context_capture_id(const grt_context_t* ctx) {
  return (ctx && ctx->impl)
             ? ctx->impl->active_capture_id.load(std::memory_order_acquire)
             : 0ull;
}

uint64_t grt_context_captured_tpc_ops(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  return static_cast<uint64_t>(ctx->impl->stream.captured_tpc_ops());
}

uint64_t grt_context_captured_mme_ops(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  return static_cast<uint64_t>(ctx->impl->stream.captured_mme_ops());
}

int32_t grt_context_pin_external(grt_context_t* ctx,
                                 uint64_t expected_capture_id,
                                 void* opaque,
                                 grt_release_fn_t release_fn) {
  clear_last_error();
  if (!ctx || !ctx->impl || !release_fn) {
    set_last_error("grt_context_pin_external: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (expected_capture_id != 0ull) {
      if (!c.stream.is_capturing() || c.capture.capture_id != expected_capture_id) {
        throw std::invalid_argument(
            "grt_context_pin_external: expected_capture_id does not match active capture");
      }
      auto pin = std::make_shared<ExternalPin>(nullptr, nullptr);
      gaudirt::detail::run_external_pin_commit(
          pin,
          [&]() { c.capture.fixed_exts.push_back(pin); },
          []() noexcept {},
          [&](std::shared_ptr<ExternalPin>& p) noexcept {
            p->opaque = opaque;
            p->release_fn = release_fn;
          },
          []() noexcept {});
      return GRT_OK;
    }
    if (c.stream.is_capturing()) {
      throw std::invalid_argument(
          "grt_context_pin_external: context is capturing; pass active capture_id");
    }
    if (c.inflight.empty()) {
      release_fn(opaque);
      return GRT_OK;
    }
    auto pin = std::make_shared<ExternalPin>(nullptr, nullptr);
    gaudirt::detail::run_external_pin_commit(
        pin,
        [&]() { c.inflight.back().keep_externals.push_back(pin); },
        []() noexcept {},
        [&](std::shared_ptr<ExternalPin>& p) noexcept {
          p->opaque = opaque;
          p->release_fn = release_fn;
        },
        []() noexcept {});
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_context_track_op(grt_context_t* ctx,
                             const grt_operand_span_t* read_spans,
                             size_t num_reads,
                             const grt_operand_span_t* write_spans,
                             size_t num_writes,
                             size_t op_sram_bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_context_track_op: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  if ((num_reads > 0u && !read_spans) || (num_writes > 0u && !write_spans)) {
    set_last_error("grt_context_track_op: null span array with non-zero count");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    ctx->impl->track_op_operands(read_spans, num_reads, write_spans, num_writes, op_sram_bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_buffer_alloc(grt_context_t* ctx, size_t bytes, grt_buffer_t** out_buf) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_buf) {
    set_last_error("grt_buffer_alloc: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_buf = nullptr;
  try {
    if (bytes == 0u) {
      throw std::invalid_argument("grt_buffer_alloc: bytes must be > 0");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    c.reap_completed();
    auto bimpl = std::make_shared<GrtBufferImpl>(ctx->impl, c.dev->alloc_hbm(bytes));
    c.live_buffers[bimpl->base_addr] = LiveBufEntry{bimpl.get(), bimpl};
    const size_t new_alloc =
        c.hbm_allocated_bytes.load(std::memory_order_relaxed) + bimpl->size;
    c.hbm_allocated_bytes.store(new_alloc, std::memory_order_release);
    if (new_alloc > c.hbm_peak_bytes.load(std::memory_order_relaxed)) {
      c.hbm_peak_bytes.store(new_alloc, std::memory_order_release);
    }
    *out_buf = new grt_buffer_t{ctx->impl, std::move(bimpl)};
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_buffer_free(grt_buffer_t* buf) {
  if (!buf) return;
  auto owner = buf->owner;
  if (owner) {
    std::lock_guard<std::recursive_mutex> lk(owner->ctx_mu);
    delete buf;
    try {
      owner->reap_completed();
    } catch (...) {
    }
    return;
  }
  delete buf;
}

uint64_t grt_buffer_addr(const grt_buffer_t* buf) {
  return (buf && buf->impl) ? buf->impl->base_addr : 0ull;
}

size_t grt_buffer_size(const grt_buffer_t* buf) {
  return (buf && buf->impl) ? buf->impl->size : 0u;
}

int32_t grt_copy_h2d(grt_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (dst_addr == 0ull || !src))) {
    set_last_error("grt_copy_h2d: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) {
      auto& c = *ctx->impl;
      std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
      if (c.stream.is_capturing()) {
        throw std::runtime_error(
            "grt_copy_h2d: host-to-device PDMA copy is not allowed during active Stream Capture");
      }
      if (c.has_active_lease_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            "grt_copy_h2d: destination overlaps an active exclusive workspace lease");
      }
      c.wait_for_host_write(dst_addr, bytes);
      c.dev->copy_h2d(dst_addr, src, bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_copy_d2h(grt_context_t* ctx, void* dst, uint64_t src_addr, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (src_addr == 0ull || !dst))) {
    set_last_error("grt_copy_d2h: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) {
      auto& c = *ctx->impl;
      std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
      if (c.stream.is_capturing()) {
        throw std::runtime_error(
            "grt_copy_d2h: device-to-host PDMA readback is not allowed during active Stream Capture");
      }
      c.wait_for_readback(src_addr, bytes);
      c.dev->copy_d2h(dst, src_addr, bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_copy_h2d_async(grt_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (dst_addr == 0ull || !src))) {
    set_last_error("grt_copy_h2d_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (bytes == 0u) return GRT_OK;
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          "grt_copy_h2d_async: host-to-device PDMA copy is not allowed during active Stream Capture");
    }
    if (c.has_active_lease_overlap(dst_addr, bytes)) {
      throw std::invalid_argument(
          "grt_copy_h2d_async: destination overlaps an active exclusive workspace lease");
    }
    c.flush_pending_d2h_batch();
    // Large host uploads (e.g. weight tensors > 4 MiB) bypass the 8 MiB staging ring cleanly.
    if (bytes > kAsyncTxRingBytes / 2u) {
      c.wait_for_host_write(dst_addr, bytes);
      c.dev->copy_h2d(dst_addr, src, bytes);
      return GRT_OK;
    }

    // Flush existing batch if WAW destination overlap or max batch count is reached.
    bool dst_overlap = false;
    for (const auto& e : c.pending_h2d) {
      if (intervals_overlap_u64(e.dst_dev_addr, e.bytes, dst_addr, bytes)) {
        dst_overlap = true;
        break;
      }
    }
    if (dst_overlap || c.pending_h2d.size() >= kMaxPendingH2DBatch) {
      c.flush_pending_h2d();
    }

    const auto [lo, hi] = c.reserve_tx_ring_slice(bytes);
    std::memcpy(static_cast<uint8_t*>(c.tx_ring.host_ptr) + lo, src, bytes);
    c.pending_h2d.push_back(PendingH2DEntry{
        c.tx_ring.dev_addr + lo, dst_addr, bytes, lo, hi,
        c.find_containing_buffer(dst_addr)});
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_copy_d2h_async(grt_context_t* ctx,
                           void* dst,
                           uint64_t src_addr,
                           size_t bytes,
                           void* dst_pin_opaque,
                           grt_release_fn_t dst_pin_release_fn) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (src_addr == 0ull || !dst))) {
    set_last_error("grt_copy_d2h_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          "grt_copy_d2h_async: device-to-host PDMA readback is not allowed during active Stream Capture");
    }
    if (bytes == 0u) {
      if (dst_pin_release_fn) {
        dst_pin_release_fn(dst_pin_opaque);
      }
      return GRT_OK;
    }
    c.flush_pending_h2d();

    // Large readbacks (> 2 MiB) fall back cleanly to synchronous PDMA and release pin immediately.
    if (bytes > kAsyncRxRingBytes / 2u) {
      c.wait_for_readback(src_addr, bytes);
      c.dev->copy_d2h(dst, src_addr, bytes);
      if (dst_pin_release_fn) {
        dst_pin_release_fn(dst_pin_opaque);
      }
      return GRT_OK;
    }

    // Pre-allocate unarmed pin so committing ownership after queuing is noexcept.
    std::shared_ptr<ExternalPin> pin_sp;
    if (dst_pin_release_fn) {
      pin_sp = std::make_shared<ExternalPin>(nullptr, nullptr);
    }

    if (c.pending_d2h_batch.size() >= kMaxPendingD2HBatch) {
      c.flush_pending_d2h_batch();
    }
    const auto [lo, hi] = c.reserve_rx_ring_slice(bytes);
    auto keep_src = c.find_containing_buffer(src_addr);
    const uint64_t rseq = c.d2h_submit_seq + 1ull;
    gaudirt::detail::run_external_pin_commit(
        pin_sp,
        [&]() {
          c.pending_d2h_batch.push_back(PendingD2HBatchEntry{
              rseq, c.rx_ring.dev_addr + lo, src_addr, bytes, lo, hi, dst,
              pin_sp, std::move(keep_src)});
        },
        []() noexcept {},
        [&](std::shared_ptr<ExternalPin>& p) noexcept {
          c.d2h_submit_seq = rseq;
          if (p) {
            p->opaque = dst_pin_opaque;
            p->release_fn = dst_pin_release_fn;
          }
        },
        [&]() { c.reap_completed_d2h_nonblocking(); });
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_memset_u32(grt_context_t* ctx, uint64_t dst_addr, uint32_t value, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && dst_addr == 0ull)) {
    set_last_error("grt_memset_u32: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) {
      auto& c = *ctx->impl;
      std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
      if (c.stream.is_capturing()) {
        throw std::runtime_error(
            "grt_memset_u32: PDMA memset is not allowed during active Stream Capture");
      }
      if (c.has_active_lease_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            "grt_memset_u32: destination overlaps an active exclusive workspace lease");
      }
      c.wait_for_host_write(dst_addr, bytes);
      c.dev->memset_u32(dst_addr, value, bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_copy_d2d(grt_context_t* ctx, uint64_t dst_addr, uint64_t src_addr, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (dst_addr == 0ull || src_addr == 0ull))) {
    set_last_error("grt_copy_d2d: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (bytes == 0u) return GRT_OK;
    gaudirt::detail::validate_dma_range(dst_addr, bytes, "grt_copy_d2d(dst)");
    gaudirt::detail::validate_dma_range(src_addr, bytes, "grt_copy_d2d(src)");
    if (dst_addr == src_addr) return GRT_OK;
    if (intervals_overlap_u64(dst_addr, bytes, src_addr, bytes)) {
      throw std::invalid_argument(
          "grt_copy_d2d: overlapping distinct source and destination ranges are not supported");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      c.flush_pending_dma();
    }
    if (c.has_active_lease_overlap(dst_addr, bytes)) {
      throw std::invalid_argument(
          "grt_copy_d2d: destination overlaps an active exclusive workspace lease");
    }
    // Chunk into <= 512 MiB 2D EDMA transfers (rows striped across all 5 EDMA engines).
    constexpr size_t kMaxChunk = 512ull * 1024ull * 1024ull;
    constexpr uint32_t kRowStripe = 4096u;
    size_t off = 0u;
    while (off < bytes) {
      const size_t rem = bytes - off;
      const size_t chunk = std::min(rem, kMaxChunk);
      const size_t full_rows = chunk / kRowStripe;
      if (full_rows > 0u) {
        gaudirt::EdmaCopy2DParams ep{};
        ep.dst = gaudirt::AddrRef(dst_addr + off);
        ep.src = gaudirt::AddrRef(src_addr + off);
        ep.row_bytes = kRowStripe;
        ep.rows = static_cast<uint32_t>(full_rows);
        c.stream.edma_copy_2d(ep);
        off += full_rows * kRowStripe;
      } else {
        gaudirt::EdmaCopy2DParams ep{};
        ep.dst = gaudirt::AddrRef(dst_addr + off);
        ep.src = gaudirt::AddrRef(src_addr + off);
        ep.row_bytes = static_cast<uint32_t>(chunk);
        ep.rows = 1u;
        c.stream.edma_copy_2d(ep);
        off += chunk;
      }
    }
    const grt_operand_span_t rd{grt_addr_t{src_addr, 0ull, 0u, 0ll}, bytes};
    const grt_operand_span_t wr{grt_addr_t{dst_addr, 0ull, 0u, 0ll}, bytes};
    c.track_op_operands(&rd, 1u, &wr, 1u, 0u);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_host_register(grt_context_t* ctx,
                          void* host_ptr,
                          size_t bytes,
                          uint64_t* out_dev_addr,
                          grt_host_mapping_t** out_mapping) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_dev_addr || !out_mapping || (bytes > 0u && !host_ptr)) {
    set_last_error("grt_host_register: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_dev_addr = 0ull;
  *out_mapping = nullptr;
  try {
    auto& c = *ctx->impl;
    gaudirt::HostMapping mapping = c.dev->register_host_memory(host_ptr, bytes);
    const uint64_t dev_va = mapping.dev_addr;
    auto handle = std::make_unique<grt_host_mapping_t>();
    handle->owner = ctx->impl;
    handle->owned_buf = false;
    handle->borrowed = std::move(mapping);
    *out_dev_addr = dev_va;
    *out_mapping = handle.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_host_unregister(grt_host_mapping_t* mapping) {
  if (!mapping) return;
  auto owner = std::move(mapping->owner);
  if (owner) {
    std::lock_guard<std::recursive_mutex> lk(owner->ctx_mu);
    bool sync_ok = true;
    try {
      owner->sync();
    } catch (...) {
      sync_ok = false;
    }
    if (!sync_ok && owner->dev) {
      // Do NOT unmap PMMU while PDMA may still reference this host mapping (F7.3).
      if (mapping->borrowed) {
        mapping->borrowed_qslot.bundle() = std::move(mapping->borrowed);
        gaudirt::detail::device_quarantine_host_mapping(*owner->dev, mapping->borrowed_qslot);
      }
      if (mapping->owned) {
        mapping->owned_qslot.bundle() = std::move(mapping->owned);
        gaudirt::detail::device_quarantine_host_buffer(*owner->dev, mapping->owned_qslot);
      }
    }
  }
  mapping->borrowed.reset();
  mapping->owned.reset();
  delete mapping;
}

int32_t grt_host_alloc_pinned(grt_context_t* ctx,
                              size_t bytes,
                              void** out_host_ptr,
                              uint64_t* out_dev_addr,
                              grt_host_mapping_t** out_mapping) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_host_ptr || !out_dev_addr || !out_mapping) {
    set_last_error("grt_host_alloc_pinned: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_host_ptr = nullptr;
  *out_dev_addr = 0ull;
  *out_mapping = nullptr;
  try {
    auto& c = *ctx->impl;
    gaudirt::HostBuffer buf = c.dev->alloc_host_pinned(bytes);
    void* hptr = buf.host_ptr;
    const uint64_t dev_va = buf.dev_addr;
    auto handle = std::make_unique<grt_host_mapping_t>();
    handle->owner = ctx->impl;
    handle->owned_buf = true;
    handle->owned = std::move(buf);
    *out_host_ptr = hptr;
    *out_dev_addr = dev_va;
    *out_mapping = handle.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_host_free_pinned(grt_host_mapping_t* mapping) {
  if (!mapping) return;
  mapping->owned.reset();
  mapping->borrowed.reset();
  delete mapping;
}

int32_t grt_host_mapping_is_hugepage(const grt_host_mapping_t* mapping) {
  if (!mapping) return 0;
  return (mapping->owned_buf ? mapping->owned.is_hugepage_mapped()
                             : mapping->borrowed.is_hugepage_mapped())
             ? 1
             : 0;
}

}  // extern "C"

namespace {

void set_last_error_from_eptr(const std::exception_ptr& err, const char* fallback) noexcept {
  if (!err) {
    set_last_error(fallback);
    return;
  }
  try {
    std::rethrow_exception(err);
  } catch (const std::exception& e) {
    set_last_error(e.what());
  } catch (...) {
    set_last_error(fallback);
  }
}

int32_t copy_h2d_pinned_async_impl(grt_context_t* ctx,
                                   uint64_t dst_addr,
                                   uint64_t src_host_dev_va,
                                   size_t bytes,
                                   void* src_pin_opaque,
                                   grt_release_fn_t src_pin_release_fn,
                                   bool allow_inflight_error,
                                   const char* api_name) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (dst_addr == 0ull || src_host_dev_va == 0ull))) {
    set_last_error((std::string(api_name) + ": null argument").c_str());
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          std::string(api_name) +
          ": host-to-device PDMA copy is not allowed during active Stream Capture");
    }
    if (bytes > 0u && c.has_active_lease_overlap(dst_addr, bytes)) {
      throw std::invalid_argument(
          std::string(api_name) +
          ": destination overlaps an active exclusive workspace lease");
    }
    if (bytes == 0u) {
      if (src_pin_release_fn) {
        src_pin_release_fn(src_pin_opaque);
      }
      return GRT_OK;
    }

    // Pre-allocate unarmed pin and single-node staged TxTicket list BEFORE issuing
    // copy_h2d so both commit and fault quarantine are O(1), noexcept, and zero-alloc.
    std::shared_ptr<ExternalPin> pin_sp;
    if (src_pin_release_fn) {
      pin_sp = std::make_shared<ExternalPin>(nullptr, nullptr);
    }

    c.flush_pending_dma();
    c.ensure_h2d_stream();

    std::vector<std::shared_ptr<GrtBufferImpl>> keep_bufs;
    if (auto sp = c.find_containing_buffer(dst_addr)) {
      keep_bufs.push_back(std::move(sp));
    }
    std::vector<std::shared_ptr<ExternalPin>> keep_exts;
    if (pin_sp) {
      keep_exts.push_back(pin_sp);
    }
    std::list<TxTicket> staged;
    staged.push_back(
        TxTicket{0u, 0u, gaudirt::Event{}, std::move(keep_bufs), std::move(keep_exts)});

    std::atomic_thread_fence(std::memory_order_release);

    // Hardware-order DmaH2D AFTER active Compute, Comm, and DmaD2H work (zero CPU blocking).
    c.h2d_stream->wait(c.stream.record());
    for (const auto& ce : c.last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        c.h2d_stream->wait(ce);
      }
    }
    if (c.last_d2h_ev.valid() && !c.last_d2h_ev.is_complete()) {
      c.h2d_stream->wait(c.last_d2h_ev);
    }
    // Pre-reserve Compute consumer wait so post-submit record+wait is strictly noexcept.
    gaudirt::detail::stream_prepare_wait_producer(c.stream, *c.h2d_stream);

    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_staged_dma_commit(
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*c.h2d_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*c.h2d_stream); },
        [&]() { c.h2d_stream->copy_h2d(dst_addr, src_host_dev_va, bytes); },
        [&]() { c.h2d_stream->sync(); },
        [&]() noexcept {
          gaudirt::Event tx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*c.h2d_stream, c.stream);
          c.last_h2d_ev = tx_ev;
          staged.front().ev = std::move(tx_ev);
          if (pin_sp) {
            pin_sp->opaque = src_pin_opaque;
            pin_sp->release_fn = src_pin_release_fn;
          }
          c.tx_tickets.splice(c.tx_tickets.end(), staged);
        },
        [&]() noexcept {
          gaudirt::detail::stream_fault_and_quarantine(*c.h2d_stream);
          if (pin_sp) {
            pin_sp->opaque = src_pin_opaque;
            pin_sp->release_fn = src_pin_release_fn;
          }
          c.deferred_tx_tickets.splice(c.deferred_tx_tickets.end(), staged);
          c.any_dma_quarantined = true;
        },
        [&]() { c.reap_tx_tickets(); },
        &err);
    if (outcome == gaudirt::detail::DmaCommitOutcome::Accepted) {
      return GRT_OK;
    }
    if (outcome == gaudirt::detail::DmaCommitOutcome::Indeterminate) {
      set_last_error_from_eptr(err, "pinned H2D PDMA faulted while possibly in flight");
      if (!allow_inflight_error && src_pin_release_fn != nullptr) {
        std::fprintf(stderr,
                     "[GaudiRT FATAL] %s: undrainable indeterminate H2D PDMA fault; "
                     "legacy 2-state API cannot return safely without risking caller "
                     "use-after-free (use grt_copy_h2d_pinned_async_v2 + GRT_ERR_INFLIGHT)\n",
                     api_name);
        std::abort();
      }
      return allow_inflight_error ? GRT_ERR_INFLIGHT : GRT_ERR_RUNTIME;
    }
    if (err) std::rethrow_exception(err);
    return GRT_ERR_RUNTIME;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t copy_d2h_pinned_async_impl(grt_context_t* ctx,
                                   uint64_t dst_host_dev_va,
                                   uint64_t src_addr,
                                   size_t bytes,
                                   void* dst_pin_opaque,
                                   grt_release_fn_t dst_pin_release_fn,
                                   bool allow_inflight_error,
                                   const char* api_name) {
  clear_last_error();
  if (!ctx || !ctx->impl || (bytes > 0u && (src_addr == 0ull || dst_host_dev_va == 0ull))) {
    set_last_error((std::string(api_name) + ": null argument").c_str());
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          std::string(api_name) +
          ": device-to-host PDMA readback is not allowed during active Stream Capture");
    }
    if (bytes == 0u) {
      if (dst_pin_release_fn) {
        dst_pin_release_fn(dst_pin_opaque);
      }
      return GRT_OK;
    }

    // Pre-allocate unarmed pin and single-node staged PendingD2H list BEFORE issuing
    // copy_d2h so both commit and fault quarantine are O(1), noexcept, and zero-alloc.
    std::shared_ptr<ExternalPin> pin_sp;
    if (dst_pin_release_fn) {
      pin_sp = std::make_shared<ExternalPin>(nullptr, nullptr);
    }

    c.flush_pending_dma();
    c.ensure_d2h_stream();

    auto keep_src = c.find_containing_buffer(src_addr);
    const uint64_t rseq = c.d2h_submit_seq + 1ull;
    std::list<PendingD2H> staged;
    staged.push_back(PendingD2H{
        rseq, 0u, 0u, nullptr, 0u, gaudirt::Event{}, pin_sp, std::move(keep_src)});

    // Hardware-order DmaD2H AFTER active Compute, H2D, and Comm work (zero CPU blocking).
    c.d2h_stream->wait(c.stream.record());
    if (c.last_h2d_ev.valid() && !c.last_h2d_ev.is_complete()) {
      c.d2h_stream->wait(c.last_h2d_ev);
    }
    for (const auto& ce : c.last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        c.d2h_stream->wait(ce);
      }
    }
    // Pre-reserve Compute WAR consumer wait so post-submit record+wait is strictly noexcept.
    gaudirt::detail::stream_prepare_wait_producer(c.stream, *c.d2h_stream);

    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_staged_dma_commit(
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*c.d2h_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*c.d2h_stream); },
        [&]() { c.d2h_stream->copy_d2h(dst_host_dev_va, src_addr, bytes); },
        [&]() { c.d2h_stream->sync(); },
        [&]() noexcept {
          gaudirt::Event rx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*c.d2h_stream, c.stream);
          c.last_d2h_ev = rx_ev;
          staged.front().ev = std::move(rx_ev);
          c.d2h_submit_seq = rseq;
          if (pin_sp) {
            pin_sp->opaque = dst_pin_opaque;
            pin_sp->release_fn = dst_pin_release_fn;
          }
          c.pending_d2h.splice(c.pending_d2h.end(), staged);
        },
        [&]() noexcept {
          gaudirt::detail::stream_fault_and_quarantine(*c.d2h_stream);
          if (pin_sp) {
            pin_sp->opaque = dst_pin_opaque;
            pin_sp->release_fn = dst_pin_release_fn;
          }
          c.deferred_pending_d2h.splice(c.deferred_pending_d2h.end(), staged);
          c.any_dma_quarantined = true;
        },
        [&]() { c.reap_completed_d2h_nonblocking(); },
        &err);
    if (outcome == gaudirt::detail::DmaCommitOutcome::Accepted) {
      return GRT_OK;
    }
    if (outcome == gaudirt::detail::DmaCommitOutcome::Indeterminate) {
      set_last_error_from_eptr(err, "pinned D2H PDMA faulted while possibly in flight");
      if (!allow_inflight_error && dst_pin_release_fn != nullptr) {
        std::fprintf(stderr,
                     "[GaudiRT FATAL] %s: undrainable indeterminate D2H PDMA fault; "
                     "legacy 2-state API cannot return safely without risking caller "
                     "use-after-free (use grt_copy_d2h_pinned_async_v2 + GRT_ERR_INFLIGHT)\n",
                     api_name);
        std::abort();
      }
      return allow_inflight_error ? GRT_ERR_INFLIGHT : GRT_ERR_RUNTIME;
    }
    if (err) std::rethrow_exception(err);
    return GRT_ERR_RUNTIME;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

}  // namespace

extern "C" {

int32_t grt_copy_h2d_pinned_async_v2(grt_context_t* ctx,
                                     uint64_t dst_addr,
                                     uint64_t src_host_dev_va,
                                     size_t bytes,
                                     void* src_pin_opaque,
                                     grt_release_fn_t src_pin_release_fn) {
  return copy_h2d_pinned_async_impl(ctx, dst_addr, src_host_dev_va, bytes,
                                    src_pin_opaque, src_pin_release_fn,
                                    /*allow_inflight_error=*/true,
                                    "grt_copy_h2d_pinned_async_v2");
}

int32_t grt_copy_d2h_pinned_async_v2(grt_context_t* ctx,
                                     uint64_t dst_host_dev_va,
                                     uint64_t src_addr,
                                     size_t bytes,
                                     void* dst_pin_opaque,
                                     grt_release_fn_t dst_pin_release_fn) {
  return copy_d2h_pinned_async_impl(ctx, dst_host_dev_va, src_addr, bytes,
                                    dst_pin_opaque, dst_pin_release_fn,
                                    /*allow_inflight_error=*/true,
                                    "grt_copy_d2h_pinned_async_v2");
}

int32_t grt_copy_h2d_pinned_async(grt_context_t* ctx,
                                  uint64_t dst_addr,
                                  uint64_t src_host_dev_va,
                                  size_t bytes,
                                  void* src_pin_opaque,
                                  grt_release_fn_t src_pin_release_fn) {
  return copy_h2d_pinned_async_impl(ctx, dst_addr, src_host_dev_va, bytes,
                                    src_pin_opaque, src_pin_release_fn,
                                    /*allow_inflight_error=*/false,
                                    "grt_copy_h2d_pinned_async");
}

int32_t grt_copy_d2h_pinned_async(grt_context_t* ctx,
                                  uint64_t dst_host_dev_va,
                                  uint64_t src_addr,
                                  size_t bytes,
                                  void* dst_pin_opaque,
                                  grt_release_fn_t dst_pin_release_fn) {
  return copy_d2h_pinned_async_impl(ctx, dst_host_dev_va, src_addr, bytes,
                                    dst_pin_opaque, dst_pin_release_fn,
                                    /*allow_inflight_error=*/false,
                                    "grt_copy_d2h_pinned_async");
}

int32_t grt_lease_create(grt_context_t* ctx,
                         uint64_t addr,
                         size_t bytes,
                         grt_lease_t** out_lease) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_lease || addr == 0ull) {
    set_last_error("grt_lease_create: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_lease = nullptr;
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (bytes > 0u && c.has_active_lease_overlap(addr, bytes)) {
      throw std::invalid_argument(
          "grt_lease_create: workspace range overlaps an active exclusive lease; "
          "give concurrent owners disjoint workspace buffers or byte_slice() ranges, "
          "or destroy the previous owner first");
    }
    auto st = std::make_shared<GrtLeaseState>();
    st->addr = addr;
    st->bytes = bytes;
    if (bytes > 0u) {
      c.active_leases.push_back(ActiveLeaseClaim{st.get(), addr, bytes});
    }
    auto handle = std::make_unique<grt_lease_t>();
    handle->owner = ctx->impl;
    handle->pinned_buf = c.find_containing_buffer(addr);
    handle->state = std::move(st);
    *out_lease = handle.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_lease_update(grt_lease_t* lease, size_t new_bytes, uint32_t bump_epoch) {
  clear_last_error();
  if (!lease || !lease->owner || !lease->state) {
    set_last_error("grt_lease_update: null lease");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *lease->owner;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (new_bytes > 0u &&
        c.has_active_lease_overlap(lease->state->addr, new_bytes, lease->state.get())) {
      throw std::invalid_argument(
          "grt_lease_update: resized workspace range overlaps another active exclusive lease");
    }
    lease->state->bytes = new_bytes;
    c.update_lease_claim(lease->state.get(), lease->state->addr, new_bytes);
    if (bump_epoch != 0u) {
      lease->state->topology_epoch.fetch_add(1ull, std::memory_order_acq_rel);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t grt_lease_epoch(const grt_lease_t* lease) {
  return (lease && lease->state) ? lease->state->topology_epoch.load(std::memory_order_acquire) : 0ull;
}

int32_t grt_lease_wait_and_copy_h2d(grt_lease_t* lease,
                                    const void* src,
                                    size_t copy_bytes,
                                    size_t drain_bytes) {
  clear_last_error();
  if (!lease || !lease->owner || !lease->state || (copy_bytes > 0u && !src)) {
    set_last_error("grt_lease_wait_and_copy_h2d: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *lease->owner;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    const size_t to_drain = std::max(drain_bytes, std::max(copy_bytes, lease->state->bytes));
    if (to_drain > 0u) {
      c.wait_for_host_write(lease->state->addr, to_drain);
    }
    if (copy_bytes > 0u) {
      c.dev->copy_h2d(lease->state->addr, src, copy_bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_lease_attach_to_capture(grt_context_t* ctx, grt_lease_t* lease) {
  clear_last_error();
  if (!ctx || !ctx->impl || !lease || !lease->owner || !lease->state) {
    set_last_error("grt_lease_attach_to_capture: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (ctx->impl.get() != lease->owner.get()) {
      throw std::invalid_argument(
          "grt_lease_attach_to_capture: lease belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      throw std::invalid_argument("grt_lease_attach_to_capture: context is not capturing");
    }
    c.capture.recorded_leases.push_back(RecordedLeaseDep{
        lease->state, lease->state->topology_epoch.load(std::memory_order_acquire)});
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_lease_destroy(grt_lease_t* lease) {
  delete lease;
}

int32_t grt_capture_begin(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_capture_begin: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    c.flush_pending_dma();
    c.stream.begin_capture();
    c.capture.reset();
    const uint64_t cap_id = g_next_capture_id.fetch_add(1ull, std::memory_order_relaxed);
    c.capture.capture_id = cap_id;
    c.capture.peak_sram_bytes = c.sram.used();
    c.active_capture_id.store(cap_id, std::memory_order_release);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_param_addr(grt_context_t* ctx,
                               uint64_t initial_addr,
                               grt_addr_t* out_param) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_param) {
    set_last_error("grt_capture_param_addr: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    gaudirt::AddrRef ref = c.stream.param_addr(initial_addr);
    TrackedPatchSlot ps{};
    ps.slot = ref.slot();
    ps.current_addr = initial_addr;
    if (initial_addr != 0ull) {
      ps.bound_buf = c.find_containing_buffer(initial_addr);
    }
    c.capture.patches[ref.patch_id] = std::move(ps);

    out_param->addr = ref.addr;
    out_param->graph_id = ref.graph_id;
    out_param->patch_id = ref.patch_id;
    out_param->patch_offset = ref.patch_offset;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_param_srf(grt_context_t* ctx,
                              uint32_t initial_val,
                              grt_patch_slot_t* out_slot) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_slot) {
    set_last_error("grt_capture_param_srf: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    gaudirt::SrfArg ref = c.stream.param_srf(initial_val);
    out_slot->graph_id = ref.graph_id;
    out_slot->patch_id = ref.patch_id;
    out_slot->reserved = 0u;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_param_edma_bytes(grt_context_t* ctx,
                                     size_t max_bytes,
                                     grt_patch_slot_t* out_slot) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_slot) {
    set_last_error("grt_capture_param_edma_bytes: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    gaudirt::EdmaBytesArg ref = c.stream.param_edma_bytes(max_bytes);
    out_slot->graph_id = ref.graph_id;
    out_slot->patch_id = ref.patch_id;
    out_slot->reserved = 0u;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_edma_copy_dynamic(grt_context_t* ctx,
                                      grt_addr_t dst_addr,
                                      grt_addr_t src_addr,
                                      grt_patch_slot_t bytes_slot,
                                      size_t max_bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_capture_edma_copy_dynamic: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    const gaudirt::EdmaBytesArg arg(max_bytes, bytes_slot.graph_id, bytes_slot.patch_id);
    c.stream.edma_copy(to_ref(dst_addr), to_ref(src_addr), arg);
    if (max_bytes > 0u) {
      const grt_operand_span_t rd{src_addr, max_bytes};
      const grt_operand_span_t wr{dst_addr, max_bytes};
      c.track_op_operands(&rd, 1u, &wr, 1u, 0u);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_param_comm_slices(grt_context_t* ctx,
                                      uint32_t world_size,
                                      const size_t* max_send_bytes,
                                      const size_t* max_recv_bytes,
                                      grt_patch_slot_t* out_slot) {
  clear_last_error();
  if (!ctx || !ctx->impl || !max_send_bytes || !out_slot) {
    set_last_error("grt_capture_param_comm_slices: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    gaudirt::CommSliceArg ref =
        c.stream.param_comm_slices(world_size, max_send_bytes, max_recv_bytes);
    c.capture.comm_slice_args[ref.patch_id] = ref;
    out_slot->graph_id = ref.graph_id;
    out_slot->patch_id = ref.patch_id;
    out_slot->reserved = 0u;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_comm_slice_bounds(const grt_context_t* ctx,
                                      grt_patch_slot_t slot,
                                      uint32_t* out_world_size,
                                      size_t* out_max_send_bytes,
                                      size_t* out_max_recv_bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_world_size || !out_max_send_bytes || !out_max_recv_bytes) {
    set_last_error("grt_capture_comm_slice_bounds: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    auto it = c.capture.comm_slice_args.find(slot.patch_id);
    if (slot.patch_id == 0u || it == c.capture.comm_slice_args.end() ||
        it->second.graph_id != slot.graph_id) {
      throw std::invalid_argument("grt_capture_comm_slice_bounds: invalid CommSlices PatchSlot");
    }
    const auto& ref = it->second;
    *out_world_size = ref.world_size;
    for (uint32_t r = 0u; r < ref.world_size; ++r) {
      out_max_send_bytes[r] = ref.max_send_bytes[r];
      out_max_recv_bytes[r] = ref.max_recv_bytes[r];
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_capture_end(grt_context_t* ctx, grt_graph_t** out_graph) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_graph) {
    set_last_error("grt_capture_end: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_graph = nullptr;
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    ActiveCaptureState cap = std::move(c.capture);
    c.capture.reset();
    gaudirt::GraphExec exec;
    try {
      exec = c.stream.end_capture();
      c.active_capture_id.store(0ull, std::memory_order_release);
    } catch (...) {
      if (!c.stream.is_capturing()) {
        c.active_capture_id.store(0ull, std::memory_order_release);
      }
      throw;
    }

    auto g = std::make_unique<grt_graph_t>();
    g->owner = ctx->impl;
    g->exec = std::move(exec);
    g->peak_capture_sram_bytes = cap.peak_sram_bytes;
    g->fixed_refs = cap.finalize_fixed_refs();
    g->recorded_leases = std::move(cap.recorded_leases);
    g->patches = std::move(cap.patches);
    g->uses_oob_flag = cap.uses_oob_flag;
    *out_graph = g.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_capture_abort(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
  ctx->impl->stream.abort_capture();
  ctx->impl->capture.reset();
  ctx->impl->active_capture_id.store(0ull, std::memory_order_release);
}

int32_t grt_graph_get_module_id(const grt_graph_t* graph, uint32_t* out_module_id) {
  clear_last_error();
  if (!graph || !graph->owner || !out_module_id) {
    set_last_error("grt_graph_get_module_id: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_module_id = graph->owner->module_id;
  return GRT_OK;
}

int32_t grt_graph_set_addr_checked_ctx(grt_graph_t* graph,
                                       const grt_context_t* tensor_ctx,
                                       grt_addr_t param,
                                       uint64_t new_addr,
                                       size_t buffer_bytes,
                                       void* external_opaque,
                                       grt_release_fn_t external_release_fn) {
  clear_last_error();
  if (!graph || !graph->owner || !tensor_ctx || !tensor_ctx->impl) {
    set_last_error("grt_graph_set_addr_checked_ctx: null graph or tensor context");
    return GRT_ERR_INVALID_ARG;
  }
  if (graph->owner.get() != tensor_ctx->impl.get()) {
    std::ostringstream oss;
    oss << "grt_graph_set_addr_checked_ctx: tensor belongs to device module "
        << tensor_ctx->impl->module_id << " (context " << tensor_ctx->impl->context_id
        << "), but graph belongs to device module " << graph->owner->module_id
        << " (context " << graph->owner->context_id << ")";
    set_last_error(oss.str());
    return GRT_ERR_INVALID_ARG;
  }
  return grt_graph_set_addr_checked(
      graph, param, new_addr, buffer_bytes, external_opaque, external_release_fn);
}

int32_t grt_graph_set_addr_checked(grt_graph_t* graph,
                                   grt_addr_t param,
                                   uint64_t new_addr,
                                   size_t buffer_bytes,
                                   void* external_opaque,
                                   grt_release_fn_t external_release_fn) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("grt_graph_set_addr_checked: null graph");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(graph->owner->ctx_mu);
    if (param.patch_id == 0u || param.graph_id == 0ull) {
      throw std::invalid_argument("grt_graph_set_addr: param is not a valid PatchParam");
    }
    if (param.patch_offset != 0ll) {
      throw std::invalid_argument(
          "grt_graph_set_addr: must bind the root PatchParam (patch_offset == 0), not a sliced view");
    }
    auto it = graph->patches.find(param.patch_id);
    if (it == graph->patches.end() || it->second.slot.graph_id != param.graph_id) {
      throw std::invalid_argument("grt_graph_set_addr: PatchParam does not belong to this graph");
    }

    auto managed = (new_addr != 0ull) ? graph->owner->find_containing_buffer(new_addr) : nullptr;
    const size_t req_bytes = it->second.min_required_bytes;
    if (req_bytes > 0u) {
      if (new_addr == 0ull) {
        throw std::invalid_argument("grt_graph_set_addr: cannot bind null address to active PatchSlot");
      }
      if (managed) {
        const size_t m_avail = managed_avail_bytes(managed, new_addr);
        const size_t eff_avail = (buffer_bytes > 0u) ? std::min(m_avail, buffer_bytes) : m_avail;
        if (eff_avail < req_bytes) {
          std::ostringstream oss;
          oss << "grt_graph_set_addr: buffer too small for PatchSlot #" << param.patch_id
              << " (have " << eff_avail << " bytes, graph requires >= " << req_bytes << " bytes)";
          throw std::invalid_argument(oss.str());
        }
      } else if (buffer_bytes > 0u && buffer_bytes < req_bytes) {
        std::ostringstream oss;
        oss << "grt_graph_set_addr: external buffer too small for PatchSlot #" << param.patch_id
            << " (have " << buffer_bytes << " bytes, graph requires >= " << req_bytes << " bytes)";
        throw std::invalid_argument(oss.str());
      }
    }

    std::shared_ptr<ExternalPin> new_ext;
    if (external_release_fn) {
      new_ext = std::make_shared<ExternalPin>(nullptr, nullptr);
    }
    const gaudirt::PatchSlot slot{param.graph_id, param.patch_id};
    gaudirt::detail::run_external_pin_commit(
        new_ext,
        [&]() { graph->exec.set_addr(slot, new_addr); },
        []() noexcept {},
        [&](std::shared_ptr<ExternalPin>& p) noexcept {
          it->second.current_addr = new_addr;
          it->second.bound_bytes = buffer_bytes;
          it->second.bound_buf = std::move(managed);
          if (p) {
            p->opaque = external_opaque;
            p->release_fn = external_release_fn;
          }
          it->second.bound_ext = std::move(p);
        },
        []() noexcept {});
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_graph_set_addr(grt_graph_t* graph, grt_addr_t param, uint64_t new_addr) {
  return grt_graph_set_addr_checked(graph, param, new_addr, 0u, nullptr, nullptr);
}

int32_t grt_graph_set_srf(grt_graph_t* graph, grt_patch_slot_t slot, uint32_t new_val) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("grt_graph_set_srf: null graph");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(graph->owner->ctx_mu);
    graph->exec.set_srf(gaudirt::PatchSlot{slot.graph_id, slot.patch_id}, new_val);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_graph_set_edma_bytes(grt_graph_t* graph,
                                 grt_patch_slot_t slot,
                                 size_t actual_bytes) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("grt_graph_set_edma_bytes: null graph");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(graph->owner->ctx_mu);
    graph->exec.set_edma_bytes(gaudirt::PatchSlot{slot.graph_id, slot.patch_id}, actual_bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_graph_set_comm_slices(grt_graph_t* graph,
                                  grt_patch_slot_t slot,
                                  const size_t* send_bytes,
                                  const size_t* recv_bytes) {
  clear_last_error();
  if (!graph || !graph->owner || !send_bytes) {
    set_last_error("grt_graph_set_comm_slices: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(graph->owner->ctx_mu);
    graph->exec.set_comm_slices(
        gaudirt::PatchSlot{slot.graph_id, slot.patch_id}, send_bytes, recv_bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t grt_graph_slot_required_bytes(const grt_graph_t* graph, grt_addr_t param) {
  if (!graph || !graph->owner || param.patch_id == 0u) return 0ull;
  std::lock_guard<std::recursive_mutex> lk(graph->owner->ctx_mu);
  auto it = graph->patches.find(param.patch_id);
  if (it == graph->patches.end() || it->second.slot.graph_id != param.graph_id) return 0ull;
  return static_cast<uint64_t>(it->second.min_required_bytes);
}

int32_t grt_graph_launch(grt_context_t* ctx, grt_graph_t* graph) {
  clear_last_error();
  if (!ctx || !ctx->impl || !graph || !graph->owner) {
    set_last_error("grt_graph_launch: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (graph->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_graph_launch: graph belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      throw std::runtime_error("grt_graph_launch: cannot launch GraphExec during active capture");
    }

    // 1. Verify all attached workspace leases remain alive at their captured topology epoch.
    for (const auto& dep : graph->recorded_leases) {
      auto lease = dep.lease.lock();
      if (!lease || !lease->alive.load(std::memory_order_acquire)) {
        throw std::runtime_error(
            "grt_graph_launch: recorded workspace lease was destroyed or released; "
            "re-capture outer graph");
      }
      const uint64_t cur_epoch = lease->topology_epoch.load(std::memory_order_acquire);
      if (cur_epoch != dep.expected_epoch) {
        std::ostringstream oss;
        oss << "grt_graph_launch: recorded workspace lease topology changed (captured epoch="
            << dep.expected_epoch << ", current epoch=" << cur_epoch
            << "); structural updates require re-capturing the outer graph";
        throw std::runtime_error(oss.str());
      }
    }

    // 2. Verify all touched PatchSlots hold valid buffers covering their full required byte span.
    for (const auto& kv : graph->patches) {
      const auto& ps = kv.second;
      if (!ps.touched || ps.min_required_bytes == 0u) continue;
      if (ps.current_addr == 0ull) {
        std::ostringstream oss;
        oss << "grt_graph_launch: PatchSlot #" << kv.first << " is unbound (addr == 0)";
        throw std::invalid_argument(oss.str());
      }
      if (ps.bound_buf) {
        const size_t m_avail = managed_avail_bytes(ps.bound_buf, ps.current_addr);
        const size_t eff_avail = (ps.bound_bytes > 0u) ? std::min(m_avail, ps.bound_bytes) : m_avail;
        if (eff_avail < ps.min_required_bytes) {
          std::ostringstream oss;
          oss << "grt_graph_launch: PatchSlot #" << kv.first << " bound buffer too small (have "
              << eff_avail << " bytes, graph requires >= " << ps.min_required_bytes << " bytes)";
          throw std::invalid_argument(oss.str());
        }
      } else if (ps.bound_bytes > 0u && ps.bound_bytes < ps.min_required_bytes) {
        std::ostringstream oss;
        oss << "grt_graph_launch: PatchSlot #" << kv.first << " external buffer too small (have "
            << ps.bound_bytes << " bytes, graph requires >= " << ps.min_required_bytes << " bytes)";
        throw std::invalid_argument(oss.str());
      }
    }

    c.flush_pending_dma();
    c.stream.launch(graph->exec);
    if (graph->uses_oob_flag) {
      c.oob_armed.store(true, std::memory_order_release);
    }
    c.record_graph_submission(graph->fixed_refs, graph->patches);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_stream_require_aligned(grt_context_t* ctx, grt_addr_t addr, size_t alignment) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_stream_require_aligned: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    ctx->impl->stream.require_aligned(gaudirt::capi_internal::to_addr_ref(addr), alignment);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_graph_set_addr_raw(grt_graph_t* graph, grt_addr_t param, uint64_t new_addr) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("grt_graph_set_addr_raw: null graph");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(graph->owner->ctx_mu);
    graph->exec.set_addr(gaudirt::PatchSlot{param.graph_id, param.patch_id}, new_addr);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_graph_launch_raw(grt_context_t* ctx, grt_graph_t* graph) {
  clear_last_error();
  if (!ctx || !ctx->impl || !graph || !graph->owner) {
    set_last_error("grt_graph_launch_raw: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (graph->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_graph_launch_raw: graph belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    c.flush_pending_dma();
    c.stream.launch(graph->exec);
    if (graph->uses_oob_flag) {
      c.oob_armed.store(true, std::memory_order_release);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_stream_gemm(grt_context_t* ctx, const grt_gemm_params_t* params) {
  clear_last_error();
  if (!ctx || !ctx->impl || !params) {
    set_last_error("grt_stream_gemm: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    auto& st = gaudirt::capi_internal::stream_locked(ctx);
    gaudirt::GemmParams p{};
    p.addr_a = gaudirt::capi_internal::to_addr_ref(params->addr_a);
    p.addr_b = gaudirt::capi_internal::to_addr_ref(params->addr_b);
    p.addr_c = gaudirt::capi_internal::to_addr_ref(params->addr_c);
    p.M = params->M;
    p.N = params->N;
    p.K = params->K;
    p.dtype_in = gaudirt::capi_internal::to_dtype(params->dtype_in);
    p.dtype_out = gaudirt::capi_internal::to_dtype(params->dtype_out);
    p.trans_b = (params->trans_b != 0u);
    p.relu = (params->relu != 0u);
    p.accumulate = (params->accumulate != 0u);
    p.batch = (params->batch == 0u) ? 1u : params->batch;
    p.stride_a = params->stride_a;
    p.stride_b = params->stride_b;
    p.stride_c = params->stride_c;
    p.lda = params->lda;
    p.ldb = params->ldb;
    p.ldc = params->ldc;
    p.geometry = static_cast<gaudirt::MmeGeometry>(params->geometry);
    p.fp8_bias_a = params->fp8_bias_a ? params->fp8_bias_a : 7u;
    p.fp8_bias_b = params->fp8_bias_b ? params->fp8_bias_b : 7u;
    p.fp8_bias_out = params->fp8_bias_out ? params->fp8_bias_out : 7u;
    st.gemm(p);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_stream_edma_copy(grt_context_t* ctx, grt_addr_t dst, grt_addr_t src, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_stream_edma_copy: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    c.flush_pending_dma();
    c.stream.edma_copy(gaudirt::capi::to_addr_ref(dst), gaudirt::capi::to_addr_ref(src), bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_stream_edma_copy_2d(grt_context_t* ctx, const grt_edma_copy_2d_params_t* params) {
  clear_last_error();
  if (!ctx || !ctx->impl || !params) {
    set_last_error("grt_stream_edma_copy_2d: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    auto& st = gaudirt::capi_internal::stream_locked(ctx);
    gaudirt::EdmaCopy2DParams p{};
    p.dst = gaudirt::capi_internal::to_addr_ref(params->dst);
    p.src = gaudirt::capi_internal::to_addr_ref(params->src);
    p.row_bytes = params->row_bytes;
    p.rows = params->rows;
    p.dst_stride = params->dst_stride;
    p.src_stride = params->src_stride;
    st.edma_copy_2d(p);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_graph_stats(const grt_graph_t* graph, grt_graph_stats_t* out_stats) {
  clear_last_error();
  if (!graph || !out_stats) {
    set_last_error("grt_graph_stats: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  out_stats->num_mme_ops = static_cast<uint64_t>(graph->exec.num_mme_ops());
  out_stats->num_tpc_ops = static_cast<uint64_t>(graph->exec.num_tpc_ops());
  out_stats->num_edma_ops = static_cast<uint64_t>(graph->exec.num_edma_ops());
  out_stats->num_virtual_sob_waits = static_cast<uint64_t>(graph->exec.num_virtual_sob_waits());
  out_stats->immutable_blob_bytes = static_cast<uint64_t>(graph->exec.immutable_blob_bytes());
  out_stats->patched_blob_bytes = static_cast<uint64_t>(graph->exec.patched_blob_bytes());
  out_stats->peak_capture_sram_bytes = static_cast<uint64_t>(graph->peak_capture_sram_bytes);
  return GRT_OK;
}

void grt_graph_destroy(grt_graph_t* graph) {
  delete graph;
}

int32_t grt_comm_create(grt_context_t* ctx,
                        uint32_t rank,
                        uint32_t world_size,
                        grt_oob_allgather_fn_t oob_fn,
                        void* oob_user_ctx,
                        grt_comm_t** out_comm) {
  clear_last_error();
  if (!ctx || !ctx->impl || !oob_fn || !out_comm) {
    set_last_error("grt_comm_create: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_comm = nullptr;
  try {
    gaudirt::CommConfig cfg{};
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.oob_allgather = [oob_fn, oob_user_ctx](const void* s, void* r, size_t n) {
      const int32_t rc = oob_fn(oob_user_ctx, s, r, n);
      if (rc != 0) {
        throw std::runtime_error("grt_comm oob_allgather callback failed (rc=" +
                                 std::to_string(rc) + ")");
      }
    };
    auto c = gaudirt::Comm::create(*ctx->impl->dev, cfg);
    auto h = std::make_unique<grt_comm_t>();
    h->owner = ctx->impl;
    h->comm = std::move(c);
    *out_comm = h.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_comm_destroy(grt_comm_t* comm) {
  delete comm;
}

int32_t grt_comm_register_buffer(grt_comm_t* comm,
                                 uint64_t dev_addr,
                                 size_t bytes) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || dev_addr == 0ull || bytes == 0u) {
    set_last_error("grt_comm_register_buffer: invalid argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(comm->owner->ctx_mu);
    comm->comm->register_buffer(dev_addr, bytes);
    if (auto sp = comm->owner->find_containing_buffer(dev_addr)) {
      comm->registered_bufs[dev_addr] = std::move(sp);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_unregister_buffer(grt_comm_t* comm,
                                   uint64_t dev_addr) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || dev_addr == 0ull) {
    set_last_error("grt_comm_unregister_buffer: invalid argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(comm->owner->ctx_mu);
    // Drain Compute & Comm work on this context before removing the remote VA mapping.
    comm->owner->sync();
    comm->comm->unregister_buffer(dev_addr);
    comm->registered_bufs.erase(dev_addr);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_is_registered(const grt_comm_t* comm,
                               uint64_t dev_addr,
                               size_t bytes) {
  if (!comm || !comm->owner || !comm->comm || dev_addr == 0ull || bytes == 0u) return 0;
  std::lock_guard<std::recursive_mutex> lk(comm->owner->ctx_mu);
  return comm->comm->is_registered(dev_addr, bytes) ? 1 : 0;
}

int32_t grt_comm_all_reduce_bf16_sum(grt_comm_t* comm,
                                     grt_context_t* ctx,
                                     grt_addr_t send_addr,
                                     grt_addr_t recv_addr,
                                     size_t count) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_reduce_bf16_sum: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_comm_all_reduce_bf16_sum: comm belongs to a different native GaudiContext");
    }
    if (count > std::numeric_limits<size_t>::max() / 2u) {
      throw std::invalid_argument("grt_comm_all_reduce_bf16_sum: count overflows byte size");
    }
    const size_t bytes = count * 2u;
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      c.flush_pending_dma();
    }
    comm->comm->all_reduce(c.stream, to_ref(send_addr), to_ref(recv_addr),
                           count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
    if (bytes > 0u) {
      const grt_operand_span_t rd{send_addr, bytes};
      const grt_operand_span_t wr{recv_addr, bytes};
      c.track_op_operands(&rd, 1u, &wr, 1u, 0u);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_event_record_compute(grt_context_t* ctx, grt_event_t** out_event) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_event) {
    set_last_error("grt_event_record_compute: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_event = nullptr;
  try {
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (c.stream.is_capturing()) {
      *out_event = new grt_event_t{ctx->impl, c.stream.record(), {}, {}, 0ull};
      return GRT_OK;
    }
    c.flush_pending_dma();
    *out_event = new grt_event_t{ctx->impl, c.stream.record(),
                                 c.last_h2d_ev, c.last_d2h_ev, c.d2h_submit_seq};
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_event_record_comm(grt_comm_t* comm, grt_event_t** out_event) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !out_event) {
    set_last_error("grt_event_record_comm: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_event = nullptr;
  try {
    std::lock_guard<std::recursive_mutex> lk(comm->owner->ctx_mu);
    gaudirt::Event ev = comm->comm->stream().record();
    *out_event = new grt_event_t{comm->owner, std::move(ev), {}, {}, 0ull};
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_stream_wait_event(grt_context_t* ctx, const grt_event_t* event) {
  clear_last_error();
  if (!ctx || !ctx->impl || !event) {
    set_last_error("grt_stream_wait_event: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    // Cross-device waits block on the host; sync outside consumer ctx_mu to avoid
    // holding ctx_mu across blocking hardware waits (L0-21c).
    if (event->owner && event->owner.get() != &c &&
        event->owner->dev && c.dev &&
        event->owner->dev->uid() != c.dev->uid()) {
      if (event->ev.valid()) event->ev.sync();
      if (event->h2d_ev.valid()) event->h2d_ev.sync();
      if (event->d2h_ev.valid()) event->d2h_ev.sync();
      return GRT_OK;
    }
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      c.flush_pending_dma();
    }
    c.stream.wait(event->ev);
    if (!c.stream.is_capturing()) {
      if (event->h2d_ev.valid()) c.stream.wait(event->h2d_ev);
      if (event->d2h_ev.valid()) c.stream.wait(event->d2h_ev);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_wait_event(grt_comm_t* comm, const grt_event_t* event) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !event) {
    set_last_error("grt_comm_wait_event: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    std::lock_guard<std::recursive_mutex> lk(comm->owner->ctx_mu);
    comm->comm->stream().wait(event->ev);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_event_sync(const grt_event_t* event) {
  clear_last_error();
  if (!event) {
    set_last_error("grt_event_sync: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (event->ev.valid()) event->ev.sync();
    if (event->h2d_ev.valid()) event->h2d_ev.sync();
    if (event->d2h_ev.valid()) event->d2h_ev.sync();
    if (event->owner && event->d2h_seq > 0ull) {
      std::lock_guard<std::recursive_mutex> lk(event->owner->ctx_mu);
      event->owner->flush_pending_d2h_up_to(event->d2h_seq);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_event_query(const grt_event_t* event) {
  clear_last_error();
  if (!event) {
    set_last_error("grt_event_query: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (event->ev.valid() && !event->ev.is_complete()) return 0;
    if (event->h2d_ev.valid() && !event->h2d_ev.is_complete()) return 0;
    if (event->d2h_ev.valid() && !event->d2h_ev.is_complete()) return 0;
    if (event->owner && event->d2h_seq > 0ull) {
      std::lock_guard<std::recursive_mutex> lk(event->owner->ctx_mu);
      event->owner->flush_pending_d2h_up_to(event->d2h_seq);
    }
    return 1;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_event_destroy(grt_event_t* event) {
  delete event;
}

int32_t grt_comm_all_reduce_bf16_sum_on_comm_stream(grt_comm_t* comm,
                                                    grt_context_t* ctx,
                                                    grt_addr_t send_addr,
                                                    grt_addr_t recv_addr,
                                                    size_t count) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_reduce_bf16_sum_on_comm_stream: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_comm_all_reduce_bf16_sum_on_comm_stream: comm belongs to a different native GaudiContext");
    }
    if (count > std::numeric_limits<size_t>::max() / 2u) {
      throw std::invalid_argument(
          "grt_comm_all_reduce_bf16_sum_on_comm_stream: count overflows byte size");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    auto& comm_stream = comm->comm->stream();
    const bool ctx_cap = c.stream.is_capturing();
    const bool comm_cap = comm_stream.is_capturing();
    if (ctx_cap && !comm_cap) {
      throw std::logic_error(
          "grt_comm_all_reduce_bf16_sum_on_comm_stream: comm stream is not attached to the active "
          "capture; call grt_comm_wait_event(comm, ev_fork) after grt_event_record_compute(ctx) first");
    }
    if (!ctx_cap && comm_cap) {
      throw std::logic_error(
          "grt_comm_all_reduce_bf16_sum_on_comm_stream: comm stream is attached to another active capture");
    }
    const size_t bytes = count * 2u;
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    comm->comm->all_reduce(comm_stream, to_ref(send_addr), to_ref(recv_addr),
                           count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
    if (bytes > 0u) {
      if (ctx_cap) {
        const grt_operand_span_t rd{send_addr, bytes};
        const grt_operand_span_t wr{recv_addr, bytes};
        c.track_op_operands(&rd, 1u, &wr, 1u, 0u);
      } else {
        std::vector<uint64_t> reads;
        std::vector<uint64_t> writes;
        if (send_addr.addr != 0ull) reads.push_back(send_addr.addr);
        if (recv_addr.addr != 0ull) writes.push_back(recv_addr.addr);
        c.record_submission_on_stream(comm_stream, /*is_comm_stream=*/true, reads, writes);
      }
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

}  // extern "C"

namespace {

size_t checked_mul_comm_sz(size_t a, size_t b, const char* what) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(what) + ": byte size overflow");
  }
  return a * b;
}

template <typename Fn>
int32_t run_comm_collective(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            size_t send_bytes,
                            grt_addr_t recv_addr,
                            size_t recv_bytes,
                            bool on_comm_stream,
                            const char* what,
                            Fn&& fn) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !ctx || !ctx->impl) {
    set_last_error(std::string(what) + ": null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          std::string(what) + ": comm belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    auto& target_stream = on_comm_stream ? comm->comm->stream() : c.stream;
    const bool ctx_cap = c.stream.is_capturing();
    if (!ctx_cap) {
      c.flush_pending_dma();
      if (on_comm_stream) {
        if (c.last_h2d_ev.valid() && !c.last_h2d_ev.is_complete()) {
          target_stream.wait(c.last_h2d_ev);
        }
        if (c.last_d2h_ev.valid() && !c.last_d2h_ev.is_complete()) {
          target_stream.wait(c.last_d2h_ev);
        }
      }
    }
    if (on_comm_stream) {
      const bool comm_cap = target_stream.is_capturing();
      if (ctx_cap && !comm_cap) {
        throw std::logic_error(
            std::string(what) + ": comm stream is not attached to the active capture; "
            "call grt_comm_wait_event(comm, ev_fork) after grt_event_record_compute(ctx) first");
      }
      if (!ctx_cap && comm_cap) {
        throw std::logic_error(
            std::string(what) + ": comm stream is attached to another active capture");
      }
    }
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    fn(target_stream, to_ref(send_addr), to_ref(recv_addr));
    if (send_bytes > 0u || recv_bytes > 0u) {
      if (!on_comm_stream || ctx_cap) {
        const grt_operand_span_t rd{send_addr, send_bytes};
        const grt_operand_span_t wr{recv_addr, recv_bytes};
        c.track_op_operands(send_bytes > 0u ? &rd : nullptr, send_bytes > 0u ? 1u : 0u,
                            recv_bytes > 0u ? &wr : nullptr, recv_bytes > 0u ? 1u : 0u, 0u);
      } else {
        std::vector<uint64_t> reads;
        std::vector<uint64_t> writes;
        if (send_bytes > 0u && send_addr.addr != 0ull) reads.push_back(send_addr.addr);
        if (recv_bytes > 0u && recv_addr.addr != 0ull) writes.push_back(recv_addr.addr);
        c.record_submission_on_stream(target_stream, /*is_comm_stream=*/true, reads, writes);
      }
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

template <typename Fn>
int32_t run_comm_async_collective(grt_comm_t* comm,
                                  grt_context_t* ctx,
                                  grt_addr_t send_addr,
                                  size_t send_bytes,
                                  grt_addr_t recv_addr,
                                  size_t recv_bytes,
                                  grt_event_t** out_join_event,
                                  const char* what,
                                  Fn&& fn) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !ctx || !ctx->impl || !out_join_event) {
    set_last_error(std::string(what) + ": null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_join_event = nullptr;
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          std::string(what) + ": comm belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    const bool ctx_cap = c.stream.is_capturing();
    if (!ctx_cap) {
      c.flush_pending_dma();
    }
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    gaudirt::Event ev_join = fn(c.stream, to_ref(send_addr), to_ref(recv_addr));
    const bool ran_on_comm = ev_join.valid();
    if (send_bytes > 0u || recv_bytes > 0u) {
      if (!ran_on_comm || ctx_cap) {
        const grt_operand_span_t rd{send_addr, send_bytes};
        const grt_operand_span_t wr{recv_addr, recv_bytes};
        c.track_op_operands(send_bytes > 0u ? &rd : nullptr, send_bytes > 0u ? 1u : 0u,
                            recv_bytes > 0u ? &wr : nullptr, recv_bytes > 0u ? 1u : 0u, 0u);
      } else {
        std::vector<uint64_t> reads;
        std::vector<uint64_t> writes;
        if (send_bytes > 0u && send_addr.addr != 0ull) reads.push_back(send_addr.addr);
        if (recv_bytes > 0u && recv_addr.addr != 0ull) writes.push_back(recv_addr.addr);
        c.record_submission_on_stream(comm->comm->stream(), /*is_comm_stream=*/true, reads, writes);
      }
    }
    if (ran_on_comm) {
      *out_join_event = new grt_event_t{ctx->impl, std::move(ev_join), {}, {}, 0};
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

}  // namespace

extern "C" {

int32_t grt_comm_reduce_scatter_bf16_sum(grt_comm_t* comm,
                                         grt_context_t* ctx,
                                         grt_addr_t send_addr,
                                         grt_addr_t recv_addr,
                                         size_t recv_count,
                                         uint32_t on_comm_stream) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_reduce_scatter_bf16_sum: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t recv_bytes = checked_mul_comm_sz(recv_count, 2u, "grt_comm_reduce_scatter_bf16_sum");
    const size_t send_bytes = checked_mul_comm_sz(
        recv_bytes, comm->comm->world_size(), "grt_comm_reduce_scatter_bf16_sum");
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_reduce_scatter_bf16_sum",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->reduce_scatter(st, s, r, recv_count,
                                     gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_reduce_deterministic_fp32(grt_comm_t* comm,
                                               grt_context_t* ctx,
                                               grt_addr_t send_addr,
                                               grt_addr_t recv_addr,
                                               size_t count,
                                               uint32_t is_fp32) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_all_reduce_deterministic_fp32: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const gaudirt::DType dt = is_fp32 ? gaudirt::DType::FP32 : gaudirt::DType::BF16;
    const size_t eb = is_fp32 ? 4u : 2u;
    const size_t bytes =
        checked_mul_comm_sz(count, eb, "grt_comm_all_reduce_deterministic_fp32");
    return run_comm_collective(
        comm, ctx, send_addr, bytes, recv_addr, bytes,
        /*on_comm_stream=*/false, "grt_comm_all_reduce_deterministic_fp32",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->all_reduce(st, s, r, count, dt, gaudirt::ReduceOp::Sum,
                                 gaudirt::ReduceMode::DeterministicFp32);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_reduce_scatter_deterministic_fp32(grt_comm_t* comm,
                                                   grt_context_t* ctx,
                                                   grt_addr_t send_addr,
                                                   grt_addr_t recv_addr,
                                                   size_t recv_count,
                                                   uint32_t is_fp32) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_reduce_scatter_deterministic_fp32: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const gaudirt::DType dt = is_fp32 ? gaudirt::DType::FP32 : gaudirt::DType::BF16;
    const size_t eb = is_fp32 ? 4u : 2u;
    const size_t recv_bytes =
        checked_mul_comm_sz(recv_count, eb, "grt_comm_reduce_scatter_deterministic_fp32");
    const size_t send_bytes = checked_mul_comm_sz(
        recv_bytes, comm->comm->world_size(), "grt_comm_reduce_scatter_deterministic_fp32");
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        /*on_comm_stream=*/false, "grt_comm_reduce_scatter_deterministic_fp32",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->reduce_scatter(st, s, r, recv_count, dt, gaudirt::ReduceOp::Sum,
                                     gaudirt::ReduceMode::DeterministicFp32);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_gather(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            grt_addr_t recv_addr,
                            size_t send_bytes,
                            uint32_t on_comm_stream) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_all_gather: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t recv_bytes = checked_mul_comm_sz(
        send_bytes, comm->comm->world_size(), "grt_comm_all_gather");
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_all_gather",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->all_gather(st, s, r, send_bytes);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_to_all(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            grt_addr_t recv_addr,
                            size_t chunk_bytes) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_all_to_all: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t total_bytes = checked_mul_comm_sz(
        chunk_bytes, comm->comm->world_size(), "grt_comm_all_to_all");
    return run_comm_collective(
        comm, ctx, send_addr, total_bytes, recv_addr, total_bytes,
        /*on_comm_stream=*/false, "grt_comm_all_to_all",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->all_to_all(st, s, r, chunk_bytes);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_broadcast(grt_comm_t* comm,
                           grt_context_t* ctx,
                           grt_addr_t buf_addr,
                           size_t total_bytes,
                           uint32_t root,
                           uint32_t on_comm_stream) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_broadcast: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    return run_comm_collective(
        comm, ctx, buf_addr, total_bytes, buf_addr, total_bytes,
        on_comm_stream != 0u, "grt_comm_broadcast",
        [&](gaudirt::Stream& st, gaudirt::AddrRef b, gaudirt::AddrRef /*r*/) {
          comm->comm->broadcast(st, b, total_bytes, root);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_gather_v(grt_comm_t* comm,
                              grt_context_t* ctx,
                              grt_addr_t send_addr,
                              grt_addr_t recv_addr,
                              const size_t* byte_counts,
                              uint32_t on_comm_stream,
                              grt_patch_slot_t slice_slot) {
  if (!comm || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_gather_v: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->comm->world_size();
    const uint32_t rk = comm->comm->rank();
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = byte_counts;
    if (use_slot) {
      std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
      auto it = ctx->impl->capture.comm_slice_args.find(slice_slot.patch_id);
      if (it == ctx->impl->capture.comm_slice_args.end() ||
          it->second.graph_id != slice_slot.graph_id) {
        throw std::invalid_argument("grt_comm_all_gather_v: invalid CommSlices PatchSlot");
      }
      slice_arg = it->second;
      eff_bytes = slice_arg.max_send_bytes.data();
    } else if (!byte_counts) {
      throw std::invalid_argument("grt_comm_all_gather_v: byte_counts must be non-null");
    }
    const size_t send_bytes = eff_bytes[rk];
    size_t recv_bytes = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
      recv_bytes = checked_add_sz(recv_bytes, eff_bytes[r], "grt_comm_all_gather_v");
    }
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_all_gather_v",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          if (use_slot) {
            comm->comm->all_gather_v(st, s, r, slice_arg);
          } else {
            comm->comm->all_gather_v(st, s, r, byte_counts);
          }
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_reduce_scatter_v_bf16_sum(grt_comm_t* comm,
                                           grt_context_t* ctx,
                                           grt_addr_t send_addr,
                                           grt_addr_t recv_addr,
                                           const size_t* recv_bytes_arr,
                                           uint32_t on_comm_stream,
                                           grt_patch_slot_t slice_slot) {
  if (!comm || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_reduce_scatter_v_bf16_sum: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->comm->world_size();
    const uint32_t rk = comm->comm->rank();
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = recv_bytes_arr;
    if (use_slot) {
      std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
      auto it = ctx->impl->capture.comm_slice_args.find(slice_slot.patch_id);
      if (it == ctx->impl->capture.comm_slice_args.end() ||
          it->second.graph_id != slice_slot.graph_id) {
        throw std::invalid_argument(
            "grt_comm_reduce_scatter_v_bf16_sum: invalid CommSlices PatchSlot");
      }
      slice_arg = it->second;
      eff_bytes = slice_arg.max_recv_bytes.data();
    } else if (!recv_bytes_arr) {
      throw std::invalid_argument(
          "grt_comm_reduce_scatter_v_bf16_sum: recv_bytes must be non-null");
    }
    const size_t recv_bytes = eff_bytes[rk];
    size_t send_bytes = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
      send_bytes = checked_add_sz(send_bytes, eff_bytes[r], "grt_comm_reduce_scatter_v_bf16_sum");
    }
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_reduce_scatter_v_bf16_sum",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          if (use_slot) {
            comm->comm->reduce_scatter_v(
                st, s, r, slice_arg, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
          } else {
            comm->comm->reduce_scatter_v(
                st, s, r, recv_bytes_arr, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
          }
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_to_all_v(grt_comm_t* comm,
                              grt_context_t* ctx,
                              grt_addr_t send_addr,
                              grt_addr_t recv_addr,
                              const size_t* send_bytes_arr,
                              const size_t* recv_bytes_arr,
                              uint32_t on_comm_stream,
                              grt_patch_slot_t slice_slot) {
  if (!comm || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_to_all_v: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->comm->world_size();
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_send = send_bytes_arr;
    const size_t* eff_recv = recv_bytes_arr;
    if (use_slot) {
      std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
      auto it = ctx->impl->capture.comm_slice_args.find(slice_slot.patch_id);
      if (it == ctx->impl->capture.comm_slice_args.end() ||
          it->second.graph_id != slice_slot.graph_id) {
        throw std::invalid_argument("grt_comm_all_to_all_v: invalid CommSlices PatchSlot");
      }
      slice_arg = it->second;
      eff_send = slice_arg.max_send_bytes.data();
      eff_recv = slice_arg.max_recv_bytes.data();
    } else if (!send_bytes_arr || !recv_bytes_arr) {
      throw std::invalid_argument(
          "grt_comm_all_to_all_v: send_bytes and recv_bytes must be non-null");
    }
    size_t send_bytes = 0u, recv_bytes = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
      send_bytes = checked_add_sz(send_bytes, eff_send[r], "grt_comm_all_to_all_v");
      recv_bytes = checked_add_sz(recv_bytes, eff_recv[r], "grt_comm_all_to_all_v");
    }
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_all_to_all_v",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          if (use_slot) {
            comm->comm->all_to_all_v(st, s, r, slice_arg);
          } else {
            comm->comm->all_to_all_v(st, s, r, send_bytes_arr, recv_bytes_arr);
          }
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_reduce_bf16_sum_async(grt_comm_t* comm,
                                           grt_context_t* ctx,
                                           grt_addr_t send_addr,
                                           grt_addr_t recv_addr,
                                           size_t count,
                                           uint32_t force_comm_stream,
                                           grt_event_t** out_join_event) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_all_reduce_bf16_sum_async: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t bytes = checked_mul_comm_sz(count, 2u, "grt_comm_all_reduce_bf16_sum_async");
    return run_comm_async_collective(
        comm, ctx, send_addr, bytes, recv_addr, bytes, out_join_event,
        "grt_comm_all_reduce_bf16_sum_async",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          return comm->comm->all_reduce_async(
              st, s, r, count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum,
              force_comm_stream != 0u);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_broadcast_async(grt_comm_t* comm,
                                 grt_context_t* ctx,
                                 grt_addr_t buf_addr,
                                 size_t total_bytes,
                                 uint32_t root,
                                 grt_event_t** out_join_event) {
  if (!comm || !comm->comm) {
    set_last_error("grt_comm_broadcast_async: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    return run_comm_async_collective(
        comm, ctx, buf_addr, total_bytes, buf_addr, total_bytes, out_join_event,
        "grt_comm_broadcast_async",
        [&](gaudirt::Stream& st, gaudirt::AddrRef b, gaudirt::AddrRef /*r*/) {
          return comm->comm->broadcast_async(st, b, total_bytes, root);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_gather_v_async(grt_comm_t* comm,
                                    grt_context_t* ctx,
                                    grt_addr_t send_addr,
                                    grt_addr_t recv_addr,
                                    const size_t* byte_counts,
                                    grt_patch_slot_t slice_slot,
                                    grt_event_t** out_join_event) {
  if (!comm || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_gather_v_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->comm->world_size();
    const uint32_t rk = comm->comm->rank();
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = byte_counts;
    if (use_slot) {
      std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
      auto it = ctx->impl->capture.comm_slice_args.find(slice_slot.patch_id);
      if (it == ctx->impl->capture.comm_slice_args.end() ||
          it->second.graph_id != slice_slot.graph_id) {
        throw std::invalid_argument("grt_comm_all_gather_v_async: invalid CommSlices PatchSlot");
      }
      slice_arg = it->second;
      eff_bytes = slice_arg.max_send_bytes.data();
    } else if (!byte_counts) {
      throw std::invalid_argument("grt_comm_all_gather_v_async: byte_counts must be non-null");
    }
    const size_t send_bytes = eff_bytes[rk];
    size_t recv_bytes = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
      recv_bytes = checked_add_sz(recv_bytes, eff_bytes[r], "grt_comm_all_gather_v_async");
    }
    return run_comm_async_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes, out_join_event,
        "grt_comm_all_gather_v_async",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          if (use_slot) {
            return comm->comm->all_gather_v_async(st, s, r, slice_arg);
          }
          return comm->comm->all_gather_v_async(st, s, r, byte_counts);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_reduce_scatter_v_bf16_sum_async(grt_comm_t* comm,
                                                 grt_context_t* ctx,
                                                 grt_addr_t send_addr,
                                                 grt_addr_t recv_addr,
                                                 const size_t* recv_bytes_arr,
                                                 grt_patch_slot_t slice_slot,
                                                 grt_event_t** out_join_event) {
  if (!comm || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_reduce_scatter_v_bf16_sum_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->comm->world_size();
    const uint32_t rk = comm->comm->rank();
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = recv_bytes_arr;
    if (use_slot) {
      std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
      auto it = ctx->impl->capture.comm_slice_args.find(slice_slot.patch_id);
      if (it == ctx->impl->capture.comm_slice_args.end() ||
          it->second.graph_id != slice_slot.graph_id) {
        throw std::invalid_argument(
            "grt_comm_reduce_scatter_v_bf16_sum_async: invalid CommSlices PatchSlot");
      }
      slice_arg = it->second;
      eff_bytes = slice_arg.max_recv_bytes.data();
    } else if (!recv_bytes_arr) {
      throw std::invalid_argument(
          "grt_comm_reduce_scatter_v_bf16_sum_async: recv_bytes must be non-null");
    }
    const size_t recv_bytes = eff_bytes[rk];
    size_t send_bytes = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
      send_bytes =
          checked_add_sz(send_bytes, eff_bytes[r], "grt_comm_reduce_scatter_v_bf16_sum_async");
    }
    return run_comm_async_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes, out_join_event,
        "grt_comm_reduce_scatter_v_bf16_sum_async",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          if (use_slot) {
            return comm->comm->reduce_scatter_v_async(
                st, s, r, slice_arg, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
          }
          return comm->comm->reduce_scatter_v_async(
              st, s, r, recv_bytes_arr, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_all_to_all_v_async(grt_comm_t* comm,
                                    grt_context_t* ctx,
                                    grt_addr_t send_addr,
                                    grt_addr_t recv_addr,
                                    const size_t* send_bytes_arr,
                                    const size_t* recv_bytes_arr,
                                    grt_patch_slot_t slice_slot,
                                    grt_event_t** out_join_event) {
  if (!comm || !comm->comm || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_to_all_v_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->comm->world_size();
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_send = send_bytes_arr;
    const size_t* eff_recv = recv_bytes_arr;
    if (use_slot) {
      std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
      auto it = ctx->impl->capture.comm_slice_args.find(slice_slot.patch_id);
      if (it == ctx->impl->capture.comm_slice_args.end() ||
          it->second.graph_id != slice_slot.graph_id) {
        throw std::invalid_argument("grt_comm_all_to_all_v_async: invalid CommSlices PatchSlot");
      }
      slice_arg = it->second;
      eff_send = slice_arg.max_send_bytes.data();
      eff_recv = slice_arg.max_recv_bytes.data();
    } else if (!send_bytes_arr || !recv_bytes_arr) {
      throw std::invalid_argument(
          "grt_comm_all_to_all_v_async: send_bytes and recv_bytes must be non-null");
    }
    size_t send_bytes = 0u, recv_bytes = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
      send_bytes = checked_add_sz(send_bytes, eff_send[r], "grt_comm_all_to_all_v_async");
      recv_bytes = checked_add_sz(recv_bytes, eff_recv[r], "grt_comm_all_to_all_v_async");
    }
    return run_comm_async_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes, out_join_event,
        "grt_comm_all_to_all_v_async",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          if (use_slot) {
            return comm->comm->all_to_all_v_async(st, s, r, slice_arg);
          }
          return comm->comm->all_to_all_v_async(st, s, r, send_bytes_arr, recv_bytes_arr);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_p2p_batch_async(grt_comm_t* comm,
                                 grt_context_t* ctx,
                                 const grt_p2p_op_t* ops,
                                 size_t count,
                                 grt_event_t** out_join_event) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !ctx || !ctx->impl || !out_join_event) {
    set_last_error("grt_comm_p2p_batch_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_join_event = nullptr;
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_comm_p2p_batch_async: comm belongs to a different native GaudiContext");
    }
    if (count == 0u) {
      return GRT_OK;
    }
    if (!ops) {
      throw std::invalid_argument("grt_comm_p2p_batch_async: null ops pointer");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      c.flush_pending_dma();
    }
    const uint32_t my_rank = comm->comm->rank();
    std::vector<gaudirt::P2pOp> cpp_ops;
    cpp_ops.reserve(count);
    std::vector<uint64_t> comm_reads;
    std::vector<uint64_t> comm_writes;
    std::vector<grt_operand_span_t> self_reads;
    std::vector<grt_operand_span_t> self_writes;
    for (size_t i = 0u; i < count; ++i) {
      if (ops[i].addr.patch_id != 0u) {
        throw std::invalid_argument(
            "grt_comm_p2p_batch_async: PatchSlot addresses are not supported for P2P");
      }
      const bool is_recv = (ops[i].is_recv != 0u);
      cpp_ops.push_back(gaudirt::P2pOp{
          is_recv ? gaudirt::P2pOpKind::Recv : gaudirt::P2pOpKind::Send,
          ops[i].peer,
          ops[i].addr.addr,
          ops[i].bytes,
          ops[i].tag,
      });
      if (ops[i].bytes > 0u && ops[i].addr.addr != 0ull) {
        if (ops[i].peer == my_rank) {
          const grt_operand_span_t sp{ops[i].addr, ops[i].bytes};
          if (is_recv) {
            self_writes.push_back(sp);
          } else {
            self_reads.push_back(sp);
          }
        } else {
          if (is_recv) {
            comm_writes.push_back(ops[i].addr.addr);
          } else {
            comm_reads.push_back(ops[i].addr.addr);
          }
        }
      }
    }
    gaudirt::Event ev_join = comm->comm->p2p_batch_async(c.stream, cpp_ops.data(), cpp_ops.size());
    if (!self_reads.empty() || !self_writes.empty()) {
      c.track_op_operands(self_reads.empty() ? nullptr : self_reads.data(), self_reads.size(),
                          self_writes.empty() ? nullptr : self_writes.data(), self_writes.size(),
                          0u);
    }
    if (ev_join.valid()) {
      if (!comm_reads.empty() || !comm_writes.empty()) {
        c.record_submission_on_stream(comm->comm->stream(), /*is_comm_stream=*/true,
                                      comm_reads, comm_writes);
      }
      auto ev_handle = std::make_unique<grt_event_t>();
      ev_handle->owner = ctx->impl;
      ev_handle->ev = std::move(ev_join);
      *out_join_event = ev_handle.release();
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_comm_p2p_batch_submit(grt_comm_t* comm,
                                  grt_context_t* ctx,
                                  const grt_p2p_op_t* ops,
                                  size_t count,
                                  grt_p2p_work_t** out_work) {
  clear_last_error();
  if (!comm || !comm->owner || !comm->comm || !ctx || !ctx->impl || !out_work) {
    set_last_error("grt_comm_p2p_batch_submit: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_work = nullptr;
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_comm_p2p_batch_submit: comm belongs to a different native GaudiContext");
    }
    if (count == 0u) {
      return GRT_OK;
    }
    if (!ops) {
      throw std::invalid_argument("grt_comm_p2p_batch_submit: null ops pointer");
    }
    auto& c = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(c.ctx_mu);
    if (!c.stream.is_capturing()) {
      c.flush_pending_dma();
    }
    const uint32_t my_rank = comm->comm->rank();
    std::vector<gaudirt::P2pOp> cpp_ops;
    cpp_ops.reserve(count);
    std::vector<uint64_t> comm_reads;
    std::vector<uint64_t> comm_writes;
    std::vector<grt_operand_span_t> self_reads;
    std::vector<grt_operand_span_t> self_writes;
    for (size_t i = 0u; i < count; ++i) {
      if (ops[i].addr.patch_id != 0u) {
        throw std::invalid_argument(
            "grt_comm_p2p_batch_submit: PatchSlot addresses are not supported for P2P");
      }
      const bool is_recv = (ops[i].is_recv != 0u);
      cpp_ops.push_back(gaudirt::P2pOp{
          is_recv ? gaudirt::P2pOpKind::Recv : gaudirt::P2pOpKind::Send,
          ops[i].peer,
          ops[i].addr.addr,
          ops[i].bytes,
          ops[i].tag,
      });
      if (ops[i].bytes > 0u && ops[i].addr.addr != 0ull) {
        if (ops[i].peer == my_rank) {
          const grt_operand_span_t sp{ops[i].addr, ops[i].bytes};
          if (is_recv) {
            self_writes.push_back(sp);
          } else {
            self_reads.push_back(sp);
          }
        } else {
          if (is_recv) {
            comm_writes.push_back(ops[i].addr.addr);
          } else {
            comm_reads.push_back(ops[i].addr.addr);
          }
        }
      }
    }
    gaudirt::P2pWork pw = comm->comm->p2p_batch_submit(c.stream, cpp_ops.data(), cpp_ops.size());
    if (!self_reads.empty() || !self_writes.empty()) {
      c.track_op_operands(self_reads.empty() ? nullptr : self_reads.data(), self_reads.size(),
                          self_writes.empty() ? nullptr : self_writes.data(), self_writes.size(),
                          0u);
    }
    if (pw.valid()) {
      if (!comm_reads.empty() || !comm_writes.empty()) {
        c.record_submission_on_stream(comm->comm->stream(), /*is_comm_stream=*/true,
                                      comm_reads, comm_writes);
      }
      auto handle = std::make_unique<grt_p2p_work_t>();
      handle->owner = ctx->impl;
      handle->work = std::move(pw);
      *out_work = handle.release();
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_p2p_work_is_completed(grt_p2p_work_t* work, int32_t* out_completed) {
  clear_last_error();
  if (!out_completed) {
    set_last_error("grt_p2p_work_is_completed: null out_completed");
    return GRT_ERR_INVALID_ARG;
  }
  if (!work || !work->work.valid()) {
    *out_completed = 1;
    return GRT_OK;
  }
  try {
    *out_completed = work->work.is_completed() ? 1 : 0;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_p2p_work_is_success(grt_p2p_work_t* work, int32_t* out_success) {
  clear_last_error();
  if (!out_success) {
    set_last_error("grt_p2p_work_is_success: null out_success");
    return GRT_ERR_INVALID_ARG;
  }
  if (!work || !work->work.valid()) {
    *out_success = 1;
    return GRT_OK;
  }
  try {
    *out_success = work->work.is_success() ? 1 : 0;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_p2p_work_wait_compute(grt_p2p_work_t* work, grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_p2p_work_wait_compute: null context");
    return GRT_ERR_INVALID_ARG;
  }
  if (!work || !work->work.valid()) {
    return GRT_OK;
  }
  try {
    if (work->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "grt_p2p_work_wait_compute: work belongs to a different native GaudiContext");
    }
    // Wait for rendezvous WITHOUT holding ctx_mu if still pending? Note: wait_on emits
    // compute_stream.wait(ev_join), so lock ctx_mu only around the stream join if needed,
    // or wait on cv first, then acquire ctx_mu. Since P2pWork::wait_on waits then joins,
    // calling wait_on while holding ctx_mu is safe because p2p_progress_thread never locks ctx_mu.
    std::lock_guard<std::recursive_mutex> lk(ctx->impl->ctx_mu);
    work->work.wait_on(ctx->impl->stream);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_p2p_work_wait_host(grt_p2p_work_t* work) {
  clear_last_error();
  if (!work || !work->work.valid()) {
    return GRT_OK;
  }
  try {
    work->work.sync();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_p2p_work_destroy(grt_p2p_work_t* work) {
  delete work;
}

int32_t grt_profiler_set_enabled(grt_context_t* ctx, uint32_t enabled) {
  if (!ctx || !ctx->impl) {
    set_last_error("grt_profiler_set_enabled: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& impl = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(impl.ctx_mu);
    if (enabled != 0u) {
      if (!impl.profiler) {
        impl.profiler = std::make_unique<gaudirt::StreamProfiler>(*impl.dev, impl.stream);
      }
      impl.profiler->set_enabled(true);
      impl.profiler_enabled.store(true, std::memory_order_release);
    } else {
      if (impl.profiler) {
        impl.profiler->set_enabled(false);
      }
      impl.profiler_enabled.store(false, std::memory_order_release);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t grt_profiler_is_enabled(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0;
  return ctx->impl->profiler_enabled.load(std::memory_order_relaxed) ? 1 : 0;
}

int32_t grt_profiler_reset(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) {
    set_last_error("grt_profiler_reset: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& impl = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(impl.ctx_mu);
    if (impl.profiler) {
      impl.profiler->reset();
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t grt_profiler_scope_begin(grt_context_t* ctx,
                                  const char* name,
                                  uint32_t category,
                                  uint64_t flops,
                                  uint64_t hbm_bytes,
                                  uint64_t comm_bytes) {
  if (!ctx || !ctx->impl || !ctx->impl->profiler_enabled.load(std::memory_order_relaxed)) {
    return 0ull;
  }
  try {
    auto& impl = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(impl.ctx_mu);
    if (!impl.profiler) return 0ull;
    const auto cat = (category <= static_cast<uint32_t>(gaudirt::ProfCategory::Host))
                         ? static_cast<gaudirt::ProfCategory>(category)
                         : gaudirt::ProfCategory::Other;
    return impl.profiler->scope_begin(name, cat, flops, hbm_bytes, comm_bytes);
  } catch (...) {
    return 0ull;
  }
}

void grt_profiler_scope_end(grt_context_t* ctx, uint64_t handle) {
  if (!ctx || !ctx->impl || handle == 0ull) return;
  try {
    auto& impl = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(impl.ctx_mu);
    if (impl.profiler) {
      impl.profiler->scope_end(handle);
    }
  } catch (...) {
  }
}

int32_t grt_profiler_export_json(grt_context_t* ctx, char** out_json) {
  if (!ctx || !ctx->impl || !out_json) {
    set_last_error("grt_profiler_export_json: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  try {
    auto& impl = *ctx->impl;
    std::lock_guard<std::recursive_mutex> lk(impl.ctx_mu);
    std::string json;
    if (impl.profiler) {
      json = impl.profiler->export_json();
    } else {
      json = "{\"summary\":{\"total_wall_ms\":0,\"device_active_ms\":0,\"host_bubble_ms\":0,\"bubble_pct\":0,\"total_dispatches\":0},\"categories\":[],\"scopes\":[],\"graph_replays\":{\"replays\":0,\"steps\":[]}}\n";
    }
    auto* buf = static_cast<char*>(std::malloc(json.size() + 1u));
    if (!buf) {
      set_last_error("grt_profiler_export_json: out of memory");
      return GRT_ERR_RUNTIME;
    }
    std::memcpy(buf, json.data(), json.size() + 1u);
    *out_json = buf;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void grt_profiler_free_string(char* str) {
  std::free(str);
}

}  // extern "C"
