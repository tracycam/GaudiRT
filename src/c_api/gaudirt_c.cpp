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

thread_local char g_last_error[1024] = "";
std::atomic<uint64_t> g_next_context_id{1ull};
std::atomic<uint64_t> g_next_capture_id{1ull};

constexpr size_t kMaxInflightSubmissions = 512u;
constexpr size_t kAsyncTxRingBytes = 8u * 1024u * 1024u;  // 8 MiB pinned H2D staging ring
constexpr size_t kAsyncH2DMaxBytes = kAsyncTxRingBytes / 2u;  // 4 MiB max staged async H2D

inline size_t align_up_64(size_t v) noexcept {
  return (v + 63u) & ~size_t{63u};
}

void clear_last_error() noexcept {
  g_last_error[0] = '\0';
}

void set_last_error(const char* msg) noexcept {
  if (!msg || msg[0] == '\0') {
    g_last_error[0] = '\0';
    return;
  }
  std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
}

void set_last_error(const std::string& msg) noexcept {
  set_last_error(msg.c_str());
}

void set_last_error_fmt(const char* prefix, const char* detail) noexcept {
  std::snprintf(g_last_error, sizeof(g_last_error), "%s%s",
                prefix ? prefix : "", detail ? detail : "");
}

void invoke_release_noexcept(grt_release_fn_t fn, void* opaque) noexcept {
  if (!fn) return;
  try {
    fn(opaque);
  } catch (...) {
  }
}

void invoke_teardown_done_noexcept(grt_teardown_done_fn_t fn,
                                   void* opaque,
                                   uint32_t close_state) noexcept {
  if (!fn) return;
  try {
    fn(opaque, close_state);
  } catch (...) {
  }
}

struct HandleLink {
  HandleLink* prev = nullptr;
  HandleLink* next = nullptr;
  void* payload = nullptr;
  bool linked = false;
};

struct HandleList {
  HandleLink head;
  HandleList() noexcept {
    head.prev = &head;
    head.next = &head;
  }
  HandleList(const HandleList&) = delete;
  HandleList& operator=(const HandleList&) = delete;

  void push_back(HandleLink& n, void* payload) noexcept {
    if (n.linked) return;
    n.payload = payload;
    n.prev = head.prev;
    n.next = &head;
    head.prev->next = &n;
    head.prev = &n;
    n.linked = true;
  }

  bool empty() const noexcept { return head.next == &head; }

  void splice_from(HandleList& other) noexcept {
    if (other.empty()) return;
    HandleLink* first = other.head.next;
    HandleLink* last = other.head.prev;
    first->prev = head.prev;
    last->next = &head;
    head.prev->next = first;
    head.prev = last;
    other.head.prev = &other.head;
    other.head.next = &other.head;
  }

  void* pop_front() noexcept {
    if (empty()) return nullptr;
    HandleLink* n = head.next;
    void* p = n->payload;
    unlink(*n);
    return p;
  }

  static void unlink(HandleLink& n) noexcept {
    if (!n.linked) return;
    n.prev->next = n.next;
    n.next->prev = n.prev;
    n.prev = nullptr;
    n.next = nullptr;
    n.payload = nullptr;
    n.linked = false;
  }
};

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
  std::atomic<grt_release_fn_t> release_fn{nullptr};

  ExternalPin(void* opq, grt_release_fn_t fn) noexcept
      : opaque(opq), release_fn(fn) {}
  ExternalPin(const ExternalPin&) = delete;
  ExternalPin& operator=(const ExternalPin&) = delete;

  void arm(void* opq, grt_release_fn_t fn) noexcept {
    opaque = opq;
    release_fn.store(fn, std::memory_order_release);
  }

  void disarm() noexcept {
    release_fn.store(nullptr, std::memory_order_release);
  }

  ~ExternalPin() noexcept {
    invoke_release_noexcept(release_fn.exchange(nullptr, std::memory_order_acq_rel), opaque);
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

  static_assert(std::is_nothrow_copy_constructible_v<gaudirt::Event>,
                "gaudirt::Event copy must be noexcept for zero-alloc post-submit publish");

  static void prepare_comm_ev_slot(std::vector<gaudirt::Event>& evs) {
    evs.erase(std::remove_if(evs.begin(), evs.end(),
                             [](const gaudirt::Event& e) {
                               return !e.valid() || e.is_complete();
                             }),
              evs.end());
    evs.reserve(evs.size() + 1u);
  }

  static void push_comm_ev_noexcept(std::vector<gaudirt::Event>& evs,
                                    const gaudirt::Event& ev) noexcept {
    if (ev.valid() && evs.size() < evs.capacity()) {
      evs.push_back(ev);
    }
  }

  static void push_comm_ev(std::vector<gaudirt::Event>& evs, const gaudirt::Event& ev) {
    prepare_comm_ev_slot(evs);
    push_comm_ev_noexcept(evs, ev);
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
  std::list<std::shared_ptr<ExternalPin>> fixed_exts;
};

struct InflightSubmission {
  uint64_t seq = 0;
  bool is_comm = false;
  gaudirt::Event ev;
  std::shared_ptr<const FixedGraphRefs> keep_graph_refs;
  std::vector<std::shared_ptr<GrtBufferImpl>> keep_buffers;
  std::vector<std::shared_ptr<ExternalPin>> keep_externals;
  std::vector<gaudirt::Buffer> temp_buffers;
};

struct TrackedPatchSlot {
  gaudirt::PatchSlot slot{};
  uint64_t current_addr = 0;
  size_t bound_bytes = 0;
  size_t min_required_bytes = 0;
  std::shared_ptr<GrtBufferImpl> bound_buf;
  std::shared_ptr<ExternalPin> bound_ext;
  // Pre-allocated 1-node list slot so retiring `bound_ext` into DeferredReleaseBag is O(1) noexcept.
  std::list<std::shared_ptr<ExternalPin>> bound_ext_slot;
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
  std::list<std::shared_ptr<ExternalPin>> fixed_exts;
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

struct TxTicket {
  size_t ring_lo = 0;
  size_t ring_hi = 0;
  gaudirt::Event ev;
  std::vector<std::shared_ptr<GrtBufferImpl>> keep_bufs;
  std::vector<std::shared_ptr<ExternalPin>> keep_exts;
};

struct PendingD2H {
  gaudirt::Event ev;
  std::shared_ptr<ExternalPin> dst_pin;
  std::shared_ptr<GrtBufferImpl> keep_src_buf;
};

struct DirectRelease {
  void* opaque = nullptr;
  grt_release_fn_t fn = nullptr;
};

struct TeardownWaiter {
  void* opaque = nullptr;
  grt_teardown_done_fn_t fn = nullptr;
  uint32_t close_state = 0u;
};

void disarm_retired_graph(void* g) noexcept;
void destroy_retired_graph(void* g) noexcept;

// Strictly O(1), noexcept-spliceable release queue drained ONLY after the OUTERMOST
// ctx_mu unlock (lock_depth 1 -> 0) so completed, aborted, direct, or fault-retired
// callbacks and GrtBufferImpl destructors never run while ctx_mu is held (even under
// nested grt_context_lock / ScopedContext / gaudirt::capi::ContextLock).
struct DeferredReleaseBag {
  std::list<TxTicket> tx_tickets;
  std::list<PendingD2H> pending_d2h;
  std::list<InflightSubmission> inflight;
  std::list<std::shared_ptr<ExternalPin>> exts;
  std::list<std::shared_ptr<const FixedGraphRefs>> graph_refs;
  std::list<std::shared_ptr<GrtBufferImpl>> bufs;
  std::list<DirectRelease> direct;
  std::list<TeardownWaiter> teardown_waiters;
  HandleList graphs;

  DeferredReleaseBag() noexcept = default;
  DeferredReleaseBag(const DeferredReleaseBag&) = delete;
  DeferredReleaseBag& operator=(const DeferredReleaseBag&) = delete;

  bool empty() const noexcept {
    return tx_tickets.empty() && pending_d2h.empty() && inflight.empty() &&
           exts.empty() && graph_refs.empty() && bufs.empty() &&
           direct.empty() && teardown_waiters.empty() && graphs.empty();
  }

  void splice_from(DeferredReleaseBag& other) noexcept {
    tx_tickets.splice(tx_tickets.end(), other.tx_tickets);
    pending_d2h.splice(pending_d2h.end(), other.pending_d2h);
    inflight.splice(inflight.end(), other.inflight);
    exts.splice(exts.end(), other.exts);
    graph_refs.splice(graph_refs.end(), other.graph_refs);
    bufs.splice(bufs.end(), other.bufs);
    direct.splice(direct.end(), other.direct);
    teardown_waiters.splice(teardown_waiters.end(), other.teardown_waiters);
    graphs.splice_from(other.graphs);
  }

  void disarm_all_pins() noexcept {
    for (auto& t : tx_tickets) {
      for (auto& p : t.keep_exts) {
        if (p) p->disarm();
      }
    }
    for (auto& d : pending_d2h) {
      if (d.dst_pin) d.dst_pin->disarm();
    }
    for (auto& s : inflight) {
      for (auto& p : s.keep_externals) {
        if (p) p->disarm();
      }
      if (s.keep_graph_refs) {
        for (const auto& p : s.keep_graph_refs->fixed_exts) {
          if (p) p->disarm();
        }
      }
    }
    for (auto& p : exts) {
      if (p) p->disarm();
    }
    for (const auto& g : graph_refs) {
      if (g) {
        for (const auto& p : g->fixed_exts) {
          if (p) p->disarm();
        }
      }
    }
    for (HandleLink* n = graphs.head.next; n != &graphs.head; n = n->next) {
      disarm_retired_graph(n->payload);
    }
    // Note: teardown_waiters are NOT disarmed; they explicitly receive close_state
    // (including GRT_CLOSE_STATE_CLOSED_UNCONFIRMED) so cross-thread waiters never hang.
  }

  void detach_all_buffers() noexcept {
    for (auto& t : tx_tickets) {
      for (auto& b : t.keep_bufs) {
        if (b && b->buf) gaudirt::detail::device_detach_external_buffer(b->buf);
      }
    }
    for (auto& d : pending_d2h) {
      if (d.keep_src_buf && d.keep_src_buf->buf) {
        gaudirt::detail::device_detach_external_buffer(d.keep_src_buf->buf);
      }
    }
    for (auto& s : inflight) {
      for (auto& b : s.keep_buffers) {
        if (b && b->buf) gaudirt::detail::device_detach_external_buffer(b->buf);
      }
      if (s.keep_graph_refs) {
        for (const auto& b : s.keep_graph_refs->unique_bufs) {
          if (b && b->buf) gaudirt::detail::device_detach_external_buffer(b->buf);
        }
      }
      for (auto& tb : s.temp_buffers) {
        if (tb) gaudirt::detail::device_detach_external_buffer(tb);
      }
    }
    for (auto& b : bufs) {
      if (b && b->buf) gaudirt::detail::device_detach_external_buffer(b->buf);
    }
  }

  void clear() noexcept {
    while (void* g = graphs.pop_front()) {
      destroy_retired_graph(g);
    }
    tx_tickets.clear();
    pending_d2h.clear();
    inflight.clear();
    exts.clear();
    graph_refs.clear();
    bufs.clear();
    while (!direct.empty()) {
      const DirectRelease dr = direct.front();
      direct.pop_front();
      invoke_release_noexcept(dr.fn, dr.opaque);
    }
    while (!teardown_waiters.empty()) {
      const TeardownWaiter tw = teardown_waiters.front();
      teardown_waiters.pop_front();
      invoke_teardown_done_noexcept(tw.fn, tw.opaque, tw.close_state);
    }
  }

  ~DeferredReleaseBag() noexcept { clear(); }
};

// Defined after grt_host_mapping_t / grt_graph_t / grt_comm_t.
bool teardown_context_device_locked(GrtContextImpl& c,
                                    bool faulted,
                                    DeferredReleaseBag& fault_bag) noexcept;

struct GrtContextImpl : public std::enable_shared_from_this<GrtContextImpl> {
  uint64_t context_id = 0;
  uint32_t module_id = 0;
  std::atomic<uint32_t> handle_refcount{1u};
  // Per-context reentrant mutex serializing Stream, KernelCache, SramArena, staged DMA,
  // buffer registry, and capture state across concurrent host threads.
  // Telemetry/state counters read by external caching allocators (`hbm_*`, `submit_seq`,
  // `completed_seq`, `active_capture_id`) are lock-free atomics to prevent lock inversions.
  mutable std::recursive_mutex ctx_mu;
  // Owned exclusively by the thread currently holding `ctx_mu`. Callbacks queued into
  // `pending_releases` are spliced out and delivered strictly when `lock_depth` drops 1 -> 0.
  mutable uint32_t lock_depth = 0u;
  mutable DeferredReleaseBag pending_releases;
  // Leaf mutex (below ctx_mu in canonical lock order; may wrap Device::close() during teardown)
  // guarding intrusive child-handle lists and grt_host_free_pinned vs faulted close.
  mutable std::mutex handles_mu;
  std::atomic<bool> closed{false};
  bool close_was_faulted = false;
  bool close_unconfirmed = false;
  uint32_t terminal_close_state = 0u;
  bool any_dma_quarantined = false;
  std::list<TeardownWaiter> teardown_waiters;

  // Unified Prepare -> Submit -> Publish staging handle shared by eager ops, graphs,
  // collectives, P2P, and grt_context_{prepare,commit,abort}_op.
  struct PreparedSubmission {
    std::list<InflightSubmission> node;
    std::vector<GrtBufferImpl*> write_ptrs;
    std::vector<grt_operand_span_t> capture_reads;
    std::vector<grt_operand_span_t> capture_writes;
    size_t capture_sram_bytes = 0u;
    uint64_t epoch_before = 0u;
    bool was_faulted = false;
    bool is_comm = false;
    bool capturing = false;
    bool active = false;
  };

  mutable PreparedSubmission staged_op;

  void lock_ctx() const {
    ctx_mu.lock();
    ++lock_depth;
  }

  void unlock_ctx_and_drain(std::shared_ptr<const GrtContextImpl> keep = {},
                            DirectRelease extra_direct = {}) const noexcept {
    DeferredReleaseBag to_run;
    const bool outermost = (--lock_depth == 0u);
    if (outermost) {
      if (staged_op.active) {
        auto* self = const_cast<GrtContextImpl*>(this);
        if (staged_op.capturing || !self->stream) {
          staged_op.active = false;
          staged_op.node.clear();
          staged_op.capture_reads.clear();
          staged_op.capture_writes.clear();
        } else {
          self->resolve_aborted_prepared_noexcept(staged_op, *self->stream, /*as_comm=*/false);
        }
      }
      if (!pending_releases.empty()) {
        if (!keep) keep = weak_from_this().lock();
        to_run.splice_from(pending_releases);
      }
    }
    ctx_mu.unlock();
    if (outermost) {
      to_run.clear();
      if (extra_direct.fn) {
        invoke_release_noexcept(extra_direct.fn, extra_direct.opaque);
      }
    }
    // `keep` drops here after all callbacks finish.
  }

  bool is_faulted_locked() const noexcept {
    return (dev && dev->is_faulted()) || any_dma_quarantined ||
           !deferred_tx_tickets.empty() || !deferred_pending_d2h.empty() ||
           !deferred_inflight.empty() || !teardown_waiters.empty();
  }

  HandleList live_mappings;
  HandleList live_graphs;
  HandleList live_comms;

  // Declared BEFORE `dev` so if any stream fails to drain or an async PDMA enters
  // `Indeterminate`, tickets/submissions splice in O(1) with ZERO heap allocations
  // and their ExternalPin release callbacks run strictly AFTER `Device::close()` confirms stop.
  std::list<TxTicket> deferred_tx_tickets;
  std::list<PendingD2H> deferred_pending_d2h;
  std::list<InflightSubmission> deferred_inflight;

  std::shared_ptr<gaudirt::Device> dev;
  uint64_t cached_device_uid = 0ull;
  std::unique_ptr<gaudirt::Stream> stream;
  std::unique_ptr<gaudirt::StreamProfiler> profiler;
  std::atomic<bool> profiler_enabled{false};
  std::unique_ptr<gaudirt::ops::KernelCache> cache;
  gaudirt::SramArena sram;
  // Per-context 8 KiB (32 x 256B cache lines) sticky OOB error buffer for public indexing ops.
  static constexpr size_t kOobFlagLines = 32u;
  static constexpr size_t kOobFlagBytes = kOobFlagLines * 256u;
  gaudirt::Buffer oob_flag_buf;
  std::atomic<bool> oob_armed{false};
  // Pinned TX ring declared BEFORE `h2d_stream`/`d2h_stream` so reverse-order
  // C++ destruction tears down DMA streams strictly before rings.
  gaudirt::HostBuffer tx_ring;
  size_t tx_ring_head = 0;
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

  std::list<TxTicket> tx_tickets;
  gaudirt::Event last_h2d_ev;
  gaudirt::detail::StreamWorkEpoch h2d_ordered_compute_epoch{};

  std::list<PendingD2H> pending_d2h;
  gaudirt::Event last_d2h_ev;
  gaudirt::detail::StreamWorkEpoch d2h_ordered_compute_epoch{};

  // Orders `dma_stream` after any real Compute work or external cross-stream wait emitted
  // on `*stream` since `ordered_epoch`. Skips stream->record() (which flushes dirty CCBs)
  // when only unsubmitted reverse DMA waits sit on `*stream`, eliminating redundant
  // H2D -> Compute -> H2D (and D2H -> Compute -> D2H) ping-pong doorbells while preserving
  // exact stream-order dependencies (H2D/D2H queues are FIFO, and cross-DMA/Comm waits are
  // handled explicitly via last_h2d_ev / last_d2h_ev / last_comm_evs).
  void order_dma_after_compute_locked(gaudirt::Stream& dma_stream,
                                      gaudirt::detail::StreamWorkEpoch& ordered_epoch) {
    const auto cur = gaudirt::detail::stream_work_epoch(*stream);
    if (cur.has_eager_batch || !(cur == ordered_epoch)) {
      dma_stream.wait(stream->record());
      ordered_epoch = gaudirt::detail::stream_work_epoch(*stream);
    }
  }

  void require_open(const char* what) const {
    if (closed.load(std::memory_order_acquire) || !dev || !stream) {
      throw std::runtime_error(std::string(what) + ": context is closed");
    }
  }

  void extract_capture_to(DeferredReleaseBag& bag) noexcept {
    bag.exts.splice(bag.exts.end(), capture.fixed_exts);
    for (auto& kv : capture.patches) {
      if (kv.second.bound_ext) {
        if (!kv.second.bound_ext_slot.empty()) {
          kv.second.bound_ext_slot.front() = std::move(kv.second.bound_ext);
          bag.exts.splice(bag.exts.end(), kv.second.bound_ext_slot);
        } else {
          // Should never happen because bound_ext is always paired with bound_ext_slot.
          kv.second.bound_ext->disarm();
          kv.second.bound_ext.reset();
        }
      }
    }
    capture.reset();
  }

  GrtContextImpl(uint32_t mod_id, gaudirt::ops::KernelCacheOptions opts)
      : context_id(g_next_context_id.fetch_add(1ull, std::memory_order_relaxed)),
        module_id(mod_id),
        dev(gaudirt::Device::open(mod_id)),
        cached_device_uid(dev ? dev->uid() : 0ull),
        stream(std::make_unique<gaudirt::Stream>(*dev, gaudirt::StreamKind::Compute, 0u)),
        cache(std::make_unique<gaudirt::ops::KernelCache>(*dev, std::move(opts))),
        sram(dev->sram_arena()),
        oob_flag_buf(dev->alloc_hbm(kOobFlagBytes, 256u)) {
    try {
      dev->memset_u32(oob_flag_buf.addr(), 0u, kOobFlagBytes);
    } catch (...) {
      if (oob_flag_buf && dev && dev->is_faulted()) {
        dev->retire(std::move(oob_flag_buf));
      }
      throw;
    }
  }

  ~GrtContextImpl() {
    if (closed.load(std::memory_order_acquire) && !dev) {
      discard_prepared_noexcept(staged_op);
      pending_releases.clear();
      return;
    }
    if (staged_op.active) {
      if (staged_op.capturing || !stream) {
        discard_prepared_noexcept(staged_op);
      } else {
        resolve_aborted_prepared_noexcept(staged_op, *stream, /*as_comm=*/false);
      }
    }
    bool sync_ok = dev && !dev->is_faulted();
    if (stream && stream->is_capturing()) {
      try {
        stream->abort_capture();
      } catch (...) {
        sync_ok = false;
      }
    }
    extract_capture_to(pending_releases);
    active_capture_id.store(0ull, std::memory_order_release);
    if (sync_ok) {
      try {
        sync(pending_releases);
      } catch (...) {
        sync_ok = false;
      }
    }
    const bool faulted = !sync_ok || is_faulted_locked();
    pending_releases.tx_tickets.splice(pending_releases.tx_tickets.end(), tx_tickets);
    pending_releases.pending_d2h.splice(pending_releases.pending_d2h.end(), pending_d2h);
    pending_releases.inflight.splice(pending_releases.inflight.end(), inflight);
    pending_releases.tx_tickets.splice(pending_releases.tx_tickets.end(), deferred_tx_tickets);
    pending_releases.pending_d2h.splice(pending_releases.pending_d2h.end(), deferred_pending_d2h);
    pending_releases.inflight.splice(pending_releases.inflight.end(), deferred_inflight);
    (void)teardown_context_device_locked(*this, faulted, pending_releases);
    // Run any armed callbacks / teardown waiters now after `dev` is closed.
    pending_releases.clear();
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

  void reap_tx_tickets(DeferredReleaseBag& bag) {
    while (!tx_tickets.empty() && tx_tickets.front().ev.is_complete()) {
      bag.tx_tickets.splice(bag.tx_tickets.end(), tx_tickets, tx_tickets.begin());
    }
  }

  void reap_completed_d2h(DeferredReleaseBag& bag) {
    while (!pending_d2h.empty() && pending_d2h.front().ev.is_complete()) {
      bag.pending_d2h.splice(bag.pending_d2h.end(), pending_d2h, pending_d2h.begin());
    }
  }

  void drain_pending_d2h(DeferredReleaseBag& bag) {
    while (!pending_d2h.empty()) {
      if (pending_d2h.front().ev.valid()) {
        pending_d2h.front().ev.sync();
      }
      bag.pending_d2h.splice(bag.pending_d2h.end(), pending_d2h, pending_d2h.begin());
    }
  }

  // Reserves a contiguous [lo, hi) slice inside tx_ring without advancing tx_ring_head yet
  // (caller advances tx_ring_head only on Accepted/Indeterminate).
  std::pair<size_t, size_t> reserve_tx_ring_slice(size_t snap, DeferredReleaseBag& bag) {
    ensure_h2d_resources();
    if (dev->is_faulted() || gaudirt::detail::stream_is_faulted(*h2d_stream)) {
      throw std::runtime_error(
          "grt_copy_h2d_async: H2D DMA stream is permanently faulted; TX ring is quarantined");
    }
    size_t lo = tx_ring_head;
    if (lo + snap > tx_ring.size) {
      lo = 0u;
    }
    const size_t hi = lo + snap;
    reap_tx_tickets(bag);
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
      bag.tx_tickets.splice(bag.tx_tickets.end(), tx_tickets, tx_tickets.begin());
      reap_tx_tickets(bag);
    }
    return {lo, hi};
  }

  void submit_staged_h2d_batch_locked(const grt_h2d_copy_desc_t* descs,
                                      size_t count,
                                      DeferredReleaseBag& bag,
                                      const char* api_name) {
    require_open(api_name);
    if (stream->is_capturing()) {
      throw std::runtime_error(
          std::string(api_name) +
          ": host-to-device PDMA copy is not allowed during active Stream Capture");
    }
    // Atomically validate all descriptors and compute total 64-byte-aligned staging size
    // before mutating TX ring state or issuing any doorbell.
    constexpr size_t kStackLive = 16u;
    grt_h2d_copy_desc_t stack_live[kStackLive];
    std::vector<grt_h2d_copy_desc_t> heap_live;
    size_t live_n = 0u;
    if (count > kStackLive) {
      heap_live.reserve(count);
    }
    size_t total_snap = 0u;
    for (size_t i = 0u; i < count; ++i) {
      const auto& d = descs[i];
      if (d.bytes == 0u) continue;
      if (d.dst_addr == 0ull || !d.src) {
        throw std::invalid_argument(std::string(api_name) + ": null argument");
      }
      gaudirt::detail::validate_dma_range(d.dst_addr, d.bytes, api_name);
      if (has_active_lease_overlap(d.dst_addr, d.bytes)) {
        throw std::invalid_argument(
            std::string(api_name) +
            ": destination overlaps an active exclusive workspace lease");
      }
      if (d.bytes > kAsyncH2DMaxBytes) {
        throw UnsupportedError(
            std::string(api_name) +
            ": transfer exceeds 4 MiB staged async limit; use grt_copy_h2d() or "
            "grt_copy_h2d_pinned_async_v2()");
      }
      const size_t snap = align_up_64(d.bytes);
      total_snap = checked_add_sz(total_snap, snap, api_name);
      if (total_snap > kAsyncH2DMaxBytes) {
        throw UnsupportedError(
            std::string(api_name) +
            ": total 64-byte-aligned batch exceeds 4 MiB staged async limit; "
            "split batch or use grt_copy_h2d_pinned_async_v2()");
      }
      if (count > kStackLive) {
        heap_live.push_back(d);
      } else {
        stack_live[live_n] = d;
      }
      ++live_n;
    }
    if (live_n == 0u) return;

    const grt_h2d_copy_desc_t* live = (count > kStackLive) ? heap_live.data() : stack_live;

    // O(N log N) destination overlap check preserving caller's descriptor order in `live`,
    // reusing the sorted intervals below for O(N) monotonic buffer-retention deduplication.
    struct DstSpan {
      uint64_t lo;
      uint64_t hi;
    };
    DstSpan stack_spans[kStackLive];
    std::vector<DstSpan> heap_spans;
    DstSpan* spans = stack_spans;
    if (live_n > kStackLive) {
      heap_spans.resize(live_n);
      spans = heap_spans.data();
    }
    for (size_t i = 0u; i < live_n; ++i) {
      const uint64_t lo = live[i].dst_addr;
      const uint64_t hi = (live[i].bytes > std::numeric_limits<uint64_t>::max() - lo)
                              ? std::numeric_limits<uint64_t>::max()
                              : (lo + live[i].bytes);
      spans[i] = DstSpan{lo, hi};
    }
    if (live_n >= 2u) {
      std::sort(spans, spans + live_n, [](const DstSpan& a, const DstSpan& b) noexcept {
        return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
      });
      for (size_t i = 1u; i < live_n; ++i) {
        if (spans[i - 1u].hi > spans[i].lo) {
          throw std::invalid_argument(
              std::string(api_name) +
              ": overlapping destination ranges within a single batch; split into sequential calls");
        }
      }
    }

    const auto [lo, hi] = reserve_tx_ring_slice(total_snap, bag);

    gaudirt::Stream::PdmaCopyDesc stack_pdma[kStackLive];
    std::vector<gaudirt::Stream::PdmaCopyDesc> heap_pdma;
    if (live_n > kStackLive) heap_pdma.resize(live_n);
    gaudirt::Stream::PdmaCopyDesc* pdma = heap_pdma.empty() ? stack_pdma : heap_pdma.data();

    size_t cur_off = lo;
    for (size_t i = 0u; i < live_n; ++i) {
      std::memcpy(static_cast<uint8_t*>(tx_ring.host_ptr) + cur_off, live[i].src, live[i].bytes);
      pdma[i] = gaudirt::Stream::PdmaCopyDesc{
          tx_ring.dev_addr + cur_off, live[i].dst_addr, static_cast<uint32_t>(live[i].bytes)};
      cur_off += align_up_64(live[i].bytes);
    }

    // Retain each distinct managed HBM buffer covering any descriptor via a monotonic
    // cursor over the sorted `spans` (managed buffers are disjoint; 1 map lookup per buffer).
    std::vector<std::shared_ptr<GrtBufferImpl>> keep_bufs;
    uint64_t cached_lo = 0ull;
    uint64_t cached_hi = 0ull;
    for (size_t i = 0u; i < live_n; ++i) {
      const uint64_t addr = spans[i].lo;
      if (addr >= cached_lo && addr < cached_hi) continue;
      if (auto sp = find_containing_buffer(addr)) {
        cached_lo = sp->base_addr;
        cached_hi = (sp->size > std::numeric_limits<uint64_t>::max() - sp->base_addr)
                        ? std::numeric_limits<uint64_t>::max()
                        : (sp->base_addr + sp->size);
        keep_bufs.push_back(std::move(sp));
      }
    }

    std::list<TxTicket> staged;
    staged.emplace_back();
    std::atomic_thread_fence(std::memory_order_release);

    // Hardware-order DmaH2D AFTER active Compute, Comm, and DmaD2H work (zero CPU blocking).
    order_dma_after_compute_locked(*h2d_stream, h2d_ordered_compute_epoch);
    for (const auto& ce : last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        h2d_stream->wait(ce);
      }
    }
    if (last_d2h_ev.valid() && !last_d2h_ev.is_complete()) {
      h2d_stream->wait(last_d2h_ev);
    }
    gaudirt::detail::stream_prepare_wait_producer(*stream, *h2d_stream);

    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_dma_commit(
        /*wait_after_submit=*/false,
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*h2d_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*h2d_stream); },
        [&]() {
          if (live_n == 1u) {
            h2d_stream->copy_h2d(pdma[0].dst_addr, pdma[0].src_addr, pdma[0].bytes);
          } else {
            h2d_stream->copy_h2d_batch(pdma, live_n);
          }
        },
        [&]() { h2d_stream->sync(); },
        [&]() noexcept {
          tx_ring_head = hi;
          gaudirt::Event tx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*h2d_stream, *stream);
          last_h2d_ev = tx_ev;
          staged.front() = TxTicket{lo, hi, std::move(tx_ev), std::move(keep_bufs), {}};
          tx_tickets.splice(tx_tickets.end(), staged);
        },
        [&]() noexcept {
          tx_ring_head = hi;
          gaudirt::detail::stream_fault_and_quarantine(*h2d_stream);
          staged.front() = TxTicket{lo, hi, gaudirt::Event{}, std::move(keep_bufs), {}};
          deferred_tx_tickets.splice(deferred_tx_tickets.end(), staged);
          any_dma_quarantined = true;
        },
        [&]() { reap_tx_tickets(bag); },
        &err);
    if (outcome != gaudirt::detail::DmaCommitOutcome::Accepted && err) {
      std::rethrow_exception(err);
    }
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
    if (addr == 0ull || live_buffers.empty()) return nullptr;
    auto it = live_buffers.upper_bound(addr);
    if (it != live_buffers.begin()) --it;
    const uint64_t end =
        (addr == std::numeric_limits<uint64_t>::max()) ? addr : (addr + 1ull);
    while (it != live_buffers.end() && it->first < end) {
      if (auto sp = it->second.wp.lock()) {
        if (intervals_overlap_u64(sp->base_addr, sp->size, addr, 1u)) {
          return sp;
        }
        ++it;
      } else {
        it = live_buffers.erase(it);
      }
    }
    return nullptr;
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

  void reap_completed(DeferredReleaseBag& bag) {
    while (!inflight.empty() && inflight.front().ev.is_complete()) {
      completed_seq.store(inflight.front().seq, std::memory_order_release);
      bag.inflight.splice(bag.inflight.end(), inflight, inflight.begin());
    }
  }

  void reap_all_nonblocking(DeferredReleaseBag& bag) {
    reap_completed(bag);
    reap_tx_tickets(bag);
    reap_completed_d2h(bag);
  }

  void wait_for_compute_seq(uint64_t seq, DeferredReleaseBag& bag) {
    if (seq == 0ull || seq <= completed_seq.load(std::memory_order_acquire)) return;
    reap_completed(bag);
    if (seq <= completed_seq.load(std::memory_order_acquire)) return;
    auto it = std::lower_bound(
        inflight.begin(), inflight.end(), seq,
        [](const InflightSubmission& s, uint64_t target) { return s.seq < target; });
    if (it != inflight.end() && !it->is_comm && it->ev.valid()) {
      it->ev.sync();
    } else if (last_compute_ev.valid()) {
      last_compute_ev.sync();
    }
    reap_completed(bag);
  }

  void wait_for_readback(uint64_t addr, size_t bytes, DeferredReleaseBag& bag) {
    if (last_h2d_ev.valid() && !last_h2d_ev.is_complete()) {
      last_h2d_ev.sync();
    }
    reap_tx_tickets(bag);
    auto bufs = find_overlapping_buffers(addr, bytes);
    if (!bufs.empty()) {
      uint64_t max_seq = 0ull;
      for (const auto& b : bufs) {
        if (b->last_compute_write_seq > max_seq) max_seq = b->last_compute_write_seq;
        GrtBufferImpl::drain_evs(b->comm_write_evs);
      }
      wait_for_compute_seq(max_seq, bag);
    } else {
      if (last_compute_ev.valid()) last_compute_ev.sync();
      GrtBufferImpl::drain_evs(last_comm_evs);
      reap_completed(bag);
    }
  }

  void wait_for_host_write(uint64_t addr, size_t bytes, DeferredReleaseBag& bag) {
    if (last_h2d_ev.valid() && !last_h2d_ev.is_complete()) {
      last_h2d_ev.sync();
    }
    reap_tx_tickets(bag);
    if (!pending_d2h.empty()) {
      drain_pending_d2h(bag);
    }
    auto bufs = find_overlapping_buffers(addr, bytes);
    if (!bufs.empty()) {
      uint64_t max_seq = 0ull;
      for (const auto& b : bufs) {
        if (b->last_compute_use_seq > max_seq) max_seq = b->last_compute_use_seq;
        GrtBufferImpl::drain_evs(b->comm_use_evs);
      }
      wait_for_compute_seq(max_seq, bag);
    } else {
      if (last_compute_ev.valid()) last_compute_ev.sync();
      GrtBufferImpl::drain_evs(last_comm_evs);
      reap_completed(bag);
    }
  }

  void enforce_inflight_backpressure(DeferredReleaseBag& bag) {
    reap_completed(bag);
    while (inflight.size() >= kMaxInflightSubmissions) {
      if (inflight.front().ev.valid()) inflight.front().ev.sync();
      reap_completed(bag);
    }
  }

  void prepare_comm_slots_for(const std::vector<std::shared_ptr<GrtBufferImpl>>& kept,
                              const std::vector<GrtBufferImpl*>& write_ptrs) {
    GrtBufferImpl::prepare_comm_ev_slot(last_comm_evs);
    for (const auto& sp : kept) {
      if (sp) GrtBufferImpl::prepare_comm_ev_slot(sp->comm_use_evs);
    }
    for (GrtBufferImpl* wp : write_ptrs) {
      if (wp) GrtBufferImpl::prepare_comm_ev_slot(wp->comm_write_evs);
    }
  }

  // Pre-allocates the InflightSubmission list node, retained buffer list, write pointers,
  // and (when is_comm || reserve_comm_slots) vector capacity for comm event lists BEFORE
  // submitting any hardware command. Post-submit publish/quarantine is O(1), noexcept, 0-alloc.
  PreparedSubmission prepare_spans_submission(gaudirt::Stream& target_stream,
                                              bool is_comm_stream,
                                              const grt_operand_span_t* read_spans,
                                              size_t num_reads,
                                              const grt_operand_span_t* write_spans,
                                              size_t num_writes,
                                              DeferredReleaseBag& bag,
                                              bool reserve_comm_slots = false) {
    enforce_inflight_backpressure(bag);
    PreparedSubmission out;
    std::vector<std::shared_ptr<GrtBufferImpl>> kept;
    const size_t total = num_reads + num_writes;
    if (total > 0u) kept.reserve(total);
    if (num_writes > 0u) out.write_ptrs.reserve(num_writes);
    auto collect_one = [&](const grt_operand_span_t& sp, bool is_write) {
      if (sp.bytes == 0u || sp.addr.addr == 0ull || sp.addr.patch_id != 0u) return;
      if (auto buf = find_containing_buffer(sp.addr.addr)) {
        GrtBufferImpl* raw = buf.get();
        push_unique_buf(kept, std::move(buf));
        if (is_write) {
          bool seen = false;
          for (GrtBufferImpl* cur : out.write_ptrs) {
            if (cur == raw) { seen = true; break; }
          }
          if (!seen) out.write_ptrs.push_back(raw);
        }
      }
    };
    for (size_t i = 0u; i < num_reads; ++i) collect_one(read_spans[i], /*is_write=*/false);
    for (size_t i = 0u; i < num_writes; ++i) collect_one(write_spans[i], /*is_write=*/true);
    if (is_comm_stream || reserve_comm_slots) {
      prepare_comm_slots_for(kept, out.write_ptrs);
    }
    out.node.emplace_back(InflightSubmission{
        0ull, is_comm_stream, gaudirt::Event{}, {}, std::move(kept), {}, {}});
    out.epoch_before = gaudirt::detail::stream_submit_epoch(target_stream);
    out.was_faulted = (dev && dev->is_faulted());
    out.is_comm = is_comm_stream;
    out.active = true;
    return out;
  }

  PreparedSubmission prepare_graph_submission(
      const std::shared_ptr<const FixedGraphRefs>& fixed_refs,
      const std::unordered_map<uint32_t, TrackedPatchSlot>& patches,
      DeferredReleaseBag& bag) {
    enforce_inflight_backpressure(bag);
    PreparedSubmission out;
    std::vector<std::shared_ptr<GrtBufferImpl>> kept_patched;
    std::vector<std::shared_ptr<ExternalPin>> kept_patched_exts;
    if (!patches.empty()) {
      kept_patched.reserve(patches.size());
      for (const auto& kv : patches) {
        const auto& ps = kv.second;
        std::shared_ptr<GrtBufferImpl> sp = ps.bound_buf;
        if (!sp && ps.current_addr != 0ull) {
          sp = find_containing_buffer(ps.current_addr);
        }
        if (sp) {
          GrtBufferImpl* raw = sp.get();
          push_unique_buf(kept_patched, std::move(sp));
          if (ps.is_write) out.write_ptrs.push_back(raw);
        }
        if (ps.bound_ext) {
          kept_patched_exts.push_back(ps.bound_ext);
        }
      }
    }
    out.node.emplace_back(InflightSubmission{
        0ull, /*is_comm=*/false, gaudirt::Event{}, fixed_refs,
        std::move(kept_patched), std::move(kept_patched_exts), {}});
    out.epoch_before = gaudirt::detail::stream_submit_epoch(*stream);
    out.was_faulted = (dev && dev->is_faulted());
    out.is_comm = false;
    out.active = true;
    return out;
  }

  void publish_prepared_noexcept(PreparedSubmission& staged,
                                 gaudirt::Stream& target_stream,
                                 bool as_comm) noexcept {
    if (!staged.active || staged.node.empty()) {
      staged.active = false;
      return;
    }
    gaudirt::Event ev = gaudirt::detail::stream_record_submitted_noexcept(target_stream);
    const uint64_t seq = submit_seq.load(std::memory_order_relaxed) + 1ull;
    submit_seq.store(seq, std::memory_order_release);
    auto& sub = staged.node.front();
    if (as_comm) {
      GrtBufferImpl::push_comm_ev_noexcept(last_comm_evs, ev);
      for (const auto& sp : sub.keep_buffers) {
        GrtBufferImpl::push_comm_ev_noexcept(sp->comm_use_evs, ev);
      }
      for (GrtBufferImpl* b : staged.write_ptrs) {
        GrtBufferImpl::push_comm_ev_noexcept(b->comm_write_evs, ev);
      }
    } else {
      last_compute_ev = ev;
      if (sub.keep_graph_refs) {
        for (GrtBufferImpl* b : sub.keep_graph_refs->read_only_ptrs) {
          b->last_compute_use_seq = seq;
        }
        for (GrtBufferImpl* b : sub.keep_graph_refs->write_ptrs) {
          b->last_compute_use_seq = seq;
          b->last_compute_write_seq = seq;
        }
      }
      for (const auto& sp : sub.keep_buffers) {
        sp->last_compute_use_seq = seq;
      }
      for (GrtBufferImpl* b : staged.write_ptrs) {
        b->last_compute_write_seq = seq;
      }
    }
    sub.seq = seq;
    sub.is_comm = as_comm;
    sub.ev = std::move(ev);
    inflight.splice(inflight.end(), staged.node);
    staged.active = false;
  }

  void discard_prepared_noexcept(PreparedSubmission& staged) noexcept {
    if (!staged.node.empty()) {
      pending_releases.inflight.splice(pending_releases.inflight.end(), staged.node);
    }
    staged.capture_reads.clear();
    staged.capture_writes.clear();
    staged.active = false;
  }

  void quarantine_prepared_noexcept(PreparedSubmission& staged) noexcept {
    if (!staged.node.empty()) {
      deferred_inflight.splice(deferred_inflight.end(), staged.node);
      any_dma_quarantined = true;
    }
    staged.capture_reads.clear();
    staged.capture_writes.clear();
    staged.active = false;
  }

  void resolve_aborted_prepared_noexcept(PreparedSubmission& staged,
                                         gaudirt::Stream& target_stream,
                                         bool as_comm) noexcept {
    if (!staged.active) return;
    if (dev && dev->is_faulted() && !staged.was_faulted) {
      quarantine_prepared_noexcept(staged);
    } else if (gaudirt::detail::stream_submit_epoch(target_stream) != staged.epoch_before) {
      // Partial multi-chunk submit completed at least one doorbell while Device stayed Healthy:
      // retain buffers until the submitted chunk(s) complete.
      publish_prepared_noexcept(staged, target_stream, as_comm);
    } else {
      discard_prepared_noexcept(staged);
    }
  }

  void record_capture_operands(const grt_operand_span_t* read_spans, size_t num_reads,
                               const grt_operand_span_t* write_spans, size_t num_writes,
                               size_t op_sram_bytes) {
    capture.peak_sram_bytes = std::max(
        capture.peak_sram_bytes, checked_add_sz(sram.used(), op_sram_bytes, "capture peak SRAM"));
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
    for (size_t i = 0u; i < num_reads; ++i) track_one(read_spans[i], /*is_write=*/false);
    for (size_t i = 0u; i < num_writes; ++i) track_one(write_spans[i], /*is_write=*/true);
  }

  template <typename SubmitFn>
  void run_prepared_op(gaudirt::Stream& target_stream,
                       bool is_comm_stream,
                       const grt_operand_span_t* read_spans, size_t num_reads,
                       const grt_operand_span_t* write_spans, size_t num_writes,
                       size_t op_sram_bytes,
                       DeferredReleaseBag& bag,
                       SubmitFn&& submit_fn) {
    if (stream->is_capturing()) {
      submit_fn();
      if (num_reads > 0u || num_writes > 0u || op_sram_bytes > 0u) {
        record_capture_operands(read_spans, num_reads, write_spans, num_writes, op_sram_bytes);
      }
      return;
    }
    const bool eager_batched = (!is_comm_stream && target_stream.is_eager_batching());
    if (num_reads == 0u && num_writes == 0u) {
      submit_fn();
      return;
    }
    PreparedSubmission staged = prepare_spans_submission(
        target_stream, is_comm_stream, read_spans, num_reads, write_spans, num_writes, bag);
    try {
      submit_fn();
      if (eager_batched) {
        (void)target_stream.record();
      }
    } catch (...) {
      resolve_aborted_prepared_noexcept(staged, target_stream, is_comm_stream);
      throw;
    }
    publish_prepared_noexcept(staged, target_stream, is_comm_stream);
  }

  void sync(DeferredReleaseBag& bag) {
    require_open("grt_context_sync");
    if (stream && stream->is_capturing()) {
      throw std::logic_error(
          "grt_context_sync: cannot synchronize while stream capture is active");
    }
    stream->sync();
    if (h2d_stream) h2d_stream->sync();
    if (d2h_stream) d2h_stream->sync();
    for (auto& sub : inflight) {
      if (sub.ev.valid()) sub.ev.sync();
    }
    GrtBufferImpl::drain_evs(last_comm_evs);
    completed_seq.store(submit_seq.load(std::memory_order_relaxed), std::memory_order_release);
    bag.inflight.splice(bag.inflight.end(), inflight);
    bag.tx_tickets.splice(bag.tx_tickets.end(), tx_tickets);
    bag.pending_d2h.splice(bag.pending_d2h.end(), pending_d2h);
  }
};

// Canonical RAII guard for GrtContextImpl::ctx_mu. Tracks nesting depth so callbacks
// queued into `pending_releases` (or via `defer_direct`) execute strictly after the
// OUTERMOST unlock (lock_depth 1 -> 0) while holding a strong reference to GrtContextImpl.
struct CtxLockGuard {
  std::shared_ptr<const GrtContextImpl> sp;
  const GrtContextImpl* raw = nullptr;
  DirectRelease direct_stack{};

  explicit CtxLockGuard(const std::shared_ptr<GrtContextImpl>& s)
      : sp(s), raw(s.get()) {
    raw->lock_ctx();
  }
  explicit CtxLockGuard(const std::shared_ptr<const GrtContextImpl>& s)
      : sp(s), raw(s.get()) {
    raw->lock_ctx();
  }
  explicit CtxLockGuard(const GrtContextImpl& c)
      : sp(c.weak_from_this().lock()), raw(&c) {
    raw->lock_ctx();
  }
  ~CtxLockGuard() noexcept {
    if (raw) {
      raw->unlock_ctx_and_drain(std::move(sp), direct_stack);
    }
  }
  void defer_direct(void* opaque, grt_release_fn_t fn) {
    if (!fn) return;
    if (raw->lock_depth == 1u && !direct_stack.fn) {
      direct_stack = DirectRelease{opaque, fn};
    } else {
      raw->pending_releases.direct.push_back(DirectRelease{opaque, fn});
    }
  }
  DeferredReleaseBag& bag() const noexcept { return raw->pending_releases; }
  CtxLockGuard(const CtxLockGuard&) = delete;
  CtxLockGuard& operator=(const CtxLockGuard&) = delete;
};

GrtBufferImpl::~GrtBufferImpl() {
  if (auto sp = owner_weak.lock()) {
    CtxLockGuard lk(sp);
    sp->unregister_buffer(base_addr, size, this);
    if (!sp->closed.load(std::memory_order_acquire) && sp->dev && sp->dev->is_faulted() && buf) {
      sp->dev->retire(std::move(buf));
    } else {
      buf.reset();
    }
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
  HandleLink link;
  bool owned_buf = false;
  gaudirt::HostBuffer owned;
  gaudirt::HostMapping borrowed;
  // Pre-allocated 1-node list slot (in grt_host_register) so arming a teardown waiter
  // in grt_host_unregister_v3 on GRT_ERR_INFLIGHT is strictly O(1), zero-alloc, noexcept.
  std::list<TeardownWaiter> waiter_node;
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
      CtxLockGuard lk(owner);
      auto& bag = lk.bag();
      if (!owner->closed.load(std::memory_order_acquire)) {
        if (state->addr != 0ull && state->bytes > 0u) {
          try {
            owner->wait_for_host_write(state->addr, state->bytes, bag);
          } catch (...) {
          }
        }
        try {
          owner->reap_completed(bag);
        } catch (...) {
        }
      }
      owner->release_lease_claim(state.get());
    }
  }
};

struct grt_graph_t {
  std::shared_ptr<GrtContextImpl> owner;
  HandleLink link;
  gaudirt::GraphExec exec;
  size_t peak_capture_sram_bytes = 0;
  std::shared_ptr<const FixedGraphRefs> fixed_refs;
  std::vector<RecordedLeaseDep> recorded_leases;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;
  bool uses_oob_flag = false;
};

namespace {
void disarm_retired_graph(void* ptr) noexcept {
  auto* g = static_cast<grt_graph_t*>(ptr);
  if (!g) return;
  if (g->fixed_refs) {
    for (const auto& p : g->fixed_refs->fixed_exts) {
      if (p) p->disarm();
    }
  }
  for (auto& kv : g->patches) {
    if (kv.second.bound_ext) kv.second.bound_ext->disarm();
  }
}

void destroy_retired_graph(void* ptr) noexcept {
  delete static_cast<grt_graph_t*>(ptr);
}
}  // namespace

struct grt_event_t {
  std::shared_ptr<GrtContextImpl> owner;
  gaudirt::Event ev;
  gaudirt::Event h2d_ev;
  gaudirt::Event d2h_ev;
};

struct grt_p2p_work_t {
  std::shared_ptr<GrtContextImpl> owner;
  gaudirt::P2pWork work;
  std::vector<std::shared_ptr<GrtBufferImpl>> keep_bufs;
};

struct grt_comm_t {
  std::shared_ptr<GrtContextImpl> owner;
  HandleLink link;
  std::shared_ptr<gaudirt::Comm> comm;
  uint32_t rank = 0u;
  uint32_t world_size = 0u;
  // Keeps managed grt_buffer_t allocations alive while registered on this Comm so
  // remote peers can never reference a freed HBM mapping.
  std::unordered_map<uint64_t, std::shared_ptr<GrtBufferImpl>> registered_bufs;

  ~grt_comm_t() {
    auto o = std::move(owner);
    std::shared_ptr<gaudirt::Comm> c_sp;
    if (o) {
      CtxLockGuard lk(o);
      auto& bag = lk.bag();
      if (!o->closed.load(std::memory_order_acquire)) {
        try {
          o->sync(bag);
        } catch (...) {
        }
      }
      {
        std::lock_guard<std::mutex> hlk(o->handles_mu);
        HandleList::unlink(link);
        c_sp = std::move(comm);
      }
      c_sp.reset();
      registered_bufs.clear();
      return;
    }
    comm.reset();
    registered_bufs.clear();
  }
};

namespace {

bool teardown_context_device_locked(GrtContextImpl& c,
                                    bool faulted,
                                    DeferredReleaseBag& fault_bag) noexcept {
  std::lock_guard<std::mutex> hlk(c.handles_mu);
  if (c.closed.load(std::memory_order_acquire) && !c.dev) {
    if (c.close_unconfirmed) {
      fault_bag.disarm_all_pins();
    }
    return !c.close_unconfirmed;
  }
  c.closed.store(true, std::memory_order_release);
  if (faulted) {
    c.close_was_faulted = true;
    if (c.dev) {
      gaudirt::detail::device_mark_faulted(*c.dev);
    }
  }
  c.profiler_enabled.store(false, std::memory_order_release);
  // Stop Comm p2p_thread instances before tearing down profiler and streams.
  for (HandleLink* n = c.live_comms.head.next; n != &c.live_comms.head; n = n->next) {
    auto* cm = static_cast<grt_comm_t*>(n->payload);
    if (cm) cm->comm.reset();
  }
  c.profiler.reset();
  // Destroy DMA streams strictly before retiring/resetting tx_ring.
  c.h2d_stream.reset();
  c.d2h_stream.reset();
  c.stream.reset();
  c.cache.reset();

  if (c.dev && faulted) {
    if (c.tx_ring) c.dev->retire(std::move(c.tx_ring));
    if (c.oob_flag_buf) c.dev->retire(std::move(c.oob_flag_buf));
    for (auto& kv : c.live_buffers) {
      if (auto b = kv.second.wp.lock()) {
        if (b->buf) gaudirt::detail::device_detach_external_buffer(b->buf);
      }
    }
    fault_bag.detach_all_buffers();
    for (HandleLink* n = c.live_mappings.head.next; n != &c.live_mappings.head; n = n->next) {
      auto* m = static_cast<grt_host_mapping_t*>(n->payload);
      if (m) {
        if (m->owned) gaudirt::detail::device_detach_external_host_buffer(m->owned);
        if (m->borrowed) gaudirt::detail::device_detach_external_host_mapping(m->borrowed);
      }
    }
    for (HandleLink* n = c.live_graphs.head.next; n != &c.live_graphs.head; n = n->next) {
      auto* g = static_cast<grt_graph_t*>(n->payload);
      if (g) gaudirt::detail::device_detach_external_graph_exec(g->exec);
    }
  } else {
    c.tx_ring.reset();
    c.oob_flag_buf.reset();
  }

  c.last_h2d_ev = {};
  c.last_d2h_ev = {};
  c.h2d_ordered_compute_epoch = {};
  c.d2h_ordered_compute_epoch = {};
  c.last_compute_ev = {};
  c.last_comm_evs.clear();
  c.oob_armed.store(false, std::memory_order_release);

  bool hw_stopped = true;
  if (c.dev) {
    try {
      c.dev->close();
    } catch (...) {
      hw_stopped = false;
    }
    if (c.dev->is_close_unconfirmed()) {
      hw_stopped = false;
    }
    c.dev.reset();
  }
  c.close_unconfirmed = !hw_stopped;
  const uint32_t term_state =
      hw_stopped ? (faulted ? static_cast<uint32_t>(GRT_CLOSE_STATE_CLOSED_AFTER_FAULT)
                            : static_cast<uint32_t>(GRT_CLOSE_STATE_CLOSED_CLEAN))
                 : static_cast<uint32_t>(GRT_CLOSE_STATE_CLOSED_UNCONFIRMED);
  c.terminal_close_state = term_state;
  for (auto& w : c.teardown_waiters) {
    w.close_state = term_state;
  }
  fault_bag.teardown_waiters.splice(fault_bag.teardown_waiters.end(), c.teardown_waiters);
  if (!hw_stopped) {
    fault_bag.disarm_all_pins();
    if (&fault_bag != &c.pending_releases) {
      c.pending_releases.disarm_all_pins();
    }
  }
  return hw_stopped;
}

int32_t close_state_to_status(uint32_t st) noexcept {
  switch (st) {
    case GRT_CLOSE_STATE_HANDLE_RELEASED_OPEN:
    case GRT_CLOSE_STATE_DRAINED_CHILDREN_ALIVE:
    case GRT_CLOSE_STATE_CLOSED_CLEAN:
      return GRT_OK;
    case GRT_CLOSE_STATE_CLOSED_AFTER_FAULT:
      return GRT_ERR_RUNTIME;
    case GRT_CLOSE_STATE_HANDLE_RELEASED_FAULTED:
    case GRT_CLOSE_STATE_CLOSED_UNCONFIRMED:
    default:
      return GRT_ERR_INFLIGHT;
  }
}

int32_t close_context_impl(const std::shared_ptr<GrtContextImpl>& sp,
                           uint32_t* out_close_state) noexcept {
  bool need_fault_close = false;
  bool already_closed = false;
  uint32_t term_state = 0u;
  {
    CtxLockGuard lk(sp);
    auto& bag = lk.bag();
    if (sp->closed.load(std::memory_order_acquire)) {
      already_closed = true;
      term_state = sp->terminal_close_state;
    } else {
      bool sync_ok = sp->dev && !sp->dev->is_faulted();
      if (sp->stream && sp->stream->is_capturing()) {
        try {
          sp->stream->abort_capture();
        } catch (...) {
          sync_ok = false;
        }
      }
      sp->extract_capture_to(bag);
      sp->active_capture_id.store(0ull, std::memory_order_release);
      if (sync_ok) {
        try {
          sp->sync(bag);
        } catch (const std::exception& e) {
          set_last_error(e.what());
          sync_ok = false;
        } catch (...) {
          set_last_error("grt_context_close: context sync failed");
          sync_ok = false;
        }
      }
      need_fault_close = !sync_ok || sp->is_faulted_locked();
      if (need_fault_close) {
        bag.tx_tickets.splice(bag.tx_tickets.end(), sp->tx_tickets);
        bag.pending_d2h.splice(bag.pending_d2h.end(), sp->pending_d2h);
        bag.inflight.splice(bag.inflight.end(), sp->inflight);
        bag.tx_tickets.splice(bag.tx_tickets.end(), sp->deferred_tx_tickets);
        bag.pending_d2h.splice(bag.pending_d2h.end(), sp->deferred_pending_d2h);
        bag.inflight.splice(bag.inflight.end(), sp->deferred_inflight);
        (void)teardown_context_device_locked(*sp, /*faulted=*/true, bag);
        term_state = sp->terminal_close_state;
      }
    }
    // `lk` drops here: if outermost (lock_depth 1 -> 0), all armed callbacks and
    // teardown_waiters run strictly outside ctx_mu!
  }
  if (already_closed || need_fault_close) {
    if (out_close_state) *out_close_state = term_state;
    if (term_state == GRT_CLOSE_STATE_CLOSED_UNCONFIRMED) {
      set_last_error("grt_context_close: faulted teardown could not confirm hardware stopped; "
                     "deferred callbacks suppressed and host memory is NOT safe to reuse");
      return GRT_ERR_INFLIGHT;
    }
    if (term_state == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT) {
      if (g_last_error[0] == '\0') {
        set_last_error("grt_context_close: context was faulted; hardware teardown confirmed stopped");
      }
      return GRT_ERR_RUNTIME;
    }
    return GRT_OK;
  }

  // Healthy path: completed ExternalPin callbacks have already executed if outermost.
  // If no external child handles remain, close Device now so GRT_ERR_INFLIGHT is reported
  // immediately if hlthunk_close/HblTransport teardown fails on a healthy context.
  uint32_t final_state = GRT_CLOSE_STATE_DRAINED_CHILDREN_ALIVE;
  {
    CtxLockGuard lk(sp);
    if (sp->closed.load(std::memory_order_acquire)) {
      final_state = sp->terminal_close_state;
    } else if (sp.use_count() == 2 &&  // local `sp` + `lk.sp`
               sp->handle_refcount.load(std::memory_order_acquire) == 0u) {
      (void)teardown_context_device_locked(*sp, /*faulted=*/false, lk.bag());
      final_state = sp->terminal_close_state;
    }
  }
  if (out_close_state) *out_close_state = final_state;
  if (final_state == GRT_CLOSE_STATE_CLOSED_UNCONFIRMED) {
    set_last_error("grt_context_close: device teardown could not confirm hardware stopped");
    return GRT_ERR_INFLIGHT;
  }
  return close_state_to_status(final_state);
}

}  // namespace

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
  c.lock_ctx();
  mu_ = &c;
}

ContextLock::~ContextLock() noexcept {
  if (mu_) {
    auto* c = static_cast<GrtContextImpl*>(mu_);
    mu_ = nullptr;
    c->unlock_ctx_and_drain();
  }
}

ContextLock::ContextLock(ContextLock&& other) noexcept
    : mu_(std::exchange(other.mu_, nullptr)) {}

ContextLock& ContextLock::operator=(ContextLock&& other) noexcept {
  if (this != &other) {
    if (mu_) {
      auto* c = static_cast<GrtContextImpl*>(mu_);
      mu_ = nullptr;
      c->unlock_ctx_and_drain();
    }
    mu_ = std::exchange(other.mu_, nullptr);
  }
  return *this;
}

Device& device(grt_context_t* ctx) {
  auto& c = require_ctx(ctx, "gaudirt::capi::device");
  c.require_open("gaudirt::capi::device");
  return *c.dev;
}

Stream& stream(grt_context_t* ctx) {
  auto& c = require_ctx(ctx, "gaudirt::capi::stream");
  c.require_open("gaudirt::capi::stream");
  return *c.stream;
}

ops::KernelCache& kernel_cache(grt_context_t* ctx) {
  auto& c = require_ctx(ctx, "gaudirt::capi::kernel_cache");
  if (c.closed.load(std::memory_order_acquire) || !c.cache) {
    throw std::runtime_error("gaudirt::capi::kernel_cache: context is closed");
  }
  return *c.cache;
}

SramArena& sram_arena(grt_context_t* ctx) {
  return require_ctx(ctx, "gaudirt::capi::sram_arena").sram;
}

void wait_for_host_write(grt_context_t* ctx, uint64_t addr, size_t bytes) {
  auto& c = require_ctx(ctx, "gaudirt::capi::wait_for_host_write");
  CtxLockGuard lk(c);
  auto& bag = lk.bag();
  c.require_open("gaudirt::capi::wait_for_host_write");
  c.wait_for_host_write(addr, bytes, bag);
}

void wait_for_readback(grt_context_t* ctx, uint64_t addr, size_t bytes) {
  auto& c = require_ctx(ctx, "gaudirt::capi::wait_for_readback");
  CtxLockGuard lk(c);
  auto& bag = lk.bag();
  c.require_open("gaudirt::capi::wait_for_readback");
  c.wait_for_readback(addr, bytes, bag);
}

}  // namespace gaudirt::capi

namespace gaudirt::capi_internal {

void clear_error() noexcept { clear_last_error(); }
void set_error(const char* msg) noexcept { set_last_error(msg ? msg : ""); }
int32_t translate_exc(const std::exception& e) noexcept { return translate_exception(e); }

gaudirt::Stream& stream_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  ctx->impl->require_open("GaudiRT C-ABI");
  return *ctx->impl->stream;
}

gaudirt::ops::KernelCache& cache_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  if (ctx->impl->closed.load(std::memory_order_acquire) || !ctx->impl->cache) {
    throw std::runtime_error("GaudiRT C-ABI: context is closed");
  }
  return *ctx->impl->cache;
}

gaudirt::SramArena& sram_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  return ctx->impl->sram;
}

gaudirt::AddrRef arm_oob_flag_locked(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) throw std::invalid_argument("GaudiRT C-ABI: null grt_context_t");
  auto& c = *ctx->impl;
  c.require_open("GaudiRT C-ABI");
  if (c.stream->is_capturing()) {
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
  return g_last_error;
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    auto& c = *ctx->impl;
    uint32_t cur = c.handle_refcount.load(std::memory_order_acquire);
    while (true) {
      if (cur == 0u || c.closed.load(std::memory_order_acquire)) {
        set_last_error("grt_context_retain: context is closed");
        return GRT_ERR_RUNTIME;
      }
      if (c.handle_refcount.compare_exchange_weak(
              cur, cur + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        break;
      }
    }
    try {
      *out_ctx = new grt_context_t{ctx->impl};
    } catch (...) {
      c.handle_refcount.fetch_sub(1u, std::memory_order_acq_rel);
      throw;
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_context_close_v2(grt_context_t* ctx, uint32_t* out_close_state) {
  clear_last_error();
  if (out_close_state) *out_close_state = 0u;
  if (!ctx) return GRT_OK;
  auto sp = std::move(ctx->impl);
  delete ctx;
  if (!sp) return GRT_OK;
  const uint32_t prev = sp->handle_refcount.fetch_sub(1u, std::memory_order_acq_rel);
  if (prev != 1u) {
    uint32_t st = GRT_CLOSE_STATE_HANDLE_RELEASED_OPEN;
    {
      CtxLockGuard lk(sp);
      if (sp->closed.load(std::memory_order_acquire)) {
        st = sp->terminal_close_state;
      } else if (sp->is_faulted_locked()) {
        st = GRT_CLOSE_STATE_HANDLE_RELEASED_FAULTED;
      }
    }
    if (out_close_state) *out_close_state = st;
    if (st == GRT_CLOSE_STATE_HANDLE_RELEASED_FAULTED) {
      set_last_error("grt_context_close: released non-final handle of a faulted context; "
                     "hardware is NOT yet confirmed stopped");
    } else if (st == GRT_CLOSE_STATE_CLOSED_UNCONFIRMED) {
      set_last_error("grt_context_close: hardware teardown could not be confirmed stopped");
    } else if (st == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT) {
      set_last_error("grt_context_close: context was faulted; hardware teardown confirmed stopped");
    }
    return close_state_to_status(st);
  }
  uint32_t st = 0u;
  const int32_t rc = close_context_impl(sp, &st);
  if (out_close_state) *out_close_state = st;
  if (rc == GRT_ERR_RUNTIME && g_last_error[0] == '\0') {
    set_last_error("grt_context_close: context was faulted; hardware teardown confirmed stopped");
  } else if (rc == GRT_ERR_INFLIGHT && g_last_error[0] == '\0') {
    set_last_error("grt_context_close: hardware teardown could not be confirmed stopped");
  }
  return rc;
}

void grt_context_destroy(grt_context_t* ctx) {
  const int32_t rc = grt_context_close_v2(ctx, nullptr);
  if (rc == GRT_ERR_INFLIGHT) {
    std::fprintf(stderr,
                 "[GaudiRT ERROR] grt_context_destroy: hardware teardown could not be confirmed "
                 "stopped (ClosedUnconfirmed); deferred pin callbacks were suppressed and host "
                 "memory is NOT safe to reuse\n");
  }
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
    ctx->impl->lock_ctx();
  }
}

void grt_context_unlock(grt_context_t* ctx) {
  if (ctx && ctx->impl) {
    // Keep GrtContextImpl alive across callbacks fired after the outermost unlock.
    auto keep = ctx->impl;
    keep->unlock_ctx_and_drain(keep);
  }
}

int32_t grt_context_sync(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_context_sync: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(ctx->impl);
    auto& bag = lk.bag();
    ctx->impl->sync(bag);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_context_check_and_clear_oob");
    if (c.stream->is_capturing()) {
      return GRT_OK;
    }
    if (!c.oob_armed.load(std::memory_order_acquire)) {
      return GRT_OK;
    }
    c.stream->sync();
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

uint64_t grt_context_sram_base_addr(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  CtxLockGuard lk(ctx->impl);
  return ctx->impl->sram.base();
}

uint64_t grt_context_last_submit_seq(const grt_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->submit_seq.load(std::memory_order_acquire) : 0ull;
}

uint64_t grt_context_poll_completed_seq(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) return 0ull;
  try {
    CtxLockGuard lk(ctx->impl);
    auto& bag = lk.bag();
    if (!ctx->impl->closed.load(std::memory_order_acquire)) {
      ctx->impl->reap_all_nonblocking(bag);
    }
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
  CtxLockGuard lk(ctx->impl);
  return static_cast<uint64_t>(ctx->impl->sram.used());
}

int32_t grt_context_sram_code_pool_stats(const grt_context_t* ctx,
                                         grt_sram_code_pool_stats_t* out_stats) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_stats) {
    set_last_error("grt_context_sram_code_pool_stats: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(ctx->impl);
    ctx->impl->require_open("grt_context_sram_code_pool_stats");
    const auto st = ctx->impl->dev->sram_code_pool_stats();
    out_stats->capacity_bytes = st.capacity_bytes;
    out_stats->used_bytes = st.used_bytes;
    out_stats->peak_bytes = st.peak_bytes;
    out_stats->live_unique_kernels = st.live_unique_kernels;
    out_stats->live_hbm_spill_count = st.live_hbm_spill_count;
    out_stats->live_hbm_spill_bytes = st.live_hbm_spill_bytes;
    out_stats->total_hbm_spill_count = st.total_hbm_spill_count;
    out_stats->total_hbm_spill_bytes = st.total_hbm_spill_bytes;
    out_stats->dedup_hits = st.dedup_hits;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("grt_context_sram_code_pool_stats: unknown exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_sram_mark(const grt_context_t* ctx, size_t* out_mark) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_mark) {
    set_last_error("grt_sram_mark: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  CtxLockGuard lk(ctx->impl);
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
    CtxLockGuard lk(ctx->impl);
    ctx->impl->sram.restore(mark);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_sram_prefetch");
    const size_t eff_align = (alignment == 0u) ? 256u : alignment;
    const gaudirt::AddrRef src_ref(
        hbm_src.addr, hbm_src.graph_id, hbm_src.patch_id, hbm_src.patch_offset);
    gaudirt::SramSlice sl{};
    const grt_operand_span_t rd{hbm_src, bytes};
    // prefetch_to_sram() advances c.sram.used(); pass op_sram_bytes=0 so capture does not
    // double-count sram.used() when computing capture.peak_sram_bytes.
    c.run_prepared_op(
        *c.stream, /*is_comm_stream=*/false,
        bytes > 0u ? &rd : nullptr, bytes > 0u ? 1u : 0u,
        nullptr, 0u, 0u, bag,
        [&]() {
          sl = c.stream->prefetch_to_sram(c.sram, src_ref, bytes, eff_align);
        });
    *out_sram_addr = sl.addr;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(ctx->impl);
    auto& bag = lk.bag();
    ctx->impl->require_open("grt_context_hbm_mem_info");
    ctx->impl->reap_completed(bag);
    uint64_t free_b = 0ull, total_b = 0ull;
    ctx->impl->dev->mem_get_info(free_b, total_b);
    *out_free_bytes = free_b;
    *out_total_bytes = total_b;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  CtxLockGuard lk(ctx->impl);
  return (ctx->impl->stream && ctx->impl->stream->is_eager_batching()) ? 1 : 0;
}

uint64_t grt_context_capture_id(const grt_context_t* ctx) {
  return (ctx && ctx->impl)
             ? ctx->impl->active_capture_id.load(std::memory_order_acquire)
             : 0ull;
}

uint64_t grt_context_capture_op_index(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  CtxLockGuard lk(ctx->impl);
  if (ctx->impl->active_capture_id.load(std::memory_order_acquire) == 0ull ||
      !ctx->impl->stream) {
    return 0ull;
  }
  return ctx->impl->stream->capture_op_index();
}

uint64_t grt_context_captured_tpc_ops(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  CtxLockGuard lk(ctx->impl);
  return ctx->impl->stream ? static_cast<uint64_t>(ctx->impl->stream->captured_tpc_ops()) : 0ull;
}

uint64_t grt_context_captured_mme_ops(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  CtxLockGuard lk(ctx->impl);
  return ctx->impl->stream ? static_cast<uint64_t>(ctx->impl->stream->captured_mme_ops()) : 0ull;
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
    CtxLockGuard lk(ctx->impl);
    c.require_open("grt_context_pin_external");
    if (expected_capture_id != 0ull) {
      if (!c.stream->is_capturing() || c.capture.capture_id != expected_capture_id) {
        throw std::invalid_argument(
            "grt_context_pin_external: expected_capture_id does not match active capture");
      }
      auto pin = std::make_shared<ExternalPin>(nullptr, nullptr);
      c.capture.fixed_exts.push_back(pin);
      pin->arm(opaque, release_fn);
      return GRT_OK;
    }
    if (c.stream->is_capturing()) {
      throw std::invalid_argument(
          "grt_context_pin_external: context is capturing; pass active capture_id");
    }
    if (c.inflight.empty()) {
      lk.defer_direct(opaque, release_fn);
      return GRT_OK;
    }
    auto pin = std::make_shared<ExternalPin>(nullptr, nullptr);
    c.inflight.back().keep_externals.push_back(pin);
    pin->arm(opaque, release_fn);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_context_prepare_op(grt_context_t* ctx,
                               const grt_operand_span_t* read_spans,
                               size_t num_reads,
                               const grt_operand_span_t* write_spans,
                               size_t num_writes,
                               size_t op_sram_bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_context_prepare_op: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  if ((num_reads > 0u && !read_spans) || (num_writes > 0u && !write_spans)) {
    set_last_error("grt_context_prepare_op: null span array with non-zero count");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(ctx->impl);
    c.require_open("grt_context_prepare_op");
    if (c.staged_op.active) {
      set_last_error("grt_context_prepare_op: nested prepared op is not supported");
      return GRT_ERR_INVALID_ARG;
    }
    if (c.stream->is_capturing()) {
      GrtContextImpl::PreparedSubmission ps;
      ps.capture_reads.assign(read_spans, read_spans + num_reads);
      ps.capture_writes.assign(write_spans, write_spans + num_writes);
      ps.capture_sram_bytes = op_sram_bytes;
      ps.capturing = true;
      ps.active = true;
      c.staged_op = std::move(ps);
      return GRT_OK;
    }
    c.staged_op = c.prepare_spans_submission(
        *c.stream, /*is_comm_stream=*/false,
        read_spans, num_reads, write_spans, num_writes, lk.bag());
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_context_commit_op(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_context_commit_op: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(ctx->impl);
    if (!c.staged_op.active) {
      set_last_error("grt_context_commit_op: no prepared op is active");
      return GRT_ERR_INVALID_ARG;
    }
    if (c.staged_op.capturing) {
      auto ps = std::move(c.staged_op);
      c.staged_op.active = false;
      c.require_open("grt_context_commit_op");
      c.record_capture_operands(
          ps.capture_reads.empty() ? nullptr : ps.capture_reads.data(), ps.capture_reads.size(),
          ps.capture_writes.empty() ? nullptr : ps.capture_writes.data(), ps.capture_writes.size(),
          ps.capture_sram_bytes);
      return GRT_OK;
    }
    if (!c.stream) {
      c.quarantine_prepared_noexcept(c.staged_op);
      set_last_error("grt_context_commit_op: context is closed");
      return GRT_ERR_RUNTIME;
    }
    c.publish_prepared_noexcept(c.staged_op, *c.stream, /*as_comm=*/false);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_context_abort_op(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return;
  auto& c = *ctx->impl;
  CtxLockGuard lk(ctx->impl);
  if (!c.staged_op.active) return;
  if (c.staged_op.capturing || !c.stream) {
    c.discard_prepared_noexcept(c.staged_op);
    return;
  }
  c.resolve_aborted_prepared_noexcept(c.staged_op, *c.stream, /*as_comm=*/false);
}

int32_t grt_capture_record_sram_bytes(grt_context_t* ctx, size_t op_sram_bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_capture_record_sram_bytes: ctx is null");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(ctx->impl);
    auto& c = *ctx->impl;
    c.require_open("grt_capture_record_sram_bytes");
    if (!c.stream || !c.stream->is_capturing()) {
      set_last_error("grt_capture_record_sram_bytes: requires active stream capture");
      return GRT_ERR_INVALID_ARG;
    }
    if (op_sram_bytes > 0u) {
      c.record_capture_operands(nullptr, 0u, nullptr, 0u, op_sram_bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_buffer_alloc");
    c.reap_completed(bag);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_buffer_free(grt_buffer_t* buf) {
  if (!buf) return;
  auto owner = buf->owner;
  if (owner) {
    CtxLockGuard lk(owner);
    auto& bag = lk.bag();
    delete buf;
    if (!owner->closed.load(std::memory_order_acquire)) {
      try {
        owner->reap_completed(bag);
      } catch (...) {
      }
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
      CtxLockGuard lk(c);
      auto& bag = lk.bag();
      c.require_open("grt_copy_h2d");
      if (c.stream->is_capturing()) {
        throw std::runtime_error(
            "grt_copy_h2d: host-to-device PDMA copy is not allowed during active Stream Capture");
      }
      if (c.has_active_lease_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            "grt_copy_h2d: destination overlaps an active exclusive workspace lease");
      }
      c.wait_for_host_write(dst_addr, bytes, bag);
      c.dev->copy_h2d(dst_addr, src, bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
      CtxLockGuard lk(c);
      auto& bag = lk.bag();
      c.require_open("grt_copy_d2h");
      if (c.stream->is_capturing()) {
        throw std::runtime_error(
            "grt_copy_d2h: device-to-host PDMA readback is not allowed during active Stream Capture");
      }
      c.wait_for_readback(src_addr, bytes, bag);
      c.dev->copy_d2h(dst, src_addr, bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

size_t grt_copy_h2d_async_max_bytes(void) {
  return kAsyncH2DMaxBytes;
}

size_t grt_copy_h2d_batch_async_max_descs(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_copy_h2d_batch_async_max_descs: ctx is null");
    return 0u;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(ctx->impl);
    c.require_open("grt_copy_h2d_batch_async_max_descs");
    c.ensure_h2d_stream();
    return gaudirt::detail::stream_pdma_batch_max_descs(*c.h2d_stream);
  } catch (const std::exception& e) {
    set_last_error(e.what());
    return 0u;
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
    const grt_h2d_copy_desc_t desc{dst_addr, src, bytes};
    auto& c = *ctx->impl;
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.submit_staged_h2d_batch_locked(&desc, 1u, bag, "grt_copy_h2d_async");
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_copy_h2d_batch_async(grt_context_t* ctx,
                                 const grt_h2d_copy_desc_t* descs,
                                 size_t count) {
  clear_last_error();
  if (!ctx || !ctx->impl || (count > 0u && !descs)) {
    set_last_error("grt_copy_h2d_batch_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.submit_staged_h2d_batch_locked(descs, count, bag, "grt_copy_h2d_batch_async");
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(ctx->impl);
    c.require_open("grt_copy_d2h_async");
    if (c.stream->is_capturing()) {
      throw std::runtime_error(
          "grt_copy_d2h_async: device-to-host PDMA readback is not allowed during active Stream Capture");
    }
    if (bytes == 0u) {
      lk.defer_direct(dst_pin_opaque, dst_pin_release_fn);
      return GRT_OK;
    }
    throw UnsupportedError(
        "grt_copy_d2h_async: unpinned asynchronous D2H requires deferred host copying on wait/query "
        "and is unsupported; use grt_copy_d2h() or grt_copy_d2h_pinned_async_v2()");
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
      CtxLockGuard lk(c);
      auto& bag = lk.bag();
      c.require_open("grt_memset_u32");
      if (c.stream->is_capturing()) {
        throw std::runtime_error(
            "grt_memset_u32: PDMA memset is not allowed during active Stream Capture");
      }
      if (c.has_active_lease_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            "grt_memset_u32: destination overlaps an active exclusive workspace lease");
      }
      c.wait_for_host_write(dst_addr, bytes, bag);
      c.dev->memset_u32(dst_addr, value, bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_copy_d2d");
    if (c.has_active_lease_overlap(dst_addr, bytes)) {
      throw std::invalid_argument(
          "grt_copy_d2d: destination overlaps an active exclusive workspace lease");
    }
    // Chunk into <= 512 MiB 2D EDMA transfers (rows striped across all 5 EDMA engines).
    // Prepare buffer retention BEFORE the first EDMA command so post-submit publish is
    // strictly zero-alloc and noexcept, and partial multi-chunk failures retain both buffers.
    const grt_operand_span_t rd{grt_addr_t{src_addr, 0ull, 0u, 0ll}, bytes};
    const grt_operand_span_t wr{grt_addr_t{dst_addr, 0ull, 0u, 0ll}, bytes};
    c.run_prepared_op(
        *c.stream, /*is_comm_stream=*/false, &rd, 1u, &wr, 1u, 0u, bag, [&]() {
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
              c.stream->edma_copy_2d(ep);
              off += full_rows * kRowStripe;
            } else {
              gaudirt::EdmaCopy2DParams ep{};
              ep.dst = gaudirt::AddrRef(dst_addr + off);
              ep.src = gaudirt::AddrRef(src_addr + off);
              ep.row_bytes = static_cast<uint32_t>(chunk);
              ep.rows = 1u;
              c.stream->edma_copy_2d(ep);
              off += chunk;
            }
          }
        });
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    std::lock_guard<std::mutex> hlk(c.handles_mu);
    if (c.closed.load(std::memory_order_acquire) || !c.dev) {
      throw std::runtime_error("grt_host_register: context is closed");
    }
    gaudirt::HostMapping mapping = c.dev->register_host_memory(host_ptr, bytes);
    const uint64_t dev_va = mapping.dev_addr;
    auto handle = std::make_unique<grt_host_mapping_t>();
    handle->owner = ctx->impl;
    handle->owned_buf = false;
    handle->waiter_node.emplace_back();
    handle->borrowed = std::move(mapping);
    c.live_mappings.push_back(handle->link, handle.get());
    *out_dev_addr = dev_va;
    *out_mapping = handle.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_host_unregister_v3(grt_host_mapping_t* mapping,
                               void* done_opaque,
                               grt_teardown_done_fn_t on_done) {
  clear_last_error();
  if (!mapping) return GRT_OK;
  auto owner = std::move(mapping->owner);
  int32_t rc = GRT_OK;
  if (owner) {
    CtxLockGuard lk(owner);
    auto& bag = lk.bag();
    auto arm_waiter = [&](std::list<TeardownWaiter>& dst, uint32_t st) noexcept {
      if (!on_done) return;
      if (mapping->waiter_node.empty()) {
        // Fallback only for mappings created outside grt_host_register.
        try {
          dst.push_back(TeardownWaiter{done_opaque, on_done, st});
        } catch (...) {
          std::fprintf(stderr,
                       "[GaudiRT ERROR] grt_host_unregister_v3: OOM arming teardown waiter\n");
        }
        return;
      }
      mapping->waiter_node.front() = TeardownWaiter{done_opaque, on_done, st};
      dst.splice(dst.end(), mapping->waiter_node);
    };
    if (owner->closed.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> hlk(owner->handles_mu);
      HandleList::unlink(mapping->link);
      mapping->borrowed.reset();
      mapping->owned.reset();
      if (owner->close_unconfirmed) {
        set_last_error("grt_host_unregister_v3: owning context teardown was unconfirmed; "
                       "host memory is NOT safe to free or reuse");
        arm_waiter(bag.teardown_waiters, GRT_CLOSE_STATE_CLOSED_UNCONFIRMED);
        rc = GRT_ERR_INFLIGHT;
      }
    } else {
      bool sync_ok = owner->dev && !owner->dev->is_faulted();
      if (sync_ok) {
        try {
          owner->sync(bag);
        } catch (const std::exception& e) {
          set_last_error(e.what());
          sync_ok = false;
        } catch (...) {
          set_last_error("grt_host_unregister_v3: context sync failed");
          sync_ok = false;
        }
      }
      if (owner->dev && owner->dev->is_faulted()) {
        sync_ok = false;
      }
      std::lock_guard<std::mutex> hlk(owner->handles_mu);
      HandleList::unlink(mapping->link);
      if (!sync_ok) {
        // Do NOT unmap PMMU while PDMA may still reference this host mapping.
        if (owner->dev) {
          if (mapping->borrowed) owner->dev->retire(std::move(mapping->borrowed));
          if (mapping->owned) owner->dev->retire(std::move(mapping->owned));
        }
        if (g_last_error[0] == '\0') {
          set_last_error(
              "grt_host_unregister_v3: device is faulted; mapping retired until confirmed close");
        }
        arm_waiter(owner->teardown_waiters, 0u);
        rc = GRT_ERR_INFLIGHT;
      } else {
        const bool had_dev = (owner->dev != nullptr);
        mapping->borrowed.reset();
        mapping->owned.reset();
        if (had_dev && owner->dev->is_faulted()) {
          set_last_error(
              "grt_host_unregister_v3: PMMU unmap failed; host memory is NOT safe to free or reuse");
          arm_waiter(owner->teardown_waiters, 0u);
          rc = GRT_ERR_INFLIGHT;
        }
      }
    }
  } else {
    mapping->borrowed.reset();
    mapping->owned.reset();
  }
  delete mapping;
  return rc;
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
    std::lock_guard<std::mutex> hlk(c.handles_mu);
    if (c.closed.load(std::memory_order_acquire) || !c.dev) {
      throw std::runtime_error("grt_host_alloc_pinned: context is closed");
    }
    gaudirt::HostBuffer buf = c.dev->alloc_host_pinned(bytes);
    void* hptr = buf.host_ptr;
    const uint64_t dev_va = buf.dev_addr;
    auto handle = std::make_unique<grt_host_mapping_t>();
    handle->owner = ctx->impl;
    handle->owned_buf = true;
    handle->owned = std::move(buf);
    c.live_mappings.push_back(handle->link, handle.get());
    *out_host_ptr = hptr;
    *out_dev_addr = dev_va;
    *out_mapping = handle.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_host_free_pinned(grt_host_mapping_t* mapping) {
  if (!mapping) return;
  auto owner = std::move(mapping->owner);
  if (owner) {
    std::lock_guard<std::mutex> hlk(owner->handles_mu);
    HandleList::unlink(mapping->link);
    if (!owner->closed.load(std::memory_order_acquire) && owner->dev && owner->dev->is_faulted()) {
      if (mapping->owned) owner->dev->retire(std::move(mapping->owned));
      if (mapping->borrowed) owner->dev->retire(std::move(mapping->borrowed));
    } else {
      mapping->owned.reset();
      mapping->borrowed.reset();
    }
  } else {
    mapping->owned.reset();
    mapping->borrowed.reset();
  }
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
    set_last_error_fmt(api_name, ": null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(ctx->impl);
    auto& bag = lk.bag();
    c.require_open(api_name);
    if (c.stream->is_capturing()) {
      throw std::runtime_error(
          std::string(api_name) +
          ": host-to-device PDMA copy is not allowed during active Stream Capture");
    }
    if (bytes > 0u) {
      gaudirt::detail::validate_dma_range(dst_addr, bytes, api_name);
      gaudirt::detail::validate_dma_range(src_host_dev_va, bytes, api_name);
      if (c.has_active_lease_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            std::string(api_name) +
            ": destination overlaps an active exclusive workspace lease");
      }
    }
    if (bytes == 0u) {
      lk.defer_direct(src_pin_opaque, src_pin_release_fn);
      return GRT_OK;
    }

    // Pre-allocate unarmed pin and single-node staged TxTicket list BEFORE issuing
    // copy_h2d so both commit and fault quarantine are O(1), noexcept, and zero-alloc.
    std::shared_ptr<ExternalPin> pin_sp;
    if (src_pin_release_fn) {
      pin_sp = std::make_shared<ExternalPin>(nullptr, nullptr);
    }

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
    c.order_dma_after_compute_locked(*c.h2d_stream, c.h2d_ordered_compute_epoch);
    for (const auto& ce : c.last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        c.h2d_stream->wait(ce);
      }
    }
    if (c.last_d2h_ev.valid() && !c.last_d2h_ev.is_complete()) {
      c.h2d_stream->wait(c.last_d2h_ev);
    }
    // Pre-reserve Compute consumer wait so post-submit record+wait is strictly noexcept.
    gaudirt::detail::stream_prepare_wait_producer(*c.stream, *c.h2d_stream);

    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_dma_commit(
        /*wait_after_submit=*/false,
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*c.h2d_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*c.h2d_stream); },
        [&]() { c.h2d_stream->copy_h2d(dst_addr, src_host_dev_va, bytes); },
        [&]() { c.h2d_stream->sync(); },
        [&]() noexcept {
          gaudirt::Event tx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*c.h2d_stream, *c.stream);
          c.last_h2d_ev = tx_ev;
          staged.front().ev = std::move(tx_ev);
          if (pin_sp) pin_sp->arm(src_pin_opaque, src_pin_release_fn);
          c.tx_tickets.splice(c.tx_tickets.end(), staged);
        },
        [&]() noexcept {
          gaudirt::detail::stream_fault_and_quarantine(*c.h2d_stream);
          if (pin_sp) pin_sp->arm(src_pin_opaque, src_pin_release_fn);
          c.deferred_tx_tickets.splice(c.deferred_tx_tickets.end(), staged);
          c.any_dma_quarantined = true;
        },
        [&]() { c.reap_tx_tickets(bag); },
        &err);
    if (outcome == gaudirt::detail::DmaCommitOutcome::Accepted) {
      return GRT_OK;
    }
    if (outcome == gaudirt::detail::DmaCommitOutcome::Indeterminate) {
      set_last_error_from_eptr(err, "pinned H2D PDMA faulted while possibly in flight");
      if (!allow_inflight_error) {
        std::fprintf(stderr,
                     "[GaudiRT FATAL] %s: undrainable indeterminate H2D PDMA fault; "
                     "legacy 2-state API cannot return safely without risking caller "
                     "use-after-free (use grt_copy_h2d_pinned_async_v2 + GRT_ERR_INFLIGHT)\n",
                     api_name);
        std::abort();
      }
      return GRT_ERR_INFLIGHT;
    }
    if (err) std::rethrow_exception(err);
    return GRT_ERR_RUNTIME;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    set_last_error_fmt(api_name, ": null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(ctx->impl);
    auto& bag = lk.bag();
    c.require_open(api_name);
    if (c.stream->is_capturing()) {
      throw std::runtime_error(
          std::string(api_name) +
          ": device-to-host PDMA readback is not allowed during active Stream Capture");
    }
    if (bytes > 0u) {
      gaudirt::detail::validate_dma_range(dst_host_dev_va, bytes, api_name);
      gaudirt::detail::validate_dma_range(src_addr, bytes, api_name);
    }
    if (bytes == 0u) {
      lk.defer_direct(dst_pin_opaque, dst_pin_release_fn);
      return GRT_OK;
    }

    // Pre-allocate unarmed pin and single-node staged PendingD2H list BEFORE issuing
    // copy_d2h so both commit and fault quarantine are O(1), noexcept, and zero-alloc.
    std::shared_ptr<ExternalPin> pin_sp;
    if (dst_pin_release_fn) {
      pin_sp = std::make_shared<ExternalPin>(nullptr, nullptr);
    }

    c.ensure_d2h_stream();

    auto keep_src = c.find_containing_buffer(src_addr);
    std::list<PendingD2H> staged;
    staged.push_back(PendingD2H{gaudirt::Event{}, pin_sp, std::move(keep_src)});

    // Hardware-order DmaD2H AFTER active Compute, H2D, and Comm work (zero CPU blocking).
    c.order_dma_after_compute_locked(*c.d2h_stream, c.d2h_ordered_compute_epoch);
    if (c.last_h2d_ev.valid() && !c.last_h2d_ev.is_complete()) {
      c.d2h_stream->wait(c.last_h2d_ev);
    }
    for (const auto& ce : c.last_comm_evs) {
      if (ce.valid() && !ce.is_complete()) {
        c.d2h_stream->wait(ce);
      }
    }
    // Pre-reserve Compute WAR consumer wait so post-submit record+wait is strictly noexcept.
    gaudirt::detail::stream_prepare_wait_producer(*c.stream, *c.d2h_stream);

    std::exception_ptr err;
    const auto outcome = gaudirt::detail::run_dma_commit(
        /*wait_after_submit=*/false,
        [&]() noexcept { return gaudirt::detail::stream_submit_epoch(*c.d2h_stream); },
        [&]() noexcept { return gaudirt::detail::stream_is_faulted(*c.d2h_stream); },
        [&]() { c.d2h_stream->copy_d2h(dst_host_dev_va, src_addr, bytes); },
        [&]() { c.d2h_stream->sync(); },
        [&]() noexcept {
          gaudirt::Event rx_ev =
              gaudirt::detail::stream_record_and_wait_prepared_noexcept(*c.d2h_stream, *c.stream);
          c.last_d2h_ev = rx_ev;
          staged.front().ev = std::move(rx_ev);
          if (pin_sp) pin_sp->arm(dst_pin_opaque, dst_pin_release_fn);
          c.pending_d2h.splice(c.pending_d2h.end(), staged);
        },
        [&]() noexcept {
          gaudirt::detail::stream_fault_and_quarantine(*c.d2h_stream);
          if (pin_sp) pin_sp->arm(dst_pin_opaque, dst_pin_release_fn);
          c.deferred_pending_d2h.splice(c.deferred_pending_d2h.end(), staged);
          c.any_dma_quarantined = true;
        },
        [&]() { c.reap_completed_d2h(bag); },
        &err);
    if (outcome == gaudirt::detail::DmaCommitOutcome::Accepted) {
      return GRT_OK;
    }
    if (outcome == gaudirt::detail::DmaCommitOutcome::Indeterminate) {
      set_last_error_from_eptr(err, "pinned D2H PDMA faulted while possibly in flight");
      if (!allow_inflight_error) {
        std::fprintf(stderr,
                     "[GaudiRT FATAL] %s: undrainable indeterminate D2H PDMA fault; "
                     "legacy 2-state API cannot return safely without risking caller "
                     "use-after-free (use grt_copy_d2h_pinned_async_v2 + GRT_ERR_INFLIGHT)\n",
                     api_name);
        std::abort();
      }
      return GRT_ERR_INFLIGHT;
    }
    if (err) std::rethrow_exception(err);
    return GRT_ERR_RUNTIME;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_lease_create");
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_lease_update");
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_lease_wait_and_copy_h2d");
    const size_t to_drain = std::max(drain_bytes, std::max(copy_bytes, lease->state->bytes));
    if (to_drain > 0u) {
      c.wait_for_host_write(lease->state->addr, to_drain, bag);
    }
    if (copy_bytes > 0u) {
      c.dev->copy_h2d(lease->state->addr, src, copy_bytes);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_lease_attach_to_capture");
    if (!c.stream->is_capturing()) {
      throw std::invalid_argument("grt_lease_attach_to_capture: context is not capturing");
    }
    c.capture.recorded_leases.push_back(RecordedLeaseDep{
        lease->state, lease->state->topology_epoch.load(std::memory_order_acquire)});
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_capture_begin");
    c.stream->begin_capture();
    c.extract_capture_to(bag);
    const uint64_t cap_id = g_next_capture_id.fetch_add(1ull, std::memory_order_relaxed);
    c.capture.capture_id = cap_id;
    c.capture.peak_sram_bytes = c.sram.used();
    c.active_capture_id.store(cap_id, std::memory_order_release);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_capture_param_addr");
    gaudirt::AddrRef ref = c.stream->param_addr(initial_addr);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_capture_param_srf");
    gaudirt::SrfArg ref = c.stream->param_srf(initial_val);
    out_slot->graph_id = ref.graph_id;
    out_slot->patch_id = ref.patch_id;
    out_slot->reserved = 0u;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_capture_param_edma_bytes");
    gaudirt::EdmaBytesArg ref = c.stream->param_edma_bytes(max_bytes);
    out_slot->graph_id = ref.graph_id;
    out_slot->patch_id = ref.patch_id;
    out_slot->reserved = 0u;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_capture_edma_copy_dynamic");
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    const gaudirt::EdmaBytesArg arg(max_bytes, bytes_slot.graph_id, bytes_slot.patch_id);
    const grt_operand_span_t rd{src_addr, max_bytes};
    const grt_operand_span_t wr{dst_addr, max_bytes};
    c.run_prepared_op(
        *c.stream, /*is_comm_stream=*/false,
        max_bytes > 0u ? &rd : nullptr, max_bytes > 0u ? 1u : 0u,
        max_bytes > 0u ? &wr : nullptr, max_bytes > 0u ? 1u : 0u,
        0u, bag, [&]() {
          c.stream->edma_copy(to_ref(dst_addr), to_ref(src_addr), arg);
        });
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_capture_param_comm_slices");
    gaudirt::CommSliceArg ref =
        c.stream->param_comm_slices(world_size, max_send_bytes, max_recv_bytes);
    c.capture.comm_slice_args[ref.patch_id] = ref;
    out_slot->graph_id = ref.graph_id;
    out_slot->patch_id = ref.patch_id;
    out_slot->reserved = 0u;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_capture_mark_ephemeral(grt_context_t* ctx,
                                   uint64_t hbm_addr,
                                   size_t bytes,
                                   size_t op_begin,
                                   size_t op_end) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_capture_mark_ephemeral: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    CtxLockGuard lk(c);
    c.require_open("grt_capture_mark_ephemeral");
    if (!c.stream->is_capturing()) {
      throw std::invalid_argument("grt_capture_mark_ephemeral: stream is not capturing");
    }
    c.stream->mark_capture_ephemeral(hbm_addr, bytes, op_begin, op_end);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    ActiveCaptureState cap;
    std::unique_ptr<grt_graph_t> g;
    {
      CtxLockGuard lk(c);
      c.require_open("grt_capture_end");
      cap = std::move(c.capture);
      c.capture.reset();
      gaudirt::GraphExec exec;
      try {
        exec = c.stream->end_capture();
        c.active_capture_id.store(0ull, std::memory_order_release);
      } catch (...) {
        if (!c.stream->is_capturing()) {
          c.active_capture_id.store(0ull, std::memory_order_release);
        } else {
          c.capture = std::move(cap);
        }
        throw;
      }

      g = std::make_unique<grt_graph_t>();
      g->owner = ctx->impl;
      g->exec = std::move(exec);
      g->peak_capture_sram_bytes = cap.peak_sram_bytes;
      g->fixed_refs = cap.finalize_fixed_refs();
      g->recorded_leases = std::move(cap.recorded_leases);
      g->patches = std::move(cap.patches);
      g->uses_oob_flag = cap.uses_oob_flag;
      {
        std::lock_guard<std::mutex> hlk(c.handles_mu);
        c.live_graphs.push_back(g->link, g.get());
      }
      *out_graph = g.release();
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_capture_abort(grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return;
  CtxLockGuard lk(ctx->impl);
  auto& bag = lk.bag();
  if (ctx->impl->stream) {
    try {
      ctx->impl->stream->abort_capture();
    } catch (...) {
    }
  }
  ctx->impl->extract_capture_to(bag);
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
    CtxLockGuard lk(graph->owner);
    graph->owner->require_open("grt_graph_set_addr_checked");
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
    std::list<std::shared_ptr<ExternalPin>> new_ext_slot;
    if (external_release_fn) {
      new_ext = std::make_shared<ExternalPin>(nullptr, nullptr);
      new_ext_slot.emplace_back();
    }
    const gaudirt::PatchSlot slot{param.graph_id, param.patch_id};
    graph->exec.set_addr(slot, new_addr);
    it->second.current_addr = new_addr;
    it->second.bound_bytes = buffer_bytes;
    it->second.bound_buf = std::move(managed);
    if (new_ext) new_ext->arm(external_opaque, external_release_fn);
    if (it->second.bound_ext) {
      it->second.bound_ext_slot.front() = std::move(it->second.bound_ext);
      lk.bag().exts.splice(lk.bag().exts.end(), it->second.bound_ext_slot);
    }
    it->second.bound_ext = std::move(new_ext);
    it->second.bound_ext_slot = std::move(new_ext_slot);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(graph->owner);
    graph->owner->require_open("grt_graph_set_srf");
    graph->exec.set_srf(gaudirt::PatchSlot{slot.graph_id, slot.patch_id}, new_val);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(graph->owner);
    graph->owner->require_open("grt_graph_set_edma_bytes");
    graph->exec.set_edma_bytes(gaudirt::PatchSlot{slot.graph_id, slot.patch_id}, actual_bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(graph->owner);
    graph->owner->require_open("grt_graph_set_comm_slices");
    graph->exec.set_comm_slices(
        gaudirt::PatchSlot{slot.graph_id, slot.patch_id}, send_bytes, recv_bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

uint64_t grt_graph_slot_required_bytes(const grt_graph_t* graph, grt_addr_t param) {
  if (!graph || !graph->owner || param.patch_id == 0u) return 0ull;
  CtxLockGuard lk(graph->owner);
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_graph_launch");
    if (c.stream->is_capturing()) {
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

    auto staged = c.prepare_graph_submission(graph->fixed_refs, graph->patches, bag);
    try {
      c.stream->launch(graph->exec);
    } catch (...) {
      c.resolve_aborted_prepared_noexcept(staged, *c.stream, /*as_comm=*/false);
      throw;
    }
    if (graph->uses_oob_flag) {
      c.oob_armed.store(true, std::memory_order_release);
    }
    c.publish_prepared_noexcept(staged, *c.stream, /*as_comm=*/false);
    try {
      c.reap_completed(bag);
    } catch (...) {
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_stream_require_aligned(grt_context_t* ctx, grt_addr_t addr, size_t alignment) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_stream_require_aligned: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(ctx->impl);
    ctx->impl->require_open("grt_stream_require_aligned");
    ctx->impl->stream->require_aligned(gaudirt::capi_internal::to_addr_ref(addr), alignment);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_graph_set_addr_raw(grt_graph_t* graph, grt_addr_t param, uint64_t new_addr) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("grt_graph_set_addr_raw: null graph");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(graph->owner);
    graph->owner->require_open("grt_graph_set_addr_raw");
    graph->exec.set_addr(gaudirt::PatchSlot{param.graph_id, param.patch_id}, new_addr);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_graph_launch_raw");
    if (c.stream->is_capturing()) {
      throw std::runtime_error(
          "grt_graph_launch_raw: cannot launch GraphExec during active capture");
    }
    c.stream->launch(graph->exec);
    if (graph->uses_oob_flag) {
      c.oob_armed.store(true, std::memory_order_release);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_stream_gemm(grt_context_t* ctx, const grt_gemm_params_t* params) {
  clear_last_error();
  if (!ctx || !ctx->impl || !params) {
    set_last_error("grt_stream_gemm: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(ctx->impl);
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
    if (params->geometry > static_cast<uint32_t>(gaudirt::MmeGeometry::G_1w4h)) {
      throw std::invalid_argument("grt_stream_gemm: invalid MmeGeometry enum value");
    }
    p.geometry = static_cast<gaudirt::MmeGeometry>(params->geometry);
    p.fp8_bias_a = params->fp8_bias_a ? params->fp8_bias_a : 7u;
    p.fp8_bias_b = params->fp8_bias_b ? params->fp8_bias_b : 7u;
    p.fp8_bias_out = params->fp8_bias_out ? params->fp8_bias_out : 7u;
    st.gemm(p);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_stream_edma_copy");
    c.stream->edma_copy(gaudirt::capi::to_addr_ref(dst), gaudirt::capi::to_addr_ref(src), bytes);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_stream_edma_copy_2d(grt_context_t* ctx, const grt_edma_copy_2d_params_t* params) {
  clear_last_error();
  if (!ctx || !ctx->impl || !params) {
    set_last_error("grt_stream_edma_copy_2d: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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

int32_t grt_graph_sram_promotion_stats(const grt_graph_t* graph,
                                       grt_graph_sram_promotion_stats_t* out_stats) {
  clear_last_error();
  if (!graph || !out_stats) {
    set_last_error("grt_graph_sram_promotion_stats: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  out_stats->promoted_count = static_cast<uint64_t>(graph->exec.promoted_ephemeral_count());
  out_stats->hbm_bytes_saved = static_cast<uint64_t>(graph->exec.promoted_hbm_bytes_saved());
  out_stats->peak_sram_bytes = static_cast<uint64_t>(graph->exec.promoted_peak_sram_bytes());
  return GRT_OK;
}

int32_t grt_graph_fusion_stats(const grt_graph_t* graph,
                               grt_graph_fusion_stats_t* out_stats) {
  clear_last_error();
  if (!graph || !out_stats) {
    set_last_error("grt_graph_fusion_stats: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  out_stats->fused_tpc_clusters = static_cast<uint64_t>(graph->exec.fused_tpc_clusters());
  out_stats->fused_tpc_ops_eliminated =
      static_cast<uint64_t>(graph->exec.fused_tpc_ops_eliminated());
  return GRT_OK;
}

void grt_graph_destroy(grt_graph_t* graph) {
  if (!graph) return;
  auto owner = std::move(graph->owner);
  if (owner) {
    CtxLockGuard lk(owner);
    {
      std::lock_guard<std::mutex> hlk(owner->handles_mu);
      HandleList::unlink(graph->link);
      graph->exec = {};
    }
    // Defer destruction (and any fixed_refs / bound_ext release callbacks) until
    // the outermost ctx_mu unlock via intrusive HandleLink (O(1), zero-alloc, noexcept).
    lk.bag().graphs.push_back(graph->link, graph);
    return;
  }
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
    auto owner = ctx->impl;
    std::shared_ptr<gaudirt::Device> dev_sp;
    {
      CtxLockGuard lk(owner);
      owner->require_open("grt_comm_create");
      dev_sp = owner->dev;
    }
    if (!dev_sp) {
      throw std::runtime_error("grt_comm_create: device is closed");
    }
    auto c = gaudirt::Comm::create(*dev_sp, cfg);
    auto h = std::make_unique<grt_comm_t>();
    h->owner = owner;
    h->rank = rank;
    h->world_size = world_size;
    h->comm = std::shared_ptr<gaudirt::Comm>(std::move(c));
    {
      CtxLockGuard lk(owner);
      owner->require_open("grt_comm_create");
      std::lock_guard<std::mutex> hlk(owner->handles_mu);
      owner->live_comms.push_back(h->link, h.get());
    }
    *out_comm = h.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_comm_destroy(grt_comm_t* comm) {
  delete comm;
}

int32_t grt_comm_register_buffer(grt_comm_t* comm,
                                 uint64_t dev_addr,
                                 size_t bytes) {
  clear_last_error();
  if (!comm || !comm->owner || dev_addr == 0ull || bytes == 0u) {
    set_last_error("grt_comm_register_buffer: invalid argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto owner = comm->owner;
    std::shared_ptr<gaudirt::Comm> comm_sp;
    {
      CtxLockGuard lk(owner);
      owner->require_open("grt_comm_register_buffer");
      std::lock_guard<std::mutex> hlk(owner->handles_mu);
      comm_sp = comm->comm;
    }
    if (!comm_sp) {
      set_last_error("grt_comm_register_buffer: comm is closed");
      return GRT_ERR_RUNTIME;
    }
    // Execute OOB allgather strictly outside ctx_mu to prevent ctx_mu <-> GIL deadlock.
    comm_sp->register_buffer(dev_addr, bytes);
    {
      CtxLockGuard lk(owner);
      owner->require_open("grt_comm_register_buffer");
      if (auto sp = owner->find_containing_buffer(dev_addr)) {
        comm->registered_bufs[dev_addr] = std::move(sp);
      }
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_unregister_buffer(grt_comm_t* comm,
                                   uint64_t dev_addr) {
  clear_last_error();
  if (!comm || !comm->owner || dev_addr == 0ull) {
    set_last_error("grt_comm_unregister_buffer: invalid argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(comm->owner);
    auto& bag = lk.bag();
    comm->owner->require_open("grt_comm_unregister_buffer");
    if (!comm->comm) {
      throw std::runtime_error("grt_comm_unregister_buffer: comm is closed");
    }
    // Drain Compute & Comm work on this context before removing the remote VA mapping.
    comm->owner->sync(bag);
    comm->comm->unregister_buffer(dev_addr);
    comm->registered_bufs.erase(dev_addr);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_is_registered(const grt_comm_t* comm,
                               uint64_t dev_addr,
                               size_t bytes) {
  if (!comm || !comm->owner || dev_addr == 0ull || bytes == 0u) return 0;
  try {
    CtxLockGuard lk(comm->owner);
    if (!comm->comm) return 0;
    return comm->comm->is_registered(dev_addr, bytes) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

int32_t grt_comm_all_reduce_bf16_sum(grt_comm_t* comm,
                                     grt_context_t* ctx,
                                     grt_addr_t send_addr,
                                     grt_addr_t recv_addr,
                                     size_t count) {
  clear_last_error();
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_comm_all_reduce_bf16_sum");
    if (!comm->comm) throw std::runtime_error("grt_comm_all_reduce_bf16_sum: comm is closed");
    auto& comm_stream = comm->comm->stream();
    const grt_operand_span_t rd{send_addr, bytes};
    const grt_operand_span_t wr{recv_addr, bytes};
    if (c.stream->is_capturing()) {
      comm->comm->all_reduce(*c.stream, to_ref(send_addr), to_ref(recv_addr),
                             count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
      if (bytes > 0u) c.record_capture_operands(&rd, 1u, &wr, 1u, 0u);
      return GRT_OK;
    }
    GrtContextImpl::PreparedSubmission staged_comm, staged_cmp;
    if (bytes > 0u) {
      staged_comm = c.prepare_spans_submission(comm_stream, /*is_comm=*/true, &rd, 1u, &wr, 1u, bag);
      staged_cmp = c.prepare_spans_submission(*c.stream, /*is_comm=*/false, &rd, 1u, &wr, 1u, bag);
    }
    try {
      comm->comm->all_reduce(*c.stream, to_ref(send_addr), to_ref(recv_addr),
                             count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
    } catch (...) {
      c.resolve_aborted_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      c.resolve_aborted_prepared_noexcept(staged_cmp, *c.stream, /*as_comm=*/false);
      throw;
    }
    if (bytes > 0u) {
      const bool comm_adv =
          gaudirt::detail::stream_submit_epoch(comm_stream) != staged_comm.epoch_before;
      const bool cmp_adv =
          gaudirt::detail::stream_submit_epoch(*c.stream) != staged_cmp.epoch_before;
      if (comm_adv) c.publish_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      else c.discard_prepared_noexcept(staged_comm);
      if (cmp_adv) c.publish_prepared_noexcept(staged_cmp, *c.stream, /*as_comm=*/false);
      else c.discard_prepared_noexcept(staged_cmp);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(c);
    c.require_open("grt_event_record_compute");
    if (c.stream->is_capturing()) {
      *out_event = new grt_event_t{ctx->impl, c.stream->record(), {}, {}};
      return GRT_OK;
    }
    *out_event = new grt_event_t{ctx->impl, c.stream->record(), c.last_h2d_ev, c.last_d2h_ev};
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_event_record_comm(grt_comm_t* comm, grt_event_t** out_event) {
  clear_last_error();
  if (!comm || !comm->owner || !out_event) {
    set_last_error("grt_event_record_comm: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_event = nullptr;
  try {
    CtxLockGuard lk(comm->owner);
    comm->owner->require_open("grt_event_record_comm");
    if (!comm->comm) throw std::runtime_error("grt_event_record_comm: comm is closed");
    gaudirt::Event ev = comm->comm->stream().record();
    *out_event = new grt_event_t{comm->owner, std::move(ev), {}, {}};
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
        event->owner->cached_device_uid != 0ull &&
        c.cached_device_uid != 0ull &&
        event->owner->cached_device_uid != c.cached_device_uid) {
      if (event->ev.valid()) event->ev.sync();
      if (event->h2d_ev.valid()) event->h2d_ev.sync();
      if (event->d2h_ev.valid()) event->d2h_ev.sync();
      return GRT_OK;
    }
    CtxLockGuard lk(c);
    c.require_open("grt_stream_wait_event");
    c.stream->wait(event->ev);
    if (!c.stream->is_capturing()) {
      if (event->h2d_ev.valid()) c.stream->wait(event->h2d_ev);
      if (event->d2h_ev.valid()) c.stream->wait(event->d2h_ev);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_wait_event(grt_comm_t* comm, const grt_event_t* event) {
  clear_last_error();
  if (!comm || !comm->owner || !event) {
    set_last_error("grt_comm_wait_event: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    CtxLockGuard lk(comm->owner);
    comm->owner->require_open("grt_comm_wait_event");
    if (!comm->comm) throw std::runtime_error("grt_comm_wait_event: comm is closed");
    comm->comm->stream().wait(event->ev);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    if (event->owner) {
      CtxLockGuard lk(event->owner);
      auto& bag = lk.bag();
      if (!event->owner->closed.load(std::memory_order_acquire)) {
        try {
          event->owner->reap_all_nonblocking(bag);
        } catch (...) {
        }
      }
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    if (event->owner) {
      CtxLockGuard lk(event->owner);
      auto& bag = lk.bag();
      if (!event->owner->closed.load(std::memory_order_acquire)) {
        try {
          event->owner->reap_all_nonblocking(bag);
        } catch (...) {
        }
      }
    }
    return 1;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_comm_all_reduce_bf16_sum_on_comm_stream");
    if (!comm->comm) throw std::runtime_error("grt_comm_all_reduce_bf16_sum_on_comm_stream: comm is closed");
    auto& comm_stream = comm->comm->stream();
    const bool ctx_cap = c.stream->is_capturing();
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
    const grt_operand_span_t rd{send_addr, bytes};
    const grt_operand_span_t wr{recv_addr, bytes};
    c.run_prepared_op(
        comm_stream, /*is_comm_stream=*/true,
        bytes > 0u ? &rd : nullptr, bytes > 0u ? 1u : 0u,
        bytes > 0u ? &wr : nullptr, bytes > 0u ? 1u : 0u,
        0u, bag, [&]() {
          comm->comm->all_reduce(comm_stream, to_ref(send_addr), to_ref(recv_addr),
                                 count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
        });
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error(std::string(what) + ": null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    if (comm->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          std::string(what) + ": comm belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open(what);
    if (!comm->comm) {
      throw std::runtime_error(std::string(what) + ": comm is closed");
    }
    auto& target_stream = on_comm_stream ? comm->comm->stream() : *c.stream;
    const bool ctx_cap = c.stream->is_capturing();
    if (!ctx_cap && on_comm_stream) {
      if (c.last_h2d_ev.valid() && !c.last_h2d_ev.is_complete()) {
        target_stream.wait(c.last_h2d_ev);
      }
      if (c.last_d2h_ev.valid() && !c.last_d2h_ev.is_complete()) {
        target_stream.wait(c.last_d2h_ev);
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
    const bool has_bytes = (send_bytes > 0u || recv_bytes > 0u);
    const grt_operand_span_t rd{send_addr, send_bytes};
    const grt_operand_span_t wr{recv_addr, recv_bytes};
    const grt_operand_span_t* rdp = (send_bytes > 0u) ? &rd : nullptr;
    const grt_operand_span_t* wrp = (recv_bytes > 0u) ? &wr : nullptr;
    const size_t rdn = (send_bytes > 0u) ? 1u : 0u;
    const size_t wrn = (recv_bytes > 0u) ? 1u : 0u;
    if (ctx_cap) {
      fn(target_stream, to_ref(send_addr), to_ref(recv_addr));
      if (has_bytes) c.record_capture_operands(rdp, rdn, wrp, wrn, 0u);
      return GRT_OK;
    }
    auto& comm_stream = comm->comm->stream();
    GrtContextImpl::PreparedSubmission staged_comm, staged_cmp;
    if (has_bytes) {
      staged_comm = c.prepare_spans_submission(comm_stream, /*is_comm=*/true, rdp, rdn, wrp, wrn, bag);
      if (!on_comm_stream) {
        staged_cmp = c.prepare_spans_submission(*c.stream, /*is_comm=*/false, rdp, rdn, wrp, wrn, bag);
      }
    }
    try {
      fn(target_stream, to_ref(send_addr), to_ref(recv_addr));
    } catch (...) {
      c.resolve_aborted_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      c.resolve_aborted_prepared_noexcept(staged_cmp, *c.stream, /*as_comm=*/false);
      throw;
    }
    if (has_bytes) {
      if (gaudirt::detail::stream_submit_epoch(comm_stream) != staged_comm.epoch_before) {
        c.publish_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      } else {
        c.discard_prepared_noexcept(staged_comm);
      }
      if (!on_comm_stream) {
        if (gaudirt::detail::stream_submit_epoch(*c.stream) != staged_cmp.epoch_before) {
          c.publish_prepared_noexcept(staged_cmp, *c.stream, /*as_comm=*/false);
        } else {
          c.discard_prepared_noexcept(staged_cmp);
        }
      }
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  if (!comm || !comm->owner || !ctx || !ctx->impl || !out_join_event) {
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open(what);
    const bool ctx_cap = c.stream->is_capturing();
    auto to_ref = [](const grt_addr_t& a) {
      return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
    };
    const bool has_bytes = (send_bytes > 0u || recv_bytes > 0u);
    const grt_operand_span_t rd{send_addr, send_bytes};
    const grt_operand_span_t wr{recv_addr, recv_bytes};
    const grt_operand_span_t* rdp = (send_bytes > 0u) ? &rd : nullptr;
    const grt_operand_span_t* wrp = (recv_bytes > 0u) ? &wr : nullptr;
    const size_t rdn = (send_bytes > 0u) ? 1u : 0u;
    const size_t wrn = (recv_bytes > 0u) ? 1u : 0u;
    // Pre-allocate grt_event_t and retention BEFORE issuing fn() so post-submit is noexcept.
    auto ev_handle = std::make_unique<grt_event_t>();
    ev_handle->owner = ctx->impl;
    if (ctx_cap) {
      gaudirt::Event ev_join = fn(*c.stream, to_ref(send_addr), to_ref(recv_addr));
      if (has_bytes) c.record_capture_operands(rdp, rdn, wrp, wrn, 0u);
      if (ev_join.valid()) {
        ev_handle->ev = std::move(ev_join);
        *out_join_event = ev_handle.release();
      }
      return GRT_OK;
    }
    auto& comm_stream = comm->comm->stream();
    GrtContextImpl::PreparedSubmission staged_comm, staged_cmp;
    if (has_bytes) {
      staged_comm = c.prepare_spans_submission(comm_stream, /*is_comm=*/true, rdp, rdn, wrp, wrn, bag);
      staged_cmp = c.prepare_spans_submission(*c.stream, /*is_comm=*/false, rdp, rdn, wrp, wrn, bag);
    }
    gaudirt::Event ev_join;
    try {
      ev_join = fn(*c.stream, to_ref(send_addr), to_ref(recv_addr));
    } catch (...) {
      c.resolve_aborted_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      c.resolve_aborted_prepared_noexcept(staged_cmp, *c.stream, /*as_comm=*/false);
      throw;
    }
    if (has_bytes) {
      const bool comm_adv =
          gaudirt::detail::stream_submit_epoch(comm_stream) != staged_comm.epoch_before;
      const bool cmp_adv =
          gaudirt::detail::stream_submit_epoch(*c.stream) != staged_cmp.epoch_before;
      if (comm_adv || ev_join.valid()) {
        c.publish_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      } else {
        c.discard_prepared_noexcept(staged_comm);
      }
      if (cmp_adv) {
        c.publish_prepared_noexcept(staged_cmp, *c.stream, /*as_comm=*/false);
      } else {
        c.discard_prepared_noexcept(staged_cmp);
      }
    }
    if (ev_join.valid()) {
      ev_handle->ev = std::move(ev_join);
      *out_join_event = ev_handle.release();
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  if (!comm || !comm->owner) {
    set_last_error("grt_comm_reduce_scatter_bf16_sum: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t recv_bytes = checked_mul_comm_sz(recv_count, 2u, "grt_comm_reduce_scatter_bf16_sum");
    const size_t send_bytes = checked_mul_comm_sz(
        recv_bytes, comm->world_size, "grt_comm_reduce_scatter_bf16_sum");
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_reduce_scatter_bf16_sum",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->reduce_scatter(st, s, r, recv_count,
                                     gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_all_reduce_deterministic_fp32(grt_comm_t* comm,
                                               grt_context_t* ctx,
                                               grt_addr_t send_addr,
                                               grt_addr_t recv_addr,
                                               size_t count,
                                               uint32_t is_fp32) {
  if (!comm || !comm->owner) {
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_reduce_scatter_deterministic_fp32(grt_comm_t* comm,
                                                   grt_context_t* ctx,
                                                   grt_addr_t send_addr,
                                                   grt_addr_t recv_addr,
                                                   size_t recv_count,
                                                   uint32_t is_fp32) {
  if (!comm || !comm->owner) {
    set_last_error("grt_comm_reduce_scatter_deterministic_fp32: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const gaudirt::DType dt = is_fp32 ? gaudirt::DType::FP32 : gaudirt::DType::BF16;
    const size_t eb = is_fp32 ? 4u : 2u;
    const size_t recv_bytes =
        checked_mul_comm_sz(recv_count, eb, "grt_comm_reduce_scatter_deterministic_fp32");
    const size_t send_bytes = checked_mul_comm_sz(
        recv_bytes, comm->world_size, "grt_comm_reduce_scatter_deterministic_fp32");
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        /*on_comm_stream=*/false, "grt_comm_reduce_scatter_deterministic_fp32",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->reduce_scatter(st, s, r, recv_count, dt, gaudirt::ReduceOp::Sum,
                                     gaudirt::ReduceMode::DeterministicFp32);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_all_gather(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            grt_addr_t recv_addr,
                            size_t send_bytes,
                            uint32_t on_comm_stream) {
  if (!comm || !comm->owner) {
    set_last_error("grt_comm_all_gather: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t recv_bytes = checked_mul_comm_sz(
        send_bytes, comm->world_size, "grt_comm_all_gather");
    return run_comm_collective(
        comm, ctx, send_addr, send_bytes, recv_addr, recv_bytes,
        on_comm_stream != 0u, "grt_comm_all_gather",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->all_gather(st, s, r, send_bytes);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_all_to_all(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            grt_addr_t recv_addr,
                            size_t chunk_bytes) {
  if (!comm || !comm->owner) {
    set_last_error("grt_comm_all_to_all: null comm");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const size_t total_bytes = checked_mul_comm_sz(
        chunk_bytes, comm->world_size, "grt_comm_all_to_all");
    return run_comm_collective(
        comm, ctx, send_addr, total_bytes, recv_addr, total_bytes,
        /*on_comm_stream=*/false, "grt_comm_all_to_all",
        [&](gaudirt::Stream& st, gaudirt::AddrRef s, gaudirt::AddrRef r) {
          comm->comm->all_to_all(st, s, r, chunk_bytes);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_broadcast(grt_comm_t* comm,
                           grt_context_t* ctx,
                           grt_addr_t buf_addr,
                           size_t total_bytes,
                           uint32_t root,
                           uint32_t on_comm_stream) {
  if (!comm || !comm->owner) {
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_all_gather_v(grt_comm_t* comm,
                              grt_context_t* ctx,
                              grt_addr_t send_addr,
                              grt_addr_t recv_addr,
                              const size_t* byte_counts,
                              uint32_t on_comm_stream,
                              grt_patch_slot_t slice_slot) {
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_gather_v: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->world_size;
    const uint32_t rk = comm->rank;
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = byte_counts;
    if (use_slot) {
      CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_reduce_scatter_v_bf16_sum(grt_comm_t* comm,
                                           grt_context_t* ctx,
                                           grt_addr_t send_addr,
                                           grt_addr_t recv_addr,
                                           const size_t* recv_bytes_arr,
                                           uint32_t on_comm_stream,
                                           grt_patch_slot_t slice_slot) {
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error("grt_comm_reduce_scatter_v_bf16_sum: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->world_size;
    const uint32_t rk = comm->rank;
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = recv_bytes_arr;
    if (use_slot) {
      CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_to_all_v: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->world_size;
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_send = send_bytes_arr;
    const size_t* eff_recv = recv_bytes_arr;
    if (use_slot) {
      CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_all_reduce_bf16_sum_async(grt_comm_t* comm,
                                           grt_context_t* ctx,
                                           grt_addr_t send_addr,
                                           grt_addr_t recv_addr,
                                           size_t count,
                                           uint32_t reserved_flags,
                                           grt_event_t** out_join_event) {
  (void)reserved_flags;
  if (!comm || !comm->owner) {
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
              st, s, r, count, gaudirt::DType::BF16, gaudirt::ReduceOp::Sum);
        });
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_broadcast_async(grt_comm_t* comm,
                                 grt_context_t* ctx,
                                 grt_addr_t buf_addr,
                                 size_t total_bytes,
                                 uint32_t root,
                                 grt_event_t** out_join_event) {
  if (!comm || !comm->owner) {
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_all_gather_v_async(grt_comm_t* comm,
                                    grt_context_t* ctx,
                                    grt_addr_t send_addr,
                                    grt_addr_t recv_addr,
                                    const size_t* byte_counts,
                                    grt_patch_slot_t slice_slot,
                                    grt_event_t** out_join_event) {
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_gather_v_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->world_size;
    const uint32_t rk = comm->rank;
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = byte_counts;
    if (use_slot) {
      CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_reduce_scatter_v_bf16_sum_async(grt_comm_t* comm,
                                                 grt_context_t* ctx,
                                                 grt_addr_t send_addr,
                                                 grt_addr_t recv_addr,
                                                 const size_t* recv_bytes_arr,
                                                 grt_patch_slot_t slice_slot,
                                                 grt_event_t** out_join_event) {
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error("grt_comm_reduce_scatter_v_bf16_sum_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->world_size;
    const uint32_t rk = comm->rank;
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_bytes = recv_bytes_arr;
    if (use_slot) {
      CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  if (!comm || !comm->owner || !ctx || !ctx->impl) {
    set_last_error("grt_comm_all_to_all_v_async: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const uint32_t ws = comm->world_size;
    gaudirt::CommSliceArg slice_arg{};
    const bool use_slot = (slice_slot.patch_id != 0u);
    const size_t* eff_send = send_bytes_arr;
    const size_t* eff_recv = recv_bytes_arr;
    if (use_slot) {
      CtxLockGuard lk(ctx->impl);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_p2p_batch_async(grt_comm_t* comm,
                                 grt_context_t* ctx,
                                 const grt_p2p_op_t* ops,
                                 size_t count,
                                 grt_event_t** out_join_event) {
  clear_last_error();
  if (!comm || !comm->owner || !ctx || !ctx->impl || !out_join_event) {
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_comm_p2p_batch_async");
    if (!comm->comm) throw std::runtime_error("grt_comm_p2p_batch_async: comm is closed");
    const uint32_t my_rank = comm->rank;
    std::vector<gaudirt::P2pOp> cpp_ops;
    cpp_ops.reserve(count);
    std::vector<grt_operand_span_t> comm_reads;
    std::vector<grt_operand_span_t> comm_writes;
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
        const grt_operand_span_t sp{ops[i].addr, ops[i].bytes};
        if (ops[i].peer == my_rank) {
          (is_recv ? self_writes : self_reads).push_back(sp);
        } else {
          (is_recv ? comm_writes : comm_reads).push_back(sp);
        }
      }
    }
    auto& comm_stream = comm->comm->stream();
    GrtContextImpl::PreparedSubmission staged_self, staged_comm;
    if (!self_reads.empty() || !self_writes.empty()) {
      staged_self = c.prepare_spans_submission(
          *c.stream, /*is_comm=*/false,
          self_reads.empty() ? nullptr : self_reads.data(), self_reads.size(),
          self_writes.empty() ? nullptr : self_writes.data(), self_writes.size(), bag);
    }
    if (!comm_reads.empty() || !comm_writes.empty()) {
      staged_comm = c.prepare_spans_submission(
          comm_stream, /*is_comm=*/true,
          comm_reads.empty() ? nullptr : comm_reads.data(), comm_reads.size(),
          comm_writes.empty() ? nullptr : comm_writes.data(), comm_writes.size(), bag);
    }
    auto ev_handle = std::make_unique<grt_event_t>();
    ev_handle->owner = ctx->impl;
    gaudirt::Event ev_join;
    try {
      ev_join = comm->comm->p2p_batch_async(*c.stream, cpp_ops.data(), cpp_ops.size());
    } catch (...) {
      c.resolve_aborted_prepared_noexcept(staged_self, *c.stream, /*as_comm=*/false);
      c.resolve_aborted_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      throw;
    }
    if (staged_self.active) {
      c.publish_prepared_noexcept(staged_self, *c.stream, /*as_comm=*/false);
    }
    if (ev_join.valid()) {
      if (staged_comm.active) {
        c.publish_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      }
      ev_handle->ev = std::move(ev_join);
      *out_join_event = ev_handle.release();
    } else if (staged_comm.active) {
      c.discard_prepared_noexcept(staged_comm);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_comm_p2p_batch_submit(grt_comm_t* comm,
                                  grt_context_t* ctx,
                                  const grt_p2p_op_t* ops,
                                  size_t count,
                                  grt_p2p_work_t** out_work) {
  clear_last_error();
  if (!comm || !comm->owner || !ctx || !ctx->impl || !out_work) {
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
    CtxLockGuard lk(c);
    auto& bag = lk.bag();
    c.require_open("grt_comm_p2p_batch_submit");
    if (!comm->comm) throw std::runtime_error("grt_comm_p2p_batch_submit: comm is closed");
    const uint32_t my_rank = comm->rank;
    std::vector<gaudirt::P2pOp> cpp_ops;
    cpp_ops.reserve(count);
    std::vector<grt_operand_span_t> comm_reads;
    std::vector<grt_operand_span_t> comm_writes;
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
        const grt_operand_span_t sp{ops[i].addr, ops[i].bytes};
        if (ops[i].peer == my_rank) {
          (is_recv ? self_writes : self_reads).push_back(sp);
        } else {
          (is_recv ? comm_writes : comm_reads).push_back(sp);
        }
      }
    }
    auto& comm_stream = comm->comm->stream();
    GrtContextImpl::PreparedSubmission staged_self, staged_comm;
    if (!self_reads.empty() || !self_writes.empty()) {
      staged_self = c.prepare_spans_submission(
          *c.stream, /*is_comm=*/false,
          self_reads.empty() ? nullptr : self_reads.data(), self_reads.size(),
          self_writes.empty() ? nullptr : self_writes.data(), self_writes.size(), bag);
    }
    auto handle = std::make_unique<grt_p2p_work_t>();
    handle->owner = ctx->impl;
    if (!comm_reads.empty() || !comm_writes.empty()) {
      staged_comm = c.prepare_spans_submission(
          comm_stream, /*is_comm=*/true,
          comm_reads.empty() ? nullptr : comm_reads.data(), comm_reads.size(),
          comm_writes.empty() ? nullptr : comm_writes.data(), comm_writes.size(), bag);
      if (!staged_comm.node.empty()) {
        // Also retain on the returned P2pWork handle because the background rendezvous thread
        // may submit to comm_stream asynchronously after p2p_batch_submit returns.
        handle->keep_bufs = staged_comm.node.front().keep_buffers;
      }
    }
    gaudirt::P2pWork pw;
    try {
      pw = comm->comm->p2p_batch_submit(*c.stream, cpp_ops.data(), cpp_ops.size());
    } catch (...) {
      c.resolve_aborted_prepared_noexcept(staged_self, *c.stream, /*as_comm=*/false);
      c.resolve_aborted_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      throw;
    }
    if (staged_self.active) {
      c.publish_prepared_noexcept(staged_self, *c.stream, /*as_comm=*/false);
    }
    if (pw.valid()) {
      if (staged_comm.active) {
        c.publish_prepared_noexcept(staged_comm, comm_stream, /*as_comm=*/true);
      }
      handle->work = std::move(pw);
      *out_work = handle.release();
    } else if (staged_comm.active) {
      c.discard_prepared_noexcept(staged_comm);
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(ctx->impl);
    ctx->impl->require_open("grt_p2p_work_wait_compute");
    work->work.wait_on(*ctx->impl->stream);
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_p2p_work_destroy(grt_p2p_work_t* work) {
  delete work;
}

int32_t grt_profiler_set_enabled(grt_context_t* ctx, uint32_t enabled) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_profiler_set_enabled: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto& impl = *ctx->impl;
    CtxLockGuard lk(impl);
    impl.require_open("grt_profiler_set_enabled");
    if (enabled != 0u) {
      if (!impl.profiler) {
        impl.profiler = std::make_unique<gaudirt::StreamProfiler>(*impl.dev, *impl.stream);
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_profiler_is_enabled(const grt_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0;
  return ctx->impl->profiler_enabled.load(std::memory_order_relaxed) ? 1 : 0;
}

int32_t grt_profiler_reset(grt_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("grt_profiler_reset: null context");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    const auto sp = ctx->impl;
    auto& impl = *sp;
    // Drain compute + observer streams outside ctx_mu via Events so blocking waits never
    // stall cross-stream C-API submissions or buffer destructors.
    gaudirt::Event compute_ev;
    gaudirt::Event obs_ev;
    {
      CtxLockGuard lk(impl);
      impl.require_open("grt_profiler_reset");
      if (!impl.profiler) return GRT_OK;
      const bool healthy_dev = (impl.dev && !impl.dev->is_faulted());
      if (healthy_dev && impl.stream && !impl.stream->is_capturing()) {
        compute_ev = impl.stream->record();
      }
      if (healthy_dev) {
        obs_ev = gaudirt::detail::device_record_profiler_obs_event(*impl.dev);
      }
    }
    if (compute_ev.valid()) compute_ev.sync();
    if (obs_ev.valid()) obs_ev.sync();
    {
      CtxLockGuard lk(impl);
      impl.require_open("grt_profiler_reset");
      if (impl.profiler) {
        impl.profiler->reset();
      }
    }
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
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
    CtxLockGuard lk(impl);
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
    CtxLockGuard lk(impl);
    if (impl.profiler) {
      impl.profiler->scope_end(handle);
    }
  } catch (...) {
  }
}

int32_t grt_profiler_export_json(grt_context_t* ctx, char** out_json) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_json) {
    set_last_error("grt_profiler_export_json: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  try {
    const auto sp = ctx->impl;
    auto& impl = *sp;
    gaudirt::Event compute_ev;
    gaudirt::Event obs_ev;
    bool has_prof = false;
    {
      CtxLockGuard lk(impl);
      impl.require_open("grt_profiler_export_json");
      has_prof = (impl.profiler != nullptr);
      if (has_prof) {
        if (impl.stream && !impl.stream->is_capturing()) {
          compute_ev = impl.stream->record();
        }
        if (impl.dev) {
          obs_ev = gaudirt::detail::device_record_profiler_obs_event(*impl.dev);
        }
      }
    }
    std::string json;
    if (!has_prof) {
      json = gaudirt::StreamProfiler::empty_report_json();
    } else {
      if (compute_ev.valid()) compute_ev.sync();
      if (obs_ev.valid()) obs_ev.sync();
      CtxLockGuard lk(impl);
      impl.require_open("grt_profiler_export_json");
      if (impl.profiler) {
        json = impl.profiler->export_json();
      } else {
        json = gaudirt::StreamProfiler::empty_report_json();
      }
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
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_profiler_empty_report_json(char** out_json) {
  clear_last_error();
  if (!out_json) {
    set_last_error("grt_profiler_empty_report_json: null out_json");
    return GRT_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  try {
    const std::string json = gaudirt::StreamProfiler::empty_report_json();
    auto* buf = static_cast<char*>(std::malloc(json.size() + 1u));
    if (!buf) {
      set_last_error("grt_profiler_empty_report_json: out of memory");
      return GRT_ERR_RUNTIME;
    }
    std::memcpy(buf, json.data(), json.size() + 1u);
    *out_json = buf;
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  } catch (...) {
    set_last_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

void grt_profiler_free_string(char* str) {
  std::free(str);
}

}  // extern "C"
