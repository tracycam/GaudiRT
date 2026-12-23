// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/stream.hpp"
#include "gaudirt/profiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "internal.hpp"
#include "l0_internal_bridge.hpp"
#include "static_pred_plan.hpp"

namespace gaudirt {

namespace {

size_t align_up(size_t v, size_t align) {
  return detail::checked_align_up_sz(v, align);
}

[[noreturn]] void throw_rc(const char* what, int rc) {
  throw std::runtime_error(std::string(what) + " failed (rc=" +
                           std::to_string(rc) + ")");
}

void resolve_stream_slot_and_names(StreamKind kind, uint32_t index,
                                   bool allow_internal, int& slot_out,
                                   std::string& stream_name,
                                   std::string& cg_name) {
  switch (kind) {
    case StreamKind::Compute:
      if (index > 1u) {
        throw std::invalid_argument("Gaudi2 compute stream index must be 0 or 1");
      }
      slot_out = static_cast<int>(index);  // 0, 1
      stream_name = "compute" + std::to_string(index);
      cg_name = "compute_completion_queue" + std::to_string(index);
      return;
    case StreamKind::DmaH2D:
      if (index == 0u) {
        slot_out = 2;
      } else if (index == 1u && allow_internal) {
        slot_out = 3;
      } else if (index == 2u && allow_internal) {
        slot_out = 14;
      } else {
        throw std::invalid_argument(
            "Public Gaudi2 DmaH2D stream only supports index 0 "
            "(indices 1..2 are reserved for internal Device DMA / profiler observer)");
      }
      stream_name = "pdma_tx" + std::to_string(index);
      cg_name = "pdma_tx_completion_queue" + std::to_string(index);
      return;
    case StreamKind::DmaD2H:
      if (index == 0u) {
        slot_out = 4;
      } else if (index == 1u && allow_internal) {
        slot_out = 5;
      } else {
        throw std::invalid_argument(
            "Public Gaudi2 DmaD2H stream only supports index 0 "
            "(index 1 is reserved for Device internal synchronous DMA)");
      }
      stream_name = "pdma_rx" + std::to_string(index);
      cg_name = "pdma_rx_completion_queue" + std::to_string(index);
      return;
    case StreamKind::Comm:
      if (index < kMaxCommStreamsPerDevice && allow_internal) {
        slot_out = 6 + static_cast<int>(index);  // 6..13
        stream_name = "scaleout_send" + std::to_string(4u + index);
        cg_name.clear();
        return;
      }
      throw std::invalid_argument(
          "StreamKind::Comm is owned by Comm; obtain via Comm::stream()");
  }
  throw std::invalid_argument("Unknown StreamKind");
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

inline uint64_t resolve_patched_addr(const AddrRef& ref,
                                     const std::vector<uint64_t>& patch_bases) {
  if (!ref.is_patched()) return ref.addr;
  return detail::apply_signed_offset(patch_bases[ref.patch_id], ref.patch_offset);
}

static_assert(std::is_nothrow_move_assignable_v<std::vector<InflightTicket>>,
              "Moving in-flight tickets into StreamRetireNode must be noexcept");
static_assert(std::is_nothrow_move_assignable_v<Buffer>,
              "Moving Buffer must be noexcept");

struct StreamRetireNode final : RetireNode {
  std::vector<InflightTicket> tickets;
  static void reclaim_fn(RetireNode* base, bool /*hw_stopped*/) noexcept {
    // Device life_state is already Closed or ClosedUnconfirmed, so nested Buffer and
    // HostBuffer destructors inside GraphExec/TpcKernel skip scal_free_buffer/unmap
    // (and skip std::free when ClosedUnconfirmed).
    delete static_cast<StreamRetireNode*>(base);
  }
  StreamRetireNode() noexcept { reclaim = &reclaim_fn; }
};

}  // namespace

struct Stream::Impl {
  // Declared first so the external Stream lease is released last, after all internal
  // buffers, tickets, and hardware queue slots finish tearing down.
  detail::DeviceLease external_lease;
  const Device& dev;
  std::shared_ptr<detail::DeviceLifetimeState> lifetime;
  StreamKind kind = StreamKind::Compute;
  uint32_t index = 0;
  int owned_slot = -1;
  uint64_t owned_slot_token = 0;
  bool compute_stream_counted = false;
  std::string queue_name;
  std::shared_ptr<detail::EventCompletionState> completion =
      std::make_shared<detail::EventCompletionState>();
  // Published with release semantics after scal_stream_submit() so cross-thread Event
  // observers never query SCAL for an unsubmitted target.
  std::atomic<uint64_t> submitted_expected_atomic{0u};

  scal_stream_handle_t stream = nullptr;
  scal_comp_group_handle_t cg = nullptr;
  scal_stream_info_t stream_info{};
  scal_completion_group_infoV3_t cg_info{};

  // Non-owning view into Device::Impl::physical_queues[owned_slot].ccb_buf.
  uint8_t* ccb_host = nullptr;
  uint32_t ccb_size = 128u * 1024u;
  uint32_t pi = 0;
  uint32_t submitted_pi = 0;
  uint32_t ccb_tail_pi = 0;  // Oldest unretired CCB PI (covers both ticketed & unticketed ops)
  uint32_t cmd_align = 256;
  uint32_t sub_align = 2;
  uint64_t expected_target = 0;
  uint64_t submitted_expected_target = 0;
  uint64_t submit_epoch = 0;  // Incremented strictly after scal_stream_submit() succeeds.
  uint64_t external_wait_gen = 0;  // Incremented on emit_wait_long_so (not prepared DMA waits).
  uint64_t completed_target = 0;
  uint64_t cached_wa_sob_addr = 0;
  bool stream_faulted = false;
  bool in_scq_lock = false;
  uint64_t dccm_msg_q_addr = 0;
  uint8_t nop_opcode = SCHED_COMPUTE_ARC_CMD_NOP;
  uint32_t hw_wait_fence_id = 32;
  detail::SobRef comm_long_so{};
  volatile uint32_t* sm3_objs = nullptr;

  // Bounded flat-leaf cross-stream wait frontier (at most one latest target per
  // distinct physical producer queue on this Device, <= kNumPhysicalQueueSlots = 15).
  // Each entry tracks its own `covered_target` once subsequent work on this Stream
  // orders after it, and is pruned automatically when `completed_target >= covered_target`.
  detail::PendingWaitFrontier<Event, detail::kNumPhysicalQueueSlots> pending_waits;

  void merge_pending_wait_flattened(const Event& ev) {
    if (!ev.valid()) return;
    if (ev.target_ != 0u && ev.long_so_sm_base_ != 0u) {
      Event leaf = ev;
      leaf.extra_deps_.reset();
      pending_waits.merge_leaf(ev.device_uid_, ev.long_so_sm_idx_,
                               ev.long_so_idx_, ev.target_, std::move(leaf));
    }
    if (ev.extra_deps_) {
      for (const auto& dep : *ev.extra_deps_) {
        merge_pending_wait_flattened(dep);
      }
    }
  }

  detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> collect_frontier() const {
    detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> out;
    out.merge(current_long_so());
    pending_waits.collect_uncovered_long_sos(out, [](const Event& e) {
      return StreamInternalAccess::event_long_so(e);
    });
    return out;
  }

  // Lazy zero-PDMA 16 MiB host_shared ring buffer for MME/TPC eager & hot-patched ops.
  Buffer ring_buf;
  size_t ring_head = 0;

  // Lazy 4 MiB hbm_shared ring + matching pre-pinned staging buffer for EDMA eager &
  // hot-patched EDMA graphs (Gaudi2 hardware blocks EDMA QMANs from accessing PCIe).
  Buffer hbm_ring_buf;
  HostBuffer hbm_stage_buf;
  size_t hbm_ring_head = 0;

  // Contiguous ticket list (pre-reserved to 512; moving into StreamRetireNode is noexcept & 0-alloc).
  std::vector<InflightTicket> inflight_tickets;

  // Optional attached hardware timestamp profiler (null when profiling is disabled).
  StreamProfiler* profiler = nullptr;
  // Cycle-free, lock-protected fork attribution state for cross-thread Stream::wait()
  // (zero-lock fast path via `prof_fork_active` when profiling is disabled).
  std::atomic<bool> prof_fork_active{false};
  mutable std::mutex prof_fork_mu;
  std::shared_ptr<detail::ProfilerForkState> prof_fork_state;
  std::shared_ptr<detail::ProfilerForkState> get_prof_fork_state() const noexcept {
    if (!prof_fork_active.load(std::memory_order_acquire)) return nullptr;
    std::lock_guard<std::mutex> lk(prof_fork_mu);
    return prof_fork_state;
  }
  // Lightweight eager Fork-Join profiler attribution state on Comm streams (0 when unused).
  std::atomic<uint64_t> eager_prof_fork_seq{0};
  std::atomic<uint64_t> eager_prof_fork_token{0};
  std::atomic<uint64_t> eager_prof_comm_bytes{0};

  // Pre-allocated intrusive retirement node (allocated once per Stream) so retiring
  // in-flight tickets on drain/submit failure is strictly noexcept and zero-alloc.
  std::unique_ptr<StreamRetireNode> retire_node_ = std::make_unique<StreamRetireNode>();

  // Active capture Graph when inside begin_capture() .. end_capture().
  std::unique_ptr<Graph> capture_graph;
  std::atomic<uint64_t> capture_op_count{0ull};
  // Scoped Eager micro-batching state (active iff eager_batch_depth > 0 && !capture_graph).
  uint32_t eager_batch_depth = 0;
  bool eager_batch_aborted = false;
  std::unique_ptr<Graph> eager_batch_graph;
  // Weak handles to Comm::stream()s currently attached to this Compute stream's
  // active Fork-Join capture (detached unconditionally on end/abort/~Impl).
  std::vector<std::weak_ptr<Stream::Impl>> attached_comm_streams;

  // Fork-Join capture-attachment state on StreamKind::Comm (active iff
  // attached_capture_graph_id != 0). Guarded by `capture_attach_mu` (leaf relative to
  // `comm_mu`) with an atomic `attached_capture_graph_id` fast-path for `Stream::record()`.
  mutable std::mutex capture_attach_mu;
  std::weak_ptr<Stream::Impl> attached_capture_origin;
  std::atomic<uint64_t> attached_capture_graph_id{0};
  std::vector<int32_t> attached_pending_waits;
  int32_t attached_last_comm_step = -1;

  void clear_capture_attachment_locked() noexcept {
    attached_capture_origin.reset();
    attached_capture_graph_id.store(0u, std::memory_order_release);
    attached_pending_waits.clear();
    attached_last_comm_step = -1;
  }

  void clear_capture_attachment() noexcept {
    std::lock_guard<std::mutex> lk(capture_attach_mu);
    clear_capture_attachment_locked();
  }

  void detach_all_attached_comms() noexcept {
    for (const auto& wp : attached_comm_streams) {
      if (auto cs = wp.lock()) {
        cs->clear_capture_attachment();
      }
    }
    attached_comm_streams.clear();
  }

  Impl(const Device& d, StreamKind k, uint32_t idx)
      : dev(d), lifetime(d.impl().lifetime), kind(k), index(idx) {
    inflight_tickets.reserve(512);
  }

  void require_healthy(const char* what) const {
    if (stream_faulted) {
      throw std::runtime_error(
          std::string(what) + ": Stream '" + queue_name +
          "' is permanently faulted after a prior submission or drain failure");
    }
    if (lifetime && !lifetime->is_healthy()) {
      throw std::runtime_error(
          std::string(what) + ": Device is " +
          (lifetime->is_faulted() ? "permanently faulted (fail-stop)" : "closed"));
    }
  }

  void invalidate_mon_caches() noexcept {
    if (owned_slot < 0) return;
    auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
    pq.hw_long_mon_init = false;
    pq.hw_long_mon_last_cfg = 0u;
    pq.hw_long_mon_last_fence = UINT32_MAX;
    pq.hw_gp_mon_last_sm = UINT32_MAX;
    pq.hw_gp_mon_last_idx = UINT32_MAX;
    pq.hw_gp_mon_last_cfg = 0u;
    pq.hw_gp_mon_last_fence = UINT32_MAX;
  }

  // Per-physical-queue irreversible commit-point guard (F7 / P0-1).
  // Rewinds unsubmitted CCB commands and expected_target ONLY when hardware has not
  // yet observed a doorbell or CG counter raise. Once submitted or faulted, state is
  // never rewound even if a sibling-queue flush or profiler callback throws.
  struct CcbTxGuard {
    detail::QueueTxGuard inner;
    static void on_rollback(void* p) noexcept {
      static_cast<Impl*>(p)->invalidate_mon_caches();
    }
    static void on_commit(void* p, bool target_advanced) noexcept {
      if (!target_advanced) return;
      auto* self = static_cast<Impl*>(p);
      self->pending_waits.cover_uncovered(self->expected_target);
    }
    explicit CcbTxGuard(Impl& impl) noexcept
        : inner(impl.pi, impl.expected_target, impl.submitted_expected_target,
                impl.submit_epoch, impl.stream_faulted,
                &on_rollback, &impl, &on_commit, &impl) {}
    void commit() noexcept { inner.commit(); }
  };

  // Pre-allocates and pushes a placeholder InflightTicket BEFORE CcbTxGuard so the
  // current submission's GraphExec/kernel/ring slice is already inside inflight_tickets
  // if scal_stream_submit() faults into quarantine_after_drain_failure(), and stays
  // retained (with ring heads advanced) if a post-doorbell step throws.
  struct PendingTicketGuard {
    Impl& s;
    uint64_t saved_submit_epoch;
    uint64_t saved_submitted_expected;
    size_t host_hi = 0;
    size_t hbm_hi = 0;
    bool advance_host = false;
    bool advance_hbm = false;
    bool active = true;

    PendingTicketGuard(Impl& impl, InflightTicket initial)
        : s(impl),
          saved_submit_epoch(impl.submit_epoch),
          saved_submitted_expected(impl.submitted_expected_target),
          host_hi(initial.host_hi),
          hbm_hi(initial.hbm_hi),
          advance_host(initial.host_hi > initial.host_lo),
          advance_hbm(initial.hbm_hi > initial.hbm_lo) {
      s.inflight_tickets.push_back(std::move(initial));
    }
    PendingTicketGuard(const PendingTicketGuard&) = delete;
    PendingTicketGuard& operator=(const PendingTicketGuard&) = delete;

    void finalize_fields(uint64_t target, uint32_t ccb_pi_end) noexcept {
      if (active && !s.inflight_tickets.empty()) {
        auto& t = s.inflight_tickets.back();
        t.target = target;
        t.ccb_pi_end = ccb_pi_end;
      }
    }

    void commit(uint64_t target, uint32_t ccb_pi_end) noexcept {
      if (!active) return;
      finalize_fields(target, ccb_pi_end);
      if (advance_host) s.ring_head = host_hi;
      if (advance_hbm) s.hbm_ring_head = hbm_hi;
      active = false;
    }

    ~PendingTicketGuard() noexcept {
      if (!active) return;
      const bool hw_visible =
          s.stream_faulted ||
          s.submit_epoch != saved_submit_epoch ||
          s.submitted_expected_target > saved_submitted_expected;
      if (hw_visible) {
        if (!s.inflight_tickets.empty()) {
          s.inflight_tickets.back().ccb_pi_end = s.pi;
        }
        if (advance_host) s.ring_head = host_hi;
        if (advance_hbm) s.hbm_ring_head = hbm_hi;
      } else if (!s.inflight_tickets.empty()) {
        s.inflight_tickets.pop_back();
      }
    }
  };

  // Acquires `dev.impl().static_cq.mu` while recording `in_scq_lock` so a submit-failure
  // quarantine inside the critical section faults the arbiter without self-deadlocking.
  struct ScqLockGuard {
    Impl& s;
    std::lock_guard<std::mutex> lk;
    explicit ScqLockGuard(Impl& impl) : s(impl), lk(impl.dev.impl().static_cq.mu) {
      s.in_scq_lock = true;
    }
    ~ScqLockGuard() noexcept { s.in_scq_lock = false; }
    ScqLockGuard(const ScqLockGuard&) = delete;
    ScqLockGuard& operator=(const ScqLockGuard&) = delete;
  };

  void quarantine_after_drain_failure() noexcept {
    if (stream_faulted) return;
    stream_faulted = true;
    if (lifetime) {
      lifetime->mark_faulted();
    }
    if (completion) {
      completion->mark_failed();
    }
    if (owned_slot >= 0) {
      invalidate_mon_caches();
      if (kind == StreamKind::Compute) {
        if (in_scq_lock) {
          dev.impl().static_cq.arbiter.mark_faulted();
        } else {
          dev.impl().static_cq_mark_faulted_if_owner(owned_slot);
        }
      }
      dev.impl().fault_stream_slot(owned_slot);
      owned_slot = -1;
      owned_slot_token = 0;
    }
    pending_waits.clear();
    auto& di = dev.impl();
    if (ring_buf) di.retire_buffer_unchecked(ring_buf);
    if (hbm_ring_buf) di.retire_buffer_unchecked(hbm_ring_buf);
    if (hbm_stage_buf) di.retire_host_buffer_unchecked(hbm_stage_buf);
    if (retire_node_ && lifetime) {
      retire_node_->tickets = std::move(inflight_tickets);
      lifetime->retire_list.push(retire_node_.release());
    }
  }

  ~Impl() noexcept {
    detach_all_attached_comms();
    clear_capture_attachment();
    capture_graph.reset();
    eager_batch_graph.reset();
    eager_batch_depth = 0u;
    eager_batch_aborted = false;
    if (completion) {
      completion->begin_drain();
    }
    const bool dev_alive = !lifetime || lifetime->is_alive_for_teardown();
    if (!dev_alive) {
      if (completion) {
        completion->mark_failed();
      }
      std::fprintf(stderr,
                   "[GaudiRT FATAL] ~Stream(queue='%s', uid=%llu) outlived owning Device; "
                   "skipping drain and slot release to prevent use-after-free\n",
                   queue_name.c_str(),
                   static_cast<unsigned long long>(lifetime->device_uid));
      owned_slot = -1;
      pending_waits.clear();
      return;
    }
    if (stream_faulted || (lifetime && lifetime->is_faulted())) {
      quarantine_after_drain_failure();
      if (compute_stream_counted) {
        std::lock_guard<std::mutex> scq_lk(dev.impl().static_cq.mu);
        dev.impl().static_cq.active_compute_streams.fetch_sub(1u, std::memory_order_acq_rel);
        compute_stream_counted = false;
      }
      return;
    }
    // Discard any unticketed, unsubmitted CCB tail before releasing the physical slot so
    // the next Stream reusing this queue never submits orphaned commands or stale caches.
    if (expected_target == completed_target && pi != submitted_pi) {
      pi = submitted_pi;
      invalidate_mon_caches();
    }
    // Only release in-flight device buffers and the physical SCAL queue slot
    // after a verified clean drain. If draining fails (timeout or driver error),
    // move all still-in-flight tickets into the pre-allocated StreamRetireNode
    // (zero heap allocations, strictly noexcept) and fault the queue slot.
    const bool has_pending =
        ((cg != nullptr || kind == StreamKind::Comm) &&
         (expected_target > completed_target || !pending_waits.empty()));
    detail::finalize_stream_drain(
        has_pending, queue_name.c_str(),
        [&]() {
          if (expected_target > completed_target) {
            wait_target(expected_target);
          }
          for (const auto& entry : pending_waits.entries()) {
            entry.ev.sync();
          }
          pending_waits.clear();
        },
        [&]() noexcept {
          pending_waits.clear();
          inflight_tickets.clear();
          ring_buf.reset();
          hbm_ring_buf.reset();
          hbm_stage_buf.reset();
          if (owned_slot >= 0) {
            auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
            if (pq.initialized) {
              pq.pi = pi;
              pq.submitted_pi = submitted_pi;
              pq.expected_target = expected_target;
              pq.submitted_expected_target = submitted_expected_target;
              pq.completed_target = completed_target;
            }
            if (kind == StreamKind::Compute) {
              dev.impl().static_cq_note_completed(owned_slot, completed_target);
            }
            (void)dev.impl().release_stream_slot(owned_slot, owned_slot_token);
            owned_slot = -1;
            owned_slot_token = 0;
          }
          if (completion) {
            completion->mark_completed_and_close(expected_target);
          }
        },
        [&]() noexcept {
          quarantine_after_drain_failure();
        });
    if (compute_stream_counted) {
      std::lock_guard<std::mutex> scq_lk(dev.impl().static_cq.mu);
      dev.impl().static_cq.active_compute_streams.fetch_sub(1u, std::memory_order_acq_rel);
      compute_stream_counted = false;
    }
  }

  void write_nop_padding(size_t pad_bytes) {
    if (pad_bytes == 0) return;
    if (pad_bytes % 4 != 0) {
      throw std::runtime_error("CCB NOP padding must be 4-byte aligned");
    }
    const uint32_t off = pi & (ccb_size - 1);
    sched_arc_cmd_nop_t nop{};
    nop.opcode = nop_opcode;
    nop.padding_count = static_cast<uint32_t>((pad_bytes / 4) - 1);
    std::memcpy(ccb_host + off, &nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
      std::memset(ccb_host + off + sizeof(nop), 0, pad_bytes - sizeof(nop));
    }
    pi += static_cast<uint32_t>(pad_bytes);
  }

  void push_cmd(const void* cmd, size_t bytes) {
    if (bytes == 0 || bytes % 4 != 0 || bytes > cmd_align) {
      throw std::invalid_argument("Invalid CCB command size");
    }
    const uint32_t in_chunk = pi & (cmd_align - 1);
    if (in_chunk != 0 && in_chunk + bytes > cmd_align) {
      write_nop_padding(cmd_align - in_chunk);
    }
    const uint32_t off = pi & (ccb_size - 1);
    std::memcpy(ccb_host + off, cmd, bytes);
    pi += static_cast<uint32_t>(bytes);
  }

  void push_lbw_write(uint64_t mmio_addr, uint32_t data) {
    sched_arc_cmd_lbw_write_t cmd{};
    std::memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;  // == 1 on Compute, PDMA, and Scaleout ARCs
    cmd.dst_addr = detail::to_lbu_addr(mmio_addr);
    cmd.src_data = data;
    push_cmd(&cmd, sizeof(cmd));
  }

  void push_fence_wait(uint32_t fence_id, uint32_t target) {
    if (target == 0u || target > 63u) {
      throw std::invalid_argument("Gaudi2 scheduler FENCE_WAIT target out of [1..63]");
    }
    const uint32_t raw = detail::encode_fence_wait_cmd(fence_id, target);
    push_cmd(&raw, sizeof(raw));
  }

  detail::MonRef ensure_long_mon() {
    auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
    if (!pq.hw_long_mon.valid()) {
      pq.hw_long_mon = dev.impl().sync_pool().alloc_mon(detail::SyncDomain::LongDcore3, 4u);
    }
    return pq.hw_long_mon;
  }

  detail::MonRef ensure_gp_mon_d0() {
    auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
    if (!pq.hw_gp_mon_d0.valid()) {
      pq.hw_gp_mon_d0 = dev.impl().sync_pool().alloc_mon(detail::SyncDomain::ComputeDcore0, 1u);
    }
    return pq.hw_gp_mon_d0;
  }

  void emit_wait_long_so_prepared_noexcept(const detail::LongSoRef& ref,
                                           uint32_t fence_id,
                                           const detail::MonRef& lmon,
                                           uint64_t wa_addr) noexcept {
    if (!ref.valid()) return;
    auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
    const uint64_t sm = ref.sm_base;
    const uint32_t m = lmon.mon_idx;
    const uint32_t so = ref.so_idx;
    const uint64_t tgt = ref.target;
    const uint32_t cfg = detail::encode_mon_config(so, /*wr_num_m1=*/1u, /*is_long=*/true);

    // Persistent SM Long Monitor register cache: MON_PAY_ADDRH/L/DATA and MON_CONFIG
    // survive monitor firing; only MON_ARM[m+3..m+0] disarm upon trigger. Skipping
    // invariant payload/config writes cuts per-sync LBW traffic from 11 -> 4-5 writes
    // while strictly preserving SW-67146 (wr_num_m1=1, m+1 dummy write) & arm ordering.
    if (!pq.hw_long_mon_init) {
      // 1. Long Monitor config on m+0: long_sob=1, wr_num_m1=1 (2 payloads for SW-67146 WA).
      push_lbw_write(detail::sm_mon_cfg(sm, m + 0u), cfg);
      // 2. Payload 0 (m+0): MON_EXP_FENCE_UPDATE -> consumer scheduler DCCM message queue.
      push_lbw_write(detail::sm_mon_addrh(sm, m + 0u),
                     static_cast<uint32_t>(dccm_msg_q_addr >> 32));
      push_lbw_write(detail::sm_mon_addrl(sm, m + 0u),
                     static_cast<uint32_t>(dccm_msg_q_addr & 0xFFFFFFFFULL));
      push_lbw_write(detail::sm_mon_data(sm, m + 0u),
                     detail::encode_fence_update_payload(fence_id));
      // 3. Payload 1 (m+1): Gaudi2 SW-67146 dummy write (0) to DCORE0 SOB 8184.
      push_lbw_write(detail::sm_mon_addrh(sm, m + 1u),
                     static_cast<uint32_t>(wa_addr >> 32));
      push_lbw_write(detail::sm_mon_addrl(sm, m + 1u),
                     static_cast<uint32_t>(wa_addr & 0xFFFFFFFFULL));
      push_lbw_write(detail::sm_mon_data(sm, m + 1u), 0u);
      pq.hw_long_mon_init = true;
      pq.hw_long_mon_last_cfg = cfg;
      pq.hw_long_mon_last_fence = fence_id;
    } else {
      if (cfg != pq.hw_long_mon_last_cfg) {
        push_lbw_write(detail::sm_mon_cfg(sm, m + 0u), cfg);
        pq.hw_long_mon_last_cfg = cfg;
      }
      if (fence_id != pq.hw_long_mon_last_fence) {
        push_lbw_write(detail::sm_mon_data(sm, m + 0u),
                       detail::encode_fence_update_payload(fence_id));
        pq.hw_long_mon_last_fence = fence_id;
      }
    }
    // 4. Arm upper 3 chained monitors (m+3, m+2, m+1) BEFORE base m+0.
    for (uint32_t k = 3u; k >= 1u; --k) {
      const uint16_t hi15 = static_cast<uint16_t>((tgt >> (15u * k)) & 0x7FFFu);
      push_lbw_write(detail::sm_mon_arm(sm, m + k), detail::encode_mon_arm_long_hi(hi15));
    }
    // 5. Arm base m+0 LAST to activate 60-bit comparison in SM hardware.
    push_lbw_write(detail::sm_mon_arm(sm, m + 0u),
                   detail::encode_mon_arm_ge(so, static_cast<uint16_t>(tgt & 0x7FFFu)));
    // 6. Suspend consumer scheduler stream on fence_id until monitor fires.
    push_fence_wait(fence_id, 1u);
  }

  void emit_wait_long_so(const detail::LongSoRef& ref, uint32_t fence_id, bool do_submit) {
    if (!ref.valid()) return;
    if (ref.sm_idx != 3u || (ref.so_idx % 4u) != 0u) {
      throw std::invalid_argument(
          "emit_wait_long_so: producer Long SO must be 4/8-aligned in SM dcore 3");
    }
    if (dccm_msg_q_addr == 0) {
      throw std::runtime_error(
          "emit_wait_long_so: missing scheduler DCCM message queue address for " + queue_name);
    }
    if (cmd_align < sizeof(sched_arc_cmd_lbw_write_t)) {
      throw std::logic_error("emit_wait_long_so: cmd_align smaller than LBW write packet");
    }
    const detail::MonRef lmon = ensure_long_mon();
    const uint64_t wa_addr = dev.impl().sync_pool().wa_sob_addr();
    emit_wait_long_so_prepared_noexcept(ref, fence_id, lmon, wa_addr);
    ++external_wait_gen;
    if (do_submit) {
      submit();
    }
  }

  void emit_wait_gp_sob(const detail::SobRef& sob, const detail::MonRef& mon,
                        uint16_t target, uint32_t fence_id,
                        bool auto_dec, bool do_submit) {
    if (!sob.valid() || !mon.valid() || sob.sm_idx != mon.sm_idx) {
      throw std::invalid_argument("emit_wait_gp_sob: invalid or mismatched SOB/Monitor");
    }
    if (target > 0x7FFFu) {
      throw std::invalid_argument("emit_wait_gp_sob: target exceeds 15-bit GP SOB range");
    }
    if (dccm_msg_q_addr == 0) {
      throw std::runtime_error(
          "emit_wait_gp_sob: missing scheduler DCCM message queue address for " + queue_name);
    }
    auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
    const uint64_t sm = mon.sm_base;
    const uint32_t m = mon.mon_idx;
    const uint32_t cfg = detail::encode_mon_config(sob.so_idx, /*wr_num_m1=*/0u, /*is_long=*/false);
    const bool same_mon = (pq.hw_gp_mon_last_sm == mon.sm_idx && pq.hw_gp_mon_last_idx == m);
    if (!same_mon) {
      push_lbw_write(detail::sm_mon_cfg(sm, m), cfg);
      push_lbw_write(detail::sm_mon_addrh(sm, m),
                     static_cast<uint32_t>(dccm_msg_q_addr >> 32));
      push_lbw_write(detail::sm_mon_addrl(sm, m),
                     static_cast<uint32_t>(dccm_msg_q_addr & 0xFFFFFFFFULL));
      push_lbw_write(detail::sm_mon_data(sm, m),
                     detail::encode_fence_update_payload(fence_id));
      pq.hw_gp_mon_last_sm = mon.sm_idx;
      pq.hw_gp_mon_last_idx = m;
      pq.hw_gp_mon_last_cfg = cfg;
      pq.hw_gp_mon_last_fence = fence_id;
    } else {
      if (cfg != pq.hw_gp_mon_last_cfg) {
        push_lbw_write(detail::sm_mon_cfg(sm, m), cfg);
        pq.hw_gp_mon_last_cfg = cfg;
      }
      if (fence_id != pq.hw_gp_mon_last_fence) {
        push_lbw_write(detail::sm_mon_data(sm, m),
                       detail::encode_fence_update_payload(fence_id));
        pq.hw_gp_mon_last_fence = fence_id;
      }
    }
    push_lbw_write(detail::sm_mon_arm(sm, m),
                   detail::encode_mon_arm_ge(sob.so_idx, target));
    push_fence_wait(fence_id, 1u);
    if (auto_dec && target > 0u) {
      const auto neg = static_cast<int16_t>(-static_cast<int32_t>(target));
      push_lbw_write(sob.mmio_addr(), detail::encode_sob_add(neg, /*is_long=*/false));
    }
    if (do_submit) {
      submit();
    }
  }

  detail::LongSoRef current_long_so() const {
    if (kind == StreamKind::Comm) {
      return detail::LongSoRef{comm_long_so.sm_base, comm_long_so.sm_idx,
                               comm_long_so.so_idx, expected_target};
    }
    const uint64_t sm_base = (cg_info.long_so_sm_base_addr != 0)
                                 ? cg_info.long_so_sm_base_addr
                                 : (cg_info.long_so_sm < 4u
                                        ? detail::kDcoreSmBases[cg_info.long_so_sm]
                                        : 0ULL);
    return detail::LongSoRef{sm_base, cg_info.long_so_sm,
                             cg_info.long_so_index, expected_target};
  }

  uint64_t read_comm_long_so() const {
    const uint32_t so = comm_long_so.so_idx;
    return detail::read_60bit_long_so_checked(
        [&](uint32_t k) -> uint32_t { return scal_read_mapped_reg(&sm3_objs[so + k]); });
  }

  bool submit_if_dirty() {
    require_healthy("Stream::submit");
    if (pi == submitted_pi &&
        (kind == StreamKind::Comm || expected_target == submitted_expected_target)) {
      return false;
    }
    const uint32_t align = (kind == StreamKind::Comm)
                               ? std::max(cmd_align, sub_align)
                               : sub_align;
    if (align > 1u) {
      const uint32_t rem = pi % align;
      if (rem != 0u) {
        write_nop_padding(align - rem);
      }
    }
    if (kind != StreamKind::Comm && expected_target > submitted_expected_target) {
      const int rc_ctr = scal_completion_group_set_expected_ctr(cg, expected_target);
      if (rc_ctr != SCAL_SUCCESS) {
        // Closed-source libscal.so cannot prove CG/HW state stayed unmodified on error.
        quarantine_after_drain_failure();
        throw_rc("scal_completion_group_set_expected_ctr", rc_ctr);
      }
      submitted_expected_target = expected_target;
    }
    std::atomic_thread_fence(std::memory_order_release);
    const int rc = scal_stream_submit(stream, pi, sub_align);
    if (rc != SCAL_SUCCESS) {
      quarantine_after_drain_failure();
      throw_rc("scal_stream_submit", rc);
    }
    submitted_pi = pi;
    ++submit_epoch;
    if (kind == StreamKind::Comm) {
      submitted_expected_target = expected_target;
    }
    submitted_expected_atomic.store(submitted_expected_target, std::memory_order_release);
    if (profiler != nullptr && kind == StreamKind::Compute) {
      try {
        profiler->flush_pending_timestamps(submitted_expected_target);
      } catch (...) {
      }
    }
    return true;
  }

  // Non-blocking empty barrier for callers that have already reserved >= 512 B of CCB
  // space (never calls ensure_ccb_space or wait_target; safe while holding static_cq.mu).
  uint64_t emit_empty_barrier_prereserved(bool do_submit, bool set_ctr_now) {
    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = cg_info.index_in_scheduler;
    ab.target_value = dev.props().barrier_target_all + cg_info.force_order_inc_value;
    ab.allocate_so_set = 0;
    ab.rel_so_set = 0;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&ab, sizeof(ab));

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&db, sizeof(db));

    const uint64_t target = bump_target(1, set_ctr_now);
    if (do_submit) {
      submit();
    }
    return target;
  }

  uint64_t emit_empty_barrier(bool do_submit,
                              void (*flush_cb)(void*) = nullptr,
                              void* flush_ctx = nullptr) {
    ensure_ccb_space(512u, flush_cb, flush_ctx);
    const uint32_t ccb_pi_start = pi;
    PendingTicketGuard tguard(
        *this, InflightTicket{0u, 0u, 0u, 0u, 0u, ccb_pi_start, ccb_pi_start, {}, {}, {}});
    CcbTxGuard tx(*this);
    const uint64_t target =
        emit_empty_barrier_prereserved(/*do_submit=*/false, /*set_ctr_now=*/false);
    tguard.finalize_fields(target, pi);
    if (do_submit) {
      submit();
    }
    tx.commit();
    tguard.commit(target, pi);
    return target;
  }

  uint64_t emit_zero_engine_barrier(bool do_submit) {
    if (kind == StreamKind::Comm) {
      throw std::logic_error("emit_zero_engine_barrier requires a completion-group stream");
    }
    require_healthy("Stream::emit_zero_engine_barrier");
    const uint32_t ccb_pi_start = pi;
    PendingTicketGuard tguard(
        *this, InflightTicket{0u, 0u, 0u, 0u, 0u, ccb_pi_start, ccb_pi_start, {}, {}, {}});
    CcbTxGuard tx(*this);
    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = cg_info.index_in_scheduler;
    ab.target_value = cg_info.force_order_inc_value;
    ab.allocate_so_set = 0;
    ab.rel_so_set = 0;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 0;
    push_cmd(&ab, sizeof(ab));

    // Zero-engine scheduler barriers self-complete in-order on the scheduler ARC right
    // after any preceding FENCE_WAIT (no engine SO-set or PDMA engine slots consumed).
    expected_target += 1u;
    const uint64_t target = expected_target;
    tguard.finalize_fields(target, pi);
    if (do_submit) {
      submit();
    }
    tx.commit();
    tguard.commit(target, pi);
    return target;
  }

  void submit() {
    (void)submit_if_dirty();
  }

  void mark_completed(uint64_t target) {
    if (completion) {
      completion->advance_completed(target);
      const uint64_t obs = completion->completed_target.load(std::memory_order_acquire);
      if (obs > target) target = obs;
    }
    if (target <= completed_target) return;
    completed_target = target;
    pending_waits.prune_completed(completed_target);
    auto it = inflight_tickets.begin();
    uint32_t last_erased_end = ccb_tail_pi;
    bool erased_any = false;
    while (it != inflight_tickets.end() && it->target <= completed_target) {
      last_erased_end = it->ccb_pi_end;
      erased_any = true;
      ++it;
    }
    if (erased_any) {
      inflight_tickets.erase(inflight_tickets.begin(), it);
      ccb_tail_pi = last_erased_end;
    }
    if (inflight_tickets.empty() && pending_waits.empty() &&
        completed_target >= expected_target && pi == submitted_pi) {
      ccb_tail_pi = submitted_pi;
    }
  }

  // Thread-safe fail-stop latch for read-only completion observers.
  // Leaves owning-thread fields untouched; ~Impl() and subsequent owning-thread
  // entry points observe lifetime->is_faulted() and quarantine locally.
  void mark_observed_fault() const noexcept {
    if (lifetime) lifetime->mark_faulted();
    if (completion) completion->mark_failed();
  }

  // Strictly thread-safe, read-only completion observers for Event::is_complete(),
  // Event::sync(), and cross-stream Stream::wait(). Never mutate owning-thread state
  // (inflight_tickets, pending_waits, pi, submitted_pi, or completed_target).
  bool observe_poll_target(uint64_t target) const {
    if (target == 0u) return true;
    if (completion && completion->completed_target.load(std::memory_order_acquire) >= target) {
      return true;
    }
    if (lifetime && lifetime->is_faulted()) {
      throw std::runtime_error(
          "Event::is_complete() failed: Device is permanently faulted (fail-stop)");
    }
    if (kind == StreamKind::Comm) {
      uint64_t cur = 0u;
      try {
        cur = read_comm_long_so();
      } catch (...) {
        mark_observed_fault();
        throw;
      }
      if (completion && cur > 0u) completion->advance_completed(cur);
      return cur >= target;
    }
    if (target > submitted_expected_atomic.load(std::memory_order_acquire)) {
      return false;
    }
    const int rc = scal_completion_group_wait(cg, target, /*timeout=*/0);
    if (rc == SCAL_SUCCESS) {
      if (completion) completion->advance_completed(target);
      return true;
    }
    if (rc == SCAL_TIMED_OUT) {
      return false;
    }
    mark_observed_fault();
    throw_rc("scal_completion_group_wait(poll)", rc);
  }

  void observe_wait_target(uint64_t target, uint64_t timeout_us) const {
    if (target == 0u) return;
    if (completion && completion->completed_target.load(std::memory_order_acquire) >= target) {
      return;
    }
    if (lifetime && lifetime->is_faulted()) {
      throw std::runtime_error(
          "Event::sync() failed: Device is permanently faulted (fail-stop)");
    }
    if (kind == StreamKind::Comm) {
      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0u;
      for (;;) {
        uint64_t cur = 0u;
        try {
          cur = read_comm_long_so();
        } catch (...) {
          mark_observed_fault();
          throw;
        }
        if (cur >= target) {
          if (completion) completion->advance_completed(cur);
          return;
        }
        if (++spins < 1024u) {
          cpu_relax();
        } else {
          if ((lifetime && lifetime->is_faulted()) ||
              (completion &&
               completion->current_phase() == detail::StreamLifecyclePhase::Failed)) {
            throw std::runtime_error(
                "Event wait failed: originating Comm stream or Device faulted");
          }
          const auto elapsed_us = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count());
          if (elapsed_us >= timeout_us) {
            mark_observed_fault();
            throw std::runtime_error(
                "Comm stream timed out waiting for target " + std::to_string(target) +
                " (current=" + std::to_string(cur) + ")");
          }
          std::this_thread::yield();
        }
      }
    }
    // Wait briefly if the owning thread recorded/published the target immediately prior
    // to storing submitted_expected_atomic.
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    while (target > submitted_expected_atomic.load(std::memory_order_acquire)) {
      if (completion) {
        if (completion->completed_target.load(std::memory_order_acquire) >= target) return;
        const auto ph = completion->current_phase();
        if (ph == detail::StreamLifecyclePhase::Failed) {
          throw std::runtime_error(
              "Event wait failed: originating Stream faulted before submitting target");
        }
        if (ph == detail::StreamLifecyclePhase::Completed) return;
      }
      if (++spins < 1024u) {
        cpu_relax();
      } else {
        if (lifetime && lifetime->is_faulted()) {
          throw std::runtime_error(
              "Event wait failed: Device faulted before target was submitted");
        }
        const auto elapsed_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        if (elapsed_us >= timeout_us) {
          mark_observed_fault();
          throw std::runtime_error(
              "Event wait timed out waiting for target " + std::to_string(target) +
              " to be submitted");
        }
        std::this_thread::yield();
      }
    }
    const int rc = scal_completion_group_wait(cg, target, timeout_us);
    if (rc != SCAL_SUCCESS) {
      mark_observed_fault();
      throw_rc("scal_completion_group_wait", rc);
    }
    if (completion) completion->advance_completed(target);
  }

  void wait_target(uint64_t target, uint64_t timeout_us = 10'000'000ULL) {
    if (completion) {
      const uint64_t obs = completion->completed_target.load(std::memory_order_acquire);
      if (obs > completed_target) mark_completed(obs);
    }
    if (target <= completed_target) return;
    require_healthy("Stream::wait_target");
    // Always flush buffered CCB commands before waiting so hardware sees `target`.
    (void)submit_if_dirty();
    if (kind == StreamKind::Comm) {
      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0;
      for (;;) {
        uint64_t cur = 0u;
        try {
          cur = read_comm_long_so();
        } catch (...) {
          quarantine_after_drain_failure();
          throw;
        }
        if (cur >= target) {
          mark_completed(cur);
          return;
        }
        if (++spins < 1024u) {
          cpu_relax();
        } else {
          const auto elapsed_us = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count());
          if (elapsed_us >= timeout_us) {
            quarantine_after_drain_failure();
            throw std::runtime_error(
                "Comm stream timed out waiting for target " + std::to_string(target) +
                " (current=" + std::to_string(cur) + ")");
          }
          std::this_thread::yield();
        }
      }
    }
    const int rc = scal_completion_group_wait(cg, target, timeout_us);
    if (rc != SCAL_SUCCESS) {
      quarantine_after_drain_failure();
      throw_rc("scal_completion_group_wait", rc);
    }
    mark_completed(target);
  }

  bool poll_target(uint64_t target) {
    if (completion) {
      const uint64_t obs = completion->completed_target.load(std::memory_order_acquire);
      if (obs > completed_target) mark_completed(obs);
    }
    if (target <= completed_target) return true;
    // Never query SCAL completion group for an unsubmitted target (wave-batched launch).
    if (target > submitted_expected_target) return false;
    require_healthy("Stream::poll_target");
    if (kind == StreamKind::Comm) {
      uint64_t cur = 0u;
      try {
        cur = read_comm_long_so();
      } catch (...) {
        quarantine_after_drain_failure();
        throw;
      }
      if (cur >= target) {
        mark_completed(cur);
        return true;
      }
      return false;
    }
    const int rc = scal_completion_group_wait(cg, target, /*timeout=*/0);
    if (rc == SCAL_SUCCESS) {
      mark_completed(target);
      return true;
    }
    if (rc == SCAL_TIMED_OUT) {
      return false;
    }
    quarantine_after_drain_failure();
    throw_rc("scal_completion_group_wait(poll)", rc);
  }

  void reap_completed_tickets_nonblocking() {
    if (completion) {
      const uint64_t obs = completion->completed_target.load(std::memory_order_acquire);
      if (obs > completed_target) mark_completed(obs);
    }
    if (inflight_tickets.empty()) return;
    if (kind == StreamKind::Comm) {
      try {
        mark_completed(read_comm_long_so());
      } catch (...) {
        quarantine_after_drain_failure();
        throw;
      }
      return;
    }
    if (inflight_tickets.front().target > submitted_expected_target) return;

    // O(1) bailout if the oldest submitted ticket is still running.
    const int rc0 = scal_completion_group_wait(cg, inflight_tickets.front().target, /*timeout=*/0);
    if (rc0 == SCAL_TIMED_OUT) return;
    if (rc0 != SCAL_SUCCESS) throw_rc("scal_completion_group_wait(poll)", rc0);

    // Clamp upper search bound to tickets actually submitted to SCAL.
    size_t hi = inflight_tickets.size() - 1u;
    while (hi > 0u && inflight_tickets[hi].target > submitted_expected_target) {
      --hi;
    }
    if (hi == 0u) {
      mark_completed(inflight_tickets[0].target);
      return;
    }

    // O(1) fast path when the entire submitted prefix has drained.
    const int rcb = scal_completion_group_wait(cg, inflight_tickets[hi].target, /*timeout=*/0);
    if (rcb == SCAL_SUCCESS) {
      mark_completed(inflight_tickets[hi].target);
      return;
    }
    if (rcb != SCAL_TIMED_OUT) throw_rc("scal_completion_group_wait(poll)", rcb);

    // O(log N) binary search for the highest completed ticket in [0, hi).
    size_t lo = 0u;
    while (lo + 1u < hi) {
      const size_t mid = lo + (hi - lo) / 2u;
      const int rcm = scal_completion_group_wait(cg, inflight_tickets[mid].target, /*timeout=*/0);
      if (rcm == SCAL_SUCCESS) {
        lo = mid;
      } else if (rcm == SCAL_TIMED_OUT) {
        hi = mid;
      } else {
        throw_rc("scal_completion_group_wait(poll)", rcm);
      }
    }
    mark_completed(inflight_tickets[lo].target);
  }

  bool try_ensure_ccb_space_noblock(uint32_t need_bytes) noexcept {
    if (stream_faulted || (lifetime && !lifetime->is_healthy())) return false;
    if (need_bytes >= ccb_size ||
        static_cast<uint64_t>(need_bytes) + detail::kCcbSafetyMarginBytes >= ccb_size) {
      return false;
    }
    try {
      reap_completed_tickets_nonblocking();
    } catch (...) {
      quarantine_after_drain_failure();
      return false;
    }
    const uint32_t used = static_cast<uint32_t>(pi - ccb_tail_pi);
    return static_cast<uint64_t>(used) + need_bytes + detail::kCcbSafetyMarginBytes < ccb_size;
  }

  void ensure_ccb_space(uint32_t need_bytes,
                        void (*flush_cb)(void*) = nullptr,
                        void* flush_ctx = nullptr) {
    require_healthy("Stream::ensure_ccb_space");
    detail::validate_ccb_request_size(need_bytes, ccb_size, "Stream::ensure_ccb_space");
    // Periodically reap the full completed prefix in O(log N) without blocking on long streams.
    if (inflight_tickets.size() >= 512u) {
      reap_completed_tickets_nonblocking();
    }
    constexpr uint32_t kCcbMargin = detail::kCcbSafetyMarginBytes;
    for (;;) {
      const uint32_t used = static_cast<uint32_t>(pi - ccb_tail_pi);
      if (static_cast<uint64_t>(used) + need_bytes + kCcbMargin < ccb_size) break;
      if (!inflight_tickets.empty()) {
        const size_t before = inflight_tickets.size();
        reap_completed_tickets_nonblocking();
        if (inflight_tickets.size() < before) continue;
        if (flush_cb) flush_cb(flush_ctx);
        wait_target(inflight_tickets.front().target);
        continue;
      }
      // Unticketed CCB commands (e.g. Comm collectives or Stream::wait() FENCE_WAITs).
      if (expected_target > completed_target) {
        if (poll_target(expected_target) &&
            static_cast<uint64_t>(static_cast<uint32_t>(pi - ccb_tail_pi)) +
                need_bytes + kCcbMargin < ccb_size) {
          break;
        }
        if (flush_cb) flush_cb(flush_ctx);
        wait_target(expected_target);
      }
      if (!pending_waits.empty()) {
        if (flush_cb) {
          flush_cb(flush_ctx);
        } else {
          (void)submit_if_dirty();
        }
        for (const auto& entry : pending_waits.entries()) {
          entry.ev.sync();
        }
        pending_waits.clear();
      }
      if (pi != submitted_pi) {
        if (flush_cb) {
          flush_cb(flush_ctx);
        } else {
          (void)submit_if_dirty();
        }
        if (expected_target > completed_target) {
          wait_target(expected_target);
        }
      }
      if (kind != StreamKind::Comm && static_cast<uint32_t>(pi - ccb_tail_pi) != 0u) {
        // Retire any unticketed wait commands on hardware using the 8 KiB safety margin.
        if (kind == StreamKind::Compute) {
          CcbTxGuard tx(*this);
          const uint64_t t =
              emit_empty_barrier_prereserved(/*do_submit=*/true, /*set_ctr_now=*/false);
          tx.commit();
          wait_target(t);
        } else {
          // PDMA scheduler uses zero-engine barrier (MME/TPC/EDMA/RTR are on Compute ARC).
          drain_for_cg_cap(1u);
          const uint64_t t = emit_zero_engine_barrier(/*do_submit=*/true);
          wait_target(t);
        }
      }
      ccb_tail_pi = submitted_pi;
      break;
    }
  }

  void drain_for_cg_cap(uint64_t delta = 1) {
    // PDMA streams (sos_num = 4) have no engine SO-set stall, so enforce hardware CG depth
    // before encoding commands so a blocking wait cannot interleave mid-transaction.
    if (kind == StreamKind::Compute || kind == StreamKind::Comm) return;
    const uint64_t cg_cap =
        cg_info.sos_num > 2 ? static_cast<uint64_t>(cg_info.sos_num - 2) : 1ull;
    const uint64_t max_inflight = cg_cap > 32 ? 32ull : cg_cap;
    if (expected_target + delta - completed_target > max_inflight) {
      const uint64_t drain_to =
          expected_target + delta - (max_inflight / 2 ? max_inflight / 2 : 1);
      wait_target(drain_to);
    }
  }

  uint64_t bump_target(uint64_t delta = 1, bool set_ctr_now = true) {
    require_healthy("Stream::bump_target");
    drain_for_cg_cap(delta);
    const uint64_t next_target = expected_target + delta;
    if (set_ctr_now) {
      const int rc = scal_completion_group_set_expected_ctr(cg, next_target);
      if (rc != SCAL_SUCCESS) {
        quarantine_after_drain_failure();
        throw_rc("scal_completion_group_set_expected_ctr", rc);
      }
      submitted_expected_target = next_target;
    }
    expected_target = next_target;
    return expected_target;
  }

  std::pair<size_t, size_t> reserve_ring_slice_impl(bool is_hbm, size_t& head,
                                                    size_t capacity, size_t bytes,
                                                    const char* err_msg,
                                                    void (*flush_cb)(void*) = nullptr,
                                                    void* flush_ctx = nullptr) {
    if (bytes > capacity) {
      throw std::runtime_error(err_msg);
    }
    if (head + bytes > capacity) {
      head = 0;
    }
    const size_t lo = head;
    const size_t hi = lo + bytes;

    // Backpressure wait ONLY if any active ticket on the same ring overlaps [lo, hi).
    uint64_t need_target = 0;
    for (const auto& t : inflight_tickets) {
      const size_t t_lo = is_hbm ? t.hbm_lo : t.host_lo;
      const size_t t_hi = is_hbm ? t.hbm_hi : t.host_hi;
      if (t_lo < t_hi && t_lo < hi && lo < t_hi) {
        need_target = std::max(need_target, t.target);
      }
    }
    if (need_target > completed_target) {
      if (!poll_target(need_target)) {
        if (flush_cb) flush_cb(flush_ctx);
        wait_target(need_target);
      }
    }
    return {lo, hi};
  }

  std::pair<size_t, size_t> reserve_ring_slice(size_t bytes,
                                               void (*flush_cb)(void*) = nullptr,
                                               void* flush_ctx = nullptr) {
    if (!ring_buf) {
      ring_buf = dev.impl().alloc_host_shared(kStreamRingBytes, 256, /*track_external=*/false);
      ring_head = 0;
    }
    return reserve_ring_slice_impl(
        /*is_hbm=*/false, ring_head, kStreamRingBytes, bytes,
        "Payload exceeds 16 MiB Stream host_shared ring buffer",
        flush_cb, flush_ctx);
  }

  std::pair<size_t, size_t> reserve_hbm_ring_slice(size_t bytes,
                                                   void (*flush_cb)(void*) = nullptr,
                                                   void* flush_ctx = nullptr) {
    if (!hbm_ring_buf || !hbm_stage_buf) {
      detail::ensure_pair_initialized(
          hbm_ring_buf, hbm_stage_buf,
          [&]() { return dev.impl().alloc_hbm_shared(kStreamHbmRingBytes, 256, /*track_external=*/false); },
          [&]() { return dev.impl().alloc_host_pinned_internal(kStreamHbmRingBytes, /*track_external=*/false); });
      hbm_ring_head = 0;
    }
    return reserve_ring_slice_impl(
        /*is_hbm=*/true, hbm_ring_head, kStreamHbmRingBytes, bytes,
        "Payload exceeds 4 MiB Stream hbm_shared ring buffer",
        flush_cb, flush_ctx);
  }

  void upload_hbm_ring_slice(size_t lo, size_t bytes) {
    std::atomic_thread_fence(std::memory_order_release);
    try {
      std::lock_guard<std::mutex> lk(dev.impl().dma_mu);
      dev.impl().run_sys_dma_staged_locked(dev, /*is_tx=*/true, hbm_stage_buf, [&](Stream& tx) {
        tx.copy_h2d(hbm_ring_buf.dev_addr + lo, hbm_stage_buf.dev_addr + lo, bytes);
      });
    } catch (...) {
      // `sys_tx` may still have an in-flight write targeting `hbm_ring_buf`; quarantine
      // this stream after releasing `dma_mu` so `hbm_ring_buf` is never freed or replaced.
      if (!hbm_stage_buf || dev.is_faulted()) {
        quarantine_after_drain_failure();
      }
      throw;
    }
  }

  uint64_t dispatch(const DispatchMeta& meta, InflightTicket ticket, bool do_submit = true,
                    void (*flush_cb)(void*) = nullptr,
                    void* flush_ctx = nullptr) {
    if (!meta.has_mme && !meta.has_tpc && !meta.has_edma) {
      throw std::invalid_argument("DispatchMeta has no MME, TPC, or EDMA ops");
    }
    if (meta.dynamic_wd_dev_addr == 0) {
      throw std::invalid_argument("DispatchMeta missing dynamic WD base address");
    }
    detail::require_same_4g_window(meta.dynamic_wd_dev_addr, meta.dynamic_wd_bytes,
                                   "Stream::dispatch(dynamic_wd)");

    const struct {
      bool active;
      size_t dom;
      uint8_t group;
    } engine_groups[detail::kNumEngineBlobDomains] = {
        {meta.has_mme, static_cast<size_t>(detail::PatchBlobKind::Mme), SCAL_MME_COMPUTE_GROUP},
        {meta.has_tpc, static_cast<size_t>(detail::PatchBlobKind::Tpc), SCAL_TPC_COMPUTE_GROUP},
        {meta.has_edma, static_cast<size_t>(detail::PatchBlobKind::Edma), SCAL_EDMA_COMPUTE_GROUP},
    };
    // Validate all active engine groups up front before acquiring the arbiter or pushing
    // any CCB commands so invalid metadata never leaves a partial command sequence.
    for (const auto& eg : engine_groups) {
      if (!eg.active) continue;
      const uint64_t imm_addr = meta.imm_dev_addr[eg.dom];
      const uint64_t pat_addr = meta.pat_dev_addr[eg.dom];
      if (imm_addr == 0 && pat_addr == 0) {
        throw std::invalid_argument("DispatchMeta missing static recipe base address");
      }
      if (imm_addr != 0) {
        detail::require_same_4g_window(imm_addr, meta.imm_bytes[eg.dom], "Stream::dispatch(imm_base)");
      }
      if (pat_addr != 0) {
        detail::require_same_4g_window(pat_addr, meta.pat_bytes[eg.dom], "Stream::dispatch(pat_base)");
      }
      if (imm_addr != 0 && pat_addr != 0 && (imm_addr >> 32) != (pat_addr >> 32)) {
        throw std::logic_error(
            "Gaudi2 static CQ requires base[0] and base[1] to share upper 32 bits");
      }
    }

    struct alignas(4) UpdateBase2Cmd {
      sched_arc_cmd_update_recipe_base_v2_t hdr;
      uint64_t addrs[2];
    } __attribute__((packed));
    struct alignas(4) UpdateBase3Cmd {
      sched_arc_cmd_update_recipe_base_v2_t hdr;
      uint64_t addrs[3];
    } __attribute__((packed));
    static_assert(sizeof(UpdateBase2Cmd) == 24, "Unexpected UpdateBase2Cmd size");
    static_assert(sizeof(UpdateBase3Cmd) == 32, "Unexpected UpdateBase3Cmd size");

    auto emit_update_base = [&](uint64_t imm_addr, uint64_t pat_addr,
                                const uint8_t* groups, uint32_t ng) {
      if (imm_addr != 0 && pat_addr != 0) {
        UpdateBase3Cmd upd{};
        upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        upd.hdr.num_recipe_addrs = 3;
        upd.hdr.recipe_base_index0 = 0;
        upd.hdr.recipe_base_index1 = 1;
        upd.hdr.recipe_base_index2 = 2;
        upd.hdr.num_engine_group_type = ng;
        for (uint32_t i = 0; i < ng; ++i) upd.hdr.engine_group_type[i] = groups[i];
        upd.addrs[0] = imm_addr;
        upd.addrs[1] = pat_addr;
        upd.addrs[2] = meta.dynamic_wd_dev_addr;
        push_cmd(&upd, sizeof(upd));
      } else {
        // Pure static OR all-patched for this engine group: always program base[0]
        // so Engine ARC updates both CQ_PTR_HI and CQ_PTR_LO.
        UpdateBase2Cmd upd{};
        upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        upd.hdr.num_recipe_addrs = 2;
        upd.hdr.recipe_base_index0 = 0;
        upd.hdr.recipe_base_index1 = 2;
        upd.hdr.num_engine_group_type = ng;
        for (uint32_t i = 0; i < ng; ++i) upd.hdr.engine_group_type[i] = groups[i];
        upd.addrs[0] = (imm_addr != 0) ? imm_addr : pat_addr;
        upd.addrs[1] = meta.dynamic_wd_dev_addr;
        push_cmd(&upd, sizeof(upd));
      }
    };

    const auto& scq = dev.impl().static_cq;
    if (scq.active_compute_streams.load(std::memory_order_acquire) > 1u) {
      (void)ensure_long_mon();
      (void)dev.impl().sync_pool().wa_sob_addr();
    }

    // Serialize compute0 <-> compute1 dispatch epochs on-device (shared UPDATE_RECIPE_BASE_V2
    // bank and scheduler SO-set pool). Callers pre-reserve >= 1536 B CCB so no blocking
    // hardware wait occurs inside `scq.mu`.
    ticket.ccb_pi_start = pi;
    ticket.ccb_pi_end = pi;
    uint64_t target = 0u;
    bool submit_via_cb = false;
    {
      PendingTicketGuard tguard(*this, std::move(ticket));
      ScqLockGuard scq_lk(*this);
      detail::LongSoRef prev_lso{};
      const bool switched = scq.arbiter.begin_epoch(owned_slot, prev_lso);
      bool arbiter_published = false;
      const uint64_t pre_arb_epoch = submit_epoch;
      struct ArbiterPublishGuard {
        Impl& s;
        const decltype(scq)& res;
        uint64_t saved_epoch;
        bool& published;
        ~ArbiterPublishGuard() noexcept {
          if (!published && !s.stream_faulted && s.submit_epoch != saved_epoch) {
            res.arbiter.publish_epoch(s.owned_slot, s.current_long_so(),
                                      /*configured_pipe_mons=*/false);
            published = true;
          }
        }
      } arb_guard{*this, scq, pre_arb_epoch, arbiter_published};
      CcbTxGuard tx(*this);
    if (switched) {
      emit_wait_long_so(prev_lso, hw_wait_fence_id, /*do_submit=*/false);
    }

    // Program MME, TPC, and EDMA recipe bases independently per Engine ARC group so
    // unpatched engine groups keep their static descriptors in local HBM while any
    // patched MME/TPC group stays on the zero-PDMA host_shared ring.
    for (const auto& eg : engine_groups) {
      if (!eg.active) continue;
      emit_update_base(meta.imm_dev_addr[eg.dom], meta.pat_dev_addr[eg.dom],
                       &eg.group, 1u);
    }

    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = cg_info.index_in_scheduler;
    ab.target_value = meta.barrier_target_all + cg_info.force_order_inc_value;
    ab.allocate_so_set = 1;
    ab.rel_so_set = 1;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&ab, sizeof(ab));

    if (meta.has_mme) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = index;
      disp.use_gc_nop = 0;
      disp.engine_group_type = SCAL_MME_COMPUTE_GROUP;
      disp.single_static_chunk = meta.mme_single_static_chunk ? 1u : 0u;
      disp.single_dynamic_chunk = meta.mme_single_dynamic_chunk ? 1u : 0u;
      disp.static_ecb_list_offset = meta.mme_stat_ecb_offset_chunks;
      disp.static_ecb_list_eng_offset = meta.mme_stat_ecb_eng_offset_chunks;
      disp.dynamic_ecb_list_addr_256 = meta.mme_dyn_ecb_core_addr_256;
      push_cmd(&disp, sizeof(disp));
    }
    if (meta.has_tpc) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = index;
      disp.use_gc_nop = 0;
      disp.engine_group_type = SCAL_TPC_COMPUTE_GROUP;
      disp.single_static_chunk = meta.tpc_single_static_chunk ? 1u : 0u;
      disp.single_dynamic_chunk = meta.tpc_single_dynamic_chunk ? 1u : 0u;
      disp.static_ecb_list_offset = meta.tpc_stat_ecb_offset_chunks;
      disp.static_ecb_list_eng_offset = 0;
      disp.dynamic_ecb_list_addr_256 = meta.tpc_dyn_ecb_core_addr_256;
      push_cmd(&disp, sizeof(disp));
    }
    if (meta.has_edma) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = index;
      disp.use_gc_nop = 0;
      disp.engine_group_type = SCAL_EDMA_COMPUTE_GROUP;
      disp.single_static_chunk = meta.edma_single_static_chunk ? 1u : 0u;
      disp.single_dynamic_chunk = meta.edma_single_dynamic_chunk ? 1u : 0u;
      disp.static_ecb_list_offset = meta.edma_stat_ecb_offset_chunks;
      disp.static_ecb_list_eng_offset = 0;
      disp.dynamic_ecb_list_addr_256 = meta.edma_dyn_ecb_core_addr_256;
      push_cmd(&disp, sizeof(disp));
    }

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&db, sizeof(db));

      const bool multi_compute =
          switched || (scq.active_compute_streams.load(std::memory_order_acquire) > 1u);
      // Prefix-closed visibility (P0-4 / P1-G5): submit immediately when requested or when
      // multiple Compute streams share `scq.arbiter`. When single-stream and `do_submit=false`
      // (inside wave-batched GraphExec::launch or EagerBatch), defer the SCAL submit to the
      // caller's wave/batch flush so adjacent Compute/StaticPredCompute segments coalesce.
      const bool must_submit_now = do_submit || multi_compute;
      submit_via_cb = multi_compute && !do_submit && (flush_cb != nullptr);
      target = bump_target(1, /*set_ctr_now=*/false);
      tguard.finalize_fields(target, pi);
      if (must_submit_now) {
        submit();
      }
      tx.commit();
      tguard.commit(target, pi);
      scq.arbiter.publish_epoch(owned_slot, current_long_so(), /*configured_pipe_mons=*/false);
      arbiter_published = true;
    }
    if (submit_via_cb) {
      flush_cb(flush_ctx);
    }
    return target;
  }

  // Eager execution: zero-PDMA host_shared ring for MME/TPC, or hbm_shared ring
  // when EDMA is present (Gaudi2 blocks EDMA QMANs from accessing Host PCIe memory).
  // Supports both single-op Eager dispatches and HazardEngine-scheduled multi-op
  // Eager batches across any combination of MME, TPC, and EDMA engines.
  void dispatch_eager_packed(const PackedGraph& packed,
                             std::shared_ptr<TpcCodeAlloc> single_kernel_ref,
                             std::vector<std::shared_ptr<TpcCodeAlloc>> extra_kernel_refs,
                             bool do_submit = true,
                             bool notify_profiler = true,
                             void (*flush_cb)(void*) = nullptr,
                             void* flush_ctx = nullptr) {
    constexpr size_t kMme = static_cast<size_t>(detail::PatchBlobKind::Mme);
    constexpr size_t kTpc = static_cast<size_t>(detail::PatchBlobKind::Tpc);
    constexpr size_t kEdma = static_cast<size_t>(detail::PatchBlobKind::Edma);
    const std::array<bool, detail::kNumEngineBlobDomains> active = {
        packed.has_mme, packed.has_tpc, packed.has_edma};
    const bool use_hbm_ring = packed.has_edma;

    std::array<size_t, detail::kNumEngineBlobDomains> imm_off{};
    size_t cur = 0u;
    for (size_t e = 0u; e < detail::kNumEngineBlobDomains; ++e) {
      if (!active[e]) continue;
      imm_off[e] = cur;
      cur += align_up(std::max<size_t>(packed.blobs[e].immutable.size(), 256u), 256u);
    }
    const size_t wd_off = cur;
    const size_t wd_sz = align_up(std::max<size_t>(packed.dynamic_wds.size(), 256u), 256u);
    cur += wd_sz;
    const size_t ecb_off = cur;
    const size_t ecb_sz = align_up(packed.ecb.size(), 256u);
    cur += ecb_sz;
    const size_t total = cur;

    const auto [lo, hi] = use_hbm_ring ? reserve_hbm_ring_slice(total, flush_cb, flush_ctx)
                                       : reserve_ring_slice(total, flush_cb, flush_ctx);

    auto* dst = static_cast<uint8_t*>(
                    use_hbm_ring ? hbm_stage_buf.host_ptr : ring_buf.host_ptr) +
                lo;
    for (size_t e = 0u; e < detail::kNumEngineBlobDomains; ++e) {
      if (!active[e]) continue;
      const auto& v = packed.blobs[e].immutable;
      if (!v.empty()) {
        std::memcpy(dst + imm_off[e], v.data(), v.size());
      }
    }
    if (!packed.dynamic_wds.empty()) {
      std::memcpy(dst + wd_off, packed.dynamic_wds.data(), packed.dynamic_wds.size());
    }
    if (!packed.ecb.empty()) {
      std::memcpy(dst + ecb_off, packed.ecb.data(), packed.ecb.size());
    }
    if (use_hbm_ring) {
      upload_hbm_ring_slice(lo, total);
    } else {
      detail::flush_host_dma_if_remote_numa(dst, total, dev.props().numa_node);
      std::atomic_thread_fence(std::memory_order_release);
    }

    const Buffer& active_ring = use_hbm_ring ? hbm_ring_buf : ring_buf;
    DispatchMeta meta{};
    for (size_t e = 0u; e < detail::kNumEngineBlobDomains; ++e) {
      if (active[e]) {
        meta.imm_dev_addr[e] = active_ring.dev_addr + lo + imm_off[e];
        meta.imm_bytes[e] =
            align_up(std::max<size_t>(packed.blobs[e].immutable.size(), 256u), 256u);
      }
    }
    meta.dynamic_wd_dev_addr = active_ring.dev_addr + lo + wd_off;
    meta.dynamic_wd_bytes = wd_sz;
    meta.barrier_target_all = dev.props().barrier_target_all;

    const uint32_t ecb_core_256 =
        static_cast<uint32_t>((active_ring.core_addr + lo + ecb_off) >> 8);
    meta.has_mme = packed.has_mme;
    if (packed.has_mme) {
      meta.mme_dyn_ecb_core_addr_256 = ecb_core_256 + packed.mme_dyn_ecb_off_256;
      meta.mme_stat_ecb_offset_chunks = packed.mme_stat_ecb_offset_chunks;
      meta.mme_stat_ecb_eng_offset_chunks = packed.mme_stat_ecb_eng_offset_chunks;
      meta.mme_single_static_chunk = packed.mme_single_static_chunk;
      meta.mme_single_dynamic_chunk = packed.mme_single_dynamic_chunk;
    }
    meta.has_tpc = packed.has_tpc;
    if (packed.has_tpc) {
      meta.tpc_dyn_ecb_core_addr_256 = ecb_core_256 + packed.tpc_dyn_ecb_off_256;
      meta.tpc_stat_ecb_offset_chunks = packed.tpc_stat_ecb_offset_chunks;
      meta.tpc_single_static_chunk = packed.tpc_single_static_chunk;
      meta.tpc_single_dynamic_chunk = packed.tpc_single_dynamic_chunk;
    }
    meta.has_edma = packed.has_edma;
    if (packed.has_edma) {
      meta.edma_dyn_ecb_core_addr_256 = ecb_core_256 + packed.edma_dyn_ecb_off_256;
      meta.edma_stat_ecb_offset_chunks = packed.edma_stat_ecb_offset_chunks;
      meta.edma_single_static_chunk = packed.edma_single_static_chunk;
      meta.edma_single_dynamic_chunk = packed.edma_single_dynamic_chunk;
    }

    ensure_ccb_space(1536u, flush_cb, flush_ctx);
    InflightTicket ticket{
        use_hbm_ring ? 0u : lo, use_hbm_ring ? 0u : hi,
        use_hbm_ring ? lo : 0u, use_hbm_ring ? hi : 0u,
        0u, pi, pi, {}, std::move(single_kernel_ref),
        std::move(extra_kernel_refs)};
    const uint64_t pre_ns = (notify_profiler && profiler != nullptr)
                                ? detail::monotonic_now_ns()
                                : 0ull;
    const uint64_t target = dispatch(meta, std::move(ticket), do_submit, flush_cb, flush_ctx);
    if (notify_profiler && profiler != nullptr) {
      (void)profiler->on_hw_submit(target, packed.num_mme_ops, packed.num_tpc_ops,
                                   packed.num_edma_ops, /*is_comm=*/false, 0u,
                                   /*graph_step_idx=*/-1, submitted_expected_target,
                                   &packed.work, false, -1, 0ull,
                                   /*is_profiler_overhead=*/false, pre_ns);
    }
    (void)kMme; (void)kTpc; (void)kEdma;
  }

  void dispatch_eager(const PackedGraph& packed,
                      std::shared_ptr<TpcCodeAlloc> kernel_ref) {
    dispatch_eager_packed(packed, std::move(kernel_ref), {});
  }

  void emit_static_pipe_mons_config(const Device::Impl::StaticPipeSync& ps) {
    // 26 monitors x 4 LBW writes x 12B = 1,248 bytes in CCB (paid ONCE per Device lifetime).
    // Caller must have already ensured >= 2048 B of free CCB space.
    auto cfg_one = [&](const detail::MonRef& mon, uint64_t fence3_addr) {
      const uint64_t sm = mon.sm_base;
      const uint32_t m = mon.mon_idx;
      push_lbw_write(detail::sm_mon_cfg(sm, m),
                     detail::encode_mon_config(ps.pipe_sobs.so_idx, /*wr_num_m1=*/0u,
                                               /*is_long=*/false));
      push_lbw_write(detail::sm_mon_addrh(sm, m),
                     static_cast<uint32_t>(fence3_addr >> 32));
      push_lbw_write(detail::sm_mon_addrl(sm, m),
                     static_cast<uint32_t>(fence3_addr & 0xFFFFFFFFull));
      push_lbw_write(detail::sm_mon_data(sm, m), 1u);
    };
    for (uint32_t c = 0u; c < detail::kStaticNumTpcCores; ++c) {
      cfg_one(ps.tpc_mons[c], detail::tpc_static_fence3_addr(c));
    }
    for (uint32_t m = 0u; m < detail::kStaticNumMmeCores; ++m) {
      cfg_one(ps.mme_mons[m], detail::mme_static_fence3_addr(m));
    }
  }

  void dispatch_static_pred_seg(const StaticPredSegment& seg,
                                std::shared_ptr<GraphExec::Impl> keep_graph,
                                std::shared_ptr<TpcCodeAlloc> single_kernel_ref,
                                std::vector<std::shared_ptr<TpcCodeAlloc>> extra_kernel_refs,
                                bool do_submit,
                                void (*flush_cb)(void*) = nullptr,
                                void* flush_ctx = nullptr,
                                int32_t graph_step_idx = -1,
                                int32_t* out_submit_idx = nullptr,
                                const char* graph_step_label = nullptr) {
    if (seg.sub_segs.empty()) return;
    const detail::SobRef done_sob = dev.impl().static_seg_done_sob();
    const detail::MonRef done_mon = ensure_gp_mon_d0();
    const Device::Impl::StaticPipeSync* pipe_sync = nullptr;
    for (const auto& sub : seg.sub_segs) {
      if (sub.num_pipe_sobs_used > 0u) {
        pipe_sync = &dev.impl().static_pipe_sync();
        break;
      }
    }

    // Hardware barrier against any prior in-flight Dynamic-WD Compute work on this stream
    // before issuing Static-CQ programs (e.g. pred-line producer -> consumer, or Pass-2
    // profiler EDMA snapshots between multi-epoch sub-segments).
    bool need_dyn_barrier = (expected_target > completed_target);

    struct alignas(4) UpdateBase1Cmd {
      sched_arc_cmd_update_recipe_base_v2_t hdr;
      uint64_t addr0;
    } __attribute__((packed));
    static_assert(sizeof(UpdateBase1Cmd) == 16u, "Unexpected UpdateBase1Cmd size");

    auto push_update_base = [&](uint8_t engine_group, uint64_t code_dev_addr) {
      UpdateBase1Cmd upd{};
      std::memset(&upd, 0, sizeof(upd));
      upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
      upd.hdr.num_recipe_addrs = 1u;
      upd.hdr.num_engine_group_type = 1u;
      upd.hdr.recipe_base_index0 = 0u;
      upd.hdr.engine_group_type[0] = engine_group;
      upd.addr0 = code_dev_addr;
      push_cmd(&upd, sizeof(upd));
    };

    auto push_dispatch_chunk = [&](uint8_t engine_group, uint32_t meta_core_addr,
                                   bool single_static, uint16_t stat_eng_off) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      std::memset(&disp, 0, sizeof(disp));
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = Device::Impl::StaticCqResource::kCmptStreamIndex;
      disp.use_gc_nop = 0u;
      disp.engine_group_type = engine_group;
      disp.single_static_chunk = single_static ? 1u : 0u;
      disp.single_dynamic_chunk = 1u;
      disp.static_ecb_list_offset = 1u;
      disp.static_ecb_list_eng_offset = stat_eng_off;
      disp.dynamic_ecb_list_addr_256 = meta_core_addr >> 8;
      push_cmd(&disp, sizeof(disp));
    };

    const size_t n_sub = seg.sub_segs.size();
    const bool capture_preds = (profiler != nullptr && profiler->is_enabled());
    const GraphExec::Impl* graph_raw = keep_graph.get();
    const auto& scq = dev.impl().static_cq;
    if (scq.active_compute_streams.load(std::memory_order_acquire) > 1u) {
      (void)ensure_long_mon();
    }
    for (size_t si = 0u; si < n_sub; ++si) {
      const auto& sub = seg.sub_segs[si];
      const bool is_last = (si + 1u == n_sub);
      if (sub.chunks.empty()) continue;

      if (need_dyn_barrier) {
        ensure_ccb_space(512u, flush_cb, flush_ctx);
        CcbTxGuard tx(*this);
        emit_wait_long_so(current_long_so(), hw_wait_fence_id, /*do_submit=*/false);
        tx.commit();
        need_dyn_barrier = false;
      }

      const bool tpc_code_on_ring = sub.has_tpc && !sub.tpc_code_cpu.empty();
      const bool mme_code_on_ring = sub.has_mme && !sub.mme_code_cpu.empty();

      size_t ring_need = 0u;
      std::vector<size_t> tpc_meta_offs(sub.chunks.size(), 0u);
      std::vector<size_t> mme_meta_offs(sub.chunks.size(), 0u);
      for (size_t c = 0u; c < sub.chunks.size(); ++c) {
        if (sub.chunks[c].has_tpc && !sub.chunks[c].tpc_meta_buf) {
          tpc_meta_offs[c] = ring_need;
          ring_need += sub.chunks[c].tpc_meta_cpu.size();
        }
        if (sub.chunks[c].has_mme && !sub.chunks[c].mme_meta_buf) {
          mme_meta_offs[c] = ring_need;
          ring_need += sub.chunks[c].mme_meta_cpu.size();
        }
      }
      size_t tpc_code_off = 0u, mme_code_off = 0u;
      if (tpc_code_on_ring) {
        tpc_code_off = ring_need;
        ring_need += align_up(std::max<size_t>(sub.tpc_code_cpu.size(), 256u), 256u);
      }
      if (mme_code_on_ring) {
        mme_code_off = ring_need;
        ring_need += align_up(std::max<size_t>(sub.mme_code_cpu.size(), 256u), 256u);
      }
      // Reserve host ring & CCB strictly BEFORE acquiring `scq.mu` so no blocking
      // hardware wait can ever run while holding the cross-stream Static-CQ mutex.
      size_t host_lo = 0u, host_hi = 0u;
      if (ring_need > 0u) {
        std::tie(host_lo, host_hi) = reserve_ring_slice(ring_need, flush_cb, flush_ctx);
        auto* dst = static_cast<uint8_t*>(ring_buf.host_ptr) + host_lo;
        for (size_t c = 0u; c < sub.chunks.size(); ++c) {
          if (sub.chunks[c].has_tpc && !sub.chunks[c].tpc_meta_buf) {
            std::memcpy(dst + tpc_meta_offs[c], sub.chunks[c].tpc_meta_cpu.data(),
                        sub.chunks[c].tpc_meta_cpu.size());
          }
          if (sub.chunks[c].has_mme && !sub.chunks[c].mme_meta_buf) {
            std::memcpy(dst + mme_meta_offs[c], sub.chunks[c].mme_meta_cpu.data(),
                        sub.chunks[c].mme_meta_cpu.size());
          }
        }
        if (tpc_code_on_ring) {
          std::memcpy(dst + tpc_code_off, sub.tpc_code_cpu.data(), sub.tpc_code_cpu.size());
        }
        if (mme_code_on_ring) {
          std::memcpy(dst + mme_code_off, sub.mme_code_cpu.data(), sub.mme_code_cpu.size());
        }
        detail::flush_host_dma_if_remote_numa(dst, ring_need, dev.props().numa_node);
        std::atomic_thread_fence(std::memory_order_release);
      }

      // Validate 4 GiB code windows before entering the arbiter or advancing CCB PI.
      uint64_t tpc_code_va = 0ull;
      uint64_t mme_code_va = 0ull;
      if (sub.has_tpc) {
        tpc_code_va = tpc_code_on_ring ? (ring_buf.dev_addr + host_lo + tpc_code_off)
                                       : sub.tpc_code_buf.dev_addr;
        const size_t code_sz = tpc_code_on_ring ? sub.tpc_code_cpu.size() : sub.tpc_code_buf.size;
        detail::require_same_4g_window(tpc_code_va, code_sz,
                                       "Stream::dispatch_static_pred_seg(tpc_code)");
      }
      if (sub.has_mme) {
        mme_code_va = mme_code_on_ring ? (ring_buf.dev_addr + host_lo + mme_code_off)
                                       : sub.mme_code_buf.dev_addr;
        const size_t code_sz = mme_code_on_ring ? sub.mme_code_cpu.size() : sub.mme_code_buf.size;
        detail::require_same_4g_window(mme_code_va, code_sz,
                                       "Stream::dispatch_static_pred_seg(mme_code)");
      }

      // Include headroom for optional 2048 B one-time monitor config + 512 B cross-stream
      // Long-SO wait + 512 B trailing empty barrier so encoding inside `scq.mu` never blocks.
      const size_t need_ccb_sz = compute_static_pred_subseg_ccb_need(sub);
      detail::validate_ccb_request_size(need_ccb_sz, ccb_size,
                                        "Stream::dispatch_static_pred_seg");
      ensure_ccb_space(static_cast<uint32_t>(need_ccb_sz), flush_cb, flush_ctx);
      if (scq.active_compute_streams.load(std::memory_order_acquire) > 1u) {
        (void)ensure_long_mon();
        (void)dev.impl().sync_pool().wa_sob_addr();
      }

      const bool need_snap = capture_preds && !sub.pred_snap_ranges.empty();
      uint64_t target = 0u;
      bool submit_via_cb = false;
      uint64_t sub_pre_ns = 0ull;
      InflightTicket sub_ticket =
          is_last
              ? InflightTicket{host_lo, host_hi, 0u, 0u, 0u, pi, pi,
                               std::move(keep_graph), std::move(single_kernel_ref),
                               std::move(extra_kernel_refs)}
              : InflightTicket{host_lo, host_hi, 0u, 0u, 0u, pi, pi,
                               keep_graph, single_kernel_ref, extra_kernel_refs};
      {
        PendingTicketGuard tguard(*this, std::move(sub_ticket));
        ScqLockGuard scq_lk(*this);
        detail::LongSoRef prev_lso{};
        const bool switched = scq.arbiter.begin_epoch(owned_slot, prev_lso);
        bool arbiter_published = false;
        bool configured_mons = false;
        const uint64_t pre_arb_epoch = submit_epoch;
        struct ArbiterPublishGuard {
          Impl& s;
          const decltype(scq)& res;
          uint64_t saved_epoch;
          bool& published;
          bool& cfg_mons;
          ~ArbiterPublishGuard() noexcept {
            if (!published && !s.stream_faulted && s.submit_epoch != saved_epoch) {
              res.arbiter.publish_epoch(s.owned_slot, s.current_long_so(), cfg_mons);
              published = true;
            }
          }
        } arb_guard{*this, scq, pre_arb_epoch, arbiter_published, configured_mons};
        CcbTxGuard tx(*this);

        // 0. If the previous Static-CQ epoch ran on a different Compute stream, order
        //    this epoch strictly after it on-device (zero host blocking).
        if (switched) {
          emit_wait_long_so(prev_lso, hw_wait_fence_id, /*do_submit=*/false);
        }

        if (sub.num_pipe_sobs_used > 0u && !scq.arbiter.pipe_mons_configured()) {
          emit_static_pipe_mons_config(*pipe_sync);
          configured_mons = true;
        }

        // 1. Reset any inline pipe SOBs used by this epoch, plus seg_done_sob, and arm done_mon.
        if (sub.num_pipe_sobs_used > 0u) {
          for (uint32_t s = 0u; s < sub.num_pipe_sobs_used; ++s) {
            push_lbw_write(pipe_sync->pipe_sobs.mmio_addr(s),
                           detail::encode_sob_set(0u, /*is_long=*/false));
          }
        }
        push_lbw_write(done_sob.mmio_addr(), detail::encode_sob_set(0u, /*is_long=*/false));
        const uint64_t sm = done_mon.sm_base;
        const uint32_t m = done_mon.mon_idx;
        push_lbw_write(detail::sm_mon_cfg(sm, m),
                       detail::encode_mon_config(done_sob.so_idx, /*wr_num_m1=*/0u, /*is_long=*/false));
        push_lbw_write(detail::sm_mon_addrh(sm, m),
                       static_cast<uint32_t>(dccm_msg_q_addr >> 32));
        push_lbw_write(detail::sm_mon_addrl(sm, m),
                       static_cast<uint32_t>(dccm_msg_q_addr & 0xFFFFFFFFull));
        push_lbw_write(detail::sm_mon_data(sm, m),
                       detail::encode_fence_update_payload(hw_wait_fence_id));
        push_lbw_write(detail::sm_mon_arm(sm, m),
                       detail::encode_mon_arm_ge(done_sob.so_idx, sub.expected_signals));
        if (owned_slot >= 0) {
          auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
          if (pq.hw_gp_mon_last_sm == done_mon.sm_idx && pq.hw_gp_mon_last_idx == m) {
            pq.hw_gp_mon_last_sm = UINT32_MAX;
            pq.hw_gp_mon_last_idx = UINT32_MAX;
          }
        }

        // 2. Program base[0] ONCE per group for this epoch, then queue all pipelined chunks
        //    back-to-back into Static-CQ with ZERO Scheduler ARC stalls between chunks.
        if (sub.has_tpc) {
          push_update_base(SCAL_TPC_COMPUTE_GROUP, tpc_code_va);
        }
        if (sub.has_mme) {
          push_update_base(SCAL_MME_COMPUTE_GROUP, mme_code_va);
        }
        for (size_t c = 0u; c < sub.chunks.size(); ++c) {
          const auto& ch = sub.chunks[c];
          if (ch.has_tpc) {
            const uint32_t meta_ca =
                !ch.tpc_meta_buf
                    ? static_cast<uint32_t>(ring_buf.core_addr + host_lo + tpc_meta_offs[c])
                    : ch.tpc_meta_buf.core_addr;
            push_dispatch_chunk(SCAL_TPC_COMPUTE_GROUP, meta_ca,
                                ch.tpc_single_static_chunk, ch.tpc_stat_eng_offset_chunks);
          }
          if (ch.has_mme) {
            const uint32_t meta_ca =
                !ch.mme_meta_buf
                    ? static_cast<uint32_t>(ring_buf.core_addr + host_lo + mme_meta_offs[c])
                    : ch.mme_meta_buf.core_addr;
            push_dispatch_chunk(SCAL_MME_COMPUTE_GROUP, meta_ca,
                                ch.mme_single_static_chunk, ch.mme_stat_eng_offset_chunks);
          }
        }

        // 3. ONE hardware FENCE_WAIT at the end of the entire epoch, followed by a
        //    completion barrier so both CCB reclaim and cross-stream arbitration have
        //    a concrete, monotonic Long SO target for every non-empty epoch.
        push_fence_wait(hw_wait_fence_id, 1u);
        const bool multi_compute =
            switched || (scq.active_compute_streams.load(std::memory_order_acquire) > 1u);
        // Prefix-closed visibility (P0-4 / P1-G5): submit immediately when requested, when
        // multiple Compute streams share `scq.arbiter`, or when Pass-2 predicate snapshot
        // EDMA immediately follows. Otherwise honor `do_submit=false` for wave batching.
        const bool must_submit_now = do_submit || multi_compute || need_snap;
        submit_via_cb = multi_compute && !do_submit && (flush_cb != nullptr);
        // Structurally non-blocking: CCB space (including 512 B barrier) was reserved above.
        target = emit_empty_barrier_prereserved(/*do_submit=*/false, /*set_ctr_now=*/false);
        tguard.finalize_fields(target, pi);
        const uint64_t pre_ns = (profiler != nullptr) ? detail::monotonic_now_ns() : 0ull;
        if (must_submit_now) {
          submit();
        }
        tx.commit();
        tguard.commit(target, pi);
        scq.arbiter.publish_epoch(owned_slot, current_long_so(), configured_mons);
        arbiter_published = true;
        if (profiler != nullptr) {
          sub_pre_ns = pre_ns;
        }
      }
      if (submit_via_cb) {
        flush_cb(flush_ctx);
      }
      int32_t sub_sidx = -1;
      if (profiler != nullptr) {
        const detail::HwWorkMetrics resolved =
            (graph_raw != nullptr && !sub.patched_work.empty())
                ? detail::resolve_graph_work(sub.work, sub.patched_work, graph_raw->patch_bases,
                                             dev.props().sram_base, dev.props().sram_size)
                : sub.work;
        sub_sidx = profiler->on_hw_submit(
            target, sub.num_mme_ops, sub.num_tpc_ops, /*num_edma_ops=*/0u,
            /*is_comm=*/false, 0u, graph_step_idx, submitted_expected_target,
            &resolved, false, -1, 0ull,
            /*is_profiler_overhead=*/false, sub_pre_ns, graph_step_label);
        if (out_submit_idx != nullptr) *out_submit_idx = sub_sidx;
      }
      if (need_snap) {
        // Pass-2 instrumented predicate snapshot: copy live 256B predicate lines via EDMA
        // before the next segment/step can reuse SRAM; billed as `is_profiler_overhead`.
        std::vector<bool> range_ok(sub.pred_snap_ranges.size(), false);
        std::vector<uint32_t> range_base(sub.pred_snap_ranges.size(), 0u);
        bool submitted_after_snap = false;
        bool any_snap_dispatched = false;
        const uint64_t snap_pre_ns = detail::monotonic_now_ns();
        for (size_t ri = 0u; ri < sub.pred_snap_ranges.size(); ++ri) {
          const auto& rng = sub.pred_snap_ranges[ri];
          uint64_t src_va = rng.base_line.addr;
          const size_t snap_bytes =
              static_cast<size_t>(rng.num_lines) * detail::kPredicateLineBytes;
          if (rng.num_lines == 0u ||
              rng.num_lines > (std::numeric_limits<size_t>::max() / detail::kPredicateLineBytes)) {
            continue;
          }
          if (rng.base_line.is_patched()) {
            if (!graph_raw ||
                rng.base_line.patch_id >= graph_raw->patch_bases.size()) {
              continue;
            }
            const uint64_t pbase = graph_raw->patch_bases[rng.base_line.patch_id];
            if (pbase == 0ull) continue;
            try {
              src_va = detail::apply_signed_offset(pbase, rng.base_line.patch_offset);
            } catch (...) {
              continue;
            }
          }
          if (src_va == 0ull ||
              src_va > std::numeric_limits<uint64_t>::max() - (snap_bytes - 1u)) {
            continue;
          }
          // Gaudi2 Compute EDMA cannot read Host PMMU PCIe addresses (0xfff0_...);
          // skip snapshot so these predicated MME ops stay honestly marked unknown.
          if (detail::range_touches_host_pmmu(src_va, src_va + (snap_bytes - 1u))) {
            continue;
          }
          uint64_t dst_va = 0ull;
          uint32_t base_idx = 0u;
          if (!profiler->alloc_pred_snap_lines(rng.num_lines, dst_va, base_idx)) {
            continue;
          }
          range_ok[ri] = true;
          range_base[ri] = base_idx;
          const bool is_last_rng = (ri + 1u == sub.pred_snap_ranges.size());
          const bool snap_submit = is_last && do_submit && is_last_rng;
          try {
            const PackedGraph snap_pg = pack_single_edma_copy(
                AddrRef(dst_va), AddrRef(src_va), snap_bytes,
                dev.props().sram_base, dev.props().sram_size);
            dispatch_eager_packed(snap_pg, {}, {}, snap_submit,
                                  /*notify_profiler=*/false, flush_cb, flush_ctx);
            any_snap_dispatched = true;
            if (snap_submit) submitted_after_snap = true;
          } catch (...) {
            range_ok[ri] = false;
            if (dev.is_faulted()) throw;
          }
        }
        if (is_last && do_submit && !submitted_after_snap && pi != submitted_pi) {
          submit();
        }
        if (any_snap_dispatched) {
          need_dyn_barrier = true;
          (void)profiler->on_hw_submit(
              expected_target, 0u, 0u, 0u, /*is_comm=*/false, 0u,
              /*graph_step_idx=*/-1, submitted_expected_target,
              nullptr, false, -1, 0ull,
              /*is_profiler_overhead=*/true, snap_pre_ns);
        }
        if (sub_sidx >= 0) {
          std::vector<detail::PredMmeSnapRef> sub_pred_refs;
          const auto* pb = graph_raw ? &graph_raw->patch_bases : nullptr;
          const uint64_t sb = dev.props().sram_base;
          const uint64_t ss = dev.props().sram_size;
          for (const auto& rec : sub.pred_mme_ops) {
            if (rec.range_idx < range_ok.size() && range_ok[rec.range_idx]) {
              uint64_t mme_hbm = 0ull;
              if (rec.hbm_valid) {
                if (!detail::is_sram_ref_resolved(rec.addr_a, pb, sb, ss)) mme_hbm += rec.a_bytes;
                if (!detail::is_sram_ref_resolved(rec.addr_b, pb, sb, ss)) mme_hbm += rec.b_bytes;
                if (!detail::is_sram_ref_resolved(rec.addr_c, pb, sb, ss)) mme_hbm += rec.c_bytes;
              }
              sub_pred_refs.push_back(detail::PredMmeSnapRef{
                  range_base[rec.range_idx] + rec.line_off,
                  rec.pred_id,
                  rec.bf16_flops,
                  rec.fp16_flops,
                  rec.fp8_flops,
                  mme_hbm,
                  rec.hbm_valid});
            }
          }
          if (!sub_pred_refs.empty()) {
            profiler->attach_pred_mme_records(sub_sidx, std::move(sub_pred_refs));
          }
        }
      }
    }
  }

  Graph& require_eager_batch_graph() {
    if (eager_batch_aborted) {
      throw std::logic_error(
          "Cannot enqueue op into an eager batch aborted by an inner abort_eager_batch()");
    }
    if (!eager_batch_graph) eager_batch_graph = std::make_unique<Graph>();
    return *eager_batch_graph;
  }

  void flush_eager_batch() {
    if (eager_batch_aborted) {
      eager_batch_graph.reset();
      throw std::runtime_error(
          "Eager batch was aborted by an inner abort_eager_batch() and cannot be flushed");
    }
    if (!eager_batch_graph || !GraphInternalAccess::has_ops(*eager_batch_graph)) {
      return;
    }
    struct ResetOnThrow {
      std::unique_ptr<Graph>& g;
      bool ok = false;
      ~ResetOnThrow() noexcept {
        if (!ok) g.reset();
      }
    } reset_guard{eager_batch_graph};
    PackedEagerBatch batch = GraphInternalAccess::pack_for_eager_dispatch(
        *eager_batch_graph, dev);
    reset_guard.ok = true;
    // Pre-validate ALL ring and CCB footprints (Static-CQ AND Dynamic-WD eager segments)
    // before dispatching segment 0 so oversized batches fail atomically (S9).
    for (const auto& seg : batch.segments) {
      if (seg.is_static_pred) {
        for (const auto& sub : seg.static_pred.sub_segs) {
          if (compute_static_pred_subseg_ring_need(sub) > kStreamRingBytes) {
            throw std::runtime_error(
                "Static-CQ payload exceeds 16 MiB Stream host_shared ring buffer");
          }
          detail::validate_ccb_request_size(
              compute_static_pred_subseg_ccb_need(sub), ccb_size,
              "Stream::flush_eager_batch(StaticPredCompute)");
        }
      } else {
        const auto& packed = seg.compute;
        const std::array<bool, detail::kNumEngineBlobDomains> active = {
            packed.has_mme, packed.has_tpc, packed.has_edma};
        size_t total = 0u;
        for (size_t e = 0u; e < detail::kNumEngineBlobDomains; ++e) {
          if (!active[e]) continue;
          total += align_up(std::max<size_t>(packed.blobs[e].immutable.size(), 256u), 256u);
        }
        total += align_up(std::max<size_t>(packed.dynamic_wds.size(), 256u), 256u);
        total += align_up(packed.ecb.size(), 256u);
        const size_t limit = packed.has_edma ? kStreamHbmRingBytes : kStreamRingBytes;
        if (total > limit) {
          throw std::runtime_error(
              packed.has_edma
                  ? "Eager payload exceeds 4 MiB Stream hbm_shared ring buffer"
                  : "Eager payload exceeds 16 MiB Stream host_shared ring buffer");
        }
      }
    }
    const size_t n_seg = batch.segments.size();
    for (size_t i = 0u; i < n_seg; ++i) {
      const bool is_last = (i + 1u == n_seg);
      std::shared_ptr<TpcCodeAlloc> first;
      std::vector<std::shared_ptr<TpcCodeAlloc>> extras;
      if (is_last) {
        if (!batch.kernel_refs.empty()) {
          first = std::move(batch.kernel_refs.back());
          batch.kernel_refs.pop_back();
        }
        extras = std::move(batch.kernel_refs);
      } else {
        extras = batch.kernel_refs;
      }
      if (batch.segments[i].is_static_pred) {
        dispatch_static_pred_seg(batch.segments[i].static_pred, {},
                                 std::move(first), std::move(extras), /*do_submit=*/true);
      } else {
        dispatch_eager_packed(batch.segments[i].compute, std::move(first), std::move(extras));
      }
    }
  }

  uint64_t submit_pdma(uint64_t src_addr, uint64_t dst_addr, size_t bytes,
                       sched_arc_pdma_dir_t dir, uint8_t engine_group,
                       bool is_memset) {
    if (bytes > UINT32_MAX) {
      throw std::invalid_argument("Single PDMA transfer exceeds 4 GiB limit");
    }
    struct alignas(4) SinglePdmaCmd {
      sched_arc_cmd_pdma_batch_transfer_t hdr;
      sched_arc_pdma_commands_params_t param;
    } __attribute__((packed));
    static_assert(sizeof(SinglePdmaCmd) == 36, "Unexpected PDMA command size");

    SinglePdmaCmd cmd{};
    cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    cmd.hdr.engine_group_type = engine_group;
    cmd.hdr.watch_dog_sig_value = 1;
    cmd.hdr.signal_to_cg = 1;
    cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(dir) & 0x3u;
    cmd.hdr.batch_count = 1;
    cmd.hdr.memset = is_memset ? 1u : 0u;
    cmd.hdr.pay_addr = cg_info.index_in_scheduler;

    cmd.param.transfer_size = static_cast<uint32_t>(bytes);
    cmd.param.src_addr = src_addr;
    cmd.param.dst_addr = dst_addr;

    require_healthy("Stream::submit_pdma");
    drain_for_cg_cap(1u);
    ensure_ccb_space(512u);
    const uint32_t ccb_pi_start = pi;
    PendingTicketGuard tguard(
        *this, InflightTicket{0u, 0u, 0u, 0u, 0u, ccb_pi_start, ccb_pi_start, {}, {}, {}});
    CcbTxGuard tx(*this);
    push_cmd(&cmd, sizeof(cmd));
    const uint64_t target = bump_target(1, /*set_ctr_now=*/false);
    tguard.finalize_fields(target, pi);
    submit();
    tx.commit();
    tguard.commit(target, pi);
    return target;
  }

  uint64_t submit_pdma_batch(const Stream::PdmaCopyDesc* descs, size_t count,
                             sched_arc_pdma_dir_t dir, uint8_t engine_group) {
    require_healthy("Stream::submit_pdma_batch");
    // Validate all non-zero descriptors up front before encoding any command.
    constexpr size_t kStackLive = 16u;
    Stream::PdmaCopyDesc stack_live[kStackLive];
    std::vector<Stream::PdmaCopyDesc> heap_live;
    if (count > kStackLive) heap_live.reserve(count);
    size_t live_n = 0u;
    for (size_t i = 0; i < count; ++i) {
      if (descs[i].bytes == 0u) continue;
      detail::validate_dma_range(descs[i].src_addr, descs[i].bytes, "Stream::copy_*_batch(src)");
      detail::validate_dma_range(descs[i].dst_addr, descs[i].bytes, "Stream::copy_*_batch(dst)");
      if (count > kStackLive) {
        heap_live.push_back(descs[i]);
      } else {
        stack_live[live_n] = descs[i];
      }
      ++live_n;
    }
    if (live_n == 0u) return expected_target;
    const Stream::PdmaCopyDesc* live_ptr = (count > kStackLive) ? heap_live.data() : stack_live;

    // sched_arc_cmd_pdma_batch_transfer_t::batch_count is a 3-bit field (max 7),
    // and 16 + 7 * 20 = 156 bytes fits within one 256-byte CCB chunk.
    constexpr size_t kMaxBatchPerCmd = detail::kPdmaMaxDescsPerPacket;
    struct alignas(4) BatchCmdBuf {
      sched_arc_cmd_pdma_batch_transfer_t hdr;
      sched_arc_pdma_commands_params_t params[kMaxBatchPerCmd];
    } __attribute__((packed));
    static_assert(sizeof(BatchCmdBuf) == 16u + kMaxBatchPerCmd * 20u,
                  "Unexpected BatchCmdBuf size");

    const size_t max_descs_per_submit =
        detail::compute_pdma_batch_max_descs(ccb_size, cmd_align, sizeof(BatchCmdBuf));
    uint64_t last_target = expected_target;
    for (size_t chunk_off = 0u; chunk_off < live_n; chunk_off += max_descs_per_submit) {
      const size_t chunk_end = std::min(live_n, chunk_off + max_descs_per_submit);
      const size_t chunk_n = chunk_end - chunk_off;
      const size_t num_pkts = (chunk_n + kMaxBatchPerCmd - 1u) / kMaxBatchPerCmd;
      const size_t pkts_per_chunk =
          std::max<size_t>(1u, static_cast<size_t>(cmd_align) / sizeof(BatchCmdBuf));
      const size_t num_chunks = (num_pkts + pkts_per_chunk - 1u) / pkts_per_chunk;
      const uint32_t need_ccb =
          static_cast<uint32_t>((num_chunks + 1u) * static_cast<size_t>(cmd_align) + 256u);
      drain_for_cg_cap(1u);
      ensure_ccb_space(need_ccb);
      const uint32_t ccb_pi_start = pi;
      PendingTicketGuard tguard(
          *this, InflightTicket{0u, 0u, 0u, 0u, 0u, ccb_pi_start, ccb_pi_start, {}, {}, {}});
      CcbTxGuard tx(*this);
      for (size_t off = chunk_off; off < chunk_end; off += kMaxBatchPerCmd) {
        const size_t n = std::min(kMaxBatchPerCmd, chunk_end - off);
        const bool is_last = (off + n == chunk_end);
        BatchCmdBuf cmd{};
        cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        cmd.hdr.engine_group_type = engine_group;
        cmd.hdr.watch_dog_sig_value = 1;
        cmd.hdr.signal_to_cg = is_last ? 1u : 0u;
        cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(dir) & 0x3u;
        cmd.hdr.batch_count = static_cast<uint32_t>(n);
        cmd.hdr.memset = 0u;
        cmd.hdr.pay_addr = is_last ? cg_info.index_in_scheduler : 0u;
        for (size_t j = 0; j < n; ++j) {
          cmd.params[j].transfer_size = live_ptr[off + j].bytes;
          cmd.params[j].src_addr = live_ptr[off + j].src_addr;
          cmd.params[j].dst_addr = live_ptr[off + j].dst_addr;
        }
        const size_t cmd_bytes =
            sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
            n * sizeof(sched_arc_pdma_commands_params_t);
        push_cmd(&cmd, cmd_bytes);
      }
      last_target = bump_target(1, /*set_ctr_now=*/false);
      tguard.finalize_fields(last_target, pi);
      submit();
      tx.commit();
      tguard.commit(last_target, pi);
    }
    return last_target;
  }
};

namespace {

struct SlotLease {
  const Device* dev = nullptr;
  int slot = -1;
  uint64_t token = 0;
  ~SlotLease() noexcept {
    if (dev && slot >= 0) {
      (void)dev->impl().release_stream_slot(slot, token);
    }
  }
  std::pair<int, uint64_t> transfer() noexcept {
    dev = nullptr;
    return {std::exchange(slot, -1), std::exchange(token, 0u)};
  }
};

std::shared_ptr<Stream::Impl> create_stream_impl(const Device& dev,
                                                 StreamKind kind,
                                                 uint32_t index,
                                                 bool allow_internal,
                                                 SlotLease* preacquired_lease = nullptr,
                                                 bool track_external = true) {
  int slot = -1;
  std::string stream_name, cg_name;
  resolve_stream_slot_and_names(kind, index, allow_internal, slot, stream_name,
                                cg_name);

  detail::DeviceLease lease(
      dev.impl().lifetime,
      track_external ? detail::DeviceResourceKind::Stream
                     : detail::DeviceResourceKind::ActiveOp,
      "Stream::create");
  auto impl = std::make_shared<Stream::Impl>(dev, kind, index);
  if (track_external) {
    impl->external_lease = std::move(lease);
  }
  if (preacquired_lease != nullptr) {
    const auto [ps, pt] = preacquired_lease->transfer();
    impl->owned_slot = ps;
    impl->owned_slot_token = pt;
  } else {
    impl->owned_slot_token = dev.impl().acquire_stream_slot(slot, stream_name.c_str());
    impl->owned_slot = slot;
  }
  if (kind == StreamKind::Compute) {
    std::lock_guard<std::mutex> scq_lk(dev.impl().static_cq.mu);
    dev.impl().static_cq.active_compute_streams.fetch_add(1u, std::memory_order_acq_rel);
    impl->compute_stream_counted = true;
  }
  impl->queue_name = stream_name;

  auto& pq = dev.impl().physical_queues[static_cast<size_t>(slot)];
  if (!pq.initialized) {
    int rc = scal_get_stream_handle_by_name(dev.impl().scal, stream_name.c_str(),
                                            &pq.stream);
    if (rc != SCAL_SUCCESS || !pq.stream) {
      throw_rc(("scal_get_stream_handle_by_name(" + stream_name + ")").c_str(), rc);
    }

    if (kind == StreamKind::Comm) {
      pq.cg = nullptr;
      pq.ccb_size = kComputeCcbBytes;  // 1 MiB host_shared CCB for scaleout_send ARC
      pq.nop_opcode = SCHED_SCALEOUT_SEND_ARC_CMD_NOP;
      // Disjoint 8-fence hardware block per Comm stream: [64..71], [72..79], ..., [120..127]
      pq.hw_wait_fence_id = 64u + index * 8u;
    } else {
      if (kind == StreamKind::Compute || (kind == StreamKind::DmaH2D && index == 2u)) {
        pq.ccb_size = kComputeCcbBytes;  // 1 MiB host_shared CCB for deep multi-layer graphs / profiler observer
      }
      pq.nop_opcode = SCHED_COMPUTE_ARC_CMD_NOP;
      pq.hw_wait_fence_id = (slot == 14) ? 38u : (32u + static_cast<uint32_t>(slot));
      rc = scal_get_completion_group_handle_by_name(dev.impl().scal, cg_name.c_str(),
                                                    &pq.cg);
      if (rc != SCAL_SUCCESS || !pq.cg) {
        throw_rc(("scal_get_completion_group_handle_by_name(" + cg_name + ")").c_str(), rc);
      }

      rc = scal_completion_group_get_infoV3(pq.cg, &pq.cg_info);
      if (rc != SCAL_SUCCESS) {
        throw_rc("scal_completion_group_get_infoV3", rc);
      }
    }

    if (!pq.ccb_buf) {
      Buffer ccb = dev.impl().alloc_host_shared(pq.ccb_size, 4096, /*track_external=*/false);
      std::memset(ccb.host_ptr, 0, pq.ccb_size);
      rc = scal_stream_set_commands_buffer(pq.stream, BufferAccess::raw(ccb));
      if (rc != SCAL_SUCCESS) {
        throw_rc("scal_stream_set_commands_buffer", rc);
      }
      pq.ccb_host = static_cast<uint8_t*>(ccb.host_ptr);
      pq.ccb_buf = std::move(ccb);
    }

    if (kind != StreamKind::Comm) {
      rc = scal_stream_set_priority(pq.stream, SCAL_HIGH_PRIORITY_STREAM);
      if (rc != SCAL_SUCCESS) {
        throw_rc("scal_stream_set_priority", rc);
      }
    }

    rc = scal_stream_get_info(pq.stream, &pq.stream_info);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_stream_get_info", rc);
    }

    if (pq.stream_info.scheduler_handle) {
      struct {
        scal_control_core_infoV2_t info;
        char pad[128];
      } cc{};
      if (scal_control_core_get_infoV2(pq.stream_info.scheduler_handle, &cc.info) ==
          SCAL_SUCCESS) {
        pq.dccm_msg_q_addr = cc.info.dccm_message_queue_address;
      } else {
        scal_control_core_info_t c1{};
        if (scal_control_core_get_info(pq.stream_info.scheduler_handle, &c1) ==
            SCAL_SUCCESS) {
          pq.dccm_msg_q_addr = c1.dccm_message_queue_address;
        }
      }
    }

    pq.pi = pq.stream_info.current_pi;
    pq.submitted_pi = pq.pi;
    pq.cmd_align =
        pq.stream_info.command_alignment ? pq.stream_info.command_alignment : 256u;
    pq.sub_align =
        pq.stream_info.submission_alignment ? pq.stream_info.submission_alignment : 2u;
    if (!detail::is_power_of_two_u64(pq.ccb_size) ||
        !detail::is_power_of_two_u64(pq.cmd_align) ||
        !detail::is_power_of_two_u64(pq.sub_align) ||
        pq.sub_align > pq.ccb_size) {
      throw std::runtime_error(
          "create_stream_impl: CCB size, command alignment, and submission alignment must be valid powers of two");
    }

    if (kind == StreamKind::Comm) {
      auto& sp = dev.impl().sync_pool();
      pq.sm3_objs = sp.sm_objs_ptr(3u);
      if (!pq.sm3_objs) {
        throw std::runtime_error(
            "Comm stream requires userspace-mapped SM dcore 3 (scal_get_sm_info)");
      }
      pq.comm_long_so = sp.alloc_sob(detail::SyncDomain::LongDcore3, 8u);
      // Zero all 4 limbs of the 60-bit Long SO cleanly before use.
      for (uint32_t k = 1u; k < 4u; ++k) {
        scal_write_mapped_reg(&pq.sm3_objs[pq.comm_long_so.so_idx + k],
                              detail::encode_sob_set(0u, false));
      }
      scal_write_mapped_reg(&pq.sm3_objs[pq.comm_long_so.so_idx + 0u],
                            detail::encode_sob_set(0u, true));
      pq.expected_target = 0;
      pq.completed_target = 0;
    } else {
      uint64_t cur = 0;
      if (scal_completion_group_get_expected_ctr(pq.cg, &cur) == SCAL_SUCCESS) {
        pq.expected_target = cur;
      } else {
        pq.expected_target = pq.cg_info.current_value;
      }
      pq.completed_target = pq.cg_info.current_value;
    }
    pq.submitted_expected_target = pq.expected_target;
    pq.initialized = true;
  }

  impl->stream = pq.stream;
  impl->cg = pq.cg;
  impl->stream_info = pq.stream_info;
  impl->cg_info = pq.cg_info;
  impl->ccb_host = pq.ccb_host;
  impl->ccb_size = pq.ccb_size;
  impl->pi = pq.pi;
  impl->submitted_pi = pq.submitted_pi;
  impl->ccb_tail_pi = pq.submitted_pi;
  impl->cmd_align = pq.cmd_align;
  impl->sub_align = pq.sub_align;
  impl->expected_target = pq.expected_target;
  impl->submitted_expected_target = pq.submitted_expected_target;
  impl->submitted_expected_atomic.store(pq.submitted_expected_target, std::memory_order_release);
  impl->completed_target = pq.completed_target;
  if (impl->completion) {
    impl->completion->advance_completed(pq.completed_target);
  }
  impl->dccm_msg_q_addr = pq.dccm_msg_q_addr;
  impl->nop_opcode = pq.nop_opcode;
  impl->hw_wait_fence_id = pq.hw_wait_fence_id;
  impl->comm_long_so = pq.comm_long_so;
  impl->sm3_objs = pq.sm3_objs;

  // Prime fresh compute streams once with one empty barrier so B2B SO-set state is synchronized.
  if (kind == StreamKind::Compute && !pq.primed && impl->expected_target == 0) {
    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = impl->cg_info.index_in_scheduler;
    ab.target_value =
        dev.props().barrier_target_all + impl->cg_info.force_order_inc_value;
    ab.allocate_so_set = 0;
    ab.rel_so_set = 0;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    impl->push_cmd(&ab, sizeof(ab));

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    impl->push_cmd(&db, sizeof(db));

    const uint64_t prime_target = impl->bump_target(1);
    impl->submit();
    impl->wait_target(prime_target);
    pq.primed = true;
    pq.pi = impl->pi;
    pq.submitted_pi = impl->submitted_pi;
    pq.expected_target = impl->expected_target;
    pq.submitted_expected_target = impl->submitted_expected_target;
    pq.completed_target = impl->completed_target;
  }
  return impl;
}

Stream::Impl& require_live(const std::shared_ptr<Stream::Impl>& p) {
  if (!p) {
    throw std::logic_error("Operation on moved-from Stream");
  }
  return *p;
}

}  // namespace

Stream StreamInternalAccess::create_internal(const Device& dev, StreamKind kind,
                                             uint32_t index, bool track_external) {
  return Stream(create_stream_impl(dev, kind, index, /*allow_internal=*/true,
                                   /*preacquired_lease=*/nullptr, track_external));
}

Stream StreamInternalAccess::create_comm_stream(const Device& dev) {
  detail::DeviceLease op_guard(
      dev.impl().lifetime, detail::DeviceResourceKind::ActiveOp, "Stream::create_comm_stream");
  const auto [slot, token] = dev.impl().acquire_first_free_comm_slot();
  SlotLease lease{&dev, slot, token};
  const uint32_t comm_idx = static_cast<uint32_t>(slot - 6);
  // Single ownership transfer: if create_stream_impl throws before transfer(), `lease`
  // releases `slot` once; after transfer(), `~Stream::Impl()` releases (or faults) it once.
  // Track comm_stream externally so Device::close() cannot tear down Device::Impl while
  // a concurrent Event observer still holds `impl_.lock()` after Comm::Impl destructs.
  return Stream(create_stream_impl(dev, StreamKind::Comm, comm_idx,
                                   /*allow_internal=*/true, &lease,
                                   /*track_external=*/true));
}

const Device& StreamInternalAccess::device(const Stream& s) {
  return require_live(s.impl_).dev;
}

void StreamInternalAccess::emit_lbw_write(Stream& s, uint64_t mmio_addr, uint32_t data) {
  require_live(s.impl_).push_lbw_write(mmio_addr, data);
}

void StreamInternalAccess::emit_wait_long_so(Stream& s, const detail::LongSoRef& ref,
                                             uint32_t fence_id, bool submit_now) {
  auto& si = require_live(s.impl_);
  si.require_healthy("Stream::emit_wait_long_so");
  si.emit_wait_long_so(ref, fence_id, submit_now);
}

void StreamInternalAccess::emit_wait_gp_sob(Stream& s, const detail::SobRef& sob,
                                            const detail::MonRef& mon, uint16_t target,
                                            uint32_t fence_id, bool auto_dec,
                                            bool submit_now) {
  require_live(s.impl_).emit_wait_gp_sob(sob, mon, target, fence_id, auto_dec, submit_now);
}

void StreamInternalAccess::emit_reset_sob(Stream& s, const detail::SobRef& sob,
                                          uint16_t val, bool submit_now) {
  auto& si = require_live(s.impl_);
  si.push_lbw_write(sob.mmio_addr(), detail::encode_sob_set(val, false));
  if (submit_now) si.submit();
}

void StreamInternalAccess::submit_now(Stream& s) {
  require_live(s.impl_).submit();
}

bool StreamInternalAccess::submit_if_dirty(Stream& s) {
  return require_live(s.impl_).submit_if_dirty();
}

bool StreamInternalAccess::ccb_dirty(const Stream& s) noexcept {
  if (!s.impl_) return false;
  const auto& si = *s.impl_;
  return si.pi != si.submitted_pi ||
         (si.kind != StreamKind::Comm && si.expected_target != si.submitted_expected_target);
}

void StreamInternalAccess::ensure_ccb_space(Stream& s, uint32_t need_bytes) {
  require_live(s.impl_).ensure_ccb_space(need_bytes);
}

uint32_t StreamInternalAccess::ccb_pi(const Stream& s) {
  return require_live(s.impl_).pi;
}

uint32_t StreamInternalAccess::ccb_size(const Stream& s) {
  return require_live(s.impl_).ccb_size;
}

uint32_t StreamInternalAccess::ccb_used_from_tail(const Stream& s) noexcept {
  if (!s.impl_) return 0u;
  return static_cast<uint32_t>(s.impl_->pi - s.impl_->ccb_tail_pi);
}

std::vector<Event> StreamInternalAccess::snapshot_pending_waits(const Stream& s) {
  std::vector<Event> out;
  if (!s.impl_) return out;
  const auto& entries = s.impl_->pending_waits.entries();
  out.reserve(entries.size());
  for (const auto& e : entries) {
    out.push_back(e.ev);
  }
  return out;
}

void StreamInternalAccess::prune_and_advance_comm_ccb_tail(Stream& comm_stream) noexcept {
  if (!comm_stream.impl_ || comm_stream.impl_->kind != StreamKind::Comm) return;
  auto& si = *comm_stream.impl_;
  si.pending_waits.prune_completed(si.completed_target);
  si.pending_waits.prune_if([](const auto& entry) noexcept {
    const Event& e = entry.ev;
    if (!e.valid_ || e.target_ == 0u) return true;
    if (!e.completion_) return true;
    return e.completion_->completed_target.load(std::memory_order_acquire) >= e.target_ ||
           e.completion_->current_phase() == detail::StreamLifecyclePhase::Completed;
  });
  if (si.inflight_tickets.empty() && si.pending_waits.empty() &&
      si.completed_target >= si.expected_target && si.pi == si.submitted_pi) {
    si.ccb_tail_pi = si.submitted_pi;
  }
}

bool StreamInternalAccess::event_is_capture(const Event& ev) noexcept {
  return ev.valid_ && ev.capture_graph_id_ != 0u;
}

size_t StreamInternalAccess::event_wait_count(const Event& ev) noexcept {
  if (!ev.valid_ || ev.capture_graph_id_ != 0u) return 0u;
  size_t n = (ev.target_ != 0u) ? 1u : 0u;
  if (ev.extra_deps_) {
    for (const auto& dep : *ev.extra_deps_) {
      n += event_wait_count(dep);
    }
  }
  return n;
}

void StreamInternalAccess::resolve_event_for_comm_wait(const Event& ev, uint64_t comm_dev_uid) {
  if (!ev.valid_ || ev.capture_graph_id_ != 0u) return;
  if (ev.target_ != 0u) {
    if (ev.device_uid_ != comm_dev_uid) {
      ev.sync();
    } else if (ev.completion_ &&
               ev.completion_->completed_target.load(std::memory_order_acquire) < ev.target_) {
      const auto ph = ev.completion_->current_phase();
      if (ph == detail::StreamLifecyclePhase::Failed) {
        throw std::runtime_error(
            "Stream::wait() failed: producer Stream faulted or failed to drain");
      }
      if (ph == detail::StreamLifecyclePhase::Draining) {
        const auto term = ev.completion_->wait_terminal(10'000'000ULL);
        if (term == detail::StreamLifecyclePhase::Failed) {
          throw std::runtime_error(
              "Stream::wait() failed: producer Stream failed to drain during destruction");
        }
        if (term != detail::StreamLifecyclePhase::Completed) {
          throw std::runtime_error(
              "Stream::wait() timed out waiting for producer Stream to finish draining");
        }
      }
    }
  }
  if (ev.extra_deps_) {
    for (const auto& dep : *ev.extra_deps_) {
      resolve_event_for_comm_wait(dep, comm_dev_uid);
    }
  }
}

uint64_t StreamInternalAccess::bump_comm_target_and_signal(Stream& comm_stream, bool submit_now) {
  auto& si = require_live(comm_stream.impl_);
  if (si.kind != StreamKind::Comm) {
    throw std::logic_error("bump_comm_target_and_signal requires StreamKind::Comm");
  }
  si.require_healthy("Stream::bump_comm_target_and_signal");
  Stream::Impl::CcbTxGuard tx(si);
  si.push_lbw_write(si.comm_long_so.mmio_addr(), detail::encode_sob_add(1, /*is_long=*/true));
  ++si.expected_target;
  if (submit_now) {
    si.submit();
  }
  tx.commit();
  return si.expected_target;
}

void StreamInternalAccess::record_pending_wait(Stream& s, Event ev) {
  require_live(s.impl_).merge_pending_wait_flattened(ev);
}

Event StreamInternalAccess::record_no_flush(Stream& s) {
  auto& si = require_live(s.impl_);
  si.require_healthy("Stream::record");
  si.flush_eager_batch();
  const detail::LongSoRef lso = si.current_long_so();
  std::shared_ptr<std::vector<Event>> extra_deps;
  auto uncovered = si.pending_waits.uncovered_events();
  if (!uncovered.empty()) {
    extra_deps = std::make_shared<std::vector<Event>>(std::move(uncovered));
  }
  const uint64_t prof_tok =
      (si.kind == StreamKind::Comm) ? si.eager_prof_fork_token.load(std::memory_order_acquire)
                                    : 0ull;
  const uint64_t prof_bytes =
      (si.kind == StreamKind::Comm) ? si.eager_prof_comm_bytes.load(std::memory_order_relaxed)
                                    : 0ull;
  return Event(s.impl_, si.completion, si.expected_target,
               si.dev.impl().device_uid,
               lso.sm_base, lso.sm_idx, lso.so_idx,
               std::move(extra_deps), prof_tok, prof_bytes);
}

void StreamInternalAccess::wait_target(Stream& s, uint64_t target, uint64_t timeout_us) {
  require_live(s.impl_).wait_target(target, timeout_us);
}

void StreamInternalAccess::observe_wait_target(const Stream& s, uint64_t target,
                                               uint64_t timeout_us) {
  if (!s.impl_ || target == 0ull) return;
  s.impl_->observe_wait_target(target, timeout_us);
}

void StreamInternalAccess::encode_and_submit_obs_barriers(Stream& obs,
                                                          const detail::LongSoRef* refs,
                                                          size_t n_refs,
                                                          uint64_t* out_targets) {
  if (n_refs == 0u) return;
  auto& si = require_live(obs.impl_);
  if (si.kind == StreamKind::Comm) {
    throw std::logic_error("encode_and_submit_obs_barriers requires a completion-group stream");
  }
  si.require_healthy("Stream::encode_and_submit_obs_barriers");
  if (si.dccm_msg_q_addr == 0u) {
    throw std::runtime_error(
        "encode_and_submit_obs_barriers: missing scheduler DCCM message queue address");
  }
  if (si.cmd_align < sizeof(sched_arc_cmd_lbw_write_t)) {
    throw std::logic_error(
        "encode_and_submit_obs_barriers: cmd_align smaller than LBW write packet");
  }
  for (size_t i = 0u; i < n_refs; ++i) {
    if (!refs[i].valid() || refs[i].sm_idx != 3u || (refs[i].so_idx % 4u) != 0u) {
      throw std::invalid_argument(
          "encode_and_submit_obs_barriers: producer Long SO must be 4/8-aligned in SM dcore 3");
    }
  }
  const detail::MonRef lmon = si.ensure_long_mon();
  const uint64_t wa_addr = si.dev.impl().sync_pool().wa_sob_addr();
  const uint32_t fence_id = si.hw_wait_fence_id;

  const uint32_t ccb_pi_start = si.pi;
  Stream::Impl::PendingTicketGuard tguard(
      si, InflightTicket{0u, 0u, 0u, 0u, 0u, ccb_pi_start, ccb_pi_start, {}, {}, {}});
  Stream::Impl::CcbTxGuard tx(si);
  sched_arc_cmd_alloc_barrier_v2_t ab{};
  ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
  ab.comp_group_index = si.cg_info.index_in_scheduler;
  ab.target_value = si.cg_info.force_order_inc_value;
  ab.allocate_so_set = 0;
  ab.rel_so_set = 0;
  ab.b2b_exec_with_no_fence = 0;
  ab.num_engine_group_type = 0;
  for (size_t i = 0u; i < n_refs; ++i) {
    si.emit_wait_long_so_prepared_noexcept(refs[i], fence_id, lmon, wa_addr);
    ++si.external_wait_gen;
    si.push_cmd(&ab, sizeof(ab));
    si.expected_target += 1u;
    out_targets[i] = si.expected_target;
  }
  const uint64_t final_target = si.expected_target;
  tguard.finalize_fields(final_target, si.pi);
  si.submit();
  tx.commit();
  tguard.commit(final_target, si.pi);
}

bool StreamInternalAccess::poll_target(Stream& s, uint64_t target) {
  return require_live(s.impl_).poll_target(target);
}

detail::LongSoRef StreamInternalAccess::current_long_so(const Stream& s) {
  return require_live(s.impl_).current_long_so();
}

detail::LongSoRef StreamInternalAccess::event_long_so(const Event& ev) {
  return detail::LongSoRef{ev.long_so_sm_base_, ev.long_so_sm_idx_,
                           ev.long_so_idx_, ev.target_};
}

detail::LongSoFrontier<detail::kNumPhysicalQueueSlots>
StreamInternalAccess::collect_frontier(Stream& s) {
  auto& si = require_live(s.impl_);
  // Prefix-closed visibility: never expose an unsubmitted CCB tail (e.g. left behind
  // after a caught exception on a deferred-submit profiler record) to another stream.
  if (si.pi != si.submitted_pi) {
    si.submit();
  }
  return si.collect_frontier();
}

uint32_t StreamInternalAccess::hw_wait_fence_id(const Stream& s) {
  return require_live(s.impl_).hw_wait_fence_id;
}

uint64_t StreamInternalAccess::capture_graph_id(const Stream& s) {
  const auto& si = require_live(s.impl_);
  return si.capture_graph ? GraphInternalAccess::graph_id(*si.capture_graph) : 0u;
}

uint64_t StreamInternalAccess::comm_attached_graph_id(const Stream& comm_stream) {
  return comm_stream.impl_
             ? comm_stream.impl_->attached_capture_graph_id.load(std::memory_order_acquire)
             : 0u;
}

bool StreamInternalAccess::is_comm_capture_attached(const Stream& comm_stream) {
  return comm_attached_graph_id(comm_stream) != 0u;
}

void StreamInternalAccess::validate_capture_addr_ref(const Stream& compute_stream,
                                                     const AddrRef& ref) {
  const auto& si = require_live(compute_stream.impl_);
  if (si.kind != StreamKind::Compute || !si.capture_graph) {
    throw std::logic_error("validate_capture_addr_ref requires active Compute capture");
  }
  GraphInternalAccess::validate_addr_ref(*si.capture_graph, ref);
}

void StreamInternalAccess::validate_capture_comm_slice_arg(Stream& compute_stream,
                                                           const CommSliceArg& slices,
                                                           uint32_t expected_world_size,
                                                           size_t required_unit_bytes,
                                                           bool commit) {
  auto& si = require_live(compute_stream.impl_);
  if (si.kind != StreamKind::Compute || !si.capture_graph) {
    throw std::logic_error("validate_capture_comm_slice_arg requires active Compute capture");
  }
  GraphInternalAccess::validate_comm_slice_arg(*si.capture_graph, slices, expected_world_size,
                                               required_unit_bytes, commit);
}

void StreamInternalAccess::validate_forked_comm_slice_arg(Stream& comm_stream,
                                                          const CommSliceArg& slices,
                                                          uint32_t expected_world_size,
                                                          size_t required_unit_bytes,
                                                          bool commit) {
  auto& si = require_live(comm_stream.impl_);
  uint64_t att_gid = 0u;
  std::shared_ptr<Stream::Impl> origin;
  {
    std::lock_guard<std::mutex> lk(si.capture_attach_mu);
    att_gid = si.attached_capture_graph_id.load(std::memory_order_acquire);
    if (si.kind != StreamKind::Comm || att_gid == 0u) {
      throw std::logic_error("validate_forked_comm_slice_arg requires capture-attached Comm stream");
    }
    origin = si.attached_capture_origin.lock();
  }
  if (!origin || !origin->capture_graph ||
      GraphInternalAccess::graph_id(*origin->capture_graph) != att_gid) {
    throw std::logic_error("Comm stream capture attachment expired");
  }
  GraphInternalAccess::validate_comm_slice_arg(*origin->capture_graph, slices, expected_world_size,
                                               required_unit_bytes, commit);
}

void StreamInternalAccess::add_linked_comm_self_copy(Stream& compute_stream,
                                                     LinkedCommSelfCopy link) {
  auto& si = require_live(compute_stream.impl_);
  if (si.kind != StreamKind::Compute || !si.capture_graph) {
    throw std::logic_error("add_linked_comm_self_copy requires active Compute capture");
  }
  GraphInternalAccess::add_linked_comm_self_copy(*si.capture_graph, std::move(link));
}

void StreamInternalAccess::join_comm_frontier_into_compute(Stream& compute_stream,
                                                           Stream& comm_stream) {
  auto& si = require_live(compute_stream.impl_);
  auto& ci = require_live(comm_stream.impl_);
  if (si.kind != StreamKind::Compute || !si.capture_graph) {
    throw std::logic_error("join_comm_frontier_into_compute requires active Compute capture");
  }
  const uint64_t gid = GraphInternalAccess::graph_id(*si.capture_graph);
  int32_t last_comm = -1;
  std::vector<int32_t> waits;
  {
    std::lock_guard<std::mutex> lk(ci.capture_attach_mu);
    if (ci.attached_capture_graph_id.load(std::memory_order_acquire) != gid) return;
    last_comm = ci.attached_last_comm_step;
    waits = ci.attached_pending_waits;
    ci.attached_pending_waits.clear();
  }

  if (last_comm >= 0 &&
      GraphInternalAccess::is_comm_launch_step(*si.capture_graph, last_comm)) {
    (void)GraphInternalAccess::add_compute_wait_comm_step(*si.capture_graph, last_comm);
  }
  for (int32_t w : waits) {
    if (GraphInternalAccess::is_comm_launch_step(*si.capture_graph, w)) {
      (void)GraphInternalAccess::add_compute_wait_comm_step(*si.capture_graph, w);
    }
  }
}

uint32_t StreamInternalAccess::next_comm_inbox_slot(Stream& compute_stream,
                                                    const void* comm_identity) {
  auto& si = require_live(compute_stream.impl_);
  if (si.kind != StreamKind::Compute || !si.capture_graph) {
    throw std::logic_error("next_comm_inbox_slot requires active Compute capture");
  }
  return GraphInternalAccess::next_comm_inbox_slot(*si.capture_graph, comm_identity);
}

void StreamInternalAccess::record_captured_comm_step(Stream& compute_stream,
                                                     Stream& comm_stream,
                                                     CommStep step) {
  auto& si = require_live(compute_stream.impl_);
  if (si.kind != StreamKind::Compute || !si.capture_graph) {
    throw std::logic_error("record_captured_comm_step requires active Compute capture");
  }
  const uint64_t gid = GraphInternalAccess::graph_id(*si.capture_graph);
  bool same_graph_attached = false;
  if (comm_stream.impl_) {
    std::lock_guard<std::mutex> lk(comm_stream.impl_->capture_attach_mu);
    same_graph_attached =
        (comm_stream.impl_->attached_capture_graph_id.load(std::memory_order_acquire) == gid);
    if (same_graph_attached) {
      step.wait_steps = comm_stream.impl_->attached_pending_waits;
    }
  }
  const int32_t c_idx =
      GraphInternalAccess::add_sequential_comm_step(*si.capture_graph, std::move(step));
  si.capture_op_count.store(static_cast<uint64_t>(si.capture_graph->current_op_index()),
                            std::memory_order_release);
  if (same_graph_attached && comm_stream.impl_) {
    std::lock_guard<std::mutex> lk(comm_stream.impl_->capture_attach_mu);
    if (comm_stream.impl_->attached_capture_graph_id.load(std::memory_order_acquire) == gid) {
      comm_stream.impl_->attached_pending_waits.clear();
      comm_stream.impl_->attached_last_comm_step = c_idx;
    }
  }
}

void StreamInternalAccess::record_forked_comm_step(Stream& comm_stream, CommStep step) {
  auto& si = require_live(comm_stream.impl_);
  uint64_t att_gid = 0u;
  std::shared_ptr<Stream::Impl> origin;
  {
    std::lock_guard<std::mutex> lk(si.capture_attach_mu);
    att_gid = si.attached_capture_graph_id.load(std::memory_order_acquire);
    if (si.kind != StreamKind::Comm || att_gid == 0u) {
      throw std::logic_error("record_forked_comm_step requires capture-attached Comm stream");
    }
    origin = si.attached_capture_origin.lock();
    if (!origin || !origin->capture_graph ||
        GraphInternalAccess::graph_id(*origin->capture_graph) != att_gid) {
      si.clear_capture_attachment_locked();
      throw std::logic_error(
          "Comm stream capture attachment expired (origin Compute stream ended capture)");
    }
    step.wait_steps = si.attached_pending_waits;
  }
  const int32_t c_idx =
      GraphInternalAccess::add_comm_launch_step(*origin->capture_graph, std::move(step));
  origin->capture_op_count.store(static_cast<uint64_t>(origin->capture_graph->current_op_index()),
                                 std::memory_order_release);
  std::lock_guard<std::mutex> lk(si.capture_attach_mu);
  if (si.attached_capture_graph_id.load(std::memory_order_acquire) == att_gid) {
    si.attached_pending_waits.clear();
    si.attached_last_comm_step = c_idx;
  }
}

void StreamInternalAccess::flush_eager_batch(Stream& s) {
  require_live(s.impl_).flush_eager_batch();
}

void StreamInternalAccess::fault_and_quarantine(Stream& s) noexcept {
  if (s.impl_) {
    s.impl_->quarantine_after_drain_failure();
  }
}

uint64_t StreamInternalAccess::submit_epoch(const Stream& s) noexcept {
  return s.impl_ ? s.impl_->submit_epoch : 0ull;
}

bool StreamInternalAccess::is_faulted(const Stream& s) noexcept {
  return s.impl_ ? s.impl_->stream_faulted : true;
}

void StreamInternalAccess::work_epoch(const Stream& s, uint64_t& expected_target,
                                      uint64_t& external_wait_gen,
                                      bool& has_eager_batch) noexcept {
  if (!s.impl_) {
    expected_target = 0u;
    external_wait_gen = 0u;
    has_eager_batch = false;
    return;
  }
  expected_target = s.impl_->expected_target;
  external_wait_gen = s.impl_->external_wait_gen;
  has_eager_batch = (s.impl_->eager_batch_depth > 0u && s.impl_->eager_batch_graph != nullptr);
}

size_t StreamInternalAccess::pdma_batch_max_descs(const Stream& s) noexcept {
  if (!s.impl_) return 0u;
  constexpr size_t kMaxPdmaBatchPacketBytes =
      sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
      detail::kPdmaMaxDescsPerPacket * sizeof(sched_arc_pdma_commands_params_t);
  try {
    return detail::compute_pdma_batch_max_descs(
        s.impl_->ccb_size, s.impl_->cmd_align, kMaxPdmaBatchPacketBytes);
  } catch (...) {
    return 0u;
  }
}

void StreamInternalAccess::prepare_wait_producer(Stream& consumer, const Stream& producer) {
  auto& cs = require_live(consumer.impl_);
  const auto& ps = require_live(producer.impl_);
  if (&cs == &ps) return;
  if (cs.dev.impl().device_uid != ps.dev.impl().device_uid) {
    throw std::invalid_argument(
        "prepare_wait_producer: producer and consumer Streams belong to different Devices");
  }
  cs.require_healthy("Stream::prepare_wait_producer");
  ps.require_healthy("Stream::prepare_wait_producer");
  cs.flush_eager_batch();
  if (cs.dccm_msg_q_addr == 0) {
    throw std::runtime_error(
        "prepare_wait_producer: missing scheduler DCCM message queue address for " + cs.queue_name);
  }
  if (cs.cmd_align < sizeof(sched_arc_cmd_lbw_write_t)) {
    throw std::logic_error("prepare_wait_producer: cmd_align smaller than LBW write packet");
  }
  const detail::LongSoRef lso = ps.current_long_so();
  if (lso.sm_idx != 3u || (lso.so_idx % 4u) != 0u) {
    throw std::invalid_argument(
        "prepare_wait_producer: producer Long SO must be 4/8-aligned in SM dcore 3");
  }
  if (!cs.pending_waits.has_capacity_for(ps.dev.impl().device_uid, lso.sm_idx, lso.so_idx)) {
    throw std::logic_error(
        "prepare_wait_producer: pending-wait frontier exceeded physical queue capacity");
  }
  (void)cs.ensure_long_mon();
  cs.cached_wa_sob_addr = cs.dev.impl().sync_pool().wa_sob_addr();
  cs.ensure_ccb_space(512u);
}

Event StreamInternalAccess::record_and_wait_prepared_noexcept(Stream& producer,
                                                              Stream& consumer) noexcept {
  auto& ps = *producer.impl_;
  auto& cs = *consumer.impl_;
  const detail::LongSoRef lso = ps.current_long_so();
  Event ev(producer.impl_, ps.completion, ps.expected_target,
           ps.dev.impl().device_uid,
           lso.sm_base, lso.sm_idx, lso.so_idx, {}, 0ull, 0ull);
  if (&cs != &ps && lso.valid()) {
    const auto& pq = cs.dev.impl().physical_queues[static_cast<size_t>(cs.owned_slot)];
    cs.emit_wait_long_so_prepared_noexcept(lso, cs.hw_wait_fence_id,
                                           pq.hw_long_mon, cs.cached_wa_sob_addr);
    cs.pending_waits.merge_leaf_noexcept(ps.dev.impl().device_uid, lso.sm_idx,
                                         lso.so_idx, ps.expected_target, ev);
  }
  return ev;
}

Event StreamInternalAccess::record_submitted_noexcept(Stream& s) noexcept {
  auto& si = *s.impl_;
  const detail::LongSoRef lso = si.current_long_so();
  return Event(s.impl_, si.completion, si.expected_target,
               si.dev.impl().device_uid,
               lso.sm_base, lso.sm_idx, lso.so_idx, {}, 0ull, 0ull);
}

std::weak_ptr<void> StreamInternalAccess::weak_impl_token(const Stream& s) noexcept {
  return s.impl_;
}

std::shared_ptr<detail::EventCompletionState> StreamInternalAccess::completion_state(
    const Stream& s) noexcept {
  return s.impl_ ? s.impl_->completion : nullptr;
}

void StreamInternalAccess::set_profiler_by_token(
    const std::shared_ptr<void>& token, StreamProfiler* profiler,
    std::shared_ptr<detail::ProfilerForkState> fork_state) noexcept {
  if (!token) return;
  auto si = std::static_pointer_cast<Stream::Impl>(token);
  si->profiler = profiler;
  {
    std::lock_guard<std::mutex> lk(si->prof_fork_mu);
    si->prof_fork_state = std::move(fork_state);
    si->prof_fork_active.store(si->prof_fork_state != nullptr,
                               std::memory_order_release);
  }
}

void StreamInternalAccess::clear_profiler_by_token(const std::weak_ptr<void>& token,
                                                   const StreamProfiler* expected) noexcept {
  auto sp = token.lock();
  if (!sp) return;
  auto si = std::static_pointer_cast<Stream::Impl>(sp);
  if (si->profiler == expected || expected == nullptr) {
    si->profiler = nullptr;
    std::lock_guard<std::mutex> lk(si->prof_fork_mu);
    si->prof_fork_state.reset();
    si->prof_fork_active.store(false, std::memory_order_release);
  }
}

void* StreamInternalAccess::raw_cg_by_token(const std::shared_ptr<void>& token) noexcept {
  if (!token) return nullptr;
  return static_cast<void*>(std::static_pointer_cast<Stream::Impl>(token)->cg);
}

uint64_t StreamInternalAccess::expected_target_by_token(const std::shared_ptr<void>& token) noexcept {
  if (!token) return 0ull;
  return static_cast<Stream::Impl*>(token.get())->expected_target;
}

uint64_t StreamInternalAccess::submitted_target_by_token(const std::shared_ptr<void>& token) noexcept {
  if (!token) return 0ull;
  return static_cast<Stream::Impl*>(token.get())->submitted_expected_target;
}

bool StreamInternalAccess::is_capturing_by_token(const std::shared_ptr<void>& token) noexcept {
  if (!token) return false;
  auto si = std::static_pointer_cast<Stream::Impl>(token);
  return si->capture_graph != nullptr ||
         si->attached_capture_graph_id.load(std::memory_order_acquire) != 0u;
}

static void sync_stream_impl(Stream::Impl& s, uint64_t timeout_us) {
  s.require_healthy("Stream::sync");
  if (s.capture_graph != nullptr ||
      s.attached_capture_graph_id.load(std::memory_order_acquire) != 0u) {
    throw std::logic_error(
        "Stream::sync(): cannot synchronize a stream while capture is active");
  }
  s.flush_eager_batch();
  if (s.expected_target > s.completed_target) {
    s.wait_target(s.expected_target, timeout_us);
  }
  if (s.pi != s.submitted_pi) {
    (void)s.submit_if_dirty();
  }
  if (!s.pending_waits.empty()) {
    try {
      for (const auto& entry : s.pending_waits.entries()) {
        entry.ev.sync(timeout_us);
      }
      s.pending_waits.clear();
    } catch (...) {
      s.quarantine_after_drain_failure();
      throw;
    }
  }
}

void StreamInternalAccess::sync_by_token(const std::shared_ptr<void>& token, uint64_t timeout_us) {
  if (!token) return;
  const std::shared_ptr<void> pin = token;
  sync_stream_impl(*static_cast<Stream::Impl*>(pin.get()), timeout_us);
}

bool StreamInternalAccess::has_profiler(const Stream& s) noexcept {
  return s.impl_ && s.impl_->profiler != nullptr;
}

bool StreamInternalAccess::try_ensure_ccb_space_noblock(Stream& s, uint32_t need_bytes) noexcept {
  return s.impl_ && s.impl_->try_ensure_ccb_space_noblock(need_bytes);
}

uint64_t StreamInternalAccess::expected_target(const Stream& s) noexcept {
  return s.impl_ ? s.impl_->expected_target : 0ull;
}

void* StreamInternalAccess::raw_cg_handle(const Stream& s) noexcept {
  return s.impl_ ? static_cast<void*>(s.impl_->cg) : nullptr;
}

void StreamInternalAccess::profiler_record_sync_eager_comm(
    Stream& s, uint64_t comm_bytes, uint64_t pre_ns, bool do_submit) {
  if (!s.impl_ || s.impl_->profiler == nullptr) return;
  const uint64_t t = s.impl_->emit_empty_barrier(do_submit);
  (void)s.impl_->profiler->on_hw_submit(
      t, 0u, 0u, 0u, /*is_comm=*/true, comm_bytes, /*graph_step_idx=*/-1,
      s.impl_->submitted_expected_target, nullptr,
      /*comm_has_fork=*/false, -1, 0ull, /*is_profiler_overhead=*/false, pre_ns);
}

void StreamInternalAccess::note_comm_stream_bytes(Stream& comm_stream, uint64_t bytes) noexcept {
  if (!comm_stream.impl_) return;
  comm_stream.impl_->eager_prof_comm_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// Event (Move-safe weak reference to Stream::Impl)
// -----------------------------------------------------------------------------
bool Event::is_complete() const {
  if (!valid_) return true;
  if (capture_graph_id_ != 0u) {
    throw std::logic_error(
        "Event::is_complete() cannot be called on a Stream Capture token Event");
  }
  if (target_ != 0u) {
    if (completion_ &&
        completion_->completed_target.load(std::memory_order_acquire) >= target_) {
      // Already proven complete; proceed to check extra_deps_.
    } else {
      auto check_phase = [&]() -> int {
        if (!completion_) return 1;  // Legacy/empty: treat as complete.
        switch (completion_->current_phase()) {
          case detail::StreamLifecyclePhase::Completed: return 1;
          case detail::StreamLifecyclePhase::Draining:  return 0;
          case detail::StreamLifecyclePhase::Failed:
            throw std::runtime_error(
                "Event::is_complete() failed: originating Stream faulted or failed to drain");
          case detail::StreamLifecyclePhase::Live:      return -1;
        }
        return -1;
      };
      int st = check_phase();
      if (st == 0) return false;
      if (st < 0) {
        if (auto s = impl_.lock()) {
          if (!s->observe_poll_target(target_)) return false;
        } else {
          // ~Stream() always transitions Live -> Draining before dropping shared_ptr<Impl>.
          st = check_phase();
          if (st == 0) return false;
          if (st < 0) return false;
        }
      }
    }
  }
  if (extra_deps_) {
    for (const auto& dep : *extra_deps_) {
      if (!dep.is_complete()) return false;
    }
  }
  return true;
}

void Event::sync(uint64_t timeout_us) const {
  if (!valid_) return;
  if (capture_graph_id_ != 0u) {
    throw std::logic_error(
        "Event::sync() cannot be called on a Stream Capture token Event");
  }
  if (target_ != 0u) {
    auto wait_non_live = [&](detail::StreamLifecyclePhase ph) {
      if (ph == detail::StreamLifecyclePhase::Completed) return;
      if (ph == detail::StreamLifecyclePhase::Failed) {
        throw std::runtime_error(
            "Event::sync() failed: originating Stream faulted or failed to drain");
      }
      if (ph == detail::StreamLifecyclePhase::Draining) {
        const auto term = completion_->wait_terminal(timeout_us);
        if (term == detail::StreamLifecyclePhase::Completed) return;
        if (term == detail::StreamLifecyclePhase::Failed) {
          throw std::runtime_error(
              "Event::sync() failed: originating Stream failed to drain during destruction");
        }
        throw std::runtime_error(
            "Event::sync() timed out waiting for originating Stream to finish draining");
      }
    };
    if (!completion_ ||
        completion_->completed_target.load(std::memory_order_acquire) < target_) {
      const auto ph = completion_ ? completion_->current_phase()
                                  : detail::StreamLifecyclePhase::Completed;
      if (ph != detail::StreamLifecyclePhase::Live) {
        wait_non_live(ph);
      } else if (auto sp = impl_.lock()) {
        sp->observe_wait_target(target_, timeout_us);
      } else if (completion_) {
        // ~Stream() always sets Draining/Completed/Failed before dropping shared_ptr<Impl>.
        const auto cur_ph = completion_->current_phase();
        if (cur_ph == detail::StreamLifecyclePhase::Live) {
          throw std::runtime_error(
              "Event::sync() failed: originating Stream expired without terminal phase");
        }
        wait_non_live(cur_ph);
      }
    }
  }
  if (extra_deps_) {
    for (const auto& dep : *extra_deps_) {
      dep.sync(timeout_us);
    }
  }
}

// -----------------------------------------------------------------------------
// Stream
// -----------------------------------------------------------------------------
Stream::Stream(const Device& dev, StreamKind kind, uint32_t index)
    : impl_(create_stream_impl(dev, kind, index, /*allow_internal=*/false)) {}

Stream::Stream(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

Stream::~Stream() {
  if (impl_) {
    if (impl_->completion) impl_->completion->begin_drain();
    impl_.reset();
  }
}

Stream::Stream(Stream&&) noexcept = default;

Stream& Stream::operator=(Stream&& other) noexcept {
  if (this != &other) {
    if (impl_) {
      if (impl_->completion) impl_->completion->begin_drain();
      impl_.reset();
    }
    impl_ = std::move(other.impl_);
  }
  return *this;
}

StreamKind Stream::kind() const { return require_live(impl_).kind; }

bool Stream::is_capturing() const {
  const auto& s = require_live(impl_);
  return s.capture_graph != nullptr ||
         s.attached_capture_graph_id.load(std::memory_order_acquire) != 0u;
}

void Stream::reserve_capture_segment(size_t need_mme, size_t need_tpc, size_t need_edma) {
  auto& s = require_live(impl_);
  if (s.capture_graph) {
    s.capture_graph->reserve_segment(need_mme, need_tpc, need_edma);
  }
}

size_t Stream::captured_mme_ops() const {
  const auto& s = require_live(impl_);
  return s.capture_graph ? s.capture_graph->num_mme_ops() : 0u;
}

size_t Stream::captured_tpc_ops() const {
  const auto& s = require_live(impl_);
  return s.capture_graph ? s.capture_graph->num_tpc_ops() : 0u;
}

size_t Stream::captured_edma_ops() const {
  const auto& s = require_live(impl_);
  return s.capture_graph ? s.capture_graph->num_edma_ops() : 0u;
}

uint64_t Stream::capture_op_index() const noexcept {
  return impl_ ? impl_->capture_op_count.load(std::memory_order_acquire) : 0ull;
}

void Stream::mark_capture_ephemeral(uint64_t hbm_addr, size_t bytes,
                                    size_t op_begin, size_t op_end) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::mark_capture_ephemeral() requires active begin_capture()");
  }
  s.capture_graph->mark_ephemeral(hbm_addr, bytes, op_begin, op_end);
}

void Stream::begin_eager_batch() {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("begin_eager_batch() requires a Compute stream");
  }
  if (s.capture_graph) {
    return;  // Transparent no-op during Stream capture.
  }
  if (s.eager_batch_aborted) {
    throw std::logic_error(
        "begin_eager_batch(): enclosing eager batch was aborted; unwind with end/abort first");
  }
  ++s.eager_batch_depth;
}

void Stream::end_eager_batch() {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("end_eager_batch() requires a Compute stream");
  }
  if (s.capture_graph && s.eager_batch_depth == 0u) {
    return;  // Transparent no-op during Stream capture.
  }
  if (s.eager_batch_depth == 0u) {
    throw std::logic_error("end_eager_batch() called without matching begin_eager_batch()");
  }
  --s.eager_batch_depth;
  if (s.eager_batch_aborted) {
    s.eager_batch_graph.reset();
    if (s.eager_batch_depth == 0u) {
      s.eager_batch_aborted = false;
    }
    throw std::runtime_error(
        "end_eager_batch(): enclosing eager batch was aborted by an inner abort_eager_batch()");
  }
  if (s.eager_batch_depth == 0u) {
    s.flush_eager_batch();
  }
}

void Stream::abort_eager_batch() noexcept {
  if (!impl_) return;
  if (impl_->eager_batch_depth > 0u) {
    --impl_->eager_batch_depth;
  }
  impl_->eager_batch_graph.reset();
  impl_->eager_batch_aborted = (impl_->eager_batch_depth > 0u);
}

bool Stream::is_eager_batching() const {
  const auto& s = require_live(impl_);
  return s.eager_batch_depth > 0u && !s.capture_graph;
}

void Stream::begin_capture() {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("Stream capture is only supported on Compute streams");
  }
  if (s.capture_graph) {
    throw std::logic_error("Stream is already capturing");
  }
  if (s.eager_batch_depth > 0u) {
    throw std::logic_error("Cannot call begin_capture() while an eager batch is active");
  }
  s.capture_graph = std::make_unique<Graph>();
  s.capture_op_count.store(0ull, std::memory_order_release);
}

AddrRef Stream::param_addr(uint64_t initial_addr) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_addr() requires active begin_capture()");
  }
  return s.capture_graph->param_addr(initial_addr);
}

SrfArg Stream::param_srf(uint32_t initial_val) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_srf() requires active begin_capture()");
  }
  return s.capture_graph->param_srf(initial_val);
}

SrfArg Stream::param_srf_f32(float initial_val) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_srf_f32() requires active begin_capture()");
  }
  return s.capture_graph->param_srf_f32(initial_val);
}

EdmaBytesArg Stream::param_edma_bytes(size_t max_bytes) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_edma_bytes() requires active begin_capture()");
  }
  return s.capture_graph->param_edma_bytes(max_bytes);
}

CommSliceArg Stream::param_comm_slices(uint32_t world_size,
                                       const size_t* max_send_bytes,
                                       const size_t* max_recv_bytes) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_comm_slices() requires active begin_capture()");
  }
  return s.capture_graph->param_comm_slices(world_size, max_send_bytes, max_recv_bytes);
}

GraphExec Stream::end_capture() {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::end_capture() called without begin_capture()");
  }
  s.detach_all_attached_comms();
  auto g = std::move(s.capture_graph);
  s.capture_op_count.store(0ull, std::memory_order_release);
  return g->compile(s.dev);
}

void Stream::abort_capture() noexcept {
  if (impl_) {
    impl_->detach_all_attached_comms();
    impl_->capture_graph.reset();
    impl_->capture_op_count.store(0ull, std::memory_order_release);
  }
}

void Stream::gemm(const GemmParams& params) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("gemm() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_gemm(params);
    s.capture_op_count.store(static_cast<uint64_t>(s.capture_graph->current_op_index()),
                             std::memory_order_release);
    return;
  }
  if (s.eager_batch_depth > 0u) {
    if (params.addr_a.is_patched() || params.addr_b.is_patched() ||
        params.addr_c.is_patched() ||
        (params.predicate.active() && params.predicate.line.is_patched())) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    s.require_eager_batch_graph().add_gemm(params);
    return;
  }
  if (params.predicate.active()) {
    s.dispatch_static_pred_seg(pack_single_static_gemm(s.dev, params), {}, {}, {},
                               /*do_submit=*/true);
    return;
  }
  s.dispatch_eager(pack_single_gemm(params, s.dev.props().sram_base, s.dev.props().sram_size), {});
}

void Stream::tpc(const TpcKernel& kernel,
                 const std::vector<TensorDesc>& tensors,
                 const TpcLaunchParams& params) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("tpc() requires a Compute stream");
  }
  if (!kernel) {
    throw std::invalid_argument("Invalid TpcKernel");
  }
  if (TpcKernelAccess::device_uid(kernel) != s.dev.impl().device_uid) {
    throw std::invalid_argument(
        "Stream::tpc(): TpcKernel was loaded on a different Device");
  }
  if (s.capture_graph) {
    s.capture_graph->add_tpc(kernel, tensors, params);
    s.capture_op_count.store(static_cast<uint64_t>(s.capture_graph->current_op_index()),
                             std::memory_order_release);
    return;
  }
  if (s.eager_batch_depth > 0u) {
    if (params.predicate.active() && params.predicate.line.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    for (const auto& t : tensors) {
      if (t.addr.is_patched() || t.valid_outer_dim.is_patched()) {
        throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
      }
    }
    for (const auto& sa : params.srfs) {
      if (sa.is_patched()) {
        throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
      }
    }
    s.require_eager_batch_graph().add_tpc(kernel, tensors, params);
    return;
  }
  for (const auto& t : tensors) {
    if (t.valid_outer_dim.is_patched()) {
      throw std::invalid_argument("Cannot use patched valid_outer_dim in Eager mode; use begin_capture()");
    }
  }
  if (params.predicate.active() || !params.core_range.is_full()) {
    s.dispatch_static_pred_seg(pack_single_static_tpc(s.dev, kernel, tensors, params),
                               {}, TpcKernelAccess::code_alloc(kernel), {}, /*do_submit=*/true);
    return;
  }
  s.dispatch_eager(pack_single_tpc(kernel, tensors, params,
                                   s.dev.props().sram_base, s.dev.props().sram_size),
                   TpcKernelAccess::code_alloc(kernel));
}

void Stream::edma_copy(AddrRef dst, AddrRef src, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("edma_copy() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_edma_copy(dst, src, bytes);
    s.capture_op_count.store(static_cast<uint64_t>(s.capture_graph->current_op_index()),
                             std::memory_order_release);
    return;
  }
  if (s.eager_batch_depth > 0u) {
    if (dst.is_patched() || src.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    s.require_eager_batch_graph().add_edma_copy(dst, src, bytes);
    return;
  }
  s.dispatch_eager(pack_single_edma_copy(dst, src, bytes,
                                         s.dev.props().sram_base, s.dev.props().sram_size), {});
}

void Stream::edma_copy(AddrRef dst, AddrRef src, EdmaBytesArg bytes) {
  if (!bytes.is_patched()) {
    edma_copy(dst, src, bytes.max_bytes);
    return;
  }
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("edma_copy() requires a Compute stream");
  }
  if (!s.capture_graph) {
    throw std::invalid_argument("Cannot use EdmaBytes PatchSlot in Eager mode; use begin_capture()");
  }
  s.capture_graph->add_edma_copy(dst, src, bytes);
  s.capture_op_count.store(static_cast<uint64_t>(s.capture_graph->current_op_index()),
                           std::memory_order_release);
}

void Stream::edma_copy_2d(const EdmaCopy2DParams& params) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("edma_copy_2d() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_edma_copy_2d(params);
    s.capture_op_count.store(static_cast<uint64_t>(s.capture_graph->current_op_index()),
                             std::memory_order_release);
    return;
  }
  if (s.eager_batch_depth > 0u) {
    if (params.dst.is_patched() || params.src.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    s.require_eager_batch_graph().add_edma_copy_2d(params);
    return;
  }
  s.dispatch_eager(pack_single_edma_copy_2d(params,
                                            s.dev.props().sram_base, s.dev.props().sram_size), {});
}

SramSlice Stream::prefetch_to_sram(SramArena& sram,
                                   AddrRef hbm_src,
                                   size_t bytes,
                                   size_t alignment) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("Stream::prefetch_to_sram() requires a Compute stream");
  }
  if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
    throw std::invalid_argument("Stream::prefetch_to_sram(): alignment must be a power of two");
  }
  if (sram.device_uid() != s.dev.impl().device_uid) {
    throw std::invalid_argument(
        "Stream::prefetch_to_sram(): SramArena does not belong to this Stream's Device");
  }
  const uint64_t sram_base = s.dev.props().sram_base;
  const uint64_t sram_size = static_cast<uint64_t>(s.dev.props().sram_size);
  const uint64_t sram_end = sram_base + sram_size;
  if (sram.base() < sram_base || sram.base() > sram_end ||
      static_cast<uint64_t>(sram.capacity()) > sram_end - sram.base()) {
    throw std::invalid_argument(
        "Stream::prefetch_to_sram(): SramArena range falls outside this Device's SRAM");
  }
  if (bytes == 0u) {
    return SramSlice{sram.base() + sram.used(), 0u};
  }
  if (!hbm_src.is_patched()) {
    if (hbm_src.addr == 0u) {
      throw std::invalid_argument("Stream::prefetch_to_sram(): null source address");
    }
    if (hbm_src.addr >= sram_base && hbm_src.addr < sram_end) {
      throw std::invalid_argument(
          "Stream::prefetch_to_sram(): source address is already in on-chip SRAM");
    }
  }
  const size_t saved_mark = sram.mark();
  SramSlice dst = sram.alloc(bytes, alignment);
  try {
    edma_copy(AddrRef(dst.addr), hbm_src, bytes);
  } catch (...) {
    sram.restore(saved_mark);
    throw;
  }
  return dst;
}

void Stream::barrier() {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("barrier() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->barrier();
    return;
  }
  if (s.eager_batch_depth > 0u) {
    if (s.eager_batch_aborted) {
      throw std::logic_error(
          "Cannot enqueue barrier into an eager batch aborted by an inner abort_eager_batch()");
    }
    if (s.eager_batch_graph) s.eager_batch_graph->barrier();
    return;
  }
  // In unbatched Eager mode, each op completes with a force_order completion-group barrier,
  // so sequential ops on the same stream are already strictly FIFO-ordered.
}

void Stream::require_disjoint(AddrRef a, size_t a_bytes, AddrRef b, size_t b_bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("require_disjoint() requires a Compute stream");
  }
  if (a_bytes == 0u || b_bytes == 0u) return;
  if (s.capture_graph) {
    s.capture_graph->require_disjoint(a, a_bytes, b, b_bytes);
    return;
  }
  if (a.is_patched() || b.is_patched()) {
    throw std::invalid_argument(
        "Stream::require_disjoint: PatchSlot AddrRef is only valid during capture");
  }
  if (a.addr == 0ull || b.addr == 0ull) {
    throw std::invalid_argument("Stream::require_disjoint: null device address");
  }
  const detail::Interval iv_a = detail::Interval::make(a, a_bytes);
  const detail::Interval iv_b = detail::Interval::make(b, b_bytes);
  if (iv_a.overlaps_same_domain(iv_b)) {
    throw std::invalid_argument(
        "Disjointness violation: overlapping device address intervals");
  }
}

bool Stream::try_require_aligned(std::initializer_list<AddrRef> addrs, size_t align) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("require_aligned() requires a Compute stream");
  }
  if (!detail::is_power_of_two_u64(align)) {
    throw std::invalid_argument("Stream::require_aligned: alignment must be a non-zero power of two");
  }
  if (s.capture_graph) {
    return s.capture_graph->try_require_aligned(addrs, align);
  }
  for (const AddrRef& a : addrs) {
    if (a.is_patched()) {
      throw std::invalid_argument(
          "Stream::require_aligned: PatchSlot AddrRef is only valid during capture");
    }
    if (a.addr == 0ull) {
      throw std::invalid_argument("Stream::require_aligned: null device address");
    }
  }
  if (align == 1u) return true;
  for (const AddrRef& a : addrs) {
    if ((a.addr & (align - 1u)) != 0ull) return false;
  }
  return true;
}

bool Stream::try_require_aligned(AddrRef addr, size_t align) {
  return try_require_aligned({addr}, align);
}

void Stream::require_aligned(AddrRef addr, size_t align) {
  if (!try_require_aligned({addr}, align)) {
    throw std::invalid_argument(
        "Stream::require_aligned: address or PatchSlot cannot satisfy " +
        std::to_string(align) + "-byte alignment contract");
  }
}

void Stream::launch(const GraphExec& exec) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("launch() requires a Compute stream");
  }
  if (s.capture_graph) {
    throw std::logic_error("Cannot launch a compiled GraphExec while capturing");
  }
  if (!exec) {
    throw std::invalid_argument("Cannot launch an empty GraphExec");
  }
  s.flush_eager_batch();

  auto exec_sp = exec.shared_impl();
  const auto& ex = *exec_sp;

  // 0. Enforce Device ownership BEFORE any PatchSlot, alias, comm, or hardware submit.
  if (ex.device_uid != s.dev.impl().device_uid) {
    throw std::invalid_argument(
        "Stream::launch(): GraphExec was compiled for a different Device");
  }

  // 1. Only PatchSlots actually referenced by an op must be bound before launch.
  for (size_t pid = 1; pid < ex.patch_required.size(); ++pid) {
    if (ex.patch_required[pid] && !ex.patch_bound[pid]) {
      throw std::logic_error(
          "GraphExec::launch() called before binding PatchSlot " +
          std::to_string(pid) + " via set_addr()");
    }
  }

  constexpr size_t kMme = static_cast<size_t>(detail::PatchBlobKind::Mme);
  constexpr size_t kTpc = static_cast<size_t>(detail::PatchBlobKind::Tpc);
  constexpr size_t kEdma = static_cast<size_t>(detail::PatchBlobKind::Edma);
  auto aligned_snap = [](const std::vector<uint8_t>& v) -> size_t {
    return v.empty() ? 0u : align_up(std::max<size_t>(v.size(), 256), 256);
  };

  auto launch_single_compute_seg = [&](const GraphExec::Impl& seg,
                                       std::shared_ptr<GraphExec::Impl> keep_ref,
                                       bool do_submit,
                                       void (*flush_cb)(void*),
                                       void* flush_ctx) {
    DispatchMeta meta = seg.dispatch;
    size_t host_lo = 0, host_hi = 0;
    size_t hbm_lo = 0, hbm_hi = 0;

    const auto& mme_pat = seg.patched_blobs_cpu[kMme];
    const auto& tpc_pat = seg.patched_blobs_cpu[kTpc];
    const auto& edma_pat = seg.patched_blobs_cpu[kEdma];
    const size_t mme_snap = aligned_ring_snap_bytes(mme_pat.size());
    const size_t tpc_snap = aligned_ring_snap_bytes(tpc_pat.size());
    const size_t host_snap = mme_snap + tpc_snap;
    const size_t edma_pat_snap = aligned_ring_snap_bytes(edma_pat.size());
    const size_t dyn_wd_snap = aligned_ring_snap_bytes(seg.dynamic_wds_cpu.size());
    const size_t total_hbm_snap = edma_pat_snap + dyn_wd_snap;
    if (host_snap > kStreamRingBytes) {
      throw std::runtime_error("Payload exceeds 16 MiB Stream host_shared ring buffer");
    }
    if (total_hbm_snap > kStreamHbmRingBytes) {
      throw std::runtime_error("Payload exceeds 4 MiB Stream hbm_shared ring buffer");
    }

    if (host_snap > 0u) {
      std::tie(host_lo, host_hi) = s.reserve_ring_slice(host_snap, flush_cb, flush_ctx);
      auto* dst = static_cast<uint8_t*>(s.ring_buf.host_ptr) + host_lo;
      if (!mme_pat.empty()) {
        std::memcpy(dst, mme_pat.data(), mme_pat.size());
        meta.pat_dev_addr[kMme] = s.ring_buf.dev_addr + host_lo;
        meta.pat_bytes[kMme] = mme_snap;
      }
      if (!tpc_pat.empty()) {
        std::memcpy(dst + mme_snap, tpc_pat.data(), tpc_pat.size());
        meta.pat_dev_addr[kTpc] = s.ring_buf.dev_addr + host_lo + mme_snap;
        meta.pat_bytes[kTpc] = tpc_snap;
      }
      detail::flush_host_dma_if_remote_numa(dst, host_snap, s.dev.props().numa_node);
      std::atomic_thread_fence(std::memory_order_release);
    }

    if (total_hbm_snap > 0u) {
      std::tie(hbm_lo, hbm_hi) = s.reserve_hbm_ring_slice(total_hbm_snap, flush_cb, flush_ctx);
      auto* dst = static_cast<uint8_t*>(s.hbm_stage_buf.host_ptr) + hbm_lo;
      if (!edma_pat.empty()) {
        std::memcpy(dst, edma_pat.data(), edma_pat.size());
        meta.pat_dev_addr[kEdma] = s.hbm_ring_buf.dev_addr + hbm_lo;
        meta.pat_bytes[kEdma] = edma_pat_snap;
      }
      if (!seg.dynamic_wds_cpu.empty()) {
        std::memcpy(dst + edma_pat_snap, seg.dynamic_wds_cpu.data(), seg.dynamic_wds_cpu.size());
        meta.dynamic_wd_dev_addr = s.hbm_ring_buf.dev_addr + hbm_lo + edma_pat_snap;
        meta.dynamic_wd_bytes = dyn_wd_snap;
      }
      s.upload_hbm_ring_slice(hbm_lo, total_hbm_snap);
    }

    s.ensure_ccb_space(1536u, flush_cb, flush_ctx);
    InflightTicket ticket{
        host_lo, host_hi, hbm_lo, hbm_hi, 0u, s.pi, s.pi, std::move(keep_ref), {}, {}};
    (void)s.dispatch(meta, std::move(ticket), do_submit, flush_cb, flush_ctx);
  };

  // 2. Validate the unified graph-wide non-aliasing contract (all Compute segments +
  //    Fork-Join concurrent pairs + explicit Graph::require_disjoint()) ONCE whenever
  //    bound addresses changed, atomically BEFORE submitting Step 0.
  if (ex.addr_dirty) {
    detail::HazardEngine::validate_runtime_aliases(
        ex.alias_pairs, ex.patch_bases, &ex.patch_srf_vals);
    ex.addr_dirty = false;
  }

  struct ProfilerReplayGuard {
    StreamProfiler* prof = nullptr;
    explicit ProfilerReplayGuard(StreamProfiler* p, uint64_t graph_id) noexcept : prof(p) {
      if (prof) {
        try {
          prof->on_graph_replay_begin(graph_id);
        } catch (...) {
        }
      }
    }
    ~ProfilerReplayGuard() noexcept {
      if (prof) prof->on_graph_replay_end();
    }
  };

  // Pure-compute fast path (zero overhead vs single-segment GraphExec).
  if (ex.steps.empty()) {
    ProfilerReplayGuard replay_guard(s.profiler, ex.graph_id);
    const uint64_t pre_ns = (s.profiler != nullptr) ? detail::monotonic_now_ns() : 0ull;
    launch_single_compute_seg(ex, std::move(exec_sp), /*do_submit=*/true, nullptr, nullptr);
    if (s.profiler != nullptr) {
      const detail::HwWorkMetrics resolved =
          ex.patched_work.empty()
              ? ex.work
              : detail::resolve_graph_work(ex.work, ex.patched_work, ex.patch_bases,
                                           s.dev.props().sram_base, s.dev.props().sram_size);
      (void)s.profiler->on_hw_submit(s.expected_target, ex.num_mme_ops, ex.num_tpc_ops,
                                     ex.num_edma_ops, /*is_comm=*/false, 0u,
                                     /*graph_step_idx=*/0, s.submitted_expected_target,
                                     &resolved, false, -1, 0ull,
                                     /*is_profiler_overhead=*/false, pre_ns, "compute");
    }
    return;
  }

  // Composite Compute + Comm GraphExec (sequential AND Fork-Join overlapped, unbounded
  // sequential layer count): pre-validate ALL Compute ring capacities AND ALL Comm
  // addresses BEFORE submitting Step 0 (strict fail-fast atomicity, 0 heap allocs).
  const size_t nsteps = ex.steps.size();
  auto& sc = ex.launch_scratch;
  if (sc.resolved_comms.size() != nsteps || sc.step_submit_idx.size() != nsteps) {
    sc.resolved_comms.resize(nsteps);
    sc.step_long_so.resize(nsteps);
    sc.step_comm_ev.resize(nsteps);
    sc.inbox_consumer_head.resize(nsteps, -1);
    sc.inbox_consumer_next.resize(nsteps, -1);
    sc.step_submit_idx.resize(nsteps);
  }
  struct ScratchGuard {
    GraphExec::Impl::CompositeLaunchScratch& s;
    ~ScratchGuard() noexcept {
      for (auto& rc : s.resolved_comms) rc.comm_sp.reset();
      for (auto& ev : s.step_comm_ev) ev = Event{};
    }
  } scratch_guard{sc};

  auto& resolved_comms = sc.resolved_comms;
  int32_t last_compute_idx = -1;
  // Collect distinct Comms (bounded by kMaxCommStreamsPerDevice = 8) for O(1) batched submit!
  std::array<std::shared_ptr<Comm::Impl>, kMaxCommStreamsPerDevice> unique_comms{};
  size_t num_unique_comms = 0u;
  for (size_t i = 0; i < nsteps; ++i) {
    const auto& step = ex.steps[i];
    if (step.kind == GraphStep::Kind::Compute) {
      last_compute_idx = static_cast<int32_t>(i);
      const auto& seg = *step.compute_seg;
      const size_t host_snap =
          aligned_snap(seg.patched_blobs_cpu[kMme]) +
          aligned_snap(seg.patched_blobs_cpu[kTpc]);
      if (host_snap > kStreamRingBytes) {
        throw std::runtime_error("Payload exceeds 16 MiB Stream host_shared ring buffer");
      }
      if (aligned_snap(seg.patched_blobs_cpu[kEdma]) + aligned_snap(seg.dynamic_wds_cpu) >
          kStreamHbmRingBytes) {
        throw std::runtime_error("Payload exceeds 4 MiB Stream hbm_shared ring buffer");
      }
    } else if (step.kind == GraphStep::Kind::StaticPredCompute) {
      last_compute_idx = static_cast<int32_t>(i);
      for (const auto& sub : step.static_pred_seg->sub_segs) {
        if (compute_static_pred_subseg_ring_need(sub) > kStreamRingBytes) {
          throw std::runtime_error("Static-CQ payload exceeds 16 MiB Stream host_shared ring buffer");
        }
        detail::validate_ccb_request_size(
            compute_static_pred_subseg_ccb_need(sub), s.ccb_size,
            "Stream::launch(StaticPredCompute)");
      }
    } else if (step.kind == GraphStep::Kind::CommLaunch) {
      auto comm_sp = step.comm_step.comm_wp.lock();
      if (!comm_sp) {
        throw std::runtime_error(
            "GraphExec::launch(): associated Comm instance has been destroyed");
      }
      const uint64_t sa = resolve_patched_addr(step.comm_step.send, ex.patch_bases);
      const uint64_t ra = resolve_patched_addr(step.comm_step.recv, ex.patch_bases);
      const bool is_patched_comm =
          step.comm_step.send.is_patched() || step.comm_step.recv.is_patched();
      if (is_variable_comm_op(step.comm_step.kind)) {
        const size_t* s_bytes = step.comm_step.var_send_bytes.data();
        const size_t* r_bytes = step.comm_step.var_recv_bytes.data();
        if (step.comm_step.comm_slice_patch_id != 0u) {
          const auto& sd = ex.comm_slice_slots[step.comm_step.comm_slice_patch_id];
          s_bytes = sd.cur_send_bytes.data();
          r_bytes = sd.cur_recv_bytes.data();
        }
        const bool require_registered =
            is_patched_comm && (step.comm_step.kind != CommOpKind::AllToAllV);
        CommInternalAccess::validate_comm_v_step_addrs(
            comm_sp, step.comm_step.kind, sa, ra, s_bytes, r_bytes,
            step.comm_step.dtype, step.comm_step.op, require_registered);
      } else {
        const bool is_inbox_op =
            step.comm_step.use_small_inbox || step.comm_step.use_small_broadcast;
        const bool require_registered = !is_inbox_op && is_patched_comm;
        CommInternalAccess::validate_comm_step_addrs(
            comm_sp, step.comm_step.kind, sa, ra,
            step.comm_step.count, step.comm_step.dtype, step.comm_step.op,
            step.comm_step.root, require_registered,
            /*skip_reg_table_check=*/is_inbox_op);
      }
      bool seen = false;
      for (size_t k = 0; k < num_unique_comms; ++k) {
        if (unique_comms[k].get() == comm_sp.get()) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        if (num_unique_comms >= unique_comms.size()) {
          throw std::logic_error(
              "Stream::launch: composite GraphExec exceeds maximum distinct Comm streams per Device");
        }
        unique_comms[num_unique_comms++] = comm_sp;
      }
      resolved_comms[i] = GraphExec::Impl::CompositeLaunchScratch::ResolvedComm{
          std::move(comm_sp), sa, ra};
    }
  }
  // Canonical total pointer order for multi-Comm flush / fault_domain sweeps.
  const std::less<const Comm::Impl*> ptr_lt{};
  for (size_t i = 1u; i < num_unique_comms; ++i) {
    auto key = std::move(unique_comms[i]);
    size_t j = i;
    while (j > 0u && ptr_lt(key.get(), unique_comms[j - 1u].get())) {
      unique_comms[j] = std::move(unique_comms[j - 1u]);
      --j;
    }
    unique_comms[j] = std::move(key);
  }

  struct CompositeFlushCtx {
    Stream::Impl* compute_impl;
    std::shared_ptr<Comm::Impl>* comms;
    detail::FailStopFlushCoordinator coord;

    void fault_domain() noexcept {
      if (compute_impl) {
        compute_impl->dev.impl().mark_faulted();
        compute_impl->quarantine_after_drain_failure();
      }
      for (size_t k = 0; k < coord.num_comms; ++k) {
        if (comms[k]) CommInternalAccess::fault_comm_stream(comms[k]);
      }
    }

    void flush() {
      coord.flush(
          [&]() { compute_impl->submit(); },
          [&](size_t k) {
            if (comms[k]) CommInternalAccess::flush_comm_stream(comms[k]);
          },
          [&]() noexcept { fault_domain(); });
    }
    static void callback(void* p) { static_cast<CompositeFlushCtx*>(p)->flush(); }
  };
  CompositeFlushCtx flush_ctx{
      &s, unique_comms.data(),
      detail::FailStopFlushCoordinator(num_unique_comms)};
  const uint32_t pre_launch_pi = s.pi;
  const uint64_t pre_launch_epoch = s.submit_epoch;
  struct FlushOnExceptionGuard {
    CompositeFlushCtx* ctx;
    uint32_t pre_pi;
    uint64_t pre_epoch;
    bool armed = true;
    ~FlushOnExceptionGuard() noexcept {
      if (!armed) return;
      const bool any_compute_touched =
          ctx->compute_impl &&
          (ctx->compute_impl->pi != pre_pi ||
           ctx->compute_impl->submit_epoch != pre_epoch ||
           ctx->compute_impl->stream_faulted);
      bool any_comm_touched = false;
      for (size_t k = 0; k < ctx->coord.num_comms; ++k) {
        if (ctx->comms[k] && CommInternalAccess::comm_stream_dirty_or_faulted(ctx->comms[k])) {
          any_comm_touched = true;
          break;
        }
      }
      if (ctx->coord.any_failed || any_compute_touched || any_comm_touched ||
          (ctx->compute_impl && ctx->compute_impl->dev.is_faulted())) {
        // Under Device-level fail-stop, never submit half-encoded cross-queue commands
        // after an exception mid-launch; fault the domain so no consumer hangs silently.
        ctx->coord.abort_domain([&]() noexcept { ctx->fault_domain(); });
      }
    }
  } flush_guard{&flush_ctx, pre_launch_pi, pre_launch_epoch, /*armed=*/true};

  // Snapshot Compute stream's pre-launch bounded synchronization frontier (own Long SO +
  // all uncovered distinct producer Long SOs, <= kNumPhysicalQueueSlots = 15) so any
  // entry-forked CommLaunch remains strictly ordered after all prior work on this stream.
  const auto entry_frontier = s.collect_frontier();

  // Execute all Compute, CommLaunch, and ComputeWaitComm steps into hardware CCBs with
  // symmetric prefix-closed visibility: Compute flushes before CommLaunch, and CommLaunch
  // flushes immediately (coalescing only adjacent CommLaunch steps on the same Comm) so
  // hardware never stalls on WAIT(unsubmitted comm) while the host encodes later steps.
  auto& step_long_so = sc.step_long_so;
  auto& step_comm_ev = sc.step_comm_ev;
  auto& inbox_consumer_head = sc.inbox_consumer_head;
  auto& inbox_consumer_next = sc.inbox_consumer_next;
  auto& step_submit_idx = sc.step_submit_idx;
  std::fill(step_long_so.begin(), step_long_so.end(), detail::LongSoRef{});
  std::fill(inbox_consumer_head.begin(), inbox_consumer_head.end(), -1);
  std::fill(inbox_consumer_next.begin(), inbox_consumer_next.end(), -1);
  std::fill(step_submit_idx.begin(), step_submit_idx.end(), -1);

  auto record_inbox_consumers = [&](size_t step_idx) {
    for (int32_t ci = inbox_consumer_head[step_idx]; ci >= 0;
         ci = inbox_consumer_next[static_cast<size_t>(ci)]) {
      CommInternalAccess::record_inbox_consumer_lso(
          resolved_comms[static_cast<size_t>(ci)].comm_sp, step_long_so[step_idx]);
    }
  };
  auto attach_inbox_consumer = [&](size_t comm_step_idx) noexcept {
    for (size_t j = comm_step_idx + 1u; j < nsteps; ++j) {
      if (ex.steps[j].kind != GraphStep::Kind::Compute &&
          ex.steps[j].kind != GraphStep::Kind::StaticPredCompute) {
        continue;
      }
      inbox_consumer_next[comm_step_idx] = inbox_consumer_head[j];
      inbox_consumer_head[j] = static_cast<int32_t>(comm_step_idx);
      break;
    }
  };
  const uint64_t replay_token_base =
      (reinterpret_cast<uintptr_t>(&ex) ^ (static_cast<uint64_t>(nsteps) << 32)) << 16;
  const int32_t pre_graph_submit_idx =
      (s.profiler != nullptr) ? s.profiler->last_submit_idx() : -1;

  ProfilerReplayGuard replay_guard(s.profiler, ex.graph_id);
  // Wave-batched Compute+Comm submission for single-Compute-stream composite graphs:
  //   - Wave 0 flushes immediately after the first CommLaunch so MME/TPC/NIC start
  //     within ~20 us (zero startup bubble).
  //   - Subsequent waves batch up to `kLaunchWaveSteps` steps (Compute + Comm CCBs) and
  //     flush atomically via `flush_ctx.flush()` (Compute CCB first, Comm CCB second ->
  //     strictly prefix-closed and deadlock-free; capacity drain also calls `flush_ctx`).
  //   - When multiple Compute streams share `static_cq.arbiter`, fall back to per-step flush.
  constexpr size_t kLaunchWaveSteps = 16u;
  const bool wave_batch_ok =
      (s.dev.impl().static_cq.active_compute_streams.load(std::memory_order_acquire) <= 1u);
  bool wave0_flushed = false;
  size_t steps_in_wave = 0u;
  for (size_t i = 0; i < nsteps; ++i) {
    const auto& step = ex.steps[i];
    if (step.kind == GraphStep::Kind::Compute) {
      const uint64_t comp_pre_ns = (s.profiler != nullptr) ? detail::monotonic_now_ns() : 0ull;
      launch_single_compute_seg(*step.compute_seg, exec_sp, /*do_submit=*/false,
                                &CompositeFlushCtx::callback, &flush_ctx);
      if (s.profiler != nullptr) {
        const detail::HwWorkMetrics resolved =
            step.compute_seg->patched_work.empty()
                ? step.compute_seg->work
                : detail::resolve_graph_work(step.compute_seg->work,
                                             step.compute_seg->patched_work,
                                             ex.patch_bases,
                                             s.dev.props().sram_base, s.dev.props().sram_size);
        step_submit_idx[i] = s.profiler->on_hw_submit(
            s.expected_target, step.compute_seg->num_mme_ops,
            step.compute_seg->num_tpc_ops, step.compute_seg->num_edma_ops,
            /*is_comm=*/false, 0u, static_cast<int32_t>(i),
            s.submitted_expected_target,
            &resolved, false, -1, 0ull, false, comp_pre_ns, step.label.c_str());
      }
      step_long_so[i] = s.current_long_so();
      record_inbox_consumers(i);
      ++steps_in_wave;
    } else if (step.kind == GraphStep::Kind::StaticPredCompute) {
      int32_t sidx = -1;
      s.dispatch_static_pred_seg(*step.static_pred_seg, exec_sp, {}, {},
                                 /*do_submit=*/false,
                                 &CompositeFlushCtx::callback, &flush_ctx,
                                 static_cast<int32_t>(i), &sidx, step.label.c_str());
      step_submit_idx[i] = sidx;
      step_long_so[i] = s.current_long_so();
      record_inbox_consumers(i);
      ++steps_in_wave;
    } else if (step.kind == GraphStep::Kind::CommLaunch) {
      detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> wait_refs;
      bool waits_on_in_graph_compute = false;
      for (int32_t w : step.comm_step.wait_steps) {
        const size_t wu = static_cast<size_t>(w);
        if (ex.steps[wu].kind == GraphStep::Kind::Compute ||
            ex.steps[wu].kind == GraphStep::Kind::StaticPredCompute) {
          waits_on_in_graph_compute = true;
        }
        wait_refs.merge(step_long_so[wu]);
      }
      if (!waits_on_in_graph_compute) {
        wait_refs.merge_from(entry_frontier);
      }
      const bool next_same_comm =
          (i + 1u < nsteps &&
           ex.steps[i + 1u].kind == GraphStep::Kind::CommLaunch &&
           resolved_comms[i + 1u].comm_sp.get() == resolved_comms[i].comm_sp.get());
      const bool wave_boundary =
          !wave_batch_ok || (!wave0_flushed && !next_same_comm) ||
          (steps_in_wave >= kLaunchWaveSteps && !next_same_comm);
      // Prefix-closed visibility (P0-4): whenever flushing this Comm step, submit Compute
      // first so no sibling Comm stream ever observes an unsubmitted Compute target.
      if (wave_boundary && s.pi != s.submitted_pi) {
        s.submit();
      }
      const bool submit_comm = wave_boundary && !next_same_comm;
      Event ev_comm;
      if (step.comm_step.use_small_inbox) {
        ev_comm = CommInternalAccess::enqueue_small_inbox_async(
            resolved_comms[i].comm_sp,
            resolved_comms[i].send_addr, resolved_comms[i].recv_addr,
            step.comm_step.count, step.comm_step.dtype, step.comm_step.op,
            wait_refs.data(), wait_refs.size(),
            static_cast<int32_t>(step.comm_step.small_inbox_slot),
            submit_comm, &CompositeFlushCtx::callback, &flush_ctx,
            /*prevalidated=*/true);
        attach_inbox_consumer(i);
      } else if (step.comm_step.use_small_broadcast) {
        ev_comm = CommInternalAccess::enqueue_small_broadcast_async(
            resolved_comms[i].comm_sp,
            resolved_comms[i].send_addr,
            step.comm_step.count, step.comm_step.dtype, step.comm_step.root,
            wait_refs.data(), wait_refs.size(),
            static_cast<int32_t>(step.comm_step.small_inbox_slot),
            submit_comm, &CompositeFlushCtx::callback, &flush_ctx,
            /*prevalidated=*/true);
        if (CommInternalAccess::comm_rank(resolved_comms[i].comm_sp) != step.comm_step.root) {
          attach_inbox_consumer(i);
        }
      } else if (is_variable_comm_op(step.comm_step.kind)) {
        const bool is_patched_comm =
            step.comm_step.send.is_patched() || step.comm_step.recv.is_patched();
        const bool is_dynamic_slice = (step.comm_step.comm_slice_patch_id != 0u);
        const size_t* s_bytes = step.comm_step.var_send_bytes.data();
        const size_t* r_bytes = step.comm_step.var_recv_bytes.data();
        if (is_dynamic_slice) {
          const auto& sd = ex.comm_slice_slots[step.comm_step.comm_slice_patch_id];
          s_bytes = sd.cur_send_bytes.data();
          r_bytes = sd.cur_recv_bytes.data();
        }
        const bool recv_is_patched = step.comm_step.recv.is_patched();
        const bool can_cache_vas =
            !recv_is_patched && !(step.comm_step.kind == CommOpKind::AllToAllV && is_dynamic_slice);
        const bool allow_dyn_va =
            !is_patched_comm || (step.comm_step.kind == CommOpKind::AllToAllV);
        ev_comm = CommInternalAccess::enqueue_comm_v_step_async(
            resolved_comms[i].comm_sp, step.comm_step.kind,
            resolved_comms[i].send_addr, resolved_comms[i].recv_addr,
            s_bytes, r_bytes, step.comm_step.dtype, step.comm_step.op,
            wait_refs.data(), wait_refs.size(),
            can_cache_vas ? &step.comm_step.has_cached_peer_vas : nullptr,
            can_cache_vas ? step.comm_step.cached_peer_recv_vas.data() : nullptr,
            allow_dyn_va,
            submit_comm, &CompositeFlushCtx::callback, &flush_ctx,
            /*prevalidated=*/true);
      } else {
        const bool is_patched_comm =
            step.comm_step.send.is_patched() || step.comm_step.recv.is_patched();
        ev_comm = CommInternalAccess::enqueue_comm_step_async(
            resolved_comms[i].comm_sp, step.comm_step.kind,
            resolved_comms[i].send_addr, resolved_comms[i].recv_addr,
            step.comm_step.count, step.comm_step.dtype, step.comm_step.op,
            step.comm_step.root,
            wait_refs.data(), wait_refs.size(),
            is_patched_comm ? nullptr : &step.comm_step.has_cached_peer_vas,
            is_patched_comm ? nullptr : step.comm_step.cached_peer_recv_vas.data(),
            /*allow_dynamic_va_exchange=*/!is_patched_comm,
            submit_comm, &CompositeFlushCtx::callback, &flush_ctx,
            /*prevalidated=*/true);
      }
      if (submit_comm) {
        if (num_unique_comms > 1u) {
          // Ensure any other deferred Comms in this wave also flush in canonical order.
          flush_ctx.flush();
        }
        wave0_flushed = true;
        steps_in_wave = 0u;
      } else {
        ++steps_in_wave;
      }
      step_long_so[i] = StreamInternalAccess::event_long_so(ev_comm);
      step_comm_ev[i] = std::move(ev_comm);
      if (s.profiler != nullptr) {
        uint64_t prof_comm_bytes = step.comm_step.send_bytes;
        if (is_variable_comm_op(step.comm_step.kind) && step.comm_step.comm_slice_patch_id != 0u) {
          const auto& sd = ex.comm_slice_slots[step.comm_step.comm_slice_patch_id];
          uint64_t tot_bytes = 0ull;
          for (uint32_t r = 0u; r < sd.world_size; ++r) tot_bytes += sd.cur_send_bytes[r];
          prof_comm_bytes = tot_bytes;
        }
        int32_t fork_submit_idx = pre_graph_submit_idx;
        for (int32_t w : step.comm_step.wait_steps) {
          const size_t wu = static_cast<size_t>(w);
          if ((ex.steps[wu].kind == GraphStep::Kind::Compute ||
               ex.steps[wu].kind == GraphStep::Kind::StaticPredCompute) &&
              step_submit_idx[wu] > fork_submit_idx) {
            fork_submit_idx = step_submit_idx[wu];
          }
        }
        s.profiler->on_comm_fork(replay_token_base + static_cast<uint64_t>(i),
                                 prof_comm_bytes, fork_submit_idx);
      }
    } else {
      const size_t w = static_cast<size_t>(step.wait_comm_step);
      const detail::LongSoRef& comm_ref = step_long_so[w];
      const bool has_later_compute = (static_cast<int32_t>(i) < last_compute_idx);
      if (comm_ref.valid()) {
        s.ensure_ccb_space(512u, &CompositeFlushCtx::callback, &flush_ctx);
        Stream::Impl::CcbTxGuard tx(s);
        s.emit_wait_long_so(comm_ref, s.hw_wait_fence_id, /*do_submit=*/false);
        tx.commit();
      }
      if (s.profiler != nullptr) {
        const auto& cstep = ex.steps[w].comm_step;
        uint64_t prof_comm_bytes = cstep.send_bytes;
        if (is_variable_comm_op(cstep.kind) && cstep.comm_slice_patch_id != 0u) {
          const auto& sd = ex.comm_slice_slots[cstep.comm_slice_patch_id];
          uint64_t tot_bytes = 0ull;
          for (uint32_t r = 0u; r < sd.world_size; ++r) tot_bytes += sd.cur_send_bytes[r];
          prof_comm_bytes = tot_bytes;
        }
        const uint64_t pre_ns = detail::monotonic_now_ns();
        const uint64_t comm_t = s.emit_empty_barrier(
            /*do_submit=*/false, &CompositeFlushCtx::callback, &flush_ctx);
        step_submit_idx[i] = s.profiler->on_comm_join(
            replay_token_base + static_cast<uint64_t>(w), comm_t,
            prof_comm_bytes,
            static_cast<int32_t>(i), s.submitted_expected_target,
            /*require_pending_fork=*/false, pre_ns, step.label.c_str());
      }
      if (!has_later_compute) {
        s.merge_pending_wait_flattened(step_comm_ev[w]);
      }
    }
  }
  flush_guard.armed = false;
  flush_ctx.flush();
}

void Stream::copy_h2d(uint64_t dst_dev, uint64_t src_host_dev_va, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_h2d() requires a StreamKind::DmaH2D stream");
  }
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_dev, bytes, "Stream::copy_h2d(dst)");
  detail::validate_dma_range(src_host_dev_va, bytes, "Stream::copy_h2d(src)");
  detail::for_each_pdma_chunk(bytes, [&](size_t off, size_t chunk) {
    s.submit_pdma(src_host_dev_va + off, dst_dev + off, chunk,
                  PDMA_DIR_HOST2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/false);
  });
}

void Stream::copy_d2h(uint64_t dst_host_dev_va, uint64_t src_dev, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaD2H) {
    throw std::logic_error("copy_d2h() requires a StreamKind::DmaD2H stream");
  }
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_host_dev_va, bytes, "Stream::copy_d2h(dst)");
  detail::validate_dma_range(src_dev, bytes, "Stream::copy_d2h(src)");
  detail::for_each_pdma_chunk(bytes, [&](size_t off, size_t chunk) {
    s.submit_pdma(src_dev + off, dst_host_dev_va + off, chunk,
                  PDMA_DIR_DEV2HOST, SCAL_PDMA_RX_GROUP, /*is_memset=*/false);
  });
}

void Stream::copy_h2d_batch(const PdmaCopyDesc* descs, size_t count) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_h2d_batch() requires a StreamKind::DmaH2D stream");
  }
  if (count == 0u) return;
  if (!descs) {
    throw std::invalid_argument("copy_h2d_batch(): null descriptor array");
  }
  s.submit_pdma_batch(descs, count, PDMA_DIR_HOST2DEV, SCAL_PDMA_TX_DATA_GROUP);
}

void Stream::copy_d2h_batch(const PdmaCopyDesc* descs, size_t count) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaD2H) {
    throw std::logic_error("copy_d2h_batch() requires a StreamKind::DmaD2H stream");
  }
  if (count == 0u) return;
  if (!descs) {
    throw std::invalid_argument("copy_d2h_batch(): null descriptor array");
  }
  s.submit_pdma_batch(descs, count, PDMA_DIR_DEV2HOST, SCAL_PDMA_RX_GROUP);
}

void Stream::copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_d2d() requires a StreamKind::DmaH2D stream");
  }
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_dev, bytes, "Stream::copy_d2d(dst)");
  detail::validate_dma_range(src_dev, bytes, "Stream::copy_d2d(src)");
  // PDMA H2D/D2D transfers do not carry an intra-engine RAW barrier between
  // consecutive PDMA_BATCH_TRANSFER commands; insert an on-device hardware Long SO
  // self-wait (zero host blocking) so chained H2D -> D2D -> D2D stays strictly FIFO (L0-20).
  if (s.expected_target > s.completed_target && !s.poll_target(s.expected_target)) {
    s.require_healthy("Stream::copy_d2d");
    s.drain_for_cg_cap(1u);
    s.ensure_ccb_space(512u);
    Stream::Impl::CcbTxGuard tx(s);
    s.emit_wait_long_so(s.current_long_so(), s.hw_wait_fence_id, /*do_submit=*/false);
    tx.commit();
  }
  detail::for_each_pdma_chunk(bytes, [&](size_t off, size_t chunk) {
    s.submit_pdma(src_dev + off, dst_dev + off, chunk,
                  PDMA_DIR_DEV2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/false);
  });
}

void Stream::memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("memset_u32() requires a StreamKind::DmaH2D stream");
  }
  if (bytes == 0u) return;
  detail::validate_dma_range(dst_dev, bytes, "Stream::memset_u32(dst)");
  if ((bytes & 3u) != 0u || (dst_dev & 3u) != 0u) {
    throw std::invalid_argument(
        "Stream::memset_u32: dst_dev and bytes must be 4-byte aligned for 32-bit memset");
  }
  // Gaudi2 PDMA memset replicates the full 64-bit src_addr payload across 8B beats.
  const uint64_t pattern64 =
      (static_cast<uint64_t>(value) << 32) | static_cast<uint64_t>(value);
  detail::for_each_pdma_chunk(bytes, [&](size_t off, size_t chunk) {
    s.submit_pdma(pattern64, dst_dev + off, chunk,
                  PDMA_DIR_DEV2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/true);
  });
}

Event Stream::record() {
  auto& s = require_live(impl_);
  if (s.capture_graph) {
    (void)GraphInternalAccess::seal_compute_segment(*s.capture_graph);
    auto frontier = std::make_shared<std::vector<int32_t>>(
        GraphInternalAccess::compute_frontier(*s.capture_graph));
    return Event(s.dev.impl().device_uid,
                 GraphInternalAccess::graph_id(*s.capture_graph),
                 /*capture_origin_kind=*/1u,
                 impl_,
                 std::move(frontier));
  }
  if (s.attached_capture_graph_id.load(std::memory_order_acquire) != 0u) {
    std::lock_guard<std::mutex> lk(s.capture_attach_mu);
    const uint64_t rec_att_gid = s.attached_capture_graph_id.load(std::memory_order_acquire);
    if (rec_att_gid != 0u) {
      auto origin = s.attached_capture_origin.lock();
      if (!origin || !origin->capture_graph ||
          GraphInternalAccess::graph_id(*origin->capture_graph) != rec_att_gid) {
        s.clear_capture_attachment_locked();
        throw std::logic_error(
            "Stream::record(): Comm stream capture attachment expired");
      }
      auto frontier = std::make_shared<std::vector<int32_t>>();
      if (s.attached_last_comm_step >= 0) {
        frontier->push_back(s.attached_last_comm_step);
      }
      for (int32_t w : s.attached_pending_waits) {
        if (std::find(frontier->begin(), frontier->end(), w) == frontier->end()) {
          frontier->push_back(w);
        }
      }
      return Event(s.dev.impl().device_uid,
                   rec_att_gid,
                   /*capture_origin_kind=*/2u,
                   impl_,
                   std::move(frontier));
    }
  }
  s.require_healthy("Stream::record");
  s.flush_eager_batch();
  // Ensure every publicly recorded Event corresponds to commands already submitted to
  // hardware so cross-thread Event::sync()/is_complete() never hangs on an unsubmitted tail.
  (void)s.submit_if_dirty();
  return StreamInternalAccess::record_no_flush(*this);
}

void Stream::wait(const Event& ev) {
  auto& self = require_live(impl_);
  if (!ev.valid()) return;

  auto merge_frontier = [](std::vector<int32_t>& dst, const Event& e) {
    if (!e.capture_frontier_) return;
    for (int32_t idx : *e.capture_frontier_) {
      if (std::find(dst.begin(), dst.end(), idx) == dst.end()) {
        dst.push_back(idx);
      }
    }
  };

  // --- Fork-Join Stream Capture Event handling ---
  if (ev.capture_graph_id_ != 0u) {
    // 1. Origin capturing Compute stream -> JOIN Comm frontier back into Compute!
    if (self.capture_graph) {
      if (ev.capture_graph_id_ != GraphInternalAccess::graph_id(*self.capture_graph)) {
        throw std::logic_error(
            "Stream::wait(): capture Event belongs to a different Graph capture");
      }
      if (auto src = ev.impl_.lock(); src.get() == &self) {
        return;  // Same stream no-op.
      }
      if (ev.capture_frontier_) {
        for (int32_t step_idx : *ev.capture_frontier_) {
          if (GraphInternalAccess::is_comm_launch_step(*self.capture_graph, step_idx)) {
            (void)GraphInternalAccess::add_compute_wait_comm_step(*self.capture_graph, step_idx);
          }
        }
      }
      return;
    }

    // 2. Already capture-attached Comm stream -> additional Fork or Comm -> Comm handoff.
    {
      std::lock_guard<std::mutex> lk(self.capture_attach_mu);
      const uint64_t wait_att_gid = self.attached_capture_graph_id.load(std::memory_order_acquire);
      if (wait_att_gid != 0u) {
        if (ev.capture_graph_id_ != wait_att_gid) {
          throw std::logic_error(
              "Stream::wait(): cannot mix two different Graph captures on Comm::stream()");
        }
        auto origin = self.attached_capture_origin.lock();
        if (!origin || !origin->capture_graph ||
            GraphInternalAccess::graph_id(*origin->capture_graph) != wait_att_gid) {
          self.clear_capture_attachment_locked();
          throw std::logic_error(
              "Stream::wait(): Comm stream capture attachment expired");
        }
        if (auto src = ev.impl_.lock(); src.get() == &self) {
          return;  // Same stream no-op.
        }
        merge_frontier(self.attached_pending_waits, ev);
        return;
      }
    }

    // 3. Unattached stream waiting on a capture-token Event -> FORK onto Comm::stream()!
    if (self.kind != StreamKind::Comm) {
      throw std::logic_error(
          "Stream::wait(): Fork-Join capture only supports forking onto Comm::stream()");
    }
    auto src = ev.impl_.lock();
    std::shared_ptr<Stream::Impl> origin;
    if (src && ev.capture_origin_kind_ == 1u) {
      origin = src;
    } else if (src && ev.capture_origin_kind_ == 2u) {
      std::lock_guard<std::mutex> slk(src->capture_attach_mu);
      origin = src->attached_capture_origin.lock();
    }
    if (!origin || !origin->capture_graph ||
        GraphInternalAccess::graph_id(*origin->capture_graph) != ev.capture_graph_id_) {
      throw std::logic_error(
          "Stream::wait(): cannot wait on a capture Event after capture has ended");
    }
    if (origin->dev.impl().device_uid != self.dev.impl().device_uid) {
      throw std::invalid_argument(
          "Stream::wait(): Fork-Join capture requires Comm::stream() on the same Device");
    }
    {
      std::lock_guard<std::mutex> lk(self.capture_attach_mu);
      self.attached_capture_origin = origin;
      self.attached_pending_waits.clear();
      self.attached_last_comm_step = -1;
      merge_frontier(self.attached_pending_waits, ev);
      self.attached_capture_graph_id.store(ev.capture_graph_id_, std::memory_order_release);
    }
    origin->attached_comm_streams.push_back(impl_);
    return;
  }

  // --- Eager Event handling ---
  if (self.capture_graph ||
      self.attached_capture_graph_id.load(std::memory_order_acquire) != 0u) {
    throw std::logic_error("Cannot wait on an external Eager Event while capturing");
  }
  self.flush_eager_batch();
  if (ev.target_ != 0u) {
    const bool already_done =
        ev.completion_ &&
        ev.completion_->completed_target.load(std::memory_order_acquire) >= ev.target_;
    auto wait_producer_non_live = [&](detail::StreamLifecyclePhase ph) {
      if (ph == detail::StreamLifecyclePhase::Completed) return;
      if (ph == detail::StreamLifecyclePhase::Failed) {
        throw std::runtime_error(
            "Stream::wait() failed: producer Stream faulted or failed to drain");
      }
      if (ph == detail::StreamLifecyclePhase::Draining) {
        const auto term = ev.completion_->wait_terminal(10'000'000ULL);
        if (term == detail::StreamLifecyclePhase::Completed) return;
        if (term == detail::StreamLifecyclePhase::Failed) {
          throw std::runtime_error(
              "Stream::wait() failed: producer Stream failed to drain during destruction");
        }
        throw std::runtime_error(
            "Stream::wait() timed out waiting for producer Stream to finish draining");
      }
    };
    if (!already_done) {
      const auto ph = ev.completion_ ? ev.completion_->current_phase()
                                     : detail::StreamLifecyclePhase::Completed;
      if (ph != detail::StreamLifecyclePhase::Live) {
        wait_producer_non_live(ph);
      } else {
        auto src = ev.impl_.lock();
        if (!src) {
          if (ev.completion_) wait_producer_non_live(ev.completion_->current_phase());
        } else if (src.get() != &self) {
          if (!src->observe_poll_target(ev.target_)) {
            if (ev.device_uid_ != self.dev.impl().device_uid) {
              src->observe_wait_target(ev.target_, 10'000'000ULL);
            } else {
              // Same-device cross-stream: pure hardware 60-bit Long Monitor + SW-67146 WA + FENCE_WAIT.
              self.require_healthy("Stream::wait");
              self.ensure_ccb_space(512u);
              const detail::LongSoRef ref{ev.long_so_sm_base_, ev.long_so_sm_idx_,
                                          ev.long_so_idx_, ev.target_};
              Stream::Impl::CcbTxGuard tx(self);
              self.emit_wait_long_so(ref, self.hw_wait_fence_id, /*do_submit=*/true);
              tx.commit();
              Event leaf = ev;
              leaf.extra_deps_.reset();
              self.pending_waits.merge_leaf(ev.device_uid_, ev.long_so_sm_idx_,
                                            ev.long_so_idx_, ev.target_, std::move(leaf));
            }
          }
        }
      }
    }
  }
  // Eager Fork-Join profiler attribution runs OUTSIDE `if (ev.target_ != 0)` and
  // `if (!already_done)` so already-completed forks/joins, first-op forks, and
  // events whose producer Comm stream already exited still attribute cleanly
  // (and never emit hardware wait commands when already_done).
  if (ev.valid_ && ev.device_uid_ == self.dev.impl().device_uid) {
    if (self.kind == StreamKind::Comm) {
      if (auto src = ev.impl_.lock(); src && src.get() != &self && src->kind == StreamKind::Compute) {
        if (auto fs = src->get_prof_fork_state()) {
          const uint64_t seq =
              self.eager_prof_fork_seq.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
          const uint64_t raw_tok =
              (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&self)) << 20) ^ seq;
          const uint64_t tok = raw_tok ? raw_tok : 1ull;
          self.eager_prof_comm_bytes.store(0ull, std::memory_order_relaxed);
          self.eager_prof_fork_token.store(tok, std::memory_order_release);
          fs->record_fork_latest(tok, 0ull);
        }
      }
    } else if (self.kind == StreamKind::Compute && self.profiler != nullptr &&
               ev.prof_comm_token_ != 0ull &&
               self.profiler->has_pending_fork(ev.prof_comm_token_)) {
      const uint64_t pre_ns = detail::monotonic_now_ns();
      const uint64_t comm_t = self.emit_empty_barrier(/*do_submit=*/true);
      (void)self.profiler->on_comm_join(ev.prof_comm_token_, comm_t,
                                        ev.prof_comm_bytes_, -1, self.submitted_expected_target,
                                        /*require_pending_fork=*/true, pre_ns);
    }
  }
  if (ev.extra_deps_) {
    for (const auto& dep : *ev.extra_deps_) {
      wait(dep);
    }
  }
}

void Stream::sync(uint64_t timeout_us) {
  sync_stream_impl(require_live(impl_), timeout_us);
}

namespace detail {

uint64_t stream_submit_epoch(const Stream& s) noexcept {
  return StreamInternalAccess::submit_epoch(s);
}
bool stream_is_faulted(const Stream& s) noexcept {
  return StreamInternalAccess::is_faulted(s);
}
StreamWorkEpoch stream_work_epoch(const Stream& s) noexcept {
  StreamWorkEpoch out{};
  StreamInternalAccess::work_epoch(s, out.expected_target, out.external_wait_gen,
                                   out.has_eager_batch);
  return out;
}
size_t stream_pdma_batch_max_descs(const Stream& s) noexcept {
  return StreamInternalAccess::pdma_batch_max_descs(s);
}
void stream_fault_and_quarantine(Stream& s) noexcept {
  StreamInternalAccess::fault_and_quarantine(s);
}
void stream_prepare_wait_producer(Stream& consumer, const Stream& producer) {
  StreamInternalAccess::prepare_wait_producer(consumer, producer);
}
Event stream_record_and_wait_prepared_noexcept(Stream& producer,
                                               Stream& consumer) noexcept {
  return StreamInternalAccess::record_and_wait_prepared_noexcept(producer, consumer);
}
Event stream_record_submitted_noexcept(Stream& s) noexcept {
  return StreamInternalAccess::record_submitted_noexcept(s);
}

}  // namespace detail

}  // namespace gaudirt
