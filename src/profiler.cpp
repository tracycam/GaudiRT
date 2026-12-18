// SPDX-License-Identifier: Apache-2.0
// Native hardware completion-group timestamp profiler for Gaudi2 (hlthunk + SCAL).
#include "gaudirt/profiler.hpp"

#include <hlthunk.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "internal.hpp"
#include "profiler_math.hpp"
#include "static_pred_plan.hpp"

namespace gaudirt {

namespace {

size_t align_up_sz(size_t v, size_t a) noexcept {
  return (v + a - 1u) & ~(a - 1u);
}

struct ScopeRec {
  std::string name;
  ProfCategory category = ProfCategory::Other;
  int32_t parent_idx = -1;
  uint64_t host_begin_ns = 0;
  uint64_t host_end_ns = 0;
  uint64_t target_before = 0;
  uint64_t flops = 0;
  uint64_t hbm_bytes = 0;
  uint64_t comm_bytes = 0;
  bool closed = false;
};

struct SubmitRec {
  uint64_t target = 0;
  uint64_t host_submit_ns = 0;
  uint32_t ts_idx = UINT32_MAX;
  bool ts_registered = false;
  int32_t leaf_scope_idx = -1;
  size_t mme_ops = 0;
  size_t tpc_ops = 0;
  size_t edma_ops = 0;
  bool is_comm = false;
  uint64_t comm_bytes = 0;
  bool comm_has_fork = false;
  int32_t comm_fork_submit_idx = -1;
  uint64_t comm_fork_host_ns = 0;
  int32_t graph_step_idx = -1;
  uint32_t graph_replay_id = 0;
  uint64_t graph_id = 0;
  bool has_work = false;
  bool is_profiler_overhead = false;
  detail::HwWorkMetrics work{};
  std::vector<detail::PredMmeSnapRef> pred_mme_refs;
};

struct StagedCommHwInterval {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint64_t start_target = 0;
  uint64_t rtr_end_target = 0;
  uint64_t end_target = 0;
  uint64_t tx_bytes = 0;
};

struct CommHwIntervalRec {
  uint32_t start_ts_idx = UINT32_MAX;
  uint32_t rtr_ts_idx = UINT32_MAX;
  uint32_t end_ts_idx = UINT32_MAX;
  uint64_t tx_bytes = 0;
  bool has_rtr = false;
  bool registered = false;
};

}  // namespace

struct StreamProfiler::Impl {
  static constexpr uint32_t kMaxHwTimestampsCap = 16u * 1024u * 1024u;
  // Declared first so the external Profiler lease is released last.
  detail::DeviceLease external_lease;
  const Device& dev;
  std::weak_ptr<void> stream_wp;
  StreamProfiler* owner = nullptr;
  uint32_t max_hw_timestamps = 65536u;
  std::atomic<bool> enabled{false};

  int fd = -1;
  uint64_t ts_handle = 0;
  volatile uint64_t* ts_buf = nullptr;
  size_t ts_mmap_bytes = 0;
  uint32_t ts_capacity = 0;
  bool uses_cached_ts_pool = false;
  std::string ts_pool_error;
  std::atomic<uint32_t> ts_next{0};
  std::atomic<uint64_t> ts_overflow{0};

  std::vector<ScopeRec> scopes;
  std::vector<int32_t> scope_stack;
  std::vector<SubmitRec> submits;
  std::shared_ptr<detail::ProfilerForkState> fork_state =
      std::make_shared<detail::ProfilerForkState>();
  std::mutex comm_obs_mu;
  std::shared_ptr<Stream> comm_obs_stream;
  std::vector<StagedCommHwInterval> staged_comm_hw;
  std::vector<CommHwIntervalRec> comm_hw_intervals;
  // Lazy 4 MiB HBM snapshot pool for Pass-2 exact predicated MME FLOPs resolution
  // (0 bytes allocated when profiler is never enabled or no predicated MME runs).
  static constexpr uint32_t kMaxPredSnapLines = 16384u;
  Buffer pred_snap_buf;
  uint32_t pred_snap_next = 0;
  size_t next_ts_reg_idx = 0;
  uint32_t active_graph_replay_id = 0;
  uint64_t active_graph_id = 0;
  uint32_t total_graph_replays = 0;

  Impl(const Device& d, Stream& s, StreamProfiler* self, uint32_t max_ts)
      : external_lease(d.impl().lifetime, detail::DeviceResourceKind::Profiler,
                       "StreamProfiler::create"),
        dev(d),
        stream_wp(StreamInternalAccess::weak_impl_token(s)),
        owner(self),
        max_hw_timestamps(std::max<uint32_t>(max_ts, 64u)) {
    fd = d.impl().fd;
  }

  // Bounded host MSI-X user-interrupt delivery drain timeout after the device CQ counter
  // has already reached `target` (Pitfall #40). Distinct from device `wait_target` timeout.
  static constexpr uint64_t kTsIrqDrainTimeoutNs = 50'000'000ull;

  static bool ts_value_ready(uint64_t v) noexcept {
    // hlthunk_register_timestamp_interrupt initializes pending slots to TS_NOT_EXP_VAL
    // (0 on this kernel; also guard UINT64_MAX sentinel).
    return v != 0ull && v != UINT64_MAX;
  }

  bool wait_ts_slot_ready(uint32_t idx, uint64_t& deadline_ns, uint64_t timeout_ns) const noexcept {
    if (ts_buf == nullptr || idx >= ts_capacity) return true;
    if (ts_value_ready(ts_buf[idx])) return true;
    if (timeout_ns == 0ull || dev.is_faulted()) return false;
    if (deadline_ns == 0ull) {
      const uint64_t now = detail::monotonic_now_ns();
      deadline_ns = (now > UINT64_MAX - timeout_ns) ? UINT64_MAX : (now + timeout_ns);
    }
    uint32_t spins = 0u;
    while (!ts_value_ready(ts_buf[idx])) {
      if (dev.is_faulted() || detail::monotonic_now_ns() >= deadline_ns) return false;
      if (++spins >= 64u) {
        std::this_thread::yield();
      }
    }
    return true;
  }

  // O(N), zero-allocation drain for registered timestamp slots whose owning CQ target has
  // already been waited on. Must be called without holding `comm_obs_mu`.
  bool drain_registered_ts(bool include_submits,
                           const std::vector<CommHwIntervalRec>* comm_ivs,
                           uint64_t timeout_ns = kTsIrqDrainTimeoutNs) const noexcept {
    if (ts_buf == nullptr) return true;
    uint64_t deadline_ns = 0ull;
    if (include_submits) {
      for (const auto& s : submits) {
        if (s.ts_registered && !wait_ts_slot_ready(s.ts_idx, deadline_ns, timeout_ns)) {
          return false;
        }
      }
    }
    if (comm_ivs != nullptr) {
      for (const auto& iv : *comm_ivs) {
        if (!iv.registered) continue;
        if (!wait_ts_slot_ready(iv.start_ts_idx, deadline_ns, timeout_ns) ||
            (iv.has_rtr && !wait_ts_slot_ready(iv.rtr_ts_idx, deadline_ns, timeout_ns)) ||
            !wait_ts_slot_ready(iv.end_ts_idx, deadline_ns, timeout_ns)) {
          return false;
        }
      }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
  }

  bool dev_alive() const noexcept {
    const auto& lt = external_lease.state();
    return !lt || lt->is_alive_for_teardown();
  }

  std::shared_ptr<void> try_lock_live_stream() const noexcept {
    return dev_alive() ? stream_wp.lock() : nullptr;
  }

  void detach_from_device_and_stream() noexcept {
    const auto& lt = external_lease.state();
    const bool dev_alive = !lt || lt->is_alive_for_teardown();
    if (dev_alive) {
      {
        std::lock_guard<std::mutex> plk(dev.impl().active_profiler_mu);
        auto cur = dev.impl().active_profiler_wp.lock();
        if (!cur || cur.get() == this) {
          dev.impl().active_profiler_wp.reset();
          dev.impl().active_profiler_enabled.store(false, std::memory_order_release);
        }
      }
      if (enabled.exchange(false, std::memory_order_acq_rel)) {
        if (fork_state) {
          fork_state->set_active(false);
          fork_state->clear();
        }
        StreamInternalAccess::clear_profiler_by_token(stream_wp, owner);
      }
    } else {
      enabled.store(false, std::memory_order_release);
      if (fork_state) {
        fork_state->set_active(false);
      }
    }
  }

  ~Impl() {
    const auto& lt = external_lease.state();
    const bool alive = !lt || lt->is_alive_for_teardown();
    if (alive) {
      detach_from_device_and_stream();
      bool main_drained = !dev.is_faulted();
      if (main_drained && ts_next.load(std::memory_order_relaxed) > 0u) {
        if (auto sp = stream_wp.lock()) {
          if (StreamInternalAccess::is_capturing_by_token(sp)) {
            main_drained = false;
          } else {
            try {
              StreamInternalAccess::sync_by_token(sp);
            } catch (...) {
              main_drained = false;
            }
          }
        }
      }
      // Drain and destroy observer stream strictly OUTSIDE comm_obs_mu to prevent
      // hardware-mediated deadlock against concurrent Comm submissions.
      bool obs_drained = !dev.is_faulted();
      std::shared_ptr<Stream> obs_drop;
      std::vector<CommHwIntervalRec> obs_ivs_drop;
      {
        std::lock_guard<std::mutex> lk(comm_obs_mu);
        obs_drop = std::move(comm_obs_stream);
        obs_ivs_drop = std::move(comm_hw_intervals);
      }
      if (obs_drop) {
        if (obs_drained) {
          try {
            obs_drop->sync();
          } catch (...) {
            obs_drained = false;
          }
        }
        obs_drop.reset();
      }
      bool safe_to_release = main_drained && obs_drained && !dev.is_faulted();
      if (safe_to_release && ts_next.load(std::memory_order_relaxed) > 0u) {
        // Ensure pending kernel IRQ timestamp stores have landed before recycling/unmapping ts_buf.
        safe_to_release = drain_registered_ts(/*include_submits=*/true, &obs_ivs_drop);
      }
      if (uses_cached_ts_pool) {
        if (safe_to_release) {
          std::lock_guard<std::mutex> plk(dev.impl().active_profiler_mu);
          auto& cp = dev.impl().ts_pool;
          if (cp.handle == ts_handle && cp.buf == ts_buf) {
            cp.leased = false;
          }
        }
        uses_cached_ts_pool = false;
        ts_buf = nullptr;
        ts_mmap_bytes = 0u;
      } else if (ts_buf != nullptr && ts_mmap_bytes > 0u) {
        if (safe_to_release) {
          ::munmap(const_cast<uint64_t*>(ts_buf), ts_mmap_bytes);
        }
        ts_buf = nullptr;
        ts_mmap_bytes = 0u;
      }
    } else {
      std::fprintf(stderr,
                   "[GaudiRT FATAL] ~StreamProfiler(uid=%llu) outlived owning Device; "
                   "skipping active_profiler/stream detach and ts_pool release to prevent UAF\n",
                   static_cast<unsigned long long>(lt->device_uid));
      enabled.store(false, std::memory_order_relaxed);
      if (fork_state) {
        fork_state->set_active(false);
      }
      ts_buf = nullptr;
      ts_mmap_bytes = 0u;
    }
  }

  // Caller MUST hold dev.impl().active_profiler_mu and have verified dev_alive().
  bool ensure_ts_pool_locked() {
    if (ts_buf != nullptr) return true;
    if (fd < 0 || dev.is_faulted()) {
      ts_pool_error = (fd < 0) ? "invalid device fd" : "device is faulted";
      return false;
    }
    const long pg = ::sysconf(_SC_PAGESIZE);
    const size_t page_size = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
    const size_t raw_bytes = static_cast<size_t>(max_hw_timestamps) * sizeof(uint64_t);
    const size_t mmap_bytes = align_up_sz(raw_bytes, page_size);

    auto& cp = dev.impl().ts_pool;
    auto do_mmap = [&](uint64_t h, size_t len) -> volatile uint64_t* {
      // Note: habanalabs intentionally sets bit 63 on timestamp mmap handles.
      void* mapped = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED,
                            fd, static_cast<off_t>(h));
      if (mapped == MAP_FAILED || mapped == nullptr) {
        ts_pool_error = std::string("mmap failed (errno=") + std::to_string(errno) + ")";
        return nullptr;
      }
      return static_cast<volatile uint64_t*>(mapped);
    };

    if (!cp.leased && cp.buf != nullptr && cp.capacity >= max_hw_timestamps) {
      cp.leased = true;
      ts_handle = cp.handle;
      ts_buf = cp.buf;
      ts_mmap_bytes = cp.mmap_bytes;
      ts_capacity = max_hw_timestamps;
      uses_cached_ts_pool = true;
      ts_pool_error.clear();
      return true;
    }
    if (!cp.leased && cp.buf == nullptr && cp.handle != 0ull && cp.capacity >= max_hw_timestamps) {
      const size_t cached_mb =
          align_up_sz(static_cast<size_t>(cp.capacity) * sizeof(uint64_t), page_size);
      if (auto* mapped = do_mmap(cp.handle, cached_mb)) {
        cp.buf = mapped;
        cp.mmap_bytes = cached_mb;
        cp.leased = true;
        ts_handle = cp.handle;
        ts_buf = cp.buf;
        ts_mmap_bytes = cached_mb;
        ts_capacity = max_hw_timestamps;
        uses_cached_ts_pool = true;
        ts_pool_error.clear();
        return true;
      }
      return false;
    }

    uint64_t handle = 0ull;
    const int rc = hlthunk_allocate_timestamp_elements(fd, max_hw_timestamps, &handle);
    if (rc != 0 || handle == 0ull) {
      ts_pool_error = "hlthunk_allocate_timestamp_elements failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    if (!cp.leased) {
      if (cp.buf != nullptr && cp.mmap_bytes > 0u) {
        ::munmap(const_cast<uint64_t*>(cp.buf), cp.mmap_bytes);
      }
      // Retain handle BEFORE mmap so a failed mmap never leaks the handle.
      cp.handle = handle;
      cp.buf = nullptr;
      cp.mmap_bytes = 0u;
      cp.capacity = max_hw_timestamps;
      auto* mapped = do_mmap(handle, mmap_bytes);
      if (!mapped) return false;
      cp.buf = mapped;
      cp.mmap_bytes = mmap_bytes;
      cp.leased = true;
      ts_handle = handle;
      ts_buf = mapped;
      ts_mmap_bytes = mmap_bytes;
      ts_capacity = max_hw_timestamps;
      uses_cached_ts_pool = true;
      ts_pool_error.clear();
      return true;
    }
    auto* mapped = do_mmap(handle, mmap_bytes);
    if (!mapped) return false;
    ts_handle = handle;
    ts_buf = mapped;
    ts_mmap_bytes = mmap_bytes;
    ts_capacity = max_hw_timestamps;
    uses_cached_ts_pool = false;
    ts_pool_error.clear();
    return true;
  }

  bool try_alloc_ts_slots(uint32_t count, uint32_t& base_out) noexcept {
    if (count == 0u) {
      base_out = ts_next.load(std::memory_order_relaxed);
      return true;
    }
    uint32_t cur = ts_next.load(std::memory_order_relaxed);
    while (cur <= ts_capacity && count <= ts_capacity - cur) {
      if (ts_next.compare_exchange_weak(cur, cur + count, std::memory_order_relaxed)) {
        base_out = cur;
        return true;
      }
    }
    ts_overflow.fetch_add(count, std::memory_order_relaxed);
    return false;
  }

  void register_ts_for(SubmitRec& rec) {
    if (rec.ts_registered || rec.target == 0ull) return;
    if (ts_buf == nullptr) return;
    auto sp = try_lock_live_stream();
    if (!sp) return;
    void* raw_cg = StreamInternalAccess::raw_cg_by_token(sp);
    if (!raw_cg) return;
    uint32_t idx = 0u;
    if (!try_alloc_ts_slots(1u, idx)) return;
    ts_buf[idx] = 0ull;
    const int rc = scal_completion_group_register_timestamp(
        static_cast<scal_comp_group_handle_t>(raw_cg), rec.target, ts_handle, idx);
    if (rc == SCAL_SUCCESS) {
      rec.ts_idx = idx;
      rec.ts_registered = true;
    }
  }
};

StreamProfiler::StreamProfiler(const Device& dev, Stream& compute_stream,
                               uint32_t max_hw_timestamps) {
  if (compute_stream.kind() != StreamKind::Compute) {
    throw std::invalid_argument("StreamProfiler requires a StreamKind::Compute stream");
  }
  if (StreamInternalAccess::device(compute_stream).impl().device_uid != dev.impl().device_uid) {
    throw std::invalid_argument("StreamProfiler: compute_stream belongs to a different Device");
  }
  if (max_hw_timestamps > Impl::kMaxHwTimestampsCap) {
    throw std::invalid_argument(
        "StreamProfiler: max_hw_timestamps exceeds maximum supported capacity (16777216)");
  }
  impl_ = std::make_shared<Impl>(dev, compute_stream, this, max_hw_timestamps);
}

StreamProfiler::~StreamProfiler() {
  if (impl_) {
    impl_->detach_from_device_and_stream();
    impl_->owner = nullptr;
  }
}

void StreamProfiler::set_enabled(bool enabled) {
  auto& p = *impl_;
  const bool was = p.enabled.load(std::memory_order_relaxed);
  if (enabled == was) return;
  if (enabled) {
    auto sp = p.try_lock_live_stream();
    if (!sp) return;
    {
      std::lock_guard<std::mutex> plk(p.dev.impl().active_profiler_mu);
      if (auto cur = p.dev.impl().active_profiler_wp.lock();
          cur && cur.get() != impl_.get() && cur->enabled.load(std::memory_order_acquire)) {
        throw std::logic_error(
            "StreamProfiler: another profiler is already enabled on this Device");
      }
      if (!p.ensure_ts_pool_locked()) {
        throw std::runtime_error(
            "StreamProfiler: failed to initialize hardware timestamp pool: " + p.ts_pool_error);
      }
      p.fork_state->set_last_submit_idx(
          p.submits.empty() ? -1 : static_cast<int32_t>(p.submits.size() - 1u));
      p.fork_state->set_active(true);
      StreamInternalAccess::set_profiler_by_token(sp, this, p.fork_state);
      p.dev.impl().active_profiler_wp = impl_;
      p.dev.impl().active_profiler_enabled.store(true, std::memory_order_release);
      p.enabled.store(true, std::memory_order_release);
    }
  } else {
    if (p.dev_alive()) {
      std::lock_guard<std::mutex> plk(p.dev.impl().active_profiler_mu);
      auto cur = p.dev.impl().active_profiler_wp.lock();
      if (!cur || cur.get() == impl_.get()) {
        p.dev.impl().active_profiler_wp.reset();
        p.dev.impl().active_profiler_enabled.store(false, std::memory_order_release);
      }
    }
    p.fork_state->set_active(false);
    StreamInternalAccess::clear_profiler_by_token(p.stream_wp, this);
    p.enabled.store(false, std::memory_order_release);
  }
}

bool StreamProfiler::is_enabled() const noexcept {
  return impl_ && impl_->enabled.load(std::memory_order_relaxed);
}

void StreamProfiler::reset() {
  auto& p = *impl_;
  const bool alive = p.dev_alive();
  bool main_synced = alive && !p.dev.is_faulted();
  if (main_synced && !p.submits.empty()) {
    if (auto sp = p.try_lock_live_stream()) {
      try {
        StreamInternalAccess::sync_by_token(sp);
      } catch (...) {
        main_synced = false;
      }
    }
  }
  bool obs_synced = alive && !p.dev.is_faulted();
  std::shared_ptr<Stream> obs_sp;
  uint64_t obs_target = 0ull;
  {
    std::lock_guard<std::mutex> lk(p.comm_obs_mu);
    obs_sp = p.comm_obs_stream;
    obs_target = obs_sp ? StreamInternalAccess::expected_target(*obs_sp) : 0ull;
  }
  if (obs_synced && obs_sp && obs_target > 0ull) {
    try {
      StreamInternalAccess::observe_wait_target(*obs_sp, obs_target);
    } catch (...) {
      obs_synced = false;
    }
  }
  std::vector<CommHwIntervalRec> obs_snap;
  size_t snap_iv_count = 0u;
  bool can_check_ts = main_synced && obs_synced && alive && !p.dev.is_faulted();
  if (can_check_ts) {
    try {
      std::lock_guard<std::mutex> lk(p.comm_obs_mu);
      const bool no_new_obs_yet =
          (!p.comm_obs_stream ||
           StreamInternalAccess::expected_target(*p.comm_obs_stream) == obs_target) &&
          (p.comm_obs_stream == obs_sp);
      if (no_new_obs_yet) {
        snap_iv_count = p.comm_hw_intervals.size();
        obs_snap = p.comm_hw_intervals;
      } else {
        can_check_ts = false;
      }
    } catch (...) {
      can_check_ts = false;
    }
  }
  const bool ts_drained =
      can_check_ts && p.drain_registered_ts(/*include_submits=*/true, &obs_snap);
  {
    std::lock_guard<std::mutex> lk(p.comm_obs_mu);
    const bool no_new_obs =
        (p.comm_hw_intervals.size() == snap_iv_count) &&
        (!p.comm_obs_stream || StreamInternalAccess::expected_target(*p.comm_obs_stream) == obs_target) &&
        (p.comm_obs_stream == obs_sp);
    p.staged_comm_hw.clear();
    p.comm_hw_intervals.clear();
    if (ts_drained && no_new_obs && alive && !p.dev.is_faulted()) {
      p.ts_next.store(0u, std::memory_order_relaxed);
      p.pred_snap_next = 0;
    }
  }
  p.scopes.clear();
  p.scope_stack.clear();
  p.submits.clear();
  p.fork_state->clear();
  p.next_ts_reg_idx = 0;
  p.ts_overflow.store(0ull, std::memory_order_relaxed);
  p.active_graph_replay_id = 0;
  p.active_graph_id = 0;
  p.total_graph_replays = 0;
}

uint64_t StreamProfiler::scope_begin(const char* name,
                                     ProfCategory category,
                                     uint64_t flops,
                                     uint64_t hbm_bytes,
                                     uint64_t comm_bytes) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_relaxed)) return 0ull;
  auto sp = p.try_lock_live_stream();
  if (!sp) return 0ull;
  if (p.scopes.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    p.ts_overflow.fetch_add(1ull, std::memory_order_relaxed);
    return 0ull;
  }
  ScopeRec rec{};
  rec.name = (name && name[0] != '\0') ? name : "unnamed";
  rec.category = category;
  rec.parent_idx = p.scope_stack.empty() ? -1 : p.scope_stack.back();
  rec.host_begin_ns = detail::monotonic_now_ns();
  rec.host_end_ns = rec.host_begin_ns;
  rec.target_before = StreamInternalAccess::expected_target_by_token(sp);
  rec.flops = flops;
  rec.hbm_bytes = hbm_bytes;
  rec.comm_bytes = comm_bytes;
  const int32_t idx = static_cast<int32_t>(p.scopes.size());
  p.scopes.push_back(std::move(rec));
  p.scope_stack.push_back(idx);
  return static_cast<uint64_t>(idx) + 1ull;
}

void StreamProfiler::scope_end(uint64_t handle) {
  auto& p = *impl_;
  if (handle == 0ull || handle > p.scopes.size()) return;
  const int32_t idx = static_cast<int32_t>(handle - 1ull);
  auto& rec = p.scopes[static_cast<size_t>(idx)];
  if (rec.closed) return;

  rec.host_end_ns = detail::monotonic_now_ns();
  rec.closed = true;

  if (!p.scope_stack.empty() && p.scope_stack.back() == idx) {
    p.scope_stack.pop_back();
  } else {
    auto it = std::find(p.scope_stack.rbegin(), p.scope_stack.rend(), idx);
    if (it != p.scope_stack.rend()) {
      p.scope_stack.erase(std::next(it).base());
    }
  }
}

void StreamProfiler::on_graph_replay_begin(uint64_t graph_id) {
  auto& p = *impl_;
  p.active_graph_replay_id = ++p.total_graph_replays;
  p.active_graph_id = graph_id;
}

void StreamProfiler::on_graph_replay_end() {
  impl_->active_graph_replay_id = 0;
  impl_->active_graph_id = 0;
}

int32_t StreamProfiler::last_submit_idx() const noexcept {
  if (!impl_) return -1;
  return impl_->fork_state->last_submit_idx.load(std::memory_order_acquire);
}

void StreamProfiler::on_comm_fork(uint64_t comm_token,
                                  uint64_t comm_bytes,
                                  int32_t fork_submit_idx) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_acquire)) return;
  try {
    p.fork_state->record_fork(comm_token, comm_bytes, detail::monotonic_now_ns(), fork_submit_idx);
  } catch (...) {
    p.ts_overflow.fetch_add(1ull, std::memory_order_relaxed);
  }
}

bool StreamProfiler::has_pending_fork(uint64_t comm_token) const noexcept {
  if (!impl_ || !impl_->fork_state || comm_token == 0ull) return false;
  return impl_->fork_state->has_fork(comm_token);
}

int32_t StreamProfiler::on_comm_join(uint64_t comm_token,
                                     uint64_t join_target,
                                     uint64_t comm_bytes,
                                     int32_t graph_step_idx,
                                     bool submitted_now,
                                     bool require_pending_fork,
                                     uint64_t host_submit_ns_override) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_acquire)) return -1;
  try {
    bool has_fork = false;
    int32_t fork_idx = -1;
    uint64_t fork_host_ns = 0ull;
    uint64_t bytes = comm_bytes;
    detail::ProfilerForkState::Entry entry{};
    if (p.fork_state->take_fork(comm_token, entry)) {
      has_fork = true;
      fork_idx = entry.fork_submit_idx;
      fork_host_ns = entry.host_ns;
      if (bytes == 0ull) bytes = entry.comm_bytes;
    } else if (require_pending_fork) {
      return -1;
    }
    return on_hw_submit(join_target, 0u, 0u, 0u, /*is_comm=*/true, bytes,
                        graph_step_idx, submitted_now,
                        nullptr,
                        has_fork, fork_idx, fork_host_ns,
                        /*is_profiler_overhead=*/false,
                        host_submit_ns_override);
  } catch (...) {
    p.ts_overflow.fetch_add(1ull, std::memory_order_relaxed);
    return -1;
  }
}

int32_t StreamProfiler::on_hw_submit(uint64_t target,
                                     size_t mme_ops,
                                     size_t tpc_ops,
                                     size_t edma_ops,
                                     bool is_comm,
                                     uint64_t comm_bytes,
                                     int32_t graph_step_idx,
                                     bool submitted_now,
                                     const detail::HwWorkMetrics* work,
                                     bool comm_has_fork,
                                     int32_t comm_fork_submit_idx,
                                     uint64_t comm_fork_host_ns,
                                     bool is_profiler_overhead,
                                     uint64_t host_submit_ns_override) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_relaxed)) return -1;
  try {
    if (p.submits.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      p.ts_overflow.fetch_add(1ull, std::memory_order_relaxed);
      return -1;
    }
    SubmitRec rec{};
    rec.target = target;
    rec.host_submit_ns = (host_submit_ns_override != 0ull) ? host_submit_ns_override
                                                           : detail::monotonic_now_ns();
    rec.leaf_scope_idx = p.scope_stack.empty() ? -1 : p.scope_stack.back();
    rec.mme_ops = mme_ops;
    rec.tpc_ops = tpc_ops;
    rec.edma_ops = edma_ops;
    rec.is_comm = is_comm;
    rec.comm_bytes = comm_bytes;
    rec.comm_has_fork = comm_has_fork;
    rec.comm_fork_submit_idx = comm_fork_submit_idx;
    rec.comm_fork_host_ns = comm_fork_host_ns;
    rec.graph_step_idx = graph_step_idx;
    rec.graph_replay_id = p.active_graph_replay_id;
    rec.graph_id = p.active_graph_id;
    rec.has_work = (work != nullptr);
    rec.is_profiler_overhead = is_profiler_overhead;
    if (work != nullptr) {
      rec.work = *work;
    }
    const int32_t idx = static_cast<int32_t>(p.submits.size());
    p.submits.push_back(std::move(rec));
    if (!is_profiler_overhead) {
      p.fork_state->set_last_submit_idx(idx);
    }
    if (submitted_now) {
      flush_pending_timestamps(target);
    }
    return idx;
  } catch (...) {
    p.ts_overflow.fetch_add(1ull, std::memory_order_relaxed);
    return -1;
  }
}

bool StreamProfiler::alloc_pred_snap_lines(uint32_t num_lines,
                                           uint64_t& dev_addr_out,
                                           uint32_t& base_line_idx_out) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_relaxed) || num_lines == 0u || !p.dev_alive()) return false;
  if (p.pred_snap_next > Impl::kMaxPredSnapLines ||
      num_lines > Impl::kMaxPredSnapLines - p.pred_snap_next) {
    return false;
  }
  if (!p.pred_snap_buf) {
    try {
      p.pred_snap_buf = p.dev.impl().alloc_from_pool(
          p.dev.impl().pool_hbm,
          static_cast<size_t>(Impl::kMaxPredSnapLines) * detail::kPredicateLineBytes,
          256u, /*track_external=*/false);
    } catch (...) {
      return false;
    }
  }
  base_line_idx_out = p.pred_snap_next;
  dev_addr_out = p.pred_snap_buf.dev_addr +
                 static_cast<uint64_t>(base_line_idx_out) * detail::kPredicateLineBytes;
  p.pred_snap_next += num_lines;
  return true;
}

void StreamProfiler::attach_pred_mme_records(int32_t submit_idx,
                                             std::vector<detail::PredMmeSnapRef> refs) {
  auto& p = *impl_;
  if (submit_idx < 0 || static_cast<size_t>(submit_idx) >= p.submits.size()) return;
  p.submits[static_cast<size_t>(submit_idx)].pred_mme_refs = std::move(refs);
}

namespace {

void stage_comm_hw_interval_impl(StreamProfiler::Impl& p,
                                 uint64_t sm_base,
                                 uint32_t sm_idx,
                                 uint32_t so_idx,
                                 uint64_t start_target,
                                 uint64_t rtr_end_target,
                                 uint64_t end_target,
                                 uint64_t tx_bytes) noexcept {
  if (!p.enabled.load(std::memory_order_acquire)) return;
  if (sm_base == 0ull || start_target == 0ull || end_target < start_target) return;
  if (rtr_end_target != 0ull && (rtr_end_target < start_target || end_target < rtr_end_target)) {
    rtr_end_target = 0ull;
  }
  try {
    std::lock_guard<std::mutex> lk(p.comm_obs_mu);
    p.staged_comm_hw.push_back(StagedCommHwInterval{
        sm_base, sm_idx, so_idx, start_target, rtr_end_target, end_target, tx_bytes});
  } catch (...) {
    p.ts_overflow.fetch_add((rtr_end_target != 0ull) ? 3ull : 2ull, std::memory_order_relaxed);
  }
}

void flush_comm_hw_intervals_impl(StreamProfiler::Impl& p, uint32_t so_idx) noexcept {
  size_t match_count = 0u;
  size_t total_refs_needed = 0u;
  try {
    std::lock_guard<std::mutex> lk(p.comm_obs_mu);
    if (p.staged_comm_hw.empty()) return;

    for (const auto& iv : p.staged_comm_hw) {
      if (iv.so_idx == so_idx) {
        ++match_count;
        total_refs_needed += (iv.rtr_end_target != 0ull) ? 3u : 2u;
      }
    }
    if (match_count == 0u) return;

    // Pre-reserve ALL output & scratch containers BEFORE popping staged_comm_hw so
    // any std::bad_alloc leaves staged_comm_hw intact and drop_range() is strictly noexcept.
    p.comm_hw_intervals.reserve(p.comm_hw_intervals.size() + match_count);
    std::vector<StagedCommHwInterval> batch;
    std::vector<StagedCommHwInterval> remain;
    batch.reserve(match_count);
    remain.reserve(p.staged_comm_hw.size() - match_count);
    std::vector<detail::LongSoRef> obs_refs;
    obs_refs.reserve(total_refs_needed);
    std::vector<uint64_t> obs_targets;
    obs_targets.resize(total_refs_needed, 0ull);
    std::vector<size_t> ref_offsets;
    ref_offsets.reserve(match_count);

    for (const auto& iv : p.staged_comm_hw) {
      if (iv.so_idx == so_idx) {
        batch.push_back(iv);
      } else {
        remain.push_back(iv);
      }
    }
    p.staged_comm_hw = std::move(remain);

    auto drop_range = [&](size_t from) noexcept {
      for (size_t i = from; i < batch.size(); ++i) {
        const bool has_rtr = (batch[i].rtr_end_target != 0ull);
        p.ts_overflow.fetch_add(has_rtr ? 3ull : 2ull, std::memory_order_relaxed);
        p.comm_hw_intervals.push_back(CommHwIntervalRec{
            UINT32_MAX, UINT32_MAX, UINT32_MAX, batch[i].tx_bytes, has_rtr, false});
      }
    };

    if (p.ts_buf == nullptr || !p.dev_alive() || p.dev.is_faulted()) {
      drop_range(0u);
      return;
    }

    if (!p.comm_obs_stream) {
      try {
        p.comm_obs_stream = std::make_shared<Stream>(
            StreamInternalAccess::create_internal(p.dev, StreamKind::DmaH2D, 2u,
                                                  /*track_external=*/false));
      } catch (...) {
        drop_range(0u);
        return;
      }
    }

    Stream& obs = *p.comm_obs_stream;
    void* raw_cg = StreamInternalAccess::raw_cg_handle(obs);
    if (!raw_cg) {
      drop_range(0u);
      return;
    }

    // Each timestamp reference consumes ~210 bytes of CCB (1 Long-SO wait + 1 zero-engine barrier).
    // Check CCB space WITHOUT blocking so pdma_tx2 can never deadlock a cross-Comm flush
    // waiting on another Comm stream's Long-SO.
    const uint32_t ccb_sz = StreamInternalAccess::ccb_size(obs);
    const size_t max_ccb_refs = (ccb_sz > 8192u) ? static_cast<size_t>((ccb_sz / 2u) / 256u) : 3u;
    const uint32_t cur_ts = p.ts_next.load(std::memory_order_relaxed);
    const size_t ts_avail =
        (cur_ts < p.ts_capacity) ? static_cast<size_t>(p.ts_capacity - cur_ts) : 0u;
    const size_t ref_budget = std::min(max_ccb_refs, ts_avail);

    size_t n_emit = 0u;
    size_t emit_refs = 0u;
    while (n_emit < batch.size()) {
      const size_t need = (batch[n_emit].rtr_end_target != 0ull) ? 3u : 2u;
      if (emit_refs + need > ref_budget) break;
      emit_refs += need;
      ++n_emit;
    }
    while (n_emit > 0u &&
           !StreamInternalAccess::try_ensure_ccb_space_noblock(
               obs, static_cast<uint32_t>(emit_refs * 256u + 512u))) {
      --n_emit;
      emit_refs -= (batch[n_emit].rtr_end_target != 0ull) ? 3u : 2u;
    }

    if (n_emit > 0u) {
      for (size_t i = 0u; i < n_emit; ++i) {
        const auto& iv = batch[i];
        ref_offsets.push_back(obs_refs.size());
        obs_refs.push_back(detail::LongSoRef{iv.sm_base, iv.sm_idx, iv.so_idx, iv.start_target});
        if (iv.rtr_end_target != 0ull) {
          obs_refs.push_back(detail::LongSoRef{iv.sm_base, iv.sm_idx, iv.so_idx, iv.rtr_end_target});
        }
        obs_refs.push_back(detail::LongSoRef{iv.sm_base, iv.sm_idx, iv.so_idx, iv.end_target});
      }
      // Submit observer atomically (single CcbTxGuard + single ticket) BEFORE the caller
      // rings scaleout_send's doorbell so pdma_tx2 is armed on start_ref with zero partial CCB.
      try {
        StreamInternalAccess::encode_and_submit_obs_barriers(
            obs, obs_refs.data(), obs_refs.size(), obs_targets.data());
      } catch (...) {
        drop_range(0u);
        return;
      }

      auto cg = static_cast<scal_comp_group_handle_t>(raw_cg);
      for (size_t i = 0u; i < n_emit; ++i) {
        const bool has_rtr = (batch[i].rtr_end_target != 0ull);
        const uint32_t n_slots = has_rtr ? 3u : 2u;
        const size_t ro = ref_offsets[i];
        uint32_t base_idx = 0u;
        if (!p.try_alloc_ts_slots(n_slots, base_idx)) {
          p.comm_hw_intervals.push_back(CommHwIntervalRec{
              UINT32_MAX, UINT32_MAX, UINT32_MAX, batch[i].tx_bytes, has_rtr, false});
          continue;
        }
        const uint32_t idx0 = base_idx;
        const uint32_t idx_r = has_rtr ? (base_idx + 1u) : UINT32_MAX;
        const uint32_t idx1 = has_rtr ? (base_idx + 2u) : (base_idx + 1u);
        p.ts_buf[idx0] = 0ull;
        if (has_rtr) p.ts_buf[idx_r] = 0ull;
        p.ts_buf[idx1] = 0ull;
        const int rc0 = scal_completion_group_register_timestamp(
            cg, obs_targets[ro], p.ts_handle, idx0);
        const int rcr = has_rtr
            ? scal_completion_group_register_timestamp(cg, obs_targets[ro + 1u], p.ts_handle, idx_r)
            : SCAL_SUCCESS;
        const int rc1 = scal_completion_group_register_timestamp(
            cg, obs_targets[ro + (has_rtr ? 2u : 1u)], p.ts_handle, idx1);
        p.comm_hw_intervals.push_back(CommHwIntervalRec{
            idx0, idx_r, idx1, batch[i].tx_bytes, has_rtr,
            (rc0 == SCAL_SUCCESS && rcr == SCAL_SUCCESS && rc1 == SCAL_SUCCESS)});
      }
    }

    drop_range(n_emit);
  } catch (...) {
    const uint64_t lost = (total_refs_needed > 0u) ? static_cast<uint64_t>(total_refs_needed) : 2ull;
    p.ts_overflow.fetch_add(lost, std::memory_order_relaxed);
  }
}

}  // namespace

namespace detail {

void profiler_stage_comm_hw_interval(const std::shared_ptr<StreamProfiler::Impl>& prof,
                                     const LongSoRef& start_ref,
                                     const LongSoRef& end_ref,
                                     uint64_t tx_bytes,
                                     const LongSoRef& rtr_end_ref) noexcept {
  if (!prof || !start_ref.valid() || !end_ref.valid()) return;
  const uint64_t rtr_t = (rtr_end_ref.valid() && rtr_end_ref.so_idx == start_ref.so_idx)
                             ? rtr_end_ref.target
                             : 0ull;
  stage_comm_hw_interval_impl(*prof, start_ref.sm_base, start_ref.sm_idx, start_ref.so_idx,
                              start_ref.target, rtr_t, end_ref.target, tx_bytes);
}

void profiler_flush_comm_hw_intervals(const std::shared_ptr<StreamProfiler::Impl>& prof,
                                      uint32_t so_idx) noexcept {
  if (!prof) return;
  flush_comm_hw_intervals_impl(*prof, so_idx);
}

}  // namespace detail

void StreamProfiler::stage_comm_hw_interval(uint64_t sm_base,
                                            uint32_t sm_idx,
                                            uint32_t so_idx,
                                            uint64_t start_target,
                                            uint64_t end_target,
                                            uint64_t tx_bytes,
                                            uint64_t rtr_end_target) {
  stage_comm_hw_interval_impl(*impl_, sm_base, sm_idx, so_idx, start_target, rtr_end_target,
                              end_target, tx_bytes);
}

void StreamProfiler::flush_comm_hw_intervals(uint32_t so_idx) {
  flush_comm_hw_intervals_impl(*impl_, so_idx);
}

void StreamProfiler::flush_pending_timestamps(uint64_t submitted_target) {
  auto& p = *impl_;
  try {
    while (p.next_ts_reg_idx < p.submits.size()) {
      auto& rec = p.submits[p.next_ts_reg_idx];
      if (rec.target > submitted_target) break;
      p.register_ts_for(rec);
      ++p.next_ts_reg_idx;
    }
  } catch (...) {
    p.ts_overflow.fetch_add(1ull, std::memory_order_relaxed);
  }
}

std::string StreamProfiler::export_json() {
  auto& p = *impl_;
  if (!p.dev_alive()) {
    throw std::logic_error("StreamProfiler::export_json: owning Device is closed");
  }
  bool main_synced = false;
  if (auto sp = p.try_lock_live_stream()) {
    StreamInternalAccess::sync_by_token(sp);
    main_synced = true;
  }
  std::shared_ptr<Stream> obs_sp;
  uint64_t obs_target = 0ull;
  size_t snap_iv_count = 0u;
  {
    std::lock_guard<std::mutex> lk(p.comm_obs_mu);
    obs_sp = p.comm_obs_stream;
    obs_target = obs_sp ? StreamInternalAccess::expected_target(*obs_sp) : 0ull;
    snap_iv_count = p.comm_hw_intervals.size();
  }
  bool obs_synced = false;
  if (obs_sp && obs_target > 0ull) {
    StreamInternalAccess::observe_wait_target(*obs_sp, obs_target);
    obs_synced = true;
  }
  // Snapshot observer interval metadata under lock, then drain host IRQ timestamp stores
  // outside comm_obs_mu so `scal_completion_group_wait` returning on LongSO never races the
  // habanalabs user-interrupt handler writing `ts_buf` (Pitfall #40).
  std::vector<CommHwIntervalRec> obs_snap;
  std::vector<uint64_t> staged_tx_bytes;
  {
    std::lock_guard<std::mutex> lk(p.comm_obs_mu);
    const size_t n_iv = std::min(snap_iv_count, p.comm_hw_intervals.size());
    obs_snap.assign(p.comm_hw_intervals.begin(),
                    p.comm_hw_intervals.begin() + static_cast<ptrdiff_t>(n_iv));
    staged_tx_bytes.reserve(p.staged_comm_hw.size());
    for (const auto& st : p.staged_comm_hw) {
      staged_tx_bytes.push_back(st.tx_bytes);
    }
  }
  (void)p.drain_registered_ts(main_synced, obs_synced ? &obs_snap : nullptr);
  std::vector<detail::ProfCommHwIntervalInput> comm_hw_in;
  comm_hw_in.reserve(obs_snap.size() + staged_tx_bytes.size());
  for (const auto& iv : obs_snap) {
    detail::ProfCommHwIntervalInput in{};
    in.tx_bytes = iv.tx_bytes;
    in.has_rtr = iv.has_rtr;
    const bool rtr_idx_ok = !iv.has_rtr || (iv.rtr_ts_idx < p.ts_capacity);
    if (iv.registered && p.ts_buf != nullptr && rtr_idx_ok &&
        iv.start_ts_idx < p.ts_capacity && iv.end_ts_idx < p.ts_capacity) {
      const uint64_t t0 = p.ts_buf[iv.start_ts_idx];
      const uint64_t tr = iv.has_rtr ? p.ts_buf[iv.rtr_ts_idx] : 0ull;
      const uint64_t t1 = p.ts_buf[iv.end_ts_idx];
      const bool tr_ok = !iv.has_rtr || Impl::ts_value_ready(tr);
      if (Impl::ts_value_ready(t0) && tr_ok && Impl::ts_value_ready(t1)) {
        in.hw_start_ns = t0;
        in.hw_rtr_end_ns = tr;
        in.hw_end_ns = t1;  // Preserve raw order so profiler_math rejects inversions honestly.
        in.resolved = true;
      }
    }
    comm_hw_in.push_back(in);
  }
  for (uint64_t tx_bytes : staged_tx_bytes) {
    detail::ProfCommHwIntervalInput in{};
    in.tx_bytes = tx_bytes;
    in.resolved = false;
    comm_hw_in.push_back(in);
  }
  std::atomic_thread_fence(std::memory_order_acquire);

  std::vector<detail::ProfScopeInput> scopes_in;
  scopes_in.reserve(p.scopes.size());
  for (const auto& sc : p.scopes) {
    scopes_in.push_back(detail::ProfScopeInput{
        sc.name, sc.category, sc.parent_idx, sc.host_begin_ns, sc.host_end_ns,
        sc.flops, sc.hbm_bytes, sc.comm_bytes});
  }

  std::vector<uint32_t> pred_snap_host;
  if (p.pred_snap_next > 0u && p.pred_snap_buf) {
    const size_t nbytes = static_cast<size_t>(p.pred_snap_next) * detail::kPredicateLineBytes;
    pred_snap_host.resize(nbytes / sizeof(uint32_t), 0u);
    p.dev.copy_d2h(pred_snap_host.data(), p.pred_snap_buf.dev_addr, nbytes);
  }

  std::vector<detail::ProfSubmitInput> submits_in;
  submits_in.reserve(p.submits.size());
  for (const auto& s : p.submits) {
    detail::ProfSubmitInput in{};
    in.host_submit_ns = s.host_submit_ns;
    if (s.ts_registered && p.ts_buf != nullptr && s.ts_idx < p.ts_capacity) {
      const uint64_t v = p.ts_buf[s.ts_idx];
      if (Impl::ts_value_ready(v)) {
        in.hw_end_ns = v;
        in.hw_ts_resolved = true;
      }
    }
    in.leaf_scope_idx = s.leaf_scope_idx;
    in.mme_ops = s.mme_ops;
    in.tpc_ops = s.tpc_ops;
    in.edma_ops = s.edma_ops;
    in.is_comm = s.is_comm;
    in.comm_bytes = s.comm_bytes;
    in.comm_has_fork = s.comm_has_fork;
    in.comm_fork_submit_idx = s.comm_fork_submit_idx;
    in.comm_fork_host_ns = s.comm_fork_host_ns;
    in.graph_step_idx = s.graph_step_idx;
    in.graph_replay_id = s.graph_replay_id;
    in.graph_id = s.graph_id;
    in.has_work = s.has_work;
    in.is_profiler_overhead = s.is_profiler_overhead;
    in.work = s.work;
    if (!s.pred_mme_refs.empty() && !pred_snap_host.empty()) {
      for (const auto& ref : s.pred_mme_refs) {
        const size_t word_idx =
            static_cast<size_t>(ref.snap_line_idx) * 64u + static_cast<size_t>(ref.pred_id);
        if (word_idx >= pred_snap_host.size()) continue;
        const bool executed = ((pred_snap_host[word_idx] & 1u) != 0u);
        if (in.work.predicated_unknown_mme_ops > 0u) {
          in.work.predicated_unknown_mme_ops -= 1u;
        }
        in.work.predicated_max_bf16_flops =
            (in.work.predicated_max_bf16_flops >= ref.bf16_flops)
                ? (in.work.predicated_max_bf16_flops - ref.bf16_flops)
                : 0ull;
        in.work.predicated_max_fp16_flops =
            (in.work.predicated_max_fp16_flops >= ref.fp16_flops)
                ? (in.work.predicated_max_fp16_flops - ref.fp16_flops)
                : 0ull;
        in.work.predicated_max_fp8_flops =
            (in.work.predicated_max_fp8_flops >= ref.fp8_flops)
                ? (in.work.predicated_max_fp8_flops - ref.fp8_flops)
                : 0ull;
        if (ref.hbm_valid && in.work.unknown_hbm_ops > 0u) {
          in.work.unknown_hbm_ops -= 1u;
          in.work.known_hbm_ops += 1u;
        }
        in.work.known_mme_ops += 1u;
        if (executed) {
          in.work.predicated_executed_mme_ops += 1u;
          in.work.bf16_flops += ref.bf16_flops;
          in.work.fp16_flops += ref.fp16_flops;
          in.work.fp8_flops += ref.fp8_flops;
          if (ref.hbm_valid) {
            in.work.mme_hbm_bytes += ref.mme_hbm_bytes;
          }
        } else {
          in.work.predicated_skipped_mme_ops += 1u;
        }
      }
    }
    submits_in.push_back(in);
  }

  const detail::ProfReport report = detail::analyze_prof_timeline(
      scopes_in, submits_in, p.ts_overflow.load(std::memory_order_relaxed),
      p.total_graph_replays, comm_hw_in);
  return detail::format_prof_report_json(report);
}

std::string StreamProfiler::empty_report_json() {
  return detail::format_prof_report_json(detail::ProfReport{});
}

}  // namespace gaudirt
