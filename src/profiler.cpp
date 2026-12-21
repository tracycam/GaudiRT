// SPDX-License-Identifier: Apache-2.0
// Native hardware completion-group timestamp profiler for Gaudi2 (hlthunk + SCAL).
// Hardware resources (timestamp pool chunks, pending kernel IRQ slot ledger, predicate
// snapshot HBM pool, and pdma_tx2 observer stream) live directly on Device::Impl::ProfilerHw
// (lifetime == Device). StreamProfiler is a lightweight, single-threaded recording session
// (O(1), non-blocking destructor; background Comm threads never own a StreamProfiler).
#include "gaudirt/profiler.hpp"

#include <hlthunk.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "internal.hpp"
#include "l0_internal_bridge.hpp"
#include "profiler_math.hpp"
#include "static_pred_plan.hpp"

namespace gaudirt {

namespace {

using PHw = Device::Impl::ProfilerHw;
using SlotRef = PHw::SlotRef;
using PendingIrqSlot = PHw::PendingIrqSlot;
using TsChunk = PHw::TsChunk;
using StagedCommHw = PHw::StagedCommHw;
using CommHwRec = PHw::CommHwRec;

constexpr uint32_t kMinHwTimestamps = 64u;
constexpr uint32_t kMaxHwTimestampsCap = 16u * 1024u * 1024u;  // 128 MiB kernel pool cap
constexpr uint32_t kMaxPredSnapLines = 65536u;                 // 16 MiB lazy HBM pool
constexpr uint64_t kTsIrqDrainTimeoutNs = 50'000'000ull;       // 50 ms host MSI-X IRQ drain bound
constexpr uint64_t kSpinYieldThresholdNs = 1'000'000ull;       // backoff to sleep after 1 ms

// Each pdma_tx2 observer barrier consumes <= 196 B CCB (1 Long-SO wait + 1 zero-engine
// barrier, even at cmd_align=16). Verified on HL-225 Mod 4: pdma_tx_completion_queue2
// has sos_num=4 yet safely queues & resolves 128/128 num_engine_group_type=0 barriers
// behind a live FENCE_WAIT (246 us drain, ~1.9 us/barrier).
constexpr uint32_t kObsBytesPerRef = 256u;
constexpr uint32_t kObsTailReserveBytes = 512u;

inline void prof_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

inline bool ts_value_ready(uint64_t v) noexcept {
  // hlthunk_register_timestamp_interrupt initializes pending slots to TS_NOT_EXP_VAL
  // (0 on this kernel; also guard UINT64_MAX sentinel).
  return v != 0ull && v != UINT64_MAX;
}

inline uint64_t ts_load_acquire(const TsChunk& c, uint32_t offset) noexcept {
  return std::atomic_ref<uint64_t>(c.buf[offset]).load(std::memory_order_acquire);
}

inline void ts_store_release(const TsChunk& c, uint32_t offset, uint64_t val) noexcept {
  std::atomic_ref<uint64_t>(c.buf[offset]).store(val, std::memory_order_release);
}

// Snapshot the small vector of mapped TsChunk descriptors under pool_mu so callers can
// inspect chunk.buf outside pool_mu without racing against chunks.push_back().
std::vector<TsChunk> snapshot_chunks(PHw& hw) noexcept {
  try {
    std::lock_guard<std::mutex> lk(hw.pool_mu);
    return hw.chunks;
  } catch (...) {
    return {};
  }
}

bool read_slot(const std::vector<TsChunk>& chunks, SlotRef ref, uint64_t& val_out) noexcept {
  if (!ref.valid() || ref.chunk_idx >= chunks.size()) return false;
  const auto& c = chunks[ref.chunk_idx];
  if (c.buf == nullptr || ref.offset >= c.capacity) return false;
  val_out = ts_load_acquire(c, ref.offset);
  return ts_value_ready(val_out);
}

bool epoch_in_list(const std::vector<uint64_t>& epochs, uint64_t ep) noexcept {
  for (uint64_t e : epochs) {
    if (e == ep) return true;
  }
  return false;
}

uint64_t next_nonzero_session_id(PHw& hw) noexcept {
  uint64_t id = hw.next_session_seq.fetch_add(1ull, std::memory_order_relaxed);
  if (id == 0ull) {
    id = hw.next_session_seq.fetch_add(1ull, std::memory_order_relaxed);
  }
  return id;
}

// Caller holds hw.pool_mu. Compacts pending_irq_slots non-blockingly and returns whether
// zero slots remain pending (and none were previously marked permanently stuck).
bool compact_pending_nonblocking_locked(PHw& hw) noexcept {
  std::lock_guard<std::mutex> plk(hw.pending_mu);
  size_t write = 0u;
  for (size_t i = 0u; i < hw.pending_irq_slots.size(); ++i) {
    const PendingIrqSlot entry = hw.pending_irq_slots[i];
    const SlotRef ref = entry.slot;
    if (ref.valid() && ref.chunk_idx < hw.chunks.size() &&
        hw.chunks[ref.chunk_idx].buf != nullptr &&
        ref.offset < hw.chunks[ref.chunk_idx].capacity) {
      if (ts_value_ready(ts_load_acquire(hw.chunks[ref.chunk_idx], ref.offset))) {
        continue;
      }
      hw.pending_irq_slots[write++] = entry;
    }
  }
  hw.pending_irq_slots.resize(write);
  return hw.pending_irq_slots.empty() && !hw.any_permanently_stuck;
}

void push_pending_slot(PHw& hw, SlotRef ref, uint64_t session_id, bool is_obs) noexcept {
  if (!ref.valid()) return;
  try {
    std::lock_guard<std::mutex> plk(hw.pending_mu);
    const uint64_t seq = hw.next_pending_seq++;
    hw.pending_irq_slots.push_back(PendingIrqSlot{ref, seq, session_id, is_obs});
  } catch (...) {
    // OOM while recording pending IRQ slot: conservatively block future ts_next rewind.
    std::lock_guard<std::mutex> plk(hw.pending_mu);
    hw.any_permanently_stuck = true;
  }
}

// Drain registered kernel IRQ timestamp slots belonging to `owned_epochs` (and for observer
// slots, with `seq <= max_obs_seq`) until they leave TS_NOT_EXP_VAL, or until faulted or
// `timeout_ns` expires. Called strictly outside obs_mu/pool_mu.
// Un-owned sibling-session slots and observer slots flushed after `max_obs_seq` are never
// waited on or blamed for `any_permanently_stuck`.
bool drain_pending_irq_slots(Device::Impl& dev_impl,
                             const std::vector<uint64_t>& owned_epochs,
                             bool mark_main_stuck,
                             bool mark_obs_stuck,
                             uint64_t timeout_ns = kTsIrqDrainTimeoutNs,
                             uint64_t max_obs_seq = UINT64_MAX) noexcept {
  PHw& hw = dev_impl.profiler_hw;
  if (owned_epochs.empty()) {
    std::lock_guard<std::mutex> lk(hw.pool_mu);
    return compact_pending_nonblocking_locked(hw);
  }
  std::vector<PendingIrqSlot> snapshot;
  uint64_t snap_max_seq = 0ull;
  {
    std::lock_guard<std::mutex> plk(hw.pending_mu);
    if (hw.pending_irq_slots.empty()) {
      return !hw.any_permanently_stuck;
    }
    try {
      for (const auto& entry : hw.pending_irq_slots) {
        if (!epoch_in_list(owned_epochs, entry.session_id)) continue;
        if (entry.is_obs && entry.seq > max_obs_seq) continue;
        snapshot.push_back(entry);
        if (entry.seq > snap_max_seq) snap_max_seq = entry.seq;
      }
    } catch (...) {
      return false;
    }
  }
  if (snapshot.empty()) {
    std::lock_guard<std::mutex> lk(hw.pool_mu);
    return compact_pending_nonblocking_locked(hw);
  }
  const std::vector<TsChunk> chunks = snapshot_chunks(hw);
  if (chunks.empty()) return false;

  uint64_t t0 = 0ull;
  uint64_t deadline = 0ull;
  bool timed_out = false;
  for (size_t i = 0u; i < snapshot.size(); ++i) {
    const SlotRef ref = snapshot[i].slot;
    if (!ref.valid() || ref.chunk_idx >= chunks.size()) continue;
    const TsChunk& c = chunks[ref.chunk_idx];
    if (c.buf == nullptr || ref.offset >= c.capacity) continue;
    if (ts_value_ready(ts_load_acquire(c, ref.offset))) continue;
    if (timeout_ns == 0ull || dev_impl.is_faulted()) {
      timed_out = true;
      break;
    }
    if (t0 == 0ull) {
      t0 = detail::monotonic_now_ns();
      deadline = (t0 > UINT64_MAX - timeout_ns) ? UINT64_MAX : (t0 + timeout_ns);
    }
    uint32_t spins = 0u;
    while (!ts_value_ready(ts_load_acquire(c, ref.offset))) {
      if (dev_impl.is_faulted()) {
        timed_out = true;
        break;
      }
      if (++spins < 128u) {
        prof_cpu_relax();
        continue;
      }
      const uint64_t now = detail::monotonic_now_ns();
      if (now >= deadline) {
        timed_out = true;
        break;
      }
      if (now - t0 < kSpinYieldThresholdNs) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
    if (timed_out) break;
  }

  std::lock_guard<std::mutex> lk(hw.pool_mu);
  std::lock_guard<std::mutex> plk(hw.pending_mu);
  size_t write = 0u;
  for (size_t i = 0u; i < hw.pending_irq_slots.size(); ++i) {
    const PendingIrqSlot entry = hw.pending_irq_slots[i];
    const SlotRef ref = entry.slot;
    if (!ref.valid() || ref.chunk_idx >= hw.chunks.size()) continue;
    const TsChunk& c = hw.chunks[ref.chunk_idx];
    if (c.buf == nullptr || ref.offset >= c.capacity) continue;
    if (ts_value_ready(ts_load_acquire(c, ref.offset))) continue;
    if (timed_out && entry.seq <= snap_max_seq &&
        epoch_in_list(owned_epochs, entry.session_id) &&
        (entry.is_obs ? (mark_obs_stuck && entry.seq <= max_obs_seq) : mark_main_stuck)) {
      hw.any_permanently_stuck = true;
      continue;
    }
    hw.pending_irq_slots[write++] = entry;
  }
  hw.pending_irq_slots.resize(write);
  return hw.pending_irq_slots.empty() && !hw.any_permanently_stuck;
}

// Caller holds hw.pool_mu and has verified dev_impl is open.
bool ensure_ts_pool_locked(Device::Impl& dev_impl, uint32_t req_cap, std::string& err_out) {
  PHw& hw = dev_impl.profiler_hw;
  if (!hw.chunks.empty() && hw.chunks[hw.active_chunk].capacity >= req_cap) {
    if (hw.sessions_holding_ts == 0u && compact_pending_nonblocking_locked(hw)) {
      hw.ts_next = 0u;
    }
    // Never shrink ts_budget below an already-active chunk budget while ts_next > 0
    // (otherwise a smaller follow-on session would overflow on dispatch 0).
    hw.ts_budget = (hw.ts_next == 0u) ? req_cap : std::max(hw.ts_budget, req_cap);
    err_out.clear();
    return true;
  }
  if (dev_impl.fd < 0 || dev_impl.is_faulted()) {
    err_out = (dev_impl.fd < 0) ? "invalid device fd" : "device is faulted";
    return false;
  }
  const long pg = ::sysconf(_SC_PAGESIZE);
  const size_t page_size = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
  auto map_chunk = [&](uint64_t handle, uint32_t cap) -> bool {
    const size_t raw_bytes = static_cast<size_t>(cap) * sizeof(uint64_t);
    const size_t mmap_bytes = detail::checked_align_up_sz(raw_bytes, page_size);
    // habanalabs intentionally sets bit 63 (HL_MMAP_TYPE_TS_BUFF) on timestamp handles.
    void* mapped = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          dev_impl.fd, static_cast<off_t>(handle));
    if (mapped == MAP_FAILED || mapped == nullptr) {
      err_out = std::string("mmap failed (errno=") + std::to_string(errno) + ")";
      return false;
    }
    try {
      hw.chunks.push_back(TsChunk{handle, static_cast<uint64_t*>(mapped), mmap_bytes, cap});
    } catch (...) {
      ::munmap(mapped, mmap_bytes);
      throw;
    }
    hw.active_chunk = static_cast<uint32_t>(hw.chunks.size() - 1u);
    hw.ts_next = 0u;
    hw.ts_budget = req_cap;
    hw.unmapped_retry_handle = 0ull;
    hw.unmapped_retry_cap = 0u;
    err_out.clear();
    return true;
  };

  if (hw.unmapped_retry_handle != 0ull && hw.unmapped_retry_cap >= req_cap) {
    return map_chunk(hw.unmapped_retry_handle, hw.unmapped_retry_cap);
  }

  uint64_t handle = 0ull;
  const int rc = hlthunk_allocate_timestamp_elements(dev_impl.fd, req_cap, &handle);
  if (rc != 0 || handle == 0ull) {
    err_out = "hlthunk_allocate_timestamp_elements failed (rc=" + std::to_string(rc) + ")";
    return false;
  }
  // Retain handle BEFORE mmap so transient failure never leaks a second kernel allocation.
  // Never unmap existing smaller chunks on growth (they remain valid for older sessions and
  // are unmapped once in Device::Impl::teardown_locked()).
  hw.unmapped_retry_handle = handle;
  hw.unmapped_retry_cap = req_cap;
  return map_chunk(handle, req_cap);
}

// Allocate `count` contiguous slots in the active chunk under hw.pool_mu.
bool alloc_ts_slots(PHw& hw, uint32_t count, SlotRef& base_out, TsChunk& chunk_out) noexcept {
  if (count == 0u) return false;
  std::lock_guard<std::mutex> lk(hw.pool_mu);
  if (hw.chunks.empty()) return false;
  const TsChunk& c = hw.chunks[hw.active_chunk];
  const uint32_t cap = std::min(hw.ts_budget, c.capacity);
  if (hw.ts_next > cap || count > cap - hw.ts_next) return false;
  base_out = SlotRef{hw.active_chunk, hw.ts_next};
  chunk_out = c;
  hw.ts_next += count;
  return true;
}

void record_comm_overflow_locked(PHw& hw, uint64_t session_id, uint64_t n) noexcept {
  if (session_id == 0ull || n == 0ull) return;
  for (auto& kv : hw.comm_overflow_by_session) {
    if (kv.first == session_id) {
      kv.second += n;
      return;
    }
  }
  try {
    hw.comm_overflow_by_session.emplace_back(session_id, n);
  } catch (...) {
  }
}

struct ScopeRec {
  std::string name;
  ProfCategory category = ProfCategory::Other;
  int32_t parent_idx = -1;
  uint64_t host_begin_ns = 0;
  uint64_t host_end_ns = 0;
  uint64_t flops = 0;
  uint64_t hbm_bytes = 0;
  uint64_t comm_bytes = 0;
  bool closed = false;
};

struct SubmitRec {
  uint64_t target = 0;
  uint64_t session_id = 0;
  SlotRef ts_slot{};
  bool ts_registered = false;
  uint64_t host_submit_ns = 0;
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
  std::string graph_step_label;
  bool has_work = false;
  bool is_profiler_overhead = false;
  detail::HwWorkMetrics work{};
  std::vector<detail::PredMmeSnapRef> pred_mme_refs;
};

}  // namespace

struct StreamProfiler::Impl {
  detail::DeviceLease external_lease;
  Device::Impl& dev_impl;
  // Pointer used strictly for Device::copy_d2h() while dev_impl.lifetime->is_open().
  // Never dereferenced in ~Impl() or when Device is closing/closed.
  const Device* dev_for_d2h = nullptr;
  std::weak_ptr<void> stream_wp;
  std::shared_ptr<detail::EventCompletionState> stream_completion;
  const StreamProfiler* owner = nullptr;
  uint32_t max_hw_timestamps = 65536u;

  bool enabled = false;
  uint64_t current_epoch = 0;
  std::vector<uint64_t> owned_epochs;
  bool holding_ts = false;
  bool holding_pred_snap = false;
  bool main_has_unverified_work = false;
  bool pred_snap_awaiting_submit = false;
  uint64_t last_pred_snap_target = 0;
  uint32_t pred_snap_min_idx = 0;
  uint32_t pred_snap_max_idx = 0;
  uint64_t local_ts_overflow = 0;
  size_t next_ts_reg_idx = 0;

  std::vector<ScopeRec> scopes;
  std::vector<int32_t> scope_stack;
  std::vector<SubmitRec> submits;
  std::shared_ptr<detail::ProfilerForkState> fork_state =
      std::make_shared<detail::ProfilerForkState>();
  uint32_t active_graph_replay_id = 0;
  uint64_t active_graph_id = 0;
  uint32_t total_graph_replays = 0;

  Impl(const Device& d, Stream& s, const StreamProfiler* self, uint32_t max_ts)
      : external_lease(d.impl().lifetime, detail::DeviceResourceKind::Profiler,
                       "StreamProfiler::create"),
        dev_impl(d.impl()),
        dev_for_d2h(&d),
        stream_wp(StreamInternalAccess::weak_impl_token(s)),
        stream_completion(StreamInternalAccess::completion_state(s)),
        owner(self),
        max_hw_timestamps(std::max<uint32_t>(max_ts, kMinHwTimestamps)) {}

  bool dev_open() const noexcept {
    const auto& lt = external_lease.state();
    return lt && lt->is_open();
  }

  bool dev_alive() const noexcept {
    const auto& lt = external_lease.state();
    return lt && lt->is_alive_for_teardown();
  }

  bool dev_faulted() const noexcept {
    const auto& lt = external_lease.state();
    return !lt || lt->is_faulted();
  }

  std::shared_ptr<void> try_lock_live_stream() const noexcept {
    return dev_alive() ? stream_wp.lock() : nullptr;
  }

  void release_session_records_and_holds(bool can_rewind_pred_snap,
                                         bool keep_enabled) noexcept {
    if (!dev_alive()) {
      holding_ts = false;
      holding_pred_snap = false;
      owned_epochs.clear();
      return;
    }
    PHw& hw = dev_impl.profiler_hw;
    // Strict lock order: obs_mu -> pool_mu -> pending_mu. Holding obs_mu across both
    // active_session_id rotation and ts_next rewind prevents a concurrent comm observer
    // flush from allocating a slot before rewind and aliasing onto slot 0, or leaking
    // pre-reset CommHwRec entries into the post-reset session.
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    std::lock_guard<std::mutex> lk(hw.pool_mu);
    if (!owned_epochs.empty()) {
      hw.staged_comm_hw.erase(
          std::remove_if(hw.staged_comm_hw.begin(), hw.staged_comm_hw.end(),
                         [&](const StagedCommHw& st) {
                           return epoch_in_list(owned_epochs, st.session_id);
                         }),
          hw.staged_comm_hw.end());
      hw.has_staged_comm.store(!hw.staged_comm_hw.empty(), std::memory_order_release);
      hw.comm_hw_recs.erase(
          std::remove_if(hw.comm_hw_recs.begin(), hw.comm_hw_recs.end(),
                         [&](const CommHwRec& r) {
                           return epoch_in_list(owned_epochs, r.session_id);
                         }),
          hw.comm_hw_recs.end());
      hw.comm_overflow_by_session.erase(
          std::remove_if(hw.comm_overflow_by_session.begin(), hw.comm_overflow_by_session.end(),
                         [&](const std::pair<uint64_t, uint64_t>& kv) {
                           return epoch_in_list(owned_epochs, kv.first);
                         }),
          hw.comm_overflow_by_session.end());
    }
    const bool stay_active = keep_enabled && enabled && hw.active_owner == owner;
    const uint32_t other_ts_holders =
        (holding_ts && hw.sessions_holding_ts > 0u) ? (hw.sessions_holding_ts - 1u)
                                                    : hw.sessions_holding_ts;
    if (stay_active) {
      if (!holding_ts) {
        ++hw.sessions_holding_ts;
        holding_ts = true;
      }
      const uint64_t new_epoch = next_nonzero_session_id(hw);
      current_epoch = new_epoch;
      hw.active_session_id.store(new_epoch, std::memory_order_release);
      owned_epochs.clear();
      try {
        owned_epochs.push_back(new_epoch);
      } catch (...) {
      }
    } else {
      if (holding_ts) {
        if (hw.sessions_holding_ts > 0u) --hw.sessions_holding_ts;
        holding_ts = false;
      }
      owned_epochs.clear();
    }
    if (other_ts_holders == 0u && !dev_faulted() &&
        compact_pending_nonblocking_locked(hw)) {
      hw.ts_next = 0u;
    }
    if (holding_pred_snap && can_rewind_pred_snap) {
      if (hw.sessions_holding_pred_snap > 0u) --hw.sessions_holding_pred_snap;
      holding_pred_snap = false;
    }
    if (can_rewind_pred_snap && hw.sessions_holding_pred_snap == 0u && !dev_faulted()) {
      hw.pred_snap_next = 0u;
    }
  }

  void disable_noexcept() noexcept {
    if (!enabled) return;
    enabled = false;
    fork_state->set_active(false);
    if (dev_alive()) {
      PHw& hw = dev_impl.profiler_hw;
      {
        std::lock_guard<std::mutex> lk(hw.pool_mu);
        if (hw.active_owner == owner) {
          hw.active_owner = nullptr;
          hw.active_session_id.store(0ull, std::memory_order_release);
        }
      }
      StreamInternalAccess::clear_profiler_by_token(stream_wp, owner);
    }
    current_epoch = 0;
  }

  ~Impl() {
    // O(1), strictly non-blocking: Device::Impl::ProfilerHw owns all hardware resources
    // (ts_pool, pending_irq_slots, pred_snap_buf, comm_obs_stream) until teardown_locked().
    if (!dev_alive()) {
      std::fprintf(stderr,
                   "[GaudiRT FATAL] ~StreamProfiler(uid=%llu) outlived owning Device; "
                   "skipping detach to prevent UAF\n",
                   static_cast<unsigned long long>(
                       external_lease.state() ? external_lease.state()->device_uid : 0ull));
      enabled = false;
      fork_state->set_active(false);
      return;
    }
    disable_noexcept();
    fork_state->clear();
    const bool pred_snap_done =
        !main_has_unverified_work ||
        (!pred_snap_awaiting_submit && last_pred_snap_target > 0ull && stream_completion &&
         stream_completion->completed_target.load(std::memory_order_acquire) >=
             last_pred_snap_target);
    release_session_records_and_holds(/*can_rewind_pred_snap=*/pred_snap_done,
                                      /*keep_enabled=*/false);
  }

  void register_ts_for(SubmitRec& rec) noexcept {
    if (rec.ts_registered || rec.target == 0ull || !dev_alive()) return;
    auto sp = try_lock_live_stream();
    if (!sp) return;
    void* raw_cg = StreamInternalAccess::raw_cg_by_token(sp);
    if (!raw_cg) return;
    PHw& hw = dev_impl.profiler_hw;
    SlotRef slot{};
    TsChunk chunk{};
    if (!alloc_ts_slots(hw, 1u, slot, chunk)) {
      ++local_ts_overflow;
      return;
    }
    ts_store_release(chunk, slot.offset, 0ull);
    const int rc = scal_completion_group_register_timestamp(
        static_cast<scal_comp_group_handle_t>(raw_cg), rec.target, chunk.handle, slot.offset);
    if (rc == SCAL_SUCCESS) {
      rec.ts_slot = slot;
      rec.ts_registered = true;
      push_pending_slot(hw, slot, rec.session_id != 0ull ? rec.session_id : current_epoch,
                        /*is_obs=*/false);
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
  if (max_hw_timestamps > kMaxHwTimestampsCap) {
    throw std::invalid_argument(
        "StreamProfiler: max_hw_timestamps exceeds maximum supported capacity (16777216)");
  }
  impl_ = std::make_unique<Impl>(dev, compute_stream, this, max_hw_timestamps);
}

StreamProfiler::~StreamProfiler() = default;

void StreamProfiler::set_enabled(bool enabled) {
  auto& p = *impl_;
  if (enabled == p.enabled) return;
  if (!enabled) {
    p.disable_noexcept();
    return;
  }
  if (!p.dev_open()) {
    throw std::logic_error("StreamProfiler::set_enabled(true): owning Device is closed");
  }
  auto sp = p.try_lock_live_stream();
  if (!sp) {
    throw std::logic_error("StreamProfiler::set_enabled(true): attached Stream has been destroyed");
  }
  PHw& hw = p.dev_impl.profiler_hw;
  std::string err;
  uint64_t new_epoch = 0;
  {
    std::lock_guard<std::mutex> lk(hw.pool_mu);
    if (hw.active_owner != nullptr && hw.active_owner != this) {
      throw std::logic_error(
          "StreamProfiler: another profiler is already enabled on this Device");
    }
    if (!ensure_ts_pool_locked(p.dev_impl, p.max_hw_timestamps, err)) {
      throw std::runtime_error(
          "StreamProfiler: failed to initialize hardware timestamp pool: " + err);
    }
    if (!p.holding_ts) {
      ++hw.sessions_holding_ts;
      p.holding_ts = true;
    }
    new_epoch = next_nonzero_session_id(hw);
    p.owned_epochs.push_back(new_epoch);
    p.current_epoch = new_epoch;
    hw.active_owner = this;
    hw.pred_snap_oom = false;
    p.fork_state->set_last_submit_idx(
        p.submits.empty() ? -1 : static_cast<int32_t>(p.submits.size() - 1u));
    p.fork_state->set_active(true);
    StreamInternalAccess::set_profiler_by_token(sp, this, p.fork_state);
    hw.active_session_id.store(new_epoch, std::memory_order_release);
    p.enabled = true;
  }
}

bool StreamProfiler::is_enabled() const noexcept {
  return impl_ && impl_->enabled;
}

void StreamProfiler::reset() {
  auto& p = *impl_;
  const bool alive = p.dev_alive();
  bool main_synced = alive && !p.dev_faulted();
  if (main_synced && (!p.submits.empty() || p.main_has_unverified_work || p.holding_pred_snap)) {
    if (auto sp = p.try_lock_live_stream()) {
      try {
        StreamInternalAccess::sync_by_token(sp);
        p.main_has_unverified_work = false;
      } catch (...) {
        main_synced = false;
      }
    } else if (p.stream_completion) {
      const auto ph = p.stream_completion->wait_terminal(10'000'000ULL);
      main_synced = (ph == detail::StreamLifecyclePhase::Completed);
      if (main_synced) p.main_has_unverified_work = false;
    } else {
      main_synced = false;
    }
  }
  bool obs_synced = alive && !p.dev_faulted();
  Event obs_ev;
  uint64_t snap_obs_seq = UINT64_MAX;
  if (alive && !p.owned_epochs.empty()) {
    PHw& hw = p.dev_impl.profiler_hw;
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    if (hw.comm_obs_stream && StreamInternalAccess::expected_target(*hw.comm_obs_stream) > 0ull) {
      obs_ev = StreamInternalAccess::record_submitted_noexcept(*hw.comm_obs_stream);
      obs_synced = false;
    }
    std::lock_guard<std::mutex> plk(hw.pending_mu);
    snap_obs_seq = hw.next_pending_seq - 1ull;
  }
  if (obs_ev.valid() && alive && !p.dev_faulted()) {
    try {
      obs_ev.sync();
      obs_synced = true;
    } catch (...) {
      obs_synced = false;
    }
  }
  if (alive && !p.dev_faulted()) {
    const uint64_t drain_ns =
        (main_synced && obs_synced && !p.owned_epochs.empty()) ? kTsIrqDrainTimeoutNs : 0ull;
    (void)drain_pending_irq_slots(p.dev_impl, p.owned_epochs,
                                  /*mark_main_stuck=*/false, /*mark_obs_stuck=*/false,
                                  drain_ns, snap_obs_seq);
  }
  if (p.enabled && alive) {
    try {
      p.owned_epochs.reserve(1u);
    } catch (...) {
    }
  }
  p.release_session_records_and_holds(/*can_rewind_pred_snap=*/main_synced,
                                      /*keep_enabled=*/p.enabled);
  p.scopes.clear();
  p.scope_stack.clear();
  p.submits.clear();
  p.fork_state->clear();
  p.next_ts_reg_idx = 0;
  p.local_ts_overflow = 0;
  if (p.holding_pred_snap) {
    p.pred_snap_min_idx = p.pred_snap_max_idx;
  } else {
    p.pred_snap_min_idx = 0;
    p.pred_snap_max_idx = 0;
    p.pred_snap_awaiting_submit = false;
    p.last_pred_snap_target = 0;
  }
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
  if (!p.enabled) return 0ull;
  auto sp = p.try_lock_live_stream();
  if (!sp) return 0ull;
  if (p.scopes.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    ++p.local_ts_overflow;
    return 0ull;
  }
  ScopeRec rec{};
  rec.name = (name && name[0] != '\0') ? name : "unnamed";
  rec.category = category;
  rec.parent_idx = p.scope_stack.empty() ? -1 : p.scope_stack.back();
  rec.host_begin_ns = detail::monotonic_now_ns();
  rec.host_end_ns = rec.host_begin_ns;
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
  if (!p.enabled) return;
  try {
    p.fork_state->record_fork(comm_token, comm_bytes, detail::monotonic_now_ns(), fork_submit_idx);
  } catch (...) {
    ++p.local_ts_overflow;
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
                                     uint64_t submitted_target,
                                     bool require_pending_fork,
                                     uint64_t host_submit_ns_override,
                                     const char* graph_step_label) {
  auto& p = *impl_;
  if (!p.enabled) return -1;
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
                        graph_step_idx, submitted_target,
                        nullptr, has_fork, fork_idx, fork_host_ns,
                        /*is_profiler_overhead=*/false, host_submit_ns_override,
                        graph_step_label);
  } catch (...) {
    ++p.local_ts_overflow;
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
                                     uint64_t submitted_target,
                                     const detail::HwWorkMetrics* work,
                                     bool comm_has_fork,
                                     int32_t comm_fork_submit_idx,
                                     uint64_t comm_fork_host_ns,
                                     bool is_profiler_overhead,
                                     uint64_t host_submit_ns_override,
                                     const char* graph_step_label) {
  auto& p = *impl_;
  if (!p.enabled) return -1;
  try {
    if (p.submits.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      ++p.local_ts_overflow;
      return -1;
    }
    SubmitRec rec{};
    rec.target = target;
    rec.session_id = p.current_epoch;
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
    if (graph_step_label != nullptr && graph_step_label[0] != '\0') {
      rec.graph_step_label = graph_step_label;
    }
    rec.has_work = (work != nullptr);
    rec.is_profiler_overhead = is_profiler_overhead;
    if (work != nullptr) {
      rec.work = *work;
    }
    p.main_has_unverified_work = true;
    if (target != 0ull && p.pred_snap_awaiting_submit) {
      p.last_pred_snap_target = std::max(p.last_pred_snap_target, target);
      p.pred_snap_awaiting_submit = false;
    }
    const int32_t idx = static_cast<int32_t>(p.submits.size());
    p.submits.push_back(std::move(rec));
    if (!is_profiler_overhead) {
      p.fork_state->set_last_submit_idx(idx);
    }
    if (submitted_target >= target && target != 0ull) {
      flush_pending_timestamps(submitted_target);
    }
    return idx;
  } catch (...) {
    ++p.local_ts_overflow;
    return -1;
  }
}

bool StreamProfiler::alloc_pred_snap_lines(uint32_t num_lines,
                                           uint64_t& dev_addr_out,
                                           uint32_t& base_line_idx_out) {
  auto& p = *impl_;
  if (!p.enabled || num_lines == 0u || !p.dev_open() || p.dev_faulted()) return false;
  PHw& hw = p.dev_impl.profiler_hw;
  std::lock_guard<std::mutex> lk(hw.pool_mu);
  if (hw.pred_snap_oom) return false;
  if (hw.pred_snap_next > kMaxPredSnapLines || num_lines > kMaxPredSnapLines - hw.pred_snap_next) {
    return false;
  }
  if (!hw.pred_snap_buf) {
    try {
      hw.pred_snap_buf = p.dev_impl.alloc_from_pool(
          p.dev_impl.pool_hbm,
          static_cast<size_t>(kMaxPredSnapLines) * detail::kPredicateLineBytes,
          256u, /*track_external=*/false);
    } catch (...) {
      hw.pred_snap_oom = true;
      return false;
    }
  }
  base_line_idx_out = hw.pred_snap_next;
  dev_addr_out = hw.pred_snap_buf.dev_addr +
                 static_cast<uint64_t>(base_line_idx_out) * detail::kPredicateLineBytes;
  hw.pred_snap_next += num_lines;
  if (!p.holding_pred_snap) {
    ++hw.sessions_holding_pred_snap;
    p.holding_pred_snap = true;
    p.pred_snap_min_idx = base_line_idx_out;
  } else if (p.pred_snap_min_idx == p.pred_snap_max_idx) {
    p.pred_snap_min_idx = base_line_idx_out;
  }
  p.pred_snap_max_idx = hw.pred_snap_next;
  p.pred_snap_awaiting_submit = true;
  p.main_has_unverified_work = true;
  return true;
}

void StreamProfiler::attach_pred_mme_records(int32_t submit_idx,
                                             std::vector<detail::PredMmeSnapRef> refs) {
  auto& p = *impl_;
  if (submit_idx < 0 || static_cast<size_t>(submit_idx) >= p.submits.size()) return;
  p.submits[static_cast<size_t>(submit_idx)].pred_mme_refs = std::move(refs);
}

void StreamProfiler::flush_pending_timestamps(uint64_t submitted_target) {
  auto& p = *impl_;
  while (p.next_ts_reg_idx < p.submits.size()) {
    auto& rec = p.submits[p.next_ts_reg_idx];
    if (rec.target > submitted_target) break;
    p.register_ts_for(rec);
    ++p.next_ts_reg_idx;
  }
}

std::string StreamProfiler::export_json() {
  auto& p = *impl_;
  if (!p.dev_open()) {
    throw std::logic_error("StreamProfiler::export_json: owning Device is closed");
  }
  bool main_synced = false;
  if (auto sp = p.try_lock_live_stream()) {
    StreamInternalAccess::sync_by_token(sp);
    flush_pending_timestamps(StreamInternalAccess::submitted_target_by_token(sp));
    p.main_has_unverified_work = false;
    main_synced = true;
  } else if (p.stream_completion) {
    const auto ph = p.stream_completion->wait_terminal(10'000'000ULL);
    main_synced = (ph == detail::StreamLifecyclePhase::Completed);
    if (main_synced) p.main_has_unverified_work = false;
  }

  PHw& hw = p.dev_impl.profiler_hw;
  Event obs_ev;
  size_t snap_rec_count = 0u;
  uint64_t snap_obs_seq = 0ull;
  bool obs_synced = !p.owned_epochs.empty();
  if (!p.owned_epochs.empty()) {
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    if (hw.comm_obs_stream && StreamInternalAccess::expected_target(*hw.comm_obs_stream) > 0ull) {
      obs_ev = StreamInternalAccess::record_submitted_noexcept(*hw.comm_obs_stream);
      obs_synced = false;
    }
    snap_rec_count = hw.comm_hw_recs.size();
    std::lock_guard<std::mutex> plk(hw.pending_mu);
    snap_obs_seq = hw.next_pending_seq - 1ull;
  }
  if (obs_ev.valid()) {
    obs_ev.sync();
    obs_synced = true;
  }

  // Drain pending kernel IRQ timestamp stores outside obs_mu/pool_mu (Pitfall #40).
  (void)drain_pending_irq_slots(p.dev_impl, p.owned_epochs,
                                /*mark_main_stuck=*/main_synced,
                                /*mark_obs_stuck=*/obs_synced,
                                kTsIrqDrainTimeoutNs, snap_obs_seq);
  const std::vector<TsChunk> chunks = snapshot_chunks(hw);

  std::vector<CommHwRec> obs_snap;
  std::vector<uint64_t> staged_tx_bytes;
  uint64_t comm_ovf = 0ull;
  if (!p.owned_epochs.empty()) {
    obs_snap.reserve(snap_rec_count);
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    const size_t n_rec = std::min(snap_rec_count, hw.comm_hw_recs.size());
    for (size_t i = 0u; i < n_rec; ++i) {
      if (epoch_in_list(p.owned_epochs, hw.comm_hw_recs[i].session_id)) {
        obs_snap.push_back(hw.comm_hw_recs[i]);
      }
    }
    for (const auto& st : hw.staged_comm_hw) {
      if (epoch_in_list(p.owned_epochs, st.session_id)) {
        staged_tx_bytes.push_back(st.tx_bytes);
      }
    }
    for (const auto& kv : hw.comm_overflow_by_session) {
      if (epoch_in_list(p.owned_epochs, kv.first)) {
        comm_ovf += kv.second;
      }
    }
  }

  std::vector<detail::ProfCommHwIntervalInput> comm_hw_in;
  comm_hw_in.reserve(obs_snap.size() + staged_tx_bytes.size());
  for (const auto& iv : obs_snap) {
    detail::ProfCommHwIntervalInput in{};
    in.tx_bytes = iv.tx_bytes;
    in.has_rtr = iv.has_rtr;
    if (iv.all_registered) {
      uint64_t t0 = 0, tr = 0, t1 = 0;
      const bool ok0 = read_slot(chunks, iv.start, t0);
      const bool okr = !iv.has_rtr || read_slot(chunks, iv.rtr, tr);
      const bool ok1 = read_slot(chunks, iv.end, t1);
      if (ok0 && okr && ok1) {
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

  std::vector<detail::ProfScopeInput> scopes_in;
  scopes_in.reserve(p.scopes.size());
  for (const auto& sc : p.scopes) {
    scopes_in.push_back(detail::ProfScopeInput{
        sc.name, sc.category, sc.parent_idx, sc.host_begin_ns, sc.host_end_ns,
        sc.flops, sc.hbm_bytes, sc.comm_bytes});
  }

  std::vector<uint32_t> pred_snap_host;
  const uint32_t snap_base = p.pred_snap_min_idx;
  const uint32_t snap_count =
      (p.pred_snap_max_idx > p.pred_snap_min_idx) ? (p.pred_snap_max_idx - p.pred_snap_min_idx) : 0u;
  if (snap_count > 0u && main_synced && p.dev_open()) {
    uint64_t snap_dev_addr = 0ull;
    {
      std::lock_guard<std::mutex> lk(hw.pool_mu);
      if (hw.pred_snap_buf) {
        snap_dev_addr = hw.pred_snap_buf.dev_addr +
                        static_cast<uint64_t>(snap_base) * detail::kPredicateLineBytes;
      }
    }
    if (snap_dev_addr != 0ull) {
      const size_t nbytes = static_cast<size_t>(snap_count) * detail::kPredicateLineBytes;
      pred_snap_host.resize(nbytes / sizeof(uint32_t), 0u);
      p.dev_for_d2h->copy_d2h(pred_snap_host.data(), snap_dev_addr, nbytes);
    }
  }

  constexpr size_t kWordsPerPredLine = detail::kPredicateLineBytes / sizeof(uint32_t);
  std::vector<detail::ProfSubmitInput> submits_in;
  submits_in.reserve(p.submits.size());
  for (const auto& s : p.submits) {
    detail::ProfSubmitInput in{};
    in.host_submit_ns = s.host_submit_ns;
    if (s.ts_registered) {
      uint64_t v = 0ull;
      if (read_slot(chunks, s.ts_slot, v)) {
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
    in.graph_step_label = s.graph_step_label;
    in.has_work = s.has_work;
    in.is_profiler_overhead = s.is_profiler_overhead;
    in.work = s.work;
    if (!s.pred_mme_refs.empty() && !pred_snap_host.empty()) {
      for (const auto& ref : s.pred_mme_refs) {
        if (ref.snap_line_idx < snap_base) continue;
        const size_t word_idx =
            static_cast<size_t>(ref.snap_line_idx - snap_base) * kWordsPerPredLine +
            static_cast<size_t>(ref.pred_id);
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
        if (in.work.unknown_hbm_ops > 0u && (ref.hbm_valid || !executed)) {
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
    submits_in.push_back(std::move(in));
  }

  const detail::ProfReport report = detail::analyze_prof_timeline(
      scopes_in, submits_in, p.local_ts_overflow + comm_ovf,
      p.total_graph_replays, comm_hw_in);
  return detail::format_prof_report_json(report);
}

std::string StreamProfiler::empty_report_json() {
  return detail::format_prof_report_json(detail::ProfReport{});
}

namespace detail {

void profiler_stage_comm_hw_interval(Device::Impl& dev_impl,
                                     uint64_t session_id,
                                     const LongSoRef& start_ref,
                                     const LongSoRef& end_ref,
                                     uint64_t tx_bytes,
                                     const LongSoRef& rtr_end_ref) noexcept {
  if (session_id == 0ull || !start_ref.valid() || !end_ref.valid() ||
      end_ref.target < start_ref.target) {
    return;
  }
  uint64_t rtr_target = rtr_end_ref.valid() ? rtr_end_ref.target : 0ull;
  if (rtr_target != 0ull && (rtr_target < start_ref.target || end_ref.target < rtr_target)) {
    rtr_target = 0ull;
  }
  PHw& hw = dev_impl.profiler_hw;
  if (hw.active_session_id.load(std::memory_order_acquire) != session_id) return;
  try {
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    if (hw.active_session_id.load(std::memory_order_acquire) != session_id) return;
    hw.staged_comm_hw.push_back(StagedCommHw{
        session_id, start_ref.sm_base, start_ref.sm_idx, start_ref.so_idx,
        start_ref.target, rtr_target, end_ref.target, tx_bytes});
    hw.has_staged_comm.store(true, std::memory_order_release);
  } catch (...) {
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    record_comm_overflow_locked(hw, session_id, (rtr_target != 0ull) ? 3ull : 2ull);
  }
}

void profiler_flush_comm_hw_intervals(const Device& dev, uint32_t so_idx) noexcept {
  Device::Impl& dev_impl = dev.impl();
  PHw& hw = dev_impl.profiler_hw;
  if (!hw.has_staged_comm.load(std::memory_order_acquire)) return;
  try {
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    if (hw.staged_comm_hw.empty()) {
      hw.has_staged_comm.store(false, std::memory_order_release);
      return;
    }
    const uint64_t cur_sid = hw.active_session_id.load(std::memory_order_acquire);

    size_t match_count = 0u;
    size_t stale_count = 0u;
    size_t total_refs_needed = 0u;
    for (const auto& iv : hw.staged_comm_hw) {
      if (iv.so_idx != so_idx) continue;
      if (iv.session_id == cur_sid && cur_sid != 0ull) {
        ++match_count;
        total_refs_needed += (iv.rtr_end_target != 0ull) ? 3u : 2u;
      } else if (iv.session_id != 0ull) {
        ++stale_count;
      }
    }

    // Pre-reserve ALL containers before swapping staged_comm_hw so bad_alloc is lossless,
    // reusing persistent scratch buffers on PHw (0 heap allocations per flush).
    hw.comm_hw_recs.reserve(hw.comm_hw_recs.size() + match_count + stale_count);
    auto& batch = hw.flush_batch_scratch;
    auto& remain = hw.flush_remain_scratch;
    auto& obs_refs = hw.flush_obs_refs_scratch;
    auto& obs_targets = hw.flush_obs_targets_scratch;
    auto& ref_offsets = hw.flush_ref_offsets_scratch;
    batch.clear();
    remain.clear();
    obs_refs.clear();
    ref_offsets.clear();
    batch.reserve(match_count);
    remain.reserve(hw.staged_comm_hw.size());
    obs_refs.reserve(total_refs_needed);
    obs_targets.assign(total_refs_needed, 0ull);
    ref_offsets.reserve(match_count);

    for (const auto& iv : hw.staged_comm_hw) {
      if (iv.so_idx != so_idx) {
        remain.push_back(iv);
      } else if (iv.session_id == cur_sid && cur_sid != 0ull) {
        batch.push_back(iv);
      } else if (iv.session_id != 0ull) {
        // Staged entry from a disabled/prior epoch: emit an unresolved record so its
        // owning session honestly marks timing_complete=false instead of silently dropping.
        hw.comm_hw_recs.push_back(CommHwRec{
            iv.session_id, SlotRef{}, SlotRef{}, SlotRef{},
            iv.tx_bytes, (iv.rtr_end_target != 0ull), false});
      }
    }
    hw.staged_comm_hw.swap(remain);
    remain.clear();
    hw.has_staged_comm.store(!hw.staged_comm_hw.empty(), std::memory_order_release);
    if (batch.empty()) return;

    auto drop_range = [&](size_t from) noexcept {
      for (size_t i = from; i < batch.size(); ++i) {
        const bool has_rtr = (batch[i].rtr_end_target != 0ull);
        record_comm_overflow_locked(hw, cur_sid, has_rtr ? 3ull : 2ull);
        hw.comm_hw_recs.push_back(CommHwRec{
            cur_sid, SlotRef{}, SlotRef{}, SlotRef{}, batch[i].tx_bytes, has_rtr, false});
      }
    };

    if (!dev_impl.lifetime || !dev_impl.lifetime->is_open() || dev_impl.is_faulted()) {
      drop_range(0u);
      return;
    }
    if (!hw.comm_obs_stream) {
      try {
        hw.comm_obs_stream = std::make_unique<Stream>(
            StreamInternalAccess::create_internal(dev, StreamKind::DmaH2D, 2u,
                                                  /*track_external=*/false));
      } catch (...) {
        drop_range(0u);
        return;
      }
    }

    Stream& obs = *hw.comm_obs_stream;
    void* raw_cg = StreamInternalAccess::raw_cg_handle(obs);
    if (!raw_cg) {
      drop_range(0u);
      return;
    }

    const uint32_t ccb_sz = StreamInternalAccess::ccb_size(obs);
    const size_t max_ccb_refs =
        (ccb_sz > detail::kCcbSafetyMarginBytes)
            ? static_cast<size_t>((ccb_sz - detail::kCcbSafetyMarginBytes) / kObsBytesPerRef)
            : 3u;
    size_t n_emit = 0u;
    size_t emit_refs = 0u;
    while (n_emit < batch.size()) {
      const size_t need = (batch[n_emit].rtr_end_target != 0ull) ? 3u : 2u;
      if (emit_refs + need > max_ccb_refs) break;
      emit_refs += need;
      ++n_emit;
    }
    while (n_emit > 0u &&
           !StreamInternalAccess::try_ensure_ccb_space_noblock(
               obs, static_cast<uint32_t>(emit_refs * kObsBytesPerRef + kObsTailReserveBytes))) {
      --n_emit;
      emit_refs -= (batch[n_emit].rtr_end_target != 0ull) ? 3u : 2u;
    }

    // Reserve ts_pool slots BEFORE submitting observer barriers to avoid emitting barriers
    // whose timestamps cannot be stored.
    SlotRef base_slot{};
    TsChunk chunk{};
    while (n_emit > 0u && !alloc_ts_slots(hw, static_cast<uint32_t>(emit_refs), base_slot, chunk)) {
      --n_emit;
      emit_refs -= (batch[n_emit].rtr_end_target != 0ull) ? 3u : 2u;
    }

    if (n_emit > 0u) {
      for (size_t i = 0u; i < n_emit; ++i) {
        const auto& iv = batch[i];
        ref_offsets.push_back(obs_refs.size());
        obs_refs.push_back(LongSoRef{iv.sm_base, iv.sm_idx, iv.so_idx, iv.start_target});
        if (iv.rtr_end_target != 0ull) {
          obs_refs.push_back(LongSoRef{iv.sm_base, iv.sm_idx, iv.so_idx, iv.rtr_end_target});
        }
        obs_refs.push_back(LongSoRef{iv.sm_base, iv.sm_idx, iv.so_idx, iv.end_target});
      }
      try {
        StreamInternalAccess::encode_and_submit_obs_barriers(
            obs, obs_refs.data(), obs_refs.size(), obs_targets.data());
      } catch (...) {
        drop_range(0u);
        return;
      }

      auto cg = static_cast<scal_comp_group_handle_t>(raw_cg);
      uint32_t cur_off = base_slot.offset;
      for (size_t i = 0u; i < n_emit; ++i) {
        const bool has_rtr = (batch[i].rtr_end_target != 0ull);
        const size_t ro = ref_offsets[i];
        const SlotRef s0{base_slot.chunk_idx, cur_off++};
        const SlotRef sr = has_rtr ? SlotRef{base_slot.chunk_idx, cur_off++} : SlotRef{};
        const SlotRef s1{base_slot.chunk_idx, cur_off++};
        ts_store_release(chunk, s0.offset, 0ull);
        if (has_rtr) ts_store_release(chunk, sr.offset, 0ull);
        ts_store_release(chunk, s1.offset, 0ull);
        const int rc0 = scal_completion_group_register_timestamp(
            cg, obs_targets[ro], chunk.handle, s0.offset);
        if (rc0 == SCAL_SUCCESS) push_pending_slot(hw, s0, cur_sid, /*is_obs=*/true);
        const int rcr = has_rtr
            ? scal_completion_group_register_timestamp(cg, obs_targets[ro + 1u], chunk.handle, sr.offset)
            : SCAL_SUCCESS;
        if (has_rtr && rcr == SCAL_SUCCESS) push_pending_slot(hw, sr, cur_sid, /*is_obs=*/true);
        const int rc1 = scal_completion_group_register_timestamp(
            cg, obs_targets[ro + (has_rtr ? 2u : 1u)], chunk.handle, s1.offset);
        if (rc1 == SCAL_SUCCESS) push_pending_slot(hw, s1, cur_sid, /*is_obs=*/true);
        hw.comm_hw_recs.push_back(CommHwRec{
            cur_sid, s0, sr, s1, batch[i].tx_bytes, has_rtr,
            (rc0 == SCAL_SUCCESS && rcr == SCAL_SUCCESS && rc1 == SCAL_SUCCESS)});
      }
    }
    drop_range(n_emit);
  } catch (...) {
    const uint64_t sid = hw.active_session_id.load(std::memory_order_acquire);
    if (sid != 0ull) {
      std::lock_guard<std::mutex> olk(hw.obs_mu);
      record_comm_overflow_locked(hw, sid, 2ull);
    }
  }
}

void profiler_hw_teardown_streams(Device::Impl& dev_impl, bool faulted) noexcept {
  PHw& hw = dev_impl.profiler_hw;
  hw.active_session_id.store(0ull, std::memory_order_release);
  hw.has_staged_comm.store(false, std::memory_order_release);
  std::unique_ptr<Stream> obs_drop;
  {
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    hw.staged_comm_hw.clear();
    hw.comm_hw_recs.clear();
    hw.comm_overflow_by_session.clear();
    obs_drop = std::move(hw.comm_obs_stream);
  }
  obs_drop.reset();
  const bool faulted_after = faulted || dev_impl.is_faulted();
  {
    std::lock_guard<std::mutex> lk(hw.pool_mu);
    hw.active_owner = nullptr;
    if (!faulted_after) {
      hw.pred_snap_buf.reset();
    }
  }
}

void profiler_hw_unmap_pools(Device::Impl& dev_impl) noexcept {
  PHw& hw = dev_impl.profiler_hw;
  std::lock_guard<std::mutex> lk(hw.pool_mu);
  for (const auto& c : hw.chunks) {
    if (c.buf != nullptr && c.mmap_bytes > 0u) {
#ifdef __linux__
      ::munmap(static_cast<void*>(c.buf), c.mmap_bytes);
#endif
    }
  }
  hw.chunks.clear();
  hw.active_chunk = 0u;
  hw.ts_next = 0u;
  hw.ts_budget = 0u;
  hw.unmapped_retry_handle = 0ull;
  hw.unmapped_retry_cap = 0u;
  {
    std::lock_guard<std::mutex> plk(hw.pending_mu);
    hw.pending_irq_slots.clear();
    hw.any_permanently_stuck = false;
  }
}

Event device_record_profiler_obs_event(const Device& dev) noexcept {
  try {
    PHw& hw = dev.impl().profiler_hw;
    std::lock_guard<std::mutex> olk(hw.obs_mu);
    if (hw.comm_obs_stream && StreamInternalAccess::expected_target(*hw.comm_obs_stream) > 0ull) {
      return StreamInternalAccess::record_submitted_noexcept(*hw.comm_obs_stream);
    }
  } catch (...) {
  }
  return Event{};
}

}  // namespace detail

}  // namespace gaudirt
