// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

#include "gaudirt/comm.hpp"
#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/tpc_elf.hpp"

#include "hazard_engine.hpp"
#include "mme_internal.hpp"
#include "profiler_math.hpp"
#include "runtime_guards.hpp"
#include "sram_code_pool.hpp"
#include "hw/gaudi2_arc_eng_packets.h"
#include "hw/gaudi2_arc_sched_packets.h"
#include "hw/scal.h"
#include "hw/sync_pool.hpp"

namespace gaudirt {

class StreamProfiler;

namespace detail {
class HblTransport;
}  // namespace detail

inline constexpr uint32_t kMaxCommStreamsPerDevice = 8u;
// Deadlock-freedom concurrency window limits for a single composite GraphExec.
// Sequential multi-layer graphs (e.g. 64-layer / 128-collective whole models) have
// concurrency window == 1 and are completely unbounded in total step count.
inline constexpr size_t kMaxConcurrentUnjoinedComms = 8u;
inline constexpr size_t kMaxConcurrentForkComputeSegs = 16u;
// Single source of truth for per-Stream patch/eager ring capacities (shared by compile/launch/eager).
inline constexpr size_t kStreamRingBytes = 16u * 1024u * 1024u;    // 16 MiB host_shared ring (MME/TPC)
inline constexpr size_t kStreamHbmRingBytes = 4u * 1024u * 1024u;  // 4 MiB hbm_shared ring (EDMA)
inline constexpr uint32_t kComputeCcbBytes = 1024u * 1024u;        // 1 MiB host_shared CCB (Compute/Comm/obs)

struct BufferAccess {
  static scal_buffer_handle_t raw(const Buffer& b) noexcept {
    return static_cast<scal_buffer_handle_t>(b.handle_);
  }
  static void set(Buffer& b, scal_buffer_handle_t h, uint64_t uid, bool external,
                  std::shared_ptr<detail::DeviceLifetimeState> lt) noexcept {
    b.handle_ = h;
    b.device_uid_ = uid;
    b.tracked_external_ = external;
    b.lifetime_ = std::move(lt);
  }
  static void detach_external(Buffer& b) noexcept {
    if (b.tracked_external_ && b.lifetime_) {
      b.lifetime_->release_external(detail::DeviceResourceKind::Buffer);
      b.tracked_external_ = false;
    }
  }
  static void release_without_free(Buffer& b) noexcept {
    detach_external(b);
    b.handle_ = nullptr;
    b.dev_addr = 0;
    b.core_addr = 0;
    b.host_ptr = nullptr;
    b.size = 0;
    b.device_uid_ = 0;
    b.lifetime_.reset();
  }
};

struct HostBufferAccess {
  static void detach_external(HostBuffer& b) noexcept {
    if (b.tracked_external_ && b.lifetime_) {
      b.lifetime_->release_external(detail::DeviceResourceKind::HostBuffer);
      b.tracked_external_ = false;
    }
  }
  static void* release_raw_host_ptr_without_unmap(HostBuffer& b,
                                                  RetireNode** out_node = nullptr) noexcept {
    detach_external(b);
    void* p = b.host_ptr;
    if (out_node) {
      *out_node = b.retire_node_;
      b.retire_node_ = nullptr;
    }
    b.fd_ = -1;
    b.host_ptr = nullptr;
    b.dev_addr = 0;
    b.size = 0;
    b.device_uid_ = 0;
    b.lifetime_.reset();
    return p;
  }
};

struct HostMappingAccess {
  static void detach_external(HostMapping& m) noexcept {
    if (m.tracked_external_ && m.lifetime_) {
      m.lifetime_->release_external(detail::DeviceResourceKind::HostMapping);
      m.tracked_external_ = false;
    }
  }
  static void release_without_unmap(HostMapping& m) noexcept {
    detach_external(m);
    m.fd_ = -1;
    m.host_ptr = nullptr;
    m.dev_addr = 0;
    m.size = 0;
    m.unmap_dev_addr_ = 0;
    m.device_uid_ = 0;
    m.lifetime_.reset();
  }
};

// Owned physical TPC machine-code allocation (either an on-chip SRAM code-pool slice
// or a 4 GiB-aligned HBM fallback Buffer), shared via `std::shared_ptr` across
// `TpcKernel`, `GraphExec`, and in-flight `Stream` tickets. Unifies normal release,
// dedup-table eviction, and fail-stop quarantine in one destructor without fabricating
// invalid `Buffer` handles.
struct TpcCodeAlloc {
  uint64_t dev_addr = 0;
  size_t size = 0;
  bool in_sram = false;
  bool spill_recorded = false;
  std::shared_ptr<detail::SramCodePool> sram_pool;
  std::shared_ptr<DeviceLifetimeState> lifetime;
  Buffer hbm_buf;
  std::weak_ptr<detail::TpcCodeDedupTable<TpcCodeAlloc>> dedup_table;
  uint64_t dedup_hash = 0;
  uint64_t dedup_id = 0;

  ~TpcCodeAlloc() noexcept;
};

struct TpcKernelAccess {
  static std::shared_ptr<TpcCodeAlloc> code_alloc(const TpcKernel& k) {
    return k.code_;
  }
  static uint64_t device_uid(const TpcKernel& k) {
    return k.device_uid_;
  }
  static TpcKernel load_raw_text_internal(const Device& dev, const uint8_t* text_bytes,
                                          size_t text_size, bool small_vlm = false);
};

enum class CommOpKind : uint8_t {
  AllReduce = 0,
  ReduceScatter = 1,
  AllGather = 2,
  AllToAll = 3,
  Broadcast = 4,
  AllGatherV = 5,
  ReduceScatterV = 6,
  AllToAllV = 7,
};

inline constexpr bool is_variable_comm_op(CommOpKind kind) noexcept {
  return kind == CommOpKind::AllGatherV ||
         kind == CommOpKind::ReduceScatterV ||
         kind == CommOpKind::AllToAllV;
}

inline const char* comm_op_name(CommOpKind kind) noexcept {
  switch (kind) {
    case CommOpKind::AllReduce:      return "Comm::all_reduce";
    case CommOpKind::ReduceScatter:  return "Comm::reduce_scatter";
    case CommOpKind::AllGather:      return "Comm::all_gather";
    case CommOpKind::AllToAll:       return "Comm::all_to_all";
    case CommOpKind::Broadcast:      return "Comm::broadcast";
    case CommOpKind::AllGatherV:     return "Comm::all_gather_v";
    case CommOpKind::ReduceScatterV: return "Comm::reduce_scatter_v";
    case CommOpKind::AllToAllV:      return "Comm::all_to_all_v";
  }
  return "Comm::collective";
}

struct CommSliceSlotData {
  uint32_t world_size = 0;
  size_t unit_bytes = 1u;  // LCM of required byte units across bound collectives (e.g. 2 for BF16 RSv)
  std::array<size_t, 8> max_send_bytes{};
  std::array<size_t, 8> max_recv_bytes{};
  std::array<size_t, 8> cur_send_bytes{};
  std::array<size_t, 8> cur_recv_bytes{};
};

struct LinkedCommSelfCopy {
  uint32_t comm_slice_patch_id = 0;
  uint32_t edma_bytes_patch_id = 0;
  uint32_t src_addr_patch_id = 0;
  uint32_t dst_addr_patch_id = 0;
  AddrRef orig_send{};
  AddrRef orig_recv{};
  CommOpKind kind = CommOpKind::AllGatherV;
  uint32_t rank = 0;
};

struct CommStep {
  std::weak_ptr<Comm::Impl> comm_wp;
  const void* comm_identity = nullptr;  // Opaque Comm::Impl* identity for per-Comm FIFO analysis
  uint64_t device_uid = 0;
  CommOpKind kind = CommOpKind::AllReduce;
  AddrRef send{};
  AddrRef recv{};
  size_t count = 0;       // total elems (AllReduce/Broadcast) or per-rank shard elems (RS / AG / A2A)
  size_t send_bytes = 0;  // exact byte span read by NIC on `send` (max span for *_v slots)
  size_t recv_bytes = 0;  // exact byte span written by NIC on `recv` (max span for *_v slots)
  DType dtype = DType::BF16;
  ReduceOp op = ReduceOp::Sum;
  uint32_t root = 0;      // Root rank when kind == CommOpKind::Broadcast
  uint32_t comm_slice_patch_id = 0;       // >0 iff bound to a hot-patchable CommSlices PatchSlot
  size_t required_unit_bytes = 1u;        // Element byte width alignment committed in add_comm_launch_step
  std::array<size_t, 8> var_send_bytes{};  // Static or max per-rank send bytes (*_v ops)
  std::array<size_t, 8> var_recv_bytes{};  // Static or max per-rank recv bytes (*_v ops)
  bool use_small_inbox = false;
  bool use_small_broadcast = false;
  uint8_t small_inbox_slot = 0;  // Fixed capture-time ring slot (0..kNumSyncSlots-1) -> 0 PatchSlots, 100% HBM descriptors!
  // Lazily populated once on first launch for unregistered fixed-address > 64 KiB GraphExec steps
  // (0 ns OOB on all subsequent replays, zero hidden staging copies).
  mutable bool has_cached_peer_vas = false;
  mutable std::array<uint64_t, 8> cached_peer_recv_vas{};
  std::vector<int32_t> wait_steps;  // Fork / predecessor step indices to hardware-wait on before launch
};

struct StaticPredChunk {
  bool has_tpc = false;
  bool has_mme = false;
  bool tpc_single_static_chunk = true;
  bool mme_single_static_chunk = true;
  uint16_t tpc_stat_eng_offset_chunks = 0;  // 0 = shared 256B static chunk; >0 = per-engine chunks
  uint16_t mme_stat_eng_offset_chunks = 0;
  Buffer tpc_meta_buf;  // 256B dyn + static ECB chunks (hbm_shared)
  Buffer mme_meta_buf;  // 256B dyn + static ECB chunks (hbm_shared)
  std::vector<uint8_t> tpc_meta_cpu;
  std::vector<uint8_t> mme_meta_cpu;
};

namespace detail {

struct PredMmeSnapRef {
  uint32_t snap_line_idx = 0;
  uint8_t pred_id = 0;
  uint64_t bf16_flops = 0;
  uint64_t fp16_flops = 0;
  uint64_t fp8_flops = 0;
  uint64_t mme_hbm_bytes = 0;
  bool hbm_valid = true;
};

}  // namespace detail

struct PredMmeWorkRec {
  AddrRef pred_line{};
  uint8_t pred_id = 0;
  uint32_t range_idx = UINT32_MAX;
  uint32_t line_off = 0;
  uint64_t bf16_flops = 0;
  uint64_t fp16_flops = 0;
  uint64_t fp8_flops = 0;
  AddrRef addr_a{};
  AddrRef addr_b{};
  AddrRef addr_c{};
  uint64_t a_bytes = 0;
  uint64_t b_bytes = 0;
  uint64_t c_bytes = 0;
  bool hbm_valid = true;
};

struct PredLineRange {
  AddrRef base_line{};
  uint32_t num_lines = 1;  // Coalesced contiguous 256B predicate lines
};

struct StaticPredSubSeg {
  bool has_tpc = false;
  bool has_mme = false;
  uint16_t expected_signals = 0;    // 24 (TPC) + 2 (MME)
  uint32_t num_pipe_sobs_used = 0;  // 0..128 ComputeDcore0 exclusive inline SOBs reset before epoch
  Buffer tpc_code_buf;  // Single HBM code buffer shared by all TPC chunks in this epoch
  Buffer mme_code_buf;  // Single HBM code buffer shared by all MME chunks in this epoch
  std::vector<uint8_t> tpc_code_cpu;
  std::vector<uint8_t> mme_code_cpu;
  std::vector<StaticPredChunk> chunks;  // Pipelined <=8191B chunks queued without ARC stall
  std::vector<detail::AddrPatchTarget> addr_patches;
  std::vector<detail::SrfPatchTarget> srf_patches;
  std::vector<detail::SlotOffsetBounds> addr_slot_bounds;
  std::vector<PredMmeWorkRec> pred_mme_ops;
  std::vector<PredLineRange> pred_snap_ranges;
  size_t num_mme_ops = 0;
  size_t num_tpc_ops = 0;
  detail::HwWorkMetrics work{};
  detail::PatchedWorkPlan patched_work{};
};

struct StaticPredSegment {
  std::vector<StaticPredSubSeg> sub_segs;
  std::vector<detail::UnorderedAliasPair> alias_pairs;
  size_t num_mme_ops = 0;
  size_t num_tpc_ops = 0;
  size_t immutable_blob_bytes = 0;
  size_t patched_blob_bytes = 0;
  detail::HwWorkMetrics work{};
  detail::PatchedWorkPlan patched_work{};
};

inline size_t aligned_ring_snap_bytes(size_t n) {
  return (n == 0u) ? 0u : detail::checked_align_up_sz(std::max<size_t>(n, 256u), 256u);
}

// Single source of truth for the host_shared ring bytes consumed by one StaticPredSubSeg
// (covers both un-uploaded metadata chunks on eager upload_to_device=false paths and
// ring-resident patched/eager TPC/MME descriptor blobs).
inline size_t compute_static_pred_subseg_ring_need(const StaticPredSubSeg& sub,
                                                   bool include_meta_cpu = true) {
  size_t need = 0u;
  if (include_meta_cpu) {
    for (const auto& ch : sub.chunks) {
      if (ch.has_tpc && !ch.tpc_meta_buf) need += ch.tpc_meta_cpu.size();
      if (ch.has_mme && !ch.mme_meta_buf) need += ch.mme_meta_cpu.size();
    }
  }
  if (sub.has_tpc && !sub.tpc_code_cpu.empty()) {
    need += aligned_ring_snap_bytes(sub.tpc_code_cpu.size());
  }
  if (sub.has_mme && !sub.mme_code_cpu.empty()) {
    need += aligned_ring_snap_bytes(sub.mme_code_cpu.size());
  }
  return need;
}

inline size_t compute_static_pred_subseg_ccb_need(const StaticPredSubSeg& sub) noexcept {
  return 4096u + static_cast<size_t>(sub.num_pipe_sobs_used) * 16u + sub.chunks.size() * 64u;
}

struct GraphStep {
  enum class Kind : uint8_t { Compute = 0, CommLaunch = 1, ComputeWaitComm = 2, StaticPredCompute = 3 };
  Kind kind = Kind::Compute;
  std::shared_ptr<GraphExec::Impl> compute_seg;
  std::shared_ptr<StaticPredSegment> static_pred_seg;
  CommStep comm_step;
  int32_t wait_comm_step = -1;  // Target CommLaunch step index when kind == ComputeWaitComm
  std::string label;            // Capture/compile-time attribution label (zero Pass-1 cost)
};

struct StreamInternalAccess {
  static Stream create_internal(const Device& dev, StreamKind kind, uint32_t index,
                                bool track_external = false);
  static Stream create_comm_stream(const Device& dev);
  static const Device& device(const Stream& s);
  static void emit_lbw_write(Stream& s, uint64_t mmio_addr, uint32_t data);
  static void emit_wait_long_so(Stream& s, const detail::LongSoRef& ref,
                                uint32_t fence_id, bool submit_now);
  static void emit_wait_gp_sob(Stream& s, const detail::SobRef& sob,
                               const detail::MonRef& mon, uint16_t target,
                               uint32_t fence_id, bool auto_dec, bool submit_now);
  static void emit_reset_sob(Stream& s, const detail::SobRef& sob,
                             uint16_t val, bool submit_now);
  static void submit_now(Stream& s);
  // Submits buffered CCB commands only if pi != submitted_pi; returns true iff a submit occurred.
  static bool submit_if_dirty(Stream& s);
  static bool ccb_dirty(const Stream& s) noexcept;
  static void ensure_ccb_space(Stream& s, uint32_t need_bytes);
  static uint32_t ccb_pi(const Stream& s);
  static uint32_t ccb_size(const Stream& s);
  static uint32_t ccb_used_from_tail(const Stream& s) noexcept;
  static std::vector<Event> snapshot_pending_waits(const Stream& s);
  static void prune_and_advance_comm_ccb_tail(Stream& comm_stream) noexcept;
  static bool event_is_capture(const Event& ev) noexcept;
  static size_t event_wait_count(const Event& ev) noexcept;
  static void resolve_event_for_comm_wait(const Event& ev, uint64_t comm_dev_uid);
  static uint64_t bump_comm_target_and_signal(Stream& comm_stream, bool submit_now = true);
  static void record_pending_wait(Stream& s, Event ev);
  // Records an eager Event without flushing dirty CCB commands (for callers that defer
  // doorbell submission to a batched composite flush, e.g. Comm submit_now=false).
  static Event record_no_flush(Stream& s);
  static void wait_target(Stream& s, uint64_t target, uint64_t timeout_us = 10'000'000ULL);
  static void observe_wait_target(const Stream& s, uint64_t target, uint64_t timeout_us = 10'000'000ULL);
  static void encode_and_submit_obs_barriers(Stream& obs, const detail::LongSoRef* refs,
                                             size_t n_refs, uint64_t* out_targets);
  static bool poll_target(Stream& s, uint64_t target);
  static detail::LongSoRef current_long_so(const Stream& s);
  static detail::LongSoRef event_long_so(const Event& ev);
  static detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> collect_frontier(Stream& s);
  static uint32_t hw_wait_fence_id(const Stream& s);
  static uint64_t capture_graph_id(const Stream& s);
  static uint64_t comm_attached_graph_id(const Stream& comm_stream);
  static bool is_comm_capture_attached(const Stream& comm_stream);
  static void validate_capture_addr_ref(const Stream& compute_stream, const AddrRef& ref);
  static void validate_capture_comm_slice_arg(Stream& compute_stream,
                                              const CommSliceArg& slices,
                                              uint32_t expected_world_size,
                                              size_t required_unit_bytes = 1u,
                                              bool commit = true);
  static void validate_forked_comm_slice_arg(Stream& comm_stream,
                                             const CommSliceArg& slices,
                                             uint32_t expected_world_size,
                                             size_t required_unit_bytes = 1u,
                                             bool commit = true);
  static void add_linked_comm_self_copy(Stream& compute_stream, LinkedCommSelfCopy link);
  static void join_comm_frontier_into_compute(Stream& compute_stream, Stream& comm_stream);
  static uint32_t next_comm_inbox_slot(Stream& compute_stream, const void* comm_identity);
  static void record_captured_comm_step(Stream& compute_stream, Stream& comm_stream, CommStep step);
  static void record_forked_comm_step(Stream& comm_stream, CommStep step);
  static void flush_eager_batch(Stream& s);
  static void fault_and_quarantine(Stream& s) noexcept;
  static uint64_t submit_epoch(const Stream& s) noexcept;
  static bool is_faulted(const Stream& s) noexcept;
  static void work_epoch(const Stream& s, uint64_t& expected_target,
                         uint64_t& external_wait_gen, bool& has_eager_batch) noexcept;
  static size_t pdma_batch_max_descs(const Stream& s) noexcept;
  static void prepare_wait_producer(Stream& consumer, const Stream& producer);
  static Event record_and_wait_prepared_noexcept(Stream& producer, Stream& consumer) noexcept;
  static Event record_submitted_noexcept(Stream& s) noexcept;
  static std::weak_ptr<void> weak_impl_token(const Stream& s) noexcept;
  static std::shared_ptr<detail::EventCompletionState> completion_state(const Stream& s) noexcept;
  static void set_profiler_by_token(
      const std::shared_ptr<void>& token, StreamProfiler* profiler,
      std::shared_ptr<detail::ProfilerForkState> fork_state = nullptr) noexcept;
  static void clear_profiler_by_token(const std::weak_ptr<void>& token,
                                      const StreamProfiler* expected) noexcept;
  static void* raw_cg_by_token(const std::shared_ptr<void>& token) noexcept;
  static uint64_t expected_target_by_token(const std::shared_ptr<void>& token) noexcept;
  static uint64_t submitted_target_by_token(const std::shared_ptr<void>& token) noexcept;
  static bool is_capturing_by_token(const std::shared_ptr<void>& token) noexcept;
  static void sync_by_token(const std::shared_ptr<void>& token, uint64_t timeout_us = 10'000'000ULL);
  static bool has_profiler(const Stream& s) noexcept;
  static bool try_ensure_ccb_space_noblock(Stream& s, uint32_t need_bytes) noexcept;
  static uint64_t expected_target(const Stream& s) noexcept;
  static void* raw_cg_handle(const Stream& s) noexcept;
  static void profiler_record_sync_eager_comm(Stream& s, uint64_t comm_bytes,
                                              uint64_t pre_ns, bool do_submit = true);
  static void note_comm_stream_bytes(Stream& comm_stream, uint64_t bytes) noexcept;
};

namespace detail {
void profiler_stage_comm_hw_interval(Device::Impl& dev_impl,
                                     uint64_t session_id,
                                     const LongSoRef& start_ref,
                                     const LongSoRef& end_ref,
                                     uint64_t tx_bytes,
                                     const LongSoRef& rtr_end_ref = {}) noexcept;
void profiler_flush_comm_hw_intervals(const Device& dev, uint32_t so_idx) noexcept;
void profiler_hw_teardown_streams(Device::Impl& dev_impl, bool faulted) noexcept;
void profiler_hw_unmap_pools(Device::Impl& dev_impl) noexcept;
}  // namespace detail

struct CommInternalAccess {
  static std::shared_ptr<Comm::Impl> shared_impl(const Comm& c);
  static void validate_comm_step_addrs(const std::shared_ptr<Comm::Impl>& impl,
                                       CommOpKind kind,
                                       uint64_t send_addr, uint64_t recv_addr,
                                       size_t count, DType dtype, ReduceOp op,
                                       uint32_t root, bool require_registered,
                                       bool skip_reg_table_check = false);
  static Event enqueue_comm_step_async(const std::shared_ptr<Comm::Impl>& impl,
                                       CommOpKind kind,
                                       uint64_t send_addr, uint64_t recv_addr,
                                       size_t count, DType dtype, ReduceOp op,
                                       uint32_t root,
                                       const detail::LongSoRef* wait_refs,
                                       size_t num_wait_refs,
                                       bool* has_cached_peer_vas,
                                       uint64_t* cached_peer_recv_vas,
                                       bool allow_dynamic_va_exchange,
                                       bool submit_now = true,
                                       void (*flush_cb)(void*) = nullptr,
                                       void* flush_ctx = nullptr,
                                       bool prevalidated = false);
  static Event enqueue_small_inbox_async(const std::shared_ptr<Comm::Impl>& impl,
                                         uint64_t send_addr, uint64_t recv_addr,
                                         size_t count, DType dtype, ReduceOp op,
                                         const detail::LongSoRef* wait_refs,
                                         size_t num_wait_refs,
                                         int32_t fixed_slot,
                                         bool submit_now = true,
                                         void (*flush_cb)(void*) = nullptr,
                                         void* flush_ctx = nullptr,
                                         bool prevalidated = false);
  static Event enqueue_small_broadcast_async(const std::shared_ptr<Comm::Impl>& impl,
                                             uint64_t buf_addr,
                                             size_t count, DType dtype, uint32_t root,
                                             const detail::LongSoRef* wait_refs,
                                             size_t num_wait_refs,
                                             int32_t fixed_slot,
                                             bool submit_now = true,
                                             void (*flush_cb)(void*) = nullptr,
                                             void* flush_ctx = nullptr,
                                             bool prevalidated = false);
  static void flush_comm_stream(const std::shared_ptr<Comm::Impl>& impl);
  static bool comm_stream_dirty_or_faulted(const std::shared_ptr<Comm::Impl>& impl) noexcept;
  static void fault_comm_stream(const std::shared_ptr<Comm::Impl>& impl) noexcept;
  static uint32_t comm_rank(const std::shared_ptr<Comm::Impl>& impl) noexcept;
  static void record_inbox_consumer_lso(const std::shared_ptr<Comm::Impl>& impl,
                                        const detail::LongSoRef& lso);
  static void validate_comm_v_step_addrs(const std::shared_ptr<Comm::Impl>& impl,
                                         CommOpKind kind,
                                         uint64_t send_addr, uint64_t recv_addr,
                                         const size_t* send_bytes,
                                         const size_t* recv_bytes,
                                         DType dtype, ReduceOp op,
                                         bool require_registered);
  static Event enqueue_comm_v_step_async(const std::shared_ptr<Comm::Impl>& impl,
                                         CommOpKind kind,
                                         uint64_t send_addr, uint64_t recv_addr,
                                         const size_t* send_bytes,
                                         const size_t* recv_bytes,
                                         DType dtype, ReduceOp op,
                                         const detail::LongSoRef* wait_refs,
                                         size_t num_wait_refs,
                                         bool* has_cached_peer_vas,
                                         uint64_t* cached_peer_recv_vas,
                                         bool allow_dynamic_va_exchange,
                                         bool submit_now = true,
                                         void (*flush_cb)(void*) = nullptr,
                                         void* flush_ctx = nullptr,
                                         bool prevalidated = false);
};

struct PackedGraph;
struct PackedEagerBatch;

struct GraphInternalAccess {
  static uint64_t graph_id(const Graph& g);
  static void validate_addr_ref(const Graph& g, const AddrRef& ref);
  static void validate_comm_slice_arg(Graph& g, const CommSliceArg& slices,
                                      uint32_t expected_world_size,
                                      size_t required_unit_bytes = 1u,
                                      bool commit = true);
  static void add_linked_comm_self_copy(Graph& g, LinkedCommSelfCopy link);
  static int32_t seal_compute_segment(Graph& g);
  static std::vector<int32_t> compute_frontier(const Graph& g);
  static bool is_comm_launch_step(const Graph& g, int32_t step_idx);
  static uint32_t next_comm_inbox_slot(Graph& g, const void* comm_identity);
  static int32_t add_comm_launch_step(Graph& g, CommStep step);
  static int32_t add_compute_wait_comm_step(Graph& g, int32_t wait_comm_step);
  static int32_t add_sequential_comm_step(Graph& g, CommStep step);
  static bool has_ops(const Graph& g);
  static PackedEagerBatch pack_for_eager_dispatch(Graph& g,
                                                  const Device& dev);
};

enum class PatchSlotKind : uint8_t {
  None = 0,
  Addr = 1,
  Srf = 2,
  EdmaBytes = 3,
  CommSlices = 4,
};

using AddrPatchTarget = detail::AddrPatchTarget;
using SrfPatchTarget = detail::SrfPatchTarget;
using EdmaBytesPatchTarget = detail::EdmaBytesPatchTarget;

struct InflightTicket {
  size_t host_lo = 0;  // [host_lo, host_hi) inside Stream's host_shared ring
  size_t host_hi = 0;
  size_t hbm_lo = 0;   // [hbm_lo, hbm_hi) inside Stream's hbm_shared ring
  size_t hbm_hi = 0;
  uint64_t target = 0;
  uint32_t ccb_pi_start = 0;  // Stream CCB PI right before this submission's commands
  uint32_t ccb_pi_end = 0;    // Stream CCB PI right after this submission's commands
  std::shared_ptr<GraphExec::Impl> graph_ref;
  std::shared_ptr<TpcCodeAlloc> kernel_ref;
  std::vector<std::shared_ptr<TpcCodeAlloc>> extra_kernel_refs;
};

// Persistent per-physical-SCAL-queue CCB & monotonic producer index state owned
// by Device::Impl. Gaudi2 SCAL binds a stream's CCB once for the lifetime of the
// scal_handle_t and never resets ARC hardware CI/PI on re-bind, so Stream
// create/destroy cycles cleanly resume from the persisted monotonic PI.
struct PhysicalQueueState {
  scal_stream_handle_t stream = nullptr;
  scal_comp_group_handle_t cg = nullptr;
  scal_stream_info_t stream_info{};
  scal_completion_group_infoV3_t cg_info{};
  Buffer ccb_buf;
  uint8_t* ccb_host = nullptr;
  uint32_t ccb_size = 128u * 1024u;
  uint32_t pi = 0;
  uint32_t submitted_pi = 0;
  uint32_t cmd_align = 256;
  uint32_t sub_align = 2;
  uint64_t expected_target = 0;
  uint64_t submitted_expected_target = 0;
  uint64_t completed_target = 0;
  uint64_t dccm_msg_q_addr = 0;
  uint8_t nop_opcode = SCHED_COMPUTE_ARC_CMD_NOP;
  uint32_t hw_wait_fence_id = 32;
  detail::MonRef hw_long_mon{};
  bool hw_long_mon_init = false;
  uint32_t hw_long_mon_last_cfg = 0;
  uint32_t hw_long_mon_last_fence = UINT32_MAX;
  detail::MonRef hw_gp_mon_d0{};
  uint32_t hw_gp_mon_last_sm = UINT32_MAX;
  uint32_t hw_gp_mon_last_idx = UINT32_MAX;
  uint32_t hw_gp_mon_last_cfg = 0;
  uint32_t hw_gp_mon_last_fence = UINT32_MAX;
  detail::SobRef comm_long_so{};
  volatile uint32_t* sm3_objs = nullptr;
  bool initialized = false;
  bool primed = false;
};

// Private implementation of Device.
struct Device::Impl {
  uint64_t device_uid = 0;  // Monotonic per-Device::open() identity (ABA-free)
  std::shared_ptr<detail::DeviceLifetimeState> lifetime;
  int fd = -1;
  scal_handle_t scal = nullptr;
  scal_pool_handle_t pool_hbm = nullptr;
  scal_pool_handle_t pool_hbm_shared = nullptr;
  scal_pool_handle_t pool_host_shared = nullptr;
  DeviceProps props{};
  std::shared_ptr<detail::SramCodePool> sram_code_pool;
  std::shared_ptr<detail::TpcCodeDedupTable<TpcCodeAlloc>> code_dedup;

  // Exclusive physical SCAL queue ownership + fault quarantine table:
  //   0: compute0, 1: compute1, 2: pdma_tx0, 3: pdma_tx1 (internal),
  //   4: pdma_rx0, 5: pdma_rx1 (internal),
  //   6..13: scaleout_send4..11 (up to 8 concurrent Comm streams per Device),
  //   14: pdma_tx2 (internal profiler Comm hardware timestamp observer).
  mutable detail::QueueSlotTable<detail::kNumPhysicalQueueSlots> queue_slots;
  mutable std::array<PhysicalQueueState, detail::kNumPhysicalQueueSlots> physical_queues;
  // Device-owned profiler hardware state (lifetime == Device, never bound to a single
  // StreamProfiler session). Lock order: obs_mu -> pool_mu -> pending_mu (never held
  // across hardware waits or IRQ drains).
  struct ProfilerHw {
    struct TsChunk {
      uint64_t handle = 0;
      uint64_t* buf = nullptr;  // accessed strictly via std::atomic_ref<uint64_t>
      size_t mmap_bytes = 0;
      uint32_t capacity = 0;
    };
    struct SlotRef {
      uint32_t chunk_idx = UINT32_MAX;
      uint32_t offset = 0;
      bool valid() const noexcept { return chunk_idx != UINT32_MAX; }
    };
    struct StagedCommHw {
      uint64_t session_id = 0;
      uint64_t sm_base = 0;
      uint32_t sm_idx = 0;
      uint32_t so_idx = 0;
      uint64_t start_target = 0;
      uint64_t rtr_end_target = 0;
      uint64_t end_target = 0;
      uint64_t tx_bytes = 0;
    };
    struct CommHwRec {
      uint64_t session_id = 0;
      SlotRef start{};
      SlotRef rtr{};
      SlotRef end{};
      uint64_t tx_bytes = 0;
      bool has_rtr = false;
      bool all_registered = false;
    };

    // Single source of truth for whether any session is currently enabled (0 = disabled).
    std::atomic<uint64_t> active_session_id{0};
    std::atomic<uint64_t> next_session_seq{1};
    // Lock-free fast-path indicator for staged Comm intervals pending flush on doorbell.
    std::atomic<bool> has_staged_comm{false};

    // Protected by pool_mu (leaf relative to obs_mu; may acquire pending_mu).
    std::mutex pool_mu;
    const StreamProfiler* active_owner = nullptr;
    std::vector<TsChunk> chunks;
    uint32_t active_chunk = 0;
    uint32_t ts_next = 0;
    uint32_t ts_budget = 0;
    uint32_t sessions_holding_ts = 0;
    uint64_t unmapped_retry_handle = 0;
    uint32_t unmapped_retry_cap = 0;
    // Lazy 4 MiB HBM predicate-snapshot pool (Pitfall #30: Compute EDMA cannot write Host PMMU).
    Buffer pred_snap_buf;
    uint32_t pred_snap_next = 0;
    uint32_t sessions_holding_pred_snap = 0;
    bool pred_snap_oom = false;

    // Single source of truth for registered kernel IRQ slots not yet confirmed != TS_NOT_EXP_VAL.
    // Never cleared by session reset() or ~StreamProfiler(); compacted in-place on resolution.
    struct PendingIrqSlot {
      SlotRef slot{};
      uint64_t seq = 0;
      uint64_t session_id = 0;
      bool is_obs = false;
    };
    std::mutex pending_mu;
    std::vector<PendingIrqSlot> pending_irq_slots;
    uint64_t next_pending_seq = 1;
    bool any_permanently_stuck = false;

    // Protected by obs_mu (never held across sync/observe_wait_target/drain).
    std::mutex obs_mu;
    std::unique_ptr<Stream> comm_obs_stream;
    std::vector<StagedCommHw> staged_comm_hw;
    std::vector<CommHwRec> comm_hw_recs;
    std::vector<std::pair<uint64_t, uint64_t>> comm_overflow_by_session;
    // Reusable scratch buffers for profiler_flush_comm_hw_intervals (0 per-flush heap allocs).
    std::vector<StagedCommHw> flush_batch_scratch;
    std::vector<StagedCommHw> flush_remain_scratch;
    std::vector<detail::LongSoRef> flush_obs_refs_scratch;
    std::vector<uint64_t> flush_obs_targets_scratch;
    std::vector<size_t> flush_ref_offsets_scratch;
  };
  mutable ProfilerHw profiler_hw;

  // Lazy private Sync Manager SOB/Monitor allocator (zero overhead for single-stream Compute).
  mutable std::mutex sync_pool_mu;
  mutable std::unique_ptr<detail::SyncPool> sync_pool_ptr;

  // Lazy shared RDMA transport (dlopen'd libibverbshl/libhbl) so overlapping Comm
  // instances on the same Device share ONE ibv_context/ibv_pd/per-port CQ+USR_FIFO.
  mutable std::mutex hbl_mu;
  mutable std::unique_ptr<detail::HblTransport> hbl_transport_ptr;

  // Lazy internal DMA streams (pdma_tx1 / pdma_rx1) for Device::copy_* & kernel/graph uploads.
  // Leaves pdma_tx0 / pdma_rx0 exclusively available for user async DMA streams.
  // Single persistent 2 x 8 MiB THP-backed NUMA-local staging buffer enables double-buffered
  // CPU memcpy || PCIe PDMA pipelining for arbitrarily large transfers with zero per-call
  // mmap / hlthunk_host_memory_map / unmap syscalls.
  static constexpr size_t kPersistentDmaStageChunkBytes = 8u * 1024u * 1024u;
  static constexpr size_t kPersistentDmaStageBytes = 2u * kPersistentDmaStageChunkBytes;
  mutable std::mutex dma_mu;
  mutable std::unique_ptr<Stream> sys_tx;
  mutable std::unique_ptr<Stream> sys_rx;
  mutable HostBuffer dma_stage;

  // Explicit Device-managed Compute dispatch & Static-CQ physical resource (single source
  // of truth). Gaudi2 Engine ARCs share a single UPDATE_RECIPE_BASE_V2 base[0] bank per
  // group, a shared scheduler SO-set pool across compute0/compute1, and a single verified
  // Static-CQ context (`kCmptStreamIndex = 3`, `kQmanFenceId = 3`). Both Dynamic-WD and
  // Static-CQ epochs across `compute0` and `compute1` serialize on-device via `arbiter`'s
  // Long SO frontier (zero host wait; zero extra CCB commands/doorbells when single-stream).
  struct StaticPipeSync {
    static constexpr uint32_t kNumPipeSobs = 128u;
    bool valid = false;
    detail::SobRef pipe_sobs{};  // 128 contiguous ComputeDcore0 GP SOBs (1 per producer)
    std::array<detail::MonRef, 24u> tpc_mons{};
    std::array<detail::MonRef, 2u> mme_mons{};
  };
  struct StaticCqResource {
    static constexpr uint32_t kCmptStreamIndex = 3u;
    static constexpr uint32_t kQmanFenceId = 3u;
    mutable std::mutex mu;  // Guards lazy init & arbiter during CCB encode (never across HW wait)
    mutable Buffer zero_pred_line_buf;
    mutable detail::SobRef done_sob{};
    mutable StaticPipeSync pipe_sync{};
    mutable detail::StaticCqArbiter<detail::LongSoRef> arbiter{};
    mutable std::atomic<uint32_t> active_compute_streams{0u};
  };
  StaticCqResource static_cq;

  uint64_t acquire_stream_slot(int slot, const char* name) const;
  std::pair<int, uint64_t> acquire_first_free_comm_slot() const;
  bool release_stream_slot(int slot, uint64_t token) const noexcept;
  void fault_stream_slot(int slot) const noexcept;
  void mark_faulted() const noexcept {
    if (lifetime) lifetime->mark_faulted();
  }
  bool is_faulted() const noexcept {
    return lifetime && lifetime->is_faulted();
  }
  bool is_close_unconfirmed() const noexcept {
    return lifetime && lifetime->is_close_unconfirmed();
  }
  void retire_buffer_unchecked(Buffer& buf) const noexcept;
  void retire_host_buffer_unchecked(HostBuffer& buf) const noexcept;
  void retire_host_mapping_unchecked(HostMapping& mapping) const noexcept;

  // Unified synchronous system-DMA staging helper routed through detail::run_dma_commit
  // (zero heap allocation on both normal and fault paths; single drain with no 2x timeout).
  // Caller holds `dma_mu`. Returns the exact DmaCommitOutcome (throws original error on
  // NotSubmitted / PartialDrained / Indeterminate; on Indeterminate, marks Device Faulted,
  // faults/resets `sys_tx`/`sys_rx`, retires `stage`, and invokes `on_fault_noexcept()`).
  template <typename Fn, typename OnFaultFn>
  void run_sys_dma_staged_locked(const Device& dev, bool is_tx, HostBuffer& stage,
                                 Fn&& submit_fn,
                                 OnFaultFn&& on_fault_noexcept) const {
    if (is_faulted()) {
      throw std::runtime_error(
          "Device::copy: Device is permanently faulted (fail-stop); retire buffers and close");
    }
    Stream& ch = is_tx ? get_sys_tx(dev) : get_sys_rx(dev);
    std::exception_ptr err;
    const auto outcome = detail::run_dma_commit(
        /*wait_after_submit=*/true,
        [&]() noexcept { return StreamInternalAccess::submit_epoch(ch); },
        [&]() noexcept { return StreamInternalAccess::is_faulted(ch) || is_faulted(); },
        [&]() { submit_fn(ch); },
        [&]() { ch.sync(); },
        []() noexcept {},
        [&]() noexcept {
          mark_faulted();
          StreamInternalAccess::fault_and_quarantine(ch);
          if (is_tx) {
            sys_tx.reset();
          } else {
            sys_rx.reset();
          }
          if (stage) {
            retire_host_buffer_unchecked(stage);
          }
          on_fault_noexcept();
        },
        []() noexcept {},
        &err);
    if (outcome != detail::DmaCommitOutcome::Accepted) {
      if (err) std::rethrow_exception(err);
      throw std::runtime_error("Device system DMA failed");
    }
  }

  template <typename Fn>
  void run_sys_dma_staged_locked(const Device& dev, bool is_tx, HostBuffer& stage,
                                 Fn&& submit_fn) const {
    run_sys_dma_staged_locked(dev, is_tx, stage,
                              std::forward<Fn>(submit_fn), []() noexcept {});
  }

  // Copies `src_host` into `dst` (or fills `dst` via memset_u32) via Device::copy_h2d /
  // memset_u32 and retires `dst` zero-alloc if the call triggered a fail-stop fault.
  void copy_h2d_with_dst_quarantine(const Device& dev, Buffer& dst,
                                    const void* src_host, size_t bytes) const;
  void memset_u32_with_dst_quarantine(const Device& dev, Buffer& dst,
                                      uint32_t value, size_t bytes) const;

  detail::SyncPool& sync_pool() const;
  detail::HblTransport& hbl_transport() const;
  uint64_t zero_pred_line_addr(const Device& dev) const;
  detail::SobRef static_seg_done_sob() const;
  const StaticPipeSync& static_pipe_sync() const;
  const StaticPipeSync& static_pipe_sync_locked() const;
  void static_cq_note_completed(int owner_slot, uint64_t completed_target) const noexcept;
  void static_cq_mark_faulted_if_owner(int owner_slot) const noexcept;
  bool is_open() const noexcept;
  void close();
  bool destroy_noexcept() noexcept;
  bool teardown_locked() noexcept;

  Buffer alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                         size_t alignment, bool track_external = false) const;
  Buffer alloc_from_pool_within_4g(scal_pool_handle_t pool, size_t bytes,
                                   size_t alignment, bool track_external = false) const;
  Buffer alloc_hbm_within_4g(size_t bytes, size_t alignment = 256,
                             bool track_external = false) const;
  std::shared_ptr<TpcCodeAlloc> load_or_get_tpc_code(
      const Device& dev, std::vector<uint8_t> padded) const;
  Buffer alloc_hbm_shared(size_t bytes, size_t alignment = 256,
                          bool track_external = false) const;
  Buffer alloc_host_shared(size_t bytes, size_t alignment = 256,
                           bool track_external = false) const;
  HostBuffer alloc_host_pinned_internal(size_t bytes, bool track_external = false) const;
  Stream& get_sys_tx(const Device& dev) const;
  Stream& get_sys_rx(const Device& dev) const;
  HostBuffer& get_dma_stage(const Device& dev) const;
};

// Packed binary blobs + ECB dispatch metadata produced by Graph::compile() and Eager ops.
// Static descriptors are separated symmetrically per Engine ARC group
// (0 = MME, 1 = TPC, 2 = EDMA), because each group maintains an independent static
// CQ CQ_PTR_HI register:
//   - Any engine group with ZERO patched ops keeps its immutable descriptors in HBM.
//   - MME/TPC groups with patched ops place patched blobs on the zero-PDMA host_shared
//     Stream ring (and their own immutable blobs in write-once host_shared).
//   - EDMA (blocked from Host PCIe by hardware) places patched blobs on hbm_shared ring.
struct EngineStaticBlobs {
  std::vector<uint8_t> immutable;
  std::vector<uint8_t> patched;
};

struct PackedGraph {
  std::array<EngineStaticBlobs, detail::kNumEngineBlobDomains> blobs;
  std::vector<uint8_t> dynamic_wds;
  std::vector<uint8_t> ecb;

  bool has_mme = false;
  uint32_t mme_dyn_ecb_off_256 = 0;
  uint16_t mme_stat_ecb_offset_chunks = 0;
  uint16_t mme_stat_ecb_eng_offset_chunks = 0;
  bool mme_single_static_chunk = true;
  bool mme_single_dynamic_chunk = true;
  size_t num_mme_ops = 0;

  bool has_tpc = false;
  uint32_t tpc_dyn_ecb_off_256 = 0;
  uint16_t tpc_stat_ecb_offset_chunks = 0;
  bool tpc_single_static_chunk = true;
  bool tpc_single_dynamic_chunk = true;
  size_t num_tpc_ops = 0;

  bool has_edma = false;
  uint32_t edma_dyn_ecb_off_256 = 0;
  uint16_t edma_stat_ecb_offset_chunks = 0;
  bool edma_single_static_chunk = true;
  bool edma_single_dynamic_chunk = true;
  size_t num_edma_ops = 0;

  size_t num_virtual_sob_waits = 0;
  detail::HwWorkMetrics work{};
  detail::PatchedWorkPlan patched_work{};
  std::vector<AddrPatchTarget> addr_patches;
  std::vector<SrfPatchTarget> srf_patches;
  std::vector<EdmaBytesPatchTarget> edma_bytes_patches;
};

struct PackedEagerSeg {
  bool is_static_pred = false;
  PackedGraph compute;
  StaticPredSegment static_pred;
};

struct PackedEagerBatch {
  std::vector<PackedEagerSeg> segments;
  std::vector<std::shared_ptr<TpcCodeAlloc>> kernel_refs;
};

struct DispatchMeta {
  // Indexed by detail::PatchBlobKind: 0 = MME, 1 = TPC, 2 = EDMA
  std::array<uint64_t, detail::kNumEngineBlobDomains> imm_dev_addr{};
  std::array<size_t, detail::kNumEngineBlobDomains> imm_bytes{};
  std::array<uint64_t, detail::kNumEngineBlobDomains> pat_dev_addr{};
  std::array<size_t, detail::kNumEngineBlobDomains> pat_bytes{};
  uint64_t dynamic_wd_dev_addr = 0;  // Shared base[2]: hbm_shared or eager ring
  size_t dynamic_wd_bytes = 0;
  uint32_t barrier_target_all = 0;

  bool has_mme = false;
  uint32_t mme_dyn_ecb_core_addr_256 = 0;
  uint16_t mme_stat_ecb_offset_chunks = 0;
  uint16_t mme_stat_ecb_eng_offset_chunks = 0;
  bool mme_single_static_chunk = true;
  bool mme_single_dynamic_chunk = true;

  bool has_tpc = false;
  uint32_t tpc_dyn_ecb_core_addr_256 = 0;
  uint16_t tpc_stat_ecb_offset_chunks = 0;
  bool tpc_single_static_chunk = true;
  bool tpc_single_dynamic_chunk = true;

  bool has_edma = false;
  uint32_t edma_dyn_ecb_core_addr_256 = 0;
  uint16_t edma_stat_ecb_offset_chunks = 0;
  bool edma_single_static_chunk = true;
  bool edma_single_dynamic_chunk = true;
};

struct GraphExec::Impl {
  uint64_t graph_id = 0;
  uint64_t device_uid = 0;  // Device instance on which this GraphExec was compiled

  Buffer hbm_immutable_buf;         // Consolidated HBM base[0] for all unpatched engine groups
  Buffer host_immutable_buf;        // Consolidated host_shared base[0] for patched MME/TPC groups
  Buffer edma_hbm_shared_imm_buf;   // hbm_shared base[0] when EDMA has both immutable & patched ops
  Buffer dynamic_wd_buf;            // hbm_shared (base[2])
  Buffer ecb_buf;                   // hbm_shared
  std::vector<std::shared_ptr<TpcCodeAlloc>> kernel_refs;  // keeps TPC .text alive until HW done

  // Host templates of ONLY patched ops per engine group (0 = MME, 1 = TPC, 2 = EDMA):
  //   - [Mme], [Tpc] -> single zero-PDMA host_shared Stream ring reservation per launch
  //   - [Edma]       -> hbm_shared Stream ring (only when non-empty)
  std::array<std::vector<uint8_t>, detail::kNumEngineBlobDomains> patched_blobs_cpu;
  // Host copy of `dynamic_wds` ONLY when this segment contains an EdmaBytes PatchSlot
  // (snapshotted into hbm_shared Stream ring alongside EDMA patched blobs at launch).
  std::vector<uint8_t> dynamic_wds_cpu;

  DispatchMeta dispatch{};
  size_t num_mme_ops = 0;
  size_t num_tpc_ops = 0;
  size_t num_edma_ops = 0;
  size_t num_virtual_sob_waits = 0;
  size_t immutable_blob_bytes = 0;
  size_t promoted_ephemeral_count = 0;
  size_t promoted_hbm_bytes_saved = 0;
  size_t promoted_peak_sram_bytes = 0;
  uint64_t promoted_sram_base = 0;
  uint64_t promoted_sram_end = 0;
  size_t fused_tpc_clusters = 0;
  size_t fused_tpc_ops_eliminated = 0;
  detail::HwWorkMetrics work{};
  detail::PatchedWorkPlan patched_work{};

  std::vector<AddrPatchTarget> addr_patches;
  std::vector<SrfPatchTarget> srf_patches;
  std::vector<EdmaBytesPatchTarget> edma_bytes_patches;
  std::vector<uint32_t> edma_slot_max_bytes;      // indexed by patch_id (1-based)
  std::vector<CommSliceSlotData> comm_slice_slots;  // indexed by patch_id (1-based)
  std::vector<LinkedCommSelfCopy> linked_comm_self_copies;
  std::vector<detail::SlotOffsetBounds> addr_slot_bounds;  // indexed by patch_id (1-based)
  std::vector<detail::SlotAlignmentConstraint> addr_slot_aligns;  // indexed by patch_id (1-based)
  std::vector<PatchSlotKind> slot_kinds;   // indexed by patch_id (1-based)
  std::vector<uint8_t> patch_required;     // 1 iff referenced by any op or require_disjoint()
  std::vector<uint8_t> patch_bound;        // 1 iff non-zero address bound
  std::vector<uint64_t> patch_bases;       // current base address per addr PatchSlot
  std::vector<uint32_t> patch_srf_vals;    // current value per SRF PatchSlot (1-based)
  std::vector<uint32_t> patch_srf_max_vals; // max allowed valid_outer_dim per SRF slot (0 = unbounded)
  // Unified graph-wide non-aliasing contract (all Compute segments + Fork-Join
  // concurrent pairs + explicit Graph::require_disjoint()), validated once atomically
  // before Step 0 whenever bound PatchSlot addresses change.
  std::vector<detail::UnorderedAliasPair> alias_pairs;
  mutable bool addr_dirty = true;

  // Composite multi-step schedule (empty for pure-compute graphs -> zero-overhead single-submit path).
  struct CompositeLaunchScratch {
    struct ResolvedComm {
      std::shared_ptr<Comm::Impl> comm_sp;
      uint64_t send_addr = 0;
      uint64_t recv_addr = 0;
    };
    std::vector<ResolvedComm> resolved_comms;
    std::vector<detail::LongSoRef> step_long_so;
    std::vector<Event> step_comm_ev;
    // Intrusive per-step singly-linked list of CommLaunch indices whose inbox is consumed by step j
    // (each CommLaunch attaches to at most one Compute step -> 0 heap allocs per launch).
    std::vector<int32_t> inbox_consumer_head;
    std::vector<int32_t> inbox_consumer_next;
    std::vector<int32_t> step_submit_idx;
  };
  std::vector<GraphStep> steps;
  mutable CompositeLaunchScratch launch_scratch;  // Pre-sized in Graph::compile() -> 0 heap allocs per launch!
  size_t total_patched_blob_bytes = 0;  // Aggregated across steps when !steps.empty()
  bool composite_has_patches = false;
};

// Shared packers used by both Graph::compile() and Stream eager dispatch (single source of truth).
PackedGraph pack_single_gemm(const GemmParams& params,
                             uint64_t sram_base = 0, uint64_t sram_size = 0);
PackedGraph pack_single_tpc(const TpcKernel& kernel,
                            const std::vector<TensorDesc>& tensors,
                            const TpcLaunchParams& params,
                            uint64_t sram_base = 0, uint64_t sram_size = 0);
StaticPredSegment pack_single_static_gemm(const Device& dev, const GemmParams& params);
StaticPredSegment pack_single_static_tpc(const Device& dev,
                                         const TpcKernel& kernel,
                                         const std::vector<TensorDesc>& tensors,
                                         const TpcLaunchParams& params);
PackedGraph pack_single_edma_copy(AddrRef dst, AddrRef src, size_t bytes,
                                  uint64_t sram_base = 0, uint64_t sram_size = 0);
PackedGraph pack_single_edma_copy_2d(const EdmaCopy2DParams& params,
                                     uint64_t sram_base = 0, uint64_t sram_size = 0);

}  // namespace gaudirt
