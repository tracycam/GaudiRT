// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/tpc_elf.hpp"
#include "gaudirt/types.hpp"

namespace gaudirt {

class Event;
class Stream;
class Comm;
struct StreamInternalAccess;
struct EventCompletionState;

// Unified CUDA-like Gaudi2 hardware stream:
//   - StreamKind::Compute (index 0 or 1): direct zero-PDMA Eager execution AND
//     Stream Capture (begin_capture / end_capture) using the same gemm()/tpc()/edma_copy*() calls.
//   - StreamKind::DmaH2D / DmaD2H (index 0 only; index 1 is reserved for Device's
//     internal synchronous DMA channels): direct async PDMA transfers.
// Each physical SCAL queue is exclusively owned by at most one live Stream per Device.
// Destroying (or move-assigning over) a live Stream drains all in-flight operations
// before releasing command buffers, retained GraphExec/TpcKernel handles, and the queue.
class Stream {
 public:
  Stream(const Device& dev, StreamKind kind = StreamKind::Compute,
         uint32_t index = 0);
  ~Stream();

  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&&) noexcept;
  Stream& operator=(Stream&&) noexcept;

  StreamKind kind() const;

  // --- Compute operations (StreamKind::Compute): work identically in Eager & Capture ---
  void gemm(const GemmParams& params);
  void tpc(const TpcKernel& kernel,
           const std::vector<TensorDesc>& tensors,
           const TpcLaunchParams& params);
  void edma_copy(AddrRef dst, AddrRef src, size_t bytes);
  void edma_copy(AddrRef dst, AddrRef src, EdmaBytesArg bytes);
  void edma_copy_2d(const EdmaCopy2DParams& params);
  // Allocate an aligned slice in `sram` and asynchronously prefetch `bytes` from HBM
  // (`hbm_src`) via all 5 Compute EDMA engines (overlaps concurrently with Comm::*_async
  // RDMA on Comm::stream()). Works identically in Eager, Eager Batch, and Capture.
  // Fails fast on null/already-SRAM source, cross-device SramArena, or SRAM OOM.
  SramSlice prefetch_to_sram(SramArena& sram,
                             AddrRef hbm_src,
                             size_t bytes,
                             size_t alignment = 256);
  void barrier();
  // Declare an unconditional logical non-aliasing contract between [a, a + a_bytes)
  // and [b, b + b_bytes). In Capture mode, distinct-domain pairs are validated at
  // GraphExec::launch(); in Eager mode, concrete fixed-address overlap throws immediately.
  void require_disjoint(AddrRef a, size_t a_bytes, AddrRef b, size_t b_bytes);
  // Declare or request a power-of-two byte alignment contract `(addr % align) == 0`.
  // In Capture mode, PatchSlot constraints are merged per slot and validated atomically
  // in GraphExec::set_addr() (zero replay overhead). `try_require_aligned` is atomic
  // across all supplied addresses: returns false with zero Graph mutation on any conflict.
  void require_aligned(AddrRef addr, size_t align);
  bool try_require_aligned(AddrRef addr, size_t align);
  bool try_require_aligned(std::initializer_list<AddrRef> addrs, size_t align);
  void launch(const GraphExec& exec);

  // --- Scoped Eager Micro-Batching (StreamKind::Compute) ---
  // Coalesces multiple Eager compute ops (gemm / tpc / edma_copy*) into a single
  // HazardEngine-scheduled hardware dispatch (1 SCAL submit, Virtual SOB fine-grained
  // MME/TPC overlap, 0 internal full-chip barriers). Nestable; transparent no-op when
  // already inside begin_capture() .. end_capture().
  void begin_eager_batch();
  void end_eager_batch();
  void abort_eager_batch() noexcept;
  bool is_eager_batching() const;

  template <typename Fn>
  void run_batched(Fn&& fn) {
    begin_eager_batch();
    try {
      std::forward<Fn>(fn)();
    } catch (...) {
      abort_eager_batch();
      throw;
    }
    end_eager_batch();
  }

  // --- Stream Capture (StreamKind::Compute) ---
  void begin_capture();
  AddrRef param_addr(uint64_t initial_addr = 0);
  SrfArg param_srf(uint32_t initial_val = 0);
  SrfArg param_srf_f32(float initial_val = 0.0f);
  EdmaBytesArg param_edma_bytes(size_t max_bytes);
  CommSliceArg param_comm_slices(uint32_t world_size,
                                 const size_t* max_send_bytes,
                                 const size_t* max_recv_bytes = nullptr);
  GraphExec end_capture();
  // Discard an active capture without compiling and restore Eager mode.
  // Idempotent no-op when not capturing (noexcept, safe in RAII unwind).
  void abort_capture() noexcept;
  bool is_capturing() const;
  // Reserve room in the active capture Compute segment for an atomic multi-op unit
  // (no-op when not capturing). Throws fail-fast before mutation if the single unit
  // exceeds per-segment Virtual SOB limits; otherwise seals the prior segment if needed.
  void reserve_capture_segment(size_t need_mme, size_t need_tpc, size_t need_edma);
  // Total hardware op/activation counts recorded in the active capture across all segments
  // (0 when not capturing).
  size_t captured_mme_ops() const;
  size_t captured_tpc_ops() const;
  size_t captured_edma_ops() const;
  // Lock-free monotonic logical op index of the active capture (0 when not capturing).
  uint64_t capture_op_index() const noexcept;
  // Declare an HBM allocation [hbm_addr, hbm_addr + bytes) as graph-internal ephemeral during
  // capture op window [op_begin, op_end) for Graph::compile() 48 MiB SRAM promotion.
  void mark_capture_ephemeral(uint64_t hbm_addr, size_t bytes,
                              size_t op_begin = 0,
                              size_t op_end = std::numeric_limits<size_t>::max());

  // --- Direct Async DMA operations (StreamKind::DmaH2D / DmaD2H) ---
  struct PdmaCopyDesc {
    uint64_t src_addr = 0;
    uint64_t dst_addr = 0;
    uint32_t bytes = 0;
  };
  void copy_h2d(uint64_t dst_dev, uint64_t src_host_dev_va, size_t bytes);
  void copy_d2h(uint64_t dst_host_dev_va, uint64_t src_dev, size_t bytes);
  // Batches arbitrary transfers into hardware PDMA_BATCH_TRANSFER chunks (<= 7 per
  // command), chunking transparently across completion-group barriers when a batch
  // exceeds one CCB's usable capacity.
  void copy_h2d_batch(const PdmaCopyDesc* descs, size_t count);
  void copy_d2h_batch(const PdmaCopyDesc* descs, size_t count);
  void copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes);
  void memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes);

  // --- Synchronization ---
  Event record();
  // Cross-stream ordering contract:
  //   - Same-stream, invalid, already-completed, or cleanly-destroyed producer events
  //     are no-ops.
  //   - Waiting on an Event from a different live Stream on the SAME Device
  //     (Compute <-> Compute, Compute <-> DmaH2D/DmaD2H, Compute/DMA <-> Comm::stream())
  //     inserts a non-blocking device-side hardware Sync Manager dependency (zero host
  //     blocking).
  //   - Waiting on an Event from a different Device falls back to host ev.sync().
  //   - Inside begin_capture() .. end_capture(), Fork-Join capture between the capturing
  //     Compute stream and one or more Comm::stream()s is supported via the same
  //     record()/wait() calls: fork with `comm.stream().wait(compute.record())`, run
  //     independent compute alongside collectives on `comm.stream()`, and join back with
  //     `compute.wait(comm.stream().record())` before `end_capture()`.
  void wait(const Event& ev);
  void sync(uint64_t timeout_us = 10'000'000ULL);

  struct Impl;
  Impl& impl() const { return *impl_; }

 private:
  friend class Event;
  friend class Comm;
  friend struct StreamInternalAccess;
  explicit Stream(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> impl_;
};

// Lightweight completion event recorded on a Stream.
// Remains valid across Stream moves; if the originating Stream was cleanly
// destroyed (draining all in-flight device work first), sync() returns
// immediately as completed. If the Stream failed to drain on destruction,
// sync() throws instead of falsely reporting completion.
class Event {
 public:
  Event() = default;
  bool valid() const { return valid_; }
  // Non-blocking completion check against the originating Stream's completion group.
  // Returns true if the event is invalid, target==0, already completed, or the Stream
  // was cleanly destroyed after draining; throws if the Stream failed to drain.
  bool is_complete() const;
  void sync(uint64_t timeout_us = 10'000'000ULL) const;

 private:
  friend class Stream;
  friend struct StreamInternalAccess;
  Event(std::weak_ptr<Stream::Impl> impl,
        std::shared_ptr<EventCompletionState> completion,
        uint64_t target,
        uint64_t device_uid,
        uint64_t long_so_sm_base,
        uint32_t long_so_sm_idx,
        uint32_t long_so_idx,
        std::shared_ptr<std::vector<Event>> extra_deps,
        uint64_t prof_comm_token,
        uint64_t prof_comm_bytes)
      : impl_(std::move(impl)),
        completion_(std::move(completion)),
        target_(target),
        device_uid_(device_uid),
        long_so_sm_base_(long_so_sm_base),
        long_so_sm_idx_(long_so_sm_idx),
        long_so_idx_(long_so_idx),
        valid_(true),
        extra_deps_(std::move(extra_deps)),
        prof_comm_token_(prof_comm_token),
        prof_comm_bytes_(prof_comm_bytes) {}
  Event(uint64_t device_uid,
        uint64_t capture_graph_id,
        uint8_t capture_origin_kind,
        std::weak_ptr<Stream::Impl> impl,
        std::shared_ptr<std::vector<int32_t>> capture_frontier = {})
      : impl_(std::move(impl)),
        device_uid_(device_uid),
        valid_(true),
        capture_graph_id_(capture_graph_id),
        capture_origin_kind_(capture_origin_kind),
        capture_frontier_(std::move(capture_frontier)) {}
  std::weak_ptr<Stream::Impl> impl_;
  std::shared_ptr<EventCompletionState> completion_;
  uint64_t target_ = 0;
  uint64_t device_uid_ = 0;
  uint64_t long_so_sm_base_ = 0;
  uint32_t long_so_sm_idx_ = 0;
  uint32_t long_so_idx_ = 0;
  bool valid_ = false;
  std::shared_ptr<std::vector<Event>> extra_deps_;
  // Non-zero only for Fork-Join capture tokens (zero overhead on Eager events).
  uint64_t capture_graph_id_ = 0;
  uint8_t capture_origin_kind_ = 0;  // 0 = Eager, 1 = Compute, 2 = Comm
  std::shared_ptr<std::vector<int32_t>> capture_frontier_;
  uint64_t prof_comm_token_ = 0;
  uint64_t prof_comm_bytes_ = 0;
};

}  // namespace gaudirt
