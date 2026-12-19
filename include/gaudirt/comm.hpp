// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "gaudirt/device.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/types.hpp"

namespace gaudirt {

enum class ReduceOp : uint8_t {
  Sum = 0,
};

enum class ReduceMode : uint8_t {
  HardwareNic = 0,       // In-NIC BF16 atomic ADD (default for BF16 > 64 KiB)
  DeterministicFp32 = 1, // Pure RDMA-Write (red_op=0) + 24-TPC canonical ascending-rank FP32 sum
};

enum class P2pOpKind : uint8_t {
  Send = 0,
  Recv = 1,
};

struct P2pOp {
  P2pOpKind kind = P2pOpKind::Send;
  uint32_t peer = 0;   // peer rank in [0, world_size) (peer == rank permitted for self-copy)
  uint64_t addr = 0;   // device HBM VA (0 allowed only when bytes == 0)
  size_t bytes = 0;    // exact transfer byte count
  int32_t tag = 0;     // message tag matched per (peer, tag) in FIFO order
};

// Asynchronous handle returned by Comm::p2p_batch_submit().
// Guarantees independent forward progress after submission (including out-of-order tags across
// separate non-coalesced send/recv calls) without deferring matching or WQE launch to wait().
class P2pWork {
 public:
  struct Impl;
  P2pWork() = default;
  explicit P2pWork(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

  bool valid() const noexcept { return impl_ != nullptr; }
  // Non-blocking query: true iff rendezvous completed and hardware RDMA finished (or errored).
  bool is_completed() const;
  // Non-blocking query: true iff no message in this work has failed (false once any op errors).
  bool is_success() const;
  // Wait for tag rendezvous (rethrowing any mismatch/timeout error), then issue a hardware
  // Comm -> Compute Stream wait (zero host sync on RDMA completion).
  void wait_on(Stream& compute_stream) const;
  // Host-blocking wait for both rendezvous and hardware completion (rethrowing any error).
  void sync() const;

 private:
  std::shared_ptr<Impl> impl_;
};

struct CommConfig {
  uint32_t rank = 0;
  uint32_t world_size = 0;
  // Collective out-of-band allgather used during Comm::create() and
  // Comm::register_buffer() to exchange control-plane metadata across ranks.
  // Contract: given `send_buf` of `elem_bytes` on each rank, writes `world_size * elem_bytes`
  // bytes into `recv_buf` ordered by rank [0 .. world_size - 1].
  std::function<void(const void* send_buf, void* recv_buf, size_t elem_bytes)> oob_allgather;
  // Explicit per-slot HBM budget (bytes) for the pre-registered double-buffered channel
  // (2 * channel_slot_bytes total HBM per Comm). Must match across all ranks (verified in
  // Comm::create()).
  //   - > 0 (default 16 MiB, must be 256B-aligned and >= world_size * 256): ALL synchronous
  //     Eager Compute collectives > 256 KiB unconditionally execute via the pipelined channel
  //     regardless of local register_buffer() state, guaranteeing zero cross-rank protocol
  //     divergence and zero per-call host VA-exchange barriers.
  //   - == 0: allocates 0 channel HBM; synchronous Eager Compute collectives use zero-copy
  //     direct RDMA (pre-registered buffers or same-node SHM VA exchange).
  size_t channel_slot_bytes = 16u * 1024u * 1024u;
};

struct CommStats {
  uint64_t num_all_reduces = 0;     // Number of AllReduce operations executed
  uint64_t num_collectives = 0;     // Total collective ops (AR + RS + AG + A2A)
  uint64_t total_scal_submits = 0;  // Actual scheduler stream submissions emitted by Comm
  uint64_t total_wqe_fill_ns = 0;   // Cumulative host CPU time filling NIC descriptors
};

// Direct bare-metal multi-card Gaudi2 collective communicator integrated with
// Stream, Event, and GraphExec (zero Synapse, zero HCL, zero compile-time RDMA deps).
//
// Stage 3 Round 2 scope:
//   - Same-node direct full-mesh HLS2 scale-up for any world_size in [2, 8]
//     (3x100GbE per peer pair = 37.5 / 112.5 / 262.5 GB/s uni on 2 / 4 / 8 cards).
//   - Multiple concurrent overlapping Comm instances per Device (up to 8; e.g.
//     world_comm + tp_comm + ep_comm sharing physical NIC ports via Device transport).
//   - Unified 5-primitive engine: all_reduce, reduce_scatter, all_gather, all_to_all,
//     and broadcast.
//
// Memory addressing & transport contract:
//   - Small Compute collectives (<= 256 KiB BF16 AllReduce & <= 256 KiB Broadcast) execute
//     via pre-registered 1-RTT Direct-Inbox hardware rings and accept ANY valid HBM address
//     (Eager, fixed-addr GraphExec, or hot-patched PatchSlot) without registration or OOB.
//   - When `CommConfig::channel_slot_bytes > 0`, ALL synchronous Eager Compute collectives
//     (> 256 KiB `all_reduce`/`broadcast`, plus `reduce_scatter`, `all_gather`, `all_to_all`,
//     `all_gather_v`, `reduce_scatter_v`) unconditionally execute via the fixed pre-registered
//     double-buffered channel (allocated & peer-VA-exchanged once at `Comm::create()`),
//     independent of local `register_buffer()` state -> mathematically immune to cross-rank
//     protocol divergence, with zero host VA-exchange barriers and full 0-byte IDLE rank support.
//   - Graph Capture, `comm.stream()`, `*_async`, `all_to_all_v`, and synchronous Eager with
//     `channel_slot_bytes == 0` execute zero-copy direct peer-to-peer RDMA:
//       * Pre-registered buffers (`register_buffer()`) resolve peer VAs in O(1) with 0 OOB
//         and are required for > 256 KiB hot-patched `PatchSlot` GraphExec replay.
//       * Unregistered buffers resolve peer `recv` VAs via sub-microsecond same-node SHM
//         exchange (cached on first launch for fixed-address GraphExec).
//   - Registered buffers MUST remain allocated and registered until all in-flight
//     collectives referencing them complete. unregister_buffer() drains pending comm
//     work before removing the mapping.
//   - All ranks MUST invoke collectives in identical logical order with identical
//     (kind, count, dtype, op, root) and matching buffer sizes.
class Comm {
 public:
  ~Comm();
  Comm(const Comm&) = delete;
  Comm& operator=(const Comm&) = delete;
  Comm(Comm&&) noexcept;
  Comm& operator=(Comm&&) noexcept;

  static std::unique_ptr<Comm> create(const Device& dev, const CommConfig& cfg);

  uint32_t rank() const;
  uint32_t world_size() const;

  // Logical communication stream owned by this Comm (StreamKind::Comm).
  // Supports standard Stream::record(), Stream::wait(Event), and Stream::sync().
  //   - Operations enqueued on comm.stream() execute strictly FIFO on the NICs and
  //     may overlap concurrently with Compute/DMA streams and other Comm streams.
  //   - Same-device Stream::wait(Event) between Compute/DMA and comm.stream() is
  //     device-side hardware synchronized (zero host blocking).
  //   - Completion guarantees both:
  //       (a) remote writes are fully visible in local recv HBM, and
  //       (b) the local NIC has finished reading local send HBM and received peer ACKs,
  //           so subsequent in-place ops or buffer reuse are race-free.
  Stream& stream();

  // Collectively register / unregister a device HBM buffer across all ranks.
  void register_buffer(uint64_t dev_addr, size_t bytes);
  void unregister_buffer(uint64_t dev_addr);
  bool is_registered(uint64_t dev_addr, size_t bytes) const;

  // Sum AllReduce (`count` total elements; supports DType::BF16 and DType::FP32).
  //   - `BF16` + `ReduceMode::HardwareNic` (default): `<= 64 KiB` on Compute uses 1-RTT
  //     Direct-Inbox (red_op=0 + 24-TPC canonical FP32 sum); `> 64 KiB` or `comm.stream()`
  //     uses In-NIC BF16 ADD (count >= world_size; arrival-order O(1 BF16 ULP) across runs
  //     for world_size >= 3, 0 bit diffs across ranks within a call).
  //   - `BF16` + `ReduceMode::DeterministicFp32` or `DType::FP32` (Compute stream only):
  //     pure RDMA-Write (red_op=0, zero NIC atomic RMW contention) + 24-TPC strictly
  //     ascending-rank [0..world_size-1] FP32 accumulation -> bit-identical across all
  //     ranks, runs, Eager, GraphExec, and PatchSlot replays (works for any count >= 1).
  void all_reduce(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t count,
                  DType dtype = DType::BF16,
                  ReduceOp op = ReduceOp::Sum,
                  ReduceMode mode = ReduceMode::HardwareNic);

  // Sum ReduceScatter (`send` holds world_size * recv_count elements; `recv` receives
  // this rank's reduced `recv_count`-element shard; supports DType::BF16 and DType::FP32).
  //   - `BF16` + `ReduceMode::HardwareNic` (default): In-NIC BF16 ADD on Compute or comm.stream().
  //   - `BF16` + `ReduceMode::DeterministicFp32` or `DType::FP32` (Compute stream only):
  //     pure RDMA-Write (red_op=0) + 24-TPC canonical ascending-rank FP32 reduction.
  void reduce_scatter(Stream& stream,
                      AddrRef send,
                      AddrRef recv,
                      size_t recv_count,
                      DType dtype = DType::BF16,
                      ReduceOp op = ReduceOp::Sum,
                      ReduceMode mode = ReduceMode::HardwareNic);

  // AllGather (`send` holds `send_bytes` bytes; `recv` receives `world_size * send_bytes`
  // bytes ordered by rank). Pure byte transport; supports canonical in-place
  // (`send == recv + rank * send_bytes`) on Compute & comm.stream(), or disjoint out-of-place
  // on Compute streams (Eager & Capture).
  void all_gather(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t send_bytes);

  // AllToAll (`send` and `recv` each hold `world_size * chunk_bytes` bytes; rank r sends
  // chunk p to peer p's slot r). Pure byte transport; requires disjoint out-of-place
  // `send != recv` on a Compute stream (Eager & Capture; self-chunk copied via Compute EDMA).
  void all_to_all(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t chunk_bytes);

  // Broadcast (`root` rank sends `total_bytes` bytes at `buf` to all peers `p != root` into
  // their `buf`). Pure byte transport; works on Compute streams and comm.stream() in both
  // Eager and Capture (including PatchSlot hot-patching).
  void broadcast(Stream& stream,
                 AddrRef buf,
                 size_t total_bytes,
                 uint32_t root = 0);

  // Descriptor-driven variable-length AllGatherV (pure byte transport; zero max-size padding):
  //   `byte_counts[r]` = number of bytes contributed by rank r (may be 0 for any subset).
  //   `send` holds `byte_counts[rank]` bytes; `recv` holds `sum(byte_counts)` packed bytes by rank.
  //   Supports Compute streams and `comm.stream()` (when `comm.stream()`, peer transfers run
  //   asynchronously via HW SOB; caller ensures local self-slice is placed if out-of-place).
  void all_gather_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const size_t* byte_counts);
  void all_gather_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const CommSliceArg& slices);

  // Descriptor-driven variable-length ReduceScatterV (strictly hardware In-NIC BF16 SUM):
  //   `recv_bytes[r]` = number of reduced bytes owned by rank r (must be multiple of 2B; 0 ok).
  //   `send` holds `sum(recv_bytes)` packed bytes; `recv` holds `recv_bytes[rank]` bytes.
  //   Rejects unsupported dtype/ReduceOp or odd byte counts fail-fast.
  void reduce_scatter_v(Stream& stream,
                        AddrRef send,
                        AddrRef recv,
                        const size_t* recv_bytes,
                        DType dtype = DType::BF16,
                        ReduceOp op = ReduceOp::Sum);
  void reduce_scatter_v(Stream& stream,
                        AddrRef send,
                        AddrRef recv,
                        const CommSliceArg& slices,
                        DType dtype = DType::BF16,
                        ReduceOp op = ReduceOp::Sum);

  // Descriptor-driven variable-length AllToAllV (pure byte transport; zero max-size padding):
  //   `send_bytes[p]` = bytes sent from this rank to peer p (packed sequentially in `send`).
  //   `recv_bytes[p]` = bytes received by this rank from peer p (packed sequentially in `recv`).
  //   Requires disjoint out-of-place `send` / `recv`. Supports Compute streams and `comm.stream()`.
  void all_to_all_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const size_t* send_bytes,
                    const size_t* recv_bytes);
  void all_to_all_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const CommSliceArg& slices);

  // Single-source L1 async Fork-Join collectives (Eager & Capture, including CommSliceArg):
  //   Owns transport selection (e.g. Direct-Inbox vs comm.stream()), local static or
  //   CommSlice-linked dynamic self-copy on `compute_stream`, Compute -> Comm hardware Fork,
  //   and peer RDMA on `comm.stream()`.
  //   Returns a valid Comm Join Event when work runs on `comm.stream()` (caller calls
  //   `compute_stream.wait(ev)` before consuming results), or an invalid Event when L1
  //   executed directly on `compute_stream` (no cross-stream join required).
  Event all_reduce_async(Stream& compute_stream,
                         AddrRef send,
                         AddrRef recv,
                         size_t count,
                         DType dtype = DType::BF16,
                         ReduceOp op = ReduceOp::Sum,
                         bool force_comm_stream = false);

  Event broadcast_async(Stream& compute_stream,
                        AddrRef buf,
                        size_t total_bytes,
                        uint32_t root = 0);

  Event all_gather_v_async(Stream& compute_stream,
                           AddrRef send,
                           AddrRef recv,
                           const size_t* byte_counts);
  Event all_gather_v_async(Stream& compute_stream,
                           AddrRef send,
                           AddrRef recv,
                           const CommSliceArg& slices);

  Event reduce_scatter_v_async(Stream& compute_stream,
                               AddrRef send,
                               AddrRef recv,
                               const size_t* recv_bytes,
                               DType dtype = DType::BF16,
                               ReduceOp op = ReduceOp::Sum);
  Event reduce_scatter_v_async(Stream& compute_stream,
                               AddrRef send,
                               AddrRef recv,
                               const CommSliceArg& slices,
                               DType dtype = DType::BF16,
                               ReduceOp op = ReduceOp::Sum);

  Event all_to_all_v_async(Stream& compute_stream,
                           AddrRef send,
                           AddrRef recv,
                           const size_t* send_bytes,
                           const size_t* recv_bytes);
  Event all_to_all_v_async(Stream& compute_stream,
                           AddrRef send,
                           AddrRef recv,
                           const CommSliceArg& slices);

  // Asynchronous batched point-to-point RDMA (pure byte transport; zero global barrier).
  // Only ranks participating in the transfers call this method; pairs match by (src, dst, tag)
  // in FIFO order. Remote ops execute asynchronously on `comm.stream()` after hardware Fork from
  // `compute_stream`; self-copies (peer == rank) execute via Compute EDMA matched by tag.
  // `p2p_batch_submit` returns immediately with an independent-progress `P2pWork` handle even when
  // out-of-order tags arrive across separate non-coalesced calls; `p2p_batch_async` waits for tag
  // rendezvous and returns the Comm Join Event.
  P2pWork p2p_batch_submit(Stream& compute_stream, const P2pOp* ops, size_t count);
  Event p2p_batch_async(Stream& compute_stream, const P2pOp* ops, size_t count);

  CommStats stats() const;
  void reset_stats();

  struct Impl;

 private:
  friend struct CommInternalAccess;
  explicit Comm(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> shared_impl() const { return impl_; }
  std::shared_ptr<Impl> impl_;
};

}  // namespace gaudirt
