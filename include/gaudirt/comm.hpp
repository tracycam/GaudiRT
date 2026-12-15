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

struct CommConfig {
  uint32_t rank = 0;
  uint32_t world_size = 0;
  // Collective out-of-band allgather used during Comm::create() and
  // Comm::register_buffer() to exchange control-plane metadata across ranks.
  // Contract: given `send_buf` of `elem_bytes` on each rank, writes `world_size * elem_bytes`
  // bytes into `recv_buf` ordered by rank [0 .. world_size - 1].
  std::function<void(const void* send_buf, void* recv_buf, size_t elem_bytes)> oob_allgather;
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
// Zero-staging memory addressing contract (zero hidden staging copies on any path):
//   - Small Compute collectives (<= 64 KiB BF16 AllReduce & <= 64 KiB Broadcast) execute
//     via pre-registered 1-RTT Direct-Inbox hardware rings and accept ANY valid HBM address
//     (Eager, fixed-addr GraphExec, or hot-patched PatchSlot) without registration or OOB.
//   - Large direct peer-to-peer RDMA collectives (> 64 KiB or comm.stream()) write directly
//     into each peer's `recv` HBM address with zero copies:
//       * Pre-registered buffers (`register_buffer()`) resolve peer VAs in O(1) with 0 OOB
//         and are required for > 64 KiB hot-patched `PatchSlot` GraphExec replay.
//       * Unregistered Eager or fixed-address GraphExec buffers resolve peer `recv` VAs
//         automatically via a sub-microsecond same-node shared-memory exchange (cached on
//         first launch for fixed-address GraphExec so subsequent replays incur 0 OOB).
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

  // BF16 Sum AllReduce (`count` total elements; count >= world_size).
  // Supports in-place (send == recv) on Compute & comm.stream(), or disjoint out-of-place
  // on Compute streams (Eager & composite GraphExec with PatchSlot hot-patching).
  // Numerical contract:
  //   - Within any single all_reduce() call, ALL ranks receive bit-identical BF16 results
  //     (0 bit diffs across ranks: each partition is reduced on one owning rank and then
  //     broadcast verbatim to all peers).
  //   - Across separate runs (e.g., Eager vs GraphExec) for world_size >= 3, hardware
  //     NIC BF16 ADD reduces (world_size - 1) concurrent peers in network arrival order;
  //     due to floating-point non-associativity, separate runs may differ by O(1 BF16 ULP
  //     of operand magnitude). For world_size == 2, reduction order is unique and bit-exact.
  void all_reduce(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t count,
                  DType dtype = DType::BF16,
                  ReduceOp op = ReduceOp::Sum);

  // BF16 Sum ReduceScatter (`send` holds world_size * recv_count elements; `recv` receives
  // this rank's reduced `recv_count`-element shard).
  // Supports canonical in-place (recv == send + rank * recv_count * elem_bytes) on Compute
  // & comm.stream(), or disjoint out-of-place on Compute streams (Eager & Capture).
  // Numerical contract: for world_size >= 3, concurrent peer hardware NIC BF16 ADD executes
  // in network arrival order (O(1 BF16 ULP of operand magnitude) variance across runs).
  void reduce_scatter(Stream& stream,
                      AddrRef send,
                      AddrRef recv,
                      size_t recv_count,
                      DType dtype = DType::BF16,
                      ReduceOp op = ReduceOp::Sum);

  // AllGather (`send` holds `send_count` elements; `recv` receives `world_size * send_count`
  // elements ordered by rank). Dtype-agnostic across all GaudiRT DTypes.
  // Supports canonical in-place (send == recv + rank * send_count * elem_bytes) on Compute
  // & comm.stream(), or disjoint out-of-place on Compute streams (Eager & Capture).
  void all_gather(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t send_count,
                  DType dtype = DType::BF16);

  // AllToAll (`send` and `recv` each hold `world_size * chunk_count` elements; rank r sends
  // chunk p to peer p's slot r). Dtype-agnostic; requires disjoint out-of-place send != recv
  // on a Compute stream (Eager & Capture; self-chunk copied via Compute EDMA).
  void all_to_all(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t chunk_count,
                  DType dtype = DType::BF16);

  // Broadcast (`root` rank sends `count` elements at `buf` to all peers `p != root` into
  // their `buf`). Dtype-agnostic across all GaudiRT DTypes; works on Compute streams and
  // comm.stream() in both Eager and Capture (including PatchSlot hot-patching).
  void broadcast(Stream& stream,
                 AddrRef buf,
                 size_t count,
                 DType dtype = DType::BF16,
                 uint32_t root = 0);

  // Descriptor-driven variable-length AllGatherV (dtype-agnostic; zero max-size padding):
  //   `counts[r]` = number of elements contributed by rank r (may be 0 for any subset of ranks).
  //   `send` holds `counts[rank]` elements; `recv` holds `sum(counts)` packed elements ordered by rank.
  //   Supports Compute streams and `comm.stream()` (when `comm.stream()`, peer transfers run
  //   asynchronously via HW SOB; caller ensures local self-slice is placed if out-of-place).
  void all_gather_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const size_t* counts,
                    DType dtype = DType::BF16);
  void all_gather_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const CommSliceArg& slices,
                    DType dtype = DType::BF16);

  // Descriptor-driven variable-length ReduceScatterV (strictly hardware In-NIC BF16 SUM):
  //   `recv_counts[r]` = number of reduced elements owned by rank r (may be 0 for any subset).
  //   `send` holds `sum(recv_counts)` packed elements; `recv` holds `recv_counts[rank]` elements.
  //   Rejects unsupported dtype/ReduceOp fail-fast. Supports Compute streams and `comm.stream()`.
  void reduce_scatter_v(Stream& stream,
                        AddrRef send,
                        AddrRef recv,
                        const size_t* recv_counts,
                        DType dtype = DType::BF16,
                        ReduceOp op = ReduceOp::Sum);
  void reduce_scatter_v(Stream& stream,
                        AddrRef send,
                        AddrRef recv,
                        const CommSliceArg& slices,
                        DType dtype = DType::BF16,
                        ReduceOp op = ReduceOp::Sum);

  // Descriptor-driven variable-length AllToAllV (dtype-agnostic; zero max-size padding):
  //   `send_counts[p]` = elements sent from this rank to peer p (packed sequentially in `send`).
  //   `recv_counts[p]` = elements received by this rank from peer p (packed sequentially in `recv`).
  //   Requires disjoint out-of-place `send` / `recv`. Supports Compute streams and `comm.stream()`.
  void all_to_all_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const size_t* send_counts,
                    const size_t* recv_counts,
                    DType dtype = DType::BF16);
  void all_to_all_v(Stream& stream,
                    AddrRef send,
                    AddrRef recv,
                    const CommSliceArg& slices,
                    DType dtype = DType::BF16);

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
