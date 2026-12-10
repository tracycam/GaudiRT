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
  uint64_t num_all_reduces = 0;
  uint64_t total_scal_submits = 0;  // Actual scheduler stream submissions emitted by Comm
  uint64_t total_wqe_fill_ns = 0;   // Cumulative host CPU time filling NIC descriptors
};

// Direct bare-metal multi-card Gaudi2 collective communicator integrated with
// Stream, Event, and GraphExec (zero Synapse, zero HCL, zero compile-time RDMA deps).
//
// Round 1 scope:
//   - Same-node 2-card scale-up (world_size == 2), DType::BF16, ReduceOp::Sum AllReduce.
//
// Collective buffer registration & lifecycle contract:
//   - All ranks MUST call register_buffer(dev_addr, bytes) collectively in identical
//     logical order with matching byte sizes. Peer device VAs are exchanged once at
//     registration time.
//   - Every send/recv address range passed to all_reduce() (Eager or hot-patched via
//     GraphExec::set_addr()) MUST fall within a registered buffer (sub-offsets allowed).
//     Unregistered addresses fail fast with std::invalid_argument; GaudiRT never
//     inserts hidden staging copies on the hot path.
//   - Registered buffers MUST remain allocated and registered until all in-flight
//     collectives referencing them complete. unregister_buffer() drains pending comm
//     work before removing the mapping.
//   - All ranks MUST invoke collectives in identical logical order with identical
//     (count, dtype, op) and matching collective registration entry & byte offset.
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
  //     may overlap concurrently with Compute/DMA streams on the same Device.
  //   - Same-device Stream::wait(Event) between Compute/DMA and comm.stream() is
  //     device-side hardware synchronized (zero host blocking).
  //   - Completion of a collective on comm.stream() guarantees both:
  //       (a) the reduced result is fully visible in local recv HBM, and
  //       (b) the local NIC has finished reading local send HBM and received peer ACKs,
  //           so subsequent in-place ops or buffer reuse are race-free.
  Stream& stream();

  // Collectively register / unregister a device HBM buffer across all ranks.
  void register_buffer(uint64_t dev_addr, size_t bytes);
  void unregister_buffer(uint64_t dev_addr);
  bool is_registered(uint64_t dev_addr, size_t bytes) const;

  // BF16 Sum AllReduce (in-place send == recv, or disjoint out-of-place on Compute streams).
  // Works identically in:
  //   - Eager mode on a Compute stream (hardware Compute -> Comm -> Compute fence, 0 host wait).
  //   - Eager mode on comm.stream() (explicit overlap with Compute via Stream::record/wait).
  //   - Stream Capture mode on a Compute stream (whole-layer single GraphExec with PatchSlot
  //     hot-patching; stream.launch(exec) executes Compute & Comm segments with zero host waits
  //     between segments).
  void all_reduce(Stream& stream,
                  AddrRef send,
                  AddrRef recv,
                  size_t count,
                  DType dtype = DType::BF16,
                  ReduceOp op = ReduceOp::Sum);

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
