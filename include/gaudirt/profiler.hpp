// SPDX-License-Identifier: Apache-2.0
// Zero-stall hardware completion-group timestamp profiler for GaudiRT Compute Streams.
// Pure C++20 public header (zero vendor, kernel, or framework headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/stream.hpp"

namespace gaudirt {

namespace detail {
struct HwWorkMetrics;
struct PredMmeSnapRef;
}  // namespace detail

enum class ProfCategory : uint32_t {
  Other = 0,
  Mme = 1,
  Tpc = 2,
  Edma = 3,
  Comm = 4,
  Graph = 5,
  Host = 6,
};

// Hardware timestamp & hierarchical scope profiler attached to a Compute Stream.
// When disabled (default), Stream submission paths execute a single null-pointer check.
// When enabled, every hardware submission (Eager op/batch, Comm barrier, and per-step
// composite GraphExec Compute/Comm segment) registers a non-blocking kernel completion
// timestamp so wall time decomposes cleanly into exact device active time + host bubble.
// Threading contract:
//   - set_enabled(), reset(), scope_begin()/scope_end(), export_json(), and ~StreamProfiler()
//     must be serialized with submissions on the attached Compute Stream.
//   - Cross-thread Comm-stream `Stream::wait(compute_ev)` observes eager fork attribution
//     through a cycle-free, mutex-protected fork table (safe against concurrent submissions,
//     reset(), set_enabled(), and ~StreamProfiler()).
//   - Hardware timestamp pool, pending kernel IRQ slot ledger, predicate snapshot buffer,
//     and the Comm observer stream (`pdma_tx2`) are owned directly by `Device` (lifetime ==
//     `Device`). `StreamProfiler` is a lightweight, single-threaded recording session
//     stamped with a monotonic `session_id`; `~StreamProfiler()` is O(1) and non-blocking,
//     and background Comm threads never hold ownership of a `StreamProfiler` instance.
class StreamProfiler {
 public:
  StreamProfiler(const Device& dev, Stream& compute_stream,
                 uint32_t max_hw_timestamps = 65536u);
  ~StreamProfiler();

  StreamProfiler(const StreamProfiler&) = delete;
  StreamProfiler& operator=(const StreamProfiler&) = delete;

  void set_enabled(bool enabled);
  bool is_enabled() const noexcept;
  void reset();

  // Begin/end a named hierarchical profiling scope (nestable; zero-cost no-op if disabled).
  // Returns a non-zero handle when active, 0 when disabled.
  uint64_t scope_begin(const char* name,
                       ProfCategory category = ProfCategory::Other,
                       uint64_t flops = 0,
                       uint64_t hbm_bytes = 0,
                       uint64_t comm_bytes = 0);
  void scope_end(uint64_t handle);

  // Drains the attached stream, resolves all pending kernel hardware timestamps,
  // and returns a structured JSON physical bill (wall/active/bubble, categories,
  // hierarchical scopes, and composite GraphExec Compute-vs-Comm segment averages).
  std::string export_json();

  // Returns the canonical schema-complete JSON for an empty profiling session.
  static std::string empty_report_json();

  struct Impl;

 private:
  friend struct StreamInternalAccess;
  friend class Stream;
  int32_t on_hw_submit(uint64_t target,
                       size_t mme_ops,
                       size_t tpc_ops,
                       size_t edma_ops,
                       bool is_comm,
                       uint64_t comm_bytes,
                       int32_t graph_step_idx,
                       uint64_t submitted_target,
                       const detail::HwWorkMetrics* work = nullptr,
                       bool comm_has_fork = false,
                       int32_t comm_fork_submit_idx = -1,
                       uint64_t comm_fork_host_ns = 0,
                       bool is_profiler_overhead = false,
                       uint64_t host_submit_ns_override = 0,
                       const char* graph_step_label = nullptr);
  bool alloc_pred_snap_lines(uint32_t num_lines,
                             uint64_t& dev_addr_out,
                             uint32_t& base_line_idx_out);
  void attach_pred_mme_records(int32_t submit_idx,
                               std::vector<detail::PredMmeSnapRef> refs);
  void on_comm_fork(uint64_t comm_token, uint64_t comm_bytes, int32_t fork_submit_idx);
  bool has_pending_fork(uint64_t comm_token) const noexcept;
  int32_t on_comm_join(uint64_t comm_token,
                       uint64_t join_target,
                       uint64_t comm_bytes,
                       int32_t graph_step_idx,
                       uint64_t submitted_target,
                       bool require_pending_fork = false,
                       uint64_t host_submit_ns_override = 0,
                       const char* graph_step_label = nullptr);
  int32_t last_submit_idx() const noexcept;
  void flush_pending_timestamps(uint64_t submitted_target);
  void on_graph_replay_begin(uint64_t graph_id = 0);
  void on_graph_replay_end();

  std::unique_ptr<Impl> impl_;
};

}  // namespace gaudirt
