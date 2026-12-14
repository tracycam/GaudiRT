// SPDX-License-Identifier: Apache-2.0
// Zero-stall hardware completion-group timestamp profiler for GaudiRT Compute Streams.
// Pure C++20 public header (zero vendor, kernel, or framework headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "gaudirt/device.hpp"
#include "gaudirt/stream.hpp"

namespace gaudirt {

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

  struct Impl;

 private:
  friend struct StreamInternalAccess;
  friend class Stream;
  void on_hw_submit(uint64_t target,
                    size_t mme_ops,
                    size_t tpc_ops,
                    size_t edma_ops,
                    bool is_comm,
                    uint64_t comm_bytes,
                    int32_t graph_step_idx,
                    bool submitted_now);
  void flush_pending_timestamps(uint64_t submitted_target);
  void on_graph_replay_begin();
  void on_graph_replay_end();

  std::unique_ptr<Impl> impl_;
};

}  // namespace gaudirt
