// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/tpc_elf.hpp"
#include "gaudirt/types.hpp"

namespace gaudirt {

class Stream;

// Lightweight completion event recorded on a Stream.
class Event {
 public:
  Event() = default;
  bool valid() const { return stream_ != nullptr; }
  void sync(uint64_t timeout_us = 10'000'000ULL) const;

 private:
  friend class Stream;
  Event(Stream* stream, uint64_t target) : stream_(stream), target_(target) {}
  Stream* stream_ = nullptr;
  uint64_t target_ = 0;
};

// Unified CUDA-like Gaudi2 hardware stream:
//   - StreamKind::Compute: direct zero-PDMA Eager execution AND Stream Capture
//     (begin_capture / end_capture) using the exact same gemm()/tpc() calls.
//   - StreamKind::DmaH2D / DmaD2H: direct async PDMA transfers on pinned/device memory.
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
  void barrier();
  void launch(const GraphExec& exec);

  // --- Stream Capture (StreamKind::Compute) ---
  void begin_capture();
  AddrRef param_addr(uint64_t initial_addr = 0);
  SrfArg param_srf(uint32_t initial_val = 0);
  SrfArg param_srf_f32(float initial_val = 0.0f);
  GraphExec end_capture();
  bool is_capturing() const;

  // --- Direct Async DMA operations (StreamKind::DmaH2D / DmaD2H) ---
  void copy_h2d(uint64_t dst_dev, uint64_t src_host_dev_va, size_t bytes);
  void copy_d2h(uint64_t dst_host_dev_va, uint64_t src_dev, size_t bytes);
  void copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes);
  void memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes);

  // --- Synchronization ---
  Event record();
  void wait(const Event& ev);
  void sync(uint64_t timeout_us = 10'000'000ULL);

  struct Impl;
  Impl& impl() const { return *impl_; }

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaudirt
