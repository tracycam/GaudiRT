// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/tpc_elf.hpp"
#include "gaudirt/types.hpp"

namespace gaudirt {

class Stream;

// Hardware-level TPC tensor descriptor (points to HBM, explicit 48 MiB SRAM, or PatchSlot).
// Explicit Access (Read / Write / ReadWrite) drives deterministic RAW/WAR/WAW Virtual SOBs.
struct TensorDesc {
  AddrRef addr{};
  DType dtype = DType::FP32;
  Access access = Access::Read;
  uint32_t ndims = 1;
  std::array<uint32_t, 5> dims{1, 1, 1, 1, 1};
  std::array<uint32_t, 5> strides{1, 1, 1, 1, 1};  // in elements
  uint32_t padding_value = 0;

  // Row-major helpers: dims[0] is the fastest-varying (contiguous) dimension.
  static TensorDesc contiguous(AddrRef addr, DType dt, Access access,
                               std::initializer_list<uint32_t> shape);
  static TensorDesc read(AddrRef addr, DType dt,
                         std::initializer_list<uint32_t> shape) {
    return contiguous(addr, dt, Access::Read, shape);
  }
  static TensorDesc write(AddrRef addr, DType dt,
                          std::initializer_list<uint32_t> shape) {
    return contiguous(addr, dt, Access::Write, shape);
  }
  static TensorDesc read_write(AddrRef addr, DType dt,
                               std::initializer_list<uint32_t> shape) {
    return contiguous(addr, dt, Access::ReadWrite, shape);
  }

  // Exact byte span covered by [0 .. max_index] for interval hazard tracking.
  size_t byte_span() const;
};

struct TpcLaunchParams {
  std::array<uint32_t, 5> grid{1, 1, 1, 1, 1};
  std::array<uint32_t, 5> box{1, 1, 1, 1, 1};
  std::array<uint32_t, 5> base{0, 0, 0, 0, 0};
  std::vector<SrfArg> srfs;  // up to 32 scalar registers (fixed or patchable)
  bool small_vlm = false;
  bool invalidate_caches = true;
};

// Compiled bare-metal GraphExec (Gaudi2 analogue of cudaGraphExec_t).
// Submits an entire multi-engine (MME + 24xTPC) 48 MiB SRAM Virtual SOB DAG in <0.5 us,
// with optional <50 ns zero-recompile address/SRF hot patching.
class GraphExec {
 public:
  GraphExec();
  ~GraphExec();
  GraphExec(GraphExec&&) noexcept;
  GraphExec& operator=(GraphExec&&) noexcept;

  // Zero-recompile parameter updates (valid when Graph contains ParamSlots).
  void set_addr(PatchSlot slot, uint64_t new_base_addr);
  void set_addr(const AddrRef& param, uint64_t new_base_addr) {
    set_addr(param.slot(), new_base_addr);
  }
  void set_srf(PatchSlot slot, uint32_t new_val);
  void set_srf(const SrfArg& param, uint32_t new_val) {
    set_srf(param.slot(), new_val);
  }
  void set_srf_f32(PatchSlot slot, float new_val);
  void set_srf_f32(const SrfArg& param, float new_val) {
    set_srf_f32(param.slot(), new_val);
  }

  // Launch entire graph onto a Compute stream.
  void launch(Stream& compute_stream) const;

  size_t num_mme_ops() const;
  size_t num_tpc_ops() const;
  size_t num_virtual_sob_waits() const;
  bool has_patches() const;
  explicit operator bool() const;

  struct Impl;
  const Impl& impl() const { return *impl_; }

 private:
  friend class Graph;
  explicit GraphExec(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Declarative bare-metal DAG builder with deterministic RAW/WAR/WAW Virtual SOB insertion.
// Disjoint HBM/SRAM buffers overlap automatically across engines; conflicting buffers
// synchronize in hardware via delta-encoded Virtual SOBs with zero host involvement.
class Graph {
 public:
  Graph();
  ~Graph();
  Graph(Graph&&) noexcept;
  Graph& operator=(Graph&&) noexcept;

  // Declare hot-patchable parameters usable across multiple ops / tiled offsets.
  AddrRef param_addr(uint64_t initial_addr = 0);
  SrfArg param_srf(uint32_t initial_val = 0);
  SrfArg param_srf_f32(float initial_val = 0.0f);

  // Record compute ops in program order (dependencies inferred automatically).
  void add_gemm(const GemmParams& params);
  void add_tpc(const TpcKernel& kernel,
               const std::vector<TensorDesc>& tensors,
               const TpcLaunchParams& params);

  // Explicit full cross-engine hardware Virtual SOB barrier (escape hatch for indirect/aliased ops).
  void barrier();

  // Compile into an immutable resident GraphExec (zero manual pdma_tx parameter).
  GraphExec compile(const Device& dev) const;

  bool empty() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaudirt
