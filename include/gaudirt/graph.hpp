// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/tpc_elf.hpp"
#include "gaudirt/types.hpp"

namespace gaudirt {

class Stream;

// Gaudi2 hardware per-Compute-segment Virtual SOB limits (13-bit MME, 10-bit TPC, 10-bit EDMA).
// A single Graph transparently seals consecutive Compute segments when deeper models exceed
// one segment's Virtual SOB capacity, while any single atomic op exceeding these limits fails fast.
inline constexpr size_t kMaxGraphMmeOps = 8191u;
inline constexpr size_t kMaxGraphTpcOps = 1023u;
inline constexpr size_t kMaxGraphEdmaOps = 1023u;

enum class HbmBytesMode : uint8_t {
  DenseDescriptor = 0,  // Default: prod(dims) * dtype_size * (ReadWrite ? 2 : 1)
  ExactHint = 1,        // Exact statically-known HBM traffic (may be 0 for unused bindings)
  DynamicUnknown = 2,   // Access footprint depends on device-side lengths/routing/masks
};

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
  // Profiler HBM traffic accounting contract. DenseDescriptor uses the logical descriptor
  // footprint; ExactHint overrides with an exact byte count (including 0 for unused dummy
  // bindings); DynamicUnknown marks runtime-dependent/indirect pools so the profiler never
  // substitutes buffer capacity for actual accessed bytes.
  uint64_t accessed_bytes_hint = 0;
  HbmBytesMode hbm_bytes_mode = HbmBytesMode::DenseDescriptor;
  // Optional dynamic outer-dimension bound driven by a patchable SRF (`valid_outer_dim`).
  // When patched, the kernel is contracted to access only outer-dim indices in [0, val)
  // (0 => full static `dims[ndims - 1]`; val > `dims[ndims - 1]` => fail-fast at launch).
  // L0 resolves the exact runtime byte span during cross-domain alias validation.
  SrfArg valid_outer_dim{};

  TensorDesc with_accessed_bytes(uint64_t bytes) const noexcept {
    TensorDesc copy = *this;
    copy.accessed_bytes_hint = bytes;
    copy.hbm_bytes_mode = HbmBytesMode::ExactHint;
    return copy;
  }

  TensorDesc with_dynamic_unknown_bytes() const noexcept {
    TensorDesc copy = *this;
    copy.accessed_bytes_hint = 0;
    copy.hbm_bytes_mode = HbmBytesMode::DynamicUnknown;
    return copy;
  }

  TensorDesc with_valid_outer_dim(SrfArg srf) const noexcept {
    TensorDesc copy = *this;
    copy.valid_outer_dim = srf;
    if (srf.is_patched() && copy.hbm_bytes_mode == HbmBytesMode::DenseDescriptor) {
      copy.accessed_bytes_hint = 0;
      copy.hbm_bytes_mode = HbmBytesMode::DynamicUnknown;
    }
    return copy;
  }

  // Row-major helpers: dims[0] is the fastest-varying (contiguous) dimension.
  static TensorDesc contiguous(AddrRef addr, DType dt, Access access,
                               std::initializer_list<uint32_t> shape);
  static TensorDesc strided(AddrRef addr, DType dt, Access access,
                            std::initializer_list<uint32_t> shape,
                            std::initializer_list<uint32_t> strides);
  static TensorDesc read(AddrRef addr, DType dt,
                         std::initializer_list<uint32_t> shape) {
    return contiguous(addr, dt, Access::Read, shape);
  }
  static TensorDesc read_strided(AddrRef addr, DType dt,
                                 std::initializer_list<uint32_t> shape,
                                 std::initializer_list<uint32_t> strides) {
    return strided(addr, dt, Access::Read, shape, strides);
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
  // Invalidates TPC caches once at the start of each segment/core epoch on the first op with true.
  bool invalidate_caches = true;
  // Optional Gaudi2 TPC ARC two-box load balancing: cores [0..two_box_tpc_idx-1]
  // get box[two_box_dim], and cores [two_box_tpc_idx..23] get box[two_box_dim] - 1.
  bool enable_two_boxes = false;
  uint8_t two_box_dim = 0;
  uint8_t two_box_tpc_idx = 0;

  // Optional Gaudi2 QMAN hardware predicate (pred_id == 0 => unconditional) and
  // explicit compute TPC core sub-range [lo, hi) (default {0, 24} = all 24 cores).
  PredicateRef predicate{};
  CoreRange core_range{};

  // Optional opaque producer-layer IR metadata attached during Graph capture
  // (e.g., L1 CodegenKernelSpec for whole-graph VLIW fusion in Graph::compile()).
  // Ignored by L0 execution when no Graph fusion pass consumes it.
  std::shared_ptr<const void> fusion_meta;
};

// 2D strided copy descriptor for 5xEDMA compute engines (HBM <-> SRAM, HBM <-> HBM, SRAM <-> SRAM).
// Copies `rows` contiguous strips of `row_bytes` bytes each:
//   dst[r * dst_stride + 0 .. row_bytes) = src[r * src_stride + 0 .. row_bytes)  for r in [0, rows).
// When src_stride == 0, defaults to row_bytes; when dst_stride == 0, defaults to row_bytes.
// Accepts fixed addresses, SramSlice, or hot-patchable AddrRef.
struct EdmaCopy2DParams {
  AddrRef dst{};
  AddrRef src{};
  uint32_t row_bytes = 0;
  uint32_t rows = 1;
  uint32_t dst_stride = 0;  // bytes between consecutive dst rows (0 => row_bytes)
  uint32_t src_stride = 0;  // bytes between consecutive src rows (0 => row_bytes)
};

// Compiled bare-metal GraphExec (Gaudi2 analogue of cudaGraphExec_t).
// Submits an entire multi-engine (5xEDMA + 2xMME + 24xTPC) 48 MiB SRAM Virtual SOB DAG.
// Immutable op descriptors stay resident in static base[0]; only ops referencing
// PatchSlots are snapshotted per launch into the Stream's ring, keeping in-flight
// executions race-free without sync().
//
// Aliasing contract across distinct address domains (PatchSlots / fixed addresses):
//   Bounding byte intervals of a Write and any other Read/Write in a distinct domain
//   (both across unordered ops and between operands of the same op) must be disjoint
//   at launch(). For intentional in-place ops or interleaved strided layouts whose
//   bounding spans overlap (e.g. 2D EDMA), share ONE PatchSlot via `slot + offset`.
//
// Thread-safety contract (identical to cudaGraphExec_t):
//   A single GraphExec instance is NOT safe for concurrent set_addr()/set_srf()/
//   launch() calls from multiple host threads without external synchronization.
//   Distinct GraphExec instances (or sequential set+launch calls on one thread)
//   are independent and require no synchronization between consecutive launches.
class GraphExec {
 public:
  GraphExec();
  ~GraphExec();
  GraphExec(GraphExec&&) noexcept;
  GraphExec& operator=(GraphExec&&) noexcept;

  // Zero-recompile parameter updates (slot must belong to this GraphExec).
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
  // Atomically updates an EdmaBytes PatchSlot to `actual_bytes` in [0, max_bytes].
  // When `actual_bytes == 0`, transfers 0 bytes while preserving exact Virtual SOB signaling.
  void set_edma_bytes(PatchSlot slot, size_t actual_bytes);
  void set_edma_bytes(const EdmaBytesArg& param, size_t actual_bytes) {
    set_edma_bytes(param.slot(), actual_bytes);
  }
  // Atomically updates a CommSlices PatchSlot in BYTES (`send_bytes[0..world_size-1]`, and
  // optional `recv_bytes[0..world_size-1]`; pass `nullptr` for `recv_bytes` on
  // AllGatherV/ReduceScatterV to mirror `send_bytes`). Validates [0, max_*_bytes] and
  // unit-byte divisibility (e.g. multiple of 2B for BF16 In-NIC ReduceScatterV), and
  // updates any capture-linked local self-copy EdmaBytesSlot.
  void set_comm_slices(PatchSlot slot,
                       const size_t* send_bytes,
                       const size_t* recv_bytes = nullptr);
  void set_comm_slices(const CommSliceArg& param,
                       const size_t* send_bytes,
                       const size_t* recv_bytes = nullptr) {
    set_comm_slices(param.slot(), send_bytes, recv_bytes);
  }

  // Launch entire graph onto a Compute stream.
  // The Stream retains GraphExec's internal device resources until completion.
  void launch(Stream& compute_stream) const;

  size_t num_mme_ops() const;
  size_t num_tpc_ops() const;
  size_t num_edma_ops() const;
  size_t num_virtual_sob_waits() const;
  size_t immutable_blob_bytes() const;
  size_t patched_blob_bytes() const;
  size_t promoted_ephemeral_count() const;
  size_t promoted_hbm_bytes_saved() const;
  size_t promoted_peak_sram_bytes() const;
  size_t fused_tpc_clusters() const;
  size_t fused_tpc_ops_eliminated() const;
  bool has_patches() const;
  explicit operator bool() const;

  struct Impl;
  const Impl& impl() const { return *impl_; }

 private:
  friend class Graph;
  friend class Stream;
  friend struct GraphExecAccess;
  explicit GraphExec(std::shared_ptr<Impl> impl,
                     std::shared_ptr<DeviceLifetimeState> lifetime = nullptr);
  std::shared_ptr<Impl> shared_impl() const { return impl_; }
  std::shared_ptr<Impl> impl_;
  std::shared_ptr<DeviceLifetimeState> lifetime_;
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
  EdmaBytesArg param_edma_bytes(size_t max_bytes);
  CommSliceArg param_comm_slices(uint32_t world_size,
                                 const size_t* max_send_bytes,
                                 const size_t* max_recv_bytes = nullptr);

  // Record compute ops in program order (dependencies inferred automatically).
  void add_gemm(const GemmParams& params);
  void add_tpc(const TpcKernel& kernel,
               const std::vector<TensorDesc>& tensors,
               const TpcLaunchParams& params);
  void add_edma_copy(AddrRef dst, AddrRef src, size_t bytes);
  void add_edma_copy(AddrRef dst, AddrRef src, EdmaBytesArg bytes);
  void add_edma_copy_2d(const EdmaCopy2DParams& params);

  // Explicit full cross-engine hardware Virtual SOB barrier (escape hatch for indirect/aliased ops).
  void barrier();

  // Reserve room in the active open Compute segment for an atomic multi-op unit
  // (e.g. SRAM-pipelined L2 attention/DeltaRule/MoE block). Throws fail-fast before
  // mutating the Graph if the single unit itself exceeds per-segment hardware limits
  // (kMaxGraph{Mme,Tpc,Edma}Ops); otherwise seals the prior Compute segment if needed.
  void reserve_segment(size_t need_mme, size_t need_tpc, size_t need_edma);

  // Declare an unconditional logical non-aliasing contract between [a, a + a_bytes)
  // and [b, b + b_bytes) across the whole GraphExec (survives SOB ordering & barrier()).
  // Same-domain overlaps throw immediately; distinct-domain pairs validate at launch().
  void require_disjoint(AddrRef a, size_t a_bytes, AddrRef b, size_t b_bytes);

  // Declare a power-of-two byte alignment contract `(addr % align) == 0` across the GraphExec.
  // For fixed addresses, validates immediately; for PatchSlot addresses, merges per-slot
  // congruence constraints `(base + offset) % align == 0` and validates atomically in
  // GraphExec::set_addr() (zero replay overhead). Throws on invalid align or conflict.
  void require_aligned(AddrRef addr, size_t align);
  // Non-throwing variant for multi-core parallelism admission: returns true and records
  // the alignment contract iff every address in `addrs` satisfies `align` without
  // conflicting with existing constraints or initially bound addresses; otherwise leaves
  // the Graph unmodified and returns false.
  bool try_require_aligned(AddrRef addr, size_t align);
  bool try_require_aligned(std::initializer_list<AddrRef> addrs, size_t align);

  // Compile into an immutable resident GraphExec (zero manual pdma_tx parameter).
  GraphExec compile(const Device& dev) const;

  bool empty() const;
  size_t num_mme_ops() const;
  size_t num_tpc_ops() const;
  size_t num_edma_ops() const;
  // Current monotonic logical op index (incremented per recorded op / CommStep).
  size_t current_op_index() const noexcept;
  // Declare HBM buffer [hbm_addr, hbm_addr + bytes) as graph-internal ephemeral during
  // logical op index window [op_begin, op_end). Graph::compile() validates safety fail-closed
  // and promotes profitable buffers into 48 MiB on-chip SRAM around pre-existing SRAM uses.
  void mark_ephemeral(uint64_t hbm_addr, size_t bytes,
                      size_t op_begin = 0,
                      size_t op_end = std::numeric_limits<size_t>::max());

 private:
  friend struct GraphInternalAccess;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

namespace graph_pass {

// Pure-L0 read-only op footprint passed to optional upper-layer Graph TPC fusion passes.
// Keeps L0 (libgaudirt) 100% independent of L1 ops / VLIW codegen.
struct GraphOpFootprint {
  struct Span {
    uint64_t lo = 0;
    uint64_t hi = 0;  // half-open [lo, hi)
    bool is_patched = false;
    bool is_dense_write = false;
  };
  uint64_t op_index = 0;
  bool is_comm = false;
  bool is_barrier = false;
  bool is_predicated = false;
  std::vector<Span> reads;
  std::vector<Span> writes;
};

struct GraphTpcFusionOp {
  size_t tpc_index = 0;
  uint64_t op_index = 0;
  std::shared_ptr<const void> fusion_meta;
  std::vector<TensorDesc> tensors;
  std::vector<SrfArg> srfs;
  bool has_predicate = false;
  bool full_cores = true;
  bool small_vlm = false;
  bool invalidate_caches = true;
};

struct GraphEphemeralWindow {
  uint64_t hbm_addr = 0;
  size_t bytes = 0;
  uint64_t op_begin = 0;
  uint64_t op_end = 0;
};

struct GraphTpcFusionReplacement {
  std::vector<size_t> member_tpc_indices;  // >= 2 distinct indices in seg_tpc_ops
  uint64_t anchor_op_index = 0;            // op_index of one member where fused op runs
  std::shared_ptr<TpcKernel> kernel;
  std::vector<TensorDesc> tensors;
  TpcLaunchParams launch_params;
};

using GraphTpcFusionPassFn = std::vector<GraphTpcFusionReplacement>(*)(
    const Device& dev,
    const std::vector<GraphTpcFusionOp>& seg_tpc_ops,
    const std::vector<GraphOpFootprint>& all_graph_ops,
    const std::vector<GraphEphemeralWindow>& ephemerals);

// Register an optional L1 Graph TPC fusion pass invoked during Graph::compile()
// immediately before Ephemeral HBM -> SRAM promotion.
void register_graph_tpc_fusion_pass(GraphTpcFusionPassFn fn) noexcept;

}  // namespace graph_pass

}  // namespace gaudirt
