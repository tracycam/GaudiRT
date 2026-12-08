// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gaudirt/types.hpp"

namespace gaudirt::ops {

// Pure-host TPC-C Fusion Codegen for Gaudi2 24xTPC (zero Device / SCAL deps).
// Supports two composable vector templates in FP32 VRF (128-wide bfloat128 / 2x float64):
//   1. PointwiseBuilder: arbitrary N-in / M-out elementwise DAG with Full2D,
//      RowVec [rows], ColVec [cols], and SplitHalf [rows, 2*cols] broadcast.
//   2. RowReduceBuilder: 1- or 2-stage row reduction (Sum, SumSq, Max, AbsMax)
//      fused with arbitrary pointwise epilogues and 2D + per-row scalar outputs.

enum class Broadcast : uint8_t {
  Full2D = 0,      // TPC TensorDesc {cols, rows} (row-major [rows, cols])
  RowVec = 1,      // TPC TensorDesc {1, rows} (row-major [rows, 1]) broadcast across cols
  ColVec = 2,      // TPC TensorDesc {cols} (row-major [cols]) broadcast across rows
  SplitHalf0 = 3,  // TPC TensorDesc {2*cols, rows} reading first half [0 .. cols)
  SplitHalf1 = 4,  // TPC TensorDesc {2*cols, rows} reading second half [cols .. 2*cols)
};

enum class CodegenKind : uint8_t {
  Pointwise = 0,
  RowReduce = 1,
};

// Lightweight SSA value handle inside a PointwiseBuilder or RowReduceBuilder.
struct Val {
  uint32_t id = 0;
};

// Pure-host compiled specification returned by PointwiseBuilder::build() or
// RowReduceBuilder::build(). Pass directly to KernelCache::compile_or_get().
struct CodegenKernelSpec {
  std::string name;
  CodegenKind kind = CodegenKind::Pointwise;
  std::string canonical_hash;  // SHA-256 of canonical IR + template version
  std::string source;          // Self-contained Gaudi2 TPC-C source code
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  uint32_t num_srfs = 0;
};

namespace detail {

enum class IrOp : uint8_t {
  Input = 0,
  ScalarSrf,
  ConstF32,
  ColsF32,
  InvColsF32,
  Add,
  Sub,
  Mul,
  Div,
  Neg,
  Abs,
  Min,
  Max,
  Clamp,
  Exp,
  Rcp,
  Rsqrt,
  Sqrt,
  Sigmoid,
  Tanh,
  Silu,
  GeluTanh,
  GeluErf,
  Relu,
  ReduceSum,
  ReduceSumSq,
  ReduceMax,
  ReduceAbsMax,
};

struct IrInput {
  DType dtype = DType::BF16;
  Broadcast bcast = Broadcast::Full2D;
  uint32_t tensor_idx = 0;  // Shared between SplitHalf0 and SplitHalf1
};

struct IrOutput {
  uint32_t val_id = 0;
  DType dtype = DType::BF16;
  bool is_row_scalar = false;
};

struct IrNode {
  IrOp op = IrOp::ConstF32;
  uint32_t a = 0;
  uint32_t b = 0;
  uint32_t c = 0;
  float imm = 0.0f;
  uint8_t stage = 0;   // 0 = pre-reduce, 1 = post-stage1, 2 = post-stage2
  bool is_vec = false; // true = varies across cols; false = uniform across row
};

}  // namespace detail

class PointwiseBuilder {
 public:
  explicit PointwiseBuilder(std::string name);

  Val input(DType dtype, Broadcast bcast = Broadcast::Full2D);
  // Declare a [rows, 2*cols] split-half input tensor; returns {half0, half1}.
  std::pair<Val, Val> input_split_pair(DType dtype);

  // Declare a float32 SRF scalar argument (fixed or PatchSlot hot-patchable).
  Val scalar_f32();
  Val constant(float v);

  Val add(Val a, Val b);
  Val sub(Val a, Val b);
  Val mul(Val a, Val b);
  Val div(Val a, Val b);
  Val neg(Val a);
  Val abs(Val a);
  Val min(Val a, Val b);
  Val max(Val a, Val b);
  Val clamp(Val x, Val lo, Val hi);
  Val exp(Val a);
  Val rcp(Val a);
  Val rsqrt(Val a);
  Val sqrt(Val a);
  Val sigmoid(Val a);
  Val tanh(Val a);
  Val silu(Val a);
  Val gelu_tanh(Val a);
  Val gelu_erf(Val a);
  Val relu(Val a);

  void output(Val v, DType dtype);

  CodegenKernelSpec build() const;

 private:
  Val push_node(detail::IrNode n);
  void check_val(Val v) const;

  std::string name_;
  uint32_t num_input_tensors_ = 0;
  uint32_t num_srfs_ = 0;
  std::vector<detail::IrInput> inputs_;
  std::vector<detail::IrNode> nodes_;
  std::vector<detail::IrOutput> outputs_;
};

class RowReduceBuilder {
 public:
  explicit RowReduceBuilder(std::string name);

  Val input(DType dtype, Broadcast bcast = Broadcast::Full2D);
  std::pair<Val, Val> input_split_pair(DType dtype);

  Val scalar_f32();
  Val constant(float v);
  Val cols_f32();
  Val inv_cols();

  Val add(Val a, Val b);
  Val sub(Val a, Val b);
  Val mul(Val a, Val b);
  Val div(Val a, Val b);
  Val neg(Val a);
  Val abs(Val a);
  Val min(Val a, Val b);
  Val max(Val a, Val b);
  Val clamp(Val x, Val lo, Val hi);
  Val exp(Val a);
  Val rcp(Val a);
  Val rsqrt(Val a);
  Val sqrt(Val a);
  Val sigmoid(Val a);
  Val tanh(Val a);
  Val silu(Val a);
  Val gelu_tanh(Val a);
  Val gelu_erf(Val a);
  Val relu(Val a);

  // Row reductions (auto-assigned to Stage 1 or Stage 2 by SSA dataflow):
  //   - Tail lanes >= cols are strictly masked (0 for Sum/SumSq/AbsMax, -Inf for Max).
  Val reduce_sum(Val v);
  Val reduce_sum_sq(Val v);
  Val reduce_max(Val v);
  Val reduce_absmax(Val v);

  void output_2d(Val v, DType dtype);
  // Per-row scalar output stored as FP32 tensor with shape {1, rows}.
  void output_row_scalar(Val v, DType dtype = DType::FP32);

  CodegenKernelSpec build() const;

 private:
  Val push_node(detail::IrNode n);
  Val push_reduce(detail::IrOp op, Val v);
  void check_val(Val v) const;

  std::string name_;
  uint32_t num_input_tensors_ = 0;
  uint32_t num_srfs_ = 0;
  std::vector<detail::IrInput> inputs_;
  std::vector<detail::IrNode> nodes_;
  std::vector<detail::IrOutput> outputs_;
};

}  // namespace gaudirt::ops
