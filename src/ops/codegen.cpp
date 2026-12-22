// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/codegen.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "addr_overlap.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaudirt::ops {

namespace {

using namespace detail;

constexpr uint32_t kMaxTpcTensors = kCodegenMaxTensors;
constexpr uint32_t kMaxTpcSrfs = kCodegenMaxDirectVliwSrfs;

std::atomic<uint64_t> g_next_builder_id{1};

void validate_codegen_dtype(DType dt, bool allow_fp8, const char* where) {
  switch (dt) {
    case DType::BF16:
    case DType::FP16:
    case DType::FP32:
    case DType::INT32:
    case DType::UINT8:
      return;
    case DType::FP8_143:
      if (allow_fp8) return;
      throw std::invalid_argument(std::string(where) + ": FP8_143 not supported for RowVec/scalar");
    default:
      throw std::invalid_argument(std::string(where) + ": unsupported Codegen DType");
  }
}

uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

std::string build_canonical_key(CodegenKind kind,
                                uint32_t n_in_tensors, uint32_t n_srfs,
                                const std::vector<IrInput>& inputs,
                                const std::vector<IrNode>& nodes,
                                const std::vector<IrOutput>& outputs) {
  std::ostringstream k;
  k << "cg_v5|" << static_cast<int>(kind) << "|tin=" << n_in_tensors
    << "|srf=" << n_srfs << "|in:";
  for (const auto& i : inputs) {
    k << static_cast<int>(i.dtype) << "," << static_cast<int>(i.bcast) << ","
      << i.tensor_idx << ";";
  }
  k << "|n:";
  for (const auto& n : nodes) {
    k << static_cast<int>(n.op) << "," << n.a << "," << n.b << "," << n.c << ","
      << f32_bits(n.imm) << "," << static_cast<int>(n.stage) << ","
      << (n.is_vec ? 1 : 0) << ";";
  }
  k << "|out:";
  for (const auto& o : outputs) {
    k << o.val_id << "," << static_cast<int>(o.dtype) << ","
      << (o.is_row_scalar ? 1 : 0) << ";";
  }
  return sha256_hex(k.str());
}

IrOp cast_op_for_dtype(DType dt) {
  switch (dt) {
    case DType::BF16:    return IrOp::CastBf16;
    case DType::FP16:    return IrOp::CastFp16;
    case DType::FP8_143: return IrOp::CastFp8E4m3;
    default:
      throw std::invalid_argument("Codegen::cast: unsupported target DType");
  }
}

std::vector<CodegenInputParam> build_input_params(const std::vector<IrInput>& inputs,
                                                  uint32_t expected_tensors) {
  std::vector<CodegenInputParam> params;
  params.reserve(expected_tensors);
  for (const auto& inp : inputs) {
    switch (inp.bcast) {
      case Broadcast::Full2D:
        params.push_back(CodegenInputParam{inp.dtype, CodegenInputKind::Full2D});
        break;
      case Broadcast::RowVec:
        params.push_back(CodegenInputParam{inp.dtype, CodegenInputKind::RowVec});
        break;
      case Broadcast::ColVec:
        params.push_back(CodegenInputParam{inp.dtype, CodegenInputKind::ColVec});
        break;
      case Broadcast::SplitHalf0:
        params.push_back(CodegenInputParam{inp.dtype, CodegenInputKind::SplitPair});
        break;
      case Broadcast::SplitHalf1:
        break;  // Shares physical tensor_idx with SplitHalf0
    }
  }
  if (params.size() != expected_tensors) {
    throw std::logic_error("Codegen internal error: input_params size mismatch");
  }
  return params;
}

std::vector<CodegenOutputParam> build_output_params(const std::vector<IrOutput>& outputs) {
  std::vector<CodegenOutputParam> params;
  params.reserve(outputs.size());
  for (const auto& o : outputs) {
    params.push_back(CodegenOutputParam{o.dtype, o.is_row_scalar});
  }
  return params;
}

bool addr_is_valid(const AddrRef& r) {
  return r.addr != 0ull || r.is_patched();
}

}  // namespace

// =============================================================================
// PointwiseBuilder
// =============================================================================
PointwiseBuilder::PointwiseBuilder(std::string name)
    : builder_id_(g_next_builder_id.fetch_add(1, std::memory_order_relaxed)),
      name_(std::move(name)) {}

void PointwiseBuilder::check_val(Val v) const {
  if (v.builder_id != builder_id_ || v.id >= nodes_.size()) {
    throw std::invalid_argument(
        "PointwiseBuilder: Val handle is invalid or belongs to another Builder");
  }
}

Val PointwiseBuilder::push_node(IrNode n) {
  const uint32_t id = static_cast<uint32_t>(nodes_.size());
  nodes_.push_back(n);
  return Val{builder_id_, id};
}

Val PointwiseBuilder::input(DType dtype, Broadcast bcast) {
  if (bcast == Broadcast::SplitHalf0 || bcast == Broadcast::SplitHalf1) {
    throw std::invalid_argument("Use input_split_pair() for SplitHalf inputs");
  }
  validate_codegen_dtype(dtype, bcast != Broadcast::RowVec, "PointwiseBuilder::input");
  const uint32_t tid = num_input_tensors_++;
  const uint32_t inp_idx = static_cast<uint32_t>(inputs_.size());
  inputs_.push_back(IrInput{dtype, bcast, tid});
  return push_node(IrNode{IrOp::Input, inp_idx, 0, 0, 0.0f, 0, bcast != Broadcast::RowVec});
}

std::pair<Val, Val> PointwiseBuilder::input_split_pair(DType dtype) {
  validate_codegen_dtype(dtype, true, "PointwiseBuilder::input_split_pair");
  const uint32_t tid = num_input_tensors_++;
  const uint32_t i0 = static_cast<uint32_t>(inputs_.size());
  inputs_.push_back(IrInput{dtype, Broadcast::SplitHalf0, tid});
  const uint32_t i1 = static_cast<uint32_t>(inputs_.size());
  inputs_.push_back(IrInput{dtype, Broadcast::SplitHalf1, tid});
  Val v0 = push_node(IrNode{IrOp::Input, i0, 0, 0, 0.0f, 0, true});
  Val v1 = push_node(IrNode{IrOp::Input, i1, 0, 0, 0.0f, 0, true});
  return {v0, v1};
}

Val PointwiseBuilder::scalar_f32() {
  if (num_srfs_ >= kMaxTpcSrfs) {
    throw std::invalid_argument(
        "PointwiseBuilder exceeds " + std::to_string(kMaxTpcSrfs) + " direct-VLIW SRF limit");
  }
  const uint32_t sid = num_srfs_++;
  return push_node(IrNode{IrOp::ScalarSrf, sid, 0, 0, 0.0f, 0, false});
}

Val PointwiseBuilder::constant(float v) {
  if (!std::isfinite(v)) throw std::invalid_argument("PointwiseBuilder constant must be finite");
  return push_node(IrNode{IrOp::ConstF32, 0, 0, 0, v, 0, false});
}

#define PW_UNARY(fn, op_enum)                                          \
  Val PointwiseBuilder::fn(Val a) {                                    \
    check_val(a);                                                      \
    return push_node(IrNode{IrOp::op_enum, a.id, 0, 0, 0.0f, 0,        \
                            nodes_[a.id].is_vec});                     \
  }
#define PW_BINARY(fn, op_enum)                                         \
  Val PointwiseBuilder::fn(Val a, Val b) {                             \
    check_val(a); check_val(b);                                        \
    return push_node(IrNode{IrOp::op_enum, a.id, b.id, 0, 0.0f, 0,     \
                            nodes_[a.id].is_vec || nodes_[b.id].is_vec}); \
  }

PW_BINARY(add, Add)
PW_BINARY(sub, Sub)
PW_BINARY(mul, Mul)
PW_BINARY(min, Min)
PW_BINARY(max, Max)

Val PointwiseBuilder::div(Val a, Val b) {
  check_val(a); check_val(b);
  // Hoist row-uniform reciprocal out of the inner column loop (bit-identical to a * rcp(b)).
  if (nodes_[a.id].is_vec && !nodes_[b.id].is_vec) {
    return mul(a, rcp(b));
  }
  return push_node(IrNode{IrOp::Div, a.id, b.id, 0, 0.0f, 0,
                          nodes_[a.id].is_vec || nodes_[b.id].is_vec});
}
PW_UNARY(neg, Neg)
PW_UNARY(abs, Abs)
PW_UNARY(exp, Exp)
PW_UNARY(log, Log)
PW_UNARY(rcp, Rcp)
PW_UNARY(rsqrt, Rsqrt)
PW_UNARY(sqrt, Sqrt)
PW_UNARY(sigmoid, Sigmoid)
PW_UNARY(tanh, Tanh)
PW_UNARY(silu, Silu)
PW_UNARY(gelu_tanh, GeluTanh)
PW_UNARY(gelu_erf, GeluErf)
PW_UNARY(relu, Relu)
PW_UNARY(softplus, Softplus)
PW_UNARY(sin, Sin)
PW_UNARY(cos, Cos)
PW_UNARY(pow2_ceil, Pow2Ceil)
PW_UNARY(pow2_inv, Pow2Inv)
PW_BINARY(cmp_eq, CmpEq)
PW_BINARY(cmp_ne, CmpNe)
PW_BINARY(cmp_lt, CmpLt)
PW_BINARY(cmp_le, CmpLe)
PW_BINARY(cmp_gt, CmpGt)
PW_BINARY(cmp_ge, CmpGe)

#undef PW_UNARY
#undef PW_BINARY

Val PointwiseBuilder::clamp(Val x, Val lo, Val hi) {
  check_val(x); check_val(lo); check_val(hi);
  const bool iv = nodes_[x.id].is_vec || nodes_[lo.id].is_vec || nodes_[hi.id].is_vec;
  return push_node(IrNode{IrOp::Clamp, x.id, lo.id, hi.id, 0.0f, 0, iv});
}

Val PointwiseBuilder::where(Val cond, Val x_true, Val y_false) {
  check_val(cond); check_val(x_true); check_val(y_false);
  const bool iv = nodes_[cond.id].is_vec || nodes_[x_true.id].is_vec || nodes_[y_false.id].is_vec;
  return push_node(IrNode{IrOp::Where, cond.id, x_true.id, y_false.id, 0.0f, 0, iv});
}

Val PointwiseBuilder::cast(Val a, DType target_dtype) {
  check_val(a);
  if (target_dtype == DType::FP32) return a;
  return push_node(IrNode{cast_op_for_dtype(target_dtype), a.id, 0, 0, 0.0f, 0,
                          nodes_[a.id].is_vec});
}

void PointwiseBuilder::output(Val v, DType dtype) {
  check_val(v);
  validate_codegen_dtype(dtype, true, "PointwiseBuilder::output");
  outputs_.push_back(IrOutput{v.id, dtype, false});
}

CodegenKernelSpec PointwiseBuilder::build() const {
  if (outputs_.empty()) {
    throw std::invalid_argument("PointwiseBuilder requires at least 1 output");
  }
  const uint32_t total_tensors =
      num_input_tensors_ + static_cast<uint32_t>(outputs_.size());
  if (total_tensors > kMaxTpcTensors) {
    throw std::invalid_argument("PointwiseBuilder exceeds 16 Gaudi2 TPC tensor limit");
  }

  CodegenKernelSpec spec{};
  spec.name = name_;
  spec.kind = CodegenKind::Pointwise;
  spec.canonical_hash = build_canonical_key(
      CodegenKind::Pointwise, num_input_tensors_, num_srfs_, inputs_, nodes_, outputs_);
  spec.num_inputs = num_input_tensors_;
  spec.num_outputs = static_cast<uint32_t>(outputs_.size());
  spec.num_srfs = num_srfs_;
  spec.input_params = build_input_params(inputs_, num_input_tensors_);
  spec.output_params = build_output_params(outputs_);
  spec.ir.inputs = inputs_;
  spec.ir.nodes = nodes_;
  spec.ir.outputs = outputs_;
  return spec;
}

// =============================================================================
// RowReduceBuilder
// =============================================================================
RowReduceBuilder::RowReduceBuilder(std::string name)
    : builder_id_(g_next_builder_id.fetch_add(1, std::memory_order_relaxed)),
      name_(std::move(name)) {}

void RowReduceBuilder::check_val(Val v) const {
  if (v.builder_id != builder_id_ || v.id >= nodes_.size()) {
    throw std::invalid_argument(
        "RowReduceBuilder: Val handle is invalid or belongs to another Builder");
  }
}

Val RowReduceBuilder::push_node(IrNode n) {
  const uint32_t id = static_cast<uint32_t>(nodes_.size());
  nodes_.push_back(n);
  return Val{builder_id_, id};
}

Val RowReduceBuilder::input(DType dtype, Broadcast bcast) {
  if (bcast == Broadcast::SplitHalf0 || bcast == Broadcast::SplitHalf1) {
    throw std::invalid_argument("Use input_split_pair() for SplitHalf inputs");
  }
  validate_codegen_dtype(dtype, bcast != Broadcast::RowVec, "RowReduceBuilder::input");
  const uint32_t tid = num_input_tensors_++;
  const uint32_t inp_idx = static_cast<uint32_t>(inputs_.size());
  inputs_.push_back(IrInput{dtype, bcast, tid});
  return push_node(IrNode{IrOp::Input, inp_idx, 0, 0, 0.0f, 0, bcast != Broadcast::RowVec});
}

std::pair<Val, Val> RowReduceBuilder::input_split_pair(DType dtype) {
  validate_codegen_dtype(dtype, true, "RowReduceBuilder::input_split_pair");
  const uint32_t tid = num_input_tensors_++;
  const uint32_t i0 = static_cast<uint32_t>(inputs_.size());
  inputs_.push_back(IrInput{dtype, Broadcast::SplitHalf0, tid});
  const uint32_t i1 = static_cast<uint32_t>(inputs_.size());
  inputs_.push_back(IrInput{dtype, Broadcast::SplitHalf1, tid});
  Val v0 = push_node(IrNode{IrOp::Input, i0, 0, 0, 0.0f, 0, true});
  Val v1 = push_node(IrNode{IrOp::Input, i1, 0, 0, 0.0f, 0, true});
  return {v0, v1};
}

Val RowReduceBuilder::scalar_f32() {
  if (num_srfs_ >= kMaxTpcSrfs) {
    throw std::invalid_argument(
        "RowReduceBuilder exceeds " + std::to_string(kMaxTpcSrfs) + " direct-VLIW SRF limit");
  }
  const uint32_t sid = num_srfs_++;
  return push_node(IrNode{IrOp::ScalarSrf, sid, 0, 0, 0.0f, 0, false});
}

Val RowReduceBuilder::constant(float v) {
  if (!std::isfinite(v)) throw std::invalid_argument("RowReduceBuilder constant must be finite");
  return push_node(IrNode{IrOp::ConstF32, 0, 0, 0, v, 0, false});
}

Val RowReduceBuilder::cols_f32() {
  return push_node(IrNode{IrOp::ColsF32, 0, 0, 0, 0.0f, 0, false});
}

Val RowReduceBuilder::inv_cols() {
  return push_node(IrNode{IrOp::InvColsF32, 0, 0, 0, 0.0f, 0, false});
}

#define RR_UNARY(fn, op_enum)                                          \
  Val RowReduceBuilder::fn(Val a) {                                    \
    check_val(a);                                                      \
    return push_node(IrNode{IrOp::op_enum, a.id, 0, 0, 0.0f,           \
                            nodes_[a.id].stage, nodes_[a.id].is_vec}); \
  }
#define RR_BINARY(fn, op_enum)                                         \
  Val RowReduceBuilder::fn(Val a, Val b) {                             \
    check_val(a); check_val(b);                                        \
    const uint8_t st = std::max(nodes_[a.id].stage, nodes_[b.id].stage); \
    return push_node(IrNode{IrOp::op_enum, a.id, b.id, 0, 0.0f, st,    \
                            nodes_[a.id].is_vec || nodes_[b.id].is_vec}); \
  }

RR_BINARY(add, Add)
RR_BINARY(sub, Sub)
RR_BINARY(mul, Mul)
RR_BINARY(min, Min)
RR_BINARY(max, Max)

Val RowReduceBuilder::div(Val a, Val b) {
  check_val(a); check_val(b);
  // Hoist row-uniform reciprocal out of the inner column loop (bit-identical to a * rcp(b)).
  if (nodes_[a.id].is_vec && !nodes_[b.id].is_vec) {
    return mul(a, rcp(b));
  }
  const uint8_t st = std::max(nodes_[a.id].stage, nodes_[b.id].stage);
  return push_node(IrNode{IrOp::Div, a.id, b.id, 0, 0.0f, st,
                          nodes_[a.id].is_vec || nodes_[b.id].is_vec});
}
RR_UNARY(neg, Neg)
RR_UNARY(abs, Abs)
RR_UNARY(exp, Exp)
RR_UNARY(log, Log)
RR_UNARY(rcp, Rcp)
RR_UNARY(rsqrt, Rsqrt)
RR_UNARY(sqrt, Sqrt)
RR_UNARY(sigmoid, Sigmoid)
RR_UNARY(tanh, Tanh)
RR_UNARY(silu, Silu)
RR_UNARY(gelu_tanh, GeluTanh)
RR_UNARY(gelu_erf, GeluErf)
RR_UNARY(relu, Relu)
RR_UNARY(softplus, Softplus)
RR_UNARY(sin, Sin)
RR_UNARY(cos, Cos)
RR_UNARY(pow2_ceil, Pow2Ceil)
RR_UNARY(pow2_inv, Pow2Inv)
RR_BINARY(cmp_eq, CmpEq)
RR_BINARY(cmp_ne, CmpNe)
RR_BINARY(cmp_lt, CmpLt)
RR_BINARY(cmp_le, CmpLe)
RR_BINARY(cmp_gt, CmpGt)
RR_BINARY(cmp_ge, CmpGe)

#undef RR_UNARY
#undef RR_BINARY

Val RowReduceBuilder::clamp(Val x, Val lo, Val hi) {
  check_val(x); check_val(lo); check_val(hi);
  const uint8_t st = std::max(nodes_[x.id].stage,
                              std::max(nodes_[lo.id].stage, nodes_[hi.id].stage));
  const bool iv = nodes_[x.id].is_vec || nodes_[lo.id].is_vec || nodes_[hi.id].is_vec;
  return push_node(IrNode{IrOp::Clamp, x.id, lo.id, hi.id, 0.0f, st, iv});
}

Val RowReduceBuilder::where(Val cond, Val x_true, Val y_false) {
  check_val(cond); check_val(x_true); check_val(y_false);
  const uint8_t st = std::max(nodes_[cond.id].stage,
                              std::max(nodes_[x_true.id].stage, nodes_[y_false.id].stage));
  const bool iv = nodes_[cond.id].is_vec || nodes_[x_true.id].is_vec || nodes_[y_false.id].is_vec;
  return push_node(IrNode{IrOp::Where, cond.id, x_true.id, y_false.id, 0.0f, st, iv});
}

Val RowReduceBuilder::cast(Val a, DType target_dtype) {
  check_val(a);
  if (target_dtype == DType::FP32) return a;
  return push_node(IrNode{cast_op_for_dtype(target_dtype), a.id, 0, 0, 0.0f,
                          nodes_[a.id].stage, nodes_[a.id].is_vec});
}

Val RowReduceBuilder::push_reduce(IrOp op, Val v) {
  check_val(v);
  const uint8_t src_stage = nodes_[v.id].stage;
  if (src_stage >= kCodegenMaxReduceStages) {
    throw std::invalid_argument(
        "RowReduceBuilder supports at most 2 dependent reduction stages");
  }
  return push_node(IrNode{op, v.id, 0, 0, 0.0f,
                          static_cast<uint8_t>(src_stage + 1u), /*is_vec=*/false});
}

Val RowReduceBuilder::reduce_sum(Val v)    { return push_reduce(IrOp::ReduceSum, v); }
Val RowReduceBuilder::reduce_sum_sq(Val v) { return push_reduce(IrOp::ReduceSumSq, v); }
Val RowReduceBuilder::reduce_max(Val v)    { return push_reduce(IrOp::ReduceMax, v); }
Val RowReduceBuilder::reduce_min(Val v)    { return push_reduce(IrOp::ReduceMin, v); }
Val RowReduceBuilder::reduce_absmax(Val v) { return push_reduce(IrOp::ReduceAbsMax, v); }

void RowReduceBuilder::output_2d(Val v, DType dtype) {
  check_val(v);
  validate_codegen_dtype(dtype, true, "RowReduceBuilder::output_2d");
  outputs_.push_back(IrOutput{v.id, dtype, false});
}

void RowReduceBuilder::output_row_scalar(Val v, DType dtype) {
  check_val(v);
  if (nodes_[v.id].is_vec) {
    throw std::invalid_argument(
        "RowReduceBuilder::output_row_scalar requires a row-uniform scalar Val");
  }
  if (dtype != DType::FP32 && dtype != DType::INT32 && dtype != DType::UINT8) {
    throw std::invalid_argument(
        "RowReduceBuilder::output_row_scalar requires DType::FP32, INT32, or UINT8");
  }
  outputs_.push_back(IrOutput{v.id, dtype, true});
}

CodegenKernelSpec RowReduceBuilder::build() const {
  if (outputs_.empty()) {
    throw std::invalid_argument("RowReduceBuilder requires at least 1 output");
  }
  const uint32_t total_tensors =
      num_input_tensors_ + static_cast<uint32_t>(outputs_.size());
  if (total_tensors > kMaxTpcTensors) {
    throw std::invalid_argument("RowReduceBuilder exceeds 16 Gaudi2 TPC tensor limit");
  }

  bool has_cols_source = false;
  for (const auto& o : outputs_) {
    if (!o.is_row_scalar) {
      has_cols_source = true;
      break;
    }
  }
  if (!has_cols_source) {
    for (const auto& inp : inputs_) {
      if (inp.bcast == Broadcast::Full2D || inp.bcast == Broadcast::ColVec ||
          inp.bcast == Broadcast::SplitHalf0) {
        has_cols_source = true;
        break;
      }
    }
  }
  if (!has_cols_source) {
    throw std::invalid_argument("RowReduceBuilder requires at least one 2D/ColVec input");
  }

  CodegenKernelSpec spec{};
  spec.name = name_;
  spec.kind = CodegenKind::RowReduce;
  spec.canonical_hash = build_canonical_key(
      CodegenKind::RowReduce, num_input_tensors_, num_srfs_, inputs_, nodes_, outputs_);
  spec.num_inputs = num_input_tensors_;
  spec.num_outputs = static_cast<uint32_t>(outputs_.size());
  spec.num_srfs = num_srfs_;
  spec.input_params = build_input_params(inputs_, num_input_tensors_);
  spec.output_params = build_output_params(outputs_);
  spec.ir.inputs = inputs_;
  spec.ir.nodes = nodes_;
  spec.ir.outputs = outputs_;
  return spec;
}

CodegenBoundTensors resolve_codegen_tensors(
    const CodegenKernelSpec& spec,
    const std::vector<AddrRef>& inputs,
    const std::vector<AddrRef>& outputs,
    uint32_t rows,
    uint32_t cols) {
  constexpr uint64_t kMaxDim =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (rows == 0u || static_cast<uint64_t>(rows) > kMaxDim ||
      cols == 0u || static_cast<uint64_t>(cols) > kMaxDim) {
    throw std::invalid_argument("resolve_codegen_tensors: rows/cols must be in [1, INT32_MAX]");
  }
  if (spec.input_params.size() != spec.num_inputs ||
      spec.output_params.size() != spec.num_outputs) {
    throw std::invalid_argument(
        "resolve_codegen_tensors: CodegenKernelSpec is missing input_params/output_params metadata");
  }
  if (inputs.size() != spec.num_inputs || outputs.size() != spec.num_outputs) {
    throw std::invalid_argument(
        "resolve_codegen_tensors: input/output address count mismatch with CodegenKernelSpec");
  }

  CodegenBoundTensors res{};
  res.inputs.reserve(inputs.size());
  res.outputs.reserve(outputs.size());
  std::vector<uint64_t> in_spans;
  std::vector<uint64_t> out_spans;
  in_spans.reserve(inputs.size());
  out_spans.reserve(outputs.size());

  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!addr_is_valid(inputs[i])) {
      throw std::invalid_argument("resolve_codegen_tensors: null input device address");
    }
    const auto& p = spec.input_params[i];
    const uint64_t esz = static_cast<uint64_t>(dtype_size(p.dtype));
    CodegenTensorBinding b{};
    b.addr = inputs[i];
    b.dtype = p.dtype;
    b.access = Access::Read;
    uint64_t span = 0ull;
    switch (p.kind) {
      case CodegenInputKind::Full2D:
        b.ndims = 2u;
        b.dims = {cols, rows, 1u, 1u, 1u};
        span = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * esz;
        break;
      case CodegenInputKind::RowVec:
        b.ndims = 2u;
        b.dims = {1u, rows, 1u, 1u, 1u};
        span = static_cast<uint64_t>(rows) * esz;
        break;
      case CodegenInputKind::ColVec:
        b.ndims = 1u;
        b.dims = {cols, 1u, 1u, 1u, 1u};
        span = static_cast<uint64_t>(cols) * esz;
        break;
      case CodegenInputKind::SplitPair: {
        const uint64_t wide_cols = static_cast<uint64_t>(cols) * 2ull;
        if (wide_cols > kMaxDim) {
          throw std::invalid_argument(
              "resolve_codegen_tensors: 2 * cols exceeds INT32_MAX for SplitPair input");
        }
        b.ndims = 2u;
        b.dims = {static_cast<uint32_t>(wide_cols), rows, 1u, 1u, 1u};
        span = static_cast<uint64_t>(rows) * wide_cols * esz;
        break;
      }
      default:
        throw std::invalid_argument("resolve_codegen_tensors: unknown CodegenInputKind");
    }
    res.inputs.push_back(b);
    in_spans.push_back(span);
  }

  for (size_t o = 0; o < outputs.size(); ++o) {
    if (!addr_is_valid(outputs[o])) {
      throw std::invalid_argument("resolve_codegen_tensors: null output device address");
    }
    const auto& p = spec.output_params[o];
    const uint64_t esz = static_cast<uint64_t>(dtype_size(p.dtype));
    CodegenTensorBinding b{};
    b.addr = outputs[o];
    b.dtype = p.dtype;
    b.ndims = 2u;
    uint64_t span = 0ull;
    if (p.is_row_scalar) {
      b.dims = {1u, rows, 1u, 1u, 1u};
      span = static_cast<uint64_t>(rows) * esz;
    } else {
      b.dims = {cols, rows, 1u, 1u, 1u};
      span = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * esz;
    }

    // Reject any overlap between two outputs (WAW race across cores).
    for (size_t prev = 0; prev < o; ++prev) {
      if (detail::same_domain_ranges_overlap(outputs[o], span, outputs[prev], out_spans[prev])) {
        throw std::invalid_argument(
            "resolve_codegen_tensors: output buffers must not overlap each other");
      }
    }

    // In-place ReadWrite is safe ONLY when a 2D output aliases a Full2D input
    // with identical start address, byte span, and element size.
    Access out_access = Access::Write;
    for (size_t i = 0; i < inputs.size(); ++i) {
      bool exact_same = false;
      if (!detail::same_domain_ranges_overlap(outputs[o], span, inputs[i], in_spans[i], &exact_same)) {
        continue;
      }
      const auto& ip = spec.input_params[i];
      const bool safe_inplace =
          exact_same &&
          !p.is_row_scalar &&
          ip.kind == CodegenInputKind::Full2D &&
          dtype_size(ip.dtype) == dtype_size(p.dtype);
      if (!safe_inplace) {
        throw std::invalid_argument(
            "resolve_codegen_tensors: unsafe output/input aliasing "
            "(broadcast, SplitPair, row-scalar, mismatched element size, or partial overlap)");
      }
      out_access = Access::ReadWrite;
    }

    b.access = out_access;
    res.outputs.push_back(b);
    out_spans.push_back(span);
  }

  return res;
}

}  // namespace gaudirt::ops
