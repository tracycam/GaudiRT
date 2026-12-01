// SPDX-License-Identifier: Apache-2.0
#include "eager_ops.hpp"

#include "bridge_internal.hpp"
#include "conv_ops.hpp"
#include "sdpa_ops.hpp"
#include "bucket_program.hpp"
#include "cold_recipe.hpp"
#include "eager_copy.hpp"
#include "eager_index.hpp"
#include "fx_node.hpp"
#include "fx_op_lowering.hpp"
#include "graph_builder.hpp"
#include "layout_copy.hpp"
#include "temporaries.hpp"
#include "gaudirt/common/sha256.hpp"

#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/SymIntArrayRef.h>
#include <perf_lib_layer_params.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gaudirt::generic {
using namespace runtime;

namespace {

std::vector<uint64_t> to_syn_dims(const at::Tensor& tensor) {
  if (tensor.dim() == 0) return {1};
  std::vector<uint64_t> dims(tensor.dim());
  for (int64_t d = 0; d < tensor.dim(); ++d) {
    dims[d] = static_cast<uint64_t>(tensor.size(tensor.dim() - 1 - d));
  }
  return dims;
}

std::string format_dims_key(const std::vector<uint64_t>& dims) {
  std::string out;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i) out += "x";
    out += std::to_string(dims[i]);
  }
  return out;
}

template <typename BuildFn>
void launch_cold_recipe(const std::string& prefix, const std::string& raw_signature,
                        std::vector<at::Tensor> inputs,
                        const std::vector<at::Tensor>& outputs, BuildFn&& build_fn) {
  auto ctx = current();
  auto stream = ctx->stream();
  std::vector<std::pair<uint64_t, uint64_t>> regions;
  regions.reserve(inputs.size() + outputs.size());
  for (const auto& out : outputs) {
    TORCH_CHECK(out.device().type() == c10::kPrivateUse1 &&
                out.device().index() == ctx->device_index && out.is_contiguous(),
                "GaudiRT: cold recipe outputs must be contiguous on the active device");
    const auto addr = address_of(out, *ctx);
    TORCH_CHECK(addr % BlockCachingAllocator::kAlignment == 0,
                "GaudiRT: cold recipe outputs must be aligned");
    regions.emplace_back(addr, out.nbytes());
  }
  for (auto& input : inputs) {
    TORCH_CHECK(input.device().type() == c10::kPrivateUse1 &&
                input.device().index() == ctx->device_index,
                "GaudiRT: cold recipe inputs must reside on the active device");
    auto addr = address_of(input, *ctx);
    const bool overlaps = std::any_of(regions.begin(), regions.end(), [&](const auto& region) {
      return addr < region.first + region.second && region.first < addr + input.nbytes();
    });
    if (!input.is_contiguous() || addr % BlockCachingAllocator::kAlignment != 0 || overlaps) {
      auto staged = at::empty(input.sizes(), input.options());
      copy(staged, input, true);
      input = std::move(staged);
      addr = address_of(input, *ctx);
    }
    regions.emplace_back(addr, input.nbytes());
  }

  const std::string key = sha_recipe_key((prefix + "_").c_str(), raw_signature);
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &get_or_compile_cold_recipe(*ctx, key, inputs.size() + outputs.size(),
                                         [&](SynapseGraphBuilder& builder) {
                                           std::vector<synTensor> syn_inputs;
                                           std::vector<synTensor> syn_outputs;
                                           syn_inputs.reserve(inputs.size());
                                           syn_outputs.reserve(outputs.size());
                                           int ext_idx = 0;
                                           for (const auto& t : inputs) {
                                             syn_inputs.push_back(builder.tensor(
                                                 cast_type(t.scalar_type()).syn, to_syn_dims(t), ext_idx++));
                                           }
                                           for (const auto& t : outputs) {
                                             syn_outputs.push_back(builder.tensor(
                                                 cast_type(t.scalar_type()).syn, to_syn_dims(t), ext_idx++));
                                           }
                                           build_fn(builder, syn_inputs, syn_outputs);
                                         });
  }
  std::vector<uint64_t> addrs;
  addrs.reserve(inputs.size() + outputs.size());
  for (const auto& t : inputs) addrs.push_back(address_of(t, *ctx));
  for (const auto& t : outputs) addrs.push_back(address_of(t, *ctx));
  launch_cold_recipe_addrs(*ctx, stream, *recipe, addrs, prefix.c_str());
}

template <typename BuildFn>
void launch_dynamic_1d_cold_recipe(const std::string& prefix, const std::string& raw_signature,
                                   std::vector<at::Tensor> inputs,
                                   const std::vector<bool>& input_dynamic,
                                   const std::vector<at::Tensor>& outputs,
                                   uint64_t max_count, uint64_t actual_count,
                                   BuildFn&& build_fn) {
  TORCH_CHECK(inputs.size() == input_dynamic.size(),
              "GaudiRT: dynamic cold recipe input mask mismatch");
  TORCH_CHECK(actual_count > 0 && actual_count <= max_count,
              "GaudiRT: dynamic cold recipe actual count out of bounds");
  auto ctx = current();
  auto stream = ctx->stream();
  std::vector<std::pair<uint64_t, uint64_t>> regions;
  regions.reserve(inputs.size() + outputs.size());
  for (const auto& out : outputs) {
    TORCH_CHECK(out.device().type() == c10::kPrivateUse1 &&
                out.device().index() == ctx->device_index && out.is_contiguous(),
                "GaudiRT: dynamic cold recipe outputs must be contiguous on the active device");
    TORCH_CHECK(static_cast<uint64_t>(out.numel()) == actual_count,
                "GaudiRT: dynamic cold recipe output size mismatch");
    const auto addr = address_of(out, *ctx);
    TORCH_CHECK(addr % BlockCachingAllocator::kAlignment == 0,
                "GaudiRT: dynamic cold recipe outputs must be aligned");
    regions.emplace_back(addr, out.nbytes());
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto& input = inputs[i];
    TORCH_CHECK(input.device().type() == c10::kPrivateUse1 &&
                input.device().index() == ctx->device_index,
                "GaudiRT: dynamic cold recipe inputs must reside on the active device");
    TORCH_CHECK(static_cast<uint64_t>(input.numel()) == (input_dynamic[i] ? actual_count : 1ULL),
                "GaudiRT: dynamic cold recipe input size mismatch");
    auto addr = address_of(input, *ctx);
    const bool overlaps = std::any_of(regions.begin(), regions.end(), [&](const auto& region) {
      return addr < region.first + region.second && region.first < addr + input.nbytes();
    });
    if (!input.is_contiguous() || addr % BlockCachingAllocator::kAlignment != 0 || overlaps) {
      auto staged = at::empty(input.sizes(), input.options());
      copy(staged, input, true);
      input = std::move(staged);
      addr = address_of(input, *ctx);
    }
    regions.emplace_back(addr, input.nbytes());
  }

  const auto digest = common::sha256_bytes(
      reinterpret_cast<const uint8_t*>(raw_signature.data()), raw_signature.size());
  const std::string key = prefix + "_" + digest;

  std::lock_guard lock(ctx->cold_mutex);
  ColdRecipe* recipe_ptr = nullptr;
  auto found = ctx->cold_recipes.find(key);
  if (found != ctx->cold_recipes.end()) {
    recipe_ptr = found->second.get();
  } else {
    auto recipe = std::make_unique<ColdRecipe>(inputs.size() + outputs.size());
    {
      SynapseGraphBuilder builder("d" + digest.substr(0, 12), *recipe);
      std::vector<synTensor> syn_inputs;
      std::vector<synTensor> syn_outputs;
      syn_inputs.reserve(inputs.size());
      syn_outputs.reserve(outputs.size());
      int ext_idx = 0;
      for (size_t i = 0; i < inputs.size(); ++i) {
        const auto syn_t = cast_type(inputs[i].scalar_type()).syn;
        if (input_dynamic[i]) {
          syn_inputs.push_back(
              builder.tensor(syn_t, {max_count}, ext_idx++, -1, 0, true, {1ULL}));
        } else {
          syn_inputs.push_back(builder.tensor(syn_t, {1ULL}, ext_idx++));
        }
      }
      for (const auto& out : outputs) {
        syn_outputs.push_back(builder.tensor(cast_type(out.scalar_type()).syn, {max_count},
                                             ext_idx++, -1, 0, true, {1ULL}));
      }
      build_fn(builder, syn_inputs, syn_outputs);
      builder.compile(ctx->cache, key);
    }
    auto [it, inserted] = ctx->cold_recipes.emplace(key, std::move(recipe));
    TORCH_CHECK(inserted, "GaudiRT: duplicate dynamic cold recipe");
    recipe_ptr = it->second.get();
  }

  auto bindings = recipe_ptr->tensors;
  size_t idx = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    bindings[idx].pTensorAddress = address_of(inputs[i], *ctx);
    ctx->allocator.record_stream(bindings[idx].pTensorAddress, stream);
    if (input_dynamic[i]) bindings[idx].tensorSize[0] = actual_count;
    ++idx;
  }
  for (const auto& out : outputs) {
    bindings[idx].pTensorAddress = address_of(out, *ctx);
    ctx->allocator.record_stream(bindings[idx].pTensorAddress, stream);
    bindings[idx].tensorSize[0] = actual_count;
    ++idx;
  }
  std::unique_ptr<TemporaryDevice> workspace;
  if (recipe_ptr->workspace) {
    workspace = std::make_unique<TemporaryDevice>(*ctx, recipe_ptr->workspace);
  }
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                        workspace ? workspace->address : 0, recipe_ptr->recipe, 0) == synSuccess,
              "GaudiRT: dynamic cold recipe launch failed");
}

at::Tensor align_device_operand(const at::Tensor& tensor, const at::Tensor& peer,
                                at::ScalarType dtype) {
  if (tensor.device().is_cpu() && tensor.dim() == 0) {
    auto scalar = at::empty({}, peer.options().dtype(dtype));
    fill(scalar, tensor.item());
    return scalar;
  }
  TORCH_CHECK(tensor.device() == peer.device() && tensor.device().type() == c10::kPrivateUse1,
              "GaudiRT: binary operation requires same-device PrivateUse1 tensors");
  return tensor.scalar_type() == dtype ? tensor : tensor.to(dtype);
}

at::Tensor scalar_to_device(const at::Tensor& peer, const at::Scalar& scalar,
                            at::ScalarType dtype) {
  auto out = at::empty({}, peer.options().dtype(dtype));
  if (dtype == at::kInt && scalar.isIntegral(false)) {
    const auto bits = static_cast<uint32_t>(scalar.toLong());
    fill(out, at::Scalar(std::bit_cast<int32_t>(bits)));
  } else {
    fill(out, scalar);
  }
  return out;
}

void emit_binary_1d_dynamic(SynapseGraphBuilder& builder, FxOp op, synTensor lhs, synTensor rhs,
                            synTensor output, at::ScalarType in_dtype, uint64_t max_count,
                            bool l_dyn, bool r_dyn) {
  const auto type = cast_type(in_dtype);
  if (op == FxOp::add) {
    builder.node(NodeSpec{"add_fwd_" + std::string(type.name), {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::sub) {
    if (in_dtype == at::kLong) {
      auto minus_one = emit_constant(builder, at::kLong, {1ULL}, 0.f, -1, true);
      auto neg_rhs = r_dyn ? builder.tensor(syn_type_int64, {max_count}, -1, -1, 0, true, {1ULL})
                           : builder.tensor(syn_type_int64, {1ULL}, -1);
      builder.node(NodeSpec{"mult_fwd_i64", {rhs, minus_one}, {neg_rhs}, {}});
      builder.node(NodeSpec{"add_fwd_i64", {lhs, neg_rhs}, {output}, {}});
      return;
    }
    builder.node(NodeSpec{"sub_fwd_" + std::string(type.name), {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::mul) {
    builder.node(NodeSpec{"mult_fwd_" + std::string(type.name), {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::div) {
    if (in_dtype == at::kBFloat16) {
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      auto cast_1d = [&](synTensor t, bool is_dyn) -> synTensor {
        auto res = is_dyn ? builder.tensor(syn_type_float, {max_count}, -1, -1, 0, true, {1ULL})
                          : builder.tensor(syn_type_float, {1ULL}, -1);
        builder.node(NodeSpec{"cast_bf16_to_f32", {t}, {res}, cast});
        return res;
      };
      auto nl = cast_1d(lhs, l_dyn);
      auto nr = cast_1d(rhs, r_dyn);
      auto q = builder.tensor(syn_type_float, {max_count}, -1, -1, 0, true, {1ULL});
      builder.node(NodeSpec{"div_fwd_f32", {nl, nr}, {q}, {}});
      builder.node(NodeSpec{"cast_f32_to_bf16", {q}, {output}, cast});
      return;
    }
    builder.node(NodeSpec{"div_fwd_f32", {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::minimum || op == FxOp::maximum) {
    const std::string base = op == FxOp::minimum ? "min_fwd_" : "max_fwd_";
    builder.node(NodeSpec{base + type.name, {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::logical_and || (op == FxOp::bitwise_and && in_dtype == at::kBool)) {
    builder.node(NodeSpec{"and_fwd_u8", {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::logical_or || (op == FxOp::bitwise_or && in_dtype == at::kBool)) {
    builder.node(NodeSpec{"or_fwd_u8", {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::bitwise_and) {
    builder.node(NodeSpec{"bitwise_and_fwd_i32", {lhs, rhs}, {output}, {}});
    return;
  }
  if (op == FxOp::bitwise_or) {
    builder.node(NodeSpec{"bitwise_or_fwd_i32", {lhs, rhs}, {output}, {}});
    return;
  }
  if (in_dtype == at::kLong && (op == FxOp::eq || op == FxOp::ne) && !(l_dyn && r_dyn)) {
    // Synapse ComplexGUID equal_fwd_i64 rejects mixed {dynamic} vs {1} static operands.
    auto lt1 = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
    auto lt2 = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
    builder.node(NodeSpec{"less_fwd_i64", {lhs, rhs}, {lt1}, {}});
    builder.node(NodeSpec{"less_fwd_i64", {rhs, lhs}, {lt2}, {}});
    if (op == FxOp::ne) {
      builder.node(NodeSpec{"or_fwd_u8", {lt1, lt2}, {output}, {}});
    } else {
      auto ne_u8 = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
      builder.node(NodeSpec{"or_fwd_u8", {lt1, lt2}, {ne_u8}, {}});
      builder.node(NodeSpec{"not_fwd_u8", {ne_u8}, {output}, {}});
    }
    return;
  }
  if (op == FxOp::ne) {
    auto eq_u8 = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
    builder.node(NodeSpec{"equal_fwd_" + std::string(type.name), {lhs, rhs}, {eq_u8}, {}});
    builder.node(NodeSpec{"not_fwd_u8", {eq_u8}, {output}, {}});
    return;
  }
  if (in_dtype == at::kLong) {
    if (op == FxOp::gt) {
      builder.node(NodeSpec{"less_fwd_i64", {rhs, lhs}, {output}, {}});
      return;
    }
    if (op == FxOp::le) {
      builder.node(NodeSpec{"greater_equal_fwd_i64", {rhs, lhs}, {output}, {}});
      return;
    }
  }
  const char* prefix = op == FxOp::eq   ? "equal_fwd_"
                       : op == FxOp::lt ? "less_fwd_"
                       : op == FxOp::le ? "less_equal_fwd_"
                       : op == FxOp::gt ? "greater_fwd_"
                                        : "greater_equal_fwd_";
  builder.node(NodeSpec{std::string(prefix) + type.name, {lhs, rhs}, {output}, {}});
}

at::Tensor binary_ewise_op(const at::Tensor& a, const at::Tensor& b, FxOp op,
                           bool true_div = false) {
  const auto& dev_peer = a.device().type() == c10::kPrivateUse1 ? a : b;
  TORCH_CHECK(dev_peer.device().type() == c10::kPrivateUse1,
              "GaudiRT: binary operation requires at least one PrivateUse1 tensor");
  at::ScalarType dtype = at::result_type(a, b);
  if (true_div && c10::isIntegralType(dtype, true)) dtype = at::kFloat;
  if (op == FxOp::logical_and || op == FxOp::logical_or) dtype = at::kBool;
  if (dtype == at::kBool && (op == FxOp::minimum || op == FxOp::maximum)) {
    op = (op == FxOp::minimum) ? FxOp::logical_and : FxOp::logical_or;
  }

  auto left = align_device_operand(a, dev_peer, dtype);
  auto right = align_device_operand(b, dev_peer, dtype);
  const auto inferred = at::infer_size(left.sizes(), right.sizes());
  const std::vector<int64_t> shape(inferred.begin(), inferred.end());
  const bool is_cmp = (op == FxOp::eq || op == FxOp::ne || op == FxOp::lt ||
                       op == FxOp::le || op == FxOp::gt || op == FxOp::ge);
  const auto out_dtype = is_cmp ? at::kBool : dtype;
  if (left.dim() > 5 || right.dim() > 5) {
    auto empty_out = at::empty(shape, dev_peer.options().dtype(out_dtype));
    if (!empty_out.numel()) return empty_out;
    auto ensure_contig = [](at::Tensor t) -> at::Tensor {
      if (t.is_contiguous()) return t;
      auto staged = at::empty(t.sizes(), t.options());
      copy(staged, t, true);
      return staged;
    };
    left = ensure_contig(std::move(left));
    right = ensure_contig(std::move(right));
    const size_t nd = shape.size();
    std::vector<int64_t> l_pad(nd, 1), r_pad(nd, 1);
    for (int64_t i = 0; i < left.dim(); ++i)
      l_pad[nd - static_cast<size_t>(left.dim()) + static_cast<size_t>(i)] = left.size(i);
    for (int64_t i = 0; i < right.dim(); ++i)
      r_pad[nd - static_cast<size_t>(right.dim()) + static_cast<size_t>(i)] = right.size(i);
    std::vector<int64_t> l_col, r_col;
    for (size_t i = 0; i < nd; ++i) {
      if (shape[i] == 1) continue;
      const bool l_bcast = (l_pad[i] == 1);
      const bool r_bcast = (r_pad[i] == 1);
      if (!l_col.empty() && (l_col.back() == 1) == l_bcast && (r_col.back() == 1) == r_bcast) {
        l_col.back() *= l_pad[i];
        r_col.back() *= r_pad[i];
      } else {
        l_col.push_back(l_pad[i]);
        r_col.push_back(r_pad[i]);
      }
    }
    if (l_col.empty()) {
      l_col.push_back(1);
      r_col.push_back(1);
    }
    TORCH_CHECK(l_col.size() <= 5,
                "GaudiRT: binary operation broadcast rank exceeds 5 after coalescing");
    return binary_ewise_op(left.view(l_col), right.view(r_col), op, true_div).view(shape);
  }
  auto out = at::empty(shape, dev_peer.options().dtype(out_dtype));
  if (!out.numel()) return out;

  if (dtype == at::kLong && (op == FxOp::minimum || op == FxOp::maximum)) {
    return gaudirt::generic::where(
        compare(left, right, op == FxOp::minimum ? "less" : "greater"), left, right);
  }
  if (op == FxOp::bitwise_and || op == FxOp::bitwise_or) {
    TORCH_CHECK(dtype == at::kInt || dtype == at::kBool,
                "GaudiRT: bitwise op supports Int32 or Bool tensors");
    if (dtype == at::kBool) {
      op = (op == FxOp::bitwise_and) ? FxOp::logical_and : FxOp::logical_or;
    }
  }

  const uint64_t count = static_cast<uint64_t>(out.numel());
  const bool left_same = (left.sizes() == out.sizes());
  const bool right_same = (right.sizes() == out.sizes());
  if (count <= (1ULL << 30) && (left_same || left.numel() == 1) &&
      (right_same || right.numel() == 1)) {
    const uint64_t max_count = std::max<uint64_t>(65536ULL, std::bit_ceil(count));
    const bool l_dyn = left_same || (count == 1 && !right_same);
    const bool r_dyn = right_same;
    auto make_flat = [&](at::Tensor t, bool is_dyn) -> at::Tensor {
      const int64_t flat_len = is_dyn ? static_cast<int64_t>(count) : 1LL;
      if (!t.is_contiguous()) {
        auto staged = at::empty(t.sizes(), t.options());
        copy(staged, t, true);
        t = std::move(staged);
      }
      return t.view({flat_len});
    };
    auto flat_left = make_flat(std::move(left), l_dyn);
    auto flat_right = make_flat(std::move(right), r_dyn);
    auto flat_out = out.view({static_cast<int64_t>(count)});
    std::ostringstream sig;
    sig << "bin_v2:" << static_cast<int>(op) << ":" << cast_type(dtype).name << ":"
        << max_count << ":" << (l_dyn ? 'd' : '1') << ":" << (r_dyn ? 'd' : '1');
    launch_dynamic_1d_cold_recipe(
        "cold_bin", sig.str(), {std::move(flat_left), std::move(flat_right)}, {l_dyn, r_dyn},
        {flat_out}, max_count, count,
        [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
            const std::vector<synTensor>& out_t) {
          emit_binary_1d_dynamic(builder, op, in[0], in[1], out_t[0], dtype,
                                 max_count, l_dyn, r_dyn);
        });
    return out;
  }

  const auto l_syn = to_syn_dims(left);
  const auto r_syn = to_syn_dims(right);
  const auto o_syn = to_syn_dims(out);
  std::ostringstream sig;
  sig << "bin_v1:" << static_cast<int>(op) << ":" << cast_type(dtype).name << ":"
      << format_dims_key(l_syn) << ":" << format_dims_key(r_syn) << ":"
      << format_dims_key(o_syn);
  launch_cold_recipe(
      "cold_bin", sig.str(), {left, right}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_binary_pointwise(builder, op, in[0], in[1], out_t[0], dtype, l_syn, r_syn, o_syn);
      });
  return out;
}

}  // namespace

at::Tensor cat(const at::ITensorListRef& tensors, int64_t axis) {
  TORCH_CHECK(!tensors.empty(), "GaudiRT: cat requires at least one tensor");
  std::vector<at::Tensor> all;
  for (const auto& tensor : tensors) all.push_back(tensor);
  const at::Tensor* reference = &all.front();
  for (const auto& tensor : all)
    if (!(tensor.dim() == 1 && tensor.size(0) == 0)) { reference = &tensor; break; }
  TORCH_CHECK(reference->dim() > 0, "GaudiRT: cat requires tensors of rank >= 1");
  axis = at::maybe_wrap_dim(axis, reference->dim());
  auto dtype = reference->scalar_type();
  for (const auto& tensor : all) dtype = c10::promoteTypes(dtype, tensor.scalar_type());
  cast_type(dtype);
  std::vector<int64_t> sizes(reference->sizes().begin(), reference->sizes().end());
  sizes[axis] = 0;
  std::vector<at::Tensor> active;
  for (const auto& tensor : all) {
    TORCH_CHECK(tensor.device() == reference->device() &&
                tensor.device().type() == c10::kPrivateUse1,
                "GaudiRT: cat requires same-device tensors");
    if (tensor.dim() == 1 && tensor.size(0) == 0 && reference->dim() != 1) continue;
    TORCH_CHECK(tensor.dim() == reference->dim(), "GaudiRT: cat rank mismatch");
    for (int64_t dim = 0; dim < tensor.dim(); ++dim)
      TORCH_CHECK(dim == axis || tensor.size(dim) == sizes[dim], "GaudiRT: cat size mismatch");
    TORCH_CHECK(tensor.size(axis) <= std::numeric_limits<int64_t>::max() - sizes[axis],
                "GaudiRT: cat size overflow");
    sizes[axis] += tensor.size(axis);
    if (tensor.numel()) active.push_back(tensor.scalar_type() == dtype ? tensor : tensor.to(dtype));
  }
  if (reference->dim() > 5) {
    auto empty_res = at::empty(sizes, reference->options().dtype(dtype));
    if (!empty_res.numel()) return empty_res;
    int64_t outer = 1, inner = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= sizes[d];
    for (int64_t d = axis + 1; d < static_cast<int64_t>(sizes.size()); ++d) inner *= sizes[d];
    std::vector<at::Tensor> flat_active;
    flat_active.reserve(active.size());
    for (auto& t : active) {
      if (!t.is_contiguous()) {
        auto staged = at::empty(t.sizes(), t.options());
        copy(staged, t, true);
        t = std::move(staged);
      }
      flat_active.push_back(t.view({outer, t.size(axis), inner}));
    }
    return gaudirt::generic::cat(flat_active, 1).view(sizes);
  }
  auto result = at::empty(sizes, reference->options().dtype(dtype));
  if (!result.numel()) return result;
  TORCH_CHECK(!active.empty(), "GaudiRT: cat has no nonempty inputs");
  if (active.size() == 1) {
    copy(result, active.front(), true);
    return result;
  }
  // Outermost-dimension concatenation (axis == 0) is a sequence of copies into
  // disjoint row-contiguous output ranges. Keeping it on the compute stream avoids
  // shape-specific graphs for varying batch/metadata lengths and handles strided inputs.
  if (axis == 0) {
    int64_t offset = 0;
    for (const auto& tensor : active) {
      const int64_t len = tensor.size(0);
      auto slice = result.narrow(0, offset, len);
      copy(slice, tensor, true);
      offset += len;
    }
    return result;
  }
  std::ostringstream sig;
  sig << "cat_v1:" << cast_type(dtype).name << ":" << axis;
  for (const auto& t : active) sig << ";" << format_dims_key(to_syn_dims(t));
  launch_cold_recipe(
      "cold_cat", sig.str(), std::move(active), {result},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        synConcatenateParams params{static_cast<unsigned>(result.dim() - axis - 1)};
        builder.node(NodeSpec{"concat", std::vector<synTensor>(in.begin(), in.end()),
                              {out_t[0]}, params});
      });
  return result;
}

at::Tensor& cat_out(const at::ITensorListRef& tensors, int64_t axis, at::Tensor& out) {
  auto value = gaudirt::generic::cat(tensors, axis);
  TORCH_CHECK(out.sizes() == value.sizes() && out.scalar_type() == value.scalar_type(),
              "GaudiRT: cat out must already have the expected shape and dtype");
  return copy(out, value, true);
}

ColdRecipe& range_recipe(Context& ctx, uint32_t count, at::ScalarType dtype, bool wide) {
  const auto type = cast_type(dtype);
  const std::string key = "cold_range_v3_" + std::string(type.name) + "_" + std::to_string(count) +
                          (wide ? "_wide" : "_narrow");
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  auto recipe = std::make_unique<ColdRecipe>(3);
  {
    SynapseGraphBuilder builder(key, *recipe);
    auto start = builder.tensor(syn_type_int32, {1}, 0);
    auto step = builder.tensor(syn_type_int32, {1}, 1);
    auto out = builder.tensor(type.syn, {count}, 2);
    auto idx_i32 = builder.tensor(syn_type_int32, {count}, -1);
    ns_RangeKernel::Params params{};
    params.start.i = 0;
    params.limit.i = count;
    params.delta.i = 1;
    builder.node(NodeSpec{"range_i32", {}, {idx_i32}, params});
    ns_CastKernel::ParamsV3 cast{};
    cast.round_mode = CAST_ROUND_ZERO;
    if (wide) {
      auto idx_i64 = builder.tensor(syn_type_int64, {count}, -1);
      auto start_i64 = builder.tensor(syn_type_int64, {1}, -1);
      auto step_i64 = builder.tensor(syn_type_int64, {1}, -1);
      auto prod_i64 = builder.tensor(syn_type_int64, {count}, -1);
      auto sum_i64 = dtype == at::kInt ? builder.tensor(syn_type_int64, {count}, -1) : out;
      builder.node(NodeSpec{"cast_i32_to_i64", {idx_i32}, {idx_i64}, cast});
      builder.node(NodeSpec{"cast_i32_to_i64", {start}, {start_i64}, cast});
      builder.node(NodeSpec{"cast_i32_to_i64", {step}, {step_i64}, cast});
      builder.node(NodeSpec{"mult_fwd_i64", {idx_i64, step_i64}, {prod_i64}, {}});
      builder.node(NodeSpec{"add_fwd_i64", {prod_i64, start_i64}, {sum_i64}, {}});
      if (dtype == at::kInt) builder.node(NodeSpec{"cast_i64_to_i32", {sum_i64}, {out}, cast});
    } else {
      auto prod_i32 = builder.tensor(syn_type_int32, {count}, -1);
      auto sum_i32 = dtype == at::kLong ? builder.tensor(syn_type_int32, {count}, -1) : out;
      builder.node(NodeSpec{"mult_fwd_i32", {idx_i32, step}, {prod_i32}, {}});
      builder.node(NodeSpec{"add_fwd_i32", {prod_i32, start}, {sum_i32}, {}});
      if (dtype == at::kLong) builder.node(NodeSpec{"cast_i32_to_i64", {sum_i32}, {out}, cast});
    }
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT: duplicate cold range recipe");
  return *it->second;
}

ColdRecipe& range64_recipe(Context& ctx, uint32_t count, at::ScalarType dtype) {
  const auto type = cast_type(dtype);
  const std::string key = "cold_range64_v1_" + std::string(type.name) + "_" + std::to_string(count);
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  auto recipe = std::make_unique<ColdRecipe>(3);
  {
    SynapseGraphBuilder builder(key, *recipe);
    auto start = builder.tensor(syn_type_int64, {1}, 0);
    auto step = builder.tensor(syn_type_int64, {1}, 1);
    auto out = builder.tensor(type.syn, {count}, 2);
    auto idx_i32 = builder.tensor(syn_type_int32, {count}, -1);
    auto idx_i64 = builder.tensor(syn_type_int64, {count}, -1);
    auto prod_i64 = builder.tensor(syn_type_int64, {count}, -1);
    auto sum_i64 = dtype == at::kInt ? builder.tensor(syn_type_int64, {count}, -1) : out;
    ns_RangeKernel::Params params{};
    params.start.i = 0;
    params.limit.i = count;
    params.delta.i = 1;
    builder.node(NodeSpec{"range_i32", {}, {idx_i32}, params});
    ns_CastKernel::ParamsV3 cast{};
    cast.round_mode = CAST_ROUND_ZERO;
    builder.node(NodeSpec{"cast_i32_to_i64", {idx_i32}, {idx_i64}, cast});
    builder.node(NodeSpec{"mult_fwd_i64", {idx_i64, step}, {prod_i64}, {}});
    builder.node(NodeSpec{"add_fwd_i64", {prod_i64, start}, {sum_i64}, {}});
    if (dtype == at::kInt) builder.node(NodeSpec{"cast_i64_to_i32", {sum_i64}, {out}, cast});
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT: duplicate wide-parameter range recipe");
  return *it->second;
}

at::Tensor& arange_out(const at::Scalar& start_value, const at::Scalar& end_value,
                       const at::Scalar& step_value, at::Tensor& out);

at::Tensor& arange_dyadic_out(const at::Scalar& start_value, const at::Scalar& end_value,
                              const at::Scalar& step_value, at::Tensor& out) {
  TORCH_CHECK(out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16,
              "GaudiRT: noninteger arange parameters require a floating output");
  const double start = start_value.toDouble(), end = end_value.toDouble(), step = step_value.toDouble();
  TORCH_CHECK(std::isfinite(start) && std::isfinite(end) && std::isfinite(step) && step != 0 &&
              !(start == 0.0 && std::signbit(start)), "GaudiRT: unsupported floating arange bounds");
  TORCH_CHECK((step > 0 && start <= end) || (step < 0 && start >= end),
              "GaudiRT: arange bounds and step are inconsistent");
  const double count_double = std::ceil((end - start) / step);
  TORCH_CHECK(std::isfinite(count_double) && count_double >= 0 && count_double <= (1 << 24),
              "GaudiRT: arange is too large");
  const int64_t count = static_cast<int64_t>(count_double);
  const std::array<int64_t, 1> shape{count};
  const int64_t exact_limit = 1 << 24;
  int scale_shift = -1;
  int64_t scaled_start = 0, scaled_step = 0;
  for (int shift = 0; shift <= 16; ++shift) {
    const double a = std::ldexp(start, shift), s = std::ldexp(step, shift);
    if (!std::isfinite(a) || !std::isfinite(s) || std::trunc(a) != a || std::trunc(s) != s ||
        std::abs(a) > exact_limit || std::abs(s) > exact_limit) continue;
    const auto ai = static_cast<int64_t>(a), si = static_cast<int64_t>(s);
    const __int128 offset = static_cast<__int128>(count - 1) * si;
    const __int128 last = static_cast<__int128>(ai) + offset;
    if (offset < -exact_limit || offset > exact_limit || last < -exact_limit || last > exact_limit) continue;
    scale_shift = shift;
    scaled_start = ai;
    scaled_step = si;
    break;
  }
  TORCH_CHECK(!count || scale_shift >= 0, "GaudiRT: floating arange exceeds the verified dyadic range");
  if (out.sizes() != at::IntArrayRef(shape)) {
    TORCH_CHECK(out.numel() == 0, "GaudiRT: nonempty arange out has the wrong shape");
    auto replacement = at::empty(shape, out.options());
    set_storage(out, replacement.storage(), 0, shape, {});
  }
  if (!count) return out;
  auto integral = at::empty(shape, out.options().dtype(at::kInt));
  const int64_t scaled_end = scaled_start + count * scaled_step;
  arange_out(at::Scalar(scaled_start), at::Scalar(scaled_end), at::Scalar(scaled_step), integral);
  auto values = integral.to(at::kFloat);
  auto scale = at::empty({}, out.options().dtype(at::kFloat));
  fill(scale, at::Scalar(std::ldexp(1.0, -scale_shift)));
  auto result = binary_ewise_op(values, scale, FxOp::mul);
  return copy(out, result, true);
}

at::Tensor& arange_out(const at::Scalar& start_value, const at::Scalar& end_value,
                       const at::Scalar& step_value, at::Tensor& out) {
  if (!start_value.isIntegral(false) || !end_value.isIntegral(false) || !step_value.isIntegral(false))
    return arange_dyadic_out(start_value, end_value, step_value, out);
  TORCH_CHECK(out.scalar_type() == at::kInt || out.scalar_type() == at::kLong ||
              out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16,
              "GaudiRT: arange dtype is not implemented");
  const int64_t start = start_value.toLong(), end = end_value.toLong(), step = step_value.toLong();
  TORCH_CHECK(step != 0, "GaudiRT: arange step must be nonzero");
  TORCH_CHECK((step > 0 && start <= end) || (step < 0 && start >= end),
              "GaudiRT: arange bounds and step are inconsistent");
  const __int128 distance = step > 0 ? static_cast<__int128>(end) - start :
                                       static_cast<__int128>(start) - end;
  const __int128 magnitude = step > 0 ? static_cast<__int128>(step) : -static_cast<__int128>(step);
  __int128 count128 = distance / magnitude + (distance % magnitude != 0);
  if (out.scalar_type() == at::kLong) {
    const __int128 difference = static_cast<__int128>(end) - start;
    const __int128 sum = difference + step;
    const __int128 adjusted = sum - (step > 0 ? 1 : -1);
    TORCH_CHECK(difference >= INT64_MIN && difference <= INT64_MAX &&
                sum >= INT64_MIN && sum <= INT64_MAX &&
                adjusted >= INT64_MIN && adjusted <= INT64_MAX,
                "GaudiRT: arange int64 size calculation exceeds the supported range");
  }
  if (out.scalar_type() == at::kInt) {
    // PyTorch computes the INT32 output size from FP64 scalar bounds.
    const double count_double = std::ceil((static_cast<double>(end) - static_cast<double>(start)) /
                                          static_cast<double>(step));
    TORCH_CHECK(count_double >= 0.0 && count_double <= (1 << 24), "GaudiRT: arange is too large");
    count128 = static_cast<int64_t>(count_double);
  }
  TORCH_CHECK(count128 <= (1 << 24), "GaudiRT: arange is too large");
  const int64_t count = static_cast<int64_t>(count128);
  const __int128 last_offset = count ? static_cast<__int128>(count - 1) * step : 0;
  const __int128 last_value = static_cast<__int128>(start) + last_offset;
  const bool wide = last_offset < INT32_MIN || last_offset > INT32_MAX ||
                    last_value < INT32_MIN || last_value > INT32_MAX;
  const bool wide_parameters = start < INT32_MIN || start > INT32_MAX ||
                               step < INT32_MIN || step > INT32_MAX;
  const bool floating = out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16;
  if (floating && count) {
    const int64_t exact_limit = 1 << 24;
    const auto in_exact_range = [exact_limit](__int128 value) {
      return value >= -exact_limit && value <= exact_limit;
    };
    TORCH_CHECK(in_exact_range(start) && in_exact_range(step) &&
                in_exact_range(last_offset) && in_exact_range(last_value),
                "GaudiRT: floating arange exceeds the verified exact integer range");
  }
  const std::array<int64_t, 1> shape{count};
  if (out.sizes() != at::IntArrayRef(shape)) {
    TORCH_CHECK(out.numel() == 0, "GaudiRT: nonempty arange out has the wrong shape");
    auto replacement = at::empty(shape, out.options());
    set_storage(out, replacement.storage(), 0, shape, {});
  }
  if (!count) return out;
  if (floating) {
    auto integral = at::empty(shape, out.options().dtype(at::kInt));
    arange_out(start_value, end_value, step_value, integral);
    return copy(out, integral, true);
  }
  at::assert_no_internal_overlap(out);
  auto ctx = current();
  const auto target = address_of(out, *ctx);
  std::lock_guard lock(ctx->cold_mutex);
  auto& recipe = wide_parameters ? range64_recipe(*ctx, count, out.scalar_type()) :
                                   range_recipe(*ctx, count, out.scalar_type(), wide);
  auto stream = ctx->stream();
  ctx->allocator.record_stream(target, stream);
  TemporaryDevice scalars(*ctx, 512);
  TemporaryHost host(*ctx, 512);
  if (wide_parameters) {
    std::memcpy(host.address, &start, sizeof(start));
    std::memcpy(static_cast<uint8_t*>(host.address) + 256, &step, sizeof(step));
  } else {
    const int32_t start32 = start, step32 = step;
    std::memcpy(host.address, &start32, sizeof(start32));
    std::memcpy(static_cast<uint8_t*>(host.address) + 256, &step32, sizeof(step32));
  }
  auto h2d = ctx->device.h2d_stream();
  ctx->allocator.record_stream(scalars.address, h2d);
  auto& reusable = ctx->streams.state(active_stream_id).h2d_reusable;
  reusable.record_and_wait(stream, h2d);
  ctx->pinned.copy_h2d(scalars.address, host.address, 512, h2d, true);
  auto& ready = ctx->streams.state(active_stream_id).h2d_ready;
  ready.record_and_wait(h2d, stream);
  std::unique_ptr<TemporaryDevice> output, workspace;
  if (!out.is_contiguous() || target % BlockCachingAllocator::kAlignment)
    output = std::make_unique<TemporaryDevice>(*ctx, out.nbytes());
  if (recipe.workspace) workspace = std::make_unique<TemporaryDevice>(*ctx, recipe.workspace);
  auto bindings = recipe.tensors;
  bindings[0].pTensorAddress = scalars.address;
  bindings[1].pTensorAddress = scalars.address + 256;
  bindings[2].pTensorAddress = output ? output->address : target;
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                        workspace ? workspace->address : 0, recipe.recipe, 0) == synSuccess,
              "GaudiRT: arange launch failed");
  if (output) {
    const Layout layout(out);
    dma_copy(target, &layout, output->address, nullptr, 0, count, out.element_size(),
             stream, DRAM_TO_DRAM);
  }
  return out;
}

at::Tensor& arange_end_out(const at::Scalar& end, at::Tensor& out) {
  return arange_out(at::Scalar(0), end, at::Scalar(1), out);
}

at::Tensor pointwise(std::vector<at::Tensor> inputs, const std::vector<int64_t>& shape,
                     at::ScalarType output_type, const std::string& op,
                     const std::vector<synDataType>& types) {
  auto result = at::empty(shape, inputs[0].options().dtype(output_type));
  if (!result.numel()) return result;
  const auto count = static_cast<uint64_t>(result.numel());
  TORCH_CHECK(count <= UINT32_MAX, "GaudiRT: pointwise tensor is too large");
  TORCH_CHECK(types.size() == inputs.size() + 1, "GaudiRT: pointwise type count mismatch");
  std::vector<at::Tensor> flat_inputs;
  flat_inputs.reserve(inputs.size());
  for (auto& input : inputs) {
    auto expanded = input.expand(shape);
    if (!expanded.is_contiguous()) {
      auto staged = at::empty(shape, input.options());
      copy(staged, expanded, true);
      expanded = std::move(staged);
    }
    flat_inputs.push_back(expanded.view({static_cast<int64_t>(count)}));
  }
  if (count <= (1ULL << 30)) {
    const uint64_t max_count = std::max<uint64_t>(65536ULL, std::bit_ceil(count));
    std::ostringstream sig;
    sig << "pw_v2:" << op << ":" << max_count;
    for (auto type : types) sig << ":" << static_cast<int>(type);
    std::vector<bool> input_dynamic(flat_inputs.size(), true);
    launch_dynamic_1d_cold_recipe(
        "cold_pw", sig.str(), std::move(flat_inputs), input_dynamic,
        {result.view({static_cast<int64_t>(count)})}, max_count, count,
        [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
            const std::vector<synTensor>& out_t) {
          if (op.rfind("not_equal_fwd_", 0) == 0) {
            auto eq_u8 = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
            builder.node(NodeSpec{"equal_fwd_" + op.substr(std::strlen("not_equal_fwd_")),
                                  std::vector<synTensor>(in.begin(), in.end()), {eq_u8}, {}});
            builder.node(NodeSpec{"not_fwd_u8", {eq_u8}, {out_t[0]}, {}});
          } else {
            builder.node(
                NodeSpec{op, std::vector<synTensor>(in.begin(), in.end()), {out_t[0]}, {}});
          }
        });
    return result;
  }
  std::ostringstream sig;
  sig << "pw_v1:" << op << ":" << count;
  for (auto type : types) sig << ":" << static_cast<int>(type);
  launch_cold_recipe(
      "cold_pw", sig.str(), std::move(flat_inputs), {result.view({static_cast<int64_t>(count)})},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        if (op.rfind("not_equal_fwd_", 0) == 0) {
          auto eq_u8 = builder.tensor(syn_type_uint8, {count}, -1);
          builder.node(NodeSpec{"equal_fwd_" + op.substr(std::strlen("not_equal_fwd_")),
                                std::vector<synTensor>(in.begin(), in.end()), {eq_u8}, {}});
          builder.node(NodeSpec{"not_fwd_u8", {eq_u8}, {out_t[0]}, {}});
        } else {
          builder.node(NodeSpec{op, std::vector<synTensor>(in.begin(), in.end()), {out_t[0]}, {}});
        }
      });
  return result;
}

at::Tensor compare(const at::Tensor& a, const at::Tensor& b, const char* op) {
  TORCH_CHECK(a.device() == b.device() && a.device().type() == c10::kPrivateUse1,
              "GaudiRT: comparison requires same-device tensors");
  const FxOp fx_op = [&]() {
    if (std::strcmp(op, "equal") == 0) return FxOp::eq;
    if (std::strcmp(op, "not_equal") == 0) return FxOp::ne;
    if (std::strcmp(op, "less") == 0) return FxOp::lt;
    if (std::strcmp(op, "less_equal") == 0) return FxOp::le;
    if (std::strcmp(op, "greater") == 0) return FxOp::gt;
    if (std::strcmp(op, "greater_equal") == 0) return FxOp::ge;
    TORCH_CHECK(false, "GaudiRT: unknown compare op ", op);
    return FxOp::eq;
  }();
  return binary_ewise_op(a, b, fx_op);
}

at::Tensor compare_scalar(const at::Tensor& a, const at::Scalar& scalar, const char* op) {
  const auto dtype = at::result_type(a, scalar);
  auto input = a.scalar_type() == dtype ? a : a.to(dtype);
  return compare(input, scalar_to_device(input, scalar, dtype), op);
}

#define GAUDIRT_COMPARE(name, guid) \
  at::Tensor name##_tensor(const at::Tensor& a, const at::Tensor& b) { return compare(a, b, guid); } \
  at::Tensor name##_scalar(const at::Tensor& a, const at::Scalar& b) { return compare_scalar(a, b, guid); }
GAUDIRT_COMPARE(eq, "equal")
GAUDIRT_COMPARE(ne, "not_equal")
GAUDIRT_COMPARE(lt, "less")
GAUDIRT_COMPARE(le, "less_equal")
GAUDIRT_COMPARE(gt, "greater")
GAUDIRT_COMPARE(ge, "greater_equal")
#undef GAUDIRT_COMPARE

namespace {

bool is_unit_alpha(const at::Scalar& alpha) {
  return alpha.isIntegral(false) ? (alpha.toLong() == 1) : (alpha.toDouble() == 1.0);
}

at::Scalar multiply_scalars(const at::Scalar& lhs, const at::Scalar& rhs, at::ScalarType dtype) {
  if (is_unit_alpha(rhs)) return lhs;
  if (dtype == at::kInt || dtype == at::kLong) {
    return at::Scalar(lhs.toLong() * rhs.toLong());
  }
  return at::Scalar(lhs.toDouble() * rhs.toDouble());
}

at::Tensor scale_for_alpha(const at::Tensor& tensor, const at::Scalar& alpha) {
  if (is_unit_alpha(alpha)) return tensor;
  const auto dtype = at::result_type(tensor, alpha);
  auto operand = tensor.scalar_type() == dtype ? tensor : tensor.to(dtype);
  return binary_ewise_op(operand, scalar_to_device(operand, alpha, dtype), FxOp::mul);
}

}  // namespace

at::Tensor subtract_scalar(const at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha);

at::Tensor subtract(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  if (a.device().type() == c10::kPrivateUse1 && b.device().is_cpu() && b.dim() == 0)
    return subtract_scalar(a, b.item(), alpha);
  if (b.device().type() == c10::kPrivateUse1 && a.device().is_cpu() && a.dim() == 0) {
    return gaudirt::generic::subtract(scalar_to_device(b, a.item(), at::result_type(a, b)), b, alpha);
  }
  TORCH_CHECK(a.device() == b.device() && a.device().type() == c10::kPrivateUse1,
              "GaudiRT: subtraction requires same-device tensors");
  auto rhs = scale_for_alpha(b, alpha);
  const auto dtype = at::result_type(a, rhs);
  TORCH_CHECK(dtype == at::kInt || dtype == at::kLong || dtype == at::kFloat || dtype == at::kBFloat16,
              "GaudiRT: subtraction dtype is not supported");
  return binary_ewise_op(a, rhs, FxOp::sub);
}

at::Tensor subtract_scalar(const at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha) {
  const auto dtype = c10::promoteTypes(at::result_type(a, b), at::result_type(a, alpha));
  auto left = a.scalar_type() == dtype ? a : a.to(dtype);
  const auto scaled_b = multiply_scalars(b, alpha, dtype);
  return gaudirt::generic::subtract(left, scalar_to_device(left, scaled_b, dtype), at::Scalar(1));
}

at::Tensor& subtract_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  auto value = gaudirt::generic::subtract(a, b, alpha);
  TORCH_CHECK(out.device() == value.device() && out.scalar_type() == value.scalar_type() &&
              out.sizes() == value.sizes(), "GaudiRT: subtraction output geometry or dtype mismatch");
  return copy(out, value, true);
}

at::Tensor& subtract_scalar_out(const at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha,
                                at::Tensor& out) {
  auto value = subtract_scalar(a, b, alpha);
  TORCH_CHECK(out.device() == value.device() && out.scalar_type() == value.scalar_type() &&
              out.sizes() == value.sizes(), "GaudiRT: subtraction output geometry or dtype mismatch");
  return copy(out, value, true);
}

at::Tensor add_scalar(const at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha);

at::Tensor add(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  if (a.device().type() == c10::kPrivateUse1 && b.device().is_cpu() && b.dim() == 0)
    return add_scalar(a, b.item(), alpha);
  if (b.device().type() == c10::kPrivateUse1 && a.device().is_cpu() && a.dim() == 0) {
    return gaudirt::generic::add(scalar_to_device(b, a.item(), at::result_type(a, b)), b, alpha);
  }
  TORCH_CHECK(a.device() == b.device() && a.device().type() == c10::kPrivateUse1,
              "GaudiRT: addition requires same-device tensors");
  auto rhs = scale_for_alpha(b, alpha);
  const auto dtype = at::result_type(a, rhs);
  TORCH_CHECK(dtype == at::kInt || dtype == at::kLong || dtype == at::kFloat || dtype == at::kBFloat16,
              "GaudiRT: addition dtype is not supported");
  return binary_ewise_op(a, rhs, FxOp::add);
}

at::Tensor add_scalar(const at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha) {
  const auto dtype = c10::promoteTypes(at::result_type(a, b), at::result_type(a, alpha));
  auto left = a.scalar_type() == dtype ? a : a.to(dtype);
  const auto scaled_b = multiply_scalars(b, alpha, dtype);
  return gaudirt::generic::add(left, scalar_to_device(left, scaled_b, dtype), at::Scalar(1));
}

at::Tensor& add_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  auto value = gaudirt::generic::add(a, b, alpha);
  TORCH_CHECK(out.device() == value.device() && out.scalar_type() == value.scalar_type() &&
              out.sizes() == value.sizes(), "GaudiRT: addition output geometry or dtype mismatch");
  return copy(out, value, true);
}

at::Tensor& add_scalar_out(const at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha,
                           at::Tensor& out) {
  auto value = add_scalar(a, b, alpha);
  TORCH_CHECK(out.device() == value.device() && out.scalar_type() == value.scalar_type() &&
              out.sizes() == value.sizes(), "GaudiRT: addition output geometry or dtype mismatch");
  return copy(out, value, true);
}

at::Tensor where(const at::Tensor& condition, const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(condition.scalar_type() == at::kBool && condition.device() == a.device() &&
              a.device() == b.device() && a.device().type() == c10::kPrivateUse1,
              "GaudiRT: where requires a boolean condition and same-device values");
  TORCH_CHECK(condition.dim() <= 5 && a.dim() <= 5 && b.dim() <= 5,
              "GaudiRT: where requires tensors of rank <= 5");
  const auto dtype = at::result_type(a, b);
  auto left = a.scalar_type() == dtype ? a : a.to(dtype);
  auto right = b.scalar_type() == dtype ? b : b.to(dtype);
  cast_type(dtype);
  const auto first = at::infer_size(left.sizes(), right.sizes());
  const auto inferred = at::infer_size(first, condition.sizes());
  const std::vector<int64_t> shape(inferred.begin(), inferred.end());
  auto out = at::empty(shape, left.options());
  if (!out.numel()) return out;
  const auto c_syn = to_syn_dims(condition);
  const auto l_syn = to_syn_dims(left);
  const auto r_syn = to_syn_dims(right);
  const auto o_syn = to_syn_dims(out);
  std::ostringstream sig;
  sig << "where_v1:" << cast_type(dtype).name << ":" << format_dims_key(c_syn) << ":"
      << format_dims_key(l_syn) << ":" << format_dims_key(r_syn) << ":"
      << format_dims_key(o_syn);
  launch_cold_recipe(
      "cold_where", sig.str(), {condition, left, right}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_where(builder, in[0], in[1], in[2], out_t[0], dtype, c_syn, l_syn, r_syn, o_syn);
      });
  return out;
}

namespace {

at::Tensor& copy_inplace(at::Tensor& self, const at::Tensor& value) {
  TORCH_CHECK(self.device() == value.device() && self.sizes() == value.sizes(),
              "GaudiRT: in-place or out tensor geometry mismatch");
  if (value.scalar_type() == self.scalar_type()) return copy(self, value, true);
  return copy(self, value.to(self.scalar_type()), true);
}

at::Tensor unary_ewise_op(const at::Tensor& self, FxUnaryOp op_kind,
                          float alpha = 0.f, float beta = 0.f) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: unary op requires PrivateUse1 tensor");
  if (self.dim() > 5) {
    if (!self.numel()) return at::empty(self.sizes(), self.options());
    at::Tensor flat = self;
    if (!flat.is_contiguous()) {
      auto staged = at::empty(flat.sizes(), flat.options());
      copy(staged, flat, true);
      flat = std::move(staged);
    }
    return unary_ewise_op(flat.view({flat.numel()}), op_kind, alpha, beta).view(self.sizes());
  }
  const bool fp_only = op_kind != FxUnaryOp::neg && op_kind != FxUnaryOp::abs &&
                       op_kind != FxUnaryOp::clamp;
  at::Tensor work = self;
  if (fp_only && self.scalar_type() != at::kBFloat16 && self.scalar_type() != at::kFloat) {
    work = self.to(at::kFloat);
  }
  if (!work.numel()) return at::empty(work.sizes(), work.options());

  if (work.scalar_type() == at::kInt || work.scalar_type() == at::kLong) {
    if (op_kind == FxUnaryOp::neg) {
      auto zero = at::empty({}, work.options());
      zero_(zero);
      return gaudirt::generic::subtract(zero, work, 1);
    }
    if (op_kind == FxUnaryOp::abs) {
      auto zero = at::empty({}, work.options());
      zero_(zero);
      auto negated = gaudirt::generic::subtract(zero, work, 1);
      return gaudirt::generic::where(compare(work, zero, "less"), negated, work);
    }
  }

  TORCH_CHECK(work.scalar_type() == at::kBFloat16 || work.scalar_type() == at::kFloat,
              "GaudiRT: unary op supports BF16/FP32 tensors");
  auto out = at::empty(work.sizes(), work.options());
  const auto syn_dims = to_syn_dims(work);
  const auto op_code = static_cast<int32_t>(op_kind);
  std::ostringstream sig;
  sig << "unary_v1:" << op_code << ":" << std::bit_cast<uint32_t>(alpha) << ":"
      << std::bit_cast<uint32_t>(beta) << ":" << cast_type(work.scalar_type()).name << ":"
      << format_dims_key(syn_dims);
  launch_cold_recipe(
      "cold_unary", sig.str(), {work}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_ewise_unary(builder, in[0], out_t[0], work.scalar_type(), syn_dims, op_code, alpha, beta);
      });
  return out;
}

at::Tensor softmax_impl(const at::Tensor& self, int64_t dim, bool is_log,
                        std::optional<at::ScalarType> dtype) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1 && self.dim() <= 5,
              "GaudiRT: softmax requires PrivateUse1 tensor of rank <= 5");
  auto work = dtype ? self.to(*dtype) : self;
  TORCH_CHECK(work.scalar_type() == at::kBFloat16 || work.scalar_type() == at::kFloat,
              "GaudiRT: softmax requires BF16 or FP32 tensor");
  if (work.dim() == 0) {
    auto out = at::empty({}, work.options());
    fill(out, at::Scalar(is_log ? 0.0 : 1.0));
    return out;
  }
  dim = at::maybe_wrap_dim(dim, work.dim());
  auto out = at::empty(work.sizes(), work.options());
  if (!out.numel()) return out;
  const auto syn_dims = to_syn_dims(work);
  std::ostringstream sig;
  sig << "softmax_v1:" << (is_log ? 1 : 0) << ":" << cast_type(work.scalar_type()).name
      << ":" << dim << ":" << format_dims_key(syn_dims);
  launch_cold_recipe(
      "cold_smax", sig.str(), {work}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_softmax(builder, is_log, in[0], out_t[0], work.scalar_type(), syn_dims, dim);
      });
  return out;
}

at::Tensor reduce_dims_impl(const at::Tensor& self, FxOp op,
                            at::OptionalIntArrayRef dims_opt, bool keepdim,
                            std::optional<at::ScalarType> out_dtype) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: reduction requires PrivateUse1 tensor");
  at::ScalarType compute_dtype = out_dtype.value_or(self.scalar_type());
  if (op == FxOp::sum_dim && compute_dtype == at::kBool) compute_dtype = at::kInt;
  if (op == FxOp::sum_dim && !out_dtype && self.scalar_type() == at::kBool) compute_dtype = at::kInt;
  if (op == FxOp::amax_dim && compute_dtype == at::kInt) compute_dtype = at::kFloat;
  if (op == FxOp::mean_dim) {
    TORCH_CHECK(c10::isFloatingType(compute_dtype), "GaudiRT: mean requires floating dtype");
  }
  at::Tensor cur = self.scalar_type() == compute_dtype ? self : self.to(compute_dtype);
  if (cur.dim() == 0) {
    if (out_dtype && *out_dtype != cur.scalar_type()) return cur.to(*out_dtype);
    return cur.clone();
  }

  std::vector<int64_t> dims;
  if (!dims_opt.has_value() || dims_opt->empty()) {
    dims.resize(cur.dim());
    std::iota(dims.begin(), dims.end(), 0);
  } else {
    for (int64_t d : *dims_opt) {
      int64_t w = at::maybe_wrap_dim(d, cur.dim());
      TORCH_CHECK(std::find(dims.begin(), dims.end(), w) == dims.end(),
                  "GaudiRT: duplicate dim in reduction");
      dims.push_back(w);
    }
  }
  std::sort(dims.rbegin(), dims.rend());

  for (int64_t d : dims) {
    std::vector<int64_t> out_sizes(cur.sizes().begin(), cur.sizes().end());
    if (keepdim) {
      out_sizes[d] = 1;
    } else {
      out_sizes.erase(out_sizes.begin() + d);
    }
    const bool scalar_out = out_sizes.empty();
    std::vector<int64_t> alloc_sizes = scalar_out ? std::vector<int64_t>{1} : out_sizes;
    if (cur.dim() > 5) {
      if (!cur.numel()) {
        TORCH_CHECK(op == FxOp::sum_dim && cur.size(d) == 0,
                    "GaudiRT: mean/amax cannot reduce zero-length dimension");
        auto out = at::empty(alloc_sizes, cur.options());
        zero_(out);
        cur = scalar_out ? out.view(at::IntArrayRef{}) : out;
        continue;
      }
      if (!cur.is_contiguous()) {
        auto staged = at::empty(cur.sizes(), cur.options());
        copy(staged, cur, true);
        cur = std::move(staged);
      }
      int64_t outer = 1, inner = 1;
      for (int64_t i = 0; i < d; ++i) outer *= cur.size(i);
      for (int64_t i = d + 1; i < cur.dim(); ++i) inner *= cur.size(i);
      const int64_t dim_arr[1] = {1};
      auto reduced = reduce_dims_impl(cur.view({outer, cur.size(d), inner}), op,
                                      at::IntArrayRef(dim_arr, 1), false, std::nullopt);
      cur = scalar_out ? reduced.view(at::IntArrayRef{}) : reduced.view(out_sizes);
      continue;
    }
    auto out = at::empty(alloc_sizes, cur.options());
    if (!cur.numel()) {
      TORCH_CHECK(op == FxOp::sum_dim && cur.size(d) == 0,
                  "GaudiRT: mean/amax cannot reduce zero-length dimension");
      zero_(out);
      cur = scalar_out ? out.view(at::IntArrayRef{}) : out;
      continue;
    }
    const auto in_syn = to_syn_dims(cur);
    const auto out_syn = to_syn_dims(out);
    std::ostringstream sig;
    sig << "red_v1:" << static_cast<int>(op) << ":" << cast_type(cur.scalar_type()).name
        << ":" << d << ":" << (keepdim ? 1 : 0) << ":" << format_dims_key(in_syn)
        << ":" << format_dims_key(out_syn);
    launch_cold_recipe(
        "cold_red", sig.str(), {cur}, {out},
        [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
            const std::vector<synTensor>& out_t) {
          emit_reduction(builder, op, in[0], out_t[0], cur.scalar_type(),
                         in_syn, out_syn, d, keepdim);
        });
    cur = scalar_out ? out.view(at::IntArrayRef{}) : out;
  }
  const at::ScalarType final_dtype = out_dtype.value_or(
      (op == FxOp::sum_dim && self.scalar_type() == at::kBool) ? at::kLong : self.scalar_type());
  if (cur.scalar_type() != final_dtype) cur = cur.to(final_dtype);
  return cur;
}

}  // namespace

at::Tensor rms_norm(const at::Tensor& input, const at::Tensor& weight, double epsilon,
                   double weight_offset) {
  const float eps = static_cast<float>(epsilon);
  const float offset = static_cast<float>(weight_offset);
  TORCH_CHECK(std::isfinite(epsilon) && std::isfinite(eps) && eps > 0 &&
              std::isfinite(weight_offset) && std::isfinite(offset),
              "GaudiRT: RMSNorm epsilon must be positive finite and weight_offset finite");
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 && weight.device() == input.device() &&
              input.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
              "GaudiRT: RMSNorm requires same-device PrivateUse1 BF16 tensors");
  TORCH_CHECK(input.dim() >= 2 && input.dim() <= 5 && weight.dim() == 1 &&
              weight.size(0) == input.size(-1) && input.size(-1) <= 8192,
              "GaudiRT: invalid RMSNorm tensor geometry");
  if (!input.numel()) return at::empty(input.sizes(), input.options());
  if (input.size(0) <= kMaxBucketRows) {
    BucketProgram program({1, 0}, {FxNode::norm(0, 1, eps, offset)});
    return program.run({input, weight})[0];
  }
  auto out = at::empty(input.sizes(), input.options());
  const auto syn_dims = to_syn_dims(input);
  std::ostringstream sig;
  sig << "rms_v1:" << std::bit_cast<uint32_t>(offset) << ":" << std::bit_cast<uint32_t>(eps) << ":"
      << format_dims_key(syn_dims);
  launch_cold_recipe(
      "cold_rms", sig.str(), {input, weight}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_generic_rms_norm(builder, in[0], in[1], out_t[0], input.scalar_type(), syn_dims, eps, offset);
      });
  return out;
}

at::Tensor aten_rms_norm_op(const at::Tensor& input, c10::IntArrayRef normalized_shape,
                            const std::optional<at::Tensor>& weight, std::optional<double> eps) {
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1,
              "GaudiRT rms_norm: input must be on gaudirt device");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kFloat,
              "GaudiRT rms_norm: only bfloat16 and float32 are supported, got ", input.scalar_type());
  TORCH_CHECK(input.dim() >= 1 && input.dim() <= 5,
              "GaudiRT rms_norm: expected rank 1..5, got ", input.dim());
  TORCH_CHECK(normalized_shape.size() == 1 && normalized_shape[0] == input.size(-1),
              "GaudiRT rms_norm: normalized_shape must match the trailing dimension");
  const bool has_weight = weight.has_value() && weight->defined();
  at::Tensor weight_cast;
  if (has_weight) {
    TORCH_CHECK(weight->device() == input.device() &&
                    (weight->scalar_type() == at::kBFloat16 || weight->scalar_type() == at::kFloat) &&
                    weight->dim() == 1 && weight->size(0) == input.size(-1),
                "GaudiRT rms_norm: invalid affine weight");
    weight_cast = weight->scalar_type() == input.scalar_type() ? *weight : weight->to(input.scalar_type());
  }
  const double eps_val = eps.has_value()
      ? *eps
      : (input.scalar_type() == at::kBFloat16 ? 7.8125e-3 : 1.1920928955078125e-7);
  const float eps_f = static_cast<float>(eps_val);
  TORCH_CHECK(std::isfinite(eps_val) && std::isfinite(eps_f) && eps_f > 0.0f,
              "GaudiRT rms_norm: eps must be positive finite");
  if (!input.numel()) return at::empty(input.sizes(), input.options());
  auto out = at::empty(input.sizes(), input.options());
  const auto syn_dims = to_syn_dims(input);
  std::ostringstream sig;
  sig << "aten_rms_v1:" << static_cast<int>(input.scalar_type()) << ":" << (has_weight ? 1 : 0) << ":"
      << std::bit_cast<uint32_t>(eps_f) << ":" << format_dims_key(syn_dims);
  std::vector<at::Tensor> ins{input};
  if (has_weight) ins.push_back(weight_cast);
  launch_cold_recipe(
      "cold_aten_rms", sig.str(), ins, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_generic_rms_norm(builder, in[0], has_weight ? in[1] : nullptr, out_t[0],
                              input.scalar_type(), syn_dims, eps_f, 0.0f);
      });
  return out;
}

at::Tensor adaln_modulate_op(const at::Tensor& x, const at::Tensor& mod_table,
                             const at::Tensor& adaln_idx, const std::optional<at::Tensor>& gamma,
                             double epsilon, int64_t shift_chunk, int64_t scale_chunk) {
  const float eps_f = static_cast<float>(epsilon);
  TORCH_CHECK(std::isfinite(epsilon) && std::isfinite(eps_f) && eps_f >= 0.0f,
              "GaudiRT adaln_modulate: epsilon must be finite and non-negative");
  TORCH_CHECK(x.device().type() == c10::kPrivateUse1 &&
                  mod_table.device() == x.device() && adaln_idx.device() == x.device(),
              "GaudiRT adaln_modulate: inputs must be on the same gaudirt device");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && mod_table.scalar_type() == at::kBFloat16 &&
                  (adaln_idx.scalar_type() == at::kInt || adaln_idx.scalar_type() == at::kLong),
              "GaudiRT adaln_modulate: expected BF16 x/mod_table and INT32/INT64 adaln_idx");
  auto idx_i32 = adaln_idx.scalar_type() == at::kInt ? adaln_idx : adaln_idx.to(at::kInt);
  const bool ok_rank = (x.dim() == 2) || (x.dim() == 3 && x.size(0) == 1);
  TORCH_CHECK(ok_rank && mod_table.dim() == 2 && idx_i32.dim() == 1,
              "GaudiRT adaln_modulate: invalid input ranks");
  const int64_t width = x.size(-1);
  const int64_t rows = x.dim() == 2 ? x.size(0) : x.size(1);
  TORCH_CHECK(width >= 128 && width <= 16384 && (width % 128) == 0 &&
                  idx_i32.size(0) == rows && mod_table.size(0) > 0 &&
                  mod_table.size(1) > 0 && (mod_table.size(1) % width) == 0,
              "GaudiRT adaln_modulate: invalid tensor geometry");
  const int64_t num_chunks = mod_table.size(1) / width;
  TORCH_CHECK(shift_chunk >= 0 && shift_chunk < num_chunks &&
                  scale_chunk >= 0 && scale_chunk < num_chunks,
              "GaudiRT adaln_modulate: chunk index out of range");
  const bool has_gamma = gamma.has_value() && gamma->defined();
  if (has_gamma) {
    TORCH_CHECK(gamma->device() == x.device() && gamma->scalar_type() == at::kBFloat16 &&
                    gamma->dim() == 1 && gamma->size(0) == width,
                "GaudiRT adaln_modulate: invalid gamma tensor");
  }
  if (!x.numel()) return at::empty(x.sizes(), x.options());
  auto out = at::empty(x.sizes(), x.options());
  const auto x_syn = to_syn_dims(x);
  std::ostringstream sig;
  sig << "adaln_mod_v1:" << std::bit_cast<uint32_t>(eps_f) << ":" << shift_chunk << ":"
      << scale_chunk << ":" << (has_gamma ? 1 : 0) << ":" << format_dims_key(x_syn) << ":"
      << mod_table.size(0) << "x" << mod_table.size(1);
  std::vector<at::Tensor> ins{x, mod_table, idx_i32};
  if (has_gamma) ins.push_back(*gamma);
  launch_cold_recipe(
      "cold_adaln_mod", sig.str(), ins, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_adaln_modulate(builder, in[0], in[1], in[2], has_gamma ? in[3] : nullptr, out_t[0],
                            x_syn, eps_f, static_cast<int32_t>(shift_chunk),
                            static_cast<int32_t>(scale_chunk), has_gamma ? 1 : 0);
      });
  return out;
}

at::Tensor gated_residual_add_op(const at::Tensor& residual, const at::Tensor& sub,
                                 const at::Tensor& mod_table, const at::Tensor& adaln_idx,
                                 int64_t gate_chunk) {
  TORCH_CHECK(residual.device().type() == c10::kPrivateUse1 &&
                  sub.device() == residual.device() && mod_table.device() == residual.device() &&
                  adaln_idx.device() == residual.device(),
              "GaudiRT gated_residual_add: inputs must be on the same gaudirt device");
  TORCH_CHECK(residual.scalar_type() == at::kBFloat16 && sub.scalar_type() == at::kBFloat16 &&
                  mod_table.scalar_type() == at::kBFloat16 &&
                  (adaln_idx.scalar_type() == at::kInt || adaln_idx.scalar_type() == at::kLong),
              "GaudiRT gated_residual_add: expected BF16 residual/sub/mod_table and INT32/INT64 adaln_idx");
  auto idx_i32 = adaln_idx.scalar_type() == at::kInt ? adaln_idx : adaln_idx.to(at::kInt);
  const bool ok_rank = (residual.dim() == 2) || (residual.dim() == 3 && residual.size(0) == 1);
  TORCH_CHECK(ok_rank && residual.sizes() == sub.sizes() &&
                  mod_table.dim() == 2 && idx_i32.dim() == 1,
              "GaudiRT gated_residual_add: invalid input shapes");
  const int64_t width = residual.size(-1);
  const int64_t rows = residual.dim() == 2 ? residual.size(0) : residual.size(1);
  TORCH_CHECK(width >= 128 && width <= 16384 && (width % 128) == 0 &&
                  idx_i32.size(0) == rows && mod_table.size(0) > 0 &&
                  mod_table.size(1) > 0 && (mod_table.size(1) % width) == 0,
              "GaudiRT gated_residual_add: invalid tensor geometry");
  const int64_t num_chunks = mod_table.size(1) / width;
  TORCH_CHECK(gate_chunk >= 0 && gate_chunk < num_chunks,
              "GaudiRT gated_residual_add: gate_chunk out of range");
  if (!residual.numel()) return at::empty(residual.sizes(), residual.options());
  auto out = at::empty(residual.sizes(), residual.options());
  const auto syn_dims = to_syn_dims(residual);
  std::ostringstream sig;
  sig << "gated_res_v1:" << gate_chunk << ":" << format_dims_key(syn_dims) << ":"
      << mod_table.size(0) << "x" << mod_table.size(1);
  launch_cold_recipe(
      "cold_gated_res", sig.str(), {residual, sub, mod_table, idx_i32}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_gated_residual_add(builder, in[0], in[1], in[2], in[3], out_t[0],
                                syn_dims, static_cast<int32_t>(gate_chunk));
      });
  return out;
}

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm(
    const at::Tensor& input, const at::Tensor& residual, const at::Tensor& weight,
    double epsilon, double weight_offset) {
  const float eps = static_cast<float>(epsilon);
  const float offset = static_cast<float>(weight_offset);
  TORCH_CHECK(std::isfinite(epsilon) && std::isfinite(eps) && eps > 0 &&
              std::isfinite(weight_offset) && std::isfinite(offset),
              "GaudiRT: fused RMSNorm epsilon must be positive finite and weight_offset finite");
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 && residual.device() == input.device() &&
              weight.device() == input.device() && input.scalar_type() == at::kBFloat16 &&
              residual.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
              "GaudiRT: fused RMSNorm requires same-device PrivateUse1 BF16 tensors");
  TORCH_CHECK(input.dim() >= 2 && input.dim() <= 5 && residual.sizes() == input.sizes() &&
              weight.dim() == 1 && weight.size(0) == input.size(-1) && input.size(-1) <= 8192,
              "GaudiRT: invalid fused RMSNorm tensor geometry");
  if (!input.numel()) {
    return {at::empty(input.sizes(), input.options()),
            at::empty(residual.sizes(), residual.options())};
  }
  if (input.size(0) <= kMaxBucketRows) {
    BucketProgram program({1, 1, 0},
                          {FxNode::fused_norm(0, 1, 2, eps, offset),
                           FxNode::unary(FxOp::fused_residual, 3)},
                          {3, 4});
    auto result = program.run({input, residual, weight});
    return {std::move(result[0]), std::move(result[1])};
  }
  auto out_norm = at::empty(input.sizes(), input.options());
  auto out_res = at::empty(residual.sizes(), residual.options());
  const auto syn_dims = to_syn_dims(input);
  std::ostringstream sig;
  sig << "frms_v1:" << std::bit_cast<uint32_t>(offset) << ":" << std::bit_cast<uint32_t>(eps) << ":"
      << format_dims_key(syn_dims);
  launch_cold_recipe(
      "cold_frms", sig.str(), {input, residual, weight}, {out_norm, out_res},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_rms_norm(builder, in[0], in[1], in[2], out_t[0], out_t[1], syn_dims, eps, offset);
      });
  return {std::move(out_norm), std::move(out_res)};
}

at::Tensor gelu_and_mul(const at::Tensor& input, std::string_view approximate) {
  TORCH_CHECK(approximate == "none" || approximate == "tanh",
              "GaudiRT: gelu_and_mul approximate must be 'none' or 'tanh'");
  const int32_t approx = approximate == "tanh" ? 1 : 0;
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 &&
              input.scalar_type() == at::kBFloat16 &&
              input.dim() >= 2 && input.dim() <= 5 && input.size(-1) % 2 == 0,
              "GaudiRT: invalid BF16 gelu_and_mul input geometry");
  std::vector<int64_t> out_sizes(input.sizes().begin(), input.sizes().end());
  out_sizes.back() /= 2;
  if (!input.numel()) return at::empty(out_sizes, input.options());
  if (input.size(0) <= kMaxBucketRows) {
    BucketProgram program({1}, {FxNode::gelu_and_mul(0, approx)});
    return program.run({input})[0];
  }
  auto out = at::empty(out_sizes, input.options());
  const auto in_syn = to_syn_dims(input);
  const auto out_syn = to_syn_dims(out);
  std::ostringstream sig;
  sig << "gelu_mul_v1:" << approx << ":" << format_dims_key(in_syn);
  launch_cold_recipe(
      "cold_gelumul", sig.str(), {input}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_gated_mul(builder, true, approx, in[0], out_t[0], in_syn, out_syn);
      });
  return out;
}

std::tuple<at::Tensor, at::Tensor> rotary_embedding_positions(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& cos_sin_cache,
    const at::Tensor& positions, int64_t head_size, int64_t rotary_dim, bool is_neox_style) {
  TORCH_CHECK(head_size > 0 && head_size <= INT32_MAX && rotary_dim > 0 &&
              rotary_dim <= head_size && rotary_dim % 2 == 0,
              "GaudiRT: rotary_embedding_positions invalid head_size or rotary_dim");
  TORCH_CHECK(query.device().type() == c10::kPrivateUse1 && key.device() == query.device() &&
              cos_sin_cache.device() == query.device() && positions.device() == query.device(),
              "GaudiRT: rotary_embedding_positions requires same-device PrivateUse1 tensors");
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 && key.scalar_type() == at::kBFloat16 &&
              cos_sin_cache.scalar_type() == at::kBFloat16 &&
              (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
              "GaudiRT: rotary_embedding_positions expects BF16 query/key/cache and Int32/Int64 positions");
  TORCH_CHECK((query.dim() == 2 || query.dim() == 3) && key.dim() == query.dim() &&
              key.size(0) == query.size(0) && cos_sin_cache.dim() == 2 &&
              cos_sin_cache.size(1) == rotary_dim &&
              positions.dim() == 1 && positions.size(0) == query.size(0),
              "GaudiRT: rotary_embedding_positions shape mismatch");
  if (!query.numel()) {
    return {at::empty(query.sizes(), query.options()), at::empty(key.sizes(), key.options())};
  }
  if (query.size(0) <= kMaxBucketRows) {
    BucketProgram program(
        {1, 1, 0, 1},
        {FxNode::rotary_pos(0, 1, 2, 3, static_cast<int32_t>(head_size),
                            static_cast<int32_t>(rotary_dim), is_neox_style),
         FxNode::unary(FxOp::rotary_key, 4)},
        {4, 5});
    auto result = program.run({query, key, cos_sin_cache, positions});
    return {std::move(result[0]), std::move(result[1])};
  }
  auto q_out = at::empty(query.sizes(), query.options());
  auto k_out = at::empty(key.sizes(), key.options());
  const auto q_syn = to_syn_dims(query);
  const auto k_syn = to_syn_dims(key);
  std::ostringstream sig;
  sig << "rotpos_v1:" << head_size << ":" << rotary_dim << ":" << (is_neox_style ? 1 : 0)
      << ":" << cast_type(positions.scalar_type()).name << ":" << format_dims_key(q_syn)
      << ":" << format_dims_key(k_syn) << ":" << cos_sin_cache.size(0);
  launch_cold_recipe(
      "cold_rotpos", sig.str(), {query, key, cos_sin_cache, positions}, {q_out, k_out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_rotary_pos(builder, in[0], in[1], in[2], in[3], out_t[0], out_t[1], q_syn, k_syn,
                        positions.scalar_type(), static_cast<uint64_t>(query.size(0)),
                        static_cast<int32_t>(head_size), static_cast<int32_t>(rotary_dim),
                        is_neox_style);
      });
  return {std::move(q_out), std::move(k_out)};
}

at::Tensor& softcap_(at::Tensor& logits, double cap) {
  TORCH_CHECK(logits.device().type() == c10::kPrivateUse1 &&
              std::isfinite(cap) && cap > 0.0,
              "GaudiRT: softcap_ requires PrivateUse1 tensor and finite positive cap");
  if (!logits.numel()) return logits;
  return copy_inplace(logits, unary_ewise_op(logits, FxUnaryOp::softcap, static_cast<float>(cap), 0.f));
}

// A device prefix sum along one dimension. Hillis-Steele doubling over the
// registered copy and add graphs: each step shifts the running sum right by
// `shift` (zero-filling the first `shift` entries along `dim`) and adds it back,
// so `log2(n)` steps give every entry the sum up to it. No host round trip and
// no scan kernel: the arrays this runs on are index bookkeeping (batch start
// locations, token counts), and the same stream carries the result to its
// consumer. Integer accumulators only, because that is what the callers index
// with; the dtype argument may narrow or widen between int32 and int64.
at::Tensor cumsum_op(const at::Tensor& self, int64_t dim,
                     std::optional<at::ScalarType> dtype) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: cumsum requires a PrivateUse1 tensor");
  TORCH_CHECK(self.scalar_type() == at::kInt || self.scalar_type() == at::kLong,
              "GaudiRT: cumsum supports int32 and int64 tensors, got ", self.scalar_type());
  if (dtype.has_value()) {
    TORCH_CHECK(dtype.value() == at::kInt || dtype.value() == at::kLong,
                "GaudiRT: cumsum supports an int32 or int64 accumulator, got ",
                dtype.value());
  }
  // ATen accumulates integers in int64 unless the caller names a dtype; the
  // functional form is implemented through this out variant with a fresh output,
  // so the default has to match or the two forms disagree.
  const at::ScalarType accumulator = dtype.value_or(at::kLong);
  auto x = accumulator != self.scalar_type() ? self.to(accumulator) : self;
  dim = at::maybe_wrap_dim(dim, x.dim());
  auto y = at::empty(x.sizes(), x.options());
  if (!x.numel()) return y;
  copy(y, x, true);
  const int64_t n = x.size(dim);
  for (int64_t shift = 1; shift < n; shift *= 2) {
    auto shifted = at::zeros(x.sizes(), x.options());
    if (n > shift) {
      auto destination = shifted.narrow(dim, shift, n - shift);
      auto source = y.narrow(dim, 0, n - shift);
      copy(destination, source, true);
    }
    y = y + shifted;
  }
  return y;
}

// ATen's out-variant schema puts the input first and the output last
// (`cumsum.out(Tensor self, int dim, *, ScalarType? dtype, Tensor(a!) out)`), so
// the registered kernel must take that order.
at::Tensor& cumsum_out(const at::Tensor& self, int64_t dim,
                       std::optional<at::ScalarType> dtype, at::Tensor& out) {
  auto value = cumsum_op(self, dim, dtype);
  TORCH_CHECK(out.device() == value.device() &&
                  out.scalar_type() == value.scalar_type() && out.sizes() == value.sizes(),
              "GaudiRT: cumsum out must have the accumulator's dtype (",
              value.scalar_type(), "), shape ", value.sizes(), " and device; got ",
              out.scalar_type(), " ", out.sizes());
  copy(out, value, true);
  return out;
}

namespace {

at::Tensor tanh_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::tanh); }
at::Tensor& tanh_inplace(at::Tensor& self) { return copy_inplace(self, tanh_op(self)); }
at::Tensor sigmoid_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::sigmoid); }
at::Tensor& sigmoid_inplace(at::Tensor& self) { return copy_inplace(self, sigmoid_op(self)); }
at::Tensor exp_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::exp); }
at::Tensor& exp_inplace(at::Tensor& self) { return copy_inplace(self, exp_op(self)); }
at::Tensor silu_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::silu); }
at::Tensor& silu_inplace(at::Tensor& self) { return copy_inplace(self, silu_op(self)); }
at::Tensor rsqrt_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::rsqrt); }
at::Tensor& rsqrt_inplace(at::Tensor& self) { return copy_inplace(self, rsqrt_op(self)); }
at::Tensor sqrt_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::sqrt); }
at::Tensor& sqrt_inplace(at::Tensor& self) { return copy_inplace(self, sqrt_op(self)); }
at::Tensor neg_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::neg); }
at::Tensor& neg_inplace(at::Tensor& self) { return copy_inplace(self, neg_op(self)); }
at::Tensor abs_op(const at::Tensor& self) { return unary_ewise_op(self, FxUnaryOp::abs); }
at::Tensor& abs_inplace(at::Tensor& self) { return copy_inplace(self, abs_op(self)); }

at::Tensor gelu_op(const at::Tensor& self, c10::string_view approximate) {
  TORCH_CHECK(approximate == "none" || approximate == "tanh",
              "GaudiRT: gelu approximate must be 'none' or 'tanh'");
  return unary_ewise_op(self, approximate == "tanh" ? FxUnaryOp::gelu_tanh : FxUnaryOp::gelu_exact);
}

at::Tensor clamp_op(const at::Tensor& self, const std::optional<at::Scalar>& min,
                    const std::optional<at::Scalar>& max) {
  if (self.scalar_type() == at::kInt || self.scalar_type() == at::kLong) {
    at::Tensor cur = self;
    if (min) cur = binary_ewise_op(cur, scalar_to_device(cur, *min, cur.scalar_type()), FxOp::maximum);
    if (max) cur = binary_ewise_op(cur, scalar_to_device(cur, *max, cur.scalar_type()), FxOp::minimum);
    return cur;
  }
  float lo = min ? static_cast<float>(min->toDouble()) : -std::numeric_limits<float>::infinity();
  float hi = max ? static_cast<float>(max->toDouble()) : std::numeric_limits<float>::infinity();
  if (lo > hi) lo = hi;
  return unary_ewise_op(self, FxUnaryOp::clamp, lo, hi);
}

at::Tensor& clamp_inplace(at::Tensor& self, const std::optional<at::Scalar>& min,
                          const std::optional<at::Scalar>& max) {
  return copy_inplace(self, clamp_op(self, min, max));
}

at::Tensor clamp_min_op(const at::Tensor& self, const at::Scalar& min) {
  return clamp_op(self, min, std::nullopt);
}

at::Tensor clamp_max_op(const at::Tensor& self, const at::Scalar& max) {
  return clamp_op(self, std::nullopt, max);
}

at::Tensor isnan_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1 && self.dim() <= 5,
              "GaudiRT: isnan requires PrivateUse1 tensor of rank <= 5");
  auto out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  if (!out.numel()) return out;
  if (self.scalar_type() != at::kBFloat16 && self.scalar_type() != at::kFloat) {
    return zero_(out);
  }
  const auto syn_dims = to_syn_dims(self);
  std::ostringstream sig;
  sig << "isnan_v1:" << cast_type(self.scalar_type()).name << ":" << format_dims_key(syn_dims);
  launch_cold_recipe(
      "cold_isnan", sig.str(), {self}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_isnan(builder, in[0], out_t[0], self.scalar_type());
      });
  return out;
}

at::Tensor logical_not_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1 && self.dim() <= 5,
              "GaudiRT: logical_not requires PrivateUse1 tensor of rank <= 5");
  if (self.scalar_type() != at::kBool) return compare_scalar(self, 0, "equal");
  auto out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  if (!out.numel()) return out;
  const auto syn_dims = to_syn_dims(self);
  std::ostringstream sig;
  sig << "lnot_v1:" << format_dims_key(syn_dims);
  launch_cold_recipe(
      "cold_lnot", sig.str(), {self}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) { emit_logical_not(builder, in[0], out_t[0]); });
  return out;
}

at::Tensor mul_tensor(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::mul);
}
at::Tensor mul_scalar(const at::Tensor& a, const at::Scalar& b) {
  const auto dtype = at::result_type(a, b);
  return binary_ewise_op(a.scalar_type() == dtype ? a : a.to(dtype),
                         scalar_to_device(a, b, dtype), FxOp::mul);
}
at::Tensor& mul_inplace(at::Tensor& a, const at::Tensor& b) {
  return copy_inplace(a, mul_tensor(a, b));
}
at::Tensor& mul_scalar_inplace(at::Tensor& a, const at::Scalar& b) {
  return copy_inplace(a, mul_scalar(a, b));
}
at::Tensor& mul_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return copy_inplace(out, mul_tensor(a, b));
}

at::Tensor div_tensor(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::div, true);
}
at::Tensor div_scalar(const at::Tensor& a, const at::Scalar& b) {
  auto dtype = at::result_type(a, b);
  if (c10::isIntegralType(dtype, true)) dtype = at::kFloat;
  return binary_ewise_op(a.scalar_type() == dtype ? a : a.to(dtype),
                         scalar_to_device(a, b, dtype), FxOp::div, true);
}
at::Tensor& div_inplace(at::Tensor& a, const at::Tensor& b) {
  return copy_inplace(a, div_tensor(a, b));
}
at::Tensor& div_scalar_inplace(at::Tensor& a, const at::Scalar& b) {
  return copy_inplace(a, div_scalar(a, b));
}
at::Tensor& div_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return copy_inplace(out, div_tensor(a, b));
}

at::Tensor& add_inplace(at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  return copy_inplace(a, gaudirt::generic::add(a, b, alpha));
}
at::Tensor& add_scalar_inplace(at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha) {
  return copy_inplace(a, add_scalar(a, b, alpha));
}
at::Tensor& sub_inplace(at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  return copy_inplace(a, gaudirt::generic::subtract(a, b, alpha));
}
at::Tensor& sub_scalar_inplace(at::Tensor& a, const at::Scalar& b, const at::Scalar& alpha) {
  return copy_inplace(a, subtract_scalar(a, b, alpha));
}

at::Tensor minimum_op(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::minimum);
}
at::Tensor maximum_op(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::maximum);
}
at::Tensor logical_and_op(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::logical_and);
}
at::Tensor logical_or_op(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::logical_or);
}
at::Tensor bitwise_and_op(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::bitwise_and);
}
at::Tensor bitwise_or_op(const at::Tensor& a, const at::Tensor& b) {
  return binary_ewise_op(a, b, FxOp::bitwise_or);
}

at::Tensor softmax_int_op(const at::Tensor& self, int64_t dim,
                          std::optional<at::ScalarType> dtype) {
  return softmax_impl(self, dim, false, dtype);
}
at::Tensor _softmax_op(const at::Tensor& self, int64_t dim, bool half_to_float) {
  return softmax_impl(self, dim, false,
                      half_to_float ? std::optional<at::ScalarType>(at::kFloat) : std::nullopt);
}
at::Tensor log_softmax_int_op(const at::Tensor& self, int64_t dim,
                              std::optional<at::ScalarType> dtype) {
  return softmax_impl(self, dim, true, dtype);
}
at::Tensor _log_softmax_op(const at::Tensor& self, int64_t dim, bool half_to_float) {
  return softmax_impl(self, dim, true,
                      half_to_float ? std::optional<at::ScalarType>(at::kFloat) : std::nullopt);
}

at::Tensor sum_all_op(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  return reduce_dims_impl(self, FxOp::sum_dim, std::nullopt, false, dtype);
}
at::Tensor sum_dim_op(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                      std::optional<at::ScalarType> dtype) {
  return reduce_dims_impl(self, FxOp::sum_dim, dim, keepdim, dtype);
}
at::Tensor mean_all_op(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  return reduce_dims_impl(self, FxOp::mean_dim, std::nullopt, false, dtype);
}
at::Tensor mean_dim_op(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                       std::optional<at::ScalarType> dtype) {
  return reduce_dims_impl(self, FxOp::mean_dim, dim, keepdim, dtype);
}
at::Tensor amax_op(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  return reduce_dims_impl(self, FxOp::amax_dim, dim, keepdim, std::nullopt);
}


c10::Scalar local_scalar_dense_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: _local_scalar_dense requires PrivateUse1 tensor");
  TORCH_CHECK(self.numel() == 1,
              "GaudiRT: _local_scalar_dense requires a 1-element tensor, got ", self.numel());
  auto host = at::empty({1}, self.options().device(at::kCPU));
  host.copy_(self.reshape({1}), /*non_blocking=*/false);
  return host.item();
}

at::Tensor count_nonzero_dim_op(const at::Tensor& self, at::IntArrayRef dim) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: count_nonzero requires PrivateUse1 tensor");
  at::Tensor mask = self.scalar_type() == at::kBool ? self : ne_scalar(self, 0);
  if (dim.empty()) {
    return sum_all_op(mask, std::nullopt);
  }
  return sum_dim_op(mask, at::OptionalIntArrayRef(dim), /*keepdim=*/false, std::nullopt);
}

at::Tensor& uniform_op(at::Tensor& self, double from, double to,
                       std::optional<at::Generator> generator) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: uniform_ requires PrivateUse1 tensor");
  TORCH_CHECK(!generator.has_value() || !generator->defined() || generator->device().is_cpu(),
              "GaudiRT: uniform_ supports CPU generator only");
  auto host = at::empty(self.sizes(), self.options().device(at::kCPU));
  host.uniform_(from, to, generator);
  copy(self, host, /*non_blocking=*/false);
  return self;
}

at::Tensor& normal_op(at::Tensor& self, double mean, double std,
                      std::optional<at::Generator> generator) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: normal_ requires PrivateUse1 tensor");
  TORCH_CHECK(!generator.has_value() || !generator->defined() || generator->device().is_cpu(),
              "GaudiRT: normal_ supports CPU generator only");
  auto host = at::empty(self.sizes(), self.options().device(at::kCPU));
  host.normal_(mean, std, generator);
  copy(self, host, /*non_blocking=*/false);
  return self;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_op(
    const at::Tensor& input, c10::SymIntArrayRef normalized_shape_sym,
    const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    double epsilon) {
  std::vector<int64_t> normalized_shape;
  normalized_shape.reserve(normalized_shape_sym.size());
  for (const auto& s : normalized_shape_sym) normalized_shape.push_back(s.expect_int());
  const float eps = static_cast<float>(epsilon);
  TORCH_CHECK(std::isfinite(epsilon) && std::isfinite(eps) && eps >= 0.0f,
              "GaudiRT: layer_norm eps must be finite and non-negative");
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 &&
              (input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kFloat),
              "GaudiRT: layer_norm expects PrivateUse1 BF16 or FP32 tensor");
  const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
  TORCH_CHECK(norm_ndim >= 1 && norm_ndim <= input.dim(),
              "GaudiRT: layer_norm normalized_shape rank mismatch");
  int64_t norm_width = 1;
  for (int64_t i = 0; i < norm_ndim; ++i) {
    const int64_t dim_size = input.size(input.dim() - norm_ndim + i);
    TORCH_CHECK(dim_size == normalized_shape[i], "GaudiRT: layer_norm normalized_shape mismatch");
    norm_width *= dim_size;
  }
  const bool reshape_norm = norm_ndim > 1;
  std::vector<int64_t> flat_sizes;
  for (int64_t i = 0; i < input.dim() - norm_ndim; ++i) flat_sizes.push_back(input.size(i));
  flat_sizes.push_back(norm_width);
  if (flat_sizes.size() == 1) flat_sizes.insert(flat_sizes.begin(), 1);
  TORCH_CHECK(flat_sizes.size() <= 5, "GaudiRT: layer_norm rank exceeds 5");

  at::Tensor x = input;
  if (!x.is_contiguous()) x = x.contiguous();
  if (reshape_norm || input.dim() == 1) x = x.view(flat_sizes);

  std::vector<int64_t> stat_sizes(input.sizes().begin(), input.sizes().end());
  for (int64_t i = input.dim() - norm_ndim; i < input.dim(); ++i) stat_sizes[i] = 1;
  std::vector<int64_t> flat_stat_sizes = flat_sizes;
  flat_stat_sizes.back() = 1;

  auto out = at::empty(flat_sizes, input.options());
  auto mean = at::empty(flat_stat_sizes, input.options());
  auto rstd = at::empty(flat_stat_sizes, input.options());
  if (input.numel() == 0) {
    return {out.view(input.sizes()), mean.view(stat_sizes), rstd.view(stat_sizes)};
  }

  std::vector<at::Tensor> cold_inputs{x};
  int w_idx = -1;
  int b_idx = -1;
  auto prep_param = [&](const std::optional<at::Tensor>& param, int& out_idx) {
    if (!param.has_value() || !param->defined()) return;
    TORCH_CHECK(param->device() == input.device() && param->numel() == norm_width,
                "GaudiRT: layer_norm weight/bias shape or device mismatch");
    auto p = param->scalar_type() == input.scalar_type() ? *param : param->to(input.scalar_type());
    if (!p.is_contiguous()) p = p.contiguous();
    p = p.view({norm_width});
    out_idx = static_cast<int>(cold_inputs.size());
    cold_inputs.push_back(std::move(p));
  };
  prep_param(weight, w_idx);
  prep_param(bias, b_idx);

  const auto x_syn = to_syn_dims(x);
  std::ostringstream sig;
  sig << "ln_v1:" << cast_type(input.scalar_type()).name << ":" << std::bit_cast<uint32_t>(eps)
      << ":" << (w_idx >= 0 ? 1 : 0) << ":" << (b_idx >= 0 ? 1 : 0) << ":"
      << format_dims_key(x_syn);
  launch_cold_recipe(
      "cold_ln", sig.str(), std::move(cold_inputs), {out, mean, rstd},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        emit_layer_norm(builder, in[0], w_idx >= 0 ? in[w_idx] : nullptr,
                        b_idx >= 0 ? in[b_idx] : nullptr, out_t[0], out_t[1], out_t[2],
                        input.scalar_type(), x_syn, eps);
      });
  return {out.view(input.sizes()), mean.view(stat_sizes), rstd.view(stat_sizes)};
}

at::Tensor layer_norm_op(const at::Tensor& input, c10::SymIntArrayRef normalized_shape,
                         const std::optional<at::Tensor>& weight,
                         const std::optional<at::Tensor>& bias, double epsilon,
                         bool /*cudnn_enable*/) {
  return std::get<0>(native_layer_norm_op(input, normalized_shape, weight, bias, epsilon));
}

// `aten::unfold` is a view: the folded dimension shrinks, one step-sized window
// strides along it, and a new trailing dimension of `size` holds the window.
// ATen's own implementation is this same `as_strided` and nothing else — it is
// registered here because the composite kernel is absent from a PrivateUse1
// build, and `Tensor.repeat` (the attention-DP batch metadata all-gather) is
// `unsqueeze` + `unfold` + `reshape`.
at::Tensor unfold_op(const at::Tensor& self, int64_t dim, int64_t size, int64_t step) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: unfold requires a PrivateUse1 tensor");
  TORCH_CHECK(self.dim() >= 1, "GaudiRT: unfold needs at least one dimension");
  TORCH_CHECK(size >= 0, "GaudiRT: unfold size must be non-negative, got ", size);
  TORCH_CHECK(step > 0, "GaudiRT: unfold step must be positive, got ", step);
  dim = at::maybe_wrap_dim(dim, self.dim());
  TORCH_CHECK(size <= self.size(dim), "GaudiRT: unfold size ", size,
              " exceeds dimension ", dim, " of size ", self.size(dim));
  std::vector<int64_t> sizes(self.sizes().begin(), self.sizes().end());
  std::vector<int64_t> strides(self.strides().begin(), self.strides().end());
  sizes[dim] = (sizes[dim] - size) / step + 1;
  strides[dim] *= step;
  sizes.push_back(size);
  strides.push_back(self.stride(dim));
  return at::native::as_strided_tensorimpl(self, sizes, strides, self.storage_offset());
}

at::Tensor mm_op(const at::Tensor& self, const at::Tensor& mat2) {
  TORCH_CHECK(self.device() == mat2.device() && self.device().type() == c10::kPrivateUse1,
              "GaudiRT mm: requires same-device PrivateUse1 tensors");
  TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2 && self.size(1) == mat2.size(0),
              "GaudiRT mm: expected 2D [M,K] and [K,N], got ", self.sizes(), " and ", mat2.sizes());
  TORCH_CHECK(self.scalar_type() == mat2.scalar_type() &&
                  (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat),
              "GaudiRT mm: supports matching BF16 or FP32 tensors");
  const int64_t m = self.size(0), k = self.size(1), n = mat2.size(1);
  auto out = at::empty({m, n}, self.options());
  if (m == 0 || n == 0) return out;
  if (k == 0) return zero_(out);

  bool ta = false;
  at::Tensor a = self;
  if (!a.is_contiguous()) {
    if (a.t().is_contiguous()) {
      a = a.t();
      ta = true;
    } else {
      a = a.contiguous();
    }
  }
  bool tb = false;
  at::Tensor b = mat2;
  if (!b.is_contiguous()) {
    if (b.t().is_contiguous()) {
      b = b.t();
      tb = true;
    } else {
      b = b.contiguous();
    }
  }
  const auto a_syn = to_syn_dims(a);
  const auto b_syn = to_syn_dims(b);
  const auto o_syn = to_syn_dims(out);
  std::ostringstream sig;
  sig << "mm_v1:" << cast_type(self.scalar_type()).name << ":" << (ta ? 1 : 0) << ":"
      << (tb ? 1 : 0) << ":" << format_dims_key(a_syn) << ":" << format_dims_key(b_syn) << ":"
      << format_dims_key(o_syn);
  launch_cold_recipe(
      "cold_mm", sig.str(), {a, b}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        builder.node(NodeSpec{"gemm", {in[0], in[1]}, {out_t[0]}, synGEMMParams{ta, tb}});
      });
  return out;
}

at::Tensor& mm_out_op(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  return copy_inplace(out, mm_op(self, mat2));
}

at::Tensor bmm_op(const at::Tensor& self, const at::Tensor& mat2) {
  TORCH_CHECK(self.device() == mat2.device() && self.device().type() == c10::kPrivateUse1,
              "GaudiRT bmm: requires same-device PrivateUse1 tensors");
  TORCH_CHECK(self.dim() == 3 && mat2.dim() == 3 &&
                  self.size(0) == mat2.size(0) && self.size(2) == mat2.size(1),
              "GaudiRT bmm: expected 3D [B,M,K] and [B,K,N], got ", self.sizes(), " and ",
              mat2.sizes());
  TORCH_CHECK(self.scalar_type() == mat2.scalar_type() &&
                  (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat),
              "GaudiRT bmm: supports matching BF16 or FP32 tensors");
  const int64_t bsz = self.size(0), m = self.size(1), k = self.size(2), n = mat2.size(2);
  auto out = at::empty({bsz, m, n}, self.options());
  if (bsz == 0 || m == 0 || n == 0) return out;
  if (k == 0) return zero_(out);

  bool ta = false;
  at::Tensor a = self;
  if (!a.is_contiguous()) {
    if (a.transpose(1, 2).is_contiguous()) {
      a = a.transpose(1, 2);
      ta = true;
    } else {
      a = a.contiguous();
    }
  }
  bool tb = false;
  at::Tensor b = mat2;
  if (!b.is_contiguous()) {
    if (b.transpose(1, 2).is_contiguous()) {
      b = b.transpose(1, 2);
      tb = true;
    } else {
      b = b.contiguous();
    }
  }
  const auto a_syn = to_syn_dims(a);
  const auto b_syn = to_syn_dims(b);
  const auto o_syn = to_syn_dims(out);
  std::ostringstream sig;
  sig << "bmm_v1:" << cast_type(self.scalar_type()).name << ":" << (ta ? 1 : 0) << ":"
      << (tb ? 1 : 0) << ":" << format_dims_key(a_syn) << ":" << format_dims_key(b_syn) << ":"
      << format_dims_key(o_syn);
  launch_cold_recipe(
      "cold_bmm", sig.str(), {a, b}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        builder.node(NodeSpec{"batch_gemm", {in[0], in[1]}, {out_t[0]}, synGEMMParams{ta, tb}});
      });
  return out;
}

at::Tensor& bmm_out_op(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  return copy_inplace(out, bmm_op(self, mat2));
}

at::Tensor addmm_op(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                    const at::Scalar& beta, const at::Scalar& alpha) {
  auto prod = mm_op(mat1, mat2);
  if (!is_unit_alpha(alpha)) {
    prod = mul_scalar(prod, alpha);
  }
  const double beta_d = beta.toDouble();
  if (beta_d == 0.0) return prod;
  if (beta_d == 1.0) return gaudirt::generic::add(prod, self, at::Scalar(1));
  return gaudirt::generic::add(prod, mul_scalar(self, beta), at::Scalar(1));
}

at::Tensor& addmm_out_op(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                         const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out) {
  return copy_inplace(out, addmm_op(self, mat1, mat2, beta, alpha));
}

at::Tensor& exp_out_op(const at::Tensor& self, at::Tensor& out) {
  return copy_inplace(out, exp_op(self));
}

at::Tensor& abs_out_op(const at::Tensor& self, at::Tensor& out) {
  return copy_inplace(out, abs_op(self));
}

at::Tensor& clamp_out_op(const at::Tensor& self, const std::optional<at::Scalar>& min,
                         const std::optional<at::Scalar>& max, at::Tensor& out) {
  return copy_inplace(out, clamp_op(self, min, max));
}

at::Tensor& sum_IntList_out_op(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                               std::optional<at::ScalarType> dtype, at::Tensor& out) {
  auto res = sum_dim_op(self, dim, keepdim, dtype.has_value() ? dtype : std::optional<at::ScalarType>(out.scalar_type()));
  return copy_inplace(out, res);
}

at::Tensor reciprocal_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: reciprocal requires PrivateUse1 tensor");
  const auto dtype = c10::isFloatingType(self.scalar_type()) ? self.scalar_type() : at::kFloat;
  auto work = self.scalar_type() == dtype ? self : self.to(dtype);
  if (!work.numel()) return at::empty(work.sizes(), work.options());
  return div_tensor(scalar_to_device(work, at::Scalar(1.0), dtype), work);
}

at::Tensor& reciprocal_out_op(const at::Tensor& self, at::Tensor& out) {
  return copy_inplace(out, reciprocal_op(self));
}

at::Tensor bitwise_not_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: bitwise_not requires PrivateUse1 tensor");
  if (self.scalar_type() == at::kBool) return logical_not_op(self);
  if (self.scalar_type() == at::kInt || self.scalar_type() == at::kLong) {
    return gaudirt::generic::subtract(scalar_to_device(self, at::Scalar(int64_t{-1}), self.scalar_type()),
                                      self, at::Scalar(1));
  }
  auto host = at::bitwise_not(self.cpu());
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor& bitwise_not_out_op(const at::Tensor& self, at::Tensor& out) {
  return copy_inplace(out, bitwise_not_op(self));
}

at::Tensor isinf_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: isinf requires PrivateUse1 tensor");
  auto out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  if (!out.numel()) return out;
  if (self.scalar_type() != at::kBFloat16 && self.scalar_type() != at::kFloat) {
    return zero_(out);
  }
  return eq_scalar(abs_op(self), at::Scalar(std::numeric_limits<double>::infinity()));
}

at::Tensor isfinite_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: isfinite requires PrivateUse1 tensor");
  auto out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  if (!out.numel()) return out;
  if (self.scalar_type() != at::kBFloat16 && self.scalar_type() != at::kFloat) {
    return fill(out, at::Scalar(true));
  }
  return logical_not_op(logical_or_op(isnan_op(self), isinf_op(self)));
}

at::Tensor any_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: any requires PrivateUse1 tensor");
  if (!self.numel()) {
    auto out = at::empty({}, self.options().dtype(at::kBool));
    return fill(out, at::Scalar(false));
  }
  at::Tensor mask = self.scalar_type() == at::kBool ? self : ne_scalar(self, 0);
  if (self.dim() == 0) return mask.clone();
  return gt_scalar(sum_all_op(mask, at::kInt), 0);
}

at::Tensor& any_all_out_op(const at::Tensor& self, at::Tensor& out) {
  return copy_inplace(out, any_op(self));
}

at::Tensor any_dim_op(const at::Tensor& self, int64_t dim, bool keepdim) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: any.dim requires PrivateUse1 tensor");
  at::Tensor mask = self.scalar_type() == at::kBool ? self : ne_scalar(self, 0);
  if (self.dim() == 0) return mask.clone();
  dim = at::maybe_wrap_dim(dim, self.dim());
  if (!self.numel()) {
    std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end());
    if (keepdim) out_sizes[dim] = 1;
    else out_sizes.erase(out_sizes.begin() + dim);
    auto out = at::empty(out_sizes, self.options().dtype(at::kBool));
    return zero_(out);
  }
  return gt_scalar(sum_dim_op(mask, at::OptionalIntArrayRef({dim}), keepdim, at::kInt), 0);
}

at::Tensor all_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: all requires PrivateUse1 tensor");
  if (!self.numel()) {
    auto out = at::empty({}, self.options().dtype(at::kBool));
    return fill(out, at::Scalar(true));
  }
  at::Tensor mask = self.scalar_type() == at::kBool ? self : ne_scalar(self, 0);
  if (self.dim() == 0) return mask.clone();
  return eq_scalar(sum_all_op(mask, at::kInt), static_cast<int64_t>(self.numel()));
}

at::Tensor& all_all_out_op(const at::Tensor& self, at::Tensor& out) {
  return copy_inplace(out, all_op(self));
}

at::Tensor all_dim_op(const at::Tensor& self, int64_t dim, bool keepdim) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: all.dim requires PrivateUse1 tensor");
  at::Tensor mask = self.scalar_type() == at::kBool ? self : ne_scalar(self, 0);
  if (self.dim() == 0) return mask.clone();
  dim = at::maybe_wrap_dim(dim, self.dim());
  const int64_t dim_len = self.size(dim);
  if (!self.numel()) {
    std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end());
    if (keepdim) out_sizes[dim] = 1;
    else out_sizes.erase(out_sizes.begin() + dim);
    auto out = at::empty(out_sizes, self.options().dtype(at::kBool));
    return fill(out, at::Scalar(true));
  }
  return eq_scalar(sum_dim_op(mask, at::OptionalIntArrayRef({dim}), keepdim, at::kInt), dim_len);
}

at::Tensor masked_fill_scalar_op(const at::Tensor& self, const at::Tensor& mask,
                                 const at::Scalar& value) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: masked_fill requires PrivateUse1 tensor");
  auto mask_dev = mask.device() == self.device() ? mask : mask.to(self.device());
  auto val_dev = scalar_to_device(self, value, self.scalar_type());
  return gaudirt::generic::where(mask_dev, val_dev, self);
}

at::Tensor& masked_fill_scalar_inplace_op(at::Tensor& self, const at::Tensor& mask,
                                          const at::Scalar& value) {
  return copy_inplace(self, masked_fill_scalar_op(self, mask, value));
}

at::Tensor max_all_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: max requires PrivateUse1 tensor");
  if ((self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat ||
       self.scalar_type() == at::kInt) && self.numel() > 0) {
    return amax_op(self, {}, false);
  }
  auto host = at::max(self.cpu());
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor min_all_op(const at::Tensor& self) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: min requires PrivateUse1 tensor");
  if ((self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat) && self.numel() > 0) {
    return neg_op(amax_op(neg_op(self), {}, false));
  }
  auto host = at::min(self.cpu());
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

std::tuple<at::Tensor, at::Tensor> max_dim_op(const at::Tensor& self, int64_t dim, bool keepdim) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: max.dim requires PrivateUse1 tensor");
  if ((self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat ||
       self.scalar_type() == at::kInt) &&
      self.dim() >= 1 && self.dim() <= 5 && self.numel() > 0) {
    auto values = amax_op(self, {dim}, keepdim);
    auto indices = gaudirt::generic::argmax(self, dim, keepdim);
    return {std::move(values), std::move(indices)};
  }
  auto [vals_cpu, idx_cpu] = at::max(self.cpu(), dim, keepdim);
  auto vals = at::empty(vals_cpu.sizes(), self.options().dtype(vals_cpu.scalar_type()));
  auto idx = at::empty(idx_cpu.sizes(), self.options().dtype(idx_cpu.scalar_type()));
  copy(vals, vals_cpu, /*non_blocking=*/false);
  copy(idx, idx_cpu, /*non_blocking=*/false);
  return {std::move(vals), std::move(idx)};
}

at::Tensor cpu_staged_unary(const at::Tensor& self, at::Tensor (*fn)(const at::Tensor&)) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: eager op requires PrivateUse1 tensor");
  auto host = fn(self.cpu());
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor cos_op(const at::Tensor& self) { return cpu_staged_unary(self, at::cos); }
at::Tensor& cos_out_op(const at::Tensor& self, at::Tensor& out) { return copy_inplace(out, cos_op(self)); }
at::Tensor sin_op(const at::Tensor& self) { return cpu_staged_unary(self, at::sin); }
at::Tensor& sin_out_op(const at::Tensor& self, at::Tensor& out) { return copy_inplace(out, sin_op(self)); }
at::Tensor log_op(const at::Tensor& self) { return cpu_staged_unary(self, at::log); }
at::Tensor& log_out_op(const at::Tensor& self, at::Tensor& out) { return copy_inplace(out, log_op(self)); }

at::Tensor nonzero_op(const at::Tensor& self) {
  return cpu_staged_unary(self, at::nonzero);
}

at::Tensor& nonzero_out_op(const at::Tensor& self, at::Tensor& out) {
  auto host = at::nonzero(self.cpu());
  out.resize_(host.sizes());
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor bincount_op(const at::Tensor& self, const std::optional<at::Tensor>& weights,
                       c10::SymInt minlength) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: bincount requires PrivateUse1 tensor");
  std::optional<at::Tensor> w_cpu;
  if (weights.has_value() && weights->defined()) w_cpu = weights->cpu();
  auto host = at::bincount(self.cpu(), w_cpu, minlength.expect_int());
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor pow_tensor_scalar_op(const at::Tensor& self, const at::Scalar& exponent) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: pow requires PrivateUse1 tensor");
  const double exp_d = exponent.toDouble();
  if (exp_d == 2.0 && (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat ||
                       self.scalar_type() == at::kInt || self.scalar_type() == at::kLong)) {
    return mul_tensor(self, self);
  }
  if (exp_d == 0.5 && (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat)) {
    return sqrt_op(self);
  }
  if (exp_d == -0.5 && (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat)) {
    return rsqrt_op(self);
  }
  if (exp_d == -1.0 && (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat)) {
    return reciprocal_op(self);
  }
  auto host = at::pow(self.cpu(), exponent);
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor& pow_tensor_scalar_out_op(const at::Tensor& self, const at::Scalar& exponent,
                                     at::Tensor& out) {
  return copy_inplace(out, pow_tensor_scalar_op(self, exponent));
}

at::Tensor pow_scalar_tensor_op(const at::Scalar& self, const at::Tensor& exponent) {
  TORCH_CHECK(exponent.device().type() == c10::kPrivateUse1,
              "GaudiRT: pow requires PrivateUse1 tensor");
  auto host = at::pow(self, exponent.cpu());
  auto out = at::empty(host.sizes(), exponent.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor& pow_scalar_tensor_out_op(const at::Scalar& self, const at::Tensor& exponent,
                                     at::Tensor& out) {
  return copy_inplace(out, pow_scalar_tensor_op(self, exponent));
}

at::Tensor& linspace_out_op(const at::Scalar& start, const at::Scalar& end, int64_t steps,
                            at::Tensor& out) {
  TORCH_CHECK(out.device().type() == c10::kPrivateUse1,
              "GaudiRT: linspace.out requires PrivateUse1 output tensor");
  auto host = at::linspace(start, end, steps, out.options().device(at::kCPU));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor floor_divide_op(const at::Tensor& self, const at::Tensor& other) {
  const auto dev = self.device().type() == c10::kPrivateUse1 ? self.device() : other.device();
  TORCH_CHECK(dev.type() == c10::kPrivateUse1,
              "GaudiRT: floor_divide requires PrivateUse1 tensor");
  auto host = at::floor_divide(self.device().is_cpu() ? self : self.cpu(),
                               other.device().is_cpu() ? other : other.cpu());
  auto out = at::empty(host.sizes(), self.options().device(dev).dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor remainder_tensor_op(const at::Tensor& self, const at::Tensor& other) {
  const auto dev = self.device().type() == c10::kPrivateUse1 ? self.device() : other.device();
  TORCH_CHECK(dev.type() == c10::kPrivateUse1,
              "GaudiRT: remainder requires PrivateUse1 tensor");
  auto host = at::remainder(self.device().is_cpu() ? self : self.cpu(),
                            other.device().is_cpu() ? other : other.cpu());
  auto out = at::empty(host.sizes(), self.options().device(dev).dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor& remainder_tensor_out_op(const at::Tensor& self, const at::Tensor& other,
                                    at::Tensor& out) {
  return copy_inplace(out, remainder_tensor_op(self, other));
}

at::Tensor remainder_scalar_op(const at::Tensor& self, const at::Scalar& other) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: remainder requires PrivateUse1 tensor");
  auto host = at::remainder(self.cpu(), other);
  auto out = at::empty(host.sizes(), self.options().dtype(host.scalar_type()));
  if (out.numel()) copy(out, host, /*non_blocking=*/false);
  return out;
}

at::Tensor& remainder_scalar_out_op(const at::Tensor& self, const at::Scalar& other,
                                    at::Tensor& out) {
  return copy_inplace(out, remainder_scalar_op(self, other));
}

template <typename BuildFn>
void launch_typed_cold_recipe(const std::string& prefix, const std::string& raw_signature,
                              const std::vector<std::pair<at::Tensor, synDataType>>& inputs,
                              const std::vector<std::pair<at::Tensor, synDataType>>& outputs,
                              BuildFn&& build_fn) {
  auto ctx = current();
  auto stream = ctx->stream();
  for (const auto& [t, _] : inputs) {
    TORCH_CHECK(t.device().type() == c10::kPrivateUse1 && t.device().index() == ctx->device_index &&
                t.is_contiguous(),
                "GaudiRT: typed cold recipe inputs must be contiguous on the active device");
    TORCH_CHECK(address_of(t, *ctx) % BlockCachingAllocator::kAlignment == 0,
                "GaudiRT: typed cold recipe input must be aligned");
  }
  for (const auto& [t, _] : outputs) {
    TORCH_CHECK(t.device().type() == c10::kPrivateUse1 && t.device().index() == ctx->device_index &&
                t.is_contiguous(),
                "GaudiRT: typed cold recipe outputs must be contiguous on the active device");
    TORCH_CHECK(address_of(t, *ctx) % BlockCachingAllocator::kAlignment == 0,
                "GaudiRT: typed cold recipe output must be aligned");
  }
  const std::string key = sha_recipe_key((prefix + "_").c_str(), raw_signature);
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &get_or_compile_cold_recipe(
        *ctx, key, inputs.size() + outputs.size(), [&](SynapseGraphBuilder& builder) {
          std::vector<synTensor> syn_inputs;
          std::vector<synTensor> syn_outputs;
          syn_inputs.reserve(inputs.size());
          syn_outputs.reserve(outputs.size());
          int ext_idx = 0;
          for (const auto& [t, syn_dt] : inputs) {
            syn_inputs.push_back(builder.tensor(syn_dt, to_syn_dims(t), ext_idx++));
          }
          for (const auto& [t, syn_dt] : outputs) {
            syn_outputs.push_back(builder.tensor(syn_dt, to_syn_dims(t), ext_idx++));
          }
          build_fn(builder, syn_inputs, syn_outputs);
        });
  }
  std::vector<uint64_t> addrs;
  addrs.reserve(inputs.size() + outputs.size());
  for (const auto& [t, _] : inputs) addrs.push_back(address_of(t, *ctx));
  for (const auto& [t, _] : outputs) addrs.push_back(address_of(t, *ctx));
  launch_cold_recipe_addrs(*ctx, stream, *recipe, addrs, prefix.c_str());
}

}  // namespace

at::Tensor transpose_3d_kn_op(const at::Tensor& input) {
  TORCH_CHECK(input.dim() == 3 && input.is_contiguous() && input.numel() > 0,
              "GaudiRT: transpose_3d_kn requires a nonempty contiguous 3D tensor");
  synDataType syn_dt = syn_type_na;
  switch (input.scalar_type()) {
    case at::kByte:
    case at::kChar:
    case at::kFloat8_e4m3fn:
    case at::kFloat8_e8m0fnu:
      syn_dt = syn_type_uint8;
      break;
    case at::kBFloat16:
      syn_dt = syn_type_bf16;
      break;
    case at::kFloat:
      syn_dt = syn_type_float;
      break;
    default:
      TORCH_CHECK(false, "GaudiRT: transpose_3d_kn unsupported dtype ", input.scalar_type());
  }
  const int64_t e = input.size(0);
  const int64_t n = input.size(1);
  const int64_t k = input.size(2);
  auto out = at::empty({e, k, n}, input.options());
  const std::string sig = "transpose_3d_kn_v1:" + std::to_string(static_cast<int>(syn_dt)) + ":" +
                          std::to_string(e) + "x" + std::to_string(n) + "x" + std::to_string(k);
  launch_typed_cold_recipe(
      "transpose_3d_kn", sig, {{input, syn_dt}}, {{out, syn_dt}},
      [](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
         const std::vector<synTensor>& out_t) {
        synTransposeParams tp{};
        tp.tensorDim = 3;
        tp.permutation[0] = TPD_Width;
        tp.permutation[1] = TPD_Channel;
        tp.permutation[2] = TPD_Height;
        builder.node(NodeSpec{"transpose", {in[0]}, {out_t[0]}, tp});
      });
  return out;
}

at::Tensor mxfp4_col_exp_op(const at::Tensor& scales_kn) {
  TORCH_CHECK(scales_kn.dim() == 3 && scales_kn.is_contiguous() && scales_kn.numel() > 0 &&
              (scales_kn.scalar_type() == at::kByte ||
               scales_kn.scalar_type() == at::kFloat8_e8m0fnu),
              "GaudiRT: mxfp4_col_exp requires contiguous 3D uint8/e8m0 [E, K/32, N] scales");
  const int64_t e = scales_kn.size(0);
  const int64_t kg = scales_kn.size(1);
  const int64_t n = scales_kn.size(2);
  auto out = at::empty({e, n}, scales_kn.options().dtype(at::kByte));
  const std::string sig = "mxfp4_col_exp_v1:" + std::to_string(e) + "x" + std::to_string(kg) +
                          "x" + std::to_string(n);
  launch_typed_cold_recipe(
      "mxfp4_col_exp", sig, {{scales_kn, syn_type_uint8}}, {{out, syn_type_uint8}},
      [](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
         const std::vector<synTensor>& out_t) {
        builder.node(NodeSpec{"gk_mxfp4_col_exp_u8_v1", {in[0]}, {out_t[0]}, std::monostate{}});
      });
  return out;
}

at::Tensor dequant_fp8_g32_to_bf16_op(const at::Tensor& weight_fp8,
                                      const at::Tensor& scales_e8m0) {
  TORCH_CHECK(weight_fp8.dim() == 2 && weight_fp8.is_contiguous() &&
              (weight_fp8.scalar_type() == at::kFloat8_e4m3fn ||
               weight_fp8.scalar_type() == at::kByte),
              "GaudiRT: dequant_fp8_g32_to_bf16 requires contiguous 2D fp8_e4m3fn/uint8 weight");
  TORCH_CHECK(scales_e8m0.dim() == 2 && scales_e8m0.is_contiguous() &&
              (scales_e8m0.scalar_type() == at::kFloat8_e8m0fnu ||
               scales_e8m0.scalar_type() == at::kByte),
              "GaudiRT: dequant_fp8_g32_to_bf16 requires contiguous 2D e8m0/uint8 scales");
  const int64_t n = weight_fp8.size(0);
  const int64_t k = weight_fp8.size(1);
  TORCH_CHECK(n > 0 && k > 0 && (n % 32) == 0 && (k % 32) == 0 &&
              scales_e8m0.size(0) == n / 32 && scales_e8m0.size(1) == k / 32,
              "GaudiRT: dequant_fp8_g32_to_bf16 shape mismatch");
  auto out = at::empty({n, k}, weight_fp8.options().dtype(at::kBFloat16));
  const std::string sig = "dequant_fp8_g32_v1:" + std::to_string(n) + "x" + std::to_string(k);
  launch_typed_cold_recipe(
      "dequant_fp8_g32", sig,
      {{weight_fp8, syn_type_uint8}, {scales_e8m0, syn_type_uint8}},
      {{out, syn_type_bf16}},
      [](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
         const std::vector<synTensor>& out_t) {
        builder.node(
            NodeSpec{"gk_dequant_fp8_g32_bf16_v1", {in[0], in[1]}, {out_t[0]}, std::monostate{}});
      });
  return out;
}

at::Tensor relu_op(const at::Tensor& self) {
  return clamp_min_op(self, at::Scalar(0));
}

at::Tensor& relu_inplace_op(at::Tensor& self) {
  auto out = clamp_min_op(self, at::Scalar(0));
  self.copy_(out);
  return self;
}

at::Tensor elu_op(const at::Tensor& self, const at::Scalar& alpha, const at::Scalar& scale,
                  const at::Scalar& input_scale) {
  TORCH_CHECK(self.device().is_privateuseone(), "GaudiRT: elu requires PrivateUse1 tensor");
  const auto orig_dtype = self.scalar_type();
  at::Tensor x = (orig_dtype == at::kFloat) ? self : self.to(at::kFloat);
  const double a = alpha.toDouble();
  const double s = scale.toDouble();
  const double is = input_scale.toDouble();
  at::Tensor pos = (s == 1.0) ? x : at::mul(x, s);
  at::Tensor neg_in = (is == 1.0) ? x : at::mul(x, is);
  at::Tensor neg = at::mul(at::sub(at::exp(neg_in), 1.0), s * a);
  at::Tensor out = at::where(at::gt(x, 0.0), pos, neg);
  return (orig_dtype == at::kFloat) ? out : out.to(orig_dtype);
}

at::Tensor& elu_out_op(const at::Tensor& self, const at::Scalar& alpha, const at::Scalar& scale,
                       const at::Scalar& input_scale, at::Tensor& out) {
  at::Tensor res = elu_op(self, alpha, scale, input_scale);
  out.resize_(res.sizes());
  out.copy_(res);
  return out;
}

std::tuple<at::Tensor, at::Tensor> sort_stable_op(const at::Tensor& self,
                                                  std::optional<bool> stable,
                                                  int64_t dim, bool descending) {
  TORCH_CHECK(self.device().is_privateuseone(), "GaudiRT: sort requires PrivateUse1 tensor");
  auto [vals, idx] = at::sort(self.cpu(), stable, dim, descending);
  return {vals.to(self.device()), idx.to(self.device())};
}

std::tuple<at::Tensor&, at::Tensor&> sort_values_stable_op(const at::Tensor& self,
                                                           std::optional<bool> stable,
                                                           int64_t dim, bool descending,
                                                           at::Tensor& values,
                                                           at::Tensor& indices) {
  TORCH_CHECK(self.device().is_privateuseone(), "GaudiRT: sort requires PrivateUse1 tensor");
  auto [vals, idx] = at::sort(self.cpu(), stable, dim, descending);
  values.resize_(vals.sizes());
  indices.resize_(idx.sizes());
  values.copy_(vals.to(self.device()));
  indices.copy_(idx.to(self.device()));
  return {values, indices};
}

std::tuple<at::Tensor, at::Tensor> sort_op(const at::Tensor& self, int64_t dim, bool descending) {
  return sort_stable_op(self, std::nullopt, dim, descending);
}

std::tuple<at::Tensor&, at::Tensor&> sort_values_op(const at::Tensor& self, int64_t dim,
                                                    bool descending, at::Tensor& values,
                                                    at::Tensor& indices) {
  return sort_values_stable_op(self, std::nullopt, dim, descending, values, indices);
}

at::Tensor apply_rope_op(const at::Tensor& x, const at::Tensor& sin, const at::Tensor& cos,
                         int64_t mode) {
  TORCH_CHECK(x.device().is_privateuseone() && sin.device() == x.device() && cos.device() == x.device(),
              "GaudiRT apply_rope: x, sin, cos must be on the same PrivateUse1 device");
  TORCH_CHECK(x.dim() >= 2 && x.dim() <= 4 && sin.dim() == x.dim() && cos.dim() == x.dim(),
              "GaudiRT apply_rope: expected matching 2D..4D tensors, got x=", x.sizes(),
              " sin=", sin.sizes(), " cos=", cos.sizes());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
              "GaudiRT apply_rope: supports BF16 or FP32");
  TORCH_CHECK(mode == 0 || mode == 1, "GaudiRT apply_rope: mode must be 0 (blockwise) or 1 (pairwise)");
  if (!x.numel()) return at::empty(x.sizes(), x.options());

  at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  at::Tensor s_c = (sin.scalar_type() == x.scalar_type()) ? sin : sin.to(x.scalar_type());
  at::Tensor c_c = (cos.scalar_type() == x.scalar_type()) ? cos : cos.to(x.scalar_type());
  if (!s_c.is_contiguous()) s_c = s_c.contiguous();
  if (!c_c.is_contiguous()) c_c = c_c.contiguous();
  auto out = at::empty(x_c.sizes(), x_c.options());

  const auto x_syn = to_syn_dims(x_c);
  const auto s_syn = to_syn_dims(s_c);
  const auto c_syn = to_syn_dims(c_c);
  const auto type = cast_type(x_c.scalar_type());
  std::ostringstream sig;
  sig << "rope_st2_v1:" << type.name << ":" << mode << ":"
      << format_dims_key(x_syn) << ":" << format_dims_key(s_syn) << ":" << format_dims_key(c_syn);
  ns_RoPESt2::ParamsV2 p{};
  p.offset = 0;
  p.mode = (mode == 1) ? ROTARY_POS_EMBEDDING_MODE_PAIRWISE : ROTARY_POS_EMBEDDING_MODE_BLOCKWISE;
  std::vector<unsigned char> p_bytes(sizeof(p));
  std::memcpy(p_bytes.data(), &p, sizeof(p));
  launch_cold_recipe(
      "cold_rope_st2", sig.str(), {x_c, s_c, c_c}, {out},
      [&](SynapseGraphBuilder& builder, const std::vector<synTensor>& in,
          const std::vector<synTensor>& out_t) {
        builder.node(NodeSpec{"rotary_pos_embedding_fwd_" + std::string(type.name),
                              {in[0], in[1], in[2]}, {out_t[0]}, p_bytes});
      });
  return out;
}

}  // namespace gaudirt::generic

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("record_stream", TORCH_FN(gaudirt::generic::record_stream));
  m.impl("copy_", TORCH_FN(gaudirt::generic::copy));
  m.impl("empty.memory_format", TORCH_FN(gaudirt::generic::empty));
  m.impl("empty_strided", TORCH_FN(gaudirt::generic::empty_strided));
  m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
  m.impl("view", TORCH_FN(at::native::view));
  m.impl("_reshape_alias", TORCH_FN(at::native::_reshape_alias));
  m.impl("unfold", TORCH_FN(gaudirt::generic::unfold_op));
  m.impl("set_.source_Storage_storage_offset", TORCH_FN(gaudirt::generic::set_storage));
  m.impl("fill_.Scalar", TORCH_FN(gaudirt::generic::fill));
  m.impl("zero_", TORCH_FN(gaudirt::generic::zero));
  m.impl("cat", TORCH_FN(gaudirt::generic::cat));
  m.impl("cat.out", TORCH_FN(gaudirt::generic::cat_out));
  m.impl("arange.start_out", TORCH_FN(gaudirt::generic::arange_out));
  m.impl("arange.out", TORCH_FN(gaudirt::generic::arange_end_out));
  m.impl("linspace.out", TORCH_FN(gaudirt::generic::linspace_out_op));
  m.impl("mm", TORCH_FN(gaudirt::generic::mm_op));
  m.impl("mm.out", TORCH_FN(gaudirt::generic::mm_out_op));
  m.impl("bmm", TORCH_FN(gaudirt::generic::bmm_op));
  m.impl("bmm.out", TORCH_FN(gaudirt::generic::bmm_out_op));
  m.impl("addmm", TORCH_FN(gaudirt::generic::addmm_op));
  m.impl("addmm.out", TORCH_FN(gaudirt::generic::addmm_out_op));
  m.impl("eq.Tensor", TORCH_FN(gaudirt::generic::eq_tensor));
  m.impl("eq.Scalar", TORCH_FN(gaudirt::generic::eq_scalar));
  m.impl("ne.Tensor", TORCH_FN(gaudirt::generic::ne_tensor));
  m.impl("ne.Scalar", TORCH_FN(gaudirt::generic::ne_scalar));
  m.impl("lt.Tensor", TORCH_FN(gaudirt::generic::lt_tensor));
  m.impl("lt.Scalar", TORCH_FN(gaudirt::generic::lt_scalar));
  m.impl("le.Tensor", TORCH_FN(gaudirt::generic::le_tensor));
  m.impl("le.Scalar", TORCH_FN(gaudirt::generic::le_scalar));
  m.impl("gt.Tensor", TORCH_FN(gaudirt::generic::gt_tensor));
  m.impl("gt.Scalar", TORCH_FN(gaudirt::generic::gt_scalar));
  m.impl("ge.Tensor", TORCH_FN(gaudirt::generic::ge_tensor));
  m.impl("ge.Scalar", TORCH_FN(gaudirt::generic::ge_scalar));
  m.impl("sub.Tensor", TORCH_FN(gaudirt::generic::subtract));
  m.impl("sub.Scalar", TORCH_FN(gaudirt::generic::subtract_scalar));
  m.impl("sub.out", TORCH_FN(gaudirt::generic::subtract_out));
  m.impl("sub.Scalar_out", TORCH_FN(gaudirt::generic::subtract_scalar_out));
  m.impl("sub_.Tensor", TORCH_FN(gaudirt::generic::sub_inplace));
  m.impl("sub_.Scalar", TORCH_FN(gaudirt::generic::sub_scalar_inplace));
  m.impl("add.Tensor", TORCH_FN(gaudirt::generic::add));
  m.impl("add.Scalar", TORCH_FN(gaudirt::generic::add_scalar));
  m.impl("add.out", TORCH_FN(gaudirt::generic::add_out));
  m.impl("add.Scalar_out", TORCH_FN(gaudirt::generic::add_scalar_out));
  m.impl("add_.Tensor", TORCH_FN(gaudirt::generic::add_inplace));
  m.impl("add_.Scalar", TORCH_FN(gaudirt::generic::add_scalar_inplace));
  m.impl("mul.Tensor", TORCH_FN(gaudirt::generic::mul_tensor));
  m.impl("mul.Scalar", TORCH_FN(gaudirt::generic::mul_scalar));
  m.impl("mul_.Tensor", TORCH_FN(gaudirt::generic::mul_inplace));
  m.impl("mul_.Scalar", TORCH_FN(gaudirt::generic::mul_scalar_inplace));
  m.impl("mul.out", TORCH_FN(gaudirt::generic::mul_out));
  m.impl("div.Tensor", TORCH_FN(gaudirt::generic::div_tensor));
  m.impl("div.Scalar", TORCH_FN(gaudirt::generic::div_scalar));
  m.impl("div_.Tensor", TORCH_FN(gaudirt::generic::div_inplace));
  m.impl("div_.Scalar", TORCH_FN(gaudirt::generic::div_scalar_inplace));
  m.impl("div.out", TORCH_FN(gaudirt::generic::div_out));
  m.impl("floor_divide", TORCH_FN(gaudirt::generic::floor_divide_op));
  m.impl("remainder.Tensor", TORCH_FN(gaudirt::generic::remainder_tensor_op));
  m.impl("remainder.Tensor_out", TORCH_FN(gaudirt::generic::remainder_tensor_out_op));
  m.impl("remainder.Scalar", TORCH_FN(gaudirt::generic::remainder_scalar_op));
  m.impl("remainder.Scalar_out", TORCH_FN(gaudirt::generic::remainder_scalar_out_op));
  m.impl("minimum", TORCH_FN(gaudirt::generic::minimum_op));
  m.impl("maximum", TORCH_FN(gaudirt::generic::maximum_op));
  m.impl("logical_and", TORCH_FN(gaudirt::generic::logical_and_op));
  m.impl("logical_or", TORCH_FN(gaudirt::generic::logical_or_op));
  m.impl("logical_not", TORCH_FN(gaudirt::generic::logical_not_op));
  m.impl("bitwise_and.Tensor", TORCH_FN(gaudirt::generic::bitwise_and_op));
  m.impl("bitwise_or.Tensor", TORCH_FN(gaudirt::generic::bitwise_or_op));
  m.impl("bitwise_not", TORCH_FN(gaudirt::generic::bitwise_not_op));
  m.impl("bitwise_not.out", TORCH_FN(gaudirt::generic::bitwise_not_out_op));
  m.impl("tanh", TORCH_FN(gaudirt::generic::tanh_op));
  m.impl("tanh_", TORCH_FN(gaudirt::generic::tanh_inplace));
  m.impl("sigmoid", TORCH_FN(gaudirt::generic::sigmoid_op));
  m.impl("sigmoid_", TORCH_FN(gaudirt::generic::sigmoid_inplace));
  m.impl("exp", TORCH_FN(gaudirt::generic::exp_op));
  m.impl("exp_", TORCH_FN(gaudirt::generic::exp_inplace));
  m.impl("exp.out", TORCH_FN(gaudirt::generic::exp_out_op));
  m.impl("cos", TORCH_FN(gaudirt::generic::cos_op));
  m.impl("cos.out", TORCH_FN(gaudirt::generic::cos_out_op));
  m.impl("sin", TORCH_FN(gaudirt::generic::sin_op));
  m.impl("sin.out", TORCH_FN(gaudirt::generic::sin_out_op));
  m.impl("log", TORCH_FN(gaudirt::generic::log_op));
  m.impl("log.out", TORCH_FN(gaudirt::generic::log_out_op));
  m.impl("reciprocal", TORCH_FN(gaudirt::generic::reciprocal_op));
  m.impl("reciprocal.out", TORCH_FN(gaudirt::generic::reciprocal_out_op));
  m.impl("pow.Tensor_Scalar", TORCH_FN(gaudirt::generic::pow_tensor_scalar_op));
  m.impl("pow.Tensor_Scalar_out", TORCH_FN(gaudirt::generic::pow_tensor_scalar_out_op));
  m.impl("pow.Scalar", TORCH_FN(gaudirt::generic::pow_scalar_tensor_op));
  m.impl("pow.Scalar_out", TORCH_FN(gaudirt::generic::pow_scalar_tensor_out_op));
  m.impl("silu", TORCH_FN(gaudirt::generic::silu_op));
  m.impl("silu_", TORCH_FN(gaudirt::generic::silu_inplace));
  m.impl("rsqrt", TORCH_FN(gaudirt::generic::rsqrt_op));
  m.impl("rsqrt_", TORCH_FN(gaudirt::generic::rsqrt_inplace));
  m.impl("sqrt", TORCH_FN(gaudirt::generic::sqrt_op));
  m.impl("sqrt_", TORCH_FN(gaudirt::generic::sqrt_inplace));
  m.impl("neg", TORCH_FN(gaudirt::generic::neg_op));
  m.impl("neg_", TORCH_FN(gaudirt::generic::neg_inplace));
  m.impl("abs", TORCH_FN(gaudirt::generic::abs_op));
  m.impl("abs_", TORCH_FN(gaudirt::generic::abs_inplace));
  m.impl("abs.out", TORCH_FN(gaudirt::generic::abs_out_op));
  m.impl("gelu", TORCH_FN(gaudirt::generic::gelu_op));
  m.impl("isnan", TORCH_FN(gaudirt::generic::isnan_op));
  m.impl("isinf", TORCH_FN(gaudirt::generic::isinf_op));
  m.impl("isfinite", TORCH_FN(gaudirt::generic::isfinite_op));
  m.impl("clamp", TORCH_FN(gaudirt::generic::clamp_op));
  m.impl("clamp_", TORCH_FN(gaudirt::generic::clamp_inplace));
  m.impl("clamp.out", TORCH_FN(gaudirt::generic::clamp_out_op));
  m.impl("clamp_min", TORCH_FN(gaudirt::generic::clamp_min_op));
  m.impl("clamp_max", TORCH_FN(gaudirt::generic::clamp_max_op));
  m.impl("softmax.int", TORCH_FN(gaudirt::generic::softmax_int_op));
  m.impl("_softmax", TORCH_FN(gaudirt::generic::_softmax_op));
  m.impl("log_softmax.int", TORCH_FN(gaudirt::generic::log_softmax_int_op));
  m.impl("_log_softmax", TORCH_FN(gaudirt::generic::_log_softmax_op));
  m.impl("sum", TORCH_FN(gaudirt::generic::sum_all_op));
  m.impl("sum.dim_IntList", TORCH_FN(gaudirt::generic::sum_dim_op));
  m.impl("sum.IntList_out", TORCH_FN(gaudirt::generic::sum_IntList_out_op));
  m.impl("mean", TORCH_FN(gaudirt::generic::mean_all_op));
  m.impl("mean.dim", TORCH_FN(gaudirt::generic::mean_dim_op));
  m.impl("amax", TORCH_FN(gaudirt::generic::amax_op));
  m.impl("max", TORCH_FN(gaudirt::generic::max_all_op));
  m.impl("min", TORCH_FN(gaudirt::generic::min_all_op));
  m.impl("max.dim", TORCH_FN(gaudirt::generic::max_dim_op));
  m.impl("any", TORCH_FN(gaudirt::generic::any_op));
  m.impl("any.all_out", TORCH_FN(gaudirt::generic::any_all_out_op));
  m.impl("any.dim", TORCH_FN(gaudirt::generic::any_dim_op));
  m.impl("all", TORCH_FN(gaudirt::generic::all_op));
  m.impl("all.all_out", TORCH_FN(gaudirt::generic::all_all_out_op));
  m.impl("all.dim", TORCH_FN(gaudirt::generic::all_dim_op));
  m.impl("nonzero", TORCH_FN(gaudirt::generic::nonzero_op));
  m.impl("nonzero.out", TORCH_FN(gaudirt::generic::nonzero_out_op));
  m.impl("bincount", TORCH_FN(gaudirt::generic::bincount_op));
  m.impl("cumsum", TORCH_FN(gaudirt::generic::cumsum_op));
  m.impl("cumsum.out", TORCH_FN(gaudirt::generic::cumsum_out));
  m.impl("native_layer_norm", TORCH_FN(gaudirt::generic::native_layer_norm_op));
  m.impl("layer_norm", TORCH_FN(gaudirt::generic::layer_norm_op));
  m.impl("rms_norm", TORCH_FN(gaudirt::generic::aten_rms_norm_op));
  m.impl("where.self", TORCH_FN(gaudirt::generic::where));
  m.impl("masked_fill.Scalar", TORCH_FN(gaudirt::generic::masked_fill_scalar_op));
  m.impl("masked_fill_.Scalar", TORCH_FN(gaudirt::generic::masked_fill_scalar_inplace_op));
  m.impl("index_select", TORCH_FN(gaudirt::generic::index_select));
  m.impl("index.Tensor", TORCH_FN(gaudirt::generic::index_tensor));
  m.impl("_index_put_impl_", TORCH_FN(gaudirt::generic::index_put));
  m.impl("index_copy_", TORCH_FN(gaudirt::generic::index_copy_inplace));
  m.impl("index_fill_.int_Scalar", TORCH_FN(gaudirt::generic::index_fill_inplace));
  m.impl("index_fill.int_Scalar", TORCH_FN(gaudirt::generic::index_fill_op));
  m.impl("embedding", TORCH_FN(gaudirt::generic::embedding));
  m.impl("argmax", TORCH_FN(gaudirt::generic::argmax));
  m.impl("_local_scalar_dense", TORCH_FN(gaudirt::generic::local_scalar_dense_op));
  m.impl("count_nonzero.dim_IntList", TORCH_FN(gaudirt::generic::count_nonzero_dim_op));
  m.impl("uniform_", TORCH_FN(gaudirt::generic::uniform_op));
  m.impl("normal_", TORCH_FN(gaudirt::generic::normal_op));
  m.impl("scaled_dot_product_attention", TORCH_FN(gaudirt::generic::scaled_dot_product_attention_op));
  m.impl("convolution_overrideable", TORCH_FN(gaudirt::generic::convolution_overrideable_op));
  m.impl("upsample_nearest2d", TORCH_FN(gaudirt::generic::upsample_nearest2d_op));
  m.impl("upsample_nearest2d.out", TORCH_FN(gaudirt::generic::upsample_nearest2d_out_op));
  m.impl("_upsample_nearest_exact2d", TORCH_FN(gaudirt::generic::upsample_nearest_exact2d_op));
  m.impl("_upsample_nearest_exact2d.out", TORCH_FN(gaudirt::generic::upsample_nearest_exact2d_out_op));
  m.impl("upsample_bilinear2d", TORCH_FN(gaudirt::generic::upsample_bilinear2d_op));
  m.impl("upsample_bilinear2d.out", TORCH_FN(gaudirt::generic::upsample_bilinear2d_out_op));
  m.impl("upsample_trilinear3d", TORCH_FN(gaudirt::generic::upsample_trilinear3d_op));
  m.impl("upsample_trilinear3d.out", TORCH_FN(gaudirt::generic::upsample_trilinear3d_out_op));
  m.impl("elu", TORCH_FN(gaudirt::generic::elu_op));
  m.impl("elu.out", TORCH_FN(gaudirt::generic::elu_out_op));
  m.impl("relu", TORCH_FN(gaudirt::generic::relu_op));
  m.impl("relu_", TORCH_FN(gaudirt::generic::relu_inplace_op));
  m.impl("sort", TORCH_FN(gaudirt::generic::sort_op));
  m.impl("sort.stable", TORCH_FN(gaudirt::generic::sort_stable_op));
  m.impl("sort.values", TORCH_FN(gaudirt::generic::sort_values_op));
  m.impl("sort.values_stable", TORCH_FN(gaudirt::generic::sort_values_stable_op));
}
