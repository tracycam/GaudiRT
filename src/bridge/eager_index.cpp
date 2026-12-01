// SPDX-License-Identifier: Apache-2.0
#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "eager_copy.hpp"
#include "eager_ops.hpp"
#include "eager_index.hpp"
#include "argmax_vocab.hpp"
#include "graph_builder.hpp"
#include "layout_copy.hpp"
#include "temporaries.hpp"
#include "gaudirt/common/sha256.hpp"

#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <perf_lib_layer_params.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gaudirt::generic {
using namespace runtime;

namespace {

bool strict_index_checks_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("GAUDIRT_CHECK_INDICES");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

}  // namespace

ColdRecipe& validate_indices_recipe(Context& ctx, uint64_t max_count, bool wide) {
  const std::string key = "cold_validate_indices_v2_" + std::string(wide ? "i64_" : "i32_") +
                          std::to_string(max_count);
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  auto recipe = std::make_unique<ColdRecipe>(3);
  {
    SynapseGraphBuilder builder(key, *recipe);
    auto idx = builder.tensor(wide ? syn_type_int64 : syn_type_int32, {max_count}, 0, -1, 0, true, {1ULL});
    auto upper_i32 = builder.tensor(syn_type_int32, {1}, 1);
    auto out_f32 = builder.tensor(syn_type_float, {1}, 2);
    auto zero_i32 = builder.tensor(syn_type_int32, {1}, -1);
    ns_ConstantKernel::ParamsV3 zero_p{};
    builder.node(NodeSpec{"constant_i32", {}, {zero_i32}, zero_p});
    synTensor zero_val = zero_i32;
    synTensor upper_val = upper_i32;
    if (wide) {
      auto zero_i64 = builder.tensor(syn_type_int64, {1}, -1);
      auto upper_i64 = builder.tensor(syn_type_int64, {1}, -1);
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_ZERO;
      builder.node(NodeSpec{"cast_i32_to_i64", {zero_i32}, {zero_i64}, cast});
      builder.node(NodeSpec{"cast_i32_to_i64", {upper_i32}, {upper_i64}, cast});
      zero_val = zero_i64;
      upper_val = upper_i64;
    }
    const std::string suffix = wide ? "i64" : "i32";
    auto low = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
    auto high = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
    auto bad = builder.tensor(syn_type_uint8, {max_count}, -1, -1, 0, true, {1ULL});
    auto bad_f32 = builder.tensor(syn_type_float, {max_count}, -1, -1, 0, true, {1ULL});
    builder.node(NodeSpec{"less_fwd_" + suffix, {idx, zero_val}, {low}, {}});
    builder.node(NodeSpec{"greater_equal_fwd_" + suffix, {idx, upper_val}, {high}, {}});
    builder.node(NodeSpec{"or_fwd_u8", {low, high}, {bad}, {}});
    ns_CastKernel::ParamsV3 u8_cast{};
    u8_cast.round_mode = CAST_ROUND_HALF_NE;
    builder.node(NodeSpec{"cast_u8_to_f32", {bad}, {bad_f32}, u8_cast});
    builder.node(NodeSpec{"reduce_sum_f32", {bad_f32}, {out_f32}, ns_Reduction::Params{0}});
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT: duplicate index check recipe");
  return *it->second;
}

void validate_indices(const at::Tensor& index, int64_t upper) {
  if (!index.numel()) return;
  const uint64_t count = static_cast<uint64_t>(index.numel());
  TORCH_CHECK(count <= (1ULL << 30) && upper >= 0 && upper <= INT32_MAX,
              "GaudiRT: index dimensions exceed the supported range");
  TORCH_CHECK(index.scalar_type() == at::kInt || index.scalar_type() == at::kLong,
              "GaudiRT: index validation requires int32 or int64 indices");
  const bool wide = (index.scalar_type() == at::kLong);
  const uint64_t max_count = std::max<uint64_t>(65536ULL, std::bit_ceil(count));
  auto ctx = current();
  auto stream = ctx->stream();
  auto h2d = ctx->device.h2d_stream();
  const auto src_addr = address_of(index, *ctx);
  ctx->allocator.record_stream(src_addr, stream);
  std::unique_ptr<TemporaryDevice> staged;
  uint64_t idx_addr = src_addr;
  if (!index.is_contiguous() || src_addr % BlockCachingAllocator::kAlignment != 0) {
    staged = std::make_unique<TemporaryDevice>(*ctx, index.nbytes());
    ctx->allocator.record_stream(staged->address, stream);
    const Layout layout(index);
    dma_copy(staged->address, nullptr, src_addr, &layout, 0, count, index.element_size(),
             stream, DRAM_TO_DRAM);
    idx_addr = staged->address;
  }
  TemporaryDevice scratch(*ctx, 512);
  TemporaryHost host(*ctx, 256);
  const int32_t upper32 = static_cast<int32_t>(upper);
  std::memcpy(host.address, &upper32, sizeof(upper32));
  ctx->allocator.record_stream(scratch.address, h2d);
  auto& reusable = ctx->streams.state(active_stream_id).h2d_reusable;
  reusable.record_and_wait(stream, h2d);
  ctx->pinned.copy_h2d(scratch.address, host.address, sizeof(upper32), h2d, true);
  auto& ready = ctx->streams.state(active_stream_id).h2d_ready;
  ready.record_and_wait(h2d, stream);
  ctx->allocator.record_stream(scratch.address, stream);
  {
    std::lock_guard lock(ctx->cold_mutex);
    auto& recipe = validate_indices_recipe(*ctx, max_count, wide);
    std::unique_ptr<TemporaryDevice> workspace;
    if (recipe.workspace) workspace = std::make_unique<TemporaryDevice>(*ctx, recipe.workspace);
    auto bindings = recipe.tensors;
    bindings[0].pTensorAddress = idx_addr;
    bindings[0].tensorSize[0] = count;
    bindings[1].pTensorAddress = scratch.address;
    bindings[2].pTensorAddress = scratch.address + 256;
    TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                          workspace ? workspace->address : 0, recipe.recipe, 0) == synSuccess,
                "GaudiRT: index check launch failed");
  }
  auto d2h = ctx->device.d2h_stream();
  auto& d2h_ready = ctx->streams.state(active_stream_id).d2h_reusable;
  d2h_ready.record_and_wait(stream, d2h);
  ctx->allocator.record_stream(scratch.address, d2h);
  ctx->pinned.copy_d2h(host.address, scratch.address + 256, sizeof(float), d2h, false);
  float failures = 0.0f;
  std::memcpy(&failures, host.address, sizeof(failures));
  TORCH_CHECK(std::isfinite(failures) && failures == 0.0f, "GaudiRT: index out of bounds");
}

ColdRecipe& gather_recipe(Context& ctx, at::ScalarType src_dtype, const std::vector<uint64_t>& in_max_dims,
                          const std::vector<uint64_t>& in_min_dims, uint64_t idx_max,
                          const std::vector<uint64_t>& out_max_dims,
                          const std::vector<uint64_t>& out_min_dims, int64_t axis, bool wide_indices,
                          bool is_dynamic) {
  std::string signature = std::string(is_dynamic ? "gather_v2:" : "gather_s1:") +
                          std::to_string(static_cast<int>(src_dtype)) + ":" +
                          std::to_string(axis) + ":" + std::to_string(idx_max) + ":" +
                          std::to_string(wide_indices);
  for (auto size : in_max_dims) signature += ":" + std::to_string(size);
  const auto hash = common::sha256_bytes(reinterpret_cast<const uint8_t*>(signature.data()),
                                          signature.size());
  const std::string key = (is_dynamic ? "cold_gather_v2_" : "cold_gather_s1_") + hash;
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  auto recipe = std::make_unique<ColdRecipe>(3);
  {
    const auto type = cast_type(src_dtype);
    SynapseGraphBuilder builder("gath_" + hash.substr(0, 12), *recipe);
    synTensor in = nullptr, idx = nullptr, out = nullptr;
    if (is_dynamic) {
      in = builder.tensor(type.syn, in_max_dims, 0, -1, 0, true, in_min_dims);
      idx = builder.tensor(wide_indices ? syn_type_int64 : syn_type_int32, {idx_max}, 1, -1, 0, true,
                           {1ULL});
      out = builder.tensor(type.syn, out_max_dims, 2, -1, 0, true, out_min_dims);
    } else {
      in = builder.tensor(type.syn, in_max_dims, 0);
      idx = builder.tensor(wide_indices ? syn_type_int64 : syn_type_int32, {idx_max}, 1);
      out = builder.tensor(type.syn, out_max_dims, 2);
    }
    if (wide_indices) {
      auto idx_i32 = is_dynamic
          ? builder.tensor(syn_type_int32, {idx_max}, -1, -1, 0, true, {1ULL})
          : builder.tensor(syn_type_int32, {idx_max}, -1);
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      builder.node(NodeSpec{"cast_i64_to_i32", {idx}, {idx_i32}, cast});
      idx = idx_i32;
    }
    ns_GatherKernel::ParamsV2 params{};
    params.axis = static_cast<unsigned>(in_max_dims.size() - static_cast<size_t>(axis) - 1);
    params.batchDims = 0;
    builder.node(NodeSpec{"gather_fwd_" + std::string(type.name), {in, idx}, {out}, params});
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT: duplicate gather recipe");
  return *it->second;
}

at::Tensor index_select_impl(const at::Tensor& input, int64_t axis, const at::Tensor& index, bool validated) {
  TORCH_CHECK(input.device() == index.device() && input.device().type() == c10::kPrivateUse1 &&
              (index.scalar_type() == at::kInt || index.scalar_type() == at::kLong),
              "GaudiRT: index_select requires device int32 or int64 indices");
  TORCH_CHECK(input.dim() > 0 && input.dim() <= 5 && index.dim() <= 1,
              "GaudiRT: index_select rank is not supported");
  cast_type(input.scalar_type());
  axis = at::maybe_wrap_dim(axis, input.dim());
  const auto count = index.numel();
  if (!validated && strict_index_checks_enabled()) validate_indices(index, input.size(axis));
  std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end());
  shape[axis] = count;
  auto result = at::empty(shape, input.options());
  if (!result.numel()) return result;
  TORCH_CHECK(static_cast<uint64_t>(count) <= (1ULL << 30) &&
              static_cast<uint64_t>(input.size(axis)) <= (1ULL << 30),
              "GaudiRT: gather dimension exceeds supported range");
  auto ctx = current();
  auto source = input;
  auto source_address = address_of(source, *ctx);
  if (!source.is_contiguous() || source_address % BlockCachingAllocator::kAlignment) {
    source = at::empty(input.sizes(), input.options());
    copy(source, input, true);
  }
  auto ids = index;
  source_address = address_of(source, *ctx);
  const auto ids_address = address_of(ids, *ctx);
  const bool overlaps = ids_address < source_address + source.nbytes() &&
                        source_address < ids_address + ids.nbytes();
  if (!ids.is_contiguous() || ids_address % BlockCachingAllocator::kAlignment || overlaps) {
    auto staged = at::empty(ids.sizes(), ids.options());
    copy(staged, ids, true);
    ids = std::move(staged);
  }
  auto synapse_dims = [](const at::Tensor& shaped) {
    std::vector<uint64_t> dims(shaped.dim());
    for (int64_t dim = 0; dim < shaped.dim(); ++dim) {
      const auto size = static_cast<uint64_t>(shaped.size(shaped.dim() - dim - 1));
      TORCH_CHECK(size <= UINT32_MAX, "GaudiRT: gather dimension too large");
      dims[dim] = size;
    }
    return dims;
  };
  const auto in_dims = synapse_dims(source);
  const size_t syn_axis = static_cast<size_t>(source.dim() - axis - 1);
  // Large gathers (>64 MiB) use static shapes to avoid bit_ceil 2x upper-bound
  // inflation and multi-GiB Synapse dynamic workspace allocation.
  const bool use_dynamic = (source.nbytes() <= (64ULL << 20)) && (result.nbytes() <= (64ULL << 20));
  auto in_max_dims = in_dims;
  auto in_min_dims = in_dims;
  uint64_t idx_max = static_cast<uint64_t>(count);
  auto out_max_dims = in_dims;
  auto out_min_dims = in_dims;
  out_max_dims[syn_axis] = idx_max;
  if (use_dynamic) {
    const uint64_t other_elems =
        std::max<uint64_t>(1ULL, static_cast<uint64_t>(source.numel()) / std::max<uint64_t>(1ULL, in_dims[syn_axis]));
    const uint64_t elem_bytes = std::max<uint64_t>(1ULL, static_cast<uint64_t>(source.element_size()));
    const uint64_t budget_cap = (32ULL << 20) / std::max<uint64_t>(1ULL, other_elems * elem_bytes);
    const uint64_t min_dyn_cap = std::min<uint64_t>(65536ULL, std::max<uint64_t>(1ULL, budget_cap));
    in_max_dims[syn_axis] = std::max<uint64_t>(min_dyn_cap, std::bit_ceil(in_dims[syn_axis]));
    in_min_dims[syn_axis] = 1ULL;
    idx_max = std::max<uint64_t>(min_dyn_cap, std::bit_ceil(static_cast<uint64_t>(count)));
    out_max_dims[syn_axis] = idx_max;
    out_min_dims[syn_axis] = 1ULL;
  }
  std::lock_guard lock(ctx->cold_mutex);
  auto& recipe = gather_recipe(*ctx, source.scalar_type(), in_max_dims, in_min_dims, idx_max,
                               out_max_dims, out_min_dims, axis, ids.scalar_type() == at::kLong,
                               use_dynamic);
  auto stream = ctx->stream();
  auto bindings = recipe.tensors;
  bindings[0].pTensorAddress = address_of(source, *ctx);
  for (int64_t d = 0; d < source.dim(); ++d) {
    bindings[0].tensorSize[d] = static_cast<uint64_t>(source.size(source.dim() - d - 1));
  }
  bindings[1].pTensorAddress = address_of(ids, *ctx);
  bindings[1].tensorSize[0] = static_cast<uint64_t>(count);
  bindings[2].pTensorAddress = address_of(result, *ctx);
  for (int64_t d = 0; d < result.dim(); ++d) {
    bindings[2].tensorSize[d] = static_cast<uint64_t>(result.size(result.dim() - d - 1));
  }
  for (const auto& binding : bindings) ctx->allocator.record_stream(binding.pTensorAddress, stream);
  std::unique_ptr<TemporaryDevice> workspace;
  if (recipe.workspace) workspace = std::make_unique<TemporaryDevice>(*ctx, recipe.workspace);
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                        workspace ? workspace->address : 0, recipe.recipe, 0) == synSuccess,
              "GaudiRT: gather launch failed");
  return result;
}

at::Tensor index_select(const at::Tensor& input, int64_t axis, const at::Tensor& index) {
  return index_select_impl(input, axis, index, false);
}

at::Tensor index_select_validated(const at::Tensor& input, int64_t axis, const at::Tensor& index) {
  return index_select_impl(input, axis, index, true);
}

ColdRecipe& index_put_recipe(Context& ctx, uint32_t slots, bool wide_indices) {
  const auto key = "cold_index_put_i64_v2_" + std::to_string(slots) +
                   (wide_indices ? "_idx64" : "_idx32");
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  auto compiled = std::make_unique<ColdRecipe>(3);
  {
    constexpr uint64_t kMaxIndexPutCount = 4096;
    SynapseGraphBuilder builder("iput_" + key.substr(19), *compiled);
    auto idx = builder.tensor(wide_indices ? syn_type_int64 : syn_type_int32, {kMaxIndexPutCount}, 0,
                              -1, 0, true, {1ULL});
    auto vals = builder.tensor(syn_type_int32, {2, kMaxIndexPutCount}, 1, -1, 0, true, {2ULL, 1ULL});
    auto out = builder.tensor(syn_type_int32, {2, slots}, 2);
    if (wide_indices) {
      auto idx_i32 = builder.tensor(syn_type_int32, {kMaxIndexPutCount}, -1, -1, 0, true, {1ULL});
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      builder.node(NodeSpec{"cast_i64_to_i32", {idx}, {idx_i32}, cast});
      idx = idx_i32;
    }
    builder.node(NodeSpec{"gk_index_put_i64_v1", {idx, vals}, {out}, static_cast<int32_t>(slots)});
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(compiled));
  TORCH_CHECK(inserted, "GaudiRT index put: duplicate recipe");
  return *it->second;
}

at::Tensor index_tensor(const at::Tensor& input, const c10::List<std::optional<at::Tensor>>& indices) {
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1,
              "GaudiRT: index requires PrivateUse1 tensor");
  TORCH_CHECK(input.dim() > 0 && input.dim() <= 5 && indices.size() <= static_cast<size_t>(input.dim()),
              "GaudiRT: index rank or indices count is not supported");
  std::vector<int64_t> axis_list;
  std::vector<at::Tensor> index_list;
  for (size_t i = 0; i < indices.size(); ++i) {
    const auto& opt = indices.get(i);
    if (opt.has_value() && opt->defined()) {
      axis_list.push_back(static_cast<int64_t>(i));
      index_list.push_back(*opt);
    }
  }
  TORCH_CHECK(!axis_list.empty(), "GaudiRT: index requires at least one tensor index");
  if (axis_list.size() == 1) {
    const int64_t axis = axis_list[0];
    at::Tensor idx = index_list[0];
    if (idx.scalar_type() == at::kBool) {
      if (idx.device().is_cpu()) {
        auto dev_idx = at::empty(idx.sizes(), idx.options().device(input.device()));
        copy(dev_idx, idx, false);
        idx = std::move(dev_idx);
      }
      if (idx.dim() == 1) {
        TORCH_CHECK(idx.size(0) == input.size(axis),
                    "GaudiRT: boolean mask length mismatch along axis ", axis);
        auto nz = at::nonzero(idx).reshape({-1});
        return gaudirt::generic::index_select(input, axis, nz);
      }
      TORCH_CHECK(axis == 0 && idx.sizes() == input.sizes(),
                  "GaudiRT: multi-dim boolean index must match tensor shape");
      auto src_c = input.is_contiguous() ? input : input.contiguous();
      auto mask_c = idx.is_contiguous() ? idx : idx.contiguous();
      auto nz = at::nonzero(mask_c.reshape({-1})).reshape({-1});
      return gaudirt::generic::index_select(src_c.reshape({-1}), 0, nz);
    }
    TORCH_CHECK(idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong,
                "GaudiRT: index supports int32/int64 tensor index");
    if (idx.device().is_cpu()) {
      auto dev_idx = at::empty(idx.sizes(), idx.options().device(input.device()));
      copy(dev_idx, idx, false);
      idx = std::move(dev_idx);
    }
    const auto idx_sizes = idx.sizes().vec();
    auto idx_1d = idx.dim() == 0 ? idx.reshape({1}) : idx.contiguous().reshape({-1});
    auto out = gaudirt::generic::index_select(input, axis, idx_1d);
    if (idx.dim() == 0) {
      return out.squeeze(axis);
    }
    if (idx.dim() == 1) {
      return out;
    }
    std::vector<int64_t> out_shape;
    out_shape.reserve(static_cast<size_t>(input.dim() - 1 + idx.dim()));
    for (int64_t d = 0; d < axis; ++d) {
      out_shape.push_back(input.size(d));
    }
    for (int64_t s : idx_sizes) {
      out_shape.push_back(s);
    }
    for (int64_t d = axis + 1; d < input.dim(); ++d) {
      out_shape.push_back(input.size(d));
    }
    return out.reshape(out_shape);
  }

  // Multi-axis leading integer indexing: `table[rows, cols, ...]` linearizes the
  // leading contiguous axes into one flat index and delegates to `index_select`.
  const size_t k = axis_list.size();
  int64_t common_len = -1;
  bool all_scalar = true;
  for (size_t i = 0; i < k; ++i) {
    TORCH_CHECK(axis_list[i] == static_cast<int64_t>(i),
                "GaudiRT: multi-axis index requires contiguous leading axes (got axis ",
                axis_list[i], " at position ", i, ")");
    const auto& idx = index_list[i];
    TORCH_CHECK(idx.dim() <= 1 && (idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong),
                "GaudiRT: multi-axis index supports 0-D or 1-D int32/int64 indices");
    if (idx.dim() == 1) {
      all_scalar = false;
      if (common_len < 0) {
        common_len = idx.size(0);
      } else {
        TORCH_CHECK(idx.size(0) == common_len || idx.size(0) == 1 || common_len == 1,
                    "GaudiRT: multi-axis index lengths must match or broadcast");
        common_len = std::max(common_len, idx.size(0));
      }
    }
  }
  const int64_t target_len = all_scalar ? 1 : common_len;
  auto src = input;
  if (!src.is_contiguous()) {
    src = at::empty(input.sizes(), input.options());
    copy(src, input, true);
  }
  auto to_dev_1d_long = [&](const at::Tensor& t) -> at::Tensor {
    auto wide = t.to(at::kLong);
    if (wide.device().is_cpu()) {
      auto dev = at::empty(wide.sizes(), wide.options().device(input.device()));
      copy(dev, wide, false);
      wide = std::move(dev);
    }
    if (wide.dim() == 0) {
      wide = wide.reshape({1});
    }
    if (wide.size(0) != target_len) {
      wide = wide.expand({target_len});
    }
    return wide;
  };
  at::Tensor linear = to_dev_1d_long(index_list[0]);
  int64_t lead_numel = src.size(0);
  for (size_t i = 1; i < k; ++i) {
    const int64_t dim_i = src.size(static_cast<int64_t>(i));
    linear = linear * dim_i + to_dev_1d_long(index_list[i]);
    lead_numel *= dim_i;
  }
  std::vector<int64_t> flat_shape;
  flat_shape.reserve(static_cast<size_t>(src.dim() - static_cast<int64_t>(k) + 1));
  flat_shape.push_back(lead_numel);
  for (int64_t d = static_cast<int64_t>(k); d < src.dim(); ++d) {
    flat_shape.push_back(src.size(d));
  }
  auto out = gaudirt::generic::index_select(src.reshape(flat_shape), 0, linear);
  return all_scalar ? out.squeeze(0) : out;
}

// `self[mask] = values`, 1-D mask over the first dimension, all on the device.
// The true rows, in order, take the rows of `values` (one row broadcasts to all
// of them); the running count of true rows is an `aten::cumsum` over the mask,
// the row selection is one `index_select`, and the write is a masked copy. No
// branch reads the mask, so this costs a handful of small kernels and never
// synchronises the stream.
at::Tensor& index_put_mask(at::Tensor& self, const at::Tensor& mask,
                           const at::Tensor& values) {
  at::Tensor v = values.device().is_cpu() ? values.to(self.options()) : values;
  if (v.scalar_type() != self.scalar_type()) v = v.to(self.scalar_type());
  std::vector<int64_t> cond_shape(static_cast<size_t>(self.dim()), 1);
  cond_shape[0] = self.size(0);
  auto cond = mask.reshape(cond_shape).expand(self.sizes());
  if (v.dim() == 0) {
    auto merged = gaudirt::generic::where(cond, v.expand(self.sizes()), self);
    copy(self, merged, true);
    return self;
  }
  if (v.dim() == self.dim() - 1) v = v.unsqueeze(0);
  TORCH_CHECK(v.dim() == self.dim(),
              "GaudiRT: a boolean index put value must broadcast to [true rows] plus the "
              "tensor's trailing dimensions (value ", v.sizes(), " for self ", self.sizes(), ")");
  for (int64_t d = 1; d < self.dim(); ++d)
    TORCH_CHECK(v.size(d) == self.size(d),
                "GaudiRT: a boolean index put value must match dimension ", d, " (value ",
                v.sizes(), " for self ", self.sizes(), ")");
  const int64_t rows = v.size(0);
  // A value with no rows is the all-false mask's write: nothing to do. A single
  // row is every true row's value, so one masked copy is the whole write.
  if (rows == 0) return self;
  if (rows == 1) {
    auto merged = gaudirt::generic::where(cond, v.expand(self.sizes()), self);
    copy(self, merged, true);
    return self;
  }
  // One value row per true position: row r of `values` is the (r+1)-th true row
  // of self, so the rank of every row is its inclusive mask count minus one.
  const int64_t count = self.size(0);
  auto flat = mask.reshape({count});
  auto ranks = gaudirt::generic::cumsum_op(flat.to(at::kInt), 0, std::nullopt) - 1;
  ranks = ranks.clamp(0, rows - 1);
  auto zero = at::zeros({count}, ranks.options());
  auto gather = gaudirt::generic::where(flat, ranks, zero);
  auto picked = gaudirt::generic::index_select(v, 0, gather);
  auto merged = gaudirt::generic::where(cond, picked, self);
  copy(self, merged, true);
  return self;
}

// Advanced indexing with one 1-D index per leading axis: `table[rows, cols] = v`
// and its 3-D neighbours, which SGLang's request table writes on every decode
// step (`req_to_token[req_pool_idx, :len] = ...`). The indices linearize to one
// flat position over the contiguous tensor and the single-axis path does the
// copies, so this costs one index chain and the same write loop.
at::Tensor& index_put_leading_axes(at::Tensor& self, const std::vector<int64_t>& axes,
                                   const std::vector<at::Tensor>& index_tensors,
                                   const at::Tensor& values);

at::Tensor& index_put_impl(at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices,
                           const at::Tensor& values, bool accumulate, bool unsafe, bool validated) {
  TORCH_CHECK(!accumulate && !unsafe && self.device().type() == c10::kPrivateUse1,
              "GaudiRT: index put supports safe non-accumulating PrivateUse1 writes");

  auto is_fast_path_i64 = [&]() -> bool {
    if (indices.size() != 1) {
      return false;
    }
    const auto opt0 = indices.get(0);
    if (!opt0.has_value() || !opt0->defined()) {
      return false;
    }
    const auto& idx0 = *opt0;
    if (self.dim() != 1 || self.scalar_type() != at::kLong ||
        idx0.device() != self.device() || idx0.dim() != 1 ||
        (idx0.scalar_type() != at::kInt && idx0.scalar_type() != at::kLong) ||
        idx0.numel() > 4096) {
      return false;
    }
    if (values.device().is_cpu() && values.dim() == 0) {
      return true;
    }
    return values.device() == self.device() && values.scalar_type() == at::kLong &&
           values.dim() <= 1 && (values.numel() == idx0.numel() || values.numel() == 1);
  };

  if (!validated && !is_fast_path_i64()) {
    TORCH_CHECK(1 <= self.dim() && self.dim() <= 5 && indices.size() <= static_cast<size_t>(self.dim()),
                "GaudiRT: cold index put rank or indices count is not supported");
    TORCH_CHECK(values.device().is_cpu() || values.device() == self.device(),
                "GaudiRT: index put values must be on CPU or same PrivateUse1 device");
    std::vector<int64_t> axis_list;
    std::vector<at::Tensor> index_list;
    for (size_t i = 0; i < indices.size(); ++i) {
      const auto& opt = indices.get(i);
      if (opt.has_value() && opt->defined()) {
        axis_list.push_back(static_cast<int64_t>(i));
        index_list.push_back(*opt);
      }
    }
    TORCH_CHECK(!axis_list.empty(), "GaudiRT: cold index put needs one tensor index axis");
    if (axis_list.size() > 1)
      return index_put_leading_axes(self, axis_list, index_list, values);
    const int64_t axis = axis_list.front();
    at::Tensor idx = index_list.front();

    auto stage_values_to_device = [&]() -> at::Tensor {
      if (values.device().is_cpu()) {
        auto v_cpu = values.scalar_type() == self.scalar_type() ? values : values.to(self.scalar_type());
        auto v_dev = at::empty(v_cpu.sizes(), self.options());
        copy(v_dev, v_cpu, /*non_blocking=*/false);
        return v_dev;
      }
      return values.scalar_type() == self.scalar_type() ? values : values.to(self.scalar_type());
    };

    if (axis < 0) {
      auto v_dev = stage_values_to_device().expand(self.sizes());
      if (!v_dev.is_contiguous() || self.storage().is_alias_of(v_dev.storage())) {
        auto staged = at::empty(v_dev.sizes(), self.options());
        copy(staged, v_dev, true);
        v_dev = std::move(staged);
      }
      copy(self, v_dev, true);
      return self;
    }

    // `self[mask] = values` for a 1-D mask over the first dimension runs on the
    // device (see index_put_mask below): the attention-DP metadata exchange masks
    // inactive ranks every step, and a host read of the mask there would be a
    // per-step device synchronisation.
    if (idx.scalar_type() == at::kBool) {
      if (axis == 0 && idx.sizes() == self.sizes() && values.numel() == 1) {
        auto v_dev = stage_values_to_device();
        auto mask_dev = idx.device() == self.device() ? idx : idx.to(self.device());
        copy(self, gaudirt::generic::where(mask_dev, v_dev, self), /*non_blocking=*/true);
        return self;
      }
      TORCH_CHECK(axis == 0 && idx.dim() == 1 && idx.size(0) == self.size(0),
                  "GaudiRT: a boolean index put mask must be one 1-D mask over the first "
                  "dimension of self (mask ", idx.sizes(), " for self ", self.sizes(), ")");
      return index_put_mask(self, idx, values);
    }
    TORCH_CHECK(idx.dim() <= 1 && (idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong) &&
                (idx.device().is_cpu() || idx.device() == self.device()),
                "GaudiRT: cold index put supports 0-D or 1-D int32/int64 indices on CPU or device");
    at::Tensor idx_cpu;
    if (idx.device().is_cpu()) {
      idx_cpu = idx.to(at::kLong).contiguous().view({-1});
    } else {
      idx_cpu = at::empty(idx.sizes(), idx.options().device(at::kCPU));
      copy(idx_cpu, idx, /*non_blocking=*/false);
      idx_cpu = idx_cpu.to(at::kLong).contiguous().view({-1});
    }

    const int64_t n = idx_cpu.numel();
    const int64_t axis_len = self.size(axis);
    const int64_t* raw_ptr = idx_cpu.data_ptr<int64_t>();
    std::vector<int64_t> pos(static_cast<size_t>(n));
    for (int64_t k = 0; k < n; ++k) {
      const int64_t raw_p = raw_ptr[k];
      const int64_t p = raw_p < 0 ? raw_p + axis_len : raw_p;
      TORCH_CHECK(p >= 0 && p < axis_len, "GaudiRT: index out of bounds");
      pos[static_cast<size_t>(k)] = p;
    }

    if (n == 0) {
      return self;
    }
    at::Tensor v_dev = stage_values_to_device();
    if (idx.dim() == 0) {
      std::vector<int64_t> slice_shape;
      slice_shape.reserve(static_cast<size_t>(self.dim() - 1));
      for (int64_t d = 0; d < self.dim(); ++d) {
        if (d != axis) slice_shape.push_back(self.size(d));
      }
      v_dev = v_dev.expand(slice_shape).unsqueeze(axis);
    } else {
      std::vector<int64_t> target_shape(self.sizes().begin(), self.sizes().end());
      target_shape[axis] = n;
      v_dev = v_dev.expand(target_shape);
    }

    if (!v_dev.is_contiguous() || self.storage().is_alias_of(v_dev.storage())) {
      auto staged = at::empty(v_dev.sizes(), self.options());
      copy(staged, v_dev, true);
      v_dev = std::move(staged);
    }
    for (int64_t k = 0; k < n;) {
      int64_t run = 1;
      const int64_t p0 = pos[static_cast<size_t>(k)];
      while (k + run < n && pos[static_cast<size_t>(k + run)] == p0 + run) {
        ++run;
      }
      auto dst_slice = self.narrow(axis, p0, run);
      auto src_slice = v_dev.narrow(axis, k, run);
      copy(dst_slice, src_slice, /*non_blocking=*/true);
      k += run;
    }
    return self;
  }

  TORCH_CHECK(indices.size() == 1 && indices.get(0).has_value(),
              "GaudiRT: index put supports one safe non-accumulating index");
  auto index = *indices.get(0);
  auto incoming = values;
  if (self.device().type() == c10::kPrivateUse1 && values.device().is_cpu() && values.dim() == 0) {
    incoming = at::empty({}, self.options());
    fill(incoming, values.item());
  }
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1 && self.device() == incoming.device() &&
              self.device() == index.device() && self.scalar_type() == at::kLong &&
              incoming.scalar_type() == at::kLong && self.dim() == 1 && incoming.dim() <= 1 &&
              index.dim() == 1 && (index.scalar_type() == at::kInt || index.scalar_type() == at::kLong) &&
              (incoming.numel() == index.numel() || incoming.numel() == 1) && index.numel() <= 4096,
              "GaudiRT: index put supports INT64 vectors with matching device indices and values; ",
              "self=", self.scalar_type(), "/", self.dim(), " values=", incoming.scalar_type(), "/", incoming.dim(),
              "/", incoming.numel(), " indices=", index.scalar_type(), "/", index.dim(), "/", index.numel());
  if (!validated && strict_index_checks_enabled()) validate_indices(index, self.numel());
  if (!index.numel()) return self;
  auto ctx = current();
  auto output = self;
  auto output_address = address_of(output, *ctx);
  if (!output.is_contiguous() || output_address % BlockCachingAllocator::kAlignment) {
    output = at::empty(self.sizes(), self.options());
    copy(output, self, true);
    output_address = address_of(output, *ctx);
  }
  auto ids = index;
  auto id_address = address_of(ids, *ctx);
  auto overlaps = [](uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) {
    return a < b + b_bytes && b < a + a_bytes;
  };
  if (!ids.is_contiguous() || id_address % BlockCachingAllocator::kAlignment ||
      overlaps(id_address, ids.nbytes(), output_address, output.nbytes())) {
    auto staged = at::empty(ids.sizes(), ids.options());
    copy(staged, ids, true);
    ids = std::move(staged);
    id_address = address_of(ids, *ctx);
  }
  auto source = incoming.expand({index.numel()});
  auto source_address = address_of(source, *ctx);
  if (!source.is_contiguous() || source_address % BlockCachingAllocator::kAlignment ||
      overlaps(source_address, source.nbytes(), output_address, output.nbytes()) ||
      overlaps(source_address, source.nbytes(), id_address, ids.nbytes())) {
    auto staged = at::empty(source.sizes(), source.options());
    copy(staged, source, true);
    source = std::move(staged);
    source_address = address_of(source, *ctx);
  }
  {
    std::lock_guard lock(ctx->cold_mutex);
    const uint64_t count = static_cast<uint64_t>(index.numel());
    TORCH_CHECK(self.numel() > 0 && self.numel() <= INT32_MAX,
                "GaudiRT: index put target size exceeds supported range");
    auto& recipe = index_put_recipe(*ctx, static_cast<uint32_t>(self.numel()), ids.scalar_type() == at::kLong);
    auto stream = ctx->stream();
    auto bindings = recipe.tensors;
    bindings[0].pTensorAddress = id_address;
    bindings[0].tensorSize[0] = count;
    bindings[1].pTensorAddress = source_address;
    bindings[1].tensorSize[0] = 2;
    bindings[1].tensorSize[1] = count;
    bindings[2].pTensorAddress = output_address;
    for (const auto& binding : bindings) ctx->allocator.record_stream(binding.pTensorAddress, stream);
    std::unique_ptr<TemporaryDevice> workspace;
    if (recipe.workspace) workspace = std::make_unique<TemporaryDevice>(*ctx, recipe.workspace);
    TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                          workspace ? workspace->address : 0, recipe.recipe, 0) == synSuccess,
                "GaudiRT: index put launch failed");
  }
  if (output.unsafeGetTensorImpl() != self.unsafeGetTensorImpl()) copy(self, output, true);
  return self;
}

at::Tensor& index_put(at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices,
                      const at::Tensor& values, bool accumulate, bool unsafe) {
  return index_put_impl(self, indices, values, accumulate, unsafe, false);
}

at::Tensor& index_put_validated(at::Tensor& self, const at::Tensor& index, const at::Tensor& values) {
  c10::List<std::optional<at::Tensor>> indices;
  indices.push_back(index);
  return index_put_impl(self, indices, values, false, false, true);
}

at::Tensor& index_copy_inplace(at::Tensor& self, int64_t dim, const at::Tensor& index,
                               const at::Tensor& source) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: index_copy_ requires PrivateUse1 tensor");
  TORCH_CHECK(self.dim() >= 1 && self.dim() <= 5,
              "GaudiRT: index_copy_ supports rank 1..5");
  dim = at::maybe_wrap_dim(dim, self.dim());
  if (index.numel() == 0) return self;
  auto flat_idx = index.reshape({-1});
  c10::List<std::optional<at::Tensor>> indices;
  for (int64_t d = 0; d < dim; ++d) indices.push_back(std::nullopt);
  indices.push_back(flat_idx);
  return index_put_impl(self, indices, source, /*accumulate=*/false, /*unsafe=*/false,
                        /*validated=*/false);
}

at::Tensor& index_fill_inplace(at::Tensor& self, int64_t dim, const at::Tensor& index,
                               const at::Scalar& value) {
  TORCH_CHECK(self.device().type() == c10::kPrivateUse1,
              "GaudiRT: index_fill_ requires PrivateUse1 tensor");
  TORCH_CHECK(self.dim() >= 1 && self.dim() <= 5,
              "GaudiRT: index_fill_ supports rank 1..5");
  TORCH_CHECK(index.dim() <= 1 && (index.scalar_type() == at::kInt || index.scalar_type() == at::kLong) &&
                  (index.device().is_cpu() || index.device() == self.device()),
              "GaudiRT: index_fill_ requires 0-D or 1-D int32/int64 indices");
  dim = at::maybe_wrap_dim(dim, self.dim());
  if (index.numel() == 0) return self;
  at::Tensor idx_cpu;
  if (index.device().is_cpu()) {
    idx_cpu = index.to(at::kLong).contiguous().view({-1});
  } else {
    idx_cpu = at::empty(index.sizes(), index.options().device(at::kCPU));
    copy(idx_cpu, index, /*non_blocking=*/false);
    idx_cpu = idx_cpu.to(at::kLong).contiguous().view({-1});
  }
  const int64_t n = idx_cpu.numel();
  const int64_t axis_len = self.size(dim);
  const int64_t* raw_ptr = idx_cpu.data_ptr<int64_t>();
  std::vector<int64_t> pos(static_cast<size_t>(n));
  for (int64_t k = 0; k < n; ++k) {
    const int64_t raw_p = raw_ptr[k];
    const int64_t p = raw_p < 0 ? raw_p + axis_len : raw_p;
    TORCH_CHECK(p >= 0 && p < axis_len, "GaudiRT: index_fill_ index out of bounds");
    pos[static_cast<size_t>(k)] = p;
  }
  for (int64_t k = 0; k < n;) {
    int64_t run = 1;
    const int64_t p0 = pos[static_cast<size_t>(k)];
    while (k + run < n && pos[static_cast<size_t>(k + run)] == p0 + run) ++run;
    auto dst_slice = self.narrow(dim, p0, run);
    fill(dst_slice, value);
    k += run;
  }
  return self;
}

at::Tensor index_fill_op(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                         const at::Scalar& value) {
  auto out = at::empty(self.sizes(), self.options());
  copy(out, self, /*non_blocking=*/true);
  return index_fill_inplace(out, dim, index, value);
}

at::Tensor& index_put_leading_axes(at::Tensor& self, const std::vector<int64_t>& axes,
                                   const std::vector<at::Tensor>& index_tensors,
                                   const at::Tensor& values) {
  TORCH_CHECK(self.is_contiguous(),
              "GaudiRT: a multi-axis index put needs a contiguous tensor");
  TORCH_CHECK(static_cast<int64_t>(axes.size()) <= self.dim(),
              "GaudiRT: a multi-axis index put indexes at most one axis per dimension");
  for (size_t k = 0; k < axes.size(); ++k) {
    TORCH_CHECK(axes[k] == static_cast<int64_t>(k),
                "GaudiRT: a multi-axis index put indexes the leading axes in order (axis ",
                axes[k], " at position ", k, ")");
    const auto& index = index_tensors[k];
    TORCH_CHECK(index.dim() == 1 &&
                    (index.scalar_type() == at::kInt || index.scalar_type() == at::kLong),
                "GaudiRT: a multi-axis index put needs 1-D int32/int64 indices (axis ", k, ")");
    TORCH_CHECK(index.numel() == index_tensors.front().numel(),
                "GaudiRT: a multi-axis index put needs indices of one length");
  }
  auto to_device = [&](const at::Tensor& index) {
    auto wide = index.to(at::kLong);
    return wide.device().is_cpu() ? wide.to(self.device()) : wide;
  };
  at::Tensor linear = to_device(index_tensors.front());
  for (size_t k = 1; k < index_tensors.size(); ++k)
    linear = linear * self.size(static_cast<int64_t>(k)) + to_device(index_tensors[k]);
  auto flat = self.reshape({-1});
  c10::List<std::optional<at::Tensor>> flat_indices;
  flat_indices.push_back(linear);
  index_put_impl(flat, flat_indices, values, false, false, false);
  return self;
}

at::Tensor embedding(const at::Tensor& weight, const at::Tensor& index, int64_t padding_idx,
                     bool scale_grad_by_freq, bool sparse) {
  (void)padding_idx;
  TORCH_CHECK(weight.dim() == 2 && !scale_grad_by_freq && !sparse,
              "GaudiRT: unsupported embedding configuration");
  auto flat = index.reshape({-1});
  auto selected = gaudirt::generic::index_select(weight, 0, flat);
  std::vector<int64_t> shape(index.sizes().begin(), index.sizes().end());
  shape.push_back(weight.size(1));
  return selected.view(shape);
}

ColdRecipe& argmax_recipe(Context& ctx, const at::Tensor& input, const at::Tensor& reduced,
                          int64_t axis, bool values_only = false) {
  std::string signature = std::to_string(static_cast<int>(input.scalar_type())) + ":" +
                          std::to_string(axis);
  for (auto size : input.sizes()) signature += ":" + std::to_string(size);
  const auto hash = common::sha256_bytes(reinterpret_cast<const uint8_t*>(signature.data()),
                                          signature.size());
  const std::string key = (values_only ? "cold_max_i32_" : "cold_argmax_i64_") + hash;
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  auto recipe = std::make_unique<ColdRecipe>();
  {
    auto synapse_dims = [](const at::Tensor& shaped) {
      std::vector<uint64_t> dims(shaped.dim());
      for (int64_t dim = 0; dim < shaped.dim(); ++dim) {
        const auto size = static_cast<uint64_t>(shaped.size(shaped.dim() - dim - 1));
        TORCH_CHECK(size <= UINT32_MAX, "GaudiRT: argmax dimension too large");
        dims[dim] = size;
      }
      return dims;
    };
    const auto in_dims = synapse_dims(input);
    const auto red_dims = synapse_dims(reduced);
    const auto in_type = cast_type(input.scalar_type());
    SynapseGraphBuilder builder(key, *recipe);
    auto in = builder.tensor(in_type.syn, in_dims, 0);
    auto out = builder.tensor(values_only ? syn_type_int32 : syn_type_int64, red_dims, 1);

    ns_Reduction::Params params{static_cast<unsigned int>(input.dim() - axis - 1)};
    const bool floating = !values_only &&
                          (input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16);
    auto idx_i32 = values_only ? nullptr : builder.tensor(syn_type_int32, red_dims, -1);
    auto ord_idx = floating ? builder.tensor(syn_type_int32, red_dims, -1)
                            : (values_only ? out : idx_i32);
    const auto guid = values_only ? std::string("reduce_max_i32")
                                  : "argmax_fwd_" + std::string(in_type.name);
    builder.node(NodeSpec{guid, {in}, {ord_idx}, params});
    if (floating) {
      auto nan_u8 = builder.tensor(syn_type_uint8, in_dims, -1);
      auto nan_f32 = builder.tensor(syn_type_float, in_dims, -1);
      auto nan_max = builder.tensor(syn_type_float, red_dims, -1);
      auto zero_f32 = builder.tensor(syn_type_float, red_dims, -1);
      auto has_nan = builder.tensor(syn_type_uint8, red_dims, -1);
      auto nan_idx = builder.tensor(syn_type_int32, red_dims, -1);
      auto neg_inf_val = builder.tensor(in_type.syn, in_dims, -1);
      auto is_inf_u8 = builder.tensor(syn_type_uint8, in_dims, -1);
      auto is_inf_f32 = builder.tensor(syn_type_float, in_dims, -1);
      auto inf_min = builder.tensor(syn_type_float, red_dims, -1);
      auto all_inf = builder.tensor(syn_type_uint8, red_dims, -1);
      auto zero_idx = builder.tensor(syn_type_int32, red_dims, -1);
      auto safe_idx = builder.tensor(syn_type_int32, red_dims, -1);

      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      builder.node(NodeSpec{"isnan_fwd_" + std::string(in_type.name), {in}, {nan_u8}, {}});
      builder.node(NodeSpec{"cast_u8_to_f32", {nan_u8}, {nan_f32}, cast});
      builder.node(NodeSpec{"argmax_fwd_f32", {nan_f32}, {nan_idx}, params});
      builder.node(NodeSpec{"reduce_max_f32", {nan_f32}, {nan_max}, params});
      ns_ConstantKernel::ParamsV3 zero{};
      builder.node(NodeSpec{"constant_f32", {}, {zero_f32}, zero});
      builder.node(NodeSpec{"greater_fwd_f32", {nan_max, zero_f32}, {has_nan}, {}});
      ns_ConstantKernel::ParamsV3 negative_inf{};
      negative_inf.constant.f = -std::numeric_limits<float>::infinity();
      builder.node(NodeSpec{"constant_" + std::string(in_type.name), {}, {neg_inf_val}, negative_inf});
      builder.node(NodeSpec{"equal_fwd_" + std::string(in_type.name), {in, neg_inf_val}, {is_inf_u8}, {}});
      builder.node(NodeSpec{"cast_u8_to_f32", {is_inf_u8}, {is_inf_f32}, cast});
      builder.node(NodeSpec{"reduce_min_f32", {is_inf_f32}, {inf_min}, params});
      builder.node(NodeSpec{"greater_fwd_f32", {inf_min, zero_f32}, {all_inf}, {}});
      builder.node(NodeSpec{"cast_f32_to_i32", {zero_f32}, {zero_idx}, cast});
      builder.node(NodeSpec{"where_fwd_i32", {all_inf, zero_idx, ord_idx}, {safe_idx}, {}});
      builder.node(NodeSpec{"where_fwd_i32", {has_nan, nan_idx, safe_idx}, {idx_i32}, {}});
    }
    if (!values_only) {
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      builder.node(NodeSpec{"cast_i32_to_i64", {idx_i32}, {out}, cast});
    }
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT: duplicate argmax recipe");
  return *it->second;
}

at::Tensor reduce_max_i32(const at::Tensor& input, int64_t axis) {
  auto ctx = current();
  auto source = input;
  auto address = address_of(source, *ctx);
  if (!source.is_contiguous() || address % BlockCachingAllocator::kAlignment) {
    source = at::empty(input.sizes(), input.options());
    copy(source, input, true);
  }
  std::vector<int64_t> shape(source.sizes().begin(), source.sizes().end());
  shape[axis] = 1;
  auto result = at::empty(shape, source.options());
  std::lock_guard lock(ctx->cold_mutex);
  auto& recipe = argmax_recipe(*ctx, source, result, axis, true);
  auto stream = ctx->stream();
  auto bindings = recipe.tensors;
  bindings[0].pTensorAddress = address_of(source, *ctx);
  bindings[1].pTensorAddress = address_of(result, *ctx);
  for (const auto& binding : bindings) ctx->allocator.record_stream(binding.pTensorAddress, stream);
  std::unique_ptr<TemporaryDevice> workspace;
  if (recipe.workspace) workspace = std::make_unique<TemporaryDevice>(*ctx, recipe.workspace);
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                        workspace ? workspace->address : 0, recipe.recipe, 0) == synSuccess,
              "GaudiRT: integer maximum launch failed");
  return result;
}

at::Tensor argmax(const at::Tensor& input, std::optional<int64_t> dimension, bool keepdim) {
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 && input.numel(),
              "GaudiRT: argmax requires a nonempty device tensor");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kFloat ||
              input.scalar_type() == at::kInt || input.scalar_type() == at::kLong,
              "GaudiRT: argmax dtype is not implemented");
  TORCH_CHECK(input.dim() <= 5, "GaudiRT: argmax rank is not supported");
  std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end());
  auto source = input;
  if (!input.is_contiguous()) {
    source = at::empty(input.sizes(), input.options());
    copy(source, input, true);
  }
  if (source.dim() == 0) source = source.view({1});
  int64_t axis = 0;
  if (!dimension) {
    source = source.view({-1});
    if (keepdim) std::fill(shape.begin(), shape.end(), 1);
    else shape.clear();
  } else {
    axis = at::maybe_wrap_dim(*dimension, source.dim());
    if (input.dim() > 0) {
      if (keepdim) shape[axis] = 1;
      else shape.erase(shape.begin() + axis);
    }
  }
  TORCH_CHECK(source.size(axis) <= INT32_MAX, "GaudiRT: argmax dimension too large");
  if (source.scalar_type() == at::kLong) {
    static_assert(std::endian::native == std::endian::little);
    std::vector<int64_t> source_shape(source.sizes().begin(), source.sizes().end());
    auto lane_shape = source_shape;
    lane_shape.push_back(2);
    auto words = source.view({-1}).view(at::kInt).view(lane_shape);
    auto low = words.select(-1, 0);
    auto high = words.select(-1, 1);
    auto high_max = reduce_max_i32(high, axis);
    auto high_matches = compare(high, high_max, "equal");
    auto sign_bit = at::empty({}, source.options().dtype(at::kInt));
    fill(sign_bit, at::Scalar(INT32_MIN));
    auto ordered_low = pointwise({low, sign_bit}, source_shape, at::kInt, "bitwise_xor_fwd_i32",
                                 {syn_type_int32, syn_type_int32, syn_type_int32});
    auto eligible = gaudirt::generic::where(high_matches, ordered_low, sign_bit);
    auto low_max = reduce_max_i32(eligible, axis);
    auto low_matches = compare(ordered_low, low_max, "equal");
    auto matches = pointwise({high_matches, low_matches}, source_shape, at::kBool, "and_fwd_u8",
                             {syn_type_uint8, syn_type_uint8, syn_type_uint8});
    auto scores = matches.to(at::kFloat);
    return gaudirt::generic::argmax(scores, axis, true).view(shape);
  }
  const bool vocabulary = source.dim() == 2 && axis == 1 && source.size(0) > 0 &&
                          source.size(1) > 0 && source.size(1) <= INT_MAX - 127 &&
                          (source.scalar_type() == at::kFloat || source.scalar_type() == at::kBFloat16);
  const int64_t rows = vocabulary ? source.size(0) : 0;
  const int64_t width = vocabulary ? source.size(1) : 0;
  const int64_t row_bucket = (vocabulary && rows <= kMaxBucketRows)
      ? static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(rows)))
      : rows;
  std::vector<int64_t> reduced_shape(source.sizes().begin(), source.sizes().end());
  reduced_shape[axis] = 1;
  if (vocabulary && row_bucket > rows) {
    reduced_shape[0] = row_bucket;
  }
  auto reduced = at::empty(reduced_shape, source.options().dtype(at::kLong));
  auto ctx = current();
  auto source_address = address_of(source, *ctx);
  if (vocabulary && row_bucket > rows) {
    const uint64_t required_bytes = static_cast<uint64_t>(row_bucket) * static_cast<uint64_t>(width) *
                                    static_cast<uint64_t>(source.element_size());
    const uint64_t base = reinterpret_cast<uint64_t>(source.storage().data());
    const uint64_t storage = source.storage().nbytes();
    const bool has_tail = source.is_contiguous() &&
                          (source_address % BlockCachingAllocator::kAlignment == 0) &&
                          source_address >= base && source_address - base <= storage &&
                          required_bytes <= storage - (source_address - base) &&
                          ctx->allocator.contains_live_range(source_address, required_bytes);
    if (!has_tail) {
      auto staged = at::empty({row_bucket, width}, source.options());
      auto staged_head = staged.narrow(0, 0, rows);
      gaudirt::generic::copy(staged_head, source, true);
      source = std::move(staged);
    }
  } else if (source_address % BlockCachingAllocator::kAlignment) {
    auto staged = at::empty(source.sizes(), source.options());
    copy(staged, source, true);
    source = std::move(staged);
  }
  {
    std::lock_guard lock(ctx->cold_mutex);
    auto& recipe = vocabulary
        ? vocabulary_argmax_recipe(*ctx, width, row_bucket, source.scalar_type() == at::kBFloat16)
        : argmax_recipe(*ctx, source, reduced, axis);
    auto stream = ctx->stream();
    auto bindings = recipe.tensors;
    bindings[0].pTensorAddress = address_of(source, *ctx);
    bindings[1].pTensorAddress = address_of(reduced, *ctx);
    for (const auto& binding : bindings) ctx->allocator.record_stream(binding.pTensorAddress, stream);
    std::unique_ptr<TemporaryDevice> workspace;
    if (recipe.workspace) workspace = std::make_unique<TemporaryDevice>(*ctx, recipe.workspace);
    TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                          workspace ? workspace->address : 0, recipe.recipe, 0) == synSuccess,
                "GaudiRT: argmax launch failed");
  }
  return (vocabulary && row_bucket > rows ? reduced.narrow(0, 0, rows) : reduced).view(shape);
}

}  // namespace gaudirt::generic
