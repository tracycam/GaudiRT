// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/runtime/block_caching_allocator.hpp"
#include "gaudirt/runtime/device_runtime.hpp"
#include "gaudirt/runtime/pinned_host_pool.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"
#include "gaudirt/common/sha256.hpp"
#include "cold_recipe.hpp"
#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "communicator.hpp"
#include "process_group.hpp"
#include "segmented_runner.hpp"
#include "context.hpp"
#include "fx_node.hpp"
#include "fx_geometry.hpp"
#include "graph_builder.hpp"
#include "layout_copy.hpp"
#include "eager_copy.hpp"
#include "eager_index.hpp"
#include "eager_ops.hpp"
#include "eager_scheduler.hpp"
#include "paged_metadata.hpp"
#include "paged_attention.hpp"
#include "gdn_ops.hpp"
#include "moe_ops.hpp"
#include "dsv4_ops.hpp"
#include "sdpa_ops.hpp"
#include "paged_kv_pool.hpp"
#include "paged_slot_allocator.hpp"
#include "sampler_vocab.hpp"
#include "model_state_watcher.hpp"
#include "temporaries.hpp"

#include <perf_lib_layer_params.h>
#include <c10/core/Allocator.h>
#include <torch/extension.h>
#include <torch/custom_class.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace gaudirt::generic {
using namespace runtime;

std::optional<at::Tensor> prepare_strided_input(const at::Tensor& input, bool allow_large = false) {
  const auto active = current_device_index();
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 && input.device().index() == active &&
              input.dim() >= 1 && input.dim() <= 5 && input.size(0) > 0 &&
              (allow_large || input.size(0) <= kMaxBucketRows),
              "GaudiRT FX: invalid dynamic input");
  if (input.is_contiguous()) {
    std::vector<int64_t> strides(input.dim());
    int64_t expected = 1;
    bool canonical = true;
    for (int64_t dim = input.dim() - 1; dim >= 0; --dim) {
      strides[dim] = expected;
      canonical &= input.stride(dim) == expected;
      TORCH_CHECK(input.size(dim) > 0 && expected <= INT64_MAX / input.size(dim),
                  "GaudiRT FX: invalid input geometry");
      expected *= input.size(dim);
    }
    if (canonical) return std::nullopt;
    return input.as_strided(input.sizes(), strides, input.storage_offset());
  }
  TORCH_CHECK(input.size(0) <= kMaxBucketRows,
              "GaudiRT FX: non-contiguous dynamic input exceeds max bucket rows");
  const auto rows = input.size(0);
  const auto bucket = std::bit_ceil(static_cast<uint32_t>(rows));
  uint64_t width = 1;
  for (int64_t dim = 1; dim < input.dim(); ++dim) {
    TORCH_CHECK(input.size(dim) > 0 && width <= UINT64_MAX / static_cast<uint64_t>(input.size(dim)),
                "GaudiRT FX: invalid input geometry");
    width *= static_cast<uint64_t>(input.size(dim));
  }
  const uint64_t item = input.element_size();
  TORCH_CHECK(width <= UINT64_MAX / bucket / item, "GaudiRT FX: input allocation size overflow");
  const uint64_t bytes = width * bucket * item;
  auto ctx = current();
  auto stream = ctx->stream();
  const auto source = address_of(input, *ctx);
  c10::DataPtr allocation;
  uint64_t destination = 0;
  {
    std::lock_guard lock(ctx->cold_mutex);
    try {
      if (!ctx->graph_pool) {
        const uint64_t budget = std::min<uint64_t>(ctx->allocator.capacity_bytes() / 8, uint64_t{1} << 30);
        TORCH_CHECK(budget >= 256, "GaudiRT FX: HBM budget is too small for graph temporaries");
        ctx->ensure_graph_pool(budget, stream);
      }
      destination = ctx->graph_pool->allocate(bytes, stream);
    } catch (const gaudirt::OutOfMemoryError& e) {
      TORCH_CHECK_WITH(OutOfMemoryError, false, e.what());
    }
    allocation = allocation_data_ptr(ctx, destination, bytes, stream, AllocationKind::graph);
    if (ctx->graph_pool->contains_live_range(source, 1)) ctx->graph_pool->record_stream(source, stream);
    ctx->allocator.record_stream(source, stream);
  }
  if (input.scalar_type() == at::kInt || input.scalar_type() == at::kLong) {
    TORCH_CHECK(bytes <= UINT64_MAX - 3 && (bytes + 3) / 4 <= UINT32_MAX &&
                synMemsetD32Async(destination, 0, (bytes + 3) / 4, stream) == synSuccess,
                "GaudiRT FX: index tail zeroing failed");
  }
  const Layout layout(input);
  dma_copy(destination, nullptr, source, &layout, 0, input.numel(), item, stream, DRAM_TO_DRAM);
  std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end());
  shape[0] = bucket;
  auto staged = tensor_from_allocation(std::move(allocation), bytes, shape, input.options());
  return staged.narrow(0, 0, rows);
}

std::optional<at::Tensor> restore_staged_alias(const at::Tensor& original,
                                               const at::Tensor& staged,
                                               const at::Tensor& output) {
  if (!output.storage().is_alias_of(staged.storage())) return std::nullopt;
  if (original.storage().is_alias_of(staged.storage())) return output;
  TORCH_CHECK(output.scalar_type() == original.scalar_type() && staged.is_contiguous(),
              "GaudiRT FX: unsupported staged output alias");
  if (output.sizes() == staged.sizes() && output.strides() == staged.strides() &&
      output.storage_offset() == staged.storage_offset()) return original;
  TORCH_CHECK(output.storage_offset() >= staged.storage_offset(),
              "GaudiRT FX: staged output alias is outside the logical input");
  const auto delta = output.storage_offset() - staged.storage_offset();
  int64_t maximum = delta;
  for (int64_t dim = 0; dim < output.dim(); ++dim) {
    const auto count = std::max<int64_t>(0, output.size(dim) - 1);
    TORCH_CHECK(output.stride(dim) >= 0 &&
                (!count || output.stride(dim) <= (INT64_MAX - maximum) / count),
                "GaudiRT FX: invalid staged output alias stride");
    maximum += count * output.stride(dim);
  }
  TORCH_CHECK(!output.numel() || maximum < original.numel(),
              "GaudiRT FX: staged output alias is outside the logical input");
  int64_t scale = 1, expected = 1;
  bool have_scale = false, uniformly_strided = true;
  for (int64_t dim = original.dim() - 1; dim >= 0; --dim) {
    if (original.size(dim) == 1) continue;
    if (!have_scale) {
      scale = expected = original.stride(dim);
      have_scale = true;
    }
    if (original.stride(dim) != expected) uniformly_strided = false;
    TORCH_CHECK(!expected || expected <= INT64_MAX / original.size(dim),
                "GaudiRT FX: staged output alias stride overflow");
    expected *= original.size(dim);
  }
  if (uniformly_strided) {
    std::vector<int64_t> strides(output.dim());
    for (int64_t dim = 0; dim < output.dim(); ++dim) {
      TORCH_CHECK(!scale || output.stride(dim) <= INT64_MAX / scale,
                  "GaudiRT FX: staged output alias stride overflow");
      strides[dim] = output.stride(dim) * scale;
    }
    TORCH_CHECK(!scale || delta <= (INT64_MAX - original.storage_offset()) / scale,
                "GaudiRT FX: staged output alias offset overflow");
    return original.as_strided(output.sizes(), strides, original.storage_offset() + delta * scale);
  }
  std::vector<int64_t> canonical(original.dim()), position(original.dim()), maxima(original.dim());
  int64_t width = 1;
  for (int64_t dim = original.dim() - 1; dim >= 0; --dim) {
    canonical[dim] = width;
    width *= original.size(dim);
  }
  int64_t offset = original.storage_offset();
  for (int64_t dim = 0; dim < original.dim(); ++dim) {
    position[dim] = (delta / canonical[dim]) % original.size(dim);
    maxima[dim] = position[dim];
    offset += position[dim] * original.stride(dim);
  }
  std::vector<int64_t> strides(output.dim(), 0);
  for (int64_t dim = 0; dim < output.dim(); ++dim) {
    for (int64_t src = 0; src < original.dim(); ++src) {
      const auto step = (output.stride(dim) / canonical[src]) % original.size(src);
      maxima[src] += std::max<int64_t>(0, output.size(dim) - 1) * step;
      strides[dim] += step * original.stride(src);
    }
  }
  for (int64_t dim = 0; dim < original.dim(); ++dim)
    TORCH_CHECK(maxima[dim] < original.size(dim),
                "GaudiRT FX: staged output alias cannot preserve the original layout");
  return original.as_strided(output.sizes(), strides, offset);
}

at::Tensor feature_view(const at::Tensor& tensor, int64_t start, int64_t length) {
  TORCH_CHECK(tensor.dim() == 2 && start >= 0 && length > 0 &&
              start <= tensor.size(1) && length <= tensor.size(1) - start,
              "GaudiRT FX: invalid feature view");
  return tensor.narrow(1, start, length);
}

at::Tensor reshape_view(const at::Tensor& tensor, const std::vector<int64_t>& shape) {
  TORCH_CHECK(!shape.empty() && shape.size() <= 5 && shape[0] == -1 &&
              std::all_of(shape.begin() + 1, shape.end(), [](int64_t size) { return size > 0; }),
              "GaudiRT FX: invalid reshape view");
  return tensor.view(shape);
}

at::Tensor transpose_feature_view(const at::Tensor& tensor, int64_t dim0, int64_t dim1) {
  TORCH_CHECK(tensor.dim() >= 3 && tensor.dim() <= 5 && dim0 > 0 && dim1 > 0 &&
              dim0 < tensor.dim() && dim1 < tensor.dim() && dim0 != dim1,
              "GaudiRT FX: invalid feature transpose view");
  return tensor.transpose(dim0, dim1);
}

at::Tensor bucket_output(const at::Tensor& reference, at::ScalarType dtype,
                         uint32_t bucket, int64_t rows, int64_t width) {
  const uint64_t item = c10::elementSize(dtype);
  TORCH_CHECK(width > 0 && static_cast<uint64_t>(width) <=
              (static_cast<uint64_t>(INT64_MAX) - BlockCachingAllocator::kAlignment) / bucket / item,
              "GaudiRT: bucket output is too large");
  const uint64_t elements = static_cast<uint64_t>(bucket) * width;
  const uint64_t bytes = (elements * item + BlockCachingAllocator::kAlignment - 1) &
                         ~(BlockCachingAllocator::kAlignment - 1);
  auto output = at::empty({static_cast<int64_t>(bytes / item)}, reference.options().dtype(dtype));
  output.unsafeGetTensorImpl()->set_sizes_contiguous({rows, width});
  return output;
}

at::Tensor bucket_linear(const at::Tensor& input, const at::Tensor& weight,
                         const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(input.device() == weight.device() && input.device().type() == c10::kPrivateUse1 &&
              input.dim() == 2 && weight.dim() == 2 && input.size(1) == weight.size(1),
              "GaudiRT: bucket GEMM expects same-device [M,K] and [N,K]");
  TORCH_CHECK(input.scalar_type() == weight.scalar_type() &&
              (input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kFloat),
              "GaudiRT: bucket GEMM supports matching BF16 or FP32 tensors");
  const auto m = input.size(0), k = input.size(1), n = weight.size(0);
  TORCH_CHECK(m > 0 && m <= kMaxBucketRows && k > 0 && n > 0, "GaudiRT: invalid bucket GEMM shape");
  if (bias) {
    TORCH_CHECK(bias->device() == input.device() && bias->scalar_type() == input.scalar_type() &&
                bias->dim() == 1 && bias->size(0) == n,
                "GaudiRT: bucket GEMM bias must be a same-device [N] tensor of matching dtype");
  }
  std::vector<int64_t> roles{1, 0};
  std::vector<at::Tensor> inputs{input, weight};
  if (bias) {
    roles.push_back(0);
    inputs.push_back(*bias);
  }
  BucketProgram program(
      std::move(roles),
      {FxNode::linear(0, 1, bias ? std::optional<int64_t>(2) : std::nullopt, true)});
  return program.run(inputs)[0];
}

at::Tensor bucket_silu_and_mul(const at::Tensor& input, double clamp_limit) {
  if (input.dim() >= 1 && input.size(0) == 0) {
    auto out_sizes = input.sizes().vec();
    out_sizes.back() /= 2;
    return at::empty(out_sizes, input.options());
  }
  FxNode node = clamp_limit > 0.0
      ? FxNode::silu_and_mul(0, static_cast<float>(clamp_limit))
      : FxNode::unary(FxOp::silu_and_mul, 0);
  BucketProgram program({1}, {std::move(node)}, {}, kMaxBucketRows);
  return program.run({input})[0];
}

at::Tensor bucket_block_fp8(const at::Tensor& input, const at::Tensor& weight,
                            const at::Tensor& scales, const std::optional<at::Tensor>& bias) {
  if (input.dim() == 2 && input.size(0) == 0) {
    return at::empty({0, weight.size(0)}, input.options());
  }
  std::vector<int64_t> roles{1, 0, 0};
  std::vector<at::Tensor> inputs{input, weight, scales};
  if (bias) {
    roles.push_back(0);
    inputs.push_back(*bias);
  }
  BucketProgram program(
      std::move(roles),
      {FxNode::block_fp8(0, 1, 2, bias ? std::optional<int64_t>(3) : std::nullopt)},
      {}, kMaxBucketRows);
  return program.run(inputs)[0];
}

ColdRecipe& fp8_linear_cold_recipe(Context& ctx, uint64_t rows, uint64_t k_in, uint64_t n_out,
                                   bool has_bias, bool bias_bf16) {
  std::string sig = "fp8_lin_v1:" + std::to_string(rows) + ":" + std::to_string(k_in) + ":" +
                    std::to_string(n_out) + ":" + (has_bias ? (bias_bf16 ? "b16" : "b32") : "nb");
  const size_t io_count = has_bias ? 5u : 4u;
  return get_or_compile_cold_recipe_sig(ctx, "cold_fp8_lin_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    auto x = builder.tensor(syn_type_bf16, {k_in, rows}, 0);
    auto w = builder.tensor(syn_type_fp8_143, {k_in, n_out}, 1);
    auto w_scale = builder.tensor(syn_type_float, {n_out}, 2);
    synTensor b = nullptr;
    if (has_bias) {
      b = builder.tensor(bias_bf16 ? syn_type_bf16 : syn_type_float, {n_out}, 3);
    }
    auto out = builder.tensor(syn_type_bf16, {n_out, rows}, has_bias ? 4 : 3);

    auto quantized = builder.tensor(syn_type_fp8_143, {k_in, rows}, -1);
    auto act_scales = builder.tensor(syn_type_float, {64ULL, rows}, -1);
    const float kOcpHalfMax = 224.0f;
    builder.node(NodeSpec{"gk_fp8_row_quant_bf16_v1",
                          {x},
                          {quantized, act_scales},
                          pack_node_params(kOcpHalfMax)});

    auto raw_out = builder.tensor(syn_type_bf16, {n_out, rows}, -1);
    builder.node(NodeSpec{"gemm", {quantized, w}, {raw_out}, synGEMMParams{false, true}});

    if (has_bias) {
      synTensor bias_f32 = b;
      if (bias_bf16) {
        bias_f32 = builder.tensor(syn_type_float, {n_out}, -1);
        ns_CastKernel::ParamsV3 cast{};
        cast.round_mode = CAST_ROUND_HALF_NE;
        builder.node(NodeSpec{"cast_bf16_to_f32", {b}, {bias_f32}, cast});
      }
      builder.node(NodeSpec{"gk_fp8_row_col_scale_bias_bf16_v1",
                            {raw_out, act_scales, w_scale, bias_f32},
                            {out},
                            std::monostate{}});
    } else {
      builder.node(NodeSpec{"gk_fp8_row_col_scale_bf16_v1",
                            {raw_out, act_scales, w_scale},
                            {out},
                            std::monostate{}});
    }
  });
}

at::Tensor bucket_fp8(const at::Tensor& input, const at::Tensor& weight,
                      const at::Tensor& scales, const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 &&
                  weight.device() == input.device() &&
                  scales.device() == input.device(),
              "GaudiRT fp8_linear: tensors must be on the same gaudirt device");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && (input.dim() == 2 || input.dim() == 3),
              "GaudiRT fp8_linear: expected 2D or 3D BF16 input");
  TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn && weight.dim() == 2 &&
                  scales.scalar_type() == at::kFloat && scales.dim() == 1,
              "GaudiRT fp8_linear: expected 2D float8_e4m3fn weight and 1D float32 scales");
  const int64_t n_out = weight.size(0);
  const int64_t k_in = weight.size(1);
  TORCH_CHECK(n_out > 0 && (n_out % 128) == 0 && k_in > 0 && (k_in % 128) == 0 &&
                  scales.size(0) == n_out && input.size(-1) == k_in,
              "GaudiRT fp8_linear: invalid dimensions (N and K must be multiples of 128)");
  const bool has_bias = bias.has_value() && bias->defined();
  bool bias_bf16 = false;
  if (has_bias) {
    TORCH_CHECK(bias->device() == input.device() && bias->dim() == 1 && bias->size(0) == n_out &&
                    (bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kBFloat16),
                "GaudiRT fp8_linear: bias must be 1D float32/bfloat16 of size N");
    bias_bf16 = (bias->scalar_type() == at::kBFloat16);
  }
  const bool is_3d = (input.dim() == 3);
  const int64_t rows = is_3d ? (input.size(0) * input.size(1)) : input.size(0);
  if (rows == 0) {
    return is_3d ? at::empty({input.size(0), input.size(1), n_out}, input.options())
                 : at::empty({0, n_out}, input.options());
  }

  auto ctx = current();
  auto stream = ctx->stream();
  at::Tensor x_c = ensure_contiguous_aligned(is_3d ? input.reshape({rows, k_in}) : input, *ctx);
  at::Tensor w_c = ensure_contiguous_aligned(weight, *ctx);
  at::Tensor s_c = ensure_contiguous_aligned(scales, *ctx);
  at::Tensor b_c;
  if (has_bias) b_c = ensure_contiguous_aligned(*bias, *ctx);

  at::Tensor out_2d = at::empty({rows, n_out}, input.options());
  const uint64_t w_addr = address_of(w_c, *ctx);
  const uint64_t s_addr = address_of(s_c, *ctx);
  const uint64_t b_addr = has_bias ? address_of(b_c, *ctx) : 0ULL;

  // Keep intermediate BF16 raw_out safely below Synapse's 4 GiB tensor limit
  // while writing directly into contiguous 256B-aligned slices of out_2d (zero dma_copy).
  constexpr uint64_t kMaxTensorBytes = 1536ULL << 20;
  const uint64_t row_bytes = static_cast<uint64_t>(std::max(k_in, n_out)) * 2ULL;
  const int64_t max_rows = std::max<int64_t>(
      256, static_cast<int64_t>((kMaxTensorBytes / std::max<uint64_t>(row_bytes, 1ULL)) & ~255ULL));

  for (int64_t row0 = 0; row0 < rows; row0 += max_rows) {
    const int64_t chunk_m = std::min(max_rows, rows - row0);
    at::Tensor x_sub = x_c.narrow(0, row0, chunk_m);
    at::Tensor o_sub = out_2d.narrow(0, row0, chunk_m);
    ColdRecipe* recipe = nullptr;
    {
      std::lock_guard lock(ctx->cold_mutex);
      recipe = &fp8_linear_cold_recipe(*ctx, static_cast<uint64_t>(chunk_m),
                                       static_cast<uint64_t>(k_in),
                                       static_cast<uint64_t>(n_out), has_bias, bias_bf16);
    }
    if (has_bias) {
      launch_cold_recipe_addrs(*ctx, stream, *recipe,
                               {address_of(x_sub, *ctx), w_addr, s_addr, b_addr,
                                address_of(o_sub, *ctx)},
                               "fp8_linear");
    } else {
      launch_cold_recipe_addrs(*ctx, stream, *recipe,
                               {address_of(x_sub, *ctx), w_addr, s_addr,
                                address_of(o_sub, *ctx)},
                               "fp8_linear");
    }
  }
  return is_3d ? out_2d.reshape({input.size(0), input.size(1), n_out}) : out_2d;
}

at::Tensor paged_attn(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                      const at::Tensor& key_pool, const at::Tensor& value_pool,
                      c10::intrusive_ptr<PagedMetadata> metadata, int64_t head_dim, double scale,
                      double softcap = 0.0, int64_t sliding_window = -1) {
  TORCH_CHECK(metadata, "GaudiRT paged attention: metadata is required");
  TORCH_CHECK(query.dim() == 2 && key_pool.dim() == 3 &&
              (head_dim == 64 || head_dim == 128 || head_dim == 256),
              "GaudiRT paged attention: invalid tensor ranks or head dimension");
  const auto q_heads = query.size(1) / head_dim;
  const auto kv_heads = key_pool.size(1);
  auto plan = sliding_window > 0
      ? metadata->attention_plan_for(q_heads, kv_heads, head_dim, sliding_window)
      : metadata->attention_plan(q_heads, kv_heads, head_dim);
  return paged_attn_validated(query, key, value, key_pool, value_pool,
                              metadata->row_locations(), metadata->row_requests(), metadata->rotary_positions(),
                              plan, metadata->rotary_header(), head_dim, scale, softcap, sliding_window);
}

ColdRecipe& rotary_recipe(Context& ctx, uint32_t bucket, uint64_t q_width,
                          uint64_t k_width, uint64_t cache_rows, int32_t head_dim,
                          int32_t rotary_dim, bool is_neox) {
  std::ostringstream signature;
  signature << "rotary_v1;" << bucket << ":" << q_width << ":" << k_width << ":"
            << cache_rows << ":" << head_dim << ":" << rotary_dim << ":" << is_neox;
  const auto structure = signature.str();
  const auto digest = common::sha256_bytes(reinterpret_cast<const uint8_t*>(structure.data()), structure.size());
  const auto prefix = "g" + digest.substr(0, 12) + "_b" + std::to_string(bucket);
  const auto key = "rotary_" + digest;
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  struct TensorShape { synDataType type; std::vector<uint64_t> dims; };
  const std::array<TensorShape, 7> shapes{{
      {syn_type_bf16, {q_width, bucket}}, {syn_type_bf16, {k_width, bucket}},
      {syn_type_int32, {bucket}}, {syn_type_bf16, {static_cast<uint64_t>(rotary_dim), cache_rows}},
      {syn_type_int32, {1}}, {syn_type_bf16, {q_width, bucket}}, {syn_type_bf16, {k_width, bucket}}}};
  auto compiled = std::make_unique<ColdRecipe>(shapes.size());
  {
    SynapseGraphBuilder builder(prefix, *compiled);
    std::array<synTensor, 7> tensors{};
    for (size_t i = 0; i < shapes.size(); ++i)
      tensors[i] = builder.tensor(shapes[i].type, shapes[i].dims, static_cast<int>(i));
    builder.node(NodeSpec{"gk_rotary_bf16_v1",
                          {tensors[0], tensors[1], tensors[2], tensors[3], tensors[4]},
                          {tensors[5], tensors[6]},
                          RotaryParameters{head_dim, rotary_dim, is_neox}});
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(compiled));
  TORCH_CHECK(inserted, "GaudiRT rotary: duplicate recipe");
  return *it->second;
}

std::tuple<at::Tensor, at::Tensor> rotary_embedding_validated(const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& cache, const at::Tensor& positions, const at::Tensor& header, int64_t context,
    int64_t head_dim, int64_t rotary_dim, bool is_neox) {
  TORCH_CHECK(head_dim > 0 && head_dim <= INT32_MAX && rotary_dim > 0 && rotary_dim <= head_dim &&
              rotary_dim % 2 == 0, "GaudiRT rotary: invalid head or rotary dimension");
  auto ctx = current();
  for (const auto& tensor : {query, key, cache})
    TORCH_CHECK(tensor.device().type() == c10::kPrivateUse1 && tensor.device().index() == ctx->device_index &&
                tensor.scalar_type() == at::kBFloat16, "GaudiRT rotary: expected gaudirt BF16 tensors");
  TORCH_CHECK(query.dim() == 2 && key.dim() == 2 && query.size(0) > 0 && query.size(0) <= kMaxBucketRows &&
              key.size(0) == query.size(0) && query.size(1) > 0 && key.size(1) > 0 &&
              query.size(1) <= INT32_MAX && key.size(1) <= INT32_MAX &&
              query.size(1) % head_dim == 0 && key.size(1) % head_dim == 0,
              "GaudiRT rotary: invalid query or key geometry");
  TORCH_CHECK(cache.dim() == 2 && context > 0 && cache.size(0) >= context && cache.size(0) <= INT32_MAX &&
              cache.size(1) == rotary_dim, "GaudiRT rotary: cache does not cover validated positions");
  const auto rows = query.size(0);
  const auto bucket = std::bit_ceil(static_cast<uint32_t>(rows));
  TORCH_CHECK(positions.device() == query.device() && positions.scalar_type() == at::kInt &&
              positions.dim() == 1 && positions.size(0) == rows && positions.is_contiguous() &&
              positions.storage_offset() >= 0 &&
              static_cast<uint64_t>(positions.storage_offset()) * sizeof(int32_t) <= positions.storage().nbytes() &&
              static_cast<uint64_t>(bucket) * sizeof(int32_t) <= positions.storage().nbytes() -
                  static_cast<uint64_t>(positions.storage_offset()) * sizeof(int32_t) &&
              header.device() == query.device() && header.scalar_type() == at::kInt &&
              header.dim() == 1 && header.size(0) == 1 && header.is_contiguous(),
              "GaudiRT rotary: invalid validated metadata tensors");
  auto stream = ctx->stream();
  auto cache_value = cache;
  auto cache_address = address_of(cache_value, *ctx);
  if (!cache_value.is_contiguous() || cache_address % BlockCachingAllocator::kAlignment) {
    cache_value = at::empty(cache.sizes(), cache.options());
    copy(cache_value, cache, true);
    cache_address = address_of(cache_value, *ctx);
  }
  auto q_out = bucket_output(query, at::kBFloat16, bucket, rows, query.size(1));
  auto k_out = bucket_output(key, at::kBFloat16, bucket, rows, key.size(1));
  const auto q_out_address = address_of(q_out, *ctx), k_out_address = address_of(k_out, *ctx);
  std::lock_guard lock(ctx->cold_mutex);
  auto& recipe = rotary_recipe(*ctx, bucket, query.size(1), key.size(1), cache.size(0),
                               static_cast<int32_t>(head_dim), static_cast<int32_t>(rotary_dim), is_neox);
  auto graph_pool = [&]() -> GraphPool& {
    if (!ctx->graph_pool) {
      const uint64_t budget = std::min<uint64_t>(ctx->allocator.capacity_bytes() / 8, uint64_t{1} << 30);
      TORCH_CHECK(budget >= 256, "GaudiRT rotary: HBM budget is too small for graph temporaries");
      ctx->ensure_graph_pool(budget, stream);
    }
    return *ctx->graph_pool;
  };
  std::vector<std::unique_ptr<GraphTemporary>> staged;
  std::vector<std::pair<uint64_t, uint64_t>> reserved{{cache_address, cache_value.nbytes()}};
  auto bind_input = [&](const at::Tensor& input) {
    const auto address = address_of(input, *ctx);
    ctx->allocator.record_stream(address, stream);
    const uint64_t bytes = static_cast<uint64_t>(bucket) * input.size(1) * sizeof(uint16_t);
    const uint64_t offset = static_cast<uint64_t>(input.storage_offset()) * input.element_size();
    const uint64_t storage = input.storage().nbytes();
    bool direct = input.is_contiguous() && address % BlockCachingAllocator::kAlignment == 0 &&
                  offset <= storage && bytes <= storage - offset;
    for (const auto& [other, length] : reserved)
      if (address < other + length && other < address + bytes) direct = false;
    auto binding = address;
    if (!direct) {
      auto temporary = std::make_unique<GraphTemporary>(graph_pool(), stream, bytes);
      binding = temporary->address;
      const Layout layout(input);
      dma_copy(binding, nullptr, address, &layout, 0, input.numel(), input.element_size(), stream, DRAM_TO_DRAM);
      staged.push_back(std::move(temporary));
    }
    reserved.emplace_back(binding, bytes);
    return binding;
  };
  const auto q_address = bind_input(query), k_address = bind_input(key);
  const auto positions_address = address_of(positions, *ctx);
  const auto header_address = address_of(header, *ctx);
  TORCH_CHECK(positions_address % BlockCachingAllocator::kAlignment == 0 &&
              header_address % BlockCachingAllocator::kAlignment == 0,
              "GaudiRT rotary: validated metadata must be aligned");
  for (auto address : {cache_address, positions_address, header_address, q_out_address, k_out_address})
    ctx->allocator.record_stream(address, stream);
  std::unique_ptr<GraphTemporary> workspace;
  if (recipe.workspace) workspace = std::make_unique<GraphTemporary>(graph_pool(), stream, recipe.workspace);
  auto bindings = recipe.tensors;
  const uint64_t addresses[] = {q_address, k_address, positions_address, cache_address,
                                header_address, q_out_address, k_out_address};
  for (size_t i = 0; i < bindings.size(); ++i) bindings[i].pTensorAddress = addresses[i];
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(), workspace ? workspace->address : 0,
                        recipe.recipe, 0) == synSuccess, "GaudiRT rotary: launch failed");
  return {q_out, k_out};
}

std::tuple<at::Tensor, at::Tensor> rotary_embedding(const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& cache, c10::intrusive_ptr<PagedMetadata> metadata,
    int64_t head_dim, int64_t rotary_dim, bool is_neox) {
  TORCH_CHECK(metadata, "GaudiRT rotary: metadata is required");
  return rotary_embedding_validated(query, key, cache, metadata->rotary_positions(),
                                    metadata->rotary_header(), metadata->context_,
                                    head_dim, rotary_dim, is_neox);
}
}  // namespace gaudirt::generic

TORCH_LIBRARY(gaudirt, m) {
  m.class_<gaudirt::generic::PagedMetadata>("PagedMetadata")
      .def(torch::init<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t>())
      .def_static("from_device", &gaudirt::generic::PagedMetadata::from_device)
      .def_static("from_device_with_tokens", &gaudirt::generic::PagedMetadata::from_device_with_tokens)
      .def_static("_from_scheduler", &gaudirt::generic::PagedMetadata::from_scheduler)
      .def_static("_from_scheduler_fused", &gaudirt::generic::PagedMetadata::from_scheduler_fused)
      .def("rows", &gaudirt::generic::PagedMetadata::rows)
      .def("slots", &gaudirt::generic::PagedMetadata::slots)
      .def("context", &gaudirt::generic::PagedMetadata::context)
      .def("forward_tensors", &gaudirt::generic::PagedMetadata::forward_tensors)
      .def("rotary_positions", &gaudirt::generic::PagedMetadata::rotary_positions)
      .def("model_positions", &gaudirt::generic::PagedMetadata::model_positions)
      .def("rotary_header", &gaudirt::generic::PagedMetadata::rotary_header)
      .def("row_locations", &gaudirt::generic::PagedMetadata::row_locations)
      .def("row_requests", &gaudirt::generic::PagedMetadata::row_requests)
      .def("request_mapping", &gaudirt::generic::PagedMetadata::request_mapping)
      .def("attention_plan", &gaudirt::generic::PagedMetadata::attention_plan)
      .def("attention_plan_for", &gaudirt::generic::PagedMetadata::attention_plan_for)
      .def("last_token_indices", &gaudirt::generic::PagedMetadata::last_token_indices)
      .def("token_ids", &gaudirt::generic::PagedMetadata::token_ids)
      .def("vocabulary", &gaudirt::generic::PagedMetadata::vocabulary);
  m.def("rms_norm(Tensor input, Tensor weight, float epsilon, float weight_offset=0.0) -> Tensor");
  m.def("fused_add_rms_norm(Tensor input, Tensor residual, Tensor weight, float epsilon, float weight_offset=0.0) -> (Tensor, Tensor)");
  m.def("silu_and_mul(Tensor input, float clamp_limit=0.0) -> Tensor");
  m.def("gelu_and_mul(Tensor input, str approximate=\"none\") -> Tensor");
  m.def("block_fp8_linear(Tensor input, Tensor weight, Tensor scales, Tensor? bias=None) -> Tensor");
  m.def("fp8_linear(Tensor input, Tensor weight, Tensor scales, Tensor? bias=None) -> Tensor");
  m.def("paged_attn(Tensor query, Tensor key, Tensor value, Tensor(a!) key_pool, Tensor(b!) value_pool, "
        "__torch__.torch.classes.gaudirt.PagedMetadata metadata, int head_dim, float scale, "
        "float softcap=0.0, int sliding_window=-1) -> Tensor");
  m.def("_paged_attn_validated(Tensor query, Tensor key, Tensor value, Tensor(a!) key_pool, Tensor(b!) value_pool, "
        "Tensor locations, Tensor requests, Tensor positions, Tensor mapping, Tensor header, "
        "int head_dim, float scale, float softcap=0.0, int sliding_window=-1) -> Tensor");
  m.def("rotary_embedding(Tensor query, Tensor key, Tensor cache, "
        "__torch__.torch.classes.gaudirt.PagedMetadata metadata, int head_dim, int rotary_dim, bool is_neox) "
        "-> (Tensor, Tensor)");
  m.def("rotary_embedding_positions(Tensor query, Tensor key, Tensor cache, Tensor positions, "
        "int head_dim, int rotary_dim, bool is_neox) -> (Tensor, Tensor)");
  m.def("_rotary_embedding_validated(Tensor query, Tensor key, Tensor cache, Tensor positions, "
        "Tensor header, int context, int head_dim, int rotary_dim, bool is_neox) -> (Tensor, Tensor)");
  m.def("softcap_(Tensor(a!) logits, float cap) -> Tensor(a!)");
  m.def("sample_from_logits(Tensor logits, Tensor temperatures, Tensor top_ps, Tensor top_ks, Tensor min_ps, "
        "Tensor? seeds=None, Tensor? positions=None, bool nan_to_neg_inf=True) -> Tensor");
  m.def("apply_token_bitmask_inplace_(Tensor(a!) logits, Tensor bitmask, Tensor? indices=None, "
        "int vocab_size=-1, bool mask_tail=False) -> Tensor(a!)");
  m.def("_index_select_validated(Tensor input, int axis, Tensor indices) -> Tensor");
  m.def("_index_put_validated_(Tensor(a!) input, Tensor indices, Tensor values) -> Tensor(a!)");
  m.def("_advance_decode_lengths(Tensor seq_lens, Tensor orig_seq_lens) -> (Tensor, Tensor)");
  m.def("swiglu_oai(Tensor gate_up, float alpha=1.702, float limit=7.0, float up_bias=1.0) -> Tensor");
  m.def("rms_norm_gated(Tensor x, Tensor gate, Tensor weight, float epsilon, int gate_mode, int norm_before_gate) -> Tensor");
  m.def("mxfp4_linear(Tensor input, Tensor weight, Tensor weight_scale, Tensor? bias=None) -> Tensor");
  m.def("_moe_router_topk_validated(Tensor logits, Tensor? correction_bias, int top_k, int scoring_mode, bool renormalize, float routed_scale) -> (Tensor, Tensor)");
  m.def("_fused_moe_validated(Tensor hidden_states, Tensor w13_weight, Tensor w2_weight, Tensor topk_weights, Tensor topk_ids, Tensor? w13_scale, Tensor? w2_scale, int quant_mode, int activation_mode, int ep_rank, int ep_size, float clamp_limit=0.0, Tensor? w13_col_exp=None, Tensor? w2_col_exp=None) -> Tensor");
  m.def("_causal_conv1d_update_validated(Tensor x, Tensor conv_state, Tensor weight_t, Tensor? bias, Tensor state_indices, bool apply_silu, int pad_slot_id) -> Tensor");
  m.def("_causal_conv1d_fn_validated(Tensor x, Tensor conv_state, Tensor weight_t, Tensor? bias, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, bool apply_silu, int pad_slot_id) -> Tensor");
  m.def("_gdn_recurrent_validated(Tensor q, Tensor k, Tensor v, Tensor a_or_g, Tensor b_or_beta, Tensor? A_log, Tensor? dt_bias, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor ssm_state, float q_scale, float gate_lower_bound=0.0) -> Tensor");
  m.def("_gdn_attn_validated(Tensor mixed_qkv, Tensor conv_state, Tensor weight_t, Tensor? bias, Tensor a_or_g, Tensor b_or_beta, Tensor? A_log, Tensor? dt_bias, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor ssm_state, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim, bool apply_silu, int pad_slot_id, bool is_decode, float q_scale, float gate_lower_bound=0.0) -> Tensor");
  m.def("_mamba_slot_clear_(Tensor(a!) state, Tensor slots) -> ()");
  m.def("_mamba_slot_copy_(Tensor(a!) state, Tensor src_slots, Tensor dst_slots) -> ()");
  m.def("_rank_sum_validated(Tensor gathered, int world_size) -> Tensor");
  m.def("_sdpa_validated(Tensor query, Tensor key, Tensor value, Tensor? attn_mask, bool is_causal, bool has_scale, float scale, bool enable_gqa, bool is_seq_first=False) -> Tensor");
  m.def("sdpa_with_sink(Tensor query, Tensor key, Tensor value, Tensor sinks, Tensor? attn_mask=None, bool is_causal=False, float? scale=None, bool enable_gqa=False, bool is_seq_first=False) -> Tensor");
  m.def("_sdpa_with_sink_validated(Tensor query, Tensor key, Tensor value, Tensor sinks, Tensor? attn_mask, bool is_causal, bool has_scale, float scale, bool enable_gqa, bool is_seq_first=False) -> Tensor");
  m.def("block_sparse_sdpa(Tensor query, Tensor key, Tensor value, Tensor block_indices, int block_size=128, float? scale=None, bool use_fp8=True) -> Tensor");
  m.def("_block_sparse_sdpa_validated(Tensor query, Tensor key, Tensor value, Tensor block_indices, int block_size, bool has_scale, float scale, bool use_fp8, bool is_seq_first=False) -> Tensor");
  m.def("block_topk(Tensor scores, int k) -> Tensor");
  m.def("pooled_kv_topk(Tensor query, Tensor key, Tensor? prior_bias=None, int block_size=128, int k_sel=0, float keep_ratio=0.2, bool is_seq_first=False) -> Tensor");
  m.def("adaln_modulate(Tensor x, Tensor mod_table, Tensor adaln_idx, Tensor? gamma, float epsilon, int shift_chunk, int scale_chunk) -> Tensor");
  m.def("gated_residual_add(Tensor residual, Tensor sub, Tensor mod_table, Tensor adaln_idx, int gate_chunk) -> Tensor");
  m.def("mhc_pre(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters) -> (Tensor, Tensor, Tensor)");
  m.def("mhc_post(Tensor x, Tensor residual, Tensor h_post, Tensor h_res) -> Tensor");
  m.def("act_qdq_fp8_g32(Tensor input) -> Tensor");
  m.def("mhc_mix_stats(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters) -> (Tensor, Tensor, Tensor)");
  m.def("mhc_combine(Tensor residual, Tensor pre) -> Tensor");
  m.def("engram_gate(Tensor streams, Tensor kv, Tensor gate_product, float epsilon, float clamp_value) -> Tensor");
  m.def("rope_tail(Tensor input, Tensor rope_table, Tensor positions, int rope_dim, bool inverse=False) -> Tensor");
  m.def("grouped_linear(Tensor input, Tensor weight) -> Tensor");
  m.def("dsv4_key_source_select(Tensor x_norm, Tensor q_lora, Tensor seq_slot, Tensor positions, Tensor first_pos, Tensor bucket_meta, Tensor? wkv_comp, Tensor? wgate_comp, Tensor? comp_norm, Tensor? idx_wk, Tensor? idx_k_norm, Tensor idx_wq, Tensor idx_weights_proj, Tensor? rope_table, Tensor rope_pairs, Tensor(a!)? compressed_cache, Tensor(b!) index_cache, Tensor(c!)? comp_kv_state, Tensor(d!)? comp_score_state, int ratio, int top_k, int sequences, int slot_capacity, float rms_eps) -> Tensor");
  m.def("dsv4_sparse_attn(Tensor q, Tensor kv, Tensor seq_slot, Tensor positions, Tensor first_pos, Tensor sink, Tensor(a!) window_pool, Tensor? compressed_cache, Tensor? selection, int sequences, int window_size, float softmax_scale) -> Tensor");
  m.def("transpose_3d_kn(Tensor input) -> Tensor");
  m.def("mxfp4_col_exp(Tensor scales_kn) -> Tensor");
  m.def("dequant_fp8_g32_to_bf16(Tensor weight_fp8, Tensor scales_e8m0) -> Tensor");
  m.def("apply_rope(Tensor x, Tensor sin, Tensor cos, int mode=1) -> Tensor");
}

TORCH_LIBRARY_IMPL(gaudirt, PrivateUse1, m) {
  m.impl("rms_norm", TORCH_FN(gaudirt::generic::rms_norm));
  m.impl("fused_add_rms_norm", TORCH_FN(gaudirt::generic::fused_add_rms_norm));
  m.impl("silu_and_mul", TORCH_FN(gaudirt::generic::bucket_silu_and_mul));
  m.impl("gelu_and_mul", TORCH_FN(gaudirt::generic::gelu_and_mul));
  m.impl("block_fp8_linear", TORCH_FN(gaudirt::generic::bucket_block_fp8));
  m.impl("fp8_linear", TORCH_FN(gaudirt::generic::bucket_fp8));
  m.impl("paged_attn", TORCH_FN(gaudirt::generic::paged_attn));
  m.impl("_paged_attn_validated", TORCH_FN(gaudirt::generic::paged_attn_validated));
  m.impl("rotary_embedding", TORCH_FN(gaudirt::generic::rotary_embedding));
  m.impl("rotary_embedding_positions", TORCH_FN(gaudirt::generic::rotary_embedding_positions));
  m.impl("_rotary_embedding_validated", TORCH_FN(gaudirt::generic::rotary_embedding_validated));
  m.impl("softcap_", TORCH_FN(gaudirt::generic::softcap_));
  m.impl("sample_from_logits", TORCH_FN(gaudirt::generic::sample_from_logits));
  m.impl("apply_token_bitmask_inplace_", TORCH_FN(gaudirt::generic::apply_token_bitmask_inplace_));
  m.impl("_index_select_validated", TORCH_FN(gaudirt::generic::index_select_validated));
  m.impl("_index_put_validated_", TORCH_FN(gaudirt::generic::index_put_validated));
  m.impl("_advance_decode_lengths", TORCH_FN(gaudirt::generic::advance_decode_lengths));
  m.impl("swiglu_oai", TORCH_FN(gaudirt::generic::swiglu_oai));
  m.impl("rms_norm_gated", TORCH_FN(gaudirt::generic::rms_norm_gated));
  m.impl("mxfp4_linear", TORCH_FN(gaudirt::generic::mxfp4_linear));
  m.impl("_moe_router_topk_validated", TORCH_FN(gaudirt::generic::moe_router_topk_validated));
  m.impl("_fused_moe_validated", TORCH_FN(gaudirt::generic::fused_moe_validated));
  m.impl("_causal_conv1d_update_validated", TORCH_FN(gaudirt::generic::causal_conv1d_update_validated));
  m.impl("_causal_conv1d_fn_validated", TORCH_FN(gaudirt::generic::causal_conv1d_fn_validated));
  m.impl("_gdn_recurrent_validated", TORCH_FN(gaudirt::generic::gdn_recurrent_validated));
  m.impl("_gdn_attn_validated", TORCH_FN(gaudirt::generic::gdn_attn_validated));
  m.impl("_mamba_slot_clear_", TORCH_FN(gaudirt::generic::mamba_slot_clear_));
  m.impl("_mamba_slot_copy_", TORCH_FN(gaudirt::generic::mamba_slot_copy_));
  m.impl("_rank_sum_validated", TORCH_FN(gaudirt::generic::rank_sum_validated));
  m.impl("_sdpa_validated", TORCH_FN(gaudirt::generic::sdpa_validated));
  m.impl("sdpa_with_sink", TORCH_FN(gaudirt::generic::sdpa_with_sink_op));
  m.impl("_sdpa_with_sink_validated", TORCH_FN(gaudirt::generic::sdpa_with_sink_validated));
  m.impl("block_sparse_sdpa", TORCH_FN(gaudirt::generic::block_sparse_sdpa_op));
  m.impl("_block_sparse_sdpa_validated", TORCH_FN(gaudirt::generic::block_sparse_sdpa_validated));
  m.impl("block_topk", TORCH_FN(gaudirt::generic::block_topk_op));
  m.impl("pooled_kv_topk", TORCH_FN(gaudirt::generic::pooled_kv_topk_op));
  m.impl("adaln_modulate", TORCH_FN(gaudirt::generic::adaln_modulate_op));
  m.impl("gated_residual_add", TORCH_FN(gaudirt::generic::gated_residual_add_op));
  m.impl("mhc_pre", TORCH_FN(gaudirt::generic::mhc_pre_op));
  m.impl("mhc_post", TORCH_FN(gaudirt::generic::mhc_post_op));
  m.impl("act_qdq_fp8_g32", TORCH_FN(gaudirt::generic::act_qdq_fp8_g32_op));
  m.impl("mhc_mix_stats", TORCH_FN(gaudirt::generic::mhc_mix_stats_op));
  m.impl("mhc_combine", TORCH_FN(gaudirt::generic::mhc_combine_op));
  m.impl("engram_gate", TORCH_FN(gaudirt::generic::engram_gate_op));
  m.impl("rope_tail", TORCH_FN(gaudirt::generic::rope_tail_op));
  m.impl("grouped_linear", TORCH_FN(gaudirt::generic::grouped_linear_op));
  m.impl("dsv4_key_source_select", TORCH_FN(gaudirt::generic::dsv4_key_source_select_op));
  m.impl("dsv4_sparse_attn", TORCH_FN(gaudirt::generic::dsv4_sparse_attn_op));
  m.impl("transpose_3d_kn", TORCH_FN(gaudirt::generic::transpose_3d_kn_op));
  m.impl("mxfp4_col_exp", TORCH_FN(gaudirt::generic::mxfp4_col_exp_op));
  m.impl("dequant_fp8_g32_to_bf16", TORCH_FN(gaudirt::generic::dequant_fp8_g32_to_bf16_op));
  m.impl("apply_rope", TORCH_FN(gaudirt::generic::apply_rope_op));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::register_exception_translator([](std::exception_ptr p) {
    auto set_torch_oom = [](const char* msg) {
      PyObject* oom_type = nullptr;
      if (PyObject* torch_mod = PyImport_ImportModule("torch")) {
        oom_type = PyObject_GetAttrString(torch_mod, "OutOfMemoryError");
        Py_DECREF(torch_mod);
      }
      if (oom_type) {
        PyErr_SetString(oom_type, msg);
        Py_DECREF(oom_type);
      } else {
        PyErr_Clear();
        PyErr_SetString(PyExc_MemoryError, msg);
      }
    };
    try {
      if (p) std::rethrow_exception(p);
    } catch (const c10::OutOfMemoryError& e) {
      set_torch_oom(e.what_without_backtrace());
    } catch (const gaudirt::OutOfMemoryError& e) {
      set_torch_oom(e.what());
    }
  });
  gaudirt::generic::register_backend();
  pybind11::module_::import("torch.distributed");
  m.def("device_count", []() { return static_cast<int>(gaudirt::generic::device_count()); });
  m.def("current_device", []() { return static_cast<int>(gaudirt::generic::current_device_index()); });
  m.def("set_device", [](int index) {
    TORCH_CHECK(index >= 0 && index <= 127, "GaudiRT: invalid device index ", index);
    gaudirt::generic::set_device_index(static_cast<c10::DeviceIndex>(index));
  });
  m.def("visible_module_for_device", [](int index) {
    TORCH_CHECK(index >= 0 && index <= 127, "GaudiRT: invalid device index ", index);
    return gaudirt::generic::visible_module_for_device(static_cast<c10::DeviceIndex>(index));
  });
  m.def("configure_default_runtime", &gaudirt::generic::configure_default_runtime);
  m.def("initialize_current_device", &gaudirt::generic::initialize_current_device);
  m.def("initialize", &gaudirt::generic::initialize);
  m.def("is_initialized", &gaudirt::generic::is_initialized);
  m.def("memory_info", &gaudirt::generic::memory_info);
  m.def("physical_memory_info", &gaudirt::generic::physical_memory_info);
  m.def("shutdown", &gaudirt::generic::shutdown);
  m.def("_shutdown_at_exit", &gaudirt::generic::shutdown_at_exit, pybind11::arg("abnormal") = false);
  m.def("_abort_process_groups", &gaudirt::generic::abort_all_process_groups,
        pybind11::arg("reason") = "python_exception");
  m.def("pci_bus_id_for_module", &gaudirt::generic::CommunicatorRegistry::pci_bus_id_for_module);
  m.def("synchronize", &gaudirt::generic::synchronize);
  m.def("empty_cache", &gaudirt::generic::empty_cache);
  m.def("memory_allocated", &gaudirt::generic::memory_allocated);
  m.def("max_memory_allocated", &gaudirt::generic::max_memory_allocated);
  m.def("largest_free_block", &gaudirt::generic::largest_free_block);
  m.def("recipe_cache_stats", &gaudirt::generic::recipe_cache_stats);
  m.def("_recipe_cache_keys", &gaudirt::generic::recipe_cache_keys);
  m.def("_prepare_strided_input", &gaudirt::generic::prepare_strided_input,
        pybind11::arg("input"), pybind11::arg("allow_large") = false);
  m.def("_allocate_paged_kv", &gaudirt::generic::allocate_paged_kv);
  m.def("_allocate_paged_slots", &gaudirt::generic::allocate_paged_slots);
  m.def("_release_paged_slots", &gaudirt::generic::release_paged_slots);
  m.def("_restore_staged_alias", &gaudirt::generic::restore_staged_alias);
  m.def("_feature_view", &gaudirt::generic::feature_view);
  m.def("_reshape_view", &gaudirt::generic::reshape_view);
  m.def("_transpose_feature_view", &gaudirt::generic::transpose_feature_view);
  m.def("_rotary_static_rows_for", &gaudirt::generic::rotary_static_rows_for);
  m.def("_paged_kv_descriptor_slots_for", &gaudirt::generic::paged_kv_descriptor_slots);
  m.attr("_max_rotary_static_rows") = gaudirt::generic::kMaxRotaryStaticRows;
  m.attr("_max_paged_kv_slots") = gaudirt::generic::kMaxPagedKvSlots;
  m.attr("_max_bucket_rows") = gaudirt::generic::kMaxBucketRows;
  pybind11::class_<gaudirt::generic::ModelStateWatcher>(m, "_ModelStateWatcher")
      .def(pybind11::init<>())
      .def_static("supported", &gaudirt::generic::ModelStateWatcher::supported)
      .def("watch_dict", &gaudirt::generic::ModelStateWatcher::watch_dict)
      .def("watch_type", &gaudirt::generic::ModelStateWatcher::watch_type)
      .def("valid", &gaudirt::generic::ModelStateWatcher::valid)
      .def("_check_guard", &gaudirt::generic::ModelStateWatcher::check_guard)
      .def("invalidate", &gaudirt::generic::ModelStateWatcher::invalidate)
      .def("clear", &gaudirt::generic::ModelStateWatcher::clear);
  m.def("_paged_attn_kv_tile", [](int64_t) { return static_cast<int>(gaudirt::generic::kTileKvBucket); });
  m.def("bucket_linear", &gaudirt::generic::bucket_linear,
        pybind11::arg("input"), pybind11::arg("weight"), pybind11::arg("bias") = pybind11::none());
  using gaudirt::generic::CollectiveKind;
  using gaudirt::generic::FxNode;
  using gaudirt::generic::FxOp;
  using gaudirt::generic::ProcessGroupGaudiRT;
  pybind11::enum_<CollectiveKind>(m, "CollectiveKind")
      .value("AllReduce", CollectiveKind::AllReduce)
      .value("AllGather", CollectiveKind::AllGather)
      .value("AllGatherDimLast", CollectiveKind::AllGatherDimLast)
      .value("ReduceScatter", CollectiveKind::ReduceScatter)
      .value("AllToAll", CollectiveKind::AllToAll);
  pybind11::class_<ProcessGroupGaudiRT, c10d::Backend, c10::intrusive_ptr<ProcessGroupGaudiRT>>(
      m, "ProcessGroupGaudiRT")
      .def("ensure_initialized", &ProcessGroupGaudiRT::ensure_initialized)
      .def("comm_id", &ProcessGroupGaudiRT::comm_id)
      .def("device_index", &ProcessGroupGaudiRT::device_index);
  m.def("_create_process_group_gaudirt", &gaudirt::generic::create_process_group_gaudirt);
  pybind11::enum_<FxOp>(m, "FxOp")
      .value("linear", FxOp::linear).value("add", FxOp::add).value("rms_norm", FxOp::rms_norm)
      .value("silu_and_mul", FxOp::silu_and_mul).value("feature_slice", FxOp::feature_slice)
      .value("fused_add_rms_norm", FxOp::fused_add_rms_norm).value("fused_residual", FxOp::fused_residual)
      .value("rotary", FxOp::rotary).value("rotary_key", FxOp::rotary_key)
      .value("embedding", FxOp::embedding).value("shard_embedding", FxOp::shard_embedding)
      .value("gather_rows", FxOp::gather_rows).value("cast", FxOp::cast)
      .value("sub", FxOp::sub).value("mul", FxOp::mul).value("div", FxOp::div)
      .value("concat", FxOp::concat).value("bmm", FxOp::bmm).value("reshape", FxOp::reshape)
      .value("transpose", FxOp::transpose).value("copy", FxOp::copy)
      .value("scalar_add", FxOp::scalar_add).value("scalar_sub", FxOp::scalar_sub)
      .value("scalar_mul", FxOp::scalar_mul).value("scalar_div", FxOp::scalar_div)
      .value("block_fp8_linear", FxOp::block_fp8_linear).value("fp8_linear", FxOp::fp8_linear)
      .value("ewise_unary", FxOp::ewise_unary).value("gelu_and_mul", FxOp::gelu_and_mul)
      .value("rotary_pos", FxOp::rotary_pos)
      .value("minimum", FxOp::minimum).value("maximum", FxOp::maximum).value("where", FxOp::where)
      .value("eq", FxOp::eq).value("ne", FxOp::ne).value("lt", FxOp::lt)
      .value("le", FxOp::le).value("gt", FxOp::gt).value("ge", FxOp::ge)
      .value("scalar_eq", FxOp::scalar_eq).value("scalar_ne", FxOp::scalar_ne)
      .value("scalar_lt", FxOp::scalar_lt).value("scalar_le", FxOp::scalar_le)
      .value("scalar_gt", FxOp::scalar_gt).value("scalar_ge", FxOp::scalar_ge)
      .value("isnan", FxOp::isnan).value("logical_and", FxOp::logical_and)
      .value("logical_or", FxOp::logical_or).value("logical_not", FxOp::logical_not)
      .value("bitwise_and", FxOp::bitwise_and).value("bitwise_or", FxOp::bitwise_or)
      .value("expand", FxOp::expand).value("slice_dim", FxOp::slice_dim)
      .value("sum_dim", FxOp::sum_dim).value("mean_dim", FxOp::mean_dim).value("amax_dim", FxOp::amax_dim)
      .value("softmax", FxOp::softmax).value("log_softmax", FxOp::log_softmax)
      .value("layer_norm", FxOp::layer_norm).value("full_like", FxOp::full_like)
      .value("rms_norm_gated", FxOp::rms_norm_gated).value("mxfp4_linear", FxOp::mxfp4_linear)
      .value("moe_router_topk", FxOp::moe_router_topk).value("moe_router_ids", FxOp::moe_router_ids)
      .value("rank_sum", FxOp::rank_sum)
      .value("fused_moe", FxOp::fused_moe).value("gdn_attn", FxOp::gdn_attn)
      .value("adaln_modulate", FxOp::adaln_modulate)
      .value("gated_residual_add", FxOp::gated_residual_add)
      .value("mhc_pre", FxOp::mhc_pre)
      .value("mhc_pre_res", FxOp::mhc_pre_res)
      .value("mhc_pre_post", FxOp::mhc_pre_post)
      .value("mhc_post", FxOp::mhc_post)
      .value("act_qdq_fp8_g32", FxOp::act_qdq_fp8_g32)
      .value("mhc_mix_stats", FxOp::mhc_mix_stats)
      .value("mhc_mix_post", FxOp::mhc_mix_post)
      .value("mhc_mix_comb", FxOp::mhc_mix_comb)
      .value("mhc_combine", FxOp::mhc_combine)
      .value("engram_gate", FxOp::engram_gate)
      .value("rope_tail", FxOp::rope_tail)
      .value("grouped_linear", FxOp::grouped_linear)
      .value("dsv4_key_source_select", FxOp::dsv4_key_source_select)
      .value("dsv4_sparse_attn", FxOp::dsv4_sparse_attn)
      .value("swiglu_oai", FxOp::swiglu_oai)
      .value("apply_rope", FxOp::apply_rope);
  pybind11::class_<FxNode>(m, "FxNode")
      .def_readonly("op", &FxNode::op)
      .def_static("unary", &FxNode::unary).def_static("binary", &FxNode::binary)
      .def_static("ternary", &FxNode::ternary)
      .def_static("linear", &FxNode::linear).def_static("slice", &FxNode::slice)
      .def_static("slice_dim", &FxNode::slice_dim)
      .def_static("block_fp8", &FxNode::block_fp8)
      .def_static("fp8", &FxNode::fp8)
      .def_static("norm", &FxNode::norm, pybind11::arg("input"), pybind11::arg("weight"),
                  pybind11::arg("epsilon"), pybind11::arg("weight_offset") = 0.f)
      .def_static("fused_norm", &FxNode::fused_norm, pybind11::arg("input"), pybind11::arg("residual"),
                  pybind11::arg("weight"), pybind11::arg("epsilon"),
                  pybind11::arg("weight_offset") = 0.f)
      .def_static("rotary", &FxNode::rotary).def_static("rotary_pos", &FxNode::rotary_pos)
      .def_static("cast", &FxNode::cast).def_static("cast_dtype", &FxNode::cast_dtype)
      .def_static("concat", &FxNode::concat).def_static("concat_dim", &FxNode::concat_dim)
      .def_static("reshape", &FxNode::reshape).def_static("expand", &FxNode::expand)
      .def_static("transpose", &FxNode::transpose).def_static("scalar", &FxNode::scalar)
      .def_static("ewise_unary", &FxNode::ewise_unary, pybind11::arg("input"),
                  pybind11::arg("op_code"), pybind11::arg("alpha") = 0.f, pybind11::arg("beta") = 0.f)
      .def_static("gelu_and_mul", &FxNode::gelu_and_mul)
      .def_static("reduce", &FxNode::reduce)
      .def_static("softmax", &FxNode::softmax)
      .def_static("layer_norm", &FxNode::layer_norm)
      .def_static("full_like", &FxNode::full_like)
      .def_static("shard_embedding", &FxNode::shard_embedding)
      .def_static("rms_norm_gated", &FxNode::rms_norm_gated)
      .def_static("adaln_modulate", &FxNode::adaln_modulate, pybind11::arg("x"),
                  pybind11::arg("mod_table"), pybind11::arg("adaln_idx"), pybind11::arg("gamma"),
                  pybind11::arg("epsilon"), pybind11::arg("shift_chunk"), pybind11::arg("scale_chunk"))
      .def_static("gated_residual_add", &FxNode::gated_residual_add, pybind11::arg("residual"),
                  pybind11::arg("sub"), pybind11::arg("mod_table"), pybind11::arg("adaln_idx"),
                  pybind11::arg("gate_chunk"))
      .def_static("mhc_pre", &FxNode::mhc_pre, pybind11::arg("residual"),
                  pybind11::arg("fn"), pybind11::arg("scale"), pybind11::arg("base"),
                  pybind11::arg("rms_eps"), pybind11::arg("hc_pre_eps"),
                  pybind11::arg("hc_sinkhorn_eps"), pybind11::arg("post_mult"),
                  pybind11::arg("sinkhorn_iters"))
      .def_static("mhc_post", &FxNode::mhc_post, pybind11::arg("x"),
                  pybind11::arg("residual"), pybind11::arg("h_post"), pybind11::arg("h_res"))
      .def_static("mhc_mix_stats", &FxNode::mhc_mix_stats, pybind11::arg("residual"),
                  pybind11::arg("fn"), pybind11::arg("scale"), pybind11::arg("base"),
                  pybind11::arg("rms_eps"), pybind11::arg("hc_pre_eps"),
                  pybind11::arg("hc_sinkhorn_eps"), pybind11::arg("post_mult"),
                  pybind11::arg("sinkhorn_iters"))
      .def_static("mhc_combine", &FxNode::mhc_combine, pybind11::arg("residual"),
                  pybind11::arg("pre"))
      .def_static("engram_gate", &FxNode::engram_gate, pybind11::arg("streams"),
                  pybind11::arg("kv"), pybind11::arg("gate_product"),
                  pybind11::arg("epsilon"), pybind11::arg("clamp_value"))
      .def_static("rope_tail", &FxNode::rope_tail, pybind11::arg("input"),
                  pybind11::arg("rope_pairs"), pybind11::arg("positions"),
                  pybind11::arg("rope_dim"), pybind11::arg("inverse") = false)
      .def_static("grouped_linear", &FxNode::grouped_linear, pybind11::arg("input"),
                  pybind11::arg("weight"))
      .def_static("dsv4_key_source_select", &FxNode::dsv4_key_source_select,
                  pybind11::arg("x_norm"), pybind11::arg("q_lora"),
                  pybind11::arg("seq_slot"), pybind11::arg("positions"),
                  pybind11::arg("first_pos"), pybind11::arg("bucket_meta"),
                  pybind11::arg("wkv_comp"), pybind11::arg("wgate_comp"),
                  pybind11::arg("comp_norm"), pybind11::arg("idx_wk"),
                  pybind11::arg("idx_k_norm"), pybind11::arg("idx_wq"),
                  pybind11::arg("idx_weights_proj"), pybind11::arg("rope_table"),
                  pybind11::arg("rope_pairs"), pybind11::arg("compressed_cache"),
                  pybind11::arg("index_cache"), pybind11::arg("comp_kv_state"),
                  pybind11::arg("comp_score_state"), pybind11::arg("ratio"),
                  pybind11::arg("top_k"), pybind11::arg("sequences"),
                  pybind11::arg("slot_capacity"), pybind11::arg("rms_eps"))
      .def_static("dsv4_sparse_attn", &FxNode::dsv4_sparse_attn,
                  pybind11::arg("q"), pybind11::arg("kv"),
                  pybind11::arg("seq_slot"), pybind11::arg("positions"),
                  pybind11::arg("first_pos"), pybind11::arg("sink"),
                  pybind11::arg("window_pool"), pybind11::arg("compressed_cache"),
                  pybind11::arg("selection"), pybind11::arg("sequences"),
                  pybind11::arg("window_size"), pybind11::arg("softmax_scale"))
      .def_static("silu_and_mul", &FxNode::silu_and_mul, pybind11::arg("input"),
                  pybind11::arg("clamp_limit") = 0.0f)
      .def_static("swiglu_oai", &FxNode::swiglu_oai, pybind11::arg("input"),
                  pybind11::arg("alpha") = 1.702f, pybind11::arg("limit") = 7.0f,
                  pybind11::arg("up_bias") = 1.0f)
      .def_static("apply_rope", &FxNode::apply_rope, pybind11::arg("input"),
                  pybind11::arg("sin"), pybind11::arg("cos"), pybind11::arg("mode") = 1)
      .def_static("mxfp4_linear", &FxNode::mxfp4_linear,
                  pybind11::arg("input"), pybind11::arg("weight"), pybind11::arg("scale"),
                  pybind11::arg("bias") = std::nullopt)
      .def_static("moe_router_topk", &FxNode::moe_router_topk,
                  pybind11::arg("logits"), pybind11::arg("bias"),
                  pybind11::arg("top_k"), pybind11::arg("scoring_mode"),
                  pybind11::arg("renormalize"), pybind11::arg("routed_scale"))
      .def_static("rank_sum", &FxNode::rank_sum, pybind11::arg("input"), pybind11::arg("world_size"))
      .def_static("fused_moe", &FxNode::fused_moe,
                  pybind11::arg("hidden_states"), pybind11::arg("w13_weight"),
                  pybind11::arg("w2_weight"), pybind11::arg("topk_weights"),
                  pybind11::arg("topk_ids"), pybind11::arg("w13_scale"),
                  pybind11::arg("w2_scale"), pybind11::arg("quant_mode"),
                  pybind11::arg("activation_mode"), pybind11::arg("ep_rank"),
                  pybind11::arg("ep_size"), pybind11::arg("clamp_limit") = 0.0f,
                  pybind11::arg("w13_col_exp") = std::nullopt,
                  pybind11::arg("w2_col_exp") = std::nullopt)
      .def_static("gdn_attn", &FxNode::gdn_attn,
                  pybind11::arg("mixed_qkv"), pybind11::arg("conv_state"),
                  pybind11::arg("weight_t"), pybind11::arg("bias"),
                  pybind11::arg("a_or_g"), pybind11::arg("b_or_beta"),
                  pybind11::arg("a_log"), pybind11::arg("dt_bias"),
                  pybind11::arg("query_start_loc"), pybind11::arg("cache_indices"),
                  pybind11::arg("has_initial_state"), pybind11::arg("ssm_state"),
                  pybind11::arg("num_k_heads"), pybind11::arg("num_v_heads"),
                  pybind11::arg("head_k_dim"), pybind11::arg("head_v_dim"),
                  pybind11::arg("apply_silu"), pybind11::arg("pad_slot_id"),
                  pybind11::arg("is_decode"), pybind11::arg("q_scale"),
                  pybind11::arg("is_kda") = false,
                  pybind11::arg("gate_lower_bound") = 0.0f);
  pybind11::class_<gaudirt::generic::BucketProgram, std::shared_ptr<gaudirt::generic::BucketProgram>>(m, "BucketProgram")
      .def(pybind11::init<std::vector<int64_t>, std::vector<FxNode>, std::vector<int64_t>,
                          int64_t, uint32_t>(),
           pybind11::arg("roles"), pybind11::arg("operations"),
           pybind11::arg("outputs") = std::vector<int64_t>{},
           pybind11::arg("row_chunk_size") = 0, pybind11::arg("bucket_step") = 0)
      .def("run", &gaudirt::generic::BucketProgram::run,
           pybind11::call_guard<pybind11::gil_scoped_release>());
  using gaudirt::generic::SegmentViewKind;
  using gaudirt::generic::SegmentView;
  using gaudirt::generic::SegmentRoute;
  using gaudirt::generic::SegmentedRunner;
  pybind11::enum_<SegmentViewKind>(m, "SegmentViewKind")
      .value("feature", SegmentViewKind::feature).value("reshape", SegmentViewKind::reshape)
      .value("transpose", SegmentViewKind::transpose);
  pybind11::class_<SegmentView>(m, "SegmentView")
      .def(pybind11::init<SegmentViewKind, std::vector<int64_t>>());
  pybind11::class_<SegmentRoute>(m, "SegmentRoute")
      .def(pybind11::init<bool, size_t, std::vector<SegmentView>>());
  pybind11::class_<SegmentedRunner>(m, "SegmentedRunner")
      .def(pybind11::init<size_t>())
      .def("add_program", &SegmentedRunner::add_program,
           pybind11::arg("program"), pybind11::arg("inputs"), pybind11::arg("outputs"),
           pybind11::arg("program_inputs") = -1)
      .def("add_attention", &SegmentedRunner::add_attention,
           pybind11::arg("inputs"), pybind11::arg("head_dim"), pybind11::arg("scale"),
           pybind11::arg("softcap") = 0.0, pybind11::arg("sliding_window") = -1)
      .def("add_collective_start", &SegmentedRunner::add_collective_start)
      .def("add_collective_wait", &SegmentedRunner::add_collective_wait)
      .def("add_gather_rows", &SegmentedRunner::add_gather_rows)
      .def("add_causal_conv1d_update", &SegmentedRunner::add_causal_conv1d_update)
      .def("add_causal_conv1d_fn", &SegmentedRunner::add_causal_conv1d_fn)
      .def("add_gdn_recurrent", &SegmentedRunner::add_gdn_recurrent)
      .def("add_gdn_attn", &SegmentedRunner::add_gdn_attn)
      .def("add_sdpa", &SegmentedRunner::add_sdpa)
      .def("add_sdpa_with_sink", &SegmentedRunner::add_sdpa_with_sink)
      .def("add_block_sparse_sdpa", &SegmentedRunner::add_block_sparse_sdpa)
      .def("add_block_topk", &SegmentedRunner::add_block_topk)
      .def("add_pooled_kv_topk", &SegmentedRunner::add_pooled_kv_topk)
      .def("schedule_summary", &SegmentedRunner::schedule_summary)
      .def("set_outputs", &SegmentedRunner::set_outputs)
      .def("bind_static", &SegmentedRunner::bind_static)
      .def("run", &SegmentedRunner::run, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("run_bound", &SegmentedRunner::run_bound, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("run_traced", &SegmentedRunner::run_traced,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("run_bound_traced", &SegmentedRunner::run_bound_traced,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("run_profiled", &SegmentedRunner::run_profiled,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("run_bound_profiled", &SegmentedRunner::run_bound_profiled,
           pybind11::call_guard<pybind11::gil_scoped_release>());
}
