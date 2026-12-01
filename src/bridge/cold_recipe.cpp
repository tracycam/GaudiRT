// SPDX-License-Identifier: Apache-2.0
#include "cold_recipe.hpp"

#include "bridge_internal.hpp"
#include "context.hpp"
#include "eager_copy.hpp"
#include "graph_builder.hpp"
#include "temporaries.hpp"
#include "gaudirt/common/sha256.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>

#include <array>
#include <utility>

namespace gaudirt::generic {
using namespace runtime;

uint64_t align_up_256(uint64_t bytes) {
  return ((bytes + BlockCachingAllocator::kAlignment - 1) / BlockCachingAllocator::kAlignment) *
         BlockCachingAllocator::kAlignment;
}

at::Tensor ensure_contiguous_aligned(const at::Tensor& tensor, Context& ctx) {
  const auto addr = address_of(tensor, ctx);
  if (tensor.is_contiguous() && addr % BlockCachingAllocator::kAlignment == 0) {
    return tensor;
  }
  auto staged = at::empty(tensor.sizes(), tensor.options());
  copy(staged, tensor, true);
  return staged;
}

at::Tensor ensure_f32_aligned(const at::Tensor& tensor, Context& ctx) {
  if (tensor.scalar_type() == at::kFloat) {
    return ensure_contiguous_aligned(tensor, ctx);
  }
  TORCH_CHECK(tensor.scalar_type() == at::kBFloat16,
              "GaudiRT: expected FP32 or BF16 tensor");
  auto tmp = at::empty(tensor.sizes(), tensor.options().dtype(at::kFloat));
  copy(tmp, tensor, true);
  return tmp;
}

uint64_t stage_to_bucket_device(const at::Tensor& src_contig,
                                uint64_t copy_bytes,
                                uint64_t bucket_bytes,
                                Context& ctx,
                                synStreamHandle stream,
                                std::vector<std::unique_ptr<TemporaryDevice>>& temps,
                                bool zero_tail) {
  const uint64_t aligned_bytes = align_up_256(bucket_bytes);
  auto tmp = std::make_unique<TemporaryDevice>(ctx, aligned_bytes);
  const auto dst_addr = tmp->address;
  ctx.allocator.record_stream(dst_addr, stream);
  if (zero_tail && aligned_bytes > copy_bytes) {
    TORCH_CHECK(synMemsetD32Async(dst_addr, 0U, aligned_bytes / sizeof(uint32_t), stream) == synSuccess,
                "GaudiRT: bucket staging memset failed");
  }
  if (copy_bytes > 0) {
    const auto src_addr = address_of(src_contig, ctx);
    ctx.allocator.record_stream(src_addr, stream);
    PinnedHostPool::copy_d2d(dst_addr, src_addr, copy_bytes, stream, true);
  }
  temps.push_back(std::move(tmp));
  return dst_addr;
}

at::Tensor stage_i32_padded(const at::Tensor& src,
                            uint64_t bucket_elems,
                            int32_t pad_val,
                            Context& ctx,
                            synStreamHandle stream,
                            std::vector<at::Tensor>& held) {
  at::Tensor src_i32;
  if (src.scalar_type() == at::kInt) {
    src_i32 = ensure_contiguous_aligned(src, ctx);
  } else {
    TORCH_CHECK(src.scalar_type() == at::kLong || src.scalar_type() == at::kBool,
                "GaudiRT: index/flag tensor must be int32, int64, or bool");
    src_i32 = at::empty(src.sizes(), src.options().dtype(at::kInt));
    copy(src_i32, src, true);
  }
  const int64_t valid = src_i32.numel();
  if (static_cast<uint64_t>(valid) == bucket_elems) {
    held.push_back(src_i32);
    return src_i32;
  }
  TORCH_CHECK(static_cast<uint64_t>(valid) < bucket_elems,
              "GaudiRT: index/flag length exceeds bucket");
  auto buf = at::empty({static_cast<int64_t>(bucket_elems)}, src.options().dtype(at::kInt));
  const auto dst_addr = address_of(buf, ctx);
  ctx.allocator.record_stream(dst_addr, stream);
  const uint64_t total_dwords = align_up_256(bucket_elems * sizeof(int32_t)) / sizeof(uint32_t);
  TORCH_CHECK(synMemsetD32Async(dst_addr, static_cast<uint32_t>(pad_val), total_dwords, stream) ==
                  synSuccess,
              "GaudiRT: stage_i32_padded memset failed");
  if (valid > 0) {
    const auto src_addr = address_of(src_i32, ctx);
    ctx.allocator.record_stream(src_addr, stream);
    PinnedHostPool::copy_d2d(dst_addr, src_addr, static_cast<uint64_t>(valid) * sizeof(int32_t),
                             stream, true);
  }
  held.push_back(std::move(src_i32));
  held.push_back(buf);
  return buf;
}

std::string sha_recipe_key(const char* prefix, const std::string& sig) {
  const auto h = common::sha256_bytes(reinterpret_cast<const uint8_t*>(sig.data()), sig.size());
  return std::string(prefix) + h;
}

ColdRecipe& get_or_compile_cold_recipe(Context& ctx,
                                       const std::string& key,
                                       size_t num_bindings,
                                       const std::function<void(SynapseGraphBuilder&)>& build_fn) {
  if (auto found = ctx.cold_recipes.find(key); found != ctx.cold_recipes.end()) {
    return *found->second;
  }
  auto recipe = std::make_unique<ColdRecipe>(num_bindings);
  {
    SynapseGraphBuilder builder(key, *recipe);
    build_fn(builder);
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT: duplicate ColdRecipe ", key);
  return *it->second;
}

ColdRecipe& get_or_compile_cold_recipe_sig(
    Context& ctx,
    const char* prefix,
    const std::string& sig,
    size_t num_bindings,
    const std::function<void(SynapseGraphBuilder&)>& build_fn) {
  if (auto found = ctx.sig_recipes.find(sig); found != ctx.sig_recipes.end()) {
    return *found->second;
  }
  const auto key = sha_recipe_key(prefix, sig);
  auto& rec = get_or_compile_cold_recipe(ctx, key, num_bindings, build_fn);
  ctx.sig_recipes.emplace(sig, &rec);
  return rec;
}

void launch_cold_recipe_addrs(Context& ctx,
                              synStreamHandle stream,
                              const ColdRecipe& recipe,
                              const std::vector<uint64_t>& addrs,
                              const char* op_name) {
  const size_t n = addrs.size();
  TORCH_CHECK(n == recipe.tensors.size(),
              "GaudiRT ", op_name, ": recipe binding count mismatch");
  std::array<synLaunchTensorInfo, 32> stack_bindings{};
  std::vector<synLaunchTensorInfo> heap_bindings;
  synLaunchTensorInfo* ptr = nullptr;
  if (n <= stack_bindings.size()) {
    for (size_t i = 0; i < n; ++i) {
      stack_bindings[i] = recipe.tensors[i];
      stack_bindings[i].pTensorAddress = addrs[i];
    }
    ptr = stack_bindings.data();
  } else {
    heap_bindings = recipe.tensors;
    for (size_t i = 0; i < n; ++i) {
      heap_bindings[i].pTensorAddress = addrs[i];
    }
    ptr = heap_bindings.data();
  }
  auto workspace = ctx.acquire_stream_workspace(stream, recipe.workspace);
  const synStatus st =
      synLaunch(stream, ptr, n, workspace.address, recipe.recipe, 0);
  TORCH_CHECK(st == synSuccess,
              "GaudiRT ", op_name, ": ColdRecipe launch failed status=", static_cast<int>(st));
}

}  // namespace gaudirt::generic
