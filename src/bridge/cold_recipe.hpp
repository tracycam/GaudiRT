// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <synapse_api.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace at { class Tensor; }

namespace gaudirt::generic {

struct Context;
class SynapseGraphBuilder;
struct TemporaryDevice;

struct ColdRecipe {
  explicit ColdRecipe(size_t count = 2) : names(count), tensors(count) {}
  synRecipeHandle recipe = nullptr;
  uint64_t workspace = 0;
  std::vector<std::string> names;
  std::vector<synLaunchTensorInfo> tensors;
  std::vector<size_t> launch_slots;
  ~ColdRecipe() {
    if (recipe) synRecipeDestroy(recipe);
  }
};

uint64_t align_up_256(uint64_t bytes);

at::Tensor ensure_contiguous_aligned(const at::Tensor& tensor, Context& ctx);

at::Tensor ensure_f32_aligned(const at::Tensor& tensor, Context& ctx);

uint64_t stage_to_bucket_device(const at::Tensor& src_contig,
                                uint64_t copy_bytes,
                                uint64_t bucket_bytes,
                                Context& ctx,
                                synStreamHandle stream,
                                std::vector<std::unique_ptr<TemporaryDevice>>& temps,
                                bool zero_tail = true);

at::Tensor stage_i32_padded(const at::Tensor& src,
                            uint64_t bucket_elems,
                            int32_t pad_val,
                            Context& ctx,
                            synStreamHandle stream,
                            std::vector<at::Tensor>& held);

std::string sha_recipe_key(const char* prefix, const std::string& sig);

ColdRecipe& get_or_compile_cold_recipe(Context& ctx,
                                       const std::string& key,
                                       size_t num_bindings,
                                       const std::function<void(SynapseGraphBuilder&)>& build_fn);

ColdRecipe& get_or_compile_cold_recipe_sig(
    Context& ctx,
    const char* prefix,
    const std::string& sig,
    size_t num_bindings,
    const std::function<void(SynapseGraphBuilder&)>& build_fn);

void launch_cold_recipe_addrs(Context& ctx,
                              synStreamHandle stream,
                              const ColdRecipe& recipe,
                              const std::vector<uint64_t>& addrs,
                              const char* op_name = "ColdRecipe");

}  // namespace gaudirt::generic
