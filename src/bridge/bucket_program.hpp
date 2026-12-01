// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fx_node.hpp"
#include "tensor_spec.hpp"

#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/intrusive_ptr.h>
#include <synapse_api.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gaudirt::generic {

inline constexpr int64_t kMaxBucketRows = 8192;
inline constexpr int64_t kHostScalarMetaRole = 9;

inline uint32_t bucket_rows_for(uint32_t m, uint32_t bucket_step = 0) {
  if (m == 0) return 1;
  if (bucket_step == 1) return m;
  if (bucket_step == 0 || m <= 512) {
    return std::bit_ceil(m);
  }
  const uint32_t aligned = ((m + bucket_step - 1) / bucket_step) * bucket_step;
  return aligned <= static_cast<uint32_t>(kMaxBucketRows) ? aligned
                                                          : static_cast<uint32_t>(kMaxBucketRows);
}

struct Context;
struct ColdRecipe;

// A node's output ID is input_count + its index in the program.
class BucketProgram {
 public:
  struct ReusableOutputs {
    struct Block {
      uint32_t bucket;
      bool dynamic;
      at::Tensor tensor;
    };
    uint32_t bucket = 0;
    std::vector<Block> available;
    std::vector<Block> active;

    void prepare(uint32_t new_bucket);
    void reclaim();
    at::Tensor acquire(const at::Tensor& reference, at::ScalarType dtype,
                       at::IntArrayRef sizes, bool dynamic, int64_t width);
  };
  BucketProgram(std::vector<int64_t> roles, std::vector<FxNode> operations,
                std::vector<int64_t> outputs = {}, int64_t row_chunk_size = 0,
                uint32_t bucket_step = 0);
  ~BucketProgram();
  std::vector<at::Tensor> run(const std::vector<at::Tensor>& inputs);
  std::vector<at::Tensor> run_internal(c10::ArrayRef<at::Tensor> inputs, const std::vector<bool>& trusted,
                                       ReusableOutputs* reusable = nullptr,
                                       const std::vector<bool>* reusable_mask = nullptr);

 private:
  struct CachedContext {
    explicit CachedContext(uint64_t id) : generation(id) {}
    uint64_t generation;
    CachedContext* next = nullptr;
    std::array<std::atomic<ColdRecipe*>, 14> recipes{};
    std::unordered_map<uint32_t, ColdRecipe*> extra_recipes;
    std::mutex meta_mutex;
    std::unordered_map<std::string, ColdRecipe*> meta_recipes;
  };

  struct StaticInput {
    size_t index;
    c10::weak_intrusive_ptr<at::TensorImpl, at::UndefinedTensorImpl> tensor;
    uint64_t address, bytes;
    uint32_t version;
    bool versioned;
    std::vector<int64_t> strides;
  };
  struct StaticBindings {
    uint64_t generation;
    synStreamHandle stream;
    std::vector<StaticInput> inputs;
    StaticBindings* next = nullptr;
  };

  void initialize_geometry(c10::ArrayRef<at::Tensor> inputs);
  ColdRecipe& recipe(Context& ctx, uint32_t bucket, const std::vector<int32_t>& meta_vals = {});
  ColdRecipe& cached_recipe(Context& ctx, uint32_t bucket, const std::vector<int32_t>& meta_vals = {});
  const StaticBindings* find_static_bindings(c10::ArrayRef<at::Tensor> inputs,
                                              const Context& ctx, synStreamHandle stream) const;
  const StaticBindings* bind_static_inputs(c10::ArrayRef<at::Tensor> inputs,
                                           Context& ctx, synStreamHandle stream);

  std::vector<int64_t> roles_;
  std::vector<FxNode> operations_;
  std::vector<int64_t> outputs_;
  int64_t row_chunk_size_ = 0;
  uint32_t bucket_step_ = 0;
  bool has_dynamic_ = false;
  bool is_row_independent_ = false;
  bool has_embedding_ = false;
  bool has_mxfp4_moe_ = false;
  std::vector<size_t> rmw_aliased_inputs_;
  std::vector<bool> rmw_input_mask_;
  std::vector<size_t> host_meta_indices_;
  std::vector<uint64_t> rotary_cache_capacities_;
  std::vector<int64_t> rotary_cache_contexts_;
  std::vector<TensorSpec> specs_;
  std::string digest_;
  std::once_flag geometry_once_;
  std::atomic<CachedContext*> cached_contexts_{nullptr};
  std::vector<size_t> static_input_indices_;
  std::atomic<StaticBindings*> static_bindings_{nullptr};
  std::atomic<unsigned> static_binding_count_{0};
};

}  // namespace gaudirt::generic
