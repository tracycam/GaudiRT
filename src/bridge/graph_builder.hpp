// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cold_recipe.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>
#include <variant>
#include <vector>

namespace gaudirt::generic {

struct RotaryParameters {
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t is_neox;
};

struct ArgmaxParameters {
  int32_t width;
  int32_t blocks_per_part;
};

struct Fp8QuantActParameters {
  int32_t col_offset;
  int32_t tile_tag;
};

using NodeParameters = std::variant<std::monostate, synTransposeParams, synGEMMParams,
                                    ns_GatherKernel::ParamsV2, ns_CastKernel::ParamsV3,
                                    synAxisParams, RotaryParameters, ArgmaxParameters,
                                    Fp8QuantActParameters, float, int32_t,
                                    ns_ConstantKernel::ParamsV3, ns_BroadcastNonFcd::Params,
                                    ns_RangeKernel::Params, ns_Reduction::Params,
                                    std::vector<uint8_t>>;

template <typename T>
inline std::vector<uint8_t> pack_node_params(const T& value) {
  static_assert(std::is_trivially_copyable_v<T>, "POD node parameters must be trivially copyable");
  std::vector<uint8_t> bytes(sizeof(T));
  std::memcpy(bytes.data(), &value, sizeof(T));
  return bytes;
}

struct NodeSpec {
  std::string guid;
  std::vector<synTensor> inputs;
  std::vector<synTensor> outputs;
  NodeParameters parameters;
};

class SynapseGraphBuilder {
 public:
  explicit SynapseGraphBuilder(std::string prefix, ColdRecipe& recipe, synDeviceId device = 0);
  ~SynapseGraphBuilder();
  SynapseGraphBuilder(const SynapseGraphBuilder&) = delete;
  SynapseGraphBuilder& operator=(const SynapseGraphBuilder&) = delete;

  synTensor tensor(synDataType type, const std::vector<uint64_t>& dims, int slot,
                   int shared_slot = -1, uint64_t offset = 0, bool dynamic = false,
                   const std::vector<uint64_t>& min_dims = {}, bool rmw = false);
  // Single shared on-chip arena: one non-persistent RMW section per graph from
  // which internal tensors are carved at aligned, non-overlapping offsets. The
  // graph compiler keeps a bundle resident only when every tensor a node touches
  // sits in one section, so a chain of intermediates must share this arena
  // instead of one section per tensor. Capacity is the device's
  // DEVICE_ATTRIBUTE_MAX_RMW_SIZE; offsets are 256-byte aligned.
  //
  // tensor_on_chip returns false (allocating nothing) when the arena has no room
  // left, so the caller can fall back to an ordinary internal tensor. It throws
  // when the arena cannot describe the request at all (bad rank, zero extent,
  // or a graph that already used the per-tensor `rmw` flag: a node may touch
  // only one RMW section, so the two mechanisms must not mix).
  //
  // Compiler rules for an arena tensor (both established on Gaudi2 with the
  // minimal graphs in tests/on_chip_arena_device_test.cpp):
  //   1. It must not touch a logical node (`reshape`, `transpose`, `split`,
  //      `concat`), as input or as output. The compiler either relocates the
  //      tensor back to DRAM silently ("Node ... reads input tensor ... from
  //      HBM", and the post graph shows `allocation: DRAM` with no RMW section,
  //      so the arena buys nothing) or aborts with "logical node ... changes
  //      location of tensor" / "getDramOffset: DRAM offset is not set!" on an
  //      unrelated tensor of the graph. Which one happens depends on the rest
  //      of the graph, so node() refuses the combination outright.
  //   2. Everything else observed is accepted and stays in SRAM: TPC -> TPC,
  //      TPC -> MME operand, MME -> TPC, an int32 index tensor written by a TPC
  //      kernel and read by a gather, and a kernel with in-place state outputs.
  //   3. Being accepted is not proof of residency: the compiler may still
  //      relocate an arena tensor to DRAM when it bundles. Residency must be
  //      read from the compiler's post graph (`DUMP_POST_GRAPHS` with
  //      `LOG_LEVEL_SRAM_SLICE=0`, the tensor's `allocation` field).
  bool tensor_on_chip(synDataType type, const std::vector<uint64_t>& dims, synTensor& out);
  uint64_t on_chip_capacity();
  uint64_t on_chip_used() const noexcept { return on_chip_used_; }
  void permutation(synTensor tensor, const synTensorPermutation& permutation);
  void node(const NodeSpec& node);
  // Content identity of the graph as emitted, independent of every caller:
  // a SHA-256 over the prefix, each tensor record in creation order (ordinal,
  // element type, dims, minimum dims, dynamic flag, persistent slot or shared
  // slot, section offset, RMW flag, on-chip arena offset), each node in emission
  // order (GUID, input and output ordinals, parameter bytes) and each
  // permutation. Device addresses, tensor contents and handles are not part of
  // it. Two builders that emit the same graph agree; anything that changes what
  // the recipe computes or how it binds changes the key.
  //
  // Parameter bytes are hashed as emitted. All NodeParameters alternatives have
  // no padding (unit test asserts their size equals the sum of their members),
  // and every caller builds them with `T params{}` or `T params{a, b}`, so the
  // bytes are deterministic across processes. A future parameter type with
  // padding must be zero-initialized before use, or the hash would depend on
  // stack garbage.
  std::string content_key() const;
  // True when the tensor was created with a caller slot, i.e. it is bound to a
  // DRAM address at launch. Kernel work items that address a tensor with scalar
  // global loads (int32 plans, gathers) must only ever see such tensors: the
  // compiler is free to place an unbound internal tensor in a section those
  // loads do not reach.
  bool is_persistent(synTensor tensor) const { return persistent_.count(tensor) != 0; }
  // Bytes of the canonical description the key is computed over.
  size_t content_size() const noexcept { return content_.size(); }
  // Compile through the cache keyed by content_key(): no caller can reuse a
  // recipe for a different graph.
  void compile(runtime::RecipeCache& cache);
  // Explicit key: the older callers pass their own signature-derived key.
  void compile(runtime::RecipeCache& cache, const std::string& key);

 private:
  synTensor create_tensor(synDataType type, const std::vector<uint64_t>& dims,
                          synSectionHandle section, uint64_t offset, const std::string& name,
                          bool dynamic, const std::vector<uint64_t>& min_dims);
  bool in_on_chip_arena(synTensor tensor) const;
  uint64_t ordinal_of(synTensor tensor) const;
  void record_tensor(synDataType type, const std::vector<uint64_t>& dims,
                     const std::vector<uint64_t>& min_dims, bool dynamic, int slot, int shared_slot,
                     uint64_t offset, bool rmw, bool on_chip, uint64_t arena_offset);

  std::string prefix_;
  ColdRecipe& recipe_;
  synDeviceId device_;
  synGraphHandle graph_ = nullptr;
  std::vector<synSectionHandle> sections_;
  std::vector<synSectionHandle> slot_sections_;
  std::vector<synTensor> tensors_;
  std::deque<std::string> tensor_names_;
  size_t next_node_ = 0;
  synSectionHandle on_chip_section_ = nullptr;
  uint64_t on_chip_capacity_ = 0;
  uint64_t on_chip_used_ = 0;
  bool legacy_rmw_ = false;
  std::vector<synTensor> on_chip_tensors_;
  std::string content_;
  std::unordered_map<synTensor, uint64_t> ordinals_;
  std::unordered_set<synTensor> persistent_;
};

}  // namespace gaudirt::generic
