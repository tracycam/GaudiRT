// SPDX-License-Identifier: Apache-2.0
// Device-free unit test of SynapseGraphBuilder::content_key(): the recipe cache
// must be keyed by what the graph says, not by what its caller named it.
//
// The mock Synapse below implements only what the builder touches, so this test
// runs on any machine (no card, no drivers). The five pairs the cache must tell
// apart are (a) one node parameter value, (b) one tensor dimension, (c) one
// persistent slot's shared-slot alias, (d) the on-chip arena offset of one
// tensor, (e) the prefix. `--print-key` prints the key of a canonical graph so
// two independent runs can be compared.
#include "graph_builder.hpp"
#include "perf_lib_layer_params.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gaudirt::generic;

namespace {

struct MockTensor {
  std::string name;
  synDataType type = syn_type_bf16;
  uint32_t rank = 0;
  uint64_t sizes[5] = {0, 0, 0, 0, 0};
  uint64_t min_sizes[5] = {0, 0, 0, 0, 0};
  synTensorType tensor_type = DATA_TENSOR;
  uint64_t section_id = 0;
  uint64_t section_offset = 0;
};

struct MockGraph {
  uint64_t next_section = 1;
  std::map<uint64_t, bool> section_rmw;
  std::map<uint64_t, bool> section_persistent;
  std::vector<MockTensor> tensors;
  std::vector<std::string> node_guids;
  uint64_t node_count = 0;
};

MockGraph& mock_of(synGraphHandle handle) { return *reinterpret_cast<MockGraph*>(handle); }
MockTensor& tensor_of(synTensor handle) { return *reinterpret_cast<MockTensor*>(handle); }

}  // namespace

extern "C" {
synStatus synGraphCreate(synGraphHandle* graph, synDeviceType) {
  *graph = reinterpret_cast<synGraphHandle>(new MockGraph);
  return synSuccess;
}
synStatus synGraphDestroy(synGraphHandle graph) {
  if (graph) delete reinterpret_cast<MockGraph*>(graph);
  return synSuccess;
}
synStatus synSectionCreate(synSectionHandle* section, uint64_t, synGraphHandle graph) {
  auto& mock = mock_of(graph);
  *section = reinterpret_cast<synSectionHandle>(mock.next_section++);
  return synSuccess;
}
synStatus synSectionDestroy(synSectionHandle) { return synSuccess; }
synStatus synSectionSetPersistent(synSectionHandle, bool) { return synSuccess; }
synStatus synSectionSetRMW(synSectionHandle, bool) { return synSuccess; }
synStatus synTensorCreate(synTensor* tensor, const synTensorDescriptor* descriptor,
                          const synSectionHandle section, uint64_t offset) {
  auto* created = new MockTensor;
  created->name = descriptor->m_name;
  created->type = descriptor->m_dataType;
  created->rank = descriptor->m_dims;
  for (uint32_t dim = 0; dim < descriptor->m_dims; ++dim) {
    created->sizes[dim] = descriptor->m_sizes[dim];
    created->min_sizes[dim] = descriptor->m_minSizes[dim];
  }
  created->tensor_type = descriptor->m_tensorType;
  created->section_id = reinterpret_cast<uint64_t>(section);
  created->section_offset = offset;
  *tensor = reinterpret_cast<synTensor>(created);
  return synSuccess;
}
synStatus synTensorDestroy(synTensor tensor) {
  if (tensor) delete reinterpret_cast<MockTensor*>(tensor);
  return synSuccess;
}
synStatus synTensorSetPermutation(synTensor, const synTensorPermutation*) { return synSuccess; }
synStatus synTensorSetQuantizationData(synTensor, synQuantMetadataType, void*, uint64_t) {
  return synSuccess;
}
synStatus synNodeCreate(synGraphHandle graph, const synTensor*, const synTensor*,
                        uint32_t number_inputs, uint32_t number_outputs, const void*,
                        unsigned, const char* guid, const char*, const char**, const char**) {
  auto& mock = mock_of(graph);
  mock.node_guids.emplace_back(guid);
  mock.node_count += number_inputs + number_outputs;
  return synSuccess;
}
synStatus synGraphCompile(synRecipeHandle* recipe, const synGraphHandle, const char*, const char*) {
  *recipe = reinterpret_cast<synRecipeHandle>(0x1);
  return synSuccess;
}
synStatus synRecipeSerialize(const synRecipeHandle, const char*) { return synSuccess; }
synStatus synRecipeDeSerialize(synRecipeHandle* recipe, const char*) {
  *recipe = nullptr;
  return synFail;
}
synStatus synTensorRetrieveLaunchAmount(const synRecipeHandle, uint32_t* count) {
  *count = 0;
  return synSuccess;
}
synStatus synTensorRetrieveLaunchIds(const synRecipeHandle, uint64_t*, uint32_t) { return synSuccess; }
synStatus synTensorRetrieveLaunchInfoByIdExt(synRecipeHandle, uint32_t,
                                             synRetrievedLaunchTensorInfoExt*) {
  return synSuccess;
}
synStatus synWorkspaceGetSize(uint64_t* size, const synRecipeHandle) {
  *size = 0;
  return synSuccess;
}
synStatus synRecipeDestroy(synRecipeHandle) { return synSuccess; }
synStatus synDeviceGetAttribute(uint64_t* value, const synDeviceAttribute*, unsigned, synDeviceId) {
  *value = 16ull << 20;  // 16 MiB arena, the card's figure
  return synSuccess;
}
}

namespace {

struct Builder {
  explicit Builder(const std::string& prefix, size_t slots = 2)
      : recipe(slots), name(prefix), builder(prefix, recipe) {}
  gaudirt::generic::ColdRecipe recipe;
  std::string name;
  SynapseGraphBuilder builder;
};

// Canonical graph used by every comparison below: two slots, an arena tensor, a
// permuted tensor, four nodes with four different parameter kinds.
struct Geometry {
  std::vector<uint64_t> width{5120, 8};
  float epsilon = 1e-20f;
  int arena_use = 1;      // 0 = no arena tensor
  int arena_prefix = 0;   // bytes of a dummy arena tensor allocated first
  int shared_alias = 0;   // 1 = second persistent tensor aliases slot 0
  bool permute = true;
};

std::string build(const std::string& prefix, const Geometry& geometry) {
  Builder bundle(prefix);
  auto& builder = bundle.builder;
  const auto input = builder.tensor(syn_type_bf16, geometry.width, 0);
  const auto weight = builder.tensor(syn_type_bf16, {5120, 129280}, 1);
  if (geometry.shared_alias) {
    builder.tensor(syn_type_float, {8}, 1, 0);
  }
  if (geometry.permute) {
    synTensorPermutation permutation{};
    permutation.dims = 2;
    permutation.permutation[0] = TPD_Width;
    permutation.permutation[1] = TPD_Channel;
    builder.permutation(input, permutation);
  }
  synTensor intermediate = nullptr;
  if (geometry.arena_prefix) {
    synTensor wasted = nullptr;
    if (!builder.tensor_on_chip(syn_type_float, {static_cast<uint64_t>(geometry.arena_prefix / 4)},
                                wasted))
      throw std::runtime_error("arena refused the prefix tensor");
  }
  if (geometry.arena_use) {
    if (!builder.tensor_on_chip(syn_type_bf16, {128, 8}, intermediate))
      throw std::runtime_error("arena refused the tensor");
  } else {
    intermediate = builder.tensor(syn_type_bf16, {128, 8}, -1);
  }
  struct { float epsilon, weight_offset; } norm{geometry.epsilon, 0.f};
  builder.node({"gk_rms_norm_bf16_v1", {input, weight}, {intermediate}, pack_node_params(norm)});
  ns_GatherKernel::ParamsV2 gather{};
  gather.axis = 1;
  builder.node({"gather_fwd_bf16", {intermediate, input}, {weight}, gather});
  builder.node({"gemm", {input, weight}, {intermediate}, synGEMMParams{false, true}});
  return builder.content_key();
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

bool valid_key(const std::string& key) {
  return 16 == key.size() - key.rfind('-') - 1 &&
         std::all_of(key.begin(), key.end(), [](unsigned char c) {
           return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.';
         });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Geometry base;
    if (argc == 2 && std::string(argv[1]) == "--print-key") {
      std::cout << build("content_key_probe", base) << '\n';
      return 0;
    }
    // (0) baseline and reproducibility inside one process.
    const std::string reference = build("content_key_probe", base);
    require(valid_key(reference), "key is not prefix-hash with a 16-digit hash: " + reference);
    require(build("content_key_probe", base) == reference, "the same graph hashed differently twice");
    std::cout << "baseline " << reference << '\n';

    // (a) one node parameter value.
    Geometry parameter = base;
    parameter.epsilon = 1e-6f;
    require(build("content_key_probe", parameter) != reference, "epsilon does not change the key");

    // (b) one tensor dimension.
    Geometry dimension = base;
    dimension.width = {5120, 9};
    require(build("content_key_probe", dimension) != reference, "a dimension does not change the key");

    // (c) one persistent slot's shared-slot alias.
    Geometry alias = base;
    alias.shared_alias = 1;
    require(build("content_key_probe", alias) != reference, "a slot alias does not change the key");

    // (d) the on-chip arena offset of one tensor: a 256-byte tensor allocated
    // first pushes the tensor of interest from offset 0 to offset 256.
    Geometry offset = base;
    offset.arena_prefix = 256;
    require(build("content_key_probe", offset) != reference, "the arena offset does not change the key");
    Geometry internal = base;
    internal.arena_use = 0;
    require(build("content_key_probe", internal) != reference, "arena vs internal does not change the key");

    // (e) the prefix.
    require(build("content_key_probe_2", base) != reference, "the prefix does not change the key");

    // Cost: a 64-node graph, the size of the assembled block.
    std::vector<double> key_ms, build_ms;
    for (int round = 0; round < 20; ++round) {
      const auto started = std::chrono::steady_clock::now();
      Builder big("content_key_block");
      auto& builder = big.builder;
      const auto input = builder.tensor(syn_type_bf16, {5120, 64}, 0);
      const auto weight = builder.tensor(syn_type_bf16, {5120, 5120}, 1);
      synTensor previous = input;
      for (int node = 0; node < 64; ++node) {
        auto next = builder.tensor(syn_type_bf16, {5120, 64}, -1);
        struct { int32_t mode, tag; } params{node, node * 3};
        builder.node({"gk_ewise_unary_bf16_v1", {previous, weight}, {next}, pack_node_params(params)});
        previous = next;
      }
      const auto built = std::chrono::steady_clock::now();
      const std::string key = builder.content_key();
      const auto hashed = std::chrono::steady_clock::now();
      require(valid_key(key), "64-node graph key is invalid");
      key_ms.push_back(std::chrono::duration<double, std::milli>(hashed - built).count());
      build_ms.push_back(std::chrono::duration<double, std::milli>(built - started).count());
    }
    std::sort(key_ms.begin(), key_ms.end());
    std::sort(build_ms.begin(), build_ms.end());
    std::cout << "64-node graph: emission median " << build_ms[build_ms.size() / 2]
              << " ms, content_key median " << key_ms[key_ms.size() / 2] * 1000 << " us\n";
    {
      Builder probe("content_key_block");
      const auto input = probe.builder.tensor(syn_type_bf16, {5120, 64}, 0);
      synTensor previous = input;
      for (int node = 0; node < 64; ++node) {
        auto next = probe.builder.tensor(syn_type_bf16, {5120, 64}, -1);
        struct { int32_t mode, tag; } params{node, node * 3};
        probe.builder.node({"gk_ewise_unary_bf16_v1", {previous, input}, {next},
                            pack_node_params(params)});
        previous = next;
      }
      std::cout << "description bytes for a 65-tensor, 64-node graph: "
                << probe.builder.content_size() << '\n';
    }
    std::cout << "content_key unit test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
