// Verify all router outputs are written and adjacent guard bytes are preserved.
#include "gaudirt/runtime/device_runtime.hpp"
#include "test_device_slab.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gaudirt::runtime;

namespace {
void check(synStatus status, const char* stage) {
  if (status != synSuccess)
    throw std::runtime_error(std::string(stage) + " status " + std::to_string(static_cast<int>(status)));
}

struct Graph {
  explicit Graph(std::string name) : prefix(std::move(name)) {
    names.reserve(64);
    tensors.reserve(64);
    tensor_sections.reserve(64);
    bindings.reserve(24);
    check(synGraphCreate(&graph, synDeviceGaudi2), "graph creation");
  }
  ~Graph() {
    if (recipe) synRecipeDestroy(recipe);
    if (graph) synGraphDestroy(graph);
    for (auto tensor : tensors) synTensorDestroy(tensor);
    for (auto section : sections) synSectionDestroy(section);
  }
  size_t tensor(std::vector<uint64_t> dims, synDataType type, uint64_t address = 0,
                int shared_section_tensor = -1, uint64_t offset = 0) {
    const auto id = tensors.size();
    names.push_back(prefix + "_t" + std::to_string(id));
    synSectionHandle section = nullptr;
    if (address) {
      if (shared_section_tensor >= 0) {
        section = tensor_sections.at(shared_section_tensor);
        if (!section) throw std::runtime_error("cannot share a nonpersistent section");
      } else {
        check(synSectionCreate(&section, 0, graph), "section creation");
        sections.push_back(section);
        check(synSectionSetPersistent(section, true), "section persistence");
      }
    }
    synTensorDescriptor desc{};
    desc.m_name = names.back().c_str();
    desc.m_dataType = type;
    desc.m_tensorType = DATA_TENSOR;
    desc.m_dims = dims.size();
    for (size_t i = 0; i < dims.size(); ++i) desc.m_sizes[i] = desc.m_minSizes[i] = dims[i];
    synTensor handle = nullptr;
    check(synTensorCreate(&handle, &desc, section, offset), "tensor creation");
    tensors.push_back(handle);
    tensor_sections.push_back(section);
    if (address) {
      synLaunchTensorInfo binding{};
      binding.tensorName = names.back().c_str();
      binding.tensorType = DATA_TENSOR;
      binding.pTensorAddress = address;
      for (size_t i = 0; i < dims.size(); ++i) binding.tensorSize[i] = dims[i];
      bindings.push_back(binding);
    }
    return id;
  }
  void node(const char* guid, std::initializer_list<size_t> inputs, std::initializer_list<size_t> outputs,
            const void* params = nullptr, size_t size = 0) {
    std::vector<synTensor> in, out;
    for (auto id : inputs) in.push_back(tensors.at(id));
    for (auto id : outputs) out.push_back(tensors.at(id));
    const auto name = prefix + "_n" + std::to_string(node_count++);
    check(synNodeCreate(graph, in.data(), out.data(), in.size(), out.size(), const_cast<void*>(params), size,
                        guid, name.c_str(), nullptr, nullptr), "node creation");
  }
  void compile(RecipeCache& cache) {
    recipe = compile_cached(graph, prefix, prefix, &cache);
    check(synWorkspaceGetSize(&workspace, recipe), "workspace query");
    initialize_launch_tensor_ids(recipe, bindings.data(), bindings.size());
  }
  std::string prefix;
  synGraphHandle graph = nullptr;
  synRecipeHandle recipe = nullptr;
  uint64_t workspace = 0;
  size_t node_count = 0;
  std::vector<std::string> names;
  std::vector<synTensor> tensors;
  std::vector<synSectionHandle> tensor_sections, sections;
  std::vector<synLaunchTensorInfo> bindings;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected recipe cache directory");
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 32ULL * 1024 * 1024);
    RecipeCache cache(argv[1]);
    constexpr int experts = 384, k = 6, guard = 64;
    for (int rows : {1, 33, 256, 2048}) {
      std::vector<float> logits(rows * experts), bias(experts, 0.0f);
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < experts; ++c) logits[r * experts + c] = float(c - 192) / 64;
      std::vector<float> out(rows * k + guard, std::numeric_limits<float>::quiet_NaN());
      std::vector<int32_t> ids(rows * k + guard, -1234567);
      auto xaddr = arena.allocate(logits.size() * 4), baddr = arena.allocate(bias.size() * 4);
      auto waddr = arena.allocate(out.size() * 4), iaddr = arena.allocate(ids.size() * 4);
      auto h2d = [&](const void* src, uint64_t dst, size_t bytes) {
        arena.copy_h2d_sync(runtime.h2d_stream(), src, dst, bytes);
      };
      h2d(logits.data(), xaddr, logits.size() * 4); h2d(bias.data(), baddr, bias.size() * 4);
      h2d(out.data(), waddr, out.size() * 4); h2d(ids.data(), iaddr, ids.size() * 4);
      Graph graph("router_sentinel_r" + std::to_string(rows));
      auto x = graph.tensor({experts, uint64_t(rows)}, syn_type_float, xaddr);
      auto b = graph.tensor({experts}, syn_type_float, baddr);
      auto w = graph.tensor({k, uint64_t(rows)}, syn_type_float, waddr);
      auto id = graph.tensor({k, uint64_t(rows)}, syn_type_int32, iaddr);
      struct { int32_t top_k, scoring_mode, renormalize, has_bias; float scale; } params{k, 2, 1, 1, 1.5f};
      graph.node("gk_moe_router_topk_f32_v2", {x, b}, {w, id}, &params, sizeof(params));
      graph.compile(cache);
      check(synLaunch(runtime.compute_stream(), graph.bindings.data(), graph.bindings.size(),
                      arena.ensure_workspace(graph.workspace), graph.recipe, 0), "launch");
      runtime.synchronize_compute();
      arena.copy_d2h_sync(runtime.d2h_stream(), waddr, out.data(), out.size() * 4);
      arena.copy_d2h_sync(runtime.d2h_stream(), iaddr, ids.data(), ids.size() * 4);
      for (int i = 0; i < rows * k; ++i)
        if (!std::isfinite(out[i]) || ids[i] != experts - 1 - i % k)
          throw std::runtime_error("unwritten or incorrect router output");
      for (int i = rows * k; i < rows * k + guard; ++i)
        if (!std::isnan(out[i]) || ids[i] != -1234567)
          throw std::runtime_error("router guard overwritten");
      std::cout << "rows " << rows << " outputs " << rows * k << " guards " << guard << " passed\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
