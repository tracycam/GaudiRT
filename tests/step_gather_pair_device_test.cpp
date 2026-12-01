// SPDX-License-Identifier: Apache-2.0
// The step's compaction needs two row gathers in one graph: the packet rows
// (uint8) and the expert partial rows (FP32). This test isolates that pair from
// the step: the same table geometry, a synthetic map, one graph per gather and
// one graph with both, so a compile failure is attributed to the coexistence
// rather than to the graph around it.
//
// usage: step_gather_pair_device_test [packet_width] [partial_width] [rows] [selected]
//        step_gather_pair_device_test shared   (one tensor, two writers)
#include "part_harness.hpp"
#include "../src/bridge/parts/experts.hpp"
#include <iostream>
#include <memory>

using namespace gaudirt::runtime;
using namespace gaudirt::generic;
using part_test::Graph;
using Arena = gaudirt::testing::TestDeviceSlab;

namespace {
struct Tensor {
  uint64_t width, rows, selected;
  bool fp32;
  std::vector<uint8_t> table, result;
  std::vector<int32_t> ids;
  uint64_t table_address, ids_address, output_address;
  int handle_table, handle_ids, handle_output;

  Tensor(uint64_t w, uint64_t r, uint64_t s, bool f, Arena& arena, DeviceRuntime& rt)
      : width(w), rows(r), selected(s), fp32(f), table(w * r * (f ? 4 : 1)),
        result(w * s * (f ? 4 : 1), 0xa5), ids(s) {
    for (uint64_t row = 0; row < rows; ++row)
      for (uint64_t column = 0; column < width * (fp32 ? 4 : 1); ++column)
        table[row * width * (fp32 ? 4 : 1) + column] =
            static_cast<uint8_t>((row * 131u + column * 17u + (fp32 ? 3u : 0u)) & 0xffu);
    for (uint64_t slot = 0; slot < selected; ++slot) ids[slot] = static_cast<int32_t>(slot % rows);
    table_address = part_test::stage(arena, rt, table.data(), table.size());
    ids_address = part_test::stage(arena, rt, ids.data(), ids.size() * sizeof(int32_t));
    output_address = part_test::stage(arena, rt, result.data(), result.size());
  }
  void emit(Graph& graph) {
    handle_table = graph.tensor({width, rows}, fp32 ? syn_type_float : syn_type_uint8, table_address);
    handle_ids = graph.tensor({selected}, syn_type_int32, ids_address);
    handle_output =
        graph.tensor({width, selected}, fp32 ? syn_type_float : syn_type_uint8, output_address);
    emit_gather_rows(graph.builder, {rows, width, selected, fp32}, graph.get(handle_table),
                     graph.get(handle_ids), graph.get(handle_output));
  }
};

// Returns 0 on success (compile and, when it compiles, an exact identity copy).
int run(const std::string& label, bool with_u8, bool with_f32, uint64_t packet_width,
        uint64_t partial_width, uint64_t rows, uint64_t selected, Arena& arena,
        DeviceRuntime& rt, RecipeCache& cache) {
  std::unique_ptr<Tensor> packet, partial;
  auto graph = std::make_unique<Graph>(label);
  if (with_u8) {
    packet = std::make_unique<Tensor>(packet_width, rows, selected, false, arena, rt);
    packet->emit(*graph);
  }
  if (with_f32) {
    partial = std::make_unique<Tensor>(partial_width, rows, selected, true, arena, rt);
    partial->emit(*graph);
  }
  try {
    graph->compile(cache);
  } catch (const std::exception& e) {
    std::cout << "COMPILE " << label << " FAILED " << e.what() << std::endl;
    return 1;
  }
  std::cout << "COMPILE " << label << " ok" << std::endl;
  const uint64_t workspace = arena.ensure_workspace(graph->recipe.workspace);
  graph->launch(rt, workspace);
  auto verify = [&](Tensor& tensor) {
    std::fill(tensor.result.begin(), tensor.result.end(), 0xa5);
    arena.copy_d2h_sync(rt.d2h_stream(), tensor.output_address, tensor.result.data(),
                        tensor.result.size());
    for (uint64_t slot = 0; slot < tensor.selected; ++slot)
      for (uint64_t column = 0; column < tensor.width * (tensor.fp32 ? 4 : 1); ++column) {
        const uint64_t stride = tensor.width * (tensor.fp32 ? 4 : 1);
        const uint8_t want = tensor.table[size_t(tensor.ids[slot]) * stride + column];
        const uint8_t got = tensor.result[size_t(slot) * stride + column];
        if (got != want)
          throw std::runtime_error(label + " mismatch slot=" + std::to_string(slot) +
                                   " column=" + std::to_string(column));
      }
  };
  if (packet) verify(*packet);
  if (partial) verify(*partial);
  std::cout << "VALUE " << label << " exact" << std::endl;
  return 0;
}
} // namespace

// A graph in which one tensor is written by two nodes. The compiler names the
// defect itself ("producer is already registered", graph.cpp addRelationship) but
// the step sees only `node ... creation failed status=26`, which is how a wrong
// binding in a large graph turns into an unexplained build failure.
int two_writers(Arena& arena, DeviceRuntime& rt, RecipeCache& cache) {
  constexpr uint64_t kWidth = 5120, kRows = 4, kSelected = 2;
  std::vector<uint8_t> table(kWidth * kRows, 7), ids1(kSelected, 0), ids2(kSelected, 1);
  auto table_address = part_test::stage(arena, rt, table.data(), table.size());
  auto ids1_address = part_test::stage(arena, rt, ids1.data(), ids1.size() * 4);
  auto ids2_address = part_test::stage(arena, rt, ids2.data(), ids2.size() * 4);
  auto output_address = arena.allocate(kWidth * kSelected);
  Graph graph("two_writers");
  auto table_tensor = graph.tensor({kWidth, kRows}, syn_type_uint8, table_address);
  auto ids1_tensor = graph.tensor({kSelected}, syn_type_int32, ids1_address);
  auto ids2_tensor = graph.tensor({kSelected}, syn_type_int32, ids2_address);
  auto output_tensor = graph.tensor({kWidth, kSelected}, syn_type_uint8, output_address);
  emit_gather_rows(graph.builder, {kRows, kWidth, kSelected, false}, graph.get(table_tensor),
                   graph.get(ids1_tensor), graph.get(output_tensor));
  emit_gather_rows(graph.builder, {kRows, kWidth, kSelected, false}, graph.get(table_tensor),
                   graph.get(ids2_tensor), graph.get(output_tensor));
  try {
    graph.compile(cache);
  } catch (const std::exception& e) {
    std::cout << "COMPILE two_writers FAILED " << e.what() << std::endl;
    return 1;
  }
  std::cout << "COMPILE two_writers ok" << std::endl;
  return 0;
}

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "shared") {
      DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
      RecipeCache cache;
      Arena arena(runtime.device_id(), 64ULL << 20);
      two_writers(arena, runtime, cache);
      return 0;
    }
    const uint64_t packet_width = argc > 1 ? std::stoull(argv[1]) : 5632;
    const uint64_t partial_width = argc > 2 ? std::stoull(argv[2]) : 5120;
    const uint64_t rows = argc > 3 ? std::stoull(argv[3]) : 4;
    const uint64_t selected = argc > 4 ? std::stoull(argv[4]) : 2;
    if (packet_width % 256 || partial_width % 64 || !rows || !selected || selected > rows)
      throw std::invalid_argument("invalid case");
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    RecipeCache cache;
    Arena arena(runtime.device_id(), 256ULL << 20);
    int status = 0;
    status |= run("u8_alone", true, false, packet_width, partial_width, rows, selected, arena,
                  runtime, cache);
    status |= run("f32_alone", false, true, packet_width, partial_width, rows, selected, arena,
                  runtime, cache);
    status |= run("pair", true, true, packet_width, partial_width, rows, selected, arena, runtime,
                  cache);
    std::cout << (status ? "PAIR FAILED" : "PAIR PASSED") << std::endl;
    return status ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << std::endl;
    return 2;
  }
}
