// SPDX-License-Identifier: Apache-2.0
// Shared on-chip arena: residency, correctness and latency of a three-node
// quantised linear (fold quantise -> FP8 gemm -> scale epilogue) and of a
// two-linear + RMSNorm chain that resembles the model's query path, each built
// twice: once with ordinary internal tensors and once with every intermediate
// carved from the builder's arena.
//
// Allocation evidence (SRAM vs DRAM per tensor) is not printed here; it comes
// from the compiler's post graphs, so run this under
//   DUMP_POST_GRAPHS=<dir> LOG_LEVEL_SRAM_SLICE=0
// and read the "allocation" field of each tensor in the dumped JSON.
#include "gaudirt/runtime/device_runtime.hpp"
#include "part_harness.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gaudirt::runtime;

namespace {
using part_test::Graph;
using part_test::Timing;

constexpr uint64_t kQueryWidth = 5120;
constexpr uint64_t kDenseWidth = 4608;
constexpr uint64_t kNormWidth = 1280;
constexpr uint64_t kValueWidth = 32768;

// Where an intermediate tensor goes.
enum Placement {
  kOrdinary = 0,    // ordinary internal tensor, the compiler decides
  kArena,           // must fit in the arena, throw otherwise
  kArenaOrFallback  // arena when it fits, ordinary internal tensor otherwise
};

synTensor place(Graph& graph, Placement placement, synDataType type, std::vector<uint64_t> dims) {
  if (placement != kOrdinary) {
    synTensor on_chip = nullptr;
    if (graph.builder.tensor_on_chip(type, dims, on_chip)) return on_chip;
    if (placement == kArena) throw std::runtime_error("arena overflow for an intermediate tensor");
  }
  return graph.get(graph.tensor(dims, type));
}

// Three-node quantised linear, the shape of the folded dense product.
void build_folded_linear(Graph& graph, Placement placement, uint64_t tokens, uint64_t width,
                         uint64_t output_width, synTensor x, synTensor weight_codes,
                         synTensor weight_scales, synTensor y) {
  auto codes = place(graph, placement, syn_type_fp8_143, {width, tokens});
  auto scales = place(graph, placement, syn_type_float, {64, tokens});
  auto partial = place(graph, placement, syn_type_float, {output_width, tokens});
  graph.builder.node({"gk_act_quant_fp8_fold_v1", {x}, {codes, scales}, {}});
  graph.builder.node({"gemm", {codes, weight_codes}, {partial}, synGEMMParams{false, true}});
  graph.builder.node({"gk_scale_rows_cols_bf16_v1", {partial, scales, weight_scales}, {y}, {}});
}

// The same chain with codes and scales bound to device addresses, so the host
// can rebuild the product from exactly the codes the device produced.
void build_folded_linear_debug(Graph& graph, uint64_t tokens, uint64_t width, uint64_t output_width,
                               synTensor x, synTensor weight_codes, synTensor weight_scales,
                               synTensor y, uint64_t codes_address, uint64_t scales_address) {
  auto codes = graph.get(graph.tensor({width, tokens}, syn_type_fp8_143, codes_address));
  auto scales = graph.get(graph.tensor({64, tokens}, syn_type_float, scales_address));
  auto partial = graph.get(graph.tensor({output_width, tokens}, syn_type_float));
  graph.builder.node({"gk_act_quant_fp8_fold_v1", {x}, {codes, scales}, {}});
  graph.builder.node({"gemm", {codes, weight_codes}, {partial}, synGEMMParams{false, true}});
  graph.builder.node({"gk_scale_rows_cols_bf16_v1", {partial, scales, weight_scales}, {y}, {}});
}

// Two quantised linears with an RMSNorm between them: the query path's shape.
void build_normed_pair(Graph& graph, Placement placement, uint64_t tokens, synTensor x,
                       synTensor first_codes, synTensor first_scales, synTensor norm_weight,
                       synTensor second_codes, synTensor second_scales, synTensor y) {
  auto first = place(graph, placement, syn_type_bf16, {kNormWidth, tokens});
  build_folded_linear(graph, placement, tokens, kQueryWidth, kNormWidth, x, first_codes,
                      first_scales, first);
  auto normalized = place(graph, placement, syn_type_bf16, {kNormWidth, tokens});
  struct {
    float epsilon, weight_offset;
  } rms{1e-20f, 0.f};
  graph.builder.node({"gk_rms_norm_bf16_v1", {first, norm_weight}, {normalized},
                      gaudirt::generic::pack_node_params(rms)});
  build_folded_linear(graph, placement, tokens, kNormWidth, kValueWidth, normalized, second_codes,
                      second_scales, y);
}

// OCP e4m3fn decode, matching the CPU reference's table.
double ocp(unsigned code) {
  const bool negative = code & 0x80u;
  const unsigned exponent = (code >> 3) & 0xfu, mantissa = code & 0x7u;
  double value = 0;
  if (exponent == 0) {
    value = std::ldexp(double(mantissa), -9);
  } else {
    if (exponent == 15 && mantissa == 7) throw std::runtime_error("NaN FP8 code in reference");
    value = std::ldexp(1.0 + double(mantissa) / 8.0, int(exponent) - 7);
  }
  return negative ? -value : value;
}

struct Difference {
  double different_fraction, significant_gt1_fraction, near_zero_max_abs, max_row_relative_l2;
};

// Host reference: FP64 sum of the decoded FP8 products, then the epilogue
// scale, rounded once to BF16. Element (n, token) lives at n + output_width*token.
Difference reference_compare(const std::vector<uint16_t>& actual, const std::vector<uint8_t>& codes,
                             const std::vector<float>& activation_scales,
                             const std::vector<uint8_t>& weight_codes,
                             const std::vector<float>& weight_scales, uint64_t width,
                             uint64_t output_width, uint64_t tokens) {
  std::vector<double> reference(size_t(output_width) * tokens);
  std::vector<double> activation(width);
  for (uint64_t token = 0; token < tokens; ++token) {
    for (uint64_t k = 0; k < width; ++k) {
      activation[k] = ocp(codes[k + width * token]) * double(activation_scales[token]);
    }
    for (uint64_t n = 0; n < output_width; ++n) {
      double sum = 0;
      const uint8_t* row = weight_codes.data() + size_t(n) * width;
      for (uint64_t k = 0; k < width; ++k) sum += activation[k] * ocp(row[k]);
      reference[n + output_width * token] = sum * double(weight_scales[n]);
    }
  }
  double different = 0, significant = 0, over_one_step = 0, near_zero = 0, max_relative = 0;
  for (uint64_t token = 0; token < tokens; ++token) {
    double largest = 0;
    for (uint64_t n = 0; n < output_width; ++n)
      largest = std::max(largest, std::abs(reference[n + output_width * token]));
    double error = 0, norm = 0;
    for (uint64_t n = 0; n < output_width; ++n) {
      const size_t index = n + output_width * token;
      const double exact = reference[index], got = part_test::widen(actual[index]);
      if (!std::isfinite(got)) throw std::runtime_error("unwritten output element");
      const double delta = got - exact;
      if (actual[index] != part_test::narrow_double(exact)) different += 1;
      if (std::abs(exact) >= largest * 1e-3) {
        significant += 1;
        over_one_step += std::abs(part_test::ordered(actual[index]) -
                                  part_test::ordered(part_test::narrow_double(exact))) > 1;
      } else {
        near_zero = std::max(near_zero, std::abs(delta));
      }
      error += delta * delta;
      norm += exact * exact;
    }
    if (norm == 0 && error != 0) throw std::runtime_error("nonzero error on a zero reference row");
    if (norm) max_relative = std::max(max_relative, std::sqrt(error / norm));
  }
  const double count = double(output_width) * tokens;
  return {different / count, significant ? over_one_step / significant : 0, near_zero, max_relative};
}

// Median and p90 of `runs` timed launches; a sample is host time from before
// synLaunch until the compute stream has drained after the device work.
Timing time_legs(Graph& graph, DeviceRuntime& runtime, uint64_t workspace, int warmups, int runs) {
  for (int i = 0; i < warmups; ++i) graph.launch(runtime, workspace);
  std::vector<double> samples;
  samples.reserve(runs);
  for (int i = 0; i < runs; ++i) {
    const auto start = std::chrono::steady_clock::now();
    graph.launch(runtime, workspace);
    samples.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  }
  std::sort(samples.begin(), samples.end());
  return {(samples[(runs - 1) / 2] + samples[runs / 2]) / 2, samples[(9 * runs) / 10]};
}

void fill_random_codes(std::vector<uint8_t>& codes, std::mt19937& rng) {
  // Gaudi2's native E4M3 is IEEE-specials: 0x78..0x7e and 0xf8..0xfe are Inf/NaN
  // and the finite maximum is 0x77 (P-NUM-01), so random codes stay at or below
  // it. Real prepared weights use the same encoding.
  std::uniform_int_distribution<int> magnitude(0x08, 0x77);
  std::bernoulli_distribution sign(0.5);
  for (auto& code : codes) code = static_cast<uint8_t>(magnitude(rng) | (sign(rng) ? 0x80 : 0x00));
}

template <class T> std::vector<T> read_file(const std::filesystem::path& path) {
  const auto bytes = std::filesystem::file_size(path);
  if (bytes % sizeof(T)) throw std::runtime_error("invalid file size: " + path.string());
  std::vector<T> values(bytes / sizeof(T));
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(values.data()), bytes)) throw std::runtime_error("read: " + path.string());
  return values;
}

uint64_t digest(const std::vector<uint16_t>& values) {
  uint64_t hash = 1469598103934665603ULL;
  for (auto value : values) {
    hash ^= value;
    hash *= 1099511628211ULL;
  }
  return hash;
}

size_t differing(const std::vector<uint16_t>& left, const std::vector<uint16_t>& right) {
  if (left.size() != right.size()) throw std::runtime_error("output sizes differ");
  size_t count = 0;
  for (size_t i = 0; i < left.size(); ++i) count += left[i] != right[i];
  return count;
}
}  // namespace

int main(int argc, char** argv) { try {
  if (argc != 2 && argc != 3)
    throw std::invalid_argument(
        "usage: on_chip_arena_device_test <recipe-cache-dir> [<prepared real-weight fixture>]");
  std::filesystem::create_directories(argv[1]);
  RecipeCache cache{std::filesystem::path(argv[1])};
  DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
  gaudirt::testing::TestDeviceSlab slab(runtime.device_id(), 1024ULL * 1024 * 1024);
  auto stage = [&](const void* host, size_t bytes) {
    return part_test::stage(slab, runtime, host, bytes);
  };

  uint64_t capacity = 0;
  {
    gaudirt::generic::ColdRecipe recipe(1);
    gaudirt::generic::SynapseGraphBuilder probe("arena_probe", recipe, runtime.device_id());
    capacity = probe.on_chip_capacity();
    std::cout << "ARENA capacity_bytes " << capacity << '\n';
  }

  // ---- arena rule probes ---------------------------------------------------
  // Minimal graphs that establish which tensors may live in the arena. Run with
  // `<cache> rules`. `expect` is what the builder (fail-fast) or the compiler is
  // required to do; the message is checked so a change in behaviour is noticed.
  if (argc >= 3 && std::string(argv[2]) == "rules") {
    constexpr uint64_t width = 5120, out_width = 512, tokens = 1;
    std::vector<uint16_t> xh(width * tokens, 0x3f80), yh(out_width * tokens, 0x7fc0);
    std::vector<uint16_t> wh(width * out_width, 0x3f80), nh(out_width, 0x3f80);
    std::vector<uint16_t> norm_wide(width, 0x3f80);
    std::vector<int32_t> indexh(64, 0);
    std::vector<float> tableh(128 * 128, 0.0f);
    const auto xa = stage(xh.data(), xh.size() * 2);
    const auto wa = stage(wh.data(), wh.size() * 2);
    const auto na = stage(nh.data(), nh.size() * 2);
    const auto norm_wide_a = stage(norm_wide.data(), norm_wide.size() * 2);
    const auto indexa = stage(indexh.data(), indexh.size() * 4);
    const auto ta = stage(tableh.data(), tableh.size() * 4);
    std::vector<uint64_t> out_buffers;
    for (int i = 0; i < 4; ++i) out_buffers.push_back(stage(yh.data(), yh.size() * 2));

    struct RmsParams { float epsilon, weight_offset; } rms_params{1e-20f, 0.f};
    struct RopeParams { int inverse, grouped; } rope_params{0, 0};
    auto on_chip = [](Graph& g, synDataType type, std::vector<uint64_t> dims) {
      synTensor t = nullptr;
      if (!g.builder.tensor_on_chip(type, dims, t)) throw std::runtime_error("arena overflow");
      return t;
    };
    // `expect_compiler` false means the builder must refuse the graph itself;
    // true means the arena layout is legal and the compiler must accept it.
    auto expect = [](const std::string& name, bool expect_compiler, auto&& build) {
      try {
        build();
        if (!expect_compiler)
          throw std::runtime_error("rule " + name + ": the builder accepted a tensor it must refuse");
        std::cout << "RULE " << name << " accepted\n";
      } catch (const std::exception& error) {
        const std::string message = error.what();
        if (expect_compiler)
          throw std::runtime_error("rule " + name + " was refused unexpectedly: " + message);
        if (message.find("on-chip tensor cannot be") == std::string::npos)
          throw std::runtime_error("rule " + name + " was refused by the wrong layer: " + message);
        std::cout << "RULE " << name << " refused-by-builder\n";
      }
    };

    // Legal: data tensors between two kernels, and mechanically similar cases.
    expect("tpc_tpc", true, [&] {
      Graph g("rule_tpc_tpc");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto n = g.get(g.tensor({width}, syn_type_bf16, norm_wide_a));
      auto y = g.get(g.tensor({width, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto t = on_chip(g, syn_type_bf16, {width, tokens});
      g.builder.node({"add_fwd_bf16", {x, x}, {t}, std::monostate{}});
      g.builder.node({"gk_rms_norm_bf16_v1", {t, n}, {y},
                      gaudirt::generic::pack_node_params(rms_params)});
      g.compile(cache);
    });
    expect("gemm_operand", true, [&] {
      Graph g("rule_gemm_operand");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto w = g.get(g.tensor({width, out_width}, syn_type_bf16, wa));
      auto y = g.get(g.tensor({out_width, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto t = on_chip(g, syn_type_bf16, {width, tokens});
      g.builder.node({"add_fwd_bf16", {x, x}, {t}, std::monostate{}});
      g.builder.node({"gemm", {t, w}, {y}, synGEMMParams{false, true}});
      g.compile(cache);
    });
    expect("gemm_result", true, [&] {
      Graph g("rule_gemm_result");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto w = g.get(g.tensor({width, out_width}, syn_type_bf16, wa));
      auto n = g.get(g.tensor({out_width}, syn_type_bf16, na));
      auto y = g.get(g.tensor({out_width, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto t = on_chip(g, syn_type_bf16, {out_width, tokens});
      g.builder.node({"gemm", {x, w}, {t}, synGEMMParams{false, true}});
      g.builder.node({"gk_rms_norm_bf16_v1", {t, n}, {y},
                      gaudirt::generic::pack_node_params(rms_params)});
      g.compile(cache);
    });
    expect("int32_gather", true, [&] {
      Graph g("rule_int32_gather");
      auto pool = g.get(g.tensor({out_width, 64}, syn_type_bf16, xa));
      auto y = g.get(g.tensor({out_width, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto positions = g.get(g.tensor({tokens}, syn_type_int32, indexa));
      auto indices = on_chip(g, syn_type_int32, {tokens});
      g.builder.node({"gk_compressor_index_i32_v1", {positions}, {indices}, {}});
      ns_GatherKernel::ParamsV2 gather{};
      gather.axis = 1;
      g.builder.node({"gather_fwd_bf16", {pool, indices}, {y}, gather});
      g.compile(cache);
    });
    expect("pool_outputs", true, [&] {
      constexpr uint64_t ratio = 4;
      Graph g("rule_pool_outputs");
      const std::vector<uint64_t> kv_dims{out_width, tokens};
      const std::vector<uint64_t> state_dims{out_width, ratio, 1};
      auto kv = g.tensor(kv_dims, syn_type_float, xa);
      auto score = g.tensor(kv_dims, syn_type_float, out_buffers.at(3));
      auto seq = g.get(g.tensor({tokens}, syn_type_int32, indexa));
      auto positions = g.get(g.tensor({tokens}, syn_type_int32, indexa));
      auto first = g.get(g.tensor({tokens}, syn_type_int32, indexa));
      auto emitted = g.get(g.tensor({tokens}, syn_type_int32, out_buffers.at(2)));
      auto kv_in = g.tensor(state_dims, syn_type_float, out_buffers.at(1));
      auto score_in = g.tensor(state_dims, syn_type_float, out_buffers.at(2));
      const int kv_out_slot = int(g.addresses.size());
      g.addresses.push_back(out_buffers.at(1));
      const int score_out_slot = int(g.addresses.size());
      g.addresses.push_back(out_buffers.at(2));
      auto kv_out = g.builder.tensor(syn_type_float, state_dims, kv_out_slot, g.slots.at(kv_in));
      auto score_out =
          g.builder.tensor(syn_type_float, state_dims, score_out_slot, g.slots.at(score_in));
      auto pooled = on_chip(g, syn_type_bf16, {out_width, tokens});
      auto rope_pos = on_chip(g, syn_type_int32, {tokens});
      struct { int32_t ratio; } params{int32_t(ratio)};
      g.builder.node({"gk_compressor_pool_f32_v1",
                      {g.get(kv), g.get(score), seq, positions, first, g.get(kv_in),
                       g.get(score_in)},
                      {kv_out, score_out, pooled, emitted, rope_pos},
                      gaudirt::generic::pack_node_params(params)});
      auto n = g.get(g.tensor({out_width}, syn_type_bf16, na));
      auto y = g.get(g.tensor({out_width, tokens}, syn_type_bf16, out_buffers.at(0)));
      g.builder.node({"gk_rms_norm_bf16_v1", {pooled, n}, {y},
                      gaudirt::generic::pack_node_params(rms_params)});
      g.compile(cache);
    });

    // Illegal: anything that touches a logical node. The compiler either
    // relocates the tensor to DRAM (no gain) or aborts the compile, so the
    // builder refuses the graph itself.
    expect("reshape_consumes_arena", false, [&] {
      Graph g("rule_reshape_in");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto y = g.get(g.tensor({width, 1, 1, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto t = on_chip(g, syn_type_bf16, {width, tokens});
      g.builder.node({"add_fwd_bf16", {x, x}, {t}, std::monostate{}});
      g.builder.node({"reshape", {t}, {y}, {}});
      g.compile(cache);
    });
    expect("reshape_produces_arena", false, [&] {
      Graph g("rule_reshape_out");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto p = g.get(g.tensor({width, tokens}, syn_type_bf16, out_buffers.at(1)));
      auto y = g.get(g.tensor({width, 1, 1, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto t = on_chip(g, syn_type_bf16, {width, 1, 1, tokens});
      g.builder.node({"add_fwd_bf16", {x, x}, {p}, std::monostate{}});
      g.builder.node({"reshape", {p}, {t}, {}});
      g.builder.node({"add_fwd_bf16", {t, t}, {y}, std::monostate{}});
      g.compile(cache);
    });
    expect("split_produces_arena", false, [&] {
      Graph g("rule_split_out");
      auto x = g.get(g.tensor({2 * width, tokens}, syn_type_bf16, xa));
      auto y = g.get(g.tensor({width, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto a = on_chip(g, syn_type_bf16, {width, tokens});
      auto b = on_chip(g, syn_type_bf16, {width, tokens});
      g.builder.node({"split", {x}, {a, b}, synAxisParams{0}});
      g.builder.node({"add_fwd_bf16", {a, b}, {y}, std::monostate{}});
      g.compile(cache);
    });
    expect("transpose_consumes_arena", false, [&] {
      Graph g("rule_transpose_in");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto y = g.get(g.tensor({tokens, width}, syn_type_bf16, out_buffers.at(0)));
      auto t = on_chip(g, syn_type_bf16, {width, tokens});
      g.builder.node({"add_fwd_bf16", {x, x}, {t}, std::monostate{}});
      synTransposeParams permutation{};
      permutation.tensorDim = 2;
      permutation.permutation[0] = TPD_Width;
      permutation.permutation[1] = TPD_Channel;
      g.builder.node({"transpose", {t}, {y}, permutation});
      g.compile(cache);
    });

    // Contrast: the same reshape graph is legal when the tensor has its own
    // per-tensor RMW section (the legacy flag). The limitation is therefore the
    // shared section, not RMW as such -- which is why the refusal above lives in
    // node() and names the shared arena.
    expect("single_rmw_section_reshape", true, [&] {
      Graph g("rule_single_rmw");
      auto x = g.get(g.tensor({width, tokens}, syn_type_bf16, xa));
      auto y = g.get(g.tensor({width, 1, 1, tokens}, syn_type_bf16, out_buffers.at(0)));
      auto t = g.builder.tensor(syn_type_bf16, {width, tokens}, -1, -1, 0, false, {}, true);
      g.builder.node({"add_fwd_bf16", {x, x}, {t}, std::monostate{}});
      g.builder.node({"reshape", {t}, {y}, {}});
      g.compile(cache);
    });
    return 0;
  }

  std::mt19937 rng(20261118u);
  std::uniform_real_distribution<float> small(-1.f, 1.f), positive(0.001f, 0.05f);

  std::vector<uint8_t> dense_codes(size_t(kQueryWidth) * kDenseWidth);
  std::vector<float> dense_scales(kDenseWidth);
  fill_random_codes(dense_codes, rng);
  for (auto& scale : dense_scales) scale = 1.f;
  std::vector<uint8_t> first_codes(size_t(kQueryWidth) * kNormWidth);
  std::vector<float> first_scales(kNormWidth);
  fill_random_codes(first_codes, rng);
  for (auto& scale : first_scales) scale = positive(rng);
  std::vector<uint8_t> second_codes(size_t(kNormWidth) * kValueWidth);
  std::vector<float> second_scales(kValueWidth);
  fill_random_codes(second_codes, rng);
  for (auto& scale : second_scales) scale = positive(rng);
  std::vector<uint16_t> norm_weight(kNormWidth);
  for (auto& weight : norm_weight) weight = part_test::narrow(1.f + 0.01f * small(rng));

  const auto dense_codes_address = stage(dense_codes.data(), dense_codes.size());
  const auto dense_scales_address = stage(dense_scales.data(), dense_scales.size() * 4);
  const auto first_codes_address = stage(first_codes.data(), first_codes.size());
  const auto first_scales_address = stage(first_scales.data(), first_scales.size() * 4);
  const auto second_codes_address = stage(second_codes.data(), second_codes.size());
  const auto second_scales_address = stage(second_scales.data(), second_scales.size() * 4);
  const auto norm_weight_address = stage(norm_weight.data(), norm_weight.size() * 2);

  // ---- a three-node quantised linear at the token counts of interest --------
  for (uint64_t tokens : {1ULL, 2ULL, 8ULL, 32ULL}) {
    const auto suffix = std::to_string(tokens);
    const size_t outputs = size_t(kDenseWidth) * tokens;
    std::vector<uint16_t> x_host(size_t(kQueryWidth) * tokens, 0);
    for (auto& value : x_host) value = part_test::narrow(1.f);
    const std::vector<uint16_t> sentinel(outputs, 0x7fc0u);
    std::vector<float> scales_host(64 * tokens, std::numeric_limits<float>::quiet_NaN());
    std::vector<uint8_t> codes_host(size_t(kQueryWidth) * tokens, 0x7fu);

    const auto x_address = stage(x_host.data(), x_host.size() * 2);
    const auto ordinary_out = stage(sentinel.data(), sentinel.size() * 2);
    const auto arena_out = stage(sentinel.data(), sentinel.size() * 2);
    const auto debug_out = stage(sentinel.data(), sentinel.size() * 2);
    const auto codes_address = stage(codes_host.data(), codes_host.size());
    const auto scales_address = stage(scales_host.data(), scales_host.size() * 4);

    Graph ordinary("arena_fold3_T" + suffix + "_a");
    {
      const auto x = ordinary.get(ordinary.tensor({kQueryWidth, tokens}, syn_type_bf16, x_address));
      const auto w = ordinary.get(
          ordinary.tensor({kQueryWidth, kDenseWidth}, syn_type_fp8_143, dense_codes_address));
      const auto ws = ordinary.get(
          ordinary.tensor({kDenseWidth}, syn_type_float, dense_scales_address));
      const auto y = ordinary.get(
          ordinary.tensor({kDenseWidth, tokens}, syn_type_bf16, ordinary_out));
      build_folded_linear(ordinary, kOrdinary, tokens, kQueryWidth, kDenseWidth, x, w, ws, y);
    }
    ordinary.compile(cache);

    Graph arena("arena_fold3_T" + suffix + "_b");
    {
      const auto x = arena.get(arena.tensor({kQueryWidth, tokens}, syn_type_bf16, x_address));
      const auto w = arena.get(
          arena.tensor({kQueryWidth, kDenseWidth}, syn_type_fp8_143, dense_codes_address));
      const auto ws = arena.get(arena.tensor({kDenseWidth}, syn_type_float, dense_scales_address));
      const auto y = arena.get(arena.tensor({kDenseWidth, tokens}, syn_type_bf16, arena_out));
      build_folded_linear(arena, kArena, tokens, kQueryWidth, kDenseWidth, x, w, ws, y);
    }
    arena.compile(cache);

    Graph debug("arena_fold3_T" + suffix + "_d");
    {
      const auto x = debug.get(debug.tensor({kQueryWidth, tokens}, syn_type_bf16, x_address));
      const auto w = debug.get(
          debug.tensor({kQueryWidth, kDenseWidth}, syn_type_fp8_143, dense_codes_address));
      const auto ws = debug.get(
          debug.tensor({kDenseWidth}, syn_type_float, dense_scales_address));
      const auto y = debug.get(debug.tensor({kDenseWidth, tokens}, syn_type_bf16, debug_out));
      build_folded_linear_debug(debug, tokens, kQueryWidth, kDenseWidth, x, w, ws, y,
                               codes_address, scales_address);
    }
    debug.compile(cache);

    const auto workspace = slab.ensure_workspace(std::max({ordinary.recipe.workspace,
                                                           arena.recipe.workspace,
                                                           debug.recipe.workspace}));
    ordinary.launch(runtime, workspace);
    arena.launch(runtime, workspace);
    debug.launch(runtime, workspace);
    std::vector<uint16_t> out_ordinary(outputs), out_arena(outputs), out_debug(outputs);
    part_test::retrieve(slab, runtime, ordinary_out, out_ordinary);
    part_test::retrieve(slab, runtime, arena_out, out_arena);
    part_test::retrieve(slab, runtime, debug_out, out_debug);
    part_test::retrieve(slab, runtime, codes_address, codes_host);
    part_test::retrieve(slab, runtime, scales_address, scales_host);
    for (auto scale : scales_host)
      if (!std::isfinite(scale) || !(scale > 0)) throw std::runtime_error("unwritten activation scale");

    const size_t ordinary_vs_arena = differing(out_ordinary, out_arena);
    const size_t ordinary_vs_debug = differing(out_ordinary, out_debug);
    const auto difference = reference_compare(out_ordinary, codes_host, scales_host, dense_codes,
                                              dense_scales, kQueryWidth, kDenseWidth, tokens);
    std::cout << "CHECK fold3 T=" << tokens << " arena_bytes=" << arena.builder.on_chip_used()
              << " ordinary_vs_arena_differing=" << ordinary_vs_arena
              << " ordinary_vs_debug_differing=" << ordinary_vs_debug
              << " reference_differing_fraction=" << difference.different_fraction
              << " reference_gt1_fraction=" << difference.significant_gt1_fraction
              << " reference_near_zero_max_abs=" << difference.near_zero_max_abs
              << " reference_max_row_rel_l2=" << difference.max_row_relative_l2
              << " digest=" << digest(out_ordinary) << '\n';

    const Timing ordinary_1 = time_legs(ordinary, runtime, workspace, 20, 100);
    const Timing arena_1 = time_legs(arena, runtime, workspace, 20, 100);
    const Timing arena_2 = time_legs(arena, runtime, workspace, 0, 100);
    const Timing ordinary_2 = time_legs(ordinary, runtime, workspace, 0, 100);
    const auto floor = part_test::floor(runtime, cache, tokens);
    const double ordinary_median =
        1000 * (ordinary_1.median_ms + ordinary_2.median_ms) / 2;
    const double arena_median = 1000 * (arena_1.median_ms + arena_2.median_ms) / 2;
    const double ordinary_p90 = 1000 * std::max(ordinary_1.p90_ms, ordinary_2.p90_ms);
    const double arena_p90 = 1000 * std::max(arena_1.p90_ms, arena_2.p90_ms);
    const double floor_median = 1000 * floor.median_ms, floor_p90 = 1000 * floor.p90_ms;
    std::cout << "LATENCY fold3 T=" << tokens << " ordinary_median_us=" << ordinary_median
              << " ordinary_p90_us=" << ordinary_p90 << " arena_median_us=" << arena_median
              << " arena_p90_us=" << arena_p90 << " floor_median_us=" << floor_median
              << " floor_p90_us=" << floor_p90
              << " ordinary_net_us=" << (ordinary_median - floor_median)
              << " arena_net_us=" << (arena_median - floor_median) << '\n';
    if (ordinary_vs_arena || ordinary_vs_debug)
      throw std::runtime_error("arena changed the output bits at " + suffix + " tokens");
    if (difference.significant_gt1_fraction > 1e-3 || difference.max_row_relative_l2 > 3e-3)
      throw std::runtime_error("output disagrees with the host reference at " + suffix + " tokens");
  }

  // ---- two quantised linears with an RMSNorm between them -------------------
  for (uint64_t tokens : {1ULL, 8ULL}) {
    const auto suffix = std::to_string(tokens);
    const size_t outputs = size_t(kValueWidth) * tokens;
    std::vector<uint16_t> x_host(size_t(kQueryWidth) * tokens, 0);
    for (auto& value : x_host) value = part_test::narrow(1.f);
    const std::vector<uint16_t> sentinel(outputs, 0x7fc0u);
    const auto x_address = stage(x_host.data(), x_host.size() * 2);
    const auto ordinary_out = stage(sentinel.data(), sentinel.size() * 2);
    const auto arena_out = stage(sentinel.data(), sentinel.size() * 2);

    Graph ordinary("arena_pair_T" + suffix + "_a");
    {
      const auto x = ordinary.get(ordinary.tensor({kQueryWidth, tokens}, syn_type_bf16, x_address));
      const auto c1 = ordinary.get(
          ordinary.tensor({kQueryWidth, kNormWidth}, syn_type_fp8_143, first_codes_address));
      const auto s1 = ordinary.get(
          ordinary.tensor({kNormWidth}, syn_type_float, first_scales_address));
      const auto norm = ordinary.get(
          ordinary.tensor({kNormWidth}, syn_type_bf16, norm_weight_address));
      const auto c2 = ordinary.get(
          ordinary.tensor({kNormWidth, kValueWidth}, syn_type_fp8_143, second_codes_address));
      const auto s2 = ordinary.get(
          ordinary.tensor({kValueWidth}, syn_type_float, second_scales_address));
      const auto y = ordinary.get(
          ordinary.tensor({kValueWidth, tokens}, syn_type_bf16, ordinary_out));
      build_normed_pair(ordinary, kOrdinary, tokens, x, c1, s1, norm, c2, s2, y);
    }
    ordinary.compile(cache);

    Graph arena("arena_pair_T" + suffix + "_b");
    {
      const auto x = arena.get(arena.tensor({kQueryWidth, tokens}, syn_type_bf16, x_address));
      const auto c1 = arena.get(
          arena.tensor({kQueryWidth, kNormWidth}, syn_type_fp8_143, first_codes_address));
      const auto s1 = arena.get(
          arena.tensor({kNormWidth}, syn_type_float, first_scales_address));
      const auto norm = arena.get(arena.tensor({kNormWidth}, syn_type_bf16, norm_weight_address));
      const auto c2 = arena.get(
          arena.tensor({kNormWidth, kValueWidth}, syn_type_fp8_143, second_codes_address));
      const auto s2 = arena.get(
          arena.tensor({kValueWidth}, syn_type_float, second_scales_address));
      const auto y = arena.get(arena.tensor({kValueWidth, tokens}, syn_type_bf16, arena_out));
      build_normed_pair(arena, kArena, tokens, x, c1, s1, norm, c2, s2, y);
    }
    arena.compile(cache);

    const auto workspace = slab.ensure_workspace(
        std::max(ordinary.recipe.workspace, arena.recipe.workspace));
    ordinary.launch(runtime, workspace);
    arena.launch(runtime, workspace);
    std::vector<uint16_t> out_ordinary(outputs), out_arena(outputs);
    part_test::retrieve(slab, runtime, ordinary_out, out_ordinary);
    part_test::retrieve(slab, runtime, arena_out, out_arena);
    const size_t different = differing(out_ordinary, out_arena);
    std::cout << "CHECK pair T=" << tokens << " arena_bytes=" << arena.builder.on_chip_used()
              << " ordinary_vs_arena_differing=" << different
              << " digest=" << digest(out_ordinary) << '\n';
    const Timing ordinary_1 = time_legs(ordinary, runtime, workspace, 20, 100);
    const Timing arena_1 = time_legs(arena, runtime, workspace, 20, 100);
    const Timing arena_2 = time_legs(arena, runtime, workspace, 0, 100);
    const Timing ordinary_2 = time_legs(ordinary, runtime, workspace, 0, 100);
    const auto floor = part_test::floor(runtime, cache, tokens);
    const double ordinary_median = 1000 * (ordinary_1.median_ms + ordinary_2.median_ms) / 2;
    const double arena_median = 1000 * (arena_1.median_ms + arena_2.median_ms) / 2;
    const double floor_median = 1000 * floor.median_ms;
    std::cout << "LATENCY pair T=" << tokens << " ordinary_median_us=" << ordinary_median
              << " ordinary_p90_us=" << 1000 * std::max(ordinary_1.p90_ms, ordinary_2.p90_ms)
              << " arena_median_us=" << arena_median
              << " arena_p90_us=" << 1000 * std::max(arena_1.p90_ms, arena_2.p90_ms)
              << " floor_median_us=" << floor_median
              << " floor_p90_us=" << 1000 * floor.p90_ms
              << " ordinary_net_us=" << (ordinary_median - floor_median)
              << " arena_net_us=" << (arena_median - floor_median) << '\n';
    if (different) throw std::runtime_error("arena changed the output bits of the pair at " + suffix +
                                           " tokens");
  }

  // ---- the same chain on the real-weight fixture ----------------------------
  if (argc == 3) {
    const std::filesystem::path directory(argv[2]);
    const auto fixture_weight = read_file<uint8_t>(directory / "weight.bin");
    const auto fixture_scale = read_file<float>(directory / "weight_scale.bin");
    const uint64_t fixture_outputs = fixture_scale.size();
    if (!fixture_outputs || fixture_weight.size() % fixture_outputs)
      throw std::runtime_error("invalid fixture weights");
    const uint64_t fixture_width = fixture_weight.size() / fixture_outputs;
    if (fixture_width % 256 || fixture_outputs % 128)
      throw std::runtime_error("the fixture is not a supported linear shape");
    const auto fixture_weight_address = stage(fixture_weight.data(), fixture_weight.size());
    const auto fixture_scale_address = stage(fixture_scale.data(), fixture_scale.size() * 4);
    for (const std::string stage_name : {"decode_1", "prefill"}) {
      const auto input = read_file<uint16_t>(directory / (stage_name + ".input.bin"));
      const auto expected_codes = read_file<uint8_t>(directory / (stage_name + ".activation.bin"));
      const auto expected_scales = read_file<float>(directory / (stage_name + ".activation_scale.bin"));
      const auto expected_output = read_file<uint16_t>(directory / (stage_name + ".variant_b.bin"));
      if (input.size() % fixture_width) throw std::runtime_error("fixture input width mismatch");
      const uint64_t tokens = input.size() / fixture_width;
      const size_t outputs = size_t(fixture_outputs) * tokens;
      // The fixture stores one folded token scale per token; the kernel writes it
      // to all 64 scale lanes a token owns.
      if (expected_codes.size() != input.size() || expected_output.size() != outputs ||
          expected_scales.size() != tokens)
        throw std::runtime_error("fixture tensor sizes disagree");

      const auto input_address = stage(input.data(), input.size() * 2);
      const auto ordinary_out = stage(std::vector<uint16_t>(outputs, 0x7fc0u).data(), outputs * 2);
      const auto arena_out = stage(std::vector<uint16_t>(outputs, 0x7fc0u).data(), outputs * 2);
      const auto debug_out = stage(std::vector<uint16_t>(outputs, 0x7fc0u).data(), outputs * 2);
      std::vector<uint8_t> codes_host(input.size(), 0x7fu);
      std::vector<float> scales_host(64 * tokens, std::numeric_limits<float>::quiet_NaN());
      const auto codes_address = stage(codes_host.data(), codes_host.size());
      const auto scales_address = stage(scales_host.data(), scales_host.size() * 4);

      auto make = [&](const std::string& prefix, Placement placement, uint64_t y_address) {
        auto graph = std::make_unique<Graph>(prefix);
        const auto x = graph->get(
            graph->tensor({fixture_width, tokens}, syn_type_bf16, input_address));
        const auto w = graph->get(
            graph->tensor({fixture_width, fixture_outputs}, syn_type_fp8_143, fixture_weight_address));
        const auto ws = graph->get(
            graph->tensor({fixture_outputs}, syn_type_float, fixture_scale_address));
        const auto y = graph->get(
            graph->tensor({fixture_outputs, tokens}, syn_type_bf16, y_address));
        build_folded_linear(*graph, placement, tokens, fixture_width, fixture_outputs, x, w, ws, y);
        graph->compile(cache);
        const auto workspace = slab.ensure_workspace(graph->recipe.workspace);
        graph->launch(runtime, workspace);
        return graph;
      };
      const auto ordinary = make("arena_fixture_" + stage_name + "_a", kOrdinary, ordinary_out);
      const auto arena = make("arena_fixture_" + stage_name + "_b", kArena, arena_out);
      {
        auto graph = std::make_unique<Graph>("arena_fixture_" + stage_name + "_d");
        const auto x = graph->get(
            graph->tensor({fixture_width, tokens}, syn_type_bf16, input_address));
        const auto w = graph->get(
            graph->tensor({fixture_width, fixture_outputs}, syn_type_fp8_143, fixture_weight_address));
        const auto ws = graph->get(
            graph->tensor({fixture_outputs}, syn_type_float, fixture_scale_address));
        const auto y = graph->get(
            graph->tensor({fixture_outputs, tokens}, syn_type_bf16, debug_out));
        build_folded_linear_debug(*graph, tokens, fixture_width, fixture_outputs, x, w, ws, y,
                                  codes_address, scales_address);
        graph->compile(cache);
        graph->launch(runtime, slab.ensure_workspace(graph->recipe.workspace));
      }
      std::vector<uint16_t> out_ordinary(outputs), out_arena(outputs);
      part_test::retrieve(slab, runtime, ordinary_out, out_ordinary);
      part_test::retrieve(slab, runtime, arena_out, out_arena);
      part_test::retrieve(slab, runtime, codes_address, codes_host);
      part_test::retrieve(slab, runtime, scales_address, scales_host);
      size_t code_differences = 0, scale_differences = 0;
      for (size_t i = 0; i < codes_host.size(); ++i) code_differences += codes_host[i] != expected_codes[i];
      for (size_t i = 0; i < scales_host.size(); ++i)
        scale_differences += std::bit_cast<uint32_t>(scales_host[i]) !=
                             std::bit_cast<uint32_t>(expected_scales[i / 64]);
      const auto difference =
          part_test::compare_bf16(out_ordinary, expected_output, fixture_outputs);
      std::cout << "CHECK fixture stage=" << stage_name << " tokens=" << tokens
                << " arena_bytes=" << arena->builder.on_chip_used()
                << " ordinary_vs_arena_differing=" << differing(out_ordinary, out_arena)
                << " activation_codes_differing=" << code_differences
                << " activation_scales_differing=" << scale_differences
                << " reference_differing_fraction=" << difference.different_fraction
                << " reference_gt1_fraction=" << difference.significant_gt1_fraction
                << " reference_near_zero_max_abs=" << difference.near_zero_max_abs
                << " reference_max_row_rel_l2=" << difference.max_row_relative_l2 << '\n';
      if (differing(out_ordinary, out_arena)) throw std::runtime_error("arena changed fixture output bits");
      if (code_differences || scale_differences)
        throw std::runtime_error("activation codes or scales disagree with the reference");
      if (difference.significant_gt1_fraction > 1e-3 || difference.max_row_relative_l2 > 3e-3)
        throw std::runtime_error("fixture output disagrees with the reference product");
    }
  }

  // ---- the capacity limit and the fallback when a graph asks for more -------
  struct Run {
    std::vector<uint16_t> output;
    bool codes_on_chip, scales_on_chip, partial_on_chip;
    uint64_t arena_bytes;
  };
  auto host_input = [&](uint64_t tokens) {
    std::vector<uint16_t> values(size_t(kQueryWidth) * tokens, 0);
    for (auto& value : values) value = part_test::narrow(small(rng));
    return values;
  };
  auto run_fold3 = [&](const std::string& prefix, uint64_t tokens, Placement placement,
                       uint64_t x_address) {
    const size_t outputs = size_t(kDenseWidth) * tokens;
    const std::vector<uint16_t> sentinel(outputs, 0x7fc0u);
    const auto y_address = stage(sentinel.data(), sentinel.size() * 2);
    auto graph = std::make_unique<Graph>(prefix);
    const auto x = graph->get(graph->tensor({kQueryWidth, tokens}, syn_type_bf16, x_address));
    const auto w = graph->get(
        graph->tensor({kQueryWidth, kDenseWidth}, syn_type_fp8_143, dense_codes_address));
    const auto ws = graph->get(
        graph->tensor({kDenseWidth}, syn_type_float, dense_scales_address));
    const auto y = graph->get(graph->tensor({kDenseWidth, tokens}, syn_type_bf16, y_address));
    Run run{{}, false, false, false, 0};
    synTensor codes = nullptr, scales = nullptr, partial = nullptr;
    if (placement == kOrdinary) {
      codes = graph->get(graph->tensor({kQueryWidth, tokens}, syn_type_fp8_143));
      scales = graph->get(graph->tensor({64, tokens}, syn_type_float));
      partial = graph->get(graph->tensor({kDenseWidth, tokens}, syn_type_float));
    } else {
      run.codes_on_chip = graph->builder.tensor_on_chip(syn_type_fp8_143, {kQueryWidth, tokens}, codes);
      run.scales_on_chip = graph->builder.tensor_on_chip(syn_type_float, {64, tokens}, scales);
      run.partial_on_chip = graph->builder.tensor_on_chip(syn_type_float, {kDenseWidth, tokens}, partial);
      if (!run.codes_on_chip) codes = graph->get(graph->tensor({kQueryWidth, tokens}, syn_type_fp8_143));
      if (!run.scales_on_chip) scales = graph->get(graph->tensor({64, tokens}, syn_type_float));
      if (!run.partial_on_chip) partial = graph->get(graph->tensor({kDenseWidth, tokens}, syn_type_float));
      run.arena_bytes = graph->builder.on_chip_used();
    }
    graph->builder.node({"gk_act_quant_fp8_fold_v1", {x}, {codes, scales}, {}});
    graph->builder.node({"gemm", {codes, w}, {partial}, synGEMMParams{false, true}});
    graph->builder.node({"gk_scale_rows_cols_bf16_v1", {partial, scales, ws}, {y}, {}});
    graph->compile(cache);
    const auto workspace = slab.ensure_workspace(graph->recipe.workspace);
    graph->launch(runtime, workspace);
    run.output.resize(outputs);
    part_test::retrieve(slab, runtime, y_address, run.output);
    return run;
  };

  uint64_t largest = 0;
  {
    auto need = [](uint64_t tokens) {
      return tokens * (kQueryWidth + 64 * 4 + kDenseWidth * 4);
    };
    while (need(largest + 1) <= capacity) ++largest;
    std::cout << "LIMIT capacity_bytes=" << capacity << " largest_tokens_all_on_chip=" << largest
              << " bytes_at_largest=" << need(largest) << " bytes_above=" << need(largest + 1)
              << '\n';
    if (largest == 0 || need(largest + 1) <= capacity) throw std::runtime_error("bad arena limit");
  }
  {
    const auto input_at_limit = host_input(largest);
    const auto limit_input_address = stage(input_at_limit.data(), input_at_limit.size() * 2);
    const auto baseline = run_fold3("arena_limit_T" + std::to_string(largest) + "_a", largest,
                                    kOrdinary, limit_input_address);
    const auto fitted = run_fold3("arena_limit_T" + std::to_string(largest) + "_b", largest, kArena,
                                  limit_input_address);
    std::cout << "LIMIT at_limit tokens=" << largest << " arena_bytes=" << fitted.arena_bytes
              << " codes_on_chip=" << fitted.codes_on_chip << " scales_on_chip="
              << fitted.scales_on_chip << " partial_on_chip=" << fitted.partial_on_chip
              << " differing=" << differing(baseline.output, fitted.output) << '\n';
    if (!fitted.codes_on_chip || !fitted.scales_on_chip || !fitted.partial_on_chip)
      throw std::runtime_error("the arena refused a request that should still fit");
    if (differing(baseline.output, fitted.output))
      throw std::runtime_error("output at the arena limit differs from the baseline");

    const uint64_t over = largest + 1;
    const auto input_over = host_input(over);
    const auto over_input_address = stage(input_over.data(), input_over.size() * 2);
    const auto over_baseline = run_fold3("arena_limit_T" + std::to_string(over) + "_a", over,
                                         kOrdinary, over_input_address);
    const auto fell_back = run_fold3("arena_limit_T" + std::to_string(over) + "_b", over,
                                     kArenaOrFallback, over_input_address);
    std::cout << "LIMIT over_limit tokens=" << over << " arena_bytes=" << fell_back.arena_bytes
              << " codes_on_chip=" << fell_back.codes_on_chip << " scales_on_chip="
              << fell_back.scales_on_chip << " partial_on_chip=" << fell_back.partial_on_chip
              << " differing=" << differing(over_baseline.output, fell_back.output) << '\n';
    if (!fell_back.codes_on_chip || !fell_back.scales_on_chip || fell_back.partial_on_chip)
      throw std::runtime_error("the over-limit graph did not fall back as expected");
    if (differing(over_baseline.output, fell_back.output))
      throw std::runtime_error("the fallback graph differs from the baseline");
  }

  // ---- fail-fast on misuse ------------------------------------------------
  {
    Graph misuse("arena_misuse");
    bool threw = false;
    synTensor tensor = nullptr;
    try {
      misuse.builder.tensor_on_chip(syn_type_float, {0, 4}, tensor);
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) throw std::runtime_error("a zero-extent on-chip tensor was accepted");
    threw = false;
    try {
      misuse.builder.tensor_on_chip(syn_type_float, {}, tensor);
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) throw std::runtime_error("a rank-0 on-chip tensor was accepted");
    if (misuse.builder.tensor_on_chip(syn_type_float, {capacity}, tensor))
      throw std::runtime_error("a tensor larger than the arena was accepted");
    if (misuse.builder.on_chip_used() != 0)
      throw std::runtime_error("a refused on-chip request consumed arena space");
    std::cout << "FASTFAIL zero_extent rejected=1 rank0_rejected=1 oversize_rejected=1"
              << " arena_bytes_after_refusals=" << misuse.builder.on_chip_used() << '\n';

    Graph forward("arena_mix_forward"), backward("arena_mix_backward");
    forward.builder.tensor(syn_type_float, {16}, -1, -1, 0, false, {}, true);
    threw = false;
    try {
      forward.builder.tensor_on_chip(syn_type_float, {16}, tensor);
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) throw std::runtime_error("arena accepted after a per-tensor RMW section");
    if (!backward.builder.tensor_on_chip(syn_type_float, {16}, tensor))
      throw std::runtime_error("a 16-byte on-chip tensor did not fit");
    threw = false;
    try {
      backward.builder.tensor(syn_type_float, {16}, -1, -1, 0, false, {}, true);
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) throw std::runtime_error("per-tensor RMW accepted after the arena");
    std::cout << "FASTFAIL legacy_rmw_mixing rejected=1" << '\n';
  }
  return 0;
} catch (const std::exception& error) { std::cerr << "FAIL " << error.what() << '\n'; return 1; } }
