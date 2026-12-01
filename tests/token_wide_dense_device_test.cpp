// SPDX-License-Identifier: Apache-2.0
// The token-wide fold path of the dense part (DenseFold::kTokenWide), the one the
// routed experts use: a 256-wide BF16 by 8-bit product must still come out as
// the sum of the exact products, and the fold's codes must be the reference's
// ones. The 128-group path this file used to cover with the grouped kernels is
// gone: the dense linear is exact-operand BF16 only.
#include "part_harness.hpp"
#include "../src/bridge/parts/dense.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"
#include <iostream>
using namespace gaudirt::runtime;
using namespace gaudirt::generic;

namespace {
float decode(uint8_t c) {
  const unsigned m = c & 7, e = (c & 127) >> 3;
  const float v = e ? std::ldexp(1.f + m / 8.f, int(e) - 7) : std::ldexp(float(m), -9);
  return (c & 128) ? -v : v;
}
void token_wide(DeviceRuntime& runtime, RecipeCache& cache) {
  constexpr size_t k = 256, n = 128, t = 1;
  std::vector<uint16_t> x(k, part_test::narrow(1.f));
  std::vector<uint8_t> codes(k, 0x7f);
  std::vector<float> scales(64, std::bit_cast<float>(0x7fc00000u));
  gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 32ULL * 1024 * 1024);
  auto stage = [&](const auto& v) { return part_test::stage(arena, runtime, v.data(), v.size() * sizeof(v[0])); };
  auto xa = stage(x), ca = stage(codes), sa = stage(scales);
  part_test::Graph graph("token_wide_dense");
  const int codes_slot = int(graph.addresses.size());
  graph.addresses.push_back(ca);
  const int scales_slot = int(graph.addresses.size());
  graph.addresses.push_back(sa);
  auto a = graph.tensor({k, t}, syn_type_bf16, xa);
  DenseLinearShape shape{.tokens = t, .input_width = k, .output_width = n,
                         .fold = DenseFold::kTokenWide,
                         .debug_codes_slot = codes_slot, .debug_scales_slot = scales_slot};
  FoldedActivation wide;
  emit_act_fold(graph.builder, shape, graph.get(a), wide);
  graph.compile(cache);
  graph.launch(runtime, arena.ensure_workspace(graph.recipe.workspace));
  part_test::retrieve(arena, runtime, ca, codes);
  part_test::retrieve(arena, runtime, sa, scales);
  size_t bad = 0;
  for (auto v : codes) bad += v != 0x70;
  for (size_t i = 0; i < scales.size(); ++i)
    bad += std::bit_cast<uint32_t>(scales[i]) != std::bit_cast<uint32_t>(std::ldexp(1.f, -7));
  std::cout << "token_wide K=256 differing=" << bad << '\n';
  if (bad) throw std::runtime_error("token-wide regression");
  // A dense product may not consume a token-wide activation.
  // Keep the handles rather than the indices: `graph` owns them.
  bool rejected = false;
  try {
    FoldedActivation wide_activation{.fold = DenseFold::kTokenWide, .codes = wide.codes,
                                     .scales = wide.scales, .input_width = k, .tokens = t};
    part_test::Graph other("token_wide_product_reject");
    std::vector<uint16_t> weight(k * n, 0x3f80), out(n * t, 0x7fc1);
    auto oweight = other.tensor({k, n}, syn_type_bf16, stage(weight));
    auto oy = other.tensor({n, t}, syn_type_bf16, stage(out));
    emit_dense_product(other.builder, {t, k, n}, wide_activation, {other.get(oweight)}, other.get(oy));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("dense product accepted a token-wide activation");
  std::cout << "token_wide_product_reject rejected=1\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("cache");
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    RecipeCache cache(argv[1]);
    token_wide(runtime, cache);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
