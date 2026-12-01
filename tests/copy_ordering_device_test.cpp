// SPDX-License-Identifier: Apache-2.0
// P-RT-111: an asynchronous device-to-device copy must be ordered against a
// later write of its source on the same stream. Synapse 1.24.2 does not order
// two such copies; dma_copy now brackets every D2D copy with a same-stream
// event, and this test fails without the bracket.
//
// Shape of the defect, on the runtime's own copy helper:
//   copy A: fresh -> source (the value the source becomes)
//   copy B: source -> destination (the copy under test)
//   synchronize, read the destination: every element must be A's value. Without
//   the bracket, whole 128-byte ranges hold the value the source had before A.
#include "gaudirt/runtime/device_runtime.hpp"
#include "part_harness.hpp"
#include "gaudirt/runtime/dma_transfer.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"

#include <cstring>
#include <iostream>
#include <vector>

using namespace gaudirt::runtime;

int main(int argc, char** argv) { try {
  const unsigned iterations = argc > 1 ? std::stoul(argv[1]) : 200;
  const uint64_t elements = argc > 2 ? std::stoul(argv[2]) : 5120;  // FP32 elements
  const uint64_t bytes = elements * sizeof(float);
  DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
  gaudirt::testing::TestDeviceSlab slab(runtime.device_id(), 16ULL * 1024 * 1024);
  const auto fresh = slab.allocate(bytes), zero = slab.allocate(bytes),
             source = slab.allocate(bytes), destination = slab.allocate(bytes);
  std::vector<float> pattern(elements), sentinel(elements, 0.0f), read_back(elements, -1.0f);
  unsigned wrong = 0, first_wrong = 0;
  uint64_t worst_values = 0;
  for (unsigned i = 1; i <= iterations; ++i) {
    std::fill(pattern.begin(), pattern.end(), float(i));
    slab.copy_h2d_sync(runtime.h2d_stream(), pattern.data(), fresh, bytes);
    slab.copy_h2d_sync(runtime.h2d_stream(), sentinel.data(), zero, bytes);
    slab.copy_h2d_sync(runtime.h2d_stream(), sentinel.data(), source, bytes);
    slab.copy_h2d_sync(runtime.h2d_stream(), sentinel.data(), destination, bytes);
    gaudirt::runtime::dma_transfer(runtime.compute_stream(), fresh, bytes, source, DRAM_TO_DRAM);
    gaudirt::runtime::dma_transfer(runtime.compute_stream(), source, bytes, destination,
                                   DRAM_TO_DRAM);
    if (synStreamSynchronize(runtime.compute_stream()) != synSuccess)
      throw std::runtime_error("copy ordering: stream sync failed");
    slab.copy_d2h_sync(runtime.d2h_stream(), destination, read_back.data(), bytes);
    uint64_t stale = 0;
    for (uint64_t e = 0; e < elements; ++e) stale += read_back[e] != float(i);
    if (stale) {
      ++wrong;
      worst_values = std::max<uint64_t>(worst_values, stale);
      if (!first_wrong) first_wrong = i;
    }
  }
  std::cout << "copy_ordering iterations=" << iterations << " elements=" << elements
            << " wrong_iterations=" << wrong << " first_wrong=" << first_wrong
            << " worst_stale_values=" << worst_values << '\n';
  return wrong == 0 ? 0 : 1;
} catch (const std::exception& error) { std::cerr << "copy_ordering: " << error.what() << '\n'; return 2; } }
