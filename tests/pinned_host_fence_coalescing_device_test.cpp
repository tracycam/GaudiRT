// SPDX-License-Identifier: Apache-2.0
// Merged pinned blocks wait for the latest fence on each distinct stream.
#include "gaudirt/runtime/device_runtime.hpp"
#include "test_device_slab.hpp"
#include "gaudirt/runtime/pinned_host_pool.hpp"

#include <array>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace gaudirt::runtime;

int main() {
  try {
    const auto synchronizes = reinterpret_cast<uint64_t (*)()>(
        dlsym(RTLD_DEFAULT, "gaudirt_test_event_synchronize_count"));
    if (!synchronizes) throw std::runtime_error("event counter interposer is required");
    constexpr uint64_t bytes = 256;
    constexpr uint64_t busy_bytes = 512 * 1024;
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 2 * 1024 * 1024);
    PinnedHostPool pool(runtime.device_id(), 3 * bytes);
    std::array<uint8_t, 3 * bytes> input{};
    for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>((i * 37 + 19) & 255);
    const auto device = arena.allocate(input.size());
    const auto busy_device = arena.allocate(busy_bytes);
    arena.copy_h2d_sync(runtime.h2d_stream(), input.data(), device, input.size());

    for (const bool mixed_streams : {false, true}) {
      std::array<void*, 3> host{};
      for (auto& address : host) address = pool.allocate(bytes);
      const std::array streams{runtime.d2h_stream(),
                               mixed_streams ? runtime.compute_stream() : runtime.d2h_stream(),
                               runtime.d2h_stream()};
      for (size_t i = 0; i < host.size(); ++i)
        pool.copy_d2h(host[i], device + i * bytes, bytes, streams[i], true);
      pool.free(host[0]);
      pool.free(host[2]);
      pool.free(host[1]);
      const auto before = synchronizes();
      auto* merged = static_cast<uint8_t*>(pool.allocate(3 * bytes));
      const auto waits = synchronizes() - before;
      const uint64_t max_waits = mixed_streams ? 2 : 1;
      if (waits > max_waits)
        throw std::runtime_error("fence waits=" + std::to_string(waits) +
                                 ", max_expected=" + std::to_string(max_waits));
      if (merged != host[0]) throw std::runtime_error("pinned blocks did not coalesce");
      for (size_t i = 0; i < input.size(); ++i)
        if (merged[i] != input[i]) throw std::runtime_error("pinned data reused before a transfer completed");
      pool.free(merged);
    }
    // Verify non-blocking fast path under a genuinely in-flight D2H transfer:
    // freeing a fenced block must NOT contaminate adjacent ready free memory
    // or trigger synEventSynchronize on unrelated allocations.
    {
      PinnedHostPool fast_pool(runtime.device_id(), busy_bytes + 4 * bytes);
      void* busy = fast_pool.allocate(busy_bytes);
      fast_pool.copy_d2h(busy, busy_device, busy_bytes, runtime.d2h_stream(), true);
      fast_pool.free(busy);
      const auto before_fast = synchronizes();
      void* second = fast_pool.allocate(bytes);
      const auto fast_waits = synchronizes() - before_fast;
      if (fast_waits != 0)
        throw std::runtime_error("unrelated pinned allocate synchronized " +
                                 std::to_string(fast_waits) + " times (expected 0)");
      if (second == busy)
        throw std::runtime_error("unrelated pinned allocate aliased an in-flight fenced block");
      fast_pool.free(second);
    }
    std::cout << "pinned coalescing waits <= 1 (shared) / <= 2 (distinct); non-blocking fast path = 0; data correct\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
