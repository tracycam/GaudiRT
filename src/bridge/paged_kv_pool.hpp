// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdint>

namespace gaudirt::generic {

// Capacity-bucketed Synapse descriptors back every layer in the combined KV pool.
// Power-of-two base buckets (+64 headroom for page_size in 1..64) avoid both a
// low static context ceiling and tail-memory waste on small-context workloads.
inline constexpr uint64_t kMinPagedKvDescriptorBase = 16384;
inline constexpr uint64_t kMaxPagedKvSlots = 1048576;

inline uint64_t paged_kv_descriptor_slots(int64_t slots) {
  TORCH_CHECK(slots > 0 && static_cast<uint64_t>(slots) <= kMaxPagedKvSlots + 64,
              "GaudiRT: unsupported KV pool slot count");
  const uint64_t s = static_cast<uint64_t>(slots);
  if (s <= 131072 + 64) {
    uint64_t base = kMinPagedKvDescriptorBase;
    while (base + 64 < s) base <<= 1;
    return base + 64;
  }
  constexpr uint64_t kStep = 65536;
  const uint64_t logical = s - 64;
  const uint64_t rounded = ((logical + kStep - 1) / kStep) * kStep;
  return std::min<uint64_t>(rounded, kMaxPagedKvSlots) + 64;
}

at::Tensor allocate_paged_kv(int64_t layers, int64_t slots, int64_t heads, int64_t head_dim);

}  // namespace gaudirt::generic
