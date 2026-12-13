// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gaudirt/types.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gaudirt::ops::detail {

// A patch offset says nothing about the alignment of the next replay base.
// Without an alignment contract one writer must own the output cache lines.
inline bool fixed_line_aligned(AddrRef p) {
  return !p.is_patched() && (p.addr & 255u) == 0;
}

struct TopKPlan {
  uint32_t leaves = 0;
  uint32_t capacity = 0;
  uint32_t batch = 0;
  uint32_t launches = 1;
  size_t bytes = 0;
};

// An empty workspace selects the streaming reducer before any graph mutation.
// Leave space for the first aligned allocation, including at nonzero marks.
inline TopKPlan plan_topk(uint32_t rows, uint32_t cols, uint32_t k, DType dtype,
                          size_t used, size_t remaining) {
  if ((dtype != DType::FP32 && dtype != DType::BF16) || !rows || cols <= 64 || cols >= (1u << 30) ||
      k > 4096 || k > cols || k < 4) return {};
  const uint32_t leaves = (cols + 63u) / 64u;
  uint32_t launches = 1;
  for (uint32_t n = leaves; n > 1; n = (n + 1) / 2) ++launches;
  // The reducer visits 128 columns per iteration. For sub-vector K,
  // amortize each merge launch over at least 64 avoided iterations.
  const uint64_t scans = uint64_t{k - 1} * ((cols + 127u) / 128u);
  if (k < 64 && scans < 64u * launches) return {};
  const size_t padding = (-used) & 255u;
  uint32_t capacity = 64;
  while (capacity < k) capacity *= 2;
  const size_t stride = (size_t{cols} + capacity - 1) / capacity * capacity;
  const size_t row_bytes = 4 * sizeof(uint32_t) * stride;
  if (remaining < padding || remaining - padding < row_bytes) return {};
  const uint32_t batch = std::min<size_t>(rows, (remaining - padding) / row_bytes);
  return {leaves, capacity, batch, launches, row_bytes * batch};
}

}  // namespace gaudirt::ops::detail
