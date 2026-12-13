// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gaudirt::ops::detail {

struct Fp8LinearPlan {
  uint32_t tile;
  uint32_t slots;
  size_t scale_offset;
  size_t acc_offset;
  size_t slot_bytes;
};

// A native FP8 producer already owns the activation and its scale.
// Only a fused BF16 producer needs storage for K bytes and one scale line.
inline Fp8LinearPlan plan_fp8_linear(uint32_t m, uint32_t n, uint32_t k, size_t available,
                                     bool quantize) {
  if (!m || !n || !k || k % 16)
    throw std::invalid_argument("fp8_linear: expected positive dimensions and K divisible by 16");
  constexpr uint32_t tile_rows = 512;
  const auto align = [](size_t v) { return (v + 255u) & ~size_t{255}; };
  const auto layout = [&](uint32_t rows, uint32_t slots) {
    const size_t scales = quantize ? align(size_t(rows) * k) : 0;
    const size_t acc = scales + (quantize ? 256ull * rows : 0);
    return Fp8LinearPlan{rows, slots, scales, acc, acc + align(4ull * rows * n)};
  };
  const size_t one = layout(1, 1).slot_bytes;
  if (one > available)
    throw std::invalid_argument("fp8_linear: insufficient SRAM for one activation row");
  const uint32_t cap = std::min(m, tile_rows);
  const bool needs_tiles = m > cap || layout(cap, 1).slot_bytes > available;
  const uint32_t slots = needs_tiles && one <= available / 2 ? 2u : 1u;
  const size_t limit = available / slots;
  const size_t row_bytes = (quantize ? k + 256ull : 0) + 4ull * n;
  uint32_t rows = std::min<size_t>(cap, limit / row_bytes);
  while (layout(rows, slots).slot_bytes > limit) --rows;
  if (rows < m && rows >= 64) rows &= ~63u;
  return layout(rows, slots);
}

}  // namespace gaudirt::ops::detail
