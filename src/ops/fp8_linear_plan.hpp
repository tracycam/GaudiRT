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

// Each K block has its own activation and weight scales. Keep all
// partial products in SRAM until the TPC reduction for this M tile.
struct BlockFp8Plan {
  uint32_t tile, columns, blocks, scale_stride;
  size_t scale_offset, partial_offset, bytes;
};

inline BlockFp8Plan plan_block_fp8(uint32_t m, uint32_t n, uint32_t k, size_t available) {
  if (!m || !n || !k || k % 16u)
    throw std::invalid_argument("block_fp8_linear: expected positive dimensions and K divisible by 16");
  const uint32_t blocks = 1u + (k - 1u) / 128u;
  const uint32_t stride = (blocks + 63u) & ~63u;
  // Prefer reuse of the weights over the MME height. Split N in
  // complete 256-column strips before giving up rows of the activation.
  const auto align = [](size_t size) { return (size + 255u) & ~size_t{255}; };
  const size_t usable = available & ~size_t{255};
  const size_t unit = std::min(n, 256u);
  const size_t row = k + 4ull * stride + 4ull * unit * blocks;
  for (size_t tile = std::min<size_t>({m, 256, usable / row}); tile; --tile) {
    const size_t scales = align(tile * k);
    const size_t partial = scales + 4 * tile * stride;
    if (partial >= usable) continue;
    size_t cols = std::min<size_t>(n, (usable - partial) / (4 * tile * blocks));
    if (cols < n) cols &= ~size_t{255};
    if (cols)
      return {uint32_t(tile), uint32_t(cols), blocks, stride, scales, partial,
              partial + align(4 * tile * cols * blocks)};
  }
  throw std::invalid_argument("block_fp8_linear: insufficient SRAM for one row of partial products");
}

}  // namespace gaudirt::ops::detail
