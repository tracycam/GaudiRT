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

// Stack two planes along M. One 512-row MME height holds 256 BF16 rows.
// Give each TPC row a private 256-byte broadcast scale for the epilogue.
inline Fp8LinearPlan plan_fp8_linear(uint32_t m, uint32_t n, uint32_t k, size_t available) {
  if (!m || !n || !k || k % 16)
    throw std::invalid_argument("fp8_linear: expected positive dimensions and K divisible by 16");
  constexpr uint32_t tile_rows = 512 / 2;
  const auto align = [](size_t v) { return (v + 255u) & ~size_t{255}; };
  const auto layout = [&](uint32_t rows, uint32_t slots) {
    const size_t scales = align(2ull * rows * k);
    const size_t acc = scales + 256ull * rows;
    return Fp8LinearPlan{rows, slots, scales, acc, acc + align(8ull * rows * n)};
  };
  const size_t one = layout(1, 1).slot_bytes;
  if (one > available)
    throw std::invalid_argument("fp8_linear: insufficient SRAM for one activation row");
  const uint32_t cap = std::min(m, tile_rows);
  const bool needs_tiles = m > cap || layout(cap, 1).slot_bytes > available;
  const uint32_t slots = needs_tiles && one <= available / 2 ? 2u : 1u;
  const size_t limit = available / slots;
  const size_t row_bytes = 2ull * k + 256u + 8ull * n;
  uint32_t rows = std::min<size_t>(cap, limit / row_bytes);
  while (layout(rows, slots).slot_bytes > limit) --rows;
  if (rows < m && rows >= 64) rows &= ~63u;
  return layout(rows, slots);
}

}  // namespace gaudirt::ops::detail
