// SPDX-License-Identifier: Apache-2.0
#pragma once

// Internal tensors of a part (docs/parts.md rule 8: intermediate data stays in
// on-chip SRAM unless there is no alternative).
//
// A part creates its intermediates through part_internal() and nothing else.
// The tensor goes into the graph's shared on-chip arena when it fits there,
// otherwise it is an ordinary internal tensor whose placement the compiler
// decides. Either way the part never sees which one happened; the residency of
// every tensor is read from the compiler's post graph.
//
// Two things a caller still has to know:
//   - A tensor that touches a logical node (reshape/transpose/split/concat)
//     must not be an arena tensor: the compiler either relocates it to DRAM
//     or aborts the compile. Keep those tensors on builder.tensor(), which is
//     what the existing parts do for reshaped views. The builder's node()
//     refuses the combination if a part gets it wrong.
//   - A debug slot (slot >= 0) makes the tensor persistent and host-visible;
//     those are never put on chip, because a persistent tensor is part of the
//     A/B instrumentation and not of the data path.
//
// For A/B measurement the whole switched behaviour can be turned off at graph
// build time: GAUDIRT_PART_ON_CHIP=0 in the environment, or
// set_part_on_chip_enabled(false) from a test. Both build the same graph with
// ordinary internal tensors.

#include "../graph_builder.hpp"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace gaudirt::generic {
namespace detail {
inline bool& part_on_chip_flag() {
  static bool enabled = [] {
    const char* value = std::getenv("GAUDIRT_PART_ON_CHIP");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}
}  // namespace detail

inline bool part_on_chip_enabled() { return detail::part_on_chip_flag(); }
inline void set_part_on_chip_enabled(bool enabled) { detail::part_on_chip_flag() = enabled; }

// An internal tensor of a part: on chip when it fits, ordinary otherwise.
inline synTensor part_internal(SynapseGraphBuilder& builder, synDataType type,
                               const std::vector<uint64_t>& dims, int slot = -1) {
  if (slot < 0 && part_on_chip_enabled()) {
    synTensor on_chip = nullptr;
    if (builder.tensor_on_chip(type, dims, on_chip)) return on_chip;
  }
  return builder.tensor(type, dims, slot);
}

}  // namespace gaudirt::generic
