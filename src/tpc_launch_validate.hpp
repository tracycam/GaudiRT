// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <stdexcept>

#include "gaudirt/graph.hpp"

namespace gaudirt::detail {

// Pure-host Gaudi2 TPC work-distribution validator.
// Gaudi2 TPC ARC firmware (tpc_wd_ctxt_t) dispatches at most 1 box per TPC core
// (24 boxes total per WD_FENCE_AND_EXE); excess boxes are silently skipped by HW.
inline void validate_tpc_launch_grid(const TpcLaunchParams& params) {
  for (int d = 0; d < 5; ++d) {
    if (params.grid[d] == 0u || params.box[d] == 0u) {
      throw std::invalid_argument(
          "TpcLaunchParams: grid and box dimensions must all be > 0");
    }
  }

  if (params.enable_two_boxes) {
    if (params.two_box_dim >= 5u) {
      throw std::invalid_argument("TpcLaunchParams: two_box_dim must be in [0..4]");
    }
    if (params.two_box_tpc_idx == 0u || params.two_box_tpc_idx >= 24u) {
      throw std::invalid_argument("TpcLaunchParams: two_box_tpc_idx must be in [1..23]");
    }
    const uint32_t dim = params.two_box_dim;
    if (params.box[dim] < 2u) {
      throw std::invalid_argument(
          "TpcLaunchParams: enable_two_boxes requires box[two_box_dim] >= 2");
    }
    for (int d = 0; d < 5; ++d) {
      if (static_cast<uint32_t>(d) == dim) continue;
      if (params.grid[d] > params.box[d]) {
        throw std::invalid_argument(
            "TpcLaunchParams: enable_two_boxes requires single-dimension split "
            "(all other dims must have grid[d] <= box[d])");
      }
    }
    const uint64_t big = params.box[dim];
    const uint64_t small = big - 1ull;
    const uint64_t covered =
        static_cast<uint64_t>(params.two_box_tpc_idx) * big +
        static_cast<uint64_t>(24u - params.two_box_tpc_idx) * small;
    if (covered < static_cast<uint64_t>(params.grid[dim])) {
      throw std::invalid_argument(
          "TpcLaunchParams: two-box split covers fewer elements than grid[two_box_dim]");
    }
    return;
  }

  uint64_t total_boxes = 1u;
  for (int d = 0; d < 5; ++d) {
    const uint64_t boxes_d =
        1ull + (static_cast<uint64_t>(params.grid[d]) - 1ull) / params.box[d];
    total_boxes *= boxes_d;
    if (total_boxes > 24ull) {
      throw std::invalid_argument(
          "TpcLaunchParams: total index-space boxes exceed 24 Gaudi2 TPC cores "
          "(each TPC core executes at most 1 box per WD_FENCE_AND_EXE; increase box[d])");
    }
  }
}

}  // namespace gaudirt::detail
