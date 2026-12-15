// SPDX-License-Identifier: Apache-2.0
// Pure-host validation and core-box distribution helpers for Gaudi2 Static-CQ
// QMAN hardware predication (PACKET_LOAD_AND_EXE) and TPC CoreRange partitioning.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gaudirt/graph.hpp"
#include "gaudirt/types.hpp"
#include "tpc_launch_validate.hpp"

namespace gaudirt::detail {

inline constexpr uint32_t kStaticNumTpcCores = 24u;
inline constexpr uint32_t kStaticNumMmeCores = 2u;
inline constexpr size_t kStaticProgMaxBytes = 8191u;
// Epilogue headroom per engine: 16B LOAD_AND_EXE restore + 16B MSG_LONG + 8B NOP + pad.
inline constexpr size_t kStaticProgEpilogueReserve = 64u;
inline constexpr size_t kPredicateLineBytes = 256u;
inline constexpr size_t kPredicateLineMinAlign = 128u;
inline constexpr uint8_t kMinHardwarePredId = 3u;
inline constexpr uint8_t kMaxHardwarePredId = 31u;

inline void validate_predicate_ref(const PredicateRef& pred, const char* where) {
  if (!pred.active()) return;
  if (pred.pred_id < kMinHardwarePredId || pred.pred_id > kMaxHardwarePredId) {
    throw std::invalid_argument(
        std::string(where) + ": hardware predicate ID " + std::to_string(pred.pred_id) +
        " is invalid (IDs 1..2 are reserved by Gaudi2 SCAL ARC firmware; valid range is [3, 31])");
  }
  if (!pred.line.is_patched()) {
    if (pred.line.addr == 0ull) {
      throw std::invalid_argument(
          std::string(where) + ": active PredicateRef requires non-null predicate line address");
    }
    if ((pred.line.addr % kPredicateLineMinAlign) != 0ull) {
      throw std::invalid_argument(
          std::string(where) + ": PredicateRef line address must be 128-byte aligned (256B recommended)");
    }
  }
}

inline bool same_addr_ref(const AddrRef& a, const AddrRef& b) noexcept {
  if (a.is_patched() != b.is_patched()) return false;
  if (!a.is_patched()) return a.addr == b.addr;
  return a.graph_id == b.graph_id && a.patch_id == b.patch_id &&
         a.patch_offset == b.patch_offset;
}

struct TpcCoreBox {
  uint8_t core_id = 0;
  std::array<uint32_t, 5> tid_base{0, 0, 0, 0, 0};
  std::array<uint32_t, 5> tid_size{1, 1, 1, 1, 1};
};

// Distribute a 5D TPC launch grid onto the explicit CoreRange [cores.lo, cores.hi).
inline std::vector<TpcCoreBox> compute_tpc_core_boxes(const TpcLaunchParams& params,
                                                      CoreRange cores) {
  if (!cores.valid()) {
    throw std::invalid_argument(
        "Static-CQ TPC launch: invalid CoreRange [" + std::to_string(cores.lo) + ", " +
        std::to_string(cores.hi) + ")");
  }
  validate_tpc_launch_grid(params);
  const uint32_t avail = cores.count();
  std::vector<TpcCoreBox> out;

  if (params.enable_two_boxes) {
    const uint32_t dim = params.two_box_dim;
    const uint32_t big = params.box[dim];
    const uint32_t small = big - 1u;
    uint32_t cur = 0u;
    for (uint32_t b = 0u; b < avail && cur < params.grid[dim]; ++b) {
      const uint32_t step = (b < params.two_box_tpc_idx) ? big : small;
      const uint32_t sz = std::min(step, params.grid[dim] - cur);
      if (sz == 0u) break;
      TpcCoreBox cb{};
      cb.core_id = static_cast<uint8_t>(cores.lo + b);
      cb.tid_base = params.base;
      cb.tid_size = params.grid;
      cb.tid_base[dim] = params.base[dim] + cur;
      cb.tid_size[dim] = sz;
      out.push_back(cb);
      cur += sz;
    }
    if (cur < params.grid[dim]) {
      throw std::invalid_argument(
          "Static-CQ TPC launch: two-box grid exceeds CoreRange [" +
          std::to_string(cores.lo) + ", " + std::to_string(cores.hi) +
          ") capacity (" + std::to_string(avail) + " cores)");
    }
    return out;
  }

  std::array<uint32_t, 5> n_boxes{};
  uint64_t total_boxes = 1u;
  for (int d = 0; d < 5; ++d) {
    n_boxes[d] = 1u + (params.grid[d] - 1u) / params.box[d];
    total_boxes *= n_boxes[d];
  }
  if (total_boxes > avail) {
    throw std::invalid_argument(
        "Static-CQ TPC launch: grid requires " + std::to_string(total_boxes) +
        " boxes, exceeding CoreRange [" + std::to_string(cores.lo) + ", " +
        std::to_string(cores.hi) + ") capacity (" + std::to_string(avail) + " cores)");
  }

  out.reserve(static_cast<size_t>(total_boxes));
  uint32_t b = 0u;
  for (uint32_t i4 = 0u; i4 < n_boxes[4]; ++i4) {
    for (uint32_t i3 = 0u; i3 < n_boxes[3]; ++i3) {
      for (uint32_t i2 = 0u; i2 < n_boxes[2]; ++i2) {
        for (uint32_t i1 = 0u; i1 < n_boxes[1]; ++i1) {
          for (uint32_t i0 = 0u; i0 < n_boxes[0]; ++i0) {
            const uint32_t idx[5] = {i0, i1, i2, i3, i4};
            TpcCoreBox cb{};
            cb.core_id = static_cast<uint8_t>(cores.lo + b);
            for (int d = 0; d < 5; ++d) {
              const uint32_t off = idx[d] * params.box[d];
              cb.tid_base[d] = params.base[d] + off;
              cb.tid_size[d] = std::min(params.box[d], params.grid[d] - off);
            }
            out.push_back(cb);
            ++b;
          }
        }
      }
    }
  }
  return out;
}

}  // namespace gaudirt::detail
