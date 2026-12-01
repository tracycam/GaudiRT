// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fx_node.hpp"
#include "tensor_spec.hpp"

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <vector>

namespace gaudirt::generic {

// Rotary tables whose validated context fits this range share a capacity-bucketed
// static descriptor backed by an allocation of at least that many rows.
inline constexpr uint64_t kMinRotaryStaticRows = 16384;
inline constexpr uint64_t kMaxRotaryStaticRows = 1048576;

inline uint64_t rotary_static_rows_for(int64_t rows) {
  TORCH_CHECK(rows > 0 && static_cast<uint64_t>(rows) <= kMaxRotaryStaticRows,
              "GaudiRT FX: unsupported rotary cache length");
  return std::max<uint64_t>(kMinRotaryStaticRows, std::bit_ceil(static_cast<uint64_t>(rows)));
}

struct FxGeometry {
  std::vector<TensorSpec> specs;
  std::string digest;
};

std::vector<uint64_t> rotary_cache_capacities(const std::vector<int64_t>& roles,
                                              const std::vector<FxNode>& operations);
FxGeometry infer_fx_geometry(const std::vector<at::Tensor>& inputs, const std::vector<int64_t>& roles,
                             const std::vector<FxNode>& operations, const std::vector<int64_t>& outputs);

}  // namespace gaudirt::generic
