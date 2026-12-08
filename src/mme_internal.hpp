// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gaudirt/mme_desc.hpp"

namespace gaudirt {

// Internal MME hardware descriptor block (0xB008 .. 0xB2DC = 182 DWORDs = 728 B).
// Kept pure C++20 (zero SCAL/hl-thunk dependencies) so descriptor generation can
// be compiled and unit-tested on pure host builds as well as on Gaudi2 targets.
struct alignas(8) Gaudi2MmeDesc {
  static constexpr uint16_t kBaseRegOffset = 0xB008u;
  static constexpr size_t kNumDwords = 182;
  static constexpr size_t kNumQwords = 91;

  std::array<uint32_t, kNumDwords> words{};
};
static_assert(sizeof(Gaudi2MmeDesc) == 728, "Gaudi2MmeDesc must be 728 B");

struct MmeActivationPair {
  Gaudi2MmeDesc mme[2];
};

std::vector<MmeActivationPair> build_gemm_activations(const GemmParams& p);

}  // namespace gaudirt
