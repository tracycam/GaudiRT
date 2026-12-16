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

// Single source of truth for validated strided 2D/3D GEMM layout and exact
// accessed byte spans (shared by MME descriptor emission and Graph HazardEngine).
struct GemmResolvedLayout {
  uint32_t in_bytes = 0;
  uint32_t out_bytes = 0;
  uint32_t eff_lda = 0;
  uint32_t eff_ldb = 0;
  uint32_t eff_ldc = 0;
  uint64_t stride_a = 0;
  uint64_t stride_b = 0;
  uint64_t stride_c = 0;
  uint64_t a_mat_elems = 0;
  uint64_t b_mat_elems = 0;
  uint64_t c_mat_elems = 0;
  size_t a_span_bytes = 0;
  size_t b_span_bytes = 0;
  size_t c_span_bytes = 0;
};

GemmResolvedLayout resolve_gemm_layout(const GemmParams& p);
void build_gemm_activations_into(const GemmParams& p, const GemmResolvedLayout& lay,
                                 std::vector<MmeActivationPair>& out,
                                 bool a_base_128b_aligned = false,
                                 bool b_base_128b_aligned = false);
std::vector<MmeActivationPair> build_gemm_activations(const GemmParams& p);

}  // namespace gaudirt
