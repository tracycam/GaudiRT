// SPDX-License-Identifier: Apache-2.0
// Node parameter structs and graph-building helpers shared by the FX lowering
// and the parts. This header and its translation unit stay free of torch so
// that parts (built without it) can include and link them.
#pragma once
#include "graph_builder.hpp"

#include <cstdint>
#include <vector>

namespace gaudirt::generic {

struct EwiseUnaryParameters {
  int32_t op_code;
  float alpha;
  float beta;
};

struct GeluAndMulParameters {
  int32_t approximate;
};

struct RmsNormParameters {
  float eps;
  float weight_offset;
};

// Layout of the router node's parameters; the kernel glue reads the same five
// scalars.
struct RouterTopkParams {
  int32_t top_k;
  int32_t scoring_mode;
  int32_t renormalize;
  int32_t has_bias;
  float routed_scale;
};

std::vector<uint64_t> flatten_2d_syn_dims(const std::vector<uint64_t>& syn_dims);

// BF16 [..., 5120] -> BF16, epsilon in FP32. With a residual the add is fused
// into the norm node and out_residual receives the unnormalised sum.
void emit_rms_norm(SynapseGraphBuilder& builder, synTensor input, synTensor residual,
                   synTensor weight, synTensor out_norm, synTensor out_residual,
                   const std::vector<uint64_t>& syn_dims, float epsilon, float weight_offset);

}  // namespace gaudirt::generic
