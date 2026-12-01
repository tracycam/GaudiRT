// SPDX-License-Identifier: Apache-2.0
#include "part_ops.hpp"

#include <stdexcept>
#include <string>

namespace gaudirt::generic {
namespace {
static_assert(sizeof(EwiseUnaryParameters) == 12, "ABI mismatch for EwiseUnaryParameters");
static_assert(sizeof(GeluAndMulParameters) == 4, "ABI mismatch for GeluAndMulParameters");
static_assert(sizeof(RmsNormParameters) == 8, "ABI mismatch for RmsNormParameters");
static_assert(sizeof(RouterTopkParams) == 20, "ABI mismatch for RouterTopkParams");
}  // namespace

std::vector<uint64_t> flatten_2d_syn_dims(const std::vector<uint64_t>& syn_dims) {
  if (syn_dims.empty()) throw std::invalid_argument("GaudiRT: empty tensor dimensions");
  if (syn_dims.size() == 1) return {syn_dims[0], 1};
  if (syn_dims.size() == 2) return syn_dims;
  uint64_t rows = 1;
  for (size_t i = 1; i < syn_dims.size(); ++i) rows *= syn_dims[i];
  return {syn_dims[0], rows};
}

void emit_rms_norm(SynapseGraphBuilder& builder, synTensor input, synTensor residual,
                   synTensor weight, synTensor out_norm, synTensor out_residual,
                   const std::vector<uint64_t>& syn_dims, float epsilon, float weight_offset) {
  const auto params = pack_node_params(RmsNormParameters{epsilon, weight_offset});
  const bool fused = (residual != nullptr);
  const std::string guid = fused ? "gk_fused_add_rms_norm_bf16_v1" : "gk_rms_norm_bf16_v1";
  auto node = [&](std::vector<synTensor> inputs, std::vector<synTensor> outputs,
                  NodeParameters node_params, const std::string& node_guid) {
    builder.node(NodeSpec{node_guid, std::move(inputs), std::move(outputs), std::move(node_params)});
  };
  if (syn_dims.size() == 2) {
    if (fused) {
      node({input, residual, weight}, {out_residual, out_norm}, params, guid);
    } else {
      node({input, weight}, {out_norm}, params, guid);
    }
    return;
  }
  const auto flat_dims = flatten_2d_syn_dims(syn_dims);
  auto flat_in = builder.tensor(syn_type_bf16, flat_dims, -1);
  node({input}, {flat_in}, std::monostate{}, "reshape");
  auto flat_out = builder.tensor(syn_type_bf16, flat_dims, -1);
  if (fused) {
    auto flat_res = builder.tensor(syn_type_bf16, flat_dims, -1);
    auto flat_out_res = builder.tensor(syn_type_bf16, flat_dims, -1);
    node({residual}, {flat_res}, std::monostate{}, "reshape");
    builder.node(NodeSpec{guid, {flat_in, flat_res, weight}, {flat_out_res, flat_out}, params});
    node({flat_out_res}, {out_residual}, std::monostate{}, "reshape");
  } else {
    node({flat_in, weight}, {flat_out}, params, guid);
  }
  node({flat_out}, {out_norm}, std::monostate{}, "reshape");
}

}  // namespace gaudirt::generic
