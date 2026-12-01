// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"
extern "C" unsigned char _binary_engram_gate_bf16_o_start, _binary_engram_gate_bf16_o_end;
namespace generic_engram {
using namespace tpc_lib_api;
constexpr const char* kGate = "gk_engram_gate_bf16_v1";
struct GateParams {
  float epsilon = 0.0f;
  float clamp_value = 0.0f;
  float inv_sqrt_dim = 0.0f;
};
inline GlueCodeReturn instantiate(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  GateParams params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (!std::isfinite(params.epsilon) || params.epsilon <= 0.0f ||
      !std::isfinite(params.clamp_value) || params.clamp_value <= 0.0f ||
      !std::isfinite(params.inv_sqrt_dim) || params.inv_sqrt_dim <= 0.0f)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& streams = input->inputTensors[0].geometry;
  const auto width = streams.maxSizes[0], tokens = streams.maxSizes[2];
  using generic_attention::shape;
  if (!width || (width % 128) != 0 || width > static_cast<uint64_t>(INT_MAX / 5) ||
      !tokens || tokens > INT_MAX ||
      !shape(input->inputTensors[0], DATA_BF16, {width, 4, tokens}) ||
      !shape(input->inputTensors[1], DATA_BF16, {5 * width, tokens}) ||
      !shape(input->inputTensors[2], DATA_F32, {width, 4}) ||
      !shape(input->outputTensors[0], DATA_F32, {64, 4, tokens}) ||
      !shape(input->outputTensors[1], DATA_BF16, {width, 4, tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = tokens;
  output->indexSpaceGeometry[1] = 4;
  output->indexSpaceGeometry[2] = 1;
  using generic_attention::mapped;
  // One work item owns one (token, stream): the width dim stays whole (stride
  // 0), stream and token each contribute a single element of the item.
  auto map = [](TensorAccessPattern& access, unsigned long wide) {
    mapped(access, 0, 2, static_cast<unsigned>(wide - 1), 0);
    mapped(access, 1, 1, 0, 1);
    mapped(access, 2, 0, 0, 1);
  };
  map(output->inputTensorAccessPattern[0], width);
  // kv is token-major: dim 0 spans the whole value row, dim 1 is the token.
  output->inputTensorAccessPattern[1].allRequired = 0;
  mapped(output->inputTensorAccessPattern[1], 0, 2, static_cast<unsigned>(5 * width - 1), 0);
  mapped(output->inputTensorAccessPattern[1], 1, 0, 0, 1);
  mapped(output->inputTensorAccessPattern[2], 0, 2, static_cast<unsigned>(width - 1), 0);
  mapped(output->inputTensorAccessPattern[2], 1, 1, 0, 1);
  map(output->outputTensorAccessPattern[0], 64);
  map(output->outputTensorAccessPattern[1], width);
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_engram_gate_bf16_o_start,
                                   &_binary_engram_gate_bf16_o_end);
}
} // namespace generic_engram
