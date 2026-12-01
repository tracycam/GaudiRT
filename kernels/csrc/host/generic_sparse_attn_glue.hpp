// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"

extern "C" unsigned char _binary_attn_sink_softmax_bf16_o_start, _binary_attn_sink_softmax_bf16_o_end;

namespace generic_sparse_attn {
using namespace tpc_lib_api;
constexpr const char* kSinkSoftmax = "gk_attn_sink_softmax_bf16_v1";

inline GlueCodeReturn instantiate(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  float scale;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(scale))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&scale, input->nodeParams.nodeParams, sizeof(scale));
  if (!std::isfinite(scale) || scale <= 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto keys = input->inputTensors[0].geometry.maxSizes[0];
  const auto heads = input->inputTensors[0].geometry.maxSizes[1];
  const auto tokens = input->inputTensors[0].geometry.maxSizes[2];
  using generic_attention::shape;
  if (!keys || keys % 128 || keys > INT_MAX - 128 ||
      !heads || heads > INT_MAX || !tokens || tokens > INT_MAX ||
      !shape(input->inputTensors[0], DATA_F32, {keys, heads, tokens}) ||
      !shape(input->inputTensors[1], DATA_I32, {keys, tokens}) ||
      !shape(input->inputTensors[2], DATA_F32, {heads}) ||
      !shape(input->outputTensors[0], DATA_BF16, {keys, heads, tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = heads;
  output->indexSpaceGeometry[1] = tokens;
  output->indexSpaceGeometry[2] = 1;
  using generic_attention::mapped;
  for (auto* access : {&output->inputTensorAccessPattern[0], &output->outputTensorAccessPattern[0]}) {
    mapped(*access, 0, 2, static_cast<unsigned>(keys - 1), 0);
    mapped(*access, 1, 0, 0, 1);
    mapped(*access, 2, 1, 0, 1);
  }
  mapped(output->inputTensorAccessPattern[1], 0, 2, static_cast<unsigned>(keys - 1), 0);
  mapped(output->inputTensorAccessPattern[1], 1, 1, 0, 1);
  mapped(output->inputTensorAccessPattern[2], 0, 0, 0, 1);
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &scale, sizeof(scale));
  return generic_attention::binary(output, &_binary_attn_sink_softmax_bf16_o_start,
                                    &_binary_attn_sink_softmax_bf16_o_end);
}
}
