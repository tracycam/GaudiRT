// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"
extern "C" unsigned char _binary_hc_pre_bf16_o_start, _binary_hc_pre_bf16_o_end;
extern "C" unsigned char _binary_hc_post_bf16_o_start, _binary_hc_post_bf16_o_end;
extern "C" unsigned char _binary_hc_split_sinkhorn_f32_o_start, _binary_hc_split_sinkhorn_f32_o_end;
extern "C" unsigned char _binary_mhc_ms_bf16_o_start, _binary_mhc_ms_bf16_o_end;
extern "C" unsigned char _binary_mhc_sinkhorn_f32_o_start, _binary_mhc_sinkhorn_f32_o_end;
extern "C" unsigned char _binary_mhc_collapse_bf16_o_start, _binary_mhc_collapse_bf16_o_end;
extern "C" unsigned char _binary_mhc_post_bf16_o_start, _binary_mhc_post_bf16_o_end;
namespace generic_hc {
using namespace tpc_lib_api;
constexpr const char* kPre = "gk_hc_pre_bf16_v1";
constexpr const char* kPost = "gk_hc_post_bf16_v1";
constexpr const char* kSplit = "gk_hc_split_sinkhorn_f32_v1";
constexpr const char* kMhcMs = "gk_mhc_ms_bf16_v1";
constexpr const char* kMhcSinkhorn = "gk_mhc_sinkhorn_f32_v1";
constexpr const char* kMhcCollapse = "gk_mhc_collapse_bf16_v1";
constexpr const char* kMhcPost = "gk_mhc_post_bf16_v1";
inline GlueCodeReturn instantiate_pre(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = input->outputTensors[0].geometry.maxSizes[0];
  const auto tokens = input->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (!width || (width % 128) != 0 || width > static_cast<uint64_t>(INT_MAX / 4) ||
      !tokens || tokens > INT_MAX - 64 ||
      !shape(input->inputTensors[0], DATA_BF16, {4 * width, tokens}) ||
      !shape(input->inputTensors[1], DATA_F32, {tokens, 4}) ||
      !shape(input->outputTensors[0], DATA_BF16, {width, tokens}) ||
      !shape(input->outputTensors[1], DATA_F32, {tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (tokens + 63) / 64;
  output->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(4 * width - 1), 0);
  mapped(output->inputTensorAccessPattern[0], 1, 0, 63, 64);
  mapped(output->inputTensorAccessPattern[1], 0, 0, 63, 64);
  mapped(output->inputTensorAccessPattern[1], 1, 1, 3, 0);
  mapped(output->outputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(width - 1), 0);
  mapped(output->outputTensorAccessPattern[0], 1, 0, 63, 64);
  mapped(output->outputTensorAccessPattern[1], 0, 0, 63, 64);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_hc_pre_bf16_o_start, &_binary_hc_pre_bf16_o_end);
}

inline GlueCodeReturn instantiate_post(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = input->inputTensors[0].geometry.maxSizes[0];
  const auto tokens = input->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (!width || (width % 128) != 0 || width > static_cast<uint64_t>(INT_MAX / 4) ||
      !tokens || tokens > INT_MAX ||
      !shape(input->inputTensors[0], DATA_BF16, {width, tokens}) ||
      !shape(input->inputTensors[1], DATA_BF16, {4 * width, tokens}) ||
      !shape(input->inputTensors[2], DATA_F32, {tokens, 4}) ||
      !shape(input->inputTensors[3], DATA_F32, {tokens, 16}) ||
      !shape(input->outputTensors[0], DATA_BF16, {4 * width, tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = tokens;
  output->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(width - 1), 0);
  mapped(output->inputTensorAccessPattern[0], 1, 0, 0, 1);
  mapped(output->inputTensorAccessPattern[1], 0, 1, static_cast<unsigned>(4 * width - 1), 0);
  mapped(output->inputTensorAccessPattern[1], 1, 0, 0, 1);
  for (unsigned i = 2; i < 4; ++i) {
    mapped(output->inputTensorAccessPattern[i], 0, 0, 0, 1);
    mapped(output->inputTensorAccessPattern[i], 1, 1, i == 2 ? 3 : 15, 0);
  }
  mapped(output->outputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(4 * width - 1), 0);
  mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_hc_post_bf16_o_start, &_binary_hc_post_bf16_o_end);
}

inline GlueCodeReturn instantiate_split(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto tokens = input->inputTensors[1].geometry.maxSizes[0];
  using generic_attention::shape;
  if (!tokens || tokens > INT_MAX - 64 ||
      !shape(input->inputTensors[0], DATA_F32, {tokens, 48}) ||
      !shape(input->inputTensors[1], DATA_F32, {tokens}) ||
      !shape(input->inputTensors[2], DATA_F32, {3}) ||
      !shape(input->inputTensors[3], DATA_F32, {24}) ||
      !shape(input->outputTensors[0], DATA_F32, {tokens, 4}) ||
      !shape(input->outputTensors[1], DATA_F32, {tokens, 4}) ||
      !shape(input->outputTensors[2], DATA_F32, {tokens, 16}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (tokens + 63) / 64;
  output->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 0, 63, 64);
  mapped(output->inputTensorAccessPattern[0], 1, 1, 47, 0);
  mapped(output->inputTensorAccessPattern[1], 0, 0, 63, 64);
  mapped(output->inputTensorAccessPattern[2], 0, 1, 2, 0);
  mapped(output->inputTensorAccessPattern[3], 0, 1, 23, 0);
  for (unsigned i = 0; i < 3; ++i) {
    mapped(output->outputTensorAccessPattern[i], 0, 0, 63, 64);
    mapped(output->outputTensorAccessPattern[i], 1, 1, i == 2 ? 15 : 3, 0);
  }
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_hc_split_sinkhorn_f32_o_start,
                                   &_binary_hc_split_sinkhorn_f32_o_end);
}

inline GlueCodeReturn instantiate_mhc_ms(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = input->inputTensors[0].geometry.maxSizes[0];
  const auto tokens = input->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (!width || (width % 128) != 0 || width > static_cast<uint64_t>(INT_MAX) ||
      !tokens || tokens > INT_MAX - 64 ||
      !shape(input->inputTensors[0], DATA_BF16, {width, tokens}) ||
      !shape(input->outputTensors[0], DATA_F32, {tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (tokens + 63) / 64;
  output->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(width - 1), 0);
  mapped(output->inputTensorAccessPattern[0], 1, 0, 63, 64);
  mapped(output->outputTensorAccessPattern[0], 0, 0, 63, 64);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_mhc_ms_bf16_o_start, &_binary_mhc_ms_bf16_o_end);
}

inline GlueCodeReturn instantiate_mhc_sinkhorn(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    float rms_eps;
    float hc_pre_eps;
    float hc_sinkhorn_eps;
    float post_mult;
    int32_t sinkhorn_iters;
  } p{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(p))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&p, input->nodeParams.nodeParams, sizeof(p));
  if (!(p.rms_eps > 0.0f) || !(p.hc_pre_eps >= 0.0f) || !(p.hc_sinkhorn_eps > 0.0f) ||
      p.sinkhorn_iters < 1 || p.sinkhorn_iters > 128)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto tokens = input->inputTensors[1].geometry.maxSizes[0];
  using generic_attention::shape;
  if (!tokens || tokens > INT_MAX - 64 ||
      !shape(input->inputTensors[0], DATA_F32, {tokens, 24}) ||
      !shape(input->inputTensors[1], DATA_F32, {tokens}) ||
      !shape(input->inputTensors[2], DATA_F32, {3}) ||
      !shape(input->inputTensors[3], DATA_F32, {24}) ||
      !shape(input->outputTensors[0], DATA_F32, {tokens, 4}) ||
      !shape(input->outputTensors[1], DATA_F32, {tokens, 4}) ||
      !shape(input->outputTensors[2], DATA_F32, {tokens, 16}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (tokens + 63) / 64;
  output->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 0, 63, 64);
  mapped(output->inputTensorAccessPattern[0], 1, 1, 23, 0);
  mapped(output->inputTensorAccessPattern[1], 0, 0, 63, 64);
  mapped(output->inputTensorAccessPattern[2], 0, 1, 2, 0);
  mapped(output->inputTensorAccessPattern[3], 0, 1, 23, 0);
  for (unsigned i = 0; i < 3; ++i) {
    mapped(output->outputTensorAccessPattern[i], 0, 0, 63, 64);
    mapped(output->outputTensorAccessPattern[i], 1, 1, i == 2 ? 15 : 3, 0);
  }
  output->kernel.paramsNr = 5;
  std::memcpy(&output->kernel.scalarParams[0], &p.rms_eps, sizeof(float));
  std::memcpy(&output->kernel.scalarParams[1], &p.hc_pre_eps, sizeof(float));
  std::memcpy(&output->kernel.scalarParams[2], &p.hc_sinkhorn_eps, sizeof(float));
  std::memcpy(&output->kernel.scalarParams[3], &p.post_mult, sizeof(float));
  std::memcpy(&output->kernel.scalarParams[4], &p.sinkhorn_iters, sizeof(int32_t));
  return generic_attention::binary(output, &_binary_mhc_sinkhorn_f32_o_start,
                                   &_binary_mhc_sinkhorn_f32_o_end);
}

inline GlueCodeReturn instantiate_mhc_collapse(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = input->outputTensors[0].geometry.maxSizes[0];
  const auto tokens = input->outputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (!width || (width % 128) != 0 || width > static_cast<uint64_t>(INT_MAX / 4) ||
      !tokens || tokens > INT_MAX ||
      !shape(input->inputTensors[0], DATA_BF16, {width, 4, tokens}) ||
      !shape(input->inputTensors[1], DATA_F32, {tokens, 4}) ||
      !shape(input->outputTensors[0], DATA_BF16, {width, tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = width / 128;
  output->indexSpaceGeometry[1] = tokens;
  output->indexSpaceGeometry[2] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 0, 127, 128);
  mapped(output->inputTensorAccessPattern[0], 1, 2, 3, 0);
  mapped(output->inputTensorAccessPattern[0], 2, 1, 0, 1);
  mapped(output->inputTensorAccessPattern[1], 0, 1, 0, 1);
  mapped(output->inputTensorAccessPattern[1], 1, 2, 3, 0);
  mapped(output->outputTensorAccessPattern[0], 0, 0, 127, 128);
  mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_mhc_collapse_bf16_o_start,
                                   &_binary_mhc_collapse_bf16_o_end);
}

inline GlueCodeReturn instantiate_mhc_post(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = input->inputTensors[0].geometry.maxSizes[0];
  const auto tokens = input->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (!width || (width % 128) != 0 || width > static_cast<uint64_t>(INT_MAX / 4) ||
      !tokens || tokens > INT_MAX ||
      !shape(input->inputTensors[0], DATA_BF16, {width, tokens}) ||
      !shape(input->inputTensors[1], DATA_BF16, {width, 4, tokens}) ||
      !shape(input->inputTensors[2], DATA_F32, {4, tokens}) ||
      !shape(input->inputTensors[3], DATA_F32, {16, tokens}) ||
      !shape(input->outputTensors[0], DATA_BF16, {width, 4, tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = width / 128;
  output->indexSpaceGeometry[1] = tokens;
  output->indexSpaceGeometry[2] = 1;
  using generic_attention::mapped;
  mapped(output->inputTensorAccessPattern[0], 0, 0, 127, 128);
  mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
  mapped(output->inputTensorAccessPattern[1], 0, 0, 127, 128);
  mapped(output->inputTensorAccessPattern[1], 1, 2, 3, 0);
  mapped(output->inputTensorAccessPattern[1], 2, 1, 0, 1);
  mapped(output->inputTensorAccessPattern[2], 0, 2, 3, 0);
  mapped(output->inputTensorAccessPattern[2], 1, 1, 0, 1);
  mapped(output->inputTensorAccessPattern[3], 0, 2, 15, 0);
  mapped(output->inputTensorAccessPattern[3], 1, 1, 0, 1);
  mapped(output->outputTensorAccessPattern[0], 0, 0, 127, 128);
  mapped(output->outputTensorAccessPattern[0], 1, 2, 3, 0);
  mapped(output->outputTensorAccessPattern[0], 2, 1, 0, 1);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_mhc_post_bf16_o_start,
                                   &_binary_mhc_post_bf16_o_end);
}
} // namespace generic_hc
