// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"
#include <cmath>

extern "C" unsigned char _binary_swiglu_clamp_bf16_o_start, _binary_swiglu_clamp_bf16_o_end;
extern "C" unsigned char _binary_swiglu_oai_bf16_o_start, _binary_swiglu_oai_bf16_o_end;

namespace generic_swiglu {
using namespace tpc_lib_api;
constexpr const char* kPlain = "gk_swiglu_clamp_bf16_v1";
constexpr const char* kOai = "gk_swiglu_oai_bf16_v1";

inline GlueCodeReturn instantiate(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 1u) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize != 4 || !in->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  float limit;
  std::memcpy(&limit, in->nodeParams.nodeParams, 4);
  if (!std::isfinite(limit)) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  auto& g = in->outputTensors[0].geometry;
  auto width = g.maxSizes[0], rows = g.maxSizes[1];
  if (!width || width % 128 || width > INT_MAX / 2 || !rows || rows > INT_MAX ||
      !generic_attention::shape(in->inputTensors[0], DATA_BF16, {2 * width, rows}) ||
      !generic_attention::shape(in->outputTensors[0], DATA_BF16, {width, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2;
  out->indexSpaceGeometry[0] = width / 128;
  out->indexSpaceGeometry[1] = rows;
  generic_attention::mapped(out->inputTensorAccessPattern[0], 0, 0, 127 + width, 128);
  generic_attention::mapped(out->inputTensorAccessPattern[0], 1, 1, 0, 1);
  generic_attention::mapped(out->outputTensorAccessPattern[0], 0, 0, 127, 128);
  generic_attention::mapped(out->outputTensorAccessPattern[0], 1, 1, 0, 1);
  out->kernel.paramsNr = 1;
  std::memcpy(out->kernel.scalarParams, &limit, 4);
  return generic_attention::binary(out, &_binary_swiglu_clamp_bf16_o_start,
                                   &_binary_swiglu_clamp_bf16_o_end);
}

inline GlueCodeReturn instantiate_oai(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 1u) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1u) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize != 12u || !in->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  float params[3];
  std::memcpy(params, in->nodeParams.nodeParams, 12u);
  if (!std::isfinite(params[0]) || !std::isfinite(params[1]) || !std::isfinite(params[2]))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& src = in->inputTensors[0].geometry;
  const auto& dst = in->outputTensors[0].geometry;
  if (src.dataType != DATA_BF16 || dst.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if ((src.dims != 2 && src.dims != 3) || !src.maxSizes[0] || src.maxSizes[0] > INT_MAX ||
      src.maxSizes[0] % 2 || !src.maxSizes[1] || src.maxSizes[1] > INT_MAX ||
      src.minSizes[0] != src.maxSizes[0] || src.minSizes[1] != src.maxSizes[1] ||
      (src.dims == 3 && (!src.maxSizes[2] || src.maxSizes[2] > INT_MAX ||
                         src.minSizes[2] != src.maxSizes[2])))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto width = src.maxSizes[0] / 2;
  if (dst.dims != src.dims || dst.maxSizes[0] != width || dst.maxSizes[1] != src.maxSizes[1] ||
      dst.minSizes[0] != dst.maxSizes[0] || dst.minSizes[1] != dst.maxSizes[1] ||
      (src.dims == 3 && (dst.maxSizes[2] != src.maxSizes[2] ||
                         dst.minSizes[2] != dst.maxSizes[2])))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  constexpr unsigned kColStep = 512;
  constexpr unsigned kRowTile = 8;
  out->indexSpaceRank = src.dims;
  out->indexSpaceGeometry[0] = (width + kColStep - 1) / kColStep;
  out->indexSpaceGeometry[1] = (src.maxSizes[1] + kRowTile - 1) / kRowTile;
  if (src.dims == 3) out->indexSpaceGeometry[2] = src.maxSizes[2];
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = i ? out->outputTensorAccessPattern[0] : out->inputTensorAccessPattern[0];
    access.allRequired = 0;
    access.mapping[0].indexSpaceDim = 0;
    access.mapping[0].a = kColStep;
    access.mapping[0].start_b = 0;
    access.mapping[0].end_b = (i ? 0 : width) + std::min<unsigned long>(kColStep - 1, width - 1);
    access.mapping[1].indexSpaceDim = 1;
    access.mapping[1].a = kRowTile;
    access.mapping[1].start_b = 0;
    access.mapping[1].end_b = std::min<unsigned long>(kRowTile - 1, src.maxSizes[1] - 1);
    if (src.dims == 3) {
      access.mapping[2].indexSpaceDim = 2;
      access.mapping[2].a = 1;
      access.mapping[2].start_b = 0;
      access.mapping[2].end_b = 0;
    }
  }
  out->kernel.paramsNr = 3;
  std::memcpy(out->kernel.scalarParams, params, 12u);
  return generic_attention::binary(out, &_binary_swiglu_oai_bf16_o_start,
                                   &_binary_swiglu_oai_bf16_o_end);
}
}  // namespace generic_swiglu
