// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"

extern "C" unsigned char _binary_gather_rows_u8_o_start, _binary_gather_rows_u8_o_end;
extern "C" unsigned char _binary_gather_rows_f32_o_start, _binary_gather_rows_f32_o_end;

namespace generic_wpath_rows {
using namespace tpc_lib_api;
constexpr const char* kGatherU8 = "gk_gather_rows_u8_v1";
constexpr const char* kGatherF32 = "gk_gather_rows_f32_v1";

template <bool F32>
inline GlueCodeReturn instantiate(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& table = input->inputTensors[0].geometry;
  const auto& ids = input->inputTensors[1].geometry;
  const auto width = table.maxSizes[0], experts = table.maxSizes[1], selected = ids.maxSizes[0];
  const auto input_type = table.dataType;
  const auto output_type = input->outputTensors[0].geometry.dataType;
  const bool input_byte = input_type == DATA_U8 || input_type == DATA_I8 || input_type == DATA_F8_143 || input_type == DATA_F8_152;
  const bool output_byte = output_type == DATA_U8 || output_type == DATA_I8 || output_type == DATA_F8_143 || output_type == DATA_F8_152;
  if (!width || width > INT_MAX || !experts || experts > INT_MAX || !selected || selected > INT_MAX ||
      (F32 ? (width % 64 || input_type != DATA_F32) : (width % 256 || !input_byte)) ||
      !generic_attention::shape(input->inputTensors[0], input_type, {width, experts}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_I32, {selected}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if ((F32 ? output_type != DATA_F32 : !output_byte) ||
      !generic_attention::shape(input->outputTensors[0], output_type, {width, selected}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned long vectors = width / (F32 ? 64 : 256);
  // Keep at least 24 work items when the row has enough cache lines.
  const unsigned long chunk = F32 ? 1 : std::min(64UL, std::max(1UL, vectors / 24));
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (vectors + chunk - 1) / chunk;
  output->indexSpaceGeometry[1] = selected;
  output->inputTensorAccessPattern[0].allRequired = 1;
  output->inputTensorAccessPattern[1].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                            chunk * (F32 ? 64 : 256) - 1, chunk * (F32 ? 64 : 256));
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  output->kernel.paramsNr = F32 ? 0 : 1;
  if constexpr (!F32) output->kernel.scalarParams[0] = chunk;
  return F32 ? generic_attention::binary(output, &_binary_gather_rows_f32_o_start, &_binary_gather_rows_f32_o_end)
             : generic_attention::binary(output, &_binary_gather_rows_u8_o_start, &_binary_gather_rows_u8_o_end);
}
} // namespace generic_wpath_rows
