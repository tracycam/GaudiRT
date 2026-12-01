// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"

extern "C" unsigned char _binary_packet_pack_bf16_o_start, _binary_packet_pack_bf16_o_end;
extern "C" unsigned char _binary_packet_unpack_bf16_o_start, _binary_packet_unpack_bf16_o_end;
extern "C" unsigned char _binary_packet_mask_router_o_start, _binary_packet_mask_router_o_end;

// Parameterized BF16 MoE packet & router-mask glue (width % 128 == 0, top_k >= 1,
// packet row bytes == align_256(width*2 + top_k*8)).
namespace generic_packet {
using namespace tpc_lib_api;
constexpr const char* kPackBf16 = "gk_packet_pack_bf16_v1";
constexpr const char* kUnpackBf16 = "gk_packet_unpack_bf16_v1";
constexpr const char* kMaskRouter = "gk_packet_mask_router_v1";

inline unsigned long packet_row_bytes(unsigned long payload_bytes, unsigned long top_k) {
  const unsigned long payload = payload_bytes + top_k * 8UL;
  return ((payload + 255UL) / 256UL) * 256UL;
}

inline GlueCodeReturn index_space(HabanaKernelInstantiation* out, unsigned long rows,
                                  unsigned long top_k, unsigned in_count, unsigned out_count) {
  const unsigned long rows_per_item = (top_k & 1UL) ? 64UL : 32UL;
  const unsigned long groups = (rows + rows_per_item - 1UL) / rows_per_item;
  out->indexSpaceRank = 1;
  out->indexSpaceGeometry[0] = static_cast<unsigned>(groups);
  for (unsigned i = 0; i < in_count; ++i) out->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < out_count; ++i) out->outputTensorAccessPattern[i].allRequired = 1;
  out->kernel.paramsNr = 0;
  return GLUE_SUCCESS;
}

inline GlueCodeReturn instantiate_pack_bf16(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = in->inputTensors[0].geometry.maxSizes[0];
  const auto top_k = in->inputTensors[1].geometry.maxSizes[0];
  const auto rows = in->outputTensors[0].geometry.maxSizes[1];
  if (!width || (width % 128) != 0 || width > static_cast<unsigned long>(INT_MAX / 2) ||
      !top_k || top_k > 64)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto row_bytes = packet_row_bytes(width * 2UL, top_k);
  if (!rows || rows > static_cast<unsigned long>(INT_MAX) / row_bytes)
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  if (!generic_attention::shape(in->inputTensors[0], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(in->inputTensors[1], DATA_I32, {top_k, rows}) ||
      !generic_attention::shape(in->inputTensors[2], DATA_F32, {top_k, rows}) ||
      !generic_attention::shape(in->outputTensors[0], DATA_U8, {row_bytes, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto status = index_space(out, rows, top_k, 3, 1);
  if (status != GLUE_SUCCESS) return status;
  return generic_attention::binary(out, &_binary_packet_pack_bf16_o_start,
                                   &_binary_packet_pack_bf16_o_end);
}

inline GlueCodeReturn instantiate_unpack_bf16(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto width = in->outputTensors[0].geometry.maxSizes[0];
  const auto top_k = in->outputTensors[1].geometry.maxSizes[0];
  const auto rows = in->inputTensors[0].geometry.maxSizes[1];
  if (!width || (width % 128) != 0 || width > static_cast<unsigned long>(INT_MAX / 2) ||
      !top_k || top_k > 64)
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto row_bytes = packet_row_bytes(width * 2UL, top_k);
  if (!rows || rows > static_cast<unsigned long>(INT_MAX) / row_bytes)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(in->inputTensors[0], DATA_U8, {row_bytes, rows}) ||
      !generic_attention::shape(in->outputTensors[0], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(in->outputTensors[1], DATA_I32, {top_k, rows}) ||
      !generic_attention::shape(in->outputTensors[2], DATA_F32, {top_k, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto status = index_space(out, rows, top_k, 1, 3);
  if (status != GLUE_SUCCESS) return status;
  return generic_attention::binary(out, &_binary_packet_unpack_bf16_o_start,
                                   &_binary_packet_unpack_bf16_o_end);
}

inline GlueCodeReturn instantiate_mask_router(HabanaKernelParams* in,
                                              HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto top_k = in->inputTensors[0].geometry.maxSizes[0];
  const auto rows = in->inputTensors[0].geometry.maxSizes[1];
  if (!top_k || top_k > 64 || !rows || rows > static_cast<unsigned long>(INT_MAX))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(in->inputTensors[0], DATA_I32, {top_k, rows}) ||
      !generic_attention::shape(in->inputTensors[1], DATA_F32, {top_k, rows}) ||
      !generic_attention::shape(in->inputTensors[2], DATA_I32, {rows}) ||
      !generic_attention::shape(in->outputTensors[0], DATA_I32, {top_k, rows}) ||
      !generic_attention::shape(in->outputTensors[1], DATA_F32, {top_k, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto status = index_space(out, rows, top_k, 3, 2);
  if (status != GLUE_SUCCESS) return status;
  return generic_attention::binary(out, &_binary_packet_mask_router_o_start,
                                   &_binary_packet_mask_router_o_end);
}
}  // namespace generic_packet
