// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"

extern "C" unsigned char _binary_act_qdq_fp8_g32_bf16_o_start, _binary_act_qdq_fp8_g32_bf16_o_end;
extern "C" unsigned char _binary_act_qdq_fp4_g32_bf16_o_start, _binary_act_qdq_fp4_g32_bf16_o_end;
extern "C" unsigned char _binary_act_qdq_fp4_g16_e4m3_bf16_o_start, _binary_act_qdq_fp4_g16_e4m3_bf16_o_end;
extern "C" unsigned char _binary_act_quant_fp8_fold_o_start, _binary_act_quant_fp8_fold_o_end;
extern "C" unsigned char _binary_scale_rows_cols_bf16_o_start, _binary_scale_rows_cols_bf16_o_end;
namespace generic_actq {
using namespace tpc_lib_api;
constexpr const char* kGuid = "gk_act_qdq_fp8_g32_bf16_v1";
constexpr const char* kFp4G32 = "gk_act_qdq_fp4_g32_bf16_v1";
constexpr const char* kFp4G16 = "gk_act_qdq_fp4_g16_e4m3_bf16_v1";
constexpr const char* kFold = "gk_act_quant_fp8_fold_v1";
constexpr const char* kScaleRowsCols = "gk_scale_rows_cols_bf16_v1";
inline GlueCodeReturn instantiate_common(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                         unsigned char* start, unsigned char* end) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto width = x.maxSizes[0], rows = x.maxSizes[1];
  if (!width || width > INT_MAX || width % 128 || !rows || rows > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(input->outputTensors[0], DATA_BF16, {width, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = width / 128;
  output->indexSpaceGeometry[1] = rows;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0, 127, 128);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, 127, 128);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, start, end);
}
inline GlueCodeReturn instantiate(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  return instantiate_common(in, out, &_binary_act_qdq_fp8_g32_bf16_o_start, &_binary_act_qdq_fp8_g32_bf16_o_end);
}
inline GlueCodeReturn instantiate_fp4_g32(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  return instantiate_common(in, out, &_binary_act_qdq_fp4_g32_bf16_o_start, &_binary_act_qdq_fp4_g32_bf16_o_end);
}
inline GlueCodeReturn instantiate_fp4_g16(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  return instantiate_common(in, out, &_binary_act_qdq_fp4_g16_e4m3_bf16_o_start, &_binary_act_qdq_fp4_g16_e4m3_bf16_o_end);
}
inline GlueCodeReturn instantiate_fold(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& g=in->inputTensors[0].geometry;
  const auto k=g.maxSizes[0],t=g.maxSizes[1];
  if (!k || k>INT_MAX-128 || k%256 || !t || t>INT_MAX ||
      !generic_attention::shape(in->inputTensors[0],DATA_BF16,{k,t}) ||
      !generic_attention::shape(in->outputTensors[0],DATA_F8_143,{k,t}) ||
      !generic_attention::shape(in->outputTensors[1],DATA_F32,{64,t}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank=1; out->indexSpaceGeometry[0]=t;
  generic_attention::mapped(out->inputTensorAccessPattern[0],0,0,k-1,0);
  generic_attention::mapped(out->inputTensorAccessPattern[0],1,0,0,1);
  generic_attention::mapped(out->outputTensorAccessPattern[0],0,0,k-1,0);
  generic_attention::mapped(out->outputTensorAccessPattern[0],1,0,0,1);
  generic_attention::mapped(out->outputTensorAccessPattern[1],0,0,63,0);
  generic_attention::mapped(out->outputTensorAccessPattern[1],1,0,0,1);
  out->kernel.paramsNr=0;
  return generic_attention::binary(out,&_binary_act_quant_fp8_fold_o_start,&_binary_act_quant_fp8_fold_o_end);
}
inline GlueCodeReturn instantiate_scale_rows_cols(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& g=in->inputTensors[0].geometry;
  const auto n=g.maxSizes[0],t=g.maxSizes[1];
  const bool grouped=g.dims==3;
  const auto groups=grouped?g.maxSizes[2]:1;
  const bool row_grouped=in->inputTensors[1].geometry.dims==3;
  if (!n || n>INT_MAX-128 || n%128 || !t || t>INT_MAX || !groups || groups>INT_MAX ||
      !(grouped?generic_attention::shape(in->inputTensors[0],DATA_F32,{n,t,groups}):generic_attention::shape(in->inputTensors[0],DATA_F32,{n,t})) ||
      !(row_grouped?generic_attention::shape(in->inputTensors[1],DATA_F32,{64,t,groups}):generic_attention::shape(in->inputTensors[1],DATA_F32,{64,t})) ||
      !(grouped?generic_attention::shape(in->inputTensors[2],DATA_F32,{n,groups}):generic_attention::shape(in->inputTensors[2],DATA_F32,{n})) ||
      !(grouped?generic_attention::shape(in->outputTensors[0],DATA_BF16,{n,t,groups}):generic_attention::shape(in->outputTensors[0],DATA_BF16,{n,t})))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank=grouped?3:2; out->indexSpaceGeometry[0]=n/128;
  out->indexSpaceGeometry[1]=t;
  if(grouped)out->indexSpaceGeometry[2]=groups;
  generic_attention::mapped(out->inputTensorAccessPattern[0],0,0,127,128);
  generic_attention::mapped(out->inputTensorAccessPattern[0],1,1,0,1);
  generic_attention::mapped(out->inputTensorAccessPattern[1],0,0,63,0);
  generic_attention::mapped(out->inputTensorAccessPattern[1],1,1,0,1);
  generic_attention::mapped(out->inputTensorAccessPattern[2],0,0,127,128);
  generic_attention::mapped(out->outputTensorAccessPattern[0],0,0,127,128);
  generic_attention::mapped(out->outputTensorAccessPattern[0],1,1,0,1);
  if(grouped) {
    generic_attention::mapped(out->inputTensorAccessPattern[0],2,2,0,1);
    if(row_grouped)generic_attention::mapped(out->inputTensorAccessPattern[1],2,2,0,1);
    generic_attention::mapped(out->inputTensorAccessPattern[2],1,2,0,1);
    generic_attention::mapped(out->outputTensorAccessPattern[0],2,2,0,1);
  }
  out->kernel.paramsNr=0;
  return generic_attention::binary(out,&_binary_scale_rows_cols_bf16_o_start,&_binary_scale_rows_cols_bf16_o_end);
}
}
