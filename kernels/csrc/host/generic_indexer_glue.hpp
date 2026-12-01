// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"

extern "C" unsigned char _binary_topk_mark_bf16_o_start, _binary_topk_mark_bf16_o_end;
extern "C" unsigned char _binary_topk_emit_i32_o_start, _binary_topk_emit_i32_o_end;
extern "C" unsigned char _binary_indexer_score_bf16_o_start, _binary_indexer_score_bf16_o_end;

namespace generic_indexer {
using namespace tpc_lib_api;
constexpr const char* kMark = "gk_topk_mark_bf16_v1";
constexpr const char* kEmit = "gk_topk_emit_i32_v1";
constexpr const char* kScore = "gk_indexer_score_bf16_v1";

inline GlueCodeReturn score(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto L = in->inputTensors[0].geometry.maxSizes[0];
  const auto H = in->inputTensors[0].geometry.maxSizes[1];
  const auto M = in->inputTensors[0].geometry.maxSizes[2];
  const auto P = (L + 127) & ~127UL;
  using generic_attention::shape;
  if (!L || L > 1048576 || !H || H > INT_MAX || !M || M > INT_MAX ||
      !shape(in->inputTensors[0], DATA_BF16, {L, H, M}) ||
      !shape(in->inputTensors[1], DATA_BF16, {H, M}) ||
      !shape(in->inputTensors[2], DATA_I32, {M}) ||
      !shape(in->outputTensors[0], DATA_BF16, {P, M})) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank=3; out->indexSpaceGeometry[0]=P/128; out->indexSpaceGeometry[1]=M; out->indexSpaceGeometry[2]=1;
  using generic_attention::mapped;
  mapped(out->inputTensorAccessPattern[0],0,0,127,128);
  mapped(out->inputTensorAccessPattern[0],1,2,static_cast<unsigned>(H-1),0);
  mapped(out->inputTensorAccessPattern[0],2,1,0,1);
  mapped(out->inputTensorAccessPattern[1],0,2,static_cast<unsigned>(H-1),0);
  mapped(out->inputTensorAccessPattern[1],1,1,0,1);
  mapped(out->inputTensorAccessPattern[2],0,1,0,1);
  mapped(out->outputTensorAccessPattern[0],0,0,127,128); mapped(out->outputTensorAccessPattern[0],1,1,0,1);
  out->kernel.paramsNr=0;
  return generic_attention::binary(out, &_binary_indexer_score_bf16_o_start, &_binary_indexer_score_bf16_o_end);
}

inline GlueCodeReturn mark(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t k;
  if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != sizeof(k)) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&k, in->nodeParams.nodeParams, sizeof(k));
  const auto L = in->inputTensors[0].geometry.maxSizes[0], M = in->inputTensors[0].geometry.maxSizes[1];
  const auto W = ((L + 2047) / 2048) * 64;
  using generic_attention::shape;
  if (k <= 0 || !L || L > 1048576 || !M || M > INT_MAX ||
      !shape(in->inputTensors[0], DATA_BF16, {L, M}) ||
      !shape(in->inputTensors[1], DATA_I32, {M}) ||
      !shape(in->outputTensors[0], DATA_I32, {W, M}) ||
      !shape(in->outputTensors[1], DATA_I32, {W, M})) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2; out->indexSpaceGeometry[0] = M; out->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  mapped(out->inputTensorAccessPattern[0], 0, 1, L-1, 0);
  mapped(out->inputTensorAccessPattern[0], 1, 0, 0, 1);
  mapped(out->inputTensorAccessPattern[1], 0, 0, 0, 1);
  for (unsigned i = 0; i < 2; ++i) {
    mapped(out->outputTensorAccessPattern[i], 0, 1, W-1, 0);
    mapped(out->outputTensorAccessPattern[i], 1, 0, 0, 1);
  }
  out->kernel.paramsNr = 1; std::memcpy(out->kernel.scalarParams, &k, sizeof(k));
  return generic_attention::binary(out, &_binary_topk_mark_bf16_o_start, &_binary_topk_mark_bf16_o_end);
}

inline GlueCodeReturn emit(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t p[2];
  if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != sizeof(p)) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(p, in->nodeParams.nodeParams, sizeof(p));
  const auto W = in->inputTensors[0].geometry.maxSizes[0], M = in->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (p[0] <= 0 || p[1] < 0 || W > 32768 || !W || !M || M > INT_MAX ||
      static_cast<unsigned long>(p[1]) + W*32 > INT_MAX ||
      !shape(in->inputTensors[0], DATA_I32, {W, M}) ||
      !shape(in->inputTensors[1], DATA_I32, {W, M}) ||
      !shape(in->outputTensors[0], DATA_I32, {static_cast<unsigned long>(p[0]), M})) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2; out->indexSpaceGeometry[0] = M; out->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  for (unsigned i = 0; i < 2; ++i) {
    mapped(out->inputTensorAccessPattern[i], 0, 1, W-1, 0);
    mapped(out->inputTensorAccessPattern[i], 1, 0, 0, 1);
  }
  mapped(out->outputTensorAccessPattern[0], 0, 1, p[0]-1, 0);
  mapped(out->outputTensorAccessPattern[0], 1, 0, 0, 1);
  out->kernel.paramsNr = 2; std::memcpy(out->kernel.scalarParams, p, sizeof(p));
  return generic_attention::binary(out, &_binary_topk_emit_i32_o_start, &_binary_topk_emit_i32_o_end);
}
}
