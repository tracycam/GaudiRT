// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"
extern "C" unsigned char _binary_compressor_pool_f32_o_start, _binary_compressor_pool_f32_o_end;
extern "C" unsigned char _binary_compressor_index_i32_o_start, _binary_compressor_index_i32_o_end;
namespace generic_compressor {
using namespace tpc_lib_api;
constexpr const char* kPool = "gk_compressor_pool_f32_v1";
constexpr const char* kIndex = "gk_compressor_index_i32_v1";

// kv/score FP32 {W,T}, row scalars I32 {T}, state FP32 {W,ratio,S} read and
// written through aliased tails, pooled BF16 {W,T}. The tail row of an
// incomplete group is written to its state slot; every other row leaves the
// state untouched. `capacity` is the cache rows one slot owns, added to the
// emitted row of a group so `emitted` holds absolute cache rows.
inline GlueCodeReturn instantiate_pool(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 7) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 5) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t p[2];
  if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != sizeof(p))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(p, in->nodeParams.nodeParams, sizeof(p));
  const int32_t ratio = p[0];
  const auto W = in->inputTensors[0].geometry.maxSizes[0];
  const auto T = in->inputTensors[0].geometry.maxSizes[1];
  const auto R = in->inputTensors[5].geometry.maxSizes[1];
  const auto S = in->inputTensors[5].geometry.maxSizes[2];
  using generic_attention::shape;
  using generic_attention::mapped;
  if (!W || W > INT_MAX - 128 || W % 128 || !T || T > INT_MAX - 128 || ratio < 2 || ratio > 64 ||
      p[1] < 0 || !S || S > INT_MAX || R != uint64_t(ratio) ||
      !shape(in->inputTensors[0], DATA_F32, {W, T}) ||
      !shape(in->inputTensors[1], DATA_F32, {W, T}) ||
      !shape(in->inputTensors[2], DATA_I32, {T}) || !shape(in->inputTensors[3], DATA_I32, {T}) ||
      !shape(in->inputTensors[4], DATA_I32, {T}) ||
      !shape(in->inputTensors[5], DATA_F32, {W, R, S}) ||
      !shape(in->inputTensors[6], DATA_F32, {W, R, S}) ||
      !shape(in->outputTensors[0], DATA_F32, {W, R, S}) ||
      !shape(in->outputTensors[1], DATA_F32, {W, R, S}) ||
      !shape(in->outputTensors[2], DATA_BF16, {W, T}) ||
      !shape(in->outputTensors[3], DATA_I32, {T}) || !shape(in->outputTensors[4], DATA_I32, {T}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2;
  out->indexSpaceGeometry[0] = T;
  out->indexSpaceGeometry[1] = 1;
  // Row t reads rows t-ratio+1..t of the pre-pool products, so the whole tensor
  // is a dependency; the state slots are addressed by (slot, sequence).
  for (unsigned i = 0; i < 7; ++i) out->inputTensorAccessPattern[i].allRequired = 1;
  mapped(out->outputTensorAccessPattern[2], 0, 1, W - 1, 0);
  mapped(out->outputTensorAccessPattern[2], 1, 0, 0, 1);
  mapped(out->outputTensorAccessPattern[3], 0, 0, 0, 1);
  mapped(out->outputTensorAccessPattern[4], 0, 0, 0, 1);
  for (unsigned i = 0; i < 2; ++i) {
    auto& state = out->outputTensorAccessPattern[i];
    mapped(state, 0, 1, W - 1, 0);
    mapped(state, 1, 1, R - 1, 0);
    mapped(state, 2, 1, S - 1, 0);
    state.inputsReusability = 1u << (5 + i);
    state.inputReusabilityBinding = 1;
    state.sparseAccess = 1;
  }
  out->kernel.paramsNr = 2;
  std::memcpy(out->kernel.scalarParams, p, sizeof(p));
  return generic_attention::binary(out, &_binary_compressor_pool_f32_o_start,
                                   &_binary_compressor_pool_f32_o_end);
}

// positions I32 {T}, seq_slot I32 {T}, scalar capacity >= 0: emitted[t] =
// seq_slot*capacity + position, -1 for a padding row.
inline GlueCodeReturn instantiate_index(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t capacity;
  if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != sizeof(capacity))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&capacity, in->nodeParams.nodeParams, sizeof(capacity));
  const auto T = in->inputTensors[0].geometry.maxSizes[0];
  using generic_attention::shape;
  using generic_attention::mapped;
  if (capacity < 0 || !T || T > INT_MAX ||
      uint64_t(capacity) * uint64_t(T) > INT_MAX ||
      !shape(in->inputTensors[0], DATA_I32, {T}) ||
      !shape(in->inputTensors[1], DATA_I32, {T}) ||
      !shape(in->outputTensors[0], DATA_I32, {T}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  // One unit per 64 tokens: a unit owns one 256-byte line of both tensors.
  out->indexSpaceRank = 2;
  out->indexSpaceGeometry[0] = (T + 63) / 64;
  out->indexSpaceGeometry[1] = 1;
  mapped(out->inputTensorAccessPattern[0], 0, 0, 63, 64);
  mapped(out->inputTensorAccessPattern[1], 0, 0, 63, 64);
  mapped(out->outputTensorAccessPattern[0], 0, 0, 63, 64);
  out->kernel.paramsNr = 1;
  std::memcpy(out->kernel.scalarParams, &capacity, sizeof(capacity));
  return generic_attention::binary(out, &_binary_compressor_index_i32_o_start,
                                   &_binary_compressor_index_i32_o_end);
}
}  // namespace generic_compressor
