// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"

extern "C" unsigned char _binary_cache_write_rows_bf16_o_start, _binary_cache_write_rows_bf16_o_end;
extern "C" unsigned char _binary_rope_last64_bf16_o_start, _binary_rope_last64_bf16_o_end;
extern "C" unsigned char _binary_index_rows_i32_o_start, _binary_index_rows_i32_o_end;
extern "C" unsigned char _binary_select_mask_i32_o_start, _binary_select_mask_i32_o_end;
extern "C" unsigned char _binary_topk_emit_base_i32_o_start, _binary_topk_emit_base_i32_o_end;

namespace generic_compressed_attn {
using namespace tpc_lib_api;
constexpr const char* kCacheWrite = "gk_cache_write_rows_bf16_v1";
constexpr const char* kRopeLast64 = "gk_rope_last64_bf16_v1";
constexpr const char* kRows = "gk_index_rows_i32_v1";
constexpr const char* kSelectMask = "gk_select_mask_i32_v1";
constexpr const char* kEmitBase = "gk_topk_emit_base_i32_v1";

// src {W,T} BF16, rows I32 {T}, cache_in/cache {W,C} BF16. Rows with a negative
// index are skipped. The output must keep every row it does not write, so it is
// bound to reuse `cache_in` (the same persistent memory): an output-only sparse
// write is not preserved by the compiler (P-RT-67), which loses the rows written
// by earlier steps.
inline GlueCodeReturn instantiate_cache_write(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto W = in->inputTensors[0].geometry.maxSizes[0];
  const auto T = in->inputTensors[0].geometry.maxSizes[1];
  const auto C = in->outputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  using generic_attention::mapped;
  if (!W || W > INT_MAX - 128 || W % 128 || !T || T > INT_MAX || !C || C > INT_MAX ||
      !shape(in->inputTensors[0], DATA_BF16, {W, T}) ||
      !shape(in->inputTensors[1], DATA_I32, {T}) ||
      !shape(in->inputTensors[2], DATA_BF16, {W, C}) ||
      !shape(in->outputTensors[0], DATA_BF16, {W, C}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2;
  out->indexSpaceGeometry[0] = W / 128;
  out->indexSpaceGeometry[1] = T;
  mapped(out->inputTensorAccessPattern[0], 0, 0, 127, 128);
  mapped(out->inputTensorAccessPattern[0], 1, 1, 0, 1);
  out->inputTensorAccessPattern[1].allRequired = 1;
  for (auto* access : {&out->inputTensorAccessPattern[2], &out->outputTensorAccessPattern[0]}) {
    mapped(*access, 0, 0, 127, 128);
    mapped(*access, 1, 1, C - 1, 0);
  }
  auto& cache = out->outputTensorAccessPattern[0];
  cache.inputsReusability = 1u << 2;
  cache.inputReusabilityBinding = 1;
  cache.sparseAccess = 1;
  out->kernel.paramsNr = 0;
  return generic_attention::binary(out, &_binary_cache_write_rows_bf16_o_start,
                                   &_binary_cache_write_rows_bf16_o_end);
}

// input/output {W,heads,groups,T} BF16, positions I32 {T}, table FP32
// {128,positions}; the last 64 values of each row are rotated.
inline GlueCodeReturn instantiate_rope_last64(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = in->inputTensors[0].geometry;
  const auto W = x.maxSizes[0], h = x.maxSizes[1], g = x.maxSizes[2], t = x.maxSizes[3];
  const auto maxpos = in->inputTensors[2].geometry.maxSizes[1];
  using generic_attention::shape;
  using generic_attention::mapped;
  if (!W || W % 128 || W > INT_MAX - 128 || !h || !g || !t || h > INT_MAX || g > INT_MAX ||
      t > INT_MAX || !maxpos || maxpos > INT_MAX ||
      !shape(in->inputTensors[0], DATA_BF16, {W, h, g, t}) ||
      !shape(in->inputTensors[1], DATA_I32, {t}) ||
      !shape(in->inputTensors[2], DATA_F32, {128, maxpos}) ||
      !shape(in->outputTensors[0], DATA_BF16, {W, h, g, t}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 3;
  out->indexSpaceGeometry[0] = h;
  out->indexSpaceGeometry[1] = t;
  out->indexSpaceGeometry[2] = g;
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = i ? out->outputTensorAccessPattern[0] : out->inputTensorAccessPattern[0];
    mapped(access, 0, 0, W - 1, 0);
    mapped(access, 1, 0, 0, 1);
    mapped(access, 2, 2, 0, 1);
    mapped(access, 3, 1, 0, 1);
  }
  mapped(out->inputTensorAccessPattern[1], 0, 1, 0, 1);
  out->inputTensorAccessPattern[2].allRequired = 1;
  out->kernel.paramsNr = 0;
  return generic_attention::binary(out, &_binary_rope_last64_bf16_o_start,
                                   &_binary_rope_last64_bf16_o_end);
}

// positions I32 {T}, seq_slot I32 {T}; scalars ratio > 0, capacity >= 0 and
// bucket (a multiple of 64). Writes limits I32 {T} (the token's reach, 0 for a
// padding row), base I32 {T} (seq_slot*capacity, 0 for a padding row) and the
// per-token gather rows I32 {bucket,T} of the token's own slot.
inline GlueCodeReturn instantiate_rows(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t p[3];
  if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != sizeof(p))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(p, in->nodeParams.nodeParams, sizeof(p));
  const auto T = in->inputTensors[0].geometry.maxSizes[0];
  const auto bucket = in->outputTensors[2].geometry.maxSizes[0];
  using generic_attention::shape;
  using generic_attention::mapped;
  if (p[0] < 1 || p[0] > 1024 || p[1] < 0 || p[2] <= 0 || p[2] % 64 || p[2] > INT_MAX ||
      !T || T > INT_MAX || uint64_t(p[2]) != bucket ||
      !shape(in->inputTensors[0], DATA_I32, {T}) ||
      !shape(in->inputTensors[1], DATA_I32, {T}) ||
      !shape(in->outputTensors[0], DATA_I32, {T}) ||
      !shape(in->outputTensors[1], DATA_I32, {T}) ||
      !shape(in->outputTensors[2], DATA_I32, {uint64_t(p[2]), T}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2;
  out->indexSpaceGeometry[0] = uint64_t(p[2]) / 64;
  out->indexSpaceGeometry[1] = T;
  mapped(out->inputTensorAccessPattern[0], 0, 1, 0, 1);
  mapped(out->inputTensorAccessPattern[1], 0, 1, 0, 1);
  mapped(out->outputTensorAccessPattern[0], 0, 1, 0, 1);
  mapped(out->outputTensorAccessPattern[1], 0, 1, 0, 1);
  mapped(out->outputTensorAccessPattern[2], 0, 0, 63, 64);
  mapped(out->outputTensorAccessPattern[2], 1, 1, 0, 1);
  out->kernel.paramsNr = 3;
  std::memcpy(out->kernel.scalarParams, p, sizeof(p));
  return generic_attention::binary(out, &_binary_index_rows_i32_o_start,
                                   &_binary_index_rows_i32_o_end);
}

// gt/eq I32 {W,T}, base I32 {T} -> selection I32 {K,T}; K % 64 == 0.
inline GlueCodeReturn instantiate_emit_base(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t p[2];
  if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != sizeof(p))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(p, in->nodeParams.nodeParams, sizeof(p));
  const auto W = in->inputTensors[0].geometry.maxSizes[0], M = in->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  if (p[0] <= 0 || p[1] < 0 || W > 32768 || !W || !M || M > INT_MAX ||
      static_cast<unsigned long>(p[1]) + W*32 > INT_MAX ||
      !shape(in->inputTensors[0], DATA_I32, {W, M}) ||
      !shape(in->inputTensors[1], DATA_I32, {W, M}) ||
      !shape(in->inputTensors[2], DATA_I32, {M}) ||
      !shape(in->outputTensors[0], DATA_I32, {static_cast<unsigned long>(p[0]), M}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2; out->indexSpaceGeometry[0] = M; out->indexSpaceGeometry[1] = 1;
  using generic_attention::mapped;
  for (unsigned i = 0; i < 2; ++i) {
    mapped(out->inputTensorAccessPattern[i], 0, 1, W-1, 0);
    mapped(out->inputTensorAccessPattern[i], 1, 0, 0, 1);
  }
  mapped(out->inputTensorAccessPattern[2], 0, 0, 0, 1);
  mapped(out->outputTensorAccessPattern[0], 0, 1, p[0]-1, 0);
  mapped(out->outputTensorAccessPattern[0], 1, 0, 0, 1);
  out->kernel.paramsNr = 2; std::memcpy(out->kernel.scalarParams, p, sizeof(p));
  return generic_attention::binary(out, &_binary_topk_emit_base_i32_o_start,
                                   &_binary_topk_emit_base_i32_o_end);
}

// selection I32 {K,T} -> gather I32 {K,T}, mask I32 {K,T}; K % 64 == 0.
inline GlueCodeReturn instantiate_select_mask(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if (in->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (in->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (in->nodeParams.nodeParamsSize) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto K = in->inputTensors[0].geometry.maxSizes[0];
  const auto T = in->inputTensors[0].geometry.maxSizes[1];
  using generic_attention::shape;
  using generic_attention::mapped;
  if (!K || K > INT_MAX - 64 || K % 64 || !T || T > INT_MAX ||
      !shape(in->inputTensors[0], DATA_I32, {K, T}) ||
      !shape(in->outputTensors[0], DATA_I32, {K, T}) ||
      !shape(in->outputTensors[1], DATA_I32, {K, T}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank = 2;
  out->indexSpaceGeometry[0] = K / 64;
  out->indexSpaceGeometry[1] = T;
  mapped(out->inputTensorAccessPattern[0], 0, 0, 63, 64);
  mapped(out->inputTensorAccessPattern[0], 1, 1, 0, 1);
  for (unsigned i = 0; i < 2; ++i) {
    mapped(out->outputTensorAccessPattern[i], 0, 0, 63, 64);
    mapped(out->outputTensorAccessPattern[i], 1, 1, 0, 1);
  }
  out->kernel.paramsNr = 0;
  return generic_attention::binary(out, &_binary_select_mask_i32_o_start,
                                   &_binary_select_mask_i32_o_end);
}
}  // namespace generic_compressed_attn
