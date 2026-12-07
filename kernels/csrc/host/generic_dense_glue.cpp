// SPDX-License-Identifier: Apache-2.0
#include <tpc_kernel_lib_interface.h>
#include "generic_attention_glue.hpp"
#include "generic_indexer_glue.hpp"
#include "generic_window_keys_glue.hpp"
#include "generic_sparse_attn_glue.hpp"
#include "generic_fp8_glue.hpp"
#include "generic_hc_glue.hpp"
#include "generic_engram_glue.hpp"
#include "generic_actq_glue.hpp"
#include "generic_attention_proj_glue.hpp"
#include "generic_wpath_rows_glue.hpp"
#include "generic_swiglu_glue.hpp"
#include "generic_compressor_glue.hpp"
#include "generic_compressed_attn_glue.hpp"
#include "generic_packet_glue.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>

using namespace tpc_lib_api;
extern "C" unsigned char _binary_add_bf16_o_start, _binary_add_bf16_o_end;
extern "C" unsigned char _binary_fused_add_rms_norm_bf16_o_start, _binary_fused_add_rms_norm_bf16_o_end;
extern "C" unsigned char _binary_rms_norm_bf16_o_start, _binary_rms_norm_bf16_o_end;
extern "C" unsigned char _binary_silu_and_mul_bf16_o_start, _binary_silu_and_mul_bf16_o_end;
extern "C" unsigned char _binary_rotary_bf16_o_start, _binary_rotary_bf16_o_end;
extern "C" unsigned char _binary_rotary_pos_bf16_o_start, _binary_rotary_pos_bf16_o_end;
extern "C" unsigned char _binary_ewise_unary_bf16_o_start, _binary_ewise_unary_bf16_o_end;
extern "C" unsigned char _binary_ewise_unary_f32_o_start, _binary_ewise_unary_f32_o_end;
extern "C" unsigned char _binary_gelu_and_mul_bf16_o_start, _binary_gelu_and_mul_bf16_o_end;
extern "C" unsigned char _binary_sample_vocab_bf16_o_start, _binary_sample_vocab_bf16_o_end;
extern "C" unsigned char _binary_sample_vocab_f32_o_start, _binary_sample_vocab_f32_o_end;
extern "C" unsigned char _binary_sample_vocab_mark_bf16_o_start, _binary_sample_vocab_mark_bf16_o_end;
extern "C" unsigned char _binary_sample_vocab_mark_f32_o_start, _binary_sample_vocab_mark_f32_o_end;
extern "C" unsigned char _binary_sample_vocab_finish_bf16_o_start, _binary_sample_vocab_finish_bf16_o_end;
extern "C" unsigned char _binary_sample_vocab_finish_f32_o_start, _binary_sample_vocab_finish_f32_o_end;
extern "C" unsigned char _binary_apply_vocab_bitmask_bf16_o_start, _binary_apply_vocab_bitmask_bf16_o_end;
extern "C" unsigned char _binary_apply_vocab_bitmask_f32_o_start, _binary_apply_vocab_bitmask_f32_o_end;
extern "C" unsigned char _binary_rank_sum_bf16_o_start, _binary_rank_sum_bf16_o_end;
extern "C" unsigned char _binary_rank_sum_f32_o_start, _binary_rank_sum_f32_o_end;
extern "C" unsigned char _binary_rank_sum_2d_bf16_o_start, _binary_rank_sum_2d_bf16_o_end;
extern "C" unsigned char _binary_rank_sum_2d_f32_o_start, _binary_rank_sum_2d_f32_o_end;
extern "C" unsigned char _binary_paged_metadata_i32_o_start, _binary_paged_metadata_i32_o_end;
extern "C" unsigned char _binary_token_indices_i32_o_start, _binary_token_indices_i32_o_end;
extern "C" unsigned char _binary_paged_alloc_i32_o_start, _binary_paged_alloc_i32_o_end;
extern "C" unsigned char _binary_paged_free_i32_o_start, _binary_paged_free_i32_o_end;
extern "C" unsigned char _binary_cast_f32_to_bf16_o_start, _binary_cast_f32_to_bf16_o_end;
extern "C" unsigned char _binary_index_put_i64_o_start, _binary_index_put_i64_o_end;
extern "C" unsigned char _binary_argmax_parts_bf16_o_start, _binary_argmax_parts_bf16_o_end;
extern "C" unsigned char _binary_argmax_parts_f32_o_start, _binary_argmax_parts_f32_o_end;
extern "C" unsigned char _binary_argmax_finish_i32_o_start, _binary_argmax_finish_i32_o_end;
extern "C" unsigned char _binary_vocab_lse_parts_f32_o_start, _binary_vocab_lse_parts_f32_o_end;
extern "C" unsigned char _binary_vocab_lse_finish_f32_o_start, _binary_vocab_lse_finish_f32_o_end;
extern "C" unsigned char _binary_moe_router_topk_f32_o_start, _binary_moe_router_topk_f32_o_end;
extern "C" unsigned char _binary_moe_router_topk_bf16_o_start, _binary_moe_router_topk_bf16_o_end;
extern "C" unsigned char _binary_mxfp4_dequant_bf16_o_start, _binary_mxfp4_dequant_bf16_o_end;
extern "C" unsigned char _binary_mxfp4_dequant_3d_lut_fp8_o_start, _binary_mxfp4_dequant_3d_lut_fp8_o_end;
extern "C" unsigned char _binary_mxfp4_col_exp_u8_o_start, _binary_mxfp4_col_exp_u8_o_end;
extern "C" unsigned char _binary_dequant_fp8_g32_bf16_o_start, _binary_dequant_fp8_g32_bf16_o_end;
extern "C" unsigned char _binary_moe_scale_act_quant_fp8_o_start, _binary_moe_scale_act_quant_fp8_o_end;
extern "C" unsigned char _binary_moe_final_acc_scaled_f32_o_start, _binary_moe_final_acc_scaled_f32_o_end;
extern "C" unsigned char _binary_moe_final_acc_scaled_bf16_o_start, _binary_moe_final_acc_scaled_bf16_o_end;
extern "C" unsigned char _binary_rms_norm_gated_bf16_o_start, _binary_rms_norm_gated_bf16_o_end;
extern "C" unsigned char _binary_rms_norm_gated_w32_bf16_o_start, _binary_rms_norm_gated_w32_bf16_o_end;
extern "C" unsigned char _binary_causal_conv1d_update_bf16_o_start, _binary_causal_conv1d_update_bf16_o_end;
extern "C" unsigned char _binary_causal_conv1d_fn_bf16_o_start, _binary_causal_conv1d_fn_bf16_o_end;
extern "C" unsigned char _binary_gdn_recurrent_f32_o_start, _binary_gdn_recurrent_f32_o_end;
extern "C" unsigned char _binary_gdn_recurrent_bf16_o_start, _binary_gdn_recurrent_bf16_o_end;
extern "C" unsigned char _binary_kda_recurrent_f32_o_start, _binary_kda_recurrent_f32_o_end;
extern "C" unsigned char _binary_kda_recurrent_bf16_o_start, _binary_kda_recurrent_bf16_o_end;
extern "C" unsigned char _binary_gdn_wy_prep_o_start, _binary_gdn_wy_prep_o_end;
extern "C" unsigned char _binary_gdn_wy_prep_m_o_start, _binary_gdn_wy_prep_m_o_end;
extern "C" unsigned char _binary_gdn_wy_solve64_o_start, _binary_gdn_wy_solve64_o_end;
extern "C" unsigned char _binary_gdn_wy_scan_f32_o_start, _binary_gdn_wy_scan_f32_o_end;
extern "C" unsigned char _binary_gdn_wy_scan_bf16_o_start, _binary_gdn_wy_scan_bf16_o_end;
extern "C" unsigned char _binary_moe_group_pairs_i32_o_start, _binary_moe_group_pairs_i32_o_end;
extern "C" unsigned char _binary_moe_stream_up_act_bf16_o_start, _binary_moe_stream_up_act_bf16_o_end;
extern "C" unsigned char _binary_moe_stream_up_act_fp8_o_start, _binary_moe_stream_up_act_fp8_o_end;
extern "C" unsigned char _binary_moe_stream_up_act_mxfp4_lut_o_start, _binary_moe_stream_up_act_mxfp4_lut_o_end;
extern "C" unsigned char _binary_moe_stream_down_acc_bf16_o_start, _binary_moe_stream_down_acc_bf16_o_end;
extern "C" unsigned char _binary_moe_stream_down_acc_fp8_o_start, _binary_moe_stream_down_acc_fp8_o_end;
extern "C" unsigned char _binary_moe_stream_down_acc_mxfp4_lut_o_start, _binary_moe_stream_down_acc_mxfp4_lut_o_end;
extern "C" unsigned char _binary_moe_group_acc_bf16_o_start, _binary_moe_group_acc_bf16_o_end;
extern "C" unsigned char _binary_moe_group_acc_f32_o_start, _binary_moe_group_acc_f32_o_end;
extern "C" unsigned char _binary_moe_stripe_prepare_i32_o_start, _binary_moe_stripe_prepare_i32_o_end;
extern "C" unsigned char _binary_moe_tile_plan_i32_o_start, _binary_moe_tile_plan_i32_o_end;
extern "C" unsigned char _binary_moe_build_tables_i32_o_start, _binary_moe_build_tables_i32_o_end;
extern "C" unsigned char _binary_moe_final_acc_bf16_o_start, _binary_moe_final_acc_bf16_o_end;
extern "C" unsigned char _binary_bf16_gather_3d_o_start, _binary_bf16_gather_3d_o_end;
extern "C" unsigned char _binary_fp8_gather_dequant_bf16_o_start, _binary_fp8_gather_dequant_bf16_o_end;
extern "C" unsigned char _binary_mamba_slot_op_f32_o_start, _binary_mamba_slot_op_f32_o_end;
extern "C" unsigned char _binary_mamba_slot_op_bf16_o_start, _binary_mamba_slot_op_bf16_o_end;
extern "C" unsigned char _binary_adaln_modulate_bf16_o_start, _binary_adaln_modulate_bf16_o_end;
extern "C" unsigned char _binary_gated_residual_add_bf16_o_start, _binary_gated_residual_add_bf16_o_end;
extern "C" unsigned char _binary_fp8_row_quant_bf16_o_start, _binary_fp8_row_quant_bf16_o_end;
extern "C" unsigned char _binary_fp8_row_col_scale_bf16_o_start, _binary_fp8_row_col_scale_bf16_o_end;
extern "C" unsigned char _binary_fp8_row_col_scale_bias_bf16_o_start, _binary_fp8_row_col_scale_bias_bf16_o_end;

namespace {
constexpr const char* kAdd = "gk_add_bf16_v1";
constexpr const char* kFusedNorm = "gk_fused_add_rms_norm_bf16_v1";
constexpr const char* kNorm = "gk_rms_norm_bf16_v1";
constexpr const char* kSilu = "gk_silu_and_mul_bf16_v1";
constexpr const char* kRotary = "gk_rotary_bf16_v1";
constexpr const char* kRotaryPos = "gk_rotary_pos_bf16_v1";
constexpr const char* kEwiseUnaryBf16 = "gk_ewise_unary_bf16_v1";
constexpr const char* kEwiseUnaryF32 = "gk_ewise_unary_f32_v1";
constexpr const char* kGeluAndMul = "gk_gelu_and_mul_bf16_v1";
constexpr const char* kSampleVocabBf16 = "gk_sample_vocab_bf16_v1";
constexpr const char* kSampleVocabF32 = "gk_sample_vocab_f32_v1";
constexpr const char* kSampleVocabMarkBf16 = "gk_sample_vocab_mark_bf16_v1";
constexpr const char* kSampleVocabMarkF32 = "gk_sample_vocab_mark_f32_v1";
constexpr const char* kSampleVocabFinishBf16 = "gk_sample_vocab_finish_bf16_v1";
constexpr const char* kSampleVocabFinishF32 = "gk_sample_vocab_finish_f32_v1";
constexpr const char* kApplyVocabBitmaskBf16 = "gk_apply_vocab_bitmask_bf16_v1";
constexpr const char* kApplyVocabBitmaskF32 = "gk_apply_vocab_bitmask_f32_v1";
constexpr const char* kRankSumBf16 = "gk_rank_sum_bf16_v1";
constexpr const char* kRankSumF32 = "gk_rank_sum_f32_v1";
constexpr const char* kRankSum2dBf16 = "gk_rank_sum_2d_bf16_v1";
constexpr const char* kRankSum2dF32 = "gk_rank_sum_2d_f32_v1";
constexpr const char* kPagedMetadata = "gk_paged_metadata_i32_v1";
constexpr const char* kTokenIndices = "gk_token_indices_i32_v1";
constexpr const char* kSchedulerMetadata = "gk_scheduler_metadata_i32_v1";
constexpr const char* kSchedulerTokens = "gk_scheduler_tokens_i32_v1";
constexpr const char* kCastF32ToBf16 = "gk_cast_f32_to_bf16_v1";
constexpr const char* kIndexPutI64 = "gk_index_put_i64_v1";
constexpr const char* kPagedAlloc = "gk_paged_alloc_i32_v1";
constexpr const char* kPagedFree = "gk_paged_free_i32_v1";
constexpr const char* kArgmaxBf16 = "gk_argmax_parts_bf16_v1";
constexpr const char* kArgmaxF32 = "gk_argmax_parts_f32_v1";
constexpr const char* kArgmaxFinish = "gk_argmax_finish_i32_v1";
constexpr const char* kVocabLseParts = "gk_vocab_lse_parts_f32_v1";
constexpr const char* kVocabLseFinish = "gk_vocab_lse_finish_f32_v1";
constexpr const char* kMoeRouterTopkF32 = "gk_moe_router_topk_f32_v2";
constexpr const char* kMoeRouterTopkBf16 = "gk_moe_router_topk_bf16_v2";
constexpr const char* kMxfp4DequantBf16 = "gk_mxfp4_dequant_bf16_v1";
constexpr const char* kMxfp4Dequant3dLutFp8 = "gk_mxfp4_dequant_3d_lut_fp8_v1";
constexpr const char* kMxfp4ColExpU8 = "gk_mxfp4_col_exp_u8_v1";
constexpr const char* kDequantFp8G32Bf16 = "gk_dequant_fp8_g32_bf16_v1";
constexpr const char* kMoeScaleActQuantFp8 = "gk_moe_scale_act_quant_fp8_v1";
constexpr const char* kMoeFinalAccScaledF32 = "gk_moe_final_acc_scaled_f32_v1";
constexpr const char* kMoeFinalAccScaledBf16 = "gk_moe_final_acc_scaled_bf16_v1";
constexpr const char* kFp8RowQuantBf16 = "gk_fp8_row_quant_bf16_v1";
constexpr const char* kFp8RowColScaleBf16 = "gk_fp8_row_col_scale_bf16_v1";
constexpr const char* kFp8RowColScaleBiasBf16 = "gk_fp8_row_col_scale_bias_bf16_v1";
constexpr const char* kRmsNormGatedBf16 = "gk_rms_norm_gated_bf16_v1";
constexpr const char* kRmsNormGatedW32Bf16 = "gk_rms_norm_gated_w32_bf16_v1";
constexpr const char* kCausalConv1dUpdateBf16 = "gk_causal_conv1d_update_bf16_v1";
constexpr const char* kCausalConv1dFnBf16 = "gk_causal_conv1d_fn_bf16_v1";
constexpr const char* kGdnRecurrentF32 = "gk_gdn_recurrent_f32_v1";
constexpr const char* kGdnRecurrentBf16 = "gk_gdn_recurrent_bf16_v1";
constexpr const char* kKdaRecurrentF32 = "gk_kda_recurrent_f32_v1";
constexpr const char* kKdaRecurrentBf16 = "gk_kda_recurrent_bf16_v1";
constexpr const char* kGdnWyPrep = "gk_gdn_wy_prep_v1";
constexpr const char* kGdnWyPrepM = "gk_gdn_wy_prep_m_v1";
constexpr const char* kGdnWySolve64 = "gk_gdn_wy_solve64_v1";
constexpr const char* kGdnWyScanF32 = "gk_gdn_wy_scan_f32_v1";
constexpr const char* kGdnWyScanBf16 = "gk_gdn_wy_scan_bf16_v1";
constexpr const char* kMoeGroupPairsI32 = "gk_moe_group_pairs_i32_v1";
constexpr const char* kMoeStreamUpActBf16 = "gk_moe_stream_up_act_bf16_v1";
constexpr const char* kMoeStreamUpActFp8 = "gk_moe_stream_up_act_fp8_v1";
constexpr const char* kMoeStreamUpActMxfp4Lut = "gk_moe_stream_up_act_mxfp4_lut_v1";
constexpr const char* kMoeStreamDownAccBf16 = "gk_moe_stream_down_acc_bf16_v1";
constexpr const char* kMoeStreamDownAccFp8 = "gk_moe_stream_down_acc_fp8_v1";
constexpr const char* kMoeStreamDownAccMxfp4Lut = "gk_moe_stream_down_acc_mxfp4_lut_v1";
constexpr const char* kMoeGroupAccBf16 = "gk_moe_group_acc_bf16_v1";
constexpr const char* kMoeGroupAccF32 = "gk_moe_group_acc_f32_v1";
constexpr const char* kMoeStripePrepareI32 = "gk_moe_stripe_prepare_i32_v1";
constexpr const char* kMoeTilePlanI32 = "gk_moe_tile_plan_i32_v1";
constexpr const char* kMoeBuildTablesI32 = "gk_moe_build_tables_i32_v1";
constexpr const char* kMoeFinalAccBf16 = "gk_moe_final_acc_bf16_v1";
constexpr const char* kBf16Gather3d = "gk_bf16_gather_3d_v1";
constexpr const char* kFp8GatherDequantBf16 = "gk_fp8_gather_dequant_bf16_v1";
constexpr const char* kMambaSlotOpF32 = "gk_mamba_slot_op_f32_v1";
constexpr const char* kMambaSlotOpBf16 = "gk_mamba_slot_op_bf16_v1";
constexpr const char* kAdalnModulateBf16 = "gk_adaln_modulate_bf16_v1";
constexpr const char* kGatedResidualAddBf16 = "gk_gated_residual_add_bf16_v1";

enum class ArgmaxKind { part_f32, part_bf16, finish_i32 };

template <ArgmaxKind Kind>
GlueCodeReturn instantiate_argmax(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  constexpr bool finish = (Kind == ArgmaxKind::finish_i32);
  if (input->inputTensorNr != (finish ? 3u : 1u)) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != (finish ? 1u : 3u)) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != (finish ? sizeof(int) : 2 * sizeof(int)) ||
      !input->nodeParams.nodeParams) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  int params[2]{};
  std::memcpy(params, input->nodeParams.nodeParams, input->nodeParams.nodeParamsSize);
  const auto& source = input->inputTensors[0].geometry;
  const auto rows = finish ? source.maxSizes[2] : source.maxSizes[1];
  const auto parts = finish ? source.maxSizes[1] : input->outputTensors[0].geometry.maxSizes[1];
  if (!rows || rows > INT_MAX || !parts || parts > 24) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if constexpr (finish) {
    if (params[0] != static_cast<int>(parts) ||
        !generic_attention::shape(input->inputTensors[0], DATA_F32, {64, parts, rows}) ||
        !generic_attention::shape(input->inputTensors[1], DATA_I32, {64, parts, rows}) ||
        !generic_attention::shape(input->inputTensors[2], DATA_I32, {64, parts, rows}) ||
        !generic_attention::shape(input->outputTensors[0], DATA_I32, {1, rows}))
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
    output->indexSpaceRank = 2;
    output->indexSpaceGeometry[0] = rows;
    output->indexSpaceGeometry[1] = 1;
    for (unsigned i = 0; i < 3; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1, 0, 0);
    generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
    output->kernel.paramsNr = 1;
    std::memcpy(output->kernel.scalarParams, params, sizeof(int));
    return generic_attention::binary(output, &_binary_argmax_finish_i32_o_start, &_binary_argmax_finish_i32_o_end);
  } else {
    const auto width = source.maxSizes[0];
    const auto expected_chunk = ((width + 127) / 128 + parts - 1) / parts;
    constexpr auto dtype = (Kind == ArgmaxKind::part_bf16) ? DATA_BF16 : DATA_F32;
    if (!width || width > INT_MAX || params[0] != static_cast<int>(width) ||
        params[1] != static_cast<int>(expected_chunk) ||
        !generic_attention::shape(input->inputTensors[0], dtype, {width, rows}) ||
        !generic_attention::shape(input->outputTensors[0], DATA_F32, {64, parts, rows}) ||
        !generic_attention::shape(input->outputTensors[1], DATA_I32, {64, parts, rows}) ||
        !generic_attention::shape(input->outputTensors[2], DATA_I32, {64, parts, rows}))
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
    output->indexSpaceRank = 3;
    output->indexSpaceGeometry[0] = parts;
    output->indexSpaceGeometry[1] = rows;
    output->indexSpaceGeometry[2] = 1;
    generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(expected_chunk * 128 - 1),
                              static_cast<unsigned>(expected_chunk * 128));
    generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
    for (unsigned i = 0; i < 3; ++i) {
      auto& access = output->outputTensorAccessPattern[i];
      generic_attention::mapped(access, 0, 2, 63, 0);
      generic_attention::mapped(access, 1, 0, 0, 1);
      generic_attention::mapped(access, 2, 1, 0, 1);
    }
    output->kernel.paramsNr = 2;
    std::memcpy(output->kernel.scalarParams, params, 2 * sizeof(int));
    if constexpr (Kind == ArgmaxKind::part_bf16) {
      return generic_attention::binary(output, &_binary_argmax_parts_bf16_o_start,
                                       &_binary_argmax_parts_bf16_o_end);
    } else {
      return generic_attention::binary(output, &_binary_argmax_parts_f32_o_start,
                                       &_binary_argmax_parts_f32_o_end);
    }
  }
}

// Head log-probability, part pass: one vocabulary read per (part, row) writes
// the part's maximum and the sum of exp(x - maximum). The block coverage is the
// argmax parts kernel's (`argmax_parts.h`), so one parts/blocks choice serves
// both and the finish pass sees every column exactly once.
GlueCodeReturn instantiate_vocab_lse_parts(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 2 * sizeof(int) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  int params[2]{};
  std::memcpy(params, input->nodeParams.nodeParams, sizeof(params));
  const auto& source = input->inputTensors[0].geometry;
  if (source.dims != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto rows = source.maxSizes[1];
  const auto parts = input->outputTensors[0].geometry.maxSizes[1];
  const auto width = source.maxSizes[0];
  const auto expected_chunk = ((width + 127) / 128 + parts - 1) / parts;
  if (!rows || rows > INT_MAX || !parts || parts > 24 || !width || width > INT_MAX ||
      params[0] != static_cast<int>(width) || params[1] != static_cast<int>(expected_chunk) ||
      !generic_attention::shape(input->inputTensors[0], DATA_F32, {width, rows}) ||
      !generic_attention::shape(input->outputTensors[0], DATA_F32, {64, parts, rows}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_F32, {64, parts, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = parts;
  output->indexSpaceGeometry[1] = rows;
  output->indexSpaceGeometry[2] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0,
                            static_cast<unsigned>(expected_chunk * 128 - 1),
                            static_cast<unsigned>(expected_chunk * 128));
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = output->outputTensorAccessPattern[i];
    generic_attention::mapped(access, 0, 2, 63, 0);
    generic_attention::mapped(access, 1, 0, 0, 1);
    generic_attention::mapped(access, 2, 1, 0, 1);
  }
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, params, sizeof(params));
  return generic_attention::binary(output, &_binary_vocab_lse_parts_f32_o_start,
                                   &_binary_vocab_lse_parts_f32_o_end);
}

// Head log-probability, finish pass: per row the chosen logit (the argmax value)
// and log(sum(exp(x))) over the vocabulary. Two FP32 scalars per sequence.
GlueCodeReturn instantiate_vocab_lse_finish(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != sizeof(int) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  int parts = 0;
  std::memcpy(&parts, input->nodeParams.nodeParams, sizeof(parts));
  const auto& source = input->inputTensors[0].geometry;
  const auto rows = source.maxSizes[2];
  if (!rows || rows > INT_MAX || parts != static_cast<int>(source.maxSizes[1]) || parts < 1 ||
      parts > 24 || !generic_attention::shape(input->inputTensors[0], DATA_F32, {64, (unsigned)parts, rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {64, (unsigned)parts, rows}) ||
      !generic_attention::shape(input->outputTensors[0], DATA_F32, {1, rows}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_F32, {1, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = rows;
  output->indexSpaceGeometry[1] = 1;
  for (unsigned i = 0; i < 2; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = output->outputTensorAccessPattern[i];
    generic_attention::mapped(access, 0, 1, 0, 0);
    generic_attention::mapped(access, 1, 0, 0, 1);
  }
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &parts, sizeof(parts));
  return generic_attention::binary(output, &_binary_vocab_lse_finish_f32_o_start,
                                   &_binary_vocab_lse_finish_f32_o_end);
}

GlueCodeReturn instantiate_norm(HabanaKernelParams* input, HabanaKernelInstantiation* output, bool fused) {
  const unsigned inputs = fused ? 3 : 2;
  const unsigned outputs = fused ? 2 : 1;
  const unsigned gamma = inputs - 1;
  if (input->inputTensorNr != inputs) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != outputs) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct NormParams {
    float epsilon = 0.0f;
    float weight_offset = 0.0f;
  } params{};
  if (!input->nodeParams.nodeParams ||
      (input->nodeParams.nodeParamsSize != sizeof(float) &&
       input->nodeParams.nodeParamsSize != sizeof(NormParams)))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, input->nodeParams.nodeParamsSize);
  if (!std::isfinite(params.epsilon) || params.epsilon <= 0.0f ||
      !std::isfinite(params.weight_offset))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& shape = input->inputTensors[0].geometry;
  if (shape.dims != 2 || !shape.maxSizes[0] || shape.maxSizes[0] > 8192 ||
      !shape.maxSizes[1] || shape.maxSizes[1] > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i = 0; i < inputs + outputs; ++i) {
    const auto& tensor = i < inputs ? input->inputTensors[i].geometry : input->outputTensors[i - inputs].geometry;
    const auto rank = i == gamma ? 1u : 2u;
    if (tensor.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (tensor.dims != rank || tensor.maxSizes[0] != shape.maxSizes[0] ||
        (rank == 2 && tensor.maxSizes[1] != shape.maxSizes[1]) ||
        tensor.minSizes[0] != tensor.maxSizes[0] ||
        (rank == 2 && tensor.minSizes[1] != tensor.maxSizes[1]))
      return i < inputs ? GLUE_INCOMPATIBLE_INPUT_SIZE : GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = shape.maxSizes[1];
  output->indexSpaceGeometry[1] = 1;
  for (unsigned i = 0; i < inputs + outputs; ++i) {
    auto& access = i < inputs ? output->inputTensorAccessPattern[i] : output->outputTensorAccessPattern[i - inputs];
    access.allRequired = 0;
    access.mapping[0].indexSpaceDim = 1;
    access.mapping[0].a = 0;
    access.mapping[0].start_b = 0;
    access.mapping[0].end_b = shape.maxSizes[0] - 1;
    if (i != gamma) {
      access.mapping[1].indexSpaceDim = 0;
      access.mapping[1].a = 1;
      access.mapping[1].start_b = 0;
      access.mapping[1].end_b = 0;
    }
  }
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  auto* start = fused ? &_binary_fused_add_rms_norm_bf16_o_start : &_binary_rms_norm_bf16_o_start;
  auto* end = fused ? &_binary_fused_add_rms_norm_bf16_o_end : &_binary_rms_norm_bf16_o_end;
  const unsigned size = static_cast<unsigned>(end - start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, start, size);
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_silu(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& source = input->inputTensors[0].geometry;
  const auto& result = input->outputTensors[0].geometry;
  if (source.dataType != DATA_BF16 || result.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if ((source.dims != 2 && source.dims != 3) || !source.maxSizes[0] || source.maxSizes[0] > INT_MAX ||
      source.maxSizes[0] % 2 || !source.maxSizes[1] || source.maxSizes[1] > INT_MAX ||
      source.minSizes[0] != source.maxSizes[0] || source.minSizes[1] != source.maxSizes[1] ||
      (source.dims == 3 && (!source.maxSizes[2] || source.maxSizes[2] > INT_MAX ||
                            source.minSizes[2] != source.maxSizes[2])))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto width = source.maxSizes[0] / 2;
  if (result.dims != source.dims || result.maxSizes[0] != width ||
      result.maxSizes[1] != source.maxSizes[1] ||
      result.minSizes[0] != result.maxSizes[0] || result.minSizes[1] != result.maxSizes[1] ||
      (source.dims == 3 && (result.maxSizes[2] != source.maxSizes[2] ||
                            result.minSizes[2] != result.maxSizes[2])))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  constexpr unsigned kColStep = 512;
  constexpr unsigned kRowTile = 8;
  output->indexSpaceRank = source.dims;
  output->indexSpaceGeometry[0] = (width + kColStep - 1) / kColStep;
  output->indexSpaceGeometry[1] = (source.maxSizes[1] + kRowTile - 1) / kRowTile;
  if (source.dims == 3) output->indexSpaceGeometry[2] = source.maxSizes[2];
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = i ? output->outputTensorAccessPattern[0] : output->inputTensorAccessPattern[0];
    access.allRequired = 0;
    access.mapping[0].indexSpaceDim = 0;
    access.mapping[0].a = kColStep;
    access.mapping[0].start_b = 0;
    access.mapping[0].end_b = (i ? 0 : width) + std::min<unsigned long>(kColStep - 1, width - 1);
    access.mapping[1].indexSpaceDim = 1;
    access.mapping[1].a = kRowTile;
    access.mapping[1].start_b = 0;
    access.mapping[1].end_b = std::min<unsigned long>(kRowTile - 1, source.maxSizes[1] - 1);
    if (source.dims == 3) {
      access.mapping[2].indexSpaceDim = 2;
      access.mapping[2].a = 1;
      access.mapping[2].start_b = 0;
      access.mapping[2].end_b = 0;
    }
  }
  output->kernel.paramsNr = 0;
  const unsigned size = static_cast<unsigned>(&_binary_silu_and_mul_bf16_o_end -
                                               &_binary_silu_and_mul_bf16_o_start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, &_binary_silu_and_mul_bf16_o_start, size);
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_add_bf16(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& shape = input->inputTensors[0].geometry;
  if (shape.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (shape.dims != 2 || !shape.maxSizes[0] || shape.maxSizes[0] > INT_MAX ||
      !shape.maxSizes[1] || shape.maxSizes[1] > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i = 0; i < 3; ++i) {
    const auto& tensor = i < 2 ? input->inputTensors[i].geometry : input->outputTensors[0].geometry;
    if (tensor.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (tensor.dims != 2 || tensor.maxSizes[0] != shape.maxSizes[0] ||
        tensor.maxSizes[1] != shape.maxSizes[1] || tensor.minSizes[0] != tensor.maxSizes[0] ||
        tensor.minSizes[1] != tensor.maxSizes[1])
      return i < 2 ? GLUE_INCOMPATIBLE_INPUT_SIZE : GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (shape.maxSizes[0] + 127) / 128;
  output->indexSpaceGeometry[1] = shape.maxSizes[1];
  for (unsigned i = 0; i < 3; ++i) {
    auto& access = i < 2 ? output->inputTensorAccessPattern[i] : output->outputTensorAccessPattern[0];
    access.allRequired = 0;
    access.mapping[0].indexSpaceDim = 0;
    access.mapping[0].a = 128;
    access.mapping[0].start_b = 0;
    access.mapping[0].end_b = 127;
    access.mapping[1].indexSpaceDim = 1;
    access.mapping[1].a = 1;
    access.mapping[1].start_b = 0;
    access.mapping[1].end_b = 0;
  }
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_add_bf16_o_start, &_binary_add_bf16_o_end);
}

GlueCodeReturn instantiate_rotary(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 5) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params { int32_t head_dim; int32_t rotary_dim; int32_t is_neox; } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.head_dim <= 0 || params.rotary_dim <= 0 || params.rotary_dim > params.head_dim ||
      params.rotary_dim % 2 || (params.is_neox != 0 && params.is_neox != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& query = input->inputTensors[0].geometry;
  const auto& key = input->inputTensors[1].geometry;
  const auto& positions = input->inputTensors[2].geometry;
  const auto& cache = input->inputTensors[3].geometry;
  const auto& metadata = input->inputTensors[4].geometry;
  if (query.dataType != DATA_BF16 || key.dataType != DATA_BF16 || cache.dataType != DATA_BF16 ||
      positions.dataType != DATA_I32 || metadata.dataType != DATA_I32 ||
      input->outputTensors[0].geometry.dataType != DATA_BF16 ||
      input->outputTensors[1].geometry.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  for (const auto* tensor : {&query, &key}) {
    if (tensor->dims != 2 || !tensor->maxSizes[0] || tensor->maxSizes[0] > INT_MAX ||
        tensor->maxSizes[0] % params.head_dim || !tensor->maxSizes[1] || tensor->maxSizes[1] > 8192 ||
        tensor->minSizes[0] != tensor->maxSizes[0] || tensor->minSizes[1] != tensor->maxSizes[1])
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  if (key.maxSizes[1] != query.maxSizes[1] || positions.dims != 1 ||
      positions.maxSizes[0] != query.maxSizes[1] || positions.minSizes[0] != positions.maxSizes[0] ||
      metadata.dims != 1 || metadata.maxSizes[0] != 1 || metadata.minSizes[0] != 1 ||
      cache.dims != 2 || cache.maxSizes[0] != static_cast<unsigned>(params.rotary_dim) ||
      cache.minSizes[0] != cache.maxSizes[0] || !cache.maxSizes[1] || cache.maxSizes[1] > INT_MAX ||
      !cache.minSizes[1] || cache.minSizes[1] > cache.maxSizes[1]) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i = 0; i < 2; ++i) {
    const auto& source = input->inputTensors[i].geometry;
    const auto& result = input->outputTensors[i].geometry;
    if (result.dims != 2 || result.maxSizes[0] != source.maxSizes[0] ||
        result.maxSizes[1] != source.maxSizes[1] || result.minSizes[0] != result.maxSizes[0] ||
        result.minSizes[1] != result.maxSizes[1]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = std::max(query.maxSizes[0], key.maxSizes[0]) / params.head_dim;
  output->indexSpaceGeometry[1] = query.maxSizes[1];
  for (unsigned i = 0; i < 5; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < 2; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  const unsigned size = static_cast<unsigned>(&_binary_rotary_bf16_o_end - &_binary_rotary_bf16_o_start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, &_binary_rotary_bf16_o_start, size);
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_rotary_pos(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params { int32_t head_dim; int32_t rotary_dim; int32_t is_neox; } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.head_dim <= 0 || params.rotary_dim <= 0 || params.rotary_dim > params.head_dim ||
      params.rotary_dim % 2 || (params.is_neox != 0 && params.is_neox != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& query = input->inputTensors[0].geometry;
  const auto& key = input->inputTensors[1].geometry;
  const auto& positions = input->inputTensors[2].geometry;
  const auto& cache = input->inputTensors[3].geometry;
  if (query.dataType != DATA_BF16 || key.dataType != DATA_BF16 || cache.dataType != DATA_BF16 ||
      positions.dataType != DATA_I32 ||
      input->outputTensors[0].geometry.dataType != DATA_BF16 ||
      input->outputTensors[1].geometry.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  for (const auto* tensor : {&query, &key}) {
    if (tensor->dims != 2 || !tensor->maxSizes[0] || tensor->maxSizes[0] > INT_MAX ||
        tensor->maxSizes[0] % params.head_dim || !tensor->maxSizes[1] || tensor->maxSizes[1] > INT_MAX ||
        tensor->minSizes[0] != tensor->maxSizes[0] || tensor->minSizes[1] != tensor->maxSizes[1])
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  if (key.maxSizes[1] != query.maxSizes[1] || positions.dims != 1 ||
      positions.maxSizes[0] != query.maxSizes[1] || positions.minSizes[0] != positions.maxSizes[0] ||
      cache.dims != 2 || cache.maxSizes[0] != static_cast<unsigned>(params.rotary_dim) ||
      cache.minSizes[0] != cache.maxSizes[0] || !cache.maxSizes[1] || cache.maxSizes[1] > INT_MAX ||
      !cache.minSizes[1] || cache.minSizes[1] > cache.maxSizes[1]) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i = 0; i < 2; ++i) {
    const auto& source = input->inputTensors[i].geometry;
    const auto& result = input->outputTensors[i].geometry;
    if (result.dims != 2 || result.maxSizes[0] != source.maxSizes[0] ||
        result.maxSizes[1] != source.maxSizes[1] || result.minSizes[0] != result.maxSizes[0] ||
        result.minSizes[1] != result.maxSizes[1]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  const unsigned long rows = query.maxSizes[1];
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = std::max<unsigned long>(1UL, rows);
  output->indexSpaceGeometry[1] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 1, query.maxSizes[0] - 1, 0);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 0, 0, 1);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 0, 1, key.maxSizes[0] - 1, 0);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 1, 0, 0, 1);
  generic_attention::mapped(output->inputTensorAccessPattern[2], 0, 0, 0, 1);
  output->inputTensorAccessPattern[3].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1, query.maxSizes[0] - 1, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 1, key.maxSizes[0] - 1, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 0, 0, 1);
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_rotary_pos_bf16_o_start,
                                   &_binary_rotary_pos_bf16_o_end);
}

GlueCodeReturn instantiate_ewise_unary(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                       bool is_bf16) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t op_code;
    float alpha;
    float beta;
  } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.op_code < 0 || params.op_code > 11 ||
      std::isnan(params.alpha) || std::isnan(params.beta) ||
      (params.op_code == 6 && (!std::isfinite(params.alpha) || params.alpha == 0.0f)))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto dtype = is_bf16 ? DATA_BF16 : DATA_F32;
  const auto& src = input->inputTensors[0].geometry;
  const auto& dst = input->outputTensors[0].geometry;
  if (src.dataType != dtype || dst.dataType != dtype) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (src.dims != 2 || !src.maxSizes[0] || src.maxSizes[0] > INT_MAX ||
      !src.maxSizes[1] || src.maxSizes[1] > INT_MAX ||
      src.minSizes[0] != src.maxSizes[0] || src.minSizes[1] != src.maxSizes[1])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (dst.dims != 2 || dst.maxSizes[0] != src.maxSizes[0] || dst.maxSizes[1] != src.maxSizes[1] ||
      dst.minSizes[0] != dst.maxSizes[0] || dst.minSizes[1] != dst.maxSizes[1])
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned step = is_bf16 ? 128u : 64u;
  constexpr unsigned kRowTile = 8u;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (src.maxSizes[0] + step - 1) / step;
  output->indexSpaceGeometry[1] = (src.maxSizes[1] + kRowTile - 1) / kRowTile;
  const unsigned c_end = static_cast<unsigned>(std::min<unsigned long>(step - 1, src.maxSizes[0] - 1));
  const unsigned r_end = static_cast<unsigned>(std::min<unsigned long>(kRowTile - 1, src.maxSizes[1] - 1));
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0, c_end, step);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, r_end, kRowTile);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, c_end, step);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, r_end, kRowTile);
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return is_bf16
      ? generic_attention::binary(output, &_binary_ewise_unary_bf16_o_start,
                                  &_binary_ewise_unary_bf16_o_end)
      : generic_attention::binary(output, &_binary_ewise_unary_f32_o_start,
                                  &_binary_ewise_unary_f32_o_end);
}

GlueCodeReturn instantiate_gelu_and_mul(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t approximate = 0;
  if (input->nodeParams.nodeParamsSize == sizeof(approximate)) {
    if (!input->nodeParams.nodeParams) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    std::memcpy(&approximate, input->nodeParams.nodeParams, sizeof(approximate));
    if (approximate != 0 && approximate != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  } else if (input->nodeParams.nodeParamsSize != 0) {
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  }
  const auto& source = input->inputTensors[0].geometry;
  const auto& result = input->outputTensors[0].geometry;
  if (source.dataType != DATA_BF16 || result.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if ((source.dims != 2 && source.dims != 3) || !source.maxSizes[0] || source.maxSizes[0] > INT_MAX ||
      source.maxSizes[0] % 2 || !source.maxSizes[1] || source.maxSizes[1] > INT_MAX ||
      source.minSizes[0] != source.maxSizes[0] || source.minSizes[1] != source.maxSizes[1] ||
      (source.dims == 3 && (!source.maxSizes[2] || source.maxSizes[2] > INT_MAX ||
                            source.minSizes[2] != source.maxSizes[2])))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto width = source.maxSizes[0] / 2;
  if (result.dims != source.dims || result.maxSizes[0] != width ||
      result.maxSizes[1] != source.maxSizes[1] ||
      result.minSizes[0] != result.maxSizes[0] || result.minSizes[1] != result.maxSizes[1] ||
      (source.dims == 3 && (result.maxSizes[2] != source.maxSizes[2] ||
                            result.minSizes[2] != result.maxSizes[2])))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  constexpr unsigned kColStep = 512;
  constexpr unsigned kRowTile = 8;
  output->indexSpaceRank = source.dims;
  output->indexSpaceGeometry[0] = (width + kColStep - 1) / kColStep;
  output->indexSpaceGeometry[1] = (source.maxSizes[1] + kRowTile - 1) / kRowTile;
  if (source.dims == 3) output->indexSpaceGeometry[2] = source.maxSizes[2];
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = i ? output->outputTensorAccessPattern[0] : output->inputTensorAccessPattern[0];
    access.allRequired = 0;
    access.mapping[0].indexSpaceDim = 0;
    access.mapping[0].a = kColStep;
    access.mapping[0].start_b = 0;
    access.mapping[0].end_b = (i ? 0 : width) + std::min<unsigned long>(kColStep - 1, width - 1);
    access.mapping[1].indexSpaceDim = 1;
    access.mapping[1].a = kRowTile;
    access.mapping[1].start_b = 0;
    access.mapping[1].end_b = std::min<unsigned long>(kRowTile - 1, source.maxSizes[1] - 1);
    if (source.dims == 3) {
      access.mapping[2].indexSpaceDim = 2;
      access.mapping[2].a = 1;
      access.mapping[2].start_b = 0;
      access.mapping[2].end_b = 0;
    }
  }
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &approximate, sizeof(approximate));
  return generic_attention::binary(output, &_binary_gelu_and_mul_bf16_o_start,
                                   &_binary_gelu_and_mul_bf16_o_end);
}

GlueCodeReturn instantiate_sample_vocab(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                        bool is_bf16) {
  if (input->inputTensorNr != 6) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t vocab_size;
    int32_t nan_to_neg_inf;
  } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.vocab_size <= 0 || (params.nan_to_neg_inf != 0 && params.nan_to_neg_inf != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& logits = input->inputTensors[0].geometry;
  const auto& out = input->outputTensors[0].geometry;
  const auto logits_type = is_bf16 ? DATA_BF16 : DATA_F32;
  if (logits.dataType != logits_type ||
      input->inputTensors[1].geometry.dataType != DATA_F32 ||
      input->inputTensors[2].geometry.dataType != DATA_F32 ||
      input->inputTensors[3].geometry.dataType != DATA_I32 ||
      input->inputTensors[4].geometry.dataType != DATA_F32 ||
      input->inputTensors[5].geometry.dataType != DATA_I32 ||
      out.dataType != DATA_I32)
    return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (logits.dims != 2 || !logits.maxSizes[0] || logits.maxSizes[0] > INT_MAX ||
      !logits.maxSizes[1] || logits.maxSizes[1] > INT_MAX ||
      logits.minSizes[0] != logits.maxSizes[0] || logits.minSizes[1] != logits.maxSizes[1] ||
      static_cast<unsigned long>(params.vocab_size) > logits.maxSizes[0])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto rows = logits.maxSizes[1];
  for (unsigned i = 1; i <= 4; ++i) {
    if (!generic_attention::shape(input->inputTensors[i],
                                  i == 3 ? DATA_I32 : DATA_F32, {rows}))
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  if (!generic_attention::shape(input->inputTensors[5], DATA_I32, {2, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_I32, {rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = rows;
  for (unsigned i = 0; i < 6; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, 0, 1);
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return is_bf16
      ? generic_attention::binary(output, &_binary_sample_vocab_bf16_o_start,
                                  &_binary_sample_vocab_bf16_o_end)
      : generic_attention::binary(output, &_binary_sample_vocab_f32_o_start,
                                  &_binary_sample_vocab_f32_o_end);
}

GlueCodeReturn instantiate_sample_vocab_mark(HabanaKernelParams* input,
                                             HabanaKernelInstantiation* output,
                                             bool is_bf16) {
  if (input->inputTensorNr != 5) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t vocab_size;
    int32_t nan_to_neg_inf;
    int32_t num_slices;
    int32_t slice_tokens;
  } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.vocab_size <= 0 || (params.nan_to_neg_inf != 0 && params.nan_to_neg_inf != 1) ||
      params.num_slices <= 0 || params.num_slices > 16 ||
      params.slice_tokens <= 0 || (params.slice_tokens % 2048) != 0)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& logits = input->inputTensors[0].geometry;
  const auto logits_type = is_bf16 ? DATA_BF16 : DATA_F32;
  if (logits.dataType != logits_type ||
      input->inputTensors[1].geometry.dataType != DATA_F32 ||
      input->inputTensors[2].geometry.dataType != DATA_F32 ||
      input->inputTensors[3].geometry.dataType != DATA_I32 ||
      input->inputTensors[4].geometry.dataType != DATA_F32 ||
      input->outputTensors[0].geometry.dataType != DATA_I32 ||
      input->outputTensors[1].geometry.dataType != DATA_I32 ||
      input->outputTensors[2].geometry.dataType != DATA_I32)
    return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (logits.dims != 2 || !logits.maxSizes[0] || logits.maxSizes[0] > INT_MAX ||
      !logits.maxSizes[1] || logits.maxSizes[1] > INT_MAX ||
      logits.minSizes[0] != logits.maxSizes[0] || logits.minSizes[1] != logits.maxSizes[1] ||
      static_cast<unsigned long>(params.vocab_size) > logits.maxSizes[0])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto rows = logits.maxSizes[1];
  const auto slices = static_cast<unsigned>(params.num_slices);
  const auto slice_words = static_cast<unsigned>(params.slice_tokens / 32);
  const auto bits_words = slices * slice_words;
  const auto sum_stride = (((static_cast<unsigned>(params.slice_tokens) / 1024u) + 63u) / 64u) * 64u;
  for (unsigned i = 1; i <= 4; ++i) {
    if (!generic_attention::shape(input->inputTensors[i],
                                  i == 3 ? DATA_I32 : DATA_F32, {rows}))
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  if (!generic_attention::shape(input->outputTensors[0], DATA_I32, {64u, slices, rows}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_I32, {bits_words, rows}) ||
      !generic_attention::shape(input->outputTensors[2], DATA_I32, {sum_stride, slices, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = slices;
  output->indexSpaceGeometry[1] = rows;
  output->indexSpaceGeometry[2] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0,
                            static_cast<unsigned>(params.slice_tokens - 1),
                            static_cast<unsigned>(params.slice_tokens));
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
  for (unsigned i = 1; i <= 4; ++i) {
    generic_attention::mapped(output->inputTensorAccessPattern[i], 0, 1, 0, 1);
  }
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 2, 63, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 2, 1, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 0,
                            slice_words - 1, slice_words);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 1, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[2], 0, 2, sum_stride - 1, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[2], 1, 0, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[2], 2, 1, 0, 1);
  output->kernel.paramsNr = 4;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return is_bf16
      ? generic_attention::binary(output, &_binary_sample_vocab_mark_bf16_o_start,
                                  &_binary_sample_vocab_mark_bf16_o_end)
      : generic_attention::binary(output, &_binary_sample_vocab_mark_f32_o_start,
                                  &_binary_sample_vocab_mark_f32_o_end);
}

GlueCodeReturn instantiate_sample_vocab_finish(HabanaKernelParams* input,
                                               HabanaKernelInstantiation* output,
                                               bool is_bf16) {
  if (input->inputTensorNr != 9) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t vocab_size;
    int32_t nan_to_neg_inf;
    int32_t num_slices;
    int32_t slice_tokens;
  } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.vocab_size <= 0 || (params.nan_to_neg_inf != 0 && params.nan_to_neg_inf != 1) ||
      params.num_slices <= 0 || params.num_slices > 16 ||
      params.slice_tokens <= 0 || (params.slice_tokens % 2048) != 0)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& logits = input->inputTensors[0].geometry;
  const auto logits_type = is_bf16 ? DATA_BF16 : DATA_F32;
  if (logits.dataType != logits_type ||
      input->inputTensors[1].geometry.dataType != DATA_F32 ||
      input->inputTensors[2].geometry.dataType != DATA_F32 ||
      input->inputTensors[3].geometry.dataType != DATA_I32 ||
      input->inputTensors[4].geometry.dataType != DATA_F32 ||
      input->inputTensors[5].geometry.dataType != DATA_I32 ||
      input->inputTensors[6].geometry.dataType != DATA_I32 ||
      input->inputTensors[7].geometry.dataType != DATA_I32 ||
      input->inputTensors[8].geometry.dataType != DATA_I32 ||
      input->outputTensors[0].geometry.dataType != DATA_I32)
    return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (logits.dims != 2 || !logits.maxSizes[0] || logits.maxSizes[0] > INT_MAX ||
      !logits.maxSizes[1] || logits.maxSizes[1] > INT_MAX ||
      logits.minSizes[0] != logits.maxSizes[0] || logits.minSizes[1] != logits.maxSizes[1] ||
      static_cast<unsigned long>(params.vocab_size) > logits.maxSizes[0])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto rows = logits.maxSizes[1];
  const auto slices = static_cast<unsigned>(params.num_slices);
  const auto bits_words = slices * static_cast<unsigned>(params.slice_tokens / 32);
  const auto sum_stride = (((static_cast<unsigned>(params.slice_tokens) / 1024u) + 63u) / 64u) * 64u;
  for (unsigned i = 1; i <= 4; ++i) {
    if (!generic_attention::shape(input->inputTensors[i],
                                  i == 3 ? DATA_I32 : DATA_F32, {rows}))
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  if (!generic_attention::shape(input->inputTensors[5], DATA_I32, {2u, rows}) ||
      !generic_attention::shape(input->inputTensors[6], DATA_I32, {64u, slices, rows}) ||
      !generic_attention::shape(input->inputTensors[7], DATA_I32, {bits_words, rows}) ||
      !generic_attention::shape(input->inputTensors[8], DATA_I32, {sum_stride, slices, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_I32, {rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = rows;
  for (unsigned i = 0; i < 9; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, 0, 1);
  output->kernel.paramsNr = 4;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return is_bf16
      ? generic_attention::binary(output, &_binary_sample_vocab_finish_bf16_o_start,
                                  &_binary_sample_vocab_finish_bf16_o_end)
      : generic_attention::binary(output, &_binary_sample_vocab_finish_f32_o_start,
                                  &_binary_sample_vocab_finish_f32_o_end);
}

GlueCodeReturn instantiate_apply_vocab_bitmask(HabanaKernelParams* input,
                                               HabanaKernelInstantiation* output,
                                               bool is_bf16) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t active_cols;
    int32_t mask_tail;
  } params{};
  if (input->nodeParams.nodeParamsSize != sizeof(params) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.active_cols < 0 || (params.mask_tail != 0 && params.mask_tail != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;

  const auto& logits = input->inputTensors[0].geometry;
  const auto& bitmask = input->inputTensors[1].geometry;
  const auto& out = input->outputTensors[0].geometry;
  const auto logits_type = is_bf16 ? DATA_BF16 : DATA_F32;
  if (logits.dataType != logits_type || bitmask.dataType != DATA_I32 || out.dataType != logits_type)
    return GLUE_INCOMPATIBLE_DATA_TYPE;

  if (logits.dims != 2 || !logits.maxSizes[0] || logits.maxSizes[0] > INT_MAX ||
      !logits.maxSizes[1] || logits.maxSizes[1] > INT_MAX ||
      logits.minSizes[0] != logits.maxSizes[0] || logits.minSizes[1] != logits.maxSizes[1])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto vocab_cols = logits.maxSizes[0];
  const auto rows = logits.maxSizes[1];
  if (bitmask.dims != 2 || !bitmask.maxSizes[0] || bitmask.maxSizes[0] > INT_MAX ||
      bitmask.maxSizes[1] != rows || bitmask.minSizes[0] != bitmask.maxSizes[0] ||
      bitmask.minSizes[1] != bitmask.maxSizes[1])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (static_cast<uint64_t>(params.active_cols) > vocab_cols ||
      static_cast<uint64_t>(params.active_cols) > bitmask.maxSizes[0] * 32ULL)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (out.dims != 2 || out.maxSizes[0] != vocab_cols || out.maxSizes[1] != rows ||
      out.minSizes[0] != vocab_cols || out.minSizes[1] != rows)
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;

  const unsigned long step = is_bf16 ? 128UL : 64UL;
  const unsigned long chunks = (vocab_cols + step - 1) / step;
  const unsigned long total = rows * chunks;
  const int32_t nworkers =
      static_cast<int32_t>(std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, total)));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = static_cast<unsigned long>(nworkers);
  output->inputTensorAccessPattern[0].allRequired = 1;
  output->inputTensorAccessPattern[1].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  const int32_t kparams[3] = {params.active_cols, params.mask_tail, nworkers};
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, kparams, sizeof(kparams));
  return is_bf16
      ? generic_attention::binary(output, &_binary_apply_vocab_bitmask_bf16_o_start,
                                  &_binary_apply_vocab_bitmask_bf16_o_end)
      : generic_attention::binary(output, &_binary_apply_vocab_bitmask_f32_o_start,
                                  &_binary_apply_vocab_bitmask_f32_o_end);
}

GlueCodeReturn instantiate_rank_sum(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                    bool is_bf16) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t world_size = 0;
  if (input->nodeParams.nodeParamsSize != sizeof(world_size) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&world_size, input->nodeParams.nodeParams, sizeof(world_size));
  if (world_size < 2 || world_size > 8) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;

  const auto& gathered = input->inputTensors[0].geometry;
  const auto& dst = input->outputTensors[0].geometry;
  const auto expected = is_bf16 ? DATA_BF16 : DATA_F32;
  if (gathered.dataType != expected || dst.dataType != expected) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (dst.dims != 1) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  if (!dst.maxSizes[0] || !dst.minSizes[0] || dst.minSizes[0] > dst.maxSizes[0] ||
      dst.maxSizes[0] > static_cast<uint64_t>(INT_MAX) / static_cast<uint64_t>(world_size))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  if (gathered.dims != 1 ||
      gathered.maxSizes[0] != dst.maxSizes[0] * static_cast<uint64_t>(world_size) ||
      gathered.minSizes[0] != dst.minSizes[0] * static_cast<uint64_t>(world_size))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;

  const unsigned long step = is_bf16 ? 128UL : 64UL;
  const unsigned long max_chunks = (dst.maxSizes[0] + step - 1) / step;
  const int32_t nworkers =
      static_cast<int32_t>(std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, max_chunks)));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = static_cast<unsigned long>(nworkers);
  output->inputTensorAccessPattern[0].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  const int32_t kparams[2] = {world_size, nworkers};
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, kparams, sizeof(kparams));
  return is_bf16
      ? generic_attention::binary(output, &_binary_rank_sum_bf16_o_start, &_binary_rank_sum_bf16_o_end)
      : generic_attention::binary(output, &_binary_rank_sum_f32_o_start, &_binary_rank_sum_f32_o_end);
}

GlueCodeReturn instantiate_rank_sum_2d(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                       bool is_bf16) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t world_size;
    int32_t use_row_count;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.world_size < 2 || params.world_size > 8 ||
      (params.use_row_count != 0 && params.use_row_count != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto dtype = is_bf16 ? DATA_BF16 : DATA_F32;
  const auto& dst = input->outputTensors[0].geometry;
  const auto width = dst.maxSizes[0], out_rows = dst.maxSizes[1];
  const auto w = static_cast<unsigned long>(params.world_size);
  const unsigned long step = is_bf16 ? 128UL : 64UL;
  if (!width || width > INT_MAX || !out_rows || out_rows > static_cast<unsigned long>(INT_MAX) / w)
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto col_chunks = (width + step - 1) / step;
  if (col_chunks > static_cast<unsigned long>(INT_MAX) / out_rows)
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  if (!generic_attention::shape(input->inputTensors[0], dtype, {width, out_rows * w}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_I32, {1}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], dtype, {width, out_rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto total_chunks = out_rows * col_chunks;
  const int32_t nworkers =
      static_cast<int32_t>(std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, total_chunks)));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = static_cast<unsigned>(nworkers);
  output->inputTensorAccessPattern[0].allRequired = 1;
  output->inputTensorAccessPattern[1].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  const int32_t kparams[3] = {params.world_size, params.use_row_count, nworkers};
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, kparams, sizeof(kparams));
  return is_bf16
      ? generic_attention::binary(output, &_binary_rank_sum_2d_bf16_o_start, &_binary_rank_sum_2d_bf16_o_end)
      : generic_attention::binary(output, &_binary_rank_sum_2d_f32_o_start, &_binary_rank_sum_2d_f32_o_end);
}

GlueCodeReturn instantiate_paged_metadata(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                          bool scheduler_owned) {
  if (input->inputTensorNr != 6) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 4) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t slots = 0;
  if (input->nodeParams.nodeParamsSize != sizeof(slots) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&slots, input->nodeParams.nodeParams, sizeof(slots));
  if (slots <= 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  for (unsigned i = 0; i < 10; ++i) {
    const auto& tensor = i < 6 ? input->inputTensors[i].geometry : input->outputTensors[i - 6].geometry;
    if (tensor.dataType != DATA_I32) return GLUE_INCOMPATIBLE_DATA_TYPE;
  }
  const auto& locations = input->inputTensors[0].geometry;
  const auto bucket = locations.maxSizes[1];
  if (locations.dims != 2 || !bucket || bucket > 8192) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i : {0u, 1u, 2u}) {
    const auto& tensor = input->inputTensors[i].geometry;
    if (tensor.dims != 2 || (tensor.maxSizes[0] != 1 && tensor.maxSizes[0] != 2) ||
        tensor.minSizes[0] != tensor.maxSizes[0] || tensor.maxSizes[1] != bucket || tensor.minSizes[1] != bucket)
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  const auto& mapping = input->inputTensors[3].geometry;
  const auto& header = input->inputTensors[4].geometry;
  const auto& info = input->inputTensors[5].geometry;
  if (mapping.dims != 2 || !mapping.maxSizes[0] || mapping.maxSizes[0] > INT_MAX ||
      !mapping.maxSizes[1] || mapping.maxSizes[1] > INT_MAX ||
      mapping.minSizes[0] != mapping.maxSizes[0] || mapping.minSizes[1] != mapping.maxSizes[1] ||
      header.dims != 1 || header.maxSizes[0] != 1 || header.minSizes[0] != 1 ||
      info.dims != 1 || info.maxSizes[0] != 1 + 4 * bucket || info.minSizes[0] != info.maxSizes[0])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i = 0; i < 4; ++i) {
    const auto& result = input->outputTensors[i].geometry;
    if (result.dims != 1 || result.maxSizes[0] != bucket || result.minSizes[0] != bucket)
      return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = bucket;
  for (unsigned i = 0; i < 6; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < 4; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  const int32_t params[] = {slots, scheduler_owned ? 1 : 0};
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, params, sizeof(params));
  const unsigned size = static_cast<unsigned>(&_binary_paged_metadata_i32_o_end - &_binary_paged_metadata_i32_o_start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, &_binary_paged_metadata_i32_o_start, size);
  return GLUE_SUCCESS;
}
GlueCodeReturn instantiate_token_indices(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                         bool scheduler_owned) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t vocabulary = 0;
  if (input->nodeParams.nodeParamsSize != sizeof(vocabulary) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&vocabulary, input->nodeParams.nodeParams, sizeof(vocabulary));
  if (vocabulary <= 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& tokens = input->inputTensors[0].geometry;
  const auto& header = input->inputTensors[1].geometry;
  const auto bucket = tokens.maxSizes[1];
  if (tokens.dataType != DATA_I32 || header.dataType != DATA_I32 || tokens.dims != 2 ||
      (tokens.maxSizes[0] != 1 && tokens.maxSizes[0] != 2) ||
      tokens.minSizes[0] != tokens.maxSizes[0] || !bucket || bucket > 8192 || tokens.minSizes[1] != bucket ||
      header.dims != 1 || header.maxSizes[0] != 1 || header.minSizes[0] != 1)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  for (unsigned i = 0; i < 2; ++i) {
    const auto& result = input->outputTensors[i].geometry;
    if (result.dataType != DATA_I32) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (result.dims != 1 || result.maxSizes[0] != bucket || result.minSizes[0] != bucket)
      return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = bucket;
  for (unsigned i = 0; i < 2; ++i) {
    output->inputTensorAccessPattern[i].allRequired = 1;
    output->outputTensorAccessPattern[i].allRequired = 1;
  }
  const int32_t params[] = {vocabulary, scheduler_owned ? 1 : 0};
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, params, sizeof(params));
  const unsigned size = static_cast<unsigned>(&_binary_token_indices_i32_o_end - &_binary_token_indices_i32_o_start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, &_binary_token_indices_i32_o_start, size);
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_cast_f32_to_bf16(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& source = input->inputTensors[0].geometry;
  const auto& result = input->outputTensors[0].geometry;
  if (source.dataType != DATA_F32 || result.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (source.dims != 2 || !source.maxSizes[0] || source.maxSizes[0] > INT_MAX ||
      !source.maxSizes[1] || source.maxSizes[1] > 8192 ||
      source.minSizes[0] != source.maxSizes[0] || source.minSizes[1] != source.maxSizes[1])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (result.dims != 2 || result.maxSizes[0] != source.maxSizes[0] ||
      result.maxSizes[1] != source.maxSizes[1] || result.minSizes[0] != result.maxSizes[0] ||
      result.minSizes[1] != result.maxSizes[1])
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (source.maxSizes[0] + 127) / 128;
  output->indexSpaceGeometry[1] = source.maxSizes[1];
  for (unsigned i = 0; i < 2; ++i) {
    auto& access = i ? output->outputTensorAccessPattern[0] : output->inputTensorAccessPattern[0];
    access.allRequired = 0;
    access.mapping[0].indexSpaceDim = 0;
    access.mapping[0].a = 128;
    access.mapping[0].start_b = 0;
    access.mapping[0].end_b = 127;
    access.mapping[1].indexSpaceDim = 1;
    access.mapping[1].a = 1;
    access.mapping[1].start_b = 0;
    access.mapping[1].end_b = 0;
  }
  output->kernel.paramsNr = 0;
  const unsigned size = static_cast<unsigned>(&_binary_cast_f32_to_bf16_o_end -
                                               &_binary_cast_f32_to_bf16_o_start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, &_binary_cast_f32_to_bf16_o_start, size);
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_index_put_i64(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0 &&
      (input->nodeParams.nodeParamsSize != sizeof(int32_t) || !input->nodeParams.nodeParams))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& indices = input->inputTensors[0].geometry;
  const auto& values = input->inputTensors[1].geometry;
  const auto& result = input->outputTensors[0].geometry;
  if (indices.dataType != DATA_I32 || values.dataType != DATA_I32 || result.dataType != DATA_I32)
    return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (indices.dims != 1 || !indices.maxSizes[0] || indices.maxSizes[0] > INT_MAX ||
      !indices.minSizes[0] || indices.minSizes[0] > indices.maxSizes[0] ||
      values.dims != 2 || values.maxSizes[0] != 2 || values.minSizes[0] != 2 ||
      values.maxSizes[1] != indices.maxSizes[0] || values.minSizes[1] != indices.minSizes[0])
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (result.dims != 2 || result.maxSizes[0] != 2 || result.minSizes[0] != 2 ||
      !result.maxSizes[1] || result.maxSizes[1] > INT_MAX || result.minSizes[1] != result.maxSizes[1])
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  if (input->nodeParams.nodeParamsSize == sizeof(int32_t)) {
    int32_t slots = 0;
    std::memcpy(&slots, input->nodeParams.nodeParams, sizeof(slots));
    if (slots <= 0 || static_cast<uint64_t>(slots) != result.maxSizes[1])
      return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = 1;
  output->inputTensorAccessPattern[0].allRequired = 1;
  output->inputTensorAccessPattern[1].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  output->kernel.paramsNr = 0;
  const unsigned size = static_cast<unsigned>(&_binary_index_put_i64_o_end - &_binary_index_put_i64_o_start);
  const unsigned capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, &_binary_index_put_i64_o_start, size);
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_paged_slots(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                       bool release) {
  const unsigned inputs = 3, outputs = release ? 2 : 1;
  if (input->inputTensorNr != inputs) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != outputs) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t page_size = 0;
  if (input->nodeParams.nodeParamsSize != sizeof(page_size) || !input->nodeParams.nodeParams)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&page_size, input->nodeParams.nodeParams, sizeof(page_size));
  if (page_size <= 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  for (unsigned i = 0; i < inputs + outputs; ++i) {
    const auto& tensor = i < inputs ? input->inputTensors[i].geometry : input->outputTensors[i - inputs].geometry;
    if (tensor.dataType != DATA_I32) return GLUE_INCOMPATIBLE_DATA_TYPE;
    for (unsigned dim = 0; dim < tensor.dims; ++dim)
      if (!tensor.maxSizes[dim] || tensor.minSizes[dim] != tensor.maxSizes[dim])
        return i < inputs ? GLUE_INCOMPATIBLE_INPUT_SIZE : GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  }
  const auto& slots = input->inputTensors[0].geometry;
  const auto& result = input->outputTensors[0].geometry;
  if (slots.dims != 2 || slots.maxSizes[0] != 2 || result.dims != 2 || result.maxSizes[0] != 2)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (release) {
    const auto& metadata = input->inputTensors[1].geometry;
    const auto& seen_bitset = input->inputTensors[2].geometry;
    const auto& count = input->outputTensors[1].geometry;
    if (slots.maxSizes[1] > INT_MAX || result.maxSizes[1] != slots.maxSizes[1] ||
        metadata.dims != 1 || metadata.maxSizes[0] != 3 ||
        seen_bitset.dims != 1 || !seen_bitset.maxSizes[0] || seen_bitset.maxSizes[0] > INT_MAX ||
        count.dims != 1 || count.maxSizes[0] != 1)
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  } else {
    const auto& pages = input->inputTensors[1].geometry;
    const auto& metadata = input->inputTensors[2].geometry;
    if (slots.maxSizes[1] > INT_MAX || pages.dims != 2 || pages.maxSizes[0] != 2 ||
        pages.maxSizes[1] > INT_MAX || metadata.dims != 2 || metadata.maxSizes[0] != 4 ||
        metadata.maxSizes[1] != slots.maxSizes[1] || result.maxSizes[1] > INT_MAX)
      return GLUE_INCOMPATIBLE_INPUT_SIZE;
  }
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = release ? 1 : slots.maxSizes[1];
  for (unsigned i = 0; i < inputs; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < outputs; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &page_size, sizeof(page_size));
  auto* start = release ? &_binary_paged_free_i32_o_start : &_binary_paged_alloc_i32_o_start;
  auto* end = release ? &_binary_paged_free_i32_o_end : &_binary_paged_alloc_i32_o_end;
  const unsigned size = static_cast<unsigned>(end - start), capacity = output->kernel.elfSize;
  output->kernel.elfSize = size;
  if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
  std::memcpy(output->kernel.kernelElf, start, size);
  return GLUE_SUCCESS;
}
template <bool Flag, GlueCodeReturn (*Fn)(HabanaKernelParams*, HabanaKernelInstantiation*, bool)>
GlueCodeReturn instantiate_with_flag(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  return Fn(input, output, Flag);
}

template <unsigned ExpectedInputs>
GlueCodeReturn infer_rotary(DeviceId, const ShapeInferenceParams* input, ShapeInferenceOutput* output) {
  if (!output || input->inputTensorsNr != ExpectedInputs || input->outputTensorsNr != 2 ||
      !input->inputTensors || !input->inputTensors[0] || !input->inputTensors[1] ||
      !output->outputTensors || !output->outputTensors[0] || !output->outputTensors[1])
    return GLUE_INCOMPATIBLE_INPUT_COUNT;
  output->outputTensors[0]->geometry = input->inputTensors[0]->geometry;
  output->outputTensors[1]->geometry = input->inputTensors[1]->geometry;
  return GLUE_SUCCESS;
}

GlueCodeReturn infer_tile_indices(DeviceId, const ShapeInferenceParams* input,
                                  ShapeInferenceOutput* output) {
  if (!output || input->inputTensorsNr != 4 || input->outputTensorsNr != 1 ||
      !input->inputTensors || !input->inputTensors[2] || !output->outputTensors ||
      !output->outputTensors[0])
    return GLUE_INCOMPATIBLE_INPUT_COUNT;
  auto& shape = output->outputTensors[0]->geometry;
  shape.dims = 2;
  shape.maxSizes[0] = shape.minSizes[0] = 64;
  shape.maxSizes[1] = input->inputTensors[2]->geometry.maxSizes[1];
  shape.minSizes[1] = input->inputTensors[2]->geometry.minSizes[1];
  return GLUE_SUCCESS;
}

GlueCodeReturn infer_index_put_i64(DeviceId, const ShapeInferenceParams* input,
                                   ShapeInferenceOutput* output) {
  if (!output || input->inputTensorsNr != 2 || input->outputTensorsNr != 1 ||
      !input->inputTensors || !output->outputTensors || !output->outputTensors[0])
    return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->nodeParams.nodeParamsSize == 0) return GLUE_SUCCESS;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(int32_t))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  int32_t slots = 0;
  std::memcpy(&slots, input->nodeParams.nodeParams, sizeof(slots));
  if (slots <= 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  auto& out_g = output->outputTensors[0]->geometry;
  out_g.dims = 2;
  out_g.maxSizes[0] = out_g.minSizes[0] = 2;
  out_g.maxSizes[1] = out_g.minSizes[1] = static_cast<uint64_t>(slots);
  return GLUE_SUCCESS;
}

GlueCodeReturn infer_rank_sum(DeviceId, const ShapeInferenceParams* input,
                              ShapeInferenceOutput* output) {
  if (!output || input->inputTensorsNr != 1 || input->outputTensorsNr != 1 ||
      !input->inputTensors || !input->inputTensors[0] ||
      !output->outputTensors || !output->outputTensors[0])
    return GLUE_INCOMPATIBLE_INPUT_COUNT;
  int32_t world_size = 0;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(world_size))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&world_size, input->nodeParams.nodeParams, sizeof(world_size));
  if (world_size < 2 || world_size > 8) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& in_g = input->inputTensors[0]->geometry;
  const auto w = static_cast<uint64_t>(world_size);
  // In ShapeInferenceParams, GC uses maxSizes for whichever shape is being inferred
  // (min, max, or actual), while minSizes is unioned with element strides.
  if (in_g.dims != 1 || in_g.maxSizes[0] < w || in_g.maxSizes[0] % w != 0)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  auto& out_g = output->outputTensors[0]->geometry;
  out_g.dims = 1;
  out_g.maxSizes[0] = in_g.maxSizes[0] / w;
  out_g.minSizes[0] = (in_g.minSizes[0] >= w && in_g.minSizes[0] <= in_g.maxSizes[0])
                          ? (in_g.minSizes[0] / w)
                          : 1;
  return GLUE_SUCCESS;
}

GlueCodeReturn instantiate_moe_router_topk(HabanaKernelParams* input,
                                           HabanaKernelInstantiation* output, bool is_bf16) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t top_k;
    int32_t scoring_mode;
    int32_t renormalize;
    int32_t has_bias;
    float routed_scale;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.top_k <= 0 || params.top_k > 64 ||
      (params.scoring_mode < 0 || params.scoring_mode > 2) ||
      (params.renormalize != 0 && params.renormalize != 1) ||
      (params.has_bias != 0 && params.has_bias != 1) ||
      !std::isfinite(params.routed_scale))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& logits = input->inputTensors[0].geometry;
  const auto experts = logits.maxSizes[0], rows = logits.maxSizes[1];
  const auto k = static_cast<unsigned long>(params.top_k);
  const auto dtype = is_bf16 ? DATA_BF16 : DATA_F32;
  if (!experts || experts > 2048 || !rows || rows > INT_MAX || k > experts ||
      !generic_attention::shape(input->inputTensors[0], dtype, {experts, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!(generic_attention::shape(input->inputTensors[1], DATA_F32, {experts}) ||
        (params.has_bias == 0 && generic_attention::shape(input->inputTensors[1], DATA_F32, {1}))))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_F32, {k, rows}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_I32, {k, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = rows;
  output->indexSpaceGeometry[1] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(experts - 1), 0);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 0, 0, 1);
  output->inputTensorAccessPattern[1].allRequired = 1;
  for (unsigned i = 0; i < 2; ++i) {
    generic_attention::mapped(output->outputTensorAccessPattern[i], 0, 1, static_cast<unsigned>(k - 1), 0);
    generic_attention::mapped(output->outputTensorAccessPattern[i], 1, 0, 0, 1);
  }
  output->kernel.paramsNr = 5;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return is_bf16
      ? generic_attention::binary(output, &_binary_moe_router_topk_bf16_o_start,
                                  &_binary_moe_router_topk_bf16_o_end)
      : generic_attention::binary(output, &_binary_moe_router_topk_f32_o_start,
                                  &_binary_moe_router_topk_f32_o_end);
}

GlueCodeReturn instantiate_mxfp4_dequant(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& packed = input->inputTensors[0].geometry;
  const auto k_half = packed.maxSizes[0], n = packed.maxSizes[1];
  if (k_half < 16 || k_half > INT_MAX / 2 || k_half % 16 != 0 || !n || n > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_U8, {k_half, n}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_U8, {k_half / 16, n}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {k_half * 2, n}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned long k_groups = k_half / 16;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (k_half + 255) / 256;
  output->indexSpaceGeometry[1] = n;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0,
                            static_cast<unsigned>(std::min<unsigned long>(255, k_half - 1)), 256);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 0, 0,
                            static_cast<unsigned>(std::min<unsigned long>(15, k_groups - 1)), 16);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 1, 1, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                            static_cast<unsigned>(std::min<unsigned long>(511, k_half * 2 - 1)), 512);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_mxfp4_dequant_bf16_o_start,
                                   &_binary_mxfp4_dequant_bf16_o_end);
}

GlueCodeReturn instantiate_mxfp4_dequant_3d_lut_fp8(HabanaKernelParams* input,
                                                    HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 5) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t tile_offset;
    int32_t tile_tag;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  const auto& w = input->inputTensors[0].geometry;
  const auto& tex = input->inputTensors[3].geometry;
  const auto& dst = input->outputTensors[0].geometry;
  const auto n = w.maxSizes[0], k_half = w.maxSizes[1], le = w.maxSizes[2];
  const auto cap_pad = tex.maxSizes[0];
  const auto eb = dst.maxSizes[2];
  if (params.tile_offset < 0 || !n || n > INT_MAX || !k_half || k_half > INT_MAX / 2 ||
      k_half % 16 != 0 || !le || le > INT_MAX || !eb || eb > INT_MAX ||
      !cap_pad || cap_pad > INT_MAX || static_cast<unsigned long>(params.tile_offset) + eb > cap_pad ||
      !generic_attention::shape(input->inputTensors[0], DATA_U8, {n, k_half, le}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_U8, {n, k_half / 16, le}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_BF16, {512}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {cap_pad}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_U8, {n, le}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_F8_143, {n, k_half * 2, eb}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned n_end = static_cast<unsigned>(std::min<unsigned long>(255, n - 1));
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = (n + 255) / 256;
  output->indexSpaceGeometry[1] = k_half / 16;
  output->indexSpaceGeometry[2] = eb;
  for (unsigned i = 0; i < 5; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, n_end, 256);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 31, 32);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 2, 2, 0, 1);
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_mxfp4_dequant_3d_lut_fp8_o_start,
                                   &_binary_mxfp4_dequant_3d_lut_fp8_o_end);
}

GlueCodeReturn instantiate_mxfp4_col_exp_u8(HabanaKernelParams* input,
                                            HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& sc = input->inputTensors[0].geometry;
  const auto n = sc.maxSizes[0], k_groups = sc.maxSizes[1], le = sc.maxSizes[2];
  if (!n || n > INT_MAX || !k_groups || k_groups > INT_MAX || !le || le > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_U8, {n, k_groups, le}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_U8, {n, le}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned n_end = static_cast<unsigned>(std::min<unsigned long>(255, n - 1));
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = (n + 255) / 256;
  output->indexSpaceGeometry[1] = le;
  output->inputTensorAccessPattern[0].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, n_end, 256);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_mxfp4_col_exp_u8_o_start,
                                   &_binary_mxfp4_col_exp_u8_o_end);
}

GlueCodeReturn instantiate_dequant_fp8_g32_bf16(HabanaKernelParams* input,
                                                HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& wg = input->inputTensors[0].geometry;
  const auto k = wg.maxSizes[0], n = wg.maxSizes[1];
  if (!k || k > INT_MAX || (k % 32) != 0 || !n || n > INT_MAX || (n % 32) != 0 ||
      !generic_attention::shape(input->inputTensors[0], DATA_U8, {k, n}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->inputTensors[1], DATA_U8, {k / 32, n / 32}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {k, n}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  const bool k_aligned_256 = (k % 256) == 0;
  const bool k_aligned_128 = (k % 128) == 0;
  output->indexSpaceGeometry[0] = k_aligned_256 ? (k / 256) : (k_aligned_128 ? (k / 128) : 1);
  output->indexSpaceGeometry[1] = n / 32;
  if (k_aligned_256) {
    generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0, 255, 256);
    generic_attention::mapped(output->inputTensorAccessPattern[1], 0, 0, 7, 8);
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, 255, 256);
  } else if (k_aligned_128) {
    generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0, 127, 128);
    generic_attention::mapped(output->inputTensorAccessPattern[1], 0, 0, 3, 4);
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, 127, 128);
  } else {
    generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(k - 1), 0);
    generic_attention::mapped(output->inputTensorAccessPattern[1], 0, 0,
                              static_cast<unsigned>(k / 32 - 1), 0);
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(k - 1), 0);
  }
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 31, 32);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 1, 1, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 31, 32);
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_dequant_fp8_g32_bf16_o_start,
                                   &_binary_dequant_fp8_g32_bf16_o_end);
}

GlueCodeReturn instantiate_fp8_row_quant_bf16(HabanaKernelParams* input,
                                              HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  float max_val = 240.0f;
  if (input->nodeParams.nodeParamsSize == sizeof(float)) {
    if (!input->nodeParams.nodeParams) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    std::memcpy(&max_val, input->nodeParams.nodeParams, sizeof(max_val));
    if (!std::isfinite(max_val) || max_val <= 0.0f || max_val > 240.0f)
      return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  } else if (input->nodeParams.nodeParamsSize != 0) {
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  }
  const auto& x = input->inputTensors[0].geometry;
  const auto k = x.maxSizes[0], rows = x.maxSizes[1];
  if (k < 128 || k % 128 != 0 || k > 32768 || !rows || rows > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {k, rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_F8_143, {k, rows}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_F32, {64, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = rows;
  output->indexSpaceGeometry[1] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 1, k - 1, 0);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 0, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1, k - 1, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 1, 63, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 0, 0, 1);
  const float kparams[2] = {max_val, 1.0f / max_val};
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, kparams, sizeof(kparams));
  return generic_attention::binary(output, &_binary_fp8_row_quant_bf16_o_start,
                                   &_binary_fp8_row_quant_bf16_o_end);
}

GlueCodeReturn instantiate_fp8_row_col_scale(HabanaKernelParams* input,
                                             HabanaKernelInstantiation* output,
                                             bool has_bias) {
  if (input->inputTensorNr != (has_bias ? 4u : 3u)) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& y = input->inputTensors[0].geometry;
  const auto width = y.maxSizes[0], rows = y.maxSizes[1];
  if (width < 128 || width % 128 != 0 || width > INT_MAX - 256 ||
      !rows || rows > INT_MAX - 8 ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {64, rows}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_F32, {width}) ||
      (has_bias && !generic_attention::shape(input->inputTensors[3], DATA_F32, {width})))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {width, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  constexpr unsigned kColTile = 256;
  constexpr unsigned kRowTile = 8;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = (width + kColTile - 1) / kColTile;
  output->indexSpaceGeometry[1] = (rows + kRowTile - 1) / kRowTile;
  output->indexSpaceGeometry[2] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0, kColTile - 1, kColTile);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, kRowTile - 1, kRowTile);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 0, 2, 63, 0);
  generic_attention::mapped(output->inputTensorAccessPattern[1], 1, 1, kRowTile - 1, kRowTile);
  generic_attention::mapped(output->inputTensorAccessPattern[2], 0, 0, kColTile - 1, kColTile);
  if (has_bias)
    generic_attention::mapped(output->inputTensorAccessPattern[3], 0, 0, kColTile - 1, kColTile);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, kColTile - 1, kColTile);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, kRowTile - 1, kRowTile);
  output->kernel.paramsNr = 0;
  return has_bias
             ? generic_attention::binary(output, &_binary_fp8_row_col_scale_bias_bf16_o_start,
                                         &_binary_fp8_row_col_scale_bias_bf16_o_end)
             : generic_attention::binary(output, &_binary_fp8_row_col_scale_bf16_o_start,
                                         &_binary_fp8_row_col_scale_bf16_o_end);
}

GlueCodeReturn instantiate_moe_scale_act_quant_fp8(HabanaKernelParams* input,
                                                   HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 7) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t act_mode;
    float clamp_limit;
    int32_t p_cap;
    int32_t tile_offset;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.act_mode < 0 || params.act_mode > 4 ||
      !std::isfinite(params.clamp_limit) || params.clamp_limit < 0.0f ||
      params.p_cap < 1 || (params.p_cap & (params.p_cap - 1)) != 0 ||
      params.tile_offset < 0)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& h13 = input->inputTensors[0].geometry;
  const auto& xrs = input->inputTensors[1].geometry;
  const auto& pidx = input->inputTensors[2].geometry;
  const auto& wce = input->inputTensors[3].geometry;
  const auto& tex = input->inputTensors[4].geometry;
  const auto& sc = input->inputTensors[5].geometry;
  const auto& etb = input->inputTensors[6].geometry;
  const auto two_inter = h13.maxSizes[0], chunk_mme = h13.maxSizes[1];
  const auto num_tokens = xrs.maxSizes[1];
  const auto total_mme = pidx.maxSizes[0];
  const auto local_experts = wce.maxSizes[1];
  const auto cap_pad = tex.maxSizes[0];
  const auto sc_e = sc.maxSizes[0], num_stripes = sc.maxSizes[1];
  const auto etb_e = etb.maxSizes[0];
  const auto p_cap_u = static_cast<unsigned long>(params.p_cap);
  const auto tile_off_u = static_cast<unsigned long>(params.tile_offset);
  if (two_inter < 128 || two_inter % 128 != 0 || two_inter > 32768 ||
      !chunk_mme || chunk_mme > INT_MAX || chunk_mme % p_cap_u != 0 ||
      !num_tokens || num_tokens > INT_MAX || !total_mme || total_mme > INT_MAX ||
      !local_experts || local_experts > INT_MAX || !cap_pad || cap_pad > INT_MAX ||
      sc_e < local_experts || sc_e > INT_MAX || !num_stripes || num_stripes > INT_MAX ||
      etb_e < local_experts + 1 || etb_e > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto inter = two_inter / 2;
  const auto eb = chunk_mme / p_cap_u;
  if (tile_off_u + eb > cap_pad || (tile_off_u + eb) * p_cap_u > total_mme ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {two_inter, chunk_mme}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {64, num_tokens}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_I32, {total_mme}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_U8, {two_inter, local_experts}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_I32, {cap_pad}) ||
      !generic_attention::shape(input->inputTensors[5], DATA_I32, {sc_e, num_stripes}) ||
      !generic_attention::shape(input->inputTensors[6], DATA_I32, {etb_e}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_F8_143, {inter, chunk_mme}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_F32, {64, chunk_mme}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = chunk_mme;
  output->indexSpaceGeometry[1] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 1, two_inter - 1, 0);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 0, 0, 1);
  for (unsigned i = 1; i < 7; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1, inter - 1, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 1, 63, 0);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 0, 0, 1);
  const int32_t p_shift = __builtin_ctz(static_cast<unsigned>(params.p_cap));
  struct KernelParams {
    int32_t act_mode;
    float clamp_limit;
    int32_t p_shift;
    int32_t tile_offset;
  } kparams{params.act_mode, params.clamp_limit, p_shift, params.tile_offset};
  output->kernel.paramsNr = 4;
  std::memcpy(output->kernel.scalarParams, &kparams, sizeof(kparams));
  return generic_attention::binary(output, &_binary_moe_scale_act_quant_fp8_o_start,
                                   &_binary_moe_scale_act_quant_fp8_o_end);
}

GlueCodeReturn instantiate_moe_final_acc_scaled(HabanaKernelParams* input,
                                                HabanaKernelInstantiation* output,
                                                bool is_f32) {
  if (input->inputTensorNr != 6) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t total_mme;
    int32_t p_cap;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.total_mme < 1 || params.p_cap < 1 ||
      (params.p_cap & (params.p_cap - 1)) != 0)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& mo = input->inputTensors[0].geometry;
  const auto& wce = input->inputTensors[2].geometry;
  const auto& tex = input->inputTensors[3].geometry;
  const auto& sr = input->inputTensors[4].geometry;
  const auto hidden = mo.maxSizes[0], mo_rows = mo.maxSizes[1];
  const auto local_experts = wce.maxSizes[1];
  const auto n_tiles = tex.maxSizes[0];
  const auto top_k = sr.maxSizes[0], num_tokens = sr.maxSizes[1];
  const auto total_mme_u = static_cast<unsigned long>(params.total_mme);
  const auto p_cap_u = static_cast<unsigned long>(params.p_cap);
  const auto min_tiles = (total_mme_u + p_cap_u - 1UL) / p_cap_u;
  if (!hidden || hidden > INT_MAX || !mo_rows || mo_rows > INT_MAX || total_mme_u > mo_rows ||
      !local_experts || local_experts > INT_MAX || !n_tiles || n_tiles > INT_MAX ||
      n_tiles < min_tiles || !top_k || top_k > 64 || !num_tokens || num_tokens > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {hidden, mo_rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {64, mo_rows}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_U8, {hidden, local_experts}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {n_tiles}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_I32, {top_k, num_tokens}) ||
      !generic_attention::shape(input->inputTensors[5], DATA_F32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto out_dtype = is_f32 ? DATA_F32 : DATA_BF16;
  if (!generic_attention::shape(input->outputTensors[0], out_dtype, {hidden, num_tokens}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_h256 = (hidden + 255) / 256;
  const unsigned long h_tiles = (num_tokens >= 24UL)
      ? 1UL
      : std::max<unsigned long>(
            1UL, std::min<unsigned long>(n_h256, (24UL + num_tokens - 1UL) / num_tokens));
  const unsigned long h_blocks_per_tile = (n_h256 + h_tiles - 1UL) / h_tiles;
  const unsigned long h_stride = h_blocks_per_tile * 256UL;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = h_tiles;
  output->indexSpaceGeometry[1] = num_tokens;
  for (unsigned i = 0; i < 6; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  if (h_tiles == 1UL) {
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(hidden - 1), 0);
  } else {
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(std::min<unsigned long>(h_stride - 1, hidden - 1)),
                              static_cast<unsigned>(h_stride));
  }
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  struct ScalarParams {
    int32_t total_mme;
    int32_t p_shift;
    int32_t h_blocks_per_tile;
  } sp{params.total_mme,
       __builtin_ctz(static_cast<unsigned>(params.p_cap)),
       static_cast<int32_t>(h_blocks_per_tile)};
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  return is_f32
      ? generic_attention::binary(output, &_binary_moe_final_acc_scaled_f32_o_start,
                                  &_binary_moe_final_acc_scaled_f32_o_end)
      : generic_attention::binary(output, &_binary_moe_final_acc_scaled_bf16_o_start,
                                  &_binary_moe_final_acc_scaled_bf16_o_end);
}

GlueCodeReturn instantiate_bf16_gather_3d(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t tile_offset = -1;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(tile_offset))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&tile_offset, input->nodeParams.nodeParams, sizeof(tile_offset));
  const auto& w = input->inputTensors[0].geometry;
  const auto& tex = input->inputTensors[1].geometry;
  const auto& dst = input->outputTensors[0].geometry;
  const auto width = w.maxSizes[0], rows = w.maxSizes[1], le = w.maxSizes[2];
  const auto cap_pad = tex.maxSizes[0];
  const auto eb = dst.maxSizes[2];
  if (tile_offset < 0 || !width || width > INT_MAX || !rows || rows > INT_MAX ||
      !le || le > INT_MAX || !eb || eb > INT_MAX || !cap_pad || cap_pad > INT_MAX ||
      static_cast<unsigned long>(tile_offset) + eb > cap_pad ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {width, rows, le}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_I32, {cap_pad}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {width, rows, eb}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned w_end = static_cast<unsigned>(std::min<unsigned long>(127, width - 1));
  const unsigned r_end = static_cast<unsigned>(std::min<unsigned long>(63, rows - 1));
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = (width + 127) / 128;
  output->indexSpaceGeometry[1] = (rows + 63) / 64;
  output->indexSpaceGeometry[2] = eb;
  for (unsigned i = 0; i < 2; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, w_end, 128);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, r_end, 64);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 2, 2, 0, 1);
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &tile_offset, sizeof(tile_offset));
  return generic_attention::binary(output, &_binary_bf16_gather_3d_o_start,
                                   &_binary_bf16_gather_3d_o_end);
}

GlueCodeReturn instantiate_fp8_gather_dequant(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t tile_offset = -1;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(tile_offset))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&tile_offset, input->nodeParams.nodeParams, sizeof(tile_offset));
  const auto& w = input->inputTensors[0].geometry;
  const auto& tex = input->inputTensors[2].geometry;
  const auto& dst = input->outputTensors[0].geometry;
  const auto k = w.maxSizes[0], n = w.maxSizes[1], le = w.maxSizes[2];
  const auto cap_pad = tex.maxSizes[0];
  const auto eb = dst.maxSizes[2];
  if (tile_offset < 0 || !k || k > INT_MAX || !n || n > INT_MAX ||
      !le || le > INT_MAX || !eb || eb > INT_MAX || !cap_pad || cap_pad > INT_MAX ||
      static_cast<unsigned long>(tile_offset) + eb > cap_pad ||
      !generic_attention::shape(input->inputTensors[0], DATA_F8_143, {k, n, le}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {(k + 127) / 128, (n + 127) / 128, le}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_I32, {cap_pad}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {k, n, eb}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned k_end = static_cast<unsigned>(std::min<unsigned long>(127, k - 1));
  const unsigned n_end = static_cast<unsigned>(std::min<unsigned long>(127, n - 1));
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = (k + 127) / 128;
  output->indexSpaceGeometry[1] = (n + 127) / 128;
  output->indexSpaceGeometry[2] = eb;
  for (unsigned i = 0; i < 3; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, k_end, 128);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, n_end, 128);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 2, 2, 0, 1);
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &tile_offset, sizeof(tile_offset));
  return generic_attention::binary(output, &_binary_fp8_gather_dequant_bf16_o_start,
                                   &_binary_fp8_gather_dequant_bf16_o_end);
}

GlueCodeReturn instantiate_rms_norm_gated(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                          bool gamma_f32) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    float epsilon;
    int32_t gate_mode;
    int32_t norm_before_gate;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (!std::isfinite(params.epsilon) || params.epsilon <= 0.0f ||
      (params.gate_mode != 0 && params.gate_mode != 1) ||
      (params.norm_before_gate != 0 && params.norm_before_gate != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto d = x.maxSizes[0], rows = x.maxSizes[1];
  if (!d || d > 8192 || !rows || rows > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {d, rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_BF16, {d, rows}) ||
      !generic_attention::shape(input->inputTensors[2], gamma_f32 ? DATA_F32 : DATA_BF16, {d}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {d, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = rows;
  output->indexSpaceGeometry[1] = 1;
  for (unsigned i : {0u, 1u}) {
    generic_attention::mapped(output->inputTensorAccessPattern[i], 0, 1, static_cast<unsigned>(d - 1), 0);
    generic_attention::mapped(output->inputTensorAccessPattern[i], 1, 0, 0, 1);
  }
  generic_attention::mapped(output->inputTensorAccessPattern[2], 0, 1, static_cast<unsigned>(d - 1), 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(d - 1), 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return gamma_f32
      ? generic_attention::binary(output, &_binary_rms_norm_gated_w32_bf16_o_start,
                                  &_binary_rms_norm_gated_w32_bf16_o_end)
      : generic_attention::binary(output, &_binary_rms_norm_gated_bf16_o_start,
                                  &_binary_rms_norm_gated_bf16_o_end);
}

GlueCodeReturn instantiate_causal_conv1d_update(HabanaKernelParams* input,
                                                HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 5) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t has_bias;
    int32_t apply_silu;
    int32_t pad_slot_id;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if ((params.has_bias != 0 && params.has_bias != 1) ||
      (params.apply_silu != 0 && params.apply_silu != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto& w = input->inputTensors[1].geometry;
  const auto& state_in = input->inputTensors[4].geometry;
  const auto d = x.maxSizes[0], b = x.maxSizes[1], width = w.maxSizes[1];
  const auto s_len = state_in.maxSizes[0], num_slots = state_in.maxSizes[2];
  if (!d || d > INT_MAX || !b || b > INT_MAX || !width || width > 10 ||
      !s_len || s_len > INT_MAX || s_len < width - 1 || !num_slots || num_slots > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {d, b}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {d, width}) ||
      !(generic_attention::shape(input->inputTensors[2], DATA_F32, {d}) ||
        (params.has_bias == 0 && generic_attention::shape(input->inputTensors[2], DATA_F32, {1}))) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {b}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_BF16, {s_len, d, num_slots}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {s_len, d, num_slots}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {d, b}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 4;
  output->indexSpaceGeometry[0] = (d + 127) / 128;
  output->indexSpaceGeometry[1] = b;
  output->indexSpaceGeometry[2] = 1;
  output->indexSpaceGeometry[3] = 1;
  const unsigned d_end = static_cast<unsigned>(std::min<unsigned long>(127, d - 1));
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 0, d_end, 128);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 1, 0, 1);
  for (unsigned i = 1; i <= 3; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (auto* access : {&output->inputTensorAccessPattern[4], &output->outputTensorAccessPattern[0]}) {
    generic_attention::mapped(*access, 0, 2, static_cast<unsigned>(s_len - 1), 0);
    generic_attention::mapped(*access, 1, 0, d_end, 128);
    generic_attention::mapped(*access, 2, 3, static_cast<unsigned>(num_slots - 1), 0);
  }
  auto& st_out = output->outputTensorAccessPattern[0];
  st_out.inputsReusability = 1u << 4;
  st_out.inputReusabilityBinding = 1;
  st_out.sparseAccess = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 0, d_end, 128);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 1, 0, 1);
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_causal_conv1d_update_bf16_o_start,
                                   &_binary_causal_conv1d_update_bf16_o_end);
}

GlueCodeReturn instantiate_causal_conv1d_fn(HabanaKernelParams* input,
                                            HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 7) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t batch_size;
    int32_t has_bias;
    int32_t apply_silu;
    int32_t pad_slot_id;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.batch_size <= 0 ||
      (params.has_bias != 0 && params.has_bias != 1) ||
      (params.apply_silu != 0 && params.apply_silu != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto& w = input->inputTensors[1].geometry;
  const auto& cache_idx = input->inputTensors[4].geometry;
  const auto& state_in = input->inputTensors[6].geometry;
  const auto d = x.maxSizes[0], t_len = x.maxSizes[1], width = w.maxSizes[1];
  const auto b_alloc = cache_idx.maxSizes[0];
  const auto s_len = state_in.maxSizes[0], num_slots = state_in.maxSizes[2];
  if (!d || d > INT_MAX || !t_len || t_len > INT_MAX || !width || width > 10 ||
      !b_alloc || b_alloc > INT_MAX || static_cast<unsigned long>(params.batch_size) > b_alloc ||
      !s_len || s_len > INT_MAX || s_len < width - 1 || !num_slots || num_slots > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {d, t_len}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {d, width}) ||
      !(generic_attention::shape(input->inputTensors[2], DATA_F32, {d}) ||
        (params.has_bias == 0 && generic_attention::shape(input->inputTensors[2], DATA_F32, {1}))) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {b_alloc + 1}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_I32, {b_alloc}) ||
      !generic_attention::shape(input->inputTensors[5], DATA_I32, {b_alloc}) ||
      !generic_attention::shape(input->inputTensors[6], DATA_BF16, {s_len, d, num_slots}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {s_len, d, num_slots}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {d, t_len}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_blk = (d + 127) / 128;
  const auto max_chunks = std::max<unsigned long>(
      1UL, (t_len + 127) / 128 + static_cast<unsigned long>(params.batch_size) - 1UL);
  unsigned long target_grid = (n_blk > 12UL && n_blk < 24UL) ? 48UL : 24UL;
  if (t_len >= 1024UL && n_blk < 96UL) target_grid = 96UL;
  const unsigned long num_workers =
      (d % 128 != 0)
          ? 1UL
          : std::max<unsigned long>(
                1UL, std::min<unsigned long>(24UL, std::min<unsigned long>(
                                                       max_chunks, (target_grid + n_blk - 1UL) / n_blk)));
  output->indexSpaceRank = 4;
  output->indexSpaceGeometry[0] = n_blk;
  output->indexSpaceGeometry[1] = num_workers;
  output->indexSpaceGeometry[2] = 1;
  output->indexSpaceGeometry[3] = 1;
  for (unsigned i = 0; i <= 5; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  const unsigned d_end = static_cast<unsigned>(std::min<unsigned long>(127, d - 1));
  for (auto* access : {&output->inputTensorAccessPattern[6], &output->outputTensorAccessPattern[0]}) {
    generic_attention::mapped(*access, 0, 2, static_cast<unsigned>(s_len - 1), 0);
    generic_attention::mapped(*access, 1, 0, d_end, 128);
    generic_attention::mapped(*access, 2, 3, static_cast<unsigned>(num_slots - 1), 0);
  }
  auto& st_out = output->outputTensorAccessPattern[0];
  st_out.inputsReusability = 1u << 6;
  st_out.inputReusabilityBinding = 1;
  st_out.sparseAccess = 1;
  if (num_workers > 1) {
    output->outputTensorAccessPattern[1].allRequired = 1;
  } else {
    generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 0, d_end, 128);
    generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 2, static_cast<unsigned>(t_len - 1), 0);
  }
  const int32_t launch_scalars[5] = {params.batch_size, params.has_bias, params.apply_silu,
                                     params.pad_slot_id, static_cast<int32_t>(num_workers)};
  output->kernel.paramsNr = 5;
  std::memcpy(output->kernel.scalarParams, launch_scalars, sizeof(launch_scalars));
  return generic_attention::binary(output, &_binary_causal_conv1d_fn_bf16_o_start,
                                   &_binary_causal_conv1d_fn_bf16_o_end);
}

template <bool IsKda>
GlueCodeReturn instantiate_gdn_or_kda_recurrent(HabanaKernelParams* input,
                                                HabanaKernelInstantiation* output,
                                                bool state_bf16) {
  if (input->inputTensorNr != 11) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct GdnParams {
    int32_t batch_size;
    int32_t fuse_gating;
    int32_t pad_slot_id;
    float q_scale;
  };
  struct KdaParams {
    int32_t batch_size;
    int32_t fuse_gating;
    int32_t pad_slot_id;
    float q_scale;
    float lower_bound;
  };
  int32_t batch_size = 0, fuse_gating = 0, pad_slot_id = 0;
  float q_scale = 0.0f, lower_bound = 0.0f;
  if constexpr (IsKda) {
    KdaParams kp{};
    if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(kp))
      return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    std::memcpy(&kp, input->nodeParams.nodeParams, sizeof(kp));
    batch_size = kp.batch_size;
    fuse_gating = kp.fuse_gating;
    pad_slot_id = kp.pad_slot_id;
    q_scale = kp.q_scale;
    lower_bound = kp.lower_bound;
    if (!std::isfinite(lower_bound)) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  } else {
    GdnParams gp{};
    if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(gp))
      return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    std::memcpy(&gp, input->nodeParams.nodeParams, sizeof(gp));
    batch_size = gp.batch_size;
    fuse_gating = gp.fuse_gating;
    pad_slot_id = gp.pad_slot_id;
    q_scale = gp.q_scale;
  }
  if (batch_size <= 0 ||
      (fuse_gating != 0 && fuse_gating != 1) ||
      !std::isfinite(q_scale) || q_scale <= 0.0f)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& q = input->inputTensors[0].geometry;
  const auto& v = input->inputTensors[2].geometry;
  const auto& cache_idx = input->inputTensors[8].geometry;
  const auto& ssm_in = input->inputTensors[10].geometry;
  const auto k_dim = q.maxSizes[0], h_dim = q.maxSizes[1], t_len = q.maxSizes[2];
  const auto v_dim = v.maxSizes[0], hv_dim = v.maxSizes[1];
  const auto b_alloc = cache_idx.maxSizes[0], num_slots = ssm_in.maxSizes[3];
  const auto state_dtype = state_bf16 ? DATA_BF16 : DATA_F32;
  const bool ag_ok = IsKda
      ? generic_attention::shape(input->inputTensors[3], DATA_BF16, {k_dim, hv_dim, t_len})
      : generic_attention::shape(input->inputTensors[3], DATA_F32, {hv_dim, t_len});
  const bool dtb_ok = IsKda
      ? (generic_attention::shape(input->inputTensors[6], DATA_F32, {k_dim, hv_dim}) ||
         (fuse_gating == 0 && generic_attention::shape(input->inputTensors[6], DATA_F32, {1})))
      : (generic_attention::shape(input->inputTensors[6], DATA_F32, {hv_dim}) ||
         (fuse_gating == 0 && generic_attention::shape(input->inputTensors[6], DATA_F32, {1})));
  if (!k_dim || k_dim > 128 || !h_dim || h_dim > INT_MAX || !t_len || t_len > INT_MAX ||
      !v_dim || v_dim > INT_MAX || !hv_dim || hv_dim > INT_MAX || hv_dim < h_dim || hv_dim % h_dim != 0 ||
      !b_alloc || b_alloc > INT_MAX || static_cast<unsigned long>(batch_size) > b_alloc ||
      !num_slots || num_slots > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {k_dim, h_dim, t_len}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_BF16, {k_dim, h_dim, t_len}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_BF16, {v_dim, hv_dim, t_len}) ||
      !ag_ok ||
      !generic_attention::shape(input->inputTensors[4], DATA_F32, {hv_dim, t_len}) ||
      !(generic_attention::shape(input->inputTensors[5], DATA_F32, {hv_dim}) ||
        (fuse_gating == 0 && generic_attention::shape(input->inputTensors[5], DATA_F32, {1}))) ||
      !dtb_ok ||
      !generic_attention::shape(input->inputTensors[7], DATA_I32, {b_alloc + 1}) ||
      !generic_attention::shape(input->inputTensors[8], DATA_I32, {b_alloc}) ||
      !generic_attention::shape(input->inputTensors[9], DATA_I32, {b_alloc}) ||
      !generic_attention::shape(input->inputTensors[10], state_dtype, {k_dim, v_dim, hv_dim, num_slots}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], state_dtype, {k_dim, v_dim, hv_dim, num_slots}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {v_dim, hv_dim, t_len}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_vtiles = (v_dim + 127) / 128;
  const auto spatial = n_vtiles * hv_dim;
  const auto b_workers =
      (spatial >= 24) ? 1UL
                      : std::min<unsigned long>(static_cast<unsigned long>(batch_size), 24UL);
  output->indexSpaceRank = 5;
  output->indexSpaceGeometry[0] = n_vtiles;
  output->indexSpaceGeometry[1] = hv_dim;
  output->indexSpaceGeometry[2] = b_workers;
  output->indexSpaceGeometry[3] = 1;
  output->indexSpaceGeometry[4] = 1;
  for (unsigned i = 0; i <= 9; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  const unsigned v_end = static_cast<unsigned>(std::min<unsigned long>(127, v_dim - 1));
  for (auto* access : {&output->inputTensorAccessPattern[10], &output->outputTensorAccessPattern[0]}) {
    generic_attention::mapped(*access, 0, 3, static_cast<unsigned>(k_dim - 1), 0);
    generic_attention::mapped(*access, 1, 0, v_end, 128);
    generic_attention::mapped(*access, 2, 1, 0, 1);
    generic_attention::mapped(*access, 3, 4, static_cast<unsigned>(num_slots - 1), 0);
  }
  auto& st_out = output->outputTensorAccessPattern[0];
  st_out.inputsReusability = 1u << 10;
  st_out.inputReusabilityBinding = 1;
  st_out.sparseAccess = 1;
  if (b_workers > 1) {
    output->outputTensorAccessPattern[1].allRequired = 1;
  } else {
    generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 0, v_end, 128);
    generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 1, 0, 1);
    generic_attention::mapped(output->outputTensorAccessPattern[1], 2, 3, static_cast<unsigned>(t_len - 1), 0);
  }
  if constexpr (IsKda) {
    struct LaunchParams {
      int32_t batch_size;
      int32_t fuse_gating;
      int32_t pad_slot_id;
      float q_scale;
      int32_t b_stride;
      float lower_bound;
    } lp{batch_size, fuse_gating, pad_slot_id, q_scale,
         static_cast<int32_t>(b_workers), lower_bound};
    output->kernel.paramsNr = 6;
    std::memcpy(output->kernel.scalarParams, &lp, sizeof(lp));
    return state_bf16
        ? generic_attention::binary(output, &_binary_kda_recurrent_bf16_o_start,
                                    &_binary_kda_recurrent_bf16_o_end)
        : generic_attention::binary(output, &_binary_kda_recurrent_f32_o_start,
                                    &_binary_kda_recurrent_f32_o_end);
  } else {
    struct LaunchParams {
      int32_t batch_size;
      int32_t fuse_gating;
      int32_t pad_slot_id;
      float q_scale;
      int32_t b_stride;
    } lp{batch_size, fuse_gating, pad_slot_id, q_scale,
         static_cast<int32_t>(b_workers)};
    output->kernel.paramsNr = 5;
    std::memcpy(output->kernel.scalarParams, &lp, sizeof(lp));
    return state_bf16
        ? generic_attention::binary(output, &_binary_gdn_recurrent_bf16_o_start,
                                    &_binary_gdn_recurrent_bf16_o_end)
        : generic_attention::binary(output, &_binary_gdn_recurrent_f32_o_start,
                                    &_binary_gdn_recurrent_f32_o_end);
  }
}

GlueCodeReturn instantiate_gdn_recurrent(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                         bool state_bf16) {
  return instantiate_gdn_or_kda_recurrent<false>(input, output, state_bf16);
}

GlueCodeReturn instantiate_kda_recurrent(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                         bool state_bf16) {
  return instantiate_gdn_or_kda_recurrent<true>(input, output, state_bf16);
}

GlueCodeReturn instantiate_gdn_wy_prep(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 9) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 7) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t batch_size;
    int32_t fuse_gating;
    int32_t pad_slot_id;
    int32_t num_slots;
    float q_scale;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.batch_size <= 0 || params.num_slots <= 0 ||
      (params.fuse_gating != 0 && params.fuse_gating != 1) ||
      !std::isfinite(params.q_scale) || params.q_scale <= 0.0f)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& q = input->inputTensors[0].geometry;
  const auto& v = input->inputTensors[2].geometry;
  const auto& cache_idx = input->inputTensors[8].geometry;
  const auto k_dim = q.maxSizes[0], h_dim = q.maxSizes[1], t_len = q.maxSizes[2];
  const auto v_dim = v.maxSizes[0], hv_dim = v.maxSizes[1];
  const auto b_alloc = cache_idx.maxSizes[0];
  if (!k_dim || k_dim > 128 || !h_dim || h_dim > INT_MAX || !t_len || t_len > INT_MAX ||
      (t_len % 64) != 0 || !v_dim || v_dim > INT_MAX || !hv_dim || hv_dim > INT_MAX ||
      hv_dim < h_dim || hv_dim % h_dim != 0 || !b_alloc || b_alloc > INT_MAX ||
      static_cast<unsigned long>(params.batch_size) > b_alloc)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto n_chunks = t_len / 64;
  if (n_chunks > static_cast<unsigned long>(INT_MAX) / hv_dim)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto b_c = n_chunks * hv_dim;
  if (!generic_attention::shape(input->inputTensors[0], DATA_BF16, {k_dim, h_dim, t_len}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_BF16, {k_dim, h_dim, t_len}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_BF16, {v_dim, hv_dim, t_len}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_F32, {hv_dim, t_len}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_F32, {hv_dim, t_len}) ||
      !(generic_attention::shape(input->inputTensors[5], DATA_F32, {hv_dim}) ||
        (params.fuse_gating == 0 && generic_attention::shape(input->inputTensors[5], DATA_F32, {1}))) ||
      !(generic_attention::shape(input->inputTensors[6], DATA_F32, {hv_dim}) ||
        (params.fuse_gating == 0 && generic_attention::shape(input->inputTensors[6], DATA_F32, {1}))) ||
      !generic_attention::shape(input->inputTensors[7], DATA_I32, {b_alloc + 1}) ||
      !generic_attention::shape(input->inputTensors[8], DATA_I32, {b_alloc}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[2], DATA_BF16, {v_dim, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[3], DATA_F32, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[4], DATA_F32, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[5], DATA_F32, {64, 4, b_c}) ||
      !generic_attention::shape(input->outputTensors[6], DATA_I32, {64, 2, b_c}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = n_chunks;
  output->indexSpaceGeometry[1] = hv_dim;
  for (unsigned i = 0; i < 9; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < 7; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  output->kernel.paramsNr = 5;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_gdn_wy_prep_o_start, &_binary_gdn_wy_prep_o_end);
}

GlueCodeReturn instantiate_gdn_wy_prep_m(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto b_c = input->inputTensors[0].geometry.maxSizes[2];
  if (!b_c || b_c > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_F32, {64, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {64, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_F32, {64, 4, b_c}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {64, 2, b_c}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_F32, {64, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {64, 64, b_c}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = b_c;
  output->indexSpaceGeometry[1] = 1;
  output->indexSpaceGeometry[2] = 1;
  for (unsigned i = 0; i < 4; ++i) {
    generic_attention::mapped(output->inputTensorAccessPattern[i], 0, 1, 63, 0);
    generic_attention::mapped(output->inputTensorAccessPattern[i], 1, 2, (i < 2) ? 63u : ((i == 2) ? 3u : 1u), 0);
    generic_attention::mapped(output->inputTensorAccessPattern[i], 2, 0, 0, 1);
  }
  for (unsigned i = 0; i < 2; ++i) {
    generic_attention::mapped(output->outputTensorAccessPattern[i], 0, 1, 63, 0);
    generic_attention::mapped(output->outputTensorAccessPattern[i], 1, 2, 63, 0);
    generic_attention::mapped(output->outputTensorAccessPattern[i], 2, 0, 0, 1);
  }
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_gdn_wy_prep_m_o_start, &_binary_gdn_wy_prep_m_o_end);
}

GlueCodeReturn instantiate_gdn_wy_solve64(HabanaKernelParams* input, HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto b_c = input->inputTensors[0].geometry.maxSizes[2];
  if (!b_c || b_c > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_F32, {64, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {64, 4, b_c}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_I32, {64, 2, b_c}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {64, 64, b_c}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {64, 64, b_c}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = b_c;
  output->indexSpaceGeometry[1] = 1;
  output->indexSpaceGeometry[2] = 1;
  for (unsigned i = 0; i < 3; ++i) {
    generic_attention::mapped(output->inputTensorAccessPattern[i], 0, 1, 63, 0);
    generic_attention::mapped(output->inputTensorAccessPattern[i], 1, 2, (i == 0) ? 63u : ((i == 1) ? 3u : 1u), 0);
    generic_attention::mapped(output->inputTensorAccessPattern[i], 2, 0, 0, 1);
  }
  for (unsigned i = 0; i < 2; ++i) {
    generic_attention::mapped(output->outputTensorAccessPattern[i], 0, 1, 63, 0);
    generic_attention::mapped(output->outputTensorAccessPattern[i], 1, 2, 63, 0);
    generic_attention::mapped(output->outputTensorAccessPattern[i], 2, 0, 0, 1);
  }
  output->kernel.paramsNr = 0;
  return generic_attention::binary(output, &_binary_gdn_wy_solve64_o_start, &_binary_gdn_wy_solve64_o_end);
}

GlueCodeReturn instantiate_gdn_wy_scan(HabanaKernelParams* input, HabanaKernelInstantiation* output,
                                       bool state_bf16) {
  if (input->inputTensorNr != 10) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t batch_size;
    int32_t pad_slot_id;
    int32_t n_chunks;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.batch_size <= 0 || params.n_chunks <= 0)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& q_eff = input->inputTensors[0].geometry;
  const auto& cache_idx = input->inputTensors[7].geometry;
  const auto& ssm_in = input->inputTensors[9].geometry;
  const auto& out_g = input->outputTensors[1].geometry;
  const auto k_dim = q_eff.maxSizes[0];
  const auto v_dim = out_g.maxSizes[0], hv_dim = out_g.maxSizes[1], t_len = out_g.maxSizes[2];
  const auto b_alloc = cache_idx.maxSizes[0], num_slots = ssm_in.maxSizes[3];
  const auto n_chunks = static_cast<unsigned long>(params.n_chunks);
  const auto n_vtiles = (v_dim + 7) / 8;
  const auto state_dtype = state_bf16 ? DATA_BF16 : DATA_F32;
  if (!k_dim || k_dim > 128 ||
      !v_dim || v_dim > INT_MAX || !hv_dim || hv_dim > INT_MAX ||
      !b_alloc || b_alloc > INT_MAX || static_cast<unsigned long>(params.batch_size) > b_alloc ||
      !num_slots || num_slots > INT_MAX || t_len != n_chunks * 64 ||
      n_chunks > static_cast<unsigned long>(INT_MAX) / hv_dim)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto b_c = n_chunks * hv_dim;
  if (!generic_attention::shape(input->inputTensors[0], DATA_F32, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_F32, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_F32, {k_dim, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_F32, {v_dim, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_F32, {v_dim, 64, b_c}) ||
      !generic_attention::shape(input->inputTensors[5], DATA_F32, {64, 4, b_c}) ||
      !generic_attention::shape(input->inputTensors[6], DATA_I32, {b_alloc + 1}) ||
      !generic_attention::shape(input->inputTensors[7], DATA_I32, {b_alloc}) ||
      !generic_attention::shape(input->inputTensors[8], DATA_I32, {b_alloc}) ||
      !generic_attention::shape(input->inputTensors[9], state_dtype, {k_dim, v_dim, hv_dim, num_slots}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], state_dtype, {k_dim, v_dim, hv_dim, num_slots}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_BF16, {v_dim, hv_dim, t_len}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 5;
  output->indexSpaceGeometry[0] = n_vtiles;
  output->indexSpaceGeometry[1] = hv_dim;
  output->indexSpaceGeometry[2] = 1;
  output->indexSpaceGeometry[3] = 1;
  output->indexSpaceGeometry[4] = 1;
  for (unsigned i = 0; i <= 8; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  const unsigned v_end = static_cast<unsigned>(std::min<unsigned long>(7, v_dim - 1));
  for (auto* access : {&output->inputTensorAccessPattern[9], &output->outputTensorAccessPattern[0]}) {
    generic_attention::mapped(*access, 0, 3, static_cast<unsigned>(k_dim - 1), 0);
    generic_attention::mapped(*access, 1, 0, v_end, 8);
    generic_attention::mapped(*access, 2, 1, 0, 1);
    generic_attention::mapped(*access, 3, 4, static_cast<unsigned>(num_slots - 1), 0);
  }
  auto& st_out = output->outputTensorAccessPattern[0];
  st_out.inputsReusability = 1u << 9;
  st_out.inputReusabilityBinding = 1;
  st_out.sparseAccess = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[1], 0, 0, v_end, 8);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 1, 1, 0, 1);
  generic_attention::mapped(output->outputTensorAccessPattern[1], 2, 3, static_cast<unsigned>(t_len - 1), 0);
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return state_bf16
      ? generic_attention::binary(output, &_binary_gdn_wy_scan_bf16_o_start,
                                  &_binary_gdn_wy_scan_bf16_o_end)
      : generic_attention::binary(output, &_binary_gdn_wy_scan_f32_o_start,
                                  &_binary_gdn_wy_scan_f32_o_end);
}

enum class MoeQuantMode : int32_t { bf16 = 0, fp8 = 1 };

// Canonical MoE weight contract: PyTorch [E, K, N] -> Synapse {out_dim, in_dim, local_experts}.
bool validate_moe_stream_weight_and_scale(const Tensor& w, const Tensor& w_scale, MoeQuantMode qm,
                                          unsigned long in_dim, unsigned long out_dim,
                                          unsigned long local_experts) {
  if (!in_dim || in_dim > INT_MAX || !out_dim || out_dim > INT_MAX ||
      !local_experts || local_experts > INT_MAX)
    return false;
  if (qm == MoeQuantMode::bf16) {
    return generic_attention::shape(w, DATA_BF16, {out_dim, in_dim, local_experts}) &&
           generic_attention::shape(w_scale, DATA_F32, {1});
  }
  return generic_attention::shape(w, DATA_F8_143, {out_dim, in_dim, local_experts}) &&
         generic_attention::shape(w_scale, DATA_F32,
                                  {(out_dim + 127) / 128, (in_dim + 127) / 128, local_experts});
}

GlueCodeReturn instantiate_moe_group_pairs(HabanaKernelParams* input,
                                           HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  const unsigned psz = input->nodeParams.nodeParamsSize;
  if (!input->nodeParams.nodeParams || (psz != 8 && psz != 12))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  struct Params {
    int32_t local_begin;
    int32_t local_experts;
    int32_t max_cnt;
  } params{0, 0, 4};
  std::memcpy(&params, input->nodeParams.nodeParams, psz);
  const int32_t layout_mode = (psz == 12) ? 1 : 0;
  if (params.local_begin < 0 || params.local_experts < 1 || params.local_experts > 4096 ||
      params.max_cnt < 1 || params.max_cnt > 16)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& topk_ids = input->inputTensors[0].geometry;
  const auto& scratch = input->outputTensors[0].geometry;
  const auto& group_meta = input->outputTensors[1].geometry;
  const auto top_k = topk_ids.maxSizes[0], num_tokens = topk_ids.maxSizes[1];
  if (!top_k || top_k > 64 || !num_tokens || num_tokens > INT_MAX ||
      top_k > static_cast<unsigned long>(INT_MAX - params.local_experts) / (3UL * num_tokens) ||
      !generic_attention::shape(input->inputTensors[0], DATA_I32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto max_pairs = top_k * num_tokens;
  const auto min_scratch = static_cast<unsigned long>(params.local_experts) + 3UL * max_pairs;
  const auto scratch_len = scratch.maxSizes[0];
  const auto max_groups = group_meta.maxSizes[1];
  const bool bad_groups = layout_mode
      ? (!max_groups || max_groups > INT_MAX)
      : (max_groups < max_pairs || max_groups > static_cast<unsigned long>(INT_MAX) / 4UL);
  if (scratch_len < min_scratch || scratch_len > INT_MAX || bad_groups ||
      !generic_attention::shape(input->outputTensors[0], DATA_I32, {scratch_len}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_I32, {64, max_groups}) ||
      !generic_attention::shape(input->outputTensors[2], DATA_I32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = 1;
  output->inputTensorAccessPattern[0].allRequired = 1;
  for (unsigned i = 0; i < 3; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  struct ScalarParams {
    int32_t local_begin;
    int32_t local_experts;
    int32_t max_cnt;
    int32_t layout_mode;
  } sp{params.local_begin, params.local_experts, params.max_cnt, layout_mode};
  output->kernel.paramsNr = 4;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  return generic_attention::binary(output, &_binary_moe_group_pairs_i32_o_start,
                                   &_binary_moe_group_pairs_i32_o_end);
}

template <MoeQuantMode QMode>
GlueCodeReturn instantiate_moe_stream_up_act(HabanaKernelParams* input,
                                             HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t act_mode = -1;
  float clamp_limit = 0.0f;
  struct StreamUpParams {
    int32_t act_mode;
    float clamp_limit;
  };
  if (!input->nodeParams.nodeParams) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  if (input->nodeParams.nodeParamsSize == sizeof(act_mode)) {
    std::memcpy(&act_mode, input->nodeParams.nodeParams, sizeof(act_mode));
  } else if (input->nodeParams.nodeParamsSize == sizeof(StreamUpParams)) {
    StreamUpParams p{};
    std::memcpy(&p, input->nodeParams.nodeParams, sizeof(p));
    act_mode = p.act_mode;
    clamp_limit = p.clamp_limit;
  } else {
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  }
  if (act_mode < 0 || act_mode > 4 || !std::isfinite(clamp_limit) || clamp_limit < 0.0f)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto& w13 = input->inputTensors[1].geometry;
  const auto& group_meta = input->inputTensors[3].geometry;
  const auto& inter_act = input->outputTensors[0].geometry;
  const auto hidden = x.maxSizes[0], num_tokens = x.maxSizes[1];
  const auto two_inter = w13.maxSizes[0], local_experts = w13.maxSizes[2];
  const auto max_groups = group_meta.maxSizes[1];
  if (!hidden || hidden > 16384 || !num_tokens || num_tokens > INT_MAX ||
      two_inter < 2 || two_inter % 2 != 0 || two_inter > INT_MAX ||
      !local_experts || local_experts > INT_MAX ||
      !max_groups || max_groups > static_cast<unsigned long>(INT_MAX) / 4UL)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto inter = two_inter / 2;
  const auto pair_rows = max_groups * 4UL;
  if (!generic_attention::shape(input->inputTensors[0], DATA_F32, {hidden, num_tokens}) ||
      !validate_moe_stream_weight_and_scale(input->inputTensors[1], input->inputTensors[2], QMode,
                                            hidden, two_inter, local_experts) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {64, max_groups}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto i_pad = inter_act.maxSizes[0];
  const auto min_ipad = ((inter + 63) / 64) * 64;
  if (i_pad < min_ipad || i_pad % 64 != 0 || i_pad > INT_MAX ||
      !generic_attention::shape(input->outputTensors[0], DATA_F32, {i_pad, pair_rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_ib = (QMode == MoeQuantMode::bf16) ? ((inter + 127) / 128) : ((inter + 255) / 256);
  const unsigned long total_cap = n_ib * max_groups;
  const unsigned long nworkers = std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, total_cap));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = nworkers;
  for (unsigned i = 0; i < 4; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  struct ScalarParams {
    int32_t act_mode;
    float clamp_limit;
    int32_t num_workers;
  } sp{act_mode, clamp_limit, static_cast<int32_t>(nworkers)};
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  if constexpr (QMode == MoeQuantMode::bf16) {
    return generic_attention::binary(output, &_binary_moe_stream_up_act_bf16_o_start,
                                     &_binary_moe_stream_up_act_bf16_o_end);
  } else {
    return generic_attention::binary(output, &_binary_moe_stream_up_act_fp8_o_start,
                                     &_binary_moe_stream_up_act_fp8_o_end);
  }
}

template <MoeQuantMode QMode>
GlueCodeReturn instantiate_moe_stream_down_acc(HabanaKernelParams* input,
                                               HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 5) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t valid_inter = 0;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(valid_inter))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&valid_inter, input->nodeParams.nodeParams, sizeof(valid_inter));
  if (valid_inter <= 0 || valid_inter > 16384) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& inter_act = input->inputTensors[0].geometry;
  const auto& w2 = input->inputTensors[1].geometry;
  const auto& group_meta = input->inputTensors[3].geometry;
  const auto& topk_w = input->inputTensors[4].geometry;
  const auto& pair_out = input->outputTensors[0].geometry;
  const auto hidden = w2.maxSizes[0];
  const auto inter = w2.maxSizes[1];
  const auto local_experts = w2.maxSizes[2];
  const auto max_groups = group_meta.maxSizes[1];
  const auto top_k = topk_w.maxSizes[0], num_tokens = topk_w.maxSizes[1];
  const auto i_pad = inter_act.maxSizes[0];
  const auto min_ipad = ((inter + 63) / 64) * 64;
  if (!inter || static_cast<unsigned long>(valid_inter) != inter ||
      !hidden || hidden > INT_MAX || !local_experts || local_experts > INT_MAX ||
      !max_groups || max_groups > static_cast<unsigned long>(INT_MAX) / 4UL ||
      !top_k || top_k > 64 || !num_tokens || num_tokens > INT_MAX ||
      i_pad < min_ipad || i_pad % 64 != 0 || i_pad > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto pair_rows = max_groups * 4UL;
  if (!generic_attention::shape(input->inputTensors[0], DATA_F32, {i_pad, pair_rows}) ||
      !validate_moe_stream_weight_and_scale(input->inputTensors[1], input->inputTensors[2], QMode,
                                            inter, hidden, local_experts) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {64, max_groups}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_F32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto h_pad = pair_out.maxSizes[0];
  const auto min_hpad = ((hidden + 63) / 64) * 64;
  if (h_pad < min_hpad || h_pad % 64 != 0 || h_pad > INT_MAX ||
      !generic_attention::shape(input->outputTensors[0], DATA_F32, {h_pad, pair_rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_hb = (hidden + 255) / 256;
  const unsigned long total_cap = n_hb * max_groups;
  const unsigned long nworkers = std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, total_cap));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = nworkers;
  for (unsigned i = 0; i < 5; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  struct ScalarParams {
    int32_t valid_inter;
    int32_t num_workers;
  } sp{valid_inter, static_cast<int32_t>(nworkers)};
  output->kernel.paramsNr = 2;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  if constexpr (QMode == MoeQuantMode::bf16) {
    return generic_attention::binary(output, &_binary_moe_stream_down_acc_bf16_o_start,
                                     &_binary_moe_stream_down_acc_bf16_o_end);
  } else {
    return generic_attention::binary(output, &_binary_moe_stream_down_acc_fp8_o_start,
                                     &_binary_moe_stream_down_acc_fp8_o_end);
  }
}

GlueCodeReturn instantiate_moe_stream_up_act_mxfp4_lut(HabanaKernelParams* input,
                                                       HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 6) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t act_mode;
    float clamp_limit;
    int32_t pre_weight;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.act_mode < 0 || params.act_mode > 4 ||
      !std::isfinite(params.clamp_limit) || params.clamp_limit < 0.0f ||
      (params.pre_weight != 0 && params.pre_weight != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto& w13 = input->inputTensors[1].geometry;
  const auto& group_meta = input->inputTensors[4].geometry;
  const auto& topk_w = input->inputTensors[5].geometry;
  const auto& inter_act = input->outputTensors[0].geometry;
  const auto hidden = x.maxSizes[0], num_tokens = x.maxSizes[1];
  const auto two_inter = w13.maxSizes[0], local_experts = w13.maxSizes[2];
  const auto max_groups = group_meta.maxSizes[1];
  const auto top_k = topk_w.maxSizes[0];
  if (!hidden || hidden > 16384 || hidden % 32 != 0 || !num_tokens || num_tokens > INT_MAX ||
      two_inter < 2 || two_inter % 2 != 0 || two_inter > INT_MAX ||
      !local_experts || local_experts > INT_MAX ||
      !max_groups || max_groups > INT_MAX ||
      !top_k || top_k > 64)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto inter = two_inter / 2;
  if (!generic_attention::shape(input->inputTensors[0], DATA_BF16, {hidden, num_tokens}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_U8, {two_inter, hidden / 2, local_experts}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_U8, {two_inter, hidden / 32, local_experts}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_BF16, {512}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_I32, {64, max_groups}) ||
      !generic_attention::shape(input->inputTensors[5], DATA_F32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto i_pad = inter_act.maxSizes[0];
  const auto pair_rows = inter_act.maxSizes[1];
  const auto min_ipad = ((inter + 63) / 64) * 64;
  if (i_pad < min_ipad || i_pad % 64 != 0 || i_pad > INT_MAX ||
      !pair_rows || pair_rows > INT_MAX ||
      !generic_attention::shape(input->outputTensors[0], DATA_BF16, {i_pad, pair_rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_ib = (inter + 255) / 256;
  const unsigned long total_cap = n_ib * max_groups;
  const unsigned long nworkers = std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, total_cap));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = nworkers;
  for (unsigned i = 0; i < 6; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  struct ScalarParams {
    int32_t act_mode;
    float clamp_limit;
    int32_t pre_weight;
    int32_t num_workers;
    int32_t step_g;
    int32_t step_ib;
  } sp{params.act_mode,
       params.clamp_limit,
       params.pre_weight,
       static_cast<int32_t>(nworkers),
       static_cast<int32_t>(nworkers / n_ib),
       static_cast<int32_t>(nworkers % n_ib)};
  output->kernel.paramsNr = 6;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  return generic_attention::binary(output, &_binary_moe_stream_up_act_mxfp4_lut_o_start,
                                   &_binary_moe_stream_up_act_mxfp4_lut_o_end);
}

GlueCodeReturn instantiate_moe_stream_down_acc_mxfp4_lut(HabanaKernelParams* input,
                                                         HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 6) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t valid_inter;
    int32_t pre_weight;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.valid_inter <= 0 || params.valid_inter > 16384 || params.valid_inter % 32 != 0 ||
      (params.pre_weight != 0 && params.pre_weight != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& inter_act = input->inputTensors[0].geometry;
  const auto& w2 = input->inputTensors[1].geometry;
  const auto& group_meta = input->inputTensors[4].geometry;
  const auto& topk_w = input->inputTensors[5].geometry;
  const auto& pair_out = input->outputTensors[0].geometry;
  const auto hidden = w2.maxSizes[0];
  const auto inter = w2.maxSizes[1] * 2UL;
  const auto local_experts = w2.maxSizes[2];
  const auto max_groups = group_meta.maxSizes[1];
  const auto top_k = topk_w.maxSizes[0], num_tokens = topk_w.maxSizes[1];
  const auto i_pad = inter_act.maxSizes[0];
  const auto pair_rows = inter_act.maxSizes[1];
  const auto min_ipad = ((inter + 63) / 64) * 64;
  if (!inter || static_cast<unsigned long>(params.valid_inter) != inter ||
      !hidden || hidden > INT_MAX || !local_experts || local_experts > INT_MAX ||
      !max_groups || max_groups > INT_MAX ||
      !pair_rows || pair_rows > INT_MAX ||
      !top_k || top_k > 64 || !num_tokens || num_tokens > INT_MAX ||
      i_pad < min_ipad || i_pad % 64 != 0 || i_pad > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->inputTensors[0], DATA_BF16, {i_pad, pair_rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_U8, {hidden, inter / 2, local_experts}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_U8, {hidden, inter / 32, local_experts}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_BF16, {512}) ||
      !generic_attention::shape(input->inputTensors[4], DATA_I32, {64, max_groups}) ||
      !generic_attention::shape(input->inputTensors[5], DATA_F32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto h_pad = pair_out.maxSizes[0];
  const auto min_hpad = ((hidden + 63) / 64) * 64;
  if (h_pad < min_hpad || h_pad % 64 != 0 || h_pad > INT_MAX ||
      !generic_attention::shape(input->outputTensors[0], DATA_F32, {h_pad, pair_rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_hb = (hidden + 255) / 256;
  const unsigned long total_cap = n_hb * max_groups;
  const unsigned long nworkers = std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, total_cap));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = nworkers;
  for (unsigned i = 0; i < 6; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  struct ScalarParams {
    int32_t valid_inter;
    int32_t pre_weight;
    int32_t num_workers;
    int32_t step_g;
    int32_t step_hb;
  } sp{params.valid_inter,
       params.pre_weight,
       static_cast<int32_t>(nworkers),
       static_cast<int32_t>(nworkers / n_hb),
       static_cast<int32_t>(nworkers % n_hb)};
  output->kernel.paramsNr = 5;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  return generic_attention::binary(output, &_binary_moe_stream_down_acc_mxfp4_lut_o_start,
                                   &_binary_moe_stream_down_acc_mxfp4_lut_o_end);
}

GlueCodeReturn instantiate_moe_group_acc(HabanaKernelParams* input,
                                         HabanaKernelInstantiation* output, bool is_f32) {
  if (input->inputTensorNr != 2) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (input->nodeParams.nodeParamsSize != 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& pair_out = input->inputTensors[0].geometry;
  const auto& pair_map = input->inputTensors[1].geometry;
  const auto& out_buf = input->outputTensors[0].geometry;
  const auto h_pad = pair_out.maxSizes[0], pair_rows = pair_out.maxSizes[1];
  const auto top_k = pair_map.maxSizes[0], num_tokens = pair_map.maxSizes[1];
  const auto hidden = out_buf.maxSizes[0];
  if (!hidden || hidden > INT_MAX || !num_tokens || num_tokens > INT_MAX ||
      !top_k || top_k > 64 || h_pad < ((hidden + 63) / 64) * 64 || h_pad % 64 != 0 ||
      h_pad > INT_MAX || !pair_rows || pair_rows > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_F32, {h_pad, pair_rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_I32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto out_dtype = is_f32 ? DATA_F32 : DATA_BF16;
  if (!generic_attention::shape(input->outputTensors[0], out_dtype, {hidden, num_tokens}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const auto n_h256 = (hidden + 255) / 256;
  const unsigned long h_tiles = (num_tokens >= 24UL)
      ? 1UL
      : std::max<unsigned long>(
            1UL, std::min<unsigned long>(n_h256, (24UL + num_tokens - 1UL) / num_tokens));
  const unsigned long h_blocks_per_tile = (n_h256 + h_tiles - 1UL) / h_tiles;
  const unsigned long h_stride = h_blocks_per_tile * 256UL;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = h_tiles;
  output->indexSpaceGeometry[1] = num_tokens;
  for (unsigned i = 0; i < 2; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  if (h_tiles == 1UL) {
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(hidden - 1), 0);
  } else {
    generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0,
                              static_cast<unsigned>(std::min<unsigned long>(h_stride - 1, hidden - 1)),
                              static_cast<unsigned>(h_stride));
  }
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  const int32_t h_blocks_param = static_cast<int32_t>(h_blocks_per_tile);
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &h_blocks_param, sizeof(h_blocks_param));
  return is_f32
      ? generic_attention::binary(output, &_binary_moe_group_acc_f32_o_start,
                                  &_binary_moe_group_acc_f32_o_end)
      : generic_attention::binary(output, &_binary_moe_group_acc_bf16_o_start,
                                  &_binary_moe_group_acc_bf16_o_end);
}

struct MoeStripePrepParams {
  int32_t local_begin;
  int32_t local_experts;
  int32_t num_stripes;
};

struct MoeTilePlanParams {
  int32_t local_experts;
  int32_t p_cap;
  int32_t num_stripes;
  int32_t n_tiles;
};

struct MoeTableParams {
  int32_t local_begin;
  int32_t local_experts;
  int32_t p_cap;
  int32_t num_stripes;
  int32_t n_tiles;
};

GlueCodeReturn instantiate_moe_stripe_prepare(HabanaKernelParams* input,
                                              HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  MoeStripePrepParams params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  const auto& topk_ids = input->inputTensors[0].geometry;
  const auto top_k = topk_ids.maxSizes[0], num_tokens = topk_ids.maxSizes[1];
  if (!top_k || top_k > 64 || !num_tokens || num_tokens > (static_cast<unsigned long>(INT_MAX) >> 6) ||
      !generic_attention::shape(input->inputTensors[0], DATA_I32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const unsigned long max_stripes = std::max<unsigned long>(1UL, (num_tokens + 63) / 64);
  if (params.local_begin < 0 || params.local_experts < 1 || params.local_experts > 4096 ||
      params.num_stripes < 1 || params.num_stripes > 24 ||
      static_cast<unsigned long>(params.num_stripes) > max_stripes)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto le = static_cast<unsigned long>(params.local_experts);
  const auto e_pad64 = ((le + 1 + 63) / 64) * 64;
  const auto ns = static_cast<unsigned long>(params.num_stripes);
  if (!generic_attention::shape(input->outputTensors[0], DATA_I32, {e_pad64, ns}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = ns;
  output->inputTensorAccessPattern[0].allRequired = 1;
  output->outputTensorAccessPattern[0].allRequired = 1;
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_moe_stripe_prepare_i32_o_start,
                                   &_binary_moe_stripe_prepare_i32_o_end);
}

GlueCodeReturn instantiate_moe_tile_plan(HabanaKernelParams* input,
                                         HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  MoeTilePlanParams params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.local_experts < 1 || params.local_experts > 4096 ||
      params.p_cap < 64 || params.p_cap % 64 != 0 ||
      params.num_stripes < 1 || params.num_stripes > 24 ||
      params.n_tiles < 1 || params.n_tiles > INT_MAX / params.p_cap)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto le = static_cast<unsigned long>(params.local_experts);
  const auto e_pad64 = ((le + 1 + 63) / 64) * 64;
  const auto ns = static_cast<unsigned long>(params.num_stripes);
  const auto nt_pad64 = ((static_cast<unsigned long>(params.n_tiles) + 63) / 64) * 64;
  if (!generic_attention::shape(input->inputTensors[0], DATA_I32, {e_pad64, ns}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_I32, {e_pad64}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_I32, {nt_pad64}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = 1;
  output->inputTensorAccessPattern[0].allRequired = 1;
  for (unsigned i = 0; i < 2; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  output->kernel.paramsNr = 4;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_moe_tile_plan_i32_o_start,
                                   &_binary_moe_tile_plan_i32_o_end);
}

GlueCodeReturn instantiate_moe_build_tables(HabanaKernelParams* input,
                                            HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  MoeTableParams params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  const auto& topk_ids = input->inputTensors[0].geometry;
  const auto top_k = topk_ids.maxSizes[0], num_tokens = topk_ids.maxSizes[1];
  if (!top_k || top_k > 64 || !num_tokens || num_tokens > (static_cast<unsigned long>(INT_MAX) >> 6))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const unsigned long max_stripes = std::max<unsigned long>(1UL, (num_tokens + 63) / 64);
  if (params.local_begin < 0 || params.local_experts < 1 || params.local_experts > 4096 ||
      params.p_cap < 64 || params.p_cap % 64 != 0 ||
      params.num_stripes < 1 || params.num_stripes > 24 ||
      static_cast<unsigned long>(params.num_stripes) > max_stripes ||
      params.n_tiles < 1 || params.n_tiles > INT_MAX / params.p_cap)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto le = static_cast<unsigned long>(params.local_experts);
  const auto e_pad64 = ((le + 1 + 63) / 64) * 64;
  const auto p_cap = static_cast<unsigned long>(params.p_cap);
  const auto ns = static_cast<unsigned long>(params.num_stripes);
  const auto nt = static_cast<unsigned long>(params.n_tiles);
  if (!generic_attention::shape(input->inputTensors[0], DATA_I32, {top_k, num_tokens}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_I32, {e_pad64, ns}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_I32, {e_pad64}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_I32, {nt * p_cap}) ||
      !generic_attention::shape(input->outputTensors[1], DATA_I32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  const unsigned long max_par = std::max<unsigned long>(ns, le);
  const unsigned long nworkers = std::max<unsigned long>(1UL, std::min<unsigned long>(24UL, max_par));
  output->indexSpaceRank = 1;
  output->indexSpaceGeometry[0] = nworkers;
  for (unsigned i = 0; i < 3; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  for (unsigned i = 0; i < 2; ++i) output->outputTensorAccessPattern[i].allRequired = 1;
  struct ScalarParams {
    int32_t local_begin;
    int32_t local_experts;
    int32_t p_cap;
    int32_t num_stripes;
    int32_t n_tiles;
    int32_t num_workers;
  } sp{params.local_begin, params.local_experts, params.p_cap, params.num_stripes,
       params.n_tiles, static_cast<int32_t>(nworkers)};
  output->kernel.paramsNr = 6;
  std::memcpy(output->kernel.scalarParams, &sp, sizeof(sp));
  return generic_attention::binary(output, &_binary_moe_build_tables_i32_o_start,
                                   &_binary_moe_build_tables_i32_o_end);
}

GlueCodeReturn instantiate_moe_final_acc(HabanaKernelParams* input,
                                         HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t active_mme_rows = -1;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(active_mme_rows))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&active_mme_rows, input->nodeParams.nodeParams, sizeof(active_mme_rows));
  if (active_mme_rows < 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& mme_out = input->inputTensors[0].geometry;
  const auto& src_rows = input->inputTensors[1].geometry;
  const auto width = mme_out.maxSizes[0], total_mme = mme_out.maxSizes[1];
  const auto top_k = src_rows.maxSizes[0], num_tokens = src_rows.maxSizes[1];
  if (!width || width > INT_MAX || !total_mme || total_mme > INT_MAX ||
      static_cast<unsigned long>(active_mme_rows) > total_mme ||
      !top_k || top_k > 64 || !num_tokens || num_tokens > INT_MAX ||
      !generic_attention::shape(input->inputTensors[0], DATA_BF16, {width, total_mme}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_I32, {top_k, num_tokens}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_F32, {top_k, num_tokens}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {width, num_tokens}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = num_tokens;
  output->indexSpaceGeometry[1] = 1;
  for (unsigned i = 0; i < 3; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1,
                            static_cast<unsigned>(width - 1), 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &active_mme_rows, sizeof(active_mme_rows));
  return generic_attention::binary(output, &_binary_moe_final_acc_bf16_o_start,
                                   &_binary_moe_final_acc_bf16_o_end);
}

GlueCodeReturn instantiate_mamba_slot_op(HabanaKernelParams* input,
                                         HabanaKernelInstantiation* output, bool is_bf16) {
  if (input->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    int32_t valid_count;
    int32_t mode;
    int32_t parallel_layers;
  } params{};
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (params.valid_count < 0 || params.mode < 0 || params.mode > 2 ||
      (params.parallel_layers != 0 && params.parallel_layers != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto dtype = is_bf16 ? DATA_BF16 : DATA_F32;
  const uint64_t elem_bytes = is_bf16 ? 2ULL : 4ULL;
  const auto& idx = input->inputTensors[0].geometry;
  const auto& staged = input->inputTensors[1].geometry;
  const auto& state_in = input->inputTensors[2].geometry;
  const auto cap = idx.maxSizes[0];
  const auto inner = state_in.maxSizes[0], num_slots = state_in.maxSizes[1],
             num_layers = state_in.maxSizes[2];
  const auto out_slots =
      (params.mode == 2) ? input->outputTensors[0].geometry.maxSizes[1] : num_slots;
  if (!cap || cap > INT_MAX || cap < static_cast<unsigned long>(params.valid_count) ||
      !inner || inner > INT_MAX || !num_slots || num_slots > INT_MAX ||
      !out_slots || out_slots > INT_MAX || !num_layers || num_layers > INT_MAX ||
      (params.mode == 2 && out_slots < static_cast<unsigned long>(params.valid_count)) ||
      !generic_attention::shape(input->inputTensors[0], DATA_I32, {cap}) ||
      !generic_attention::shape(input->inputTensors[2], dtype, {inner, num_slots, num_layers}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (params.parallel_layers == 1) {
    auto layer_plane_aligned = [&](unsigned long slots) {
      return slots <= UINT64_MAX / inner && (slots * inner) <= UINT64_MAX / elem_bytes &&
             ((slots * inner * elem_bytes) % 256ULL) == 0ULL;
    };
    if (!layer_plane_aligned(num_slots) || !layer_plane_aligned(out_slots))
      return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  }
  const auto staged_slots = staged.maxSizes[1];
  const bool ok_full = staged_slots > 0 && staged_slots <= INT_MAX &&
                       staged_slots >= static_cast<unsigned long>(params.valid_count) &&
                       generic_attention::shape(input->inputTensors[1], dtype,
                                                {inner, staged_slots, num_layers});
  const bool ok_dummy = (params.mode == 0 || params.mode == 2 || params.valid_count == 0) &&
                        generic_attention::shape(input->inputTensors[1], dtype, {1, 1, 1});
  if (!ok_full && !ok_dummy) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], dtype, {inner, out_slots, num_layers}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 3;
  output->indexSpaceGeometry[0] = params.parallel_layers ? num_layers : 1;
  output->indexSpaceGeometry[1] = 1;
  output->indexSpaceGeometry[2] = 1;
  for (unsigned i = 0; i < 2; ++i) output->inputTensorAccessPattern[i].allRequired = 1;
  auto map_state = [&](TensorAccessPattern& access, unsigned long slots) {
    generic_attention::mapped(access, 0, 1, static_cast<unsigned>(inner - 1), 0);
    generic_attention::mapped(access, 1, 2, static_cast<unsigned>(slots - 1), 0);
    if (params.parallel_layers) {
      generic_attention::mapped(access, 2, 0, 0, 1);
    } else {
      generic_attention::mapped(access, 2, 0, static_cast<unsigned>(num_layers - 1), 0);
    }
  };
  map_state(output->inputTensorAccessPattern[2], num_slots);
  map_state(output->outputTensorAccessPattern[0], out_slots);
  auto& st_out = output->outputTensorAccessPattern[0];
  st_out.sparseAccess = 1;
  if (params.mode != 2) {
    st_out.inputsReusability = 1u << 2;
    st_out.inputReusabilityBinding = 1;
  }
  output->kernel.paramsNr = 3;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return is_bf16
      ? generic_attention::binary(output, &_binary_mamba_slot_op_bf16_o_start,
                                  &_binary_mamba_slot_op_bf16_o_end)
      : generic_attention::binary(output, &_binary_mamba_slot_op_f32_o_start,
                                  &_binary_mamba_slot_op_f32_o_end);
}

GlueCodeReturn instantiate_adaln_modulate_bf16(HabanaKernelParams* input,
                                               HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  struct Params {
    float epsilon;
    int32_t shift_chunk;
    int32_t scale_chunk;
    int32_t has_gamma;
  } params{};
  static_assert(sizeof(params) == 16);
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(params))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&params, input->nodeParams.nodeParams, sizeof(params));
  if (!std::isfinite(params.epsilon) || params.epsilon < 0.0f ||
      params.shift_chunk < 0 || params.scale_chunk < 0 ||
      (params.has_gamma != 0 && params.has_gamma != 1))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& x = input->inputTensors[0].geometry;
  const auto& mod = input->inputTensors[1].geometry;
  const auto width = x.maxSizes[0], rows = x.maxSizes[1];
  const auto mod_width = mod.maxSizes[0], mod_rows = mod.maxSizes[1];
  if (width < 128 || width > 16384 || (width % 128) != 0 ||
      !rows || rows > INT_MAX || !mod_rows || mod_rows > INT_MAX ||
      !mod_width || (mod_width % width) != 0 || mod_width > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto num_chunks = mod_width / width;
  if (static_cast<unsigned long>(params.shift_chunk) >= num_chunks ||
      static_cast<unsigned long>(params.scale_chunk) >= num_chunks)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  if (!generic_attention::shape(input->inputTensors[0], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_BF16, {mod_width, mod_rows}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_I32, {rows}) ||
      !(generic_attention::shape(input->inputTensors[3], DATA_BF16, {width}) ||
        (params.has_gamma == 0 && generic_attention::shape(input->inputTensors[3], DATA_BF16, {1}))))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {width, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = static_cast<unsigned>(rows);
  output->indexSpaceGeometry[1] = 1;
  generic_attention::mapped(output->inputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(width - 1), 0);
  generic_attention::mapped(output->inputTensorAccessPattern[0], 1, 0, 0, 1);
  output->inputTensorAccessPattern[1].allRequired = 1;
  output->inputTensorAccessPattern[2].allRequired = 1;
  output->inputTensorAccessPattern[3].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 1, static_cast<unsigned>(width - 1), 0);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 0, 0, 1);
  output->kernel.paramsNr = 4;
  std::memcpy(output->kernel.scalarParams, &params, sizeof(params));
  return generic_attention::binary(output, &_binary_adaln_modulate_bf16_o_start,
                                   &_binary_adaln_modulate_bf16_o_end);
}

GlueCodeReturn instantiate_gated_residual_add_bf16(HabanaKernelParams* input,
                                                   HabanaKernelInstantiation* output) {
  if (input->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (input->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t gate_chunk = -1;
  if (!input->nodeParams.nodeParams || input->nodeParams.nodeParamsSize != sizeof(gate_chunk))
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(&gate_chunk, input->nodeParams.nodeParams, sizeof(gate_chunk));
  if (gate_chunk < 0) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  const auto& res = input->inputTensors[0].geometry;
  const auto& mod = input->inputTensors[2].geometry;
  const auto width = res.maxSizes[0], rows = res.maxSizes[1];
  const auto mod_width = mod.maxSizes[0], mod_rows = mod.maxSizes[1];
  if (width < 128 || width > 16384 || (width % 128) != 0 ||
      !rows || rows > INT_MAX || !mod_rows || mod_rows > INT_MAX ||
      !mod_width || (mod_width % width) != 0 || mod_width > INT_MAX)
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const auto num_chunks = mod_width / width;
  if (static_cast<unsigned long>(gate_chunk) >= num_chunks)
    return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  if (!generic_attention::shape(input->inputTensors[0], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(input->inputTensors[1], DATA_BF16, {width, rows}) ||
      !generic_attention::shape(input->inputTensors[2], DATA_BF16, {mod_width, mod_rows}) ||
      !generic_attention::shape(input->inputTensors[3], DATA_I32, {rows}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  if (!generic_attention::shape(input->outputTensors[0], DATA_BF16, {width, rows}))
    return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
  output->indexSpaceRank = 2;
  output->indexSpaceGeometry[0] = static_cast<unsigned>(width / 128);
  output->indexSpaceGeometry[1] = static_cast<unsigned>(rows);
  for (unsigned idx : {0u, 1u}) {
    generic_attention::mapped(output->inputTensorAccessPattern[idx], 0, 0, 127, 128);
    generic_attention::mapped(output->inputTensorAccessPattern[idx], 1, 1, 0, 1);
  }
  output->inputTensorAccessPattern[2].allRequired = 1;
  output->inputTensorAccessPattern[3].allRequired = 1;
  generic_attention::mapped(output->outputTensorAccessPattern[0], 0, 0, 127, 128);
  generic_attention::mapped(output->outputTensorAccessPattern[0], 1, 1, 0, 1);
  output->kernel.paramsNr = 1;
  std::memcpy(output->kernel.scalarParams, &gate_chunk, sizeof(gate_chunk));
  return generic_attention::binary(output, &_binary_gated_residual_add_bf16_o_start,
                                   &_binary_gated_residual_add_bf16_o_end);
}

struct KernelDescriptor {
  const char* name;
  GlueCodeReturn (*instantiate)(HabanaKernelParams*, HabanaKernelInstantiation*);
  unsigned io_arity;
  GlueCodeReturn (*infer_shape)(DeviceId, const ShapeInferenceParams*, ShapeInferenceOutput*) = nullptr;
  uint64_t name_hash = 0;
  bool dynamic_shapes = false;
};

constexpr KernelDescriptor kKernels[] = {
    {generic_hc::kSplit, &generic_hc::instantiate_split, 7},
    {generic_hc::kPre, &generic_hc::instantiate_pre, 4},
    {generic_hc::kPost, &generic_hc::instantiate_post, 5},
    {generic_hc::kMhcMs, &generic_hc::instantiate_mhc_ms, 2},
    {generic_hc::kMhcSinkhorn, &generic_hc::instantiate_mhc_sinkhorn, 7},
    {generic_hc::kMhcCollapse, &generic_hc::instantiate_mhc_collapse, 3},
    {generic_hc::kMhcPost, &generic_hc::instantiate_mhc_post, 5},
    {generic_engram::kGate, &generic_engram::instantiate, 5},
    {kAdd, &instantiate_add_bf16, 3},
    {kFusedNorm, &instantiate_with_flag<true, &instantiate_norm>, 5},
    {kNorm, &instantiate_with_flag<false, &instantiate_norm>, 3},
    {kSilu, &instantiate_silu, 2},
    {kRotary, &instantiate_rotary, 7, &infer_rotary<5>, 0x003dd119de37e582ULL, true},
    {generic_wpath_rows::kGatherU8, &generic_wpath_rows::instantiate<false>, 3},
    {generic_wpath_rows::kGatherF32, &generic_wpath_rows::instantiate<true>, 3},
    {kPagedMetadata, &instantiate_with_flag<false, &instantiate_paged_metadata>, 10},
    {kTokenIndices, &instantiate_with_flag<false, &instantiate_token_indices>, 4},
    {kCastF32ToBf16, &instantiate_cast_f32_to_bf16, 2},
    {kIndexPutI64, &instantiate_index_put_i64, 3, &infer_index_put_i64, 0x008b5fd7d9960ae4ULL, true},
    {kSchedulerMetadata, &instantiate_with_flag<true, &instantiate_paged_metadata>, 10},
    {kSchedulerTokens, &instantiate_with_flag<true, &instantiate_token_indices>, 4},
    {generic_attention::kSoftmax, &generic_attention::instantiate_softmax, 6},
    {generic_attention::kMerge, &instantiate_with_flag<true, &generic_attention::instantiate_online>, 9},
    {generic_attention::kFinalize, &instantiate_with_flag<false, &generic_attention::instantiate_online>, 3},
    {generic_attention::kHeadStore, &generic_attention::instantiate_head_store, 6},
    {generic_attention::kDecodeExp, &instantiate_with_flag<true, &generic_attention::instantiate_decode>, 5},
    {generic_attention::kDecodeNormalize, &instantiate_with_flag<false, &generic_attention::instantiate_decode>, 3},
    {generic_attention::kDirectSoftmax, &generic_attention::instantiate_direct_softmax, 4},
    {generic_attention::kKvGather3d, &generic_attention::instantiate_kv_gather_3d, 3},
    {generic_attention::kBatchedDecodeSoftmax, &generic_attention::instantiate_batched_decode_softmax, 3},
    {generic_sparse_attn::kSinkSoftmax, &generic_sparse_attn::instantiate, 4},
    {generic_indexer::kMark, &generic_indexer::mark, 4},
    {generic_indexer::kEmit, &generic_indexer::emit, 3},
    {generic_indexer::kScore, &generic_indexer::score, 4},
    {generic_window_keys::kGuid, &generic_window_keys::instantiate, 8},
    {generic_compressor::kPool, &generic_compressor::instantiate_pool, 12},
    {generic_compressor::kIndex, &generic_compressor::instantiate_index, 3},
    {generic_compressed_attn::kCacheWrite, &generic_compressed_attn::instantiate_cache_write, 4},
    {generic_compressed_attn::kRopeLast64, &generic_compressed_attn::instantiate_rope_last64, 4},
    {generic_compressed_attn::kRows, &generic_compressed_attn::instantiate_rows, 5},
    {generic_compressed_attn::kEmitBase, &generic_compressed_attn::instantiate_emit_base, 4},
    {generic_compressed_attn::kSelectMask, &generic_compressed_attn::instantiate_select_mask, 3},
    {generic_attention::kTileIndices, &generic_attention::instantiate_tile_indices, 5,
     &infer_tile_indices, 0x005d2ca4a663d7b1ULL, true},
    {kPagedAlloc, &instantiate_with_flag<false, &instantiate_paged_slots>, 4},
    {kPagedFree, &instantiate_with_flag<true, &instantiate_paged_slots>, 5},
    {kArgmaxBf16, &instantiate_argmax<ArgmaxKind::part_bf16>, 4},
    {kArgmaxF32, &instantiate_argmax<ArgmaxKind::part_f32>, 4},
    {kArgmaxFinish, &instantiate_argmax<ArgmaxKind::finish_i32>, 4},
    {kVocabLseParts, &instantiate_vocab_lse_parts, 3},
    {kVocabLseFinish, &instantiate_vocab_lse_finish, 4},
    {generic_fp8::kQuant, &generic_fp8::instantiate_quant, 3},
    {generic_fp8::kReduce, &generic_fp8::instantiate_reduce, 5},
    {generic_actq::kGuid, &generic_actq::instantiate, 2},
    {generic_actq::kFp4G32, &generic_actq::instantiate_fp4_g32, 2},
    {generic_actq::kFp4G16, &generic_actq::instantiate_fp4_g16, 2},
    {generic_actq::kFold, &generic_actq::instantiate_fold, 3},
    {generic_actq::kScaleRowsCols, &generic_actq::instantiate_scale_rows_cols, 4},
    {generic_attention_proj::kRope, &generic_attention_proj::instantiate_rope, 4},
    {generic_swiglu::kPlain, &generic_swiglu::instantiate, 2},
    {generic_swiglu::kOai, &generic_swiglu::instantiate_oai, 2},
    {generic_fp8::kActRowScale, &generic_fp8::instantiate_act_row_scale, 2},
    {generic_fp8::kWeightBlkScale, &generic_fp8::instantiate_weight_blk_scale, 2},
    {generic_fp8::kQuantAct1k, &generic_fp8::instantiate_quant_act_1k, 3},
    {generic_fp8::kDequantWeight1k, &generic_fp8::instantiate_dequant_weight_1k, 4},
    {generic_fp8::kEpilogue, &instantiate_with_flag<false, &generic_fp8::instantiate_epilogue>, 4},
    {generic_fp8::kEpilogueBias, &instantiate_with_flag<true, &generic_fp8::instantiate_epilogue>, 5},
    {kRotaryPos, &instantiate_rotary_pos, 6, &infer_rotary<4>, 0x004eb228af48f693ULL, true},
    {kEwiseUnaryBf16, &instantiate_with_flag<true, &instantiate_ewise_unary>, 2},
    {kEwiseUnaryF32, &instantiate_with_flag<false, &instantiate_ewise_unary>, 2},
    {kGeluAndMul, &instantiate_gelu_and_mul, 2},
    {kSampleVocabBf16, &instantiate_with_flag<true, &instantiate_sample_vocab>, 7},
    {kSampleVocabF32, &instantiate_with_flag<false, &instantiate_sample_vocab>, 7},
    {kSampleVocabMarkBf16, &instantiate_with_flag<true, &instantiate_sample_vocab_mark>, 8},
    {kSampleVocabMarkF32, &instantiate_with_flag<false, &instantiate_sample_vocab_mark>, 8},
    {kSampleVocabFinishBf16, &instantiate_with_flag<true, &instantiate_sample_vocab_finish>, 10},
    {kSampleVocabFinishF32, &instantiate_with_flag<false, &instantiate_sample_vocab_finish>, 10},
    {kApplyVocabBitmaskBf16, &instantiate_with_flag<true, &instantiate_apply_vocab_bitmask>, 3},
    {kApplyVocabBitmaskF32, &instantiate_with_flag<false, &instantiate_apply_vocab_bitmask>, 3},
    {kRankSumBf16, &instantiate_with_flag<true, &instantiate_rank_sum>, 2,
     &infer_rank_sum, 0x006f3db5b774e8c2ULL, true},
    {kRankSumF32, &instantiate_with_flag<false, &instantiate_rank_sum>, 2,
     &infer_rank_sum, 0x007a4ec6c885f9d3ULL, true},
    {kRankSum2dBf16, &instantiate_with_flag<true, &instantiate_rank_sum_2d>, 3},
    {kRankSum2dF32, &instantiate_with_flag<false, &instantiate_rank_sum_2d>, 3},
    {generic_packet::kPackBf16, &generic_packet::instantiate_pack_bf16, 4},
    {generic_packet::kUnpackBf16, &generic_packet::instantiate_unpack_bf16, 4},
    {generic_packet::kMaskRouter, &generic_packet::instantiate_mask_router, 5},
    {kMoeRouterTopkF32, &instantiate_with_flag<false, &instantiate_moe_router_topk>, 4},
    {kMoeRouterTopkBf16, &instantiate_with_flag<true, &instantiate_moe_router_topk>, 4},
    {kMxfp4DequantBf16, &instantiate_mxfp4_dequant, 3},
    {kMxfp4Dequant3dLutFp8, &instantiate_mxfp4_dequant_3d_lut_fp8, 6},
    {kMxfp4ColExpU8, &instantiate_mxfp4_col_exp_u8, 2},
    {kDequantFp8G32Bf16, &instantiate_dequant_fp8_g32_bf16, 3},
    {kMoeScaleActQuantFp8, &instantiate_moe_scale_act_quant_fp8, 9},
    {kMoeFinalAccScaledF32, &instantiate_with_flag<true, &instantiate_moe_final_acc_scaled>, 7},
    {kMoeFinalAccScaledBf16, &instantiate_with_flag<false, &instantiate_moe_final_acc_scaled>, 7},
    {kFp8RowQuantBf16, &instantiate_fp8_row_quant_bf16, 3},
    {kFp8RowColScaleBf16, &instantiate_with_flag<false, &instantiate_fp8_row_col_scale>, 4},
    {kFp8RowColScaleBiasBf16, &instantiate_with_flag<true, &instantiate_fp8_row_col_scale>, 5},
    {kBf16Gather3d, &instantiate_bf16_gather_3d, 3},
    {kFp8GatherDequantBf16, &instantiate_fp8_gather_dequant, 4},
    {kRmsNormGatedBf16, &instantiate_with_flag<false, &instantiate_rms_norm_gated>, 4},
    {kRmsNormGatedW32Bf16, &instantiate_with_flag<true, &instantiate_rms_norm_gated>, 4},
    {kCausalConv1dUpdateBf16, &instantiate_causal_conv1d_update, 7},
    {kCausalConv1dFnBf16, &instantiate_causal_conv1d_fn, 9},
    {kGdnRecurrentF32, &instantiate_with_flag<false, &instantiate_gdn_recurrent>, 13},
    {kGdnRecurrentBf16, &instantiate_with_flag<true, &instantiate_gdn_recurrent>, 13},
    {kKdaRecurrentF32, &instantiate_with_flag<false, &instantiate_kda_recurrent>, 13},
    {kKdaRecurrentBf16, &instantiate_with_flag<true, &instantiate_kda_recurrent>, 13},
    {kGdnWyPrep, &instantiate_gdn_wy_prep, 16},
    {kGdnWyPrepM, &instantiate_gdn_wy_prep_m, 6},
    {kGdnWySolve64, &instantiate_gdn_wy_solve64, 5},
    {kGdnWyScanF32, &instantiate_with_flag<false, &instantiate_gdn_wy_scan>, 12},
    {kGdnWyScanBf16, &instantiate_with_flag<true, &instantiate_gdn_wy_scan>, 12},
    {kMoeGroupPairsI32, &instantiate_moe_group_pairs, 4},
    {kMoeStreamUpActBf16, &instantiate_moe_stream_up_act<MoeQuantMode::bf16>, 5},
    {kMoeStreamUpActFp8, &instantiate_moe_stream_up_act<MoeQuantMode::fp8>, 5},
    {kMoeStreamUpActMxfp4Lut, &instantiate_moe_stream_up_act_mxfp4_lut, 7},
    {kMoeStreamDownAccBf16, &instantiate_moe_stream_down_acc<MoeQuantMode::bf16>, 6},
    {kMoeStreamDownAccFp8, &instantiate_moe_stream_down_acc<MoeQuantMode::fp8>, 6},
    {kMoeStreamDownAccMxfp4Lut, &instantiate_moe_stream_down_acc_mxfp4_lut, 7},
    {kMoeGroupAccBf16, &instantiate_with_flag<false, &instantiate_moe_group_acc>, 3},
    {kMoeGroupAccF32, &instantiate_with_flag<true, &instantiate_moe_group_acc>, 3},
    {kMoeStripePrepareI32, &instantiate_moe_stripe_prepare, 2},
    {kMoeTilePlanI32, &instantiate_moe_tile_plan, 3},
    {kMoeBuildTablesI32, &instantiate_moe_build_tables, 5},
    {kMoeFinalAccBf16, &instantiate_moe_final_acc, 4},
    {kMambaSlotOpF32, &instantiate_with_flag<false, &instantiate_mamba_slot_op>, 4},
    {kMambaSlotOpBf16, &instantiate_with_flag<true, &instantiate_mamba_slot_op>, 4},
    {kAdalnModulateBf16, &instantiate_adaln_modulate_bf16, 5},
    {kGatedResidualAddBf16, &instantiate_gated_residual_add_bf16, 5},
};
// Kernel count is derived directly from the descriptor array.

const KernelDescriptor* find_kernel(const char* name) {
  if (!name) return nullptr;
  for (const auto& entry : kKernels) {
    if (std::strcmp(name, entry.name) == 0) return &entry;
  }
  return nullptr;
}
}  // namespace

extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
  const uint32_t capacity = *count;
  constexpr uint32_t total = static_cast<uint32_t>(std::size(kKernels));
  *count = device == DEVICE_ID_GAUDI2 ? total : 0;
  if (!guids || !*count) return GLUE_SUCCESS;
  const uint32_t emit = std::min(capacity, total);
  for (uint32_t i = 0; i < emit; ++i) {
    std::strcpy(guids[i].name, kKernels[i].name);
    if (kKernels[i].dynamic_shapes) {
      guids[i].nameHash.Value = kKernels[i].name_hash;
      guids[i].kernelProperties = 0;
      guids[i].supportsDynamicShapes = 1;
    }
  }
  return GLUE_SUCCESS;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* input,
                                                 HabanaKernelInstantiation* output) {
  const auto* kernel = find_kernel(input->guid.name);
  if (!kernel) return GLUE_NODE_NOT_FOUND;
  return kernel->instantiate(input, output);
}

extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* input,
                                              ShapeInferenceOutput* output) {
  const auto* kernel = find_kernel(input->pGuid ? input->pGuid->name : input->guid.name);
  if (!kernel) return GLUE_NODE_NOT_FOUND;
  return kernel->infer_shape ? kernel->infer_shape(device, input, output) : GLUE_SUCCESS;
}

extern "C" GlueCodeReturn GetSupportedDataLayouts(const HabanaKernelParams* input,
                                                   NodeDataLayouts* layouts, uint32_t* count) {
  const auto* kernel = find_kernel(input->guid.name);
  if (!kernel) return GLUE_NODE_NOT_FOUND;
  const unsigned total = input->inputTensorNr + input->outputTensorNr;
  if (total != kernel->io_arity)
    return GLUE_INCOMPATIBLE_INPUT_COUNT;
  const auto capacity = *count;
  *count = 1;
  if (!layouts || !capacity) return GLUE_SUCCESS;
  for (unsigned i = 0; i < input->inputTensorNr; ++i)
    std::memset(layouts[0].inputs[i].layout, 'x', sizeof(layouts[0].inputs[i].layout));
  for (unsigned i = 0; i < input->outputTensorNr; ++i)
    std::memset(layouts[0].outputs[i].layout, 'x', sizeof(layouts[0].outputs[i].layout));
  return GLUE_SUCCESS;
}

extern "C" uint64_t GetLibVersion() { return 1; }
