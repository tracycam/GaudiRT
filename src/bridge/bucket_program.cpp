// SPDX-License-Identifier: Apache-2.0
#include "bucket_program.hpp"

#include "bridge_internal.hpp"
#include "fx_geometry.hpp"
#include "fx_op_lowering.hpp"
#include "graph_builder.hpp"
#include "layout_copy.hpp"
#include "parts/experts.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <c10/util/SmallVector.h>
#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <memory>
#include <mutex>
#include <utility>
#include <variant>

namespace gaudirt::generic {
using namespace runtime;

BucketProgram::BucketProgram(std::vector<int64_t> roles, std::vector<FxNode> operations,
              std::vector<int64_t> outputs, int64_t row_chunk_size, uint32_t bucket_step)
    : roles_(std::move(roles)), operations_(std::move(operations)), outputs_(std::move(outputs)),
      row_chunk_size_(row_chunk_size), bucket_step_(bucket_step) {
  TORCH_CHECK(!roles_.empty() && !operations_.empty(), "GaudiRT FX: empty program");
  TORCH_CHECK(row_chunk_size_ >= 0 && row_chunk_size_ <= kMaxBucketRows,
              "GaudiRT FX: row_chunk_size must be in 0..8192");
  TORCH_CHECK(bucket_step_ <= static_cast<uint32_t>(kMaxBucketRows),
              "GaudiRT FX: bucket_step must be in 0..8192");
  bool has_dynamic = false;
  for (size_t i = 0; i < roles_.size(); ++i) {
    const auto role = roles_[i];
    TORCH_CHECK((role >= 0 && role <= 8) || role == kHostScalarMetaRole,
                "GaudiRT FX: invalid input role");
    if (role == kHostScalarMetaRole) {
      host_meta_indices_.push_back(i);
    } else {
      has_dynamic |= role >= 1;
    }
  }
  has_dynamic_ = has_dynamic;
  rmw_input_mask_.assign(roles_.size(), false);
  std::vector<bool> non_rmw_uses(roles_.size(), false);
  std::vector<int64_t> residual_producers, rotary_producers, router_producers, mhc_res_producers, mhc_post_producers;
  for (size_t i = 0; i < operations_.size(); ++i) {
    const auto& op = operations_[i];
    const int64_t upper = roles_.size() + i;
    TORCH_CHECK(!op.inputs.empty() && std::all_of(op.inputs.begin(), op.inputs.end(),
                [upper](int64_t id) { return id >= 0 && id < upper; }), "GaudiRT FX: invalid node inputs");
    for (size_t in_idx = 0; in_idx < op.inputs.size(); ++in_idx) {
      const auto id = op.inputs[in_idx];
      if (id < static_cast<int64_t>(roles_.size())) {
        const bool allowed_pool_use =
            (op.op == FxOp::gdn_attn && (in_idx == 1 || in_idx == 8)) ||
            (op.op == FxOp::dsv4_sparse_attn && (in_idx == 6 || in_idx == 7)) ||
            (op.op == FxOp::dsv4_key_source_select &&
             (in_idx == 9 || in_idx == 15 || in_idx == 17 || in_idx == 18));
        if (!allowed_pool_use) {
          non_rmw_uses[static_cast<size_t>(id)] = true;
        }
      }
    }
    const auto no_params = std::holds_alternative<std::monostate>(op.parameters);
    bool valid = false;
    switch (op.op) {
      case FxOp::linear:
        valid = (op.inputs.size() == 2 || op.inputs.size() == 3) &&
                std::holds_alternative<FxLinear>(op.parameters);
        break;
      case FxOp::block_fp8_linear: case FxOp::fp8_linear: case FxOp::mxfp4_linear:
        valid = (op.inputs.size() == 3 || op.inputs.size() == 4) && no_params;
        break;
      case FxOp::add: case FxOp::sub: case FxOp::mul: case FxOp::div: case FxOp::bmm:
      case FxOp::minimum: case FxOp::maximum: case FxOp::eq: case FxOp::ne:
      case FxOp::lt: case FxOp::le: case FxOp::gt: case FxOp::ge:
      case FxOp::logical_and: case FxOp::logical_or:
      case FxOp::bitwise_and: case FxOp::bitwise_or:
        valid = op.inputs.size() == 2 && no_params;
        break;
      case FxOp::where:
        valid = op.inputs.size() == 3 && no_params;
        break;
      case FxOp::embedding:
        valid = op.inputs.size() == 2 && no_params && op.inputs[0] < static_cast<int64_t>(roles_.size()) &&
                op.inputs[1] < static_cast<int64_t>(roles_.size());
        if (valid) has_embedding_ = true;
        break;
      case FxOp::shard_embedding: {
        const auto* params = std::get_if<FxShardEmbedding>(&op.parameters);
        valid = op.inputs.size() == 2 && params &&
                op.inputs[0] < static_cast<int64_t>(roles_.size()) &&
                op.inputs[1] < static_cast<int64_t>(roles_.size()) &&
                params->org_start >= 0 && params->org_end >= params->org_start &&
                params->added_start >= params->org_end && params->added_end >= params->added_start &&
                params->added_end <= INT32_MAX &&
                params->added_offset >= INT32_MIN && params->added_offset <= INT32_MAX &&
                (params->added_end == params->added_start ||
                 params->added_start - params->added_offset >= params->org_end - params->org_start);
        if (valid) has_embedding_ = true;
        break;
      }
      case FxOp::gather_rows:
        valid = op.inputs.size() == 2 && no_params;
        break;
      case FxOp::rms_norm:
      case FxOp::fused_add_rms_norm: {
        const auto* params = std::get_if<FxRmsNorm>(&op.parameters);
        const bool is_fused = (op.op == FxOp::fused_add_rms_norm);
        valid = (is_fused ? op.inputs.size() == 3u : (op.inputs.size() == 1u || op.inputs.size() == 2u)) &&
                params && std::isfinite(params->epsilon) && params->epsilon > 0 &&
                std::isfinite(params->weight_offset);
        break;
      }
      case FxOp::rms_norm_gated: {
        const auto* params = std::get_if<FxRmsNormGated>(&op.parameters);
        valid = op.inputs.size() == 3 && params &&
                std::isfinite(params->epsilon) && params->epsilon > 0 &&
                (params->gate_mode == 0 || params->gate_mode == 1) &&
                (params->norm_before_gate == 0 || params->norm_before_gate == 1);
        break;
      }
      case FxOp::adaln_modulate: {
        const auto* params = std::get_if<FxAdalnModulate>(&op.parameters);
        valid = params && (params->has_gamma == 0 || params->has_gamma == 1) &&
                op.inputs.size() == (params->has_gamma ? 4u : 3u) &&
                op.inputs[2] < static_cast<int64_t>(roles_.size()) &&
                std::isfinite(params->epsilon) && params->epsilon >= 0.0f &&
                params->shift_chunk >= 0 && params->scale_chunk >= 0;
        break;
      }
      case FxOp::gated_residual_add: {
        const auto* params = std::get_if<FxGatedResidualAdd>(&op.parameters);
        valid = params && op.inputs.size() == 4u &&
                op.inputs[3] < static_cast<int64_t>(roles_.size()) &&
                params->gate_chunk >= 0;
        break;
      }
      case FxOp::mhc_pre: case FxOp::mhc_mix_stats: {
        const auto* params = std::get_if<FxMhcPre>(&op.parameters);
        valid = params && op.inputs.size() == 4u &&
                std::isfinite(params->rms_eps) && params->rms_eps > 0.0f &&
                std::isfinite(params->hc_pre_eps) && params->hc_pre_eps >= 0.0f &&
                std::isfinite(params->hc_sinkhorn_eps) && params->hc_sinkhorn_eps > 0.0f &&
                std::isfinite(params->post_mult) &&
                params->sinkhorn_iters >= 1 && params->sinkhorn_iters <= 128;
        break;
      }
      case FxOp::mhc_post:
        valid = op.inputs.size() == 4u && no_params;
        break;
      case FxOp::mhc_combine:
      case FxOp::grouped_linear:
        valid = op.inputs.size() == 2u && no_params;
        break;
      case FxOp::act_qdq_fp8_g32:
        valid = op.inputs.size() == 1u && no_params;
        break;
      case FxOp::engram_gate: {
        const auto* params = std::get_if<FxEngramGate>(&op.parameters);
        valid = params && op.inputs.size() == 3u &&
                std::isfinite(params->epsilon) && params->epsilon > 0.0f &&
                std::isfinite(params->clamp_value) && params->clamp_value > 0.0f;
        break;
      }
      case FxOp::rope_tail: {
        const auto* params = std::get_if<FxRopeTail>(&op.parameters);
        valid = params && op.inputs.size() == 3u &&
                params->rope_dim > 0 && (params->rope_dim % 2) == 0 &&
                (params->inverse == 0 || params->inverse == 1);
        break;
      }
      case FxOp::mhc_pre_res: case FxOp::mhc_pre_post:
      case FxOp::mhc_mix_post: case FxOp::mhc_mix_comb: {
        valid = op.inputs.size() == 1 && no_params && op.inputs[0] >= static_cast<int64_t>(roles_.size());
        if (valid) {
          const bool is_comb = (op.op == FxOp::mhc_pre_res || op.op == FxOp::mhc_mix_comb);
          auto& producers = is_comb ? mhc_res_producers : mhc_post_producers;
          const auto producer_op = operations_[op.inputs[0] - roles_.size()].op;
          const auto expected_prod = (op.op == FxOp::mhc_pre_res || op.op == FxOp::mhc_pre_post)
                                         ? FxOp::mhc_pre
                                         : FxOp::mhc_mix_stats;
          valid = (producer_op == expected_prod) &&
                  std::find(producers.begin(), producers.end(), op.inputs[0]) == producers.end();
          if (valid) producers.push_back(op.inputs[0]);
        }
        break;
      }
      case FxOp::silu_and_mul: {
        const auto* sm = std::get_if<FxSiluMul>(&op.parameters);
        valid = op.inputs.size() == 1 &&
                (no_params || (sm && std::isfinite(sm->clamp_limit) && sm->clamp_limit >= 0.0f));
        break;
      }
      case FxOp::swiglu_oai: {
        const auto* so = std::get_if<FxSwigluOai>(&op.parameters);
        valid = op.inputs.size() == 1 && so &&
                std::isfinite(so->alpha) && std::isfinite(so->limit) && so->limit >= 0.0f &&
                std::isfinite(so->up_bias);
        break;
      }
      case FxOp::apply_rope: {
        const auto* ar = std::get_if<FxApplyRope>(&op.parameters);
        valid = op.inputs.size() == 3 && ar && (ar->mode == 0 || ar->mode == 1);
        break;
      }
      case FxOp::copy: case FxOp::isnan: case FxOp::logical_not:
        valid = op.inputs.size() == 1 && no_params;
        break;
      case FxOp::gelu_and_mul:
        valid = op.inputs.size() == 1 && std::holds_alternative<FxGeluMul>(op.parameters);
        break;
      case FxOp::ewise_unary: {
        const auto* params = std::get_if<FxUnary>(&op.parameters);
        valid = op.inputs.size() == 1 && params && params->op_code >= 0 && params->op_code <= 11;
        break;
      }
      case FxOp::fused_residual: case FxOp::rotary_key: case FxOp::moe_router_ids: {
        valid = op.inputs.size() == 1 && no_params && op.inputs[0] >= static_cast<int64_t>(roles_.size());
        if (valid) {
          auto& producers = op.op == FxOp::fused_residual
                                ? residual_producers
                                : (op.op == FxOp::rotary_key ? rotary_producers : router_producers);
          const auto producer_op = operations_[op.inputs[0] - roles_.size()].op;
          const bool ok_producer = op.op == FxOp::fused_residual
              ? (producer_op == FxOp::fused_add_rms_norm)
              : (op.op == FxOp::rotary_key
                     ? (producer_op == FxOp::rotary || producer_op == FxOp::rotary_pos)
                     : (producer_op == FxOp::moe_router_topk));
          valid = ok_producer &&
                  std::find(producers.begin(), producers.end(), op.inputs[0]) == producers.end();
          if (valid) producers.push_back(op.inputs[0]);
        }
        break;
      }
      case FxOp::feature_slice: {
        const auto* params = std::get_if<FxSlice>(&op.parameters);
        valid = op.inputs.size() == 1 && params && params->start >= 0 && params->width > 0 && params->total > 0;
        break;
      }
      case FxOp::slice_dim: {
        const auto* params = std::get_if<FxSliceDim>(&op.parameters);
        valid = op.inputs.size() == 1 && params && params->start >= 0 && params->length > 0;
        break;
      }
      case FxOp::rotary: {
        const auto* params = std::get_if<FxRotary>(&op.parameters);
        valid = op.inputs.size() == 5 && params && params->context > 0 &&
                params->head_dim > 0 && params->rotary_dim > 0;
        break;
      }
      case FxOp::rotary_pos: {
        const auto* params = std::get_if<FxRotary>(&op.parameters);
        valid = op.inputs.size() == 4 && params && params->head_dim > 0 && params->rotary_dim > 0;
        break;
      }
      case FxOp::cast:
        valid = op.inputs.size() == 1 &&
                (std::holds_alternative<FxCast>(op.parameters) ||
                 std::holds_alternative<FxCastDtype>(op.parameters));
        break;
      case FxOp::concat:
        valid = op.inputs.size() >= 2 &&
                (no_params || std::holds_alternative<FxAxis>(op.parameters));
        break;
      case FxOp::reshape: {
        const auto* params = std::get_if<FxShape>(&op.parameters);
        valid = op.inputs.size() == 1 && params && params->dimensions.size() <= 5 &&
                std::all_of(params->dimensions.begin(), params->dimensions.end(), [](int64_t d) { return d > 0; });
        break;
      }
      case FxOp::expand: {
        const auto* params = std::get_if<FxShape>(&op.parameters);
        valid = op.inputs.size() == 1 && params && !params->dimensions.empty() && params->dimensions.size() <= 5;
        break;
      }
      case FxOp::transpose: {
        const auto* params = std::get_if<FxTranspose>(&op.parameters);
        valid = op.inputs.size() == 1 && params && params->dim0 >= 0 && params->dim1 >= 0 &&
                params->dim0 != params->dim1;
        break;
      }
      case FxOp::scalar_add: case FxOp::scalar_sub: case FxOp::scalar_mul: case FxOp::scalar_div: {
        const auto* params = std::get_if<FxScalar>(&op.parameters);
        valid = op.inputs.size() == 1 && params && std::isfinite(params->value);
        break;
      }
      case FxOp::scalar_eq: case FxOp::scalar_ne: case FxOp::scalar_lt:
      case FxOp::scalar_le: case FxOp::scalar_gt: case FxOp::scalar_ge: {
        const auto* params = std::get_if<FxScalar>(&op.parameters);
        valid = op.inputs.size() == 1 && params && !std::isnan(params->value);
        break;
      }
      case FxOp::sum_dim: case FxOp::mean_dim: case FxOp::amax_dim:
        valid = op.inputs.size() == 1 && std::holds_alternative<FxReduce>(op.parameters);
        break;
      case FxOp::softmax: case FxOp::log_softmax:
        valid = op.inputs.size() == 1 && std::holds_alternative<FxAxis>(op.parameters);
        break;
      case FxOp::layer_norm: {
        const auto* params = std::get_if<FxLayerNorm>(&op.parameters);
        valid = params && op.inputs.size() ==
                (1 + static_cast<size_t>(params->has_weight) + static_cast<size_t>(params->has_bias)) &&
                std::isfinite(params->epsilon) && params->epsilon > 0;
        break;
      }
      case FxOp::full_like:
        valid = op.inputs.size() == 1 && std::holds_alternative<FxConstant>(op.parameters);
        break;
      case FxOp::moe_router_topk: {
        const auto* params = std::get_if<FxMoeRouter>(&op.parameters);
        valid = params && op.inputs.size() == (1u + static_cast<size_t>(params->has_bias != 0)) &&
                params->top_k >= 1 && params->top_k <= 64 &&
                (params->scoring_mode >= 0 && params->scoring_mode <= 2) &&
                (params->renormalize == 0 || params->renormalize == 1) &&
                (params->has_bias == 0 || params->has_bias == 1) &&
                std::isfinite(params->routed_scale);
        break;
      }
      case FxOp::rank_sum: {
        const auto* params = std::get_if<FxRankSum>(&op.parameters);
        valid = op.inputs.size() == 1 && params && params->world_size >= 2 && params->world_size <= 8;
        if (valid) has_embedding_ = true;
        break;
      }
      case FxOp::fused_moe: {
        const auto* params = std::get_if<FxFusedMoe>(&op.parameters);
        const bool ok_inputs = params && (
            (params->quant_mode == 0 && op.inputs.size() == 5u) ||
            (params->quant_mode == 1 && op.inputs.size() == 7u) ||
            (params->quant_mode == 2 && (op.inputs.size() == 7u || op.inputs.size() == 9u)));
        valid = ok_inputs && params->quant_mode >= 0 && params->quant_mode <= 2 &&
                params->activation_mode >= 0 && params->activation_mode <= 4 &&
                params->ep_size >= 1 && params->ep_rank >= 0 && params->ep_rank < params->ep_size &&
                std::isfinite(params->clamp_limit) && params->clamp_limit >= 0.0f;
        if (valid) {
          has_embedding_ = true;
          if (params->quant_mode == 2) has_mxfp4_moe_ = true;
        }
        break;
      }
      case FxOp::gdn_attn: {
        const auto* params = std::get_if<FxGdnAttn>(&op.parameters);
        const size_t expected_in =
            9u + (params && params->has_bias != 0 ? 1u : 0u) +
            (params && params->fuse_gating != 0 ? 2u : 0u);
        valid = params && op.inputs.size() == expected_in &&
                (params->has_bias == 0 || params->has_bias == 1) &&
                (params->fuse_gating == 0 || params->fuse_gating == 1) &&
                (params->apply_silu == 0 || params->apply_silu == 1) &&
                (params->is_decode == 0 || params->is_decode == 1) &&
                (params->is_kda == 0 || params->is_kda == 1) &&
                std::isfinite(params->gate_lower_bound) &&
                params->num_k_heads >= 1 && params->num_v_heads >= params->num_k_heads &&
                params->num_v_heads % params->num_k_heads == 0 &&
                params->head_k_dim >= 1 && params->head_k_dim <= 128 &&
                params->head_v_dim >= 1 && std::isfinite(params->q_scale);
        if (valid) {
          const auto conv_id = op.inputs[1];
          const auto ssm_id = op.inputs[8];
          valid = conv_id < static_cast<int64_t>(roles_.size()) &&
                  ssm_id < static_cast<int64_t>(roles_.size()) &&
                  conv_id != ssm_id &&
                  !roles_[static_cast<size_t>(conv_id)] &&
                  !roles_[static_cast<size_t>(ssm_id)] &&
                  !rmw_input_mask_[static_cast<size_t>(conv_id)] &&
                  !rmw_input_mask_[static_cast<size_t>(ssm_id)];
          if (valid) {
            rmw_input_mask_[static_cast<size_t>(conv_id)] = true;
            rmw_input_mask_[static_cast<size_t>(ssm_id)] = true;
            rmw_aliased_inputs_.push_back(static_cast<size_t>(conv_id));
            rmw_aliased_inputs_.push_back(static_cast<size_t>(ssm_id));
            if (params->is_decode != 0) has_embedding_ = true;
          }
        }
        break;
      }
      case FxOp::dsv4_key_source_select: {
        const auto* params = std::get_if<FxDsv4KeySourceSelect>(&op.parameters);
        const bool hc = params && params->has_compressor != 0;
        const bool pl = params && params->pooled != 0;
        const size_t expected_in = hc ? (pl ? 19u : 16u) : 10u;
        valid = params && op.inputs.size() == expected_in &&
                (params->has_compressor == 0 || params->has_compressor == 1) &&
                (params->pooled == 0 || params->pooled == 1) &&
                (!pl || (hc && params->ratio > 1)) &&
                params->ratio >= 1 && params->top_k > 0 && (params->top_k % 64) == 0 &&
                params->sequences > 0 && params->slot_capacity >= 128 &&
                (params->slot_capacity % 128) == 0 &&
                std::isfinite(params->rms_eps) && params->rms_eps > 0.0f &&
                op.inputs[5] < static_cast<int64_t>(roles_.size()) &&
                roles_[static_cast<size_t>(op.inputs[5])] == kHostScalarMetaRole &&
                op.inputs[9] < static_cast<int64_t>(roles_.size()) &&
                roles_[static_cast<size_t>(op.inputs[9])] == 0;
        if (valid && hc) {
          const auto comp_id = static_cast<size_t>(op.inputs[15]);
          const auto idx_id = static_cast<size_t>(op.inputs[9]);
          valid = op.inputs[15] < static_cast<int64_t>(roles_.size()) &&
                  roles_[comp_id] == 0 && comp_id != idx_id &&
                  !rmw_input_mask_[comp_id] && !rmw_input_mask_[idx_id];
          if (valid) {
            rmw_input_mask_[comp_id] = true;
            rmw_input_mask_[idx_id] = true;
            rmw_aliased_inputs_.push_back(comp_id);
            rmw_aliased_inputs_.push_back(idx_id);
          }
          if (valid && pl) {
            const auto ckv_id = static_cast<size_t>(op.inputs[17]);
            const auto csc_id = static_cast<size_t>(op.inputs[18]);
            valid = op.inputs[17] < static_cast<int64_t>(roles_.size()) &&
                    op.inputs[18] < static_cast<int64_t>(roles_.size()) &&
                    roles_[ckv_id] == 0 && roles_[csc_id] == 0 && ckv_id != csc_id &&
                    !rmw_input_mask_[ckv_id] && !rmw_input_mask_[csc_id];
            if (valid) {
              rmw_input_mask_[ckv_id] = true;
              rmw_input_mask_[csc_id] = true;
              rmw_aliased_inputs_.push_back(ckv_id);
              rmw_aliased_inputs_.push_back(csc_id);
            }
          }
        }
        if (valid) has_embedding_ = true;
        break;
      }
      case FxOp::dsv4_sparse_attn: {
        const auto* params = std::get_if<FxDsv4SparseAttn>(&op.parameters);
        const bool hc = params && params->has_comp != 0;
        const size_t expected_in = hc ? 9u : 7u;
        const bool pow2_win = params && params->window_size >= 64 &&
                              (params->window_size & (params->window_size - 1)) == 0;
        valid = params && op.inputs.size() == expected_in &&
                (params->has_comp == 0 || params->has_comp == 1) &&
                params->sequences > 0 && pow2_win &&
                std::isfinite(params->softmax_scale) &&
                op.inputs[6] < static_cast<int64_t>(roles_.size()) &&
                roles_[static_cast<size_t>(op.inputs[6])] == 0 &&
                !rmw_input_mask_[static_cast<size_t>(op.inputs[6])];
        if (valid && hc) {
          valid = op.inputs[7] < static_cast<int64_t>(roles_.size()) &&
                  roles_[static_cast<size_t>(op.inputs[7])] == 0 &&
                  op.inputs[7] != op.inputs[6];
        }
        if (valid) {
          const auto pool_id = static_cast<size_t>(op.inputs[6]);
          rmw_input_mask_[pool_id] = true;
          rmw_aliased_inputs_.push_back(pool_id);
          has_embedding_ = true;
        }
        break;
      }
    }
    TORCH_CHECK(valid, "GaudiRT FX: invalid normalized node");
  }
  for (size_t s : rmw_aliased_inputs_) {
    TORCH_CHECK(!non_rmw_uses[s], "GaudiRT FX: RMW state pool input cannot be shared with other ops");
  }
  if (outputs_.empty()) outputs_.push_back(roles_.size() + operations_.size() - 1);
  std::vector<int64_t> unique_outputs = outputs_;
  std::sort(unique_outputs.begin(), unique_outputs.end());
  TORCH_CHECK(std::adjacent_find(unique_outputs.begin(), unique_outputs.end()) == unique_outputs.end(),
              "GaudiRT FX: duplicate program output");
  for (auto id : outputs_)
    TORCH_CHECK(id >= static_cast<int64_t>(roles_.size()) &&
                id < static_cast<int64_t>(roles_.size() + operations_.size()),
                "GaudiRT FX: output must be a program operation");
  rotary_cache_capacities_ = rotary_cache_capacities(roles_, operations_);
  rotary_cache_contexts_.resize(roles_.size());
  for (const auto& op : operations_) {
    if (op.op != FxOp::rotary) continue;
    const auto id = op.inputs[2];
    if (id < static_cast<int64_t>(roles_.size()) && rotary_cache_capacities_[id] > 0)
      rotary_cache_contexts_[id] = std::max(rotary_cache_contexts_[id], std::get<FxRotary>(op.parameters).context);
  }
  std::vector<bool> static_inputs(roles_.size(), false);
  const auto mark_weight = [&](int64_t id) {
    if (id >= 0 && id < static_cast<int64_t>(roles_.size()) && !roles_[id]) static_inputs[id] = true;
  };
  for (const auto& op : operations_) {
    switch (op.op) {
      case FxOp::linear:
        mark_weight(op.inputs[1]);
        if (op.inputs.size() == 3) mark_weight(op.inputs[2]);
        break;
      case FxOp::block_fp8_linear: case FxOp::fp8_linear: case FxOp::mxfp4_linear:
        mark_weight(op.inputs[1]);
        mark_weight(op.inputs[2]);
        if (op.inputs.size() == 4) mark_weight(op.inputs[3]);
        break;
      case FxOp::rms_norm: case FxOp::embedding: case FxOp::shard_embedding:
        if (op.inputs.size() >= 2) mark_weight(op.inputs[1]);
        break;
      case FxOp::fused_add_rms_norm: case FxOp::rms_norm_gated:
      case FxOp::rotary: case FxOp::rotary_pos:
        mark_weight(op.inputs[2]);
        break;
      case FxOp::adaln_modulate:
        if (op.inputs.size() == 4) mark_weight(op.inputs[3]);
        break;
      case FxOp::layer_norm:
        for (size_t idx = 1; idx < op.inputs.size(); ++idx) mark_weight(op.inputs[idx]);
        break;
      case FxOp::moe_router_topk:
        if (op.inputs.size() == 2) mark_weight(op.inputs[1]);
        break;
      case FxOp::mhc_pre: case FxOp::mhc_mix_stats:
        mark_weight(op.inputs[1]);
        mark_weight(op.inputs[2]);
        mark_weight(op.inputs[3]);
        break;
      case FxOp::engram_gate:
        mark_weight(op.inputs[2]);
        break;
      case FxOp::rope_tail:
      case FxOp::grouped_linear:
        mark_weight(op.inputs[1]);
        break;
      case FxOp::fused_moe:
        mark_weight(op.inputs[1]);
        mark_weight(op.inputs[2]);
        if (op.inputs.size() >= 7) {
          mark_weight(op.inputs[5]);
          mark_weight(op.inputs[6]);
        }
        if (op.inputs.size() == 9) {
          mark_weight(op.inputs[7]);
          mark_weight(op.inputs[8]);
        }
        break;
      case FxOp::gdn_attn:
        mark_weight(op.inputs[1]);
        mark_weight(op.inputs[2]);
        mark_weight(op.inputs[8]);
        for (size_t idx = 9; idx < op.inputs.size(); ++idx) mark_weight(op.inputs[idx]);
        break;
      case FxOp::dsv4_key_source_select: {
        const auto& p = std::get<FxDsv4KeySourceSelect>(op.parameters);
        for (size_t idx = 6; idx <= 9; ++idx) mark_weight(op.inputs[idx]);
        if (p.has_compressor) {
          for (size_t idx = 10; idx <= 15; ++idx) mark_weight(op.inputs[idx]);
          if (p.pooled) mark_weight(op.inputs[16]);
        }
        break;
      }
      case FxOp::dsv4_sparse_attn: {
        const auto& p = std::get<FxDsv4SparseAttn>(op.parameters);
        mark_weight(op.inputs[5]);
        mark_weight(op.inputs[6]);
        if (p.has_comp) mark_weight(op.inputs[7]);
        break;
      }
      default: break;
    }
  }
  for (size_t i = 0; i < static_inputs.size(); ++i)
    if (static_inputs[i]) static_input_indices_.push_back(i);
}

BucketProgram::~BucketProgram() {
  auto* cache = cached_contexts_.load(std::memory_order_relaxed);
  while (cache) {
    auto* next = cache->next;
    delete cache;
    cache = next;
  }
  auto* bindings = static_bindings_.load(std::memory_order_relaxed);
  while (bindings) {
    auto* next = bindings->next;
    delete bindings;
    bindings = next;
  }
}

void BucketProgram::initialize_geometry(c10::ArrayRef<at::Tensor> inputs) {
  std::vector<at::Tensor> input_vec(inputs.begin(), inputs.end());
  auto geometry = infer_fx_geometry(input_vec, roles_, operations_, outputs_);
  specs_ = std::move(geometry.specs);
  digest_ = std::move(geometry.digest);
  bool row_indep = has_dynamic_ && rmw_aliased_inputs_.empty();
  if (row_indep) {
    for (auto role : roles_) {
      if (role > 1) {
        row_indep = false;
        break;
      }
    }
  }
  if (row_indep) {
    for (const auto& op : operations_) {
      if (op.op == FxOp::gdn_attn || op.op == FxOp::fused_moe || op.op == FxOp::rotary ||
          op.op == FxOp::rank_sum ||
          (op.op == FxOp::gather_rows && specs_[op.inputs[0]].dynamic())) {
        row_indep = false;
        break;
      }
    }
  }
  is_row_independent_ = row_indep;
}

const BucketProgram::StaticBindings* BucketProgram::find_static_bindings(
    c10::ArrayRef<at::Tensor> inputs, const Context& ctx, synStreamHandle stream) const {
  for (auto* binding = static_bindings_.load(std::memory_order_acquire); binding; binding = binding->next) {
    if (binding->generation != ctx.generation || binding->stream != stream) continue;
    bool matches = true;
    for (const auto& cached : binding->inputs) {
      const auto& value = inputs[cached.index];
      const auto* impl = value.unsafeGetTensorImpl();
      if (impl != cached.tensor._unsafe_get_target() ||
          reinterpret_cast<uint64_t>(value.data_ptr()) != cached.address) {
        matches = false;
        break;
      }
      const auto& version = impl->version_counter();
      if (version.enabled() != cached.versioned ||
          (cached.versioned && version.current_version() != cached.version) ||
          (!cached.versioned && (!value.sizes().equals(specs_[cached.index].sizes) ||
                                 !value.strides().equals(cached.strides)))) {
        matches = false;
        break;
      }
    }
    if (matches) return binding;
  }
  return nullptr;
}

const BucketProgram::StaticBindings* BucketProgram::bind_static_inputs(
    c10::ArrayRef<at::Tensor> inputs, Context& ctx, synStreamHandle stream) {
  if (static_input_indices_.empty() || static_binding_count_.load(std::memory_order_relaxed) >= 64) return nullptr;
  auto binding = std::make_unique<StaticBindings>();
  binding->generation = ctx.generation;
  binding->stream = stream;
  binding->inputs.reserve(static_input_indices_.size());
  for (const auto index : static_input_indices_) {
    const auto& input = inputs[index];
    const auto& allocation = validated_program_input(input, ctx);
    const auto address = reinterpret_cast<uint64_t>(input.data_ptr());
    const auto base = reinterpret_cast<uint64_t>(input.storage().data());
    const uint64_t bytes = rotary_cache_capacities_[index] > 0
        ? rotary_cache_capacities_[index] * static_cast<uint64_t>(input.size(1)) * input.element_size()
        : input.nbytes();
    const auto storage = input.storage().nbytes();
    if (!input.is_contiguous() || address % BlockCachingAllocator::kAlignment != 0 || address < base ||
        address - base > storage || bytes > storage - (address - base)) return nullptr;
    for (const auto& other : binding->inputs)
      if (address < other.address + other.bytes && other.address < address + bytes) return nullptr;
    if (allocation.stream != stream) {
      if (allocation.kind == AllocationKind::graph) ctx.graph_pool->record_stream(address, stream);
      else ctx.allocator.record_stream(address, stream);
    }
    const auto& version = input.unsafeGetTensorImpl()->version_counter();
    binding->inputs.push_back({index,
        c10::weak_intrusive_ptr<at::TensorImpl, at::UndefinedTensorImpl>(input.getIntrusivePtr()),
        address, bytes, version.enabled() ? version.current_version() : 0, version.enabled(),
        version.enabled() ? std::vector<int64_t>{} : input.strides().vec()});
  }
  auto* head = static_bindings_.load(std::memory_order_acquire);
  do {
    binding->next = head;
  } while (!static_bindings_.compare_exchange_weak(head, binding.get(), std::memory_order_acq_rel,
                                                    std::memory_order_acquire));
  static_binding_count_.fetch_add(1, std::memory_order_relaxed);
  return binding.release();
}

ColdRecipe& BucketProgram::cached_recipe(Context& ctx, uint32_t bucket,
                                         const std::vector<int32_t>& meta_vals) {
  auto* head = cached_contexts_.load(std::memory_order_acquire);
  CachedContext* cached = nullptr;
  while (!cached) {
    for (auto* item = head; item; item = item->next) {
      if (item->generation == ctx.generation) {
        cached = item;
        break;
      }
    }
    if (cached) break;
    auto fresh = std::make_unique<CachedContext>(ctx.generation);
    fresh->next = head;
    if (cached_contexts_.compare_exchange_weak(head, fresh.get(), std::memory_order_acq_rel,
                                                std::memory_order_acquire))
      cached = fresh.release();
  }
  if (!meta_vals.empty()) {
    std::string mkey = std::to_string(bucket);
    for (int32_t v : meta_vals) {
      mkey += "_m";
      mkey += std::to_string(v);
    }
    {
      std::lock_guard mlock(cached->meta_mutex);
      auto found = cached->meta_recipes.find(mkey);
      if (found != cached->meta_recipes.end()) return *found->second;
    }
    std::lock_guard lock(ctx.cold_mutex);
    {
      std::lock_guard mlock(cached->meta_mutex);
      auto found = cached->meta_recipes.find(mkey);
      if (found != cached->meta_recipes.end()) return *found->second;
    }
    auto* compiled = &recipe(ctx, bucket, meta_vals);
    {
      std::lock_guard mlock(cached->meta_mutex);
      cached->meta_recipes.emplace(std::move(mkey), compiled);
    }
    return *compiled;
  }
  if (std::has_single_bit(bucket) && bucket <= static_cast<uint32_t>(kMaxBucketRows)) {
    auto& slot = cached->recipes[std::countr_zero(bucket)];
    auto* result = slot.load(std::memory_order_acquire);
    if (!result) {
      std::lock_guard lock(ctx.cold_mutex);
      result = slot.load(std::memory_order_relaxed);
      if (!result) {
        result = &recipe(ctx, bucket, meta_vals);
        slot.store(result, std::memory_order_release);
      }
    }
    return *result;
  }
  std::lock_guard lock(ctx.cold_mutex);
  auto found = cached->extra_recipes.find(bucket);
  if (found != cached->extra_recipes.end()) return *found->second;
  auto* compiled = &recipe(ctx, bucket, meta_vals);
  cached->extra_recipes.emplace(bucket, compiled);
  return *compiled;
}

ColdRecipe& BucketProgram::recipe(Context& ctx, uint32_t bucket,
                                  const std::vector<int32_t>& meta_vals) {
  std::string meta_suffix;
  for (int32_t v : meta_vals) {
    meta_suffix += "_m";
    meta_suffix += std::to_string(v);
  }
  const auto prefix = "g" + digest_.substr(0, 12) + "_b" + std::to_string(bucket) + meta_suffix;
  const auto key = "fx_program_" + digest_ + "_b" + std::to_string(bucket) + meta_suffix;
  auto found = ctx.cold_recipes.find(key);
  if (found != ctx.cold_recipes.end()) return *found->second;
  std::unordered_map<size_t, int32_t> host_meta_val;
  TORCH_CHECK(meta_vals.size() == host_meta_indices_.size(), "GaudiRT FX: host meta count mismatch");
  for (size_t k = 0; k < host_meta_indices_.size(); ++k) {
    host_meta_val.emplace(host_meta_indices_[k], meta_vals[k]);
  }
  std::unordered_map<size_t, uint64_t> index_cache_view_rows;
  for (const auto& op : operations_) {
    if (op.op != FxOp::dsv4_key_source_select) continue;
    const auto& p = std::get<FxDsv4KeySourceSelect>(op.parameters);
    const int32_t ib = host_meta_val.at(static_cast<size_t>(op.inputs[5]));
    TORCH_CHECK(ib >= 128 && (ib % 128) == 0 && ib <= p.slot_capacity,
                "GaudiRT FX: invalid dsv4 index_bucket=", ib, " (slot_capacity=", p.slot_capacity, ")");
    const uint64_t vr = (static_cast<uint64_t>(p.sequences) - 1ULL) *
                            static_cast<uint64_t>(p.slot_capacity) +
                        static_cast<uint64_t>(ib);
    const auto idx_id = static_cast<size_t>(op.inputs[9]);
    auto [it, inserted] = index_cache_view_rows.emplace(idx_id, vr);
    TORCH_CHECK(inserted || it->second == vr,
                "GaudiRT FX: shared index_cache requires consistent index_bucket within a segment");
  }
  const auto row_count_slot = roles_.size() + outputs_.size();
  const auto mxfp4_lut_slot = row_count_slot + static_cast<size_t>(has_embedding_);
  const auto rmw_base_slot = mxfp4_lut_slot + static_cast<size_t>(has_mxfp4_moe_);
  auto compiled = std::make_unique<ColdRecipe>(rmw_base_slot + rmw_aliased_inputs_.size());
  {
    SynapseGraphBuilder builder(prefix, *compiled);
    std::vector<synTensor> values(specs_.size(), nullptr);
    auto tensor_nd = [&](synDataType type, const std::vector<uint64_t>& dims, int slot) {
      return builder.tensor(type, dims, slot);
    };
    auto tensor = [&](synDataType type, uint64_t fcd, uint64_t rows, int slot,
                      uint32_t rank = 2, uint64_t depth = 1) {
      std::vector<uint64_t> dims{fcd};
      if (rank >= 2) dims.push_back(rows);
      if (rank == 3) dims.push_back(depth);
      return tensor_nd(type, dims, slot);
    };
    auto tensor_from_spec = [&](const TensorSpec& spec, int slot) {
      const auto type = spec.dtype == at::kFloat8_e4m3fn
                            ? syn_type_fp8_143
                            : (spec.dtype == at::kByte ? syn_type_uint8 : cast_type(spec.dtype).syn);
      return tensor_nd(type, spec.synapse_sizes(bucket), slot);
    };
    auto node = [&](std::vector<synTensor> in, synTensor out, NodeParameters params,
                    std::string guid) {
      builder.node(NodeSpec{std::move(guid), std::move(in), {out}, std::move(params)});
    };
    std::vector<bool> role_used(roles_.size(), false);
    for (const auto& op : operations_) {
      size_t limit = op.inputs.size();
      if (op.op == FxOp::fused_moe) {
        const auto& fm = std::get<FxFusedMoe>(op.parameters);
        if (fm.quant_mode == 2) {
          const uint64_t hidden_m = static_cast<uint64_t>(specs_[op.inputs[0]].sizes[1]);
          const uint64_t local_e = static_cast<uint64_t>(specs_[op.inputs[1]].sizes[0]);
          const uint64_t inter_m = static_cast<uint64_t>(specs_[op.inputs[1]].sizes[2]) / 2ULL;
          const uint64_t top_k_m = static_cast<uint64_t>(specs_[op.inputs[4]].sizes[1]);
          const uint64_t u_ep = static_cast<uint64_t>(std::max<int64_t>(1, fm.ep_size));
          const bool use_mme_3d =
              select_mxfp4_mme_3d(bucket, top_k_m, local_e * u_ep, hidden_m, inter_m);
          if (!use_mme_3d && limit > 7) limit = 7;
        }
      }
      for (size_t k = 0; k < limit; ++k) {
        if (op.op == FxOp::dsv4_key_source_select) {
          if (k == 5) continue;
          if (k == 4 && !std::get<FxDsv4KeySourceSelect>(op.parameters).pooled) continue;
        }
        const int64_t inp = op.inputs[k];
        if (inp >= 0 && static_cast<size_t>(inp) < roles_.size()) {
          role_used[static_cast<size_t>(inp)] = true;
        }
      }
    }
    for (int64_t out_id : outputs_) {
      if (out_id >= 0 && static_cast<size_t>(out_id) < roles_.size()) {
        role_used[static_cast<size_t>(out_id)] = true;
      }
    }
    for (size_t i = 0; i < roles_.size(); ++i) {
      if (!role_used[i] || roles_[i] == kHostScalarMetaRole) continue;
      const auto& spec = specs_[i];
      if (rotary_cache_capacities_[i] > 0) {
        const auto width = static_cast<uint64_t>(spec.sizes[1]);
        values[i] = builder.tensor(cast_type(spec.dtype).syn, {width, rotary_cache_capacities_[i]}, i);
      } else if (auto it = index_cache_view_rows.find(i); it != index_cache_view_rows.end()) {
        values[i] = builder.tensor(syn_type_bf16,
                                   {static_cast<uint64_t>(spec.sizes[1]), it->second},
                                   static_cast<int>(i));
      } else {
        values[i] = tensor_from_spec(spec, i);
      }
    }
    const auto row_count = has_embedding_ ?
        tensor_nd(syn_type_int32, {1}, static_cast<int>(row_count_slot)) : nullptr;
    const auto mxfp4_lut = has_mxfp4_moe_ ?
        tensor_nd(syn_type_bf16, {512}, static_cast<int>(mxfp4_lut_slot)) : nullptr;
    size_t rmw_cursor = 0;
    std::unordered_map<int64_t, synTensor> adaln_idx_i32_cache;
    auto resolve_adaln_idx_i32 = [&](int64_t idx_id) -> synTensor {
      if (specs_[idx_id].dtype == at::kInt) return values[idx_id];
      auto it = adaln_idx_i32_cache.find(idx_id);
      if (it != adaln_idx_i32_cache.end()) return it->second;
      auto cast = emit_cast(builder, values[idx_id], specs_[idx_id].synapse_sizes(bucket),
                            at::kLong, at::kInt);
      adaln_idx_i32_cache.emplace(idx_id, cast);
      return cast;
    };
    synTensor dsv4_valid_1d = nullptr;
    auto get_dsv4_valid_1d = [&]() -> synTensor {
      if (dsv4_valid_1d) return dsv4_valid_1d;
      auto row_idx = builder.tensor(syn_type_int32, {bucket}, -1);
      ns_RangeKernel::Params rp{};
      rp.start.i = 0;
      rp.limit.i = static_cast<int32_t>(bucket);
      rp.delta.i = 1;
      builder.node(NodeSpec{"range_i32", {}, {row_idx}, rp});
      auto rc_b = emit_broadcast_to(builder, row_count, syn_type_int32, {1ULL}, {bucket});
      dsv4_valid_1d = builder.tensor(syn_type_uint8, {bucket}, -1);
      builder.node(NodeSpec{"less_fwd_i32", {row_idx, rc_b}, {dsv4_valid_1d}, {}});
      return dsv4_valid_1d;
    };
    std::unordered_map<uint64_t, synTensor> dsv4_masked_i32_cache;
    auto resolve_dsv4_i32 = [&](int64_t tid, int32_t pad_val) -> synTensor {
      const uint64_t ckey = (static_cast<uint64_t>(tid) << 32) |
                            static_cast<uint64_t>(static_cast<uint32_t>(pad_val));
      auto it = dsv4_masked_i32_cache.find(ckey);
      if (it != dsv4_masked_i32_cache.end()) return it->second;
      synTensor base = resolve_adaln_idx_i32(tid);
      auto pad_vec = emit_constant(builder, at::kInt, {bucket}, 0.f, pad_val, true);
      auto masked = builder.tensor(syn_type_int32, {bucket}, -1);
      builder.node(NodeSpec{"where_fwd_i32", {get_dsv4_valid_1d(), base, pad_vec}, {masked}, {}});
      dsv4_masked_i32_cache.emplace(ckey, masked);
      return masked;
    };
    for (size_t i = 0; i < operations_.size(); ++i) {
      const auto& op = operations_[i];
      const auto id = roles_.size() + i;
      if (op.op == FxOp::fused_residual || op.op == FxOp::rotary_key || op.op == FxOp::moe_router_ids ||
          op.op == FxOp::mhc_pre_res || op.op == FxOp::mhc_pre_post ||
          op.op == FxOp::mhc_mix_post || op.op == FxOp::mhc_mix_comb) {
        TORCH_CHECK(values[id], "GaudiRT FX: missing secondary result tensor");
        continue;
      }
      if ((op.op == FxOp::feature_slice || op.op == FxOp::slice_dim) && values[id]) continue;
      const auto& spec = specs_[id];
      const auto type = cast_type(spec.dtype);
      const uint64_t width = spec.sizes.back();
      const auto output = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(id));
      const int slot = output == outputs_.end() ? -1 :
          static_cast<int>(roles_.size() + std::distance(outputs_.begin(), output));
      values[id] = tensor_from_spec(spec, slot);
      if (op.op == FxOp::transpose) {
        const auto& transpose = std::get<FxTranspose>(op.parameters);
        synTransposeParams params{};
        params.tensorDim = spec.sizes.size();
        for (unsigned dim = 0; dim < params.tensorDim; ++dim)
          params.permutation[dim] = static_cast<TransposePermutationDim>(dim);
        std::swap(params.permutation[params.tensorDim - 1 - transpose.dim0],
                  params.permutation[params.tensorDim - 1 - transpose.dim1]);
        node({values[op.inputs[0]]}, values[id], params, "transpose");
        continue;
      }
      if (op.op == FxOp::reshape || op.op == FxOp::copy) {
        node({values[op.inputs[0]]}, values[id], std::monostate{}, "reshape");
        continue;
      }
      if (op.op == FxOp::expand) {
        const auto src_dims = specs_[op.inputs[0]].synapse_sizes(bucket);
        const auto dst_dims = spec.synapse_sizes(bucket);
        if (src_dims == dst_dims) {
          emit_cast(builder, values[op.inputs[0]], dst_dims, spec.dtype, spec.dtype, values[id]);
        } else {
          emit_broadcast_to(builder, values[op.inputs[0]], type.syn, src_dims, dst_dims, values[id]);
        }
        continue;
      }
      if (op.op == FxOp::bmm) {
        synGEMMParams params{false, false};
        node({values[op.inputs[0]], values[op.inputs[1]]}, values[id], params, "batch_gemm");
        continue;
      }
      if (op.op == FxOp::gather_rows) {
        const auto& src_spec = specs_[op.inputs[0]];
        const auto& idx_spec = specs_[op.inputs[1]];
        ns_GatherKernel::ParamsV2 params{};
        params.axis = static_cast<unsigned int>(src_spec.sizes.size() - 1);
        params.batchDims = 0;
        const auto guid = "gather_fwd_" + std::string(type.name);
        auto idx = values[op.inputs[1]];
        const auto idx_syn_dims = idx_spec.synapse_sizes(bucket);
        if (idx_spec.dtype == at::kLong) {
          idx = emit_cast(builder, idx, idx_syn_dims, at::kLong, at::kInt);
        }
        if (!src_spec.dynamic() && src_spec.sizes[0] > 0) {
          auto zero_i = emit_constant(builder, at::kInt, idx_syn_dims, 0.f, 0, true);
          auto max_i = emit_constant(builder, at::kInt, idx_syn_dims, 0.f, src_spec.sizes[0] - 1, true);
          auto ge_zero = builder.tensor(syn_type_int32, idx_syn_dims, -1);
          auto clamped = builder.tensor(syn_type_int32, idx_syn_dims, -1);
          node({idx, zero_i}, ge_zero, std::monostate{}, "max_fwd_i32");
          node({ge_zero, max_i}, clamped, std::monostate{}, "min_fwd_i32");
          idx = clamped;
        }
        node({values[op.inputs[0]], idx}, values[id], params, guid.c_str());
        continue;
      }
      if (op.op == FxOp::cast) {
        emit_cast(builder, values[op.inputs[0]], spec.synapse_sizes(bucket),
                  specs_[op.inputs[0]].dtype, spec.dtype, values[id]);
        continue;
      }
      if (op.op == FxOp::concat) {
        std::vector<synTensor> inputs;
        for (auto input : op.inputs) inputs.push_back(values[input]);
        const int64_t pt_dim = std::holds_alternative<FxAxis>(op.parameters)
                                   ? std::get<FxAxis>(op.parameters).dim
                                   : static_cast<int64_t>(spec.sizes.size()) - 1;
        const int64_t resolved = pt_dim < 0 ? pt_dim + static_cast<int64_t>(spec.sizes.size()) : pt_dim;
        synConcatenateParams params{static_cast<unsigned int>(spec.sizes.size() - 1 - resolved)};
        node(inputs, values[id], params, "concat");
        continue;
      }
      if (op.op == FxOp::embedding) {
        // Token values were validated at the FX boundary. Mask only the
        // unused bucket rows before gather; the external input stays bound.
        auto tok_src = values[op.inputs[0]];
        if (specs_[op.inputs[0]].dtype == at::kLong) {
          tok_src = emit_cast(builder, tok_src, {bucket}, at::kLong, at::kInt);
        }
        auto input = tensor_nd(syn_type_int32, {1, bucket}, -1);
        auto masked = tensor_nd(syn_type_int32, {bucket}, -1);
        auto status = tensor_nd(syn_type_int32, {bucket}, -1);
        node({tok_src}, input, std::monostate{}, "reshape");
        builder.node(NodeSpec{"gk_scheduler_tokens_i32_v1", {input, row_count},
                              {masked, status}, int32_t{1}});
        ns_GatherKernel::ParamsV2 params{};
        params.axis = 1;
        params.batchDims = 0;
        const auto guid = "gather_fwd_" + std::string(type.name);
        node({values[op.inputs[1]], masked}, values[id], params, guid.c_str());
        continue;
      }
      if (op.op == FxOp::shard_embedding) {
        lower_shard_embedding(builder, op, spec, bucket, row_count, values, values[id]);
        continue;
      }
      if (op.op == FxOp::rotary) {
        const auto& rotary = std::get<FxRotary>(op.parameters);
        size_t key_id = specs_.size();
        for (size_t j = i + 1; j < operations_.size(); ++j)
          if (operations_[j].op == FxOp::rotary_key && operations_[j].inputs[0] == static_cast<int64_t>(id))
            key_id = roles_.size() + j;
        const auto key_output = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(key_id));
        const int key_slot = key_output == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), key_output));
        auto key = tensor(type.syn, specs_[op.inputs[1]].sizes[1], bucket, key_slot);
        if (key_id < values.size()) values[key_id] = key;
        RotaryParameters params{
            static_cast<int32_t>(rotary.head_dim), static_cast<int32_t>(rotary.rotary_dim), rotary.neox};
        builder.node(NodeSpec{"gk_rotary_bf16_v1",
                              {values[op.inputs[0]], values[op.inputs[1]], values[op.inputs[3]],
                               values[op.inputs[2]], values[op.inputs[4]]},
                              {values[id], key}, params});
        continue;
      }
      if (op.op == FxOp::rotary_pos) {
        const auto& rotary = std::get<FxRotary>(op.parameters);
        size_t key_id = specs_.size();
        for (size_t j = i + 1; j < operations_.size(); ++j)
          if (operations_[j].op == FxOp::rotary_key && operations_[j].inputs[0] == static_cast<int64_t>(id))
            key_id = roles_.size() + j;
        const auto key_output = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(key_id));
        const int key_slot = key_output == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), key_output));
        const auto k_syn_dims = specs_[op.inputs[1]].synapse_sizes(bucket);
        auto key = tensor_nd(type.syn, k_syn_dims, key_slot);
        if (key_id < values.size()) values[key_id] = key;
        emit_rotary_pos(builder, values[op.inputs[0]], values[op.inputs[1]], values[op.inputs[2]],
                        values[op.inputs[3]], values[id], key, spec.synapse_sizes(bucket), k_syn_dims,
                        specs_[op.inputs[3]].dtype, bucket,
                        static_cast<int32_t>(rotary.head_dim),
                        static_cast<int32_t>(rotary.rotary_dim), rotary.neox);
        continue;
      }
      if (op.op == FxOp::fused_add_rms_norm) {
        size_t residual_id = specs_.size();
        for (size_t j = i + 1; j < operations_.size(); ++j)
          if (operations_[j].op == FxOp::fused_residual && operations_[j].inputs[0] == static_cast<int64_t>(id))
            residual_id = roles_.size() + j;
        const auto residual_output = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(residual_id));
        const int residual_slot = residual_output == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), residual_output));
        const auto syn_dims = spec.synapse_sizes(bucket);
        auto residual = tensor_nd(type.syn, syn_dims, residual_slot);
        if (residual_id < values.size()) values[residual_id] = residual;
        const auto& rms = std::get<FxRmsNorm>(op.parameters);
        emit_rms_norm(builder, values[op.inputs[0]], values[op.inputs[1]], values[op.inputs[2]],
                      values[id], residual, syn_dims, rms.epsilon, rms.weight_offset);
        continue;
      }
      if (op.op == FxOp::feature_slice) {
        lower_feature_slice(builder, i, roles_, operations_, outputs_, specs_, bucket, values);
        continue;
      }
      if (op.op == FxOp::slice_dim) {
        lower_slice_dim(builder, i, roles_, operations_, outputs_, specs_, bucket, values);
        continue;
      }
      if (op.op == FxOp::scalar_add || op.op == FxOp::scalar_sub ||
          op.op == FxOp::scalar_mul || op.op == FxOp::scalar_div) {
        lower_scalar_arith(builder, op, spec, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::scalar_eq || op.op == FxOp::scalar_ne || op.op == FxOp::scalar_lt ||
          op.op == FxOp::scalar_le || op.op == FxOp::scalar_gt || op.op == FxOp::scalar_ge) {
        lower_scalar_cmp(builder, op, specs_[op.inputs[0]], spec, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::ewise_unary) {
        const auto& u = std::get<FxUnary>(op.parameters);
        emit_ewise_unary(builder, values[op.inputs[0]], values[id], spec.dtype,
                         spec.synapse_sizes(bucket), u.op_code, u.alpha, u.beta);
        continue;
      }
      if (op.op == FxOp::isnan) {
        emit_isnan(builder, values[op.inputs[0]], values[id], specs_[op.inputs[0]].dtype);
        continue;
      }
      if (op.op == FxOp::logical_not) {
        emit_logical_not(builder, values[op.inputs[0]], values[id]);
        continue;
      }
      if (op.op == FxOp::full_like) {
        const auto& c = std::get<FxConstant>(op.parameters);
        emit_constant(builder, spec.dtype, spec.synapse_sizes(bucket),
                      c.float_value, c.int_value, c.is_integral, values[id]);
        continue;
      }
      if (op.op == FxOp::add || op.op == FxOp::sub || op.op == FxOp::mul || op.op == FxOp::div ||
          op.op == FxOp::minimum || op.op == FxOp::maximum ||
          op.op == FxOp::eq || op.op == FxOp::ne || op.op == FxOp::lt ||
          op.op == FxOp::le || op.op == FxOp::gt || op.op == FxOp::ge ||
          op.op == FxOp::logical_and || op.op == FxOp::logical_or ||
          op.op == FxOp::bitwise_and || op.op == FxOp::bitwise_or) {
        lower_binary_arith(builder, op, spec, specs_, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::where) {
        emit_where(builder, values[op.inputs[0]], values[op.inputs[1]], values[op.inputs[2]],
                   values[id], spec.dtype, specs_[op.inputs[0]].synapse_sizes(bucket),
                   specs_[op.inputs[1]].synapse_sizes(bucket),
                   specs_[op.inputs[2]].synapse_sizes(bucket), spec.synapse_sizes(bucket));
        continue;
      }
      if (op.op == FxOp::rms_norm) {
        const auto& rms = std::get<FxRmsNorm>(op.parameters);
        synTensor w = op.inputs.size() == 2 ? values[op.inputs[1]] : nullptr;
        emit_generic_rms_norm(builder, values[op.inputs[0]], w, values[id],
                              spec.dtype, spec.synapse_sizes(bucket), rms.epsilon, rms.weight_offset);
        continue;
      }
      if (op.op == FxOp::rms_norm_gated) {
        lower_rms_norm_gated(builder, op, specs_, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::adaln_modulate) {
        const auto& p = std::get<FxAdalnModulate>(op.parameters);
        synTensor gamma = p.has_gamma ? values[op.inputs[3]] : nullptr;
        emit_adaln_modulate(builder, values[op.inputs[0]], values[op.inputs[1]],
                            resolve_adaln_idx_i32(op.inputs[2]), gamma, values[id],
                            spec.synapse_sizes(bucket), p.epsilon,
                            p.shift_chunk, p.scale_chunk, p.has_gamma);
        continue;
      }
      if (op.op == FxOp::gated_residual_add) {
        const auto& p = std::get<FxGatedResidualAdd>(op.parameters);
        emit_gated_residual_add(builder, values[op.inputs[0]], values[op.inputs[1]],
                                values[op.inputs[2]], resolve_adaln_idx_i32(op.inputs[3]), values[id],
                                spec.synapse_sizes(bucket), p.gate_chunk);
        continue;
      }
      if (op.op == FxOp::mhc_pre) {
        const auto& p = std::get<FxMhcPre>(op.parameters);
        const auto& in_spec = specs_[op.inputs[0]];
        const uint64_t rows = in_spec.dynamic() ? static_cast<uint64_t>(bucket)
                                                : static_cast<uint64_t>(in_spec.sizes[0]);
        size_t res_id = specs_.size(), post_id = specs_.size();
        for (size_t j = i + 1; j < operations_.size(); ++j) {
          if (operations_[j].inputs.size() == 1 && operations_[j].inputs[0] == static_cast<int64_t>(id)) {
            if (operations_[j].op == FxOp::mhc_pre_res) res_id = roles_.size() + j;
            if (operations_[j].op == FxOp::mhc_pre_post) post_id = roles_.size() + j;
          }
        }
        const auto res_out = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(res_id));
        const int res_slot = res_out == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), res_out));
        auto res_tensor = tensor_nd(syn_type_float, {16ULL, rows}, res_slot);
        if (res_id < values.size()) values[res_id] = res_tensor;

        const auto post_out = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(post_id));
        const int post_slot = post_out == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), post_out));
        auto post_tensor = tensor_nd(syn_type_float, {4ULL, rows}, post_slot);
        if (post_id < values.size()) values[post_id] = post_tensor;

        emit_mhc_pre(builder, values[op.inputs[0]], values[op.inputs[1]],
                     values[op.inputs[2]], values[op.inputs[3]],
                     values[id], res_tensor, post_tensor, rows, width,
                     p.rms_eps, p.hc_pre_eps, p.hc_sinkhorn_eps, p.post_mult, p.sinkhorn_iters);
        continue;
      }
      if (op.op == FxOp::mhc_post) {
        const auto& in_spec = specs_[op.inputs[0]];
        const uint64_t rows = in_spec.dynamic() ? static_cast<uint64_t>(bucket)
                                                : static_cast<uint64_t>(in_spec.sizes[0]);
        emit_mhc_post(builder, values[op.inputs[0]], values[op.inputs[1]],
                      values[op.inputs[2]], values[op.inputs[3]], values[id],
                      rows, static_cast<uint64_t>(in_spec.sizes[1]));
        continue;
      }
      if (op.op == FxOp::act_qdq_fp8_g32) {
        emit_act_qdq_fp8_g32(builder, values[op.inputs[0]], values[id], spec.synapse_sizes(bucket));
        continue;
      }
      if (op.op == FxOp::mhc_mix_stats) {
        const auto& p = std::get<FxMhcPre>(op.parameters);
        size_t post_id = specs_.size(), comb_id = specs_.size();
        for (size_t j = i + 1; j < operations_.size(); ++j) {
          if (operations_[j].inputs.size() == 1 && operations_[j].inputs[0] == static_cast<int64_t>(id)) {
            if (operations_[j].op == FxOp::mhc_mix_post) post_id = roles_.size() + j;
            if (operations_[j].op == FxOp::mhc_mix_comb) comb_id = roles_.size() + j;
          }
        }
        const auto post_out = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(post_id));
        const int post_slot = post_out == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), post_out));
        auto post_tensor = tensor_nd(syn_type_float, {4ULL, bucket}, post_slot);
        if (post_id < values.size()) values[post_id] = post_tensor;

        const auto comb_out = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(comb_id));
        const int comb_slot = comb_out == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), comb_out));
        auto comb_tensor = tensor_nd(syn_type_float, {16ULL, bucket}, comb_slot);
        if (comb_id < values.size()) values[comb_id] = comb_tensor;

        const bool fn_bf16_pair = (specs_[op.inputs[1]].dtype == at::kBFloat16);
        const uint64_t stream_w = static_cast<uint64_t>(specs_[op.inputs[0]].sizes[1]) / 4ULL;
        emit_mhc_mix_stats(builder, values[op.inputs[0]], values[op.inputs[1]], fn_bf16_pair,
                           values[op.inputs[2]], values[op.inputs[3]],
                           values[id], post_tensor, comb_tensor, bucket, stream_w,
                           p.rms_eps, p.hc_pre_eps, p.hc_sinkhorn_eps, p.post_mult, p.sinkhorn_iters);
        continue;
      }
      if (op.op == FxOp::mhc_combine) {
        emit_mhc_combine(builder, values[op.inputs[0]], values[op.inputs[1]], values[id],
                         bucket, width);
        continue;
      }
      if (op.op == FxOp::engram_gate) {
        const auto& p = std::get<FxEngramGate>(op.parameters);
        emit_engram_gate_fx(builder, values[op.inputs[0]], values[op.inputs[1]],
                            values[op.inputs[2]], values[id], bucket, width,
                            p.epsilon, p.clamp_value);
        continue;
      }
      if (op.op == FxOp::rope_tail) {
        const auto& p = std::get<FxRopeTail>(op.parameters);
        synTensor pos_t = has_embedding_ ? resolve_dsv4_i32(op.inputs[2], 0)
                                         : resolve_adaln_idx_i32(op.inputs[2]);
        emit_rope_tail(builder, values[op.inputs[0]], values[op.inputs[1]],
                       pos_t, values[id], spec.synapse_sizes(bucket),
                       at::kInt, p.rope_dim, p.inverse);
        continue;
      }
      if (op.op == FxOp::grouped_linear) {
        const auto& in_s = specs_[op.inputs[0]];
        const auto& w_s = specs_[op.inputs[1]];
        emit_grouped_linear(builder, values[op.inputs[0]], values[op.inputs[1]], values[id],
                            bucket, static_cast<uint64_t>(in_s.sizes[1]),
                            static_cast<uint64_t>(in_s.sizes[2]),
                            static_cast<uint64_t>(w_s.sizes[1]));
        continue;
      }
      if (op.op == FxOp::silu_and_mul || op.op == FxOp::gelu_and_mul) {
        const bool is_gelu = op.op == FxOp::gelu_and_mul;
        const int32_t approx = is_gelu ? std::get<FxGeluMul>(op.parameters).approximate : 0;
        const auto* sm = is_gelu ? nullptr : std::get_if<FxSiluMul>(&op.parameters);
        const float clamp_limit = sm ? sm->clamp_limit : 0.0f;
        emit_gated_mul(builder, is_gelu, approx, values[op.inputs[0]], values[id],
                       specs_[op.inputs[0]].synapse_sizes(bucket), spec.synapse_sizes(bucket),
                       clamp_limit);
        continue;
      }
      if (op.op == FxOp::swiglu_oai) {
        const auto& so = std::get<FxSwigluOai>(op.parameters);
        const auto in_dims = specs_[op.inputs[0]].synapse_sizes(bucket);
        const auto out_dims = spec.synapse_sizes(bucket);
        const uint64_t in_w = in_dims[0];
        const uint64_t out_w = out_dims[0];
        uint64_t rows = 1;
        for (size_t d = 1; d < in_dims.size(); ++d) rows *= in_dims[d];
        struct SwigluOaiParams {
          float alpha;
          float limit;
          float up_bias;
        } op_p{so.alpha, so.limit, so.up_bias};
        synTensor src = values[op.inputs[0]];
        synTensor dst = values[id];
        if (in_dims.size() != 2) {
          auto src_2d = builder.tensor(syn_type_bf16, {in_w, rows}, -1);
          auto dst_2d = builder.tensor(syn_type_bf16, {out_w, rows}, -1);
          builder.node(NodeSpec{"reshape", {src}, {src_2d}, {}});
          builder.node(NodeSpec{"gk_swiglu_oai_bf16_v1", {src_2d}, {dst_2d}, pack_node_params(op_p)});
          builder.node(NodeSpec{"reshape", {dst_2d}, {dst}, {}});
        } else {
          builder.node(NodeSpec{"gk_swiglu_oai_bf16_v1", {src}, {dst}, pack_node_params(op_p)});
        }
        continue;
      }
      if (op.op == FxOp::apply_rope) {
        const auto& ar = std::get<FxApplyRope>(op.parameters);
        const auto& x_spec = specs_[op.inputs[0]];
        const auto& s_spec = specs_[op.inputs[1]];
        const auto& c_spec = specs_[op.inputs[2]];
        synTensor sin_t = values[op.inputs[1]];
        synTensor cos_t = values[op.inputs[2]];
        if (s_spec.dtype != x_spec.dtype) {
          sin_t = emit_cast(builder, sin_t, s_spec.synapse_sizes(bucket), s_spec.dtype, x_spec.dtype);
        }
        if (c_spec.dtype != x_spec.dtype) {
          cos_t = emit_cast(builder, cos_t, c_spec.synapse_sizes(bucket), c_spec.dtype, x_spec.dtype);
        }
        struct RopeSt2Params {
          uint32_t offset;
          uint32_t mode;
        } rp{0u, static_cast<uint32_t>(ar.mode == 1 ? 1u : 0u)};
        const std::string guid = (x_spec.dtype == at::kBFloat16)
            ? "rotary_pos_embedding_fwd_bf16"
            : "rotary_pos_embedding_fwd_f32";
        builder.node(NodeSpec{guid, {values[op.inputs[0]], sin_t, cos_t}, {values[id]},
                              pack_node_params(rp)});
        continue;
      }
      if (op.op == FxOp::sum_dim || op.op == FxOp::mean_dim || op.op == FxOp::amax_dim) {
        const auto& r = std::get<FxReduce>(op.parameters);
        emit_reduction(builder, op.op, values[op.inputs[0]], values[id], spec.dtype,
                       specs_[op.inputs[0]].synapse_sizes(bucket), spec.synapse_sizes(bucket),
                       r.dim, r.keepdim);
        continue;
      }
      if (op.op == FxOp::softmax || op.op == FxOp::log_softmax) {
        const auto& ax = std::get<FxAxis>(op.parameters);
        emit_softmax(builder, op.op == FxOp::log_softmax, values[op.inputs[0]], values[id],
                     spec.dtype, spec.synapse_sizes(bucket), ax.dim);
        continue;
      }
      if (op.op == FxOp::layer_norm) {
        const auto& ln = std::get<FxLayerNorm>(op.parameters);
        size_t next_in = 1;
        synTensor weight = ln.has_weight ? values[op.inputs[next_in++]] : nullptr;
        synTensor bias = ln.has_bias ? values[op.inputs[next_in++]] : nullptr;
        emit_layer_norm(builder, values[op.inputs[0]], weight, bias, values[id], nullptr, nullptr,
                        spec.dtype, spec.synapse_sizes(bucket), ln.epsilon);
        continue;
      }
      if (op.op == FxOp::moe_router_topk) {
        const auto& mr = std::get<FxMoeRouter>(op.parameters);
        const auto& in_spec = specs_[op.inputs[0]];
        const uint64_t rows = in_spec.dynamic() ? static_cast<uint64_t>(bucket)
                                                : static_cast<uint64_t>(in_spec.sizes[0]);
        size_t ids_id = specs_.size();
        for (size_t j = i + 1; j < operations_.size(); ++j)
          if (operations_[j].op == FxOp::moe_router_ids && operations_[j].inputs[0] == static_cast<int64_t>(id))
            ids_id = roles_.size() + j;
        const auto ids_output = std::find(outputs_.begin(), outputs_.end(), static_cast<int64_t>(ids_id));
        const int ids_slot = ids_output == outputs_.end() ? -1 :
            static_cast<int>(roles_.size() + std::distance(outputs_.begin(), ids_output));
        auto ids_tensor = tensor_nd(syn_type_int32, {static_cast<uint64_t>(mr.top_k), rows}, ids_slot);
        if (ids_id < values.size()) values[ids_id] = ids_tensor;
        synTensor bias_f32 = nullptr;
        if (mr.has_bias) {
          bias_f32 = values[op.inputs[1]];
          if (specs_[op.inputs[1]].dtype == at::kBFloat16) {
            bias_f32 = emit_cast(builder, bias_f32, specs_[op.inputs[1]].synapse_sizes(bucket),
                                 at::kBFloat16, at::kFloat);
          }
        } else {
          bias_f32 = emit_constant(builder, at::kFloat, {1ULL}, 0.0f, 0, false);
        }
        emit_moe_router_topk(builder, values[op.inputs[0]], bias_f32, values[id], ids_tensor,
                             specs_[op.inputs[0]].dtype == at::kBFloat16,
                             mr.top_k, mr.scoring_mode, mr.renormalize, mr.has_bias, mr.routed_scale);
        continue;
      }
      if (op.op == FxOp::block_fp8_linear) {
        lower_block_fp8_linear(builder, ctx.device.device_id(), op, specs_, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::fp8_linear) {
        lower_fp8_linear(builder, ctx.device.device_id(), op, specs_, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::mxfp4_linear) {
        lower_mxfp4_linear(builder, op, specs_, bucket, values, values[id]);
        continue;
      }
      if (op.op == FxOp::rank_sum) {
        const auto& rs = std::get<FxRankSum>(op.parameters);
        const auto& in_spec = specs_[op.inputs[0]];
        const auto in_syn = in_spec.synapse_sizes(bucket);
        const auto out_syn = spec.synapse_sizes(bucket);
        const auto w = static_cast<uint64_t>(rs.world_size);
        uint64_t out_rows = 1;
        uint64_t width = 1;
        if (out_syn.size() == 1) {
          width = out_syn[0];
        } else {
          out_rows = out_syn.back();
          for (size_t d = 0; d + 1 < out_syn.size(); ++d) width *= out_syn[d];
        }
        const std::vector<uint64_t> in_2d{width, out_rows * w};
        const std::vector<uint64_t> out_2d{width, out_rows};
        synTensor g_in = values[op.inputs[0]];
        if (in_syn != in_2d) {
          auto reshaped = tensor_nd(type.syn, in_2d, -1);
          node({g_in}, reshaped, std::monostate{}, "reshape");
          g_in = reshaped;
        }
        synTensor r_out = (out_syn == out_2d) ? values[id] : tensor_nd(type.syn, out_2d, -1);
        struct RankSum2dParams {
          int32_t world_size;
          int32_t use_row_count;
        } rsp{rs.world_size, in_spec.dynamic() ? 1 : 0};
        std::vector<uint8_t> raw(sizeof(rsp));
        std::memcpy(raw.data(), &rsp, sizeof(rsp));
        const char* guid = (spec.dtype == at::kBFloat16) ? "gk_rank_sum_2d_bf16_v1" : "gk_rank_sum_2d_f32_v1";
        builder.node(NodeSpec{guid, {g_in, row_count}, {r_out}, std::move(raw)});
        if (out_syn != out_2d) {
          node({r_out}, values[id], std::monostate{}, "reshape");
        }
        continue;
      }
      if (op.op == FxOp::fused_moe) {
        lower_fused_moe(builder, op, specs_, bucket, row_count, mxfp4_lut, values, values[id]);
        continue;
      }
      if (op.op == FxOp::gdn_attn) {
        const int conv_in_slot = static_cast<int>(op.inputs[1]);
        const int conv_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
        auto conv_out_st = builder.tensor(
            syn_type_bf16, specs_[op.inputs[1]].synapse_sizes(bucket), conv_out_slot, conv_in_slot);
        const int ssm_in_slot = static_cast<int>(op.inputs[8]);
        const int ssm_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
        const auto ssm_syn =
            specs_[op.inputs[8]].dtype == at::kBFloat16 ? syn_type_bf16 : syn_type_float;
        auto ssm_out_st = builder.tensor(
            ssm_syn, specs_[op.inputs[8]].synapse_sizes(bucket), ssm_out_slot, ssm_in_slot);
        lower_gdn_attn(builder, op, specs_, bucket, row_count, conv_out_st, ssm_out_st,
                       values, values[id]);
        continue;
      }
      if (op.op == FxOp::dsv4_key_source_select) {
        const auto& p = std::get<FxDsv4KeySourceSelect>(op.parameters);
        const bool hc = p.has_compressor != 0;
        const bool pl = p.pooled != 0;
        const int32_t ib = host_meta_val.at(static_cast<size_t>(op.inputs[5]));
        Dsv4KeySourceEmitArgs args{};
        args.has_compressor = hc;
        args.pooled = pl;
        args.t_bucket = bucket;
        args.hidden = static_cast<uint64_t>(specs_[op.inputs[0]].sizes[1]);
        args.q_lora_rank = static_cast<uint64_t>(specs_[op.inputs[1]].sizes[1]);
        args.index_dim = static_cast<uint64_t>(specs_[op.inputs[9]].sizes[1]);
        args.index_heads = static_cast<uint64_t>(specs_[op.inputs[7]].sizes[0]);
        args.ratio = static_cast<uint64_t>(p.ratio);
        args.top_k = p.top_k;
        args.sequences = static_cast<uint64_t>(p.sequences);
        args.slot_capacity = static_cast<uint64_t>(p.slot_capacity);
        args.index_bucket = static_cast<uint64_t>(ib);
        args.rms_eps = p.rms_eps;
        synTensor t_wkv = nullptr, t_cnorm = nullptr, t_wk = nullptr, t_knorm = nullptr;
        synTensor t_rtbl = nullptr, t_wgate = nullptr, t_ckv = nullptr, t_csc = nullptr;
        synTensor dummy_comp = nullptr;
        synTensor* comp_ref = &dummy_comp;
        if (hc) {
          args.key_width = static_cast<uint64_t>(specs_[op.inputs[15]].sizes[1]);
          args.comp_in_slot = static_cast<int>(op.inputs[15]);
          args.comp_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
          args.idx_view_in_slot = static_cast<int>(op.inputs[9]);
          args.idx_view_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
          t_wkv = values[op.inputs[10]];
          t_cnorm = values[op.inputs[11]];
          t_wk = values[op.inputs[12]];
          t_knorm = values[op.inputs[13]];
          t_rtbl = values[op.inputs[14]];
          comp_ref = &values[op.inputs[15]];
          if (pl) {
            args.ckv_in_slot = static_cast<int>(op.inputs[17]);
            args.ckv_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
            args.csc_in_slot = static_cast<int>(op.inputs[18]);
            args.csc_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
            t_wgate = values[op.inputs[16]];
            t_ckv = values[op.inputs[17]];
            t_csc = values[op.inputs[18]];
          }
        }
        synTensor t_ss = resolve_dsv4_i32(op.inputs[2], -1);
        synTensor t_pos = resolve_dsv4_i32(op.inputs[3], 0);
        synTensor t_fpos = pl ? resolve_dsv4_i32(op.inputs[4], 0) : nullptr;
        emit_dsv4_key_source_select(
            builder, args,
            values[op.inputs[0]], values[op.inputs[1]], t_ss, t_pos, t_fpos,
            values[op.inputs[6]], values[op.inputs[7]], values[op.inputs[8]],
            t_wkv, t_cnorm, t_wk, t_knorm, t_rtbl, t_wgate,
            *comp_ref, values[op.inputs[9]], t_ckv, t_csc, values[id]);
        continue;
      }
      if (op.op == FxOp::dsv4_sparse_attn) {
        const auto& p = std::get<FxDsv4SparseAttn>(op.parameters);
        const bool hc = p.has_comp != 0;
        const uint64_t pool_rows = static_cast<uint64_t>(specs_[op.inputs[6]].sizes[0]);
        const uint64_t step_base = static_cast<uint64_t>(p.sequences) * static_cast<uint64_t>(p.window_size);
        TORCH_CHECK(pool_rows >= step_base + bucket,
                    "GaudiRT FX: dsv4_sparse_attn window_pool rows (", pool_rows,
                    ") too small for sequences*window_size + bucket (", step_base + bucket, ")");
        Dsv4SparseAttnEmitArgs args{};
        args.has_comp = hc;
        args.t_bucket = bucket;
        args.num_heads = static_cast<uint64_t>(specs_[op.inputs[0]].sizes[1]);
        args.head_dim = static_cast<uint64_t>(specs_[op.inputs[0]].sizes[2]);
        args.sequences = static_cast<uint64_t>(p.sequences);
        args.window_size = static_cast<uint64_t>(p.window_size);
        args.pool_rows = pool_rows;
        args.softmax_scale = p.softmax_scale;
        args.pool_in_slot = static_cast<int>(op.inputs[6]);
        args.pool_out_slot = static_cast<int>(rmw_base_slot + rmw_cursor++);
        synTensor t_comp = nullptr;
        synTensor t_sel = nullptr;
        if (hc) {
          args.comp_keys = static_cast<uint64_t>(specs_[op.inputs[8]].sizes[1]);
          t_comp = values[op.inputs[7]];
          t_sel = values[op.inputs[8]];
          if (specs_[op.inputs[8]].dtype == at::kLong) {
            t_sel = emit_cast(builder, t_sel, {args.comp_keys, bucket}, at::kLong, at::kInt);
          }
          if (op.inputs[8] < static_cast<int64_t>(roles_.size())) {
            auto valid_r = builder.tensor(syn_type_uint8, {1ULL, bucket}, -1);
            auto valid_2d = builder.tensor(syn_type_uint8, {args.comp_keys, bucket}, -1);
            builder.node(NodeSpec{"reshape", {get_dsv4_valid_1d()}, {valid_r}, {}});
            builder.node(NodeSpec{"broadcast", {valid_r}, {valid_2d}, {}});
            auto neg_one = emit_constant(builder, at::kInt, {args.comp_keys, bucket}, 0.f, -1, true);
            auto sel_masked = builder.tensor(syn_type_int32, {args.comp_keys, bucket}, -1);
            builder.node(NodeSpec{"where_fwd_i32", {valid_2d, t_sel, neg_one}, {sel_masked}, {}});
            t_sel = sel_masked;
          }
        }
        synTensor t_ss = resolve_dsv4_i32(op.inputs[2], -1);
        synTensor t_pos = resolve_dsv4_i32(op.inputs[3], 0);
        synTensor t_fpos = resolve_dsv4_i32(op.inputs[4], 0);
        emit_dsv4_sparse_attn(
            builder, args,
            values[op.inputs[0]], values[op.inputs[1]], t_ss, t_pos, t_fpos,
            values[op.inputs[5]], values[op.inputs[6]], t_comp, t_sel, values[id]);
        continue;
      }
      TORCH_CHECK(op.op == FxOp::linear, "GaudiRT FX: unsupported graph operation");
      synGEMMParams gemm{false, std::get<FxLinear>(op.parameters).transpose_weight};
      const auto syn_dims = spec.synapse_sizes(bucket);
      const auto flat_dims = flatten_2d_syn_dims(syn_dims);
      const uint64_t flat_rows = flat_dims[1];
      auto act = values[op.inputs[0]];
      if (specs_[op.inputs[0]].sizes.size() != 2) {
        const auto in_flat = flatten_2d_syn_dims(specs_[op.inputs[0]].synapse_sizes(bucket));
        auto reshaped = tensor_nd(type.syn, in_flat, -1);
        node({act}, reshaped, std::monostate{}, "reshape");
        act = reshaped;
      }
      auto gemm_out = (op.inputs.size() == 2 && syn_dims.size() == 2)
                          ? values[id]
                          : tensor(op.inputs.size() == 2 ? type.syn : syn_type_float, width, flat_rows, -1);
      node({act, values[op.inputs[1]]}, gemm_out, gemm, "gemm");
      if (op.inputs.size() == 2) {
        if (syn_dims.size() != 2) node({gemm_out}, values[id], std::monostate{}, "reshape");
        continue;
      }
      const bool bf16 = spec.dtype == at::kBFloat16;
      auto bias = values[op.inputs[2]];
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      if (bf16) {
        auto wide_bias = tensor(syn_type_float, width, 1, -1, 1);
        node({bias}, wide_bias, cast, "cast_bf16_to_f32");
        bias = wide_bias;
      }
      auto bias_b = emit_broadcast_to(builder, bias, syn_type_float, {width}, flat_dims);
      auto sum = (bf16 || syn_dims.size() != 2) ? tensor(syn_type_float, width, flat_rows, -1) : values[id];
      node({gemm_out, bias_b}, sum, std::monostate{}, "add_fwd_f32");
      auto final_2d = sum;
      if (bf16) {
        final_2d = syn_dims.size() == 2 ? values[id] : tensor(syn_type_bf16, width, flat_rows, -1);
        emit_cast(builder, sum, flat_dims, at::kFloat, at::kBFloat16, final_2d);
      }
      if (syn_dims.size() != 2) node({final_2d}, values[id], std::monostate{}, "reshape");
    }
    TORCH_CHECK(rmw_cursor == rmw_aliased_inputs_.size(), "GaudiRT FX: RMW slot count mismatch");
    builder.compile(ctx.cache, key);
  }
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(compiled));
  TORCH_CHECK(inserted, "GaudiRT FX: duplicate program recipe");
  return *it->second;
}

// Temporary storage remains live until launch. Holding the cold lock while
// acquiring and returning it also keeps empty_cache() from destroying its pool.
class ProgramTemporaries {
 public:
  ProgramTemporaries(Context& ctx, synStreamHandle stream) : ctx_(ctx), stream_(stream) {}
  ~ProgramTemporaries() {
    if (addresses_.empty()) return;
    std::lock_guard lock(ctx_.cold_mutex);
    for (auto address : addresses_) ctx_.graph_pool->free(address);
  }
  uint64_t allocate(uint64_t bytes) {
    std::lock_guard lock(ctx_.cold_mutex);
    if (!ctx_.graph_pool) {
      const uint64_t budget = std::min<uint64_t>(ctx_.allocator.capacity_bytes() / 4, uint64_t{2} << 30);
      TORCH_CHECK(budget >= 256, "GaudiRT FX: HBM budget is too small for graph temporaries");
      ctx_.ensure_graph_pool(budget, stream_);
    }
    const auto address = ctx_.graph_pool->allocate(bytes, stream_);
    try {
      addresses_.push_back(address);
    } catch (...) {
      ctx_.graph_pool->free(address);
      throw;
    }
    return address;
  }
 private:
  Context& ctx_;
  synStreamHandle stream_;
  c10::SmallVector<uint64_t, 4> addresses_;
};

std::vector<at::Tensor> BucketProgram::run(const std::vector<at::Tensor>& inputs) {
  return run_internal(inputs, {});
}

void BucketProgram::ReusableOutputs::prepare(uint32_t new_bucket) {
  if (bucket == new_bucket) return;
  available.clear();
  bucket = new_bucket;
}

void BucketProgram::ReusableOutputs::reclaim() {
  for (size_t i = 0; i < active.size();) {
    auto& block = active[i];
    // A route may leave another TensorImpl pointing at this storage. Trace
    // captures can also retain a Tensor after its graph slot is consumed.
    if (block.tensor.use_count() != 1 || !block.tensor.storage().unique()) {
      ++i;
      continue;
    }
    if (block.bucket == bucket) available.push_back(std::move(block));
    if (i + 1 != active.size()) active[i] = std::move(active.back());
    active.pop_back();
  }
}

at::Tensor BucketProgram::ReusableOutputs::acquire(const at::Tensor& reference, at::ScalarType dtype,
                                                   at::IntArrayRef sizes, bool dynamic, int64_t width) {
  for (size_t i = 0; i < available.size(); ++i) {
    auto& block = available[i];
    if (block.dynamic != dynamic || block.tensor.scalar_type() != dtype || block.tensor.sizes() != sizes) continue;
    active.push_back(std::move(block));
    if (i + 1 != available.size()) available[i] = std::move(available.back());
    available.pop_back();
    return active.back().tensor;
  }
  auto tensor = dynamic ? bucket_output(reference, dtype, bucket, bucket, width)
                        : at::empty(sizes, reference.options().dtype(dtype));
  if (dynamic) tensor.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
  active.push_back({bucket, dynamic, std::move(tensor)});
  return active.back().tensor;
}

std::vector<at::Tensor> BucketProgram::run_internal(c10::ArrayRef<at::Tensor> inputs,
                                                    const std::vector<bool>& trusted,
                                                    ReusableOutputs* reusable,
                                                    const std::vector<bool>* reusable_mask) {
  TORCH_CHECK(inputs.size() == roles_.size(), "GaudiRT FX: wrong input count");
  TORCH_CHECK(trusted.empty() || trusted.size() == inputs.size(), "GaudiRT FX: invalid trusted input plan");
  int64_t m = 1;
  size_t dynamic_input = 0;
  if (has_dynamic_) {
    m = -1;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const int64_t mult = roles_[i];
      if (!mult || mult == kHostScalarMetaRole) continue;
      TORCH_CHECK(inputs[i].dim() >= 1 && inputs[i].dim() <= 5 &&
                  inputs[i].size(0) >= mult && (inputs[i].size(0) % mult) == 0,
                  "GaudiRT FX: dynamic input must have rank 1..5 and outer dim divisible by role");
      const int64_t cand_m = inputs[i].size(0) / mult;
      if (m < 0) {
        m = cand_m;
        dynamic_input = i;
      } else {
        TORCH_CHECK(cand_m == m, "GaudiRT FX: inconsistent token dimensions");
      }
    }
    if (row_chunk_size_ > 0 && m > row_chunk_size_) {
      std::call_once(geometry_once_, [&] { initialize_geometry(inputs); });
      TORCH_CHECK(is_row_independent_,
                  "GaudiRT FX: row_chunk_size requires a row-independent segment");
      auto ctx = current();
      auto stream = ctx->stream();
      std::vector<at::Tensor> full_results(outputs_.size());
      for (size_t k = 0; k < outputs_.size(); ++k) {
        const auto& spec = specs_[outputs_[k]];
        if (spec.dynamic()) {
          auto sizes = spec.sizes;
          sizes[0] = m;
          full_results[k] = at::empty(sizes, inputs[dynamic_input].options().dtype(spec.dtype));
        }
      }
      std::vector<at::Tensor> chunk_inputs(inputs.size());
      for (int64_t row0 = 0; row0 < m; row0 += row_chunk_size_) {
        const int64_t chunk_m = std::min(row_chunk_size_, m - row0);
        for (size_t i = 0; i < inputs.size(); ++i) {
          chunk_inputs[i] = roles_[i] ? inputs[i].narrow(0, row0, chunk_m) : inputs[i];
        }
        auto chunk_outs = run_internal(chunk_inputs, {}, nullptr, nullptr);
        for (size_t k = 0; k < outputs_.size(); ++k) {
          const auto& spec = specs_[outputs_[k]];
          if (!spec.dynamic()) {
            if (row0 == 0) full_results[k] = std::move(chunk_outs[k]);
            continue;
          }
          const auto& src_t = chunk_outs[k];
          int64_t row_elems = 1;
          for (int64_t d = 1; d < src_t.dim(); ++d) row_elems *= src_t.size(d);
          const uint64_t elem_bytes = static_cast<uint64_t>(src_t.element_size());
          const uint64_t dst_addr =
              reinterpret_cast<uint64_t>(full_results[k].data_ptr()) +
              static_cast<uint64_t>(row0) * static_cast<uint64_t>(row_elems) * elem_bytes;
          const uint64_t src_addr = reinterpret_cast<uint64_t>(src_t.data_ptr());
          dma_copy(dst_addr, nullptr, src_addr, nullptr, 0,
                   static_cast<uint64_t>(src_t.numel()), elem_bytes, stream, DRAM_TO_DRAM);
        }
      }
      return full_results;
    }
    TORCH_CHECK(m > 0 && m <= kMaxBucketRows, "GaudiRT FX: token count outside 1..8192");
  }
  std::call_once(geometry_once_, [&] { initialize_geometry(inputs); });
  auto ctx = current();
  auto stream = ctx->stream();
  std::vector<int32_t> meta_vals;
  if (!host_meta_indices_.empty()) {
    meta_vals.reserve(host_meta_indices_.size());
    for (size_t idx : host_meta_indices_) {
      const auto& t = inputs[idx];
      TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kInt && t.numel() >= 1,
                  "GaudiRT FX: host scalar meta must be a CPU int32 tensor");
      meta_vals.push_back(t.data_ptr<int32_t>()[0]);
    }
  }
  auto* static_binding = find_static_bindings(inputs, *ctx, stream);
  size_t next_static = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (roles_[i] == kHostScalarMetaRole) continue;
    if (static_binding && next_static < static_binding->inputs.size() &&
        static_binding->inputs[next_static].index == i) {
      ++next_static;
      continue;
    }
    if (!trusted.empty() && trusted[i]) continue;
    const auto& input = inputs[i];
    const auto& spec = specs_[i];
    TORCH_CHECK(input.device().type() == c10::kPrivateUse1 && input.device().index() == ctx->device_index &&
                input.scalar_type() == spec.dtype && input.dim() == static_cast<int64_t>(spec.sizes.size()),
                "GaudiRT FX: input device, dtype or rank changed");
    for (int64_t dim = 0; dim < input.dim(); ++dim) {
      if (rotary_cache_capacities_[i] > 0 && dim == 0) {
        TORCH_CHECK(input.size(0) >= rotary_cache_contexts_[i], "GaudiRT FX: rotary cache is too short");
        const uint64_t offset = static_cast<uint64_t>(input.storage_offset()) * input.element_size();
        const uint64_t required =
            rotary_cache_capacities_[i] * static_cast<uint64_t>(input.size(1)) * input.element_size();
        TORCH_CHECK(input.is_contiguous() && offset <= input.storage().nbytes() &&
                    required <= input.storage().nbytes() - offset,
                    "GaudiRT FX: rotary cache requires reserved static storage");
        continue;
      }
      const auto expected = spec.dynamic() && dim == 0 ? m * spec.token_multiplier : spec.sizes[dim];
      TORCH_CHECK(input.size(dim) == expected, "GaudiRT FX: input geometry changed");
    }
  }
  if (!static_binding) static_binding = bind_static_inputs(inputs, *ctx, stream);
  const uint32_t bucket = has_dynamic_ ? bucket_rows_for(static_cast<uint32_t>(m), bucket_step_) : 1u;
  if (reusable) reusable->prepare(bucket);
  std::vector<at::Tensor> results;
  results.reserve(outputs_.size());
  for (size_t output_index = 0; output_index < outputs_.size(); ++output_index) {
    const auto id = outputs_[output_index];
    const auto& spec = specs_[id];
    const bool cache = reusable && reusable_mask && output_index < reusable_mask->size() &&
                       (*reusable_mask)[output_index];
    if (spec.dynamic()) {
      int64_t width = 1;
      auto sizes = spec.sizes;
      sizes[0] = m;
      for (size_t dim = 1; dim < sizes.size(); ++dim) {
        TORCH_CHECK(width <= INT64_MAX / sizes[dim], "GaudiRT FX: output size overflow");
        width *= sizes[dim];
      }
      at::Tensor result;
      if (cache) {
        auto full_sizes = sizes;
        full_sizes[0] = bucket;
        auto stored = reusable->acquire(inputs[dynamic_input], spec.dtype, full_sizes, true, width);
        result = m == bucket ? stored : stored.narrow(0, 0, m);
      } else {
        result = bucket_output(inputs[dynamic_input], spec.dtype, bucket, m, width);
      }
      results.push_back(cache || sizes.size() == 2 ? std::move(result) : result.view(sizes));
    } else {
      if (cache) {
        results.push_back(reusable->acquire(inputs[dynamic_input], spec.dtype, spec.sizes, false, 0));
      } else {
        results.push_back(at::empty(spec.sizes, inputs[dynamic_input].options().dtype(spec.dtype)));
      }
    }
  }
  auto& compiled = cached_recipe(*ctx, bucket, meta_vals);
  ProgramTemporaries temporaries(*ctx, stream);
  c10::SmallVector<std::pair<uint64_t, uint64_t>, 64> regions;
  const size_t row_count_slot = roles_.size() + outputs_.size();
  const size_t mxfp4_lut_slot = row_count_slot + static_cast<size_t>(has_embedding_);
  const size_t rmw_base_slot = mxfp4_lut_slot + static_cast<size_t>(has_mxfp4_moe_);
  const size_t total_logical_slots = rmw_base_slot + rmw_aliased_inputs_.size();
  c10::SmallVector<uint64_t, 64> logical_addrs(total_logical_slots, 0);
  if (static_binding) {
    for (const auto& cached : static_binding->inputs) {
      regions.emplace_back(cached.address, cached.bytes);
      logical_addrs[cached.index] = cached.address;
    }
  }
  next_static = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (roles_[i] == kHostScalarMetaRole) continue;
    if (static_binding && next_static < static_binding->inputs.size() &&
        static_binding->inputs[next_static].index == i) {
      ++next_static;
      continue;
    }
    const auto& input = inputs[i];
    const auto& spec = specs_[i];
    const uint64_t item = input.element_size();
    uint64_t dynamic_width = 1;
    for (size_t dim = 1; dim < spec.sizes.size(); ++dim) {
      TORCH_CHECK(dynamic_width <= UINT64_MAX / static_cast<uint64_t>(spec.sizes[dim]),
                  "GaudiRT FX: input allocation size overflow");
      dynamic_width *= static_cast<uint64_t>(spec.sizes[dim]);
    }
    const uint64_t bucket_rows =
        static_cast<uint64_t>(bucket) * static_cast<uint64_t>(spec.token_multiplier);
    TORCH_CHECK(!spec.dynamic() || dynamic_width <= UINT64_MAX / bucket_rows / item,
                "GaudiRT FX: input allocation size overflow");
    const uint64_t bytes = rotary_cache_capacities_[i] > 0 ? rotary_cache_capacities_[i] * dynamic_width * item
        : spec.dynamic() ? bucket_rows * dynamic_width * item : input.nbytes();
    const uint64_t address = reinterpret_cast<uint64_t>(input.data_ptr());
    if (trusted.empty() || !trusted[i]) {
      const auto& allocation = validated_program_input(input, *ctx);
      if (allocation.stream != stream) {
        if (allocation.kind == AllocationKind::graph) ctx->graph_pool->record_stream(address, stream);
        else ctx->allocator.record_stream(address, stream);
      }
    }
    const uint64_t offset = static_cast<uint64_t>(input.storage_offset()) * item;
    const uint64_t storage = input.storage().nbytes();
    bool direct = input.is_contiguous() && address % BlockCachingAllocator::kAlignment == 0 &&
                  offset <= storage && bytes <= storage - offset;
    for (const auto& [other, length] : regions)
      if (address < other + length && other < address + bytes) direct = false;
    uint64_t binding = address;
    if (!direct) {
      TORCH_CHECK(!rmw_input_mask_[i],
                  "GaudiRT FX: RMW state pool input must be contiguous, 256B-aligned, and non-overlapping");
      const auto temp = temporaries.allocate(bytes);
      if (!try_pack_strided_2d(*ctx, temp, bytes, input, stream)) {
        const Layout layout(input);
        dma_copy(temp, nullptr, address, &layout, 0, input.numel(), item, stream, DRAM_TO_DRAM);
      }
      binding = temp;
    }
    regions.emplace_back(binding, bytes);
    logical_addrs[i] = binding;
  }
  for (size_t i = 0; i < results.size(); ++i) {
    logical_addrs[roles_.size() + i] = reinterpret_cast<uint64_t>(results[i].data_ptr());
  }
  if (has_embedding_)
    logical_addrs[row_count_slot] = ctx->row_count_address(static_cast<uint32_t>(m));
  if (has_mxfp4_moe_)
    logical_addrs[mxfp4_lut_slot] = ctx->mxfp4_lut_address();
  for (size_t k = 0; k < rmw_aliased_inputs_.size(); ++k) {
    logical_addrs[rmw_base_slot + k] = logical_addrs[rmw_aliased_inputs_[k]];
  }
  c10::SmallVector<synLaunchTensorInfo, 64> bindings(compiled.tensors.begin(), compiled.tensors.end());
  if (compiled.launch_slots.empty()) {
    for (size_t k = 0; k < bindings.size(); ++k) {
      bindings[k].pTensorAddress = logical_addrs[k];
    }
  } else {
    for (size_t k = 0; k < bindings.size(); ++k) {
      bindings[k].pTensorAddress = logical_addrs[compiled.launch_slots[k]];
    }
  }
  auto workspace = ctx->acquire_stream_workspace(stream, compiled.workspace);
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(), workspace.address,
                        compiled.recipe, 0) == synSuccess, "GaudiRT FX: program launch failed");
  return results;
}

}  // namespace gaudirt::generic
