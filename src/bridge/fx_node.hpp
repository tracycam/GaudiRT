// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <ostream>
#include <utility>
#include <variant>
#include <vector>

namespace gaudirt::generic {

enum class FxOp {
  linear, add, rms_norm, silu_and_mul, feature_slice, fused_add_rms_norm,
  fused_residual, rotary, rotary_key, embedding, gather_rows, cast, sub, mul,
  div, concat, bmm, reshape, transpose, copy, scalar_add, scalar_sub,
  scalar_mul, scalar_div, block_fp8_linear, fp8_linear, shard_embedding,
  ewise_unary, gelu_and_mul,
  rotary_pos, minimum, maximum, where, eq, ne, lt, le, gt, ge,
  scalar_eq, scalar_ne, scalar_lt, scalar_le, scalar_gt, scalar_ge,
  isnan, logical_and, logical_or, logical_not, bitwise_and, bitwise_or,
  expand, slice_dim, sum_dim, mean_dim, amax_dim, softmax, log_softmax,
  layer_norm, full_like, rms_norm_gated, mxfp4_linear,
  moe_router_topk, moe_router_ids, rank_sum, fused_moe, gdn_attn,
  adaln_modulate, gated_residual_add,
  mhc_pre, mhc_pre_res, mhc_pre_post, mhc_post,
  act_qdq_fp8_g32, mhc_mix_stats, mhc_mix_post, mhc_mix_comb,
  mhc_combine, engram_gate, rope_tail, grouped_linear,
  dsv4_key_source_select, dsv4_sparse_attn,
  swiglu_oai, apply_rope,
};

enum class FxUnaryOp : int32_t {
  exp = 0,
  tanh = 1,
  sigmoid = 2,
  silu = 3,
  gelu_exact = 4,
  gelu_tanh = 5,
  softcap = 6,
  clamp = 7,
  rsqrt = 8,
  sqrt = 9,
  neg = 10,
  abs = 11,
};

struct FxLinear { bool transpose_weight; };
struct FxSlice { int64_t start, width, total; };
struct FxRmsNorm { float epsilon; float weight_offset = 0.0f; };
struct FxRotary { int64_t context, head_dim, rotary_dim; bool neox; };
struct FxCast { bool to_float; };
struct FxCastDtype { int32_t scalar_type; };
struct FxShape { std::vector<int64_t> dimensions; };
struct FxTranspose { int64_t dim0, dim1; };
struct FxScalar { float value; bool reversed; };
struct FxShardEmbedding { int64_t org_start, org_end, added_start, added_end, added_offset; };
struct FxUnary { int32_t op_code; float alpha; float beta; };
struct FxGeluMul { int32_t approximate; };
struct FxAxis { int64_t dim; };
struct FxReduce { int64_t dim; bool keepdim; };
struct FxLayerNorm { bool has_weight; bool has_bias; float epsilon; };
struct FxSliceDim { int64_t dim, start, length; };
struct FxConstant { float float_value; int64_t int_value; int32_t scalar_type; bool is_integral; };
struct FxRmsNormGated { float epsilon; int32_t gate_mode; int32_t norm_before_gate; };
struct FxMoeRouter { int32_t top_k; int32_t scoring_mode; int32_t renormalize; int32_t has_bias; float routed_scale; };
struct FxRankSum { int32_t world_size; };
struct FxFusedMoe { int32_t quant_mode; int32_t activation_mode; int32_t ep_rank; int32_t ep_size; float clamp_limit = 0.0f; };
struct FxGdnAttn {
  int32_t has_bias;
  int32_t fuse_gating;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t head_k_dim;
  int32_t head_v_dim;
  int32_t apply_silu;
  int32_t pad_slot_id;
  int32_t is_decode;
  float q_scale;
  int32_t is_kda = 0;
  float gate_lower_bound = 0.0f;
};
struct FxAdalnModulate {
  float epsilon;
  int32_t shift_chunk;
  int32_t scale_chunk;
  int32_t has_gamma;
};
struct FxGatedResidualAdd {
  int32_t gate_chunk;
};
struct FxMhcPre {
  float rms_eps;
  float hc_pre_eps;
  float hc_sinkhorn_eps;
  float post_mult;
  int32_t sinkhorn_iters;
};
struct FxSiluMul { float clamp_limit; };
struct FxSwigluOai { float alpha; float limit; float up_bias; };
struct FxApplyRope { int32_t mode; };
struct FxEngramGate { float epsilon; float clamp_value; };
struct FxRopeTail { int32_t rope_dim; int32_t inverse; };
struct FxDsv4KeySourceSelect {
  int32_t has_compressor;
  int32_t pooled;
  int32_t ratio;
  int32_t top_k;
  int32_t sequences;
  int32_t slot_capacity;
  float rms_eps;
};
struct FxDsv4SparseAttn {
  int32_t has_comp;
  int32_t sequences;
  int32_t window_size;
  float softmax_scale;
};
using FxParameters = std::variant<std::monostate, FxLinear, FxSlice, FxRmsNorm,
                                  FxRotary, FxCast, FxCastDtype, FxShape, FxTranspose, FxScalar,
                                  FxShardEmbedding, FxUnary, FxGeluMul, FxAxis, FxReduce,
                                  FxLayerNorm, FxSliceDim, FxConstant, FxRmsNormGated,
                                  FxMoeRouter, FxRankSum, FxFusedMoe, FxGdnAttn,
                                  FxAdalnModulate, FxGatedResidualAdd, FxMhcPre,
                                  FxSiluMul, FxSwigluOai, FxApplyRope, FxEngramGate, FxRopeTail,
                                  FxDsv4KeySourceSelect, FxDsv4SparseAttn>;

struct FxNode {
  FxOp op;
  std::vector<int64_t> inputs;
  FxParameters parameters;

  static FxNode unary(FxOp op, int64_t input) { return {op, {input}, {}}; }
  static FxNode binary(FxOp op, int64_t left, int64_t right) { return {op, {left, right}, {}}; }
  static FxNode ternary(FxOp op, int64_t a, int64_t b, int64_t c) { return {op, {a, b, c}, {}}; }
  static FxNode linear(int64_t input, int64_t weight, std::optional<int64_t> bias, bool transpose) {
    std::vector<int64_t> inputs{input, weight};
    if (bias) inputs.push_back(*bias);
    return {FxOp::linear, std::move(inputs), FxLinear{transpose}};
  }
  static FxNode block_fp8(int64_t input, int64_t weight, int64_t scales, std::optional<int64_t> bias) {
    std::vector<int64_t> inputs{input, weight, scales};
    if (bias) inputs.push_back(*bias);
    return {FxOp::block_fp8_linear, std::move(inputs), {}};
  }
  static FxNode fp8(int64_t input, int64_t weight, int64_t scales, std::optional<int64_t> bias) {
    std::vector<int64_t> inputs{input, weight, scales};
    if (bias) inputs.push_back(*bias);
    return {FxOp::fp8_linear, std::move(inputs), {}};
  }
  static FxNode slice(int64_t input, int64_t start, int64_t width, int64_t total) {
    return {FxOp::feature_slice, {input}, FxSlice{start, width, total}};
  }
  static FxNode slice_dim(int64_t input, int64_t dim, int64_t start, int64_t length) {
    return {FxOp::slice_dim, {input}, FxSliceDim{dim, start, length}};
  }
  static FxNode norm(int64_t input, std::optional<int64_t> weight, float epsilon,
                     float weight_offset = 0.0f) {
    std::vector<int64_t> inputs{input};
    if (weight) inputs.push_back(*weight);
    return {FxOp::rms_norm, std::move(inputs), FxRmsNorm{epsilon, weight_offset}};
  }
  static FxNode fused_norm(int64_t input, int64_t residual, int64_t weight, float epsilon,
                           float weight_offset = 0.0f) {
    return {FxOp::fused_add_rms_norm, {input, residual, weight}, FxRmsNorm{epsilon, weight_offset}};
  }
  static FxNode rotary(int64_t q, int64_t k, int64_t cache, int64_t positions, int64_t header,
                       int64_t context, int64_t head_dim, int64_t rotary_dim, bool neox) {
    return {FxOp::rotary, {q, k, cache, positions, header}, FxRotary{context, head_dim, rotary_dim, neox}};
  }
  static FxNode rotary_pos(int64_t q, int64_t k, int64_t cache, int64_t positions,
                           int64_t head_dim, int64_t rotary_dim, bool neox) {
    return {FxOp::rotary_pos, {q, k, cache, positions}, FxRotary{0, head_dim, rotary_dim, neox}};
  }
  static FxNode cast(int64_t input, bool to_float) { return {FxOp::cast, {input}, FxCast{to_float}}; }
  static FxNode cast_dtype(int64_t input, int32_t scalar_type) {
    return {FxOp::cast, {input}, FxCastDtype{scalar_type}};
  }
  static FxNode concat(std::vector<int64_t> inputs) { return {FxOp::concat, std::move(inputs), {}}; }
  static FxNode concat_dim(std::vector<int64_t> inputs, int64_t dim) {
    return {FxOp::concat, std::move(inputs), FxAxis{dim}};
  }
  static FxNode reshape(int64_t input, std::vector<int64_t> dimensions) {
    return {FxOp::reshape, {input}, FxShape{std::move(dimensions)}};
  }
  static FxNode expand(int64_t input, std::vector<int64_t> dimensions) {
    return {FxOp::expand, {input}, FxShape{std::move(dimensions)}};
  }
  static FxNode transpose(int64_t input, int64_t dim0, int64_t dim1) {
    return {FxOp::transpose, {input}, FxTranspose{dim0, dim1}};
  }
  static FxNode scalar(FxOp op, int64_t input, float value, bool reversed) {
    return {op, {input}, FxScalar{value, reversed}};
  }
  static FxNode ewise_unary(int64_t input, int32_t op_code, float alpha = 0.f, float beta = 0.f) {
    return {FxOp::ewise_unary, {input}, FxUnary{op_code, alpha, beta}};
  }
  static FxNode gelu_and_mul(int64_t input, int32_t approximate) {
    return {FxOp::gelu_and_mul, {input}, FxGeluMul{approximate}};
  }
  static FxNode reduce(FxOp op, int64_t input, int64_t dim, bool keepdim) {
    return {op, {input}, FxReduce{dim, keepdim}};
  }
  static FxNode softmax(FxOp op, int64_t input, int64_t dim) {
    return {op, {input}, FxAxis{dim}};
  }
  static FxNode layer_norm(int64_t input, std::optional<int64_t> weight,
                           std::optional<int64_t> bias, float epsilon) {
    std::vector<int64_t> inputs{input};
    if (weight) inputs.push_back(*weight);
    if (bias) inputs.push_back(*bias);
    return {FxOp::layer_norm, std::move(inputs),
            FxLayerNorm{weight.has_value(), bias.has_value(), epsilon}};
  }
  static FxNode rms_norm_gated(int64_t x, int64_t gate, int64_t weight, float epsilon,
                               int32_t gate_mode, int32_t norm_before_gate) {
    return {FxOp::rms_norm_gated, {x, gate, weight},
            FxRmsNormGated{epsilon, gate_mode, norm_before_gate}};
  }
  static FxNode adaln_modulate(int64_t x, int64_t mod_table, int64_t adaln_idx,
                               std::optional<int64_t> gamma, float epsilon,
                               int32_t shift_chunk, int32_t scale_chunk) {
    std::vector<int64_t> inputs{x, mod_table, adaln_idx};
    if (gamma) inputs.push_back(*gamma);
    return {FxOp::adaln_modulate, std::move(inputs),
            FxAdalnModulate{epsilon, shift_chunk, scale_chunk, gamma.has_value() ? 1 : 0}};
  }
  static FxNode gated_residual_add(int64_t residual, int64_t sub, int64_t mod_table,
                                   int64_t adaln_idx, int32_t gate_chunk) {
    return {FxOp::gated_residual_add, {residual, sub, mod_table, adaln_idx},
            FxGatedResidualAdd{gate_chunk}};
  }
  static FxNode mhc_pre(int64_t residual, int64_t fn, int64_t scale, int64_t base,
                        float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
                        float post_mult, int32_t sinkhorn_iters) {
    return {FxOp::mhc_pre, {residual, fn, scale, base},
            FxMhcPre{rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters}};
  }
  static FxNode mhc_post(int64_t x, int64_t residual, int64_t h_post, int64_t h_res) {
    return {FxOp::mhc_post, {x, residual, h_post, h_res}, {}};
  }
  static FxNode mhc_mix_stats(int64_t residual, int64_t fn, int64_t scale, int64_t base,
                              float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
                              float post_mult, int32_t sinkhorn_iters) {
    return {FxOp::mhc_mix_stats, {residual, fn, scale, base},
            FxMhcPre{rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters}};
  }
  static FxNode mhc_combine(int64_t residual, int64_t pre) {
    return {FxOp::mhc_combine, {residual, pre}, {}};
  }
  static FxNode engram_gate(int64_t streams, int64_t kv, int64_t gate_product,
                            float epsilon, float clamp_value) {
    return {FxOp::engram_gate, {streams, kv, gate_product},
            FxEngramGate{epsilon, clamp_value}};
  }
  static FxNode rope_tail(int64_t input, int64_t rope_pairs, int64_t positions,
                          int32_t rope_dim, bool inverse) {
    return {FxOp::rope_tail, {input, rope_pairs, positions},
            FxRopeTail{rope_dim, inverse ? 1 : 0}};
  }
  static FxNode grouped_linear(int64_t input, int64_t weight) {
    return {FxOp::grouped_linear, {input, weight}, {}};
  }
  static FxNode dsv4_key_source_select(
      int64_t x_norm, int64_t q_lora, int64_t seq_slot, int64_t positions,
      int64_t first_pos, int64_t bucket_meta,
      std::optional<int64_t> wkv_comp, std::optional<int64_t> wgate_comp,
      std::optional<int64_t> comp_norm, std::optional<int64_t> idx_wk,
      std::optional<int64_t> idx_k_norm, int64_t idx_wq, int64_t idx_weights_proj,
      std::optional<int64_t> rope_table, int64_t rope_pairs,
      std::optional<int64_t> compressed_cache, int64_t index_cache,
      std::optional<int64_t> comp_kv_state, std::optional<int64_t> comp_score_state,
      int32_t ratio, int32_t top_k, int32_t sequences, int32_t slot_capacity, float rms_eps) {
    const bool has_compressor = wkv_comp.has_value();
    const bool pooled = has_compressor && (ratio > 1) && wgate_comp.has_value();
    std::vector<int64_t> inputs{
        x_norm, q_lora, seq_slot, positions, first_pos, bucket_meta,
        idx_wq, idx_weights_proj, rope_pairs, index_cache};
    if (has_compressor) {
      inputs.push_back(*wkv_comp);
      inputs.push_back(comp_norm.value_or(-1));
      inputs.push_back(idx_wk.value_or(-1));
      inputs.push_back(idx_k_norm.value_or(-1));
      inputs.push_back(rope_table.value_or(-1));
      inputs.push_back(compressed_cache.value_or(-1));
    }
    if (pooled) {
      inputs.push_back(*wgate_comp);
      inputs.push_back(comp_kv_state.value_or(-1));
      inputs.push_back(comp_score_state.value_or(-1));
    }
    return {FxOp::dsv4_key_source_select, std::move(inputs),
            FxDsv4KeySourceSelect{has_compressor ? 1 : 0, pooled ? 1 : 0,
                                  ratio, top_k, sequences, slot_capacity, rms_eps}};
  }
  static FxNode dsv4_sparse_attn(
      int64_t q, int64_t kv, int64_t seq_slot, int64_t positions, int64_t first_pos,
      int64_t sink, int64_t window_pool,
      std::optional<int64_t> compressed_cache, std::optional<int64_t> selection,
      int32_t sequences, int32_t window_size, float softmax_scale) {
    const bool has_comp = compressed_cache.has_value() && selection.has_value();
    std::vector<int64_t> inputs{q, kv, seq_slot, positions, first_pos, sink, window_pool};
    if (has_comp) {
      inputs.push_back(*compressed_cache);
      inputs.push_back(*selection);
    }
    return {FxOp::dsv4_sparse_attn, std::move(inputs),
            FxDsv4SparseAttn{has_comp ? 1 : 0, sequences, window_size, softmax_scale}};
  }
  static FxNode silu_and_mul(int64_t input, float clamp_limit) {
    return {FxOp::silu_and_mul, {input}, FxSiluMul{clamp_limit}};
  }
  static FxNode swiglu_oai(int64_t input, float alpha, float limit, float up_bias) {
    return {FxOp::swiglu_oai, {input}, FxSwigluOai{alpha, limit, up_bias}};
  }
  static FxNode apply_rope(int64_t input, int64_t sin_t, int64_t cos_t, int32_t mode) {
    return {FxOp::apply_rope, {input, sin_t, cos_t}, FxApplyRope{mode}};
  }
  static FxNode mxfp4_linear(int64_t input, int64_t weight, int64_t scale,
                             std::optional<int64_t> bias = std::nullopt) {
    std::vector<int64_t> inputs{input, weight, scale};
    if (bias.has_value()) inputs.push_back(*bias);
    return {FxOp::mxfp4_linear, std::move(inputs), {}};
  }
  static FxNode moe_router_topk(int64_t logits, std::optional<int64_t> bias, int32_t top_k,
                                int32_t scoring_mode, bool renormalize, float routed_scale) {
    std::vector<int64_t> inputs{logits};
    if (bias.has_value()) inputs.push_back(*bias);
    return {FxOp::moe_router_topk, std::move(inputs),
            FxMoeRouter{top_k, scoring_mode, renormalize ? 1 : 0, bias.has_value() ? 1 : 0, routed_scale}};
  }
  static FxNode rank_sum(int64_t input, int32_t world_size) {
    return {FxOp::rank_sum, {input}, FxRankSum{world_size}};
  }
  static FxNode fused_moe(int64_t hidden_states, int64_t w13_weight, int64_t w2_weight,
                          int64_t topk_weights, int64_t topk_ids,
                          std::optional<int64_t> w13_scale, std::optional<int64_t> w2_scale,
                          int32_t quant_mode, int32_t activation_mode,
                          int32_t ep_rank, int32_t ep_size,
                          float clamp_limit = 0.0f,
                          std::optional<int64_t> w13_col_exp = std::nullopt,
                          std::optional<int64_t> w2_col_exp = std::nullopt) {
    std::vector<int64_t> inputs{hidden_states, w13_weight, w2_weight, topk_weights, topk_ids};
    if (w13_scale.has_value()) inputs.push_back(*w13_scale);
    if (w2_scale.has_value()) inputs.push_back(*w2_scale);
    if (w13_col_exp.has_value()) inputs.push_back(*w13_col_exp);
    if (w2_col_exp.has_value()) inputs.push_back(*w2_col_exp);
    return {FxOp::fused_moe, std::move(inputs),
            FxFusedMoe{quant_mode, activation_mode, ep_rank, ep_size, clamp_limit}};
  }
  static FxNode gdn_attn(int64_t mixed_qkv, int64_t conv_state, int64_t weight_t,
                         std::optional<int64_t> bias, int64_t a_or_g, int64_t b_or_beta,
                         std::optional<int64_t> a_log, std::optional<int64_t> dt_bias,
                         int64_t query_start_loc, int64_t cache_indices,
                         int64_t has_initial_state, int64_t ssm_state,
                         int32_t num_k_heads, int32_t num_v_heads,
                         int32_t head_k_dim, int32_t head_v_dim,
                         bool apply_silu, int32_t pad_slot_id,
                         bool is_decode, float q_scale,
                         bool is_kda = false, float gate_lower_bound = 0.0f) {
    std::vector<int64_t> inputs{
        mixed_qkv, conv_state, weight_t, a_or_g, b_or_beta,
        query_start_loc, cache_indices, has_initial_state, ssm_state};
    if (bias.has_value()) inputs.push_back(*bias);
    const bool has_gating = a_log.has_value() || dt_bias.has_value();
    if (a_log.has_value()) inputs.push_back(*a_log);
    if (dt_bias.has_value()) inputs.push_back(*dt_bias);
    return {FxOp::gdn_attn, std::move(inputs),
            FxGdnAttn{bias.has_value() ? 1 : 0, has_gating ? 1 : 0,
                      num_k_heads, num_v_heads, head_k_dim, head_v_dim,
                      apply_silu ? 1 : 0, pad_slot_id, is_decode ? 1 : 0, q_scale,
                      is_kda ? 1 : 0, gate_lower_bound}};
  }
  static FxNode full_like(int64_t ref, float float_value, int64_t int_value,
                          int32_t scalar_type, bool is_integral) {
    return {FxOp::full_like, {ref}, FxConstant{float_value, int_value, scalar_type, is_integral}};
  }
  static FxNode shard_embedding(int64_t input, int64_t weight,
                                int64_t org_start, int64_t org_end,
                                int64_t added_start, int64_t added_end,
                                int64_t added_offset) {
    return {FxOp::shard_embedding, {input, weight},
            FxShardEmbedding{org_start, org_end, added_start, added_end, added_offset}};
  }
  void append_normalized(std::ostream& output) const;
};

}  // namespace gaudirt::generic
