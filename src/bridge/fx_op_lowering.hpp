// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fx_node.hpp"
#include "graph_builder.hpp"
#include "part_ops.hpp"
#include "tensor_spec.hpp"

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gaudirt::generic {

synTensor emit_cast(SynapseGraphBuilder& builder, synTensor input,
                    const std::vector<uint64_t>& syn_dims,
                    at::ScalarType from, at::ScalarType to,
                    synTensor target_out = nullptr);

synTensor emit_broadcast_to(SynapseGraphBuilder& builder, synTensor input, synDataType dtype,
                            const std::vector<uint64_t>& src_syn_dims,
                            const std::vector<uint64_t>& dst_syn_dims,
                            synTensor target_out = nullptr);

synTensor emit_constant(SynapseGraphBuilder& builder, at::ScalarType dtype,
                        const std::vector<uint64_t>& syn_dims,
                        float float_value, int64_t int_value, bool is_integral,
                        synTensor target_out = nullptr);

void emit_ewise_unary(SynapseGraphBuilder& builder, synTensor input, synTensor output,
                      at::ScalarType dtype, const std::vector<uint64_t>& syn_dims,
                      int32_t op_code, float alpha = 0.f, float beta = 0.f);

void emit_isnan(SynapseGraphBuilder& builder, synTensor input, synTensor output,
                at::ScalarType dtype);

void emit_logical_not(SynapseGraphBuilder& builder, synTensor input, synTensor output);

void emit_binary_pointwise(SynapseGraphBuilder& builder, FxOp op, synTensor left, synTensor right,
                           synTensor output, at::ScalarType in_dtype,
                           const std::vector<uint64_t>& left_dims,
                           const std::vector<uint64_t>& right_dims,
                           const std::vector<uint64_t>& out_dims);

void emit_where(SynapseGraphBuilder& builder, synTensor cond, synTensor x, synTensor y,
                synTensor output, at::ScalarType dtype,
                const std::vector<uint64_t>& cond_dims,
                const std::vector<uint64_t>& x_dims,
                const std::vector<uint64_t>& y_dims,
                const std::vector<uint64_t>& out_dims);

void emit_gated_mul(SynapseGraphBuilder& builder, bool is_gelu, int32_t approximate,
                    synTensor input, synTensor output,
                    const std::vector<uint64_t>& in_syn_dims,
                    const std::vector<uint64_t>& out_syn_dims,
                    float clamp_limit = 0.0f);

void emit_rotary_pos(SynapseGraphBuilder& builder, synTensor q, synTensor k, synTensor cache,
                     synTensor positions, synTensor q_out, synTensor k_out,
                     const std::vector<uint64_t>& q_syn_dims,
                     const std::vector<uint64_t>& k_syn_dims,
                     at::ScalarType pos_dtype, uint64_t rows,
                     int32_t head_dim, int32_t rotary_dim, bool is_neox);

void emit_reduction(SynapseGraphBuilder& builder, FxOp op, synTensor input, synTensor output,
                    at::ScalarType dtype, const std::vector<uint64_t>& in_syn_dims,
                    const std::vector<uint64_t>& out_syn_dims, int64_t pt_dim, bool keepdim);

void emit_softmax(SynapseGraphBuilder& builder, bool is_log, synTensor input, synTensor output,
                  at::ScalarType dtype, const std::vector<uint64_t>& syn_dims, int64_t pt_dim);

void emit_layer_norm(SynapseGraphBuilder& builder, synTensor input, synTensor weight,
                     synTensor bias, synTensor output, synTensor mean_out, synTensor rstd_out,
                     at::ScalarType dtype, const std::vector<uint64_t>& syn_dims, float eps);

void emit_generic_rms_norm(SynapseGraphBuilder& builder, synTensor input, synTensor weight,
                           synTensor output, at::ScalarType dtype,
                           const std::vector<uint64_t>& syn_dims, float eps,
                           float weight_offset = 0.0f);

void emit_adaln_modulate(SynapseGraphBuilder& builder, synTensor x, synTensor mod_table,
                         synTensor adaln_idx, synTensor gamma, synTensor output,
                         const std::vector<uint64_t>& x_syn_dims, float epsilon,
                         int32_t shift_chunk, int32_t scale_chunk, int32_t has_gamma);

void emit_gated_residual_add(SynapseGraphBuilder& builder, synTensor residual, synTensor sub,
                             synTensor mod_table, synTensor adaln_idx, synTensor output,
                             const std::vector<uint64_t>& syn_dims, int32_t gate_chunk);

void emit_mhc_pre(SynapseGraphBuilder& builder, synTensor residual, synTensor fn,
                  synTensor scale, synTensor base, synTensor out_y,
                  synTensor out_res, synTensor out_post, uint64_t tokens, uint64_t width,
                  float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
                  float post_mult, int32_t sinkhorn_iters);

void emit_mhc_post(SynapseGraphBuilder& builder, synTensor x, synTensor residual,
                   synTensor h_post, synTensor h_res, synTensor output,
                   uint64_t tokens, uint64_t width);

void emit_act_qdq_fp8_g32(SynapseGraphBuilder& builder, synTensor input, synTensor output,
                          const std::vector<uint64_t>& syn_dims);

void emit_mhc_mix_stats(SynapseGraphBuilder& builder, synTensor residual, synTensor fn,
                        bool fn_is_bf16_pair, synTensor scale, synTensor base,
                        synTensor out_pre, synTensor out_post, synTensor out_comb,
                        uint64_t tokens, uint64_t width,
                        float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
                        float post_mult, int32_t sinkhorn_iters);

void emit_mhc_combine(SynapseGraphBuilder& builder, synTensor residual, synTensor pre,
                      synTensor output, uint64_t tokens, uint64_t width);

void emit_engram_gate_fx(SynapseGraphBuilder& builder, synTensor streams, synTensor kv,
                         synTensor gate_product, synTensor output,
                         uint64_t tokens, uint64_t width, float epsilon, float clamp_value);

void emit_rope_tail(SynapseGraphBuilder& builder, synTensor input, synTensor table,
                    synTensor positions, synTensor output,
                    const std::vector<uint64_t>& syn_dims, at::ScalarType pos_dtype,
                    int32_t rope_dim, int32_t inverse);

void emit_grouped_linear(SynapseGraphBuilder& builder, synTensor input, synTensor weight,
                         synTensor output, uint64_t tokens, uint64_t groups,
                         uint64_t k_dim, uint64_t n_dim);

void lower_shard_embedding(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& spec,
                           uint32_t bucket, synTensor row_count,
                           const std::vector<synTensor>& values, synTensor output);

void lower_feature_slice(SynapseGraphBuilder& builder, size_t op_index,
                         const std::vector<int64_t>& roles,
                         const std::vector<FxNode>& operations,
                         const std::vector<int64_t>& outputs,
                         const std::vector<TensorSpec>& specs, uint32_t bucket,
                         std::vector<synTensor>& values);

void lower_slice_dim(SynapseGraphBuilder& builder, size_t op_index,
                     const std::vector<int64_t>& roles,
                     const std::vector<FxNode>& operations,
                     const std::vector<int64_t>& outputs,
                     const std::vector<TensorSpec>& specs, uint32_t bucket,
                     std::vector<synTensor>& values);

void lower_scalar_arith(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& spec,
                        uint32_t bucket, const std::vector<synTensor>& values, synTensor output);

void lower_scalar_cmp(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& in_spec,
                      const TensorSpec& out_spec, uint32_t bucket,
                      const std::vector<synTensor>& values, synTensor output);

void lower_binary_arith(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& spec,
                        const std::vector<TensorSpec>& specs, uint32_t bucket,
                        const std::vector<synTensor>& values, synTensor output);

void lower_block_fp8_linear(SynapseGraphBuilder& builder, synDeviceId device_id, const FxNode& op,
                            const std::vector<TensorSpec>& specs, uint32_t bucket,
                            const std::vector<synTensor>& values, synTensor output);

void lower_fp8_linear(SynapseGraphBuilder& builder, synDeviceId device_id, const FxNode& op,
                      const std::vector<TensorSpec>& specs, uint32_t bucket,
                      const std::vector<synTensor>& values, synTensor output);

struct RmsNormGatedParams {
  float epsilon;
  int32_t gate_mode;
  int32_t norm_before_gate;
};

void emit_rms_norm_gated(SynapseGraphBuilder& builder, synTensor x, synTensor gate,
                         synTensor weight, synTensor out, float epsilon,
                         int32_t gate_mode, int32_t norm_before_gate, bool gamma_f32);

void emit_moe_router_topk(SynapseGraphBuilder& builder, synTensor logits, synTensor bias_f32,
                          synTensor out_weights, synTensor out_ids, bool is_bf16,
                          int32_t top_k, int32_t scoring_mode, int32_t renormalize,
                          int32_t has_bias, float routed_scale);

void emit_mxfp4_dequant(SynapseGraphBuilder& builder, synTensor packed_w,
                        synTensor scales, synTensor dst_bf16);

void lower_rms_norm_gated(SynapseGraphBuilder& builder, const FxNode& op,
                          const std::vector<TensorSpec>& specs, uint32_t bucket,
                          const std::vector<synTensor>& values, synTensor output);

void lower_mxfp4_linear(SynapseGraphBuilder& builder, const FxNode& op,
                        const std::vector<TensorSpec>& specs, uint32_t bucket,
                        const std::vector<synTensor>& values, synTensor output);

void emit_fused_moe_subgraph(SynapseGraphBuilder& builder,
                             synTensor x,
                             synTensor w13,
                             synTensor s13,
                             synTensor w2,
                             synTensor s2,
                             synTensor topk_ids,
                             synTensor topk_w,
                             synTensor out,
                             uint64_t t_bucket,
                             uint64_t hidden,
                             uint64_t inter,
                             uint64_t local_experts,
                             uint64_t top_k,
                             int64_t quant_mode,
                             int64_t act_mode,
                             int32_t local_begin,
                             int64_t ep_size,
                             synTensor row_count = nullptr,
                             synTensor mxfp4_lut = nullptr,
                             float clamp_limit = 0.0f,
                             synTensor up_col_exp = nullptr,
                             synTensor down_col_exp = nullptr);

void emit_gdn_recurrence_subgraph(SynapseGraphBuilder& builder,
                                  synTensor q,
                                  synTensor kk,
                                  synTensor vv,
                                  synTensor a_g_in,
                                  bool a_bf16,
                                  synTensor b_beta_in,
                                  bool b_bf16,
                                  synTensor a_log,
                                  synTensor dt_b,
                                  synTensor qsl,
                                  synTensor c_idx,
                                  synTensor has_init,
                                  synTensor ssm_in,
                                  synTensor ssm_out,
                                  synTensor out,
                                  uint64_t t_bucket,
                                  uint64_t b_alloc,
                                  int32_t batch_size,
                                  uint64_t hv,
                                  uint64_t k,
                                  uint64_t v,
                                  uint64_t ssm_slots,
                                  int32_t pad_slot_id,
                                  bool is_decode,
                                  bool state_bf16,
                                  bool fuse_gating,
                                  float q_scale,
                                  bool force_wy_eligible = false,
                                  bool is_kda = false,
                                  float gate_lower_bound = 0.0f);

void emit_gdn_attn_subgraph(SynapseGraphBuilder& builder,
                            synTensor x,
                            synTensor wt_in,
                            bool wt_bf16,
                            synTensor bias_in,
                            bool has_bias,
                            bool bias_bf16,
                            synTensor conv_in,
                            synTensor conv_out_st,
                            synTensor a_g_in,
                            bool a_bf16,
                            synTensor b_beta_in,
                            bool b_bf16,
                            synTensor a_log_in,
                            bool alog_bf16,
                            synTensor dt_b_in,
                            bool dtb_bf16,
                            synTensor qsl,
                            synTensor c_idx,
                            synTensor has_init,
                            synTensor ssm_in,
                            synTensor ssm_out,
                            synTensor out,
                            uint64_t t_bucket,
                            uint64_t b_alloc,
                            int32_t batch_size,
                            uint64_t d_total,
                            uint64_t w,
                            uint64_t ssm_slots,
                            uint64_t h,
                            uint64_t hv,
                            uint64_t k,
                            uint64_t v,
                            bool apply_silu,
                            int32_t pad_slot_id,
                            bool is_decode,
                            bool state_bf16,
                            bool fuse_gating,
                            float q_scale,
                            synTensor row_count = nullptr,
                            bool force_wy_eligible = false,
                            bool is_kda = false,
                            float gate_lower_bound = 0.0f);

void lower_fused_moe(SynapseGraphBuilder& builder, const FxNode& op,
                     const std::vector<TensorSpec>& specs, uint32_t bucket,
                     synTensor row_count, synTensor mxfp4_lut,
                     const std::vector<synTensor>& values,
                     synTensor output);

void lower_gdn_attn(SynapseGraphBuilder& builder, const FxNode& op,
                    const std::vector<TensorSpec>& specs, uint32_t bucket,
                    synTensor row_count, synTensor conv_out_st, synTensor ssm_out_st,
                    const std::vector<synTensor>& values, synTensor output);

struct Dsv4KeySourceEmitArgs {
  bool has_compressor = false;
  bool pooled = false;
  uint64_t t_bucket = 0;
  uint64_t hidden = 0;
  uint64_t q_lora_rank = 0;
  uint64_t key_width = 0;
  uint64_t index_dim = 0;
  uint64_t index_heads = 0;
  uint64_t ratio = 1;
  int32_t top_k = 0;
  uint64_t sequences = 0;
  uint64_t slot_capacity = 0;
  uint64_t index_bucket = 0;
  float rms_eps = 1e-6f;
  // RMW alias slot indices (only used when has_compressor / pooled).
  int comp_in_slot = -1;
  int comp_out_slot = -1;
  int idx_view_in_slot = -1;
  int idx_view_out_slot = -1;
  int ckv_in_slot = -1;
  int ckv_out_slot = -1;
  int csc_in_slot = -1;
  int csc_out_slot = -1;
};

void emit_dsv4_key_source_select(
    SynapseGraphBuilder& builder, const Dsv4KeySourceEmitArgs& args,
    synTensor t_x, synTensor t_ql, synTensor t_ss, synTensor t_pos, synTensor t_fpos,
    synTensor t_wq, synTensor t_wproj, synTensor t_rpairs,
    synTensor t_wkv, synTensor t_cnorm, synTensor t_wk, synTensor t_knorm,
    synTensor t_rtbl, synTensor t_wgate,
    synTensor& t_comp_cache, synTensor& t_idx_view,
    synTensor t_ckv, synTensor t_csc, synTensor t_sel);

struct Dsv4SparseAttnEmitArgs {
  bool has_comp = false;
  uint64_t t_bucket = 0;
  uint64_t num_heads = 0;
  uint64_t head_dim = 0;
  uint64_t sequences = 0;
  uint64_t window_size = 0;
  uint64_t pool_rows = 0;
  uint64_t comp_keys = 0;
  float softmax_scale = 1.0f;
  int pool_in_slot = -1;
  int pool_out_slot = -1;
};

void emit_dsv4_sparse_attn(
    SynapseGraphBuilder& builder, const Dsv4SparseAttnEmitArgs& args,
    synTensor t_q, synTensor t_kv, synTensor t_ss, synTensor t_pos, synTensor t_fpos,
    synTensor t_sink, synTensor& t_pool,
    synTensor t_comp, synTensor t_sel, synTensor t_out);

}  // namespace gaudirt::generic
