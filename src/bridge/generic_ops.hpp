// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace gaudirt::generic {

at::Tensor act_qdq_fp8_g32_op(const at::Tensor& input);

at::Tensor fp8_g32_linear_op(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& bias = std::nullopt,
    bool qdq_act = false);

at::Tensor host_gather_fp8_e8m0_op(
    const at::Tensor& weight_u8,
    const at::Tensor& scale_u8,
    const at::Tensor& indices);

at::Tensor rope_tail_op(
    const at::Tensor& input,
    const at::Tensor& rope_table,
    const at::Tensor& positions,
    int64_t rope_dim,
    bool inverse);

at::Tensor grouped_linear_op(const at::Tensor& input, const at::Tensor& weight);

std::tuple<at::Tensor, at::Tensor, at::Tensor> sinkhorn_stream_stats_op(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& scale,
    const at::Tensor& base,
    double rms_eps,
    double pre_eps,
    double sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters);

at::Tensor stream_combine_op(const at::Tensor& residual, const at::Tensor& pre);

at::Tensor stream_post_op(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb);

at::Tensor gated_rms_residual_op(
    const at::Tensor& streams,
    const at::Tensor& kv,
    const at::Tensor& gate_product,
    double epsilon,
    double clamp_value);

at::Tensor compressed_kv_select_op(
    const at::Tensor& x_norm,
    const at::Tensor& q_lora,
    const at::Tensor& seq_slot,
    const at::Tensor& positions,
    const at::Tensor& first_pos,
    const at::Tensor& bucket_meta,
    const std::optional<at::Tensor>& wkv_comp,
    const std::optional<at::Tensor>& wgate_comp,
    const std::optional<at::Tensor>& comp_norm,
    const std::optional<at::Tensor>& idx_wk,
    const std::optional<at::Tensor>& idx_k_norm,
    const at::Tensor& idx_wq,
    const at::Tensor& idx_wproj,
    const std::optional<at::Tensor>& rope_table,
    const at::Tensor& rope_pairs,
    const std::optional<at::Tensor>& comp_cache,
    const at::Tensor& index_cache,
    const std::optional<at::Tensor>& comp_kv_state,
    const std::optional<at::Tensor>& comp_score_state,
    int64_t ratio,
    int64_t top_k,
    int64_t sequences,
    int64_t slot_capacity,
    double rms_eps);

at::Tensor window_sparse_attn_op(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& seq_slot,
    const at::Tensor& positions,
    const at::Tensor& first_pos,
    const at::Tensor& sink,
    const at::Tensor& window_pool,
    const std::optional<at::Tensor>& compressed_cache,
    const std::optional<at::Tensor>& selection,
    int64_t sequences,
    int64_t window_size,
    double softmax_scale);

}  // namespace gaudirt::generic
