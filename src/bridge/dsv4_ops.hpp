// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace gaudirt::generic {

at::Tensor act_qdq_fp8_g32_op(const at::Tensor& input);

std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_mix_stats_op(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters);

at::Tensor mhc_combine_op(const at::Tensor& residual, const at::Tensor& pre);

at::Tensor engram_gate_op(
    const at::Tensor& streams,
    const at::Tensor& kv,
    const at::Tensor& gate_product,
    double epsilon,
    double clamp_value);

at::Tensor rope_tail_op(
    const at::Tensor& input,
    const at::Tensor& rope_table,
    const at::Tensor& positions,
    int64_t rope_dim,
    bool inverse);

at::Tensor grouped_linear_op(const at::Tensor& input, const at::Tensor& weight);

at::Tensor dsv4_key_source_select_op(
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
    const at::Tensor& idx_weights_proj,
    const std::optional<at::Tensor>& rope_table,
    const at::Tensor& rope_pairs,
    std::optional<at::Tensor> compressed_cache,
    at::Tensor index_cache,
    std::optional<at::Tensor> comp_kv_state,
    std::optional<at::Tensor> comp_score_state,
    int64_t ratio,
    int64_t top_k,
    int64_t sequences,
    int64_t slot_capacity,
    double rms_eps);

at::Tensor dsv4_sparse_attn_op(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& seq_slot,
    const at::Tensor& positions,
    const at::Tensor& first_pos,
    const at::Tensor& sink,
    at::Tensor window_pool,
    const std::optional<at::Tensor>& compressed_cache,
    const std::optional<at::Tensor>& selection,
    int64_t sequences,
    int64_t window_size,
    double softmax_scale);

}  // namespace gaudirt::generic
