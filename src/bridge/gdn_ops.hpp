// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "graph_builder.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace gaudirt::generic {

at::Tensor causal_conv1d_update_validated(const at::Tensor& x,
                                         const at::Tensor& conv_state,
                                         const at::Tensor& weight_t,
                                         const std::optional<at::Tensor>& bias,
                                         const at::Tensor& state_indices,
                                         bool apply_silu,
                                         int64_t pad_slot_id);

at::Tensor causal_conv1d_fn_validated(const at::Tensor& x,
                                     const at::Tensor& conv_state,
                                     const at::Tensor& weight_t,
                                     const std::optional<at::Tensor>& bias,
                                     const at::Tensor& query_start_loc,
                                     const at::Tensor& cache_indices,
                                     const at::Tensor& has_initial_state,
                                     bool apply_silu,
                                     int64_t pad_slot_id);

at::Tensor gdn_recurrent_validated(const at::Tensor& q,
                                   const at::Tensor& k,
                                   const at::Tensor& v,
                                   const at::Tensor& a_or_g,
                                   const at::Tensor& b_or_beta,
                                   const std::optional<at::Tensor>& A_log,
                                   const std::optional<at::Tensor>& dt_bias,
                                   const at::Tensor& query_start_loc,
                                   const at::Tensor& cache_indices,
                                   const at::Tensor& has_initial_state,
                                   const at::Tensor& ssm_state,
                                   double q_scale,
                                   double gate_lower_bound = 0.0);

at::Tensor gdn_attn_validated(const at::Tensor& mixed_qkv,
                              const at::Tensor& conv_state,
                              const at::Tensor& weight_t,
                              const std::optional<at::Tensor>& bias,
                              const at::Tensor& a_or_g,
                              const at::Tensor& b_or_beta,
                              const std::optional<at::Tensor>& A_log,
                              const std::optional<at::Tensor>& dt_bias,
                              const at::Tensor& query_start_loc,
                              const at::Tensor& cache_indices,
                              const at::Tensor& has_initial_state,
                              const at::Tensor& ssm_state,
                              int64_t num_k_heads,
                              int64_t num_v_heads,
                              int64_t head_k_dim,
                              int64_t head_v_dim,
                              bool apply_silu,
                              int64_t pad_slot_id,
                              bool is_decode,
                              double q_scale,
                              double gate_lower_bound = 0.0);

void mamba_slot_clear_(at::Tensor& state, const at::Tensor& slots);

void mamba_slot_copy_(at::Tensor& state, const at::Tensor& src_slots, const at::Tensor& dst_slots);

std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre_op(
    const at::Tensor& residual, const at::Tensor& fn,
    const at::Tensor& hc_scale, const at::Tensor& hc_base,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double post_mult, int64_t sinkhorn_iters);

at::Tensor mhc_post_op(
    const at::Tensor& x, const at::Tensor& residual,
    const at::Tensor& h_post, const at::Tensor& h_res);

}  // namespace gaudirt::generic
