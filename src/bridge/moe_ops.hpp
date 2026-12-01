// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "graph_builder.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace gaudirt::generic {

at::Tensor swiglu_oai(const at::Tensor& gate_up, double alpha = 1.702,
                      double limit = 7.0, double up_bias = 1.0);

at::Tensor rms_norm_gated(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& weight,
                          double epsilon, int64_t gate_mode, int64_t norm_before_gate);

at::Tensor mxfp4_linear(const at::Tensor& input, const at::Tensor& weight,
                        const at::Tensor& weight_scale, const std::optional<at::Tensor>& bias);

std::tuple<at::Tensor, at::Tensor> moe_router_topk_validated(
    const at::Tensor& logits, const std::optional<at::Tensor>& correction_bias,
    int64_t top_k, int64_t scoring_mode, bool renormalize, double routed_scale);

at::Tensor fused_moe_validated(const at::Tensor& hidden_states,
                               const at::Tensor& w13_weight,
                               const at::Tensor& w2_weight,
                               const at::Tensor& topk_weights,
                               const at::Tensor& topk_ids,
                               const std::optional<at::Tensor>& w13_scale,
                               const std::optional<at::Tensor>& w2_scale,
                               int64_t quant_mode,
                               int64_t activation_mode,
                               int64_t ep_rank,
                               int64_t ep_size,
                               double clamp_limit = 0.0,
                               const std::optional<at::Tensor>& w13_col_exp = std::nullopt,
                               const std::optional<at::Tensor>& w2_col_exp = std::nullopt);

}  // namespace gaudirt::generic
