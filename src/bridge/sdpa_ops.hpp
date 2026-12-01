// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

#include <optional>

namespace gaudirt::generic {

at::Tensor sdpa_validated(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                          const std::optional<at::Tensor>& attn_mask, bool is_causal,
                          bool has_scale, double scale, bool enable_gqa,
                          bool is_seq_first = false);

at::Tensor sdpa_with_sink_op(const at::Tensor& query, const at::Tensor& key,
                             const at::Tensor& value, const at::Tensor& sinks,
                             const std::optional<at::Tensor>& attn_mask,
                             bool is_causal, std::optional<double> scale,
                             bool enable_gqa, bool is_seq_first = false);

at::Tensor sdpa_with_sink_validated(const at::Tensor& query, const at::Tensor& key,
                                    const at::Tensor& value, const at::Tensor& sinks,
                                    const std::optional<at::Tensor>& attn_mask,
                                    bool is_causal, bool has_scale, double scale,
                                    bool enable_gqa, bool is_seq_first = false);

at::Tensor scaled_dot_product_attention_op(const at::Tensor& query, const at::Tensor& key,
                                           const at::Tensor& value,
                                           const std::optional<at::Tensor>& attn_mask,
                                           double dropout_p, bool is_causal,
                                           std::optional<double> scale, bool enable_gqa);

at::Tensor block_sparse_sdpa_validated(const at::Tensor& query, const at::Tensor& key,
                                       const at::Tensor& value, const at::Tensor& block_indices,
                                       int64_t block_size, bool has_scale, double scale,
                                       bool use_fp8, bool is_seq_first = false);

at::Tensor block_sparse_sdpa_op(const at::Tensor& query, const at::Tensor& key,
                                const at::Tensor& value, const at::Tensor& block_indices,
                                int64_t block_size, std::optional<double> scale, bool use_fp8);

at::Tensor block_topk_op(const at::Tensor& scores, int64_t k);

at::Tensor pooled_kv_topk_op(const at::Tensor& query, const at::Tensor& key,
                             const std::optional<at::Tensor>& prior_bias,
                             int64_t block_size, int64_t k_sel, double keep_ratio,
                             bool is_seq_first = false);

}  // namespace gaudirt::generic
