// SPDX-License-Identifier: Apache-2.0
#include "sparse_attention.hpp"
#include <climits>
#include <cmath>
#include <stdexcept>

namespace gaudirt::generic {
namespace {
float resolved_scale(const SparseAttentionShape& s) {
  const float scale = (s.softmax_scale == 0.0f)
      ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)))
      : s.softmax_scale;
  if (!std::isfinite(scale) || scale <= 0.0f)
    throw std::invalid_argument("sparse attention: softmax_scale must be finite and positive");
  return scale;
}
}  // namespace
void emit_sparse_attention(SynapseGraphBuilder& graph, const SparseAttentionShape& s,
                           synTensor q, synTensor pool, synTensor gather_idx,
                           synTensor mask_idx, synTensor sink, synTensor out) {
  if (!s.tokens || !s.pool_rows || s.pool_rows > INT_MAX ||
      !s.keys || (s.keys % 128) != 0 || s.tokens > INT_MAX / s.keys ||
      !s.num_heads || !s.head_dim)
    throw std::invalid_argument("invalid sparse attention shape");
  const float scale = resolved_scale(s);
  const auto flat_indices = graph.tensor(syn_type_int32, {s.keys*s.tokens}, -1);
  const auto flat_kv = graph.tensor(syn_type_bf16, {s.head_dim,s.keys*s.tokens}, s.debug_gathered_slot);
  const auto kv = graph.tensor(syn_type_bf16, {s.head_dim,s.keys,s.tokens}, -1);
  const auto scores = graph.tensor(syn_type_float, {s.keys,s.num_heads,s.tokens}, s.debug_scores_slot);
  const auto probabilities = graph.tensor(syn_type_bf16, {s.keys,s.num_heads,s.tokens}, s.debug_probabilities_slot);
  graph.node({"reshape", {gather_idx}, {flat_indices}, {}});
  ns_GatherKernel::ParamsV2 gather{}; gather.axis = 1;
  graph.node({"gather_fwd_bf16", {pool, flat_indices}, {flat_kv}, gather});
  graph.node({"reshape", {flat_kv}, {kv}, {}});
  graph.node({"batch_gemm", {q, kv}, {scores}, synGEMMParams{false, true}});
  graph.node({"gk_attn_sink_softmax_bf16_v1", {scores, mask_idx, sink}, {probabilities}, scale});
  graph.node({"batch_gemm", {probabilities, kv}, {out}, synGEMMParams{false, false}});
}
void emit_sparse_attention_tile(SynapseGraphBuilder& graph, const SparseAttentionShape& s,
                                synTensor q, synTensor tile, synTensor mask_idx,
                                synTensor sink, synTensor out) {
  if (!s.tokens || !s.keys || (s.keys % 128) != 0 || s.tokens > INT_MAX / s.keys ||
      !s.num_heads || !s.head_dim)
    throw std::invalid_argument("invalid sparse attention tile shape");
  const float scale = resolved_scale(s);
  const auto scores = graph.tensor(syn_type_float, {s.keys,s.num_heads,s.tokens}, s.debug_scores_slot);
  const auto probabilities = graph.tensor(syn_type_bf16, {s.keys,s.num_heads,s.tokens}, s.debug_probabilities_slot);
  graph.node({"batch_gemm", {q, tile}, {scores}, synGEMMParams{false, true}});
  graph.node({"gk_attn_sink_softmax_bf16_v1", {scores, mask_idx, sink}, {probabilities}, scale});
  graph.node({"batch_gemm", {probabilities, tile}, {out}, synGEMMParams{false, false}});
}
}
