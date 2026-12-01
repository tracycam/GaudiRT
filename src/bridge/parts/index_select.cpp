// SPDX-License-Identifier: Apache-2.0
#include "index_select.hpp"
#include "dense.hpp"
#include "../graph_builder.hpp"
#include <climits>
#include <stdexcept>

namespace gaudirt::generic {
namespace {
struct SelectParams { int32_t k, offset; };

void topk(SynapseGraphBuilder& graph, const IndexSelectShape& shape, synTensor scores,
          synTensor limits, synTensor result, synTensor base) {
  const uint64_t words = ((shape.positions + 2047) / 2048) * 64;
  const auto gt = graph.tensor(syn_type_int32, {words, shape.tokens}, shape.debug_gt_slot);
  const auto eq = graph.tensor(syn_type_int32, {words, shape.tokens}, shape.debug_eq_slot);
  graph.node({"gk_topk_mark_bf16_v1", {scores, limits}, {gt, eq}, shape.k});
  const SelectParams params{shape.k, shape.offset};
  if (base)
    graph.node({"gk_topk_emit_base_i32_v1", {gt, eq, base}, {result},
                pack_node_params(params)});
  else
    graph.node({"gk_topk_emit_i32_v1", {gt, eq}, {result}, pack_node_params(params)});
}

void rank(SynapseGraphBuilder& graph, const IndexSelectShape& shape, synTensor q,
          synTensor keys, synTensor weights, synTensor limits, synTensor selection,
          synTensor base) {
  if (!shape.index_heads || shape.index_heads > INT32_MAX)
    throw std::invalid_argument("index select: index_heads must be positive");
  const uint64_t padded = (shape.positions + 127) & ~uint64_t{127};
  auto raw = graph.tensor(syn_type_bf16, {shape.positions, shape.index_heads, shape.tokens}, -1);
  auto scores = graph.tensor(syn_type_bf16, {padded, shape.tokens},
                             shape.debug_scores_slot);
  graph.node({"batch_gemm", {q, keys}, {raw}, synGEMMParams{false, true}});
  graph.node({"gk_indexer_score_bf16_v1", {raw, weights, limits}, {scores}, {}});
  topk(graph, shape, scores, limits, selection, base);
}
}  // namespace

uint64_t index_select_rows(const IndexSelectShape& s) {
  if (!s.sequences || !s.positions) throw std::invalid_argument("invalid selection layout");
  if (s.sequences > 1 && !s.slot_capacity)
    throw std::invalid_argument("a multi-slot selection needs the cache rows of one slot");
  return (s.sequences - 1) * s.slot_capacity + s.positions;
}

void emit_topk_select(SynapseGraphBuilder& graph, const IndexSelectShape& shape,
                      synTensor scores, synTensor limits, synTensor result) {
  topk(graph, shape, scores, limits, result, nullptr);
}
void emit_index_score_select(SynapseGraphBuilder& graph, const IndexSelectShape& shape,
                             synTensor q, synTensor keys, synTensor weights, synTensor limits, synTensor result) {
  if (!shape.index_dim || (shape.index_dim % 128) != 0)
    throw std::invalid_argument("index score select: index_dim must be positive and 128-aligned");
  const auto keys_batched = graph.tensor(syn_type_bf16, {shape.index_dim, shape.positions, 1}, -1);
  graph.node({"reshape", {keys}, {keys_batched}, {}});
  rank(graph, shape, q, keys_batched, weights, limits, result, nullptr);
}

void emit_index_query(SynapseGraphBuilder& graph, const IndexQueryShape& s, synTensor x_norm,
                      synTensor qr, synTensor positions, const IndexQueryWeights& w,
                      synTensor q, synTensor weights) {
  const auto t = s.tokens;
  if (!t || t > UINT64_C(1) << 31 || !s.q_lora_rank || !s.index_heads ||
      !s.index_dim || (s.index_dim % 128) != 0 ||
      !qr || !x_norm || !w.wq || !w.weights_proj || !w.rope_pairs)
    throw std::invalid_argument("invalid index query shape or weights");
  const uint64_t proj_width = s.index_heads * s.index_dim;
  auto projection = graph.tensor(syn_type_bf16, {proj_width, t}, -1);
  emit_dense_linear(graph, DenseLinearShape{.tokens = t, .input_width = s.q_lora_rank,
                                            .output_width = proj_width},
                    qr, PreparedDenseWeight{.weight = w.wq}, projection);
  auto x4 = graph.tensor(syn_type_bf16, {s.index_dim, s.index_heads, 1, t}, -1);
  auto y4 = graph.tensor(syn_type_bf16, {s.index_dim, s.index_heads, 1, t}, -1);
  auto rotated = graph.tensor(syn_type_bf16, {s.index_dim, s.index_heads, t}, -1);
  graph.node({"reshape", {projection}, {x4}, {}});
  graph.node({"gk_rope_last64_bf16_v1", {x4, positions, w.rope_pairs}, {y4}, {}});
  graph.node({"reshape", {y4}, {rotated}, {}});
  auto flat = graph.tensor(syn_type_bf16, {s.index_dim, s.index_heads * t}, -1);
  auto quantised = graph.tensor(syn_type_bf16, {s.index_dim, s.index_heads * t}, -1);
  graph.node({"reshape", {rotated}, {flat}, {}});
  graph.node({"gk_act_qdq_fp4_g32_bf16_v1", {flat}, {quantised}, {}});
  graph.node({"reshape", {quantised}, {q}, {}});
  graph.node({"gemm", {x_norm, w.weights_proj}, {weights}, synGEMMParams{false, true}});
}

void emit_index_select(SynapseGraphBuilder& graph, const IndexSelectShape& s, synTensor q,
                       synTensor index_keys, synTensor weights, synTensor positions,
                       synTensor seq_slot, synTensor selection) {
  if (!s.tokens || s.k <= 0 || s.k % 64 || s.ratio < 1 || !s.positions || s.positions % 128 ||
      s.required > s.positions || !s.index_dim || (s.index_dim % 128) != 0 ||
      !seq_slot || !index_keys)
    throw std::invalid_argument(
        "invalid compressed-key selection shape: the scored bucket must be a multiple of 128 "
        "and cover the step's reach");
  if (s.sequences > 1 && (!s.slot_capacity || s.positions > s.slot_capacity))
    throw std::invalid_argument(
        "a multi-slot selection needs a bucket no wider than one slot's cache rows");
  if (index_select_rows(s) > INT32_MAX || s.tokens > INT32_MAX / s.positions)
    throw std::invalid_argument("selection layout exceeds the cache row range");
  auto limits = graph.tensor(syn_type_int32, {s.tokens}, s.limits_slot);
  auto base = graph.tensor(syn_type_int32, {s.tokens}, -1);
  auto rows = graph.tensor(syn_type_int32, {s.positions, s.tokens}, -1);
  struct { int32_t ratio, capacity, bucket; } params{
      s.ratio, int32_t(s.slot_capacity), int32_t(s.positions)};
  graph.node({"gk_index_rows_i32_v1", {positions, seq_slot}, {limits, base, rows},
              pack_node_params(params)});
  const uint64_t window = s.positions * s.tokens;
  auto flat = graph.tensor(syn_type_int32, {window}, -1);
  auto gathered = graph.tensor(syn_type_bf16, {s.index_dim, window}, -1);
  auto keys_batched = graph.tensor(syn_type_bf16, {s.index_dim, s.positions, s.tokens}, -1);
  ns_GatherKernel::ParamsV2 gather{};
  gather.axis = 1;
  graph.node({"reshape", {rows}, {flat}, {}});
  graph.node({"gather_fwd_bf16", {index_keys, flat}, {gathered}, gather});
  graph.node({"reshape", {gathered}, {keys_batched}, {}});
  rank(graph, s, q, keys_batched, weights, limits, selection, base);
}
}  // namespace gaudirt::generic
