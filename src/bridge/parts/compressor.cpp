// SPDX-License-Identifier: Apache-2.0
#include "compressor.hpp"
#include "../part_ops.hpp"
#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gaudirt::generic {
namespace {
void validate(const CompressorShape& s) {
  if (!s.tokens || s.tokens > UINT64_C(1) << 31 || !s.ratio || s.ratio > 64 ||
      !s.key_width || (s.key_width % 128) != 0 ||
      !std::isfinite(s.rms_eps) || s.rms_eps <= 0.0f)
    throw std::invalid_argument("invalid compressor shape");
  if (s.ratio > 1 && (!s.sequences || s.tokens > INT_MAX - 128 || s.sequences > INT_MAX))
    throw std::invalid_argument("invalid compressor state shape");
  if (s.slot_capacity > INT32_MAX ||
      (s.slot_capacity && (s.sequences - 1) * s.slot_capacity > INT32_MAX))
    throw std::invalid_argument("invalid compressor slot capacity");
}
void reshape(SynapseGraphBuilder& b, synTensor x, synTensor y) { b.node({"reshape", {x}, {y}, {}}); }
void rms(SynapseGraphBuilder& b, synTensor x, synTensor w, synTensor y, uint64_t width, uint64_t t,
         float eps) {
  emit_rms_norm(b, x, nullptr, w, y, nullptr, {width, t}, eps, 0.f);
}
void rope(SynapseGraphBuilder& b, synTensor x, synTensor positions, synTensor table, synTensor y) {
  struct { int inverse, grouped; } p{0, 0};
  b.node({"gk_rope_tail_bf16_v1", {x, positions, table}, {y}, pack_node_params(p)});
}
synTensor internal(SynapseGraphBuilder& b, synDataType type, const std::vector<uint64_t>& dims,
                   int slot) {
  return b.tensor(type, dims, slot);
}
void linear_product(SynapseGraphBuilder& b, synTensor x, synTensor weight, synTensor y) {
  b.node({"gemm", {x, weight}, {y}, synGEMMParams{false, true}});
}
}  // namespace

void emit_compressor_tail(SynapseGraphBuilder& b, const CompressorShape& s, synTensor pre_norm,
                          synTensor rope_pos, const CompressorWeights& w, synTensor latent,
                          synTensor key) {
  validate(s);
  if (!w.norm || !w.rope_table) throw std::invalid_argument("missing compressor tail weights");
  rms(b, pre_norm, w.norm, latent, s.key_width, s.tokens, s.rms_eps);
  auto x4 = internal(b, syn_type_bf16, {s.key_width, 1, 1, s.tokens}, -1);
  auto y4 = internal(b, syn_type_bf16, {s.key_width, 1, 1, s.tokens}, -1);
  auto rotated = internal(b, syn_type_bf16, {s.key_width, s.tokens}, -1);
  reshape(b, latent, x4);
  rope(b, x4, rope_pos, w.rope_table, y4);
  reshape(b, y4, rotated);
  b.node({"gk_act_qdq_fp4_g16_e4m3_bf16_v1", {rotated}, {key}, {}});
}

void emit_compressor_pool(SynapseGraphBuilder& b, const CompressorShape& s, synTensor kv,
                          synTensor score, synTensor seq_slot, synTensor positions,
                          synTensor first_pos, const CompressorState& state, synTensor pooled,
                          synTensor emitted, synTensor rope_pos) {
  validate(s);
  if (s.ratio < 2) throw std::invalid_argument("compressor pooling needs ratio > 1");
  if (!state.kv || !state.score || state.kv_slot < 0 || state.score_slot < 0 ||
      state.kv_out_slot < 0 || state.score_out_slot < 0)
    throw std::invalid_argument("missing compressor state tensors or slots");
  if (!seq_slot) throw std::invalid_argument("compressor pool: missing sequence slots");
  const std::vector<uint64_t> dims{s.key_width, s.ratio, s.sequences};
  const auto kv_out = b.tensor(syn_type_float, dims, state.kv_out_slot, state.kv_slot);
  const auto score_out = b.tensor(syn_type_float, dims, state.score_out_slot, state.score_slot);
  struct { int32_t ratio, capacity; } params{int32_t(s.ratio), int32_t(s.slot_capacity)};
  b.node({"gk_compressor_pool_f32_v1", {kv, score, seq_slot, positions, first_pos, state.kv, state.score},
          {kv_out, score_out, pooled, emitted, rope_pos}, pack_node_params(params)});
}

void emit_compressor(SynapseGraphBuilder& b, const CompressorShape& s, synTensor x,
                     synTensor seq_slot, synTensor positions, synTensor first_pos,
                     const CompressorState& state, const CompressorWeights& w, synTensor latent,
                     synTensor key, synTensor emitted, synTensor rope_pos) {
  validate(s);
  if (!w.wkv) throw std::invalid_argument("missing compressor wkv");
  if (!seq_slot) throw std::invalid_argument("compressor: missing sequence slots");
  auto kv = internal(b, syn_type_float, {s.key_width, s.tokens}, s.kv_slot);
  linear_product(b, x, w.wkv, kv);
  if (s.ratio == 1) {
    auto linear = internal(b, syn_type_bf16, {s.key_width, s.tokens}, -1);
    b.node({"gk_cast_f32_to_bf16_v1", {kv}, {linear}, {}});
    struct { int32_t capacity; } params{int32_t(s.slot_capacity)};
    b.node({"gk_compressor_index_i32_v1", {positions, seq_slot}, {emitted},
            pack_node_params(params)});
    emit_compressor_tail(b, s, linear, positions, w, latent, key);
    return;
  }
  if (!w.wgate) throw std::invalid_argument("missing compressor wgate");
  auto score = internal(b, syn_type_float, {s.key_width, s.tokens}, s.score_slot);
  linear_product(b, x, w.wgate, score);
  auto pooled = internal(b, syn_type_bf16, {s.key_width, s.tokens}, -1);
  if (!rope_pos) rope_pos = internal(b, syn_type_int32, {s.tokens}, -1);
  emit_compressor_pool(b, s, kv, score, seq_slot, positions, first_pos, state, pooled, emitted,
                       rope_pos);
  emit_compressor_tail(b, s, pooled, rope_pos, w, latent, key);
}
}  // namespace gaudirt::generic
