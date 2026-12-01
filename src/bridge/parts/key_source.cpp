// SPDX-License-Identifier: Apache-2.0
#include "key_source.hpp"
#include <cmath>
#include <stdexcept>

namespace gaudirt::generic {
namespace {
void rms(SynapseGraphBuilder& b, synTensor x, synTensor w, synTensor y, float eps) {
  struct { float epsilon, weight_offset; } p{eps, 0.f};
  b.node({"gk_rms_norm_bf16_v1", {x, w}, {y}, pack_node_params(p)});
}
void reshape(SynapseGraphBuilder& b, synTensor x, synTensor y) { b.node({"reshape", {x}, {y}, {}}); }
synTensor report(SynapseGraphBuilder& b, synTensor src, synTensor rows, synTensor cache,
                 uint64_t width, uint64_t cache_rows, int cache_slot, int out_slot) {
  if (cache_slot < 0 || out_slot < 0 || cache_slot == out_slot)
    throw std::invalid_argument("key source: a cache write needs the cache slot and its own output slot");
  auto written = b.tensor(syn_type_bf16, {width, cache_rows}, out_slot, cache_slot);
  b.node({"gk_cache_write_rows_bf16_v1", {src, rows, cache}, {written}, {}});
  return written;
}
}  // namespace

synTensor emit_cache_prefix(SynapseGraphBuilder& b, const KeyCache& cache, uint64_t width,
                            uint64_t rows) {
  if (cache.view_slot < 0 || !width || !rows)
    throw std::invalid_argument("invalid cache prefix view");
  const bool shared = cache.tensor && cache.slot >= 0;
  return b.tensor(syn_type_bf16, {width, rows}, cache.view_slot, shared ? cache.slot : -1, 0);
}

void emit_key_source(SynapseGraphBuilder& b, const KeySourceShape& s, synTensor x_norm,
                     synTensor seq_slot, synTensor positions, synTensor first_pos,
                     KeySourceState& state, const KeySourceWeights& w, synTensor latent,
                     synTensor key, synTensor index_key, synTensor emitted) {
  const auto t = s.tokens;
  if (!t || s.compressor.tokens != t || !s.capacity || s.capacity > INT32_MAX ||
      !s.index_dim || (s.index_dim % 128) != 0 ||
      !s.compressor.key_width || (s.compressor.key_width % 128) != 0 ||
      !std::isfinite(s.rms_eps) || s.rms_eps <= 0.0f ||
      !state.compressed.tensor || (!state.index.tensor && !state.index_view) || !w.wk ||
      !w.k_norm || !w.rope_pairs)
    throw std::invalid_argument("invalid key-source shape, state or weights");
  if (s.compressor.ratio < 1 || (s.compressor.ratio > 1 && !s.compressor.sequences))
    throw std::invalid_argument("invalid compression ratio");
  const auto sequences = s.compressor.sequences ? s.compressor.sequences : 1;
  if (sequences > INT32_MAX || sequences > INT32_MAX / s.capacity)
    throw std::invalid_argument("key-source cache exceeds the addressable rows");
  if (s.compressor.slot_capacity && s.compressor.slot_capacity != s.capacity)
    throw std::invalid_argument("key source: the compressor's slot capacity must be the cache's");
  auto compressor = s.compressor;
  compressor.slot_capacity = s.capacity;
  const uint64_t cache_rows = sequences * s.capacity;
  auto rope_pos = b.tensor(syn_type_int32, {t}, -1);
  const bool pooled = s.compressor.ratio > 1;
  emit_compressor(b, compressor, x_norm, seq_slot, positions, first_pos, state.compressor,
                  w.compressor, latent, key, emitted, pooled ? rope_pos : nullptr);
  const synTensor key_positions = pooled ? rope_pos : positions;
  auto latent32 = b.tensor(syn_type_float, {s.index_dim, t}, -1);
  b.node({"gemm", {latent, w.wk}, {latent32}, synGEMMParams{false, true}});
  auto linear = b.tensor(syn_type_bf16, {s.index_dim, t}, -1);
  b.node({"gk_cast_f32_to_bf16_v1", {latent32}, {linear}, {}});
  auto normed = b.tensor(syn_type_bf16, {s.index_dim, t}, -1);
  rms(b, linear, w.k_norm, normed, s.rms_eps);
  auto x4 = b.tensor(syn_type_bf16, {s.index_dim, 1, 1, t}, -1);
  auto y4 = b.tensor(syn_type_bf16, {s.index_dim, 1, 1, t}, -1);
  auto rotated = b.tensor(syn_type_bf16, {s.index_dim, t}, -1);
  reshape(b, normed, x4);
  b.node({"gk_rope_last64_bf16_v1", {x4, key_positions, w.rope_pairs}, {y4}, {}});
  reshape(b, y4, rotated);
  b.node({"gk_act_qdq_fp4_g32_bf16_v1", {rotated}, {index_key}, {}});
  state.compressed.tensor = report(b, key, emitted, state.compressed.tensor, s.compressor.key_width,
                                   cache_rows, state.compressed.slot, state.compressed.out_slot);
  if (state.index.view_slot >= 0) {
    if (!state.index_view || !state.index_view_rows || state.index_view_rows > cache_rows)
      throw std::invalid_argument("key source: index cache view without its tensor or row count");
    state.index_view = report(b, index_key, emitted, state.index_view, s.index_dim,
                              state.index_view_rows, state.index.view_slot,
                              state.index.view_out_slot);
  } else {
    state.index.tensor = report(b, index_key, emitted, state.index.tensor, s.index_dim, cache_rows,
                                state.index.slot, state.index.out_slot);
    if (state.index_view) state.index_view = state.index.tensor;
  }
}
}  // namespace gaudirt::generic
