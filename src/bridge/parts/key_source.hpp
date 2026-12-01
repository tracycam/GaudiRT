// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "compressor.hpp"

namespace gaudirt::generic {
// A caller-owned persistent cache of compressed positions: `tensor` is the whole
// thing, BF16 [capacity*sequences,W], in persistent slot `slot`. Sequence slot s
// owns rows [s*capacity, (s+1)*capacity); group g of slot s is row
// s*capacity+g. `sequences == 1` is the single-slot layout: slot 0's base is 0
// and the cache is [capacity,W].
//
// `view_slot` is a second persistent slot the caller binds to the same address;
// the index scoring then reads a {W,rows} view covering every slot's bucket
// (rows = (sequences-1)*capacity + bucket, index_select_rows) instead of the
// whole cache (window_keys aliases its pool the same way). The view is a shape
// parameter of the step graph, so a growing context crosses one graph per
// bucket: 128, 256, 512, ... 16384 rows.
//
// A part that writes rows into the cache needs one more slot per tensor it
// writes, bound to the same address: `out_slot` for `tensor`, `view_out_slot`
// for the view. The write takes the cache as its input and produces the written
// cache in that slot, sharing the input's memory, so every row it does not
// write keeps its value (P-RT-67: an output-only sparse write is not preserved
// and loses the rows of earlier steps). Later readers in the graph use the
// written tensor.
struct KeyCache {
  synTensor tensor = nullptr;
  int slot = -1, view_slot = -1, out_slot = -1, view_out_slot = -1;
};
// {W,rows} view of the cache's first `rows` rows, in `view_slot`, sharing the
// cache's storage when the whole cache is also a tensor of the graph. A part
// that only ever touches the first `rows` rows can leave `tensor`/`slot` unset
// and give the view its own slot: the caller binds that slot to the cache's
// address, and the graph then holds exactly one tensor for that memory.
synTensor emit_cache_prefix(SynapseGraphBuilder&, const KeyCache&, uint64_t width, uint64_t rows);

// A key-source layer (2, 8, 14, 20): the compressor's compressed key and the
// index key of the same group, both written into the layer's caches.
//
// Reference: Attention._compress_kv (model.py:740-764) and Indexer.forward
// (527-553) up to the cache writes. Frozen edges:
//   input     = <stage>.layer_<L>.compressor.input           BF16 [T,5120]
//   latent    = <stage>.layer_<L>.compressor.latent          BF16 [T,512]
//   key       = <stage>.layer_<L>.compressor.latent_quantized BF16 [T,512]
//   index key = <stage>.layer_<L>.indexer.index_k            BF16 [T/ratio,128]
//   state     = .compressor.kv_state / .score_state          FP32 [1,ratio,512]
// Rows are the tokens that close a group, indexed by `emitted`, as in the
// compressor; the reference compacts them to T/ratio rows. `emitted` holds
// absolute cache rows: sequence slot s emits into [s*capacity,(s+1)*capacity).
//
// The index key is k_norm(wk(latent)) of the unrotated latent, its last 64
// values rotated at the group position, then quantise-dequantised with 4-bit
// blocks of 32 and power-of-two scales (fp4_act_quant(k, 32, True)). The caches
// are written before the selection runs, so a token can select the group it
// completes, as in the reference.
struct KeySourceShape {
  uint64_t tokens = 0;
  uint64_t capacity = 0;
  CompressorShape compressor{};   // sequences = slots of this step, key_width, rms_eps
  uint64_t index_dim = 0;
  float rms_eps = 0.0f;
  int index_key_slot = -1;
};
struct KeySourceWeights {
  CompressorWeights compressor;
  synTensor wk, k_norm, rope_pairs;
};
struct KeySourceState {
  KeyCache compressed, index;
  CompressorState compressor;   // pending group of each sequence slot
  // Optional {128,rows} view of the index cache (emit_cache_prefix). When set,
  // the index keys are written through it and must be read through it too, so
  // the graph has one tensor for that memory: the compiler refuses a write and
  // a read of the same section through two tensors that have no ordering edge
  // ("share memory but no explicit order between nodes"). Every emitted row is
  // below `rows`, because the cache never holds more positions than the step's
  // reach.
  synTensor index_view = nullptr;
  // Rows of the view: index_select_rows of the step's selection, i.e.
  // (sequences-1)*capacity + bucket.
  uint64_t index_view_rows = 0;
};
// Writes the step's key and index key into the two caches. On return
// `state.compressed.tensor` and `state.index_view` (or `state.index.tensor`) are
// the written caches, which every later reader in the graph must use.
void emit_key_source(SynapseGraphBuilder&, const KeySourceShape&, synTensor x_norm,
                     synTensor seq_slot, synTensor positions, synTensor first_pos,
                     KeySourceState&, const KeySourceWeights&, synTensor latent,
                     synTensor key, synTensor index_key, synTensor emitted);
}  // namespace gaudirt::generic
