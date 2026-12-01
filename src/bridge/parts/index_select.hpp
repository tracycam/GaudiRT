// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <synapse_api.h>
#include <cstdint>

namespace gaudirt::generic {
class SynapseGraphBuilder;
// Compressed-row selection of every token of a step.
//
// Layout: the index-key cache is BF16 {128, sequences*slot_capacity}; sequence
// slot s owns rows [s*slot_capacity, (s+1)*slot_capacity). A row `t` of the step
// belongs to `seq_slot[t]`, scores its own slot's first `positions` rows (a
// per-slot bucket, a multiple of 128) and has its own reach
// (position+1)/ratio. The returned selection is int32 {k,T} holding absolute
// cache rows, ascending, -1 where unused. `sequences == 1` is the single-slot
// layout: slot 0's base is 0, so the selection equals the scored columns.
//
// Scoring gathers the row's own `positions` rows of the index cache into one
// batch_gemm over the tokens (keys {128, positions, T}), then masks the columns
// at or beyond the row's reach inside its bucket. Slot bases therefore add one
// gather of positions*T*128 BF16 values (2*positions KB per row) and never let
// another slot's keys reach a row's ranking.
struct IndexSelectShape {
  uint64_t tokens = 0;
  uint64_t positions = 0;
  int32_t k = 0, offset = 0;
  uint64_t index_heads = 0;
  uint64_t index_dim = 0;
  int debug_scores_slot = -1, debug_gt_slot = -1, debug_eq_slot = -1;
  int32_t ratio = 0; int limits_slot = -1;
  uint64_t required = 0;
  uint64_t sequences = 1, slot_capacity = 0;
};
// Rows of the index cache a selection reads: the last slot's base plus one
// bucket. This is the prefix view a caller binds to the cache's memory.
uint64_t index_select_rows(const IndexSelectShape&);

// scores {L,T} BF16, limits {T} I32, result {k,T} I32 (Synapse order).
void emit_topk_select(SynapseGraphBuilder& graph, const IndexSelectShape& shape,
                      synTensor scores, synTensor limits, synTensor result);
// q {128,32,T}, index keys {128,L}, weights {32,T}, limits {T}, result {k,T}
// I32. Single slot: the scored columns are the selection's own values.
void emit_index_score_select(SynapseGraphBuilder& graph, const IndexSelectShape& shape,
                             synTensor q, synTensor keys, synTensor weights, synTensor limits, synTensor result);

// Index source (model.py Indexer 488-581, 527-581): the quantised index query of
// every token and the per-head weights.
//   q       BF16 [T,32,128]  fp4-quantised wq_b(qr), last 64 rotated at the
//                            token's position, blocks of 32 with power-of-two
//                            scales (fp4_act_quant(q, 32, True))
//   weights BF16 [T,32]      weights_proj(x) * (index_head_dim^-0.5 * n_heads^-0.5),
//                            i.e. 1/64 folded into the prepared weight
struct IndexQueryShape {
  uint64_t tokens = 0;
  uint64_t q_lora_rank = 0;
  uint64_t index_heads = 0;
  uint64_t index_dim = 0;
  int q_slot = -1, weights_slot = -1;
};
struct IndexQueryWeights { synTensor wq, weights_proj, rope_pairs; };
void emit_index_query(SynapseGraphBuilder&, const IndexQueryShape&, synTensor x_norm,
                      synTensor qr, synTensor positions, const IndexQueryWeights&,
                      synTensor q, synTensor weights);

// Selection of compressed rows for every token of a multi-sequence step: scores
// the quantised query against the `shape.positions` rows of each row's own
// sequence slot in the index-key cache (a BF16 [positions,128] prefix view per
// slot, gathered out of the cache tensor), masks positions at or beyond the
// row's reach, and returns the best shape.k absolute cache rows in ascending
// order, -1 where unused; a padding row (seq_slot < 0) selects nothing.
// `shape.k` must be a multiple of 64.
//
// Growing context: the bucket is a build-time parameter, so a layer needs one
// graph per bucket it crosses (128, 256, 512, ... 16384: eight for the model's
// maximum context) and the caller re-uses the same graph for every step inside
// a bucket. Entering a larger bucket builds a new graph once; nothing is
// recompiled per token.
void emit_index_select(SynapseGraphBuilder&, const IndexSelectShape&, synTensor q,
                       synTensor index_keys, synTensor weights, synTensor positions,
                       synTensor seq_slot, synTensor selection);
}  // namespace gaudirt::generic
