// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../graph_builder.hpp"

namespace gaudirt::generic {
struct SparseAttentionShape {
  uint64_t tokens = 0, pool_rows = 0, keys = 0;
  uint64_t num_heads = 0;
  uint64_t head_dim = 0;
  float softmax_scale = 0.0f;  // if 0, defaults to 1 / sqrt(head_dim)
  int debug_scores_slot = -1, debug_probabilities_slot = -1, debug_gathered_slot = -1;
};
// q/out BF16 [T,64,512], caller-owned pool BF16 [P,512], gather and mask
// indices I32 [T,W], sink F32 [64]. Tensor sizes below use PyTorch order.
void emit_sparse_attention(SynapseGraphBuilder&, const SparseAttentionShape&,
                           synTensor q, synTensor key_pool, synTensor gather_idx,
                           synTensor mask_idx, synTensor sink, synTensor out);
// The same attention over an already assembled key tile BF16 [T,W,512]: the
// scores, the sink-softmax and the output product. Use this when the W key slots
// come from more than one pool (the window ring plus a compressed-key cache).
void emit_sparse_attention_tile(SynapseGraphBuilder&, const SparseAttentionShape&,
                                synTensor q, synTensor key_tile, synTensor mask_idx,
                                synTensor sink, synTensor out);
}
