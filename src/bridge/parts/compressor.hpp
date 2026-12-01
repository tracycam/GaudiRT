// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../graph_builder.hpp"

namespace gaudirt::generic {
// Compressed-key compressor of one attention layer.
// Reference: inference/model.py Compressor.forward (429-485) and its caller
// Attention._compress_kv (740-764). Frozen edges in prims-A/prims-B:
//   input            = <stage>.layer_<L>.compressor.input            BF16 [T,5120]
//   latent           = <stage>.layer_<L>.compressor.latent           BF16 [T/ratio,512]
//   key              = <stage>.layer_<L>.compressor.latent_quantized BF16 [T/ratio,512]
//   emitted          = <stage>.layer_<L>.compressor.latent_is_none   (no emission)
//   hidden           = .kv_before_pool / .score_before_pool FP32 [T,512]
//   state            = .kv_state / .score_state FP32 [1,ratio,512]
// The reference publishes the emitted keys compacted to T/ratio rows; this part
// keeps them in the row of the token that closes each group, indexed by
// `emitted` (see below).
//
// ratio == 1 (layers 20-39): latent = RMSNorm(wkv(x)) in BF16, every token is a
// key, no state; emitted[t] = positions[t].
// ratio > 1 (layers 2-19): in FP32, kv = wkv(x) and score = wgate(x); every
// `ratio` consecutive tokens are pooled per channel as
// sum_i softmax_i(score) * kv_i, then rounded to BF16, RMSNorm'd (eps 1e-20),
// rotated on the last 64 values at position j*ratio for key j (caller-provided
// table), and quantise-dequantised in place with 4-bit blocks of 16 and E4M3
// scales (fp4_act_quant(latent, 16, True, e4m3)).
//
// Step contract, identical to emit_window_keys: per sequence a step is either a
// prefill starting at position 0 or exactly one token; chunked prefill is not
// supported. The caller guarantees it and this part does not check it.
//
// Boundaries: x/latent/key are BF16 [T,512] (x [T,5120]), emitted is int32 [T]
// holding the absolute cache row of the group a row closes (slot_capacity *
// seq_slot + position/ratio, the token position for ratio == 1) and -1 for a row
// that closes no group and for a padding row (seq_slot < 0, which writes no
// state either); positions/seq_slot/first_pos are int32 [T]. Rows without a key
// hold zero in latent and key; they are never consumed.
//
// Numerics: the gate is sum_i kv_i * exp(score_i - max) / sum_i exp(score_i - max)
// with the max subtraction and the slot order of the reference; only the final
// division is shared by all weights (the reference divides each weight first),
// which perturbs the pooled row by ~1e-7 relative before the BF16 rounding.
//
// Placement (rule 8): the two FP32 pre-pool products, the pooled rows, the
// per-row rotary position and the rotated rows are single-consumer internal
// tensors, but the Gaudi2 compiler leaves them in DRAM (verified in the
// post-graph dump of the device test, not assumed). Round-tripping them through
// HBM therefore costs 2*2 KB per token for the products (write and read each),
// 1 KB per token for the pooled rows and 1 KB per token for the rotated rows,
// 6 KB per token in total, ~0.4 us at 64 tokens [inferred from HBM bandwidth];
// the measured part latency at 64 tokens is 28 us net of the 30 us floor. The
// alternative, an RMW section, was rejected: P-RT-03 records it as a reverted
// pessimisation and it would serialise the two gemms with the pool kernel.
//
// seq_slot is required for both ratios: it names the sequence slot whose cache
// rows and compressor state a row belongs to. first_pos carries the step
// contract for ratio > 1 and is unused (pass nullptr) for ratio == 1, which has
// no groups and no state.
//
// State (ratio > 1 only, absent for ratio == 1): caller-owned persistent FP32
// pairs of shape [sequences, ratio, 512] holding the pending kv and score of
// each sequence slot. kv must start at zero and score at -inf, exactly like the
// reference buffers; the reference writes only the slots of a group tail, so
// slots beyond a prefill remainder keep their previous contents, and those slots
// are only ever read by a later decode of the same group. A slot that still
// holds -inf contributes weight exp(-inf - max) = 0, so it cannot change an
// emitted key. Frozen evidence for the prefill in prims-A (64 tokens, ratio 2,
// no remainder): both slots are still (0, -inf) after it, and this part leaves
// them there; slots written by a group tail are copied bit-exactly.
struct CompressorShape {
  uint64_t tokens = 0, sequences = 0, ratio = 0;
  uint64_t key_width = 0;
  uint64_t slot_capacity = 0;
  float rms_eps = 0.0f;
  int kv_slot = -1, score_slot = -1;
};
struct CompressorWeights {
  synTensor wkv, wgate, norm, rope_table;
};
struct CompressorState {
  // FP32 [sequences, ratio, 512] input tensors, created by the caller.
  synTensor kv = nullptr, score = nullptr;
  // Persistent slots of the two inputs and of their updated aliases, which the
  // caller binds to the same device addresses.
  int kv_slot = -1, score_slot = -1, kv_out_slot = -1, score_out_slot = -1;
};
// rope_pos, when given, receives the rotary position of every row for ratio > 1:
// the group position position-(ratio-1), which the index key of a source layer
// is rotated at too. ratio 1 has no groups and uses the token positions, so a
// given rope_pos is not written there.
void emit_compressor(SynapseGraphBuilder&, const CompressorShape&, synTensor x,
                     synTensor seq_slot, synTensor positions, synTensor first_pos,
                     const CompressorState&, const CompressorWeights&,
                     synTensor latent, synTensor key, synTensor emitted,
                     synTensor rope_pos = nullptr);

// Family-private measurement stages of the same part.
// Pooling only: FP32 pre-pool products and the step scalars in, BF16 pooled
// rows, `emitted` and the rotary position of every row out. rope_pos is
// position - (ratio - 1), the reference's own group position.
void emit_compressor_pool(SynapseGraphBuilder&, const CompressorShape&, synTensor kv,
                          synTensor score, synTensor seq_slot, synTensor positions,
                          synTensor first_pos, const CompressorState&, synTensor pooled,
                          synTensor emitted, synTensor rope_pos);
// RMSNorm, tail rotation and 4-bit quantise-dequantise of one row set.
void emit_compressor_tail(SynapseGraphBuilder&, const CompressorShape&, synTensor pre_norm,
                          synTensor rope_pos, const CompressorWeights&, synTensor latent,
                          synTensor key);
}  // namespace gaudirt::generic
