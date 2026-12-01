// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../graph_builder.hpp"

namespace gaudirt::generic {
// BF16 [T,K] -> BF16 [T,N], K divisible by 256 and N by 128.
//
// One arithmetic at every token count: the exact-operand product.
//  - The weight is stored on the device as BF16, `code * block scale`, produced
//    once at load time by gaudirt_prep.dense.prepare_dense. It is a resident
//    weight (2 bytes per element, one byte more than the 8-bit codes).
//  - The activation is the reference's own quantised activation, produced as
//    BF16 by gk_act_qdq_fp8_g32_bf16_v1 (group of 128 columns, fold_linear.py
//    variant C semantics: remap to the card grid, then round again after the
//    group shift).
//  - The product is one BF16 gemm (activation first, weight second) with FP32
//    accumulation, rounded to BF16 by gk_cast_f32_to_bf16_v1. No group
//    partials, no per-group reduce, no decode kernel.
// Exactness: a quantised activation is an FP8 code (4 significant bits) times a
// per-token, per-group power of two, and a prepared weight is an FP8 code times
// a per-group power of two, so both are exactly representable in BF16 and the
// product computes the reference's linear with the reference's operands; only
// the FP32 accumulation order differs. Measured magnitude range of the
// scale-applied weights of a layer's four attention projections and the shared
// expert (layer 0 fixtures): 9.5e-7 .. 3.4e-1, i.e. 2^-20 .. 2^-1.5, inside
// BF16's normal range. prepare_dense refuses a weight whose values leave
// BF16's normal range (|v| >= 2^-126 and < 2^128) or that is not exactly
// representable, so a future checkpoint with a wider exponent range fails at
// load time instead of silently losing bits.
//
// The token-wide fold (DenseFold::kTokenWide, `emit_act_fold`'s second branch
// and gk_scale_rows_cols_bf16_v1) is unchanged: the routed experts fold their
// own activation to 8-bit codes and reduce with their own kernels.
//
// Measured on card 4 (`dense_form_probe`, medians of 100 runs, A/B/B/A, floor
// subtracted; receipts in the lane `receipts/dense-stored/`), one dense product
// (fold + product), us over floor, this form against the grouped 8-bit form it
// replaces:
//        wq_a      wq_b      wkv      wo_b     gate_up   down
//   T=1   11/8     39/23     7/7     41/25     27/18     15/11
//   T=8   13/13    40/33     8/10    43/38     29/26     15/14
//   T=32  22/32    46/89    13/22    50/109    34/63     17/31
//   T=64  28/56    54/161   18/39    59/200    40/118    21/61
//   T=256 63/187  107/589   51/132  131/715    82/403    44/207
//   T=1024 212/698 256/2289 184/501 480/3045  291/1594  136/779
//   T=2048 378/1490 519/4517 357/964 949/6414  558/3835  260/1570
// The sum over the six shapes is +49 us at one token (2.0 ms per token over 40
// layers) and already a win at 32 tokens; from 256 tokens on it is 4.7x, at
// 2048 6.2x. The price is device memory: one byte per dense weight element
// (128 MB per layer, about 5 GB per card for 40 layers).
// On assembled graphs the same cost is (verifier, card 6, floors 31-33 us,
// median of 100 launches): the attention half 223.6 us at one token, i.e. 191
// above the floor against 161 before; the whole block 0.361 ms against 0.299 ms
// including the floor; block feed-forward 0.143 ms against 0.129 ms; engram
// 0.179 ms against 0.112 ms. From eight tokens up every one of them is faster
// (attention half 254 vs 260 us, block 0.376 vs 0.374 ms, engram 0.183 vs
// 0.173 ms at eight; at 64 tokens attention query 134 vs 271 us, key 133 vs
// 268, output 246 vs 312, shared expert 87 vs 200, engram 0.213 vs 0.756 ms).
// Accuracy at 64 tokens, against the frozen reference and on the same capture,
// is better everywhere the operands changed (attention query row relative L2
// 2.46e-4 against 7.16e-4, key 0.0 against 1.54e-4, engram wkv 9.8e-5 against
// 1.4e-3) with one exception: the shared expert's final row relative L2 moves
// from 1.45e-4 to 2.85e-4 while its differing fraction falls 3.6x and its
// isolated down product improves from 1.45e-4 to 6.9e-5. The metric is the
// maximum over rows, and the few activation elements that differ between the
// two forms land in the worst row: one element a single BF16 step off at
// magnitude ~0.3 (2e-3 absolute) through a weight row of norm ~1 is 2.9e-4 of
// that row's 7.0 norm. It is one rounding step in an unforgiving place, not a
// systematic error, and the isolated product on the same data is twice as
// close to the reference as the old form was.
// Which activation representation a call wants. There is no numeric width and
// no default: a caller has to say which one it means, and a positional
// initialiser cannot silently land on the other one.
enum class DenseFold {
  kExactBf16,  // the dense mode: the reference's quantised activation, as BF16
  kTokenWide,  // the routed experts' fold: 8-bit codes and per-row scales
};
struct DenseLinearShape {
  uint64_t tokens, input_width, output_width;
  DenseFold fold = DenseFold::kExactBf16;
  // Optional persistent debug slots; -1 keeps the tensor internal.
  //   debug_activation_slot  the dense activation, BF16 [K,T]
  //   debug_codes/scales     the token-wide fold's outputs (routed experts)
  //   debug_partial_slot     the product before its BF16 rounding
  int debug_activation_slot = -1, debug_codes_slot = -1, debug_scales_slot = -1,
      debug_partial_slot = -1;
};
// Carries one quantised activation from emit_act_fold to any number of
// products, in the representation `fold` names.
struct FoldedActivation {
  DenseFold fold = DenseFold::kExactBf16;
  synTensor activation_bf16 = nullptr;   // kExactBf16: [K,T] BF16
  synTensor codes = nullptr;             // kTokenWide: {K,T} FP8 and {64,T} scales
  synTensor scales = nullptr;
  uint64_t input_width = 0, tokens = 0;
};
// The resident BF16 weight, `prepare_dense`'s output, bound as a Synapse tensor
// of shape {K,N}: element (k,n) sits at k + K*n, which is the [N,K] row-major
// order prepare_dense writes.
struct PreparedDenseWeight { synTensor weight=nullptr; };
void emit_act_fold(SynapseGraphBuilder&, const DenseLinearShape&, synTensor x, FoldedActivation& out);
void emit_dense_product(SynapseGraphBuilder&, const DenseLinearShape&, const FoldedActivation&,
                        const PreparedDenseWeight&, synTensor y);
void emit_dense_linear(SynapseGraphBuilder& builder, const DenseLinearShape& shape,
                       synTensor x, const PreparedDenseWeight&, synTensor y);
}
