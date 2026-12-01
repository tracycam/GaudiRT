// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <synapse_api.h>

#include <cstdint>

namespace gaudirt::generic {

class SynapseGraphBuilder;

// Internal gather: table [E,R] bytes (or [E,R/4] FP32), indices [e],
// output [e,R] bytes (or [e,R/4] FP32). Initialize the output to zero before
// first use; -1 leaves that slot untouched, including any previous contents.
struct GatherRowsShape { uint64_t experts, row_bytes, slots; bool fp32; };
void emit_gather_rows(SynapseGraphBuilder&, const GatherRowsShape&, synTensor table,
                      synTensor indices, synTensor output);

// FP32 [groups,tokens,columns] (or legacy [tokens,columns]) to BF16;
// row scales are padded [tokens,64] or [groups,tokens,64], and column scales
// are [groups,columns] (legacy [columns]).
struct ExpertScaleShape { uint64_t tokens, columns, groups; bool grouped, per_pair_rows; };
void emit_expert_scale(SynapseGraphBuilder&, const ExpertScaleShape&, synTensor input,
                       synTensor row_scales, synTensor column_scales, synTensor output);

// Model-agnostic routed MoE expert emitter over canonical packed MXFP4 weights
// ({2*inter, hidden/2, local_count} + {2*inter, hidden/32, local_count} and
//  {hidden, inter/2, local_count} + {hidden, inter/32, local_count}, all u8)
// plus the shared 512-element BF16 E2M1 LUT_256 table.
//
// Two unified paths sharing the exact same canonical packed MXFP4 weights:
//   * !use_mme_3d (low tokens-per-expert, (G*K)/E_total < 1.5):
//       gk_moe_group_pairs_i32_v1 (max_cnt=4) ->
//       gk_moe_stream_up_act_mxfp4_lut_v1 ->
//       gk_moe_stream_down_acc_mxfp4_lut_v1 ->
//       gk_moe_group_acc_{f32,bf16}_v1
//   * use_mme_3d (high tokens-per-expert, (G*K)/E_total >= 1.5):
//       bit-exact lossless MXFP4 -> 1-byte Gaudi2 IEEE-FP8 3D SRAM-MME:
//       gk_mxfp4_col_exp_u8_v1 + gk_fp8_row_quant_bf16_v1 ->
//       gk_moe_stripe_prepare/tile_plan/build_tables -> gather_fwd_hf8 ->
//       gk_mxfp4_dequant_3d_lut_fp8_v1 -> batch_gemm (FP8->BF16) ->
//       gk_moe_scale_act_quant_fp8_v1 ->
//       gk_mxfp4_dequant_3d_lut_fp8_v1 -> batch_gemm (FP8->BF16) ->
//       gk_moe_final_acc_scaled_{f32,bf16}_v1
//
// Input `x_bf16` is BF16 {hidden, tokens}; `topk_ids` is INT32 {top_k, tokens};
// `topk_weights` is FP32 {top_k, tokens}; `y_out` is FP32 (when out_f32=true) or
// BF16 (when out_f32=false) {hidden, tokens} containing this rank's local expert
// sum in deterministic ascending expert order.
struct RoutedExpertsShape {
  uint64_t tokens = 0;
  uint64_t hidden = 0;
  uint64_t inter = 0;
  uint64_t top_k = 0;
  uint64_t local_begin = 0;
  uint64_t local_count = 0;
  int32_t act_mode = 3;         // 0=SiLU, 1=QuickGELU, 2=GELU-tanh, 3=clamped SwiGLU, 4=SwiGLU-OAI
  float clamp_limit = 10.0f;
  bool pre_weight = true;       // true: weight before down (TPC); post-weight on 3D MME
  bool out_f32 = true;          // true: FP32 output (Step); false: BF16 output (FX fused_moe)
  bool use_mme_3d = false;      // false: LUT_256 TPC stream (max_cnt=4); true: FP8 3D SRAM-MME
  uint64_t p_cap = 64;          // tile row capacity when use_mme_3d == true (power-of-2 >= 64)
};

// Universal Gaudi2 crossover between LUT_256 TPC streaming (max_cnt=4) and
// lossless MXFP4->FP8 3D SRAM-MME batch_gemm: on multi-rank EP, TPC suffers
// max-of-ranks routing tail above 1.0 expected token/expert, whereas FP8 3D
// SRAM-MME has fixed E_local latency with zero cross-rank straggler tail.
inline bool select_mxfp4_mme_3d(uint64_t tokens, uint64_t top_k, uint64_t total_experts,
                                uint64_t hidden, uint64_t inter) {
  if (hidden < 128 || (hidden % 128) != 0 || inter < 64 || (inter % 64) != 0) return false;
  if (!total_experts) return false;
  return tokens * top_k >= total_experts;
}

inline uint64_t select_mxfp4_p_cap(uint64_t tokens) {
  if (tokens >= 1024ULL) return 256ULL;
  if (tokens >= 512ULL) return 128ULL;
  return 64ULL;
}

struct RoutedExpertTables {
  synTensor up_weight = nullptr;      // u8   {2*inter, hidden/2, local_count}
  synTensor up_scale = nullptr;       // u8   {2*inter, hidden/32, local_count}
  synTensor down_weight = nullptr;    // u8   {hidden, inter/2, local_count}
  synTensor down_scale = nullptr;     // u8   {hidden, inter/32, local_count}
  synTensor lut = nullptr;            // bf16 {512}
  // Optional precomputed static column exponents (bit-identical to gk_mxfp4_col_exp_u8_v1):
  // when non-null, eliminates 2x/layer scale scans on the 3D SRAM-MME path.
  synTensor up_col_exp = nullptr;     // u8   {2*inter, local_count}
  synTensor down_col_exp = nullptr;   // u8   {hidden, local_count}
};

void emit_routed_experts(SynapseGraphBuilder&, const RoutedExpertsShape&,
                         synTensor x_bf16, synTensor topk_ids, synTensor topk_weights,
                         const RoutedExpertTables&, synTensor y_out);

}  // namespace gaudirt::generic
