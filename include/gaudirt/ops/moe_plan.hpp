// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

#include "gaudirt/types.hpp"

namespace gaudirt::ops {

enum class MoeQuantMode : uint8_t {
  BF16 = 0,          // Canonical {2*I, H, E_local} & {H, I, E_local} BF16 weights
  BlockFP8_128 = 1,  // Canonical FP8_143 weights + 128x128 FP32 block scales
  // Canonical OCP MXFP4 {N, K/2, E_local} u8 + {N, K/32, E_local} u8 E8M0 scales.
  // Batch-invariant Gaudi2 BF16-normal weight contract across VpuStreaming (T=1/2/4+) & HybridMme:
  //   - E8M0 u in [2..252]: ALL 16 E2M1 codes produce normal finite BF16 weights.
  //   - Extreme scales u in {0, 1, 253, 254}: exact on BF16-materialized paths (VPU cnt>=4 &
  //     HybridMme) whenever |E2M1| * 2^(u-127) stays in normal finite BF16 [2^-126, 1.9921875*2^127];
  //     subnormal weights (0 < |w| < 2^-126) flush to 0 under Gaudi2 BF16 FTZ/DAZ and >=2^128
  //     overflow to +/-Inf (whereas VPU cnt<=2 accumulates unscaled in FP32 before scaling).
  //   - u == 255: OCP NaN scale (propagates NaN).
  MXFP4 = 2,
};

enum class MoeScoringMode : uint8_t {
  Softmax = 0,
  Sigmoid = 1,
  SqrtSoftplus = 2,
};

enum class MoeActMode : uint8_t {
  SiLU = 0,       // silu(gate) * up (Qwen / DeepSeek / Mixtral)
  SiLU_OAI = 1,   // (gate * sigmoid(1.702 * gate)) * (up + 1.0) with optional clamp_limit
  GeLU_Tanh = 2,  // gelu_tanh(gate) * up
};

enum class MoeExecMode : uint8_t {
  Auto = 0,          // VpuStreaming for decode/small batch, HybridMme for medium/large batch
  VpuStreaming = 1,  // 24xTPC VPU streaming (reads ONLY active experts; optimal for decode)
  HybridMme = 2,     // 2xMME grouped GEMM (+ 2-slot SRAM FP8 dequant ping-pong) + zero-drop VPU overflow
};

struct MoeConfig {
  uint32_t num_tokens = 0;
  uint32_t hidden_dim = 0;
  uint32_t inter_dim = 0;
  uint32_t num_experts = 0;
  uint32_t top_k = 0;

  // Expert Parallelism (EP) shard [local_begin, local_begin + local_experts).
  // local_experts == 0 defaults to num_experts (full single-card MoE).
  uint32_t local_begin = 0;
  uint32_t local_experts = 0;

  MoeQuantMode quant_mode = MoeQuantMode::BF16;
  MoeScoringMode scoring_mode = MoeScoringMode::Softmax;
  MoeActMode act_mode = MoeActMode::SiLU;
  MoeExecMode exec_mode = MoeExecMode::Auto;
  uint32_t mme_capacity = 0;      // 0 = auto-choose per-expert MME slot capacity (HybridMme only)
  bool renormalize = true;
  float routed_scale = 1.0f;
  float clamp_limit = 0.0f;       // > 0 clamps gate <= limit, up in [-limit, limit]
  DType out_dtype = DType::BF16;  // DType::BF16 or DType::FP32
};

// Single source of truth for MoE intermediate workspace byte offsets (256B aligned).
// Reuses non-overlapping phase lifetimes so both VpuStreaming and HybridMme fit up to
// T=512 (Qwen3-30B-A3B) 100% inside 48 MiB on-chip SRAM with zero HBM scratch.
struct MoeWorkspaceLayout {
  // Region A: persistent routing & grouping metadata
  size_t group_meta_off = 0;
  size_t pair_map_off = 0;
  size_t topk_weights_off = 0;
  size_t topk_ids_off = 0;
  size_t mme_tok_off = 0;
  size_t mme_pair_slot_off = 0;

  // Shared-phase buffers (VPU streaming & HybridMme Phase 0/1/3)
  size_t inter_act_off = 0;  // FP32 for BF16/BlockFP8, BF16 for MXFP4
  size_t x_buf_off = 0;      // x_f32 for BF16/BlockFP8, SRAM-staged x_bf16 for MXFP4
  size_t logits_off = 0;
  size_t group_scratch_off = 0;
  size_t pair_out_off = 0;

  // HybridMme Phase 2 buffers (lifetime-disjoint from Phase 0/1 & Phase 3 overflow)
  size_t mme_out_acc_off = 0;
  size_t mme_w_slot0_off = 0;
  size_t mme_w_slot1_off = 0;
  size_t mme_chunk_act_off = 0;
  size_t mme_chunk_x_off = 0;
  size_t mme_chunk_gu_off = 0;
  size_t mme_chunk_dn_off = 0;

  size_t total_bytes = 0;
};

// Pure-host MoE execution plan (zero Device / SCAL dependencies).
struct MoePlan {
  MoeConfig cfg{};
  MoeExecMode resolved_mode = MoeExecMode::VpuStreaming;
  uint32_t local_experts = 0;
  uint32_t max_pairs = 0;
  uint32_t max_groups = 0;
  uint32_t i_pad = 0;         // inter_dim rounded up to multiple of 64
  uint32_t h_pad = 0;         // hidden_dim rounded up to multiple of 64
  uint32_t scratch_elems = 0; // INT32 elements for grouping/routing scratch
  bool uses_slm_grouping = false;

  // HybridMme schedule parameters (0 in VpuStreaming mode)
  uint32_t mme_cap = 0;           // Per-expert fixed MME capacity (overflow runs on 24xTPC VPU)
  uint32_t mme_tok_stride = 0;    // align_up(mme_cap + 1, 64) for 256B cache-line disjointness
  uint32_t mme_pair_stride = 0;   // align_up(top_k, 64) = 64 for 256B cache-line disjointness
  uint32_t mme_chunk_experts = 0; // Experts processed per chunk (amortizes TPC gather/act/scatter)
  uint32_t mme_deq_w13_grp = 0;   // Experts per SRAM dequant ping-pong slot for w13 (BlockFP8/MXFP4)
  uint32_t mme_deq_w2_grp = 0;    // Experts per SRAM dequant ping-pong slot for w2  (BlockFP8/MXFP4)

  MoeWorkspaceLayout layout{};
  size_t workspace_bytes = 0;
  bool fits_in_sram = false;

  static MoePlan plan(const MoeConfig& cfg,
                      size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);
};

}  // namespace gaudirt::ops
