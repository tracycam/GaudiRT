// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

#include "gaudirt/types.hpp"

namespace gaudirt::ops {

enum class MoeQuantMode : uint8_t {
  BF16 = 0,          // Canonical {2*I, H, E_local} & {H, I, E_local} BF16 weights
  // Canonical FP8_143 weights + 128x128 FP32 block scales:
  //   - VpuStreaming (decode): W8A32 FP32 accumulation on 24xTPC (independent per-128x128 scales)
  //   - HybridMme (prefill)  : Zero-BF16 W8A8_E4M3 on native FP8_143 2xMME + 24-core Virtual-Tile
  //                            with single-column FP32 col_scale = max_kb |w_scale| (overflow/DAZ-
  //                            immune split-exponent rescaling across full normal FP32 scales,
  //                            single-rounding E4M3 activation quantization; K-blocks with
  //                            |s| / col_scale below IEEE-143 subnormal 2^-9 quantize to 0).
  BlockFP8_128 = 1,
  // Canonical OCP MXFP4 {N/2, K, E_local} u8 + {N, K/32, E_local} u8 E8M0 scales.
  // Zero-BF16 W4A8_E4M3 execution (FP8_143 MME + 256-lane FP8 VPU + FP32 accumulation) with
  // single-rounding IEEE-143 activation quantization and overflow/DAZ-immune split scaling:
  //   - VpuStreaming (decode / overflow): full 254-octave per-32-K group E8M0 dynamic range
  //     (u in [0..254] + u==255 NaN) accumulated independently per K-group in FP32.
  //   - HybridMme (prefill): per-column FP32 col_scale = 2^(max(smax-5, 1) - 127) with exact
  //     IEEE-143 normal + RHNE subnormal weights across all u in [0..254] (+ u==255 NaN); within
  //     a column, groups with s >= smax - 17 are preserved (exact normal for s >= smax - 10,
  //     exact RHNE subnormal for smax - 17 <= s <= smax - 11), while groups with s < smax - 17
  //     underflow below IEEE-143 subnormal 2^-9 and flush to 0 relative to col_scale.
  MXFP4 = 2,
};

enum class MoeScoringMode : uint8_t {
  Softmax = 0,
  Sigmoid = 1,
  SqrtSoftplus = 2,
};

enum class MoeActMode : uint8_t {
  SiLU = 0,       // silu(gate) * up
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
  uint32_t mme_capacity = 0;      // 0 = auto-choose per-tile MME row height (HybridMme only); >0 sets tile_m directly
  // Optional exact upper bound on valid local (token, expert) pairs belonging to
  // [local_begin, local_begin + local_experts). 0 defaults to num_tokens * top_k.
  // Deterministic mathematical bound (e.g., exact recv_pair_count after EP AllToAllV
  // token dispatch where foreign slots are -1), enabling exact zero-overflow V_worst
  // sizing without any statistical guesswork.
  uint32_t max_local_pairs = 0;
  bool renormalize = true;
  float routed_scale = 1.0f;
  float clamp_limit = 0.0f;       // > 0 clamps gate <= limit, up in [-limit, limit]
  DType out_dtype = DType::BF16;  // DType::BF16 or DType::FP32
};

// Single source of truth for MoE intermediate workspace byte offsets (256B aligned).
// Reuses non-overlapping phase lifetimes so both VpuStreaming and HybridMme fit
// large active token batches 100% inside 48 MiB on-chip SRAM with zero HBM scratch.
struct MoeWorkspaceLayout {
  // Region A: persistent routing & grouping metadata
  // (group_meta_off & pair_map_off are 0 / unallocated when HybridMme proves mme_zero_overflow;
  //  in split-SRAM mode all Region A metadata & scales live in hot_base, while mme_x_fp8 lives in cold_base)
  size_t group_meta_off = 0;
  size_t pair_map_off = 0;
  size_t topk_weights_off = 0;
  size_t topk_ids_off = 0;
  size_t mme_tok_off = 0;
  size_t mme_pair_slot_off = 0;
  size_t mme_tile_exp_off = 0;
  size_t mme_mx4_flags13_off = 0;  // {align_up(ceil(2*I/256),64), E_local} INT32 (MXFP4 fast/exact tile flags)
  size_t mme_mx4_flags2_off = 0;   // {align_up(ceil(H/256),64),   E_local} INT32 (MXFP4 fast/exact tile flags)
  size_t mme_mx4_ce13_off = 0;     // {align_up(2*I,256), E_local} UINT8 (pre-scanned col_exp = max(smax-5,1))
  size_t mme_mx4_ce2_off = 0;      // {align_up(H,256),   E_local} UINT8 (pre-scanned col_exp = max(smax-5,1))
  size_t mme_pred_lines_off = 0;   // 256B-aligned QMAN hardware predicate lines (hot_base SRAM)
  size_t mme_x_fp8_off = 0;    // Pre-quantized FP8_143 x (cold_base in split-SRAM mode; shared with x_buf_off on MXFP4)

  // Shared-phase buffers (VPU streaming & HybridMme Phase 0/1/3;
  // inter_act/inter_scale/pair_out and BlockFP8 x_buf are 0 / unallocated when mme_zero_overflow;
  // in split-SRAM mode logits & group_scratch live in hot_base, while Phase 3 streaming buffers live in cold_base)
  size_t inter_act_off = 0;    // FP32 for BF16/BlockFP8, FP8_143 for MXFP4
  size_t inter_scale_off = 0;  // {1, ceil(I/256), max_pairs} FP32 (MXFP4 VPU/ovf only)
  size_t x_buf_off = 0;        // x_f32 for BF16/BlockFP8 VPU/ovf, x_fp8 for MXFP4 (cold_base in split-SRAM)
  size_t x_scale_off = 0;      // {1, T} FP32 (hot_base in split-SRAM)
  size_t logits_off = 0;       // Router logits [E, T] FP32 (hot_base in split-SRAM)
  size_t group_scratch_off = 0;// Phase 1 radix routing scratch (hot_base in split-SRAM)
  size_t vpu_gu_f32_off = 0;   // MXFP4 split Gate+Up FP32 staging [2*I, max_pairs * up_sk_max] (VPU & Phase 3)
  size_t pair_out_off = 0;     // Phase 3 VPU overflow pair outputs (cold_base in split-SRAM)

  // HybridMme Phase 2 buffers (lifetime-disjoint from Phase 0/1 & Phase 3 overflow):
  // In split-SRAM mode: 2-slot FP8 weights & per-chunk scales/col_scales live in hot_base (48 MiB SRAM)
  // to eliminate concurrent HBM contention and scalar/scale reloads without shrinking chunk size B,
  // while large linear-streaming tensors (out_acc, chunk_x, chunk_gu, chunk_dn, chunk_act) live in cold_base!
  size_t mme_out_acc_off = 0;
  size_t mme_w_slot0_off = 0;
  size_t mme_w_slot1_off = 0;
  size_t mme_chunk_act_off = 0;
  size_t mme_chunk_act_scale_off = 0;
  size_t mme_chunk_x_off = 0;
  size_t mme_chunk_x_scale_off = 0;
  size_t mme_chunk_gu_off = 0;
  size_t mme_chunk_dn_off = 0;
  size_t mme_chunk_ce13_off = 0;
  size_t mme_chunk_ce2_off = 0;

  size_t sram_bytes = 0;   // Hot SRAM bytes when uses_split_sram (== total_bytes if fits_in_sram, 0 if pure-HBM)
  size_t total_bytes = 0;  // Cold HBM bytes when uses_split_sram (else unified single-domain total bytes)
};

// Minimal physically grounded hardware-efficiency parameters (each with clear physical
// units and monotonic semantics), cleanly decoupled from HardwareSpec ASIC ceilings
// and algorithm necessary work so new silicon variants scale automatically.
struct MoeKernelEfficiency {
  double hbm_bw_eff = 0.65;                        // Achieved HBM streaming BW / hw.hbm_peak_bytes_per_sec
  double sram_bw_eff = 0.60;                       // Achieved SRAM streaming BW / hw.sram_peak_bytes_per_sec
  double vpu_mac_eff = 0.19;                       // Achieved VPU MAC rate / native VPU peak (FP32=64/cyc, FP8->FP32=256/cyc)
  double vpu_overlap_penalty = 0.35;               // Non-overlapped fraction of min(mem, compute) in VPU streaming
  double mme_fp8_deq_elems_per_core_cycle = 3.75;  // BlockFP8 FP32-rescale dequant rate (elems / core-cycle)
  double mme_mxfp4_deq_elems_per_core_cycle = 29.2;// MXFP4 integer bit-shift dequant rate (elems / core-cycle)
  double mme_dispatch_delta_sec = 50.0e-6;         // Excess HybridMme routing+QMAN overhead over VpuStreaming (s)
  double mme_per_chunk_overhead_sec = 4.0e-6;      // Per-chunk QMAN/TPC dispatch overhead (s)
  double mme_pred_skip_tile_sec = 2.2e-6;          // Static-CQ QMAN skip cost per inactive virtual tile (s)
  // Gamma-Poisson (Negative Binomial) expert-routing dispersion phi = Var(lambda) / E[lambda]^2 = CV^2:
  //   0.0 = exact uniform i.i.d. Poisson routing; 0.25 (CV = 0.5) models natural non-uniform LLM
  //   routing (capturing EP straggler load variance, active-expert clustering, and multi-tile tail).
  double routing_dispersion = 0.25;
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
  uint32_t vpu_up_split_k_max = 1;    // Max SRAM K-split slices for MXFP4 VpuStreaming Gate+Up
  uint32_t vpu_down_split_k_max = 1;  // Max SRAM K-split slices for MXFP4 VpuStreaming Down

  // HybridMme schedule parameters (0 in VpuStreaming mode)
  uint32_t mme_cap = 0;           // Per-tile MME row height tile_m (overflow runs on 24xTPC VPU if !mme_zero_overflow)
  uint32_t mme_num_tiles = 0;     // Total virtual MME tiles V_max (decoupled from local_experts on FP8/MXFP4)
  bool mme_zero_overflow = false; // True when proven zero-overflow (prunes Phase 3 overflow layout & ops)
  uint32_t mme_tok_stride = 0;    // 256B-aligned row stride of mme_tok for cache-line disjointness
  uint32_t mme_pair_stride = 0;   // next_pow2(top_k) packed toks_per_cl = 64/stride per 256B cacheline
  uint32_t mme_chunk_experts = 0; // Virtual tiles processed per chunk (amortizes TPC gather/act/scatter)
  uint32_t mme_deq_w13_grp = 0;   // Tiles per SRAM dequant ping-pong slot for w13 (BlockFP8/MXFP4)
  uint32_t mme_deq_w2_grp = 0;    // Tiles per SRAM dequant ping-pong slot for w2  (BlockFP8/MXFP4)
  uint32_t mme_pred_step = 0;     // Tile/expert granularity per QMAN predicate pair (FP8: gcd(B,w13g,w2g); BF16: B)
  uint32_t mme_num_pred_lines = 0;// Number of 256B QMAN hardware predicate lines at mme_pred_lines_off

  MoeWorkspaceLayout layout{};
  size_t workspace_bytes = 0;       // Caller HBM workspace bytes when !fits_in_sram (or unified SRAM bytes when fits_in_sram)
  size_t sram_workspace_bytes = 0;  // On-chip SRAM bytes required (== workspace_bytes if fits_in_sram; hot chunk bytes if uses_split_sram; 0 if pure-HBM)
  bool fits_in_sram = false;        // True when complete workspace fits in SRAM (0 HBM workspace needed)
  bool uses_split_sram = false;     // True when !fits_in_sram and Phase 2 hot buffers reside in SRAM while cold T-scaling buffers use hbm_workspace
  bool supports_valid_tokens = false;  // Single source of truth: true iff dynamic valid_tokens SRF patching is supported
  uint32_t est_tpc_ops = 0;         // Single source of truth: GraphExec TPC op budget for this plan
  uint32_t est_mme_acts = 0;        // Single source of truth: GraphExec hardware MME activation count for this plan

  static MoePlan plan(const MoeConfig& cfg,
                      size_t sram_capacity_bytes = kDefaultDataSramCapacityBytes);

  static MoePlan plan(const MoeConfig& cfg,
                      const HardwareSpec& hw,
                      const MoeKernelEfficiency& eff = MoeKernelEfficiency{});
};

}  // namespace gaudirt::ops
