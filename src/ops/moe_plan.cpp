// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/moe_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gaudirt::ops {

namespace {

constexpr size_t kAlign = 256u;
constexpr uint32_t kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
constexpr uint32_t kMaxGraphTpcOps = 1023u;
constexpr uint32_t kMaxGraphMmeOps = 8191u;

size_t align_up(size_t n, size_t a) {
  return (n + a - 1u) & ~(a - 1u);
}

uint32_t align_up_u32(uint32_t n, uint32_t a) {
  return ((n + a - 1u) / a) * a;
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

struct HybridSchedule {
  uint32_t chunk_experts = 1;
  uint32_t fp8_w13_grp = 1;
  uint32_t fp8_w2_grp = 1;
  size_t phase2_bytes = 0;
  uint32_t est_tpc_ops = 0;
  uint32_t est_mme_ops = 0;
};

HybridSchedule eval_hybrid_schedule(const MoeConfig& cfg, uint32_t local_e, uint32_t mme_cap,
                                    uint32_t chunk_e, uint32_t w13_grp, uint32_t w2_grp) {
  const bool is_fp8 = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
  const uint32_t B = std::min(chunk_e, local_e);
  const uint32_t num_chunks = div_ceil_u32(local_e, B);
  const uint32_t rows_c = B * mme_cap;

  size_t cur = 0u;
  auto bump = [&](size_t bytes) {
    cur = align_up(cur, kAlign) + bytes;
  };

  if (num_chunks > 1u) {
    bump(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * sizeof(float));
  }
  const size_t io_base = align_up(cur, kAlign);
  const size_t x_b = static_cast<size_t>(rows_c) * cfg.hidden_dim * 2u;
  const size_t gu_off = align_up(io_base + x_b, kAlign);
  const size_t gu_end = gu_off + static_cast<size_t>(rows_c) * (2u * cfg.inter_dim) * sizeof(float);
  const size_t dn_end = io_base + static_cast<size_t>(rows_c) * cfg.hidden_dim * sizeof(float);
  cur = align_up(std::max(gu_end, dn_end), kAlign);
  bump(static_cast<size_t>(rows_c) * cfg.inter_dim * 2u);  // chunk_act BF16
  if (is_fp8) {
    const size_t w13_e_bf = static_cast<size_t>(2u * cfg.inter_dim) * cfg.hidden_dim * 2u;
    const size_t w2_e_bf  = static_cast<size_t>(cfg.hidden_dim) * cfg.inter_dim * 2u;
    const size_t slot_b = std::max(static_cast<size_t>(w13_grp) * w13_e_bf,
                                   static_cast<size_t>(w2_grp) * w2_e_bf);
    bump(slot_b);
    bump(slot_b);
  }
  const size_t phase2_bytes = align_up(cur, kAlign);

  // Conservative GraphExec op-count estimate (router + route + chunks + dequants + ovf).
  uint32_t deq_ops = 0u;
  if (is_fp8) {
    for (uint32_t e0 = 0u; e0 < local_e; e0 += B) {
      const uint32_t bl = std::min(B, local_e - e0);
      deq_ops += div_ceil_u32(bl, w13_grp) + div_ceil_u32(bl, w2_grp);
    }
  }
  const uint32_t est_tpc = 8u + 3u * num_chunks + deq_ops;
  const uint32_t est_mme = 1u + 2u * local_e;

  return HybridSchedule{B, is_fp8 ? w13_grp : 0u, is_fp8 ? w2_grp : 0u,
                        phase2_bytes, est_tpc, est_mme};
}

}  // namespace

MoePlan MoePlan::plan(const MoeConfig& cfg, size_t sram_capacity_bytes) {
  if (cfg.num_tokens == 0u || cfg.num_tokens > kMaxI32) {
    throw std::invalid_argument("MoePlan: num_tokens must be in [1, INT32_MAX]");
  }
  if (cfg.hidden_dim == 0u || cfg.hidden_dim > kMaxI32 ||
      cfg.inter_dim == 0u || static_cast<uint64_t>(cfg.inter_dim) * 2ull > kMaxI32) {
    throw std::invalid_argument("MoePlan: invalid hidden_dim or inter_dim");
  }
  if (cfg.num_experts == 0u || cfg.num_experts > 2048u) {
    throw std::invalid_argument("MoePlan: num_experts must be in [1, 2048]");
  }
  if (cfg.top_k == 0u || cfg.top_k > 64u || cfg.top_k > cfg.num_experts) {
    throw std::invalid_argument("MoePlan: top_k must be in [1, min(64, num_experts)]");
  }

  const uint32_t local_e = (cfg.local_experts == 0u) ? cfg.num_experts : cfg.local_experts;
  if (local_e == 0u ||
      static_cast<uint64_t>(cfg.local_begin) + local_e > static_cast<uint64_t>(cfg.num_experts)) {
    throw std::invalid_argument("MoePlan: [local_begin, local_begin + local_experts) out of range");
  }
  if (cfg.quant_mode == MoeQuantMode::BlockFP8_128 && (cfg.inter_dim % 64u) != 0u) {
    throw std::invalid_argument(
        "MoePlan: BlockFP8_128 requires inter_dim to be a multiple of 64");
  }
  if (cfg.out_dtype != DType::BF16 && cfg.out_dtype != DType::FP32) {
    throw std::invalid_argument("MoePlan: out_dtype must be DType::BF16 or DType::FP32");
  }
  if (!std::isfinite(cfg.routed_scale) || !std::isfinite(cfg.clamp_limit) ||
      cfg.clamp_limit < 0.0f) {
    throw std::invalid_argument("MoePlan: routed_scale must be finite and clamp_limit >= 0");
  }

  const uint64_t max_pairs64 = static_cast<uint64_t>(cfg.num_tokens) * cfg.top_k;
  if (max_pairs64 == 0ull || max_pairs64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: num_tokens * top_k exceeds INT32_MAX");
  }
  const uint32_t max_pairs = static_cast<uint32_t>(max_pairs64);
  const uint32_t max_groups = max_pairs;

  const uint32_t i_pad = align_up_u32(cfg.inter_dim, 64u);
  const uint32_t h_pad = align_up_u32(cfg.hidden_dim, 64u);

  // Guard 32-bit TPC tensor strides for 3D weight tensors & 2D intermediate buffers.
  const uint64_t w13_plane = static_cast<uint64_t>(2u * cfg.inter_dim) * cfg.hidden_dim;
  const uint64_t w2_plane = static_cast<uint64_t>(cfg.hidden_dim) * cfg.inter_dim;
  if (w13_plane > std::numeric_limits<uint32_t>::max() ||
      w2_plane > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("MoePlan: single-expert weight matrix exceeds 32-bit TPC stride");
  }
  if (static_cast<uint64_t>(i_pad) * max_pairs > std::numeric_limits<uint32_t>::max() ||
      static_cast<uint64_t>(h_pad) * max_pairs > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("MoePlan: intermediate buffer exceeds 32-bit TPC stride");
  }

  // Decide execution mode (VpuStreaming vs HybridMme).
  // Gaudi2 BF16 MME requires K to be a multiple of 8 (CD granularity):
  // GateUp uses K = hidden_dim and Down uses K = inter_dim.
  const bool is_fp8 = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
  const bool mme_dims_aligned =
      ((cfg.hidden_dim % 8u) == 0u) && ((cfg.inter_dim % 8u) == 0u);
  MoeExecMode resolved = cfg.exec_mode;
  if (resolved == MoeExecMode::HybridMme && !mme_dims_aligned) {
    throw std::invalid_argument(
        "MoePlan: HybridMme requires hidden_dim and inter_dim to be multiples of 8");
  }
  if (resolved == MoeExecMode::Auto) {
    // Silicon-calibrated crossover on Gaudi2 using global expected tokens/expert
    // (T * top_k / num_experts, invariant to EP sharding under uniform routing):
    //   - BF16: HybridMme beats VpuStreaming once avg tokens/expert >= 2 (T >= 16)
    //   - BlockFP8_128: HybridMme beats VpuStreaming once avg tokens/expert >= 4 (T >= 16)
    const uint64_t thresh =
        is_fp8 ? (4ull * cfg.num_experts) : (2ull * cfg.num_experts);
    resolved = (mme_dims_aligned && cfg.num_tokens >= 16u && max_pairs64 >= thresh)
                   ? MoeExecMode::HybridMme
                   : MoeExecMode::VpuStreaming;
  }

  // Compute HybridMme capacity & schedule if HybridMme is requested or auto-selected.
  uint32_t mme_cap = 0u;
  HybridSchedule hsched{};
  if (resolved == MoeExecMode::HybridMme) {
    if (cfg.mme_capacity > 0u) {
      if (cfg.mme_capacity > max_pairs) {
        mme_cap = max_pairs;
      } else {
        mme_cap = cfg.mme_capacity;
      }
    } else {
      const uint32_t avg = div_ceil_u32(max_pairs, cfg.num_experts);
      const uint32_t target = (avg >= 64u) ? std::min<uint32_t>(128u, align_up_u32((avg * 3u) / 2u, 16u))
                                           : std::clamp(align_up_u32(std::max(avg * 2u, 16u), 16u), 16u, 64u);
      mme_cap = std::min(target, max_pairs);
    }
    if (mme_cap == 0u || static_cast<uint64_t>(local_e) * mme_cap > kMaxI32) {
      throw std::invalid_argument("MoePlan: invalid mme_capacity");
    }

    // Region A size needed to check SRAM headroom for Phase 2 schedule selection.
    const uint32_t mme_tok_stride_est = align_up_u32(mme_cap + 1u, 64u);
    const uint32_t mme_pair_stride_est = 64u;
    size_t reg_a = 0u;
    auto bump_a = [&](size_t b) { reg_a = align_up(reg_a, kAlign) + b; };
    bump_a(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
    bump_a(static_cast<size_t>(cfg.num_tokens) * mme_pair_stride_est * sizeof(int32_t));
    bump_a(static_cast<size_t>(max_pairs) * sizeof(float));
    bump_a(static_cast<size_t>(max_pairs) * sizeof(int32_t));
    bump_a(static_cast<size_t>(local_e) * mme_tok_stride_est * sizeof(int32_t));
    bump_a(static_cast<size_t>(cfg.num_tokens) * mme_pair_stride_est * sizeof(int32_t));
    reg_a = align_up(reg_a, kAlign);

    // Search largest high-throughput (chunk_experts, fp8_w13_grp, fp8_w2_grp) that fits SRAM
    // and respects Gaudi2 per-GraphExec Virtual SOB limits.
    struct Cand { uint32_t B, w13g, w2g; };
    const Cand fp8_cands[] = {
        {16u, 2u, 4u}, {8u, 2u, 4u}, {16u, 1u, 2u}, {8u, 1u, 2u},
        {4u, 1u, 2u},  {4u, 1u, 1u}, {2u, 1u, 1u},  {1u, 1u, 1u},
    };
    const Cand bf16_cands[] = {
        {16u, 0u, 0u}, {8u, 0u, 0u}, {4u, 0u, 0u}, {2u, 0u, 0u}, {1u, 0u, 0u},
    };

    bool found_sram = false;
    bool found_budget = false;
    HybridSchedule best_budget{};

    const Cand* list = is_fp8 ? fp8_cands : bf16_cands;
    const size_t n_cands = is_fp8 ? (sizeof(fp8_cands) / sizeof(fp8_cands[0]))
                                  : (sizeof(bf16_cands) / sizeof(bf16_cands[0]));
    for (size_t ci = 0; ci < n_cands; ++ci) {
      const auto& c = list[ci];
      const uint32_t B = std::min(c.B, local_e);
      const uint32_t w13g = is_fp8 ? std::min(c.w13g, B) : 0u;
      const uint32_t w2g = is_fp8 ? std::min(c.w2g, B) : 0u;
      auto sc = eval_hybrid_schedule(cfg, local_e, mme_cap, B, w13g, w2g);
      if (sc.est_tpc_ops <= kMaxGraphTpcOps && sc.est_mme_ops <= kMaxGraphMmeOps) {
        if (!found_budget) {
          best_budget = sc;
          found_budget = true;
        }
        if (reg_a + sc.phase2_bytes <= sram_capacity_bytes) {
          hsched = sc;
          found_sram = true;
          break;
        }
      }
    }

    if (found_sram) {
      // Selected highest-throughput schedule fitting in SRAM!
    } else if (cfg.exec_mode == MoeExecMode::Auto) {
      // Auto mode gracefully falls back to VpuStreaming if HybridMme exceeds op budget
      // or cannot fit its Phase 2 ping-pong slots in SRAM.
      resolved = MoeExecMode::VpuStreaming;
      mme_cap = 0u;
    } else if (found_budget) {
      // Explicit HybridMme with insufficient SRAM (e.g. sram_capacity=0 / HBM workspace fallback):
      // keep the highest-throughput budget-valid schedule (fits_in_sram will be false).
      hsched = best_budget;
    } else {
      throw std::invalid_argument(
          "MoePlan: HybridMme exceeds Gaudi2 single-GraphExec Virtual SOB op budget");
    }
  }

  MoePlan p{};
  p.cfg = cfg;
  p.cfg.local_experts = local_e;
  p.resolved_mode = resolved;
  p.local_experts = local_e;
  p.max_pairs = max_pairs;
  p.max_groups = max_groups;
  p.i_pad = i_pad;
  p.h_pad = h_pad;

  size_t cur = 0u;
  auto place = [&](size_t bytes) -> size_t {
    cur = align_up(cur, kAlign);
    const size_t off = cur;
    cur += bytes;
    return off;
  };

  if (resolved == MoeExecMode::VpuStreaming) {
    const bool uses_slm =
        (local_e <= 512u && max_pairs <= 2048u && cfg.num_tokens <= 2048u && cfg.top_k <= 64u);
    const uint64_t scratch_elems64 =
        uses_slm ? 64ull : (static_cast<uint64_t>(local_e) + 3ull * max_pairs);
    if (scratch_elems64 > kMaxI32) {
      throw std::invalid_argument("MoePlan: grouping scratch exceeds INT32_MAX");
    }
    p.scratch_elems = static_cast<uint32_t>(scratch_elems64);
    p.uses_slm_grouping = uses_slm;

    // Region A: persistent routing & grouping metadata
    p.layout.group_meta_off   = place(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
    p.layout.pair_map_off     = place(static_cast<size_t>(max_pairs) * sizeof(int32_t));
    p.layout.topk_weights_off = place(static_cast<size_t>(max_pairs) * sizeof(float));
    p.layout.topk_ids_off     = place(static_cast<size_t>(max_pairs) * sizeof(int32_t));

    // Region B: inter_act (live from up_act -> down_acc)
    p.layout.inter_act_off = place(static_cast<size_t>(max_pairs) * i_pad * sizeof(float));

    // Region C: lifetime-shared between pre-down buffers {x_f32, logits, scratch} and pair_out
    const size_t region_c_base = align_up(cur, kAlign);
    size_t pre_cur = region_c_base;
    auto place_pre = [&](size_t bytes) -> size_t {
      pre_cur = align_up(pre_cur, kAlign);
      const size_t off = pre_cur;
      pre_cur += bytes;
      return off;
    };
    p.layout.x_f32_off         = place_pre(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * sizeof(float));
    p.layout.logits_off        = place_pre(static_cast<size_t>(cfg.num_tokens) * cfg.num_experts * sizeof(float));
    p.layout.group_scratch_off = place_pre(static_cast<size_t>(p.scratch_elems) * sizeof(int32_t));

    p.layout.pair_out_off = region_c_base;
    const size_t post_end = region_c_base + static_cast<size_t>(max_pairs) * h_pad * sizeof(float);

    p.layout.total_bytes = align_up(std::max(pre_cur, post_end), kAlign);
    p.workspace_bytes = p.layout.total_bytes;
    p.fits_in_sram = (p.workspace_bytes <= sram_capacity_bytes);
    return p;
  }

  // HybridMme layout
  const uint64_t scratch_elems64 = static_cast<uint64_t>(local_e) + 3ull * max_pairs;
  if (scratch_elems64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: hybrid routing scratch exceeds INT32_MAX");
  }
  const uint32_t mme_tok_stride = align_up_u32(mme_cap + 1u, 64u);
  const uint32_t mme_pair_stride = 64u;  // 256B per token (top_k <= 64) for 24-core disjointness
  p.scratch_elems = static_cast<uint32_t>(scratch_elems64);
  p.uses_slm_grouping = true;
  p.mme_cap = mme_cap;
  p.mme_tok_stride = mme_tok_stride;
  p.mme_pair_stride = mme_pair_stride;
  p.mme_chunk_experts = hsched.chunk_experts;
  p.mme_fp8_w13_grp = hsched.fp8_w13_grp;
  p.mme_fp8_w2_grp = hsched.fp8_w2_grp;

  // Region A: persistent metadata live across Phase 1 (route), Phase 2 (MME), Phase 3 (overflow)
  p.layout.group_meta_off    = place(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
  p.layout.pair_map_off      = place(static_cast<size_t>(cfg.num_tokens) * mme_pair_stride * sizeof(int32_t));
  p.layout.topk_weights_off  = place(static_cast<size_t>(max_pairs) * sizeof(float));
  p.layout.topk_ids_off      = place(static_cast<size_t>(max_pairs) * sizeof(int32_t));
  p.layout.mme_tok_off       = place(static_cast<size_t>(local_e) * mme_tok_stride * sizeof(int32_t));
  p.layout.mme_pair_slot_off = place(static_cast<size_t>(cfg.num_tokens) * mme_pair_stride * sizeof(int32_t));

  const size_t shared_base = align_up(cur, kAlign);

  // Phase 0/1: logits + hybrid routing scratch (dead before Phase 2 starts)
  size_t p01 = shared_base;
  auto place_p01 = [&](size_t bytes) -> size_t {
    p01 = align_up(p01, kAlign);
    const size_t off = p01;
    p01 += bytes;
    return off;
  };
  p.layout.logits_off        = place_p01(static_cast<size_t>(cfg.num_tokens) * cfg.num_experts * sizeof(float));
  p.layout.group_scratch_off = place_p01(static_cast<size_t>(p.scratch_elems) * sizeof(int32_t));

  // Phase 2: HybridMme chunk + 2-slot FP8 weight ping-pong buffers (dead after final chunk writes `out`).
  // Layout order places scatter-final live buffers {mme_out_acc, mme_chunk_dn} FIRST starting at
  // shared_base so Phase 3's conditional x_bf16->x_f32 cast (placed at max(inter_act_end,
  // scatter_live_end)) can run BEFORE moe_mme_scatter_final writes `out`, preserving exact
  // x_bf16 == out & residual == out in-place semantics even when overflow fires!
  size_t p2 = shared_base;
  auto place_p2 = [&](size_t bytes) -> size_t {
    p2 = align_up(p2, kAlign);
    const size_t off = p2;
    p2 += bytes;
    return off;
  };
  const uint32_t num_chunks = div_ceil_u32(local_e, p.mme_chunk_experts);
  const uint32_t rows_c = p.mme_chunk_experts * mme_cap;
  if (num_chunks > 1u) {
    p.layout.mme_out_acc_off = place_p2(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * sizeof(float));
  }
  const size_t io_base = align_up(p2, kAlign);
  p.layout.mme_chunk_x_off = io_base;
  const size_t chunk_x_b = static_cast<size_t>(rows_c) * cfg.hidden_dim * 2u;
  p.layout.mme_chunk_gu_off = align_up(io_base + chunk_x_b, kAlign);
  const size_t gu_end = p.layout.mme_chunk_gu_off +
                        static_cast<size_t>(rows_c) * (2u * cfg.inter_dim) * sizeof(float);
  p.layout.mme_chunk_dn_off = io_base;
  const size_t dn_end = io_base + static_cast<size_t>(rows_c) * cfg.hidden_dim * sizeof(float);
  const size_t scatter_live_end = align_up(dn_end, kAlign);
  p2 = align_up(std::max(gu_end, dn_end), kAlign);

  p.layout.mme_chunk_act_off = place_p2(static_cast<size_t>(rows_c) * cfg.inter_dim * 2u);
  if (is_fp8) {
    const size_t w13_e_bf = static_cast<size_t>(2u * cfg.inter_dim) * cfg.hidden_dim * 2u;
    const size_t w2_e_bf  = static_cast<size_t>(cfg.hidden_dim) * cfg.inter_dim * 2u;
    const size_t slot_b = std::max(static_cast<size_t>(p.mme_fp8_w13_grp) * w13_e_bf,
                                   static_cast<size_t>(p.mme_fp8_w2_grp) * w2_e_bf);
    p.layout.mme_w_slot0_off = place_p2(slot_b);
    p.layout.mme_w_slot1_off = place_p2(slot_b);
  }
  const size_t p2_end = align_up(p2, kAlign);

  // Phase 3: Zero-Drop VPU overflow fallback (reuses shared_base after Phase 2 completes!).
  // x_f32 starts at max(inter_act_end, scatter_live_end) so it is strictly disjoint from
  // BOTH inter_act AND scatter-final's live {mme_out_acc, mme_chunk_dn}.
  p.layout.inter_act_off = shared_base;
  const size_t inter_act_end =
      align_up(shared_base + static_cast<size_t>(max_pairs) * i_pad * sizeof(float), kAlign);
  p.layout.x_f32_off = std::max(inter_act_end, scatter_live_end);
  p.layout.pair_out_off = inter_act_end;
  const size_t x_f32_end =
      p.layout.x_f32_off + static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * sizeof(float);
  const size_t pair_out_end =
      p.layout.pair_out_off + static_cast<size_t>(max_pairs) * h_pad * sizeof(float);
  const size_t p3_end = align_up(std::max(x_f32_end, pair_out_end), kAlign);

  p.layout.total_bytes = align_up(std::max({p01, p2_end, p3_end}), kAlign);
  p.workspace_bytes = p.layout.total_bytes;
  p.fits_in_sram = (p.workspace_bytes <= sram_capacity_bytes);
  return p;
}

}  // namespace gaudirt::ops
