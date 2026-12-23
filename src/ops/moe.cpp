// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "moe_residual.hpp"
#include "ops_internal.hpp"
#include "vliw/indexing_vliw.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaudirt::ops {

using detail::check_tpc_dim_i32;
using detail::div_ceil;
using detail::get_cached_spec;
using detail::has_addr;
using detail::kNumTpcCores;
using detail::make_2d_tile_launch;
using detail::make_cacheline_row_launch;
using detail::make_row_launch;

// =============================================================================
// Stage 2.5b: Mixture-of-Experts (MoE) Router + SRAM-First VPU Streaming Block
// =============================================================================
void moe_router_topk(Stream& stream, KernelCache& cache,
                     AddrRef logits, AddrRef correction_bias,
                     AddrRef out_weights, AddrRef out_ids,
                     uint32_t rows, uint32_t num_experts, uint32_t top_k,
                     MoeScoringMode scoring_mode,
                     bool renormalize,
                     float routed_scale,
                     DType logits_dtype,
                     AddrRef valid_rows,
                     bool valid_rows_is_i64) {
  check_tpc_dim_i32(rows, "moe_router_topk", "rows");
  if (num_experts == 0u || num_experts > 2048u) {
    throw std::invalid_argument("moe_router_topk: num_experts must be in [1, 2048]");
  }
  if (top_k == 0u || top_k > 64u || top_k > num_experts) {
    throw std::invalid_argument("moe_router_topk: top_k must be in [1, min(64, num_experts)]");
  }
  if (logits_dtype != DType::FP32 && logits_dtype != DType::BF16) {
    throw std::invalid_argument("moe_router_topk: logits_dtype must be FP32 or BF16");
  }
  if (!std::isfinite(routed_scale)) {
    throw std::invalid_argument("moe_router_topk: routed_scale must be finite");
  }
  if (!has_addr(logits) || !has_addr(out_weights) || !has_addr(out_ids)) {
    throw std::invalid_argument("moe_router_topk: null device address");
  }

  const bool has_bias = has_addr(correction_bias);
  const bool has_valid_rows = has_addr(valid_rows);
  const uint32_t valid_rows_mode = has_valid_rows ? (valid_rows_is_i64 ? 2u : 1u) : 0u;
  const TpcKernel& kern = cache.load_aot(
      logits_dtype == DType::BF16 ? "moe/moe_router_topk_bf16"
                                  : "moe/moe_router_topk_f32");
  const TensorDesc logits_desc = has_valid_rows
      ? TensorDesc::read(logits, logits_dtype, {num_experts, rows}).with_dynamic_unknown_bytes()
      : TensorDesc::read(logits, logits_dtype, {num_experts, rows});
  const TensorDesc bias_desc = has_bias
      ? (has_valid_rows
             ? TensorDesc::read(correction_bias, DType::FP32, {num_experts})
                   .with_dynamic_unknown_bytes()
             : TensorDesc::read(correction_bias, DType::FP32, {num_experts}))
      : TensorDesc::read(logits, logits_dtype, {1u}).with_accessed_bytes(0u);
  const TensorDesc valid_rows_desc = has_valid_rows
      ? TensorDesc::read(valid_rows, DType::INT32, {valid_rows_is_i64 ? 2u : 1u})
      : TensorDesc::read(logits, logits_dtype, {1u}).with_accessed_bytes(0u);

  const TensorDesc out_w_desc = TensorDesc::write(out_weights, DType::FP32, {top_k, rows});
  const TensorDesc out_id_desc = TensorDesc::write(out_ids, DType::INT32, {top_k, rows});
  TpcLaunchParams lp{};
  if (stream.try_require_aligned({out_weights, out_ids}, 256u)) {
    lp = make_cacheline_row_launch(rows, {out_w_desc, out_id_desc});
  } else {
    lp.grid = {rows, 1u, 1u, 1u, 1u};
    lp.box = {rows, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(top_k),
      SrfArg(static_cast<uint32_t>(scoring_mode)),
      SrfArg(renormalize ? 1u : 0u),
      SrfArg(has_bias ? 1u : 0u),
      SrfArg::f32(routed_scale),
      SrfArg(valid_rows_mode),
  };
  stream.tpc(kern,
             {logits_desc,
              bias_desc,
              out_w_desc,
              out_id_desc,
              valid_rows_desc},
             lp);
}

namespace {

void cast_bf16_to_f32_internal(Stream& stream, KernelCache& cache,
                               AddrRef in_bf16, AddrRef out_f32,
                               uint32_t rows, uint32_t cols) {
  const auto& spec = get_cached_spec("moe_cast_bf16_to_f32", []() {
    PointwiseBuilder b("moe_cast_bf16_to_f32");
    b.output(b.input(DType::BF16), DType::FP32);
    return b.build();
  });
  launch_pointwise(stream, cache, spec, {in_bf16}, {out_f32}, rows, cols);
}

void quant_bf16_to_fp8_ws_internal(Stream& stream, KernelCache& cache,
                                   AddrRef in_bf16, AddrRef out_fp8, AddrRef out_scale,
                                   uint32_t rows, uint32_t cols,
                                   SrfArg valid_tokens = SrfArg(0u)) {
  const TpcKernel& k_quant = cache.load_aot("moe/moe_quant_bf16_to_fp8_ovf");
  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {SrfArg(0u), valid_tokens};  // conditional = 0 (unconditional HBM -> SRAM FP8 stage)
  stream.tpc(k_quant,
             {TensorDesc::read(in_bf16, DType::BF16, {cols, rows}).with_valid_outer_dim(valid_tokens),
              TensorDesc::read(in_bf16, DType::BF16, {1u, 1u}).with_accessed_bytes(0ull),
              TensorDesc::write(out_fp8, DType::FP8_143, {cols, rows}),
              TensorDesc::write(out_scale, DType::FP32, {1u, rows})},
             lp);
}

void scan_mxfp4_scales_internal(Stream& stream, KernelCache& cache,
                                AddrRef w13_scale, AddrRef w2_scale,
                                AddrRef flags13, AddrRef flags2,
                                AddrRef ce13, AddrRef ce2,
                                uint32_t H, uint32_t I, uint32_t E) {
  const uint32_t N13 = 2u * I;
  const uint32_t f13_stride = ((div_ceil(N13, 256u) + 63u) & ~63u);
  const uint32_t f2_stride  = ((div_ceil(H, 256u) + 63u) & ~63u);
  const uint32_t ce13_stride = (N13 + 255u) & ~255u;
  const uint32_t ce2_stride  = (H + 255u) & ~255u;
  const TpcKernel& k_scan = cache.load_aot("moe/moe_mxfp4_scan_scales");
  TpcLaunchParams lp = make_row_launch(E);
  stream.tpc(k_scan,
             {TensorDesc::read(w13_scale, DType::UINT8, {N13, H / 32u, E}),
              TensorDesc::read(w2_scale, DType::UINT8, {H, I / 32u, E}),
              TensorDesc::write(flags13, DType::INT32, {f13_stride, E}),
              TensorDesc::write(flags2, DType::INT32, {f2_stride, E}),
              TensorDesc::write(ce13, DType::UINT8, {ce13_stride, E}),
              TensorDesc::write(ce2, DType::UINT8, {ce2_stride, E})},
             lp);
}

using detail::resolve_moe_residual_mode;

struct MoeWeightDescs {
  TensorDesc w13;
  TensorDesc w13_sc;
  TensorDesc w2;
  TensorDesc w2_sc;
};

TensorDesc make_mxfp4_weight_desc(AddrRef w, uint32_t N, uint32_t K, uint32_t E,
                                  bool allow_4d = true) {
  // Gaudi2 LD_TNSR UNPCK_4_TO_8 reads 256B and unpacks [0..127] into bits[3:0] and
  // [128..255] into bits[7:4]. Viewing 256-aligned {N/2, K, E} (N > 256) as bit-identical
  // 4D {128, N/256, K, E} makes hardware OOB zero-padding clear bits[7:4] at 0 VPU cycles!
  if (allow_4d && N > 256u && (N % 256u) == 0u) {
    return TensorDesc::read(w, DType::UINT8, {128u, N / 256u, K, E});
  }
  return TensorDesc::read(w, DType::UINT8, {N / 2u, K, E});
}

MoeWeightDescs make_moe_weight_descs(MoeQuantMode qmode,
                                     AddrRef w13, AddrRef w13_scale,
                                     AddrRef w2, AddrRef w2_scale,
                                     uint32_t H, uint32_t I, uint32_t E) {
  const uint32_t N13 = 2u * I;
  // Dynamically routed MoE activates an unknown runtime subset of [0, E) experts; mark
  // expert weight pools DynamicUnknown so the profiler never fabricates upper-bound traffic.
  if (qmode == MoeQuantMode::MXFP4) {
    return {
        // VPU up_act accesses Gate at n0 = 0..I and Up at n0 = I..2*I; require I % 256 == 0 for 4D.
        make_mxfp4_weight_desc(w13, N13, H, E, (I % 256u) == 0u).with_dynamic_unknown_bytes(),
        TensorDesc::read(w13_scale, DType::UINT8, {N13, H / 32u, E}).with_dynamic_unknown_bytes(),
        // Down 4D {128, H/256, I, E} requires H % 512 == 0 so 512-col pairing is exact.
        make_mxfp4_weight_desc(w2, H, I, E, (H % 512u) == 0u).with_dynamic_unknown_bytes(),
        TensorDesc::read(w2_scale, DType::UINT8, {H, I / 32u, E}).with_dynamic_unknown_bytes(),
    };
  }
  if (qmode == MoeQuantMode::BlockFP8_128) {
    return {
        TensorDesc::read(w13, DType::FP8_143, {N13, H, E}).with_dynamic_unknown_bytes(),
        TensorDesc::read(w13_scale, DType::FP32, {div_ceil(N13, 128u), div_ceil(H, 128u), E})
            .with_dynamic_unknown_bytes(),
        TensorDesc::read(w2, DType::FP8_143, {H, I, E}).with_dynamic_unknown_bytes(),
        TensorDesc::read(w2_scale, DType::FP32, {div_ceil(H, 128u), div_ceil(I, 128u), E})
            .with_dynamic_unknown_bytes(),
    };
  }
  return {
      TensorDesc::read(w13, DType::BF16, {N13, H, E}).with_dynamic_unknown_bytes(),
      TensorDesc::read(w13, DType::BF16, {1u, 1u, 1u}).with_accessed_bytes(0ull),
      TensorDesc::read(w2, DType::BF16, {H, I, E}).with_dynamic_unknown_bytes(),
      TensorDesc::read(w2, DType::BF16, {1u, 1u, 1u}).with_accessed_bytes(0ull),
  };
}

const char* moe_stream_up_kernel_name(MoeQuantMode qmode) {
  if (qmode == MoeQuantMode::BlockFP8_128) return "moe/moe_stream_up_act_fp8";
  return "moe/moe_stream_up_act_bf16";
}

const char* moe_stream_down_kernel_name(MoeQuantMode qmode) {
  if (qmode == MoeQuantMode::MXFP4) return "moe/moe_stream_down_acc_mxfp4";
  if (qmode == MoeQuantMode::BlockFP8_128) return "moe/moe_stream_down_acc_fp8";
  return "moe/moe_stream_down_acc_bf16";
}

void emit_mxfp4_vpu_up_act(Stream& stream, KernelCache& cache,
                           const MoePlan& plan,
                           const MoeWeightDescs& wd,
                           AddrRef ws_x_buf, AddrRef ws_x_scale,
                           AddrRef ws_group_meta, AddrRef ws_gu_f32,
                           AddrRef ws_inter_act, AddrRef ws_inter_scale,
                           uint32_t up_sk_max,
                           PredicateRef predicate = {}) {
  const auto& cfg = plan.cfg;
  const uint32_t T = cfg.num_tokens;
  const uint32_t H = cfg.hidden_dim;
  const uint32_t I = cfg.inter_dim;
  const uint32_t n_ib = div_ceil(I, 256u);
  const uint32_t sk = std::max(1u, up_sk_max);
  const uint32_t gu_rows = plan.max_pairs * sk;
  const TpcKernel& k_up_split = cache.load_aot("moe/moe_stream_up_mxfp4");
  const TpcKernel& k_act_q    = cache.load_aot("moe/moe_vpu_act_quant_mxfp4");
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.predicate = predicate;
    lp.srfs = {SrfArg(kNumTpcCores), SrfArg(sk), SrfArg(plan.max_pairs)};
    stream.tpc(k_up_split,
               {TensorDesc::read(ws_x_buf, DType::FP8_143, {H, T}),
                TensorDesc::read(ws_x_scale, DType::FP32, {1u, T}),
                wd.w13,
                wd.w13_sc,
                TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                TensorDesc::write(ws_gu_f32, DType::FP32, {2u * I, gu_rows})},
               lp);
  }
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.predicate = predicate;
    lp.srfs = {
        SrfArg(static_cast<uint32_t>(cfg.act_mode)),
        SrfArg::f32(cfg.clamp_limit),
        SrfArg(kNumTpcCores),
        SrfArg(sk),
        SrfArg(H),
        SrfArg(plan.max_pairs),
    };
    stream.tpc(k_act_q,
               {TensorDesc::read(ws_gu_f32, DType::FP32, {2u * I, gu_rows}),
                TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                TensorDesc::write(ws_inter_act, DType::FP8_143, {plan.i_pad, plan.max_pairs}),
                TensorDesc::write(ws_inter_scale, DType::FP32, {1u, n_ib, plan.max_pairs})},
               lp);
  }
}

void run_moe_routed_experts_in_ws(Stream& stream, KernelCache& cache,
                                  const MoePlan& plan,
                                  AddrRef ws_base,
                                  AddrRef x_bf16,
                                  AddrRef topk_ids, AddrRef topk_weights,
                                  AddrRef w13, AddrRef w13_scale,
                                  AddrRef w2, AddrRef w2_scale,
                                  AddrRef residual, uint32_t res_mode,
                                  AddrRef out,
                                  bool emit_x_cast,
                                  bool emit_group = true) {
  const auto& cfg = plan.cfg;
  const auto& lay = plan.layout;
  const uint32_t T = cfg.num_tokens;
  const uint32_t H = cfg.hidden_dim;
  const uint32_t I = cfg.inter_dim;
  const uint32_t K = cfg.top_k;
  const uint32_t E = plan.local_experts;
  const uint32_t n_ib = div_ceil(I, 256u);
  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);

  const AddrRef ws_group_meta  = ws_base + static_cast<int64_t>(lay.group_meta_off);
  const AddrRef ws_pair_map    = ws_base + static_cast<int64_t>(lay.pair_map_off);
  const AddrRef ws_inter_act   = ws_base + static_cast<int64_t>(lay.inter_act_off);
  const AddrRef ws_inter_scale = ws_base + static_cast<int64_t>(lay.inter_scale_off);
  const AddrRef ws_x_buf       = ws_base + static_cast<int64_t>(lay.x_buf_off);
  const AddrRef ws_x_scale     = ws_base + static_cast<int64_t>(lay.x_scale_off);
  const AddrRef ws_scratch     = ws_base + static_cast<int64_t>(lay.group_scratch_off);
  const AddrRef ws_pair_out    = ws_base + static_cast<int64_t>(lay.pair_out_off);

  const TpcKernel& k_down = cache.load_aot(moe_stream_down_kernel_name(cfg.quant_mode));
  const TpcKernel& k_acc  = cache.load_aot(
      cfg.out_dtype == DType::FP32 ? "moe/moe_group_acc_f32" : "moe/moe_group_acc_bf16");

  // 1. Stage x into SRAM workspace (cast BF16->FP32 for BF16/FP8; quantize BF16->FP8_143 for MXFP4
  //    so 256-lane v_f8_ld_g hits on-chip SRAM!). For moe_block this overlaps Router GEMM or fuses into T=1.
  if (emit_x_cast) {
    if (is_mxfp4) {
      quant_bf16_to_fp8_ws_internal(stream, cache, x_bf16, ws_x_buf, ws_x_scale, T, H);
    } else {
      cast_bf16_to_f32_internal(stream, cache, x_bf16, ws_x_buf, T, H);
    }
  }

  // 2. O(E + T*K) expert grouper (skipped on T=1 moe_block where TopK fuses grouping directly).
  if (emit_group) {
    const TpcKernel& k_group = cache.load_aot("moe/moe_group_pairs_i32");
    TpcLaunchParams lp{};
    lp.grid = {1u, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.srfs = {
        SrfArg(cfg.local_begin),
        SrfArg(E),
        // MXFP4 512-col uses native m_step=2 (2-bucket cnt==2-first ordering eliminates skew);
        // BF16/FP8 256-col uses native m_step=4.
        SrfArg(is_mxfp4 ? 2u : 4u),
    };
    stream.tpc(k_group,
               {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                TensorDesc::write(ws_scratch, DType::INT32, {plan.scratch_elems}),
                TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                TensorDesc::write(ws_pair_map, DType::INT32, {K, T})},
               lp);
  }

  // 3. 24-core cyclic Gate+Up projection + gated activation -> inter_act [P, i_pad].
  const MoeWeightDescs wd = make_moe_weight_descs(
      cfg.quant_mode, w13, w13_scale, w2, w2_scale, H, I, E);
  if (is_mxfp4) {
    const AddrRef ws_gu_f32 = ws_base + static_cast<int64_t>(lay.vpu_gu_f32_off);
    emit_mxfp4_vpu_up_act(stream, cache, plan, wd, ws_x_buf, ws_x_scale,
                          ws_group_meta, ws_gu_f32, ws_inter_act, ws_inter_scale,
                          plan.vpu_up_split_k_max);
  } else {
    const TpcKernel& k_up = cache.load_aot(moe_stream_up_kernel_name(cfg.quant_mode));
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.srfs = {
        SrfArg(static_cast<uint32_t>(cfg.act_mode)),
        SrfArg::f32(cfg.clamp_limit),
        SrfArg(kNumTpcCores),
    };
    stream.tpc(k_up,
               {TensorDesc::read(ws_x_buf, DType::FP32, {H, T}),
                wd.w13,
                wd.w13_sc,
                TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                TensorDesc::write(ws_inter_act, DType::FP32, {plan.i_pad, plan.max_pairs})},
               lp);
  }

  // 4. 24-core cyclic Down projection + fused routing weight scaling -> pair_out [P * sk, h_pad] FP32.
  //    Reuses Region C ({x_buf, [x_scale], logits, scratch} are dead); HazardEngine tracks WAR cleanly.
  const uint32_t dn_sk_max = is_mxfp4 ? std::max(1u, plan.vpu_down_split_k_max) : 1u;
  const uint32_t pair_out_rows = plan.max_pairs * dn_sk_max;
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    if (is_mxfp4) {
      lp.srfs = {SrfArg(I), SrfArg(kNumTpcCores), SrfArg(dn_sk_max), SrfArg(plan.max_pairs)};
      stream.tpc(k_down,
                 {TensorDesc::read(ws_inter_act, DType::FP8_143, {plan.i_pad, plan.max_pairs}),
                  TensorDesc::read(ws_inter_scale, DType::FP32, {1u, n_ib, plan.max_pairs}),
                  wd.w2,
                  wd.w2_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                  TensorDesc::write(ws_pair_out, DType::FP32, {plan.h_pad, pair_out_rows})},
                 lp);
    } else {
      lp.srfs = {SrfArg(I), SrfArg(kNumTpcCores)};
      stream.tpc(k_down,
                 {TensorDesc::read(ws_inter_act, DType::FP32, {plan.i_pad, plan.max_pairs}),
                  wd.w2,
                  wd.w2_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                  TensorDesc::write(ws_pair_out, DType::FP32, {plan.h_pad, plan.max_pairs})},
                 lp);
    }
  }

  // 5. 24-core deterministic token-parallel reduction over pair_out (+ Split-K + residual) -> out [T, H].
  {
    const uint32_t n_hb = div_ceil(H, 256u);
    const uint32_t hb_per_tile = (T >= kNumTpcCores) ? n_hb : 1u;
    const uint32_t n_hb_tiles = div_ceil(n_hb, hb_per_tile);
    TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
    lp.srfs = {
        SrfArg(hb_per_tile), SrfArg(res_mode), SrfArg(K),
        SrfArg(dn_sk_max), SrfArg(I), SrfArg(plan.max_pairs), SrfArg(kNumTpcCores),
    };
    const TensorDesc res_desc = (res_mode == 2u)
        ? TensorDesc::read(residual, cfg.out_dtype, {H, T})
        : TensorDesc::read(ws_pair_out, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull);
    const TensorDesc out_desc = (res_mode == 1u)
        ? TensorDesc::read_write(out, cfg.out_dtype, {H, T})
        : TensorDesc::write(out, cfg.out_dtype, {H, T});
    const TensorDesc gm_desc = (dn_sk_max > 1u)
        ? TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups})
        : TensorDesc::read(ws_group_meta, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull);
    stream.tpc(k_acc,
               {TensorDesc::read(ws_pair_out, DType::FP32, {plan.h_pad, pair_out_rows}),
                TensorDesc::read(ws_pair_map, DType::INT32, {K, T}),
                res_desc,
                out_desc,
                gm_desc},
               lp);
  }
}

void run_moe_hybrid_mme_in_ws(Stream& stream, KernelCache& cache,
                              const MoePlan& plan,
                              AddrRef cold_base,
                              AddrRef hot_base,
                              AddrRef pred_lines_sram,
                              AddrRef x_bf16,
                              AddrRef topk_ids, AddrRef topk_weights,
                              AddrRef w13, AddrRef w13_scale,
                              AddrRef w2, AddrRef w2_scale,
                              AddrRef residual, uint32_t res_mode,
                              AddrRef out,
                              bool emit_x_quant = true,
                              bool emit_mx4_scan = true,
                              SrfArg valid_tokens = SrfArg(0u)) {
  const auto& cfg = plan.cfg;
  const auto& lay = plan.layout;
  const uint32_t T = cfg.num_tokens;
  const uint32_t H = cfg.hidden_dim;
  const uint32_t I = cfg.inter_dim;
  const uint32_t N13 = 2u * I;
  const uint32_t K = cfg.top_k;
  const uint32_t E = plan.local_experts;
  const uint32_t M_cap = plan.mme_cap;
  const uint32_t tok_stride = plan.mme_tok_stride;
  const uint32_t pair_stride = plan.mme_pair_stride;
  const uint32_t toks_per_cl = 64u / pair_stride;
  const uint32_t n_pair_cl = div_ceil(T, toks_per_cl);
  const uint32_t t_pair_pad = n_pair_cl * toks_per_cl;
  const uint32_t V_max = plan.mme_num_tiles;
  const uint32_t B = plan.mme_chunk_experts;
  const uint32_t n_ib = div_ceil(I, 256u);
  const bool is_fp8   = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const bool uses_fp8_mme = is_fp8 || is_mxfp4;
  const bool prune_phase3 = uses_fp8_mme && plan.mme_zero_overflow;
  const DType mme_dt = uses_fp8_mme ? DType::FP8_143 : DType::BF16;
  const int64_t mme_elem_sz = uses_fp8_mme ? 1ll : 2ll;

  // Hot SRAM buffers (latency-sensitive routing tables, scales, Phase 1 scratch, Phase 2 weight slots)
  const AddrRef ws_mme_tok         = hot_base + static_cast<int64_t>(lay.mme_tok_off);
  const AddrRef ws_mme_pair_slot   = hot_base + static_cast<int64_t>(lay.mme_pair_slot_off);
  const AddrRef ws_mme_tile_exp    = hot_base + static_cast<int64_t>(lay.mme_tile_exp_off);
  const AddrRef ws_mx4_flags13     = hot_base + static_cast<int64_t>(lay.mme_mx4_flags13_off);
  const AddrRef ws_mx4_flags2      = hot_base + static_cast<int64_t>(lay.mme_mx4_flags2_off);
  const AddrRef ws_mx4_ce13        = hot_base + static_cast<int64_t>(lay.mme_mx4_ce13_off);
  const AddrRef ws_mx4_ce2         = hot_base + static_cast<int64_t>(lay.mme_mx4_ce2_off);
  const AddrRef ws_pred_lines      = pred_lines_sram;
  const AddrRef ws_x_scale         = hot_base + static_cast<int64_t>(lay.x_scale_off);
  const AddrRef ws_scratch         = hot_base + static_cast<int64_t>(lay.group_scratch_off);
  const AddrRef ws_w_slot0         = hot_base + static_cast<int64_t>(lay.mme_w_slot0_off);
  const AddrRef ws_w_slot1         = hot_base + static_cast<int64_t>(lay.mme_w_slot1_off);
  const AddrRef ws_chunk_act_scale = hot_base + static_cast<int64_t>(lay.mme_chunk_act_scale_off);
  const AddrRef ws_chunk_x_scale   = hot_base + static_cast<int64_t>(lay.mme_chunk_x_scale_off);
  const AddrRef ws_chunk_ce13      = hot_base + static_cast<int64_t>(lay.mme_chunk_ce13_off);
  const AddrRef ws_chunk_ce2       = hot_base + static_cast<int64_t>(lay.mme_chunk_ce2_off);

  // Cold HBM linear-streaming & Phase-3-only buffers (equals hot_base in single-domain SRAM or pure-HBM mode)
  const AddrRef ws_group_meta    = cold_base + static_cast<int64_t>(lay.group_meta_off);
  const AddrRef ws_pair_map      = cold_base + static_cast<int64_t>(lay.pair_map_off);
  const AddrRef ws_mme_x_fp8     = cold_base + static_cast<int64_t>(lay.mme_x_fp8_off);
  const AddrRef ws_out_acc     = cold_base + static_cast<int64_t>(lay.mme_out_acc_off);
  const AddrRef ws_chunk_act   = cold_base + static_cast<int64_t>(lay.mme_chunk_act_off);
  const AddrRef ws_chunk_x     = cold_base + static_cast<int64_t>(lay.mme_chunk_x_off);
  const AddrRef ws_chunk_gu    = cold_base + static_cast<int64_t>(lay.mme_chunk_gu_off);
  const AddrRef ws_chunk_dn    = cold_base + static_cast<int64_t>(lay.mme_chunk_dn_off);
  const AddrRef ws_inter_act   = cold_base + static_cast<int64_t>(lay.inter_act_off);
  const AddrRef ws_inter_scale = cold_base + static_cast<int64_t>(lay.inter_scale_off);
  const AddrRef ws_x_buf       = cold_base + static_cast<int64_t>(lay.x_buf_off);
  const AddrRef ws_pair_out    = cold_base + static_cast<int64_t>(lay.pair_out_off);

  const TpcKernel& k_pred_prep = cache.load_aot("moe/moe_chunk_pred_prep");
  const TpcKernel& k_gather = cache.load_aot(
      uses_fp8_mme ? "moe/moe_mme_gather_fp8" : "moe/moe_mme_gather_bf16");
  const TpcKernel& k_act = cache.load_aot(
      uses_fp8_mme ? "moe/moe_mme_act_f32_to_fp8" : "moe/moe_mme_act_f32_to_bf16");
  const TpcKernel& k_sc_acc = cache.load_aot(
      uses_fp8_mme ? "moe/moe_mme_scatter_fp8_acc_f32" : "moe/moe_mme_scatter_acc_f32");
  const TpcKernel& k_sc_fin = cache.load_aot(
      uses_fp8_mme
          ? (cfg.out_dtype == DType::FP32 ? "moe/moe_mme_scatter_fp8_final_f32"
                                          : "moe/moe_mme_scatter_fp8_final_bf16")
          : (cfg.out_dtype == DType::FP32 ? "moe/moe_mme_scatter_final_f32"
                                          : "moe/moe_mme_scatter_final_bf16"));
  const TpcKernel* k_deq = is_mxfp4
      ? &cache.load_aot("moe/moe_dequant_mxfp4_to_fp8")
      : (is_fp8 ? &cache.load_aot("moe/moe_dequant_fp8_to_fp8") : nullptr);

  // Phase 1: Routing + optional zero-drop overflow planning (pruned when plan.mme_zero_overflow)
  if (uses_fp8_mme) {
    // Pre-quantize x_bf16 ONCE into SRAM Region A (if not already overlapped with Router GEMM)
    if (emit_x_quant) {
      quant_bf16_to_fp8_ws_internal(
          stream, cache, x_bf16, ws_mme_x_fp8, ws_x_scale, T, H, valid_tokens);
    }
    // Pre-scan MXFP4 scales ONCE into Region A tile flags (if not already overlapped with Router GEMM)
    if (is_mxfp4 && emit_mx4_scan) {
      scan_mxfp4_scales_internal(stream, cache, w13_scale, w2_scale,
                                 ws_mx4_flags13, ws_mx4_flags2,
                                 ws_mx4_ce13, ws_mx4_ce2, H, I, E);
    }
    // 24-core parallel O(P/24) radix Virtual-Tile planner: decouples tile_m from V_max so both
    // large-batch natural and heavy Zipfian skew stay zero-overflow without inflating tile_m.
    const TpcKernel& k_vt_cnt = cache.load_aot("moe/moe_hybrid_vtile_count_i32");
    const TpcKernel& k_vt_asg = cache.load_aot("moe/moe_hybrid_vtile_assign_i32");
    const TpcKernel& k_vt_sct = cache.load_aot("moe/moe_hybrid_vtile_scatter_i32");
    const TpcKernel& k_vt_pm  = cache.load_aot("moe/moe_hybrid_pair_map_vtile_i32");
    const uint32_t e_stride   = ((E + 63u) & ~63u);
    const uint32_t t_per_core = div_ceil(n_pair_cl, kNumTpcCores) * toks_per_cl;
    const uint32_t k_stride   = ((std::max(1u, t_per_core * K) + 63u) & ~63u);
    const int64_t part_bytes  = static_cast<int64_t>(e_stride) * kNumTpcCores * 4ll;
    const int64_t plan_bytes  = static_cast<int64_t>(((2u * E + 63u) & ~63u)) * 4ll;
    const AddrRef ws_part_cnt  = ws_scratch;
    const AddrRef ws_part_off  = ws_part_cnt + part_bytes;
    const AddrRef ws_part_loc  = ws_part_off + part_bytes;
    const AddrRef ws_exp_plan  = ws_part_loc + part_bytes;
    const AddrRef ws_part_keys = ws_exp_plan + plan_bytes;
    {
      TpcLaunchParams lp{};
      lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), valid_tokens};
      stream.tpc(k_vt_cnt,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}).with_valid_outer_dim(valid_tokens),
                  TensorDesc::write(ws_part_cnt, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::write(ws_part_loc, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::write(ws_part_keys, DType::INT32, {k_stride, kNumTpcCores})},
                 lp);
    }
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_vt_asg,
                 {TensorDesc::read(ws_part_cnt, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::write(ws_part_off, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::write(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::write(ws_exp_plan, DType::INT32, {2u, E})},
                 lp);
    }
    {
      TpcLaunchParams lp{};
      lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_vt_sct,
                 {TensorDesc::read(ws_part_cnt, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::read(ws_part_loc, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::read(ws_part_keys, DType::INT32, {k_stride, kNumTpcCores}),
                  TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::read(ws_exp_plan, DType::INT32, {2u, E}),
                  TensorDesc::write(ws_mme_tok, DType::INT32, {tok_stride, V_max})},
                 lp);
    }
    {
      TpcLaunchParams lp{};
      lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap),
                 SrfArg(prune_phase3 ? 0u : 1u), valid_tokens};
      const TensorDesc ovf_map_desc = prune_phase3
          ? TensorDesc::read(ws_mme_tile_exp, DType::INT32, {1u})
          : TensorDesc::write(ws_pair_map, DType::INT32, {64u, n_pair_cl});
      stream.tpc(k_vt_pm,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}).with_valid_outer_dim(valid_tokens),
                  TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, V_max}),
                  TensorDesc::read(ws_part_off, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::read(ws_exp_plan, DType::INT32, {2u, E}),
                  TensorDesc::write(ws_mme_pair_slot, DType::INT32, {64u, n_pair_cl}),
                  ovf_map_desc},
                 lp);
    }
    // Build hardware QMAN predicates in SRAM right after Phase 1 routing completes so ALL
    // Phase 2 chunks/sub-groups and optional Phase 3 overflow ops execute in a unified
    // Static-CQ inline-fenced pipeline with zero HBM traffic on inactive tiles/chunks.
    auto make_slot_pred = [&](uint32_t slot_idx) -> PredicateRef {
      const uint32_t li = slot_idx / 63u;
      const uint8_t pid = static_cast<uint8_t>(1u + (slot_idx % 63u));
      return PredicateRef(ws_pred_lines + static_cast<int64_t>(li) * 256ll, pid);
    };
    const PredicateRef pred_ovf = make_slot_pred(2u);
    {
      const uint32_t num_pred_slots = div_ceil(V_max, plan.mme_pred_step);
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = CoreRange(0u, 1u);
      lp.srfs = {
          SrfArg(1u),
          SrfArg(V_max),
          SrfArg(M_cap),
          SrfArg(plan.mme_pred_step),
          SrfArg(num_pred_slots),
          SrfArg(prune_phase3 ? 1u : 0u),
      };
      stream.tpc(k_pred_prep,
                 {TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::write(ws_pred_lines, DType::INT32, {64u, plan.mme_num_pred_lines})},
                 lp);
    }
    if (!prune_phase3) {
      const TpcKernel& k_vt_ovf = cache.load_aot("moe/moe_hybrid_ovf_pack_vtile_i32");
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = CoreRange(0u, 1u);
      lp.predicate = pred_ovf;
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_vt_ovf,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, t_pair_pad}),
                  TensorDesc::write(ws_scratch, DType::INT32, {plan.scratch_elems}),
                  TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read_write(ws_pair_map, DType::INT32, {pair_stride, t_pair_pad})},
                 lp);
    }
  } else {
    const TpcKernel& k_rt_exp = cache.load_aot("moe/moe_hybrid_route_exp_i32");
    const TpcKernel& k_rt_pm  = cache.load_aot("moe/moe_hybrid_pair_map_i32");
    const TpcKernel& k_rt_ovf = cache.load_aot("moe/moe_hybrid_ovf_pack_i32");
    {
      TpcLaunchParams lp{};
      lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_rt_exp,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::write(ws_mme_tok, DType::INT32, {tok_stride, E})},
                 lp);
    }
    {
      TpcLaunchParams lp = make_row_launch(n_pair_cl);
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_rt_pm,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, E}),
                  TensorDesc::write(ws_mme_pair_slot, DType::INT32, {64u, n_pair_cl}),
                  TensorDesc::write(ws_pair_map, DType::INT32, {64u, n_pair_cl})},
                 lp);
    }
    {
      const uint32_t num_pred_slots = div_ceil(V_max, plan.mme_pred_step);
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = CoreRange(0u, 1u);
      lp.srfs = {
          SrfArg(0u),
          SrfArg(V_max),
          SrfArg(M_cap),
          SrfArg(plan.mme_pred_step),
          SrfArg(num_pred_slots),
          SrfArg(0u),
      };
      stream.tpc(k_pred_prep,
                 {TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, E}),
                  TensorDesc::write(ws_pred_lines, DType::INT32, {64u, plan.mme_num_pred_lines})},
                 lp);
    }
    {
      const PredicateRef pred_ovf(ws_pred_lines, 3u);
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = CoreRange(0u, 1u);
      lp.predicate = pred_ovf;
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_rt_ovf,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, E}),
                  TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, t_pair_pad}),
                  TensorDesc::write(ws_scratch, DType::INT32, {plan.scratch_elems}),
                  TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read_write(ws_pair_map, DType::INT32, {pair_stride, t_pair_pad})},
                 lp);
    }
  }

  // Phase 2: Hardware-predicated chunked 2xMME batched GEMM (+ 2-slot SRAM dequant ping-pong)
  auto make_slot_pred = [&](uint32_t slot_idx) -> PredicateRef {
    const uint32_t li = slot_idx / 63u;
    const uint8_t pid = static_cast<uint8_t>(1u + (slot_idx % 63u));
    return PredicateRef(ws_pred_lines + static_cast<int64_t>(li) * 256ll, pid);
  };
  const PredicateRef pred_always     = make_slot_pred(0u);
  const PredicateRef pred_any_active = make_slot_pred(1u);
  const PredicateRef pred_ovf        = make_slot_pred(2u);
  const PredicateRef pred_finalize   = (res_mode == 1u) ? pred_any_active : pred_always;
  auto pred_slot = [&](uint32_t tile_start) -> PredicateRef {
    return make_slot_pred(3u + tile_start / plan.mme_pred_step);
  };

  const int64_t w13_e_bytes    = static_cast<int64_t>(N13) * H * mme_elem_sz;
  const int64_t w2_e_bytes     = static_cast<int64_t>(H) * I * mme_elem_sz;
  const int64_t x_slot_bytes   = static_cast<int64_t>(M_cap) * H * mme_elem_sz;
  const int64_t gu_slot_bytes  = static_cast<int64_t>(M_cap) * N13 * 4ll;
  const int64_t act_slot_bytes = static_cast<int64_t>(M_cap) * I * mme_elem_sz;
  const int64_t dn_slot_bytes  = static_cast<int64_t>(M_cap) * H * 4ll;

  const uint32_t f13_stride = ((div_ceil(N13, 256u) + 63u) & ~63u);
  const uint32_t f2_stride  = ((div_ceil(H, 256u) + 63u) & ~63u);
  const uint32_t ce13_stride = (N13 + 255u) & ~255u;
  const uint32_t ce2_stride  = (H + 255u) & ~255u;

  auto emit_weight_deq = [&](AddrRef w_q, AddrRef w_sc, AddrRef tile_flags, uint32_t flags_stride,
                             AddrRef tile_col_exp, uint32_t ce_stride,
                             uint32_t N, uint32_t Kdim,
                             AddrRef dst_w, AddrRef dst_ce, uint32_t v_start, uint32_t v_cnt,
                             PredicateRef pred) {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.predicate = pred;
    if (is_mxfp4) {
      lp.srfs = {SrfArg(v_start), SrfArg(v_cnt), SrfArg(1u)};
      stream.tpc(*k_deq,
                 {make_mxfp4_weight_desc(w_q, N, Kdim, E, true).with_dynamic_unknown_bytes(),
                  TensorDesc::read(w_sc, DType::UINT8, {N, Kdim / 32u, E}).with_dynamic_unknown_bytes(),
                  TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::read(tile_flags, DType::INT32, {flags_stride, E}).with_dynamic_unknown_bytes(),
                  TensorDesc::read(tile_col_exp, DType::UINT8, {ce_stride, E}).with_dynamic_unknown_bytes(),
                  TensorDesc::write(dst_w, DType::FP8_143, {N, Kdim, v_cnt}),
                  TensorDesc::write(dst_ce, DType::FP32, {N, v_cnt})},
                 lp);
    } else {
      lp.srfs = {SrfArg(v_start), SrfArg(v_cnt)};
      stream.tpc(*k_deq,
                 {TensorDesc::read(w_q, DType::FP8_143, {N, Kdim, E}).with_dynamic_unknown_bytes(),
                  TensorDesc::read(w_sc, DType::FP32, {div_ceil(N, 128u), div_ceil(Kdim, 128u), E})
                      .with_dynamic_unknown_bytes(),
                  TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::write(dst_w, DType::FP8_143, {N, Kdim, v_cnt}),
                  TensorDesc::write(dst_ce, DType::FP32, {N, v_cnt})},
                 lp);
    }
  };

  const uint32_t n_hb = div_ceil(H, 256u);
  const uint32_t hb_per_tile = (T >= kNumTpcCores) ? n_hb : 1u;
  const uint32_t n_hb_tiles = div_ceil(n_hb, hb_per_tile);

  // Continuous cross-stage 2-slot SRAM dequant Ping-Pong (for BlockFP8 & MXFP4):
  // prefetch chunk 0's first w13 group once, then overlap w2[0] prefetch with the last w13
  // MME group and next chunk's w13[0] prefetch with the last w2 MME group (each prefetch
  // carries the TARGET sub-group's hardware predicate so inactive tiles trigger 0 HBM traffic).
  const bool use_deq_ping_pong = uses_fp8_mme && (lay.mme_w_slot1_off != lay.mme_w_slot0_off);
  uint32_t w_slot = 0u;
  auto slot_addr = [&](uint32_t s) -> AddrRef { return (s & 1u) ? ws_w_slot1 : ws_w_slot0; };
  if (use_deq_ping_pong) {
    emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, ws_mx4_ce13, ce13_stride,
                    N13, H, ws_w_slot0, ws_chunk_ce13,
                    0u, std::min(plan.mme_deq_w13_grp, std::min(B, V_max)), pred_slot(0u));
  }

  for (uint32_t e0 = 0u; e0 < V_max; e0 += B) {
    const uint32_t b_len = std::min(B, V_max - e0);
    const uint32_t rows_c = b_len * M_cap;
    const PredicateRef p_chunk = pred_slot(e0);

    // 2a. 24-core contiguous-row input gather -> ws_chunk_x (+ ws_chunk_x_scale for zero-BF16 FP8 MME)
    {
      TpcLaunchParams lp = make_row_launch(rows_c);
      lp.predicate = p_chunk;
      lp.srfs = {SrfArg(e0), SrfArg(b_len), SrfArg(M_cap)};
      if (uses_fp8_mme) {
        stream.tpc(k_gather,
                   {TensorDesc::read(ws_mme_x_fp8, DType::FP8_143, {H, T}),
                    TensorDesc::read(ws_x_scale, DType::FP32, {1u, T}),
                    TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, V_max}),
                    TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                    TensorDesc::write(ws_chunk_x, DType::FP8_143, {H, rows_c}),
                    TensorDesc::write(ws_chunk_x_scale, DType::FP32, {1u, rows_c})},
                   lp);
      } else {
        stream.tpc(k_gather,
                   {TensorDesc::read(x_bf16, DType::BF16, {H, T}),
                    TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, V_max}),
                    TensorDesc::write(ws_chunk_x, DType::BF16, {H, rows_c})},
                   lp);
      }
    }

    // 2b. Gate+Up Batched MME GEMMs (batch = b_len or cur_cnt -> activates dual-core batch-split!)
    if (!uses_fp8_mme) {
      GemmParams g1{};
      g1.addr_a = ws_chunk_x;
      g1.addr_b = w13 + static_cast<int64_t>(e0) * w13_e_bytes;
      g1.addr_c = ws_chunk_gu;
      g1.M = M_cap; g1.N = N13; g1.K = H;
      g1.dtype_in = DType::BF16; g1.dtype_out = DType::FP32; g1.trans_b = false;
      g1.batch = b_len;
      g1.predicate = p_chunk;
      stream.gemm(g1);
    } else if (!use_deq_ping_pong) {
      const uint32_t grp = plan.mme_deq_w13_grp;
      for (uint32_t b = 0u; b < b_len; b += grp) {
        const uint32_t cur_cnt = std::min(grp, b_len - b);
        const PredicateRef p_sub = pred_slot(e0 + b);
        emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, ws_mx4_ce13, ce13_stride,
                        N13, H, ws_w_slot0,
                        ws_chunk_ce13 + static_cast<int64_t>(b) * N13 * 4ll, e0 + b, cur_cnt,
                        p_sub);
        GemmParams g1{};
        g1.addr_a = ws_chunk_x + static_cast<int64_t>(b) * x_slot_bytes;
        g1.addr_b = ws_w_slot0;
        g1.addr_c = ws_chunk_gu + static_cast<int64_t>(b) * gu_slot_bytes;
        g1.M = M_cap; g1.N = N13; g1.K = H;
        g1.dtype_in = mme_dt; g1.dtype_out = DType::FP32; g1.trans_b = false;
        g1.batch = cur_cnt;
        g1.predicate = p_sub;
        stream.gemm(g1);
      }
    } else {
      const uint32_t grp = plan.mme_deq_w13_grp;
      const uint32_t w2_grp = plan.mme_deq_w2_grp;
      for (uint32_t b = 0u; b < b_len; b += grp) {
        const uint32_t cur_cnt = std::min(grp, b_len - b);
        const AddrRef cur_w = slot_addr(w_slot);
        const AddrRef nxt_w = slot_addr(w_slot ^ 1u);
        if (b + grp < b_len) {
          emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, ws_mx4_ce13, ce13_stride,
                          N13, H, nxt_w,
                          ws_chunk_ce13 + static_cast<int64_t>(b + grp) * N13 * 4ll,
                          e0 + b + grp, std::min(grp, b_len - (b + grp)),
                          pred_slot(e0 + b + grp));
        } else {
          // Cross-stage prefetch: overlap chunk's first w2 dequant with final w13 MME GEMMs!
          emit_weight_deq(w2, w2_scale, ws_mx4_flags2, f2_stride, ws_mx4_ce2, ce2_stride,
                          H, I, nxt_w, ws_chunk_ce2, e0,
                          std::min(w2_grp, b_len), p_chunk);
        }
        GemmParams g1{};
        g1.addr_a = ws_chunk_x + static_cast<int64_t>(b) * x_slot_bytes;
        g1.addr_b = cur_w;
        g1.addr_c = ws_chunk_gu + static_cast<int64_t>(b) * gu_slot_bytes;
        g1.M = M_cap; g1.N = N13; g1.K = H;
        g1.dtype_in = mme_dt; g1.dtype_out = DType::FP32; g1.trans_b = false;
        g1.batch = cur_cnt;
        g1.predicate = pred_slot(e0 + b);
        stream.gemm(g1);
        w_slot ^= 1u;
      }
    }

    // 2c. 24-core fused gated activation: ws_chunk_gu FP32 -> ws_chunk_act (FP8_143 or BF16)
    {
      TpcLaunchParams lp = make_row_launch(rows_c);
      lp.predicate = p_chunk;
      if (uses_fp8_mme) {
        lp.srfs = {SrfArg(static_cast<uint32_t>(cfg.act_mode)),
                   SrfArg::f32(cfg.clamp_limit),
                   SrfArg(M_cap),
                   SrfArg(e0)};
        stream.tpc(k_act,
                   {TensorDesc::read(ws_chunk_gu, DType::FP32, {N13, rows_c}),
                    TensorDesc::read(ws_chunk_x_scale, DType::FP32, {1u, rows_c}),
                    TensorDesc::read(ws_chunk_ce13, DType::FP32, {N13, b_len}),
                    TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                    TensorDesc::write(ws_chunk_act, DType::FP8_143, {I, rows_c}),
                    TensorDesc::write(ws_chunk_act_scale, DType::FP32, {1u, rows_c})},
                   lp);
      } else {
        lp.srfs = {SrfArg(static_cast<uint32_t>(cfg.act_mode)), SrfArg::f32(cfg.clamp_limit)};
        stream.tpc(k_act,
                   {TensorDesc::read(ws_chunk_gu, DType::FP32, {N13, rows_c}),
                    TensorDesc::write(ws_chunk_act, DType::BF16, {I, rows_c})},
                   lp);
      }
    }

    // 2d. Down Batched MME GEMMs: ws_chunk_act @ w2 -> ws_chunk_dn (FP32)
    //     Reuses dead ws_chunk_x + ws_chunk_gu; inline SOB DAG tracks WAR cleanly.
    if (!uses_fp8_mme) {
      GemmParams g2{};
      g2.addr_a = ws_chunk_act;
      g2.addr_b = w2 + static_cast<int64_t>(e0) * w2_e_bytes;
      g2.addr_c = ws_chunk_dn;
      g2.M = M_cap; g2.N = H; g2.K = I;
      g2.dtype_in = DType::BF16; g2.dtype_out = DType::FP32; g2.trans_b = false;
      g2.batch = b_len;
      g2.predicate = p_chunk;
      stream.gemm(g2);
    } else if (!use_deq_ping_pong) {
      const uint32_t grp = plan.mme_deq_w2_grp;
      for (uint32_t b = 0u; b < b_len; b += grp) {
        const uint32_t cur_cnt = std::min(grp, b_len - b);
        const PredicateRef p_sub = pred_slot(e0 + b);
        emit_weight_deq(w2, w2_scale, ws_mx4_flags2, f2_stride, ws_mx4_ce2, ce2_stride,
                        H, I, ws_w_slot0,
                        ws_chunk_ce2 + static_cast<int64_t>(b) * H * 4ll, e0 + b, cur_cnt,
                        p_sub);
        GemmParams g2{};
        g2.addr_a = ws_chunk_act + static_cast<int64_t>(b) * act_slot_bytes;
        g2.addr_b = ws_w_slot0;
        g2.addr_c = ws_chunk_dn + static_cast<int64_t>(b) * dn_slot_bytes;
        g2.M = M_cap; g2.N = H; g2.K = I;
        g2.dtype_in = mme_dt; g2.dtype_out = DType::FP32; g2.trans_b = false;
        g2.batch = cur_cnt;
        g2.predicate = p_sub;
        stream.gemm(g2);
      }
    } else {
      const uint32_t grp = plan.mme_deq_w2_grp;
      const uint32_t w13_grp = plan.mme_deq_w13_grp;
      for (uint32_t b = 0u; b < b_len; b += grp) {
        const uint32_t cur_cnt = std::min(grp, b_len - b);
        const AddrRef cur_w = slot_addr(w_slot);
        const AddrRef nxt_w = slot_addr(w_slot ^ 1u);
        if (b + grp < b_len) {
          emit_weight_deq(w2, w2_scale, ws_mx4_flags2, f2_stride, ws_mx4_ce2, ce2_stride,
                          H, I, nxt_w,
                          ws_chunk_ce2 + static_cast<int64_t>(b + grp) * H * 4ll,
                          e0 + b + grp, std::min(grp, b_len - (b + grp)),
                          pred_slot(e0 + b + grp));
        } else if (e0 + B < V_max) {
          // Cross-chunk prefetch: overlap next chunk's first w13 dequant with final w2 MME GEMMs!
          const uint32_t nxt_b_len = std::min(B, V_max - (e0 + B));
          emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, ws_mx4_ce13, ce13_stride,
                          N13, H, nxt_w, ws_chunk_ce13,
                          e0 + B, std::min(w13_grp, nxt_b_len), pred_slot(e0 + B));
        }
        GemmParams g2{};
        g2.addr_a = ws_chunk_act + static_cast<int64_t>(b) * act_slot_bytes;
        g2.addr_b = cur_w;
        g2.addr_c = ws_chunk_dn + static_cast<int64_t>(b) * dn_slot_bytes;
        g2.M = M_cap; g2.N = H; g2.K = I;
        g2.dtype_in = mme_dt; g2.dtype_out = DType::FP32; g2.trans_b = false;
        g2.batch = cur_cnt;
        g2.predicate = pred_slot(e0 + b);
        stream.gemm(g2);
        w_slot ^= 1u;
      }
    }

    // 2e. Deterministic token-parallel weighted scatter-accumulate
    const bool is_first = (e0 == 0u);
    const bool is_last  = (e0 + b_len >= V_max);
    if (!is_last) {
      TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
      lp.predicate = p_chunk;
      lp.srfs = {
          SrfArg(e0 * M_cap),
          SrfArg((e0 + b_len) * M_cap),
          SrfArg(hb_per_tile),
      };
      if (uses_fp8_mme) lp.srfs.push_back(SrfArg(M_cap));
      lp.srfs.push_back(valid_tokens);
      const TensorDesc acc_desc = is_first
          ? TensorDesc::write(ws_out_acc, DType::FP32, {H, T})
          : TensorDesc::read_write(ws_out_acc, DType::FP32, {H, T});
      if (uses_fp8_mme) {
        stream.tpc(k_sc_acc,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, t_pair_pad}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}).with_valid_outer_dim(valid_tokens),
                    acc_desc,
                    TensorDesc::read(ws_chunk_act_scale, DType::FP32, {1u, rows_c}),
                    TensorDesc::read(ws_chunk_ce2, DType::FP32, {H, b_len}),
                    TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u})},
                   lp);
      } else {
        stream.tpc(k_sc_acc,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, t_pair_pad}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                    acc_desc},
                   lp);
      }
    } else {
      // Emit hardware-predicated x backup BEFORE scatter_final writes `out` when Phase 3 VPU
      // uses FP32 x_buf (BF16 / unpruned BlockFP8). Skipped in QMAN hardware when any_ovf == 0!
      if (!is_mxfp4 && !prune_phase3) {
        const TpcKernel& k_cast_ovf = cache.compile_or_get_vliw(
            "moe_cast_bf16_to_f32_ovf_v1",
            []() { return vliw::emit_moe_cast_bf16_to_f32_ovf_vliw(); });
        TpcLaunchParams lp_c = make_row_launch(T);
        lp_c.predicate = pred_ovf;
        stream.tpc(k_cast_ovf,
                   {TensorDesc::read(x_bf16, DType::BF16, {H, T}),
                    TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                    TensorDesc::write(ws_x_buf, DType::FP32, {H, T})},
                   lp_c);
      }

      TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
      lp.predicate = pred_finalize;
      lp.srfs = {
          SrfArg(e0 * M_cap),
          SrfArg((e0 + b_len) * M_cap),
          SrfArg(hb_per_tile),
      };
      if (uses_fp8_mme) lp.srfs.push_back(SrfArg(M_cap));
      lp.srfs.push_back(SrfArg(res_mode));
      lp.srfs.push_back(valid_tokens);
      const TensorDesc acc_desc = is_first
          ? TensorDesc::read(ws_chunk_dn, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull)
          : TensorDesc::read(ws_out_acc, DType::FP32, {H, T});
      const TensorDesc res_desc = (res_mode == 2u)
          ? TensorDesc::read(residual, cfg.out_dtype, {H, T}).with_valid_outer_dim(valid_tokens)
          : TensorDesc::read(ws_chunk_dn, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull);
      const TensorDesc out_desc = (res_mode == 1u)
          ? TensorDesc::read_write(out, cfg.out_dtype, {H, T}).with_valid_outer_dim(valid_tokens)
          : TensorDesc::write(out, cfg.out_dtype, {H, T}).with_valid_outer_dim(valid_tokens);
      if (uses_fp8_mme) {
        stream.tpc(k_sc_fin,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, t_pair_pad}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}).with_valid_outer_dim(valid_tokens),
                    acc_desc,
                    TensorDesc::read(ws_chunk_act_scale, DType::FP32, {1u, rows_c}),
                    TensorDesc::read(ws_chunk_ce2, DType::FP32, {H, b_len}),
                    TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                    res_desc,
                    out_desc},
                   lp);
      } else {
        stream.tpc(k_sc_fin,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, t_pair_pad}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                    acc_desc,
                    res_desc,
                    out_desc},
                   lp);
      }
    }
  }

  // Phase 3: Zero-Drop VPU Overflow Fallback — completely pruned (0 ops, 0 bytes) when
  // `plan.mme_zero_overflow` mathematically guarantees zero overflow across all valid routes,
  // and hardware-predicated on `pred_ovf` (0 launches when any_ovf == 0) otherwise!
  if (prune_phase3) {
    return;
  }

  const TpcKernel& k_down = cache.load_aot(moe_stream_down_kernel_name(cfg.quant_mode));
  const TpcKernel& k_acc = cache.load_aot(
      cfg.out_dtype == DType::FP32 ? "moe/moe_group_acc_f32" : "moe/moe_group_acc_bf16");
  const MoeWeightDescs wd = make_moe_weight_descs(
      cfg.quant_mode, w13, w13_scale, w2, w2_scale, H, I, E);
  if (is_mxfp4) {
    const AddrRef ws_gu_f32 = cold_base + static_cast<int64_t>(lay.vpu_gu_f32_off);
    emit_mxfp4_vpu_up_act(stream, cache, plan, wd, ws_x_buf, ws_x_scale,
                          ws_group_meta, ws_gu_f32, ws_inter_act, ws_inter_scale,
                          1u, pred_ovf);
  } else {
    const TpcKernel& k_up = cache.load_aot(moe_stream_up_kernel_name(cfg.quant_mode));
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.predicate = pred_ovf;
    lp.srfs = {SrfArg(static_cast<uint32_t>(cfg.act_mode)), SrfArg::f32(cfg.clamp_limit), SrfArg(kNumTpcCores)};
    stream.tpc(k_up,
               {TensorDesc::read(ws_x_buf, DType::FP32, {H, T}),
                wd.w13,
                wd.w13_sc,
                TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                TensorDesc::write(ws_inter_act, DType::FP32, {plan.i_pad, plan.max_pairs})},
               lp);
  }
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.predicate = pred_ovf;
    if (is_mxfp4) {
      lp.srfs = {SrfArg(I), SrfArg(kNumTpcCores), SrfArg(1u), SrfArg(plan.max_pairs)};
      stream.tpc(k_down,
                 {TensorDesc::read(ws_inter_act, DType::FP8_143, {plan.i_pad, plan.max_pairs}),
                  TensorDesc::read(ws_inter_scale, DType::FP32, {1u, n_ib, plan.max_pairs}),
                  wd.w2,
                  wd.w2_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                  TensorDesc::write(ws_pair_out, DType::FP32, {plan.h_pad, plan.max_pairs})},
                 lp);
    } else {
      lp.srfs = {SrfArg(I), SrfArg(kNumTpcCores)};
      stream.tpc(k_down,
                 {TensorDesc::read(ws_inter_act, DType::FP32, {plan.i_pad, plan.max_pairs}),
                  wd.w2,
                  wd.w2_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                  TensorDesc::write(ws_pair_out, DType::FP32, {plan.h_pad, plan.max_pairs})},
                 lp);
    }
  }
  {
    TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
    lp.predicate = pred_ovf;
    lp.srfs = {
        SrfArg(hb_per_tile), SrfArg(1u), SrfArg(K),
        SrfArg(1u), SrfArg(I), SrfArg(plan.max_pairs), SrfArg(kNumTpcCores),
    };  // res_mode = 1 (in-place additive overflow merge), max_split_k = 1
    stream.tpc(k_acc,
               {TensorDesc::read(ws_pair_out, DType::FP32, {plan.h_pad, plan.max_pairs}),
                TensorDesc::read(ws_pair_map, DType::INT32, {pair_stride, t_pair_pad}),
                TensorDesc::read(ws_pair_out, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull),
                TensorDesc::read_write(out, cfg.out_dtype, {H, T}),
                TensorDesc::read(ws_group_meta, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull)},
               lp);
  }
}

void validate_moe_weights(const MoePlan& plan,
                          AddrRef w13, AddrRef w13_scale,
                          AddrRef w2, AddrRef w2_scale,
                          const char* where) {
  if (!has_addr(w13) || !has_addr(w2)) {
    throw std::invalid_argument(std::string(where) + ": null w13 or w2 device address");
  }
  if ((plan.cfg.quant_mode == MoeQuantMode::BlockFP8_128 ||
       plan.cfg.quant_mode == MoeQuantMode::MXFP4) &&
      (!has_addr(w13_scale) || !has_addr(w2_scale))) {
    throw std::invalid_argument(
        std::string(where) +
        ": BlockFP8_128 and MXFP4 require non-null w13_scale and w2_scale");
  }
}

bool sram_can_fit_aligned(const SramArena& arena, size_t bytes, size_t align = 256u) {
  return arena.can_fit(bytes, align);
}

struct MoeWorkspaceBases {
  AddrRef cold{};
  AddrRef hot{};
  AddrRef pred_lines{};  // Always 256B-aligned SRAM (required by Engine ARC V2 DMA Ch1)
};

MoeWorkspaceBases resolve_moe_workspace_bases(SramArena& sram, const MoePlan& plan,
                                              AddrRef hbm_workspace, const char* where) {
  if (plan.fits_in_sram && sram_can_fit_aligned(sram, plan.workspace_bytes, 256u)) {
    const AddrRef s = AddrRef(sram.alloc(plan.workspace_bytes, 256u));
    return {s, s, s + static_cast<int64_t>(plan.layout.mme_pred_lines_off)};
  }
  if (plan.uses_split_sram) {
    if (!has_addr(hbm_workspace)) {
      throw std::invalid_argument(
          std::string(where) +
          ": split-workspace plan requires explicit hbm_workspace (plan.workspace_bytes)");
    }
    if (!sram_can_fit_aligned(sram, plan.sram_workspace_bytes, 256u)) {
      throw std::invalid_argument(
          std::string(where) +
          ": split-workspace plan requires plan.sram_workspace_bytes in SramArena; "
          "re-plan with MoePlan::plan(cfg, sram.available_aligned(256u))");
    }
    const AddrRef h = AddrRef(sram.alloc(plan.sram_workspace_bytes, 256u));
    return {hbm_workspace, h, h + static_cast<int64_t>(plan.layout.mme_pred_lines_off)};
  }
  if (has_addr(hbm_workspace)) {
    AddrRef pred_sram{};
    if (plan.resolved_mode == MoeExecMode::HybridMme && plan.mme_num_pred_lines > 0u) {
      const size_t pred_bytes = static_cast<size_t>(plan.mme_num_pred_lines) * 256u;
      if (!sram_can_fit_aligned(sram, pred_bytes, 256u)) {
        throw std::invalid_argument(
            std::string(where) +
            ": HybridMme requires " + std::to_string(pred_bytes) +
            " bytes of SRAM for ARC V2 predicate lines");
      }
      pred_sram = AddrRef(sram.alloc(pred_bytes, 256u));
    }
    return {hbm_workspace, hbm_workspace, pred_sram};
  }
  throw std::invalid_argument(
      std::string(where) +
      ": workspace exceeds remaining SRAM and no explicit hbm_workspace provided");
}

}  // namespace

void moe_routed_experts(Stream& stream, KernelCache& cache, SramArena& sram,
                        const MoePlan& plan,
                        AddrRef x_bf16,
                        AddrRef topk_ids, AddrRef topk_weights,
                        AddrRef w13, AddrRef w13_scale,
                        AddrRef w2, AddrRef w2_scale,
                        AddrRef out,
                        AddrRef hbm_workspace,
                        SrfArg valid_tokens) {
  if (plan.local_experts == 0u || plan.max_pairs == 0u ||
      plan.cfg.num_tokens == 0u || plan.cfg.hidden_dim == 0u || plan.cfg.inter_dim == 0u) {
    throw std::invalid_argument("moe_routed_experts: uninitialized MoePlan");
  }
  if (!has_addr(x_bf16) || !has_addr(topk_ids) || !has_addr(topk_weights) || !has_addr(out)) {
    throw std::invalid_argument("moe_routed_experts: null device address");
  }
  validate_moe_weights(plan, w13, w13_scale, w2, w2_scale, "moe_routed_experts");
  const bool has_valid_tokens = valid_tokens.is_patched() || valid_tokens.value != 0u;
  if (has_valid_tokens && !plan.supports_valid_tokens) {
    throw std::invalid_argument(
        "moe_routed_experts: valid_tokens requires a plan with supports_valid_tokens");
  }
  detail::check_capture_op_budget(
      stream, plan.est_tpc_ops, plan.est_mme_acts, "moe_routed_experts");

  const size_t sram_mark = sram.mark();
  struct SramGuard {
    SramArena& arena;
    size_t mark;
    ~SramGuard() { arena.restore(mark); }
  } guard{sram, sram_mark};

  const MoeWorkspaceBases ws =
      resolve_moe_workspace_bases(sram, plan, hbm_workspace, "moe_routed_experts");

  stream.run_batched([&] {
  if (plan.resolved_mode == MoeExecMode::HybridMme) {
    run_moe_hybrid_mme_in_ws(stream, cache, plan, ws.cold, ws.hot, ws.pred_lines, x_bf16,
                             topk_ids, topk_weights, w13, w13_scale, w2, w2_scale,
                             AddrRef{}, 0u, out,
                             /*emit_x_quant=*/true, /*emit_mx4_scan=*/true, valid_tokens);
  } else {
    run_moe_routed_experts_in_ws(stream, cache, plan, ws.cold, x_bf16,
                                 topk_ids, topk_weights, w13, w13_scale, w2, w2_scale,
                                 AddrRef{}, 0u, out, /*emit_x_cast=*/true);
  }
  });
}

void moe_block(Stream& stream, KernelCache& cache, SramArena& sram,
               const MoePlan& plan,
               AddrRef x_bf16,
               AddrRef w_router_bf16, AddrRef correction_bias,
               AddrRef w13, AddrRef w13_scale,
               AddrRef w2, AddrRef w2_scale,
               AddrRef residual, AddrRef out,
               AddrRef hbm_workspace) {
  if (plan.local_experts == 0u || plan.max_pairs == 0u ||
      plan.cfg.num_tokens == 0u || plan.cfg.hidden_dim == 0u || plan.cfg.inter_dim == 0u) {
    throw std::invalid_argument("moe_block: uninitialized MoePlan");
  }
  if (!has_addr(x_bf16) || !has_addr(w_router_bf16) || !has_addr(out)) {
    throw std::invalid_argument("moe_block: null device address");
  }
  if ((plan.cfg.hidden_dim % 8u) != 0u) {
    throw std::invalid_argument(
        "moe_block: hidden_dim must be a multiple of 8 for Router BF16 MME GEMM");
  }
  validate_moe_weights(plan, w13, w13_scale, w2, w2_scale, "moe_block");
  detail::check_capture_op_budget(
      stream, plan.est_tpc_ops, plan.est_mme_acts, "moe_block");
  const size_t out_bytes = static_cast<size_t>(plan.cfg.num_tokens) * plan.cfg.hidden_dim *
                           dtype_size(plan.cfg.out_dtype);
  const uint32_t res_mode = resolve_moe_residual_mode(residual, out, out_bytes);

  const size_t sram_mark = sram.mark();
  struct SramGuard {
    SramArena& arena;
    size_t mark;
    ~SramGuard() { arena.restore(mark); }
  } guard{sram, sram_mark};

  const MoeWorkspaceBases ws =
      resolve_moe_workspace_bases(sram, plan, hbm_workspace, "moe_block");

  const auto& cfg = plan.cfg;
  const auto& lay = plan.layout;
  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const AddrRef ws_logits     = ws.cold + static_cast<int64_t>(lay.logits_off);
  const AddrRef ws_x_buf      = ws.cold + static_cast<int64_t>(lay.x_buf_off);
  const AddrRef ws_x_scale    = ws.hot + static_cast<int64_t>(lay.x_scale_off);
  const AddrRef ws_topk_w     = ws.cold + static_cast<int64_t>(lay.topk_weights_off);
  const AddrRef ws_topk_ids   = ws.cold + static_cast<int64_t>(lay.topk_ids_off);
  const AddrRef ws_group_meta = ws.cold + static_cast<int64_t>(lay.group_meta_off);
  const AddrRef ws_pair_map   = ws.cold + static_cast<int64_t>(lay.pair_map_off);

  // T == 1 VpuStreaming fused decode fast path:
  //   1. 24-core TPC Router GEMV + fused x_bf16 SRAM staging (FP8_143+scale or FP32)
  //   2. 1-core fused TopK + T=1 direct group_meta/pair_map (skips moe_group_pairs_i32!)
  //   3. 24-core up_act -> down_acc -> group_acc (+ residual)
  stream.run_batched([&] {
  if (cfg.num_tokens == 1u && plan.resolved_mode == MoeExecMode::VpuStreaming) {
    {
      const TpcKernel& k_rt1 = cache.load_aot("moe/moe_router_gemv_t1_bf16");
      TpcLaunchParams lp{};
      lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(is_mxfp4 ? 1u : 2u)};
      const TensorDesc x_dst_desc = is_mxfp4
          ? TensorDesc::write(ws_x_buf, DType::FP8_143, {cfg.hidden_dim, 1u})
          : TensorDesc::write(ws_x_buf, DType::FP32, {cfg.hidden_dim, 1u});
      const TensorDesc x_sc_desc = is_mxfp4
          ? TensorDesc::write(ws_x_scale, DType::FP32, {1u, 1u})
          : TensorDesc::read(w_router_bf16, DType::BF16, {1u, 1u});
      stream.tpc(k_rt1,
                 {TensorDesc::read(x_bf16, DType::BF16, {cfg.hidden_dim, 1u}),
                  TensorDesc::read(w_router_bf16, DType::BF16, {cfg.hidden_dim, cfg.num_experts}),
                  TensorDesc::write(ws_logits, DType::FP32, {cfg.num_experts, 1u}),
                  x_dst_desc,
                  x_sc_desc},
                 lp);
    }
    {
      const TpcKernel& k_tkg = cache.load_aot("moe/moe_router_topk_group_t1_f32");
      const bool has_bias = has_addr(correction_bias);
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {
          SrfArg(cfg.top_k),
          SrfArg(static_cast<uint32_t>(cfg.scoring_mode)),
          SrfArg(cfg.renormalize ? 1u : 0u),
          SrfArg(has_bias ? 1u : 0u),
          SrfArg::f32(cfg.routed_scale),
          SrfArg(cfg.local_begin),
          SrfArg(plan.local_experts),
      };
      const TensorDesc bias_desc = has_bias
          ? TensorDesc::read(correction_bias, DType::FP32, {cfg.num_experts, 1u})
          : TensorDesc::read(ws_logits, DType::FP32, {1u, 1u});
      stream.tpc(k_tkg,
                 {TensorDesc::read(ws_logits, DType::FP32, {cfg.num_experts, 1u}),
                  bias_desc,
                  TensorDesc::write(ws_topk_w, DType::FP32, {cfg.top_k, 1u}),
                  TensorDesc::write(ws_topk_ids, DType::INT32, {cfg.top_k, 1u}),
                  TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::write(ws_pair_map, DType::INT32, {cfg.top_k, 1u})},
                 lp);
    }
    run_moe_routed_experts_in_ws(stream, cache, plan, ws.cold, x_bf16,
                                 ws_topk_ids, ws_topk_w, w13, w13_scale, w2, w2_scale,
                                 residual, res_mode, out,
                                 /*emit_x_cast=*/false, /*emit_group=*/false);
    return;
  }

  // 1. Router GEMM (2xMME): logits = x @ w_router^T [T, E] FP32
  {
    GemmParams gp{};
    gp.addr_a = x_bf16;
    gp.addr_b = w_router_bf16;
    gp.addr_c = ws_logits;
    gp.M = cfg.num_tokens;
    gp.N = cfg.num_experts;
    gp.K = cfg.hidden_dim;
    gp.dtype_in = DType::BF16;
    gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    stream.gemm(gp);
  }

  // 2. Overlap x staging into SRAM on 24xTPC concurrently with Router GEMM!
  //    - VpuStreaming (BF16/BlockFP8): cast BF16 -> FP32
  //    - MXFP4 (VpuStreaming & HybridMme) and BlockFP8 HybridMme: quantize BF16 -> FP8_143 + scale ONCE!
  const bool quant_x_fp8 =
      is_mxfp4 || (cfg.quant_mode == MoeQuantMode::BlockFP8_128 &&
                   plan.resolved_mode == MoeExecMode::HybridMme);
  if (quant_x_fp8) {
    const AddrRef ws_x_fp8 = ws.cold + static_cast<int64_t>(
        plan.resolved_mode == MoeExecMode::HybridMme ? lay.mme_x_fp8_off : lay.x_buf_off);
    quant_bf16_to_fp8_ws_internal(stream, cache, x_bf16, ws_x_fp8, ws_x_scale,
                                  cfg.num_tokens, cfg.hidden_dim);
    if (is_mxfp4 && plan.resolved_mode == MoeExecMode::HybridMme) {
      // Overlap MXFP4 scale pre-scan with MME Router GEMM (~0 us exposed cost!).
      const AddrRef ws_mx4_flags13 = ws.hot + static_cast<int64_t>(lay.mme_mx4_flags13_off);
      const AddrRef ws_mx4_flags2  = ws.hot + static_cast<int64_t>(lay.mme_mx4_flags2_off);
      const AddrRef ws_mx4_ce13    = ws.hot + static_cast<int64_t>(lay.mme_mx4_ce13_off);
      const AddrRef ws_mx4_ce2     = ws.hot + static_cast<int64_t>(lay.mme_mx4_ce2_off);
      scan_mxfp4_scales_internal(stream, cache, w13_scale, w2_scale,
                                 ws_mx4_flags13, ws_mx4_flags2,
                                 ws_mx4_ce13, ws_mx4_ce2,
                                 cfg.hidden_dim, cfg.inter_dim, plan.local_experts);
    }
  } else if (plan.resolved_mode == MoeExecMode::VpuStreaming) {
    cast_bf16_to_f32_internal(stream, cache, x_bf16, ws_x_buf, cfg.num_tokens, cfg.hidden_dim);
  }

  // 3. Router Top-K on 24xTPC (0-LUT) -> topk_weights, topk_ids in workspace
  moe_router_topk(stream, cache, ws_logits, correction_bias, ws_topk_w, ws_topk_ids,
                  cfg.num_tokens, cfg.num_experts, cfg.top_k,
                  cfg.scoring_mode, cfg.renormalize, cfg.routed_scale, DType::FP32);

  // 4. Routed experts + fused residual writeback -> out [T, H] (no extra residual_add kernel!)
  if (plan.resolved_mode == MoeExecMode::HybridMme) {
    run_moe_hybrid_mme_in_ws(stream, cache, plan, ws.cold, ws.hot, ws.pred_lines, x_bf16,
                             ws_topk_ids, ws_topk_w, w13, w13_scale, w2, w2_scale,
                             residual, res_mode, out,
                             /*emit_x_quant=*/false, /*emit_mx4_scan=*/false);
  } else {
    run_moe_routed_experts_in_ws(stream, cache, plan, ws.cold, x_bf16,
                                 ws_topk_ids, ws_topk_w, w13, w13_scale, w2, w2_scale,
                                 residual, res_mode, out, /*emit_x_cast=*/false);
  }
  });
}

void moe_ep_dispatch_plan(Stream& stream, KernelCache& cache,
                          AddrRef topk_ids,
                          AddrRef send_meta,
                          AddrRef tok_rank_slot,
                          uint32_t num_tokens, uint32_t top_k,
                          uint32_t num_experts, uint32_t ep_size) {
  if (num_tokens > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("moe_ep_dispatch_plan: num_tokens exceeds INT32_MAX");
  }
  if (top_k == 0u || top_k > 64u) {
    throw std::invalid_argument("moe_ep_dispatch_plan: top_k must be in [1, 64]");
  }
  if (ep_size == 0u || ep_size > 64u) {
    throw std::invalid_argument("moe_ep_dispatch_plan: ep_size must be in [1, 64]");
  }
  if (num_experts == 0u || num_experts > 2048u || (num_experts % ep_size) != 0u) {
    throw std::invalid_argument(
        "moe_ep_dispatch_plan: num_experts must be in [1, 2048] and divisible by ep_size");
  }
  if (!has_addr(send_meta)) {
    throw std::invalid_argument("moe_ep_dispatch_plan: null send_meta");
  }
  if (num_tokens > 0u && (!has_addr(topk_ids) || !has_addr(tok_rank_slot))) {
    throw std::invalid_argument("moe_ep_dispatch_plan: null topk_ids or tok_rank_slot");
  }

  const uint32_t local_experts = num_experts / ep_size;
  const uint32_t recip_q20 = ((1u << 20) + local_experts - 1u) / local_experts;
  const TpcKernel& kern = cache.load_aot("moe/moe_ep_dispatch_plan_i32");
  TpcLaunchParams lp{};
  lp.grid = {1u, 1u, 1u, 1u, 1u};
  lp.box = {1u, 1u, 1u, 1u, 1u};
  lp.srfs = {
      SrfArg(num_tokens),
      SrfArg(num_experts),
      SrfArg(ep_size),
      SrfArg(local_experts),
      SrfArg(recip_q20),
  };
  const TensorDesc ids_desc = (num_tokens > 0u)
      ? TensorDesc::read(topk_ids, DType::INT32, {top_k, num_tokens})
      : TensorDesc::read(send_meta, DType::INT32, {top_k, 1u}).with_accessed_bytes(0ull);
  const TensorDesc slot_desc = (num_tokens > 0u)
      ? TensorDesc::write(tok_rank_slot, DType::INT32, {ep_size, num_tokens})
      : TensorDesc::write(send_meta, DType::INT32, {ep_size, 1u}).with_accessed_bytes(0ull);
  stream.tpc(kern,
             {ids_desc,
              TensorDesc::write(send_meta, DType::INT32, {ep_size, 3u}),
              slot_desc},
             lp);
}

void moe_ep_dispatch_pack(Stream& stream, KernelCache& cache,
                          AddrRef x_bf16,
                          AddrRef topk_ids, AddrRef topk_weights,
                          AddrRef send_meta, AddrRef tok_rank_slot,
                          AddrRef packed_x, AddrRef packed_ids, AddrRef packed_weights,
                          uint32_t num_tokens, uint32_t hidden_dim, uint32_t top_k,
                          uint32_t total_sent, uint32_t num_experts, uint32_t ep_size) {
  check_tpc_dim_i32(hidden_dim, "moe_ep_dispatch_pack", "hidden_dim");
  if (num_tokens > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
      total_sent > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("moe_ep_dispatch_pack: token count exceeds INT32_MAX");
  }
  if (top_k == 0u || top_k > 64u) {
    throw std::invalid_argument("moe_ep_dispatch_pack: top_k must be in [1, 64]");
  }
  if (ep_size == 0u || ep_size > 64u) {
    throw std::invalid_argument("moe_ep_dispatch_pack: ep_size must be in [1, 64]");
  }
  if (num_experts == 0u || num_experts > 2048u || (num_experts % ep_size) != 0u) {
    throw std::invalid_argument(
        "moe_ep_dispatch_pack: num_experts must be in [1, 2048] and divisible by ep_size");
  }
  if (num_tokens == 0u || total_sent == 0u) {
    return;
  }
  if (!has_addr(x_bf16) || !has_addr(topk_ids) || !has_addr(topk_weights) ||
      !has_addr(send_meta) || !has_addr(tok_rank_slot) ||
      !has_addr(packed_x) || !has_addr(packed_ids) || !has_addr(packed_weights)) {
    throw std::invalid_argument("moe_ep_dispatch_pack: null device address");
  }

  const uint32_t local_experts = num_experts / ep_size;
  const TpcKernel& kern = cache.load_aot("moe/moe_ep_dispatch_pack_bf16");
  TpcLaunchParams lp = make_row_launch(num_tokens);
  lp.srfs = {
      SrfArg(ep_size),
      SrfArg(local_experts),
  };
  stream.tpc(kern,
             {TensorDesc::read(x_bf16, DType::BF16, {hidden_dim, num_tokens})
                  .with_dynamic_unknown_bytes(),
              TensorDesc::read(topk_ids, DType::INT32, {top_k, num_tokens}),
              TensorDesc::read(topk_weights, DType::FP32, {top_k, num_tokens}),
              TensorDesc::read(send_meta, DType::INT32, {ep_size, 3u}),
              TensorDesc::read(tok_rank_slot, DType::INT32, {ep_size, num_tokens}),
              TensorDesc::write(packed_x, DType::BF16, {hidden_dim, total_sent}),
              TensorDesc::write(packed_ids, DType::INT32, {top_k, total_sent}),
              TensorDesc::write(packed_weights, DType::FP32, {top_k, total_sent})},
             lp);
}

void moe_ep_combine_unpack(Stream& stream, KernelCache& cache,
                           AddrRef sent_out,
                           AddrRef send_meta, AddrRef tok_rank_slot,
                           AddrRef out_bf16,
                           uint32_t num_tokens, uint32_t hidden_dim,
                           uint32_t total_sent, uint32_t ep_size) {
  check_tpc_dim_i32(hidden_dim, "moe_ep_combine_unpack", "hidden_dim");
  if (num_tokens > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
      total_sent > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("moe_ep_combine_unpack: token count exceeds INT32_MAX");
  }
  if (ep_size == 0u || ep_size > 64u) {
    throw std::invalid_argument("moe_ep_combine_unpack: ep_size must be in [1, 64]");
  }
  if (num_tokens == 0u) {
    return;
  }
  if (!has_addr(send_meta) || !has_addr(tok_rank_slot) || !has_addr(out_bf16)) {
    throw std::invalid_argument("moe_ep_combine_unpack: null device address");
  }
  if (total_sent > 0u && !has_addr(sent_out)) {
    throw std::invalid_argument("moe_ep_combine_unpack: null sent_out");
  }

  const uint32_t n_hb = div_ceil(hidden_dim, 256u);
  const uint32_t hb_per_tile = (num_tokens >= kNumTpcCores) ? n_hb : 1u;
  const uint32_t n_hb_tiles = div_ceil(n_hb, hb_per_tile);
  const TpcKernel& kern = cache.load_aot("moe/moe_ep_combine_unpack_bf16");
  TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, num_tokens);
  lp.srfs = {
      SrfArg(hb_per_tile),
      SrfArg(ep_size),
  };
  const TensorDesc sent_desc = (total_sent > 0u)
      ? TensorDesc::read(sent_out, DType::BF16, {hidden_dim, total_sent})
      : TensorDesc::read(out_bf16, DType::BF16, {hidden_dim, 1u}).with_accessed_bytes(0ull);
  stream.tpc(kern,
             {sent_desc,
              TensorDesc::read(send_meta, DType::INT32, {ep_size, 3u}),
              TensorDesc::read(tok_rank_slot, DType::INT32, {ep_size, num_tokens}),
              TensorDesc::write(out_bf16, DType::BF16, {hidden_dim, num_tokens})},
             lp);
}

}  // namespace gaudirt::ops
