// SPDX-License-Identifier: Apache-2.0
#include "experts.hpp"

#include "../graph_builder.hpp"
#include <perf_lib_layer_params.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace gaudirt::generic {

void emit_gather_rows(SynapseGraphBuilder& builder, const GatherRowsShape& shape,
                      synTensor table, synTensor indices, synTensor output) {
  if (!shape.experts || shape.experts > INT_MAX || !shape.row_bytes ||
      shape.row_bytes > INT_MAX || shape.row_bytes % 256 ||
      !shape.slots || shape.slots > INT_MAX)
    throw std::invalid_argument("gather rows: invalid static shape");
  builder.node(NodeSpec{shape.fp32 ? "gk_gather_rows_f32_v1" : "gk_gather_rows_u8_v1",
                        {table, indices}, {output}, std::monostate{}});
}

void emit_expert_scale(SynapseGraphBuilder& builder, const ExpertScaleShape& shape,
                       synTensor input, synTensor row_scales, synTensor column_scales,
                       synTensor output) {
  if (!shape.tokens || shape.tokens > INT_MAX || !shape.columns || shape.columns > INT_MAX - 128 ||
      shape.columns % 128 || !shape.groups || shape.groups > INT_MAX ||
      (!shape.grouped && (shape.groups != 1 || shape.per_pair_rows)))
    throw std::invalid_argument("expert scale: invalid static shape");
  builder.node(NodeSpec{"gk_scale_rows_cols_bf16_v1",
                        {input, row_scales, column_scales},
                        {output},
                        std::monostate{}});
}

void emit_routed_experts(SynapseGraphBuilder& b, const RoutedExpertsShape& s,
                         synTensor x_bf16, synTensor topk_ids, synTensor topk_weights,
                         const RoutedExpertTables& t, synTensor y_out) {
  if (!s.tokens || s.tokens > INT_MAX ||
      !s.hidden || s.hidden > 16384 || (s.hidden % 32) != 0 ||
      !s.inter || s.inter > 16384 || (s.inter % 32) != 0 ||
      !s.top_k || s.top_k > 64 ||
      !s.local_count || s.local_count > 4096 ||
      s.local_begin > static_cast<uint64_t>(INT_MAX) ||
      s.act_mode < 0 || s.act_mode > 4 ||
      !std::isfinite(s.clamp_limit) || s.clamp_limit < 0.0f ||
      !x_bf16 || !topk_ids || !topk_weights ||
      !t.up_weight || !t.up_scale || !t.down_weight || !t.down_scale || !t.lut || !y_out) {
    throw std::invalid_argument("routed experts: invalid static shape or missing tensor");
  }

  const uint64_t T = s.tokens;
  const uint64_t H = s.hidden;
  const uint64_t I = s.inter;
  const uint64_t K = s.top_k;
  const uint64_t E = s.local_count;
  const uint64_t N13 = 2ULL * I;

  if (!s.use_mme_3d) {
    const uint64_t max_pairs = K * T;
    const uint64_t max_groups = max_pairs;
    const uint64_t scratch_len = E + 3ULL * max_pairs;
    const uint64_t i_pad = ((I + 63ULL) / 64ULL) * 64ULL;
    const uint64_t h_pad = ((H + 63ULL) / 64ULL) * 64ULL;
    const uint64_t pair_rows = max_pairs;

    auto scratch = b.tensor(syn_type_int32, {scratch_len}, -1);
    auto group_meta = b.tensor(syn_type_int32, {64, max_groups}, -1);
    auto pair_map = b.tensor(syn_type_int32, {K, T}, -1);
    auto inter_act = b.tensor(syn_type_bf16, {i_pad, pair_rows}, -1);
    auto pair_out = b.tensor(syn_type_float, {h_pad, pair_rows}, -1);

    // max_cnt=4 matches the zero-spill register-only 256-col pipelined TPC kernel
    // and maximizes 24-core load balance without VLM spills.
    struct GroupParams {
      int32_t local_begin;
      int32_t local_experts;
      int32_t max_cnt;
    } gp{static_cast<int32_t>(s.local_begin), static_cast<int32_t>(E), 4};
    b.node(NodeSpec{"gk_moe_group_pairs_i32_v1",
                    {topk_ids},
                    {scratch, group_meta, pair_map},
                    pack_node_params(gp)});

    struct UpParams {
      int32_t act_mode;
      float clamp_limit;
      int32_t pre_weight;
    } up{s.act_mode, s.clamp_limit, s.pre_weight ? 1 : 0};
    b.node(NodeSpec{"gk_moe_stream_up_act_mxfp4_lut_v1",
                    {x_bf16, t.up_weight, t.up_scale, t.lut, group_meta, topk_weights},
                    {inter_act},
                    pack_node_params(up)});

    struct DownParams {
      int32_t valid_inter;
      int32_t pre_weight;
    } dp{static_cast<int32_t>(I), s.pre_weight ? 1 : 0};
    b.node(NodeSpec{"gk_moe_stream_down_acc_mxfp4_lut_v1",
                    {inter_act, t.down_weight, t.down_scale, t.lut, group_meta, topk_weights},
                    {pair_out},
                    pack_node_params(dp)});

    b.node(NodeSpec{s.out_f32 ? "gk_moe_group_acc_f32_v1" : "gk_moe_group_acc_bf16_v1",
                    {pair_out, pair_map},
                    {y_out},
                    std::monostate{}});
    return;
  }

  // High-batch unified bit-exact lossless MXFP4 -> 1-byte IEEE-FP8 3D SRAM-MME path
  // over the exact same canonical packed MXFP4 tables.
  if (H < 128 || (H % 128) != 0 || I < 64 || (I % 64) != 0) {
    throw std::invalid_argument(
        "routed experts: FP8 3D SRAM-MME requires hidden%128==0 and inter%64==0");
  }
  const uint64_t p_cap = s.p_cap ? s.p_cap : select_mxfp4_p_cap(T);
  if (p_cap < 64ULL || (p_cap & (p_cap - 1ULL)) != 0ULL) {
    throw std::invalid_argument("routed experts: p_cap must be a power-of-2 >= 64");
  }
  const uint64_t max_pairs = std::min<uint64_t>(K, E) * T;
  const uint64_t active_max = std::min<uint64_t>(E, max_pairs);
  const uint64_t n_tiles = std::max<uint64_t>(1ULL, active_max + ((max_pairs - active_max) / p_cap));
  const uint64_t nt_pad64 = ((n_tiles + 63ULL) / 64ULL) * 64ULL;
  const uint64_t num_stripes = std::min<uint64_t>(24ULL, std::max<uint64_t>(1ULL, (T + 63ULL) / 64ULL));
  const uint64_t e_pad64 = ((E + 1ULL + 63ULL) / 64ULL) * 64ULL;
  const uint64_t total_mme = n_tiles * p_cap;

  synTensor ce13 = t.up_col_exp;
  if (!ce13) {
    ce13 = b.tensor(syn_type_uint8, {N13, E}, -1);
    b.node(NodeSpec{"gk_mxfp4_col_exp_u8_v1", {t.up_scale}, {ce13}, std::monostate{}});
  }
  synTensor ce2 = t.down_col_exp;
  if (!ce2) {
    ce2 = b.tensor(syn_type_uint8, {H, E}, -1);
    b.node(NodeSpec{"gk_mxfp4_col_exp_u8_v1", {t.down_scale}, {ce2}, std::monostate{}});
  }

  auto x_fp8 = b.tensor(syn_type_fp8_143, {H, T}, -1);
  auto x_row_scale = b.tensor(syn_type_float, {64, T}, -1);
  b.node(NodeSpec{"gk_fp8_row_quant_bf16_v1", {x_bf16}, {x_fp8, x_row_scale}, std::monostate{}});

  auto stripe_counts = b.tensor(syn_type_int32, {e_pad64, num_stripes}, -1);
  auto expert_tile_base = b.tensor(syn_type_int32, {e_pad64}, -1);
  auto tile_experts = b.tensor(syn_type_int32, {nt_pad64}, -1);
  auto pack_idx = b.tensor(syn_type_int32, {total_mme}, -1);
  auto src_rows = b.tensor(syn_type_int32, {K, T}, -1);

  struct StripeParams { int32_t lb, le, ns; } spp{static_cast<int32_t>(s.local_begin), static_cast<int32_t>(E), static_cast<int32_t>(num_stripes)};
  struct PlanParams { int32_t le, pc, ns, nt; } tpp{static_cast<int32_t>(E), static_cast<int32_t>(p_cap), static_cast<int32_t>(num_stripes), static_cast<int32_t>(n_tiles)};
  struct TableParams { int32_t lb, le, pc, ns, nt; } mtp{static_cast<int32_t>(s.local_begin), static_cast<int32_t>(E), static_cast<int32_t>(p_cap), static_cast<int32_t>(num_stripes), static_cast<int32_t>(n_tiles)};

  b.node(NodeSpec{"gk_moe_stripe_prepare_i32_v1", {topk_ids}, {stripe_counts}, pack_node_params(spp)});
  b.node(NodeSpec{"gk_moe_tile_plan_i32_v1", {stripe_counts}, {expert_tile_base, tile_experts}, pack_node_params(tpp)});
  b.node(NodeSpec{"gk_moe_build_tables_i32_v1", {topk_ids, stripe_counts, expert_tile_base}, {pack_idx, src_rows}, pack_node_params(mtp)});

  ns_GatherKernel::ParamsV2 gather{};
  gather.axis = 1;
  gather.batchDims = 0;
  auto x_2d = b.tensor(syn_type_fp8_143, {H, total_mme}, -1);
  auto x_3d = b.tensor(syn_type_fp8_143, {H, p_cap, n_tiles}, -1);
  b.node(NodeSpec{"gather_fwd_hf8", {x_fp8, pack_idx}, {x_2d}, gather});
  b.node(NodeSpec{"reshape", {x_2d}, {x_3d}, std::monostate{}});

  // Keep each 3D FP8 dequant tensor strictly below Synapse's ~4 GiB
  // MantaRayBundlizer SRAM-slicing cliff so every chunk stays 100% in 48 MiB
  // on-chip SRAM with zero multi-GiB HBM spills (1B/elem fits ~124 tiles/chunk).
  const uint64_t bytes_per_tile = std::max(N13 * H, H * I);
  const uint64_t max_chunk_tiles =
      std::max<uint64_t>(1ULL, (2800ULL << 20) / std::max<uint64_t>(bytes_per_tile, 1ULL));
  const uint64_t num_chunks = (n_tiles + max_chunk_tiles - 1ULL) / max_chunk_tiles;

  std::vector<synTensor> x_chunks;
  x_chunks.reserve(num_chunks);
  if (num_chunks == 1) {
    x_chunks.push_back(x_3d);
  } else {
    for (uint64_t c = 0; c < num_chunks; ++c) {
      const uint64_t eb = std::min(max_chunk_tiles, n_tiles - c * max_chunk_tiles);
      x_chunks.push_back(b.tensor(syn_type_fp8_143, {H, p_cap, eb}, -1));
    }
    b.node(NodeSpec{"split", {x_3d}, x_chunks, synSplitParams{2}});
  }

  struct DequantParams { int32_t offset, tag; };
  struct ScaleActQuantParams {
    int32_t act_mode;
    float clamp_limit;
    int32_t p_cap;
    int32_t tile_offset;
  };
  std::vector<synTensor> mo_chunks;
  std::vector<synTensor> act_rs_chunks;
  mo_chunks.reserve(num_chunks);
  act_rs_chunks.reserve(num_chunks);
  for (uint64_t c = 0; c < num_chunks; ++c) {
    const uint64_t off = c * max_chunk_tiles;
    const uint64_t eb = std::min(max_chunk_tiles, n_tiles - off);
    const uint64_t chunk_mme = eb * p_cap;

    auto w13_fp8 = b.tensor(syn_type_fp8_143, {N13, H, eb}, -1);
    b.node(NodeSpec{"gk_mxfp4_dequant_3d_lut_fp8_v1",
                    {t.up_weight, t.up_scale, t.lut, tile_experts, ce13},
                    {w13_fp8},
                    pack_node_params(DequantParams{static_cast<int32_t>(off),
                                                   static_cast<int32_t>(1 + 2 * c)})});
    auto h13_3d = b.tensor(syn_type_bf16, {N13, p_cap, eb}, -1);
    auto h13_2d = b.tensor(syn_type_bf16, {N13, chunk_mme}, -1);
    b.node(NodeSpec{"batch_gemm", {x_chunks[c], w13_fp8}, {h13_3d}, synGEMMParams{false, false}});
    b.node(NodeSpec{"reshape", {h13_3d}, {h13_2d}, std::monostate{}});

    auto act_2d = b.tensor(syn_type_fp8_143, {I, chunk_mme}, -1);
    auto act_rs = b.tensor(syn_type_float, {64, chunk_mme}, -1);
    auto act_3d = b.tensor(syn_type_fp8_143, {I, p_cap, eb}, -1);
    b.node(NodeSpec{"gk_moe_scale_act_quant_fp8_v1",
                    {h13_2d, x_row_scale, pack_idx, ce13, tile_experts, stripe_counts,
                     expert_tile_base},
                    {act_2d, act_rs},
                    pack_node_params(ScaleActQuantParams{s.act_mode, s.clamp_limit,
                                                         static_cast<int32_t>(p_cap),
                                                         static_cast<int32_t>(off)})});
    act_rs_chunks.push_back(act_rs);
    b.node(NodeSpec{"reshape", {act_2d}, {act_3d}, std::monostate{}});

    auto w2_fp8 = b.tensor(syn_type_fp8_143, {H, I, eb}, -1);
    b.node(NodeSpec{"gk_mxfp4_dequant_3d_lut_fp8_v1",
                    {t.down_weight, t.down_scale, t.lut, tile_experts, ce2},
                    {w2_fp8},
                    pack_node_params(DequantParams{static_cast<int32_t>(off),
                                                   static_cast<int32_t>(2 + 2 * c)})});
    auto mo_3d = b.tensor(syn_type_bf16, {H, p_cap, eb}, -1);
    b.node(NodeSpec{"batch_gemm", {act_3d, w2_fp8}, {mo_3d}, synGEMMParams{false, false}});
    mo_chunks.push_back(mo_3d);
  }

  synTensor mo_3d_all = mo_chunks[0];
  synTensor act_rs_all = act_rs_chunks[0];
  if (num_chunks > 1) {
    mo_3d_all = b.tensor(syn_type_bf16, {H, p_cap, n_tiles}, -1);
    act_rs_all = b.tensor(syn_type_float, {64, total_mme}, -1);
    b.node(NodeSpec{"concat", mo_chunks, {mo_3d_all}, synConcatenateParams{2}});
    b.node(NodeSpec{"concat", act_rs_chunks, {act_rs_all}, synConcatenateParams{1}});
  }
  auto mo_2d = b.tensor(syn_type_bf16, {H, total_mme}, -1);
  b.node(NodeSpec{"reshape", {mo_3d_all}, {mo_2d}, std::monostate{}});
  struct FinalAccParams {
    int32_t total_mme;
    int32_t p_cap;
  } fa{static_cast<int32_t>(total_mme), static_cast<int32_t>(p_cap)};
  b.node(NodeSpec{s.out_f32 ? "gk_moe_final_acc_scaled_f32_v1" : "gk_moe_final_acc_scaled_bf16_v1",
                  {mo_2d, act_rs_all, ce2, tile_experts, src_rows, topk_weights},
                  {y_out},
                  pack_node_params(fa)});
}

}  // namespace gaudirt::generic
