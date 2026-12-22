// SPDX-License-Identifier: Apache-2.0
#include "graph_vliw_fusion.hpp"

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include "gaudirt/tpc_elf.hpp"
#include "ops_internal.hpp"

namespace gaudirt::ops {

using detail::div_ceil;
using detail::kNumTpcCores;
using detail::make_2d_tile_launch;
using detail::make_row_launch;
using detail::output_cacheline_row_mult;

namespace {

// Build 24-core TpcLaunchParams matching launch_pointwise / launch_row_reduce exactly,
// excluding 1D per-row scalar outputs (`is_row_scalar`) from cacheline row-multiplicity
// so BS <= 128 never throttles to 1-2 cores (Pitfall #22).
TpcLaunchParams make_fused_launch_params(const FusedTpcClusterPlan& plan) {
  std::vector<TensorDesc> out_2d_descs;
  const uint32_t nin = plan.spec.num_inputs;
  const uint32_t nout = plan.spec.num_outputs;
  out_2d_descs.reserve(nout);
  for (uint32_t oi = 0u; oi < nout; ++oi) {
    if (plan.spec.output_params[oi].is_row_scalar) continue;
    out_2d_descs.push_back(plan.tensors[nin + oi]);
  }
  const uint32_t row_mult = output_cacheline_row_mult(out_2d_descs);
  bool any_1b_out = false;
  bool all_256b_base_aligned = true;
  for (const auto& t : out_2d_descs) {
    if (dtype_size(t.dtype) == 1u) any_1b_out = true;
    if (t.addr.is_patched() || (t.addr.addr & 255ull) != 0ull) {
      all_256b_base_aligned = false;
    }
  }

  TpcLaunchParams lp{};
  if (plan.spec.kind == CodegenKind::Pointwise) {
    const uint32_t col_blocks = div_ceil(plan.cols, 128u);
    if (row_mult == 1u && all_256b_base_aligned && !any_1b_out) {
      lp = make_2d_tile_launch(col_blocks, plan.rows);
    } else if (row_mult == 1u && all_256b_base_aligned && any_1b_out &&
               (col_blocks % 2u) == 0u) {
      // 1-byte outputs write 128B per col_block -> pair into 2-block (256B) units so
      // adjacent cores never split a 256B cacheline.
      const auto tlp = make_2d_tile_launch(col_blocks / 2u, plan.rows);
      lp.grid = {col_blocks, plan.rows, 1u, 1u, 1u};
      lp.box = {tlp.box[0] * 2u, tlp.box[1], 1u, 1u, 1u};
      // make_2d_tile_launch only enables two-box balancing on dim1 (never dim0),
      // so dim0 stays an even number of 128B blocks (256B-aligned per core).
      lp.enable_two_boxes = tlp.enable_two_boxes;
      lp.two_box_dim = tlp.two_box_dim;
      lp.two_box_tpc_idx = tlp.two_box_tpc_idx;
    } else if (!all_256b_base_aligned && row_mult == 1u) {
      // Unaligned base address: keep full rows intact (1 core if rows == 1, or single core if row bytes < 256).
      lp.grid = {col_blocks, plan.rows, 1u, 1u, 1u};
      lp.box = {col_blocks, plan.rows, 1u, 1u, 1u};
    } else {
      const uint32_t raw_box_r = std::max(1u, div_ceil(plan.rows, kNumTpcCores));
      const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
      lp.grid = {col_blocks, plan.rows, 1u, 1u, 1u};
      lp.box = {col_blocks, box_r, 1u, 1u, 1u};
    }
  } else {
    if (!all_256b_base_aligned && row_mult != 1u) {
      lp.grid = {plan.rows, 1u, 1u, 1u, 1u};
      lp.box = {plan.rows, 1u, 1u, 1u, 1u};
    } else if (row_mult == 1u) {
      lp = make_row_launch(plan.rows);
    } else {
      const uint32_t raw_box_r = std::max(1u, div_ceil(plan.rows, kNumTpcCores));
      const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
      lp.grid = {plan.rows, 1u, 1u, 1u, 1u};
      lp.box = {box_r, 1u, 1u, 1u, 1u};
    }
  }
  lp.srfs = plan.srfs;
  lp.small_vlm = plan.small_vlm;
  lp.invalidate_caches = plan.invalidate_caches;
  return lp;
}

// Pure-host memoization for deterministic `compile_codegen_vliw(spec)`.
// Holds ONLY immutable machine-code bytes (zero Device / Stream / hardware handles),
// eliminating redundant host VLIW compilation across segments and graph buckets while
// L0 `Device::Impl::load_or_get_tpc_code()` deduplicates device SRAM residency & PCs.
std::shared_ptr<const std::vector<uint8_t>> compile_or_get_fused_vliw_text(
    const CodegenKernelSpec& spec) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::shared_ptr<const std::vector<uint8_t>>> cache;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(spec.canonical_hash);
    if (it != cache.end()) return it->second;
  }
  std::vector<uint8_t> text = compile_codegen_vliw(spec);
  if (text.empty()) return {};
  auto shared = std::make_shared<const std::vector<uint8_t>>(std::move(text));
  std::lock_guard<std::mutex> lk(mu);
  auto [it, inserted] = cache.emplace(spec.canonical_hash, shared);
  return it->second;
}

// L1 Graph TPC Fusion pass registered into L0 Graph::compile().
// Host VLIW compilation is memoized purely by `canonical_hash` (stateless host bytes),
// while L0 `Device` content-addresses resident SRAM `.text` across all segments and graphs.
std::vector<gaudirt::graph_pass::GraphTpcFusionReplacement> run_graph_tpc_fusion_pass(
    const Device& dev,
    const std::vector<gaudirt::graph_pass::GraphTpcFusionOp>& seg_tpc_ops,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals) {
  std::unordered_map<std::string, std::shared_ptr<const std::vector<uint8_t>>> seg_text_cache;
  auto vliw_validator = [&](const CodegenKernelSpec& spec) -> bool {
    if (spec.num_srfs > 20u) return false;
    if (seg_text_cache.count(spec.canonical_hash)) return true;
    try {
      auto text = compile_or_get_fused_vliw_text(spec);
      if (!text || text->empty()) return false;
      seg_text_cache.emplace(spec.canonical_hash, std::move(text));
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };

  auto plans = plan_graph_tpc_fusions(seg_tpc_ops, all_graph_ops, ephemerals, vliw_validator);
  if (plans.empty()) return {};

  std::unordered_map<std::string, std::shared_ptr<TpcKernel>> loaded_kernels;
  std::vector<gaudirt::graph_pass::GraphTpcFusionReplacement> reps;
  reps.reserve(plans.size());

  for (auto& plan : plans) {
    auto tit = seg_text_cache.find(plan.spec.canonical_hash);
    if (tit == seg_text_cache.end()) {
      try {
        auto text = compile_or_get_fused_vliw_text(plan.spec);
        if (!text || text->empty()) continue;
        tit = seg_text_cache.emplace(plan.spec.canonical_hash, std::move(text)).first;
      } catch (const std::exception&) {
        continue;
      }
    }

    auto kit = loaded_kernels.find(plan.spec.canonical_hash);
    if (kit == loaded_kernels.end()) {
      auto k = std::make_shared<TpcKernel>(
          TpcKernel::load_raw_text(dev, tit->second->data(), tit->second->size(), plan.small_vlm));
      kit = loaded_kernels.emplace(plan.spec.canonical_hash, std::move(k)).first;
    }

    gaudirt::graph_pass::GraphTpcFusionReplacement rep{};
    rep.launch_params = make_fused_launch_params(plan);
    rep.member_tpc_indices = std::move(plan.member_tpc_indices);
    rep.anchor_op_index = plan.anchor_op_index;
    rep.kernel = kit->second;
    rep.tensors = std::move(plan.tensors);
    reps.push_back(std::move(rep));
  }
  return reps;
}

struct GraphTpcFusionPassRegistrar {
  GraphTpcFusionPassRegistrar() noexcept {
    gaudirt::graph_pass::register_graph_tpc_fusion_pass(&run_graph_tpc_fusion_pass);
  }
};

// Auto-registers L1 VLIW fusion into L0 Graph::compile() whenever libgaudirt_ops is loaded.
const GraphTpcFusionPassRegistrar g_graph_tpc_fusion_pass_registrar{};

}  // namespace

}  // namespace gaudirt::ops
