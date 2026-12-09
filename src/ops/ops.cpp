// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "moe_residual.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gaudirt::ops {

namespace {

constexpr uint32_t kNumTpcCores = 24u;
constexpr uint32_t kMaxTpcDimI32 =
    static_cast<uint32_t>(std::numeric_limits<int32_t>::max());

bool has_addr(const AddrRef& r) {
  return r.addr != 0ull || r.is_patched();
}

bool same_addr(const AddrRef& a, const AddrRef& b) {
  if (a.is_patched() || b.is_patched()) {
    return a.is_patched() && b.is_patched() &&
           a.graph_id == b.graph_id &&
           a.patch_id == b.patch_id &&
           a.patch_offset == b.patch_offset;
  }
  return a.addr != 0ull && a.addr == b.addr;
}

uint32_t div_ceil(uint32_t a, uint32_t b) {
  return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

void check_tpc_dim_i32(uint64_t val, const char* where, const char* dim_name) {
  if (val == 0ull || val > static_cast<uint64_t>(kMaxTpcDimI32)) {
    throw std::invalid_argument(std::string(where) + ": " + dim_name +
                                " must be in [1, INT32_MAX]");
  }
}

// Process-wide cache of prebuilt CodegenKernelSpecs so hot Eager calls never
// rebuild IR strings or re-run canonical SHA-256 hashing.
template <typename BuilderFn>
const CodegenKernelSpec& get_cached_spec(std::string_view spec_key, BuilderFn&& build_fn) {
  static std::mutex mu;
  static std::unordered_map<std::string, CodegenKernelSpec> table;
  const std::string key_str(spec_key);
  {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = table.find(key_str); it != table.end()) {
      return it->second;
    }
  }
  CodegenKernelSpec built = build_fn();
  std::lock_guard<std::mutex> lk(mu);
  auto [it, inserted] = table.emplace(key_str, std::move(built));
  return it->second;
}

TpcLaunchParams make_row_launch(uint32_t rows, uint32_t prefer_mult = 1u) {
  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  // Gaudi2 TPC ARC firmware dispatches at most 1 box per TPC core (24 boxes max).
  // Use hardware enable_two_boxes when rows > 24 and not divisible by 24 so all 24
  // TPC cores stay 100% balanced (rem cores get q+1 rows, 24-rem cores get q rows).
  if (prefer_mult == 1u && rows > kNumTpcCores && (rows % kNumTpcCores) != 0u) {
    const uint32_t q = rows / kNumTpcCores;
    const uint32_t rem = rows % kNumTpcCores;
    lp.box = {q + 1u, 1u, 1u, 1u, 1u};
    lp.enable_two_boxes = true;
    lp.two_box_dim = 0u;
    lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
    return lp;
  }
  uint32_t box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
  if (prefer_mult > 1u && rows >= prefer_mult * kNumTpcCores) {
    box_r = div_ceil(box_r, prefer_mult) * prefer_mult;
  }
  lp.box = {box_r, 1u, 1u, 1u, 1u};
  return lp;
}

TpcLaunchParams make_2d_tile_launch(uint32_t dim0, uint32_t dim1) {
  TpcLaunchParams lp{};
  lp.grid = {dim0, dim1, 1u, 1u, 1u};
  // Strictly guarantee total boxes <= 24 Gaudi2 TPC cores, with two-box balancing on dim1 > 24.
  if (dim1 >= kNumTpcCores) {
    if ((dim1 % kNumTpcCores) != 0u) {
      const uint32_t q = dim1 / kNumTpcCores;
      const uint32_t rem = dim1 % kNumTpcCores;
      lp.box = {dim0, q + 1u, 1u, 1u, 1u};
      lp.enable_two_boxes = true;
      lp.two_box_dim = 1u;
      lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
    } else {
      lp.box = {dim0, dim1 / kNumTpcCores, 1u, 1u, 1u};
    }
  } else {
    const uint32_t max_d0_boxes = std::max(1u, kNumTpcCores / dim1);
    lp.box = {std::max(1u, div_ceil(dim0, max_d0_boxes)), 1u, 1u, 1u, 1u};
  }
  return lp;
}

std::string dtype_tag(DType dt) {
  switch (dt) {
    case DType::BF16:    return "bf16";
    case DType::FP16:    return "fp16";
    case DType::FP32:    return "fp32";
    case DType::FP8_143: return "fp8_143";
    default:
      throw std::invalid_argument("Unsupported L2 ops DType");
  }
}

void accumulate_sram_attention_hw_budget(const AttentionPlan& plan,
                                         size_t& tpc_ops,
                                         size_t& mme_acts,
                                         uint32_t unit_begin = 0u,
                                         uint32_t unit_end = std::numeric_limits<uint32_t>::max()) {
  const uint32_t total_units = plan.total_work_units();
  const uint32_t u_end = std::min(unit_end, total_units);
  for (uint32_t u = unit_begin; u < u_end; ++u) {
    const auto b = plan.work_unit_budget(u);
    tpc_ops += b.tpc_ops;
    mme_acts += b.mme_acts;
  }
}

void check_capture_attention_budget(const Stream& stream,
                                    size_t need_tpc,
                                    size_t need_mme,
                                    const char* where) {
  if (!stream.is_capturing()) return;
  const size_t used_tpc = stream.captured_tpc_ops();
  const size_t used_mme = stream.captured_mme_ops();
  if (used_tpc + need_tpc > kMaxGraphTpcOps || used_mme + need_mme > kMaxGraphMmeOps) {
    std::ostringstream oss;
    oss << where << ": capture Virtual SOB budget exceeded before recording "
        << "(need tpc=" << need_tpc << ", mme_acts=" << need_mme
        << "; already captured tpc=" << used_tpc << "/" << kMaxGraphTpcOps
        << ", mme_acts=" << used_mme << "/" << kMaxGraphMmeOps
        << "); increase tile_q/tile_k (e.g. 512x512) or split across GraphExecs";
    throw std::runtime_error(oss.str());
  }
}

void run_sram_attention_core(Stream& stream, KernelCache& cache, SramArena& sram,
                             const AttentionPlan& plan,
                             AddrRef q,
                             bool is_paged,
                             AddrRef k_or_kcache,
                             AddrRef v_or_vcache,
                             AddrRef gather_indices,
                             uint32_t max_slots,
                             AddrRef out,
                             bool check_capture_budget = true,
                             uint32_t unit_begin = 0u,
                             uint32_t unit_end = std::numeric_limits<uint32_t>::max()) {
  const auto& cfg = plan.cfg;
  if (!has_addr(q) || !has_addr(k_or_kcache) || !has_addr(v_or_vcache) || !has_addr(out)) {
    throw std::invalid_argument("SRAM Attention: null device address");
  }
  const uint32_t total_units = plan.total_work_units();
  const uint32_t u_end = std::min(unit_end, total_units);
  if (unit_begin >= u_end) {
    throw std::invalid_argument("SRAM Attention: empty work unit range");
  }
  if (check_capture_budget && stream.is_capturing()) {
    size_t need_tpc = 0u, need_mme = 0u;
    accumulate_sram_attention_hw_budget(plan, need_tpc, need_mme, unit_begin, u_end);
    check_capture_attention_budget(
        stream, need_tpc, need_mme,
        is_paged ? "paged_attention_sram" : "flash_attention_sram");
  }
  if (is_paged) {
    if (!has_addr(gather_indices)) {
      throw std::invalid_argument("paged_attention_sram: null gather_indices");
    }
    if (cfg.head_dim != 64u && cfg.head_dim != 128u && cfg.head_dim != 256u) {
      throw std::invalid_argument(
          "paged_attention_sram: kv_gather_3d requires head_dim in {64, 128, 256}");
    }
    if (max_slots == 0u) {
      throw std::invalid_argument("paged_attention_sram: max_slots must be > 0");
    }
  }

  const TpcKernel& k_pack = cache.load_aot("attention/sram_pack_tile_bf16");
  const TpcKernel& k_softmax = cache.load_aot(
      cfg.softcap > 0.0f ? "attention/sram_online_softmax_softcap_bf16"
                         : "attention/sram_online_softmax_bf16");
  const TpcKernel& k_merge = cache.load_aot("attention/sram_online_merge_f32");
  const TpcKernel& k_finalize = cache.load_aot("attention/sram_online_finalize_bf16");
  const TpcKernel* k_gather = is_paged ? &cache.load_aot("attention/kv_gather_3d_bf16") : nullptr;

  const size_t sram_mark = sram.mark();
  struct SramGuard {
    SramArena& arena;
    size_t mark;
    ~SramGuard() { arena.restore(mark); }
  } guard{sram, sram_mark};

  const uint32_t d = cfg.head_dim;
  const uint32_t tk = plan.tile_k;
  const uint32_t G = plan.gqa_group_size;
  const uint32_t max_kv_g = plan.head_groups_per_pass;

  // Single source of truth: allocate ONE contiguous SRAM block from plan.sram_layout.
  const auto& lay = plan.sram_layout;
  const SramSlice sram_base = sram.alloc(lay.total_bytes, 256u);
  const AddrRef q_sram        = AddrRef(sram_base) + static_cast<int64_t>(lay.q_off);
  const AddrRef k_sram        = AddrRef(sram_base) + static_cast<int64_t>(lay.k_off);
  const AddrRef v_sram        = AddrRef(sram_base) + static_cast<int64_t>(lay.v_off);
  const AddrRef scores_sram   = AddrRef(sram_base) + static_cast<int64_t>(lay.scores_off);
  const AddrRef probs_sram    = AddrRef(sram_base) + static_cast<int64_t>(lay.probs_off);
  const AddrRef tile_pv_sram  = AddrRef(sram_base) + static_cast<int64_t>(lay.tile_pv_off);
  const AddrRef tile_max_sram = AddrRef(sram_base) + static_cast<int64_t>(lay.tile_max_off);
  const AddrRef tile_sum_sram = AddrRef(sram_base) + static_cast<int64_t>(lay.tile_sum_off);
  const AddrRef run_acc_sram  = AddrRef(sram_base) + static_cast<int64_t>(lay.run_acc_off);
  const AddrRef run_max_sram  = AddrRef(sram_base) + static_cast<int64_t>(lay.run_max_off);
  const AddrRef run_sum_sram  = AddrRef(sram_base) + static_cast<int64_t>(lay.run_sum_off);

  const bool q_is_nhd = (cfg.q_layout == KvLayout::NHD);
  const bool kv_is_nhd = (cfg.kv_layout == KvLayout::NHD);
  const bool out_is_nhd = (cfg.out_layout == KvLayout::NHD);

  const TensorDesc q_src_desc = q_is_nhd
      ? TensorDesc::read(q, DType::BF16, {d, cfg.num_q_heads, cfg.q_len})
      : TensorDesc::read(q, DType::BF16, {d, cfg.q_len, cfg.num_q_heads});
  const TensorDesc out_dst_desc = out_is_nhd
      ? TensorDesc::write(out, DType::BF16, {d, cfg.num_q_heads, cfg.q_len})
      : TensorDesc::write(out, DType::BF16, {d, cfg.q_len, cfg.num_q_heads});

  TensorDesc k_src_desc{};
  TensorDesc v_src_desc{};
  if (is_paged) {
    const uint64_t cap64 = static_cast<uint64_t>(max_slots) * cfg.num_kv_heads;
    check_tpc_dim_i32(cap64, "paged_attention_sram", "max_slots * num_kv_heads");
    const uint32_t cap = static_cast<uint32_t>(cap64);
    k_src_desc = TensorDesc::read(k_or_kcache, DType::BF16, {d, cap});
    v_src_desc = TensorDesc::read(v_or_vcache, DType::BF16, {d, cap});
  } else {
    k_src_desc = kv_is_nhd
        ? TensorDesc::read(k_or_kcache, DType::BF16, {d, cfg.num_kv_heads, cfg.kv_len})
        : TensorDesc::read(k_or_kcache, DType::BF16, {d, cfg.kv_len, cfg.num_kv_heads});
    v_src_desc = kv_is_nhd
        ? TensorDesc::read(v_or_vcache, DType::BF16, {d, cfg.num_kv_heads, cfg.kv_len})
        : TensorDesc::read(v_or_vcache, DType::BF16, {d, cfg.kv_len, cfg.num_kv_heads});
  }

  const uint32_t win_srf = (cfg.window_size > 0) ? static_cast<uint32_t>(cfg.window_size) : 0u;
  const uint32_t num_q = static_cast<uint32_t>(plan.q_tiles.size());

  for (uint32_t u = unit_begin; u < u_end; ++u) {
    const uint32_t hk_base = (u / num_q) * max_kv_g;
    const uint32_t qt = u % num_q;
    const uint32_t cur_kv_heads = std::min(max_kv_g, cfg.num_kv_heads - hk_base);
    const uint32_t cur_q_heads = cur_kv_heads * G;
    const uint32_t hq_base = hk_base * G;

    {
      const auto& qr = plan.q_tiles[qt];
      const uint32_t cur_q = qr.len;
      const auto kv_win = plan.active_kv_tile_range(qt);
      const bool multi_kv_tile = (kv_win.count() > 1u);

      // 1. Stage Q tile into 48 MiB SRAM [D, cur_q, cur_q_heads] (reused across all KV tiles).
      {
        TpcLaunchParams lp = make_2d_tile_launch(cur_q, cur_q_heads);
        lp.srfs = {
            SrfArg(qr.start),
            SrfArg(cur_q),
            SrfArg(hq_base),
            SrfArg(q_is_nhd ? 1u : 0u),
        };
        stream.tpc(k_pack,
                   {q_src_desc,
                    TensorDesc::write(q_sram, DType::BF16, {d, cur_q, cur_q_heads})},
                   lp);
      }

      for (uint32_t kt = kv_win.first; kt < kv_win.end; ++kt) {
        const auto& kr = plan.kv_tiles[kt];
        const bool is_first_tile = (kt == kv_win.first);

        // 2. Stage/Gather K_tile and V_tile into 48 MiB SRAM [D, tile_k, cur_kv_heads].
        if (is_paged) {
          const int64_t idx_byte_off =
              static_cast<int64_t>((static_cast<size_t>(kt) * cfg.num_kv_heads + hk_base) * tk) *
              static_cast<int64_t>(sizeof(int32_t));
          const TensorDesc idx_desc = TensorDesc::read(
              gather_indices + idx_byte_off, DType::INT32, {tk, cur_kv_heads});
          TpcLaunchParams lp = make_2d_tile_launch(tk / 64u, cur_kv_heads);
          stream.tpc(*k_gather,
                     {k_src_desc, idx_desc,
                      TensorDesc::write(k_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
          stream.tpc(*k_gather,
                     {v_src_desc, idx_desc,
                      TensorDesc::write(v_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
        } else {
          TpcLaunchParams lp = make_2d_tile_launch(tk, cur_kv_heads);
          lp.srfs = {
              SrfArg(kr.start),
              SrfArg(kr.len),
              SrfArg(hk_base),
              SrfArg(kv_is_nhd ? 1u : 0u),
          };
          stream.tpc(k_pack,
                     {k_src_desc,
                      TensorDesc::write(k_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
          stream.tpc(k_pack,
                     {v_src_desc,
                      TensorDesc::write(v_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
        }

        // 3. MME 3D BMM in 48 MiB SRAM: scores = Q_sram @ K_sram^T (BF16 -> FP32).
        //    GQA folds (G, cur_q) -> M = G * cur_q (contiguous per KV head in Q_sram/scores_sram)
        //    so ALL cur_kv_heads execute in ONE 3D BMM without stride_b=0 loops.
        {
          const uint32_t folded_m = G * cur_q;
          GemmParams gp{};
          gp.addr_a = q_sram;
          gp.addr_b = k_sram;
          gp.addr_c = scores_sram;
          gp.M = folded_m;
          gp.N = tk;
          gp.K = d;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::FP32;
          gp.trans_b = true;
          gp.batch = cur_kv_heads;
          gp.stride_a = static_cast<int64_t>(folded_m) * d;
          gp.stride_b = static_cast<int64_t>(tk) * d;
          gp.stride_c = static_cast<int64_t>(folded_m) * tk;
          stream.gemm(gp);
        }

        // 4. 24xTPC Online Softmax in SRAM (flat 64-row blocks -> 256B-aligned across all 24 cores).
        {
          const uint32_t total_rows = cur_q * cur_q_heads;
          TpcLaunchParams lp = make_row_launch(div_ceil(total_rows, 64u));
          lp.srfs = {
              SrfArg::f32(plan.effective_scale),
              SrfArg::f32(cfg.softcap),
              SrfArg(cfg.q_start_offset + qr.start),
              SrfArg(kr.start),
              SrfArg(kr.len),
              SrfArg(cfg.causal ? 1u : 0u),
              SrfArg(win_srf),
              SrfArg(cur_q),
          };
          stream.tpc(k_softmax,
                     {TensorDesc::read(scores_sram, DType::FP32, {tk, total_rows}),
                      TensorDesc::write(probs_sram, DType::BF16, {tk, total_rows}),
                      TensorDesc::write(tile_max_sram, DType::FP32, {1u, total_rows}),
                      TensorDesc::write(tile_sum_sram, DType::FP32, {1u, total_rows})},
                     lp);
        }

        // 5. MME 3D BMM in 48 MiB SRAM: tile_pv = probs_sram @ V_sram (BF16 -> FP32).
        //    GQA folds (G, cur_q) -> M = G * cur_q (e.g. 2048x128 -> 1w4h full dual-MME width).
        {
          const uint32_t folded_m = G * cur_q;
          GemmParams gp{};
          gp.addr_a = probs_sram;
          gp.addr_b = v_sram;
          gp.addr_c = tile_pv_sram;
          gp.M = folded_m;
          gp.N = d;
          gp.K = tk;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::FP32;
          gp.trans_b = false;
          gp.batch = cur_kv_heads;
          gp.stride_a = static_cast<int64_t>(folded_m) * tk;
          gp.stride_b = static_cast<int64_t>(tk) * d;
          gp.stride_c = static_cast<int64_t>(folded_m) * d;
          stream.gemm(gp);
        }

        // 6. 24xTPC Online Merge in SRAM (flat 64-row blocks -> 256B-aligned across all 24 cores;
        //    skipped when only 1 KV tile is active!).
        if (multi_kv_tile) {
          const uint32_t total_rows = cur_q * cur_q_heads;
          const Access run_acc_mode = is_first_tile ? Access::Write : Access::ReadWrite;
          TpcLaunchParams lp = make_row_launch(div_ceil(total_rows, 64u));
          lp.srfs = {SrfArg(is_first_tile ? 1u : 0u)};
          stream.tpc(k_merge,
                     {TensorDesc::contiguous(run_max_sram, DType::FP32, run_acc_mode, {total_rows}),
                      TensorDesc::contiguous(run_sum_sram, DType::FP32, run_acc_mode, {total_rows}),
                      TensorDesc::contiguous(run_acc_sram, DType::FP32, run_acc_mode, {d, total_rows}),
                      TensorDesc::read(tile_max_sram, DType::FP32, {total_rows}),
                      TensorDesc::read(tile_sum_sram, DType::FP32, {total_rows}),
                      TensorDesc::read(tile_pv_sram, DType::FP32, {d, total_rows})},
                     lp);
        }
      }

      // 7. 24xTPC Finalize directly from SRAM to HBM `out` in HND or NHD layout.
      {
        const AddrRef final_sum = multi_kv_tile ? run_sum_sram : tile_sum_sram;
        const AddrRef final_acc = multi_kv_tile ? run_acc_sram : tile_pv_sram;
        TpcLaunchParams lp = make_2d_tile_launch(div_ceil(cur_q, 64u), cur_q_heads);
        lp.srfs = {
            SrfArg(qr.start),
            SrfArg(hq_base),
            SrfArg(out_is_nhd ? 1u : 0u),
        };
        stream.tpc(k_finalize,
                   {TensorDesc::read(final_sum, DType::FP32, {cur_q, cur_q_heads}),
                    TensorDesc::read(final_acc, DType::FP32, {d, cur_q, cur_q_heads}),
                    out_dst_desc},
                   lp);
      }
    }
  }
}

TensorDesc binding_to_tensor_desc(const CodegenTensorBinding& b) {
  if (b.ndims == 1u) {
    return TensorDesc::contiguous(b.addr, b.dtype, b.access, {b.dims[0]});
  }
  return TensorDesc::contiguous(b.addr, b.dtype, b.access, {b.dims[0], b.dims[1]});
}

}  // namespace

// =============================================================================
// Generic Codegen Kernel Launchers
// =============================================================================
void launch_pointwise(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<AddrRef>& inputs,
    const std::vector<AddrRef>& outputs,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs) {
  if (spec.kind != CodegenKind::Pointwise) {
    throw std::invalid_argument("launch_pointwise: spec is not CodegenKind::Pointwise");
  }
  const auto bound = resolve_codegen_tensors(spec, inputs, outputs, rows, cols);
  std::vector<TensorDesc> in_descs;
  std::vector<TensorDesc> out_descs;
  in_descs.reserve(bound.inputs.size());
  out_descs.reserve(bound.outputs.size());
  for (const auto& b : bound.inputs) in_descs.push_back(binding_to_tensor_desc(b));
  for (const auto& b : bound.outputs) out_descs.push_back(binding_to_tensor_desc(b));
  launch_pointwise(stream, cache, spec, in_descs, out_descs, rows, cols, srfs);
}

void launch_row_reduce(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<AddrRef>& inputs,
    const std::vector<AddrRef>& outputs,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs) {
  if (spec.kind != CodegenKind::RowReduce) {
    throw std::invalid_argument("launch_row_reduce: spec is not CodegenKind::RowReduce");
  }
  const auto bound = resolve_codegen_tensors(spec, inputs, outputs, rows, cols);
  std::vector<TensorDesc> in_descs;
  std::vector<TensorDesc> out_descs;
  in_descs.reserve(bound.inputs.size());
  out_descs.reserve(bound.outputs.size());
  for (const auto& b : bound.inputs) in_descs.push_back(binding_to_tensor_desc(b));
  for (const auto& b : bound.outputs) out_descs.push_back(binding_to_tensor_desc(b));
  launch_row_reduce(stream, cache, spec, in_descs, out_descs, rows, srfs);
}

void launch_pointwise(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs) {
  if (spec.kind != CodegenKind::Pointwise) {
    throw std::invalid_argument("launch_pointwise: spec is not CodegenKind::Pointwise");
  }
  check_tpc_dim_i32(rows, "launch_pointwise", "rows");
  check_tpc_dim_i32(cols, "launch_pointwise", "cols");
  if (inputs.size() != spec.num_inputs || outputs.size() != spec.num_outputs ||
      srfs.size() != spec.num_srfs) {
    throw std::invalid_argument("launch_pointwise: argument count mismatch with CodegenKernelSpec");
  }

  const TpcKernel& kern = cache.compile_or_get(spec.name + "_" + spec.canonical_hash, spec.source);
  std::vector<TensorDesc> tensors;
  tensors.reserve(inputs.size() + outputs.size());
  tensors.insert(tensors.end(), inputs.begin(), inputs.end());
  tensors.insert(tensors.end(), outputs.begin(), outputs.end());

  const uint32_t col_blocks = div_ceil(cols, 128u);
  TpcLaunchParams lp = make_2d_tile_launch(col_blocks, rows);
  lp.srfs = srfs;
  stream.tpc(kern, tensors, lp);
}

void launch_row_reduce(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    uint32_t rows,
    const std::vector<SrfArg>& srfs) {
  if (spec.kind != CodegenKind::RowReduce) {
    throw std::invalid_argument("launch_row_reduce: spec is not CodegenKind::RowReduce");
  }
  check_tpc_dim_i32(rows, "launch_row_reduce", "rows");
  if (inputs.size() != spec.num_inputs || outputs.size() != spec.num_outputs ||
      srfs.size() != spec.num_srfs) {
    throw std::invalid_argument("launch_row_reduce: argument count mismatch with CodegenKernelSpec");
  }

  const TpcKernel& kern = cache.compile_or_get(spec.name + "_" + spec.canonical_hash, spec.source);
  std::vector<TensorDesc> tensors;
  tensors.reserve(inputs.size() + outputs.size());
  tensors.insert(tensors.end(), inputs.begin(), inputs.end());
  tensors.insert(tensors.end(), outputs.begin(), outputs.end());

  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = srfs;
  stream.tpc(kern, tensors, lp);
}

// =============================================================================
// Codegen-Powered Fused Operators (Prebuilt Specs Cached Process-Wide)
// =============================================================================
void swiglu(Stream& stream, KernelCache& cache,
            AddrRef gate_up, AddrRef out,
            uint32_t rows, uint32_t inter_dim,
            DType dtype) {
  check_tpc_dim_i32(rows, "swiglu", "rows");
  check_tpc_dim_i32(static_cast<uint64_t>(inter_dim) * 2ull, "swiglu", "2 * inter_dim");
  const std::string key = "swiglu_" + dtype_tag(dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    auto [gate, up] = b.input_split_pair(dtype);
    b.output(b.mul(b.silu(gate), up), dtype);
    return b.build();
  });

  launch_pointwise(stream, cache, spec, {gate_up}, {out}, rows, inter_dim);
}

void dequant_swiglu(Stream& stream, KernelCache& cache,
                    AddrRef gate_up_raw,
                    AddrRef row_scale,
                    AddrRef col_scale,
                    AddrRef out,
                    uint32_t rows, uint32_t inter_dim,
                    DType in_dtype,
                    DType out_dtype) {
  check_tpc_dim_i32(rows, "dequant_swiglu", "rows");
  check_tpc_dim_i32(static_cast<uint64_t>(inter_dim) * 2ull, "dequant_swiglu", "2 * inter_dim");
  const bool use_rs = has_addr(row_scale);
  const bool use_cs = has_addr(col_scale);

  const std::string key =
      "dequant_swiglu_" + dtype_tag(in_dtype) + "_to_" + dtype_tag(out_dtype) +
      "_rs" + (use_rs ? "1" : "0") + "_cs" + (use_cs ? "1" : "0");
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    auto [gate, up] = b.input_split_pair(in_dtype);
    if (use_rs) {
      Val rs = b.input(DType::FP32, Broadcast::RowVec);
      gate = b.mul(gate, rs);
      up = b.mul(up, rs);
    }
    if (use_cs) {
      Val cs_g = b.input(DType::FP32, Broadcast::ColVec);
      Val cs_u = b.input(DType::FP32, Broadcast::ColVec);
      gate = b.mul(gate, cs_g);
      up = b.mul(up, cs_u);
    }
    if (out_dtype != DType::FP32) {
      gate = b.cast(gate, out_dtype);
      up = b.cast(up, out_dtype);
    }
    b.output(b.mul(b.silu(gate), up), out_dtype);
    return b.build();
  });

  const size_t n_in = 1u + (use_rs ? 1u : 0u) + (use_cs ? 2u : 0u);
  std::vector<AddrRef> inputs(n_in);
  size_t idx = 0u;
  inputs[idx++] = gate_up_raw;
  if (use_rs) inputs[idx++] = row_scale;
  if (use_cs) {
    inputs[idx++] = col_scale;
    inputs[idx++] = col_scale + static_cast<int64_t>(inter_dim) * 4ll;
  }

  launch_pointwise(stream, cache, spec, inputs, {out}, rows, inter_dim);
}

void geglu(Stream& stream, KernelCache& cache,
           AddrRef gate_up, AddrRef out,
           uint32_t rows, uint32_t inter_dim,
           DType dtype, bool approx_tanh) {
  check_tpc_dim_i32(rows, "geglu", "rows");
  check_tpc_dim_i32(static_cast<uint64_t>(inter_dim) * 2ull, "geglu", "2 * inter_dim");
  const std::string key =
      std::string("geglu_") + (approx_tanh ? "tanh_" : "erf_") + dtype_tag(dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    auto [gate, up] = b.input_split_pair(dtype);
    Val g = approx_tanh ? b.gelu_tanh(gate) : b.gelu_erf(gate);
    b.output(b.mul(g, up), dtype);
    return b.build();
  });

  launch_pointwise(stream, cache, spec, {gate_up}, {out}, rows, inter_dim);
}

void swiglu_oai(Stream& stream, KernelCache& cache,
                AddrRef gate_up, AddrRef out,
                uint32_t rows, uint32_t inter_dim,
                float alpha, float limit, DType dtype) {
  check_tpc_dim_i32(rows, "swiglu_oai", "rows");
  check_tpc_dim_i32(static_cast<uint64_t>(inter_dim) * 2ull, "swiglu_oai", "2 * inter_dim");
  const std::string key = "swiglu_oai_" + dtype_tag(dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    auto [gate, up] = b.input_split_pair(dtype);
    Val s_alpha = b.scalar_f32();
    Val s_limit = b.scalar_f32();
    Val g = b.min(gate, s_limit);
    Val u = b.clamp(up, b.neg(s_limit), s_limit);
    Val y = b.mul(b.mul(g, b.sigmoid(b.mul(g, s_alpha))), b.add(u, b.constant(1.0f)));
    b.output(y, dtype);
    return b.build();
  });

  launch_pointwise(stream, cache, spec, {gate_up}, {out}, rows, inter_dim,
                   {SrfArg::f32(alpha), SrfArg::f32(limit)});
}

void residual_add(Stream& stream, KernelCache& cache,
                  AddrRef a, AddrRef b_in, AddrRef out,
                  uint32_t rows, uint32_t cols, DType dtype) {
  check_tpc_dim_i32(rows, "residual_add", "rows");
  check_tpc_dim_i32(cols, "residual_add", "cols");
  const std::string key = "residual_add_" + dtype_tag(dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    Val va = b.input(dtype);
    Val vb = b.input(dtype);
    b.output(b.add(va, vb), dtype);
    return b.build();
  });

  launch_pointwise(stream, cache, spec, {a, b_in}, {out}, rows, cols);
}

void bias_scale_residual_epilogue(
    Stream& stream, KernelCache& cache,
    AddrRef x,
    AddrRef row_scale,
    AddrRef col_scale,
    AddrRef bias,
    AddrRef residual,
    AddrRef out,
    uint32_t rows, uint32_t cols,
    DType in_dtype, DType out_dtype, DType bias_dtype) {
  check_tpc_dim_i32(rows, "bias_scale_residual_epilogue", "rows");
  check_tpc_dim_i32(cols, "bias_scale_residual_epilogue", "cols");
  const bool use_rs = has_addr(row_scale);
  const bool use_cs = has_addr(col_scale);
  const bool use_bias = has_addr(bias);
  const bool use_res = has_addr(residual);

  std::string key = "epilogue_" + dtype_tag(in_dtype) + "_to_" + dtype_tag(out_dtype);
  if (use_rs) key += "_rs";
  if (use_cs) key += "_cs";
  if (use_bias) key += "_b_" + dtype_tag(bias_dtype);
  if (use_res) key += "_res";

  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    Val acc = b.input(in_dtype, Broadcast::Full2D);
    if (use_rs) acc = b.mul(acc, b.input(DType::FP32, Broadcast::RowVec));
    if (use_cs) acc = b.mul(acc, b.input(DType::FP32, Broadcast::ColVec));
    if (use_bias) acc = b.add(acc, b.input(bias_dtype, Broadcast::ColVec));
    if (use_res) acc = b.add(acc, b.input(out_dtype, Broadcast::Full2D));
    b.output(acc, out_dtype);
    return b.build();
  });

  const size_t n_in = 1u + (use_rs ? 1u : 0u) + (use_cs ? 1u : 0u) +
                      (use_bias ? 1u : 0u) + (use_res ? 1u : 0u);
  std::vector<AddrRef> inputs(n_in);
  size_t idx = 0u;
  inputs[idx++] = x;
  if (use_rs) inputs[idx++] = row_scale;
  if (use_cs) inputs[idx++] = col_scale;
  if (use_bias) inputs[idx++] = bias;
  if (use_res) inputs[idx++] = residual;

  launch_pointwise(stream, cache, spec, inputs, {out}, rows, cols);
}

void row_softmax(Stream& stream, KernelCache& cache,
                 AddrRef in, AddrRef out,
                 uint32_t rows, uint32_t cols,
                 DType in_dtype, DType out_dtype) {
  check_tpc_dim_i32(rows, "row_softmax", "rows");
  check_tpc_dim_i32(cols, "row_softmax", "cols");
  const std::string key =
      "row_softmax_" + dtype_tag(in_dtype) + "_to_" + dtype_tag(out_dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    RowReduceBuilder b(key);
    Val x = b.input(in_dtype);
    Val m = b.reduce_max(x);
    Val ex = b.exp(b.sub(x, m));
    Val s = b.reduce_sum(ex);
    b.output_2d(b.mul(ex, b.rcp(s)), out_dtype);
    return b.build();
  });

  launch_row_reduce(stream, cache, spec, {in}, {out}, rows, cols);
}

void rms_norm_fp8_quant(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef gamma,
                        AddrRef out_fp8, AddrRef out_row_scale,
                        uint32_t rows, uint32_t cols,
                        float eps, float weight_offset, float fp8_max) {
  check_tpc_dim_i32(rows, "rms_norm_fp8_quant", "rows");
  check_tpc_dim_i32(cols, "rms_norm_fp8_quant", "cols");
  if (fp8_max <= 0.0f || fp8_max > 240.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("rms_norm_fp8_quant: fp8_max must be finite in (0, 240]");
  }
  const auto& spec = get_cached_spec("rms_norm_fp8_quant_bf16", [&]() {
    RowReduceBuilder b("rms_norm_fp8_quant_bf16");
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val vg = b.input(DType::BF16, Broadcast::ColVec);
    Val s_eps = b.scalar_f32();
    Val s_woff = b.scalar_f32();
    Val s_fp8_max = b.scalar_f32();
    Val s_inv_fp8_max = b.scalar_f32();

    // Follow the public contract order: norm = (x * inv_rms) * (gamma + woff),
    // then absmax(norm), scale, and q = clamp(norm / scale, -fp8_max, fp8_max).
    // Multiplying x * gamma before inv_rms overflows/underflows valid finite
    // inputs (e.g. x=4, gamma=2^126 or x=2^-40, gamma=2^-88).
    Val sum_sq = b.reduce_sum_sq(vx);
    Val inv_rms = b.rsqrt(b.add(b.mul(sum_sq, b.inv_cols()), s_eps));
    Val norm = b.mul(b.mul(vx, inv_rms), b.add(vg, s_woff));
    Val absmax = b.reduce_absmax(norm);
    Val scale = b.max(b.mul(absmax, s_inv_fp8_max), b.constant(1.0e-30f));
    Val q = b.clamp(b.div(norm, scale), b.neg(s_fp8_max), s_fp8_max);

    b.output_2d(q, DType::FP8_143);
    b.output_row_scalar(scale, DType::FP32);
    return b.build();
  });

  launch_row_reduce(
      stream, cache, spec,
      {x, gamma}, {out_fp8, out_row_scale},
      rows, cols,
      {SrfArg::f32(eps), SrfArg::f32(weight_offset),
       SrfArg::f32(fp8_max), SrfArg::f32(1.0f / fp8_max)});
}

// =============================================================================
// Curated Gaudi2 AOT Operators
// =============================================================================
void rms_norm(Stream& stream, KernelCache& cache,
              AddrRef x, AddrRef gamma, AddrRef out,
              uint32_t rows, uint32_t cols,
              float eps, float weight_offset) {
  check_tpc_dim_i32(rows, "rms_norm", "rows");
  check_tpc_dim_i32(cols, "rms_norm", "cols");
  const Access out_access = same_addr(out, x) ? Access::ReadWrite : Access::Write;
  if (cols <= 8192u) {
    const TpcKernel& kern = cache.load_aot("norm/rms_norm_bf16");
    TpcLaunchParams lp = make_row_launch(rows, cols == 128u ? 8u : 1u);
    lp.srfs = {SrfArg::f32(eps), SrfArg::f32(weight_offset)};
    stream.tpc(kern,
               {TensorDesc::read(x, DType::BF16, {cols, rows}),
                TensorDesc::read(gamma, DType::BF16, {cols}),
                TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows})},
               lp);
    return;
  }

  const auto& spec = get_cached_spec("rms_norm_wide_bf16", [&]() {
    RowReduceBuilder b("rms_norm_wide_bf16");
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val vg = b.input(DType::BF16, Broadcast::ColVec);
    Val s_eps = b.scalar_f32();
    Val s_woff = b.scalar_f32();
    Val inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(vx), b.inv_cols()), s_eps));
    b.output_2d(b.mul(b.mul(vx, inv_rms), b.add(vg, s_woff)), DType::BF16);
    return b.build();
  });

  launch_row_reduce(
      stream, cache, spec, {x, gamma}, {out}, rows, cols,
      {SrfArg::f32(eps), SrfArg::f32(weight_offset)});
}

void fused_add_rms_norm(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef residual, AddrRef gamma,
                        AddrRef residual_out, AddrRef norm_out,
                        uint32_t rows, uint32_t cols,
                        float eps, float weight_offset) {
  check_tpc_dim_i32(rows, "fused_add_rms_norm", "rows");
  check_tpc_dim_i32(cols, "fused_add_rms_norm", "cols");
  const Access res_access =
      (same_addr(residual_out, residual) || same_addr(residual_out, x)) ? Access::ReadWrite
                                                                        : Access::Write;
  const Access norm_access =
      (same_addr(norm_out, x) || same_addr(norm_out, residual)) ? Access::ReadWrite
                                                                : Access::Write;

  if (cols <= 8192u) {
    const TpcKernel& kern = cache.load_aot("norm/fused_add_rms_norm_bf16");
    TpcLaunchParams lp = make_row_launch(rows);
    lp.srfs = {SrfArg::f32(eps), SrfArg::f32(weight_offset)};
    stream.tpc(kern,
               {TensorDesc::read(x, DType::BF16, {cols, rows}),
                TensorDesc::read(residual, DType::BF16, {cols, rows}),
                TensorDesc::read(gamma, DType::BF16, {cols}),
                TensorDesc::contiguous(residual_out, DType::BF16, res_access, {cols, rows}),
                TensorDesc::contiguous(norm_out, DType::BF16, norm_access, {cols, rows})},
               lp);
    return;
  }

  // Exact contract parity with AOT: explicitly round sum to BF16 before sum_sq and norm!
  const auto& spec = get_cached_spec("fused_add_rms_norm_wide_bf16", [&]() {
    RowReduceBuilder b("fused_add_rms_norm_wide_bf16");
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val vr = b.input(DType::BF16, Broadcast::Full2D);
    Val vg = b.input(DType::BF16, Broadcast::ColVec);
    Val s_eps = b.scalar_f32();
    Val s_woff = b.scalar_f32();
    Val sum_bf16 = b.cast(b.add(vx, vr), DType::BF16);
    Val inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(sum_bf16), b.inv_cols()), s_eps));
    b.output_2d(sum_bf16, DType::BF16);
    b.output_2d(b.mul(b.mul(sum_bf16, inv_rms), b.add(vg, s_woff)), DType::BF16);
    return b.build();
  });

  launch_row_reduce(
      stream, cache, spec, {x, residual, gamma}, {residual_out, norm_out}, rows, cols,
      {SrfArg::f32(eps), SrfArg::f32(weight_offset)});
}

void rms_norm_gated(Stream& stream, KernelCache& cache,
                    AddrRef x, AddrRef gate, AddrRef gamma, AddrRef out,
                    uint32_t rows, uint32_t cols,
                    float eps, bool sigmoid_gate,
                    bool norm_before_gate, bool gamma_f32) {
  check_tpc_dim_i32(rows, "rms_norm_gated", "rows");
  check_tpc_dim_i32(cols, "rms_norm_gated", "cols");
  const Access out_access =
      (same_addr(out, x) || same_addr(out, gate)) ? Access::ReadWrite : Access::Write;
  const DType gamma_dt = gamma_f32 ? DType::FP32 : DType::BF16;

  if (cols <= 8192u) {
    const TpcKernel& kern = cache.load_aot(
        gamma_f32 ? "norm/rms_norm_gated_bf16_wf32" : "norm/rms_norm_gated_bf16");
    TpcLaunchParams lp = make_row_launch(rows);
    lp.srfs = {
        SrfArg::f32(eps),
        SrfArg(sigmoid_gate ? 1u : 0u),
        SrfArg(norm_before_gate ? 1u : 0u),
    };
    stream.tpc(kern,
               {TensorDesc::read(x, DType::BF16, {cols, rows}),
                TensorDesc::read(gate, DType::BF16, {cols, rows}),
                TensorDesc::read(gamma, gamma_dt, {cols}),
                TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows})},
               lp);
    return;
  }

  // Seamless wide fallback (cols > 8192) via RowReduceBuilder Codegen.
  const std::string key = std::string("rms_norm_gated_wide_") +
                          (sigmoid_gate ? "sig_" : "silu_") +
                          (norm_before_gate ? "before_" : "after_") +
                          (gamma_f32 ? "wf32" : "wbf16");
  const auto& spec = get_cached_spec(key, [&]() {
    RowReduceBuilder b(key);
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val vgt = b.input(DType::BF16, Broadcast::Full2D);
    Val vg = b.input(gamma_dt, Broadcast::ColVec);
    Val s_eps = b.scalar_f32();
    Val act = sigmoid_gate ? b.sigmoid(vgt) : b.silu(vgt);
    Val src_for_rms = norm_before_gate ? vx : b.mul(vx, act);
    Val inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(src_for_rms), b.inv_cols()), s_eps));
    b.output_2d(b.mul(b.mul(b.mul(vx, inv_rms), vg), act), DType::BF16);
    return b.build();
  });

  launch_row_reduce(
      stream, cache, spec, {x, gate, gamma}, {out}, rows, cols,
      {SrfArg::f32(eps)});
}

void fp8_row_quant(Stream& stream, KernelCache& cache,
                   AddrRef x_bf16, AddrRef out_fp8, AddrRef out_row_scale,
                   uint32_t rows, uint32_t cols, float fp8_max) {
  check_tpc_dim_i32(rows, "fp8_row_quant", "rows");
  check_tpc_dim_i32(cols, "fp8_row_quant", "cols");
  if (fp8_max <= 0.0f || fp8_max > 240.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("fp8_row_quant: fp8_max must be finite in (0, 240]");
  }
  const TpcKernel& kern = cache.load_aot("quant/fp8_row_quant_bf16");
  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {SrfArg::f32(fp8_max), SrfArg::f32(1.0f / fp8_max)};
  stream.tpc(kern,
             {TensorDesc::read(x_bf16, DType::BF16, {cols, rows}),
              TensorDesc::write(out_fp8, DType::FP8_143, {cols, rows}),
              TensorDesc::write(out_row_scale, DType::FP32, {1u, rows})},
             lp);
}

void rotary_pos(Stream& stream, KernelCache& cache,
                AddrRef query, AddrRef key,
                AddrRef positions, AddrRef cos_sin_cache,
                AddrRef query_out, AddrRef key_out,
                uint32_t num_tokens,
                uint32_t num_q_heads, uint32_t num_kv_heads,
                uint32_t head_dim, uint32_t rotary_dim,
                uint32_t max_pos, bool is_neox) {
  check_tpc_dim_i32(num_tokens, "rotary_pos", "num_tokens");
  check_tpc_dim_i32(max_pos, "rotary_pos", "max_pos");
  if (num_q_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
      rotary_dim == 0u || (rotary_dim % 2u) != 0u || rotary_dim > head_dim) {
    throw std::invalid_argument("rotary_pos: invalid head/rotary dimensions");
  }
  const uint64_t q_width64 = static_cast<uint64_t>(num_q_heads) * head_dim;
  const uint64_t k_width64 = static_cast<uint64_t>(num_kv_heads) * head_dim;
  check_tpc_dim_i32(q_width64, "rotary_pos", "num_q_heads * head_dim");
  check_tpc_dim_i32(k_width64, "rotary_pos", "num_kv_heads * head_dim");

  const TpcKernel& kern = cache.load_aot("attention/rotary_pos_bf16");
  const uint32_t q_width = static_cast<uint32_t>(q_width64);
  const uint32_t k_width = static_cast<uint32_t>(k_width64);
  const Access q_out_access = same_addr(query_out, query) ? Access::ReadWrite : Access::Write;
  const Access k_out_access = same_addr(key_out, key) ? Access::ReadWrite : Access::Write;

  TpcLaunchParams lp = make_row_launch(num_tokens);
  lp.srfs = {SrfArg(head_dim), SrfArg(rotary_dim), SrfArg(is_neox ? 1u : 0u)};
  stream.tpc(kern,
             {TensorDesc::read(query, DType::BF16, {q_width, num_tokens}),
              TensorDesc::read(key, DType::BF16, {k_width, num_tokens}),
              TensorDesc::read(positions, DType::INT32, {num_tokens}),
              TensorDesc::read(cos_sin_cache, DType::BF16, {rotary_dim, max_pos}),
              TensorDesc::contiguous(query_out, DType::BF16, q_out_access, {q_width, num_tokens}),
              TensorDesc::contiguous(key_out, DType::BF16, k_out_access, {k_width, num_tokens})},
             lp);
}

void kv_store_inplace(Stream& stream, KernelCache& cache,
                      AddrRef key, AddrRef value, AddrRef slots,
                      AddrRef k_cache, AddrRef v_cache,
                      uint32_t num_tokens, uint32_t num_kv_heads,
                      uint32_t head_dim, uint32_t max_slots,
                      KvLayout kv_layout, uint32_t page_size) {
  check_tpc_dim_i32(num_tokens, "kv_store_inplace", "num_tokens");
  check_tpc_dim_i32(num_kv_heads, "kv_store_inplace", "num_kv_heads");
  check_tpc_dim_i32(head_dim, "kv_store_inplace", "head_dim");
  check_tpc_dim_i32(max_slots, "kv_store_inplace", "max_slots");
  const bool is_hnd = (kv_layout == KvLayout::HND);
  uint32_t hnd_cap = 0u;
  if (is_hnd) {
    if (page_size == 0u || (max_slots % page_size) != 0u) {
      throw std::invalid_argument(
          "kv_store_inplace: HND layout requires page_size > 0 and max_slots % page_size == 0");
    }
    const uint64_t cap64 = static_cast<uint64_t>(max_slots) * num_kv_heads;
    check_tpc_dim_i32(cap64, "kv_store_inplace", "max_slots * num_kv_heads");
    hnd_cap = static_cast<uint32_t>(cap64);
  }
  const TpcKernel& kern = cache.load_aot("attention/kv_store_inplace_bf16");
  TpcLaunchParams lp = make_2d_tile_launch(num_kv_heads, num_tokens);
  lp.srfs = {SrfArg(is_hnd ? page_size : 0u)};
  const TensorDesc k_desc = is_hnd
      ? TensorDesc::read_write(k_cache, DType::BF16, {head_dim, hnd_cap})
      : TensorDesc::read_write(k_cache, DType::BF16, {head_dim, num_kv_heads, max_slots});
  const TensorDesc v_desc = is_hnd
      ? TensorDesc::read_write(v_cache, DType::BF16, {head_dim, hnd_cap})
      : TensorDesc::read_write(v_cache, DType::BF16, {head_dim, num_kv_heads, max_slots});
  stream.tpc(kern,
             {TensorDesc::read(key, DType::BF16, {head_dim, num_kv_heads, num_tokens}),
              TensorDesc::read(value, DType::BF16, {head_dim, num_kv_heads, num_tokens}),
              TensorDesc::read(slots, DType::INT32, {num_tokens}),
              k_desc,
              v_desc},
             lp);
}

void kv_gather_3d(Stream& stream, KernelCache& cache,
                  AddrRef pool, AddrRef indices, AddrRef out,
                  uint32_t head_dim, uint32_t capacity,
                  uint32_t kv_len, uint32_t batch) {
  if (head_dim != 64u && head_dim != 128u && head_dim != 256u) {
    throw std::invalid_argument("kv_gather_3d: head_dim must be 64, 128, or 256");
  }
  check_tpc_dim_i32(capacity, "kv_gather_3d", "capacity");
  check_tpc_dim_i32(kv_len, "kv_gather_3d", "kv_len");
  check_tpc_dim_i32(batch, "kv_gather_3d", "batch");
  if ((kv_len % 64u) != 0u) {
    throw std::invalid_argument("kv_gather_3d: kv_len must be a multiple of 64");
  }
  const TpcKernel& kern = cache.load_aot("attention/kv_gather_3d_bf16");
  TpcLaunchParams lp = make_2d_tile_launch(kv_len / 64u, batch);
  stream.tpc(kern,
             {TensorDesc::read(pool, DType::BF16, {head_dim, capacity}),
              TensorDesc::read(indices, DType::INT32, {kv_len, batch}),
              TensorDesc::write(out, DType::BF16, {head_dim, kv_len, batch})},
             lp);
}

void argmax(Stream& stream, KernelCache& cache,
            AddrRef logits, AddrRef workspace, AddrRef out_indices,
            uint32_t rows, uint32_t cols, DType dtype) {
  if (dtype != DType::BF16 && dtype != DType::FP32) {
    throw std::invalid_argument("argmax: supports DType::BF16 or DType::FP32");
  }
  const ArgmaxPlan plan = plan_argmax(rows, cols);
  const TpcKernel& k_parts = cache.load_aot(
      dtype == DType::BF16 ? "sampling/argmax_parts_bf16" : "sampling/argmax_parts_f32");
  const TpcKernel& k_finish = cache.load_aot("sampling/argmax_finish_i32");

  const AddrRef maxima_addr = workspace + static_cast<int64_t>(plan.maxima_offset);
  const AddrRef indices_addr = workspace + static_cast<int64_t>(plan.indices_offset);
  const AddrRef nan_addr = workspace + static_cast<int64_t>(plan.nan_indices_offset);

  {
    TpcLaunchParams lp = make_2d_tile_launch(plan.parts, rows);
    lp.srfs = {SrfArg(cols), SrfArg(plan.blocks_per_part)};
    stream.tpc(k_parts,
               {TensorDesc::read(logits, dtype, {cols, rows}),
                TensorDesc::write(maxima_addr, DType::FP32, {1u, plan.parts, rows}),
                TensorDesc::write(indices_addr, DType::INT32, {1u, plan.parts, rows}),
                TensorDesc::write(nan_addr, DType::INT32, {1u, plan.parts, rows})},
               lp);
  }
  {
    TpcLaunchParams lp = make_row_launch(rows);
    lp.srfs = {SrfArg(plan.parts)};
    stream.tpc(k_finish,
               {TensorDesc::read(maxima_addr, DType::FP32, {1u, plan.parts, rows}),
                TensorDesc::read(indices_addr, DType::INT32, {1u, plan.parts, rows}),
                TensorDesc::read(nan_addr, DType::INT32, {1u, plan.parts, rows}),
                TensorDesc::write(out_indices, DType::INT32, {1u, rows})},
               lp);
  }
}

void apply_vocab_bitmask(Stream& stream, KernelCache& cache,
                         AddrRef logits_in, AddrRef bitmask, AddrRef logits_out,
                         uint32_t rows, uint32_t vocab_size,
                         uint32_t mask_words, uint32_t active_cols,
                         bool mask_tail, DType dtype) {
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("apply_vocab_bitmask: supports DType::FP32 or DType::BF16");
  }
  check_tpc_dim_i32(rows, "apply_vocab_bitmask", "rows");
  check_tpc_dim_i32(vocab_size, "apply_vocab_bitmask", "vocab_size");
  check_tpc_dim_i32(mask_words, "apply_vocab_bitmask", "mask_words");
  if (active_cols > kMaxTpcDimI32) {
    throw std::invalid_argument("apply_vocab_bitmask: active_cols exceeds INT32_MAX");
  }
  const TpcKernel& kern = cache.load_aot(
      dtype == DType::BF16 ? "sampling/apply_vocab_bitmask_bf16"
                           : "sampling/apply_vocab_bitmask_f32");
  const uint32_t step = (dtype == DType::BF16) ? 128u : 64u;
  const uint64_t total_chunks = static_cast<uint64_t>(rows) * div_ceil(vocab_size, step);
  if (total_chunks > static_cast<uint64_t>(kMaxTpcDimI32)) {
    throw std::invalid_argument("apply_vocab_bitmask: rows * chunks exceeds signed int32");
  }
  const uint32_t num_workers = static_cast<uint32_t>(
      std::max<uint64_t>(1ull, std::min<uint64_t>(kNumTpcCores, total_chunks)));
  const Access out_access =
      same_addr(logits_out, logits_in) ? Access::ReadWrite : Access::Write;

  TpcLaunchParams lp{};
  lp.grid = {num_workers, 1u, 1u, 1u, 1u};
  lp.box = {1u, 1u, 1u, 1u, 1u};
  lp.srfs = {
      SrfArg(active_cols),
      SrfArg(mask_tail ? 1u : 0u),
      SrfArg(num_workers),
  };
  stream.tpc(kern,
             {TensorDesc::read(logits_in, dtype, {vocab_size, rows}),
              TensorDesc::read(bitmask, DType::INT32, {mask_words, rows}),
              TensorDesc::contiguous(logits_out, dtype, out_access, {vocab_size, rows})},
             lp);
}

void sample_vocab(Stream& stream, KernelCache& cache,
                  AddrRef logits, AddrRef temperatures, AddrRef top_ps,
                  AddrRef top_ks, AddrRef min_ps, AddrRef seeds,
                  AddrRef out_ids,
                  uint32_t rows, uint32_t vocab_size,
                  DType dtype, bool nan_to_neg_inf) {
  if (dtype != DType::BF16 && dtype != DType::FP32) {
    throw std::invalid_argument("sample_vocab: supports DType::BF16 or DType::FP32");
  }
  check_tpc_dim_i32(rows, "sample_vocab", "rows");
  check_tpc_dim_i32(vocab_size, "sample_vocab", "vocab_size");
  const TpcKernel& kern = cache.load_aot(
      dtype == DType::BF16 ? "sampling/sample_vocab_bf16" : "sampling/sample_vocab_f32");
  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {SrfArg(vocab_size), SrfArg(nan_to_neg_inf ? 1u : 0u)};
  stream.tpc(kern,
             {TensorDesc::read(logits, dtype, {vocab_size, rows}),
              TensorDesc::read(temperatures, DType::FP32, {rows}),
              TensorDesc::read(top_ps, DType::FP32, {rows}),
              TensorDesc::read(top_ks, DType::INT32, {rows}),
              TensorDesc::read(min_ps, DType::FP32, {rows}),
              TensorDesc::read(seeds, DType::INT32, {2u, rows}),
              TensorDesc::write(out_ids, DType::INT32, {rows})},
             lp);
}

// =============================================================================
// 48 MiB On-Chip SRAM FlashAttention & FlashInfer-Aligned Paged Attention
// =============================================================================
void flash_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                          const AttentionPlan& plan,
                          AddrRef q, AddrRef k, AddrRef v, AddrRef out) {
  run_sram_attention_core(stream, cache, sram, plan, q,
                          /*is_paged=*/false, k, v, AddrRef{}, 0u, out);
}

void paged_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                          const AttentionPlan& plan,
                          AddrRef q,
                          AddrRef k_cache, AddrRef v_cache,
                          AddrRef gather_indices, uint32_t max_slots,
                          AddrRef out) {
  run_sram_attention_core(stream, cache, sram, plan, q,
                          /*is_paged=*/true, k_cache, v_cache,
                          gather_indices, max_slots, out);
}

void batch_paged_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                                const BatchAttentionPlan& plan,
                                AddrRef q_packed,
                                AddrRef k_cache, AddrRef v_cache,
                                AddrRef flat_gather_indices, uint32_t max_slots,
                                AddrRef out_packed) {
  if (plan.requests.empty()) {
    throw std::invalid_argument("batch_paged_attention_sram: empty BatchAttentionPlan");
  }
  if (stream.is_capturing()) {
    size_t need_tpc = 0u, need_mme = 0u;
    for (const auto& rp : plan.requests) {
      accumulate_sram_attention_hw_budget(rp, need_tpc, need_mme);
    }
    check_capture_attention_budget(stream, need_tpc, need_mme, "batch_paged_attention_sram");
  }
  const int64_t q_tok_bytes =
      static_cast<int64_t>(plan.shared_cfg.num_q_heads) * plan.shared_cfg.head_dim * 2ll;
  for (size_t i = 0; i < plan.requests.size(); ++i) {
    const int64_t q_off_bytes = static_cast<int64_t>(plan.q_token_offsets[i]) * q_tok_bytes;
    const int64_t g_off_bytes =
        static_cast<int64_t>(plan.gather_index_offsets[i]) * static_cast<int64_t>(sizeof(int32_t));
    run_sram_attention_core(stream, cache, sram, plan.requests[i],
                            q_packed + q_off_bytes,
                            /*is_paged=*/true,
                            k_cache, v_cache,
                            flat_gather_indices + g_off_bytes,
                            max_slots,
                            out_packed + q_off_bytes,
                            /*check_capture_budget=*/false);
  }
}

namespace {

std::vector<std::pair<uint32_t, uint32_t>> partition_attention_work_units(
    const AttentionPlan& plan) {
  const uint32_t total_units = plan.total_work_units();
  std::vector<std::pair<uint32_t, uint32_t>> ranges;
  uint32_t seg_begin = 0u;
  while (seg_begin < total_units) {
    size_t seg_tpc = 0u;
    size_t seg_mme = 0u;
    uint32_t seg_end = seg_begin;
    while (seg_end < total_units) {
      const auto ub = plan.work_unit_budget(seg_end);
      if (ub.tpc_ops > kMaxGraphTpcOps || ub.mme_acts > kMaxGraphMmeOps) {
        std::ostringstream oss;
        oss << "CompiledAttention: single Q-tile unit u=" << seg_end
            << " exceeds per-GraphExec Virtual SOB limit (tpc=" << ub.tpc_ops
            << "/" << kMaxGraphTpcOps << ", mme_acts=" << ub.mme_acts
            << "/" << kMaxGraphMmeOps << "); increase tile_k";
        throw std::runtime_error(oss.str());
      }
      if (seg_end > seg_begin &&
          (seg_tpc + ub.tpc_ops > kMaxGraphTpcOps || seg_mme + ub.mme_acts > kMaxGraphMmeOps)) {
        break;
      }
      seg_tpc += ub.tpc_ops;
      seg_mme += ub.mme_acts;
      ++seg_end;
    }
    ranges.emplace_back(seg_begin, seg_end);
    seg_begin = seg_end;
  }
  return ranges;
}

struct CaptureRollbackGuard {
  Stream& stream;
  bool active = true;
  ~CaptureRollbackGuard() {
    if (active) stream.abort_capture();
  }
};

}  // namespace

CompiledAttention CompiledAttention::compile_flash(Stream& stream, KernelCache& cache,
                                                   SramArena& sram, const AttentionPlan& plan) {
  if (stream.is_capturing()) {
    throw std::runtime_error(
        "CompiledAttention::compile_flash cannot be called while Stream is capturing");
  }
  if (sram.remaining() < plan.sram_bytes_required) {
    throw std::invalid_argument(
        "CompiledAttention::compile_flash: insufficient remaining SRAM for AttentionPlan");
  }
  const auto ranges = partition_attention_work_units(plan);
  // Preload AOT kernels before begin_capture() so missing ELFs fail without leaving
  // Stream in capture mode.
  (void)cache.load_aot("attention/sram_pack_tile_bf16");
  (void)cache.load_aot(plan.cfg.softcap > 0.0f ? "attention/sram_online_softmax_softcap_bf16"
                                               : "attention/sram_online_softmax_bf16");
  (void)cache.load_aot("attention/sram_online_merge_f32");
  (void)cache.load_aot("attention/sram_online_finalize_bf16");
  CompiledAttention out;
  out.is_paged_ = false;
  out.segments_.reserve(ranges.size());
  for (const auto& [u_begin, u_end] : ranges) {
    stream.begin_capture();
    CaptureRollbackGuard guard{stream};
    AddrRef pq = stream.param_addr(0);
    AddrRef pk = stream.param_addr(0);
    AddrRef pv = stream.param_addr(0);
    AddrRef po = stream.param_addr(0);
    run_sram_attention_core(stream, cache, sram, plan, pq,
                            /*is_paged=*/false, pk, pv, AddrRef{}, 0u, po,
                            /*check_capture_budget=*/true, u_begin, u_end);
    Segment seg{};
    seg.exec = stream.end_capture();
    guard.active = false;
    seg.p_q = pq.slot();
    seg.p_k = pk.slot();
    seg.p_v = pv.slot();
    seg.p_out = po.slot();
    out.segments_.push_back(std::move(seg));
  }
  return out;
}

CompiledAttention CompiledAttention::compile_paged(Stream& stream, KernelCache& cache,
                                                   SramArena& sram, const AttentionPlan& plan,
                                                   uint32_t max_slots) {
  if (stream.is_capturing()) {
    throw std::runtime_error(
        "CompiledAttention::compile_paged cannot be called while Stream is capturing");
  }
  const auto& cfg = plan.cfg;
  if (cfg.head_dim != 64u && cfg.head_dim != 128u && cfg.head_dim != 256u) {
    throw std::invalid_argument(
        "CompiledAttention::compile_paged: head_dim must be in {64, 128, 256}");
  }
  if (max_slots == 0u) {
    throw std::invalid_argument("CompiledAttention::compile_paged: max_slots must be > 0");
  }
  check_tpc_dim_i32(static_cast<uint64_t>(max_slots) * cfg.num_kv_heads,
                    "CompiledAttention::compile_paged", "max_slots * num_kv_heads");
  if (sram.remaining() < plan.sram_bytes_required) {
    throw std::invalid_argument(
        "CompiledAttention::compile_paged: insufficient remaining SRAM for AttentionPlan");
  }
  const auto ranges = partition_attention_work_units(plan);
  (void)cache.load_aot("attention/sram_pack_tile_bf16");
  (void)cache.load_aot(plan.cfg.softcap > 0.0f ? "attention/sram_online_softmax_softcap_bf16"
                                               : "attention/sram_online_softmax_bf16");
  (void)cache.load_aot("attention/sram_online_merge_f32");
  (void)cache.load_aot("attention/sram_online_finalize_bf16");
  (void)cache.load_aot("attention/kv_gather_3d_bf16");
  CompiledAttention out;
  out.is_paged_ = true;
  out.segments_.reserve(ranges.size());
  for (const auto& [u_begin, u_end] : ranges) {
    stream.begin_capture();
    CaptureRollbackGuard guard{stream};
    AddrRef pq = stream.param_addr(0);
    AddrRef pk = stream.param_addr(0);
    AddrRef pv = stream.param_addr(0);
    AddrRef pg = stream.param_addr(0);
    AddrRef po = stream.param_addr(0);
    run_sram_attention_core(stream, cache, sram, plan, pq,
                            /*is_paged=*/true, pk, pv, pg, max_slots, po,
                            /*check_capture_budget=*/true, u_begin, u_end);
    Segment seg{};
    seg.exec = stream.end_capture();
    guard.active = false;
    seg.p_q = pq.slot();
    seg.p_k = pk.slot();
    seg.p_v = pv.slot();
    seg.p_gather = pg.slot();
    seg.p_out = po.slot();
    out.segments_.push_back(std::move(seg));
  }
  return out;
}

CompiledAttention CompiledAttention::compile_batch_paged(Stream& stream, KernelCache& cache,
                                                         SramArena& sram,
                                                         const BatchAttentionPlan& plan,
                                                         uint32_t max_slots) {
  if (stream.is_capturing()) {
    throw std::runtime_error(
        "CompiledAttention::compile_batch_paged cannot be called while Stream is capturing");
  }
  if (plan.requests.empty()) {
    throw std::invalid_argument(
        "CompiledAttention::compile_batch_paged: empty BatchAttentionPlan");
  }
  const auto& scfg = plan.shared_cfg;
  if (scfg.head_dim != 64u && scfg.head_dim != 128u && scfg.head_dim != 256u) {
    throw std::invalid_argument(
        "CompiledAttention::compile_batch_paged: head_dim must be in {64, 128, 256}");
  }
  if (max_slots == 0u) {
    throw std::invalid_argument(
        "CompiledAttention::compile_batch_paged: max_slots must be > 0");
  }
  check_tpc_dim_i32(static_cast<uint64_t>(max_slots) * scfg.num_kv_heads,
                    "CompiledAttention::compile_batch_paged", "max_slots * num_kv_heads");
  if (sram.remaining() < plan.max_sram_bytes_required) {
    throw std::invalid_argument(
        "CompiledAttention::compile_batch_paged: insufficient remaining SRAM for BatchAttentionPlan");
  }

  // Greedily pack (request_idx, work_unit) across all requests into 1..N GraphExec segments
  // obeying BOTH Gaudi2 per-GraphExec Virtual SOB limits (kMaxGraphTpcOps, kMaxGraphMmeOps).
  struct BatchUnitSpan {
    size_t req_idx = 0;
    uint32_t u_begin = 0;
    uint32_t u_end = 0;
  };
  std::vector<std::vector<BatchUnitSpan>> seg_spans;
  size_t seg_tpc = 0u;
  size_t seg_mme = 0u;
  auto push_unit = [&](size_t ri, uint32_t u, size_t u_tpc, size_t u_mme) {
    if (u_tpc > kMaxGraphTpcOps || u_mme > kMaxGraphMmeOps) {
      std::ostringstream oss;
      oss << "CompiledAttention::compile_batch_paged: req=" << ri << " unit=" << u
          << " exceeds per-GraphExec Virtual SOB limit (tpc=" << u_tpc
          << "/" << kMaxGraphTpcOps << ", mme_acts=" << u_mme
          << "/" << kMaxGraphMmeOps << "); increase tile_k";
      throw std::runtime_error(oss.str());
    }
    if (seg_spans.empty() ||
        seg_tpc + u_tpc > kMaxGraphTpcOps || seg_mme + u_mme > kMaxGraphMmeOps) {
      seg_spans.emplace_back();
      seg_tpc = 0u;
      seg_mme = 0u;
    }
    auto& cur = seg_spans.back();
    if (!cur.empty() && cur.back().req_idx == ri && cur.back().u_end == u) {
      cur.back().u_end = u + 1u;
    } else {
      cur.push_back(BatchUnitSpan{ri, u, u + 1u});
    }
    seg_tpc += u_tpc;
    seg_mme += u_mme;
  };

  for (size_t ri = 0; ri < plan.requests.size(); ++ri) {
    const auto& rp = plan.requests[ri];
    const uint32_t total_u = rp.total_work_units();
    for (uint32_t u = 0; u < total_u; ++u) {
      const auto ub = rp.work_unit_budget(u);
      push_unit(ri, u, ub.tpc_ops, ub.mme_acts);
    }
  }

  // Preload AOT kernels before begin_capture() so missing ELFs fail without leaving
  // Stream in capture mode.
  (void)cache.load_aot("attention/sram_pack_tile_bf16");
  (void)cache.load_aot(scfg.softcap > 0.0f ? "attention/sram_online_softmax_softcap_bf16"
                                           : "attention/sram_online_softmax_bf16");
  (void)cache.load_aot("attention/sram_online_merge_f32");
  (void)cache.load_aot("attention/sram_online_finalize_bf16");
  (void)cache.load_aot("attention/kv_gather_3d_bf16");

  const int64_t q_tok_bytes =
      static_cast<int64_t>(scfg.num_q_heads) * scfg.head_dim * 2ll;

  CompiledAttention out;
  out.is_paged_ = true;
  out.segments_.reserve(seg_spans.size());
  for (const auto& spans : seg_spans) {
    stream.begin_capture();
    CaptureRollbackGuard guard{stream};
    AddrRef pq = stream.param_addr(0);
    AddrRef pk = stream.param_addr(0);
    AddrRef pv = stream.param_addr(0);
    AddrRef pg = stream.param_addr(0);
    AddrRef po = stream.param_addr(0);
    for (const auto& sp : spans) {
      const int64_t q_off_bytes = static_cast<int64_t>(plan.q_token_offsets[sp.req_idx]) * q_tok_bytes;
      const int64_t g_off_bytes =
          static_cast<int64_t>(plan.gather_index_offsets[sp.req_idx]) *
          static_cast<int64_t>(sizeof(int32_t));
      run_sram_attention_core(stream, cache, sram, plan.requests[sp.req_idx],
                              pq + q_off_bytes,
                              /*is_paged=*/true,
                              pk, pv,
                              pg + g_off_bytes,
                              max_slots,
                              po + q_off_bytes,
                              /*check_capture_budget=*/true,
                              sp.u_begin, sp.u_end);
    }
    Segment seg{};
    seg.exec = stream.end_capture();
    guard.active = false;
    seg.p_q = pq.slot();
    seg.p_k = pk.slot();
    seg.p_v = pv.slot();
    seg.p_gather = pg.slot();
    seg.p_out = po.slot();
    out.segments_.push_back(std::move(seg));
  }
  return out;
}

void CompiledAttention::launch(Stream& stream, uint64_t q, uint64_t k, uint64_t v, uint64_t out) {
  if (segments_.empty()) {
    throw std::logic_error("CompiledAttention::launch: empty CompiledAttention");
  }
  if (is_paged_) {
    throw std::logic_error("CompiledAttention::launch: use launch_paged() for paged attention");
  }
  if (stream.is_capturing()) {
    throw std::runtime_error(
        "CompiledAttention::launch() cannot run inside Stream Capture "
        "(use flash_attention_sram() directly for single-graph layer capture)");
  }
  if (q == 0ull || k == 0ull || v == 0ull || out == 0ull) {
    throw std::invalid_argument("CompiledAttention::launch: null device address");
  }
  for (auto& seg : segments_) {
    seg.exec.set_addr(seg.p_q, q);
    seg.exec.set_addr(seg.p_k, k);
    seg.exec.set_addr(seg.p_v, v);
    seg.exec.set_addr(seg.p_out, out);
    stream.launch(seg.exec);
  }
}

void CompiledAttention::launch_paged(Stream& stream, uint64_t q,
                                     uint64_t k_cache, uint64_t v_cache,
                                     uint64_t gather_indices, uint64_t out) {
  if (segments_.empty()) {
    throw std::logic_error("CompiledAttention::launch_paged: empty CompiledAttention");
  }
  if (!is_paged_) {
    throw std::logic_error("CompiledAttention::launch_paged: use launch() for dense attention");
  }
  if (stream.is_capturing()) {
    throw std::runtime_error(
        "CompiledAttention::launch_paged() cannot run inside Stream Capture "
        "(use paged_attention_sram() directly for single-graph layer capture)");
  }
  if (q == 0ull || k_cache == 0ull || v_cache == 0ull || gather_indices == 0ull || out == 0ull) {
    throw std::invalid_argument("CompiledAttention::launch_paged: null device address");
  }
  for (auto& seg : segments_) {
    seg.exec.set_addr(seg.p_q, q);
    seg.exec.set_addr(seg.p_k, k_cache);
    seg.exec.set_addr(seg.p_v, v_cache);
    seg.exec.set_addr(seg.p_gather, gather_indices);
    seg.exec.set_addr(seg.p_out, out);
    stream.launch(seg.exec);
  }
}

size_t CompiledAttention::total_mme_ops() const {
  size_t s = 0u;
  for (const auto& seg : segments_) s += seg.exec.num_mme_ops();
  return s;
}

size_t CompiledAttention::total_tpc_ops() const {
  size_t s = 0u;
  for (const auto& seg : segments_) s += seg.exec.num_tpc_ops();
  return s;
}

size_t CompiledAttention::total_virtual_sob_waits() const {
  size_t s = 0u;
  for (const auto& seg : segments_) s += seg.exec.num_virtual_sob_waits();
  return s;
}

size_t CompiledAttention::total_immutable_blob_bytes() const {
  size_t s = 0u;
  for (const auto& seg : segments_) s += seg.exec.immutable_blob_bytes();
  return s;
}

size_t CompiledAttention::total_patched_blob_bytes() const {
  size_t s = 0u;
  for (const auto& seg : segments_) s += seg.exec.patched_blob_bytes();
  return s;
}

void fp8_mlp_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                  AddrRef x, AddrRef gamma,
                  AddrRef w_gate_up_fp8, AddrRef w_gate_up_scale,
                  AddrRef w_down_fp8, AddrRef w_down_scale,
                  AddrRef residual, AddrRef out,
                  uint32_t rows, uint32_t hidden_dim, uint32_t inter_dim,
                  float eps, float weight_offset, float fp8_max) {
  check_tpc_dim_i32(rows, "fp8_mlp_sram", "rows");
  check_tpc_dim_i32(hidden_dim, "fp8_mlp_sram", "hidden_dim");
  check_tpc_dim_i32(static_cast<uint64_t>(inter_dim) * 2ull, "fp8_mlp_sram", "2 * inter_dim");
  if (!has_addr(x) || !has_addr(gamma) || !has_addr(w_gate_up_fp8) ||
      !has_addr(w_gate_up_scale) || !has_addr(w_down_fp8) ||
      !has_addr(w_down_scale) || !has_addr(out)) {
    throw std::invalid_argument("fp8_mlp_sram: null device address");
  }
  if (fp8_max <= 0.0f || fp8_max > 240.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("fp8_mlp_sram: fp8_max must be finite in (0, 240]");
  }

  auto align_up = [](size_t n, size_t a) -> size_t { return (n + a - 1u) & ~(a - 1u); };
  struct MlpSlot {
    AddrRef gu_f32, x_fp8, act_bf16, act_fp8, down_f32, x_sc, act_sc;
  };
  auto slot_bytes_for = [&](uint32_t m) -> size_t {
    const size_t gu_bytes = static_cast<size_t>(m) * 2u * inter_dim * 4u;
    const size_t x_fp8_bytes = static_cast<size_t>(m) * hidden_dim;
    const size_t act_bf16_bytes = static_cast<size_t>(m) * inter_dim * 2u;
    const size_t act_fp8_bytes = static_cast<size_t>(m) * inter_dim;
    const size_t down_f32_bytes = static_cast<size_t>(m) * hidden_dim * 4u;
    const size_t region0 = std::max(gu_bytes, align_up(act_fp8_bytes, 256u) + down_f32_bytes);
    const size_t region1 = std::max(x_fp8_bytes, act_bf16_bytes);
    const size_t sc_bytes = align_up(static_cast<size_t>(m) * 4u, 256u);
    return align_up(align_up(region0, 256u) + align_up(region1, 256u) + 2u * sc_bytes, 256u);
  };
  auto build_slot = [&](AddrRef base, uint32_t m) -> MlpSlot {
    const size_t gu_bytes = static_cast<size_t>(m) * 2u * inter_dim * 4u;
    const size_t x_fp8_bytes = static_cast<size_t>(m) * hidden_dim;
    const size_t act_bf16_bytes = static_cast<size_t>(m) * inter_dim * 2u;
    const size_t act_fp8_bytes = static_cast<size_t>(m) * inter_dim;
    const size_t down_f32_bytes = static_cast<size_t>(m) * hidden_dim * 4u;
    const size_t region0 = std::max(gu_bytes, align_up(act_fp8_bytes, 256u) + down_f32_bytes);
    const size_t region1 = std::max(x_fp8_bytes, act_bf16_bytes);
    const size_t sc_bytes = align_up(static_cast<size_t>(m) * 4u, 256u);

    const size_t off_region1 = align_up(region0, 256u);
    const size_t off_down = align_up(act_fp8_bytes, 256u);
    const size_t off_x_sc = align_up(off_region1 + region1, 256u);
    const size_t off_act_sc = off_x_sc + sc_bytes;

    MlpSlot sl{};
    sl.gu_f32   = base;
    sl.act_fp8  = base;                                          // dead gu_f32 reused after dequant_swiglu
    sl.down_f32 = base + static_cast<int64_t>(off_down);         // disjoint from act_fp8 inside region0
    sl.x_fp8    = base + static_cast<int64_t>(off_region1);      // dead after GateUp GEMM
    sl.act_bf16 = base + static_cast<int64_t>(off_region1);      // reuses dead x_fp8 after GateUp GEMM
    sl.x_sc     = base + static_cast<int64_t>(off_x_sc);
    sl.act_sc   = base + static_cast<int64_t>(off_act_sc);
    return sl;
  };

  // Pick tile_m & slot count based on rows and available 48 MiB SRAM:
  //   - rows <= 256: prefer 1-slot whole-batch in SRAM (avoids small-M tiling overhead)
  //   - rows >  256: prefer 2-slot Ping-Pong with largest tile_m <= min(512, ceil(rows/2))
  //                  that fits 2 disjoint slots in sram.remaining(); falls back to 1-slot tiled
  //                  only if 2 slots cannot fit even at tile_m=64.
  const size_t avail = sram.remaining();
  uint32_t tile_m = 0u;
  bool use_ping_pong = false;

  if (rows > 256u) {
    const uint32_t max_pp_m = std::min<uint32_t>(512u, div_ceil(rows, 2u));
    // Try preferred power-of-2 / aligned tile sizes down to 64.
    const uint32_t cands[] = {max_pp_m, 512u, 384u, 256u, 192u, 128u, 64u};
    for (uint32_t cand : cands) {
      if (cand == 0u || cand > max_pp_m) continue;
      if (div_ceil(rows, cand) < 2u) continue;
      if (2u * slot_bytes_for(cand) <= avail) {
        tile_m = cand;
        use_ping_pong = true;
        break;
      }
    }
  }
  if (!use_ping_pong) {
    const uint32_t cands[] = {rows, 512u, 384u, 256u, 192u, 128u, 64u, 32u, 16u, 1u};
    for (uint32_t cand : cands) {
      if (cand == 0u || cand > rows) continue;
      if (slot_bytes_for(cand) <= avail) {
        tile_m = cand;
        break;
      }
    }
  }
  if (tile_m == 0u) {
    throw std::invalid_argument(
        "fp8_mlp_sram: insufficient remaining SRAM even for 1 single-row slot");
  }

  std::vector<uint32_t> offs, lens;
  for (uint32_t r = 0u; r < rows; r += tile_m) {
    offs.push_back(r);
    lens.push_back(std::min(tile_m, rows - r));
  }
  const uint32_t num_tiles = static_cast<uint32_t>(offs.size());

  // Pre-flight capture Virtual SOB check so budget overflows fail before polluting Stream.
  if (stream.is_capturing()) {
    const size_t need_tpc = static_cast<size_t>(num_tiles) * 4u;
    size_t need_mme = 0u;
    for (uint32_t t = 0u; t < num_tiles; ++t) {
      GemmParams g1{};
      g1.addr_a = 0x100000ull; g1.addr_b = 0x200000ull; g1.addr_c = 0x300000ull;
      g1.M = lens[t]; g1.N = 2u * inter_dim; g1.K = hidden_dim;
      g1.dtype_in = DType::FP8_143; g1.dtype_out = DType::FP32; g1.trans_b = true;
      GemmParams g2{};
      g2.addr_a = 0x100000ull; g2.addr_b = 0x200000ull; g2.addr_c = 0x300000ull;
      g2.M = lens[t]; g2.N = hidden_dim; g2.K = inter_dim;
      g2.dtype_in = DType::FP8_143; g2.dtype_out = DType::FP32; g2.trans_b = true;
      need_mme += count_gemm_activations(g1) + count_gemm_activations(g2);
    }
    check_capture_attention_budget(stream, need_tpc, need_mme, "fp8_mlp_sram");
  }

  const size_t sram_mark = sram.mark();
  struct SramGuard {
    SramArena& arena;
    size_t mark;
    ~SramGuard() { arena.restore(mark); }
  } guard{sram, sram_mark};

  const size_t sb = slot_bytes_for(tile_m);
  const MlpSlot s0 = build_slot(AddrRef(sram.alloc(sb, 256u)), tile_m);
  const MlpSlot s1 = use_ping_pong ? build_slot(AddrRef(sram.alloc(sb, 256u)), tile_m) : s0;
  const bool use_res = has_addr(residual);
  const int64_t row_bf16_bytes = static_cast<int64_t>(hidden_dim) * 2ll;

  auto emit_stageA = [&](uint32_t tok_off, uint32_t m, const MlpSlot& sl) {
    const AddrRef x_tile = x + static_cast<int64_t>(tok_off) * row_bf16_bytes;
    rms_norm_fp8_quant(stream, cache, x_tile, gamma, sl.x_fp8, sl.x_sc,
                       m, hidden_dim, eps, weight_offset, fp8_max);
    GemmParams gp{};
    gp.addr_a = sl.x_fp8;
    gp.addr_b = w_gate_up_fp8;
    gp.addr_c = sl.gu_f32;
    gp.M = m;
    gp.N = 2u * inter_dim;
    gp.K = hidden_dim;
    gp.dtype_in = DType::FP8_143;
    gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    stream.gemm(gp);
  };

  auto emit_stageB = [&](uint32_t m, const MlpSlot& sl) {
    dequant_swiglu(stream, cache, sl.gu_f32, sl.x_sc, w_gate_up_scale,
                   sl.act_bf16, m, inter_dim, DType::FP32, DType::BF16);
    fp8_row_quant(stream, cache, sl.act_bf16, sl.act_fp8, sl.act_sc,
                  m, inter_dim, fp8_max);
    GemmParams gp{};
    gp.addr_a = sl.act_fp8;
    gp.addr_b = w_down_fp8;
    gp.addr_c = sl.down_f32;
    gp.M = m;
    gp.N = hidden_dim;
    gp.K = inter_dim;
    gp.dtype_in = DType::FP8_143;
    gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    stream.gemm(gp);
  };

  auto emit_stageC = [&](uint32_t tok_off, uint32_t m, const MlpSlot& sl) {
    const AddrRef res_tile = use_res
        ? (residual + static_cast<int64_t>(tok_off) * row_bf16_bytes)
        : AddrRef{};
    const AddrRef out_tile = out + static_cast<int64_t>(tok_off) * row_bf16_bytes;
    bias_scale_residual_epilogue(stream, cache, sl.down_f32, sl.act_sc, w_down_scale,
                                 AddrRef{}, res_tile, out_tile,
                                 m, hidden_dim, DType::FP32, DType::BF16);
  };

  if (!use_ping_pong || num_tiles < 2u) {
    for (uint32_t t = 0u; t < num_tiles; ++t) {
      emit_stageA(offs[t], lens[t], s0);
      emit_stageB(lens[t], s0);
      emit_stageC(offs[t], lens[t], s0);
    }
    return;
  }

  // Bubble-free 2-slot software-pipelined schedule: keeps independent TPC work
  // ahead of every MME-dependent TPC consumer so 2xMME overlaps 24xTPC across tiles.
  auto slot_for = [&](uint32_t t) -> const MlpSlot& { return (t & 1u) ? s1 : s0; };
  emit_stageA(offs[0], lens[0], slot_for(0));
  emit_stageA(offs[1], lens[1], slot_for(1));
  for (uint32_t p = 0u; p < num_tiles; p += 2u) {
    emit_stageB(lens[p], slot_for(p));
    if (p + 1u < num_tiles) emit_stageB(lens[p + 1u], slot_for(p + 1u));
    emit_stageC(offs[p], lens[p], slot_for(p));
    if (p + 2u < num_tiles) emit_stageA(offs[p + 2u], lens[p + 2u], slot_for(p + 2u));
    if (p + 1u < num_tiles) emit_stageC(offs[p + 1u], lens[p + 1u], slot_for(p + 1u));
    if (p + 3u < num_tiles) emit_stageA(offs[p + 3u], lens[p + 3u], slot_for(p + 3u));
  }
}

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
                     DType logits_dtype) {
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
  const TpcKernel& kern = cache.load_aot(
      logits_dtype == DType::BF16 ? "moe/moe_router_topk_bf16"
                                  : "moe/moe_router_topk_f32");
  const TensorDesc bias_desc = has_bias
      ? TensorDesc::read(correction_bias, DType::FP32, {num_experts})
      : TensorDesc::read(logits, logits_dtype, {1u});

  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {
      SrfArg(top_k),
      SrfArg(static_cast<uint32_t>(scoring_mode)),
      SrfArg(renormalize ? 1u : 0u),
      SrfArg(has_bias ? 1u : 0u),
      SrfArg::f32(routed_scale),
  };
  stream.tpc(kern,
             {TensorDesc::read(logits, logits_dtype, {num_experts, rows}),
              bias_desc,
              TensorDesc::write(out_weights, DType::FP32, {top_k, rows}),
              TensorDesc::write(out_ids, DType::INT32, {top_k, rows})},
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
                                   uint32_t rows, uint32_t cols) {
  const TpcKernel& k_quant = cache.load_aot("moe/moe_quant_bf16_to_fp8_ovf");
  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {SrfArg(0u)};  // conditional = 0 (unconditional HBM -> SRAM FP8 stage)
  stream.tpc(k_quant,
             {TensorDesc::read(in_bf16, DType::BF16, {cols, rows}),
              TensorDesc::read(in_bf16, DType::BF16, {1u, 1u}),
              TensorDesc::write(out_fp8, DType::FP8_143, {cols, rows}),
              TensorDesc::write(out_scale, DType::FP32, {1u, rows})},
             lp);
}

void scan_mxfp4_scales_internal(Stream& stream, KernelCache& cache,
                                AddrRef w13_scale, AddrRef w2_scale,
                                AddrRef flags13, AddrRef flags2,
                                uint32_t H, uint32_t I, uint32_t E) {
  const uint32_t N13 = 2u * I;
  const uint32_t f13_stride = ((div_ceil(N13, 256u) + 63u) & ~63u);
  const uint32_t f2_stride  = ((div_ceil(H, 256u) + 63u) & ~63u);
  const TpcKernel& k_scan = cache.load_aot("moe/moe_mxfp4_scan_scales");
  TpcLaunchParams lp = make_row_launch(E);
  stream.tpc(k_scan,
             {TensorDesc::read(w13_scale, DType::UINT8, {N13, H / 32u, E}),
              TensorDesc::read(w2_scale, DType::UINT8, {H, I / 32u, E}),
              TensorDesc::write(flags13, DType::INT32, {f13_stride, E}),
              TensorDesc::write(flags2, DType::INT32, {f2_stride, E})},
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
  if (qmode == MoeQuantMode::MXFP4) {
    return {
        // VPU up_act accesses Gate at n0 = 0..I and Up at n0 = I..2*I; require I % 256 == 0 for 4D.
        make_mxfp4_weight_desc(w13, N13, H, E, (I % 256u) == 0u),
        TensorDesc::read(w13_scale, DType::UINT8, {N13, H / 32u, E}),
        make_mxfp4_weight_desc(w2, H, I, E, true),
        TensorDesc::read(w2_scale, DType::UINT8, {H, I / 32u, E}),
    };
  }
  if (qmode == MoeQuantMode::BlockFP8_128) {
    return {
        TensorDesc::read(w13, DType::FP8_143, {N13, H, E}),
        TensorDesc::read(w13_scale, DType::FP32, {div_ceil(N13, 128u), div_ceil(H, 128u), E}),
        TensorDesc::read(w2, DType::FP8_143, {H, I, E}),
        TensorDesc::read(w2_scale, DType::FP32, {div_ceil(H, 128u), div_ceil(I, 128u), E}),
    };
  }
  return {
      TensorDesc::read(w13, DType::BF16, {N13, H, E}),
      TensorDesc::read(w13, DType::BF16, {1u, 1u, 1u}),
      TensorDesc::read(w2, DType::BF16, {H, I, E}),
      TensorDesc::read(w2, DType::BF16, {1u, 1u, 1u}),
  };
}

const char* moe_stream_up_kernel_name(MoeQuantMode qmode) {
  if (qmode == MoeQuantMode::MXFP4) return "moe/moe_stream_up_act_mxfp4";
  if (qmode == MoeQuantMode::BlockFP8_128) return "moe/moe_stream_up_act_fp8";
  return "moe/moe_stream_up_act_bf16";
}

const char* moe_stream_down_kernel_name(MoeQuantMode qmode) {
  if (qmode == MoeQuantMode::MXFP4) return "moe/moe_stream_down_acc_mxfp4";
  if (qmode == MoeQuantMode::BlockFP8_128) return "moe/moe_stream_down_acc_fp8";
  return "moe/moe_stream_down_acc_bf16";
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

  const TpcKernel& k_up   = cache.load_aot(moe_stream_up_kernel_name(cfg.quant_mode));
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
        SrfArg(4u),  // max_cnt=4 matches zero-spill register-only 256-col VPU MAC
        SrfArg(1u),  // layout_mode=1 compact row packing (exact P rows)
    };
    stream.tpc(k_group,
               {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                TensorDesc::write(ws_scratch, DType::INT32, {plan.scratch_elems}),
                TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                TensorDesc::write(ws_pair_map, DType::INT32, {K, T})},
               lp);
  }

  // 3. 24-core cyclic Gate+Up projection + fused gated activation -> inter_act [P, i_pad].
  const MoeWeightDescs wd = make_moe_weight_descs(
      cfg.quant_mode, w13, w13_scale, w2, w2_scale, H, I, E);
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.srfs = {
        SrfArg(static_cast<uint32_t>(cfg.act_mode)),
        SrfArg::f32(cfg.clamp_limit),
        SrfArg(kNumTpcCores),
    };
    if (is_mxfp4) {
      stream.tpc(k_up,
                 {TensorDesc::read(ws_x_buf, DType::FP8_143, {H, T}),
                  TensorDesc::read(ws_x_scale, DType::FP32, {1u, T}),
                  wd.w13,
                  wd.w13_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::write(ws_inter_act, DType::FP8_143, {plan.i_pad, plan.max_pairs}),
                  TensorDesc::write(ws_inter_scale, DType::FP32, {1u, n_ib, plan.max_pairs})},
                 lp);
    } else {
      stream.tpc(k_up,
                 {TensorDesc::read(ws_x_buf, DType::FP32, {H, T}),
                  wd.w13,
                  wd.w13_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::write(ws_inter_act, DType::FP32, {plan.i_pad, plan.max_pairs})},
                 lp);
    }
  }

  // 4. 24-core cyclic N-256 Down projection + fused routing weight scaling -> pair_out [P, h_pad] FP32.
  //    Reuses Region C ({x_buf, [x_scale], logits, scratch} are dead); HazardEngine tracks WAR cleanly.
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.srfs = {SrfArg(I), SrfArg(kNumTpcCores)};
    if (is_mxfp4) {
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

  // 5. 24-core deterministic token-parallel reduction over pair_out (+ fused residual) -> out [T, H].
  {
    const uint32_t n_hb = div_ceil(H, 256u);
    const uint32_t hb_per_tile = (T >= kNumTpcCores) ? n_hb : 1u;
    const uint32_t n_hb_tiles = div_ceil(n_hb, hb_per_tile);
    TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
    lp.srfs = {SrfArg(hb_per_tile), SrfArg(res_mode), SrfArg(K)};
    const TensorDesc res_desc = (res_mode == 2u)
        ? TensorDesc::read(residual, cfg.out_dtype, {H, T})
        : TensorDesc::read(ws_pair_out, DType::FP32, {1u, 1u});
    const TensorDesc out_desc = (res_mode == 1u)
        ? TensorDesc::read_write(out, cfg.out_dtype, {H, T})
        : TensorDesc::write(out, cfg.out_dtype, {H, T});
    stream.tpc(k_acc,
               {TensorDesc::read(ws_pair_out, DType::FP32, {plan.h_pad, plan.max_pairs}),
                TensorDesc::read(ws_pair_map, DType::INT32, {K, T}),
                res_desc,
                out_desc},
               lp);
  }
}

void run_moe_hybrid_mme_in_ws(Stream& stream, KernelCache& cache,
                              const MoePlan& plan,
                              AddrRef cold_base,
                              AddrRef hot_base,
                              AddrRef x_bf16,
                              AddrRef topk_ids, AddrRef topk_weights,
                              AddrRef w13, AddrRef w13_scale,
                              AddrRef w2, AddrRef w2_scale,
                              AddrRef residual, uint32_t res_mode,
                              AddrRef out,
                              bool emit_x_quant = true,
                              bool emit_mx4_scan = true) {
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
  const uint32_t V_max = plan.mme_num_tiles;
  const uint32_t B = plan.mme_chunk_experts;
  const uint32_t n_ib = div_ceil(I, 256u);
  const bool is_fp8   = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const bool uses_fp8_mme = is_fp8 || is_mxfp4;
  const bool prune_phase3 = uses_fp8_mme && plan.mme_zero_overflow;
  const DType mme_dt = uses_fp8_mme ? DType::FP8_143 : DType::BF16;
  const int64_t mme_elem_sz = uses_fp8_mme ? 1ll : 2ll;

  // Hot SRAM buffers (Region A metadata/scales, Phase 1 scratch, Phase 2 weight slots & chunk scales)
  const AddrRef ws_group_meta      = hot_base + static_cast<int64_t>(lay.group_meta_off);
  const AddrRef ws_pair_map        = hot_base + static_cast<int64_t>(lay.pair_map_off);
  const AddrRef ws_mme_tok         = hot_base + static_cast<int64_t>(lay.mme_tok_off);
  const AddrRef ws_mme_pair_slot   = hot_base + static_cast<int64_t>(lay.mme_pair_slot_off);
  const AddrRef ws_mme_tile_exp    = hot_base + static_cast<int64_t>(lay.mme_tile_exp_off);
  const AddrRef ws_mx4_flags13     = hot_base + static_cast<int64_t>(lay.mme_mx4_flags13_off);
  const AddrRef ws_mx4_flags2      = hot_base + static_cast<int64_t>(lay.mme_mx4_flags2_off);
  const AddrRef ws_x_scale         = hot_base + static_cast<int64_t>(lay.x_scale_off);
  const AddrRef ws_scratch         = hot_base + static_cast<int64_t>(lay.group_scratch_off);
  const AddrRef ws_w_slot0         = hot_base + static_cast<int64_t>(lay.mme_w_slot0_off);
  const AddrRef ws_w_slot1         = hot_base + static_cast<int64_t>(lay.mme_w_slot1_off);
  const AddrRef ws_chunk_act_scale = hot_base + static_cast<int64_t>(lay.mme_chunk_act_scale_off);
  const AddrRef ws_chunk_x_scale   = hot_base + static_cast<int64_t>(lay.mme_chunk_x_scale_off);
  const AddrRef ws_chunk_ce13      = hot_base + static_cast<int64_t>(lay.mme_chunk_ce13_off);
  const AddrRef ws_chunk_ce2       = hot_base + static_cast<int64_t>(lay.mme_chunk_ce2_off);

  // Cold HBM linear-streaming buffers (equals hot_base in single-domain SRAM or pure-HBM mode)
  const AddrRef ws_mme_x_fp8   = cold_base + static_cast<int64_t>(lay.mme_x_fp8_off);
  const AddrRef ws_out_acc     = cold_base + static_cast<int64_t>(lay.mme_out_acc_off);
  const AddrRef ws_chunk_act   = cold_base + static_cast<int64_t>(lay.mme_chunk_act_off);
  const AddrRef ws_chunk_x     = cold_base + static_cast<int64_t>(lay.mme_chunk_x_off);
  const AddrRef ws_chunk_gu    = cold_base + static_cast<int64_t>(lay.mme_chunk_gu_off);
  const AddrRef ws_chunk_dn    = cold_base + static_cast<int64_t>(lay.mme_chunk_dn_off);
  const AddrRef ws_inter_act   = cold_base + static_cast<int64_t>(lay.inter_act_off);
  const AddrRef ws_inter_scale = cold_base + static_cast<int64_t>(lay.inter_scale_off);
  const AddrRef ws_x_buf       = cold_base + static_cast<int64_t>(lay.x_buf_off);
  const AddrRef ws_pair_out    = cold_base + static_cast<int64_t>(lay.pair_out_off);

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
      quant_bf16_to_fp8_ws_internal(stream, cache, x_bf16, ws_mme_x_fp8, ws_x_scale, T, H);
    }
    // Pre-scan MXFP4 scales ONCE into Region A tile flags (if not already overlapped with Router GEMM)
    if (is_mxfp4 && emit_mx4_scan) {
      scan_mxfp4_scales_internal(stream, cache, w13_scale, w2_scale,
                                 ws_mx4_flags13, ws_mx4_flags2, H, I, E);
    }
    // 24-core parallel O(P/24) radix Virtual-Tile planner: decouples tile_m from V_max so both
    // large-batch natural and heavy Zipfian skew stay zero-overflow without inflating tile_m.
    const TpcKernel& k_vt_cnt = cache.load_aot("moe/moe_hybrid_vtile_count_i32");
    const TpcKernel& k_vt_asg = cache.load_aot("moe/moe_hybrid_vtile_assign_i32");
    const TpcKernel& k_vt_sct = cache.load_aot("moe/moe_hybrid_vtile_scatter_i32");
    const TpcKernel& k_vt_pm  = cache.load_aot("moe/moe_hybrid_pair_map_vtile_i32");
    const uint32_t e_stride   = ((E + 63u) & ~63u);
    const uint32_t t_per_core = div_ceil(T, kNumTpcCores);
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
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E)};
      stream.tpc(k_vt_cnt,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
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
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap), SrfArg(prune_phase3 ? 0u : 1u)};
      const TensorDesc ovf_map_desc = prune_phase3
          ? TensorDesc::read(ws_mme_tile_exp, DType::INT32, {1u})
          : TensorDesc::write(ws_pair_map, DType::INT32, {pair_stride, T});
      stream.tpc(k_vt_pm,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, V_max}),
                  TensorDesc::read(ws_part_off, DType::INT32, {e_stride, kNumTpcCores}),
                  TensorDesc::read(ws_exp_plan, DType::INT32, {2u, E}),
                  TensorDesc::write(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                  ovf_map_desc},
                 lp);
    }
    if (!prune_phase3) {
      const TpcKernel& k_vt_ovf = cache.load_aot("moe/moe_hybrid_ovf_pack_vtile_i32");
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_vt_ovf,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                  TensorDesc::write(ws_scratch, DType::INT32, {plan.scratch_elems}),
                  TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read_write(ws_pair_map, DType::INT32, {pair_stride, T})},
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
      TpcLaunchParams lp = make_row_launch(T);
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_rt_pm,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, E}),
                  TensorDesc::write(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                  TensorDesc::write(ws_pair_map, DType::INT32, {pair_stride, T})},
                 lp);
    }
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(cfg.local_begin), SrfArg(E), SrfArg(M_cap)};
      stream.tpc(k_rt_ovf,
                 {TensorDesc::read(topk_ids, DType::INT32, {K, T}),
                  TensorDesc::read(ws_mme_tok, DType::INT32, {tok_stride, E}),
                  TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                  TensorDesc::write(ws_scratch, DType::INT32, {plan.scratch_elems}),
                  TensorDesc::write(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::read_write(ws_pair_map, DType::INT32, {pair_stride, T})},
                 lp);
    }
  }

  // Phase 2: Chunked 2xMME batched GEMM (+ 2-slot SRAM dequant ping-pong for BlockFP8/MXFP4)
  const int64_t w13_e_bytes    = static_cast<int64_t>(N13) * H * mme_elem_sz;
  const int64_t w2_e_bytes     = static_cast<int64_t>(H) * I * mme_elem_sz;
  const int64_t x_slot_bytes   = static_cast<int64_t>(M_cap) * H * mme_elem_sz;
  const int64_t gu_slot_bytes  = static_cast<int64_t>(M_cap) * N13 * 4ll;
  const int64_t act_slot_bytes = static_cast<int64_t>(M_cap) * I * mme_elem_sz;
  const int64_t dn_slot_bytes  = static_cast<int64_t>(M_cap) * H * 4ll;

  const uint32_t f13_stride = ((div_ceil(N13, 256u) + 63u) & ~63u);
  const uint32_t f2_stride  = ((div_ceil(H, 256u) + 63u) & ~63u);

  auto emit_weight_deq = [&](AddrRef w_q, AddrRef w_sc, AddrRef tile_flags, uint32_t flags_stride,
                             uint32_t N, uint32_t Kdim,
                             AddrRef dst_w, AddrRef dst_ce, uint32_t v_start, uint32_t v_cnt) {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    if (is_mxfp4) {
      lp.srfs = {SrfArg(v_start), SrfArg(v_cnt), SrfArg(1u)};
      stream.tpc(*k_deq,
                 {make_mxfp4_weight_desc(w_q, N, Kdim, E, true),
                  TensorDesc::read(w_sc, DType::UINT8, {N, Kdim / 32u, E}),
                  TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u}),
                  TensorDesc::read(tile_flags, DType::INT32, {flags_stride, E}),
                  TensorDesc::write(dst_w, DType::FP8_143, {N, Kdim, v_cnt}),
                  TensorDesc::write(dst_ce, DType::FP32, {N, v_cnt})},
                 lp);
    } else {
      lp.srfs = {SrfArg(v_start), SrfArg(v_cnt)};
      stream.tpc(*k_deq,
                 {TensorDesc::read(w_q, DType::FP8_143, {N, Kdim, E}),
                  TensorDesc::read(w_sc, DType::FP32, {div_ceil(N, 128u), div_ceil(Kdim, 128u), E}),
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
  // MME group and next chunk's w13[0] prefetch with the last w2 MME group (eliminating 15/16
  // mid-layer dequant cold-start/drain bubbles with zero extra SRAM or ops!).
  const bool use_deq_ping_pong = uses_fp8_mme && (lay.mme_w_slot1_off != lay.mme_w_slot0_off);
  uint32_t w_slot = 0u;
  auto slot_addr = [&](uint32_t s) -> AddrRef { return (s & 1u) ? ws_w_slot1 : ws_w_slot0; };
  if (use_deq_ping_pong) {
    emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, N13, H, ws_w_slot0, ws_chunk_ce13,
                    0u, std::min(plan.mme_deq_w13_grp, std::min(B, V_max)));
  }

  for (uint32_t e0 = 0u; e0 < V_max; e0 += B) {
    const uint32_t b_len = std::min(B, V_max - e0);
    const uint32_t rows_c = b_len * M_cap;

    // 2a. 24-core contiguous-row input gather -> ws_chunk_x (+ ws_chunk_x_scale for zero-BF16 FP8 MME)
    {
      TpcLaunchParams lp = make_row_launch(rows_c);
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
      stream.gemm(g1);
    } else if (!use_deq_ping_pong) {
      const uint32_t grp = plan.mme_deq_w13_grp;
      for (uint32_t b = 0u; b < b_len; b += grp) {
        const uint32_t cur_cnt = std::min(grp, b_len - b);
        emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, N13, H, ws_w_slot0,
                        ws_chunk_ce13 + static_cast<int64_t>(b) * N13 * 4ll, e0 + b, cur_cnt);
        GemmParams g1{};
        g1.addr_a = ws_chunk_x + static_cast<int64_t>(b) * x_slot_bytes;
        g1.addr_b = ws_w_slot0;
        g1.addr_c = ws_chunk_gu + static_cast<int64_t>(b) * gu_slot_bytes;
        g1.M = M_cap; g1.N = N13; g1.K = H;
        g1.dtype_in = mme_dt; g1.dtype_out = DType::FP32; g1.trans_b = false;
        g1.batch = cur_cnt;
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
          emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, N13, H, nxt_w,
                          ws_chunk_ce13 + static_cast<int64_t>(b + grp) * N13 * 4ll,
                          e0 + b + grp, std::min(grp, b_len - (b + grp)));
        } else {
          // Cross-stage prefetch: overlap chunk's first w2 dequant with final w13 MME GEMMs!
          emit_weight_deq(w2, w2_scale, ws_mx4_flags2, f2_stride, H, I, nxt_w, ws_chunk_ce2, e0,
                          std::min(w2_grp, b_len));
        }
        GemmParams g1{};
        g1.addr_a = ws_chunk_x + static_cast<int64_t>(b) * x_slot_bytes;
        g1.addr_b = cur_w;
        g1.addr_c = ws_chunk_gu + static_cast<int64_t>(b) * gu_slot_bytes;
        g1.M = M_cap; g1.N = N13; g1.K = H;
        g1.dtype_in = mme_dt; g1.dtype_out = DType::FP32; g1.trans_b = false;
        g1.batch = cur_cnt;
        stream.gemm(g1);
        w_slot ^= 1u;
      }
    }

    // 2c. 24-core fused gated activation: ws_chunk_gu FP32 -> ws_chunk_act (FP8_143 or BF16)
    {
      TpcLaunchParams lp = make_row_launch(rows_c);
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
    //     Reuses dead ws_chunk_x + ws_chunk_gu; HazardEngine tracks WAR cleanly.
    if (!uses_fp8_mme) {
      GemmParams g2{};
      g2.addr_a = ws_chunk_act;
      g2.addr_b = w2 + static_cast<int64_t>(e0) * w2_e_bytes;
      g2.addr_c = ws_chunk_dn;
      g2.M = M_cap; g2.N = H; g2.K = I;
      g2.dtype_in = DType::BF16; g2.dtype_out = DType::FP32; g2.trans_b = false;
      g2.batch = b_len;
      stream.gemm(g2);
    } else if (!use_deq_ping_pong) {
      const uint32_t grp = plan.mme_deq_w2_grp;
      for (uint32_t b = 0u; b < b_len; b += grp) {
        const uint32_t cur_cnt = std::min(grp, b_len - b);
        emit_weight_deq(w2, w2_scale, ws_mx4_flags2, f2_stride, H, I, ws_w_slot0,
                        ws_chunk_ce2 + static_cast<int64_t>(b) * H * 4ll, e0 + b, cur_cnt);
        GemmParams g2{};
        g2.addr_a = ws_chunk_act + static_cast<int64_t>(b) * act_slot_bytes;
        g2.addr_b = ws_w_slot0;
        g2.addr_c = ws_chunk_dn + static_cast<int64_t>(b) * dn_slot_bytes;
        g2.M = M_cap; g2.N = H; g2.K = I;
        g2.dtype_in = mme_dt; g2.dtype_out = DType::FP32; g2.trans_b = false;
        g2.batch = cur_cnt;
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
          emit_weight_deq(w2, w2_scale, ws_mx4_flags2, f2_stride, H, I, nxt_w,
                          ws_chunk_ce2 + static_cast<int64_t>(b + grp) * H * 4ll,
                          e0 + b + grp, std::min(grp, b_len - (b + grp)));
        } else if (e0 + B < V_max) {
          // Cross-chunk prefetch: overlap next chunk's first w13 dequant with final w2 MME GEMMs!
          const uint32_t nxt_b_len = std::min(B, V_max - (e0 + B));
          emit_weight_deq(w13, w13_scale, ws_mx4_flags13, f13_stride, N13, H, nxt_w, ws_chunk_ce13,
                          e0 + B, std::min(w13_grp, nxt_b_len));
        }
        GemmParams g2{};
        g2.addr_a = ws_chunk_act + static_cast<int64_t>(b) * act_slot_bytes;
        g2.addr_b = cur_w;
        g2.addr_c = ws_chunk_dn + static_cast<int64_t>(b) * dn_slot_bytes;
        g2.M = M_cap; g2.N = H; g2.K = I;
        g2.dtype_in = mme_dt; g2.dtype_out = DType::FP32; g2.trans_b = false;
        g2.batch = cur_cnt;
        stream.gemm(g2);
        w_slot ^= 1u;
      }
    }

    // 2e. Deterministic token-parallel weighted scatter-accumulate
    const bool is_first = (e0 == 0u);
    const bool is_last  = (e0 + b_len >= V_max);
    if (!is_last) {
      TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
      lp.srfs = {
          SrfArg(e0 * M_cap),
          SrfArg((e0 + b_len) * M_cap),
          SrfArg(is_first ? 1u : 0u),
          SrfArg(hb_per_tile),
      };
      if (uses_fp8_mme) lp.srfs.push_back(SrfArg(M_cap));
      const TensorDesc acc_desc = is_first
          ? TensorDesc::write(ws_out_acc, DType::FP32, {H, T})
          : TensorDesc::read_write(ws_out_acc, DType::FP32, {H, T});
      if (uses_fp8_mme) {
        stream.tpc(k_sc_acc,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                    acc_desc,
                    TensorDesc::read(ws_chunk_act_scale, DType::FP32, {1u, rows_c}),
                    TensorDesc::read(ws_chunk_ce2, DType::FP32, {H, b_len}),
                    TensorDesc::read(ws_mme_tile_exp, DType::INT32, {V_max + 2u})},
                   lp);
      } else {
        stream.tpc(k_sc_acc,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                    acc_desc},
                   lp);
      }
    } else {
      // Emit conditional x backup BEFORE scatter_final writes `out` when Phase 3 VPU uses FP32
      // x_buf (BF16 / unpruned BlockFP8). Pruned zero-overflow plans and MXFP4 need no backup.
      if (!is_mxfp4 && !prune_phase3) {
        const TpcKernel& k_cast_ovf = cache.load_aot("moe/moe_cast_bf16_to_f32_ovf");
        TpcLaunchParams lp_c = make_row_launch(T);
        stream.tpc(k_cast_ovf,
                   {TensorDesc::read(x_bf16, DType::BF16, {H, T}),
                    TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                    TensorDesc::write(ws_x_buf, DType::FP32, {H, T})},
                   lp_c);
      }

      TpcLaunchParams lp = make_2d_tile_launch(n_hb_tiles, T);
      lp.srfs = {
          SrfArg(e0 * M_cap),
          SrfArg((e0 + b_len) * M_cap),
          SrfArg(is_first ? 1u : 0u),
          SrfArg(hb_per_tile),
      };
      if (uses_fp8_mme) lp.srfs.push_back(SrfArg(M_cap));
      lp.srfs.push_back(SrfArg(res_mode));
      const TensorDesc acc_desc = is_first
          ? TensorDesc::read(ws_chunk_dn, DType::FP32, {1u, 1u})
          : TensorDesc::read(ws_out_acc, DType::FP32, {H, T});
      const TensorDesc res_desc = (res_mode == 2u)
          ? TensorDesc::read(residual, cfg.out_dtype, {H, T})
          : TensorDesc::read(ws_chunk_dn, DType::FP32, {1u, 1u});
      const TensorDesc out_desc = (res_mode == 1u)
          ? TensorDesc::read_write(out, cfg.out_dtype, {H, T})
          : TensorDesc::write(out, cfg.out_dtype, {H, T});
      if (uses_fp8_mme) {
        stream.tpc(k_sc_fin,
                   {TensorDesc::read(ws_chunk_dn, DType::FP32, {H, rows_c}),
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}),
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
                    TensorDesc::read(ws_mme_pair_slot, DType::INT32, {pair_stride, T}),
                    TensorDesc::read(topk_weights, DType::FP32, {K, T}),
                    acc_desc,
                    res_desc,
                    out_desc},
                   lp);
      }
    }
  }

  // Phase 3: Zero-Drop VPU Overflow Fallback — completely pruned (0 ops, 0 bytes) when
  // `plan.mme_zero_overflow` mathematically guarantees zero overflow across all valid routes!
  if (prune_phase3) {
    return;
  }

  const TpcKernel& k_up   = cache.load_aot(moe_stream_up_kernel_name(cfg.quant_mode));
  const TpcKernel& k_down = cache.load_aot(moe_stream_down_kernel_name(cfg.quant_mode));
  const TpcKernel& k_acc = cache.load_aot(
      cfg.out_dtype == DType::FP32 ? "moe/moe_group_acc_f32" : "moe/moe_group_acc_bf16");
  const MoeWeightDescs wd = make_moe_weight_descs(
      cfg.quant_mode, w13, w13_scale, w2, w2_scale, H, I, E);
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.srfs = {SrfArg(static_cast<uint32_t>(cfg.act_mode)), SrfArg::f32(cfg.clamp_limit), SrfArg(kNumTpcCores)};
    if (is_mxfp4) {
      stream.tpc(k_up,
                 {TensorDesc::read(ws_x_buf, DType::FP8_143, {H, T}),
                  TensorDesc::read(ws_x_scale, DType::FP32, {1u, T}),
                  wd.w13,
                  wd.w13_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::write(ws_inter_act, DType::FP8_143, {plan.i_pad, plan.max_pairs}),
                  TensorDesc::write(ws_inter_scale, DType::FP32, {1u, n_ib, plan.max_pairs})},
                 lp);
    } else {
      stream.tpc(k_up,
                 {TensorDesc::read(ws_x_buf, DType::FP32, {H, T}),
                  wd.w13,
                  wd.w13_sc,
                  TensorDesc::read(ws_group_meta, DType::INT32, {64u, plan.max_groups}),
                  TensorDesc::write(ws_inter_act, DType::FP32, {plan.i_pad, plan.max_pairs})},
                 lp);
    }
  }
  {
    TpcLaunchParams lp{};
    lp.grid = {kNumTpcCores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.srfs = {SrfArg(I), SrfArg(kNumTpcCores)};
    if (is_mxfp4) {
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
    lp.srfs = {SrfArg(hb_per_tile), SrfArg(1u), SrfArg(K)};  // res_mode = 1 (in-place additive overflow merge)
    stream.tpc(k_acc,
               {TensorDesc::read(ws_pair_out, DType::FP32, {plan.h_pad, plan.max_pairs}),
                TensorDesc::read(ws_pair_map, DType::INT32, {pair_stride, T}),
                TensorDesc::read(ws_pair_out, DType::FP32, {1u, 1u}),
                TensorDesc::read_write(out, cfg.out_dtype, {H, T})},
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
  const size_t aligned_off = (arena.used() + align - 1u) & ~(align - 1u);
  return aligned_off <= arena.capacity() && (arena.capacity() - aligned_off) >= bytes;
}

struct MoeWorkspaceBases {
  AddrRef cold{};
  AddrRef hot{};
};

MoeWorkspaceBases resolve_moe_workspace_bases(SramArena& sram, const MoePlan& plan,
                                              AddrRef hbm_workspace, const char* where) {
  if (plan.fits_in_sram && sram_can_fit_aligned(sram, plan.workspace_bytes, 256u)) {
    const AddrRef s = AddrRef(sram.alloc(plan.workspace_bytes, 256u));
    return {s, s};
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
          "re-plan with MoePlan::plan(cfg, sram.remaining())");
    }
    return {hbm_workspace, AddrRef(sram.alloc(plan.sram_workspace_bytes, 256u))};
  }
  if (has_addr(hbm_workspace)) {
    return {hbm_workspace, hbm_workspace};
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
                        AddrRef hbm_workspace) {
  if (!has_addr(x_bf16) || !has_addr(topk_ids) || !has_addr(topk_weights) || !has_addr(out)) {
    throw std::invalid_argument("moe_routed_experts: null device address");
  }
  validate_moe_weights(plan, w13, w13_scale, w2, w2_scale, "moe_routed_experts");

  const size_t sram_mark = sram.mark();
  struct SramGuard {
    SramArena& arena;
    size_t mark;
    ~SramGuard() { arena.restore(mark); }
  } guard{sram, sram_mark};

  const MoeWorkspaceBases ws =
      resolve_moe_workspace_bases(sram, plan, hbm_workspace, "moe_routed_experts");

  if (plan.resolved_mode == MoeExecMode::HybridMme) {
    run_moe_hybrid_mme_in_ws(stream, cache, plan, ws.cold, ws.hot, x_bf16,
                             topk_ids, topk_weights, w13, w13_scale, w2, w2_scale,
                             AddrRef{}, 0u, out);
  } else {
    run_moe_routed_experts_in_ws(stream, cache, plan, ws.cold, x_bf16,
                                 topk_ids, topk_weights, w13, w13_scale, w2, w2_scale,
                                 AddrRef{}, 0u, out, /*emit_x_cast=*/true);
  }
}

void moe_block(Stream& stream, KernelCache& cache, SramArena& sram,
               const MoePlan& plan,
               AddrRef x_bf16,
               AddrRef w_router_bf16, AddrRef correction_bias,
               AddrRef w13, AddrRef w13_scale,
               AddrRef w2, AddrRef w2_scale,
               AddrRef residual, AddrRef out,
               AddrRef hbm_workspace) {
  if (!has_addr(x_bf16) || !has_addr(w_router_bf16) || !has_addr(out)) {
    throw std::invalid_argument("moe_block: null device address");
  }
  if ((plan.cfg.hidden_dim % 8u) != 0u) {
    throw std::invalid_argument(
        "moe_block: hidden_dim must be a multiple of 8 for Router BF16 MME GEMM");
  }
  validate_moe_weights(plan, w13, w13_scale, w2, w2_scale, "moe_block");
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
  const AddrRef ws_logits     = ws.hot + static_cast<int64_t>(lay.logits_off);
  const AddrRef ws_x_buf      = ws.cold + static_cast<int64_t>(lay.x_buf_off);
  const AddrRef ws_x_scale    = ws.hot + static_cast<int64_t>(lay.x_scale_off);
  const AddrRef ws_topk_w     = ws.hot + static_cast<int64_t>(lay.topk_weights_off);
  const AddrRef ws_topk_ids   = ws.hot + static_cast<int64_t>(lay.topk_ids_off);
  const AddrRef ws_group_meta = ws.hot + static_cast<int64_t>(lay.group_meta_off);
  const AddrRef ws_pair_map   = ws.hot + static_cast<int64_t>(lay.pair_map_off);

  // T == 1 VpuStreaming fused decode fast path:
  //   1. 24-core TPC Router GEMV + fused x_bf16 SRAM staging (FP8_143+scale or FP32)
  //   2. 1-core fused TopK + T=1 direct group_meta/pair_map (skips moe_group_pairs_i32!)
  //   3. 24-core up_act -> down_acc -> group_acc (+ residual)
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
      scan_mxfp4_scales_internal(stream, cache, w13_scale, w2_scale,
                                 ws_mx4_flags13, ws_mx4_flags2,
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
    run_moe_hybrid_mme_in_ws(stream, cache, plan, ws.cold, ws.hot, x_bf16,
                             ws_topk_ids, ws_topk_w, w13, w13_scale, w2, w2_scale,
                             residual, res_mode, out,
                             /*emit_x_quant=*/false, /*emit_mx4_scan=*/false);
  } else {
    run_moe_routed_experts_in_ws(stream, cache, plan, ws.cold, x_bf16,
                                 ws_topk_ids, ws_topk_w, w13, w13_scale, w2, w2_scale,
                                 residual, res_mode, out, /*emit_x_cast=*/false);
  }
}

}  // namespace gaudirt::ops
