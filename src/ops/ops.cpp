// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"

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
                                         size_t& mme_acts) {
  const auto& cfg = plan.cfg;
  const uint32_t d = cfg.head_dim;
  const uint32_t tk = plan.tile_k;
  const uint32_t G = plan.gqa_group_size;
  const uint32_t max_kv_g = plan.head_groups_per_pass;

  for (uint32_t hk_base = 0u; hk_base < cfg.num_kv_heads; hk_base += max_kv_g) {
    const uint32_t cur_kv_heads = std::min(max_kv_g, cfg.num_kv_heads - hk_base);

    for (uint32_t qt = 0u; qt < plan.q_tiles.size(); ++qt) {
      const uint32_t cur_q = plan.q_tiles[qt].len;
      const uint32_t folded_m = G * cur_q;
      const auto kv_win = plan.active_kv_tile_range(qt);
      const uint32_t n_kt = kv_win.count();
      const bool multi_kv_tile = (n_kt > 1u);

      tpc_ops += 2u + static_cast<size_t>(n_kt) * (3u + (multi_kv_tile ? 1u : 0u));

      // Use 256B-aligned dummy addresses matching SRAM tile alignment to obtain the
      // exact hardware activation count from the MME descriptor generator.
      GemmParams qk{};
      qk.addr_a = 0x100000ull; qk.addr_b = 0x200000ull; qk.addr_c = 0x300000ull;
      qk.M = folded_m; qk.N = tk; qk.K = d;
      qk.dtype_in = DType::BF16; qk.dtype_out = DType::FP32;
      qk.trans_b = true;
      qk.batch = cur_kv_heads;
      qk.stride_a = static_cast<int64_t>(folded_m) * d;
      qk.stride_b = static_cast<int64_t>(tk) * d;
      qk.stride_c = static_cast<int64_t>(folded_m) * tk;

      GemmParams pv{};
      pv.addr_a = 0x100000ull; pv.addr_b = 0x200000ull; pv.addr_c = 0x300000ull;
      pv.M = folded_m; pv.N = d; pv.K = tk;
      pv.dtype_in = DType::BF16; pv.dtype_out = DType::FP32;
      pv.trans_b = false;
      pv.batch = cur_kv_heads;
      pv.stride_a = static_cast<int64_t>(folded_m) * tk;
      pv.stride_b = static_cast<int64_t>(tk) * d;
      pv.stride_c = static_cast<int64_t>(folded_m) * d;

      const size_t acts_per_kv = count_gemm_activations(qk) + count_gemm_activations(pv);
      mme_acts += static_cast<size_t>(n_kt) * acts_per_kv;
    }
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
                             bool check_capture_budget = true) {
  const auto& cfg = plan.cfg;
  if (!has_addr(q) || !has_addr(k_or_kcache) || !has_addr(v_or_vcache) || !has_addr(out)) {
    throw std::invalid_argument("SRAM Attention: null device address");
  }
  if (check_capture_budget && stream.is_capturing()) {
    size_t need_tpc = 0u, need_mme = 0u;
    accumulate_sram_attention_hw_budget(plan, need_tpc, need_mme);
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

  for (uint32_t hk_base = 0u; hk_base < cfg.num_kv_heads; hk_base += max_kv_g) {
    const uint32_t cur_kv_heads = std::min(max_kv_g, cfg.num_kv_heads - hk_base);
    const uint32_t cur_q_heads = cur_kv_heads * G;
    const uint32_t hq_base = hk_base * G;

    for (uint32_t qt = 0u; qt < plan.q_tiles.size(); ++qt) {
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

}  // namespace

// =============================================================================
// Generic Codegen Kernel Launchers
// =============================================================================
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

  launch_pointwise(
      stream, cache, spec,
      {TensorDesc::read(gate_up, dtype, {inter_dim * 2u, rows})},
      {TensorDesc::write(out, dtype, {inter_dim, rows})},
      rows, inter_dim);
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

  std::vector<TensorDesc> inputs;
  inputs.reserve(4);
  inputs.push_back(TensorDesc::read(gate_up_raw, in_dtype, {inter_dim * 2u, rows}));
  if (use_rs) inputs.push_back(TensorDesc::read(row_scale, DType::FP32, {1u, rows}));
  if (use_cs) {
    inputs.push_back(TensorDesc::read(col_scale, DType::FP32, {inter_dim}));
    inputs.push_back(TensorDesc::read(
        col_scale + static_cast<int64_t>(inter_dim) * 4ll, DType::FP32, {inter_dim}));
  }

  launch_pointwise(
      stream, cache, spec, inputs,
      {TensorDesc::write(out, out_dtype, {inter_dim, rows})},
      rows, inter_dim);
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

  launch_pointwise(
      stream, cache, spec,
      {TensorDesc::read(gate_up, dtype, {inter_dim * 2u, rows})},
      {TensorDesc::write(out, dtype, {inter_dim, rows})},
      rows, inter_dim);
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

  launch_pointwise(
      stream, cache, spec,
      {TensorDesc::read(gate_up, dtype, {inter_dim * 2u, rows})},
      {TensorDesc::write(out, dtype, {inter_dim, rows})},
      rows, inter_dim,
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

  const Access out_access =
      (same_addr(out, a) || same_addr(out, b_in)) ? Access::ReadWrite : Access::Write;
  launch_pointwise(
      stream, cache, spec,
      {TensorDesc::read(a, dtype, {cols, rows}),
       TensorDesc::read(b_in, dtype, {cols, rows})},
      {TensorDesc::contiguous(out, dtype, out_access, {cols, rows})},
      rows, cols);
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

  std::vector<TensorDesc> inputs;
  inputs.reserve(5);
  inputs.push_back(TensorDesc::read(x, in_dtype, {cols, rows}));
  if (use_rs) inputs.push_back(TensorDesc::read(row_scale, DType::FP32, {1u, rows}));
  if (use_cs) inputs.push_back(TensorDesc::read(col_scale, DType::FP32, {cols}));
  if (use_bias) inputs.push_back(TensorDesc::read(bias, bias_dtype, {cols}));
  if (use_res) inputs.push_back(TensorDesc::read(residual, out_dtype, {cols, rows}));

  const Access out_access =
      (same_addr(out, x) || (use_res && same_addr(out, residual))) ? Access::ReadWrite
                                                                   : Access::Write;
  launch_pointwise(
      stream, cache, spec, inputs,
      {TensorDesc::contiguous(out, out_dtype, out_access, {cols, rows})},
      rows, cols);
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

  const Access out_access = same_addr(out, in) ? Access::ReadWrite : Access::Write;
  launch_row_reduce(
      stream, cache, spec,
      {TensorDesc::read(in, in_dtype, {cols, rows})},
      {TensorDesc::contiguous(out, out_dtype, out_access, {cols, rows})},
      rows);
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

    // Fuse sum_sq(x) and absmax(x * (gamma + woff)) into ONE Stage-1 reduction pass
    // (inv_rms > 0 is row-uniform, so absmax(x * inv_rms * g) == absmax(x * g) * inv_rms),
    // cutting HBM passes from 3 -> 2 and hoisting inv_scale = inv_rms * rcp(scale).
    Val sum_sq = b.reduce_sum_sq(vx);
    Val scaled_x = b.mul(vx, b.add(vg, s_woff));
    Val raw_absmax = b.reduce_absmax(scaled_x);

    Val inv_rms = b.rsqrt(b.add(b.mul(sum_sq, b.inv_cols()), s_eps));
    Val absmax = b.mul(raw_absmax, inv_rms);
    Val scale = b.max(b.mul(absmax, s_inv_fp8_max), b.constant(1.0e-30f));
    Val inv_scale = b.mul(inv_rms, b.rcp(scale));
    Val q = b.clamp(b.mul(scaled_x, inv_scale), b.neg(s_fp8_max), s_fp8_max);

    b.output_2d(q, DType::FP8_143);
    b.output_row_scalar(scale, DType::FP32);
    return b.build();
  });

  launch_row_reduce(
      stream, cache, spec,
      {TensorDesc::read(x, DType::BF16, {cols, rows}),
       TensorDesc::read(gamma, DType::BF16, {cols})},
      {TensorDesc::write(out_fp8, DType::FP8_143, {cols, rows}),
       TensorDesc::write(out_row_scale, DType::FP32, {1u, rows})},
      rows,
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
      stream, cache, spec,
      {TensorDesc::read(x, DType::BF16, {cols, rows}),
       TensorDesc::read(gamma, DType::BF16, {cols})},
      {TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows})},
      rows,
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
      stream, cache, spec,
      {TensorDesc::read(x, DType::BF16, {cols, rows}),
       TensorDesc::read(residual, DType::BF16, {cols, rows}),
       TensorDesc::read(gamma, DType::BF16, {cols})},
      {TensorDesc::contiguous(residual_out, DType::BF16, res_access, {cols, rows}),
       TensorDesc::contiguous(norm_out, DType::BF16, norm_access, {cols, rows})},
      rows,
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
      stream, cache, spec,
      {TensorDesc::read(x, DType::BF16, {cols, rows}),
       TensorDesc::read(gate, DType::BF16, {cols, rows}),
       TensorDesc::read(gamma, gamma_dt, {cols})},
      {TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows})},
      rows,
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
                      uint32_t head_dim, uint32_t max_slots) {
  check_tpc_dim_i32(num_tokens, "kv_store_inplace", "num_tokens");
  check_tpc_dim_i32(num_kv_heads, "kv_store_inplace", "num_kv_heads");
  check_tpc_dim_i32(head_dim, "kv_store_inplace", "head_dim");
  check_tpc_dim_i32(max_slots, "kv_store_inplace", "max_slots");
  const TpcKernel& kern = cache.load_aot("attention/kv_store_inplace_bf16");
  TpcLaunchParams lp = make_2d_tile_launch(num_kv_heads, num_tokens);
  stream.tpc(kern,
             {TensorDesc::read(key, DType::BF16, {head_dim, num_kv_heads, num_tokens}),
              TensorDesc::read(value, DType::BF16, {head_dim, num_kv_heads, num_tokens}),
              TensorDesc::read(slots, DType::INT32, {num_tokens}),
              TensorDesc::read_write(k_cache, DType::BF16, {head_dim, num_kv_heads, max_slots}),
              TensorDesc::read_write(v_cache, DType::BF16, {head_dim, num_kv_heads, max_slots})},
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

}  // namespace gaudirt::ops
