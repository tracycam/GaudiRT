// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaudirt::ops {

namespace {

constexpr uint32_t kNumTpcCores = 24u;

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

TpcLaunchParams make_row_launch(uint32_t rows, uint32_t prefer_mult = 1u) {
  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  // Gaudi2 TPC ARC firmware dispatches at most 1 box per TPC core (24 boxes max).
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
  // Strictly guarantee ceil(dim0 / box0) * ceil(dim1 / box1) <= 24 Gaudi2 TPC cores.
  if (dim1 >= kNumTpcCores) {
    lp.box = {dim0, div_ceil(dim1, kNumTpcCores), 1u, 1u, 1u};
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

void run_sram_attention_core(Stream& stream, KernelCache& cache, SramArena& sram,
                             const AttentionPlan& plan,
                             AddrRef q,
                             bool is_paged,
                             AddrRef k_or_kcache,
                             AddrRef v_or_vcache,
                             AddrRef gather_indices,
                             uint32_t max_slots,
                             AddrRef out) {
  const auto& cfg = plan.cfg;
  if (!has_addr(q) || !has_addr(k_or_kcache) || !has_addr(v_or_vcache) || !has_addr(out)) {
    throw std::invalid_argument("SRAM Attention: null device address");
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
  const TpcKernel& k_softmax = cache.load_aot("attention/sram_online_softmax_bf16");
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
  const uint32_t max_tq = plan.tile_q;
  const uint32_t G = plan.gqa_group_size;
  const uint32_t max_kv_g = plan.head_groups_per_pass;
  const uint32_t max_qh = max_kv_g * G;
  const bool need_running = (plan.kv_tiles.size() > 1u);

  const SramSlice q_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * d * 2u, 256u);
  const SramSlice k_sram = sram.alloc(static_cast<size_t>(max_kv_g) * tk * d * 2u, 256u);
  const SramSlice v_sram = sram.alloc(static_cast<size_t>(max_kv_g) * tk * d * 2u, 256u);
  const SramSlice scores_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * tk * 4u, 256u);
  const SramSlice probs_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * tk * 2u, 256u);
  const SramSlice tile_pv_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * d * 4u, 256u);
  const SramSlice tile_max_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * 4u, 256u);
  const SramSlice tile_sum_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * 4u, 256u);

  SramSlice run_acc_sram{};
  SramSlice run_max_sram{};
  SramSlice run_sum_sram{};
  if (need_running) {
    run_acc_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * d * 4u, 256u);
    run_max_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * 4u, 256u);
    run_sum_sram = sram.alloc(static_cast<size_t>(max_qh) * max_tq * 4u, 256u);
  }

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
    if (cap64 > UINT32_MAX) {
      throw std::invalid_argument("paged_attention_sram: max_slots * num_kv_heads exceeds u32");
    }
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

  for (uint32_t hk_base = 0u; hk_base < cfg.num_kv_heads; hk_base += max_kv_g) {
    const uint32_t cur_kv_heads = std::min(max_kv_g, cfg.num_kv_heads - hk_base);
    const uint32_t cur_q_heads = cur_kv_heads * G;
    const uint32_t hq_base = hk_base * G;

    for (uint32_t qt = 0u; qt < plan.q_tiles.size(); ++qt) {
      const auto& qr = plan.q_tiles[qt];
      const uint32_t cur_q = qr.len;
      const uint32_t active_kv_tiles = plan.active_kv_tiles_for_q_tile(qt);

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

      for (uint32_t kt = 0u; kt < active_kv_tiles; ++kt) {
        const auto& kr = plan.kv_tiles[kt];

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
        //    GQA uses hardware stride_b = 0 broadcast per KV head with zero K duplication.
        if (G == 1u) {
          GemmParams gp{};
          gp.addr_a = q_sram;
          gp.addr_b = k_sram;
          gp.addr_c = scores_sram;
          gp.M = cur_q;
          gp.N = tk;
          gp.K = d;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::FP32;
          gp.trans_b = true;
          gp.batch = cur_q_heads;
          gp.stride_a = static_cast<int64_t>(cur_q) * d;
          gp.stride_b = static_cast<int64_t>(tk) * d;
          gp.stride_c = static_cast<int64_t>(cur_q) * tk;
          stream.gemm(gp);
        } else {
          for (uint32_t g = 0u; g < cur_kv_heads; ++g) {
            const int64_t q_off = static_cast<int64_t>(g) * G * cur_q * d * 2ll;
            const int64_t k_off = static_cast<int64_t>(g) * tk * d * 2ll;
            const int64_t s_off = static_cast<int64_t>(g) * G * cur_q * tk * 4ll;
            GemmParams gp{};
            gp.addr_a = AddrRef(q_sram) + q_off;
            gp.addr_b = AddrRef(k_sram) + k_off;
            gp.addr_c = AddrRef(scores_sram) + s_off;
            gp.M = cur_q;
            gp.N = tk;
            gp.K = d;
            gp.dtype_in = DType::BF16;
            gp.dtype_out = DType::FP32;
            gp.trans_b = true;
            gp.batch = G;
            gp.stride_a = static_cast<int64_t>(cur_q) * d;
            gp.stride_b = 0;  // Hardware GQA broadcast across G query heads
            gp.stride_c = static_cast<int64_t>(cur_q) * tk;
            stream.gemm(gp);
          }
        }

        // 4. 24xTPC Online Softmax in SRAM: FP32 scores -> BF16 probs + tile_max + tile_sum.
        {
          TpcLaunchParams lp = make_2d_tile_launch(cur_q, cur_q_heads);
          lp.srfs = {
              SrfArg::f32(plan.effective_scale),
              SrfArg::f32(cfg.softcap),
              SrfArg(cfg.q_start_offset + qr.start),
              SrfArg(kr.start),
              SrfArg(kr.len),
              SrfArg(cfg.causal ? 1u : 0u),
          };
          stream.tpc(k_softmax,
                     {TensorDesc::read(scores_sram, DType::FP32, {tk, cur_q, cur_q_heads}),
                      TensorDesc::write(probs_sram, DType::BF16, {tk, cur_q, cur_q_heads}),
                      TensorDesc::write(tile_max_sram, DType::FP32, {1u, cur_q, cur_q_heads}),
                      TensorDesc::write(tile_sum_sram, DType::FP32, {1u, cur_q, cur_q_heads})},
                     lp);
        }

        // 5. MME 3D BMM in 48 MiB SRAM: tile_pv = probs_sram @ V_sram (BF16 -> FP32).
        if (G == 1u) {
          GemmParams gp{};
          gp.addr_a = probs_sram;
          gp.addr_b = v_sram;
          gp.addr_c = tile_pv_sram;
          gp.M = cur_q;
          gp.N = d;
          gp.K = tk;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::FP32;
          gp.trans_b = false;
          gp.batch = cur_q_heads;
          gp.stride_a = static_cast<int64_t>(cur_q) * tk;
          gp.stride_b = static_cast<int64_t>(tk) * d;
          gp.stride_c = static_cast<int64_t>(cur_q) * d;
          stream.gemm(gp);
        } else {
          for (uint32_t g = 0u; g < cur_kv_heads; ++g) {
            const int64_t p_off = static_cast<int64_t>(g) * G * cur_q * tk * 2ll;
            const int64_t v_off = static_cast<int64_t>(g) * tk * d * 2ll;
            const int64_t pv_off = static_cast<int64_t>(g) * G * cur_q * d * 4ll;
            GemmParams gp{};
            gp.addr_a = AddrRef(probs_sram) + p_off;
            gp.addr_b = AddrRef(v_sram) + v_off;
            gp.addr_c = AddrRef(tile_pv_sram) + pv_off;
            gp.M = cur_q;
            gp.N = d;
            gp.K = tk;
            gp.dtype_in = DType::BF16;
            gp.dtype_out = DType::FP32;
            gp.trans_b = false;
            gp.batch = G;
            gp.stride_a = static_cast<int64_t>(cur_q) * tk;
            gp.stride_b = 0;  // Hardware GQA broadcast across G query heads
            gp.stride_c = static_cast<int64_t>(cur_q) * d;
            stream.gemm(gp);
          }
        }

        // 6. 24xTPC Online Merge in SRAM (skipped when only 1 KV tile is active!).
        if (active_kv_tiles > 1u) {
          const Access run_acc_mode = (kt == 0u) ? Access::Write : Access::ReadWrite;
          TpcLaunchParams lp = make_2d_tile_launch(div_ceil(cur_q, 64u), cur_q_heads);
          lp.srfs = {SrfArg(kt == 0u ? 1u : 0u)};
          stream.tpc(k_merge,
                     {TensorDesc::contiguous(run_max_sram, DType::FP32, run_acc_mode, {cur_q, cur_q_heads}),
                      TensorDesc::contiguous(run_sum_sram, DType::FP32, run_acc_mode, {cur_q, cur_q_heads}),
                      TensorDesc::contiguous(run_acc_sram, DType::FP32, run_acc_mode, {d, cur_q, cur_q_heads}),
                      TensorDesc::read(tile_max_sram, DType::FP32, {cur_q, cur_q_heads}),
                      TensorDesc::read(tile_sum_sram, DType::FP32, {cur_q, cur_q_heads}),
                      TensorDesc::read(tile_pv_sram, DType::FP32, {d, cur_q, cur_q_heads})},
                     lp);
        }
      }

      // 7. 24xTPC Finalize directly from SRAM to HBM `out` in HND or NHD layout.
      {
        const SramSlice final_sum = (active_kv_tiles > 1u) ? run_sum_sram : tile_sum_sram;
        const SramSlice final_acc = (active_kv_tiles > 1u) ? run_acc_sram : tile_pv_sram;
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
  if (rows == 0u || cols == 0u) {
    throw std::invalid_argument("launch_pointwise: rows and cols must be > 0");
  }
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
  if (rows == 0u) {
    throw std::invalid_argument("launch_row_reduce: rows must be > 0");
  }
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
// Codegen-Powered Fused Operators
// =============================================================================
void swiglu(Stream& stream, KernelCache& cache,
            AddrRef gate_up, AddrRef out,
            uint32_t rows, uint32_t inter_dim,
            DType dtype) {
  PointwiseBuilder b("swiglu_" + dtype_tag(dtype));
  auto [gate, up] = b.input_split_pair(dtype);
  b.output(b.mul(b.silu(gate), up), dtype);
  const auto spec = b.build();

  launch_pointwise(
      stream, cache, spec,
      {TensorDesc::read(gate_up, dtype, {inter_dim * 2u, rows})},
      {TensorDesc::write(out, dtype, {inter_dim, rows})},
      rows, inter_dim);
}

void geglu(Stream& stream, KernelCache& cache,
           AddrRef gate_up, AddrRef out,
           uint32_t rows, uint32_t inter_dim,
           DType dtype, bool approx_tanh) {
  PointwiseBuilder b(std::string("geglu_") + (approx_tanh ? "tanh_" : "erf_") + dtype_tag(dtype));
  auto [gate, up] = b.input_split_pair(dtype);
  Val g = approx_tanh ? b.gelu_tanh(gate) : b.gelu_erf(gate);
  b.output(b.mul(g, up), dtype);
  const auto spec = b.build();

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
  PointwiseBuilder b("swiglu_oai_" + dtype_tag(dtype));
  auto [gate, up] = b.input_split_pair(dtype);
  Val s_alpha = b.scalar_f32();
  Val s_limit = b.scalar_f32();
  Val g = b.min(gate, s_limit);
  Val u = b.clamp(up, b.neg(s_limit), s_limit);
  Val y = b.mul(b.mul(g, b.sigmoid(b.mul(g, s_alpha))), b.add(u, b.constant(1.0f)));
  b.output(y, dtype);
  const auto spec = b.build();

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
  PointwiseBuilder b("residual_add_" + dtype_tag(dtype));
  Val va = b.input(dtype);
  Val vb = b.input(dtype);
  b.output(b.add(va, vb), dtype);
  const auto spec = b.build();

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
  const bool use_rs = has_addr(row_scale);
  const bool use_cs = has_addr(col_scale);
  const bool use_bias = has_addr(bias);
  const bool use_res = has_addr(residual);

  std::string name = "epilogue_" + dtype_tag(in_dtype) + "_to_" + dtype_tag(out_dtype);
  if (use_rs) name += "_rs";
  if (use_cs) name += "_cs";
  if (use_bias) name += "_b_" + dtype_tag(bias_dtype);
  if (use_res) name += "_res";

  PointwiseBuilder b(name);
  std::vector<TensorDesc> inputs;
  Val acc = b.input(in_dtype, Broadcast::Full2D);
  inputs.push_back(TensorDesc::read(x, in_dtype, {cols, rows}));

  if (use_rs) {
    Val rs = b.input(DType::FP32, Broadcast::RowVec);
    acc = b.mul(acc, rs);
    inputs.push_back(TensorDesc::read(row_scale, DType::FP32, {1u, rows}));
  }
  if (use_cs) {
    Val cs = b.input(DType::FP32, Broadcast::ColVec);
    acc = b.mul(acc, cs);
    inputs.push_back(TensorDesc::read(col_scale, DType::FP32, {cols}));
  }
  if (use_bias) {
    Val vb = b.input(bias_dtype, Broadcast::ColVec);
    acc = b.add(acc, vb);
    inputs.push_back(TensorDesc::read(bias, bias_dtype, {cols}));
  }
  if (use_res) {
    Val vr = b.input(out_dtype, Broadcast::Full2D);
    acc = b.add(acc, vr);
    inputs.push_back(TensorDesc::read(residual, out_dtype, {cols, rows}));
  }
  b.output(acc, out_dtype);
  const auto spec = b.build();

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
  RowReduceBuilder b("row_softmax_" + dtype_tag(in_dtype) + "_to_" + dtype_tag(out_dtype));
  Val x = b.input(in_dtype);
  Val m = b.reduce_max(x);
  Val ex = b.exp(b.sub(x, m));
  Val s = b.reduce_sum(ex);
  b.output_2d(b.mul(ex, b.rcp(s)), out_dtype);
  const auto spec = b.build();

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
  if (fp8_max <= 0.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("rms_norm_fp8_quant: fp8_max must be finite and > 0");
  }
  RowReduceBuilder b("rms_norm_fp8_quant_bf16");
  Val vx = b.input(DType::BF16, Broadcast::Full2D);
  Val vg = b.input(DType::BF16, Broadcast::ColVec);
  Val s_eps = b.scalar_f32();
  Val s_woff = b.scalar_f32();
  Val s_fp8_max = b.scalar_f32();
  Val s_inv_fp8_max = b.scalar_f32();

  Val sum_sq = b.reduce_sum_sq(vx);
  Val inv_rms = b.rsqrt(b.add(b.mul(sum_sq, b.inv_cols()), s_eps));
  Val norm = b.mul(b.mul(vx, inv_rms), b.add(vg, s_woff));

  Val absmax = b.reduce_absmax(norm);
  Val scale = b.max(b.mul(absmax, s_inv_fp8_max), b.constant(1.0e-30f));
  Val q = b.clamp(b.div(norm, scale), b.neg(s_fp8_max), s_fp8_max);

  b.output_2d(q, DType::FP8_143);
  b.output_row_scalar(scale, DType::FP32);
  const auto spec = b.build();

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
  if (rows == 0u || cols == 0u) {
    throw std::invalid_argument("rms_norm: rows and cols must be > 0");
  }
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

  // Fallback to pure-VPU RowReduceBuilder Codegen for ultra-wide rows (cols > 8192).
  RowReduceBuilder b("rms_norm_wide_bf16");
  Val vx = b.input(DType::BF16, Broadcast::Full2D);
  Val vg = b.input(DType::BF16, Broadcast::ColVec);
  Val s_eps = b.scalar_f32();
  Val s_woff = b.scalar_f32();
  Val inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(vx), b.inv_cols()), s_eps));
  b.output_2d(b.mul(b.mul(vx, inv_rms), b.add(vg, s_woff)), DType::BF16);
  const auto spec = b.build();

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
  if (rows == 0u || cols == 0u) {
    throw std::invalid_argument("fused_add_rms_norm: rows and cols must be > 0");
  }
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

  RowReduceBuilder b("fused_add_rms_norm_wide_bf16");
  Val vx = b.input(DType::BF16, Broadcast::Full2D);
  Val vr = b.input(DType::BF16, Broadcast::Full2D);
  Val vg = b.input(DType::BF16, Broadcast::ColVec);
  Val s_eps = b.scalar_f32();
  Val s_woff = b.scalar_f32();
  Val sum = b.add(vx, vr);
  Val inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(sum), b.inv_cols()), s_eps));
  b.output_2d(sum, DType::BF16);
  b.output_2d(b.mul(b.mul(sum, inv_rms), b.add(vg, s_woff)), DType::BF16);
  const auto spec = b.build();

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
  if (rows == 0u || cols == 0u) {
    throw std::invalid_argument("rms_norm_gated: rows and cols must be > 0");
  }
  if (cols > 8192u) {
    throw std::invalid_argument("rms_norm_gated: AOT kernel supports cols <= 8192");
  }
  const TpcKernel& kern = cache.load_aot(
      gamma_f32 ? "norm/rms_norm_gated_bf16_wf32" : "norm/rms_norm_gated_bf16");
  const Access out_access =
      (same_addr(out, x) || same_addr(out, gate)) ? Access::ReadWrite : Access::Write;
  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {
      SrfArg::f32(eps),
      SrfArg(sigmoid_gate ? 1u : 0u),
      SrfArg(norm_before_gate ? 1u : 0u),
  };
  stream.tpc(kern,
             {TensorDesc::read(x, DType::BF16, {cols, rows}),
              TensorDesc::read(gate, DType::BF16, {cols, rows}),
              TensorDesc::read(gamma, gamma_f32 ? DType::FP32 : DType::BF16, {cols}),
              TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows})},
             lp);
}

void fp8_row_quant(Stream& stream, KernelCache& cache,
                   AddrRef x_bf16, AddrRef out_fp8, AddrRef out_row_scale,
                   uint32_t rows, uint32_t cols, float fp8_max) {
  if (rows == 0u || cols == 0u || fp8_max <= 0.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("fp8_row_quant: invalid dimensions or fp8_max");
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
  if (num_tokens == 0u || num_q_heads == 0u || num_kv_heads == 0u ||
      head_dim == 0u || rotary_dim == 0u || (rotary_dim % 2u) != 0u ||
      rotary_dim > head_dim || max_pos == 0u) {
    throw std::invalid_argument("rotary_pos: invalid dimensions");
  }
  const TpcKernel& kern = cache.load_aot("attention/rotary_pos_bf16");
  const uint32_t q_width = num_q_heads * head_dim;
  const uint32_t k_width = num_kv_heads * head_dim;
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
  if (num_tokens == 0u || num_kv_heads == 0u || head_dim == 0u || max_slots == 0u) {
    throw std::invalid_argument("kv_store_inplace: invalid dimensions");
  }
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
  if (capacity == 0u || kv_len == 0u || (kv_len % 64u) != 0u || batch == 0u) {
    throw std::invalid_argument("kv_gather_3d: invalid dimensions (kv_len must be multiple of 64)");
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
  if (rows == 0u || vocab_size == 0u || mask_words == 0u) {
    throw std::invalid_argument("apply_vocab_bitmask: invalid dimensions");
  }
  const TpcKernel& kern = cache.load_aot(
      dtype == DType::BF16 ? "sampling/apply_vocab_bitmask_bf16"
                           : "sampling/apply_vocab_bitmask_f32");
  const uint32_t step = (dtype == DType::BF16) ? 128u : 64u;
  const uint32_t total_chunks = rows * div_ceil(vocab_size, step);
  const uint32_t num_workers = std::max(1u, std::min(kNumTpcCores, total_chunks));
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
  if (rows == 0u || vocab_size == 0u) {
    throw std::invalid_argument("sample_vocab: rows and vocab_size must be > 0");
  }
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

}  // namespace gaudirt::ops
