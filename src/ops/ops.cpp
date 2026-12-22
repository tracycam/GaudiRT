// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "ops_internal.hpp"
#include "fp8_linear_plan.hpp"
#include "graph_vliw_fusion.hpp"
#include "indexing_plan.hpp"
#include "quantized_gather_plan.hpp"
#include "vliw/indexing_vliw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gaudirt::ops {

using detail::AddrSpan;
using detail::check_tpc_dim_i32;
using detail::div_ceil;
using detail::dtype_tag;
using detail::get_cached_spec;
using detail::has_addr;
using detail::kMaxTpcDimI32;
using detail::kNumTpcCores;
using detail::make_2d_read_desc;
using detail::make_2d_tile_launch;
using detail::make_3d_read_desc;
using detail::make_cacheline_row_launch;
using detail::make_row_launch;
using detail::output_cacheline_row_mult;
using detail::reject_same_domain_overlap;
using detail::same_addr;

namespace {

bool tensor_is_contiguous_2d(const TensorDesc& td) noexcept {
  if (td.addr.is_patched() || td.addr.addr == 0ull) return false;
  if (td.ndims == 0u || td.ndims > 2u) return false;
  if (td.dims[0] > 1u && td.strides[0] != 1u) return false;
  if (td.ndims == 2u && td.dims[1] > 1u && td.strides[1] != td.dims[0]) return false;
  return true;
}

bool tensor_is_2d_row_strided(const TensorDesc& td) noexcept {
  if (td.addr.is_patched() || td.addr.addr == 0ull) return false;
  if (td.ndims == 0u || td.ndims > 2u) return false;
  if (td.dims[0] > 1u && td.strides[0] != 1u) return false;
  if (td.ndims == 2u && td.dims[1] > 1u && td.strides[1] < td.dims[0]) return false;
  return true;
}

std::shared_ptr<const void> make_capture_fusion_meta_f32(
    const CodegenKernelSpec& spec,
    const std::vector<TensorDesc>& tensors,
    uint32_t rows,
    uint32_t cols,
    std::vector<float> srfs_f32) {
  if (rows == 0u || cols == 0u || srfs_f32.size() != spec.num_srfs) return nullptr;
  if (tensors.size() != spec.num_inputs + spec.num_outputs) return nullptr;
  for (uint32_t i = 0u; i < spec.num_inputs; ++i) {
    const bool need_contig = (spec.input_params[i].kind == CodegenInputKind::SplitPair);
    if (need_contig ? !tensor_is_contiguous_2d(tensors[i])
                    : !tensor_is_2d_row_strided(tensors[i])) {
      return nullptr;
    }
  }
  for (uint32_t o = 0u; o < spec.num_outputs; ++o) {
    if (!tensor_is_contiguous_2d(tensors[spec.num_inputs + o])) return nullptr;
  }
  auto meta = std::make_shared<VliwFusionMeta>();
  meta->spec = std::make_shared<CodegenKernelSpec>(spec);
  meta->rows = rows;
  meta->cols = cols;
  meta->srf_f32 = std::move(srfs_f32);
  meta->contiguous_only = true;
  return meta;
}

std::shared_ptr<const void> make_capture_fusion_meta(
    const CodegenKernelSpec& spec,
    const std::vector<TensorDesc>& tensors,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs) {
  if (srfs.size() != spec.num_srfs) return nullptr;
  std::vector<float> f32s;
  f32s.reserve(srfs.size());
  for (const auto& s : srfs) {
    if (s.is_patched()) return nullptr;
    float v = 0.0f;
    std::memcpy(&v, &s.value, sizeof(float));
    f32s.push_back(v);
  }
  return make_capture_fusion_meta_f32(spec, tensors, rows, cols, std::move(f32s));
}

const CodegenKernelSpec& get_rms_norm_spec() {
  return get_cached_spec("rms_norm_wide_bf16", [&]() {
    RowReduceBuilder b("rms_norm_wide_bf16");
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val vg = b.input(DType::BF16, Broadcast::ColVec);
    Val s_eps = b.scalar_f32();
    Val s_woff = b.scalar_f32();
    Val inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(vx), b.inv_cols()), s_eps));
    b.output_2d(b.mul(b.mul(vx, inv_rms), b.add(vg, s_woff)), DType::BF16);
    return b.build();
  });
}

const CodegenKernelSpec& get_fused_add_rms_norm_spec() {
  return get_cached_spec("fused_add_rms_norm_wide_bf16", [&]() {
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
}

const CodegenKernelSpec& get_rms_norm_gated_spec(bool sigmoid_gate,
                                                 bool norm_before_gate,
                                                 bool gamma_f32) {
  const DType gamma_dt = gamma_f32 ? DType::FP32 : DType::BF16;
  const std::string key = std::string("rms_norm_gated_wide_") +
                          (sigmoid_gate ? "sig_" : "silu_") +
                          (norm_before_gate ? "before_" : "after_") +
                          (gamma_f32 ? "wf32" : "wbf16");
  return get_cached_spec(key, [&]() {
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
}

const CodegenKernelSpec& get_fp8_row_quant_spec() {
  return get_cached_spec("fp8_row_quant_bf16_vliw", [&]() {
    RowReduceBuilder b("fp8_row_quant_bf16_vliw");
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val s_max = b.scalar_f32();
    Val s_inv_max = b.scalar_f32();
    Val amax = b.reduce_absmax(vx);
    // Match AOT fp8_row_quant_bf16.c bit-exact contract:
    //   - 0-ULP scale = amax / fp8_max (FMA residual refinement, 0.0f for all-zero row)
    //   - 0.5-ULP inv_scale (1-step NR refinement)
    //   - 0-ULP quotient z = x / scale before single-rounding FP8_143 store
    Val zero = b.constant(0.0f);
    Val one = b.constant(1.0f);
    Val q_sc = b.mul(amax, s_inv_max);
    Val rem_sc = b.sub(amax, b.mul(q_sc, s_max));
    Val raw_sc = b.add(q_sc, b.mul(rem_sc, s_inv_max));
    Val pos = b.cmp_gt(amax, zero);
    Val safe_sc = b.max(raw_sc, b.constant(1.0e-36f));
    Val scale_out = b.where(pos, safe_sc, zero);
    Val r0 = b.rcp(safe_sc);
    Val inv_sc = b.add(r0, b.mul(b.sub(one, b.mul(safe_sc, r0)), r0));
    Val inv_sc_z = b.where(pos, inv_sc, zero);
    Val qx = b.mul(vx, inv_sc_z);
    Val rx = b.sub(vx, b.mul(qx, safe_sc));
    Val z = b.where(pos, b.add(qx, b.mul(rx, inv_sc_z)), zero);
    Val q = b.clamp(z, b.neg(s_max), s_max);
    b.output_2d(q, DType::FP8_143);
    b.output_row_scalar(scale_out, DType::FP32);
    return b.build();
  });
}

const CodegenKernelSpec& get_fp8_pow2_quant_spec() {
  return get_cached_spec("fp8_pow2_quant_bf16_vliw", [&]() {
    RowReduceBuilder b("fp8_pow2_quant_bf16_vliw");
    Val vx = b.input(DType::BF16, Broadcast::Full2D);
    Val s_limit = b.scalar_f32();
    Val s_inv_limit = b.scalar_f32();
    Val amax = b.reduce_absmax(vx);
    // Exact power-of-two ceiling scale in [2^-126, 2^126]:
    //   raw   = exact_div(amax, limit)
    //   scale = pow2_ceil(raw), inv = pow2_inv(scale) = 2^-e (0 ULP, 0 SFU LUTs)
    //   q     = fp8_e4m3_rhne_clip(x * inv)
    Val q_sc = b.mul(amax, s_inv_limit);
    Val rem_sc = b.sub(amax, b.mul(q_sc, s_limit));
    Val raw = b.add(q_sc, b.mul(rem_sc, s_inv_limit));
    Val scale = b.pow2_ceil(raw);
    Val inv = b.pow2_inv(scale);
    Val q = b.mul(vx, inv);
    b.output_2d(q, DType::FP8_143);
    b.output_row_scalar(scale, DType::FP32);
    return b.build();
  });
}

const CodegenKernelSpec& get_fp8_linear_epilogue_spec(bool add_bias, DType bias_dtype, bool add_res) {
  std::string key = "fp8_linear_epilogue_vliw";
  if (add_bias) key += "_b_" + dtype_tag(bias_dtype);
  if (add_res) key += "_res";
  return get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    Val acc = b.input(DType::FP32, Broadcast::Full2D);
    Val rs = b.input(DType::FP32, Broadcast::RowVec);
    Val ws = b.input(DType::FP32, Broadcast::ColVec);
    Val y = b.mul(b.mul(acc, rs), ws);
    if (add_bias) y = b.add(y, b.input(bias_dtype, Broadcast::ColVec));
    if (add_res) y = b.add(y, b.input(DType::BF16, Broadcast::Full2D));
    b.output(y, DType::BF16);
    return b.build();
  });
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

void check_capture_attention_budget(Stream& stream,
                                    size_t need_tpc,
                                    size_t need_mme,
                                    const char* where) {
  detail::check_capture_op_budget(
      stream, need_tpc, need_mme, where,
      "increase tile_q/tile_k (e.g. 512x512) or split across GraphExecs");
}

struct DynamicPagedMeta {
  bool enabled = false;
  AddrRef block_table{};
  AddrRef seq_len{};
  uint32_t page_size = 0u;
  uint32_t max_num_pages = 0u;
  uint32_t max_blocks_per_seq = 0u;
  bool derive_q_start = true;
  KvFormat kv_format = KvFormat::BF16;
  AddrRef k_scale{};
  AddrRef v_scale{};
};

void validate_kv_format_head_dim(KvFormat fmt, uint32_t head_dim, const char* where) {
  (void)kv_format_data_dtype(fmt);  // validates enum value
  if (fmt != KvFormat::BF16 && (head_dim == 0u || (head_dim % 32u) != 0u)) {
    throw std::invalid_argument(
        std::string(where) + ": quantized KvFormat requires head_dim to be a positive multiple of 32");
  }
}

// Compute 256B-coherent cacheline-ownership launch parameters for quantized KV scatter stores.
// When `scale_bytes = head_dim / 32` is a power of 2 and all destination bases are 256B-aligned,
// `rows_per_cl = max(1, 256 / scale_bytes)` is a power of 2 and spans an exact integer number of
// 256B cachelines for BOTH scale and data (data_bytes = 32*scale_bytes for FP8, 16*scale_bytes for
// MXFP4). Partitioning `(row >> cl_shift) & (num_cores - 1) == wid` guarantees 0 L1D write races.
struct KvStoreClPlan {
  uint32_t num_cores = 1u;
  uint32_t cl_shift = 0u;
  uint32_t cl_mask = 0u;
};

int32_t pow2_shift_or_neg1(uint32_t v) noexcept {
  if (v == 0u || (v & (v - 1u)) != 0u) return -1;
  int32_t sh = 0;
  while ((v >> sh) > 1u) ++sh;
  return sh;
}

KvStoreClPlan plan_kv_store_cl_partition(Stream& stream, KvFormat fmt, uint32_t head_dim,
                                         std::initializer_list<AddrRef> dst_addrs) {
  KvStoreClPlan plan{};
  const uint64_t unit_bytes = (fmt == KvFormat::BF16)
      ? static_cast<uint64_t>(head_dim) * 2ull
      : static_cast<uint64_t>(head_dim) / 32ull;
  const bool unit_pow2 = (unit_bytes > 0ull) && ((unit_bytes & (unit_bytes - 1ull)) == 0ull);
  if (!unit_pow2) return plan;
  if (!stream.try_require_aligned(dst_addrs, 256u)) return plan;
  const uint32_t rows_per_cl =
      (unit_bytes >= 256ull) ? 1u : static_cast<uint32_t>(256ull / unit_bytes);
  plan.cl_shift = static_cast<uint32_t>(pow2_shift_or_neg1(rows_per_cl));
  plan.num_cores = 16u;
  plan.cl_mask = 15u;
  return plan;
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
                             uint32_t unit_end = std::numeric_limits<uint32_t>::max(),
                             const DynamicPagedMeta& dyn = {}) {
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
        dyn.enabled ? "paged_attention_dynamic_sram"
                    : (is_paged ? "paged_attention_sram" : "flash_attention_sram"));
  }
  if (dyn.enabled) {
    if (!cfg.dynamic_kv_len) {
      throw std::invalid_argument(
          "paged_attention_dynamic_sram: bucket_plan.cfg.dynamic_kv_len must be true");
    }
    if (!has_addr(dyn.block_table) || !has_addr(dyn.seq_len)) {
      throw std::invalid_argument(
          "paged_attention_dynamic_sram: null block_tables or seq_lens device address");
    }
    if (cfg.head_dim != 64u && cfg.head_dim != 128u && cfg.head_dim != 256u) {
      throw std::invalid_argument(
          "paged_attention_dynamic_sram: kv_gather_paged requires head_dim in {64, 128, 256}");
    }
    if (dyn.page_size == 0u || dyn.max_num_pages == 0u || dyn.max_blocks_per_seq == 0u) {
      throw std::invalid_argument(
          "paged_attention_dynamic_sram: page_size, max_num_pages, and max_blocks_per_seq must be > 0");
    }
    check_tpc_dim_i32(static_cast<uint64_t>(dyn.max_num_pages) * dyn.page_size,
                      "paged_attention_dynamic_sram", "max_num_pages * page_size");
    check_tpc_dim_i32(static_cast<uint64_t>(dyn.max_blocks_per_seq) * dyn.page_size,
                      "paged_attention_dynamic_sram", "max_blocks_per_seq * page_size");
    max_slots = dyn.max_num_pages * dyn.page_size;
    is_paged = true;
  } else if (is_paged) {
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

  const uint32_t d_pack_mode = (cfg.head_dim == 128u) ? 0u : ((cfg.head_dim == 256u) ? 1u : 2u);
  auto get_pack_kernel = [&](bool is_nhd) -> const TpcKernel& {
    const std::string key = "attn_sram_pack_tile_bf16_d" + std::to_string(d_pack_mode) +
                            (is_nhd ? "_nhd_v1" : "_hnd_v1");
    return cache.compile_or_get_vliw(key, [d_pack_mode, is_nhd]() {
      return vliw::emit_sram_pack_tile_bf16_vliw(d_pack_mode, is_nhd);
    });
  };
  const TpcKernel& k_pack_q = get_pack_kernel(cfg.q_layout == KvLayout::NHD);
  const TpcKernel& k_pack_kv = (!is_paged) ? get_pack_kernel(cfg.kv_layout == KvLayout::NHD) : k_pack_q;
  const TpcKernel& k_softmax = cache.load_aot(
      dyn.enabled
          ? (cfg.softcap > 0.0f ? "attention/sram_online_softmax_dyn_softcap_bf16"
                                : "attention/sram_online_softmax_dyn_bf16")
          : (cfg.softcap > 0.0f ? "attention/sram_online_softmax_softcap_bf16"
                                : "attention/sram_online_softmax_bf16"));
  const TpcKernel& k_merge = cache.load_aot("attention/sram_online_merge_f32");
  const TpcKernel& k_finalize = cache.load_aot("attention/sram_online_finalize_bf16");
  const KvFormat kv_fmt = dyn.enabled ? dyn.kv_format : KvFormat::BF16;
  const TpcKernel* k_gather = nullptr;
  if (dyn.enabled) {
    const std::string gname = std::string("attention/kv_gather_paged_") + kv_format_kernel_suffix(kv_fmt);
    k_gather = &cache.load_aot(gname);
  } else if (is_paged) {
    k_gather = &cache.load_aot("attention/kv_gather_3d_bf16");
  }

  detail::SramReservation reservation(sram);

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
  const AddrRef pred_sram     = (lay.num_pred_lines > 0u)
      ? (AddrRef(sram_base) + static_cast<int64_t>(lay.pred_lines_off))
      : AddrRef{};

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
  TensorDesc k_scale_desc{};
  TensorDesc v_scale_desc{};
  if (is_paged) {
    const uint64_t cap64 = static_cast<uint64_t>(max_slots) * cfg.num_kv_heads;
    check_tpc_dim_i32(cap64, "paged_attention_sram", "max_slots * num_kv_heads");
    const uint32_t cap = static_cast<uint32_t>(cap64);
    const DType kv_dt = kv_format_data_dtype(kv_fmt);
    const uint32_t kv_d0 = kv_format_data_dim0(kv_fmt, d);
    k_src_desc = TensorDesc::read(k_or_kcache, kv_dt, {kv_d0, cap});
    v_src_desc = TensorDesc::read(v_or_vcache, kv_dt, {kv_d0, cap});
    if (kv_fmt != KvFormat::BF16) {
      k_scale_desc = TensorDesc::read(dyn.k_scale, DType::UINT8, {d / 32u, cap});
      v_scale_desc = TensorDesc::read(dyn.v_scale, DType::UINT8, {d / 32u, cap});
    }
  } else {
    k_src_desc = kv_is_nhd
        ? TensorDesc::read(k_or_kcache, DType::BF16, {d, cfg.num_kv_heads, cfg.kv_len})
        : TensorDesc::read(k_or_kcache, DType::BF16, {d, cfg.kv_len, cfg.num_kv_heads});
    v_src_desc = kv_is_nhd
        ? TensorDesc::read(v_or_vcache, DType::BF16, {d, cfg.num_kv_heads, cfg.kv_len})
        : TensorDesc::read(v_or_vcache, DType::BF16, {d, cfg.kv_len, cfg.num_kv_heads});
  }

  // Enforce logical non-aliasing of `out` against inputs across multi-tile / distinct-PatchSlot
  // SRAM Attention captures (and immediately in Eager mode).
  const size_t out_bytes = out_dst_desc.byte_span();
  stream.require_disjoint(out, out_bytes, q, q_src_desc.byte_span());
  stream.require_disjoint(out, out_bytes, k_or_kcache, k_src_desc.byte_span());
  stream.require_disjoint(out, out_bytes, v_or_vcache, v_src_desc.byte_span());
  if (kv_fmt != KvFormat::BF16) {
    stream.require_disjoint(out, out_bytes, dyn.k_scale, k_scale_desc.byte_span());
    stream.require_disjoint(out, out_bytes, dyn.v_scale, v_scale_desc.byte_span());
  }
  if (dyn.enabled) {
    stream.require_disjoint(
        out, out_bytes, dyn.block_table,
        static_cast<size_t>(dyn.max_blocks_per_seq) * sizeof(int32_t));
    stream.require_disjoint(out, out_bytes, dyn.seq_len, sizeof(int32_t));
  } else if (is_paged) {
    const size_t gather_bytes =
        static_cast<size_t>(plan.kv_tiles.size()) * cfg.num_kv_heads * tk * sizeof(int32_t);
    stream.require_disjoint(out, out_bytes, gather_indices, gather_bytes);
  }
  const int32_t dyn_page_shift = dyn.enabled ? pow2_shift_or_neg1(dyn.page_size) : -1;
  const uint32_t dyn_max_kv_len =
      dyn.enabled ? std::min(cfg.kv_len, dyn.max_blocks_per_seq * dyn.page_size) : 0u;

  const uint32_t win_srf = (cfg.window_size > 0) ? static_cast<uint32_t>(cfg.window_size) : 0u;
  const uint32_t num_q = static_cast<uint32_t>(plan.q_tiles.size());
  const bool use_dyn_pred = dyn.enabled && (lay.num_pred_lines > 0u) && (plan.kv_tiles.size() > 1u);
  const TpcKernel* k_pred_prep = use_dyn_pred
      ? &cache.compile_or_get_vliw("attn_dynamic_kv_pred_lines_v1",
                                   []() { return vliw::emit_dynamic_kv_pred_lines_vliw(); })
      : nullptr;

  stream.run_batched([&] {
  if (use_dyn_pred) {
    // 1-core QMAN hardware predicate-line prep: active(kt) = (kt * tile_k < eff_seq_len)
    // for all KV tiles kt = 1 .. n_kv - 1, gating gather + MME QK + softmax + MME PV + merge.
    const uint32_t n_pred_tiles = static_cast<uint32_t>(plan.kv_tiles.size()) - 1u;
    const uint32_t pred_max_kv =
        (cfg.causal && !dyn.derive_q_start)
            ? std::min(dyn_max_kv_len, cfg.q_start_offset + cfg.q_len)
            : dyn_max_kv_len;
    TpcLaunchParams lp{};
    lp.grid = {1u, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    lp.core_range = CoreRange(0u, 1u);
    lp.srfs = {
        SrfArg(tk),
        SrfArg(pred_max_kv),
        SrfArg(n_pred_tiles),
        SrfArg(lay.num_pred_lines),
    };
    stream.tpc(*k_pred_prep,
               {TensorDesc::read(dyn.seq_len, DType::INT32, {1u}),
                TensorDesc::write(pred_sram, DType::INT32, {64u, lay.num_pred_lines})},
               lp);
  }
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
        };
        const uint64_t q_tile_bytes =
            static_cast<uint64_t>(cur_q) * cur_q_heads * d * 2ull;
        stream.tpc(k_pack_q,
                   {q_src_desc.with_accessed_bytes(q_tile_bytes),
                    TensorDesc::write(q_sram, DType::BF16, {d, cur_q, cur_q_heads})},
                   lp);
      }

      for (uint32_t kt = kv_win.first; kt < kv_win.end; ++kt) {
        const auto& kr = plan.kv_tiles[kt];
        const bool is_first_tile = (kt == kv_win.first);
        PredicateRef pred_kt{};
        if (use_dyn_pred && kt > 0u) {
          const uint32_t pi = kt - 1u;
          const uint32_t li = pi / 14u;
          const uint8_t pred_id = static_cast<uint8_t>(3u + 2u * (pi % 14u));
          pred_kt = PredicateRef(pred_sram + static_cast<int64_t>(li) * 256ll,
                                 pred_id, static_cast<uint8_t>(pred_id + 1u));
        }
        const uint64_t kv_tile_bytes =
            static_cast<uint64_t>(kr.len) * cur_kv_heads * d * 2ull;

        // 2. Stage/Gather K_tile and V_tile into 48 MiB SRAM [D, tile_k, cur_kv_heads].
        if (dyn.enabled) {
          const TensorDesc bt_desc =
              TensorDesc::read(dyn.block_table, DType::INT32, {dyn.max_blocks_per_seq})
                  .with_dynamic_unknown_bytes();
          const TensorDesc sl_desc = TensorDesc::read(dyn.seq_len, DType::INT32, {1u});
          TpcLaunchParams lp = make_2d_tile_launch(tk / 64u, cur_kv_heads);
          lp.predicate = pred_kt;
          lp.srfs = {
              SrfArg(kr.start),
              SrfArg(dyn.page_size),
              SrfArg(static_cast<uint32_t>(dyn_page_shift)),
              SrfArg(cfg.num_kv_heads),
              SrfArg(hk_base),
              SrfArg(kv_is_nhd ? 0u : 1u),
              SrfArg(dyn.max_num_pages),
              SrfArg(dyn_max_kv_len),
          };
          if (kv_fmt == KvFormat::BF16) {
            stream.tpc(*k_gather,
                       {k_src_desc.with_dynamic_unknown_bytes(), bt_desc, sl_desc,
                        TensorDesc::write(k_sram, DType::BF16, {d, tk, cur_kv_heads})},
                       lp);
            stream.tpc(*k_gather,
                       {v_src_desc.with_dynamic_unknown_bytes(), bt_desc, sl_desc,
                        TensorDesc::write(v_sram, DType::BF16, {d, tk, cur_kv_heads})},
                       lp);
          } else {
            stream.tpc(*k_gather,
                       {k_src_desc.with_dynamic_unknown_bytes(),
                        k_scale_desc.with_dynamic_unknown_bytes(),
                        bt_desc, sl_desc,
                        TensorDesc::write(k_sram, DType::BF16, {d, tk, cur_kv_heads})},
                       lp);
            stream.tpc(*k_gather,
                       {v_src_desc.with_dynamic_unknown_bytes(),
                        v_scale_desc.with_dynamic_unknown_bytes(),
                        bt_desc, sl_desc,
                        TensorDesc::write(v_sram, DType::BF16, {d, tk, cur_kv_heads})},
                       lp);
          }
        } else if (is_paged) {
          const int64_t idx_byte_off =
              static_cast<int64_t>((static_cast<size_t>(kt) * cfg.num_kv_heads + hk_base) * tk) *
              static_cast<int64_t>(sizeof(int32_t));
          const TensorDesc idx_desc = TensorDesc::read(
              gather_indices + idx_byte_off, DType::INT32, {tk, cur_kv_heads});
          TpcLaunchParams lp = make_2d_tile_launch(tk / 64u, cur_kv_heads);
          stream.tpc(*k_gather,
                     {k_src_desc.with_accessed_bytes(kv_tile_bytes), idx_desc,
                      TensorDesc::write(k_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
          stream.tpc(*k_gather,
                     {v_src_desc.with_accessed_bytes(kv_tile_bytes), idx_desc,
                      TensorDesc::write(v_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
        } else {
          TpcLaunchParams lp = make_2d_tile_launch(tk, cur_kv_heads);
          lp.srfs = {
              SrfArg(kr.start),
              SrfArg(kr.len),
              SrfArg(hk_base),
          };
          stream.tpc(k_pack_kv,
                     {k_src_desc.with_accessed_bytes(kv_tile_bytes),
                      TensorDesc::write(k_sram, DType::BF16, {d, tk, cur_kv_heads})},
                     lp);
          stream.tpc(k_pack_kv,
                     {v_src_desc.with_accessed_bytes(kv_tile_bytes),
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
          gp.predicate = pred_kt;
          stream.gemm(gp);
        }

        // 4. 24xTPC Online Softmax in SRAM (flat 64-row blocks -> 256B-aligned across all 24 cores).
        {
          const uint32_t total_rows = cur_q * cur_q_heads;
          TpcLaunchParams lp = make_row_launch(div_ceil(total_rows, 64u));
          lp.predicate = pred_kt;
          if (dyn.enabled) {
            lp.srfs = {
                SrfArg::f32(plan.effective_scale),
                SrfArg::f32(cfg.softcap),
                SrfArg(cfg.q_start_offset + qr.start),
                SrfArg(kr.start),
                SrfArg(cfg.q_len),
                SrfArg(cfg.causal ? 1u : 0u),
                SrfArg(win_srf),
                SrfArg(cur_q),
                SrfArg(qr.start),
                SrfArg(dyn.derive_q_start ? 1u : 0u),
                SrfArg(dyn_max_kv_len),
            };
            stream.tpc(k_softmax,
                       {TensorDesc::read(scores_sram, DType::FP32, {tk, total_rows}),
                        TensorDesc::write(probs_sram, DType::BF16, {tk, total_rows}),
                        TensorDesc::write(tile_max_sram, DType::FP32, {1u, total_rows}),
                        TensorDesc::write(tile_sum_sram, DType::FP32, {1u, total_rows}),
                        TensorDesc::read(dyn.seq_len, DType::INT32, {1u})},
                       lp);
          } else {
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
          gp.predicate = pred_kt;
          stream.gemm(gp);
        }

        // 6. 24xTPC Online Merge in SRAM (flat 64-row blocks -> 256B-aligned across all 24 cores;
        //    skipped when only 1 KV tile is active!).
        if (multi_kv_tile) {
          const uint32_t total_rows = cur_q * cur_q_heads;
          const Access run_acc_mode = is_first_tile ? Access::Write : Access::ReadWrite;
          TpcLaunchParams lp = make_row_launch(div_ceil(total_rows, 64u));
          lp.predicate = pred_kt;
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
        const uint64_t out_tile_bytes =
            static_cast<uint64_t>(cur_q) * cur_q_heads * d * 2ull;
        stream.tpc(k_finalize,
                   {TensorDesc::read(final_sum, DType::FP32, {cur_q, cur_q_heads}),
                    TensorDesc::read(final_acc, DType::FP32, {d, cur_q, cur_q_heads}),
                    out_dst_desc.with_accessed_bytes(out_tile_bytes)},
                   lp);
      }
    }
  }
  });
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

  // Automatic 1D SIMD coalescing for pure Full2D contiguous narrow-width ops (e.g. [R, 8]):
  // reshaping narrow last-dim contiguous tensors into wide 256B-aligned rows lifts SIMD
  // utilization from cols/128 (e.g. 6.25%) to 100% across all 24 TPC cores with zero API change.
  bool pure_full2d = (cols > 0u && cols < 256u);
  if (pure_full2d) {
    for (const auto& ip : spec.input_params) {
      if (ip.kind != CodegenInputKind::Full2D) { pure_full2d = false; break; }
    }
    for (const auto& op : spec.output_params) {
      if (op.is_row_scalar) { pure_full2d = false; break; }
    }
  }
  const uint64_t total64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  if (pure_full2d && total64 >= 1024ull) {
    uint32_t coalesced_cols = 0u;
    for (uint32_t cand : {4096u, 2048u, 1024u, 512u, 256u}) {
      if ((total64 % cand) == 0ull) {
        const uint64_t nr = total64 / cand;
        if (nr >= kNumTpcCores && nr <= kMaxTpcDimI32) {
          coalesced_cols = cand;
          break;
        }
      }
    }
    if (coalesced_cols != 0u) {
      const uint32_t nr = static_cast<uint32_t>(total64 / coalesced_cols);
      std::vector<TensorDesc> in_descs;
      std::vector<TensorDesc> out_descs;
      in_descs.reserve(bound.inputs.size());
      out_descs.reserve(bound.outputs.size());
      for (auto b : bound.inputs) {
        b.dims = {coalesced_cols, nr, 1u, 1u, 1u};
        in_descs.push_back(binding_to_tensor_desc(b));
      }
      for (auto b : bound.outputs) {
        b.dims = {coalesced_cols, nr, 1u, 1u, 1u};
        out_descs.push_back(binding_to_tensor_desc(b));
      }
      launch_pointwise(stream, cache, spec, in_descs, out_descs, nr, coalesced_cols, srfs);
      return;
    }
    if (total64 >= 4096ull && (total64 / 1024ull) <= kMaxTpcDimI32) {
      constexpr uint32_t kChunkCols = 1024u;
      const uint32_t full_rows = static_cast<uint32_t>(total64 / kChunkCols);
      const uint32_t rem_cols = static_cast<uint32_t>(total64 % kChunkCols);
      const uint64_t full_elems = static_cast<uint64_t>(full_rows) * kChunkCols;
      std::vector<TensorDesc> in_main, out_main;
      in_main.reserve(bound.inputs.size());
      out_main.reserve(bound.outputs.size());
      for (auto b : bound.inputs) {
        b.dims = {kChunkCols, full_rows, 1u, 1u, 1u};
        in_main.push_back(binding_to_tensor_desc(b));
      }
      for (auto b : bound.outputs) {
        b.dims = {kChunkCols, full_rows, 1u, 1u, 1u};
        out_main.push_back(binding_to_tensor_desc(b));
      }
      launch_pointwise(stream, cache, spec, in_main, out_main, full_rows, kChunkCols, srfs);
      if (rem_cols > 0u) {
        std::vector<TensorDesc> in_tail, out_tail;
        in_tail.reserve(bound.inputs.size());
        out_tail.reserve(bound.outputs.size());
        for (auto b : bound.inputs) {
          b.addr = b.addr + static_cast<int64_t>(full_elems * dtype_size(b.dtype));
          b.dims = {rem_cols, 1u, 1u, 1u, 1u};
          in_tail.push_back(binding_to_tensor_desc(b));
        }
        for (auto b : bound.outputs) {
          b.addr = b.addr + static_cast<int64_t>(full_elems * dtype_size(b.dtype));
          b.dims = {rem_cols, 1u, 1u, 1u, 1u};
          out_tail.push_back(binding_to_tensor_desc(b));
        }
        launch_pointwise(stream, cache, spec, in_tail, out_tail, 1u, rem_cols, srfs);
      }
      return;
    }
  }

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

  const TpcKernel& kern = cache.compile_or_get_codegen(spec);
  std::vector<TensorDesc> tensors;
  tensors.reserve(inputs.size() + outputs.size());
  tensors.insert(tensors.end(), inputs.begin(), inputs.end());
  tensors.insert(tensors.end(), outputs.begin(), outputs.end());

  const uint32_t col_blocks = div_ceil(cols, 128u);
  // Exclude 1D per-row scalar outputs (`{1, rows}` written via hardware-masked `st_tnsr`,
  // identical to `fp8_row_quant` / Pitfall #22) from `output_cacheline_row_mult` so 24 TPC
  // cores execute in parallel instead of throttling to 64-row boxes (1-2 cores for BS <= 128).
  std::vector<TensorDesc> out_2d_descs;
  out_2d_descs.reserve(outputs.size());
  for (size_t oi = 0u; oi < outputs.size(); ++oi) {
    if (oi < spec.output_params.size() && spec.output_params[oi].is_row_scalar) continue;
    out_2d_descs.push_back(outputs[oi]);
  }
  const uint32_t row_mult = output_cacheline_row_mult(out_2d_descs);
  TpcLaunchParams lp{};
  bool aligned_for_multicore = true;
  if (row_mult > 1u) {
    for (const auto& td : out_2d_descs) {
      if (!stream.try_require_aligned(td.addr, 256u)) {
        aligned_for_multicore = false;
        break;
      }
    }
  }
  if (row_mult == 1u) {
    lp = make_2d_tile_launch(col_blocks, rows);
  } else if (!aligned_for_multicore) {
    lp.grid = {col_blocks, rows, 1u, 1u, 1u};
    lp.box = {col_blocks, rows, 1u, 1u, 1u};
  } else {
    // Non-256B-aligned row stride: never split a row across cores and align per-core
    // row chunks to `row_mult` so adjacent TPC cores never share a 256B L1 cacheline.
    const uint32_t raw_box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {col_blocks, rows, 1u, 1u, 1u};
    lp.box = {col_blocks, box_r, 1u, 1u, 1u};
  }
  lp.srfs = srfs;
  if (stream.is_capturing() && aligned_for_multicore) {
    lp.fusion_meta = make_capture_fusion_meta(spec, tensors, rows, cols, srfs);
  }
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

  const TpcKernel& kern = cache.compile_or_get_codegen(spec);
  std::vector<TensorDesc> tensors;
  tensors.reserve(inputs.size() + outputs.size());
  tensors.insert(tensors.end(), inputs.begin(), inputs.end());
  tensors.insert(tensors.end(), outputs.begin(), outputs.end());

  // Exclude 1D per-row scalar outputs (`{1, rows}` written via hardware-masked `st_tnsr`,
  // identical to `fp8_row_quant` / Pitfall #22) from `output_cacheline_row_mult` so 24 TPC
  // cores execute in parallel instead of throttling to 64-row boxes (1-2 cores for BS <= 128).
  std::vector<TensorDesc> out_2d_descs;
  out_2d_descs.reserve(outputs.size());
  for (size_t oi = 0u; oi < outputs.size(); ++oi) {
    if (oi < spec.output_params.size() && spec.output_params[oi].is_row_scalar) continue;
    out_2d_descs.push_back(outputs[oi]);
  }
  const uint32_t row_mult = output_cacheline_row_mult(out_2d_descs);
  TpcLaunchParams lp{};
  bool aligned_for_multicore = true;
  if (row_mult > 1u) {
    for (const auto& td : out_2d_descs) {
      if (!stream.try_require_aligned(td.addr, 256u)) {
        aligned_for_multicore = false;
        break;
      }
    }
  }
  if (row_mult == 1u) {
    lp = make_row_launch(rows);
  } else if (!aligned_for_multicore) {
    lp.grid = {rows, 1u, 1u, 1u, 1u};
    lp.box = {rows, 1u, 1u, 1u, 1u};
  } else {
    const uint32_t raw_box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {rows, 1u, 1u, 1u, 1u};
    lp.box = {box_r, 1u, 1u, 1u, 1u};
  }
  lp.srfs = srfs;
  if (stream.is_capturing() && aligned_for_multicore) {
    uint32_t cols = 0u;
    for (size_t i = 0u; i < inputs.size() && cols == 0u; ++i) {
      const auto kind = spec.input_params[i].kind;
      if (kind == CodegenInputKind::Full2D || kind == CodegenInputKind::ColVec) {
        cols = inputs[i].dims[0];
      } else if (kind == CodegenInputKind::SplitPair) {
        cols = inputs[i].dims[0] / 2u;
      }
    }
    for (size_t o = 0u; o < outputs.size() && cols == 0u; ++o) {
      if (!spec.output_params[o].is_row_scalar) cols = outputs[o].dims[0];
    }
    if (cols > 0u) {
      lp.fusion_meta = make_capture_fusion_meta(spec, tensors, rows, cols, srfs);
    }
  }
  stream.tpc(kern, tensors, lp);
}

// =============================================================================
// Codegen-Powered Fused Operators (Prebuilt Specs Cached Process-Wide)
// =============================================================================
void swiglu(Stream& stream, KernelCache& cache,
            AddrRef gate_up, AddrRef out,
            uint32_t rows, uint32_t inter_dim,
            DType dtype, float clamp_limit) {
  check_tpc_dim_i32(rows, "swiglu", "rows");
  check_tpc_dim_i32(static_cast<uint64_t>(inter_dim) * 2ull, "swiglu", "2 * inter_dim");
  if (!std::isfinite(clamp_limit) || clamp_limit < 0.0f) {
    throw std::invalid_argument("swiglu: clamp_limit must be finite and >= 0");
  }
  if (clamp_limit > 0.0f) {
    const std::string key = "swiglu_clamp_" + dtype_tag(dtype);
    const auto& spec = get_cached_spec(key, [&]() {
      PointwiseBuilder b(key);
      auto [gate, up] = b.input_split_pair(dtype);
      Val s_limit = b.scalar_f32();
      Val g = b.min(gate, s_limit);
      Val u = b.clamp(up, b.neg(s_limit), s_limit);
      b.output(b.mul(b.silu(g), u), dtype);
      return b.build();
    });
    launch_pointwise(stream, cache, spec, {gate_up}, {out}, rows, inter_dim,
                     {SrfArg::f32(clamp_limit)});
    return;
  }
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

void gated_mul_add(Stream& stream, KernelCache& cache,
                   AddrRef x, AddrRef gate, AddrRef residual, AddrRef out,
                   uint32_t rows, uint32_t cols,
                   bool sigmoid_gate, bool gate_is_row_scalar,
                   DType dtype, DType gate_dtype,
                   uint32_t x_row_stride, uint32_t gate_row_stride) {
  const char* where = "gated_mul_add";
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(cols, where, "cols");
  const bool use_res = has_addr(residual);
  const std::string key = std::string("gated_mul_add_") +
                          (sigmoid_gate ? "sig_" : "silu_") +
                          (gate_is_row_scalar ? "row_" : "2d_") +
                          (use_res ? "res_" : "nores_") +
                          dtype_tag(dtype) + "_" + dtype_tag(gate_dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder b(key);
    Val vx = b.input(dtype, Broadcast::Full2D);
    Val vg = b.input(gate_dtype, gate_is_row_scalar ? Broadcast::RowVec : Broadcast::Full2D);
    Val act = sigmoid_gate ? b.sigmoid(vg) : b.silu(vg);
    Val y = b.mul(vx, act);
    if (use_res) {
      Val vr = b.input(dtype, Broadcast::Full2D);
      y = b.add(y, vr);
    }
    b.output(y, dtype);
    return b.build();
  });

  if (x_row_stride == 0u && gate_row_stride == 0u) {
    if (use_res) {
      launch_pointwise(stream, cache, spec, {x, gate, residual}, {out}, rows, cols);
    } else {
      launch_pointwise(stream, cache, spec, {x, gate}, {out}, rows, cols);
    }
    return;
  }
  if (!has_addr(x) || !has_addr(gate) || !has_addr(out)) {
    throw std::invalid_argument("gated_mul_add: null device address");
  }
  if (gate_is_row_scalar && gate_row_stride != 0u) {
    throw std::invalid_argument("gated_mul_add: gate_row_stride not valid when gate_is_row_scalar=true");
  }
  const TensorDesc x_desc =
      make_2d_read_desc(x, dtype, cols, rows, x_row_stride, where, "x_row_stride");
  const TensorDesc g_desc = gate_is_row_scalar
      ? TensorDesc::read(gate, gate_dtype, {1u, rows})
      : make_2d_read_desc(gate, gate_dtype, cols, rows, gate_row_stride, where, "gate_row_stride");
  const TensorDesc out_probe = TensorDesc::write(out, dtype, {cols, rows});
  const uint64_t out_bytes = static_cast<uint64_t>(out_probe.byte_span());
  const bool x_contig = (x_desc.strides[1] == cols || rows == 1u);
  const bool g_contig = (!gate_is_row_scalar && (g_desc.strides[1] == cols || rows == 1u));
  Access out_acc = Access::Write;
  auto check_in = [&](const TensorDesc& td, bool allow_inplace) {
    bool exact = false;
    if (!detail::same_domain_ranges_overlap(out, out_bytes, td.addr, td.byte_span(), &exact)) {
      return;
    }
    if (!(exact && allow_inplace && dtype_size(td.dtype) == dtype_size(dtype))) {
      throw std::invalid_argument("gated_mul_add: unsafe output/input aliasing");
    }
    out_acc = Access::ReadWrite;
  };
  check_in(x_desc, x_contig);
  check_in(g_desc, g_contig);
  std::vector<TensorDesc> in_descs{x_desc, g_desc};
  if (use_res) {
    const TensorDesc r_desc = TensorDesc::read(residual, dtype, {cols, rows});
    check_in(r_desc, true);
    in_descs.push_back(r_desc);
  }
  launch_pointwise(stream, cache, spec, in_descs,
                   {TensorDesc::contiguous(out, dtype, out_acc, {cols, rows})}, rows, cols);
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
void embedding(Stream& stream, KernelCache& cache,
               AddrRef weight, AddrRef indices, AddrRef out,
               uint32_t num_tokens, uint32_t vocab_size, uint32_t hidden_dim,
               bool indices_are_i64, AddrRef oob_flag) {
  check_tpc_dim_i32(num_tokens, "embedding", "num_tokens");
  check_tpc_dim_i32(vocab_size, "embedding", "vocab_size");
  check_tpc_dim_i32(hidden_dim, "embedding", "hidden_dim");
  if (!has_addr(weight) || !has_addr(indices) || !has_addr(out)) {
    throw std::invalid_argument("embedding: null device address");
  }
  const uint64_t weight_bytes = static_cast<uint64_t>(vocab_size) * hidden_dim * 2ull;
  const uint64_t idx_bytes = static_cast<uint64_t>(num_tokens) * (indices_are_i64 ? 8ull : 4ull);
  const uint64_t out_bytes = static_cast<uint64_t>(num_tokens) * hidden_dim * 2ull;
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          weight, static_cast<size_t>(weight_bytes));
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          indices, static_cast<size_t>(idx_bytes));

  const bool check_oob = has_addr(oob_flag);
  const TpcKernel& kern = cache.load_aot("common/embedding_bf16");
  const TensorDesc w_desc =
      TensorDesc::read(weight, DType::BF16, {hidden_dim, vocab_size})
          .with_accessed_bytes(out_bytes);
  const TensorDesc idx_desc = indices_are_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, num_tokens})
      : TensorDesc::read(indices, DType::INT32, {num_tokens});
  const TensorDesc o_desc = TensorDesc::write(out, DType::BF16, {hidden_dim, num_tokens});
  const TensorDesc oob_desc = check_oob
      ? TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull)
      : TensorDesc::read(out, DType::INT32, {64u, 1u}).with_accessed_bytes(0ull);

  const uint32_t col_blocks = div_ceil(hidden_dim, 128u);
  const uint32_t row_mult = output_cacheline_row_mult({o_desc});
  TpcLaunchParams lp{};
  if (row_mult == 1u) {
    lp = make_2d_tile_launch(col_blocks, num_tokens);
  } else {
    // Non-256B-aligned row stride: keep entire rows per core and align row chunks to 256B.
    const uint32_t raw_box_r = std::max(1u, div_ceil(num_tokens, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {col_blocks, num_tokens, 1u, 1u, 1u};
    lp.box = {col_blocks, box_r, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(vocab_size), SrfArg(indices_are_i64 ? 1u : 0u), SrfArg(check_oob ? 1u : 0u)};
  stream.tpc(kern, {w_desc, idx_desc, o_desc, oob_desc}, lp);
}

void quantized_embedding_gather(Stream& stream, KernelCache& cache,
                                AddrRef weight, AddrRef scale,
                                AddrRef indices, AddrRef out,
                                const QuantizedGatherConfig& cfg) {
  const detail::QuantizedGatherSlabPlan p = detail::plan_quantized_gather_slabs(cfg);
  if (!has_addr(weight) || !has_addr(indices) || !has_addr(out)) {
    throw std::invalid_argument("quantized_embedding_gather: null device address");
  }
  const bool need_scale = (cfg.mode != TableQuantMode::BF16);
  if (need_scale && !has_addr(scale)) {
    throw std::invalid_argument(
        "quantized_embedding_gather: quantized mode requires non-null scale address");
  }

  stream.require_disjoint(out, p.out_bytes, weight, p.weight_bytes);
  stream.require_disjoint(out, p.out_bytes, indices, p.idx_bytes);
  if (need_scale) {
    stream.require_disjoint(out, p.out_bytes, scale, p.scale_bytes);
  }

  // Table rows are gathered indirectly via runtime indices (including OOB skips);
  // mark backing table/scale descriptors DynamicUnknown so profiler HBM stats
  // never equate full-table capacity with dynamic traffic.
  const TensorDesc w_desc = TensorDesc::read(
      weight, p.weight_dtype, {p.row_elems_w, p.slab_rows, p.num_slabs})
      .with_dynamic_unknown_bytes();
  const TensorDesc idx_desc = cfg.indices_are_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, cfg.num_indices})
      : TensorDesc::read(indices, DType::INT32, {cfg.num_indices});
  const TensorDesc o_desc = TensorDesc::write(out, DType::BF16, {cfg.dim, cfg.num_indices});

  const uint32_t col_blocks = div_ceil(cfg.dim, p.tile_cols);
  const uint32_t row_mult = output_cacheline_row_mult({o_desc});
  TpcLaunchParams lp{};
  if (row_mult == 1u) {
    lp = make_2d_tile_launch(col_blocks, cfg.num_indices);
  } else {
    // Non-256B-aligned row stride: keep entire rows per core and align row chunks to 256B.
    const uint32_t raw_box_r = std::max(1u, div_ceil(cfg.num_indices, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {col_blocks, cfg.num_indices, 1u, 1u, 1u};
    lp.box = {col_blocks, box_r, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(static_cast<uint32_t>(cfg.row_lo & 0xFFFFFFFFull)),
      SrfArg(static_cast<uint32_t>(cfg.row_lo >> 32)),
      SrfArg(static_cast<uint32_t>(cfg.num_rows & 0xFFFFFFFFull)),
      SrfArg(static_cast<uint32_t>(cfg.num_rows >> 32)),
      SrfArg(p.slab_shift),
      SrfArg(cfg.indices_are_i64 ? 1u : 0u),
  };

  if (cfg.mode == TableQuantMode::BF16) {
    const TpcKernel& kern = cache.load_aot("common/quantized_embedding_gather_bf16");
    stream.tpc(kern, {w_desc, idx_desc, o_desc}, lp);
  } else {
    const TensorDesc s_desc = TensorDesc::read(
        scale, DType::UINT8, {p.row_elems_s, p.slab_rows, p.num_slabs})
        .with_dynamic_unknown_bytes();
    const char* aot_name = "common/quantized_embedding_gather_mxfp4";
    if (cfg.mode == TableQuantMode::FP8_E4M3_UE8M0) {
      aot_name = "common/quantized_embedding_gather_fp8";
    } else if (cfg.mode == TableQuantMode::FP8_E4M3FN_UE8M0) {
      aot_name = "common/quantized_embedding_gather_fp8fn";
    }
    const TpcKernel& kern = cache.load_aot(aot_name);
    stream.tpc(kern, {w_desc, s_desc, idx_desc, o_desc}, lp);
  }
}

void rms_norm(Stream& stream, KernelCache& cache,
              AddrRef x, AddrRef gamma, AddrRef out,
              uint32_t rows, uint32_t cols,
              float eps, float weight_offset,
              uint32_t x_row_stride) {
  const char* where = "rms_norm";
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(cols, where, "cols");
  const TensorDesc x_desc =
      make_2d_read_desc(x, DType::BF16, cols, rows, x_row_stride, where, "x_row_stride");
  const TensorDesc g_desc = TensorDesc::read(gamma, DType::BF16, {cols});
  const bool x_contig = (x_desc.strides[1] == cols || rows == 1u);
  const Access out_access = (x_contig && same_addr(out, x)) ? Access::ReadWrite : Access::Write;
  const TensorDesc out_desc = TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows});
  if (!x_contig) {
    reject_same_domain_overlap(
        AddrSpan{"out", out, out_desc.byte_span()},
        AddrSpan{"x", x, x_desc.byte_span()}, where);
  }
  const auto& spec = get_rms_norm_spec();
  if (x_contig) {
    launch_row_reduce(
        stream, cache, spec, {x, gamma}, {out}, rows, cols,
        {SrfArg::f32(eps), SrfArg::f32(weight_offset)});
  } else {
    reject_same_domain_overlap(
        AddrSpan{"out", out, out_desc.byte_span()},
        AddrSpan{"gamma", gamma, g_desc.byte_span()}, where);
    launch_row_reduce(
        stream, cache, spec, {x_desc, g_desc}, {out_desc}, rows,
        {SrfArg::f32(eps), SrfArg::f32(weight_offset)});
  }
}

void fused_add_rms_norm(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef residual, AddrRef gamma,
                        AddrRef residual_out, AddrRef norm_out,
                        uint32_t rows, uint32_t cols,
                        float eps, float weight_offset) {
  check_tpc_dim_i32(rows, "fused_add_rms_norm", "rows");
  check_tpc_dim_i32(cols, "fused_add_rms_norm", "cols");
  // Exact BF16 residual boundary contract: round sum to BF16 before sum_sq and norm.
  const auto& spec = get_fused_add_rms_norm_spec();
  launch_row_reduce(
      stream, cache, spec, {x, residual, gamma}, {residual_out, norm_out}, rows, cols,
      {SrfArg::f32(eps), SrfArg::f32(weight_offset)});
}

void rms_norm_gated(Stream& stream, KernelCache& cache,
                    AddrRef x, AddrRef gate, AddrRef gamma, AddrRef out,
                    uint32_t rows, uint32_t cols,
                    float eps, bool sigmoid_gate,
                    bool norm_before_gate, bool gamma_f32,
                    uint32_t x_row_stride, uint32_t gate_row_stride) {
  const char* where = "rms_norm_gated";
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(cols, where, "cols");
  const DType gamma_dt = gamma_f32 ? DType::FP32 : DType::BF16;
  const TensorDesc x_desc =
      make_2d_read_desc(x, DType::BF16, cols, rows, x_row_stride, where, "x_row_stride");
  const TensorDesc gate_desc =
      make_2d_read_desc(gate, DType::BF16, cols, rows, gate_row_stride, where, "gate_row_stride");
  const TensorDesc gamma_desc = TensorDesc::read(gamma, gamma_dt, {cols});
  const bool x_contig = (x_desc.strides[1] == cols || rows == 1u);
  const bool gate_contig = (gate_desc.strides[1] == cols || rows == 1u);
  const Access out_access =
      ((x_contig && same_addr(out, x)) || (gate_contig && same_addr(out, gate)))
          ? Access::ReadWrite
          : Access::Write;
  const TensorDesc out_desc = TensorDesc::contiguous(out, DType::BF16, out_access, {cols, rows});
  if (!x_contig) {
    reject_same_domain_overlap(
        AddrSpan{"out", out, out_desc.byte_span()},
        AddrSpan{"x", x, x_desc.byte_span()}, where);
  }
  if (!gate_contig) {
    reject_same_domain_overlap(
        AddrSpan{"out", out, out_desc.byte_span()},
        AddrSpan{"gate", gate, gate_desc.byte_span()}, where);
  }

  // Unified direct VLIW RowReduce execution (VLM-cached, single-pass gate, graph-fusible).
  const auto& spec = get_rms_norm_gated_spec(sigmoid_gate, norm_before_gate, gamma_f32);

  if (x_contig && gate_contig) {
    launch_row_reduce(
        stream, cache, spec, {x, gate, gamma}, {out}, rows, cols,
        {SrfArg::f32(eps)});
  } else {
    reject_same_domain_overlap(
        AddrSpan{"out", out, out_desc.byte_span()},
        AddrSpan{"gamma", gamma, gamma_desc.byte_span()}, where);
    launch_row_reduce(
        stream, cache, spec, {x_desc, gate_desc, gamma_desc}, {out_desc}, rows,
        {SrfArg::f32(eps)});
  }
}

void fp8_row_quant(Stream& stream, KernelCache& cache,
                   AddrRef x_bf16, AddrRef out_fp8, AddrRef out_row_scale,
                   uint32_t rows, uint32_t cols, float fp8_max) {
  check_tpc_dim_i32(rows, "fp8_row_quant", "rows");
  check_tpc_dim_i32(cols, "fp8_row_quant", "cols");
  if (fp8_max <= 0.0f || fp8_max > 240.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("fp8_row_quant: fp8_max must be finite in (0, 240]");
  }
  launch_row_reduce(
      stream, cache, get_fp8_row_quant_spec(),
      {TensorDesc::read(x_bf16, DType::BF16, {cols, rows})},
      {TensorDesc::write(out_fp8, DType::FP8_143, {cols, rows}),
       TensorDesc::write(out_row_scale, DType::FP32, {1u, rows})},
      rows, {SrfArg::f32(fp8_max), SrfArg::f32(1.0f / fp8_max)});
}

size_t block_fp8_linear(Stream& stream, KernelCache& cache, SramArena& sram,
                      AddrRef x_bf16, AddrRef w_fp8, AddrRef w_scale,
                      AddrRef bias, AddrRef residual, AddrRef out_bf16,
                      uint32_t M, uint32_t N, uint32_t K,
                      uint32_t block_n, uint32_t block_k,
                      DType bias_dtype, float fp8_max) {
  check_tpc_dim_i32(M, "block_fp8_linear", "M");
  check_tpc_dim_i32(N, "block_fp8_linear", "N");
  check_tpc_dim_i32(K, "block_fp8_linear", "K");
  if (block_k != 128u) {
    throw std::invalid_argument("block_fp8_linear: block_k must be 128");
  }
  check_tpc_dim_i32(block_n, "block_fp8_linear", "block_n");
  if (!has_addr(x_bf16) || !has_addr(w_fp8) || !has_addr(w_scale) || !has_addr(out_bf16)) {
    throw std::invalid_argument("block_fp8_linear: null device address");
  }
  if (fp8_max <= 0.0f || fp8_max > 240.0f || !std::isfinite(fp8_max)) {
    throw std::invalid_argument("block_fp8_linear: fp8_max must be finite in (0, 240]");
  }
  if (bias_dtype != DType::BF16 && bias_dtype != DType::FP32) {
    throw std::invalid_argument("block_fp8_linear: bias_dtype must be BF16 or FP32");
  }
  const bool has_bias = has_addr(bias);
  const bool has_res  = has_addr(residual);
  const bool bias_f32 = (bias_dtype == DType::FP32);
  const auto plan = detail::plan_block_fp8(M, N, K, sram.available_aligned(256u));
  const uint32_t n_nb = div_ceil(N, block_n);
  const size_t x_bytes   = static_cast<size_t>(M) * K * 2u;
  const size_t w_bytes   = static_cast<size_t>(N) * K;
  const size_t ws_bytes  = static_cast<size_t>(n_nb) * plan.blocks * 4u;
  const size_t out_bytes = static_cast<size_t>(M) * N * 2u;
  const size_t b_bytes   = static_cast<size_t>(N) * (bias_f32 ? 4u : 2u);
  stream.require_disjoint(out_bf16, out_bytes, x_bf16, x_bytes);
  stream.require_disjoint(out_bf16, out_bytes, w_fp8, w_bytes);
  stream.require_disjoint(out_bf16, out_bytes, w_scale, ws_bytes);
  if (has_bias) stream.require_disjoint(out_bf16, out_bytes, bias, b_bytes);
  if (has_res && !same_addr(residual, out_bf16)) {
    stream.require_disjoint(out_bf16, out_bytes, residual, out_bytes);
  }

  detail::SramReservation reservation(sram);
  const AddrRef xq = sram.alloc(plan.bytes, 256u);
  const AddrRef xs = xq + int64_t(plan.scale_offset);
  const AddrRef partial = xq + int64_t(plan.partial_offset);
  const auto& quant = cache.load_aot("quant/fp8_group_quant_bf16");
  const auto& reduce = cache.load_aot("quant/block_fp8_scale_acc");
  const uint32_t flags = uint32_t(has_bias) | (uint32_t(bias_f32) << 1) | (uint32_t(has_res) << 2);
  const auto ws = TensorDesc::read(w_scale, DType::FP32, {plan.blocks, n_nb});
  const auto b = has_bias ? TensorDesc::read(bias, bias_dtype, {N})
                          : TensorDesc::read(w_scale, DType::BF16, {1u});

  stream.run_batched([&] {
    for (uint32_t row = 0; row < M; row += plan.tile) {
      const uint32_t m = std::min(plan.tile, M - row);
      // Batch along K using views of the original matrices. Only a short
      // final block needs another descriptor, with its actual CD width.
      auto product = [&](uint32_t col, uint32_t start, uint32_t batch, uint32_t width) {
        GemmParams gp{};
        gp.addr_a = xq + int64_t(start) * block_k;
        gp.addr_b = w_fp8 + int64_t(col) * K + int64_t(start) * block_k;
        gp.N = std::min(plan.columns, N - col);
        gp.addr_c = partial + int64_t(start) * m * gp.N * 4;
        gp.M = m;
        gp.K = width;
        gp.batch = batch;
        gp.lda = gp.ldb = K;
        gp.stride_a = gp.stride_b = block_k;
        gp.dtype_in = DType::FP8_143;
        gp.dtype_out = DType::FP32;
        gp.trans_b = true;
        return gp;
      };
      const uint32_t full = K / block_k;
      const uint32_t tail = K % block_k;
      if (stream.is_capturing()) {
        size_t mme = 0;
        for (uint32_t col = 0; col < N; col += plan.columns) {
          if (full) mme += count_gemm_activations(product(col, 0, full, block_k));
          if (tail) mme += count_gemm_activations(product(col, full, 1, tail));
        }
        detail::check_capture_op_budget(stream, 1u + div_ceil(N, plan.columns), mme, "block_fp8_linear");
      }
      const auto q = TensorDesc::write(xq, DType::FP8_143, {K, m});
      auto lp = detail::make_cacheline_row_launch(m, {q});
      lp.srfs = {SrfArg::f32(fp8_max), SrfArg::f32(1.f / fp8_max)};
      stream.tpc(quant, {
          TensorDesc::read(x_bf16 + int64_t(row) * K * 2, DType::BF16, {K, m}),
          q, TensorDesc::write(xs, DType::FP32, {plan.scale_stride, m})}, lp);

      const int64_t offset = int64_t(row) * N * 2;
      const bool multi_strip = (plan.columns < N);
      const bool inplace_res = has_res && same_addr(residual, out_bf16);
      const Access dst_access = (multi_strip || inplace_res) ? Access::ReadWrite : Access::Write;
      const auto res = has_res ? TensorDesc::read(residual + offset, DType::BF16, {N, m})
                               : TensorDesc::read(w_scale, DType::BF16, {1u});
      for (uint32_t col = 0; col < N; col += plan.columns) {
        const uint32_t n = std::min(plan.columns, N - col);
        if (full) stream.gemm(product(col, 0, full, block_k));
        if (tail) stream.gemm(product(col, full, 1, tail));
        lp = make_2d_tile_launch(div_ceil(n, 128u), m);
        if (N % 128u || !stream.try_require_aligned(out_bf16 + offset, 256u)) {
          lp.box = lp.grid;
          lp.enable_two_boxes = false;
        }
        lp.srfs = {SrfArg(block_n), SrfArg(flags), SrfArg(col)};
        const uint64_t strip_bytes = static_cast<uint64_t>(m) * n * 2ull;
        const auto dst_strip = TensorDesc::contiguous(
            out_bf16 + offset, DType::BF16, dst_access, {N, m})
            .with_accessed_bytes(strip_bytes);
        const auto res_strip = has_res ? res.with_accessed_bytes(strip_bytes) : res;
        stream.tpc(reduce, {
            TensorDesc::read(partial, DType::FP32, {n, m, plan.blocks}),
            TensorDesc::read(xs, DType::FP32, {plan.scale_stride, m}),
            ws, b, res_strip, dst_strip}, lp);
      }
    }
  });
  return reservation.bytes();
}

// Channel-scaled FP8_143 [N,K] weights. For native FP8_143 [M,K] X,
// x_scales contains one or M contiguous FP32 values. With no scales,
// quantize BF16 X in SRAM by a power of two per row. Returns SRAM bytes.
size_t fp8_linear(Stream& stream, KernelCache& cache, SramArena& sram,
                  AddrRef x, AddrRef x_scales, uint32_t scale_count,
                  AddrRef w, AddrRef scales, AddrRef bias, AddrRef residual,
                  AddrRef out, uint32_t m, uint32_t n, uint32_t k,
                  DType bias_dtype, float fp8_max) {
  check_tpc_dim_i32(m, "fp8_linear", "M");
  check_tpc_dim_i32(n, "fp8_linear", "N");
  check_tpc_dim_i32(k, "fp8_linear", "K");
  const bool quantize = !has_addr(x_scales);
  if (quantize ? scale_count != 0 : (scale_count != 1 && scale_count != m))
    throw std::invalid_argument("fp8_linear: expected one scale or one scale per native row");
  if (!(fp8_max > 0 && fp8_max <= 240.0f))
    throw std::invalid_argument("fp8_linear: expected an FP8 limit in (0,240]");
  if (!has_addr(x) || !has_addr(w) || !has_addr(scales) || !has_addr(out))
    throw std::invalid_argument("fp8_linear: missing input, weight, scale or output");
  const bool add_bias = has_addr(bias), add_res = has_addr(residual);
  if (add_bias && bias_dtype != DType::BF16 && bias_dtype != DType::FP32)
    throw std::invalid_argument("fp8_linear: expected BF16 or FP32 bias");
  const size_t out_bytes = 2ull * m * n;
  stream.require_disjoint(out, out_bytes, x, (quantize ? 2ull : 1ull) * m * k);
  if (!quantize) stream.require_disjoint(out, out_bytes, x_scales, 4ull * scale_count);
  stream.require_disjoint(out, out_bytes, w, 1ull * n * k);
  stream.require_disjoint(out, out_bytes, scales, 4ull * n);
  if (add_bias) stream.require_disjoint(out, out_bytes, bias, size_t(n) * dtype_size(bias_dtype));
  if (add_res && !same_addr(residual, out)) stream.require_disjoint(out, out_bytes, residual, out_bytes);

  const auto [tile, slots, sc_off, acc_off, slot_bytes] =
      detail::plan_fp8_linear(m, n, k, sram.available_aligned(256u), quantize);
  const size_t workspace = slots * slot_bytes;
  detail::SramReservation reservation(sram);
  const AddrRef base(sram.alloc(workspace, 256u));
  const auto& quant_spec = get_fp8_pow2_quant_spec();
  const auto& epi_spec = get_fp8_linear_epilogue_spec(add_bias, bias_dtype, add_res);
  const uint32_t count = div_ceil(m, tile);
  auto slot = [&](uint32_t i) { return base + int64_t(i % slots * slot_bytes); };
  auto gemm = [&](uint32_t i) {
    GemmParams gp{};
    gp.addr_a = quantize ? slot(i) : x + int64_t(i * tile) * k;
    gp.addr_b = w;
    gp.addr_c = slot(i) + int64_t(acc_off);
    gp.M = std::min(tile, m - i * tile);
    gp.K = k;
    gp.N = n;
    gp.dtype_in = DType::FP8_143;
    gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    return gp;
  };
  if (stream.is_capturing()) {
    const size_t acts = (count - 1ull) * count_gemm_activations(gemm(0))
                      + count_gemm_activations(gemm(count - 1));
    detail::check_capture_op_budget(stream, (quantize ? 2ull : 1ull) * count, acts, "fp8_linear");
  }
  stream.run_batched([&] {
    for (uint32_t i = 0; i < count + slots - 1; ++i) {
      if (i < count) {
        const auto gp = gemm(i);
        if (quantize) {
          // Pure-VLIW native BF16 Pow2 producer (4x-unrolled absmax + 2x256 BF16->FP8 pack),
          // automatically fusing with upstream captured producers (RMSNorm/SwiGLU) in Graph::compile().
          launch_row_reduce(
              stream, cache, quant_spec,
              {TensorDesc::read(x + int64_t(i * tile) * k * 2, DType::BF16, {k, gp.M})},
              {TensorDesc::write(gp.addr_a, DType::FP8_143, {k, gp.M}),
               TensorDesc::write(slot(i) + int64_t(sc_off), DType::FP32, {64, gp.M})},
              gp.M, {SrfArg::f32(fp8_max), SrfArg::f32(1.0f / fp8_max)});
        }
        stream.gemm(gp);
      }
      if (i + 1 < slots) continue;
      const uint32_t t = i + 1 - slots;
      const auto gp = gemm(t);
      const uint32_t rows = gp.M;
      const int64_t offset = int64_t(t * tile) * n * 2;
      const Access dst_access =
          (add_res && same_addr(residual, out)) ? Access::ReadWrite : Access::Write;
      const auto dst = TensorDesc::contiguous(out + offset, DType::BF16, dst_access, {n, rows});
      const auto rs = quantize
          ? TensorDesc::read(slot(t) + int64_t(sc_off), DType::FP32, {64, rows})
          : (scale_count == 1u
                 ? TensorDesc::strided(x_scales, DType::FP32, Access::Read, {1u, rows}, {1u, 0u})
                 : TensorDesc::read(x_scales + int64_t(t * tile) * 4, DType::FP32, {1u, rows}));
      std::vector<TensorDesc> epi_in;
      epi_in.reserve(5u);
      epi_in.push_back(TensorDesc::read(gp.addr_c, DType::FP32, {n, gp.M}));
      epi_in.push_back(rs);
      epi_in.push_back(TensorDesc::read(scales, DType::FP32, {n}));
      if (add_bias) epi_in.push_back(TensorDesc::read(bias, bias_dtype, {n}));
      if (add_res) epi_in.push_back(TensorDesc::read(residual + offset, DType::BF16, {n, rows}));
      // Pure-VLIW ColVec-hoisted 4x-row-unrolled epilogue (zero AOT dual-track; automatically
      // eligible for downstream Graph::compile() fusion into add/RMSNorm!).
      launch_pointwise(stream, cache, epi_spec, epi_in, {dst}, rows, n);
    }
  });
  return reservation.bytes();
}

void stream_mix_combine(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef weights, AddrRef out,
                        uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim) {
  const char* where = "stream_mix_combine";
  if (num_streams == 0u || num_streams > 16u) {
    throw std::invalid_argument("stream_mix_combine: num_streams must be in [1, 16]");
  }
  if (num_tokens == 0u || hidden_dim == 0u) return;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(hidden_dim, where, "hidden_dim");
  if (!has_addr(x) || !has_addr(weights) || !has_addr(out)) {
    throw std::invalid_argument("stream_mix_combine: null device address");
  }

  const size_t x_bytes   = static_cast<size_t>(num_tokens) * num_streams * hidden_dim * 2u;
  const size_t w_bytes   = static_cast<size_t>(num_tokens) * num_streams * 4u;
  const size_t out_bytes = static_cast<size_t>(num_tokens) * hidden_dim * 2u;
  stream.require_disjoint(out, out_bytes, x, x_bytes);
  stream.require_disjoint(out, out_bytes, weights, w_bytes);

  const TpcKernel& kern = cache.load_aot("common/stream_mix_combine_bf16");
  const TensorDesc x_desc = TensorDesc::read(x, DType::BF16, {hidden_dim, num_streams, num_tokens});
  const TensorDesc w_desc = TensorDesc::read(weights, DType::FP32, {num_streams, num_tokens});
  const TensorDesc o_desc = TensorDesc::write(out, DType::BF16, {hidden_dim, num_tokens});

  const uint32_t col_blocks = div_ceil(hidden_dim, 128u);
  const uint32_t row_mult = output_cacheline_row_mult({o_desc});
  TpcLaunchParams lp{};
  if (row_mult == 1u) {
    lp = make_2d_tile_launch(col_blocks, num_tokens);
  } else {
    const uint32_t raw_box_r = std::max(1u, div_ceil(num_tokens, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {col_blocks, num_tokens, 1u, 1u, 1u};
    lp.box  = {col_blocks, box_r, 1u, 1u, 1u};
  }
  stream.tpc(kern, {x_desc, w_desc, o_desc}, lp);
}

void stream_mix_post(Stream& stream, KernelCache& cache,
                     AddrRef y, AddrRef residual,
                     AddrRef post_weights, AddrRef comb_matrix,
                     AddrRef out,
                     uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim) {
  const char* where = "stream_mix_post";
  if (num_streams == 0u || num_streams > 16u) {
    throw std::invalid_argument("stream_mix_post: num_streams must be in [1, 16]");
  }
  if (num_tokens == 0u || hidden_dim == 0u) return;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(hidden_dim, where, "hidden_dim");
  if (!has_addr(y) || !has_addr(residual) || !has_addr(post_weights) ||
      !has_addr(comb_matrix) || !has_addr(out)) {
    throw std::invalid_argument("stream_mix_post: null device address");
  }

  const size_t y_bytes   = static_cast<size_t>(num_tokens) * hidden_dim * 2u;
  const size_t res_bytes = static_cast<size_t>(num_tokens) * num_streams * hidden_dim * 2u;
  const size_t p_bytes   = static_cast<size_t>(num_tokens) * num_streams * 4u;
  const size_t c_bytes   = static_cast<size_t>(num_tokens) * num_streams * num_streams * 4u;
  stream.require_disjoint(out, res_bytes, y, y_bytes);
  stream.require_disjoint(out, res_bytes, post_weights, p_bytes);
  stream.require_disjoint(out, res_bytes, comb_matrix, c_bytes);
  const bool inplace = same_addr(out, residual);
  if (!inplace) {
    stream.require_disjoint(out, res_bytes, residual, res_bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/stream_mix_post_bf16");
  const TensorDesc y_desc = TensorDesc::read(y, DType::BF16, {hidden_dim, num_tokens});
  const TensorDesc r_desc = TensorDesc::read(residual, DType::BF16, {hidden_dim, num_streams, num_tokens});
  const TensorDesc p_desc = TensorDesc::read(post_weights, DType::FP32, {num_streams, num_tokens});
  const TensorDesc c_desc = TensorDesc::read(comb_matrix, DType::FP32, {num_streams, num_streams, num_tokens});
  const TensorDesc o_desc = TensorDesc::contiguous(
      out, DType::BF16, inplace ? Access::ReadWrite : Access::Write,
      {hidden_dim, num_streams, num_tokens});

  const uint32_t col_blocks = div_ceil(hidden_dim, 128u);
  const uint32_t row_mult = output_cacheline_row_mult(
      {TensorDesc::write(out, DType::BF16, {hidden_dim * num_streams, num_tokens})});
  TpcLaunchParams lp{};
  if ((hidden_dim % 128u) == 0u) {
    lp = make_2d_tile_launch(col_blocks, num_tokens);
  } else {
    const uint32_t raw_box_r = std::max(1u, div_ceil(num_tokens, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {col_blocks, num_tokens, 1u, 1u, 1u};
    lp.box  = {col_blocks, box_r, 1u, 1u, 1u};
  }
  stream.tpc(kern, {y_desc, r_desc, p_desc, c_desc, o_desc}, lp);
}

void stream_mix_sinkhorn(Stream& stream, KernelCache& cache,
                         AddrRef mixes, AddrRef scale, AddrRef base,
                         AddrRef out_pre, AddrRef out_post, AddrRef out_comb,
                         uint32_t num_tokens, uint32_t num_streams,
                         uint32_t sinkhorn_iters, float eps) {
  const char* where = "stream_mix_sinkhorn";
  if (num_streams == 0u || num_streams > 10u) {
    throw std::invalid_argument("stream_mix_sinkhorn: num_streams must be in [1, 10]");
  }
  if (sinkhorn_iters == 0u) {
    throw std::invalid_argument("stream_mix_sinkhorn: sinkhorn_iters must be >= 1");
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    throw std::invalid_argument("stream_mix_sinkhorn: eps must be finite and >= 0");
  }
  if (num_tokens == 0u) return;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  if (!has_addr(mixes) || !has_addr(scale) || !has_addr(base) ||
      !has_addr(out_pre) || !has_addr(out_post) || !has_addr(out_comb)) {
    throw std::invalid_argument("stream_mix_sinkhorn: null device address");
  }

  const uint32_t C = (2u + num_streams) * num_streams;
  const size_t mix_bytes  = static_cast<size_t>(num_tokens) * C * 4u;
  const size_t sc_bytes   = 3u * 4u;
  const size_t base_bytes = static_cast<size_t>(C) * 4u;
  const size_t pre_bytes  = static_cast<size_t>(num_tokens) * num_streams * 4u;
  const size_t comb_bytes = static_cast<size_t>(num_tokens) * num_streams * num_streams * 4u;
  for (const auto& out_pair : {std::pair{out_pre, pre_bytes},
                               std::pair{out_post, pre_bytes},
                               std::pair{out_comb, comb_bytes}}) {
    stream.require_disjoint(out_pair.first, out_pair.second, mixes, mix_bytes);
    stream.require_disjoint(out_pair.first, out_pair.second, scale, sc_bytes);
    stream.require_disjoint(out_pair.first, out_pair.second, base, base_bytes);
  }
  stream.require_disjoint(out_pre, pre_bytes, out_post, pre_bytes);
  stream.require_disjoint(out_pre, pre_bytes, out_comb, comb_bytes);
  stream.require_disjoint(out_post, pre_bytes, out_comb, comb_bytes);

  const uint64_t flat_comb = static_cast<uint64_t>(num_tokens) * num_streams * num_streams;
  check_tpc_dim_i32(flat_comb, where, "num_tokens * num_streams^2");
  const uint32_t flat_pre = num_tokens * num_streams;
  const uint32_t flat_comb32 = static_cast<uint32_t>(flat_comb);

  const TpcKernel& kern = cache.load_aot("common/stream_mix_sinkhorn_f32");
  const TensorDesc m_desc = TensorDesc::read(mixes, DType::FP32, {C, num_tokens, 1u});
  const TensorDesc s_desc = TensorDesc::read(scale, DType::FP32, {3u});
  const TensorDesc b_desc = TensorDesc::read(base, DType::FP32, {C});
  const TensorDesc pre_desc  = TensorDesc::write(out_pre, DType::FP32, {flat_pre});
  const TensorDesc post_desc = TensorDesc::write(out_post, DType::FP32, {flat_pre});
  const TensorDesc comb_desc = TensorDesc::write(out_comb, DType::FP32, {flat_comb32});

  const TpcLaunchParams lp_base = make_cacheline_row_launch(
      num_tokens,
      {TensorDesc::write(out_pre, DType::FP32, {num_streams, num_tokens}),
       TensorDesc::write(out_post, DType::FP32, {num_streams, num_tokens}),
       TensorDesc::write(out_comb, DType::FP32, {num_streams * num_streams, num_tokens})});
  TpcLaunchParams lp = lp_base;
  lp.srfs = {SrfArg(num_tokens), SrfArg(num_streams), SrfArg(0u), SrfArg(sinkhorn_iters),
             SrfArg::f32(1.0f), SrfArg::f32(0.0f), SrfArg::f32(eps)};
  stream.tpc(kern, {m_desc, s_desc, b_desc, pre_desc, post_desc, comb_desc}, lp);
}

size_t stream_mix_stats(Stream& stream, KernelCache& cache, SramArena& sram,
                      AddrRef x_bf16, AddrRef proj_weight_f32,
                      AddrRef scale_f32, AddrRef base_f32,
                      AddrRef out_pre, AddrRef out_post, AddrRef out_comb,
                      uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim,
                      uint32_t sinkhorn_iters, float rms_eps, float eps) {
  const char* where = "stream_mix_stats";
  if (num_streams == 0u || num_streams > 10u) {
    throw std::invalid_argument("stream_mix_stats: num_streams must be in [1, 10]");
  }
  if (hidden_dim == 0u) {
    throw std::invalid_argument("stream_mix_stats: hidden_dim must be > 0");
  }
  if (sinkhorn_iters == 0u) {
    throw std::invalid_argument("stream_mix_stats: sinkhorn_iters must be >= 1");
  }
  if (!std::isfinite(rms_eps) || rms_eps < 0.0f || !std::isfinite(eps) || eps < 0.0f) {
    throw std::invalid_argument("stream_mix_stats: rms_eps and eps must be finite and >= 0");
  }
  if (num_tokens == 0u) return 0;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  const uint64_t D64 = static_cast<uint64_t>(num_streams) * hidden_dim;
  check_tpc_dim_i32(D64, where, "num_streams * hidden_dim");
  check_tpc_dim_i32(static_cast<uint64_t>(num_tokens) * num_streams * num_streams,
                    where, "num_tokens * num_streams^2");
  if (!has_addr(x_bf16) || !has_addr(proj_weight_f32) || !has_addr(scale_f32) ||
      !has_addr(base_f32) || !has_addr(out_pre) || !has_addr(out_post) || !has_addr(out_comb)) {
    throw std::invalid_argument("stream_mix_stats: null device address");
  }

  const uint32_t D = static_cast<uint32_t>(D64);
  const uint32_t C = (2u + num_streams) * num_streams;
  const uint32_t sram_stride = (C + 1u + 63u) & ~63u;  // 64 or 128 FP32 (exact 256B CLs)

  const size_t x_bytes    = static_cast<size_t>(num_tokens) * D * 2u;
  const size_t w_bytes    = static_cast<size_t>(C) * D * 4u;
  const size_t sc_bytes   = 3u * 4u;
  const size_t base_bytes = static_cast<size_t>(C) * 4u;
  const size_t pre_bytes  = static_cast<size_t>(num_tokens) * num_streams * 4u;
  const size_t comb_bytes = static_cast<size_t>(num_tokens) * num_streams * num_streams * 4u;
  for (const auto& out_pair : {std::pair{out_pre, pre_bytes},
                               std::pair{out_post, pre_bytes},
                               std::pair{out_comb, comb_bytes}}) {
    stream.require_disjoint(out_pair.first, out_pair.second, x_bf16, x_bytes);
    stream.require_disjoint(out_pair.first, out_pair.second, proj_weight_f32, w_bytes);
    stream.require_disjoint(out_pair.first, out_pair.second, scale_f32, sc_bytes);
    stream.require_disjoint(out_pair.first, out_pair.second, base_f32, base_bytes);
  }
  stream.require_disjoint(out_pre, pre_bytes, out_post, pre_bytes);
  stream.require_disjoint(out_pre, pre_bytes, out_comb, comb_bytes);
  stream.require_disjoint(out_post, pre_bytes, out_comb, comb_bytes);

  const uint32_t row_mult = output_cacheline_row_mult(
      {TensorDesc::write(out_pre, DType::FP32, {num_streams, num_tokens}),
       TensorDesc::write(out_post, DType::FP32, {num_streams, num_tokens}),
       TensorDesc::write(out_comb, DType::FP32, {num_streams * num_streams, num_tokens})});

  const size_t avail_sram = sram.available_aligned(256u) & ~size_t{255u};
  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };

  detail::SramReservation reservation(sram);

  const TpcKernel& k_proj = cache.load_aot("common/stream_mix_proj_f32");
  const TpcKernel& k_sink = cache.load_aot("common/stream_mix_sinkhorn_f32");
  const TensorDesc w_desc = TensorDesc::read(proj_weight_f32, DType::FP32, {D, C});
  const TensorDesc s_desc = TensorDesc::read(scale_f32, DType::FP32, {3u});
  const TensorDesc b_desc = TensorDesc::read(base_f32, DType::FP32, {C});
  const float inv_d = 1.0f / static_cast<float>(D);

  // Weight-stationary 24-core split-D TPC caches up to 8 tokens/pass in VLM (1 pass for T<=8,
  // 2 passes for T=9..16) and beats MME dual-BF16 split + GEMM across all T <= 16 on HL-225
  // (e.g., T=5: 19.9us vs 27.9us; T=8: 21.1us vs 31.9us; T=16: 31.8us vs 34.9us). Above 16
  // tokens (>= 3 TPC weight passes), MME wins (T=20: 34.9us vs 36.1us; T=32: 35.0us vs 44.7us).
  constexpr uint32_t kSplitDMaxTokens = 16u;
  const size_t w_half_bytes = align256(static_cast<size_t>(C) * D * 2u);
  const size_t mme_per_tok = static_cast<size_t>(sram_stride) * 2u * 4u;
  if (num_tokens > kSplitDMaxTokens && (D % 8u) == 0u) {
    if (2u * w_half_bytes + mme_per_tok > avail_sram) {
      throw std::runtime_error(
          "stream_mix_stats: insufficient 48 MiB SRAM for MME weight staging");
    }
    const size_t p_budget = avail_sram - 2u * w_half_bytes;
    uint32_t tile_t = static_cast<uint32_t>(std::min<size_t>(num_tokens, p_budget / mme_per_tok));
    if (tile_t < num_tokens && tile_t > row_mult) {
      tile_t = (tile_t / row_mult) * row_mult;
    }
    if (tile_t == 0u) {
      throw std::runtime_error(
          "stream_mix_stats: insufficient 48 MiB SRAM for MME partial staging");
    }
    {
      const size_t p_total = align256(static_cast<size_t>(tile_t) * mme_per_tok);
      const SramSlice sram_buf = sram.alloc(2u * w_half_bytes + p_total, 256u);
      const AddrRef w_hi_addr = AddrRef(sram_buf);
      const AddrRef w_lo_addr = AddrRef(sram_buf) + static_cast<int64_t>(w_half_bytes);
      const AddrRef partials_addr = AddrRef(sram_buf) + static_cast<int64_t>(2u * w_half_bytes);

      const CodegenKernelSpec& split_spec = get_cached_spec("stream_mix_split_w_bf16", []() {
        PointwiseBuilder b("stream_mix_split_w_bf16");
        Val w = b.input(DType::FP32);
        Val wh = b.cast(w, DType::BF16);
        Val wl = b.sub(w, wh);
        b.output(wh, DType::BF16);
        b.output(wl, DType::BF16);
        return b.build();
      });
      const TensorDesc wh_desc = TensorDesc::write(w_hi_addr, DType::BF16, {D, C});
      const TensorDesc wl_desc = TensorDesc::write(w_lo_addr, DType::BF16, {D, C});

      const bool pack_dual_w =
          (C <= 32u) && (2u * C <= sram_stride) &&
          ((static_cast<size_t>(C) * D * 2u) == w_half_bytes);

      if (stream.is_capturing()) {
        size_t need_tpc = 1u;
        size_t need_mme = 0u;
        for (uint32_t t0 = 0u; t0 < num_tokens; t0 += tile_t) {
          const uint32_t ct = std::min(tile_t, num_tokens - t0);
          need_tpc += 2u;
          GemmParams pg{};
          pg.addr_a = AddrRef(0x100000ull); pg.addr_b = AddrRef(0x200000ull); pg.addr_c = AddrRef(0x300000ull);
          pg.M = ct; pg.N = pack_dual_w ? (2u * C) : C; pg.K = D;
          pg.lda = D; pg.ldb = D; pg.ldc = sram_stride;
          pg.dtype_in = DType::BF16; pg.dtype_out = DType::FP32; pg.trans_b = true;
          const size_t acts = count_gemm_activations(pg);
          need_mme += pack_dual_w ? acts : (2u * acts);
        }
        detail::check_capture_op_budget(stream, need_tpc, need_mme, where);
      }

      stream.run_batched([&] {
        launch_pointwise(stream, cache, split_spec, {w_desc}, {wh_desc, wl_desc}, C, D);

        for (uint32_t t0 = 0u; t0 < num_tokens; t0 += tile_t) {
          const uint32_t ct = std::min(tile_t, num_tokens - t0);
          const int64_t x_off    = static_cast<int64_t>(t0) * D * 2ll;
          const int64_t pre_off  = static_cast<int64_t>(t0) * num_streams * 4ll;
          const int64_t comb_off = static_cast<int64_t>(t0) * num_streams * num_streams * 4ll;
          const size_t plane_bytes = static_cast<size_t>(ct) * sram_stride * 4u;
          const AddrRef plane1_addr = partials_addr + static_cast<int64_t>(plane_bytes);

          // Single-pass 24xTPC sum_sq into plane 1 (runs concurrently with MME into plane 0!).
          {
            TpcLaunchParams lp = make_row_launch(ct);
            lp.srfs = {SrfArg(D), SrfArg(ct), SrfArg(C), SrfArg(D), SrfArg(2u)};
            stream.tpc(k_proj,
                       {TensorDesc::read(x_bf16 + x_off, DType::BF16, {D, ct}),
                        w_desc,
                        TensorDesc::write(plane1_addr, DType::FP32, {sram_stride, ct, 1u})},
                       lp);
          }

          // Dual-BF16 MME FP32-accumulate projection into plane 0 (16-bit mantissa accuracy).
          {
            GemmParams gp{};
            gp.addr_a = x_bf16 + x_off;
            gp.addr_b = w_hi_addr;
            gp.addr_c = partials_addr;
            gp.M = ct;
            gp.N = pack_dual_w ? (2u * C) : C;
            gp.K = D;
            gp.lda = D;
            gp.ldb = D;
            gp.ldc = sram_stride;
            gp.dtype_in = DType::BF16;
            gp.dtype_out = DType::FP32;
            gp.trans_b = true;
            gp.accumulate = false;
            stream.gemm(gp);

            if (!pack_dual_w) {
              gp.addr_b = w_lo_addr;
              gp.accumulate = true;
              stream.gemm(gp);
            }
          }

          // RMS scale + Sinkhorn projection from (plane 0 = mixes, plane 1 = sum_sq).
          {
            TpcLaunchParams lp = make_cacheline_row_launch(
                stream, ct,
                {TensorDesc::write(out_pre + pre_off, DType::FP32, {num_streams, ct}),
                 TensorDesc::write(out_post + pre_off, DType::FP32, {num_streams, ct}),
                 TensorDesc::write(out_comb + comb_off, DType::FP32, {num_streams * num_streams, ct})});
            lp.srfs = {SrfArg(ct), SrfArg(num_streams),
                       SrfArg(static_cast<uint32_t>(pack_dual_w ? -2 : -1)), SrfArg(sinkhorn_iters),
                       SrfArg::f32(inv_d), SrfArg::f32(rms_eps), SrfArg::f32(eps)};
            stream.tpc(k_sink,
                       {TensorDesc::read(partials_addr, DType::FP32, {sram_stride, ct, 2u}),
                        s_desc, b_desc,
                        TensorDesc::write(out_pre + pre_off, DType::FP32, {ct * num_streams}),
                        TensorDesc::write(out_post + pre_off, DType::FP32, {ct * num_streams}),
                        TensorDesc::write(out_comb + comb_off, DType::FP32, {ct * num_streams * num_streams})},
                       lp);
          }
        }
      });
      return reservation.bytes();
    }
  }

  const bool split_d = (num_tokens <= kSplitDMaxTokens);
  const uint32_t num_parts =
      split_d ? std::max<uint32_t>(1u, std::min<uint32_t>(kNumTpcCores, div_ceil(D, 128u))) : 1u;
  const uint32_t d_chunk =
      split_d ? (div_ceil(div_ceil(D, num_parts), 128u) * 128u) : D;

  const size_t per_tok_bytes = static_cast<size_t>(sram_stride) * num_parts * 4u;
  uint32_t tile_t = static_cast<uint32_t>(std::min<size_t>(num_tokens, avail_sram / per_tok_bytes));
  if (tile_t < num_tokens && tile_t > row_mult) {
    tile_t = (tile_t / row_mult) * row_mult;
  }
  if (tile_t == 0u) {
    throw std::runtime_error("stream_mix_stats: SRAM partials exceed remaining 48 MiB SRAM");
  }
  if (stream.is_capturing()) {
    detail::check_capture_op_budget(
        stream, static_cast<size_t>(div_ceil(num_tokens, tile_t)) * 2u, 0u, where);
  }

  const size_t sram_bytes = align256(static_cast<size_t>(tile_t) * per_tok_bytes);
  const SramSlice sram_buf = sram.alloc(sram_bytes, 256u);
  const AddrRef partials_addr = AddrRef(sram_buf);

  stream.run_batched([&] {
    for (uint32_t t0 = 0u; t0 < num_tokens; t0 += tile_t) {
      const uint32_t ct = std::min(tile_t, num_tokens - t0);
      const int64_t x_off    = static_cast<int64_t>(t0) * D * 2ll;
      const int64_t pre_off  = static_cast<int64_t>(t0) * num_streams * 4ll;
      const int64_t comb_off = static_cast<int64_t>(t0) * num_streams * num_streams * 4ll;

      // Step 1: 24-core BF16->FP32 projection + sum_sq into 256B-aligned SRAM.
      {
        TpcLaunchParams lp{};
        if (split_d) {
          lp.grid = {num_parts, 1u, 1u, 1u, 1u};
          lp.box  = {1u, 1u, 1u, 1u, 1u};
        } else {
          lp = make_row_launch(ct);
        }
        lp.srfs = {SrfArg(D), SrfArg(ct), SrfArg(C), SrfArg(d_chunk), SrfArg(split_d ? 1u : 0u)};
        stream.tpc(k_proj,
                   {TensorDesc::read(x_bf16 + x_off, DType::BF16, {D, ct}),
                    w_desc,
                    TensorDesc::write(partials_addr, DType::FP32, {sram_stride, ct, num_parts})},
                   lp);
      }

      // Step 2: SRAM reduction + RMS scale + Sinkhorn projection -> 256B-safe outputs.
      {
        TpcLaunchParams lp = make_cacheline_row_launch(
            stream, ct,
            {TensorDesc::write(out_pre + pre_off, DType::FP32, {num_streams, ct}),
             TensorDesc::write(out_post + pre_off, DType::FP32, {num_streams, ct}),
             TensorDesc::write(out_comb + comb_off, DType::FP32, {num_streams * num_streams, ct})});
        lp.srfs = {SrfArg(ct), SrfArg(num_streams), SrfArg(num_parts), SrfArg(sinkhorn_iters),
                   SrfArg::f32(inv_d), SrfArg::f32(rms_eps), SrfArg::f32(eps)};
        stream.tpc(k_sink,
                   {TensorDesc::read(partials_addr, DType::FP32, {sram_stride, ct, num_parts}),
                    s_desc, b_desc,
                    TensorDesc::write(out_pre + pre_off, DType::FP32, {ct * num_streams}),
                    TensorDesc::write(out_post + pre_off, DType::FP32, {ct * num_streams}),
                    TensorDesc::write(out_comb + comb_off, DType::FP32, {ct * num_streams * num_streams})},
                   lp);
      }
    }
  });
  return reservation.bytes();
}

void gated_norm_residual(Stream& stream, KernelCache& cache,
                         AddrRef x, AddrRef kv,
                         AddrRef q_weight, AddrRef k_weight,
                         AddrRef mask_ids, AddrRef out,
                         uint32_t num_tokens, uint32_t num_streams, uint32_t dim,
                         float eps, float clamp_value,
                         int64_t skip_id, bool mask_ids_are_i64) {
  const char* where = "gated_norm_residual";
  if (num_streams == 0u || num_streams > 16u) {
    throw std::invalid_argument("gated_norm_residual: num_streams must be in [1, 16]");
  }
  if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(clamp_value) || clamp_value < 0.0f) {
    throw std::invalid_argument("gated_norm_residual: eps and clamp_value must be finite and >= 0");
  }
  if (num_tokens == 0u || dim == 0u) return;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(dim, where, "dim");
  const uint64_t total_rows64 = static_cast<uint64_t>(num_tokens) * num_streams;
  check_tpc_dim_i32(total_rows64, where, "num_tokens * num_streams");
  if (!has_addr(x) || !has_addr(kv) || !has_addr(q_weight) || !has_addr(k_weight) || !has_addr(out)) {
    throw std::invalid_argument("gated_norm_residual: null device address");
  }

  const bool has_mask = has_addr(mask_ids);
  const size_t x_bytes  = static_cast<size_t>(total_rows64) * dim * 2u;
  const size_t kv_bytes = static_cast<size_t>(num_tokens) * (num_streams + 1u) * dim * 2u;
  const size_t w_bytes  = static_cast<size_t>(num_streams) * dim * 2u;
  const size_t m_bytes  = static_cast<size_t>(num_tokens) * (mask_ids_are_i64 ? 8u : 4u);
  const bool inplace = same_addr(out, x);
  if (!inplace) {
    stream.require_disjoint(out, x_bytes, x, x_bytes);
  }
  stream.require_disjoint(out, x_bytes, kv, kv_bytes);
  stream.require_disjoint(out, x_bytes, q_weight, w_bytes);
  stream.require_disjoint(out, x_bytes, k_weight, w_bytes);
  if (has_mask) {
    stream.require_disjoint(out, x_bytes, mask_ids, m_bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/gated_norm_residual_bf16");
  const TensorDesc x_desc  = TensorDesc::read(x, DType::BF16, {dim, num_streams, num_tokens});
  const TensorDesc kv_base = TensorDesc::read(kv, DType::BF16, {dim, num_streams + 1u, num_tokens});
  const TensorDesc kv_desc = has_mask ? kv_base.with_dynamic_unknown_bytes() : kv_base;
  const TensorDesc qw_desc = TensorDesc::read(q_weight, DType::BF16, {dim, num_streams});
  const TensorDesc kw_desc = TensorDesc::read(k_weight, DType::BF16, {dim, num_streams});
  const TensorDesc m_desc = !has_mask
      ? TensorDesc::read(x, DType::INT32, {1u}).with_accessed_bytes(0ull)
      : (mask_ids_are_i64 ? TensorDesc::read(mask_ids, DType::INT32, {2u, num_tokens})
                          : TensorDesc::read(mask_ids, DType::INT32, {num_tokens}));
  const TensorDesc o_desc = TensorDesc::contiguous(
      out, DType::BF16, inplace ? Access::ReadWrite : Access::Write,
      {dim, num_streams, num_tokens});

  // 2D launch (dim0 = stream m, dim1 = token t) hoists per-stream weight preload outside the
  // token loop while preserving 256B cache-line safety across all (D, M, T) and alignments.
  TpcLaunchParams lp{};
  if (stream.try_require_aligned({out}, 256u)) {
    if ((dim % 128u) == 0u) {
      lp = make_2d_tile_launch(num_streams, num_tokens);
    } else {
      const uint32_t tok_mult = output_cacheline_row_mult(
          {TensorDesc::write(out, DType::BF16, {dim * num_streams, num_tokens})});
      const uint32_t raw_box_t = std::max(1u, div_ceil(num_tokens, kNumTpcCores));
      const uint32_t box_t = div_ceil(raw_box_t, tok_mult) * tok_mult;
      lp.grid = {num_streams, num_tokens, 1u, 1u, 1u};
      lp.box  = {num_streams, box_t, 1u, 1u, 1u};
    }
  } else {
    lp.grid = {num_streams, num_tokens, 1u, 1u, 1u};
    lp.box  = {num_streams, num_tokens, 1u, 1u, 1u};
  }
  const uint64_t skip_u = static_cast<uint64_t>(skip_id);
  lp.srfs = {
      SrfArg(dim),
      SrfArg(num_streams),
      SrfArg(num_tokens),
      SrfArg::f32(eps),
      SrfArg::f32(clamp_value),
      SrfArg::f32(1.0f / std::sqrt(static_cast<float>(dim))),
      SrfArg::f32(1.0f / static_cast<float>(dim)),
      SrfArg(has_mask ? 1u : 0u),
      SrfArg(mask_ids_are_i64 ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(skip_u & 0xFFFFFFFFull)),
      SrfArg(static_cast<uint32_t>(skip_u >> 32)),
  };
  stream.tpc(kern, {x_desc, kv_desc, qw_desc, kw_desc, m_desc, o_desc}, lp);
}

void rotary_pos(Stream& stream, KernelCache& cache,
                AddrRef query, AddrRef key,
                AddrRef positions, AddrRef cos_sin_cache,
                AddrRef query_out, AddrRef key_out,
                uint32_t num_tokens,
                uint32_t num_q_heads, uint32_t num_kv_heads,
                uint32_t head_dim, uint32_t rotary_dim,
                uint32_t max_pos, bool is_neox,
                uint32_t q_tok_stride, uint32_t k_tok_stride) {
  const char* where = "rotary_pos";
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(max_pos, where, "max_pos");
  if (num_q_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
      rotary_dim == 0u || (rotary_dim % 2u) != 0u || rotary_dim > head_dim) {
    throw std::invalid_argument("rotary_pos: invalid head/rotary dimensions");
  }
  const uint64_t q_width64 = static_cast<uint64_t>(num_q_heads) * head_dim;
  const uint64_t k_width64 = static_cast<uint64_t>(num_kv_heads) * head_dim;
  check_tpc_dim_i32(q_width64, where, "num_q_heads * head_dim");
  check_tpc_dim_i32(k_width64, where, "num_kv_heads * head_dim");

  const TpcKernel& kern = cache.load_aot("attention/rotary_pos_bf16");
  const uint32_t q_width = static_cast<uint32_t>(q_width64);
  const uint32_t k_width = static_cast<uint32_t>(k_width64);
  const TensorDesc q_desc =
      make_2d_read_desc(query, DType::BF16, q_width, num_tokens, q_tok_stride, where, "q_tok_stride");
  const TensorDesc k_desc =
      make_2d_read_desc(key, DType::BF16, k_width, num_tokens, k_tok_stride, where, "k_tok_stride");
  const bool q_contig = (q_desc.strides[1] == q_width || num_tokens == 1u);
  const bool k_contig = (k_desc.strides[1] == k_width || num_tokens == 1u);
  const Access q_out_access = (q_contig && same_addr(query_out, query)) ? Access::ReadWrite : Access::Write;
  const Access k_out_access = (k_contig && same_addr(key_out, key)) ? Access::ReadWrite : Access::Write;
  const TensorDesc q_out_desc =
      TensorDesc::contiguous(query_out, DType::BF16, q_out_access, {q_width, num_tokens});
  const TensorDesc k_out_desc =
      TensorDesc::contiguous(key_out, DType::BF16, k_out_access, {k_width, num_tokens});
  if (!q_contig) {
    reject_same_domain_overlap(
        AddrSpan{"query_out", query_out, q_out_desc.byte_span()},
        AddrSpan{"query", query, q_desc.byte_span()}, where);
  }
  if (!k_contig) {
    reject_same_domain_overlap(
        AddrSpan{"key_out", key_out, k_out_desc.byte_span()},
        AddrSpan{"key", key, k_desc.byte_span()}, where);
  }

  TpcLaunchParams lp = make_cacheline_row_launch(stream, num_tokens, {q_out_desc, k_out_desc});
  lp.srfs = {SrfArg(head_dim), SrfArg(rotary_dim), SrfArg(is_neox ? 1u : 0u)};
  stream.tpc(kern,
             {q_desc,
              k_desc,
              TensorDesc::read(positions, DType::INT32, {num_tokens}),
              TensorDesc::read(cos_sin_cache, DType::BF16, {rotary_dim, max_pos})
                  .with_accessed_bytes(static_cast<uint64_t>(num_tokens) * rotary_dim * 2ull),
              q_out_desc,
              k_out_desc},
             lp);
}

void rotary_pos_tail(Stream& stream, KernelCache& cache,
                     AddrRef x, AddrRef freqs_cos_sin, AddrRef positions, AddrRef out,
                     uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                     uint32_t rope_dim, uint32_t max_pos,
                     bool inverse, bool positions_are_i64) {
  const char* where = "rotary_pos_tail";
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(num_heads, where, "num_heads");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  check_tpc_dim_i32(max_pos, where, "max_pos");
  if (rope_dim == 0u || (rope_dim % 2u) != 0u || rope_dim > head_dim) {
    throw std::invalid_argument("rotary_pos_tail: rope_dim must be even and in [2, head_dim]");
  }
  const uint64_t total_rows64 = static_cast<uint64_t>(num_tokens) * num_heads;
  check_tpc_dim_i32(total_rows64, where, "num_tokens * num_heads");
  if (!has_addr(x) || !has_addr(freqs_cos_sin) || !has_addr(positions) || !has_addr(out)) {
    throw std::invalid_argument("rotary_pos_tail: null device address");
  }

  const bool inplace = same_addr(out, x);
  const size_t x_bytes = static_cast<size_t>(total_rows64) * head_dim * 2u;
  const size_t f_bytes = static_cast<size_t>(max_pos) * rope_dim * 4u;
  const size_t p_bytes = static_cast<size_t>(num_tokens) * (positions_are_i64 ? 8u : 4u);
  if (!inplace) {
    stream.require_disjoint(out, x_bytes, x, x_bytes);
  }
  stream.require_disjoint(out, x_bytes, freqs_cos_sin, f_bytes);
  stream.require_disjoint(out, x_bytes, positions, p_bytes);

  const TpcKernel& kern = cache.load_aot("attention/rotary_pos_tail_bf16");
  const TensorDesc x_desc = TensorDesc::read(x, DType::BF16, {head_dim, num_heads, num_tokens});
  const TensorDesc f_desc =
      TensorDesc::read(freqs_cos_sin, DType::FP32, {rope_dim, max_pos})
          .with_accessed_bytes(static_cast<uint64_t>(num_tokens) * rope_dim * 4ull);
  const TensorDesc p_desc = positions_are_i64
      ? TensorDesc::read(positions, DType::INT32, {2u, num_tokens})
      : TensorDesc::read(positions, DType::INT32, {num_tokens});
  const TensorDesc o_desc = TensorDesc::contiguous(
      out, DType::BF16, inplace ? Access::ReadWrite : Access::Write,
      {head_dim, num_heads, num_tokens});

  const uint32_t total_rows = static_cast<uint32_t>(total_rows64);
  TpcLaunchParams lp = make_cacheline_row_launch(
      stream, total_rows, {TensorDesc::write(out, DType::BF16, {head_dim, total_rows})});
  lp.srfs = {
      SrfArg(head_dim),
      SrfArg(rope_dim),
      SrfArg(num_heads),
      SrfArg(num_tokens),
      SrfArg(max_pos),
      SrfArg(inverse ? 1u : 0u),
      SrfArg(inplace ? 1u : 0u),
      SrfArg(positions_are_i64 ? 1u : 0u),
  };
  stream.tpc(kern, {x_desc, f_desc, p_desc, o_desc}, lp);
}

size_t sparse_kv_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                              AddrRef q,
                              AddrRef k_cache_a, AddrRef indices_a, AddrRef lengths_a,
                              AddrRef k_cache_b, AddrRef indices_b, AddrRef lengths_b,
                              AddrRef attn_sink, AddrRef out,
                              uint32_t num_tokens, uint32_t num_q_heads, uint32_t head_dim,
                              uint32_t num_slots_a, uint32_t k_a,
                              uint32_t num_slots_b, uint32_t k_b,
                              float scale,
                              AddrRef out_lse,
                              KvFormat kv_format,
                              AddrRef k_scale_a,
                              AddrRef k_scale_b) {
  const char* where = "sparse_kv_attention_sram";
  validate_kv_format_head_dim(kv_format, head_dim, where);
  if (num_tokens == 0u) return 0;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(num_q_heads, where, "num_q_heads");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  if ((head_dim % 32u) != 0u) {
    throw std::invalid_argument("sparse_kv_attention_sram: head_dim must be a multiple of 32");
  }
  if (!std::isfinite(scale)) {
    throw std::invalid_argument("sparse_kv_attention_sram: scale must be finite");
  }
  if (!has_addr(q) || !has_addr(out)) {
    throw std::invalid_argument("sparse_kv_attention_sram: q and out must be non-null");
  }
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (k_a > 0u && (!has_addr(k_cache_a) || !has_addr(indices_a) || num_slots_a == 0u ||
                   (quant_kv && !has_addr(k_scale_a)))) {
    throw std::invalid_argument(
        "sparse_kv_attention_sram: k_a > 0 requires valid k_cache_a, indices_a, num_slots_a (and k_scale_a for quantized KV)");
  }
  if (k_b > 0u && (!has_addr(k_cache_b) || !has_addr(indices_b) || num_slots_b == 0u ||
                   (quant_kv && !has_addr(k_scale_b)))) {
    throw std::invalid_argument(
        "sparse_kv_attention_sram: k_b > 0 requires valid k_cache_b, indices_b, num_slots_b (and k_scale_b for quantized KV)");
  }
  if (quant_kv && (head_dim % 128u) == 0u) {
    if (k_a > 0u) stream.require_aligned(k_scale_a, 4u);
    if (k_b > 0u) stream.require_aligned(k_scale_b, 4u);
  }
  const uint64_t k_sum64 = static_cast<uint64_t>(k_a) + k_b;
  if (k_sum64 > static_cast<uint64_t>(kMaxTpcDimI32) - 128ull) {
    throw std::invalid_argument("sparse_kv_attention_sram: k_a + k_b exceeds INT32_MAX");
  }
  const uint32_t k_pad = std::max<uint32_t>(128u, div_ceil(static_cast<uint32_t>(k_sum64), 128u) * 128u);
  const uint64_t q_rows64 = static_cast<uint64_t>(num_tokens) * num_q_heads;
  check_tpc_dim_i32(q_rows64, where, "num_tokens * num_q_heads");

  const bool has_len_a = (k_a > 0u) && has_addr(lengths_a);
  const bool has_len_b = (k_b > 0u) && has_addr(lengths_b);
  const bool has_sink  = has_addr(attn_sink);
  const bool has_lse   = has_addr(out_lse);

  const uint64_t kv_row_bytes = kv_format_data_row_bytes(kv_format, head_dim);
  const uint64_t sc_row_bytes = kv_format_scale_row_bytes(kv_format, head_dim);
  const size_t q_bytes = static_cast<size_t>(q_rows64) * head_dim * 2u;
  const size_t lse_bytes = has_lse ? static_cast<size_t>(q_rows64) * 4u : 0u;
  stream.require_disjoint(out, q_bytes, q, q_bytes);
  if (has_lse) {
    stream.require_disjoint(out_lse, lse_bytes, out, q_bytes);
    stream.require_disjoint(out_lse, lse_bytes, q, q_bytes);
  }
  if (k_a > 0u) {
    stream.require_disjoint(out, q_bytes, k_cache_a, static_cast<size_t>(num_slots_a) * kv_row_bytes);
    if (quant_kv) {
      stream.require_disjoint(out, q_bytes, k_scale_a, static_cast<size_t>(num_slots_a) * sc_row_bytes);
    }
    stream.require_disjoint(out, q_bytes, indices_a, static_cast<size_t>(num_tokens) * k_a * 4u);
    if (has_len_a) stream.require_disjoint(out, q_bytes, lengths_a, static_cast<size_t>(num_tokens) * 4u);
  }
  if (k_b > 0u) {
    stream.require_disjoint(out, q_bytes, k_cache_b, static_cast<size_t>(num_slots_b) * kv_row_bytes);
    if (quant_kv) {
      stream.require_disjoint(out, q_bytes, k_scale_b, static_cast<size_t>(num_slots_b) * sc_row_bytes);
    }
    stream.require_disjoint(out, q_bytes, indices_b, static_cast<size_t>(num_tokens) * k_b * 4u);
    if (has_len_b) stream.require_disjoint(out, q_bytes, lengths_b, static_cast<size_t>(num_tokens) * 4u);
  }
  if (has_sink) {
    stream.require_disjoint(out, q_bytes, attn_sink, static_cast<size_t>(num_q_heads) * 4u);
  }

  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
  const size_t kv_tok_bytes     = static_cast<size_t>(k_pad) * head_dim * 2u;
  const size_t mask_tok_bytes   = static_cast<size_t>(k_pad) * 4u;
  const size_t scores_tok_bytes = static_cast<size_t>(num_q_heads) * k_pad * 4u;
  const size_t probs_tok_bytes  = static_cast<size_t>(num_q_heads) * k_pad * 2u;
  const size_t tok_bytes = kv_tok_bytes + mask_tok_bytes + scores_tok_bytes + probs_tok_bytes;

  const size_t avail_sram = sram.available_aligned(256u) & ~size_t{255u};
  if (tok_bytes > avail_sram) {
    throw std::runtime_error(
        "sparse_kv_attention_sram: single token working set exceeds remaining 48 MiB SRAM");
  }

  // Prefer 3-slot SRAM pipeline when >= 3 tiles fit with >= 24 tokens/tile (100% overlap of
  // BOTH QK and PV MME behind TPC gather/softmax + exact 24-core gather balance), else 2-slot.
  uint32_t num_slots = 2u;
  uint32_t tile_t = 0u;
  const uint32_t g_blocks = k_pad / 64u;
  const uint32_t g_mult = 24u / std::max<uint32_t>(1u, std::gcd(g_blocks, 24u));
  const uint32_t lse_mult = has_lse
      ? static_cast<uint32_t>(64u / std::max<uint32_t>(1u, std::gcd(num_q_heads, 64u)))
      : 1u;
  const uint32_t combined = std::lcm(g_mult, lse_mult);

  const uint32_t raw_t3 = static_cast<uint32_t>(
      std::min<size_t>({num_tokens, 64u, (avail_sram / 3u) / tok_bytes}));
  if (raw_t3 >= 24u && num_tokens >= 3u * 24u) {
    uint32_t t3 = raw_t3;
    if (combined > 1u && (t3 / combined) * combined * 4u >= t3 * 3u) {
      t3 = (t3 / combined) * combined;
    } else if (lse_mult > 1u && t3 >= lse_mult) {
      t3 = (t3 / lse_mult) * lse_mult;
    }
    if (t3 >= 16u && num_tokens >= 3u * t3) {
      num_slots = 3u;
      tile_t = t3;
    }
  }
  if (tile_t == 0u) {
    num_slots = 2u;
    tile_t = static_cast<uint32_t>(
        std::min<size_t>({num_tokens, 64u, (avail_sram / 2u) / tok_bytes}));
    if (tile_t == 0u) {
      num_slots = 1u;
      tile_t = static_cast<uint32_t>(std::min<size_t>({num_tokens, 64u, avail_sram / tok_bytes}));
    }
    if (tile_t >= num_tokens) {
      tile_t = num_tokens;
      num_slots = 1u;
    } else {
      if (combined > 1u && (tile_t / combined) * combined * 4u >= tile_t * 3u) {
        tile_t = (tile_t / combined) * combined;
      } else if (lse_mult > 1u && tile_t >= lse_mult) {
        tile_t = (tile_t / lse_mult) * lse_mult;
      }
    }
  }

  const size_t slot_kv_bytes     = align256(static_cast<size_t>(tile_t) * kv_tok_bytes);
  const size_t slot_mask_bytes   = align256(static_cast<size_t>(tile_t) * mask_tok_bytes);
  const size_t slot_scores_bytes = align256(static_cast<size_t>(tile_t) * scores_tok_bytes);
  const size_t slot_probs_bytes  = align256(static_cast<size_t>(tile_t) * probs_tok_bytes);
  const size_t slot_bytes = slot_kv_bytes + slot_mask_bytes + slot_scores_bytes + slot_probs_bytes;

  const bool lse_aligned_256 = has_lse && stream.try_require_aligned(out_lse, 256u);
  constexpr size_t kMaxChunkTiles = 64u;
  const uint32_t full_sm_rows = tile_t * num_q_heads;
  const uint32_t lse_box_r = std::max(1u, div_ceil(full_sm_rows, kNumTpcCores));
  const uint32_t lse_cores = div_ceil(full_sm_rows, lse_box_r);
  const uint32_t lse_spc   = div_ceil(lse_box_r, 64u);
  const uint32_t tile_lse_slots = lse_cores * lse_spc;
  const size_t tile_lse_bytes = static_cast<size_t>(tile_lse_slots) * 256u;
  size_t chunk_lse_bytes = 0u;
  bool use_chunk_lse = has_lse && !stream.is_capturing() && lse_aligned_256 &&
                       (num_tokens > tile_t) && ((full_sm_rows % 64u) == 0u);
  if (use_chunk_lse) {
    const size_t need = align256(kMaxChunkTiles * tile_lse_bytes);
    if (slot_bytes * num_slots + need <= avail_sram) {
      chunk_lse_bytes = need;
    } else {
      use_chunk_lse = false;
    }
  }

  detail::SramReservation reservation(sram);

  const SramSlice sram_buf = sram.alloc(slot_bytes * num_slots + chunk_lse_bytes, 256u);
  const AddrRef slot_base[3] = {
      AddrRef(sram_buf),
      AddrRef(sram_buf) + static_cast<int64_t>(num_slots > 1u ? slot_bytes : 0u),
      AddrRef(sram_buf) + static_cast<int64_t>(num_slots > 2u ? 2u * slot_bytes : 0u),
  };
  const AddrRef lse_chunk_sram = AddrRef(sram_buf) + static_cast<int64_t>(slot_bytes * num_slots);

  const TpcKernel& k_gather = cache.load_aot(
      std::string("attention/sparse_kv_gather_") + kv_format_kernel_suffix(kv_format));
  const TpcKernel& k_sm     = cache.load_aot("attention/sparse_attn_softmax_bf16");
  const TpcKernel* k_pack   = use_chunk_lse ? &cache.load_aot("attention/pack_lse_chunk_f32") : nullptr;

  // Exact MME activation count per tile (native 3D Batched GEMM with Pitfall #21 dual-MME split).
  GemmParams gp_qk{};
  gp_qk.addr_a = 0x100000ull;
  gp_qk.addr_b = 0x200000ull;
  gp_qk.addr_c = 0x300000ull;
  gp_qk.M = num_q_heads;
  gp_qk.N = k_pad;
  gp_qk.K = head_dim;
  gp_qk.lda = head_dim;
  gp_qk.ldb = head_dim;
  gp_qk.ldc = k_pad;
  gp_qk.dtype_in = DType::BF16;
  gp_qk.dtype_out = DType::FP32;
  gp_qk.trans_b = true;

  GemmParams gp_pv{};
  gp_pv.addr_a = 0x100000ull;
  gp_pv.addr_b = 0x200000ull;
  gp_pv.addr_c = 0x300000ull;
  gp_pv.M = num_q_heads;
  gp_pv.N = head_dim;
  gp_pv.K = k_pad;
  gp_pv.lda = k_pad;
  gp_pv.ldb = head_dim;
  gp_pv.ldc = head_dim;
  gp_pv.dtype_in = DType::BF16;
  gp_pv.dtype_out = DType::BF16;
  gp_pv.trans_b = false;

  std::vector<uint32_t> tile_offs, tile_lens;
  size_t total_mme = 0u;
  for (uint32_t t0 = 0u; t0 < num_tokens; t0 += tile_t) {
    const uint32_t ct = std::min(tile_t, num_tokens - t0);
    tile_offs.push_back(t0);
    tile_lens.push_back(ct);
    gp_qk.batch = ct;
    gp_pv.batch = ct;
    total_mme += count_gemm_activations(gp_qk) + count_gemm_activations(gp_pv);
  }
  const size_t num_tiles = tile_offs.size();
  const size_t total_tpc = num_tiles * 2u;
  const bool whole_fits_segment =
      (!stream.is_capturing()) || (total_tpc <= kMaxGraphTpcOps && total_mme <= kMaxGraphMmeOps);
  if (stream.is_capturing() && whole_fits_segment) {
    detail::check_capture_op_budget(stream, total_tpc, total_mme, where);
  }

  const AddrRef dummy_addr = q;
  const DType kv_dt = kv_format_data_dtype(kv_format);
  const uint32_t kv_d0 = kv_format_data_dim0(kv_format, head_dim);
  const uint32_t sc_d0 = head_dim / 32u;
  const TensorDesc ka_desc = (k_a > 0u)
      ? TensorDesc::read(k_cache_a, kv_dt, {kv_d0, num_slots_a})
      : TensorDesc::read(dummy_addr, kv_dt, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc kb_desc = (k_b > 0u)
      ? TensorDesc::read(k_cache_b, kv_dt, {kv_d0, num_slots_b})
      : TensorDesc::read(dummy_addr, kv_dt, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc sa_desc = (quant_kv && k_a > 0u)
      ? TensorDesc::read(k_scale_a, DType::UINT8, {sc_d0, num_slots_a})
      : TensorDesc::read(dummy_addr, DType::UINT8, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc sb_desc = (quant_kv && k_b > 0u)
      ? TensorDesc::read(k_scale_b, DType::UINT8, {sc_d0, num_slots_b})
      : TensorDesc::read(dummy_addr, DType::UINT8, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc sink_desc = has_sink
      ? TensorDesc::read(attn_sink, DType::FP32, {num_q_heads})
      : TensorDesc::read(dummy_addr, DType::FP32, {1u}).with_accessed_bytes(0ull);

  const int64_t q_tok_stride = static_cast<int64_t>(num_q_heads) * head_dim * 2ll;

  auto emit_gather = [&](uint32_t t0, uint32_t ct, uint32_t slot) {
    const AddrRef sb = slot_base[slot];
    const AddrRef kv_sram   = sb;
    const AddrRef mask_sram = sb + static_cast<int64_t>(slot_kv_bytes);

    const TensorDesc ia_desc = (k_a > 0u)
        ? TensorDesc::read(indices_a + static_cast<int64_t>(t0) * k_a * 4ll, DType::INT32, {k_a, ct})
        : TensorDesc::read(dummy_addr, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull);
    const TensorDesc la_desc = has_len_a
        ? TensorDesc::read(lengths_a + static_cast<int64_t>(t0) * 4ll, DType::INT32, {ct})
        : TensorDesc::read(dummy_addr, DType::INT32, {1u}).with_accessed_bytes(0ull);
    const TensorDesc ib_desc = (k_b > 0u)
        ? TensorDesc::read(indices_b + static_cast<int64_t>(t0) * k_b * 4ll, DType::INT32, {k_b, ct})
        : TensorDesc::read(dummy_addr, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull);
    const TensorDesc lb_desc = has_len_b
        ? TensorDesc::read(lengths_b + static_cast<int64_t>(t0) * 4ll, DType::INT32, {ct})
        : TensorDesc::read(dummy_addr, DType::INT32, {1u}).with_accessed_bytes(0ull);

    TpcLaunchParams lp = make_2d_tile_launch(k_pad / 64u, ct);
    lp.srfs = {
        SrfArg(head_dim),
        SrfArg(num_slots_a), SrfArg(k_a), SrfArg(has_len_a ? 1u : 0u),
        SrfArg(num_slots_b), SrfArg(k_b), SrfArg(has_len_b ? 1u : 0u),
        SrfArg(k_pad), SrfArg(ct),
    };
    const TensorDesc ka_tile = (k_a > 0u)
        ? (has_len_a
               ? ka_desc.with_dynamic_unknown_bytes()
               : ka_desc.with_accessed_bytes(static_cast<uint64_t>(ct) * k_a * kv_row_bytes))
        : ka_desc;
    const TensorDesc kb_tile = (k_b > 0u)
        ? (has_len_b
               ? kb_desc.with_dynamic_unknown_bytes()
               : kb_desc.with_accessed_bytes(static_cast<uint64_t>(ct) * k_b * kv_row_bytes))
        : kb_desc;
    if (!quant_kv) {
      stream.tpc(k_gather,
                 {ka_tile, ia_desc, la_desc, kb_tile, ib_desc, lb_desc,
                  TensorDesc::write(kv_sram, DType::BF16, {head_dim, k_pad, ct}),
                  TensorDesc::write(mask_sram, DType::FP32, {k_pad, ct})},
                 lp);
    } else {
      const TensorDesc sa_tile = (k_a > 0u)
          ? (has_len_a
                 ? sa_desc.with_dynamic_unknown_bytes()
                 : sa_desc.with_accessed_bytes(static_cast<uint64_t>(ct) * k_a * sc_row_bytes))
          : sa_desc;
      const TensorDesc sb_tile = (k_b > 0u)
          ? (has_len_b
                 ? sb_desc.with_dynamic_unknown_bytes()
                 : sb_desc.with_accessed_bytes(static_cast<uint64_t>(ct) * k_b * sc_row_bytes))
          : sb_desc;
      stream.tpc(k_gather,
                 {ka_tile, sa_tile, ia_desc, la_desc, kb_tile, sb_tile, ib_desc, lb_desc,
                  TensorDesc::write(kv_sram, DType::BF16, {head_dim, k_pad, ct}),
                  TensorDesc::write(mask_sram, DType::FP32, {k_pad, ct})},
                 lp);
    }
  };

  auto emit_qk = [&](uint32_t t0, uint32_t ct, uint32_t slot) {
    const AddrRef sb = slot_base[slot];
    const AddrRef kv_sram     = sb;
    const AddrRef scores_sram = sb + static_cast<int64_t>(slot_kv_bytes + slot_mask_bytes);
    GemmParams g = gp_qk;
    g.batch  = ct;
    g.addr_a = q + static_cast<int64_t>(t0) * q_tok_stride;
    g.addr_b = kv_sram;
    g.addr_c = scores_sram;
    stream.gemm(g);
  };

  auto emit_softmax = [&](uint32_t t0, uint32_t ct, uint32_t slot, int chunk_tile_idx) {
    const AddrRef sb = slot_base[slot];
    const AddrRef mask_sram   = sb + static_cast<int64_t>(slot_kv_bytes);
    const AddrRef scores_sram = mask_sram + static_cast<int64_t>(slot_mask_bytes);
    const AddrRef probs_sram  = scores_sram + static_cast<int64_t>(slot_scores_bytes);
    const uint32_t sm_rows = ct * num_q_heads;
    const uint32_t lse_row_off = t0 * num_q_heads;
    const bool chunk_mode = (chunk_tile_idx >= 0);
    const TensorDesc lse_tile_desc = chunk_mode
        ? TensorDesc::write(lse_chunk_sram + static_cast<int64_t>(chunk_tile_idx) * static_cast<int64_t>(tile_lse_bytes),
                            DType::FP32, {64u, tile_lse_slots})
        : (has_lse
               ? TensorDesc::write(out_lse + static_cast<int64_t>(lse_row_off) * 4ll, DType::FP32, {sm_rows})
               : TensorDesc::read(dummy_addr, DType::FP32, {1u}).with_accessed_bytes(0ull));
    TpcLaunchParams lp{};
    if (chunk_mode) {
      lp.grid = {sm_rows, 1u, 1u, 1u, 1u};
      lp.box  = {lse_box_r, 1u, 1u, 1u, 1u};
    } else if (!has_lse) {
      lp = make_row_launch(sm_rows);
    } else if (lse_aligned_256 && (lse_row_off % 64u) == 0u && sm_rows > 64u) {
      const uint32_t slabs = div_ceil(sm_rows, 64u);
      lp.grid = {sm_rows, 1u, 1u, 1u, 1u};
      if (slabs > kNumTpcCores && (slabs % kNumTpcCores) != 0u) {
        const uint32_t q_slabs = slabs / kNumTpcCores;
        const uint32_t rem = slabs % kNumTpcCores;
        lp.box = {(q_slabs + 1u) * 64u, 1u, 1u, 1u, 1u};
        lp.enable_two_boxes = true;
        lp.two_box_dim = 0u;
        lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
      } else {
        const uint32_t spc = std::max(1u, div_ceil(slabs, kNumTpcCores));
        lp.box = {spc * 64u, 1u, 1u, 1u, 1u};
      }
    } else {
      lp.grid = {sm_rows, 1u, 1u, 1u, 1u};
      lp.box  = {sm_rows, 1u, 1u, 1u, 1u};
    }
    lp.srfs = {
        SrfArg(k_pad), SrfArg(num_q_heads), SrfArg(ct),
        SrfArg::f32(scale), SrfArg(has_sink ? 1u : 0u),
        SrfArg(chunk_mode ? 2u : (has_lse ? 1u : 0u)),
        SrfArg(0u), SrfArg(chunk_mode ? lse_box_r : 1u), SrfArg(chunk_mode ? lse_spc : 1u),
    };
    stream.tpc(k_sm,
               {TensorDesc::read(scores_sram, DType::FP32, {k_pad, num_q_heads, ct}),
                TensorDesc::read(mask_sram, DType::FP32, {k_pad, ct}),
                sink_desc,
                TensorDesc::write(probs_sram, DType::BF16, {k_pad, num_q_heads, ct}),
                lse_tile_desc},
               lp);
  };

  auto emit_pv = [&](uint32_t t0, uint32_t ct, uint32_t slot) {
    const AddrRef sb = slot_base[slot];
    const AddrRef kv_sram    = sb;
    const AddrRef probs_sram = sb + static_cast<int64_t>(slot_kv_bytes + slot_mask_bytes + slot_scores_bytes);
    GemmParams g = gp_pv;
    g.batch  = ct;
    g.addr_a = probs_sram;
    g.addr_b = kv_sram;
    g.addr_c = out + static_cast<int64_t>(t0) * q_tok_stride;
    stream.gemm(g);
  };

  auto emit_tile_range = [&](size_t t_beg, size_t t_end, bool chunk_lse) {
    const size_t n = t_end - t_beg;
    if (num_slots == 3u && n >= 3u) {
      // 3-slot SRAM pipeline: QK(k+1) overlaps Softmax(k) AND Gather(k+2) overlaps PV(k).
      emit_gather(tile_offs[t_beg], tile_lens[t_beg], 0u);
      emit_qk(tile_offs[t_beg], tile_lens[t_beg], 0u);
      emit_gather(tile_offs[t_beg + 1u], tile_lens[t_beg + 1u], 1u);
      for (size_t k = 0u; k + 2u < n; ++k) {
        const uint32_t s0 = static_cast<uint32_t>(k % 3u);
        const uint32_t s1 = static_cast<uint32_t>((k + 1u) % 3u);
        const uint32_t s2 = static_cast<uint32_t>((k + 2u) % 3u);
        emit_softmax(tile_offs[t_beg + k], tile_lens[t_beg + k], s0,
                     chunk_lse ? static_cast<int>(k) : -1);
        emit_qk(tile_offs[t_beg + k + 1u], tile_lens[t_beg + k + 1u], s1);
        emit_pv(tile_offs[t_beg + k], tile_lens[t_beg + k], s0);
        emit_gather(tile_offs[t_beg + k + 2u], tile_lens[t_beg + k + 2u], s2);
      }
      const size_t k1 = n - 2u, k2 = n - 1u;
      const uint32_t s1 = static_cast<uint32_t>(k1 % 3u);
      const uint32_t s2 = static_cast<uint32_t>(k2 % 3u);
      emit_softmax(tile_offs[t_beg + k1], tile_lens[t_beg + k1], s1,
                   chunk_lse ? static_cast<int>(k1) : -1);
      emit_qk(tile_offs[t_beg + k2], tile_lens[t_beg + k2], s2);
      emit_pv(tile_offs[t_beg + k1], tile_lens[t_beg + k1], s1);
      emit_softmax(tile_offs[t_beg + k2], tile_lens[t_beg + k2], s2,
                   chunk_lse ? static_cast<int>(k2) : -1);
      emit_pv(tile_offs[t_beg + k2], tile_lens[t_beg + k2], s2);
    } else if (num_slots >= 2u && n >= 2u) {
      // Software-pipelined 2-slot SRAM Ping-Pong: gather(t+1) overlaps PV(t).
      emit_gather(tile_offs[t_beg], tile_lens[t_beg], 0u);
      emit_qk(tile_offs[t_beg], tile_lens[t_beg], 0u);
      for (size_t k = 0u; k + 1u < n; ++k) {
        const uint32_t s_cur = static_cast<uint32_t>(k & 1u);
        const uint32_t s_nxt = s_cur ^ 1u;
        emit_softmax(tile_offs[t_beg + k], tile_lens[t_beg + k], s_cur,
                     chunk_lse ? static_cast<int>(k) : -1);
        emit_pv(tile_offs[t_beg + k], tile_lens[t_beg + k], s_cur);
        emit_gather(tile_offs[t_beg + k + 1u], tile_lens[t_beg + k + 1u], s_nxt);
        emit_qk(tile_offs[t_beg + k + 1u], tile_lens[t_beg + k + 1u], s_nxt);
      }
      const size_t last = n - 1u;
      const uint32_t s_last = static_cast<uint32_t>(last & 1u);
      emit_softmax(tile_offs[t_beg + last], tile_lens[t_beg + last], s_last,
                   chunk_lse ? static_cast<int>(last) : -1);
      emit_pv(tile_offs[t_beg + last], tile_lens[t_beg + last], s_last);
    } else {
      for (size_t k = 0u; k < n; ++k) {
        const size_t ti = t_beg + k;
        emit_gather(tile_offs[ti], tile_lens[ti], 0u);
        emit_qk(tile_offs[ti], tile_lens[ti], 0u);
        emit_softmax(tile_offs[ti], tile_lens[ti], 0u, chunk_lse ? static_cast<int>(k) : -1);
        emit_pv(tile_offs[ti], tile_lens[ti], 0u);
      }
    }
    if (chunk_lse) {
      const uint32_t chunk_rows = static_cast<uint32_t>(n) * full_sm_rows;
      const uint32_t chunk_lse_off = tile_offs[t_beg] * num_q_heads;
      TpcLaunchParams lp = make_row_launch(div_ceil(chunk_rows, 64u));
      lp.srfs = {
          SrfArg(chunk_rows), SrfArg(full_sm_rows), SrfArg(lse_box_r),
          SrfArg(lse_cores), SrfArg(lse_spc),
      };
      stream.tpc(*k_pack,
                 {TensorDesc::read(lse_chunk_sram, DType::FP32,
                                   {64u, static_cast<uint32_t>(n) * tile_lse_slots}),
                  TensorDesc::write(out_lse + static_cast<int64_t>(chunk_lse_off) * 4ll,
                                    DType::FP32, {chunk_rows})},
                 lp);
    }
  };

  if (!stream.is_capturing()) {
    // Chunk eager batch submissions so host descriptor packing stays O(chunk) and overlaps HW.
    const size_t full_tiles = (num_tiles > 0u && tile_lens.back() < tile_t)
        ? (num_tiles - 1u) : num_tiles;
    size_t ti = 0u;
    size_t chunk_sz = 8u;
    while (ti < full_tiles) {
      const size_t t_end = std::min(full_tiles, ti + chunk_sz);
      const bool do_chunk_lse = use_chunk_lse && ((t_end - ti) >= 1u) &&
                                (((tile_offs[ti] * num_q_heads) % 64u) == 0u);
      stream.run_batched([&] { emit_tile_range(ti, t_end, do_chunk_lse); });
      ti = t_end;
      chunk_sz = kMaxChunkTiles;
    }
    if (full_tiles < num_tiles) {
      stream.run_batched([&] { emit_tile_range(full_tiles, num_tiles, false); });
    }
  } else if (whole_fits_segment) {
    stream.run_batched([&] { emit_tile_range(0u, num_tiles, false); });
  } else {
    for (size_t ti = 0u; ti < num_tiles; ++ti) {
      gp_qk.batch = tile_lens[ti];
      gp_pv.batch = tile_lens[ti];
      const size_t tile_mme = count_gemm_activations(gp_qk) + count_gemm_activations(gp_pv);
      detail::check_capture_op_budget(stream, 2u, tile_mme, where);
      stream.run_batched([&] {
        emit_gather(tile_offs[ti], tile_lens[ti], 0u);
        emit_qk(tile_offs[ti], tile_lens[ti], 0u);
        emit_softmax(tile_offs[ti], tile_lens[ti], 0u, -1);
        emit_pv(tile_offs[ti], tile_lens[ti], 0u);
      });
    }
  }
  return reservation.bytes();
}

size_t sliding_window_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                                     AddrRef q, AddrRef k_cache, AddrRef kv_slots,
                                     const uint32_t* cu_seqlens_q, const uint32_t* cu_seqlens_kv,
                                     uint32_t batch_size,
                                     AddrRef attn_sink, AddrRef out, AddrRef out_lse,
                                     uint32_t num_tokens, uint32_t num_q_heads, uint32_t head_dim,
                                     uint32_t num_slots, uint32_t total_kv,
                                     uint32_t window_size, float scale,
                                     KvFormat kv_format,
                                     AddrRef k_scale) {
  const char* where = "sliding_window_attention_sram";
  validate_kv_format_head_dim(kv_format, head_dim, where);
  if (num_tokens == 0u || batch_size == 0u) return 0u;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(num_q_heads, where, "num_q_heads");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  check_tpc_dim_i32(num_slots, where, "num_slots");
  check_tpc_dim_i32(total_kv, where, "total_kv");
  if ((head_dim % 32u) != 0u) {
    throw std::invalid_argument("sliding_window_attention_sram: head_dim must be a multiple of 32");
  }
  if (!std::isfinite(scale)) {
    throw std::invalid_argument("sliding_window_attention_sram: scale must be finite");
  }
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (!has_addr(q) || !has_addr(k_cache) || !has_addr(out) ||
      !cu_seqlens_q || !cu_seqlens_kv || (quant_kv && !has_addr(k_scale))) {
    throw std::invalid_argument("sliding_window_attention_sram: null required argument");
  }
  if (quant_kv && (head_dim % 128u) == 0u) {
    stream.require_aligned(k_scale, 4u);
  }
  if (cu_seqlens_q[0] != 0u || cu_seqlens_q[batch_size] != num_tokens ||
      cu_seqlens_kv[0] != 0u || cu_seqlens_kv[batch_size] > total_kv) {
    throw std::invalid_argument("sliding_window_attention_sram: invalid cu_seqlens bounds");
  }
  const uint64_t q_rows64 = static_cast<uint64_t>(num_tokens) * num_q_heads;
  check_tpc_dim_i32(q_rows64, where, "num_tokens * num_q_heads");

  const bool has_slots = has_addr(kv_slots);
  const bool has_sink  = has_addr(attn_sink);
  const bool has_lse   = has_addr(out_lse);

  const uint64_t kv_row_bytes = kv_format_data_row_bytes(kv_format, head_dim);
  const uint64_t sc_row_bytes = kv_format_scale_row_bytes(kv_format, head_dim);
  const size_t q_bytes = static_cast<size_t>(q_rows64) * head_dim * 2u;
  const size_t k_bytes = static_cast<size_t>(num_slots) * kv_row_bytes;
  stream.require_disjoint(out, q_bytes, q, q_bytes);
  stream.require_disjoint(out, q_bytes, k_cache, k_bytes);
  if (quant_kv) {
    stream.require_disjoint(out, q_bytes, k_scale, static_cast<size_t>(num_slots) * sc_row_bytes);
  }
  if (has_slots) stream.require_disjoint(out, q_bytes, kv_slots, static_cast<size_t>(total_kv) * 4u);
  if (has_sink)  stream.require_disjoint(out, q_bytes, attn_sink, static_cast<size_t>(num_q_heads) * 4u);
  if (has_lse) {
    const size_t lse_bytes = static_cast<size_t>(q_rows64) * 4u;
    stream.require_disjoint(out_lse, lse_bytes, out, q_bytes);
    stream.require_disjoint(out_lse, lse_bytes, q, q_bytes);
  }

  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
  const size_t avail_sram = sram.available_aligned(256u) & ~size_t{255u};

  // Pick optimal Q_BLK so K_PAD = align_up(Q_BLK + W - 1, 128) hits full MME height (M = Q_BLK * H_q)
  // while keeping 2-slot SRAM Ping-Pong well within 48 MiB SRAM.
  uint32_t max_q_len = 1u;
  uint32_t max_kv_len = 1u;
  for (uint32_t b = 0u; b < batch_size; ++b) {
    if (cu_seqlens_q[b + 1u] < cu_seqlens_q[b] || cu_seqlens_kv[b + 1u] < cu_seqlens_kv[b]) {
      throw std::invalid_argument("sliding_window_attention_sram: non-monotonic cu_seqlens");
    }
    const uint32_t ql = cu_seqlens_q[b + 1u] - cu_seqlens_q[b];
    const uint32_t kl = cu_seqlens_kv[b + 1u] - cu_seqlens_kv[b];
    if (kl < ql) {
      throw std::invalid_argument("sliding_window_attention_sram: kv_len must be >= q_len");
    }
    max_q_len = std::max(max_q_len, ql);
    max_kv_len = std::max(max_kv_len, kl);
  }
  const uint32_t eff_win = (window_size > 0u) ? window_size : max_kv_len;

  auto calc_slot_bytes = [&](uint32_t qb, uint32_t k_pad) -> size_t {
    const size_t kv_b = align256(static_cast<size_t>(k_pad) * head_dim * 2u);
    const size_t sc_b = align256(static_cast<size_t>(qb) * num_q_heads * k_pad * 4u);
    const size_t pr_b = align256(static_cast<size_t>(qb) * num_q_heads * k_pad * 2u);
    return kv_b + sc_b + pr_b;
  };

  uint32_t q_blk = std::min<uint32_t>(max_q_len, (eff_win <= 128u) ? 128u : 64u);
  if (q_blk == 0u) q_blk = 1u;
  uint32_t max_k_pad = div_ceil(q_blk + eff_win - 1u, 128u) * 128u;
  uint32_t num_sram_slots = 2u;
  while (q_blk > 1u && calc_slot_bytes(q_blk, max_k_pad) * 2u > avail_sram) {
    q_blk = std::max(1u, q_blk / 2u);
    max_k_pad = div_ceil(q_blk + eff_win - 1u, 128u) * 128u;
  }
  if (calc_slot_bytes(q_blk, max_k_pad) * 2u > avail_sram) {
    num_sram_slots = 1u;
    while (q_blk > 1u && calc_slot_bytes(q_blk, max_k_pad) > avail_sram) {
      q_blk = std::max(1u, q_blk / 2u);
      max_k_pad = div_ceil(q_blk + eff_win - 1u, 128u) * 128u;
    }
    if (calc_slot_bytes(q_blk, max_k_pad) > avail_sram) {
      throw std::runtime_error("sliding_window_attention_sram: working set exceeds remaining 48 MiB SRAM");
    }
  }

  struct SwBlock {
    uint32_t q_off;
    uint32_t qb;
    uint32_t kv_start;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t q_pos0_rel;
  };
  std::vector<SwBlock> blocks;
  blocks.reserve(div_ceil(num_tokens, q_blk) + batch_size);
  uint32_t actual_max_k_pad = 128u;
  for (uint32_t b = 0u; b < batch_size; ++b) {
    const uint32_t q_base = cu_seqlens_q[b];
    const uint32_t q_len = cu_seqlens_q[b + 1u] - q_base;
    const uint32_t kv_base = cu_seqlens_kv[b];
    const uint32_t kv_len = cu_seqlens_kv[b + 1u] - kv_base;
    const uint32_t prefix = kv_len - q_len;
    for (uint32_t i = 0u; i < q_len; i += q_blk) {
      const uint32_t qb = std::min(q_blk, q_len - i);
      const uint32_t q_pos0 = prefix + i;
      const uint32_t q_pos_last = q_pos0 + qb - 1u;
      const uint32_t win_lo = (window_size > 0u && q_pos0 >= window_size)
          ? (q_pos0 - window_size + 1u)
          : 0u;
      const uint32_t win_hi = q_pos_last + 1u;
      const uint32_t k_len = win_hi - win_lo;
      const uint32_t k_pad = std::max<uint32_t>(128u, div_ceil(k_len, 128u) * 128u);
      actual_max_k_pad = std::max(actual_max_k_pad, k_pad);
      blocks.push_back({q_base + i, qb, kv_base + win_lo, k_len, k_pad, q_pos0 - win_lo});
    }
  }
  if (blocks.empty()) return 0u;
  if (blocks.size() == 1u) num_sram_slots = 1u;

  const size_t slot_kv_bytes = align256(static_cast<size_t>(actual_max_k_pad) * head_dim * 2u);
  const size_t slot_sc_bytes = align256(static_cast<size_t>(q_blk) * num_q_heads * actual_max_k_pad * 4u);
  const size_t slot_pr_bytes = align256(static_cast<size_t>(q_blk) * num_q_heads * actual_max_k_pad * 2u);
  const size_t slot_bytes = slot_kv_bytes + slot_sc_bytes + slot_pr_bytes;
  if (blocks.size() >= 3u && slot_bytes * 3u <= avail_sram) {
    num_sram_slots = 3u;
  } else if (slot_bytes * num_sram_slots > avail_sram) {
    num_sram_slots = 1u;
  }

  const bool lse_aligned_256 = has_lse && stream.try_require_aligned(out_lse, 256u);
  constexpr size_t kMaxSwaChunk = 64u;
  const uint32_t full_sm_rows = q_blk * num_q_heads;
  const uint32_t lse_box_r = std::max(1u, div_ceil(full_sm_rows, kNumTpcCores));
  const uint32_t lse_cores = div_ceil(full_sm_rows, lse_box_r);
  const uint32_t lse_spc   = div_ceil(lse_box_r, 64u);
  const uint32_t blk_lse_slots = lse_cores * lse_spc;
  const size_t blk_lse_bytes = static_cast<size_t>(blk_lse_slots) * 256u;
  size_t chunk_lse_bytes = 0u;
  bool use_chunk_lse = has_lse && !stream.is_capturing() && lse_aligned_256 &&
                       ((full_sm_rows % 64u) == 0u);
  if (use_chunk_lse) {
    const size_t need = align256(kMaxSwaChunk * blk_lse_bytes);
    if (slot_bytes * num_sram_slots + need <= avail_sram) {
      chunk_lse_bytes = need;
    } else {
      use_chunk_lse = false;
    }
  }

  detail::SramReservation reservation(sram);
  const SramSlice sram_buf = sram.alloc(slot_bytes * num_sram_slots + chunk_lse_bytes, 256u);
  const AddrRef slot_base[3] = {
      AddrRef(sram_buf),
      AddrRef(sram_buf) + static_cast<int64_t>(num_sram_slots > 1u ? slot_bytes : 0u),
      AddrRef(sram_buf) + static_cast<int64_t>(num_sram_slots > 2u ? 2u * slot_bytes : 0u),
  };
  const AddrRef lse_chunk_sram = AddrRef(sram_buf) + static_cast<int64_t>(slot_bytes * num_sram_slots);

  const TpcKernel& k_gather = cache.load_aot(
      std::string("attention/banded_swa_gather_") + kv_format_kernel_suffix(kv_format));
  const TpcKernel& k_sm     = cache.load_aot("attention/banded_swa_softmax_bf16");
  const TpcKernel* k_pack   = use_chunk_lse ? &cache.load_aot("attention/pack_lse_chunk_f32") : nullptr;

  const AddrRef dummy_addr = q;
  const TensorDesc k_desc = TensorDesc::read(
      k_cache, kv_format_data_dtype(kv_format), {kv_format_data_dim0(kv_format, head_dim), num_slots});
  const TensorDesc k_scale_desc = quant_kv
      ? TensorDesc::read(k_scale, DType::UINT8, {head_dim / 32u, num_slots})
      : TensorDesc::read(dummy_addr, DType::UINT8, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc slots_desc = has_slots
      ? TensorDesc::read(kv_slots, DType::INT32, {total_kv})
      : TensorDesc::read(dummy_addr, DType::INT32, {1u}).with_accessed_bytes(0ull);
  const TensorDesc sink_desc = has_sink
      ? TensorDesc::read(attn_sink, DType::FP32, {num_q_heads})
      : TensorDesc::read(dummy_addr, DType::FP32, {1u}).with_accessed_bytes(0ull);
  const int64_t q_tok_stride = static_cast<int64_t>(num_q_heads) * head_dim * 2ll;

  auto emit_gather = [&](const SwBlock& blk, uint32_t slot) {
    const AddrRef kv_sram = slot_base[slot];
    const TensorDesc kv_out = TensorDesc::write(kv_sram, DType::BF16, {head_dim, blk.k_pad});
    TpcLaunchParams lp = make_cacheline_row_launch(blk.k_pad, {kv_out});
    lp.srfs = {
        SrfArg(head_dim), SrfArg(num_slots), SrfArg(blk.kv_start),
        SrfArg(blk.k_len), SrfArg(blk.k_pad), SrfArg(has_slots ? 1u : 0u),
    };
    const uint64_t k_blk_bytes = static_cast<uint64_t>(blk.k_len) * kv_row_bytes;
    const TensorDesc blk_slots_desc = has_slots
        ? slots_desc.with_accessed_bytes(static_cast<uint64_t>(blk.k_len) * 4ull)
        : slots_desc;
    // When `has_slots` is true, `banded_swa_gather_bf16.c` skips out-of-range slots
    // (`slot < 0 || slot >= num_slots`) and zero-fills, so actual HBM reads depend on
    // device-side slot values and must be marked DynamicUnknown (P1-M4).
    const TensorDesc blk_k_desc = has_slots
        ? k_desc.with_dynamic_unknown_bytes()
        : k_desc.with_accessed_bytes(k_blk_bytes);
    if (!quant_kv) {
      stream.tpc(k_gather, {blk_k_desc, blk_slots_desc, kv_out}, lp);
    } else {
      const uint64_t sc_blk_bytes = static_cast<uint64_t>(blk.k_len) * sc_row_bytes;
      const TensorDesc blk_sc_desc = has_slots
          ? k_scale_desc.with_dynamic_unknown_bytes()
          : k_scale_desc.with_accessed_bytes(sc_blk_bytes);
      stream.tpc(k_gather, {blk_k_desc, blk_sc_desc, blk_slots_desc, kv_out}, lp);
    }
  };

  auto emit_qk = [&](const SwBlock& blk, uint32_t slot) {
    const AddrRef sb = slot_base[slot];
    const AddrRef kv_sram = sb;
    const AddrRef sc_sram = sb + static_cast<int64_t>(slot_kv_bytes);
    // Single full-height 2D MME GEMM: [qb * H_q, D] @ [k_pad, D]^T -> [qb * H_q, k_pad] FP32!
    GemmParams g{};
    g.addr_a = q + static_cast<int64_t>(blk.q_off) * q_tok_stride;
    g.addr_b = kv_sram;
    g.addr_c = sc_sram;
    g.M = blk.qb * num_q_heads;
    g.N = blk.k_pad;
    g.K = head_dim;
    g.lda = head_dim;
    g.ldb = head_dim;
    g.ldc = blk.k_pad;
    g.dtype_in = DType::BF16;
    g.dtype_out = DType::FP32;
    g.trans_b = true;
    stream.gemm(g);
  };

  auto emit_softmax = [&](const SwBlock& blk, uint32_t slot, int chunk_blk_idx) {
    const AddrRef sb = slot_base[slot];
    const AddrRef sc_sram = sb + static_cast<int64_t>(slot_kv_bytes);
    const AddrRef pr_sram = sc_sram + static_cast<int64_t>(slot_sc_bytes);
    const uint32_t sm_rows = blk.qb * num_q_heads;
    const uint32_t lse_row_off = blk.q_off * num_q_heads;
    const bool chunk_mode = (chunk_blk_idx >= 0);
    const TensorDesc lse_tile_desc = chunk_mode
        ? TensorDesc::write(lse_chunk_sram + static_cast<int64_t>(chunk_blk_idx) * static_cast<int64_t>(blk_lse_bytes),
                            DType::FP32, {64u, blk_lse_slots})
        : (has_lse
               ? TensorDesc::write(out_lse + static_cast<int64_t>(lse_row_off) * 4ll, DType::FP32, {sm_rows})
               : TensorDesc::read(dummy_addr, DType::FP32, {1u}).with_accessed_bytes(0ull));
    TpcLaunchParams lp{};
    if (chunk_mode) {
      lp.grid = {sm_rows, 1u, 1u, 1u, 1u};
      lp.box  = {lse_box_r, 1u, 1u, 1u, 1u};
    } else if (!has_lse) {
      lp = make_row_launch(sm_rows);
    } else if (lse_aligned_256 && (lse_row_off % 64u) == 0u && sm_rows > 64u) {
      const uint32_t slabs = div_ceil(sm_rows, 64u);
      lp.grid = {sm_rows, 1u, 1u, 1u, 1u};
      if (slabs > kNumTpcCores && (slabs % kNumTpcCores) != 0u) {
        const uint32_t q_slabs = slabs / kNumTpcCores;
        const uint32_t rem = slabs % kNumTpcCores;
        lp.box = {(q_slabs + 1u) * 64u, 1u, 1u, 1u, 1u};
        lp.enable_two_boxes = true;
        lp.two_box_dim = 0u;
        lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
      } else {
        const uint32_t spc = std::max(1u, div_ceil(slabs, kNumTpcCores));
        lp.box = {spc * 64u, 1u, 1u, 1u, 1u};
      }
    } else {
      lp.grid = {sm_rows, 1u, 1u, 1u, 1u};
      lp.box  = {sm_rows, 1u, 1u, 1u, 1u};
    }
    lp.srfs = {
        SrfArg(blk.k_pad), SrfArg(num_q_heads), SrfArg(blk.qb),
        SrfArg(blk.q_pos0_rel), SrfArg(window_size), SrfArg(blk.k_len),
        SrfArg::f32(scale), SrfArg(has_sink ? 1u : 0u),
        SrfArg(chunk_mode ? 2u : (has_lse ? 1u : 0u)),
        SrfArg(0u), SrfArg(chunk_mode ? lse_box_r : 1u), SrfArg(chunk_mode ? lse_spc : 1u),
    };
    stream.tpc(k_sm,
               {TensorDesc::read(sc_sram, DType::FP32, {blk.k_pad, num_q_heads, blk.qb}),
                sink_desc,
                TensorDesc::write(pr_sram, DType::BF16, {blk.k_pad, num_q_heads, blk.qb}),
                lse_tile_desc},
               lp);
  };

  auto emit_pv = [&](const SwBlock& blk, uint32_t slot) {
    const AddrRef sb = slot_base[slot];
    const AddrRef kv_sram = sb;
    const AddrRef pr_sram = sb + static_cast<int64_t>(slot_kv_bytes + slot_sc_bytes);
    // Single full-height 2D MME GEMM: [qb * H_q, k_pad] @ [k_pad, D] -> [qb * H_q, D] BF16!
    GemmParams g{};
    g.addr_a = pr_sram;
    g.addr_b = kv_sram;
    g.addr_c = out + static_cast<int64_t>(blk.q_off) * q_tok_stride;
    g.M = blk.qb * num_q_heads;
    g.N = head_dim;
    g.K = blk.k_pad;
    g.lda = blk.k_pad;
    g.ldb = head_dim;
    g.ldc = head_dim;
    g.dtype_in = DType::BF16;
    g.dtype_out = DType::BF16;
    g.trans_b = false;
    stream.gemm(g);
  };

  const size_t nblk = blocks.size();
  auto emit_block_range = [&](size_t b_beg, size_t b_end, bool chunk_lse) {
    const size_t n = b_end - b_beg;
    if (num_sram_slots == 3u && n >= 3u) {
      // 3-slot SRAM pipeline: QK(k+1) overlaps Softmax(k) AND Gather(k+2) overlaps PV(k).
      emit_gather(blocks[b_beg], 0u);
      emit_qk(blocks[b_beg], 0u);
      emit_gather(blocks[b_beg + 1u], 1u);
      for (size_t k = 0u; k + 2u < n; ++k) {
        const uint32_t s0 = static_cast<uint32_t>(k % 3u);
        const uint32_t s1 = static_cast<uint32_t>((k + 1u) % 3u);
        const uint32_t s2 = static_cast<uint32_t>((k + 2u) % 3u);
        emit_softmax(blocks[b_beg + k], s0, chunk_lse ? static_cast<int>(k) : -1);
        emit_qk(blocks[b_beg + k + 1u], s1);
        emit_pv(blocks[b_beg + k], s0);
        emit_gather(blocks[b_beg + k + 2u], s2);
      }
      const size_t k1 = n - 2u, k2 = n - 1u;
      const uint32_t s1 = static_cast<uint32_t>(k1 % 3u);
      const uint32_t s2 = static_cast<uint32_t>(k2 % 3u);
      emit_softmax(blocks[b_beg + k1], s1, chunk_lse ? static_cast<int>(k1) : -1);
      emit_qk(blocks[b_beg + k2], s2);
      emit_pv(blocks[b_beg + k1], s1);
      emit_softmax(blocks[b_beg + k2], s2, chunk_lse ? static_cast<int>(k2) : -1);
      emit_pv(blocks[b_beg + k2], s2);
    } else if (num_sram_slots >= 2u && n >= 2u) {
      emit_gather(blocks[b_beg], 0u);
      emit_qk(blocks[b_beg], 0u);
      for (size_t k = 0u; k + 1u < n; ++k) {
        const uint32_t s_cur = static_cast<uint32_t>(k & 1u);
        const uint32_t s_nxt = s_cur ^ 1u;
        emit_softmax(blocks[b_beg + k], s_cur, chunk_lse ? static_cast<int>(k) : -1);
        emit_pv(blocks[b_beg + k], s_cur);
        emit_gather(blocks[b_beg + k + 1u], s_nxt);
        emit_qk(blocks[b_beg + k + 1u], s_nxt);
      }
      const size_t last = n - 1u;
      const uint32_t s_last = static_cast<uint32_t>(last & 1u);
      emit_softmax(blocks[b_beg + last], s_last, chunk_lse ? static_cast<int>(last) : -1);
      emit_pv(blocks[b_beg + last], s_last);
    } else {
      for (size_t k = 0u; k < n; ++k) {
        const size_t i = b_beg + k;
        emit_gather(blocks[i], 0u);
        emit_qk(blocks[i], 0u);
        emit_softmax(blocks[i], 0u, chunk_lse ? static_cast<int>(k) : -1);
        emit_pv(blocks[i], 0u);
      }
    }
    if (chunk_lse) {
      const uint32_t chunk_rows = static_cast<uint32_t>(n) * full_sm_rows;
      const uint32_t chunk_lse_off = blocks[b_beg].q_off * num_q_heads;
      TpcLaunchParams lp = make_row_launch(div_ceil(chunk_rows, 64u));
      lp.srfs = {
          SrfArg(chunk_rows), SrfArg(full_sm_rows), SrfArg(lse_box_r),
          SrfArg(lse_cores), SrfArg(lse_spc),
      };
      stream.tpc(*k_pack,
                 {TensorDesc::read(lse_chunk_sram, DType::FP32,
                                   {64u, static_cast<uint32_t>(n) * blk_lse_slots}),
                  TensorDesc::write(out_lse + static_cast<int64_t>(chunk_lse_off) * 4ll,
                                    DType::FP32, {chunk_rows})},
                 lp);
    }
  };
  if (!stream.is_capturing() && (nblk > kMaxSwaChunk || use_chunk_lse)) {
    size_t bi = 0u;
    size_t chunk_sz = 8u;
    while (bi < nblk) {
      if (use_chunk_lse && blocks[bi].qb == q_blk &&
          ((blocks[bi].q_off * num_q_heads) % 64u) == 0u) {
        size_t b_end = bi;
        while (b_end < nblk && (b_end - bi) < chunk_sz &&
               blocks[b_end].qb == q_blk &&
               blocks[b_end].q_off == blocks[bi].q_off + static_cast<uint32_t>(b_end - bi) * q_blk) {
          ++b_end;
        }
        stream.run_batched([&] { emit_block_range(bi, b_end, true); });
        bi = b_end;
      } else {
        size_t b_end = bi + 1u;
        if (!use_chunk_lse) {
          b_end = std::min(nblk, bi + chunk_sz);
        }
        stream.run_batched([&] { emit_block_range(bi, b_end, false); });
        bi = b_end;
      }
      chunk_sz = kMaxSwaChunk;
    }
  } else {
    if (stream.is_capturing()) {
      size_t need_mme = 0u;
      for (const auto& blk : blocks) {
        GemmParams qk{};
        qk.addr_a = AddrRef(0x100000ull); qk.addr_b = AddrRef(0x200000ull); qk.addr_c = AddrRef(0x300000ull);
        qk.M = blk.qb * num_q_heads; qk.N = blk.k_pad; qk.K = head_dim;
        qk.dtype_in = DType::BF16; qk.dtype_out = DType::FP32; qk.trans_b = true;
        GemmParams pv{};
        pv.addr_a = AddrRef(0x100000ull); pv.addr_b = AddrRef(0x200000ull); pv.addr_c = AddrRef(0x300000ull);
        pv.M = blk.qb * num_q_heads; pv.N = head_dim; pv.K = blk.k_pad;
        pv.dtype_in = DType::BF16; pv.dtype_out = DType::BF16; pv.trans_b = false;
        need_mme += count_gemm_activations(qk) + count_gemm_activations(pv);
      }
      detail::check_capture_op_budget(stream, nblk * 2u, need_mme, where);
    }
    stream.run_batched([&] { emit_block_range(0u, nblk, false); });
  }
  return reservation.bytes();
}

void merge_attention_outputs(Stream& stream, KernelCache& cache,
                             AddrRef out_a, AddrRef lse_a,
                             AddrRef out_b, AddrRef lse_b,
                             AddrRef out,
                             uint32_t rows, uint32_t head_dim) {
  const char* where = "merge_attention_outputs";
  if (rows == 0u || head_dim == 0u) return;
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  if (!has_addr(out_a) || !has_addr(lse_a) || !has_addr(out_b) || !has_addr(lse_b) || !has_addr(out)) {
    throw std::invalid_argument("merge_attention_outputs: null device address");
  }
  const size_t o_bytes = static_cast<size_t>(rows) * head_dim * 2u;
  const size_t l_bytes = static_cast<size_t>(rows) * 4u;
  const bool in_a = same_addr(out, out_a);
  const bool in_b = same_addr(out, out_b);
  if (!in_a) stream.require_disjoint(out, o_bytes, out_a, o_bytes);
  if (!in_b) stream.require_disjoint(out, o_bytes, out_b, o_bytes);
  stream.require_disjoint(out, o_bytes, lse_a, l_bytes);
  stream.require_disjoint(out, o_bytes, lse_b, l_bytes);

  const CodegenKernelSpec& merge_spec = get_cached_spec("merge_attn_out_bf16", []() {
    PointwiseBuilder b("merge_attn_out_bf16");
    Val a  = b.input(DType::BF16, Broadcast::Full2D);
    Val la = b.input(DType::FP32, Broadcast::RowVec);
    Val bv = b.input(DType::BF16, Broadcast::Full2D);
    Val lb = b.input(DType::FP32, Broadcast::RowVec);
    Val neg_huge = b.constant(-1.0e30f);
    Val one = b.constant(1.0f);
    Val zero = b.constant(0.0f);
    Val wa = b.where(b.cmp_le(lb, neg_huge), one,
                     b.where(b.cmp_le(la, neg_huge), zero,
                             b.sigmoid(b.sub(la, lb))));
    Val wb = b.sub(one, wa);
    b.output(b.add(b.mul(a, wa), b.mul(bv, wb)), DType::BF16);
    return b.build();
  });
  const TensorDesc oa_desc = TensorDesc::read(out_a, DType::BF16, {head_dim, rows});
  const TensorDesc la_desc = TensorDesc::read(lse_a, DType::FP32, {1u, rows});
  const TensorDesc ob_desc = TensorDesc::read(out_b, DType::BF16, {head_dim, rows});
  const TensorDesc lb_desc = TensorDesc::read(lse_b, DType::FP32, {1u, rows});
  const TensorDesc o_desc  = TensorDesc::contiguous(
      out, DType::BF16, (in_a || in_b) ? Access::ReadWrite : Access::Write, {head_dim, rows});
  launch_pointwise(stream, cache, merge_spec,
                   {oa_desc, la_desc, ob_desc, lb_desc}, {o_desc}, rows, head_dim);
}

void weighted_relu_reduce(Stream& stream, KernelCache& cache,
                          AddrRef scores, AddrRef weights, AddrRef out,
                          uint32_t rows, uint32_t num_heads, uint32_t width,
                          DType weights_dtype) {
  const char* where = "weighted_relu_reduce";
  if (rows == 0u || width == 0u) return;
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(width, where, "width");
  if (num_heads == 0u || num_heads > 128u) {
    throw std::invalid_argument("weighted_relu_reduce: num_heads must be in [1, 128]");
  }
  if (weights_dtype != DType::BF16 && weights_dtype != DType::FP32) {
    throw std::invalid_argument("weighted_relu_reduce: weights_dtype must be BF16 or FP32");
  }
  if (!has_addr(scores) || !has_addr(weights) || !has_addr(out)) {
    throw std::invalid_argument("weighted_relu_reduce: null device address");
  }
  const size_t s_bytes = static_cast<size_t>(rows) * num_heads * width * 2u;
  const size_t w_bytes = static_cast<size_t>(rows) * num_heads * dtype_size(weights_dtype);
  const size_t o_bytes = static_cast<size_t>(rows) * width * 4u;
  stream.require_disjoint(out, o_bytes, scores, s_bytes);
  stream.require_disjoint(out, o_bytes, weights, w_bytes);

  const TpcKernel& kern = cache.load_aot("common/weighted_relu_reduce");
  const TensorDesc s_desc = TensorDesc::read(scores, DType::BF16, {width, num_heads, rows});
  const TensorDesc w_desc = TensorDesc::read(weights, weights_dtype, {num_heads, rows});
  const TensorDesc o_desc = TensorDesc::write(out, DType::FP32, {width, rows});

  const uint32_t col_blocks = div_ceil(width, 128u);
  const uint32_t row_mult = output_cacheline_row_mult({o_desc});
  TpcLaunchParams lp{};
  if (row_mult == 1u) {
    lp = make_2d_tile_launch(col_blocks, rows);
  } else {
    const uint32_t raw_box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
    const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
    lp.grid = {col_blocks, rows, 1u, 1u, 1u};
    lp.box  = {col_blocks, box_r, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(weights_dtype == DType::BF16 ? 1u : 0u)};
  stream.tpc(kern, {s_desc, w_desc, o_desc}, lp);
}

void kv_store_rows(Stream& stream, KernelCache& cache,
                   AddrRef src, AddrRef slots,
                   AddrRef dst_data, AddrRef dst_scale,
                   uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                   KvFormat kv_format) {
  const char* where = "kv_store_rows";
  validate_kv_format_head_dim(kv_format, head_dim, where);
  if (num_tokens == 0u) return;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  check_tpc_dim_i32(max_slots, where, "max_slots");
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (!has_addr(src) || !has_addr(slots) || !has_addr(dst_data) ||
      (quant_kv && !has_addr(dst_scale))) {
    throw std::invalid_argument("kv_store_rows: null device address");
  }
  const uint64_t src_bytes = static_cast<uint64_t>(num_tokens) * head_dim * 2ull;
  const uint64_t slot_bytes = static_cast<uint64_t>(num_tokens) * sizeof(int32_t);
  const uint64_t dst_row_bytes = kv_format_data_row_bytes(kv_format, head_dim);
  const uint64_t dst_bytes = static_cast<uint64_t>(max_slots) * dst_row_bytes;
  stream.require_disjoint(dst_data, static_cast<size_t>(dst_bytes), src, static_cast<size_t>(src_bytes));
  stream.require_disjoint(dst_data, static_cast<size_t>(dst_bytes), slots, static_cast<size_t>(slot_bytes));
  if (quant_kv) {
    const uint64_t sc_bytes = static_cast<uint64_t>(max_slots) * kv_format_scale_row_bytes(kv_format, head_dim);
    stream.require_disjoint(dst_scale, static_cast<size_t>(sc_bytes), src, static_cast<size_t>(src_bytes));
    stream.require_disjoint(dst_scale, static_cast<size_t>(sc_bytes), slots, static_cast<size_t>(slot_bytes));
    stream.require_disjoint(dst_scale, static_cast<size_t>(sc_bytes), dst_data, static_cast<size_t>(dst_bytes));
  }

  const TpcKernel& kern = cache.load_aot(
      std::string("attention/kv_store_rows_") + kv_format_kernel_suffix(kv_format));
  const TensorDesc src_desc = TensorDesc::read(src, DType::BF16, {head_dim, num_tokens});
  const TensorDesc slot_desc = TensorDesc::read(slots, DType::INT32, {num_tokens});
  const TensorDesc dst_desc = TensorDesc::read_write(
      dst_data, kv_format_data_dtype(kv_format),
      {kv_format_data_dim0(kv_format, head_dim), max_slots})
      .with_dynamic_unknown_bytes();

  if (!quant_kv) {
    const bool direct_256 =
        ((dst_row_bytes % 256ull) == 0ull) && stream.try_require_aligned(dst_data, 256u);
    if (direct_256) {
      TpcLaunchParams lp = make_row_launch(num_tokens);
      lp.srfs = {SrfArg(head_dim), SrfArg(num_tokens), SrfArg(max_slots),
                 SrfArg(0u), SrfArg(0u), SrfArg(1u)};
      stream.tpc(kern, {src_desc, slot_desc, dst_desc}, lp);
    } else {
      const KvStoreClPlan cl = plan_kv_store_cl_partition(stream, kv_format, head_dim, {dst_data});
      TpcLaunchParams lp{};
      lp.grid = {cl.num_cores, 1u, 1u, 1u, 1u};
      lp.box  = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(head_dim), SrfArg(num_tokens), SrfArg(max_slots),
                 SrfArg(cl.cl_shift), SrfArg(cl.cl_mask), SrfArg(0u)};
      stream.tpc(kern, {src_desc, slot_desc, dst_desc}, lp);
    }
    return;
  }

  const TensorDesc sc_desc = TensorDesc::read_write(
      dst_scale, DType::UINT8, {head_dim / 32u, max_slots})
      .with_dynamic_unknown_bytes();
  const KvStoreClPlan cl =
      plan_kv_store_cl_partition(stream, kv_format, head_dim, {dst_data, dst_scale});
  TpcLaunchParams lp{};
  lp.grid = {cl.num_cores, 1u, 1u, 1u, 1u};
  lp.box  = {1u, 1u, 1u, 1u, 1u};
  lp.srfs = {SrfArg(head_dim), SrfArg(num_tokens), SrfArg(max_slots),
             SrfArg(cl.cl_shift), SrfArg(cl.cl_mask)};
  stream.tpc(kern, {src_desc, slot_desc, dst_desc, sc_desc}, lp);
}

void kv_gather_rows(Stream& stream, KernelCache& cache,
                    AddrRef src_data, AddrRef src_scale,
                    AddrRef slots, AddrRef dst,
                    uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                    KvFormat kv_format) {
  const char* where = "kv_gather_rows";
  validate_kv_format_head_dim(kv_format, head_dim, where);
  if (num_tokens == 0u) return;
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  check_tpc_dim_i32(max_slots, where, "max_slots");
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (!has_addr(src_data) || !has_addr(slots) || !has_addr(dst) ||
      (quant_kv && !has_addr(src_scale))) {
    throw std::invalid_argument("kv_gather_rows: null device address");
  }
  const uint64_t src_row_bytes = kv_format_data_row_bytes(kv_format, head_dim);
  const uint64_t src_bytes = static_cast<uint64_t>(max_slots) * src_row_bytes;
  const uint64_t slot_bytes = static_cast<uint64_t>(num_tokens) * sizeof(int32_t);
  const uint64_t dst_bytes = static_cast<uint64_t>(num_tokens) * head_dim * 2ull;
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes), src_data, static_cast<size_t>(src_bytes));
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes), slots, static_cast<size_t>(slot_bytes));
  if (quant_kv) {
    const uint64_t sc_bytes = static_cast<uint64_t>(max_slots) * kv_format_scale_row_bytes(kv_format, head_dim);
    stream.require_disjoint(dst, static_cast<size_t>(dst_bytes), src_scale, static_cast<size_t>(sc_bytes));
  }

  uint32_t rows_per_blk = num_tokens;
  if (stream.try_require_aligned(dst, 256u)) {
    uint32_t a = 256u;
    uint32_t b = head_dim * 2u;
    while (b != 0u) {
      const uint32_t tmp = a % b;
      a = b;
      b = tmp;
    }
    rows_per_blk = 256u / a;
  }
  const uint32_t num_blks = (num_tokens + rows_per_blk - 1u) / rows_per_blk;

  const TpcKernel& kern = cache.load_aot(
      std::string("attention/kv_gather_rows_") + kv_format_kernel_suffix(kv_format));
  const TensorDesc src_desc = TensorDesc::read(
      src_data, kv_format_data_dtype(kv_format),
      {kv_format_data_dim0(kv_format, head_dim), max_slots})
      .with_dynamic_unknown_bytes();
  const TensorDesc slot_desc = TensorDesc::read(slots, DType::INT32, {num_tokens});
  const TensorDesc dst_desc = TensorDesc::write(dst, DType::BF16, {head_dim, num_tokens});

  TpcLaunchParams lp = make_row_launch(num_blks);
  lp.srfs = {SrfArg(head_dim), SrfArg(num_tokens), SrfArg(max_slots), SrfArg(rows_per_blk)};
  if (!quant_kv) {
    stream.tpc(kern, {src_desc, slot_desc, dst_desc}, lp);
    return;
  }
  const TensorDesc sc_desc = TensorDesc::read(
      src_scale, DType::UINT8, {head_dim / 32u, max_slots})
      .with_dynamic_unknown_bytes();
  stream.tpc(kern, {src_desc, sc_desc, slot_desc, dst_desc}, lp);
}

void kv_store_inplace(Stream& stream, KernelCache& cache,
                      AddrRef key, AddrRef value, AddrRef slots,
                      AddrRef k_cache, AddrRef v_cache,
                      uint32_t num_tokens, uint32_t num_kv_heads,
                      uint32_t head_dim, uint32_t max_slots,
                      KvLayout kv_layout, uint32_t page_size,
                      bool logical_slots,
                      uint32_t k_tok_stride, uint32_t v_tok_stride,
                      KvFormat kv_format,
                      AddrRef k_scale_cache,
                      AddrRef v_scale_cache) {
  const char* where = "kv_store_inplace";
  validate_kv_format_head_dim(kv_format, head_dim, where);
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(num_kv_heads, where, "num_kv_heads");
  check_tpc_dim_i32(head_dim, where, "head_dim");
  check_tpc_dim_i32(max_slots, where, "max_slots");
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (quant_kv && (!has_addr(k_scale_cache) || !has_addr(v_scale_cache))) {
    throw std::invalid_argument("kv_store_inplace: quantized KvFormat requires non-null k_scale_cache and v_scale_cache");
  }
  const bool is_hnd = (kv_layout == KvLayout::HND);
  uint32_t total_rows = 0u;
  int32_t hnd_page_shift = -1;
  {
    const uint64_t cap64 = static_cast<uint64_t>(max_slots) * num_kv_heads;
    check_tpc_dim_i32(cap64, where, "max_slots * num_kv_heads");
    total_rows = static_cast<uint32_t>(cap64);
  }
  if (is_hnd) {
    if (page_size == 0u || (max_slots % page_size) != 0u) {
      throw std::invalid_argument(
          "kv_store_inplace: HND layout requires page_size > 0 and max_slots % page_size == 0");
    }
    if ((page_size & (page_size - 1u)) == 0u) {
      hnd_page_shift = __builtin_ctz(page_size);
    }
  }
  const TpcKernel& kern = cache.load_aot(
      std::string("attention/kv_store_inplace_") + kv_format_kernel_suffix(kv_format));
  const TensorDesc key_desc = make_3d_read_desc(
      key, DType::BF16, head_dim, num_kv_heads, num_tokens, k_tok_stride, where, "k_tok_stride");
  const TensorDesc val_desc = make_3d_read_desc(
      value, DType::BF16, head_dim, num_kv_heads, num_tokens, v_tok_stride, where, "v_tok_stride");
  const uint64_t kv_row_bytes = kv_format_data_row_bytes(kv_format, head_dim);
  const uint64_t kv_write_bytes =
      static_cast<uint64_t>(num_tokens) * num_kv_heads * kv_row_bytes;

  if (!quant_kv) {
    TpcLaunchParams lp{};
    if ((kv_row_bytes % 256ull) == 0ull && stream.try_require_aligned({k_cache, v_cache}, 256u)) {
      lp = make_2d_tile_launch(num_kv_heads, num_tokens);
    } else if (is_hnd && ((static_cast<uint64_t>(page_size) * kv_row_bytes) % 256ull) == 0ull &&
               stream.try_require_aligned({k_cache, v_cache}, 256u)) {
      // Each (page, head) slab is 256B-aligned; parallelize cleanly across kv_heads without splitting tokens.
      lp.grid = {num_kv_heads, num_tokens, 1u, 1u, 1u};
      lp.box  = {std::max(1u, div_ceil(num_kv_heads, kNumTpcCores)), num_tokens, 1u, 1u, 1u};
    } else {
      lp.grid = {num_kv_heads, num_tokens, 1u, 1u, 1u};
      lp.box  = {num_kv_heads, num_tokens, 1u, 1u, 1u};
    }
    lp.srfs = {SrfArg(is_hnd ? page_size : 0u),
               SrfArg((is_hnd && logical_slots) ? 1 : 0),
               SrfArg(hnd_page_shift)};
    (void)kv_write_bytes;
    const TensorDesc k_desc = (is_hnd
        ? TensorDesc::read_write(k_cache, DType::BF16, {head_dim, total_rows})
        : TensorDesc::read_write(k_cache, DType::BF16, {head_dim, num_kv_heads, max_slots}))
        .with_dynamic_unknown_bytes();
    const TensorDesc v_desc = (is_hnd
        ? TensorDesc::read_write(v_cache, DType::BF16, {head_dim, total_rows})
        : TensorDesc::read_write(v_cache, DType::BF16, {head_dim, num_kv_heads, max_slots}))
        .with_dynamic_unknown_bytes();
    stream.tpc(kern,
               {key_desc,
                val_desc,
                TensorDesc::read(slots, DType::INT32, {num_tokens}),
                k_desc,
                v_desc},
               lp);
    return;
  }

  const DType kv_dt = kv_format_data_dtype(kv_format);
  const uint32_t kv_d0 = kv_format_data_dim0(kv_format, head_dim);
  (void)kv_write_bytes;
  const TensorDesc k_desc = TensorDesc::read_write(k_cache, kv_dt, {kv_d0, total_rows})
      .with_dynamic_unknown_bytes();
  const TensorDesc v_desc = TensorDesc::read_write(v_cache, kv_dt, {kv_d0, total_rows})
      .with_dynamic_unknown_bytes();
  const TensorDesc ks_desc = TensorDesc::read_write(k_scale_cache, DType::UINT8, {head_dim / 32u, total_rows})
      .with_dynamic_unknown_bytes();
  const TensorDesc vs_desc = TensorDesc::read_write(v_scale_cache, DType::UINT8, {head_dim / 32u, total_rows})
      .with_dynamic_unknown_bytes();

  const KvStoreClPlan cl = plan_kv_store_cl_partition(
      stream, kv_format, head_dim, {k_cache, v_cache, k_scale_cache, v_scale_cache});
  TpcLaunchParams lp{};
  lp.grid = {cl.num_cores, 1u, 1u, 1u, 1u};
  lp.box  = {1u, 1u, 1u, 1u, 1u};
  lp.srfs = {SrfArg(is_hnd ? page_size : 0u),
             SrfArg((is_hnd && logical_slots) ? 1 : 0),
             SrfArg(hnd_page_shift),
             SrfArg(cl.cl_shift),
             SrfArg(cl.cl_mask)};
  stream.tpc(kern,
             {key_desc,
              val_desc,
              TensorDesc::read(slots, DType::INT32, {num_tokens}),
              k_desc,
              v_desc,
              ks_desc,
              vs_desc},
             lp);
}

static void emit_argmax(Stream& stream, KernelCache& cache,
            AddrRef logits, AddrRef workspace, AddrRef out_indices,
            uint32_t rows, uint32_t cols, DType dtype,
            const ArgmaxPlan& plan, bool wide) {
  if (dtype != DType::BF16 && dtype != DType::FP32) {
    throw std::invalid_argument("argmax: supports DType::BF16 or DType::FP32");
  }
  const uint32_t words = wide ? 2u : 1u;
  const size_t input_bytes = size_t(rows) * cols * dtype_size(dtype);
  const size_t result_bytes = size_t(rows) * words * 4u;
  stream.require_disjoint(out_indices, result_bytes, logits, input_bytes);
  stream.require_disjoint(workspace, plan.total_bytes, logits, input_bytes);
  stream.require_disjoint(workspace, plan.total_bytes, out_indices, result_bytes);
  detail::check_capture_op_budget(stream, 2, 0, "argmax");
  const TpcKernel& k_parts = cache.load_aot(
      dtype == DType::BF16 ? "sampling/argmax_parts_bf16" : "sampling/argmax_parts_f32");
  const TpcKernel& k_finish = cache.compile_or_get_vliw(
      wide ? "sampling_argmax_finish_i64_v1" : "sampling_argmax_finish_i32_v1",
      [wide]() { return vliw::emit_argmax_finish_i32_vliw(wide); });

  const AddrRef maxima_addr = workspace + static_cast<int64_t>(plan.maxima_offset);
  const AddrRef indices_addr = workspace + static_cast<int64_t>(plan.indices_offset);
  const AddrRef nan_addr = workspace + static_cast<int64_t>(plan.nan_indices_offset);

  stream.run_batched([&] {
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
    // argmax_finish_i32 writes 4B/8B per row via scalar s_i32_st_g (L1D write-back);
    // enforce strict 256B cacheline isolation across cores (64 rows for i32, 32 for wide i64).
    const TensorDesc out_desc = TensorDesc::write(out_indices, DType::INT32, {words, rows});
    TpcLaunchParams lp = make_cacheline_row_launch(stream, rows, {out_desc});
    lp.srfs = {SrfArg(plan.parts)};
    stream.tpc(k_finish,
               {TensorDesc::read(maxima_addr, DType::FP32, {1u, plan.parts, rows}),
                TensorDesc::read(indices_addr, DType::INT32, {1u, plan.parts, rows}),
                TensorDesc::read(nan_addr, DType::INT32, {1u, plan.parts, rows}),
                out_desc},
               lp);
  }
  });
}

void argmax(Stream& stream, KernelCache& cache,
            AddrRef logits, AddrRef workspace, AddrRef out_indices,
            uint32_t rows, uint32_t cols, DType dtype) {
  emit_argmax(stream, cache, logits, workspace, out_indices, rows, cols, dtype,
              plan_argmax(rows, cols), false);
}

size_t argmax_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                   AddrRef logits, AddrRef out_indices, uint32_t rows, uint32_t cols,
                   DType dtype, bool wide) {
  const auto plan = plan_argmax(rows, cols);
  detail::SramReservation reservation(sram);
  const AddrRef workspace(sram.alloc(plan.total_bytes, 256u));
  emit_argmax(stream, cache, logits, workspace, out_indices, rows, cols, dtype, plan, wide);
  return reservation.bytes();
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
  const bool out_aligned = stream.try_require_aligned(logits_out, 256u);
  uint32_t num_workers = 1u;
  if (out_aligned) {
    if ((vocab_size % step) == 0u || rows == 1u) {
      num_workers = static_cast<uint32_t>(
          std::max<uint64_t>(1ull, std::min<uint64_t>(kNumTpcCores, total_chunks)));
    } else {
      const uint32_t row_mult = detail::cacheline_row_mult_for_stride(
          static_cast<uint64_t>(vocab_size) * dtype_size(dtype));
      if ((rows % row_mult) == 0u) {
        const uint32_t groups = rows / row_mult;
        for (uint32_t w = std::min(kNumTpcCores, groups); w >= 1u; --w) {
          if ((groups % w) == 0u) {
            num_workers = w;
            break;
          }
        }
      }
    }
  }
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
                  DType dtype, bool nan_to_neg_inf,
                  AddrRef out_chosen_logit, AddrRef out_logsumexp,
                  bool logprob_unscaled) {
  if (dtype != DType::BF16 && dtype != DType::FP32) {
    throw std::invalid_argument("sample_vocab: supports DType::BF16 or DType::FP32");
  }
  const bool has_chosen = has_addr(out_chosen_logit);
  const bool has_lse = has_addr(out_logsumexp);
  if (has_chosen != has_lse) {
    throw std::invalid_argument(
        "sample_vocab: out_chosen_logit and out_logsumexp must either both be provided or both be empty");
  }
  if (rows == 0u) return;
  check_tpc_dim_i32(rows, "sample_vocab", "rows");
  check_tpc_dim_i32(vocab_size, "sample_vocab", "vocab_size");
  const uint32_t stats_mode = has_chosen ? (logprob_unscaled ? 2u : 1u) : 0u;
  const TpcKernel& kern = cache.load_aot(
      dtype == DType::BF16 ? "sampling/sample_vocab_bf16" : "sampling/sample_vocab_f32");
  TpcLaunchParams lp = make_row_launch(rows);
  lp.srfs = {SrfArg(vocab_size), SrfArg(nan_to_neg_inf ? 1u : 0u), SrfArg(stats_mode)};
  const TensorDesc chosen_td = has_chosen
      ? TensorDesc::write(out_chosen_logit, DType::FP32, {rows})
      : TensorDesc::read(temperatures, DType::FP32, {1u});
  const TensorDesc lse_td = has_lse
      ? TensorDesc::write(out_logsumexp, DType::FP32, {rows})
      : TensorDesc::read(temperatures, DType::FP32, {1u});
  stream.tpc(kern,
             {TensorDesc::read(logits, dtype, {vocab_size, rows}),
              TensorDesc::read(temperatures, DType::FP32, {rows}),
              TensorDesc::read(top_ps, DType::FP32, {rows}),
              TensorDesc::read(top_ks, DType::INT32, {rows}),
              TensorDesc::read(min_ps, DType::FP32, {rows}),
              TensorDesc::read(seeds, DType::INT32, {2u, rows}),
              TensorDesc::write(out_ids, DType::INT32, {rows}),
              chosen_td,
              lse_td},
             lp);
}

namespace {
void run_renorm_probs_impl(Stream& stream, KernelCache& cache,
                           AddrRef probs_in, AddrRef params, AddrRef probs_out,
                           uint32_t rows, uint32_t vocab_size,
                           DType dtype, DType param_dtype, uint32_t mode,
                           const char* fn_name) {
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument(std::string(fn_name) + ": supports DType::FP32 or DType::BF16");
  }
  if (rows == 0u || vocab_size == 0u) return;
  check_tpc_dim_i32(rows, fn_name, "rows");
  check_tpc_dim_i32(vocab_size, fn_name, "vocab_size");
  if (!has_addr(probs_in) || !has_addr(params) || !has_addr(probs_out)) {
    throw std::invalid_argument(std::string(fn_name) + ": null device address");
  }
  const TpcKernel& kern = cache.load_aot(
      dtype == DType::BF16 ? "sampling/renorm_probs_bf16" : "sampling/renorm_probs_f32");
  const Access out_acc = same_addr(probs_in, probs_out) ? Access::ReadWrite : Access::Write;
  const TensorDesc out_td = TensorDesc::contiguous(probs_out, dtype, out_acc, {vocab_size, rows});
  TpcLaunchParams lp = detail::make_cacheline_row_launch(rows, {out_td});
  lp.srfs = {SrfArg(vocab_size), SrfArg(mode)};
  stream.tpc(kern,
             {TensorDesc::read(probs_in, dtype, {vocab_size, rows}),
              TensorDesc::read(params, param_dtype, {rows}),
              out_td},
             lp);
}
}  // namespace

void top_k_renorm_prob(Stream& stream, KernelCache& cache,
                       AddrRef probs_in, AddrRef top_ks, AddrRef probs_out,
                       uint32_t rows, uint32_t vocab_size, DType dtype) {
  run_renorm_probs_impl(stream, cache, probs_in, top_ks, probs_out,
                        rows, vocab_size, dtype, DType::INT32, 0u, "top_k_renorm_prob");
}

void top_p_renorm_prob(Stream& stream, KernelCache& cache,
                       AddrRef probs_in, AddrRef top_ps, AddrRef probs_out,
                       uint32_t rows, uint32_t vocab_size, DType dtype) {
  run_renorm_probs_impl(stream, cache, probs_in, top_ps, probs_out,
                        rows, vocab_size, dtype, DType::FP32, 1u, "top_p_renorm_prob");
}

void build_verify_tree(Stream& stream, KernelCache& cache,
                       AddrRef top_scores_index, AddrRef parent_list,
                       AddrRef seq_lens,
                       AddrRef out_positions, AddrRef out_retrieve_index,
                       AddrRef out_retrieve_next, AddrRef out_retrieve_sib,
                       AddrRef out_tree_mask,
                       uint32_t batch_size, uint32_t topk, uint32_t spec_steps,
                       uint32_t num_verify_tokens, uint32_t parent_len) {
  if (num_verify_tokens == 0u || num_verify_tokens > 256u) {
    throw std::invalid_argument("build_verify_tree: num_verify_tokens must be in [1, 256]");
  }
  if (topk == 0u) {
    throw std::invalid_argument("build_verify_tree: topk must be >= 1");
  }
  if (batch_size == 0u) return;
  check_tpc_dim_i32(batch_size, "build_verify_tree", "batch_size");
  if (!has_addr(seq_lens) || !has_addr(out_positions) || !has_addr(out_retrieve_index) ||
      !has_addr(out_retrieve_next) || !has_addr(out_retrieve_sib)) {
    throw std::invalid_argument("build_verify_tree: null required device address");
  }
  if (num_verify_tokens > 1u && !has_addr(top_scores_index)) {
    throw std::invalid_argument("build_verify_tree: top_scores_index required when k > 1");
  }

  const bool has_par = has_addr(parent_list) && parent_len > 0u;
  const bool write_mask = has_addr(out_tree_mask);
  const uint32_t sel_cols = std::max(1u, num_verify_tokens - 1u);
  const uint32_t kk = num_verify_tokens * num_verify_tokens;
  const TpcKernel& kern = cache.load_aot("sampling/build_verify_tree_i32");
  TpcLaunchParams lp = make_row_launch(batch_size);
  lp.srfs = {
      SrfArg(topk),
      SrfArg(spec_steps),
      SrfArg(num_verify_tokens),
      SrfArg(has_par ? 1u : 0u),
      SrfArg(write_mask ? 1u : 0u),
  };
  const TensorDesc sel_td = has_addr(top_scores_index)
      ? TensorDesc::read(top_scores_index, DType::INT32, {sel_cols, batch_size})
      : TensorDesc::read(seq_lens, DType::INT32, {1u, batch_size});
  const TensorDesc par_td = has_par
      ? TensorDesc::read(parent_list, DType::INT32, {parent_len, batch_size})
      : TensorDesc::read(seq_lens, DType::INT32, {1u, batch_size});
  const TensorDesc mask_td = write_mask
      ? TensorDesc::write(out_tree_mask, DType::UINT8, {kk, batch_size})
      : TensorDesc::read(seq_lens, DType::UINT8, {1u, 1u});
  stream.tpc(kern,
             {sel_td,
              par_td,
              TensorDesc::read(seq_lens, DType::INT32, {batch_size}),
              TensorDesc::write(out_positions, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::write(out_retrieve_index, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::write(out_retrieve_next, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::write(out_retrieve_sib, DType::INT32, {num_verify_tokens, batch_size}),
              mask_td},
             lp);
}

void verify_tree_greedy(Stream& stream, KernelCache& cache,
                        AddrRef candidates, AddrRef retrieve_index,
                        AddrRef retrieve_next_token, AddrRef retrieve_next_sib,
                        AddrRef target_predict,
                        AddrRef out_predicts, AddrRef out_accept_index,
                        AddrRef out_accept_num,
                        uint32_t batch_size, uint32_t num_verify_tokens,
                        uint32_t max_accept) {
  if (num_verify_tokens == 0u || max_accept == 0u) {
    throw std::invalid_argument("verify_tree_greedy: num_verify_tokens and max_accept must be >= 1");
  }
  if (batch_size == 0u) return;
  check_tpc_dim_i32(batch_size, "verify_tree_greedy", "batch_size");
  if (!has_addr(candidates) || !has_addr(retrieve_index) || !has_addr(retrieve_next_token) ||
      !has_addr(retrieve_next_sib) || !has_addr(target_predict) ||
      !has_addr(out_predicts) || !has_addr(out_accept_index) || !has_addr(out_accept_num)) {
    throw std::invalid_argument("verify_tree_greedy: null device address");
  }

  const uint64_t total_pred = static_cast<uint64_t>(batch_size) * num_verify_tokens;
  if (total_pred > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("verify_tree_greedy: batch_size * num_verify_tokens exceeds int32");
  }
  const TpcKernel& kern = cache.load_aot("sampling/verify_tree_greedy_i32");
  TpcLaunchParams lp = make_row_launch(batch_size);
  lp.srfs = {SrfArg(num_verify_tokens), SrfArg(max_accept)};
  stream.tpc(kern,
             {TensorDesc::read(candidates, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(retrieve_index, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(retrieve_next_token, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(retrieve_next_sib, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(target_predict, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::write(out_predicts, DType::INT32, {static_cast<uint32_t>(total_pred)}),
              TensorDesc::write(out_accept_index, DType::INT32, {max_accept, batch_size}),
              TensorDesc::write(out_accept_num, DType::INT32, {batch_size})},
             lp);
}

void verify_tree_sample(Stream& stream, KernelCache& cache,
                        AddrRef candidates, AddrRef retrieve_index,
                        AddrRef retrieve_next_token, AddrRef retrieve_next_sib,
                        AddrRef uniform_samples, AddrRef final_uniform,
                        AddrRef target_probs, AddrRef draft_probs,
                        AddrRef out_predicts, AddrRef out_accept_index,
                        AddrRef out_accept_num,
                        uint32_t batch_size, uint32_t num_verify_tokens,
                        uint32_t max_accept, uint32_t vocab_size,
                        uint32_t uniform_cols, uint32_t draft_cols,
                        float threshold_single, float threshold_acc,
                        bool use_rejection) {
  if (num_verify_tokens == 0u || max_accept == 0u || vocab_size == 0u) {
    throw std::invalid_argument(
        "verify_tree_sample: num_verify_tokens, max_accept, and vocab_size must be >= 1");
  }
  const uint32_t max_step = std::min(max_accept, num_verify_tokens);
  const uint32_t req_uniform_cols =
      use_rejection ? (max_step > 1u ? max_step - 1u : 0u) : num_verify_tokens;
  if (uniform_cols < req_uniform_cols) {
    throw std::invalid_argument(
        "verify_tree_sample: uniform_cols too small for verification mode");
  }
  if (!std::isfinite(threshold_single) || !std::isfinite(threshold_acc) || threshold_acc < 0.0f) {
    throw std::invalid_argument(
        "verify_tree_sample: threshold_single and threshold_acc must be finite (threshold_acc >= 0)");
  }
  if (batch_size == 0u) return;
  check_tpc_dim_i32(batch_size, "verify_tree_sample", "batch_size");
  check_tpc_dim_i32(vocab_size, "verify_tree_sample", "vocab_size");
  if (!has_addr(candidates) || !has_addr(retrieve_index) || !has_addr(retrieve_next_token) ||
      !has_addr(retrieve_next_sib) || (uniform_cols > 0u && !has_addr(uniform_samples)) ||
      !has_addr(final_uniform) || !has_addr(target_probs) || !has_addr(out_predicts) ||
      !has_addr(out_accept_index) || !has_addr(out_accept_num)) {
    throw std::invalid_argument("verify_tree_sample: null required device address");
  }
  const bool has_draft = has_addr(draft_probs) && draft_cols > 0u;
  if (use_rejection && !has_draft) {
    throw std::invalid_argument(
        "verify_tree_sample: draft_probs with draft_cols >= 1 required when use_rejection=true");
  }

  const uint64_t total_pred = static_cast<uint64_t>(batch_size) * num_verify_tokens;
  if (total_pred > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("verify_tree_sample: batch_size * num_verify_tokens exceeds int32");
  }
  const TpcKernel& kern = cache.load_aot("sampling/verify_tree_sample_f32");
  TpcLaunchParams lp = make_row_launch(batch_size);
  lp.srfs = {
      SrfArg(num_verify_tokens),
      SrfArg(max_accept),
      SrfArg(vocab_size),
      SrfArg::f32(threshold_single),
      SrfArg::f32(threshold_acc),
      SrfArg(use_rejection ? 1u : 0u),
      SrfArg(has_draft ? 1u : 0u),
  };
  const TensorDesc uniform_td = (uniform_cols > 0u)
      ? TensorDesc::read(uniform_samples, DType::FP32, {uniform_cols, batch_size})
      : TensorDesc::read(final_uniform, DType::FP32, {1u, batch_size}).with_accessed_bytes(0ull);
  const TensorDesc draft_td = has_draft
      ? TensorDesc::read(draft_probs, DType::FP32, {vocab_size, draft_cols, batch_size})
            .with_dynamic_unknown_bytes()
      : TensorDesc::read(target_probs, DType::FP32, {1u, 1u, batch_size}).with_accessed_bytes(0ull);
  stream.tpc(kern,
             {TensorDesc::read(candidates, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(retrieve_index, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(retrieve_next_token, DType::INT32, {num_verify_tokens, batch_size}),
              TensorDesc::read(retrieve_next_sib, DType::INT32, {num_verify_tokens, batch_size}),
              uniform_td,
              TensorDesc::read(final_uniform, DType::FP32, {batch_size}),
              TensorDesc::read(target_probs, DType::FP32, {vocab_size, num_verify_tokens, batch_size})
                  .with_dynamic_unknown_bytes(),
              draft_td,
              TensorDesc::write(out_predicts, DType::INT32, {static_cast<uint32_t>(total_pred)}),
              TensorDesc::write(out_accept_index, DType::INT32, {max_accept, batch_size}),
              TensorDesc::write(out_accept_num, DType::INT32, {batch_size})},
             lp);
}

// =============================================================================
// 48 MiB On-Chip SRAM FlashAttention & Paged Attention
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

void paged_attention_dynamic_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                                  const AttentionPlan& bucket_plan,
                                  uint32_t batch_size,
                                  AddrRef q_packed,
                                  AddrRef k_cache, AddrRef v_cache,
                                  AddrRef block_tables, uint32_t max_blocks_per_seq,
                                  AddrRef seq_lens,
                                  uint32_t page_size, uint32_t max_num_pages,
                                  AddrRef out_packed,
                                  bool derive_q_start,
                                  KvFormat kv_format,
                                  AddrRef k_scale_cache,
                                  AddrRef v_scale_cache) {
  const auto& cfg = bucket_plan.cfg;
  validate_kv_format_head_dim(kv_format, cfg.head_dim, "paged_attention_dynamic_sram");
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (batch_size == 0u) {
    throw std::invalid_argument("paged_attention_dynamic_sram: batch_size must be > 0");
  }
  if (!cfg.dynamic_kv_len) {
    throw std::invalid_argument(
        "paged_attention_dynamic_sram: bucket_plan.cfg.dynamic_kv_len must be true");
  }
  if (batch_size > 1u &&
      (cfg.q_layout != KvLayout::NHD || cfg.out_layout != KvLayout::NHD)) {
    throw std::invalid_argument(
        "paged_attention_dynamic_sram: batch_size > 1 requires NHD q_layout and out_layout");
  }
  if (!has_addr(q_packed) || !has_addr(k_cache) || !has_addr(v_cache) ||
      !has_addr(block_tables) || !has_addr(seq_lens) || !has_addr(out_packed) ||
      (quant_kv && (!has_addr(k_scale_cache) || !has_addr(v_scale_cache)))) {
    throw std::invalid_argument("paged_attention_dynamic_sram: null device address");
  }
  if (quant_kv && (cfg.head_dim % 128u) == 0u) {
    stream.require_aligned(k_scale_cache, 4u);
    stream.require_aligned(v_scale_cache, 4u);
  }
  if (cfg.head_dim != 64u && cfg.head_dim != 128u && cfg.head_dim != 256u) {
    throw std::invalid_argument(
        "paged_attention_dynamic_sram: kv_gather_paged requires head_dim in {64, 128, 256}");
  }
  if (page_size == 0u || max_num_pages == 0u || max_blocks_per_seq == 0u) {
    throw std::invalid_argument(
        "paged_attention_dynamic_sram: page_size, max_num_pages, and max_blocks_per_seq must be > 0");
  }
  const uint64_t max_slots64 = static_cast<uint64_t>(max_num_pages) * page_size;
  check_tpc_dim_i32(max_slots64, "paged_attention_dynamic_sram", "max_num_pages * page_size");
  check_tpc_dim_i32(max_slots64 * cfg.num_kv_heads,
                    "paged_attention_dynamic_sram", "max_slots * num_kv_heads");
  check_tpc_dim_i32(static_cast<uint64_t>(max_blocks_per_seq) * page_size,
                    "paged_attention_dynamic_sram", "max_blocks_per_seq * page_size");
  if (sram.available_aligned(256u) < bucket_plan.sram_bytes_required) {
    throw std::invalid_argument(
        "paged_attention_dynamic_sram: insufficient remaining SRAM for AttentionPlan");
  }

  auto checked_mul_u64 = [](uint64_t a, uint64_t b, const char* what) -> uint64_t {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
      throw std::overflow_error(std::string("paged_attention_dynamic_sram: overflow in ") + what);
    }
    return a * b;
  };
  const uint64_t q_req_bytes_u64 = checked_mul_u64(
      checked_mul_u64(cfg.q_len, cfg.num_q_heads, "q_req_bytes"),
      static_cast<uint64_t>(cfg.head_dim) * 2ull, "q_req_bytes");
  const uint64_t total_q_bytes_u64 = checked_mul_u64(q_req_bytes_u64, batch_size, "total_q_bytes");
  const uint64_t bt_req_bytes_u64 =
      static_cast<uint64_t>(max_blocks_per_seq) * sizeof(int32_t);
  const uint64_t total_bt_bytes_u64 = checked_mul_u64(bt_req_bytes_u64, batch_size, "total_bt_bytes");
  const uint64_t total_sl_bytes_u64 =
      static_cast<uint64_t>(batch_size) * sizeof(int32_t);
  const uint64_t kv_bytes_u64 = checked_mul_u64(
      max_slots64 * cfg.num_kv_heads,
      kv_format_data_row_bytes(kv_format, cfg.head_dim), "kv_bytes");
  const uint64_t sc_bytes_u64 = quant_kv
      ? checked_mul_u64(max_slots64 * cfg.num_kv_heads,
                        kv_format_scale_row_bytes(kv_format, cfg.head_dim), "kv_scale_bytes")
      : 0ull;
  constexpr uint64_t kMaxSpan = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (total_q_bytes_u64 > kMaxSpan || total_bt_bytes_u64 > kMaxSpan ||
      total_sl_bytes_u64 > kMaxSpan || kv_bytes_u64 > kMaxSpan || sc_bytes_u64 > kMaxSpan) {
    throw std::overflow_error("paged_attention_dynamic_sram: tensor byte span exceeds INT64_MAX");
  }

  if (stream.is_capturing()) {
    size_t per_req_tpc = 0u, per_req_mme = 0u;
    accumulate_sram_attention_hw_budget(bucket_plan, per_req_tpc, per_req_mme);
    const uint64_t need_tpc = checked_mul_u64(per_req_tpc, batch_size, "capture_tpc_budget");
    const uint64_t need_mme = checked_mul_u64(per_req_mme, batch_size, "capture_mme_budget");
    check_capture_attention_budget(
        stream, static_cast<size_t>(need_tpc), static_cast<size_t>(need_mme),
        "paged_attention_dynamic_sram");
  }

  // Preload AOT kernels and validate full-batch address offsets + disjointness BEFORE emitting
  // any device ops so invalid calls never leave a half-recorded capture or partial execution.
  (void)cache.load_aot(cfg.softcap > 0.0f ? "attention/sram_online_softmax_dyn_softcap_bf16"
                                          : "attention/sram_online_softmax_dyn_bf16");
  (void)cache.load_aot("attention/sram_online_merge_f32");
  (void)cache.load_aot("attention/sram_online_finalize_bf16");
  (void)cache.load_aot(std::string("attention/kv_gather_paged_") + kv_format_kernel_suffix(kv_format));

  const size_t total_q_bytes = static_cast<size_t>(total_q_bytes_u64);
  const size_t total_bt_bytes = static_cast<size_t>(total_bt_bytes_u64);
  const size_t total_sl_bytes = static_cast<size_t>(total_sl_bytes_u64);
  const size_t kv_bytes = static_cast<size_t>(kv_bytes_u64);
  if (batch_size > 1u) {
    // Validate last-element AddrRef arithmetic up front (prevents mid-loop overflow).
    const int64_t last_b = static_cast<int64_t>(batch_size - 1u);
    (void)(q_packed + last_b * static_cast<int64_t>(q_req_bytes_u64));
    (void)(out_packed + last_b * static_cast<int64_t>(q_req_bytes_u64));
    (void)(block_tables + last_b * static_cast<int64_t>(bt_req_bytes_u64));
    (void)(seq_lens + last_b * static_cast<int64_t>(sizeof(int32_t)));
  }
  // Enforce full-batch non-aliasing (catches cross-request overlap like out[0] vs q[1]).
  stream.require_disjoint(out_packed, total_q_bytes, q_packed, total_q_bytes);
  stream.require_disjoint(out_packed, total_q_bytes, k_cache, kv_bytes);
  stream.require_disjoint(out_packed, total_q_bytes, v_cache, kv_bytes);
  if (quant_kv) {
    const size_t sc_bytes = static_cast<size_t>(sc_bytes_u64);
    stream.require_disjoint(out_packed, total_q_bytes, k_scale_cache, sc_bytes);
    stream.require_disjoint(out_packed, total_q_bytes, v_scale_cache, sc_bytes);
  }
  stream.require_disjoint(out_packed, total_q_bytes, block_tables, total_bt_bytes);
  stream.require_disjoint(out_packed, total_q_bytes, seq_lens, total_sl_bytes);

  const int64_t q_req_bytes = static_cast<int64_t>(q_req_bytes_u64);
  const int64_t bt_req_bytes = static_cast<int64_t>(bt_req_bytes_u64);
  for (uint32_t b = 0u; b < batch_size; ++b) {
    DynamicPagedMeta dyn{};
    dyn.enabled = true;
    dyn.block_table = block_tables + static_cast<int64_t>(b) * bt_req_bytes;
    dyn.seq_len = seq_lens + static_cast<int64_t>(b) * static_cast<int64_t>(sizeof(int32_t));
    dyn.page_size = page_size;
    dyn.max_num_pages = max_num_pages;
    dyn.max_blocks_per_seq = max_blocks_per_seq;
    dyn.derive_q_start = derive_q_start;
    dyn.kv_format = kv_format;
    dyn.k_scale = k_scale_cache;
    dyn.v_scale = v_scale_cache;
    const int64_t q_off = static_cast<int64_t>(b) * q_req_bytes;
    run_sram_attention_core(stream, cache, sram, bucket_plan,
                            q_packed + q_off,
                            /*is_paged=*/true,
                            k_cache, v_cache,
                            /*gather_indices=*/AddrRef{},
                            /*max_slots=*/0u,
                            out_packed + q_off,
                            /*check_capture_budget=*/false,
                            /*unit_begin=*/0u,
                            /*unit_end=*/std::numeric_limits<uint32_t>::max(),
                            dyn);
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
  if (sram.available_aligned(256u) < plan.sram_bytes_required) {
    throw std::invalid_argument(
        "CompiledAttention::compile_flash: insufficient remaining SRAM for AttentionPlan");
  }
  const auto ranges = partition_attention_work_units(plan);
  // Preload AOT kernels before begin_capture() so missing ELFs fail without leaving
  // Stream in capture mode.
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
  if (sram.available_aligned(256u) < plan.sram_bytes_required) {
    throw std::invalid_argument(
        "CompiledAttention::compile_paged: insufficient remaining SRAM for AttentionPlan");
  }
  const auto ranges = partition_attention_work_units(plan);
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
  if (sram.available_aligned(256u) < plan.max_sram_bytes_required) {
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

size_t fp8_mlp_sram(Stream& stream, KernelCache& cache, SramArena& sram,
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
  const size_t avail = sram.available_aligned(256u);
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

  detail::SramReservation reservation(sram);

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

  stream.run_batched([&] {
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
  });
  return reservation.bytes();
}

namespace {

TpcLaunchParams make_transpose_3d_launch(Stream& stream,
                                         uint32_t dim0, uint32_t dim1, uint32_t batch,
                                         uint64_t out_row_bytes, uint64_t out_slice_bytes,
                                         uint32_t n_tile,
                                         const AddrRef& dst) {
  TpcLaunchParams lp{};
  lp.grid = {dim0, dim1, batch, 1u, 1u};
  const uint64_t n_tile_bytes = static_cast<uint64_t>(n_tile) * out_row_bytes;
  const uint32_t b_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(out_slice_bytes, 256ull)));
  const uint32_t nb_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(n_tile_bytes, 256ull)));
  const bool can_split = ((out_row_bytes % 256ull) == 0ull) ||
                         (batch > b_group) ||
                         (batch == 1u && dim1 > nb_group);
  const bool dst_aligned_256 = can_split && stream.try_require_aligned(dst, 256u);

  auto split_batch_only = [&]() {
    if (batch > kNumTpcCores && (batch % kNumTpcCores) != 0u) {
      const uint32_t q = batch / kNumTpcCores;
      const uint32_t rem = batch % kNumTpcCores;
      lp.box = {dim0, dim1, q + 1u, 1u, 1u};
      lp.enable_two_boxes = true;
      lp.two_box_dim = 2u;
      lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
    } else {
      lp.box = {dim0, dim1, std::max(1u, div_ceil(batch, kNumTpcCores)), 1u, 1u};
    }
  };

  if (dst_aligned_256 && (out_row_bytes % 256ull) == 0ull) {
    if (batch >= kNumTpcCores) {
      split_batch_only();
    } else {
      const uint32_t per_b = std::max(1u, kNumTpcCores / batch);
      const uint32_t c1 = std::min(dim1, per_b);
      const uint32_t c0 = std::max(1u, per_b / c1);
      if (batch == 1u && c0 == 1u && dim1 > kNumTpcCores && (dim1 % kNumTpcCores) != 0u) {
        const uint32_t q = dim1 / kNumTpcCores;
        const uint32_t rem = dim1 % kNumTpcCores;
        lp.box = {dim0, q + 1u, 1u, 1u, 1u};
        lp.enable_two_boxes = true;
        lp.two_box_dim = 1u;
        lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
      } else {
        lp.box = {std::max(1u, div_ceil(dim0, c0)),
                  std::max(1u, div_ceil(dim1, c1)),
                  1u, 1u, 1u};
      }
    }
    return lp;
  }

  if (dst_aligned_256 && (out_slice_bytes % 256ull) == 0ull && batch > 1u) {
    if (batch >= kNumTpcCores) {
      split_batch_only();
    } else {
      const uint32_t per_b = std::max(1u, kNumTpcCores / batch);
      const uint32_t slabs = div_ceil(dim1, nb_group);
      const uint32_t box_n = std::max(1u, div_ceil(slabs, per_b)) * nb_group;
      lp.box = {dim0, std::min(dim1, box_n), 1u, 1u, 1u};
    }
    return lp;
  }

  if (dst_aligned_256 && batch > b_group) {
    const uint32_t num_slabs = div_ceil(batch, b_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.box = {dim0, dim1, slabs_per_core * b_group, 1u, 1u};
    return lp;
  }

  if (dst_aligned_256 && batch == 1u && dim1 > nb_group) {
    const uint32_t num_slabs = div_ceil(dim1, nb_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.box = {dim0, slabs_per_core * nb_group, 1u, 1u, 1u};
    return lp;
  }

  lp.box = {dim0, dim1, batch, 1u, 1u};
  return lp;
}

TpcLaunchParams make_u8_transpose_3d_launch(Stream& stream,
                                            uint32_t dim0, uint32_t dim1, uint32_t batch,
                                            uint64_t out_row_bytes, uint64_t out_slice_bytes,
                                            const AddrRef& dst) {
  return make_transpose_3d_launch(stream, dim0, dim1, batch,
                                  out_row_bytes, out_slice_bytes, 128u, dst);
}

}  // namespace

void transpose_batched(Stream& stream, KernelCache& cache,
                       AddrRef src, AddrRef dst,
                       uint32_t batch, uint32_t rows, uint32_t cols,
                       uint32_t elem_bytes) {
  const char* where = "transpose_batched";
  if (elem_bytes != 1u && elem_bytes != 2u && elem_bytes != 4u &&
      elem_bytes != 8u && elem_bytes != 16u) {
    throw std::invalid_argument("transpose_batched: elem_bytes must be 1, 2, 4, 8, or 16");
  }
  if (batch == 0u || rows == 0u || cols == 0u) return;
  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(cols, where, "cols");
  if (!has_addr(src) || !has_addr(dst)) {
    throw std::invalid_argument("transpose_batched: null device address");
  }

  const uint32_t word_mult = (elem_bytes > 4u) ? (elem_bytes / 4u) : 1u;
  const uint64_t rows_w = static_cast<uint64_t>(rows) * word_mult;
  const uint64_t cols_w = static_cast<uint64_t>(cols) * word_mult;
  if (rows_w > static_cast<uint64_t>(kMaxTpcDimI32) ||
      cols_w > static_cast<uint64_t>(kMaxTpcDimI32)) {
    throw std::invalid_argument("transpose_batched: scaled rows/cols exceed INT32_MAX");
  }
  const uint64_t slice_elems_w = static_cast<uint64_t>(rows) * cols * word_mult;
  if (slice_elems_w > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument("transpose_batched: slice stride exceeds uint32 hardware stride");
  }
  const uint64_t out_row_bytes = static_cast<uint64_t>(rows) * elem_bytes;
  const uint64_t slice_bytes = out_row_bytes * cols;
  const uint64_t total_bytes = static_cast<uint64_t>(batch) * slice_bytes;
  stream.require_disjoint(dst, static_cast<size_t>(total_bytes),
                          src, static_cast<size_t>(total_bytes));

  // Packed 256B-coalesced fast path for small power-of-2 M in {2, 4, 8, 16, 32} (4B elems):
  // packs (64 / M) output rows into each 256B vector, eliminating partial-cacheline store RMW.
  if (elem_bytes == 4u &&
      (rows == 2u || rows == 4u || rows == 8u || rows == 16u || rows == 32u) &&
      static_cast<uint64_t>(rows) * cols <= static_cast<uint64_t>(kMaxTpcDimI32)) {
    uint32_t log2_m = 0u;
    for (uint32_t t = rows; t > 1u; t >>= 1u) ++log2_m;
    const TpcKernel& kern = cache.load_aot("common/transpose_packed_u32");
    const uint32_t num_n = div_ceil(cols, 64u);
    TpcLaunchParams lp = make_transpose_3d_launch(
        stream, 1u, num_n, batch, out_row_bytes, slice_bytes, 64u, dst);
    lp.srfs = {SrfArg(log2_m)};
    stream.tpc(kern,
               {TensorDesc::read(src, DType::INT32, {cols, rows, batch}),
                TensorDesc::write(dst, DType::INT32, {rows * cols, batch})},
               lp);
    return;
  }

  const char* kname = nullptr;
  DType dt = DType::UINT8;
  uint32_t m_tile = 256u;
  uint32_t n_tile = 128u;
  switch (elem_bytes) {
    case 1u:
      kname = "quant/transpose_u8_batched"; dt = DType::UINT8; m_tile = 256u; n_tile = 128u; break;
    case 2u:
      kname = "common/transpose_batched_u16"; dt = DType::UINT16; m_tile = 128u; n_tile = 128u; break;
    case 4u:
      kname = "common/transpose_batched_u32"; dt = DType::INT32; m_tile = 64u; n_tile = 64u; break;
    case 8u:
      kname = "common/transpose_batched_u64"; dt = DType::INT32; m_tile = 32u; n_tile = 32u; break;
    case 16u:
      kname = "common/transpose_batched_u128"; dt = DType::INT32; m_tile = 16u; n_tile = 16u; break;
  }

  const TpcKernel& kern = cache.load_aot(kname);
  const uint32_t num_m = div_ceil(rows, m_tile);
  const uint32_t num_n = div_ceil(cols, n_tile);
  const TpcLaunchParams lp = make_transpose_3d_launch(
      stream, num_m, num_n, batch, out_row_bytes, slice_bytes, n_tile, dst);
  stream.tpc(kern,
             {TensorDesc::read(src, dt, {static_cast<uint32_t>(cols_w), rows, batch}),
              TensorDesc::write(dst, dt, {static_cast<uint32_t>(rows_w), cols, batch})},
             lp);
}

void repack_mxfp4_nk_to_kn(Stream& stream, KernelCache& cache,
                           AddrRef w_nk, AddrRef w_kn,
                           uint32_t batch, uint32_t N, uint32_t K,
                           AddrRef s_nk, AddrRef s_kn,
                           uint32_t block_k) {
  const char* where = "repack_mxfp4_nk_to_kn";
  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(N, where, "N");
  check_tpc_dim_i32(K, where, "K");
  if ((N % 2u) != 0u || (K % 2u) != 0u) {
    throw std::invalid_argument("repack_mxfp4_nk_to_kn: N and K must be even >= 2");
  }
  if (!has_addr(w_nk) || !has_addr(w_kn)) {
    throw std::invalid_argument("repack_mxfp4_nk_to_kn: null weight device address");
  }
  const uint32_t half_n = N / 2u;
  const uint32_t half_k = K / 2u;
  const uint64_t w_slice_bytes = static_cast<uint64_t>(N) * half_k;
  if (w_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument("repack_mxfp4_nk_to_kn: N * (K/2) exceeds uint32 hardware stride");
  }
  const uint64_t w_total_bytes = static_cast<uint64_t>(batch) * w_slice_bytes;

  const bool has_s_nk = has_addr(s_nk);
  const bool has_s_kn = has_addr(s_kn);
  if (has_s_nk != has_s_kn) {
    throw std::invalid_argument("repack_mxfp4_nk_to_kn: s_nk and s_kn must both be set or both null");
  }
  uint32_t k_blocks = 0u;
  uint64_t s_total_bytes = 0ull;
  if (has_s_nk) {
    if (block_k == 0u || (K % block_k) != 0u) {
      throw std::invalid_argument("repack_mxfp4_nk_to_kn: K must be divisible by block_k > 0");
    }
    k_blocks = K / block_k;
    const uint64_t s_slice_bytes = static_cast<uint64_t>(N) * k_blocks;
    if (s_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("repack_mxfp4_nk_to_kn: scale slice exceeds uint32 hardware stride");
    }
    s_total_bytes = static_cast<uint64_t>(batch) * s_slice_bytes;
  }

  stream.require_disjoint(w_kn, static_cast<size_t>(w_total_bytes),
                          w_nk, static_cast<size_t>(w_total_bytes));
  if (has_s_nk) {
    stream.require_disjoint(s_kn, static_cast<size_t>(s_total_bytes),
                            s_nk, static_cast<size_t>(s_total_bytes));
    stream.require_disjoint(w_kn, static_cast<size_t>(w_total_bytes),
                            s_nk, static_cast<size_t>(s_total_bytes));
    stream.require_disjoint(w_kn, static_cast<size_t>(w_total_bytes),
                            s_kn, static_cast<size_t>(s_total_bytes));
    stream.require_disjoint(s_kn, static_cast<size_t>(s_total_bytes),
                            w_nk, static_cast<size_t>(w_total_bytes));
  }

  const TpcKernel& k_w = cache.load_aot("quant/mxfp4_repack_nk_to_kn");
  const uint32_t num_c = div_ceil(half_n, 256u);
  const uint32_t num_kh = div_ceil(half_k, 64u);
  const TpcLaunchParams lp_w =
      make_u8_transpose_3d_launch(stream, num_c, num_kh, batch, half_n, w_slice_bytes, w_kn);

  if (!has_s_nk) {
    stream.tpc(k_w,
               {TensorDesc::read(w_nk, DType::UINT8, {half_k, N, batch}),
                TensorDesc::write(w_kn, DType::UINT8, {half_n, K, batch})},
               lp_w);
    return;
  }

  stream.run_batched([&] {
    stream.tpc(k_w,
               {TensorDesc::read(w_nk, DType::UINT8, {half_k, N, batch}),
                TensorDesc::write(w_kn, DType::UINT8, {half_n, K, batch})},
               lp_w);
    transpose_batched(stream, cache, s_nk, s_kn, batch, N, k_blocks, 1u);
  });
}

void pack_ue8m0_linear_fp8(Stream& stream, KernelCache& cache,
                           AddrRef src_fp8, AddrRef scale_u8,
                           AddrRef dst_fp8, AddrRef channel_f32,
                           uint32_t N, uint32_t K,
                           uint32_t block_n, uint32_t block_k) {
  const char* where = "pack_ue8m0_linear_fp8";
  if (block_n == 0u || block_k == 0u) {
    throw std::invalid_argument("pack_ue8m0_linear_fp8: block_n and block_k must be > 0");
  }
  check_tpc_dim_i32(block_n, where, "block_n");
  check_tpc_dim_i32(block_k, where, "block_k");
  const bool valid_bk = (block_k == 16u || block_k == 32u || block_k == 64u ||
                         (block_k >= 128u && (block_k % 128u) == 0u));
  if (!valid_bk) {
    throw std::invalid_argument(
        "pack_ue8m0_linear_fp8: block_k must be 16, 32, 64, or a positive multiple of 128");
  }
  if (N == 0u || K == 0u) return;
  check_tpc_dim_i32(N, where, "N");
  check_tpc_dim_i32(K, where, "K");
  if (!has_addr(src_fp8) || !has_addr(scale_u8) || !has_addr(dst_fp8) || !has_addr(channel_f32)) {
    throw std::invalid_argument("pack_ue8m0_linear_fp8: null device address");
  }
  const uint32_t nb = div_ceil(N, block_n);
  const uint32_t kb = div_ceil(K, block_k);
  const size_t w_bytes = static_cast<size_t>(N) * K;
  const size_t s_bytes = static_cast<size_t>(nb) * kb;
  const size_t c_bytes = static_cast<size_t>(N) * 4u;
  stream.require_disjoint(dst_fp8, w_bytes, src_fp8, w_bytes);
  stream.require_disjoint(dst_fp8, w_bytes, scale_u8, s_bytes);
  stream.require_disjoint(dst_fp8, w_bytes, channel_f32, c_bytes);
  stream.require_disjoint(channel_f32, c_bytes, src_fp8, w_bytes);
  stream.require_disjoint(channel_f32, c_bytes, scale_u8, s_bytes);

  const TpcKernel& kern = cache.load_aot("quant/pack_ue8m0_linear_fp8");
  // Guarantee disjoint 256B cachelines across all 24 TPC cores for BOTH dst_fp8 ([N, K] u8)
  // and channel_f32 ([N] f32, 64 floats = 256B).
  const uint32_t rg_dst = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(K, 256ull)));
  const uint32_t rg = std::lcm(64u, rg_dst);
  const bool can_split = (N > rg) &&
                         stream.try_require_aligned(dst_fp8, 256u) &&
                         stream.try_require_aligned(channel_f32, 256u);
  const uint32_t box_rows = can_split
      ? std::min(N, div_ceil(div_ceil(N, kNumTpcCores), rg) * rg)
      : N;
  TpcLaunchParams lp{};
  lp.grid = {N, 1u, 1u, 1u, 1u};
  lp.box = {box_rows, 1u, 1u, 1u, 1u};
  lp.srfs = {SrfArg(block_n), SrfArg(block_k), SrfArg(kb)};
  stream.tpc(kern,
             {TensorDesc::read(src_fp8, DType::UINT8, {K, N}),
              TensorDesc::read(scale_u8, DType::UINT8, {kb, nb}),
              TensorDesc::write(dst_fp8, DType::UINT8, {K, N}),
              TensorDesc::write(channel_f32, DType::FP32, {N})},
             lp);
}

void i32_binary(Stream& stream, KernelCache& cache,
                AddrRef a, AddrRef b, AddrRef out,
                uint32_t num_elems, Int32BinaryOp op,
                bool b_is_scalar, int32_t b_scalar,
                bool scalar_on_lhs) {
  const char* where = "i32_binary";
  const uint32_t op_u = static_cast<uint32_t>(op);
  if (op_u > static_cast<uint32_t>(Int32BinaryOp::Ashr)) {
    throw std::invalid_argument("i32_binary: unsupported Int32BinaryOp");
  }
  if (num_elems == 0u) return;
  check_tpc_dim_i32(num_elems, where, "num_elems");
  const bool is_fill = (op == Int32BinaryOp::Fill);
  const bool is_abs  = (op == Int32BinaryOp::Abs);
  const bool uses_a  = !is_fill;
  const bool uses_b  = !is_fill && !is_abs && !b_is_scalar;
  if (!has_addr(out) || (uses_a && !has_addr(a)) || (uses_b && !has_addr(b))) {
    throw std::invalid_argument("i32_binary: null device address");
  }

  const size_t bytes = static_cast<size_t>(num_elems) * 4u;
  const bool inplace_a = uses_a && same_addr(a, out);
  const bool inplace_b = uses_b && same_addr(b, out);
  if (uses_a && !inplace_a) {
    stream.require_disjoint(out, bytes, a, bytes);
  }
  if (uses_b && !inplace_b) {
    stream.require_disjoint(out, bytes, b, bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/i32_binary");
  const uint32_t num_chunks = div_ceil(num_elems, 64u);
  const bool dst_aligned_256 = stream.try_require_aligned(out, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(op_u),
      SrfArg(num_elems),
      SrfArg((b_is_scalar || is_fill || is_abs) ? 1u : 0u),
      SrfArg(b_scalar),
      SrfArg((scalar_on_lhs && !is_fill && !is_abs) ? 1u : 0u),
  };
  const TensorDesc a_desc = uses_a
      ? TensorDesc::read(a, DType::INT32, {num_elems})
      : TensorDesc::read(out, DType::INT32, {1u});
  const TensorDesc b_desc = uses_b
      ? TensorDesc::read(b, DType::INT32, {num_elems})
      : TensorDesc::read(uses_a ? a : out, DType::INT32, {1u});
  const TensorDesc out_desc = TensorDesc::contiguous(
      out, DType::INT32, (inplace_a || inplace_b) ? Access::ReadWrite : Access::Write,
      {num_elems});
  stream.tpc(kern, {a_desc, b_desc, out_desc}, lp);
}

void i32_where(Stream& stream, KernelCache& cache,
               AddrRef cond, AddrRef a, AddrRef b, AddrRef out,
               uint32_t num_elems,
               bool a_is_scalar, int32_t a_scalar,
               bool b_is_scalar, int32_t b_scalar) {
  const char* where = "i32_where";
  if (num_elems == 0u) return;
  check_tpc_dim_i32(num_elems, where, "num_elems");
  if (!has_addr(cond) || !has_addr(out) ||
      (!a_is_scalar && !has_addr(a)) || (!b_is_scalar && !has_addr(b))) {
    throw std::invalid_argument("i32_where: null device address");
  }

  const size_t cond_bytes = static_cast<size_t>(num_elems);
  const size_t data_bytes = static_cast<size_t>(num_elems) * 4u;
  stream.require_disjoint(out, data_bytes, cond, cond_bytes);
  const bool inplace_a = (!a_is_scalar) && same_addr(a, out);
  const bool inplace_b = (!b_is_scalar) && same_addr(b, out);
  if (!a_is_scalar && !inplace_a) {
    stream.require_disjoint(out, data_bytes, a, data_bytes);
  }
  if (!b_is_scalar && !inplace_b) {
    stream.require_disjoint(out, data_bytes, b, data_bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/i32_where");
  const uint32_t num_chunks = div_ceil(num_elems, 64u);
  const bool dst_aligned_256 = stream.try_require_aligned(out, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(num_elems),
      SrfArg(a_is_scalar ? 1u : 0u),
      SrfArg(a_scalar),
      SrfArg(b_is_scalar ? 1u : 0u),
      SrfArg(b_scalar),
  };
  const TensorDesc c_desc = TensorDesc::read(cond, DType::UINT8, {num_elems});
  const TensorDesc a_desc = a_is_scalar
      ? TensorDesc::read(out, DType::INT32, {1u})
      : TensorDesc::read(a, DType::INT32, {num_elems});
  const TensorDesc b_desc = b_is_scalar
      ? TensorDesc::read(out, DType::INT32, {1u})
      : TensorDesc::read(b, DType::INT32, {num_elems});
  const TensorDesc out_desc = TensorDesc::contiguous(
      out, DType::INT32, (inplace_a || inplace_b) ? Access::ReadWrite : Access::Write,
      {num_elems});
  stream.tpc(kern, {c_desc, a_desc, b_desc, out_desc}, lp);
}

void i32_cmp(Stream& stream, KernelCache& cache,
             AddrRef a, AddrRef b, AddrRef out,
             uint32_t num_elems, IntCmpOp op,
             bool b_is_scalar, int32_t b_scalar) {
  const char* where = "i32_cmp";
  const uint32_t op_u = static_cast<uint32_t>(op);
  if (op_u > static_cast<uint32_t>(IntCmpOp::Ge)) {
    throw std::invalid_argument("i32_cmp: unsupported IntCmpOp");
  }
  if (num_elems == 0u) return;
  check_tpc_dim_i32(num_elems, where, "num_elems");
  if (!has_addr(a) || !has_addr(out) || (!b_is_scalar && !has_addr(b))) {
    throw std::invalid_argument("i32_cmp: null device address");
  }

  const size_t in_bytes  = static_cast<size_t>(num_elems) * 4u;
  const size_t out_bytes = static_cast<size_t>(num_elems);
  stream.require_disjoint(out, out_bytes, a, in_bytes);
  if (!b_is_scalar) {
    stream.require_disjoint(out, out_bytes, b, in_bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/i32_cmp");
  const uint32_t num_chunks = div_ceil(num_elems, 256u);
  const bool dst_aligned_256 = stream.try_require_aligned(out, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(op_u),
      SrfArg(num_elems),
      SrfArg(b_is_scalar ? 1u : 0u),
      SrfArg(b_scalar),
  };
  const TensorDesc a_desc = TensorDesc::read(a, DType::INT32, {num_elems});
  const TensorDesc b_desc = b_is_scalar
      ? TensorDesc::read(a, DType::INT32, {1u})
      : TensorDesc::read(b, DType::INT32, {num_elems});
  const TensorDesc out_desc = TensorDesc::write(out, DType::UINT8, {num_elems});
  stream.tpc(kern, {a_desc, b_desc, out_desc}, lp);
}

void i64_binary(Stream& stream, KernelCache& cache,
                AddrRef a, AddrRef b, AddrRef out,
                uint32_t num_elems, Int64BinaryOp op,
                bool b_is_scalar, int64_t b_scalar,
                bool scalar_on_lhs) {
  const char* where = "i64_binary";
  const uint32_t op_u = static_cast<uint32_t>(op);
  if (op_u > static_cast<uint32_t>(Int64BinaryOp::WrapNeg)) {
    throw std::invalid_argument("i64_binary: unsupported Int64BinaryOp");
  }
  if (num_elems == 0u) return;
  check_tpc_dim_i32(static_cast<uint64_t>(num_elems) * 2ull, where, "2 * num_elems");
  const bool is_fill = (op == Int64BinaryOp::Fill);
  const bool is_abs  = (op == Int64BinaryOp::Abs);
  const bool uses_a  = !is_fill;
  const bool uses_b  = !is_fill && !is_abs && !b_is_scalar;
  if (!has_addr(out) || (uses_a && !has_addr(a)) || (uses_b && !has_addr(b))) {
    throw std::invalid_argument("i64_binary: null device address");
  }

  const uint64_t bytes = static_cast<uint64_t>(num_elems) * 8ull;
  const bool inplace_a = uses_a && same_addr(a, out);
  const bool inplace_b = uses_b && same_addr(b, out);
  if (uses_a && !inplace_a) {
    stream.require_disjoint(out, static_cast<size_t>(bytes), a, static_cast<size_t>(bytes));
  }
  if (uses_b && !inplace_b) {
    stream.require_disjoint(out, static_cast<size_t>(bytes), b, static_cast<size_t>(bytes));
  }

  const TpcKernel& kern = cache.load_aot("common/i64_binary");
  const uint32_t num_chunks = div_ceil(num_elems, 64u);
  const bool dst_aligned_256 = stream.try_require_aligned(out, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  const uint64_t bu = static_cast<uint64_t>(b_scalar);
  const int32_t b_lo = static_cast<int32_t>(bu & 0xFFFFFFFFull);
  const int32_t b_hi = static_cast<int32_t>(bu >> 32);
  lp.srfs = {
      SrfArg(op_u),
      SrfArg(num_elems),
      SrfArg((b_is_scalar || is_fill || is_abs) ? 1u : 0u),
      SrfArg(b_lo),
      SrfArg(b_hi),
      SrfArg((scalar_on_lhs && !is_fill && !is_abs) ? 1u : 0u),
  };
  const uint32_t words = num_elems * 2u;
  const TensorDesc a_desc = uses_a
      ? TensorDesc::read(a, DType::INT32, {words})
      : TensorDesc::read(out, DType::INT32, {2u});
  const TensorDesc b_desc = uses_b
      ? TensorDesc::read(b, DType::INT32, {words})
      : TensorDesc::read(uses_a ? a : out, DType::INT32, {2u});
  const TensorDesc out_desc = TensorDesc::contiguous(
      out, DType::INT32, (inplace_a || inplace_b) ? Access::ReadWrite : Access::Write,
      {words});
  stream.tpc(kern, {a_desc, b_desc, out_desc}, lp);
}

void i64_cmp(Stream& stream, KernelCache& cache,
             AddrRef a, AddrRef b, AddrRef out,
             uint32_t num_elems, IntCmpOp op,
             bool b_is_scalar, int64_t b_scalar) {
  const char* where = "i64_cmp";
  const uint32_t op_u = static_cast<uint32_t>(op);
  if (op_u > static_cast<uint32_t>(IntCmpOp::Ge)) {
    throw std::invalid_argument("i64_cmp: unsupported IntCmpOp");
  }
  if (num_elems == 0u) return;
  check_tpc_dim_i32(static_cast<uint64_t>(num_elems) * 2ull, where, "2 * num_elems");
  if (!has_addr(a) || !has_addr(out) || (!b_is_scalar && !has_addr(b))) {
    throw std::invalid_argument("i64_cmp: null device address");
  }

  const size_t in_bytes  = static_cast<size_t>(num_elems) * 8u;
  const size_t out_bytes = static_cast<size_t>(num_elems);
  stream.require_disjoint(out, out_bytes, a, in_bytes);
  if (!b_is_scalar) {
    stream.require_disjoint(out, out_bytes, b, in_bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/i64_cmp");
  const uint32_t num_chunks = div_ceil(num_elems, 256u);
  const bool dst_aligned_256 = stream.try_require_aligned(out, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  const uint64_t bu = static_cast<uint64_t>(b_scalar);
  const int32_t b_lo = static_cast<int32_t>(bu & 0xFFFFFFFFull);
  const int32_t b_hi = static_cast<int32_t>(bu >> 32);
  lp.srfs = {
      SrfArg(op_u),
      SrfArg(num_elems),
      SrfArg(b_is_scalar ? 1u : 0u),
      SrfArg(b_lo),
      SrfArg(b_hi),
  };
  const uint32_t words = num_elems * 2u;
  const TensorDesc a_desc = TensorDesc::read(a, DType::INT32, {words});
  const TensorDesc b_desc = b_is_scalar
      ? TensorDesc::read(a, DType::INT32, {2u})
      : TensorDesc::read(b, DType::INT32, {words});
  const TensorDesc out_desc = TensorDesc::write(out, DType::UINT8, {num_elems});
  stream.tpc(kern, {a_desc, b_desc, out_desc}, lp);
}

void i64_to_f32(Stream& stream, KernelCache& cache,
                AddrRef src, AddrRef dst, uint32_t num_elems) {
  const char* where = "i64_to_f32";
  if (num_elems == 0u) return;
  check_tpc_dim_i32(static_cast<uint64_t>(num_elems) * 2ull, where, "2 * num_elems");
  if (!has_addr(src) || !has_addr(dst)) {
    throw std::invalid_argument("i64_to_f32: null device address");
  }

  const size_t in_bytes  = static_cast<size_t>(num_elems) * 8u;
  const size_t out_bytes = static_cast<size_t>(num_elems) * 4u;
  stream.require_disjoint(dst, out_bytes, src, in_bytes);

  const TpcKernel& kern = cache.load_aot("common/i64_to_f32");
  const uint32_t num_chunks = div_ceil(num_elems, 64u);
  const bool dst_aligned_256 = stream.try_require_aligned(dst, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(num_elems)};
  const uint32_t words = num_elems * 2u;
  const TensorDesc a_desc = TensorDesc::read(src, DType::INT32, {words});
  const TensorDesc out_desc = TensorDesc::write(dst, DType::FP32, {num_elems});
  stream.tpc(kern, {a_desc, out_desc}, lp);
}

void fp8_e4m3fn_cast(Stream& stream, KernelCache& cache,
                     AddrRef src, AddrRef dst,
                     uint32_t num_elems, bool to_fp8) {
  const char* where = "fp8_e4m3fn_cast";
  if (num_elems == 0u) return;
  check_tpc_dim_i32(num_elems, where, "num_elems");
  if (!has_addr(src) || !has_addr(dst)) {
    throw std::invalid_argument("fp8_e4m3fn_cast: null device address");
  }

  const size_t src_bytes = static_cast<size_t>(num_elems) * (to_fp8 ? 4u : 1u);
  const size_t dst_bytes = static_cast<size_t>(num_elems) * (to_fp8 ? 1u : 4u);
  stream.require_disjoint(dst, dst_bytes, src, src_bytes);

  const TpcKernel& kern = cache.load_aot(
      to_fp8 ? "common/f32_to_fp8_e4m3fn" : "common/fp8_e4m3fn_to_f32");
  const uint32_t num_chunks = div_ceil(num_elems, 256u);
  const bool dst_aligned_256 = stream.try_require_aligned(dst, 256u);
  TpcLaunchParams lp{};
  if (dst_aligned_256) {
    lp = make_row_launch(num_chunks);
  } else {
    lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
    lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(num_elems)};
  const TensorDesc src_desc = TensorDesc::read(
      src, to_fp8 ? DType::INT32 : DType::UINT8, {num_elems});
  const TensorDesc dst_desc = TensorDesc::write(
      dst, to_fp8 ? DType::UINT8 : DType::INT32, {num_elems});
  stream.tpc(kern, {src_desc, dst_desc}, lp);
}

void searchsorted(Stream& stream, KernelCache& cache,
                  AddrRef sorted_seq, AddrRef queries, AddrRef out,
                  uint32_t batch, uint32_t seq_len, uint32_t num_queries,
                  bool seq_batched, DType data_dtype, bool data_is_i64,
                  bool right, bool out_i64) {
  const char* where = "searchsorted";
  if (batch == 0u || num_queries == 0u) return;
  if (!has_addr(sorted_seq) || !has_addr(queries) || !has_addr(out)) {
    throw std::invalid_argument("searchsorted: null device address");
  }
  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(seq_len, where, "seq_len");
  check_tpc_dim_i32(num_queries, where, "num_queries");

  const char* kname = nullptr;
  DType desc_dt = DType::FP32;
  size_t elem_b = 4u;
  if (data_is_i64) {
    kname = "common/searchsorted_i64";
    desc_dt = DType::INT32;
    elem_b = 8u;
  } else if (data_dtype == DType::FP32) {
    kname = "common/searchsorted_f32";
    desc_dt = DType::FP32;
    elem_b = 4u;
  } else if (data_dtype == DType::BF16) {
    kname = "common/searchsorted_bf16";
    desc_dt = DType::BF16;
    elem_b = 2u;
  } else if (data_dtype == DType::INT32) {
    kname = "common/searchsorted_i32";
    desc_dt = DType::INT32;
    elem_b = 4u;
  } else {
    throw std::invalid_argument("searchsorted: unsupported data_dtype (expected FP32/BF16/INT32/INT64)");
  }

  const uint32_t seq_b = seq_batched ? batch : 1u;
  const size_t seq_bytes = static_cast<size_t>(seq_b) * seq_len * elem_b;
  const size_t q_bytes   = static_cast<size_t>(batch) * num_queries * elem_b;
  const size_t out_elem_b = out_i64 ? 8u : 4u;
  const size_t out_bytes = static_cast<size_t>(batch) * num_queries * out_elem_b;
  stream.require_disjoint(out, out_bytes, sorted_seq, seq_bytes);
  stream.require_disjoint(out, out_bytes, queries, q_bytes);

  const uint32_t chunk_q = out_i64 ? 32u : 64u;
  const uint32_t num_chunks = div_ceil(num_queries, chunk_q);
  const uint64_t out_row_bytes = static_cast<uint64_t>(num_queries) * out_elem_b;
  const uint32_t b_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(out_row_bytes, 256ull)));
  const bool can_split = (batch == 1u && num_chunks > 1u) ||
                         ((out_row_bytes % 256ull) == 0ull) ||
                         (batch > b_group);
  const bool dst_aligned_256 = can_split && stream.try_require_aligned(out, 256u);

  TpcLaunchParams lp{};
  lp.grid = {num_chunks, batch, 1u, 1u, 1u};
  if (dst_aligned_256 && batch == 1u) {
    lp.box = {std::max(1u, div_ceil(num_chunks, kNumTpcCores)), 1u, 1u, 1u, 1u};
  } else if (dst_aligned_256 && (out_row_bytes % 256ull) == 0ull) {
    const uint32_t c1 = std::min(batch, kNumTpcCores);
    const uint32_t c0 = std::max(1u, kNumTpcCores / c1);
    lp.box = {std::max(1u, div_ceil(num_chunks, c0)),
              std::max(1u, div_ceil(batch, c1)),
              1u, 1u, 1u};
  } else if (dst_aligned_256 && batch > b_group) {
    const uint32_t num_slabs = div_ceil(batch, b_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.box = {num_chunks, slabs_per_core * b_group, 1u, 1u, 1u};
  } else {
    lp.box = {num_chunks, batch, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(seq_len),
      SrfArg(num_queries),
      SrfArg(batch),
      SrfArg(seq_batched ? 1u : 0u),
      SrfArg(right ? 1u : 0u),
      SrfArg(out_i64 ? 1u : 0u),
  };

  const uint32_t seq_dim_safe = std::max(1u, seq_len);
  const TensorDesc seq_desc = data_is_i64
      ? TensorDesc::read(sorted_seq, DType::INT32, {2u, seq_dim_safe, seq_b})
      : TensorDesc::read(sorted_seq, desc_dt, {seq_dim_safe, seq_b});
  const TensorDesc q_desc = data_is_i64
      ? TensorDesc::read(queries, DType::INT32, {2u, num_queries, batch})
      : TensorDesc::read(queries, desc_dt, {num_queries, batch});
  const TensorDesc out_desc = out_i64
      ? TensorDesc::write(out, DType::INT32, {2u, num_queries, batch})
      : TensorDesc::write(out, DType::INT32, {num_queries, batch});
  const TpcKernel& kern = cache.load_aot(kname);
  stream.tpc(kern, {seq_desc, q_desc, out_desc}, lp);
}

void scatter_axis(Stream& stream, KernelCache& cache,
                  AddrRef src, AddrRef indices, AddrRef dst,
                  uint32_t outer, uint32_t idx_len, uint32_t dim_size,
                  uint32_t inner_bytes, bool idx_is_i64, AddrRef oob_flag) {
  const char* where = "scatter_axis";
  if (outer == 0u || idx_len == 0u || inner_bytes == 0u) return;
  if (!has_addr(src) || !has_addr(indices) || !has_addr(dst)) {
    throw std::invalid_argument("scatter_axis: null device address");
  }
  check_tpc_dim_i32(outer, where, "outer");
  check_tpc_dim_i32(idx_len, where, "idx_len");
  check_tpc_dim_i32(dim_size, where, "dim_size");
  check_tpc_dim_i32(inner_bytes, where, "inner_bytes");

  const uint64_t src_slice_bytes = static_cast<uint64_t>(idx_len) * inner_bytes;
  const uint64_t dst_slice_bytes = static_cast<uint64_t>(dim_size) * inner_bytes;
  if (src_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
      dst_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument("scatter_axis: outer slice byte stride exceeds uint32 hardware stride");
  }

  const size_t src_bytes = static_cast<size_t>(outer) * src_slice_bytes;
  const size_t dst_bytes = static_cast<size_t>(outer) * dst_slice_bytes;
  const size_t idx_bytes = static_cast<size_t>(idx_len) * (idx_is_i64 ? 8u : 4u);
  stream.require_disjoint(dst, dst_bytes, src, src_bytes);
  stream.require_disjoint(dst, dst_bytes, indices, idx_bytes);

  const uint32_t o_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(dst_slice_bytes, 256ull)));
  const bool can_split = (outer > o_group);
  const bool dst_aligned_256 = can_split && stream.try_require_aligned(dst, 256u);
  const bool check_oob = has_addr(oob_flag);

  TpcLaunchParams lp{};
  lp.grid = {outer, 1u, 1u, 1u, 1u};
  if (dst_aligned_256) {
    const uint32_t num_slabs = div_ceil(outer, o_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.box = {slabs_per_core * o_group, 1u, 1u, 1u, 1u};
  } else {
    lp.box = {outer, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(outer),
      SrfArg(idx_len),
      SrfArg(dim_size),
      SrfArg(inner_bytes),
      SrfArg(idx_is_i64 ? 1u : 0u),
      SrfArg(check_oob ? 1u : 0u),
  };

  const TensorDesc src_desc = TensorDesc::read(src, DType::UINT8, {inner_bytes, idx_len, outer});
  const TensorDesc idx_desc = idx_is_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, idx_len})
      : TensorDesc::read(indices, DType::INT32, {idx_len});
  const TensorDesc dst_desc =
      TensorDesc::read_write(dst, DType::UINT8, {inner_bytes, dim_size, outer})
          .with_accessed_bytes(static_cast<uint64_t>(outer) * idx_len * inner_bytes);
  const TensorDesc oob_desc = check_oob
      ? TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull)
      : TensorDesc::read(dst, DType::INT32, {64u, 1u}).with_accessed_bytes(0ull);
  const TpcKernel& kern = cache.load_aot("common/scatter_axis");
  stream.tpc(kern, {src_desc, idx_desc, dst_desc, oob_desc}, lp);
}

void scatter_add_axis(Stream& stream, KernelCache& cache,
                      AddrRef dst, AddrRef indices, AddrRef src,
                      uint32_t outer, uint32_t dst_dim, uint32_t src_dim, uint32_t inner,
                      DType data_dtype, bool data_is_i64, bool idx_is_i64,
                      AddrRef oob_flag) {
  const char* where = "scatter_add_axis";
  if (outer == 0u || dst_dim == 0u || src_dim == 0u || inner == 0u) return;
  if (!has_addr(dst) || !has_addr(indices) || !has_addr(src)) {
    throw std::invalid_argument("scatter_add_axis: null device address");
  }
  check_tpc_dim_i32(outer, where, "outer");
  check_tpc_dim_i32(dst_dim, where, "dst_dim");
  check_tpc_dim_i32(src_dim, where, "src_dim");
  check_tpc_dim_i32(inner, where, "inner");

  const char* kname = nullptr;
  uint32_t elem_bytes = 0u;
  if (data_is_i64) {
    if (data_dtype != DType::INT32) {
      throw std::invalid_argument("scatter_add_axis: data_is_i64 requires data_dtype == DType::INT32");
    }
    kname = "common/scatter_add_axis_i64";
    elem_bytes = 8u;
  } else {
    switch (data_dtype) {
      case DType::FP32:  kname = "common/scatter_add_axis_f32";  elem_bytes = 4u; break;
      case DType::BF16:  kname = "common/scatter_add_axis_bf16"; elem_bytes = 2u; break;
      case DType::INT32: kname = "common/scatter_add_axis_i32";  elem_bytes = 4u; break;
      default:
        throw std::invalid_argument("scatter_add_axis: supported dtypes are FP32, BF16, INT32, INT64");
    }
  }

  const uint64_t dst_slice_bytes = static_cast<uint64_t>(dst_dim) * inner * elem_bytes;
  const uint64_t src_slice_bytes = static_cast<uint64_t>(src_dim) * inner * elem_bytes;
  const uint64_t idx_slice_bytes = static_cast<uint64_t>(src_dim) * inner * (idx_is_i64 ? 8ull : 4ull);
  if (dst_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
      src_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
      idx_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument("scatter_add_axis: slice byte stride exceeds uint32 hardware stride");
  }

  const size_t dst_bytes = static_cast<size_t>(outer) * dst_slice_bytes;
  const size_t src_bytes = static_cast<size_t>(outer) * src_slice_bytes;
  const size_t idx_bytes = static_cast<size_t>(outer) * idx_slice_bytes;
  stream.require_disjoint(dst, dst_bytes, src, src_bytes);
  stream.require_disjoint(dst, dst_bytes, indices, idx_bytes);

  const uint32_t o_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(dst_slice_bytes, 256ull)));
  const bool split_outer = (outer > o_group) && stream.try_require_aligned(dst, 256u);

  TpcLaunchParams lp{};
  uint32_t cl_mask = 0u;
  uint32_t dst_cl_elem_off = 0u;
  if (split_outer) {
    const uint32_t num_slabs = div_ceil(outer, o_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.grid = {outer, 1u, 1u, 1u, 1u};
    lp.box = {slabs_per_core * o_group, 1u, 1u, 1u, 1u};
  } else {
    uint32_t cl_cores = 1u;
    const uint64_t total_dst_elems = static_cast<uint64_t>(outer) * dst_dim * inner;
    uint32_t dst_byte_off = 0u;
    bool cl_safe = false;
    if (stream.try_require_aligned(dst, 256u)) {
      dst_byte_off = 0u;
      cl_safe = true;
    } else if (!dst.is_patched() && ((dst.addr & (elem_bytes - 1u)) == 0ull)) {
      dst_byte_off = static_cast<uint32_t>(dst.addr & 255ull);
      cl_safe = true;
    }
    if (cl_safe) {
      dst_cl_elem_off = dst_byte_off / elem_bytes;
      if (static_cast<uint64_t>(dst_cl_elem_off) + total_dst_elems <=
          static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t elems_per_cl = 256u / elem_bytes;
        const uint64_t num_cls =
            (static_cast<uint64_t>(dst_cl_elem_off) + total_dst_elems + elems_per_cl - 1ull) /
            elems_per_cl;
        uint32_t p = 1u;
        while ((p << 1u) <= 16u && static_cast<uint64_t>(p << 1u) <= num_cls) {
          p <<= 1u;
        }
        cl_cores = p;
      }
    }
    cl_mask = cl_cores - 1u;
    lp.grid = {cl_cores, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
  }

  const bool check_oob = has_addr(oob_flag);
  lp.srfs = {
      SrfArg(outer),
      SrfArg(dst_dim),
      SrfArg(src_dim),
      SrfArg(inner),
      SrfArg(idx_is_i64 ? 1u : 0u),
      SrfArg(split_outer ? 1u : 0u),
      SrfArg(cl_mask),
      SrfArg(dst_cl_elem_off),
      SrfArg(check_oob ? 1u : 0u),
  };

  // True RMW traffic depends on runtime duplicate/distinct index distribution.
  (void)dst_bytes;
  (void)src_bytes;
  const TensorDesc dst_desc = data_is_i64
      ? TensorDesc::read_write(dst, DType::INT32, {2u, inner, dst_dim, outer})
            .with_dynamic_unknown_bytes()
      : TensorDesc::read_write(dst, data_dtype, {inner, dst_dim, outer})
            .with_dynamic_unknown_bytes();
  const TensorDesc idx_desc = idx_is_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, inner, src_dim, outer})
      : TensorDesc::read(indices, DType::INT32, {inner, src_dim, outer});
  const TensorDesc src_desc = data_is_i64
      ? TensorDesc::read(src, DType::INT32, {2u, inner, src_dim, outer})
      : TensorDesc::read(src, data_dtype, {inner, src_dim, outer});
  const TensorDesc oob_desc = check_oob
      ? TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull)
      : TensorDesc::read(dst, DType::INT32, {64u, 1u}).with_accessed_bytes(0ull);
  const TpcKernel& kern = cache.load_aot(kname);
  stream.tpc(kern, {dst_desc, idx_desc, src_desc, oob_desc}, lp);
}

void gather_axis_block(Stream& stream, KernelCache& cache,
                       AddrRef src, AddrRef indices, AddrRef dst,
                       uint32_t outer, uint32_t src_dim, uint32_t out_dim,
                       uint32_t inner_bytes, bool idx_is_i64, AddrRef oob_flag) {
  const char* where = "gather_axis_block";
  if (outer == 0u || out_dim == 0u || inner_bytes == 0u) return;
  if (!has_addr(src) || !has_addr(indices) || !has_addr(dst)) {
    throw std::invalid_argument("gather_axis_block: null device address");
  }
  check_tpc_dim_i32(outer, where, "outer");
  check_tpc_dim_i32(src_dim, where, "src_dim");
  check_tpc_dim_i32(out_dim, where, "out_dim");
  check_tpc_dim_i32(inner_bytes, where, "inner_bytes");

  const uint64_t src_slice_bytes = static_cast<uint64_t>(src_dim) * inner_bytes;
  const uint64_t dst_slice_bytes = static_cast<uint64_t>(out_dim) * inner_bytes;
  if (src_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
      dst_slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument("gather_axis_block: outer slice byte stride exceeds uint32 hardware stride");
  }

  const size_t src_bytes = static_cast<size_t>(outer) * src_slice_bytes;
  const size_t dst_bytes = static_cast<size_t>(outer) * dst_slice_bytes;
  const size_t idx_bytes = static_cast<size_t>(outer) * out_dim * (idx_is_i64 ? 8u : 4u);
  stream.require_disjoint(dst, dst_bytes, src, src_bytes);
  stream.require_disjoint(dst, dst_bytes, indices, idx_bytes);

  const uint32_t o_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(dst_slice_bytes, 256ull)));
  const bool can_split = (outer > o_group);
  const bool dst_aligned_256 = can_split && stream.try_require_aligned(dst, 256u);
  const bool check_oob = has_addr(oob_flag);

  TpcLaunchParams lp{};
  lp.grid = {outer, 1u, 1u, 1u, 1u};
  if (dst_aligned_256) {
    const uint32_t num_slabs = div_ceil(outer, o_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.box = {slabs_per_core * o_group, 1u, 1u, 1u, 1u};
  } else {
    lp.box = {outer, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(outer),
      SrfArg(src_dim),
      SrfArg(out_dim),
      SrfArg(inner_bytes),
      SrfArg(idx_is_i64 ? 1u : 0u),
      SrfArg(check_oob ? 1u : 0u),
  };

  const TensorDesc src_desc =
      TensorDesc::read(src, DType::UINT8, {inner_bytes, src_dim, outer})
          .with_accessed_bytes(static_cast<uint64_t>(outer) * out_dim * inner_bytes);
  const TensorDesc idx_desc = idx_is_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, out_dim, outer})
      : TensorDesc::read(indices, DType::INT32, {out_dim, outer});
  const TensorDesc dst_desc = TensorDesc::write(dst, DType::UINT8, {inner_bytes, out_dim, outer});
  const TensorDesc oob_desc = check_oob
      ? TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull)
      : TensorDesc::read(dst, DType::INT32, {64u, 1u}).with_accessed_bytes(0ull);
  const TpcKernel& kern = cache.load_aot("common/gather_axis_block");
  stream.tpc(kern, {src_desc, idx_desc, dst_desc, oob_desc}, lp);
}

void bcast_row_u64(Stream& stream, KernelCache& cache,
                   AddrRef src, AddrRef dst,
                   uint32_t rows, uint32_t cols) {
  const char* where = "bcast_row_u64";
  if (rows == 0u || cols == 0u) return;
  if (!has_addr(src) || !has_addr(dst)) {
    throw std::invalid_argument("bcast_row_u64: null device address");
  }
  check_tpc_dim_i32(static_cast<uint64_t>(rows) * 2ull, where, "2 * rows");
  check_tpc_dim_i32(static_cast<uint64_t>(cols) * 2ull, where, "2 * cols");

  const uint64_t total_u64 = static_cast<uint64_t>(rows) * cols;
  const size_t src_bytes = static_cast<size_t>(rows) * 8u;
  const size_t dst_bytes = static_cast<size_t>(total_u64) * 8u;
  stream.require_disjoint(dst, dst_bytes, src, src_bytes);

  const TensorDesc src_desc = TensorDesc::read(src, DType::INT32, {rows * 2u});

  // Packed 256B-coalesced path for small power-of-2 cols in {2, 4, 8, 16} when 2*R*C fits i32.
  uint32_t shift_2c = 0u;
  bool use_packed = false;
  if ((cols == 2u || cols == 4u || cols == 8u || cols == 16u) &&
      total_u64 * 2ull <= static_cast<uint64_t>(kMaxTpcDimI32)) {
    use_packed = true;
    for (uint32_t t = cols * 2u; t > 1u; t >>= 1u) ++shift_2c;
  }

  const std::string key = use_packed
      ? ("common_bcast_row_u64_packed_s" + std::to_string(shift_2c) + "_v1")
      : std::string("common_bcast_row_u64_2d_v1");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [use_packed, shift_2c]() {
    return vliw::emit_bcast_row_u64_vliw(use_packed, shift_2c);
  });

  TpcLaunchParams lp{};
  if (use_packed) {
    const uint32_t P = 64u >> shift_2c;
    const uint32_t num_chunks = div_ceil(rows, P);
    const bool dst_aligned_256 = stream.try_require_aligned(dst, 256u);
    if (dst_aligned_256) {
      lp = make_row_launch(num_chunks);
    } else {
      lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
      lp.box  = {num_chunks, 1u, 1u, 1u, 1u};
    }
    lp.srfs = {SrfArg(rows), SrfArg(cols)};
    const TensorDesc dst_desc = TensorDesc::write(
        dst, DType::INT32, {static_cast<uint32_t>(total_u64 * 2ull)});
    stream.tpc(kern, {src_desc, dst_desc}, lp);
    return;
  }

  const uint64_t row_bytes = static_cast<uint64_t>(cols) * 8ull;
  const uint32_t r_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(row_bytes, 256ull)));
  const bool can_split = (rows > r_group);
  const bool dst_aligned_256 = can_split && stream.try_require_aligned(dst, 256u);
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  if (dst_aligned_256) {
    const uint32_t num_slabs = div_ceil(rows, r_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(num_slabs, kNumTpcCores));
    lp.box = {slabs_per_core * r_group, 1u, 1u, 1u, 1u};
  } else {
    lp.box = {rows, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(rows), SrfArg(cols)};
  const TensorDesc dst_desc = TensorDesc::write(dst, DType::INT32, {cols * 2u, rows});
  stream.tpc(kern, {src_desc, dst_desc}, lp);
}

void byte_logic_1d(Stream& stream, KernelCache& cache,
                   AddrRef a, AddrRef b, AddrRef out,
                   uint32_t num_elems, ByteLogicOp op) {
  const char* where = "byte_logic_1d";
  if (num_elems == 0u) return;
  check_tpc_dim_i32(num_elems, where, "num_elems");
  const bool unary = (op == ByteLogicOp::BoolNot);
  if (!has_addr(a) || !has_addr(out) || (!unary && !has_addr(b))) {
    throw std::invalid_argument("byte_logic_1d: null device address");
  }
  const bool inplace_a = same_addr(out, a);
  const bool inplace_b = !unary && same_addr(out, b);
  if (!inplace_a) stream.require_disjoint(out, num_elems, a, num_elems);
  if (!unary && !inplace_b) stream.require_disjoint(out, num_elems, b, num_elems);

  const TpcKernel& kern = cache.load_aot("common/bool_u8_1d");
  const TensorDesc a_desc = TensorDesc::read(a, DType::UINT8, {num_elems});
  const TensorDesc b_desc = unary
      ? TensorDesc::read(a, DType::UINT8, {1u})
      : TensorDesc::read(b, DType::UINT8, {num_elems});
  const TensorDesc o_desc = TensorDesc::contiguous(
      out, DType::UINT8, (inplace_a || inplace_b) ? Access::ReadWrite : Access::Write,
      {num_elems});

  const uint32_t vec_blocks = div_ceil(num_elems, 256u);
  TpcLaunchParams lp{};
  if (vec_blocks > 1u && stream.try_require_aligned(out, 256u)) {
    lp = make_row_launch(vec_blocks);
  } else {
    lp.grid = {vec_blocks, 1u, 1u, 1u, 1u};
    lp.box  = {vec_blocks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(num_elems), SrfArg(static_cast<uint32_t>(op))};
  stream.tpc(kern, {a_desc, b_desc, o_desc}, lp);
}

void byte_logic_row_bcast(Stream& stream, KernelCache& cache,
                          AddrRef a, AddrRef b, AddrRef out,
                          uint32_t rows, uint32_t cols, ByteLogicOp op) {
  const char* where = "byte_logic_row_bcast";
  if (rows == 0u || cols == 0u) return;
  if (op == ByteLogicOp::BoolNot) {
    throw std::invalid_argument("byte_logic_row_bcast: BoolNot is unary; use byte_logic_1d");
  }
  const uint64_t total64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  check_tpc_dim_i32(total64, where, "rows * cols");
  if (!has_addr(a) || !has_addr(b) || !has_addr(out)) {
    throw std::invalid_argument("byte_logic_row_bcast: null device address");
  }
  const uint32_t total = static_cast<uint32_t>(total64);
  const bool inplace_a = same_addr(out, a);
  if (!inplace_a) stream.require_disjoint(out, total, a, total);
  stream.require_disjoint(out, total, b, rows);

  const TpcKernel& kern = cache.load_aot("common/bool_u8_row_bcast");
  const TensorDesc a_desc = TensorDesc::read(a, DType::UINT8, {total});
  const TensorDesc b_desc = TensorDesc::read(b, DType::UINT8, {rows});
  const TensorDesc o_desc = TensorDesc::contiguous(
      out, DType::UINT8, inplace_a ? Access::ReadWrite : Access::Write, {total});

  uint32_t r_group = static_cast<uint32_t>(
      256ull / std::max<uint64_t>(1ull, std::gcd<uint64_t>(cols, 256ull)));
  if (cols == 8u || cols == 4u) r_group = std::max(r_group, 64u);
  else if (cols == 16u) r_group = std::max(r_group, 32u);

  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  if (rows > r_group && stream.try_require_aligned(out, 256u)) {
    const uint32_t slabs = div_ceil(rows, r_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(slabs, kNumTpcCores));
    lp.box = {slabs_per_core * r_group, 1u, 1u, 1u, 1u};
  } else {
    lp.box = {rows, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(rows), SrfArg(cols), SrfArg(static_cast<uint32_t>(op))};
  stream.tpc(kern, {a_desc, b_desc, o_desc}, lp);
}

void row_reduce_small_k(Stream& stream, KernelCache& cache,
                        AddrRef in, AddrRef out,
                        uint32_t rows, uint32_t cols,
                        DType dtype, ReduceSmallKOp op) {
  const char* where = "row_reduce_small_k";
  if (rows == 0u) return;
  if (cols != 4u && cols != 8u && cols != 16u) {
    throw std::invalid_argument("row_reduce_small_k: cols must be 4, 8, or 16");
  }
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("row_reduce_small_k: dtype must be FP32 or BF16");
  }
  const uint64_t total64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  check_tpc_dim_i32(total64, where, "rows * cols");
  if (!has_addr(in) || !has_addr(out)) {
    throw std::invalid_argument("row_reduce_small_k: null device address");
  }
  const size_t esz = dtype_size(dtype);
  stream.require_disjoint(out, static_cast<size_t>(rows) * esz,
                          in, static_cast<size_t>(total64) * esz);

  const TpcKernel& kern = cache.load_aot("common/reduce_small_k");
  const TensorDesc in_desc  = TensorDesc::read(in, dtype, {static_cast<uint32_t>(total64)});
  const TensorDesc out_desc = TensorDesc::write(out, dtype, {rows});

  const uint32_t r_group = (dtype == DType::BF16) ? 128u : 64u;
  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  if (rows > r_group && stream.try_require_aligned(out, 256u)) {
    const uint32_t slabs = div_ceil(rows, r_group);
    const uint32_t slabs_per_core = std::max(1u, div_ceil(slabs, kNumTpcCores));
    lp.box = {slabs_per_core * r_group, 1u, 1u, 1u, 1u};
  } else {
    lp.box = {rows, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(rows), SrfArg(cols), SrfArg(static_cast<uint32_t>(op)),
             SrfArg(dtype == DType::BF16 ? 1u : 0u)};
  stream.tpc(kern, {in_desc, out_desc}, lp);
}

void fp4_fake_quant(Stream& stream, KernelCache& cache,
                    AddrRef src, AddrRef dst,
                    uint32_t num_elems, DType dtype, uint32_t scale_mode) {
  const char* where = "fp4_fake_quant";
  if (num_elems == 0u) return;
  if (dtype != DType::BF16 && dtype != DType::FP32) {
    throw std::invalid_argument("fp4_fake_quant: dtype must be BF16 or FP32");
  }
  if (scale_mode > 1u) {
    throw std::invalid_argument("fp4_fake_quant: scale_mode must be 0 (UE8M0-32) or 1 (E4M3FN-16)");
  }
  const uint32_t block_size = (scale_mode == 0u) ? 32u : 16u;
  if ((num_elems % block_size) != 0u) {
    throw std::invalid_argument("fp4_fake_quant: num_elems must be a multiple of block_size");
  }
  check_tpc_dim_i32(num_elems, where, "num_elems");
  if (!has_addr(src) || !has_addr(dst)) {
    throw std::invalid_argument("fp4_fake_quant: null device address");
  }
  const size_t nbytes = static_cast<size_t>(num_elems) * dtype_size(dtype);
  const bool inplace = same_addr(src, dst);
  if (!inplace) {
    stream.require_disjoint(dst, nbytes, src, nbytes);
  }
  const bool is_bf16 = (dtype == DType::BF16);
  const TpcKernel& kern = cache.load_aot(
      is_bf16 ? "quant/fp4_fake_quant_bf16" : "quant/fp4_fake_quant_f32");
  const TensorDesc src_desc = TensorDesc::read(src, dtype, {num_elems});
  const TensorDesc dst_desc = TensorDesc::contiguous(
      dst, dtype, inplace ? Access::ReadWrite : Access::Write, {num_elems});
  const uint32_t elems_per_chunk = is_bf16 ? 128u : 64u;
  const uint32_t num_chunks = div_ceil(num_elems, elems_per_chunk);
  TpcLaunchParams lp{};
  lp.grid = {num_chunks, 1u, 1u, 1u, 1u};
  if (num_chunks > 1u && stream.try_require_aligned(dst, 256u)) {
    lp.box = {std::max(1u, div_ceil(num_chunks, kNumTpcCores)), 1u, 1u, 1u, 1u};
  } else {
    lp.box = {num_chunks, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(num_elems), SrfArg(scale_mode)};
  stream.tpc(kern, {src_desc, dst_desc}, lp);
}

void logits_bias_sample_partial(Stream& stream, KernelCache& cache,
                                AddrRef base_logits, AddrRef bias,
                                AddrRef temperatures, AddrRef offset_buf,
                                AddrRef logits_out, AddrRef partials,
                                uint32_t rows, uint32_t width, uint32_t padded,
                                uint32_t vocab_start, uint32_t parts,
                                uint64_t key, uint32_t step,
                                DType base_dtype, DType bias_dtype, DType step_dtype,
                                bool has_bias, bool store_logits,
                                bool do_select, bool sample_enabled) {
  const char* where = "logits_bias_sample_partial";
  if (rows == 0u || padded == 0u) return;
  if (width > padded) {
    throw std::invalid_argument("logits_bias_sample_partial: width > padded");
  }
  if ((vocab_start % 4u) != 0u) {
    throw std::invalid_argument("logits_bias_sample_partial: vocab_start must be multiple of 4");
  }
  if (parts == 0u) {
    throw std::invalid_argument("logits_bias_sample_partial: parts must be >= 1");
  }
  if ((base_dtype != DType::BF16 && base_dtype != DType::FP32) ||
      (bias_dtype != DType::BF16 && bias_dtype != DType::FP32) ||
      (step_dtype != DType::BF16 && step_dtype != DType::FP32)) {
    throw std::invalid_argument("logits_bias_sample_partial: dtypes must be BF16 or FP32");
  }
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(padded, where, "padded");
  check_tpc_dim_i32(parts, where, "parts");
  if (!has_addr(base_logits)) {
    throw std::invalid_argument("logits_bias_sample_partial: null base_logits");
  }
  if (has_bias && width > 0u && !has_addr(bias)) {
    throw std::invalid_argument("logits_bias_sample_partial: null bias");
  }
  if (sample_enabled && (!has_addr(temperatures) || !has_addr(offset_buf))) {
    throw std::invalid_argument("logits_bias_sample_partial: null temperatures or offset_buf");
  }
  if (store_logits && !has_addr(logits_out)) {
    throw std::invalid_argument("logits_bias_sample_partial: null logits_out");
  }
  if (do_select && !has_addr(partials)) {
    throw std::invalid_argument("logits_bias_sample_partial: null partials");
  }
  if (!store_logits && !do_select) return;

  const size_t base_bytes = static_cast<size_t>(rows) * padded * dtype_size(base_dtype);
  const size_t bias_bytes =
      (has_bias && width > 0u) ? static_cast<size_t>(rows) * width * dtype_size(bias_dtype) : 0u;
  const size_t out_bytes =
      store_logits ? static_cast<size_t>(rows) * padded * dtype_size(step_dtype) : 0u;
  const size_t part_bytes =
      do_select ? static_cast<size_t>(rows) * parts * 64u * sizeof(float) : 0u;
  if (store_logits && !same_addr(logits_out, base_logits)) {
    stream.require_disjoint(logits_out, out_bytes, base_logits, base_bytes);
  }
  if (store_logits && has_bias && width > 0u) {
    stream.require_disjoint(logits_out, out_bytes, bias, bias_bytes);
  }
  if (do_select) {
    stream.require_disjoint(partials, part_bytes, base_logits, base_bytes);
    if (has_bias && width > 0u) stream.require_disjoint(partials, part_bytes, bias, bias_bytes);
    if (store_logits) stream.require_disjoint(partials, part_bytes, logits_out, out_bytes);
  }

  const TensorDesc base_d = TensorDesc::read(base_logits, base_dtype, {padded, rows});
  const TensorDesc bias_d = (has_bias && width > 0u)
      ? TensorDesc::read(bias, bias_dtype, {width, rows})
      : TensorDesc::read(base_logits, bias_dtype, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc temp_d = sample_enabled
      ? TensorDesc::read(temperatures, DType::FP32, {rows})
      : TensorDesc::read(base_logits, DType::FP32, {1u}).with_accessed_bytes(0ull);
  const TensorDesc off_d = sample_enabled
      ? TensorDesc::read(offset_buf, DType::INT32, {2u})
      : TensorDesc::read(base_logits, DType::INT32, {1u}).with_accessed_bytes(0ull);
  const TensorDesc out_d = store_logits
      ? TensorDesc::contiguous(
            logits_out, step_dtype,
            same_addr(logits_out, base_logits) ? Access::ReadWrite : Access::Write,
            {padded, rows})
      : TensorDesc::read(base_logits, step_dtype, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc part_d = do_select
      ? TensorDesc::write(partials, DType::FP32, {64u, parts, rows})
      : TensorDesc::read(base_logits, DType::FP32, {1u, 1u, 1u}).with_accessed_bytes(0ull);

  const uint32_t total_blocks = div_ceil(padded, 256u);
  const uint32_t blocks_per_part = std::max(1u, div_ceil(total_blocks, parts));
  TpcLaunchParams lp{};
  if (store_logits) {
    const bool aligned = stream.try_require_aligned(logits_out, 256u);
    const size_t row_bytes = static_cast<size_t>(padded) * dtype_size(step_dtype);
    if (rows == 1u) {
      lp.grid = {parts, 1u, 1u, 1u, 1u};
      lp.box = {aligned ? std::max(1u, div_ceil(parts, kNumTpcCores)) : parts, 1u, 1u, 1u, 1u};
    } else if (aligned && (row_bytes % 256u) == 0u) {
      lp = make_2d_tile_launch(parts, rows);
    } else if (aligned) {
      lp.grid = {parts, rows, 1u, 1u, 1u};
      lp.box = {parts, make_cacheline_row_launch(rows, {out_d}).box[0], 1u, 1u, 1u};
    } else {
      lp.grid = {parts, rows, 1u, 1u, 1u};
      lp.box = {parts, rows, 1u, 1u, 1u};
    }
  } else {
    lp = make_2d_tile_launch(parts, rows);
  }

  const uint32_t flags =
      ((has_bias && width > 0u) ? 1u : 0u) |
      ((bias_dtype == DType::BF16) ? 2u : 0u) |
      ((step_dtype == DType::BF16) ? 4u : 0u) |
      (store_logits ? 8u : 0u) |
      (do_select ? 16u : 0u) |
      (sample_enabled ? 32u : 0u);
  lp.srfs = {
      SrfArg(rows), SrfArg(width), SrfArg(padded), SrfArg(vocab_start),
      SrfArg(blocks_per_part),
      SrfArg(static_cast<uint32_t>(key & 0xFFFFFFFFull)),
      SrfArg(static_cast<uint32_t>((key >> 32u) & 0xFFFFFFFFull)),
      SrfArg(step), SrfArg(flags),
  };
  const TpcKernel& kern = cache.load_aot(
      base_dtype == DType::BF16 ? "sampling/philox_gumbel_partial_bf16"
                                : "sampling/philox_gumbel_partial_f32");
  stream.tpc(kern, {base_d, bias_d, temp_d, off_d, out_d, part_d}, lp);
}

void logits_bias_sample_finish(Stream& stream, KernelCache& cache,
                               AddrRef gathered, AddrRef result,
                               uint32_t rows, uint32_t parts, uint32_t world) {
  const char* where = "logits_bias_sample_finish";
  if (rows == 0u) return;
  if (parts == 0u || world == 0u) {
    throw std::invalid_argument("logits_bias_sample_finish: parts and world must be >= 1");
  }
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(parts, where, "parts");
  check_tpc_dim_i32(world, where, "world");
  if (!has_addr(gathered) || !has_addr(result)) {
    throw std::invalid_argument("logits_bias_sample_finish: null device address");
  }
  const size_t in_bytes = static_cast<size_t>(world) * rows * parts * 64u * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(rows) * sizeof(int64_t);
  stream.require_disjoint(result, out_bytes, gathered, in_bytes);

  const TpcKernel& kern = cache.load_aot("sampling/philox_gumbel_finish");
  const TensorDesc g_d = TensorDesc::read(gathered, DType::FP32, {64u, parts, rows, world});
  const TensorDesc r_d = TensorDesc::write(result, DType::INT32, {2u, rows});
  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  if (rows > 32u && stream.try_require_aligned(result, 256u)) {
    const uint32_t slabs = div_ceil(rows, 32u);
    lp.box = {std::max(1u, div_ceil(slabs, kNumTpcCores)) * 32u, 1u, 1u, 1u, 1u};
  } else {
    lp.box = {rows, 1u, 1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(rows), SrfArg(parts), SrfArg(world)};
  stream.tpc(kern, {g_d, r_d}, lp);
}

}  // namespace gaudirt::ops
