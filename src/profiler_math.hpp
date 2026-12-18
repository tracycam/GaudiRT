// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 hardware timeline, Fork-Join overlap, and roofline accounting engine
// for StreamProfiler (zero vendor/kernel dependencies; host-unit-testable).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gaudirt/mme_desc.hpp"
#include "gaudirt/profiler.hpp"
#include "gaudirt/types.hpp"
#include "runtime_guards.hpp"

namespace gaudirt::detail {

// Published Gaudi2 physical hardware ceilings derived from HardwareSpec (single truth).
inline constexpr HardwareSpec kGaudi2HwSpec = HardwareSpec::gaudi2();
inline constexpr double kGaudi2PeakBf16Tflops = kGaudi2HwSpec.mme_bf16_peak_flops_per_sec * 1e-12;
inline constexpr double kGaudi2PeakFp16Tflops = kGaudi2HwSpec.mme_bf16_peak_flops_per_sec * 1e-12;
inline constexpr double kGaudi2PeakFp8Tflops  = kGaudi2HwSpec.mme_fp8_peak_flops_per_sec * 1e-12;
inline constexpr double kGaudi2PeakHbmGbs     = kGaudi2HwSpec.hbm_peak_bytes_per_sec * 1e-9;

struct HwWorkMetrics {
  uint64_t bf16_flops = 0;
  uint64_t fp16_flops = 0;
  uint64_t fp8_flops = 0;
  uint64_t mme_hbm_bytes = 0;
  uint64_t tpc_hbm_bytes = 0;
  uint64_t edma_hbm_bytes = 0;
  uint64_t known_hbm_ops = 0;
  uint64_t unknown_hbm_ops = 0;
  uint64_t known_mme_ops = 0;
  uint64_t unknown_dtype_mme_ops = 0;
  uint64_t predicated_executed_mme_ops = 0;
  uint64_t predicated_skipped_mme_ops = 0;
  uint64_t predicated_unknown_mme_ops = 0;
  uint64_t predicated_max_bf16_flops = 0;
  uint64_t predicated_max_fp16_flops = 0;
  uint64_t predicated_max_fp8_flops = 0;

  HwWorkMetrics& operator+=(const HwWorkMetrics& o) noexcept {
    bf16_flops += o.bf16_flops;
    fp16_flops += o.fp16_flops;
    fp8_flops += o.fp8_flops;
    mme_hbm_bytes += o.mme_hbm_bytes;
    tpc_hbm_bytes += o.tpc_hbm_bytes;
    edma_hbm_bytes += o.edma_hbm_bytes;
    known_hbm_ops += o.known_hbm_ops;
    unknown_hbm_ops += o.unknown_hbm_ops;
    known_mme_ops += o.known_mme_ops;
    unknown_dtype_mme_ops += o.unknown_dtype_mme_ops;
    predicated_executed_mme_ops += o.predicated_executed_mme_ops;
    predicated_skipped_mme_ops += o.predicated_skipped_mme_ops;
    predicated_unknown_mme_ops += o.predicated_unknown_mme_ops;
    predicated_max_bf16_flops += o.predicated_max_bf16_flops;
    predicated_max_fp16_flops += o.predicated_max_fp16_flops;
    predicated_max_fp8_flops += o.predicated_max_fp8_flops;
    return *this;
  }

  constexpr uint64_t total_flops() const noexcept { return bf16_flops + fp16_flops + fp8_flops; }
  constexpr uint64_t total_hbm_bytes() const noexcept {
    return mme_hbm_bytes + tpc_hbm_bytes + edma_hbm_bytes;
  }
};

inline constexpr bool is_sram_addr(uint64_t addr, uint64_t sram_base,
                                   uint64_t sram_size) noexcept {
  if (sram_size == 0ull || addr == 0ull) return false;
  return addr >= sram_base && (addr - sram_base) < sram_size;
}

inline bool is_sram_ref(const AddrRef& ref, uint64_t sram_base,
                        uint64_t sram_size) noexcept {
  if (ref.is_patched()) return false;
  return is_sram_addr(ref.addr, sram_base, sram_size);
}

inline bool resolve_patch_addr_val(uint32_t patch_id, int64_t patch_offset,
                                   const std::vector<uint64_t>& patch_bases,
                                   uint64_t& va_out) noexcept {
  if (patch_id == 0u || patch_id >= patch_bases.size()) return false;
  const uint64_t base = patch_bases[patch_id];
  if (base == 0ull) return false;
  if (patch_offset < 0) {
    const uint64_t mag = 0ull - static_cast<uint64_t>(patch_offset);
    if (mag > base) return false;
    va_out = base - mag;
  } else {
    const uint64_t pos = static_cast<uint64_t>(patch_offset);
    if (base > std::numeric_limits<uint64_t>::max() - pos) return false;
    va_out = base + pos;
  }
  return true;
}

inline bool is_sram_ref_resolved(const AddrRef& ref,
                                 const std::vector<uint64_t>* patch_bases,
                                 uint64_t sram_base,
                                 uint64_t sram_size) noexcept {
  if (ref.is_patched()) {
    uint64_t va = 0ull;
    if (!patch_bases || !resolve_patch_addr_val(ref.patch_id, ref.patch_offset, *patch_bases, va)) {
      return false;
    }
    return is_sram_addr(va, sram_base, sram_size);
  }
  return is_sram_addr(ref.addr, sram_base, sram_size);
}

inline bool compute_gemm_operand_bytes(const GemmParams& params,
                                       uint64_t& a_bytes,
                                       uint64_t& b_bytes,
                                       uint64_t& c_bytes) noexcept {
  const uint64_t in_esz = static_cast<uint64_t>(dtype_size_or_zero(params.dtype_in));
  const uint64_t out_esz = static_cast<uint64_t>(dtype_size_or_zero(params.dtype_out));
  if (in_esz == 0ull || out_esz == 0ull) return false;
  const uint64_t b = std::max<uint64_t>(params.batch, 1ull);
  const uint64_t m = params.M;
  const uint64_t n = params.N;
  const uint64_t k = params.K;
  const uint64_t a_batches = (b > 1ull && params.stride_a == 0) ? 1ull : b;
  const uint64_t b_batches = (b > 1ull && params.stride_b == 0) ? 1ull : b;
  uint64_t mk = 0ull, kn = 0ull, mn = 0ull;
  uint64_t ab = 0ull, bb = 0ull, cb = 0ull, cb2 = 0ull;
  if (!checked_mul_u64_val(m, k, mk) || !checked_mul_u64_val(a_batches, mk, ab) ||
      !checked_mul_u64_val(ab, in_esz, a_bytes)) {
    return false;
  }
  if (!checked_mul_u64_val(k, n, kn) || !checked_mul_u64_val(b_batches, kn, bb) ||
      !checked_mul_u64_val(bb, in_esz, b_bytes)) {
    return false;
  }
  if (!checked_mul_u64_val(m, n, mn) || !checked_mul_u64_val(b, mn, cb) ||
      !checked_mul_u64_val(cb, out_esz, cb2) ||
      !checked_mul_u64_val(cb2, params.accumulate ? 2ull : 1ull, c_bytes)) {
    return false;
  }
  return true;
}

inline HwWorkMetrics compute_gemm_work(const GemmParams& params,
                                       uint64_t sram_base,
                                       uint64_t sram_size) noexcept {
  HwWorkMetrics w{};
  const uint64_t b = std::max<uint64_t>(params.batch, 1ull);
  const uint64_t m = params.M;
  const uint64_t n = params.N;
  const uint64_t k = params.K;
  uint64_t t1 = 0ull, t2 = 0ull, t3 = 0ull, flops = 0ull;
  const bool flops_ok =
      checked_mul_u64_val(2ull, b, t1) && checked_mul_u64_val(t1, m, t2) &&
      checked_mul_u64_val(t2, n, t3) && checked_mul_u64_val(t3, k, flops);
  const bool is_fp8 =
      (params.dtype_in == DType::FP8_143 || params.dtype_in == DType::FP8_152);
  const bool is_bf16_or_fp16 =
      (params.dtype_in == DType::BF16 || params.dtype_in == DType::FP16);
  if (!flops_ok || (!is_fp8 && !is_bf16_or_fp16)) {
    w.unknown_dtype_mme_ops = 1u;
    w.unknown_hbm_ops = 1u;
    return w;
  }
  if (is_fp8) {
    w.fp8_flops = flops;
  } else if (params.dtype_in == DType::FP16) {
    w.fp16_flops = flops;
  } else {
    w.bf16_flops = flops;
  }

  uint64_t a_bytes = 0ull, b_bytes = 0ull, c_bytes = 0ull;
  if (!compute_gemm_operand_bytes(params, a_bytes, b_bytes, c_bytes)) {
    w.unknown_hbm_ops = 1u;
    w.known_mme_ops = 1u;
    return w;
  }
  uint64_t hbm = 0ull;
  if (!is_sram_ref(params.addr_a, sram_base, sram_size) && !checked_add_u64_val(hbm, a_bytes, hbm)) {
    w.unknown_hbm_ops = 1u;
    w.known_mme_ops = 1u;
    return w;
  }
  if (!is_sram_ref(params.addr_b, sram_base, sram_size) && !checked_add_u64_val(hbm, b_bytes, hbm)) {
    w.unknown_hbm_ops = 1u;
    w.known_mme_ops = 1u;
    return w;
  }
  if (!is_sram_ref(params.addr_c, sram_base, sram_size) && !checked_add_u64_val(hbm, c_bytes, hbm)) {
    w.unknown_hbm_ops = 1u;
    w.known_mme_ops = 1u;
    return w;
  }
  w.mme_hbm_bytes = hbm;
  w.known_hbm_ops = 1u;
  w.known_mme_ops = 1u;
  return w;
}

struct TpcHbmWork {
  uint64_t bytes = 0;
  bool unknown = false;
};

enum class HbmEngine : uint8_t { Mme = 0, Tpc = 1, Edma = 2 };

struct PatchedHbmTerm {
  uint32_t patch_id = 0;
  int64_t patch_offset = 0;
  uint64_t bytes = 0;
  HbmEngine engine = HbmEngine::Mme;
  bool is_dynamic_unknown = false;
};

struct PatchedTpcOpWork {
  bool has_fixed_unknown = false;
  uint64_t fixed_hbm_bytes = 0;
  uint32_t term_begin = 0;
  uint32_t term_count = 0;
};

struct PatchedWorkPlan {
  // Patched MME/EDMA operands (counted as HBM in compile-time base `work`;
  // subtracted at launch iff their resolved PatchSlot address lies in SRAM).
  std::vector<PatchedHbmTerm> flat_terms;
  // Unconditional TPC ops with >=1 patched operand (deferred from compile-time `work`
  // so launch-time resolution also turns SRAM-bound DynamicUnknown operands back to known).
  std::vector<PatchedHbmTerm> tpc_terms;
  std::vector<PatchedTpcOpWork> tpc_ops;

  bool empty() const noexcept { return flat_terms.empty() && tpc_ops.empty(); }

  void append(const PatchedWorkPlan& o) {
    if (!o.flat_terms.empty()) {
      flat_terms.insert(flat_terms.end(), o.flat_terms.begin(), o.flat_terms.end());
    }
    if (!o.tpc_ops.empty()) {
      const uint32_t base = static_cast<uint32_t>(tpc_terms.size());
      tpc_terms.insert(tpc_terms.end(), o.tpc_terms.begin(), o.tpc_terms.end());
      tpc_ops.reserve(tpc_ops.size() + o.tpc_ops.size());
      for (auto op : o.tpc_ops) {
        op.term_begin += base;
        tpc_ops.push_back(op);
      }
    }
  }
};

inline bool same_tensor_addr_identity(const AddrRef& a, const AddrRef& b) noexcept {
  if (a.is_patched() != b.is_patched()) return false;
  if (a.is_patched()) {
    return a.graph_id == b.graph_id && a.patch_id == b.patch_id &&
           a.patch_offset == b.patch_offset;
  }
  return a.addr == b.addr;
}

inline bool compute_tpc_tensor_logical_bytes(const TensorDesc& t, uint64_t& out) noexcept {
  const uint64_t esz = static_cast<uint64_t>(dtype_size_or_zero(t.dtype));
  if (esz == 0ull) return false;
  uint64_t elems = 1ull;
  const uint32_t nd = std::min<uint32_t>(t.ndims, 5u);
  for (uint32_t i = 0u; i < nd; ++i) {
    if (t.dims[i] == 0u) {
      out = 0ull;
      return true;
    }
    // Stride-0 dimensions broadcast a single backing slice; never multiply HBM bytes by dim.
    if (t.strides[i] == 0u) continue;
    if (!checked_mul_u64_val(elems, static_cast<uint64_t>(t.dims[i]), elems)) {
      return false;
    }
  }
  return checked_mul_u64_val(elems, esz, out);
}

inline bool compute_tpc_tensor_term_bytes(const TensorDesc& t,
                                          size_t idx,
                                          const std::vector<TensorDesc>& tensors,
                                          uint64_t* read_logical_cache,
                                          uint8_t* read_used_mask,
                                          uint64_t& bytes_out) noexcept {
  if (t.hbm_bytes_mode == HbmBytesMode::ExactHint) {
    bytes_out = t.accessed_bytes_hint;
    return true;
  }
  uint64_t logical = 0ull;
  if (!compute_tpc_tensor_logical_bytes(t, logical)) return false;
  if (t.access == Access::ReadWrite) {
    // Deduplicate in-place Read + ReadWrite pairs sharing identical address & logical size
    // so in-place TPC ops count 2x (1 read + 1 write) instead of 3x.
    bool aliased_read = false;
    const size_t n = tensors.size();
    for (size_t j = 0u; j < n; ++j) {
      if (j == idx || (read_used_mask && read_used_mask[j] != 0u)) continue;
      const auto& u = tensors[j];
      if (u.access != Access::Read) continue;
      if (u.hbm_bytes_mode != HbmBytesMode::DenseDescriptor) {
        continue;
      }
      if (!same_tensor_addr_identity(u.addr, t.addr)) continue;
      uint64_t u_log = 0ull;
      if (read_logical_cache && read_logical_cache[j] != UINT64_MAX) {
        u_log = read_logical_cache[j];
      } else {
        if (!compute_tpc_tensor_logical_bytes(u, u_log)) continue;
        if (read_logical_cache && u_log != UINT64_MAX) read_logical_cache[j] = u_log;
      }
      if (u_log == logical) {
        aliased_read = true;
        if (read_used_mask) read_used_mask[j] = 1u;
        break;
      }
    }
    if (aliased_read) {
      bytes_out = logical;
      return true;
    }
    return checked_mul_u64_val(logical, 2ull, bytes_out);
  }
  bytes_out = logical;
  return true;
}

inline TpcHbmWork compute_tpc_hbm_work(const std::vector<TensorDesc>& tensors,
                                       uint64_t sram_base,
                                       uint64_t sram_size) noexcept {
  constexpr size_t kStackCap = 32u;
  uint64_t stack_cache[kStackCap];
  uint8_t stack_used[kStackCap]{};
  const bool use_stack = tensors.size() <= kStackCap;
  if (use_stack) {
    std::fill_n(stack_cache, tensors.size(), UINT64_MAX);
  }
  uint64_t* cache_ptr = use_stack ? stack_cache : nullptr;
  uint8_t* used_ptr = use_stack ? stack_used : nullptr;
  uint64_t bytes = 0ull;
  for (size_t i = 0u; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (is_sram_ref(t.addr, sram_base, sram_size)) continue;
    if (t.hbm_bytes_mode == HbmBytesMode::DynamicUnknown) {
      return TpcHbmWork{0ull, true};
    }
    uint64_t term = 0ull;
    if (!compute_tpc_tensor_term_bytes(t, i, tensors, cache_ptr, used_ptr, term) ||
        !checked_add_u64_val(bytes, term, bytes)) {
      return TpcHbmWork{0ull, true};
    }
  }
  return TpcHbmWork{bytes, false};
}

inline void record_tpc_hbm_work(const std::vector<TensorDesc>& tensors,
                                uint64_t sram_base,
                                uint64_t sram_size,
                                HwWorkMetrics& work_out,
                                PatchedWorkPlan* plan_out) {
  bool any_patched = false;
  if (plan_out != nullptr) {
    for (const auto& t : tensors) {
      if (t.addr.is_patched()) {
        any_patched = true;
        break;
      }
    }
  }
  if (!any_patched) {
    const TpcHbmWork tw = compute_tpc_hbm_work(tensors, sram_base, sram_size);
    uint64_t sum = 0ull;
    if (tw.unknown || !checked_add_u64_val(work_out.tpc_hbm_bytes, tw.bytes, sum)) {
      work_out.unknown_hbm_ops += 1u;
    } else {
      work_out.tpc_hbm_bytes = sum;
      work_out.known_hbm_ops += 1u;
    }
    return;
  }
  constexpr size_t kStackCap = 32u;
  uint64_t stack_cache[kStackCap];
  uint8_t stack_used[kStackCap]{};
  const bool use_stack = tensors.size() <= kStackCap;
  std::vector<uint64_t> heap_cache;
  std::vector<uint8_t> heap_used;
  uint64_t* cache_ptr = nullptr;
  uint8_t* used_ptr = nullptr;
  if (use_stack) {
    std::fill_n(stack_cache, tensors.size(), UINT64_MAX);
    cache_ptr = stack_cache;
    used_ptr = stack_used;
  } else {
    heap_cache.assign(tensors.size(), UINT64_MAX);
    heap_used.assign(tensors.size(), 0u);
    cache_ptr = heap_cache.data();
    used_ptr = heap_used.data();
  }
  const size_t terms_before = plan_out->tpc_terms.size();
  PatchedTpcOpWork op{};
  op.term_begin = static_cast<uint32_t>(terms_before);
  for (size_t i = 0u; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (!t.addr.is_patched()) {
      if (is_sram_ref(t.addr, sram_base, sram_size)) continue;
      if (t.hbm_bytes_mode == HbmBytesMode::DynamicUnknown) {
        op.has_fixed_unknown = true;
        break;
      }
      uint64_t term = 0ull;
      if (!compute_tpc_tensor_term_bytes(t, i, tensors, cache_ptr, used_ptr, term) ||
          !checked_add_u64_val(op.fixed_hbm_bytes, term, op.fixed_hbm_bytes)) {
        op.has_fixed_unknown = true;
        break;
      }
    } else {
      PatchedHbmTerm pt{};
      pt.patch_id = t.addr.patch_id;
      pt.patch_offset = t.addr.patch_offset;
      pt.engine = HbmEngine::Tpc;
      if (t.hbm_bytes_mode == HbmBytesMode::DynamicUnknown) {
        pt.is_dynamic_unknown = true;
      } else {
        uint64_t term = 0ull;
        if (!compute_tpc_tensor_term_bytes(t, i, tensors, cache_ptr, used_ptr, term)) {
          pt.is_dynamic_unknown = true;
        } else {
          pt.bytes = term;
        }
      }
      plan_out->tpc_terms.push_back(pt);
      op.term_count += 1u;
    }
  }
  if (op.has_fixed_unknown) {
    plan_out->tpc_terms.resize(terms_before);
    work_out.unknown_hbm_ops += 1u;
    return;
  }
  plan_out->tpc_ops.push_back(op);
}

inline HwWorkMetrics resolve_graph_work(const HwWorkMetrics& base,
                                        const PatchedWorkPlan& plan,
                                        const std::vector<uint64_t>& patch_bases,
                                        uint64_t sram_base,
                                        uint64_t sram_size) noexcept {
  HwWorkMetrics w = base;
  if (plan.empty()) return w;
  for (const auto& t : plan.flat_terms) {
    uint64_t va = 0ull;
    if (resolve_patch_addr_val(t.patch_id, t.patch_offset, patch_bases, va) &&
        is_sram_addr(va, sram_base, sram_size)) {
      if (t.engine == HbmEngine::Mme) {
        w.mme_hbm_bytes = (w.mme_hbm_bytes >= t.bytes) ? (w.mme_hbm_bytes - t.bytes) : 0ull;
      } else if (t.engine == HbmEngine::Edma) {
        w.edma_hbm_bytes = (w.edma_hbm_bytes >= t.bytes) ? (w.edma_hbm_bytes - t.bytes) : 0ull;
      }
    }
  }
  for (const auto& op : plan.tpc_ops) {
    bool unk = op.has_fixed_unknown;
    uint64_t sum = op.fixed_hbm_bytes;
    for (uint32_t k = 0u; k < op.term_count && !unk; ++k) {
      const auto& pt = plan.tpc_terms[static_cast<size_t>(op.term_begin) + k];
      uint64_t va = 0ull;
      if (resolve_patch_addr_val(pt.patch_id, pt.patch_offset, patch_bases, va) &&
          is_sram_addr(va, sram_base, sram_size)) {
        continue;
      }
      if (pt.is_dynamic_unknown || !checked_add_u64_val(sum, pt.bytes, sum)) {
        unk = true;
      }
    }
    if (unk) {
      w.unknown_hbm_ops += 1u;
    } else {
      w.tpc_hbm_bytes += sum;
      w.known_hbm_ops += 1u;
    }
  }
  return w;
}

inline uint64_t compute_tpc_hbm_bytes(const std::vector<TensorDesc>& tensors,
                                      uint64_t sram_base,
                                      uint64_t sram_size) noexcept {
  return compute_tpc_hbm_work(tensors, sram_base, sram_size).bytes;
}

inline uint64_t compute_edma_hbm_bytes(const EdmaOpPlan& plan,
                                       uint64_t sram_base,
                                       uint64_t sram_size) noexcept {
  const uint64_t xfer =
      static_cast<uint64_t>(plan.row_bytes) * static_cast<uint64_t>(plan.rows);
  uint64_t bytes = 0ull;
  if (!is_sram_ref(plan.src, sram_base, sram_size)) bytes += xfer;
  if (!is_sram_ref(plan.dst, sram_base, sram_size)) bytes += xfer;
  return bytes;
}

inline const char* prof_category_name(ProfCategory c) noexcept {
  switch (c) {
    case ProfCategory::Mme:   return "mme";
    case ProfCategory::Tpc:   return "tpc";
    case ProfCategory::Edma:  return "edma";
    case ProfCategory::Comm:  return "comm";
    case ProfCategory::Graph: return "graph";
    case ProfCategory::Host:  return "host";
    default:                  return "other";
  }
}

inline std::string prof_json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8u);
  for (unsigned char c : in) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

struct ProfScopeInput {
  std::string name;
  ProfCategory category = ProfCategory::Other;
  int32_t parent_idx = -1;
  uint64_t host_begin_ns = 0;
  uint64_t host_end_ns = 0;
  uint64_t flops = 0;
  uint64_t hbm_bytes = 0;
  uint64_t comm_bytes = 0;
};

struct ProfCommHwIntervalInput {
  uint64_t hw_start_ns = 0;
  uint64_t hw_end_ns = 0;
  uint64_t tx_bytes = 0;
  bool resolved = false;
  uint64_t hw_rtr_end_ns = 0;
  bool has_rtr = false;
};

inline std::vector<std::pair<uint64_t, uint64_t>> merge_time_intervals(
    std::vector<std::pair<uint64_t, uint64_t>> ivs) {
  std::vector<std::pair<uint64_t, uint64_t>> clean;
  clean.reserve(ivs.size());
  for (const auto& iv : ivs) {
    if (iv.second > iv.first) clean.push_back(iv);
  }
  if (clean.empty()) return clean;
  std::sort(clean.begin(), clean.end());
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  merged.reserve(clean.size());
  merged.push_back(clean[0]);
  for (size_t i = 1u; i < clean.size(); ++i) {
    if (clean[i].first <= merged.back().second) {
      if (clean[i].second > merged.back().second) {
        merged.back().second = clean[i].second;
      }
    } else {
      merged.push_back(clean[i]);
    }
  }
  return merged;
}

inline uint64_t intervals_total_ns(
    const std::vector<std::pair<uint64_t, uint64_t>>& merged) noexcept {
  uint64_t total = 0ull;
  for (const auto& iv : merged) {
    if (iv.second > iv.first) total += (iv.second - iv.first);
  }
  return total;
}

inline uint64_t intervals_intersection_ns(
    const std::vector<std::pair<uint64_t, uint64_t>>& a,
    const std::vector<std::pair<uint64_t, uint64_t>>& b) noexcept {
  uint64_t total = 0ull;
  size_t i = 0u, j = 0u;
  while (i < a.size() && j < b.size()) {
    const uint64_t lo = std::max(a[i].first, b[j].first);
    const uint64_t hi = std::min(a[i].second, b[j].second);
    if (hi > lo) total += (hi - lo);
    if (a[i].second < b[j].second) {
      ++i;
    } else {
      ++j;
    }
  }
  return total;
}

struct ProfSubmitInput {
  uint64_t host_submit_ns = 0;
  uint64_t hw_end_ns = 0;
  bool hw_ts_resolved = false;
  int32_t leaf_scope_idx = -1;
  size_t mme_ops = 0;
  size_t tpc_ops = 0;
  size_t edma_ops = 0;
  bool is_comm = false;
  uint64_t comm_bytes = 0;
  bool comm_has_fork = false;
  int32_t comm_fork_submit_idx = -1;
  uint64_t comm_fork_host_ns = 0;
  int32_t graph_step_idx = -1;
  uint32_t graph_replay_id = 0;
  uint64_t graph_id = 0;
  std::string graph_step_label;
  bool has_work = true;
  bool is_profiler_overhead = false;
  HwWorkMetrics work{};
};

struct ProfAggScope {
  std::string name;
  ProfCategory cat = ProfCategory::Other;
  uint64_t calls = 0;
  uint64_t self_hw_ns = 0;
  uint64_t incl_hw_ns = 0;
  uint64_t host_ns = 0;
  uint64_t mme_ops = 0;
  uint64_t tpc_ops = 0;
  uint64_t edma_ops = 0;
  uint64_t dispatches = 0;
  uint64_t flops = 0;
  uint64_t bf16_flops = 0;
  uint64_t fp16_flops = 0;
  uint64_t fp8_flops = 0;
  uint64_t hbm_bytes = 0;
  uint64_t comm_bytes = 0;
  uint64_t incl_flops = 0;
  uint64_t incl_hbm_bytes = 0;
  uint64_t incl_comm_bytes = 0;
  bool has_unknown_flops = false;
  bool has_unknown_hbm = false;
  bool incl_unknown_flops = false;
  bool incl_unknown_hbm = false;
};

struct ProfAggGraphStep {
  uint64_t graph_id = 0;
  int32_t step_idx = 0;
  std::string label;
  bool is_comm = false;
  bool overlapped = false;
  uint32_t last_replay_id = 0;
  uint64_t count = 0;
  uint64_t hw_ns = 0;
  uint64_t overlap_window_ns = 0;
  uint64_t mme_ops = 0;
  uint64_t tpc_ops = 0;
  uint64_t edma_ops = 0;
  uint64_t bf16_flops = 0;
  uint64_t fp16_flops = 0;
  uint64_t fp8_flops = 0;
  uint64_t hbm_bytes = 0;
  uint64_t comm_bytes = 0;
  uint64_t pred_exec_mme_ops = 0;
  uint64_t pred_skip_mme_ops = 0;
  uint64_t unknown_flops_ops = 0;
  uint64_t unknown_hbm_ops = 0;
};

struct ProfRoofline {
  uint64_t mme_bf16_flops = 0;
  uint64_t mme_fp16_flops = 0;
  uint64_t mme_fp8_flops = 0;
  uint64_t mme_total_flops = 0;
  uint64_t mme_known_ops = 0;
  uint64_t mme_unknown_dtype_ops = 0;
  uint64_t mme_unaccounted_ops = 0;
  uint64_t mme_predicated_executed_ops = 0;
  uint64_t mme_predicated_skipped_ops = 0;
  uint64_t mme_predicated_unknown_ops = 0;
  uint64_t mme_predicated_max_bf16_flops = 0;
  uint64_t mme_predicated_max_fp16_flops = 0;
  uint64_t mme_predicated_max_fp8_flops = 0;
  double mme_coverage_pct = 100.0;
  bool mme_flops_accounting_complete = true;
  bool mme_kernel_accounting_complete = true;
  double mme_known_lower_bound_tflops = 0.0;
  double mme_known_lower_bound_peak_util_pct = 0.0;
  double mme_upper_bound_tflops = 0.0;
  double mme_upper_bound_peak_util_pct = 0.0;
  double mme_achieved_tflops = 0.0;
  double mme_peak_util_pct = 0.0;       // (bf16/432T + fp8/865T) / active_s * 100
  double mme_time_ms = 0.0;
  double mme_kernel_util_pct = 0.0;     // (bf16/432T + fp8/865T) / mme_time_s * 100

  double tpc_time_ms = 0.0;
  double pure_tpc_known_hw_ms = 0.0;
  uint64_t pure_tpc_known_hbm_bytes = 0;
  uint64_t tpc_hbm_bytes = 0;
  uint64_t tpc_unknown_dispatches = 0;
  double tpc_effective_hbm_gbs = 0.0;

  uint64_t hbm_necessary_bytes = 0;
  uint64_t hbm_known_dispatches = 0;
  uint64_t hbm_unknown_dispatches = 0;
  uint64_t hbm_known_ops = 0;
  uint64_t hbm_unknown_ops = 0;
  double hbm_coverage_pct = 100.0;
  bool hbm_accounting_complete = true;
  double hbm_achieved_gbs = 0.0;
  double hbm_peak_util_pct = 0.0;
  double hbm_known_lower_bound_gbs = 0.0;
  double hbm_known_lower_bound_util_pct = 0.0;

  uint64_t comm_total_bytes = 0;
  uint64_t serial_comm_count = 0;
  uint64_t overlapped_comm_count = 0;
  double serial_comm_ms = 0.0;
  double overlapped_exposed_comm_ms = 0.0;
  double exposed_comm_ms = 0.0;
  double exposed_comm_pct = 0.0;
  double overlap_compute_window_ms = 0.0;
  double fork_to_join_span_ms = 0.0;
  double nic_effective_exposed_gbs = 0.0;
  double nic_effective_span_gbs = 0.0;
  double nic_effective_exposed_gbps = 0.0;

  // Direct physical NIC timeline measurements from independent hardware timestamps.
  uint64_t comm_hw_intervals_total = 0;
  uint64_t comm_hw_intervals_resolved = 0;
  uint64_t nic_physical_tx_bytes = 0;
  double comm_rtr_wait_ms = 0.0;
  double nic_physical_active_ms = 0.0;
  double nic_physical_tx_active_ms = 0.0;
  double physical_overlap_ms = 0.0;
  double physical_overlap_pct = 0.0;
  double nic_physical_tx_gbs = 0.0;
  double nic_physical_tx_gbps = 0.0;
};

struct ProfReport {
  uint64_t total_wall_ns = 0;
  uint64_t total_active_ns = 0;
  uint64_t compute_active_ns = 0;
  uint64_t exposed_comm_ns = 0;
  uint64_t total_bubble_ns = 0;
  uint64_t profiler_overhead_ns = 0;
  uint64_t total_dispatches = 0;
  uint64_t profiler_overhead_dispatches = 0;
  uint64_t resolved_hw_ts = 0;
  uint64_t unresolved_hw_ts = 0;
  uint64_t non_monotonic_hw_ts = 0;
  uint64_t unaccounted_mme_dispatches = 0;
  uint64_t ts_overflow = 0;
  bool timing_complete = true;
  uint64_t total_mme_ops = 0;
  uint64_t total_tpc_ops = 0;
  uint64_t total_edma_ops = 0;
  uint64_t total_comm_bytes = 0;

  std::array<ProfAggScope, 7> categories{};
  std::vector<ProfAggScope> scopes;

  uint32_t total_graph_replays = 0;
  uint64_t graph_compute_ns = 0;
  uint64_t graph_exposed_comm_ns = 0;
  uint64_t graph_overlap_window_ns = 0;
  uint64_t graph_comm_bytes = 0;
  uint64_t graph_compute_segs = 0;
  uint64_t graph_serial_comm_steps = 0;
  uint64_t graph_overlapped_comm_steps = 0;
  std::vector<ProfAggGraphStep> graph_steps;

  ProfRoofline roofline{};
};

inline ProfReport analyze_prof_timeline(
    const std::vector<ProfScopeInput>& scopes_in,
    const std::vector<ProfSubmitInput>& submits,
    uint64_t ts_overflow,
    uint32_t total_graph_replays,
    const std::vector<ProfCommHwIntervalInput>& comm_hw_intervals = {}) {
  ProfReport r{};
  r.ts_overflow = ts_overflow;
  r.total_graph_replays = total_graph_replays;
  const size_t n_sub = submits.size();
  r.total_dispatches = 0u;

  std::vector<uint64_t> hw_start(n_sub, 0ull);
  std::vector<uint64_t> hw_end(n_sub, 0ull);
  std::vector<uint64_t> hw_dur(n_sub, 0ull);
  std::vector<uint64_t> bubble_before(n_sub, 0ull);

  std::vector<uint8_t> ts_ok(n_sub, 0u);
  uint64_t prev_end = 0ull;
  for (size_t i = 0; i < n_sub; ++i) {
    const auto& s = submits[i];
    if (s.is_profiler_overhead) {
      ++r.profiler_overhead_dispatches;
    } else {
      ++r.total_dispatches;
    }
    uint64_t t_end = s.host_submit_ns;
    if (s.hw_ts_resolved && s.hw_end_ns != 0ull && s.hw_end_ns != UINT64_MAX) {
      t_end = s.hw_end_ns;
      ts_ok[i] = 1u;
      ++r.resolved_hw_ts;
      if ((i > 0 && t_end < prev_end) || t_end < s.host_submit_ns) {
        ++r.non_monotonic_hw_ts;
      }
    } else {
      ++r.unresolved_hw_ts;
    }
    if (i > 0 && t_end < prev_end) {
      t_end = prev_end;
    }
    hw_end[i] = t_end;
    if (i == 0) {
      const uint64_t t_start = std::min(s.host_submit_ns, t_end);
      hw_start[i] = t_start;
      hw_dur[i] = t_end - t_start;
      bubble_before[i] = 0ull;
    } else {
      // Clamp t_start into [prev_end, t_end] so hw_start <= hw_end holds even when a
      // non-monotonic or unresolved timestamp yields prev_end < t_end < host_submit_ns.
      const uint64_t t_start = std::max(prev_end, std::min(s.host_submit_ns, t_end));
      bubble_before[i] = t_start - prev_end;
      hw_start[i] = t_start;
      hw_dur[i] = t_end - t_start;
    }
    prev_end = t_end;
  }

  std::unordered_map<std::string, ProfAggScope> agg_scopes;
  for (size_t c = 0; c < r.categories.size(); ++c) {
    r.categories[c].name = prof_category_name(static_cast<ProfCategory>(c));
    r.categories[c].cat = static_cast<ProfCategory>(c);
  }

  for (size_t si = 0u; si < scopes_in.size(); ++si) {
    const auto& sc = scopes_in[si];
    auto& a = agg_scopes[sc.name];
    if (a.name.empty()) {
      a.name = sc.name;
      a.cat = sc.category;
    }
    a.calls += 1u;
    if (sc.host_end_ns > sc.host_begin_ns) {
      a.host_ns += (sc.host_end_ns - sc.host_begin_ns);
    }
    a.flops += sc.flops;
    a.hbm_bytes += sc.hbm_bytes;
    a.comm_bytes += sc.comm_bytes;
    bool prop_flops = (sc.flops != 0ull);
    bool prop_hbm = (sc.hbm_bytes != 0ull);
    bool prop_comm = (sc.comm_bytes != 0ull);
    if (prop_flops || prop_hbm || prop_comm) {
      std::vector<const std::string*> seen;
      int32_t cur = static_cast<int32_t>(si);
      for (size_t hops = 0u;
           cur >= 0 && static_cast<size_t>(cur) < scopes_in.size() && hops < scopes_in.size();
           ++hops) {
        const auto& anc = scopes_in[static_cast<size_t>(cur)];
        const bool is_self = (cur == static_cast<int32_t>(si));
        // Stop propagating a metric upward once an enclosing scope declares its own explicit
        // value so 2/3-level explicit scopes (e.g. 0 -> 1000 -> 1000) never double-count.
        if (!is_self) {
          if (anc.flops != 0ull) prop_flops = false;
          if (anc.hbm_bytes != 0ull) prop_hbm = false;
          if (anc.comm_bytes != 0ull) prop_comm = false;
          if (!prop_flops && !prop_hbm && !prop_comm) break;
        }
        bool dup = false;
        for (const auto* sn : seen) {
          if (*sn == anc.name) { dup = true; break; }
        }
        if (!dup) {
          auto& aa = agg_scopes[anc.name];
          if (aa.name.empty()) {
            aa.name = anc.name;
            aa.cat = anc.category;
          }
          if (prop_flops) aa.incl_flops += sc.flops;
          if (prop_hbm) aa.incl_hbm_bytes += sc.hbm_bytes;
          if (prop_comm) aa.incl_comm_bytes += sc.comm_bytes;
          seen.push_back(&anc.name);
        }
        cur = anc.parent_idx;
      }
    }
  }

  // Exact interval unions for overlapped compute and Fork-Join spans (handles both
  // multiple concurrent Fork-Join comms and partial mid-submit fork timestamps).
  std::vector<std::pair<uint64_t, uint64_t>> overlap_compute_ivs;
  std::vector<std::pair<uint64_t, uint64_t>> graph_overlap_compute_ivs;
  std::vector<std::pair<uint64_t, uint64_t>> comm_span_ivs;

  struct GraphStepKey {
    uint64_t graph_id = 0;
    int32_t step_idx = 0;
    bool operator==(const GraphStepKey& o) const noexcept {
      return graph_id == o.graph_id && step_idx == o.step_idx;
    }
  };
  struct GraphStepKeyHash {
    size_t operator()(const GraphStepKey& k) const noexcept {
      const uint64_t h1 = std::hash<uint64_t>{}(k.graph_id);
      const uint64_t h2 = std::hash<int32_t>{}(k.step_idx);
      return static_cast<size_t>(h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2)));
    }
  };
  std::unordered_map<GraphStepKey, ProfAggGraphStep, GraphStepKeyHash> graph_steps;
  uint64_t serial_comm_ns = 0ull;
  uint64_t overlapped_exposed_comm_ns = 0ull;
  uint64_t total_bf16_flops = 0ull;
  uint64_t total_fp16_flops = 0ull;
  uint64_t total_fp8_flops = 0ull;
  uint64_t total_known_mme_ops = 0ull;
  uint64_t total_unknown_dtype_mme_ops = 0ull;
  uint64_t total_unaccounted_mme_ops = 0ull;
  uint64_t total_pred_exec_mme_ops = 0ull;
  uint64_t total_pred_skip_mme_ops = 0ull;
  uint64_t total_pred_unknown_mme_ops = 0ull;
  uint64_t total_pred_max_bf16_flops = 0ull;
  uint64_t total_pred_max_fp16_flops = 0ull;
  uint64_t total_pred_max_fp8_flops = 0ull;
  uint64_t total_mme_hbm = 0ull;
  uint64_t total_tpc_hbm = 0ull;
  uint64_t total_edma_hbm = 0ull;
  uint64_t pure_mme_hw_ns = 0ull;
  uint64_t pure_mme_bf16_flops = 0ull;
  uint64_t pure_mme_fp16_flops = 0ull;
  uint64_t pure_mme_fp8_flops = 0ull;
  uint64_t pure_mme_pred_unknown_ops = 0ull;
  uint64_t pure_tpc_known_hw_ns = 0ull;
  uint64_t pure_tpc_known_hbm_bytes = 0ull;
  uint64_t pure_tpc_unknown_dispatches = 0ull;
  uint64_t hbm_known_dispatches = 0ull;
  uint64_t hbm_unknown_dispatches = 0ull;
  uint64_t hbm_known_ops = 0ull;
  uint64_t hbm_unknown_ops = 0ull;
  std::vector<std::pair<uint64_t, uint64_t>> compute_intervals;
  compute_intervals.reserve(n_sub);

  for (size_t i = 0; i < n_sub; ++i) {
    const auto& s = submits[i];
    const uint64_t dur = hw_dur[i];
    if (s.is_profiler_overhead) {
      r.profiler_overhead_ns += dur + bubble_before[i];
      continue;
    }
    r.total_active_ns += dur;
    r.total_bubble_ns += bubble_before[i];
    r.total_mme_ops += s.mme_ops;
    r.total_tpc_ops += s.tpc_ops;
    r.total_edma_ops += s.edma_ops;
    r.total_comm_bytes += s.comm_bytes;

    total_bf16_flops += s.work.bf16_flops;
    total_fp16_flops += s.work.fp16_flops;
    total_fp8_flops += s.work.fp8_flops;
    total_known_mme_ops += s.work.known_mme_ops;
    total_unknown_dtype_mme_ops += s.work.unknown_dtype_mme_ops;
    total_pred_exec_mme_ops += s.work.predicated_executed_mme_ops;
    total_pred_skip_mme_ops += s.work.predicated_skipped_mme_ops;
    total_pred_unknown_mme_ops += s.work.predicated_unknown_mme_ops;
    total_pred_max_bf16_flops += s.work.predicated_max_bf16_flops;
    total_pred_max_fp16_flops += s.work.predicated_max_fp16_flops;
    total_pred_max_fp8_flops += s.work.predicated_max_fp8_flops;
    total_mme_hbm += s.work.mme_hbm_bytes;
    total_tpc_hbm += s.work.tpc_hbm_bytes;
    total_edma_hbm += s.work.edma_hbm_bytes;
    hbm_known_ops += s.work.known_hbm_ops;
    hbm_unknown_ops += s.work.unknown_hbm_ops;

    bool sub_unk_flops = (s.work.predicated_unknown_mme_ops > 0ull ||
                          s.work.unknown_dtype_mme_ops > 0ull);
    bool sub_unk_hbm = (s.work.unknown_hbm_ops > 0ull);
    if (!s.is_comm) {
      const bool has_compute_work = (s.mme_ops > 0u || s.tpc_ops > 0u || s.edma_ops > 0u);
      const bool unaccounted_mme = (s.mme_ops > 0u && !s.has_work);
      const bool unaccounted_tpc_edma = ((s.tpc_ops > 0u || s.edma_ops > 0u) && !s.has_work);
      if (unaccounted_mme) {
        ++r.unaccounted_mme_dispatches;
        total_unaccounted_mme_ops += s.mme_ops;
        hbm_unknown_ops += s.mme_ops;
        sub_unk_flops = true;
        sub_unk_hbm = true;
      }
      if (unaccounted_tpc_edma) {
        hbm_unknown_ops += s.tpc_ops + s.edma_ops;
        sub_unk_hbm = true;
      }
      const bool start_trusted =
          (i == 0u) || (s.host_submit_ns > hw_end[i - 1u]) || (ts_ok[i - 1u] != 0u);
      if (ts_ok[i] != 0u && start_trusted && has_compute_work && hw_end[i] > hw_start[i]) {
        compute_intervals.emplace_back(hw_start[i], hw_end[i]);
      }
      if (s.work.unknown_hbm_ops > 0ull || unaccounted_mme || unaccounted_tpc_edma) {
        ++hbm_unknown_dispatches;
      } else if (s.mme_ops > 0u || s.tpc_ops > 0u || s.edma_ops > 0u ||
                 s.work.total_hbm_bytes() > 0ull || s.work.known_hbm_ops > 0ull) {
        ++hbm_known_dispatches;
      }
      if (s.mme_ops > 0u && s.tpc_ops == 0u && s.edma_ops == 0u) {
        pure_mme_hw_ns += dur;
        pure_mme_bf16_flops += s.work.bf16_flops;
        pure_mme_fp16_flops += s.work.fp16_flops;
        pure_mme_fp8_flops += s.work.fp8_flops;
        pure_mme_pred_unknown_ops += s.work.predicated_unknown_mme_ops +
                                     s.work.unknown_dtype_mme_ops +
                                     (unaccounted_mme ? s.mme_ops : 0u);
      } else if (s.mme_ops == 0u && s.tpc_ops > 0u && s.edma_ops == 0u) {
        if (s.work.unknown_hbm_ops > 0ull || unaccounted_tpc_edma) {
          ++pure_tpc_unknown_dispatches;
        } else {
          pure_tpc_known_hw_ns += dur;
          pure_tpc_known_hbm_bytes += s.work.tpc_hbm_bytes;
        }
      }
    }

    bool this_comm_overlapped = false;
    uint64_t this_comm_overlap_ns = 0ull;
    if (s.is_comm) {
      r.exposed_comm_ns += dur;
      bool valid_fork = s.comm_has_fork;
      size_t scan_begin = 0u;
      uint64_t t_fork = hw_start[i];
      if (valid_fork) {
        if (s.comm_fork_submit_idx >= 0 &&
            static_cast<size_t>(s.comm_fork_submit_idx) < i) {
          scan_begin = static_cast<size_t>(s.comm_fork_submit_idx) + 1u;
          t_fork = hw_end[static_cast<size_t>(s.comm_fork_submit_idx)];
          if (s.comm_fork_host_ns > t_fork) {
            t_fork = std::min(s.comm_fork_host_ns, hw_start[i]);
          }
        } else if (s.comm_fork_host_ns == 0ull) {
          // Missing host fork timestamp: never anchor t_fork to 0 (boot epoch).
          valid_fork = false;
        } else {
          t_fork = std::min(s.comm_fork_host_ns, hw_start[i]);
          scan_begin = i;
          for (size_t k = i; k-- > 0;) {
            if (hw_end[k] <= t_fork) break;
            scan_begin = k;
          }
        }
      }
      if (valid_fork) {
        for (size_t k = scan_begin; k < i; ++k) {
          const bool k_has_compute =
              (submits[k].mme_ops > 0u || submits[k].tpc_ops > 0u || submits[k].edma_ops > 0u);
          if (submits[k].is_comm || submits[k].is_profiler_overhead || !k_has_compute ||
              hw_dur[k] == 0ull) {
            continue;
          }
          const uint64_t lo = std::max(hw_start[k], t_fork);
          const uint64_t hi = hw_end[k];
          if (hi > lo) {
            this_comm_overlap_ns += (hi - lo);
            overlap_compute_ivs.emplace_back(lo, hi);
            if (s.graph_step_idx >= 0 && submits[k].graph_step_idx >= 0 &&
                submits[k].graph_replay_id == s.graph_replay_id) {
              graph_overlap_compute_ivs.emplace_back(lo, hi);
            }
          }
        }
        if (this_comm_overlap_ns > 0ull) {
          this_comm_overlapped = true;
          ++r.roofline.overlapped_comm_count;
          overlapped_exposed_comm_ns += dur;
          if (hw_end[i] > t_fork) {
            comm_span_ivs.emplace_back(t_fork, hw_end[i]);
          } else if (hw_end[i] > hw_start[i]) {
            comm_span_ivs.emplace_back(hw_start[i], hw_end[i]);
          }
        } else {
          ++r.roofline.serial_comm_count;
          serial_comm_ns += dur;
          if (hw_end[i] > hw_start[i]) comm_span_ivs.emplace_back(hw_start[i], hw_end[i]);
        }
      } else {
        ++r.roofline.serial_comm_count;
        serial_comm_ns += dur;
        if (hw_end[i] > hw_start[i]) comm_span_ivs.emplace_back(hw_start[i], hw_end[i]);
      }
    } else {
      r.compute_active_ns += dur;
    }

    ProfCategory sub_cat = ProfCategory::Other;
    if (s.is_comm) {
      sub_cat = ProfCategory::Comm;
    } else if (s.leaf_scope_idx >= 0 &&
               static_cast<size_t>(s.leaf_scope_idx) < scopes_in.size() &&
               scopes_in[static_cast<size_t>(s.leaf_scope_idx)].category != ProfCategory::Other) {
      sub_cat = scopes_in[static_cast<size_t>(s.leaf_scope_idx)].category;
    } else if (s.mme_ops > 0u) {
      sub_cat = ProfCategory::Mme;
    } else if (s.tpc_ops > 0u) {
      sub_cat = ProfCategory::Tpc;
    } else if (s.edma_ops > 0u) {
      sub_cat = ProfCategory::Edma;
    }
    auto& ca = r.categories[static_cast<size_t>(sub_cat) < r.categories.size()
                                ? static_cast<size_t>(sub_cat)
                                : 0u];
    ca.self_hw_ns += dur;
    ca.mme_ops += s.mme_ops;
    ca.tpc_ops += s.tpc_ops;
    ca.edma_ops += s.edma_ops;
    ca.dispatches += 1u;
    ca.bf16_flops += s.work.bf16_flops;
    ca.fp16_flops += s.work.fp16_flops;
    ca.fp8_flops += s.work.fp8_flops;
    ca.flops += s.work.total_flops();
    ca.hbm_bytes += s.work.total_hbm_bytes();
    ca.comm_bytes += s.comm_bytes;
    ca.has_unknown_flops = ca.has_unknown_flops || sub_unk_flops;
    ca.has_unknown_hbm = ca.has_unknown_hbm || sub_unk_hbm;

    if (s.leaf_scope_idx < 0 || static_cast<size_t>(s.leaf_scope_idx) >= scopes_in.size()) {
      auto& a = agg_scopes["unscoped"];
      if (a.name.empty()) {
        a.name = "unscoped";
        a.cat = sub_cat;
      }
      a.self_hw_ns += dur;
      a.incl_hw_ns += dur;
      a.mme_ops += s.mme_ops;
      a.tpc_ops += s.tpc_ops;
      a.edma_ops += s.edma_ops;
      a.dispatches += 1u;
      a.bf16_flops += s.work.bf16_flops;
      a.fp16_flops += s.work.fp16_flops;
      a.fp8_flops += s.work.fp8_flops;
      a.flops += s.work.total_flops();
      a.hbm_bytes += s.work.total_hbm_bytes();
      a.comm_bytes += s.comm_bytes;
      a.incl_flops += s.work.total_flops();
      a.incl_hbm_bytes += s.work.total_hbm_bytes();
      a.incl_comm_bytes += s.comm_bytes;
      a.has_unknown_flops = a.has_unknown_flops || sub_unk_flops;
      a.has_unknown_hbm = a.has_unknown_hbm || sub_unk_hbm;
      a.incl_unknown_flops = a.incl_unknown_flops || sub_unk_flops;
      a.incl_unknown_hbm = a.incl_unknown_hbm || sub_unk_hbm;
    } else {
      const auto& leaf = scopes_in[static_cast<size_t>(s.leaf_scope_idx)];
      auto& la = agg_scopes[leaf.name];
      la.self_hw_ns += dur;
      la.mme_ops += s.mme_ops;
      la.tpc_ops += s.tpc_ops;
      la.edma_ops += s.edma_ops;
      la.dispatches += 1u;
      const uint64_t add_flops = (leaf.flops == 0ull) ? s.work.total_flops() : 0ull;
      const uint64_t add_hbm = (leaf.hbm_bytes == 0ull) ? s.work.total_hbm_bytes() : 0ull;
      const uint64_t add_comm = (leaf.comm_bytes == 0ull) ? s.comm_bytes : 0ull;
      if (leaf.flops == 0ull) {
        la.bf16_flops += s.work.bf16_flops;
        la.fp16_flops += s.work.fp16_flops;
        la.fp8_flops += s.work.fp8_flops;
        la.flops += add_flops;
      }
      if (leaf.hbm_bytes == 0ull) la.hbm_bytes += add_hbm;
      if (leaf.comm_bytes == 0ull) la.comm_bytes += add_comm;
      const bool leaf_unk_flops = (leaf.flops == 0ull && sub_unk_flops);
      const bool leaf_unk_hbm = (leaf.hbm_bytes == 0ull && sub_unk_hbm);
      la.has_unknown_flops = la.has_unknown_flops || leaf_unk_flops;
      la.has_unknown_hbm = la.has_unknown_hbm || leaf_unk_hbm;

      bool prop_flops = (leaf.flops == 0ull);
      bool prop_hbm = (leaf.hbm_bytes == 0ull);
      bool prop_comm = (leaf.comm_bytes == 0ull);
      std::vector<const std::string*> seen_names;
      int32_t cur = s.leaf_scope_idx;
      for (size_t hops = 0u;
           cur >= 0 && static_cast<size_t>(cur) < scopes_in.size() && hops < scopes_in.size();
           ++hops) {
        const auto& sc = scopes_in[static_cast<size_t>(cur)];
        const bool is_self = (cur == s.leaf_scope_idx);
        if (!is_self) {
          if (sc.flops != 0ull) prop_flops = false;
          if (sc.hbm_bytes != 0ull) prop_hbm = false;
          if (sc.comm_bytes != 0ull) prop_comm = false;
        }
        bool dup = false;
        for (const auto* sn : seen_names) {
          if (*sn == sc.name) { dup = true; break; }
        }
        if (!dup) {
          auto& anc = agg_scopes[sc.name];
          anc.incl_hw_ns += dur;
          if (prop_flops) {
            anc.incl_flops += add_flops;
            anc.incl_unknown_flops = anc.incl_unknown_flops || leaf_unk_flops;
          }
          if (prop_hbm) {
            anc.incl_hbm_bytes += add_hbm;
            anc.incl_unknown_hbm = anc.incl_unknown_hbm || leaf_unk_hbm;
          }
          if (prop_comm) {
            anc.incl_comm_bytes += add_comm;
          }
          seen_names.push_back(&sc.name);
        }
        cur = sc.parent_idx;
      }
    }

    if (s.graph_step_idx >= 0) {
      if (s.is_comm) {
        r.graph_exposed_comm_ns += dur;
        r.graph_comm_bytes += s.comm_bytes;
        if (this_comm_overlapped) {
          ++r.graph_overlapped_comm_steps;
        } else {
          ++r.graph_serial_comm_steps;
        }
      } else {
        r.graph_compute_ns += dur;
        ++r.graph_compute_segs;
      }
      auto& gs = graph_steps[GraphStepKey{s.graph_id, s.graph_step_idx}];
      gs.graph_id = s.graph_id;
      gs.step_idx = s.graph_step_idx;
      if (gs.label.empty() && !s.graph_step_label.empty()) {
        gs.label = s.graph_step_label;
      }
      gs.is_comm = s.is_comm;
      gs.overlapped = gs.overlapped || this_comm_overlapped;
      if (s.graph_replay_id == 0u || s.graph_replay_id != gs.last_replay_id) {
        gs.count += 1u;
        gs.last_replay_id = s.graph_replay_id;
      }
      gs.hw_ns += dur;
      gs.overlap_window_ns += this_comm_overlap_ns;
      gs.mme_ops += s.mme_ops;
      gs.tpc_ops += s.tpc_ops;
      gs.edma_ops += s.edma_ops;
      gs.bf16_flops += s.work.bf16_flops;
      gs.fp16_flops += s.work.fp16_flops;
      gs.fp8_flops += s.work.fp8_flops;
      gs.hbm_bytes += s.work.total_hbm_bytes();
      gs.comm_bytes += s.comm_bytes;
      gs.pred_exec_mme_ops += s.work.predicated_executed_mme_ops;
      gs.pred_skip_mme_ops += s.work.predicated_skipped_mme_ops;
      gs.unknown_flops_ops += s.work.predicated_unknown_mme_ops + s.work.unknown_dtype_mme_ops +
                              ((!s.is_comm && s.mme_ops > 0u && !s.has_work) ? s.mme_ops : 0u);
      gs.unknown_hbm_ops += s.work.unknown_hbm_ops +
                            ((!s.is_comm && !s.has_work)
                                 ? (s.mme_ops + s.tpc_ops + s.edma_ops)
                                 : 0u);
    }
  }

  const uint64_t total_overlap_window_ns =
      intervals_total_ns(merge_time_intervals(std::move(overlap_compute_ivs)));
  const uint64_t graph_overlap_window_ns =
      intervals_total_ns(merge_time_intervals(std::move(graph_overlap_compute_ivs)));
  const uint64_t fork_to_join_span_ns =
      intervals_total_ns(merge_time_intervals(std::move(comm_span_ivs)));
  r.graph_overlap_window_ns = graph_overlap_window_ns;
  r.total_wall_ns = r.total_active_ns + r.total_bubble_ns;

  // Populate calibrated roofline hardware utilization metrics.
  const double active_s = static_cast<double>(r.total_active_ns) * 1e-9;
  const uint64_t tpc_cat_ns = r.categories[static_cast<size_t>(ProfCategory::Tpc)].self_hw_ns;
  const double pure_mme_s = static_cast<double>(pure_mme_hw_ns) * 1e-9;
  const double pure_tpc_known_s = static_cast<double>(pure_tpc_known_hw_ns) * 1e-9;
  const double min_mme_s =
      (static_cast<double>(total_bf16_flops) / (kGaudi2PeakBf16Tflops * 1e12)) +
      (static_cast<double>(total_fp16_flops) / (kGaudi2PeakFp16Tflops * 1e12)) +
      (static_cast<double>(total_fp8_flops) / (kGaudi2PeakFp8Tflops * 1e12));
  const double max_mme_s =
      (static_cast<double>(total_bf16_flops + total_pred_max_bf16_flops) /
       (kGaudi2PeakBf16Tflops * 1e12)) +
      (static_cast<double>(total_fp16_flops + total_pred_max_fp16_flops) /
       (kGaudi2PeakFp16Tflops * 1e12)) +
      (static_cast<double>(total_fp8_flops + total_pred_max_fp8_flops) /
       (kGaudi2PeakFp8Tflops * 1e12));
  const double pure_min_mme_s =
      (static_cast<double>(pure_mme_bf16_flops) / (kGaudi2PeakBf16Tflops * 1e12)) +
      (static_cast<double>(pure_mme_fp16_flops) / (kGaudi2PeakFp16Tflops * 1e12)) +
      (static_cast<double>(pure_mme_fp8_flops) / (kGaudi2PeakFp8Tflops * 1e12));

  auto& rf = r.roofline;
  rf.mme_bf16_flops = total_bf16_flops;
  rf.mme_fp16_flops = total_fp16_flops;
  rf.mme_fp8_flops = total_fp8_flops;
  rf.mme_total_flops = total_bf16_flops + total_fp16_flops + total_fp8_flops;
  rf.mme_known_ops = total_known_mme_ops;
  rf.mme_unknown_dtype_ops = total_unknown_dtype_mme_ops;
  rf.mme_unaccounted_ops = total_unaccounted_mme_ops;
  rf.mme_predicated_executed_ops = total_pred_exec_mme_ops;
  rf.mme_predicated_skipped_ops = total_pred_skip_mme_ops;
  rf.mme_predicated_unknown_ops = total_pred_unknown_mme_ops;
  rf.mme_predicated_max_bf16_flops = total_pred_max_bf16_flops;
  rf.mme_predicated_max_fp16_flops = total_pred_max_fp16_flops;
  rf.mme_predicated_max_fp8_flops = total_pred_max_fp8_flops;
  // Scan independent NIC HW timestamp intervals BEFORE computing timing_complete so
  // unresolved NIC intervals contribute to unresolved_hw_ts and gate derived rates.
  rf.comm_hw_intervals_total = comm_hw_intervals.size();
  std::vector<std::pair<uint64_t, uint64_t>> rtr_intervals;
  std::vector<std::pair<uint64_t, uint64_t>> nic_intervals;
  std::vector<std::pair<uint64_t, uint64_t>> nic_tx_intervals;
  nic_intervals.reserve(comm_hw_intervals.size());
  for (const auto& iv : comm_hw_intervals) {
    if (!iv.resolved) {
      ++r.unresolved_hw_ts;
      continue;
    }
    const bool inverted =
        iv.has_rtr ? (iv.hw_rtr_end_ns < iv.hw_start_ns || iv.hw_end_ns < iv.hw_rtr_end_ns)
                   : (iv.hw_end_ns < iv.hw_start_ns);
    if (inverted) {
      ++r.unresolved_hw_ts;
      ++r.non_monotonic_hw_ts;
      continue;
    }
    ++rf.comm_hw_intervals_resolved;
    rf.nic_physical_tx_bytes += iv.tx_bytes;
    if (iv.has_rtr && iv.hw_rtr_end_ns > iv.hw_start_ns) {
      rtr_intervals.emplace_back(iv.hw_start_ns, iv.hw_rtr_end_ns);
    }
    const uint64_t data_start = iv.has_rtr ? iv.hw_rtr_end_ns : iv.hw_start_ns;
    if (iv.hw_end_ns > data_start) {
      nic_intervals.emplace_back(data_start, iv.hw_end_ns);
      if (iv.tx_bytes > 0ull) {
        nic_tx_intervals.emplace_back(data_start, iv.hw_end_ns);
      }
    }
  }
  r.timing_complete = (r.ts_overflow == 0ull && r.unresolved_hw_ts == 0ull &&
                       r.non_monotonic_hw_ts == 0ull);
  const uint64_t total_unknown_mme_ops =
      total_pred_unknown_mme_ops + total_unknown_dtype_mme_ops + total_unaccounted_mme_ops;
  rf.mme_flops_accounting_complete =
      (total_unknown_mme_ops == 0ull && r.unaccounted_mme_dispatches == 0ull && r.timing_complete);
  rf.mme_kernel_accounting_complete = (pure_mme_pred_unknown_ops == 0ull && r.timing_complete);
  if (total_known_mme_ops + total_unknown_mme_ops > 0ull) {
    rf.mme_coverage_pct =
        100.0 * static_cast<double>(total_known_mme_ops) /
        static_cast<double>(total_known_mme_ops + total_unknown_mme_ops);
  } else {
    rf.mme_coverage_pct = 100.0;
  }
  rf.mme_time_ms = static_cast<double>(pure_mme_hw_ns) * 1e-6;
  const bool mme_upper_valid =
      (rf.mme_unknown_dtype_ops == 0ull && r.unaccounted_mme_dispatches == 0ull);
  if (active_s > 0.0 && r.timing_complete) {
    rf.mme_known_lower_bound_tflops = static_cast<double>(rf.mme_total_flops) / (active_s * 1e12);
    rf.mme_known_lower_bound_peak_util_pct = 100.0 * (min_mme_s / active_s);
    if (mme_upper_valid) {
      rf.mme_upper_bound_tflops =
          static_cast<double>(rf.mme_total_flops + total_pred_max_bf16_flops +
                              total_pred_max_fp16_flops + total_pred_max_fp8_flops) /
          (active_s * 1e12);
      rf.mme_upper_bound_peak_util_pct = 100.0 * (max_mme_s / active_s);
    }
    if (rf.mme_flops_accounting_complete) {
      rf.mme_achieved_tflops = rf.mme_known_lower_bound_tflops;
      rf.mme_peak_util_pct = rf.mme_known_lower_bound_peak_util_pct;
    }
  }
  if (pure_mme_s > 0.0 && rf.mme_kernel_accounting_complete) {
    rf.mme_kernel_util_pct = 100.0 * (pure_min_mme_s / pure_mme_s);
  }

  rf.tpc_time_ms = static_cast<double>(tpc_cat_ns) * 1e-6;
  rf.pure_tpc_known_hw_ms = static_cast<double>(pure_tpc_known_hw_ns) * 1e-6;
  rf.pure_tpc_known_hbm_bytes = pure_tpc_known_hbm_bytes;
  rf.tpc_hbm_bytes = total_tpc_hbm;
  rf.tpc_unknown_dispatches = pure_tpc_unknown_dispatches;
  if (pure_tpc_known_s > 0.0 && pure_tpc_unknown_dispatches == 0ull && r.timing_complete) {
    rf.tpc_effective_hbm_gbs =
        static_cast<double>(pure_tpc_known_hbm_bytes) / (pure_tpc_known_s * 1e9);
  }

  rf.hbm_necessary_bytes = total_mme_hbm + total_tpc_hbm + total_edma_hbm;
  rf.hbm_known_dispatches = hbm_known_dispatches;
  rf.hbm_unknown_dispatches = hbm_unknown_dispatches;
  rf.hbm_known_ops = hbm_known_ops;
  rf.hbm_unknown_ops = hbm_unknown_ops;
  rf.hbm_accounting_complete =
      (hbm_unknown_ops == 0ull && hbm_unknown_dispatches == 0ull && r.timing_complete);
  if (hbm_known_ops + hbm_unknown_ops > 0ull) {
    rf.hbm_coverage_pct =
        100.0 * static_cast<double>(hbm_known_ops) /
        static_cast<double>(hbm_known_ops + hbm_unknown_ops);
  } else if (hbm_known_dispatches + hbm_unknown_dispatches > 0ull) {
    rf.hbm_coverage_pct =
        100.0 * static_cast<double>(hbm_known_dispatches) /
        static_cast<double>(hbm_known_dispatches + hbm_unknown_dispatches);
  } else {
    rf.hbm_coverage_pct = 100.0;
  }
  if (active_s > 0.0 && r.timing_complete) {
    rf.hbm_known_lower_bound_gbs =
        static_cast<double>(rf.hbm_necessary_bytes) / (active_s * 1e9);
    rf.hbm_known_lower_bound_util_pct =
        100.0 * (rf.hbm_known_lower_bound_gbs / kGaudi2PeakHbmGbs);
    if (rf.hbm_accounting_complete) {
      rf.hbm_achieved_gbs = rf.hbm_known_lower_bound_gbs;
      rf.hbm_peak_util_pct = rf.hbm_known_lower_bound_util_pct;
    }
  }

  rf.comm_total_bytes = r.total_comm_bytes;
  rf.serial_comm_ms = static_cast<double>(serial_comm_ns) * 1e-6;
  rf.overlapped_exposed_comm_ms = static_cast<double>(overlapped_exposed_comm_ns) * 1e-6;
  rf.exposed_comm_ms = static_cast<double>(r.exposed_comm_ns) * 1e-6;
  rf.overlap_compute_window_ms = static_cast<double>(total_overlap_window_ns) * 1e-6;
  rf.fork_to_join_span_ms = static_cast<double>(fork_to_join_span_ns) * 1e-6;
  if (r.timing_complete) {
    rf.exposed_comm_pct =
        (r.total_active_ns > 0ull)
            ? (100.0 * static_cast<double>(r.exposed_comm_ns) / static_cast<double>(r.total_active_ns))
            : 0.0;
    if (r.exposed_comm_ns > 0ull && r.total_comm_bytes > 0ull) {
      rf.nic_effective_exposed_gbs =
          static_cast<double>(r.total_comm_bytes) / static_cast<double>(r.exposed_comm_ns);
      rf.nic_effective_exposed_gbps = rf.nic_effective_exposed_gbs * 8.0;
    }
    if (fork_to_join_span_ns > 0ull && r.total_comm_bytes > 0ull) {
      rf.nic_effective_span_gbs =
          static_cast<double>(r.total_comm_bytes) / static_cast<double>(fork_to_join_span_ns);
    }
  }

  // Exact interval-union physical Compute || NIC concurrency from independent HW timestamps
  // (Phase 0 RTR rendezvous waits separated into comm_rtr_wait_ms; RX-only intervals excluded
  // from nic_physical_tx_active_ms).
  const auto merged_compute = merge_time_intervals(std::move(compute_intervals));
  const auto merged_rtr = merge_time_intervals(std::move(rtr_intervals));
  const auto merged_nic = merge_time_intervals(std::move(nic_intervals));
  const auto merged_nic_tx = merge_time_intervals(std::move(nic_tx_intervals));
  const uint64_t rtr_wait_ns = intervals_total_ns(merged_rtr);
  const uint64_t nic_phys_ns = intervals_total_ns(merged_nic);
  const uint64_t nic_tx_phys_ns = intervals_total_ns(merged_nic_tx);
  const uint64_t phys_overlap_ns = intervals_intersection_ns(merged_compute, merged_nic);
  rf.comm_rtr_wait_ms = static_cast<double>(rtr_wait_ns) * 1e-6;
  rf.nic_physical_active_ms = static_cast<double>(nic_phys_ns) * 1e-6;
  rf.nic_physical_tx_active_ms = static_cast<double>(nic_tx_phys_ns) * 1e-6;
  rf.physical_overlap_ms = static_cast<double>(phys_overlap_ns) * 1e-6;
  const bool all_nic_resolved =
      (rf.comm_hw_intervals_total > 0ull &&
       rf.comm_hw_intervals_resolved == rf.comm_hw_intervals_total);
  if (r.timing_complete && all_nic_resolved && nic_phys_ns > 0ull) {
    rf.physical_overlap_pct =
        100.0 * static_cast<double>(phys_overlap_ns) / static_cast<double>(nic_phys_ns);
  }
  if (r.timing_complete && all_nic_resolved && nic_tx_phys_ns > 0ull &&
      rf.nic_physical_tx_bytes > 0ull) {
    rf.nic_physical_tx_gbs =
        static_cast<double>(rf.nic_physical_tx_bytes) / static_cast<double>(nic_tx_phys_ns);
    rf.nic_physical_tx_gbps = rf.nic_physical_tx_gbs * 8.0;
  }

  r.scopes.reserve(agg_scopes.size());
  for (auto& kv : agg_scopes) r.scopes.push_back(std::move(kv.second));
  std::sort(r.scopes.begin(), r.scopes.end(), [](const ProfAggScope& a, const ProfAggScope& b) {
    if (a.self_hw_ns != b.self_hw_ns) return a.self_hw_ns > b.self_hw_ns;
    return a.incl_hw_ns > b.incl_hw_ns;
  });

  r.graph_steps.reserve(graph_steps.size());
  for (auto& kv : graph_steps) r.graph_steps.push_back(kv.second);
  std::sort(r.graph_steps.begin(), r.graph_steps.end(),
            [](const ProfAggGraphStep& a, const ProfAggGraphStep& b) {
              if (a.graph_id != b.graph_id) return a.graph_id < b.graph_id;
              return a.step_idx < b.step_idx;
            });

  return r;
}

inline std::string format_prof_report_json(const ProfReport& r) {
  const double wall_ms = static_cast<double>(r.total_wall_ns) * 1e-6;
  const double active_ms = static_cast<double>(r.total_active_ns) * 1e-6;
  const double compute_ms = static_cast<double>(r.compute_active_ns) * 1e-6;
  const double exposed_comm_ms = static_cast<double>(r.exposed_comm_ns) * 1e-6;
  const double bubble_ms = static_cast<double>(r.total_bubble_ns) * 1e-6;
  const double bubble_pct =
      (r.total_wall_ns > 0ull)
          ? (100.0 * static_cast<double>(r.total_bubble_ns) / static_cast<double>(r.total_wall_ns))
          : 0.0;

  const double overhead_ms = static_cast<double>(r.profiler_overhead_ns) * 1e-6;
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << std::fixed << std::setprecision(4);
  auto emit_opt_double = [&](double v, bool valid) {
    if (valid && std::isfinite(v)) {
      os << v;
    } else {
      os << "null";
    }
  };
  const bool tc = r.timing_complete;
  const bool has_active = (r.total_active_ns > 0ull);
  const auto& rf = r.roofline;
  os << "{\n";
  os << "  \"summary\": {\n";
  os << "    \"total_wall_ms\": "; emit_opt_double(wall_ms, tc); os << ",\n";
  os << "    \"device_active_ms\": "; emit_opt_double(active_ms, tc); os << ",\n";
  os << "    \"compute_active_ms\": "; emit_opt_double(compute_ms, tc); os << ",\n";
  os << "    \"exposed_comm_ms\": "; emit_opt_double(exposed_comm_ms, tc); os << ",\n";
  os << "    \"overlap_compute_window_ms\": "; emit_opt_double(rf.overlap_compute_window_ms, tc); os << ",\n";
  os << "    \"host_bubble_ms\": "; emit_opt_double(bubble_ms, tc); os << ",\n";
  os << "    \"bubble_pct\": "; emit_opt_double(bubble_pct, tc && r.total_wall_ns > 0ull); os << ",\n";
  os << "    \"profiler_overhead_ms\": "; emit_opt_double(overhead_ms, tc); os << ",\n";
  os << "    \"profiler_overhead_dispatches\": " << r.profiler_overhead_dispatches << ",\n";
  os << "    \"total_dispatches\": " << r.total_dispatches << ",\n";
  os << "    \"hw_timestamps_resolved\": " << r.resolved_hw_ts << ",\n";
  os << "    \"hw_timestamps_unresolved\": " << r.unresolved_hw_ts << ",\n";
  os << "    \"hw_timestamps_non_monotonic\": " << r.non_monotonic_hw_ts << ",\n";
  os << "    \"hw_timestamps_overflow\": " << r.ts_overflow << ",\n";
  os << "    \"unaccounted_mme_dispatches\": " << r.unaccounted_mme_dispatches << ",\n";
  os << "    \"timing_complete\": " << (tc ? "true" : "false") << ",\n";
  os << "    \"total_mme_ops\": " << r.total_mme_ops << ",\n";
  os << "    \"total_tpc_ops\": " << r.total_tpc_ops << ",\n";
  os << "    \"total_edma_ops\": " << r.total_edma_ops << ",\n";
  os << "    \"total_comm_bytes\": " << r.total_comm_bytes << "\n";
  os << "  },\n";

  os << "  \"roofline\": {\n";
  os << "    \"peaks\": {\"bf16_tflops\": " << kGaudi2PeakBf16Tflops
     << ", \"fp16_tflops\": " << kGaudi2PeakFp16Tflops
     << ", \"fp8_tflops\": " << kGaudi2PeakFp8Tflops
     << ", \"hbm_gbs\": " << kGaudi2PeakHbmGbs << "},\n";
  os << "    \"mme\": {\n";
  os << "      \"flops_accounting_complete\": "
     << (rf.mme_flops_accounting_complete ? "true" : "false") << ",\n";
  os << "      \"known_mme_ops\": " << rf.mme_known_ops << ",\n";
  os << "      \"unknown_dtype_mme_ops\": " << rf.mme_unknown_dtype_ops << ",\n";
  os << "      \"unaccounted_mme_ops\": " << rf.mme_unaccounted_ops << ",\n";
  os << "      \"predicated_executed_mme_ops\": " << rf.mme_predicated_executed_ops << ",\n";
  os << "      \"predicated_skipped_mme_ops\": " << rf.mme_predicated_skipped_ops << ",\n";
  os << "      \"predicated_unknown_mme_ops\": " << rf.mme_predicated_unknown_ops << ",\n";
  os << "      \"coverage_pct\": "; emit_opt_double(rf.mme_coverage_pct, true); os << ",\n";
  os << "      \"bf16_flops\": " << rf.mme_bf16_flops << ",\n";
  os << "      \"fp16_flops\": " << rf.mme_fp16_flops << ",\n";
  os << "      \"fp8_flops\": " << rf.mme_fp8_flops << ",\n";
  os << "      \"total_flops\": " << rf.mme_total_flops << ",\n";
  os << "      \"predicated_max_bf16_flops\": " << rf.mme_predicated_max_bf16_flops << ",\n";
  os << "      \"predicated_max_fp16_flops\": " << rf.mme_predicated_max_fp16_flops << ",\n";
  os << "      \"predicated_max_fp8_flops\": " << rf.mme_predicated_max_fp8_flops << ",\n";
  const bool mme_upper_ok =
      tc && has_active && rf.mme_unknown_dtype_ops == 0ull && r.unaccounted_mme_dispatches == 0ull;
  os << "      \"known_lower_bound_tflops\": "; emit_opt_double(rf.mme_known_lower_bound_tflops, tc && has_active); os << ",\n";
  os << "      \"known_lower_bound_peak_util_pct\": "; emit_opt_double(rf.mme_known_lower_bound_peak_util_pct, tc && has_active); os << ",\n";
  os << "      \"upper_bound_tflops\": "; emit_opt_double(rf.mme_upper_bound_tflops, mme_upper_ok); os << ",\n";
  os << "      \"upper_bound_peak_util_pct\": "; emit_opt_double(rf.mme_upper_bound_peak_util_pct, mme_upper_ok); os << ",\n";
  os << "      \"achieved_tflops\": "; emit_opt_double(rf.mme_achieved_tflops, rf.mme_flops_accounting_complete && has_active); os << ",\n";
  os << "      \"peak_util_pct\": "; emit_opt_double(rf.mme_peak_util_pct, rf.mme_flops_accounting_complete && has_active); os << ",\n";
  os << "      \"pure_mme_hw_ms\": "; emit_opt_double(rf.mme_time_ms, tc); os << ",\n";
  os << "      \"mme_kernel_util_pct\": "; emit_opt_double(rf.mme_kernel_util_pct, rf.mme_kernel_accounting_complete && rf.mme_time_ms > 0.0); os << "\n";
  os << "    },\n";
  os << "    \"tpc\": {\n";
  os << "      \"tpc_category_hw_ms\": "; emit_opt_double(rf.tpc_time_ms, tc); os << ",\n";
  os << "      \"pure_tpc_known_hw_ms\": "; emit_opt_double(rf.pure_tpc_known_hw_ms, tc); os << ",\n";
  os << "      \"pure_tpc_known_hbm_bytes\": " << rf.pure_tpc_known_hbm_bytes << ",\n";
  os << "      \"hbm_bytes\": " << rf.tpc_hbm_bytes << ",\n";
  os << "      \"unknown_dispatches\": " << rf.tpc_unknown_dispatches << ",\n";
  os << "      \"effective_hbm_gbs\": "; emit_opt_double(rf.tpc_effective_hbm_gbs, tc && rf.tpc_unknown_dispatches == 0ull && rf.pure_tpc_known_hw_ms > 0.0); os << "\n";
  os << "    },\n";
  os << "    \"hbm\": {\n";
  os << "      \"accounting_complete\": " << (rf.hbm_accounting_complete ? "true" : "false") << ",\n";
  os << "      \"known_dispatches\": " << rf.hbm_known_dispatches << ",\n";
  os << "      \"unknown_dispatches\": " << rf.hbm_unknown_dispatches << ",\n";
  os << "      \"known_ops\": " << rf.hbm_known_ops << ",\n";
  os << "      \"unknown_ops\": " << rf.hbm_unknown_ops << ",\n";
  os << "      \"coverage_pct\": "; emit_opt_double(rf.hbm_coverage_pct, true); os << ",\n";
  os << "      \"necessary_bytes\": " << rf.hbm_necessary_bytes << ",\n";
  os << "      \"known_lower_bound_gbs\": "; emit_opt_double(rf.hbm_known_lower_bound_gbs, tc && has_active); os << ",\n";
  os << "      \"known_lower_bound_util_pct\": "; emit_opt_double(rf.hbm_known_lower_bound_util_pct, tc && has_active); os << ",\n";
  os << "      \"achieved_gbs\": "; emit_opt_double(rf.hbm_achieved_gbs, rf.hbm_accounting_complete && has_active); os << ",\n";
  os << "      \"peak_util_pct\": "; emit_opt_double(rf.hbm_peak_util_pct, rf.hbm_accounting_complete && has_active); os << "\n";
  os << "    },\n";
  os << "    \"comm\": {\n";
  os << "      \"total_bytes\": " << rf.comm_total_bytes << ",\n";
  os << "      \"serial_count\": " << rf.serial_comm_count << ",\n";
  os << "      \"overlapped_count\": " << rf.overlapped_comm_count << ",\n";
  os << "      \"serial_comm_ms\": "; emit_opt_double(rf.serial_comm_ms, tc); os << ",\n";
  os << "      \"overlapped_exposed_comm_ms\": "; emit_opt_double(rf.overlapped_exposed_comm_ms, tc); os << ",\n";
  os << "      \"exposed_comm_ms\": "; emit_opt_double(rf.exposed_comm_ms, tc); os << ",\n";
  const bool nic_complete =
      tc && (rf.comm_hw_intervals_total > 0ull) &&
      (rf.comm_hw_intervals_resolved == rf.comm_hw_intervals_total);
  os << "      \"exposed_comm_pct\": "; emit_opt_double(rf.exposed_comm_pct, tc && has_active); os << ",\n";
  os << "      \"overlap_compute_window_ms\": "; emit_opt_double(rf.overlap_compute_window_ms, tc); os << ",\n";
  os << "      \"fork_to_join_span_ms\": "; emit_opt_double(rf.fork_to_join_span_ms, tc); os << ",\n";
  os << "      \"effective_exposed_gbs\": "; emit_opt_double(rf.nic_effective_exposed_gbs, tc && r.exposed_comm_ns > 0ull); os << ",\n";
  os << "      \"effective_exposed_gbps\": "; emit_opt_double(rf.nic_effective_exposed_gbps, tc && r.exposed_comm_ns > 0ull); os << ",\n";
  os << "      \"effective_span_gbs\": "; emit_opt_double(rf.nic_effective_span_gbs, tc && rf.fork_to_join_span_ms > 0.0); os << ",\n";
  os << "      \"hw_intervals_total\": " << rf.comm_hw_intervals_total << ",\n";
  os << "      \"hw_intervals_resolved\": " << rf.comm_hw_intervals_resolved << ",\n";
  os << "      \"comm_rtr_wait_ms\": "; emit_opt_double(rf.comm_rtr_wait_ms, tc); os << ",\n";
  os << "      \"nic_physical_tx_bytes\": " << rf.nic_physical_tx_bytes << ",\n";
  os << "      \"nic_physical_active_ms\": "; emit_opt_double(rf.nic_physical_active_ms, tc); os << ",\n";
  os << "      \"nic_physical_tx_active_ms\": "; emit_opt_double(rf.nic_physical_tx_active_ms, tc); os << ",\n";
  os << "      \"physical_overlap_ms\": "; emit_opt_double(rf.physical_overlap_ms, tc); os << ",\n";
  os << "      \"physical_overlap_pct\": "; emit_opt_double(rf.physical_overlap_pct, nic_complete && rf.nic_physical_active_ms > 0.0); os << ",\n";
  os << "      \"nic_physical_tx_gbs\": "; emit_opt_double(rf.nic_physical_tx_gbs, nic_complete && rf.nic_physical_tx_active_ms > 0.0); os << ",\n";
  os << "      \"nic_physical_tx_gbps\": "; emit_opt_double(rf.nic_physical_tx_gbps, nic_complete && rf.nic_physical_tx_active_ms > 0.0); os << "\n";
  os << "    }\n";
  os << "  },\n";

  os << "  \"categories\": [\n";
  bool first_cat = true;
  for (const auto& c : r.categories) {
    if (c.dispatches == 0u && c.self_hw_ns == 0u) continue;
    if (!first_cat) os << ",\n";
    first_cat = false;
    const double ms = static_cast<double>(c.self_hw_ns) * 1e-6;
    const double pct =
        (r.total_active_ns > 0ull)
            ? (100.0 * static_cast<double>(c.self_hw_ns) / static_cast<double>(r.total_active_ns))
            : 0.0;
    const double cat_s = static_cast<double>(c.self_hw_ns) * 1e-9;
    const double eff_tflops =
        (cat_s > 0.0 && c.flops > 0ull) ? (static_cast<double>(c.flops) / (cat_s * 1e12)) : 0.0;
    const double hbm_gbs =
        (cat_s > 0.0 && c.hbm_bytes > 0ull)
            ? (static_cast<double>(c.hbm_bytes) / (cat_s * 1e9))
            : 0.0;
    os << "    {\"category\": \"" << c.name << "\", \"hw_ms\": "; emit_opt_double(ms, tc);
    os << ", \"time_share_pct\": "; emit_opt_double(pct, tc && has_active);
    os << ", \"dispatches\": " << c.dispatches
       << ", \"mme_ops\": " << c.mme_ops
       << ", \"tpc_ops\": " << c.tpc_ops
       << ", \"edma_ops\": " << c.edma_ops
       << ", \"bf16_flops\": " << c.bf16_flops
       << ", \"fp16_flops\": " << c.fp16_flops
       << ", \"fp8_flops\": " << c.fp8_flops
       << ", \"hbm_bytes\": " << c.hbm_bytes
       << ", \"effective_tflops\": "; emit_opt_double(eff_tflops, tc && !c.has_unknown_flops && cat_s > 0.0);
    os << ", \"hbm_gbs\": "; emit_opt_double(hbm_gbs, tc && !c.has_unknown_hbm && cat_s > 0.0);
    os << ", \"comm_bytes\": " << c.comm_bytes << "}";
  }
  os << "\n  ],\n";

  os << "  \"scopes\": [\n";
  for (size_t i = 0; i < r.scopes.size(); ++i) {
    const auto& s = r.scopes[i];
    const double self_ms = static_cast<double>(s.self_hw_ns) * 1e-6;
    const double incl_ms = static_cast<double>(s.incl_hw_ns) * 1e-6;
    const double host_ms = static_cast<double>(s.host_ns) * 1e-6;
    const double self_pct =
        (r.total_active_ns > 0ull)
            ? (100.0 * static_cast<double>(s.self_hw_ns) / static_cast<double>(r.total_active_ns))
            : 0.0;
    const double ref_s = (s.incl_hw_ns > 0ull) ? (static_cast<double>(s.incl_hw_ns) * 1e-9) : 0.0;
    const double tflops =
        (ref_s > 0.0 && s.incl_flops > 0ull) ? (static_cast<double>(s.incl_flops) / (ref_s * 1e12)) : 0.0;
    const double hbm_gbs =
        (ref_s > 0.0 && s.incl_hbm_bytes > 0ull)
            ? (static_cast<double>(s.incl_hbm_bytes) / (ref_s * 1e9))
            : 0.0;
    const double comm_gbps =
        (ref_s > 0.0 && s.incl_comm_bytes > 0ull)
            ? (static_cast<double>(s.incl_comm_bytes) * 8.0 / (ref_s * 1e9))
            : 0.0;
    if (i > 0) os << ",\n";
    os << "    {\"name\": \"" << prof_json_escape(s.name) << "\""
       << ", \"category\": \"" << prof_category_name(s.cat) << "\""
       << ", \"calls\": " << s.calls
       << ", \"self_hw_ms\": "; emit_opt_double(self_ms, tc);
    os << ", \"self_pct\": "; emit_opt_double(self_pct, tc && has_active);
    os << ", \"incl_hw_ms\": "; emit_opt_double(incl_ms, tc);
    os << ", \"host_ms\": "; emit_opt_double(host_ms, true);
    os << ", \"dispatches\": " << s.dispatches
       << ", \"mme_ops\": " << s.mme_ops
       << ", \"tpc_ops\": " << s.tpc_ops
       << ", \"edma_ops\": " << s.edma_ops
       << ", \"flops\": " << s.flops
       << ", \"incl_flops\": " << s.incl_flops
       << ", \"bf16_flops\": " << s.bf16_flops
       << ", \"fp16_flops\": " << s.fp16_flops
       << ", \"fp8_flops\": " << s.fp8_flops
       << ", \"hbm_bytes\": " << s.hbm_bytes
       << ", \"incl_hbm_bytes\": " << s.incl_hbm_bytes
       << ", \"comm_bytes\": " << s.comm_bytes
       << ", \"incl_comm_bytes\": " << s.incl_comm_bytes
       << ", \"tflops\": "; emit_opt_double(tflops, tc && !s.incl_unknown_flops && ref_s > 0.0);
    os << ", \"hbm_gbs\": "; emit_opt_double(hbm_gbs, tc && !s.incl_unknown_hbm && ref_s > 0.0);
    os << ", \"comm_gbps\": "; emit_opt_double(comm_gbps, tc && ref_s > 0.0);
    os << "}";
  }
  os << "\n  ],\n";

  const double gc_ms = static_cast<double>(r.graph_compute_ns) * 1e-6;
  const double gm_ms = static_cast<double>(r.graph_exposed_comm_ns) * 1e-6;
  const double gov_ms = static_cast<double>(r.graph_overlap_window_ns) * 1e-6;
  const double g_tot = gc_ms + gm_ms;
  const double g_rdma_gbps =
      (r.graph_exposed_comm_ns > 0ull && r.graph_comm_bytes > 0ull)
          ? (static_cast<double>(r.graph_comm_bytes) * 8.0 /
             static_cast<double>(r.graph_exposed_comm_ns))
          : 0.0;
  const uint64_t g_comm_steps = r.graph_serial_comm_steps + r.graph_overlapped_comm_steps;
  os << "  \"graph_replays\": {\n";
  os << "    \"replays\": " << r.total_graph_replays << ",\n";
  os << "    \"total_hw_ms\": "; emit_opt_double(g_tot, tc); os << ",\n";
  os << "    \"compute_hw_ms\": "; emit_opt_double(gc_ms, tc); os << ",\n";
  os << "    \"exposed_comm_hw_ms\": "; emit_opt_double(gm_ms, tc); os << ",\n";
  os << "    \"overlap_compute_window_ms\": "; emit_opt_double(gov_ms, tc); os << ",\n";
  os << "    \"compute_pct\": "; emit_opt_double(g_tot > 0.0 ? 100.0 * gc_ms / g_tot : 0.0, tc && g_tot > 0.0); os << ",\n";
  os << "    \"exposed_comm_pct\": "; emit_opt_double(g_tot > 0.0 ? 100.0 * gm_ms / g_tot : 0.0, tc && g_tot > 0.0); os << ",\n";
  os << "    \"compute_segments\": " << r.graph_compute_segs << ",\n";
  os << "    \"comm_steps\": " << g_comm_steps << ",\n";
  os << "    \"serial_comm_steps\": " << r.graph_serial_comm_steps << ",\n";
  os << "    \"overlapped_comm_steps\": " << r.graph_overlapped_comm_steps << ",\n";
  os << "    \"comm_bytes\": " << r.graph_comm_bytes << ",\n";
  os << "    \"rdma_gbps\": "; emit_opt_double(g_rdma_gbps, tc && r.graph_exposed_comm_ns > 0ull); os << ",\n";
  os << "    \"steps\": [\n";
  for (size_t i = 0; i < r.graph_steps.size(); ++i) {
    const auto& gs = r.graph_steps[i];
    const bool has_cnt = (gs.count > 0u);
    const double avg_ms =
        has_cnt ? (static_cast<double>(gs.hw_ns) * 1e-6 / static_cast<double>(gs.count)) : 0.0;
    const double avg_ov_ms =
        has_cnt ? (static_cast<double>(gs.overlap_window_ns) * 1e-6 / static_cast<double>(gs.count))
                : 0.0;
    const std::string& lbl =
        !gs.label.empty() ? gs.label : (gs.is_comm ? std::string("comm") : std::string("compute"));
    if (i > 0) os << ",\n";
    os << "      {\"graph_id\": " << gs.graph_id
       << ", \"step\": " << gs.step_idx
       << ", \"kind\": \"" << (gs.is_comm ? "comm" : "compute") << "\""
       << ", \"label\": \"" << prof_json_escape(lbl) << "\""
       << ", \"overlapped\": " << (gs.overlapped ? "true" : "false")
       << ", \"count\": " << gs.count
       << ", \"avg_hw_ms\": "; emit_opt_double(avg_ms, tc && has_cnt);
    os << ", \"avg_overlap_window_ms\": "; emit_opt_double(avg_ov_ms, tc && has_cnt);
    os << ", \"mme_ops\": " << (has_cnt ? gs.mme_ops / gs.count : 0u)
       << ", \"tpc_ops\": " << (has_cnt ? gs.tpc_ops / gs.count : 0u)
       << ", \"edma_ops\": " << (has_cnt ? gs.edma_ops / gs.count : 0u)
       << ", \"pred_exec_mme_ops\": " << (has_cnt ? gs.pred_exec_mme_ops / gs.count : 0u)
       << ", \"pred_skip_mme_ops\": " << (has_cnt ? gs.pred_skip_mme_ops / gs.count : 0u)
       << ", \"unknown_flops_ops\": " << (has_cnt ? gs.unknown_flops_ops / gs.count : 0u)
       << ", \"unknown_hbm_ops\": " << (has_cnt ? gs.unknown_hbm_ops / gs.count : 0u)
       << ", \"bf16_flops\": " << (has_cnt ? gs.bf16_flops / gs.count : 0u)
       << ", \"fp16_flops\": " << (has_cnt ? gs.fp16_flops / gs.count : 0u)
       << ", \"fp8_flops\": " << (has_cnt ? gs.fp8_flops / gs.count : 0u)
       << ", \"hbm_bytes\": " << (has_cnt ? gs.hbm_bytes / gs.count : 0u)
       << ", \"comm_bytes\": " << (has_cnt ? gs.comm_bytes / gs.count : 0u) << "}";
  }
  os << "\n    ]\n";
  os << "  }\n";
  os << "}\n";
  return os.str();
}

}  // namespace gaudirt::detail
