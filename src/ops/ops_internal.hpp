// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gaudirt/ops/ops.hpp"
#include "addr_overlap.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gaudirt::ops::detail {

inline constexpr uint32_t kNumTpcCores = 24u;
inline constexpr uint32_t kMaxTpcDimI32 =
    static_cast<uint32_t>(std::numeric_limits<int32_t>::max());

inline bool has_addr(const AddrRef& r) {
  return r.addr != 0ull || r.is_patched();
}

inline bool same_addr(const AddrRef& a, const AddrRef& b) {
  if (a.is_patched() || b.is_patched()) {
    return a.is_patched() && b.is_patched() &&
           a.graph_id == b.graph_id &&
           a.patch_id == b.patch_id &&
           a.patch_offset == b.patch_offset;
  }
  return a.addr != 0ull && a.addr == b.addr;
}

// Pre-flight Gaudi2 per-GraphExec Virtual SOB budget check before recording any op into a
// capturing Stream so an over-budget call throws cleanly without mutating the graph.
inline void check_capture_op_budget(const Stream& stream,
                                    size_t need_tpc,
                                    size_t need_mme,
                                    const char* where,
                                    const char* hint = nullptr) {
  if (!stream.is_capturing()) return;
  const size_t used_tpc = stream.captured_tpc_ops();
  const size_t used_mme = stream.captured_mme_ops();
  const bool tpc_over = (need_tpc > kMaxGraphTpcOps) || (used_tpc > kMaxGraphTpcOps - need_tpc);
  const bool mme_over = (need_mme > kMaxGraphMmeOps) || (used_mme > kMaxGraphMmeOps - need_mme);
  if (tpc_over || mme_over) {
    std::ostringstream oss;
    oss << where << ": capture Virtual SOB budget exceeded before recording "
        << "(need tpc=" << need_tpc << ", mme_acts=" << need_mme
        << "; already captured tpc=" << used_tpc << "/" << kMaxGraphTpcOps
        << ", mme_acts=" << used_mme << "/" << kMaxGraphMmeOps << ")";
    if (hint && hint[0] != '\0') {
      oss << "; " << hint;
    }
    throw std::runtime_error(oss.str());
  }
}

inline uint32_t div_ceil(uint32_t a, uint32_t b) {
  return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

inline void check_tpc_dim_i32(uint64_t val, const char* where, const char* dim_name) {
  if (val == 0ull || val > static_cast<uint64_t>(kMaxTpcDimI32)) {
    throw std::invalid_argument(std::string(where) + ": " + dim_name +
                                " must be in [1, INT32_MAX]");
  }
}

// Process-wide cache of prebuilt CodegenKernelSpecs so hot Eager calls never
// rebuild IR strings or re-run canonical SHA-256 hashing.
inline std::pair<std::mutex&, std::unordered_map<std::string, CodegenKernelSpec>&>
codegen_spec_cache() {
  static std::mutex mu;
  static std::unordered_map<std::string, CodegenKernelSpec> table;
  return {mu, table};
}

template <typename BuilderFn>
const CodegenKernelSpec& get_cached_spec(std::string_view spec_key, BuilderFn&& build_fn) {
  auto [mu, table] = codegen_spec_cache();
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

inline TpcLaunchParams make_row_launch(uint32_t rows, uint32_t prefer_mult = 1u) {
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

inline TpcLaunchParams make_2d_tile_launch(uint32_t dim0, uint32_t dim1) {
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

inline uint32_t output_cacheline_row_mult(const std::vector<TensorDesc>& outputs) {
  uint32_t mult = 1u;
  for (const auto& t : outputs) {
    if (t.ndims < 2u || t.dims[0] == 0u) continue;
    const uint64_t row_bytes = static_cast<uint64_t>(t.dims[0]) * dtype_size(t.dtype);
    const uint32_t g = static_cast<uint32_t>(std::gcd<uint64_t>(256ull, row_bytes));
    const uint32_t m = 256u / std::max(1u, g);
    mult = std::lcm(mult, m);
    if (mult >= 256u) return 256u;
  }
  return mult;
}

inline TpcLaunchParams make_cacheline_row_launch(uint32_t rows,
                                                 const std::vector<TensorDesc>& outputs) {
  const uint32_t row_mult = output_cacheline_row_mult(outputs);
  if (row_mult == 1u) {
    return make_row_launch(rows);
  }
  const uint32_t raw_box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
  const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  lp.box = {box_r, 1u, 1u, 1u, 1u};
  return lp;
}

inline std::string dtype_tag(DType dt) {
  switch (dt) {
    case DType::BF16:    return "bf16";
    case DType::FP16:    return "fp16";
    case DType::FP32:    return "fp32";
    case DType::FP8_143: return "fp8_143";
    case DType::INT32:   return "i32";
    case DType::UINT8:   return "u8";
    default:
      throw std::invalid_argument("Unsupported L2 ops DType");
  }
}

}  // namespace gaudirt::ops::detail
