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

// Tile schedules allocate their entire working set before the first launch.
// Report that reservation (including alignment), then return it on all exits.
class SramReservation {
 public:
  explicit SramReservation(SramArena& arena) : arena_(arena), mark_(arena.mark()) {}
  ~SramReservation() { arena_.restore(mark_); }
  SramReservation(const SramReservation&) = delete;
  SramReservation& operator=(const SramReservation&) = delete;
  size_t bytes() const { return arena_.used() - mark_; }

 private:
  SramArena& arena_;
  size_t mark_;
};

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

// Pre-flight Gaudi2 per-segment Virtual SOB budget check before recording an atomic L2 op
// into a capturing Stream. Fails fast before mutation if the single op exceeds one hardware
// segment (kMaxGraphTpcOps / kMaxGraphMmeOps); otherwise auto-seals the prior Compute segment
// when remaining segment headroom is insufficient so the op records atomically into one segment.
inline void check_capture_op_budget(Stream& stream,
                                    size_t need_tpc,
                                    size_t need_mme,
                                    const char* where,
                                    const char* hint = nullptr) {
  if (!stream.is_capturing()) return;
  if (need_tpc > kMaxGraphTpcOps || need_mme > kMaxGraphMmeOps) {
    std::ostringstream oss;
    oss << where << ": capture Virtual SOB budget exceeded before recording "
        << "(single op needs tpc=" << need_tpc << "/" << kMaxGraphTpcOps
        << ", mme_acts=" << need_mme << "/" << kMaxGraphMmeOps << ")";
    if (hint && hint[0] != '\0') {
      oss << "; " << hint;
    }
    throw std::runtime_error(oss.str());
  }
  stream.reserve_capture_segment(need_mme, need_tpc, /*need_edma=*/0u);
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

inline uint32_t resolve_outer_stride(uint32_t stride, uint32_t inner_elems,
                                     const char* where, const char* stride_name) {
  if (stride == 0u) return inner_elems;
  if (stride < inner_elems) {
    throw std::invalid_argument(std::string(where) + ": " + stride_name +
                                " must be 0 (contiguous) or >= inner dimension size");
  }
  return stride;
}

inline TensorDesc make_2d_read_desc(AddrRef addr, DType dt,
                                    uint32_t cols, uint32_t rows,
                                    uint32_t row_stride,
                                    const char* where, const char* stride_name) {
  const uint32_t eff = resolve_outer_stride(row_stride, cols, where, stride_name);
  if (eff == cols) {
    return TensorDesc::read(addr, dt, {cols, rows});
  }
  return TensorDesc::strided(addr, dt, Access::Read, {cols, rows}, {1u, eff});
}

inline TensorDesc make_3d_read_desc(AddrRef addr, DType dt,
                                    uint32_t d0, uint32_t d1, uint32_t d2,
                                    uint32_t d2_stride,
                                    const char* where, const char* stride_name) {
  const uint64_t inner64 = static_cast<uint64_t>(d0) * static_cast<uint64_t>(d1);
  if (inner64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::invalid_argument(std::string(where) + ": inner 3D stride overflows uint32");
  }
  const uint32_t inner = static_cast<uint32_t>(inner64);
  const uint32_t eff = resolve_outer_stride(d2_stride, inner, where, stride_name);
  if (eff == inner) {
    return TensorDesc::read(addr, dt, {d0, d1, d2});
  }
  return TensorDesc::strided(addr, dt, Access::Read, {d0, d1, d2}, {1u, d0, eff});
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

inline uint32_t cacheline_row_mult_for_stride(uint64_t row_bytes) {
  if (row_bytes == 0ull) return 1u;
  const uint32_t g = static_cast<uint32_t>(std::gcd<uint64_t>(256ull, row_bytes));
  return 256u / std::max(1u, g);
}

inline uint32_t output_cacheline_row_mult(const std::vector<TensorDesc>& outputs) {
  uint32_t mult = 1u;
  for (const auto& t : outputs) {
    if (t.ndims == 0u || t.dims[0] == 0u) continue;
    // 1D row-indexed outputs (e.g. `{rows}` INT32) have 1-element stride per row;
    // >=2D outputs have `dims[0]` elements per row.
    const uint64_t row_bytes = (t.ndims == 1u)
        ? static_cast<uint64_t>(dtype_size(t.dtype))
        : static_cast<uint64_t>(t.dims[0]) * dtype_size(t.dtype);
    const uint32_t m = cacheline_row_mult_for_stride(row_bytes);
    mult = std::lcm(mult, m);
    if (mult >= 256u) return 256u;
  }
  return mult;
}

inline bool outputs_aligned_256(Stream& stream, const std::vector<TensorDesc>& outputs) {
  for (const auto& t : outputs) {
    if (!stream.try_require_aligned(t.addr, 256u)) return false;
  }
  return true;
}

// Strict 256B-isolated row launch: never drops `row_mult` for small `rows` (unlike
// `make_row_launch`'s advisory `prefer_mult`). When `row_mult > 1` and `!base_aligned`,
// falls back to a single TPC core (`box[0] = rows`) to eliminate cross-core write tearing.
inline TpcLaunchParams make_aligned_row_launch(uint32_t rows, uint32_t row_mult,
                                               bool base_aligned = true) {
  if (row_mult <= 1u) {
    return make_row_launch(rows);
  }
  TpcLaunchParams lp{};
  lp.grid = {rows, 1u, 1u, 1u, 1u};
  if (!base_aligned) {
    lp.box = {rows, 1u, 1u, 1u, 1u};
    return lp;
  }
  const uint32_t raw_box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
  const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
  lp.box = {box_r, 1u, 1u, 1u, 1u};
  return lp;
}

inline TpcLaunchParams make_cacheline_row_launch(uint32_t rows,
                                                 const std::vector<TensorDesc>& outputs) {
  return make_aligned_row_launch(rows, output_cacheline_row_mult(outputs), /*base_aligned=*/true);
}

inline TpcLaunchParams make_cacheline_row_launch(Stream& stream,
                                                 uint32_t rows,
                                                 const std::vector<TensorDesc>& outputs) {
  const uint32_t row_mult = output_cacheline_row_mult(outputs);
  const bool aligned = (row_mult <= 1u) || outputs_aligned_256(stream, outputs);
  return make_aligned_row_launch(rows, row_mult, aligned);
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
