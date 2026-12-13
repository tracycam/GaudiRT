// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "ops_internal.hpp"
#include "vliw/indexing_vliw.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaudirt::ops {

using detail::check_tpc_dim_i32;
using detail::div_ceil;
using detail::dtype_tag;
using detail::has_addr;
using detail::kNumTpcCores;
using detail::make_2d_tile_launch;
using detail::make_cacheline_row_launch;
using detail::output_cacheline_row_mult;
using detail::same_addr;

namespace {

uint32_t check_indexing_dtype_elems_per_vec(DType dt, const char* where) {
  switch (dt) {
    case DType::FP32:
    case DType::INT32:
      return 64u;
    case DType::BF16:
    case DType::FP16:
      return 128u;
    case DType::FP8_143:
    case DType::UINT8:
      return 256u;
    default:
      throw std::invalid_argument(std::string(where) + ": unsupported DType");
  }
}

TensorDesc make_indices_1d_desc(AddrRef indices, uint32_t count, bool indices_are_i64) {
  return indices_are_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, count})
      : TensorDesc::read(indices, DType::INT32, {count});
}

TensorDesc make_indices_2d_desc(AddrRef indices, uint32_t cols, uint32_t rows,
                                bool indices_are_i64) {
  return indices_are_i64
      ? TensorDesc::read(indices, DType::INT32, {2u, cols, rows})
      : TensorDesc::read(indices, DType::INT32, {cols, rows});
}

}  // namespace

void row_gather(Stream& stream, KernelCache& cache,
                AddrRef src, AddrRef indices, AddrRef out,
                uint32_t num_out_rows, uint32_t num_src_rows, uint32_t row_elems,
                DType dtype, bool indices_are_i64, bool skip_negative,
                uint32_t src_col_stride, uint32_t src_row_stride,
                uint32_t rshift_i32) {
  check_tpc_dim_i32(num_out_rows, "row_gather", "num_out_rows");
  check_tpc_dim_i32(num_src_rows, "row_gather", "num_src_rows");
  check_tpc_dim_i32(row_elems, "row_gather", "row_elems");
  if (!has_addr(src) || !has_addr(indices) || !has_addr(out)) {
    throw std::invalid_argument("row_gather: null device address");
  }
  if (src_col_stride == 0u) {
    throw std::invalid_argument("row_gather: src_col_stride must be >= 1");
  }
  const uint64_t min_src_cols =
      static_cast<uint64_t>(row_elems - 1u) * src_col_stride + 1ull;
  const uint64_t eff_src_stride =
      (src_row_stride == 0u) ? (static_cast<uint64_t>(row_elems) * src_col_stride)
                             : static_cast<uint64_t>(src_row_stride);
  check_tpc_dim_i32(eff_src_stride, "row_gather", "src_row_stride");
  if (eff_src_stride < min_src_cols) {
    throw std::invalid_argument(
        "row_gather: src_row_stride is smaller than (row_elems - 1) * src_col_stride + 1");
  }

  const uint32_t elems_per_vec = check_indexing_dtype_elems_per_vec(dtype, "row_gather");
  const uint64_t esz = static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t src_bytes = static_cast<uint64_t>(num_src_rows) * eff_src_stride * esz;
  const uint64_t idx_bytes = static_cast<uint64_t>(num_out_rows) * (indices_are_i64 ? 8ull : 4ull);
  const uint64_t out_bytes = static_cast<uint64_t>(num_out_rows) * row_elems * esz;
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          src, static_cast<size_t>(src_bytes));
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          indices, static_cast<size_t>(idx_bytes));

  const TensorDesc src_desc = TensorDesc::read(
      src, dtype, {static_cast<uint32_t>(eff_src_stride), num_src_rows});
  const TensorDesc idx_desc = make_indices_1d_desc(indices, num_out_rows, indices_are_i64);
  const TensorDesc out_desc = TensorDesc::contiguous(
      out, dtype, skip_negative ? Access::ReadWrite : Access::Write,
      {row_elems, num_out_rows});

  if (src_col_stride == 1u && rshift_i32 == 0u) {
    const std::string key = "idx_row_gather_vec_e" + std::to_string(elems_per_vec) +
                            "_i64_" + (indices_are_i64 ? "1" : "0") +
                            "_skip_" + (skip_negative ? "1" : "0");
    const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
      return vliw::emit_row_gather_vec_vliw(elems_per_vec, indices_are_i64, skip_negative);
    });
    const uint32_t col_blocks = div_ceil(row_elems, elems_per_vec);
    const uint32_t row_mult = output_cacheline_row_mult({out_desc});
    TpcLaunchParams lp{};
    if (row_mult == 1u) {
      lp = make_2d_tile_launch(col_blocks, num_out_rows);
    } else {
      const uint32_t raw_box_r = std::max(1u, div_ceil(num_out_rows, kNumTpcCores));
      const uint32_t box_r = div_ceil(raw_box_r, row_mult) * row_mult;
      lp.grid = {col_blocks, num_out_rows, 1u, 1u, 1u};
      lp.box = {col_blocks, box_r, 1u, 1u, 1u};
    }
    stream.tpc(kern, {src_desc, idx_desc, out_desc}, lp);
    return;
  }

  if (dtype != DType::INT32) {
    throw std::invalid_argument(
        "row_gather: strided gather or rshift_i32 > 0 requires DType::INT32");
  }
  if (rshift_i32 >= 32u) {
    throw std::invalid_argument("row_gather: rshift_i32 must be in [0, 31]");
  }
  const std::string key = "idx_row_gather_strided_i32_i64_" +
                          std::string(indices_are_i64 ? "1" : "0") +
                          "_skip_" + (skip_negative ? "1" : "0") +
                          "_sh_" + std::to_string(rshift_i32);
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_row_gather_strided_i32_vliw(indices_are_i64, skip_negative, rshift_i32);
  });
  TpcLaunchParams lp = make_cacheline_row_launch(num_out_rows, {out_desc});
  lp.srfs = {SrfArg(src_col_stride)};
  stream.tpc(kern, {src_desc, idx_desc, out_desc}, lp);
}

void row_scatter(Stream& stream, KernelCache& cache,
                 AddrRef src, AddrRef indices, AddrRef dst,
                 uint32_t num_in_rows, uint32_t num_dst_rows, uint32_t row_elems,
                 DType dtype, bool indices_are_i64, bool fill_zero,
                 uint32_t dst_row_stride) {
  check_tpc_dim_i32(num_in_rows, "row_scatter", "num_in_rows");
  check_tpc_dim_i32(num_dst_rows, "row_scatter", "num_dst_rows");
  check_tpc_dim_i32(row_elems, "row_scatter", "row_elems");
  if (!has_addr(indices) || !has_addr(dst) || (!fill_zero && !has_addr(src))) {
    throw std::invalid_argument("row_scatter: null device address");
  }
  const uint32_t eff_dst_stride = (dst_row_stride == 0u) ? row_elems : dst_row_stride;
  check_tpc_dim_i32(eff_dst_stride, "row_scatter", "dst_row_stride");
  if (eff_dst_stride < row_elems) {
    throw std::invalid_argument("row_scatter: dst_row_stride must be 0 or >= row_elems");
  }
  const uint32_t elems_per_vec = check_indexing_dtype_elems_per_vec(dtype, "row_scatter");
  const uint64_t esz = static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t dst_span_elems =
      static_cast<uint64_t>(num_dst_rows - 1u) * eff_dst_stride + row_elems;
  const uint64_t dst_bytes = dst_span_elems * esz;
  const uint64_t idx_bytes = static_cast<uint64_t>(num_in_rows) * (indices_are_i64 ? 8ull : 4ull);
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes),
                          indices, static_cast<size_t>(idx_bytes));
  if (!fill_zero) {
    const uint64_t src_bytes = static_cast<uint64_t>(num_in_rows) * row_elems * esz;
    stream.require_disjoint(dst, static_cast<size_t>(dst_bytes),
                            src, static_cast<size_t>(src_bytes));
  }

  const std::string key = "idx_row_scatter_vec_e" + std::to_string(elems_per_vec) +
                          "_i64_" + (indices_are_i64 ? "1" : "0") +
                          "_zero_" + (fill_zero ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_row_scatter_vec_vliw(elems_per_vec, indices_are_i64, fill_zero);
  });

  const TensorDesc idx_desc = make_indices_1d_desc(indices, num_in_rows, indices_are_i64);
  const TensorDesc dst_desc = (eff_dst_stride == row_elems)
      ? TensorDesc::read_write(dst, dtype, {row_elems, num_dst_rows})
      : TensorDesc::strided(dst, dtype, Access::ReadWrite,
                            {row_elems, num_dst_rows}, {1u, eff_dst_stride});

  const uint32_t col_blocks = div_ceil(row_elems, elems_per_vec);
  const uint64_t stride_bytes = static_cast<uint64_t>(eff_dst_stride) * esz;
  const bool dst_aligned_256 = dst.is_patched()
      ? ((dst.patch_offset % 256ll) == 0ll)
      : ((dst.addr % 256ull) == 0ull);
  TpcLaunchParams lp{};
  if ((stride_bytes % 256ull) == 0ull && dst_aligned_256) {
    // Every destination row and every 256B col_block starts on its own 256B L1 cacheline
    // -> full 24-core parallel scatter with zero cross-core L1 write-back races (Pitfall #9).
    lp = make_2d_tile_launch(col_blocks, num_in_rows);
  } else {
    // Non-256B-aligned destination rows or sliced column base could share an L1 cacheline
    // across arbitrary indices: run single-core coherent scatter (still zero staging copy).
    lp.grid = {col_blocks, num_in_rows, 1u, 1u, 1u};
    lp.box = {col_blocks, num_in_rows, 1u, 1u, 1u};
  }

  if (fill_zero) {
    stream.tpc(kern, {idx_desc, dst_desc}, lp);
  } else {
    const TensorDesc src_desc = TensorDesc::read(src, dtype, {row_elems, num_in_rows});
    stream.tpc(kern, {src_desc, idx_desc, dst_desc}, lp);
  }
}

void gather_dim1(Stream& stream, KernelCache& cache,
                 AddrRef src, AddrRef indices, AddrRef out,
                 uint32_t rows, uint32_t src_cols, uint32_t out_cols,
                 DType dtype, bool indices_are_i64) {
  check_tpc_dim_i32(rows, "gather_dim1", "rows");
  check_tpc_dim_i32(src_cols, "gather_dim1", "src_cols");
  check_tpc_dim_i32(out_cols, "gather_dim1", "out_cols");
  (void)check_indexing_dtype_elems_per_vec(dtype, "gather_dim1");
  if (!has_addr(src) || !has_addr(indices) || !has_addr(out)) {
    throw std::invalid_argument("gather_dim1: null device address");
  }
  const uint64_t esz = static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t out_bytes = static_cast<uint64_t>(rows) * out_cols * esz;
  const uint64_t src_bytes = static_cast<uint64_t>(rows) * src_cols * esz;
  const uint64_t idx_bytes =
      static_cast<uint64_t>(rows) * out_cols * (indices_are_i64 ? 8ull : 4ull);
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          src, static_cast<size_t>(src_bytes));
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          indices, static_cast<size_t>(idx_bytes));

  const std::string key = "idx_gather_dim1_i64_" + std::string(indices_are_i64 ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_gather_dim1_vliw(indices_are_i64);
  });

  const TensorDesc src_desc = TensorDesc::read(src, dtype, {src_cols, rows});
  const TensorDesc idx_desc = make_indices_2d_desc(indices, out_cols, rows, indices_are_i64);
  const TensorDesc out_desc = TensorDesc::write(out, dtype, {out_cols, rows});
  const TpcLaunchParams lp = make_cacheline_row_launch(rows, {out_desc});
  stream.tpc(kern, {src_desc, idx_desc, out_desc}, lp);
}

void scatter_dim1(Stream& stream, KernelCache& cache,
                  AddrRef src, AddrRef indices, AddrRef dst,
                  uint32_t rows, uint32_t src_cols, uint32_t dst_cols,
                  DType dtype, bool indices_are_i64,
                  bool fill_scalar, uint32_t scalar_bits) {
  check_tpc_dim_i32(rows, "scatter_dim1", "rows");
  check_tpc_dim_i32(src_cols, "scatter_dim1", "src_cols");
  check_tpc_dim_i32(dst_cols, "scatter_dim1", "dst_cols");
  (void)check_indexing_dtype_elems_per_vec(dtype, "scatter_dim1");
  if (!has_addr(indices) || !has_addr(dst) || (!fill_scalar && !has_addr(src))) {
    throw std::invalid_argument("scatter_dim1: null device address");
  }
  const uint64_t esz = static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t dst_bytes = static_cast<uint64_t>(rows) * dst_cols * esz;
  const uint64_t idx_bytes =
      static_cast<uint64_t>(rows) * src_cols * (indices_are_i64 ? 8ull : 4ull);
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes),
                          indices, static_cast<size_t>(idx_bytes));
  if (!fill_scalar) {
    const uint64_t src_bytes = static_cast<uint64_t>(rows) * src_cols * esz;
    stream.require_disjoint(dst, static_cast<size_t>(dst_bytes),
                            src, static_cast<size_t>(src_bytes));
  }

  const std::string key = "idx_scatter_dim1_i64_" + std::string(indices_are_i64 ? "1" : "0") +
                          "_fill_" + (fill_scalar ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_scatter_dim1_vliw(indices_are_i64, fill_scalar);
  });

  const TensorDesc idx_desc = make_indices_2d_desc(indices, src_cols, rows, indices_are_i64);
  const TensorDesc dst_desc = TensorDesc::read_write(dst, dtype, {dst_cols, rows});
  TpcLaunchParams lp = make_cacheline_row_launch(rows, {dst_desc});
  if (fill_scalar) {
    lp.srfs = {SrfArg(scalar_bits)};
    stream.tpc(kern, {idx_desc, dst_desc}, lp);
  } else {
    const TensorDesc src_desc = TensorDesc::read(src, dtype, {src_cols, rows});
    stream.tpc(kern, {src_desc, idx_desc, dst_desc}, lp);
  }
}

void cumsum_last_dim(Stream& stream, KernelCache& cache,
                     AddrRef in, AddrRef out,
                     uint32_t rows, uint32_t cols,
                     DType dtype, bool exclusive) {
  check_tpc_dim_i32(rows, "cumsum_last_dim", "rows");
  check_tpc_dim_i32(cols, "cumsum_last_dim", "cols");
  if (dtype != DType::INT32 && dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("cumsum_last_dim: dtype must be INT32, FP32, or BF16");
  }
  if (!has_addr(in) || !has_addr(out)) {
    throw std::invalid_argument("cumsum_last_dim: null device address");
  }
  const bool inplace = same_addr(in, out);
  const uint64_t bytes = static_cast<uint64_t>(rows) * cols * dtype_size(dtype);
  if (!inplace) {
    stream.require_disjoint(out, static_cast<size_t>(bytes),
                            in, static_cast<size_t>(bytes));
  }

  const std::string key = "idx_cumsum_" + dtype_tag(dtype) +
                          (exclusive ? "_excl" : "_incl");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_cumsum_last_dim_vliw(dtype, exclusive);
  });

  const TensorDesc in_desc = TensorDesc::read(in, dtype, {cols, rows});
  const TensorDesc out_desc = TensorDesc::contiguous(
      out, dtype, inplace ? Access::ReadWrite : Access::Write, {cols, rows});
  const TpcLaunchParams lp = make_cacheline_row_launch(rows, {out_desc});
  stream.tpc(kern, {in_desc, out_desc}, lp);
}

void cummax_last_dim(Stream& stream, KernelCache& cache,
                     AddrRef in, AddrRef out_values, AddrRef out_indices,
                     uint32_t rows, uint32_t cols, DType dtype) {
  check_tpc_dim_i32(rows, "cummax_last_dim", "rows");
  check_tpc_dim_i32(cols, "cummax_last_dim", "cols");
  if (dtype != DType::INT32 && dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("cummax_last_dim: dtype must be INT32, FP32, or BF16");
  }
  if (!has_addr(in) || !has_addr(out_values) || !has_addr(out_indices)) {
    throw std::invalid_argument("cummax_last_dim: null device address");
  }
  const bool inplace = same_addr(in, out_values);
  const uint64_t val_bytes = static_cast<uint64_t>(rows) * cols * dtype_size(dtype);
  const uint64_t idx_bytes = static_cast<uint64_t>(rows) * cols * sizeof(int32_t);
  if (!inplace) {
    stream.require_disjoint(out_values, static_cast<size_t>(val_bytes),
                            in, static_cast<size_t>(val_bytes));
  }
  stream.require_disjoint(out_indices, static_cast<size_t>(idx_bytes),
                          in, static_cast<size_t>(val_bytes));
  stream.require_disjoint(out_indices, static_cast<size_t>(idx_bytes),
                          out_values, static_cast<size_t>(val_bytes));

  const std::string key = "idx_cummax_" + dtype_tag(dtype);
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_cummax_last_dim_vliw(dtype);
  });

  const TensorDesc in_desc = TensorDesc::read(in, dtype, {cols, rows});
  const TensorDesc val_desc = TensorDesc::contiguous(
      out_values, dtype, inplace ? Access::ReadWrite : Access::Write, {cols, rows});
  const TensorDesc idx_desc = TensorDesc::write(out_indices, DType::INT32, {cols, rows});
  const TpcLaunchParams lp = make_cacheline_row_launch(rows, {val_desc, idx_desc});
  stream.tpc(kern, {in_desc, val_desc, idx_desc}, lp);
}

void integer_arange(Stream& stream, KernelCache& cache, AddrRef out,
                    uint32_t count, int64_t start, int64_t step, bool wide) {
  if (step == 0 || count > (0x7fffffffu >> static_cast<unsigned>(wide))) {
    throw std::invalid_argument("integer_arange: invalid step or count");
  }
  if (!count) return;
  if (!has_addr(out)) throw std::invalid_argument("integer_arange: null output");
  const uint32_t words = wide ? count * 2u : count;
  const auto& kern = cache.load_aot(wide ? "common/arange_i64" : "common/arange_i32");
  auto lp = detail::make_row_launch(div_ceil(words, 64u));
  if ((out.is_patched() ? out.patch_offset : out.addr) % 256u) {
    lp.box = lp.grid;
    lp.enable_two_boxes = false;
  }
  lp.srfs = {SrfArg(static_cast<uint32_t>(start)), SrfArg(static_cast<uint32_t>(step)),
             SrfArg(static_cast<uint32_t>(static_cast<uint64_t>(start) >> 32)),
             SrfArg(static_cast<uint32_t>(static_cast<uint64_t>(step) >> 32))};
  stream.tpc(kern, {TensorDesc::write(out, DType::INT32, {words})}, lp);
}

void row_topk(Stream& stream, KernelCache& cache,
              AddrRef in, AddrRef out_values, AddrRef out_indices,
              uint32_t rows, uint32_t cols, uint32_t k,
              DType dtype, bool largest) {
  check_tpc_dim_i32(rows, "row_topk", "rows");
  check_tpc_dim_i32(cols, "row_topk", "cols");
  check_tpc_dim_i32(k, "row_topk", "k");
  if (k > cols) {
    throw std::invalid_argument("row_topk: k must be <= cols");
  }
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("row_topk: dtype must be FP32 or BF16");
  }
  if (!has_addr(in) || !has_addr(out_values) || !has_addr(out_indices)) {
    throw std::invalid_argument("row_topk: null device address");
  }

  const uint64_t in_bytes = static_cast<uint64_t>(rows) * cols * dtype_size(dtype);
  const uint64_t val_bytes = static_cast<uint64_t>(rows) * k * dtype_size(dtype);
  const uint64_t idx_bytes = static_cast<uint64_t>(rows) * k * sizeof(int32_t);
  stream.require_disjoint(out_values, static_cast<size_t>(val_bytes),
                          in, static_cast<size_t>(in_bytes));
  stream.require_disjoint(out_indices, static_cast<size_t>(idx_bytes),
                          in, static_cast<size_t>(in_bytes));
  stream.require_disjoint(out_values, static_cast<size_t>(val_bytes),
                          out_indices, static_cast<size_t>(idx_bytes));

  const std::string key = "idx_row_topk_" + dtype_tag(dtype) +
                          (largest ? "_max" : "_min");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_row_topk_vliw(dtype, largest);
  });

  const TensorDesc in_desc = TensorDesc::read(in, dtype, {cols, rows});
  const TensorDesc val_desc = TensorDesc::write(out_values, dtype, {k, rows});
  const TensorDesc idx_desc = TensorDesc::write(out_indices, DType::INT32, {k, rows});
  const TpcLaunchParams lp = make_cacheline_row_launch(rows, {val_desc, idx_desc});
  stream.tpc(kern, {in_desc, val_desc, idx_desc}, lp);
}

}  // namespace gaudirt::ops
