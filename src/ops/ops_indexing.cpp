// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "ops_internal.hpp"
#include "indexing_plan.hpp"
#include "streaming_plan.hpp"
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

// Disjoint output cache lines are the unit of parallelism. In a ragged
// matrix the last and first columns of adjacent rows can share a line.
TpcLaunchParams gather_launch(Stream& stream, AddrRef dst, const TensorDesc& out,
                              uint32_t rows, uint32_t cols, uint32_t line_elems) {
  const bool aligned = stream.try_require_aligned(dst, 256u);
  if (aligned && (rows == 1u || cols % line_elems == 0u)) {
    auto lp = make_2d_tile_launch(div_ceil(cols, line_elems), rows);
    lp.grid[0] = cols;
    lp.box[0] *= line_elems;
    return lp;
  }
  TpcLaunchParams lp{};
  lp.grid = {cols, rows, 1u, 1u, 1u};
  lp.box = {cols, aligned ? make_cacheline_row_launch(rows, {out}).box[0] : rows, 1u, 1u, 1u};
  return lp;
}

}  // namespace

void row_gather(Stream& stream, KernelCache& cache,
                AddrRef src, AddrRef indices, AddrRef out,
                uint32_t num_out_rows, uint32_t num_src_rows, uint32_t row_elems,
                DType dtype, bool indices_are_i64, bool skip_negative,
                uint32_t src_col_stride, uint32_t src_row_stride,
                uint32_t rshift_i32, AddrRef oob_flag) {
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

  const TensorDesc src_base = TensorDesc::read(
      src, dtype, {static_cast<uint32_t>(eff_src_stride), num_src_rows});
  const TensorDesc src_desc = skip_negative
      ? src_base.with_dynamic_unknown_bytes()
      : src_base.with_accessed_bytes(out_bytes);
  const TensorDesc idx_desc = make_indices_1d_desc(indices, num_out_rows, indices_are_i64);
  const TensorDesc out_base = TensorDesc::contiguous(
      out, dtype, skip_negative ? Access::ReadWrite : Access::Write,
      {row_elems, num_out_rows});
  const TensorDesc out_desc = skip_negative ? out_base.with_dynamic_unknown_bytes() : out_base;

  const bool check_oob = has_addr(oob_flag);
  const TensorDesc oob_desc =
      TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull);

  if (src_col_stride == 1u && rshift_i32 == 0u) {
    const std::string key = "idx_row_gather_vec_e" + std::to_string(elems_per_vec) +
                            "_i64_" + (indices_are_i64 ? "1" : "0") +
                            "_skip_" + (skip_negative ? "1" : "0") +
                            "_oob_" + (check_oob ? "1" : "0");
    const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
      return vliw::emit_row_gather_vec_vliw(elems_per_vec, indices_are_i64, skip_negative,
                                            check_oob);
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
    if (check_oob) {
      stream.tpc(kern, {src_desc, idx_desc, out_desc, oob_desc}, lp);
    } else {
      stream.tpc(kern, {src_desc, idx_desc, out_desc}, lp);
    }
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
                          "_sh_" + std::to_string(rshift_i32) +
                          "_oob_" + (check_oob ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_row_gather_strided_i32_vliw(indices_are_i64, skip_negative, rshift_i32,
                                                  check_oob);
  });
  auto lp = gather_launch(stream, out, out_desc, num_out_rows, row_elems, elems_per_vec);
  lp.srfs = {SrfArg(src_col_stride)};
  if (check_oob) {
    stream.tpc(kern, {src_desc, idx_desc, out_desc, oob_desc}, lp);
  } else {
    stream.tpc(kern, {src_desc, idx_desc, out_desc}, lp);
  }
}

size_t row_span_scatter_i32(Stream& stream, KernelCache& cache, SramArena& sram,
                            AddrRef src, AddrRef rows, AddrRef starts, AddrRef ends,
                            AddrRef dst, uint32_t count, uint32_t spans,
                            uint32_t height, uint32_t width, bool src_i64, bool rows_i64) {
  if (!spans && !count) return 0;
  if (!has_addr(src) || !has_addr(rows) || !has_addr(starts) || !has_addr(ends) ||
      !has_addr(dst) || !count || !spans || spans > height || !width ||
      count > (detail::kMaxTpcDimI32 >> src_i64) ||
      spans > (detail::kMaxTpcDimI32 >> rows_i64)) {
    throw std::invalid_argument("row_span_scatter_i32: invalid buffers or dimensions");
  }
  check_tpc_dim_i32(height, "row_span_scatter_i32", "height");
  check_tpc_dim_i32(width, "row_span_scatter_i32", "width");
  const size_t bytes = 4ull * height * width;
  const uint32_t row_words = rows_i64 ? 2u : 1u;
  const uint32_t src_words = src_i64 ? 2u : 1u;
  stream.require_disjoint(dst, bytes, src, 4ull * count * src_words);
  stream.require_disjoint(dst, bytes, rows, 4ull * spans * row_words);
  stream.require_disjoint(dst, bytes, starts, 4ull * spans);
  stream.require_disjoint(dst, bytes, ends, 4ull * spans);

  detail::SramReservation workspace(sram);
  const AddrRef offsets = sram.alloc(4ull * spans, 256u);
  const auto& kernel = cache.load_aot("common/row_span_scatter");
  auto lp = detail::make_row_launch(spans);
  // Arbitrary row order makes adjacent rows unsafe to split on shared lines.
  if (width % 64u || !stream.try_require_aligned(dst, 256u)) {
    lp.box = lp.grid;
    lp.enable_two_boxes = false;
  }
  lp.srfs = {SrfArg(row_words), SrfArg(src_words)};
  constexpr auto dt = DType::INT32;
  detail::check_capture_op_budget(stream, 3u, 0u, "row_span_scatter_i32");
  stream.run_batched([&] {
    i32_binary(stream, cache, ends, starts, offsets, spans, Int32BinaryOp::Sub);
    cumsum_last_dim(stream, cache, offsets, offsets, 1u, spans, dt, true);
    stream.tpc(kernel, {
        TensorDesc::read(src, dt, {count * src_words}).with_dynamic_unknown_bytes(),
        TensorDesc::read(rows, dt, {spans * row_words}),
        TensorDesc::read(starts, dt, {spans}),
        TensorDesc::read(ends, dt, {spans}),
        TensorDesc::read(offsets, dt, {spans}),
        TensorDesc::read_write(dst, dt, {width, height}).with_dynamic_unknown_bytes()}, lp);
  });
  return workspace.bytes();
}

void row_scatter(Stream& stream, KernelCache& cache,
                 AddrRef src, AddrRef indices, AddrRef dst,
                 uint32_t num_in_rows, uint32_t num_dst_rows, uint32_t row_elems,
                 DType dtype, bool indices_are_i64, bool fill_zero,
                 uint32_t dst_row_stride, AddrRef oob_flag) {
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

  const bool check_oob = has_addr(oob_flag);
  const std::string key = "idx_row_scatter_vec_e" + std::to_string(elems_per_vec) +
                          "_i64_" + (indices_are_i64 ? "1" : "0") +
                          "_zero_" + (fill_zero ? "1" : "0") +
                          "_oob_" + (check_oob ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_row_scatter_vec_vliw(elems_per_vec, indices_are_i64, fill_zero, check_oob);
  });

  const TensorDesc idx_desc = make_indices_1d_desc(indices, num_in_rows, indices_are_i64);
  const uint64_t scatter_write_bytes =
      static_cast<uint64_t>(num_in_rows) * row_elems * esz;
  const TensorDesc dst_desc = ((eff_dst_stride == row_elems)
      ? TensorDesc::read_write(dst, dtype, {row_elems, num_dst_rows})
      : TensorDesc::strided(dst, dtype, Access::ReadWrite,
                            {row_elems, num_dst_rows}, {1u, eff_dst_stride}))
      .with_accessed_bytes(scatter_write_bytes);
  const TensorDesc oob_desc =
      TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull);

  const uint32_t col_blocks = div_ceil(row_elems, elems_per_vec);
  const uint64_t stride_bytes = static_cast<uint64_t>(eff_dst_stride) * esz;
  TpcLaunchParams lp{};
  if ((stride_bytes % 256ull) == 0ull && stream.try_require_aligned(dst, 256u)) {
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
    if (check_oob) {
      stream.tpc(kern, {idx_desc, dst_desc, oob_desc}, lp);
    } else {
      stream.tpc(kern, {idx_desc, dst_desc}, lp);
    }
  } else {
    const TensorDesc src_desc = TensorDesc::read(src, dtype, {row_elems, num_in_rows});
    if (check_oob) {
      stream.tpc(kern, {src_desc, idx_desc, dst_desc, oob_desc}, lp);
    } else {
      stream.tpc(kern, {src_desc, idx_desc, dst_desc}, lp);
    }
  }
}

void gather_dim1(Stream& stream, KernelCache& cache,
                 AddrRef src, AddrRef indices, AddrRef out,
                 uint32_t rows, uint32_t src_cols, uint32_t out_cols,
                 DType dtype, bool indices_are_i64, AddrRef oob_flag) {
  check_tpc_dim_i32(rows, "gather_dim1", "rows");
  check_tpc_dim_i32(src_cols, "gather_dim1", "src_cols");
  check_tpc_dim_i32(out_cols, "gather_dim1", "out_cols");
  const auto elems_per_vec = check_indexing_dtype_elems_per_vec(dtype, "gather_dim1");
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

  const bool check_oob = has_addr(oob_flag);
  const std::string key = "idx_gather_dim1_i64_" + std::string(indices_are_i64 ? "1" : "0") +
                          "_oob_" + (check_oob ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_gather_dim1_vliw(indices_are_i64, check_oob);
  });

  const TensorDesc src_desc =
      TensorDesc::read(src, dtype, {src_cols, rows}).with_accessed_bytes(out_bytes);
  const TensorDesc idx_desc = make_indices_2d_desc(indices, out_cols, rows, indices_are_i64);
  const TensorDesc out_desc = TensorDesc::write(out, dtype, {out_cols, rows});
  const auto lp = gather_launch(stream, out, out_desc, rows, out_cols, elems_per_vec);
  if (check_oob) {
    const TensorDesc oob_desc =
        TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull);
    stream.tpc(kern, {src_desc, idx_desc, out_desc, oob_desc}, lp);
  } else {
    stream.tpc(kern, {src_desc, idx_desc, out_desc}, lp);
  }
}

void scatter_dim1_ex(Stream& stream, KernelCache& cache,
                     AddrRef src, AddrRef indices, AddrRef dst,
                     uint32_t rows, uint32_t idx_cols, uint32_t src_cols, uint32_t dst_cols,
                     DType dtype, bool data_is_i64, bool indices_are_i64,
                     bool fill_scalar, uint64_t scalar_bits64, AddrRef oob_flag) {
  if (data_is_i64) {
    if (dtype != DType::INT32) {
      throw std::invalid_argument("scatter_dim1: data_is_i64 requires dtype == DType::INT32");
    }
  } else {
    (void)check_indexing_dtype_elems_per_vec(dtype, "scatter_dim1");
  }
  if (!fill_scalar && src_cols < idx_cols) {
    throw std::invalid_argument("scatter_dim1: src_cols must be >= idx_cols");
  }
  if (rows == 0u || idx_cols == 0u) return;
  check_tpc_dim_i32(rows, "scatter_dim1", "rows");
  check_tpc_dim_i32(idx_cols, "scatter_dim1", "idx_cols");
  check_tpc_dim_i32(src_cols, "scatter_dim1", "src_cols");
  check_tpc_dim_i32(dst_cols, "scatter_dim1", "dst_cols");
  if (!has_addr(indices) || !has_addr(dst) || (!fill_scalar && !has_addr(src))) {
    throw std::invalid_argument("scatter_dim1: null device address");
  }

  const uint64_t esz = data_is_i64 ? 8ull : static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t dst_bytes = static_cast<uint64_t>(rows) * dst_cols * esz;
  const uint64_t idx_bytes =
      static_cast<uint64_t>(rows) * idx_cols * (indices_are_i64 ? 8ull : 4ull);
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes),
                          indices, static_cast<size_t>(idx_bytes));
  if (!fill_scalar) {
    const uint64_t src_bytes = static_cast<uint64_t>(rows) * src_cols * esz;
    stream.require_disjoint(dst, static_cast<size_t>(dst_bytes),
                            src, static_cast<size_t>(src_bytes));
  }

  const bool check_oob = has_addr(oob_flag);
  const std::string key = "idx_scatter_dim1_d64_" + std::string(data_is_i64 ? "1" : "0") +
                          "_i64_" + std::string(indices_are_i64 ? "1" : "0") +
                          "_fill_" + (fill_scalar ? "1" : "0") +
                          "_oob_" + (check_oob ? "1" : "0");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_scatter_dim1_vliw(indices_are_i64, fill_scalar, check_oob, data_is_i64);
  });

  const TensorDesc idx_desc = make_indices_2d_desc(indices, idx_cols, rows, indices_are_i64);
  const TensorDesc dst_desc =
      (data_is_i64
           ? TensorDesc::read_write(dst, DType::INT32, {2u, dst_cols, rows})
           : TensorDesc::read_write(dst, dtype, {dst_cols, rows}))
          .with_accessed_bytes(static_cast<uint64_t>(rows) * idx_cols * esz);
  const TensorDesc oob_desc =
      TensorDesc::read_write(oob_flag, DType::INT32, {64u, 32u}).with_accessed_bytes(0ull);
  TpcLaunchParams lp = make_cacheline_row_launch(rows, {dst_desc});
  if (fill_scalar) {
    const uint32_t lo = static_cast<uint32_t>(scalar_bits64 & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(scalar_bits64 >> 32);
    lp.srfs = data_is_i64 ? std::vector<SrfArg>{SrfArg(lo), SrfArg(hi)}
                          : std::vector<SrfArg>{SrfArg(lo)};
    if (check_oob) {
      stream.tpc(kern, {idx_desc, dst_desc, oob_desc}, lp);
    } else {
      stream.tpc(kern, {idx_desc, dst_desc}, lp);
    }
  } else {
    const TensorDesc src_desc =
        (data_is_i64
             ? TensorDesc::read(src, DType::INT32, {2u, src_cols, rows})
             : TensorDesc::read(src, dtype, {src_cols, rows}))
            .with_accessed_bytes(static_cast<uint64_t>(rows) * idx_cols * esz);
    if (check_oob) {
      stream.tpc(kern, {src_desc, idx_desc, dst_desc, oob_desc}, lp);
    } else {
      stream.tpc(kern, {src_desc, idx_desc, dst_desc}, lp);
    }
  }
}

void scatter_dim1(Stream& stream, KernelCache& cache,
                  AddrRef src, AddrRef indices, AddrRef dst,
                  uint32_t rows, uint32_t src_cols, uint32_t dst_cols,
                  DType dtype, bool indices_are_i64,
                  bool fill_scalar, uint32_t scalar_bits, AddrRef oob_flag) {
  scatter_dim1_ex(stream, cache, src, indices, dst,
                  rows, /*idx_cols=*/src_cols, src_cols, dst_cols,
                  dtype, /*data_is_i64=*/false, indices_are_i64,
                  fill_scalar, static_cast<uint64_t>(scalar_bits), oob_flag);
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

void index_cast(Stream& stream, KernelCache& cache, AddrRef src, AddrRef dst,
                uint32_t count, bool widen) {
  if (!count) return;
  if (!has_addr(src) || !has_addr(dst) || count > 0x3fffffffu) {
    throw std::invalid_argument("index_cast: invalid address or word count");
  }
  const uint32_t in_words = widen ? count : 2u * count;
  const uint32_t out_words = widen ? 2u * count : count;
  stream.require_disjoint(src, 4ull * in_words, dst, 4ull * out_words);
  auto lp = detail::make_row_launch(div_ceil(count, 64u));
  if (!stream.try_require_aligned(dst, 256u)) {
    lp.box = lp.grid;
    lp.enable_two_boxes = false;
  }
  const auto& kernel = cache.compile_or_get_vliw(
      widen ? "idx_i32_to_i64_v1" : "idx_i64_to_i32_v1",
      [widen]() { return vliw::emit_index_cast_vliw(widen); });
  stream.tpc(kernel, {TensorDesc::read(src, DType::INT32, {in_words}),
                      TensorDesc::write(dst, DType::INT32, {out_words})}, lp);
}

void integer_arange(Stream& stream, KernelCache& cache, AddrRef out,
                    uint32_t count, int64_t start, int64_t step, bool wide) {
  if (step == 0 || count > (0x7fffffffu >> static_cast<unsigned>(wide))) {
    throw std::invalid_argument("integer_arange: invalid step or count");
  }
  if (!count) return;
  if (!has_addr(out)) throw std::invalid_argument("integer_arange: null output");
  const uint32_t words = wide ? count * 2u : count;
  const auto& kern = cache.compile_or_get_vliw(
      wide ? "idx_arange_i64_v1" : "idx_arange_i32_v1",
      [wide]() { return vliw::emit_arange_vliw(wide); });
  auto lp = detail::make_row_launch(div_ceil(words, 64u));
  if (!stream.try_require_aligned(out, 256u)) {
    lp.box = lp.grid;
    lp.enable_two_boxes = false;
  }
  lp.srfs = {SrfArg(static_cast<uint32_t>(start)), SrfArg(static_cast<uint32_t>(step)),
             SrfArg(static_cast<uint32_t>(static_cast<uint64_t>(start) >> 32)),
             SrfArg(static_cast<uint32_t>(static_cast<uint64_t>(step) >> 32))};
  stream.tpc(kern, {TensorDesc::write(out, DType::INT32, {words})}, lp);
}

size_t row_topk(Stream& stream, KernelCache& cache, SramArena& sram,
              AddrRef in, AddrRef out_values, AddrRef out_indices,
              uint32_t rows, uint32_t cols, uint32_t k,
              DType dtype, bool largest, bool sorted) {
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("row_topk: dtype must be FP32 or BF16");
  }
  if (k > cols) {
    throw std::invalid_argument("row_topk: k must be <= cols");
  }
  if (!k || !rows) return 0u;
  check_tpc_dim_i32(rows, "row_topk", "rows");
  check_tpc_dim_i32(cols, "row_topk", "cols");
  check_tpc_dim_i32(k, "row_topk", "k");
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

  // 1-launch 0-SRAM Pure-VPU radix-select fastpath when caller does not require sorted output.
  // Requires rows >= 8 so single/tiny-batch calls keep full 24-core horizontal parallelism via bitonic.
  if (!sorted && k <= 512u && cols >= 64u && rows >= 8u) {
    const TpcKernel& kern = cache.load_aot("common/topk_radix");
    const TensorDesc in_desc  = TensorDesc::read(in, dtype, {cols, rows});
    const TensorDesc val_desc = TensorDesc::write(out_values, dtype, {k, rows});
    const TensorDesc idx_desc = TensorDesc::write(out_indices, DType::INT32, {k, rows});
    auto lp = make_cacheline_row_launch(rows, {val_desc, idx_desc});
    if (!stream.try_require_aligned({out_values, out_indices}, 256u)) {
      lp.box = lp.grid;
      lp.enable_two_boxes = false;
    }
    lp.srfs = {
        SrfArg(rows), SrfArg(cols), SrfArg(k),
        SrfArg(largest ? 0xffffffffu : 0u),
        SrfArg(dtype == DType::BF16 ? 1u : 0u),
    };
    stream.tpc(kern, {in_desc, val_desc, idx_desc}, lp);
    return 0u;
  }

  const auto plan = detail::plan_topk(rows, cols, k, dtype, sram.available_aligned(256u));
  if (plan.bytes) {
    const auto [leaves, capacity, batch, launches, bytes] = plan;
    const size_t mark = sram.mark();
    struct Restore {
      SramArena& arena;
      size_t mark;
      ~Restore() { arena.restore(mark); }
    } restore{sram, mark};
    const AddrRef base = sram.alloc(bytes, 256u);
    const AddrRef key[] = {base, base + bytes / 2};
    const AddrRef idx[] = {base + bytes / 4, base + 3 * bytes / 4};
    const auto& sort = cache.load_aot("common/topk_leaves");
    const auto& merge = cache.load_aot("common/topk_merge");
    const SrfArg flip(largest ? 0xffffffffu : 0u);
    const SrfArg bf16(dtype == DType::BF16 ? 1u : 0u);
    stream.run_batched([&] {
      for (uint32_t r = 0; r < rows; r += batch) {
        // Segment boundaries must not split the live SRAM runs of a batch.
        detail::check_capture_op_budget(stream, launches, 0u, "row_topk");
        const uint32_t nr = std::min(batch, rows - r);
        uint32_t count = leaves, width = 64u, slot = 0u;
        auto lp = make_2d_tile_launch(count, nr);
        lp.srfs = {flip, bf16};
        stream.tpc(sort, {
            TensorDesc::read(in + static_cast<int64_t>(r) * cols * dtype_size(dtype), dtype, {cols, nr}),
            TensorDesc::write(key[slot], DType::INT32, {count * width, nr}),
            TensorDesc::write(idx[slot], DType::INT32, {count * width, nr})}, lp);
        while (count > 1u) {
          const uint32_t groups = div_ceil(count, 2u);
          const uint32_t keep = std::min(2u * width, capacity);
          const bool last = groups == 1u;
          const uint32_t n = last ? k : groups * keep;
          const int64_t value_offset = static_cast<int64_t>(r) * k * dtype_size(dtype);
          const int64_t index_offset = 4ll * r * k;
          const auto values = TensorDesc::write(last ? out_values + value_offset : key[slot ^ 1u],
                                                last ? dtype : DType::INT32, {n, nr});
          const auto indices = TensorDesc::write(last ? out_indices + index_offset : idx[slot ^ 1u],
                                                 DType::INT32, {n, nr});
          lp = make_2d_tile_launch(groups, nr);
          // A row boundary can split a cache line for uneven K or
          // sliced outputs. Keep both sides of such a line on one core.
          if (last && !stream.try_require_aligned(
                          {out_values + value_offset, out_indices + index_offset}, 256u)) {
            lp.box = lp.grid;
            lp.enable_two_boxes = false;
          } else if (last && output_cacheline_row_mult({values, indices}) > 1u) {
            const auto rows_lp = make_cacheline_row_launch(nr, {values, indices});
            lp = {};
            lp.grid = {1u, nr, 1u, 1u, 1u};
            lp.box = {1u, rows_lp.box[0], 1u, 1u, 1u};
          }
          lp.srfs = {SrfArg(width / 64u), SrfArg(keep / 64u), SrfArg(last ? 1u : 0u), flip, bf16};
          stream.tpc(merge, {
              TensorDesc::read(key[slot], DType::INT32, {count * width, nr}),
              TensorDesc::read(idx[slot], DType::INT32, {count * width, nr}),
              values, indices}, lp);
          slot ^= 1u;
          count = groups;
          width = keep;
        }
      }
    });
    return bytes;
  }

  const std::string key = "idx_row_topk_" + dtype_tag(dtype) +
                          (largest ? "_max" : "_min");
  const TpcKernel& kern = cache.compile_or_get_vliw(key, [=]() {
    return vliw::emit_row_topk_vliw(dtype, largest);
  });

  const TensorDesc in_desc = TensorDesc::read(in, dtype, {cols, rows});
  const TensorDesc val_desc = TensorDesc::write(out_values, dtype, {k, rows});
  const TensorDesc idx_desc = TensorDesc::write(out_indices, DType::INT32, {k, rows});
  auto lp = make_cacheline_row_launch(rows, {val_desc, idx_desc});
  if (!stream.try_require_aligned({out_values, out_indices}, 256u)) {
    lp.box = lp.grid;
    lp.enable_two_boxes = false;
  }
  stream.tpc(kern, {in_desc, val_desc, idx_desc}, lp);
  return 0u;
}

// =============================================================================
// B2.0 Generic Streaming Primitives: slice_copy_dynamic, scan_last_dim, reduce_axis
// =============================================================================

void slice_copy_dynamic(Stream& stream, KernelCache& cache,
                        AddrRef src, AddrRef dst,
                        AddrRef offset_dev, AddrRef size_dev,
                        uint32_t src_rows, uint32_t dst_rows, uint32_t row_bytes,
                        bool offset_src, bool offset_is_i64, bool size_is_i64) {
  const char* where = "slice_copy_dynamic";
  if (src_rows == 0u || dst_rows == 0u || row_bytes == 0u) return;
  if (!has_addr(src) || !has_addr(dst) || !has_addr(offset_dev) || !has_addr(size_dev)) {
    throw std::invalid_argument("slice_copy_dynamic: null device address");
  }
  check_tpc_dim_i32(src_rows, where, "src_rows");
  check_tpc_dim_i32(dst_rows, where, "dst_rows");
  check_tpc_dim_i32(row_bytes, where, "row_bytes");

  const uint64_t src_bytes = static_cast<uint64_t>(src_rows) * row_bytes;
  const uint64_t dst_bytes = static_cast<uint64_t>(dst_rows) * row_bytes;
  const size_t off_bytes = offset_is_i64 ? 8u : 4u;
  const size_t sz_bytes = size_is_i64 ? 8u : 4u;
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes), src, static_cast<size_t>(src_bytes));
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes), offset_dev, off_bytes);
  stream.require_disjoint(dst, static_cast<size_t>(dst_bytes), size_dev, sz_bytes);

  const bool dst_aligned = stream.try_require_aligned(dst, 256u);
  const auto plan = detail::plan_slice_copy_dynamic(row_bytes, dst_aligned);

  const TpcKernel& kern = cache.load_aot("common/slice_copy_dynamic");
  // Row count is loaded from device memory (`size_dev`), so actual HBM traffic is runtime-dynamic.
  const TensorDesc src_desc =
      TensorDesc::read(src, DType::UINT8, {row_bytes, src_rows}).with_dynamic_unknown_bytes();
  const TensorDesc dst_desc =
      TensorDesc::read_write(dst, DType::UINT8, {row_bytes, dst_rows}).with_dynamic_unknown_bytes();
  const TensorDesc off_desc =
      TensorDesc::read(offset_dev, DType::INT32, {offset_is_i64 ? 2u : 1u});
  const TensorDesc sz_desc =
      TensorDesc::read(size_dev, DType::INT32, {size_is_i64 ? 2u : 1u});

  TpcLaunchParams lp{};
  lp.grid = {plan.num_cores, 1u, 1u, 1u, 1u};
  lp.box = {1u, 1u, 1u, 1u, 1u};
  lp.srfs = {
      SrfArg(row_bytes),
      SrfArg(src_rows),
      SrfArg(dst_rows),
      SrfArg(offset_src ? 1u : 0u),
      SrfArg(offset_is_i64 ? 1u : 0u),
      SrfArg(size_is_i64 ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(plan.r_group_shift)),
      SrfArg(plan.num_cores),
  };
  stream.tpc(kern, {src_desc, dst_desc, off_desc, sz_desc}, lp);
}

size_t scan_last_dim(Stream& stream, KernelCache& cache, SramArena* sram,
                     AddrRef in, AddrRef out,
                     uint32_t rows, uint32_t cols,
                     DType dtype, bool is_i64,
                     ScanOp op, bool exclusive) {
  const char* where = "scan_last_dim";
  if (rows == 0u || cols == 0u) return 0u;
  if (!has_addr(in) || !has_addr(out)) {
    throw std::invalid_argument("scan_last_dim: null device address");
  }
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(cols, where, "cols");
  if (is_i64) {
    check_tpc_dim_i32(static_cast<uint64_t>(cols) * 2ull, where, "2 * cols");
  }

  const char* kern_name = nullptr;
  DType desc_dt = dtype;
  DType blk_dt = DType::FP32;
  if (is_i64) {
    kern_name = "common/scan_last_dim_i64";
    desc_dt = DType::INT32;
    blk_dt = DType::INT32;
  } else if (dtype == DType::FP32) {
    kern_name = "common/scan_last_dim_f32";
    blk_dt = DType::FP32;
  } else if (dtype == DType::BF16) {
    kern_name = "common/scan_last_dim_bf16";
    blk_dt = DType::FP32;
  } else if (dtype == DType::INT32) {
    kern_name = "common/scan_last_dim_i32";
    blk_dt = DType::INT32;
  } else if (dtype == DType::UINT8) {
    kern_name = "common/scan_last_dim_u8";
    blk_dt = DType::INT32;
  } else {
    throw std::invalid_argument(
        "scan_last_dim: unsupported dtype (supported: FP32, BF16, INT32, INT64, UINT8)");
  }

  const bool inplace = same_addr(in, out);
  const uint64_t esz = is_i64 ? 8ull : static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t total_bytes = static_cast<uint64_t>(rows) * cols * esz;
  if (!inplace) {
    stream.require_disjoint(out, static_cast<size_t>(total_bytes),
                            in, static_cast<size_t>(total_bytes));
  }

  const uint32_t dim0 = is_i64 ? (cols * 2u) : cols;
  const TensorDesc in_desc = TensorDesc::read(in, desc_dt, {dim0, rows});
  const TensorDesc out_desc = TensorDesc::contiguous(
      out, desc_dt, inplace ? Access::ReadWrite : Access::Write, {dim0, rows});

  const bool out_aligned = stream.try_require_aligned(out, 256u);
  const size_t sram_avail = (sram != nullptr) ? sram->available_aligned(256u) : 0u;
  const auto plan = detail::plan_scan_last_dim(
      rows, cols, dtype, is_i64, out_aligned, sram_avail);

  const TpcKernel& kern = cache.load_aot(kern_name);
  const uint32_t op_u = static_cast<uint32_t>(op);
  const uint32_t excl_u = exclusive ? 1u : 0u;

  if (!plan.use_multiblock) {
    // Phase 0: single-stage 24-core row-parallel 256B-SIMD prefix scan.
    TpcLaunchParams lp{};
    lp.grid = {1u, rows, 1u, 1u, 1u};
    if (!out_aligned || plan.row_mult >= rows) {
      lp.box = {1u, rows, 1u, 1u, 1u};
    } else if (plan.row_mult == 1u && rows > kNumTpcCores && (rows % kNumTpcCores) != 0u) {
      const uint32_t q = rows / kNumTpcCores;
      const uint32_t rem = rows % kNumTpcCores;
      lp.box = {1u, q + 1u, 1u, 1u, 1u};
      lp.enable_two_boxes = true;
      lp.two_box_dim = 1u;
      lp.two_box_tpc_idx = static_cast<uint8_t>(rem);
    } else {
      const uint32_t raw_box_r = std::max(1u, div_ceil(rows, kNumTpcCores));
      const uint32_t box_r = div_ceil(raw_box_r, plan.row_mult) * plan.row_mult;
      lp.box = {1u, box_r, 1u, 1u, 1u};
    }
    lp.srfs = {
        SrfArg(op_u), SrfArg(excl_u), SrfArg(0u),
        SrfArg(cols), SrfArg(rows), SrfArg(cols), SrfArg(1u),
    };
    const TensorDesc dummy_blk =
        TensorDesc::read(in, blk_dt, {1u, 1u, 1u}).with_accessed_bytes(0ull);
    stream.tpc(kern, {in_desc, out_desc, dummy_blk}, lp);
    return 0u;
  }

  // Multi-block 3-phase decoupled block scan with SRAM-resident 256B-spaced block totals.
  detail::check_capture_op_budget(stream, 3u, 0u, where);
  detail::SramReservation workspace(*sram);
  const AddrRef blk_sram = sram->alloc(plan.sram_bytes, 256u);
  const TensorDesc blk_w = TensorDesc::write(blk_sram, blk_dt, {64u, plan.num_blocks, rows});
  const TensorDesc blk_rw = TensorDesc::read_write(blk_sram, blk_dt, {64u, plan.num_blocks, rows});
  const TensorDesc blk_r = TensorDesc::read(blk_sram, blk_dt, {64u, plan.num_blocks, rows});
  const TensorDesc dummy_out =
      TensorDesc::read(in, desc_dt, {1u, 1u}).with_accessed_bytes(0ull);

  stream.run_batched([&] {
    // Phase 1: 24-core SIMD block totals -> SRAM blk_buf[0, blk, r]
    {
      TpcLaunchParams lp = make_2d_tile_launch(plan.num_blocks, rows);
      lp.srfs = {
          SrfArg(op_u), SrfArg(excl_u), SrfArg(1u),
          SrfArg(cols), SrfArg(rows), SrfArg(plan.blk_cols), SrfArg(plan.num_blocks),
      };
      stream.tpc(kern, {in_desc, dummy_out, blk_w}, lp);
    }
    // Phase 2: exclusive scan over blk_buf in SRAM (1 core per row, rows < 24)
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, rows, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {
          SrfArg(op_u), SrfArg(excl_u), SrfArg(2u),
          SrfArg(cols), SrfArg(rows), SrfArg(plan.blk_cols), SrfArg(plan.num_blocks),
      };
      const TensorDesc dummy_in =
          TensorDesc::read(blk_sram, desc_dt, {1u, 1u});
      stream.tpc(kern, {dummy_in, dummy_in, blk_rw}, lp);
    }
    // Phase 3: 24-core SIMD final scan with block prefix carry -> out
    {
      TpcLaunchParams lp = make_2d_tile_launch(plan.num_blocks, rows);
      lp.srfs = {
          SrfArg(op_u), SrfArg(excl_u), SrfArg(3u),
          SrfArg(cols), SrfArg(rows), SrfArg(plan.blk_cols), SrfArg(plan.num_blocks),
      };
      stream.tpc(kern, {in_desc, out_desc, blk_r}, lp);
    }
  });
  return workspace.bytes();
}

size_t reduce_axis(Stream& stream, KernelCache& cache, SramArena* sram,
                   AddrRef in, AddrRef out,
                   uint32_t outer, uint32_t reduce_dim, uint32_t inner,
                   DType dtype, bool is_i64,
                   ReduceAxisOp op) {
  const char* where = "reduce_axis";
  if (outer == 0u || reduce_dim == 0u || inner == 0u) return 0u;
  if (!has_addr(in) || !has_addr(out)) {
    throw std::invalid_argument("reduce_axis: null device address");
  }
  check_tpc_dim_i32(outer, where, "outer");
  check_tpc_dim_i32(reduce_dim, where, "reduce_dim");
  check_tpc_dim_i32(inner, where, "inner");
  if (is_i64) {
    check_tpc_dim_i32(static_cast<uint64_t>(inner) * 2ull, where, "2 * inner");
    if (inner == 1u) {
      check_tpc_dim_i32(static_cast<uint64_t>(reduce_dim) * 2ull, where, "2 * reduce_dim");
      check_tpc_dim_i32(static_cast<uint64_t>(outer) * 2ull, where, "2 * outer");
    }
  }

  const char* kern_name = nullptr;
  DType desc_dt = dtype;
  DType part_dt = dtype;
  if (is_i64) {
    if (op == ReduceAxisOp::Mean) {
      throw std::invalid_argument("reduce_axis: ReduceAxisOp::Mean requires FP32 or BF16");
    }
    kern_name = "common/reduce_axis_i64";
    desc_dt = DType::INT32;
    part_dt = DType::INT32;
  } else if (dtype == DType::FP32) {
    kern_name = "common/reduce_axis_f32";
    part_dt = DType::FP32;
  } else if (dtype == DType::BF16) {
    kern_name = "common/reduce_axis_bf16";
    part_dt = DType::FP32;  // FP32 SRAM partials avoid intermediate BF16 rounding
  } else if (dtype == DType::INT32) {
    if (op == ReduceAxisOp::Mean) {
      throw std::invalid_argument("reduce_axis: ReduceAxisOp::Mean requires FP32 or BF16");
    }
    kern_name = "common/reduce_axis_i32";
    part_dt = DType::INT32;
  } else {
    throw std::invalid_argument(
        "reduce_axis: unsupported dtype (supported: FP32, BF16, INT32, INT64)");
  }

  const uint64_t esz = is_i64 ? 8ull : static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t in_bytes = static_cast<uint64_t>(outer) * reduce_dim * inner * esz;
  const uint64_t out_bytes = static_cast<uint64_t>(outer) * inner * esz;
  stream.require_disjoint(out, static_cast<size_t>(out_bytes),
                          in, static_cast<size_t>(in_bytes));

  const bool out_aligned = stream.try_require_aligned(out, 256u);
  const size_t sram_avail = (sram != nullptr) ? sram->available_aligned(256u) : 0u;
  const auto plan = detail::plan_reduce_axis(
      outer, reduce_dim, inner, dtype, is_i64, out_aligned, sram_avail);

  const TpcKernel& kern = cache.load_aot(kern_name);
  const uint32_t op_u = static_cast<uint32_t>(op);
  const float inv_count = static_cast<float>(1.0 / static_cast<double>(reduce_dim));

  auto make_mode0_final_launch = [&]() -> TpcLaunchParams {
    TpcLaunchParams lp{};
    lp.grid = {plan.inner_blocks, 1u, outer, 1u, 1u};
    if (!out_aligned) {
      lp.box = {plan.inner_blocks, 1u, outer, 1u, 1u};
    } else if (plan.outer_group == 1u) {
      const TpcLaunchParams t2 = make_2d_tile_launch(plan.inner_blocks, outer);
      lp.box = {t2.box[0], 1u, t2.box[1], 1u, 1u};
      if (t2.enable_two_boxes) {
        lp.enable_two_boxes = true;
        lp.two_box_dim = (t2.two_box_dim == 1u) ? 2u : 0u;
        lp.two_box_tpc_idx = t2.two_box_tpc_idx;
      }
    } else {
      const uint32_t raw_bo = std::max(1u, div_ceil(outer, kNumTpcCores));
      const uint32_t bo = div_ceil(raw_bo, plan.outer_group) * plan.outer_group;
      lp.box = {plan.inner_blocks, 1u, bo, 1u, 1u};
    }
    return lp;
  };

  if (plan.mode == 0u) {
    // Non-last axis: in [inner, reduce_dim, outer] -> out [inner, outer]
    const uint32_t d0 = is_i64 ? (inner * 2u) : inner;
    const TensorDesc in_desc = TensorDesc::read(in, desc_dt, {d0, reduce_dim, outer});
    const TensorDesc out_desc = TensorDesc::write(out, desc_dt, {d0, outer});

    if (!plan.use_two_stage) {
      TpcLaunchParams lp = make_mode0_final_launch();
      lp.srfs = {
          SrfArg(op_u), SrfArg(0u), SrfArg(0u),
          SrfArg(outer), SrfArg(reduce_dim), SrfArg(inner),
          SrfArg(reduce_dim), SrfArg(1u), SrfArg::f32(inv_count),
      };
      stream.tpc(kern, {in_desc, out_desc}, lp);
      return 0u;
    }

    detail::check_capture_op_budget(stream, 2u, 0u, where);
    detail::SramReservation workspace(*sram);
    const AddrRef part_sram = sram->alloc(plan.sram_bytes, 256u);
    const uint32_t pd0 = is_i64 ? (plan.inner_pad * 2u) : plan.inner_pad;
    const TensorDesc part_w = TensorDesc::write(part_sram, part_dt, {pd0, plan.num_parts, outer});
    const TensorDesc part_r = TensorDesc::read(part_sram, part_dt, {pd0, plan.num_parts, outer});

    stream.run_batched([&] {
      // Stage 1: split reduce_dim across num_parts into 256B-aligned SRAM slices.
      {
        TpcLaunchParams lp{};
        lp.grid = {plan.inner_blocks, plan.num_parts, outer, 1u, 1u};
        const uint32_t io_units = plan.inner_blocks * outer;
        const uint32_t max_p_boxes = std::max(1u, kNumTpcCores / std::max(1u, io_units));
        const uint32_t box_p = std::max(1u, div_ceil(plan.num_parts, max_p_boxes));
        lp.box = {1u, box_p, 1u, 1u, 1u};
        lp.srfs = {
            SrfArg(op_u), SrfArg(0u), SrfArg(1u),
            SrfArg(outer), SrfArg(reduce_dim), SrfArg(inner),
            SrfArg(plan.part_len), SrfArg(plan.num_parts), SrfArg::f32(inv_count),
        };
        stream.tpc(kern, {in_desc, part_w}, lp);
      }
      // Stage 2: reduce num_parts from SRAM -> out.
      {
        TpcLaunchParams lp = make_mode0_final_launch();
        lp.srfs = {
            SrfArg(op_u), SrfArg(0u), SrfArg(2u),
            SrfArg(outer), SrfArg(plan.num_parts), SrfArg(inner),
            SrfArg(plan.num_parts), SrfArg(plan.num_parts), SrfArg::f32(inv_count),
        };
        stream.tpc(kern, {part_r, out_desc}, lp);
      }
    });
    return workspace.bytes();
  }

  // mode == 1 (last axis, inner == 1): in [reduce_dim, outer] -> out [outer]
  const uint32_t in_d0 = is_i64 ? (reduce_dim * 2u) : reduce_dim;
  const uint32_t out_d0 = is_i64 ? (outer * 2u) : outer;
  const TensorDesc in_desc = TensorDesc::read(in, desc_dt, {in_d0, outer});
  const TensorDesc out_desc = TensorDesc::write(out, desc_dt, {out_d0});

  auto make_mode1_final_launch = [&]() -> TpcLaunchParams {
    if (out_aligned) {
      return detail::make_row_launch(plan.out_slabs);
    }
    TpcLaunchParams lp{};
    lp.grid = {plan.out_slabs, 1u, 1u, 1u, 1u};
    lp.box = {plan.out_slabs, 1u, 1u, 1u, 1u};
    return lp;
  };

  if (!plan.use_two_stage) {
    TpcLaunchParams lp = make_mode1_final_launch();
    lp.srfs = {
        SrfArg(op_u), SrfArg(1u), SrfArg(0u),
        SrfArg(outer), SrfArg(reduce_dim), SrfArg(1u),
        SrfArg(reduce_dim), SrfArg(1u), SrfArg::f32(inv_count),
    };
    stream.tpc(kern, {in_desc, out_desc}, lp);
    return 0u;
  }

  detail::check_capture_op_budget(stream, 2u, 0u, where);
  detail::SramReservation workspace(*sram);
  const AddrRef part_sram = sram->alloc(plan.sram_bytes, 256u);
  const TensorDesc part_w = TensorDesc::write(part_sram, part_dt, {64u, plan.num_parts, outer});
  const TensorDesc part_r = TensorDesc::read(part_sram, part_dt, {64u, plan.num_parts, outer});

  stream.run_batched([&] {
    // Stage 1: split reduce_dim across num_parts into 256B-spaced SRAM slots [64, num_parts, outer].
    {
      TpcLaunchParams lp = make_2d_tile_launch(plan.num_parts, outer);
      lp.srfs = {
          SrfArg(op_u), SrfArg(1u), SrfArg(1u),
          SrfArg(outer), SrfArg(reduce_dim), SrfArg(1u),
          SrfArg(plan.part_len), SrfArg(plan.num_parts), SrfArg::f32(inv_count),
      };
      stream.tpc(kern, {in_desc, part_w}, lp);
    }
    // Stage 2: reduce num_parts from SRAM -> 256B-coalesced out slabs.
    {
      TpcLaunchParams lp = make_mode1_final_launch();
      lp.srfs = {
          SrfArg(op_u), SrfArg(1u), SrfArg(2u),
          SrfArg(outer), SrfArg(reduce_dim), SrfArg(1u),
          SrfArg(plan.part_len), SrfArg(plan.num_parts), SrfArg::f32(inv_count),
      };
      stream.tpc(kern, {part_r, out_desc}, lp);
    }
  });
  return workspace.bytes();
}

// =============================================================================
// B2.3 Composable Block-Streaming Paged Multi-Head Scoring, Block-Max & Top-K
// =============================================================================

void gather_strided_2d(Stream& stream, KernelCache& cache,
                       AddrRef table, AddrRef row_ids, AddrRef col_ids,
                       AddrRef row_lens, AddrRef out,
                       uint32_t batch, uint32_t out_cols,
                       uint32_t num_table_rows, uint32_t table_cols,
                       uint32_t col_stride, uint32_t val_shift) {
  const char* where = "gather_strided_2d";
  if (batch == 0u || out_cols == 0u) return;
  if (!has_addr(table) || !has_addr(row_ids) || !has_addr(col_ids) || !has_addr(out)) {
    throw std::invalid_argument("gather_strided_2d: null device address");
  }
  if (num_table_rows == 0u || table_cols == 0u || col_stride == 0u) {
    throw std::invalid_argument("gather_strided_2d: invalid table dimensions or col_stride");
  }
  if (val_shift >= 31u) {
    throw std::invalid_argument("gather_strided_2d: val_shift must be < 31");
  }
  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(out_cols, where, "out_cols");
  check_tpc_dim_i32(num_table_rows, where, "num_table_rows");
  check_tpc_dim_i32(table_cols, where, "table_cols");

  const bool has_lens = has_addr(row_lens);
  const size_t out_bytes = static_cast<size_t>(batch) * out_cols * sizeof(int32_t);
  const size_t tab_bytes = static_cast<size_t>(num_table_rows) * table_cols * sizeof(int32_t);
  stream.require_disjoint(out, out_bytes, table, tab_bytes);
  stream.require_disjoint(out, out_bytes, row_ids, static_cast<size_t>(batch) * sizeof(int32_t));
  if (has_lens) {
    stream.require_disjoint(out, out_bytes, row_lens, static_cast<size_t>(batch) * sizeof(int32_t));
  }

  const TpcKernel& kern = cache.load_aot("common/gather_strided_2d");
  const TensorDesc tab_d = has_lens
      ? TensorDesc::read(table, DType::INT32, {table_cols, num_table_rows})
            .with_dynamic_unknown_bytes()
      : TensorDesc::read(table, DType::INT32, {table_cols, num_table_rows})
            .with_accessed_bytes(static_cast<uint64_t>(batch) * out_cols * sizeof(int32_t));
  const TensorDesc rid_d = TensorDesc::read(row_ids, DType::INT32, {batch});
  const TensorDesc cid_d = TensorDesc::read(col_ids, DType::INT32, {out_cols, batch});
  const TensorDesc len_d = has_lens
      ? TensorDesc::read(row_lens, DType::INT32, {batch})
      : TensorDesc::read(row_ids, DType::INT32, {batch}).with_accessed_bytes(0ull);
  const TensorDesc out_d = TensorDesc::write(out, DType::INT32, {out_cols, batch});

  const uint32_t n_cb = div_ceil(out_cols, 64u);
  TpcLaunchParams lp{};
  const bool aligned = stream.try_require_aligned(out, 256u);
  if (aligned && ((out_cols % 64u) == 0u || batch == 1u)) {
    lp = make_2d_tile_launch(n_cb, batch);
  } else if (aligned) {
    const auto row_lp = make_cacheline_row_launch(batch, {out_d});
    lp.grid = {n_cb, batch, 1u, 1u, 1u};
    lp.box = {n_cb, row_lp.box[0], 1u, 1u, 1u};
  } else {
    lp.grid = {n_cb, batch, 1u, 1u, 1u};
    lp.box = {n_cb, batch, 1u, 1u, 1u};
  }
  lp.srfs = {
      SrfArg(batch), SrfArg(out_cols), SrfArg(num_table_rows), SrfArg(table_cols),
      SrfArg(col_stride), SrfArg(val_shift), SrfArg(has_lens ? 1u : 0u),
  };
  stream.tpc(kern, {tab_d, rid_d, cid_d, len_d, out_d}, lp);
}

void paged_block_expand_2d(Stream& stream, KernelCache& cache,
                           AddrRef table, AddrRef row_ids, AddrRef blocks, AddrRef row_lens,
                           AddrRef out_slots, AddrRef out_cols, AddrRef out_cand_lens,
                           uint32_t batch, uint32_t k_blocks, uint32_t block_size,
                           uint32_t max_cols, uint32_t num_table_rows, uint32_t table_cols,
                           uint32_t col_stride, uint32_t val_shift,
                           uint32_t page_size, int32_t invalid_col_val) {
  const char* where = "paged_block_expand_2d";
  if (batch == 0u || k_blocks == 0u) return;
  if (!has_addr(table) || !has_addr(blocks) || !has_addr(row_lens) ||
      !has_addr(out_slots) || !has_addr(out_cols)) {
    throw std::invalid_argument("paged_block_expand_2d: null device address");
  }
  if (block_size == 0u || num_table_rows == 0u || table_cols == 0u || col_stride == 0u) {
    throw std::invalid_argument("paged_block_expand_2d: invalid dimensions or stride");
  }
  if (val_shift >= 31u) {
    throw std::invalid_argument("paged_block_expand_2d: val_shift must be < 31");
  }
  const uint64_t out_width64 = static_cast<uint64_t>(k_blocks) * block_size;
  const uint64_t blk_stride64 = static_cast<uint64_t>(block_size) * col_stride;
  if (out_width64 == 0u || out_width64 > 0x7fffffffULL || blk_stride64 > 0x7fffffffULL) {
    throw std::invalid_argument("paged_block_expand_2d: k_blocks*block_size or block_stride overflow");
  }
  const uint32_t out_width = static_cast<uint32_t>(out_width64);
  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(k_blocks, where, "k_blocks");
  check_tpc_dim_i32(block_size, where, "block_size");
  if (max_cols > 0u) check_tpc_dim_i32(max_cols, where, "max_cols");
  check_tpc_dim_i32(num_table_rows, where, "num_table_rows");
  check_tpc_dim_i32(table_cols, where, "table_cols");
  check_tpc_dim_i32(col_stride, where, "col_stride");
  if (page_size > 0u) check_tpc_dim_i32(page_size, where, "page_size");

  const bool has_row_ids = has_addr(row_ids);
  const bool has_cand_lens = has_addr(out_cand_lens);
  const size_t out_bytes = static_cast<size_t>(batch) * out_width * sizeof(int32_t);
  const size_t tab_bytes = static_cast<size_t>(num_table_rows) * table_cols * sizeof(int32_t);
  const size_t blk_bytes = static_cast<size_t>(batch) * k_blocks * sizeof(int32_t);
  const size_t row_bytes = static_cast<size_t>(batch) * sizeof(int32_t);

  stream.require_disjoint(out_slots, out_bytes, out_cols, out_bytes);
  stream.require_disjoint(out_slots, out_bytes, table, tab_bytes);
  stream.require_disjoint(out_cols, out_bytes, table, tab_bytes);
  stream.require_disjoint(out_slots, out_bytes, blocks, blk_bytes);
  stream.require_disjoint(out_cols, out_bytes, blocks, blk_bytes);
  stream.require_disjoint(out_slots, out_bytes, row_lens, row_bytes);
  stream.require_disjoint(out_cols, out_bytes, row_lens, row_bytes);
  if (has_row_ids) {
    stream.require_disjoint(out_slots, out_bytes, row_ids, row_bytes);
    stream.require_disjoint(out_cols, out_bytes, row_ids, row_bytes);
  }
  if (has_cand_lens) {
    stream.require_disjoint(out_cand_lens, row_bytes, out_slots, out_bytes);
    stream.require_disjoint(out_cand_lens, row_bytes, out_cols, out_bytes);
    stream.require_disjoint(out_cand_lens, row_bytes, table, tab_bytes);
    stream.require_disjoint(out_cand_lens, row_bytes, blocks, blk_bytes);
    stream.require_disjoint(out_cand_lens, row_bytes, row_lens, row_bytes);
    if (has_row_ids) {
      stream.require_disjoint(out_cand_lens, row_bytes, row_ids, row_bytes);
    }
  }

  const TpcKernel& kern = cache.load_aot("common/paged_block_expand_2d");
  const TensorDesc tab_d = TensorDesc::read(table, DType::INT32, {table_cols, num_table_rows})
                               .with_dynamic_unknown_bytes();
  const TensorDesc rid_d = has_row_ids
      ? TensorDesc::read(row_ids, DType::INT32, {batch})
      : TensorDesc::read(row_lens, DType::INT32, {batch}).with_accessed_bytes(0ull);
  const TensorDesc blk_d = TensorDesc::read(blocks, DType::INT32, {k_blocks, batch});
  const TensorDesc len_d = TensorDesc::read(row_lens, DType::INT32, {batch});
  const TensorDesc out_slots_d = TensorDesc::write(out_slots, DType::INT32, {out_width, batch});
  const TensorDesc out_cols_d = TensorDesc::write(out_cols, DType::INT32, {out_width, batch});
  const TensorDesc out_cl_d = has_cand_lens
      ? TensorDesc::write(out_cand_lens, DType::INT32, {batch})
      : TensorDesc::read(row_lens, DType::INT32, {batch}).with_accessed_bytes(0ull);

  const bool aligned = stream.try_require_aligned(out_slots, 256u) &&
                       stream.try_require_aligned(out_cols, 256u) &&
                       (!has_cand_lens || stream.try_require_aligned(out_cand_lens, 256u));
  TpcLaunchParams lp{};
  if (!aligned) {
    lp.grid = {k_blocks, batch, 1u, 1u, 1u};
    lp.box = {k_blocks, batch, 1u, 1u, 1u};
  } else if ((out_width % 64u) == 0u) {
    uint32_t g = 64u;
    uint32_t bt = block_size;
    while (bt != 0u) {
      const uint32_t t = g % bt;
      g = bt;
      bt = t;
    }
    const uint32_t blk_mult = 64u / g;
    const uint32_t n_blk_groups = k_blocks / blk_mult;
    lp.grid = {k_blocks, batch, 1u, 1u, 1u};
    if (!has_cand_lens) {
      const auto tlp = make_2d_tile_launch(n_blk_groups, batch);
      lp.box = {tlp.box[0] * blk_mult, tlp.box[1], 1u, 1u, 1u};
    } else if (batch < 64u) {
      const uint32_t grp_box = div_ceil(n_blk_groups, kNumTpcCores);
      lp.box = {grp_box * blk_mult, batch, 1u, 1u, 1u};
    } else {
      const auto tlp = make_2d_tile_launch(n_blk_groups, div_ceil(batch, 64u));
      lp.box = {tlp.box[0] * blk_mult, tlp.box[1] * 64u, 1u, 1u, 1u};
    }
  } else {
    std::vector<TensorDesc> outs = {out_slots_d, out_cols_d};
    if (has_cand_lens) outs.push_back(out_cl_d);
    const auto rlp = make_cacheline_row_launch(batch, outs);
    lp.grid = {k_blocks, batch, 1u, 1u, 1u};
    lp.box = {k_blocks, rlp.box[0], 1u, 1u, 1u};
  }

  lp.srfs = {
      SrfArg(batch), SrfArg(k_blocks), SrfArg(block_size), SrfArg(max_cols),
      SrfArg(num_table_rows), SrfArg(table_cols), SrfArg(col_stride), SrfArg(val_shift),
      SrfArg(page_size), SrfArg(has_row_ids ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(invalid_col_val)), SrfArg(has_cand_lens ? 1u : 0u),
  };
  stream.tpc(kern, {tab_d, rid_d, blk_d, len_d, out_slots_d, out_cols_d, out_cl_d}, lp);
}

size_t gather_sort_pairs_i32(Stream& stream, KernelCache& cache, SramArena* sram,
                             AddrRef keys, AddrRef vals, AddrRef picks,
                             AddrRef out_vals, AddrRef out_keys,
                             uint32_t batch, uint32_t in_width, uint32_t k,
                             int32_t invalid_key) {
  const char* where = "gather_sort_pairs_i32";
  if (batch == 0u || k == 0u) return 0u;
  if (!has_addr(keys) || !has_addr(vals) || !has_addr(out_vals)) {
    throw std::invalid_argument("gather_sort_pairs_i32: null device address");
  }
  if (in_width == 0u) {
    throw std::invalid_argument("gather_sort_pairs_i32: in_width must be > 0");
  }
  if (k > 2048u) {
    throw std::invalid_argument("gather_sort_pairs_i32: k must be in [1, 2048]");
  }
  detail::check_capture_op_budget(stream, 1u, 0u, where);
  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(in_width, where, "in_width");
  check_tpc_dim_i32(k, where, "k");

  const bool has_picks = has_addr(picks);
  const bool emit_keys = has_addr(out_keys);
  const size_t in_bytes = static_cast<size_t>(batch) * in_width * sizeof(int32_t);
  const size_t out_bytes = static_cast<size_t>(batch) * k * sizeof(int32_t);

  stream.require_disjoint(out_vals, out_bytes, keys, in_bytes);
  stream.require_disjoint(out_vals, out_bytes, vals, in_bytes);
  if (has_picks) stream.require_disjoint(out_vals, out_bytes, picks, out_bytes);
  if (emit_keys) {
    stream.require_disjoint(out_keys, out_bytes, out_vals, out_bytes);
    stream.require_disjoint(out_keys, out_bytes, keys, in_bytes);
    stream.require_disjoint(out_keys, out_bytes, vals, in_bytes);
    if (has_picks) stream.require_disjoint(out_keys, out_bytes, picks, out_bytes);
  }

  const TpcKernel& kern = cache.load_aot("common/gather_sort_pairs_i32");
  const TensorDesc out_vals_d = TensorDesc::write(out_vals, DType::INT32, {k, batch});
  const TensorDesc out_keys_d = emit_keys
      ? TensorDesc::write(out_keys, DType::INT32, {k, batch})
      : TensorDesc::read(keys, DType::INT32, {in_width, batch}).with_accessed_bytes(0ull);
  std::vector<TensorDesc> outs = {out_vals_d};
  if (emit_keys) outs.push_back(out_keys_d);

  // When batch < 24 and has_picks with k >= 64, spread the blocking scalar HBM gather across
  // all 24 TPC cores into tiny 256B-aligned SRAM buffers (4-64 KiB), then sort in-VLM from SRAM!
  const uint32_t n_cb = div_ceil(k, 64u);
  const uint32_t k_pad64 = n_cb * 64u;
  const size_t sram_half = (static_cast<size_t>(batch) * k_pad64 * sizeof(int32_t) + 255u) & ~size_t{255u};
  const bool use_2phase_sram = has_picks && (sram != nullptr) && (batch < kNumTpcCores) &&
                               (n_cb >= 2u) && (2u * sram_half <= sram->available_aligned(256u));

  if (use_2phase_sram) {
    detail::SramReservation reservation(*sram);
    const SramSlice sbuf = sram->alloc(2u * sram_half, 256u);
    const AddrRef sk_addr(sbuf);
    const AddrRef sv_addr = sk_addr + static_cast<int64_t>(sram_half);

    const TensorDesc keys_d = TensorDesc::read(keys, DType::INT32, {in_width, batch})
                                  .with_dynamic_unknown_bytes();
    const TensorDesc vals_d = TensorDesc::read(vals, DType::INT32, {in_width, batch})
                                  .with_dynamic_unknown_bytes();
    const TensorDesc picks_d = TensorDesc::read(picks, DType::INT32, {k, batch});
    const TensorDesc sk_w = TensorDesc::write(sk_addr, DType::INT32, {k_pad64, batch});
    const TensorDesc sv_w = TensorDesc::write(sv_addr, DType::INT32, {k_pad64, batch});
    const TensorDesc sk_r = TensorDesc::read(sk_addr, DType::INT32, {k_pad64, batch});
    const TensorDesc sv_r = TensorDesc::read(sv_addr, DType::INT32, {k_pad64, batch});
    const TensorDesc dummy_p = TensorDesc::read(sk_addr, DType::INT32, {k_pad64, batch}).with_accessed_bytes(0ull);

    stream.run_batched([&] {
      TpcLaunchParams lp_g = make_2d_tile_launch(n_cb, batch);
      lp_g.srfs = {
          SrfArg(batch), SrfArg(in_width), SrfArg(k),
          SrfArg(2u), SrfArg(0u), SrfArg(static_cast<uint32_t>(invalid_key)),
      };
      stream.tpc(kern, {keys_d, vals_d, picks_d, sv_w, sk_w}, lp_g);

      TpcLaunchParams lp_s = make_cacheline_row_launch(batch, outs);
      lp_s.srfs = {
          SrfArg(batch), SrfArg(k_pad64), SrfArg(k),
          SrfArg(0u), SrfArg(emit_keys ? 1u : 0u), SrfArg(static_cast<uint32_t>(invalid_key)),
      };
      stream.tpc(kern, {sk_r, sv_r, dummy_p, out_vals_d, out_keys_d}, lp_s);
    });
    return reservation.bytes();
  }

  const uint64_t direct_bytes =
      static_cast<uint64_t>(batch) * std::min(in_width, k) * sizeof(int32_t);
  const TensorDesc keys_d = has_picks
      ? TensorDesc::read(keys, DType::INT32, {in_width, batch}).with_dynamic_unknown_bytes()
      : TensorDesc::read(keys, DType::INT32, {in_width, batch}).with_accessed_bytes(direct_bytes);
  const TensorDesc vals_d = has_picks
      ? TensorDesc::read(vals, DType::INT32, {in_width, batch}).with_dynamic_unknown_bytes()
      : TensorDesc::read(vals, DType::INT32, {in_width, batch}).with_accessed_bytes(direct_bytes);
  const TensorDesc picks_d = has_picks
      ? TensorDesc::read(picks, DType::INT32, {k, batch})
      : TensorDesc::read(keys, DType::INT32, {in_width, batch}).with_accessed_bytes(0ull);

  TpcLaunchParams lp = make_cacheline_row_launch(batch, outs);
  lp.srfs = {
      SrfArg(batch), SrfArg(in_width), SrfArg(k),
      SrfArg(has_picks ? 1u : 0u), SrfArg(emit_keys ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(invalid_key)),
  };
  stream.tpc(kern, {keys_d, vals_d, picks_d, out_vals_d, out_keys_d}, lp);
  return 0u;
}

size_t row_topk_dynamic(Stream& stream, KernelCache& cache, SramArena* sram,
                        AddrRef in, AddrRef row_lens,
                        AddrRef out_values, AddrRef out_indices,
                        uint32_t rows, uint32_t max_cols, uint32_t k,
                        DType dtype, bool sorted) {
  const char* where = "row_topk_dynamic";
  if (rows == 0u || k == 0u) return 0u;
  if (!has_addr(in) || !has_addr(row_lens) || !has_addr(out_values) || !has_addr(out_indices)) {
    throw std::invalid_argument("row_topk_dynamic: null device address");
  }
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("row_topk_dynamic: dtype must be FP32 or BF16");
  }
  if (max_cols == 0u) {
    throw std::invalid_argument("row_topk_dynamic: max_cols must be > 0");
  }
  if (k > 2048u) {
    throw std::invalid_argument("row_topk_dynamic: k must be in [1, 2048]");
  }
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(max_cols, where, "max_cols");

  const bool is_bf16 = (dtype == DType::BF16);
  const size_t esz = dtype_size(dtype);
  const size_t in_bytes = static_cast<size_t>(rows) * max_cols * esz;
  const size_t len_bytes = static_cast<size_t>(rows) * sizeof(int32_t);
  const size_t ov_bytes = static_cast<size_t>(rows) * k * esz;
  const size_t oi_bytes = static_cast<size_t>(rows) * k * sizeof(int32_t);
  stream.require_disjoint(out_values, ov_bytes, out_indices, oi_bytes);
  stream.require_disjoint(out_values, ov_bytes, in, in_bytes);
  stream.require_disjoint(out_indices, oi_bytes, in, in_bytes);
  stream.require_disjoint(out_values, ov_bytes, row_lens, len_bytes);
  stream.require_disjoint(out_indices, oi_bytes, row_lens, len_bytes);

  const bool outputs_aligned = stream.try_require_aligned({out_values, out_indices}, 256u);
  const size_t sram_avail = (sram != nullptr) ? sram->available_aligned(256u) : 0u;
  const auto plan = detail::plan_row_topk_dynamic(
      rows, max_cols, k, is_bf16, sorted, outputs_aligned, sram_avail);

  const TpcKernel& k_tdl = cache.load_aot("common/topk_dynamic_len");
  // Dynamic row lengths: HBM read volume is strictly runtime-dependent (DynamicUnknown).
  const TensorDesc in_d =
      TensorDesc::read(in, dtype, {max_cols, rows}).with_dynamic_unknown_bytes();
  const TensorDesc len_d = TensorDesc::read(row_lens, DType::INT32, {rows});

  if (plan.num_splits == 1u) {
    const TensorDesc ov_d = TensorDesc::write(out_values, dtype, {k, 1u, rows});
    const TensorDesc oi_d = TensorDesc::write(out_indices, DType::INT32, {k, 1u, rows});
    std::vector<TensorDesc> out_descs = {
        TensorDesc::write(out_values, dtype, {k, rows}),
        TensorDesc::write(out_indices, DType::INT32, {k, rows}),
    };
    TpcLaunchParams lp{};
    if (!outputs_aligned) {
      lp.grid = {1u, rows, 1u, 1u, 1u};
      lp.box = {1u, rows, 1u, 1u, 1u};
    } else {
      const auto row_lp = make_cacheline_row_launch(rows, out_descs);
      lp.grid = {1u, rows, 1u, 1u, 1u};
      lp.box = {1u, row_lp.box[0], 1u, 1u, 1u};
    }
    lp.srfs = {
        SrfArg(rows), SrfArg(max_cols), SrfArg(k), SrfArg(1u),
        SrfArg(is_bf16 ? 1u : 0u), SrfArg(1u), SrfArg(sorted ? 1u : 0u),
        SrfArg(1u), SrfArg(0u),
    };
    stream.tpc(k_tdl, {in_d, len_d, ov_d, oi_d}, lp);
    return 0u;
  }

  detail::check_capture_op_budget(stream, 2u, 0u, where);
  detail::SramReservation workspace(*sram);
  const AddrRef part_base = sram->alloc(plan.sram_bytes, 256u);
  const AddrRef part_vals = part_base;
  const AddrRef part_idx  = part_base + static_cast<int64_t>(plan.part_vals_bytes);

  const TpcKernel& k_merge = cache.load_aot("common/paged_score_topk_merge");
  const TensorDesc pv_w = TensorDesc::write(part_vals, DType::FP32, {plan.k_aligned, plan.num_splits, rows});
  const TensorDesc pi_w = TensorDesc::write(part_idx,  DType::INT32, {plan.k_aligned, plan.num_splits, rows});
  const TensorDesc pv_r = TensorDesc::read(part_vals,  DType::FP32, {plan.k_aligned, plan.num_splits, rows});
  const TensorDesc pi_r = TensorDesc::read(part_idx,   DType::INT32, {plan.k_aligned, plan.num_splits, rows});
  const TensorDesc ov_final = TensorDesc::write(out_values, DType::FP32, {k, rows});
  const TensorDesc oi_final = TensorDesc::write(out_indices, DType::INT32, {k, rows});

  stream.run_batched([&] {
    {
      TpcLaunchParams lp = make_2d_tile_launch(plan.num_splits, rows);
      lp.srfs = {
          SrfArg(rows), SrfArg(max_cols), SrfArg(k), SrfArg(plan.num_splits),
          SrfArg(0u), SrfArg(1u), SrfArg(0u), SrfArg(1u), SrfArg(0u),
      };
      stream.tpc(k_tdl, {in_d, len_d, pv_w, pi_w}, lp);
    }
    {
      TpcLaunchParams lp = make_cacheline_row_launch(rows, {ov_final, oi_final});
      lp.srfs = {SrfArg(rows), SrfArg(plan.num_splits), SrfArg(k), SrfArg(1u)};
      stream.tpc(k_merge, {pv_r, pi_r, ov_final, oi_final}, lp);
    }
  });
  return workspace.bytes();
}

size_t paged_weighted_score_topk(Stream& stream, KernelCache& cache, SramArena& sram,
                                 AddrRef q, AddrRef weights, AddrRef k_pool,
                                 AddrRef slot_table, AddrRef req_rows, AddrRef row_lens,
                                 AddrRef out_topk_vals, AddrRef out_topk_idx,
                                 AddrRef out_block_max,
                                 uint32_t batch, uint32_t num_heads, uint32_t head_dim,
                                 uint32_t num_pool_rows, uint32_t max_cols, uint32_t k,
                                 DType weights_dtype,
                                 uint32_t num_table_rows, uint32_t table_cols,
                                 uint32_t slot_stride, uint32_t slot_shift,
                                 uint32_t block_size,
                                 KvFormat kv_format,
                                 AddrRef k_scale_pool) {
  const char* where = "paged_weighted_score_topk";
  (void)kv_format_data_dtype(kv_format);
  const bool quant_kv = (kv_format != KvFormat::BF16);
  if (batch == 0u || k == 0u) return 0u;
  const bool emit_vals = has_addr(out_topk_vals);
  if (!has_addr(q) || !has_addr(weights) || !has_addr(k_pool) || !has_addr(slot_table) ||
      !has_addr(out_topk_idx) || (quant_kv && !has_addr(k_scale_pool))) {
    throw std::invalid_argument("paged_weighted_score_topk: null device address");
  }
  if (num_heads == 0u || num_heads > 128u) {
    throw std::invalid_argument("paged_weighted_score_topk: num_heads must be in [1, 128]");
  }
  if (head_dim == 0u || head_dim > 256u || (head_dim % 16u) != 0u) {
    throw std::invalid_argument(
        "paged_weighted_score_topk: head_dim must be a multiple of 16 in [16, 256]");
  }
  if (quant_kv && (head_dim % 32u) != 0u) {
    throw std::invalid_argument(
        "paged_weighted_score_topk: quantized KvFormat requires head_dim to be a multiple of 32");
  }
  if (quant_kv && (head_dim % 128u) == 0u) {
    stream.require_aligned(k_scale_pool, 4u);
  }
  if (head_dim > 128u && num_heads > 64u) {
    throw std::invalid_argument(
        "paged_weighted_score_topk: head_dim > 128 requires num_heads <= 64");
  }
  if (k > 1024u) {
    throw std::invalid_argument("paged_weighted_score_topk: k must be in [1, 1024]");
  }
  if (num_pool_rows == 0u || max_cols == 0u) {
    throw std::invalid_argument("paged_weighted_score_topk: num_pool_rows and max_cols must be > 0");
  }
  if (weights_dtype != DType::BF16 && weights_dtype != DType::FP32) {
    throw std::invalid_argument("paged_weighted_score_topk: weights_dtype must be BF16 or FP32");
  }

  const bool indirect = has_addr(req_rows);
  const bool has_lens = has_addr(row_lens);
  if (indirect) {
    if (num_table_rows == 0u || table_cols == 0u || slot_stride == 0u) {
      throw std::invalid_argument(
          "paged_weighted_score_topk: indirect mode requires non-zero table dims and slot_stride");
    }
    if (slot_shift >= 31u) {
      throw std::invalid_argument("paged_weighted_score_topk: slot_shift must be < 31");
    }
  } else {
    num_table_rows = batch;
    table_cols = max_cols;
    slot_stride = 1u;
    slot_shift = 0u;
  }

  const bool emit_bmax = (block_size > 0u);
  uint32_t max_blocks = 0u;
  if (emit_bmax) {
    if (block_size > 64u || (block_size & (block_size - 1u)) != 0u) {
      throw std::invalid_argument(
          "paged_weighted_score_topk: block_size must be a power of 2 in [1, 64]");
    }
    if (!has_addr(out_block_max)) {
      throw std::invalid_argument(
          "paged_weighted_score_topk: out_block_max must be non-null when block_size > 0");
    }
    max_blocks = div_ceil(max_cols, block_size);
  }

  check_tpc_dim_i32(batch, where, "batch");
  check_tpc_dim_i32(num_pool_rows, where, "num_pool_rows");
  check_tpc_dim_i32(max_cols, where, "max_cols");
  check_tpc_dim_i32(num_table_rows, where, "num_table_rows");
  check_tpc_dim_i32(table_cols, where, "table_cols");

  const uint64_t kp_row_bytes = kv_format_data_row_bytes(kv_format, head_dim);
  const uint64_t ks_row_bytes = kv_format_scale_row_bytes(kv_format, head_dim);
  const size_t val_bytes = static_cast<size_t>(batch) * k * sizeof(float);
  const size_t idx_bytes = static_cast<size_t>(batch) * k * sizeof(int32_t);
  const size_t q_bytes = static_cast<size_t>(batch) * num_heads * head_dim * sizeof(uint16_t);
  const size_t w_bytes = static_cast<size_t>(batch) * num_heads * dtype_size(weights_dtype);
  const size_t kp_bytes = static_cast<size_t>(num_pool_rows) * kp_row_bytes;
  const size_t ks_bytes = quant_kv ? static_cast<size_t>(num_pool_rows) * ks_row_bytes : 0u;
  const size_t st_bytes = static_cast<size_t>(num_table_rows) * table_cols * sizeof(int32_t);
  if (emit_vals) {
    stream.require_disjoint(out_topk_vals, val_bytes, out_topk_idx, idx_bytes);
    stream.require_disjoint(out_topk_vals, val_bytes, q, q_bytes);
    stream.require_disjoint(out_topk_vals, val_bytes, k_pool, kp_bytes);
    if (quant_kv) stream.require_disjoint(out_topk_vals, val_bytes, k_scale_pool, ks_bytes);
    stream.require_disjoint(out_topk_vals, val_bytes, slot_table, st_bytes);
    stream.require_disjoint(out_topk_vals, val_bytes, weights, w_bytes);
  }
  stream.require_disjoint(out_topk_idx, idx_bytes, q, q_bytes);
  stream.require_disjoint(out_topk_idx, idx_bytes, k_pool, kp_bytes);
  if (quant_kv) stream.require_disjoint(out_topk_idx, idx_bytes, k_scale_pool, ks_bytes);
  stream.require_disjoint(out_topk_idx, idx_bytes, slot_table, st_bytes);
  stream.require_disjoint(out_topk_idx, idx_bytes, weights, w_bytes);
  if (emit_bmax) {
    const size_t bm_bytes = static_cast<size_t>(batch) * max_blocks * sizeof(float);
    if (emit_vals) {
      stream.require_disjoint(out_block_max, bm_bytes, out_topk_vals, val_bytes);
    }
    stream.require_disjoint(out_block_max, bm_bytes, out_topk_idx, idx_bytes);
    stream.require_disjoint(out_block_max, bm_bytes, q, q_bytes);
    stream.require_disjoint(out_block_max, bm_bytes, k_pool, kp_bytes);
    if (quant_kv) stream.require_disjoint(out_block_max, bm_bytes, k_scale_pool, ks_bytes);
    stream.require_disjoint(out_block_max, bm_bytes, slot_table, st_bytes);
  }

  std::vector<AddrRef> align_addrs;
  if (emit_vals) align_addrs.push_back(out_topk_vals);
  align_addrs.push_back(out_topk_idx);
  if (emit_bmax) align_addrs.push_back(out_block_max);
  bool outputs_aligned = false;
  if (align_addrs.size() == 1u) {
    outputs_aligned = stream.try_require_aligned(align_addrs[0], 256u);
  } else if (align_addrs.size() == 2u) {
    outputs_aligned = stream.try_require_aligned({align_addrs[0], align_addrs[1]}, 256u);
  } else {
    outputs_aligned = stream.try_require_aligned(
        {align_addrs[0], align_addrs[1], align_addrs[2]}, 256u);
  }

  const uint32_t w_bf16 = (weights_dtype == DType::BF16) ? 1u : 0u;
  const uint32_t emit_v_u = emit_vals ? 1u : 0u;
  const uint32_t emit_bm_u = emit_bmax ? 1u : 0u;

  const TpcKernel& k_short = cache.load_aot("common/paged_score_short_circuit");

  // Mathematical identity: when max_cols <= k and neither scores nor block_max are requested,
  // every valid column in [0, row_len[b]) is guaranteed selected with zero scoring required.
  if (max_cols <= k && !emit_vals && !emit_bmax) {
    const TensorDesc st_d = has_lens
        ? TensorDesc::read(slot_table, DType::INT32, {table_cols, num_table_rows})
              .with_dynamic_unknown_bytes()
        : TensorDesc::read(slot_table, DType::INT32, {table_cols, num_table_rows})
              .with_accessed_bytes(static_cast<uint64_t>(batch) * max_cols * sizeof(int32_t));
    const TensorDesc req_d = indirect
        ? TensorDesc::read(req_rows, DType::INT32, {batch})
        : TensorDesc::read(slot_table, DType::INT32, {batch}).with_accessed_bytes(0ull);
    const TensorDesc len_d = has_lens
        ? TensorDesc::read(row_lens, DType::INT32, {batch})
        : TensorDesc::read(slot_table, DType::INT32, {batch}).with_accessed_bytes(0ull);
    const TensorDesc ov_dummy = TensorDesc::read(q, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull);
    const TensorDesc oi_d = TensorDesc::write(out_topk_idx, DType::INT32, {k, batch});
    TpcLaunchParams lp{};
    if (!outputs_aligned) {
      lp.grid = {batch, 1u, 1u, 1u, 1u};
      lp.box = {batch, 1u, 1u, 1u, 1u};
    } else {
      lp = make_cacheline_row_launch(batch, {oi_d});
    }
    lp.srfs = {
        SrfArg(batch), SrfArg(num_pool_rows), SrfArg(max_cols), SrfArg(k),
        SrfArg(indirect ? 1u : 0u), SrfArg(slot_stride), SrfArg(slot_shift),
        SrfArg(has_lens ? 1u : 0u), SrfArg(0u), SrfArg(0u),
    };
    stream.tpc(k_short, {st_d, req_d, len_d, ov_dummy, oi_d}, lp);
    return 0u;
  }

  // Single unified SRAM MME-tiled + hardware-predicated online streaming Top-K trunk:
  //   - Zero [B, max_cols] score materialization in HBM or SRAM.
  //   - Hardware QMAN predication skips inactive tiles & short-circuits L <= K in 1 epoch.
  const auto plan = detail::plan_paged_score_topk(
      batch, num_heads, head_dim, max_cols, k, block_size, max_blocks,
      has_lens, outputs_aligned, sram.available_aligned(256u));
  if (!plan.supported) {
    throw std::runtime_error(
        "paged_weighted_score_topk: insufficient SRAM for minimal MME scoring tile");
  }

  const TpcKernel& k_prep   = cache.load_aot("common/paged_score_pred_prep");
  const TpcKernel& k_gather = cache.load_aot(
      std::string("common/paged_k_gather_") + kv_format_kernel_suffix(kv_format));
  const TpcKernel& k_reduce = cache.load_aot("common/paged_mme_reduce_f32");
  const TpcKernel& k_merge  = cache.load_aot("common/paged_score_online_merge");

  detail::SramReservation workspace(sram);
  const AddrRef base = sram.alloc(plan.sram_bytes, 256u);
  int64_t off = 0;
  AddrRef pred_sram{};
  if (has_lens) {
    pred_sram = base + off;
    off += static_cast<int64_t>(plan.pred_bytes);
  }
  AddrRef tile_meta_sram{};
  if (plan.use_compact) {
    tile_meta_sram = base + off;
    off += static_cast<int64_t>(plan.tile_meta_bytes);
  }
  const AddrRef run_vals = base + off;
  off += static_cast<int64_t>(plan.run_vals_bytes);
  const AddrRef run_idx = base + off;
  off += static_cast<int64_t>(plan.run_idx_bytes);
  AddrRef part_vals{};
  AddrRef part_idx{};
  if (plan.max_compact_merge_rows > 0u || plan.num_splits > 1u) {
    part_vals = base + off;
    off += static_cast<int64_t>(plan.part_vals_bytes);
    part_idx = base + off;
    off += static_cast<int64_t>(plan.part_idx_bytes);
  }
  AddrRef q_sram[2]{};
  AddrRef k_sram[2]{};
  AddrRef dots_sram[2]{};
  AddrRef mask_sram[2]{};
  for (uint32_t sl = 0u; sl < plan.num_slots; ++sl) {
    if (plan.use_compact) {
      q_sram[sl] = base + off;
      off += static_cast<int64_t>(plan.q_slot_bytes);
    }
    k_sram[sl] = base + off;
    off += static_cast<int64_t>(plan.k_slot_bytes);
    dots_sram[sl] = base + off;
    off += static_cast<int64_t>(plan.dots_slot_bytes);
    mask_sram[sl] = base + off;
    off += static_cast<int64_t>(plan.mask_slot_bytes);
  }

  auto make_line_slot_pred = [&](uint32_t li, uint8_t pid, uint8_t comp_id,
                                 uint8_t grp_id = 0u, uint8_t grp_comp = 0u) -> PredicateRef {
    if (!has_lens) return PredicateRef{};
    return PredicateRef(pred_sram + static_cast<int64_t>(li) * 256,
                        pid, comp_id, grp_id, grp_comp);
  };

  size_t mme_per_chunk = 0u;
  size_t tpc_per_chunk = 0u;
  {
    GemmParams probe_gp{};
    probe_gp.addr_a = AddrRef(0x1000ull);
    probe_gp.addr_b = AddrRef(0x2000ull);
    probe_gp.addr_c = AddrRef(0x3000ull);
    probe_gp.M = num_heads;
    probe_gp.N = plan.tile_k;
    probe_gp.K = head_dim;
    probe_gp.batch = plan.batch_chunk;
    probe_gp.dtype_in = DType::BF16;
    probe_gp.dtype_out = DType::FP32;
    probe_gp.trans_b = true;
    probe_gp.relu = true;
    if (!has_lens) {
      const size_t mme_per_tile = count_gemm_activations(probe_gp);
      mme_per_chunk = static_cast<size_t>(plan.num_tiles) * mme_per_tile;
      tpc_per_chunk =
          static_cast<size_t>(plan.num_tiles) * (plan.num_splits > 1u ? 3u : 2u) +
          ((plan.num_tiles == 1u && plan.num_splits > 1u) ? 0u : 1u);
    } else {
      const bool chunk_compact = plan.use_compact && (plan.batch_chunk > 1u);
      uint32_t probe_buckets[10]{};
      const uint32_t n_bkt =
          chunk_compact ? detail::fill_paged_score_buckets(plan.batch_chunk, probe_buckets) : 0u;
      size_t mme_per_tile = 0u;
      if (chunk_compact) {
        for (uint32_t bi = 0u; bi < n_bkt; ++bi) {
          probe_gp.batch = probe_buckets[bi];
          mme_per_tile += count_gemm_activations(probe_gp);
        }
      } else {
        mme_per_tile = count_gemm_activations(probe_gp);
      }
      mme_per_chunk = static_cast<size_t>(plan.num_tiles) * mme_per_tile;
      const size_t tpc_per_tile =
          (chunk_compact ? 1u : 0u) + (plan.num_splits > 1u ? 3u : 2u);
      tpc_per_chunk = 3u + static_cast<size_t>(plan.num_tiles) * tpc_per_tile;
    }
    // Fail-fast before recording if even a single independent batch chunk exceeds one segment.
    detail::check_capture_op_budget(stream, tpc_per_chunk, mme_per_chunk, where);
  }

  const uint32_t gather_chunks = plan.tile_k / 64u;
  const uint32_t is_running_u = (plan.num_splits == 1u) ? 1u : 0u;
  const bool direct_single_tile_merge =
      (!has_lens) && (plan.num_tiles == 1u) && (plan.num_splits > 1u);

  stream.run_batched([&] {
    for (uint32_t b0 = 0u; b0 < batch; b0 += plan.batch_chunk) {
      if (b0 > 0u) {
        // Each batch chunk is self-contained (fresh SRAM scratch, disjoint output rows),
        // so auto-seal the capture segment between chunks when remaining headroom is tight.
        detail::check_capture_op_budget(stream, tpc_per_chunk, mme_per_chunk, where);
      }
      const uint32_t cur_b = std::min(plan.batch_chunk, batch - b0);
      const bool cur_compact = plan.use_compact && (cur_b > 1u);
      uint32_t cur_buckets[10]{};
      const uint32_t cur_num_buckets =
          cur_compact ? detail::fill_paged_score_buckets(cur_b, cur_buckets) : 0u;
      const uint32_t cur_slots_per_tile = cur_compact ? (2u + cur_num_buckets) : 2u;
      const uint32_t cur_num_pred_lines =
          has_lens ? detail::paged_score_pred_line_count(plan.num_tiles, cur_slots_per_tile) : 0u;
      const AddrRef q_c =
          q + static_cast<int64_t>(b0) * num_heads * head_dim * static_cast<int64_t>(sizeof(uint16_t));
      const AddrRef w_c =
          weights + static_cast<int64_t>(b0) * num_heads * static_cast<int64_t>(dtype_size(weights_dtype));
      const AddrRef st_c =
          indirect ? slot_table
                   : (slot_table + static_cast<int64_t>(b0) * max_cols * static_cast<int64_t>(sizeof(int32_t)));
      const uint32_t st_rows_c = indirect ? num_table_rows : cur_b;
      const AddrRef req_c =
          indirect ? (req_rows + static_cast<int64_t>(b0) * static_cast<int64_t>(sizeof(int32_t)))
                   : AddrRef{};
      const AddrRef len_c =
          has_lens ? (row_lens + static_cast<int64_t>(b0) * static_cast<int64_t>(sizeof(int32_t)))
                   : AddrRef{};
      const AddrRef ov_c =
          emit_vals ? (out_topk_vals + static_cast<int64_t>(b0) * k * static_cast<int64_t>(sizeof(float)))
                    : AddrRef{};
      const AddrRef oi_c =
          out_topk_idx + static_cast<int64_t>(b0) * k * static_cast<int64_t>(sizeof(int32_t));
      const AddrRef bm_c =
          emit_bmax ? (out_block_max + static_cast<int64_t>(b0) * max_blocks * static_cast<int64_t>(sizeof(float)))
                    : AddrRef{};

      const TensorDesc w_d = TensorDesc::read(w_c, weights_dtype, {num_heads, cur_b});
      const TensorDesc req_d = indirect
          ? TensorDesc::read(req_c, DType::INT32, {cur_b})
          : TensorDesc::read(st_c, DType::INT32, {cur_b}).with_accessed_bytes(0ull);
      const TensorDesc len_d = has_lens
          ? TensorDesc::read(len_c, DType::INT32, {cur_b})
          : TensorDesc::read(st_c, DType::INT32, {cur_b}).with_accessed_bytes(0ull);
      const TensorDesc ov_dummy = TensorDesc::read(q_c, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull);
      const TensorDesc bmax_dummy = TensorDesc::read(q_c, DType::FP32, {1u, 1u}).with_accessed_bytes(0ull);
      const TensorDesc meta_dummy = TensorDesc::read(q_c, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull);
      const TensorDesc q_dummy = TensorDesc::read(q_c, DType::INT32, {1u, 1u, 1u}).with_accessed_bytes(0ull);
      const TensorDesc part_dummy = TensorDesc::read(run_vals, DType::FP32, {1u, 1u, 1u}).with_accessed_bytes(0ull);

      auto make_out_row_launch = [&]() -> TpcLaunchParams {
        if (!outputs_aligned) {
          TpcLaunchParams lp{};
          lp.grid = {cur_b, 1u, 1u, 1u, 1u};
          lp.box = {cur_b, 1u, 1u, 1u, 1u};
          return lp;
        }
        std::vector<TensorDesc> out_descs = {
            TensorDesc::write(oi_c, DType::INT32, {k, cur_b}),
        };
        if (emit_vals) out_descs.push_back(TensorDesc::write(ov_c, DType::FP32, {k, cur_b}));
        return make_cacheline_row_launch(cur_b, out_descs);
      };

      const PredicateRef pred_fast = make_line_slot_pred(0u, 3u, 4u);
      const PredicateRef pred_any_scored = make_line_slot_pred(0u, 5u, 6u);
      auto pred_tile_any = [&](uint32_t t) -> PredicateRef {
        if (!has_lens) return PredicateRef{};
        uint32_t li = 0u;
        uint8_t s0 = 0u;
        detail::paged_score_tile_pred_slot(t, cur_slots_per_tile, li, s0);
        return make_line_slot_pred(li, s0, static_cast<uint8_t>(s0 + 1u));
      };
      auto pred_tile_mme = [&](uint32_t t, uint32_t bi) -> PredicateRef {
        if (!has_lens) return PredicateRef{};
        uint32_t li = 0u;
        uint8_t s0 = 0u;
        detail::paged_score_tile_pred_slot(t, cur_slots_per_tile, li, s0);
        if (!cur_compact) return make_line_slot_pred(li, s0, static_cast<uint8_t>(s0 + 1u));
        return make_line_slot_pred(li, static_cast<uint8_t>(s0 + 2u + bi), 0u,
                                   s0, static_cast<uint8_t>(s0 + 1u));
      };

      // Stage 0 (1-core Static-CQ inside the SAME epoch via CoreRange{0,1}): compute
      // hardware predicate lines and per-tile active-row compaction metadata in SRAM.
      if (has_lens) {
        const TensorDesc pred_w =
            TensorDesc::write(pred_sram, DType::INT32, {64u, cur_num_pred_lines});
        const TensorDesc meta_w = cur_compact
            ? TensorDesc::write(tile_meta_sram, DType::INT32, {plan.meta_stride, plan.num_tiles})
            : meta_dummy;
        TpcLaunchParams lp{};
        lp.grid = {1u, 1u, 1u, 1u, 1u};
        lp.box = {1u, 1u, 1u, 1u, 1u};
        lp.core_range = CoreRange(0u, 1u);
        lp.srfs = {
            SrfArg(cur_b), SrfArg(max_cols), SrfArg(k), SrfArg(1u),
            SrfArg(indirect ? 1u : 0u), SrfArg(st_rows_c),
            SrfArg(emit_v_u), SrfArg(emit_bm_u),
            SrfArg(plan.tile_k), SrfArg(plan.num_tiles),
            SrfArg(cur_compact ? 1u : 0u), SrfArg(cur_num_buckets),
            SrfArg(plan.max_tile_splits),
        };
        stream.tpc(k_prep, {len_d, req_d, pred_w, meta_w}, lp);

        // Op 0 (Static-CQ predicated on pred_fast): zero-score short-circuit for fast rows.
        const TensorDesc st_sc =
            TensorDesc::read(st_c, DType::INT32, {table_cols, st_rows_c})
                .with_dynamic_unknown_bytes();
        const TensorDesc ov_sc =
            emit_vals ? TensorDesc::write(ov_c, DType::FP32, {k, cur_b}) : ov_dummy;
        const TensorDesc oi_sc = TensorDesc::write(oi_c, DType::INT32, {k, cur_b});
        TpcLaunchParams lp_sc = make_out_row_launch();
        lp_sc.predicate = pred_fast;
        lp_sc.srfs = {
            SrfArg(cur_b), SrfArg(num_pool_rows), SrfArg(max_cols), SrfArg(k),
            SrfArg(indirect ? 1u : 0u), SrfArg(slot_stride), SrfArg(slot_shift),
            SrfArg(1u), SrfArg(emit_v_u), SrfArg(emit_bm_u),
        };
        stream.tpc(k_short, {st_sc, req_d, len_d, ov_sc, oi_sc}, lp_sc);
      }

      const TensorDesc meta_r = cur_compact
          ? TensorDesc::read(tile_meta_sram, DType::INT32, {plan.meta_stride, plan.num_tiles})
          : meta_dummy;

      auto emit_gather = [&](uint32_t t) {
        const uint32_t sl = t % plan.num_slots;
        const uint32_t tile_col0 = t * plan.tile_k;
        const uint32_t eff_tile_cols = std::min(plan.tile_k, max_cols - tile_col0);
        const TensorDesc st_t = has_lens
            ? TensorDesc::read(st_c, DType::INT32, {table_cols, st_rows_c})
                  .with_dynamic_unknown_bytes()
            : TensorDesc::read(st_c, DType::INT32, {table_cols, st_rows_c})
                  .with_accessed_bytes(static_cast<uint64_t>(cur_b) * eff_tile_cols * sizeof(int32_t));
        const TensorDesc ms_w = TensorDesc::write(mask_sram[sl], DType::INT32, {plan.tile_k, cur_b});
        const TensorDesc q_in_d = cur_compact
            ? TensorDesc::read(q_c, DType::INT32, {head_dim / 2u, num_heads, cur_b})
            : q_dummy;
        const TensorDesc q_cmp_w = cur_compact
            ? TensorDesc::write(q_sram[sl], DType::INT32, {head_dim / 2u, num_heads, cur_b})
            : q_dummy;
        TpcLaunchParams lp{};
        if (cur_compact) {
          lp.grid = {24u, 1u, 1u, 1u, 1u};
          lp.box = {1u, 1u, 1u, 1u, 1u};
        } else {
          lp = detail::make_row_launch(gather_chunks * cur_b);
        }
        lp.predicate = pred_tile_any(t);
        lp.srfs = {
            SrfArg(cur_b), SrfArg(head_dim), SrfArg(num_pool_rows), SrfArg(max_cols),
            SrfArg(tile_col0), SrfArg(plan.tile_k), SrfArg(indirect ? 1u : 0u),
            SrfArg(slot_stride), SrfArg(slot_shift), SrfArg(has_lens ? 1u : 0u),
            SrfArg(k), SrfArg(block_size), SrfArg(emit_v_u),
            SrfArg(cur_compact ? 1u : 0u), SrfArg(t), SrfArg(num_heads),
        };
        if (!quant_kv) {
          const TensorDesc kp_t = has_lens
              ? TensorDesc::read(k_pool, DType::INT32, {head_dim / 2u, num_pool_rows})
                    .with_dynamic_unknown_bytes()
              : TensorDesc::read(k_pool, DType::INT32, {head_dim / 2u, num_pool_rows})
                    .with_accessed_bytes(static_cast<uint64_t>(cur_b) * eff_tile_cols * kp_row_bytes);
          const TensorDesc ks_w = TensorDesc::write(k_sram[sl], DType::INT32, {head_dim / 2u, plan.tile_k, cur_b});
          stream.tpc(k_gather, {kp_t, st_t, req_d, len_d, ks_w, ms_w, q_in_d, q_cmp_w, meta_r}, lp);
        } else {
          const TensorDesc kp_t = has_lens
              ? TensorDesc::read(k_pool, kv_format_data_dtype(kv_format),
                                 {kv_format_data_dim0(kv_format, head_dim), num_pool_rows})
                    .with_dynamic_unknown_bytes()
              : TensorDesc::read(k_pool, kv_format_data_dtype(kv_format),
                                 {kv_format_data_dim0(kv_format, head_dim), num_pool_rows})
                    .with_accessed_bytes(static_cast<uint64_t>(cur_b) * eff_tile_cols * kp_row_bytes);
          const TensorDesc ksc_t = has_lens
              ? TensorDesc::read(k_scale_pool, DType::UINT8, {head_dim / 32u, num_pool_rows})
                    .with_dynamic_unknown_bytes()
              : TensorDesc::read(k_scale_pool, DType::UINT8, {head_dim / 32u, num_pool_rows})
                    .with_accessed_bytes(static_cast<uint64_t>(cur_b) * eff_tile_cols * ks_row_bytes);
          const TensorDesc ks_w = TensorDesc::write(k_sram[sl], DType::BF16, {head_dim, plan.tile_k, cur_b});
          stream.tpc(k_gather,
                     {kp_t, ksc_t, st_t, req_d, len_d, ks_w, ms_w, q_in_d, q_cmp_w, meta_r}, lp);
        }
      };

      auto emit_mme = [&](uint32_t t) {
        const uint32_t sl = t % plan.num_slots;
        if (!cur_compact) {
          GemmParams gp{};
          gp.addr_a = q_c;
          gp.addr_b = k_sram[sl];
          gp.addr_c = dots_sram[sl];
          gp.M = num_heads;
          gp.N = plan.tile_k;
          gp.K = head_dim;
          gp.batch = cur_b;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::FP32;
          gp.trans_b = true;
          gp.relu = true;
          gp.predicate = pred_tile_mme(t, 0u);
          stream.gemm(gp);
          return;
        }
        // Mutually exclusive factor-4 MME geometry buckets: only the smallest bucket
        // >= active_b(t) executes on hardware; inactive buckets drop in ~2 QMAN cycles.
        for (uint32_t bi = 0u; bi < cur_num_buckets; ++bi) {
          GemmParams gp{};
          gp.addr_a = q_sram[sl];
          gp.addr_b = k_sram[sl];
          gp.addr_c = dots_sram[sl];
          gp.M = num_heads;
          gp.N = plan.tile_k;
          gp.K = head_dim;
          gp.batch = cur_buckets[bi];
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::FP32;
          gp.trans_b = true;
          gp.relu = true;
          gp.predicate = pred_tile_mme(t, bi);
          stream.gemm(gp);
        }
      };

      auto emit_reduce_and_merge = [&](uint32_t t) {
        const uint32_t sl = t % plan.num_slots;
        const uint32_t tile_col0 = t * plan.tile_k;
        const uint32_t eff_tile_cols = std::min(plan.tile_k, max_cols - tile_col0);
        const PredicateRef pr_t = pred_tile_any(t);

        const TensorDesc ds_r = TensorDesc::read(dots_sram[sl], DType::FP32, {plan.tile_k, num_heads, cur_b});
        const TensorDesc ms_r = TensorDesc::read(mask_sram[sl], DType::INT32, {plan.tile_k, cur_b});
        const AddrRef out_v_sram = (cur_compact || plan.num_splits == 1u) ? run_vals : part_vals;
        const AddrRef out_i_sram = (cur_compact || plan.num_splits == 1u) ? run_idx : part_idx;
        const uint32_t out_s_dim = cur_compact ? 1u : plan.num_splits;
        const Access state_acc =
            ((cur_compact || plan.num_splits == 1u) && t > 0u) ? Access::ReadWrite : Access::Write;
        const TensorDesc ov_sram = TensorDesc::contiguous(
            out_v_sram, DType::FP32, state_acc, {plan.k_aligned, out_s_dim, cur_b});
        const TensorDesc oi_sram = TensorDesc::contiguous(
            out_i_sram, DType::INT32, state_acc, {plan.k_aligned, out_s_dim, cur_b});
        const bool cur_compact_splits = cur_compact && (plan.max_compact_merge_rows > 0u);
        const TensorDesc pv_w = cur_compact_splits
            ? TensorDesc::write(part_vals, DType::FP32, {plan.k_aligned, 24u, 1u})
            : part_dummy;
        const TensorDesc pi_w = cur_compact_splits
            ? TensorDesc::write(part_idx, DType::INT32, {plan.k_aligned, 24u, 1u})
            : part_dummy;
        const TensorDesc bm_t = emit_bmax
            ? (has_lens
                  ? TensorDesc::contiguous(
                        bm_c, DType::FP32,
                        (t == 0u) ? Access::Write : Access::ReadWrite,
                        {max_blocks, cur_b}).with_dynamic_unknown_bytes()
                  : TensorDesc::contiguous(
                        bm_c, DType::FP32,
                        (t == 0u) ? Access::Write : Access::ReadWrite,
                        {max_blocks, cur_b})
                        .with_accessed_bytes(
                            static_cast<uint64_t>(cur_b) * div_ceil(eff_tile_cols, block_size) * sizeof(float)))
            : bmax_dummy;

        TpcLaunchParams lp{};
        uint32_t srf_splits = plan.num_splits;
        if (cur_compact) {
          const uint32_t n_workers = plan.force_row_grouped_bmax ? 1u : 24u;
          lp.grid = {n_workers, 1u, 1u, 1u, 1u};
          lp.box = {1u, 1u, 1u, 1u, 1u};
          srf_splits = n_workers;
        } else if (plan.force_row_grouped_bmax) {
          lp.grid = {1u, cur_b, 1u, 1u, 1u};
          if (!outputs_aligned) {
            lp.box = {1u, cur_b, 1u, 1u, 1u};
          } else {
            const auto row_lp = make_cacheline_row_launch(cur_b, {bm_t});
            lp.box = {1u, row_lp.box[0], 1u, 1u, 1u};
          }
        } else {
          lp = make_2d_tile_launch(plan.num_splits, cur_b);
        }
        lp.predicate = pr_t;
        lp.srfs = {
            SrfArg(cur_b), SrfArg(num_heads), SrfArg(max_cols), SrfArg(tile_col0),
            SrfArg(plan.tile_k), SrfArg(t), SrfArg(k), SrfArg(srf_splits),
            SrfArg(w_bf16), SrfArg(has_lens ? 1u : 0u),
            SrfArg(indirect ? 1u : 0u), SrfArg(st_rows_c),
            SrfArg(block_size), SrfArg(emit_v_u), SrfArg(is_running_u),
            SrfArg(cur_compact ? 1u : 0u),
        };
        stream.tpc(k_reduce,
                   {ds_r, w_d, ms_r, len_d, req_d, ov_sram, oi_sram, bm_t, meta_r, pv_w, pi_w}, lp);

        if (cur_compact_splits || plan.num_splits > 1u) {
          const TensorDesc pv_r = cur_compact_splits
              ? TensorDesc::read(part_vals, DType::FP32, {plan.k_aligned, 24u, 1u})
              : TensorDesc::read(part_vals, DType::FP32, {plan.k_aligned, plan.num_splits, cur_b});
          const TensorDesc pi_r = cur_compact_splits
              ? TensorDesc::read(part_idx, DType::INT32, {plan.k_aligned, 24u, 1u})
              : TensorDesc::read(part_idx, DType::INT32, {plan.k_aligned, plan.num_splits, cur_b});
          const Access run_acc = (t > 0u) ? Access::ReadWrite : Access::Write;
          const TensorDesc rv_d = direct_single_tile_merge
              ? TensorDesc::read(run_vals, DType::FP32, {plan.k_aligned, 1u, cur_b}).with_accessed_bytes(0ull)
              : TensorDesc::contiguous(run_vals, DType::FP32, run_acc, {plan.k_aligned, 1u, cur_b});
          const TensorDesc ri_d = direct_single_tile_merge
              ? TensorDesc::read(run_idx, DType::INT32, {plan.k_aligned, 1u, cur_b}).with_accessed_bytes(0ull)
              : TensorDesc::contiguous(run_idx, DType::INT32, run_acc, {plan.k_aligned, 1u, cur_b});
          const TensorDesc ov_f = (direct_single_tile_merge && emit_vals)
              ? TensorDesc::write(ov_c, DType::FP32, {k, cur_b})
              : ov_dummy;
          const TensorDesc oi_f = direct_single_tile_merge
              ? TensorDesc::write(oi_c, DType::INT32, {k, cur_b})
              : TensorDesc::read(oi_c, DType::INT32, {k, cur_b}).with_accessed_bytes(0ull);
          TpcLaunchParams lp_m{};
          if (cur_compact_splits) {
            // Derived directly from streaming_plan.hpp: max_compact_merge_rows = min(bc, 24/2).
            const uint32_t n_merge_cores = std::min(cur_b, plan.max_compact_merge_rows);
            lp_m.grid = {n_merge_cores, 1u, 1u, 1u, 1u};
            lp_m.box = {1u, 1u, 1u, 1u, 1u};
            lp_m.predicate = pr_t;
          } else {
            lp_m = direct_single_tile_merge ? make_out_row_launch() : detail::make_row_launch(cur_b);
            lp_m.predicate = pr_t;
          }
          lp_m.srfs = {
              SrfArg(cur_b), SrfArg(max_cols), SrfArg(k), SrfArg(plan.num_splits),
              SrfArg(tile_col0), SrfArg(t), SrfArg(has_lens ? 1u : 0u),
              SrfArg(indirect ? 1u : 0u), SrfArg(st_rows_c),
              SrfArg(emit_v_u), SrfArg(emit_bm_u),
              SrfArg(0u), SrfArg(direct_single_tile_merge ? 1u : 0u),
              SrfArg(cur_compact ? 1u : 0u),
          };
          stream.tpc(k_merge, {len_d, req_d, pv_r, pi_r, rv_d, ri_d, ov_f, oi_f, meta_r}, lp_m);
        }
      };

      if (plan.num_slots == 2u && plan.num_tiles >= 2u) {
        // Software-pipelined MME || TPC ping-pong across 2 SRAM slots:
        //   gather(0), MME(0) -> [gather(t) || MME(t-1), MME(t) || reduce(t-1)] -> reduce(T-1)
        emit_gather(0u);
        emit_mme(0u);
        for (uint32_t t = 1u; t < plan.num_tiles; ++t) {
          emit_gather(t);
          emit_mme(t);
          emit_reduce_and_merge(t - 1u);
        }
        emit_reduce_and_merge(plan.num_tiles - 1u);
      } else {
        for (uint32_t t = 0u; t < plan.num_tiles; ++t) {
          emit_gather(t);
          emit_mme(t);
          emit_reduce_and_merge(t);
        }
      }

      if (!direct_single_tile_merge) {
        const TensorDesc pv_dummy = TensorDesc::read(run_vals, DType::FP32, {1u, 1u, 1u}).with_accessed_bytes(0ull);
        const TensorDesc pi_dummy = TensorDesc::read(run_idx, DType::INT32, {1u, 1u, 1u}).with_accessed_bytes(0ull);
        const TensorDesc rv_r = TensorDesc::read(run_vals, DType::FP32, {plan.k_aligned, 1u, cur_b});
        const TensorDesc ri_r = TensorDesc::read(run_idx, DType::INT32, {plan.k_aligned, 1u, cur_b});
        const Access out_acc = has_lens ? Access::ReadWrite : Access::Write;
        const TensorDesc ov_f = emit_vals
            ? TensorDesc::contiguous(ov_c, DType::FP32, out_acc, {k, cur_b})
            : ov_dummy;
        const TensorDesc oi_f = TensorDesc::contiguous(oi_c, DType::INT32, out_acc, {k, cur_b});
        TpcLaunchParams lp_f = make_out_row_launch();
        lp_f.predicate = pred_any_scored;
        lp_f.srfs = {
            SrfArg(cur_b), SrfArg(max_cols), SrfArg(k), SrfArg(1u),
            SrfArg(0u), SrfArg(0u), SrfArg(has_lens ? 1u : 0u),
            SrfArg(indirect ? 1u : 0u), SrfArg(st_rows_c),
            SrfArg(emit_v_u), SrfArg(emit_bm_u),
            SrfArg(1u), SrfArg(0u), SrfArg(0u),
        };
        stream.tpc(k_merge, {len_d, req_d, pv_dummy, pi_dummy, rv_r, ri_r, ov_f, oi_f, meta_dummy}, lp_f);
      }
    }
  });
  return workspace.bytes();
}

void flatten_2d_checked(Stream& stream, KernelCache& cache,
                        AddrRef idx0, AddrRef idx1, AddrRef out,
                        uint32_t rows, uint32_t cols,
                        uint32_t size0, uint32_t size1,
                        bool i0_wide, bool i1_wide,
                        uint32_t mode0, uint32_t mode1) {
  const char* where = "flatten_2d_checked";
  if (rows == 0u || cols == 0u) return;
  if (mode0 > 3u || mode1 > 3u) {
    throw std::invalid_argument("flatten_2d_checked: mode must be in [0, 3]");
  }
  check_tpc_dim_i32(rows, where, "rows");
  check_tpc_dim_i32(cols, where, "cols");
  check_tpc_dim_i32(size0, where, "size0");
  check_tpc_dim_i32(size1, where, "size1");
  if (static_cast<uint64_t>(size0) * static_cast<uint64_t>(size1) >
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("flatten_2d_checked: size0 * size1 exceeds INT32_MAX");
  }
  if (!has_addr(idx0) || !has_addr(idx1) || !has_addr(out)) {
    throw std::invalid_argument("flatten_2d_checked: null device address");
  }

  auto make_idx_desc = [&](AddrRef addr, bool wide, uint32_t mode) -> TensorDesc {
    const uint32_t w = wide ? 2u : 1u;
    const uint32_t d0 = (mode == 0u || mode == 2u) ? (cols * w) : w;
    const uint32_t d1 = (mode == 0u || mode == 1u) ? rows : 1u;
    check_tpc_dim_i32(d0, where, "idx_dim0");
    return TensorDesc::read(addr, DType::INT32, {d0, d1});
  };
  auto idx_bytes = [&](bool wide, uint32_t mode) -> size_t {
    const size_t esz = wide ? 8u : 4u;
    const size_t c = (mode == 0u || mode == 2u) ? cols : 1u;
    const size_t r = (mode == 0u || mode == 1u) ? rows : 1u;
    return r * c * esz;
  };
  const size_t out_bytes = static_cast<size_t>(rows) * cols * sizeof(int32_t);
  stream.require_disjoint(out, out_bytes, idx0, idx_bytes(i0_wide, mode0));
  stream.require_disjoint(out, out_bytes, idx1, idx_bytes(i1_wide, mode1));

  const char* aot_name = i0_wide
      ? (i1_wide ? "common/flatten_2d_checked_i64_i64" : "common/flatten_2d_checked_i64_i32")
      : (i1_wide ? "common/flatten_2d_checked_i32_i64" : "common/flatten_2d_checked_i32_i32");
  const TpcKernel& kern = cache.load_aot(aot_name);
  const TensorDesc d0 = make_idx_desc(idx0, i0_wide, mode0);
  const TensorDesc d1 = make_idx_desc(idx1, i1_wide, mode1);
  const TensorDesc out_desc = TensorDesc::write(out, DType::INT32, {cols, rows});

  const uint32_t c_chunks = div_ceil(cols, 64u);
  const bool aligned = stream.try_require_aligned(out, 256u);
  TpcLaunchParams lp{};
  lp.grid = {c_chunks, rows, 1u, 1u, 1u};
  if (rows == 1u) {
    lp.box = {aligned ? std::max(1u, div_ceil(c_chunks, kNumTpcCores)) : c_chunks,
              1u, 1u, 1u, 1u};
  } else if (aligned && (cols % 64u) == 0u) {
    lp = make_2d_tile_launch(c_chunks, rows);
  } else {
    lp.box = {c_chunks,
              aligned ? make_cacheline_row_launch(rows, {out_desc}).box[0] : rows,
              1u, 1u, 1u};
  }
  lp.srfs = {SrfArg(rows), SrfArg(cols), SrfArg(size0), SrfArg(size1),
             SrfArg(mode0), SrfArg(mode1)};
  stream.tpc(kern, {d0, d1, out_desc}, lp);
}

}  // namespace gaudirt::ops
