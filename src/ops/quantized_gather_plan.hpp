// SPDX-License-Identifier: Apache-2.0
// Pure-host 3D slab planner & validation for general >4 GiB 64-bit quantized row gather.
// Shared between src/ops/ops.cpp and pure-host unit tests (single source of truth).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "gaudirt/ops/ops.hpp"

namespace gaudirt::ops::detail {

struct QuantizedGatherSlabPlan {
  uint32_t slab_shift = 0;
  uint32_t slab_rows = 0;
  uint32_t num_slabs = 0;
  uint32_t row_elems_w = 0;
  uint32_t row_elems_s = 0;
  uint32_t tile_cols = 128;
  DType weight_dtype = DType::BF16;
  size_t weight_bytes = 0;
  size_t scale_bytes = 0;
  size_t idx_bytes = 0;
  size_t out_bytes = 0;
};

inline QuantizedGatherSlabPlan plan_quantized_gather_slabs(
    const QuantizedGatherConfig& cfg) {
  if (cfg.num_rows == 0ull) {
    throw std::invalid_argument("quantized_embedding_gather: num_rows must be > 0");
  }
  if (cfg.num_indices == 0u ||
      cfg.num_indices > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument(
        "quantized_embedding_gather: num_indices must be in [1, INT32_MAX]");
  }
  if (cfg.dim == 0u ||
      cfg.dim > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument(
        "quantized_embedding_gather: dim must be in [1, INT32_MAX]");
  }

  QuantizedGatherSlabPlan p{};
  uint64_t row_bytes_w = 0ull;
  switch (cfg.mode) {
    case TableQuantMode::BF16:
      p.weight_dtype = DType::BF16;
      p.row_elems_w = cfg.dim;
      p.row_elems_s = 0u;
      p.tile_cols = 128u;
      row_bytes_w = static_cast<uint64_t>(cfg.dim) * 2ull;
      break;
    case TableQuantMode::FP8_E4M3_UE8M0:
    case TableQuantMode::FP8_E4M3FN_UE8M0:
      if (cfg.block_size != 32u) {
        throw std::invalid_argument(
            "quantized_embedding_gather: FP8_E4M3*_UE8M0 requires block_size == 32");
      }
      if ((cfg.dim % cfg.block_size) != 0u) {
        throw std::invalid_argument(
            "quantized_embedding_gather: dim must be a multiple of block_size (32)");
      }
      p.weight_dtype = (cfg.mode == TableQuantMode::FP8_E4M3FN_UE8M0)
                           ? DType::UINT8
                           : DType::FP8_143;
      p.row_elems_w = cfg.dim;
      p.row_elems_s = cfg.dim / cfg.block_size;
      p.tile_cols = 256u;
      row_bytes_w = static_cast<uint64_t>(cfg.dim);
      break;
    case TableQuantMode::MXFP4_UE8M0:
      if (cfg.block_size != 32u) {
        throw std::invalid_argument(
            "quantized_embedding_gather: MXFP4_UE8M0 requires block_size == 32");
      }
      if ((cfg.dim % cfg.block_size) != 0u) {
        throw std::invalid_argument(
            "quantized_embedding_gather: dim must be a multiple of block_size (32)");
      }
      p.weight_dtype = DType::UINT8;
      p.row_elems_w = cfg.dim / 2u;
      p.row_elems_s = cfg.dim / cfg.block_size;
      p.tile_cols = 256u;
      row_bytes_w = static_cast<uint64_t>(cfg.dim / 2u);
      break;
    default:
      throw std::invalid_argument("quantized_embedding_gather: unsupported TableQuantMode");
  }

  constexpr uint64_t kMaxSize = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (cfg.num_rows > kMaxSize / row_bytes_w) {
    throw std::invalid_argument("quantized_embedding_gather: weight byte span overflows size_t");
  }
  p.weight_bytes = static_cast<size_t>(cfg.num_rows * row_bytes_w);

  if (p.row_elems_s > 0u) {
    const uint64_t row_bytes_s = static_cast<uint64_t>(p.row_elems_s);
    if (cfg.num_rows > kMaxSize / row_bytes_s) {
      throw std::invalid_argument("quantized_embedding_gather: scale byte span overflows size_t");
    }
    p.scale_bytes = static_cast<size_t>(cfg.num_rows * row_bytes_s);
  }

  const uint64_t idx_elem = cfg.indices_are_i64 ? 8ull : 4ull;
  if (static_cast<uint64_t>(cfg.num_indices) > kMaxSize / idx_elem) {
    throw std::invalid_argument("quantized_embedding_gather: indices byte span overflows size_t");
  }
  p.idx_bytes = static_cast<size_t>(static_cast<uint64_t>(cfg.num_indices) * idx_elem);

  const uint64_t out_row_bytes = static_cast<uint64_t>(cfg.dim) * 2ull;
  if (static_cast<uint64_t>(cfg.num_indices) > kMaxSize / out_row_bytes) {
    throw std::invalid_argument("quantized_embedding_gather: output byte span overflows size_t");
  }
  p.out_bytes = static_cast<size_t>(static_cast<uint64_t>(cfg.num_indices) * out_row_bytes);

  // Choose power-of-2 slab rows keeping each 3D slab <= 64 MiB (every hardware stride <= 64M,
  // safely below INT32_MAX). When num_rows fits inside one slab, use exact slab_rows = num_rows
  // and num_slabs = 1 so TensorDesc::byte_span() matches actual weight_bytes with zero padding.
  constexpr uint64_t kMaxSlabBytes = 64ull * 1024ull * 1024ull;
  uint32_t slab_shift = 0u;
  while (slab_shift < 20u &&
         ((1ull << (slab_shift + 1u)) * row_bytes_w) <= kMaxSlabBytes) {
    ++slab_shift;
  }
  const uint64_t slab_cap = 1ull << slab_shift;
  p.slab_shift = slab_shift;
  if (cfg.num_rows <= slab_cap) {
    p.slab_rows = static_cast<uint32_t>(cfg.num_rows);
    p.num_slabs = 1u;
  } else {
    const uint64_t ns = (cfg.num_rows + slab_cap - 1ull) / slab_cap;
    if (ns > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument(
          "quantized_embedding_gather: 3D num_slabs exceeds 32-bit TPC dimension limit");
    }
    p.slab_rows = static_cast<uint32_t>(slab_cap);
    p.num_slabs = static_cast<uint32_t>(ns);
  }
  return p;
}

}  // namespace gaudirt::ops::detail
