// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

#include "gaudirt/graph.hpp"

namespace gaudirt::detail {

// Unified pure-host TensorDesc validation & byte-span computation.
// Enforces:
//   - ndims in [1, 5]
//   - every active dim[i] > 0
//   - valid DType
//   - 64-bit max_elem and byte_span fit in size_t without wraparound
// Allows total elements after the last dimension to exceed UINT32_MAX as long
// as every actual hardware stride fits in uint32_t and total byte span fits in size_t.
inline size_t validate_tpc_tensor_desc(const TensorDesc& td) {
  if (td.ndims == 0u || td.ndims > 5u) {
    throw std::invalid_argument("TensorDesc: ndims must be in [1, 5]");
  }
  const size_t elem_bytes = dtype_size(td.dtype);
  uint64_t max_elem = 0u;
  for (uint32_t i = 0u; i < td.ndims; ++i) {
    if (td.dims[i] == 0u) {
      throw std::invalid_argument("TensorDesc: dimension size must be > 0");
    }
    const uint64_t extent =
        static_cast<uint64_t>(td.dims[i] - 1u) * static_cast<uint64_t>(td.strides[i]);
    if (max_elem > std::numeric_limits<uint64_t>::max() - extent) {
      throw std::invalid_argument("TensorDesc: element index span overflows uint64");
    }
    max_elem += extent;
  }
  if (max_elem == std::numeric_limits<uint64_t>::max()) {
    throw std::invalid_argument("TensorDesc: element count overflows uint64");
  }
  const uint64_t span_elems = max_elem + 1ull;
  const uint64_t max_bytes = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (span_elems > max_bytes / static_cast<uint64_t>(elem_bytes)) {
    throw std::invalid_argument("TensorDesc: byte_span overflows size_t");
  }
  return static_cast<size_t>(span_elems * static_cast<uint64_t>(elem_bytes));
}

// Construct a validated contiguous row-major TensorDesc (dims[0] fastest).
// Computes strides in uint64_t and verifies each actual hardware stride <= UINT32_MAX
// before narrowing into td.strides[i]. The cumulative element count after the final
// dimension is permitted to exceed UINT32_MAX provided byte_span fits in size_t.
inline TensorDesc make_contiguous_tensor_desc(
    AddrRef addr, DType dt, Access access,
    std::initializer_list<uint32_t> shape) {
  if (shape.size() == 0u || shape.size() > 5u) {
    throw std::invalid_argument("TensorDesc rank must be in [1, 5]");
  }
  TensorDesc td{};
  td.addr = addr;
  td.dtype = dt;
  td.access = access;
  td.ndims = static_cast<uint32_t>(shape.size());

  uint64_t stride64 = 1ull;
  size_t i = 0u;
  const size_t nd = shape.size();
  for (uint32_t d : shape) {
    if (d == 0u) {
      throw std::invalid_argument("TensorDesc: dimension size must be > 0");
    }
    if (stride64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument(
          "TensorDesc::contiguous: hardware stride overflows 32-bit TPC register");
    }
    td.dims[i] = d;
    td.strides[i] = static_cast<uint32_t>(stride64);
    if (i + 1u < nd) {
      if (stride64 > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)) {
        throw std::invalid_argument(
            "TensorDesc::contiguous: stride product overflows uint64");
      }
      stride64 *= static_cast<uint64_t>(d);
    }
    ++i;
  }
  (void)validate_tpc_tensor_desc(td);
  return td;
}

// Construct a validated strided TensorDesc (dims[0] fastest, strides in elements).
inline TensorDesc make_strided_tensor_desc(
    AddrRef addr, DType dt, Access access,
    std::initializer_list<uint32_t> shape,
    std::initializer_list<uint32_t> strides) {
  if (shape.size() == 0u || shape.size() > 5u) {
    throw std::invalid_argument("TensorDesc::strided: rank must be in [1, 5]");
  }
  if (strides.size() != shape.size()) {
    throw std::invalid_argument("TensorDesc::strided: strides rank must match shape rank");
  }
  TensorDesc td{};
  td.addr = addr;
  td.dtype = dt;
  td.access = access;
  td.ndims = static_cast<uint32_t>(shape.size());

  size_t i = 0u;
  auto sit = strides.begin();
  for (uint32_t d : shape) {
    if (d == 0u) {
      throw std::invalid_argument("TensorDesc::strided: dimension size must be > 0");
    }
    td.dims[i] = d;
    td.strides[i] = *sit;
    ++i;
    ++sit;
  }
  (void)validate_tpc_tensor_desc(td);
  return td;
}

}  // namespace gaudirt::detail
