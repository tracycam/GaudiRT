// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "gaudirt/types.hpp"

namespace gaudirt {

// Bare-metal Gaudi2 MME GEMM specification targeting HBM or explicit 48 MiB on-chip SRAM.
//   trans_b == false: C[M, N] = A[M, K] @ B[K, N]
//   trans_b == true:  C[M, N] = A[M, K] @ B^T[N, K]   (row-major B[N, K])
// Operands and output accept fixed addresses, SramSlice, or hot-patchable AddrRef.
struct GemmParams {
  AddrRef addr_a{};
  AddrRef addr_b{};
  AddrRef addr_c{};

  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t K = 0;

  DType dtype_in = DType::BF16;
  DType dtype_out = DType::BF16;
  bool trans_b = false;
  bool relu = false;

  // Gaudi2 IEEE FP8 exponent biases (ignored for BF16/FP16/FP32).
  // E4M3 (FP8_143) supports {3, 7, 11, 15} (default 7); E5M2 (FP8_152) uses 15.
  uint8_t fp8_bias_a = 7;
  uint8_t fp8_bias_b = 7;
  uint8_t fp8_bias_out = 7;
};

}  // namespace gaudirt
