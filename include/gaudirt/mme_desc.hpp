// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "gaudirt/types.hpp"

namespace gaudirt {

// Gaudi2 MME native systolic array geometries (per MME core; 2 MME cores per card).
enum class MmeGeometry : uint8_t {
  Auto   = 0,  // Optimal analytical selection from (M, N, K, batch, dtype)
  G_4w1h = 1,  // 128 x 512 per core (128 x 1024 dual-MME) — LLM decode / small M
  G_2w2h = 2,  // 256 x 256 per core (256 x 512 / 512 x 256 dual-MME) — balanced
  G_1w4h = 3,  // 512 x 128 per core (1024 x 128 dual-MME) — tall M / narrow N
};

inline const char* mme_geometry_name(MmeGeometry g) noexcept {
  switch (g) {
    case MmeGeometry::Auto:   return "Auto";
    case MmeGeometry::G_4w1h: return "4w1h";
    case MmeGeometry::G_2w2h: return "2w2h";
    case MmeGeometry::G_1w4h: return "1w4h";
  }
  return "Unknown";
}

// Bare-metal Gaudi2 MME GEMM / 3D Batched GEMM specification targeting HBM or
// explicit 48 MiB on-chip SRAM.
//   trans_b == false: C[b, M, N] = A[b, M, K] @ B[b, K, N]
//   trans_b == true:  C[b, M, N] = A[b, M, K] @ B^T[b, N, K]  (row-major B[b, N, K])
// When accumulate == true, performs hardware AXI RMW accumulation: C += A @ B
// (supported for BF16, FP16, FP32, and FP8_152 outputs).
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
  bool accumulate = false;

  // Native 3D Batched GEMM via hardware OUTER_LOOP (batch == 1 is standard 2D GEMM).
  // Batch strides are in ELEMENTS:
  //   < 0 : contiguous default (M*K for A, K*N for B, M*N for C)
  //  == 0 : broadcast across batches (valid for A or B; disallowed for C when batch > 1)
  //   > 0 : explicit strided batch layout
  uint32_t batch = 1;
  int64_t stride_a = -1;
  int64_t stride_b = -1;
  int64_t stride_c = -1;

  MmeGeometry geometry = MmeGeometry::Auto;

  // Gaudi2 IEEE FP8 exponent biases (ignored for BF16/FP16/FP32).
  // E4M3 (FP8_143) supports {3, 7, 11, 15} (default 7); E5M2 (FP8_152) uses 15.
  uint8_t fp8_bias_a = 7;
  uint8_t fp8_bias_b = 7;
  uint8_t fp8_bias_out = 7;
};

// Pure-host analytical geometry selector (resolves MmeGeometry::Auto to a concrete
// hardware geometry G_4w1h / G_2w2h / G_1w4h; explicit choices pass through unchanged).
MmeGeometry select_mme_geometry(const GemmParams& params);

// Exact count of hardware MME activation pairs generated for `params` (single source
// of truth shared by Graph SOB budgeting and L2 capture pre-flight checks).
size_t count_gemm_activations(const GemmParams& params);

}  // namespace gaudirt
