// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace gaudirt {

enum class DType : uint8_t {
  INT8 = 0,
  INT16 = 1,
  INT32 = 2,
  UINT8 = 3,
  UINT16 = 4,
  UINT32 = 5,
  BF16 = 6,
  FP32 = 7,
  FP16 = 8,
  FP8_143 = 10,  // Gaudi2 IEEE E4M3 (default bias 7)
  FP8_152 = 11,  // Gaudi2 IEEE E5M2 (bias 15)
};

// Hardware Gaudi2 MME descriptor register block (0xB008 .. 0xB2DC inclusive = 182 DWORDs).
// Written directly to MME QMAN via a single PACKET_WREG_BULK (91 QWORDs, swtc=1, mb=1).
struct alignas(8) Gaudi2MmeDesc {
  static constexpr uint16_t kBaseRegOffset = 0xB008u;
  static constexpr size_t kNumDwords = 182;
  static constexpr size_t kNumQwords = 91;

  std::array<uint32_t, kNumDwords> words{};
};
static_assert(sizeof(Gaudi2MmeDesc) == 728, "Gaudi2MmeDesc must be 182 DWORDs (728B)");

// Pair of hardware descriptors for one MME activation across both Gaudi2 MME units:
// mme[0] = DCORE0+DCORE1 (cpu_index 0), mme[1] = DCORE2+DCORE3 (cpu_index 1).
struct MmeActivationPair {
  Gaudi2MmeDesc mme[2];
};

// Bare-metal GEMM specification targeting HBM or explicit 48 MiB on-chip SRAM.
//   trans_b == false: C[M, N] = A[M, K] @ B[K, N]
//   trans_b == true:  C[M, N] = A[M, K] @ B^T[N, K]   (row-major B[N, K])
struct GemmParams {
  uint64_t addr_a = 0;
  uint64_t addr_b = 0;
  uint64_t addr_c = 0;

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

// Compile a GEMM directly into Gaudi2 MME hardware descriptor pairs (zero Synapse/SynapseMme).
// Uses both MME Master+Slave pairs (432 TFLOPS BF16 / 865 TFLOPS FP8) with hardware A-SB reuse
// whenever K fits the on-chip MME scratchpad buffer.
std::vector<MmeActivationPair> build_gemm_activations(const GemmParams& params);

}  // namespace gaudirt
