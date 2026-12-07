// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/mme_desc.hpp"

#include <algorithm>
#include <stdexcept>

namespace gaudirt {

namespace {

// Gaudi2 MME hardware dataType encoding (HEADER bits [27:24] in, [31:28] out).
uint32_t to_mme_hw_dtype(DType dt) {
  switch (dt) {
    case DType::FP16:    return 8u;
    case DType::BF16:    return 9u;
    case DType::FP32:    return 10u;
    case DType::FP8_143: return 12u;
    case DType::FP8_152: return 13u;
    default:
      throw std::invalid_argument("Unsupported Gaudi2 MME data type");
  }
}

uint32_t dtype_bytes(DType dt) {
  switch (dt) {
    case DType::FP8_143:
    case DType::FP8_152: return 1u;
    case DType::FP16:
    case DType::BF16:    return 2u;
    case DType::FP32:    return 4u;
    default:
      throw std::invalid_argument("Unsupported Gaudi2 MME element size");
  }
}

bool is_fp8(DType dt) {
  return dt == DType::FP8_143 || dt == DType::FP8_152;
}

// Register index inside Gaudi2MmeDesc::words (relative to 0xB008).
constexpr size_t reg_idx(uint16_t reg_off) {
  return static_cast<size_t>((reg_off - Gaudi2MmeDesc::kBaseRegOffset) / 4u);
}

void write_u64(Gaudi2MmeDesc& d, uint16_t reg_off, uint64_t val) {
  const size_t i = reg_idx(reg_off);
  d.words[i] = static_cast<uint32_t>(val & 0xFFFFFFFFull);
  d.words[i + 1] = static_cast<uint32_t>(val >> 32);
}

struct TensorRegs {
  std::array<uint32_t, 5> valid_elements{};
  std::array<uint32_t, 5> loop_stride{};
  std::array<uint32_t, 4> roi_size{};
  std::array<uint32_t, 4> spatial_strides{};
  std::array<uint32_t, 4> start_offset{};
};

void write_tensor(Gaudi2MmeDesc& d, uint16_t base_reg, const TensorRegs& t) {
  size_t i = reg_idx(base_reg);
  for (uint32_t v : t.valid_elements) d.words[i++] = v;
  for (uint32_t v : t.loop_stride)    d.words[i++] = v;
  for (uint32_t v : t.roi_size)       d.words[i++] = v;
  for (uint32_t v : t.spatial_strides) d.words[i++] = v;
  for (uint32_t v : t.start_offset)   d.words[i++] = v;
}

void write_agu_in(Gaudi2MmeDesc& d, uint32_t port, uint32_t slave,
                  const std::array<uint32_t, 5>& off) {
  // AGU_IN0_MASTER starts at 0xB15C; each port has {MASTER, SLAVE} x 5 dwords = 40B.
  const uint16_t reg = static_cast<uint16_t>(0xB15Cu + (port * 2u + slave) * 20u);
  size_t i = reg_idx(reg);
  for (uint32_t v : off) d.words[i++] = v;
}

void write_agu_cout(Gaudi2MmeDesc& d, uint32_t port, uint32_t slave,
                    const std::array<uint32_t, 5>& off) {
  // AGU_COUT0_MASTER starts at 0xB22C; each port has {MASTER, SLAVE} x 5 dwords = 40B.
  const uint16_t reg = static_cast<uint16_t>(0xB22Cu + (port * 2u + slave) * 20u);
  size_t i = reg_idx(reg);
  for (uint32_t v : off) d.words[i++] = v;
}

constexpr uint32_t pack_assoc_dim(uint32_t dim_a, uint32_t dim_b, uint32_t dim_out) {
  return (dim_a & 0x7u) | ((dim_b & 0x7u) << 3) | ((dim_out & 0x7u) << 6);
}

// Build a single MME core (Master+Slave 256x256 systolic pair) descriptor for:
//   - Row strip [0 .. tile_m) starting at addr_a / addr_c (tile_m in [1, 256])
//   - Columns starting at col_base, taking n_tiles steps of col_stride (256 or 512)
//   - If active == false, configures a zero-traffic out-of-bounds pass that still
//     cleanly signals its Virtual SOB to keep MME0 & MME1 in hardware lockstep.
Gaudi2MmeDesc build_single_core_desc(const GemmParams& p,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t tile_m,
                                     uint32_t col_base,
                                     uint32_t col_stride,
                                     uint32_t n_tiles,
                                     bool active) {
  Gaudi2MmeDesc d{};
  const uint32_t K = p.K;
  const uint32_t N = p.N;
  const bool fp8_in = is_fp8(p.dtype_in);
  const uint32_t in_bytes = dtype_bytes(p.dtype_in);

  // Hardware A-SB holds up to 256 rows x 4096 bytes (2048 BF16 or 4096 FP8 elements).
  // When K fits inside A-SB and this core loops over multiple N-tiles, repeat A from SB!
  const uint32_t effective_n_tiles = active ? std::max(1u, n_tiles) : 1u;
  const bool reuse_a_sb = active && (effective_n_tiles > 1u) && (K * in_bytes <= 4096u);

  // Base addresses (0xB008 .. 0xB024)
  write_u64(d, 0xB008u, 0ull);    // COUT1 unused
  write_u64(d, 0xB010u, addr_c);  // COUT0
  write_u64(d, 0xB018u, addr_a);  // A
  write_u64(d, 0xB020u, addr_b);  // B

  // BRAINS (0xB028 .. 0xB02C)
  // Loop 0 = M (size 1), Loop 1 = N (size effective_n_tiles).
  // When reusing A in SB, AguA masks Loop 1 (bit 1 = 0x2) so it fetches A only once.
  const uint32_t agu_a_mask = reuse_a_sb ? 0x02u : 0x00u;
  d.words[reg_idx(0xB028u)] =
      (0xC0u | agu_a_mask) | (0xC0u << 8) | (0xC0u << 16) | (0xC0u << 24);
  uint32_t brains_hi = 0x00C2C0C0u;  // eu=0xC0, ap=0xC0, shuffleA=1, sbACacheEn=1, sbBCacheEn=1
  if (p.relu) brains_hi |= (1u << 27);
  d.words[reg_idx(0xB02Cu)] = brains_hi;

  // HEADER (0xB030 .. 0xB034)
  const uint32_t dt_in = to_mme_hw_dtype(p.dtype_in);
  const uint32_t dt_out = to_mme_hw_dtype(p.dtype_out);
  uint32_t hdr_lo = 0;
  hdr_lo |= 1u;                                // transA = 1 (row-major A[M, K] has K as FCD)
  hdr_lo |= (p.trans_b ? 1u : 0u) << 1;        // transB = 1 for B[N, K], 0 for B[K, N]
  hdr_lo |= (0x11u << 11);                     // aguReadsA = 0x11
  hdr_lo |= (0x0Cu << 16);                     // aguReadsB = 0x0C
  hdr_lo |= (1u << 21);                        // doubleAccums = 1
  hdr_lo |= (1u << 22);                        // storeEn0 = 1
  hdr_lo |= (dt_in << 24);
  hdr_lo |= (dt_out << 28);
  d.words[reg_idx(0xB030u)] = hdr_lo;

  // partialHeightLoopA = bit 0 (Loop 0 = M), partialHeightLoopB = bit 1 (Loop 1 = N)
  d.words[reg_idx(0xB034u)] = (0x01u << 16) | (0x02u << 24);

  // EUS_MASTER / EUS_SLAVE routing (0xB038 .. 0xB03C)
  d.words[reg_idx(0xB038u)] = 0x6F8D807Du;
  d.words[reg_idx(0xB03Cu)] = 0x6B0FC07Du;

  // TENSOR_A (0xB040 .. 0xB094): row-major [tile_m, K]
  const uint32_t a_total = tile_m * K;
  TensorRegs ta{};
  ta.valid_elements = {K, a_total, a_total, a_total, a_total};
  ta.loop_stride    = {0, a_total, a_total, a_total, a_total};
  ta.roi_size       = {K, a_total, a_total, a_total};
  ta.spatial_strides = {4u * K, a_total, a_total, a_total};
  ta.start_offset   = {0, 0, 0, 0};
  write_tensor(d, 0xB040u, ta);

  // TENSOR_B (0xB098 .. 0xB0EC)
  const uint32_t b_total = K * N;
  TensorRegs tb{};
  if (!p.trans_b) {
    // Row-major B[K, N] (FCD = N)
    tb.valid_elements  = {N, b_total, b_total, b_total, b_total};
    tb.loop_stride     = {col_stride, 0, b_total, b_total, b_total};
    tb.roi_size        = {fp8_in ? 128u : 64u, b_total, b_total, b_total};
    tb.spatial_strides = {fp8_in ? (2u * N) : N, b_total, b_total, b_total};
  } else {
    // Row-major B^T[N, K] (FCD = K)
    tb.valid_elements  = {K, b_total, b_total, b_total, b_total};
    tb.loop_stride     = {0, col_stride * K, b_total, b_total, b_total};
    tb.roi_size        = {K, b_total, b_total, b_total};
    tb.spatial_strides = {K, b_total, b_total, b_total};
  }
  tb.start_offset = {0, 0, 0, 0};
  write_tensor(d, 0xB098u, tb);

  // TENSOR_COUT (0xB0F0 .. 0xB144): row-major C[tile_m, N]
  const uint32_t c_total = tile_m * N;
  TensorRegs tc{};
  tc.valid_elements  = {N, c_total, c_total, c_total, c_total};
  tc.loop_stride     = {col_stride, c_total, c_total, c_total, c_total};
  tc.roi_size        = {256u, c_total, c_total, c_total};
  tc.spatial_strides = {2u * N, c_total, c_total, c_total};
  tc.start_offset    = {0, 0, 0, 0};
  write_tensor(d, 0xB0F0u, tc);

  // ARCH_SYNC_OBJ (0xB148 .. 0xB158)
  // Master waits for Slave hardware fence, then emits 1 SOB signal on all loops done.
  // ARC FW overwrites ADDR0/VAL0/ADDR1/VAL1 on WD_FENCE_AND_EXE with Virtual SOB info.
  d.words[reg_idx(0xB148u)] = 0x0001BF7Fu;
  d.words[reg_idx(0xB14Cu)] = 0u;
  d.words[reg_idx(0xB150u)] = 0x80000001u;
  d.words[reg_idx(0xB154u)] = 0u;
  d.words[reg_idx(0xB158u)] = 0x80000001u;

  // Out-of-bounds dim2 offset for inactive core (zero memory traffic, still signals SOB)
  const uint32_t oob_a = active ? 0u : a_total;
  const uint32_t oob_b = active ? 0u : b_total;
  const uint32_t oob_c = active ? 0u : c_total;

  // AGU_IN ports (0xB15C .. 0xB220):
  // A uses ports 0 (Master=row 0, Slave=row 1) and 4 (Master=row 2, Slave=row 3), stride 4*K.
  write_agu_in(d, 0, 0, {0, 0,      oob_a, 0, 0});
  write_agu_in(d, 0, 1, {0, 1u * K, oob_a, 0, 0});
  write_agu_in(d, 1, 0, {0, 0,      0,     0, 0});
  write_agu_in(d, 1, 1, {0, 0,      0,     0, 0});
  write_agu_in(d, 4, 0, {0, 2u * K, oob_a, 0, 0});
  write_agu_in(d, 4, 1, {0, 3u * K, oob_a, 0, 0});

  // B uses ports 2 and 3 (Master & Slave = 4 ports covering 256 output columns).
  if (!p.trans_b) {
    if (!fp8_in) {
      // BF16/FP16/FP32 AB: 4 x 64-col slices
      write_agu_in(d, 2, 0, {col_base + 0u,   0, oob_b, 0, 0});
      write_agu_in(d, 3, 0, {col_base + 64u,  0, oob_b, 0, 0});
      write_agu_in(d, 2, 1, {col_base + 128u, 0, oob_b, 0, 0});
      write_agu_in(d, 3, 1, {col_base + 192u, 0, oob_b, 0, 0});
    } else {
      // FP8 AB: 2 x 128-col slices x even/odd K rows
      write_agu_in(d, 2, 0, {col_base + 0u,   0, oob_b, 0, 0});
      write_agu_in(d, 3, 0, {col_base + 0u,   N, oob_b, 0, 0});
      write_agu_in(d, 2, 1, {col_base + 128u, 0, oob_b, 0, 0});
      write_agu_in(d, 3, 1, {col_base + 128u, N, oob_b, 0, 0});
    }
  } else {
    // ABT (both BF16 & FP8): 4 x 64 contiguous rows of B^T[N, K]
    write_agu_in(d, 2, 0, {0, (col_base + 0u)   * K, oob_b, 0, 0});
    write_agu_in(d, 3, 0, {0, (col_base + 64u)  * K, oob_b, 0, 0});
    write_agu_in(d, 2, 1, {0, (col_base + 128u) * K, oob_b, 0, 0});
    write_agu_in(d, 3, 1, {0, (col_base + 192u) * K, oob_b, 0, 0});
  }

  // ARCH_A_SS / ARCH_B_SS (0xB224 .. 0xB228)
  d.words[reg_idx(0xB224u)] = ((tile_m + 3u) / 4u) - 1u;
  if (p.trans_b) {
    d.words[reg_idx(0xB228u)] = 63u;  // 64 rows per B-port x 4 ports = 256 cols
  } else if (fp8_in) {
    d.words[reg_idx(0xB228u)] = (K / 2u) - 1u;
  } else {
    d.words[reg_idx(0xB228u)] = K - 1u;
  }

  // AGU_COUT ports (0xB22C .. 0xB278): Master=even rows, Slave=odd rows; port0=cols 0..127, port1=128..255
  write_agu_cout(d, 0, 0, {col_base + 0u,   0, oob_c, 0, 0});
  write_agu_cout(d, 0, 1, {col_base + 0u,   N, oob_c, 0, 0});
  write_agu_cout(d, 1, 0, {col_base + 128u, 0, oob_c, 0, 0});
  write_agu_cout(d, 1, 1, {col_base + 128u, N, oob_c, 0, 0});

  // ARCH_COUT_SS (0xB27C)
  d.words[reg_idx(0xB27Cu)] = ((tile_m + 1u) / 2u) - 1u;

  // CONV (0xB280 .. 0xB288)
  // Loop 0 (dim 0): M (size 1); Loop 1 (dim 1): N (size effective_n_tiles)
  d.words[reg_idx(0xB280u)] = ((effective_n_tiles - 1u) & 0xFFu) << 8;
  const uint32_t assoc0 = pack_assoc_dim(1u, 5u, 1u);
  const uint32_t assoc1 = pack_assoc_dim(5u, p.trans_b ? 1u : 0u, 0u);
  const uint32_t assoc2 = pack_assoc_dim(5u, 5u, 2u);
  const uint32_t assoc3 = pack_assoc_dim(5u, 5u, 3u);
  d.words[reg_idx(0xB284u)] = assoc0 | (assoc1 << 16);
  d.words[reg_idx(0xB288u)] = assoc2 | (assoc3 << 16);

  // OUTER_LOOP (0xB28C)
  d.words[reg_idx(0xB28Cu)] = pack_assoc_dim(5u, 5u, 4u);

  // NUM_ITERATIONS_MINUS_1 (0xB290) = 0

  // SB_REPEAT (0xB294)
  d.words[reg_idx(0xB294u)] = reuse_a_sb ? ((effective_n_tiles - 1u) & 0xFFu) : 0u;

  // FP8_BIAS (0xB298)
  uint32_t fp8_bias_reg = 0;
  if (fp8_in) {
    const uint8_t ba = (p.dtype_in == DType::FP8_152) ? 15u : (p.fp8_bias_a & 0xFu);
    const uint8_t bb = (p.dtype_in == DType::FP8_152) ? 15u : (p.fp8_bias_b & 0xFu);
    fp8_bias_reg |= static_cast<uint32_t>(ba);
    fp8_bias_reg |= static_cast<uint32_t>(bb) << 4;
  }
  if (is_fp8(p.dtype_out)) {
    const uint8_t bo = (p.dtype_out == DType::FP8_152) ? 15u : (p.fp8_bias_out & 0x1Fu);
    fp8_bias_reg |= static_cast<uint32_t>(bo) << 8;
  }
  d.words[reg_idx(0xB298u)] = fp8_bias_reg;

  // RATE_LIMITER (0xB29C): aguA=4, aguB=4, aguOut=4, eu=0
  d.words[reg_idx(0xB29Cu)] = 0x00040404u;

  return d;
}

}  // namespace

std::vector<MmeActivationPair> build_gemm_activations(const GemmParams& p) {
  if (p.M == 0 || p.N == 0 || p.K == 0) {
    throw std::invalid_argument("GEMM dimensions M, N, K must be > 0");
  }
  if (p.addr_a == 0 || p.addr_b == 0 || p.addr_c == 0) {
    throw std::invalid_argument("GEMM tensor addresses must be non-zero");
  }
  // Hardware common-dim alignment: 8 for BF16/FP16, 16 for FP8, 2 for FP32.
  const uint32_t k_align = is_fp8(p.dtype_in) ? 16u
                         : (dtype_bytes(p.dtype_in) == 2u ? 8u : 2u);
  if (p.K % k_align != 0) {
    throw std::invalid_argument("GEMM K must be aligned to hardware CD granularity");
  }

  const uint32_t in_bytes = dtype_bytes(p.dtype_in);
  const uint32_t out_bytes = dtype_bytes(p.dtype_out);
  const uint32_t total_n_tiles = (p.N + 255u) / 256u;

  std::vector<MmeActivationPair> acts;

  // Case 1: N <= 256 (single 256-col tile). Pair consecutive 256-row strips across MME0 & MME1!
  if (total_n_tiles == 1u) {
    for (uint32_t m0 = 0; m0 < p.M; m0 += 512u) {
      const uint32_t tm0 = std::min(256u, p.M - m0);
      const uint64_t a0 = p.addr_a + static_cast<uint64_t>(m0) * p.K * in_bytes;
      const uint64_t c0 = p.addr_c + static_cast<uint64_t>(m0) * p.N * out_bytes;

      MmeActivationPair pair{};
      pair.mme[0] = build_single_core_desc(p, a0, p.addr_b, c0, tm0, 0u, 256u, 1u, true);

      const uint32_t m1 = m0 + 256u;
      if (m1 < p.M) {
        const uint32_t tm1 = std::min(256u, p.M - m1);
        const uint64_t a1 = p.addr_a + static_cast<uint64_t>(m1) * p.K * in_bytes;
        const uint64_t c1 = p.addr_c + static_cast<uint64_t>(m1) * p.N * out_bytes;
        pair.mme[1] = build_single_core_desc(p, a1, p.addr_b, c1, tm1, 0u, 256u, 1u, true);
      } else {
        pair.mme[1] = build_single_core_desc(p, a0, p.addr_b, c0, tm0, 0u, 256u, 1u, false);
      }
      acts.push_back(pair);
    }
    return acts;
  }

  // Case 2: N > 256. Interleave N-tiles (even tiles -> MME0, odd tiles -> MME1, stride 512),
  // chunked to <= 256 N-tiles per core per activation (8-bit kernelSizeMinus1 hardware limit).
  constexpr uint32_t kMaxNTilesPerCore = 256u;
  for (uint32_t m0 = 0; m0 < p.M; m0 += 256u) {
    const uint32_t tm = std::min(256u, p.M - m0);
    const uint64_t a_strip = p.addr_a + static_cast<uint64_t>(m0) * p.K * in_bytes;
    const uint64_t c_strip = p.addr_c + static_cast<uint64_t>(m0) * p.N * out_bytes;

    for (uint32_t n_tile_base = 0; n_tile_base < total_n_tiles;
         n_tile_base += 2u * kMaxNTilesPerCore) {
      const uint32_t rem_tiles =
          std::min(2u * kMaxNTilesPerCore, total_n_tiles - n_tile_base);
      const uint32_t n0 = (rem_tiles + 1u) / 2u;
      const uint32_t n1 = rem_tiles / 2u;
      const uint32_t col0 = n_tile_base * 256u;
      const uint32_t col1 = (n_tile_base + 1u) * 256u;

      MmeActivationPair pair{};
      pair.mme[0] = build_single_core_desc(
          p, a_strip, p.addr_b, c_strip, tm, col0, 512u, n0, n0 > 0u);
      pair.mme[1] = build_single_core_desc(
          p, a_strip, p.addr_b, c_strip, tm, col1, 512u, n1, n1 > 0u);
      acts.push_back(pair);
    }
  }
  return acts;
}

}  // namespace gaudirt
