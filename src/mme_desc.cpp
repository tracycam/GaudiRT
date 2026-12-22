// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/mme_desc.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "hw/mme_regs.hpp"
#include "mme_internal.hpp"

namespace gaudirt {

namespace {

using namespace hw;

// Gaudi2 MME Scratchpad Buffer capacity is 2,768 cachelines (0xAD0 * 128 B).
// Use 2,560 CLs per SB for comfortable headroom and 240 max SB repeat steps.
constexpr uint32_t kSbMaxCachelines = 2560u;
constexpr uint32_t kSbMaxRepeatSteps = 240u;
constexpr uint32_t kCachelineBytes = 128u;
constexpr uint32_t kMaxConvLoopSteps = 256u;
constexpr uint32_t kMaxOuterLoopBatches = 256u;
constexpr uint32_t kEuAccumBanks = 4u;  // double_accums=1 => 4 full-size EU FP32 accumulator banks

uint32_t mme_dtype_bytes(DType dt) {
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

void validate_mme_input_dtype(DType dt) {
  switch (dt) {
    case DType::BF16:
    case DType::FP16:
    case DType::FP8_143:
    case DType::FP8_152:
      return;
    default:
      throw std::invalid_argument(
          "Gaudi2 MME GEMM supports BF16, FP16, FP8_143, and FP8_152 inputs "
          "(FP32 input is not supported; FP32 output remains supported)");
  }
}

bool is_fp8(DType dt) {
  return dt == DType::FP8_143 || dt == DType::FP8_152;
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

uint64_t div_ceil_u64(uint64_t a, uint64_t b) {
  return (a == 0ull) ? 0ull : (1ull + (a - 1ull) / b);
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* field_name) {
  if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME layout 64-bit overflow in ") + field_name);
  }
  return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* field_name) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME layout 64-bit overflow in ") + field_name);
  }
  return a + b;
}

uint64_t matrix_span_elems(uint32_t rows, uint32_t fcd, uint32_t ld,
                           const char* field_name) {
  const uint64_t row_off =
      checked_mul_u64(static_cast<uint64_t>(rows - 1u), ld, field_name);
  return checked_add_u64(row_off, fcd, field_name);
}

uint32_t checked_u32(uint64_t val, const char* field_name) {
  if (val > UINT32_MAX) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME descriptor 32-bit field overflow in ") +
        field_name + " (value=" + std::to_string(val) + ")");
  }
  return static_cast<uint32_t>(val);
}

// Table-driven hardware description of Gaudi2's 3 native systolic geometries.
struct GeometrySpec {
  MmeGeometry kind;
  uint32_t tile_m;
  uint32_t tile_n;

  uint32_t a_sb_count;
  uint8_t a_sbs[4];
  uint8_t agu_reads_a;

  uint32_t b_sb_count;
  uint8_t b_sbs[4];
  uint8_t agu_reads_b;

  bool hx2;
  uint32_t eus_master;
  uint32_t eus_slave;

  // Output AGU layout across 2 COUT ports x {master, slave}:
  //   4w1h: 4 FCD x 1 spatial (master: cols 0,128; slave: cols 256,384)
  //   2w2h: 2 FCD x 2 spatial (master: (0,0),(128,0); slave: (0,N),(128,N))
  //   1w4h: 1 FCD x 4 spatial (master: (0,0),(0,2N); slave: (0,N),(0,3N))
  uint32_t cout_roi_fcd;
  uint32_t cout_spatial_stride_rows;
};

constexpr GeometrySpec kGeoSpecs[3] = {
    // 4w1h: 128 x 512 per core (A: 1 SB shared, B: 4 SBs local)
    {
        MmeGeometry::G_4w1h,
        128u, 512u,
        1u, {0, 0, 0, 0}, 0x01u,
        4u, {2, 3, 4, 1}, 0x1Eu,
        false, kEuCtrl4w1hMaster, kEuCtrl4w1hSlave,
        256u, 1u,
    },
    // 2w2h: 256 x 256 per core (A: 2 SBs local, B: 2 SBs shared)
    {
        MmeGeometry::G_2w2h,
        256u, 256u,
        2u, {0, 4, 0, 0}, 0x11u,
        2u, {2, 3, 0, 0}, 0x0Cu,
        false, kEuCtrl2w2hMaster, kEuCtrl2w2hSlave,
        256u, 2u,
    },
    // 1w4h: 512 x 128 per core (A: 4 SBs local, B: 1 SB shared, hx2=1)
    {
        MmeGeometry::G_1w4h,
        512u, 128u,
        4u, {2, 4, 3, 1}, 0x1Eu,
        1u, {0, 0, 0, 0}, 0x01u,
        true, kEuCtrl1w4hMaster, kEuCtrl1w4hSlave,
        128u, 4u,
    },
};

const GeometrySpec& get_geo_spec(MmeGeometry g) {
  switch (g) {
    case MmeGeometry::G_4w1h: return kGeoSpecs[0];
    case MmeGeometry::G_2w2h: return kGeoSpecs[1];
    case MmeGeometry::G_1w4h: return kGeoSpecs[2];
    default:
      throw std::invalid_argument("Expected concrete MmeGeometry");
  }
}

bool is_a_cl_aligned(const GemmParams& p, uint32_t in_bytes,
                     bool a_base_128b_aligned = false) {
  const uint32_t eff_lda = (p.lda == 0u) ? p.K : p.lda;
  if ((static_cast<uint64_t>(eff_lda) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  if (p.batch > 1u && p.stride_a > 0u &&
      (static_cast<uint64_t>(p.stride_a) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  if (p.addr_a.is_patched()) {
    return a_base_128b_aligned;
  }
  return (p.addr_a.addr % kCachelineBytes) == 0ull;
}

uint64_t a_sb_cachelines(const GeometrySpec& geo, const GemmParams& p,
                         uint32_t tile_m_eff, uint32_t k_len, uint32_t in_bytes,
                         bool a_base_128b_aligned = false) {
  const uint64_t rows_per_stream =
      (geo.kind == MmeGeometry::G_1w4h)
          ? div_ceil_u64(std::min(tile_m_eff, 256u), 4ull)
          : div_ceil_u64(tile_m_eff, 2ull * geo.a_sb_count);
  const uint64_t cls_per_row =
      div_ceil_u64(static_cast<uint64_t>(k_len) * in_bytes, kCachelineBytes);
  // Verified on Gaudi2 silicon: if row stride lda*in_bytes or base addr_a is not
  // 128B-aligned, every 128B AGU fetch straddles 2 CLs and doubles SB occupancy
  // (deadlocking above 2768 CLs on ReuseA, e.g. M=256, K=1424/4304 BF16).
  const uint64_t cl_mult = is_a_cl_aligned(p, in_bytes, a_base_128b_aligned) ? 1ull : 2ull;
  return rows_per_stream * cls_per_row * cl_mult;
}

bool is_b_cl_aligned(const GemmParams& p, uint32_t in_bytes,
                     bool b_base_128b_aligned = false) {
  const uint32_t eff_ldb = (p.ldb == 0u) ? (p.trans_b ? p.K : p.N) : p.ldb;
  if ((static_cast<uint64_t>(eff_ldb) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  if (p.batch > 1u && p.stride_b > 0u &&
      (static_cast<uint64_t>(p.stride_b) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  // When addr_b is hot-patched without a 128B PatchSlot alignment contract,
  // assume conservative 2 CL/row so no set_addr() binding can overflow the SB.
  if (p.addr_b.is_patched()) {
    return b_base_128b_aligned;
  }
  return (p.addr_b.addr % kCachelineBytes) == 0ull;
}

uint64_t b_sb_cachelines(const GeometrySpec& /*geo*/, const GemmParams& p,
                         bool fp8_in, uint32_t k_len, uint32_t in_bytes,
                         bool b_base_128b_aligned = false) {
  const uint64_t cl_mult = is_b_cl_aligned(p, in_bytes, b_base_128b_aligned) ? 1ull : 2ull;
  if (p.trans_b) {
    // Each B SB half holds 64 rows x ceil(k_len * in_bytes / 128) CLs (x2 if
    // row stride ldb*in_bytes or base addr_b is not 128B-aligned).
    return 64ull * div_ceil_u64(static_cast<uint64_t>(k_len) * in_bytes,
                                kCachelineBytes) * cl_mult;
  }
  // For !trans_b, each SB half fetches 128B per step (1 row for BF16/FP16,
  // 2 rows interleaved for FP8). Verified on Gaudi2 silicon: if row stride
  // N*in_bytes or base addr_b is not 128B-aligned, each step straddles 2 CLs
  // and doubles SB occupancy (deadlocking above 2768 CLs when K > 1376 BF16).
  const uint64_t base_cls =
      fp8_in ? div_ceil_u64(k_len, 2ull) : static_cast<uint64_t>(k_len);
  return base_cls * cl_mult;
}

enum class ReuseMode : uint8_t {
  None = 0,
  ReuseA = 1,  // Iterate N tiles (conv.dim[1]), keep A in SB
  ReuseB = 2,  // Iterate M tiles (conv.dim[0]), keep B in SB
};

struct CoreTilePlan {
  uint64_t addr_a = 0;
  uint64_t addr_b = 0;
  uint64_t addr_c = 0;

  uint32_t m_rows = 0;       // Total valid rows covered by this core's activation
  uint32_t m_tile_step = 0;  // Row stride per conv.dim[0] step (= geo.tile_m or 2*geo.tile_m)
  uint32_t m_steps = 1;      // Number of M steps (conv.dim[0])

  uint32_t col_base = 0;     // Starting N column
  uint32_t col_stride = 0;   // Column stride per conv.dim[1] step
  uint32_t n_steps = 1;      // Number of N steps (conv.dim[1])

  uint32_t k_len = 0;        // Active K elements in this activation (<= p.K)

  uint32_t batch_count = 1;
  uint32_t stride_a = 0;     // Elements between batches (0 = broadcast)
  uint32_t stride_b = 0;
  uint32_t stride_c = 0;

  ReuseMode reuse = ReuseMode::None;
  bool accum_en = false;     // Retain EU FP32 accumulators from prior K-chunk
  bool store_en = true;      // Write COUT0 to memory
  uint8_t roll_accum = 0;    // Accumulator bank advance for K-chunking
  bool rmw_add = false;      // AXI RMW C += A @ B (only when store_en == true)
  bool apply_relu = false;   // ReLU activation (only when store_en == true)
  bool active = true;
};

Gaudi2MmeDesc build_core_desc(const GemmParams& p, const GeometrySpec& geo,
                              const GemmResolvedLayout& lay,
                              const CoreTilePlan& plan,
                              bool a_base_128b_aligned = false,
                              bool b_base_128b_aligned = false) {
  MmeDescRegs r{};

  const uint32_t N = p.N;
  const uint32_t eff_lda = lay.eff_lda;
  const uint32_t eff_ldb = lay.eff_ldb;
  const uint32_t eff_ldc = lay.eff_ldc;
  const uint32_t k_len = plan.k_len;
  const bool fp8_in = is_fp8(p.dtype_in);
  const uint32_t in_bytes = lay.in_bytes;

  const uint32_t eff_m_steps = plan.active ? std::max(1u, plan.m_steps) : 1u;
  const uint32_t eff_n_steps = plan.active ? std::max(1u, plan.n_steps) : 1u;
  const uint32_t eff_batches = plan.active ? std::max(1u, plan.batch_count) : 1u;
  const uint32_t eff_m_rows =
      plan.active ? plan.m_rows : std::min(std::max(1u, plan.m_rows), geo.tile_m);

  const uint32_t single_m = std::min(geo.tile_m, eff_m_rows);
  const bool do_reuse_a = plan.active && (plan.reuse == ReuseMode::ReuseA) &&
                          (eff_n_steps > 1u) && (eff_n_steps <= kSbMaxRepeatSteps) &&
                          (a_sb_cachelines(geo, p, single_m, k_len, in_bytes,
                                           a_base_128b_aligned) <= kSbMaxCachelines);
  const bool do_reuse_b = plan.active && (plan.reuse == ReuseMode::ReuseB) &&
                          (eff_m_steps > 1u) && (eff_m_steps <= kSbMaxRepeatSteps) &&
                          (b_sb_cachelines(geo, p, fp8_in, k_len, in_bytes,
                                           b_base_128b_aligned) <= kSbMaxCachelines);

  // For trans_b (row-major B[N, K] with row stride eff_ldb), shift base_addr.b
  // to col_base so each tiled activation only spans its own N-strip rows in
  // 32-bit tensor fields.
  const uint64_t b_strip_byte_off =
      (plan.active && p.trans_b)
          ? (static_cast<uint64_t>(plan.col_base) * eff_ldb * in_bytes)
          : 0ull;

  // 1. Base addresses (0xB008 .. 0xB024)
  r.base_addr.cout1 = 0ull;
  r.base_addr.cout0 = plan.addr_c;
  r.base_addr.a     = plan.addr_a;
  r.base_addr.b     = plan.addr_b + b_strip_byte_off;

  // 2. Brains control (0xB028 .. 0xB02C)
  auto make_brain = [](uint8_t loop_mask, bool en = true) {
    MmeBrainUnit u{};
    u.loop_mask = loop_mask & 0x3Fu;
    u.master_en = en ? 1u : 0u;
    u.slave_en  = en ? 1u : 0u;
    return u;
  };
  r.brains.agu_a    = make_brain(do_reuse_a ? kLoopConv1 : kLoopNone);
  r.brains.agu_b    = make_brain(do_reuse_b ? kLoopConv0 : kLoopNone);
  r.brains.agu_out0 = make_brain(kLoopNone);
  r.brains.agu_out1 = make_brain(kLoopNone);
  r.brains.eu       = make_brain(kLoopNone);
  r.brains.ap       = make_brain(kLoopNone);
  r.brains.shuffle_a     = 1u;  // Matches verified Gaudi2 0x00C2C0C0 (bits 17:16 = 0b01)
  r.brains.sb_a_cache_en = 1u;
  r.brains.sb_b_cache_en = 1u;
  r.brains.relu_en       = (plan.apply_relu && plan.store_en) ? 1u : 0u;

  // 3. Header (0xB030 .. 0xB034)
  r.header.trans_a       = 1u;
  r.header.trans_b       = p.trans_b ? 1u : 0u;
  r.header.accum_en      = plan.accum_en ? 1u : 0u;
  r.header.roll_accum    = plan.roll_accum & 0x7u;
  r.header.agu_reads_a   = geo.agu_reads_a;
  r.header.agu_reads_b   = geo.agu_reads_b;
  r.header.double_accums = 1u;  // 4 full-size EU FP32 accumulator banks (standard GEMM)
  r.header.store_en0     = plan.store_en ? 1u : 0u;
  r.header.store_en1     = 0u;
  r.header.data_type_in  = static_cast<uint32_t>(to_mme_hw_dtype(p.dtype_in));
  r.header.data_type_out = static_cast<uint32_t>(to_mme_hw_dtype(p.dtype_out));
  r.header.hx2           = geo.hx2 ? 1u : 0u;
  r.header.partial_height_loop_a = kLoopConv0;
  r.header.partial_height_loop_b = kLoopConv1;

  // 4. Crossbar routing control (0xB038 .. 0xB03C)
  r.ctrl.eus[0].raw = geo.eus_master;
  r.ctrl.eus[1].raw = geo.eus_slave;

  // 5. Tensor A descriptor (0xB040 .. 0xB094): row-major A[batch, M, K] (row stride eff_lda)
  const uint32_t a_mat_elems = checked_u32(
      matrix_span_elems(eff_m_rows, k_len, eff_lda, "tensor_a.valid_elements[1]"),
      "tensor_a.valid_elements[1]");
  const uint32_t a_batch_total = checked_u32(
      (eff_batches > 1u && plan.stride_a > 0u)
          ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_a + a_mat_elems)
          : static_cast<uint64_t>(a_mat_elems),
      "tensor_a.valid_elements[2]");
  const uint32_t a_streams = 2u * geo.a_sb_count;
  // 1w4h (hx2=1) splits 512 rows into two 256-row halves (SB{2,4}=rows 0..255,
  // SB{3,1}=rows 256..511), each 4-way interleaved with spatial stride 4*eff_lda.
  const uint32_t a_spatial_stride_rows =
      (geo.kind == MmeGeometry::G_1w4h) ? 4u : a_streams;
  r.tensor_a.valid_elements[0] = k_len;
  r.tensor_a.valid_elements[1] = a_mat_elems;
  r.tensor_a.valid_elements[2] = a_batch_total;
  r.tensor_a.valid_elements[3] = a_batch_total;
  r.tensor_a.valid_elements[4] = a_batch_total;
  r.tensor_a.loop_stride[0] = 0u;
  r.tensor_a.loop_stride[1] =
      (eff_m_steps > 1u)
          ? checked_u32(static_cast<uint64_t>(plan.m_tile_step) * eff_lda,
                        "tensor_a.loop_stride[1]")
          : 0u;
  r.tensor_a.loop_stride[2] = plan.stride_a;
  r.tensor_a.loop_stride[3] = a_batch_total;
  r.tensor_a.loop_stride[4] = a_batch_total;
  r.tensor_a.roi_size[0] = k_len;
  r.tensor_a.roi_size[1] = a_mat_elems;
  r.tensor_a.roi_size[2] = a_batch_total;
  r.tensor_a.roi_size[3] = a_batch_total;
  r.tensor_a.spatial_strides[0] = checked_u32(
      static_cast<uint64_t>(a_spatial_stride_rows) * eff_lda,
      "tensor_a.spatial_strides[0]");
  r.tensor_a.spatial_strides[1] = a_mat_elems;
  r.tensor_a.spatial_strides[2] = a_batch_total;
  r.tensor_a.spatial_strides[3] = a_batch_total;

  // 6. Tensor B descriptor (0xB098 .. 0xB0EC) (row stride eff_ldb)
  uint64_t b_mat_elems64 = 0ull;
  if (p.trans_b) {
    const uint64_t max_b_rows =
        static_cast<uint64_t>(eff_n_steps - 1u) * plan.col_stride + geo.tile_n;
    const uint64_t b_rows_avail =
        plan.active ? static_cast<uint64_t>(N - plan.col_base)
                    : static_cast<uint64_t>(N);
    const uint32_t b_rows = static_cast<uint32_t>(std::min(b_rows_avail, max_b_rows));
    b_mat_elems64 = matrix_span_elems(b_rows, k_len, eff_ldb, "tensor_b.valid_elements[1]");
  } else {
    b_mat_elems64 = matrix_span_elems(k_len, N, eff_ldb, "tensor_b.valid_elements[1]");
  }
  const uint32_t b_mat_elems =
      checked_u32(b_mat_elems64, "tensor_b.valid_elements[1]");
  const uint32_t b_batch_total = checked_u32(
      (eff_batches > 1u && plan.stride_b > 0u)
          ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_b + b_mat_elems)
          : static_cast<uint64_t>(b_mat_elems),
      "tensor_b.valid_elements[2]");
  if (!p.trans_b) {
    r.tensor_b.valid_elements[0] = N;
    r.tensor_b.valid_elements[1] = b_mat_elems;
    r.tensor_b.valid_elements[2] = b_batch_total;
    r.tensor_b.valid_elements[3] = b_batch_total;
    r.tensor_b.valid_elements[4] = b_batch_total;
    r.tensor_b.loop_stride[0] = plan.col_stride;
    r.tensor_b.loop_stride[1] = 0u;
    r.tensor_b.loop_stride[2] = plan.stride_b;
    r.tensor_b.loop_stride[3] = b_batch_total;
    r.tensor_b.loop_stride[4] = b_batch_total;
    r.tensor_b.roi_size[0] = fp8_in ? 128u : 64u;
    r.tensor_b.roi_size[1] = b_mat_elems;
    r.tensor_b.roi_size[2] = b_batch_total;
    r.tensor_b.roi_size[3] = b_batch_total;
    r.tensor_b.spatial_strides[0] = checked_u32(
        fp8_in ? (2ull * eff_ldb) : static_cast<uint64_t>(eff_ldb),
        "tensor_b.spatial_strides[0]");
    r.tensor_b.spatial_strides[1] = b_mat_elems;
    r.tensor_b.spatial_strides[2] = b_batch_total;
    r.tensor_b.spatial_strides[3] = b_batch_total;
  } else {
    r.tensor_b.valid_elements[0] = k_len;
    r.tensor_b.valid_elements[1] = b_mat_elems;
    r.tensor_b.valid_elements[2] = b_batch_total;
    r.tensor_b.valid_elements[3] = b_batch_total;
    r.tensor_b.valid_elements[4] = b_batch_total;
    r.tensor_b.loop_stride[0] = 0u;
    r.tensor_b.loop_stride[1] =
        (eff_n_steps > 1u)
            ? checked_u32(static_cast<uint64_t>(plan.col_stride) * eff_ldb,
                          "tensor_b.loop_stride[1]")
            : 0u;
    r.tensor_b.loop_stride[2] = plan.stride_b;
    r.tensor_b.loop_stride[3] = b_batch_total;
    r.tensor_b.loop_stride[4] = b_batch_total;
    r.tensor_b.roi_size[0] = k_len;
    r.tensor_b.roi_size[1] = b_mat_elems;
    r.tensor_b.roi_size[2] = b_batch_total;
    r.tensor_b.roi_size[3] = b_batch_total;
    r.tensor_b.spatial_strides[0] = eff_ldb;
    r.tensor_b.spatial_strides[1] = b_mat_elems;
    r.tensor_b.spatial_strides[2] = b_batch_total;
    r.tensor_b.spatial_strides[3] = b_batch_total;
  }

  // 7. Tensor COUT descriptor (0xB0F0 .. 0xB144) (row stride eff_ldc)
  const uint32_t c_mat_elems = checked_u32(
      matrix_span_elems(eff_m_rows, N, eff_ldc, "tensor_cout.valid_elements[1]"),
      "tensor_cout.valid_elements[1]");
  const uint32_t c_batch_total = checked_u32(
      (eff_batches > 1u && plan.stride_c > 0u)
          ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_c + c_mat_elems)
          : static_cast<uint64_t>(c_mat_elems),
      "tensor_cout.valid_elements[2]");
  r.tensor_cout.valid_elements[0] = N;
  r.tensor_cout.valid_elements[1] = c_mat_elems;
  r.tensor_cout.valid_elements[2] = c_batch_total;
  r.tensor_cout.valid_elements[3] = c_batch_total;
  r.tensor_cout.valid_elements[4] = c_batch_total;
  r.tensor_cout.loop_stride[0] = plan.col_stride;
  r.tensor_cout.loop_stride[1] =
      (eff_m_steps > 1u)
          ? checked_u32(static_cast<uint64_t>(plan.m_tile_step) * eff_ldc,
                        "tensor_cout.loop_stride[1]")
          : 0u;
  r.tensor_cout.loop_stride[2] = plan.stride_c;
  r.tensor_cout.loop_stride[3] = c_batch_total;
  r.tensor_cout.loop_stride[4] = c_batch_total;
  r.tensor_cout.roi_size[0] = geo.cout_roi_fcd;
  r.tensor_cout.roi_size[1] = c_mat_elems;
  r.tensor_cout.roi_size[2] = c_batch_total;
  r.tensor_cout.roi_size[3] = c_batch_total;
  r.tensor_cout.spatial_strides[0] = checked_u32(
      static_cast<uint64_t>(geo.cout_spatial_stride_rows) * eff_ldc,
      "tensor_cout.spatial_strides[0]");
  r.tensor_cout.spatial_strides[1] = c_mat_elems;
  r.tensor_cout.spatial_strides[2] = c_batch_total;
  r.tensor_cout.spatial_strides[3] = c_batch_total;

  // 8. Sync object (0xB148 .. 0xB158): signal color 0 once per activation (outer_loop end).
  // Matches Gaudi2 master-waits-for-slave signaling (ctrl == 0x0001BF7F).
  r.sync_object.signal_mask0 = 0x3Fu;
  r.sync_object.signal_en0 = 1u;
  r.sync_object.signal_mask1 = 0x3Fu;
  r.sync_object.signal_en1 = 0u;
  r.sync_object.master_wait_for_slv = 1u;
  r.sync_object.slave_send_less2m = 1u;
  r.sync_object.slave_signal_en = 0u;
  r.sync_object.so0_addr = 0u;
  r.sync_object.so0_val.value = 1u;
  r.sync_object.so0_val.op = 1u;  // ADD +1
  r.sync_object.so1_addr = 0u;
  r.sync_object.so1_val.value = 1u;
  r.sync_object.so1_val.op = 1u;

  // OOB coordinate on unused dim 3 cleanly masks out an idle core (even across batches).
  const uint32_t oob_a = plan.active ? 0u : a_batch_total;
  const uint32_t oob_b = plan.active ? 0u : b_batch_total;
  const uint32_t oob_c = plan.active ? 0u : c_batch_total;

  // 9. AGU_IN port programming (0xB15C .. 0xB220)
  // Operand A:
  //   - 4w1h / 2w2h: interleaved rows 0 .. a_streams-1 with stride a_streams*K.
  //   - 1w4h (hx2=1): two 256-row halves (SB{2,4} = rows 0..3 + 4t;
  //                   SB{3,1} = rows 256..259 + 4t).
  for (uint32_t s = 0; s < a_streams; ++s) {
    const uint8_t sb = geo.a_sbs[s / 2u];
    const uint32_t slave = s % 2u;
    const uint32_t row_off =
        (geo.kind == MmeGeometry::G_1w4h)
            ? ((s < 4u) ? s : (256u + (s - 4u)))
            : s;
    r.agu_in[sb][slave].roi_base_offset[0] = 0u;
    r.agu_in[sb][slave].roi_base_offset[1] = checked_u32(
        static_cast<uint64_t>(row_off) * eff_lda, "agu_in_a.roi_base_offset[1]");
    r.agu_in[sb][slave].roi_base_offset[2] = 0u;
    r.agu_in[sb][slave].roi_base_offset[3] = oob_a;
    r.agu_in[sb][slave].roi_base_offset[4] = 0u;
  }

  // Operand B: mapped onto {b_sbs[i]} x {master, slave}.
  if (!p.trans_b) {
    if (!fp8_in) {
      // BF16 / FP16: 64 contiguous columns per stream; master = first half, slave = second half.
      for (uint32_t slave = 0; slave < 2u; ++slave) {
        for (uint32_t i = 0; i < geo.b_sb_count; ++i) {
          const uint8_t sb = geo.b_sbs[i];
          const uint32_t col = checked_u32(
              static_cast<uint64_t>(plan.col_base) +
                  static_cast<uint64_t>(slave * geo.b_sb_count + i) * 64ull,
              "agu_in_b.roi_base_offset[0]");
          r.agu_in[sb][slave].roi_base_offset[0] = col;
          r.agu_in[sb][slave].roi_base_offset[1] = 0u;
          r.agu_in[sb][slave].roi_base_offset[2] = 0u;
          r.agu_in[sb][slave].roi_base_offset[3] = oob_b;
          r.agu_in[sb][slave].roi_base_offset[4] = 0u;
        }
      }
    } else {
      // FP8: 128 cols per port, 2-row K-interleave (spatial_strides[0] = 2*eff_ldb).
      if (geo.b_sb_count == 1u) {
        // 1w4h: SB0 master reads row 0 (cols 0..127), slave reads row 1 (cols 0..127).
        const uint8_t sb = geo.b_sbs[0];
        r.agu_in[sb][0].roi_base_offset[0] = plan.col_base;
        r.agu_in[sb][0].roi_base_offset[1] = 0u;
        r.agu_in[sb][0].roi_base_offset[3] = oob_b;
        r.agu_in[sb][1].roi_base_offset[0] = plan.col_base;
        r.agu_in[sb][1].roi_base_offset[1] = eff_ldb;
        r.agu_in[sb][1].roi_base_offset[3] = oob_b;
      } else {
        // 2w2h (b_sb_count=2): 1 fcd strip/half x 2 spatial rows
        // 4w1h (b_sb_count=4): 2 fcd strips/half x 2 spatial rows
        const uint32_t fcd_per_half = geo.b_sb_count / 2u;
        for (uint32_t slave = 0; slave < 2u; ++slave) {
          for (uint32_t i = 0; i < geo.b_sb_count; ++i) {
            const uint8_t sb = geo.b_sbs[i];
            const uint32_t fcd_idx = slave * fcd_per_half + (i / 2u);
            const uint32_t row_off = (i % 2u) * eff_ldb;
            r.agu_in[sb][slave].roi_base_offset[0] = checked_u32(
                static_cast<uint64_t>(plan.col_base) +
                    static_cast<uint64_t>(fcd_idx) * 128ull,
                "agu_in_b.roi_base_offset[0]");
            r.agu_in[sb][slave].roi_base_offset[1] = row_off;
            r.agu_in[sb][slave].roi_base_offset[3] = oob_b;
          }
        }
      }
    }
  } else {
    // trans_b == true: row-major B[N, K], base_addr.b already shifted to col_base;
    // each stream reads 64 consecutive rows relative to col_base.
    for (uint32_t slave = 0; slave < 2u; ++slave) {
      for (uint32_t i = 0; i < geo.b_sb_count; ++i) {
        const uint8_t sb = geo.b_sbs[i];
        const uint32_t n_row_rel = (slave * geo.b_sb_count + i) * 64u;
        r.agu_in[sb][slave].roi_base_offset[0] = 0u;
        r.agu_in[sb][slave].roi_base_offset[1] = checked_u32(
            static_cast<uint64_t>(n_row_rel) * eff_ldb,
            "agu_in_b.roi_base_offset[1]");
        r.agu_in[sb][slave].roi_base_offset[3] = oob_b;
      }
    }
  }

  // 10. Spatial sizes A & B (0xB224 .. 0xB228)
  // Note: when M-looping (eff_m_steps > 1), each M-step covers a full geo.tile_m
  // height and valid_elements[1] hardware-clamps the final partial tile cleanly.
  const uint32_t step_m = (eff_m_steps > 1u) ? geo.tile_m : single_m;
  r.spatial_size_a =
      (geo.kind == MmeGeometry::G_1w4h)
          ? (div_ceil_u32(std::min(step_m, 256u), 4u) - 1u)
          : (div_ceil_u32(step_m, a_streams) - 1u);
  if (p.trans_b) {
    r.spatial_size_b = 63u;
  } else if (fp8_in) {
    r.spatial_size_b = (k_len / 2u) - 1u;
  } else {
    r.spatial_size_b = k_len - 1u;
  }

  // 11. AGU_COUT ports (0xB22C .. 0xB278) and spatial_size_cout (0xB27C)
  auto set_cout = [&](uint32_t port, uint32_t slave, uint64_t col_off, uint64_t row_off) {
    r.agu_cout[port][slave].roi_base_offset[0] = checked_u32(
        static_cast<uint64_t>(plan.col_base) + col_off,
        "agu_cout.roi_base_offset[0]");
    r.agu_cout[port][slave].roi_base_offset[1] = checked_u32(
        row_off, "agu_cout.roi_base_offset[1]");
    r.agu_cout[port][slave].roi_base_offset[2] = 0u;
    r.agu_cout[port][slave].roi_base_offset[3] = oob_c;
    r.agu_cout[port][slave].roi_base_offset[4] = 0u;
  };
  switch (geo.kind) {
    case MmeGeometry::G_4w1h:
      // 4 FCD x 1 spatial: master writes cols 0..255, slave writes cols 256..511
      set_cout(0, 0,   0ull, 0ull);
      set_cout(1, 0, 128ull, 0ull);
      set_cout(0, 1, 256ull, 0ull);
      set_cout(1, 1, 384ull, 0ull);
      break;
    case MmeGeometry::G_2w2h:
      // 2 FCD x 2 spatial: master writes even rows, slave writes odd rows
      set_cout(0, 0,   0ull, 0ull);
      set_cout(0, 1,   0ull, static_cast<uint64_t>(eff_ldc));
      set_cout(1, 0, 128ull, 0ull);
      set_cout(1, 1, 128ull, static_cast<uint64_t>(eff_ldc));
      break;
    case MmeGeometry::G_1w4h:
      // 1 FCD x 4 spatial (hx2=1): 4 interleaved rows across {port0,port1} x {master,slave}
      set_cout(0, 0, 0ull, 0ull);
      set_cout(0, 1, 0ull, 1ull * eff_ldc);
      set_cout(1, 0, 0ull, 2ull * eff_ldc);
      set_cout(1, 1, 0ull, 3ull * eff_ldc);
      break;
    default:
      break;
  }
  r.spatial_size_cout = div_ceil_u32(step_m, geo.cout_spatial_stride_rows) - 1u;

  // 12. CONV loops (0xB280 .. 0xB288)
  //   dim[0] = M tile loop (A dim1, B unused, C dim1)
  //   dim[1] = N tile loop (A unused, B dim0/1, C dim0)
  r.conv.kernel_size_minus_1[0] = static_cast<uint8_t>((eff_m_steps - 1u) & 0xFFu);
  r.conv.kernel_size_minus_1[1] = static_cast<uint8_t>((eff_n_steps - 1u) & 0xFFu);
  r.conv.kernel_size_minus_1[2] = 0u;
  r.conv.kernel_size_minus_1[3] = 0u;
  r.conv.associated_dims[0] = make_assoc_dim(1u, kMmeUnusedDim, 1u);
  r.conv.associated_dims[1] = make_assoc_dim(kMmeUnusedDim, p.trans_b ? 1u : 0u, 0u);
  r.conv.associated_dims[2] = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 2u);
  r.conv.associated_dims[3] = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 3u);

  // 13. OUTER_LOOP (0xB28C): native 3D Batched GEMM loop (up to 256 batches/act)
  if (eff_batches > 1u) {
    r.outer_loop.associated_dims = make_assoc_dim(
        plan.stride_a > 0u ? 2u : kMmeUnusedDim,
        plan.stride_b > 0u ? 2u : kMmeUnusedDim,
        2u);
    r.outer_loop.size_minus_1 = static_cast<uint8_t>((eff_batches - 1u) & 0xFFu);
  } else {
    r.outer_loop.associated_dims = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 4u);
    r.outer_loop.size_minus_1 = 0u;
  }

  // 14. SB_REPEAT (0xB294)
  if (do_reuse_a) {
    r.sb_repeat.repeat_a_minus_1 = static_cast<uint8_t>(eff_n_steps - 1u);
    r.sb_repeat.repeat_a_mask = kLoopNone;
  }
  if (do_reuse_b) {
    r.sb_repeat.repeat_b_minus_1 = static_cast<uint8_t>(eff_m_steps - 1u);
    r.sb_repeat.repeat_b_mask = kLoopNone;
  }

  // 15. FP8_BIAS (0xB298)
  if (fp8_in) {
    r.fp8_bias.a = (p.dtype_in == DType::FP8_152) ? 15u : (p.fp8_bias_a & 0xFu);
    r.fp8_bias.b = (p.dtype_in == DType::FP8_152) ? 15u : (p.fp8_bias_b & 0xFu);
  }
  if (is_fp8(p.dtype_out)) {
    r.fp8_bias.out = (p.dtype_out == DType::FP8_152) ? 15u : (p.fp8_bias_out & 0x1Fu);
  }

  // 16. RATE_LIMITER (0xB29C)
  r.rate_limiter.agu_a = 4u;
  r.rate_limiter.agu_b = 4u;
  r.rate_limiter.agu_out = 4u;
  r.rate_limiter.eu = 0u;

  // 17. AXI_USER_DATA (0xB2A0): hardware AXI RMW reduction for C += A @ B
  if (plan.rmw_add && plan.store_en) {
    r.axi_user_data.first = make_reduction_cmd(
        MmeReductionOp::Add, MmeReductionRm::RoundNearestEven,
        to_mme_reduction_dtype(p.dtype_out));
    r.axi_user_data.steady = 0u;
    r.axi_user_data.mask = 0u;
  }

  Gaudi2MmeDesc out{};
  static_assert(sizeof(r) == sizeof(out.words));
  std::memcpy(out.words.data(), &r, sizeof(r));
  return out;
}

uint32_t choose_k_chunk(const GeometrySpec& geo, const GemmParams& p,
                        uint32_t tile_m_eff, ReuseMode reuse,
                        uint32_t k_align,
                        bool a_base_128b_aligned = false,
                        bool b_base_128b_aligned = false) {
  const uint32_t in_bytes = mme_dtype_bytes(p.dtype_in);
  const bool fp8_in = is_fp8(p.dtype_in);

  uint32_t max_k = p.K;
  if (reuse == ReuseMode::ReuseA) {
    const uint32_t rows_per_stream =
        (geo.kind == MmeGeometry::G_1w4h)
            ? div_ceil_u32(std::min(tile_m_eff, 256u), 4u)
            : div_ceil_u32(tile_m_eff, 2u * geo.a_sb_count);
    const uint32_t cl_mult = is_a_cl_aligned(p, in_bytes, a_base_128b_aligned) ? 1u : 2u;
    const uint32_t max_cls_per_row = kSbMaxCachelines / std::max(1u, rows_per_stream * cl_mult);
    max_k = (max_cls_per_row * kCachelineBytes) / in_bytes;
  } else if (reuse == ReuseMode::ReuseB) {
    const uint32_t cl_mult = is_b_cl_aligned(p, in_bytes, b_base_128b_aligned) ? 1u : 2u;
    if (p.trans_b) {
      const uint32_t max_cls_per_row = kSbMaxCachelines / (64u * cl_mult);
      max_k = (max_cls_per_row * kCachelineBytes) / in_bytes;
    } else {
      const uint32_t max_steps = kSbMaxCachelines / cl_mult;
      max_k = fp8_in ? (max_steps * 2u) : max_steps;
    }
  }
  // Align down to 128B CL granularity (and k_align) for clean AXI bursts.
  const uint32_t burst_align = std::max(k_align, kCachelineBytes / in_bytes);
  max_k = (max_k / burst_align) * burst_align;
  if (max_k == 0u) max_k = burst_align;
  return std::min(p.K, max_k);
}

bool should_prefer_b_reuse(uint32_t m_tiles, uint32_t n_tiles,
                           double a_elems, double b_elems) {
  // Exact dual-MME HBM read comparison (accounting for cross-core A replication when n_tiles >= 2):
  //   ReuseB reads: n_tiles * A + B   (disjoint N-tiles across MME0/MME1, zero B replication)
  //   ReuseA reads: 2 * A + m_tiles * B
  // ReuseB reads strictly fewer bytes iff (m_tiles - 1) * B > (n_tiles - 2) * A.
  if (m_tiles <= 1u) return false;
  if (n_tiles <= 2u) return true;
  return static_cast<double>(m_tiles - 1u) * b_elems >
         static_cast<double>(n_tiles - 2u) * a_elems;
}

}  // namespace

MmeGeometry select_mme_geometry_impl(const GemmParams& p,
                                     bool a_base_128b_aligned,
                                     bool b_base_128b_aligned) {
  if (p.geometry != MmeGeometry::Auto) {
    return p.geometry;
  }
  if (p.M == 0 || p.N == 0 || p.K == 0) {
    return MmeGeometry::G_2w2h;
  }
  validate_mme_input_dtype(p.dtype_in);

  const uint32_t in_bytes_u32 = mme_dtype_bytes(p.dtype_in);
  const double in_bytes = static_cast<double>(in_bytes_u32);
  const bool fp8_in = is_fp8(p.dtype_in);
  const double a_elems = static_cast<double>(p.M) * p.K;
  const double b_elems = static_cast<double>(p.K) * p.N;
  const double a_bytes = a_elems * in_bytes;
  const double b_bytes = b_elems * in_bytes;

  // Gaudi2 dual-MME hardware Roofline constants:
  //   - Systolic compute peak: 432 TFLOPS (BF16/FP16) / 865 TFLOPS (FP8)
  //   - Aggregate HBM2E bandwidth: 2.45 TB/s
  //   - Per-SB-port bandwidth across 2 MME cores: ~0.75 TB/s per SB port pair
  //     (4 SB ports saturate full 2.45 TB/s; 2 SB ports ~1.50 TB/s; 1 SB port ~0.75 TB/s).
  constexpr double kHbmPeakBps = 2.45e12;
  constexpr double kSbPortPairBps = 0.75e12;
  constexpr double kStripOverheadS = 1.0e-6;  // ~1 us per distinct SB strip reload
  const double peak_flops = fp8_in ? 865.0e12 : 432.0e12;
  const double tile_flops = 2.0 * 2.0 * 65536.0 * static_cast<double>(p.K);

  MmeGeometry best = MmeGeometry::G_2w2h;
  double best_score = std::numeric_limits<double>::infinity();

  for (const auto& g : kGeoSpecs) {
    const uint32_t m_tiles = div_ceil_u32(p.M, g.tile_m);
    const uint32_t n_tiles = div_ceil_u32(p.N, g.tile_n);
    const uint64_t total_tiles = static_cast<uint64_t>(m_tiles) * n_tiles;
    double dual_slots = static_cast<double>(div_ceil_u64(total_tiles, 2ull));
    bool use_batch_split = false;
    if (p.batch >= 2u && (total_tiles % 2ull == 1ull)) {
      const uint64_t b0_cnt = (static_cast<uint64_t>(p.batch) + 1ull) / 2ull;
      const double bs_slots =
          static_cast<double>(total_tiles * b0_cnt) / static_cast<double>(p.batch);
      if (bs_slots < dual_slots) {
        dual_slots = bs_slots;
        use_batch_split = true;
      }
    }

    // Average fraction of the 2 MME cores active across this schedule:
    //   - Single tile with batch==1: 1/2 = 0.5 (MME1 idle -> only 1 core's SB ports active)
    //   - Single tile with batch>=2 (50/50 batch-split): 1.0 (both MME cores active)
    //   - Even total_tiles: 1.0; odd total_tiles (e.g. 3 tiles): 3/4 = 0.75.
    // On Gaudi2's shared HBW ring, aggregate HBM ceiling stays kHbmPeakBps while
    // per-operand SB port bandwidth scales linearly with active_core_frac.
    const double active_core_frac =
        std::min(1.0, static_cast<double>(total_tiles) / (2.0 * dual_slots));
    const double eff_hbm_bps = kHbmPeakBps;
    const double eff_sb_pair_bps = active_core_frac * kSbPortPairBps;

    // Evaluate the exact reuse schedule build_gemm_activations() will emit.
    const bool use_b_reuse = should_prefer_b_reuse(m_tiles, n_tiles, a_elems, b_elems);

    double mem_s = 0.0;
    uint32_t strips = 1u;
    if (use_b_reuse) {
      const bool b_fits_sb =
          b_sb_cachelines(g, p, fp8_in, p.K, in_bytes_u32, b_base_128b_aligned) <= kSbMaxCachelines;
      const uint32_t max_m_per_act =
          (!b_fits_sb && p.batch == 1u) ? kEuAccumBanks : kSbMaxRepeatSteps;
      const uint32_t max_m_group =
          (n_tiles == 1u) ? (2u * max_m_per_act) : max_m_per_act;
      const uint32_t b_rereads = div_ceil_u32(m_tiles, max_m_group);
      const double a_read = static_cast<double>(n_tiles) * a_bytes;
      // When n_tiles == 1 and m_tiles >= 2 without batch-split, MME0 and MME1 run
      // distinct M-tiles with the same B-tile; each core independently reads B from HBM.
      const double b_core_mult =
          (n_tiles == 1u && m_tiles >= 2u && !use_batch_split) ? 2.0 : 1.0;
      const double b_read = b_core_mult * static_cast<double>(b_rereads) * b_bytes;
      mem_s = std::max({
          (a_read + b_read) / eff_hbm_bps,
          a_read / std::min(eff_hbm_bps, g.a_sb_count * eff_sb_pair_bps),
          b_read / std::min(eff_hbm_bps, g.b_sb_count * eff_sb_pair_bps),
      });
      strips = (n_tiles == 1u) ? b_rereads : (div_ceil_u32(n_tiles, 2u) * b_rereads);
    } else {
      const bool a_fits_sb =
          a_sb_cachelines(g, p, std::min(g.tile_m, p.M), p.K, in_bytes_u32,
                          a_base_128b_aligned) <= kSbMaxCachelines;
      const uint32_t max_n_group =
          (!a_fits_sb && p.batch == 1u) ? (2u * kEuAccumBanks) : (2u * kSbMaxRepeatSteps);
      const uint32_t a_rereads = div_ceil_u32(n_tiles, max_n_group);
      // When n_tiles >= 2 without batch-split, MME0 and MME1 split N-tiles and each
      // core independently reads the shared A strip from HBM.
      const double a_core_mult =
          (n_tiles >= 2u && !use_batch_split) ? 2.0 : 1.0;
      const double a_read = a_core_mult * static_cast<double>(a_rereads) * a_bytes;
      const double b_read = static_cast<double>(m_tiles) * b_bytes;
      mem_s = std::max({
          (a_read + b_read) / eff_hbm_bps,
          a_read / std::min(eff_hbm_bps, g.a_sb_count * eff_sb_pair_bps),
          b_read / std::min(eff_hbm_bps, g.b_sb_count * eff_sb_pair_bps),
      });
      strips = m_tiles * a_rereads;
    }

    const double compute_s = dual_slots * tile_flops / peak_flops;
    const double base_s =
        std::max(compute_s, mem_s) + static_cast<double>(strips) * kStripOverheadS;

    // Total per-tile operand perimeter (512 for square 2w2h vs 640 for 4w1h/1w4h)
    // and hx2 double-height pipeline overhead cleanly break compute/port ties in
    // favor of symmetric 2w2h while preserving 4w1h for decode and 1w4h for tall-narrow.
    const double perim_penalty =
        (g.kind == MmeGeometry::G_2w2h) ? 0.0 : (g.hx2 ? 0.04 : 0.02);
    const double score = base_s * (1.0 + perim_penalty) +
                         0.02 * (compute_s + mem_s) +
                         1e-9 * static_cast<double>(total_tiles);
    if (score < best_score) {
      best_score = score;
      best = g.kind;
    }
  }
  return best;
}

MmeGeometry select_mme_geometry(const GemmParams& p) {
  return select_mme_geometry_impl(p, false, false);
}

GemmResolvedLayout resolve_gemm_layout(const GemmParams& p) {
  if (p.M == 0 || p.N == 0 || p.K == 0) {
    throw std::invalid_argument("GEMM dimensions M, N, K must be > 0");
  }
  if (p.batch == 0) {
    throw std::invalid_argument("GEMM batch size must be > 0");
  }
  validate_mme_input_dtype(p.dtype_in);
  (void)to_mme_hw_dtype(p.dtype_out);
  if (static_cast<uint8_t>(p.geometry) > static_cast<uint8_t>(MmeGeometry::G_1w4h)) {
    throw std::invalid_argument("GEMM geometry enum value is out of range");
  }
  if (p.dtype_in == DType::FP8_143 && (p.fp8_bias_a > 15u || p.fp8_bias_b > 15u)) {
    throw std::invalid_argument("GEMM FP8_143 input bias must be in [0, 15]");
  }
  if (p.dtype_out == DType::FP8_143 && p.fp8_bias_out > 31u) {
    throw std::invalid_argument("GEMM FP8_143 output bias must be in [0, 31]");
  }
  if (p.accumulate) {
    (void)to_mme_reduction_dtype(p.dtype_out);
  }
  const uint32_t k_align = is_fp8(p.dtype_in) ? 16u : 8u;
  if (p.K % k_align != 0) {
    throw std::invalid_argument("GEMM K must be aligned to hardware CD granularity");
  }

  const uint32_t b_rows = p.trans_b ? p.N : p.K;
  const uint32_t b_fcd  = p.trans_b ? p.K : p.N;

  GemmResolvedLayout lay{};
  lay.in_bytes = mme_dtype_bytes(p.dtype_in);
  lay.out_bytes = mme_dtype_bytes(p.dtype_out);
  lay.eff_lda = (p.lda == 0u) ? p.K : p.lda;
  lay.eff_ldb = (p.ldb == 0u) ? b_fcd : p.ldb;
  lay.eff_ldc = (p.ldc == 0u) ? p.N : p.ldc;

  if (lay.eff_lda < p.K) {
    throw std::invalid_argument("GEMM lda must be 0 or >= K");
  }
  if (lay.eff_ldb < b_fcd) {
    throw std::invalid_argument(
        p.trans_b ? "GEMM ldb (trans_b=true) must be 0 or >= K"
                  : "GEMM ldb (trans_b=false) must be 0 or >= N");
  }
  if (lay.eff_ldc < p.N) {
    throw std::invalid_argument("GEMM ldc must be 0 or >= N");
  }

  lay.a_mat_elems = matrix_span_elems(p.M, p.K, lay.eff_lda, "A matrix span");
  lay.b_mat_elems = matrix_span_elems(b_rows, b_fcd, lay.eff_ldb, "B matrix span");
  lay.c_mat_elems = matrix_span_elems(p.M, p.N, lay.eff_ldc, "C matrix span");

  lay.stride_a = (p.stride_a < 0)
                     ? checked_mul_u64(p.M, lay.eff_lda, "default stride_a")
                     : static_cast<uint64_t>(p.stride_a);
  lay.stride_b = (p.stride_b < 0)
                     ? checked_mul_u64(b_rows, lay.eff_ldb, "default stride_b")
                     : static_cast<uint64_t>(p.stride_b);
  lay.stride_c = (p.stride_c < 0)
                     ? checked_mul_u64(p.M, lay.eff_ldc, "default stride_c")
                     : static_cast<uint64_t>(p.stride_c);

  if (p.batch > 1u) {
    if (lay.stride_c == 0ull) {
      throw std::invalid_argument("Batched GEMM cannot broadcast output stride_c == 0");
    }
    const uint64_t bm1 = static_cast<uint64_t>(p.batch - 1u);
    const bool batch_major_ok = (lay.stride_c >= lay.c_mat_elems);
    bool row_interleaved_ok = false;
    if (lay.stride_c >= p.N) {
      const uint64_t headroom = static_cast<uint64_t>(lay.eff_ldc - p.N);
      row_interleaved_ok = (bm1 <= headroom / lay.stride_c);
    }
    if (!batch_major_ok && !row_interleaved_ok) {
      throw std::invalid_argument(
          "Batched GEMM output batches overlap: require stride_c >= (M - 1) * eff_ldc + N "
          "(batch-major) or stride_c >= N && (batch - 1) * stride_c + N <= eff_ldc "
          "(row-interleaved)");
    }
  }

  const uint64_t bm1 = static_cast<uint64_t>(p.batch - 1u);
  auto total_span_bytes = [&](uint64_t stride, uint64_t mat_elems,
                              uint32_t elem_bytes, const char* name) -> size_t {
    const uint64_t batch_off = checked_mul_u64(bm1, stride, name);
    const uint64_t elems = checked_add_u64(batch_off, mat_elems, name);
    const uint64_t bytes = checked_mul_u64(elems, elem_bytes, name);
    if (bytes > std::numeric_limits<size_t>::max()) {
      throw std::invalid_argument(std::string("GEMM byte span exceeds size_t in ") + name);
    }
    return static_cast<size_t>(bytes);
  };
  lay.a_span_bytes = total_span_bytes(lay.stride_a, lay.a_mat_elems, lay.in_bytes, "A span");
  lay.b_span_bytes = total_span_bytes(lay.stride_b, lay.b_mat_elems, lay.in_bytes, "B span");
  lay.c_span_bytes = total_span_bytes(lay.stride_c, lay.c_mat_elems, lay.out_bytes, "C span");
  return lay;
}

namespace {

struct GemmTemplateKey {
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t K = 0;
  uint32_t batch = 0;
  uint32_t eff_lda = 0;
  uint32_t eff_ldb = 0;
  uint32_t eff_ldc = 0;
  uint64_t stride_a = 0;
  uint64_t stride_b = 0;
  uint64_t stride_c = 0;
  uint8_t dtype_in = 0;
  uint8_t dtype_out = 0;
  uint8_t geometry = 0;
  uint8_t flags = 0;  // bit0:trans_b, bit1:relu, bit2:accumulate, bit3:a_cl_aligned, bit4:b_cl_aligned
  uint8_t fp8_bias_a = 0;
  uint8_t fp8_bias_b = 0;
  uint8_t fp8_bias_out = 0;

  bool operator==(const GemmTemplateKey& o) const = default;
};

struct GemmTemplateEntry {
  bool valid = false;
  GemmTemplateKey key{};
  std::vector<MmeActivationPair> delta_acts;  // words[2..7] store pure offsets relative to base_{c,a,b}
};

constexpr size_t kGemmTemplateCacheSlots = 16u;
constexpr size_t kGemmTemplateMaxActs = 16u;

inline void add_desc_u64(Gaudi2MmeDesc& d, size_t word_idx, uint64_t delta) {
  const uint64_t v = (static_cast<uint64_t>(d.words[word_idx + 1u]) << 32) |
                     static_cast<uint64_t>(d.words[word_idx]);
  const uint64_t out = v + delta;
  d.words[word_idx] = static_cast<uint32_t>(out & 0xFFFFFFFFull);
  d.words[word_idx + 1u] = static_cast<uint32_t>(out >> 32);
}

inline void sub_desc_u64(Gaudi2MmeDesc& d, size_t word_idx, uint64_t base) {
  const uint64_t v = (static_cast<uint64_t>(d.words[word_idx + 1u]) << 32) |
                     static_cast<uint64_t>(d.words[word_idx]);
  const uint64_t out = v - base;
  d.words[word_idx] = static_cast<uint32_t>(out & 0xFFFFFFFFull);
  d.words[word_idx + 1u] = static_cast<uint32_t>(out >> 32);
}

void build_gemm_activations_uncached(const GemmParams& p, const GemmResolvedLayout& lay,
                                     std::vector<MmeActivationPair>& acts,
                                     bool a_base_128b_aligned,
                                     bool b_base_128b_aligned) {
  acts.clear();
  const uint32_t in_bytes = lay.in_bytes;
  const uint32_t out_bytes = lay.out_bytes;
  const uint32_t eff_lda = lay.eff_lda;
  const uint32_t eff_ldb = lay.eff_ldb;
  const uint32_t eff_ldc = lay.eff_ldc;
  const uint32_t k_align = is_fp8(p.dtype_in) ? 16u : 8u;

  const uint64_t sa64 = lay.stride_a;
  const uint64_t sb64 = lay.stride_b;
  const uint64_t sc64 = lay.stride_c;

  const MmeGeometry resolved =
      select_mme_geometry_impl(p, a_base_128b_aligned, b_base_128b_aligned);
  const GeometrySpec& geo = get_geo_spec(resolved);

  const uint32_t total_m_tiles = div_ceil_u32(p.M, geo.tile_m);
  const uint32_t total_n_tiles = div_ceil_u32(p.N, geo.tile_n);

  // Choose maximum safe hardware batch chunk per OUTER_LOOP activation so all
  // 32-bit MME tensor valid_elements / loop_stride fields stay strictly in range.
  uint32_t max_batch_chunk = std::min(p.batch, kMaxOuterLoopBatches);
  auto clamp_batch_for_tensor = [&](uint64_t stride, uint64_t mat_elems) {
    if (stride == 0u || max_batch_chunk <= 1u) return;
    if (stride > UINT32_MAX || mat_elems > UINT32_MAX) {
      max_batch_chunk = 1u;
      return;
    }
    const uint64_t headroom = UINT32_MAX - mat_elems;
    const uint64_t max_steps = headroom / stride + 1ull;
    max_batch_chunk = static_cast<uint32_t>(
        std::min<uint64_t>(max_batch_chunk, std::max<uint64_t>(1ull, max_steps)));
  };
  clamp_batch_for_tensor(sa64, lay.a_mat_elems);
  clamp_batch_for_tensor(sb64, lay.b_mat_elems);
  clamp_batch_for_tensor(sc64, lay.c_mat_elems);

  // Pick reuse axis using the exact same policy helper modeled by select_mme_geometry().
  const double a_cost = static_cast<double>(p.M) * p.K;
  const double b_cost = static_cast<double>(p.K) * p.N;
  const bool prefer_b_reuse =
      should_prefer_b_reuse(total_m_tiles, total_n_tiles, a_cost, b_cost);

  for (uint32_t b0 = 0; b0 < p.batch; b0 += max_batch_chunk) {
    const uint32_t b_chunk = std::min(max_batch_chunk, p.batch - b0);
    const uint64_t base_a = p.addr_a.addr + b0 * sa64 * in_bytes;
    const uint64_t base_b = p.addr_b.addr + b0 * sb64 * in_bytes;
    const uint64_t base_c = p.addr_c.addr + b0 * sc64 * out_bytes;
    const uint32_t sa = (b_chunk > 1u) ? static_cast<uint32_t>(sa64) : 0u;
    const uint32_t sb = (b_chunk > 1u) ? static_cast<uint32_t>(sb64) : 0u;
    const uint32_t sc = (b_chunk > 1u) ? static_cast<uint32_t>(sc64) : 0u;

    // Dual-core contiguous 50/50 batch-split: MME0 handles [0, b0_cnt) and MME1 handles
    // [b0_cnt, b_chunk) with native 1x batch stride (preserves HBM/L2 sequential locality
    // and never overflows 32-bit 2*stride when stride > UINT32_MAX / 2).
    const uint32_t b0_cnt = (b_chunk + 1u) / 2u;
    const uint32_t b1_cnt = b_chunk - b0_cnt;
    const bool can_split_batch = (b_chunk >= 2u);
    const uint32_t sa_b0 = (b0_cnt > 1u) ? sa : 0u;
    const uint32_t sb_b0 = (b0_cnt > 1u) ? sb : 0u;
    const uint32_t sc_b0 = (b0_cnt > 1u) ? sc : 0u;
    const uint32_t sa_b1 = (b1_cnt > 1u) ? sa : 0u;
    const uint32_t sb_b1 = (b1_cnt > 1u) ? sb : 0u;
    const uint32_t sc_b1 = (b1_cnt > 1u) ? sc : 0u;

    // Emit a pair of core plans, optionally K-chunked with on-chip EU FP32
    // accumulation when K exceeds single-SB capacity and SB reuse is active.
    auto emit_pair = [&](CoreTilePlan p0, CoreTilePlan p1) {
      const bool has_reuse = (p0.reuse != ReuseMode::None);
      const uint32_t max_steps =
          std::max(p0.active ? std::max(p0.m_steps, p0.n_steps) : 1u,
                   p1.active ? std::max(p1.m_steps, p1.n_steps) : 1u);

      // Check if K fits in SB directly.
      const uint32_t single_m0 = std::min(geo.tile_m, p0.m_rows);
      const bool fits_sb =
          (p0.reuse == ReuseMode::ReuseA)
              ? (a_sb_cachelines(geo, p, single_m0, p.K, in_bytes, a_base_128b_aligned) <=
                 kSbMaxCachelines)
              : (p0.reuse == ReuseMode::ReuseB)
                    ? (b_sb_cachelines(geo, p, is_fp8(p.dtype_in), p.K, in_bytes,
                                       b_base_128b_aligned) <= kSbMaxCachelines)
                    : true;

      // On-chip K-chunking with EU accumulator ring (double_accums=1 => 4 banks):
      // engages when K > SB capacity, batch == 1, reuse active, and steps <= 4.
      const bool use_k_chunk =
          has_reuse && !fits_sb && (b_chunk == 1u) && (max_steps > 1u) &&
          (max_steps <= kEuAccumBanks);

      if (!use_k_chunk) {
        p0.k_len = p.K;
        p1.k_len = p.K;
        p0.accum_en = false;
        p1.accum_en = false;
        p0.store_en = true;
        p1.store_en = true;
        p0.roll_accum = 0u;
        p1.roll_accum = 0u;
        p0.rmw_add = p.accumulate;
        p1.rmw_add = p.accumulate;
        p0.apply_relu = p.relu;
        p1.apply_relu = p.relu;

        MmeActivationPair pair{};
        pair.mme[0] = build_core_desc(p, geo, lay, p0, a_base_128b_aligned, b_base_128b_aligned);
        pair.mme[1] = build_core_desc(p, geo, lay, p1, a_base_128b_aligned, b_base_128b_aligned);
        acts.push_back(pair);
        return;
      }

      const uint32_t k_chunk = choose_k_chunk(geo, p, single_m0, p0.reuse, k_align,
                                              a_base_128b_aligned, b_base_128b_aligned);
      for (uint32_t k0 = 0; k0 < p.K; k0 += k_chunk) {
        const uint32_t kl = std::min(k_chunk, p.K - k0);
        const bool is_first = (k0 == 0u);
        const bool is_last = (k0 + kl >= p.K);

        const uint64_t a_k_off = static_cast<uint64_t>(k0) * in_bytes;
        const uint64_t b_k_off =
            p.trans_b ? (static_cast<uint64_t>(k0) * in_bytes)
                      : (static_cast<uint64_t>(k0) * eff_ldb * in_bytes);

        auto cfg_k = [&](CoreTilePlan cp) {
          cp.addr_a += a_k_off;
          cp.addr_b += b_k_off;
          cp.k_len = kl;
          cp.accum_en = !is_first;
          cp.store_en = is_last;
          const uint32_t steps = cp.active ? std::max(cp.m_steps, cp.n_steps) : 1u;
          // With header.double_accums = 1 (4 full-size accum banks = 8 half-banks),
          // hardware roll_accum counts in half-banks: 2 * (4 - steps) wraps cleanly
          // back to bank 0 for the next K-chunk.
          cp.roll_accum = is_last
                              ? 0u
                              : static_cast<uint8_t>((2u * (kEuAccumBanks - steps)) & 0x7u);
          cp.rmw_add = is_last && p.accumulate;
          cp.apply_relu = is_last && p.relu;
          return cp;
        };

        MmeActivationPair pair{};
        pair.mme[0] = build_core_desc(p, geo, lay, cfg_k(p0),
                                      a_base_128b_aligned, b_base_128b_aligned);
        pair.mme[1] = build_core_desc(p, geo, lay, cfg_k(p1),
                                      a_base_128b_aligned, b_base_128b_aligned);
        acts.push_back(pair);
      }
    };

    auto emit_batch_split = [&](CoreTilePlan c0) {
      c0.batch_count = b0_cnt;
      c0.stride_a = sa_b0;
      c0.stride_b = sb_b0;
      c0.stride_c = sc_b0;
      c0.active = true;

      CoreTilePlan c1 = c0;
      c1.addr_a += static_cast<uint64_t>(b0_cnt) * sa64 * in_bytes;
      c1.addr_b += static_cast<uint64_t>(b0_cnt) * sb64 * in_bytes;
      c1.addr_c += static_cast<uint64_t>(b0_cnt) * sc64 * out_bytes;
      c1.batch_count = b1_cnt;
      c1.stride_a = sa_b1;
      c1.stride_b = sb_b1;
      c1.stride_c = sc_b1;
      c1.active = (b1_cnt > 0u);
      emit_pair(c0, c1);
    };

    if (prefer_b_reuse) {
      // =====================================================================
      // B-SB Reuse Schedule: outer loop over N-strips, inner loop over M-tiles
      // =====================================================================
      const bool b_fits_full =
          b_sb_cachelines(geo, p, is_fp8(p.dtype_in), p.K, in_bytes, b_base_128b_aligned) <=
          kSbMaxCachelines;
      // When K > SB and batch == 1, cap M-steps per activation to 4 (EU accum banks)
      // so on-chip K-chunking keeps B resident in SB across all M-steps!
      uint32_t max_m_per_act =
          (!b_fits_full && b_chunk == 1u) ? kEuAccumBanks : kSbMaxRepeatSteps;
      const bool use_batch_split_m =
          (total_n_tiles == 1u) && can_split_batch && (total_m_tiles % 2u == 1u) &&
          (static_cast<uint64_t>(total_m_tiles) * b0_cnt <
           static_cast<uint64_t>((total_m_tiles + 1u) / 2u) * b_chunk);
      // Also cap M-steps per activation so tiled A/C valid_elements[1] stays within uint32_t.
      const uint64_t m_step_rows =
          (total_n_tiles == 1u && !use_batch_split_m) ? (2ull * geo.tile_m)
                                                      : static_cast<uint64_t>(geo.tile_m);
      const uint64_t max_row_elems = std::max<uint64_t>(eff_lda, eff_ldc);
      const uint64_t max_rows_u32 = UINT32_MAX / max_row_elems;
      if (max_rows_u32 >= geo.tile_m) {
        const uint64_t fit_steps = (max_rows_u32 - geo.tile_m) / m_step_rows + 1ull;
        max_m_per_act = static_cast<uint32_t>(
            std::min<uint64_t>(max_m_per_act, std::max<uint64_t>(1ull, fit_steps)));
      } else {
        max_m_per_act = 1u;
      }

      if (total_n_tiles == 1u && use_batch_split_m) {
        // Single N-tile + odd M-tiles + multi-batch: balance even/odd batches across MME0/MME1.
        for (uint32_t mt_base = 0; mt_base < total_m_tiles; mt_base += max_m_per_act) {
          const uint32_t m_steps = std::min(max_m_per_act, total_m_tiles - mt_base);
          const uint32_t row0 = mt_base * geo.tile_m;
          const uint64_t span_rows = static_cast<uint64_t>(m_steps) * geo.tile_m;
          const uint32_t rows_avail = static_cast<uint32_t>(
              std::min<uint64_t>(p.M - row0, span_rows));

          CoreTilePlan c0{};
          c0.addr_a = base_a + static_cast<uint64_t>(row0) * eff_lda * in_bytes;
          c0.addr_b = base_b;
          c0.addr_c = base_c + static_cast<uint64_t>(row0) * eff_ldc * out_bytes;
          c0.m_rows = rows_avail;
          c0.m_tile_step = geo.tile_m;
          c0.m_steps = m_steps;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.reuse = (m_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
          emit_batch_split(c0);
        }
      } else if (total_n_tiles == 1u) {
        // Single N-tile: split M tiles evenly across MME0 and MME1 (interleaved by 2*tile_m).
        for (uint32_t mt_base = 0; mt_base < total_m_tiles;
             mt_base += 2u * max_m_per_act) {
          const uint32_t rem = std::min(2u * max_m_per_act, total_m_tiles - mt_base);
          const uint32_t m0_steps = (rem + 1u) / 2u;
          const uint32_t m1_steps = rem / 2u;

          const uint32_t row0 = mt_base * geo.tile_m;
          const uint32_t row1 = (mt_base + 1u) * geo.tile_m;
          const uint64_t span0 =
              static_cast<uint64_t>(m0_steps - 1u) * (2ull * geo.tile_m) + geo.tile_m;

          CoreTilePlan c0{};
          c0.addr_a = base_a + static_cast<uint64_t>(row0) * eff_lda * in_bytes;
          c0.addr_b = base_b;
          c0.addr_c = base_c + static_cast<uint64_t>(row0) * eff_ldc * out_bytes;
          c0.m_rows = static_cast<uint32_t>(
              std::min<uint64_t>(p.M - row0, span0));
          c0.m_tile_step = 2u * geo.tile_m;
          c0.m_steps = m0_steps;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.batch_count = b_chunk;
          c0.stride_a = sa;
          c0.stride_b = sb;
          c0.stride_c = sc;
          c0.reuse = (m0_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
          c0.active = true;

          CoreTilePlan c1 = c0;
          if (m1_steps > 0u && row1 < p.M) {
            const uint64_t span1 =
                static_cast<uint64_t>(m1_steps - 1u) * (2ull * geo.tile_m) + geo.tile_m;
            c1.addr_a = base_a + static_cast<uint64_t>(row1) * eff_lda * in_bytes;
            c1.addr_c = base_c + static_cast<uint64_t>(row1) * eff_ldc * out_bytes;
            c1.m_rows = static_cast<uint32_t>(
                std::min<uint64_t>(p.M - row1, span1));
            c1.m_steps = m1_steps;
            c1.reuse = (m1_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
            c1.active = true;
          } else {
            c1.m_steps = 1u;
            c1.reuse = ReuseMode::None;
            c1.active = false;
          }
          emit_pair(c0, c1);
        }
      } else {
        // Multi N-tile with B-SB reuse: MME0 and MME1 take paired N-tiles
        // (col0, col1), each sweeping up to max_m_per_act consecutive M-tiles!
        for (uint32_t nt = 0; nt < total_n_tiles; nt += 2u) {
          const uint32_t col0 = nt * geo.tile_n;
          const uint32_t col1 = (nt + 1u) * geo.tile_n;
          const bool has_c1 = (nt + 1u < total_n_tiles);

          for (uint32_t mt_base = 0; mt_base < total_m_tiles; mt_base += max_m_per_act) {
            const uint32_t m_steps = std::min(max_m_per_act, total_m_tiles - mt_base);
            const uint32_t row0 = mt_base * geo.tile_m;
            const uint64_t span_rows = static_cast<uint64_t>(m_steps) * geo.tile_m;
            const uint32_t rows_avail = static_cast<uint32_t>(
                std::min<uint64_t>(p.M - row0, span_rows));

            CoreTilePlan c0{};
            c0.addr_a = base_a + static_cast<uint64_t>(row0) * eff_lda * in_bytes;
            c0.addr_b = base_b;
            c0.addr_c = base_c + static_cast<uint64_t>(row0) * eff_ldc * out_bytes;
            c0.m_rows = rows_avail;
            c0.m_tile_step = geo.tile_m;
            c0.m_steps = m_steps;
            c0.col_base = col0;
            c0.col_stride = geo.tile_n;
            c0.n_steps = 1u;
            c0.batch_count = b_chunk;
            c0.stride_a = sa;
            c0.stride_b = sb;
            c0.stride_c = sc;
            c0.reuse = (m_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
            c0.active = true;

            if (!has_c1 && can_split_batch) {
              emit_batch_split(c0);
            } else {
              CoreTilePlan c1 = c0;
              if (has_c1) {
                c1.col_base = col1;
                c1.active = true;
              } else {
                c1.m_steps = 1u;
                c1.reuse = ReuseMode::None;
                c1.active = false;
              }
              emit_pair(c0, c1);
            }
          }
        }
      }
    } else {
      // =====================================================================
      // A-SB Reuse Schedule: outer loop over M-strips, inner loop over N-tiles
      // =====================================================================
      if (total_n_tiles == 1u) {
        // Single N-tile (and total_m_tiles == 1): MME0 computes tile, MME1 idle.
        for (uint32_t m0 = 0; m0 < p.M; m0 += 2u * geo.tile_m) {
          const uint32_t tm0 = std::min(geo.tile_m, p.M - m0);
          CoreTilePlan c0{};
          c0.addr_a = base_a + static_cast<uint64_t>(m0) * eff_lda * in_bytes;
          c0.addr_b = base_b;
          c0.addr_c = base_c + static_cast<uint64_t>(m0) * eff_ldc * out_bytes;
          c0.m_rows = tm0;
          c0.m_tile_step = geo.tile_m;
          c0.m_steps = 1u;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.batch_count = b_chunk;
          c0.stride_a = sa;
          c0.stride_b = sb;
          c0.stride_c = sc;
          c0.reuse = ReuseMode::None;
          c0.active = true;

          const uint32_t m1 = m0 + geo.tile_m;
          if (m1 < p.M) {
            CoreTilePlan c1 = c0;
            const uint32_t tm1 = std::min(geo.tile_m, p.M - m1);
            c1.addr_a = base_a + static_cast<uint64_t>(m1) * eff_lda * in_bytes;
            c1.addr_c = base_c + static_cast<uint64_t>(m1) * eff_ldc * out_bytes;
            c1.m_rows = tm1;
            c1.active = true;
            emit_pair(c0, c1);
          } else if (can_split_batch) {
            emit_batch_split(c0);
          } else {
            CoreTilePlan c1 = c0;
            c1.active = false;
            emit_pair(c0, c1);
          }
        }
      } else {
        // Multi N-tile: use contiguous 50/50 batch-split across MME0/MME1 when:
        //   (a) total_n_tiles is odd and batch-splitting reduces worst-core tile-batches, OR
        //   (b) total_n_tiles == 2 with a narrow partial tail (<= tile_n/2), even b_chunk,
        //       and distinct A per batch (eliminates asymmetric tail bubble & halves A reads).
        const uint32_t tail_n = p.N % geo.tile_n;
        const bool narrow_two_tile_tail =
            (total_n_tiles == 2u) && (tail_n > 0u) && (tail_n <= geo.tile_n / 2u) &&
            ((b_chunk % 2u) == 0u) && (sa64 > 0u);
        const bool use_batch_split_n =
            can_split_batch &&
            (((total_n_tiles % 2u == 1u) &&
              (static_cast<uint64_t>(total_n_tiles) * b0_cnt <
               static_cast<uint64_t>((total_n_tiles + 1u) / 2u) * b_chunk)) ||
             narrow_two_tile_tail);

        for (uint32_t m0 = 0; m0 < p.M; m0 += geo.tile_m) {
          const uint32_t tm = std::min(geo.tile_m, p.M - m0);
          const uint64_t a_strip = base_a + static_cast<uint64_t>(m0) * eff_lda * in_bytes;
          const uint64_t c_strip = base_c + static_cast<uint64_t>(m0) * eff_ldc * out_bytes;

          const bool a_fits_full =
              a_sb_cachelines(geo, p, tm, p.K, in_bytes, a_base_128b_aligned) <= kSbMaxCachelines;
          uint32_t max_n_per_core =
              (!a_fits_full && b_chunk == 1u) ? kEuAccumBanks
                                              : std::min(kSbMaxRepeatSteps, kMaxConvLoopSteps);
          if (p.trans_b) {
            // Ensure tiled B strip fits in uint32_t.
            const uint64_t max_b_rows_u32 = UINT32_MAX / eff_ldb;
            const uint64_t n_stride_tiles =
                use_batch_split_n ? static_cast<uint64_t>(geo.tile_n)
                                  : (2ull * geo.tile_n);
            if (max_b_rows_u32 >= geo.tile_n) {
              const uint64_t fit_steps =
                  (max_b_rows_u32 - geo.tile_n) / n_stride_tiles + 1ull;
              max_n_per_core = static_cast<uint32_t>(
                  std::min<uint64_t>(max_n_per_core, std::max<uint64_t>(1ull, fit_steps)));
            } else {
              max_n_per_core = 1u;
            }
          }

          if (use_batch_split_n) {
            for (uint32_t nt_base = 0; nt_base < total_n_tiles;
                 nt_base += max_n_per_core) {
              const uint32_t rem =
                  std::min(max_n_per_core, total_n_tiles - nt_base);
              CoreTilePlan c0{};
              c0.addr_a = a_strip;
              c0.addr_b = base_b;
              c0.addr_c = c_strip;
              c0.m_rows = tm;
              c0.m_tile_step = geo.tile_m;
              c0.m_steps = 1u;
              c0.col_base = nt_base * geo.tile_n;
              c0.col_stride = geo.tile_n;
              c0.n_steps = rem;
              c0.reuse = (rem > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              emit_batch_split(c0);
            }
          } else {
            for (uint32_t nt_base = 0; nt_base < total_n_tiles;
                 nt_base += 2u * max_n_per_core) {
              const uint32_t rem =
                  std::min(2u * max_n_per_core, total_n_tiles - nt_base);
              const uint32_t n0 = (rem + 1u) / 2u;
              const uint32_t n1 = rem / 2u;
              const uint32_t col0 = nt_base * geo.tile_n;
              const uint32_t col1 = (nt_base + 1u) * geo.tile_n;

              CoreTilePlan c0{};
              c0.addr_a = a_strip;
              c0.addr_b = base_b;
              c0.addr_c = c_strip;
              c0.m_rows = tm;
              c0.m_tile_step = geo.tile_m;
              c0.m_steps = 1u;
              c0.col_base = col0;
              c0.col_stride = 2u * geo.tile_n;
              c0.n_steps = std::max(1u, n0);
              c0.batch_count = b_chunk;
              c0.stride_a = sa;
              c0.stride_b = sb;
              c0.stride_c = sc;
              c0.reuse = (n0 > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              c0.active = (n0 > 0u);

              CoreTilePlan c1 = c0;
              c1.col_base = col1;
              c1.n_steps = std::max(1u, n1);
              c1.reuse = (n1 > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              c1.active = (n1 > 0u);

              emit_pair(c0, c1);
            }
          }
        }
      }
    }
  }
}

}  // namespace

void build_gemm_activations_into(const GemmParams& p, const GemmResolvedLayout& lay,
                                 std::vector<MmeActivationPair>& acts,
                                 bool a_base_128b_aligned,
                                 bool b_base_128b_aligned) {
  if ((!p.addr_a.is_patched() && p.addr_a.addr == 0) ||
      (!p.addr_b.is_patched() && p.addr_b.addr == 0) ||
      (!p.addr_c.is_patched() && p.addr_c.addr == 0)) {
    throw std::invalid_argument("GEMM fixed tensor addresses must be non-zero");
  }

  // Exact address-invariant template key: every word outside base_addr.{cout0,a,b}
  // (words[2..7]) depends solely on geometry, strides, dtypes, flags, and 128B CL alignment.
  const bool a_cl = p.addr_a.is_patched() ? a_base_128b_aligned
                                          : ((p.addr_a.addr % kCachelineBytes) == 0ull);
  const bool b_cl = p.addr_b.is_patched() ? b_base_128b_aligned
                                          : ((p.addr_b.addr % kCachelineBytes) == 0ull);
  GemmTemplateKey key{};
  key.M = p.M;
  key.N = p.N;
  key.K = p.K;
  key.batch = p.batch;
  key.eff_lda = lay.eff_lda;
  key.eff_ldb = lay.eff_ldb;
  key.eff_ldc = lay.eff_ldc;
  key.stride_a = lay.stride_a;
  key.stride_b = lay.stride_b;
  key.stride_c = lay.stride_c;
  key.dtype_in = static_cast<uint8_t>(p.dtype_in);
  key.dtype_out = static_cast<uint8_t>(p.dtype_out);
  key.geometry = static_cast<uint8_t>(p.geometry);
  key.flags = static_cast<uint8_t>((p.trans_b ? 1u : 0u) | (p.relu ? 2u : 0u) |
                                   (p.accumulate ? 4u : 0u) | (a_cl ? 8u : 0u) |
                                   (b_cl ? 16u : 0u));
  key.fp8_bias_a = p.fp8_bias_a;
  key.fp8_bias_b = p.fp8_bias_b;
  key.fp8_bias_out = p.fp8_bias_out;

  thread_local std::array<GemmTemplateEntry, kGemmTemplateCacheSlots> tl_cache{};
  thread_local uint32_t tl_cursor = 0u;

  for (const auto& entry : tl_cache) {
    if (entry.valid && entry.key == key) {
      acts.resize(entry.delta_acts.size());
      const uint64_t base_c = p.addr_c.addr;
      const uint64_t base_a = p.addr_a.addr;
      const uint64_t base_b = p.addr_b.addr;
      for (size_t i = 0; i < entry.delta_acts.size(); ++i) {
        acts[i] = entry.delta_acts[i];
        for (int core = 0; core < 2; ++core) {
          add_desc_u64(acts[i].mme[core], 2u, base_c);
          add_desc_u64(acts[i].mme[core], 4u, base_a);
          add_desc_u64(acts[i].mme[core], 6u, base_b);
        }
      }
      return;
    }
  }

  build_gemm_activations_uncached(p, lay, acts, a_base_128b_aligned, b_base_128b_aligned);
  if (acts.size() <= kGemmTemplateMaxActs) {
    auto& slot = tl_cache[tl_cursor++ % kGemmTemplateCacheSlots];
    slot.valid = true;
    slot.key = key;
    slot.delta_acts = acts;
    const uint64_t base_c = p.addr_c.addr;
    const uint64_t base_a = p.addr_a.addr;
    const uint64_t base_b = p.addr_b.addr;
    for (auto& pair : slot.delta_acts) {
      for (int core = 0; core < 2; ++core) {
        sub_desc_u64(pair.mme[core], 2u, base_c);
        sub_desc_u64(pair.mme[core], 4u, base_a);
        sub_desc_u64(pair.mme[core], 6u, base_b);
      }
    }
  }
}

std::vector<MmeActivationPair> build_gemm_activations(const GemmParams& p) {
  const GemmResolvedLayout lay = resolve_gemm_layout(p);
  std::vector<MmeActivationPair> acts;
  build_gemm_activations_into(p, lay, acts);
  return acts;
}

size_t count_gemm_activations(const GemmParams& params) {
  return build_gemm_activations(params).size();
}

}  // namespace gaudirt
