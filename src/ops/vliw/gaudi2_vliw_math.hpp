// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "vliw_dag.hpp"
#include "../../hw/vliw/vliw_program.hpp"

#include <cstdint>

namespace gaudirt::ops::vliw {

// =============================================================================
// Gaudi2VliwAsm Layer 2: 0-LUT Pure-VPU Math & Horizontal Reduction Primitives
// =============================================================================
// Exact single-vector SSA algorithmic mirror of `kernels/common/tpc_math_safe.h`
// and `v_f32_reduce_nolut_{add,max}` with ZERO SFU LUT usage (full 64 KiB VLM
// unlocked, specialFunctionUsed=0).
//
// Because every primitive operates on pure SSA `VId` values inside `VliwBlock`,
// calling a primitive on `{lo, hi}` or `{lo0, hi0, lo1, hi1}` automatically lets
// the Layer 1b pressure-aware list scheduler interleave independent vectors to
// saturate Gaudi2's 4-to-6-cycle VPU pipeline with zero manual wave boilerplate.

// Hoisted 0-LUT horizontal reduction shuffle index vectors (allocated once per kernel).
struct ReduceMasks {
  VReg lane_id{0};  // [0..63] int32 (also reused for tail masking!)
  VReg shuf1{0};    // intra-8 swap-1 permutation byte mask
  VReg shuf2{0};    // intra-8 swap-2 permutation byte mask
  VReg shuf4{0};    // intra-8 swap-4 permutation byte mask
  bool has_reduce_masks = false;
};

// Initialize `lane_id` (and optionally `shuf1/shuf2/shuf4` when `need_reduce` is true).
// Must be called outside the row loop; pins 1 VRF (or 4 VRFs when `need_reduce` is true).
ReduceMasks emit_reduce_masks_init(VliwProgram& p, VrfPool& pool, bool need_reduce);

// Exact 0-LUT 64-lane horizontal sum, max, or min broadcast to all 64 lanes.
VId v_reduce_nolut_add(VliwBlock& b, const ReduceMasks& m, VId src);
VId v_reduce_nolut_max(VliwBlock& b, const ReduceMasks& m, VId src);
VId v_reduce_nolut_min(VliwBlock& b, const ReduceMasks& m, VId src);

// Exact 0-LUT 4-row & 8-row SIMD-packed horizontal reductions + broadcast unpackers:
// packs 4 rows into DG0..DG3 (or 8 rows into G0/G1 x DG0..DG3) of ONE 64-lane vector so
// downstream rsqrt / rcp / exp / pow2 executes 4x or 8x rows in parallel in a single VPU chain!
enum class PackReduceOp : uint8_t { Add = 0, Max = 1, Min = 2 };
VId v_pack4_reduce(VliwBlock& b, const ReduceMasks& m, PackReduceOp op,
                   VId s0, VId s1, VId s2, VId s3);
std::array<VId, 4> v_unpack_dg4(VliwBlock& b, VId packed);
VId v_pack8_reduce(VliwBlock& b, const ReduceMasks& m, PackReduceOp op,
                   const std::array<VId, 8>& s);
std::array<VId, 8> v_unpack_dg8(VliwBlock& b, VId packed);

// Exact 0-LUT single-vector SSA VPU math primitives.
VId v_exp_f32_safe(VliwBlock& b, VId x);
VId v_log_f32_safe(VliwBlock& b, VId x);
VId v_rcp_nonneg_f32(VliwBlock& b, VId x);
VId v_rcp_f32_safe(VliwBlock& b, VId x);
VId v_rsqrt_f32_safe(VliwBlock& b, VId x);
VId v_sqrt_f32_safe(VliwBlock& b, VId x);
VId v_sigmoid_f32_safe(VliwBlock& b, VId x);
VId v_tanh_f32_safe(VliwBlock& b, VId x);
VId v_silu_f32_safe(VliwBlock& b, VId x);
VId v_gelu_tanh_f32_safe(VliwBlock& b, VId x);
VId v_gelu_erf_f32_safe(VliwBlock& b, VId x);
VId v_softplus_f32_safe(VliwBlock& b, VId x, float beta = 1.0f, float threshold = 20.0f);
VId v_sin_f32_safe(VliwBlock& b, VId x);
VId v_cos_f32_safe(VliwBlock& b, VId x);
VId v_round_f32_to_e4m3(VliwBlock& b, VId x, float max_val = 240.0f);

// Exact FP8_143 linear load unpack & single-rounding linear store pack helpers.
// `v_fp8_unpack_to_f32`: raw `ld_tnsr(UNPCK_8_TO_16 | unpack)` vector -> linear {lo, hi}.
VPair v_fp8_unpack_to_f32(VliwBlock& b, VId raw_fp8);
// `v_f32_pair_pack_to_fp8`: linear {lo, hi} FP32 (128 elems) -> packed minifloat256 (low 128B).
// Set `pre_round_e4m3 = false` only when inputs are mathematically exact BF16 (0 double-rounding).
VId v_f32_pair_pack_to_fp8(VliwBlock& b, VId lo, VId hi, bool pre_round_e4m3 = true);
// `v_f32_quad_pack_to_fp8_all`: 4 linear FP32 vectors (256 elems) -> hardware `convert.bf16 all_lanes`
// minifloat256 ready for full 256B `st_tnsr(..., st_sw::kPack | st_sw::kPack16To8)`.
VId v_f32_quad_pack_to_fp8_all(VliwBlock& b, VId lo0, VId hi0, VId lo1, VId hi1,
                               bool pre_round_e4m3 = true);

// Exact UINT8 / bool (0..255) linear load unpack & linear store pack helpers (0 new opcodes).
VPair v_u8_unpack_to_f32(VliwBlock& b, VId raw_u8);
VId v_f32_pair_pack_to_u8(VliwBlock& b, VId lo, VId hi);

}  // namespace gaudirt::ops::vliw
