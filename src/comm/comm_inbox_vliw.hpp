// SPDX-License-Identifier: Apache-2.0
// Pure-host direct Gaudi2 VLIW emitter for deterministic FP32-accumulated
// 1-RTT Direct-Inbox small-message BF16 AllReduce reduction (2..8 ranks).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gaudirt/types.hpp"
#include "ops/vliw/vliw_program.hpp"

namespace gaudirt::detail {

inline constexpr uint32_t peer_slot_for(uint32_t dst_rank, uint32_t src_rank) noexcept {
  return (src_rank < dst_rank) ? src_rank : (src_rank - 1u);
}

// Emits raw 32-byte-aligned Gaudi2 TPC .text bytes for:
//   recv[0..count-1] = bf16(sum_{r=0..world_size-1} f32(src_r[0..count-1]))
// Tensor bindings:
//   - tid 0: `send`  BF16 1D {count} (Access::ReadWrite if inplace, Access::Read if !inplace)
//   - tid 1: `inbox` BF16 2D {kSmallArStrideElems, kNumSyncSlots * (world_size - 1)} (Access::Read)
//   - tid 2 (only if !inplace): `recv` BF16 1D {count} (Access::Write)
// SRF[0] (`S0`): `slot_base = slot * (world_size - 1)` (row offset inside `inbox`)
// Launch grid: `{ceil(count / 128), 1, 1}`.
// Sums strictly in canonical ascending rank order `0, 1, ..., world_size - 1` inside FP32 VRF
// before rounding once to BF16 -> 0-bit diff across all ranks, Eager vs Graph, and runs.
inline std::vector<uint8_t> emit_comm_inbox_reduce_bf16_vliw(
    uint32_t world_size, uint32_t rank, bool inplace) {
  using namespace gaudirt::ops::vliw;
  if (world_size < 2u || world_size > 8u || rank >= world_size) {
    throw std::invalid_argument("emit_comm_inbox_reduce_bf16_vliw: invalid rank/world_size");
  }

  VliwProgram p;
  constexpr SReg kSlotBase{0};   // SRF[0] = slot * (world_size - 1)
  constexpr SReg kSTmp{10};
  constexpr SReg kSCount{11};
  constexpr SReg kSCBegin{12};
  constexpr SReg kSCEnd{13};
  constexpr SReg kSRow{14};

  constexpr IReg kIEnd{2};
  constexpr IReg kISend{3};      // {c, 0, 0, 0, 0}
  constexpr IReg kIInbox{4};     // {c, row, 0, 0, 0}

  p.emit_prologue(kSTmp);

  // Read `count` directly from tid 0 tensor descriptor dim 0.
  p.ld_mmio(kSCount, tensor_dim_mmio_addr(/*tid=*/0u, /*dim=*/0u));

  // Distribute 128-BF16 chunks across all TPC cores via hardware index_space [I0, I0 + I1).
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);
  p.s_shl_i32_imm(kSCBegin, kSCBegin, 7u);
  p.s_shl_i32_imm(kSCEnd, kSCEnd, 7u);
  p.s_min_i32(kSCEnd, kSCEnd, kSCount);

  p.set_indx_imm(kISend, 0x1fu, 0u);
  p.set_indx_imm(kIInbox, 0x1fu, 0u);

  const LoopHandle lh = p.loop_begin_rri(kSCBegin, kSCEnd, 128, LoopCmp::Lt);
  const SReg c_reg{32};  // Depth-0 hardware loop counter S32
  p.set_indx(kISend, 0x01u, c_reg);
  p.set_indx(kIInbox, 0x01u, c_reg);

  constexpr DReg kDAcc{2};       // (V2, V3) FP32 accumulator pair
  constexpr DReg kDCur{4};       // (V4, V5) FP32 incoming pair
  constexpr VReg kVOut{6};

  for (uint32_t r = 0u; r < world_size; ++r) {
    // Alternate V0 / V1 so LOAD(r+1) overlaps with VPU(r) in the VLIW scheduler.
    const VReg v_bf{static_cast<uint8_t>(r & 1u)};
    if (r == rank) {
      p.ld_tnsr(v_bf, /*tid=*/0u, kISend, ld_sw::kUnpack);
    } else {
      const uint32_t ps = peer_slot_for(rank, r);
      if (ps == 0u) {
        p.set_indx(kIInbox, 0x02u, kSlotBase);
      } else {
        p.s_add_i32_imm(kSRow, kSlotBase, static_cast<int32_t>(ps));
        p.set_indx(kIInbox, 0x02u, kSRow);
      }
      p.ld_tnsr(v_bf, /*tid=*/1u, kIInbox, ld_sw::kUnpack);
    }
    if (r == 0u) {
      p.v_convert_bf16_to_f32_all(kDAcc, v_bf);
    } else {
      p.v_convert_bf16_to_f32_all(kDCur, v_bf);
      p.v_add_f32(kDAcc.lo(), kDAcc.lo(), kDCur.lo());
      p.v_add_f32(kDAcc.hi(), kDAcc.hi(), kDCur.hi());
    }
  }

  p.v_convert_f32_to_bf16_all(kVOut, kDAcc);
  p.st_tnsr(/*tid=*/inplace ? 0u : 2u, kISend, kVOut, st_sw::kPack);

  p.loop_end(lh);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

// Emits raw 32-byte-aligned Gaudi2 TPC .text bytes for pure-RDMA-Write deterministic
// canonical ascending-rank FP32 reduction:
//   out[0..count-1] = dt(sum_{r=0..world_size-1} f32(scratch[r, 0..count-1]))
// Tensor bindings:
//   - tid 0: `scratch` 2D {count, world_size} (Access::Read, DType::BF16 or DType::FP32)
//   - tid 1: `out`     1D {count}             (Access::Write, same DType)
// Zero SRFs. Launch grid: `{ceil(count / (dt == BF16 ? 128 : 64)), 1, 1}`.
// Accumulates strictly in ascending rank order 0, 1, ..., world_size - 1 inside FP32 VRF
// -> bit-identical across all ranks, runs, Eager, GraphExec, and PatchSlot replays.
inline std::vector<uint8_t> emit_comm_reduce_2d_vliw(DType dt, uint32_t world_size) {
  using namespace gaudirt::ops::vliw;
  if (world_size < 2u || world_size > 8u) {
    throw std::invalid_argument("emit_comm_reduce_2d_vliw: world_size must be in [2, 8]");
  }
  if (dt != DType::BF16 && dt != DType::FP32) {
    throw std::invalid_argument("emit_comm_reduce_2d_vliw: supports DType::BF16 and DType::FP32 only");
  }

  VliwProgram p;
  constexpr SReg kSTmp{10};
  constexpr SReg kSCount{11};
  constexpr SReg kSCBegin{12};
  constexpr SReg kSCEnd{13};

  constexpr IReg kIEnd{2};
  constexpr IReg kISrc{3};  // {c, r, 0, 0, 0}
  constexpr IReg kIDst{4};  // {c, 0, 0, 0, 0}

  p.emit_prologue(kSTmp);
  p.ld_mmio(kSCount, tensor_dim_mmio_addr(/*tid=*/1u, /*dim=*/0u));

  const bool is_bf16 = (dt == DType::BF16);
  const uint32_t shift = is_bf16 ? 7u : 6u;
  const int32_t step = is_bf16 ? 128 : 64;

  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);
  p.s_shl_i32_imm(kSCBegin, kSCBegin, shift);
  p.s_shl_i32_imm(kSCEnd, kSCEnd, shift);
  p.s_min_i32(kSCEnd, kSCEnd, kSCount);

  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIDst, 0x1fu, 0u);

  const LoopHandle lh = p.loop_begin_rri(kSCBegin, kSCEnd, step, LoopCmp::Lt);
  const SReg c_reg{32};
  p.set_indx(kISrc, 0x01u, c_reg);
  p.set_indx(kIDst, 0x01u, c_reg);

  if (is_bf16) {
    constexpr DReg kDAcc{2};  // (V2, V3) FP32 accumulator pair
    constexpr DReg kDCur{4};  // (V4, V5) FP32 incoming pair
    constexpr VReg kVOut{6};
    for (uint32_t r = 0u; r < world_size; ++r) {
      const VReg v_bf{static_cast<uint8_t>(r & 1u)};
      p.set_indx_imm(kISrc, 0x02u, r);
      p.ld_tnsr(v_bf, /*tid=*/0u, kISrc, ld_sw::kUnpack);
      if (r == 0u) {
        p.v_convert_bf16_to_f32_all(kDAcc, v_bf);
      } else {
        p.v_convert_bf16_to_f32_all(kDCur, v_bf);
        p.v_add_f32(kDAcc.lo(), kDAcc.lo(), kDCur.lo());
        p.v_add_f32(kDAcc.hi(), kDAcc.hi(), kDCur.hi());
      }
    }
    p.v_convert_f32_to_bf16_all(kVOut, kDAcc);
    p.st_tnsr(/*tid=*/1u, kIDst, kVOut, st_sw::kPack);
  } else {
    constexpr VReg kVAcc{2};
    for (uint32_t r = 0u; r < world_size; ++r) {
      p.set_indx_imm(kISrc, 0x02u, r);
      if (r == 0u) {
        p.ld_tnsr(kVAcc, /*tid=*/0u, kISrc, ld_sw::kNone);
      } else {
        const VReg v_cur{static_cast<uint8_t>(r & 1u)};
        p.ld_tnsr(v_cur, /*tid=*/0u, kISrc, ld_sw::kNone);
        p.v_add_f32(kVAcc, kVAcc, v_cur);
      }
    }
    p.st_tnsr(/*tid=*/1u, kIDst, kVAcc, st_sw::kNone);
  }

  p.loop_end(lh);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

}  // namespace gaudirt::detail
