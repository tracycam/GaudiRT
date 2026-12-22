// SPDX-License-Identifier: Apache-2.0
#include "indexing_vliw.hpp"
#include "gaudi2_vliw_math.hpp"
#include "vliw_dag.hpp"
#include "../../hw/vliw/vliw_program.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gaudirt::ops::vliw {

namespace {

// Common scratch scalar & predicate regs (keeping S0..S3 free for kernel SRF args,
// SP2 free for VliwProgram::sw_loop_*).
constexpr SReg kSTmp0{31};
constexpr SReg kSTmp1{30};
constexpr SReg kSTmp2{29};
constexpr SReg kSZero{28};
constexpr SReg kSRows{27};
constexpr SReg kSCols{26};
constexpr SReg kSBound{25};
constexpr SReg kSRStart{24};
constexpr SReg kSREnd{23};
constexpr SReg kSCBegin{22};
constexpr SReg kSCEnd{21};
constexpr SReg kSIdx{20};
constexpr SReg kSHi{19};
constexpr SReg kSSrcC{18};
constexpr SReg kSAcc{17};
constexpr SReg kSK{16};
constexpr SReg kSOob{15};

constexpr SpReg kSpA{1};
constexpr SpReg kSpB{3};

// Emit epilogue write of sticky OOB flag (1 to oob_flag[0, slot]) ONLY when kSOob != 0.
// Valid paths perform zero HBM traffic; each slot occupies a dedicated 256B cache line.
void emit_flush_oob_flag(VliwProgram& p, uint32_t oob_tid, IReg i_tmp, SReg seed_reg) {
  const Label lbl_no_oob = p.create_label();
  p.s_cmp_eq_i32(kSpA, kSOob, kSZero);
  p.jmpr(lbl_no_oob, Pred::sp(kSpA));
  p.s_and_i32_imm(kSTmp0, seed_reg, 31u);
  p.set_indx_imm(i_tmp, 0x1fu, 0u);
  p.set_indx(i_tmp, 0x02u, kSTmp0);
  p.gen_addr(AdReg{0}, oob_tid, i_tmp);
  p.st_g(AdReg{0}, kSOob);
  p.bind(lbl_no_oob);
}

// Emit 1D index load from tensor `idx_tid` at row `r_reg`, branching to `lbl_neg`
// (when `skip_negative` is true and idx < 0) or `lbl_oob` (when idx is out of [0, bound_reg)).
// On fall-through, `kSIdx` holds a valid int32 index in [0, bound_reg).
void emit_load_index_1d(VliwProgram& p, uint32_t idx_tid, SReg r_reg,
                        IReg i_idx, AdReg ad0, AdReg ad1, SReg bound_reg,
                        bool indices_are_i64, bool skip_negative,
                        Label lbl_neg, Label lbl_oob) {
  if (!indices_are_i64) {
    p.set_indx(i_idx, 0x01u, r_reg);
    p.gen_addr(ad0, idx_tid, i_idx);
    p.ld_g(kSIdx, ad0);
    p.s_cmp_less_i32(kSpA, kSIdx, kSZero);
    p.jmpr(skip_negative ? lbl_neg : lbl_oob, Pred::sp(kSpA));
    p.s_cmp_geq_i32(kSpA, kSIdx, bound_reg);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
  } else {
    // Little-endian int64 stored as {2, N} INT32: lo at {0, r}, hi at {1, r}.
    p.set_indx_imm(i_idx, 0x01u, 0u);
    p.set_indx(i_idx, 0x02u, r_reg);
    p.gen_addr(ad0, idx_tid, i_idx);
    p.set_indx_imm(i_idx, 0x01u, 1u);
    p.gen_addr(ad1, idx_tid, i_idx);
    p.ld_g(kSIdx, ad0);
    p.ld_g(kSHi, ad1);
    p.s_cmp_less_i32(kSpA, kSHi, kSZero);
    p.jmpr(skip_negative ? lbl_neg : lbl_oob, Pred::sp(kSpA));
    p.s_cmp_eq_i32(kSpB, kSHi, kSZero);
    p.jmpr(lbl_oob, Pred::sp(kSpB, /*invert=*/true));
    p.s_cmp_less_i32(kSpA, kSIdx, kSZero);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
    p.s_cmp_geq_i32(kSpA, kSIdx, bound_reg);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
  }
}

// Emit 2D index load from `idx_tid` at (r_reg, c_reg):
//   !i64 -> {cols, rows} INT32 at {c, r}
//   i64  -> {2, cols, rows} INT32 at {0/1, c, r}
void emit_load_index_2d(VliwProgram& p, uint32_t idx_tid, SReg c_reg,
                        IReg i_idx, AdReg ad0, AdReg ad1, SReg bound_reg,
                        bool indices_are_i64, Label lbl_oob) {
  if (!indices_are_i64) {
    p.set_indx(i_idx, 0x01u, c_reg);
    p.gen_addr(ad0, idx_tid, i_idx);
    p.ld_g(kSIdx, ad0);
    p.s_cmp_less_i32(kSpA, kSIdx, kSZero);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
    p.s_cmp_geq_i32(kSpA, kSIdx, bound_reg);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
  } else {
    p.set_indx_imm(i_idx, 0x01u, 0u);
    p.set_indx(i_idx, 0x02u, c_reg);
    p.gen_addr(ad0, idx_tid, i_idx);
    p.set_indx_imm(i_idx, 0x01u, 1u);
    p.gen_addr(ad1, idx_tid, i_idx);
    p.ld_g(kSIdx, ad0);
    p.ld_g(kSHi, ad1);
    p.s_cmp_eq_i32(kSpB, kSHi, kSZero);
    p.jmpr(lbl_oob, Pred::sp(kSpB, /*invert=*/true));
    p.s_cmp_less_i32(kSpA, kSIdx, kSZero);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
    p.s_cmp_geq_i32(kSpA, kSIdx, bound_reg);
    p.jmpr(lbl_oob, Pred::sp(kSpA));
  }
}

uint32_t elems_per_vec_shift(uint32_t elems_per_vec) {
  if (elems_per_vec == 64u) return 6u;
  if (elems_per_vec == 128u) return 7u;
  if (elems_per_vec == 256u) return 8u;
  throw std::invalid_argument("Gaudi2VliwAsm: elems_per_vec must be 64, 128, or 256");
}

// Helper: branchless exact (val, idx) comparison merge inside VliwBlock for Top-K.
// Invalid/empty slots are represented by idx < 0 (-1).
// Deterministic smallest-index tie-breaking when values are equal.
struct ValIdx {
  VId val;
  VId key;  // Total-order signed int32 key (maps -Inf < finite < +Inf < canonical NaN)
  VId idx;
};

// Map any IEEE-754 FP32 value to a strictly total-ordered signed int32 key in
// (INT32_MIN, INT32_MAX): -0.0 -> +0.0, all NaNs -> 0x7fc00000 (> +Inf = 0x7f800000).
VId f32_to_total_order_i32(VliwBlock& b, VId val) {
  VId xabs = b.v_and_u32_imm(val, 0x7fffffffu);
  VId c_qnan = b.v_const_u32(0x7fc00000u, OpType::U32);
  VId c_zero = b.v_const_u32(0u, OpType::U32);
  VId v = b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, c_qnan, val);
  v = b.v_sel_bi(VpuOp::SelEq, OpType::U32, v, 0x80000000u, c_zero, v);
  VId neg_key = b.v_xor_u32_imm(v, 0x7fffffffu);
  return b.v_sel_bi(VpuOp::SelLess, OpType::I32, v, 0u, neg_key, v);
}

ValIdx merge_topk_pair(VliwBlock& b, ValIdx acc, ValIdx cand, bool largest) {
  VId v_zero = b.v_const_u32(0u, OpType::I32);
  VId v_one = b.v_const_u32(1u, OpType::I32);
  VId tie_win = b.v_sel(VpuOp::SelLess, OpType::I32, cand.idx, acc.idx, v_one, v_zero);
  VId eq_win = b.v_sel(VpuOp::SelEq, OpType::I32, cand.key, acc.key, tie_win, v_zero);
  VId val_win = b.v_sel(largest ? VpuOp::SelGrt : VpuOp::SelLess, OpType::I32,
                        cand.key, acc.key, v_one, eq_win);
  VId take_if_valid = b.v_sel_bi(VpuOp::SelLess, OpType::I32, acc.idx, 0u, v_one, val_win);
  VId take = b.v_sel_bi(VpuOp::SelLess, OpType::I32, cand.idx, 0u, v_zero, take_if_valid);
  VId out_v = b.v_sel_bi(VpuOp::SelEq, OpType::I32, take, 0u, acc.val, cand.val);
  VId out_k = b.v_sel_bi(VpuOp::SelEq, OpType::I32, take, 0u, acc.key, cand.key);
  VId out_i = b.v_sel_bi(VpuOp::SelEq, OpType::I32, take, 0u, acc.idx, cand.idx);
  return ValIdx{out_v, out_k, out_i};
}

}  // namespace

std::vector<uint8_t> emit_row_gather_vec_vliw(uint32_t elems_per_vec,
                                              bool indices_are_i64,
                                              bool skip_negative,
                                              bool check_oob) {
  const uint32_t shift = elems_per_vec_shift(elems_per_vec);
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = src {src_row_stride, num_src_rows}, T1 = indices, T2 = out {row_elems, num_out_rows}
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(2u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(2u, 1u));
  p.ld_mmio(kSBound, tensor_dim_mmio_addr(0u, 1u));
  p.s_mov_i32_imm(kSZero, 0u);
  if (check_oob) p.s_mov_i32_imm(kSOob, 0u);

  constexpr IReg kIEnd{2};
  constexpr IReg kIIdx{3};
  constexpr IReg kISrc{4};
  constexpr IReg kIOut{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 1u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 1u);

  p.s_min_i32(kSREnd, kSREnd, kSRows);
  p.s_shl_i32_imm(kSCBegin, kSCBegin, shift);
  p.s_shl_i32_imm(kSCEnd, kSCEnd, shift);
  p.s_min_i32(kSCEnd, kSCEnd, kSCols);

  p.set_indx_imm(kIIdx, 0x1fu, 0u);
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIOut, 0x1fu, 0u);

  constexpr VReg kVZero{0};
  constexpr VReg kVData{1};
  p.mov_vi(kVZero, 0u, OpType::I32);

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  const Label lbl_oob = p.create_label();
  const Label lbl_next = p.create_label();

  p.set_indx(kIOut, 0x02u, kLoopS0);
  emit_load_index_1d(p, 1u, kLoopS0, kIIdx, AdReg{0}, AdReg{1}, kSBound,
                     indices_are_i64, skip_negative, lbl_next, lbl_oob);

  // Valid row copy loop: src[idx, c] -> out[r, c]
  p.set_indx(kISrc, 0x02u, kSIdx);
  {
    const LoopHandle col_loop =
        p.loop_begin_rri(kSCBegin, kSCEnd, static_cast<int32_t>(elems_per_vec), LoopCmp::Lt);
    p.set_indx(kISrc, 0x01u, kLoopS1);
    p.set_indx(kIOut, 0x01u, kLoopS1);
    p.ld_tnsr(kVData, 0u, kISrc, ld_sw::kNone);
    p.st_tnsr(2u, kIOut, kVData, st_sw::kNone);
    p.loop_end(col_loop);
  }
  p.jmpr(lbl_next);

  // OOB row zero-fill loop: 0 -> out[r, c]
  p.bind(lbl_oob);
  if (check_oob) p.s_mov_i32_imm(kSOob, 1u);
  {
    const LoopHandle col_loop =
        p.loop_begin_rri(kSCBegin, kSCEnd, static_cast<int32_t>(elems_per_vec), LoopCmp::Lt);
    p.set_indx(kIOut, 0x01u, kLoopS1);
    p.st_tnsr(2u, kIOut, kVZero, st_sw::kNone);
    p.loop_end(col_loop);
  }

  p.bind(lbl_next);
  p.loop_end(row_loop);

  if (check_oob) emit_flush_oob_flag(p, 3u, kIIdx, kSRStart);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_row_gather_strided_i32_vliw(bool indices_are_i64,
                                                      bool skip_negative,
                                                      uint32_t rshift_i32,
                                                      bool check_oob) {
  if (rshift_i32 >= 32u) {
    throw std::invalid_argument("Gaudi2VliwAsm: rshift_i32 must be in [0, 31]");
  }
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // S0 = src_col_stride; T0 = src {src_row_stride, num_src_rows}, T1 = indices, T2 = out {row_elems, num_out_rows}
  constexpr SReg kSStride{0};
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(2u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(2u, 1u));
  p.ld_mmio(kSBound, tensor_dim_mmio_addr(0u, 1u));
  p.s_mov_i32_imm(kSZero, 0u);
  if (check_oob) p.s_mov_i32_imm(kSOob, 0u);

  constexpr IReg kIEnd{2};
  constexpr IReg kIIdx{3};
  constexpr IReg kISrc{4};
  constexpr IReg kIOut{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);
  p.s_min_i32(kSCEnd, kSCEnd, kSCols);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 1u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 1u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kIIdx, 0x1fu, 0u);
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIOut, 0x1fu, 0u);

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  const Label lbl_oob = p.create_label();
  const Label lbl_next = p.create_label();

  p.set_indx(kIOut, 0x02u, kLoopS0);
  emit_load_index_1d(p, 1u, kLoopS0, kIIdx, AdReg{0}, AdReg{1}, kSBound,
                     indices_are_i64, skip_negative, lbl_next, lbl_oob);

  p.set_indx(kISrc, 0x02u, kSIdx);
  p.s_mul_i32(kSSrcC, kSCBegin, kSStride);
  {
    const LoopHandle col_loop = p.loop_begin_rri(kSCBegin, kSCEnd, 1, LoopCmp::Lt);
    p.set_indx(kISrc, 0x01u, kSSrcC);
    p.set_indx(kIOut, 0x01u, kLoopS1);
    p.gen_addr(AdReg{0}, 0u, kISrc);
    p.gen_addr(AdReg{1}, 2u, kIOut);
    p.ld_g(kSTmp0, AdReg{0});
    if (rshift_i32 > 0u) {
      p.s_shr_i32_imm(kSTmp0, kSTmp0, rshift_i32);
    }
    p.st_g(AdReg{1}, kSTmp0);
    p.s_add_i32(kSSrcC, kSSrcC, kSStride);
    p.loop_end(col_loop);
  }
  p.jmpr(lbl_next);

  p.bind(lbl_oob);
  if (check_oob) p.s_mov_i32_imm(kSOob, 1u);
  {
    const LoopHandle col_loop = p.loop_begin_rri(kSCBegin, kSCEnd, 1, LoopCmp::Lt);
    p.set_indx(kIOut, 0x01u, kLoopS1);
    p.gen_addr(AdReg{1}, 2u, kIOut);
    p.st_g(AdReg{1}, kSZero);
    p.loop_end(col_loop);
  }

  p.bind(lbl_next);
  p.loop_end(row_loop);

  if (check_oob) emit_flush_oob_flag(p, 3u, kIIdx, kSRStart);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_row_scatter_vec_vliw(uint32_t elems_per_vec,
                                               bool indices_are_i64,
                                               bool fill_zero,
                                               bool check_oob) {
  const uint32_t shift = elems_per_vec_shift(elems_per_vec);
  const uint32_t idx_tid = fill_zero ? 0u : 1u;
  const uint32_t dst_tid = fill_zero ? 1u : 2u;
  const uint32_t oob_tid = fill_zero ? 2u : 3u;

  VliwProgram p;
  p.emit_prologue(kSTmp0);

  p.ld_mmio(kSCols, tensor_dim_mmio_addr(dst_tid, 0u));
  p.ld_mmio(kSBound, tensor_dim_mmio_addr(dst_tid, 1u));
  if (fill_zero) {
    p.ld_mmio(kSRows, tensor_dim_mmio_addr(idx_tid, indices_are_i64 ? 1u : 0u));
  } else {
    p.ld_mmio(kSRows, tensor_dim_mmio_addr(0u, 1u));
  }
  p.s_mov_i32_imm(kSZero, 0u);
  if (check_oob) p.s_mov_i32_imm(kSOob, 0u);

  constexpr IReg kIEnd{2};
  constexpr IReg kIIdx{3};
  constexpr IReg kISrc{4};
  constexpr IReg kIDst{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 1u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 1u);

  p.s_min_i32(kSREnd, kSREnd, kSRows);
  p.s_shl_i32_imm(kSCBegin, kSCBegin, shift);
  p.s_shl_i32_imm(kSCEnd, kSCEnd, shift);
  p.s_min_i32(kSCEnd, kSCEnd, kSCols);

  p.set_indx_imm(kIIdx, 0x1fu, 0u);
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIDst, 0x1fu, 0u);

  constexpr VReg kVData{0};
  if (fill_zero) {
    p.mov_vi(kVData, 0u, OpType::I32);
  }

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  const Label lbl_oob = p.create_label();
  const Label lbl_next = p.create_label();

  emit_load_index_1d(p, idx_tid, kLoopS0, kIIdx, AdReg{0}, AdReg{1}, kSBound,
                     indices_are_i64, /*skip_negative=*/false, lbl_oob, lbl_oob);

  if (!fill_zero) {
    p.set_indx(kISrc, 0x02u, kLoopS0);
  }
  p.set_indx(kIDst, 0x02u, kSIdx);
  {
    const LoopHandle col_loop =
        p.loop_begin_rri(kSCBegin, kSCEnd, static_cast<int32_t>(elems_per_vec), LoopCmp::Lt);
    if (!fill_zero) {
      p.set_indx(kISrc, 0x01u, kLoopS1);
      p.ld_tnsr(kVData, 0u, kISrc, ld_sw::kNone);
    }
    p.set_indx(kIDst, 0x01u, kLoopS1);
    p.st_tnsr(dst_tid, kIDst, kVData, st_sw::kNone);
    p.loop_end(col_loop);
  }

  if (check_oob) {
    p.jmpr(lbl_next);
    p.bind(lbl_oob);
    p.s_mov_i32_imm(kSOob, 1u);
    p.bind(lbl_next);
  } else {
    p.bind(lbl_oob);
  }
  p.loop_end(row_loop);

  if (check_oob) emit_flush_oob_flag(p, oob_tid, kIIdx, kSRStart);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_gather_dim1_vliw(bool indices_are_i64, bool check_oob) {
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = src {src_cols, rows}, T1 = indices ({out_cols, rows} or {2, out_cols, rows}), T2 = out {out_cols, rows}
  p.ld_mmio(kSBound, tensor_dim_mmio_addr(0u, 0u));
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(2u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(2u, 1u));
  p.s_mov_i32_imm(kSZero, 0u);
  if (check_oob) p.s_mov_i32_imm(kSOob, 0u);

  constexpr IReg kIEnd{2};
  constexpr IReg kIIdx{3};
  constexpr IReg kISrc{4};
  constexpr IReg kIOut{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);
  p.s_min_i32(kSCEnd, kSCEnd, kSCols);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 1u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 1u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kIIdx, 0x1fu, 0u);
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIOut, 0x1fu, 0u);

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.set_indx(kISrc, 0x02u, kLoopS0);
  p.set_indx(kIOut, 0x02u, kLoopS0);
  p.set_indx(kIIdx, indices_are_i64 ? 0x04u : 0x02u, kLoopS0);

  {
    const LoopHandle col_loop = p.loop_begin_rri(kSCBegin, kSCEnd, 1, LoopCmp::Lt);
    const Label lbl_oob = p.create_label();
    const Label lbl_done = p.create_label();

    p.set_indx(kIOut, 0x01u, kLoopS1);
    p.gen_addr(AdReg{2}, 2u, kIOut);
    emit_load_index_2d(p, 1u, kLoopS1, kIIdx, AdReg{0}, AdReg{1}, kSBound,
                       indices_are_i64, lbl_oob);

    p.set_indx(kISrc, 0x01u, kSIdx);
    p.gen_addr(AdReg{0}, 0u, kISrc);
    p.ld_g(kSTmp0, AdReg{0});
    p.st_g(AdReg{2}, kSTmp0);
    p.jmpr(lbl_done);

    p.bind(lbl_oob);
    if (check_oob) p.s_mov_i32_imm(kSOob, 1u);
    p.st_g(AdReg{2}, kSZero);

    p.bind(lbl_done);
    p.loop_end(col_loop);
  }

  p.loop_end(row_loop);
  if (check_oob) emit_flush_oob_flag(p, 3u, kIIdx, kSRStart);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_scatter_dim1_vliw(bool indices_are_i64, bool fill_scalar,
                                            bool check_oob, bool data_is_i64) {
  const uint32_t idx_tid = fill_scalar ? 0u : 1u;
  const uint32_t dst_tid = fill_scalar ? 1u : 2u;
  const uint32_t oob_tid = fill_scalar ? 2u : 3u;

  VliwProgram p;
  p.emit_prologue(kSTmp0);

  constexpr SReg kSScalarLo{0};
  constexpr SReg kSScalarHi{1};
  p.ld_mmio(kSBound, tensor_dim_mmio_addr(dst_tid, data_is_i64 ? 1u : 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(dst_tid, data_is_i64 ? 2u : 1u));
  // ALWAYS read loop column count from `indices` so `src` may have wider row stride (`src_cols >= idx_cols`).
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(idx_tid, indices_are_i64 ? 1u : 0u));
  p.s_mov_i32_imm(kSZero, 0u);
  if (check_oob) p.s_mov_i32_imm(kSOob, 0u);

  constexpr IReg kIEnd{2};
  constexpr IReg kIIdx{3};
  constexpr IReg kISrc{4};
  constexpr IReg kIDst{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kIIdx, 0x1fu, 0u);
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIDst, 0x1fu, 0u);

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  if (!fill_scalar) {
    p.set_indx(kISrc, data_is_i64 ? 0x04u : 0x02u, kLoopS0);
  }
  p.set_indx(kIDst, data_is_i64 ? 0x04u : 0x02u, kLoopS0);
  p.set_indx(kIIdx, indices_are_i64 ? 0x04u : 0x02u, kLoopS0);

  {
    const LoopHandle col_loop = p.loop_begin_iri(0, kSCols, 1, LoopCmp::Lt);
    const Label lbl_oob = p.create_label();
    const Label lbl_next = p.create_label();

    emit_load_index_2d(p, idx_tid, kLoopS1, kIIdx, AdReg{0}, AdReg{1}, kSBound,
                       indices_are_i64, lbl_oob);

    if (!data_is_i64) {
      p.set_indx(kIDst, 0x01u, kSIdx);
      p.gen_addr(AdReg{2}, dst_tid, kIDst);
      if (fill_scalar) {
        p.st_g(AdReg{2}, kSScalarLo);
      } else {
        p.set_indx(kISrc, 0x01u, kLoopS1);
        p.gen_addr(AdReg{0}, 0u, kISrc);
        p.ld_g(kSTmp0, AdReg{0});
        p.st_g(AdReg{2}, kSTmp0);
      }
    } else {
      // Exact 64-bit data scatter via {2, cols, rows} INT32 pairs (zero high-word truncation).
      p.set_indx(kIDst, 0x02u, kSIdx);
      if (fill_scalar) {
        p.set_indx_imm(kIDst, 0x01u, 0u);
        p.gen_addr(AdReg{2}, dst_tid, kIDst);
        p.st_g(AdReg{2}, kSScalarLo);
        p.set_indx_imm(kIDst, 0x01u, 1u);
        p.gen_addr(AdReg{2}, dst_tid, kIDst);
        p.st_g(AdReg{2}, kSScalarHi);
      } else {
        p.set_indx(kISrc, 0x02u, kLoopS1);
        p.set_indx_imm(kISrc, 0x01u, 0u);
        p.gen_addr(AdReg{0}, 0u, kISrc);
        p.ld_g(kSTmp0, AdReg{0});
        p.set_indx_imm(kISrc, 0x01u, 1u);
        p.gen_addr(AdReg{0}, 0u, kISrc);
        p.ld_g(kSTmp1, AdReg{0});

        p.set_indx_imm(kIDst, 0x01u, 0u);
        p.gen_addr(AdReg{2}, dst_tid, kIDst);
        p.st_g(AdReg{2}, kSTmp0);
        p.set_indx_imm(kIDst, 0x01u, 1u);
        p.gen_addr(AdReg{2}, dst_tid, kIDst);
        p.st_g(AdReg{2}, kSTmp1);
      }
    }

    if (check_oob) {
      p.jmpr(lbl_next);
      p.bind(lbl_oob);
      p.s_mov_i32_imm(kSOob, 1u);
      p.bind(lbl_next);
    } else {
      p.bind(lbl_oob);
    }
    p.loop_end(col_loop);
  }

  p.loop_end(row_loop);
  if (check_oob) emit_flush_oob_flag(p, oob_tid, kIIdx, kSRStart);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_cumsum_last_dim_vliw(DType dtype, bool exclusive) {
  if (dtype != DType::INT32 && dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("Gaudi2VliwAsm: cumsum supports INT32, FP32, or BF16");
  }
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = in {cols, rows}, T1 = out {cols, rows} (may alias T0)
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(0u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(0u, 1u));

  constexpr IReg kIEnd{2};
  constexpr IReg kICoord{3};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kICoord, 0x1fu, 0u);
  if (dtype == DType::BF16) {
    p.s_mov_i32_imm(kSHi, 0x7f800000u);
  }

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.set_indx(kICoord, 0x02u, kLoopS0);
  p.s_mov_i32_imm(kSAcc, 0u);

  auto emit_store_bf16 = [&](AdReg ad_dst, SReg src_f32) {
    // Round FP32 -> BF16 (RTNE) cleanly in SPU without clobbering `src_f32`;
    // preserve NaN as canonical BF16 qNaN (0x7fc0) instead of overflowing to -0.0 / +Inf.
    p.s_shr_u32_imm(kSTmp1, src_f32, 16u);
    p.s_and_i32_imm(kSTmp1, kSTmp1, 1u);
    p.s_add_i32_imm(kSTmp2, src_f32, 0x7fff);
    p.s_add_i32(kSTmp2, kSTmp2, kSTmp1);
    p.s_shr_u32_imm(kSTmp2, kSTmp2, 16u);
    p.s_and_i32_imm(kSTmp1, src_f32, 0x7fffffffu);
    p.s_cmp_less_i32(kSpA, kSHi, kSTmp1);  // NaN iff 0x7f800000 < abs_bits
    p.s_mov_i32_imm(kSTmp2, 0x7fc0u, Pred::sp(kSpA));
    p.st_g(ad_dst, kSTmp2);
  };

  {
    const LoopHandle col_loop = p.loop_begin_iri(0, kSCols, 1, LoopCmp::Lt);
    p.set_indx(kICoord, 0x01u, kLoopS1);
    p.gen_addr(AdReg{0}, 0u, kICoord);
    p.gen_addr(AdReg{1}, 1u, kICoord);
    // Always load before storing so exact in-place (`out == in`) is 100% safe.
    p.ld_g(kSTmp0, AdReg{0});

    if (dtype == DType::INT32) {
      if (exclusive) {
        p.st_g(AdReg{1}, kSAcc);
        p.s_add_i32(kSAcc, kSAcc, kSTmp0);
      } else {
        p.s_add_i32(kSAcc, kSAcc, kSTmp0);
        p.st_g(AdReg{1}, kSAcc);
      }
    } else if (dtype == DType::FP32) {
      if (exclusive) {
        p.st_g(AdReg{1}, kSAcc);
        p.s_add_f32(kSAcc, kSAcc, kSTmp0);
      } else {
        p.s_add_f32(kSAcc, kSAcc, kSTmp0);
        p.st_g(AdReg{1}, kSAcc);
      }
    } else {  // DType::BF16
      p.s_convert_bf16_to_f32(kSTmp0, kSTmp0);
      if (exclusive) {
        emit_store_bf16(AdReg{1}, kSAcc);
        p.s_add_f32(kSAcc, kSAcc, kSTmp0);
      } else {
        p.s_add_f32(kSAcc, kSAcc, kSTmp0);
        emit_store_bf16(AdReg{1}, kSAcc);
      }
    }
    p.loop_end(col_loop);
  }

  p.loop_end(row_loop);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_cummax_last_dim_vliw(DType dtype) {
  if (dtype != DType::INT32 && dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("Gaudi2VliwAsm: cummax supports INT32, FP32, or BF16");
  }
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = in {cols, rows}, T1 = out_values {cols, rows} (may alias T0),
  // T2 = out_indices {cols, rows} INT32.
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(0u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(0u, 1u));
  p.s_mov_i32_imm(kSZero, 0u);
  if (dtype != DType::INT32) {
    p.s_mov_i32_imm(kSBound, 0x80000000u);
    p.s_mov_i32_imm(kSCBegin, 0x7f800000u);
  }

  constexpr IReg kIEnd{2};
  constexpr IReg kICoord{3};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kICoord, 0x1fu, 0u);

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.set_indx(kICoord, 0x02u, kLoopS0);
  p.s_mov_i32_imm(kSIdx, 0u);
  if (dtype == DType::INT32) {
    p.s_mov_i32_imm(kSAcc, 0x80000000u);  // INT32_MIN: any int32 is >= INT32_MIN at c=0
  } else {
    p.s_mov_i32_imm(kSAcc, 0u);
    p.s_mov_i32_imm(kSHi, 0x80000000u);   // strictly less than -Inf ordered key (0x80800000)
    p.s_mov_i32_imm(kSCEnd, 0u);          // acc_is_nan = 0
  }

  {
    const LoopHandle col_loop = p.loop_begin_iri(0, kSCols, 1, LoopCmp::Lt);
    p.set_indx(kICoord, 0x01u, kLoopS1);
    p.gen_addr(AdReg{0}, 0u, kICoord);
    p.gen_addr(AdReg{1}, 1u, kICoord);
    p.gen_addr(AdReg{2}, 2u, kICoord);
    p.ld_g(kSTmp0, AdReg{0});

    if (dtype == DType::INT32) {
      p.s_cmp_geq_i32(kSpA, kSTmp0, kSAcc);
      p.s_mov_i32(kSAcc, kSTmp0, Pred::sp(kSpA));
      p.s_mov_i32(kSIdx, kLoopS1, Pred::sp(kSpA));
      p.st_g(AdReg{1}, kSAcc);
      p.st_g(AdReg{2}, kSIdx);
    } else {
      const Label lbl_update = p.create_label();
      const Label lbl_store = p.create_label();
      p.s_cmp_eq_i32(kSpB, kSCEnd, kSZero);
      p.jmpr(lbl_store, Pred::sp(kSpB, true));

      if (dtype == DType::BF16) {
        p.s_convert_bf16_to_f32(kSTmp1, kSTmp0);
      } else {
        p.s_mov_i32(kSTmp1, kSTmp0);
      }
      p.s_and_i32_imm(kSTmp2, kSTmp1, 0x7fffffffu);
      p.s_cmp_less_i32(kSpA, kSCBegin, kSTmp2);  // cur is NaN iff 0x7f800000 < abs_bits
      p.s_mov_i32_imm(kSSrcC, 0u);
      p.s_mov_i32_imm(kSSrcC, 1u, Pred::sp(kSpA));
      p.jmpr(lbl_update, Pred::sp(kSpA));

      // Order-preserving signed int32 key for finite / +/-Inf IEEE-754 float (-0.0 == +0.0 == 0).
      p.s_cmp_less_i32(kSpA, kSTmp1, kSZero);
      p.s_sub_i32(kSTmp1, kSBound, kSTmp1, Pred::sp(kSpA));
      p.s_cmp_geq_i32(kSpA, kSTmp1, kSHi);
      p.jmpr(lbl_store, Pred::sp(kSpA, true));

      p.bind(lbl_update);
      p.s_mov_i32(kSAcc, kSTmp0);
      p.s_mov_i32(kSHi, kSTmp1);
      p.s_mov_i32(kSIdx, kLoopS1);
      p.s_mov_i32(kSCEnd, kSSrcC);

      p.bind(lbl_store);
      p.st_g(AdReg{1}, kSAcc);
      p.st_g(AdReg{2}, kSIdx);
    }
    p.loop_end(col_loop);
  }

  p.loop_end(row_loop);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_row_topk_vliw(DType dtype, bool largest) {
  if (dtype != DType::FP32 && dtype != DType::BF16) {
    throw std::invalid_argument("Gaudi2VliwAsm: row_topk supports FP32 or BF16");
  }
  VliwProgram p;
  VrfPool pool;
  p.emit_prologue(kSTmp0);

  // T0 = in {cols, rows}, T1 = out_values {k, rows}, T2 = out_indices {k, rows} INT32
  p.ld_mmio(kSCols, tensor_dim_mmio_addr(0u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(0u, 1u));
  p.ld_mmio(kSK, tensor_dim_mmio_addr(2u, 0u));

  constexpr IReg kIEnd{2};
  constexpr IReg kIInLo{3};
  constexpr IReg kIInHi{4};
  constexpr IReg kIOut{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kIInLo, 0x1fu, 0u);
  p.set_indx_imm(kIInHi, 0x1fu, 0u);
  p.set_indx_imm(kIOut, 0x1fu, 0u);

  // 4 pinned VRFs for 64-lane IDs & 0-LUT butterfly reduction masks.
  const ReduceMasks rmasks = emit_reduce_masks_init(p, pool, /*need_reduce=*/true);

  // 5 pinned VRFs for cross-loop Top-K state (leaves 23 free VRFs -> 0 VLM spills!).
  const VReg v_acc_val = pool.alloc_pinned();
  const VReg v_acc_key = pool.alloc_pinned();
  const VReg v_acc_idx = pool.alloc_pinned();
  const VReg v_prev_key = pool.alloc_pinned();
  const VReg v_prev_idx = pool.alloc_pinned();

  // Strictly outside all valid total-order keys (INT32_MIN < key < INT32_MAX):
  // admits every finite, +/-Inf, and NaN without ever leaving idx == -1.
  const uint32_t init_prev_key = largest ? 0x7fffffffu : 0x80000000u;

  // Outer loop: r in [r_start, r_end) (kLoopS0)
  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.set_indx(kIInLo, 0x02u, kLoopS0);
  if (dtype == DType::FP32) {
    p.set_indx(kIInHi, 0x02u, kLoopS0);
  }
  p.set_indx(kIOut, 0x02u, kLoopS0);

  p.mov_vi(v_prev_key, init_prev_key, OpType::I32);
  p.mov_vi(v_prev_idx, 0xffffffffu, OpType::I32);

  // Middle loop: j in [0, k) (kLoopS1)
  const LoopHandle k_loop = p.loop_begin_iri(0, kSK, 1, LoopCmp::Lt);
  p.mov_vi(v_acc_val, 0u, OpType::F32);
  p.mov_vi(v_acc_key, 0u, OpType::I32);
  p.mov_vi(v_acc_idx, 0xffffffffu, OpType::I32);

  // Inner loop: c in [0, cols) step 128 (kLoopS2)
  {
    const LoopHandle col_loop = p.loop_begin_iri(0, kSCols, 128, LoopCmp::Lt);
    VliwBlock blk;
    blk.set_indx(kIInLo, 0x01u, kLoopS2);
    VPair vals{};
    if (dtype == DType::BF16) {
      vals = blk.v_convert_bf16_to_f32_all(blk.ld_tnsr(0u, kIInLo, ld_sw::kUnpack));
    } else {
      blk.s_add_i32_imm(kSTmp1, kLoopS2, 64);
      blk.set_indx(kIInHi, 0x01u, kSTmp1);
      vals.lo = blk.ld_tnsr(0u, kIInLo, ld_sw::kNone);
      vals.hi = blk.ld_tnsr(0u, kIInHi, ld_sw::kNone);
    }

    VId idx_lo = blk.v_add_i32_s(blk.bind_vreg(rmasks.lane_id), kLoopS2);
    VId idx_hi = blk.v_add_i32_imm(idx_lo, 64);
    VId pk = blk.bind_vreg(v_prev_key);
    VId pi = blk.bind_vreg(v_prev_idx);
    VId v_neg1 = blk.v_const_u32(0xffffffffu, OpType::I32);
    VId v_zero = blk.v_const_u32(0u, OpType::I32);
    VId v_one = blk.v_const_u32(1u, OpType::I32);

    auto filter_and_merge = [&](ValIdx cur, VId val, VId idx) -> ValIdx {
      // 1. Bounds check: idx < cols
      VId cand_i = blk.v_sel_s(VpuOp::SelLess, OpType::I32, idx, kSCols, idx, v_neg1);
      VId key = f32_to_total_order_i32(blk, val);
      // 2. Monotonic total-order threshold eligibility vs (prev_key, prev_idx):
      //    largest  : (key < prev_key) || (key == prev_key && cand_i > prev_idx)
      //    smallest : (key > prev_key) || (key == prev_key && cand_i > prev_idx)
      VId gt_pi = blk.v_sel(VpuOp::SelGrt, OpType::I32, cand_i, pi, v_one, v_zero);
      VId eq_ok = blk.v_sel(VpuOp::SelEq, OpType::I32, key, pk, gt_pi, v_zero);
      VId ok = blk.v_sel(largest ? VpuOp::SelLess : VpuOp::SelGrt, OpType::I32,
                         key, pk, v_one, eq_ok);
      cand_i = blk.v_sel_bi(VpuOp::SelEq, OpType::I32, ok, 0u, v_neg1, cand_i);
      return merge_topk_pair(blk, cur, ValIdx{val, key, cand_i}, largest);
    };

    ValIdx acc{blk.bind_vreg(v_acc_val), blk.bind_vreg(v_acc_key), blk.bind_vreg(v_acc_idx)};
    acc = filter_and_merge(acc, vals.lo, idx_lo);
    acc = filter_and_merge(acc, vals.hi, idx_hi);
    blk.export_to_vreg(v_acc_val, acc.val);
    blk.export_to_vreg(v_acc_key, acc.key);
    blk.export_to_vreg(v_acc_idx, acc.idx);
    blk.emit_to(p, pool);
    p.loop_end(col_loop);
  }

  // 6-step 0-LUT horizontal butterfly argmax/argmin across all 64 lanes,
  // broadcasting exact (best_val, best_idx) to all 64 lanes, then storing at {j, r}.
  {
    VliwBlock b_red;
    ValIdx cur{b_red.bind_vreg(v_acc_val), b_red.bind_vreg(v_acc_key), b_red.bind_vreg(v_acc_idx)};

    // Step 1: swap dual-groups (1,0,3,2)
    cur = merge_topk_pair(
        b_red, cur,
        ValIdx{b_red.v_mov_dg_all(cur.val, 1, 0, 3, 2, 3, 3, 3, 3),
               b_red.v_mov_dg_all(cur.key, 1, 0, 3, 2, 3, 3, 3, 3),
               b_red.v_mov_dg_all(cur.idx, 1, 0, 3, 2, 3, 3, 3, 3)},
        largest);
    // Step 2: swap dual-group halves (2,3,0,1)
    cur = merge_topk_pair(
        b_red, cur,
        ValIdx{b_red.v_mov_dg_all(cur.val, 2, 3, 0, 1, 3, 3, 3, 3),
               b_red.v_mov_dg_all(cur.key, 2, 3, 0, 1, 3, 3, 3, 3),
               b_red.v_mov_dg_all(cur.idx, 2, 3, 0, 1, 3, 3, 3, 3)},
        largest);
    // Step 3: swap 8-lane groups inside each 16-lane dual-group
    cur = merge_topk_pair(
        b_red, cur,
        ValIdx{b_red.v_mov_g(cur.val, 0x3u, 0xfu),
               b_red.v_mov_g(cur.key, 0x3u, 0xfu),
               b_red.v_mov_g(cur.idx, 0x3u, 0xfu)},
        largest);
    // Steps 4-6: XOR 1, 2, 4 within each 8-lane group
    for (VReg shuf : {rmasks.shuf1, rmasks.shuf2, rmasks.shuf4}) {
      VId sv = b_red.bind_vreg(shuf);
      cur = merge_topk_pair(
          b_red, cur,
          ValIdx{b_red.v_shuffle_f32(cur.val, sv),
                 b_red.v_shuffle_f32(cur.key, sv),
                 b_red.v_shuffle_f32(cur.idx, sv)},
          largest);
    }

    // Store broadcast (best_val, best_idx) to {j, r} (clipped at dim0 = k; j+1 overwrites tail).
    b_red.set_indx(kIOut, 0x01u, kLoopS1);
    if (dtype == DType::BF16) {
      VId pk = b_red.v_convert_f32_to_bf16_all(cur.val, cur.val);
      b_red.st_tnsr(1u, kIOut, pk, st_sw::kPack);
    } else {
      b_red.st_tnsr(1u, kIOut, cur.val, st_sw::kNone);
    }
    b_red.st_tnsr(2u, kIOut, cur.idx, st_sw::kNone);

    // Update threshold for iteration j + 1 (already broadcast across all 64 lanes!).
    b_red.export_to_vreg(v_prev_key, cur.key);
    b_red.export_to_vreg(v_prev_idx, cur.idx);
    b_red.emit_to(p, pool);
  }

  p.loop_end(k_loop);
  p.loop_end(row_loop);

  pool.check_no_temp_leaks();
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_dynamic_kv_pred_lines_vliw() {
  VliwProgram p;
  // T0 = seq_len {1} INT32, T1 = pred_lines {64, num_pred_lines} INT32.
  // SRFs: S0 = tile_k, S1 = max_kv_len, S2 = n_pred_tiles (= n_kv - 1), S3 = num_pred_lines.
  constexpr SReg kSTileK{0}, kSMaxKv{1}, kSNPred{2}, kSNLines{3};
  constexpr SReg kSEffLen{4}, kSActive{5}, kSStart{6}, kSNKv{7}, kSBaseKt{8};
  constexpr SpReg kSpLt{1};
  constexpr IReg kICoord{2};

  p.set_indx_imm(kICoord, 0x1fu, 0u);
  p.gen_addr(AdReg{0}, 0u, kICoord);
  p.ld_g(kSEffLen, AdReg{0});
  p.s_max_i32_imm(kSEffLen, kSEffLen, 0);
  p.s_min_i32(kSEffLen, kSEffLen, kSMaxKv);

  p.s_mov_i32_imm(kSActive, 0u);
  p.s_mov_i32_imm(kSStart, 0u);
  p.s_add_i32_imm(kSNKv, kSNPred, 1);
  {
    const LoopHandle cnt_loop = p.loop_begin_iri(0, kSNKv, 1, LoopCmp::Lt);
    p.s_cmp_less_i32(kSpLt, kSStart, kSEffLen);
    p.s_add_i32_imm(kSActive, kSActive, 1, Pred::sp(kSpLt));
    p.s_add_i32(kSStart, kSStart, kSTileK);
    p.loop_end(cnt_loop);
  }

  constexpr VReg kVZero{0}, kVOne{1}, kVLid{2}, kVOff{3}, kVPair{4}, kVComp{5}, kVInRng{6};
  constexpr VReg kVKt{7}, kVAct{8}, kVNotAct{9}, kVSlot{10}, kVValid{11}, kVLine{12};
  p.mov_vi(kVZero, 0u, OpType::U32);
  p.mov_vi(kVOne, 1u, OpType::U32);
  p.v_read_lane_id_32(kVLid);
  p.v_sub_i32_imm(kVOff, kVLid, 3);
  p.v_shr_u32_imm(kVPair, kVOff, 1u);
  p.v_and_u32_imm(kVComp, kVOff, 1u);
  // Lanes [3..30] <=> unsigned(lane - 3) < 28 (keeps slots 0..2 and 31..63 strictly 0).
  p.v_sel_bi(VpuOp::SelLess, OpType::U32, kVInRng, kVOff, 28u, kVOne, kVZero);

  p.s_mov_i32_imm(kSBaseKt, 1u);
  {
    const LoopHandle line_loop = p.loop_begin_iri(0, kSNLines, 1, LoopCmp::Lt);
    p.set_indx(kICoord, 0x02u, kLoopS0);
    p.v_add_i32_s(kVKt, kVPair, kSBaseKt);
    p.v_sel_s(VpuOp::SelLess, OpType::I32, kVAct, kVKt, kSActive, kVOne, kVZero);
    p.v_sub_i32(kVNotAct, kVOne, kVAct);
    p.v_sel(VpuOp::SelEq, OpType::U32, kVSlot, kVComp, kVZero, kVAct, kVNotAct);
    p.v_sel_s(VpuOp::SelLeq, OpType::I32, kVValid, kVKt, kSNPred, kVSlot, kVZero);
    p.v_sel(VpuOp::SelEq, OpType::U32, kVLine, kVInRng, kVOne, kVValid, kVZero);
    p.st_tnsr(1u, kICoord, kVLine);
    p.s_add_i32_imm(kSBaseKt, kSBaseKt, 14);
    p.loop_end(line_loop);
  }
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_arange_vliw(bool is_i64) {
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = out {words} INT32. SRFs: S0=start_lo, S1=step_lo, S2=start_hi, S3=step_hi.
  constexpr SReg kSStartLo{0}, kSStepLo{1}, kSStartHi{2}, kSStepHi{3};
  constexpr IReg kIEnd{2}, kIOut{3};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.set_indx_imm(kIOut, 0x1fu, 0u);

  constexpr VReg kVLanes{0};
  p.v_read_lane_id_32(kVLanes);

  if (!is_i64) {
    constexpr VReg kVI{1}, kVOut{4};
    constexpr DReg kDProd{2};
    const LoopHandle blk_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
    p.s_shl_i32_imm(kSTmp0, kLoopS0, 6u);
    p.set_indx(kIOut, 0x01u, kSTmp0);
    p.v_add_i32_s(kVI, kVLanes, kSTmp0);
    p.v_mul_u32_d_s(kDProd, kVI, kSStepLo);
    p.v_add_i32_s(kVOut, kDProd.lo(), kSStartLo);
    p.st_tnsr(0u, kIOut, kVOut);
    p.loop_end(blk_loop);
  } else {
    // Adjacent lanes (2k, 2k+1) emit little-endian (lo32, hi32) of element i = (lanes + word) >> 1.
    constexpr VReg kVOdd{1}, kVZero{6}, kVOne{7}, kVI{8}, kVLo{9}, kVCarry{10}, kVHi{11}, kVOut{12};
    constexpr DReg kDProd0{2}, kDProd1{4};
    p.v_and_u32_imm(kVOdd, kVLanes, 1u);
    p.mov_vi(kVZero, 0u, OpType::U32);
    p.mov_vi(kVOne, 1u, OpType::U32);

    const LoopHandle blk_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
    p.s_shl_i32_imm(kSTmp0, kLoopS0, 6u);
    p.set_indx(kIOut, 0x01u, kSTmp0);
    p.v_add_i32_s(kVI, kVLanes, kSTmp0);
    p.v_shr_u32_imm(kVI, kVI, 1u);
    // Exact 64-bit unsigned product (mod 2^64 == signed product for all 64-bit strides).
    p.v_mul_u32_d_s(kDProd0, kVI, kSStepLo);
    p.v_mul_u32_d_s(kDProd1, kVI, kSStepHi);
    p.v_add_i32_s(kVLo, kDProd0.lo(), kSStartLo);
    p.v_sel_s(VpuOp::SelLess, OpType::U32, kVCarry, kVLo, kSStartLo, kVOne, kVZero);
    p.v_add_i32(kVHi, kDProd0.hi(), kDProd1.lo());
    p.v_add_i32_s(kVHi, kVHi, kSStartHi);
    p.v_add_i32(kVHi, kVHi, kVCarry);
    p.v_sel_bi(VpuOp::SelEq, OpType::U32, kVOut, kVOdd, 0u, kVLo, kVHi);
    p.st_tnsr(0u, kIOut, kVOut);
    p.loop_end(blk_loop);
  }

  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_index_cast_vliw(bool widen) {
  VliwProgram p;
  VrfPool pool;
  p.emit_prologue(kSTmp0);

  // T0 = src {in_words} INT32, T1 = dst {out_words} INT32.
  constexpr IReg kIEnd{2}, kIP{3}, kIQ{4}, kIR{5};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.set_indx_imm(kIP, 0x1fu, 0u);
  p.set_indx_imm(kIQ, 0x1fu, 0u);
  p.set_indx_imm(kIR, 0x1fu, 0u);

  const VReg v_lanes = pool.alloc_pinned();
  const VReg v_shuf = pool.alloc_pinned();
  const VReg v_sel_a = pool.alloc_pinned();
  const VReg v_sel_b = widen ? pool.alloc_pinned() : VReg{0};
  p.v_read_lane_id_32(v_lanes);

  {
    const DReg d_tmp = pool.alloc_temp_pair();
    const VReg v_t = pool.alloc_temp();
    if (widen) {
      // dup = (128 + ((lanes & 15) >> 1)) * 0x01010101
      p.v_and_u32_imm(v_t, v_lanes, 15u);
      p.v_shr_u32_imm(v_t, v_t, 1u);
      p.v_add_u32_imm(v_t, v_t, 128u);
      p.v_mul_i32_d_imm(d_tmp, v_t, 0x01010101u);
      p.mov_vv(v_shuf, d_tmp.lo());
      p.v_and_u32_imm(v_sel_a, v_lanes, 16u);
      p.v_and_u32_imm(v_sel_b, v_lanes, 1u);
    } else {
      // even = (128 + ((lanes & 3) << 1)) * 0x01010101
      p.v_and_u32_imm(v_t, v_lanes, 3u);
      p.v_shl_i32_imm(v_t, v_t, 1u);
      p.v_add_u32_imm(v_t, v_t, 128u);
      p.v_mul_i32_d_imm(d_tmp, v_t, 0x01010101u);
      p.mov_vv(v_shuf, d_tmp.lo());
      p.v_and_u32_imm(v_sel_a, v_lanes, 4u);
    }
    pool.free(v_t);
    pool.free_pair(d_tmp);
  }

  const LoopHandle t_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.s_shl_i32_imm(kSTmp0, kLoopS0, 6u);   // 64 * t
  p.s_shl_i32_imm(kSTmp1, kLoopS0, 7u);   // 128 * t
  p.s_add_i32_imm(kSTmp2, kSTmp1, 64);    // 128 * t + 64
  p.set_indx(kIP, 0x01u, kSTmp0);
  p.set_indx(kIQ, 0x01u, kSTmp1);
  p.set_indx(kIR, 0x01u, kSTmp2);

  VliwBlock blk;
  const VId shuf = blk.bind_vreg(v_shuf);
  const VId sel_a = blk.bind_vreg(v_sel_a);
  if (widen) {
    const VId sel_b = blk.bind_vreg(v_sel_b);
    const VId v = blk.ld_tnsr(0u, kIP);
    const VId a = blk.v_mov_dg_all(v, 0, 0, 1, 1, 3, 3, 3, 3);
    const VId b = blk.v_mov_dg_all(v, 2, 2, 3, 3, 3, 3, 3, 3);
    auto emit_extend = [&](VId pairs) -> VId {
      const VId sw = blk.v_mov_g(pairs, 0x3u, 0xfu);
      const VId src = blk.v_sel_bi(VpuOp::SelEq, OpType::U32, sel_a, 0u, pairs, sw);
      const VId lo = blk.v_shuffle_f32(src, shuf);
      const VId sign_bit = blk.v_shr_u32_imm(lo, 31u);
      const VId hi = blk.v_sub_i32(blk.v_const_u32(0u, OpType::I32), sign_bit);
      return blk.v_sel_bi(VpuOp::SelEq, OpType::U32, sel_b, 0u, lo, hi);
    };
    blk.st_tnsr(1u, kIQ, emit_extend(a));
    blk.st_tnsr(1u, kIR, emit_extend(b));
  } else {
    auto emit_low_words = [&](IReg coord) -> VId {
      const VId x = blk.ld_tnsr(0u, coord);
      const VId sw = blk.v_mov_g(x, 0x3u, 0xfu);
      const VId lo = blk.v_shuffle_f32(x, shuf);
      const VId hi = blk.v_shuffle_f32(sw, shuf);
      return blk.v_sel_bi(VpuOp::SelEq, OpType::U32, sel_a, 0u, lo, hi);
    };
    const VId a = emit_low_words(kIQ);
    const VId b = emit_low_words(kIR);
    VId v = blk.v_mov_dg_all(a, 0, 2, 0, 0, 1, 1, 0, 0);
    v = blk.v_mov_dg_all(a, 1, 3, 0, 0, 2, 2, 0, 0, 0xffffffffu, vpu_sw::kMovDgAll, v);
    v = blk.v_mov_dg_all(b, 0, 0, 0, 2, 0, 0, 1, 1, 0xffffffffu, vpu_sw::kMovDgAll, v);
    v = blk.v_mov_dg_all(b, 0, 0, 1, 3, 0, 0, 2, 2, 0xffffffffu, vpu_sw::kMovDgAll, v);
    blk.st_tnsr(1u, kIP, v);
  }
  blk.emit_to(p, pool);
  p.loop_end(t_loop);

  pool.check_no_temp_leaks();
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_bcast_row_u64_vliw(bool packed, uint32_t shift_2c) {
  if (packed && (shift_2c < 2u || shift_2c > 5u)) {
    throw std::invalid_argument("Gaudi2VliwAsm: bcast_row_u64 packed shift_2c must be in [2, 5]");
  }
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = src {2 * R} INT32, T1 = dst INT32. SRFs: S0 = R, S1 = C.
  constexpr SReg kSR{0}, kSC{1};
  constexpr IReg kIEnd{2}, kISrc{3}, kIDst{4};
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIDst, 0x1fu, 0u);

  constexpr VReg kVLanes{0}, kVOdd{1}, kVLo{2}, kVHi{3}, kVPair{4}, kVGrp{5}, kVOut{6};
  p.v_read_lane_id_32(kVLanes);
  p.v_and_u32_imm(kVOdd, kVLanes, 1u);

  if (packed) {
    const uint32_t p_shift = 6u - shift_2c;
    const int32_t P = static_cast<int32_t>(1u << p_shift);
    p.v_shr_u32_imm(kVGrp, kVLanes, shift_2c);
    // num_chunks = (R + P - 1) >> p_shift
    p.s_add_i32_imm(kSTmp0, kSR, P - 1);
    p.s_shr_i32_imm(kSTmp0, kSTmp0, p_shift);
    p.s_min_i32(kSREnd, kSREnd, kSTmp0);

    const LoopHandle ch_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
    p.s_shl_i32_imm(kSCBegin, kLoopS0, p_shift);  // r0 = ch * P
    p.s_sub_i32(kSCEnd, kSR, kSCBegin);           // R - r0
    p.s_min_i32_imm(kSCEnd, kSCEnd, P);           // lim = min(P, R - r0)
    p.mov_vi(kVOut, 0u, OpType::U32);
    {
      const LoopHandle p_loop = p.loop_begin_iri(0, kSCEnd, 1, LoopCmp::Lt);
      // Capture kLoopS1 at loop entry: reading HW loop counter %S33 in the loop tail
      // sees the pre-incremented next-iteration value on Gaudi2.
      p.s_mov_i32(kSTmp2, kLoopS1);
      p.s_add_i32(kSTmp0, kSCBegin, kLoopS1);
      p.s_shl_i32_imm(kSTmp0, kSTmp0, 1u);
      p.s_add_i32_imm(kSTmp1, kSTmp0, 1);
      p.set_indx(kISrc, 0x01u, kSTmp0);
      p.gen_addr(AdReg{0}, 0u, kISrc);
      p.set_indx(kISrc, 0x01u, kSTmp1);
      p.gen_addr(AdReg{1}, 0u, kISrc);
      p.ld_g(kSTmp0, AdReg{0});
      p.ld_g(kSTmp1, AdReg{1});
      p.mov_vs(kVLo, kSTmp0, OpType::U32);
      p.mov_vs(kVHi, kSTmp1, OpType::U32);
      p.v_sel_bi(VpuOp::SelEq, OpType::U32, kVPair, kVOdd, 0u, kVLo, kVHi);
      p.v_sel_s(VpuOp::SelEq, OpType::U32, kVOut, kVGrp, kSTmp2, kVPair, kVOut);
      p.loop_end(p_loop);
    }
    p.s_shl_i32_imm(kSTmp0, kLoopS0, 6u);
    p.set_indx(kIDst, 0x01u, kSTmp0);
    p.st_tnsr(1u, kIDst, kVOut);
    p.loop_end(ch_loop);
  } else {
    p.s_min_i32(kSREnd, kSREnd, kSR);
    p.s_shl_i32_imm(kSCols, kSC, 1u);  // row_words = C << 1

    const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
    p.s_shl_i32_imm(kSTmp0, kLoopS0, 1u);
    p.s_add_i32_imm(kSTmp1, kSTmp0, 1);
    p.set_indx(kISrc, 0x01u, kSTmp0);
    p.gen_addr(AdReg{0}, 0u, kISrc);
    p.set_indx(kISrc, 0x01u, kSTmp1);
    p.gen_addr(AdReg{1}, 0u, kISrc);
    p.ld_g(kSTmp0, AdReg{0});
    p.ld_g(kSTmp1, AdReg{1});
    p.mov_vs(kVLo, kSTmp0, OpType::U32);
    p.mov_vs(kVHi, kSTmp1, OpType::U32);
    p.v_sel_bi(VpuOp::SelEq, OpType::U32, kVPair, kVOdd, 0u, kVLo, kVHi);
    p.set_indx(kIDst, 0x02u, kLoopS0);
    {
      const LoopHandle col_loop = p.loop_begin_iri(0, kSCols, 64, LoopCmp::Lt);
      p.set_indx(kIDst, 0x01u, kLoopS1);
      p.st_tnsr(1u, kIDst, kVPair);
      p.loop_end(col_loop);
    }
    p.loop_end(row_loop);
  }

  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_moe_cast_bf16_to_f32_ovf_vliw() {
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = x_bf16 {H, T} BF16, T1 = ovf_group_meta {64, G} INT32, T2 = x_dst {H, T} FP32.
  constexpr IReg kIEnd{2}, kISrc{3}, kIDst0{4}, kIDst1{5};
  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kISrc, 0x01u, 63u);
  p.gen_addr(AdReg{0}, 1u, kISrc);
  p.ld_g(kSTmp0, AdReg{0});
  p.s_mov_i32_imm(kSZero, 0u);
  const Label lbl_done = p.create_label();
  p.s_cmp_less_i32(kSpA, kSZero, kSTmp0);
  p.jmpr(lbl_done, Pred::sp(kSpA, /*invert=*/true));  // exit when ovf_groups <= 0

  p.ld_mmio(kSCols, tensor_dim_mmio_addr(0u, 0u));
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(0u, 1u));
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.set_indx_imm(kISrc, 0x1fu, 0u);
  p.set_indx_imm(kIDst0, 0x1fu, 0u);
  p.set_indx_imm(kIDst1, 0x1fu, 0u);

  constexpr VReg kVIn{0};
  constexpr DReg kDOut{2};
  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.set_indx(kISrc, 0x02u, kLoopS0);
  p.set_indx(kIDst0, 0x02u, kLoopS0);
  p.set_indx(kIDst1, 0x02u, kLoopS0);
  {
    const LoopHandle col_loop = p.loop_begin_iri(0, kSCols, 128, LoopCmp::Lt);
    p.set_indx(kISrc, 0x01u, kLoopS1);
    p.set_indx(kIDst0, 0x01u, kLoopS1);
    p.s_add_i32_imm(kSTmp1, kLoopS1, 64);
    p.set_indx(kIDst1, 0x01u, kSTmp1);
    p.s_cmp_less_i32(kSpA, kSTmp1, kSCols);
    p.ld_tnsr(kVIn, 0u, kISrc, ld_sw::kUnpack);
    p.v_convert_bf16_to_f32_all(kDOut, kVIn);
    p.st_tnsr(2u, kIDst0, kDOut.lo(), st_sw::kNone);
    p.st_tnsr(2u, kIDst1, kDOut.hi(), st_sw::kNone, Pred::sp(kSpA));
    p.loop_end(col_loop);
  }
  p.loop_end(row_loop);

  p.bind(lbl_done);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_sram_pack_tile_bf16_vliw(uint32_t d_mode, bool src_is_nhd) {
  if (d_mode > 2u) {
    throw std::invalid_argument("Gaudi2VliwAsm: sram_pack_tile_bf16 d_mode must be 0, 1, or 2");
  }
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0 = src (HND {D,S,H} or NHD {D,H,S}) BF16, T1 = dst {D, pad_len, cur_H} BF16.
  // SRFs: S0 = seq_start, S1 = valid_len, S2 = head_offset.
  constexpr SReg kSSeqStart{0}, kSValidLen{1}, kSHeadOff{2};
  constexpr SReg kSTCopyEnd{14}, kSTZeroBeg{13}, kSHs{12}, kSSeq{11};
  constexpr IReg kIEnd{2}, kISrc0{3}, kIDst0{4}, kISrc1{5}, kIDst1{6};

  if (d_mode == 2u) {
    p.ld_mmio(kSCols, tensor_dim_mmio_addr(1u, 0u));  // d
  }
  p.ld_mmio(kSBound, tensor_dim_mmio_addr(1u, 1u));   // pad_len
  p.ld_mmio(kSRows, tensor_dim_mmio_addr(1u, 2u));    // heads

  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);  // t_beg
  p.s_mov_irf_dim(kSCEnd, kIEnd, 0u);         // t_end
  p.s_min_i32(kSCEnd, kSCEnd, kSBound);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 1u);  // h_beg
  p.s_mov_irf_dim(kSREnd, kIEnd, 1u);         // h_end
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  // Split [t_beg, t_end) into branchless copy [t_beg, min(t_end, valid_len))
  // and zero-pad [max(t_beg, valid_len), t_end).
  p.s_min_i32(kSTCopyEnd, kSCEnd, kSValidLen);
  p.s_max_i32(kSTZeroBeg, kSCBegin, kSValidLen);

  p.set_indx_imm(kISrc0, 0x1fu, 0u);
  p.set_indx_imm(kIDst0, 0x1fu, 0u);
  if (d_mode == 1u) {
    p.set_indx_imm(kISrc1, 0x1fu, 0u);
    p.set_indx_imm(kIDst1, 0x1fu, 0u);
    p.set_indx_imm(kISrc1, 0x01u, 128u);
    p.set_indx_imm(kIDst1, 0x01u, 128u);
  }

  constexpr VReg kVZero{0}, kV0{1}, kV1{2};
  p.mov_vi(kVZero, 0u, OpType::I32);

  const uint8_t head_mask = src_is_nhd ? 0x02u : 0x04u;
  const uint8_t seq_mask = src_is_nhd ? 0x04u : 0x02u;

  const LoopHandle h_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.s_add_i32(kSHs, kSHeadOff, kLoopS0);
  p.set_indx(kIDst0, 0x04u, kLoopS0);
  p.set_indx(kISrc0, head_mask, kSHs);
  if (d_mode == 1u) {
    p.set_indx(kIDst1, 0x04u, kLoopS0);
    p.set_indx(kISrc1, head_mask, kSHs);
  }

  if (d_mode == 0u) {
    {
      const LoopHandle t_copy = p.loop_begin_rri(kSCBegin, kSTCopyEnd, 1, LoopCmp::Lt);
      p.s_add_i32(kSSeq, kSSeqStart, kLoopS1);
      p.set_indx(kISrc0, seq_mask, kSSeq);
      p.set_indx(kIDst0, 0x02u, kLoopS1);
      p.ld_tnsr(kV0, 0u, kISrc0);
      p.st_tnsr(1u, kIDst0, kV0);
      p.loop_end(t_copy);
    }
    {
      const LoopHandle t_zero = p.loop_begin_rri(kSTZeroBeg, kSCEnd, 1, LoopCmp::Lt);
      p.set_indx(kIDst0, 0x02u, kLoopS1);
      p.st_tnsr(1u, kIDst0, kVZero);
      p.loop_end(t_zero);
    }
  } else if (d_mode == 1u) {
    {
      const LoopHandle t_copy = p.loop_begin_rri(kSCBegin, kSTCopyEnd, 1, LoopCmp::Lt);
      p.s_add_i32(kSSeq, kSSeqStart, kLoopS1);
      p.set_indx(kISrc0, seq_mask, kSSeq);
      p.set_indx(kISrc1, seq_mask, kSSeq);
      p.set_indx(kIDst0, 0x02u, kLoopS1);
      p.set_indx(kIDst1, 0x02u, kLoopS1);
      p.ld_tnsr(kV0, 0u, kISrc0);
      p.ld_tnsr(kV1, 0u, kISrc1);
      p.st_tnsr(1u, kIDst0, kV0);
      p.st_tnsr(1u, kIDst1, kV1);
      p.loop_end(t_copy);
    }
    {
      const LoopHandle t_zero = p.loop_begin_rri(kSTZeroBeg, kSCEnd, 1, LoopCmp::Lt);
      p.set_indx(kIDst0, 0x02u, kLoopS1);
      p.set_indx(kIDst1, 0x02u, kLoopS1);
      p.st_tnsr(1u, kIDst0, kVZero);
      p.st_tnsr(1u, kIDst1, kVZero);
      p.loop_end(t_zero);
    }
  } else {
    {
      const LoopHandle t_copy = p.loop_begin_rri(kSCBegin, kSTCopyEnd, 1, LoopCmp::Lt);
      p.s_add_i32(kSSeq, kSSeqStart, kLoopS1);
      p.set_indx(kISrc0, seq_mask, kSSeq);
      p.set_indx(kIDst0, 0x02u, kLoopS1);
      {
        const LoopHandle c_loop = p.loop_begin_iri(0, kSCols, 128, LoopCmp::Lt);
        p.set_indx(kISrc0, 0x01u, kLoopS2);
        p.set_indx(kIDst0, 0x01u, kLoopS2);
        p.ld_tnsr(kV0, 0u, kISrc0);
        p.st_tnsr(1u, kIDst0, kV0);
        p.loop_end(c_loop);
      }
      p.loop_end(t_copy);
    }
    {
      const LoopHandle t_zero = p.loop_begin_rri(kSTZeroBeg, kSCEnd, 1, LoopCmp::Lt);
      p.set_indx(kIDst0, 0x02u, kLoopS1);
      {
        const LoopHandle c_loop = p.loop_begin_iri(0, kSCols, 128, LoopCmp::Lt);
        p.set_indx(kIDst0, 0x01u, kLoopS2);
        p.st_tnsr(1u, kIDst0, kVZero);
        p.loop_end(c_loop);
      }
      p.loop_end(t_zero);
    }
  }

  p.loop_end(h_loop);
  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

std::vector<uint8_t> emit_argmax_finish_i32_vliw(bool wide) {
  VliwProgram p;
  p.emit_prologue(kSTmp0);

  // T0=maxima {1, parts, rows} FP32, T1=indices {1, parts, rows} INT32,
  // T2=nan_indices {1, parts, rows} INT32, T3=result {wide?2:1, rows} INT32.
  // S0 = parts.
  constexpr SReg kSParts{0};
  constexpr SReg kSMax{17}, kSNan{16}, kSIntMax{15}, kSVal{14}, kSCand{13}, kSNanCur{12};
  constexpr IReg kIEnd{2}, kIAt{3}, kIOut{4};

  p.ld_mmio(kSRows, tensor_dim_mmio_addr(3u, 1u));
  p.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
  p.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
  p.s_mov_irf_dim(kSREnd, kIEnd, 0u);
  p.s_min_i32(kSREnd, kSREnd, kSRows);

  p.s_mov_i32_imm(kSZero, 0u);
  p.s_mov_i32_imm(kSIntMax, 0x7fffffffu);
  p.set_indx_imm(kIAt, 0x1fu, 0u);
  p.set_indx_imm(kIOut, 0x1fu, 0u);

  const LoopHandle row_loop = p.loop_begin_rri(kSRStart, kSREnd, 1, LoopCmp::Lt);
  p.s_mov_i32_imm(kSMax, 0xff800000u);  // -inf
  p.s_mov_i32(kSIdx, kSIntMax);
  p.s_mov_i32(kSNan, kSIntMax);
  p.set_indx(kIAt, 0x04u, kLoopS0);
  {
    const LoopHandle part_loop = p.loop_begin_iri(0, kSParts, 1, LoopCmp::Lt);
    p.set_indx(kIAt, 0x02u, kLoopS1);
    p.gen_addr(AdReg{0}, 0u, kIAt);
    p.gen_addr(AdReg{1}, 1u, kIAt);
    p.gen_addr(AdReg{2}, 2u, kIAt);
    p.ld_g(kSVal, AdReg{0});
    p.ld_g(kSCand, AdReg{1});
    p.ld_g(kSNanCur, AdReg{2});
    // Branchless exact update: (val > max) || (val == max && cand < idx)
    p.s_cmp_grt_f32(kSpA, kSVal, kSMax);
    p.s_cmp_eq_f32(kSpB, kSVal, kSMax);
    p.s_cmp_less_i32(kSpB, kSCand, kSIdx, Pred::sp(kSpB));
    p.s_mov_i32(kSMax, kSVal, Pred::sp(kSpA));
    p.s_mov_i32(kSIdx, kSCand, Pred::sp(kSpA));
    p.s_mov_i32(kSIdx, kSCand, Pred::sp(kSpB));
    p.s_min_i32(kSNan, kSNan, kSNanCur);
    p.loop_end(part_loop);
  }
  p.s_cmp_eq_i32(kSpA, kSNan, kSIntMax);
  p.s_mov_i32(kSIdx, kSNan, Pred::sp(kSpA, /*invert=*/true));
  p.set_indx_imm(kIOut, 0x01u, 0u);
  p.set_indx(kIOut, 0x02u, kLoopS0);
  p.gen_addr(AdReg{0}, 3u, kIOut);
  p.st_g(AdReg{0}, kSIdx);
  if (wide) {
    p.set_indx_imm(kIOut, 0x01u, 1u);
    p.gen_addr(AdReg{1}, 3u, kIOut);
    p.st_g(AdReg{1}, kSZero);
  }
  p.loop_end(row_loop);

  p.emit_epilogue();
  return p.finalize(/*enable_compress=*/true);
}

}  // namespace gaudirt::ops::vliw
