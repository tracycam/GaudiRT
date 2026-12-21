// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/codegen.hpp"
#include "gaudi2_vliw_math.hpp"
#include "vliw_dag.hpp"
#include "vliw_program.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gaudirt::ops {

namespace {

using namespace vliw;
using detail::IrInput;
using detail::IrNode;
using detail::IrOp;
using detail::IrOutput;

// Fixed SRF assignments (allocated downward from S31 so kernel args S0..S{num_srfs-1} stay intact).
constexpr SReg kSTmp0{31};        // Scratch + prologue CSR temp
constexpr SReg kSTmp1{30};        // Scratch
constexpr SReg kSCols{29};        // cols
constexpr SReg kSRows{28};        // rows
constexpr SReg kSRStart{27};      // r_start
constexpr SReg kSREnd{26};        // r_end
constexpr SReg kSCBegin{25};      // Pointwise: c_begin | RowReduce: cols_full
constexpr SReg kSCEnd{24};        // Pointwise: c_end
constexpr SReg kSVlmAddr{24};     // RowReduce: dynamic VLM byte offset (c * 4)
constexpr SReg kSC1{23};          // Tile 1 column index (c + 128) in 2x unrolled loops
constexpr SReg kSColsF{22};       // RowReduce: (float)cols (when ColsF32/InvColsF32 needed)
constexpr SReg kSwLoopR{21};      // Software loop outer counter (only if body > 64 KiB)
constexpr SReg kSwLoopC{20};      // Software loop inner counter (only if body > 64 KiB)
constexpr SReg kSC256{19};        // Aligned 256-elem loop bound for full-256B FP8 pack stores
constexpr uint32_t kMaxDirectVliwSrfs = kCodegenMaxDirectVliwSrfs;

// Fixed IRF assignments (I0 = index_space_offset, I1 = index_space_size).
constexpr IReg kIEnd{2};          // start + size
constexpr IReg kIRow{3};          // {0, r, 0, 0, 0} for RowVec & output_row_scalar
// Tile 0 coordinates:
constexpr IReg kIT0FullLo{4};     // {c, r, 0, 0, 0}
constexpr IReg kIT0FullHi{5};     // {c + 64, r, 0, 0, 0}
constexpr IReg kIT0ColLo{6};      // {c, 0, 0, 0, 0}
constexpr IReg kIT0ColHi{7};      // {c + 64, 0, 0, 0, 0}
constexpr IReg kIT0Sh1Lo{8};      // {c + cols, r, 0, 0, 0}
constexpr IReg kIT0Sh1Hi{9};      // {c + cols + 64, r, 0, 0, 0}
// Tile 1 coordinates (c + 128 in 2x unrolled loop):
constexpr IReg kIT1FullLo{10};
constexpr IReg kIT1FullHi{11};
constexpr IReg kIT1ColLo{12};
constexpr IReg kIT1ColHi{13};
constexpr IReg kIT1Sh1Lo{14};
constexpr IReg kIT1Sh1Hi{15};

struct TileCoords {
  IReg full_lo, full_hi;
  IReg col_lo, col_hi;
  IReg sh1_lo, sh1_hi;
};

constexpr TileCoords kTile0{kIT0FullLo, kIT0FullHi, kIT0ColLo, kIT0ColHi, kIT0Sh1Lo, kIT0Sh1Hi};
constexpr TileCoords kTile1{kIT1FullLo, kIT1FullHi, kIT1ColLo, kIT1ColHi, kIT1Sh1Lo, kIT1Sh1Hi};

// Scalar predicate assignments.
constexpr SpReg kSpCond{1};       // General branch / Tile-1 valid predicate (`c + 128 < bound`)

bool is_reduce_op(IrOp op) {
  return op == IrOp::ReduceSum || op == IrOp::ReduceSumSq ||
         op == IrOp::ReduceMax || op == IrOp::ReduceMin ||
         op == IrOp::ReduceAbsMax;
}

bool is_heavy_math_op(IrOp op) {
  switch (op) {
    case IrOp::GeluErf:
    case IrOp::Tanh:
    case IrOp::Softplus:
    case IrOp::Log:
    case IrOp::Rcp:
    case IrOp::Div:
    case IrOp::Sqrt:
    case IrOp::Rsqrt:
    case IrOp::Sin:
    case IrOp::Cos:
      return true;
    default:
      return false;
  }
}

bool is_transcendental_op(IrOp op) {
  switch (op) {
    case IrOp::Exp:
    case IrOp::Log:
    case IrOp::Sigmoid:
    case IrOp::Silu:
    case IrOp::GeluTanh:
    case IrOp::GeluErf:
    case IrOp::Tanh:
    case IrOp::Softplus:
    case IrOp::Sin:
    case IrOp::Cos:
      return true;
    default:
      return false;
  }
}

void mark_deps_rec(const std::vector<IrNode>& nodes, uint32_t id,
                   std::vector<uint8_t>& needed,
                   const std::vector<int32_t>* stop_bank = nullptr) {
  if (needed[id]) return;
  needed[id] = 1u;
  if (stop_bank && !stop_bank->empty() && (*stop_bank)[id] >= 0) return;
  const IrNode& n = nodes[id];
  switch (n.op) {
    case IrOp::Input:
    case IrOp::ScalarSrf:
    case IrOp::ConstF32:
    case IrOp::ColsF32:
    case IrOp::InvColsF32:
      return;
    case IrOp::Add:
    case IrOp::Sub:
    case IrOp::Mul:
    case IrOp::Div:
    case IrOp::Min:
    case IrOp::Max:
    case IrOp::CmpEq:
    case IrOp::CmpNe:
    case IrOp::CmpLt:
    case IrOp::CmpLe:
    case IrOp::CmpGt:
    case IrOp::CmpGe:
      mark_deps_rec(nodes, n.a, needed, stop_bank);
      mark_deps_rec(nodes, n.b, needed, stop_bank);
      return;
    case IrOp::Clamp:
    case IrOp::Where:
      mark_deps_rec(nodes, n.a, needed, stop_bank);
      mark_deps_rec(nodes, n.b, needed, stop_bank);
      mark_deps_rec(nodes, n.c, needed, stop_bank);
      return;
    default:
      mark_deps_rec(nodes, n.a, needed, stop_bank);
      return;
  }
}

template <typename Fn>
void for_each_ir_child(const IrNode& n, Fn&& fn) {
  switch (n.op) {
    case IrOp::Input:
    case IrOp::ScalarSrf:
    case IrOp::ConstF32:
    case IrOp::ColsF32:
    case IrOp::InvColsF32:
      return;
    case IrOp::Add:
    case IrOp::Sub:
    case IrOp::Mul:
    case IrOp::Div:
    case IrOp::Min:
    case IrOp::Max:
    case IrOp::CmpEq:
    case IrOp::CmpNe:
    case IrOp::CmpLt:
    case IrOp::CmpLe:
    case IrOp::CmpGt:
    case IrOp::CmpGe:
      fn(n.a);
      fn(n.b);
      return;
    case IrOp::Clamp:
    case IrOp::Where:
      fn(n.a);
      fn(n.b);
      fn(n.c);
      return;
    default:
      fn(n.a);
      return;
  }
}

// Reserve 32 × 256B = 8 KiB at the bottom of Gaudi2's 64 KiB VLM for static
// persistent scalars & VRF spills; use the remaining 224 slots (56 KiB) as
// per-row vector cache banks so multi-pass RowReduce DAGs avoid HBM re-reads
// and transcendental recomputation (1 bank -> 14,336 cols, 2 banks -> 7,168 cols).
constexpr uint32_t kStaticVlmReserveSlots = 32u;
constexpr uint32_t kTotalVlmSlots = 256u;

struct VlmPassIO {
  std::vector<int32_t> read_base;   // node_id -> VLM byte base >= 0, or -1
  std::vector<int32_t> write_base;  // node_id -> VLM byte base >= 0, or -1
};

struct VlmCachePlan {
  bool active = false;
  uint32_t max_cached_cols = 0;
  uint32_t num_banks = 0;
  VlmPassIO p0;  // Pass 0 (red_s1)
  VlmPassIO p1;  // Pass 1 (red_s2)
  VlmPassIO p2;  // Pass 2 (2D outputs)
};

// =============================================================================
// Persistent Cross-Basic-Block Value Store (Row Scalars & Reduction Accumulators)
// =============================================================================
struct PersistSlot {
  enum class Kind : uint8_t { Empty, Vrf, Vlm } kind = Kind::Empty;
  VReg vreg{0};
  uint32_t vlm_off = 0;
  bool is_acc = false;  // Prefer keeping reduction accumulators in VRF over scalars
};

class PersistentStore {
 public:
  PersistentStore(VliwProgram& prog, VrfPool& pool) : p_(prog), pool_(pool) {}

  uint32_t alloc_slot(bool is_acc = false) {
    const uint32_t id = static_cast<uint32_t>(slots_.size());
    PersistSlot s{};
    s.is_acc = is_acc;
    // Hot inner-loop reduction accumulators take VRF priority over cold row-uniform
    // scalars: when headroom is tight, evict an already-materialized cold scalar to
    // VLM first so hot accumulators stay in VRF with zero inner-loop VLM stores.
    if (is_acc && pool_.num_free() <= 14u) {
      (void)spill_one(/*allow_acc=*/false);
    }
    if (pool_.num_free() > 14u) {
      s.kind = PersistSlot::Kind::Vrf;
      s.vreg = pool_.alloc_temp();
    } else {
      s.kind = PersistSlot::Kind::Vlm;
      s.vlm_off = pool_.alloc_vlm_slot();
    }
    slots_.push_back(s);
    return id;
  }

  // Ensure at least `min_free` VRFs remain free for upcoming inner-loop VliwBlocks.
  void ensure_headroom(uint32_t min_free) {
    while (pool_.num_free() < min_free) {
      if (!spill_one(/*allow_acc=*/true)) break;
    }
  }

  void release(uint32_t id) {
    auto& s = slots_.at(id);
    if (s.kind == PersistSlot::Kind::Vrf) {
      pool_.free(s.vreg);
    }
    s.kind = PersistSlot::Kind::Empty;
  }

  const PersistSlot& get(uint32_t id) const { return slots_.at(id); }

 private:
  bool spill_one(bool allow_acc) {
    int victim = -1;
    // Prefer spilling cold non-accumulator row scalars first.
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].kind == PersistSlot::Kind::Vrf && !slots_[i].is_acc) {
        victim = static_cast<int>(i);
        break;
      }
    }
    if (victim < 0 && allow_acc) {
      for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].kind == PersistSlot::Kind::Vrf) {
          victim = static_cast<int>(i);
          break;
        }
      }
    }
    if (victim < 0) return false;
    auto& s = slots_[static_cast<size_t>(victim)];
    s.vlm_off = pool_.alloc_vlm_slot();
    p_.st_l_v(s.vlm_off, s.vreg);
    pool_.free(s.vreg);
    s.kind = PersistSlot::Kind::Vlm;
    return true;
  }

  VliwProgram& p_;
  VrfPool& pool_;
  std::vector<PersistSlot> slots_;
};

// =============================================================================
// Core Compiler Engine for PointwiseBuilder & RowReduceBuilder
// =============================================================================
class CodegenVliwCompiler {
 public:
  explicit CodegenVliwCompiler(const CodegenKernelSpec& spec,
                               bool use_sw_loops = false,
                               bool enable_vlm_cache = true)
      : spec_(spec),
        use_sw_loops_(use_sw_loops),
        enable_vlm_cache_(enable_vlm_cache),
        persist_(p_, pool_) {}

  std::vector<uint8_t> compile() {
    validate_spec();
    const auto& nodes = spec_.ir.nodes;
    const auto& outputs = spec_.ir.outputs;

    needed_.assign(nodes.size(), 0u);
    for (const auto& o : outputs) {
      mark_deps_rec(nodes, o.val_id, needed_);
    }
    scalar_slot_.assign(nodes.size(), kInvalidSlot);

    p_.emit_prologue(kSTmp0);

    if (spec_.kind == CodegenKind::Pointwise) {
      compile_pointwise();
    } else {
      compile_row_reduce();
    }

    p_.emit_epilogue();
    return p_.finalize(/*enable_compress=*/true);
  }

 private:
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  struct AnyLoop {
    bool is_sw = false;
    LoopHandle hw{};
    SwLoopHandle sw{};
    SReg counter{0};
  };

  AnyLoop begin_loop_rri(uint32_t depth, SReg start, SReg bound, int32_t step) {
    AnyLoop al{};
    al.is_sw = use_sw_loops_;
    if (use_sw_loops_) {
      al.counter = (depth == 0u) ? kSwLoopR : kSwLoopC;
      al.sw = p_.sw_loop_begin_rr(al.counter, start, bound, step);
    } else {
      al.counter = (depth == 0u) ? kLoopS0 : kLoopS1;
      al.hw = p_.loop_begin_rri(start, bound, step, LoopCmp::Lt);
    }
    return al;
  }

  AnyLoop begin_loop_iri(uint32_t depth, int32_t start_imm, SReg bound, int32_t step) {
    AnyLoop al{};
    al.is_sw = use_sw_loops_;
    if (use_sw_loops_) {
      al.counter = (depth == 0u) ? kSwLoopR : kSwLoopC;
      al.sw = p_.sw_loop_begin_ir(al.counter, start_imm, bound, step);
    } else {
      al.counter = (depth == 0u) ? kLoopS0 : kLoopS1;
      al.hw = p_.loop_begin_iri(start_imm, bound, step, LoopCmp::Lt);
    }
    return al;
  }

  void end_loop(const AnyLoop& al) {
    if (al.is_sw) p_.sw_loop_end(al.sw);
    else          p_.loop_end(al.hw);
  }

  void validate_spec() const {
    if (spec_.ir.outputs.empty()) {
      throw std::invalid_argument("compile_codegen_vliw: spec has no outputs");
    }
    if (spec_.num_inputs + spec_.num_outputs > 16u) {
      throw std::invalid_argument("compile_codegen_vliw: exceeds 16 Gaudi2 tensors");
    }
    if (spec_.num_srfs > kMaxDirectVliwSrfs) {
      throw std::invalid_argument(
          "compile_codegen_vliw: direct VLIW backend supports at most 20 SRF args");
    }
    if (spec_.ir.outputs.size() != spec_.num_outputs) {
      throw std::invalid_argument("compile_codegen_vliw: spec.ir is empty or out of sync");
    }
  }

  struct CoordNeeds {
    bool need_full_lo = false;
    bool need_full_hi = false;
    bool need_col_lo = false;
    bool need_col_hi = false;
    bool need_sh1_lo = false;
    bool need_sh1_hi = false;
  };

  CoordNeeds analyze_coord_needs(const std::vector<uint8_t>& vec_mask,
                                 bool include_2d_outputs,
                                 const std::vector<int32_t>* vlm_read_base = nullptr) const {
    CoordNeeds cn{};
    const auto& inputs = spec_.ir.inputs;
    const auto& nodes = spec_.ir.nodes;
    for (uint32_t i = 0; i < nodes.size(); ++i) {
      if (!vec_mask[i] || !nodes[i].is_vec || nodes[i].op != IrOp::Input) continue;
      if (vlm_read_base && !vlm_read_base->empty() && (*vlm_read_base)[i] >= 0) continue;
      const auto& inp = inputs[nodes[i].a];
      const bool is_4b = (inp.dtype == DType::FP32 || inp.dtype == DType::INT32);
      switch (inp.bcast) {
        case Broadcast::Full2D:
        case Broadcast::SplitHalf0:
          cn.need_full_lo = true;
          if (is_4b) cn.need_full_hi = true;
          break;
        case Broadcast::ColVec:
          cn.need_col_lo = true;
          if (is_4b) cn.need_col_hi = true;
          break;
        case Broadcast::SplitHalf1:
          cn.need_sh1_lo = true;
          if (is_4b) cn.need_sh1_hi = true;
          break;
        case Broadcast::RowVec:
          break;
      }
    }
    if (include_2d_outputs) {
      for (const auto& o : spec_.ir.outputs) {
        if (o.is_row_scalar) continue;
        cn.need_full_lo = true;
        if (o.dtype == DType::FP32 || o.dtype == DType::INT32) cn.need_full_hi = true;
      }
    }
    return cn;
  }

  void init_tile_coord_invariants(const TileCoords& tc, const CoordNeeds& cn, SReg r_reg) {
    if (cn.need_full_lo) {
      p_.set_indx_imm(tc.full_lo, 0x1cu, 0u);
      p_.set_indx(tc.full_lo, 0x02u, r_reg);
    }
    if (cn.need_full_hi) {
      p_.set_indx_imm(tc.full_hi, 0x1cu, 0u);
      p_.set_indx(tc.full_hi, 0x02u, r_reg);
    }
    if (cn.need_col_lo) p_.set_indx_imm(tc.col_lo, 0x1eu, 0u);
    if (cn.need_col_hi) p_.set_indx_imm(tc.col_hi, 0x1eu, 0u);
    if (cn.need_sh1_lo) {
      p_.set_indx_imm(tc.sh1_lo, 0x1cu, 0u);
      p_.set_indx(tc.sh1_lo, 0x02u, r_reg);
    }
    if (cn.need_sh1_hi) {
      p_.set_indx_imm(tc.sh1_hi, 0x1cu, 0u);
      p_.set_indx(tc.sh1_hi, 0x02u, r_reg);
    }
  }

  // Emit column coordinate updates into `blk` so SPU/LOAD/STORE overlap with VPU math!
  void emit_tile_col_coords_in_block(VliwBlock& blk, const TileCoords& tc,
                                     const CoordNeeds& cn, SReg c_reg) {
    if (cn.need_full_lo) blk.set_indx(tc.full_lo, 0x01u, c_reg);
    if (cn.need_col_lo)  blk.set_indx(tc.col_lo, 0x01u, c_reg);
    if (cn.need_full_hi || cn.need_col_hi) {
      blk.s_add_i32_imm(kSTmp1, c_reg, 64);
      if (cn.need_full_hi) blk.set_indx(tc.full_hi, 0x01u, kSTmp1);
      if (cn.need_col_hi)  blk.set_indx(tc.col_hi, 0x01u, kSTmp1);
    }
    if (cn.need_sh1_lo || cn.need_sh1_hi) {
      blk.s_add_i32(kSTmp1, c_reg, kSCols);
      if (cn.need_sh1_lo) blk.set_indx(tc.sh1_lo, 0x01u, kSTmp1);
      if (cn.need_sh1_hi) {
        blk.s_add_i32_imm(kSTmp1, kSTmp1, 64);
        blk.set_indx(tc.sh1_hi, 0x01u, kSTmp1);
      }
    }
  }

  // Pure SSA lowering of a single vector IR op inside `VliwBlock`.
  VId emit_ssa_op_single(VliwBlock& b, IrOp op, VId a, VId bv, VId cv) {
    switch (op) {
      case IrOp::Add:        return b.v_add_f32(a, bv);
      case IrOp::Sub:        return b.v_sub_f32(a, bv);
      case IrOp::Mul:        return b.v_mul_f32(a, bv);
      case IrOp::Div:        return b.v_mul_f32(a, v_rcp_f32_safe(b, bv));
      case IrOp::Neg:        return b.v_xor_u32_imm(a, 0x80000000u);
      case IrOp::Abs:        return b.v_and_u32_imm(a, 0x7fffffffu);
      case IrOp::Min:        return b.v_min_f32(a, bv);
      case IrOp::Max:        return b.v_max_f32(a, bv);
      case IrOp::Clamp:      return b.v_min_f32(b.v_max_f32(a, bv), cv);
      case IrOp::Relu:       return b.v_max_f32_imm(a, 0.0f);
      case IrOp::Exp:        return v_exp_f32_safe(b, a);
      case IrOp::Log:        return v_log_f32_safe(b, a);
      case IrOp::Rcp:        return v_rcp_f32_safe(b, a);
      case IrOp::Rsqrt:      return v_rsqrt_f32_safe(b, a);
      case IrOp::Sqrt:       return v_sqrt_f32_safe(b, a);
      case IrOp::Sigmoid:    return v_sigmoid_f32_safe(b, a);
      case IrOp::Tanh:       return v_tanh_f32_safe(b, a);
      case IrOp::Silu:       return v_silu_f32_safe(b, a);
      case IrOp::GeluTanh:   return v_gelu_tanh_f32_safe(b, a);
      case IrOp::GeluErf:    return v_gelu_erf_f32_safe(b, a);
      case IrOp::Softplus:   return v_softplus_f32_safe(b, a, 1.0f, 20.0f);
      case IrOp::Sin:        return v_sin_f32_safe(b, a);
      case IrOp::Cos:        return v_cos_f32_safe(b, a);
      case IrOp::Pow2Ceil: {
        VId bnd = b.v_min_f32(b.v_max_f32_imm(a, 0x1p-126f), b.v_const_f32(0x1p126f));
        return b.v_and_u32_imm(b.v_add_i32_imm(bnd, 0x7fffff), 0x7f800000u);
      }
      case IrOp::Pow2Inv:
        return b.v_sub_i32(b.v_const_u32(0x7f000000u, OpType::I32), a);
      case IrOp::CmpEq:
        return b.v_sel(VpuOp::SelEq, OpType::F32, a, bv, b.v_const_f32(1.0f), b.v_const_f32(0.0f));
      case IrOp::CmpNe:
        return b.v_sel(VpuOp::SelEq, OpType::F32, a, bv, b.v_const_f32(0.0f), b.v_const_f32(1.0f));
      case IrOp::CmpLt:
        return b.v_sel(VpuOp::SelLess, OpType::F32, a, bv, b.v_const_f32(1.0f), b.v_const_f32(0.0f));
      case IrOp::CmpLe:
        return b.v_sel(VpuOp::SelLeq, OpType::F32, a, bv, b.v_const_f32(1.0f), b.v_const_f32(0.0f));
      case IrOp::CmpGt:
        return b.v_sel(VpuOp::SelGrt, OpType::F32, a, bv, b.v_const_f32(1.0f), b.v_const_f32(0.0f));
      case IrOp::CmpGe:
        return b.v_sel(VpuOp::SelGeq, OpType::F32, a, bv, b.v_const_f32(1.0f), b.v_const_f32(0.0f));
      case IrOp::Where:
        return b.v_sel_bi(VpuOp::SelEq, OpType::F32, a, 0u, cv, bv);
      case IrOp::CastFp8E4m3:return v_round_f32_to_e4m3(b, a, 240.0f);
      case IrOp::CastBf16: {
        VId pk = b.v_convert_f32_to_bf16_all(a, a);
        return b.v_convert_bf16_to_f32_all(pk).lo;
      }
      case IrOp::CastFp16: {
        VId pk = b.v_convert_f32_to_f16_all(a, a);
        return b.v_convert_f16_to_f32_all(pk).lo;
      }
      default:
        throw std::logic_error("CodegenVliwBackend: unexpected IrOp in emit_ssa_op_single");
    }
  }

  // Emit a 128-element tile load into {lo, hi} virtual VIds.
  VPair emit_vec_load_ssa(VliwBlock& b, const IrInput& inp, const TileCoords& tc) {
    IReg c_lo = tc.full_lo;
    IReg c_hi = tc.full_hi;
    if (inp.bcast == Broadcast::ColVec) {
      c_lo = tc.col_lo;
      c_hi = tc.col_hi;
    } else if (inp.bcast == Broadcast::SplitHalf1) {
      c_lo = tc.sh1_lo;
      c_hi = tc.sh1_hi;
    }

    switch (inp.dtype) {
      case DType::BF16:
        return b.v_convert_bf16_to_f32_all(b.ld_tnsr(inp.tensor_idx, c_lo, ld_sw::kUnpack));
      case DType::FP16:
        return b.v_convert_f16_to_f32_all(b.ld_tnsr(inp.tensor_idx, c_lo, ld_sw::kUnpack));
      case DType::FP32:
        return VPair{b.ld_tnsr(inp.tensor_idx, c_lo, ld_sw::kNone),
                     b.ld_tnsr(inp.tensor_idx, c_hi, ld_sw::kNone)};
      case DType::INT32:
        return VPair{b.v_convert_i32_to_f32(b.ld_tnsr(inp.tensor_idx, c_lo, ld_sw::kNone)),
                     b.v_convert_i32_to_f32(b.ld_tnsr(inp.tensor_idx, c_hi, ld_sw::kNone))};
      case DType::UINT8: {
        VId raw = b.ld_tnsr(inp.tensor_idx, c_lo,
                            static_cast<uint8_t>(ld_sw::kUnpack | ld_sw::kUnpck8To16));
        return v_u8_unpack_to_f32(b, raw);
      }
      case DType::FP8_143: {
        VId raw = b.ld_tnsr(inp.tensor_idx, c_lo,
                            static_cast<uint8_t>(ld_sw::kUnpack | ld_sw::kUnpck8To16));
        return v_fp8_unpack_to_f32(b, raw);
      }
      default:
        throw std::invalid_argument("CodegenVliwBackend: unsupported input DType");
    }
  }

  // Returns true iff IR node `id` is mathematically guaranteed to be an exact BF16 value
  // (7-bit significand, or exact BF16 scaled by exact power-of-two Pow2Inv/Pow2Ceil), so
  // `f32 -> bf16 -> fp8_143(clip_fp)` is strictly single-rounding without `v_round_f32_to_e4m3`.
  bool is_exact_bf16_for_fp8(uint32_t id) const {
    const IrNode& n = spec_.ir.nodes[id];
    if (n.op == IrOp::CastBf16) return true;
    if (n.op == IrOp::Input && spec_.ir.inputs[n.a].dtype == DType::BF16) return true;
    if (n.op == IrOp::Mul) {
      const IrOp oa = spec_.ir.nodes[n.a].op;
      const IrOp ob = spec_.ir.nodes[n.b].op;
      if ((oa == IrOp::Pow2Inv || oa == IrOp::Pow2Ceil) && is_exact_bf16_for_fp8(n.b)) return true;
      if ((ob == IrOp::Pow2Inv || ob == IrOp::Pow2Ceil) && is_exact_bf16_for_fp8(n.a)) return true;
    }
    return false;
  }

  // Emit a 128-element tile store from {lo, hi} virtual VIds (optionally predicated!).
  void emit_vec_store_ssa(VliwBlock& b, uint32_t out_idx, DType dt, const TileCoords& tc,
                          VId v_lo, VId v_hi, SReg c_reg, Pred pred, bool& fp8_partial_set,
                          bool fp8_pre_round = true) {
    const uint32_t out_tid = spec_.num_inputs + out_idx;
    switch (dt) {
      case DType::BF16: {
        VId pk = b.v_convert_f32_to_bf16_all(v_lo, v_hi);
        b.st_tnsr(out_tid, tc.full_lo, pk, st_sw::kPack, pred);
        break;
      }
      case DType::FP16: {
        VId pk = b.v_convert_f32_to_f16_all(v_lo, v_hi);
        b.st_tnsr(out_tid, tc.full_lo, pk, st_sw::kPack, pred);
        break;
      }
      case DType::FP32:
        b.st_tnsr(out_tid, tc.full_lo, v_lo, st_sw::kNone, pred);
        b.st_tnsr(out_tid, tc.full_hi, v_hi, st_sw::kNone, pred);
        break;
      case DType::INT32:
        b.st_tnsr(out_tid, tc.full_lo, b.v_convert_f32_to_i32(v_lo), st_sw::kNone, pred);
        b.st_tnsr(out_tid, tc.full_hi, b.v_convert_f32_to_i32(v_hi), st_sw::kNone, pred);
        break;
      case DType::UINT8: {
        VId v_u8 = v_f32_pair_pack_to_u8(b, v_lo, v_hi);
        if (!fp8_partial_set) {
          b.s_sub_i32(kSTmp0, kSCols, c_reg);
          b.s_min_i32_imm(kSTmp0, kSTmp0, 128);
          b.s_add_i32_imm(kSTmp0, kSTmp0, -1);
          b.s_and_i32_imm(kSTmp0, kSTmp0, 0xffu);
          b.mov_st_partial_reg(kSTmp0, pred);
          fp8_partial_set = true;
        }
        b.st_tnsr(out_tid, tc.full_lo, v_u8, st_sw::kPartial, pred);
        break;
      }
      case DType::FP8_143: {
        VId v_fp8 = v_f32_pair_pack_to_fp8(b, v_lo, v_hi, fp8_pre_round);
        if (!fp8_partial_set) {
          b.s_sub_i32(kSTmp0, kSCols, c_reg);
          b.s_min_i32_imm(kSTmp0, kSTmp0, 128);
          b.s_add_i32_imm(kSTmp0, kSTmp0, -1);
          b.s_and_i32_imm(kSTmp0, kSTmp0, 0xffu);
          b.mov_st_partial_reg(kSTmp0, pred);
          fp8_partial_set = true;
        }
        b.st_tnsr(out_tid, tc.full_lo, v_fp8, st_sw::kPartial, pred);
        break;
      }
      default:
        throw std::invalid_argument("CodegenVliwBackend: unsupported output DType");
    }
  }

  // Read a persistent cross-BB slot into `blk` (cached per block so VLM reloads happen once!).
  VId read_persistent(VliwBlock& blk, uint32_t slot_id,
                      std::unordered_map<uint32_t, VId>& cache) {
    if (auto it = cache.find(slot_id); it != cache.end()) {
      return it->second;
    }
    const auto& s = persist_.get(slot_id);
    VId v{};
    if (s.kind == PersistSlot::Kind::Vrf) {
      v = blk.bind_vreg(s.vreg);
    } else if (s.kind == PersistSlot::Kind::Vlm) {
      v = blk.ld_l_v(s.vlm_off);
    } else {
      throw std::logic_error("CodegenVliwBackend: reading empty persistent slot");
    }
    cache.emplace(slot_id, v);
    return v;
  }

  void write_persistent(VliwBlock& blk, uint32_t slot_id, VId val) {
    const auto& s = persist_.get(slot_id);
    if (s.kind == PersistSlot::Kind::Vrf) {
      blk.export_to_vreg(s.vreg, val);
    } else if (s.kind == PersistSlot::Kind::Vlm) {
      blk.st_l_v(s.vlm_off, val);
    } else {
      throw std::logic_error("CodegenVliwBackend: writing empty persistent slot");
    }
  }

  // Emit all row-uniform scalar nodes at `target_stage` (excluding Reduce* ops) in ONE VliwBlock!
  void emit_scalar_stage(uint8_t target_stage, bool has_inv_cols, VReg inv_cols_reg) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;

    bool any = false;
    for (uint32_t id = 0; id < nodes.size(); ++id) {
      if (needed_[id] && !nodes[id].is_vec && nodes[id].stage == target_stage &&
          !is_reduce_op(nodes[id].op)) {
        any = true;
        break;
      }
    }
    if (!any) return;

    VliwBlock blk;
    std::unordered_map<uint32_t, VId> p_cache;
    std::vector<VId> stage_val(nodes.size());

    // Issue all RowVec gen_addr calls upfront so their 7-cycle latencies overlap!
    uint8_t next_ad = 0;
    std::unordered_map<uint32_t, AdReg> row_ads;
    if (target_stage == 0u) {
      for (uint32_t id = 0; id < nodes.size(); ++id) {
        if (!needed_[id] || nodes[id].is_vec || nodes[id].stage != 0u) continue;
        if (nodes[id].op == IrOp::Input && next_ad < 8u) {
          AdReg ad{next_ad++};
          blk.gen_addr(ad, inputs[nodes[id].a].tensor_idx, kIRow);
          row_ads.emplace(id, ad);
        }
      }
    }

    auto get_scalar = [&](uint32_t nid) -> VId {
      if (stage_val[nid].valid()) return stage_val[nid];
      return read_persistent(blk, scalar_slot_[nid], p_cache);
    };

    for (uint32_t id = 0; id < nodes.size(); ++id) {
      if (!needed_[id] || nodes[id].is_vec || nodes[id].stage != target_stage) continue;
      const IrNode& n = nodes[id];
      if (is_reduce_op(n.op)) continue;

      VId res{};
      if (n.op == IrOp::Input) {
        const auto& inp = inputs[n.a];
        AdReg ad{0};
        if (auto it = row_ads.find(id); it != row_ads.end()) {
          ad = it->second;
        } else {
          blk.gen_addr(ad, inp.tensor_idx, kIRow);
        }
        blk.ld_g(kSTmp0, ad);
        if (inp.dtype == DType::BF16) {
          blk.s_convert_bf16_to_f32(kSTmp0, kSTmp0);
          res = blk.v_mov_vs(kSTmp0, OpType::F32);
        } else if (inp.dtype == DType::FP16) {
          blk.s_convert_f16_to_f32(kSTmp0, kSTmp0);
          res = blk.v_mov_vs(kSTmp0, OpType::F32);
        } else if (inp.dtype == DType::INT32) {
          res = blk.v_convert_i32_to_f32(blk.v_mov_vs(kSTmp0, OpType::I32));
        } else if (inp.dtype == DType::UINT8) {
          blk.s_and_i32_imm(kSTmp0, kSTmp0, 0xffu);
          res = blk.v_convert_i32_to_f32(blk.v_mov_vs(kSTmp0, OpType::I32));
        } else {
          res = blk.v_mov_vs(kSTmp0, OpType::F32);
        }
      } else if (n.op == IrOp::ScalarSrf) {
        res = blk.v_mov_vs(SReg{static_cast<uint8_t>(n.a)}, OpType::F32);
      } else if (n.op == IrOp::ConstF32) {
        res = blk.v_const_f32(n.imm);
      } else if (n.op == IrOp::ColsF32) {
        res = blk.v_mov_vs(kSColsF, OpType::F32);
      } else if (n.op == IrOp::InvColsF32) {
        if (!has_inv_cols) throw std::logic_error("CodegenVliwBackend: InvColsF32 not initialized");
        res = blk.bind_vreg(inv_cols_reg);
      } else {
        const bool has_b = (n.op == IrOp::Add || n.op == IrOp::Sub || n.op == IrOp::Mul ||
                            n.op == IrOp::Div || n.op == IrOp::Min || n.op == IrOp::Max ||
                            n.op == IrOp::CmpEq || n.op == IrOp::CmpNe ||
                            n.op == IrOp::CmpLt || n.op == IrOp::CmpLe ||
                            n.op == IrOp::CmpGt || n.op == IrOp::CmpGe ||
                            n.op == IrOp::Clamp || n.op == IrOp::Where);
        const bool has_c = (n.op == IrOp::Clamp || n.op == IrOp::Where);
        VId va = get_scalar(n.a);
        VId vb = has_b ? get_scalar(n.b) : va;
        VId vc = has_c ? get_scalar(n.c) : va;
        res = emit_ssa_op_single(blk, n.op, va, vb, vc);
      }

      stage_val[id] = res;
      const uint32_t slot = persist_.alloc_slot(/*is_acc=*/false);
      scalar_slot_[id] = slot;
      write_persistent(blk, slot, res);
    }

    blk.emit_to(p_, pool_);
  }

  // Decide whether a vector pass benefits from 2x unrolling (4 interleaved vectors) without spill.
  bool should_unroll_2x(const std::vector<uint8_t>& vec_mask, uint8_t max_stage,
                        size_t num_reds = 0u) const {
    if (num_reds > 8u || pool_.num_free() < 14u) return false;
    const auto& nodes = spec_.ir.nodes;
    uint32_t n_vec = 0;
    uint32_t n_trans = 0;
    for (uint32_t i = 0; i < nodes.size(); ++i) {
      if (!vec_mask[i] || !nodes[i].is_vec || nodes[i].stage > max_stage) continue;
      if (is_heavy_math_op(nodes[i].op)) return false;
      if (is_transcendental_op(nodes[i].op)) ++n_trans;
      ++n_vec;
    }
    return n_vec <= 12u && n_trans <= 1u;
  }

  // Emit a complete 1-tile or 2-tile vector pass as ONE list-scheduled VliwBlock!
  // When `n_tiles == 2`, tile 1 commits (stores or reduction accumulator updates) are
  // cleanly predicated on `SP1 = (c + 128 < tile1_bound)` -> ZERO remainder code duplication!
  void emit_vec_pass_block(uint32_t n_tiles, SReg c_reg, SReg tile1_bound,
                           const std::vector<uint8_t>& pass_need,
                           uint8_t max_vec_stage,
                           const CoordNeeds& cn,
                           bool emit_outputs,
                           const std::vector<uint32_t>& reds,
                           const std::vector<std::pair<uint32_t, uint32_t>>& red_acc_slots,
                           bool masked_tail,
                           const ReduceMasks* rmasks,
                           const VlmPassIO* vlm_io = nullptr,
                           bool full_256_fp8 = false) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;
    const uint32_t w = n_tiles * 2u;

    bool has_vlm_io = false;
    if (vlm_io) {
      for (uint32_t id = 0; id < nodes.size(); ++id) {
        if (!pass_need[id] || !nodes[id].is_vec || nodes[id].stage > max_vec_stage) continue;
        if ((!vlm_io->read_base.empty() && vlm_io->read_base[id] >= 0) ||
            (!vlm_io->write_base.empty() && vlm_io->write_base[id] >= 0)) {
          has_vlm_io = true;
          break;
        }
      }
    }

    VliwBlock blk;
    std::unordered_map<uint32_t, VId> p_cache;

    // 1. Tile coordinate setup (+ Tile-1 valid predicate when n_tiles == 2)
    emit_tile_col_coords_in_block(blk, kTile0, cn, c_reg);
    Pred pred_t1 = Pred::always();
    if (n_tiles == 2u) {
      blk.s_add_i32_imm(kSC1, c_reg, 128);
      if (!full_256_fp8) {
        blk.s_cmp_less_i32(kSpCond, kSC1, tile1_bound);
        pred_t1 = Pred::sp(kSpCond);
      }
      emit_tile_col_coords_in_block(blk, kTile1, cn, kSC1);
    }
    if (has_vlm_io) {
      // Dynamic VLM byte offset base for Tile 0 (`c * 4`); Tile 1 is `c * 4 + 512`.
      blk.s_shl_i32_imm(kSVlmAddr, c_reg, 2u);
    }

    // 2. Build SSA DAG for all vector nodes in topological order
    std::vector<std::array<VId, 4>> vec_val(nodes.size());
    auto get_wave = [&](uint32_t nid, std::array<VId, 4>& out) {
      if (!nodes[nid].is_vec) {
        VId sv = read_persistent(blk, scalar_slot_[nid], p_cache);
        for (uint32_t k = 0; k < w; ++k) out[k] = sv;
      } else {
        for (uint32_t k = 0; k < w; ++k) out[k] = vec_val[nid][k];
      }
    };

    for (uint32_t id = 0; id < nodes.size(); ++id) {
      if (!pass_need[id] || !nodes[id].is_vec || nodes[id].stage > max_vec_stage) continue;
      const IrNode& n = nodes[id];

      const int32_t rbase = (vlm_io && !vlm_io->read_base.empty()) ? vlm_io->read_base[id] : -1;
      const int32_t wbase = (vlm_io && !vlm_io->write_base.empty()) ? vlm_io->write_base[id] : -1;

      if (rbase >= 0) {
        // Reload precomputed FP32 tile(s) directly from 64 KiB on-chip VLM (0 HBM reads!).
        blk.s_add_i32_imm(kSTmp0, kSVlmAddr, rbase);
        blk.s_add_i32_imm(kSTmp1, kSVlmAddr, rbase + 256);
        vec_val[id][0] = blk.ld_l_v_s(kSTmp0, Pred::always());
        vec_val[id][1] = blk.ld_l_v_s(kSTmp1, Pred::always());
        if (n_tiles == 2u) {
          blk.s_add_i32_imm(kSTmp0, kSVlmAddr, rbase + 512);
          blk.s_add_i32_imm(kSTmp1, kSVlmAddr, rbase + 768);
          vec_val[id][2] = blk.ld_l_v_s(kSTmp0, pred_t1);
          vec_val[id][3] = blk.ld_l_v_s(kSTmp1, pred_t1);
        }
        continue;
      }

      if (n.op == IrOp::Input) {
        const auto& inp = inputs[n.a];
        VPair t0 = emit_vec_load_ssa(blk, inp, kTile0);
        vec_val[id][0] = t0.lo;
        vec_val[id][1] = t0.hi;
        if (n_tiles == 2u) {
          VPair t1 = emit_vec_load_ssa(blk, inp, kTile1);
          vec_val[id][2] = t1.lo;
          vec_val[id][3] = t1.hi;
        }
      } else {
        const bool has_b = (n.op == IrOp::Add || n.op == IrOp::Sub || n.op == IrOp::Mul ||
                            n.op == IrOp::Div || n.op == IrOp::Min || n.op == IrOp::Max ||
                            n.op == IrOp::CmpEq || n.op == IrOp::CmpNe ||
                            n.op == IrOp::CmpLt || n.op == IrOp::CmpLe ||
                            n.op == IrOp::CmpGt || n.op == IrOp::CmpGe ||
                            n.op == IrOp::Clamp || n.op == IrOp::Where);
        const bool has_c = (n.op == IrOp::Clamp || n.op == IrOp::Where);
        std::array<VId, 4> va{}, vb{}, vc{};
        get_wave(n.a, va);
        if (has_b) get_wave(n.b, vb);
        if (has_c) get_wave(n.c, vc);

        if (n.op == IrOp::CastBf16 || n.op == IrOp::CastFp16) {
          const bool is_bf16 = (n.op == IrOp::CastBf16);
          for (uint32_t t = 0; t < n_tiles; ++t) {
            VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va[2u * t], va[2u * t + 1u])
                             : blk.v_convert_f32_to_f16_all(va[2u * t], va[2u * t + 1u]);
            VPair back = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                                 : blk.v_convert_f16_to_f32_all(pk);
            vec_val[id][2u * t] = back.lo;
            vec_val[id][2u * t + 1u] = back.hi;
          }
        } else {
          for (uint32_t k = 0; k < w; ++k) {
            vec_val[id][k] = emit_ssa_op_single(blk, n.op, va[k],
                                                has_b ? vb[k] : va[k],
                                                has_c ? vc[k] : va[k]);
          }
        }
      }

      if (wbase >= 0) {
        // Cache computed cut-vertex FP32 tile(s) into 64 KiB on-chip VLM for later passes.
        blk.s_add_i32_imm(kSTmp0, kSVlmAddr, wbase);
        blk.s_add_i32_imm(kSTmp1, kSVlmAddr, wbase + 256);
        blk.st_l_v_s(kSTmp0, vec_val[id][0], Pred::always());
        blk.st_l_v_s(kSTmp1, vec_val[id][1], Pred::always());
        if (n_tiles == 2u) {
          blk.s_add_i32_imm(kSTmp0, kSVlmAddr, wbase + 512);
          blk.s_add_i32_imm(kSTmp1, kSVlmAddr, wbase + 768);
          blk.st_l_v_s(kSTmp0, vec_val[id][2], pred_t1);
          blk.st_l_v_s(kSTmp1, vec_val[id][3], pred_t1);
        }
      }
    }

    // 3. Reduction accumulation (if this is a reduction pass)
    if (!reds.empty()) {
      VId lane_lo{}, lane_hi{};
      if (masked_tail) {
        if (n_tiles != 1u || !rmasks) {
          throw std::logic_error("CodegenVliwBackend: masked_tail requires n_tiles==1 & lane_id");
        }
        lane_lo = blk.v_add_i32_s(blk.bind_vreg(rmasks->lane_id), c_reg);
        lane_hi = blk.v_add_i32_imm(lane_lo, 64);
      }

      for (size_t ri = 0; ri < reds.size(); ++ri) {
        const IrNode& rn = nodes[reds[ri]];
        std::array<VId, 4> va{};
        get_wave(rn.a, va);

        const auto& slo = persist_.get(red_acc_slots[ri].first);
        const auto& shi = persist_.get(red_acc_slots[ri].second);

        auto apply_acc = [&](const PersistSlot& acc_s, VId val, Pred p) {
          if (rn.op == IrOp::ReduceAbsMax) {
            val = blk.v_and_u32_imm(val, 0x7fffffffu);
          }
          if (acc_s.kind == PersistSlot::Kind::Vrf) {
            const AccOp aop = (rn.op == IrOp::ReduceSum)   ? AccOp::Add
                            : (rn.op == IrOp::ReduceSumSq) ? AccOp::MacSq
                            : (rn.op == IrOp::ReduceMin)   ? AccOp::Min
                                                           : AccOp::Max;
            blk.acc_update(acc_s.vreg, val, aop, p);
          } else {
            // VLM-backed accumulator: predicate the VLM store with `p` so out-of-bounds
            // Tile-1 iterations preserve the Tile-0 accumulator value identically to VRF.
            VId old = blk.ld_l_v(acc_s.vlm_off);
            VId nxt{};
            if (rn.op == IrOp::ReduceSum)        nxt = blk.v_add_f32(old, val);
            else if (rn.op == IrOp::ReduceSumSq) nxt = blk.v_mac_f32(old, val, val);
            else if (rn.op == IrOp::ReduceMin)   nxt = blk.v_min_f32(old, val);
            else                                 nxt = blk.v_max_f32(old, val);
            blk.st_l_v(acc_s.vlm_off, nxt, p);
          }
        };

        if (masked_tail) {
          const uint32_t pad_bits = (rn.op == IrOp::ReduceMax) ? 0xff800000u
                                  : (rn.op == IrOp::ReduceMin) ? 0x7f800000u
                                                               : 0u;
          VId v_pad = blk.v_const_u32(pad_bits, OpType::F32);
          VId mlo = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_lo, kSCols, va[0], v_pad);
          VId mhi = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_hi, kSCols, va[1], v_pad);
          apply_acc(slo, mlo, Pred::always());
          apply_acc(shi, mhi, Pred::always());
        } else {
          apply_acc(slo, va[0], Pred::always());
          apply_acc(shi, va[1], Pred::always());
          if (n_tiles == 2u) {
            apply_acc(slo, va[2], pred_t1);
            apply_acc(shi, va[3], pred_t1);
          }
        }
      }
    }

    // 4. 2D output stores — emit tile-major (all Tile-0 outputs, then all Tile-1 outputs)
    // so hardware ST_PARTIAL_REG is configured ONCE per tile and never clobbered across
    // multiple FP8_143 outputs (Tile-0 unconditional, Tile-1 predicated on SP1 = c+128 < bound).
    if (emit_outputs) {
      if (full_256_fp8 && n_tiles == 2u) {
        // Guaranteed full 256-element iteration: emit native 256-elem hardware FP8 pack
        // (`convert.bf16 all_lanes -> f8_143` + single full 256B `st_tnsr pack PCK_16_TO_8`).
        for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
          const auto& o = outputs[oi];
          if (o.is_row_scalar || o.dtype != DType::FP8_143) continue;
          std::array<VId, 4> vo{};
          get_wave(o.val_id, vo);
          const bool pre_round = !is_exact_bf16_for_fp8(o.val_id);
          VId q256 = v_f32_quad_pack_to_fp8_all(blk, vo[0], vo[1], vo[2], vo[3], pre_round);
          blk.st_tnsr(spec_.num_inputs + oi, kTile0.full_lo, q256,
                      static_cast<uint16_t>(st_sw::kPack | st_sw::kPack16To8), Pred::always());
        }
      }
      for (uint32_t t = 0; t < n_tiles; ++t) {
        const TileCoords& tc = (t == 0u) ? kTile0 : kTile1;
        const SReg c_tile = (t == 0u) ? c_reg : kSC1;
        const Pred pred = (t == 0u) ? Pred::always() : pred_t1;
        bool fp8_partial_set = false;
        for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
          const auto& o = outputs[oi];
          if (o.is_row_scalar) continue;
          if (full_256_fp8 && n_tiles == 2u && o.dtype == DType::FP8_143) continue;
          std::array<VId, 4> vo{};
          get_wave(o.val_id, vo);
          const bool pre_round = (o.dtype == DType::FP8_143) ? !is_exact_bf16_for_fp8(o.val_id) : true;
          emit_vec_store_ssa(blk, oi, o.dtype, tc, vo[2u * t], vo[2u * t + 1u],
                             c_tile, pred, fp8_partial_set, pre_round);
        }
      }
    }

    // 5. Schedule, allocate VRFs, and emit into VliwProgram!
    blk.emit_to(p_, pool_);
  }

  // ===========================================================================
  // PointwiseBuilder Lowering (ZERO duplicate remainder loop!)
  // ===========================================================================
  void compile_pointwise() {
    const uint32_t out0_tid = spec_.num_inputs;
    p_.ld_mmio(kSCols, tensor_dim_mmio_addr(out0_tid, 0u));
    p_.ld_mmio(kSRows, tensor_dim_mmio_addr(out0_tid, 1u));

    p_.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
    p_.s_mov_irf_dim(kSRStart, kIrfOffset, 1u);
    p_.s_mov_irf_dim(kSREnd, kIEnd, 1u);
    p_.s_mov_irf_dim(kSCBegin, kIrfOffset, 0u);
    p_.s_mov_irf_dim(kSCEnd, kIEnd, 0u);

    p_.s_min_i32(kSREnd, kSREnd, kSRows);
    p_.s_shl_i32_imm(kSCBegin, kSCBegin, 7u);
    p_.s_shl_i32_imm(kSCEnd, kSCEnd, 7u);
    p_.s_min_i32(kSCEnd, kSCEnd, kSCols);

    const CoordNeeds cn = analyze_coord_needs(needed_, /*include_2d_outputs=*/true);
    p_.set_indx_imm(kIRow, 0x1du, 0u);

    const AnyLoop row_loop = begin_loop_rri(0u, kSRStart, kSREnd, 1);
    p_.set_indx(kIRow, 0x02u, row_loop.counter);

    emit_scalar_stage(0u, false, VReg{0});
    persist_.ensure_headroom(18u);

    init_tile_coord_invariants(kTile0, cn, row_loop.counter);
    const bool use_2x = should_unroll_2x(needed_, /*max_stage=*/0u);
    bool has_fp8_out = false;
    for (const auto& o : spec_.ir.outputs) {
      if (!o.is_row_scalar && o.dtype == DType::FP8_143) {
        has_fp8_out = true;
        break;
      }
    }
    if (use_2x && has_fp8_out) {
      init_tile_coord_invariants(kTile1, cn, row_loop.counter);
      p_.s_sub_i32(kSTmp0, kSCEnd, kSCBegin);
      p_.s_and_i32_imm(kSTmp0, kSTmp0, 0xffffff00u);
      p_.s_add_i32(kSC256, kSCBegin, kSTmp0);
      const AnyLoop col_loop = begin_loop_rri(1u, kSCBegin, kSC256, 256);
      emit_vec_pass_block(2u, col_loop.counter, kSC256, needed_, 0u, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr,
                          nullptr, /*full_256_fp8=*/true);
      end_loop(col_loop);
      const Label lbl_skip_fp8_tail = p_.create_label();
      p_.s_cmp_geq_i32(kSpCond, kSC256, kSCEnd);
      p_.jmpr(lbl_skip_fp8_tail, Pred::sp(kSpCond));
      const AnyLoop tail_loop = begin_loop_rri(1u, kSC256, kSCEnd, 128);
      emit_vec_pass_block(1u, tail_loop.counter, kSCEnd, needed_, 0u, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr);
      end_loop(tail_loop);
      p_.bind(lbl_skip_fp8_tail);
    } else if (use_2x) {
      init_tile_coord_invariants(kTile1, cn, row_loop.counter);
      const AnyLoop col_loop = begin_loop_rri(1u, kSCBegin, kSCEnd, 256);
      emit_vec_pass_block(2u, col_loop.counter, kSCEnd, needed_, 0u, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr);
      end_loop(col_loop);
    } else {
      const AnyLoop col_loop = begin_loop_rri(1u, kSCBegin, kSCEnd, 128);
      emit_vec_pass_block(1u, col_loop.counter, kSCEnd, needed_, 0u, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr);
      end_loop(col_loop);
    }

    for (uint32_t id = 0; id < scalar_slot_.size(); ++id) {
      if (scalar_slot_[id] != kInvalidSlot) {
        persist_.release(scalar_slot_[id]);
        scalar_slot_[id] = kInvalidSlot;
      }
    }
    end_loop(row_loop);
    pool_.check_no_temp_leaks();
  }

  // Compute minimal boundary cut across multi-pass RowReduce DAG and assign
  // disjoint 256B-aligned VLM banks with liveness-based in-place bank reuse.
  VlmCachePlan build_vlm_cache_plan(const std::vector<uint32_t>& red_s1,
                                    const std::vector<uint32_t>& red_s2,
                                    bool has_2d_outputs) const {
    VlmCachePlan plan{};
    if (!enable_vlm_cache_ || red_s1.empty() || (red_s2.empty() && !has_2d_outputs)) {
      return plan;
    }
    const auto& nodes = spec_.ir.nodes;
    const auto& outputs = spec_.ir.outputs;
    const size_t n = nodes.size();

    std::vector<uint8_t> need_p0(n, 0u), need_p1(n, 0u), need_p2(n, 0u);
    for (uint32_t rid : red_s1) mark_deps_rec(nodes, nodes[rid].a, need_p0);
    for (uint32_t rid : red_s2) mark_deps_rec(nodes, nodes[rid].a, need_p1);
    if (has_2d_outputs) {
      for (const auto& o : outputs) {
        if (!o.is_row_scalar) mark_deps_rec(nodes, o.val_id, need_p2);
      }
    }

    // Minimal cut out of Pass 0 (`red_s1`): vector nodes computed in Pass 0 directly
    // consumed by Pass 1 (`red_s2`) or Pass 2 (2D outputs).
    std::vector<uint8_t> p0_to_p1(n, 0u), p0_to_p2(n, 0u);
    for (uint32_t rid : red_s2) {
      const uint32_t a = nodes[rid].a;
      if (need_p0[a] && nodes[a].is_vec) p0_to_p1[a] = 1u;
    }
    for (uint32_t u = 0; u < n; ++u) {
      if (need_p1[u] && !need_p0[u]) {
        for_each_ir_child(nodes[u], [&](uint32_t ch) {
          if (need_p0[ch] && nodes[ch].is_vec) p0_to_p1[ch] = 1u;
        });
      }
      if (need_p2[u] && !need_p0[u] && !need_p1[u]) {
        for_each_ir_child(nodes[u], [&](uint32_t ch) {
          if (need_p0[ch] && nodes[ch].is_vec) p0_to_p2[ch] = 1u;
        });
      }
    }
    if (has_2d_outputs) {
      for (const auto& o : outputs) {
        if (!o.is_row_scalar && need_p0[o.val_id] && nodes[o.val_id].is_vec) {
          p0_to_p2[o.val_id] = 1u;
        }
      }
    }

    // Minimal cut out of Pass 1 (`red_s2`): vector nodes newly computed in Pass 1
    // (not already in Pass 0) directly consumed by Pass 2 (2D outputs).
    std::vector<uint8_t> p1_to_p2(n, 0u);
    if (!red_s2.empty() && has_2d_outputs) {
      for (uint32_t u = 0; u < n; ++u) {
        if (need_p2[u] && !need_p0[u] && !need_p1[u]) {
          for_each_ir_child(nodes[u], [&](uint32_t ch) {
            if (need_p1[ch] && !need_p0[ch] && nodes[ch].is_vec) p1_to_p2[ch] = 1u;
          });
        }
      }
      for (const auto& o : outputs) {
        if (!o.is_row_scalar && need_p1[o.val_id] && !need_p0[o.val_id] &&
            nodes[o.val_id].is_vec) {
          p1_to_p2[o.val_id] = 1u;
        }
      }
    }

    // Interval coloring into VLM banks:
    //   - cut0 nodes surviving to Pass 2 (`[0, 2]`) get dedicated banks.
    //   - cut0 nodes dying at Pass 1 (`[0, 1]`) get banks that cut1 (`[1, 2]`) reuses in-place!
    std::vector<int32_t> cut0_bank(n, -1);
    std::vector<int32_t> cut1_bank(n, -1);
    std::vector<uint32_t> reusable_banks;
    uint32_t next_bank = 0u;

    for (uint32_t id = 0; id < n; ++id) {
      if (p0_to_p2[id]) {
        cut0_bank[id] = static_cast<int32_t>(next_bank++);
      }
    }
    for (uint32_t id = 0; id < n; ++id) {
      if (p0_to_p1[id] && !p0_to_p2[id]) {
        const uint32_t b = next_bank++;
        cut0_bank[id] = static_cast<int32_t>(b);
        reusable_banks.push_back(b);
      }
    }
    size_t reuse_idx = 0u;
    for (uint32_t id = 0; id < n; ++id) {
      if (p1_to_p2[id]) {
        if (reuse_idx < reusable_banks.size()) {
          cut1_bank[id] = static_cast<int32_t>(reusable_banks[reuse_idx++]);
        } else {
          cut1_bank[id] = static_cast<int32_t>(next_bank++);
        }
      }
    }

    if (next_bank == 0u) return plan;

    const uint32_t avail_slots = kTotalVlmSlots - kStaticVlmReserveSlots;  // 224 slots = 56 KiB
    const uint32_t bank_tiles_128 = avail_slots / (2u * next_bank);
    if (bank_tiles_128 == 0u) return plan;

    const uint32_t bank_bytes = bank_tiles_128 * 512u;  // 128 FP32 elems = 512 B per tile
    const uint32_t base_off = kStaticVlmReserveSlots * 256u;  // 8192 B

    plan.active = true;
    plan.num_banks = next_bank;
    plan.max_cached_cols = bank_tiles_128 * 128u;
    plan.p0.read_base.assign(n, -1);
    plan.p0.write_base.assign(n, -1);
    plan.p1.read_base.assign(n, -1);
    plan.p1.write_base.assign(n, -1);
    plan.p2.read_base.assign(n, -1);
    plan.p2.write_base.assign(n, -1);

    for (uint32_t id = 0; id < n; ++id) {
      if (cut0_bank[id] >= 0) {
        const int32_t off = static_cast<int32_t>(
            base_off + static_cast<uint32_t>(cut0_bank[id]) * bank_bytes);
        plan.p0.write_base[id] = off;
        if (p0_to_p1[id]) plan.p1.read_base[id] = off;
        if (p0_to_p2[id]) plan.p2.read_base[id] = off;
      }
      if (cut1_bank[id] >= 0) {
        const int32_t off = static_cast<int32_t>(
            base_off + static_cast<uint32_t>(cut1_bank[id]) * bank_bytes);
        plan.p1.write_base[id] = off;
        plan.p2.read_base[id] = off;
      }
    }
    return plan;
  }

  void emit_row_reduce_loop(const std::vector<uint32_t>& red_s1,
                            const std::vector<uint32_t>& red_s2,
                            bool has_inv_cols, VReg inv_cols_reg,
                            const ReduceMasks& rmasks,
                            const VlmCachePlan* cache_plan) {
    const auto& nodes = spec_.ir.nodes;
    const auto& outputs = spec_.ir.outputs;

    const AnyLoop row_loop = begin_loop_rri(0u, kSRStart, kSREnd, 1);
    p_.set_indx(kIRow, 0x02u, row_loop.counter);

    emit_scalar_stage(0u, has_inv_cols, inv_cols_reg);

    auto emit_reduce_stage = [&](const std::vector<uint32_t>& reds, uint8_t max_vec_stage,
                                 const VlmPassIO* vlm_io) {
      if (reds.empty()) return;
      std::vector<uint8_t> pass_need(nodes.size(), 0u);
      const std::vector<int32_t>* stop_bank = (vlm_io && !vlm_io->read_base.empty())
                                                  ? &vlm_io->read_base
                                                  : nullptr;
      for (uint32_t rid : reds) mark_deps_rec(nodes, nodes[rid].a, pass_need, stop_bank);

      const CoordNeeds cn = analyze_coord_needs(pass_need, /*include_2d_outputs=*/false, stop_bank);
      init_tile_coord_invariants(kTile0, cn, row_loop.counter);

      // Allocate and initialize persistent accumulators (_acc_lo, _acc_hi) per reduction.
      std::vector<std::pair<uint32_t, uint32_t>> acc_slots;
      acc_slots.reserve(reds.size());
      for (uint32_t rid : reds) {
        const uint32_t slo = persist_.alloc_slot(/*is_acc=*/true);
        const uint32_t shi = persist_.alloc_slot(/*is_acc=*/true);
        const uint32_t init_bits = (nodes[rid].op == IrOp::ReduceMax) ? 0xff800000u
                                 : (nodes[rid].op == IrOp::ReduceMin) ? 0x7f800000u
                                                                      : 0u;
        const auto& sl = persist_.get(slo);
        const auto& sh = persist_.get(shi);
        if (sl.kind == PersistSlot::Kind::Vrf) {
          p_.mov_vi(sl.vreg, init_bits, OpType::F32);
        } else {
          ScopedVReg tmp(pool_);
          p_.mov_vi(tmp, init_bits, OpType::F32);
          p_.st_l_v(sl.vlm_off, tmp);
        }
        if (sh.kind == PersistSlot::Kind::Vrf) {
          p_.mov_vi(sh.vreg, init_bits, OpType::F32);
        } else {
          ScopedVReg tmp(pool_);
          p_.mov_vi(tmp, init_bits, OpType::F32);
          p_.st_l_v(sh.vlm_off, tmp);
        }
        acc_slots.push_back({slo, shi});
      }

      persist_.ensure_headroom(14u);
      const bool use_2x = should_unroll_2x(pass_need, max_vec_stage, reds.size());
      if (use_2x) {
        init_tile_coord_invariants(kTile1, cn, row_loop.counter);
        const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCBegin, 256);
        emit_vec_pass_block(2u, col_loop.counter, kSCBegin, pass_need, max_vec_stage, cn,
                            /*emit_outputs=*/false, reds, acc_slots,
                            /*masked_tail=*/false, &rmasks, vlm_io);
        end_loop(col_loop);
      } else {
        const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCBegin, 128);
        emit_vec_pass_block(1u, col_loop.counter, kSCBegin, pass_need, max_vec_stage, cn,
                            /*emit_outputs=*/false, reds, acc_slots,
                            /*masked_tail=*/false, &rmasks, vlm_io);
        end_loop(col_loop);
      }

      // Masked tail if cols_full < cols.
      const Label lbl_skip_tail = p_.create_label();
      p_.s_cmp_geq_i32(kSpCond, kSCBegin, kSCols);
      p_.jmpr(lbl_skip_tail, Pred::sp(kSpCond));
      emit_vec_pass_block(1u, kSCBegin, kSCols, pass_need, max_vec_stage, cn,
                          /*emit_outputs=*/false, reds, acc_slots,
                          /*masked_tail=*/true, &rmasks, vlm_io);
      p_.bind(lbl_skip_tail);

      // Final 0-LUT horizontal reduction across the 64 lanes (all reductions interleaved in 1 block!).
      {
        VliwBlock b_red;
        std::unordered_map<uint32_t, VId> pc;
        for (size_t ri = 0; ri < reds.size(); ++ri) {
          const uint32_t rid = reds[ri];
          const IrOp op = nodes[rid].op;
          VId vlo = read_persistent(b_red, acc_slots[ri].first, pc);
          VId vhi = read_persistent(b_red, acc_slots[ri].second, pc);
          VId combined = (op == IrOp::ReduceSum || op == IrOp::ReduceSumSq)
                             ? v_reduce_nolut_add(b_red, rmasks, b_red.v_add_f32(vlo, vhi))
                             : (op == IrOp::ReduceMin)
                                   ? v_reduce_nolut_min(b_red, rmasks, b_red.v_min_f32(vlo, vhi))
                                   : v_reduce_nolut_max(b_red, rmasks, b_red.v_max_f32(vlo, vhi));
          const uint32_t dst_slot = persist_.alloc_slot(/*is_acc=*/false);
          scalar_slot_[rid] = dst_slot;
          write_persistent(b_red, dst_slot, combined);
        }
        b_red.emit_to(p_, pool_);
      }

      for (size_t ri = 0; ri < reds.size(); ++ri) {
        persist_.release(acc_slots[ri].first);
        persist_.release(acc_slots[ri].second);
      }
    };

    emit_reduce_stage(red_s1, 0u, cache_plan ? &cache_plan->p0 : nullptr);
    emit_scalar_stage(1u, has_inv_cols, inv_cols_reg);

    emit_reduce_stage(red_s2, 1u, cache_plan ? &cache_plan->p1 : nullptr);
    emit_scalar_stage(2u, has_inv_cols, inv_cols_reg);

    // Emit per-row scalar outputs (`st_tnsr {0, r, 0, 0, 0}`).
    bool has_2d_outputs = false;
    {
      VliwBlock b_sout;
      std::unordered_map<uint32_t, VId> pc;
      for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
        if (outputs[oi].is_row_scalar) {
          VId rv = read_persistent(b_sout, scalar_slot_[outputs[oi].val_id], pc);
          if (outputs[oi].dtype == DType::INT32) {
            rv = b_sout.v_convert_f32_to_i32(rv);
          } else if (outputs[oi].dtype == DType::UINT8) {
            rv = b_sout.v_convert_f32_to_i32(
                b_sout.v_min_f32_imm(b_sout.v_max_f32_imm(rv, 0.0f), 255.0f));
          }
          b_sout.st_tnsr(spec_.num_inputs + oi, kIRow, rv, st_sw::kNone);
        } else {
          has_2d_outputs = true;
        }
      }
      b_sout.emit_to(p_, pool_);
    }

    // Emit 2D outputs pass (single 2x loop with predicated Tile-1 store, zero remainder copy!).
    if (has_2d_outputs) {
      const VlmPassIO* vlm_io = cache_plan ? &cache_plan->p2 : nullptr;
      const std::vector<int32_t>* stop_bank = (vlm_io && !vlm_io->read_base.empty())
                                                  ? &vlm_io->read_base
                                                  : nullptr;
      std::vector<uint8_t> out_need(nodes.size(), 0u);
      for (const auto& o : outputs) {
        if (!o.is_row_scalar) mark_deps_rec(nodes, o.val_id, out_need, stop_bank);
      }
      const CoordNeeds cn = analyze_coord_needs(out_need, /*include_2d_outputs=*/true, stop_bank);
      init_tile_coord_invariants(kTile0, cn, row_loop.counter);
      persist_.ensure_headroom(16u);
      const bool use_2x = should_unroll_2x(out_need, /*max_stage=*/2u);
      bool has_fp8_out = false;
      for (const auto& o : outputs) {
        if (!o.is_row_scalar && o.dtype == DType::FP8_143) {
          has_fp8_out = true;
          break;
        }
      }
      if (use_2x && has_fp8_out) {
        init_tile_coord_invariants(kTile1, cn, row_loop.counter);
        p_.s_and_i32_imm(kSC256, kSCols, 0xffffff00u);
        const AnyLoop col_loop = begin_loop_iri(1u, 0, kSC256, 256);
        emit_vec_pass_block(2u, col_loop.counter, kSC256, out_need, 2u, cn,
                            /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr,
                            vlm_io, /*full_256_fp8=*/true);
        end_loop(col_loop);
        const Label lbl_skip_fp8_tail = p_.create_label();
        p_.s_cmp_geq_i32(kSpCond, kSC256, kSCols);
        p_.jmpr(lbl_skip_fp8_tail, Pred::sp(kSpCond));
        const AnyLoop tail_loop = begin_loop_rri(1u, kSC256, kSCols, 128);
        emit_vec_pass_block(1u, tail_loop.counter, kSCols, out_need, 2u, cn,
                            /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, vlm_io);
        end_loop(tail_loop);
        p_.bind(lbl_skip_fp8_tail);
      } else if (use_2x) {
        init_tile_coord_invariants(kTile1, cn, row_loop.counter);
        const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCols, 256);
        emit_vec_pass_block(2u, col_loop.counter, kSCols, out_need, 2u, cn,
                            /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, vlm_io);
        end_loop(col_loop);
      } else {
        const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCols, 128);
        emit_vec_pass_block(1u, col_loop.counter, kSCols, out_need, 2u, cn,
                            /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, vlm_io);
        end_loop(col_loop);
      }
    }

    for (uint32_t id = 0; id < scalar_slot_.size(); ++id) {
      if (scalar_slot_[id] != kInvalidSlot) {
        persist_.release(scalar_slot_[id]);
        scalar_slot_[id] = kInvalidSlot;
      }
    }

    end_loop(row_loop);
  }

  // ===========================================================================
  // RowReduceBuilder Lowering (ZERO duplicate middle 1x / remainder loops!)
  // ===========================================================================
  void compile_row_reduce() {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;

    std::vector<uint32_t> red_s1, red_s2;
    bool need_cols_f = false;
    bool need_inv_cols = false;
    for (uint32_t i = 0; i < nodes.size(); ++i) {
      if (!needed_[i]) continue;
      if (nodes[i].op == IrOp::ColsF32) need_cols_f = true;
      if (nodes[i].op == IrOp::InvColsF32) { need_cols_f = true; need_inv_cols = true; }
      if (is_reduce_op(nodes[i].op)) {
        if (nodes[i].stage == 1u) red_s1.push_back(i);
        else if (nodes[i].stage == 2u) red_s2.push_back(i);
      }
    }
    const bool has_any_reduce = !red_s1.empty() || !red_s2.empty();

    uint32_t cols_tid = UINT32_MAX;
    uint32_t rows_tid = UINT32_MAX;
    bool cols_div2 = false;
    bool has_2d_outputs = false;
    for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
      if (!outputs[oi].is_row_scalar) {
        has_2d_outputs = true;
        if (cols_tid == UINT32_MAX) {
          cols_tid = spec_.num_inputs + oi;
          rows_tid = spec_.num_inputs + oi;
        }
      }
    }
    if (cols_tid == UINT32_MAX) {
      rows_tid = spec_.num_inputs;
      for (const auto& inp : inputs) {
        if (inp.bcast == Broadcast::Full2D || inp.bcast == Broadcast::ColVec) {
          cols_tid = inp.tensor_idx;
          break;
        }
        if (inp.bcast == Broadcast::SplitHalf0) {
          cols_tid = inp.tensor_idx;
          cols_div2 = true;
          break;
        }
      }
      if (cols_tid == UINT32_MAX) {
        throw std::invalid_argument("compile_codegen_vliw: RowReduce requires a 2D/ColVec input");
      }
    }

    p_.ld_mmio(kSCols, tensor_dim_mmio_addr(cols_tid, 0u));
    p_.ld_mmio(kSRows, tensor_dim_mmio_addr(rows_tid, 1u));
    if (cols_div2) p_.s_shr_i32_imm(kSCols, kSCols, 1u);

    p_.s_add_irf(kIEnd, kIrfOffset, kIrfSize, 0x1fu);
    p_.s_mov_irf_dim(kSRStart, kIrfOffset, 0u);
    p_.s_mov_irf_dim(kSREnd, kIEnd, 0u);
    p_.s_min_i32(kSREnd, kSREnd, kSRows);

    p_.s_and_i32_imm(kSCBegin, kSCols, 0xffffff80u);  // cols_full = cols & ~127

    ReduceMasks rmasks{};
    if (has_any_reduce) {
      rmasks = emit_reduce_masks_init(p_, pool_, /*need_reduce=*/true);
    }

    bool has_inv_cols = false;
    VReg inv_cols_reg{0};
    if (need_cols_f) p_.s_convert_i32_to_f32(kSColsF, kSCols);
    if (need_inv_cols) {
      inv_cols_reg = pool_.alloc_pinned();
      has_inv_cols = true;
      VliwBlock b_inv;
      VId vcf = b_inv.v_mov_vs(kSColsF, OpType::F32);
      b_inv.export_to_vreg(inv_cols_reg, v_rcp_nonneg_f32(b_inv, vcf));
      b_inv.emit_to(p_, pool_);
    }

    p_.set_indx_imm(kIRow, 0x1du, 0u);

    const VlmCachePlan cache_plan = build_vlm_cache_plan(red_s1, red_s2, has_2d_outputs);
    if (cache_plan.active) {
      // Dynamic runtime dispatch on `cols <= cache_plan.max_cached_cols`:
      //   - Fast path: caches minimal cut-vertex vectors in 64 KiB on-chip VLM (0 HBM re-reads,
      //     0 redundant transcendental recomputation across multi-pass reductions & outputs).
      //   - Fallback path (`cols > max_cached_cols`): streaming multi-pass for arbitrary width.
      const Label lbl_streaming = p_.create_label();
      const Label lbl_done = p_.create_label();
      p_.s_mov_i32_imm(kSTmp0, cache_plan.max_cached_cols + 1u);
      p_.s_cmp_geq_i32(kSpCond, kSCols, kSTmp0);
      p_.jmpr(lbl_streaming, Pred::sp(kSpCond));

      const uint32_t saved_vlm_slots = pool_.vlm_slots_used();
      pool_.set_max_vlm_slots(kStaticVlmReserveSlots);
      emit_row_reduce_loop(red_s1, red_s2, has_inv_cols, inv_cols_reg, rmasks, &cache_plan);
      p_.jmpr(lbl_done);

      p_.bind(lbl_streaming);
      pool_.reset_vlm_slots(saved_vlm_slots);
      pool_.set_max_vlm_slots(kTotalVlmSlots);
      emit_row_reduce_loop(red_s1, red_s2, has_inv_cols, inv_cols_reg, rmasks, nullptr);

      p_.bind(lbl_done);
    } else {
      emit_row_reduce_loop(red_s1, red_s2, has_inv_cols, inv_cols_reg, rmasks, nullptr);
    }

    pool_.check_no_temp_leaks();
  }

  const CodegenKernelSpec& spec_;
  bool use_sw_loops_ = false;
  bool enable_vlm_cache_ = true;
  VliwProgram p_;
  VrfPool pool_;
  PersistentStore persist_;
  std::vector<uint8_t> needed_;
  std::vector<uint32_t> scalar_slot_;
};

}  // namespace

std::vector<uint8_t> compile_codegen_vliw(const CodegenKernelSpec& spec) {
  bool use_sw_loops = false;
  bool enable_vlm_cache = true;
  while (true) {
    try {
      CodegenVliwCompiler compiler(spec, use_sw_loops, enable_vlm_cache);
      return compiler.compile();
    } catch (const vliw::VlmBudgetExceededError&) {
      if (!enable_vlm_cache) throw;
      enable_vlm_cache = false;
    } catch (const vliw::LoopOffsetOverflowError&) {
      // Mega-DAG whose hardware loop body still exceeds Gaudi2's 64 KiB offset:
      // re-emit transparently using 32-bit PC-relative software loops (up to 2 GiB).
      if (use_sw_loops) throw;
      use_sw_loops = true;
    }
  }
}

}  // namespace gaudirt::ops
