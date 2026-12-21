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
constexpr SReg kSRows{28};        // rows (dead after s_min_i32(kSREnd, kSRows); reused as kSLoopBound)
constexpr SReg kSLoopBound{28};   // Aligned inner-loop bound (c_256 / c_512 / r_full4)
constexpr SReg kSRStart{27};      // r_start
constexpr SReg kSREnd{26};        // r_end
constexpr SReg kSCBegin{25};      // Pointwise: c_begin | RowReduce: cols_full
constexpr SReg kSCEnd{24};        // Pointwise: c_end
constexpr SReg kSVlmAddr{24};     // RowReduce: dynamic VLM byte offset (c * 4)
constexpr SReg kSC1{23};          // Tile 1 column index (c + 128) in 2x unrolled loops
constexpr SReg kSColsF{22};       // RowReduce: (float)cols (unused in Pointwise)
constexpr SReg kSwLoopR{21};      // Software loop outer counter (only if body > 64 KiB)
constexpr SReg kSwLoopC{20};      // Software loop inner counter (only if body > 64 KiB)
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
  std::vector<int32_t> read_base;    // node_id -> VLM byte base >= 0, or -1
  std::vector<int32_t> write_base;   // node_id -> VLM byte base >= 0, or -1
  std::vector<uint8_t> is_16b_slot;  // node_id -> 1 if 1-slot (256B/128-elem raw BF16/FP16), 0 if 2-slot FP32
};

struct PreloadColVec {
  uint32_t node_id = 0;
  uint32_t tensor_idx = 0;
  DType dtype = DType::BF16;
  int32_t vlm_base = 0;
  bool is_16b = true;
};

struct VlmCachePlan {
  bool active = false;
  uint32_t max_cached_cols = 0;
  uint32_t total_slots_per_tile = 0;
  std::vector<PreloadColVec> preloads;  // ColVec inputs hoisted into VLM once before row_loop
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
    std::vector<std::array<VId, 2>> raw_16b_val(nodes.size());
    std::vector<uint8_t> raw_16b_is_fp16(nodes.size(), 0u);
    auto get_wave = [&](uint32_t nid, std::array<VId, 4>& out) {
      if (!nodes[nid].is_vec) {
        VId sv = read_persistent(blk, scalar_slot_[nid], p_cache);
        for (uint32_t k = 0; k < w; ++k) out[k] = sv;
      } else {
        for (uint32_t k = 0; k < w; ++k) out[k] = vec_val[nid][k];
      }
    };

    // Track whether a 1-slot VLM-cached node is ONLY directly stored to matching 16-bit outputs
    // in Pass 2 (so we can skip converting it to FP32 if no other vector op consumes it!).
    std::vector<uint8_t> need_f32_in_block(nodes.size(), 0u);
    if (emit_outputs && vlm_io && !vlm_io->read_base.empty()) {
      for (uint32_t id = 0; id < nodes.size(); ++id) {
        if (!pass_need[id] || !nodes[id].is_vec || nodes[id].stage > max_vec_stage) continue;
        if (vlm_io->read_base[id] >= 0) continue;
        for_each_ir_child(nodes[id], [&](uint32_t ch) { need_f32_in_block[ch] = 1u; });
      }
      for (const auto& o : outputs) {
        if (o.is_row_scalar) continue;
        const uint32_t oid = o.val_id;
        const bool match_16b =
            (vlm_io->read_base[oid] >= 0 && vlm_io->is_16b_slot[oid] != 0u) &&
            ((o.dtype == DType::BF16 &&
              ((nodes[oid].op == IrOp::Input && inputs[nodes[oid].a].dtype == DType::BF16) ||
               nodes[oid].op == IrOp::CastBf16)) ||
             (o.dtype == DType::FP16 &&
              ((nodes[oid].op == IrOp::Input && inputs[nodes[oid].a].dtype == DType::FP16) ||
               nodes[oid].op == IrOp::CastFp16)));
        if (!match_16b) need_f32_in_block[oid] = 1u;
      }
    } else {
      std::fill(need_f32_in_block.begin(), need_f32_in_block.end(), 1u);
    }

    for (uint32_t id = 0; id < nodes.size(); ++id) {
      if (!pass_need[id] || !nodes[id].is_vec || nodes[id].stage > max_vec_stage) continue;
      const IrNode& n = nodes[id];

      const int32_t rbase = (vlm_io && !vlm_io->read_base.empty()) ? vlm_io->read_base[id] : -1;
      const int32_t wbase = (vlm_io && !vlm_io->write_base.empty()) ? vlm_io->write_base[id] : -1;
      const bool slot_16b = (vlm_io && !vlm_io->is_16b_slot.empty() && vlm_io->is_16b_slot[id] != 0u);

      if (rbase >= 0) {
        if (slot_16b) {
          // Reload 1-slot (256B/128-elem) raw BF16/FP16 tile from on-chip VLM (0 HBM reads!).
          const bool is_fp16 = (n.op == IrOp::Input && inputs[n.a].dtype == DType::FP16) ||
                               (n.op == IrOp::CastFp16);
          raw_16b_is_fp16[id] = is_fp16 ? 1u : 0u;
          blk.s_shl_i32_imm(kSTmp0, c_reg, 1u);
          blk.s_add_i32_imm(kSTmp1, kSTmp0, rbase);
          VId raw0 = blk.ld_l_v_s(kSTmp1, Pred::always());
          raw_16b_val[id][0] = raw0;
          if (need_f32_in_block[id]) {
            VPair p0 = is_fp16 ? blk.v_convert_f16_to_f32_all(raw0)
                               : blk.v_convert_bf16_to_f32_all(raw0);
            vec_val[id][0] = p0.lo;
            vec_val[id][1] = p0.hi;
          }
          if (n_tiles == 2u) {
            blk.s_add_i32_imm(kSTmp1, kSTmp0, rbase + 256);
            VId raw1 = blk.ld_l_v_s(kSTmp1, pred_t1);
            raw_16b_val[id][1] = raw1;
            if (need_f32_in_block[id]) {
              VPair p1 = is_fp16 ? blk.v_convert_f16_to_f32_all(raw1)
                                 : blk.v_convert_bf16_to_f32_all(raw1);
              vec_val[id][2] = p1.lo;
              vec_val[id][3] = p1.hi;
            }
          }
          continue;
        }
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
        if (wbase >= 0 && slot_16b && (inp.dtype == DType::BF16 || inp.dtype == DType::FP16)) {
          const bool is_fp16 = (inp.dtype == DType::FP16);
          const IReg c0 = (inp.bcast == Broadcast::ColVec) ? kTile0.col_lo
                        : (inp.bcast == Broadcast::SplitHalf1) ? kTile0.sh1_lo
                                                               : kTile0.full_lo;
          VId raw0 = blk.ld_tnsr(inp.tensor_idx, c0, ld_sw::kUnpack);
          blk.s_shl_i32_imm(kSTmp0, c_reg, 1u);
          blk.s_add_i32_imm(kSTmp1, kSTmp0, wbase);
          blk.st_l_v_s(kSTmp1, raw0, Pred::always());
          VPair t0 = is_fp16 ? blk.v_convert_f16_to_f32_all(raw0)
                             : blk.v_convert_bf16_to_f32_all(raw0);
          vec_val[id][0] = t0.lo;
          vec_val[id][1] = t0.hi;
          if (n_tiles == 2u) {
            const IReg c1 = (inp.bcast == Broadcast::ColVec) ? kTile1.col_lo
                          : (inp.bcast == Broadcast::SplitHalf1) ? kTile1.sh1_lo
                                                                 : kTile1.full_lo;
            VId raw1 = blk.ld_tnsr(inp.tensor_idx, c1, ld_sw::kUnpack);
            blk.s_add_i32_imm(kSTmp1, kSTmp0, wbase + 256);
            blk.st_l_v_s(kSTmp1, raw1, pred_t1);
            VPair t1 = is_fp16 ? blk.v_convert_f16_to_f32_all(raw1)
                               : blk.v_convert_bf16_to_f32_all(raw1);
            vec_val[id][2] = t1.lo;
            vec_val[id][3] = t1.hi;
          }
          continue;
        }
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
          if (wbase >= 0 && slot_16b) {
            blk.s_shl_i32_imm(kSTmp0, c_reg, 1u);
          }
          for (uint32_t t = 0; t < n_tiles; ++t) {
            VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va[2u * t], va[2u * t + 1u])
                             : blk.v_convert_f32_to_f16_all(va[2u * t], va[2u * t + 1u]);
            if (wbase >= 0 && slot_16b) {
              blk.s_add_i32_imm(kSTmp1, kSTmp0, wbase + static_cast<int32_t>(t * 256u));
              blk.st_l_v_s(kSTmp1, pk, (t == 0u) ? Pred::always() : pred_t1);
            }
            VPair back = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                                 : blk.v_convert_f16_to_f32_all(pk);
            vec_val[id][2u * t] = back.lo;
            vec_val[id][2u * t + 1u] = back.hi;
          }
          if (wbase >= 0 && slot_16b) continue;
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
          if (raw_16b_val[o.val_id][t].valid() &&
              ((o.dtype == DType::BF16 && raw_16b_is_fp16[o.val_id] == 0u) ||
               (o.dtype == DType::FP16 && raw_16b_is_fp16[o.val_id] != 0u))) {
            blk.st_tnsr(spec_.num_inputs + oi, tc.full_lo, raw_16b_val[o.val_id][t],
                        st_sw::kPack, pred);
            continue;
          }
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

  // Unified 2D output column loop shared by Pointwise and RowReduce:
  //   - When 2x unrolling + FP8_143 output: aligned 256-elem native hardware pack loop
  //     (`convert.bf16 all_lanes -> f8_143` + single full 256B `st_tnsr pack PCK_16_TO_8`)
  //     plus 128-elem remainder loop for trailing `< 256` columns.
  //   - Otherwise: single 2x (predicated Tile-1) or 1x column loop.
  void emit_2d_output_col_loop(SReg c_start, bool start_is_zero, SReg c_end,
                               const std::vector<uint8_t>& out_need,
                               uint8_t max_stage,
                               const CoordNeeds& cn,
                               SReg r_reg,
                               const VlmPassIO* vlm_io) {
    init_tile_coord_invariants(kTile0, cn, r_reg);
    const bool use_2x = should_unroll_2x(out_need, max_stage);
    bool has_fp8_out = false;
    for (const auto& o : spec_.ir.outputs) {
      if (!o.is_row_scalar && o.dtype == DType::FP8_143) {
        has_fp8_out = true;
        break;
      }
    }
    if (use_2x && has_fp8_out) {
      init_tile_coord_invariants(kTile1, cn, r_reg);
      if (start_is_zero) {
        p_.s_and_i32_imm(kSLoopBound, c_end, 0xffffff00u);
      } else {
        p_.s_sub_i32(kSTmp0, c_end, c_start);
        p_.s_max_i32_imm(kSTmp0, kSTmp0, 0);
        p_.s_and_i32_imm(kSTmp0, kSTmp0, 0xffffff00u);
        p_.s_add_i32(kSLoopBound, c_start, kSTmp0);
      }
      const AnyLoop col_loop = start_is_zero
                                   ? begin_loop_iri(1u, 0, kSLoopBound, 256)
                                   : begin_loop_rri(1u, c_start, kSLoopBound, 256);
      emit_vec_pass_block(2u, col_loop.counter, kSLoopBound, out_need, max_stage, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr,
                          vlm_io, /*full_256_fp8=*/true);
      end_loop(col_loop);

      const Label lbl_skip_fp8_tail = p_.create_label();
      p_.s_cmp_geq_i32(kSpCond, kSLoopBound, c_end);
      p_.jmpr(lbl_skip_fp8_tail, Pred::sp(kSpCond));
      const AnyLoop tail_loop = begin_loop_rri(1u, kSLoopBound, c_end, 128);
      emit_vec_pass_block(1u, tail_loop.counter, c_end, out_need, max_stage, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, vlm_io);
      end_loop(tail_loop);
      p_.bind(lbl_skip_fp8_tail);
    } else if (use_2x) {
      init_tile_coord_invariants(kTile1, cn, r_reg);
      const AnyLoop col_loop = start_is_zero
                                   ? begin_loop_iri(1u, 0, c_end, 256)
                                   : begin_loop_rri(1u, c_start, c_end, 256);
      emit_vec_pass_block(2u, col_loop.counter, c_end, out_need, max_stage, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, vlm_io);
      end_loop(col_loop);
    } else {
      const AnyLoop col_loop = start_is_zero
                                   ? begin_loop_iri(1u, 0, c_end, 128)
                                   : begin_loop_rri(1u, c_start, c_end, 128);
      emit_vec_pass_block(1u, col_loop.counter, c_end, out_need, max_stage, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, vlm_io);
      end_loop(col_loop);
    }
  }

  // ===========================================================================
  // PointwiseBuilder Lowering:
  //   1. `c`-outer / `r`-inner `ColVec` Hoisting + 4x Row Unroll (when ColVec
  //      inputs exist and fit in VRFs: loads col_scale/bias ONCE across all rows!)
  //   2. Standard `r`-outer / `c`-inner unified 2D output loop otherwise.
  // ===========================================================================
  void compile_pointwise_colvec_hoisted(const std::vector<uint32_t>& colvec_nodes,
                                        const CoordNeeds& cn) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;

    // Skip entire core if r_start >= r_end (avoids wasted ColVec HBM loads on idle cores).
    const Label lbl_done = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSRStart, kSREnd);
    p_.jmpr(lbl_done, Pred::sp(kSpCond));

    // Precompute r_last = r_end - 1 in kSLoopBound (S28) for OOB-safe clamped 4x row loop.
    p_.s_add_i32_imm(kSLoopBound, kSREnd, -1);

    std::vector<uint32_t> rowvec_nodes;
    bool all_rowvec_f32 = true;
    for (uint32_t id = 0; id < nodes.size(); ++id) {
      if (needed_[id] && !nodes[id].is_vec && nodes[id].op == IrOp::Input) {
        rowvec_nodes.push_back(id);
        if (inputs[nodes[id].a].dtype != DType::FP32) all_rowvec_f32 = false;
      }
    }
    const bool has_row_vec = !rowvec_nodes.empty();
    const bool can_bcast64_rowvec = (rowvec_nodes.size() == 1u && all_rowvec_f32);

    // 4 disjoint row-tile IRF coordinate sets (dim 0 set once per c strip; dim 1 updated per row).
    static constexpr std::array<IReg, 4> kRowIrf{IReg{16}, IReg{17}, IReg{18}, IReg{19}};
    static constexpr std::array<IReg, 4> kFullLo{kIT0FullLo, kIT0Sh1Lo, kIT1FullLo, kIT1Sh1Lo};
    static constexpr std::array<IReg, 4> kFullHi{kIT0FullHi, kIT0Sh1Hi, kIT1FullHi, kIT1Sh1Hi};
    for (uint32_t k = 0; k < 4u; ++k) {
      if (has_row_vec) p_.set_indx_imm(kRowIrf[k], 0x1du, 0u);
      if (cn.need_full_lo) p_.set_indx_imm(kFullLo[k], 0x1cu, 0u);
      if (cn.need_full_hi) p_.set_indx_imm(kFullHi[k], 0x1cu, 0u);
    }
    if (cn.need_col_lo) p_.set_indx_imm(kTile0.col_lo, 0x1eu, 0u);
    if (cn.need_col_hi) p_.set_indx_imm(kTile0.col_hi, 0x1eu, 0u);

    auto emit_colvec_outer_loop = [&](bool rowvec_bcast64) {
      const AnyLoop col_loop = begin_loop_rri(0u, kSCBegin, kSCEnd, 128);

      // 1. Set dim 0 (`c` and `c+64`) ONCE for all 4 row-tiles & ColVec coords, then hoist ColVecs!
      std::vector<std::pair<VReg, VReg>> hoisted_regs;
      hoisted_regs.reserve(colvec_nodes.size());
      std::unordered_map<uint32_t, std::pair<VReg, VReg>> colvec_map;
      for (uint32_t cid : colvec_nodes) {
        VReg vlo = pool_.alloc_temp();
        VReg vhi = pool_.alloc_temp();
        hoisted_regs.push_back({vlo, vhi});
        colvec_map.emplace(cid, std::make_pair(vlo, vhi));
      }
      {
        VliwBlock b_hoist;
        if (cn.need_col_lo) b_hoist.set_indx(kTile0.col_lo, 0x01u, col_loop.counter);
        for (uint32_t k = 0; k < 4u; ++k) {
          if (cn.need_full_lo) b_hoist.set_indx(kFullLo[k], 0x01u, col_loop.counter);
        }
        if (cn.need_col_hi || cn.need_full_hi) {
          b_hoist.s_add_i32_imm(kSTmp1, col_loop.counter, 64);
          if (cn.need_col_hi) b_hoist.set_indx(kTile0.col_hi, 0x01u, kSTmp1);
          for (uint32_t k = 0; k < 4u; ++k) {
            if (cn.need_full_hi) b_hoist.set_indx(kFullHi[k], 0x01u, kSTmp1);
          }
        }
        for (uint32_t cid : colvec_nodes) {
          const auto& inp = inputs[nodes[cid].a];
          VPair p = emit_vec_load_ssa(b_hoist, inp, kTile0);
          const auto [vlo, vhi] = colvec_map.at(cid);
          b_hoist.export_to_vreg(vlo, p.lo);
          b_hoist.export_to_vreg(vhi, p.hi);
        }
        b_hoist.emit_to(p_, pool_);
      }

      auto emit_rows_block = [&](uint32_t n_rows, SReg r0_reg) {
        VliwBlock blk;
        // SRegs available inside Pointwise (kSColsF = S22 is unused in Pointwise!):
        // Clamped + predicated 4x row loop: handles ALL M (including M=2,3,5 Decode!) in
        // ONE interleaved VliwBlock with ZERO tail loop and ZERO OOB/in-place hazards!
        static constexpr std::array<SReg, 4> kRowS{kSTmp0, kSTmp1, kSC1, kSColsF};
        static constexpr std::array<SpReg, 4> kRowSp{SpReg{0}, SpReg{3}, SpReg{4}, SpReg{5}};
        std::array<SReg, 4> r_s{r0_reg, kRowS[1], kRowS[2], kRowS[3]};
        std::array<Pred, 4> st_pred{Pred::always(), Pred::always(), Pred::always(), Pred::always()};
        for (uint32_t k = 1u; k < n_rows; ++k) {
          blk.s_add_i32_imm(r_s[k], r0_reg, static_cast<int32_t>(k));
          blk.s_cmp_less_i32(kRowSp[k], r_s[k], kSREnd);
          blk.s_min_i32(r_s[k], r_s[k], kSLoopBound);
          st_pred[k] = Pred::sp(kRowSp[k]);
        }
        for (uint32_t k = 0u; k < n_rows; ++k) {
          if (has_row_vec) blk.set_indx(kRowIrf[k], 0x02u, r_s[k]);
          if (cn.need_full_lo) blk.set_indx(kFullLo[k], 0x02u, r_s[k]);
          if (cn.need_full_hi) blk.set_indx(kFullHi[k], 0x02u, r_s[k]);
        }

        // Issue all scalar RowVec gen_addr calls upfront when not using 4-cycle broadcast ld_tnsr!
        uint8_t next_ad = 0u;
        std::unordered_map<uint64_t, AdReg> row_ads;
        if (has_row_vec && !rowvec_bcast64) {
          for (uint32_t id = 0; id < nodes.size(); ++id) {
            if (!needed_[id] || nodes[id].is_vec || nodes[id].op != IrOp::Input) continue;
            const uint32_t tid = inputs[nodes[id].a].tensor_idx;
            for (uint32_t k = 0u; k < n_rows; ++k) {
              if (next_ad < 8u) {
                AdReg ad{next_ad++};
                blk.gen_addr(ad, tid, kRowIrf[k]);
                row_ads.emplace((static_cast<uint64_t>(id) << 2u) | k, ad);
              }
            }
          }
        }

        // Bind hoisted ColVec VRFs once per block.
        std::unordered_map<uint32_t, VPair> hoisted_vids;
        for (const auto& kv : colvec_map) {
          hoisted_vids.emplace(kv.first, VPair{blk.bind_vreg(kv.second.first),
                                               blk.bind_vreg(kv.second.second)});
        }

        std::vector<std::array<VId, 4>> sc_val(nodes.size());
        std::vector<std::array<VPair, 4>> vec_val(nodes.size());

        auto get_lane = [&](uint32_t nid, uint32_t k, bool is_hi) -> VId {
          if (!nodes[nid].is_vec) return sc_val[nid][k];
          return is_hi ? vec_val[nid][k].hi : vec_val[nid][k].lo;
        };

        for (uint32_t id = 0; id < nodes.size(); ++id) {
          if (!needed_[id]) continue;
          const IrNode& n = nodes[id];
          if (!n.is_vec) {
            if (n.op == IrOp::Input) {
              const auto& inp = inputs[n.a];
              if (rowvec_bcast64 && inp.dtype == DType::FP32) {
                // Fast-path for 64-wide broadcast RowVec ({64, rows}): 1x 4-cycle vector ld_tnsr!
                for (uint32_t k = 0u; k < n_rows; ++k) {
                  sc_val[id][k] = blk.ld_tnsr(inp.tensor_idx, kRowIrf[k], ld_sw::kNone);
                }
              } else {
                for (uint32_t k = 0u; k < n_rows; ++k) {
                  AdReg ad{static_cast<uint8_t>(k)};
                  const uint64_t key = (static_cast<uint64_t>(id) << 2u) | k;
                  if (auto it = row_ads.find(key); it != row_ads.end()) {
                    ad = it->second;
                  } else {
                    blk.gen_addr(ad, inp.tensor_idx, kRowIrf[k]);
                  }
                  const SReg st = kRowS[k];
                  blk.ld_g(st, ad);
                  if (inp.dtype == DType::BF16) {
                    blk.s_convert_bf16_to_f32(st, st);
                    sc_val[id][k] = blk.v_mov_vs(st, OpType::F32);
                  } else if (inp.dtype == DType::FP16) {
                    blk.s_convert_f16_to_f32(st, st);
                    sc_val[id][k] = blk.v_mov_vs(st, OpType::F32);
                  } else if (inp.dtype == DType::INT32) {
                    sc_val[id][k] = blk.v_convert_i32_to_f32(blk.v_mov_vs(st, OpType::I32));
                  } else if (inp.dtype == DType::UINT8) {
                    blk.s_and_i32_imm(st, st, 0xffu);
                    sc_val[id][k] = blk.v_convert_i32_to_f32(blk.v_mov_vs(st, OpType::I32));
                  } else {
                    sc_val[id][k] = blk.v_mov_vs(st, OpType::F32);
                  }
                }
              }
            } else if (n.op == IrOp::ScalarSrf) {
              VId sv = blk.v_mov_vs(SReg{static_cast<uint8_t>(n.a)}, OpType::F32);
              for (uint32_t k = 0u; k < n_rows; ++k) sc_val[id][k] = sv;
            } else if (n.op == IrOp::ConstF32) {
              VId cv = blk.v_const_f32(n.imm);
              for (uint32_t k = 0u; k < n_rows; ++k) sc_val[id][k] = cv;
            } else {
              const bool has_b = (n.op == IrOp::Add || n.op == IrOp::Sub || n.op == IrOp::Mul ||
                                  n.op == IrOp::Div || n.op == IrOp::Min || n.op == IrOp::Max ||
                                  n.op == IrOp::CmpEq || n.op == IrOp::CmpNe ||
                                  n.op == IrOp::CmpLt || n.op == IrOp::CmpLe ||
                                  n.op == IrOp::CmpGt || n.op == IrOp::CmpGe ||
                                  n.op == IrOp::Clamp || n.op == IrOp::Where);
              const bool has_c = (n.op == IrOp::Clamp || n.op == IrOp::Where);
              for (uint32_t k = 0u; k < n_rows; ++k) {
                VId va = sc_val[n.a][k];
                VId vb = has_b ? sc_val[n.b][k] : va;
                VId vc = has_c ? sc_val[n.c][k] : va;
                sc_val[id][k] = emit_ssa_op_single(blk, n.op, va, vb, vc);
              }
            }
            continue;
          }

          // Vector node
          if (auto it = hoisted_vids.find(id); it != hoisted_vids.end()) {
            for (uint32_t k = 0u; k < n_rows; ++k) vec_val[id][k] = it->second;
            continue;
          }
          if (n.op == IrOp::Input) {
            const auto& inp = inputs[n.a];
            for (uint32_t k = 0u; k < n_rows; ++k) {
              TileCoords tc{kFullLo[k], kFullHi[k], kTile0.col_lo, kTile0.col_hi,
                            kTile0.sh1_lo, kTile0.sh1_hi};
              vec_val[id][k] = emit_vec_load_ssa(blk, inp, tc);
            }
          } else if (n.op == IrOp::CastBf16 || n.op == IrOp::CastFp16) {
            const bool is_bf16 = (n.op == IrOp::CastBf16);
            for (uint32_t k = 0u; k < n_rows; ++k) {
              VId alo = get_lane(n.a, k, false);
              VId ahi = get_lane(n.a, k, true);
              VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(alo, ahi)
                               : blk.v_convert_f32_to_f16_all(alo, ahi);
              vec_val[id][k] = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                                       : blk.v_convert_f16_to_f32_all(pk);
            }
          } else {
            const bool has_b = (n.op == IrOp::Add || n.op == IrOp::Sub || n.op == IrOp::Mul ||
                                n.op == IrOp::Div || n.op == IrOp::Min || n.op == IrOp::Max ||
                                n.op == IrOp::CmpEq || n.op == IrOp::CmpNe ||
                                n.op == IrOp::CmpLt || n.op == IrOp::CmpLe ||
                                n.op == IrOp::CmpGt || n.op == IrOp::CmpGe ||
                                n.op == IrOp::Clamp || n.op == IrOp::Where);
            const bool has_c = (n.op == IrOp::Clamp || n.op == IrOp::Where);
            for (uint32_t k = 0u; k < n_rows; ++k) {
              VId alo = get_lane(n.a, k, false), ahi = get_lane(n.a, k, true);
              VId blo = has_b ? get_lane(n.b, k, false) : alo;
              VId bhi = has_b ? get_lane(n.b, k, true) : ahi;
              VId clo = has_c ? get_lane(n.c, k, false) : alo;
              VId chi = has_c ? get_lane(n.c, k, true) : ahi;
              vec_val[id][k] = VPair{emit_ssa_op_single(blk, n.op, alo, blo, clo),
                                     emit_ssa_op_single(blk, n.op, ahi, bhi, chi)};
            }
          }
        }

        // Emit all 2D output stores across the n_rows rows.
        for (uint32_t k = 0u; k < n_rows; ++k) {
          TileCoords tc{kFullLo[k], kFullHi[k], kTile0.col_lo, kTile0.col_hi,
                        kTile0.sh1_lo, kTile0.sh1_hi};
          bool fp8_partial_set = false;
          for (uint32_t oi = 0u; oi < outputs.size(); ++oi) {
            const auto& o = outputs[oi];
            if (o.is_row_scalar) continue;
            emit_vec_store_ssa(blk, oi, o.dtype, tc,
                               get_lane(o.val_id, k, false), get_lane(o.val_id, k, true),
                               col_loop.counter, st_pred[k], fp8_partial_set, true);
          }
        }

        blk.emit_to(p_, pool_);
      };

      const bool use_4x = should_unroll_2x(needed_, /*max_stage=*/0u) && pool_.num_free() >= 18u;
      if (use_4x) {
        const AnyLoop r_loop = begin_loop_rri(1u, kSRStart, kSREnd, 4);
        emit_rows_block(4u, r_loop.counter);
        end_loop(r_loop);
      } else {
        const AnyLoop r_loop = begin_loop_rri(1u, kSRStart, kSREnd, 1);
        emit_rows_block(1u, r_loop.counter);
        end_loop(r_loop);
      }

      for (const auto& kv : hoisted_regs) {
        pool_.free(kv.first);
        pool_.free(kv.second);
      }
      end_loop(col_loop);
    };

    if (can_bcast64_rowvec) {
      const uint32_t rv_tid = inputs[nodes[rowvec_nodes[0]].a].tensor_idx;
      const Label lbl_scalar_rv = p_.create_label();
      p_.ld_mmio(kSTmp0, tensor_dim_mmio_addr(rv_tid, 0u));
      p_.s_mov_i32_imm(kSTmp1, 64u);
      p_.s_cmp_eq_i32(kSpCond, kSTmp0, kSTmp1);
      p_.jmpr(lbl_scalar_rv, Pred::sp(kSpCond, /*inv=*/true));
      emit_colvec_outer_loop(/*rowvec_bcast64=*/true);
      p_.jmpr(lbl_done);
      p_.bind(lbl_scalar_rv);
      emit_colvec_outer_loop(/*rowvec_bcast64=*/false);
    } else {
      emit_colvec_outer_loop(/*rowvec_bcast64=*/false);
    }
    p_.bind(lbl_done);
    pool_.check_no_temp_leaks();
  }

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

    // Check eligibility for c-outer / r-inner ColVec hoisting + 4x row unroll:
    // eliminates M-1 redundant HBM reads of col_scale / bias across all rows!
    std::vector<uint32_t> colvec_nodes;
    bool has_split_pair = false;
    bool has_sub16_out = false;
    for (uint32_t id = 0; id < spec_.ir.nodes.size(); ++id) {
      if (!needed_[id] || !spec_.ir.nodes[id].is_vec || spec_.ir.nodes[id].op != IrOp::Input) continue;
      const auto bcast = spec_.ir.inputs[spec_.ir.nodes[id].a].bcast;
      if (bcast == Broadcast::ColVec) colvec_nodes.push_back(id);
      if (bcast == Broadcast::SplitHalf0 || bcast == Broadcast::SplitHalf1) has_split_pair = true;
    }
    for (const auto& o : spec_.ir.outputs) {
      if (!o.is_row_scalar && (o.dtype == DType::FP8_143 || o.dtype == DType::UINT8)) {
        has_sub16_out = true;
        break;
      }
    }
    if (!colvec_nodes.empty() && colvec_nodes.size() <= 4u && !has_split_pair && !has_sub16_out) {
      compile_pointwise_colvec_hoisted(colvec_nodes, cn);
      return;
    }

    p_.set_indx_imm(kIRow, 0x1du, 0u);

    const AnyLoop row_loop = begin_loop_rri(0u, kSRStart, kSREnd, 1);
    p_.set_indx(kIRow, 0x02u, row_loop.counter);

    emit_scalar_stage(0u, false, VReg{0});
    persist_.ensure_headroom(18u);

    emit_2d_output_col_loop(kSCBegin, /*start_is_zero=*/false, kSCEnd,
                            needed_, /*max_stage=*/0u, cn, row_loop.counter, nullptr);

    for (uint32_t id = 0; id < scalar_slot_.size(); ++id) {
      if (scalar_slot_[id] != kInvalidSlot) {
        persist_.release(scalar_slot_[id]);
        scalar_slot_[id] = kInvalidSlot;
      }
    }
    end_loop(row_loop);
    pool_.check_no_temp_leaks();
  }

  // Detect single-input BF16 Full2D min/max/absmax reduction eligible for 4x-unrolled
  // (512 BF16/iter) native BF16 VPU execution (`ld_tnsr(kNone)` + `v_abs/max/min_bf16`).
  bool is_native_bf16_minmax_reduce(const std::vector<uint32_t>& reds,
                                    const VlmPassIO* vlm_io) const {
    if (reds.size() != 1u) return false;
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const IrNode& rn = nodes[reds[0]];
    if (rn.op != IrOp::ReduceAbsMax && rn.op != IrOp::ReduceMax && rn.op != IrOp::ReduceMin) {
      return false;
    }
    const IrNode& xn = nodes[rn.a];
    if (xn.op != IrOp::Input || inputs[xn.a].dtype != DType::BF16 ||
        inputs[xn.a].bcast != Broadcast::Full2D) {
      return false;
    }
    if (vlm_io) {
      if (!vlm_io->read_base.empty() && vlm_io->read_base[rn.a] >= 0) return false;
      if (!vlm_io->write_base.empty() && vlm_io->write_base[rn.a] >= 0) return false;
    }
    return true;
  }

  // Detect single-input BF16 Full2D sum-of-squares reduction eligible for native
  // `mac.bf16 acc_fp32` (1 VPU op / 128 elems instead of convert + 2x mac.f32) with
  // optional 1-slot raw-BF16 VLM writeback.
  bool is_native_bf16_sumsq_reduce(const std::vector<uint32_t>& reds,
                                   const VlmPassIO* vlm_io) const {
    if (reds.size() != 1u) return false;
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const IrNode& rn = nodes[reds[0]];
    if (rn.op != IrOp::ReduceSumSq) return false;
    const IrNode& xn = nodes[rn.a];
    if (xn.op != IrOp::Input || inputs[xn.a].dtype != DType::BF16 ||
        inputs[xn.a].bcast != Broadcast::Full2D) {
      return false;
    }
    if (vlm_io) {
      if (!vlm_io->read_base.empty() && vlm_io->read_base[rn.a] >= 0) return false;
      if (!vlm_io->write_base.empty() && vlm_io->write_base[rn.a] >= 0) {
        if (vlm_io->is_16b_slot.empty() || vlm_io->is_16b_slot[rn.a] == 0u) return false;
      }
    }
    return true;
  }

  // Detect single-2D-output `Mul(Input(BF16, Full2D), Pow2Scalar) -> FP8_143` eligible
  // for 2x256 (512 BF16->FP8/iter) native BF16 execution (`ld_tnsr(kNone)` + `v_mul_bf16`
  // + `v_convert_bf16_to_f8_all` + `st_tnsr(kPack | kPack16To8)`).
  bool is_native_bf16_pow2_fp8_output(const VlmPassIO* vlm_io,
                                      uint32_t* out_oi = nullptr,
                                      uint32_t* x_tid = nullptr,
                                      uint32_t* pow2_scalar_id = nullptr) const {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;
    uint32_t found_oi = UINT32_MAX;
    for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
      if (outputs[oi].is_row_scalar) continue;
      if (found_oi != UINT32_MAX || outputs[oi].dtype != DType::FP8_143) return false;
      found_oi = oi;
    }
    if (found_oi == UINT32_MAX) return false;
    const IrNode& root = nodes[outputs[found_oi].val_id];
    if (root.op != IrOp::Mul) return false;

    auto match_pair = [&](uint32_t xid, uint32_t sid) -> bool {
      const IrNode& xn = nodes[xid];
      const IrNode& sn = nodes[sid];
      if (xn.op != IrOp::Input || inputs[xn.a].dtype != DType::BF16 ||
          inputs[xn.a].bcast != Broadcast::Full2D) {
        return false;
      }
      if (sn.is_vec || (sn.op != IrOp::Pow2Inv && sn.op != IrOp::Pow2Ceil)) return false;
      if (vlm_io && !vlm_io->read_base.empty() && vlm_io->read_base[xid] >= 0) return false;
      if (out_oi) *out_oi = found_oi;
      if (x_tid) *x_tid = inputs[xn.a].tensor_idx;
      if (pow2_scalar_id) *pow2_scalar_id = sid;
      return true;
    };
    return match_pair(root.a, root.b) || match_pair(root.b, root.a);
  }

  // Emit 4x-unrolled (512 BF16/iter) native BF16 ReduceAbsMax / ReduceMax / ReduceMin!
  void emit_native_bf16_minmax_reduce(uint32_t rid, SReg r_reg,
                                      const std::vector<uint8_t>& pass_need,
                                      uint8_t max_vec_stage,
                                      const CoordNeeds& cn,
                                      const ReduceMasks& rmasks) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const IrNode& rn = nodes[rid];
    const uint32_t x_tid = inputs[nodes[rn.a].a].tensor_idx;
    const bool is_abs = (rn.op == IrOp::ReduceAbsMax);
    const bool is_min = (rn.op == IrOp::ReduceMin);
    const AccOp aop = is_min ? AccOp::MinBf16 : AccOp::MaxBf16;
    const uint32_t init_bf16 = is_abs ? 0x00000000u : (is_min ? 0x7f807f80u : 0xff80ff80u);

    persist_.ensure_headroom(16u);
    std::array<VReg, 4> acc{pool_.alloc_temp(), pool_.alloc_temp(),
                            pool_.alloc_temp(), pool_.alloc_temp()};
    for (uint32_t k = 0; k < 4u; ++k) {
      p_.mov_vi(acc[k], init_bf16, OpType::I32);
    }

    static constexpr std::array<IReg, 4> kCoords{
        kIT0FullLo, kIT0FullHi, kIT1FullLo, kIT1FullHi};
    for (IReg ir : kCoords) {
      p_.set_indx_imm(ir, 0x1cu, 0u);
      p_.set_indx(ir, 0x02u, r_reg);
    }

    // 1. Main 4x-unrolled 512-BF16/iter native loop (`cols_512 = cols & ~511`).
    p_.s_and_i32_imm(kSLoopBound, kSCols, 0xfffffe00u);
    {
      const AnyLoop loop512 = begin_loop_iri(1u, 0, kSLoopBound, 512);
      VliwBlock blk;
      blk.set_indx(kCoords[0], 0x01u, loop512.counter);
      blk.s_add_i32_imm(kSTmp0, loop512.counter, 128);
      blk.set_indx(kCoords[1], 0x01u, kSTmp0);
      blk.s_add_i32_imm(kSTmp1, loop512.counter, 256);
      blk.set_indx(kCoords[2], 0x01u, kSTmp1);
      blk.s_add_i32_imm(kSC1, loop512.counter, 384);
      blk.set_indx(kCoords[3], 0x01u, kSC1);
      for (uint32_t k = 0; k < 4u; ++k) {
        VId v = blk.ld_tnsr(x_tid, kCoords[k], ld_sw::kNone);
        if (is_abs) v = blk.v_abs_bf16(v);
        blk.acc_update(acc[k], v, aop);
      }
      blk.emit_to(p_, pool_);
      end_loop(loop512);
    }

    // 2. Remainder 128-BF16/iter loop (`cols_512 .. cols_full`).
    const Label lbl_skip_rem128 = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSLoopBound, kSCBegin);
    p_.jmpr(lbl_skip_rem128, Pred::sp(kSpCond));
    {
      const AnyLoop loop128 = begin_loop_rri(1u, kSLoopBound, kSCBegin, 128);
      VliwBlock blk;
      blk.set_indx(kCoords[0], 0x01u, loop128.counter);
      VId v = blk.ld_tnsr(x_tid, kCoords[0], ld_sw::kNone);
      if (is_abs) v = blk.v_abs_bf16(v);
      blk.acc_update(acc[0], v, aop);
      blk.emit_to(p_, pool_);
      end_loop(loop128);
    }
    p_.bind(lbl_skip_rem128);

    // 3. Combine 4 BF16 accumulators -> FP32 (acc_lo, acc_hi), merge optional masked tail, reduce!
    const uint32_t slo = persist_.alloc_slot(/*is_acc=*/true);
    const uint32_t shi = persist_.alloc_slot(/*is_acc=*/true);
    {
      VliwBlock blk;
      VId a0 = blk.bind_vreg(acc[0]), a1 = blk.bind_vreg(acc[1]);
      VId a2 = blk.bind_vreg(acc[2]), a3 = blk.bind_vreg(acc[3]);
      VId m01 = is_min ? blk.v_min_bf16(a0, a1) : blk.v_max_bf16(a0, a1);
      VId m23 = is_min ? blk.v_min_bf16(a2, a3) : blk.v_max_bf16(a2, a3);
      VId mall = is_min ? blk.v_min_bf16(m01, m23) : blk.v_max_bf16(m01, m23);
      VPair fp = blk.v_convert_bf16_to_f32_all(mall);
      write_persistent(blk, slo, fp.lo);
      write_persistent(blk, shi, fp.hi);
      blk.emit_to(p_, pool_);
    }
    for (VReg r : acc) pool_.free(r);

    const Label lbl_skip_tail = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSCBegin, kSCols);
    p_.jmpr(lbl_skip_tail, Pred::sp(kSpCond));
    init_tile_coord_invariants(kTile0, cn, r_reg);
    emit_vec_pass_block(1u, kSCBegin, kSCols, pass_need, max_vec_stage, cn,
                        /*emit_outputs=*/false, {rid}, {{slo, shi}},
                        /*masked_tail=*/true, &rmasks, nullptr);
    p_.bind(lbl_skip_tail);

    {
      VliwBlock b_red;
      std::unordered_map<uint32_t, VId> pc;
      VId vlo = read_persistent(b_red, slo, pc);
      VId vhi = read_persistent(b_red, shi, pc);
      VId combined = is_min ? v_reduce_nolut_min(b_red, rmasks, b_red.v_min_f32(vlo, vhi))
                            : v_reduce_nolut_max(b_red, rmasks, b_red.v_max_f32(vlo, vhi));
      const uint32_t dst_slot = persist_.alloc_slot(/*is_acc=*/false);
      scalar_slot_[rid] = dst_slot;
      write_persistent(b_red, dst_slot, combined);
      b_red.emit_to(p_, pool_);
    }
    persist_.release(slo);
    persist_.release(shi);
  }

  // Emit 2x-unrolled (256 BF16/iter) native `mac.bf16 acc_fp32` ReduceSumSq with optional
  // 1-slot raw-BF16 VLM cache writeback (1 VPU op / 128 elems, 2x VLM capacity!).
  void emit_native_bf16_sumsq_reduce(uint32_t rid, SReg r_reg,
                                     const ReduceMasks& rmasks,
                                     const VlmPassIO* vlm_io) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const uint32_t xid = nodes[rid].a;
    const uint32_t x_tid = inputs[nodes[xid].a].tensor_idx;
    const int32_t wbase = (vlm_io && !vlm_io->write_base.empty()) ? vlm_io->write_base[xid] : -1;

    persist_.ensure_headroom(14u);
    DReg acc0 = pool_.alloc_temp_pair();
    DReg acc1 = pool_.alloc_temp_pair();
    p_.mov_vi(acc0.lo(), 0u, OpType::F32);
    p_.mov_vi(acc0.hi(), 0u, OpType::F32);
    p_.mov_vi(acc1.lo(), 0u, OpType::F32);
    p_.mov_vi(acc1.hi(), 0u, OpType::F32);

    p_.set_indx_imm(kTile0.full_lo, 0x1cu, 0u);
    p_.set_indx(kTile0.full_lo, 0x02u, r_reg);
    p_.set_indx_imm(kTile1.full_lo, 0x1cu, 0u);
    p_.set_indx(kTile1.full_lo, 0x02u, r_reg);

    // 1. Main 2x-unrolled 256-BF16/iter loop (`0 .. cols_full`, step 256).
    {
      const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCBegin, 256);
      VliwBlock blk;
      blk.set_indx(kTile0.full_lo, 0x01u, col_loop.counter);
      blk.s_add_i32_imm(kSC1, col_loop.counter, 128);
      blk.s_cmp_less_i32(kSpCond, kSC1, kSCBegin);
      const Pred pred_t1 = Pred::sp(kSpCond);
      blk.set_indx(kTile1.full_lo, 0x01u, kSC1);

      VId raw0 = blk.ld_tnsr(x_tid, kTile0.full_lo, ld_sw::kUnpack);
      VId raw1 = blk.ld_tnsr(x_tid, kTile1.full_lo, ld_sw::kUnpack);
      if (wbase >= 0) {
        blk.s_shl_i32_imm(kSTmp0, col_loop.counter, 1u);
        blk.s_add_i32_imm(kSTmp1, kSTmp0, wbase);
        blk.st_l_v_s(kSTmp1, raw0, Pred::always());
        blk.s_add_i32_imm(kSTmp1, kSTmp0, wbase + 256);
        blk.st_l_v_s(kSTmp1, raw1, pred_t1);
      }
      blk.acc_update(acc0.lo(), raw0, AccOp::MacBf16Sq, Pred::always());
      blk.acc_update(acc1.lo(), raw1, AccOp::MacBf16Sq, pred_t1);
      blk.emit_to(p_, pool_);
      end_loop(col_loop);
    }

    // 2. Masked FP32 tail if `cols_full < cols` (also caches raw BF16 tile to VLM if wbase >= 0).
    const Label lbl_skip_tail = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSCBegin, kSCols);
    p_.jmpr(lbl_skip_tail, Pred::sp(kSpCond));
    {
      VliwBlock blk;
      blk.set_indx(kTile0.full_lo, 0x01u, kSCBegin);
      VId raw = blk.ld_tnsr(x_tid, kTile0.full_lo, ld_sw::kUnpack);
      if (wbase >= 0) {
        blk.s_shl_i32_imm(kSTmp0, kSCBegin, 1u);
        blk.s_add_i32_imm(kSTmp1, kSTmp0, wbase);
        blk.st_l_v_s(kSTmp1, raw, Pred::always());
      }
      VPair fp = blk.v_convert_bf16_to_f32_all(raw);
      VId lane_lo = blk.v_add_i32_s(blk.bind_vreg(rmasks.lane_id), kSCBegin);
      VId lane_hi = blk.v_add_i32_imm(lane_lo, 64);
      VId vzero = blk.v_const_f32(0.0f);
      VId mlo = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_lo, kSCols, fp.lo, vzero);
      VId mhi = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_hi, kSCols, fp.hi, vzero);
      blk.acc_update(acc0.lo(), mlo, AccOp::MacSq);
      blk.acc_update(acc0.hi(), mhi, AccOp::MacSq);
      blk.emit_to(p_, pool_);
    }
    p_.bind(lbl_skip_tail);

    // 3. Horizontal reduction across both DReg accumulators.
    {
      VliwBlock b_red;
      VId s0 = b_red.v_add_f32(b_red.bind_vreg(acc0.lo()), b_red.bind_vreg(acc0.hi()));
      VId s1 = b_red.v_add_f32(b_red.bind_vreg(acc1.lo()), b_red.bind_vreg(acc1.hi()));
      VId combined = v_reduce_nolut_add(b_red, rmasks, b_red.v_add_f32(s0, s1));
      const uint32_t dst_slot = persist_.alloc_slot(/*is_acc=*/false);
      scalar_slot_[rid] = dst_slot;
      write_persistent(b_red, dst_slot, combined);
      b_red.emit_to(p_, pool_);
    }
    pool_.free_pair(acc0);
    pool_.free_pair(acc1);
  }

  // Emit 2x256 (512 BF16->FP8/iter) native BF16 Pow2 quant output loop + 256 & 128 tails!
  void emit_native_bf16_pow2_fp8_output(uint32_t out_oi, uint32_t x_tid, uint32_t pow2_scalar_id,
                                        const std::vector<uint8_t>& out_need,
                                        const CoordNeeds& cn, SReg r_reg) {
    const uint32_t out_tid = spec_.num_inputs + out_oi;
    persist_.ensure_headroom(16u);
    VReg gain_bf16 = pool_.alloc_temp();
    {
      VliwBlock b_gain;
      std::unordered_map<uint32_t, VId> pc;
      VId inv = read_persistent(b_gain, scalar_slot_[pow2_scalar_id], pc);
      b_gain.export_to_vreg(gain_bf16, b_gain.v_convert_f32_to_bf16_all(inv, inv));
      b_gain.emit_to(p_, pool_);
    }

    static constexpr std::array<IReg, 8> kCoords{
        IReg{16}, IReg{17}, IReg{18}, IReg{19}, IReg{20}, IReg{21}, IReg{22}, IReg{23}};
    for (IReg ir : kCoords) {
      p_.set_indx_imm(ir, 0x1cu, 0u);
      p_.set_indx(ir, 0x02u, r_reg);
    }
    constexpr uint16_t kPack8 = static_cast<uint16_t>(st_sw::kPack | st_sw::kPack16To8);

    // 1. Main 1024-elem (4 x 256B full-packed store) native BF16 loop (`cols_1024 = cols & ~1023`).
    //    4 interleaved 256-elem chains completely hide 4-cyc ld_tnsr & 6-cyc mul.bf16 latencies!
    p_.s_and_i32_imm(kSLoopBound, kSCols, 0xfffffc00u);
    {
      const AnyLoop loop1024 = begin_loop_iri(1u, 0, kSLoopBound, 1024);
      VliwBlock blk;
      VId g = blk.bind_vreg(gain_bf16);
      blk.set_indx(kCoords[0], 0x01u, loop1024.counter);
      static constexpr std::array<SReg, 3> kOffS{kSTmp0, kSTmp1, kSC1};
      for (uint32_t k = 1u; k < 8u; ++k) {
        const SReg sr = kOffS[(k - 1u) % 3u];
        blk.s_add_i32_imm(sr, loop1024.counter, static_cast<int32_t>(k * 128u));
        blk.set_indx(kCoords[k], 0x01u, sr);
      }
      std::array<VId, 8> u{};
      for (uint32_t k = 0u; k < 8u; ++k) {
        u[k] = blk.v_mul_bf16(blk.ld_tnsr(x_tid, kCoords[k], ld_sw::kNone), g);
      }
      for (uint32_t p = 0u; p < 4u; ++p) {
        VId q = blk.v_convert_bf16_to_f8_all(u[2u * p], u[2u * p + 1u], /*clip_fp=*/true);
        blk.st_tnsr(out_tid, kCoords[2u * p], q, kPack8);
      }
      blk.emit_to(p_, pool_);
      end_loop(loop1024);
    }

    // 2. Remainder 256-elem native BF16 loop (`cols_1024 .. cols_256`, 0..3 iterations).
    p_.s_and_i32_imm(kSTmp0, kSCols, 0xffffff00u);
    const Label lbl_skip_256 = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSLoopBound, kSTmp0);
    p_.jmpr(lbl_skip_256, Pred::sp(kSpCond));
    {
      const AnyLoop loop256 = begin_loop_rri(1u, kSLoopBound, kSTmp0, 256);
      VliwBlock blk;
      VId g = blk.bind_vreg(gain_bf16);
      blk.set_indx(kCoords[0], 0x01u, loop256.counter);
      blk.s_add_i32_imm(kSTmp1, loop256.counter, 128);
      blk.set_indx(kCoords[1], 0x01u, kSTmp1);
      VId u0 = blk.v_mul_bf16(blk.ld_tnsr(x_tid, kCoords[0], ld_sw::kNone), g);
      VId u1 = blk.v_mul_bf16(blk.ld_tnsr(x_tid, kCoords[1], ld_sw::kNone), g);
      VId q01 = blk.v_convert_bf16_to_f8_all(u0, u1, /*clip_fp=*/true);
      blk.st_tnsr(out_tid, kCoords[0], q01, kPack8);
      blk.emit_to(p_, pool_);
      end_loop(loop256);
    }
    p_.bind(lbl_skip_256);
    pool_.free(gain_bf16);

    // 3. Optional `< 256` partial tail via standard 1x FP8 store path (handles arbitrary cols).
    p_.s_and_i32_imm(kSLoopBound, kSCols, 0xffffff00u);
    const Label lbl_skip_tail = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSLoopBound, kSCols);
    p_.jmpr(lbl_skip_tail, Pred::sp(kSpCond));
    init_tile_coord_invariants(kTile0, cn, r_reg);
    {
      const AnyLoop tail_loop = begin_loop_rri(1u, kSLoopBound, kSCols, 128);
      emit_vec_pass_block(1u, tail_loop.counter, kSCols, out_need, 2u, cn,
                          /*emit_outputs=*/true, {}, {}, /*masked_tail=*/false, nullptr, nullptr);
      end_loop(tail_loop);
    }
    p_.bind(lbl_skip_tail);
  }

  // Compute minimal boundary cut across multi-pass RowReduce DAG and assign
  // compact 1-slot (BF16/FP16) / 2-slot (FP32) VLM banks with liveness reuse
  // plus one-time ColVec VLM hoisting outside row_loop!
  VlmCachePlan build_vlm_cache_plan(const std::vector<uint32_t>& red_s1,
                                    const std::vector<uint32_t>& red_s2,
                                    bool has_2d_outputs) const {
    VlmCachePlan plan{};
    if (!enable_vlm_cache_ || red_s1.empty() || (red_s2.empty() && !has_2d_outputs)) {
      return plan;
    }
    // Skip FP32 VLM caching when the entire RowReduce runs native 128-lane BF16 end-to-end
    // (e.g. fp8_pow2_quant: 4x-unrolled BF16 absmax + 2x256 BF16->FP8 pack!).
    if (red_s2.empty() && has_2d_outputs &&
        is_native_bf16_minmax_reduce(red_s1, nullptr) &&
        is_native_bf16_pow2_fp8_output(nullptr)) {
      return plan;
    }

    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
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

    // Identify ColVec BF16/FP16 inputs consumed in any pass (hoisted ONCE outside row_loop!).
    std::vector<uint8_t> is_preload_colvec(n, 0u);
    for (uint32_t id = 0; id < n; ++id) {
      if (!needed_[id] || !nodes[id].is_vec || nodes[id].op != IrOp::Input) continue;
      const auto& inp = inputs[nodes[id].a];
      if (inp.bcast == Broadcast::ColVec &&
          (inp.dtype == DType::BF16 || inp.dtype == DType::FP16)) {
        is_preload_colvec[id] = 1u;
        // Preloaded ColVec is read directly from its hoisted bank (never a per-row cut write).
        p0_to_p1[id] = 0u;
        p0_to_p2[id] = 0u;
        p1_to_p2[id] = 0u;
      }
    }

    auto node_is_16b_bank = [&](uint32_t id) -> bool {
      if (nodes[id].op == IrOp::Input) {
        const DType dt = inputs[nodes[id].a].dtype;
        return dt == DType::BF16 || dt == DType::FP16;
      }
      return nodes[id].op == IrOp::CastBf16 || nodes[id].op == IrOp::CastFp16;
    };

    // Variable-width VLM bank allocation (1 slot = 256B/128-elem for BF16/FP16 inputs;
    // 2 slots = 512B/128-elem for FP32 cut-vertices) with width-compatible bank reuse!
    std::vector<uint32_t> bank_width;  // 1 or 2 slots per 128-elem tile
    std::vector<int32_t> preload_bank(n, -1);
    std::vector<int32_t> cut0_bank(n, -1);
    std::vector<int32_t> cut1_bank(n, -1);
    std::vector<uint32_t> reusable_banks;

    for (uint32_t id = 0; id < n; ++id) {
      if (is_preload_colvec[id]) {
        preload_bank[id] = static_cast<int32_t>(bank_width.size());
        bank_width.push_back(1u);
      }
    }
    for (uint32_t id = 0; id < n; ++id) {
      if (p0_to_p2[id]) {
        cut0_bank[id] = static_cast<int32_t>(bank_width.size());
        bank_width.push_back(node_is_16b_bank(id) ? 1u : 2u);
      }
    }
    for (uint32_t id = 0; id < n; ++id) {
      if (p0_to_p1[id] && !p0_to_p2[id]) {
        const uint32_t b = static_cast<uint32_t>(bank_width.size());
        cut0_bank[id] = static_cast<int32_t>(b);
        bank_width.push_back(node_is_16b_bank(id) ? 1u : 2u);
        reusable_banks.push_back(b);
      }
    }
    std::vector<uint8_t> reused(reusable_banks.size(), 0u);
    for (uint32_t id = 0; id < n; ++id) {
      if (p1_to_p2[id]) {
        const uint32_t need_w = node_is_16b_bank(id) ? 1u : 2u;
        int32_t picked = -1;
        for (size_t ri = 0; ri < reusable_banks.size(); ++ri) {
          if (!reused[ri] && bank_width[reusable_banks[ri]] >= need_w) {
            picked = static_cast<int32_t>(reusable_banks[ri]);
            reused[ri] = 1u;
            break;
          }
        }
        if (picked >= 0) {
          cut1_bank[id] = picked;
        } else {
          cut1_bank[id] = static_cast<int32_t>(bank_width.size());
          bank_width.push_back(need_w);
        }
      }
    }

    uint32_t total_slots = 0u;
    for (uint32_t w : bank_width) total_slots += w;
    if (total_slots == 0u) return plan;

    const uint32_t avail_slots = kTotalVlmSlots - kStaticVlmReserveSlots;  // 224 slots = 56 KiB
    const uint32_t bank_tiles_128 = avail_slots / total_slots;
    if (bank_tiles_128 == 0u) return plan;

    std::vector<uint32_t> bank_byte_off(bank_width.size(), 0u);
    uint32_t cur_off = kStaticVlmReserveSlots * 256u;  // 8192 B
    for (size_t b = 0; b < bank_width.size(); ++b) {
      bank_byte_off[b] = cur_off;
      cur_off += bank_width[b] * bank_tiles_128 * 256u;
    }

    plan.active = true;
    plan.total_slots_per_tile = total_slots;
    plan.max_cached_cols = bank_tiles_128 * 128u;
    plan.p0.read_base.assign(n, -1);
    plan.p0.write_base.assign(n, -1);
    plan.p0.is_16b_slot.assign(n, 0u);
    plan.p1.read_base.assign(n, -1);
    plan.p1.write_base.assign(n, -1);
    plan.p1.is_16b_slot.assign(n, 0u);
    plan.p2.read_base.assign(n, -1);
    plan.p2.write_base.assign(n, -1);
    plan.p2.is_16b_slot.assign(n, 0u);

    for (uint32_t id = 0; id < n; ++id) {
      if (preload_bank[id] >= 0) {
        const int32_t off = static_cast<int32_t>(bank_byte_off[static_cast<size_t>(preload_bank[id])]);
        const auto& inp = inputs[nodes[id].a];
        plan.preloads.push_back(PreloadColVec{id, inp.tensor_idx, inp.dtype, off, true});
        if (need_p0[id]) { plan.p0.read_base[id] = off; plan.p0.is_16b_slot[id] = 1u; }
        if (need_p1[id]) { plan.p1.read_base[id] = off; plan.p1.is_16b_slot[id] = 1u; }
        if (need_p2[id]) { plan.p2.read_base[id] = off; plan.p2.is_16b_slot[id] = 1u; }
      }
      if (cut0_bank[id] >= 0) {
        const int32_t off = static_cast<int32_t>(bank_byte_off[static_cast<size_t>(cut0_bank[id])]);
        const uint8_t s16 = node_is_16b_bank(id) ? 1u : 0u;
        plan.p0.write_base[id] = off;
        plan.p0.is_16b_slot[id] = s16;
        if (p0_to_p1[id]) { plan.p1.read_base[id] = off; plan.p1.is_16b_slot[id] = s16; }
        if (p0_to_p2[id]) { plan.p2.read_base[id] = off; plan.p2.is_16b_slot[id] = s16; }
      }
      if (cut1_bank[id] >= 0) {
        const int32_t off = static_cast<int32_t>(bank_byte_off[static_cast<size_t>(cut1_bank[id])]);
        const uint8_t s16 = node_is_16b_bank(id) ? 1u : 0u;
        plan.p1.write_base[id] = off;
        plan.p1.is_16b_slot[id] = s16;
        plan.p2.read_base[id] = off;
        plan.p2.is_16b_slot[id] = s16;
      }
    }
    return plan;
  }

  void emit_preload_colvecs(const VlmCachePlan& plan) {
    if (plan.preloads.empty()) return;
    const Label lbl_skip = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSRStart, kSREnd);
    p_.jmpr(lbl_skip, Pred::sp(kSpCond));
    p_.set_indx_imm(kTile0.col_lo, 0x1eu, 0u);
    const AnyLoop ploop = begin_loop_iri(0u, 0, kSCols, 128);
    {
      VliwBlock blk;
      blk.set_indx(kTile0.col_lo, 0x01u, ploop.counter);
      blk.s_shl_i32_imm(kSTmp0, ploop.counter, 1u);
      for (const auto& pc : plan.preloads) {
        VId raw = blk.ld_tnsr(pc.tensor_idx, kTile0.col_lo, ld_sw::kUnpack);
        blk.s_add_i32_imm(kSTmp1, kSTmp0, pc.vlm_base);
        blk.st_l_v_s(kSTmp1, raw, Pred::always());
      }
      blk.emit_to(p_, pool_);
    }
    end_loop(ploop);
    p_.bind(lbl_skip);
  }

  void emit_row_reduce_loop(const std::vector<uint32_t>& red_s1,
                            const std::vector<uint32_t>& red_s2,
                            bool has_inv_cols, VReg inv_cols_reg,
                            const ReduceMasks& rmasks,
                            const VlmCachePlan* cache_plan) {
    const auto& nodes = spec_.ir.nodes;
    const auto& outputs = spec_.ir.outputs;

    if (cache_plan && !cache_plan->preloads.empty()) {
      emit_preload_colvecs(*cache_plan);
    }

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

      if (is_native_bf16_minmax_reduce(reds, vlm_io)) {
        emit_native_bf16_minmax_reduce(reds[0], row_loop.counter, pass_need, max_vec_stage, cn, rmasks);
        return;
      }
      if (is_native_bf16_sumsq_reduce(reds, vlm_io) && pool_.num_free() >= 14u) {
        emit_native_bf16_sumsq_reduce(reds[0], row_loop.counter, rmasks, vlm_io);
        return;
      }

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

    // Emit 2D outputs pass (native BF16 Pow2->FP8 fast-path or unified 2D output col loop).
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
      uint32_t pow2_oi = 0u, pow2_xtid = 0u, pow2_sid = 0u;
      if (is_native_bf16_pow2_fp8_output(vlm_io, &pow2_oi, &pow2_xtid, &pow2_sid)) {
        emit_native_bf16_pow2_fp8_output(pow2_oi, pow2_xtid, pow2_sid, out_need, cn,
                                         row_loop.counter);
      } else {
        persist_.ensure_headroom(16u);
        emit_2d_output_col_loop(SReg{0}, /*start_is_zero=*/true, kSCols,
                                out_need, /*max_stage=*/2u, cn, row_loop.counter, vlm_io);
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
  // Generic 8-Row Pure-VRF (`cols <= 128`) & 4-Row VLM (`cols <= max_4row_cols`)
  // SIMD-Packed RowReduce Lowering:
  //   - Packs 8 or 4 rows into 1 horizontal reduction + 1 Stage-1 scalar DAG
  //     (rsqrt/rcp/exp), hoists ColVec & row-invariant Pass-2 subexpressions once
  //     across rows, uses native `mac.bf16 acc_fp32` when eligible, and directly
  //     stores raw 16-bit cut-vertex outputs with 0 redundant conversions.
  // ===========================================================================
  struct PackedMultiRowPlan {
    bool active = false;
    uint32_t rid = 0;
    PackReduceOp pack_op = PackReduceOp::Add;
    uint32_t cut_id = 0;
    DType cut_dtype = DType::BF16;
    bool cut_is_input = false;
    bool can_use_mac_bf16 = false;
    bool zero_preserving_p0 = false;
    bool need_full_hi = false;
    uint32_t s1_out_id = 0;
    uint32_t max_4row_cols = 0;
    std::array<int32_t, 4> cut_vlm_base{};
    std::vector<PreloadColVec> preloads;
    std::vector<uint8_t> need_p0;
    std::vector<uint8_t> need_p2;
    std::vector<uint8_t> is_row_inv;       // Pass-2 (or Pass-0) vector nodes invariant across rows
    std::vector<uint32_t> hoist_frontier;  // Row-invariant vector nodes consumed by row-dep ops (for 8-row reg)
    std::vector<uint8_t> stage0_used_in_loop;
  };

  PackedMultiRowPlan analyze_packed_multirow_plan(const std::vector<uint32_t>& red_s1,
                                                  const std::vector<uint32_t>& red_s2,
                                                  bool has_2d_outputs) const {
    PackedMultiRowPlan plan{};
    if (!enable_vlm_cache_ || red_s1.size() != 1u || !red_s2.empty() || !has_2d_outputs) {
      return plan;
    }
    if (is_native_bf16_minmax_reduce(red_s1, nullptr) && is_native_bf16_pow2_fp8_output(nullptr)) {
      return plan;
    }

    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;
    const size_t n = nodes.size();

    for (const auto& o : outputs) {
      if (o.is_row_scalar) return plan;
      if (o.dtype == DType::FP8_143 || o.dtype == DType::UINT8) return plan;
      if (o.dtype == DType::FP32 || o.dtype == DType::INT32) plan.need_full_hi = true;
    }

    std::vector<uint32_t> preload_ids;
    for (uint32_t id = 0; id < n; ++id) {
      if (!needed_[id] || nodes[id].op != IrOp::Input) continue;
      const auto& inp = inputs[nodes[id].a];
      if (!nodes[id].is_vec || inp.bcast == Broadcast::RowVec) return plan;
      if (inp.bcast == Broadcast::SplitHalf0 || inp.bcast == Broadcast::SplitHalf1) return plan;
      if (inp.bcast == Broadcast::ColVec) {
        if (inp.dtype != DType::BF16 && inp.dtype != DType::FP16) return plan;
        preload_ids.push_back(id);
      } else if (inp.dtype == DType::FP32 || inp.dtype == DType::INT32) {
        plan.need_full_hi = true;
      }
    }
    if (preload_ids.size() > 2u) return plan;

    const uint32_t rid = red_s1[0];
    plan.rid = rid;
    const IrOp rop = nodes[rid].op;
    plan.pack_op = (rop == IrOp::ReduceSum || rop == IrOp::ReduceSumSq) ? PackReduceOp::Add
                 : (rop == IrOp::ReduceMin)                            ? PackReduceOp::Min
                                                                       : PackReduceOp::Max;

    plan.need_p0.assign(n, 0u);
    plan.need_p2.assign(n, 0u);
    mark_deps_rec(nodes, nodes[rid].a, plan.need_p0);
    for (const auto& o : outputs) {
      mark_deps_rec(nodes, o.val_id, plan.need_p2);
    }

    std::vector<uint8_t> is_preload(n, 0u);
    for (uint32_t id : preload_ids) is_preload[id] = 1u;

    // Minimal cut between Pass 0 and Pass 2 (excluding hoisted ColVec inputs).
    std::vector<uint8_t> p0_to_p2(n, 0u);
    for (uint32_t u = 0; u < n; ++u) {
      if (plan.need_p2[u] && !plan.need_p0[u]) {
        for_each_ir_child(nodes[u], [&](uint32_t ch) {
          if (plan.need_p0[ch] && nodes[ch].is_vec && !is_preload[ch]) p0_to_p2[ch] = 1u;
        });
      }
    }
    for (const auto& o : outputs) {
      if (plan.need_p0[o.val_id] && nodes[o.val_id].is_vec && !is_preload[o.val_id]) {
        p0_to_p2[o.val_id] = 1u;
      }
    }

    uint32_t cut_count = 0u;
    for (uint32_t id = 0; id < n; ++id) {
      if (p0_to_p2[id]) {
        plan.cut_id = id;
        ++cut_count;
      }
    }
    if (cut_count != 1u) return plan;

    const IrNode& cn = nodes[plan.cut_id];
    if (cn.op == IrOp::Input) {
      const auto& inp = inputs[cn.a];
      if (inp.bcast != Broadcast::Full2D ||
          (inp.dtype != DType::BF16 && inp.dtype != DType::FP16)) {
        return plan;
      }
      plan.cut_dtype = inp.dtype;
      plan.cut_is_input = true;
    } else if (cn.op == IrOp::CastBf16 || cn.op == IrOp::CastFp16) {
      plan.cut_dtype = (cn.op == IrOp::CastBf16) ? DType::BF16 : DType::FP16;
      plan.cut_is_input = false;
    } else {
      return plan;
    }

    // Check Stage-1 scalar frontier directly consumed by Pass 2 (must be single scalar -> 4/8 VRFs).
    std::vector<uint8_t> s1_consumed(n, 0u);
    for (uint32_t u = 0; u < n; ++u) {
      if (plan.need_p2[u] && nodes[u].is_vec && !plan.need_p0[u]) {
        for_each_ir_child(nodes[u], [&](uint32_t ch) {
          if (!nodes[ch].is_vec && nodes[ch].stage == 1u) s1_consumed[ch] = 1u;
        });
      }
    }
    for (const auto& o : outputs) {
      if (!nodes[o.val_id].is_vec && nodes[o.val_id].stage == 1u) s1_consumed[o.val_id] = 1u;
    }
    uint32_t s1_count = 0u;
    for (uint32_t id = 0; id < n; ++id) {
      if (s1_consumed[id]) {
        plan.s1_out_id = id;
        ++s1_count;
      }
    }
    if (s1_count != 1u) return plan;

    // Identify row-invariant vector nodes (ColVec inputs + pure functions of ColVec & Stage-0 scalars).
    plan.is_row_inv.assign(n, 0u);
    for (uint32_t id = 0; id < n; ++id) {
      if (!needed_[id] || !nodes[id].is_vec) continue;
      if (is_preload[id]) {
        plan.is_row_inv[id] = 1u;
        continue;
      }
      if (nodes[id].op == IrOp::Input) continue;
      bool all_inv = true;
      for_each_ir_child(nodes[id], [&](uint32_t ch) {
        if (nodes[ch].is_vec) {
          if (!plan.is_row_inv[ch]) all_inv = false;
        } else {
          if (nodes[ch].stage != 0u) all_inv = false;
        }
      });
      if (all_inv) plan.is_row_inv[id] = 1u;
    }

    // Hoisted frontier for 8-row pure-VRF path (e.g. `weight + weight_offset` -> 1 frontier node = 2 VRFs!).
    std::vector<uint8_t> in_frontier(n, 0u);
    for (uint32_t u = 0; u < n; ++u) {
      if (!needed_[u] || !nodes[u].is_vec || plan.is_row_inv[u]) continue;
      for_each_ir_child(nodes[u], [&](uint32_t ch) {
        if (nodes[ch].is_vec && plan.is_row_inv[ch]) in_frontier[ch] = 1u;
      });
    }
    for (const auto& o : outputs) {
      if (nodes[o.val_id].is_vec && plan.is_row_inv[o.val_id]) in_frontier[o.val_id] = 1u;
    }
    for (uint32_t id = 0; id < n; ++id) {
      if (in_frontier[id]) plan.hoist_frontier.push_back(id);
    }
    if (plan.hoist_frontier.size() > 2u) return plan;

    // Track which Stage-0 scalars are needed inside the 8-row loop (excludes scalars only used by hoisted frontier).
    plan.stage0_used_in_loop.assign(n, 0u);
    for (uint32_t u = 0; u < n; ++u) {
      if (!needed_[u]) continue;
      if (nodes[u].is_vec && plan.is_row_inv[u]) continue;
      if (!nodes[u].is_vec && nodes[u].stage == 0u) continue;
      for_each_ir_child(nodes[u], [&](uint32_t ch) {
        if (!nodes[ch].is_vec && nodes[ch].stage == 0u) plan.stage0_used_in_loop[ch] = 1u;
      });
    }
    for (const auto& o : outputs) {
      if (!nodes[o.val_id].is_vec && nodes[o.val_id].stage == 0u) {
        plan.stage0_used_in_loop[o.val_id] = 1u;
      }
    }

    plan.can_use_mac_bf16 =
        (rop == IrOp::ReduceSumSq && nodes[rid].a == plan.cut_id && plan.cut_dtype == DType::BF16);

    // Zero-preserving Pass-0 check for `cols < 128` hardware zero-padding exactness in 8-row reg.
    bool zp = (rop == IrOp::ReduceSum || rop == IrOp::ReduceSumSq);
    if (zp) {
      for (uint32_t id = 0; id < n; ++id) {
        if (!plan.need_p0[id] || !nodes[id].is_vec) continue;
        switch (nodes[id].op) {
          case IrOp::Input:
            if (inputs[nodes[id].a].bcast != Broadcast::Full2D) zp = false;
            break;
          case IrOp::Add:
          case IrOp::Sub:
          case IrOp::Mul:
          case IrOp::Neg:
          case IrOp::Abs:
          case IrOp::CastBf16:
          case IrOp::CastFp16:
            break;
          default:
            zp = false;
            break;
        }
      }
    }
    plan.zero_preserving_p0 = zp;

    // 4-row VLM bank layout: `preloads.size()` 1-slot ColVec banks + 4 1-slot row cut banks.
    const uint32_t total_slots = static_cast<uint32_t>(preload_ids.size()) + 4u;
    const uint32_t avail_slots = kTotalVlmSlots - kStaticVlmReserveSlots;  // 224 slots = 56 KiB
    const uint32_t bank_tiles_128 = avail_slots / total_slots;
    if (bank_tiles_128 == 0u) return plan;

    uint32_t cur_off = kStaticVlmReserveSlots * 256u;
    const uint32_t bank_bytes = bank_tiles_128 * 256u;
    for (uint32_t id : preload_ids) {
      const auto& inp = inputs[nodes[id].a];
      plan.preloads.push_back(PreloadColVec{id, inp.tensor_idx, inp.dtype,
                                            static_cast<int32_t>(cur_off), true});
      cur_off += bank_bytes;
    }
    for (uint32_t k = 0; k < 4u; ++k) {
      plan.cut_vlm_base[k] = static_cast<int32_t>(cur_off);
      cur_off += bank_bytes;
    }
    plan.max_4row_cols = bank_tiles_128 * 128u;
    plan.active = true;
    return plan;
  }

  // Evaluate all Stage-1 scalar nodes (excluding the reduction itself) on a packed vector `red_val`.
  VId emit_packed_stage1_scalars(VliwBlock& blk, uint32_t rid, uint32_t target_id, VId red_val,
                                 std::unordered_map<uint32_t, VId>& p_cache) {
    const auto& nodes = spec_.ir.nodes;
    std::vector<VId> sval(nodes.size());
    sval[rid] = red_val;

    auto get_s = [&](uint32_t nid) -> VId {
      if (sval[nid].valid()) return sval[nid];
      return read_persistent(blk, scalar_slot_[nid], p_cache);
    };

    for (uint32_t id = 0; id < nodes.size(); ++id) {
      if (!needed_[id] || nodes[id].is_vec || nodes[id].stage != 1u || id == rid) continue;
      const IrNode& n = nodes[id];
      const bool has_b = (n.op == IrOp::Add || n.op == IrOp::Sub || n.op == IrOp::Mul ||
                          n.op == IrOp::Div || n.op == IrOp::Min || n.op == IrOp::Max ||
                          n.op == IrOp::CmpEq || n.op == IrOp::CmpNe ||
                          n.op == IrOp::CmpLt || n.op == IrOp::CmpLe ||
                          n.op == IrOp::CmpGt || n.op == IrOp::CmpGe ||
                          n.op == IrOp::Clamp || n.op == IrOp::Where);
      const bool has_c = (n.op == IrOp::Clamp || n.op == IrOp::Where);
      VId va = get_s(n.a);
      VId vb = has_b ? get_s(n.b) : va;
      VId vc = has_c ? get_s(n.c) : va;
      sval[id] = emit_ssa_op_single(blk, n.op, va, vb, vc);
    }
    return sval[target_id];
  }

  // Tier 1 (`cols <= 128`): 8-row pure-VRF SIMD-packed RowReduce (0 VLM, hoisted row-invariant DAG).
  void emit_row_reduce_packed_8reg(const PackedMultiRowPlan& plan,
                                   bool has_inv_cols, VReg inv_cols_reg,
                                   const ReduceMasks& rmasks) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;
    const size_t n = nodes.size();

    p_.s_add_i32_imm(kSLoopBound, kSREnd, -1);  // r_last = r_end - 1

    emit_scalar_stage(0u, has_inv_cols, inv_cols_reg);

    // Preload ColVecs and hoist row-invariant Pass-2 frontier into VRFs ONCE outside row_loop!
    std::vector<std::pair<VReg, VReg>> hoist_regs;
    std::vector<int32_t> hoist_idx(n, -1);
    if (!plan.hoist_frontier.empty()) {
      p_.set_indx_imm(kTile0.col_lo, 0x1fu, 0u);
      VliwBlock b_hoist;
      std::unordered_map<uint32_t, VId> p_cache;
      std::vector<VPair> inv_val(n);
      auto get_inv = [&](uint32_t nid) -> VPair {
        if (!nodes[nid].is_vec) {
          VId sv = read_persistent(b_hoist, scalar_slot_[nid], p_cache);
          return VPair{sv, sv};
        }
        return inv_val[nid];
      };
      for (uint32_t id = 0; id < n; ++id) {
        if (!needed_[id] || !nodes[id].is_vec || !plan.is_row_inv[id]) continue;
        const IrNode& nd = nodes[id];
        if (nd.op == IrOp::Input) {
          inv_val[id] = emit_vec_load_ssa(b_hoist, inputs[nd.a], kTile0);
        } else {
          const bool has_b = (nd.op == IrOp::Add || nd.op == IrOp::Sub || nd.op == IrOp::Mul ||
                              nd.op == IrOp::Div || nd.op == IrOp::Min || nd.op == IrOp::Max ||
                              nd.op == IrOp::CmpEq || nd.op == IrOp::CmpNe ||
                              nd.op == IrOp::CmpLt || nd.op == IrOp::CmpLe ||
                              nd.op == IrOp::CmpGt || nd.op == IrOp::CmpGe ||
                              nd.op == IrOp::Clamp || nd.op == IrOp::Where);
          const bool has_c = (nd.op == IrOp::Clamp || nd.op == IrOp::Where);
          VPair va = get_inv(nd.a);
          VPair vb = has_b ? get_inv(nd.b) : va;
          VPair vc = has_c ? get_inv(nd.c) : va;
          if (nd.op == IrOp::CastBf16 || nd.op == IrOp::CastFp16) {
            VId pk = (nd.op == IrOp::CastBf16) ? b_hoist.v_convert_f32_to_bf16_all(va.lo, va.hi)
                                               : b_hoist.v_convert_f32_to_f16_all(va.lo, va.hi);
            inv_val[id] = (nd.op == IrOp::CastBf16) ? b_hoist.v_convert_bf16_to_f32_all(pk)
                                                    : b_hoist.v_convert_f16_to_f32_all(pk);
          } else {
            inv_val[id] = VPair{
                emit_ssa_op_single(b_hoist, nd.op, va.lo, vb.lo, vc.lo),
                emit_ssa_op_single(b_hoist, nd.op, va.hi, vb.hi, vc.hi)};
          }
        }
      }
      for (uint32_t fid : plan.hoist_frontier) {
        VReg rlo = pool_.alloc_temp();
        VReg rhi = pool_.alloc_temp();
        hoist_idx[fid] = static_cast<int32_t>(hoist_regs.size());
        hoist_regs.push_back({rlo, rhi});
        b_hoist.export_to_vreg(rlo, inv_val[fid].lo);
        b_hoist.export_to_vreg(rhi, inv_val[fid].hi);
      }
      b_hoist.emit_to(p_, pool_);
    }

    // Release Stage-0 scalars only consumed by the hoisted frontier (frees VRFs for 8-row loop!).
    for (uint32_t id = 0; id < n; ++id) {
      if (scalar_slot_[id] != kInvalidSlot && !plan.stage0_used_in_loop[id]) {
        persist_.release(scalar_slot_[id]);
        scalar_slot_[id] = kInvalidSlot;
      }
    }

    static constexpr std::array<IReg, 8> kFullLo{
        IReg{16}, IReg{17}, IReg{18}, IReg{19}, IReg{20}, IReg{21}, IReg{22}, IReg{23}};
    static constexpr std::array<IReg, 8> kFullHi{
        IReg{4}, IReg{5}, IReg{6}, IReg{7}, IReg{8}, IReg{9}, IReg{10}, IReg{11}};
    static constexpr std::array<SpReg, 7> kRowPred{
        SpReg{3}, SpReg{4}, SpReg{5}, SpReg{6}, SpReg{7}, SpReg{8}, SpReg{9}};

    for (uint32_t k = 0; k < 8u; ++k) {
      p_.set_indx_imm(kFullLo[k], 0x1du, 0u);  // dims 0,2,3,4 = 0
      if (plan.need_full_hi) {
        p_.set_indx_imm(kFullHi[k], 0x1cu, 0u);
        p_.set_indx_imm(kFullHi[k], 0x01u, 64u);
      }
    }

    // Check whether Pass 2 needs FP32 conversion of `cut_id`.
    bool p2_needs_cut_f32 = false;
    for (uint32_t id = 0; id < n; ++id) {
      if (!plan.need_p2[id] || !nodes[id].is_vec || plan.need_p0[id] || plan.is_row_inv[id]) continue;
      for_each_ir_child(nodes[id], [&](uint32_t ch) {
        if (ch == plan.cut_id) p2_needs_cut_f32 = true;
      });
    }
    for (const auto& o : outputs) {
      if (o.val_id == plan.cut_id && o.dtype != plan.cut_dtype) p2_needs_cut_f32 = true;
    }

    const IrOp rop = nodes[plan.rid].op;
    const uint32_t pad_bits = (rop == IrOp::ReduceMax) ? 0xff800000u
                            : (rop == IrOp::ReduceMin) ? 0x7f800000u
                                                       : 0u;
    const AnyLoop row_loop = begin_loop_rri(0u, kSRStart, kSREnd, 8);
    {
      VliwBlock blk;
      std::unordered_map<uint32_t, VId> p_cache;

      // 1. Setup 8 clamped row coordinates & store predicates SP3..SP9.
      std::array<Pred, 8> st_pred{};
      st_pred[0] = Pred::always();
      blk.set_indx(kFullLo[0], 0x02u, row_loop.counter);
      if (plan.need_full_hi) blk.set_indx(kFullHi[0], 0x02u, row_loop.counter);
      for (uint32_t k = 1u; k < 8u; ++k) {
        blk.s_add_i32_imm(kSTmp0, row_loop.counter, static_cast<int32_t>(k));
        blk.s_cmp_less_i32(kRowPred[k - 1u], kSTmp0, kSREnd);
        st_pred[k] = Pred::sp(kRowPred[k - 1u]);
        blk.s_min_i32(kSTmp0, kSTmp0, kSLoopBound);
        blk.set_indx(kFullLo[k], 0x02u, kSTmp0);
        if (plan.need_full_hi) blk.set_indx(kFullHi[k], 0x02u, kSTmp0);
      }

      std::vector<VPair> hoist_v(hoist_regs.size());
      for (size_t i = 0; i < hoist_regs.size(); ++i) {
        hoist_v[i] = VPair{blk.bind_vreg(hoist_regs[i].first),
                           blk.bind_vreg(hoist_regs[i].second)};
      }

      VId lane_lo{}, lane_hi{}, v_pad{};
      if (!plan.zero_preserving_p0) {
        lane_lo = blk.bind_vreg(rmasks.lane_id);
        lane_hi = blk.v_add_i32_imm(lane_lo, 64);
        v_pad = blk.v_const_u32(pad_bits, OpType::F32);
      }

      // 2. Pass 0 across 8 rows: compute raw_cut[0..7] and 64-lane reduction vectors s[0..7].
      std::array<VId, 8> raw_cut{};
      std::array<VId, 8> red_in{};
      for (uint32_t k = 0; k < 8u; ++k) {
        const TileCoords tc{kFullLo[k], kFullHi[k], kTile0.col_lo, kTile0.col_hi,
                            kTile0.sh1_lo, kTile0.sh1_hi};
        std::vector<VPair> v0(n);
        auto get_v0 = [&](uint32_t nid) -> VPair {
          if (!nodes[nid].is_vec) {
            VId sv = read_persistent(blk, scalar_slot_[nid], p_cache);
            return VPair{sv, sv};
          }
          if (hoist_idx[nid] >= 0) return hoist_v[static_cast<size_t>(hoist_idx[nid])];
          return v0[nid];
        };
        for (uint32_t id = 0; id < n; ++id) {
          if (!plan.need_p0[id] || !nodes[id].is_vec || hoist_idx[id] >= 0) continue;
          const IrNode& nd = nodes[id];
          if (id == plan.cut_id && plan.cut_is_input) {
            VId raw = blk.ld_tnsr(inputs[nd.a].tensor_idx, tc.full_lo, ld_sw::kUnpack);
            raw_cut[k] = raw;
            v0[id] = (plan.cut_dtype == DType::FP16) ? blk.v_convert_f16_to_f32_all(raw)
                                                     : blk.v_convert_bf16_to_f32_all(raw);
          } else if (nd.op == IrOp::Input) {
            v0[id] = emit_vec_load_ssa(blk, inputs[nd.a], tc);
          } else {
            const bool has_b = (nd.op == IrOp::Add || nd.op == IrOp::Sub || nd.op == IrOp::Mul ||
                                nd.op == IrOp::Div || nd.op == IrOp::Min || nd.op == IrOp::Max ||
                                nd.op == IrOp::CmpEq || nd.op == IrOp::CmpNe ||
                                nd.op == IrOp::CmpLt || nd.op == IrOp::CmpLe ||
                                nd.op == IrOp::CmpGt || nd.op == IrOp::CmpGe ||
                                nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            const bool has_c = (nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            VPair va = get_v0(nd.a);
            VPair vb = has_b ? get_v0(nd.b) : va;
            VPair vc = has_c ? get_v0(nd.c) : va;
            if (nd.op == IrOp::CastBf16 || nd.op == IrOp::CastFp16) {
              const bool is_bf16 = (nd.op == IrOp::CastBf16);
              VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va.lo, va.hi)
                               : blk.v_convert_f32_to_f16_all(va.lo, va.hi);
              if (id == plan.cut_id) raw_cut[k] = pk;
              v0[id] = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                               : blk.v_convert_f16_to_f32_all(pk);
            } else {
              v0[id] = VPair{
                  emit_ssa_op_single(blk, nd.op, va.lo, vb.lo, vc.lo),
                  emit_ssa_op_single(blk, nd.op, va.hi, vb.hi, vc.hi)};
            }
          }
        }
        VPair rv = get_v0(nodes[plan.rid].a);
        if (!plan.zero_preserving_p0) {
          rv.lo = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_lo, kSCols, rv.lo, v_pad);
          rv.hi = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_hi, kSCols, rv.hi, v_pad);
        }
        if (rop == IrOp::ReduceSumSq) {
          red_in[k] = blk.v_mac_f32(blk.v_mul_f32(rv.lo, rv.lo), rv.hi, rv.hi);
        } else if (rop == IrOp::ReduceSum) {
          red_in[k] = blk.v_add_f32(rv.lo, rv.hi);
        } else if (rop == IrOp::ReduceMin) {
          red_in[k] = blk.v_min_f32(rv.lo, rv.hi);
        } else if (rop == IrOp::ReduceAbsMax) {
          red_in[k] = blk.v_max_f32(blk.v_abs_f32(rv.lo), blk.v_abs_f32(rv.hi));
        } else {
          red_in[k] = blk.v_max_f32(rv.lo, rv.hi);
        }
      }

      // 3. Stage 1: ONE 8-row packed reduction + ONE Stage-1 scalar chain + 8-way unpack!
      VId red_p = v_pack8_reduce(blk, rmasks, plan.pack_op, red_in);
      VId s1_p = emit_packed_stage1_scalars(blk, plan.rid, plan.s1_out_id, red_p, p_cache);
      std::array<VId, 8> s1_row = v_unpack_dg8(blk, s1_p);

      // 4. Pass 2 across 8 rows: direct 16-bit cut store + row-dependent outputs.
      for (uint32_t k = 0; k < 8u; ++k) {
        const TileCoords tc{kFullLo[k], kFullHi[k], kTile0.col_lo, kTile0.col_hi,
                            kTile0.sh1_lo, kTile0.sh1_hi};
        std::vector<VPair> v2(n);
        if (p2_needs_cut_f32) {
          v2[plan.cut_id] = (plan.cut_dtype == DType::FP16)
                                ? blk.v_convert_f16_to_f32_all(raw_cut[k])
                                : blk.v_convert_bf16_to_f32_all(raw_cut[k]);
        }
        auto get_v2 = [&](uint32_t nid) -> VPair {
          if (!nodes[nid].is_vec) {
            VId sv = (nid == plan.s1_out_id) ? s1_row[k]
                                             : read_persistent(blk, scalar_slot_[nid], p_cache);
            return VPair{sv, sv};
          }
          if (hoist_idx[nid] >= 0) return hoist_v[static_cast<size_t>(hoist_idx[nid])];
          return v2[nid];
        };
        for (uint32_t id = 0; id < n; ++id) {
          if (!plan.need_p2[id] || !nodes[id].is_vec || plan.need_p0[id] ||
              plan.is_row_inv[id]) {
            continue;
          }
          const IrNode& nd = nodes[id];
          if (nd.op == IrOp::Input) {
            v2[id] = emit_vec_load_ssa(blk, inputs[nd.a], tc);
          } else {
            const bool has_b = (nd.op == IrOp::Add || nd.op == IrOp::Sub || nd.op == IrOp::Mul ||
                                nd.op == IrOp::Div || nd.op == IrOp::Min || nd.op == IrOp::Max ||
                                nd.op == IrOp::CmpEq || nd.op == IrOp::CmpNe ||
                                nd.op == IrOp::CmpLt || nd.op == IrOp::CmpLe ||
                                nd.op == IrOp::CmpGt || nd.op == IrOp::CmpGe ||
                                nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            const bool has_c = (nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            VPair va = get_v2(nd.a);
            VPair vb = has_b ? get_v2(nd.b) : va;
            VPair vc = has_c ? get_v2(nd.c) : va;
            if (nd.op == IrOp::CastBf16 || nd.op == IrOp::CastFp16) {
              const bool is_bf16 = (nd.op == IrOp::CastBf16);
              VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va.lo, va.hi)
                               : blk.v_convert_f32_to_f16_all(va.lo, va.hi);
              v2[id] = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                               : blk.v_convert_f16_to_f32_all(pk);
            } else {
              v2[id] = VPair{
                  emit_ssa_op_single(blk, nd.op, va.lo, vb.lo, vc.lo),
                  emit_ssa_op_single(blk, nd.op, va.hi, vb.hi, vc.hi)};
            }
          }
        }
        bool fp8_dummy = false;
        for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
          const auto& o = outputs[oi];
          if (o.val_id == plan.cut_id && o.dtype == plan.cut_dtype) {
            blk.st_tnsr(spec_.num_inputs + oi, tc.full_lo, raw_cut[k], st_sw::kPack, st_pred[k]);
          } else {
            VPair vo = get_v2(o.val_id);
            emit_vec_store_ssa(blk, oi, o.dtype, tc, vo.lo, vo.hi, kSCols, st_pred[k], fp8_dummy,
                               true);
          }
        }
      }
      blk.emit_to(p_, pool_);
    }
    end_loop(row_loop);

    for (const auto& kv : hoist_regs) {
      pool_.free(kv.first);
      pool_.free(kv.second);
    }
    for (uint32_t id = 0; id < n; ++id) {
      if (scalar_slot_[id] != kInvalidSlot) {
        persist_.release(scalar_slot_[id]);
        scalar_slot_[id] = kInvalidSlot;
      }
    }
  }

  // Tier 2 (`128 < cols <= max_4row_cols` && `r_end - r_start >= 2`):
  // 4-row 1-slot BF16/FP16 VLM SIMD-packed RowReduce!
  void emit_row_reduce_packed_4vlm(const PackedMultiRowPlan& plan,
                                   bool has_inv_cols, VReg inv_cols_reg,
                                   const ReduceMasks& rmasks) {
    const auto& nodes = spec_.ir.nodes;
    const auto& inputs = spec_.ir.inputs;
    const auto& outputs = spec_.ir.outputs;
    const size_t n = nodes.size();

    p_.s_add_i32_imm(kSLoopBound, kSREnd, -1);  // r_last = r_end - 1

    // Preload ColVecs once into VLM before row_loop.
    if (!plan.preloads.empty()) {
      VlmCachePlan tmp_cp{};
      tmp_cp.preloads = plan.preloads;
      emit_preload_colvecs(tmp_cp);
    }

    emit_scalar_stage(0u, has_inv_cols, inv_cols_reg);

    std::vector<int32_t> preload_vlm_base(n, -1);
    std::vector<DType> preload_dtype(n, DType::BF16);
    for (const auto& pc : plan.preloads) {
      preload_vlm_base[pc.node_id] = pc.vlm_base;
      preload_dtype[pc.node_id] = pc.dtype;
    }

    static constexpr std::array<IReg, 4> kFullLo{IReg{16}, IReg{17}, IReg{18}, IReg{19}};
    static constexpr std::array<IReg, 4> kFullHi{IReg{20}, IReg{21}, IReg{22}, IReg{23}};
    static constexpr std::array<SpReg, 3> kRowPred{SpReg{3}, SpReg{4}, SpReg{5}};

    for (uint32_t k = 0; k < 4u; ++k) {
      p_.set_indx_imm(kFullLo[k], 0x1cu, 0u);  // dims 2,3,4 = 0
      if (plan.need_full_hi) p_.set_indx_imm(kFullHi[k], 0x1cu, 0u);
    }

    // Check whether Pass 2 needs FP32 conversion of `cut_id`.
    bool p2_needs_cut_f32 = false;
    for (uint32_t id = 0; id < n; ++id) {
      if (!plan.need_p2[id] || !nodes[id].is_vec || plan.need_p0[id] || plan.is_row_inv[id]) continue;
      for_each_ir_child(nodes[id], [&](uint32_t ch) {
        if (ch == plan.cut_id) p2_needs_cut_f32 = true;
      });
    }
    for (const auto& o : outputs) {
      if (o.val_id == plan.cut_id && o.dtype != plan.cut_dtype) p2_needs_cut_f32 = true;
    }

    const IrOp rop = nodes[plan.rid].op;
    const uint32_t init_bits = (rop == IrOp::ReduceMax) ? 0xff800000u
                             : (rop == IrOp::ReduceMin) ? 0x7f800000u
                                                        : 0u;
    const AccOp fp32_aop = (rop == IrOp::ReduceSum)   ? AccOp::Add
                         : (rop == IrOp::ReduceSumSq) ? AccOp::MacSq
                         : (rop == IrOp::ReduceMin)   ? AccOp::Min
                                                      : AccOp::Max;

    const AnyLoop row_loop = begin_loop_rri(0u, kSRStart, kSREnd, 4);

    // Setup 4 clamped row indices & store predicates SP3..SP5 once per 4-row group.
    {
      VliwBlock b_row;
      b_row.set_indx(kFullLo[0], 0x02u, row_loop.counter);
      if (plan.need_full_hi) b_row.set_indx(kFullHi[0], 0x02u, row_loop.counter);
      for (uint32_t k = 1u; k < 4u; ++k) {
        b_row.s_add_i32_imm(kSTmp0, row_loop.counter, static_cast<int32_t>(k));
        b_row.s_cmp_less_i32(kRowPred[k - 1u], kSTmp0, kSREnd);
        b_row.s_min_i32(kSTmp0, kSTmp0, kSLoopBound);
        b_row.set_indx(kFullLo[k], 0x02u, kSTmp0);
        if (plan.need_full_hi) b_row.set_indx(kFullHi[k], 0x02u, kSTmp0);
      }
      b_row.emit_to(p_, pool_);
    }

    // --- Pass 0: 4-row VLM caching + native `mac.bf16` (or FP32) accumulation ---
    persist_.ensure_headroom(16u);
    std::array<DReg, 4> acc{pool_.alloc_temp_pair(), pool_.alloc_temp_pair(),
                            pool_.alloc_temp_pair(), pool_.alloc_temp_pair()};
    for (uint32_t k = 0; k < 4u; ++k) {
      p_.mov_vi(acc[k].lo(), init_bits, OpType::F32);
      p_.mov_vi(acc[k].hi(), init_bits, OpType::F32);
    }

    auto emit_p0_tile = [&](SReg c_reg, bool masked_tail) {
      VliwBlock blk;
      std::unordered_map<uint32_t, VId> p_cache;
      for (uint32_t k = 0; k < 4u; ++k) {
        blk.set_indx(kFullLo[k], 0x01u, c_reg);
      }
      if (plan.need_full_hi) {
        blk.s_add_i32_imm(kSTmp0, c_reg, 64);
        for (uint32_t k = 0; k < 4u; ++k) blk.set_indx(kFullHi[k], 0x01u, kSTmp0);
      }
      blk.s_shl_i32_imm(kSVlmAddr, c_reg, 1u);

      // Load any ColVec used in Pass 0 ONCE from VLM and share across 4 rows.
      std::vector<VPair> shared_p0(n);
      for (const auto& pc : plan.preloads) {
        if (!plan.need_p0[pc.node_id]) continue;
        blk.s_add_i32_imm(kSTmp0, kSVlmAddr, pc.vlm_base);
        VId raw_w = blk.ld_l_v_s(kSTmp0, Pred::always());
        shared_p0[pc.node_id] = (pc.dtype == DType::FP16) ? blk.v_convert_f16_to_f32_all(raw_w)
                                                          : blk.v_convert_bf16_to_f32_all(raw_w);
      }

      VId lane_lo{}, lane_hi{}, v_pad{};
      if (masked_tail) {
        lane_lo = blk.v_add_i32_s(blk.bind_vreg(rmasks.lane_id), c_reg);
        lane_hi = blk.v_add_i32_imm(lane_lo, 64);
        v_pad = blk.v_const_u32(init_bits, OpType::F32);
      }

      const bool use_mac_bf16 = plan.can_use_mac_bf16 && !masked_tail;
      for (uint32_t k = 0; k < 4u; ++k) {
        const TileCoords tc{kFullLo[k], kFullHi[k], kTile0.col_lo, kTile0.col_hi,
                            kTile0.sh1_lo, kTile0.sh1_hi};
        std::vector<VPair> v0(n);
        VId raw_cut{};
        auto get_v0 = [&](uint32_t nid) -> VPair {
          if (!nodes[nid].is_vec) {
            VId sv = read_persistent(blk, scalar_slot_[nid], p_cache);
            return VPair{sv, sv};
          }
          if (preload_vlm_base[nid] >= 0) return shared_p0[nid];
          return v0[nid];
        };
        for (uint32_t id = 0; id < n; ++id) {
          if (!plan.need_p0[id] || !nodes[id].is_vec || preload_vlm_base[id] >= 0) continue;
          const IrNode& nd = nodes[id];
          if (id == plan.cut_id && plan.cut_is_input) {
            raw_cut = blk.ld_tnsr(inputs[nd.a].tensor_idx, tc.full_lo, ld_sw::kUnpack);
            blk.s_add_i32_imm(kSTmp0, kSVlmAddr, plan.cut_vlm_base[k]);
            blk.st_l_v_s(kSTmp0, raw_cut, Pred::always());
            if (!use_mac_bf16) {
              v0[id] = (plan.cut_dtype == DType::FP16) ? blk.v_convert_f16_to_f32_all(raw_cut)
                                                       : blk.v_convert_bf16_to_f32_all(raw_cut);
            }
          } else if (nd.op == IrOp::Input) {
            v0[id] = emit_vec_load_ssa(blk, inputs[nd.a], tc);
          } else {
            const bool has_b = (nd.op == IrOp::Add || nd.op == IrOp::Sub || nd.op == IrOp::Mul ||
                                nd.op == IrOp::Div || nd.op == IrOp::Min || nd.op == IrOp::Max ||
                                nd.op == IrOp::CmpEq || nd.op == IrOp::CmpNe ||
                                nd.op == IrOp::CmpLt || nd.op == IrOp::CmpLe ||
                                nd.op == IrOp::CmpGt || nd.op == IrOp::CmpGe ||
                                nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            const bool has_c = (nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            VPair va = get_v0(nd.a);
            VPair vb = has_b ? get_v0(nd.b) : va;
            VPair vc = has_c ? get_v0(nd.c) : va;
            if (nd.op == IrOp::CastBf16 || nd.op == IrOp::CastFp16) {
              const bool is_bf16 = (nd.op == IrOp::CastBf16);
              VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va.lo, va.hi)
                               : blk.v_convert_f32_to_f16_all(va.lo, va.hi);
              if (id == plan.cut_id) {
                raw_cut = pk;
                blk.s_add_i32_imm(kSTmp0, kSVlmAddr, plan.cut_vlm_base[k]);
                blk.st_l_v_s(kSTmp0, raw_cut, Pred::always());
              }
              if (!(id == plan.cut_id && use_mac_bf16)) {
                v0[id] = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                                 : blk.v_convert_f16_to_f32_all(pk);
              }
            } else {
              v0[id] = VPair{
                  emit_ssa_op_single(blk, nd.op, va.lo, vb.lo, vc.lo),
                  emit_ssa_op_single(blk, nd.op, va.hi, vb.hi, vc.hi)};
            }
          }
        }
        if (use_mac_bf16) {
          blk.acc_update(acc[k].lo(), raw_cut, AccOp::MacBf16Sq, Pred::always());
        } else {
          VPair rv = get_v0(nodes[plan.rid].a);
          if (rop == IrOp::ReduceAbsMax) {
            rv.lo = blk.v_abs_f32(rv.lo);
            rv.hi = blk.v_abs_f32(rv.hi);
          }
          if (masked_tail) {
            rv.lo = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_lo, kSCols, rv.lo, v_pad);
            rv.hi = blk.v_sel_s(VpuOp::SelLess, OpType::I32, lane_hi, kSCols, rv.hi, v_pad);
          }
          blk.acc_update(acc[k].lo(), rv.lo, fp32_aop, Pred::always());
          blk.acc_update(acc[k].hi(), rv.hi, fp32_aop, Pred::always());
        }
      }
      blk.emit_to(p_, pool_);
    };

    {
      const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCBegin, 128);
      emit_p0_tile(col_loop.counter, /*masked_tail=*/false);
      end_loop(col_loop);
    }
    const Label lbl_skip_tail = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSCBegin, kSCols);
    p_.jmpr(lbl_skip_tail, Pred::sp(kSpCond));
    emit_p0_tile(kSCBegin, /*masked_tail=*/true);
    p_.bind(lbl_skip_tail);

    // --- Stage 1: ONE 4-row packed reduction + ONE Stage-1 scalar chain, then free acc[0..3] ---
    VReg packed_s1 = pool_.alloc_temp();
    {
      VliwBlock b_s1;
      std::unordered_map<uint32_t, VId> p_cache;
      std::array<VId, 4> s{};
      for (uint32_t k = 0; k < 4u; ++k) {
        VId alo = b_s1.bind_vreg(acc[k].lo());
        VId ahi = b_s1.bind_vreg(acc[k].hi());
        s[k] = (plan.pack_op == PackReduceOp::Add) ? b_s1.v_add_f32(alo, ahi)
             : (plan.pack_op == PackReduceOp::Min) ? b_s1.v_min_f32(alo, ahi)
                                                   : b_s1.v_max_f32(alo, ahi);
      }
      VId red_p = v_pack4_reduce(b_s1, rmasks, plan.pack_op, s[0], s[1], s[2], s[3]);
      VId s1_p = emit_packed_stage1_scalars(b_s1, plan.rid, plan.s1_out_id, red_p, p_cache);
      b_s1.export_to_vreg(packed_s1, s1_p);
      b_s1.emit_to(p_, pool_);
    }
    for (uint32_t k = 0; k < 4u; ++k) pool_.free_pair(acc[k]);

    std::array<VReg, 4> s1_regs{pool_.alloc_temp(), pool_.alloc_temp(),
                                pool_.alloc_temp(), pool_.alloc_temp()};
    {
      VliwBlock b_unp;
      auto u = v_unpack_dg4(b_unp, b_unp.bind_vreg(packed_s1));
      for (uint32_t k = 0; k < 4u; ++k) b_unp.export_to_vreg(s1_regs[k], u[k]);
      b_unp.emit_to(p_, pool_);
    }
    pool_.free(packed_s1);

    // --- Pass 2: 4 rows sharing 1 ColVec load/convert + row-invariant ops per 128-elem tile ---
    {
      const AnyLoop col_loop = begin_loop_iri(1u, 0, kSCols, 128);
      VliwBlock blk;
      std::unordered_map<uint32_t, VId> p_cache;

      for (uint32_t k = 0; k < 4u; ++k) blk.set_indx(kFullLo[k], 0x01u, col_loop.counter);
      if (plan.need_full_hi) {
        blk.s_add_i32_imm(kSTmp0, col_loop.counter, 64);
        for (uint32_t k = 0; k < 4u; ++k) blk.set_indx(kFullHi[k], 0x01u, kSTmp0);
      }
      blk.s_shl_i32_imm(kSVlmAddr, col_loop.counter, 1u);

      // Compute all row-invariant Pass-2 nodes ONCE per tile (shared across all 4 rows!).
      std::vector<VPair> inv_val(n);
      auto get_inv = [&](uint32_t nid) -> VPair {
        if (!nodes[nid].is_vec) {
          VId sv = read_persistent(blk, scalar_slot_[nid], p_cache);
          return VPair{sv, sv};
        }
        return inv_val[nid];
      };
      for (uint32_t id = 0; id < n; ++id) {
        if (!plan.need_p2[id] || !nodes[id].is_vec || !plan.is_row_inv[id]) continue;
        const IrNode& nd = nodes[id];
        if (preload_vlm_base[id] >= 0) {
          blk.s_add_i32_imm(kSTmp0, kSVlmAddr, preload_vlm_base[id]);
          VId raw_w = blk.ld_l_v_s(kSTmp0, Pred::always());
          inv_val[id] = (preload_dtype[id] == DType::FP16) ? blk.v_convert_f16_to_f32_all(raw_w)
                                                           : blk.v_convert_bf16_to_f32_all(raw_w);
        } else {
          const bool has_b = (nd.op == IrOp::Add || nd.op == IrOp::Sub || nd.op == IrOp::Mul ||
                              nd.op == IrOp::Div || nd.op == IrOp::Min || nd.op == IrOp::Max ||
                              nd.op == IrOp::CmpEq || nd.op == IrOp::CmpNe ||
                              nd.op == IrOp::CmpLt || nd.op == IrOp::CmpLe ||
                              nd.op == IrOp::CmpGt || nd.op == IrOp::CmpGe ||
                              nd.op == IrOp::Clamp || nd.op == IrOp::Where);
          const bool has_c = (nd.op == IrOp::Clamp || nd.op == IrOp::Where);
          VPair va = get_inv(nd.a);
          VPair vb = has_b ? get_inv(nd.b) : va;
          VPair vc = has_c ? get_inv(nd.c) : va;
          if (nd.op == IrOp::CastBf16 || nd.op == IrOp::CastFp16) {
            const bool is_bf16 = (nd.op == IrOp::CastBf16);
            VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va.lo, va.hi)
                             : blk.v_convert_f32_to_f16_all(va.lo, va.hi);
            inv_val[id] = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                                  : blk.v_convert_f16_to_f32_all(pk);
          } else {
            inv_val[id] = VPair{
                emit_ssa_op_single(blk, nd.op, va.lo, vb.lo, vc.lo),
                emit_ssa_op_single(blk, nd.op, va.hi, vb.hi, vc.hi)};
          }
        }
      }

      const std::array<Pred, 4> st_pred{
          Pred::always(), Pred::sp(kRowPred[0]), Pred::sp(kRowPred[1]), Pred::sp(kRowPred[2])};

      for (uint32_t k = 0; k < 4u; ++k) {
        const TileCoords tc{kFullLo[k], kFullHi[k], kTile0.col_lo, kTile0.col_hi,
                            kTile0.sh1_lo, kTile0.sh1_hi};
        blk.s_add_i32_imm(kSTmp0, kSVlmAddr, plan.cut_vlm_base[k]);
        VId raw_cut = blk.ld_l_v_s(kSTmp0, Pred::always());

        std::vector<VPair> v2(n);
        if (p2_needs_cut_f32) {
          v2[plan.cut_id] = (plan.cut_dtype == DType::FP16)
                                ? blk.v_convert_f16_to_f32_all(raw_cut)
                                : blk.v_convert_bf16_to_f32_all(raw_cut);
        }
        VId s1_k = blk.bind_vreg(s1_regs[k]);
        auto get_v2 = [&](uint32_t nid) -> VPair {
          if (!nodes[nid].is_vec) {
            VId sv = (nid == plan.s1_out_id) ? s1_k
                                             : read_persistent(blk, scalar_slot_[nid], p_cache);
            return VPair{sv, sv};
          }
          if (plan.is_row_inv[nid]) return inv_val[nid];
          return v2[nid];
        };
        for (uint32_t id = 0; id < n; ++id) {
          if (!plan.need_p2[id] || !nodes[id].is_vec || plan.need_p0[id] ||
              plan.is_row_inv[id]) {
            continue;
          }
          const IrNode& nd = nodes[id];
          if (nd.op == IrOp::Input) {
            v2[id] = emit_vec_load_ssa(blk, inputs[nd.a], tc);
          } else {
            const bool has_b = (nd.op == IrOp::Add || nd.op == IrOp::Sub || nd.op == IrOp::Mul ||
                                nd.op == IrOp::Div || nd.op == IrOp::Min || nd.op == IrOp::Max ||
                                nd.op == IrOp::CmpEq || nd.op == IrOp::CmpNe ||
                                nd.op == IrOp::CmpLt || nd.op == IrOp::CmpLe ||
                                nd.op == IrOp::CmpGt || nd.op == IrOp::CmpGe ||
                                nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            const bool has_c = (nd.op == IrOp::Clamp || nd.op == IrOp::Where);
            VPair va = get_v2(nd.a);
            VPair vb = has_b ? get_v2(nd.b) : va;
            VPair vc = has_c ? get_v2(nd.c) : va;
            if (nd.op == IrOp::CastBf16 || nd.op == IrOp::CastFp16) {
              const bool is_bf16 = (nd.op == IrOp::CastBf16);
              VId pk = is_bf16 ? blk.v_convert_f32_to_bf16_all(va.lo, va.hi)
                               : blk.v_convert_f32_to_f16_all(va.lo, va.hi);
              v2[id] = is_bf16 ? blk.v_convert_bf16_to_f32_all(pk)
                               : blk.v_convert_f16_to_f32_all(pk);
            } else {
              v2[id] = VPair{
                  emit_ssa_op_single(blk, nd.op, va.lo, vb.lo, vc.lo),
                  emit_ssa_op_single(blk, nd.op, va.hi, vb.hi, vc.hi)};
            }
          }
        }
        bool fp8_dummy = false;
        for (uint32_t oi = 0; oi < outputs.size(); ++oi) {
          const auto& o = outputs[oi];
          if (o.val_id == plan.cut_id && o.dtype == plan.cut_dtype) {
            blk.st_tnsr(spec_.num_inputs + oi, tc.full_lo, raw_cut, st_sw::kPack, st_pred[k]);
          } else {
            VPair vo = get_v2(o.val_id);
            emit_vec_store_ssa(blk, oi, o.dtype, tc, vo.lo, vo.hi, col_loop.counter, st_pred[k],
                               fp8_dummy, true);
          }
        }
      }
      blk.emit_to(p_, pool_);
      end_loop(col_loop);
    }

    for (VReg r : s1_regs) pool_.free(r);
    end_loop(row_loop);

    for (uint32_t id = 0; id < n; ++id) {
      if (scalar_slot_[id] != kInvalidSlot) {
        persist_.release(scalar_slot_[id]);
        scalar_slot_[id] = kInvalidSlot;
      }
    }
  }

  // ===========================================================================
  // RowReduceBuilder Lowering (4-tier physics-driven dispatch:
  //   1. cols <= 128            -> 8-row pure-VRF SIMD-packed (0 VLM)
  //   2. cols <= max_4row_cols  -> 4-row 1-slot VLM SIMD-packed (if rows_per_core >= 2)
  //   3. cols <= max_1row_cols  -> 1-row 1-slot/2-slot VLM cached
  //   4. cols >  max_1row_cols  -> streaming multi-pass for arbitrary width)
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

    // Early exit for idle TPC cores (e.g. M < 24 in Decode): skips mask & rcp init completely.
    const Label lbl_done = p_.create_label();
    p_.s_cmp_geq_i32(kSpCond, kSRStart, kSREnd);
    p_.jmpr(lbl_done, Pred::sp(kSpCond));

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

    const PackedMultiRowPlan packed_plan =
        analyze_packed_multirow_plan(red_s1, red_s2, has_2d_outputs);
    const VlmCachePlan cache_plan = build_vlm_cache_plan(red_s1, red_s2, has_2d_outputs);
    const uint32_t saved_vlm_slots = pool_.vlm_slots_used();

    if (packed_plan.active) {
      // Tier 1: cols <= 128 -> 8-row pure-VRF SIMD-packed (0 VLM).
      const Label lbl_tier2 = p_.create_label();
      p_.s_mov_i32_imm(kSTmp0, 129u);
      p_.s_cmp_geq_i32(kSpCond, kSCols, kSTmp0);
      p_.jmpr(lbl_tier2, Pred::sp(kSpCond));
      pool_.reset_vlm_slots(saved_vlm_slots);
      pool_.set_max_vlm_slots(kTotalVlmSlots);
      emit_row_reduce_packed_8reg(packed_plan, has_inv_cols, inv_cols_reg, rmasks);
      p_.jmpr(lbl_done);

      // Tier 2: 128 < cols <= max_4row_cols && rows_per_core >= 2 -> 4-row 1-slot VLM SIMD-packed.
      // Single-row cores (rows_per_core == 1, e.g. Decode M <= 24) skip directly to Tier 3 (1-row VLM)
      // to avoid executing 4x duplicate work for a single row!
      p_.bind(lbl_tier2);
      const Label lbl_tier3 = p_.create_label();
      p_.s_mov_i32_imm(kSTmp0, packed_plan.max_4row_cols + 1u);
      p_.s_cmp_geq_i32(kSpCond, kSCols, kSTmp0);
      p_.jmpr(lbl_tier3, Pred::sp(kSpCond));
      p_.s_sub_i32(kSTmp0, kSREnd, kSRStart);
      p_.s_mov_i32_imm(kSTmp1, 2u);
      p_.s_cmp_less_i32(kSpCond, kSTmp0, kSTmp1);
      p_.jmpr(lbl_tier3, Pred::sp(kSpCond));
      pool_.reset_vlm_slots(saved_vlm_slots);
      pool_.set_max_vlm_slots(kStaticVlmReserveSlots);
      emit_row_reduce_packed_4vlm(packed_plan, has_inv_cols, inv_cols_reg, rmasks);
      p_.jmpr(lbl_done);

      p_.bind(lbl_tier3);
    }

    if (cache_plan.active) {
      // Tier 3: 1-row VLM-cached (serves Decode 1-row cores + medium widths up to max_cached_cols).
      // Tier 4: streaming multi-pass fallback for arbitrary width (`cols > max_cached_cols`).
      const Label lbl_streaming = p_.create_label();
      p_.s_mov_i32_imm(kSTmp0, cache_plan.max_cached_cols + 1u);
      p_.s_cmp_geq_i32(kSpCond, kSCols, kSTmp0);
      p_.jmpr(lbl_streaming, Pred::sp(kSpCond));

      pool_.reset_vlm_slots(saved_vlm_slots);
      pool_.set_max_vlm_slots(kStaticVlmReserveSlots);
      emit_row_reduce_loop(red_s1, red_s2, has_inv_cols, inv_cols_reg, rmasks, &cache_plan);
      p_.jmpr(lbl_done);

      p_.bind(lbl_streaming);
      pool_.reset_vlm_slots(saved_vlm_slots);
      pool_.set_max_vlm_slots(kTotalVlmSlots);
      emit_row_reduce_loop(red_s1, red_s2, has_inv_cols, inv_cols_reg, rmasks, nullptr);
    } else {
      pool_.reset_vlm_slots(saved_vlm_slots);
      pool_.set_max_vlm_slots(kTotalVlmSlots);
      emit_row_reduce_loop(red_s1, red_s2, has_inv_cols, inv_cols_reg, rmasks, nullptr);
    }

    p_.bind(lbl_done);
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
