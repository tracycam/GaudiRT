// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gaudirt/graph.hpp"
#include "gaudirt/ops/codegen.hpp"

namespace gaudirt::ops {

// Lightweight immutable fusion metadata attached by L1 ops onto TpcLaunchParams::fusion_meta
// during Graph capture. Enables Graph::compile() to compose adjacent/producer-consumer TPC
// ops across the entire unbroken Graph into single VLM-cached VLIW kernels with zero Python
// tracing, zero Dynamo graph breaks, and zero upper-layer involvement.
struct VliwFusionMeta {
  std::shared_ptr<const CodegenKernelSpec> spec;
  uint32_t rows = 0;
  uint32_t cols = 0;
  // Exact float32 SRF values matching spec->num_srfs (empty when num_srfs == 0).
  // Decoupled from TpcLaunchParams::srfs so AOT fast-path ops (whose AOT ABI may use
  // extra integer flags) still expose their exact algebraic CodegenKernelSpec SRFs.
  std::vector<float> srf_f32;
  bool contiguous_only = true;
};

struct FusedTpcClusterPlan {
  std::vector<size_t> member_tpc_indices;  // >= 2 distinct indices into seg_tpc_ops
  uint64_t anchor_op_index = 0;
  CodegenKernelSpec spec;
  uint32_t rows = 0;
  uint32_t cols = 0;
  std::vector<TensorDesc> tensors;
  std::vector<SrfArg> srfs;
  bool small_vlm = false;
  bool invalidate_caches = true;
};

namespace graph_fusion_detail {

enum class BufShapeKind : uint8_t {
  Full2D = 0,
  RowVec = 1,
  ColVec = 2,
  SplitPair = 3,
};

inline BufShapeKind shape_kind_for_input(CodegenInputKind k) noexcept {
  switch (k) {
    case CodegenInputKind::Full2D:    return BufShapeKind::Full2D;
    case CodegenInputKind::RowVec:    return BufShapeKind::RowVec;
    case CodegenInputKind::ColVec:    return BufShapeKind::ColVec;
    case CodegenInputKind::SplitPair: return BufShapeKind::SplitPair;
  }
  return BufShapeKind::Full2D;
}

inline BufShapeKind shape_kind_for_output(bool is_row_scalar) noexcept {
  return is_row_scalar ? BufShapeKind::RowVec : BufShapeKind::Full2D;
}

struct BufKey {
  uint64_t addr = 0;
  uint64_t span = 0;
  uint32_t row_stride = 0;
  DType dtype = DType::BF16;
  BufShapeKind kind = BufShapeKind::Full2D;

  bool operator==(const BufKey& o) const noexcept {
    return addr == o.addr && span == o.span && row_stride == o.row_stride &&
           dtype == o.dtype && kind == o.kind;
  }
};

struct BufKeyHash {
  size_t operator()(const BufKey& k) const noexcept {
    uint64_t h = k.addr ^ (k.span * 0x9e3779b97f4a7c15ull) ^
                 (static_cast<uint64_t>(k.row_stride) * 0xbf58476d1ce4e5b9ull);
    h ^= (static_cast<uint64_t>(k.dtype) << 8) ^ static_cast<uint64_t>(k.kind);
    return static_cast<size_t>(h ^ (h >> 33));
  }
};

inline uint32_t tensor_row_stride(const TensorDesc& td) noexcept {
  return (td.ndims >= 2u && td.dims[1] > 1u) ? td.strides[1] : td.dims[0];
}

struct ByteSpan {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

inline bool spans_overlap(uint64_t a_lo, uint64_t a_hi,
                          uint64_t b_lo, uint64_t b_hi) noexcept {
  return a_lo < b_hi && b_lo < a_hi;
}

inline bool span_lists_overlap(const std::vector<ByteSpan>& a,
                               const std::vector<ByteSpan>& b) noexcept {
  for (const auto& x : a) {
    for (const auto& y : b) {
      if (spans_overlap(x.lo, x.hi, y.lo, y.hi)) return true;
    }
  }
  return false;
}

inline bool footprint_overlaps_spans(const std::vector<gaudirt::graph_pass::GraphOpFootprint::Span>& fp,
                                     const std::vector<ByteSpan>& spans) noexcept {
  if (spans.empty()) return false;
  for (const auto& s : fp) {
    if (s.is_patched) return true;  // Fail-closed: patched op may alias any span.
    for (const auto& b : spans) {
      if (spans_overlap(s.lo, s.hi, b.lo, b.hi)) return true;
    }
  }
  return false;
}

inline uint64_t tensor_byte_span(const TensorDesc& td) noexcept {
  if (td.ndims == 0u || td.ndims > 5u) return 0ull;
  uint64_t max_idx = 0ull;
  for (uint32_t d = 0u; d < td.ndims; ++d) {
    if (td.dims[d] == 0u) return 0ull;
    const uint64_t step = static_cast<uint64_t>(td.dims[d] - 1u) * static_cast<uint64_t>(td.strides[d]);
    max_idx += step;
  }
  return (max_idx + 1ull) * static_cast<uint64_t>(dtype_size(td.dtype));
}

inline bool is_fusible_dtype(DType dt) noexcept {
  return dt == DType::BF16 || dt == DType::FP16 || dt == DType::FP8_143 || dt == DType::FP32;
}

inline bool is_op_eligible(const gaudirt::graph_pass::GraphTpcFusionOp& op,
                           const VliwFusionMeta*& meta_out) noexcept {
  meta_out = nullptr;
  if (!op.fusion_meta || op.has_predicate || !op.full_cores) return false;
  const auto* m = static_cast<const VliwFusionMeta*>(op.fusion_meta.get());
  if (!m || !m->spec || !m->contiguous_only || m->rows == 0u || m->cols == 0u) return false;
  const auto& spec = *m->spec;
  if (spec.num_inputs + spec.num_outputs != op.tensors.size()) return false;
  if (spec.input_params.size() != spec.num_inputs ||
      spec.output_params.size() != spec.num_outputs) return false;
  if (m->srf_f32.size() != spec.num_srfs) return false;
  for (const auto& srf : op.srfs) {
    if (srf.is_patched()) return false;
  }
  for (const auto& td : op.tensors) {
    if (td.addr.is_patched() || td.addr.addr == 0ull) return false;
    if (tensor_byte_span(td) == 0ull) return false;
  }
  for (const auto& ip : spec.input_params) {
    if (!is_fusible_dtype(ip.dtype)) return false;
  }
  for (const auto& opm : spec.output_params) {
    if (!is_fusible_dtype(opm.dtype)) return false;
  }
  meta_out = m;
  return true;
}

struct MemberSummary {
  size_t seg_pos = 0;  // index in seg_tpc_ops
  size_t tpc_index = 0;
  uint64_t op_index = 0;
  const VliwFusionMeta* meta = nullptr;
  std::vector<ByteSpan> reads;
  std::vector<ByteSpan> writes;
};

inline MemberSummary summarize_op(size_t seg_pos,
                                  const gaudirt::graph_pass::GraphTpcFusionOp& op,
                                  const VliwFusionMeta* meta) {
  MemberSummary s{};
  s.seg_pos = seg_pos;
  s.tpc_index = op.tpc_index;
  s.op_index = op.op_index;
  s.meta = meta;
  const uint32_t nin = meta->spec->num_inputs;
  for (size_t i = 0u; i < op.tensors.size(); ++i) {
    const auto& td = op.tensors[i];
    const uint64_t lo = td.addr.addr;
    const uint64_t sp = tensor_byte_span(td);
    const uint64_t hi = (lo <= std::numeric_limits<uint64_t>::max() - sp)
                            ? (lo + sp)
                            : std::numeric_limits<uint64_t>::max();
    if (i < nin) {
      s.reads.push_back(ByteSpan{lo, hi});
    } else {
      s.writes.push_back(ByteSpan{lo, hi});
    }
  }
  return s;
}

// Replay a single IrNode into PointwiseBuilder or RowReduceBuilder.
template <typename Builder>
inline Val replay_common_node(Builder& b,
                              const detail::IrNode& n,
                              const std::vector<Val>& vmap) {
  using detail::IrOp;
  switch (n.op) {
    case IrOp::ConstF32:    return b.constant(n.imm);
    case IrOp::Add:         return b.add(vmap[n.a], vmap[n.b]);
    case IrOp::Sub:         return b.sub(vmap[n.a], vmap[n.b]);
    case IrOp::Mul:         return b.mul(vmap[n.a], vmap[n.b]);
    case IrOp::Div:         return b.div(vmap[n.a], vmap[n.b]);
    case IrOp::Neg:         return b.neg(vmap[n.a]);
    case IrOp::Abs:         return b.abs(vmap[n.a]);
    case IrOp::Min:         return b.min(vmap[n.a], vmap[n.b]);
    case IrOp::Max:         return b.max(vmap[n.a], vmap[n.b]);
    case IrOp::Clamp:       return b.clamp(vmap[n.a], vmap[n.b], vmap[n.c]);
    case IrOp::Exp:         return b.exp(vmap[n.a]);
    case IrOp::Log:         return b.log(vmap[n.a]);
    case IrOp::Rcp:         return b.rcp(vmap[n.a]);
    case IrOp::Rsqrt:       return b.rsqrt(vmap[n.a]);
    case IrOp::Sqrt:        return b.sqrt(vmap[n.a]);
    case IrOp::Sigmoid:     return b.sigmoid(vmap[n.a]);
    case IrOp::Tanh:        return b.tanh(vmap[n.a]);
    case IrOp::Silu:        return b.silu(vmap[n.a]);
    case IrOp::GeluTanh:    return b.gelu_tanh(vmap[n.a]);
    case IrOp::GeluErf:     return b.gelu_erf(vmap[n.a]);
    case IrOp::Relu:        return b.relu(vmap[n.a]);
    case IrOp::Softplus:    return b.softplus(vmap[n.a]);
    case IrOp::Sin:         return b.sin(vmap[n.a]);
    case IrOp::Cos:         return b.cos(vmap[n.a]);
    case IrOp::Pow2Ceil:    return b.pow2_ceil(vmap[n.a]);
    case IrOp::Pow2Inv:     return b.pow2_inv(vmap[n.a]);
    case IrOp::CmpEq:       return b.cmp_eq(vmap[n.a], vmap[n.b]);
    case IrOp::CmpNe:       return b.cmp_ne(vmap[n.a], vmap[n.b]);
    case IrOp::CmpLt:       return b.cmp_lt(vmap[n.a], vmap[n.b]);
    case IrOp::CmpLe:       return b.cmp_le(vmap[n.a], vmap[n.b]);
    case IrOp::CmpGt:       return b.cmp_gt(vmap[n.a], vmap[n.b]);
    case IrOp::CmpGe:       return b.cmp_ge(vmap[n.a], vmap[n.b]);
    case IrOp::Where:       return b.where(vmap[n.a], vmap[n.b], vmap[n.c]);
    case IrOp::CastBf16:    return b.cast(vmap[n.a], DType::BF16);
    case IrOp::CastFp16:    return b.cast(vmap[n.a], DType::FP16);
    case IrOp::CastFp8E4m3: return b.cast(vmap[n.a], DType::FP8_143);
    default:
      throw std::invalid_argument("graph_vliw_fusion: unsupported IrOp");
  }
}

inline Val replay_node_pw(PointwiseBuilder& b,
                          const detail::IrNode& n,
                          const std::vector<Val>& vmap) {
  return replay_common_node(b, n, vmap);
}

inline Val replay_node_rr(RowReduceBuilder& b,
                          const detail::IrNode& n,
                          const std::vector<Val>& vmap) {
  using detail::IrOp;
  switch (n.op) {
    case IrOp::ColsF32:      return b.cols_f32();
    case IrOp::InvColsF32:   return b.inv_cols();
    case IrOp::ReduceSum:    return b.reduce_sum(vmap[n.a]);
    case IrOp::ReduceSumSq:  return b.reduce_sum_sq(vmap[n.a]);
    case IrOp::ReduceMax:    return b.reduce_max(vmap[n.a]);
    case IrOp::ReduceMin:    return b.reduce_min(vmap[n.a]);
    case IrOp::ReduceAbsMax: return b.reduce_absmax(vmap[n.a]);
    default:
      return replay_common_node(b, n, vmap);
  }
}

// Fail-closed dead-buffer proof: returns true iff buffer [lo, hi) written by cluster C
// (last written by member op `last_write_op`, executing at `anchor_op_index`) is strictly
// dead after the cluster across the ENTIRE graph.
inline bool is_buffer_proven_dead_after_cluster(
    uint64_t lo,
    uint64_t hi,
    uint64_t last_write_op,
    uint64_t anchor_op_index,
    const std::unordered_set<uint64_t>& member_op_set,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals) noexcept {
  if (lo == 0ull || lo >= hi) return false;
  // 1. Must be completely enclosed in an EphemeralWindow covering its write lifetime.
  uint64_t enclosing_end = 0ull;
  bool in_ephemeral = false;
  for (const auto& w : ephemerals) {
    if (w.hbm_addr == 0ull || w.bytes == 0u) continue;
    const uint64_t w_lo = w.hbm_addr;
    const uint64_t w_hi = (w_lo <= std::numeric_limits<uint64_t>::max() - w.bytes)
                              ? (w_lo + w.bytes)
                              : std::numeric_limits<uint64_t>::max();
    if (w_lo <= lo && hi <= w_hi &&
        w.op_begin <= last_write_op && last_write_op < w.op_end) {
      in_ephemeral = true;
      enclosing_end = w.op_end;
      break;
    }
  }
  if (!in_ephemeral) return false;

  // 2. Scan all non-cluster ops strictly inside (min(last_write_op, anchor_op_index), enclosing_end).
  //    Because the buffer is strictly enclosed in an EphemeralWindow freed at `enclosing_end`,
  //    no live consumer can read it at or after `enclosing_end`.
  const uint64_t scan_after = std::min(last_write_op, anchor_op_index);
  for (const auto& fp : all_graph_ops) {
    if (member_op_set.count(fp.op_index)) continue;
    if (fp.op_index <= scan_after || fp.op_index >= enclosing_end) continue;
    for (const auto& r : fp.reads) {
      if (r.is_patched) return false;
      if (spans_overlap(r.lo, r.hi, lo, hi)) return false;
    }
    if (!fp.is_predicated) {
      for (const auto& w : fp.writes) {
        if (!w.is_patched && w.is_dense_write && w.lo <= lo && hi <= w.hi) {
          return true;  // Fully overwritten unconditionally before any read.
        }
      }
    }
  }
  return true;
}

// Check if moving every op `m` in `moved_ops` from `m.op_index` to `new_op_index` violates any
// RAW/WAR/WAW hazard or barrier with intervening ops, or changes membership in any overlapping
// EphemeralWindow (ignoring disjoint-in-time allocator reuse windows at the same HBM address).
inline bool check_move_legality(
    const std::vector<MemberSummary>& moved_ops,
    uint64_t new_op_index,
    const std::unordered_set<uint64_t>& exclude_op_indices,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals) noexcept {
  for (const auto& m : moved_ops) {
    const uint64_t lo_op = std::min(m.op_index, new_op_index);
    const uint64_t hi_op = std::max(m.op_index, new_op_index);
    if (lo_op < hi_op) {
      for (const auto& fp : all_graph_ops) {
        if (fp.op_index <= lo_op || fp.op_index >= hi_op) continue;
        if (exclude_op_indices.count(fp.op_index)) continue;
        if (fp.is_barrier || fp.is_comm) return false;
        if (footprint_overlaps_spans(fp.reads, m.writes)) return false;
        if (footprint_overlaps_spans(fp.writes, m.reads)) return false;
        if (footprint_overlaps_spans(fp.writes, m.writes)) return false;
      }
    }
    auto check_wins = [&](const std::vector<ByteSpan>& spans) -> bool {
      for (const auto& sp : spans) {
        for (const auto& w : ephemerals) {
          if (w.hbm_addr == 0ull || w.bytes == 0u) continue;
          const uint64_t w_lo = w.hbm_addr;
          const uint64_t w_hi = (w_lo <= std::numeric_limits<uint64_t>::max() - w.bytes)
                                    ? (w_lo + w.bytes)
                                    : std::numeric_limits<uint64_t>::max();
          if (spans_overlap(sp.lo, sp.hi, w_lo, w_hi)) {
            const bool was_in = (m.op_index >= w.op_begin && m.op_index < w.op_end);
            const bool now_in = (new_op_index >= w.op_begin && new_op_index < w.op_end);
            if (was_in != now_in) return false;
          }
        }
      }
      return true;
    };
    if (!check_wins(m.reads) || !check_wins(m.writes)) return false;
  }
  return true;
}

// Fail-closed dead-buffer proof before a specific intervening op `before_op`:
// returns true iff buffer [lo, hi) written at `last_write_op` (< before_op) is strictly dead
// before `before_op` executes (either its EphemeralWindow ended <= before_op with no intervening
// non-member read, or an unconditional non-member dense write overwrote it <= before_op with
// no non-member read at or before that overwrite).
inline bool is_buffer_proven_dead_before_op(
    uint64_t lo,
    uint64_t hi,
    uint64_t last_write_op,
    uint64_t before_op,
    const std::unordered_set<uint64_t>& member_op_set,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals) noexcept {
  if (lo == 0ull || lo >= hi || last_write_op >= before_op) return false;
  for (const auto& w : ephemerals) {
    if (w.hbm_addr == 0ull || w.bytes == 0u) continue;
    const uint64_t w_lo = w.hbm_addr;
    const uint64_t w_hi = (w_lo <= std::numeric_limits<uint64_t>::max() - w.bytes)
                              ? (w_lo + w.bytes)
                              : std::numeric_limits<uint64_t>::max();
    if (w_lo <= lo && hi <= w_hi &&
        w.op_begin <= last_write_op && last_write_op < w.op_end &&
        w.op_end <= before_op) {
      bool any_read = false;
      for (const auto& fp : all_graph_ops) {
        if (member_op_set.count(fp.op_index)) continue;
        if (fp.op_index <= last_write_op || fp.op_index >= w.op_end) continue;
        for (const auto& r : fp.reads) {
          if (r.is_patched || spans_overlap(r.lo, r.hi, lo, hi)) {
            any_read = true;
            break;
          }
        }
        if (any_read) break;
      }
      if (!any_read) return true;
    }
  }
  uint64_t first_overwrite = std::numeric_limits<uint64_t>::max();
  for (const auto& fp : all_graph_ops) {
    if (member_op_set.count(fp.op_index)) continue;
    if (fp.op_index <= last_write_op || fp.op_index > before_op) continue;
    if (!fp.is_predicated) {
      for (const auto& w : fp.writes) {
        if (!w.is_patched && w.is_dense_write && w.lo <= lo && hi <= w.hi) {
          first_overwrite = std::min(first_overwrite, fp.op_index);
        }
      }
    }
  }
  if (first_overwrite == std::numeric_limits<uint64_t>::max()) return false;
  for (const auto& fp : all_graph_ops) {
    if (member_op_set.count(fp.op_index)) continue;
    if (fp.op_index <= last_write_op || fp.op_index > first_overwrite) continue;
    for (const auto& r : fp.reads) {
      if (r.is_patched || spans_overlap(r.lo, r.hi, lo, hi)) return false;
    }
  }
  return true;
}

struct LiveOutputEntry {
  BufKey key;
  Val val{};
  TensorDesc desc;
  uint64_t last_write_op = 0;
  bool is_row_scalar = false;
  bool killed = false;
};

// Compose a sequence of >= 2 eligible ops into a single CodegenKernelSpec + physical tensors/SRFs.
// Returns true on success; returns false fail-closed on any unsupported aliasing, stage overflow,
// tensor/SRF budget overflow, or VLIW compilation rejection.
template <typename Builder, typename ReplayFn>
inline bool build_composed_spec(
    const std::vector<MemberSummary>& members,
    const std::vector<gaudirt::graph_pass::GraphTpcFusionOp>& seg_tpc_ops,
    uint64_t anchor_op_index,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals,
    ReplayFn replay_fn,
    FusedTpcClusterPlan& out_plan) {
  const uint32_t rows = members[0].meta->rows;
  const uint32_t cols = members[0].meta->cols;

  Builder b("graph_fused_vliw");

  struct ExtInputEntry {
    BufKey key;
    TensorDesc desc;
    Val val0{};
    Val val1{};  // Only used when key.kind == SplitPair
  };
  std::vector<ExtInputEntry> ext_inputs;
  std::unordered_map<BufKey, size_t, BufKeyHash> ext_input_idx;

  // Map from buffer key -> current SSA Val produced by an earlier op in this cluster.
  std::unordered_map<BufKey, Val, BufKeyHash> live_vals;
  // Ordered list of physical outputs written by the cluster (deduplicated on WAW).
  std::vector<LiveOutputEntry> outputs;
  std::unordered_map<BufKey, size_t, BufKeyHash> output_idx;
  // Track all byte spans written by earlier ops in the cluster to reject partial overlaps.
  std::vector<std::pair<BufKey, ByteSpan>> written_spans;
  std::vector<std::pair<BufKey, ByteSpan>> ext_input_spans;

  std::vector<SrfArg> merged_srfs;
  bool any_edge_fused = false;

  auto has_partial_overlap = [](const std::vector<std::pair<BufKey, ByteSpan>>& list,
                                const BufKey& key, const ByteSpan& sp) -> bool {
    for (const auto& kv : list) {
      if (kv.first == key) continue;
      if (spans_overlap(kv.second.lo, kv.second.hi, sp.lo, sp.hi)) return true;
    }
    return false;
  };

  std::unordered_set<uint64_t> member_op_set;
  member_op_set.reserve(members.size());
  for (const auto& m : members) {
    member_op_set.insert(m.op_index);
  }

  for (size_t mi = 0u; mi < members.size(); ++mi) {
    const auto& mem = members[mi];
    // Handle any intervening non-member ops between members[mi - 1] and members[mi]:
    // if an intervening op writes a span (e.g., pool-reused ephemeral address), invalidate
    // stale forwarded values in `live_vals`, reject WAR against external inputs when the
    // cluster runs after the intervening op, and retire dead earlier outputs cleanly.
    if (mi > 0u) {
      const uint64_t prev_op = members[mi - 1u].op_index;
      if (mem.op_index <= prev_op) return false;
      for (const auto& fp : all_graph_ops) {
        if (fp.op_index <= prev_op || fp.op_index >= mem.op_index) continue;
        if (member_op_set.count(fp.op_index)) continue;
        for (const auto& w : fp.writes) {
          if (fp.op_index < anchor_op_index) {
            for (const auto& kv : ext_input_spans) {
              if (w.is_patched || spans_overlap(w.lo, w.hi, kv.second.lo, kv.second.hi)) {
                return false;
              }
            }
          }
          for (auto lit = live_vals.begin(); lit != live_vals.end();) {
            const uint64_t l_lo = lit->first.addr;
            const uint64_t l_hi = l_lo + lit->first.span;
            if (w.is_patched || spans_overlap(w.lo, w.hi, l_lo, l_hi)) {
              lit = live_vals.erase(lit);
            } else {
              ++lit;
            }
          }
          if (fp.op_index < anchor_op_index) {
            for (auto& o : outputs) {
              if (o.killed) continue;
              const uint64_t o_lo = o.key.addr;
              const uint64_t o_hi = o_lo + o.key.span;
              if (w.is_patched || spans_overlap(w.lo, w.hi, o_lo, o_hi)) {
                if (!is_buffer_proven_dead_before_op(o_lo, o_hi, o.last_write_op, fp.op_index,
                                                     member_op_set, all_graph_ops, ephemerals)) {
                  return false;
                }
                o.killed = true;
                output_idx.erase(o.key);
                written_spans.erase(
                    std::remove_if(written_spans.begin(), written_spans.end(),
                                   [&](const auto& kv) { return kv.first == o.key; }),
                    written_spans.end());
              }
            }
          }
        }
      }
    }
    const auto& gop = seg_tpc_ops[mem.seg_pos];
    const auto& spec = *mem.meta->spec;
    const auto& ir = spec.ir;
    const uint32_t nin = spec.num_inputs;
    const uint32_t nout = spec.num_outputs;

    // 1. Resolve each physical input tensor of `mem` (either forwarded from `live_vals` or external).
    struct ResolvedIn {
      bool is_split_pair = false;
      Val v0{};
      Val v1{};
    };
    std::vector<ResolvedIn> resolved_ins(nin);

    for (uint32_t ti = 0u; ti < nin; ++ti) {
      const auto& ip = spec.input_params[ti];
      const auto& td = gop.tensors[ti];
      const uint64_t sp_len = tensor_byte_span(td);
      const BufKey key{td.addr.addr, sp_len, tensor_row_stride(td), ip.dtype,
                       shape_kind_for_input(ip.kind)};
      const ByteSpan sp{td.addr.addr, td.addr.addr + sp_len};

      if (has_partial_overlap(written_spans, key, sp)) {
        return false;  // Partial overlap with an earlier write in this cluster -> fail-closed.
      }

      if (ip.kind != CodegenInputKind::SplitPair) {
        auto lit = live_vals.find(key);
        if (lit != live_vals.end()) {
          resolved_ins[ti] = ResolvedIn{false, lit->second, Val{}};
          any_edge_fused = true;
          continue;
        }
      }

      // External input: check if already declared in ext_inputs.
      auto eit = ext_input_idx.find(key);
      if (eit != ext_input_idx.end()) {
        const auto& e = ext_inputs[eit->second];
        resolved_ins[ti] = ResolvedIn{ip.kind == CodegenInputKind::SplitPair, e.val0, e.val1};
        continue;
      }
      if (has_partial_overlap(ext_input_spans, key, sp)) {
        return false;  // Partial overlap between distinct external inputs.
      }

      ExtInputEntry entry{};
      entry.key = key;
      entry.desc = td;
      entry.desc.access = Access::Read;
      if (ip.kind == CodegenInputKind::SplitPair) {
        auto pair = b.input_split_pair(ip.dtype);
        entry.val0 = pair.first;
        entry.val1 = pair.second;
      } else {
        Broadcast bc = Broadcast::Full2D;
        if (ip.kind == CodegenInputKind::RowVec) bc = Broadcast::RowVec;
        else if (ip.kind == CodegenInputKind::ColVec) bc = Broadcast::ColVec;
        entry.val0 = b.input(ip.dtype, bc);
      }
      ext_input_idx[key] = ext_inputs.size();
      ext_inputs.push_back(entry);
      ext_input_spans.push_back({key, sp});
      resolved_ins[ti] = ResolvedIn{ip.kind == CodegenInputKind::SplitPair, entry.val0, entry.val1};
    }

    // 2. Allocate SRFs for `mem`.
    std::vector<Val> local_srfs;
    local_srfs.reserve(spec.num_srfs);
    for (uint32_t si = 0u; si < spec.num_srfs; ++si) {
      local_srfs.push_back(b.scalar_f32());
      merged_srfs.push_back(SrfArg::f32(mem.meta->srf_f32[si]));
    }
    if (merged_srfs.size() > kCodegenMaxDirectVliwSrfs) return false;

    // 3. Replay IR nodes into `b`.
    std::vector<Val> vmap(ir.nodes.size());
    for (size_t ni = 0u; ni < ir.nodes.size(); ++ni) {
      const auto& node = ir.nodes[ni];
      if (node.op == detail::IrOp::Input) {
        const auto& iin = ir.inputs[node.a];
        const auto& rin = resolved_ins[iin.tensor_idx];
        vmap[ni] = (iin.bcast == Broadcast::SplitHalf1) ? rin.v1 : rin.v0;
      } else if (node.op == detail::IrOp::ScalarSrf) {
        vmap[ni] = local_srfs[node.a];
      } else {
        vmap[ni] = replay_fn(b, node, vmap);
      }
    }

    // 4. Register outputs of `mem` into `live_vals` and `outputs`.
    for (uint32_t oi = 0u; oi < nout; ++oi) {
      const auto& iout = ir.outputs[oi];
      const auto& td = gop.tensors[nin + oi];
      const uint64_t sp_len = tensor_byte_span(td);
      const BufKey key{td.addr.addr, sp_len, tensor_row_stride(td), iout.dtype,
                       shape_kind_for_output(iout.is_row_scalar)};
      const ByteSpan sp{td.addr.addr, td.addr.addr + sp_len};

      if (has_partial_overlap(written_spans, key, sp)) return false;
      if (has_partial_overlap(ext_input_spans, key, sp)) return false;

      // Exact in-place contract: output may alias an external input ONLY if both are contiguous
      // Full2D with identical dtype size and identical byte span.
      auto eit = ext_input_idx.find(key);
      if (eit != ext_input_idx.end()) {
        const auto& e = ext_inputs[eit->second];
        if (e.key.kind != BufShapeKind::Full2D || key.kind != BufShapeKind::Full2D ||
            e.key.row_stride != cols || key.row_stride != cols ||
            dtype_size(e.key.dtype) != dtype_size(key.dtype)) {
          return false;
        }
      }

      Val out_val = vmap[iout.val_id];
      // Exact precision boundary preservation when forwarded to downstream fused consumers:
      // round to the intermediate tensor's declared storage dtype (1 VPU cycle, 0-ULP drift).
      Val fwd_val = (iout.dtype == DType::FP32) ? out_val : b.cast(out_val, iout.dtype);
      live_vals[key] = fwd_val;

      auto oit = output_idx.find(key);
      if (oit != output_idx.end()) {
        outputs[oit->second].val = out_val;
        outputs[oit->second].desc = td;
        outputs[oit->second].last_write_op = mem.op_index;
        outputs[oit->second].is_row_scalar = iout.is_row_scalar;
      } else {
        output_idx[key] = outputs.size();
        outputs.push_back(LiveOutputEntry{key, out_val, td, mem.op_index, iout.is_row_scalar});
        written_spans.push_back({key, sp});
      }
    }
  }

  // Only fuse when at least one producer->consumer dataflow edge is actually fused!
  if (!any_edge_fused) return false;

  // 5. Prune dead intermediate outputs proven dead across the entire graph.
  std::vector<LiveOutputEntry> live_outputs;
  live_outputs.reserve(outputs.size());
  for (const auto& o : outputs) {
    if (o.killed) continue;
    const bool is_dead = is_buffer_proven_dead_after_cluster(
        o.key.addr, o.key.addr + o.key.span, o.last_write_op, anchor_op_index,
        member_op_set, all_graph_ops, ephemerals);
    if (!is_dead) {
      live_outputs.push_back(o);
    }
  }
  if (live_outputs.empty()) return false;
  if (ext_inputs.size() + live_outputs.size() > kCodegenMaxTensors) return false;

  // 6. Emit final live outputs into builder and finalize CodegenKernelSpec.
  for (const auto& o : live_outputs) {
    if constexpr (std::is_same_v<Builder, PointwiseBuilder>) {
      if (o.is_row_scalar) return false;
      b.output(o.val, o.key.dtype);
    } else {
      if (o.is_row_scalar) {
        b.output_row_scalar(o.val, o.key.dtype);
      } else {
        b.output_2d(o.val, o.key.dtype);
      }
    }
  }

  CodegenKernelSpec merged_spec = b.build();

  // 7. Build physical TensorDesc vector preserving exact original shapes (e.g. {64, rows}
  //    broadcast scale lines) and safe Access::ReadWrite for validated in-place outputs.
  std::vector<TensorDesc> final_tensors;
  final_tensors.reserve(ext_inputs.size() + live_outputs.size());
  for (const auto& e : ext_inputs) {
    final_tensors.push_back(e.desc);
  }
  for (const auto& o : live_outputs) {
    TensorDesc td = o.desc;
    const bool aliases_in = (ext_input_idx.find(o.key) != ext_input_idx.end());
    td.access = aliases_in ? Access::ReadWrite : Access::Write;
    final_tensors.push_back(td);
  }

  out_plan = FusedTpcClusterPlan{};
  out_plan.member_tpc_indices.reserve(members.size());
  for (const auto& m : members) out_plan.member_tpc_indices.push_back(m.tpc_index);
  out_plan.anchor_op_index = anchor_op_index;
  out_plan.spec = std::move(merged_spec);
  out_plan.rows = rows;
  out_plan.cols = cols;
  out_plan.tensors = std::move(final_tensors);
  out_plan.srfs = std::move(merged_srfs);
  out_plan.small_vlm = false;
  out_plan.invalidate_caches = true;
  return true;
}

inline bool try_compose_cluster(
    const std::vector<MemberSummary>& members,
    const std::vector<gaudirt::graph_pass::GraphTpcFusionOp>& seg_tpc_ops,
    uint64_t anchor_op_index,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals,
    const std::function<bool(const CodegenKernelSpec&)>& vliw_validator,
    FusedTpcClusterPlan& out_plan) {
  if (members.size() < 2u) return false;
  bool any_row_reduce = false;
  bool any_pointwise = false;
  for (const auto& m : members) {
    if (m.meta->spec->kind == CodegenKind::RowReduce) {
      any_row_reduce = true;
    } else {
      any_pointwise = true;
    }
  }
  // Hardware Parallelism Cost Law grounded in HardwareSpec::gaudi2() (zero magic col limits):
  //   - Pointwise dispatches across `pw_cores = min(hw.tpc_cores, rows * ceil(cols / 128))`.
  //   - RowReduce dispatches across `rr_cores = min(hw.tpc_cores, rows)` (whole-row ownership).
  //   - When `rr_cores < pw_cores`, compare the extra serialized 128-elem VPU work per core
  //     (`extra_chunks * 32 / hw.tpc_clock_hz`) against the eliminated TPC launch+barrier
  //     latency plus SRAM intermediate round-trip (`2 * inter_bytes / hw.sram_peak_bytes_per_sec`).
  if (any_row_reduce && any_pointwise) {
    const HardwareSpec hw = HardwareSpec::gaudi2();
    const uint32_t rows = members[0].meta->rows;
    const uint32_t cols = members[0].meta->cols;
    const uint64_t col_blocks = (static_cast<uint64_t>(cols) + 127ull) / 128ull;
    const uint64_t pw_work = static_cast<uint64_t>(rows) * col_blocks;
    const uint64_t pw_cores = std::min<uint64_t>(hw.tpc_cores, pw_work);
    const uint64_t rr_cores = std::min<uint64_t>(hw.tpc_cores, rows);
    if (rr_cores < pw_cores) {
      const uint64_t pw_chunks_per_core = (pw_work + pw_cores - 1ull) / pw_cores;
      const uint64_t rr_rows_per_core = (static_cast<uint64_t>(rows) + rr_cores - 1ull) / rr_cores;
      const uint64_t rr_chunks_per_core = rr_rows_per_core * col_blocks;
      const uint64_t extra_chunks =
          (rr_chunks_per_core > pw_chunks_per_core) ? (rr_chunks_per_core - pw_chunks_per_core) : 0ull;
      constexpr double kLaunchBarrierSec = 2.5e-6;
      constexpr double kFusedChunkCycles = 32.0;
      const double inter_bytes = static_cast<double>(rows) * static_cast<double>(cols) * 2.0;
      const double extra_compute_s =
          (static_cast<double>(extra_chunks) * kFusedChunkCycles) / hw.tpc_clock_hz;
      const double saved_s =
          kLaunchBarrierSec + (2.0 * inter_bytes) / hw.sram_peak_bytes_per_sec;
      if (extra_compute_s > saved_s) return false;
    }
  }
  try {
    bool ok = false;
    if (any_row_reduce) {
      ok = build_composed_spec<RowReduceBuilder>(
          members, seg_tpc_ops, anchor_op_index, all_graph_ops, ephemerals,
          replay_node_rr, out_plan);
    } else {
      ok = build_composed_spec<PointwiseBuilder>(
          members, seg_tpc_ops, anchor_op_index, all_graph_ops, ephemerals,
          replay_node_pw, out_plan);
    }
    if (!ok) return false;
    if (vliw_validator && !vliw_validator(out_plan.spec)) return false;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

}  // namespace graph_fusion_detail

// Pure-host whole-segment VLIW TPC Fusion Planner (zero Device / SCAL dependencies).
// Greedily composes producer-consumer chains of VliwFusionMeta-annotated TPC ops within one
// Compute segment into single VLM-cached VLIW kernels, verifying intervening hazards, exact
// buffer aliasing, reduction stage budget (<= 2), tensor/SRF limits (<= 16), whole-graph
// dead-intermediate liveness, and VLIW compilability fail-closed.
inline std::vector<FusedTpcClusterPlan> plan_graph_tpc_fusions(
    const std::vector<gaudirt::graph_pass::GraphTpcFusionOp>& seg_tpc_ops,
    const std::vector<gaudirt::graph_pass::GraphOpFootprint>& all_graph_ops,
    const std::vector<gaudirt::graph_pass::GraphEphemeralWindow>& ephemerals,
    const std::function<bool(const CodegenKernelSpec&)>& vliw_validator = nullptr) {
  using namespace graph_fusion_detail;
  std::vector<FusedTpcClusterPlan> plans;
  if (seg_tpc_ops.size() < 2u) return plans;

  const size_t n = seg_tpc_ops.size();
  std::vector<const VliwFusionMeta*> metas(n, nullptr);
  std::vector<uint8_t> eligible(n, 0u);
  std::vector<MemberSummary> summaries(n);
  for (size_t i = 0u; i < n; ++i) {
    if (is_op_eligible(seg_tpc_ops[i], metas[i])) {
      eligible[i] = 1u;
      summaries[i] = summarize_op(i, seg_tpc_ops[i], metas[i]);
    }
  }

  std::vector<uint8_t> consumed(n, 0u);
  // Maintain a live working copy of all_graph_ops so when cluster C1 relocates member ops
  // to its anchor_op_index, later clusters C2 see C1's exact post-relocation footprints.
  std::vector<gaudirt::graph_pass::GraphOpFootprint> live_graph_ops = all_graph_ops;
  std::unordered_map<uint64_t, size_t> op_idx_to_fp;
  op_idx_to_fp.reserve(live_graph_ops.size());
  for (size_t fi = 0u; fi < live_graph_ops.size(); ++fi) {
    op_idx_to_fp[live_graph_ops[fi].op_index] = fi;
  }
  // Lookahead window in TPC ops within the same Compute segment (keeps planning O(N)).
  constexpr size_t kLookaheadOps = 16u;

  for (size_t i = 0u; i < n; ++i) {
    if (!eligible[i] || consumed[i]) continue;

    std::vector<MemberSummary> cluster;
    cluster.push_back(summaries[i]);
    std::unordered_set<uint64_t> cluster_op_set{summaries[i].op_index};
    uint64_t anchor_op = summaries[i].op_index;
    // Live physical footprint of the already-composed cluster at `anchor_op` (excludes
    // dead intermediates already pruned inside `best_plan`, so relocating the cluster does
    // not falsely depend on eliminated buffers).
    MemberSummary cluster_live = summaries[i];
    FusedTpcClusterPlan best_plan{};
    bool has_best = false;

    const uint32_t rows = metas[i]->rows;
    const uint32_t cols = metas[i]->cols;

    const size_t scan_end = std::min(n, i + 1u + kLookaheadOps);
    for (size_t j = i + 1u; j < scan_end; ++j) {
      if (!eligible[j] || consumed[j]) continue;
      if (metas[j]->rows != rows || metas[j]->cols != cols) continue;

      const auto& cand = summaries[j];
      // Must share a producer->consumer dataflow edge with the current cluster!
      if (!span_lists_overlap(cluster_live.writes, cand.reads)) continue;

      // Determine legal anchor placement:
      //   Option A: move `cluster_live` forward to `cand.op_index` (preferred: keeps consumer's
      //             SRAM reservation lifetime exact, e.g., RMSNorm -> fp8_linear SRAM slot!).
      //   Option B: move `cand` backward to `anchor_op` (when `cluster_live` reads an ephemeral
      //             whose window ends at `cand.op_index` while `cand` writes SRAM).
      uint64_t new_anchor = 0ull;
      bool move_ok = false;
      const std::vector<MemberSummary> live_vec{cluster_live};
      const std::vector<MemberSummary> cand_vec{cand};
      if (check_move_legality(live_vec, cand.op_index, cluster_op_set, live_graph_ops, ephemerals)) {
        new_anchor = cand.op_index;
        move_ok = true;
      } else if (check_move_legality(cand_vec, anchor_op, cluster_op_set, live_graph_ops, ephemerals)) {
        new_anchor = anchor_op;
        move_ok = true;
      }
      if (!move_ok) continue;

      std::vector<MemberSummary> trial_cluster = cluster;
      trial_cluster.push_back(cand);
      FusedTpcClusterPlan trial_plan{};
      if (!try_compose_cluster(trial_cluster, seg_tpc_ops, new_anchor,
                               live_graph_ops, ephemerals, vliw_validator, trial_plan)) {
        continue;
      }

      cluster = std::move(trial_cluster);
      cluster_op_set.insert(cand.op_index);
      anchor_op = new_anchor;
      best_plan = std::move(trial_plan);
      has_best = true;

      // Refresh cluster_live from best_plan's exact live external inputs & live outputs!
      cluster_live.op_index = anchor_op;
      cluster_live.reads.clear();
      cluster_live.writes.clear();
      const uint32_t pnin = best_plan.spec.num_inputs;
      for (size_t ti = 0u; ti < best_plan.tensors.size(); ++ti) {
        const auto& td = best_plan.tensors[ti];
        const uint64_t lo = td.addr.addr;
        const uint64_t sp = tensor_byte_span(td);
        const uint64_t hi = (lo <= std::numeric_limits<uint64_t>::max() - sp)
                                ? (lo + sp)
                                : std::numeric_limits<uint64_t>::max();
        if (ti < pnin) {
          cluster_live.reads.push_back(ByteSpan{lo, hi});
        } else {
          cluster_live.writes.push_back(ByteSpan{lo, hi});
        }
      }
    }

    if (has_best) {
      for (const auto& m : cluster) consumed[m.seg_pos] = 1u;
      // Reflect relocated cluster footprint in live_graph_ops for subsequent clusters.
      for (const auto& m : cluster) {
        auto fit = op_idx_to_fp.find(m.op_index);
        if (fit != op_idx_to_fp.end()) {
          live_graph_ops[fit->second].reads.clear();
          live_graph_ops[fit->second].writes.clear();
        }
      }
      auto ait = op_idx_to_fp.find(best_plan.anchor_op_index);
      if (ait != op_idx_to_fp.end()) {
        auto& afp = live_graph_ops[ait->second];
        const uint32_t nin = best_plan.spec.num_inputs;
        for (size_t ti = 0u; ti < best_plan.tensors.size(); ++ti) {
          const auto& td = best_plan.tensors[ti];
          const uint64_t lo = td.addr.addr;
          const uint64_t sp = tensor_byte_span(td);
          const uint64_t hi = (lo <= std::numeric_limits<uint64_t>::max() - sp)
                                  ? (lo + sp)
                                  : std::numeric_limits<uint64_t>::max();
          if (ti < nin) {
            afp.reads.push_back(gaudirt::graph_pass::GraphOpFootprint::Span{lo, hi, false, false});
          } else {
            afp.writes.push_back(gaudirt::graph_pass::GraphOpFootprint::Span{lo, hi, false, true});
          }
        }
      }
      plans.push_back(std::move(best_plan));
    }
  }
  return plans;
}

}  // namespace gaudirt::ops
