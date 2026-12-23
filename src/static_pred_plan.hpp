// SPDX-License-Identifier: Apache-2.0
// Pure-host validation, core-box distribution, and Engine ARC V2 (GRT_ARC1 v2)
// chain-SOB DAG planner for Gaudi2 Static-CQ conditional dispatch & TPC CoreRange.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gaudirt/graph.hpp"
#include "gaudirt/types.hpp"
#include "hazard_engine.hpp"
#include "tpc_launch_validate.hpp"

namespace gaudirt::detail {

inline constexpr uint32_t kStaticNumTpcCores = 24u;
inline constexpr uint32_t kStaticNumMmeCores = 2u;
inline constexpr uint32_t kStaticNumPipeSobs = 128u;
inline constexpr uint16_t kStaticPipeSobMaxVal = 30000u;  // stay below 15-bit signed SOB cap (32767)
inline constexpr size_t kStaticProgMaxBytes = 8191u;
inline constexpr size_t kStaticProgEpilogueReserve = 64u;
inline constexpr size_t kStaticChunkFlushBytes = kStaticProgMaxBytes - kStaticProgEpilogueReserve;
inline constexpr size_t kPredicateLineBytes = 256u;
inline constexpr size_t kPredicateLineMinAlign = 256u;
inline constexpr uint8_t kMinHardwarePredId = 1u;
inline constexpr uint8_t kMaxHardwarePredId = 63u;
inline constexpr uint32_t kArcMaxPredLines = 64u;   // 16 KiB DCCM pred_cache (64 x 256B)
inline constexpr uint16_t kArcPredAlways = 0x0FFFu; // 12-bit sentinel => always execute
inline constexpr size_t kArcMaxEpochOps = 4096u;

inline void validate_predicate_ref(const PredicateRef& pred, const char* where) {
  if (!pred.active()) {
    if (pred.group_pred_id != 0u) {
      throw std::invalid_argument(
          std::string(where) +
          ": unconditional PredicateRef (pred_id=0) must have group_pred_id=0");
    }
    return;
  }
  if (pred.pred_id < kMinHardwarePredId || pred.pred_id > kMaxHardwarePredId) {
    throw std::invalid_argument(
        std::string(where) + ": predicate ID " + std::to_string(pred.pred_id) +
        " is invalid (valid range is [1, 63])");
  }
  if (pred.group_pred_id != 0u) {
    if (pred.group_pred_id < kMinHardwarePredId || pred.group_pred_id > kMaxHardwarePredId) {
      throw std::invalid_argument(
          std::string(where) + ": group predicate ID " +
          std::to_string(pred.group_pred_id) + " is invalid (valid range is [1, 63])");
    }
    if (pred.group_pred_id == pred.pred_id) {
      throw std::invalid_argument(
          std::string(where) + ": group_pred_id must differ from pred_id");
    }
  }
  if (pred.line.is_patched()) {
    throw std::invalid_argument(
        std::string(where) +
        ": active PredicateRef::line must be a fixed 256B-aligned SRAM address (not a PatchSlot)");
  }
  if (pred.line.addr == 0ull) {
    throw std::invalid_argument(
        std::string(where) + ": active PredicateRef requires non-null SRAM predicate line address");
  }
  if ((pred.line.addr % kPredicateLineMinAlign) != 0ull) {
    throw std::invalid_argument(
        std::string(where) + ": PredicateRef::line address must be 256-byte aligned");
  }
}

inline bool same_addr_ref(const AddrRef& a, const AddrRef& b) noexcept {
  if (a.is_patched() != b.is_patched()) return false;
  if (!a.is_patched()) return a.addr == b.addr;
  return a.graph_id == b.graph_id && a.patch_id == b.patch_id &&
         a.patch_offset == b.patch_offset;
}

inline bool same_predicate_ref(const PredicateRef& a, const PredicateRef& b) noexcept {
  if (a.pred_id != b.pred_id) return false;
  if (a.pred_id == 0u) return true;
  return same_addr_ref(a.line, b.line);
}

inline bool same_mutex_group(const PredicateRef& a, const PredicateRef& b) noexcept {
  return a.is_grouped() && b.is_grouped() &&
         a.group_pred_id == b.group_pred_id &&
         same_addr_ref(a.line, b.line);
}

inline bool same_mutex_group_distinct(const PredicateRef& a, const PredicateRef& b) noexcept {
  return same_mutex_group(a, b) && a.pred_id != b.pred_id;
}

inline bool same_effective_predicate_ref(const PredicateRef& a, const PredicateRef& b) noexcept {
  return same_predicate_ref(a.effective(), b.effective());
}

struct TpcCoreBox {
  uint8_t core_id = 0;
  std::array<uint32_t, 5> tid_base{0, 0, 0, 0, 0};
  std::array<uint32_t, 5> tid_size{1, 1, 1, 1, 1};
};

// Distribute a 5D TPC launch grid onto the explicit CoreRange [cores.lo, cores.hi).
inline std::vector<TpcCoreBox> compute_tpc_core_boxes(const TpcLaunchParams& params,
                                                      CoreRange cores) {
  if (!cores.valid()) {
    throw std::invalid_argument(
        "Static-CQ TPC launch: invalid CoreRange [" + std::to_string(cores.lo) + ", " +
        std::to_string(cores.hi) + ")");
  }
  validate_tpc_launch_grid(params);
  const uint32_t avail = cores.count();
  std::vector<TpcCoreBox> out;

  if (params.enable_two_boxes) {
    const uint32_t dim = params.two_box_dim;
    const uint32_t big = params.box[dim];
    const uint32_t small = big - 1u;
    uint32_t cur = 0u;
    for (uint32_t b = 0u; b < avail && cur < params.grid[dim]; ++b) {
      const uint32_t step = (b < params.two_box_tpc_idx) ? big : small;
      const uint32_t sz = std::min(step, params.grid[dim] - cur);
      if (sz == 0u) break;
      TpcCoreBox cb{};
      cb.core_id = static_cast<uint8_t>(cores.lo + b);
      cb.tid_base = params.base;
      cb.tid_size = params.grid;
      cb.tid_base[dim] = params.base[dim] + cur;
      cb.tid_size[dim] = sz;
      out.push_back(cb);
      cur += sz;
    }
    if (cur < params.grid[dim]) {
      throw std::invalid_argument(
          "Static-CQ TPC launch: two-box grid exceeds CoreRange [" +
          std::to_string(cores.lo) + ", " + std::to_string(cores.hi) +
          ") capacity (" + std::to_string(avail) + " cores)");
    }
    return out;
  }

  std::array<uint32_t, 5> n_boxes{};
  uint64_t total_boxes = 1u;
  for (int d = 0; d < 5; ++d) {
    n_boxes[d] = 1u + (params.grid[d] - 1u) / params.box[d];
    total_boxes *= n_boxes[d];
  }
  if (total_boxes > avail) {
    throw std::invalid_argument(
        "Static-CQ TPC launch: grid requires " + std::to_string(total_boxes) +
        " boxes, exceeding CoreRange [" + std::to_string(cores.lo) + ", " +
        std::to_string(cores.hi) + ") capacity (" + std::to_string(avail) + " cores)");
  }

  out.reserve(static_cast<size_t>(total_boxes));
  uint32_t b = 0u;
  for (uint32_t i4 = 0u; i4 < n_boxes[4]; ++i4) {
    for (uint32_t i3 = 0u; i3 < n_boxes[3]; ++i3) {
      for (uint32_t i2 = 0u; i2 < n_boxes[2]; ++i2) {
        for (uint32_t i1 = 0u; i1 < n_boxes[1]; ++i1) {
          for (uint32_t i0 = 0u; i0 < n_boxes[0]; ++i0) {
            const uint32_t idx[5] = {i0, i1, i2, i3, i4};
            TpcCoreBox cb{};
            cb.core_id = static_cast<uint8_t>(cores.lo + b);
            for (int d = 0; d < 5; ++d) {
              const uint32_t off = idx[d] * params.box[d];
              cb.tid_base[d] = params.base[d] + off;
              cb.tid_size[d] = std::min(params.box[d], params.grid[d] - off);
            }
            out.push_back(cb);
            ++b;
          }
        }
      }
    }
  }
  return out;
}

// -----------------------------------------------------------------------------
// Pure-Host Engine ARC V2 (GRT_ARC1 v2) Chain-SOB DAG Planner
// -----------------------------------------------------------------------------
struct StaticPredOpSummary {
  bool is_tpc = false;
  uint32_t core_mask = 0;        // TPC: bitmask of participating cores; MME: 0x3
  uint16_t signal_delta = 0;     // Total SOB increment emitted by this op (TPC: popcount; MME: 2*acts)
  PredicateRef predicate{};
  std::vector<size_t> hazard_preds;        // Direct hazard predecessor indices j < i
  std::vector<uint64_t> written_pred_lines; // 256B-aligned active predicate-line addrs written by this op
};

struct ArcV2Unit {
  size_t op_begin = 0;   // relative to epoch op_begin
  size_t op_end = 0;     // exclusive, relative to epoch op_begin
  bool is_cond = false;
  bool is_grouped = false;
  uint16_t eff_pred_word = kArcPredAlways;
  uint16_t delta = 0;
  int16_t chain = -1;
  uint32_t prod_idx = 0;
  std::vector<size_t> preds;  // direct predecessor unit indices within epoch
};

struct ArcV2EpochPlan {
  bool valid = false;
  size_t op_begin = 0;   // global op index
  size_t op_end = 0;     // global op index (exclusive)
  uint32_t num_chains = 0;
  std::vector<uint64_t> unique_lines;        // sorted unique 256B-aligned SRAM line addrs (<= 64)
  std::vector<uint32_t> line_last_writer_u;  // unit idx writing unique_lines[l], or UINT32_MAX
  std::vector<ArcV2Unit> units;
  std::vector<size_t> op_to_unit;            // [op_end - op_begin]
  std::vector<uint16_t> op_pred_word;        // [op_end - op_begin]
  std::vector<int16_t> op_sob_slot;          // [op_end - op_begin]
  std::vector<std::vector<std::pair<uint16_t, uint16_t>>> chain_prods;  // (pred_word, delta)
  std::vector<std::vector<uint32_t>> chain_prod_units;
  size_t reach_words = 0;
  std::vector<uint64_t> unit_reach;          // [units.size() * reach_words]
};

struct ArcV2DagPlan {
  std::vector<ArcV2EpochPlan> epochs;
};

inline bool arc_v2_op_writes_line(const StaticPredOpSummary& op, uint64_t line_addr) noexcept {
  for (uint64_t w : op.written_pred_lines) {
    if (w == line_addr) return true;
  }
  return false;
}

inline ArcV2EpochPlan try_build_arc_v2_epoch(const std::vector<StaticPredOpSummary>& ops,
                                             size_t ep_begin,
                                             size_t ep_end) {
  ArcV2EpochPlan plan{};
  if (ep_begin >= ep_end || ep_end > ops.size()) return plan;
  const size_t ep_len = ep_end - ep_begin;
  if (ep_len > kArcMaxEpochOps) return plan;

  // 1. Collect unique predicate lines and verify no op writes a line read by an earlier/same op
  //    (nor is any in-epoch predicate-line writer itself predicated).
  std::vector<uint64_t> line_addrs;
  for (size_t i = ep_begin; i < ep_end; ++i) {
    if (!ops[i].predicate.active()) continue;
    const uint64_t la = ops[i].predicate.line.addr;
    line_addrs.push_back(la);
    for (size_t j = ep_begin; j < ep_end; ++j) {
      if (!arc_v2_op_writes_line(ops[j], la)) continue;
      if (j >= i || ops[j].predicate.active()) {
        return plan;
      }
    }
  }
  std::sort(line_addrs.begin(), line_addrs.end());
  line_addrs.erase(std::unique(line_addrs.begin(), line_addrs.end()), line_addrs.end());
  if (line_addrs.size() > kArcMaxPredLines) return plan;
  plan.unique_lines = std::move(line_addrs);

  auto find_line_slot = [&](uint64_t la) -> uint32_t {
    auto it = std::lower_bound(plan.unique_lines.begin(), plan.unique_lines.end(), la);
    return static_cast<uint32_t>(it - plan.unique_lines.begin());
  };

  // 2. Coalesce contiguous mutex groups into single logical units.
  plan.op_to_unit.assign(ep_len, 0u);
  plan.op_pred_word.assign(ep_len, kArcPredAlways);
  for (size_t rel = 0u; rel < ep_len;) {
    const size_t gi = ep_begin + rel;
    const auto& op0 = ops[gi];
    size_t run_end = rel + 1u;
    bool grouped_run = false;
    if (op0.predicate.is_grouped()) {
      while (run_end < ep_len) {
        const size_t gj = ep_begin + run_end;
        const auto& opj = ops[gj];
        if (!opj.predicate.is_grouped() ||
            opj.is_tpc != op0.is_tpc ||
            opj.predicate.line.addr != op0.predicate.line.addr ||
            opj.predicate.group_pred_id != op0.predicate.group_pred_id ||
            opj.signal_delta != op0.signal_delta) {
          break;
        }
        ++run_end;
      }
      grouped_run = true;
    }
    const size_t uid = plan.units.size();
    ArcV2Unit u{};
    u.op_begin = rel;
    u.op_end = run_end;
    u.is_cond = op0.predicate.active();
    u.is_grouped = grouped_run;
    u.delta = op0.signal_delta;
    if (u.is_cond) {
      const uint32_t lslot = find_line_slot(op0.predicate.line.addr);
      const uint8_t eff_pid =
          grouped_run ? op0.predicate.group_pred_id : op0.predicate.pred_id;
      u.eff_pred_word = static_cast<uint16_t>(lslot * 64u + eff_pid);
      for (size_t k = rel; k < run_end; ++k) {
        plan.op_pred_word[k] =
            static_cast<uint16_t>(lslot * 64u + ops[ep_begin + k].predicate.pred_id);
      }
    }
    for (size_t k = rel; k < run_end; ++k) {
      plan.op_to_unit[k] = uid;
    }
    plan.units.push_back(std::move(u));
    rel = run_end;
  }

  // Reject duplicate non-contiguous mutex group (same line + group_pred_id + engine) in one epoch.
  for (size_t u1 = 0u; u1 < plan.units.size(); ++u1) {
    if (!plan.units[u1].is_grouped) continue;
    const auto& op1 = ops[ep_begin + plan.units[u1].op_begin];
    for (size_t u2 = u1 + 1u; u2 < plan.units.size(); ++u2) {
      if (!plan.units[u2].is_grouped) continue;
      const auto& op2 = ops[ep_begin + plan.units[u2].op_begin];
      if (op1.predicate.line.addr == op2.predicate.line.addr &&
          op1.predicate.group_pred_id == op2.predicate.group_pred_id &&
          op1.is_tpc == op2.is_tpc) {
        return plan;
      }
    }
  }

  // 3. Track last writer unit for each unique predicate line and build unit-level hazard DAG.
  const size_t U = plan.units.size();
  plan.line_last_writer_u.assign(plan.unique_lines.size(), UINT32_MAX);
  for (size_t l = 0u; l < plan.unique_lines.size(); ++l) {
    const uint64_t la = plan.unique_lines[l];
    for (size_t rel = 0u; rel < ep_len; ++rel) {
      if (arc_v2_op_writes_line(ops[ep_begin + rel], la)) {
        plan.line_last_writer_u[l] = static_cast<uint32_t>(plan.op_to_unit[rel]);
      }
    }
  }

  std::vector<uint8_t> unit_needs_sig(U, 0u);
  for (size_t u_idx = 0u; u_idx < U; ++u_idx) {
    auto& u = plan.units[u_idx];
    for (size_t rel = u.op_begin; rel < u.op_end; ++rel) {
      for (size_t hj : ops[ep_begin + rel].hazard_preds) {
        if (hj < ep_begin || hj >= ep_end) continue;
        const size_t pu = plan.op_to_unit[hj - ep_begin];
        if (pu == u_idx) continue;
        if (std::find(u.preds.begin(), u.preds.end(), pu) == u.preds.end()) {
          u.preds.push_back(pu);
          unit_needs_sig[pu] = 1u;
        }
      }
    }
  }
  for (uint32_t wu : plan.line_last_writer_u) {
    if (wu != UINT32_MAX) unit_needs_sig[wu] = 1u;
  }

  // 4. Transitive reachability + greedy chain-SOB coloring (<= 128 chains, <= 30000 cum delta).
  const size_t rw = (U + 63u) / 64u;
  plan.reach_words = rw;
  plan.unit_reach.assign(U * rw, 0ull);
  auto test_reach = [&](size_t u_idx, size_t anc) noexcept -> bool {
    return ((plan.unit_reach[u_idx * rw + (anc >> 6)] >> (anc & 63u)) & 1ull) != 0ull;
  };
  std::vector<size_t> chain_tail;
  std::vector<uint32_t> chain_sum;
  for (size_t u_idx = 0u; u_idx < U; ++u_idx) {
    auto& u = plan.units[u_idx];
    uint64_t* dst_r = plan.unit_reach.data() + u_idx * rw;
    for (size_t p : u.preds) {
      const uint64_t* src_r = plan.unit_reach.data() + p * rw;
      for (size_t w = 0u; w < rw; ++w) dst_r[w] |= src_r[w];
      dst_r[p >> 6] |= (1ull << (p & 63u));
    }
    if (!unit_needs_sig[u_idx]) continue;
    if (u.delta == 0u || u.delta > 8191u) return plan;
    int32_t best_c = -1;
    bool best_direct = false;
    for (size_t c = 0u; c < chain_tail.size(); ++c) {
      const size_t t = chain_tail[c];
      if (!test_reach(u_idx, t)) continue;
      if (chain_sum[c] + static_cast<uint32_t>(u.delta) > kStaticPipeSobMaxVal) continue;
      const bool is_direct =
          (std::find(u.preds.begin(), u.preds.end(), t) != u.preds.end());
      if (best_c < 0 || (is_direct && !best_direct)) {
        best_c = static_cast<int32_t>(c);
        best_direct = is_direct;
        if (best_direct) break;
      }
    }
    if (best_c < 0) {
      if (chain_tail.size() >= kStaticNumPipeSobs) return plan;
      best_c = static_cast<int32_t>(chain_tail.size());
      chain_tail.push_back(u_idx);
      chain_sum.push_back(u.delta);
      plan.chain_prods.emplace_back();
      plan.chain_prod_units.emplace_back();
    } else {
      chain_tail[static_cast<size_t>(best_c)] = u_idx;
      chain_sum[static_cast<size_t>(best_c)] += u.delta;
    }
    u.chain = static_cast<int16_t>(best_c);
    u.prod_idx = static_cast<uint32_t>(plan.chain_prods[static_cast<size_t>(best_c)].size());
    plan.chain_prods[static_cast<size_t>(best_c)].push_back({u.eff_pred_word, u.delta});
    plan.chain_prod_units[static_cast<size_t>(best_c)].push_back(static_cast<uint32_t>(u_idx));
  }

  plan.op_begin = ep_begin;
  plan.op_end = ep_end;
  plan.num_chains = static_cast<uint32_t>(chain_tail.size());
  plan.op_sob_slot.assign(ep_len, -1);
  for (const auto& u : plan.units) {
    for (size_t rel = u.op_begin; rel < u.op_end; ++rel) {
      plan.op_sob_slot[rel] = u.chain;
    }
  }
  plan.valid = true;
  return plan;
}

inline ArcV2DagPlan plan_arc_v2_dag(const std::vector<StaticPredOpSummary>& ops) {
  ArcV2DagPlan out{};
  const size_t n = ops.size();
  if (n == 0u) return out;

  // Validate contiguous mutex-group invariants upfront (distinct pred_ids, matching engine & delta).
  for (size_t i = 0u; i < n;) {
    if (!ops[i].predicate.is_grouped()) {
      ++i;
      continue;
    }
    size_t j = i + 1u;
    while (j < n && same_mutex_group(ops[i].predicate, ops[j].predicate)) {
      if (ops[j].is_tpc != ops[i].is_tpc || ops[j].signal_delta != ops[i].signal_delta) {
        throw std::invalid_argument(
            "plan_arc_v2_dag: mutex group members must share engine kind and signal_delta");
      }
      for (size_t k = i; k < j; ++k) {
        if (ops[k].predicate.pred_id == ops[j].predicate.pred_id) {
          throw std::invalid_argument(
              "plan_arc_v2_dag: mutex group members must have distinct pred_id");
        }
      }
      ++j;
    }
    i = j;
  }

  // Partition into atomic spans so mutex groups are never bisected across epochs.
  std::vector<size_t> span_ends;
  for (size_t i = 0u; i < n;) {
    size_t j = i + 1u;
    if (ops[i].predicate.is_grouped()) {
      while (j < n && same_mutex_group(ops[i].predicate, ops[j].predicate)) ++j;
    }
    span_ends.push_back(j);
    i = j;
  }

  size_t s_beg = 0u;
  const size_t num_spans = span_ends.size();
  while (s_beg < num_spans) {
    const size_t eb = (s_beg == 0u) ? 0u : span_ends[s_beg - 1u];
    // Fast path: whole remaining segment fits in 1 ARC V2 epoch (common case).
    ArcV2EpochPlan full = try_build_arc_v2_epoch(ops, eb, n);
    if (full.valid) {
      out.epochs.push_back(std::move(full));
      break;
    }
    // Binary search for the largest valid span index in [s_beg, num_spans - 1).
    ArcV2EpochPlan best = try_build_arc_v2_epoch(ops, eb, span_ends[s_beg]);
    if (!best.valid) {
      throw std::invalid_argument(
          "plan_arc_v2_dag: op at index " + std::to_string(eb) +
          " violates Engine ARC V2 epoch invariants (self-overwriting or predicated "
          "predicate-line write, or signal_delta > 8191)");
    }
    size_t lo = s_beg;
    size_t hi = num_spans - 1u;  // we already know num_spans - 1 (== n) failed
    while (lo + 1u < hi) {
      const size_t mid = lo + (hi - lo) / 2u;
      ArcV2EpochPlan cand = try_build_arc_v2_epoch(ops, eb, span_ends[mid]);
      if (cand.valid) {
        best = std::move(cand);
        lo = mid;
      } else {
        hi = mid;
      }
    }
    out.epochs.push_back(std::move(best));
    s_beg = lo + 1u;
  }
  return out;
}

// Compute canonical, deduplicated cross-domain `UnorderedAliasPair`s for a `StaticPredCompute`
// segment directly from `ArcV2DagPlan` using exact inter-epoch barriers and intra-epoch
// `unit_reach` must-happen-before bitsets.
template <typename OpRec>
inline std::vector<UnorderedAliasPair> compute_static_pred_alias_pairs(
    const std::vector<OpRec>& op_recs,
    const ArcV2DagPlan& dag) {
  std::vector<UnorderedAliasPair> out;
  const size_t n = op_recs.size();
  if (n == 0u) return out;
  size_t covered = 0u;
  for (const auto& ep : dag.epochs) {
    if (ep.op_begin != covered || ep.op_end < ep.op_begin || ep.op_end > n ||
        ep.op_to_unit.size() != (ep.op_end - ep.op_begin)) {
      throw std::invalid_argument(
          "compute_static_pred_alias_pairs: dag epochs do not cover op_recs");
    }
    covered = ep.op_end;
  }
  if (covered != n) {
    throw std::invalid_argument(
        "compute_static_pred_alias_pairs: dag size mismatch with op_recs");
  }

  bool any_patched = false;
  for (size_t i = 0u; i < n && !any_patched; ++i) {
    for (const auto& r : op_recs[i].reads) {
      if (r.domain != 0u) { any_patched = true; break; }
    }
    for (const auto& w : op_recs[i].writes) {
      if (w.domain != 0u) { any_patched = true; break; }
    }
  }
  if (!any_patched) return out;

  std::vector<size_t> op_epoch(n, 0u);
  for (size_t ei = 0u; ei < dag.epochs.size(); ++ei) {
    const auto& ep = dag.epochs[ei];
    for (size_t k = ep.op_begin; k < ep.op_end && k < n; ++k) {
      op_epoch[k] = ei;
    }
  }
  auto ordered_or_mutex = [&](size_t j, size_t i) noexcept -> bool {
    const size_t ej = op_epoch[j];
    const size_t ei = op_epoch[i];
    if (ej < ei) return true;
    if (ej > ei) return false;
    const auto& ep = dag.epochs[ei];
    const size_t uj = ep.op_to_unit[j - ep.op_begin];
    const size_t ui = ep.op_to_unit[i - ep.op_begin];
    if (uj == ui) return true;  // Mutually exclusive siblings in the same mutex group.
    return ((ep.unit_reach[ui * ep.reach_words + (uj >> 6)] >> (uj & 63u)) & 1ull) != 0ull;
  };

  auto push_pair = [&](const Interval& a, const Interval& b) {
    if (a.empty() || b.empty() || a.domain == b.domain) return;
    if (b.key() < a.key()) {
      out.push_back(UnorderedAliasPair{b, a});
    } else {
      out.push_back(UnorderedAliasPair{a, b});
    }
  };
  auto push_cross_lists = [&](const std::vector<Interval>& xs,
                              const std::vector<Interval>& ys) {
    for (const auto& x : xs) {
      if (x.empty()) continue;
      for (const auto& y : ys) {
        if (y.empty() || x.domain == y.domain) continue;
        push_pair(x, y);
      }
    }
  };

  std::vector<Interval> unique_pred_lines;
  std::vector<Interval> unique_writes;
  for (size_t i = 0u; i < n; ++i) {
    push_cross_lists(op_recs[i].writes, op_recs[i].reads);
    for (size_t wi = 0u; wi < op_recs[i].writes.size(); ++wi) {
      if (!op_recs[i].writes[wi].empty()) {
        unique_writes.push_back(op_recs[i].writes[wi]);
      }
      for (size_t wj = wi + 1u; wj < op_recs[i].writes.size(); ++wj) {
        push_pair(op_recs[i].writes[wi], op_recs[i].writes[wj]);
      }
    }
    for (size_t j = 0u; j < i; ++j) {
      if (ordered_or_mutex(j, i)) continue;
      push_cross_lists(op_recs[j].writes, op_recs[i].reads);
      push_cross_lists(op_recs[j].writes, op_recs[i].writes);
      push_cross_lists(op_recs[j].reads, op_recs[i].writes);
    }
    if (op_recs[i].predicate.active()) {
      unique_pred_lines.push_back(
          Interval::make(op_recs[i].predicate.line, kPredicateLineBytes));
    }
  }
  if (!unique_pred_lines.empty() && !unique_writes.empty()) {
    auto dedup_ivs = [](std::vector<Interval>& v) {
      std::sort(v.begin(), v.end(),
                [](const Interval& a, const Interval& b) { return a.key() < b.key(); });
      v.erase(std::unique(v.begin(), v.end(),
                          [](const Interval& a, const Interval& b) { return a.key() == b.key(); }),
              v.end());
    };
    dedup_ivs(unique_pred_lines);
    dedup_ivs(unique_writes);
    push_cross_lists(unique_writes, unique_pred_lines);
  }

  dedup_alias_pairs(out);
  return out;
}

}  // namespace gaudirt::detail
