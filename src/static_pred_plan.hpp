// SPDX-License-Identifier: Apache-2.0
// Pure-host validation, core-box distribution, and inline QMAN SOB/Fence DAG
// planner for Gaudi2 Static-CQ QMAN hardware predication and TPC CoreRange.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gaudirt/graph.hpp"
#include "gaudirt/types.hpp"
#include "hazard_engine.hpp"
#include "tpc_launch_validate.hpp"

namespace gaudirt::detail {

inline constexpr uint32_t kStaticNumTpcCores = 24u;
inline constexpr uint32_t kStaticNumMmeCores = 2u;
// Exclusive 1-SOB-per-signaling-producer pool inside ComputeDcore0 (all 128 SOBs live
// in a single 2048-SOB monitor group, avoiding ComputeDcore2 SFG firmware interference
// and eliminating all out-of-order comp_pred SOB sharing!).
inline constexpr uint32_t kStaticNumPipeSobs = 128u;
inline constexpr uint16_t kStaticPipeSobMaxVal = 30000u; // stay below 15-bit signed SOB cap (32767)
inline constexpr size_t kStaticProgMaxBytes = 8191u;
// Epilogue headroom per engine: 16B LOAD_AND_EXE restore + 16B MSG_LONG + 8B NOP + pad.
inline constexpr size_t kStaticProgEpilogueReserve = 64u;
// Pack each Static-CQ chunk right up to hardware 8191B cap minus epilogue (exact rollback guards overflow).
inline constexpr size_t kStaticChunkFlushBytes = kStaticProgMaxBytes - kStaticProgEpilogueReserve;
inline constexpr size_t kPredicateLineBytes = 256u;
inline constexpr size_t kPredicateLineMinAlign = 128u;
inline constexpr uint8_t kMinHardwarePredId = 3u;
inline constexpr uint8_t kMaxHardwarePredId = 31u;

// Verified Gaudi2 CFG LBW addresses of LowerQM Static-CQ CP_FENCE3_RDATA_4
// (specs/gaudi2/asic_reg: mmDCORE0_TPC0_QM_CP_FENCE3_RDATA_4 = 0x400A2DC,
//  mmDCORE0_MME_QM_CP_FENCE3_RDATA_4 = 0x40CA2DC, mmDCORE2_MME_QM_CP_FENCE3_RDATA_4 = 0x44CA2DC).
inline constexpr uint64_t tpc_static_fence3_addr(uint32_t core) noexcept {
  return 0x1000007FFC00A2DCULL +
         static_cast<uint64_t>(core / 6u) * 0x200000ULL +
         static_cast<uint64_t>(core % 6u) * 0x10000ULL;
}

inline constexpr uint64_t mme_static_fence3_addr(uint32_t core) noexcept {
  // SCAL_MME_COMPUTE_GROUP cpu_index 0 = DCORE0 master, cpu_index 1 = DCORE2 master.
  return (core == 0u) ? 0x1000007FFC0CA2DCULL : 0x1000007FFC4CA2DCULL;
}

inline void validate_predicate_ref(const PredicateRef& pred, const char* where) {
  if (!pred.active()) {
    if (pred.comp_pred_id != 0u || pred.group_pred_id != 0u || pred.group_comp_pred_id != 0u) {
      throw std::invalid_argument(
          std::string(where) +
          ": unconditional PredicateRef (pred_id=0) must have comp_pred_id=0 and group_pred_id=0");
    }
    return;
  }
  if (pred.pred_id < kMinHardwarePredId || pred.pred_id > kMaxHardwarePredId) {
    throw std::invalid_argument(
        std::string(where) + ": hardware predicate ID " + std::to_string(pred.pred_id) +
        " is invalid (IDs 1..2 are reserved by Gaudi2 SCAL ARC firmware; valid range is [3, 31])");
  }
  if (pred.comp_pred_id != 0u) {
    if (pred.comp_pred_id < kMinHardwarePredId || pred.comp_pred_id > kMaxHardwarePredId) {
      throw std::invalid_argument(
          std::string(where) + ": complement predicate ID " +
          std::to_string(pred.comp_pred_id) + " is invalid (valid range is [3, 31])");
    }
    if (pred.comp_pred_id == pred.pred_id) {
      throw std::invalid_argument(
          std::string(where) + ": complement predicate ID must differ from pred_id");
    }
  }
  if (pred.group_pred_id != 0u) {
    if (pred.group_pred_id < kMinHardwarePredId || pred.group_pred_id > kMaxHardwarePredId) {
      throw std::invalid_argument(
          std::string(where) + ": group predicate ID " +
          std::to_string(pred.group_pred_id) + " is invalid (valid range is [3, 31])");
    }
    if (pred.group_pred_id == pred.pred_id ||
        (pred.comp_pred_id != 0u && pred.group_pred_id == pred.comp_pred_id)) {
      throw std::invalid_argument(
          std::string(where) + ": group_pred_id must differ from pred_id and comp_pred_id");
    }
    if (pred.group_comp_pred_id != 0u) {
      if (pred.group_comp_pred_id < kMinHardwarePredId ||
          pred.group_comp_pred_id > kMaxHardwarePredId) {
        throw std::invalid_argument(
            std::string(where) + ": group complement predicate ID " +
            std::to_string(pred.group_comp_pred_id) + " is invalid (valid range is [3, 31])");
      }
      if (pred.group_comp_pred_id == pred.group_pred_id ||
          pred.group_comp_pred_id == pred.pred_id) {
        throw std::invalid_argument(
            std::string(where) +
            ": group_comp_pred_id must differ from group_pred_id and pred_id");
      }
    }
  } else if (pred.group_comp_pred_id != 0u) {
    throw std::invalid_argument(
        std::string(where) + ": group_comp_pred_id requires non-zero group_pred_id");
  }
  if (!pred.line.is_patched()) {
    if (pred.line.addr == 0ull) {
      throw std::invalid_argument(
          std::string(where) + ": active PredicateRef requires non-null predicate line address");
    }
    if ((pred.line.addr % kPredicateLineMinAlign) != 0ull) {
      throw std::invalid_argument(
          std::string(where) + ": PredicateRef line address must be 128-byte aligned (256B recommended)");
    }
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
// Pure-Host Inline QMAN SOB/Fence DAG Planner for StaticPredCompute Epochs
// -----------------------------------------------------------------------------
struct StaticPredOpSummary {
  bool is_tpc = false;
  uint32_t core_mask = 0;        // TPC: bitmask of participating cores; MME: 0x3
  uint16_t signal_delta = 0;     // Total SOB increment emitted by this op (TPC: popcount; MME: 2*acts)
  PredicateRef predicate{};
  // Direct hazard predecessor indices (j < i) computed from buffer access overlap.
  std::vector<size_t> hazard_preds;
  // Subset of hazard_preds that write this op's predicate.line (must wait unconditionally BEFORE LOAD_AND_EXE).
  std::vector<size_t> pred_line_preds;
};

struct InlineSobWait {
  uint8_t sob_slot = 0;          // 0 .. kStaticNumPipeSobs - 1
  uint16_t target = 0;           // Cumulative SOB value >= target
  bool before_pred_load = false; // True => emit unconditionally (pred=0) BEFORE PACKET_LOAD_AND_EXE
  bool unconditional = false;    // True => emit with pred=0 so skipped bridge ops uphold happens-before
};

struct StaticPredOpSyncPlan {
  uint32_t epoch_id = 0;          // Hard-barrier epoch (separate Scheduler ARC FENCE_WAIT)
  int16_t signal_sob_slot = -1;   // >= 0 iff this op owns dedicated pipe_sob[signal_sob_slot]
  bool emit_comp_signal = false;  // True iff a cross-predicate consumer waits on this producer
  uint8_t comp_pred_id = 0;       // Authoritative complement pred_id when emit_comp_signal==true
  std::vector<InlineSobWait> waits;
};

struct StaticPredEpochSummary {
  size_t op_begin = 0;
  size_t op_end = 0;
  uint32_t num_pipe_sobs_used = 0;
};

struct StaticPredDagPlan {
  std::vector<StaticPredOpSyncPlan> ops;
  std::vector<StaticPredEpochSummary> epochs;
};

inline bool static_ops_same_single_tpc_core(const StaticPredOpSummary& a,
                                            const StaticPredOpSummary& b) noexcept {
  if (!a.is_tpc || !b.is_tpc) return false;
  if (a.predicate.active() || b.predicate.active()) return false;
  if (a.core_mask == 0u || a.core_mask != b.core_mask) return false;
  return (a.core_mask & (a.core_mask - 1u)) == 0u;
}

inline StaticPredDagPlan plan_static_pred_inline_dag(
    const std::vector<StaticPredOpSummary>& ops) {
  StaticPredDagPlan out{};
  const size_t n = ops.size();
  out.ops.resize(n);
  if (n == 0u) return out;

  // Assign hard-barrier epochs and dedicated 1-SOB-per-producer inline edges with
  // mathematically airtight deadlock-freedom and zero out-of-order comp_pred interference:
  //   - Every signaling producer j in an epoch owns its OWN exclusive pipe_sob[slot]
  //     (never shared with any other producer k != j). Therefore no future skipped op's
  //     comp_pred MSG_LONG can ever prematurely satisfy an earlier producer's consumer!
  //   - Transitive wait pruning: if k (j < k < i) waits on j AND (!k.pred || same_pred(j, k))
  //     AND i waits on k, then k's completion strictly happens-after j under ALL runtime
  //     predicate outcomes, so i's direct data wait on j is redundant (pred_line_preds are
  //     never pruned through predicated ops).
  //   - A predicated producer j emits comp_pred_id ONLY when some non-pruned consumer i
  //     has a different predicate (or is unconditional / pred_line_pred); pure same-pred
  //     producers omit comp_pred_id entirely, saving LBW writes when skipped.
  //   - Any cross-predicate hazard from a producer lacking comp_pred_id, or exhausting
  //     kStaticNumPipeSobs (128) dedicated SOBs, opens a clean hard-barrier epoch.
  // Helper: check whether two ops belong to the same runtime mutex group
  // (identical `(line, group_pred_id)` and identical `pred_line_preds` so no intervening op
  // overwrote the predicate line).
  auto in_same_runtime_group = [&](size_t a, size_t b) noexcept -> bool {
    return same_mutex_group(ops[a].predicate, ops[b].predicate) &&
           ops[a].pred_line_preds == ops[b].pred_line_preds;
  };

  // Discover all global runtime mutex groups across [0, n) and validate invariants globally.
  // A shared group SOB and group_comp_pred_id completion identity (`sum_m [pred_m] + [group_comp] == 1`)
  // holds ONLY when:
  //   (1) ALL members of the runtime mutex group reside in the SAME epoch, AND
  //   (2) NO consumer of any member precedes the group's final member `last` (which emits
  //       `group_comp_pred_id` and completes the final member's signal on the shared SOB).
  // Any group that cannot satisfy (1) and (2) cleanly degrades to individual op predicates
  // `(line, pred_id, comp_pred_id)` (stripping `group_pred_id`/`group_comp_pred_id`), so
  // consumers without an individual complement fall back to a hard-barrier epoch split with
  // mathematically guaranteed deadlock freedom.
  std::vector<int32_t> global_op_group(n, -1);
  std::vector<std::vector<size_t>> global_groups;
  for (size_t i = 0u; i < n; ++i) {
    if (!ops[i].predicate.is_grouped()) continue;
    int32_t found = -1;
    for (size_t g = 0u; g < global_groups.size(); ++g) {
      if (in_same_runtime_group(global_groups[g][0], i)) {
        found = static_cast<int32_t>(g);
        break;
      }
    }
    if (found < 0) {
      found = static_cast<int32_t>(global_groups.size());
      global_groups.push_back({i});
    } else {
      const size_t rep = global_groups[static_cast<size_t>(found)][0];
      if (ops[rep].is_tpc != ops[i].is_tpc ||
          ops[rep].signal_delta != ops[i].signal_delta ||
          ops[rep].predicate.group_comp_pred_id != ops[i].predicate.group_comp_pred_id) {
        throw std::invalid_argument(
            "plan_static_pred_inline_dag: mutex group members must share engine kind, "
            "signal_delta, and group_comp_pred_id");
      }
      for (size_t m : global_groups[static_cast<size_t>(found)]) {
        if (ops[m].predicate.pred_id == ops[i].predicate.pred_id) {
          throw std::invalid_argument(
              "plan_static_pred_inline_dag: mutex group members must have distinct pred_id");
        }
      }
      global_groups[static_cast<size_t>(found)].push_back(i);
    }
    global_op_group[i] = found;
  }

  std::vector<uint8_t> group_degraded(global_groups.size(), 0u);
  for (size_t c = 0u; c < n; ++c) {
    auto check_early_consumer = [&](size_t j) {
      const int32_t g = global_op_group[j];
      if (g < 0 || group_degraded[static_cast<size_t>(g)] != 0u) return;
      const size_t g_last = global_groups[static_cast<size_t>(g)].back();
      // Consumer c <= g_last (either interleaved before final member or intra-group hazard)
      // cannot safely wait on the group's shared SOB whose comp signal is issued at g_last.
      if (c <= g_last) {
        group_degraded[static_cast<size_t>(g)] = 1u;
      }
    };
    for (size_t j : ops[c].hazard_preds) check_early_consumer(j);
    for (size_t j : ops[c].pred_line_preds) check_early_consumer(j);
  }

  auto op_is_active_grouped = [&](size_t idx) noexcept -> bool {
    const int32_t g = global_op_group[idx];
    return g >= 0 && group_degraded[static_cast<size_t>(g)] == 0u;
  };
  auto eff_pred_of = [&](size_t idx) noexcept -> PredicateRef {
    const PredicateRef& p = ops[idx].predicate;
    if (op_is_active_grouped(idx)) return p.effective();
    return PredicateRef(p.line, p.pred_id, p.comp_pred_id);
  };
  auto same_eff_pred_ops = [&](size_t a, size_t b) noexcept -> bool {
    const PredicateRef pa = eff_pred_of(a);
    const PredicateRef pb = eff_pred_of(b);
    if (!same_predicate_ref(pa, pb)) return false;
    if (!pa.active()) return true;
    return ops[a].pred_line_preds == ops[b].pred_line_preds;
  };

  uint32_t epoch_id = 0u;

  auto finalize_epoch_range = [&](size_t eb, size_t ee) {
    const size_t len = ee - eb;
    for (int pass = 0; pass < 2; ++pass) {
      const bool allow_tail_coalesce = (pass == 0);
      for (size_t i = eb; i < ee; ++i) {
        out.ops[i] = StaticPredOpSyncPlan{};
      }

    // 0. Collect active (non-degraded, guaranteed unsplit) mutex groups within [eb, ee).
    std::vector<int32_t> op_group(len, -1);
    std::vector<std::vector<size_t>> group_members;
    std::vector<int32_t> global_to_local(global_groups.size(), -1);
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      if (!op_is_active_grouped(i)) continue;
      const size_t gg = static_cast<size_t>(global_op_group[i]);
      if (global_to_local[gg] < 0) {
        global_to_local[gg] = static_cast<int32_t>(group_members.size());
        group_members.push_back({i});
      } else {
        group_members[static_cast<size_t>(global_to_local[gg])].push_back(i);
      }
      op_group[vi] = global_to_local[gg];
    }

    // 1. Compute safe cross-predicate bridge eligibility & exact Hasse happens-before reachability
    //    within [eb, ee):
    //    - An op i is bridge-eligible iff its effective predicate is unconditional or has a
    //      complement AND every hazard predecessor in [eb, ee) is bridge-eligible.
    //    - Active unsplit grouped ops act under their disjunction `effective()` predicate
    //      `(line, group_pred_id, group_comp_pred_id)`; degraded groups act under individual
    //      `(line, pred_id, comp_pred_id)`.
    std::vector<uint8_t> can_bridge(len, 0u);
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      const PredicateRef eff_i = eff_pred_of(i);
      bool ok = !eff_i.active() || eff_i.has_complement();
      if (ok) {
        for (size_t j : ops[i].hazard_preds) {
          if (j < eb) continue;
          if (static_ops_same_single_tpc_core(ops[j], ops[i])) continue;
          if (!can_bridge[j - eb]) {
            ok = false;
            break;
          }
        }
      }
      can_bridge[vi] = ok ? 1u : 0u;
    }

    const size_t reach_words = (len + 63u) / 64u;
    std::vector<uint64_t> reach_pred(len * reach_words, 0ull);
    auto has_reach = [&](size_t u, size_t v) noexcept -> bool {
      return ((reach_pred[v * reach_words + (u >> 6)] >> (u & 63u)) & 1ull) != 0ull;
    };
    // Build effective hazard predecessors with same-predicate tail coalescing:
    // If cross-predicate consumer `i` depends on predicated producer `j`, and a later non-grouped
    // op `k` (j < k < i) with the SAME effective predicate strictly happens-after `j` AND shares
    // engine cores with `i` (so `k` precedes `i` on the same core Static-CQ FIFO with zero loss of
    // concurrency), redirect `(j -> i)` to `(k -> i)`. This avoids redundant `comp_pred` LBW writes
    // and duplicate unconditional SOB waits on inner same-predicate stages.
    std::vector<std::vector<size_t>> eff_hazard_preds(len);
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      eff_hazard_preds[vi].reserve(ops[i].hazard_preds.size());
      for (size_t j : ops[i].hazard_preds) {
        if (j < eb) continue;
        size_t eff_j = j;
        const size_t uj = j - eb;
        if (allow_tail_coalesce &&
            ops[j].predicate.active() &&
            !same_eff_pred_ops(j, i) &&
            can_bridge[uj] != 0u &&
            std::find(ops[i].pred_line_preds.begin(), ops[i].pred_line_preds.end(), j) ==
                ops[i].pred_line_preds.end()) {
          for (size_t k = i; --k > j;) {
            const size_t uk = k - eb;
            if (!op_is_active_grouped(k) &&
                ops[k].signal_delta <= kStaticPipeSobMaxVal &&
                same_eff_pred_ops(j, k) &&
                can_bridge[uk] != 0u &&
                has_reach(uj, uk) &&
                ops[k].is_tpc == ops[i].is_tpc &&
                (ops[k].core_mask & ops[i].core_mask) != 0u) {
              eff_j = k;
              break;
            }
          }
        }
        if (std::find(eff_hazard_preds[vi].begin(), eff_hazard_preds[vi].end(), eff_j) ==
            eff_hazard_preds[vi].end()) {
          eff_hazard_preds[vi].push_back(eff_j);
        }
      }

      uint64_t* dst_row = reach_pred.data() + vi * reach_words;
      // An active mutex-group member shares ONE group SOB with all sibling members and
      // `group_comp_pred_id`. Signaling that shared SOB via sibling m' != i (or `group_comp`)
      // does NOT execute member i's waits, so member i MUST NEVER transitively dominate/prune
      // a downstream consumer's direct dependency on any predecessor X of i.
      if (!op_is_active_grouped(i)) {
        for (size_t j : eff_hazard_preds[vi]) {
          const size_t uj = j - eb;
          if (!ops[i].predicate.active() ||
              same_eff_pred_ops(j, i) ||
              (can_bridge[vi] != 0u && can_bridge[uj] != 0u)) {
            dst_row[uj >> 6] |= (1ull << (uj & 63u));
            const uint64_t* src_row = reach_pred.data() + uj * reach_words;
            for (size_t w = 0u; w < reach_words; ++w) {
              dst_row[w] |= src_row[w];
            }
          }
        }
      }
    }

    // 2. Collect minimal non-redundant waits per consumer and mark required producers.
    std::vector<std::vector<size_t>> before_deps(len);
    std::vector<std::vector<size_t>> after_deps(len);
    std::vector<bool> op_needs_signal(len, false);
    std::vector<bool> op_needs_comp(len, false);

    auto add_unique = [](std::vector<size_t>& v, size_t val) {
      if (std::find(v.begin(), v.end(), val) == v.end()) v.push_back(val);
    };

    std::vector<uint64_t> dominated(reach_words, 0ull);
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      // 2a. Unconditional pred_line waits: never pruned through predicated ops, and NEVER
      //     elided by same_single_tpc_core because QMAN PACKET_LOAD_AND_EXE fetches pred_line
      //     from SRAM/HBM asynchronously to the TPC pipeline and requires full SOB completion.
      for (size_t j : ops[i].pred_line_preds) {
        if (j < eb) continue;
        add_unique(before_deps[vi], j);
        op_needs_signal[j - eb] = true;
        if (ops[j].predicate.active()) op_needs_comp[j - eb] = true;
      }
      // 2b. Pruned data-dependency waits (exact Hasse reduction in O(D * words) via bitset union).
      std::fill(dominated.begin(), dominated.end(), 0ull);
      for (size_t k : eff_hazard_preds[vi]) {
        if (k < eb || k >= i) continue;
        const uint64_t* rk = reach_pred.data() + (k - eb) * reach_words;
        for (size_t w = 0u; w < reach_words; ++w) dominated[w] |= rk[w];
      }
      for (size_t j : eff_hazard_preds[vi]) {
        if (j < eb) continue;
        if (static_ops_same_single_tpc_core(ops[j], ops[i])) continue;
        if (std::find(before_deps[vi].begin(), before_deps[vi].end(), j) !=
            before_deps[vi].end()) {
          continue;
        }
        const size_t uj = j - eb;
        if (((dominated[uj >> 6] >> (uj & 63u)) & 1ull) != 0ull) continue;
        add_unique(after_deps[vi], j);
        op_needs_signal[uj] = true;
        if (ops[j].predicate.active() && !same_eff_pred_ops(j, i)) {
          op_needs_comp[uj] = true;
        }
      }
    }

    // 2c. Exact reverse propagation with same-effective-predicate cross-ancestor collapse:
    //     When a bridge op `i` (`op_bridge[vi]`) has a same-effective-predicate predecessor `j`,
    //     `P_eff(i) == 0` implies `P_eff(j) == 0` (`j` never executes!). Therefore wait `(j -> i)`
    //     stays PREDICATED (zero `comp_pred_id` LBW traffic!), and `i` only adds unconditional
    //     waits on `j`'s nearest cross-predicate ancestors `direct_xanc[j]`.
    std::vector<std::vector<size_t>> direct_xanc(len);
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      std::vector<size_t> raw_x;
      for (size_t j : after_deps[vi]) {
        const size_t uj = j - eb;
        if (!ops[i].predicate.active() || !same_eff_pred_ops(j, i)) {
          add_unique(raw_x, j);
        } else {
          for (size_t x : direct_xanc[uj]) add_unique(raw_x, x);
        }
      }
      // Keep only maximal (non-dominated) cross-predicate ancestors.
      for (size_t x : raw_x) {
        bool dom = false;
        for (size_t y : raw_x) {
          if (y > x && has_reach(x - eb, y - eb)) {
            dom = true;
            break;
          }
        }
        if (!dom) direct_xanc[vi].push_back(x);
      }
    }

    std::vector<uint8_t> op_bridge(len, 0u);
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      if (!ops[i].predicate.active() || op_needs_comp[vi]) {
        op_bridge[vi] = 1u;
      }
    }
    std::vector<std::vector<uint8_t>> after_uncond(len);
    for (size_t vi = 0u; vi < len; ++vi) {
      after_uncond[vi].assign(after_deps[vi].size(), 0u);
    }
    auto ensure_uncond_wait = [&](size_t vi, size_t target_op) {
      for (size_t wi = 0u; wi < after_deps[vi].size(); ++wi) {
        if (after_deps[vi][wi] == target_op) {
          after_uncond[vi][wi] = 1u;
          return;
        }
      }
      if (std::find(before_deps[vi].begin(), before_deps[vi].end(), target_op) !=
          before_deps[vi].end()) {
        return;
      }
      after_deps[vi].push_back(target_op);
      after_uncond[vi].push_back(1u);
    };
    auto mark_bridge_group_aware = [&](size_t uj) {
      op_bridge[uj] = 1u;
      const int32_t g = op_group[uj];
      if (g >= 0) {
        for (size_t m : group_members[static_cast<size_t>(g)]) {
          op_bridge[m - eb] = 1u;
          op_needs_comp[m - eb] = true;
        }
      }
    };
    // Propagate any initial group `op_needs_comp` across all members before reverse sweep.
    for (const auto& members : group_members) {
      bool any_c = false;
      for (size_t m : members) {
        if (op_needs_comp[m - eb]) {
          any_c = true;
          break;
        }
      }
      if (any_c) {
        for (size_t m : members) {
          op_needs_comp[m - eb] = true;
          op_bridge[m - eb] = 1u;
        }
      }
    }
    for (size_t i = ee; i-- > eb;) {
      const size_t vi = i - eb;
      if (op_bridge[vi] == 0u) continue;
      const size_t orig_sz = after_deps[vi].size();
      for (size_t wi = 0u; wi < orig_sz; ++wi) {
        const size_t j = after_deps[vi][wi];
        const size_t uj = j - eb;
        const bool same_p = ops[i].predicate.active() && same_eff_pred_ops(j, i);
        if (!same_p) {
          after_uncond[vi][wi] = 1u;
          if (ops[j].predicate.active()) op_needs_comp[uj] = true;
          mark_bridge_group_aware(uj);
        } else {
          for (size_t x : direct_xanc[uj]) {
            const size_t ux = x - eb;
            ensure_uncond_wait(vi, x);
            op_needs_signal[ux] = true;
            if (ops[x].predicate.active()) op_needs_comp[ux] = true;
            mark_bridge_group_aware(ux);
          }
        }
      }
    }
    // If a mutex group emits `group_comp_pred_id` (on its last member `tail`), ensure `tail`
    // unconditionally waits on every unconditional wait of earlier members before signaling.
    for (const auto& members : group_members) {
      bool any_sig = false;
      bool any_comp = false;
      for (size_t m : members) {
        if (op_needs_signal[m - eb]) any_sig = true;
        if (op_needs_comp[m - eb]) any_comp = true;
      }
      if (any_sig) {
        for (size_t m : members) op_needs_signal[m - eb] = true;
      }
      if (any_comp) {
        const size_t tail_v = members.back() - eb;
        for (size_t m : members) {
          op_needs_comp[m - eb] = true;
          const size_t mv = m - eb;
          if (mv == tail_v) continue;
          for (size_t wi = 0u; wi < after_deps[mv].size(); ++wi) {
            if (after_uncond[mv][wi] != 0u) {
              ensure_uncond_wait(tail_v, after_deps[mv][wi]);
            }
          }
        }
      }
    }

    // 3. Assign one exclusive SOB slot per producer (or ONE shared SOB per active mutex group)
    //    in [eb, ee), and deduplicate consumer waits targeting multiple members of the same group.
    std::vector<int16_t> group_sob_slot(group_members.size(), -1);
    uint32_t next_slot = 0u;
    auto add_dedup_wait = [](std::vector<InlineSobWait>& waits, InlineSobWait w) {
      for (auto& ex : waits) {
        if (ex.sob_slot == w.sob_slot && ex.before_pred_load == w.before_pred_load) {
          ex.target = std::max(ex.target, w.target);
          ex.unconditional = ex.unconditional || w.unconditional;
          return;
        }
      }
      waits.push_back(w);
    };
    for (size_t i = eb; i < ee; ++i) {
      const size_t vi = i - eb;
      auto& sp = out.ops[i];
      sp.epoch_id = epoch_id;
      sp.signal_sob_slot = -1;
      sp.emit_comp_signal = false;
      sp.comp_pred_id = 0u;
      sp.waits.clear();

      for (size_t j : before_deps[vi]) {
        const int16_t slot = out.ops[j].signal_sob_slot;
        if (slot >= 0) {
          add_dedup_wait(sp.waits, InlineSobWait{
              static_cast<uint8_t>(slot), ops[j].signal_delta,
              /*before_pred_load=*/true, /*unconditional=*/true});
        }
      }
      for (size_t wi = 0u; wi < after_deps[vi].size(); ++wi) {
        const size_t j = after_deps[vi][wi];
        const int16_t slot = out.ops[j].signal_sob_slot;
        if (slot >= 0) {
          add_dedup_wait(sp.waits, InlineSobWait{
              static_cast<uint8_t>(slot), ops[j].signal_delta,
              /*before_pred_load=*/false, /*unconditional=*/(after_uncond[vi][wi] != 0u)});
        }
      }

      if (op_needs_signal[vi]) {
        const int32_t g = op_group[vi];
        if (g >= 0) {
          if (group_sob_slot[static_cast<size_t>(g)] < 0) {
            group_sob_slot[static_cast<size_t>(g)] = static_cast<int16_t>(next_slot++);
          }
          sp.signal_sob_slot = group_sob_slot[static_cast<size_t>(g)];
          // Only the final member of the active (unsplit) mutex group emits `group_comp_pred_id`.
          sp.emit_comp_signal =
              op_needs_comp[vi] && (i == group_members[static_cast<size_t>(g)].back());
          sp.comp_pred_id = sp.emit_comp_signal ? ops[i].predicate.group_comp_pred_id : 0u;
        } else {
          sp.signal_sob_slot = static_cast<int16_t>(next_slot++);
          sp.emit_comp_signal = op_needs_comp[vi];
          sp.comp_pred_id = sp.emit_comp_signal ? ops[i].predicate.comp_pred_id : 0u;
        }
      }
    }

    if (next_slot > kStaticNumPipeSobs) {
      if (allow_tail_coalesce) {
        // Redirecting (j -> k) added a distinct signaling producer past 128 SOBs;
        // retry this epoch without tail coalescing (guaranteed <= kStaticNumPipeSobs
        // by the epoch partitioner).
        continue;
      }
      throw std::logic_error(
          "plan_static_pred_inline_dag: epoch exceeded kStaticNumPipeSobs (128)");
    }

    out.epochs.push_back(StaticPredEpochSummary{eb, ee, next_slot});
    ++epoch_id;
    return;
    }
  };

  // Partition into epochs while guaranteeing NO active mutex group is EVER split across epochs.
  // If a split would bisect an active group g:
  //   - Pull split_at back to g_first when g_first > epoch_start (keeping all members together), OR
  //   - Degrade g to individual predicates (stripping group_pred_id/group_comp_pred_id) and restart.
  // Termination is guaranteed: each restart strictly degrades >= 1 group (<= global_groups.size()),
  // and each split strictly advances epoch_start (<= n).
  std::vector<std::pair<size_t, size_t>> epoch_ranges;
  while (true) {
    epoch_ranges.clear();
    bool restarted = false;
    size_t epoch_start = 0u;
    uint32_t sim_sobs_used = 0u;
    std::vector<uint8_t> sim_signaled(n, 0u);
    std::vector<uint32_t> seen_stamp(n, 0u);
    uint32_t stamp_counter = 0u;
    std::vector<size_t> new_producers;
    new_producers.reserve(kStaticNumPipeSobs);

    for (size_t i = 0u; i < n;) {
      bool must_split = false;
      uint32_t tmp_sobs_used = sim_sobs_used;
      const uint32_t cur_stamp = ++stamp_counter;
      new_producers.clear();

      auto check_dep = [&](size_t j, bool force_invariant) {
        if (j < epoch_start) return;
        if (!force_invariant && static_ops_same_single_tpc_core(ops[j], ops[i])) return;
        const PredicateRef eff_pj = eff_pred_of(j);
        const bool j_invariant = !eff_pj.active() || eff_pj.has_complement();
        if ((force_invariant || !same_eff_pred_ops(j, i)) && !j_invariant) {
          must_split = true;
          return;
        }
        if (ops[j].signal_delta > kStaticPipeSobMaxVal) {
          must_split = true;
          return;
        }
        // Canonical representative for active mutex group SOB sharing within [epoch_start, i).
        size_t sob_owner = j;
        if (op_is_active_grouped(j)) {
          sob_owner = global_groups[static_cast<size_t>(global_op_group[j])].front();
        }
        if (!sim_signaled[sob_owner] && seen_stamp[sob_owner] != cur_stamp) {
          if (tmp_sobs_used >= kStaticNumPipeSobs) {
            must_split = true;
            return;
          }
          seen_stamp[sob_owner] = cur_stamp;
          new_producers.push_back(sob_owner);
          ++tmp_sobs_used;
        }
      };

      for (size_t j : ops[i].pred_line_preds) {
        check_dep(j, /*force_invariant=*/true);
        if (must_split) break;
      }
      if (!must_split) {
        for (size_t j : ops[i].hazard_preds) {
          check_dep(j, /*force_invariant=*/false);
          if (must_split) break;
        }
      }

      if (must_split) {
        size_t split_at = i;
        bool degraded_any = false;
        bool changed = true;
        while (changed) {
          changed = false;
          for (size_t g = 0u; g < global_groups.size(); ++g) {
            if (group_degraded[g] != 0u) continue;
            const size_t g_first = global_groups[g].front();
            const size_t g_last  = global_groups[g].back();
            if (g_first < split_at && split_at <= g_last) {
              if (g_first > epoch_start) {
                split_at = g_first;
                changed = true;
              } else {
                group_degraded[g] = 1u;
                degraded_any = true;
              }
            }
          }
        }
        if (degraded_any) {
          restarted = true;
          break;
        }
        epoch_ranges.emplace_back(epoch_start, split_at);
        epoch_start = split_at;
        sim_sobs_used = 0u;
        std::fill(sim_signaled.begin() + static_cast<std::ptrdiff_t>(split_at),
                  sim_signaled.end(), 0u);
        i = split_at;
        continue;
      }

      sim_sobs_used = tmp_sobs_used;
      for (size_t j : new_producers) sim_signaled[j] = 1u;
      ++i;
    }

    if (!restarted) {
      epoch_ranges.emplace_back(epoch_start, n);
      break;
    }
  }

  for (const auto& [eb, ee] : epoch_ranges) {
    finalize_epoch_range(eb, ee);
  }
  return out;
}

// Pure-host exact must-happen-before reachability for `StaticPredCompute` alias-pair pruning.
// Returns a row-major bitset (stride `(ops.size() + 63) / 64`) where bit `x` in row `i`
// (`x < i`) is 1 iff, whenever BOTH ops `x` and `i` execute at runtime, `x` is guaranteed
// to complete before `i` begins executing (across hard-barrier epochs, unconditional
// same-single-TPC-core QMAN ordering with eb=true, and actual emitted inline pipe_sob waits,
// without transitively propagating through shared mutex-group SOBs or skipped predicated bridges).
inline std::vector<uint64_t> compute_static_pred_must_before(
    const std::vector<StaticPredOpSummary>& ops,
    const StaticPredDagPlan& dag) {
  const size_t n = ops.size();
  const size_t words = (n + 63u) / 64u;
  std::vector<uint64_t> exec_hb(n * words, 0ull);
  if (n == 0u || dag.ops.size() != n) return exec_hb;

  // `uncond_sig_hb[j]` holds ops guaranteed to have completed (if executed) before `j`
  // signals its pipe_sob under ANY runtime predicate outcome (including `comp_pred`).
  std::vector<uint64_t> uncond_sig_hb(n * words, 0ull);
  auto or_rows = [&](uint64_t* dst, const uint64_t* src) noexcept {
    for (size_t w = 0u; w < words; ++w) dst[w] |= src[w];
  };
  auto set_bit = [](uint64_t* row, size_t idx) noexcept {
    row[idx >> 6] |= (1ull << (idx & 63u));
  };
  auto same_runtime_pred = [&](size_t a, size_t b) noexcept -> bool {
    if (!ops[a].predicate.active() || !ops[b].predicate.active()) return false;
    return same_predicate_ref(ops[a].predicate, ops[b].predicate) &&
           ops[a].pred_line_preds == ops[b].pred_line_preds;
  };

  for (const auto& ep : dag.epochs) {
    if (ep.op_begin >= ep.op_end || ep.op_end > n) continue;
    std::array<uint32_t, kStaticNumPipeSobs> slot_owners{};
    for (size_t k = ep.op_begin; k < ep.op_end; ++k) {
      const int16_t slot = dag.ops[k].signal_sob_slot;
      if (slot >= 0 && static_cast<size_t>(slot) < kStaticNumPipeSobs) {
        slot_owners[static_cast<size_t>(slot)] += 1u;
      }
    }
    for (size_t i = ep.op_begin; i < ep.op_end; ++i) {
      uint64_t* erow = exec_hb.data() + i * words;
      uint64_t* urow = uncond_sig_hb.data() + i * words;
      // 1. All earlier hard-barrier epochs strictly complete before this epoch starts.
      for (size_t x = 0u; x < ep.op_begin; ++x) {
        set_bit(erow, x);
      }
      // 2. Unconditional same-single-TPC-core FIFO ordering (requires eb=true on non-drained ops).
      for (size_t k = ep.op_begin; k < i; ++k) {
        if (static_ops_same_single_tpc_core(ops[k], ops[i])) {
          set_bit(erow, k);
          or_rows(erow, uncond_sig_hb.data() + k * words);
        }
      }
      // 3. Explicit inline pipe_sob waits emitted in `dag.ops[i].waits`.
      for (const auto& w : dag.ops[i].waits) {
        if (w.sob_slot >= kStaticNumPipeSobs) continue;
        const bool exclusive_slot = (slot_owners[w.sob_slot] == 1u);
        for (size_t k = ep.op_begin; k < i; ++k) {
          if (dag.ops[k].signal_sob_slot != static_cast<int16_t>(w.sob_slot)) continue;
          if (w.target < ops[k].signal_delta) continue;
          set_bit(erow, k);
          or_rows(erow, uncond_sig_hb.data() + k * words);
          if (exclusive_slot && same_runtime_pred(k, i)) {
            // Whenever `i` executes, `k` also executed under the identical runtime predicate.
            or_rows(erow, exec_hb.data() + k * words);
          }
          if (w.unconditional || w.before_pred_load) {
            set_bit(urow, k);
            or_rows(urow, uncond_sig_hb.data() + k * words);
          }
        }
      }
      // Shared mutex-group SOBs never propagate predecessor completion transitively because
      // a sibling member (or `group_comp_pred_id`) can signal the shared SOB without running
      // member `i`'s waits.
      const int16_t my_slot = dag.ops[i].signal_sob_slot;
      const bool in_shared_group =
          (my_slot >= 0 && static_cast<size_t>(my_slot) < kStaticNumPipeSobs &&
           slot_owners[static_cast<size_t>(my_slot)] > 1u);
      if (in_shared_group) {
        std::fill(urow, urow + words, 0ull);
      } else if (!ops[i].predicate.active()) {
        std::copy(erow, erow + words, urow);
      } else {
        for (size_t x = 0u; x < ep.op_begin; ++x) set_bit(urow, x);
      }
    }
  }
  return exec_hb;
}

// Compute canonical, deduplicated cross-domain `UnorderedAliasPair`s for a `StaticPredCompute`
// segment directly from `dag` (never Dynamic-WD `HazardEngine::finalize_graph()`).
// Also marks every cross-domain `(write, predicate.line)` pair in the segment unconditionally
// so transitively-ordered writes in another domain can never bypass same-domain `pred_line`
// hazard checks, predicate-register cache invalidation, or mutex-group rewrite detection.
template <typename OpRec>
inline std::vector<UnorderedAliasPair> compute_static_pred_alias_pairs(
    const std::vector<OpRec>& op_recs,
    const std::vector<StaticPredOpSummary>& summaries,
    const StaticPredDagPlan& dag) {
  std::vector<UnorderedAliasPair> out;
  const size_t n = op_recs.size();
  if (summaries.size() != n || dag.ops.size() != n) {
    throw std::invalid_argument(
        "compute_static_pred_alias_pairs: summaries/dag size mismatch");
  }
  if (n == 0u) return out;

  bool any_patched = false;
  for (size_t i = 0u; i < n && !any_patched; ++i) {
    if (op_recs[i].predicate.active() && op_recs[i].predicate.line.is_patched()) {
      any_patched = true;
      break;
    }
    for (const auto& r : op_recs[i].reads) {
      if (r.domain != 0u) { any_patched = true; break; }
    }
    for (const auto& w : op_recs[i].writes) {
      if (w.domain != 0u) { any_patched = true; break; }
    }
  }
  if (!any_patched) return out;

  const size_t words = (n + 63u) / 64u;
  const std::vector<uint64_t> exec_hb = compute_static_pred_must_before(summaries, dag);
  auto must_before = [&](size_t j, size_t i) noexcept -> bool {
    return ((exec_hb[i * words + (j >> 6)] >> (j & 63u)) & 1ull) != 0ull;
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
    // Intra-op cross-domain RW and WW pairs (same invariant as HazardEngine::add_op).
    push_cross_lists(op_recs[i].writes, op_recs[i].reads);
    for (size_t wi = 0u; wi < op_recs[i].writes.size(); ++wi) {
      if (!op_recs[i].writes[wi].empty()) {
        unique_writes.push_back(op_recs[i].writes[wi]);
      }
      for (size_t wj = wi + 1u; wj < op_recs[i].writes.size(); ++wj) {
        push_pair(op_recs[i].writes[wi], op_recs[i].writes[wj]);
      }
    }
    // Cross-op pairs not strictly ordered by Static-CQ's actual happens-before graph.
    for (size_t j = 0u; j < i; ++j) {
      if (must_before(j, i)) continue;
      push_cross_lists(op_recs[j].writes, op_recs[i].reads);
      push_cross_lists(op_recs[j].writes, op_recs[i].writes);
      push_cross_lists(op_recs[j].reads, op_recs[i].writes);
    }
    if (op_recs[i].predicate.active()) {
      unique_pred_lines.push_back(
          Interval::make(op_recs[i].predicate.line, kPredicateLineBytes));
    }
  }
  // Unconditional cross-domain (write, predicate.line) protection (never pruned transitively),
  // deduplicated before taking the Cartesian product to avoid quadratic blow-up on shared lines.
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
