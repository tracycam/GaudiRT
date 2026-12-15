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
#include "tpc_launch_validate.hpp"

namespace gaudirt::detail {

inline constexpr uint32_t kStaticNumTpcCores = 24u;
inline constexpr uint32_t kStaticNumMmeCores = 2u;
inline constexpr uint32_t kStaticNumPipeSobs = 8u;
inline constexpr uint32_t kStaticNumInvariantSobs = 4u;  // slots 0..3: pred==0 or comp_pred!=0
inline constexpr uint32_t kStaticNumSamePredSobs = 4u;   // slots 4..7: dedicated same-(line,pred)
inline constexpr uint16_t kStaticPipeSobMaxVal = 30000u; // stay below 15-bit signed SOB cap (32767)
inline constexpr size_t kStaticProgMaxBytes = 8191u;
// Flush pipelined Static-CQ chunk before 8191B hardware cap (leaves room for largest MME/TPC op + epilogue).
inline constexpr size_t kStaticChunkFlushBytes = 6800u;
inline constexpr size_t kStaticMaxChunksPerEpoch = 8u;
// Epilogue headroom per engine: 16B LOAD_AND_EXE restore + 16B MSG_LONG + 8B NOP + pad.
inline constexpr size_t kStaticProgEpilogueReserve = 64u;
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
    if (pred.comp_pred_id != 0u) {
      throw std::invalid_argument(
          std::string(where) + ": unconditional PredicateRef (pred_id=0) must have comp_pred_id=0");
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
};

struct InlineSobWait {
  uint8_t sob_slot = 0;          // 0 .. kStaticNumPipeSobs - 1
  uint16_t target = 0;           // Cumulative SOB value >= target
};

struct StaticPredOpSyncPlan {
  uint32_t epoch_id = 0;         // Hard-barrier epoch (separate Scheduler ARC FENCE_WAIT)
  int8_t signal_sob_slot = -1;   // >= 0 iff this op signals pipe_sob[signal_sob_slot]
  bool emit_comp_signal = false; // True iff signal_sob_slot >= 0 and predicate uses comp_pred_id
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
  if (a.core_mask == 0u || a.core_mask != b.core_mask) return false;
  return (a.core_mask & (a.core_mask - 1u)) == 0u;
}

inline StaticPredDagPlan plan_static_pred_inline_dag(
    const std::vector<StaticPredOpSummary>& ops) {
  StaticPredDagPlan out{};
  const size_t n = ops.size();
  out.ops.resize(n);
  if (n == 0u) return out;

  // Assign hard-barrier epochs and inline SOB edges with guaranteed deadlock freedom:
  //   - Invariant SOBs [0..3]: carry ops that ALWAYS emit their exact signal_delta
  //     (either unconditional pred_id == 0 OR predicated with comp_pred_id != 0).
  //     Any consumer (any predicate or unconditional) may safely wait on them.
  //   - Dedicated same-pred SOBs [4..7]: each slot is bound exclusively to one
  //     (line, pred_id) without complement; ONLY consumers with the exact same
  //     (line, pred_id) may wait on that slot.
  //   - Any cross-predicate hazard from a producer lacking comp_pred_id (or SOB
  //     overflow / dedicated-slot exhaustion) opens a clean hard-barrier epoch.
  size_t epoch_start = 0u;
  uint32_t epoch_id = 0u;

  auto finalize_epoch_range = [&](size_t eb, size_t ee) {
    // Track per-slot cumulative SOB totals and slot ownership within [eb, ee).
    std::array<uint32_t, kStaticNumPipeSobs> sob_cum{};
    uint32_t next_inv_slot = 0u;
    std::array<bool, kStaticNumSamePredSobs> sp_used{};
    std::array<PredicateRef, kStaticNumSamePredSobs> sp_pred{};
    std::vector<uint16_t> op_sig_target(ee - eb, 0u);
    std::vector<bool> op_needs_signal(ee - eb, false);

    // First identify which ops in [eb, ee) actually have a cross-engine / cross-core
    // hazard consumer in [eb, ee).
    for (size_t i = eb; i < ee; ++i) {
      for (size_t j : ops[i].hazard_preds) {
        if (j < eb) continue;
        if (static_ops_same_single_tpc_core(ops[j], ops[i])) continue;
        op_needs_signal[j - eb] = true;
      }
    }

    auto find_or_alloc_same_pred_slot = [&](const PredicateRef& pr) -> int {
      for (uint32_t k = 0u; k < kStaticNumSamePredSobs; ++k) {
        if (sp_used[k] && same_predicate_ref(sp_pred[k], pr)) {
          return static_cast<int>(kStaticNumInvariantSobs + k);
        }
      }
      for (uint32_t k = 0u; k < kStaticNumSamePredSobs; ++k) {
        if (!sp_used[k]) {
          sp_used[k] = true;
          sp_pred[k] = pr;
          return static_cast<int>(kStaticNumInvariantSobs + k);
        }
      }
      return -1;
    };

    uint32_t max_sob_used = 0u;
    for (size_t i = eb; i < ee; ++i) {
      auto& sp = out.ops[i];
      sp.epoch_id = epoch_id;
      sp.signal_sob_slot = -1;
      sp.emit_comp_signal = false;
      sp.waits.clear();

      // Merge consumer waits per SOB slot (keeping max target per slot).
      std::array<uint16_t, kStaticNumPipeSobs> max_wait{};
      for (size_t j : ops[i].hazard_preds) {
        if (j < eb) continue;
        if (static_ops_same_single_tpc_core(ops[j], ops[i])) continue;
        const int8_t slot = out.ops[j].signal_sob_slot;
        const uint16_t tgt = op_sig_target[j - eb];
        if (slot >= 0 && tgt > max_wait[static_cast<size_t>(slot)]) {
          max_wait[static_cast<size_t>(slot)] = tgt;
        }
      }
      for (uint32_t s = 0u; s < kStaticNumPipeSobs; ++s) {
        if (max_wait[s] > 0u) {
          sp.waits.push_back(InlineSobWait{static_cast<uint8_t>(s), max_wait[s]});
        }
      }

      if (op_needs_signal[i - eb]) {
        int slot = -1;
        bool use_comp = false;
        if (!ops[i].predicate.active() || ops[i].predicate.has_complement()) {
          slot = static_cast<int>(next_inv_slot % kStaticNumInvariantSobs);
          ++next_inv_slot;
          use_comp = ops[i].predicate.has_complement();
        } else {
          slot = find_or_alloc_same_pred_slot(ops[i].predicate);
        }
        sp.signal_sob_slot = static_cast<int8_t>(slot);
        sp.emit_comp_signal = use_comp;
        sob_cum[static_cast<size_t>(slot)] += ops[i].signal_delta;
        op_sig_target[i - eb] = static_cast<uint16_t>(sob_cum[static_cast<size_t>(slot)]);
        max_sob_used = std::max(max_sob_used, static_cast<uint32_t>(slot + 1));
      }
    }

    out.epochs.push_back(StaticPredEpochSummary{eb, ee, max_sob_used});
    ++epoch_id;
  };

  // Partition into epochs greedily whenever an op cannot be inline-fenced inside current epoch.
  std::array<uint32_t, kStaticNumPipeSobs> sim_cum{};
  uint32_t sim_next_inv = 0u;
  std::array<bool, kStaticNumSamePredSobs> sim_sp_used{};
  std::array<PredicateRef, kStaticNumSamePredSobs> sim_sp_pred{};
  std::vector<bool> sim_signaled(n, false);

  auto reset_sim = [&]() {
    sim_cum.fill(0u);
    sim_next_inv = 0u;
    sim_sp_used.fill(false);
    sim_sp_pred.fill(PredicateRef{});
  };

  for (size_t i = 0u; i < n; ++i) {
    bool must_split = false;
    auto tmp_cum = sim_cum;
    uint32_t tmp_next_inv = sim_next_inv;
    auto tmp_sp_used = sim_sp_used;
    auto tmp_sp_pred = sim_sp_pred;
    std::vector<size_t> new_producers;
    for (size_t j : ops[i].hazard_preds) {
      if (j < epoch_start) continue;
      if (static_ops_same_single_tpc_core(ops[j], ops[i])) continue;
      const auto& pj = ops[j].predicate;
      const auto& pi = ops[i].predicate;
      const bool j_invariant = !pj.active() || pj.has_complement();
      if (!j_invariant && !same_predicate_ref(pj, pi)) {
        must_split = true;
        break;
      }
      if (!sim_signaled[j] &&
          std::find(new_producers.begin(), new_producers.end(), j) == new_producers.end()) {
        new_producers.push_back(j);
        if (j_invariant) {
          const uint32_t slot = tmp_next_inv % kStaticNumInvariantSobs;
          ++tmp_next_inv;
          if (tmp_cum[slot] + ops[j].signal_delta > kStaticPipeSobMaxVal) {
            must_split = true;
            break;
          }
          tmp_cum[slot] += ops[j].signal_delta;
        } else {
          int found = -1;
          for (uint32_t k = 0u; k < kStaticNumSamePredSobs; ++k) {
            if (tmp_sp_used[k] && same_predicate_ref(tmp_sp_pred[k], pj)) {
              found = static_cast<int>(k);
              break;
            }
          }
          if (found < 0) {
            for (uint32_t k = 0u; k < kStaticNumSamePredSobs; ++k) {
              if (!tmp_sp_used[k]) {
                tmp_sp_used[k] = true;
                tmp_sp_pred[k] = pj;
                found = static_cast<int>(k);
                break;
              }
            }
            if (found < 0) {
              must_split = true;
              break;
            }
          }
          const uint32_t slot = kStaticNumInvariantSobs + static_cast<uint32_t>(found);
          if (tmp_cum[slot] + ops[j].signal_delta > kStaticPipeSobMaxVal) {
            must_split = true;
            break;
          }
          tmp_cum[slot] += ops[j].signal_delta;
        }
      }
    }

    if (must_split) {
      finalize_epoch_range(epoch_start, i);
      epoch_start = i;
      reset_sim();
    } else {
      sim_cum = tmp_cum;
      sim_next_inv = tmp_next_inv;
      sim_sp_used = tmp_sp_used;
      sim_sp_pred = tmp_sp_pred;
      for (size_t j : new_producers) sim_signaled[j] = true;
    }
  }

  finalize_epoch_range(epoch_start, n);
  return out;
}

}  // namespace gaudirt::detail
