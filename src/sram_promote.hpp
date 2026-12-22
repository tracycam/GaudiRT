// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "runtime_guards.hpp"

namespace gaudirt::detail {

// Half-open [hbm_addr, hbm_addr + bytes) ephemeral HBM candidate live during
// logical Graph op index window [op_begin, op_end).
struct EphemeralCandidate {
  uint64_t hbm_addr = 0;
  size_t bytes = 0;
  uint64_t op_begin = 0;
  uint64_t op_end = std::numeric_limits<uint64_t>::max();
};

struct SramPromoteOperand {
  uint64_t addr = 0;
  uint64_t span_bytes = 0;
  uint64_t traffic_bytes = 0;  // Actual HBM read/write traffic saved if promoted.
  bool is_read = false;
  bool is_write = false;
  // True iff an unconditional write initializes every byte in [addr, addr + span_bytes).
  bool is_dense_init = false;
  bool is_patched = false;
  bool is_predicate_line = false;
};

struct SramPromoteOp {
  uint64_t op_index = 0;
  bool is_comm = false;
  bool is_predicated = false;
  std::vector<SramPromoteOperand> operands;
};

struct SramForbiddenRange {
  uint64_t lo = 0;
  uint64_t hi = 0;  // half-open [lo, hi)
};

struct SramPromotionDecision {
  size_t candidate_idx = 0;
  uint64_t hbm_lo = 0;    // Original candidate [hbm_lo, hbm_hi) for exact rewrite matching
  uint64_t hbm_hi = 0;
  uint64_t sub_base = 0;  // 256B-aligned HBM sub-base (sram_addr + (addr - sub_base))
  uint64_t sub_end = 0;   // 256B-aligned HBM sub-end
  uint64_t sram_addr = 0; // 256B-aligned assigned SRAM base
  uint64_t op_begin = 0;
  uint64_t op_end = 0;
  uint64_t first_op = 0;
  uint64_t last_op = 0;
  uint64_t hbm_bytes_saved = 0;
};

struct SramPromotionPlan {
  std::vector<SramPromotionDecision> promoted;
  uint64_t total_hbm_bytes_saved = 0;
  uint64_t peak_sram_bytes = 0;
};

namespace sram_promote_detail {

inline constexpr uint64_t kSramPromoteAlign = 256ull;

inline uint64_t align_down_256(uint64_t v) noexcept {
  return v & ~(kSramPromoteAlign - 1ull);
}

inline bool align_up_256_checked(uint64_t v, uint64_t& out) noexcept {
  constexpr uint64_t mask = kSramPromoteAlign - 1ull;
  if (v > std::numeric_limits<uint64_t>::max() - mask) return false;
  out = (v + mask) & ~mask;
  return true;
}

inline bool intervals_overlap(uint64_t a_lo, uint64_t a_hi,
                              uint64_t b_lo, uint64_t b_hi) noexcept {
  return a_lo < b_hi && b_lo < a_hi;
}

struct ByteRange {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

// Maintains a sorted, disjoint, coalesced list of half-open byte intervals [lo, hi).
inline void merge_range(std::vector<ByteRange>& ranges, uint64_t lo, uint64_t hi) {
  if (lo >= hi) return;
  ranges.push_back(ByteRange{lo, hi});
  std::sort(ranges.begin(), ranges.end(),
            [](const ByteRange& a, const ByteRange& b) {
              return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
            });
  size_t w = 0u;
  for (size_t i = 0u; i < ranges.size(); ++i) {
    if (w == 0u || ranges[i].lo > ranges[w - 1u].hi) {
      ranges[w++] = ranges[i];
    } else if (ranges[i].hi > ranges[w - 1u].hi) {
      ranges[w - 1u].hi = ranges[i].hi;
    }
  }
  ranges.resize(w);
}

inline bool range_fully_covered(const std::vector<ByteRange>& covered,
                                uint64_t lo, uint64_t hi) noexcept {
  if (lo >= hi) return true;
  for (const auto& r : covered) {
    if (r.hi <= lo) continue;
    if (r.lo > lo) return false;
    return r.hi >= hi;
  }
  return false;
}

inline void subtract_range(std::vector<ByteRange>& pieces, uint64_t sub_lo, uint64_t sub_hi) {
  if (sub_lo >= sub_hi || pieces.empty()) return;
  std::vector<ByteRange> next;
  next.reserve(pieces.size() + 1u);
  for (const auto& p : pieces) {
    if (p.hi <= sub_lo || p.lo >= sub_hi) {
      next.push_back(p);
      continue;
    }
    if (p.lo < sub_lo) next.push_back(ByteRange{p.lo, sub_lo});
    if (p.hi > sub_hi) next.push_back(ByteRange{sub_hi, p.hi});
  }
  pieces = std::move(next);
}

struct SramObstacle {
  uint64_t t_lo = 0;
  uint64_t t_hi = 0;  // inclusive [t_lo, t_hi]
  uint64_t sram_lo = 0;
  uint64_t sram_hi = 0;  // half-open 256B-aligned [sram_lo, sram_hi)
};

}  // namespace sram_promote_detail

// Pure-host graph-level Ephemeral HBM -> 48 MiB SRAM promotion planner.
// Fail-closed: rejects any candidate that fails alignment, touches Comm RDMA,
// touches predicate lines or forbidden ranges, is partially straddled, lacks
// strict write-before-read coverage, or has uncovered reads after op_end.
// Packs validated candidates around all pre-existing op-internal SRAM obstacles
// sorted by descending HBM traffic saved.
inline SramPromotionPlan plan_sram_promotions(
    const std::vector<SramPromoteOp>& ops,
    const std::vector<EphemeralCandidate>& candidates,
    uint64_t sram_base,
    uint64_t sram_size,
    const std::vector<SramForbiddenRange>& forbidden_ranges = {}) {
  using namespace sram_promote_detail;
  SramPromotionPlan plan{};
  if (ops.empty() || candidates.empty() || sram_base == 0ull || sram_size == 0ull) {
    return plan;
  }
  if ((sram_base & (kSramPromoteAlign - 1ull)) != 0ull) {
    return plan;
  }
  if (sram_base > std::numeric_limits<uint64_t>::max() - sram_size) {
    return plan;
  }
  const uint64_t sram_end = sram_base + sram_size;
  const uint64_t sram_alloc_end = align_down_256(sram_end);
  if (sram_alloc_end <= sram_base) return plan;

  // 1. Extract exact 2D time x byte obstacles for all pre-existing SRAM accesses.
  struct SramWriteRec {
    uint64_t op_index = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool may_skip = false;
    bool ever_read = false;
  };
  struct LiveInSramRec {
    uint64_t first_read_op = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
  };
  std::vector<SramWriteRec> sram_writes;
  std::vector<LiveInSramRec> live_in_reads;
  std::vector<SramObstacle> obstacles;
  auto push_sram_obstacle = [&](uint64_t t_lo, uint64_t t_hi, uint64_t raw_lo, uint64_t raw_hi) {
    const uint64_t clo = std::max(raw_lo, sram_base);
    const uint64_t chi = std::min(raw_hi, sram_end);
    if (clo >= chi) return;
    const uint64_t alo = align_down_256(clo);
    uint64_t ahi = 0ull;
    if (!align_up_256_checked(chi, ahi)) ahi = sram_end;
    ahi = std::min(ahi, sram_end);
    if (alo < ahi) {
      obstacles.push_back(SramObstacle{t_lo, t_hi, alo, ahi});
    }
  };

  // Any forbidden range that already overlaps SRAM (e.g. an initially-bound PatchSlot in SRAM)
  // blocks promotion into those SRAM bytes for the entire graph lifetime.
  constexpr uint64_t kMaxOpTime = std::numeric_limits<uint64_t>::max();
  for (const auto& f : forbidden_ranges) {
    if (f.lo < f.hi && intervals_overlap(f.lo, f.hi, sram_base, sram_end)) {
      push_sram_obstacle(0ull, kMaxOpTime, f.lo, f.hi);
    }
  }

  for (const auto& op : ops) {
    if (op.is_comm) continue;
    for (const auto& opr : op.operands) {
      if (opr.is_patched || opr.span_bytes == 0ull || opr.addr == 0ull) continue;
      if (opr.addr > std::numeric_limits<uint64_t>::max() - opr.span_bytes) continue;
      const uint64_t o_lo = opr.addr;
      const uint64_t o_hi = opr.addr + opr.span_bytes;
      if (!intervals_overlap(o_lo, o_hi, sram_base, sram_end)) continue;

      const uint64_t s_lo = std::max(o_lo, sram_base);
      const uint64_t s_hi = std::min(o_hi, sram_end);
      if (opr.is_read) {
        push_sram_obstacle(op.op_index, op.op_index, s_lo, s_hi);
        std::vector<ByteRange> uncovered{ByteRange{s_lo, s_hi}};
        for (size_t wi = sram_writes.size(); wi-- > 0u && !uncovered.empty();) {
          auto& w = sram_writes[wi];
          if (w.op_index >= op.op_index) continue;
          bool any_hit = false;
          for (const auto& u : uncovered) {
            if (intervals_overlap(u.lo, u.hi, w.lo, w.hi)) {
              const uint64_t ov_lo = std::max(u.lo, w.lo);
              const uint64_t ov_hi = std::min(u.hi, w.hi);
              push_sram_obstacle(w.op_index, op.op_index, ov_lo, ov_hi);
              any_hit = true;
            }
          }
          if (any_hit) {
            w.ever_read = true;
            if (!w.may_skip) {
              subtract_range(uncovered, w.lo, w.hi);
            }
          }
        }
        for (const auto& u : uncovered) {
          push_sram_obstacle(0ull, op.op_index, u.lo, u.hi);
          live_in_reads.push_back(LiveInSramRec{op.op_index, u.lo, u.hi});
        }
      }
      if (opr.is_write) {
        push_sram_obstacle(op.op_index, op.op_index, s_lo, s_hi);
        sram_writes.push_back(SramWriteRec{
            op.op_index, s_lo, s_hi, op.is_predicated || !opr.is_dense_init, false});
      }
    }
  }

  // Preserve persistent live-in SRAM slices across graph replays whenever the graph itself
  // never overwrites them with a subsequent unconditional dense SRAM write.
  for (const auto& li : live_in_reads) {
    std::vector<ByteRange> preserved{ByteRange{li.lo, li.hi}};
    for (const auto& w : sram_writes) {
      if (w.op_index > li.first_read_op && !w.may_skip) {
        subtract_range(preserved, w.lo, w.hi);
        if (preserved.empty()) break;
      }
    }
    for (const auto& p : preserved) {
      push_sram_obstacle(0ull, kMaxOpTime, p.lo, p.hi);
    }
  }

  // Preserve live-out SRAM writes (written inside the graph, never consumed by any later op
  // in the graph, and not overwritten by a later dense write) so promotions never clobber them.
  for (size_t wi = 0u; wi < sram_writes.size(); ++wi) {
    const auto& w = sram_writes[wi];
    if (w.ever_read) continue;
    std::vector<ByteRange> live_out{ByteRange{w.lo, w.hi}};
    for (size_t wj = wi + 1u; wj < sram_writes.size() && !live_out.empty(); ++wj) {
      const auto& w2 = sram_writes[wj];
      if (w2.op_index > w.op_index && !w2.may_skip) {
        subtract_range(live_out, w2.lo, w2.hi);
      }
    }
    for (const auto& lo : live_out) {
      push_sram_obstacle(w.op_index, kMaxOpTime, lo.lo, lo.hi);
    }
  }

  // Coalesce overlapping/adjacent time intervals that share the exact same SRAM byte slice.
  if (obstacles.size() > 1u) {
    std::sort(obstacles.begin(), obstacles.end(),
              [](const SramObstacle& a, const SramObstacle& b) {
                if (a.sram_lo != b.sram_lo) return a.sram_lo < b.sram_lo;
                if (a.sram_hi != b.sram_hi) return a.sram_hi < b.sram_hi;
                if (a.t_lo != b.t_lo) return a.t_lo < b.t_lo;
                return a.t_hi < b.t_hi;
              });
    size_t w = 0u;
    for (size_t i = 0u; i < obstacles.size(); ++i) {
      const auto& cur = obstacles[i];
      if (w > 0u &&
          obstacles[w - 1u].sram_lo == cur.sram_lo &&
          obstacles[w - 1u].sram_hi == cur.sram_hi &&
          cur.t_lo <= obstacles[w - 1u].t_hi) {
        obstacles[w - 1u].t_hi = std::max(obstacles[w - 1u].t_hi, cur.t_hi);
      } else {
        obstacles[w++] = cur;
      }
    }
    obstacles.resize(w);
  }

  // Build an index of ops sorted by op_index (ops are already in ascending order in Graph,
  // but checking/using lower_bound handles arbitrary op_index spacing cleanly).
  auto find_first_op_ge = [&](uint64_t target_op) -> size_t {
    auto it = std::lower_bound(
        ops.begin(), ops.end(), target_op,
        [](const SramPromoteOp& op, uint64_t idx) { return op.op_index < idx; });
    return static_cast<size_t>(it - ops.begin());
  };

  // 2. Validate each candidate fail-closed.
  struct ValidCandidate {
    size_t candidate_idx = 0;
    uint64_t hbm_lo = 0;
    uint64_t hbm_hi = 0;
    uint64_t sub_base = 0;
    uint64_t sub_end = 0;
    uint64_t alloc_bytes = 0;
    uint64_t op_begin = 0;
    uint64_t op_end = 0;
    uint64_t first_op = 0;
    uint64_t last_op = 0;
    uint64_t hbm_bytes_saved = 0;
  };
  std::vector<ValidCandidate> valid_cands;
  valid_cands.reserve(candidates.size());

  for (size_t ci = 0u; ci < candidates.size(); ++ci) {
    const auto& cand = candidates[ci];
    if (cand.hbm_addr == 0ull || cand.bytes == 0u || cand.op_begin >= cand.op_end) {
      continue;
    }
    if (cand.hbm_addr > std::numeric_limits<uint64_t>::max() - cand.bytes) {
      continue;
    }
    const uint64_t c_lo = cand.hbm_addr;
    const uint64_t c_hi = cand.hbm_addr + cand.bytes;
    // Must not already touch SRAM or Host PMMU.
    if (intervals_overlap(c_lo, c_hi, sram_base, sram_end)) continue;
    if (range_touches_host_pmmu(c_lo, c_hi - 1ull)) continue;

    bool forbidden = false;
    for (const auto& f : forbidden_ranges) {
      if (f.lo < f.hi && intervals_overlap(c_lo, c_hi, f.lo, f.hi)) {
        forbidden = true;
        break;
      }
    }
    if (forbidden) continue;

    const size_t start_pos = find_first_op_ge(cand.op_begin);
    bool ok = true;
    bool any_read = false;
    bool any_write = false;
    uint64_t min_addr = std::numeric_limits<uint64_t>::max();
    uint64_t max_end = 0ull;
    uint64_t first_op = std::numeric_limits<uint64_t>::max();
    uint64_t last_op = 0ull;
    uint64_t saved_bytes = 0ull;
    std::vector<ByteRange> init_ranges;

    // 2a. Scan ops inside [op_begin, op_end).
    size_t pos = start_pos;
    for (; pos < ops.size() && ops[pos].op_index < cand.op_end; ++pos) {
      const auto& op = ops[pos];
      bool op_touches = false;
      // First pass on this op: check containment, Comm/predicate rejection, and read coverage.
      for (const auto& opr : op.operands) {
        if (opr.is_patched || opr.span_bytes == 0ull || opr.addr == 0ull) continue;
        if (opr.addr > std::numeric_limits<uint64_t>::max() - opr.span_bytes) {
          ok = false;
          break;
        }
        const uint64_t o_lo = opr.addr;
        const uint64_t o_hi = opr.addr + opr.span_bytes;
        if (!intervals_overlap(o_lo, o_hi, c_lo, c_hi)) continue;

        // Hard rejections: NIC RDMA, QMAN predicate line, or partial straddling.
        if (op.is_comm || opr.is_predicate_line || o_lo < c_lo || o_hi > c_hi) {
          ok = false;
          break;
        }

        op_touches = true;
        if (opr.is_read) {
          if (!range_fully_covered(init_ranges, o_lo, o_hi)) {
            ok = false;
            break;
          }
          any_read = true;
        }
        if (opr.is_write) {
          any_write = true;
        }
        if (o_lo < min_addr) min_addr = o_lo;
        if (o_hi > max_end) max_end = o_hi;
        if (opr.traffic_bytes <= std::numeric_limits<uint64_t>::max() - saved_bytes) {
          saved_bytes += opr.traffic_bytes;
        } else {
          saved_bytes = std::numeric_limits<uint64_t>::max();
        }
      }
      if (!ok) break;
      if (!op_touches) continue;

      if (op.op_index < first_op) first_op = op.op_index;
      if (op.op_index > last_op) last_op = op.op_index;

      // Second pass on this op: apply unconditional dense writes to init_ranges AFTER all reads.
      if (!op.is_predicated) {
        for (const auto& opr : op.operands) {
          if (opr.is_patched || opr.span_bytes == 0ull || opr.addr == 0ull) continue;
          const uint64_t o_lo = opr.addr;
          const uint64_t o_hi = opr.addr + opr.span_bytes;
          if (!intervals_overlap(o_lo, o_hi, c_lo, c_hi)) continue;
          if (opr.is_write && opr.is_dense_init) {
            merge_range(init_ranges, o_lo, o_hi);
          }
        }
      }
    }

    if (!ok || !any_read || !any_write || min_addr >= max_end) continue;

    const uint64_t sub_base = align_down_256(min_addr);
    uint64_t sub_end = 0ull;
    if (!align_up_256_checked(max_end, sub_end) || sub_end <= sub_base) continue;
    const uint64_t alloc_bytes = sub_end - sub_base;
    if (alloc_bytes > (sram_alloc_end - sram_base)) continue;

    // 2b. Verify dead-after-op_end: no op at t >= op_end may read any byte in [min_addr, max_end)
    //     that was not first overwritten unconditionally after op_end.
    std::vector<ByteRange> killed_after;
    for (size_t p2 = pos; p2 < ops.size() && ok; ++p2) {
      const auto& op = ops[p2];
      // Check reads first.
      for (const auto& opr : op.operands) {
        if (opr.is_patched || opr.span_bytes == 0ull || opr.addr == 0ull) continue;
        if (opr.addr > std::numeric_limits<uint64_t>::max() - opr.span_bytes) {
          ok = false;
          break;
        }
        const uint64_t o_lo = opr.addr;
        const uint64_t o_hi = opr.addr + opr.span_bytes;
        if (!intervals_overlap(o_lo, o_hi, min_addr, max_end)) continue;
        if (opr.is_read) {
          const uint64_t r_lo = std::max(o_lo, min_addr);
          const uint64_t r_hi = std::min(o_hi, max_end);
          if (!range_fully_covered(killed_after, r_lo, r_hi)) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) break;
      // Record unconditional dense kills (even from Comm recv if dense).
      if (!op.is_predicated) {
        for (const auto& opr : op.operands) {
          if (opr.is_patched || opr.span_bytes == 0ull || opr.addr == 0ull) continue;
          const uint64_t o_lo = opr.addr;
          const uint64_t o_hi = opr.addr + opr.span_bytes;
          if (!intervals_overlap(o_lo, o_hi, min_addr, max_end)) continue;
          if (opr.is_write && opr.is_dense_init) {
            merge_range(killed_after, std::max(o_lo, min_addr), std::min(o_hi, max_end));
          }
        }
      }
      if (range_fully_covered(killed_after, min_addr, max_end)) {
        break;  // Entire previous generation has been overwritten; safe!
      }
    }
    if (!ok) continue;

    valid_cands.push_back(ValidCandidate{
        ci, c_lo, c_hi, sub_base, sub_end, alloc_bytes, cand.op_begin, cand.op_end,
        first_op, last_op, saved_bytes});
  }

  if (valid_cands.empty()) return plan;

  // 3. Greedy 2D packing sorted by descending HBM bytes saved (deterministic tie-break).
  std::sort(valid_cands.begin(), valid_cands.end(),
            [](const ValidCandidate& a, const ValidCandidate& b) {
              if (a.hbm_bytes_saved != b.hbm_bytes_saved) {
                return a.hbm_bytes_saved > b.hbm_bytes_saved;
              }
              if (a.alloc_bytes != b.alloc_bytes) return a.alloc_bytes < b.alloc_bytes;
              if (a.first_op != b.first_op) return a.first_op < b.first_op;
              return a.candidate_idx < b.candidate_idx;
            });

  std::vector<ByteRange> busy_slices;
  for (const auto& vc : valid_cands) {
    // Guard against duplicate/overlapping ephemeral declarations for the same (HBM, time).
    bool dup_conflict = false;
    for (const auto& p : plan.promoted) {
      if (intervals_overlap(vc.hbm_lo, vc.hbm_hi, p.hbm_lo, p.hbm_hi) &&
          vc.first_op <= p.last_op && p.first_op <= vc.last_op) {
        dup_conflict = true;
        break;
      }
    }
    if (dup_conflict) continue;

    busy_slices.clear();
    for (const auto& obs : obstacles) {
      if (obs.t_lo <= vc.last_op && vc.first_op <= obs.t_hi) {
        busy_slices.push_back(ByteRange{obs.sram_lo, obs.sram_hi});
      }
    }
    std::sort(busy_slices.begin(), busy_slices.end(),
              [](const ByteRange& a, const ByteRange& b) {
                return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
              });

    uint64_t cursor = sram_base;
    bool placed = false;
    for (const auto& b : busy_slices) {
      if (cursor + vc.alloc_bytes <= b.lo) {
        placed = true;
        break;
      }
      if (b.hi > cursor) {
        cursor = b.hi;
      }
      if (cursor + vc.alloc_bytes > sram_alloc_end) {
        break;
      }
    }
    if (!placed && cursor + vc.alloc_bytes <= sram_alloc_end) {
      placed = true;
    }
    if (!placed) continue;

    const uint64_t sram_slot = cursor;
    const uint64_t sram_slot_end = sram_slot + vc.alloc_bytes;
    obstacles.push_back(SramObstacle{vc.first_op, vc.last_op, sram_slot, sram_slot_end});
    plan.promoted.push_back(SramPromotionDecision{
        vc.candidate_idx,
        vc.hbm_lo,
        vc.hbm_hi,
        vc.sub_base,
        vc.sub_end,
        sram_slot,
        vc.op_begin,
        vc.op_end,
        vc.first_op,
        vc.last_op,
        vc.hbm_bytes_saved});
    if (vc.hbm_bytes_saved <= std::numeric_limits<uint64_t>::max() - plan.total_hbm_bytes_saved) {
      plan.total_hbm_bytes_saved += vc.hbm_bytes_saved;
    } else {
      plan.total_hbm_bytes_saved = std::numeric_limits<uint64_t>::max();
    }
    plan.peak_sram_bytes = std::max(plan.peak_sram_bytes, sram_slot_end - sram_base);
  }

  return plan;
}

}  // namespace gaudirt::detail
