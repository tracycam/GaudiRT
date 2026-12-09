// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "gaudirt/types.hpp"

namespace gaudirt::detail {

enum class EngineKind : uint8_t {
  Mme = 0,
  Tpc = 1,
  Edma = 2,
};

// Exact half-open byte interval [start, start + len) either in concrete uint64 VA
// space (domain == 0) or relative to a PatchSlot base (domain == patch_id, signed
// int64 offset + uint64 byte length). All overlap checks and runtime resolution use
// overflow-free unsigned arithmetic with zero UB at INT64_MIN, INT64_MAX, UINT64_MAX.
struct Interval {
  uint32_t domain = 0;
  uint64_t u_lo = 0;
  int64_t s_lo = 0;
  uint64_t len = 0;

  static Interval make(const AddrRef& ref, size_t bytes) {
    Interval iv{};
    iv.domain = ref.patch_id;
    iv.len = static_cast<uint64_t>(bytes);
    if (ref.patch_id == 0) {
      if (iv.len > 0ull && ref.addr > std::numeric_limits<uint64_t>::max() - iv.len) {
        throw std::invalid_argument(
            "Fixed device address interval overflows 64-bit address space");
      }
      iv.u_lo = ref.addr;
    } else {
      iv.s_lo = ref.patch_offset;
    }
    return iv;
  }

  bool empty() const { return len == 0ull; }

  bool overlaps_same_domain(const Interval& o) const {
    if (domain != o.domain || empty() || o.empty()) return false;
    if (domain == 0) {
      return (u_lo < o.u_lo) ? ((o.u_lo - u_lo) < len)
                             : ((u_lo - o.u_lo) < o.len);
    }
    const uint64_t ua = static_cast<uint64_t>(s_lo);
    const uint64_t ub = static_cast<uint64_t>(o.s_lo);
    return (s_lo < o.s_lo) ? ((ub - ua) < len)
                           : ((ua - ub) < o.len);
  }

  bool exact_same(const Interval& o) const {
    if (domain != o.domain || len != o.len) return false;
    return domain == 0 ? (u_lo == o.u_lo) : (s_lo == o.s_lo);
  }

  // Resolve concrete [out_lo, out_lo + out_len) given current per-patch-slot bases (1-based).
  bool resolve(const std::vector<uint64_t>& patch_bases,
               uint64_t& out_lo, uint64_t& out_len) const {
    if (empty()) return false;
    if (domain == 0) {
      if (u_lo > std::numeric_limits<uint64_t>::max() - len) {
        throw std::invalid_argument(
            "Fixed device address interval overflows 64-bit address space");
      }
      out_lo = u_lo;
      out_len = len;
      return true;
    }
    if (domain >= patch_bases.size() || patch_bases[domain] == 0) {
      throw std::logic_error("Unbound PatchSlot " + std::to_string(domain) +
                             " during alias resolution");
    }
    const uint64_t base = patch_bases[domain];
    uint64_t lo = 0ull;
    if (s_lo < 0) {
      // Exact unsigned magnitude without signed `-s_lo` overflow at INT64_MIN.
      const uint64_t mag = 0ull - static_cast<uint64_t>(s_lo);
      if (mag > base) {
        throw std::invalid_argument("PatchSlot negative offset underflows base address");
      }
      lo = base - mag;
    } else {
      const uint64_t pos = static_cast<uint64_t>(s_lo);
      if (base > std::numeric_limits<uint64_t>::max() - pos) {
        throw std::invalid_argument("PatchSlot positive offset overflows 64-bit address space");
      }
      lo = base + pos;
    }
    if (lo > std::numeric_limits<uint64_t>::max() - len) {
      throw std::invalid_argument("PatchSlot interval overflows 64-bit address space");
    }
    out_lo = lo;
    out_len = len;
    return true;
  }

  auto key() const {
    return std::tuple<uint32_t, uint64_t, int64_t, uint64_t>(domain, u_lo, s_lo, len);
  }
};

struct OpStamp {
  uint16_t tpc = 0;
  uint16_t mme = 0;
  uint16_t edma = 0;

  void merge(const OpStamp& o) {
    tpc = std::max(tpc, o.tpc);
    mme = std::max(mme, o.mme);
    edma = std::max(edma, o.edma);
  }

  bool subsumes(EngineKind eng, uint16_t seq) const {
    if (seq == 0) return true;
    switch (eng) {
      case EngineKind::Mme:  return mme >= seq;
      case EngineKind::Tpc:  return tpc >= seq;
      case EngineKind::Edma: return edma >= seq;
    }
    return false;
  }
};

// Pair of exact access intervals from different address domains (at least one patched,
// at least one write) that are NOT already transitively ordered by Virtual SOB / barrier.
// Validated once whenever bound PatchSlot addresses change (zero cost when unchanged).
struct UnorderedAliasPair {
  Interval a;
  Interval b;
};

struct AccessRec {
  Interval region;
  EngineKind engine = EngineKind::Mme;
  size_t op_idx = 0;     // Index into HazardEngine::ops_
  uint16_t seq = 0;      // 1-based end_seq on `engine`
  OpStamp stamp;         // Direct completion stamp emitted by this op
  bool is_write = false;
};

struct RecordedOp {
  EngineKind engine = EngineKind::Mme;
  uint16_t start_seq = 0;  // 1-based first step on `engine` (carries `wait`)
  uint16_t end_seq = 0;    // 1-based last step on `engine` (completion signal)
  OpStamp wait{};          // Explicit wait stamp attached to start_seq
};

struct CandidateAliasPair {
  size_t earlier_op = 0;
  size_t later_op = 0;
  Interval a;
  Interval b;
};

struct FinalizedGraph {
  std::vector<OpStamp> tpc_waits;
  std::vector<UnorderedAliasPair> alias_pairs;
  size_t shared_tpc_barriers_added = 0;
};

// Deterministic RAW/WAR/WAW interval hazard engine with transitive reduction and
// exact cross-domain unordered alias-pair tracking. Pure host C++20 (zero HW deps).
class HazardEngine {
 public:
  OpStamp transitive_closure(const OpStamp& s) const {
    OpStamp out = s;
    if (s.mme > 0 && s.mme < mme_trans_.size()) out.merge(mme_trans_[s.mme]);
    if (s.tpc > 0 && s.tpc < tpc_trans_.size()) out.merge(tpc_trans_[s.tpc]);
    if (s.edma > 0 && s.edma < edma_trans_.size()) out.merge(edma_trans_[s.edma]);
    return out;
  }

  // Record an op on `engine` covering `num_steps` sequential signals (e.g. MME activations).
  // Returns the minimal transitively-reduced wait stamp to attach to step 0.
  OpStamp add_op(EngineKind engine, uint16_t num_steps,
                 const std::vector<Interval>& reads,
                 const std::vector<Interval>& writes) {
    OpStamp wait = barrier_stamp_;

    // 1. Exact same-domain RAW / WAR / WAW hazards
    for (const auto& r : reads) {
      for (const auto& rec : history_) {
        if (rec.is_write && rec.region.overlaps_same_domain(r)) {
          wait.merge(rec.stamp);
        }
      }
    }
    for (const auto& w : writes) {
      for (const auto& rec : history_) {
        if (rec.region.overlaps_same_domain(w)) {
          wait.merge(rec.stamp);
        }
      }
    }

    // 2. Transitive reduction: drop waits already guaranteed by another wait in `wait`
    const OpStamp full_wait = transitive_closure(wait);
    if (wait.mme > 0) {
      bool covered = (wait.tpc > 0 && tpc_trans_[wait.tpc].mme >= wait.mme) ||
                     (wait.edma > 0 && edma_trans_[wait.edma].mme >= wait.mme);
      if (covered) wait.mme = 0;
    }
    if (wait.tpc > 0) {
      bool covered = (wait.mme > 0 && mme_trans_[wait.mme].tpc >= wait.tpc) ||
                     (wait.edma > 0 && edma_trans_[wait.edma].tpc >= wait.tpc);
      if (covered) wait.tpc = 0;
    }
    if (wait.edma > 0) {
      bool covered = (wait.mme > 0 && mme_trans_[wait.mme].edma >= wait.edma) ||
                     (wait.tpc > 0 && tpc_trans_[wait.tpc].edma >= wait.edma);
      if (covered) wait.edma = 0;
    }

    // 3. Record cross-domain unordered read/write pairs (for runtime alias validation).
    //    Any prior record already subsumed by `full_wait` is strictly ordered before
    //    this op's start. Remaining candidates carry (earlier_op, later_op) so
    //    finalize_graph() can re-filter them against the final wait DAG (including
    //    Pitfall #16 shared-TPC-SOB edges) using exact completion-before-start order.
    const size_t cur_op_idx = ops_.size();
    auto check_cross_domain = [&](const Interval& iv, bool cur_is_write) {
      if (iv.empty()) return;
      for (const auto& rec : history_) {
        if (rec.region.empty()) continue;
        if (!cur_is_write && !rec.is_write) continue;  // Read-Read never conflicts
        if (rec.region.domain == iv.domain) continue;  // Same-domain already handled above
        if (rec.region.domain == 0 && iv.domain == 0) continue;
        if (full_wait.subsumes(rec.engine, rec.seq)) continue;  // Already strictly ordered!
        candidates_.push_back(CandidateAliasPair{rec.op_idx, cur_op_idx, rec.region, iv});
      }
    };
    for (const auto& r : reads) check_cross_domain(r, false);
    for (const auto& w : writes) check_cross_domain(w, true);

    // 3b. Intra-op cross-domain read/write and write/write alias candidates:
    //     An op's write in domain D1 must not overlap a read or another write in a
    //     distinct domain D2 at launch() time (intentional in-place shares one
    //     PatchSlot / domain so Access::ReadWrite and same-domain hazards stay exact).
    //     Recording earlier_op == later_op == cur_op_idx ensures these pairs always
    //     survive finalize_graph()'s completion-before-start filter and share dedup.
    for (size_t wi = 0; wi < writes.size(); ++wi) {
      const auto& w = writes[wi];
      if (w.empty()) continue;
      for (const auto& r : reads) {
        if (r.empty() || r.domain == w.domain) continue;
        candidates_.push_back(CandidateAliasPair{cur_op_idx, cur_op_idx, r, w});
      }
      for (size_t wj = wi + 1u; wj < writes.size(); ++wj) {
        const auto& w2 = writes[wj];
        if (w2.empty() || w2.domain == w.domain) continue;
        candidates_.push_back(CandidateAliasPair{cur_op_idx, cur_op_idx, w, w2});
      }
    }

    // 4. Advance engine counters & transitive closure tables
    uint16_t start_seq = 0;
    uint16_t end_seq = 0;
    OpStamp done{};
    auto advance = [&](std::vector<OpStamp>& trans_vec, uint16_t& field) {
      start_seq = static_cast<uint16_t>(trans_vec.size());
      for (uint16_t s = 0; s < num_steps; ++s) {
        end_seq = static_cast<uint16_t>(trans_vec.size());
        OpStamp t = full_wait;
        switch (engine) {
          case EngineKind::Mme:  t.mme = end_seq; break;
          case EngineKind::Tpc:  t.tpc = end_seq; break;
          case EngineKind::Edma: t.edma = end_seq; break;
        }
        trans_vec.push_back(t);
      }
      field = end_seq;
    };
    switch (engine) {
      case EngineKind::Mme:  advance(mme_trans_, done.mme); break;
      case EngineKind::Tpc:  advance(tpc_trans_, done.tpc); break;
      case EngineKind::Edma: advance(edma_trans_, done.edma); break;
    }
    ops_.push_back(RecordedOp{engine, start_seq, end_seq, wait});

    // 5. Update access history (prune superseded exact-same-region records on write)
    for (const auto& w : writes) {
      history_.erase(
          std::remove_if(history_.begin(), history_.end(),
                         [&](const AccessRec& r) { return r.region.exact_same(w); }),
          history_.end());
      history_.push_back(AccessRec{w, engine, cur_op_idx, end_seq, done, true});
    }
    for (const auto& r : reads) {
      history_.push_back(AccessRec{r, engine, cur_op_idx, end_seq, done, false});
    }

    return wait;
  }

  void barrier() {
    barrier_stamp_.mme = static_cast<uint16_t>(mme_trans_.size() - 1u);
    barrier_stamp_.tpc = static_cast<uint16_t>(tpc_trans_.size() - 1u);
    barrier_stamp_.edma = static_cast<uint16_t>(edma_trans_.size() - 1u);
    history_.clear();
  }

  // Record an unconditional logical non-aliasing contract between two intervals
  // (e.g., multi-op composite L2 operators whose internal ops are serialized by
  // SRAM Virtual SOBs yet whose outputs/states must remain disjoint from inputs
  // even across distinct PatchSlots). Survives SOB ordering and barrier().
  void add_disjoint_requirement(const Interval& a, const Interval& b) {
    if (a.empty() || b.empty()) return;
    if (a.domain == b.domain) {
      if (a.overlaps_same_domain(b)) {
        throw std::invalid_argument(
            "Disjointness violation: overlapping intervals within the same address domain");
      }
      return;
    }
    if (b.key() < a.key()) {
      forced_alias_pairs_.push_back(UnorderedAliasPair{b, a});
    } else {
      forced_alias_pairs_.push_back(UnorderedAliasPair{a, b});
    }
  }

  // Finalize the op DAG into the exact hardware wait schedule + consistent alias pairs:
  //   1. Gaudi2 Pitfall #16: All 24 TPC cores increment ONE shared Virtual SOB (+32/op).
  //      Whenever any op waits on TPC op `k` (`1 <= k < n_tpc`), TPC op `k+1` MUST wait
  //      on `k` unless its start already transitively waits on `k` via explicit waits.
  //   2. Recompute exact start/end transitive closures across ALL recorded ops strictly
  //      from explicit wait edges (never treating adjacent independent TPC submission
  //      order as cross-core completion order; preserving multi-step MME/EDMA start wait
  //      vs end_seq completion).
  //   3. Filter cross-domain alias candidates by exact completion-before-start order:
  //      keep (earlier, later) iff !start_closure[later].subsumes(earlier.engine, earlier.end_seq).
  FinalizedGraph finalize_graph() const {
    FinalizedGraph out{};
    std::vector<RecordedOp> final_ops = ops_;

    // Map 1-based TPC op seq -> index in final_ops.
    std::vector<size_t> tpc_op_idx;
    tpc_op_idx.push_back(0u);  // unused 0 slot
    for (size_t i = 0; i < final_ops.size(); ++i) {
      if (final_ops[i].engine == EngineKind::Tpc) {
        tpc_op_idx.push_back(i);
      }
    }
    const size_t n_tpc = tpc_op_idx.size() - 1u;

    // Step 1: Identify waited TPC op indices and enforce Pitfall #16 barriers.
    if (n_tpc >= 2u) {
      std::vector<uint8_t> waited(n_tpc + 1u, 0u);
      for (const auto& op : final_ops) {
        if (op.wait.tpc > 0u && op.wait.tpc < n_tpc) {
          waited[op.wait.tpc] = 1u;
        }
      }
      for (size_t k = 1u; k < n_tpc; ++k) {
        if (!waited[k]) continue;
        const size_t next_idx = tpc_op_idx[k + 1u];
        const OpStamp fw = transitive_closure(final_ops[next_idx].wait);
        if (fw.tpc < k) {
          final_ops[next_idx].wait.tpc =
              static_cast<uint16_t>(std::max<size_t>(final_ops[next_idx].wait.tpc, k));
          ++out.shared_tpc_barriers_added;
        }
      }
    }

    // Export finalized per-TPC-op waits in program order.
    out.tpc_waits.reserve(n_tpc);
    for (size_t k = 1u; k <= n_tpc; ++k) {
      out.tpc_waits.push_back(final_ops[tpc_op_idx[k]].wait);
    }

    // Step 2: Recompute exact start/end transitive closures across ALL ops strictly
    // from explicit wait edges (zero implicit same-engine completion assumption).
    std::vector<OpStamp> mme_end(mme_trans_.size(), OpStamp{});
    std::vector<OpStamp> tpc_end(tpc_trans_.size(), OpStamp{});
    std::vector<OpStamp> edma_end(edma_trans_.size(), OpStamp{});
    std::vector<OpStamp> op_start(final_ops.size(), OpStamp{});

    for (size_t i = 0; i < final_ops.size(); ++i) {
      const auto& op = final_ops[i];
      OpStamp sc = op.wait;
      if (op.wait.mme > 0u) sc.merge(mme_end[op.wait.mme]);
      if (op.wait.tpc > 0u) sc.merge(tpc_end[op.wait.tpc]);
      if (op.wait.edma > 0u) sc.merge(edma_end[op.wait.edma]);
      op_start[i] = sc;

      for (uint16_t s = op.start_seq; s <= op.end_seq; ++s) {
        OpStamp ec = sc;
        switch (op.engine) {
          case EngineKind::Mme:
            ec.mme = std::max(ec.mme, s);
            mme_end[s] = ec;
            break;
          case EngineKind::Tpc:
            ec.tpc = std::max(ec.tpc, s);
            tpc_end[s] = ec;
            break;
          case EngineKind::Edma:
            ec.edma = std::max(ec.edma, s);
            edma_end[s] = ec;
            break;
        }
      }
    }

    // Step 3: Filter cross-domain alias pairs using exact completion-before-start order,
    // then append unconditional logical disjointness contracts (require_disjoint).
    out.alias_pairs.reserve(candidates_.size() + forced_alias_pairs_.size());
    for (const auto& c : candidates_) {
      const auto& earlier = final_ops[c.earlier_op];
      if (op_start[c.later_op].subsumes(earlier.engine, earlier.end_seq)) {
        continue;  // Earlier completion strictly precedes later start!
      }
      if (c.b.key() < c.a.key()) {
        out.alias_pairs.push_back(UnorderedAliasPair{c.b, c.a});
      } else {
        out.alias_pairs.push_back(UnorderedAliasPair{c.a, c.b});
      }
    }
    for (const auto& fp : forced_alias_pairs_) {
      out.alias_pairs.push_back(fp);
    }

    std::sort(out.alias_pairs.begin(), out.alias_pairs.end(),
              [](const UnorderedAliasPair& x, const UnorderedAliasPair& y) {
                return std::tuple_cat(x.a.key(), x.b.key()) <
                       std::tuple_cat(y.a.key(), y.b.key());
              });
    out.alias_pairs.erase(
        std::unique(out.alias_pairs.begin(), out.alias_pairs.end(),
                    [](const UnorderedAliasPair& x, const UnorderedAliasPair& y) {
                      return x.a.exact_same(y.a) && x.b.exact_same(y.b);
                    }),
        out.alias_pairs.end());
    return out;
  }

  // Return canonical, deduplicated unordered cross-domain alias pairs under the
  // finalized wait graph (including Pitfall #16 shared-TPC-SOB edges).
  std::vector<UnorderedAliasPair> unique_alias_pairs() const {
    return finalize_graph().alias_pairs;
  }
  std::vector<UnorderedAliasPair> unordered_alias_pairs() const {
    return unique_alias_pairs();
  }

  // Validate all unordered cross-domain pairs and forced disjoint contracts against
  // final bound PatchSlot addresses (pure unsigned distance check, zero wraparound UB).
  static void validate_runtime_aliases(
      const std::vector<UnorderedAliasPair>& pairs,
      const std::vector<uint64_t>& patch_bases) {
    for (const auto& p : pairs) {
      uint64_t a_lo = 0, a_len = 0, b_lo = 0, b_len = 0;
      if (!p.a.resolve(patch_bases, a_lo, a_len)) continue;
      if (!p.b.resolve(patch_bases, b_lo, b_len)) continue;
      const bool ov = (a_lo < b_lo) ? ((b_lo - a_lo) < a_len)
                                    : ((a_lo - b_lo) < b_len);
      if (ov) {
        throw std::invalid_argument(
            "Aliasing violation at GraphExec::launch(): overlapping patched/fixed "
            "bounding intervals across distinct address domains (share one PatchSlot "
            "via slot+offset for intentional in-place or interleaved layouts, or "
            "bind disjoint buffers)");
      }
    }
  }

 private:
  std::vector<AccessRec> history_;
  std::vector<RecordedOp> ops_;
  std::vector<OpStamp> mme_trans_{OpStamp{}};
  std::vector<OpStamp> tpc_trans_{OpStamp{}};
  std::vector<OpStamp> edma_trans_{OpStamp{}};
  OpStamp barrier_stamp_{};
  std::vector<CandidateAliasPair> candidates_;
  std::vector<UnorderedAliasPair> forced_alias_pairs_;
};

}  // namespace gaudirt::detail
