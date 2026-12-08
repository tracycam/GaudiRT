// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

// Exact byte interval either in concrete uint64 VA space (domain==0)
// or relative to a PatchSlot base (domain==patch_id, signed offset + byte size).
struct Interval {
  uint32_t domain = 0;
  uint64_t u_lo = 0;
  uint64_t u_hi = 0;
  int64_t s_lo = 0;
  int64_t s_hi = 0;

  static Interval make(const AddrRef& ref, size_t bytes) {
    Interval iv{};
    iv.domain = ref.patch_id;
    if (ref.patch_id == 0) {
      iv.u_lo = ref.addr;
      iv.u_hi = ref.addr + bytes;
    } else {
      iv.s_lo = ref.patch_offset;
      iv.s_hi = ref.patch_offset + static_cast<int64_t>(bytes);
    }
    return iv;
  }

  bool empty() const { return domain == 0 ? (u_lo >= u_hi) : (s_lo >= s_hi); }

  bool overlaps_same_domain(const Interval& o) const {
    if (domain != o.domain || empty() || o.empty()) return false;
    if (domain == 0) return u_lo < o.u_hi && o.u_lo < u_hi;
    return s_lo < o.s_hi && o.s_lo < s_hi;
  }

  bool exact_same(const Interval& o) const {
    if (domain != o.domain) return false;
    return domain == 0 ? (u_lo == o.u_lo && u_hi == o.u_hi)
                       : (s_lo == o.s_lo && s_hi == o.s_hi);
  }

  // Resolve concrete [lo, hi) given current per-patch-slot base addresses (1-based).
  bool resolve(const std::vector<uint64_t>& patch_bases,
               uint64_t& out_lo, uint64_t& out_hi) const {
    if (empty()) return false;
    if (domain == 0) {
      out_lo = u_lo;
      out_hi = u_hi;
      return true;
    }
    if (domain >= patch_bases.size() || patch_bases[domain] == 0) {
      throw std::logic_error("Unbound PatchSlot " + std::to_string(domain) +
                             " during alias resolution");
    }
    const uint64_t base = patch_bases[domain];
    if (s_lo < 0 && static_cast<uint64_t>(-s_lo) > base) {
      throw std::invalid_argument("PatchSlot negative offset underflows base address");
    }
    const uint64_t lo = (s_lo >= 0)
                            ? (base + static_cast<uint64_t>(s_lo))
                            : (base - static_cast<uint64_t>(-s_lo));
    const uint64_t len = static_cast<uint64_t>(s_hi - s_lo);
    if (lo > UINT64_MAX - len) {
      throw std::invalid_argument("PatchSlot interval overflows 64-bit address space");
    }
    out_lo = lo;
    out_hi = lo + len;
    return out_lo < out_hi;
  }

  auto key() const {
    return std::tuple<uint32_t, uint64_t, uint64_t, int64_t, int64_t>(
        domain, u_lo, u_hi, s_lo, s_hi);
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
  uint16_t seq = 0;      // 1-based op index on `engine`
  OpStamp stamp;         // Direct stamp emitted by this op
  bool is_write = false;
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

    // 3. Record cross-domain unordered read/write pairs (for runtime alias validation)
    //    Any prior record already subsumed by `full_wait` is strictly ordered before
    //    this op (e.g. via barrier() or an intervening Virtual SOB chain) and needs no check.
    auto check_cross_domain = [&](const Interval& iv, bool cur_is_write) {
      if (iv.empty()) return;
      for (const auto& rec : history_) {
        if (rec.region.empty()) continue;
        if (!cur_is_write && !rec.is_write) continue;  // Read-Read never conflicts
        if (rec.region.domain == iv.domain) continue;  // Same-domain already handled above
        if (rec.region.domain == 0 && iv.domain == 0) continue;
        if (full_wait.subsumes(rec.engine, rec.seq)) continue;  // Already strictly ordered!
        unordered_pairs_.push_back(UnorderedAliasPair{rec.region, iv});
      }
    };
    for (const auto& r : reads) check_cross_domain(r, false);
    for (const auto& w : writes) check_cross_domain(w, true);

    // 4. Advance engine counters & transitive closure tables
    uint16_t end_seq = 0;
    OpStamp done{};
    auto advance = [&](std::vector<OpStamp>& trans_vec, uint16_t& field) {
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

    // 5. Update access history (prune superseded exact-same-region records on write)
    for (const auto& w : writes) {
      history_.erase(
          std::remove_if(history_.begin(), history_.end(),
                         [&](const AccessRec& r) { return r.region.exact_same(w); }),
          history_.end());
      history_.push_back(AccessRec{w, engine, end_seq, done, true});
    }
    for (const auto& r : reads) {
      history_.push_back(AccessRec{r, engine, end_seq, done, false});
    }

    return wait;
  }

  void barrier() {
    barrier_stamp_.mme = static_cast<uint16_t>(mme_trans_.size() - 1u);
    barrier_stamp_.tpc = static_cast<uint16_t>(tpc_trans_.size() - 1u);
    barrier_stamp_.edma = static_cast<uint16_t>(edma_trans_.size() - 1u);
    history_.clear();
  }

  // Gaudi2 hardware Pitfall #16: All 24 TPC cores increment ONE shared Virtual SOB
  // (+9 from TPC 0 + 23 x +1 from TPC 1..23 = +32/op), unlike MME (2 per-engine SOBs)
  // and EDMA (5 per-engine SOBs). Whenever any op (MME, EDMA, or TPC) waits on TPC
  // op `k` (1-based), TPC op `k+1` MUST NOT start on fast cores before all 24 cores
  // finish op `k`, otherwise fast cores executing op `k+1` push early increments into
  // the shared SOB and forge completion of op `k`.
  //
  // This exact minimal pass strengthens `tpc_waits[k]` (op `k+1`, 0-based) with
  // `wait.tpc = max(wait.tpc, k)` ONLY when `k` is waited on AND op `k+1` does not
  // already transitively wait on `k` (e.g. through an intervening MME/EDMA wait).
  // Independent TPC ops not individually waited on (e.g. pack(Q)+pack(K) before MME)
  // keep full core-level overlap with zero extra barriers.
  size_t enforce_shared_tpc_sob_barriers(
      std::vector<OpStamp>& tpc_waits,
      const std::vector<OpStamp>& mme_waits,
      const std::vector<OpStamp>& edma_waits) const {
    const size_t n_tpc = tpc_waits.size();
    if (n_tpc < 2u) return 0u;
    std::vector<uint8_t> waited(n_tpc + 1u, 0u);
    auto mark = [&](const OpStamp& w) {
      if (w.tpc > 0u && w.tpc < n_tpc) waited[w.tpc] = 1u;
    };
    for (const auto& w : mme_waits) mark(w);
    for (const auto& w : edma_waits) mark(w);
    for (const auto& w : tpc_waits) mark(w);

    size_t added = 0u;
    for (size_t k = 1u; k < n_tpc; ++k) {
      if (!waited[k]) continue;
      const OpStamp fw = transitive_closure(tpc_waits[k]);
      if (fw.tpc < k) {
        tpc_waits[k].tpc = static_cast<uint16_t>(std::max<size_t>(tpc_waits[k].tpc, k));
        ++added;
      }
    }
    return added;
  }

  const std::vector<UnorderedAliasPair>& unordered_alias_pairs() const {
    return unordered_pairs_;
  }

  // Return a canonical, deduplicated copy of unordered cross-domain alias pairs.
  std::vector<UnorderedAliasPair> unique_alias_pairs() const {
    std::vector<UnorderedAliasPair> out;
    out.reserve(unordered_pairs_.size());
    for (const auto& p : unordered_pairs_) {
      if (p.b.key() < p.a.key()) {
        out.push_back(UnorderedAliasPair{p.b, p.a});
      } else {
        out.push_back(p);
      }
    }
    std::sort(out.begin(), out.end(),
              [](const UnorderedAliasPair& x, const UnorderedAliasPair& y) {
                return std::tie(x.a.domain, x.a.u_lo, x.a.u_hi, x.a.s_lo, x.a.s_hi,
                                x.b.domain, x.b.u_lo, x.b.u_hi, x.b.s_lo, x.b.s_hi) <
                       std::tie(y.a.domain, y.a.u_lo, y.a.u_hi, y.a.s_lo, y.a.s_hi,
                                y.b.domain, y.b.u_lo, y.b.u_hi, y.b.s_lo, y.b.s_hi);
              });
    out.erase(std::unique(out.begin(), out.end(),
                          [](const UnorderedAliasPair& x, const UnorderedAliasPair& y) {
                            return x.a.exact_same(y.a) && x.b.exact_same(y.b);
                          }),
              out.end());
    return out;
  }

  // Validate all unordered cross-domain pairs against final bound PatchSlot addresses.
  static void validate_runtime_aliases(
      const std::vector<UnorderedAliasPair>& pairs,
      const std::vector<uint64_t>& patch_bases) {
    for (const auto& p : pairs) {
      uint64_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
      if (!p.a.resolve(patch_bases, a_lo, a_hi)) continue;
      if (!p.b.resolve(patch_bases, b_lo, b_hi)) continue;
      if (a_lo < b_hi && b_lo < a_hi) {
        throw std::invalid_argument(
            "Aliasing violation at GraphExec::launch(): unordered patched/fixed "
            "accesses overlap in memory (share one PatchSlot via slot+offset or "
            "insert barrier() between conflicting ops)");
      }
    }
  }

 private:
  std::vector<AccessRec> history_;
  std::vector<OpStamp> mme_trans_{OpStamp{}};
  std::vector<OpStamp> tpc_trans_{OpStamp{}};
  std::vector<OpStamp> edma_trans_{OpStamp{}};
  OpStamp barrier_stamp_{};
  std::vector<UnorderedAliasPair> unordered_pairs_;
};

}  // namespace gaudirt::detail
