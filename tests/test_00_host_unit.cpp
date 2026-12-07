// SPDX-License-Identifier: Apache-2.0
// Pure host unit test (zero Gaudi2 hardware / SDK required):
//   1. Numerical checker regressions (NaN, off-sample Inf, near-zero large error).
//   2. HazardEngine regressions (same slot, distinct slots aliasing, slot vs fixed,
//      hole-preserving intervals, swap without false rejection, barrier ordering,
//      6-tile double-buffered SRAM ping-pong transitive reduction = exact 10 SOBs).

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "hazard_engine.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;
using namespace gaudirt::detail;
using namespace gaudirt::test;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "HOST UNIT FAIL at %s:%d: %s\n", __FILE__,        \
                   __LINE__, #cond);                                         \
      return 1;                                                              \
    }                                                                        \
  } while (0)

int main() {
  // ---------------------------------------------------------------------------
  // 1. Numeric Checker Regressions (P1 #6)
  // ---------------------------------------------------------------------------
  {
    // 1a. NaN with ref = 1.0 MUST fail
    NumericCheckResult r{};
    CHECK(!check_point_close(std::numeric_limits<double>::quiet_NaN(), 1.0,
                             1e-2, 1e-2, r, 0));
    CHECK(!r.ok && r.non_finite_count == 1);

    // 1b. Near-zero ref = 0.0 with got = 123.0 MUST fail
    NumericCheckResult r2{};
    CHECK(!check_point_close(123.0, 0.0, 1e-2, 1e-2, r2, 7));
    CHECK(!r2.ok && r2.max_abs == 123.0 && r2.first_bad_idx == 7);

    // 1c. Off-sample NaN/Inf inside M*N output MUST fail full-buffer scan
    constexpr uint32_t M = 64, N = 64, K = 16;
    std::vector<float> a(M * K, 1.0f), b(N * K, 1.0f), c(M * N, 16.0f);
    auto ok_res = check_gemm_ref(M, N, K, true, a, b, c, 1e-3, 1e-3);
    CHECK(ok_res.ok && ok_res.max_abs == 0.0);

    // Inject NaN at an unsampled coordinate (row 1, col 1 — stride is M/32 = 2!)
    c[1 * N + 1] = std::numeric_limits<float>::quiet_NaN();
    auto nan_res = check_gemm_ref(M, N, K, true, a, b, c, 1e-3, 1e-3);
    CHECK(!nan_res.ok && nan_res.non_finite_count == 1 &&
          nan_res.first_bad_idx == 1 * N + 1);

    // Inject BF16 Inf/NaN
    std::vector<uint16_t> bf(16, f32_to_bf16(1.0f));
    CHECK(check_all_finite_bf16(bf.data(), bf.size()));
    bf[11] = 0x7FC0u;  // BF16 quiet NaN
    size_t bad = 0;
    CHECK(!check_all_finite_bf16(bf.data(), bf.size(), &bad) && bad == 11);
  }

  // ---------------------------------------------------------------------------
  // 2. HazardEngine & Runtime Alias Validation Regressions (P1 #1)
  // ---------------------------------------------------------------------------
  {
    // 2a. Same PatchSlot: MME writes slot1, TPC reads slot1 -> 1 auto wait, 0 alias pairs
    HazardEngine he;
    AddrRef s1(0x100000, /*gid=*/1, /*pid=*/1, 0);
    OpStamp w0 = he.add_op(EngineKind::Mme, 1, {}, {Interval::make(s1, 4096)});
    OpStamp w1 = he.add_op(EngineKind::Tpc, 1, {Interval::make(s1, 4096)}, {});
    CHECK(w0.mme == 0 && w0.tpc == 0);
    CHECK(w1.mme == 1 && w1.tpc == 0);
    CHECK(he.unordered_alias_pairs().empty());
  }

  {
    // 2b. Two distinct PatchSlots bound to SAME address -> 0 compile waits, runtime MUST REJECT
    HazardEngine he;
    AddrRef s1(0, 1, 1, 0);
    AddrRef s2(0, 1, 2, 0);
    he.add_op(EngineKind::Mme, 1, {}, {Interval::make(s1, 4096)});
    OpStamp w1 = he.add_op(EngineKind::Tpc, 1, {Interval::make(s2, 4096)}, {});
    CHECK(w1.mme == 0);
    CHECK(he.unordered_alias_pairs().size() == 1);

    // Disjoint runtime binding -> PASS
    std::vector<uint64_t> bases_ok = {0, 0x100000, 0x200000};
    HazardEngine::validate_runtime_aliases(he.unordered_alias_pairs(), bases_ok);

    // Same runtime address -> MUST THROW
    std::vector<uint64_t> bases_bad = {0, 0x100000, 0x100000};
    bool threw = false;
    try {
      HazardEngine::validate_runtime_aliases(he.unordered_alias_pairs(), bases_bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);

    // Partial overlap -> MUST THROW
    std::vector<uint64_t> bases_part = {0, 0x100000, 0x100800};
    threw = false;
    try {
      HazardEngine::validate_runtime_aliases(he.unordered_alias_pairs(), bases_part);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  {
    // 2c. PatchSlot vs fixed concrete address -> runtime overlap MUST REJECT
    HazardEngine he;
    AddrRef fixed_buf(0x500000);
    AddrRef s1(0, 1, 1, 0);
    he.add_op(EngineKind::Mme, 1, {}, {Interval::make(fixed_buf, 4096)});
    OpStamp w1 = he.add_op(EngineKind::Tpc, 1, {Interval::make(s1, 4096)}, {});
    CHECK(w1.mme == 0);
    CHECK(he.unordered_alias_pairs().size() == 1);

    bool threw = false;
    try {
      HazardEngine::validate_runtime_aliases(he.unordered_alias_pairs(), {0, 0x500000});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  {
    // 2d. Hole preservation: slot1 uses [0, 1024) and [4096, 5120); slot2 uses [1024, 4096)
    //     Binding slot2 to the exact same base as slot1 touches ONLY the hole -> MUST PASS!
    HazardEngine he;
    AddrRef s1(0, 1, 1, 0);
    AddrRef s2(0, 1, 2, 0);
    he.add_op(EngineKind::Mme, 1, {}, {Interval::make(s1, 1024), Interval::make(s1 + 4096, 1024)});
    he.add_op(EngineKind::Tpc, 1, {Interval::make(s2 + 1024, 3072)}, {});
    HazardEngine::validate_runtime_aliases(he.unordered_alias_pairs(), {0, 0x100000, 0x100000});
  }

  {
    // 2e. barrier() orders distinct PatchSlots -> binding to SAME address MUST PASS!
    HazardEngine he;
    AddrRef s1(0, 1, 1, 0);
    AddrRef s2(0, 1, 2, 0);
    he.add_op(EngineKind::Mme, 1, {}, {Interval::make(s1, 4096)});
    he.barrier();
    OpStamp w1 = he.add_op(EngineKind::Tpc, 1, {Interval::make(s2, 4096)}, {});
    CHECK(w1.mme == 1);
    CHECK(he.unordered_alias_pairs().empty());
    HazardEngine::validate_runtime_aliases(he.unordered_alias_pairs(), {0, 0x100000, 0x100000});
  }

  {
    // 2f. 6-tile double-buffered SRAM ping-pong -> exact minimal 10 waits (6 RAW + 4 WAR)
    HazardEngine he;
    const uint64_t slot[2] = {0x10000000ull, 0x10080000ull};
    size_t wait_count = 0;
    for (uint32_t t = 0; t < 6; ++t) {
      uint64_t a = 0x20000000ull + t * 0x40000ull;
      uint64_t b = 0x30000000ull;
      uint64_t y = 0x40000000ull + t * 0x80000ull;
      uint64_t s = slot[t & 1u];
      OpStamp wm = he.add_op(EngineKind::Mme, 1,
                             {Interval::make(a, 0x40000), Interval::make(b, 0x100000)},
                             {Interval::make(s, 0x80000)});
      OpStamp wt = he.add_op(EngineKind::Tpc, 1,
                             {Interval::make(s, 0x80000)},
                             {Interval::make(y, 0x80000)});
      if (wm.tpc) ++wait_count;
      if (wm.mme) ++wait_count;
      if (wt.tpc) ++wait_count;
      if (wt.mme) ++wait_count;
    }
    CHECK(wait_count == 10u);
  }

  std::printf("=== HOST UNIT TESTS PASSED (NumericCheck + HazardEngine) ===\n");
  return 0;
}
