// SPDX-License-Identifier: Apache-2.0
// Pure host unit test (zero Gaudi2 hardware / SDK required):
//   1. Numerical checker regressions (NaN, off-sample Inf, near-zero large error).
//   2. HazardEngine regressions (same slot, distinct slots aliasing, slot vs fixed,
//      hole-preserving intervals, swap without false rejection, barrier ordering,
//      6-tile double-buffered SRAM ping-pong transitive reduction = exact 10 SOBs).

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "hazard_engine.hpp"
#include "numeric_check.hpp"
#include "runtime_guards.hpp"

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

    // 1d. Strict FP32 exact check (used by test_02_tpc_kernel): MUST reject NaN/Inf!
    std::vector<float> ref_f32 = {1.0f, 2.0f, 3.0f};
    std::vector<float> got_ok = {1.0f, 2.0f, 3.0f};
    CHECK(check_exact_f32(got_ok.data(), ref_f32.data(), ref_f32.size()));
    std::vector<float> got_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    CHECK(!check_exact_f32(got_nan.data(), ref_f32.data(), ref_f32.size(), &bad) && bad == 1);
    std::vector<float> got_inf = {1.0f, 2.0f, std::numeric_limits<float>::infinity()};
    CHECK(!check_exact_f32(got_inf.data(), ref_f32.data(), ref_f32.size(), &bad) && bad == 2);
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

  // ---------------------------------------------------------------------------
  // 3. Strong Exception Safety for set_addr() with Multi-Offset PatchSlot
  // ---------------------------------------------------------------------------
  {
    // Exact reviewer repro: same PatchSlot used at offset 0 and offset -4096.
    std::vector<uint8_t> blob(32, 0xCC);
    std::vector<AddrPatchTarget> patches = {
        AddrPatchTarget{/*patch_id=*/1, /*byte_offset=*/0, /*lo=*/0, /*hi=*/4},
        AddrPatchTarget{/*patch_id=*/1, /*byte_offset=*/-4096, /*lo=*/16, /*hi=*/20},
    };
    auto bounds = build_slot_offset_bounds(2, patches);
    CHECK(bounds[1].has_targets && bounds[1].min_offset == -4096 &&
          bounds[1].max_offset == 0);

    // Valid update: base = 8192 -> target 0 = 8192, target 1 = 4096
    apply_addr_patches_atomic(blob, 1, 8192ull, bounds[1], patches);
    uint64_t v0 = 0, v1 = 0;
    std::memcpy(&v0, blob.data() + 0, 8);
    std::memcpy(&v1, blob.data() + 16, 8);
    CHECK(v0 == 8192ull && v1 == 4096ull);

    const std::vector<uint8_t> snapshot = blob;

    // Underflow update: base = 2048 -> MUST throw and leave blob bit-identical!
    bool threw = false;
    try {
      apply_addr_patches_atomic(blob, 1, 2048ull, bounds[1], patches);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(blob == snapshot);

    // Zero effective address: base = 4096 -> 4096 - 4096 == 0 -> MUST throw, blob untouched!
    threw = false;
    try {
      apply_addr_patches_atomic(blob, 1, 4096ull, bounds[1], patches);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(blob == snapshot);

    // Positive overflow: offset +4096 on UINT64_MAX - 1024 -> MUST throw, blob untouched!
    std::vector<AddrPatchTarget> hi_patches = {
        AddrPatchTarget{1, 0, 0, 4},
        AddrPatchTarget{1, 4096, 16, 20},
    };
    auto hi_bounds = build_slot_offset_bounds(2, hi_patches);
    threw = false;
    try {
      apply_addr_patches_atomic(blob, 1, UINT64_MAX - 1024ull, hi_bounds[1], hi_patches);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(blob == snapshot);
  }

  // ---------------------------------------------------------------------------
  // 4. Stream Destructor Drain Failure Quarantine & Queue Slot State Machine
  // ---------------------------------------------------------------------------
  {
    QueueSlotTable<6> table;
    table.acquire(0, "compute0");
    CHECK(table.state(0) == QueueSlotState::Owned);

    auto inflight_graph = std::make_shared<int>(42);
    std::weak_ptr<int> graph_obs = inflight_graph;
    std::vector<std::shared_ptr<int>> quarantined;

    int wait_calls = 0;
    int clean_calls = 0;
    int fault_calls = 0;
    bool drained = finalize_stream_drain(
        /*has_pending_work=*/true, "compute0",
        [&]() {
          ++wait_calls;
          throw std::runtime_error("simulated scal_completion_group_wait timeout");
        },
        [&]() noexcept {
          ++clean_calls;
          inflight_graph.reset();
          table.release_clean(0);
        },
        [&]() noexcept {
          ++fault_calls;
          table.mark_faulted(0);
          quarantined.push_back(std::move(inflight_graph));
        });

    CHECK(!drained);
    CHECK(wait_calls == 1 && clean_calls == 0 && fault_calls == 1);
    CHECK(!graph_obs.expired() && graph_obs.use_count() == 1);  // STILL pinned!
    CHECK(table.state(0) == QueueSlotState::Faulted);

    // Re-acquiring a faulted queue MUST throw fail-fast!
    bool threw_faulted = false;
    try {
      table.acquire(0, "compute0");
    } catch (const std::runtime_error&) {
      threw_faulted = true;
    }
    CHECK(threw_faulted);

    // Contrast: clean drain on slot 1 releases graph and returns slot to Free!
    table.acquire(1, "compute1");
    auto clean_graph = std::make_shared<int>(99);
    std::weak_ptr<int> clean_obs = clean_graph;
    bool ok_drained = finalize_stream_drain(
        /*has_pending_work=*/true, "compute1",
        []() {},
        [&]() noexcept {
          clean_graph.reset();
          table.release_clean(1);
        },
        []() noexcept {});
    CHECK(ok_drained);
    CHECK(clean_obs.expired());
    CHECK(table.state(1) == QueueSlotState::Free);
    table.acquire(1, "compute1");  // Clean re-acquire succeeds!
    table.release_clean(1);
  }

  std::printf("=== HOST UNIT TESTS PASSED (NumericCheck + HazardEngine + RuntimeGuards) ===\n");
  return 0;
}
