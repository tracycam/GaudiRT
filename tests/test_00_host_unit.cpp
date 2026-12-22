// SPDX-License-Identifier: Apache-2.0
// Pure host unit test (zero Gaudi2 hardware / SDK required):
//   1. Numerical checker regressions (NaN, off-sample Inf, near-zero large error).
//   2. HazardEngine regressions (same slot, distinct slots aliasing, slot vs fixed,
//      hole-preserving intervals, swap without false rejection, barrier ordering,
//      6-tile double-buffered SRAM ping-pong transitive reduction = exact 10 SOBs).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <vector>

#include "comm/comm_inbox_vliw.hpp"
#include "comm/comm_protocol.hpp"
#include "gaudirt/mme_desc.hpp"
#include "hazard_engine.hpp"
#include "hw/mme_regs.hpp"
#include "hw/sync_pool.hpp"
#include "mme_internal.hpp"
#include "numeric_check.hpp"
#include "profiler_math.hpp"
#include "runtime_guards.hpp"
#include "sram_code_pool.hpp"
#include "sram_promote.hpp"
#include "static_pred_plan.hpp"
#include "tpc_elf_parse.hpp"
#include "tpc_launch_validate.hpp"
#include "tpc_tensor_validate.hpp"

namespace {
thread_local bool g_fail_host_allocs = false;
thread_local size_t g_host_alloc_count = 0;
}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  ++g_host_alloc_count;
  if (g_fail_host_allocs) {
    throw std::bad_alloc();
  }
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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

namespace {
struct OomGate {
  bool forbid = false;
  size_t allocs = 0;
};
OomGate g_oom_gate;

template <typename T>
struct OomCountingAlloc {
  using value_type = T;
  OomCountingAlloc() noexcept = default;
  template <typename U>
  OomCountingAlloc(const OomCountingAlloc<U>&) noexcept {}
  T* allocate(size_t n) {
    if (g_oom_gate.forbid) throw std::bad_alloc();
    g_oom_gate.allocs += n;
    return std::allocator<T>{}.allocate(n);
  }
  void deallocate(T* p, size_t n) noexcept {
    std::allocator<T>{}.deallocate(p, n);
  }
  template <typename U>
  bool operator==(const OomCountingAlloc<U>&) const noexcept { return true; }
  template <typename U>
  bool operator!=(const OomCountingAlloc<U>&) const noexcept { return false; }
};
}  // namespace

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
    // 2f. Intra-op cross-domain late-bound aliasing (covers TPC Codegen/AOT, MME, EDMA):
    //     32x128 FP32 broadcast ColVec (512 B) + 2D output (16384 B):
    //       - Two distinct PatchSlots bound to same addr -> REJECT
    //       - PatchSlot input + fixed output bound to overlap -> REJECT
    //       - Disjoint bindings -> PASS
    //       - Two distinct output PatchSlots overlapping -> REJECT
    //       - Same PatchSlot exact in-place (ReadWrite) -> PASS
    {
      auto throws_inv = [](auto&& fn) {
        try {
          fn();
          return false;
        } catch (const std::invalid_argument&) {
          return true;
        }
      };
      constexpr size_t kColBytes = 128u * 4u;
      constexpr size_t kMatBytes = 32u * 128u * 4u;
      // (a) Distinct PatchSlots (p_col vs p_out)
      HazardEngine he1;
      const AddrRef p_col(0, 1, 1, 0);
      const AddrRef p_out(0, 1, 2, 0);
      he1.add_op(EngineKind::Tpc, 1, {Interval::make(p_col, kColBytes)},
                 {Interval::make(p_out, kMatBytes)});
      const auto fg1 = he1.finalize_graph();
      CHECK(fg1.alias_pairs.size() == 1u);
      HazardEngine::validate_runtime_aliases(fg1.alias_pairs, {0ull, 0x100000ull, 0x200000ull});
      CHECK(throws_inv([&] {
        HazardEngine::validate_runtime_aliases(fg1.alias_pairs, {0ull, 0x100000ull, 0x100000ull});
      }));
      CHECK(throws_inv([&] {
        HazardEngine::validate_runtime_aliases(fg1.alias_pairs, {0ull, 0x101000ull, 0x100000ull});
      }));

      // (b) PatchSlot input + fixed concrete output
      HazardEngine he2;
      he2.add_op(EngineKind::Tpc, 1, {Interval::make(p_col, kColBytes)},
                 {Interval::make(AddrRef(0x100000ull), kMatBytes)});
      const auto fg2 = he2.finalize_graph();
      CHECK(fg2.alias_pairs.size() == 1u);
      HazardEngine::validate_runtime_aliases(fg2.alias_pairs, {0ull, 0x100000ull + kMatBytes});
      CHECK(throws_inv([&] {
        HazardEngine::validate_runtime_aliases(fg2.alias_pairs, {0ull, 0x100000ull});
      }));

      // (c) Two distinct output PatchSlots overlapping in same op (WAW)
      HazardEngine he3;
      const AddrRef p_out2(0, 1, 3, 0);
      he3.add_op(EngineKind::Tpc, 1, {},
                 {Interval::make(p_out, kMatBytes), Interval::make(p_out2, 128u)});
      const auto fg3 = he3.finalize_graph();
      CHECK(fg3.alias_pairs.size() == 1u);
      HazardEngine::validate_runtime_aliases(fg3.alias_pairs, {0ull, 0ull, 0x100000ull, 0x200000ull});
      CHECK(throws_inv([&] {
        HazardEngine::validate_runtime_aliases(fg3.alias_pairs, {0ull, 0ull, 0x100000ull, 0x100000ull});
      }));

      // (d) Intentional same-PatchSlot in-place ReadWrite -> 0 intra-op alias pairs, PASS!
      HazardEngine he4;
      he4.add_op(EngineKind::Tpc, 1, {Interval::make(p_out, kMatBytes)},
                 {Interval::make(p_out, kMatBytes)});
      const auto fg4 = he4.finalize_graph();
      CHECK(fg4.alias_pairs.empty());

      // (e) Strided 2D EDMA interleaved layout (256B rows, 2 rows, stride 512B -> 768B span):
      //     Distinct PatchSlots with overlapping bounding spans [base, base+768) vs
      //     [base+256, base+1024) are REJECTED; sharing ONE PatchSlot via slot+256 PASSES!
      {
        constexpr size_t kEdmaSpan = 768u;
        HazardEngine he_two;
        const AddrRef p_src(0, 1, 1, 0), p_dst(0, 1, 2, 0);
        he_two.add_op(EngineKind::Edma, 1, {Interval::make(p_src, kEdmaSpan)},
                      {Interval::make(p_dst, kEdmaSpan)});
        const auto fg_two = he_two.finalize_graph();
        CHECK(fg_two.alias_pairs.size() == 1u);
        CHECK(throws_inv([&] {
          HazardEngine::validate_runtime_aliases(
              fg_two.alias_pairs, {0ull, 0x100000ull, 0x100000ull + 256ull});
        }));

        HazardEngine he_one;
        he_one.add_op(EngineKind::Edma, 1, {Interval::make(p_src, kEdmaSpan)},
                      {Interval::make(p_src + 256ll, kEdmaSpan)});
        const auto fg_one = he_one.finalize_graph();
        CHECK(fg_one.alias_pairs.empty());
      }
    }

    // 2g. 6-tile double-buffered SRAM ping-pong -> exact minimal 10 waits (6 RAW + 4 WAR)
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

  // ---------------------------------------------------------------------------
  // 5. Stage 2 MME Multi-Geometry, SB Reuse, K-Chunking, 3D BMM & RMW Tests
  // ---------------------------------------------------------------------------
  {
    auto decode_regs = [](const Gaudi2MmeDesc& d) {
      gaudirt::hw::MmeDescRegs r{};
      std::memcpy(&r, d.words.data(), sizeof(r));
      return r;
    };

    // 5a. Auto geometry selection: LLM decode -> 4w1h, prefill -> 2w2h, tall-narrow -> 1w4h
    GemmParams p{};
    p.addr_a = AddrRef(0x100000);
    p.addr_b = AddrRef(0x200000);
    p.addr_c = AddrRef(0x300000);
    p.K = 5120;
    p.dtype_in = DType::BF16;
    p.dtype_out = DType::BF16;

    p.M = 16; p.N = 5120;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_4w1h);
    p.M = 128; p.N = 5120;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_4w1h);
    p.M = 176; p.N = 5120; p.dtype_in = DType::FP8_143;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.dtype_in = DType::BF16;
    p.M = 256; p.N = 5120;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 512; p.N = 5120;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 2048; p.N = 5120;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 512; p.N = 512;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    // Single-core vs dual-core Roofline balance (empirically verified on Gaudi2 silicon):
    //   - M=256, N=256: G_2w2h avoids 2x B replication across cores (1.35x faster than G_4w1h)
    //   - M<=128, 256<N<=512, batch=1: G_2w2h splits N across 2 MME cores (1.15x faster than 1-core G_4w1h)
    //   - M<=128, 256<N<=512, batch>=2: G_4w1h activates 50/50 dual-core batch-split (1.24x faster)
    //   - M<=128, N<=256 or N>512, batch=1: G_4w1h retains 4 B-SB port advantage
    p.M = 256; p.N = 256; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 1; p.N = 384; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 16; p.N = 512; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 16; p.N = 512; p.batch = 2;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_4w1h);
    p.M = 16; p.N = 256; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_4w1h);
    p.M = 16; p.N = 1024; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_4w1h);
    p.M = 256; p.N = 512; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_2w2h);
    p.M = 1024; p.N = 128; p.batch = 1;
    CHECK(select_mme_geometry(p) == MmeGeometry::G_1w4h);

    // 5b. Verify exact named hardware fields across all 3 geometries
    p.M = 128; p.N = 1024; p.K = 256; p.geometry = MmeGeometry::G_4w1h;
    auto a_4w = build_gemm_activations(p);
    CHECK(a_4w.size() == 1);
    auto r4 = decode_regs(a_4w[0].mme[0]);
    CHECK(r4.ctrl.eus[0].raw == gaudirt::hw::kEuCtrl4w1hMaster);
    CHECK(r4.ctrl.eus[1].raw == gaudirt::hw::kEuCtrl4w1hSlave);
    CHECK(r4.header.agu_reads_a == 0x01u && r4.header.agu_reads_b == 0x1Eu);
    CHECK(r4.header.hx2 == 0u);
    CHECK(r4.sync_object.ctrl == 0x0001BF7Fu);

    p.M = 512; p.N = 128; p.K = 256; p.geometry = MmeGeometry::G_1w4h;
    auto a_1w = build_gemm_activations(p);
    CHECK(a_1w.size() == 1);
    auto r1 = decode_regs(a_1w[0].mme[0]);
    CHECK(r1.ctrl.eus[0].raw == gaudirt::hw::kEuCtrl1w4hMaster);
    CHECK(r1.ctrl.eus[1].raw == gaudirt::hw::kEuCtrl1w4hSlave);
    CHECK(r1.header.agu_reads_a == 0x1Eu && r1.header.agu_reads_b == 0x01u);
    CHECK(r1.header.hx2 == 1u);

    // 5c. B-SB reuse (tall-M narrow-N): conv.dim[0] > 0, agu_b skips conv0, sb_repeat.b > 0
    p.M = 2048; p.N = 256; p.K = 512; p.geometry = MmeGeometry::G_2w2h;
    auto a_breuse = build_gemm_activations(p);
    CHECK(a_breuse.size() == 1);
    auto rb = decode_regs(a_breuse[0].mme[0]);
    CHECK(rb.conv.kernel_size_minus_1[0] == 3u);  // 4 M-tiles per core
    CHECK(rb.brains.agu_b.loop_mask == gaudirt::hw::kLoopConv0);
    CHECK(rb.sb_repeat.repeat_b_minus_1 == 3u);

    // 5d. K-chunked on-chip EU accumulation (K=5120 BF16 > single SB capacity)
    p.M = 256; p.N = 1024; p.K = 5120; p.geometry = MmeGeometry::G_2w2h;
    p.accumulate = true;
    auto a_kchunk = build_gemm_activations(p);
    CHECK(a_kchunk.size() >= 2u);
    auto rk_first = decode_regs(a_kchunk.front().mme[0]);
    auto rk_last  = decode_regs(a_kchunk.back().mme[0]);
    CHECK(rk_first.header.accum_en == 0u && rk_first.header.store_en0 == 0u);
    CHECK(rk_first.header.roll_accum == 4u);  // 2 * (4 banks - 2 N-steps) = 4 half-banks
    CHECK(rk_first.axi_user_data.raw == 0u);  // RMW only on final storing chunk!
    CHECK(rk_last.header.accum_en == 1u && rk_last.header.store_en0 == 1u);
    CHECK(rk_last.header.roll_accum == 0u);
    CHECK(rk_last.axi_user_data.first ==
          gaudirt::hw::make_reduction_cmd(gaudirt::hw::MmeReductionOp::Add,
                                          gaudirt::hw::MmeReductionRm::RoundNearestEven,
                                          gaudirt::hw::MmeReductionDType::BF16));

    // 5e. FP8_143 output with accumulate=true MUST throw fail-fast (unsupported by HW)
    p.dtype_out = DType::FP8_143;
    bool threw_fp8_rmw = false;
    try {
      (void)build_gemm_activations(p);
    } catch (const std::invalid_argument&) {
      threw_fp8_rmw = true;
    }
    CHECK(threw_fp8_rmw);

    // 5f. Native 3D BMM via OUTER_LOOP (contiguous + broadcast stride_b=0)
    // With total_m_tiles=1, total_n_tiles=1, batch=16: dual-core batch-split gives
    // MME0 even batches [0,2,...,14] and MME1 odd batches [1,3,...,15] (2x speedup!).
    GemmParams bmm{};
    bmm.addr_a = AddrRef(0x100000);
    bmm.addr_b = AddrRef(0x200000);
    bmm.addr_c = AddrRef(0x300000);
    bmm.M = 64; bmm.N = 256; bmm.K = 128;
    bmm.batch = 16; bmm.stride_b = 0;  // broadcast weights
    bmm.geometry = MmeGeometry::G_2w2h;
    auto a_bmm = build_gemm_activations(bmm);
    CHECK(a_bmm.size() == 1);
    auto r_bmm0 = decode_regs(a_bmm[0].mme[0]);
    auto r_bmm1 = decode_regs(a_bmm[0].mme[1]);
    CHECK(r_bmm0.outer_loop.size_minus_1 == 7u);
    CHECK(r_bmm1.outer_loop.size_minus_1 == 7u);
    CHECK(r_bmm0.outer_loop.associated_dims.dim_a == 2u);
    CHECK(r_bmm0.outer_loop.associated_dims.dim_b == gaudirt::hw::kMmeUnusedDim);
    CHECK(r_bmm0.outer_loop.associated_dims.dim_out == 2u);
    CHECK(r_bmm1.outer_loop.associated_dims.dim_a == 2u);
    CHECK(r_bmm1.outer_loop.associated_dims.dim_b == gaudirt::hw::kMmeUnusedDim);
    CHECK(r_bmm1.outer_loop.associated_dims.dim_out == 2u);
    CHECK(r_bmm0.base_addr.a == 0x100000ull);
    CHECK(r_bmm1.base_addr.a == 0x100000ull + 8ull * 64ull * 128ull * 2ull);
    CHECK(r_bmm0.base_addr.b == 0x200000ull);
    CHECK(r_bmm1.base_addr.b == 0x200000ull);  // broadcast B stays unshifted
    CHECK(r_bmm1.base_addr.cout0 == 0x300000ull + 8ull * 64ull * 256ull * 2ull);
    CHECK(r_bmm0.tensor_a.loop_stride[2] == 64u * 128u);
    CHECK(r_bmm1.tensor_cout.loop_stride[2] == 64u * 256u);

    // 5f-2. Dual-core batch-split for odd total_n_tiles (MoE w13 N=1536 = 3x512 G_4w1h)
    {
      GemmParams w13{};
      w13.addr_a = AddrRef(0x1000000);
      w13.addr_b = AddrRef(0x2000000);
      w13.addr_c = AddrRef(0x3000000);
      w13.M = 64; w13.N = 1536; w13.K = 2048;
      w13.dtype_in = DType::FP8_143; w13.dtype_out = DType::FP32;
      w13.batch = 4;
      CHECK(select_mme_geometry(w13) == MmeGeometry::G_4w1h);
      auto acts = build_gemm_activations(w13);
      CHECK(acts.size() == 1u);
      auto r0 = decode_regs(acts[0].mme[0]);
      auto r1 = decode_regs(acts[0].mme[1]);
      // Balanced [3,3] x 2 batches each instead of imbalanced [2,1] x 4 batches!
      CHECK(r0.conv.kernel_size_minus_1[1] == 2u);
      CHECK(r1.conv.kernel_size_minus_1[1] == 2u);
      CHECK(r0.tensor_b.loop_stride[0] == 512u);
      CHECK(r1.tensor_b.loop_stride[0] == 512u);
      CHECK(r0.sb_repeat.repeat_a_minus_1 == 2u);
      CHECK(r1.sb_repeat.repeat_a_minus_1 == 2u);
      CHECK(r0.outer_loop.size_minus_1 == 1u);
      CHECK(r1.outer_loop.size_minus_1 == 1u);
      CHECK(r0.base_addr.a == 0x1000000ull);
      CHECK(r1.base_addr.a == 0x1000000ull + 2ull * 64ull * 2048ull * 1ull);
      CHECK(r1.base_addr.b == 0x2000000ull + 2ull * 2048ull * 1536ull * 1ull);
      CHECK(r1.base_addr.cout0 == 0x3000000ull + 2ull * 64ull * 1536ull * 4ull);
      CHECK(r0.tensor_b.loop_stride[2] == 2048u * 1536u);
      CHECK(r1.tensor_b.loop_stride[2] == 2048u * 1536u);

      // batch=2, trans_b=true => 1 batch per core (outer_loop disabled, stride=0)
      GemmParams w13_b2 = w13;
      w13_b2.batch = 2; w13_b2.trans_b = true;
      auto acts_b2 = build_gemm_activations(w13_b2);
      CHECK(acts_b2.size() == 1u);
      auto rb0 = decode_regs(acts_b2[0].mme[0]);
      auto rb1 = decode_regs(acts_b2[0].mme[1]);
      CHECK(rb0.conv.kernel_size_minus_1[1] == 2u);
      CHECK(rb1.conv.kernel_size_minus_1[1] == 2u);
      CHECK(rb0.outer_loop.size_minus_1 == 0u);
      CHECK(rb1.outer_loop.size_minus_1 == 0u);
      CHECK(rb1.base_addr.b == 0x2000000ull + 2048ull * 1536ull * 1ull);

      // batch=5 => MME0 gets 3 batches (9 tiles), MME1 gets 2 batches (6 tiles) < 10
      GemmParams w13_b5 = w13;
      w13_b5.batch = 5;
      auto acts_b5 = build_gemm_activations(w13_b5);
      CHECK(acts_b5.size() == 1u);
      CHECK(decode_regs(acts_b5[0].mme[0]).outer_loop.size_minus_1 == 2u);
      CHECK(decode_regs(acts_b5[0].mme[1]).outer_loop.size_minus_1 == 1u);
      CHECK(decode_regs(acts_b5[0].mme[0]).conv.kernel_size_minus_1[1] == 2u);
      CHECK(decode_regs(acts_b5[0].mme[1]).conv.kernel_size_minus_1[1] == 2u);

      // batch=3, N=1536 => tie (3*2 == 2*3 == 6), keeps N-split [2,1]
      GemmParams w13_b3 = w13;
      w13_b3.batch = 3;
      auto acts_b3 = build_gemm_activations(w13_b3);
      CHECK(acts_b3.size() == 1u);
      CHECK(decode_regs(acts_b3[0].mme[0]).outer_loop.size_minus_1 == 2u);
      CHECK(decode_regs(acts_b3[0].mme[0]).conv.kernel_size_minus_1[1] == 1u);
      CHECK(decode_regs(acts_b3[0].mme[1]).conv.kernel_size_minus_1[1] == 0u);

      // even total_n_tiles=4 (w2 N=2048) => already balanced [2,2], keeps N-split
      GemmParams w2 = w13;
      w2.N = 2048; w2.K = 768; w2.batch = 8;
      auto acts_w2 = build_gemm_activations(w2);
      CHECK(acts_w2.size() == 1u);
      CHECK(decode_regs(acts_w2[0].mme[0]).outer_loop.size_minus_1 == 7u);
      CHECK(decode_regs(acts_w2[0].mme[0]).conv.kernel_size_minus_1[1] == 1u);
      CHECK(decode_regs(acts_w2[0].mme[1]).conv.kernel_size_minus_1[1] == 1u);

      // B-SB reuse trailing odd N-tile (M=300, N=768, K=128, batch=4, G_2w2h => m=2, n=3, prefer_b_reuse=true)
      GemmParams br{};
      br.addr_a = AddrRef(0x1000000);
      br.addr_b = AddrRef(0x2000000);
      br.addr_c = AddrRef(0x3000000);
      br.M = 300; br.N = 768; br.K = 128; br.batch = 4;
      br.geometry = MmeGeometry::G_2w2h;
      auto acts_br = build_gemm_activations(br);
      CHECK(acts_br.size() == 2u);
      // Act 0 pairs N-tiles (0, 1) across all 4 batches
      CHECK(decode_regs(acts_br[0].mme[0]).outer_loop.size_minus_1 == 3u);
      CHECK(decode_regs(acts_br[0].mme[1]).outer_loop.size_minus_1 == 3u);
      // Act 1 batch-splits trailing odd N-tile 2 (col_base=512) -> 2 batches per core!
      auto br_t0 = decode_regs(acts_br[1].mme[0]);
      auto br_t1 = decode_regs(acts_br[1].mme[1]);
      CHECK(br_t0.outer_loop.size_minus_1 == 1u);
      CHECK(br_t1.outer_loop.size_minus_1 == 1u);
      CHECK(br_t0.agu_cout[0][0].roi_base_offset[0] == 512u);
      CHECK(br_t1.agu_cout[0][0].roi_base_offset[0] == 512u);
      CHECK(br_t1.agu_in[0][0].roi_base_offset[3] == 0u);  // active (not OOB-masked!)

      // Contiguous 50/50 batch-split keeps native 1x stride even when stride > UINT32_MAX / 2!
      GemmParams big_s = w13;
      big_s.batch = 4;
      big_s.stride_a = static_cast<int64_t>(UINT32_MAX / 2u + 64u);
      big_s.stride_b = 0;
      big_s.stride_c = static_cast<int64_t>(64u * 1536u);
      auto acts_bigs = build_gemm_activations(big_s);
      CHECK(!acts_bigs.empty());

      // Narrow 2-tile tail (N=320 on G_2w2h tile_n=256 -> tail 64 <= 128) with even batch
      // engages contiguous 50/50 batch-split with A-SB reuse across both N-tiles!
      GemmParams ntail{};
      ntail.addr_a = AddrRef(0x1000000);
      ntail.addr_b = AddrRef(0x2000000);
      ntail.addr_c = AddrRef(0x3000000);
      ntail.M = 64; ntail.N = 320; ntail.K = 128; ntail.batch = 8;
      ntail.geometry = MmeGeometry::G_2w2h;
      auto acts_ntail = build_gemm_activations(ntail);
      CHECK(acts_ntail.size() == 1u);
      auto nt0 = decode_regs(acts_ntail[0].mme[0]);
      auto nt1 = decode_regs(acts_ntail[0].mme[1]);
      CHECK(nt0.outer_loop.size_minus_1 == 3u);
      CHECK(nt1.outer_loop.size_minus_1 == 3u);
      CHECK(nt0.conv.kernel_size_minus_1[1] == 1u);
      CHECK(nt1.conv.kernel_size_minus_1[1] == 1u);
      CHECK(nt0.sb_repeat.repeat_a_minus_1 == 1u);
      CHECK(nt1.sb_repeat.repeat_a_minus_1 == 1u);
      CHECK(nt1.base_addr.a == 0x1000000ull + 4ull * 64ull * 128ull * 2ull);
      CHECK(nt0.tensor_a.loop_stride[2] == 64u * 128u);
    }

    // 5g. 3-engine EDMA -> MME -> TPC -> EDMA transitive reduction + accumulate ReadWrite
    HazardEngine h3;
    const Interval hbm_a = Interval::make(AddrRef(0x10000), 4096);
    const Interval sram_a = Interval::make(AddrRef(0x80000), 4096);
    const Interval sram_c = Interval::make(AddrRef(0x90000), 4096);
    const Interval sram_y = Interval::make(AddrRef(0xA0000), 4096);
    const Interval hbm_y = Interval::make(AddrRef(0x20000), 4096);

    // EDMA load HBM -> SRAM
    auto w_edma1 = h3.add_op(EngineKind::Edma, 1, {hbm_a}, {sram_a});
    CHECK(w_edma1.edma == 0 && w_edma1.mme == 0 && w_edma1.tpc == 0);
    // MME reads SRAM_A, writes SRAM_C -> waits ONLY on EDMA 1
    auto w_mme1 = h3.add_op(EngineKind::Mme, 2, {sram_a}, {sram_c});
    CHECK(w_mme1.edma == 1 && w_mme1.mme == 0 && w_mme1.tpc == 0);
    // MME accumulate (ReadWrite SRAM_C) -> self-engine MME wait on mme=2!
    auto w_mme2 = h3.add_op(EngineKind::Mme, 1, {sram_a, sram_c}, {sram_c});
    CHECK(w_mme2.mme == 2 && w_mme2.edma == 0);  // EDMA 1 transitively covered by MME 2!
    // TPC reads SRAM_C, writes SRAM_Y -> waits ONLY on MME 3
    auto w_tpc1 = h3.add_op(EngineKind::Tpc, 1, {sram_c}, {sram_y});
    CHECK(w_tpc1.mme == 3 && w_tpc1.edma == 0 && w_tpc1.tpc == 0);
    // EDMA store SRAM_Y -> HBM_Y -> waits ONLY on TPC 1 (MME & EDMA transitively covered!)
    auto w_edma2 = h3.add_op(EngineKind::Edma, 1, {sram_y}, {hbm_y});
    CHECK(w_edma2.tpc == 1 && w_edma2.mme == 0 && w_edma2.edma == 0);
  }

  // ---------------------------------------------------------------------------
  // 6. Stage 2 Hardening Regressions (FP32 Input, 32-bit Overflow, Pair Init,
  //    Zero-Allocation Drain-Failure Quarantine)
  // ---------------------------------------------------------------------------
  {
    auto decode_regs = [](const Gaudi2MmeDesc& d) {
      gaudirt::hw::MmeDescRegs r{};
      std::memcpy(&r, d.words.data(), sizeof(r));
      return r;
    };

    // 6a. FP32 input MUST be rejected; FP32 output + RMW MUST remain supported
    GemmParams fp32_in{};
    fp32_in.addr_a = AddrRef(0x100000);
    fp32_in.addr_b = AddrRef(0x200000);
    fp32_in.addr_c = AddrRef(0x300000);
    fp32_in.M = 64; fp32_in.N = 128; fp32_in.K = 128;
    fp32_in.dtype_in = DType::FP32;
    fp32_in.dtype_out = DType::FP32;
    bool threw_fp32_geo = false;
    try { (void)select_mme_geometry(fp32_in); } catch (const std::invalid_argument&) { threw_fp32_geo = true; }
    CHECK(threw_fp32_geo);
    bool threw_fp32_act = false;
    try { (void)build_gemm_activations(fp32_in); } catch (const std::invalid_argument&) { threw_fp32_act = true; }
    CHECK(threw_fp32_act);

    GemmParams fp32_out = fp32_in;
    fp32_out.dtype_in = DType::BF16;
    fp32_out.dtype_out = DType::FP32;
    fp32_out.accumulate = true;
    auto a_f32out = build_gemm_activations(fp32_out);
    CHECK(a_f32out.size() == 1u);
    auto rf32 = decode_regs(a_f32out[0].mme[0]);
    CHECK(rf32.header.data_type_out == static_cast<uint32_t>(gaudirt::hw::MmeHwDType::FP32));
    CHECK(rf32.axi_user_data.first ==
          gaudirt::hw::make_reduction_cmd(gaudirt::hw::MmeReductionOp::Add,
                                          gaudirt::hw::MmeReductionRm::RoundNearestEven,
                                          gaudirt::hw::MmeReductionDType::FP32));

    // 6b. MME 32-bit overflow protection:
    //   - Tileable large trans_b (M=1, N=K=65536) MUST succeed with zero wrapped fields
    //   - Tileable huge M (M=1,000,000, N=256, K=5120) MUST succeed with zero wrapped fields
    //   - Untileable single-tile overflow MUST throw std::invalid_argument
    GemmParams big_tb{};
    big_tb.addr_a = AddrRef(0x100000);
    big_tb.addr_b = AddrRef(0x200000);
    big_tb.addr_c = AddrRef(0x300000);
    big_tb.M = 1; big_tb.N = 65536; big_tb.K = 65536;
    big_tb.trans_b = true;
    big_tb.dtype_in = DType::BF16;
    big_tb.dtype_out = DType::BF16;
    auto a_big_tb = build_gemm_activations(big_tb);
    CHECK(a_big_tb.size() == 1u);
    auto r_tb_c0 = decode_regs(a_big_tb[0].mme[0]);
    auto r_tb_c1 = decode_regs(a_big_tb[0].mme[1]);
    // 64 interleaved 512-col strips/core => 65024 rows/core => 65024*65536 = 4,261,412,864 <= UINT32_MAX!
    CHECK(r_tb_c0.tensor_b.valid_elements[1] == 65024u * 65536u);
    CHECK(r_tb_c1.tensor_b.valid_elements[1] == 65024u * 65536u);
    CHECK(r_tb_c1.base_addr.b == big_tb.addr_b.addr + 512ull * 65536ull * 2ull);

    // Larger N=131072, K=65536 MUST split into >= 2 activations without 32-bit wrap
    GemmParams big_tb2 = big_tb;
    big_tb2.N = 131072;
    auto a_big_tb2 = build_gemm_activations(big_tb2);
    CHECK(a_big_tb2.size() >= 2u);
    for (const auto& pair : a_big_tb2) {
      for (int c = 0; c < 2; ++c) {
        auto r = decode_regs(pair.mme[c]);
        CHECK(r.tensor_b.valid_elements[1] > 0u);
        CHECK(r.tensor_a.valid_elements[1] > 0u);
        CHECK(r.tensor_cout.valid_elements[1] > 0u);
      }
    }
    auto r_tb0 = decode_regs(a_big_tb2[0].mme[0]);
    auto r_tb1 = decode_regs(a_big_tb2[1].mme[0]);
    CHECK(r_tb1.base_addr.b > r_tb0.base_addr.b);

    GemmParams big_m{};
    big_m.addr_a = AddrRef(0x100000);
    big_m.addr_b = AddrRef(0x200000);
    big_m.addr_c = AddrRef(0x300000);
    big_m.M = 1000000; big_m.N = 256; big_m.K = 5120;
    big_m.trans_b = true;
    big_m.dtype_in = DType::BF16;
    big_m.dtype_out = DType::BF16;
    auto a_big_m = build_gemm_activations(big_m);
    CHECK(!a_big_m.empty());
    for (const auto& pair : a_big_m) {
      auto r = decode_regs(pair.mme[0]);
      CHECK(r.tensor_a.valid_elements[1] > 0u);
      CHECK(r.tensor_cout.valid_elements[1] > 0u);
    }

    // Untileable !trans_b: k_len * N = 65536 * 65536 = 2^32 overflows valid_elements[1]
    GemmParams big_ntb = big_tb;
    big_ntb.trans_b = false;
    bool threw_ntb_ovf = false;
    try { (void)build_gemm_activations(big_ntb); } catch (const std::invalid_argument&) { threw_ntb_ovf = true; }
    CHECK(threw_ntb_ovf);

    // Untileable single-tile K overflow: 64 * K > UINT32_MAX
    GemmParams huge_k = big_tb;
    huge_k.N = 256; huge_k.K = 100000000u;
    bool threw_k_ovf = false;
    try { (void)build_gemm_activations(huge_k); } catch (const std::invalid_argument&) { threw_k_ovf = true; }
    CHECK(threw_k_ovf);

    // 6c. 2D EDMA single-row delegation & 32-bit box_offset overflow checks
    size_t s_span = 0, d_span = 0;
    constexpr uint32_t k1GiB = 1024u * 1024u * 1024u;
    auto ops_1row = plan_edma_2d_ops(AddrRef(0x100000), AddrRef(0x200000),
                                     /*row_bytes=*/128u, /*rows=*/1u,
                                     /*dst_stride=*/k1GiB, /*src_stride=*/k1GiB,
                                     s_span, d_span);
    CHECK(ops_1row.size() == 1u && !ops_1row[0].is_2d);
    CHECK(s_span == 128u && d_span == 128u);
    uint32_t span0 = 0;
    std::array<uint32_t, kEdmaComputeEngines> so{}, doff{};
    compute_edma_box_offsets(ops_1row[0], span0, so, doff);
    CHECK(span0 == 128u && so[4] == 512u && doff[4] == 512u);

    // 2 rows with 1 GiB stride -> lowers cleanly to 2 linear ops with 64-bit offsets
    auto ops_2row_big = plan_edma_2d_ops(AddrRef(0x100000), AddrRef(0x200000),
                                         128u, 2u, k1GiB, k1GiB, s_span, d_span);
    CHECK(ops_2row_big.size() == 2u && !ops_2row_big[0].is_2d && !ops_2row_big[1].is_2d);
    CHECK(ops_2row_big[1].dst.addr == 0x100000ull + k1GiB);
    CHECK(ops_2row_big[1].src.addr == 0x200000ull + k1GiB);

    // 6 rows with 512 MiB stride -> op 0 has 5 rows (box_offset[4] = 2 GiB), op 1 has 1 linear row
    constexpr uint32_t k512MiB = 512u * 1024u * 1024u;
    auto ops_6row_mid = plan_edma_2d_ops(AddrRef(0x100000), AddrRef(0x200000),
                                         128u, 6u, k512MiB, k512MiB, s_span, d_span);
    CHECK(ops_6row_mid.size() == 2u && ops_6row_mid[0].is_2d && ops_6row_mid[0].rows == 5u);
    CHECK(!ops_6row_mid[1].is_2d);
    compute_edma_box_offsets(ops_6row_mid[0], span0, so, doff);
    CHECK(span0 == 1u && so[4] == 4u * k512MiB);

    // Defense-in-depth: synthetic overflowing 2D op MUST throw inside compute_edma_box_offsets
    EdmaOpPlan bad_2d{};
    bad_2d.dst = AddrRef(0x100000);
    bad_2d.src = AddrRef(0x200000);
    bad_2d.row_bytes = 128u;
    bad_2d.rows = 5u;
    bad_2d.src_stride = k1GiB;
    bad_2d.dst_stride = k1GiB;
    bad_2d.is_2d = true;
    bool threw_edma_ovf = false;
    try { compute_edma_box_offsets(bad_2d, span0, so, doff); }
    catch (const std::invalid_argument&) { threw_edma_ovf = true; }
    CHECK(threw_edma_ovf);

    // 6d. Strong exception safety for coupled lazy ring pair initialization:
    //     Fail 2nd allocation -> 1st resource cleanly freed -> retry succeeds!
    struct MockRes {
      int* live = nullptr;
      int id = 0;
      MockRes() = default;
      MockRes(int* counter, int v) : live(counter), id(v) { ++(*live); }
      MockRes(MockRes&& o) noexcept : live(o.live), id(o.id) { o.live = nullptr; o.id = 0; }
      MockRes& operator=(MockRes&& o) noexcept {
        if (this != &o) {
          reset();
          live = o.live; id = o.id;
          o.live = nullptr; o.id = 0;
        }
        return *this;
      }
      ~MockRes() { reset(); }
      void reset() noexcept {
        if (live) { --(*live); live = nullptr; }
        id = 0;
      }
      explicit operator bool() const { return id != 0; }
    };

    int live_first = 0, live_second = 0;
    MockRes ring_res, stage_res;
    int second_attempts = 0;
    bool threw_pair = false;
    try {
      ensure_pair_initialized(
          ring_res, stage_res,
          [&]() { return MockRes(&live_first, 1); },
          [&]() -> MockRes {
            ++second_attempts;
            throw std::runtime_error("simulated alloc_host_pinned failure");
          });
    } catch (const std::runtime_error&) {
      threw_pair = true;
    }
    CHECK(threw_pair && second_attempts == 1);
    CHECK(!ring_res && !stage_res);
    CHECK(live_first == 0 && live_second == 0);  // First allocation cleanly unwound!

    // Retry on the exact same object pair MUST succeed cleanly!
    ensure_pair_initialized(
        ring_res, stage_res,
        [&]() { return MockRes(&live_first, 2); },
        [&]() { return MockRes(&live_second, 3); });
    CHECK(ring_res && stage_res && ring_res.id == 2 && stage_res.id == 3);
    CHECK(live_first == 1 && live_second == 1);

    // 6e. Zero-allocation drain-failure retirement under simulated total host OOM!
    struct MockRetireNode final : RetireNode {
      std::shared_ptr<int> ccb;
      std::vector<std::shared_ptr<int>> tickets;
      bool* reclaimed_flag = nullptr;
      bool* stopped_flag = nullptr;
      static void reclaim_fn(RetireNode* base, bool hw_stopped) noexcept {
        auto* self = static_cast<MockRetireNode*>(base);
        if (self->reclaimed_flag) *self->reclaimed_flag = true;
        if (self->stopped_flag) *self->stopped_flag = hw_stopped;
        delete self;
      }
      MockRetireNode(bool* r, bool* s) noexcept : reclaimed_flag(r), stopped_flag(s) {
        reclaim = &reclaim_fn;
      }
    };
    RetireList device_retire;
    bool reclaimed = false, saw_stopped = false;
    auto rnode = std::make_unique<MockRetireNode>(&reclaimed, &saw_stopped);  // Stream ctor

    auto ccb_sp = std::make_shared<int>(100);
    auto graph_sp = std::make_shared<int>(200);
    std::weak_ptr<int> ccb_obs = ccb_sp;
    std::weak_ptr<int> graph_obs = graph_sp;
    std::vector<std::shared_ptr<int>> tickets;
    tickets.push_back(std::move(graph_sp));

    size_t allocs_during_quarantine = 999;
    bool drained_oom = finalize_stream_drain(
        /*has_pending_work=*/true, "compute0",
        []() { throw std::runtime_error("simulated driver wait failure"); },
        []() noexcept {},
        [&]() noexcept {
          const size_t before = g_host_alloc_count;
          g_fail_host_allocs = true;
          rnode->ccb = std::move(ccb_sp);
          rnode->tickets = std::move(tickets);
          device_retire.push(rnode.release());
          g_fail_host_allocs = false;
          allocs_during_quarantine = g_host_alloc_count - before;
        });

    CHECK(!drained_oom);
    CHECK(allocs_during_quarantine == 0u);  // Strictly zero heap allocations!
    CHECK(!device_retire.empty());
    CHECK(!ccb_obs.expired() && ccb_obs.use_count() == 1);
    CHECK(!graph_obs.expired() && graph_obs.use_count() == 1);
    CHECK(device_retire.drain(/*hw_stopped=*/true) == 1u);
    CHECK(reclaimed && saw_stopped && ccb_obs.expired() && graph_obs.expired());

    // 6f. Alignment-aware !trans_b B-SB K-chunking (zero cost on aligned, safe on unaligned)
    GemmParams ntb{};
    ntb.addr_a = AddrRef(0x100000);
    ntb.addr_b = AddrRef(0x200000);  // 128B-aligned
    ntb.addr_c = AddrRef(0x300000);
    ntb.M = 1024; ntb.N = 256; ntb.K = 2560;
    ntb.trans_b = false;
    ntb.dtype_in = DType::BF16;
    ntb.dtype_out = DType::BF16;
    ntb.geometry = MmeGeometry::G_2w2h;
    CHECK(build_gemm_activations(ntb).size() == 1u);  // Aligned: 1 act (2560 CLs)

    GemmParams ntb_unaligned_n = ntb;
    ntb_unaligned_n.N = 254;
    CHECK(build_gemm_activations(ntb_unaligned_n).size() == 2u);  // Unaligned stride: K-chunked!

    GemmParams ntb_unaligned_addr = ntb;
    ntb_unaligned_addr.addr_b = AddrRef(0x200040);  // +64B
    CHECK(build_gemm_activations(ntb_unaligned_addr).size() == 2u);  // Unaligned base: K-chunked!

    GemmParams ntb_patched = ntb;
    ntb_patched.addr_b = AddrRef(0, /*gid=*/1, /*pid=*/1, 0);
    CHECK(build_gemm_activations(ntb_patched).size() == 2u);  // Unknown runtime align: conservative K-chunk!

    GemmParams ntb_fp8 = ntb;
    ntb_fp8.dtype_in = DType::FP8_143;
    ntb_fp8.K = 5120;
    CHECK(build_gemm_activations(ntb_fp8).size() == 1u);  // Aligned FP8: 1 act (2560 CLs)
    ntb_fp8.N = 252;
    CHECK(build_gemm_activations(ntb_fp8).size() == 2u);  // Unaligned FP8: K-chunked!

    // 6f-2. Symmetric 128B-alignment SB occupancy guard for ReuseA & trans_b ReuseB
    GemmParams ra{};
    ra.addr_a = AddrRef(0x100000);
    ra.addr_b = AddrRef(0x200000);
    ra.addr_c = AddrRef(0x300000);
    ra.M = 256; ra.N = 1152; ra.K = 2560;
    ra.trans_b = true;
    ra.dtype_in = DType::BF16;
    ra.dtype_out = DType::BF16;
    ra.geometry = MmeGeometry::G_2w2h;
    CHECK(build_gemm_activations(ra).size() == 1u);  // Aligned K=2560: 1 act (64*40=2560 CLs)

    GemmParams ra_unaligned_k = ra;
    ra_unaligned_k.K = 1424;  // 1424 % 64 = 16 -> 64*23*2 = 2944 > 2560 CLs -> K-chunked!
    CHECK(build_gemm_activations(ra_unaligned_k).size() == 2u);
    ra_unaligned_k.K = 4304;  // Vision MLP fc2 (4304 % 64 = 16) -> 4 K-chunks (k_chunk=1280)
    CHECK(build_gemm_activations(ra_unaligned_k).size() == 4u);

    GemmParams ra_unaligned_addr = ra;
    ra_unaligned_addr.addr_a = AddrRef(0x100040);  // +64B
    CHECK(build_gemm_activations(ra_unaligned_addr).size() == 2u);

    GemmParams ra_patched = ra;
    ra_patched.addr_a = AddrRef(0, /*gid=*/1, /*pid=*/1, 0);
    CHECK(build_gemm_activations(ra_patched).size() == 2u);

    GemmParams rb_tb = ntb;
    rb_tb.trans_b = true;
    CHECK(build_gemm_activations(rb_tb).size() == 1u);  // Aligned trans_b ReuseB: 1 act
    rb_tb.K = 2448;  // Unaligned trans_b K -> 64*39*2 = 4992 > 2560 CLs -> K-chunked!
    CHECK(build_gemm_activations(rb_tb).size() == 2u);

    // 6g. Tri-domain atomic patching (MME + TPC + EDMA sharing one PatchSlot)
    std::vector<uint8_t> mme_blob(16, 0x99);
    std::vector<uint8_t> tpc_blob(16, 0xAA);
    std::vector<uint8_t> edma_blob(16, 0xBB);
    std::array<std::vector<uint8_t>*, kNumEngineBlobDomains> tri_blobs{
        &mme_blob, &tpc_blob, &edma_blob};
    std::vector<AddrPatchTarget> tri_patches = {
        AddrPatchTarget{1, 512, 0, 4, PatchBlobKind::Mme},
        AddrPatchTarget{1, 0, 0, 4, PatchBlobKind::Tpc},
        AddrPatchTarget{1, -4096, 8, 12, PatchBlobKind::Edma},
    };
    auto tri_bounds = build_slot_offset_bounds(2, tri_patches);
    apply_addr_patches_atomic(tri_blobs, 1, 8192ull, tri_bounds[1], tri_patches);
    uint64_t mv = 0, tv = 0, ev = 0;
    std::memcpy(&mv, mme_blob.data() + 0, 8);
    std::memcpy(&tv, tpc_blob.data() + 0, 8);
    std::memcpy(&ev, edma_blob.data() + 8, 8);
    CHECK(mv == 8704ull && tv == 8192ull && ev == 4096ull);

    const auto mme_snap = mme_blob;
    const auto tpc_snap = tpc_blob;
    const auto edma_snap = edma_blob;
    bool threw_tri = false;
    try {
      apply_addr_patches_atomic(tri_blobs, 1, 2048ull, tri_bounds[1], tri_patches);
    } catch (const std::invalid_argument&) {
      threw_tri = true;
    }
    CHECK(threw_tri && mme_blob == mme_snap && tpc_blob == tpc_snap && edma_blob == edma_snap);

    // 6h. Host NUMA sysfs parser & ScopedNumaPreferred RAII policy guard
    CHECK(parse_numa_node_string("0\n") == 0);
    CHECK(parse_numa_node_string(" 1\r\n") == 1);
    CHECK(parse_numa_node_string("7") == 7);
    CHECK(parse_numa_node_string("-1\n") == -1);
    CHECK(parse_numa_node_string("") == -1);
    CHECK(parse_numa_node_string("   \n") == -1);
    CHECK(parse_numa_node_string("abc") == -1);
    CHECK(parse_numa_node_string("0abc") == -1);
    CHECK(parse_numa_node_string("1024") == -1);

    {
      namespace fs = std::filesystem;
      const fs::path tmp_root =
          fs::temp_directory_path() / ("gaudirt_numa_test_" + std::to_string(std::rand()));
      const fs::path dev0 = tmp_root / "0000:19:00.0";
      const fs::path dev1 = tmp_root / "0000:81:00.0";
      fs::create_directories(dev0);
      fs::create_directories(dev1);
      { std::ofstream f(dev0 / "numa_node"); f << "0\n"; }
      { std::ofstream f(dev1 / "numa_node"); f << "-1\n"; }

      CHECK(read_pci_numa_node("0000:19:00.0", tmp_root.c_str()) == 0);
      CHECK(read_pci_numa_node("0000:81:00.0", tmp_root.c_str()) == -1);
      CHECK(read_pci_numa_node("0000:ff:00.0", tmp_root.c_str()) == -1);
      CHECK(read_pci_numa_node(nullptr, tmp_root.c_str()) == -1);
      CHECK(read_pci_numa_node("", tmp_root.c_str()) == -1);
      fs::remove_all(tmp_root);
    }

    {
      // Invalid node is always an inactive no-op.
      ScopedNumaPreferred noop_neg(-1);
      CHECK(!noop_neg.active());
      ScopedNumaPreferred noop_oob(kMaxSupportedNumaNodes);
      CHECK(!noop_oob.active());
#if defined(__linux__) && defined(SYS_get_mempolicy)
      int mode_before = -1;
      const long rc_before =
          ::syscall(SYS_get_mempolicy, &mode_before, nullptr, 0UL, nullptr, 0UL);
      {
        ScopedNumaPreferred guard0(0);
        // If active, thread must be in MPOL_PREFERRED(1) inside scope.
        if (guard0.active()) {
          int mode_in = -1;
          CHECK(::syscall(SYS_get_mempolicy, &mode_in, nullptr, 0UL, nullptr, 0UL) == 0);
          CHECK(mode_in == 1);
        }
      }
      if (rc_before == 0) {
        int mode_after = -1;
        CHECK(::syscall(SYS_get_mempolicy, &mode_after, nullptr, 0UL, nullptr, 0UL) == 0);
        CHECK(mode_after == mode_before);
      }
      // flush_host_dma_if_remote_numa: no-op on null/zero/unknown/matching node, flushes on mismatch.
      alignas(64) uint8_t dma_line[128]{};
      CHECK(!flush_host_dma_if_remote_numa(nullptr, 64u, 0));
      CHECK(!flush_host_dma_if_remote_numa(dma_line, 0u, 0));
      CHECK(!flush_host_dma_if_remote_numa(dma_line, 64u, -1));
#if defined(__x86_64__) || defined(_M_X64)
      unsigned cur_cpu = 0u, cur_node = 0u;
      if (::getcpu(&cur_cpu, &cur_node) == 0) {
        CHECK(!flush_host_dma_if_remote_numa(dma_line, sizeof(dma_line),
                                             static_cast<int32_t>(cur_node)));
        CHECK(flush_host_dma_if_remote_numa(dma_line, sizeof(dma_line),
                                            static_cast<int32_t>(cur_node) + 1));
      }
#endif
#endif
    }
  }

  // 7. Stage 2.5a L0/L1 TPC Guards: 24-box limit, enable_two_boxes, and SFU-LUT ELF rejection
  {
    auto throws_invalid = [](auto&& fn) {
      try { fn(); return false; } catch (const std::invalid_argument&) { return true; }
    };
    auto throws_runtime = [](auto&& fn) {
      try { fn(); return false; } catch (const std::runtime_error&) { return true; }
    };

    // 7a. Standard 24-box limit
    TpcLaunchParams ok24{};
    ok24.grid = {24, 1, 1, 1, 1};
    ok24.box = {1, 1, 1, 1, 1};
    validate_tpc_launch_grid(ok24);

    TpcLaunchParams bad25{};
    bad25.grid = {25, 1, 1, 1, 1};
    bad25.box = {1, 1, 1, 1, 1};
    CHECK(throws_invalid([&] { validate_tpc_launch_grid(bad25); }));

    TpcLaunchParams bad2d{};
    bad2d.grid = {5, 5, 1, 1, 1};
    bad2d.box = {1, 1, 1, 1, 1};
    CHECK(throws_invalid([&] { validate_tpc_launch_grid(bad2d); }));

    // 7b. Hardware enable_two_boxes validation (rows=25: 1 core * 2 + 23 cores * 1 = 25)
    TpcLaunchParams tb_ok{};
    tb_ok.grid = {25, 1, 1, 1, 1};
    tb_ok.box = {2, 1, 1, 1, 1};
    tb_ok.enable_two_boxes = true;
    tb_ok.two_box_dim = 0;
    tb_ok.two_box_tpc_idx = 1;
    validate_tpc_launch_grid(tb_ok);

    TpcLaunchParams tb_under = tb_ok;
    tb_under.grid = {26, 1, 1, 1, 1};  // 1*2 + 23*1 = 25 < 26
    CHECK(throws_invalid([&] { validate_tpc_launch_grid(tb_under); }));

    TpcLaunchParams tb_multidim = tb_ok;
    tb_multidim.grid = {25, 2, 1, 1, 1};  // dim1 not single-box
    CHECK(throws_invalid([&] { validate_tpc_launch_grid(tb_multidim); }));

    TpcLaunchParams tb_bad_idx = tb_ok;
    tb_bad_idx.two_box_tpc_idx = 0;
    CHECK(throws_invalid([&] { validate_tpc_launch_grid(tb_bad_idx); }));

    // 7c. Synthetic ELF32 parser: offset 4 = specialFunctionUsed, offset 12 = scalarNum
    auto make_synthetic_elf = [](uint8_t sfu_used, uint8_t scalar_num) {
      std::vector<uint8_t> buf;
      const char shstrtab[] = "\0.text\0.tpc_metadata\0.shstrtab\0";
      const uint32_t text_off = sizeof(Elf32_Ehdr);
      const uint8_t text_bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
      const uint32_t meta_off = text_off + sizeof(text_bytes);
      uint8_t meta_bytes[32]{};
      meta_bytes[0] = 20;  // version 20
      meta_bytes[4] = sfu_used;
      meta_bytes[8] = 4;   // march = gaudi2
      meta_bytes[12] = scalar_num;
      const uint32_t str_off = meta_off + sizeof(meta_bytes);
      const uint32_t sh_off = str_off + sizeof(shstrtab);

      Elf32_Ehdr eh{};
      std::memcpy(eh.e_ident, ELFMAG, SELFMAG);
      eh.e_ident[EI_CLASS] = ELFCLASS32;
      eh.e_ident[EI_DATA] = ELFDATA2LSB;
      eh.e_ident[EI_VERSION] = EV_CURRENT;
      eh.e_shoff = sh_off;
      eh.e_shentsize = sizeof(Elf32_Shdr);
      eh.e_shnum = 4;
      eh.e_shstrndx = 3;

      Elf32_Shdr sh[4]{};
      sh[1].sh_name = 1;  // ".text"
      sh[1].sh_type = SHT_PROGBITS;
      sh[1].sh_offset = text_off;
      sh[1].sh_size = sizeof(text_bytes);
      sh[2].sh_name = 7;  // ".tpc_metadata"
      sh[2].sh_type = SHT_PROGBITS;
      sh[2].sh_offset = meta_off;
      sh[2].sh_size = sizeof(meta_bytes);
      sh[3].sh_name = 21;  // ".shstrtab"
      sh[3].sh_type = SHT_STRTAB;
      sh[3].sh_offset = str_off;
      sh[3].sh_size = sizeof(shstrtab);

      auto append = [&](const void* p, size_t n) {
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
      };
      append(&eh, sizeof(eh));
      append(text_bytes, sizeof(text_bytes));
      append(meta_bytes, sizeof(meta_bytes));
      append(shstrtab, sizeof(shstrtab));
      append(sh, sizeof(sh));
      return buf;
    };

    // 0-LUT ELF with 5 SRFs (offset 12 = 5) MUST succeed with small_vlm = false
    const auto elf_ok = make_synthetic_elf(/*sfu_used=*/0, /*scalar_num=*/5);
    const auto parsed_ok = parse_tpc_elf_bytes(elf_ok.data(), elf_ok.size());
    CHECK(parsed_ok.text.size() == 16u && !parsed_ok.small_vlm && parsed_ok.scalar_num == 5u);

    // SFU-LUT ELF (offset 4 = 1) MUST throw before touching Gaudi2 hardware
    const auto elf_sfu = make_synthetic_elf(/*sfu_used=*/1, /*scalar_num=*/0);
    CHECK(throws_runtime([&] { (void)parse_tpc_elf_bytes(elf_sfu.data(), elf_sfu.size()); }));

    // 7d. Shared TPC Virtual SOB finalization + exact completion-before-start alias filtering
    //     Case 1: T1 writes PatchSlot A & fixed F; T2 writes PatchSlot B; MME1 reads F (waits T1).
    //             => finalize_graph() strengthens T2.wait.tpc = 1 AND filters (A, B) out of alias_pairs,
    //                so binding A and B to the same buffer is ALLOWED!
    {
      HazardEngine he;
      const AddrRef slotA(0, 1, 1, 0);
      const AddrRef slotB(0, 1, 2, 0);
      const Interval ivA = Interval::make(slotA, 4096);
      const Interval ivB = Interval::make(slotB, 4096);
      const Interval ivF = Interval::make(AddrRef(0x100000), 4096);
      const Interval ivC = Interval::make(AddrRef(0x300000), 4096);
      (void)he.add_op(EngineKind::Tpc, 1, {}, {ivA, ivF});          // T1
      (void)he.add_op(EngineKind::Tpc, 1, {}, {ivB});               // T2 (initially unordered vs T1)
      (void)he.add_op(EngineKind::Mme, 1, {ivF}, {ivC});            // MME1 waits T1
      const auto fg = he.finalize_graph();
      CHECK(fg.shared_tpc_barriers_added == 1u);
      CHECK(fg.tpc_waits.size() == 2u && fg.tpc_waits[0].tpc == 0 && fg.tpc_waits[1].tpc == 1);
      // (slotA, slotB) is ordered by T2.wait(T1), so reusing 0x500000 for BOTH A & B MUST PASS!
      HazardEngine::validate_runtime_aliases(fg.alias_pairs, {0ull, 0x500000ull, 0x500000ull});
      // Meanwhile T2(slotB) and MME1(reads F=0x100000) run concurrently after T1, so
      // binding slotB to F (0x100000) MUST still be rejected!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(fg.alias_pairs, {0ull, 0x500000ull, 0x100000ull});
      }));
    }
    //     Case 2: T1 writes PatchSlot A; T2 writes PatchSlot B (NO op waits on T1).
    //             => Adjacent independent TPC submission order is NOT full-core completion order!
    //                T2.wait.tpc stays 0, (A, B) MUST remain in alias_pairs, and A == B MUST THROW!
    {
      HazardEngine he;
      const AddrRef slotA(0, 1, 1, 0);
      const AddrRef slotB(0, 1, 2, 0);
      (void)he.add_op(EngineKind::Tpc, 1, {}, {Interval::make(slotA, 4096)});
      (void)he.add_op(EngineKind::Tpc, 1, {}, {Interval::make(slotB, 4096)});
      const auto fg = he.finalize_graph();
      CHECK(fg.shared_tpc_barriers_added == 0u && fg.tpc_waits[1].tpc == 0);
      CHECK(!fg.alias_pairs.empty());
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(fg.alias_pairs, {0ull, 0x500000ull, 0x500000ull});
      }));
    }
    //     Case 3: Multi-step MME (4 activations): T1(A, F) -> MME1(4 steps: F -> G) -> T2(G -> B)
    //             => T2 already transitively waits on T1 via MME1 (0 extra TPC waits) AND
    //                (A, B) is ordered via MME1's start_seq wait -> end_seq completion!
    //             Meanwhile two independent multi-step MME ops writing A & B stay UNORDERED!
    {
      HazardEngine he;
      const AddrRef slotA(0, 1, 1, 0);
      const AddrRef slotB(0, 1, 2, 0);
      const Interval ivF = Interval::make(AddrRef(0x100000), 4096);
      const Interval ivG = Interval::make(AddrRef(0x200000), 4096);
      (void)he.add_op(EngineKind::Tpc, 1, {}, {Interval::make(slotA, 4096), ivF});
      (void)he.add_op(EngineKind::Mme, 4, {ivF}, {ivG});
      (void)he.add_op(EngineKind::Tpc, 1, {ivG}, {Interval::make(slotB, 4096)});
      const auto fg = he.finalize_graph();
      CHECK(fg.shared_tpc_barriers_added == 0u && fg.tpc_waits[1].tpc == 0);
      // (slotA, slotB) is ordered via MME1 -> reusing 0x500000 for BOTH A & B MUST PASS!
      HazardEngine::validate_runtime_aliases(fg.alias_pairs, {0ull, 0x500000ull, 0x500000ull});
      // Meanwhile T1's intra-op write/write (slotA vs fixed ivF) and T2's intra-op
      // read/write (fixed ivG vs slotB) MUST reject overlapping late bindings!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(fg.alias_pairs, {0ull, 0x100000ull, 0x500000ull});
      }));
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(fg.alias_pairs, {0ull, 0x500000ull, 0x200000ull});
      }));

      HazardEngine he2;
      (void)he2.add_op(EngineKind::Mme, 4, {}, {Interval::make(slotA, 4096)});
      (void)he2.add_op(EngineKind::Mme, 4, {}, {Interval::make(slotB, 4096)});
      const auto fg2 = he2.finalize_graph();
      CHECK(!fg2.alias_pairs.empty());
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(fg2.alias_pairs, {0ull, 0x500000ull, 0x500000ull});
      }));
    }
    //     Case 4: T1(pack Q), T2(pack K), MME1(reads Q & K -> waits T2), T3(pack V, indep)
    //             => T1 and T2 STAY overlapped (T2.wait.tpc == 0), while T3 gets wait.tpc == 2!
    {
      HazardEngine he;
      const Interval ivQ = Interval::make(AddrRef(0x100000), 4096);
      const Interval ivK = Interval::make(AddrRef(0x200000), 4096);
      const Interval ivV = Interval::make(AddrRef(0x300000), 4096);
      const Interval ivS = Interval::make(AddrRef(0x400000), 4096);
      (void)he.add_op(EngineKind::Tpc, 1, {}, {ivQ});
      (void)he.add_op(EngineKind::Tpc, 1, {}, {ivK});
      (void)he.add_op(EngineKind::Mme, 1, {ivQ, ivK}, {ivS});
      (void)he.add_op(EngineKind::Tpc, 1, {}, {ivV});
      const auto fg = he.finalize_graph();
      CHECK(fg.shared_tpc_barriers_added == 1u);
      CHECK(fg.tpc_waits[0].tpc == 0 && fg.tpc_waits[1].tpc == 0 && fg.tpc_waits[2].tpc == 2);
    }

    // 7e. Unified TensorDesc 64-bit stride & byte_span validation (tpc_tensor_validate.hpp)
    {
      // Audit counterexample: 3D BF16 {128, 33554432, 2} wraps dim2 stride to 0 in uint32 -> MUST reject!
      CHECK(throws_invalid([&] {
        (void)make_contiguous_tensor_desc(AddrRef(0x100000), DType::BF16, Access::Write,
                                          {128u, 33554432u, 2u});
      }));
      // 2D BF16 {128, 33554432}: total elements = 2^32 (> UINT32_MAX) AFTER final dim,
      // but actual HW strides {1, 128} fit in uint32 and byte_span = 8 GiB fits in size_t -> ALLOWED!
      const TensorDesc td_8gib = make_contiguous_tensor_desc(
          AddrRef(0x100000), DType::BF16, Access::Write, {128u, 33554432u});
      CHECK(td_8gib.strides[0] == 1u && td_8gib.strides[1] == 128u);
      CHECK(validate_tpc_tensor_desc(td_8gib) == (8ull * 1024ull * 1024ull * 1024ull));

      // Hand-constructed invalid TensorDescs MUST be rejected by validate_tpc_tensor_desc:
      TensorDesc bad_rank{};
      bad_rank.ndims = 0u;
      CHECK(throws_invalid([&] { (void)validate_tpc_tensor_desc(bad_rank); }));
      bad_rank.ndims = 6u;
      CHECK(throws_invalid([&] { (void)validate_tpc_tensor_desc(bad_rank); }));

      TensorDesc bad_zero_dim{};
      bad_zero_dim.ndims = 2u;
      bad_zero_dim.dims = {128u, 0u, 1u, 1u, 1u};
      CHECK(throws_invalid([&] { (void)validate_tpc_tensor_desc(bad_zero_dim); }));
    }

    // 7f. Exact hardware activation count matches build_gemm_activations()
    {
      GemmParams qk{};
      qk.addr_a = 0x100000ull; qk.addr_b = 0x200000ull; qk.addr_c = 0x300000ull;
      qk.M = 512u; qk.N = 512u; qk.K = 128u;
      qk.dtype_in = DType::BF16; qk.dtype_out = DType::FP32;
      qk.trans_b = true; qk.batch = 4u;
      qk.stride_a = 512ll * 128ll; qk.stride_b = 0; qk.stride_c = 512ll * 512ll;
      CHECK(count_gemm_activations(qk) == build_gemm_activations(qk).size());
      CHECK(count_gemm_activations(qk) == 1u);
    }

    // 7g. L1 strided 2D/3D matrix views (lda / ldb / ldc): validation, exact disjoint
    //     output contract, tight spans, Pitfall #12 ldb alignment, and register encoding.
    {
      auto make_base = []() {
        GemmParams p{};
        p.addr_a = 0x100000ull; p.addr_b = 0x200000ull; p.addr_c = 0x300000ull;
        p.M = 32u; p.N = 64u; p.K = 16u;
        p.dtype_in = DType::BF16; p.dtype_out = DType::BF16;
        return p;
      };

      // Reject lda < K, ldb < N (!trans_b), ldb < K (trans_b), ldc < N
      {
        auto p = make_base(); p.lda = 15u;
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
      }
      {
        auto p = make_base(); p.trans_b = false; p.ldb = 63u;
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
      }
      {
        auto p = make_base(); p.trans_b = true; p.ldb = 15u;
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
      }
      {
        auto p = make_base(); p.ldc = 63u;
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
      }

      // Exact disjoint output contract counterexample: M=2, N=2, ldc=4, batch=2, stride_c=4
      // Batch 1 row 0 writes [4,5], colliding with Batch 0 row 1 [4,5] -> MUST REJECT!
      {
        auto p = make_base();
        p.M = 2u; p.N = 2u; p.K = 16u;
        p.batch = 2u; p.ldc = 4u; p.stride_c = 4ll;
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
        CHECK(throws_invalid([&] { (void)build_gemm_activations(p); }));
      }
      // Near-boundary batch-major overlap (stride_c = (M-1)*ldc + N - 1) -> REJECT; exact -> PASS
      {
        auto p = make_base();
        p.M = 2u; p.N = 64u; p.K = 16u; p.batch = 2u; p.ldc = 128u;
        p.stride_c = 191ll;  // Batch 1 row 0 hits elem 191 of Batch 0 row 1
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
        p.stride_c = 192ll;  // Disjoint: (2-1)*128 + 64 = 192
        const auto lay = resolve_gemm_layout(p);
        CHECK(lay.c_mat_elems == 192ull);
        CHECK(lay.c_span_bytes == (192ull + 192ull) * 2ull);
      }
      // Near-boundary row-interleaved overlap: 9 heads of D=128 in ldc=1024 -> REJECT; 8 heads -> PASS
      {
        auto p = make_base();
        p.M = 64u; p.N = 128u; p.K = 128u; p.trans_b = true;
        p.lda = 1024u; p.stride_a = 128ll;
        p.ldb = 1024u; p.stride_b = 128ll;
        p.ldc = 1024u; p.stride_c = 128ll;
        p.batch = 9u;
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
        p.batch = 8u;
        const auto lay = resolve_gemm_layout(p);
        // Tight span for [T=64, H=8, D=128] is EXACTLY 64 * 8 * 128 * 2 bytes!
        CHECK(lay.a_span_bytes == 64ull * 8ull * 128ull * 2ull);
        CHECK(lay.b_span_bytes == 128ull * 8ull * 128ull * 2ull);
        CHECK(lay.c_span_bytes == 64ull * 8ull * 128ull * 2ull);
        // Verify descriptor registers encode eff_lda/eff_ldb/eff_ldc cleanly
        auto acts = build_gemm_activations(p);
        CHECK(acts.size() == 1u);
        hw::MmeDescRegs r{};
        std::memcpy(&r, acts[0].mme[0].words.data(), sizeof(r));
        CHECK(r.tensor_a.valid_elements[0] == 128u);
        CHECK(r.tensor_a.valid_elements[1] == 63u * 1024u + 128u);
        CHECK(r.tensor_a.spatial_strides[0] == 4u * 1024u);  // 2w2h: 4 streams * eff_lda
        CHECK(r.tensor_b.spatial_strides[0] == 1024u);       // trans_b: eff_ldb
        CHECK(r.tensor_cout.valid_elements[0] == 128u);
        CHECK(r.tensor_cout.valid_elements[1] == 63u * 1024u + 128u);
        CHECK(r.tensor_cout.spatial_strides[0] == 2u * 1024u);  // 2w2h: 2 * eff_ldc
        CHECK(r.agu_cout[0][1].roi_base_offset[1] == 1024u);
      }
      // M=1 batched strided output with stride_c == N < ldc -> valid (single row per batch)
      {
        auto p = make_base();
        p.M = 1u; p.N = 64u; p.K = 16u; p.batch = 4u; p.ldc = 128u; p.stride_c = 64ll;
        const auto lay = resolve_gemm_layout(p);
        CHECK(lay.c_mat_elems == 64ull);
        CHECK(lay.c_span_bytes == (3ull * 64ull + 64ull) * 2ull);
      }
      // Pitfall #12: !trans_b B-SB CL alignment must check eff_ldb, NOT logical N!
      {
        auto p = make_base();
        p.M = 1024u; p.N = 256u; p.K = 2560u;
        p.trans_b = false; p.geometry = MmeGeometry::G_2w2h;
        // Aligned N=256 with unaligned ldb=258 (516B % 128 != 0) MUST K-chunk (>1 act)!
        p.ldb = 258u;
        CHECK(count_gemm_activations(p) > 1u);
        // Unaligned N=254 with aligned ldb=256 (512B % 128 == 0) fits in 1 act!
        p.N = 254u; p.ldb = 256u;
        CHECK(count_gemm_activations(p) == 1u);
      }
      // Default stride_c < 0 with explicit ldc uses M * eff_ldc
      {
        auto p = make_base();
        p.M = 16u; p.N = 64u; p.K = 16u; p.batch = 3u; p.ldc = 96u; p.stride_c = -1;
        const auto lay = resolve_gemm_layout(p);
        CHECK(lay.stride_c == 16ull * 96ull);
        CHECK(lay.c_span_bytes == (2ull * 16ull * 96ull + 15ull * 96ull + 64ull) * 2ull);
      }
      // Overflow guard on huge stride_c
      {
        auto p = make_base();
        p.batch = 4u; p.stride_c = std::numeric_limits<int64_t>::max();
        CHECK(throws_invalid([&] { (void)resolve_gemm_layout(p); }));
      }
    }

    // 7h. L0 Interval overflow-free extreme bounds (INT64_MIN / INT64_MAX / UINT64_MAX)
    //     & unconditional add_disjoint_requirement surviving SOB ordering and barrier().
    {
      constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
      constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
      constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();

      // Fixed-address wraparound near UINT64_MAX MUST throw instead of wrapping empty().
      CHECK(throws_invalid([&] {
        (void)Interval::make(AddrRef(kU64Max - 64ull), 128u);
      }));
      // Exact top-of-64bit-space [UINT64_MAX - 64, UINT64_MAX) succeeds & detects overlap cleanly.
      const Interval hi_a = Interval::make(AddrRef(kU64Max - 64ull), 64u);
      const Interval hi_b = Interval::make(AddrRef(kU64Max - 128ull), 64u);
      const Interval hi_c = Interval::make(AddrRef(kU64Max - 96ull), 64u);
      CHECK(!hi_a.empty() && !hi_a.overlaps_same_domain(hi_b));
      CHECK(hi_a.overlaps_same_domain(hi_c) && hi_c.overlaps_same_domain(hi_a));

      // Patched offsets at INT64_MIN & INT64_MAX must have ZERO signed overflow UB.
      const AddrRef p1_min(0ull, 1u, 1u, kI64Min);
      const AddrRef p1_min_ov(0ull, 1u, 1u, kI64Min + 256);
      const AddrRef p1_zero(0ull, 1u, 1u, 0);
      const AddrRef p1_max(0ull, 1u, 1u, kI64Max);
      const Interval iv_min = Interval::make(p1_min, 512u);
      const Interval iv_min_ov = Interval::make(p1_min_ov, 512u);
      const Interval iv_zero = Interval::make(p1_zero, 512u);
      const Interval iv_max = Interval::make(p1_max, 512u);
      CHECK(!iv_min.empty() && !iv_max.empty());
      CHECK(iv_min.overlaps_same_domain(iv_min_ov));
      CHECK(!iv_min.overlaps_same_domain(iv_zero));
      CHECK(!iv_min.overlaps_same_domain(iv_max));
      CHECK(!iv_zero.overlaps_same_domain(iv_max));

      // Runtime resolution with INT64_MIN offset: base < 2^63 underflows; base = 2^63 + 0x1000 resolves to 0x1000!
      uint64_t r_lo = 0, r_len = 0;
      CHECK(throws_invalid([&] {
        (void)iv_min.resolve({0ull, 0x100000ull}, r_lo, r_len);
      }));
      const uint64_t base_hi = (1ull << 63) + 0x1000ull;
      CHECK(iv_min.resolve({0ull, base_hi}, r_lo, r_len));
      CHECK(r_lo == 0x1000ull && r_len == 512u);

      // Runtime resolution with INT64_MAX offset overflowing uint64 MUST throw.
      CHECK(throws_invalid([&] {
        (void)iv_max.resolve({0ull, (1ull << 63) + 1024ull}, r_lo, r_len);
      }));

      // Unconditional add_disjoint_requirement MUST survive SOB ordering AND barrier()!
      HazardEngine he;
      const AddrRef p_v(0ull, 1u, 1u, 0);
      const AddrRef p_out(0ull, 1u, 2u, 0);
      const AddrRef p_ssm(0ull, 1u, 3u, 0);
      const Interval iv_sram = Interval::make(AddrRef(0x100000ull), 4096u);
      const Interval iv_v = Interval::make(p_v, 4096u);
      const Interval iv_out = Interval::make(p_out, 4096u);
      const Interval iv_ssm = Interval::make(p_ssm, 4096u);
      // Same-domain overlap rejected immediately.
      CHECK(throws_invalid([&] {
        he.add_disjoint_requirement(iv_v, Interval::make(AddrRef(0ull, 1u, 1u, 1024), 4096u));
      }));
      // Distinct-domain contracts registered alongside strictly SOB-serialized ops + barrier().
      he.add_disjoint_requirement(iv_out, iv_ssm);
      he.add_disjoint_requirement(iv_out, iv_v);
      (void)he.add_op(EngineKind::Tpc, 1, {iv_ssm}, {iv_sram});
      (void)he.add_op(EngineKind::Tpc, 1, {iv_v, iv_sram}, {iv_sram});
      he.barrier();
      (void)he.add_op(EngineKind::Tpc, 1, {iv_sram}, {iv_out});
      he.barrier();
      (void)he.add_op(EngineKind::Tpc, 1, {iv_sram}, {iv_ssm});

      const auto fg = he.finalize_graph();
      auto has_pair = [&](const Interval& x, const Interval& y) {
        for (const auto& p : fg.alias_pairs) {
          if ((p.a.exact_same(x) && p.b.exact_same(y)) ||
              (p.a.exact_same(y) && p.b.exact_same(x))) {
            return true;
          }
        }
        return false;
      };
      CHECK(has_pair(iv_out, iv_ssm) && has_pair(iv_out, iv_v));
      // Overlapping pout == pssm MUST throw despite barrier()!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(
            fg.alias_pairs, {0ull, 0x1000000ull, 0x2000000ull, 0x2000000ull});
      }));
      // Overlapping pout == pv + 512 MUST throw despite barrier()!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(
            fg.alias_pairs, {0ull, 0x1000000ull, 0x1000200ull, 0x3000000ull});
      }));
      // Disjoint bindings MUST pass!
      HazardEngine::validate_runtime_aliases(
          fg.alias_pairs, {0ull, 0x1000000ull, 0x2000000ull, 0x3000000ull});
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 3: Pure-Host SyncPool, SM Register Encoders & Comm Protocol Tests
  // ---------------------------------------------------------------------------
  {
    auto throws_invalid = [](auto&& fn) -> bool {
      try {
        fn();
        return false;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };
    // 1. Gaudi2 SM SOB / Monitor bitfield encodings
    CHECK(encode_sob_set(0, false) == 0x00000000u);
    CHECK(encode_sob_set(5, true) == ((1u << 24) | 5u));
    CHECK(encode_sob_add(1, false) == 0x80000001u);
    CHECK(encode_sob_add(1, true) == 0x81000001u);
    CHECK(encode_sob_add(-1, false) == 0x8000FFFFu);
    CHECK(encode_sob_add(-3, false) == 0x8000FFFDu);
    CHECK(encode_mon_config(1600u, 1u, true) == (1u | (1u << 5) | (((1600u >> 11) & 0xFu) << 16)));
    CHECK((encode_mon_config(1604u, 1u, true) & (1u << 31)) != 0u);  // LONG_HIGH_GROUP
    CHECK(encode_mon_arm_ge(1600u, 7u) == ((200u) | (0xFEu << 8) | (7u << 17)));
    CHECK(encode_fence_update_payload(32u) == (32u << 2));
    CHECK(encode_fence_wait_cmd(100u, 1u) == ((100u << 5) | (1u << 12)));

    // 2. SyncPool bitmap allocator (8-aligned Long SOs, 4-aligned Long Monitors, reuse, guards)
    SyncPool pool;
    pool.init_mock();
    const SobRef s_gp = pool.alloc_sob(SyncDomain::NetworkDcore1, 48u);
    CHECK(s_gp.valid() && s_gp.sm_idx == 1u && pool.sob_used(SyncDomain::NetworkDcore1) == 48u);
    const SobRef s_long = pool.alloc_sob(SyncDomain::LongDcore3, 8u);
    CHECK(s_long.valid() && s_long.sm_idx == 3u && (s_long.so_idx % 8u) == 0u);
    const MonRef m_long = pool.alloc_mon(SyncDomain::LongDcore3, 4u);
    CHECK(m_long.valid() && m_long.count == 4u && (m_long.mon_idx % 4u) == 0u);
    pool.free_mon(m_long);
    CHECK(pool.mon_used(SyncDomain::LongDcore3) == 0u);
    pool.free_sob(s_gp, 48u);
    pool.free_sob(s_long, 8u);
    CHECK(pool.sob_used(SyncDomain::NetworkDcore1) == 0u);
    CHECK(pool.sob_used(SyncDomain::LongDcore3) == 0u);

    // 3. HLS2 8-card Scale-Up wiring symmetry: all 56 distinct (a, b) pairs have 3 symmetric links!
    for (uint32_t a = 0; a < 8u; ++a) {
      for (uint32_t b = 0; b < 8u; ++b) {
        uint32_t la[3]{}, pa[3]{}, lb[3]{}, pb[3]{};
        const int na = find_hls2_scaleup_links(a, b, la, pa);
        if (a == b) {
          CHECK(na == 0);
          continue;
        }
        const int nb = find_hls2_scaleup_links(b, a, lb, pb);
        CHECK(na == 3 && nb == 3);
        for (int k = 0; k < 3; ++k) {
          CHECK(la[k] == pb[k] && pa[k] == lb[k]);
        }
      }
    }

    // 3b. Dense HW-port -> IB-port map: both 24-port full mask and 21-port scale-up-only mask
    {
      uint32_t map24[24]{};
      CHECK(build_hw_to_ib_port_map(0xFFFFFFULL, map24) == 24u);
      for (uint32_t hw = 0u; hw < 24u; ++hw) {
        CHECK(map24[hw] == hw + 1u);
      }
      // External ports {8, 22, 23} disabled -> 21 dense IB ports [1..21]:
      // hw 0..7 -> ib 1..8; hw 8 -> 0; hw 9..21 -> ib 9..21 (NOT hw + 1!); hw 22,23 -> 0.
      constexpr uint64_t kScaleUpOnlyMask = 0xFFFFFFULL & ~((1ULL << 8) | (1ULL << 22) | (1ULL << 23));
      static_assert(kScaleUpOnlyMask == 0x3FFEFFULL, "21 scale-up ports mask");
      uint32_t map21[24]{};
      CHECK(build_hw_to_ib_port_map(kScaleUpOnlyMask, map21) == 21u);
      for (uint32_t hw = 0u; hw < 8u; ++hw) CHECK(map21[hw] == hw + 1u);
      CHECK(map21[8] == 0u);
      for (uint32_t hw = 9u; hw <= 21u; ++hw) CHECK(map21[hw] == hw);
      CHECK(map21[22] == 0u && map21[23] == 0u);
    }

    // 4. WQE & NIC Doorbell LBU encodings (including bare-metal uf_num == 0!)
    CHECK(nic_db_lbu(10u, 0u, 0x10u) == kNic0Umr0DbBase + 5u * 0x80000ULL + 0x10ULL);
    CHECK(nic_db_lbu(10u, 1u, 0x10u) == kNic0Umr0DbBase + 5u * 0x80000ULL + 0x10ULL);
    CHECK(nic_db_lbu(11u, 3u, 0x20u) ==
          kNic0Umr0DbBase + 5u * 0x80000ULL + 0x20000ULL + 0x1000ULL + 0x20ULL);
    const Gaudi2SqWqe sq = encode_sq_wqe_sob(7u, 0x100000ull, 0x200000ull, 4096u,
                                             0x1000007FFC300040ULL, 0x80000001u, kRedBf16Add);
    CHECK((sq.data[0] & 0x1Full) == 2ull);
    CHECK(((sq.data[0] >> 8) & 0xFFull) == 7ull);
    CHECK(((sq.data[0] >> 16) & 0x1FFFull) == kRedBf16Add);
    CHECK(((sq.data[0] >> 31) & 1ull) == 1ull);
    CHECK((sq.data[0] >> 32) == 4096ull);
    CHECK(sq.data[1] == 0x100000ull && sq.data[2] == 0x200000ull);
    CHECK((sq.data[3] >> 62) == 1ull);
    const Gaudi2RqWqe rq = encode_rq_wqe_local_sob(7u, 4096u, 0x1000007FFC300048ULL);
    CHECK((rq.data[0] & 0x1Full) == 2ull);
    CHECK(((rq.data[0] >> 8) & 0xFFull) == 7ull);
    CHECK(((rq.data[0] >> 31) & 1ull) == 1ull);
    CHECK(((rq.data[0] >> 32) & 0x7FFFFFFull) == (0x1000007FFC300048ULL & 0x7FFFFFFULL));
    CHECK(((rq.data[0] >> 59) & 0x7ull) == 1ull);
    CHECK((rq.data[0] >> 62) == 1ull);
    CHECK(rq.data[1] == 4096ull);

    // 5. Striping & Split-Half BF16 geometry
    size_t h0 = 0, h1 = 0;
    split_half_bf16(2048u, h0, h1);
    CHECK(h0 == 2048u && h1 == 2048u);
    split_half_bf16(4u, h0, h1);
    CHECK(h0 == 4u && h1 == 4u);
    CHECK(throws_invalid([&] { split_half_bf16(1u, h0, h1); }));
    CHECK(throws_invalid([&] { split_half_bf16(3u, h0, h1); }));
    size_t soff[3]{}, slen[3]{};
    CHECK(stripe_bytes(2048u, 3, soff, slen) == 1 && slen[0] == 2048u);
    CHECK(stripe_bytes(8u * 1024u * 1024u, 3, soff, slen) == 3);
    CHECK(slen[0] + slen[1] + slen[2] == 8u * 1024u * 1024u);
    CHECK((soff[1] % 128u) == 0u && (soff[2] % 128u) == 0u);

    // 6. RegisteredBufferTable: exact lookup, sub-slices, overlap rejection, fail-fast unregistered
    RegisteredBufferTable tbl;
    tbl.register_entry(0x1000000ull, 4096u, {0x1000000ull, 0x2000000ull});
    tbl.register_entry(0x1001000ull, 8192u, {0x1001000ull, 0x3000000ull});  // exact adjacent OK!
    CHECK(tbl.is_registered(0x1000000ull, 4096u));
    CHECK(tbl.is_registered(0x1000100ull, 1024u));
    CHECK(!tbl.is_registered(0x1000F00ull, 512u));  // crosses entry boundary!
    CHECK(tbl.resolve_peer_va(0x1000100ull, 512u, 1u) == 0x2000100ull);
    CHECK(tbl.resolve_peer_va(0x1001200ull, 4096u, 1u) == 0x3000200ull);
    CHECK(throws_invalid([&] {
      tbl.register_entry(0x1000800ull, 4096u, {0x1000800ull, 0x4000000ull});  // overlap!
    }));
    CHECK(throws_invalid([&] {
      (void)tbl.resolve_peer_va(0x5000000ull, 64u, 1u);  // unregistered!
    }));
    CHECK(throws_invalid([&] {
      (void)tbl.resolve_peer_va(0x1000F00ull, 512u, 1u);  // out-of-bounds!
    }));
    tbl.unregister_entry(0x1000000ull);
    CHECK(!tbl.is_registered(0x1000000ull, 4096u));
    CHECK(throws_invalid([&] { tbl.unregister_entry(0x1000000ull); }));

    // 7. Stage 3 Round 2: split_chunks_bf16 for W in {2, 3, 4, 8}
    {
      for (uint32_t ws : {2u, 3u, 4u, 8u}) {
        // Minimum count == ws, count == ws + 1, exact 128B-aligned boundary 64*ws,
        // non-multiple large 2048+3, and 32 MiB (16,777,216 BF16).
        const size_t counts[] = {
            ws, ws + 1u, static_cast<size_t>(64u) * ws - 1u,
            static_cast<size_t>(64u) * ws, 2051u, 16u * 1024u * 1024u};
        for (size_t cnt : counts) {
          size_t off[8]{}, len[8]{};
          split_chunks_bf16(cnt, ws, off, len);
          size_t sum = 0u;
          for (uint32_t r = 0u; r < ws; ++r) {
            CHECK(off[r] == sum);
            CHECK(len[r] > 0u && (len[r] % 2u) == 0u);
            if (cnt * 2u >= 128u * ws && r + 1u < ws) {
              CHECK((off[r] % 128u) == 0u && (len[r] % 128u) == 0u);
            }
            sum += len[r];
          }
          CHECK(sum == cnt * 2u);
          for (uint32_t r = ws; r < 8u; ++r) {
            CHECK(off[r] == 0u && len[r] == 0u);
          }
        }
        size_t off[8]{}, len[8]{};
        CHECK(throws_invalid([&] { split_chunks_bf16(ws - 1u, ws, off, len); }));
      }
      size_t off[8]{}, len[8]{};
      CHECK(throws_invalid([&] { split_chunks_bf16(16u, 1u, off, len); }));
      CHECK(throws_invalid([&] { split_chunks_bf16(16u, 9u, off, len); }));
      CHECK(throws_invalid([&] {
        split_chunks_bf16(std::numeric_limits<size_t>::max() / 2u + 1u, 4u, off, len);
      }));
    }

    // 8. Stage 3 Round 2: disjoint 7-bit fence blocks across all 8 Comm streams
    {
      uint8_t used[128]{};
      for (uint32_t idx = 0u; idx < 8u; ++idx) {
        uint32_t dep = 0, rtr = 0, p1 = 0, p2 = 0;
        comm_fence_ids(idx, dep, rtr, p1, p2);
        const uint32_t ids[4] = {dep, rtr, p1, p2};
        for (uint32_t id : ids) {
          CHECK(id >= 64u && id <= 127u);
          CHECK(used[id] == 0u);
          used[id] = 1u;
        }
      }
    }

    // 9. Stage 3 Round 2: QueueSlotTable::acquire_first_free across 8 Comm slots [6..13]
    {
      auto throws_runtime = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::runtime_error&) {
          return true;
        }
      };
      QueueSlotTable<14> qtab;
      for (int expect = 6; expect <= 13; ++expect) {
        CHECK(qtab.acquire_first_free(6, 13, "Comm") == expect);
      }
      CHECK(throws_runtime([&] { (void)qtab.acquire_first_free(6, 13, "Comm"); }));
      qtab.release_clean(8);
      CHECK(qtab.acquire_first_free(6, 13, "Comm") == 8);
      qtab.mark_faulted(9);
      CHECK(throws_runtime([&] { (void)qtab.acquire_first_free(6, 13, "Comm"); }));
      qtab.release_clean(10);
      CHECK(qtab.acquire_first_free(6, 13, "Comm") == 10);
      for (int s = 6; s <= 13; ++s) {
        if (s != 9) qtab.release_clean(s);
      }
    }

    // 10. Stage 3 Round 2: 4-rank RegisteredBufferTable peer VA resolution
    {
      RegisteredBufferTable tbl4;
      tbl4.register_entry(0x1000000ull, 65536u,
                          {0x1000000ull, 0x2000000ull, 0x3000000ull, 0x4000000ull});
      CHECK(tbl4.resolve_peer_va(0x1000400ull, 1024u, 0u) == 0x1000400ull);
      CHECK(tbl4.resolve_peer_va(0x1000400ull, 1024u, 1u) == 0x2000400ull);
      CHECK(tbl4.resolve_peer_va(0x1000400ull, 1024u, 2u) == 0x3000400ull);
      CHECK(tbl4.resolve_peer_va(0x1000400ull, 1024u, 3u) == 0x4000400ull);
    }

    // 11. Comm teardown drain-failure quarantine invariant:
    //     When Comm::Impl::~Impl() fails to drain comm_stream, SyncPool GP SOBs & Monitor
    //     MUST NOT be returned to the shared pool, rtr_dummy MUST be quarantined with 0 heap
    //     allocations, and a subsequent Comm on the same Device MUST get disjoint SOB/Mon IDs!
    {
      SyncPool sp;
      sp.init_mock();
      SobRef comm1_sobs = sp.alloc_sob(SyncDomain::NetworkDcore1, 24u);
      MonRef comm1_mon  = sp.alloc_mon(SyncDomain::NetworkDcore1, 1u);
      CHECK(sp.sob_used(SyncDomain::NetworkDcore1) == 24u);
      CHECK(sp.mon_used(SyncDomain::NetworkDcore1) == 1u);

      struct RtrNode final : RetireNode {
        std::shared_ptr<int> buf;
        static void reclaim_fn(RetireNode* b, bool) noexcept { delete static_cast<RtrNode*>(b); }
        RtrNode() noexcept { reclaim = &reclaim_fn; }
      };
      RetireList device_retire;
      auto rtr_node = std::make_unique<RtrNode>();
      auto rtr_buf = std::make_shared<int>(42);
      std::weak_ptr<int> rtr_obs = rtr_buf;
      bool qp_destroyed = false;

      size_t allocs_on_fault = 999u;
      const bool drained = finalize_stream_drain(
          /*has_pending_work=*/true, "Comm",
          []() { throw std::runtime_error("simulated Comm drain timeout"); },
          [&]() noexcept {
            qp_destroyed = true;
            sp.free_mon(comm1_mon);
            sp.free_sob(comm1_sobs, 24u);
            rtr_buf.reset();
          },
          [&]() noexcept {
            const size_t before = g_host_alloc_count;
            g_fail_host_allocs = true;
            comm1_mon = {};
            comm1_sobs = {};
            rtr_node->buf = std::move(rtr_buf);
            device_retire.push(rtr_node.release());
            g_fail_host_allocs = false;
            allocs_on_fault = g_host_alloc_count - before;
          });

      CHECK(!drained && !qp_destroyed);
      CHECK(allocs_on_fault == 0u);
      CHECK(!device_retire.empty() && !rtr_obs.expired());
      CHECK(device_retire.drain(/*hw_stopped=*/true) == 1u && rtr_obs.expired());
      // Shared SyncPool retains comm1's 24 SOBs & 1 Monitor permanently isolated!
      CHECK(sp.sob_used(SyncDomain::NetworkDcore1) == 24u);
      CHECK(sp.mon_used(SyncDomain::NetworkDcore1) == 1u);

      // A newly created Comm on the same Device gets strictly disjoint SOBs & Monitor!
      SobRef comm2_sobs = sp.alloc_sob(SyncDomain::NetworkDcore1, 24u);
      MonRef comm2_mon  = sp.alloc_mon(SyncDomain::NetworkDcore1, 1u);
      CHECK(comm2_sobs.so_idx >= 24u || comm2_sobs.so_idx != 0u);
      CHECK(sp.sob_used(SyncDomain::NetworkDcore1) == 48u);
      CHECK(sp.mon_used(SyncDomain::NetworkDcore1) == 2u);
      CHECK(comm2_mon.mon_idx != 0u);
      sp.free_mon(comm2_mon);
      sp.free_sob(comm2_sobs, 24u);
      CHECK(sp.sob_used(SyncDomain::NetworkDcore1) == 24u);
      CHECK(sp.mon_used(SyncDomain::NetworkDcore1) == 1u);
    }

    // 12. Fork-Join Single-Graph Concurrent Compute/Comm Data-Race Analyzer
    {
      using Kind = ForkJoinStepDesc::Kind;
      const Interval iv_a = Interval::make(AddrRef(0x1000000ull), 4096u);
      const Interval iv_a_partial = Interval::make(AddrRef(0x1000800ull), 4096u);
      const Interval iv_b = Interval::make(AddrRef(0x2000000ull), 4096u);
      const Interval iv_c = Interval::make(AddrRef(0x3000000ull), 4096u);
      const Interval iv_s1_lo = Interval::make(AddrRef(0ull, 1u, 1u, 0), 4096u);
      const Interval iv_s1_ov = Interval::make(AddrRef(0ull, 1u, 1u, 2048), 4096u);
      const Interval iv_s1_hi = Interval::make(AddrRef(0ull, 1u, 1u, 4096), 4096u);
      const Interval iv_s2    = Interval::make(AddrRef(0ull, 1u, 2u, 0), 4096u);

      const int comm_tag_a = 1;
      const int comm_tag_b = 2;

      // 12a. HazardEngine::segment_reads/writes MUST survive barrier().
      {
        HazardEngine he;
        (void)he.add_op(EngineKind::Mme, 1, {iv_a}, {iv_b});
        he.barrier();
        (void)he.add_op(EngineKind::Tpc, 1, {iv_b}, {iv_c});
        CHECK(he.segment_reads().size() == 2u);
        CHECK(he.segment_writes().size() == 2u);
        CHECK(he.segment_reads()[0].exact_same(iv_a));
        CHECK(he.segment_writes()[0].exact_same(iv_b));
        CHECK(he.segment_writes()[1].exact_same(iv_c));
      }

      // 12b. Clean Fork-Join overlap: Compute_0(W:A) -> AR(RW:A, wait={0}) || Compute_1(W:B)
      //      -> Join(1) -> Compute_2(R:A, R:B, W:C). Zero errors, zero alias pairs.
      {
        std::vector<ForkJoinStepDesc> s(5);
        s[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_a}};
        s[2] = {Kind::Compute, nullptr, {}, -1, {}, {iv_b}};
        s[3] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        s[4] = {Kind::Compute, nullptr, {}, -1, {iv_a, iv_b}, {iv_c}};
        const auto pairs = analyze_fork_join_races(s);
        CHECK(pairs.empty());
      }

      // 12c. Concurrent fixed RAW/WAR/WAW & partial overlap MUST throw std::invalid_argument!
      {
        // Compute_1 reads A concurrently with AR writing A (RAW/WAR)
        std::vector<ForkJoinStepDesc> s(4);
        s[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_a}};
        s[2] = {Kind::Compute, nullptr, {}, -1, {iv_a}, {iv_b}};
        s[3] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        CHECK(throws_invalid([&] { (void)analyze_fork_join_races(s); }));

        // Compute_1 writes partial overlap into A (WAW)
        s[2] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a_partial}};
        CHECK(throws_invalid([&] { (void)analyze_fork_join_races(s); }));

        // Entry-forked CommLaunch (wait={}) overlapping with Compute_0 writing A
        std::vector<ForkJoinStepDesc> s_entry(3);
        s_entry[0] = {Kind::CommLaunch, &comm_tag_a, {}, -1, {iv_a}, {iv_a}};
        s_entry[1] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s_entry[2] = {Kind::ComputeWaitComm, nullptr, {}, 0, {}, {}};
        CHECK(throws_invalid([&] { (void)analyze_fork_join_races(s_entry); }));
      }

      // 12d. Concurrent Read-Read across Compute and Comm (e.g. ReduceScatter/AllGather
      //      reading A into C while Compute reads A into B) MUST be allowed!
      {
        std::vector<ForkJoinStepDesc> s(4);
        s[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_c}};
        s[2] = {Kind::Compute, nullptr, {}, -1, {iv_a}, {iv_b}};
        s[3] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        const auto pairs = analyze_fork_join_races(s);
        CHECK(pairs.empty());
      }

      // 12e. Same PatchSlot overlapping vs disjoint slices during concurrency.
      {
        std::vector<ForkJoinStepDesc> s(4);
        s[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_s1_lo}};
        s[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_s1_lo}, {iv_s1_lo}};
        s[2] = {Kind::Compute, nullptr, {}, -1, {}, {iv_s1_ov}};
        s[3] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        CHECK(throws_invalid([&] { (void)analyze_fork_join_races(s); }));

        // Non-overlapping slices [0..4096) and [4096..8192) on same PatchSlot -> SAFE!
        s[2] = {Kind::Compute, nullptr, {}, -1, {}, {iv_s1_hi}};
        CHECK(analyze_fork_join_races(s).empty());
      }

      // 12f. Distinct PatchSlots accessed concurrently -> emits runtime alias pair!
      {
        std::vector<ForkJoinStepDesc> s(5);
        s[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_s1_lo}};
        s[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_s1_lo}, {iv_s1_lo}};
        s[2] = {Kind::Compute, nullptr, {}, -1, {}, {iv_s2}};
        s[3] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        s[4] = {Kind::Compute, nullptr, {}, -1, {iv_s1_lo, iv_s2}, {iv_c}};
        const auto pairs = analyze_fork_join_races(s);
        CHECK(pairs.size() == 1u);
        // Overlapping runtime bind (slot2 == slot1 or slot2 == slot1 + 2048) MUST throw!
        CHECK(throws_invalid([&] {
          HazardEngine::validate_runtime_aliases(pairs, {0ull, 0x1000000ull, 0x1000000ull});
        }));
        CHECK(throws_invalid([&] {
          HazardEngine::validate_runtime_aliases(pairs, {0ull, 0x1000000ull, 0x1000800ull});
        }));
        // Disjoint runtime bind (slot2 == slot1 + 4096) MUST pass!
        HazardEngine::validate_runtime_aliases(pairs, {0ull, 0x1000000ull, 0x1001000ull});
      }

      // 12g. Multi-Comm concurrency vs FIFO vs chained Join->Fork / Comm->Comm handoff.
      {
        // Two distinct Comms touching the SAME buffer concurrently -> MUST throw!
        std::vector<ForkJoinStepDesc> s_race(5);
        s_race[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s_race[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_a}};
        s_race[2] = {Kind::CommLaunch, &comm_tag_b, {0}, -1, {iv_a}, {iv_a}};
        s_race[3] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        s_race[4] = {Kind::ComputeWaitComm, nullptr, {}, 2, {}, {}};
        CHECK(throws_invalid([&] { (void)analyze_fork_join_races(s_race); }));

        // Two distinct Comms touching DISJOINT buffers concurrently -> SAFE!
        s_race[2] = {Kind::CommLaunch, &comm_tag_b, {0}, -1, {iv_b}, {iv_b}};
        CHECK(analyze_fork_join_races(s_race).empty());

        // Same Comm back-to-back on A -> strictly ordered by per-Comm FIFO -> SAFE!
        std::vector<ForkJoinStepDesc> s_fifo(4);
        s_fifo[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s_fifo[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_a}};
        s_fifo[2] = {Kind::CommLaunch, &comm_tag_a, {}, -1, {iv_a}, {iv_a}};
        s_fifo[3] = {Kind::ComputeWaitComm, nullptr, {}, 2, {}, {}};
        CHECK(analyze_fork_join_races(s_fifo).empty());

        // Comm_a -> Join -> Fork -> Comm_b on SAME buffer A (no Compute in between;
        // Comm_b carries compute_frontier = {0, 1}) -> ordered -> SAFE!
        std::vector<ForkJoinStepDesc> s_chain(5);
        s_chain[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s_chain[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_a}};
        s_chain[2] = {Kind::ComputeWaitComm, nullptr, {}, 1, {}, {}};
        s_chain[3] = {Kind::CommLaunch, &comm_tag_b, {0, 1}, -1, {iv_a}, {iv_a}};
        s_chain[4] = {Kind::ComputeWaitComm, nullptr, {}, 3, {}, {}};
        CHECK(analyze_fork_join_races(s_chain).empty());

        // Direct Comm_a -> Comm_b handoff (wait_steps = {1}) on SAME buffer A -> SAFE!
        std::vector<ForkJoinStepDesc> s_direct(4);
        s_direct[0] = {Kind::Compute, nullptr, {}, -1, {}, {iv_a}};
        s_direct[1] = {Kind::CommLaunch, &comm_tag_a, {0}, -1, {iv_a}, {iv_a}};
        s_direct[2] = {Kind::CommLaunch, &comm_tag_b, {1}, -1, {iv_a}, {iv_a}};
        s_direct[3] = {Kind::ComputeWaitComm, nullptr, {}, 2, {}, {}};
        CHECK(analyze_fork_join_races(s_direct).empty());
      }
    }

    // 13. Bounded Flat-Leaf Stream Synchronization Frontier (kNumPhysicalQueueSlots = 14)
    {
      auto throws_logic = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::logic_error&) {
          return true;
        }
      };

      // 13a. LongSoFrontier<14>: 48 waits on producer A + 1 on producer B -> exact {A@48, B@1}.
      //      Stale lower target on A does NOT regress A's max target.
      {
        LongSoFrontier<kNumPhysicalQueueSlots> f;
        for (uint64_t t = 1u; t <= 48u; ++t) {
          f.merge(LongSoRef{kDcoreSmBases[3], 3u, 1600u, t});
        }
        f.merge(LongSoRef{kDcoreSmBases[3], 3u, 1608u, 7u});
        f.merge(LongSoRef{kDcoreSmBases[3], 3u, 1600u, 12u});  // stale lower target ignored
        f.merge(LongSoRef{0u, 3u, 1616u, 99u});               // invalid (sm_base==0) ignored
        CHECK(f.size() == 2u);
        CHECK(f[0].so_idx == 1600u && f[0].target == 48u);
        CHECK(f[1].so_idx == 1608u && f[1].target == 7u);

        // Fill all kNumPhysicalQueueSlots distinct physical queues -> succeeds; overflow throws logic_error!
        for (uint32_t q = 2u; q < kNumPhysicalQueueSlots; ++q) {
          f.merge(LongSoRef{kDcoreSmBases[3], 3u, 1600u + q * 8u, q + 1u});
        }
        CHECK(f.size() == kNumPhysicalQueueSlots);
        CHECK(throws_logic([&] {
          f.merge(LongSoRef{kDcoreSmBases[3], 3u,
                            1600u + static_cast<uint32_t>(kNumPhysicalQueueSlots) * 8u, 1u});
        }));
      }

      // 13b. PendingWaitFrontier flat-leaf invariant + exact counterexample:
      //      e1 = B@5; B waits on C@1 (B target unchanged); e2 = B@5 + extra_deps[C@1].
      //      Merging e1 then e2 MUST retain BOTH B@5 and C@1 as flat leaves (zero nesting)!
      {
        struct MockEvent {
          uint64_t dev_uid = 1;
          uint32_t sm_idx = 3;
          uint32_t so_idx = 0;
          uint64_t target = 0;
          std::vector<MockEvent> extra_deps;
        };
        auto flatten_into = [](auto&& self_fn,
                               PendingWaitFrontier<MockEvent, kNumPhysicalQueueSlots>& dst,
                               const MockEvent& ev) -> void {
          if (ev.target > 0u) {
            MockEvent leaf = ev;
            leaf.extra_deps.clear();
            dst.merge_leaf(ev.dev_uid, ev.sm_idx, ev.so_idx, ev.target, std::move(leaf));
          }
          for (const auto& dep : ev.extra_deps) {
            self_fn(self_fn, dst, dep);
          }
        };

        // 48 waits on A + 1 wait on B -> bounded to 2 entries!
        PendingWaitFrontier<MockEvent, kNumPhysicalQueueSlots> pw;
        for (uint64_t t = 1u; t <= 48u; ++t) {
          flatten_into(flatten_into, pw, MockEvent{1u, 3u, 1600u, t, {}});
        }
        flatten_into(flatten_into, pw, MockEvent{1u, 3u, 1608u, 5u, {}});
        CHECK(pw.size() == 2u);

        // Cover {A@48, B@5} with stream target 10, then wait on e2 = B@5 + [C@1]!
        pw.cover_uncovered(10u);
        CHECK(pw.uncovered_events().empty());
        MockEvent e2{1u, 3u, 1608u, 5u, {MockEvent{1u, 3u, 1616u, 1u, {}}}};
        flatten_into(flatten_into, pw, e2);
        CHECK(pw.size() == 3u);

        // Uncovered frontier MUST contain ONLY C@1 (A@48 and B@5 stay covered by target 10),
        // and every stored leaf has empty extra_deps (strictly flat)!
        const auto uncov = pw.uncovered_events();
        CHECK(uncov.size() == 1u);
        CHECK(uncov[0].so_idx == 1616u && uncov[0].target == 1u && uncov[0].extra_deps.empty());
        for (const auto& e : pw.entries()) {
          CHECK(e.ev.extra_deps.empty());
        }

        // Pruning completed_target=10 removes A@48 and B@5 while preserving uncovered C@1!
        pw.prune_completed(10u);
        CHECK(pw.size() == 1u);
        CHECK(pw.entries()[0].so_idx == 1616u && pw.entries()[0].target == 1u);

        // Raising B to target 6 (> covered target 5) resets B's covered_target to 0!
        flatten_into(flatten_into, pw, MockEvent{1u, 3u, 1608u, 5u, {}});
        pw.cover_uncovered(11u);
        flatten_into(flatten_into, pw, MockEvent{1u, 3u, 1608u, 6u, {}});
        LongSoFrontier<kNumPhysicalQueueSlots> lso_f;
        pw.collect_uncovered_long_sos(lso_f, [](const MockEvent& m) {
          return LongSoRef{kDcoreSmBases[3], m.sm_idx, m.so_idx, m.target};
        });
        CHECK(lso_f.size() == 1u && lso_f[0].so_idx == 1608u && lso_f[0].target == 6u);
      }

      // 13c. Graph-wide disjoint helper add_disjoint_pair & merge_dedup_alias_pairs
      {
        const Interval iv_p1 = Interval::make(AddrRef(0ull, 1u, 1u, 0), 256u);
        const Interval iv_p1_ov = Interval::make(AddrRef(0ull, 1u, 1u, 128), 256u);
        const Interval iv_p1_disj = Interval::make(AddrRef(0ull, 1u, 1u, 256), 256u);
        const Interval iv_p2 = Interval::make(AddrRef(0ull, 1u, 2u, 0), 256u);
        std::vector<UnorderedAliasPair> g_pairs;
        CHECK(throws_invalid([&] { (void)add_disjoint_pair(iv_p1, iv_p1_ov, g_pairs); }));
        CHECK(!add_disjoint_pair(iv_p1, iv_p1_disj, g_pairs));
        CHECK(g_pairs.empty());
        CHECK(add_disjoint_pair(iv_p2, iv_p1, g_pairs));
        CHECK(g_pairs.size() == 1u);
        // Merge duplicate in reversed order -> still 1 canonical deduplicated pair.
        std::vector<UnorderedAliasPair> seg_pairs;
        CHECK(add_disjoint_pair(iv_p1, iv_p2, seg_pairs));
        merge_dedup_alias_pairs(seg_pairs, g_pairs);
        CHECK(seg_pairs.size() == 1u);
      }

      // 13d. Static Comm WQE/GP-SOB budget validator (QP depth & 15-bit SOB limit)
      {
        int nlinks[8]{3, 3, 3, 3, 3, 3, 3, 3};
        uint32_t wq512[8]{512, 512, 512, 512, 512, 512, 512, 512};
        size_t off[8]{}, len[8]{};
        // Normal 64 MiB 2-card AllReduce fits easily (32 MiB/shard -> 16 WQEs/phase -> < 508).
        split_chunks_bf16(32u * 1024u * 1024u, 2u, off, len);
        validate_static_collective_wqe_budget("AllReduce", true, 0u, 2u, len, nlinks, wq512);

        // Huge 4 GiB/shard 2-card AllReduce (~1366 WQEs/link) exceeds 512 QP depth -> throws!
        size_t huge_len[8]{};
        huge_len[0] = 4ull * 1024ull * 1024ull * 1024ull;
        huge_len[1] = 4ull * 1024ull * 1024ull * 1024ull;
        CHECK(throws_invalid([&] {
          validate_static_collective_wqe_budget("AllReduce", true, 0u, 2u, huge_len, nlinks, wq512);
        }));

        // 8-card with deep QP (16384) hitting 15-bit GP SOB limit (> 32767 WQEs/phase) -> throws!
        uint32_t wq16k[8]{16384, 16384, 16384, 16384, 16384, 16384, 16384, 16384};
        size_t sob_ovf[8]{};
        for (int r = 0; r < 8; ++r) sob_ovf[r] = 6ull * 1024ull * 1024ull * 1024ull;  // 3072 WQEs/peer * 7 * 2 > 32767
        CHECK(throws_invalid([&] {
          validate_static_collective_wqe_budget("AllToAll", false, 0u, 8u, sob_ovf, nlinks, wq16k);
        }));
      }

      // 13e. Checked AddrRef::operator+ & EDMA chunk planner overflow/underflow guards (zero UB)
      {
        constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
        constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
        constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();

        const AddrRef p_hi(0x100000ull, 1u, 1u, kI64Max - 128);
        const AddrRef p_lo(0x100000ull, 1u, 1u, kI64Min + 128);
        const AddrRef p_ok(0x200000ull, 1u, 2u, 0);

        // Exact boundary succeeds; +129 overflows int64_t cleanly with std::invalid_argument.
        CHECK((p_hi + 128).patch_offset == kI64Max);
        CHECK(throws_invalid([&] { (void)(p_hi + 129); }));
        CHECK((p_lo + (-128)).patch_offset == kI64Min);
        CHECK(throws_invalid([&] { (void)(p_lo + (-129)); }));

        // Fixed-address overflow & underflow rejected (patch_offset stays 0 on fixed AddrRef).
        const AddrRef f_hi(kU64Max - 64ull);
        CHECK((f_hi + 64).addr == kU64Max && (f_hi + 64).patch_offset == 0);
        CHECK(throws_invalid([&] { (void)(f_hi + 65); }));
        const AddrRef f_lo(64ull);
        CHECK((f_lo + (-64)).addr == 0ull && (f_lo + (-64)).patch_offset == 0);
        CHECK(throws_invalid([&] { (void)(f_lo + (-65)); }));

        // Exact EDMA multi-chunk reproducer: PatchSlot + (INT64_MAX - 128), 1 GiB + 256 B ->
        // second 1 GiB chunk MUST throw std::invalid_argument with zero signed-overflow UB!
        constexpr size_t kOneGiBPlus256 = (1024ull * 1024ull * 1024ull) + 256u;
        CHECK(count_edma_linear_ops(p_ok, p_ok, kOneGiBPlus256) == 2u);
        CHECK(throws_invalid([&] {
          (void)count_edma_linear_ops(p_hi, p_ok, kOneGiBPlus256);
        }));
        CHECK(throws_invalid([&] {
          (void)plan_edma_linear_ops(p_hi, p_ok, kOneGiBPlus256);
        }));
        CHECK(throws_invalid([&] {
          (void)plan_edma_linear_ops(p_ok, p_hi, kOneGiBPlus256);
        }));
        // Fixed-address single-chunk wraparound rejected upfront in planner.
        CHECK(throws_invalid([&] {
          (void)plan_edma_linear_ops(AddrRef(kU64Max - 128ull), AddrRef(0x100000ull), 256u);
        }));
        // 2D multi-chunk & large-stride row lowering overflowing PatchSlot offset rejected cleanly.
        size_t s_sp = 0u, d_sp = 0u;
        // Case A: rows > max_rows_per_op (4*stride <= UINT32_MAX, max_rows_per_op = 5, rows = 6)
        CHECK(throws_invalid([&] {
          (void)plan_edma_2d_ops(p_hi, p_ok, 128u, 6u, 0x3FFFFFFFu, 256u, s_sp, d_sp);
        }));
        // Case B: 4*stride > UINT32_MAX row-by-row lowering (row 1 adds +0x80000000)
        CHECK(throws_invalid([&] {
          (void)plan_edma_2d_ops(p_hi, p_ok, 128u, 2u, 0x80000000u, 256u, s_sp, d_sp);
        }));

        // 2D row cursor wraparound regression: rows=3,000,000,000, row_bytes=1, stride=2
        // (max_rows_per_op = 2,684,354,555 -> old uint32_t r0 += max_rows_per_op wrapped!).
        for (uint32_t test_rows : {3000000000u, std::numeric_limits<uint32_t>::max()}) {
          const AddrRef dst_base(0x100000000ull);
          const AddrRef src_base(0x400000000ull);
          size_t sp_s = 0u, sp_d = 0u;
          const auto ops = plan_edma_2d_ops(dst_base, src_base, 1u, test_rows, 2u, 2u, sp_s, sp_d);
          CHECK(ops.size() == 2u);
          const uint64_t exp_span = static_cast<uint64_t>(test_rows - 1u) * 2ull + 1ull;
          CHECK(sp_s == exp_span && sp_d == exp_span);
          uint64_t covered_rows = 0u;
          for (const auto& op : ops) {
            CHECK(op.is_2d);
            CHECK(op.row_bytes == 1u);
            CHECK(op.src_stride == 2u && op.dst_stride == 2u);
            CHECK(op.dst.addr == dst_base.addr + covered_rows * 2ull);
            CHECK(op.src.addr == src_base.addr + covered_rows * 2ull);
            CHECK(op.rows > 0u);
            covered_rows += op.rows;
          }
          CHECK(covered_rows == static_cast<uint64_t>(test_rows));
        }
        // 1-RTT Direct-Inbox VLIW kernel emission (all world_size 2..8, all ranks, inplace & oop)
        {
          for (uint32_t ws = 2u; ws <= 8u; ++ws) {
            for (uint32_t r = 0u; r < ws; ++r) {
              // Verify peer_slot_for is a strict bijection onto [0 .. ws - 2].
              std::vector<uint8_t> seen(ws - 1u, 0u);
              for (uint32_t p = 0u; p < ws; ++p) {
                if (p == r) continue;
                const uint32_t ps = peer_slot_for(r, p);
                CHECK(ps < ws - 1u && seen[ps] == 0u);
                seen[ps] = 1u;
              }
              for (bool ip : {true, false}) {
                const auto code = emit_comm_inbox_reduce_bf16_vliw(ws, r, ip);
                CHECK(!code.empty() && (code.size() % 32u) == 0u && code.size() < 4096u);
              }
            }
          }
          CHECK(throws_invalid([] { (void)emit_comm_inbox_reduce_bf16_vliw(1u, 0u, true); }));
          CHECK(throws_invalid([] { (void)emit_comm_inbox_reduce_bf16_vliw(9u, 0u, true); }));
          CHECK(throws_invalid([] { (void)emit_comm_inbox_reduce_bf16_vliw(4u, 4u, false); }));
        }
        // RegisteredBufferTable::try_resolve_all_peer_vas & validate_static_broadcast_wqe_budget
        {
          RegisteredBufferTable rbt;
          rbt.register_entry(0x100000ull, 8192u, {0x100000ull, 0x200000ull, 0x300000ull, 0x400000ull});
          uint64_t vas[8]{};
          using Lookup = RegisteredBufferTable::LookupStatus;
          CHECK(rbt.try_resolve_all_peer_vas(0x100200ull, 4096u, 4u, vas) == Lookup::Hit);
          CHECK(vas[0] == 0x100200ull && vas[1] == 0x200200ull && vas[3] == 0x400200ull);
          CHECK(rbt.try_resolve_all_peer_vas(0x500000ull, 4096u, 4u, vas) == Lookup::NotRegistered);
          CHECK(rbt.try_resolve_all_peer_vas(0x101000ull, 8192u, 4u, vas) == Lookup::OutOfBoundsOverflow);
          CHECK(rbt.try_resolve_all_peer_vas(0x0FF800ull, 4096u, 4u, vas) == Lookup::OutOfBoundsOverflow);

          const int nlinks[8] = {3, 3, 3, 3, 3, 3, 3, 3};
          const uint32_t wq[8] = {512, 512, 512, 512, 512, 512, 512, 512};
          validate_static_broadcast_wqe_budget(0u, 4u, 0u, 64u * 1024u * 1024u, nlinks, wq);
          validate_static_broadcast_wqe_budget(2u, 4u, 0u, 64u * 1024u * 1024u, nlinks, wq);
          CHECK(throws_invalid([&] {
            validate_static_broadcast_wqe_budget(0u, 4u, 0u, 4ull * 1024ull * 1024ull * 1024ull, nlinks, wq);
          }));
        }
        // TensorDesc::strided validation & exact strided bounding byte_span
        {
          const TensorDesc td2 = make_strided_tensor_desc(
              AddrRef(0x100000ull), DType::BF16, Access::Read, {256u, 8u}, {1u, 1024u});
          CHECK(td2.ndims == 2u && td2.dims[0] == 256u && td2.dims[1] == 8u &&
                td2.strides[0] == 1u && td2.strides[1] == 1024u);
          CHECK(validate_tpc_tensor_desc(td2) == (7ull * 1024ull + 256ull) * 2ull);

          const TensorDesc td3 = make_strided_tensor_desc(
              AddrRef(0x200000ull), DType::BF16, Access::Read, {128u, 4u, 6u}, {1u, 128u, 2048u});
          CHECK(validate_tpc_tensor_desc(td3) == (5ull * 2048ull + 3ull * 128ull + 128ull) * 2ull);

          CHECK(throws_invalid([] {
            (void)make_strided_tensor_desc(
                AddrRef(0x100000ull), DType::BF16, Access::Read, {128u, 4u}, {1u});
          }));
          CHECK(throws_invalid([] {
            (void)make_strided_tensor_desc(
                AddrRef(0x100000ull), DType::BF16, Access::Read, {0u, 4u}, {1u, 128u});
          }));
        }
        // HazardEngine fast-path (backwards subsumed-stamp scan + fixed-only & mixed-domain transitions)
        {
          // 1. Pure fixed-address ping-pong (EagerBatch pattern: TPC quant + MME gemm + TPC epilogue x 2 slots)
          HazardEngine he;
          const Interval x0 = Interval::make(AddrRef(0x100000ull), 4096u);
          const Interval x1 = Interval::make(AddrRef(0x101000ull), 4096u);
          const Interval a0 = Interval::make(AddrRef(0x102000ull), 4096u);
          const Interval a1 = Interval::make(AddrRef(0x103000ull), 4096u);
          const Interval w  = Interval::make(AddrRef(0x200000ull), 4096u);
          const Interval o0 = Interval::make(AddrRef(0x300000ull), 4096u);
          const Interval o1 = Interval::make(AddrRef(0x301000ull), 4096u);
          // Slot 0 quant (TPC 1) -> Slot 0 gemm (MME 1 waits TPC 1) -> Slot 1 quant (TPC 2: NO wait on MME 1!)
          const OpStamp w_q0 = he.add_op(EngineKind::Tpc, 1u, {w}, {x0});
          CHECK(w_q0.mme == 0u && w_q0.tpc == 0u && w_q0.edma == 0u);
          const OpStamp w_g0 = he.add_op(EngineKind::Mme, 1u, {x0, w}, {a0});
          CHECK(w_g0.tpc == 1u && w_g0.mme == 0u);
          const OpStamp w_q1 = he.add_op(EngineKind::Tpc, 1u, {w}, {x1});
          CHECK(w_q1.mme == 0u && w_q1.tpc == 0u);
          // Slot 1 gemm (MME 2 waits TPC 2) -> Slot 0 epilogue (TPC 3 waits MME 1)
          const OpStamp w_g1 = he.add_op(EngineKind::Mme, 1u, {x1, w}, {a1});
          CHECK(w_g1.tpc == 2u);
          const OpStamp w_e0 = he.add_op(EngineKind::Tpc, 1u, {a0}, {o0});
          CHECK(w_e0.mme == 1u);
          // Reuse Slot 0 quant (TPC 4): WAR on MME 1 (reading x0) and WAW on TPC 1
          const OpStamp w_q2 = he.add_op(EngineKind::Tpc, 1u, {w}, {x0});
          CHECK(w_q2.mme == 1u);
          // Slot 1 epilogue (TPC 5): waits MME 2
          const OpStamp w_e1 = he.add_op(EngineKind::Tpc, 1u, {a1}, {o1});
          CHECK(w_e1.mme == 2u);
          const FinalizedGraph fg = he.finalize_graph();
          CHECK(fg.alias_pairs.empty() && fg.tpc_waits.size() == 5u);

          // 2. Fixed-then-patched transition: fixed write followed by patched read MUST record alias pair!
          HazardEngine he_mix;
          const Interval fixed_w = Interval::make(AddrRef(0x400000ull), 4096u);
          const Interval pat_r   = Interval::make(AddrRef(0ull, 1u, 1u, 0ll), 4096u);
          (void)he_mix.add_op(EngineKind::Mme, 1u, {}, {fixed_w});
          (void)he_mix.add_op(EngineKind::Tpc, 1u, {pat_r}, {});
          const FinalizedGraph fg_mix = he_mix.finalize_graph();
          CHECK(fg_mix.alias_pairs.size() == 1u);
        }

        // EDMA Host-PMMU (0xfff0_...) fail-fast guard (Pitfall #10):
        //   - Fixed 1D & 2D EDMA reject Host PMMU addresses (4 KiB & 2 MiB pools, straddling ranges)
        //   - GraphExec atomic hot-patch rejects Host PMMU for PatchBlobKind::Edma without mutating any blob
        //   - PatchBlobKind::Tpc and PatchBlobKind::Mme ALLOW Host PMMU direct PCIe reads!
        {
          constexpr uint64_t kHbmAddr = 0x1001000000000000ull;
          constexpr uint64_t kPmmu4k  = 0xfff0000100400000ull;
          constexpr uint64_t kPmmu2m  = 0xfff0800000000000ull;
          CHECK(is_gaudi2_host_pmmu_addr(kPmmu4k));
          CHECK(is_gaudi2_host_pmmu_addr(kPmmu2m));
          CHECK(!is_gaudi2_host_pmmu_addr(kHbmAddr));
          CHECK(!is_gaudi2_host_pmmu_addr(0x1000000000000000ull));

          auto expect_throws = [](auto&& fn) -> bool {
            try {
              fn();
            } catch (const std::invalid_argument&) {
              return true;
            }
            return false;
          };

          // 1D fixed EDMA rejects Host PMMU src or dst, accepts HBM->HBM.
          CHECK(expect_throws([&]() { (void)plan_edma_linear_ops(AddrRef(kHbmAddr), AddrRef(kPmmu2m), 4096u); }));
          CHECK(expect_throws([&]() { (void)plan_edma_linear_ops(AddrRef(kPmmu4k), AddrRef(kHbmAddr), 4096u); }));
          // Patched 1D EDMA with Host PMMU initial_addr rejected at capture time.
          CHECK(expect_throws([&]() {
            (void)plan_edma_linear_ops(AddrRef(kHbmAddr), AddrRef(kPmmu2m, 1u, 1u, 0ll), 4096u);
          }));
          // 2D fixed EDMA rejects Host PMMU src or dst.
          size_t s_span = 0, d_span = 0;
          CHECK(expect_throws([&]() {
            (void)plan_edma_2d_ops(AddrRef(kHbmAddr), AddrRef(kPmmu2m), 256u, 8u, 256u, 256u, s_span, d_span);
          }));
          CHECK(expect_throws([&]() {
            (void)plan_edma_2d_ops(AddrRef(kPmmu4k), AddrRef(kHbmAddr), 256u, 8u, 256u, 256u, s_span, d_span);
          }));
          CHECK(plan_edma_linear_ops(AddrRef(kHbmAddr), AddrRef(kHbmAddr + 4096u), 4096u).size() == 1u);

          // Atomic hot-patch: TPC & MME ALLOW Host PMMU; EDMA REJECTS with zero mutation across all blobs!
          std::vector<uint8_t> tpc_only(16, 0x55);
          std::vector<uint8_t> mme_only(16, 0x66);
          std::vector<uint8_t> edma_unused(16, 0x77);
          std::array<std::vector<uint8_t>*, kNumEngineBlobDomains> tm_blobs{
              &mme_only, &tpc_only, &edma_unused};
          std::vector<AddrPatchTarget> tm_patches = {
              AddrPatchTarget{1, 0, 0, 4, PatchBlobKind::Mme},
              AddrPatchTarget{1, 256, 0, 4, PatchBlobKind::Tpc},
          };
          auto tm_bounds = build_slot_offset_bounds(2, tm_patches);
          CHECK(!tm_bounds[1].touches_edma);
          apply_addr_patches_atomic(tm_blobs, 1, kPmmu2m, tm_bounds[1], tm_patches);
          uint64_t m_val = 0, t_val = 0;
          std::memcpy(&m_val, mme_only.data(), 8);
          std::memcpy(&t_val, tpc_only.data(), 8);
          CHECK(m_val == kPmmu2m && t_val == kPmmu2m + 256u);

          // Shared TPC + EDMA PatchSlot MUST reject Host PMMU atomically (neither blob touched!).
          std::vector<uint8_t> mix_mme(16, 0x11);
          std::vector<uint8_t> mix_tpc(16, 0x22);
          std::vector<uint8_t> mix_edma(16, 0x33);
          std::array<std::vector<uint8_t>*, kNumEngineBlobDomains> mix_blobs{
              &mix_mme, &mix_tpc, &mix_edma};
          std::vector<AddrPatchTarget> mix_patches = {
              AddrPatchTarget{1, 0, 0, 4, PatchBlobKind::Tpc},
              AddrPatchTarget{1, 512, 0, 4, PatchBlobKind::Edma},
          };
          auto mix_bounds = build_slot_offset_bounds(2, mix_patches);
          CHECK(mix_bounds[1].touches_edma);
          const auto snap_tpc = mix_tpc;
          const auto snap_edma = mix_edma;
          CHECK(expect_throws([&]() {
            apply_addr_patches_atomic(mix_blobs, 1, kPmmu2m, mix_bounds[1], mix_patches);
          }));
          CHECK(mix_tpc == snap_tpc && mix_edma == snap_edma);
        }

        // Per-PatchSlot congruence alignment contracts: merging, conflicts, signed offsets,
        // and atomic rejection before mutating blobs.
        {
          auto expect_throws = [](auto&& fn) -> bool {
            try {
              fn();
            } catch (const std::invalid_argument&) {
              return true;
            }
            return false;
          };

          CHECK(is_power_of_two_u64(1ull) && is_power_of_two_u64(256ull));
          CHECK(!is_power_of_two_u64(0ull) && !is_power_of_two_u64(3ull) && !is_power_of_two_u64(192ull));
          CHECK(expect_throws([]() { (void)make_slot_alignment(0, 0); }));
          CHECK(expect_throws([]() { (void)make_slot_alignment(0, 24); }));

          // Unconstrained -> 256B at offset 0 -> base % 256 == 0.
          SlotAlignmentConstraint c{};
          CHECK(merge_slot_alignment(c, make_slot_alignment(0, 256)));
          CHECK(c.align == 256 && c.required_base_mod == 0);
          // Compatible weaker constraint (16B at offset 64) keeps stronger 256B.
          CHECK(merge_slot_alignment(c, make_slot_alignment(64, 16)));
          CHECK(c.align == 256 && c.required_base_mod == 0);
          // Compatible same alignment at offset +512 and -256 and INT64_MIN (zero UB!).
          CHECK(merge_slot_alignment(c, make_slot_alignment(512, 256)));
          CHECK(merge_slot_alignment(c, make_slot_alignment(-256, 256)));
          CHECK(merge_slot_alignment(c, make_slot_alignment(std::numeric_limits<int64_t>::min(), 256)));
          // Conflicting offset +4 on same PatchSlot fails cleanly without mutating `c`.
          CHECK(!merge_slot_alignment(c, make_slot_alignment(4, 256)));
          CHECK(c.align == 256 && c.required_base_mod == 0);
          CHECK(!merge_slot_alignment(c, make_slot_alignment(-4, 16)));
          CHECK(c.align == 256 && c.required_base_mod == 0);

          // Non-zero congruence: offset +4 mod 16 => base % 16 == 12; strengthened by
          // offset +20 mod 256 => base % 256 == 236 (236 % 16 == 12, compatible!).
          SlotAlignmentConstraint c2{};
          CHECK(merge_slot_alignment(c2, make_slot_alignment(4, 16)));
          CHECK(c2.align == 16 && c2.required_base_mod == 12);
          CHECK(merge_slot_alignment(c2, make_slot_alignment(20, 256)));
          CHECK(c2.align == 256 && c2.required_base_mod == 236);
          CHECK(addr_satisfies_alignment(0x100000ull + 236ull, c2));
          CHECK(!addr_satisfies_alignment(0x100000ull, c2));
          validate_addr_slot_alignment(0x100000ull + 236ull, c2);
          CHECK(expect_throws([&]() { validate_addr_slot_alignment(0x100000ull, c2); }));

          // Negative offset -4 mod 256 => base % 256 == 4.
          const auto cneg = make_slot_alignment(-4, 256);
          CHECK(cneg.align == 256 && cneg.required_base_mod == 4);
          validate_addr_slot_alignment(0x200004ull, cneg);
          CHECK(expect_throws([&]() { validate_addr_slot_alignment(0x200000ull, cneg); }));
        }

        // ---------------------------------------------------------------------
        // Calibrated Multi-Engine Profiler, Roofline, and Fork-Join Overlap Tests
        // ---------------------------------------------------------------------
        {
          auto near_eq = [](double a, double b, double tol = 1e-3) {
            return std::fabs(a - b) <= tol;
          };

          // 1. SRAM exclusion + strided logical bytes + sparse pool hint accounting.
          constexpr uint64_t kSramBase = 0x10000000ull;
          constexpr uint64_t kSramSize = 48ull * 1024ull * 1024ull;
          constexpr uint64_t kHbmBase = 0x1000000000ull;
          CHECK(is_sram_ref(AddrRef(kSramBase + 4096ull), kSramBase, kSramSize));
          CHECK(!is_sram_ref(AddrRef(kHbmBase), kSramBase, kSramSize));
          CHECK(!is_sram_ref(AddrRef(kSramBase, 1u, 1u, 0ll), kSramBase, kSramSize));

          // Mixed SRAM/HBM GEMM: A in SRAM (excluded), B in HBM (included), C in HBM (accumulate=2x).
          GemmParams gp_bf16{};
          gp_bf16.addr_a = AddrRef(kSramBase + 1024ull);
          gp_bf16.addr_b = AddrRef(kHbmBase + 0x100000ull);
          gp_bf16.addr_c = AddrRef(kHbmBase + 0x200000ull);
          gp_bf16.M = 128; gp_bf16.N = 256; gp_bf16.K = 512;
          gp_bf16.dtype_in = DType::BF16; gp_bf16.dtype_out = DType::FP32;
          gp_bf16.accumulate = true;
          const HwWorkMetrics w_bf16 = compute_gemm_work(gp_bf16, kSramBase, kSramSize);
          CHECK(w_bf16.bf16_flops == 2ull * 128ull * 256ull * 512ull);
          CHECK(w_bf16.fp8_flops == 0ull);
          CHECK(w_bf16.mme_hbm_bytes == (512ull * 256ull * 2ull) + (128ull * 256ull * 4ull * 2ull));

          // FP8 GEMM with broadcast B (batch=4, stride_b=0): B counted once.
          GemmParams gp_fp8{};
          gp_fp8.addr_a = AddrRef(kHbmBase);
          gp_fp8.addr_b = AddrRef(kHbmBase + 0x1000000ull);
          gp_fp8.addr_c = AddrRef(kSramBase + 4096ull);
          gp_fp8.M = 64; gp_fp8.N = 512; gp_fp8.K = 1024;
          gp_fp8.batch = 4; gp_fp8.stride_a = 64 * 1024; gp_fp8.stride_b = 0;
          gp_fp8.dtype_in = DType::FP8_143; gp_fp8.dtype_out = DType::BF16;
          const HwWorkMetrics w_fp8 = compute_gemm_work(gp_fp8, kSramBase, kSramSize);
          CHECK(w_fp8.bf16_flops == 0ull);
          CHECK(w_fp8.fp8_flops == 2ull * 4ull * 64ull * 512ull * 1024ull);
          CHECK(w_fp8.mme_hbm_bytes == (4ull * 64ull * 1024ull) + (1024ull * 512ull));

          // TPC HBM bytes: SRAM excluded, strided dense counts prod(dims), sparse hint overrides pool.
          std::vector<TensorDesc> tpc_tds = {
              make_contiguous_tensor_desc(AddrRef(kSramBase), DType::BF16, Access::Read, {1024u, 1024u}),  // SRAM -> 0
              make_strided_tensor_desc(AddrRef(kHbmBase), DType::BF16, Access::Read,
                                       {64u, 8u}, {1u, 100000u}),                                          // logical = 1024B
              make_contiguous_tensor_desc(AddrRef(kHbmBase + 0x10000ull), DType::BF16, Access::Read,
                                          {512u, 1000000u}).with_accessed_bytes(4096ull),                  // sparse -> 4096B
              make_contiguous_tensor_desc(AddrRef(kHbmBase + 0x20000ull), DType::FP32, Access::ReadWrite,
                                          {256u}),                                                         // RW -> 2*1024B
          };
          CHECK(compute_tpc_hbm_bytes(tpc_tds, kSramBase, kSramSize) == 1024ull + 4096ull + 2048ull);

          // EDMA HBM bytes: HBM->SRAM counts 1x, HBM->HBM counts 2x, SRAM->SRAM counts 0x.
          EdmaOpPlan p_h2s{AddrRef(kSramBase), AddrRef(kHbmBase), 1024u, 4u, 1024u, 1024u};
          EdmaOpPlan p_h2h{AddrRef(kHbmBase + 8192ull), AddrRef(kHbmBase), 1024u, 4u, 1024u, 1024u};
          EdmaOpPlan p_s2s{AddrRef(kSramBase + 8192ull), AddrRef(kSramBase), 1024u, 4u, 1024u, 1024u};
          CHECK(compute_edma_hbm_bytes(p_h2s, kSramBase, kSramSize) == 4096ull);
          CHECK(compute_edma_hbm_bytes(p_h2h, kSramBase, kSramSize) == 8192ull);
          CHECK(compute_edma_hbm_bytes(p_s2s, kSramBase, kSramSize) == 0ull);

          // 2. Serial baseline: 1 ms mixed BF16+FP8 MME + 1 ms TPC + 2 ms serial Comm.
          {
            std::vector<ProfSubmitInput> subs(3);
            // Sub 0: MME 1 ms (t=1000..2000us), BF16=216G (50% of 432T) + FP8=216.25G (25% of 865T)
            // => weighted MME kernel util = 75.0% in 1 ms; over 4 ms active = 18.75%!
            subs[0].host_submit_ns = 1'000'000ull;
            subs[0].hw_end_ns = 2'000'000ull;
            subs[0].hw_ts_resolved = true;
            subs[0].mme_ops = 1;
            subs[0].work.bf16_flops = 216'000'000'000ull;
            subs[0].work.fp8_flops = 216'250'000'000ull;
            subs[0].work.mme_hbm_bytes = 2'450'000'000ull;  // 2.45 GB
            // Sub 1: TPC 1 ms (t=2000..3000us), 1.225 GB HBM => 1225 GB/s
            subs[1].host_submit_ns = 1'500'000ull;
            subs[1].hw_end_ns = 3'000'000ull;
            subs[1].hw_ts_resolved = true;
            subs[1].tpc_ops = 1;
            subs[1].work.tpc_hbm_bytes = 1'225'000'000ull;
            // Sub 2: Serial Comm 2 ms (t=3000..5000us), 20 MB => 10 GB/s = 80 Gbps
            subs[2].host_submit_ns = 2'000'000ull;
            subs[2].hw_end_ns = 5'000'000ull;
            subs[2].hw_ts_resolved = true;
            subs[2].is_comm = true;
            subs[2].comm_bytes = 20'000'000ull;

            const ProfReport rep = analyze_prof_timeline({}, subs, 0u, 0u);
            CHECK(rep.total_active_ns == 4'000'000ull);
            CHECK(rep.compute_active_ns == 2'000'000ull);
            CHECK(rep.exposed_comm_ns == 2'000'000ull);
            CHECK(rep.roofline.serial_comm_count == 1u);
            CHECK(rep.roofline.overlapped_comm_count == 0u);
            CHECK(near_eq(rep.roofline.serial_comm_ms, 2.0));
            CHECK(near_eq(rep.roofline.overlap_compute_window_ms, 0.0));
            CHECK(near_eq(rep.roofline.mme_kernel_util_pct, 75.0, 1e-2));
            CHECK(near_eq(rep.roofline.mme_peak_util_pct, 18.75, 1e-2));
            CHECK(near_eq(rep.roofline.tpc_effective_hbm_gbs, 1225.0, 1e-2));
            // Total HBM = 3.675 GB in 4 ms => 918.75 GB/s => 37.5% of 2450 GB/s.
            CHECK(near_eq(rep.roofline.hbm_achieved_gbs, 918.75, 1e-2));
            CHECK(near_eq(rep.roofline.hbm_peak_util_pct, 37.5, 1e-2));
            CHECK(near_eq(rep.roofline.nic_effective_exposed_gbs, 10.0, 1e-2));
            CHECK(near_eq(rep.roofline.nic_effective_exposed_gbps, 80.0, 1e-2));
          }

          // 3. 100%-hidden Fork-Join Compute || Comm: exposed_comm == 0, overlap_window == 3 ms!
          {
            std::vector<ProfSubmitInput> subs(3);
            // Step 0: Pre-fork compute (1 ms: 1..2 ms)
            subs[0].host_submit_ns = 1'000'000ull;
            subs[0].hw_end_ns = 2'000'000ull;
            subs[0].hw_ts_resolved = true;
            subs[0].mme_ops = 1;
            subs[0].graph_step_idx = 0;
            subs[0].graph_replay_id = 1;
            // Step 1: Overlapped compute (3 ms: 2..5 ms) while Comm runs in background
            subs[1].host_submit_ns = 1'100'000ull;
            subs[1].hw_end_ns = 5'000'000ull;
            subs[1].hw_ts_resolved = true;
            subs[1].mme_ops = 2;
            subs[1].graph_step_idx = 2;
            subs[1].graph_replay_id = 1;
            // Step 2: Join barrier finishes immediately at 5.0 ms (comm finished during step 1!)
            subs[2].host_submit_ns = 1'200'000ull;
            subs[2].hw_end_ns = 5'000'000ull;
            subs[2].hw_ts_resolved = true;
            subs[2].is_comm = true;
            subs[2].comm_bytes = 30'000'000ull;
            subs[2].comm_has_fork = true;
            subs[2].comm_fork_submit_idx = 0;
            subs[2].graph_step_idx = 3;
            subs[2].graph_replay_id = 1;

            const ProfReport rep = analyze_prof_timeline({}, subs, 0u, 1u);
            CHECK(rep.total_active_ns == 4'000'000ull);
            CHECK(rep.compute_active_ns == 4'000'000ull);
            CHECK(rep.exposed_comm_ns == 0ull);
            CHECK(rep.roofline.overlapped_comm_count == 1u);
            CHECK(rep.roofline.serial_comm_count == 0u);
            CHECK(near_eq(rep.roofline.overlap_compute_window_ms, 3.0));
            CHECK(near_eq(rep.roofline.fork_to_join_span_ms, 3.0));
            CHECK(near_eq(rep.roofline.nic_effective_span_gbs, 10.0, 1e-2));
            CHECK(rep.graph_overlap_window_ns == 3'000'000ull);
            CHECK(rep.graph_exposed_comm_ns == 0ull);
            CHECK(rep.graph_overlapped_comm_steps == 1u);
            CHECK(rep.graph_serial_comm_steps == 0u);
          }

          // 4. Multiple concurrent Fork-Join comms overlapping the SAME compute segment:
          //    overlap_compute_window_ms MUST be the exact union (zero double-counting!).
          {
            std::vector<ProfSubmitInput> subs(5);
            // Sub 0: pre-fork compute (0..1 ms)
            subs[0].host_submit_ns = 1'000'000ull;
            subs[0].hw_end_ns = 2'000'000ull;
            subs[0].hw_ts_resolved = true;
            subs[0].mme_ops = 1;
            subs[0].graph_step_idx = 0;
            subs[0].graph_replay_id = 1;
            // Sub 1: compute A (2..4 ms, dur=2 ms) overlapped by BOTH Comm1 & Comm2
            subs[1].host_submit_ns = 1'000'000ull;
            subs[1].hw_end_ns = 4'000'000ull;
            subs[1].hw_ts_resolved = true;
            subs[1].mme_ops = 1;
            subs[1].graph_step_idx = 1;
            subs[1].graph_replay_id = 1;
            // Sub 2: Comm1 joins (forked after Sub 0, exposed tail 0.5 ms: 4..4.5 ms)
            subs[2].host_submit_ns = 1'000'000ull;
            subs[2].hw_end_ns = 4'500'000ull;
            subs[2].hw_ts_resolved = true;
            subs[2].is_comm = true;
            subs[2].comm_bytes = 10'000'000ull;
            subs[2].comm_has_fork = true;
            subs[2].comm_fork_submit_idx = 0;
            subs[2].graph_step_idx = 2;
            subs[2].graph_replay_id = 1;
            // Sub 3: compute B (4.5..5.5 ms, dur=1 ms) overlapped by Comm2 only
            subs[3].host_submit_ns = 1'000'000ull;
            subs[3].hw_end_ns = 5'500'000ull;
            subs[3].hw_ts_resolved = true;
            subs[3].tpc_ops = 1;
            subs[3].graph_step_idx = 3;
            subs[3].graph_replay_id = 1;
            // Sub 4: Comm2 joins (also forked after Sub 0, exposed tail 0.5 ms: 5.5..6.0 ms)
            subs[4].host_submit_ns = 1'000'000ull;
            subs[4].hw_end_ns = 6'000'000ull;
            subs[4].hw_ts_resolved = true;
            subs[4].is_comm = true;
            subs[4].comm_bytes = 20'000'000ull;
            subs[4].comm_has_fork = true;
            subs[4].comm_fork_submit_idx = 0;
            subs[4].graph_step_idx = 4;
            subs[4].graph_replay_id = 1;

            const ProfReport rep = analyze_prof_timeline({}, subs, 0u, 1u);
            // Total active = 1 + 2 + 0.5 + 1 + 0.5 = 5 ms; compute = 4 ms; exposed_comm = 1 ms.
            // Overlapped compute union = Sub 1 (2 ms) + Sub 3 (1 ms) = 3 ms (NOT 2 + 3 = 5 ms!).
            CHECK(rep.total_active_ns == 5'000'000ull);
            CHECK(rep.compute_active_ns == 4'000'000ull);
            CHECK(rep.exposed_comm_ns == 1'000'000ull);
            CHECK(rep.roofline.overlapped_comm_count == 2u);
            CHECK(near_eq(rep.roofline.overlapped_exposed_comm_ms, 1.0));
            CHECK(near_eq(rep.roofline.overlap_compute_window_ms, 3.0));
            CHECK(rep.graph_overlap_window_ns == 3'000'000ull);

            // Verify JSON structure contains calibrated roofline & overlap keys.
            const std::string js = format_prof_report_json(rep);
            CHECK(js.find("\"roofline\":") != std::string::npos);
            CHECK(js.find("\"peak_util_pct\":") != std::string::npos);
            CHECK(js.find("\"time_share_pct\":") != std::string::npos);
            CHECK(js.find("\"exposed_comm_hw_ms\":") != std::string::npos);
            CHECK(js.find("\"overlap_compute_window_ms\":") != std::string::npos);
          }

          // 5. P0-2 Honest HBM 3-state accounting + Graph MME kernel util + Direct physical NIC overlap.
          {
            // ExactHint(0) for unused dummy descriptors must yield 0 bytes (NOT dense descriptor).
            const std::vector<TensorDesc> dummy_tds = {
                make_contiguous_tensor_desc(AddrRef(kHbmBase), DType::BF16, Access::Read, {1024u, 64u})
                    .with_accessed_bytes(0ull),
                make_contiguous_tensor_desc(AddrRef(kHbmBase + 0x100000ull), DType::FP32, Access::Write, {64u}),
            };
            const TpcHbmWork w_exact0 = compute_tpc_hbm_work(dummy_tds, kSramBase, kSramSize);
            CHECK(!w_exact0.unknown);
            CHECK(w_exact0.bytes == 256ull);

            // DynamicUnknown on a 1M-row pool must NEVER substitute pool capacity!
            const std::vector<TensorDesc> dyn_pool_tds = {
                make_contiguous_tensor_desc(AddrRef(kHbmBase), DType::INT32, Access::Read, {64u, 1048576u})
                    .with_dynamic_unknown_bytes(),
                make_contiguous_tensor_desc(AddrRef(kHbmBase + 0x20000000ull), DType::FP32, Access::Write, {512u}),
            };
            const TpcHbmWork w_unk = compute_tpc_hbm_work(dyn_pool_tds, kSramBase, kSramSize);
            CHECK(w_unk.unknown);
            CHECK(w_unk.bytes == 0ull);

            // Pure-MME dispatch wrapped in a Graph scope + one DynamicUnknown TPC dispatch +
            // direct physical NIC intervals verifying exact length(C ∩ N) & length(N).
            std::vector<ProfScopeInput> sc(1);
            sc[0].name = "graph_replay";
            sc[0].category = ProfCategory::Graph;
            sc[0].host_begin_ns = 1'000'000ull;
            sc[0].host_end_ns = 5'000'000ull;

            std::vector<ProfSubmitInput> subs(3);
            // Sub 0: Pure-MME inside Graph scope (1..2 ms), BF16=216G => 50.0% MmeKernelUtil!
            subs[0].host_submit_ns = 1'000'000ull;
            subs[0].hw_end_ns = 2'000'000ull;
            subs[0].hw_ts_resolved = true;
            subs[0].leaf_scope_idx = 0;
            subs[0].mme_ops = 1;
            subs[0].work.bf16_flops = 216'000'000'000ull;
            subs[0].work.mme_hbm_bytes = 2'000'000'000ull;
            subs[0].work.known_hbm_ops = 1u;
            // Sub 1: DynamicUnknown TPC op (2..3 ms)
            subs[1].host_submit_ns = 1'100'000ull;
            subs[1].hw_end_ns = 3'000'000ull;
            subs[1].hw_ts_resolved = true;
            subs[1].leaf_scope_idx = 0;
            subs[1].tpc_ops = 1;
            subs[1].work.unknown_hbm_ops = 1u;
            // Sub 2: Comm Join (3..4 ms)
            subs[2].host_submit_ns = 1'200'000ull;
            subs[2].hw_end_ns = 4'000'000ull;
            subs[2].hw_ts_resolved = true;
            subs[2].is_comm = true;
            subs[2].comm_bytes = 20'000'000ull;

            // Physical NIC ran [1.5 ms, 4.0 ms] (2.5 ms active, overlapping [1.5, 3.0] = 1.5 ms of Compute!).
            std::vector<ProfCommHwIntervalInput> nic_ivs = {
                ProfCommHwIntervalInput{1'500'000ull, 4'000'000ull, 25'000'000ull, true},
            };

            const ProfReport rep = analyze_prof_timeline(sc, subs, 0u, 1u, nic_ivs);
            CHECK(!rep.roofline.hbm_accounting_complete);
            CHECK(rep.roofline.hbm_known_dispatches == 1u);
            CHECK(rep.roofline.hbm_unknown_dispatches == 1u);
            CHECK(rep.roofline.hbm_known_ops == 1u);
            CHECK(rep.roofline.hbm_unknown_ops == 1u);
            CHECK(near_eq(rep.roofline.hbm_coverage_pct, 50.0, 1e-2));
            CHECK(rep.roofline.hbm_necessary_bytes == 2'000'000'000ull);
            CHECK(near_eq(rep.roofline.hbm_achieved_gbs, 0.0));
            CHECK(near_eq(rep.roofline.hbm_peak_util_pct, 0.0));
            CHECK(near_eq(rep.roofline.mme_kernel_util_pct, 50.0, 1e-2));
            CHECK(rep.roofline.comm_hw_intervals_total == 1u);
            CHECK(rep.roofline.comm_hw_intervals_resolved == 1u);
            CHECK(near_eq(rep.roofline.nic_physical_active_ms, 2.5, 1e-3));
            CHECK(near_eq(rep.roofline.physical_overlap_ms, 1.5, 1e-3));
            CHECK(near_eq(rep.roofline.physical_overlap_pct, 60.0, 1e-2));
            CHECK(near_eq(rep.roofline.nic_physical_tx_gbs, 10.0, 1e-2));

            const std::string js = format_prof_report_json(rep);
            CHECK(js.find("\"accounting_complete\": false") != std::string::npos);
            CHECK(js.find("\"achieved_gbs\": null") != std::string::npos);
            CHECK(js.find("\"peak_util_pct\": null") != std::string::npos);
            CHECK(js.find("\"physical_overlap_ms\": 1.5000") != std::string::npos);
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // B2.1: Parameterized Dynamic Graph Slots & Variable-Length RDMA Empty-Op Contracts
  // ---------------------------------------------------------------------------
  {
    using namespace gaudirt::detail;

    // 1. EdmaBytesSlot empty-op completion contract (actual_bytes == 0) & non-zero parity.
    {
      const EdmaLinearWdDims d0 = compute_edma_linear_wd_dims(0u);
      CHECK(d0.grid_size0 == 0u);
      CHECK(d0.box_size0 == 1u);
      for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
        CHECK(d0.box_offset[e] == e);
        CHECK(d0.box_offset[e] >= d0.grid_size0);  // 0 bytes transferred on every engine
      }

      const uint32_t test_sizes[] = {1u, 127u, 128u, 639u, 640u, 4096u, 1'048'576u, 1024u * 1024u * 1024u};
      for (uint32_t sz : test_sizes) {
        const EdmaLinearWdDims d = compute_edma_linear_wd_dims(sz);
        EdmaOpPlan p{};
        p.row_bytes = sz;
        p.rows = 1u;
        p.is_2d = false;
        uint32_t ref_span = 0u;
        std::array<uint32_t, kEdmaComputeEngines> ref_src{}, ref_dst{};
        compute_edma_box_offsets(p, ref_span, ref_src, ref_dst);
        CHECK(d.grid_size0 == sz);
        CHECK(d.box_size0 == ref_span);
        for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
          CHECK(d.box_offset[e] == ref_src[e]);
        }
      }

      // Bounds validation: [0, max_bytes] accepted; max_bytes + 1 rejected.
      validate_edma_bytes_update(0u, 4096u, 1u);
      validate_edma_bytes_update(4096u, 4096u, 1u);
      bool threw_edma_oob = false;
      try {
        validate_edma_bytes_update(4097u, 4096u, 1u);
      } catch (const std::invalid_argument&) {
        threw_edma_oob = true;
      }
      CHECK(threw_edma_oob);
    }

    // 2. Variable-length collective offsets & CommSlices update bounds.
    {
      const size_t counts[8] = {8192u, 0u, 128u, 0u, 0u, 256u, 0u, 0u};
      size_t off[8]{}, len[8]{}, tot = 0u;
      compute_var_byte_offsets(8u, counts, 2u, off, len, tot, "test_var_off");
      CHECK(off[0] == 0u && len[0] == 16384u);
      CHECK(off[1] == 16384u && len[1] == 0u);
      CHECK(off[2] == 16384u && len[2] == 256u);
      CHECK(off[5] == 16640u && len[5] == 512u);
      CHECK(tot == 17152u);

      // Zero round: all zeros valid, total_bytes == 0.
      const size_t zeros[8]{};
      compute_var_byte_offsets(8u, zeros, 4u, off, len, tot, "test_var_zero");
      CHECK(tot == 0u);

      // Overflow rejection.
      const size_t bad[8] = {std::numeric_limits<size_t>::max(), 1u, 0u, 0u, 0u, 0u, 0u, 0u};
      bool threw_ovf = false;
      try {
        compute_var_byte_offsets(2u, bad, 2u, off, len, tot, "test_var_ovf");
      } catch (const std::invalid_argument&) {
        threw_ovf = true;
      }
      CHECK(threw_ovf);

      // CommSlices byte-unit update validation: [0, max] ok, > max throws, odd byte on unit=2 throws.
      const size_t max_s[8] = {1024u, 1024u, 512u, 512u, 0u, 0u, 0u, 0u};
      const size_t max_r[8] = {1024u, 256u, 512u, 512u, 0u, 0u, 0u, 0u};
      const size_t ok_s[8]  = {1024u, 0u, 256u, 0u, 0u, 0u, 0u, 0u};
      const size_t ok_r[8]  = {0u, 256u, 0u, 512u, 0u, 0u, 0u, 0u};
      validate_comm_slice_update(4u, max_s, max_r, ok_s, ok_r, "test_slice_ok", 1u);
      validate_comm_slice_update(4u, max_s, max_s, ok_s, nullptr, "test_slice_mirror", 2u);
      const size_t bad_r[8] = {0u, 257u, 0u, 0u, 0u, 0u, 0u, 0u};
      bool threw_slice_oob = false;
      try {
        validate_comm_slice_update(4u, max_s, max_r, ok_s, bad_r, "test_slice_oob", 1u);
      } catch (const std::invalid_argument&) {
        threw_slice_oob = true;
      }
      CHECK(threw_slice_oob);
      const size_t odd_s[8] = {1022u, 3u, 256u, 0u, 0u, 0u, 0u, 0u};
      bool threw_slice_align = false;
      try {
        validate_comm_slice_update(4u, max_s, max_s, odd_s, nullptr, "test_slice_align", 2u);
      } catch (const std::invalid_argument&) {
        threw_slice_align = true;
      }
      CHECK(threw_slice_align);
    }

    // 3. Variable-length RDMA WQE budget: all-zero, single-active-rank 8-way, sparse A2A_v, & overflow.
    {
      const int nlinks[8] = {3, 3, 3, 3, 3, 3, 3, 3};
      const uint32_t wq[8] = {2048u, 2048u, 2048u, 2048u, 2048u, 2048u, 2048u, 2048u};

      // (a) All-zero round -> exp_p1 == 0 MUST succeed (Phase 0 RTR + LongSO contract!).
      const size_t z[8]{};
      CHECK(validate_static_variable_wqe_budget("test_zero", 0u, 8u, z, z, nlinks, wq) == 0ull);
      CHECK(validate_static_variable_wqe_budget("test_zero", 7u, 8u, z, z, nlinks, wq) == 0ull);

      // (b) Single-active-rank asymmetric 8-way AllGatherV (rank 0 has 16 MiB, ranks 1..7 have 0 B):
      //     rank 0 TX to 7 peers (16 MiB striped across 3 links = 3 + 3 + 3 = 9 WQEs/peer -> 63 TX, 0 RX)
      //     rank 1 RX from rank 0 only (0 TX, 9 RX)
      size_t tx0[8]{}, rx0[8]{};
      for (uint32_t p = 1u; p < 8u; ++p) tx0[p] = 16u * 1024u * 1024u;
      const uint64_t exp_r0 = validate_static_variable_wqe_budget(
          "test_agv_r0", 0u, 8u, tx0, rx0, nlinks, wq);
      CHECK(exp_r0 == 7ull * count_striped_wqes(16u * 1024u * 1024u, 3));

      size_t tx1[8]{}, rx1[8]{};
      rx1[0] = 16u * 1024u * 1024u;
      const uint64_t exp_r1 = validate_static_variable_wqe_budget(
          "test_agv_r1", 1u, 8u, tx1, rx1, nlinks, wq);
      CHECK(exp_r1 == count_striped_wqes(16u * 1024u * 1024u, 3));

      // (c) Sparse AllToAllV: only rank 0 -> rank 1 sends 8 KiB; ranks 2..7 have exp_p1 == 0!
      size_t a2a_tx0[8]{}, a2a_rx0[8]{};
      a2a_tx0[1] = 8192u;
      CHECK(validate_static_variable_wqe_budget("test_a2av_r0", 0u, 8u, a2a_tx0, a2a_rx0, nlinks, wq) == 3ull);
      size_t a2a_tx1[8]{}, a2a_rx1[8]{};
      a2a_rx1[0] = 8192u;
      CHECK(validate_static_variable_wqe_budget("test_a2av_r1", 1u, 8u, a2a_tx1, a2a_rx1, nlinks, wq) == 3ull);
      CHECK(validate_static_variable_wqe_budget("test_a2av_r2", 2u, 8u, z, z, nlinks, wq) == 0ull);

      // (d) QP depth overflow rejected cleanly.
      const uint32_t tiny_wq[8] = {8u, 8u, 8u, 8u, 8u, 8u, 8u, 8u};
      bool threw_wq = false;
      try {
        (void)validate_static_variable_wqe_budget("test_wq_ovf", 0u, 8u, tx0, rx0, nlinks, tiny_wq);
      } catch (const std::invalid_argument&) {
        threw_wq = true;
      }
      CHECK(threw_wq);

      // (e) 15-bit GP SOB overflow (> 32767 WQEs) rejected cleanly.
      const uint32_t huge_wq[8] = {65536u, 65536u, 65536u, 65536u, 65536u, 65536u, 65536u, 65536u};
      size_t huge_tx[8]{};
      for (uint32_t p = 1u; p < 8u; ++p) huge_tx[p] = 16ull * 1024ull * 1024ull * 1024ull;
      bool threw_sob = false;
      try {
        (void)validate_static_variable_wqe_budget("test_sob_ovf", 0u, 8u, huge_tx, rx0, nlinks, huge_wq);
      } catch (const std::invalid_argument&) {
        threw_sob = true;
      }
      CHECK(threw_sob);
    }
  }

  // =========================================================================
  // D1.1 Pure-host Static-CQ Hardware Predication & CoreRange unit tests
  // =========================================================================
  {
    using namespace gaudirt;
    using namespace gaudirt::detail;

    // 1. PredicateRef validation: pred_id=0 unconditional, [3..31] valid, 1..2 & >=32 rejected.
    validate_predicate_ref(PredicateRef{}, "uncond");
    validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), 3u), "pred3");
    validate_predicate_ref(PredicateRef(AddrRef(0x1080ull), 31u), "pred31");
    validate_predicate_ref(PredicateRef(AddrRef(0ull, 1ull, 1u, 0ll), 4u), "patched");
    for (uint8_t bad_id : {uint8_t(1u), uint8_t(2u), uint8_t(32u), uint8_t(255u)}) {
      bool threw = false;
      try {
        validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), bad_id), "bad_id");
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    }
    // Unaligned or null fixed predicate line address rejected fail-fast.
    for (uint64_t bad_addr : {0ull, 0x1040ull, 0x1004ull}) {
      bool threw = false;
      try {
        validate_predicate_ref(PredicateRef(AddrRef(bad_addr), 3u), "bad_addr");
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    }

    // 2. CoreRange invariants & box distribution.
    CHECK(CoreRange().is_full());
    CHECK(CoreRange().count() == 24u);
    CHECK(CoreRange(0u, 12u).valid());
    CHECK(!CoreRange(0u, 12u).is_full());
    CHECK(!CoreRange(0u, 12u).overlaps(CoreRange(12u, 24u)));
    CHECK(CoreRange(0u, 13u).overlaps(CoreRange(12u, 24u)));
    CHECK(!CoreRange(12u, 12u).valid());
    CHECK(!CoreRange(12u, 25u).valid());

    TpcLaunchParams lp{};
    lp.grid = {2u, 6u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    auto boxes = compute_tpc_core_boxes(lp, CoreRange(12u, 24u));
    CHECK(boxes.size() == 12u);
    CHECK(boxes[0].core_id == 12u && boxes[0].tid_base[0] == 0u && boxes[0].tid_base[1] == 0u);
    CHECK(boxes[11].core_id == 23u && boxes[11].tid_base[0] == 1u && boxes[11].tid_base[1] == 5u);

    // Overflowing CoreRange capacity throws cleanly.
    bool threw_cap = false;
    try {
      (void)compute_tpc_core_boxes(lp, CoreRange(0u, 8u));
    } catch (const std::invalid_argument&) {
      threw_cap = true;
    }
    CHECK(threw_cap);

    // Two-box load balancing onto CoreRange(4, 14) (10 cores, grid=23 -> 3 cores of 3 + 7 cores of 2).
    TpcLaunchParams lp2{};
    lp2.grid = {23u, 1u, 1u, 1u, 1u};
    lp2.box = {3u, 1u, 1u, 1u, 1u};
    lp2.enable_two_boxes = true;
    lp2.two_box_dim = 0u;
    lp2.two_box_tpc_idx = 3u;
    auto boxes2 = compute_tpc_core_boxes(lp2, CoreRange(4u, 14u));
    CHECK(boxes2.size() == 10u);
    CHECK(boxes2[0].core_id == 4u && boxes2[0].tid_base[0] == 0u && boxes2[0].tid_size[0] == 3u);
    CHECK(boxes2[3].core_id == 7u && boxes2[3].tid_base[0] == 9u && boxes2[3].tid_size[0] == 2u);
    CHECK(boxes2[9].core_id == 13u && boxes2[9].tid_base[0] == 21u && boxes2[9].tid_size[0] == 2u);

    // 3. Complement PredicateRef validation & Gaudi2 FENCE3 LBW address mapping.
    validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), 3u, 4u), "comp_ok");
    {
      bool threw_same = false;
      try {
        validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), 5u, 5u), "comp_same");
      } catch (const std::invalid_argument&) {
        threw_same = true;
      }
      CHECK(threw_same);
      bool threw_uncond_comp = false;
      try {
        validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), 0u, 4u), "uncond_comp");
      } catch (const std::invalid_argument&) {
        threw_uncond_comp = true;
      }
      CHECK(threw_uncond_comp);
      bool threw_bad_comp = false;
      try {
        validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), 3u, 2u), "comp_reserved");
      } catch (const std::invalid_argument&) {
        threw_bad_comp = true;
      }
      CHECK(threw_bad_comp);
    }
    CHECK(tpc_static_fence3_addr(0u) == 0x1000007FFC00A2DCULL);
    CHECK(tpc_static_fence3_addr(5u) == 0x1000007FFC05A2DCULL);
    CHECK(tpc_static_fence3_addr(6u) == 0x1000007FFC20A2DCULL);
    CHECK(tpc_static_fence3_addr(23u) == 0x1000007FFC65A2DCULL);
    CHECK(mme_static_fence3_addr(0u) == 0x1000007FFC0CA2DCULL);
    CHECK(mme_static_fence3_addr(1u) == 0x1000007FFC4CA2DCULL);

    // 4. Inline QMAN SOB/Fence DAG planner:
    //    (a) 32-stage double-buffered TPC -> MME -> TPC pipeline with comp_pred_id stays in 1 epoch.
    {
      std::vector<StaticPredOpSummary> pipe;
      for (uint32_t t = 0u; t < 32u; ++t) {
        const uint64_t line_va = 0x10000ull + (t / 14u) * 256ull;
        const uint8_t p = static_cast<uint8_t>(3u + 2u * (t % 14u));
        const PredicateRef pr(AddrRef(line_va), p, static_cast<uint8_t>(p + 1u));
        const size_t idx_g = pipe.size();
        StaticPredOpSummary g{};
        g.is_tpc = true; g.core_mask = 0xFFFFFFu; g.signal_delta = 24u; g.predicate = pr;
        if (t >= 2u) g.hazard_preds.push_back((t - 2u) * 3u + 1u);  // WAR on slot k_sram[t%2] after MME(t-2)
        pipe.push_back(std::move(g));

        StaticPredOpSummary m{};
        m.is_tpc = false; m.core_mask = 0x3u; m.signal_delta = 2u; m.predicate = pr;
        m.hazard_preds.push_back(idx_g);
        if (t >= 2u) m.hazard_preds.push_back((t - 2u) * 3u + 2u);  // WAR on dots_sram[t%2] after reduce(t-2)
        pipe.push_back(std::move(m));

        StaticPredOpSummary r{};
        r.is_tpc = true; r.core_mask = 0xFFFFFFu; r.signal_delta = 24u; r.predicate = pr;
        r.hazard_preds.push_back(idx_g + 1u);
        if (t >= 1u) r.hazard_preds.push_back((t - 1u) * 3u + 2u);  // RAW/WAW on running topk buffer
        pipe.push_back(std::move(r));
      }
      const auto dag = plan_static_pred_inline_dag(pipe);
      CHECK(dag.epochs.size() == 1u);
      CHECK(dag.epochs[0].num_pipe_sobs_used == 95u);
      // Dedicated 1-SOB-per-producer: zero SOB sharing across producers!
      std::vector<uint8_t> seen_slots(kStaticNumPipeSobs, 0u);
      for (const auto& sp : dag.ops) {
        if (sp.signal_sob_slot >= 0) {
          CHECK(seen_slots[static_cast<size_t>(sp.signal_sob_slot)] == 0u);
          seen_slots[static_cast<size_t>(sp.signal_sob_slot)] = 1u;
        }
      }
      // Same-pred producer gather(0) -> MME(0) has NO cross-pred consumers, so emit_comp_signal==false!
      CHECK(dag.ops[0].signal_sob_slot == 0 && !dag.ops[0].emit_comp_signal);
      // Same-pred tail coalescing redirects gather(2)'s WAR from MME(0) to reduce(0) (which
      // strictly precedes gather(2) on the same 24 TPC cores), so MME(0) omits comp_pred_id
      // and reduce(0) serves as the single cross-pred barrier for tile 0!
      CHECK(dag.ops[1].signal_sob_slot == 1 && !dag.ops[1].emit_comp_signal);
      CHECK(dag.ops[2].signal_sob_slot == 2 && dag.ops[2].emit_comp_signal);
      CHECK(dag.ops[1].waits.size() == 1u && dag.ops[1].waits[0].target == 24u);
      CHECK(dag.ops[2].waits.size() == 1u && dag.ops[2].waits[0].target == 2u);
    }
    //    (b) Same-predicate without comp_pred_id still fuses in 1 epoch (dedicated same-pred SOB),
    //        while cross-predicate without comp_pred_id splits into 2 safe hard-barrier epochs!
    {
      std::vector<StaticPredOpSummary> ops;
      StaticPredOpSummary a{};
      a.is_tpc = true; a.core_mask = 0xFFFFFFu; a.signal_delta = 24u;
      a.predicate = PredicateRef(AddrRef(0x1000ull), 3u);  // NO complement!
      ops.push_back(a);
      StaticPredOpSummary b{};
      b.is_tpc = false; b.core_mask = 0x3u; b.signal_delta = 2u;
      b.predicate = PredicateRef(AddrRef(0x1000ull), 3u);  // SAME pred
      b.hazard_preds = {0u};
      ops.push_back(b);
      StaticPredOpSummary c{};
      c.is_tpc = true; c.core_mask = 0xFFFFFFu; c.signal_delta = 24u;
      c.predicate = PredicateRef(AddrRef(0x1000ull), 4u);  // DIFFERENT pred -> must hard-split!
      c.hazard_preds = {1u};
      ops.push_back(c);

      const auto dag = plan_static_pred_inline_dag(ops);
      CHECK(dag.epochs.size() == 2u);
      CHECK(dag.ops[0].epoch_id == 0u && dag.ops[1].epoch_id == 0u && dag.ops[2].epoch_id == 1u);
      CHECK(dag.ops[0].signal_sob_slot == 0);
      CHECK(!dag.ops[0].emit_comp_signal);
      CHECK(dag.ops[1].waits.size() == 1u && dag.ops[1].waits[0].target == 24u);
      CHECK(dag.ops[2].waits.empty());
    }
    //    (c) Predicate-line producer owns its own exclusive SOB (slot 0, target=1), never shared
    //        with later data producers, and transitive same-pred pruning keeps waits minimal!
    {
      std::vector<StaticPredOpSummary> pipe;
      // Op 0: 1-core unconditional pred_prep -> slot 0, target 1.
      {
        StaticPredOpSummary prep{};
        prep.is_tpc = true; prep.core_mask = 0x1u; prep.signal_delta = 1u;
        pipe.push_back(prep);
      }
      // 3 stages of (gather, MME, reduce) sharing single SRAM slot.
      for (uint32_t t = 0u; t < 3u; ++t) {
        const uint8_t p = static_cast<uint8_t>(3u + 2u * t);
        const PredicateRef pr(AddrRef(0x10000ull), p, static_cast<uint8_t>(p + 1u));
        const size_t g_idx = pipe.size();
        StaticPredOpSummary g{};
        g.is_tpc = true; g.core_mask = 0xFFFFFFu; g.signal_delta = 24u; g.predicate = pr;
        g.hazard_preds.push_back(0u);
        g.pred_line_preds.push_back(0u);
        for (uint32_t pt = 0u; pt < t; ++pt) {
          g.hazard_preds.push_back(1u + pt * 3u + 0u);  // gather(pt) - pruned by reduce(pt)!
          g.hazard_preds.push_back(1u + pt * 3u + 1u);  // MME(pt)    - pruned by reduce(pt)!
          g.hazard_preds.push_back(1u + pt * 3u + 2u);  // reduce(pt) - kept!
        }
        pipe.push_back(g);

        StaticPredOpSummary m{};
        m.is_tpc = false; m.core_mask = 0x3u; m.signal_delta = 2u; m.predicate = pr;
        m.hazard_preds.push_back(0u);
        m.pred_line_preds.push_back(0u);
        m.hazard_preds.push_back(g_idx);
        pipe.push_back(m);

        StaticPredOpSummary r{};
        r.is_tpc = true; r.core_mask = 0xFFFFu; r.signal_delta = 16u; r.predicate = pr;
        r.hazard_preds.push_back(0u);
        r.pred_line_preds.push_back(0u);
        r.hazard_preds.push_back(g_idx + 1u);
        pipe.push_back(r);
      }
      const auto dag = plan_static_pred_inline_dag(pipe);
      CHECK(dag.epochs.size() == 1u);
      CHECK(dag.ops[0].signal_sob_slot == 0);
      CHECK(dag.ops[4].signal_sob_slot > 0 && dag.ops[4].signal_sob_slot != dag.ops[0].signal_sob_slot);
      // Same-pred gather/MME omit comp_pred_id (pruned by reduce!); cross-pred reduce emits it!
      CHECK(!dag.ops[1].emit_comp_signal && !dag.ops[2].emit_comp_signal && dag.ops[3].emit_comp_signal);
      // Op 5 = stage 1 MME waits on slot 0 (target=1, before_pred_load) AND Op 4's exclusive slot (target=24, after pred).
      bool saw_before_1 = false;
      bool saw_after_24 = false;
      for (const auto& w : dag.ops[5].waits) {
        if (w.sob_slot == 0u && w.before_pred_load && w.target == 1u) saw_before_1 = true;
        if (w.sob_slot == static_cast<uint8_t>(dag.ops[4].signal_sob_slot) &&
            !w.before_pred_load && w.target == 24u) {
          saw_after_24 = true;
        }
      }
      CHECK(saw_before_1 && saw_after_24);
    }
    //    (d) Same-single-core pred_line producer -> consumer MUST NOT be elided by
    //        static_ops_same_single_tpc_core because QMAN PACKET_LOAD_AND_EXE fetches
    //        pred_line outside the TPC pipeline and requires full SOB write completion!
    {
      std::vector<StaticPredOpSummary> same_core(2u);
      same_core[0].is_tpc = true;
      same_core[0].core_mask = 0x1u;
      same_core[0].signal_delta = 1u;

      same_core[1].is_tpc = true;
      same_core[1].core_mask = 0x1u;
      same_core[1].signal_delta = 1u;
      same_core[1].predicate = PredicateRef(AddrRef(0x10000ull), 7u, 8u);
      same_core[1].hazard_preds.push_back(0u);
      same_core[1].pred_line_preds.push_back(0u);

      const auto dag = plan_static_pred_inline_dag(same_core);
      CHECK(dag.epochs.size() == 1u);
      CHECK(dag.ops[0].signal_sob_slot == 0);
      CHECK(dag.ops[1].waits.size() == 1u);
      CHECK(dag.ops[1].waits[0].sob_slot == 0u &&
            dag.ops[1].waits[0].target == 1u &&
            dag.ops[1].waits[0].before_pred_load);
    }
    //    (e) Cross-predicate Hasse transitive reduction prevents O(N^2) wait explosion across
    //        32-stage multi-predicate 2-slot Ping-Pong while keeping same-pred inner ops
    //        free of unnecessary comp_pred_id signals!
    {
      std::vector<StaticPredOpSummary> pp;
      for (uint32_t t = 0u; t < 32u; ++t) {
        const uint64_t line_va = 0x10000ull + (t / 14u) * 256ull;
        const uint8_t p = static_cast<uint8_t>(3u + 2u * (t % 14u));
        const PredicateRef pr(AddrRef(line_va), p, static_cast<uint8_t>(p + 1u));
        const size_t idx_d = pp.size();
        StaticPredOpSummary d{};
        d.is_tpc = true; d.core_mask = 0xFFFFFFu; d.signal_delta = 24u; d.predicate = pr;
        for (uint32_t pt = t & 1u; pt < t; pt += 2u) {
          d.hazard_preds.push_back(pt * 2u + 0u);  // prior deq on same slot
          d.hazard_preds.push_back(pt * 2u + 1u);  // prior mme on same slot
        }
        pp.push_back(std::move(d));

        StaticPredOpSummary m{};
        m.is_tpc = false; m.core_mask = 0x3u; m.signal_delta = 2u; m.predicate = pr;
        for (uint32_t pt = t & 1u; pt < t; pt += 2u) {
          m.hazard_preds.push_back(pt * 2u + 0u);
        }
        m.hazard_preds.push_back(idx_d);
        pp.push_back(std::move(m));
      }
      const auto dag = plan_static_pred_inline_dag(pp);
      CHECK(dag.epochs.size() == 1u);
      size_t max_w = 0u;
      for (const auto& sp : dag.ops) {
        if (sp.waits.size() > max_w) max_w = sp.waits.size();
      }
      CHECK(max_w <= 2u);
      for (uint32_t t = 0u; t < 32u; ++t) {
        CHECK(!dag.ops[t * 2u].emit_comp_signal);
      }
      for (uint32_t t = 0u; t < 30u; ++t) {
        CHECK(dag.ops[t * 2u + 1u].emit_comp_signal);
      }
    }
    //    (f) Mutually-exclusive predicate groups (group_pred_id / group_comp_pred_id):
    //        - Validation rejects invalid group IDs / collisions.
    //        - 17-tile 5-bucket compacted pipeline stays in 1 SINGLE epoch, allocates ONE shared
    //          SOB per 5-bucket MME group, emits ZERO comp_pred on inner gather/MME ops, and
    //          deduplicates reduce's waits on all 5 buckets down to 1 single predicated wait!
    //        - Cross-predicate consumer directly on a mutex group sets emit_comp_signal ONLY on
    //          the final member of the group (emitting group_comp_pred_id once).
    {
      auto expect_throw = [](const PredicateRef& pr, const char* tag) -> bool {
        try {
          validate_predicate_ref(pr, tag);
        } catch (const std::invalid_argument&) {
          return true;
        }
        return false;
      };
      CHECK(expect_throw(PredicateRef(AddrRef(0x1000ull), 0u, 0u, 3u, 4u), "uncond_group"));
      CHECK(expect_throw(PredicateRef(AddrRef(0x1000ull), 5u, 6u, 0u, 4u), "group_comp_no_group"));
      CHECK(expect_throw(PredicateRef(AddrRef(0x1000ull), 5u, 6u, 5u, 4u), "group_eq_pred"));
      CHECK(expect_throw(PredicateRef(AddrRef(0x1000ull), 5u, 6u, 2u, 4u), "group_reserved"));
      CHECK(expect_throw(PredicateRef(AddrRef(0x1000ull), 5u, 6u, 3u, 3u), "group_comp_eq_group"));
      validate_predicate_ref(PredicateRef(AddrRef(0x1000ull), 5u, 6u, 3u, 4u), "valid_group");

      std::vector<StaticPredOpSummary> pipe;
      {
        StaticPredOpSummary prep{};
        prep.is_tpc = true; prep.core_mask = 0x1u; prep.signal_delta = 1u;
        pipe.push_back(prep);
      }
      // 17 tiles of gather(P_t) -> 5 mutually-exclusive MME buckets(group=P_t) -> reduce(P_t) -> merge(P_t)
      // sharing 1 SRAM slot (like B=16 128K compacted paged_weighted_score_topk).
      std::vector<size_t> tile_g(17u), tile_m0(17u), tile_r(17u), tile_mg(17u);
      for (uint32_t t = 0u; t < 17u; ++t) {
        const uint32_t li = (t < 2u) ? 0u : (1u + (t - 2u) / 2u);
        const uint32_t p0 = (t < 2u) ? (2u + t * 6u) : (((t - 2u) % 2u) * 6u);
        const AddrRef line(0x20000ull + static_cast<uint64_t>(li) * 256ull);
        const uint8_t grp_p = static_cast<uint8_t>(3u + 2u * p0);
        const uint8_t grp_c = static_cast<uint8_t>(grp_p + 1u);
        const PredicateRef pr_any(line, grp_p, grp_c);

        tile_g[t] = pipe.size();
        StaticPredOpSummary g{};
        g.is_tpc = true; g.core_mask = 0xFFFFFFu; g.signal_delta = 24u; g.predicate = pr_any;
        g.hazard_preds.push_back(0u);
        g.pred_line_preds.push_back(0u);
        if (t > 0u) g.hazard_preds.push_back(tile_r[t - 1u]);
        pipe.push_back(g);

        tile_m0[t] = pipe.size();
        for (uint32_t bi = 0u; bi < 5u; ++bi) {
          const uint8_t bp = static_cast<uint8_t>(3u + 2u * (p0 + 1u + bi));
          StaticPredOpSummary m{};
          m.is_tpc = false; m.core_mask = 0x3u; m.signal_delta = 2u;
          m.predicate = PredicateRef(line, bp, static_cast<uint8_t>(bp + 1u), grp_p, grp_c);
          m.hazard_preds.push_back(0u);
          m.pred_line_preds.push_back(0u);
          m.hazard_preds.push_back(tile_g[t]);
          if (t > 0u) m.hazard_preds.push_back(tile_r[t - 1u]);
          pipe.push_back(m);
        }

        tile_r[t] = pipe.size();
        StaticPredOpSummary r{};
        r.is_tpc = true; r.core_mask = 0xFFFFFFu; r.signal_delta = 24u; r.predicate = pr_any;
        r.hazard_preds.push_back(0u);
        r.pred_line_preds.push_back(0u);
        r.hazard_preds.push_back(tile_g[t]);
        for (uint32_t bi = 0u; bi < 5u; ++bi) r.hazard_preds.push_back(tile_m0[t] + bi);
        if (t > 0u) r.hazard_preds.push_back(tile_mg[t - 1u]);
        pipe.push_back(r);

        tile_mg[t] = pipe.size();
        StaticPredOpSummary mg{};
        mg.is_tpc = true; mg.core_mask = 0xFFFFFFu; mg.signal_delta = 24u; mg.predicate = pr_any;
        mg.hazard_preds.push_back(0u);
        mg.pred_line_preds.push_back(0u);
        mg.hazard_preds.push_back(tile_r[t]);
        pipe.push_back(mg);
      }
      // Finalize op on pred_any_scored (pair 1 on line 0).
      {
        StaticPredOpSummary fin{};
        fin.is_tpc = true; fin.core_mask = 0xFFFFu; fin.signal_delta = 16u;
        fin.predicate = PredicateRef(AddrRef(0x20000ull), 5u, 6u);
        fin.hazard_preds.push_back(0u);
        fin.pred_line_preds.push_back(0u);
        fin.hazard_preds.push_back(tile_mg[16u]);
        pipe.push_back(fin);
      }

      const auto dag = plan_static_pred_inline_dag(pipe);
      CHECK(dag.epochs.size() == 1u);
      CHECK(dag.epochs[0].num_pipe_sobs_used <= 72u);
      for (uint32_t t = 0u; t < 17u; ++t) {
        const int16_t grp_slot = dag.ops[tile_m0[t]].signal_sob_slot;
        CHECK(grp_slot >= 0);
        for (uint32_t bi = 0u; bi < 5u; ++bi) {
          CHECK(dag.ops[tile_m0[t] + bi].signal_sob_slot == grp_slot);
          CHECK(!dag.ops[tile_m0[t] + bi].emit_comp_signal);
        }
        CHECK(!dag.ops[tile_g[t]].emit_comp_signal);
        // Same-predicate tail coalescing redirects G(t+1)'s WAR from R(t) to Mg(t), so R(t)
        // emits ZERO comp_pred writes and ONLY Mg(t) serves as the single tile barrier!
        CHECK(!dag.ops[tile_r[t]].emit_comp_signal);
        CHECK(dag.ops[tile_mg[t]].emit_comp_signal);
        // reduce(t) waits on pred_line(0) + ONE deduplicated wait on grp_slot (+ prev tile mg)!
        int grp_wait_cnt = 0;
        for (const auto& w : dag.ops[tile_r[t]].waits) {
          if (w.sob_slot == static_cast<uint8_t>(grp_slot)) {
            ++grp_wait_cnt;
            CHECK(w.target == 2u && !w.unconditional && !w.before_pred_load);
          }
        }
        CHECK(grp_wait_cnt == 1);
      }

      // Direct cross-predicate consumer on a 3-member mutex group: ONLY last member emits comp!
      std::vector<StaticPredOpSummary> xgrp;
      const AddrRef xline(0x30000ull);
      for (uint32_t bi = 0u; bi < 3u; ++bi) {
        StaticPredOpSummary m{};
        m.is_tpc = false; m.core_mask = 0x3u; m.signal_delta = 2u;
        m.predicate = PredicateRef(xline, static_cast<uint8_t>(5u + 2u * bi),
                                   static_cast<uint8_t>(6u + 2u * bi), 3u, 4u);
        xgrp.push_back(m);
      }
      {
        StaticPredOpSummary post{};
        post.is_tpc = true; post.core_mask = 0x1u; post.signal_delta = 1u;
        post.hazard_preds = {0u, 1u, 2u};
        xgrp.push_back(post);
      }
      const auto xdag = plan_static_pred_inline_dag(xgrp);
      CHECK(xdag.epochs.size() == 1u);
      CHECK(xdag.epochs[0].num_pipe_sobs_used == 1u);
      CHECK(xdag.ops[0].signal_sob_slot == 0 && !xdag.ops[0].emit_comp_signal);
      CHECK(xdag.ops[1].signal_sob_slot == 0 && !xdag.ops[1].emit_comp_signal);
      CHECK(xdag.ops[2].signal_sob_slot == 0 && xdag.ops[2].emit_comp_signal &&
            xdag.ops[2].comp_pred_id == 4u);
      CHECK(xdag.ops[3].waits.size() == 1u &&
            xdag.ops[3].waits[0].sob_slot == 0u &&
            xdag.ops[3].waits[0].target == 2u &&
            xdag.ops[3].waits[0].unconditional);

      // Exact SOB credit simulator for any planned StaticPredDagPlan under a runtime predicate map.
      auto verify_sob_liveness = [](const std::vector<StaticPredOpSummary>& ops_in,
                                    const StaticPredDagPlan& plan,
                                    auto&& eval_p) -> bool {
        for (const auto& ep : plan.epochs) {
          std::vector<uint32_t> sob_val(kStaticNumPipeSobs, 0u);
          for (size_t i = ep.op_begin; i < ep.op_end; ++i) {
            const auto& sp = plan.ops[i];
            const bool op_runs = !ops_in[i].predicate.active() ||
                                 eval_p(ops_in[i].predicate.line, ops_in[i].predicate.pred_id);
            for (const auto& w : sp.waits) {
              const bool wait_runs = w.before_pred_load || w.unconditional || op_runs;
              if (wait_runs && sob_val[w.sob_slot] < w.target) {
                return false;  // Deadlock!
              }
            }
            if (sp.signal_sob_slot >= 0) {
              const size_t sl = static_cast<size_t>(sp.signal_sob_slot);
              if (op_runs) sob_val[sl] += ops_in[i].signal_delta;
              if (sp.emit_comp_signal && sp.comp_pred_id != 0u &&
                  eval_p(ops_in[i].predicate.line, sp.comp_pred_id)) {
                sob_val[sl] += ops_in[i].signal_delta;
              }
            }
          }
        }
        return true;
      };

      // (g) Asymmetric non-complement producer feeding only ONE member of a mutex group:
      //     P(0) feeds B(2) only (not A(1)); A(1), B(2) are mutex (group=3, comp=4); C(3) <- {A, B}.
      //     Planner pulls split back to A(1) so Epoch 0 = [P], Epoch 1 = [A, B, C] -> 0 deadlocks!
      for (int both : {1, 0}) {
        const AddrRef gl(0x40000ull);
        const AddrRef pl(0x50000ull);
        std::vector<StaticPredOpSummary> ops(4u);
        for (size_t i = 0u; i < 4u; ++i) {
          ops[i].is_tpc = (i == 0u || i == 3u);
          ops[i].core_mask = ops[i].is_tpc ? 1u : 3u;
          ops[i].signal_delta = ops[i].is_tpc ? 1u : 2u;
        }
        ops[0].predicate = PredicateRef(pl, 3u);                  // P: no complement
        ops[1].predicate = PredicateRef(gl, 5u, 0u, 3u, 4u);      // A: mutex group (3, comp 4)
        ops[2].predicate = PredicateRef(gl, 6u, 0u, 3u, 4u);      // B: mutex group (3, comp 4)
        if (both) ops[1].hazard_preds = {0u};
        ops[2].hazard_preds = {0u};
        ops[3].hazard_preds = {1u, 2u};
        const auto dag = plan_static_pred_inline_dag(ops);
        CHECK(dag.epochs.size() == 2u);
        CHECK(dag.ops[0].epoch_id == 0u);
        CHECK(dag.ops[1].epoch_id == 1u && dag.ops[2].epoch_id == 1u && dag.ops[3].epoch_id == 1u);
        for (int active_arm : {0, 1, 2}) {  // 0=none, 1=A, 2=B
          CHECK(verify_sob_liveness(ops, dag, [&](const AddrRef& l, uint8_t pid) {
            if (same_addr_ref(l, pl)) return pid == 3u;
            if (pid == 5u) return active_arm == 1;
            if (pid == 6u) return active_arm == 2;
            if (pid == 3u) return active_arm != 0;
            if (pid == 4u) return active_arm == 0;
            return false;
          }));
        }
      }

      // (h) Non-complement producer interleaved INSIDE a mutex group [A(0), P(1), B(2), C(3)]
      //     where B <- P: group cannot stay intact, cleanly degrades to individual predicates
      //     (C splits to hard barrier since B has comp_pred_id=0) -> 0 deadlocks!
      {
        const AddrRef gl(0x41000ull);
        const AddrRef pl(0x51000ull);
        std::vector<StaticPredOpSummary> ops(4u);
        ops[0].is_tpc = false; ops[0].core_mask = 3u; ops[0].signal_delta = 2u;
        ops[0].predicate = PredicateRef(gl, 5u, 0u, 3u, 4u);
        ops[1].is_tpc = true;  ops[1].core_mask = 1u; ops[1].signal_delta = 1u;
        ops[1].predicate = PredicateRef(pl, 3u);
        ops[2].is_tpc = false; ops[2].core_mask = 3u; ops[2].signal_delta = 2u;
        ops[2].predicate = PredicateRef(gl, 6u, 0u, 3u, 4u);
        ops[2].hazard_preds = {1u};
        ops[3].is_tpc = true;  ops[3].core_mask = 1u; ops[3].signal_delta = 1u;
        ops[3].hazard_preds = {0u, 2u};
        const auto dag = plan_static_pred_inline_dag(ops);
        CHECK(dag.epochs.size() == 3u);
        CHECK(dag.ops[0].epoch_id == 0u && dag.ops[1].epoch_id == 0u &&
              dag.ops[2].epoch_id == 1u && dag.ops[3].epoch_id == 2u);
        CHECK(dag.ops[3].waits.empty());
        for (int active_arm : {0, 1, 2}) {
          CHECK(verify_sob_liveness(ops, dag, [&](const AddrRef& l, uint8_t pid) {
            if (same_addr_ref(l, pl)) return pid == 3u;
            if (pid == 5u) return active_arm == 1;
            if (pid == 6u) return active_arm == 2;
            if (pid == 3u) return active_arm != 0;
            if (pid == 4u) return active_arm == 0;
            return false;
          }));
        }
      }

      // (i) Degraded group with individual comp_pred_id (9/10) emits individual comp_pred_id=10
      //     (NEVER group_comp_pred_id=4!), and interleaved consumer [A(0), C(1), B(2)] degrades safely!
      {
        const AddrRef gl(0x42000ull);
        const AddrRef pl(0x52000ull);
        std::vector<StaticPredOpSummary> ops(4u);
        ops[0].is_tpc = false; ops[0].core_mask = 3u; ops[0].signal_delta = 2u;
        ops[0].predicate = PredicateRef(gl, 5u, 9u, 3u, 4u);
        ops[1].is_tpc = true;  ops[1].core_mask = 1u; ops[1].signal_delta = 1u;
        ops[1].predicate = PredicateRef(pl, 3u);
        ops[2].is_tpc = false; ops[2].core_mask = 3u; ops[2].signal_delta = 2u;
        ops[2].predicate = PredicateRef(gl, 6u, 10u, 3u, 4u);
        ops[2].hazard_preds = {1u};
        ops[3].is_tpc = true;  ops[3].core_mask = 1u; ops[3].signal_delta = 1u;
        ops[3].hazard_preds = {0u, 2u};
        const auto dag = plan_static_pred_inline_dag(ops);
        CHECK(dag.epochs.size() == 2u);
        CHECK(dag.ops[2].emit_comp_signal && dag.ops[2].comp_pred_id == 10u);
        for (int active_arm : {0, 1, 2}) {
          CHECK(verify_sob_liveness(ops, dag, [&](const AddrRef& l, uint8_t pid) {
            if (same_addr_ref(l, pl)) return pid == 3u;
            if (pid == 5u) return active_arm == 1;
            if (pid == 9u) return active_arm != 1;
            if (pid == 6u) return active_arm == 2;
            if (pid == 10u) return active_arm != 2;
            if (pid == 3u) return active_arm != 0;
            if (pid == 4u) return active_arm == 0;
            return false;
          }));
        }

        // Interleaved consumer [A(0), C(1)<-A, B(2)]: degrades group so C never waits on future B!
        std::vector<StaticPredOpSummary> mid(3u);
        mid[0].is_tpc = false; mid[0].core_mask = 3u; mid[0].signal_delta = 2u;
        mid[0].predicate = PredicateRef(gl, 5u, 9u, 3u, 4u);
        mid[1].is_tpc = true;  mid[1].core_mask = 1u; mid[1].signal_delta = 1u;
        mid[1].hazard_preds = {0u};
        mid[2].is_tpc = false; mid[2].core_mask = 3u; mid[2].signal_delta = 2u;
        mid[2].predicate = PredicateRef(gl, 6u, 10u, 3u, 4u);
        const auto mdag = plan_static_pred_inline_dag(mid);
        CHECK(mdag.ops[0].emit_comp_signal && mdag.ops[0].comp_pred_id == 9u);
        for (int active_arm : {0, 1, 2}) {
          CHECK(verify_sob_liveness(mid, mdag, [&](const AddrRef&, uint8_t pid) {
            if (pid == 5u) return active_arm == 1;
            if (pid == 9u) return active_arm != 1;
            if (pid == 6u) return active_arm == 2;
            if (pid == 10u) return active_arm != 2;
            if (pid == 3u) return active_arm != 0;
            if (pid == 4u) return active_arm == 0;
            return false;
          }));
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 15. D1.2b: split_chunks_typed (BF16/FP32 including count < W) &
  //     emit_comm_reduce_2d_vliw direct Gaudi2 VLIW kernel validation
  // ---------------------------------------------------------------------------
  {
    std::printf("[15] D1.2b: split_chunks_typed & emit_comm_reduce_2d_vliw...\n");
    // (a) count < world_size (e.g. 1-element scalar FP32 allreduce on W=4)
    {
      size_t off[8]{}, len[8]{};
      detail::split_chunks_typed(/*count=*/1u, /*elem_bytes=*/4u, /*world_size=*/4u, off, len);
      CHECK(off[0] == 0u && len[0] == 4u &&
            off[1] == 4u && len[1] == 0u &&
            off[2] == 4u && len[2] == 0u &&
            off[3] == 4u && len[3] == 0u);
    }
    // (b) 128B-aligned large split for BF16 & FP32
    for (size_t eb : {size_t(2u), size_t(4u)}) {
      for (uint32_t ws = 2u; ws <= 8u; ++ws) {
        size_t off[8]{}, len[8]{};
        const size_t cnt = 131072u + 7u;
        detail::split_chunks_typed(cnt, eb, ws, off, len);
        size_t sum = 0u;
        for (uint32_t r = 0u; r < ws; ++r) {
          CHECK(off[r] == sum);
          CHECK((len[r] % eb) == 0u);
          if (r + 1u < ws) CHECK((len[r] % 128u) == 0u);
          sum += len[r];
        }
        CHECK(sum == cnt * eb);
      }
    }
    // (c) emit_comm_reduce_2d_vliw produces valid 32B-aligned raw .text for BF16 & FP32 (W=2..8)
    for (DType dt : {DType::BF16, DType::FP32}) {
      for (uint32_t ws = 2u; ws <= 8u; ++ws) {
        const auto code = detail::emit_comm_reduce_2d_vliw(dt, ws);
        CHECK(!code.empty() && (code.size() % 32u) == 0u);
      }
    }
    auto throws_inv = [](auto&& fn) -> bool {
      try {
        fn();
        return false;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };
    CHECK(throws_inv([] { (void)detail::emit_comm_reduce_2d_vliw(DType::INT32, 4u); }));
    CHECK(throws_inv([] { (void)detail::emit_comm_reduce_2d_vliw(DType::BF16, 1u); }));
    CHECK(throws_inv([] { (void)detail::emit_comm_reduce_2d_vliw(DType::FP32, 9u); }));
  }

  // ---------------------------------------------------------------------------
  // 16. Pitfall #35: 4 GiB static-CQ recipe window guard (`same_4g_window`)
  // ---------------------------------------------------------------------------
  {
    std::printf("[16] Pitfall #35: same_4g_window & require_same_4g_window...\n");
    CHECK(detail::same_4g_window(0x1001600700000000ull, 0u));
    CHECK(detail::same_4g_window(0x10016007ffff0000ull, 0x10000u));       // exact end 0x...ffffffff
    CHECK(!detail::same_4g_window(0x10016007ffff0000ull, 0x10001u));      // crosses +1 B into 0x10016008
    CHECK(!detail::same_4g_window(0x10016007fffdbd80ull, 24u * 7040u));   // Run 4a exact straddle
    CHECK(detail::same_4g_window(0x1001600800000000ull, 24u * 7040u));    // post-boundary retry
    CHECK(detail::same_4g_window(0x1001600200000000ull, 1ull << 32));     // exact full 4 GiB window
    CHECK(!detail::same_4g_window(0x1001600200000000ull, (1ull << 32) + 1u));
    CHECK(!detail::same_4g_window(UINT64_MAX - 15u, 32u));                // 64-bit wraparound
    detail::require_same_4g_window(0x1001600800000000ull, 65536u, "ok");
    bool threw = false;
    try {
      detail::require_same_4g_window(0x10016007fffea700ull, 168960u, "straddle");
    } catch (const std::logic_error&) {
      threw = true;
    }
    CHECK(threw);

    // PatchSlot 128B MME alignment contract: contracted PatchSlot must produce the exact
    // same activation count & descriptor words as a 128B-aligned fixed address.
    {
      GemmParams gp_fixed{};
      gp_fixed.addr_a = AddrRef(0x1001600200000000ull);
      gp_fixed.addr_b = AddrRef(0x1001600201000000ull);
      gp_fixed.addr_c = AddrRef(0x1001600202000000ull);
      gp_fixed.M = 4096u; gp_fixed.N = 128u; gp_fixed.K = 2048u;
      gp_fixed.dtype_in = DType::BF16; gp_fixed.dtype_out = DType::FP32;
      gp_fixed.trans_b = true;
      const auto lay_f = resolve_gemm_layout(gp_fixed);
      std::vector<MmeActivationPair> acts_fixed, acts_pat_unaligned, acts_pat_aligned;
      build_gemm_activations_into(gp_fixed, lay_f, acts_fixed);

      GemmParams gp_pat = gp_fixed;
      gp_pat.addr_a = AddrRef(0x1001600200000000ull, 1ull, 1u, 0ll);
      gp_pat.addr_b = AddrRef(0x1001600201000000ull, 1ull, 2u, 0ll);
      gp_pat.addr_c = AddrRef(0x1001600202000000ull, 1ull, 3u, 0ll);
      const auto lay_p = resolve_gemm_layout(gp_pat);
      build_gemm_activations_into(gp_pat, lay_p, acts_pat_unaligned, false, false);
      build_gemm_activations_into(gp_pat, lay_p, acts_pat_aligned, true, true);
      CHECK(acts_pat_unaligned.size() > acts_fixed.size());
      CHECK(acts_pat_aligned.size() == acts_fixed.size());
      for (size_t i = 0u; i < acts_fixed.size(); ++i) {
        CHECK(acts_pat_aligned[i].mme[0].words == acts_fixed[i].mme[0].words);
        CHECK(acts_pat_aligned[i].mme[1].words == acts_fixed[i].mme[1].words);
      }
    }
    // 17. E4: Three-state predicated MME FLOPs accounting (complete, resolved, unknown -> null)
    {
      std::printf("[17] E4: Three-state predicated MME FLOPs accounting...\n");
      // (a) Unresolved predicated MME ops -> flops_accounting_complete=false, null util (never false 0%)!
      detail::ProfSubmitInput s_unk{};
      s_unk.host_submit_ns = 1'000'000ull;
      s_unk.hw_end_ns = 2'000'000ull;  // 1.0 ms active
      s_unk.hw_ts_resolved = true;
      s_unk.mme_ops = 16u;
      s_unk.tpc_ops = 4u;
      s_unk.work.known_mme_ops = 0u;
      s_unk.work.predicated_unknown_mme_ops = 16u;
      s_unk.work.predicated_max_bf16_flops = 16ull * 1'000'000'000ull;  // 16 GFLOPs upper bound
      s_unk.work.unknown_hbm_ops = 20u;
      const auto rep_unk = detail::analyze_prof_timeline({}, {s_unk}, 0u, 1u);
      CHECK(!rep_unk.roofline.mme_flops_accounting_complete);
      CHECK(rep_unk.roofline.mme_predicated_unknown_ops == 16u);
      CHECK(rep_unk.roofline.mme_predicated_max_bf16_flops == 16ull * 1'000'000'000ull);
      CHECK(rep_unk.roofline.mme_known_lower_bound_tflops == 0.0);
      CHECK(rep_unk.roofline.mme_upper_bound_tflops > 15.9 &&
            rep_unk.roofline.mme_upper_bound_tflops < 16.1);
      const std::string j_unk = detail::format_prof_report_json(rep_unk);
      CHECK(j_unk.find("\"flops_accounting_complete\": false") != std::string::npos);
      CHECK(j_unk.find("\"achieved_tflops\": null") != std::string::npos);
      CHECK(j_unk.find("\"peak_util_pct\": null") != std::string::npos);
      CHECK(j_unk.find("\"mme_kernel_util_pct\": null") != std::string::npos);

      // (b) Resolved predicated MME ops (Pass-2 hardware snapshot): exact executed FLOPs, complete=true!
      detail::ProfSubmitInput s_res{};
      s_res.host_submit_ns = 1'000'000ull;
      s_res.hw_end_ns = 2'000'000ull;  // 1.0 ms active
      s_res.hw_ts_resolved = true;
      s_res.mme_ops = 16u;
      s_res.tpc_ops = 4u;
      s_res.work.known_mme_ops = 16u;
      s_res.work.predicated_executed_mme_ops = 4u;
      s_res.work.predicated_skipped_mme_ops = 12u;
      s_res.work.predicated_unknown_mme_ops = 0u;
      s_res.work.bf16_flops = 4ull * 10'800'000'000ull;  // 43.2 GFLOPs in 1 ms -> 43.2 TF = 10% BF16 peak
      const auto rep_res = detail::analyze_prof_timeline({}, {s_res}, 0u, 1u);
      CHECK(rep_res.roofline.mme_flops_accounting_complete);
      CHECK(rep_res.roofline.mme_predicated_executed_ops == 4u);
      CHECK(rep_res.roofline.mme_predicated_skipped_ops == 12u);
      CHECK(rep_res.roofline.mme_achieved_tflops > 43.1 &&
            rep_res.roofline.mme_achieved_tflops < 43.3);
      CHECK(rep_res.roofline.mme_peak_util_pct > 9.99 &&
            rep_res.roofline.mme_peak_util_pct < 10.01);
      const std::string j_res = detail::format_prof_report_json(rep_res);
      CHECK(j_res.find("\"flops_accounting_complete\": true") != std::string::npos);
      CHECK(j_res.find("\"achieved_tflops\": null") == std::string::npos);
      CHECK(j_res.find("\"peak_util_pct\": null") == std::string::npos);

      // (c) Missing hardware timestamp -> timing_complete=false, MUST NOT inflate utilization!
      detail::ProfSubmitInput s_ok{};
      s_ok.host_submit_ns = 1'000'000ull;
      s_ok.hw_end_ns = 2'000'000ull;  // 1.0 ms active
      s_ok.hw_ts_resolved = true;
      s_ok.mme_ops = 1u;
      s_ok.work.known_mme_ops = 1u;
      s_ok.work.bf16_flops = 300'000'000'000ull;  // 300 TF / 432 TF = 69.44%
      detail::ProfSubmitInput s_miss = s_ok;
      s_miss.host_submit_ns = 2'000'000ull;
      s_miss.hw_end_ns = 0ull;
      s_miss.hw_ts_resolved = false;
      const auto rep_miss = detail::analyze_prof_timeline({}, {s_ok, s_miss}, 0u, 0u);
      CHECK(!rep_miss.timing_complete);
      CHECK(rep_miss.unresolved_hw_ts == 1u);
      CHECK(!rep_miss.roofline.mme_flops_accounting_complete);
      CHECK(!rep_miss.roofline.mme_kernel_accounting_complete);
      CHECK(!rep_miss.roofline.hbm_accounting_complete);
      const std::string j_miss = detail::format_prof_report_json(rep_miss);
      CHECK(j_miss.find("\"timing_complete\": false") != std::string::npos);
      CHECK(j_miss.find("\"achieved_tflops\": null") != std::string::npos);
      CHECK(j_miss.find("\"peak_util_pct\": null") != std::string::npos);
      CHECK(j_miss.find("\"known_lower_bound_peak_util_pct\": null") != std::string::npos);
      CHECK(j_miss.find("\"upper_bound_peak_util_pct\": null") != std::string::npos);
      CHECK(j_miss.find("\"known_lower_bound_util_pct\": null") != std::string::npos);

      // (d) Zero-compute-op non-comm submit overlapping a NIC interval -> 0% physical overlap!
      detail::ProfSubmitInput s_empty{};
      s_empty.host_submit_ns = 1'000'000ull;
      s_empty.hw_end_ns = 3'000'000ull;
      s_empty.hw_ts_resolved = true;
      s_empty.mme_ops = 0u;
      s_empty.tpc_ops = 0u;
      s_empty.edma_ops = 0u;
      detail::ProfCommHwIntervalInput nic_iv{};
      nic_iv.hw_start_ns = 1'500'000ull;
      nic_iv.hw_end_ns = 2'500'000ull;
      nic_iv.tx_bytes = 1024u * 1024u;
      nic_iv.resolved = true;
      const auto rep_no_comp = detail::analyze_prof_timeline({}, {s_empty}, 0u, 0u, {nic_iv});
      CHECK(rep_no_comp.roofline.physical_overlap_ms == 0.0);
      CHECK(rep_no_comp.roofline.physical_overlap_pct == 0.0);

      // (e) Unresolved NIC HW interval sets timing_complete=false & nulls derived rates/overlap.
      detail::ProfSubmitInput s_c{};
      s_c.host_submit_ns = 1'000'000ull;
      s_c.hw_end_ns = 2'000'000ull;
      s_c.hw_ts_resolved = true;
      s_c.tpc_ops = 1u;
      s_c.graph_step_idx = 0;
      s_c.work.tpc_hbm_bytes = 1024u * 1024u;
      s_c.work.known_hbm_ops = 1u;
      detail::ProfSubmitInput s_comm{};
      s_comm.host_submit_ns = 1'500'000ull;
      s_comm.hw_end_ns = 3'000'000ull;
      s_comm.hw_ts_resolved = true;
      s_comm.is_comm = true;
      s_comm.comm_bytes = 2u * 1024u * 1024u;
      s_comm.graph_step_idx = 1;
      detail::ProfCommHwIntervalInput nic_unres{};
      nic_unres.resolved = false;
      nic_unres.tx_bytes = 2u * 1024u * 1024u;
      const auto rep_unres =
          detail::analyze_prof_timeline({}, {s_c, s_comm}, 0u, 1u, {nic_iv, nic_unres});
      CHECK(!rep_unres.timing_complete);
      CHECK(rep_unres.unresolved_hw_ts == 1u);
      CHECK(rep_unres.roofline.comm_hw_intervals_total == 2u);
      CHECK(rep_unres.roofline.comm_hw_intervals_resolved == 1u);
      const std::string j_unres = detail::format_prof_report_json(rep_unres);
      CHECK(j_unres.find("\"effective_hbm_gbs\": null") != std::string::npos);
      CHECK(j_unres.find("\"exposed_comm_pct\": null") != std::string::npos);
      CHECK(j_unres.find("\"physical_overlap_pct\": null") != std::string::npos);
      CHECK(j_unres.find("\"nic_physical_tx_gbps\": null") != std::string::npos);
      CHECK(j_unres.find("\"rdma_gbps\": null") != std::string::npos);
      CHECK(j_unres.find("\"time_share_pct\": null") != std::string::npos);
      CHECK(j_unres.find("\"self_pct\": null") != std::string::npos);

      // (f) Compute submit after unresolved prev submit (untrusted start) excluded from overlap.
      detail::ProfSubmitInput s_bad_prev{};
      s_bad_prev.host_submit_ns = 1'000'000ull;
      s_bad_prev.hw_ts_resolved = false;
      detail::ProfSubmitInput s_after = s_c;
      s_after.host_submit_ns = 1'000'000ull;  // <= prev_end (1_000_000), inherits untrusted start
      s_after.hw_end_ns = 3'000'000ull;
      s_after.hw_ts_resolved = true;
      const auto rep_untrust =
          detail::analyze_prof_timeline({}, {s_bad_prev, s_after}, 0u, 0u, {nic_iv});
      CHECK(!rep_untrust.timing_complete);
      CHECK(rep_untrust.roofline.physical_overlap_ms == 0.0);

      // (g) SlotOffsetBounds catches 64-bit wraparound for patched MME/TPC access_bytes > 0.
      std::vector<detail::AddrPatchTarget> mme_targets;
      mme_targets.push_back(detail::AddrPatchTarget{
          1u, 0, 0u, 4u, detail::PatchBlobKind::Mme, 4096u});
      auto mme_bounds = detail::build_slot_offset_bounds(2u, mme_targets);
      detail::validate_addr_slot_bounds(UINT64_MAX - 4095ull, mme_bounds[1]);
      bool mme_wrapped = false;
      try {
        detail::validate_addr_slot_bounds(UINT64_MAX - 4094ull, mme_bounds[1]);
      } catch (const std::invalid_argument&) {
        mme_wrapped = true;
      }
      CHECK(mme_wrapped);

      // (h) Static-CQ tail coalescing never redirects onto signal_delta > kStaticPipeSobMaxVal.
      {
        using namespace detail;
        std::vector<StaticPredOpSummary> pops;
        const PredicateRef p_a(AddrRef(0x10000ull), 1u, 2u);
        const PredicateRef p_b(AddrRef(0x10000ull), 3u, 4u);
        // op 0: j (pred A, delta 1)
        pops.push_back(StaticPredOpSummary{/*is_tpc=*/true, /*core_mask=*/1u, 1u, p_a, {}, {}});
        // op 1: k (pred A, depends on 0, delta 30001 > kStaticPipeSobMaxVal)
        pops.push_back(StaticPredOpSummary{/*is_tpc=*/true, /*core_mask=*/1u,
                                           static_cast<uint16_t>(kStaticPipeSobMaxVal + 1u),
                                           p_a, {0u}, {}});
        // op 2: i (pred B, depends on 0, shares core_mask with k)
        pops.push_back(StaticPredOpSummary{/*is_tpc=*/true, /*core_mask=*/1u, 1u, p_b, {0u}, {}});
        const auto plan = plan_static_pred_inline_dag(pops);
        for (const auto& op_plan : plan.ops) {
          for (const auto& w : op_plan.waits) {
            CHECK(w.sob_slot < kStaticNumPipeSobs);
            CHECK(w.target <= kStaticPipeSobMaxVal);
          }
        }
      }
    }

    // 18. L0 mutex-group transitive data-dependency soundness counterexample:
    //     X (unconditional) -> B (member 1 of mutex group {A, B}), while A (member 0) does NOT
    //     depend on X. Consumer C depends on {X, A, B}. When A executes (B skipped), A signals the
    //     shared group SOB without waiting on X, so C MUST retain a direct wait on X's SOB!
    {
      std::printf("[18] L0 mutex-group transitive data-dependency soundness...\n");
      const uint64_t kLine = 0x1000000ull;
      std::vector<detail::StaticPredOpSummary> ops(4);
      // op 0: X (unconditional producer)
      ops[0].is_tpc = true; ops[0].core_mask = 0x1u; ops[0].signal_delta = 1u;
      // op 1: A (mutex group {A, B}, pred 3, does NOT depend on X)
      ops[1].is_tpc = true; ops[1].core_mask = 0x2u; ops[1].signal_delta = 1u;
      ops[1].predicate = PredicateRef(AddrRef(kLine), 3u, 0u, 5u, 6u);
      // op 2: B (mutex group {A, B}, pred 4, depends on X)
      ops[2].is_tpc = true; ops[2].core_mask = 0x4u; ops[2].signal_delta = 1u;
      ops[2].predicate = PredicateRef(AddrRef(kLine), 4u, 0u, 5u, 6u);
      ops[2].hazard_preds = {0u};
      // op 3: C (unconditional consumer depending on {X, A, B})
      ops[3].is_tpc = true; ops[3].core_mask = 0x8u; ops[3].signal_delta = 1u;
      ops[3].hazard_preds = {0u, 1u, 2u};

      const auto plan = detail::plan_static_pred_inline_dag(ops);
      CHECK(plan.epochs.size() == 1u);
      const int16_t x_sob = plan.ops[0].signal_sob_slot;
      CHECK(x_sob >= 0);
      bool c_waits_on_x = false;
      for (const auto& w : plan.ops[3].waits) {
        if (w.sob_slot == x_sob) c_waits_on_x = true;
      }
      CHECK(c_waits_on_x);
    }

    // 19. F1: SramArena physical alignment/overflow/restore, DMA validation, hex format,
    //         EDMA PatchSlot end-of-span PMMU check, and DeviceLifetimeState close/destroy.
    {
      auto expect_throw_f1 = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::exception&) {
          return true;
        }
      };

      // 19a. SramArena: all 4 user-reproduced boundaries + constructor overflow.
      CHECK(expect_throw_f1([] { (void)SramArena(0ull, 4096u); }));
      CHECK(expect_throw_f1([] { (void)SramArena(UINT64_MAX - 100ull, 200u); }));
      {
        SramArena empty_a(0ull, 0u);
        CHECK(empty_a.capacity() == 0u && empty_a.device_uid() == 0ull);
        CHECK(expect_throw_f1([&] { (void)empty_a.alloc(1u, 256u); }));
      }
      {
        SramArena a(0x1000ull, 4096u);
        CHECK(expect_throw_f1([&] { (void)a.alloc(std::numeric_limits<size_t>::max(), 256u); }));
        CHECK(a.used() == 0u);
        CHECK(expect_throw_f1([&] { (void)a.alloc(16u, 0u); }));
        CHECK(expect_throw_f1([&] { (void)a.alloc(16u, 3u); }));
        CHECK(expect_throw_f1([&] { (void)a.alloc(16u, 6u); }));
        CHECK(!a.can_fit(std::numeric_limits<size_t>::max(), 256u));
        CHECK(expect_throw_f1([&] { (void)a.can_fit(16u, 3u); }));
        CHECK(expect_throw_f1([&] { a.restore(1u); }));
        CHECK(expect_throw_f1([&] { a.restore(4097u); }));
        CHECK(a.remaining() == 4096u);
        const auto s0 = a.alloc(1u, 256u);
        CHECK(s0.addr == 0x1000ull && a.used() == 1u);
        const size_t mk = a.mark();
        const auto s1 = a.alloc(16u, 256u);
        CHECK(s1.addr == 0x1100ull && (s1.addr % 256u) == 0u);
        CHECK(expect_throw_f1([&] { a.restore(a.used() + 1u); }));
        // Alignment pushes past capacity -> OOM message must not underflow remaining.
        CHECK(!a.can_fit(1u, 8192u));
        bool oom_ok = false;
        try {
          (void)a.alloc(1u, 8192u);
        } catch (const std::runtime_error& e) {
          oom_ok = (std::string(e.what()).find("remaining 0 B") != std::string::npos);
        }
        CHECK(oom_ok);
        a.restore(mk);
        CHECK(a.used() == 1u);
      }
      {
        // Unaligned external arena base: returned physical addr must still satisfy alignment.
        SramArena u(0x1001ull, 4096u);
        CHECK(u.available_aligned(256u) == 4096u - 255u);
        CHECK(u.can_fit(32u, 256u));
        const auto s = u.alloc(32u, 256u);
        CHECK(s.addr == 0x1100ull && (s.addr % 256u) == 0u);
        CHECK(u.used() == (0x1100u - 0x1001u) + 32u);
        CHECK(u.available_aligned(256u) == 4096u - 511u);
        // Zero-byte alloc still aligns physical address.
        const auto z = u.alloc(0u, 256u);
        CHECK((z.addr % 256u) == 0u);
        // Tiny unaligned arena where no 256B-aligned address fits inside capacity.
        SramArena tiny(0x1001ull, 100u);
        CHECK(tiny.available_aligned(256u) == 0u);
        CHECK(!tiny.can_fit(0u, 256u));
        CHECK(!tiny.can_fit(1u, 256u));
        CHECK(expect_throw_f1([&] { (void)tiny.alloc(1u, 256u); }));
        CHECK(expect_throw_f1([&] { (void)tiny.available_aligned(3u); }));
        // Exact unaligned reproduction: base=4097, capacity=2048 -> pad=255 -> 1793 B usable.
        SramArena repro(4097ull, 2048u);
        CHECK(repro.available_aligned(256u) == 1793u);
        CHECK(!repro.can_fit(2048u, 256u));
        CHECK(repro.can_fit(1793u, 256u));
      }
      {
        // Alignment near SIZE_MAX must not overflow.
        SramArena a(0x1000ull, 4096u);
        const size_t huge_pow2 = size_t{1u} << (sizeof(size_t) * 8u - 1u);
        CHECK(!a.can_fit(1u, huge_pow2));
        CHECK(expect_throw_f1([&] { (void)a.alloc(1u, huge_pow2); }));
      }

      // 19b. checked_align_up_sz, format_hex_u64, validate_dma_range, for_each_pdma_chunk.
      CHECK(detail::checked_align_up_sz(0u, 256u) == 0u);
      CHECK(detail::checked_align_up_sz(1u, 256u) == 256u);
      CHECK(detail::checked_align_up_sz(256u, 256u) == 256u);
      CHECK(expect_throw_f1([] { (void)detail::checked_align_up_sz(1u, 0u); }));
      CHECK(expect_throw_f1([] { (void)detail::checked_align_up_sz(1u, 3u); }));
      CHECK(expect_throw_f1([] {
        (void)detail::checked_align_up_sz(std::numeric_limits<size_t>::max(), 256u);
      }));
      CHECK(detail::format_hex_u64(0x1234abcdULL) == "0x1234abcd");
      {
        bool hex_ok = false;
        try {
          detail::require_same_4g_window(0x1fffffff0ull, 32u, "test");
        } catch (const std::logic_error& e) {
          hex_ok = (std::string(e.what()).find("0x1fffffff0") != std::string::npos);
        }
        CHECK(hex_ok);
      }
      detail::validate_dma_range(0ull, 0u, "ok");
      detail::validate_host_ptr(nullptr, 0u, "ok");
      CHECK(expect_throw_f1([] { detail::validate_dma_range(0ull, 1u, "null"); }));
      CHECK(expect_throw_f1([] { detail::validate_dma_range(UINT64_MAX - 8ull, 16u, "ovf"); }));
      CHECK(expect_throw_f1([] { detail::validate_host_ptr(nullptr, 1u, "null"); }));
      {
        size_t chunks = 0u, total = 0u;
        bool chunks_ok = true;
        const size_t want = 2ull * detail::kPdmaMaxChunkBytes + 123u;
        detail::for_each_pdma_chunk(want, [&](size_t off, size_t len) {
          if (off != total || len > detail::kPdmaMaxChunkBytes) chunks_ok = false;
          ++chunks;
          total += len;
        });
        CHECK(chunks_ok && chunks == 3u && total == want);
      }

      // 19c. SlotOffsetBounds EDMA tail crossing into Host PMMU (0xfff0_...).
      {
        std::vector<detail::AddrPatchTarget> pts = {
            detail::AddrPatchTarget{1u, 0ll, 0u, 4u, detail::PatchBlobKind::Edma, 4096u},
        };
        auto b = detail::build_slot_offset_bounds(2u, pts);
        // Base is 1024 B below 0xfff0_0000_0000_0000, so tail reaches into Host PMMU.
        const uint64_t just_below = 0xfff0000000000000ull - 1024ull;
        CHECK(expect_throw_f1([&] { detail::validate_addr_slot_bounds(just_below, b[1]); }));
        // Base 4096 B below fits cleanly.
        detail::validate_addr_slot_bounds(0xfff0000000000000ull - 4096ull, b[1]);
        // Base near UINT64_MAX where offset+tail overflows uint64_t must throw.
        CHECK(expect_throw_f1([&] {
          detail::validate_addr_slot_bounds(UINT64_MAX - 100ull, b[1]);
        }));
        // Merge preserves larger EDMA tail.
        std::vector<detail::AddrPatchTarget> pts2 = {
            detail::AddrPatchTarget{1u, 0ll, 0u, 4u, detail::PatchBlobKind::Edma, 8192u},
        };
        auto b2 = detail::build_slot_offset_bounds(2u, pts2);
        detail::merge_slot_offset_bounds(b, b2);
        CHECK(expect_throw_f1([&] {
          detail::validate_addr_slot_bounds(0xfff0000000000000ull - 4096ull, b[1]);
        }));
        // Initial patched addr span crossing PMMU in plan_edma_linear_ops must throw.
        CHECK(expect_throw_f1([&] {
          AddrRef d(just_below, 1ull, 1u, 0ll);
          AddrRef s(0x10000000ull);
          (void)detail::plan_edma_linear_ops(d, s, 4096u);
        }));
      }

      // 19d. DeviceLifetimeState: close() refusal/retry/idempotency, DeviceLease,
      //      ActiveOp exclusion, all resource kinds, and destroy() fatal skip.
      {
        auto st = std::make_shared<detail::DeviceLifetimeState>(42ull);
        int teardown_calls = 0;
        {
          detail::DeviceLease b_lease(st, detail::DeviceResourceKind::Buffer, "buf");
          detail::DeviceLease s_lease(st, detail::DeviceResourceKind::Stream, "str");
          detail::DeviceLease k_lease(st, detail::DeviceResourceKind::TpcKernel, "kern");
          detail::DeviceLease g_lease(st, detail::DeviceResourceKind::GraphExec, "graph");
          detail::DeviceLease c_lease(st, detail::DeviceResourceKind::Comm, "comm");
          detail::DeviceLease p_lease(st, detail::DeviceResourceKind::Profiler, "prof");
          detail::DeviceLease op_lease(st, detail::DeviceResourceKind::ActiveOp, "copy_h2d");
          // Move transfer preserves exact count (no double release).
          detail::DeviceLease k_moved(std::move(k_lease));
          CHECK(!k_lease && static_cast<bool>(k_moved));
          CHECK(st->count(detail::DeviceResourceKind::TpcKernel) == 1u);
          bool saw_all_fields = false;
          try {
            detail::finalize_device_close(*st, [&] { ++teardown_calls; return true; });
          } catch (const std::runtime_error& e) {
            const std::string msg(e.what());
            saw_all_fields =
                msg.find("buffers=1") != std::string::npos &&
                msg.find("streams=1") != std::string::npos &&
                msg.find("kernels=1") != std::string::npos &&
                msg.find("graphs=1") != std::string::npos &&
                msg.find("comms=1") != std::string::npos &&
                msg.find("profilers=1") != std::string::npos &&
                msg.find("active_ops=1") != std::string::npos;
          }
          CHECK(saw_all_fields);
          CHECK(teardown_calls == 0 && st->is_open() && !st->is_faulted());
          // Still accepts new resources while open after refused close.
          st->acquire_external(detail::DeviceResourceKind::HostMapping, "hm");
          st->release_external(detail::DeviceResourceKind::HostMapping);
          // Even a sole ActiveOp lease (concurrent synchronous Device call) blocks close().
          b_lease.reset();
          s_lease.reset();
          k_moved.reset();
          g_lease.reset();
          c_lease.reset();
          p_lease.reset();
          CHECK(expect_throw_f1([&] {
            detail::finalize_device_close(*st, [&] { ++teardown_calls; return true; });
          }));
          CHECK(teardown_calls == 0 && st->is_open());
        }
        // Once all external leases drop, close() succeeds cleanly.
        detail::finalize_device_close(*st, [&] { ++teardown_calls; return true; });
        CHECK(teardown_calls == 1 && !st->is_open() && st->is_closed());
        // Idempotent second close.
        detail::finalize_device_close(*st, [&] { ++teardown_calls; return true; });
        CHECK(teardown_calls == 1);
        // Acquiring after close fails and does not leak count.
        CHECK(expect_throw_f1([&] {
          st->acquire_external(detail::DeviceResourceKind::Buffer, "after");
        }));
        CHECK(st->count(detail::DeviceResourceKind::Buffer) == 0u);
        CHECK(expect_throw_f1([&] {
          detail::DeviceLease late(st, detail::DeviceResourceKind::ActiveOp, "late_op");
        }));
        CHECK(st->count(detail::DeviceResourceKind::ActiveOp) == 0u);
      }
      {
        // Destructor with leaked external handle skips teardown and marks ClosedUnconfirmed.
        detail::DeviceLifetimeState st(43ull);
        int teardown_calls = 0;
        st.acquire_external(detail::DeviceResourceKind::Profiler, "prof");
        const bool clean = detail::finalize_device_destroy(
            st, [&]() noexcept { ++teardown_calls; return true; });
        CHECK(!clean && teardown_calls == 0 && !st.is_open() && st.is_close_unconfirmed());
        // Dangling child release still decrements cleanly without calling teardown.
        st.release_external(detail::DeviceResourceKind::Profiler);
        CHECK(st.count(detail::DeviceResourceKind::Profiler) == 0u);
      }
      {
        // Unconfirmed driver close (teardown returns false) throws on first and repeated
        // close() without re-running teardown or claiming hw_stopped on RetireList.
        detail::DeviceLifetimeState st(44ull);
        int teardown_calls = 0;
        bool freed = false;
        struct FlagNode final : detail::RetireNode {
          bool* freed_p = nullptr;
          static void fn(detail::RetireNode* b, bool hw_stopped) noexcept {
            auto* s = static_cast<FlagNode*>(b);
            if (hw_stopped && s->freed_p) *s->freed_p = true;
            delete s;
          }
          explicit FlagNode(bool* p) noexcept : freed_p(p) { reclaim = &fn; }
        };
        st.retire_list.push(new FlagNode(&freed));
        CHECK(expect_throw_f1([&] {
          detail::finalize_device_close(st, [&] { ++teardown_calls; return false; });
        }));
        CHECK(teardown_calls == 1 && !st.is_open() && st.is_close_unconfirmed() && !freed);
        // Repeated close keeps throwing without re-running teardown.
        CHECK(expect_throw_f1([&] {
          detail::finalize_device_close(st, [&] { ++teardown_calls; return true; });
        }));
        CHECK(teardown_calls == 1 && !freed);
        // ~Device after ClosedUnconfirmed allows Impl destroy (returns true) without re-teardown.
        CHECK(detail::finalize_device_destroy(st, [&]() noexcept { ++teardown_calls; return true; }));
        CHECK(teardown_calls == 1 && !freed);
      }
    }

    // 20. F2: QueueSlotTable owner tokens (L0-06), SyncPool guards (L0-18),
    //         StaticCqArbiter cross-stream serialization (L0-01), and rollback (L0-12).
    {
      auto expect_throw_f2 = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::exception&) {
          return true;
        }
      };

      // 20a. QueueSlotTable stale token cannot steal a re-acquired slot.
      {
        detail::QueueSlotTable<4> qt;
        const uint64_t t1 = qt.acquire(0, "q0");
        CHECK(t1 != 0u && qt.owner_token(0) == t1);
        CHECK(qt.release_clean(0, t1));
        uint64_t t2 = 0u;
        const int s = qt.acquire_first_free(0, 1, "fam", &t2);
        CHECK(s == 0 && t2 != 0u && t2 != t1);
        // Stale double-release with t1 MUST be rejected; slot stays Owned by t2.
        CHECK(!qt.release_clean(0, t1));
        CHECK(qt.state(0) == detail::QueueSlotState::Owned && qt.owner_token(0) == t2);
        CHECK(qt.release_clean(0, t2));
        CHECK(qt.state(0) == detail::QueueSlotState::Free);
        // Mark faulted clears token and rejects subsequent acquire.
        const uint64_t t3 = qt.acquire(1, "q1");
        qt.mark_faulted(1);
        CHECK(!qt.release_clean(1, t3));
        CHECK(qt.state(1) == detail::QueueSlotState::Faulted);
        CHECK(expect_throw_f2([&] { (void)qt.acquire(1, "q1"); }));
      }

      // 20b. SyncPool double-init, double-free (no partial mutation), overflow free, cross-device.
      {
        detail::SyncPool p1, p2;
        p1.init_mock(/*device_uid=*/101ull);
        p2.init_mock(/*device_uid=*/202ull);
        CHECK(expect_throw_f2([&] { p1.init_mock(101ull); }));
        const auto s = p1.alloc_sob(detail::SyncDomain::ComputeDcore0, 4u);
        CHECK(s.device_uid == 101ull);
        // Cross-device free rejected despite identical sm_base & sm_idx.
        CHECK(expect_throw_f2([&] { p2.free_sob(s, 4u); }));
        // Huge count overflow rejected without mutating bitmap.
        CHECK(expect_throw_f2([&] { p1.free_sob(s, UINT32_MAX); }));
        CHECK(p1.sob_used(detail::SyncDomain::ComputeDcore0) == 4u);
        // Free partial [2..4), then attempting to free [0..4) hits double-free on [2..4)
        // and must NOT clear [0..2) (two-phase check).
        auto s_hi = s;
        s_hi.so_idx += 2u;
        p1.free_sob(s_hi, 2u);
        CHECK(p1.sob_used(detail::SyncDomain::ComputeDcore0) == 2u);
        CHECK(expect_throw_f2([&] { p1.free_sob(s, 4u); }));
        CHECK(p1.sob_used(detail::SyncDomain::ComputeDcore0) == 2u);
        p1.free_sob(s, 2u);
        CHECK(p1.sob_used(detail::SyncDomain::ComputeDcore0) == 0u);
        CHECK(expect_throw_f2([&] { p1.free_sob(s, 2u); }));

        const auto m = p1.alloc_mon(detail::SyncDomain::ComputeDcore0, 1u);
        CHECK(expect_throw_f2([&] { p2.free_mon(m); }));
        p1.free_mon(m);
        CHECK(expect_throw_f2([&] { p1.free_mon(m); }));
      }

      // 20c. StaticCqArbiter cross-stream handoff, clean drain clear, and fault propagation.
      {
        detail::StaticCqArbiter<detail::LongSoRef> arb;
        detail::LongSoRef wait_ref{};
        const detail::LongSoRef lso0{detail::kDcoreSmBases[3], 3u, 8u, 10ull};
        const detail::LongSoRef lso1{detail::kDcoreSmBases[3], 3u, 16u, 5ull};
        CHECK(!arb.begin_epoch(0, wait_ref) && !wait_ref.valid());
        arb.publish_epoch(0, lso0, /*configured_pipe_mons=*/true);
        CHECK(arb.pipe_mons_configured());
        // Same owner needs no cross-stream wait.
        CHECK(!arb.begin_epoch(0, wait_ref));
        // Different owner must wait on lso0.
        CHECK(arb.begin_epoch(1, wait_ref) && wait_ref.target == 10ull && wait_ref.so_idx == 8u);
        arb.publish_epoch(1, lso1, /*configured_pipe_mons=*/false);
        CHECK(arb.pipe_mons_configured());
        // Clean completion of current owner clears pending wait.
        arb.note_stream_completed(1, 5ull);
        CHECK(!arb.begin_epoch(0, wait_ref));
        // Fault on current owner makes subsequent begin_epoch fail fast.
        arb.publish_epoch(0, lso0, false);
        arb.mark_faulted_if_owner(1);  // Not current owner -> stays healthy.
        CHECK(!arb.is_faulted());
        arb.mark_faulted_if_owner(0);
        CHECK(arb.is_faulted());
        CHECK(expect_throw_f2([&] { (void)arb.begin_epoch(1, wait_ref); }));
      }
    }

    // 21. F3: CCB reservation bounds (L0-04) & PDMA batch chunk sizing (L0-03).
    {
      auto expect_throw_f3 = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::exception&) {
          return true;
        }
      };
      constexpr uint32_t kCcb128K = 128u * 1024u;
      constexpr uint32_t kCcb1M = 1024u * 1024u;
      detail::validate_ccb_request_size(0u, kCcb128K, "ok");
      detail::validate_ccb_request_size(kCcb128K - detail::kCcbSafetyMarginBytes - 1u, kCcb128K, "edge");
      CHECK(expect_throw_f3([&] {
        detail::validate_ccb_request_size(kCcb128K - detail::kCcbSafetyMarginBytes, kCcb128K, "exact");
      }));
      CHECK(expect_throw_f3([&] {
        detail::validate_ccb_request_size(kCcb1M, kCcb1M, "full");
      }));
      CHECK(expect_throw_f3([&] {
        detail::validate_ccb_request_size(64u, 100000u, "non-pow2");
      }));
      // PDMA batch max descriptors for 128 KiB CCB with 256 B cmd_align must fit below 3584.
      const size_t max_d = detail::compute_pdma_batch_max_descs(kCcb128K, 256u, 156u);
      CHECK(max_d > 0u && max_d < 3584u);
      const size_t pkts = (max_d + 6u) / 7u;
      detail::validate_ccb_request_size(pkts * 256u + 512u, kCcb128K, "pdma-batch");
      // 1 MiB CCB yields proportionally larger batch.
      const size_t max_d_1m = detail::compute_pdma_batch_max_descs(kCcb1M, 256u, 156u);
      CHECK(max_d_1m > max_d * 4u);
      CHECK(expect_throw_f3([] { (void)detail::compute_pdma_batch_max_descs(4096u, 256u, 156u); }));
      CHECK(expect_throw_f3([] { (void)detail::compute_pdma_batch_max_descs(kCcb128K, 128u, 156u); }));
      CHECK(expect_throw_f3([] { (void)detail::compute_pdma_batch_max_descs(kCcb128K, 300u, 156u); }));
    }

    // 22. F4: EventCompletionState destructor-window race (P0-B) & read_60bit_long_so_checked (L0-17).
    {
      auto expect_throw_f4 = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::exception&) {
          return true;
        }
      };

      // 22a. read_60bit_long_so_checked: clean read, multi-limb carry retry, 0xFFFFFFFF, retry bound.
      {
        const uint32_t limbs[4] = {0x1234u, 0x5678u, 0x2ABCu, 0x0001u};
        const uint64_t val = detail::read_60bit_long_so_checked([&](uint32_t k) { return limbs[k]; });
        CHECK(val == (0x1234ULL | (0x5678ULL << 15) | (0x2ABCULL << 30) | (0x0001ULL << 45)));

        // Torn carry into h2/h3 on first pass (h1 unchanged on a->b!), stable on second pass.
        int call = 0;
        const uint32_t seq[] = {
            0u, 0u, 0u, 0x7FFFu, 0u, 1u, 0u,  // h2 changed from 0 to 1 while h1 stayed 0!
            0u, 1u, 0u, 0x0000u, 0u, 1u, 0u,  // stable second attempt
        };
        const uint64_t v_carry = detail::read_60bit_long_so_checked([&](uint32_t) {
          return seq[call++];
        });
        CHECK(v_carry == (1ULL << 30) && call == 14);

        // PCIe error sentinel 0xFFFFFFFF rejected immediately.
        CHECK(expect_throw_f4([] {
          (void)detail::read_60bit_long_so_checked([](uint32_t k) {
            return (k == 2u) ? 0xFFFFFFFFu : 0u;
          });
        }));

        // Bounded retry exhaustion.
        uint32_t tick = 0u;
        CHECK(expect_throw_f4([&] {
          (void)detail::read_60bit_long_so_checked([&](uint32_t k) {
            return (k == 3u) ? (++tick & 0x7FFFu) : 0u;
          }, /*max_retries=*/8u);
        }));
      }

      // 22b. EventCompletionState monotonic phase + multi-threaded destructor-window stress.
      {
        detail::EventCompletionState st;
        st.advance_completed(5u);
        st.advance_completed(3u);  // non-monotonic ignored
        CHECK(st.completed_target.load() == 5u);
        st.begin_drain();
        CHECK(st.current_phase() == detail::StreamLifecyclePhase::Draining);
        CHECK(st.wait_terminal(0u) == detail::StreamLifecyclePhase::Draining);
        st.mark_failed();
        CHECK(st.current_phase() == detail::StreamLifecyclePhase::Failed);
        // Failed is terminal: mark_completed_and_close cannot overwrite it.
        st.mark_completed_and_close(10u);
        CHECK(st.current_phase() == detail::StreamLifecyclePhase::Failed);
      }
      {
        // Repeatedly run producer dropping shared_ptr after begin_drain() while 2 observer
        // threads race weak_ptr::lock() + wait_terminal() (200 iterations, clean & fault).
        std::atomic<bool> saw_live_after_null{false};
        for (int iter = 0; iter < 200; ++iter) {
          auto st = std::make_shared<detail::EventCompletionState>();
          auto sp = std::make_shared<int>(42);
          std::weak_ptr<int> wp = sp;
          const bool fail_iter = (iter & 1) != 0;
          std::atomic<bool> go{false};
          std::atomic<bool> obs_ok{true};
          auto observer = [&]() {
            while (!go.load(std::memory_order_acquire)) {}
            for (;;) {
              const auto ph = st->current_phase();
              if (ph == detail::StreamLifecyclePhase::Completed) {
                if (fail_iter) obs_ok.store(false);
                break;
              }
              if (ph == detail::StreamLifecyclePhase::Failed) {
                if (!fail_iter) obs_ok.store(false);
                break;
              }
              if (ph == detail::StreamLifecyclePhase::Draining) {
                const auto term = st->wait_terminal(1'000'000ULL);
                if (term != (fail_iter ? detail::StreamLifecyclePhase::Failed
                                       : detail::StreamLifecyclePhase::Completed)) {
                  obs_ok.store(false);
                }
                break;
              }
              if (!wp.lock()) {
                // Must NEVER observe Live after weak_ptr expired!
                if (st->current_phase() == detail::StreamLifecyclePhase::Live) {
                  saw_live_after_null.store(true, std::memory_order_relaxed);
                  obs_ok.store(false);
                  break;
                }
              }
            }
          };
          std::thread t1(observer);
          std::thread t2(observer);
          go.store(true, std::memory_order_release);
          st->begin_drain();
          sp.reset();
          if (fail_iter) {
            st->mark_failed();
          } else {
            st->mark_completed_and_close(1u);
          }
          t1.join();
          t2.join();
          CHECK(obs_ok.load() && !saw_live_after_null.load());
        }
      }
    }

    // 23. F5: run_external_pin_commit (P0-C) & QuarantineSlot post-close host-buffer release (P0-A).
    {
      // 23a. Fault-injection: enqueue throws -> pin unarmed, rollback called, rethrows original error.
      int released = 0;
      int rolled_back = 0;
      bool armed = false;
      bool caught_enqueue = false;
      try {
        detail::run_external_pin_commit(
            armed,
            []() { throw std::runtime_error("simulated enqueue failure"); },
            [&]() noexcept { ++rolled_back; },
            [](bool& p) noexcept { p = true; },
            []() {});
      } catch (const std::runtime_error& e) {
        caught_enqueue = (std::string(e.what()) == "simulated enqueue failure");
      }
      CHECK(caught_enqueue && !armed && rolled_back == 1 && released == 0);

      // 23b. Fault-injection: enqueue succeeds, post-commit reap throws -> returns normally & armed once.
      detail::run_external_pin_commit(
          armed,
          []() {},
          [&]() noexcept { ++rolled_back; },
          [](bool& p) noexcept { p = true; },
          []() { throw std::runtime_error("simulated reap failure"); });
      CHECK(armed && rolled_back == 1);
      if (armed) ++released;
      CHECK(released == 1);

      // 23c. RetireList pushes zero-alloc and reports hw_stopped on drain.
      detail::RetireList rlist;
      int drained_val = 0;
      struct IntNode final : detail::RetireNode {
        int v = 0;
        int* out = nullptr;
        static void fn(detail::RetireNode* b, bool hw_stopped) noexcept {
          auto* s = static_cast<IntNode*>(b);
          if (hw_stopped && s->out) *s->out = s->v;
          delete s;
        }
        IntNode(int val, int* o) noexcept : v(val), out(o) { reclaim = &fn; }
      };
      rlist.push(new IntNode(99, &drained_val));
      CHECK(!rlist.empty() && drained_val == 0);
      CHECK(rlist.drain(/*hw_stopped=*/true) == 1u && rlist.empty() && drained_val == 99);
    }

    // 24. F7.1: Per-queue irreversible commit point (QueueTxGuard) & CompositeFlushCoordinator (P0-1).
    {
      // 24a. Pre-submit failure (set_expected_ctr throws before doorbell): rewinds cleanly.
      {
        uint32_t pi = 64u;
        uint64_t exp = 2u, sub_exp = 2u, epoch = 1u;
        bool faulted = false;
        int rollbacks = 0, commits = 0;
        bool threw = false;
        try {
          detail::QueueTxGuard tx(
              pi, exp, sub_exp, epoch, faulted,
              [](void* p) noexcept { ++(*static_cast<int*>(p)); }, &rollbacks,
              [](void* p, bool) noexcept { ++(*static_cast<int*>(p)); }, &commits);
          pi += 256u;
          exp += 1u;
          throw std::runtime_error("pre-submit set_expected_ctr failed");
        } catch (const std::runtime_error&) {
          threw = true;
        }
        CHECK(threw && pi == 64u && exp == 2u && !faulted && rollbacks == 1 && commits == 0);
      }

      // 24b. Post-doorbell throw (e.g. profiler or sibling flush throws after submit_epoch
      //      advanced): NEVER rewinds pi/expected_target and runs commit hook instead.
      {
        uint32_t pi = 0u, sub_pi = 0u;
        uint64_t exp = 0u, sub_exp = 0u, epoch = 0u;
        bool faulted = false;
        int rollbacks = 0, commits = 0;
        bool threw = false;
        try {
          detail::QueueTxGuard tx(
              pi, exp, sub_exp, epoch, faulted,
              [](void* p) noexcept { ++(*static_cast<int*>(p)); }, &rollbacks,
              [](void* p, bool) noexcept { ++(*static_cast<int*>(p)); }, &commits);
          pi += 256u;
          exp += 1u;
          sub_pi = pi;
          sub_exp = exp;
          ++epoch;
          throw std::runtime_error("post-doorbell callback failed");
        } catch (const std::runtime_error&) {
          threw = true;
        }
        CHECK(threw && pi == 256u && sub_pi == 256u && exp == 1u && sub_exp == 1u &&
              rollbacks == 0 && commits == 1);
      }

      // 24c. Indeterminate doorbell failure (faulted=true): never rewinds even if epoch unchanged.
      {
        uint32_t pi = 128u;
        uint64_t exp = 5u, sub_exp = 5u, epoch = 3u;
        bool faulted = false;
        int rollbacks = 0, commits = 0;
        try {
          detail::QueueTxGuard tx(
              pi, exp, sub_exp, epoch, faulted,
              [](void* p) noexcept { ++(*static_cast<int*>(p)); }, &rollbacks,
              [](void* p, bool) noexcept { ++(*static_cast<int*>(p)); }, &commits);
          pi += 256u;
          exp += 1u;
          faulted = true;
          throw std::runtime_error("scal_stream_submit failed");
        } catch (const std::runtime_error&) {
        }
        CHECK(pi == 384u && exp == 6u && faulted && rollbacks == 0 && commits == 1);
      }

      // 24c2. Regression: QueueTxGuard on_commit passes target_advanced=false when
      //       expected_target did NOT advance (consecutive Stream::wait must NOT prematurely
      //       cover earlier pending_waits with an older in-flight Compute target).
      {
        uint32_t pi = 64u;
        uint64_t exp = 1u, sub_exp = 1u, epoch = 1u;
        bool faulted = false;
        int covers = 0;
        {
          detail::QueueTxGuard tx(
              pi, exp, sub_exp, epoch, faulted, nullptr, nullptr,
              [](void* p, bool adv) noexcept {
                if (adv) ++(*static_cast<int*>(p));
              },
              &covers);
          pi += 128u;  // wait command emitted; expected_target unchanged
          tx.commit();
        }
        CHECK(covers == 0 && pi == 192u && exp == 1u);
        {
          detail::QueueTxGuard tx(
              pi, exp, sub_exp, epoch, faulted, nullptr, nullptr,
              [](void* p, bool adv) noexcept {
                if (adv) ++(*static_cast<int*>(p));
              },
              &covers);
          pi += 128u;
          exp += 1u;  // new work barrier emitted
          tx.commit();
        }
        CHECK(covers == 1 && exp == 2u);
      }

      // 24d. Exhaustive FailStopFlushCoordinator model check: Comm A -> Compute -> Comm B
      //      + independent C across all failure positions (none, compute, comm 0..n-1)
      //      and both [A,B,C] / [B,A,C] orders, compared against a simple reference oracle.
      for (size_t num_comms = 0u; num_comms <= 4u; ++num_comms) {
        for (int fail_at = -1; fail_at <= static_cast<int>(num_comms); ++fail_at) {
          // fail_at == -1: no failure; 0: compute fails; 1..num_comms: comm (fail_at-1) fails.
          detail::FailStopFlushCoordinator coord(num_comms);
          uint32_t pi = 0u, sub_pi = 0u;
          uint64_t exp = 0u, sub_exp = 0u, epoch = 0u;
          bool c_faulted = false;
          int c_submits = 0, domain_faults = 0;
          std::vector<int> comm_flushes(num_comms, 0);
          std::vector<int> comm_faults(num_comms, 0);
          if (fail_at != 0) {
            // Compute commits its irreversible transaction before flush_cb.
            detail::QueueTxGuard tx(pi, exp, sub_exp, epoch, c_faulted);
            pi += 256u;
            exp += 1u;
            sub_pi = pi;
            sub_exp = exp;
            ++epoch;
            ++c_submits;
            tx.commit();
          }
          auto do_flush = [&]() {
            coord.flush(
                [&]() {
                  if (fail_at == 0) {
                    c_faulted = true;
                    throw std::runtime_error("compute fail");
                  }
                  if (pi != sub_pi) {
                    sub_pi = pi;
                    sub_exp = exp;
                    ++epoch;
                    ++c_submits;
                  }
                },
                [&](size_t k) {
                  ++comm_flushes[k];
                  if (fail_at > 0 && k == static_cast<size_t>(fail_at - 1)) {
                    throw std::runtime_error("comm fail");
                  }
                },
                [&]() noexcept {
                  ++domain_faults;
                  c_faulted = true;
                  for (size_t k = 0; k < num_comms; ++k) ++comm_faults[k];
                });
          };
          bool caught = false;
          try {
            do_flush();
          } catch (const std::runtime_error&) {
            caught = true;
          }
          // Second flush (unwind guard) must be a complete no-op with 0 retries.
          do_flush();

          // Independent reference oracle:
          const bool oracle_failed = (fail_at >= 0);
          CHECK(caught == oracle_failed && coord.any_failed == oracle_failed);
          CHECK(domain_faults == (oracle_failed ? 1 : 0));
          CHECK(c_faulted == oracle_failed);
          if (fail_at != 0) {
            CHECK(c_submits == 1 && pi == 256u && sub_pi == 256u && exp == 1u);
          }
          for (size_t k = 0; k < num_comms; ++k) {
            CHECK(comm_faults[k] == (oracle_failed ? 1 : 0));
            const int expected_flushes =
                (fail_at == -1) ? 2 :  // both clean do_flush calls ran
                (fail_at == 0) ? 0 :   // compute failed before any comm
                (static_cast<int>(k) <= fail_at - 1 ? 1 : 0);
            CHECK(comm_flushes[k] == expected_flushes);
          }
        }
      }
    }

    // 25. F7.2: Atomic DeviceLifetimeState::is_open() & ProfilerForkState cross-thread safety.
    {
      // 25a. is_open() stays true after rejected close, false during teardown and after close.
      auto lt = std::make_shared<detail::DeviceLifetimeState>(77ull);
      CHECK(lt->is_open() && !lt->is_closed() && !lt->is_faulted());
      {
        detail::DeviceLease lease(lt, detail::DeviceResourceKind::Buffer, "test");
        bool threw = false;
        try {
          detail::finalize_device_close(*lt, []() { return true; });
        } catch (const std::runtime_error&) {
          threw = true;
        }
        CHECK(threw && lt->is_open());
      }
      bool saw_closed_in_teardown = false;
      detail::finalize_device_close(*lt, [&]() {
        saw_closed_in_teardown = !lt->is_open() && lt->is_alive_for_teardown();
        return true;
      });
      CHECK(saw_closed_in_teardown && !lt->is_open() && lt->is_closed());

      // 25b. Concurrent 2-thread is_open() polling vs finalize_device_close (zero race).
      for (int iter = 0; iter < 50; ++iter) {
        auto st = std::make_shared<detail::DeviceLifetimeState>(100ull + static_cast<uint64_t>(iter));
        std::atomic<bool> done{false};
        std::atomic<bool> ok{true};
        std::thread reader([&]() {
          while (!done.load(std::memory_order_acquire)) {
            (void)st->is_open();
          }
          if (st->is_open()) ok.store(false, std::memory_order_relaxed);
        });
        detail::finalize_device_close(*st, [&]() { return true; });
        done.store(true, std::memory_order_release);
        reader.join();
        CHECK(ok.load());
      }

      // 25c. ProfilerForkState 2-thread concurrent record/take/clear/deactivate (zero race/UAF).
      for (int iter = 0; iter < 200; ++iter) {
        auto fs = std::make_shared<detail::ProfilerForkState>();
        fs->set_active(true);
        std::atomic<bool> stop{false};
        std::thread comm_thr([fs, &stop]() {
          uint64_t tok = 1ull;
          while (!stop.load(std::memory_order_acquire)) {
            fs->record_fork_latest(tok++, 64ull);
          }
        });
        for (int s = 0; s < 32; ++s) {
          fs->set_last_submit_idx(s);
          detail::ProfilerForkState::Entry e{};
          (void)fs->take_fork(static_cast<uint64_t>(s + 1), e);
          if ((s & 7) == 7) fs->clear();
        }
        fs->set_active(false);
        fs->clear();
        fs.reset();
        stop.store(true, std::memory_order_release);
        comm_thr.join();
      }
    }

    // 26. F7.3: 3-state run_staged_dma_commit (P0-2) & zero-alloc post-close release order.
    {
      struct FakePin {
        bool armed = false;
        int* releases = nullptr;
        std::vector<int>* log = nullptr;
        int tag = 0;
        ~FakePin() noexcept {
          if (armed) {
            if (releases) ++(*releases);
            if (log) log->push_back(tag);
          }
        }
      };
      struct FakeTicket {
        std::shared_ptr<FakePin> pin;
        int buf_id = 0;
      };
      auto run_case = [&](int mode, detail::DmaCommitOutcome* out_outcome) -> int {
        std::vector<int> release_log;
        int releases = 0;
        uint64_t epoch = 0u;
        bool faulted = false;
        std::list<FakeTicket> active, deferred, staged;
        auto pin = std::make_shared<FakePin>();
        pin->releases = &releases;
        pin->log = &release_log;
        pin->tag = 40;
        staged.push_back(FakeTicket{pin, 7});
        pin.reset();
        auto& pin_ref = staged.front().pin;

        if (mode == 5) faulted = true;
        int drain_calls = 0;
        std::exception_ptr err;
        const auto outcome = detail::run_dma_commit(
            /*wait_after_submit=*/(mode == 6),
            [&]() noexcept { return epoch; },
            [&]() noexcept { return faulted; },
            [&]() {
              if (mode == 0) throw std::invalid_argument("pre-submit bad addr");
              if (mode == 1) { ++epoch; throw std::runtime_error("chunk 1 pre-doorbell"); }
              if (mode == 2) { ++epoch; throw std::runtime_error("chunk 1 pre-doorbell"); }
              if (mode == 3) { faulted = true; throw std::runtime_error("doorbell error"); }
              if (mode == 5) throw std::runtime_error("already faulted before submit");
              ++epoch;
            },
            [&]() {
              ++drain_calls;
              if (mode == 2) { faulted = true; throw std::runtime_error("drain timeout"); }
              if (mode == 6) { throw std::runtime_error("sync timeout without fault flag"); }
            },
            [&]() noexcept {
              pin_ref->armed = true;
              active.splice(active.end(), staged);
            },
            [&]() noexcept {
              faulted = true;
              pin_ref->armed = true;
              deferred.splice(deferred.end(), staged);
            },
            [&]() {
              if (mode == 4) throw std::runtime_error("post-commit reap error");
            },
            &err);

        // Simulate caller following v2 3-state contract (GRT_OK / GRT_ERR_INFLIGHT / other).
        if (outcome == detail::DmaCommitOutcome::NotSubmitted ||
            outcome == detail::DmaCommitOutcome::PartialDrained) {
          staged.clear();  // unarmed
          CHECK(releases == 0 && active.empty() && deferred.empty());
          ++releases;      // caller deletes its own pin once
          CHECK(releases == 1 && err != nullptr);
        } else if (outcome == detail::DmaCommitOutcome::Indeterminate) {
          CHECK(faulted && releases == 0 && active.empty() && deferred.size() == 1u);
          CHECK(err != nullptr);
          // Simulate Device teardown order: scal_destroy(10) -> hlthunk_close(20) ->
          // free quarantined host buf(30) -> destroy deferred tickets/pins(40).
          release_log.push_back(10);
          release_log.push_back(20);
          release_log.push_back(30);
          deferred.clear();
          CHECK(releases == 1);
          CHECK(release_log.size() == 4u && release_log[0] == 10 && release_log[1] == 20 &&
                release_log[2] == 30 && release_log[3] == 40);
        } else {
          CHECK(active.size() == 1u && deferred.empty() && releases == 0);
          active.clear();
          CHECK(releases == 1);
        }
        CHECK(mode != 6 || drain_calls == 1);  // Must NOT retry sync() a second time on timeout.
        *out_outcome = outcome;
        return 0;
      };
      detail::DmaCommitOutcome oc = detail::DmaCommitOutcome::NotSubmitted;
      CHECK(run_case(0, &oc) == 0 && oc == detail::DmaCommitOutcome::NotSubmitted);
      CHECK(run_case(1, &oc) == 0 && oc == detail::DmaCommitOutcome::PartialDrained); // partial chunk drained OK (dst modified!)
      CHECK(run_case(2, &oc) == 0 && oc == detail::DmaCommitOutcome::Indeterminate);  // partial chunk + drain timeout
      CHECK(run_case(3, &oc) == 0 && oc == detail::DmaCommitOutcome::Indeterminate);  // single-chunk doorbell fault
      CHECK(run_case(4, &oc) == 0 && oc == detail::DmaCommitOutcome::Accepted);       // post-commit reap throw swallowed
      CHECK(run_case(5, &oc) == 0 && oc == detail::DmaCommitOutcome::NotSubmitted);   // pre-faulted stream rejects before doorbell
      CHECK(run_case(6, &oc) == 0 && oc == detail::DmaCommitOutcome::Indeterminate);  // sync timeout: single drain, no 2x retry

      // 26b. Verify std::list::splice performs 0 allocations under hard OOM (throwing allocator).
      {
        g_oom_gate = OomGate{};
        std::list<FakeTicket, OomCountingAlloc<FakeTicket>> src_l, dst_l;
        static_assert(noexcept(dst_l.splice(dst_l.end(), src_l)),
                      "std::list::splice must be noexcept for zero-alloc quarantine");
        src_l.push_back(FakeTicket{nullptr, 1});
        src_l.push_back(FakeTicket{nullptr, 2});
        const size_t before = g_oom_gate.allocs;
        g_oom_gate.forbid = true;
        dst_l.splice(dst_l.end(), src_l);
        g_oom_gate.forbid = false;
        CHECK(src_l.empty() && dst_l.size() == 2u && g_oom_gate.allocs == before);
      }

      // 26c. Controlled 2-thread concurrency race: acquire_external vs finalize_device_close
      //      and mark_faulted (barrier-synchronized, zero sleep).
      {
        constexpr int kIters = 500;
        for (int iter = 0; iter < kIters; ++iter) {
          auto st = std::make_shared<detail::DeviceLifetimeState>(static_cast<uint64_t>(iter + 1));
          std::atomic<int> ready{0};
          std::atomic<bool> go{false};
          std::atomic<bool> acquired_ok{false};
          std::atomic<bool> lease_held{false};
          std::atomic<bool> in_teardown{false};
          std::atomic<bool> closed_ok{false};
          std::atomic<bool> teardown_saw_live{false};

          std::thread t_acq([&]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {}
            try {
              detail::DeviceLease lease(st, detail::DeviceResourceKind::Buffer, "race");
              acquired_ok.store(true, std::memory_order_release);
              lease_held.store(true, std::memory_order_seq_cst);
              // Note: life() may transiently be Closing if finalize_device_close is about to
              // see counts[Buffer]==1 and roll back, but teardown MUST NOT be executing.
              if (in_teardown.load(std::memory_order_seq_cst)) {
                teardown_saw_live.store(true, std::memory_order_release);
              }
              if ((iter & 3) == 0) st->mark_faulted();
              lease_held.store(false, std::memory_order_seq_cst);
            } catch (const std::exception&) {
            }
          });
          std::thread t_cls([&]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {}
            try {
              detail::finalize_device_close(*st, [&]() noexcept {
                // While inside teardown, life_state MUST be Closing and NO thread may hold a
                // committed DeviceLease (raw counts[] may transiently be 1 during a doomed
                // speculative acquire_external() that observes Closing and rolls back).
                in_teardown.store(true, std::memory_order_seq_cst);
                if (st->life() != detail::DeviceLifeState::Closing ||
                    lease_held.load(std::memory_order_seq_cst)) {
                  teardown_saw_live.store(true, std::memory_order_release);
                }
                in_teardown.store(false, std::memory_order_seq_cst);
                return true;
              });
              closed_ok.store(true, std::memory_order_release);
            } catch (const std::exception&) {
            }
          });
          while (ready.load(std::memory_order_acquire) != 2) {}
          go.store(true, std::memory_order_release);
          t_acq.join();
          t_cls.join();
          CHECK(!teardown_saw_live.load());
          if (closed_ok.load()) {
            CHECK(st->life() == detail::DeviceLifeState::Closed);
            // Post-close acquire MUST always reject.
            bool post_rejected = false;
            try {
              detail::DeviceLease l(st, detail::DeviceResourceKind::Buffer, "post");
            } catch (const std::exception&) {
              post_rejected = true;
            }
            CHECK(post_rejected);
          } else {
            CHECK(st->life() == detail::DeviceLifeState::Open);
            // Symmetric seq_cst backoff may also reject both concurrently (t_acq rolls back
            // on seeing Closing while t_cls rolls back on seeing counts[Buffer]==1), leaving
            // the Device safely Open with zero leaked leases (checked below).
            (void)acquired_ok.load();
          }
          // Every lease must have been released back to 0.
          for (size_t k = 0; k < st->counts.size(); ++k) {
            CHECK(st->counts[k].load(std::memory_order_acquire) == 0u);
          }
        }
      }
    }
  }

  // =========================================================================
  // 27. Step 2 G1: StaticPredCompute exact happens-before alias pruning (N1, S2, N6).
  // =========================================================================
  {
    struct FakeSpOp {
      PredicateRef predicate{};
      std::vector<detail::Interval> reads;
      std::vector<detail::Interval> writes;
    };
    auto make_patch = [](uint32_t pid, int64_t off = 0) {
      AddrRef r{};
      r.graph_id = 77ull;
      r.patch_id = pid;
      r.patch_offset = off;
      return r;
    };
    auto make_fixed = [](uint64_t addr) { return AddrRef(addr); };

    // 27a. N1 Counterexample A (Pitfall #16 ghost edge): T1(core 0) writes X & P1,
    //      M1 reads X, T2(core 1) writes P2. Static-CQ has no TPC_0 -> TPC_1 barrier,
    //      so (P1, P2) MUST stay in alias_pairs (unlike HazardEngine::finalize_graph).
    {
      const AddrRef x = make_fixed(0x10000);
      const AddrRef p1 = make_patch(1u);
      const AddrRef p2 = make_patch(2u);
      std::vector<FakeSpOp> recs(3);
      recs[0].writes = {detail::Interval::make(x, 64), detail::Interval::make(p1, 64)};
      recs[1].reads = {detail::Interval::make(x, 64)};
      recs[1].writes = {detail::Interval::make(make_fixed(0x20000), 64)};
      recs[2].writes = {detail::Interval::make(p2, 64)};
      std::vector<detail::StaticPredOpSummary> sums(3);
      sums[0] = {true, 1u << 0, 1u, {}, {}, {}};
      sums[1] = {false, 0x3u, 2u, {}, {0u}, {}};
      sums[2] = {true, 1u << 1, 1u, {}, {}, {}};
      auto dag = detail::plan_static_pred_inline_dag(sums);
      auto pairs = detail::compute_static_pred_alias_pairs(recs, sums, dag);
      bool found_p1_p2 = false;
      for (const auto& pr : pairs) {
        if ((pr.a.domain == 1u && pr.b.domain == 2u) ||
            (pr.a.domain == 2u && pr.b.domain == 1u)) {
          found_p1_p2 = true;
        }
      }
      CHECK(found_p1_p2);
    }

    // 27b. N1 Counterexample B (mutex-group skipped bridge):
    //      Op0 writes P1 & S; Op1(grp G, pred=3) reads S, writes T;
    //      Op2(grp G, pred=4) writes T; Op3 reads T & P2.
    //      When pred=4 fires, Op1 skips, so Op0 -> Op3 is NOT guaranteed; (P1, P2) MUST remain.
    {
      const AddrRef pl = make_fixed(0x30000);
      const AddrRef s = make_fixed(0x40000);
      const AddrRef t = make_fixed(0x50000);
      const AddrRef p1 = make_patch(1u);
      const AddrRef p2 = make_patch(2u);
      const PredicateRef pg1(pl, 3u, 0u, 10u, 11u);
      const PredicateRef pg2(pl, 4u, 0u, 10u, 11u);
      std::vector<FakeSpOp> recs(4);
      recs[0].writes = {detail::Interval::make(p1, 64), detail::Interval::make(s, 64)};
      recs[1].predicate = pg1;
      recs[1].reads = {detail::Interval::make(s, 64), detail::Interval::make(pl, 256)};
      recs[1].writes = {detail::Interval::make(t, 64)};
      recs[2].predicate = pg2;
      recs[2].reads = {detail::Interval::make(pl, 256)};
      recs[2].writes = {detail::Interval::make(t, 64)};
      recs[3].reads = {detail::Interval::make(t, 64), detail::Interval::make(p2, 64)};
      recs[3].writes = {detail::Interval::make(make_fixed(0x60000), 64)};
      std::vector<detail::StaticPredOpSummary> sums(4);
      sums[0] = {true, 1u << 0, 1u, {}, {}, {}};
      sums[1] = {true, 1u << 1, 1u, pg1, {0u}, {}};
      sums[2] = {true, 1u << 2, 1u, pg2, {}, {}};
      sums[3] = {true, 1u << 3, 1u, {}, {1u, 2u}, {}};
      auto dag = detail::plan_static_pred_inline_dag(sums);
      auto pairs = detail::compute_static_pred_alias_pairs(recs, sums, dag);
      bool found_p1_p2 = false;
      for (const auto& pr : pairs) {
        if ((pr.a.domain == 1u && pr.b.domain == 2u) ||
            (pr.a.domain == 2u && pr.b.domain == 1u)) {
          found_p1_p2 = true;
        }
      }
      CHECK(found_p1_p2);
    }

    // 27c. S2: Cross-domain transitively-ordered predicate-line write MUST stay in alias_pairs.
    //      Op0(pred D2) writes S -> Op1(uncond) reads S, writes T & D1 -> Op2(pred D2) reads T.
    {
      const AddrRef s = make_fixed(0x10000);
      const AddrRef t = make_fixed(0x20000);
      const AddrRef d1 = make_patch(1u);
      const AddrRef d2 = make_patch(2u);
      const PredicateRef p_d2(d2, 3u, 4u);
      std::vector<FakeSpOp> recs(3);
      recs[0].predicate = p_d2;
      recs[0].reads = {detail::Interval::make(d2, 256)};
      recs[0].writes = {detail::Interval::make(s, 64)};
      recs[1].reads = {detail::Interval::make(s, 64)};
      recs[1].writes = {detail::Interval::make(t, 64), detail::Interval::make(d1, 256)};
      recs[2].predicate = p_d2;
      recs[2].reads = {detail::Interval::make(t, 64), detail::Interval::make(d2, 256)};
      recs[2].writes = {detail::Interval::make(make_fixed(0x30000), 64)};
      std::vector<detail::StaticPredOpSummary> sums(3);
      sums[0] = {true, 1u << 0, 1u, p_d2, {}, {}};
      sums[1] = {true, 1u << 1, 1u, {}, {0u}, {}};
      sums[2] = {true, 1u << 2, 1u, p_d2, {1u}, {}};
      auto dag = detail::plan_static_pred_inline_dag(sums);
      auto pairs = detail::compute_static_pred_alias_pairs(recs, sums, dag);
      bool found_d1_d2 = false;
      for (const auto& pr : pairs) {
        if ((pr.a.domain == 1u && pr.b.domain == 2u) ||
            (pr.a.domain == 2u && pr.b.domain == 1u)) {
          found_d1_d2 = true;
        }
      }
      CHECK(found_d1_d2);
    }

    // 27d. Soundness positive check: truly transitively ordered unconditional chain
    //      (Op0 writes P1 & S -> Op1 reads S, writes T -> Op2 reads T & P2) DOES prune (P1, P2).
    {
      const AddrRef s = make_fixed(0x10000);
      const AddrRef t = make_fixed(0x20000);
      const AddrRef p1 = make_patch(1u);
      const AddrRef p2 = make_patch(2u);
      std::vector<FakeSpOp> recs(3);
      recs[0].writes = {detail::Interval::make(p1, 64), detail::Interval::make(s, 64)};
      recs[1].reads = {detail::Interval::make(s, 64)};
      recs[1].writes = {detail::Interval::make(t, 64)};
      recs[2].reads = {detail::Interval::make(t, 64), detail::Interval::make(p2, 64)};
      std::vector<detail::StaticPredOpSummary> sums(3);
      sums[0] = {true, 1u << 0, 1u, {}, {}, {}};
      sums[1] = {true, 1u << 1, 1u, {}, {0u}, {}};
      sums[2] = {true, 1u << 2, 1u, {}, {1u}, {}};
      auto dag = detail::plan_static_pred_inline_dag(sums);
      auto pairs = detail::compute_static_pred_alias_pairs(recs, sums, dag);
      bool found_p1_p2 = false;
      for (const auto& pr : pairs) {
        if ((pr.a.domain == 1u && pr.b.domain == 2u) ||
            (pr.a.domain == 2u && pr.b.domain == 1u)) {
          found_p1_p2 = true;
        }
      }
      CHECK(!found_p1_p2);
    }

    // 27e. N6: same (line, pred_id) with differing pred_line_preds (no complement, no WAR)
    //      MUST NOT be treated as the same runtime predicate (must split epoch or emit comp).
    {
      const AddrRef pl = make_fixed(0x80000);
      const PredicateRef p_nocomp(pl, 3u, 0u);
      std::vector<detail::StaticPredOpSummary> sums(3);
      sums[0] = {true, 1u << 0, 1u, p_nocomp, {}, {}};
      sums[1] = {true, 1u << 1, 1u, {}, {}, {}};  // rewrites pl, no WAR edge recorded on 0->1
      sums[2] = {true, 1u << 2, 1u, p_nocomp, {0u, 1u}, {1u}};
      auto dag = detail::plan_static_pred_inline_dag(sums);
      // Because sums[0] and sums[2] have different pred_line_preds and sums[0] lacks a
      // complement predicate, they MUST be placed in separate epochs.
      CHECK(dag.ops[0].epoch_id < dag.ops[2].epoch_id);
    }
    std::printf("  PASS [27]: Step 2 G1 StaticPredCompute alias-pair & same_eff_pred_ops soundness\n");
  }

  // =========================================================================
  // 28. Step 2 G4: checked signed/unsigned offset arithmetic & record_slot_target_bounds.
  // =========================================================================
  {
    // S10: checked_add_u64_to_i64
    CHECK(detail::checked_add_u64_to_i64(0, 128ull, "t") == 128);
    CHECK(detail::checked_add_u64_to_i64(std::numeric_limits<int64_t>::min(),
                                         static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) +
                                             (static_cast<uint64_t>(1ull) << 63),
                                         "t") == std::numeric_limits<int64_t>::max());
    bool threw = false;
    try {
      (void)detail::checked_add_u64_to_i64(std::numeric_limits<int64_t>::max() - 3, 4ull, "t");
    } catch (const std::overflow_error&) {
      threw = true;
    }
    CHECK(threw);

    // S10: checked_diff_i64_u64 across full INT64_MIN..INT64_MAX range (zero UB)
    uint64_t d = 0ull;
    CHECK(!detail::checked_diff_i64_u64(-5, 5, d));
    CHECK(detail::checked_diff_i64_u64(std::numeric_limits<int64_t>::max(),
                                       std::numeric_limits<int64_t>::min(), d));
    CHECK(d == std::numeric_limits<uint64_t>::max());

    // S10: checked_add_u64_offset
    CHECK(detail::checked_add_u64_offset(0x1000ull, 0x200ull, "t") == 0x1200ull);
    threw = false;
    try {
      (void)detail::checked_add_u64_offset(std::numeric_limits<uint64_t>::max() - 4ull, 5ull, "t");
    } catch (const std::overflow_error&) {
      threw = true;
    }
    CHECK(threw);

    // S10: checked_narrow_u32
    CHECK(detail::checked_narrow_u32(0xFFFFFFFFu, "t") == 0xFFFFFFFFu);
    threw = false;
    try {
      (void)detail::checked_narrow_u32(static_cast<size_t>(0x100000000ull), "t");
    } catch (const std::overflow_error&) {
      threw = true;
    }
    CHECK(threw);

    // N4: record_slot_target_bounds populates max_end_i64/max_end_extra -> catches wraparound
    detail::SlotOffsetBounds b{};
    detail::record_slot_target_bounds(b, 0, 64u);
    CHECK(b.has_targets && b.max_end_i64 == 63 && b.max_end_extra == 0u);
    threw = false;
    try {
      detail::validate_addr_slot_bounds(std::numeric_limits<uint64_t>::max() - 8ull, b);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    // Exact fit at UINT64_MAX - 63 succeeds.
    detail::validate_addr_slot_bounds(std::numeric_limits<uint64_t>::max() - 63ull, b);
    std::printf("  PASS [28]: Step 2 G4 checked offset arithmetic & slot target bounds\n");
  }

  // [29] Step 3 M1-M4 profiler accounting, honesty, PatchedWorkPlan, FP16, RTR, null gating.
  {
    using namespace detail;
    auto near_eq = [](double a, double b, double tol = 1e-2) {
      return std::fabs(a - b) <= tol;
    };
    constexpr uint64_t kSb = 0x10000000ull;
    constexpr uint64_t kSs = 48ull * 1024ull * 1024ull;
    constexpr uint64_t kHb = 0x1000000000ull;

    // N3-12: dtype_size_or_zero & noexcept compute_gemm_work on unknown dtype / overflow.
    CHECK(dtype_size_or_zero(static_cast<DType>(99)) == 0u);
    {
      GemmParams g_bad{};
      g_bad.M = 16; g_bad.N = 16; g_bad.K = 16;
      g_bad.dtype_in = DType::FP32; g_bad.dtype_out = DType::FP32;
      const HwWorkMetrics wb = compute_gemm_work(g_bad, kSb, kSs);
      CHECK(wb.unknown_dtype_mme_ops == 1u && wb.bf16_flops == 0ull);
      GemmParams g_ovf{};
      g_ovf.M = UINT32_MAX; g_ovf.N = UINT32_MAX; g_ovf.K = UINT32_MAX;
      g_ovf.dtype_in = DType::BF16; g_ovf.dtype_out = DType::BF16;
      const HwWorkMetrics wo = compute_gemm_work(g_ovf, kSb, kSs);
      CHECK(wo.unknown_dtype_mme_ops == 1u && wo.bf16_flops == 0ull);
    }

    // S3-07: FP16 split from BF16.
    {
      GemmParams g_f16{};
      g_f16.M = 64; g_f16.N = 64; g_f16.K = 64;
      g_f16.dtype_in = DType::FP16; g_f16.dtype_out = DType::FP16;
      g_f16.addr_a = AddrRef(kHb); g_f16.addr_b = AddrRef(kHb + 0x10000ull); g_f16.addr_c = AddrRef(kHb + 0x20000ull);
      const HwWorkMetrics wf = compute_gemm_work(g_f16, kSb, kSs);
      CHECK(wf.fp16_flops == 2ull * 64ull * 64ull * 64ull);
      CHECK(wf.bf16_flops == 0ull && wf.fp8_flops == 0ull);
    }

    // S3-08: stride-0 broadcast does not multiply HBM bytes or wrap uint64_t.
    {
      const TensorDesc td_bc = make_strided_tensor_desc(
          AddrRef(kHb), DType::FP32, Access::Read, {64u, 1000000u}, {1u, 0u});
      CHECK(compute_tpc_hbm_bytes({td_bc}, kSb, kSs) == 256ull);
      const TensorDesc td_huge = make_strided_tensor_desc(
          AddrRef(kHb), DType::FP32, Access::Read,
          {1u << 24, 1u << 24, 1u << 24}, {0u, 0u, 0u});
      CHECK(compute_tpc_hbm_bytes({td_huge}, kSb, kSs) == 4ull);
    }

    // N3-06: in-place Read + ReadWrite deduplication (2x instead of 3x).
    {
      const std::vector<TensorDesc> inp = {
          make_contiguous_tensor_desc(AddrRef(kHb), DType::BF16, Access::Read, {1024u}),
          make_contiguous_tensor_desc(AddrRef(kHb), DType::BF16, Access::ReadWrite, {1024u}),
      };
      CHECK(compute_tpc_hbm_bytes(inp, kSb, kSs) == 4096ull);
      const std::vector<TensorDesc> oop = {
          make_contiguous_tensor_desc(AddrRef(kHb), DType::BF16, Access::Read, {1024u}),
          make_contiguous_tensor_desc(AddrRef(kHb + 8192ull), DType::BF16, Access::ReadWrite, {1024u}),
      };
      CHECK(compute_tpc_hbm_bytes(oop, kSb, kSs) == 6144ull);
    }

    // S3-01: PatchedWorkPlan launch-time SRAM/HBM resolution (incl. DynamicUnknown -> known).
    {
      HwWorkMetrics base{};
      PatchedWorkPlan plan{};
      base.mme_hbm_bytes = 3000ull;
      base.known_hbm_ops = 1u;
      plan.flat_terms.push_back(PatchedHbmTerm{1u, 0, 1000ull, HbmEngine::Mme, false});
      plan.flat_terms.push_back(PatchedHbmTerm{2u, 0, 2000ull, HbmEngine::Mme, false});
      const std::vector<TensorDesc> pt_tds = {
          make_contiguous_tensor_desc(AddrRef(0ull, 1u, 3u, 0ll), DType::FP32, Access::Read, {1024u})
              .with_dynamic_unknown_bytes(),
          make_contiguous_tensor_desc(AddrRef(kHb), DType::FP32, Access::Write, {64u}),
      };
      record_tpc_hbm_work(pt_tds, kSb, kSs, base, &plan);
      const std::vector<uint64_t> pb_hbm{0ull, kHb, kHb + 4096ull, kHb + 8192ull};
      const HwWorkMetrics r_hbm = resolve_graph_work(base, plan, pb_hbm, kSb, kSs);
      CHECK(r_hbm.mme_hbm_bytes == 3000ull && r_hbm.unknown_hbm_ops == 1u && r_hbm.known_hbm_ops == 1u);
      const std::vector<uint64_t> pb_sram{0ull, kSb, kHb + 4096ull, kSb + 8192ull};
      const HwWorkMetrics r_sram = resolve_graph_work(base, plan, pb_sram, kSb, kSs);
      CHECK(r_sram.mme_hbm_bytes == 2000ull && r_sram.unknown_hbm_ops == 0u &&
            r_sram.known_hbm_ops == 2u && r_sram.tpc_hbm_bytes == 256ull);
    }

    // S3-09, S3-10, S3-11, S3-12, S3-13, N3-07, N3-08, N3-09, N3-11, N3-13, N3-15, N3-16.
    {
      // Empty report JSON null gating & no active_pct.
      const std::string je = format_prof_report_json(ProfReport{});
      CHECK(je.find("\"bubble_pct\": null") != std::string::npos);
      CHECK(je.find("\"achieved_tflops\": null") != std::string::npos);
      CHECK(je.find("\"effective_hbm_gbs\": null") != std::string::npos);
      CHECK(je.find("\"physical_overlap_pct\": null") != std::string::npos);
      CHECK(je.find("\"nic_physical_tx_gbs\": null") != std::string::npos);
      CHECK(je.find("\"active_pct\"") == std::string::npos);

      // S3-12 union span + N3-11 comm_fork_host_ns==0 + mid-submit clip.
      std::vector<ProfSubmitInput> subs(3);
      subs[0].host_submit_ns = 1'000'000ull; subs[0].hw_end_ns = 3'000'000ull; subs[0].hw_ts_resolved = true;
      subs[0].tpc_ops = 1u; subs[0].work.known_hbm_ops = 1u; subs[0].work.tpc_hbm_bytes = 1024ull;
      subs[1].host_submit_ns = 2'000'000ull; subs[1].hw_end_ns = 4'000'000ull; subs[1].hw_ts_resolved = true;
      subs[1].is_comm = true; subs[1].comm_bytes = 1000ull; subs[1].comm_has_fork = true;
      subs[1].comm_fork_submit_idx = -1; subs[1].comm_fork_host_ns = 2'500'000ull;  // clips [2.5, 3.0] = 0.5 ms
      subs[2].host_submit_ns = 3'000'000ull; subs[2].hw_end_ns = 5'000'000ull; subs[2].hw_ts_resolved = true;
      subs[2].is_comm = true; subs[2].comm_bytes = 2000ull; subs[2].comm_has_fork = true;
      subs[2].comm_fork_submit_idx = -1; subs[2].comm_fork_host_ns = 0ull;  // invalid -> serial [4, 5] = 1 ms
      const ProfReport rs = analyze_prof_timeline({}, subs, 0u, 0u);
      CHECK(near_eq(rs.roofline.overlap_compute_window_ms, 0.5));
      CHECK(near_eq(rs.roofline.fork_to_join_span_ms, 2.5));  // [2.5, 4.0] U [4.0, 5.0] = 2.5 ms
      CHECK(rs.roofline.overlapped_comm_count == 1u && rs.roofline.serial_comm_count == 1u);

      // S3-13 RTR split + N3-15 RX-only excluded from TX BW denominator.
      ProfCommHwIntervalInput iv_tx{};
      iv_tx.hw_start_ns = 1'000'000ull; iv_tx.hw_rtr_end_ns = 3'000'000ull; iv_tx.hw_end_ns = 4'000'000ull;
      iv_tx.tx_bytes = 10'000'000ull; iv_tx.has_rtr = true; iv_tx.resolved = true;
      ProfCommHwIntervalInput iv_rx{};
      iv_rx.hw_start_ns = 5'000'000ull; iv_rx.hw_end_ns = 7'000'000ull;
      iv_rx.tx_bytes = 0ull; iv_rx.has_rtr = false; iv_rx.resolved = true;
      const ProfReport rr = analyze_prof_timeline({}, {}, 0u, 0u, {iv_tx, iv_rx});
      CHECK(near_eq(rr.roofline.comm_rtr_wait_ms, 2.0));
      CHECK(near_eq(rr.roofline.nic_physical_active_ms, 3.0));     // 1 ms TX + 2 ms RX
      CHECK(near_eq(rr.roofline.nic_physical_tx_active_ms, 1.0));  // 1 ms TX only
      CHECK(near_eq(rr.roofline.nic_physical_tx_gbs, 10.0));       // 10 MB / 1 ms

      // S3-11 inverted NIC & backward Compute TS -> timing_complete == false.
      ProfCommHwIntervalInput iv_inv{};
      iv_inv.hw_start_ns = 2'000'000ull; iv_inv.hw_end_ns = 1'000'000ull;
      iv_inv.tx_bytes = 1000ull; iv_inv.resolved = true;
      const ProfReport ri = analyze_prof_timeline({}, {}, 0u, 0u, {iv_inv});
      CHECK(!ri.timing_complete && ri.non_monotonic_hw_ts == 1u && ri.unresolved_hw_ts == 1u);

      // N3-08 distinct graph_id + N3-09 overhead isolation + S3-09/N3-13 scope comm & incl work.
      std::vector<ProfScopeInput> scs(2);
      scs[0].name = "outer"; scs[0].category = ProfCategory::Graph; scs[0].parent_idx = -1;
      scs[1].name = "inner"; scs[1].category = ProfCategory::Comm; scs[1].parent_idx = 0;
      std::vector<ProfSubmitInput> s2(3);
      s2[0].host_submit_ns = 1'000'000ull; s2[0].hw_end_ns = 2'000'000ull; s2[0].hw_ts_resolved = true;
      s2[0].leaf_scope_idx = 1; s2[0].mme_ops = 1u; s2[0].graph_id = 10u; s2[0].graph_step_idx = 1;
      s2[0].work.bf16_flops = 432'000'000'000ull; s2[0].work.known_mme_ops = 1u; s2[0].work.known_hbm_ops = 1u;
      s2[1].host_submit_ns = 1'500'000ull; s2[1].hw_end_ns = 2'500'000ull; s2[1].hw_ts_resolved = true;
      s2[1].is_profiler_overhead = true;  // 0.5 ms overhead -> NOT charged to s2[2]!
      s2[2].host_submit_ns = 2'000'000ull; s2[2].hw_end_ns = 3'500'000ull; s2[2].hw_ts_resolved = true;
      s2[2].leaf_scope_idx = 1; s2[2].is_comm = true; s2[2].comm_bytes = 8192ull;
      s2[2].graph_id = 20u; s2[2].graph_step_idx = 1;
      const ProfReport rm = analyze_prof_timeline(scs, s2, 0u, 2u);
      CHECK(rm.total_dispatches == 2u && rm.profiler_overhead_dispatches == 1u);
      CHECK(rm.profiler_overhead_ns == 500'000ull && rm.total_active_ns == 2'000'000ull);
      CHECK(rm.graph_steps.size() == 2u && rm.graph_steps[0].graph_id == 10u && rm.graph_steps[1].graph_id == 20u);
      CHECK(!rm.graph_steps[0].is_comm && rm.graph_steps[1].is_comm);
      bool saw_outer = false, saw_inner = false;
      for (const auto& sc : rm.scopes) {
        if (sc.name == "inner") { saw_inner = true; CHECK(sc.comm_bytes == 8192ull); }
        if (sc.name == "outer") { saw_outer = true; CHECK(sc.incl_comm_bytes == 8192ull && sc.incl_flops == 432'000'000'000ull); }
      }
      CHECK(saw_outer && saw_inner);

      // S3-10 pure-TPC in Graph scope + DynamicUnknown TPC -> effective_hbm_gbs null.
      ProfSubmitInput st1{};
      st1.host_submit_ns = 1'000'000ull; st1.hw_end_ns = 2'000'000ull; st1.hw_ts_resolved = true;
      st1.leaf_scope_idx = 0; st1.tpc_ops = 1u; st1.work.tpc_hbm_bytes = 1'000'000'000ull; st1.work.known_hbm_ops = 1u;
      ProfSubmitInput st2{};
      st2.host_submit_ns = 2'000'000ull; st2.hw_end_ns = 5'000'000ull; st2.hw_ts_resolved = true;
      st2.tpc_ops = 1u; st2.work.unknown_hbm_ops = 1u;
      const ProfReport rt = analyze_prof_timeline(scs, {st1, st2}, 0u, 0u);
      CHECK(near_eq(rt.roofline.pure_tpc_known_hw_ms, 1.0));
      CHECK(rt.roofline.pure_tpc_known_hbm_bytes == 1'000'000'000ull);
      CHECK(format_prof_report_json(rt).find("\"effective_hbm_gbs\": null") != std::string::npos);

      // N3-16 unaccounted MME dispatch (has_work == false).
      ProfSubmitInput su{};
      su.host_submit_ns = 1'000'000ull; su.hw_end_ns = 2'000'000ull; su.hw_ts_resolved = true;
      su.mme_ops = 1u; su.has_work = false;
      const ProfReport ru = analyze_prof_timeline({}, {su}, 0u, 0u);
      CHECK(ru.unaccounted_mme_dispatches == 1u && !ru.roofline.mme_flops_accounting_complete);
    }

    // N3-14: locale-independent JSON formatting.
    try {
      const std::locale prev = std::locale::global(std::locale("de_DE.UTF-8"));
      ProfSubmitInput sl{};
      sl.host_submit_ns = 1'000'000ull; sl.hw_end_ns = 2'500'000ull; sl.hw_ts_resolved = true;
      const std::string jl = format_prof_report_json(analyze_prof_timeline({}, {sl}, 0u, 0u));
      std::locale::global(prev);
      CHECK(jl.find("\"device_active_ms\": 1.5000") != std::string::npos);
    } catch (const std::runtime_error&) {
      // Locale not installed in container; std::locale::classic() still enforced.
    }
    std::printf("  PASS [29]: Step 3 M1-M4 profiler math, PatchedWorkPlan, FP16, RTR, scope & null-gating\n");
  }

  // [30] Gate 0 regressions: recursive *_ms null-gating, removed aliases, _gbs units,
  //      P1-M2 upper_bound/coverage_pct, P1-M3 2/3-level incl_* no-double-count,
  //      timeline edge cases, legacy hint removal, multi-subseg graph_steps, alias_pairs guard.
  {
    using namespace gaudirt::detail;
    auto near_eq = [](double a, double b, double eps = 1e-6) {
      return std::abs(a - b) <= eps;
    };
    auto expect_throws = [](auto&& fn) {
      try {
        fn();
        return false;
      } catch (const std::exception&) {
        return true;
      }
    };
    // 30a. Recursive scan: EVERY *_ms key except "host_ms" MUST be null when timing_complete==false,
    //      and NO deleted alias or ambiguous _gbps byte-rate key may appear.
    {
      std::vector<ProfScopeInput> scs(1);
      scs[0].name = "op"; scs[0].parent_idx = -1;
      scs[0].host_begin_ns = 100ull; scs[0].host_end_ns = 200'100ull;
      std::vector<ProfSubmitInput> subs(3);
      subs[0].host_submit_ns = 1'000'000ull; subs[0].hw_end_ns = 2'000'000ull;
      subs[0].hw_ts_resolved = true; subs[0].leaf_scope_idx = 0; subs[0].mme_ops = 1u;
      subs[0].graph_id = 7u; subs[0].graph_step_idx = 0; subs[0].graph_replay_id = 1u;
      subs[0].graph_step_label = "compute";
      subs[0].work.known_mme_ops = 1u; subs[0].work.bf16_flops = 100'000'000'000ull;
      subs[1].host_submit_ns = 2'000'000ull; subs[1].hw_end_ns = 3'000'000ull;
      subs[1].hw_ts_resolved = true; subs[1].tpc_ops = 1u;
      subs[1].work.known_hbm_ops = 1u; subs[1].work.tpc_hbm_bytes = 1024ull;
      subs[2].host_submit_ns = 3'000'000ull; subs[2].hw_ts_resolved = false;  // triggers incomplete!
      subs[2].is_comm = true; subs[2].comm_bytes = 4096ull;
      subs[2].graph_id = 7u; subs[2].graph_step_idx = 1; subs[2].graph_replay_id = 1u;
      const ProfReport ri = analyze_prof_timeline(scs, subs, 0u, 1u);
      CHECK(!ri.timing_complete);
      const std::string ji = format_prof_report_json(ri);
      CHECK(ji.find("\"fp16_tflops\":") != std::string::npos);
      CHECK(ji.find("\"hbm_gbs\":") != std::string::npos);
      const char* forbidden[] = {
          "\"mme_category_hw_ms\"", "\"nic_physical_data_ms\"", "\"comm_hw_ms\"",
          "\"comm_pct\"", "\"hbm_gbps\"", "\"effective_hbm_gbps\"",
          "\"achieved_gbps\"", "\"known_lower_bound_gbps\"", "\"active_pct\"",
      };
      for (const char* fk : forbidden) {
        CHECK(ji.find(fk) == std::string::npos);
      }
      size_t pos = 0u;
      size_t ms_checked = 0u;
      while ((pos = ji.find("_ms\":", pos)) != std::string::npos) {
        const size_t q = ji.rfind('"', pos);
        CHECK(q != std::string::npos);
        const std::string key = ji.substr(q + 1u, (pos + 3u) - (q + 1u));
        size_t vp = pos + 5u;
        while (vp < ji.size() && ji[vp] == ' ') ++vp;
        if (key == "host_ms") {
          CHECK(ji.compare(vp, 4u, "null") != 0);
        } else {
          CHECK(ji.compare(vp, 4u, "null") == 0);
          ++ms_checked;
        }
        pos = vp;
      }
      CHECK(ms_checked >= 25u);
    }

    // 30b. P1-M2: unknown-dtype MME, !has_work MME, and !has_work TPC/EDMA.
    {
      ProfSubmitInput s_unk_dt{};
      s_unk_dt.host_submit_ns = 1'000'000ull; s_unk_dt.hw_end_ns = 2'000'000ull;
      s_unk_dt.hw_ts_resolved = true; s_unk_dt.mme_ops = 1u;
      s_unk_dt.work.unknown_dtype_mme_ops = 1u; s_unk_dt.work.unknown_hbm_ops = 1u;
      const ProfReport rd = analyze_prof_timeline({}, {s_unk_dt}, 0u, 0u);
      CHECK(near_eq(rd.roofline.mme_coverage_pct, 0.0));
      const std::string jd = format_prof_report_json(rd);
      CHECK(jd.find("\"upper_bound_tflops\": null") != std::string::npos);
      CHECK(jd.find("\"upper_bound_peak_util_pct\": null") != std::string::npos);

      ProfSubmitInput s_nowork{};
      s_nowork.host_submit_ns = 1'000'000ull; s_nowork.hw_end_ns = 2'000'000ull;
      s_nowork.hw_ts_resolved = true; s_nowork.mme_ops = 2u; s_nowork.has_work = false;
      const ProfReport rn = analyze_prof_timeline({}, {s_nowork}, 0u, 0u);
      CHECK(near_eq(rn.roofline.mme_coverage_pct, 0.0));
      CHECK(near_eq(rn.roofline.hbm_coverage_pct, 0.0));
      CHECK(!rn.roofline.hbm_accounting_complete);
      CHECK(format_prof_report_json(rn).find("\"upper_bound_tflops\": null") != std::string::npos);

      ProfSubmitInput s_tpc_nw{};
      s_tpc_nw.host_submit_ns = 1'000'000ull; s_tpc_nw.hw_end_ns = 2'000'000ull;
      s_tpc_nw.hw_ts_resolved = true; s_tpc_nw.tpc_ops = 1u; s_tpc_nw.has_work = false;
      const ProfReport rt = analyze_prof_timeline({}, {s_tpc_nw}, 0u, 0u);
      CHECK(!rt.roofline.hbm_accounting_complete);
      CHECK(rt.roofline.tpc_unknown_dispatches == 1u);
      CHECK(near_eq(rt.roofline.hbm_coverage_pct, 0.0));
    }

    // 30c. P1-M3: 2-level & 3-level incl_* no-double-count (explicit & submit propagation).
    {
      std::vector<ProfScopeInput> s3(3);
      s3[0].name = "gp"; s3[0].parent_idx = -1; s3[0].flops = 0ull;
      s3[1].name = "p";  s3[1].parent_idx = 0;  s3[1].flops = 1000ull;
      s3[2].name = "c";  s3[2].parent_idx = 1;  s3[2].flops = 1000ull;
      const ProfReport r3 = analyze_prof_timeline(s3, {}, 0u, 0u);
      for (const auto& sc : r3.scopes) {
        CHECK(sc.incl_flops == 1000ull);
      }

      std::vector<ProfScopeInput> s2(2);
      s2[0].name = "par"; s2[0].parent_idx = -1; s2[0].flops = 1000ull; s2[0].hbm_bytes = 500ull;
      s2[1].name = "ch";  s2[1].parent_idx = 0;
      ProfSubmitInput sub{};
      sub.host_submit_ns = 1'000'000ull; sub.hw_end_ns = 2'000'000ull;
      sub.hw_ts_resolved = true; sub.leaf_scope_idx = 1; sub.mme_ops = 1u;
      sub.work.known_mme_ops = 1u; sub.work.bf16_flops = 1000ull; sub.work.mme_hbm_bytes = 500ull;
      const ProfReport r2 = analyze_prof_timeline(s2, {sub}, 0u, 0u);
      for (const auto& sc : r2.scopes) {
        CHECK(sc.incl_flops == 1000ull);
        CHECK(sc.incl_hbm_bytes == 500ull);
      }
    }

    // 30d. Timeline edge cases: overhead bubble, hw_start<=hw_end, t_fork clamp, 0-op overlap,
    //      multi-subseg graph_step count=1, legacy hint ignored, alias_pairs size mismatch.
    {
      std::vector<ProfSubmitInput> ov(2);
      ov[0].host_submit_ns = 1'000'000ull; ov[0].hw_end_ns = 2'000'000ull; ov[0].hw_ts_resolved = true;
      ov[1].host_submit_ns = 2'300'000ull; ov[1].hw_end_ns = 2'500'000ull; ov[1].hw_ts_resolved = true;
      ov[1].is_profiler_overhead = true;
      const ProfReport rov = analyze_prof_timeline({}, ov, 0u, 0u);
      CHECK(rov.profiler_overhead_ns == 500'000ull);  // 300 us bubble + 200 us dur
      CHECK(rov.total_bubble_ns == 0ull);

      // prev_end < t_end < host_submit_ns -> hw_dur == 0, bubble == 500 us (no wrap/double-count).
      std::vector<ProfSubmitInput> sk(2);
      sk[0].host_submit_ns = 1'000'000ull; sk[0].hw_end_ns = 2'000'000ull; sk[0].hw_ts_resolved = true;
      sk[1].host_submit_ns = 3'000'000ull; sk[1].hw_end_ns = 2'500'000ull; sk[1].hw_ts_resolved = true;
      const ProfReport rsk = analyze_prof_timeline({}, sk, 0u, 0u);
      CHECK(!rsk.timing_complete && rsk.non_monotonic_hw_ts == 1u);
      CHECK(rsk.total_active_ns == 1'000'000ull && rsk.total_bubble_ns == 500'000ull);

      // t_fork clamped up to comm_fork_host_ns + 0-op barrier excluded from overlap_compute_ivs.
      std::vector<ProfSubmitInput> fk(4);
      fk[0].host_submit_ns = 1'000'000ull; fk[0].hw_end_ns = 2'000'000ull; fk[0].hw_ts_resolved = true; fk[0].mme_ops = 1u;
      fk[1].host_submit_ns = 2'000'000ull; fk[1].hw_end_ns = 3'000'000ull; fk[1].hw_ts_resolved = true; fk[1].tpc_ops = 1u;
      fk[2].host_submit_ns = 3'000'000ull; fk[2].hw_end_ns = 4'000'000ull; fk[2].hw_ts_resolved = true;  // 0-op barrier!
      fk[3].host_submit_ns = 3'000'000ull; fk[3].hw_end_ns = 5'000'000ull; fk[3].hw_ts_resolved = true;
      fk[3].is_comm = true; fk[3].comm_has_fork = true; fk[3].comm_fork_submit_idx = 0;
      fk[3].comm_fork_host_ns = 2'400'000ull;
      const ProfReport rfk = analyze_prof_timeline({}, fk, 0u, 0u);
      CHECK(near_eq(rfk.roofline.overlap_compute_window_ms, 0.6, 1e-3));  // [2.4, 3.0], NOT [2.0, 4.0]

      // Multi-subseg graph_step sharing graph_replay_id=1 -> count=1, summed hw_ns, label kept.
      std::vector<ProfSubmitInput> ms(2);
      ms[0].host_submit_ns = 1'000'000ull; ms[0].hw_end_ns = 2'000'000ull; ms[0].hw_ts_resolved = true;
      ms[0].tpc_ops = 1u; ms[0].graph_id = 42u; ms[0].graph_step_idx = 0; ms[0].graph_replay_id = 1u;
      ms[0].graph_step_label = "static_pred";
      ms[1].host_submit_ns = 2'000'000ull; ms[1].hw_end_ns = 3'500'000ull; ms[1].hw_ts_resolved = true;
      ms[1].tpc_ops = 2u; ms[1].graph_id = 42u; ms[1].graph_step_idx = 0; ms[1].graph_replay_id = 1u;
      ms[1].graph_step_label = "static_pred";
      const ProfReport rms = analyze_prof_timeline({}, ms, 0u, 1u);
      CHECK(rms.graph_steps.size() == 1u && rms.graph_steps[0].count == 1u);
      CHECK(rms.graph_steps[0].hw_ns == 2'500'000ull && rms.graph_steps[0].tpc_ops == 3u);
      CHECK(rms.graph_steps[0].label == "static_pred");

      // Legacy accessed_bytes_hint without ExactHint mode is ignored.
      TensorDesc td = make_contiguous_tensor_desc(AddrRef(0x100000ull), DType::FP32, Access::Read, {64u});
      td.accessed_bytes_hint = 999999ull;  // mode stays DenseDescriptor
      const TpcHbmWork tw = compute_tpc_hbm_work({td}, 0ull, 0ull);
      CHECK(!tw.unknown && tw.bytes == 256ull);

      // compute_static_pred_alias_pairs size-mismatch guard.
      struct DummySpOp {
        PredicateRef predicate{};
        std::vector<Interval> reads;
        std::vector<Interval> writes;
      };
      std::vector<DummySpOp> dops(2);
      std::vector<StaticPredOpSummary> dsums(1);
      StaticPredDagPlan ddag{};
      CHECK(expect_throws([&]() { (void)compute_static_pred_alias_pairs(dops, dsums, ddag); }));
    }
    std::printf("  PASS [30]: Gate 0 recursive *_ms null-gating, P1-M2/M3, timeline, _gbs units & alias guard\n");
  }

  // [31] Comm DirectVaMode rank-invariant protocol selection guards
  {
    // Direct VA mode SSOT: depends strictly on collective execution mode, never local reg_table/inplace.
    CHECK(select_direct_va_mode(/*allow_dynamic=*/false, /*cached=*/false) == DirectVaMode::RegTable);
    CHECK(select_direct_va_mode(/*allow_dynamic=*/false, /*cached=*/true)  == DirectVaMode::RegTable);
    CHECK(select_direct_va_mode(/*allow_dynamic=*/true,  /*cached=*/true)  == DirectVaMode::Cached);
    CHECK(select_direct_va_mode(/*allow_dynamic=*/true,  /*cached=*/false) == DirectVaMode::DynamicExchange);
    std::printf("  PASS [31]: Comm DirectVaMode rank-invariant protocol selection guards\n");
  }

  // [32] Graph-Level Ephemeral HBM -> 48 MiB SRAM Promotion Planner & MME Translation Parity
  {
    using namespace gaudirt;
    using namespace gaudirt::detail;

    constexpr uint64_t kSramBase = 0x1000007FF0000000ULL;
    constexpr uint64_t kSramSize = 48ull * 1024ull * 1024ull;
    constexpr uint64_t kHbmBase = 0x1000100000000000ULL;
    constexpr uint64_t kMiB = 1024ull * 1024ull;

    auto mk_op = [](uint64_t idx, bool is_comm, bool pred,
                    std::vector<SramPromoteOperand> oprs) -> SramPromoteOp {
      return SramPromoteOp{idx, is_comm, pred, std::move(oprs)};
    };
    auto mk_w = [](uint64_t addr, uint64_t sz, bool dense = true) -> SramPromoteOperand {
      return SramPromoteOperand{addr, sz, sz, false, true, dense, false, false};
    };
    auto mk_r = [](uint64_t addr, uint64_t sz) -> SramPromoteOperand {
      return SramPromoteOperand{addr, sz, sz, true, false, false, false, false};
    };
    auto mk_rw = [](uint64_t addr, uint64_t sz) -> SramPromoteOperand {
      return SramPromoteOperand{addr, sz, sz * 2ull, true, true, false, false, false};
    };

    // 32a. 2D packing around a 46 MiB MoE SRAM obstacle + bucket-slack 256B trim + persistent prefetch obstacle.
    {
      const uint64_t h0 = kHbmBase + 0x00000000ull;  // 16 MiB bucket, only [0x200..0x200+512 KiB) touched -> trimmed to 512 KiB!
      const uint64_t h1 = kHbmBase + 0x02000000ull;  // 1 MiB during 46 MiB MoE -> fits in [46 MiB, 47 MiB)!
      const uint64_t h2 = kHbmBase + 0x03000000ull;  // 4 MiB after MoE -> reuses [0, 4 MiB)!
      const uint64_t h3 = kHbmBase + 0x04000000ull;  // 3 MiB during 46 MiB MoE -> does NOT fit (only 2 MiB left), spills to HBM!

      std::vector<SramPromoteOp> ops;
      // Op 0: write h0 (offset +0x200, len 512 KiB) + prefetch SRAM [0, 2 MiB)
      ops.push_back(mk_op(0, false, false, {mk_w(h0 + 0x200, 512u * 1024u), mk_w(kSramBase, 2u * kMiB)}));
      // Op 1: read h0 (still concurrent with prefetched SRAM [0, 2 MiB) live until Op 2!)
      ops.push_back(mk_op(1, false, false, {mk_r(h0 + 0x200, 512u * 1024u)}));
      // Op 2: read prefetched SRAM [0, 2 MiB) -> obstacle [0, 2] x [0, 2 MiB)!
      ops.push_back(mk_op(2, false, false, {mk_r(kSramBase, 2u * kMiB)}));
      // Op 3..5: MoE uses SRAM [0, 46 MiB), while h1 (1 MiB) and h3 (3 MiB) are live across [3, 5]
      ops.push_back(mk_op(3, false, false, {mk_w(kSramBase, 46u * kMiB), mk_w(h1, 1u * kMiB), mk_w(h3, 3u * kMiB)}));
      ops.push_back(mk_op(4, false, false, {mk_r(kSramBase, 46u * kMiB)}));
      ops.push_back(mk_op(5, false, false, {mk_r(h1, 1u * kMiB), mk_r(h3, 3u * kMiB)}));
      // Op 6..7: post-MoE h2 (4 MiB) -> SRAM is completely free again!
      ops.push_back(mk_op(6, false, false, {mk_w(h2, 4u * kMiB)}));
      ops.push_back(mk_op(7, false, false, {mk_r(h2, 4u * kMiB)}));

      std::vector<EphemeralCandidate> cands = {
          {h0, 16u * kMiB, 0u, 3u},
          {h1, 1u * kMiB, 3u, 6u},
          {h3, 3u * kMiB, 3u, 6u},
          {h2, 4u * kMiB, 6u, 8u},
      };
      const auto plan = plan_sram_promotions(ops, cands, kSramBase, kSramSize);
      CHECK(plan.promoted.size() == 3u);
      bool found_h0 = false, found_h1 = false, found_h2 = false;
      for (const auto& d : plan.promoted) {
        if (d.candidate_idx == 0u) {
          found_h0 = true;
          CHECK(d.sub_base == h0 + 0x200u);
          CHECK(d.sub_end - d.sub_base == 512u * 1024u);
          // Must avoid persistent prefetch obstacle [0, 2 MiB) live across [0, 2]!
          CHECK(d.sram_addr == kSramBase + 2u * kMiB);
        } else if (d.candidate_idx == 1u) {
          found_h1 = true;
          CHECK(d.sram_addr == kSramBase + 46u * kMiB);
        } else if (d.candidate_idx == 3u) {
          found_h2 = true;
          CHECK(d.sram_addr == kSramBase);
        }
      }
      CHECK(found_h0 && found_h1 && found_h2);
      CHECK(plan.total_hbm_bytes_saved == (512u * 1024u + 1u * kMiB + 4u * kMiB) * 2ull);
      CHECK(plan.peak_sram_bytes == 47u * kMiB);
    }

    // 32b. Multi-generation reuse on the SAME HBM block:
    //   - Gen 1 [0, 2) + Gen 2 [2, 4) (both ephemeral) -> both promoted cleanly.
    //   - Gen 1 [0, 2) where Gen 2 at op 2 writes-then-reads (escaped, NOT marked ephemeral) -> Gen 1 STILL promoted!
    //   - Buggy early free: Gen 1 marked [0, 2), op 2 READS without prior write -> Gen 1 REJECTED fail-closed!
    {
      const uint64_t hb = kHbmBase + 0x10000000ull;
      // Both gens ephemeral
      {
        std::vector<SramPromoteOp> ops = {
            mk_op(0, false, false, {mk_w(hb, 1u * kMiB)}),
            mk_op(1, false, false, {mk_r(hb, 1u * kMiB)}),
            mk_op(2, false, false, {mk_w(hb, 1u * kMiB)}),
            mk_op(3, false, false, {mk_r(hb, 1u * kMiB)}),
        };
        std::vector<EphemeralCandidate> cands = {
            {hb, 1u * kMiB, 0u, 2u},
            {hb, 1u * kMiB, 2u, 4u},
        };
        const auto plan = plan_sram_promotions(ops, cands, kSramBase, kSramSize);
        CHECK(plan.promoted.size() == 2u);
        CHECK(plan.promoted[0].sram_addr == kSramBase);
        CHECK(plan.promoted[1].sram_addr == kSramBase);
      }
      // Gen 1 ephemeral, Gen 2 escapes (dense overwrite at op 2 kills Gen 1)
      {
        std::vector<SramPromoteOp> ops = {
            mk_op(0, false, false, {mk_w(hb, 1u * kMiB)}),
            mk_op(1, false, false, {mk_r(hb, 1u * kMiB)}),
            mk_op(2, false, false, {mk_w(hb, 1u * kMiB)}),
            mk_op(3, false, false, {mk_r(hb, 1u * kMiB)}),
        };
        std::vector<EphemeralCandidate> cands = {{hb, 1u * kMiB, 0u, 2u}};
        const auto plan = plan_sram_promotions(ops, cands, kSramBase, kSramSize);
        CHECK(plan.promoted.size() == 1u);
      }
      // Buggy early free: op 2 reads hb without overwriting -> MUST REJECT!
      {
        std::vector<SramPromoteOp> ops = {
            mk_op(0, false, false, {mk_w(hb, 1u * kMiB)}),
            mk_op(1, false, false, {mk_r(hb, 1u * kMiB)}),
            mk_op(2, false, false, {mk_r(hb, 1u * kMiB)}),
        };
        std::vector<EphemeralCandidate> cands = {{hb, 1u * kMiB, 0u, 2u}};
        const auto plan = plan_sram_promotions(ops, cands, kSramBase, kSramSize);
        CHECK(plan.promoted.empty());
      }
    }

    // 32c. Fail-closed rejections: Comm RDMA, straddling, write-before-read (ReadWrite,
    //      predicated first write, non-dense write), predicate line, forbidden range.
    {
      const uint64_t b0 = kHbmBase + 0x20000000ull;  // Comm RDMA
      const uint64_t b1 = kHbmBase + 0x21000000ull;  // Partial straddling
      const uint64_t b2 = kHbmBase + 0x22000000ull;  // ReadWrite first access (accumulate / in-place)
      const uint64_t b3 = kHbmBase + 0x23000000ull;  // Predicated first write
      const uint64_t b4 = kHbmBase + 0x24000000ull;  // Non-dense write (DynamicUnknown / strided)
      const uint64_t b5 = kHbmBase + 0x25000000ull;  // QMAN predicate line
      const uint64_t b6 = kHbmBase + 0x26000000ull;  // Forbidden range

      SramPromoteOperand pred_line_opr{b5, 256u, 0u, true, false, false, false, true};
      std::vector<SramPromoteOp> ops = {
          mk_op(0, false, false, {mk_w(b0, 4096u), mk_w(b1, 8192u), mk_rw(b2, 4096u),
                                  mk_w(b4, 4096u, /*dense=*/false), mk_w(b5, 256u), mk_w(b6, 4096u)}),
          mk_op(1, true,  false, {mk_r(b0, 4096u)}),  // Comm reads b0!
          mk_op(2, false, true,  {mk_w(b3, 4096u), pred_line_opr}),
          mk_op(3, false, false, {mk_r(b1, 4096u), mk_r(b2, 4096u), mk_r(b3, 4096u),
                                  mk_r(b4, 4096u), mk_r(b6, 4096u)}),
      };
      std::vector<EphemeralCandidate> cands = {
          {b0, 4096u, 0u, 4u},
          {b1, 4096u, 0u, 4u},  // op 0 writes 8192B straddling 4096B candidate!
          {b2, 4096u, 0u, 4u},
          {b3, 4096u, 0u, 4u},
          {b4, 4096u, 0u, 4u},
          {b5, 256u,  0u, 4u},
          {b6, 4096u, 0u, 4u},
      };
      std::vector<SramForbiddenRange> forb = {{b6 + 1024u, b6 + 2048u}};
      const auto plan = plan_sram_promotions(ops, cands, kSramBase, kSramSize, forb);
      CHECK(plan.promoted.empty());
    }

    // 32d. HazardEngine replay WAR/WAW proof when 2 promoted tensors share 1 SRAM address
    //      across MME and TPC, plus MME words[2..7] translation bit-exact parity check.
    {
      const uint64_t hA = kHbmBase + 0x30000000ull;
      const uint64_t hB = kHbmBase + 0x31000000ull;
      const uint64_t hT1 = kHbmBase + 0x32000000ull;
      const uint64_t hT2 = kHbmBase + 0x33000000ull;
      const uint64_t hOut = kHbmBase + 0x34000000ull;

      // Before promotion: T1 and T2 are distinct HBM addresses -> MME2 has NO wait on TPC1.
      HazardEngine hz_before;
      Interval iv_a = Interval::make(AddrRef(hA), 4096u);
      Interval iv_b = Interval::make(AddrRef(hB), 4096u);
      Interval iv_t1 = Interval::make(AddrRef(hT1), 4096u);
      Interval iv_t2 = Interval::make(AddrRef(hT2), 4096u);
      Interval iv_out = Interval::make(AddrRef(hOut), 4096u);
      Interval mme1_r[2] = {iv_a, iv_b};
      (void)hz_before.add_op(EngineKind::Mme, 1u, mme1_r, 2u, &iv_t1, 1u);
      (void)hz_before.add_op(EngineKind::Tpc, 1u, &iv_t1, 1u, &iv_out, 1u);
      const OpStamp mme2_before = hz_before.add_op(EngineKind::Mme, 1u, mme1_r, 2u, &iv_t2, 1u);
      CHECK(mme2_before.tpc == 0u);  // No hazard when T1 != T2

      // After promotion: T1 and T2 both map to kSramBase -> replayed HazardEngine MUST insert
      // a WAR Virtual SOB wait (mme2 waits on tpc >= 1) before overwriting kSramBase!
      HazardEngine hz_after;
      Interval iv_sram = Interval::make(AddrRef(kSramBase), 4096u);
      (void)hz_after.add_op(EngineKind::Mme, 1u, mme1_r, 2u, &iv_sram, 1u);
      (void)hz_after.add_op(EngineKind::Tpc, 1u, &iv_sram, 1u, &iv_out, 1u);
      const OpStamp mme2_after = hz_after.add_op(EngineKind::Mme, 1u, mme1_r, 2u, &iv_sram, 1u);
      CHECK(mme2_after.tpc == 1u);

      // MME descriptor words[2..7] translation parity: shifting a 256B-aligned HBM GEMM
      // into SRAM via delta = sram_slot - sub_base must be bit-for-bit identical to building
      // the GEMM descriptor directly with SRAM addresses!
      GemmParams gp_hbm{};
      gp_hbm.addr_a = AddrRef(hT1 + 128u);  // 128B-aligned sub-slice inside 256B-aligned hT1
      gp_hbm.addr_b = AddrRef(hB);
      gp_hbm.addr_c = AddrRef(hT2);
      gp_hbm.M = 64u;
      gp_hbm.N = 128u;
      gp_hbm.K = 128u;
      gp_hbm.dtype_in = DType::BF16;
      gp_hbm.dtype_out = DType::BF16;

      GemmParams gp_sram = gp_hbm;
      const uint64_t sram_a_slot = kSramBase + 0x10000ull;
      const uint64_t sram_c_slot = kSramBase + 0x20000ull;
      gp_sram.addr_a = AddrRef(sram_a_slot + 128u);
      gp_sram.addr_c = AddrRef(sram_c_slot);

      auto acts_hbm = build_gemm_activations(gp_hbm);
      const auto acts_sram = build_gemm_activations(gp_sram);
      CHECK(acts_hbm.size() == acts_sram.size() && !acts_hbm.empty());
      const uint64_t da = sram_a_slot - hT1;
      const uint64_t dc = sram_c_slot - hT2;
      auto add64 = [](Gaudi2MmeDesc& d, size_t widx, uint64_t delta) {
        const uint64_t cur = static_cast<uint64_t>(d.words[widx]) |
                             (static_cast<uint64_t>(d.words[widx + 1u]) << 32);
        const uint64_t nxt = cur + delta;
        d.words[widx] = static_cast<uint32_t>(nxt & 0xFFFFFFFFull);
        d.words[widx + 1u] = static_cast<uint32_t>(nxt >> 32);
      };
      for (size_t i = 0u; i < acts_hbm.size(); ++i) {
        for (int core = 0; core < 2; ++core) {
          add64(acts_hbm[i].mme[core], 4u, da);
          add64(acts_hbm[i].mme[core], 2u, dc);
          CHECK(acts_hbm[i].mme[core].words == acts_sram[i].mme[core].words);
        }
      }
    }
    std::printf("  PASS [32]: Graph-level Ephemeral HBM->SRAM Promotion Planner, Fail-Closed Guards, WAR Replay & MME Translation Parity\n");
  }

  // [33] Runtime SRF-Bounded Outer-Dim Alias Span Validation & Profiler Honesty Guard
  {
    using namespace gaudirt::detail;
    auto throws_invalid = [](auto&& fn) -> bool {
      try {
        fn();
        return false;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };
    // 33a. Contiguous capacity-bucketed [5120, 1024] BF16 (row = 10240 B, full = 10485760 B)
    constexpr uint32_t kCapT = 1024u;
    constexpr uint64_t kRowB = 5120ull * 2ull;
    constexpr size_t kFullB = static_cast<size_t>(kCapT * kRowB);
    const AddrRef p_x(0ull, 1u, 1u, 0);
    const AddrRef p_o(0ull, 1u, 2u, 0);
    const Interval iv_x = Interval::make_srf_bounded(p_x, kFullB, /*srf_pid=*/3u, kCapT, kRowB);
    const Interval iv_o = Interval::make_srf_bounded(p_o, kFullB, /*srf_pid=*/3u, kCapT, kRowB);
    const std::vector<UnorderedAliasPair> pairs{{iv_x, iv_o}};

    const uint64_t x_addr = 0x100000000ull;
    const uint64_t adj_513 = x_addr + 513ull * kRowB;
    {
      const std::vector<uint32_t> srf_513{0u, 0u, 0u, 513u};
      const std::vector<uint32_t> srf_514{0u, 0u, 0u, 514u};
      const std::vector<uint32_t> srf_0{0u, 0u, 0u, 0u};
      const std::vector<uint32_t> srf_oob{0u, 0u, 0u, kCapT + 1u};
      // Adjacent allocation for T=513 PASSES when SRF=513!
      HazardEngine::validate_runtime_aliases(pairs, {0ull, x_addr, adj_513, 0ull}, &srf_513);
      // Overlap within [0, 513) MUST throw!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(
            pairs, {0ull, x_addr, x_addr + 512ull * kRowB, 0ull}, &srf_513);
      }));
      // Increasing SRF to 514 causes [x, x+514*row) to overlap adj_513 -> MUST throw!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(pairs, {0ull, x_addr, adj_513, 0ull}, &srf_514);
      }));
      // SRF=0 means full cap_T=1024 -> overlaps adj_513 -> MUST throw!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(pairs, {0ull, x_addr, adj_513, 0ull}, &srf_0);
      }));
      // SRF > cap_T -> fail-fast MUST throw!
      CHECK(throws_invalid([&] {
        HazardEngine::validate_runtime_aliases(
            pairs, {0ull, x_addr, x_addr + 2ull * kFullB, 0ull}, &srf_oob);
      }));
    }

    // 33b. Strided tensor [5120, 1024] with stride {1, 8192} BF16: exact tight span check.
    constexpr uint64_t kStrB = 8192ull * 2ull;
    constexpr size_t kStrFullB = static_cast<size_t>((kCapT - 1u) * kStrB + kRowB);
    const Interval iv_sx = Interval::make_srf_bounded(p_x, kStrFullB, 3u, kCapT, kStrB);
    const Interval iv_so = Interval::make_srf_bounded(p_o, kStrFullB, 3u, kCapT, kStrB);
    const std::vector<UnorderedAliasPair> str_pairs{{iv_sx, iv_so}};
    const std::vector<uint32_t> srf_513{0u, 0u, 0u, 513u};
    const uint64_t tight_end = x_addr + 512ull * kStrB + kRowB;
    HazardEngine::validate_runtime_aliases(str_pairs, {0ull, x_addr, tight_end, 0ull}, &srf_513);
    CHECK(throws_invalid([&] {
      HazardEngine::validate_runtime_aliases(
          str_pairs, {0ull, x_addr, tight_end - 2ull, 0ull}, &srf_513);
    }));

    // 33c. TensorDesc::with_valid_outer_dim automatically marks patched tensors DynamicUnknown
    //      so profiler never substitutes cap_T for dynamic valid_tokens.
    const TensorDesc td_static =
        make_contiguous_tensor_desc(p_x, DType::BF16, Access::Read, {5120u, kCapT})
            .with_valid_outer_dim(SrfArg(0u));
    CHECK(td_static.hbm_bytes_mode == HbmBytesMode::DenseDescriptor);
    const TensorDesc td_dyn =
        make_contiguous_tensor_desc(p_x, DType::BF16, Access::Read, {5120u, kCapT})
            .with_valid_outer_dim(SrfArg(0u, 1u, 3u));
    CHECK(td_dyn.hbm_bytes_mode == HbmBytesMode::DynamicUnknown);
    CHECK(td_dyn.valid_outer_dim.is_patched());
    std::printf("  PASS [33]: Runtime SRF-Bounded Outer-Dim Alias Span Validation & Profiler Honesty Guard\n");
  }

  // [34] On-chip SRAM TPC Kernel Code Pool plan + coalescing free-list allocator
  {
    constexpr uint64_t kSramBase = 0x1000fffffd000000ull;
    constexpr uint32_t kSram48M = 48u * 1024u * 1024u;
    // Standard 48 MiB Gaudi2 SRAM -> 46 MiB data SRAM + 2 MiB code pool at top.
    const SramCodePoolPlan p48 = compute_sram_code_pool_plan(kSramBase, kSram48M);
    CHECK(p48.code_size == kDefaultSramCodePoolBytes);
    CHECK(p48.data_sram_size == kSram48M - kDefaultSramCodePoolBytes);
    CHECK(p48.code_base == kSramBase + p48.data_sram_size);
    CHECK((p48.code_base & 255ull) == 0ull);
    CHECK(same_4g_window(p48.code_base, p48.code_size));

    // Unaligned raw_sram_size (e.g. SCAL reserved top bytes) stays 256B-aligned and strictly in-bounds.
    const SramCodePoolPlan p_scal = compute_sram_code_pool_plan(kSramBase, kSram48M - 2048u);
    CHECK(p_scal.code_size == kDefaultSramCodePoolBytes);
    CHECK(p_scal.data_sram_size + p_scal.code_size <= kSram48M - 2048u);
    CHECK(p_scal.code_base == kSramBase + p_scal.data_sram_size);

    // Small SRAM (< 8 MiB) caps code reservation at <= 25% of SRAM.
    const SramCodePoolPlan p_small = compute_sram_code_pool_plan(kSramBase, 4u * 1024u * 1024u);
    CHECK(p_small.code_size == 1u * 1024u * 1024u);
    CHECK(p_small.data_sram_size == 3u * 1024u * 1024u);

    // Zero/invalid inputs disable pool safely without underflow.
    CHECK(compute_sram_code_pool_plan(0ull, kSram48M).code_size == 0u);
    CHECK(compute_sram_code_pool_plan(kSramBase, 512u).code_size == 0u);
    CHECK(compute_sram_code_pool_plan(kSramBase, kSram48M, 0u).code_size == 0u);

    // Free-list allocation, alignment, left/right/both coalescing, overflow, and double-free guard.
    SramCodePool pool(p48.code_base, 1024u);
    CHECK(pool.capacity() == 1024u && pool.used() == 0u && pool.free_block_count() == 1u);
    const uint64_t a = pool.try_alloc(100u);  // rounds up to 256
    const uint64_t b = pool.try_alloc(256u);
    const uint64_t c = pool.try_alloc(512u);
    CHECK(a == p48.code_base && b == p48.code_base + 256u && c == p48.code_base + 512u);
    CHECK(pool.used() == 1024u && pool.peak_used() == 1024u &&
          pool.free_bytes() == 0u && pool.free_block_count() == 0u);
    CHECK(pool.try_alloc(256u) == 0ull);  // full -> returns 0 for HBM fallback
    pool.record_hbm_spill(256u);
    CHECK(pool.live_spill_count() == 1u && pool.live_spill_bytes() == 256u &&
          pool.total_spill_count() == 1u && pool.total_spill_bytes() == 256u);
    pool.release_hbm_spill(256u);
    CHECK(pool.live_spill_count() == 0u && pool.live_spill_bytes() == 0u &&
          pool.total_spill_count() == 1u && pool.total_spill_bytes() == 256u);

    // Free outer blocks [0..256) and [512..1024), then free middle [256..512) -> single coalesced 1024B block!
    pool.free(a, 256u);
    pool.free(c, 512u);
    CHECK(pool.used() == 256u && pool.free_block_count() == 2u);
    // Double-free / out-of-range free are safe no-ops.
    pool.free(a, 256u);
    pool.free(p48.code_base - 256u, 256u);
    pool.free(p48.code_base + 1024u, 256u);
    CHECK(pool.used() == 256u && pool.free_block_count() == 2u);
    // Free middle block -> merges both neighbors back into 1 full 1024B block.
    pool.free(b, 256u);
    CHECK(pool.used() == 0u && pool.free_bytes() == 1024u && pool.free_block_count() == 1u);
    const uint64_t full = pool.try_alloc(1024u);
    CHECK(full == p48.code_base && pool.used() == 1024u);
    pool.free(full, 1024u);
    CHECK(pool.used() == 0u && pool.free_block_count() == 1u);

    // Content-addressed weak_ptr deduplication table: hit, exact-byte match, race winner, auto-evict.
    struct DummyAlloc {
      uint64_t addr = 0;
      uint64_t hash = 0;
      uint64_t id = 0;
      std::weak_ptr<TpcCodeDedupTable<DummyAlloc>> tbl;
      ~DummyAlloc() {
        if (id != 0ull) {
          if (auto t = tbl.lock()) t->erase(hash, id);
        }
      }
    };
    auto dedup = std::make_shared<TpcCodeDedupTable<DummyAlloc>>();
    const std::vector<uint8_t> code_a(256u, 0xA5u);
    const std::vector<uint8_t> code_b(256u, 0x5Au);
    const uint64_t ha = hash_tpc_code_bytes(code_a.data(), code_a.size());
    const uint64_t hb = hash_tpc_code_bytes(code_b.data(), code_b.size());
    CHECK(ha != hb);
    CHECK(!dedup->find_live(ha, code_a.data(), code_a.size()));
    {
      auto cand1 = std::make_shared<DummyAlloc>();
      cand1->addr = 0x1000u;
      auto pub1 = dedup->publish_or_get(ha, code_a, cand1, [&](uint64_t id) {
        cand1->tbl = dedup; cand1->hash = ha; cand1->id = id;
      });
      CHECK(pub1.get() == cand1.get() && dedup->live_count() == 1u && dedup->dedup_hits() == 0u);
      // Exact hit returns same pointer and increments dedup_hits.
      auto hit = dedup->find_live(ha, code_a.data(), code_a.size());
      CHECK(hit.get() == cand1.get() && dedup->dedup_hits() == 1u);
      // Forced same-bucket different bytes must NOT match (exact byte comparison).
      CHECK(!dedup->find_live(ha, code_b.data(), code_b.size()));
      // Racing publish_or_get for identical bytes returns existing winner and drops loser cleanly.
      auto cand_race = std::make_shared<DummyAlloc>();
      cand_race->addr = 0x2000u;
      bool race_inserted = false;
      auto winner = dedup->publish_or_get(ha, code_a, cand_race, [&](uint64_t) {
        race_inserted = true;
      });
      CHECK(!race_inserted && winner.get() == cand1.get() &&
            dedup->live_count() == 1u && dedup->dedup_hits() == 2u);
    }
    // Dropping last strong ref auto-evicts from dedup table.
    CHECK(dedup->live_count() == 0u);
    CHECK(!dedup->find_live(ha, code_a.data(), code_a.size()));
    std::printf("  PASS [34]: On-Chip SRAM TPC Kernel Code Pool Plan, Free-List & Content Dedup\n");
  }

  // [35] Phase G2 L0 Safety Regressions: SyncPool underflow OOB, TPC ELF bounds/NUL/metadata,
  //      SramCodePool single-lock snapshot, and SramPromote live-in / live-out / patched SRAM.
  {
    // 35a. SyncPool::Bitmap::free unsigned underflow when hw_idx >= base + capacity.
    SyncPool sp;
    sp.init_mock(0xDEADBEEFull);
    const SobRef s0 = sp.alloc_sob(SyncDomain::ComputeDcore0, 1u);
    CHECK(s0.valid());
    bool threw_oob = false;
    try {
      SobRef bogus = s0;
      bogus.sm_idx += 50000u;  // Far past base_idx + capacity -> must NOT underflow!
      sp.free_sob(bogus);
    } catch (const std::invalid_argument&) {
      threw_oob = true;
    }
    CHECK(threw_oob);
    sp.free_sob(s0);

    // 35b. TPC ELF parser: sh_offset + sh_size overflow, unterminated .shstrtab, truncated .tpc_metadata.
    auto make_minimal_elf64 = [](uint64_t shstr_off, uint64_t shstr_sz,
                                 const char* shstr_bytes, size_t shstr_len,
                                 uint32_t s1_name, uint64_t s1_off, uint64_t s1_sz) {
      std::vector<uint8_t> buf(512u, 0u);
      Elf64_Ehdr eh{};
      std::memcpy(eh.e_ident, ELFMAG, SELFMAG);
      eh.e_ident[EI_CLASS] = ELFCLASS64;
      eh.e_shoff = 128u;
      eh.e_shentsize = sizeof(Elf64_Shdr);
      eh.e_shnum = 3u;
      eh.e_shstrndx = 2u;
      std::memcpy(buf.data(), &eh, sizeof(eh));

      Elf64_Shdr sh1{};
      sh1.sh_name = s1_name;
      sh1.sh_offset = s1_off;
      sh1.sh_size = s1_sz;
      std::memcpy(buf.data() + 128u + sizeof(Elf64_Shdr) * 1u, &sh1, sizeof(sh1));

      Elf64_Shdr sh2{};
      sh2.sh_name = 0u;
      sh2.sh_offset = shstr_off;
      sh2.sh_size = shstr_sz;
      std::memcpy(buf.data() + 128u + sizeof(Elf64_Shdr) * 2u, &sh2, sizeof(sh2));

      if (shstr_bytes && shstr_len > 0u && shstr_off + shstr_len <= buf.size()) {
        std::memcpy(buf.data() + shstr_off, shstr_bytes, shstr_len);
      }
      return buf;
    };

    // Unterminated .shstrtab -> must throw (no OOB strcmp).
    {
      const char bad_str[6] = {'.', 't', 'e', 'x', 't', 'X'};
      auto elf = make_minimal_elf64(400u, 6u, bad_str, 6u, 0u, 350u, 32u);
      bool threw = false;
      try {
        (void)parse_tpc_elf_bytes(elf.data(), elf.size());
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw);
    }
    // Overflowing .text sh_offset + sh_size -> must throw.
    {
      const char ok_str[] = "\0.text";
      auto elf = make_minimal_elf64(400u, sizeof(ok_str), ok_str, sizeof(ok_str),
                                    1u, std::numeric_limits<uint64_t>::max() - 16ull, 32u);
      bool threw = false;
      try {
        (void)parse_tpc_elf_bytes(elf.data(), elf.size());
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw);
    }
    // Truncated .tpc_metadata (<16B) -> must fail-closed instead of bypassing SFU check.
    {
      const char meta_str[] = "\0.tpc_metadata";
      auto elf = make_minimal_elf64(400u, sizeof(meta_str), meta_str, sizeof(meta_str),
                                    1u, 350u, 8u);
      bool threw = false;
      try {
        (void)parse_tpc_elf_bytes(elf.data(), elf.size());
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw);
    }

    // 35c. SramCodePool max-fragmentation free() stays allocation-free and snapshot() is consistent.
    {
      SramCodePool p(0x100000ull, 4096u);
      std::vector<uint64_t> addrs;
      for (int i = 0; i < 16; ++i) addrs.push_back(p.try_alloc(256u));
      for (int i = 0; i < 16; i += 2) p.free(addrs[i], 256u);  // 8 disjoint free blocks (max!)
      CHECK(p.free_block_count() == 8u);
      const auto snap = p.snapshot();
      CHECK(snap.capacity_bytes == 4096u && snap.used_bytes == 2048u && snap.peak_bytes == 4096u);
      for (int i = 1; i < 16; i += 2) p.free(addrs[i], 256u);
      CHECK(p.free_block_count() == 1u && p.used() == 0u);
    }

    // 35d. SramPromote preserves persistent live-in SRAM, live-out SRAM, and forbidden SRAM slices.
    {
      constexpr uint64_t kSb = 0x1000000000000ull;
      constexpr uint64_t kSz = 4u * 1024u * 1024u;
      constexpr uint64_t kHb = 0x1001000000000ull;
      constexpr uint64_t kMiB = 1024u * 1024u;
      auto mk_w = [](uint64_t addr, uint64_t bytes) {
        return SramPromoteOperand{addr, bytes, bytes, false, true, true, false, false};
      };
      auto mk_r = [](uint64_t addr, uint64_t bytes) {
        return SramPromoteOperand{addr, bytes, bytes, true, false, false, false, false};
      };
      // Op 0 reads live-in SRAM [0, 1MiB) (never overwritten in graph).
      // Op 1 writes live-out SRAM [1MiB, 2MiB) (never read inside graph).
      // Forbidden SRAM [2MiB, 3MiB) simulates an initially-bound SRAM PatchSlot.
      // Op 2..3 ephemeral HBM h0 (1MiB) MUST land at [3MiB, 4MiB), avoiding all three!
      std::vector<SramPromoteOp> ops = {
          {0u, false, false, {mk_r(kSb, kMiB)}},
          {1u, false, false, {mk_w(kSb + kMiB, kMiB)}},
          {2u, false, false, {mk_w(kHb, kMiB)}},
          {3u, false, false, {mk_r(kHb, kMiB)}},
      };
      std::vector<EphemeralCandidate> cands = {{kHb, kMiB, 2u, 4u}};
      std::vector<SramForbiddenRange> forb = {{kSb + 2u * kMiB, kSb + 3u * kMiB}};
      const auto plan = plan_sram_promotions(ops, cands, kSb, kSz, forb);
      CHECK(plan.promoted.size() == 1u);
      CHECK(plan.promoted[0].sram_addr == kSb + 3u * kMiB);
    }
    std::printf("  PASS [35]: Phase G2 L0 Safety Regressions (SyncPool OOB, TPC ELF, SramCodePool, SramPromote)\n");
  }

  // [36] Phase G3 L1 MME & Comm Protocol Regressions:
  //      fp8_bias/geometry bounds, symmetric Broadcast WQE budget on non-root, and tile-loop VLIW.
  {
    // 36a. MME descriptor rejects out-of-range fp8_bias and geometry instead of bitmask wrapping.
    GemmParams gp{};
    gp.M = 128u; gp.N = 128u; gp.K = 128u;
    gp.dtype_in = DType::FP8_143;
    gp.dtype_out = DType::BF16;
    gp.fp8_bias_a = 16u;  // > 15 must throw!
    bool threw = false;
    try { (void)resolve_gemm_layout(gp); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    gp.fp8_bias_a = 7u;
    gp.dtype_out = DType::FP8_143;
    gp.fp8_bias_out = 32u;  // > 31 must throw!
    threw = false;
    try { (void)resolve_gemm_layout(gp); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    gp.fp8_bias_out = 7u;
    gp.geometry = static_cast<MmeGeometry>(99u);
    threw = false;
    try { (void)resolve_gemm_layout(gp); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // 36b. Symmetric Broadcast WQE budget: non-root rejects same oversize message as root.
    int nlinks[8]{};
    uint32_t wq[8]{};
    for (int i = 0; i < 8; ++i) { nlinks[i] = 3; wq[i] = 2048u; }
    // 5000 * kSuMaxWqeBytes on 8 cards: 5000 WQEs/peer -> 7 * 5000 = 35000 > 0x7FFF GP SOB limit.
    // 7000 * kSuMaxWqeBytes on 8 cards: 2334 WQEs/link >= wq_cap - 4 (2044) QP depth limit.
    for (size_t oversize : {5000ull * static_cast<size_t>(kSuMaxWqeBytes),
                            7000ull * static_cast<size_t>(kSuMaxWqeBytes)}) {
      bool root_threw = false, nonroot_threw = false;
      try {
        validate_static_broadcast_wqe_budget(0u, 8u, 0u, oversize, nlinks, wq);
      } catch (const std::invalid_argument&) { root_threw = true; }
      try {
        validate_static_broadcast_wqe_budget(1u, 8u, 0u, oversize, nlinks, wq);
      } catch (const std::invalid_argument&) { nonroot_threw = true; }
      CHECK(root_threw && nonroot_threw);
    }

    // 36c. Tile-index Comm VLIW kernels compile cleanly (zero signed int32 step overflow).
    const auto bin_inbox = emit_comm_inbox_reduce_bf16_vliw(8u, 0u, /*inplace=*/true);
    const auto bin_2d_bf16 = emit_comm_reduce_2d_vliw(DType::BF16, 8u);
    const auto bin_2d_f32 = emit_comm_reduce_2d_vliw(DType::FP32, 8u);
    CHECK(!bin_inbox.empty() && (bin_inbox.size() % 32u) == 0u);
    CHECK(!bin_2d_bf16.empty() && (bin_2d_bf16.size() % 32u) == 0u);
    CHECK(!bin_2d_f32.empty() && (bin_2d_f32.size() % 32u) == 0u);

    std::printf("  PASS [36]: Phase G3 L1 MME & Comm Regressions (fp8_bias/geom, Broadcast symmetry, tile-loop VLIW)\n");
  }

  std::printf("=== HOST UNIT TESTS PASSED (NumericCheck + HazardEngine + RuntimeGuards + Stage2/2.5a/L1-Strided + Stage3-SyncComm + ForkJoin + B2.1-DynamicGraphVarRDMA + D1.1-StaticPredCoreRange + D1.2b-DeterministicReduce + Pitfall35-4GWindow + E4-PredMmeProf + P2-SramPromote + SrfBoundedAlias + SramCodePool) ===\n");
  return 0;
}
