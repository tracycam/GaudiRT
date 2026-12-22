// SPDX-License-Identifier: Apache-2.0
// Real-production LD_PRELOAD fault-injection suite covering L0 & C-ABI contract
// counterexamples CE1-CE16 against the UNMODIFIED libgaudirt.so and libgaudirt_c.so
// (zero test-only production branches).
// Run via CTest with LD_PRELOAD=$<TARGET_FILE:gaudirt_test_mock_scal>.
#include "gaudirt/c_api.h"
#include "gaudirt/c_interop.hpp"
#include "gaudirt/gaudirt.hpp"
#include "gaudirt/profiler.hpp"
#include "test_mock_scal.h"

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
thread_local int g_alloc_fail_countdown = -1;
thread_local const volatile uint32_t* g_alloc_trigger_ptr = nullptr;
thread_local uint32_t g_alloc_trigger_val = 0u;
thread_local int g_alloc_injected = 0;

bool should_fail_alloc() noexcept {
  if (g_alloc_fail_countdown < 0) return false;
  if (g_alloc_trigger_ptr != nullptr && *g_alloc_trigger_ptr < g_alloc_trigger_val) {
    return false;
  }
  if (g_alloc_fail_countdown == 0) {
    g_alloc_fail_countdown = -1;
    ++g_alloc_injected;
    return true;
  }
  --g_alloc_fail_countdown;
  return false;
}

struct AllocFaultScope {
  AllocFaultScope(int countdown,
                  const volatile uint32_t* trigger_ptr = nullptr,
                  uint32_t trigger_val = 0u) noexcept {
    g_alloc_injected = 0;
    g_alloc_trigger_ptr = trigger_ptr;
    g_alloc_trigger_val = trigger_val;
    g_alloc_fail_countdown = countdown;
  }
  ~AllocFaultScope() noexcept {
    g_alloc_fail_countdown = -1;
    g_alloc_trigger_ptr = nullptr;
    g_alloc_trigger_val = 0u;
  }
  void disarm() noexcept {
    g_alloc_fail_countdown = -1;
    g_alloc_trigger_ptr = nullptr;
  }
};
}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define GRT_TEST_ALLOC_ATTR __attribute__((noinline, visibility("default")))
#else
#define GRT_TEST_ALLOC_ATTR
#endif

GRT_TEST_ALLOC_ATTR void* operator new(std::size_t sz) {
  if (should_fail_alloc()) throw std::bad_alloc();
  if (void* p = std::malloc(sz ? sz : 1u)) return p;
  throw std::bad_alloc();
}
GRT_TEST_ALLOC_ATTR void* operator new[](std::size_t sz) { return ::operator new(sz); }
GRT_TEST_ALLOC_ATTR void* operator new(std::size_t sz, std::align_val_t al) {
  if (should_fail_alloc()) throw std::bad_alloc();
  std::size_t a = static_cast<std::size_t>(al);
  if (a < sizeof(void*)) a = sizeof(void*);
  void* p = nullptr;
  if (::posix_memalign(&p, a, sz ? sz : 1u) == 0) return p;
  throw std::bad_alloc();
}
GRT_TEST_ALLOC_ATTR void* operator new[](std::size_t sz, std::align_val_t al) {
  return ::operator new(sz, al);
}
GRT_TEST_ALLOC_ATTR void operator delete(void* p) noexcept { std::free(p); }
GRT_TEST_ALLOC_ATTR void operator delete(void* p, std::size_t) noexcept { std::free(p); }
GRT_TEST_ALLOC_ATTR void operator delete[](void* p) noexcept { std::free(p); }
GRT_TEST_ALLOC_ATTR void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
GRT_TEST_ALLOC_ATTR void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
GRT_TEST_ALLOC_ATTR void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
GRT_TEST_ALLOC_ATTR void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
GRT_TEST_ALLOC_ATTR void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
#undef GRT_TEST_ALLOC_ATTR

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "FAIL at %s:%d: %s (last_error='%s')\n", __FILE__, __LINE__,     \
                   #cond, grt_last_error() ? grt_last_error() : "");                        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

namespace {

constexpr uint32_t kFakeMod = 99u;

struct MockApi {
  grt_mock_scal_ctrl_t* (*control)(void) = nullptr;
  void (*reset)(void) = nullptr;
};

MockApi load_mock_api() {
  MockApi api{};
  api.control = reinterpret_cast<grt_mock_scal_ctrl_t* (*)(void)>(
      ::dlsym(RTLD_DEFAULT, "grt_mock_scal_control"));
  api.reset = reinterpret_cast<void (*)(void)>(
      ::dlsym(RTLD_DEFAULT, "grt_mock_scal_reset"));
  CHECK(api.control != nullptr && api.reset != nullptr);
  CHECK(api.control()->active == 1u);
  return api;
}

template <typename Fn>
bool throws_any(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const std::exception&) {
    return true;
  }
}

struct MappingPinCtx {
  grt_host_mapping_t* mapping = nullptr;
  std::atomic<int>* calls = nullptr;
};

void release_mapping_pin(void* opaque) {
  auto* mc = static_cast<MappingPinCtx*>(opaque);
  mc->calls->fetch_add(1, std::memory_order_relaxed);
  grt_host_free_pinned(mc->mapping);
  mc->mapping = nullptr;
}

void throwing_release(void* opaque) {
  static_cast<std::atomic<int>*>(opaque)->fetch_add(1, std::memory_order_relaxed);
  throw std::runtime_error("user release callback threw");
}

struct ReentrantCtx {
  grt_context_t* ctx = nullptr;
  grt_buffer_t* extra_buf = nullptr;
  uint64_t dst_addr = 0;
  std::atomic<int> calls{0};
  int32_t h2d_rc = -999;
};

void reentrant_release(void* opaque) {
  auto* rc = static_cast<ReentrantCtx*>(opaque);
  rc->calls.fetch_add(1, std::memory_order_relaxed);
  if (rc->extra_buf) {
    grt_buffer_free(rc->extra_buf);
    rc->extra_buf = nullptr;
  }
  uint32_t word = 0x12345678u;
  rc->h2d_rc = grt_copy_h2d_async(rc->ctx, rc->dst_addr, &word, sizeof(word));
}

int run_in_child(void (*fn)(void)) {
  std::fflush(nullptr);
  pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    // Silence expected fatal stderr inside the child.
    if (::freopen("/dev/null", "w", stderr) == nullptr) {}
    fn();
    ::_exit(0);
  }
  int status = 0;
  CHECK(::waitpid(pid, &status, 0) == pid);
  return status;
}

void child_v1_h2d_null_cb(void) {
  auto api = load_mock_api();
  api.reset();
  auto* ctrl = api.control();
  grt_context_t* ctx = nullptr;
  if (grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) != GRT_OK) ::_exit(10);
  grt_buffer_t* buf = nullptr;
  if (grt_buffer_alloc(ctx, 4096u, &buf) != GRT_OK) ::_exit(11);
  void* hp = nullptr;
  uint64_t va = 0;
  grt_host_mapping_t* hm = nullptr;
  if (grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) != GRT_OK) ::_exit(12);
  std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_tx");
  ctrl->fail_submit_after = 0;
  ctrl->fail_submit_rc = -1;
  (void)grt_copy_h2d_pinned_async(ctx, grt_buffer_addr(buf), va, 4096u, nullptr, nullptr);
  ::_exit(42);  // Must have aborted!
}

void child_v1_h2d_nonnull_cb(void) {
  auto api = load_mock_api();
  api.reset();
  auto* ctrl = api.control();
  grt_context_t* ctx = nullptr;
  if (grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) != GRT_OK) ::_exit(10);
  grt_buffer_t* buf = nullptr;
  if (grt_buffer_alloc(ctx, 4096u, &buf) != GRT_OK) ::_exit(11);
  void* hp = nullptr;
  uint64_t va = 0;
  grt_host_mapping_t* hm = nullptr;
  if (grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) != GRT_OK) ::_exit(12);
  std::atomic<int> calls{0};
  MappingPinCtx mc{hm, &calls};
  std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_tx");
  ctrl->fail_submit_after = 0;
  ctrl->fail_submit_rc = -1;
  (void)grt_copy_h2d_pinned_async(ctx, grt_buffer_addr(buf), va, 4096u, &mc, release_mapping_pin);
  ::_exit(42);
}

void child_v1_d2h_null_cb(void) {
  auto api = load_mock_api();
  api.reset();
  auto* ctrl = api.control();
  grt_context_t* ctx = nullptr;
  if (grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) != GRT_OK) ::_exit(10);
  grt_buffer_t* buf = nullptr;
  if (grt_buffer_alloc(ctx, 4096u, &buf) != GRT_OK) ::_exit(11);
  void* hp = nullptr;
  uint64_t va = 0;
  grt_host_mapping_t* hm = nullptr;
  if (grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) != GRT_OK) ::_exit(12);
  std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_rx");
  ctrl->fail_submit_after = 0;
  ctrl->fail_submit_rc = -1;
  (void)grt_copy_d2h_pinned_async(ctx, va, grt_buffer_addr(buf), 4096u, nullptr, nullptr);
  ::_exit(42);
}

void child_v1_d2h_nonnull_cb(void) {
  auto api = load_mock_api();
  api.reset();
  auto* ctrl = api.control();
  grt_context_t* ctx = nullptr;
  if (grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) != GRT_OK) ::_exit(10);
  grt_buffer_t* buf = nullptr;
  if (grt_buffer_alloc(ctx, 4096u, &buf) != GRT_OK) ::_exit(11);
  void* hp = nullptr;
  uint64_t va = 0;
  grt_host_mapping_t* hm = nullptr;
  if (grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) != GRT_OK) ::_exit(12);
  std::atomic<int> calls{0};
  MappingPinCtx mc{hm, &calls};
  std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_rx");
  ctrl->fail_submit_after = 0;
  ctrl->fail_submit_rc = -1;
  (void)grt_copy_d2h_pinned_async(ctx, va, grt_buffer_addr(buf), 4096u, &mc, release_mapping_pin);
  ::_exit(42);
}

}  // namespace

int main() {
  using namespace gaudirt;
  auto api = load_mock_api();
  auto* ctrl = api.control();

  // =========================================================================
  // Counterexample 1: set_expected_ctr & submit fault -> Device fail-stop,
  // sibling stream rejects, pi never rewinds, consecutive Stream::wait safe.
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    CHECK(ctrl->open_calls == 1u);
    CHECK(!dev->is_faulted());
    auto tx = dev->create_stream(StreamKind::DmaH2D, 0u);
    auto rx = dev->create_stream(StreamKind::DmaD2H, 0u);
    auto hb = dev->alloc_host_pinned(4096u);
    auto db = dev->alloc_hbm(4096u, 256u);

    // Inject set_expected_ctr error on pdma_tx -> MUST enter fail-stop (cannot assume SCAL untouched).
    std::snprintf(ctrl->set_ctr_filter, sizeof(ctrl->set_ctr_filter), "pdma_tx");
    ctrl->fail_set_ctr_after = 0;
    CHECK(throws_any([&]() { tx.copy_h2d(db.dev_addr, hb.dev_addr, 256u); }));
    CHECK(dev->is_faulted());
    // Sibling independent stream rejects new work under Device fail-stop.
    CHECK(throws_any([&]() { rx.copy_d2h(hb.dev_addr, db.dev_addr, 256u); }));
    CHECK(ctrl->submit_pi_rewound == 0u);

    dev->retire(std::move(hb));
    dev->retire(std::move(db));
    {
      Stream d1 = std::move(tx);
      Stream d2 = std::move(rx);
    }
    dev->close();
    CHECK(ctrl->close_ok_calls == 1u);
    CHECK(ctrl->destroy_calls_at_close == ctrl->destroy_calls);
  }
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto tx = dev->create_stream(StreamKind::DmaH2D, 0u);
    auto c0 = dev->create_stream(StreamKind::Compute, 0u);
    auto hb = dev->alloc_host_pinned(4096u);
    auto db = dev->alloc_hbm(4096u, 256u);
    // Inject scal_stream_submit failure on pdma_tx.
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_tx");
    ctrl->fail_submit_after = 0;
    CHECK(throws_any([&]() { tx.copy_h2d(db.dev_addr, hb.dev_addr, 256u); }));
    CHECK(dev->is_faulted());
    CHECK(throws_any([&]() { c0.edma_copy(AddrRef(db.dev_addr + 256u), AddrRef(db.dev_addr), 64u); }));
    CHECK(ctrl->submit_pi_rewound == 0u);
    dev->retire(std::move(hb));
    dev->retire(std::move(db));
    {
      Stream d1 = std::move(tx);
      Stream d2 = std::move(c0);
    }
    dev->close();
  }
  std::printf("  PASS [CE1]: Device fail-stop on set_expected_ctr/submit fault & sibling reject\n");

  // =========================================================================
  // Counterexample 2: Callback ownership cycle (H2D & D2H pinned mapping -> Context),
  // faulted close breaks cycle & runs callback once AFTER hlthunk_close,
  // plus reentrant callback inside grt_context_sync (no std::list::clear UB / deadlock).
  // =========================================================================
  for (int is_d2h = 0; is_d2h < 2; ++is_d2h) {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t* buf = nullptr;
    CHECK(grt_buffer_alloc(ctx, 4096u, &buf) == GRT_OK);
    const uint64_t dst = grt_buffer_addr(buf);
    void* hp = nullptr;
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) == GRT_OK);

    std::atomic<int> cb_calls{0};
    MappingPinCtx mc{hm, &cb_calls};
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), is_d2h ? "pdma_rx" : "pdma_tx");
    ctrl->fail_submit_after = 0;
    const int32_t rc = is_d2h
                           ? grt_copy_d2h_pinned_async_v2(ctx, va, dst, 4096u, &mc, release_mapping_pin)
                           : grt_copy_h2d_pinned_async_v2(ctx, dst, va, 4096u, &mc, release_mapping_pin);
    CHECK(rc == GRT_ERR_INFLIGHT);
    CHECK(cb_calls.load() == 0);

    // Caller frees buf handle; hm is owned by the ExternalPin (creating Context <-> mapping cycle!).
    grt_buffer_free(buf);
    const uint32_t unmaps_before = ctrl->unmap_calls;
    const int32_t close_rc = grt_context_close_v2(ctx, nullptr);
    CHECK(close_rc == GRT_ERR_RUNTIME);  // Faulted, but hardware teardown confirmed stopped.
    CHECK(ctrl->destroy_calls == 1u);
    CHECK(ctrl->close_ok_calls == 1u);
    CHECK(ctrl->destroy_calls_at_close == 1u);
    CHECK(ctrl->unmap_calls == unmaps_before);  // Detached mapping skipped unmap after Closed.
    CHECK(cb_calls.load() == 1);  // Callback ran exactly once after close, breaking cycle!
    CHECK(mc.mapping == nullptr);
    CHECK(ctrl->double_close_detected == 0);

    // Verify device can be reopened cleanly.
    grt_context_t* ctx2 = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx2) == GRT_OK);
    CHECK(grt_context_close_v2(ctx2, nullptr) == GRT_OK);
  }
  // Reentrant callback inside grt_context_sync (calls grt_buffer_free + grt_copy_h2d_async).
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t* b1 = nullptr;
    grt_buffer_t* b2 = nullptr;
    CHECK(grt_buffer_alloc(ctx, 4096u, &b1) == GRT_OK);
    CHECK(grt_buffer_alloc(ctx, 4096u, &b2) == GRT_OK);
    void* hp = nullptr;
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) == GRT_OK);

    ctrl->hold_completions = 1;
    ctrl->completed_override = 0;
    ReentrantCtx rctx{};
    rctx.ctx = ctx;
    rctx.extra_buf = b2;
    rctx.dst_addr = grt_buffer_addr(b1);
    CHECK(grt_copy_h2d_pinned_async_v2(ctx, grt_buffer_addr(b1), va, 4096u, &rctx, reentrant_release) ==
          GRT_OK);
    CHECK(rctx.calls.load() == 0);  // Still in flight!
    ctrl->hold_completions = 0;
    CHECK(grt_context_sync(ctx) == GRT_OK);
    CHECK(rctx.calls.load() == 1);
    CHECK(rctx.h2d_rc == GRT_OK);  // Reentrant grt_copy_h2d_async succeeded outside ctx_mu!
    CHECK(grt_context_sync(ctx) == GRT_OK);
    grt_host_free_pinned(hm);
    grt_buffer_free(b1);
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
  }
  std::printf("  PASS [CE2]: H2D/D2H ownership cycle broken + reentrant sync callback\n");

  // =========================================================================
  // Counterexample 3: Close-contract Catch-22 (Device::retire(Buffer/HostBuffer/HostMapping))
  // + single-drain timeout (no 2x retry!).
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto buf = dev->alloc_hbm(4096u, 256u);
    auto hb = dev->alloc_host_pinned(4096u);
    uint64_t user_mem[64]{};
    auto hm = dev->register_host_memory(user_mem, sizeof(user_mem));
    auto leaked = dev->alloc_hbm(256u, 256u);

    uint32_t payload[64]{};
    std::snprintf(ctrl->wait_filter, sizeof(ctrl->wait_filter), "pdma_tx");
    ctrl->fail_wait_after = 0;
    ctrl->fail_wait_rc = -2;  // SCAL_TIMED_OUT
    const uint32_t blocking_before = ctrl->wait_blocking_calls;
    CHECK(throws_any([&]() { dev->copy_h2d(buf.dev_addr, payload, sizeof(payload)); }));
    CHECK(ctrl->wait_blocking_calls - blocking_before == 1u);  // Single drain, no 2x timeout!
    CHECK(dev->is_faulted());

    // close() MUST reject while external handles remain live.
    CHECK(throws_any([&]() { dev->close(); }));
    CHECK(dev->is_open());

    const uint32_t frees_before = ctrl->free_buf_calls;
    const uint32_t unmaps_before = ctrl->unmap_calls;
    dev->retire(std::move(buf));
    dev->retire(std::move(hb));
    dev->retire(std::move(hm));
    CHECK(!buf && !hb && !hm);
    CHECK(ctrl->free_buf_calls == frees_before);
    CHECK(ctrl->unmap_calls == unmaps_before);

    // Unretired leaked buffer STILL blocks close().
    CHECK(throws_any([&]() { dev->close(); }));
    dev->retire(std::move(leaked));

    // Now close() succeeds without freeing retired buffers before scal_destroy.
    dev->close();
    CHECK(!dev->is_open());
    CHECK(!dev->is_close_unconfirmed());
    CHECK(ctrl->free_buf_calls == frees_before);
    CHECK(ctrl->unmap_calls == unmaps_before);
    CHECK(ctrl->close_ok_calls == 1u);
    dev->close();  // Idempotent!
    CHECK(ctrl->close_calls == 1u);
  }
  std::printf("  PASS [CE3]: Device::retire resolves close Catch-22 + single-drain timeout\n");

  // =========================================================================
  // Counterexample 4: Borrowed memory grt_host_unregister_v3 + legacy v1 pinned SIGABRT
  // (for BOTH null and non-null release_fn) + throwing direct release_fn.
  // =========================================================================
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t* buf = nullptr;
    CHECK(grt_buffer_alloc(ctx, 4096u, &buf) == GRT_OK);
    alignas(4096) uint8_t borrowed_mem[4096]{};
    uint64_t bva = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_register(ctx, borrowed_mem, sizeof(borrowed_mem), &bva, &hm) == GRT_OK);

    // Zero-length direct release_fn that throws must still return GRT_OK once (no double-free).
    std::atomic<int> throw_cnt{0};
    CHECK(grt_copy_d2h_async(ctx, nullptr, 0ull, 0u, &throw_cnt, throwing_release) == GRT_OK);
    CHECK(throw_cnt.load() == 1);
    CHECK(grt_copy_h2d_pinned_async_v2(ctx, 0ull, 0ull, 0u, &throw_cnt, throwing_release) == GRT_OK);
    CHECK(throw_cnt.load() == 2);
    CHECK(grt_copy_d2h_pinned_async_v2(ctx, 0ull, 0ull, 0u, &throw_cnt, throwing_release) == GRT_OK);
    CHECK(throw_cnt.load() == 3);
    CHECK(grt_context_pin_external(ctx, 0ull, &throw_cnt, throwing_release) == GRT_OK);
    CHECK(throw_cnt.load() == 4);

    // Fault the context via sync timeout during grt_host_unregister_v2.
    ctrl->hold_completions = 1;
    ctrl->completed_override = 0;
    CHECK(grt_copy_h2d_pinned_async_v2(ctx, grt_buffer_addr(buf), bva, 4096u, nullptr, nullptr) ==
          GRT_OK);
    std::snprintf(ctrl->wait_filter, sizeof(ctrl->wait_filter), "pdma_tx");
    ctrl->fail_wait_after = 0;
    ctrl->fail_wait_rc = -2;
    const uint32_t unmaps_before = ctrl->unmap_calls;
    CHECK(grt_host_unregister_v3(hm, nullptr, nullptr) == GRT_ERR_INFLIGHT);
    CHECK(ctrl->unmap_calls == unmaps_before);  // Must NOT unmap while PDMA possibly in flight!

    grt_buffer_free(buf);
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_ERR_RUNTIME);  // Confirmed stop; now borrowed_mem safe.
    CHECK(ctrl->close_ok_calls == 1u);
  }
  // Legacy v1 pinned async SIGABRT checks (both null and non-null release_fn, H2D and D2H).
  {
    const int s1 = run_in_child(child_v1_h2d_null_cb);
    CHECK(WIFSIGNALED(s1) && WTERMSIG(s1) == SIGABRT);
    const int s2 = run_in_child(child_v1_h2d_nonnull_cb);
    CHECK(WIFSIGNALED(s2) && WTERMSIG(s2) == SIGABRT);
    const int s3 = run_in_child(child_v1_d2h_null_cb);
    CHECK(WIFSIGNALED(s3) && WTERMSIG(s3) == SIGABRT);
    const int s4 = run_in_child(child_v1_d2h_nonnull_cb);
    CHECK(WIFSIGNALED(s4) && WTERMSIG(s4) == SIGABRT);
  }
  std::printf("  PASS [CE4]: grt_host_unregister_v3 GRT_ERR_INFLIGHT + v1 pinned SIGABRT (4/4) + throwing cb\n");

  // =========================================================================
  // Counterexample 5: Implicit deferred execution eliminated.
  // =========================================================================
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t* buf = nullptr;
    CHECK(grt_buffer_alloc(ctx, 16u * 4096u, &buf) == GRT_OK);
    const uint64_t base = grt_buffer_addr(buf);

    uint32_t data[64]{};
    const uint32_t sub_before = ctrl->pdma_tx_submit_calls;
    CHECK(grt_copy_h2d_async(ctx, base, data, sizeof(data)) == GRT_OK);
    // MUST increment doorbell DURING grt_copy_h2d_async (before any wait/query/sync)!
    CHECK(ctrl->pdma_tx_submit_calls == sub_before + 1u);

    // > 4 MiB rejected with GRT_ERR_UNSUPPORTED (zero submits).
    const uint32_t sub_big = ctrl->submit_calls;
    CHECK(grt_copy_h2d_async(ctx, base, data, 4u * 1024u * 1024u + 1u) == GRT_ERR_UNSUPPORTED);
    CHECK(ctrl->submit_calls == sub_big);

    // Unpinned async D2H > 0 rejected with GRT_ERR_UNSUPPORTED (zero submits).
    CHECK(grt_copy_d2h_async(ctx, data, base, sizeof(data), nullptr, nullptr) ==
          GRT_ERR_UNSUPPORTED);
    CHECK(ctrl->submit_calls == sub_big);

    // Explicit batch submits 4 disjoint items in ONE pdma_tx doorbell.
    grt_h2d_copy_desc_t descs[4]{
        {base + 0u, data, sizeof(data)},
        {base + 512u, data, sizeof(data)},
        {base + 1024u, data, sizeof(data)},
        {base + 1536u, data, sizeof(data)},
    };
    const uint32_t sub_batch = ctrl->pdma_tx_submit_calls;
    CHECK(grt_copy_h2d_batch_async(ctx, descs, 4u) == GRT_OK);
    CHECK(ctrl->pdma_tx_submit_calls == sub_batch + 1u);

    grt_buffer_free(buf);
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
  }
  std::printf("  PASS [CE5]: Immediate grt_copy_h2d_async doorbell, batch=1 doorbell, >4MiB/D2H rejected\n");

  // =========================================================================
  // Counterexample 6: hlthunk_close failure -> ClosedUnconfirmed (0 callbacks,
  // repeated close throws without double-closing fd), unmap failure -> fault.
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    ctrl->fail_close_rc = -1;
    CHECK(throws_any([&]() { dev->close(); }));
    CHECK(dev->is_close_unconfirmed());
    CHECK(ctrl->close_calls == 1u);
    CHECK(throws_any([&]() { dev->close(); }));  // Repeated close keeps throwing.
    CHECK(ctrl->close_calls == 1u);  // Must NOT double-close fd!
    CHECK(ctrl->double_close_detected == 0);
  }
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t* buf = nullptr;
    CHECK(grt_buffer_alloc(ctx, 4096u, &buf) == GRT_OK);
    void* hp = nullptr;
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) == GRT_OK);
    std::atomic<int> cb_calls{0};
    MappingPinCtx mc{hm, &cb_calls};
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_tx");
    ctrl->fail_submit_after = 0;
    CHECK(grt_copy_h2d_pinned_async_v2(ctx, grt_buffer_addr(buf), va, 4096u, &mc,
                                       release_mapping_pin) == GRT_ERR_INFLIGHT);
    grt_buffer_free(buf);
    ctrl->fail_close_rc = -1;
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_ERR_INFLIGHT);
    CHECK(cb_calls.load() == 0);  // Suppressed because hardware stop is unconfirmed!
    CHECK(ctrl->close_calls == 1u);
    CHECK(ctrl->double_close_detected == 0);
    // Clean up mapping handle? Intentionally kept (unconfirmed); reset closes without unmap/free.
    grt_host_free_pinned(hm);
  }
  // hlthunk_memory_unmap failure on healthy context -> faults Device, returns GRT_ERR_INFLIGHT.
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    alignas(4096) uint8_t mem[4096]{};
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_register(ctx, mem, sizeof(mem), &va, &hm) == GRT_OK);
    ctrl->fail_unmap_rc = -1;
    ctrl->fail_unmap_once = 1;
    CHECK(grt_host_unregister_v3(hm, nullptr, nullptr) == GRT_ERR_INFLIGHT);
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_ERR_RUNTIME);  // Confirmed close stops hardware.
    CHECK(ctrl->close_ok_calls == 1u);
  }
  // StreamProfiler outliving Stream (dangling stream ref fix) must not crash.
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto st = std::make_unique<Stream>(dev->create_stream(StreamKind::Compute, 0u));
    auto prof = std::make_unique<StreamProfiler>(*dev, *st);
    prof->set_enabled(true);
    st.reset();
    prof.reset();
    dev->close();
  }
  // grt_graph_launch fault retains bound_ext until confirmed grt_context_close.
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t* b_src = nullptr;
    grt_buffer_t* b_dst = nullptr;
    CHECK(grt_buffer_alloc(ctx, 4096u, &b_src) == GRT_OK);
    CHECK(grt_buffer_alloc(ctx, 4096u, &b_dst) == GRT_OK);
    CHECK(grt_capture_begin(ctx) == GRT_OK);
    grt_addr_t p_src{};
    CHECK(grt_capture_param_addr(ctx, grt_buffer_addr(b_src), &p_src) == GRT_OK);
    grt_addr_t fixed_dst{grt_buffer_addr(b_dst), 0ull, 0u, 0ll};
    grt_operand_span_t rd{p_src, 256u}, wr{fixed_dst, 256u};
    grt_context_lock(ctx);
    CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
    CHECK(grt_stream_edma_copy(ctx, fixed_dst, p_src, 256u) == GRT_OK);
    CHECK(grt_context_commit_op(ctx) == GRT_OK);
    grt_context_unlock(ctx);
    grt_graph_t* g = nullptr;
    CHECK(grt_capture_end(ctx, &g) == GRT_OK);

    void* hp = nullptr;
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) == GRT_OK);
    std::atomic<int> cb_calls{0};
    MappingPinCtx mc{hm, &cb_calls};
    CHECK(grt_graph_set_addr_checked(g, p_src, grt_buffer_addr(b_src), 4096u, &mc,
                                     release_mapping_pin) == GRT_OK);
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "compute");
    ctrl->fail_submit_after = 0;
    CHECK(grt_graph_launch(ctx, g) != GRT_OK);
    grt_graph_destroy(g);  // Even after destroying graph, deferred_inflight holds bound_ext!
    CHECK(cb_calls.load() == 0);
    grt_buffer_free(b_src);
    grt_buffer_free(b_dst);
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_ERR_RUNTIME);
    CHECK(cb_calls.load() == 1);  // Released once after confirmed close!
  }
  std::printf("  PASS [CE6]: ClosedUnconfirmed (0 cb, no double-close), unmap fail, profiler lifetime\n");

  // =========================================================================
  // Counterexample 7 (P0): Unified Prepare -> Submit -> Publish under
  // operator new std::bad_alloc sweeps (pre-submit, post-submit, multi-chunk,
  // prepare_op/commit_op/abort_op, auto-abort, and legacy track_op fail-closed).
  // =========================================================================
  {
    // 7a. grt_copy_d2d pre-submit bad_alloc (before compute_submit_calls advances)
    //     must either not submit (0 submits, Device stays Healthy) or retain both buffers.
    for (int n = 0; n <= 10; ++n) {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      grt_buffer_t* a = nullptr;
      grt_buffer_t* b = nullptr;
      CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
      CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
      ctrl->hold_completions = 1;
      const uint32_t sub0 = ctrl->compute_submit_calls;
      int32_t rc = GRT_OK;
      {
        AllocFaultScope af(n);
        rc = grt_copy_d2d(ctx, grt_buffer_addr(a), grt_buffer_addr(b), 4096u);
      }
      const uint32_t sub_d = ctrl->compute_submit_calls - sub0;
      const uint32_t f0 = ctrl->free_buf_calls;
      const uint32_t w0 = ctrl->wait_blocking_calls;
      grt_buffer_free(a);
      grt_buffer_free(b);
      CHECK(ctrl->wait_blocking_calls == w0);
      if (sub_d == 0u) {
        CHECK(rc != GRT_OK);
        CHECK(ctrl->free_buf_calls - f0 == 2u);
        // Device must remain Healthy on pre-submit OOM.
        ctrl->hold_completions = 0;
        CHECK(grt_context_sync(ctx) == GRT_OK);
      } else {
        CHECK(ctrl->free_buf_calls - f0 == 0u);  // NEVER free in-flight buffers!
        ctrl->hold_completions = 0;
        CHECK(grt_context_sync(ctx) == GRT_OK);
        CHECK(ctrl->free_buf_calls - f0 == 2u);
      }
      uint32_t cs = 0u;
      CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }

    // 7b. grt_copy_d2d post-submit bad_alloc (triggered on compute_submit_calls >= 1):
    //     MUST perform ZERO allocations after submit and retain both buffers until sync!
    for (int n = 0; n <= 10; ++n) {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      grt_buffer_t* a = nullptr;
      grt_buffer_t* b = nullptr;
      CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
      CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
      ctrl->hold_completions = 1;
      const uint32_t sub0 = ctrl->compute_submit_calls;
      int32_t rc = GRT_OK;
      int injected = 0;
      {
        AllocFaultScope af(n, &ctrl->compute_submit_calls, sub0 + 1u);
        rc = grt_copy_d2d(ctx, grt_buffer_addr(a), grt_buffer_addr(b), 4096u);
        injected = g_alloc_injected;
      }
      CHECK(rc == GRT_OK);
      CHECK(injected == 0);
      const uint32_t f0 = ctrl->free_buf_calls;
      grt_buffer_free(a);
      grt_buffer_free(b);
      CHECK(ctrl->free_buf_calls - f0 == 0u);
      ctrl->hold_completions = 0;
      CHECK(grt_context_sync(ctx) == GRT_OK);
      CHECK(ctrl->free_buf_calls - f0 == 2u);
      CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
    }

    // 7c. Multi-chunk grt_copy_d2d (600 MiB = 512 MiB + 88 MiB): fail on chunk 1 submission
    //     after chunk 0 submitted -> both buffers MUST stay retained until sync / close!
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      constexpr size_t kBig = 600ull * 1024ull * 1024ull;
      grt_buffer_t* a = nullptr;
      grt_buffer_t* b = nullptr;
      CHECK(grt_buffer_alloc(ctx, kBig, &a) == GRT_OK);
      CHECK(grt_buffer_alloc(ctx, kBig, &b) == GRT_OK);
      ctrl->hold_completions = 1;
      std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "compute");
      ctrl->fail_submit_after = 1;  // chunk 0 succeeds, chunk 1 faults
      const int32_t rc = grt_copy_d2d(ctx, grt_buffer_addr(a), grt_buffer_addr(b), kBig);
      CHECK(rc != GRT_OK);
      const uint32_t f0 = ctrl->free_buf_calls;
      grt_buffer_free(a);
      grt_buffer_free(b);
      CHECK(ctrl->free_buf_calls - f0 == 0u);
      CHECK(grt_context_close_v2(ctx, nullptr) == GRT_ERR_RUNTIME);
    }

    // 7d. grt_sram_prefetch post-submit bad_alloc: 0 post-submit allocations, buffer retained.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      grt_buffer_t* a = nullptr;
      CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
      ctrl->hold_completions = 1;
      const uint32_t sub0 = ctrl->compute_submit_calls;
      uint64_t sram_addr = 0;
      int injected = 0;
      int32_t rc = GRT_OK;
      {
        AllocFaultScope af(0, &ctrl->compute_submit_calls, sub0 + 1u);
        rc = grt_sram_prefetch(ctx, grt_addr_t{grt_buffer_addr(a), 0ull, 0u, 0ll}, 4096u, 256u,
                               &sram_addr);
        injected = g_alloc_injected;
      }
      CHECK(rc == GRT_OK);
      CHECK(injected == 0);
      const uint32_t f0 = ctrl->free_buf_calls;
      grt_buffer_free(a);
      CHECK(ctrl->free_buf_calls - f0 == 0u);
      ctrl->hold_completions = 0;
      CHECK(grt_context_sync(ctx) == GRT_OK);
      CHECK(ctrl->free_buf_calls - f0 == 1u);
      CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
    }

    // 7e. grt_context_prepare_op / commit_op (0-alloc) / abort_op / auto-abort on unlock,
    //     and capture-only grt_capture_record_sram_bytes contract.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      grt_buffer_t* a = nullptr;
      grt_buffer_t* b = nullptr;
      CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
      CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
      const grt_operand_span_t rd{{grt_buffer_addr(a), 0ull, 0u, 0ll}, 4096u};
      const grt_operand_span_t wr{{grt_buffer_addr(b), 0ull, 0u, 0ll}, 4096u};

      // OOM in prepare_op keeps Device Healthy (0 new submits).
      {
        grt_context_lock(ctx);
        const uint32_t sub0 = ctrl->compute_submit_calls;
        int32_t prc = GRT_OK;
        {
          AllocFaultScope af(0);
          prc = grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u);
        }
        CHECK(prc == GRT_ERR_RUNTIME);
        CHECK(ctrl->compute_submit_calls == sub0);
        // Explicit abort_op on unsubmitted prepared op succeeds cleanly (0 submits).
        CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
        grt_context_abort_op(ctx);
        CHECK(ctrl->compute_submit_calls == sub0);
        grt_context_unlock(ctx);
        CHECK(grt_context_sync(ctx) == GRT_OK);
      }

      // Explicit prepare_op + submit + commit_op (0 allocations inside commit_op).
      {
        ctrl->hold_completions = 1;
        grt_context_lock(ctx);
        CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
        CHECK(grt_stream_edma_copy(ctx, wr.addr, rd.addr, 4096u) == GRT_OK);
        int injected = 0;
        int32_t crc = GRT_OK;
        {
          AllocFaultScope af(0);
          crc = grt_context_commit_op(ctx);
          injected = g_alloc_injected;
        }
        CHECK(crc == GRT_OK);
        CHECK(injected == 0);
        grt_context_unlock(ctx);
        ctrl->hold_completions = 0;
        CHECK(grt_context_sync(ctx) == GRT_OK);
      }

      // Auto-abort/publish on outermost unlock when caller omits commit_op after submit.
      ctrl->hold_completions = 1;
      grt_context_lock(ctx);
      CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
      CHECK(grt_stream_edma_copy(ctx, wr.addr, rd.addr, 4096u) == GRT_OK);
      grt_context_unlock(ctx);  // Must auto-publish because submit_epoch advanced!
      const uint32_t f0 = ctrl->free_buf_calls;
      grt_buffer_free(a);
      grt_buffer_free(b);
      CHECK(ctrl->free_buf_calls - f0 == 0u);
      ctrl->hold_completions = 0;
      CHECK(grt_context_sync(ctx) == GRT_OK);
      CHECK(ctrl->free_buf_calls - f0 == 2u);

      // Capture-only grt_capture_record_sram_bytes (rejects eager, succeeds in capture).
      CHECK(grt_capture_record_sram_bytes(ctx, 1024u) == GRT_ERR_INVALID_ARG);
      CHECK(grt_capture_begin(ctx) == GRT_OK);
      CHECK(grt_capture_record_sram_bytes(ctx, 1024u) == GRT_OK);
      grt_capture_abort(ctx);
      CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
    }
  }
  std::printf("  PASS [CE7]: Unified Prepare-Submit-Publish bad_alloc sweep + prepare/commit/abort + capture_record_sram_bytes\n");

  // =========================================================================
  // Counterexample 8 (P1): Multi-holder close stop proof & grt_host_unregister_v3
  // across threads (including ClosedUnconfirmed & healthy surviving child).
  // =========================================================================
  {
    struct WaiterState {
      std::atomic<int> calls{0};
      std::atomic<uint32_t> state{0u};
    };
    auto on_done = [](void* p, uint32_t st) {
      auto* ws = static_cast<WaiterState*>(p);
      ws->state.store(st, std::memory_order_release);
      ws->calls.fetch_add(1, std::memory_order_acq_rel);
    };

    // 8a. Two handles, faulted DMA, unregister_v3, first close returns GRT_ERR_INFLIGHT,
    //     second close on ANOTHER thread delivers CLOSED_AFTER_FAULT once.
    api.reset();
    grt_context_t* c1 = nullptr;
    grt_context_t* c2 = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &c1) == GRT_OK);
    CHECK(grt_context_retain(c1, &c2) == GRT_OK);
    grt_buffer_t* b = nullptr;
    CHECK(grt_buffer_alloc(c1, 4096u, &b) == GRT_OK);
    alignas(4096) uint8_t mem[4096]{};
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_register(c1, mem, sizeof(mem), &va, &hm) == GRT_OK);
    ctrl->hold_completions = 1;
    CHECK(grt_copy_h2d_pinned_async_v2(c1, grt_buffer_addr(b), va, 4096u, nullptr, nullptr) ==
          GRT_OK);
    std::snprintf(ctrl->wait_filter, sizeof(ctrl->wait_filter), "pdma_tx");
    ctrl->fail_wait_after = 0;
    ctrl->fail_wait_rc = -2;
    WaiterState ws;
    CHECK(grt_host_unregister_v3(hm, &ws, on_done) == GRT_ERR_INFLIGHT);
    CHECK(ws.calls.load() == 0);
    grt_buffer_free(b);

    uint32_t cs1 = 0u;
    CHECK(grt_context_close_v2(c1, &cs1) == GRT_ERR_INFLIGHT);
    CHECK(cs1 == GRT_CLOSE_STATE_HANDLE_RELEASED_FAULTED);
    CHECK(ctrl->close_ok_calls == 0u);
    CHECK(ws.calls.load() == 0);

    int32_t rc2 = GRT_OK;
    uint32_t cs2 = 0u;
    std::thread closer([&]() { rc2 = grt_context_close_v2(c2, &cs2); });
    closer.join();
    CHECK(rc2 == GRT_ERR_RUNTIME);
    CHECK(cs2 == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT);
    CHECK(ctrl->close_ok_calls == 1u);
    CHECK(ws.calls.load() == 1);
    CHECK(ws.state.load() == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT);

    // 8b. ClosedUnconfirmed notifies waiter with CLOSED_UNCONFIRMED (never hangs),
    //     and unregistering a second mapping after ClosedUnconfirmed also delivers it once.
    api.reset();
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &c1) == GRT_OK);
    CHECK(grt_buffer_alloc(c1, 4096u, &b) == GRT_OK);
    uint64_t va2 = 0;
    grt_host_mapping_t* hm2 = nullptr;
    alignas(4096) uint8_t mem2[4096]{};
    CHECK(grt_host_register(c1, mem, sizeof(mem), &va, &hm) == GRT_OK);
    CHECK(grt_host_register(c1, mem2, sizeof(mem2), &va2, &hm2) == GRT_OK);
    ctrl->hold_completions = 1;
    CHECK(grt_copy_h2d_pinned_async_v2(c1, grt_buffer_addr(b), va, 4096u, nullptr, nullptr) ==
          GRT_OK);
    std::snprintf(ctrl->wait_filter, sizeof(ctrl->wait_filter), "pdma_tx");
    ctrl->fail_wait_after = 0;
    ctrl->fail_wait_rc = -2;
    WaiterState ws_u1, ws_u2;
    CHECK(grt_host_unregister_v3(hm, &ws_u1, on_done) == GRT_ERR_INFLIGHT);
    grt_buffer_free(b);
    ctrl->fail_close_rc = -1;
    uint32_t csu = 0u;
    CHECK(grt_context_close_v2(c1, &csu) == GRT_ERR_INFLIGHT);
    CHECK(csu == GRT_CLOSE_STATE_CLOSED_UNCONFIRMED);
    CHECK(ws_u1.calls.load() == 1);
    CHECK(ws_u1.state.load() == GRT_CLOSE_STATE_CLOSED_UNCONFIRMED);
    CHECK(grt_host_unregister_v3(hm2, &ws_u2, on_done) == GRT_ERR_INFLIGHT);
    CHECK(ws_u2.calls.load() == 1);
    CHECK(ws_u2.state.load() == GRT_CLOSE_STATE_CLOSED_UNCONFIRMED);

    // 8c. Healthy close with surviving child buffer reports DRAINED_CHILDREN_ALIVE.
    api.reset();
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &c1) == GRT_OK);
    CHECK(grt_buffer_alloc(c1, 4096u, &b) == GRT_OK);
    uint32_t csh = 0u;
    CHECK(grt_context_close_v2(c1, &csh) == GRT_OK);
    CHECK(csh == GRT_CLOSE_STATE_DRAINED_CHILDREN_ALIVE);
    CHECK(ctrl->close_ok_calls == 0u);
    grt_buffer_free(b);
    CHECK(ctrl->close_ok_calls == 1u);
  }
  std::printf("  PASS [CE8]: Multi-holder close_v2 stop proof & unregister_v3 cross-thread delivery\n");

  // =========================================================================
  // Counterexample 9 (P1): Outermost callback delivery boundary — another
  // thread MUST be able to acquire grt_context_lock inside callbacks even when
  // the triggering call was nested inside grt_context_lock or capi::ContextLock.
  // =========================================================================
  {
    struct CrossThreadObs {
      grt_context_t* ctx = nullptr;
      std::atomic<bool> started{false};
      std::atomic<bool> trying{false};
      std::atomic<bool> entered{false};
      std::atomic<bool> entered_during_cb{false};
    };
    auto obs_cb = [](void* p) {
      auto* o = static_cast<CrossThreadObs*>(p);
      o->started.store(true, std::memory_order_release);
      while (!o->trying.load(std::memory_order_acquire)) std::this_thread::yield();
      const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
      while (!o->entered.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < until) {
        std::this_thread::yield();
      }
      o->entered_during_cb.store(o->entered.load(std::memory_order_acquire),
                                 std::memory_order_release);
    };
    auto verify_unlocked_in_cb = [&](grt_context_t* ctx, auto&& trigger_fn) {
      CrossThreadObs o{ctx};
      std::thread peer([&]() {
        while (!o.started.load(std::memory_order_acquire)) std::this_thread::yield();
        o.trying.store(true, std::memory_order_release);
        grt_context_lock(o.ctx);
        o.entered.store(true, std::memory_order_release);
        grt_context_unlock(o.ctx);
      });
      trigger_fn(&o);
      peer.join();
      CHECK(o.started.load());
      CHECK(o.entered_during_cb.load());
    };

    // 9a. Pinned H2D callback (no outer lock, C outer lock, C++ ContextLock outer lock).
    for (int mode = 0; mode < 3; ++mode) {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      grt_buffer_t* b = nullptr;
      CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
      void* hp = nullptr;
      uint64_t va = 0;
      grt_host_mapping_t* hm = nullptr;
      CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) == GRT_OK);
      verify_unlocked_in_cb(ctx, [&](CrossThreadObs* o) {
        ctrl->hold_completions = 1;
        CHECK(grt_copy_h2d_pinned_async_v2(ctx, grt_buffer_addr(b), va, 4096u, o, obs_cb) ==
              GRT_OK);
        CHECK(!o->started.load());
        ctrl->hold_completions = 0;
        if (mode == 0) {
          CHECK(grt_context_sync(ctx) == GRT_OK);
        } else if (mode == 1) {
          grt_context_lock(ctx);
          CHECK(grt_context_sync(ctx) == GRT_OK);
          CHECK(!o->started.load());  // Must NOT run before outermost unlock!
          grt_context_unlock(ctx);
        } else {
          gaudirt::capi::ContextLock clk(ctx);
          CHECK(grt_context_sync(ctx) == GRT_OK);
          CHECK(!o->started.load());
        }
      });
      grt_host_free_pinned(hm);
      grt_buffer_free(b);
      CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
    }

    // 9b. Zero-length direct release, set_addr_checked replacement, and grt_graph_destroy
    //     all nested inside an outer grt_context_lock.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      grt_buffer_t* b = nullptr;
      CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
      verify_unlocked_in_cb(ctx, [&](CrossThreadObs* o) {
        grt_context_lock(ctx);
        CHECK(grt_copy_d2h_async(ctx, nullptr, 0ull, 0u, o, obs_cb) == GRT_OK);
        CHECK(!o->started.load());
        grt_context_unlock(ctx);
      });
      verify_unlocked_in_cb(ctx, [&](CrossThreadObs* o) {
        grt_context_lock(ctx);
        CHECK(grt_context_pin_external(ctx, 0ull, o, obs_cb) == GRT_OK);
        CHECK(!o->started.load());
        grt_context_unlock(ctx);
      });
      // Capture graph with 1 PatchParam; test set_addr_checked replacement & graph_destroy.
      CHECK(grt_capture_begin(ctx) == GRT_OK);
      grt_addr_t p_src{};
      CHECK(grt_capture_param_addr(ctx, grt_buffer_addr(b), &p_src) == GRT_OK);
      grt_addr_t dst_fixed{grt_buffer_addr(b) + 2048u, 0ull, 0u, 0ll};
      grt_operand_span_t rd{p_src, 256u};
      grt_operand_span_t wr{dst_fixed, 256u};
      grt_context_lock(ctx);
      CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
      CHECK(grt_stream_edma_copy(ctx, dst_fixed, p_src, 256u) == GRT_OK);
      CHECK(grt_context_commit_op(ctx) == GRT_OK);
      grt_context_unlock(ctx);
      grt_graph_t* g = nullptr;
      CHECK(grt_capture_end(ctx, &g) == GRT_OK);
      verify_unlocked_in_cb(ctx, [&](CrossThreadObs* o) {
        CHECK(grt_graph_set_addr_checked(g, p_src, grt_buffer_addr(b), 4096u, o, obs_cb) ==
              GRT_OK);
        grt_context_lock(ctx);
        CHECK(grt_graph_set_addr_checked(g, p_src, grt_buffer_addr(b), 4096u, nullptr, nullptr) ==
              GRT_OK);
        CHECK(!o->started.load());
        grt_context_unlock(ctx);
      });
      verify_unlocked_in_cb(ctx, [&](CrossThreadObs* o) {
        CHECK(grt_graph_set_addr_checked(g, p_src, grt_buffer_addr(b), 4096u, o, obs_cb) ==
              GRT_OK);
        grt_context_lock(ctx);
        grt_graph_destroy(g);
        CHECK(!o->started.load());
        grt_context_unlock(ctx);
      });
      grt_buffer_free(b);
      CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
    }
  }
  std::printf("  PASS [CE9]: Outermost callback delivery (cross-thread lock ok under C & C++ nesting)\n");

  // =========================================================================
  // Counterexample 10 (P1): O(N log N) batch H2D planning, exact max_descs
  // single-doorbell boundary, mid-batch fault retention, and zero DMA-Compute
  // ping-pong on consecutive H2D/D2H transfers.
  // =========================================================================
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    constexpr size_t kFourMiB = 4u * 1024u * 1024u;
    grt_buffer_t* b = nullptr;
    grt_buffer_t* b2 = nullptr;
    CHECK(grt_buffer_alloc(ctx, kFourMiB, &b) == GRT_OK);
    CHECK(grt_buffer_alloc(ctx, 4096u, &b2) == GRT_OK);
    const uint64_t base = grt_buffer_addr(b);
    const size_t max_descs = grt_copy_h2d_batch_async_max_descs(ctx);
    CHECK(max_descs > 0u);

    uint8_t src[64]{};
    // Overlap cases: unsorted partial, nested, duplicate -> all rejected with 0 TX submits.
    const uint32_t tx0 = ctrl->pdma_tx_submit_calls;
    grt_h2d_copy_desc_t unsorted_ov[3] = {
        {base + 1024u, src, 64u},
        {base + 256u, src, 64u},
        {base + 288u, src, 64u},
    };
    CHECK(grt_copy_h2d_batch_async(ctx, unsorted_ov, 3u) == GRT_ERR_INVALID_ARG);
    grt_h2d_copy_desc_t nested_ov[2] = {
        {base + 512u, src, 64u},
        {base + 520u, src, 8u},
    };
    CHECK(grt_copy_h2d_batch_async(ctx, nested_ov, 2u) == GRT_ERR_INVALID_ARG);
    grt_h2d_copy_desc_t dup_ov[2] = {
        {base + 128u, src, 16u},
        {base + 128u, src, 16u},
    };
    CHECK(grt_copy_h2d_batch_async(ctx, dup_ov, 2u) == GRT_ERR_INVALID_ARG);
    CHECK(ctrl->pdma_tx_submit_calls == tx0);

    // Adjacent touching + interleaved zero-length (unsorted) -> accepted in 1 TX submit.
    grt_h2d_copy_desc_t adj_ok[4] = {
        {base + 16u, src, 16u},
        {0ull, nullptr, 0u},
        {base + 0u, src, 16u},
        {base + 32u, src, 16u},
    };
    CHECK(grt_copy_h2d_batch_async(ctx, adj_ok, 4u) == GRT_OK);
    CHECK(ctrl->pdma_tx_submit_calls == tx0 + 1u);
    CHECK(grt_context_sync(ctx) == GRT_OK);

    // Exact boundary: max_descs -> 1 submit; max_descs + 1 -> 2 submits;
    // 65,536 descriptors (4 MiB) -> ceil(65536 / max_descs) submits and fast (< 500 ms).
    std::vector<grt_h2d_copy_desc_t> big(65536u);
    for (size_t i = 0u; i < big.size(); ++i) {
      // Reverse order to prove O(N log N) sorting handles unsorted input.
      const size_t slot = big.size() - 1u - i;
      big[i] = {base + slot * 64u, src, 64u};
    }
    const uint32_t txa = ctrl->pdma_tx_submit_calls;
    CHECK(grt_copy_h2d_batch_async(ctx, big.data(), max_descs) == GRT_OK);
    CHECK(ctrl->pdma_tx_submit_calls == txa + 1u);
    CHECK(grt_context_sync(ctx) == GRT_OK);

    const uint32_t txb = ctrl->pdma_tx_submit_calls;
    CHECK(grt_copy_h2d_batch_async(ctx, big.data(), max_descs + 1u) == GRT_OK);
    CHECK(ctrl->pdma_tx_submit_calls == txb + 2u);
    CHECK(grt_context_sync(ctx) == GRT_OK);

    const uint32_t txc = ctrl->pdma_tx_submit_calls;
    const auto t_start = std::chrono::steady_clock::now();
    CHECK(grt_copy_h2d_batch_async(ctx, big.data(), big.size()) == GRT_OK);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_start)
                                .count();
    const uint32_t exp_chunks =
        static_cast<uint32_t>((big.size() + max_descs - 1u) / max_descs);
    CHECK(ctrl->pdma_tx_submit_calls == txc + exp_chunks);
    CHECK(elapsed_ms < 500);
    CHECK(grt_context_sync(ctx) == GRT_OK);

    // 16x consecutive staged H2D with zero intervening Compute work -> tx=16, cmp=0!
    const uint32_t txd = ctrl->pdma_tx_submit_calls;
    const uint32_t cmpd = ctrl->compute_submit_calls;
    for (int k = 0; k < 16; ++k) {
      CHECK(grt_copy_h2d_async(ctx, base + static_cast<size_t>(k) * 64u, src, 64u) == GRT_OK);
    }
    CHECK(ctrl->pdma_tx_submit_calls == txd + 16u);
    CHECK(ctrl->compute_submit_calls == cmpd);  // ZERO spurious Compute doorbells!
    // Intervening Compute op advances expected_target, so 17th H2D properly orders after Compute.
    CHECK(grt_copy_d2d(ctx, grt_buffer_addr(b2), base, 64u) == GRT_OK);
    const uint32_t cmpe = ctrl->compute_submit_calls;
    CHECK(cmpe > cmpd);
    CHECK(grt_copy_h2d_async(ctx, base, src, 64u) == GRT_OK);
    CHECK(grt_context_sync(ctx) == GRT_OK);

    // 16x consecutive pinned D2H with zero intervening Compute work -> rx=16, cmp=0!
    void* hp = nullptr;
    uint64_t va = 0;
    grt_host_mapping_t* hm = nullptr;
    CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp, &va, &hm) == GRT_OK);
    // Warm up d2h_stream once and sync so it is ordered at the current Compute epoch.
    CHECK(grt_copy_d2h_pinned_async_v2(ctx, va, base, 64u, nullptr, nullptr) == GRT_OK);
    CHECK(grt_context_sync(ctx) == GRT_OK);
    const uint32_t rxd = ctrl->pdma_rx_submit_calls;
    const uint32_t cmpr = ctrl->compute_submit_calls;
    for (int k = 0; k < 16; ++k) {
      CHECK(grt_copy_d2h_pinned_async_v2(ctx, va + static_cast<size_t>(k) * 64u, base, 64u,
                                         nullptr, nullptr) == GRT_OK);
    }
    CHECK(ctrl->pdma_rx_submit_calls == rxd + 16u);
    CHECK(ctrl->compute_submit_calls == cmpr);  // ZERO spurious Compute doorbells!
    CHECK(grt_context_sync(ctx) == GRT_OK);

    // Mid-batch bad_alloc/submit fault after chunk 0 submits retains `b`.
    ctrl->hold_completions = 1;
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "pdma_tx");
    ctrl->fail_submit_after = 1;
    CHECK(grt_copy_h2d_batch_async(ctx, big.data(), max_descs + 1u) != GRT_OK);
    const uint32_t fb = ctrl->free_buf_calls;
    grt_buffer_free(b);
    CHECK(ctrl->free_buf_calls == fb);  // Retained until close!
    grt_buffer_free(b2);
    grt_host_free_pinned(hm);
    CHECK(grt_context_close_v2(ctx, nullptr) == GRT_ERR_RUNTIME);
    std::printf("  PASS [CE10]: O(N log N) batch (65536=%lld ms, max_descs=%zu, chunks=%u) + 0 DMA-Compute ping-pong\n",
                static_cast<long long>(elapsed_ms), max_descs, exp_chunks);
  }

  // =========================================================================
  // CE11: Step 2 G4/G5 invariants (S4, S6 0-alloc, N4 set_addr wraparound, S11 sync-in-capture).
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto st = dev->create_stream(StreamKind::Compute, 0u);
    auto buf_a = dev->alloc_hbm(4096u, 256u);
    auto buf_b = dev->alloc_hbm(4096u, 256u);

    // S4: failed add_gemm (bad dim M=0) must not mutate predicate slot alignment / required flag.
    {
      Graph g;
      auto p_pred = g.param_addr();  // unbound
      GemmParams bad{};
      bad.M = 0; bad.N = 16; bad.K = 16;
      bad.dtype_in = DType::BF16; bad.dtype_out = DType::BF16;
      bad.addr_a = buf_a.addr(); bad.addr_b = buf_a.addr(); bad.addr_c = buf_b.addr();
      bad.predicate = PredicateRef(p_pred, 3u, 4u);
      CHECK(throws_any([&] { g.add_gemm(bad); }));
      // Record a valid EDMA copy and compile; leaving p_pred unbound MUST succeed (not required!).
      g.add_edma_copy(buf_b.addr(), buf_a.addr(), 256u);
      auto ex = g.compile(*dev);
      ex.launch(st);
      st.sync();
    }

    // S6: extra_addr_bounds resolves to 0 -> compile() throws with ZERO new HBM allocs / PDMAs.
    {
      Graph g;
      auto p = g.param_addr(0x100ull);
      g.require_disjoint(p + (-0x100), 16u, buf_a.addr(), 16u);
      g.add_edma_copy(buf_b.addr(), buf_a.addr(), 256u);
      const uint32_t a0 = ctrl->alloc_buf_calls;
      const uint32_t tx0 = ctrl->pdma_tx_submit_calls;
      bool threw = false;
      try { (void)g.compile(*dev); } catch (const std::invalid_argument&) { threw = true; }
      CHECK(threw);
      CHECK(ctrl->alloc_buf_calls == a0);
      CHECK(ctrl->pdma_tx_submit_calls == tx0);
    }

    // N4: require_disjoint 64 B slot -> set_addr(UINT64_MAX - 8) fails fast.
    {
      Graph g;
      auto p = g.param_addr(0x10000ull);
      g.require_disjoint(p, 64u, buf_a.addr(), 64u);
      g.add_edma_copy(buf_b.addr(), buf_a.addr(), 256u);
      auto ex = g.compile(*dev);
      bool threw = false;
      try {
        ex.set_addr(p.slot(), std::numeric_limits<uint64_t>::max() - 8ull);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    }

    // S11: Stream::sync() fails cleanly during active capture without corrupting capture state.
    {
      st.begin_capture();
      bool threw = false;
      try { st.sync(); } catch (const std::logic_error&) { threw = true; }
      CHECK(threw);
      CHECK(st.is_capturing());
      st.abort_capture();
      CHECK(!st.is_capturing());
      st.sync();
    }

    buf_b = Buffer{};
    buf_a = Buffer{};
    { Stream drop = std::move(st); }
    dev->close();
    dev.reset();

    // S11 (C-ABI): grt_context_sync() fails cleanly during active capture.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      CHECK(grt_capture_begin(ctx) == GRT_OK);
      CHECK(grt_context_sync(ctx) != GRT_OK);
      CHECK(grt_context_is_capturing(ctx) == 1);
      grt_capture_abort(ctx);
      CHECK(grt_context_sync(ctx) == GRT_OK);
      uint32_t cs = 0u;
      CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }
    std::printf("  PASS [CE11]: Step 2 G4/G5 (S4, S6 0-alloc, N4 wraparound, S11 sync-in-capture)\n");
  }

  // =========================================================================
  // CE12: Step 3 M1 ctor validation, single-active-profiler, ts_pool fail-fast & mmap handle retain.
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto dev2 = Device::open(kFakeMod);
    auto st = dev->create_stream(StreamKind::Compute, 0u);
    auto tx = dev->create_stream(StreamKind::DmaH2D, 0u);
    auto st2 = dev2->create_stream(StreamKind::Compute, 0u);

    CHECK(throws_any([&] { StreamProfiler bad(*dev, tx); }));
    CHECK(throws_any([&] { StreamProfiler bad(*dev, st2); }));
    CHECK(throws_any([&] { StreamProfiler bad(*dev, st, 17u * 1024u * 1024u); }));

    // alloc failure throws & leaves enabled=false.
    StreamProfiler prof(*dev, st, 128u);
    ctrl->fail_ts_alloc_after = 0;
    CHECK(throws_any([&] { prof.set_enabled(true); }));
    CHECK(!prof.is_enabled());
    const uint32_t allocs_after_fail = ctrl->ts_alloc_calls;
    CHECK(allocs_after_fail == 1u);

    // mmap failure retains handle so retry does NOT re-call hlthunk_allocate_timestamp_elements.
    ctrl->fail_ts_mmap_once = 1;
    CHECK(throws_any([&] { prof.set_enabled(true); }));
    CHECK(!prof.is_enabled());
    CHECK(ctrl->ts_alloc_calls == allocs_after_fail + 1u);
    CHECK(throws_any([&] { prof.set_enabled(true); }));
    CHECK(ctrl->ts_alloc_calls == allocs_after_fail + 1u);  // Handle retained, zero second alloc!

    // Fresh device: single-active-profiler guard.
    { Stream drop = std::move(st2); }
    dev2->close();
    dev2.reset();
    { Stream drop = std::move(tx); }
    { Stream drop = std::move(st); }
    prof.reset();
    // Wait: destroy prof & dev in nested scope.
    dev2 = Device::open(kFakeMod);
    auto c0 = dev2->create_stream(StreamKind::Compute, 0u);
    auto c1 = dev2->create_stream(StreamKind::Compute, 1u);
    StreamProfiler p0(*dev2, c0, 128u);
    StreamProfiler p1(*dev2, c1, 128u);
    p0.set_enabled(true);
    CHECK(p0.is_enabled());
    CHECK(throws_any([&] { p1.set_enabled(true); }));
    CHECK(!p1.is_enabled());
    p0.set_enabled(false);
    p1.set_enabled(true);
    CHECK(p1.is_enabled());
    p1.set_enabled(false);
    std::printf("  PASS [CE12]: Step 3 M1 ctor guards, fail-fast ts_pool, mmap retain & single-active profiler\n");
  }

  // =========================================================================
  // CE13: Step 3 M1 post-Stream-destroy UAF guard (N3-01) & 8x cached ts_pool reuse (S3-02).
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto ba = dev->alloc_hbm(4096u, 256u);
    auto bb = dev->alloc_hbm(4096u, 256u);
    {
      auto st = std::make_unique<Stream>(dev->create_stream(StreamKind::Compute, 0u));
      for (int iter = 0; iter < 8; ++iter) {
        StreamProfiler p(*dev, *st, 128u);
        p.set_enabled(true);
        st->edma_copy(bb.addr(), ba.addr(), 256u);
        const std::string js = p.export_json();
        CHECK(js.find("\"total_dispatches\": 1") != std::string::npos);
      }
      CHECK(ctrl->ts_alloc_calls == 1u);  // Single cached ts_pool reused across all 8 cycles!

      auto prof = std::make_unique<StreamProfiler>(*dev, *st, 128u);
      prof->set_enabled(true);
      const uint64_t h = prof->scope_begin("live_scope");
      CHECK(h != 0ull);
      st->edma_copy(bb.addr(), ba.addr(), 256u);
      st->sync();
      st.reset();  // Destroy Stream while StreamProfiler is alive and enabled!
      prof->scope_end(h);
      CHECK(prof->scope_begin("after_destroy") == 0ull);
      const std::string js = prof->export_json();
      CHECK(js.find("\"total_dispatches\": 1") != std::string::npos);
      prof->reset();
      prof->set_enabled(false);
      bool threw_dead = false;
      try {
        prof->set_enabled(true);
      } catch (const std::exception&) {
        threw_dead = true;
      }
      CHECK(threw_dead);
      CHECK(!prof->is_enabled());
      prof.reset();
    }
    ba = Buffer{};
    bb = Buffer{};
    dev->close();
    std::printf("  PASS [CE13]: Step 3 M1 post-Stream-destroy UAF guard & 8x cached ts_pool reuse\n");
  }

  // =========================================================================
  // CE14: Step 3 M4 inverted Compute HW TS (S3-11) & empty/duplicate Comm scope (N3-03).
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto ba = dev->alloc_hbm(4096u, 256u);
    auto bb = dev->alloc_hbm(4096u, 256u);
    {
      auto st = dev->create_stream(StreamKind::Compute, 0u);
      StreamProfiler p(*dev, st, 128u);
      p.set_enabled(true);
      // Empty Comm scope + duplicate scope_end must emit 0 spurious dispatches (N3-03).
      const uint64_t hc = p.scope_begin("fake_comm", ProfCategory::Comm, 0u, 0u, 4096u);
      p.scope_end(hc);
      p.scope_end(hc);
      const std::string jc = p.export_json();
      CHECK(jc.find("\"total_dispatches\": 0") != std::string::npos);
      CHECK(jc.find("\"total_comm_bytes\": 0") != std::string::npos);

      // Inverted Compute HW timestamps -> timing_complete: false & non_monotonic >= 1.
      p.reset();
      ctrl->ts_override_vals[0] = 9'000'000'000'000'000ULL;
      ctrl->ts_override_vals[1] = 8'000'000'000'000'000ULL;
      ctrl->ts_override_count = 2u;
      ctrl->ts_override_next = 0u;
      st.edma_copy(bb.addr(), ba.addr(), 256u);
      st.edma_copy(bb.addr(), ba.addr(), 256u);
      const std::string ji = p.export_json();
      CHECK(ji.find("\"timing_complete\": false") != std::string::npos);
      CHECK(ji.find("\"hw_timestamps_non_monotonic\": 1") != std::string::npos);
      CHECK(ji.find("\"device_active_ms\": null") != std::string::npos);
    }
    ba = Buffer{};
    bb = Buffer{};
    dev->close();
    std::printf("  PASS [CE14]: Step 3 M4 inverted Compute TS & zero spurious Comm scope barrier\n");
  }

  // =========================================================================
  // CE15 & CE16: C-ABI empty JSON schema parity (N3-07) & set_enabled fail-fast mirror (N3-16).
  // =========================================================================
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    char* raw = nullptr;
    CHECK(grt_profiler_export_json(ctx, &raw) == GRT_OK && raw != nullptr);
    const std::string js(raw);
    grt_profiler_free_string(raw);
    CHECK(js == StreamProfiler::empty_report_json());
    CHECK(js.find("\"roofline\":") != std::string::npos);
    CHECK(js.find("\"bubble_pct\": null") != std::string::npos);

    ctrl->fail_ts_alloc_after = 0;
    CHECK(grt_profiler_set_enabled(ctx, 1u) == GRT_ERR_RUNTIME);
    CHECK(grt_profiler_is_enabled(ctx) == 0);
    uint32_t cs = 0u;
    CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
    CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    std::printf("  PASS [CE15-16]: C-ABI empty JSON schema parity & set_enabled fail-fast mirror\n");
  }

  // =========================================================================
  // CE17: Gate 0 profiler P0-2/P1-P6 (double reset across capture, growth mmap fail
  //       doesn't brick smaller pool, disabled A doesn't block B, empty JSON parity).
  // =========================================================================
  {
    api.reset();
    {
      char* eraw = nullptr;
      CHECK(grt_profiler_empty_report_json(&eraw) == GRT_OK && eraw != nullptr);
      CHECK(std::string(eraw) == StreamProfiler::empty_report_json());
      grt_profiler_free_string(eraw);
      CHECK(grt_profiler_empty_report_json(nullptr) == GRT_ERR_INVALID_ARG);
    }
    auto dev = Device::open(kFakeMod);
    auto ba = dev->alloc_hbm(4096u, 256u);
    auto bb = dev->alloc_hbm(4096u, 256u);
    {
      auto st = dev->create_stream(StreamKind::Compute, 0u);
      StreamProfiler pa(*dev, st, 128u);
      StreamProfiler pb(*dev, st, 128u);
      pa.set_enabled(true);
      st.edma_copy(bb.addr(), ba.addr(), 256u);
      // Double reset across capture: first reset during capture catches sync_by_token
      // without syncing or dropping main_has_unverified_work; second reset after abort_capture
      // MUST still sync the stream even though `submits` is now empty (P0-2).
      st.begin_capture();
      const uint32_t wb_before_cap_reset = ctrl->wait_blocking_calls;
      pa.reset();
      CHECK(ctrl->wait_blocking_calls == wb_before_cap_reset);
      st.abort_capture();
      const uint32_t wb_before_second_reset = ctrl->wait_blocking_calls;
      pa.reset();
      CHECK(ctrl->wait_blocking_calls > wb_before_second_reset);
      CHECK(pa.export_json().find("\"total_dispatches\": 0") != std::string::npos);

      // Growth mmap failure on a larger profiler must NOT brick existing 128-slot pool.
      pa.set_enabled(false);
      StreamProfiler pbig(*dev, st, 256u);
      ctrl->fail_ts_mmap_once = 1;
      bool big_threw = false;
      try {
        pbig.set_enabled(true);
      } catch (const std::exception&) {
        big_threw = true;
      }
      CHECK(big_threw);
      CHECK(ctrl->ts_alloc_calls == 2u);  // 128-slot initial + 256-slot retained growth handle.
      // Disabled pa must NOT block pb from enabling and recording on the same Device.
      pb.set_enabled(true);
      st.edma_copy(bb.addr(), ba.addr(), 256u);
      const std::string jb = pb.export_json();
      CHECK(jb.find("\"total_dispatches\": 1") != std::string::npos);
      CHECK(jb.find("\"timing_complete\": true") != std::string::npos);
      pb.set_enabled(false);
      pb.reset();

      // P1-3: larger un-reset disabled session leaving ts_next > 0 must NOT have ts_budget
      // shrunk by a smaller follow-on session.
      StreamProfiler plarge(*dev, st, 1024u);
      plarge.set_enabled(true);
      for (int i = 0; i < 65; ++i) st.edma_copy(bb.addr(), ba.addr(), 256u);
      st.sync();
      plarge.set_enabled(false);
      StreamProfiler psmall(*dev, st, 64u);
      psmall.set_enabled(true);
      st.edma_copy(bb.addr(), ba.addr(), 256u);
      const std::string js = psmall.export_json();
      CHECK(js.find("\"hw_timestamps_overflow\": 0") != std::string::npos);
      CHECK(js.find("\"hw_timestamps_resolved\": 1") != std::string::npos);
      psmall.set_enabled(false);
      psmall.reset();
      plarge.reset();
    }
    ba = Buffer{};
    bb = Buffer{};
    dev->close();
    std::printf("  PASS [CE17]: Gate 0 double-reset, growth mmap fail, disabled A -> B & empty JSON\n");
  }

  // =========================================================================
  // CE18: Gate 0 P1-G1 (unbound negative-offset PatchSlot GEMM) & P1-P2 (multi-compute TS).
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    auto ba = dev->alloc_hbm(64u * 1024u, 256u);
    auto bb = dev->alloc_hbm(64u * 1024u, 256u);
    auto bc = dev->alloc_hbm(64u * 1024u, 256u);
    {
      // P1-G1: unbound PatchSlot with negative offset -256 & batch=2 must NOT underflow-throw.
      Graph g;
      AddrRef pc = g.param_addr();
      GemmParams gp{};
      gp.addr_a = ba.addr();
      gp.addr_b = bb.addr();
      gp.addr_c = pc + (-256ll);
      gp.M = 64u; gp.N = 64u; gp.K = 64u; gp.batch = 2u;
      gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
      g.add_gemm(gp);
      GraphExec ex = g.compile(*dev);
      ex.set_addr(pc, bc.dev_addr + 256ull);

      // P1-P2: two active Compute streams -> early submit inside dispatch() must still register TS.
      auto s0 = dev->create_stream(StreamKind::Compute, 0u);
      auto s1 = dev->create_stream(StreamKind::Compute, 1u);
      StreamProfiler p0(*dev, s0, 128u);
      p0.set_enabled(true);
      const uint32_t reg_before = ctrl->ts_reg_calls;
      ex.launch(s0);
      // Timestamp must be registered on launch (not lazily rescued by export_json()).
      CHECK(ctrl->ts_reg_calls == reg_before + 1u);
      s0.sync();
      const std::string j0 = p0.export_json();
      CHECK(j0.find("\"hw_timestamps_resolved\": 1") != std::string::npos);
      CHECK(j0.find("\"timing_complete\": true") != std::string::npos);
      (void)s1;
    }
    ba = Buffer{};
    bb = Buffer{};
    bc = Buffer{};
    dev->close();
    std::printf("  PASS [CE18]: Gate 0 unbound neg-offset PatchSlot GEMM & multi-compute TS\n");
  }

  // =========================================================================
  // CE19: 2 MiB On-Chip SRAM Kernel Code Pool (disjoint from 46 MiB data SRAM,
  //       free-list reuse, GraphExec lifetime pin, transparent HBM fallback,
  //       telemetry stats, and fail-stop DMA quarantine).
  // =========================================================================
  {
    api.reset();
    auto dev = Device::open(kFakeMod);
    const auto& props = dev->props();
    CHECK(props.sram_code_pool_size == 2u * 1024u * 1024u);
    CHECK(props.sram_size == 46u * 1024u * 1024u);
    const uint64_t code_lo = props.sram_base + props.sram_size;
    const uint64_t code_hi = code_lo + props.sram_code_pool_size;
    auto sram = dev->sram_arena();
    CHECK(sram.base() == props.sram_base && sram.capacity() == props.sram_size);

    std::vector<uint8_t> k1m_a(1024u * 1024u, 0x11u);
    std::vector<uint8_t> k1m_b(1024u * 1024u, 0x22u);
    std::vector<uint8_t> k1m_c(1024u * 1024u, 0x33u);
    std::vector<uint8_t> k1m_d(1024u * 1024u, 0x44u);
    // 1. First kernel lands inside [code_lo, code_hi); identical second load content-dedups to exact same PC!
    uint64_t first_addr = 0;
    {
      TpcKernel k1 = TpcKernel::load_raw_text(*dev, k1m_a.data(), k1m_a.size());
      CHECK(static_cast<bool>(k1));
      first_addr = k1.code_addr();
      CHECK(first_addr == code_lo);
      CHECK(first_addr >= props.sram_base + props.sram_size && first_addr < code_hi);
      // Loading identical bytes again reuses exact PC with zero extra SRAM allocation!
      TpcKernel k2 = TpcKernel::load_raw_text(*dev, k1m_a.data(), k1m_a.size());
      CHECK(static_cast<bool>(k2) && k2.code_addr() == first_addr);
      const auto st = dev->sram_code_pool_stats();
      CHECK(st.capacity_bytes == 2u * 1024u * 1024u &&
            st.used_bytes == 1024u * 1024u && st.peak_bytes == 1024u * 1024u &&
            st.live_unique_kernels == 1u && st.dedup_hits == 1u &&
            st.live_hbm_spill_count == 0u && st.live_hbm_spill_bytes == 0u &&
            st.total_hbm_spill_count == 0u && st.total_hbm_spill_bytes == 0u);
    }
    // 2. Destroying both owners returns the 1 MiB slice -> next load reuses exact same SRAM address.
    {
      const auto st0 = dev->sram_code_pool_stats();
      CHECK(st0.used_bytes == 0u && st0.peak_bytes == 1024u * 1024u && st0.live_unique_kernels == 0u);
      TpcKernel k_reuse = TpcKernel::load_raw_text(*dev, k1m_a.data(), k1m_a.size());
      CHECK(k_reuse.code_addr() == first_addr);
    }
    // 3. GraphExec retains the SRAM slice even after TpcKernel is destroyed; identical code still dedups
    //    to GraphExec's live slice, while distinct code takes slot 1; slice returns once GraphExec dies.
    {
      auto buf = dev->alloc_hbm(4096u, 256u);
      Graph g;
      {
        TpcKernel k_tmp = TpcKernel::load_raw_text(*dev, k1m_a.data(), k1m_a.size());
        CHECK(k_tmp.code_addr() == code_lo);
        TpcLaunchParams lp{};
        lp.grid = {1u, 1u, 1u, 1u, 1u};
        g.add_tpc(k_tmp, {TensorDesc::write(buf.addr(), DType::FP32, {64u})}, lp);
      }
      // `k_tmp` is gone, but `g` + `ex` still retain `code_lo`:
      //   - identical `k1m_a` hits dedup at `code_lo`!
      //   - distinct `k1m_b` allocates slot 1 (`code_lo + 1 MiB`)!
      GraphExec ex = g.compile(*dev);
      {
        TpcKernel k_same = TpcKernel::load_raw_text(*dev, k1m_a.data(), k1m_a.size());
        CHECK(k_same.code_addr() == code_lo);
        TpcKernel k_distinct = TpcKernel::load_raw_text(*dev, k1m_b.data(), k1m_b.size());
        CHECK(k_distinct.code_addr() == code_lo + 1024u * 1024u);
      }
      ex = GraphExec{};
      g = Graph{};
      // Now both `g` and `ex` are destroyed -> `code_lo` is free again!
      TpcKernel k_after = TpcKernel::load_raw_text(*dev, k1m_b.data(), k1m_b.size());
      CHECK(k_after.code_addr() == code_lo);
    }
    // 4. Fill all 2 MiB with 2 distinct kernels, then verify 3rd distinct kernel spills cleanly to HBM
    //    and reports live vs cumulative spill counters accurately on acquire & release.
    {
      TpcKernel ka = TpcKernel::load_raw_text(*dev, k1m_a.data(), k1m_a.size());
      TpcKernel kb = TpcKernel::load_raw_text(*dev, k1m_b.data(), k1m_b.size());
      CHECK(ka.code_addr() == code_lo && kb.code_addr() == code_lo + 1024u * 1024u);
      {
        TpcKernel k_hbm = TpcKernel::load_raw_text(*dev, k1m_c.data(), k1m_c.size());
        CHECK(static_cast<bool>(k_hbm));
        CHECK(k_hbm.code_addr() < code_lo || k_hbm.code_addr() >= code_hi);
        // Duplicate load of an HBM-spilled kernel also content-dedups without spilling a 2nd time!
        TpcKernel k_hbm_dup = TpcKernel::load_raw_text(*dev, k1m_c.data(), k1m_c.size());
        CHECK(k_hbm_dup.code_addr() == k_hbm.code_addr());
        const auto st_sp = dev->sram_code_pool_stats();
        CHECK(st_sp.used_bytes == 2u * 1024u * 1024u &&
              st_sp.peak_bytes == 2u * 1024u * 1024u &&
              st_sp.live_unique_kernels == 3u &&
              st_sp.live_hbm_spill_count == 1u &&
              st_sp.live_hbm_spill_bytes == 1024u * 1024u &&
              st_sp.total_hbm_spill_count == 1u &&
              st_sp.total_hbm_spill_bytes == 1024u * 1024u);
      }
      // Once spilled HBM kernel drops, live_hbm_spill resets to 0 while total_hbm_spill remains 1.
      const auto st_post = dev->sram_code_pool_stats();
      CHECK(st_post.live_hbm_spill_count == 0u && st_post.live_hbm_spill_bytes == 0u &&
            st_post.total_hbm_spill_count == 1u && st_post.live_unique_kernels == 2u);
      // Free slot 1 and load distinct `k1m_d` -> re-enters SRAM at exact slot 1!
      kb = TpcKernel{};
      TpcKernel k_refill = TpcKernel::load_raw_text(*dev, k1m_d.data(), k1m_d.size());
      CHECK(k_refill.code_addr() == code_lo + 1024u * 1024u);
    }
    // 5. DMA fault during TpcKernel::load_raw_text triggers fail-stop cleanly without publishing
    //    or crashing, and quarantines the allocated slice.
    ctrl->fail_submit_after = 0;
    ctrl->fail_submit_rc = -2;
    bool load_threw = false;
    try {
      (void)TpcKernel::load_raw_text(*dev, k1m_a.data(), 256u);
    } catch (const std::runtime_error&) {
      load_threw = true;
    }
    CHECK(load_threw && dev->is_faulted());
    CHECK(dev->sram_code_pool_stats().live_unique_kernels == 0u);
    dev->close();
    std::printf("  PASS [CE19]: 2 MiB SRAM Kernel Code Pool (disjoint, content-dedup, GraphExec pin, HBM fallback + stats, fault quarantine)\n");
  }

  std::printf("=== TEST 00 L0 MOCK FAULT INJECTION PASSED (ALL 19 COUNTEREXAMPLES) ===\n");
  return 0;
}
