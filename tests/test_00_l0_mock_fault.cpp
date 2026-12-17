// SPDX-License-Identifier: Apache-2.0
// Real-production LD_PRELOAD fault-injection suite covering all 6 L0 contract counterexamples
// against the UNMODIFIED libgaudirt.so and libgaudirt_c.so (zero test-only production branches).
// Run via CTest with LD_PRELOAD=$<TARGET_FILE:gaudirt_test_mock_scal>.
#include "gaudirt/c_api.h"
#include "gaudirt/gaudirt.hpp"
#include "gaudirt/profiler.hpp"
#include "test_mock_scal.h"

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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
    const int32_t close_rc = grt_context_close(ctx);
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
    CHECK(grt_context_close(ctx2) == GRT_OK);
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
    CHECK(grt_context_close(ctx) == GRT_OK);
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
  // Counterexample 4: Borrowed memory grt_host_unregister_v2 + legacy v1 SIGABRT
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
    CHECK(grt_host_unregister_v2(hm) == GRT_ERR_INFLIGHT);
    CHECK(ctrl->unmap_calls == unmaps_before);  // Must NOT unmap while PDMA possibly in flight!

    grt_buffer_free(buf);
    CHECK(grt_context_close(ctx) == GRT_ERR_RUNTIME);  // Confirmed stop; now borrowed_mem safe.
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
  std::printf("  PASS [CE4]: grt_host_unregister_v2 GRT_ERR_INFLIGHT + v1 SIGABRT (4/4) + throwing cb\n");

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
    CHECK(grt_context_close(ctx) == GRT_OK);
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
    CHECK(grt_context_close(ctx) == GRT_ERR_INFLIGHT);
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
    CHECK(grt_host_unregister_v2(hm) == GRT_ERR_INFLIGHT);
    CHECK(grt_context_close(ctx) == GRT_ERR_RUNTIME);  // Confirmed close stops hardware.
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
    CHECK(grt_stream_edma_copy(ctx, fixed_dst, p_src, 256u) == GRT_OK);
    grt_operand_span_t rd{p_src, 256u}, wr{fixed_dst, 256u};
    CHECK(grt_context_track_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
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
    CHECK(grt_context_close(ctx) == GRT_ERR_RUNTIME);
    CHECK(cb_calls.load() == 1);  // Released once after confirmed close!
  }
  std::printf("  PASS [CE6]: ClosedUnconfirmed (0 cb, no double-close), unmap fail, profiler lifetime\n");

  std::printf("=== TEST 00 L0 MOCK FAULT INJECTION PASSED (ALL 6 COUNTEREXAMPLES) ===\n");
  return 0;
}
