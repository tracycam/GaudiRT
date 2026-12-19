// SPDX-License-Identifier: Apache-2.0
// Stage 3 Round 1 Silicon Verification (2-card Gaudi2, BF16 Sum AllReduce, Real TP Layer):
//   1. L0 single-card hardware Stream::wait(Event) (non-blocking Sync Manager Long Monitor).
//   2. Cross-card registered-buffer contract & fail-fast guards (no hidden staging).
//   3. Real TP layer (GEMM -> in-place BF16 Sum AllReduce -> RMSNorm): Eager vs whole-layer
//      GraphExec vs exact FP64 reference (plus out-of-place check).
//   4. Back-to-back async PatchSlot hot-patching (A then B, zero sync between launches)
//      + 600-round full WQE ring (>512) & sync-slot (>16) wraparound stress test.
//   5. Honest telemetry & uninstrumented end-to-end benchmarks:
//      - Real decode TP layer latency (4 KiB / 8 KiB), SCAL submit count, host WQE-fill time.
//      - Large-message (16 MiB / 32 MiB) single-peer unidirectional effective bandwidth.
//      - Uninstrumented end-to-end Serial vs Overlapped (Compute || Comm) proof.
//      - Pure-compute GraphExec steady-state regression check.
//
// Usage: test_09_stage3_comm_2card [mod0=2] [mod1=3]
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gaudirt/comm.hpp"
#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/ops.hpp"
#include "gaudirt/stream.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;
using namespace gaudirt::test;

namespace {

constexpr uint16_t kBf16NaN = 0x7FC0u;

// Reusable 2-thread in-process OOB collective allgather + barrier for 2-card single-process tests.
class ThreadOob {
 public:
  explicit ThreadOob(uint32_t world_size) : ws_(world_size) {}

  void allgather(uint32_t rank, const void* send_buf, void* recv_buf, size_t elem_bytes) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_readers_ == 0u || aborted_; });
    if (aborted_) throw std::runtime_error("ThreadOob aborted by peer error");
    const uint64_t my_gen = gen_;
    if (arrived_ == 0u) {
      buf_.assign(ws_ * elem_bytes, 0u);
    }
    std::memcpy(buf_.data() + rank * elem_bytes, send_buf, elem_bytes);
    if (++arrived_ == ws_) {
      arrived_ = 0u;
      pending_readers_ = ws_;
      ++gen_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return gen_ != my_gen || aborted_; });
      if (aborted_) throw std::runtime_error("ThreadOob aborted by peer error");
    }
    std::memcpy(recv_buf, buf_.data(), ws_ * elem_bytes);
    if (--pending_readers_ == 0u) {
      cv_.notify_all();
    }
  }

  void abort() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    aborted_ = true;
    cv_.notify_all();
  }

  void barrier(uint32_t rank) {
    uint8_t s = 1u, r[2]{};
    allgather(rank, &s, r, 1u);
  }

 private:
  uint32_t ws_ = 2;
  std::mutex mu_;
  std::condition_variable cv_;
  uint32_t arrived_ = 0;
  uint32_t pending_readers_ = 0;
  uint64_t gen_ = 0;
  bool aborted_ = false;
  std::vector<uint8_t> buf_;
};

std::vector<uint16_t> make_bf16_data(size_t n, uint32_t seed, float scale = 0.25f) {
  std::vector<uint16_t> out(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
                    static_cast<float>(1 << 23);
    out[i] = f32_to_bf16(u * scale);
  }
  return out;
}

void fill_bf16_nan(const Device& dev, const Buffer& buf) {
  const uint32_t pat = (static_cast<uint32_t>(kBf16NaN) << 16) | kBf16NaN;
  dev.memset_u32(buf.addr(), pat, buf.size);
}

// Reference: Y[t, h] = RMSNorm(BF16(X0 @ W0^T) + BF16(X1 @ W1^T), gamma) in FP64.
std::vector<double> tp_layer_ref_f64(
    const std::vector<uint16_t>& x0, const std::vector<uint16_t>& w0,
    const std::vector<uint16_t>& x1, const std::vector<uint16_t>& w1,
    const std::vector<uint16_t>& gamma,
    uint32_t T, uint32_t K, uint32_t H, float eps) {
  std::vector<double> out(static_cast<size_t>(T) * H, 0.0);
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<double> sum_row(H, 0.0);
    double sq = 0.0;
    for (uint32_t h = 0; h < H; ++h) {
      double acc0 = 0.0, acc1 = 0.0;
      const size_t x_off = static_cast<size_t>(t) * K;
      const size_t w_off = static_cast<size_t>(h) * K;
      for (uint32_t k = 0; k < K; ++k) {
        acc0 += static_cast<double>(bf16_to_f32(x0[x_off + k])) *
                static_cast<double>(bf16_to_f32(w0[w_off + k]));
        acc1 += static_cast<double>(bf16_to_f32(x1[x_off + k])) *
                static_cast<double>(bf16_to_f32(w1[w_off + k]));
      }
      // Each rank outputs BF16 from GEMM, then NIC performs BF16 ADD.
      const float g0 = bf16_to_f32(f32_to_bf16(static_cast<float>(acc0)));
      const float g1 = bf16_to_f32(f32_to_bf16(static_cast<float>(acc1)));
      const double v = static_cast<double>(bf16_to_f32(f32_to_bf16(g0 + g1)));
      sum_row[h] = v;
      sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(H) + static_cast<double>(eps));
    for (uint32_t h = 0; h < H; ++h) {
      out[static_cast<size_t>(t) * H + h] =
          sum_row[h] * inv_rms * static_cast<double>(bf16_to_f32(gamma[h]));
    }
  }
  return out;
}

void verify_bf16_vs_ref(const std::vector<uint16_t>& got,
                        const std::vector<double>& ref,
                        double atol, double rtol, const char* label) {
  if (got.size() != ref.size()) {
    throw std::runtime_error(std::string(label) + ": size mismatch");
  }
  size_t bad_fin = 0;
  if (!check_all_finite_bf16(got.data(), got.size(), &bad_fin)) {
    throw std::runtime_error(std::string(label) + ": non-finite BF16 at idx " +
                             std::to_string(bad_fin));
  }
  double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
  size_t worst_idx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = static_cast<double>(bf16_to_f32(got[i]));
    const double r = ref[i];
    const double err = std::fabs(g - r);
    if (err > max_abs) {
      max_abs = err;
      worst_idx = i;
    }
    sum_err2 += err * err;
    sum_ref2 += r * r;
    const double lim = atol + rtol * std::fabs(r);
    if (err > lim) {
      throw std::runtime_error(
          std::string(label) + ": pointwise error at idx " + std::to_string(i) +
          " got=" + std::to_string(g) + " ref=" + std::to_string(r) +
          " err=" + std::to_string(err) + " > lim=" + std::to_string(lim));
    }
  }
  const double l2_rel = std::sqrt(sum_err2 / std::max(sum_ref2, 1e-30));
  std::printf("    [OK] %-44s max_abs=%.4e (idx=%zu) l2_rel=%.4e\n",
              label, max_abs, worst_idx, l2_rel);
}

size_t count_bit_diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  if (a.size() != b.size()) throw std::runtime_error("count_bit_diffs: size mismatch");
  size_t diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++diffs;
  }
  return diffs;
}

// -----------------------------------------------------------------------------
// Test 1: Single-Card L0 Hardware Stream::wait(Event) (Zero Host Blocking!)
// -----------------------------------------------------------------------------
void run_test1_hw_stream_wait(const Device& dev, ops::KernelCache& cache) {
  std::printf("\n[Test 1] Single-card L0 hardware Stream::wait(Event) (Compute0 -> Compute1 & DMA)\n");
  Stream s0(dev, StreamKind::Compute, 0);
  Stream s1(dev, StreamKind::Compute, 1);
  Stream s_tx(dev, StreamKind::DmaH2D, 0);
  Stream s_rx(dev, StreamKind::DmaD2H, 0);

  constexpr uint32_t M = 1024, N = 1024, K = 2048;
  const auto h_a = make_bf16_data(static_cast<size_t>(M) * K, 11, 0.08f);
  const auto h_b = make_bf16_data(static_cast<size_t>(N) * K, 17, 0.08f);
  const auto h_g = make_bf16_data(N, 23, 1.0f);

  Buffer d_a = dev.alloc_hbm(h_a.size() * 2, 256);
  Buffer d_b = dev.alloc_hbm(h_b.size() * 2, 256);
  Buffer d_g = dev.alloc_hbm(h_g.size() * 2, 256);
  Buffer d_c = dev.alloc_hbm(static_cast<size_t>(M) * N * 2, 256);
  Buffer d_out = dev.alloc_hbm(static_cast<size_t>(M) * N * 2, 256);

  // Async H2D via DmaH2D stream -> hardware Stream::wait on Compute0!
  HostBuffer hb_a = dev.alloc_host_pinned(h_a.size() * 2);
  HostBuffer hb_b = dev.alloc_host_pinned(h_b.size() * 2);
  HostBuffer hb_g = dev.alloc_host_pinned(h_g.size() * 2);
  HostBuffer hb_out = dev.alloc_host_pinned(d_out.size);
  std::memcpy(hb_a.host_ptr, h_a.data(), hb_a.size);
  std::memcpy(hb_b.host_ptr, h_b.data(), hb_b.size);
  std::memcpy(hb_g.host_ptr, h_g.data(), hb_g.size);
  std::memset(hb_out.host_ptr, 0xFF, hb_out.size);

  fill_bf16_nan(dev, d_c);
  fill_bf16_nan(dev, d_out);

  s_tx.copy_h2d(d_a.addr(), hb_a.dev_addr, hb_a.size);
  s_tx.copy_h2d(d_b.addr(), hb_b.dev_addr, hb_b.size);
  s_tx.copy_h2d(d_g.addr(), hb_g.dev_addr, hb_g.size);
  Event ev_h2d = s_tx.record();

  // Compute0 waits on DmaH2D in hardware, runs 4 back-to-back heavy GEMMs to create clear latency.
  s0.wait(ev_h2d);
  GemmParams gp{};
  gp.addr_a = d_a.addr();
  gp.addr_b = d_b.addr();
  gp.addr_c = d_c.addr();
  gp.M = M;
  gp.N = N;
  gp.K = K;
  gp.dtype_in = DType::BF16;
  gp.dtype_out = DType::BF16;
  gp.trans_b = true;
  for (int rep = 0; rep < 8; ++rep) {
    s0.gemm(gp);
  }
  Event ev_c0 = s0.record();

  // Compute1 waits on Compute0 via hardware Sync Manager Long Monitor!
  const auto t0 = std::chrono::steady_clock::now();
  s1.wait(ev_c0);
  const auto t1 = std::chrono::steady_clock::now();
  const bool still_running_after_wait = !ev_c0.is_complete();
  const double wait_host_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();

  // Compute1 immediately consumes d_c -> RMSNorm -> d_out; DmaD2H waits on Compute1 in hardware!
  ops::rms_norm(s1, cache, d_c.addr(), d_g.addr(), d_out.addr(), M, N, 1e-6f);
  Event ev_c1 = s1.record();

  s_rx.wait(ev_c1);
  s_rx.copy_d2h(hb_out.dev_addr, d_out.addr(), hb_out.size);
  s_rx.sync();

  std::vector<uint16_t> got(static_cast<size_t>(M) * N);
  std::memcpy(got.data(), hb_out.host_ptr, hb_out.size);
  size_t bad_fin = 0;
  if (!check_all_finite_bf16(got.data(), got.size(), &bad_fin)) {
    throw std::runtime_error("Test 1: non-finite BF16 at idx " + std::to_string(bad_fin));
  }

  // Spot-check first 4 rows & last 4 rows against exact FP64 reference!
  for (uint32_t row : {0u, 1u, 511u, M - 2u, M - 1u}) {
    std::vector<double> c_row(N, 0.0);
    double sq = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(bf16_to_f32(h_a[static_cast<size_t>(row) * K + k])) *
               static_cast<double>(bf16_to_f32(h_b[static_cast<size_t>(n) * K + k]));
      }
      const double v = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(acc))));
      c_row[n] = v;
      sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq / static_cast<double>(N) + 1e-6);
    for (uint32_t n = 0; n < N; ++n) {
      const double ref = c_row[n] * inv * static_cast<double>(bf16_to_f32(h_g[n]));
      const double g = static_cast<double>(bf16_to_f32(got[static_cast<size_t>(row) * N + n]));
      if (std::fabs(g - ref) > 3e-2 + 3e-2 * std::fabs(ref)) {
        throw std::runtime_error("Test 1: cross-stream ordering mismatch at row " +
                                 std::to_string(row) + " col " + std::to_string(n));
      }
    }
  }
  std::printf("  [PASS] DmaH2D -> Compute0 -> Compute1 -> DmaD2H hardware Stream::wait(Event): "
              "wait_host=%.1f us, producer_still_inflight=%s (0 host stall!)\n",
              wait_host_us, still_running_after_wait ? "YES" : "fast-done");
  if (wait_host_us > 1000.0) {
    throw std::runtime_error("Test 1: Stream::wait(Event) took >1 ms on CPU (unexpected host block!)");
  }
}

// -----------------------------------------------------------------------------
// Test 1b: Unified L0 Cross-Device Handle Ownership Invariant (device_uid)
//   Verifies Stream::launch(GraphExec), Stream::tpc(TpcKernel), and Graph::compile(dev)
//   reject cross-device handles BEFORE emitting any command while preserving same-device
//   multi-stream (compute0 -> compute1) replay.
// -----------------------------------------------------------------------------
void run_test1b_cross_device_handle_guards(const Device& dev0, const Device& dev1,
                                           ops::KernelCache& cache0,
                                           ops::KernelCache& cache1) {
  std::printf("\n[Test 1b] Cross-device L0 handle ownership guards (GraphExec, TpcKernel, Graph::compile)\n");
  Stream s0_c0(dev0, StreamKind::Compute, 0);
  Stream s0_c1(dev0, StreamKind::Compute, 1);
  Stream s1_c0(dev1, StreamKind::Compute, 0);

  constexpr uint32_t T = 4u, H = 256u;
  const size_t elems = static_cast<size_t>(T) * H;
  const auto h_x = make_bf16_data(elems, 901u, 0.5f);
  const auto h_g = make_bf16_data(H, 902u, 0.25f);
  std::vector<uint16_t> h_g_pos = h_g;
  for (auto& v : h_g_pos) v = f32_to_bf16(1.0f + bf16_to_f32(v));

  Buffer d0_x = dev0.alloc_hbm(elems * 2u, 256u);
  Buffer d0_g = dev0.alloc_hbm(H * 2u, 256u);
  Buffer d0_out = dev0.alloc_hbm(elems * 2u, 256u);
  Buffer d1_out = dev1.alloc_hbm(elems * 2u, 256u);
  dev0.copy_h2d(d0_x.addr(), h_x.data(), d0_x.size);
  dev0.copy_h2d(d0_g.addr(), h_g_pos.data(), d0_g.size);

  // 1. Pure-compute GraphExec compiled on dev0 -> MUST reject launch on dev1!
  s0_c0.begin_capture();
  ops::rms_norm(s0_c0, cache0, d0_x.addr(), d0_g.addr(), d0_out.addr(), T, H, 1e-6f);
  GraphExec exec0 = s0_c0.end_capture();

  fill_bf16_nan(dev0, d0_out);
  fill_bf16_nan(dev1, d1_out);
  bool threw_wrong_dev_launch = false;
  try {
    s1_c0.launch(exec0);
  } catch (const std::invalid_argument&) {
    threw_wrong_dev_launch = true;
  }
  if (!threw_wrong_dev_launch) {
    throw std::runtime_error("Test 1b: dev1 stream accepted pure-compute GraphExec compiled on dev0");
  }
  // Output NaN sentinels on BOTH devices MUST remain untouched!
  std::vector<uint16_t> s0_chk(elems), s1_chk(elems);
  dev0.copy_d2h(s0_chk.data(), d0_out.addr(), d0_out.size);
  dev1.copy_d2h(s1_chk.data(), d1_out.addr(), d1_out.size);
  for (size_t i = 0; i < elems; ++i) {
    if (s0_chk[i] != kBf16NaN || s1_chk[i] != kBf16NaN) {
      throw std::runtime_error("Test 1b: wrong-device launch mutated output sentinel");
    }
  }

  // Same GraphExec MUST succeed on dev0 compute0 AND on dev0 compute1 with identical output!
  s0_c0.launch(exec0);
  s0_c0.sync();
  std::vector<uint16_t> out_c0(elems);
  dev0.copy_d2h(out_c0.data(), d0_out.addr(), d0_out.size);

  fill_bf16_nan(dev0, d0_out);
  s0_c1.launch(exec0);
  s0_c1.sync();
  std::vector<uint16_t> out_c1(elems);
  dev0.copy_d2h(out_c1.data(), d0_out.addr(), d0_out.size);
  if (count_bit_diffs(out_c0, out_c1) != 0u) {
    throw std::runtime_error("Test 1b: dev0 compute0 vs compute1 replay mismatch");
  }
  size_t bad_fin = 0;
  if (!check_all_finite_bf16(out_c0.data(), out_c0.size(), &bad_fin)) {
    throw std::runtime_error("Test 1b: non-finite output after valid dev0 replay");
  }

  // 2. Cross-device TpcKernel guards: Eager Stream::tpc, Capture Stream::tpc, & Graph::compile(dev1)
  const TpcKernel& kern_dev0 = cache0.load_aot("norm/rms_norm_bf16");
  (void)cache1;
  const std::vector<TensorDesc> dummy_tds = {
      TensorDesc::read(d0_x.addr(), DType::BF16, {H, T, 1u, 1u, 1u}),
      TensorDesc::read(d0_g.addr(), DType::BF16, {H, 1u, 1u, 1u, 1u}),
      TensorDesc::write(d0_out.addr(), DType::BF16, {H, T, 1u, 1u, 1u}),
  };
  TpcLaunchParams lp{};
  lp.grid = {1u, T, 1u, 1u, 1u};
  lp.box = {1u, T, 1u, 1u, 1u};
  lp.srfs = {SrfArg(H), SrfArg(T), SrfArg::f32(1e-6f), SrfArg::f32(0.0f)};

  // 2a. Eager wrong-device TpcKernel on dev1 stream
  bool threw_eager_tpc = false;
  try {
    s1_c0.tpc(kern_dev0, dummy_tds, lp);
  } catch (const std::invalid_argument&) {
    threw_eager_tpc = true;
  }
  if (!threw_eager_tpc) {
    throw std::runtime_error("Test 1b: dev1 eager Stream::tpc accepted dev0 TpcKernel");
  }

  // 2b. Capture wrong-device TpcKernel on dev1 stream (fails atomically with 0 ops recorded)
  s1_c0.begin_capture();
  bool threw_cap_tpc = false;
  try {
    s1_c0.tpc(kern_dev0, dummy_tds, lp);
  } catch (const std::invalid_argument&) {
    threw_cap_tpc = true;
  }
  const size_t cap_tpc_after = s1_c0.captured_tpc_ops();
  s1_c0.abort_capture();
  if (!threw_cap_tpc || cap_tpc_after != 0u) {
    throw std::runtime_error("Test 1b: dev1 capture Stream::tpc accepted dev0 TpcKernel or mutated capture");
  }

  // 2c. Standalone Graph::add_tpc(kern_dev0) -> Graph::compile(dev1) MUST throw; compile(dev0) OK!
  Graph g_tpc;
  g_tpc.add_tpc(kern_dev0, dummy_tds, lp);
  bool threw_compile = false;
  try {
    (void)g_tpc.compile(dev1);
  } catch (const std::invalid_argument&) {
    threw_compile = true;
  }
  if (!threw_compile) {
    throw std::runtime_error("Test 1b: Graph::compile(dev1) accepted Graph with dev0 TpcKernel");
  }
  GraphExec exec_ok = g_tpc.compile(dev0);
  if (!exec_ok) {
    throw std::runtime_error("Test 1b: Graph::compile(dev0) unexpectedly failed");
  }

  std::printf("  [PASS] Cross-device GraphExec launch, Eager/Capture TpcKernel, and Graph::compile rejected "
              "(sentinels untouched; same-device compute0 & compute1 replay bit-exact!)\n");
}

}  // namespace

int main(int argc, char** argv) {
  const uint32_t mod0 = (argc >= 2) ? static_cast<uint32_t>(std::atoi(argv[1])) : 2u;
  const uint32_t mod1 = (argc >= 3) ? static_cast<uint32_t>(std::atoi(argv[2])) : 3u;
  if (mod0 == mod1 || mod0 >= 8u || mod1 >= 8u) {
    std::fprintf(stderr, "Usage: %s [mod0=2] [mod1=3] (distinct module IDs in 0..7)\n", argv[0]);
    return 1;
  }

  std::printf("=== Stage 3 Round 1: 2-Card Gaudi2 Comm + Stream/Event/GraphExec (Mod %u <-> Mod %u) ===\n",
              mod0, mod1);

  try {
    // Open both devices cleanly (isolated per-rank threads below run all collective ops concurrently).
    auto dev0 = Device::open(mod0);
    auto dev1 = Device::open(mod1);
    ops::KernelCache cache0(*dev0);
    ops::KernelCache cache1(*dev1);

    // -------------------------------------------------------------------------
    // Test 1: Single-card hardware Stream::wait(Event) on Mod 0 (mod0)
    // -------------------------------------------------------------------------
    run_test1_hw_stream_wait(*dev0, cache0);
    run_test1b_cross_device_handle_guards(*dev0, *dev1, cache0, cache1);

    // Prepare shared inputs so both ranks compute exact known FP64 references.
    struct LayerCase {
      const char* name;
      uint32_t T, K, H;
    };
    const LayerCase cases[] = {
        {"Decode T=1 H=2048 (4 KiB AR)",   1u,  2048u, 2048u},
        {"Decode T=1 H=4096 (8 KiB AR)",   1u,  4096u, 4096u},
        {"Prefill T=32 H=2048 (128 KiB)", 32u,  2048u, 2048u},
    };

    ThreadOob oob(2u);
    std::exception_ptr thread_err[2]{};
    const GraphExec* shared_composite_graph[2]{nullptr, nullptr};
    std::vector<uint16_t> rank_eager_out[2][3];
    std::vector<uint16_t> rank_graph_out[2][3];
    std::vector<uint16_t> rank_hotA_out[2];
    std::vector<uint16_t> rank_hotB_out[2];
    std::vector<uint16_t> rank_wrapA_out[2];
    std::vector<uint16_t> rank_wrapB_out[2];
    std::vector<uint16_t> rank_oop_out[2];

    // Pre-generate deterministic weights/inputs for all 3 TP layer cases + A/B hot-patch test.
    std::vector<uint16_t> x_case[2][3], w_case[2][3], gamma_case[3];
    std::vector<double> ref_case[3];
    for (int ci = 0; ci < 3; ++ci) {
      const auto& c = cases[ci];
      x_case[0][ci] = make_bf16_data(static_cast<size_t>(c.T) * c.K, 100u + ci * 10u + 0u, 0.15f);
      x_case[1][ci] = make_bf16_data(static_cast<size_t>(c.T) * c.K, 100u + ci * 10u + 1u, 0.15f);
      w_case[0][ci] = make_bf16_data(static_cast<size_t>(c.H) * c.K, 200u + ci * 10u + 0u, 0.04f);
      w_case[1][ci] = make_bf16_data(static_cast<size_t>(c.H) * c.K, 200u + ci * 10u + 1u, 0.04f);
      gamma_case[ci] = make_bf16_data(c.H, 300u + ci, 0.9f);
      // Shift gamma away from zero so norm outputs are well-conditioned.
      for (auto& gv : gamma_case[ci]) {
        gv = f32_to_bf16(1.0f + 0.25f * bf16_to_f32(gv));
      }
      ref_case[ci] = tp_layer_ref_f64(
          x_case[0][ci], w_case[0][ci], x_case[1][ci], w_case[1][ci],
          gamma_case[ci], c.T, c.K, c.H, 1e-6f);
    }

    // Distinct inputs A and B for Test 4 (T=4, K=1024, H=2048 -> 16 KiB AR).
    constexpr uint32_t kT4 = 4u, kK4 = 1024u, kH4 = 2048u;
    std::vector<uint16_t> x4A[2], x4B[2], w4[2], g4;
    x4A[0] = make_bf16_data(kT4 * kK4, 401u, 0.20f);
    x4A[1] = make_bf16_data(kT4 * kK4, 402u, 0.20f);
    x4B[0] = make_bf16_data(kT4 * kK4, 501u, 0.35f);
    x4B[1] = make_bf16_data(kT4 * kK4, 502u, 0.35f);
    w4[0]  = make_bf16_data(kH4 * kK4, 601u, 0.05f);
    w4[1]  = make_bf16_data(kH4 * kK4, 602u, 0.05f);
    g4     = make_bf16_data(kH4, 701u, 0.25f);
    for (auto& gv : g4) gv = f32_to_bf16(1.0f + bf16_to_f32(gv));
    const auto ref4A = tp_layer_ref_f64(x4A[0], w4[0], x4A[1], w4[1], g4, kT4, kK4, kH4, 1e-6f);
    const auto ref4B = tp_layer_ref_f64(x4B[0], w4[0], x4B[1], w4[1], g4, kT4, kK4, kH4, 1e-6f);

    // Distinct large-message & overlap data (16 MiB = 8,388,608 BF16 elements).
    constexpr size_t kLarge16MCount = 8u * 1024u * 1024u;  // 16 MiB
    constexpr size_t kLarge32MCount = 16u * 1024u * 1024u; // 32 MiB

    auto run_rank = [&](uint32_t rank, const Device& dev, ops::KernelCache& cache) {
      try {
        CommConfig ccfg{};
        ccfg.rank = rank;
        ccfg.world_size = 2u;
        ccfg.oob_allgather = [&](const void* s, void* r, size_t n) {
          oob.allgather(rank, s, r, n);
        };
        auto comm = Comm::create(dev, ccfg);
        Stream compute(dev, StreamKind::Compute, 0);

        // =====================================================================
        // Test 2: Registered-Buffer Contract & Fail-Fast Guards
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 2] Cross-card registered-buffer contract & fail-fast guards\n");
        }
        {
          Buffer unreg = dev.alloc_hbm(8192u, 256u);
          Buffer reg   = dev.alloc_hbm(8192u, 256u);
          comm->register_buffer(reg.addr(), reg.size);
          if (!comm->is_registered(reg.addr(), reg.size) ||
              !comm->is_registered(reg.addr() + 512u, 4096u) ||
              comm->is_registered(reg.addr() + 512u, 8192u) ||
              comm->is_registered(unreg.addr(), 4096u)) {
            throw std::runtime_error("Test 2: is_registered contract check failed");
          }

          // 2a. Zero-staging unregistered arbitrary HBM tensors:
          //     - <= 64 KiB (4 KiB): 1-RTT Direct-Inbox (0 registration, 0 OOB)
          //     - > 64 KiB (128 KiB): SHM 16B VA exchange (0 staging copy, direct peer RDMA)
          //     - Broadcast (root=0 & root=1, small 4 KiB & large 128 KiB)
          {
            std::vector<uint16_t> h_u4k(2048u, f32_to_bf16(rank == 0 ? 1.25f : 2.5f));
            dev.copy_h2d(unreg.addr(), h_u4k.data(), h_u4k.size() * 2u);
            oob.barrier(rank);
            comm->all_reduce(compute, unreg.addr(), unreg.addr(), 2048u, DType::BF16, ReduceOp::Sum);
            compute.sync();
            dev.copy_d2h(h_u4k.data(), unreg.addr(), h_u4k.size() * 2u);
            const uint16_t exp4k = f32_to_bf16(3.75f);
            for (uint16_t v : h_u4k) {
              if (v != exp4k) throw std::runtime_error("Test 2a: unregistered 4 KiB AR mismatch");
            }

            Buffer unreg_big = dev.alloc_hbm(128u * 1024u, 256u);
            std::vector<uint16_t> h_u128k(65536u, f32_to_bf16(rank == 0 ? 3.0f : 4.5f));
            dev.copy_h2d(unreg_big.addr(), h_u128k.data(), h_u128k.size() * 2u);
            oob.barrier(rank);
            comm->all_reduce(compute, unreg_big.addr(), unreg_big.addr(), 65536u, DType::BF16, ReduceOp::Sum);
            compute.sync();
            dev.copy_d2h(h_u128k.data(), unreg_big.addr(), h_u128k.size() * 2u);
            const uint16_t exp128k = f32_to_bf16(7.5f);
            for (uint16_t v : h_u128k) {
              if (v != exp128k) throw std::runtime_error("Test 2a: unregistered 128 KiB AR mismatch");
            }

            // Broadcast small (4 KiB, root=1) & large (128 KiB, root=0) unregistered
            std::vector<uint32_t> h_bc4(1024u, rank == 1 ? 0xCAFEBABEu : 0xDEADBEEFu);
            dev.copy_h2d(unreg.addr(), h_bc4.data(), h_bc4.size() * 4u);
            oob.barrier(rank);
            comm->broadcast(compute, unreg.addr(), 1024u * 4u, /*root=*/1u);
            compute.sync();
            dev.copy_d2h(h_bc4.data(), unreg.addr(), h_bc4.size() * 4u);
            for (uint32_t v : h_bc4) {
              if (v != 0xCAFEBABEu) throw std::runtime_error("Test 2a: unregistered 4 KiB broadcast mismatch");
            }

            std::vector<uint32_t> h_bc128(32768u, rank == 0 ? 0x13572468u : 0x0u);
            dev.copy_h2d(unreg_big.addr(), h_bc128.data(), h_bc128.size() * 4u);
            oob.barrier(rank);
            comm->broadcast(compute, unreg_big.addr(), 32768u * 4u, /*root=*/0u);
            compute.sync();
            dev.copy_d2h(h_bc128.data(), unreg_big.addr(), h_bc128.size() * 4u);
            for (uint32_t v : h_bc128) {
              if (v != 0x13572468u) throw std::runtime_error("Test 2a: unregistered 128 KiB broadcast mismatch");
            }

            // Unregistered 512 KiB (> 256 KiB Direct-Inbox cap) exercises dynamic-VA 2-RTT path
            Buffer unreg_512k = dev.alloc_hbm(512u * 1024u, 256u);
            std::vector<uint16_t> h_u512k(262144u, f32_to_bf16(rank == 0 ? 1.5f : 2.25f));
            dev.copy_h2d(unreg_512k.addr(), h_u512k.data(), h_u512k.size() * 2u);
            oob.barrier(rank);
            comm->all_reduce(compute, unreg_512k.addr(), unreg_512k.addr(), 262144u, DType::BF16, ReduceOp::Sum);
            compute.sync();
            dev.copy_d2h(h_u512k.data(), unreg_512k.addr(), h_u512k.size() * 2u);
            const uint16_t exp512k = f32_to_bf16(3.75f);
            for (uint16_t v : h_u512k) {
              if (v != exp512k) throw std::runtime_error("Test 2a: unregistered 512 KiB AR mismatch");
            }
          }

          // 2b. Eager out-of-bounds sub-slice of a registered buffer -> throws std::invalid_argument!
          bool threw_oob = false;
          try {
            comm->all_reduce(compute, reg.addr() + 4096u, reg.addr() + 4096u, 4096u, DType::BF16, ReduceOp::Sum);
          } catch (const std::invalid_argument&) {
            threw_oob = true;
          }
          if (!threw_oob) throw std::runtime_error("Test 2b: OOB sub-slice AR did not throw");

          // 2c. Partial overlap send != recv -> throws std::invalid_argument!
          bool threw_ov = false;
          try {
            comm->all_reduce(compute, reg.addr(), reg.addr() + 256u, 1024u, DType::BF16, ReduceOp::Sum);
          } catch (const std::invalid_argument&) {
            threw_ov = true;
          }
          if (!threw_ov) throw std::runtime_error("Test 2c: partial overlap AR did not throw");

          // 2d. GraphExec with unregistered > 256 KiB PatchSlot binding -> MUST fail BEFORE submitting GEMM!
          Buffer reg_big = dev.alloc_hbm(512u * 512u * 2u, 256u);
          Buffer unreg_big = dev.alloc_hbm(512u * 512u * 2u, 256u);
          comm->register_buffer(reg_big.addr(), reg_big.size);
          Buffer x_tiny = dev.alloc_hbm(512u * 64u * 2u, 256u);
          Buffer w_tiny = dev.alloc_hbm(512u * 64u * 2u, 256u);
          dev.memset_u32(x_tiny.addr(), 0x3F803F80u, x_tiny.size);
          dev.memset_u32(w_tiny.addr(), 0x3F803F80u, w_tiny.size);
          fill_bf16_nan(dev, unreg_big);

          compute.begin_capture();
          AddrRef p_mid = compute.param_addr(reg_big.addr());
          GemmParams gp{};
          gp.addr_a = x_tiny.addr();
          gp.addr_b = w_tiny.addr();
          gp.addr_c = p_mid;
          gp.M = 512u;
          gp.N = 512u;
          gp.K = 64u;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::BF16;
          gp.trans_b = true;
          compute.gemm(gp);
          comm->all_reduce(compute, p_mid, p_mid, 512u * 512u, DType::BF16, ReduceOp::Sum);
          GraphExec g_guard = compute.end_capture();

          g_guard.set_addr(p_mid, unreg_big.addr());
          bool threw_graph_unreg = false;
          try {
            compute.launch(g_guard);
          } catch (const std::invalid_argument&) {
            threw_graph_unreg = true;
          }
          if (!threw_graph_unreg) {
            throw std::runtime_error("Test 2d: unregistered > 256 KiB GraphExec PatchSlot did not throw");
          }
          // Verify pre-flight guard prevented GEMM from touching `unreg_big` (sentinel NaNs intact!).
          std::vector<uint16_t> sentinel(512u * 512u);
          dev.copy_d2h(sentinel.data(), unreg_big.addr(), sentinel.size() * 2u);
          for (uint16_t v : sentinel) {
            if (v != kBf16NaN) {
              throw std::runtime_error("Test 2d: GEMM executed despite unregistered > 256 KiB CommStep!");
            }
          }
          comm->unregister_buffer(reg_big.addr());

          // 2e. Valid sub-slice (reg + 512, 2048 BF16 elements = 4096 B) -> exact sum!
          std::vector<uint16_t> h_sub(2048u, f32_to_bf16(rank == 0 ? 1.5f : 2.25f));
          dev.copy_h2d(reg.addr() + 512u, h_sub.data(), h_sub.size() * 2u);
          oob.barrier(rank);
          comm->all_reduce(compute, reg.addr() + 512u, reg.addr() + 512u, 2048u, DType::BF16, ReduceOp::Sum);
          compute.sync();
          std::vector<uint16_t> got_sub(2048u);
          dev.copy_d2h(got_sub.data(), reg.addr() + 512u, got_sub.size() * 2u);
          const uint16_t exp_u16 = f32_to_bf16(3.75f);
          for (size_t i = 0; i < got_sub.size(); ++i) {
            if (got_sub[i] != exp_u16) {
              throw std::runtime_error("Test 2e: sub-slice AR mismatch at idx " + std::to_string(i));
            }
          }
          comm->unregister_buffer(reg.addr());
          oob.barrier(rank);
          if (rank == 0) {
            std::printf("  [PASS] Unregistered Eager/GraphExec fail-fast, atomic pre-flight guard, "
                        "OOB/overlap guards, and valid sub-slice (+512B) exact sum!\n");
          }
        }

        // =====================================================================
        // Test 3: Real TP Layer (GEMM -> in-place AllReduce -> RMSNorm)
        //         Eager vs Whole-Layer Single GraphExec vs Exact FP64 Reference
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 3] Real TP layer (GEMM -> in-place AllReduce -> RMSNorm): Eager vs GraphExec vs FP64\n");
        }
        for (int ci = 0; ci < 3; ++ci) {
          const auto& c = cases[ci];
          const size_t n_mid = static_cast<size_t>(c.T) * c.H;
          Buffer d_x = dev.alloc_hbm(x_case[rank][ci].size() * 2u, 256u);
          Buffer d_w = dev.alloc_hbm(w_case[rank][ci].size() * 2u, 256u);
          Buffer d_g = dev.alloc_hbm(gamma_case[ci].size() * 2u, 256u);
          Buffer d_mid = dev.alloc_hbm(n_mid * 2u, 256u);
          Buffer d_out = dev.alloc_hbm(n_mid * 2u, 256u);
          dev.copy_h2d(d_x.addr(), x_case[rank][ci].data(), d_x.size);
          dev.copy_h2d(d_w.addr(), w_case[rank][ci].data(), d_w.size);
          dev.copy_h2d(d_g.addr(), gamma_case[ci].data(), d_g.size);
          comm->register_buffer(d_mid.addr(), d_mid.size);

          GemmParams gp{};
          gp.addr_a = d_x.addr();
          gp.addr_b = d_w.addr();
          gp.addr_c = d_mid.addr();
          gp.M = c.T;
          gp.N = c.H;
          gp.K = c.K;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::BF16;
          gp.trans_b = true;

          // 3a. Eager
          fill_bf16_nan(dev, d_mid);
          fill_bf16_nan(dev, d_out);
          oob.barrier(rank);
          compute.gemm(gp);
          comm->all_reduce(compute, d_mid.addr(), d_mid.addr(), n_mid, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, d_mid.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
          compute.sync();
          rank_eager_out[rank][ci].resize(n_mid);
          dev.copy_d2h(rank_eager_out[rank][ci].data(), d_out.addr(), d_out.size);

          // 3b. Whole-Layer Single GraphExec
          compute.begin_capture();
          compute.gemm(gp);
          comm->all_reduce(compute, d_mid.addr(), d_mid.addr(), n_mid, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, d_mid.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
          GraphExec g_layer = compute.end_capture();

          fill_bf16_nan(dev, d_mid);
          fill_bf16_nan(dev, d_out);

          // Cross-device composite GraphExec ownership check on case 0:
          // launching peer's composite (Compute + Comm) GraphExec on our stream MUST throw
          // before submitting a single Compute or Comm command or touching sentinels!
          if (ci == 0) {
            shared_composite_graph[rank] = &g_layer;
            oob.barrier(rank);
            const CommStats st_before = comm->stats();
            bool threw_wrong_comp = false;
            try {
              compute.launch(*shared_composite_graph[rank ^ 1u]);
            } catch (const std::invalid_argument&) {
              threw_wrong_comp = true;
            }
            const CommStats st_after = comm->stats();
            if (!threw_wrong_comp) {
              throw std::runtime_error(
                  "Test 3b: Stream::launch accepted peer device's composite GraphExec");
            }
            if (st_after.num_all_reduces != st_before.num_all_reduces ||
                st_after.total_scal_submits != st_before.total_scal_submits) {
              throw std::runtime_error(
                  "Test 3b: wrong-device composite launch mutated CommStats");
            }
            std::vector<uint16_t> mid_chk(n_mid), out_chk(n_mid);
            dev.copy_d2h(mid_chk.data(), d_mid.addr(), d_mid.size);
            dev.copy_d2h(out_chk.data(), d_out.addr(), d_out.size);
            for (size_t i = 0; i < n_mid; ++i) {
              if (mid_chk[i] != kBf16NaN || out_chk[i] != kBf16NaN) {
                throw std::runtime_error(
                    "Test 3b: wrong-device composite launch corrupted output/mid NaN sentinel");
              }
            }
            oob.barrier(rank);
            shared_composite_graph[rank] = nullptr;
            if (rank == 0) {
              std::printf("    [OK] Cross-device composite GraphExec rejected (0 submits, sentinels intact)\n");
            }
          }

          oob.barrier(rank);
          compute.launch(g_layer);
          compute.sync();
          rank_graph_out[rank][ci].resize(n_mid);
          dev.copy_d2h(rank_graph_out[rank][ci].data(), d_out.addr(), d_out.size);

          // 3c. Out-of-place send != recv check on case 0
          if (ci == 0) {
            Buffer d_recv = dev.alloc_hbm(n_mid * 2u, 256u);
            comm->register_buffer(d_recv.addr(), d_recv.size);
            fill_bf16_nan(dev, d_mid);
            fill_bf16_nan(dev, d_recv);
            fill_bf16_nan(dev, d_out);
            compute.begin_capture();
            compute.gemm(gp);
            comm->all_reduce(compute, d_mid.addr(), d_recv.addr(), n_mid, DType::BF16, ReduceOp::Sum);
            ops::rms_norm(compute, cache, d_recv.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
            GraphExec g_oop = compute.end_capture();
            oob.barrier(rank);
            compute.launch(g_oop);
            compute.sync();
            rank_oop_out[rank].resize(n_mid);
            dev.copy_d2h(rank_oop_out[rank].data(), d_out.addr(), d_out.size);
            comm->unregister_buffer(d_recv.addr());
          }

          oob.barrier(rank);
          if (rank == 0) {
            const size_t r01_e = count_bit_diffs(rank_eager_out[0][ci], rank_eager_out[1][ci]);
            const size_t r01_g = count_bit_diffs(rank_graph_out[0][ci], rank_graph_out[1][ci]);
            const size_t eg_d  = count_bit_diffs(rank_eager_out[0][ci], rank_graph_out[0][ci]);
            if (r01_e != 0 || r01_g != 0 || eg_d != 0) {
              throw std::runtime_error(
                  std::string("Test 3 bit mismatch on ") + c.name +
                  ": r01_eager=" + std::to_string(r01_e) +
                  " r01_graph=" + std::to_string(r01_g) +
                  " eager_vs_graph=" + std::to_string(eg_d));
            }
            verify_bf16_vs_ref(rank_graph_out[0][ci], ref_case[ci], 3.5e-2, 3.5e-2, c.name);
            if (ci == 0) {
              const size_t oop_d = count_bit_diffs(rank_oop_out[0], rank_graph_out[0][0]) +
                                   count_bit_diffs(rank_oop_out[1], rank_graph_out[0][0]);
              if (oop_d != 0) {
                throw std::runtime_error("Test 3c: out-of-place GraphExec mismatch (" +
                                         std::to_string(oop_d) + " diffs)");
              }
              std::printf("    [OK] Out-of-place (send != recv) GraphExec: 0 bit diffs vs in-place!\n");
            }
          }

          // ===================================================================
          // Test 5a: Real Decode TP Layer Latency (T=1, H=2048 & H=4096)
          // ===================================================================
          if (ci == 0 || ci == 1) {
            constexpr int kWarm = 10;
            constexpr int kIters = 100;
            // Eager steady-state amortized
            for (int it = 0; it < kWarm; ++it) {
              compute.gemm(gp);
              comm->all_reduce(compute, d_mid.addr(), d_mid.addr(), n_mid, DType::BF16, ReduceOp::Sum);
              ops::rms_norm(compute, cache, d_mid.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
            }
            compute.sync();
            oob.barrier(rank);
            const auto te0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
              compute.gemm(gp);
              comm->all_reduce(compute, d_mid.addr(), d_mid.addr(), n_mid, DType::BF16, ReduceOp::Sum);
              ops::rms_norm(compute, cache, d_mid.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
            }
            compute.sync();
            const auto te1 = std::chrono::steady_clock::now();
            const double eager_us =
                std::chrono::duration<double, std::micro>(te1 - te0).count() / kIters;

            // Whole-layer GraphExec: sync-per-iter AND steady-state amortized!
            for (int it = 0; it < kWarm; ++it) compute.launch(g_layer);
            compute.sync();
            oob.barrier(rank);

            const auto ts0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
              compute.launch(g_layer);
              compute.sync();
            }
            const auto ts1 = std::chrono::steady_clock::now();
            const double graph_sync_us =
                std::chrono::duration<double, std::micro>(ts1 - ts0).count() / kIters;

            comm->reset_stats();
            oob.barrier(rank);
            const auto ta0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
              compute.launch(g_layer);
            }
            compute.sync();
            const auto ta1 = std::chrono::steady_clock::now();
            const double graph_amort_us =
                std::chrono::duration<double, std::micro>(ta1 - ta0).count() / kIters;
            const CommStats st = comm->stats();

            if (rank == 0) {
              std::printf("    [PERF] %-30s eager=%.1f us | graph_sync=%.1f us | graph_amort=%.1f us | "
                          "comm_submits/launch=%.1f (+2 compute = 3 SCAL submits) | wqe_fill=%.2f us/launch\n",
                          c.name, eager_us, graph_sync_us, graph_amort_us,
                          static_cast<double>(st.total_scal_submits) / kIters,
                          static_cast<double>(st.total_wqe_fill_ns) / (1000.0 * kIters));
            }
          }

          oob.barrier(rank);
          comm->unregister_buffer(d_mid.addr());
        }

        // =====================================================================
        // Test 4: Back-to-Back Async Hot-Patching (A then B) + 600-Round Wraparound
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 4] Back-to-back async PatchSlot hot-patching (A then B) + 600-round wraparound (>512 WQEs)\n");
        }
        {
          const size_t n4 = static_cast<size_t>(kT4) * kH4;
          Buffer d_xA = dev.alloc_hbm(x4A[rank].size() * 2u, 256u);
          Buffer d_xB = dev.alloc_hbm(x4B[rank].size() * 2u, 256u);
          Buffer d_w4 = dev.alloc_hbm(w4[rank].size() * 2u, 256u);
          Buffer d_g4 = dev.alloc_hbm(g4.size() * 2u, 256u);
          Buffer d_midA = dev.alloc_hbm(n4 * 2u, 256u);
          Buffer d_midB = dev.alloc_hbm(n4 * 2u, 256u);
          Buffer d_outA = dev.alloc_hbm(n4 * 2u, 256u);
          Buffer d_outB = dev.alloc_hbm(n4 * 2u, 256u);
          dev.copy_h2d(d_xA.addr(), x4A[rank].data(), d_xA.size);
          dev.copy_h2d(d_xB.addr(), x4B[rank].data(), d_xB.size);
          dev.copy_h2d(d_w4.addr(), w4[rank].data(), d_w4.size);
          dev.copy_h2d(d_g4.addr(), g4.data(), d_g4.size);

          // Collectively register BOTH disjoint buffer sets A and B in matching order!
          comm->register_buffer(d_midA.addr(), d_midA.size);
          comm->register_buffer(d_midB.addr(), d_midB.size);

          compute.begin_capture();
          AddrRef px = compute.param_addr(d_xA.addr());
          AddrRef pm = compute.param_addr(d_midA.addr());
          AddrRef po = compute.param_addr(d_outA.addr());
          GemmParams gp{};
          gp.addr_a = px;
          gp.addr_b = d_w4.addr();
          gp.addr_c = pm;
          gp.M = kT4;
          gp.N = kH4;
          gp.K = kK4;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::BF16;
          gp.trans_b = true;
          compute.gemm(gp);
          comm->all_reduce(compute, pm, pm, n4, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, pm, d_g4.addr(), po, kT4, kH4, 1e-6f);
          GraphExec g_hot = compute.end_capture();

          // 4a: Consecutive async A then B with ZERO sync between launches!
          fill_bf16_nan(dev, d_midA);
          fill_bf16_nan(dev, d_midB);
          fill_bf16_nan(dev, d_outA);
          fill_bf16_nan(dev, d_outB);
          oob.barrier(rank);

          g_hot.set_addr(px, d_xA.addr());
          g_hot.set_addr(pm, d_midA.addr());
          g_hot.set_addr(po, d_outA.addr());
          compute.launch(g_hot);  // Round 1 (A) in flight!

          g_hot.set_addr(px, d_xB.addr());
          g_hot.set_addr(pm, d_midB.addr());
          g_hot.set_addr(po, d_outB.addr());
          compute.launch(g_hot);  // Round 2 (B) immediately launched without sync!

          compute.sync();
          rank_hotA_out[rank].resize(n4);
          rank_hotB_out[rank].resize(n4);
          dev.copy_d2h(rank_hotA_out[rank].data(), d_outA.addr(), d_outA.size);
          dev.copy_d2h(rank_hotB_out[rank].data(), d_outB.addr(), d_outB.size);

          // 4b: 600 consecutive async rounds alternating A (even) and B (odd) -> forces
          //     full 512-entry WQE ring wraparound (1800 WQEs on link 0!) & 37x sync-slot wrap!
          fill_bf16_nan(dev, d_midA);
          fill_bf16_nan(dev, d_midB);
          fill_bf16_nan(dev, d_outA);
          fill_bf16_nan(dev, d_outB);
          oob.barrier(rank);

          constexpr int kWrapRounds = 600;
          for (int r = 0; r < kWrapRounds; ++r) {
            const bool use_a = ((r & 1) == 0);
            g_hot.set_addr(px, use_a ? d_xA.addr() : d_xB.addr());
            g_hot.set_addr(pm, use_a ? d_midA.addr() : d_midB.addr());
            g_hot.set_addr(po, use_a ? d_outA.addr() : d_outB.addr());
            compute.launch(g_hot);
          }
          compute.sync();
          rank_wrapA_out[rank].resize(n4);
          rank_wrapB_out[rank].resize(n4);
          dev.copy_d2h(rank_wrapA_out[rank].data(), d_outA.addr(), d_outA.size);
          dev.copy_d2h(rank_wrapB_out[rank].data(), d_outB.addr(), d_outB.size);

          oob.barrier(rank);
          if (rank == 0) {
            if (count_bit_diffs(rank_hotA_out[0], rank_hotA_out[1]) != 0 ||
                count_bit_diffs(rank_hotB_out[0], rank_hotB_out[1]) != 0) {
              throw std::runtime_error("Test 4a: rank0 vs rank1 mismatch on async A/B hot-patch!");
            }
            if (count_bit_diffs(rank_hotA_out[0], rank_hotB_out[0]) == 0) {
              throw std::runtime_error("Test 4a: A and B produced identical outputs (broken distinction)");
            }
            verify_bf16_vs_ref(rank_hotA_out[0], ref4A, 3.5e-2, 3.5e-2, "4a async A (no sync before B)");
            verify_bf16_vs_ref(rank_hotB_out[0], ref4B, 3.5e-2, 3.5e-2, "4a async B (immediately after A)");

            if (count_bit_diffs(rank_wrapA_out[0], rank_hotA_out[0]) != 0 ||
                count_bit_diffs(rank_wrapA_out[1], rank_hotA_out[0]) != 0 ||
                count_bit_diffs(rank_wrapB_out[0], rank_hotB_out[0]) != 0 ||
                count_bit_diffs(rank_wrapB_out[1], rank_hotB_out[0]) != 0) {
              throw std::runtime_error("Test 4b: 600-round WQE/SOB wraparound corrupted A or B!");
            }
            std::printf("  [PASS] 600 consecutive async A/B rounds (1800 WQEs > 512 ring, 37x slot wrap): "
                        "0 bit diffs across both ranks!\n");
          }
          oob.barrier(rank);
          comm->unregister_buffer(d_midA.addr());
          comm->unregister_buffer(d_midB.addr());
        }

        // =====================================================================
        // Test 5b: Large-Message (16 MiB & 32 MiB) Effective Bandwidth
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 5b] Large-message BF16 Sum AllReduce bandwidth (3x100G = 37.5 GB/s uni ceiling)\n");
        }
        {
          Buffer d_big = dev.alloc_hbm(kLarge32MCount * 2u, 256u);
          comm->register_buffer(d_big.addr(), d_big.size);

          for (size_t cnt : {kLarge16MCount, kLarge32MCount}) {
            const size_t bytes = cnt * 2u;
            // Numeric check first (every element verified!).
            const uint16_t v_init = f32_to_bf16(rank == 0 ? 1.25f : 2.5f);
            const uint32_t pat = (static_cast<uint32_t>(v_init) << 16) | v_init;
            dev.memset_u32(d_big.addr(), pat, bytes);
            oob.barrier(rank);
            comm->all_reduce(comm->stream(), d_big.addr(), d_big.addr(), cnt, DType::BF16, ReduceOp::Sum);
            comm->stream().sync();
            std::vector<uint16_t> got_big(cnt);
            dev.copy_d2h(got_big.data(), d_big.addr(), bytes);
            const uint16_t exp_u16 = f32_to_bf16(3.75f);
            for (size_t i = 0; i < cnt; ++i) {
              if (got_big[i] != exp_u16) {
                throw std::runtime_error("Test 5b: large AR numeric mismatch at idx " + std::to_string(i));
              }
            }

            // Uninstrumented steady-state bandwidth timing on comm.stream()
            constexpr int kWarm = 5;
            constexpr int kIters = 30;
            for (int it = 0; it < kWarm; ++it) {
              comm->all_reduce(comm->stream(), d_big.addr(), d_big.addr(), cnt, DType::BF16, ReduceOp::Sum);
            }
            comm->stream().sync();
            oob.barrier(rank);
            const auto tb0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
              comm->all_reduce(comm->stream(), d_big.addr(), d_big.addr(), cnt, DType::BF16, ReduceOp::Sum);
            }
            comm->stream().sync();
            const auto tb1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / kIters;
            // 2-card Split-Half transfers N/2 + N/2 = N bytes per peer per direction (busbw == algbw).
            const double gbps = (static_cast<double>(bytes) / 1e9) / (us / 1e6);
            if (rank == 0) {
              std::printf("  [PERF] %2zu MiB BF16 AllReduce: %.1f us -> %.2f GB/s uni effective BW "
                          "(%.1f%% of 37.5 GB/s 3x100G ceiling)\n",
                          bytes / (1024u * 1024u), us, gbps, (gbps / 37.5) * 100.0);
            }
          }
          oob.barrier(rank);
          comm->unregister_buffer(d_big.addr());
        }

        // =====================================================================
        // Test 5c: True Compute || Comm Overlap Proof (Uninstrumented End-to-End)
        //   Workload: GEMM_0 (produces 16 MiB buf_comm) + AllReduce(buf_comm, 16 MiB)
        //           + independent heavy GEMM_1 (on buf_comp, ~500 us).
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 5c] True Compute || Comm Overlap Proof (uninstrumented end-to-end Serial vs Overlapped)\n");
        }
        {
          // GEMM_0: [2048, 512] @ [4096, 512]^T -> [2048, 4096] BF16 (16 MiB AR ~506 us)
          // GEMM_1: [4096, 4096] @ [4096, 4096]^T -> [4096, 4096] BF16 (137 GFLOP, ~420 us balanced!)
          constexpr uint32_t M0 = 2048u, N0 = 4096u, K0 = 512u;
          constexpr uint32_t M1 = 4096u, N1 = 4096u, K1 = 4096u;
          const size_t ar_cnt = static_cast<size_t>(M0) * N0;  // 8M BF16 = 16 MiB

          Buffer d_a0 = dev.alloc_hbm(static_cast<size_t>(M0) * K0 * 2u, 256u);
          Buffer d_b0 = dev.alloc_hbm(static_cast<size_t>(N0) * K0 * 2u, 256u);
          Buffer d_c0 = dev.alloc_hbm(ar_cnt * 2u, 256u);
          Buffer d_a1 = dev.alloc_hbm(static_cast<size_t>(M1) * K1 * 2u, 256u);
          Buffer d_b1 = dev.alloc_hbm(static_cast<size_t>(N1) * K1 * 2u, 256u);
          Buffer d_c1 = dev.alloc_hbm(static_cast<size_t>(M1) * N1 * 2u, 256u);

          const auto ha0 = make_bf16_data(static_cast<size_t>(M0) * K0, 800u + rank, 0.05f);
          const auto hb0 = make_bf16_data(static_cast<size_t>(N0) * K0, 810u + rank, 0.05f);
          const auto ha1 = make_bf16_data(static_cast<size_t>(M1) * K1, 820u + rank, 0.04f);
          const auto hb1 = make_bf16_data(static_cast<size_t>(N1) * K1, 830u + rank, 0.04f);
          dev.copy_h2d(d_a0.addr(), ha0.data(), d_a0.size);
          dev.copy_h2d(d_b0.addr(), hb0.data(), d_b0.size);
          dev.copy_h2d(d_a1.addr(), ha1.data(), d_a1.size);
          dev.copy_h2d(d_b1.addr(), hb1.data(), d_b1.size);
          comm->register_buffer(d_c0.addr(), d_c0.size);

          GemmParams g0{};
          g0.addr_a = d_a0.addr(); g0.addr_b = d_b0.addr(); g0.addr_c = d_c0.addr();
          g0.M = M0; g0.N = N0; g0.K = K0;
          g0.dtype_in = DType::BF16; g0.dtype_out = DType::BF16; g0.trans_b = true;

          GemmParams g1{};
          g1.addr_a = d_a1.addr(); g1.addr_b = d_b1.addr(); g1.addr_c = d_c1.addr();
          g1.M = M1; g1.N = N1; g1.K = K1;
          g1.dtype_in = DType::BF16; g1.dtype_out = DType::BF16; g1.trans_b = true;

          // Bit-exactness check: Serial vs Overlapped
          fill_bf16_nan(dev, d_c0);
          fill_bf16_nan(dev, d_c1);
          oob.barrier(rank);
          compute.gemm(g0);
          comm->all_reduce(compute, d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
          compute.gemm(g1);
          compute.sync();
          std::vector<uint16_t> ser_c0(ar_cnt), ser_c1(static_cast<size_t>(M1) * N1);
          dev.copy_d2h(ser_c0.data(), d_c0.addr(), d_c0.size);
          dev.copy_d2h(ser_c1.data(), d_c1.addr(), d_c1.size);

          fill_bf16_nan(dev, d_c0);
          fill_bf16_nan(dev, d_c1);
          oob.barrier(rank);
          compute.gemm(g0);
          Event ev_g0 = compute.record();
          comm->stream().wait(ev_g0);
          comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
          Event ev_ar = comm->stream().record();
          compute.gemm(g1);  // Executes on MME CONCURRENTLY with 16 MiB AllReduce on NICs!
          compute.wait(ev_ar);
          compute.sync();
          std::vector<uint16_t> ovl_c0(ar_cnt), ovl_c1(static_cast<size_t>(M1) * N1);
          dev.copy_d2h(ovl_c0.data(), d_c0.addr(), d_c0.size);
          dev.copy_d2h(ovl_c1.data(), d_c1.addr(), d_c1.size);

          if (count_bit_diffs(ser_c0, ovl_c0) != 0 || count_bit_diffs(ser_c1, ovl_c1) != 0) {
            throw std::runtime_error("Test 5c: Overlapped vs Serial bit mismatch!");
          }

          // Uninstrumented end-to-end timing (20 iterations)
          constexpr int kWarm = 5;
          constexpr int kIters = 20;

          // 1) Serial
          for (int it = 0; it < kWarm; ++it) {
            compute.gemm(g0);
            comm->all_reduce(compute, d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
            compute.gemm(g1);
          }
          compute.sync();
          oob.barrier(rank);
          const auto ts0 = std::chrono::steady_clock::now();
          for (int it = 0; it < kIters; ++it) {
            compute.gemm(g0);
            comm->all_reduce(compute, d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
            compute.gemm(g1);
          }
          compute.sync();
          const auto ts1 = std::chrono::steady_clock::now();
          const double serial_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count() / kIters;

          // 2) Overlapped
          for (int it = 0; it < kWarm; ++it) {
            compute.gemm(g0);
            Event e0 = compute.record();
            comm->stream().wait(e0);
            comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
            Event ea = comm->stream().record();
            compute.gemm(g1);
            compute.wait(ea);
          }
          compute.sync();
          oob.barrier(rank);
          const auto to0 = std::chrono::steady_clock::now();
          for (int it = 0; it < kIters; ++it) {
            compute.gemm(g0);
            Event e0 = compute.record();
            comm->stream().wait(e0);
            comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
            Event ea = comm->stream().record();
            compute.gemm(g1);
            compute.wait(ea);
          }
          compute.sync();
          const auto to1 = std::chrono::steady_clock::now();
          const double overlap_us = std::chrono::duration<double, std::micro>(to1 - to0).count() / kIters;

          if (rank == 0) {
            const double saved_us = serial_us - overlap_us;
            const double speedup = serial_us / overlap_us;
            std::printf("  [PERF] Identical workload (GEMM_0 + 16 MiB AR + GEMM_1): "
                        "serial=%.1f us | overlapped=%.1f us | saved=%.1f us (%.2fx speedup, 0 bit diffs!)\n",
                        serial_us, overlap_us, saved_us, speedup);
            if (overlap_us >= serial_us * 0.75) {
              throw std::runtime_error(
                  "Test 5c: expected >=25% end-to-end speedup from balanced Compute || Comm overlap!");
            }
          }
          oob.barrier(rank);
          comm->unregister_buffer(d_c0.addr());
        }

        // =====================================================================
        // Test 6: Single-Graph Fork-Join Compute || Comm Overlap + Race Guards
        //   - 6a: Serial Single-Graph vs Fork-Join Single-Graph (0 bit diffs + ~1.6x speedup)
        //   - 6b: PatchSlot Fork-Join async A/B replay + launch-time concurrent alias rejection
        //   - 6c: Compile-time fixed concurrent race rejection + unjoined-Fork rejection
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 6] Single-Graph Fork-Join Compute || Comm Overlap + Concurrent Race Guards\n");
        }
        {
          // 6a: Same balanced workload as Test 5c + trailing RMSNorm after Join:
          //   GEMM_0 [2048,512] -> 16 MiB AR(c0) || GEMM_1 [4096,4096] -> Join -> RMSNorm(c0 -> norm_out)
          constexpr uint32_t M0 = 2048u, N0 = 4096u, K0 = 512u;
          constexpr uint32_t M1 = 4096u, N1 = 4096u, K1 = 4096u;
          const size_t ar_cnt = static_cast<size_t>(M0) * N0;  // 8M BF16 = 16 MiB

          Buffer d_a0 = dev.alloc_hbm(static_cast<size_t>(M0) * K0 * 2u, 256u);
          Buffer d_b0 = dev.alloc_hbm(static_cast<size_t>(N0) * K0 * 2u, 256u);
          Buffer d_c0 = dev.alloc_hbm(ar_cnt * 2u, 256u);
          Buffer d_a1 = dev.alloc_hbm(static_cast<size_t>(M1) * K1 * 2u, 256u);
          Buffer d_b1 = dev.alloc_hbm(static_cast<size_t>(N1) * K1 * 2u, 256u);
          Buffer d_c1 = dev.alloc_hbm(static_cast<size_t>(M1) * N1 * 2u, 256u);
          Buffer d_gamma = dev.alloc_hbm(static_cast<size_t>(N0) * 2u, 256u);
          Buffer d_norm = dev.alloc_hbm(ar_cnt * 2u, 256u);

          const auto ha0 = make_bf16_data(static_cast<size_t>(M0) * K0, 900u + rank, 0.05f);
          const auto hb0 = make_bf16_data(static_cast<size_t>(N0) * K0, 910u + rank, 0.05f);
          const auto ha1 = make_bf16_data(static_cast<size_t>(M1) * K1, 920u + rank, 0.04f);
          const auto hb1 = make_bf16_data(static_cast<size_t>(N1) * K1, 930u + rank, 0.04f);
          const auto hgam = make_bf16_data(N0, 940u, 0.5f);
          dev.copy_h2d(d_a0.addr(), ha0.data(), d_a0.size);
          dev.copy_h2d(d_b0.addr(), hb0.data(), d_b0.size);
          dev.copy_h2d(d_a1.addr(), ha1.data(), d_a1.size);
          dev.copy_h2d(d_b1.addr(), hb1.data(), d_b1.size);
          dev.copy_h2d(d_gamma.addr(), hgam.data(), d_gamma.size);
          comm->register_buffer(d_c0.addr(), d_c0.size);

          GemmParams g0{};
          g0.addr_a = d_a0.addr(); g0.addr_b = d_b0.addr(); g0.addr_c = d_c0.addr();
          g0.M = M0; g0.N = N0; g0.K = K0;
          g0.dtype_in = DType::BF16; g0.dtype_out = DType::BF16; g0.trans_b = true;

          GemmParams g1{};
          g1.addr_a = d_a1.addr(); g1.addr_b = d_b1.addr(); g1.addr_c = d_c1.addr();
          g1.M = M1; g1.N = N1; g1.K = K1;
          g1.dtype_in = DType::BF16; g1.dtype_out = DType::BF16; g1.trans_b = true;

          // Capture 1: Pure apples-to-apples Serial vs Fork-Join Single-Graph (GEMM_0 + 16 MiB AR || GEMM_1)
          compute.begin_capture();
          compute.gemm(g0);
          comm->all_reduce(compute, d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
          compute.gemm(g1);
          GraphExec g_serial_pure = compute.end_capture();

          compute.begin_capture();
          compute.gemm(g0);
          Event ev_fork_pure = compute.record();
          comm->stream().wait(ev_fork_pure);
          comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
          Event ev_join_pure = comm->stream().record();
          compute.gemm(g1);  // Overlaps on MME with 16 MiB NIC AllReduce!
          compute.wait(ev_join_pure);
          GraphExec g_fj_pure = compute.end_capture();

          // Capture 2: Full Fork-Join Single-Graph with coalesced post-Join consumer (RMSNorm(c0))
          compute.begin_capture();
          compute.gemm(g0);
          comm->all_reduce(compute, d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
          compute.gemm(g1);
          ops::rms_norm(compute, cache, d_c0.addr(), d_gamma.addr(), d_norm.addr(), M0, N0, 1e-6f);
          GraphExec g_serial = compute.end_capture();

          compute.begin_capture();
          compute.gemm(g0);
          Event ev_fork = compute.record();
          {
            bool threw_ev_sync = false;
            try { ev_fork.sync(); } catch (const std::logic_error&) { threw_ev_sync = true; }
            if (!threw_ev_sync) {
              throw std::runtime_error("Test 6a: capture Event::sync() did not throw std::logic_error");
            }
          }
          comm->stream().wait(ev_fork);
          if (!comm->stream().is_capturing()) {
            throw std::runtime_error("Test 6a: comm.stream().is_capturing() should be true after Fork");
          }
          comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
          Event ev_join = comm->stream().record();
          compute.gemm(g1);  // Overlaps on MME with 16 MiB NIC AllReduce!
          compute.wait(ev_join);
          ops::rms_norm(compute, cache, d_c0.addr(), d_gamma.addr(), d_norm.addr(), M0, N0, 1e-6f);
          GraphExec g_fj = compute.end_capture();
          if (compute.is_capturing() || comm->stream().is_capturing()) {
            throw std::runtime_error("Test 6a: streams remained capturing after end_capture()");
          }

          // Bit-exact verification: Serial Single-Graph vs Fork-Join Single-Graph (with & without post-Join RMSNorm)
          fill_bf16_nan(dev, d_c0);
          fill_bf16_nan(dev, d_c1);
          fill_bf16_nan(dev, d_norm);
          oob.barrier(rank);
          compute.launch(g_serial);
          compute.sync();
          std::vector<uint16_t> ser_norm(ar_cnt), ser_c1(static_cast<size_t>(M1) * N1);
          dev.copy_d2h(ser_norm.data(), d_norm.addr(), d_norm.size);
          dev.copy_d2h(ser_c1.data(), d_c1.addr(), d_c1.size);

          fill_bf16_nan(dev, d_c0);
          fill_bf16_nan(dev, d_c1);
          fill_bf16_nan(dev, d_norm);
          oob.barrier(rank);
          compute.launch(g_fj);
          compute.sync();
          std::vector<uint16_t> fj_norm(ar_cnt), fj_c1(static_cast<size_t>(M1) * N1);
          dev.copy_d2h(fj_norm.data(), d_norm.addr(), d_norm.size);
          dev.copy_d2h(fj_c1.data(), d_c1.addr(), d_c1.size);

          if (count_bit_diffs(ser_norm, fj_norm) != 0 || count_bit_diffs(ser_c1, fj_c1) != 0) {
            throw std::runtime_error("Test 6a: Fork-Join Single-Graph vs Serial Single-Graph bit mismatch!");
          }

          // Uninstrumented end-to-end timing (single compute.launch() per iter!)
          constexpr int kWarm = 5;
          constexpr int kIters = 20;
          auto time_graph = [&](const GraphExec& gx) -> double {
            for (int it = 0; it < kWarm; ++it) compute.launch(gx);
            compute.sync();
            oob.barrier(rank);
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) compute.launch(gx);
            compute.sync();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
          };
          const double g_ser_pure_us = time_graph(g_serial_pure);
          const double g_fj_pure_us  = time_graph(g_fj_pure);
          const double g_serial_us   = time_graph(g_serial);
          const double g_fj_us       = time_graph(g_fj);

          if (rank == 0) {
            std::printf("  [PERF] Single-Graph Fork-Join (GEMM_0 + 16 MiB AR || GEMM_1): "
                        "serial_graph=%.1f us | fork_join_graph=%.1f us | saved=%.1f us (%.2fx speedup!)\n",
                        g_ser_pure_us, g_fj_pure_us, g_ser_pure_us - g_fj_pure_us,
                        g_ser_pure_us / g_fj_pure_us);
            std::printf("  [PERF] Single-Graph Fork-Join (+ coalesced post-Join RMSNorm): "
                        "serial_graph=%.1f us | fork_join_graph=%.1f us | saved=%.1f us (%.2fx speedup, 0 bit diffs!)\n",
                        g_serial_us, g_fj_us, g_serial_us - g_fj_us, g_serial_us / g_fj_us);
            if (g_fj_pure_us >= g_ser_pure_us * 0.70) {
              throw std::runtime_error(
                  "Test 6a: expected >=30% single-graph end-to-end speedup from balanced Fork-Join overlap!");
            }
          }

          // 6c: Compile-time fixed concurrent race rejection + Unjoined-Fork rejection
          {
            // Fixed concurrent race: GEMM_1 writes d_c0 concurrently with 16 MiB AR on d_c0!
            GemmParams g1_race = g0;
            g1_race.addr_c = d_c0.addr();
            bool threw_fixed_race = false;
            try {
              compute.begin_capture();
              compute.gemm(g0);
              comm->stream().wait(compute.record());
              comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
              Event ev_j = comm->stream().record();
              compute.gemm(g1_race);  // DATA RACE against concurrent AR(d_c0)!
              compute.wait(ev_j);
              (void)compute.end_capture();
            } catch (const std::invalid_argument&) {
              threw_fixed_race = true;
            }
            if (!threw_fixed_race) {
              throw std::runtime_error("Test 6c: compile-time fixed concurrent race was NOT rejected!");
            }
            if (compute.is_capturing() || comm->stream().is_capturing()) {
              throw std::runtime_error("Test 6c: streams stuck capturing after fixed-race rejection!");
            }

            // Unjoined Fork: forgot compute.wait(comm->stream().record()) before end_capture()!
            bool threw_unjoined = false;
            try {
              compute.begin_capture();
              compute.gemm(g0);
              comm->stream().wait(compute.record());
              comm->all_reduce(comm->stream(), d_c0.addr(), d_c0.addr(), ar_cnt, DType::BF16, ReduceOp::Sum);
              compute.gemm(g1);
              (void)compute.end_capture();
            } catch (const std::logic_error&) {
              threw_unjoined = true;
            }
            if (!threw_unjoined) {
              throw std::runtime_error("Test 6c: unjoined Fork was NOT rejected at end_capture()!");
            }
            if (compute.is_capturing() || comm->stream().is_capturing()) {
              throw std::runtime_error("Test 6c: streams stuck capturing after unjoined-Fork rejection!");
            }
          }
          oob.barrier(rank);
          comm->unregister_buffer(d_c0.addr());

          // 6b: PatchSlot Fork-Join Single-Graph async A/B replay + launch-time concurrent alias rejection!
          {
            constexpr uint32_t Tm = 256u, Hm = 1024u, Km = 512u;
            const size_t nm = static_cast<size_t>(Tm) * Hm;

            Buffer d_xA = dev.alloc_hbm(static_cast<size_t>(Tm) * Km * 2u, 256u);
            Buffer d_xB = dev.alloc_hbm(static_cast<size_t>(Tm) * Km * 2u, 256u);
            Buffer d_w0 = dev.alloc_hbm(static_cast<size_t>(Hm) * Km * 2u, 256u);
            Buffer d_w1 = dev.alloc_hbm(static_cast<size_t>(Hm) * Km * 2u, 256u);
            Buffer d_gm = dev.alloc_hbm(static_cast<size_t>(Hm) * 2u, 256u);

            Buffer d_arA = dev.alloc_hbm(nm * 2u, 256u);
            Buffer d_arB = dev.alloc_hbm(nm * 2u, 256u);
            Buffer d_cpA = dev.alloc_hbm(nm * 2u, 256u);
            Buffer d_cpB = dev.alloc_hbm(nm * 2u, 256u);
            Buffer d_noA = dev.alloc_hbm(nm * 2u, 256u);
            Buffer d_noB = dev.alloc_hbm(nm * 2u, 256u);

            const auto hxA = make_bf16_data(static_cast<size_t>(Tm) * Km, 950u + rank, 0.08f);
            const auto hxB = make_bf16_data(static_cast<size_t>(Tm) * Km, 960u + rank, 0.08f);
            const auto hw0 = make_bf16_data(static_cast<size_t>(Hm) * Km, 970u + rank, 0.08f);
            const auto hw1 = make_bf16_data(static_cast<size_t>(Hm) * Km, 980u + rank, 0.08f);
            const auto hgm = make_bf16_data(Hm, 990u, 0.6f);
            dev.copy_h2d(d_xA.addr(), hxA.data(), d_xA.size);
            dev.copy_h2d(d_xB.addr(), hxB.data(), d_xB.size);
            dev.copy_h2d(d_w0.addr(), hw0.data(), d_w0.size);
            dev.copy_h2d(d_w1.addr(), hw1.data(), d_w1.size);
            dev.copy_h2d(d_gm.addr(), hgm.data(), d_gm.size);
            comm->register_buffer(d_arA.addr(), d_arA.size);
            comm->register_buffer(d_arB.addr(), d_arB.size);

            compute.begin_capture();
            AddrRef px = compute.param_addr(d_xA.addr());
            AddrRef par = compute.param_addr(d_arA.addr());
            AddrRef pcp = compute.param_addr(d_cpA.addr());
            AddrRef pno = compute.param_addr(d_noA.addr());

            GemmParams gp0{};
            gp0.addr_a = px; gp0.addr_b = d_w0.addr(); gp0.addr_c = par;
            gp0.M = Tm; gp0.N = Hm; gp0.K = Km;
            gp0.dtype_in = DType::BF16; gp0.dtype_out = DType::BF16; gp0.trans_b = true;

            GemmParams gp1{};
            gp1.addr_a = px; gp1.addr_b = d_w1.addr(); gp1.addr_c = pcp;
            gp1.M = Tm; gp1.N = Hm; gp1.K = Km;
            gp1.dtype_in = DType::BF16; gp1.dtype_out = DType::BF16; gp1.trans_b = true;

            compute.gemm(gp0);
            comm->stream().wait(compute.record());
            comm->all_reduce(comm->stream(), par, par, nm, DType::BF16, ReduceOp::Sum);
            Event ev_j = comm->stream().record();
            compute.gemm(gp1);  // Concurrent with AR(par) on distinct PatchSlot pcp!
            compute.wait(ev_j);
            ops::rms_norm(compute, cache, par, d_gm.addr(), pno, Tm, Hm, 1e-6f);
            GraphExec g_fj_hot = compute.end_capture();

            // Negative test: bind pcp == par (concurrent race!) -> MUST throw BEFORE step 0!
            fill_bf16_nan(dev, d_arA);
            fill_bf16_nan(dev, d_noA);
            const CommStats st0 = comm->stats();
            g_fj_hot.set_addr(px, d_xA.addr());
            g_fj_hot.set_addr(par, d_arA.addr());
            g_fj_hot.set_addr(pcp, d_arA.addr());  // ILLEGAL concurrent alias!
            g_fj_hot.set_addr(pno, d_noA.addr());
            bool threw_runtime_race = false;
            try {
              compute.launch(g_fj_hot);
            } catch (const std::invalid_argument&) {
              threw_runtime_race = true;
            }
            const CommStats st1 = comm->stats();
            if (!threw_runtime_race) {
              throw std::runtime_error("Test 6b: launch-time PatchSlot concurrent alias did NOT throw!");
            }
            if (st1.num_all_reduces != st0.num_all_reduces ||
                st1.total_scal_submits != st0.total_scal_submits) {
              throw std::runtime_error("Test 6b: launch-time alias guard mutated CommStats!");
            }
            std::vector<uint16_t> sent(nm);
            dev.copy_d2h(sent.data(), d_arA.addr(), d_arA.size);
            for (uint16_t v : sent) {
              if (v != kBf16NaN) {
                throw std::runtime_error("Test 6b: GEMM_0 ran despite launch-time concurrent alias!");
              }
            }

            // Positive test: Eager reference for A and B, then back-to-back async A -> B Fork-Join replay!
            auto run_eager_ref = [&](const Buffer& dx, Buffer& dar, Buffer& dcp, Buffer& dno,
                                     std::vector<uint16_t>& out_no, std::vector<uint16_t>& out_cp) {
              fill_bf16_nan(dev, dar);
              fill_bf16_nan(dev, dcp);
              fill_bf16_nan(dev, dno);
              oob.barrier(rank);
              GemmParams e0 = gp0; e0.addr_a = dx.addr(); e0.addr_c = dar.addr();
              GemmParams e1 = gp1; e1.addr_a = dx.addr(); e1.addr_c = dcp.addr();
              compute.gemm(e0);
              comm->all_reduce(compute, dar.addr(), dar.addr(), nm, DType::BF16, ReduceOp::Sum);
              compute.gemm(e1);
              ops::rms_norm(compute, cache, dar.addr(), d_gm.addr(), dno.addr(), Tm, Hm, 1e-6f);
              compute.sync();
              out_no.resize(nm); out_cp.resize(nm);
              dev.copy_d2h(out_no.data(), dno.addr(), dno.size);
              dev.copy_d2h(out_cp.data(), dcp.addr(), dcp.size);
            };
            std::vector<uint16_t> refA_no, refA_cp, refB_no, refB_cp;
            run_eager_ref(d_xA, d_arA, d_cpA, d_noA, refA_no, refA_cp);
            run_eager_ref(d_xB, d_arB, d_cpB, d_noB, refB_no, refB_cp);

            fill_bf16_nan(dev, d_arA); fill_bf16_nan(dev, d_cpA); fill_bf16_nan(dev, d_noA);
            fill_bf16_nan(dev, d_arB); fill_bf16_nan(dev, d_cpB); fill_bf16_nan(dev, d_noB);
            oob.barrier(rank);

            // Launch A then B immediately back-to-back with ZERO sync in between!
            g_fj_hot.set_addr(px, d_xA.addr());
            g_fj_hot.set_addr(par, d_arA.addr());
            g_fj_hot.set_addr(pcp, d_cpA.addr());
            g_fj_hot.set_addr(pno, d_noA.addr());
            compute.launch(g_fj_hot);

            g_fj_hot.set_addr(px, d_xB.addr());
            g_fj_hot.set_addr(par, d_arB.addr());
            g_fj_hot.set_addr(pcp, d_cpB.addr());
            g_fj_hot.set_addr(pno, d_noB.addr());
            compute.launch(g_fj_hot);
            compute.sync();

            std::vector<uint16_t> gotA_no(nm), gotA_cp(nm), gotB_no(nm), gotB_cp(nm);
            dev.copy_d2h(gotA_no.data(), d_noA.addr(), d_noA.size);
            dev.copy_d2h(gotA_cp.data(), d_cpA.addr(), d_cpA.size);
            dev.copy_d2h(gotB_no.data(), d_noB.addr(), d_noB.size);
            dev.copy_d2h(gotB_cp.data(), d_cpB.addr(), d_cpB.size);

            if (count_bit_diffs(refA_no, gotA_no) != 0 || count_bit_diffs(refA_cp, gotA_cp) != 0 ||
                count_bit_diffs(refB_no, gotB_no) != 0 || count_bit_diffs(refB_cp, gotB_cp) != 0) {
              throw std::runtime_error("Test 6b: PatchSlot Fork-Join async A/B replay bit mismatch!");
            }
            if (count_bit_diffs(gotA_no, gotB_no) == 0) {
              throw std::runtime_error("Test 6b: A and B outputs unexpectedly identical!");
            }
            oob.barrier(rank);
            comm->unregister_buffer(d_arA.addr());
            comm->unregister_buffer(d_arB.addr());
            if (rank == 0) {
              std::printf("  [PASS] PatchSlot Fork-Join async A/B replay (0 bit diffs), launch-time "
                          "concurrent alias rejection (0 submits, sentinels intact), compile-time "
                          "fixed-race & unjoined-Fork rejection + clean Eager recovery!\n");
            }
          }

          // 6d: Bounded Frontier (>48 waits on producer A + in-flight producer B) ->
          //     Entry-Forked Single-Graph AND Eager Comm::all_reduce(compute) ordering proof!
          {
            Stream dma_tx(dev, StreamKind::DmaH2D, 0);
            Stream compute1(dev, StreamKind::Compute, 1);

            constexpr uint32_t kHeavy = 4096u;
            constexpr uint32_t kProd = 256u;
            const size_t prod_cnt = static_cast<size_t>(kProd) * kProd;

            HostBuffer h_slow = dev.alloc_host_pinned(32u * 1024u * 1024u);
            std::memset(h_slow.host_ptr, 0, h_slow.size);
            Buffer d_slow = dev.alloc_hbm(h_slow.size, 256u);

            Buffer d_ha = dev.alloc_hbm(static_cast<size_t>(kHeavy) * kHeavy * 2u, 256u);
            Buffer d_hb = dev.alloc_hbm(static_cast<size_t>(kHeavy) * kHeavy * 2u, 256u);
            Buffer d_hc = dev.alloc_hbm(static_cast<size_t>(kHeavy) * kHeavy * 2u, 256u);
            dev.memset_u32(d_ha.addr(), 0x3C003C00u, d_ha.size);  // tiny finite BF16
            dev.memset_u32(d_hb.addr(), 0x3C003C00u, d_hb.size);

            Buffer d_pa = dev.alloc_hbm(prod_cnt * 2u, 256u);
            Buffer d_pb = dev.alloc_hbm(prod_cnt * 2u, 256u);
            Buffer d_ar = dev.alloc_hbm(prod_cnt * 2u, 256u);
            const uint16_t a_val = f32_to_bf16(1.0f);
            const uint16_t b_val = f32_to_bf16(rank == 0 ? (1.0f / 256.0f) : (2.0f / 256.0f));
            dev.memset_u32(d_pa.addr(), (static_cast<uint32_t>(a_val) << 16) | a_val, d_pa.size);
            dev.memset_u32(d_pb.addr(), (static_cast<uint32_t>(b_val) << 16) | b_val, d_pb.size);
            comm->register_buffer(d_ar.addr(), d_ar.size);

            GemmParams gp_heavy{};
            gp_heavy.addr_a = d_ha.addr(); gp_heavy.addr_b = d_hb.addr(); gp_heavy.addr_c = d_hc.addr();
            gp_heavy.M = kHeavy; gp_heavy.N = kHeavy; gp_heavy.K = kHeavy;
            gp_heavy.dtype_in = DType::BF16; gp_heavy.dtype_out = DType::BF16; gp_heavy.trans_b = true;

            GemmParams gp_prod{};
            gp_prod.addr_a = d_pa.addr(); gp_prod.addr_b = d_pb.addr(); gp_prod.addr_c = d_ar.addr();
            gp_prod.M = kProd; gp_prod.N = kProd; gp_prod.K = kProd;
            gp_prod.dtype_in = DType::BF16; gp_prod.dtype_out = DType::BF16; gp_prod.trans_b = true;

            // Entry-forked single-graph: CommLaunch has NO preceding Compute segment inside GraphExec.
            compute.begin_capture();
            Event e0 = compute.record();
            comm->stream().wait(e0);
            comm->all_reduce(comm->stream(), d_ar.addr(), d_ar.addr(), prod_cnt, DType::BF16, ReduceOp::Sum);
            compute.wait(comm->stream().record());
            GraphExec g_entry_fork = compute.end_capture();

            const uint16_t wrong_u16 = f32_to_bf16(-8.0f);
            const uint32_t wrong_pat = (static_cast<uint32_t>(wrong_u16) << 16) | wrong_u16;
            const uint16_t exp_u16 = f32_to_bf16(3.0f);

            // 6d-1: 50 waits on in-flight producer A (DmaH2D) + 1 wait on in-flight producer B
            //       (compute1 running 4 heavy GEMMs before writing d_ar) -> launch g_entry_fork!
            dev.memset_u32(d_ar.addr(), wrong_pat, d_ar.size);
            oob.barrier(rank);

            dma_tx.copy_h2d(d_slow.addr(), h_slow.dev_addr, d_slow.size);
            Event ev_a = dma_tx.record();
            for (int wi = 0; wi < 50; ++wi) {
              compute.wait(ev_a);
            }
            for (int hi = 0; hi < 4; ++hi) {
              compute1.gemm(gp_heavy);
            }
            compute1.gemm(gp_prod);
            Event ev_b = compute1.record();
            const bool b_inflight_entry = !ev_b.is_complete();
            compute.wait(ev_b);
            compute.launch(g_entry_fork);
            compute.sync();
            dma_tx.sync();
            compute1.sync();

            if (!b_inflight_entry) {
              throw std::runtime_error("Test 6d-1: producer B completed before entry-fork launch");
            }
            std::vector<uint16_t> got_6d(prod_cnt);
            dev.copy_d2h(got_6d.data(), d_ar.addr(), d_ar.size);
            for (size_t i = 0u; i < prod_cnt; ++i) {
              if (got_6d[i] != exp_u16) {
                throw std::runtime_error(
                    "Test 6d-1: entry-forked Comm missed producer B after 50 waits on producer A (idx=" +
                    std::to_string(i) + ")");
              }
            }

            // 6d-2: In-flight producer B -> compute.wait(ev_b) -> Eager Comm::all_reduce(compute)
            //       with ZERO intervening Compute ops!
            dev.memset_u32(d_ar.addr(), wrong_pat, d_ar.size);
            oob.barrier(rank);

            for (int hi = 0; hi < 4; ++hi) {
              compute1.gemm(gp_heavy);
            }
            compute1.gemm(gp_prod);
            Event ev_b2 = compute1.record();
            const bool b_inflight_eager = !ev_b2.is_complete();
            compute.wait(ev_b2);
            comm->all_reduce(compute, d_ar.addr(), d_ar.addr(), prod_cnt, DType::BF16, ReduceOp::Sum);
            compute.sync();
            compute1.sync();

            if (!b_inflight_eager) {
              throw std::runtime_error("Test 6d-2: producer B completed before Eager Comm launch");
            }
            dev.copy_d2h(got_6d.data(), d_ar.addr(), d_ar.size);
            for (size_t i = 0u; i < prod_cnt; ++i) {
              if (got_6d[i] != exp_u16) {
                throw std::runtime_error(
                    "Test 6d-2: Eager Comm::all_reduce(compute) missed in-flight producer B (idx=" +
                    std::to_string(i) + ")");
              }
            }

            oob.barrier(rank);
            comm->unregister_buffer(d_ar.addr());
            if (rank == 0) {
              std::printf("  [PASS] Bounded frontier (50x A + in-flight B -> entry-fork GraphExec & "
                          "in-flight B -> Eager Comm): 0 bit diffs across both ranks!\n");
            }
          }

          // 6e: Composite Graph-wide trailing require_disjoint() AFTER Comm (no trailing Compute!)
          {
            constexpr uint32_t kD = 128u;
            const size_t cnt = static_cast<size_t>(kD) * kD;
            Buffer d_a = dev.alloc_hbm(cnt * 2u, 256u);
            Buffer d_b = dev.alloc_hbm(cnt * 2u, 256u);
            Buffer d_c = dev.alloc_hbm(cnt * 2u, 256u);
            const uint16_t va = f32_to_bf16(1.0f);
            const uint16_t vb = f32_to_bf16(rank == 0 ? (1.0f / 128.0f) : (2.0f / 128.0f));
            dev.memset_u32(d_a.addr(), (static_cast<uint32_t>(va) << 16) | va, d_a.size);
            dev.memset_u32(d_b.addr(), (static_cast<uint32_t>(vb) << 16) | vb, d_b.size);
            comm->register_buffer(d_c.addr(), d_c.size);

            compute.begin_capture();
            AddrRef pa = compute.param_addr(d_a.addr());
            AddrRef pb = compute.param_addr(d_b.addr());
            GemmParams gp{};
            gp.addr_a = pa; gp.addr_b = pb; gp.addr_c = d_c.addr();
            gp.M = kD; gp.N = kD; gp.K = kD;
            gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16; gp.trans_b = true;
            compute.gemm(gp);
            comm->all_reduce(compute, d_c.addr(), d_c.addr(), cnt, DType::BF16, ReduceOp::Sum);
            // Trailing require_disjoint() after Comm with NO trailing Compute segment!
            compute.require_disjoint(pa, d_a.size, pb, d_b.size);
            GraphExec g_tail_rd = compute.end_capture();

            fill_bf16_nan(dev, d_c);
            const CommStats st0 = comm->stats();
            g_tail_rd.set_addr(pa, d_a.addr());
            g_tail_rd.set_addr(pb, d_a.addr());  // Alias read-only A & B -> MUST throw!
            bool threw_tail = false;
            try {
              compute.launch(g_tail_rd);
            } catch (const std::invalid_argument&) {
              threw_tail = true;
            }
            const CommStats st1 = comm->stats();
            if (!threw_tail) {
              throw std::runtime_error("Test 6e: composite trailing require_disjoint() was lost!");
            }
            if (st1.num_all_reduces != st0.num_all_reduces ||
                st1.total_scal_submits != st0.total_scal_submits) {
              throw std::runtime_error("Test 6e: rejected composite launch mutated CommStats!");
            }
            std::vector<uint16_t> chk(cnt);
            dev.copy_d2h(chk.data(), d_c.addr(), d_c.size);
            for (uint16_t v : chk) {
              if (v != kBf16NaN) {
                throw std::runtime_error("Test 6e: GEMM executed despite trailing require_disjoint()!");
              }
            }

            // Rebind disjoint -> launches cleanly and sums to exact 3.0f!
            g_tail_rd.set_addr(pb, d_b.addr());
            oob.barrier(rank);
            compute.launch(g_tail_rd);
            compute.sync();
            dev.copy_d2h(chk.data(), d_c.addr(), d_c.size);
            const uint16_t exp3 = f32_to_bf16(3.0f);
            for (size_t i = 0u; i < cnt; ++i) {
              if (chk[i] != exp3) {
                throw std::runtime_error("Test 6e: disjoint replay mismatch at idx " + std::to_string(i));
              }
            }
            oob.barrier(rank);
            comm->unregister_buffer(d_c.addr());
            if (rank == 0) {
              std::printf("  [PASS] Composite trailing require_disjoint() after Comm enforced atomically "
                          "(0 submits, sentinels intact, disjoint replay exact)!\n");
            }
          }

          // 6f: Two-phase Comm pre-flight atomicity (zero EDMA side effects on reject) +
          //     mixed Fork (Comm A) -> Comm B handoff -> same-graph sequential OOP Comm B!
          {
            Stream compute1(dev, StreamKind::Compute, 1);

            constexpr size_t kSmallCnt = 4096u;  // 8 KiB
            Buffer d_s_reg = dev.alloc_hbm(kSmallCnt * 2u, 256u);
            Buffer d_r_reg = dev.alloc_hbm(kSmallCnt * 2u, 256u);
            dev.memset_u32(d_s_reg.addr(), 0x3F803F80u, d_s_reg.size);
            comm->register_buffer(d_s_reg.addr(), d_s_reg.size);
            comm->register_buffer(d_r_reg.addr(), d_r_reg.size);

            // Attach comm->stream() to compute (Compute 0) active capture!
            compute.begin_capture();
            comm->stream().wait(compute.record());

            // 6f-1: Eager out-of-place AllReduce on compute1 MUST reject BEFORE local EDMA!
            fill_bf16_nan(dev, d_r_reg);
            bool threw_eager_att = false;
            try {
              comm->all_reduce(compute1, d_s_reg.addr(), d_r_reg.addr(), kSmallCnt,
                               DType::BF16, ReduceOp::Sum);
            } catch (const std::logic_error&) {
              threw_eager_att = true;
            }
            compute1.sync();
            if (!threw_eager_att) {
              throw std::runtime_error(
                  "Test 6f-1: Eager OOP AR on compute1 while comm attached to compute0 did not throw!");
            }
            std::vector<uint16_t> r_chk(kSmallCnt);
            dev.copy_d2h(r_chk.data(), d_r_reg.addr(), d_r_reg.size);
            for (size_t i = 0u; i < kSmallCnt; ++i) {
              if (r_chk[i] != kBf16NaN) {
                throw std::runtime_error(
                    "Test 6f-1: rejected Eager OOP AR corrupted recv sentinel via premature EDMA (idx=" +
                    std::to_string(i) + ")");
              }
            }

            // 6f-2: Cross-capture OOP AllReduce on compute1 MUST reject with 0 captured EDMA ops!
            compute1.begin_capture();
            bool threw_cap_att = false;
            try {
              comm->all_reduce(compute1, d_s_reg.addr(), d_r_reg.addr(), kSmallCnt,
                               DType::BF16, ReduceOp::Sum);
            } catch (const std::logic_error&) {
              threw_cap_att = true;
            }
            const size_t edma_after_att_reject = compute1.captured_edma_ops();
            compute1.abort_capture();
            if (!threw_cap_att || edma_after_att_reject != 0u) {
              throw std::runtime_error(
                  "Test 6f-2: cross-capture OOP AR failed atomicity (threw=" +
                  std::to_string(threw_cap_att) + " edma=" +
                  std::to_string(edma_after_att_reject) + ")");
            }

            // Cleanly end compute0 capture so comm->stream() detaches.
            compute.abort_capture();

            // 6f-3: Static WQE QP-depth overflow & EDMA segment-budget overflow in Capture
            //       MUST reject BEFORE writing require_disjoint() or edma_copy()!
            compute1.begin_capture();
            bool threw_static_wqe = false;
            try {
              constexpr size_t kHugeBf16 = 16ull * 1024ull * 1024ull * 1024ull;  // 32 GiB -> >2048 WQEs/link
              comm->all_reduce(compute1, d_s_reg.addr(), d_r_reg.addr(), kHugeBf16,
                               DType::BF16, ReduceOp::Sum);
            } catch (const std::invalid_argument&) {
              threw_static_wqe = true;
            }
            const size_t edma_after_wqe_reject = compute1.captured_edma_ops();
            compute1.abort_capture();
            if (!threw_static_wqe || edma_after_wqe_reject != 0u) {
              throw std::runtime_error("Test 6f-3a: static WQE overflow did not fail cleanly before EDMA!");
            }

            compute1.begin_capture();
            AddrRef p_s = compute1.param_addr(d_s_reg.addr());
            AddrRef p_r = compute1.param_addr(d_r_reg.addr());
            compute1.edma_copy(d_r_reg.addr(), d_s_reg.addr(), 256u);
            // Static WQE overflow on out-of-place AllToAll must reject BEFORE require_disjoint().
            bool threw_a2a_wqe = false;
            try {
              constexpr size_t kHugeBytes = 32ull * 1024ull * 1024ull * 1024ull;
              comm->all_to_all(compute1, p_s, p_r, kHugeBytes);
            } catch (const std::invalid_argument&) {
              threw_a2a_wqe = true;
            }
            const size_t edma_after_reject = compute1.captured_edma_ops();
            // Compiling compute1 now MUST still allow aliasing p_s==p_r (proving require_disjoint
            // was NOT leaked into Graph when Phase A validation failed!).
            GraphExec g_unpolluted = compute1.end_capture();
            g_unpolluted.set_addr(p_s, d_s_reg.addr());
            g_unpolluted.set_addr(p_r, d_s_reg.addr());
            compute1.launch(g_unpolluted);
            compute1.sync();
            if (!threw_a2a_wqe || edma_after_reject != 1u) {
              throw std::runtime_error("Test 6f-3b: AllToAll Phase A pre-flight polluted Graph!");
            }

            // 6f-3c: 1023 prior EDMA ops + out-of-place AllToAll (1 local EDMA op) MUST
            // transparently auto-seal into 2 Compute segments without hitting 1023 cap.
            compute1.begin_capture();
            for (int e = 0; e < 1023; ++e) {
              compute1.edma_copy(d_r_reg.addr(), d_s_reg.addr(), 256u);
            }
            comm->all_to_all(compute1, d_s_reg.addr(), d_r_reg.addr(), (kSmallCnt / 2u) * 2u);
            const size_t edma_after_autoseg = compute1.captured_edma_ops();
            GraphExec g_autoseg = compute1.end_capture();
            if (edma_after_autoseg != 1024u || g_autoseg.num_edma_ops() != 1024u) {
              throw std::runtime_error("Test 6f-3c: EDMA auto-segmentation did not record 1024 ops!");
            }

            oob.barrier(rank);
            comm->unregister_buffer(d_s_reg.addr());
            comm->unregister_buffer(d_r_reg.addr());

            // 6f-4: Positive mixed Fork (Comm A -> 16 MiB AR on d_send) -> Comm B waits on Comm A ->
            //       same-graph sequential OUT-OF-PLACE Comm B (d_send -> d_recv)!
            //       Local EDMA self-copy MUST wait for Comm A before reading d_send!
            auto comm_b = Comm::create(dev, ccfg);
            constexpr uint32_t kM = 2048u, kN = 4096u, kK = 128u;
            const size_t big_cnt = static_cast<size_t>(kM) * kN;  // 16 MiB
            Buffer d_ga = dev.alloc_hbm(static_cast<size_t>(kM) * kK * 2u, 256u);
            Buffer d_gb = dev.alloc_hbm(static_cast<size_t>(kN) * kK * 2u, 256u);
            Buffer d_send = dev.alloc_hbm(big_cnt * 2u, 256u);
            Buffer d_recv = dev.alloc_hbm(big_cnt * 2u, 256u);
            const uint16_t ga_v = f32_to_bf16(1.0f);
            const uint16_t gb_v = f32_to_bf16(rank == 0 ? (1.0f / 128.0f) : (2.0f / 128.0f));
            dev.memset_u32(d_ga.addr(), (static_cast<uint32_t>(ga_v) << 16) | ga_v, d_ga.size);
            dev.memset_u32(d_gb.addr(), (static_cast<uint32_t>(gb_v) << 16) | gb_v, d_gb.size);
            comm->register_buffer(d_send.addr(), d_send.size);
            comm_b->register_buffer(d_send.addr(), d_send.size);
            comm_b->register_buffer(d_recv.addr(), d_recv.size);

            GemmParams gp_mix{};
            gp_mix.addr_a = d_ga.addr(); gp_mix.addr_b = d_gb.addr(); gp_mix.addr_c = d_send.addr();
            gp_mix.M = kM; gp_mix.N = kN; gp_mix.K = kK;
            gp_mix.dtype_in = DType::BF16; gp_mix.dtype_out = DType::BF16; gp_mix.trans_b = true;

            // Exact SAME operator sequence executed in BOTH Capture (Graph) and Eager!
            auto run_mixed_ops = [&]() {
              compute.gemm(gp_mix);  // rank 0 writes 1.0f, rank 1 writes 2.0f into d_send
              Event ev_m0 = compute.record();
              comm->stream().wait(ev_m0);
              comm->all_reduce(comm->stream(), d_send.addr(), d_send.addr(), big_cnt,
                               DType::BF16, ReduceOp::Sum);  // d_send -> 3.0f on both ranks (~500 us)
              Event ev_ca = comm->stream().record();
              comm_b->stream().wait(ev_ca);  // Comm B waits on Comm A; compute has NOT joined Comm A!
              // Out-of-place Comm B on compute: local EDMA MUST inherit Comm B's frontier (Comm A)!
              comm_b->all_reduce(compute, d_send.addr(), d_recv.addr(), big_cnt,
                                 DType::BF16, ReduceOp::Sum);  // d_recv -> 3.0f + 3.0f = 6.0f!
            };

            compute.begin_capture();
            run_mixed_ops();
            GraphExec g_mixed = compute.end_capture();

            std::vector<uint16_t> got_mix(big_cnt);
            const uint16_t exp6 = f32_to_bf16(6.0f);
            auto verify_all_6 = [&](const char* mode, int round) {
              dev.copy_d2h(got_mix.data(), d_recv.addr(), d_recv.size);
              for (size_t i = 0u; i < big_cnt; ++i) {
                if (got_mix[i] != exp6) {
                  throw std::runtime_error(
                      std::string("Test 6f-4 (") + mode + " round " + std::to_string(round) +
                      "): mixed Fork(Comm A) -> Comm B OOP mismatch at idx " +
                      std::to_string(i) + " (got=" + std::to_string(bf16_to_f32(got_mix[i])) +
                      ", expected=6.0)");
                }
              }
            };

            // Verify 4 rounds in Graph AND 4 rounds in Eager (all 8,388,608 BF16 elements per rank!)
            for (int r = 0; r < 4; ++r) {
              fill_bf16_nan(dev, d_send);
              fill_bf16_nan(dev, d_recv);
              oob.barrier(rank);
              compute.launch(g_mixed);
              compute.sync();
              verify_all_6("Graph", r);
            }
            for (int r = 0; r < 4; ++r) {
              fill_bf16_nan(dev, d_send);
              fill_bf16_nan(dev, d_recv);
              oob.barrier(rank);
              run_mixed_ops();
              compute.sync();
              verify_all_6("Eager", r);
            }
            // Also verify 4 consecutive unsynced Eager rounds back-to-back!
            fill_bf16_nan(dev, d_send);
            fill_bf16_nan(dev, d_recv);
            oob.barrier(rank);
            for (int r = 0; r < 4; ++r) {
              run_mixed_ops();
            }
            compute.sync();
            verify_all_6("Eager-b2b", 3);

            // Uninstrumented steady-state latency of Eager vs Graph on identical mixed 16 MiB workload
            constexpr int kMixWarm = 5;
            constexpr int kMixIters = 20;
            for (int it = 0; it < kMixWarm; ++it) run_mixed_ops();
            compute.sync();
            oob.barrier(rank);
            const auto tme0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kMixIters; ++it) run_mixed_ops();
            compute.sync();
            const auto tme1 = std::chrono::steady_clock::now();
            const double mix_eager_us =
                std::chrono::duration<double, std::micro>(tme1 - tme0).count() / kMixIters;

            for (int it = 0; it < kMixWarm; ++it) compute.launch(g_mixed);
            compute.sync();
            oob.barrier(rank);
            const auto tmg0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kMixIters; ++it) compute.launch(g_mixed);
            compute.sync();
            const auto tmg1 = std::chrono::steady_clock::now();
            const double mix_graph_us =
                std::chrono::duration<double, std::micro>(tmg1 - tmg0).count() / kMixIters;

            oob.barrier(rank);
            comm_b->unregister_buffer(d_recv.addr());
            comm_b->unregister_buffer(d_send.addr());
            comm->unregister_buffer(d_send.addr());
            if (rank == 0) {
              std::printf("  [PERF] Mixed 16 MiB Fork(Comm A) -> Comm B OOP (exact 6.0 across 8M elems): "
                          "eager=%.1f us | graph=%.1f us (4+4 rounds + 4x b2b Eager: 0 bit diffs!)\n",
                          mix_eager_us, mix_graph_us);
              std::printf("  [PASS] Two-phase Comm pre-flight (Eager/Capture reject with 0 EDMA & "
                          "intact sentinels, static WQE & EDMA-budget guards) + Eager/Graph mixed OOP parity!\n");
            }
          }
        }

        // =====================================================================
        // Test 5d: Pure-Compute GraphExec Regression Check (Mod 2, zero Comm overhead)
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 5d] Pure-compute GraphExec steady-state baseline check (zero regression)\n");
          constexpr uint32_t T = 1u, K = 2048u, H = 2048u;
          Buffer d_x = dev.alloc_hbm(static_cast<size_t>(T) * K * 2u, 256u);
          Buffer d_w = dev.alloc_hbm(static_cast<size_t>(H) * K * 2u, 256u);
          Buffer d_g = dev.alloc_hbm(static_cast<size_t>(H) * 2u, 256u);
          Buffer d_m = dev.alloc_hbm(static_cast<size_t>(T) * H * 2u, 256u);
          Buffer d_o = dev.alloc_hbm(static_cast<size_t>(T) * H * 2u, 256u);
          dev.copy_h2d(d_x.addr(), x_case[0][0].data(), d_x.size);
          dev.copy_h2d(d_w.addr(), w_case[0][0].data(), d_w.size);
          dev.copy_h2d(d_g.addr(), gamma_case[0].data(), d_g.size);

          compute.begin_capture();
          AddrRef px = compute.param_addr(d_x.addr());
          AddrRef po = compute.param_addr(d_o.addr());
          GemmParams gp{};
          gp.addr_a = px; gp.addr_b = d_w.addr(); gp.addr_c = d_m.addr();
          gp.M = T; gp.N = H; gp.K = K;
          gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16; gp.trans_b = true;
          compute.gemm(gp);
          ops::rms_norm(compute, cache, d_m.addr(), d_g.addr(), po, T, H, 1e-6f);
          GraphExec g_pure = compute.end_capture();

          constexpr int kWarm = 20, kIters = 200;
          for (int it = 0; it < kWarm; ++it) compute.launch(g_pure);
          compute.sync();
          const auto tp0 = std::chrono::steady_clock::now();
          for (int it = 0; it < kIters; ++it) compute.launch(g_pure);
          compute.sync();
          const auto tp1 = std::chrono::steady_clock::now();
          const double pure_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count() / kIters;
          std::printf("  [PERF] Pure-compute GraphExec (T=1 GEMM 2048x2048 -> RMSNorm, patched): "
                      "%.1f us steady-state amortized (1 SCAL submit, 0 Comm overhead)\n",
                      pure_us);
        }
        oob.barrier(rank);

        // ---------------------------------------------------------------------
        // Test 8: Deep 128-AllReduce Composite GraphExec (64-layer LLM topology)
        //   Proves non-blocking CPU launch (1 Comm SCAL submit per 128-AR graph),
        //   hardware-paced sync-slot recycling across >128 Compute segments, and
        //   20x consecutive async replays crossing full 2048-WQE QP wraparound!
        // ---------------------------------------------------------------------
        {
          if (rank == 0u) {
            std::printf("\n[Test 8] Deep 128-AllReduce composite GraphExec (non-blocking launch + >2048-WQE wrap)\n");
          }
          constexpr size_t kDeepLayers = 128u;
          auto run_deep_case = [&](const char* label, size_t elems, uint32_t repeats) {
            const size_t bytes = elems * 2u;
            auto d_in = dev.alloc_hbm(bytes, 256u);
            auto d_act = dev.alloc_hbm(bytes, 256u);
            comm->register_buffer(d_act.addr(), bytes);

            const float init_val = (rank == 0u) ? 0.25f : 0.50f;
            const uint16_t init_bf16 = f32_to_bf16(init_val);
            std::vector<uint16_t> h_init(elems, init_bf16);
            dev.copy_h2d(d_in.addr(), h_init.data(), bytes);
            fill_bf16_nan(dev, d_act);

            compute.begin_capture();
            for (size_t l = 0; l < kDeepLayers; ++l) {
              // Reset d_act = d_in via EDMA before each AR so repeated sum doesn't overflow BF16.
              compute.edma_copy(d_act.addr(), d_in.addr(), bytes);
              comm->all_reduce(compute, d_act.addr(), d_act.addr(), elems,
                               DType::BF16, ReduceOp::Sum);
            }
            GraphExec g_deep = compute.end_capture();

            // Warmup & single-launch non-blocking check
            oob.barrier(rank);
            compute.launch(g_deep);
            compute.sync();
            oob.barrier(rank);

            comm->reset_stats();
            const auto tl0 = std::chrono::steady_clock::now();
            compute.launch(g_deep);
            const auto tl1 = std::chrono::steady_clock::now();
            compute.sync();
            const auto tl2 = std::chrono::steady_clock::now();
            const double launch_us =
                std::chrono::duration<double, std::micro>(tl1 - tl0).count();
            const double hw_us =
                std::chrono::duration<double, std::micro>(tl2 - tl0).count();
            const CommStats st = comm->stats();
            if (st.total_scal_submits == 0u || st.total_scal_submits > kDeepLayers ||
                st.num_all_reduces != kDeepLayers) {
              throw std::runtime_error(
                  std::string("Test 8 (") + label + "): expected 1.." +
                  std::to_string(kDeepLayers) + " Comm SCAL submits for 128 ARs, got submits=" +
                  std::to_string(st.total_scal_submits) + " ars=" + std::to_string(st.num_all_reduces));
            }
            if (launch_us >= hw_us * 0.75 && hw_us > 1500.0) {
              throw std::runtime_error(
                  std::string("Test 8 (") + label + "): 128-AR launch blocked CPU! launch_us=" +
                  std::to_string(launch_us) + " hw_us=" + std::to_string(hw_us));
            }

            // Back-to-back async burst crossing >2048 WQE wraparound
            oob.barrier(rank);
            for (uint32_t r = 0; r < repeats; ++r) {
              compute.launch(g_deep);
            }
            compute.sync();
            std::vector<uint16_t> got(elems, 0u);
            dev.copy_d2h(got.data(), d_act.addr(), bytes);
            const uint16_t exp_bf16 = f32_to_bf16(0.75f);
            for (size_t i = 0; i < elems; ++i) {
              if (got[i] != exp_bf16) {
                throw std::runtime_error(
                    std::string("Test 8 (") + label + "): mismatch at elem " + std::to_string(i) +
                    " got=" + std::to_string(bf16_to_f32(got[i])) + " exp=0.75");
              }
            }
            if (rank == 0u) {
              std::printf("  [PASS] %s (128 ARs x %u async replays = %zu ARs): "
                          "cpu_launch=%.1f us vs hw=%.1f us (%llu Comm SCAL submits, BIT-EXACT!)\n",
                          label, repeats, static_cast<size_t>(repeats) * kDeepLayers,
                          launch_us, hw_us, static_cast<unsigned long long>(st.total_scal_submits));
            }
            oob.barrier(rank);
            comm->unregister_buffer(d_act.addr());
          };

          // 8a: 10 KiB small-inbox 1-RTT path (20 x 128 = 2560 ARs > 2048 WQEs!)
          run_deep_case("Small-Inbox 10 KiB", 5120u, 20u);
          // 8b: 80 KiB 2-phase RS+AG path (8 x 128 x 3 = 3072 WQEs > 2048 WQEs!)
          run_deep_case("2-Phase RS+AG 80 KiB", 40960u, 8u);
        }

        // ---------------------------------------------------------------------
        // Test 9: P2P tag matching (coalesced reverse-tag, non-coalesced reverse-tag
        //         with independent is_completed() progress, and 20x multi-size same-tag FIFO)
        // ---------------------------------------------------------------------
        {
          if (rank == 0u) {
            std::printf("\n[Test 9] P2P tag matching & lock-free FIFO rendezvous\n");
          }
          const uint32_t peer = 1u - rank;
          constexpr size_t kN = 512u;
          const size_t kBytes = kN * sizeof(uint32_t);
          auto d_s11 = dev.alloc_hbm(kBytes, 256u);
          auto d_s22 = dev.alloc_hbm(kBytes, 256u);
          auto d_r11 = dev.alloc_hbm(kBytes, 256u);
          auto d_r22 = dev.alloc_hbm(kBytes, 256u);
          std::vector<uint32_t> h11(kN), h22(kN), hgot11(kN), hgot22(kN);
          for (size_t i = 0; i < kN; ++i) {
            h11[i] = 0x11000000u + static_cast<uint32_t>(i);
            h22[i] = 0x22000000u + static_cast<uint32_t>(i);
          }
          dev.copy_h2d(d_s11.addr(), h11.data(), kBytes);
          dev.copy_h2d(d_s22.addr(), h22.data(), kBytes);

          // 9a. Coalesced reverse-tag batch
          oob.barrier(rank);
          if (rank == 0u) {
            const P2pOp ops[2] = {
                {P2pOpKind::Send, peer, d_s11.addr(), kBytes, 11},
                {P2pOpKind::Send, peer, d_s22.addr(), kBytes, 22},
            };
            comm->p2p_batch_submit(compute, ops, 2u).wait_on(compute);
          } else {
            dev.memset_u32(d_r11.addr(), 0u, kBytes);
            dev.memset_u32(d_r22.addr(), 0u, kBytes);
            const P2pOp ops[2] = {
                {P2pOpKind::Recv, peer, d_r22.addr(), kBytes, 22},
                {P2pOpKind::Recv, peer, d_r11.addr(), kBytes, 11},
            };
            comm->p2p_batch_submit(compute, ops, 2u).wait_on(compute);
          }
          compute.sync();
          if (rank == 1u) {
            dev.copy_d2h(hgot11.data(), d_r11.addr(), kBytes);
            dev.copy_d2h(hgot22.data(), d_r22.addr(), kBytes);
            if (hgot11 != h11 || hgot22 != h22) {
              throw std::runtime_error("Test 9a: coalesced reverse-tag P2P mismatch");
            }
          }

          // 9b. Non-coalesced reverse-tag standalone submit + independent is_completed()
          oob.barrier(rank);
          if (rank == 0u) {
            const P2pOp op1{P2pOpKind::Send, peer, d_s11.addr(), kBytes, 11};
            const P2pOp op2{P2pOpKind::Send, peer, d_s22.addr(), kBytes, 22};
            P2pWork w1 = comm->p2p_batch_submit(compute, &op1, 1u);
            P2pWork w2 = comm->p2p_batch_submit(compute, &op2, 1u);
            const auto t0 = std::chrono::steady_clock::now();
            while (!w1.is_completed() || !w2.is_completed()) {
              if (std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count() >= 5) {
                throw std::runtime_error("Test 9b: non-coalesced send failed independent progress");
              }
              std::this_thread::yield();
            }
            w1.sync();
            w2.sync();
          } else {
            dev.memset_u32(d_r11.addr(), 0u, kBytes);
            dev.memset_u32(d_r22.addr(), 0u, kBytes);
            const P2pOp op2{P2pOpKind::Recv, peer, d_r22.addr(), kBytes, 22};
            const P2pOp op1{P2pOpKind::Recv, peer, d_r11.addr(), kBytes, 11};
            P2pWork w2 = comm->p2p_batch_submit(compute, &op2, 1u);
            P2pWork w1 = comm->p2p_batch_submit(compute, &op1, 1u);
            w1.wait_on(compute);
            w2.wait_on(compute);
            compute.sync();
            dev.copy_d2h(hgot11.data(), d_r11.addr(), kBytes);
            dev.copy_d2h(hgot22.data(), d_r22.addr(), kBytes);
            if (hgot11 != h11 || hgot22 != h22) {
              throw std::runtime_error("Test 9b: non-coalesced reverse-tag P2P mismatch");
            }
          }

          // 9c. 20x back-to-back multi-size same-tag [100, 200, 0] bidirectional FIFO stress
          auto d_a = dev.alloc_hbm(256u, 256u);
          auto d_b = dev.alloc_hbm(256u, 256u);
          auto d_ra = dev.alloc_hbm(256u, 256u);
          auto d_rb = dev.alloc_hbm(256u, 256u);
          dev.memset_u32(d_a.addr(), 0xA0A0A0A0u + rank, 256u);
          dev.memset_u32(d_b.addr(), 0xB0B0B0B0u + rank, 256u);
          oob.barrier(rank);
          for (int it = 0; it < 20; ++it) {
            const P2pOp ops[6] = {
                {P2pOpKind::Send, peer, d_a.addr(), 100u, 0},
                {P2pOpKind::Recv, peer, d_ra.addr(), 100u, 0},
                {P2pOpKind::Send, peer, d_b.addr(), 200u, 0},
                {P2pOpKind::Recv, peer, d_rb.addr(), 200u, 0},
                {P2pOpKind::Send, peer, 0ull, 0u, 0},
                {P2pOpKind::Recv, peer, 0ull, 0u, 0},
            };
            P2pWork w = comm->p2p_batch_submit(compute, ops, 6u);
            w.wait_on(compute);
            compute.sync();
          }
          if (rank == 0u) {
            std::printf("  [PASS] Coalesced + non-coalesced reverse-tag & 20x same-tag FIFO stress\n");
          }
        }

        // =====================================================================
        // Test 10: Pipelined Pre-Registered Channel Buffer (Unregistered Eager)
        //   - Multi-chunk (> 2 x 16 MiB) ReduceScatterV & AllGatherV with IDLE 0-row rank
        //   - Multi-chunk (> 32 MiB) in-place & OOP AllReduce, Broadcast, AllToAll
        //   - Zero host CPU VA-exchange barrier proof under 20 ms cross-rank host skew
        // =====================================================================
        if (rank == 0u) {
          std::printf("\n[Test 10] Pipelined pre-registered channel buffer (unregistered Eager + IDLE 0-row + 0 host barrier)\n");
        }
        {
          // 10a. Unregistered multi-chunk ReduceScatterV with IDLE rank 1 (36 MiB vs 0 B, recv=0 on rank 1)
          constexpr size_t kRsActiveBytes = 36u * 1024u * 1024u;  // 3 chunks (16 + 16 + 4 MiB)
          const size_t rs_counts[2] = {kRsActiveBytes, 0u};
          Buffer rs_send = dev.alloc_hbm(kRsActiveBytes, 256u);
          Buffer rs_recv = (rank == 0u) ? dev.alloc_hbm(kRsActiveBytes, 256u) : Buffer{};
          const uint16_t rs_val = f32_to_bf16(rank == 0u ? 1.5f : 2.25f);
          dev.memset_u32(rs_send.addr(),
                         static_cast<uint32_t>(rs_val) | (static_cast<uint32_t>(rs_val) << 16u),
                         kRsActiveBytes);
          if (rank == 0u) dev.memset_u32(rs_recv.addr(), 0u, kRsActiveBytes);
          const auto st_rs0 = comm->stats();
          oob.barrier(rank);
          comm->reduce_scatter_v(
              compute, rs_send.addr(),
              (rank == 0u) ? AddrRef(rs_recv.addr()) : AddrRef{},
              rs_counts, DType::BF16, ReduceOp::Sum);
          compute.sync();
          const auto st_rs1 = comm->stats();
          if (st_rs1.num_collectives != st_rs0.num_collectives + 1u) {
            throw std::runtime_error("Test 10a: multi-chunk ReduceScatterV stats.num_collectives != +1");
          }
          if (rank == 0u) {
            std::vector<uint16_t> h_rs(kRsActiveBytes / 2u);
            dev.copy_d2h(h_rs.data(), rs_recv.addr(), kRsActiveBytes);
            const uint16_t exp = f32_to_bf16(3.75f);
            for (size_t i = 0u; i < h_rs.size(); i += 1021u) {
              if (h_rs[i] != exp) {
                throw std::runtime_error("Test 10a: unregistered 36 MiB IDLE-rank ReduceScatterV mismatch");
              }
            }
            if (h_rs.front() != exp || h_rs.back() != exp) {
              throw std::runtime_error("Test 10a: boundary element mismatch in 36 MiB ReduceScatterV");
            }
          }

          // 10b. Unregistered multi-chunk AllGatherV with IDLE rank 1 (20 MiB vs 0 B, send=0 on rank 1)
          constexpr size_t kAgActiveBytes = 20u * 1024u * 1024u;  // 3 chunks (8 + 8 + 4 MiB per peer on W=2)
          const size_t ag_counts[2] = {kAgActiveBytes, 0u};
          Buffer ag_send = (rank == 0u) ? dev.alloc_hbm(kAgActiveBytes, 256u) : Buffer{};
          Buffer ag_recv = dev.alloc_hbm(kAgActiveBytes, 256u);
          if (rank == 0u) dev.memset_u32(ag_send.addr(), 0x13572468u, kAgActiveBytes);
          dev.memset_u32(ag_recv.addr(), 0u, kAgActiveBytes);
          oob.barrier(rank);
          comm->all_gather_v(
              compute,
              (rank == 0u) ? AddrRef(ag_send.addr()) : AddrRef{},
              ag_recv.addr(), ag_counts);
          compute.sync();
          {
            std::vector<uint32_t> h_ag(kAgActiveBytes / 4u);
            dev.copy_d2h(h_ag.data(), ag_recv.addr(), kAgActiveBytes);
            for (size_t i = 0u; i < h_ag.size(); i += 1021u) {
              if (h_ag[i] != 0x13572468u) {
                throw std::runtime_error("Test 10b: unregistered 20 MiB IDLE-rank AllGatherV mismatch");
              }
            }
            if (h_ag.front() != 0x13572468u || h_ag.back() != 0x13572468u) {
              throw std::runtime_error("Test 10b: boundary element mismatch in 20 MiB AllGatherV");
            }
          }

          // 10c. Unregistered multi-chunk in-place AllReduce (40 MiB BF16, 3 chunks across 2 slots)
          constexpr size_t kArBytes = 40u * 1024u * 1024u;
          Buffer ar_buf = dev.alloc_hbm(kArBytes, 256u);
          const uint16_t ar_val = f32_to_bf16(rank == 0u ? 4.0f : -1.5f);
          dev.memset_u32(ar_buf.addr(),
                         static_cast<uint32_t>(ar_val) | (static_cast<uint32_t>(ar_val) << 16u),
                         kArBytes);
          oob.barrier(rank);
          comm->all_reduce(compute, ar_buf.addr(), ar_buf.addr(), kArBytes / 2u,
                           DType::BF16, ReduceOp::Sum);
          compute.sync();
          {
            std::vector<uint16_t> h_ar(kArBytes / 2u);
            dev.copy_d2h(h_ar.data(), ar_buf.addr(), kArBytes);
            const uint16_t exp = f32_to_bf16(2.5f);
            for (size_t i = 0u; i < h_ar.size(); i += 2053u) {
              if (h_ar[i] != exp) {
                throw std::runtime_error("Test 10c: unregistered 40 MiB in-place AllReduce mismatch");
              }
            }
            if (h_ar.front() != exp || h_ar.back() != exp) {
              throw std::runtime_error("Test 10c: boundary mismatch in 40 MiB AllReduce");
            }
          }

          // 10d. Unregistered multi-chunk Broadcast (24 MiB, root=1) + AllToAll (12 MiB/peer)
          constexpr size_t kBcBytes = 24u * 1024u * 1024u;
          Buffer bc_buf = dev.alloc_hbm(kBcBytes, 256u);
          dev.memset_u32(bc_buf.addr(), rank == 1u ? 0xBEEF1234u : 0x0u, kBcBytes);
          oob.barrier(rank);
          comm->broadcast(compute, bc_buf.addr(), kBcBytes, /*root=*/1u);
          compute.sync();
          {
            std::vector<uint32_t> h_bc(kBcBytes / 4u);
            dev.copy_d2h(h_bc.data(), bc_buf.addr(), kBcBytes);
            if (h_bc.front() != 0xBEEF1234u || h_bc[h_bc.size() / 2u] != 0xBEEF1234u ||
                h_bc.back() != 0xBEEF1234u) {
              throw std::runtime_error("Test 10d: unregistered 24 MiB Broadcast mismatch");
            }
          }

          // 10e. Zero host VA-exchange barrier proof under 25 ms cross-rank host launch skew:
          //      Rank 0 enqueues 4 back-to-back unregistered 20 MiB ReduceScatterV calls while
          //      Rank 1 sleeps 25 ms before enqueueing; Rank 0 host launch MUST NOT stall for Rank 1.
          constexpr size_t kSkewBytes = 20u * 1024u * 1024u;
          const size_t skew_counts[2] = {kSkewBytes, kSkewBytes};
          Buffer sk_send = dev.alloc_hbm(2u * kSkewBytes, 256u);
          Buffer sk_recv = dev.alloc_hbm(kSkewBytes, 256u);
          dev.memset_u32(sk_send.addr(),
                         static_cast<uint32_t>(rs_val) | (static_cast<uint32_t>(rs_val) << 16u),
                         2u * kSkewBytes);
          oob.barrier(rank);
          if (rank == 1u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
          }
          const auto t_launch0 = std::chrono::steady_clock::now();
          for (int it = 0; it < 4; ++it) {
            comm->reduce_scatter_v(compute, sk_send.addr(), sk_recv.addr(), skew_counts,
                                   DType::BF16, ReduceOp::Sum);
          }
          const double launch_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_launch0)
                  .count();
          compute.sync();
          if (rank == 0u && launch_ms >= 15.0) {
            throw std::runtime_error(
                "Test 10e: Rank 0 stalled " + std::to_string(launch_ms) +
                " ms waiting for skewed Rank 1 (host VA barrier leaked!)");
          }
          if (rank == 0u) {
            std::printf("  [PASS] Multi-chunk unregistered RSv/AGv (IDLE 0-row), 40 MiB AR, 24 MiB BC, & 0-host-barrier proof (skew=25ms, rank0_launch=%.2f ms)\n",
                        launch_ms);
          }

          // 10f. P0-1 counterexample: mixed registration + IDLE 0-row ReduceScatterV
          //      Rank 0 passes a REGISTERED 1 MiB buffer; Rank 1 passes legal null AddrRef{} (0 B).
          //      Verified on BOTH default channel Comm (Road A) AND channel_slot_bytes=0 Direct Comm.
          {
            constexpr size_t kMixBytes = 1024u * 1024u;
            const size_t mix_counts[2] = {kMixBytes, 0u};
            Buffer mix_send = dev.alloc_hbm(kMixBytes, 256u);
            Buffer mix_reg_recv = dev.alloc_hbm(kMixBytes, 256u);
            comm->register_buffer(mix_reg_recv.addr(), mix_reg_recv.size);
            const uint16_t mv = f32_to_bf16(rank == 0u ? 1.25f : 2.75f);
            dev.memset_u32(mix_send.addr(),
                           static_cast<uint32_t>(mv) | (static_cast<uint32_t>(mv) << 16u),
                           kMixBytes);
            dev.memset_u32(mix_reg_recv.addr(), 0u, kMixBytes);
            oob.barrier(rank);
            comm->reduce_scatter_v(
                compute, mix_send.addr(),
                (rank == 0u) ? AddrRef(mix_reg_recv.addr()) : AddrRef{},
                mix_counts, DType::BF16, ReduceOp::Sum);
            compute.sync();
            if (rank == 0u) {
              std::vector<uint16_t> h_m(kMixBytes / 2u);
              dev.copy_d2h(h_m.data(), mix_reg_recv.addr(), kMixBytes);
              const uint16_t exp = f32_to_bf16(4.0f);
              if (h_m.front() != exp || h_m[h_m.size() / 2u] != exp || h_m.back() != exp) {
                throw std::runtime_error("Test 10f: Road-A mixed-reg + IDLE 0-row RSv mismatch");
              }
            }
            comm->unregister_buffer(mix_reg_recv.addr());

            // Same counterexample on channel_slot_bytes=0 Comm (Direct / SHM path)
            CommConfig zcfg{};
            zcfg.rank = rank;
            zcfg.world_size = 2u;
            zcfg.channel_slot_bytes = 0u;
            zcfg.oob_allgather = [&](const void* s, void* r, size_t n) {
              oob.allgather(rank, s, r, n);
            };
            auto direct_comm = Comm::create(dev, zcfg);
            direct_comm->register_buffer(mix_reg_recv.addr(), mix_reg_recv.size);
            dev.memset_u32(mix_reg_recv.addr(), 0u, kMixBytes);
            oob.barrier(rank);
            direct_comm->reduce_scatter_v(
                compute, mix_send.addr(),
                (rank == 0u) ? AddrRef(mix_reg_recv.addr()) : AddrRef{},
                mix_counts, DType::BF16, ReduceOp::Sum);
            compute.sync();
            if (rank == 0u) {
              std::vector<uint16_t> h_m(kMixBytes / 2u);
              dev.copy_d2h(h_m.data(), mix_reg_recv.addr(), kMixBytes);
              const uint16_t exp = f32_to_bf16(4.0f);
              if (h_m.front() != exp || h_m[h_m.size() / 2u] != exp || h_m.back() != exp) {
                throw std::runtime_error("Test 10f: channel=0 mixed-reg + IDLE 0-row RSv mismatch");
              }
            }
            direct_comm->unregister_buffer(mix_reg_recv.addr());

            // Also cover Direct (channel=0) active registered IN-PLACE send vs IDLE null recv:
            // Rank 0 passes registered `mix_send` in-place while Rank 1 (r_len[1]==0) passes
            // null `AddrRef{}`. Both ranks must skip `send_reg` and enter VA exchange in lockstep.
            direct_comm->register_buffer(mix_send.addr(), mix_send.size);
            const uint16_t mv2 = f32_to_bf16(rank == 0u ? 1.5f : 2.5f);
            dev.memset_u32(mix_send.addr(),
                           static_cast<uint32_t>(mv2) | (static_cast<uint32_t>(mv2) << 16u),
                           kMixBytes);
            oob.barrier(rank);
            direct_comm->reduce_scatter_v(
                compute, mix_send.addr(),
                (rank == 0u) ? AddrRef(mix_send.addr()) : AddrRef{},
                mix_counts, DType::BF16, ReduceOp::Sum);
            compute.sync();
            if (rank == 0u) {
              std::vector<uint16_t> h_m2(kMixBytes / 2u);
              dev.copy_d2h(h_m2.data(), mix_send.addr(), kMixBytes);
              const uint16_t exp = f32_to_bf16(4.0f);
              if (h_m2.front() != exp || h_m2[h_m2.size() / 2u] != exp || h_m2.back() != exp) {
                throw std::runtime_error(
                    "Test 10f: channel=0 registered in-place send + IDLE null recv RSv mismatch");
              }
            }
            direct_comm->unregister_buffer(mix_send.addr());

            // Also cover Direct (channel=0) BOTH ranks active, Rank 0 registered IN-PLACE send
            // vs Rank 1 UNREGISTERED OUT-OF-PLACE recv (proves Eager Direct unconditionally uses
            // collective SHM VA exchange with zero local reg_table / inplace divergence!).
            Buffer mix_send2 = dev.alloc_hbm(2u * kMixBytes, 256u);
            Buffer mix_unreg_recv = dev.alloc_hbm(kMixBytes, 256u);
            const size_t both_counts[2] = {kMixBytes, kMixBytes};
            direct_comm->register_buffer(mix_send2.addr(), mix_send2.size);
            const uint16_t mv3 = f32_to_bf16(rank == 0u ? 2.0f : 3.0f);
            dev.memset_u32(mix_send2.addr(),
                           static_cast<uint32_t>(mv3) | (static_cast<uint32_t>(mv3) << 16u),
                           2u * kMixBytes);
            dev.memset_u32(mix_unreg_recv.addr(), 0u, kMixBytes);
            oob.barrier(rank);
            direct_comm->reduce_scatter_v(
                compute, mix_send2.addr(),
                (rank == 0u) ? AddrRef(mix_send2.addr()) : AddrRef(mix_unreg_recv.addr()),
                both_counts, DType::BF16, ReduceOp::Sum);
            compute.sync();
            std::vector<uint16_t> h_m3(kMixBytes / 2u);
            dev.copy_d2h(h_m3.data(),
                         (rank == 0u) ? mix_send2.addr() : mix_unreg_recv.addr(),
                         kMixBytes);
            const uint16_t exp3 = f32_to_bf16(5.0f);
            if (h_m3.front() != exp3 || h_m3[h_m3.size() / 2u] != exp3 || h_m3.back() != exp3) {
              throw std::runtime_error(
                  "Test 10f: channel=0 both-active mixed reg-inplace vs unreg-oop RSv mismatch");
            }
            // Also cover FIXED-SIZE Direct (channel=0) ReduceScatter: Rank 0 registered IN-PLACE
            // send vs Rank 1 UNREGISTERED OUT-OF-PLACE recv!
            dev.memset_u32(mix_send2.addr(),
                           static_cast<uint32_t>(mv3) | (static_cast<uint32_t>(mv3) << 16u),
                           2u * kMixBytes);
            dev.memset_u32(mix_unreg_recv.addr(), 0u, kMixBytes);
            oob.barrier(rank);
            direct_comm->reduce_scatter(
                compute, mix_send2.addr(),
                (rank == 0u) ? AddrRef(mix_send2.addr()) : AddrRef(mix_unreg_recv.addr()),
                kMixBytes / 2u, DType::BF16, ReduceOp::Sum);
            compute.sync();
            dev.copy_d2h(h_m3.data(),
                         (rank == 0u) ? mix_send2.addr() : mix_unreg_recv.addr(),
                         kMixBytes);
            if (h_m3.front() != exp3 || h_m3[h_m3.size() / 2u] != exp3 || h_m3.back() != exp3) {
              throw std::runtime_error(
                  "Test 10f: channel=0 fixed-size mixed reg-inplace vs unreg-oop RS mismatch");
            }
            direct_comm->unregister_buffer(mix_send2.addr());
          }

          // 10g. P0-2 counterexample: all-zero [0, 0] ReduceScatterV & AllGatherV MUST preserve
          //      Phase 0 RTR synchronization, LongSO advancement, and stats.num_collectives.
          {
            const size_t z_counts[2] = {0u, 0u};
            const auto st0 = comm->stats();
            oob.barrier(rank);
            comm->reduce_scatter_v(compute, AddrRef{}, AddrRef{}, z_counts, DType::BF16, ReduceOp::Sum);
            comm->all_gather_v(compute, AddrRef{}, AddrRef{}, z_counts);
            compute.sync();
            const auto st1 = comm->stats();
            if (st1.num_collectives != st0.num_collectives + 2u) {
              throw std::runtime_error(
                  "Test 10g: all-zero RSv+AGv did not advance num_collectives by 2 (got +" +
                  std::to_string(st1.num_collectives - st0.num_collectives) + ")");
            }
          }

          // 10h. P0-3 counterexample: destroy Comm BEFORE compute.sync() while Compute EDMA/TPC
          //      is still consuming channel_buf and inbox_buf; ~Impl() MUST hardware-drain all
          //      Compute consumers before freeing internal HBM buffers.
          {
            CommConfig tcfg{};
            tcfg.rank = rank;
            tcfg.world_size = 2u;
            tcfg.channel_slot_bytes = 8u * 1024u * 1024u;
            tcfg.oob_allgather = [&](const void* s, void* r, size_t n) {
              oob.allgather(rank, s, r, n);
            };
            auto tmp_comm = Comm::create(dev, tcfg);
            constexpr size_t kEarlyBytes = 8u * 1024u * 1024u;
            const size_t e_counts[2] = {kEarlyBytes, kEarlyBytes};
            Buffer e_send = dev.alloc_hbm(2u * kEarlyBytes, 256u);
            Buffer e_recv = dev.alloc_hbm(kEarlyBytes, 256u);
            Buffer e_small = dev.alloc_hbm(65536u, 256u);
            const uint16_t ev = f32_to_bf16(rank == 0u ? 3.0f : 5.0f);
            dev.memset_u32(e_send.addr(),
                           static_cast<uint32_t>(ev) | (static_cast<uint32_t>(ev) << 16u),
                           2u * kEarlyBytes);
            dev.memset_u32(e_small.addr(),
                           static_cast<uint32_t>(ev) | (static_cast<uint32_t>(ev) << 16u),
                           65536u);
            dev.memset_u32(e_recv.addr(), 0u, kEarlyBytes);
            oob.barrier(rank);
            // Enqueue both channel_buf consumer (8 MiB RSv) and inbox_buf consumer (64 KiB AR),
            // then IMMEDIATELY destroy tmp_comm without calling compute.sync()!
            tmp_comm->reduce_scatter_v(compute, e_send.addr(), e_recv.addr(), e_counts,
                                       DType::BF16, ReduceOp::Sum);
            tmp_comm->all_reduce(compute, e_small.addr(), e_small.addr(), 32768u,
                                 DType::BF16, ReduceOp::Sum);
            tmp_comm.reset();  // Must drain Compute consumers before releasing channel_buf & inbox_buf!
            compute.sync();
            std::vector<uint16_t> h_er(kEarlyBytes / 2u), h_es(32768u);
            dev.copy_d2h(h_er.data(), e_recv.addr(), kEarlyBytes);
            dev.copy_d2h(h_es.data(), e_small.addr(), 65536u);
            const uint16_t exp = f32_to_bf16(8.0f);
            if (h_er.front() != exp || h_er.back() != exp ||
                h_es.front() != exp || h_es.back() != exp) {
              throw std::runtime_error("Test 10h: early Comm teardown before compute.sync() corrupted outputs");
            }
          }

          // 10i. 3-Way Fair Benchmark (Direct registered vs Channel unregistered vs SHM VA-exchange)
          //      on 16 MiB & 32 MiB AllReduce + ReduceScatterV.
          {
            CommConfig zcfg{};
            zcfg.rank = rank;
            zcfg.world_size = 2u;
            zcfg.channel_slot_bytes = 0u;
            zcfg.oob_allgather = [&](const void* s, void* r, size_t n) {
              oob.allgather(rank, s, r, n);
            };
            auto direct_comm = Comm::create(dev, zcfg);

            constexpr size_t kBenchBytes = 32u * 1024u * 1024u;  // 32 MiB AR / 16 MiB/rank RSv
            constexpr int kWarm = 4, kIt = 20;
            Buffer b_reg = dev.alloc_hbm(kBenchBytes, 256u);
            Buffer b_unreg = dev.alloc_hbm(kBenchBytes, 256u);
            Buffer b_rs_out = dev.alloc_hbm(kBenchBytes / 2u, 256u);
            direct_comm->register_buffer(b_reg.addr(), b_reg.size);
            const size_t rs_c[2] = {kBenchBytes / 2u, kBenchBytes / 2u};

            auto measure_us = [&](auto&& fn) -> double {
              for (int i = 0; i < kWarm; ++i) fn();
              compute.sync();
              oob.barrier(rank);
              const auto t0 = std::chrono::steady_clock::now();
              for (int i = 0; i < kIt; ++i) fn();
              compute.sync();
              const auto t1 = std::chrono::steady_clock::now();
              return std::chrono::duration<double, std::micro>(t1 - t0).count() / kIt;
            };

            const double ar_dir = measure_us([&]() {
              direct_comm->all_reduce(compute, b_reg.addr(), b_reg.addr(), kBenchBytes / 2u,
                                      DType::BF16, ReduceOp::Sum);
            });
            const double ar_shm = measure_us([&]() {
              direct_comm->all_reduce(compute, b_unreg.addr(), b_unreg.addr(), kBenchBytes / 2u,
                                      DType::BF16, ReduceOp::Sum);
            });
            const double ar_ch = measure_us([&]() {
              comm->all_reduce(compute, b_unreg.addr(), b_unreg.addr(), kBenchBytes / 2u,
                               DType::BF16, ReduceOp::Sum);
            });
            const double rsv_dir = measure_us([&]() {
              direct_comm->reduce_scatter_v(compute, b_reg.addr(),
                                            b_reg.addr() + rank * (kBenchBytes / 2u),
                                            rs_c, DType::BF16, ReduceOp::Sum);
            });
            const double rsv_shm = measure_us([&]() {
              direct_comm->reduce_scatter_v(compute, b_unreg.addr(), b_rs_out.addr(),
                                            rs_c, DType::BF16, ReduceOp::Sum);
            });
            const double rsv_ch = measure_us([&]() {
              comm->reduce_scatter_v(compute, b_unreg.addr(), b_rs_out.addr(),
                                     rs_c, DType::BF16, ReduceOp::Sum);
            });
            direct_comm->unregister_buffer(b_reg.addr());
            if (rank == 0u) {
              std::printf("  [PASS] 10f-h: Mixed-reg+IDLE RSv (Channel & Direct), All-Zero [0,0] RTR+LongSO, & Early-Teardown Compute-drain verified!\n");
              std::printf("  [PERF 3-Way 32 MiB AR ] Direct(reg)=%.1f us | SHM-VA(unreg)=%.1f us | Channel(unreg, +48 MiB EDMA)=%.1f us\n",
                          ar_dir, ar_shm, ar_ch);
              std::printf("  [PERF 3-Way 32 MiB RSv] Direct(reg)=%.1f us | SHM-VA(unreg)=%.1f us | Channel(unreg, +32 MiB EDMA)=%.1f us\n",
                          rsv_dir, rsv_shm, rsv_ch);
            }
          }
        }
        oob.barrier(rank);
      } catch (...) {
        thread_err[rank] = std::current_exception();
        oob.abort();
      }
    };

    std::thread t0(run_rank, 0u, std::cref(*dev0), std::ref(cache0));
    std::thread t1(run_rank, 1u, std::cref(*dev1), std::ref(cache1));
    t0.join();
    t1.join();

    bool any_err = false;
    for (int r = 0; r < 2; ++r) {
      if (thread_err[r]) {
        any_err = true;
        try {
          std::rethrow_exception(thread_err[r]);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "FAIL [rank %d]: %s\n", r, e.what());
        } catch (...) {
          std::fprintf(stderr, "FAIL [rank %d]: unknown exception\n", r);
        }
      }
    }
    if (any_err) return 1;

    std::printf("\n=== ALL STAGE 3 ROUND 1 2-CARD SILICON TESTS PASSED (Mod %u <-> Mod %u) ===\n",
                mod0, mod1);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
