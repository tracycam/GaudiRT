// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gaudirt/gaudirt.hpp"

using namespace gaudirt;

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    printf("Usage: %s <vec_add_f32.o> <bf16_scale_bias.o> [module_id]\n", argv[0]);
    return 2;
  }
  const std::string add_elf = argv[1];
  const std::string ep_elf = argv[2];
  const uint32_t mod_id =
      (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 2u;

  printf("=== Test 04: Zero-PDMA Eager Mode + Stream Capture + Hot Parameter Patching (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);
  auto k_add = TpcKernel::load(*dev, add_elf);
  auto k_ep = TpcKernel::load(*dev, ep_elf);

  // ---------------------------------------------------------------------------
  // Test A: Zero-PDMA Eager Mode (MME -> TPC back-to-back, NO capture, NO manual sync)
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t M = 128, N = 256, K = 128;
    std::vector<uint16_t> h_a(M * K), h_b(N * K), h_y(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_to_bf16(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 3) % 5) - 2) * 0.25f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(M * K * 2, 256);
    auto d_b = dev->alloc_hbm(N * K * 2, 256);
    auto d_mid = dev->alloc_hbm(M * N * 2, 256);
    auto d_y = dev->alloc_hbm(M * N * 2, 256);
    dev->copy_h2d(d_a.dev_addr, h_a.data(), M * K * 2);
    dev->copy_h2d(d_b.dev_addr, h_b.data(), N * K * 2);

    const float alpha = 2.0f, beta = 1.5f;
    TpcLaunchParams lp;
    lp.grid = {N / 128u, M, 1, 1, 1};
    lp.box  = {N / 128u, 6u, 1, 1, 1};
    lp.srfs = {SrfArg::f32(alpha), SrfArg::f32(beta)};

    // Pure Eager: sequential calls on same Stream are automatically FIFO-ordered!
    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/true});
    stream.tpc(k_ep,
               {TensorDesc::read(d_mid.dev_addr, DType::BF16, {N, M}),
                TensorDesc::write(d_y.dev_addr, DType::BF16, {N, M})},
               lp);
    stream.sync();

    dev->copy_d2h(h_y.data(), d_y.dev_addr, M * N * 2);
    double max_abs = 0.0;
    for (uint32_t r = 0; r < M; r += 7) {
      for (uint32_t c = 0; c < N; c += 13) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) acc += a_f32[r * K + k] * b_f32[c * K + k];
        double ref = acc * alpha + beta;
        max_abs = std::max(max_abs, std::fabs(bf16_to_f32(h_y[r * N + c]) - ref));
      }
    }
    printf("  Test A (Eager Zero-PDMA MME -> TPC): max_abs = %.5g %s\n",
           max_abs, max_abs < 0.25 ? "PASS!" : "FAIL!");
    if (max_abs >= 0.25) return 1;

    // Benchmark Eager ring dispatch across 160 launches (bursts of 16)
    constexpr uint32_t kCols = 4096, kRows = 24;
    auto ea = dev->alloc_hbm(kCols * kRows * 4, 256);
    auto eb = dev->alloc_hbm(kCols * kRows * 4, 256);
    auto ec = dev->alloc_hbm(kCols * kRows * 4, 256);
    TpcLaunchParams elp;
    elp.grid = {kCols / 64, kRows, 1, 1, 1};
    elp.box  = {kCols / 64, 1,     1, 1, 1};
    std::vector<TensorDesc> ets = {
        TensorDesc::read(ea.dev_addr, DType::FP32, {kCols, kRows}),
        TensorDesc::read(eb.dev_addr, DType::FP32, {kCols, kRows}),
        TensorDesc::write(ec.dev_addr, DType::FP32, {kCols, kRows}),
    };
    for (int i = 0; i < 8; ++i) stream.tpc(k_add, ets, elp);
    stream.sync();

    constexpr int kBurst = 16, kBursts = 10, kTotal = kBurst * kBursts;
    double sub_us_tot = 0.0, hw_us_tot = 0.0;
    for (int b = 0; b < kBursts; ++b) {
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBurst; ++i) stream.tpc(k_add, ets, elp);
      auto t_sub = std::chrono::steady_clock::now();
      stream.sync();
      auto t_done = std::chrono::steady_clock::now();
      sub_us_tot += std::chrono::duration<double, std::micro>(t_sub - t0).count();
      hw_us_tot += std::chrono::duration<double, std::micro>(t_done - t0).count();
    }
    printf("  Test A-PERF (Eager 24xTPC Zero-PDMA ring, %d ops): host submit = %.2f us/op, HW e2e = %.2f us/op\n",
           kTotal, sub_us_tot / kTotal, hw_us_tot / kTotal);
  }

  // ---------------------------------------------------------------------------
  // Test B: Zero-Recompile Hot Parameter Patching (set_addr + set_srf_f32)
  // Capture ONE 2-tile SRAM-ping-pong MME -> TPC graph with unbound x_ptr / y_ptr
  // and dynamic (alpha, beta), then execute 3 completely different buffer pairs &
  // scalar configs with ZERO recompilation!
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t kTiles = 2, kTileM = 256;
    constexpr uint32_t M = kTiles * kTileM, N = 512, K = 256;
    constexpr size_t kTileBytes = static_cast<size_t>(kTileM) * N * 2;

    auto d_b = dev->alloc_hbm(N * K * 2, 256);
    std::vector<uint16_t> h_b(N * K);
    std::vector<float> b_f32(N * K);
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 7 + 1) % 9) - 4) * 0.125f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }
    dev->copy_h2d(d_b.dev_addr, h_b.data(), N * K * 2);

    auto sram = dev->sram_arena();
    const SramSlice slot[2] = {sram.alloc(kTileBytes, 256), sram.alloc(kTileBytes, 256)};

    stream.begin_capture();
    AddrRef x_param = stream.param_addr();           // Unbound (0) -> must set_addr before launch!
    AddrRef y_param = stream.param_addr();           // Unbound (0)
    SrfArg alpha_param = stream.param_srf_f32(1.0f);
    SrfArg beta_param = stream.param_srf_f32(0.0f);

    for (uint32_t t = 0; t < kTiles; ++t) {
      const int64_t a_off = static_cast<int64_t>(t) * kTileM * K * 2;
      const int64_t y_off = static_cast<int64_t>(t) * kTileM * N * 2;
      stream.gemm({x_param + a_off, d_b.dev_addr, slot[t], kTileM, N, K,
                   DType::BF16, DType::BF16, /*trans_b=*/true});

      TpcLaunchParams lp;
      lp.grid = {N / 128u, kTileM, 1, 1, 1};
      lp.box  = {N / 128u, 11u,    1, 1, 1};
      lp.srfs = {alpha_param, beta_param};
      stream.tpc(k_ep,
                 {TensorDesc::read(slot[t], DType::BF16, {N, kTileM}),
                  TensorDesc::write(y_param + y_off, DType::BF16, {N, kTileM})},
                 lp);
    }
    auto exec = stream.end_capture();

    // Verify fail-fast when unbound PatchSlot is launched!
    bool threw_unbound = false;
    try {
      stream.launch(exec);
    } catch (const std::logic_error&) {
      threw_unbound = true;
    }
    if (!threw_unbound) {
      printf("  Test B FAIL: expected fail-fast exception on unbound PatchSlot!\n");
      return 1;
    }

    // Run 3 distinct (A_i, Y_i, alpha_i, beta_i) cases on the EXACT SAME compiled GraphExec!
    const float alphas[3] = {1.5f, -0.75f, 2.25f};
    const float betas[3] = {0.5f, 3.0f, -1.25f};
    for (int run = 0; run < 3; ++run) {
      auto d_a = dev->alloc_hbm(M * K * 2, 256);
      auto d_y = dev->alloc_hbm(M * N * 2, 256);
      std::vector<uint16_t> h_a(M * K), h_y(M * N, 0);
      std::vector<float> a_f32(M * K);
      for (size_t i = 0; i < h_a.size(); ++i) {
        int v = static_cast<int>((i * (5 + 2 * run) + run + 1) % 11) - 5;
        h_a[i] = f32_to_bf16(static_cast<float>(v) * 0.125f);
        a_f32[i] = bf16_to_f32(h_a[i]);
      }
      dev->copy_h2d(d_a.dev_addr, h_a.data(), M * K * 2);

      auto tp0 = std::chrono::steady_clock::now();
      exec.set_addr(x_param, d_a.dev_addr);
      exec.set_addr(y_param, d_y.dev_addr);
      exec.set_srf_f32(alpha_param, alphas[run]);
      exec.set_srf_f32(beta_param, betas[run]);
      auto tp1 = std::chrono::steady_clock::now();
      const double patch_ns =
          std::chrono::duration<double, std::nano>(tp1 - tp0).count();

      stream.launch(exec);
      stream.sync();

      dev->copy_d2h(h_y.data(), d_y.dev_addr, M * N * 2);
      double max_abs = 0.0, max_rel = 0.0;
      for (uint32_t r = 0; r < M; r += 19) {
        for (uint32_t c = 0; c < N; c += 23) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k) acc += a_f32[r * K + k] * b_f32[c * K + k];
          double ref = acc * alphas[run] + betas[run];
          double diff = std::fabs(bf16_to_f32(h_y[r * N + c]) - ref);
          max_abs = std::max(max_abs, diff);
          if (std::fabs(ref) > 1e-2) max_rel = std::max(max_rel, diff / std::fabs(ref));
        }
      }
      printf("  Test B run %d (patch=%.0f ns, alpha=%.2f, beta=%.2f): max_abs=%.5g, max_rel=%.5g %s\n",
             run, patch_ns, alphas[run], betas[run], max_abs, max_rel,
             max_rel < 0.015 ? "PASS!" : "FAIL!");
      if (max_rel >= 0.015) return 1;
    }
  }

  printf("=== TEST 04 PASSED ===\n");
  return 0;
}
