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

uint8_t make_fp8_143(bool neg, uint8_t exp4, uint8_t mant3) {
  return static_cast<uint8_t>(((neg ? 1u : 0u) << 7) | ((exp4 & 0xFu) << 3) | (mant3 & 0x7u));
}

float fp8_143_to_f32(uint8_t v, int bias = 7) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const int e = (v >> 3) & 0xFu;
  const int m = v & 0x7u;
  if (e == 0) return sign * std::ldexp(static_cast<float>(m) / 8.0f, 1 - bias);
  return sign * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - bias);
}

double check_gemm_ref(uint32_t M, uint32_t N, uint32_t K, bool trans_b,
                      const std::vector<float>& a_f32,
                      const std::vector<float>& b_f32,
                      const std::vector<float>& c_got,
                      float scale = 1.0f, float bias = 0.0f) {
  double max_abs = 0.0, max_rel = 0.0;
  std::vector<uint32_t> rows, cols;
  for (uint32_t r = 0; r < M; r += std::max(1u, M / 32u)) rows.push_back(r);
  rows.push_back(M - 1);
  if (M > 256) { rows.push_back(255); rows.push_back(256); }
  for (uint32_t c = 0; c < N; c += std::max(1u, N / 32u)) cols.push_back(c);
  cols.push_back(N - 1);
  if (N > 256) { cols.push_back(255); cols.push_back(256); }

  for (uint32_t r : rows) {
    for (uint32_t c : cols) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        const float av = a_f32[static_cast<size_t>(r) * K + k];
        const float bv = trans_b ? b_f32[static_cast<size_t>(c) * K + k]
                                 : b_f32[static_cast<size_t>(k) * N + c];
        acc += static_cast<double>(av) * static_cast<double>(bv);
      }
      const double ref = acc * scale + bias;
      const double got = c_got[static_cast<size_t>(r) * N + c];
      const double diff = std::fabs(got - ref);
      max_abs = std::max(max_abs, diff);
      if (std::fabs(ref) > 1e-3) max_rel = std::max(max_rel, diff / std::fabs(ref));
    }
  }
  printf("    max_abs=%.5g, max_rel=%.5g\n", max_abs, max_rel);
  return max_rel;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("Usage: %s <bf16_scale_bias.o> [module_id]\n", argv[0]);
    return 2;
  }
  const std::string epilogue_elf = argv[1];
  const uint32_t mod_id =
      (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : 2u;

  printf("=== Test 03: Bare-Metal MME (BF16 + IEEE FP8) + Auto-SOB SRAM Ping-Pong (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);
  auto k_epilogue = TpcKernel::load(*dev, epilogue_elf);

  // Test A: BF16 AB GEMM (512 x 1024 x 768)
  {
    constexpr uint32_t M = 512, N = 1024, K = 768;
    std::vector<uint16_t> h_a(M * K), h_b(K * N), h_c(M * N, 0xDEAD);
    std::vector<float> a_f32(M * K), b_f32(K * N), c_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 13 + 7) % 17) - 8) * 0.125f);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 29 + 3) % 19) - 9) * 0.125f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 2, 256);
    dev->copy_h2d(d_a.dev_addr, h_a.data(), h_a.size() * 2);
    dev->copy_h2d(d_b.dev_addr, h_b.data(), h_b.size() * 2);

    stream.begin_capture();
    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_c.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/false});
    auto graph = stream.end_capture();
    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_c.data(), d_c.dev_addr, h_c.size() * 2);
    for (size_t i = 0; i < c_f32.size(); ++i) c_f32[i] = bf16_to_f32(h_c[i]);
    printf("  Test A (BF16 AB 512x1024x768, 2xMME + A-SB reuse, %zu acts):\n",
           graph.num_mme_ops());
    if (check_gemm_ref(M, N, K, false, a_f32, b_f32, c_f32) > 0.015) return 1;
    printf("  Test A PASS!\n");
  }

  // Test B1: BF16 ABT -> FP32 (64 x 512 x 512)
  {
    constexpr uint32_t M = 64, N = 512, K = 512;
    std::vector<uint16_t> h_a(M * K), h_b(N * K);
    std::vector<float> a_f32(M * K), b_f32(N * K), h_c(M * N, -1.0f);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 11 + 5) % 15) - 7) * 0.125f);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 17 + 1) % 13) - 6) * 0.125f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }
    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 4, 256);
    dev->copy_h2d(d_a.dev_addr, h_a.data(), h_a.size() * 2);
    dev->copy_h2d(d_b.dev_addr, h_b.data(), h_b.size() * 2);

    stream.begin_capture();
    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_c.dev_addr, M, N, K,
                 DType::BF16, DType::FP32, /*trans_b=*/true});
    auto graph = stream.end_capture();
    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_c.data(), d_c.dev_addr, h_c.size() * 4);
    printf("  Test B1 (BF16 ABT -> FP32 64x512x512):\n");
    if (check_gemm_ref(M, N, K, true, a_f32, b_f32, h_c) > 0.005) return 1;
    printf("  Test B1 PASS!\n");
  }

  // Test B2: BF16 ABT large-K (256 x 1024 x 4096)
  {
    constexpr uint32_t M = 256, N = 1024, K = 4096;
    std::vector<uint16_t> h_a(M * K), h_b(N * K), h_c(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), c_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 7 + 3) % 9) - 4) * 0.0625f);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 19 + 5) % 11) - 5) * 0.0625f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }
    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 2, 256);
    dev->copy_h2d(d_a.dev_addr, h_a.data(), h_a.size() * 2);
    dev->copy_h2d(d_b.dev_addr, h_b.data(), h_b.size() * 2);

    stream.begin_capture();
    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_c.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/true});
    auto graph = stream.end_capture();
    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_c.data(), d_c.dev_addr, h_c.size() * 2);
    for (size_t i = 0; i < c_f32.size(); ++i) c_f32[i] = bf16_to_f32(h_c[i]);
    printf("  Test B2 (BF16 ABT large-K 256x1024x4096, no-SB N-loop):\n");
    if (check_gemm_ref(M, N, K, true, a_f32, b_f32, c_f32) > 0.015) return 1;
    printf("  Test B2 PASS!\n");
  }

  // Test C: Native IEEE FP8_143 (E4M3 bias 7) -> BF16 ABT GEMM (512 x 1024 x 768)
  {
    constexpr uint32_t M = 512, N = 1024, K = 768;
    std::vector<uint8_t> h_a(M * K), h_b(N * K);
    std::vector<uint16_t> h_c(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), c_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = make_fp8_143(((i * 5 + 1) % 3) == 0, static_cast<uint8_t>(4u + (i % 4u)),
                            static_cast<uint8_t>((i * 7) % 8u));
      a_f32[i] = fp8_143_to_f32(h_a[i], 7);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = make_fp8_143(((i * 11 + 2) % 2) == 0, static_cast<uint8_t>(4u + ((i * 3) % 4u)),
                            static_cast<uint8_t>((i * 5 + 1) % 8u));
      b_f32[i] = fp8_143_to_f32(h_b[i], 7);
    }
    auto d_a = dev->alloc_hbm(h_a.size(), 256);
    auto d_b = dev->alloc_hbm(h_b.size(), 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 2, 256);
    dev->copy_h2d(d_a.dev_addr, h_a.data(), h_a.size());
    dev->copy_h2d(d_b.dev_addr, h_b.data(), h_b.size());

    stream.begin_capture();
    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_c.dev_addr, M, N, K,
                 DType::FP8_143, DType::BF16, /*trans_b=*/true});
    auto graph = stream.end_capture();
    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_c.data(), d_c.dev_addr, h_c.size() * 2);
    for (size_t i = 0; i < c_f32.size(); ++i) c_f32[i] = bf16_to_f32(h_c[i]);
    printf("  Test C (Native IEEE FP8_143 E4M3 bias=7 ABT -> BF16 512x1024x768):\n");
    if (check_gemm_ref(M, N, K, true, a_f32, b_f32, c_f32) > 0.015) return 1;
    printf("  Test C PASS!\n");
  }

  // Test D: ZERO-HBM-SPILL 48 MiB SRAM Double-Buffered Ping-Pong — ZERO MANUAL SYNCS!
  // Straight-line CUDA-like loop; Graph automatically infers all 6 RAW (MME->TPC)
  // + 4 WAR (TPC->MME) = 10 hardware delta Virtual SOBs while overlapping disjoint slots!
  {
    constexpr uint32_t kTiles = 6;
    constexpr uint32_t kTileM = 256;
    constexpr uint32_t M = kTiles * kTileM;
    constexpr uint32_t N = 1024;
    constexpr uint32_t K = 512;
    constexpr size_t kTileBytes = static_cast<size_t>(kTileM) * N * 2;

    const float alpha = 1.75f, beta = -2.25f;
    std::vector<uint16_t> h_a(M * K), h_b(N * K), h_y(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), y_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 13 + 5) % 15) - 7) * 0.125f);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 23 + 3) % 17) - 8) * 0.125f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_y = dev->alloc_hbm(h_y.size() * 2, 256);
    dev->copy_h2d(d_a.dev_addr, h_a.data(), h_a.size() * 2);
    dev->copy_h2d(d_b.dev_addr, h_b.data(), h_b.size() * 2);

    auto sram = dev->sram_arena();
    const SramSlice sram_slot[2] = {sram.alloc(kTileBytes, 256),
                                    sram.alloc(kTileBytes, 256)};

    stream.begin_capture();
    for (uint32_t t = 0; t < kTiles; ++t) {
      const SramSlice slot = sram_slot[t & 1u];
      const uint64_t a_tile = d_a.dev_addr + static_cast<uint64_t>(t) * kTileM * K * 2;
      const uint64_t y_tile = d_y.dev_addr + static_cast<uint64_t>(t) * kTileM * N * 2;

      stream.gemm({a_tile, d_b.dev_addr, slot, kTileM, N, K,
                   DType::BF16, DType::BF16, /*trans_b=*/true});

      TpcLaunchParams lp;
      lp.grid = {N / 128u, kTileM, 1, 1, 1};
      lp.box  = {N / 128u, 11u,    1, 1, 1};
      lp.srfs = {SrfArg::f32(alpha), SrfArg::f32(beta)};
      stream.tpc(k_epilogue,
                 {TensorDesc::read(slot, DType::BF16, {N, kTileM}),
                  TensorDesc::write(y_tile, DType::BF16, {N, kTileM})},
                 lp);
    }
    auto graph = stream.end_capture();

    // Expected exact auto-inferred Virtual SOB waits: 6 RAW (MME->TPC) + 4 WAR (TPC->MME) = 10!
    if (graph.num_virtual_sob_waits() != 10u) {
      printf("  Test D FAIL: expected 10 auto Virtual SOB waits, got %zu\n",
             graph.num_virtual_sob_waits());
      return 1;
    }

    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_y.data(), d_y.dev_addr, h_y.size() * 2);
    for (size_t i = 0; i < y_f32.size(); ++i) y_f32[i] = bf16_to_f32(h_y[i]);

    printf("  Test D (ZERO-HBM-SPILL 48MB SRAM Ping-Pong, auto-SOB=%zu, %zu MME + %zu TPC ops):\n",
           graph.num_virtual_sob_waits(), graph.num_mme_ops(), graph.num_tpc_ops());
    if (check_gemm_ref(M, N, K, true, a_f32, b_f32, y_f32, alpha, beta) > 0.015) return 1;
    printf("  Test D PASS!\n");

    constexpr int kBurst = 32, kBursts = 10;
    for (int i = 0; i < 8; ++i) stream.launch(graph);
    stream.sync();
    double sub_us_tot = 0.0, hw_us_tot = 0.0;
    for (int b = 0; b < kBursts; ++b) {
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBurst; ++i) stream.launch(graph);
      auto t_sub = std::chrono::steady_clock::now();
      stream.sync();
      auto t_done = std::chrono::steady_clock::now();
      sub_us_tot += std::chrono::duration<double, std::micro>(t_sub - t0).count();
      hw_us_tot += std::chrono::duration<double, std::micro>(t_done - t0).count();
    }
    const int n_runs = kBurst * kBursts;
    printf("  Test D-PERF (%d launches, CG wrap stress): host submit = %.3f us/graph, HW e2e = %.2f us/graph\n",
           n_runs, sub_us_tot / n_runs, hw_us_tot / n_runs);
  }

  // Test E: Sustained Silicon TFLOPS Benchmark
  auto bench_tflops = [&](const char* label, DType dt_in, DType dt_out,
                          uint32_t M, uint32_t N, uint32_t K) {
    auto d_a = dev->alloc_hbm(static_cast<size_t>(M) * K * dtype_size(dt_in), 256);
    auto d_b = dev->alloc_hbm(static_cast<size_t>(N) * K * dtype_size(dt_in), 256);
    auto d_c = dev->alloc_hbm(static_cast<size_t>(M) * N * dtype_size(dt_out), 256);

    stream.begin_capture();
    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_c.dev_addr, M, N, K,
                 dt_in, dt_out, /*trans_b=*/true});
    auto graph = stream.end_capture();

    for (int i = 0; i < 4; ++i) stream.launch(graph);
    stream.sync();

    constexpr int kIters = 24;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) stream.launch(graph);
    auto t_sub = std::chrono::steady_clock::now();
    stream.sync();
    auto t1 = std::chrono::steady_clock::now();

    const double sub_us = std::chrono::duration<double, std::micro>(t_sub - t0).count() / kIters;
    const double hw_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const double tflops = (2.0 * M * N * K) / (hw_us * 1e6);
    printf("  Test E (%s %ux%ux%u): host submit = %.3f us, HW = %.2f us -> %.1f TFLOPS\n",
           label, M, N, K, sub_us, hw_us, tflops);
  };

  bench_tflops("BF16->BF16 ABT", DType::BF16, DType::BF16, 2048, 2048, 2048);
  bench_tflops("FP8_143->BF16 ABT", DType::FP8_143, DType::BF16, 2048, 2048, 2048);
  bench_tflops("FP8_143->BF16 ABT", DType::FP8_143, DType::BF16, 2048, 4096, 4096);

  printf("=== TEST 03 PASSED ===\n");
  return 0;
}
