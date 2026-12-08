// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gaudirt/gaudirt.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;

int main(int argc, char** argv) {
  if (argc < 3) {
    printf("Usage: %s <add_f32.o> <scale_f32.o> [module_id]\n", argv[0]);
    return 2;
  }
  const std::string add_elf = argv[1];
  const std::string scale_elf = argv[2];
  uint32_t mod_id = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 2u;

  printf("=== Test 02: 24x TPC + Auto Virtual SOB 48MB SRAM Chain (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);

  auto k_add = TpcKernel::load(*dev, add_elf);
  auto k_scale = TpcKernel::load(*dev, scale_elf);
  printf("Loaded TPC ELFs: add=%zu B (@0x%lx), scale=%zu B (@0x%lx)\n",
         k_add.code_size(), (unsigned long)k_add.code_addr(),
         k_scale.code_size(), (unsigned long)k_scale.code_addr());

  constexpr uint32_t kCols = 4096;
  constexpr uint32_t kRows = 24;
  constexpr size_t kElems = kCols * kRows;
  constexpr size_t kBytes = kElems * sizeof(float);

  std::vector<float> h_a(kElems), h_b(kElems), h_out(kElems, -999.0f), h_ref(kElems);
  for (size_t i = 0; i < kElems; ++i) {
    h_a[i] = static_cast<float>(static_cast<int>(i % 97) - 48) * 0.25f;
    h_b[i] = static_cast<float>(static_cast<int>(i % 53) - 26) * 0.5f;
  }

  auto d_a = dev->alloc_hbm(kBytes, 256);
  auto d_b = dev->alloc_hbm(kBytes, 256);
  auto d_out = dev->alloc_hbm(kBytes, 256);
  dev->copy_h2d(d_a.dev_addr, h_a.data(), kBytes);
  dev->copy_h2d(d_b.dev_addr, h_b.data(), kBytes);

  // --- Test A: Single 24x TPC kernel via Stream Capture ---
  {
    TpcLaunchParams lp;
    lp.grid = {kCols / 64, kRows, 1, 1, 1};
    lp.box  = {kCols / 64, 1,     1, 1, 1};

    stream.begin_capture();
    stream.tpc(k_add,
               {TensorDesc::read(d_a.dev_addr, DType::FP32, {kCols, kRows}),
                TensorDesc::read(d_b.dev_addr, DType::FP32, {kCols, kRows}),
                TensorDesc::write(d_out.dev_addr, DType::FP32, {kCols, kRows})},
               lp);
    auto graph = stream.end_capture();

    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_out.data(), d_out.dev_addr, kBytes);
    for (size_t i = 0; i < kElems; ++i) h_ref[i] = h_a[i] + h_b[i];
    size_t bad_idx = 0;
    const bool ok = gaudirt::test::check_exact_f32(
        h_out.data(), h_ref.data(), kElems, &bad_idx);
    if (!ok) {
      printf("  Test A FAIL at idx=%zu: got=%g expected=%g\n",
             bad_idx, h_out[bad_idx], h_ref[bad_idx]);
      return 1;
    }
    printf("  Test A (24x TPC HBM Add): %zu/%zu BIT-EXACT finite PASS!\n",
           kElems, kElems);
  }

  // --- Test B: 24xTPC -> 48MB SRAM -> Auto RAW Virtual SOB -> 24xTPC (ZERO manual sync!) ---
  {
    auto sram = dev->sram_arena();
    const SramSlice sram_mid = sram.alloc(kBytes, 256);

    TpcLaunchParams lp_add;
    lp_add.grid = {kCols / 64, kRows, 1, 1, 1};
    lp_add.box  = {kCols / 64, 1,     1, 1, 1};

    const float scale = 3.25f;
    TpcLaunchParams lp_scale;
    lp_scale.grid = {kCols / 64, kRows, 1, 1, 1};
    lp_scale.box  = {kCols / 64, 1,     1, 1, 1};
    lp_scale.srfs = {SrfArg::f32(scale)};

    stream.begin_capture();
    stream.tpc(k_add,
               {TensorDesc::read(d_a.dev_addr, DType::FP32, {kCols, kRows}),
                TensorDesc::read(d_b.dev_addr, DType::FP32, {kCols, kRows}),
                TensorDesc::write(sram_mid, DType::FP32, {kCols, kRows})},
               lp_add);
    stream.tpc(k_scale,
               {TensorDesc::read(sram_mid, DType::FP32, {kCols, kRows}),
                TensorDesc::write(d_out.dev_addr, DType::FP32, {kCols, kRows})},
               lp_scale);
    auto graph = stream.end_capture();

    if (graph.num_virtual_sob_waits() != 1u) {
      printf("  Test B FAIL: expected 1 auto Virtual SOB wait, got %zu\n",
             graph.num_virtual_sob_waits());
      return 1;
    }

    dev->memset_u32(d_out.dev_addr, 0, kBytes);
    stream.launch(graph);
    stream.sync();

    dev->copy_d2h(h_out.data(), d_out.dev_addr, kBytes);
    for (size_t i = 0; i < kElems; ++i) h_ref[i] = (h_a[i] + h_b[i]) * scale;
    size_t bad_idx = 0;
    const bool ok = gaudirt::test::check_exact_f32(
        h_out.data(), h_ref.data(), kElems, &bad_idx);
    if (!ok) {
      printf("  Test B FAIL at idx=%zu: got=%g expected=%g\n",
             bad_idx, h_out[bad_idx], h_ref[bad_idx]);
      return 1;
    }
    printf("  Test B (24x TPC -> 48MB SRAM 0x%lx -> Auto Virtual SOB (%zu) -> 24x TPC): %zu/%zu BIT-EXACT finite PASS!\n",
           (unsigned long)sram_mid.addr, graph.num_virtual_sob_waits(), kElems, kElems);

    // Test C: Benchmark 1024 launches (bursts of 32)
    constexpr int kBurst = 32;
    constexpr int kBursts = 32;
    constexpr int kTotal = kBurst * kBursts;
    for (int i = 0; i < 8; ++i) stream.launch(graph);
    stream.sync();

    double sub_us_tot = 0.0, e2e_us_tot = 0.0;
    for (int b = 0; b < kBursts; ++b) {
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBurst; ++i) stream.launch(graph);
      auto t_sub = std::chrono::steady_clock::now();
      stream.sync();
      auto t_done = std::chrono::steady_clock::now();
      sub_us_tot += std::chrono::duration<double, std::micro>(t_sub - t0).count();
      e2e_us_tot += std::chrono::duration<double, std::micro>(t_done - t0).count();
    }
    printf("  Test C (PERF 2-op 24xTPC SRAM GraphExec, %d launches): host submit = %.3f us/graph, HW e2e = %.3f us/graph\n",
           kTotal, sub_us_tot / kTotal, e2e_us_tot / kTotal);
  }

  printf("=== TEST 02 PASSED ===\n");
  return 0;
}
