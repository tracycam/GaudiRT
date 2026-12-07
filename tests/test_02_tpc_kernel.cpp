// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/tpc_elf.hpp"

using namespace gaudirt;

int main(int argc, char** argv) {
  if (argc < 3) {
    printf("Usage: %s <add_f32.o> <scale_f32.o> [module_id]\n", argv[0]);
    return 2;
  }
  const std::string add_elf = argv[1];
  const std::string scale_elf = argv[2];
  uint32_t mod_id = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 2u;

  printf("=== Gate 1: Zero-Synapse Bare-Metal 24x TPC + 48MB SRAM Chain (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  Stream tx(*dev, "pdma_tx0", "pdma_tx_completion_queue0");
  Stream rx(*dev, "pdma_rx0", "pdma_rx_completion_queue0");
  Stream compute(*dev, "compute0", "compute_completion_queue0");

  auto k_add = TpcKernel::load(*dev, tx, add_elf);
  auto k_scale = TpcKernel::load(*dev, tx, scale_elf);
  printf("Loaded TPC ELFs: add=%zu B (@0x%lx), scale=%zu B (@0x%lx)\n",
         k_add.code_size(), (unsigned long)k_add.code_addr(),
         k_scale.code_size(), (unsigned long)k_scale.code_addr());

  // 24 rows x 4096 floats = 98,304 floats = 384 KiB (uses ALL 24 TPC cores!)
  constexpr uint32_t kCols = 4096;  // 64 vectors of float64 per row
  constexpr uint32_t kRows = 24;
  constexpr size_t kElems = kCols * kRows;
  constexpr size_t kBytes = kElems * sizeof(float);

  auto h_a = dev->alloc_host_pinned(kBytes);
  auto h_b = dev->alloc_host_pinned(kBytes);
  auto h_out = dev->alloc_host_pinned(kBytes);

  auto* pa = static_cast<float*>(h_a.host_ptr);
  auto* pb = static_cast<float*>(h_b.host_ptr);
  auto* pout = static_cast<float*>(h_out.host_ptr);
  for (size_t i = 0; i < kElems; ++i) {
    pa[i] = static_cast<float>((i % 97) - 48) * 0.25f;
    pb[i] = static_cast<float>((i % 53) - 26) * 0.5f;
    pout[i] = -999.0f;
  }

  auto d_a = dev->alloc_hbm(kBytes, 256);
  auto d_b = dev->alloc_hbm(kBytes, 256);
  auto d_out = dev->alloc_hbm(kBytes, 256);

  tx.pdma_copy(h_a.dev_addr, d_a.dev_addr, kBytes, PDMA_DIR_HOST2DEV,
               SCAL_PDMA_TX_DATA_GROUP);
  tx.pdma_copy(h_b.dev_addr, d_b.dev_addr, kBytes, PDMA_DIR_HOST2DEV,
               SCAL_PDMA_TX_DATA_GROUP);
  tx.sync();

  // --- Test A: Single 24x TPC kernel in HBM: Out = A + B ---
  {
    GraphBuilder gb;
    TpcLaunchParams lp;
    lp.grid = {kCols / 64, kRows, 1, 1, 1};
    lp.box  = {kCols / 64, 1,     1, 1, 1};  // 24 boxes -> 1 box per TPC core!
    gb.add_tpc(k_add,
               {TensorDesc::contiguous(d_a.dev_addr, DType::FP32, {kCols, kRows}),
                TensorDesc::contiguous(d_b.dev_addr, DType::FP32, {kCols, kRows}),
                TensorDesc::contiguous(d_out.dev_addr, DType::FP32, {kCols, kRows})},
               lp);
    auto graph = gb.compile(*dev, tx);
    graph.launch(compute);
    compute.sync();

    rx.pdma_copy(d_out.dev_addr, h_out.dev_addr, kBytes, PDMA_DIR_DEV2HOST,
                 SCAL_PDMA_RX_GROUP);
    rx.sync();

    float max_diff = 0.0f;
    for (size_t i = 0; i < kElems; ++i) {
      max_diff = std::max(max_diff, std::fabs(pout[i] - (pa[i] + pb[i])));
    }
    printf("  Test A (24x TPC HBM Add): max_diff = %.6g %s\n",
           max_diff, max_diff == 0.0f ? "BIT-EXACT PASS!" : "FAIL!");
    if (max_diff != 0.0f) return 1;
  }

  // --- Test B: ZERO-HBM-SPILL 48 MiB SRAM CHAIN ---
  // Op 1: T_sram = A_hbm + B_hbm (writes directly to 48 MiB On-Chip SRAM!)
  // Op 2: waits on Hardware Virtual SOB -> Out_hbm = alpha * T_sram (reads SRAM!)
  {
    auto sram = dev->make_sram_arena();
    const uint64_t t_sram = sram.alloc(kBytes, 256);

    const float alpha = 3.5f;
    uint32_t alpha_bits = 0;
    std::memcpy(&alpha_bits, &alpha, sizeof(alpha));

    GraphBuilder gb;
    TpcLaunchParams lp1;
    lp1.grid = {kCols / 64, kRows, 1, 1, 1};
    lp1.box  = {kCols / 64, 1,     1, 1, 1};
    auto tok1 = gb.add_tpc(
        k_add,
        {TensorDesc::contiguous(d_a.dev_addr, DType::FP32, {kCols, kRows}),
         TensorDesc::contiguous(d_b.dev_addr, DType::FP32, {kCols, kRows}),
         TensorDesc::contiguous(t_sram, DType::FP32, {kCols, kRows})},
        lp1);

    TpcLaunchParams lp2;
    lp2.grid = {kCols / 64, kRows, 1, 1, 1};
    lp2.box  = {kCols / 64, 1,     1, 1, 1};
    lp2.srfs = {alpha_bits};
    gb.add_tpc(
        k_scale,
        {TensorDesc::contiguous(t_sram, DType::FP32, {kCols, kRows}),
         TensorDesc::contiguous(d_out.dev_addr, DType::FP32, {kCols, kRows})},
        lp2, tok1);

    auto graph = gb.compile(*dev, tx);
    std::memset(h_out.host_ptr, 0, kBytes);

    graph.launch(compute);
    compute.sync();

    rx.pdma_copy(d_out.dev_addr, h_out.dev_addr, kBytes, PDMA_DIR_DEV2HOST,
                 SCAL_PDMA_RX_GROUP);
    rx.sync();

    float max_diff = 0.0f;
    for (size_t i = 0; i < kElems; ++i) {
      const float ref = (pa[i] + pb[i]) * alpha;
      max_diff = std::max(max_diff, std::fabs(pout[i] - ref));
    }
    printf("  Test B (24x TPC -> 48MB SRAM 0x%lx -> Virtual SOB -> 24x TPC Scale, ZERO HBM spill): max_diff = %.6g %s\n",
           (unsigned long)t_sram, max_diff,
           max_diff == 0.0f ? "BIT-EXACT PASS!" : "FAIL!");
    if (max_diff != 0.0f) return 1;

    // --- Test C: Benchmark GraphExec::launch() host + hardware latency ---
    // Keep burst <= 64 to measure pure unblocked host CCB submission latency,
    // and repeat 16 bursts (= 1024 graph launches) for accurate HW e2e timing.
    constexpr int kWarmup = 16;
    constexpr int kBurst = 32;
    constexpr int kBursts = 32;
    for (int i = 0; i < kWarmup; ++i) graph.launch(compute);
    compute.sync();

    double total_sub_us = 0.0;
    double total_hw_us = 0.0;
    for (int b = 0; b < kBursts; ++b) {
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBurst; ++i) {
        graph.launch(compute);
      }
      auto t_sub = std::chrono::steady_clock::now();
      compute.sync();
      auto t_done = std::chrono::steady_clock::now();
      total_sub_us +=
          std::chrono::duration<double, std::micro>(t_sub - t0).count();
      total_hw_us +=
          std::chrono::duration<double, std::micro>(t_done - t0).count();
    }

    const int total_launches = kBurst * kBursts;
    const double sub_us = total_sub_us / total_launches;
    const double hw_us = total_hw_us / total_launches;
    printf("  Test C (PERF 2-op 24xTPC SRAM GraphExec, %d launches): host submit = %.3f us/graph, HW e2e = %.3f us/graph (384 KiB x2)\n",
           total_launches, sub_us, hw_us);
  }

  printf("=== GATE 1 PASSED ===\n");
  return 0;
}
