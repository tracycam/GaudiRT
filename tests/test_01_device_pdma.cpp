// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gaudirt/gaudirt.hpp"

using namespace gaudirt;

int main(int argc, char** argv) {
  uint32_t mod_id = 2;
  if (argc > 1) mod_id = static_cast<uint32_t>(std::atoi(argv[1]));
  if (const char* env = std::getenv("GAUDIRT_TEST_MODULE")) {
    mod_id = static_cast<uint32_t>(std::atoi(env));
  }

  printf("=== Test 01: Bare-Metal Device + 48MB SRAM + Async PDMA (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  const auto& p = dev->props();
  printf("Device mod=%u: HBM=%.2f GiB, SRAM=%.2f MiB (@0x%lx), TPC=%u, MME=%u (comp=%u), EDMA=%u, RTR=%u, barrier=%u\n",
         p.module_id, p.dram_size / 1073741824.0, p.sram_size / 1048576.0,
         (unsigned long)p.sram_base, p.num_tpc, p.num_mme,
         p.num_mme_completions, p.num_edma, p.num_rotator, p.barrier_target_all);

  auto tx = dev->create_stream(StreamKind::DmaH2D);
  auto rx = dev->create_stream(StreamKind::DmaD2H);
  auto sram = dev->sram_arena();

  // Test 1: H2D -> HBM -> 48MB On-Chip SRAM -> HBM -> D2H bit-exact roundtrip
  const size_t sizes[] = {16 * 1024, 1024 * 1024, 16 * 1024 * 1024};
  for (size_t sz : sizes) {
    sram.reset();
    auto h_src = dev->alloc_host_pinned(sz);
    auto h_dst = dev->alloc_host_pinned(sz);
    auto d_hbm_a = dev->alloc_hbm(sz, 256);
    auto d_hbm_b = dev->alloc_hbm(sz, 256);
    const SramSlice sram_buf = sram.alloc(sz, 256);

    auto* src_u32 = static_cast<uint32_t*>(h_src.host_ptr);
    auto* dst_u32 = static_cast<uint32_t*>(h_dst.host_ptr);
    const size_t n = sz / sizeof(uint32_t);
    for (size_t i = 0; i < n; ++i) {
      src_u32[i] = static_cast<uint32_t>(0xA5000000u ^ (i * 2654435761u));
      dst_u32[i] = 0xDEADBEEFu;
    }

    tx.copy_h2d(d_hbm_a.dev_addr, h_src.dev_addr, sz);
    tx.copy_d2d(sram_buf.addr, d_hbm_a.dev_addr, sz);
    tx.copy_d2d(d_hbm_b.dev_addr, sram_buf.addr, sz);
    Event done_tx = tx.record();
    rx.wait(done_tx);
    rx.copy_d2h(h_dst.dev_addr, d_hbm_b.dev_addr, sz);
    rx.sync();

    size_t mismatches = 0;
    for (size_t i = 0; i < n; ++i) {
      if (dst_u32[i] != src_u32[i]) {
        if (mismatches < 4) {
          printf("  MISMATCH at %zu: got 0x%08x expected 0x%08x\n",
                 i, dst_u32[i], src_u32[i]);
        }
        ++mismatches;
      }
    }
    if (mismatches != 0) {
      printf("FAIL: size=%zu had %zu mismatches!\n", sz, mismatches);
      return 1;
    }
    printf("  PASS: Host -> HBM -> 48MB SRAM (0x%lx) -> HBM -> Host (%zu KiB) BIT-EXACT!\n",
           (unsigned long)sram_buf.addr, sz / 1024);
  }

  // Test 2: Pure CCB submit latency (burst=2 within pdma_tx sos_num=4)
  constexpr int kBurst = 2;
  constexpr int kBursts = 250;
  constexpr int kTotal = kBurst * kBursts;
  for (int b = 0; b < 8; ++b) {
    for (int i = 0; i < kBurst; ++i) tx.copy_h2d(0, 0, 0);
    tx.sync();
  }

  double sub_us_tot = 0.0, e2e_us_tot = 0.0;
  for (int b = 0; b < kBursts; ++b) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBurst; ++i) tx.copy_h2d(0, 0, 0);
    auto t_sub = std::chrono::steady_clock::now();
    tx.sync();
    auto t_done = std::chrono::steady_clock::now();
    sub_us_tot += std::chrono::duration<double, std::micro>(t_sub - t0).count();
    e2e_us_tot += std::chrono::duration<double, std::micro>(t_done - t0).count();
  }

  printf("  PERF: CCB submit = %.3f us/launch (%d ops), amortized HW e2e = %.3f us/op\n",
         sub_us_tot / kTotal, kTotal, e2e_us_tot / kTotal);

  printf("=== TEST 01 PASSED ===\n");
  return 0;
}
