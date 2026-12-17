// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gaudirt/gaudirt.hpp"
#include "gaudirt/profiler.hpp"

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

  // Test 3 (P1 #4): Physical queue exclusivity & public vs internal DMA isolation
  {
    auto expect_throw = [](auto&& fn, const char* label) -> bool {
      try {
        fn();
      } catch (const std::exception&) {
        return true;
      }
      printf("  FAIL: expected exception for %s\n", label);
      return false;
    };

    if (!expect_throw([&] { (void)dev->create_stream(StreamKind::DmaH2D, 1); },
                      "public DmaH2D index=1")) return 1;
    if (!expect_throw([&] { (void)dev->create_stream(StreamKind::DmaD2H, 1); },
                      "public DmaD2H index=1")) return 1;
    if (!expect_throw([&] { (void)dev->create_stream(StreamKind::DmaH2D, 0); },
                      "duplicate DmaH2D index=0")) return 1;
    if (!expect_throw([&] { (void)dev->create_stream(StreamKind::DmaD2H, 0); },
                      "duplicate DmaD2H index=0")) return 1;

    {
      auto c0 = dev->create_stream(StreamKind::Compute, 0);
      if (!expect_throw([&] { (void)dev->create_stream(StreamKind::Compute, 0); },
                        "duplicate Compute index=0")) return 1;
    }

    // Interleave public async DmaH2D(0) / DmaD2H(0) with Device internal copy_h2d/d2h (pdma_tx1/rx1)
    constexpr size_t kSz = 256 * 1024;
    auto h_pub_src = dev->alloc_host_pinned(kSz);
    auto h_pub_dst = dev->alloc_host_pinned(kSz);
    auto d_pub = dev->alloc_hbm(kSz, 256);
    auto d_sys = dev->alloc_hbm(kSz, 256);
    std::vector<uint32_t> sys_src(kSz / 4), sys_dst(kSz / 4, 0);
    auto* pub_src = static_cast<uint32_t*>(h_pub_src.host_ptr);
    auto* pub_dst = static_cast<uint32_t*>(h_pub_dst.host_ptr);
    for (size_t i = 0; i < kSz / 4; ++i) {
      pub_src[i] = static_cast<uint32_t>(0x11000000u ^ i);
      sys_src[i] = static_cast<uint32_t>(0x22000000u ^ (i * 17u));
      pub_dst[i] = 0;
    }

    tx.copy_h2d(d_pub.dev_addr, h_pub_src.dev_addr, kSz);
    dev->copy_h2d(d_sys.dev_addr, sys_src.data(), kSz);  // uses pdma_tx1 internally
    Event ev_pub = tx.record();
    rx.wait(ev_pub);
    rx.copy_d2h(h_pub_dst.dev_addr, d_pub.dev_addr, kSz);
    dev->copy_d2h(sys_dst.data(), d_sys.dev_addr, kSz);  // uses pdma_rx1 internally
    rx.sync();

    for (size_t i = 0; i < kSz / 4; ++i) {
      if (pub_dst[i] != pub_src[i] || sys_dst[i] != sys_src[i]) {
        printf("  FAIL: public/internal DMA interleave mismatch at %zu\n", i);
        return 1;
      }
    }
    printf("  PASS: Physical queue exclusivity + public(0)/internal(1) DMA interleaving BIT-EXACT!\n");
  }

  // Test 4 (P1 #5 + P1 #3): Move-safe Event & Stream destruction drains in-flight work
  {
    constexpr size_t kSz = 2 * 1024 * 1024;
    auto h_src = dev->alloc_host_pinned(kSz);
    auto d_dst = dev->alloc_hbm(kSz, 256);
    std::vector<uint32_t> check_buf(kSz / 4, 0);
    auto* src_u32 = static_cast<uint32_t*>(h_src.host_ptr);
    for (size_t i = 0; i < kSz / 4; ++i) {
      src_u32[i] = static_cast<uint32_t>(0x5A000000u ^ (i * 31u));
    }

    // 4a. Record event, MOVE the Stream while DMA is in-flight, sync through Event!
    tx.copy_h2d(d_dst.dev_addr, h_src.dev_addr, kSz);
    Event ev_moved = tx.record();
    Stream tx_moved = std::move(tx);
    if (!ev_moved.valid()) {
      printf("  FAIL: Event invalid after Stream move\n");
      return 1;
    }
    ev_moved.sync();
    dev->copy_d2h(check_buf.data(), d_dst.dev_addr, kSz);
    for (size_t i = 0; i < kSz / 4; ++i) {
      if (check_buf[i] != src_u32[i]) {
        printf("  FAIL: move-safe Event data mismatch at %zu\n", i);
        return 1;
      }
    }

    // 4b. Submit async DMA then immediately destroy Stream WITHOUT explicit sync():
    //     ~Stream() must drain to completion, and ev_after_dtor.sync() must be safe.
    for (size_t i = 0; i < kSz / 4; ++i) src_u32[i] ^= 0x00FF00FFu;
    Event ev_after_dtor;
    {
      Stream tx_scoped = std::move(tx_moved);
      tx_scoped.copy_h2d(d_dst.dev_addr, h_src.dev_addr, kSz);
      ev_after_dtor = tx_scoped.record();
    }  // ~Stream() drains here and releases pdma_tx0 slot
    ev_after_dtor.sync();

    dev->copy_d2h(check_buf.data(), d_dst.dev_addr, kSz);
    for (size_t i = 0; i < kSz / 4; ++i) {
      if (check_buf[i] != src_u32[i]) {
        printf("  FAIL: Stream destructor drain mismatch at %zu\n", i);
        return 1;
      }
    }

    // 4c. Verify physical queue slot was released and can be cleanly re-acquired!
    {
      auto tx_reborn = dev->create_stream(StreamKind::DmaH2D, 0);
      for (size_t i = 0; i < kSz / 4; ++i) src_u32[i] ^= 0x0F0F0F0Fu;
      tx_reborn.copy_h2d(d_dst.dev_addr, h_src.dev_addr, kSz);
      tx_reborn.sync();
      dev->copy_d2h(check_buf.data(), d_dst.dev_addr, kSz);
      for (size_t i = 0; i < kSz / 4; ++i) {
        if (check_buf[i] != src_u32[i]) {
          printf("  FAIL: Re-acquired DmaH2D(0) stream mismatch at %zu\n", i);
          return 1;
        }
      }
    }
    printf("  PASS: Move-safe Event + ~Stream() drain + queue re-acquisition BIT-EXACT!\n");
  }

  // Test 5: Asymmetric 32-bit memset_u32 lane regression (verifies both even & odd
  //         32-bit lanes across 64-bit PDMA beats on both HBM and 48 MiB SRAM).
  {
    constexpr size_t kSz = 64 * 1024;
    constexpr uint32_t kPatHbm  = 0x12345678u;
    constexpr uint32_t kPatSram = 0x9ABCDEF0u;
    auto d_buf = dev->alloc_hbm(kSz, 256);
    sram.reset();
    const SramSlice sram_buf = sram.alloc(kSz, 256);

    // 5a. Device::memset_u32 -> HBM
    dev->memset_u32(d_buf.dev_addr, kPatHbm, kSz);
    std::vector<uint32_t> host_chk(kSz / 4, 0);
    dev->copy_d2h(host_chk.data(), d_buf.dev_addr, kSz);
    for (size_t i = 0; i < host_chk.size(); ++i) {
      if (host_chk[i] != kPatHbm) {
        printf("  FAIL: Device::memset_u32 asymmetric mismatch at lane %zu: got=0x%08x exp=0x%08x\n",
               i, host_chk[i], kPatHbm);
        return 1;
      }
    }

    // 5b. Repeated Stream create/destroy (5x) + asymmetric Stream::memset_u32 -> SRAM -> HBM
    for (int iter = 0; iter < 5; ++iter) {
      const uint32_t pat = kPatSram ^ static_cast<uint32_t>(iter * 0x01010101u);
      auto tx_m = dev->create_stream(StreamKind::DmaH2D, 0);
      tx_m.memset_u32(sram_buf.addr, pat, kSz);
      tx_m.copy_d2d(d_buf.dev_addr, sram_buf.addr, kSz);
      tx_m.sync();
      dev->copy_d2h(host_chk.data(), d_buf.dev_addr, kSz);
      for (size_t i = 0; i < host_chk.size(); ++i) {
        if (host_chk[i] != pat) {
          printf("  FAIL: Stream::memset_u32 SRAM iter=%d mismatch at lane %zu: got=0x%08x exp=0x%08x\n",
                 iter, i, host_chk[i], pat);
          return 1;
        }
      }
    }
    printf("  PASS: Asymmetric memset_u32 (0x%08x / 0x%08x) + 5x DmaH2D(0) re-acquire BIT-EXACT!\n",
           kPatHbm, kPatSram);
  }

  // Test 6: Batched PDMA H2D & D2H (14 transfers > 3-bit batch_count max=7 in ONE CG barrier)
  {
    constexpr size_t kNumXfers = 14u;
    constexpr size_t kChunk = 256u;
    auto h_src = dev->alloc_host_pinned(kNumXfers * kChunk);
    auto h_dst = dev->alloc_host_pinned(kNumXfers * kChunk);
    auto d_hbm = dev->alloc_hbm(kNumXfers * kChunk, 256);
    std::memset(h_dst.host_ptr, 0, kNumXfers * kChunk);
    std::vector<Stream::PdmaCopyDesc> h2d_descs(kNumXfers), d2h_descs(kNumXfers);
    for (size_t i = 0; i < kNumXfers; ++i) {
      auto* p32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(h_src.host_ptr) + i * kChunk);
      for (size_t j = 0; j < kChunk / 4u; ++j) {
        p32[j] = static_cast<uint32_t>(0xB0000000u + (i << 16) + j);
      }
      h2d_descs[i] = Stream::PdmaCopyDesc{
          h_src.dev_addr + i * kChunk, d_hbm.dev_addr + i * kChunk, static_cast<uint32_t>(kChunk)};
      d2h_descs[i] = Stream::PdmaCopyDesc{
          d_hbm.dev_addr + i * kChunk, h_dst.dev_addr + i * kChunk, static_cast<uint32_t>(kChunk)};
    }
    auto tx_b = dev->create_stream(StreamKind::DmaH2D, 0);
    tx_b.copy_h2d_batch(h2d_descs.data(), h2d_descs.size());
    rx.wait(tx_b.record());
    rx.copy_d2h_batch(d2h_descs.data(), d2h_descs.size());
    rx.sync();
    for (size_t i = 0; i < kNumXfers * (kChunk / 4u); ++i) {
      const uint32_t got = static_cast<const uint32_t*>(h_dst.host_ptr)[i];
      const uint32_t exp = static_cast<const uint32_t*>(h_src.host_ptr)[i];
      if (got != exp) {
        printf("  FAIL: copy_h2d_batch/copy_d2h_batch mismatch at word %zu: got=0x%08x exp=0x%08x\n",
               i, got, exp);
        return 1;
      }
    }
    printf("  PASS: Batched PDMA copy_h2d_batch/copy_d2h_batch (%zu xfers, 1 CG barrier) BIT-EXACT!\n",
           kNumXfers);
  }

  // Test 6b (F3 / L0-03): Oversized PDMA batch (> 3,584 descs exceeding one 128 KiB CCB)
  {
    constexpr size_t kNumXfers = 4096u;
    constexpr size_t kChunk = 16u;
    auto h_src = dev->alloc_host_pinned(kNumXfers * kChunk);
    auto h_dst = dev->alloc_host_pinned(kNumXfers * kChunk);
    auto d_hbm = dev->alloc_hbm(kNumXfers * kChunk, 256);
    std::memset(h_dst.host_ptr, 0, kNumXfers * kChunk);
    std::vector<Stream::PdmaCopyDesc> h2d_descs(kNumXfers), d2h_descs(kNumXfers);
    for (size_t i = 0; i < kNumXfers; ++i) {
      auto* p32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(h_src.host_ptr) + i * kChunk);
      for (size_t j = 0; j < kChunk / 4u; ++j) {
        p32[j] = static_cast<uint32_t>(0xC3000000u ^ (i * 17u) ^ j);
      }
      // Permute destination order so every descriptor is genuinely copied independently.
      const size_t dst_i = (i * 257u + 13u) % kNumXfers;
      h2d_descs[i] = Stream::PdmaCopyDesc{
          h_src.dev_addr + i * kChunk, d_hbm.dev_addr + dst_i * kChunk,
          static_cast<uint32_t>(kChunk)};
      d2h_descs[i] = Stream::PdmaCopyDesc{
          d_hbm.dev_addr + dst_i * kChunk, h_dst.dev_addr + i * kChunk,
          static_cast<uint32_t>(kChunk)};
    }
    auto tx_big = dev->create_stream(StreamKind::DmaH2D, 0);
    tx_big.copy_h2d_batch(h2d_descs.data(), h2d_descs.size());
    rx.wait(tx_big.record());
    rx.copy_d2h_batch(d2h_descs.data(), d2h_descs.size());
    rx.sync();
    for (size_t i = 0; i < kNumXfers * (kChunk / 4u); ++i) {
      const uint32_t got = static_cast<const uint32_t*>(h_dst.host_ptr)[i];
      const uint32_t exp = static_cast<const uint32_t*>(h_src.host_ptr)[i];
      if (got != exp) {
        printf("  FAIL: 4096-desc PDMA batch mismatch at word %zu: got=0x%08x exp=0x%08x\n",
               i, got, exp);
        return 1;
      }
    }
    printf("  PASS: F3 oversized PDMA batch (%zu xfers > 128 KiB CCB) BIT-EXACT!\n", kNumXfers);
  }

  // Test 6c (F4 / L0-02 / P0-B): Cross-thread Event::is_complete()/sync() during Stream submit & destroy
  {
    constexpr size_t kSz = 1024u * 1024u;
    auto h_src = dev->alloc_host_pinned(kSz);
    auto d_dst = dev->alloc_hbm(kSz, 256);
    std::memset(h_src.host_ptr, 0x5A, kSz);
    for (int round = 0; round < 12; ++round) {
      Event ev;
      std::atomic<bool> ready{false};
      std::atomic<bool> obs_ok{false};
      std::thread obs([&]() {
        while (!ready.load(std::memory_order_acquire)) {}
        try {
          (void)ev.is_complete();
          ev.sync(5'000'000ULL);
          if (ev.is_complete()) obs_ok.store(true);
        } catch (...) {
          obs_ok.store(false);
        }
      });
      {
        auto tx_tmp = dev->create_stream(StreamKind::DmaH2D, 0);
        tx_tmp.copy_h2d(d_dst.dev_addr, h_src.dev_addr, kSz);
        tx_tmp.copy_h2d(d_dst.dev_addr, h_src.dev_addr, kSz);
        ev = tx_tmp.record();
        ready.store(true, std::memory_order_release);
        // Submit one more transfer on owning thread while observer polls/syncs `ev`,
        // then destroy `tx_tmp` (exercising Draining -> Completed transition).
        tx_tmp.copy_h2d(d_dst.dev_addr, h_src.dev_addr, kSz);
      }
      obs.join();
      if (!obs_ok.load()) {
        printf("  FAIL: F4 cross-thread Event poll/sync during Stream submit/destroy failed (round %d)\n",
               round);
        return 1;
      }
    }
    printf("  PASS: F4 cross-thread Event::is_complete()/sync() during Stream submit/destroy (12 rounds)!\n");
  }

  // Test 7: F1/F1.1 — memset_u32 4-byte alignment, strict Device::close() refusal/recovery/idempotency
  {
    auto d_chk = dev->alloc_hbm(256, 256);
    auto expect_throw = [](auto&& fn) -> bool {
      try {
        fn();
        return false;
      } catch (const std::exception&) {
        return true;
      }
    };
    if (!expect_throw([&] { dev->memset_u32(d_chk.dev_addr + 2u, 0u, 16u); }) ||
        !expect_throw([&] { dev->memset_u32(d_chk.dev_addr, 0u, 6u); })) {
      printf("  FAIL: memset_u32 accepted unaligned address or byte count\n");
      return 1;
    }
    // Refuses close while Buffer + Stream (rx) remain live; Device stays open and usable.
    if (!expect_throw([&] { dev->close(); }) || !dev->is_open()) {
      printf("  FAIL: Device::close() did not refuse while external handles were active\n");
      return 1;
    }
    dev->memset_u32(d_chk.dev_addr, 0xCAFEBABEu, 64u);
    uint32_t word = 0u;
    dev->copy_d2h(&word, d_chk.dev_addr, sizeof(word));
    if (word != 0xCAFEBABEu) {
      printf("  FAIL: Device unusable after refused close()\n");
      return 1;
    }
    // Also verify StreamProfiler lease blocks close().
    {
      Stream cs = dev->create_stream(StreamKind::Compute, 0u);
      StreamProfiler prof(*dev, cs);
      d_chk.reset();
      {
        Stream drop_tx = std::move(tx);
        Stream drop_rx = std::move(rx);
      }
      bool saw_prof = false;
      try {
        dev->close();
      } catch (const std::runtime_error& e) {
        saw_prof = std::string(e.what()).find("profilers=1") != std::string::npos;
      }
      if (!saw_prof || !dev->is_open()) {
        printf("  FAIL: Device::close() did not report active StreamProfiler\n");
        return 1;
      }
    }
    // All external handles destroyed -> close() succeeds, is idempotent, and rejects new ops.
    dev->close();
    if (dev->is_open()) {
      printf("  FAIL: Device still reports open after close()\n");
      return 1;
    }
    dev->close();  // idempotent
    uint64_t f = 0, t = 0;
    if (!expect_throw([&] { (void)dev->alloc_hbm(256); }) ||
        !expect_throw([&] { dev->mem_get_info(f, t); }) ||
        !expect_throw([&] { (void)dev->sram_arena(); }) ||
        !expect_throw([&] { dev->copy_h2d(0x1000, &word, sizeof(word)); })) {
      printf("  FAIL: closed Device accepted post-close operation\n");
      return 1;
    }
    printf("  PASS: F1/F1.1 memset_u32 alignment + strict Device::close() contract PASS!\n");
  }

  // Test 7: Reopen + Device::retire(Buffer/HostBuffer/HostMapping) + clean close + reopen on silicon.
  {
    auto dev2 = Device::open(mod_id);
    if (dev2->is_faulted() || dev2->is_close_unconfirmed()) {
      printf("  FAIL: freshly opened Device reported faulted/unconfirmed\n");
      return 1;
    }
    auto b = dev2->alloc_hbm(4096u, 256u);
    auto hb = dev2->alloc_host_pinned(4096u);
    alignas(4096) uint8_t user_buf[4096]{};
    auto hm = dev2->register_host_memory(user_buf, sizeof(user_buf));
    dev2->retire(std::move(b));
    dev2->retire(std::move(hb));
    dev2->retire(std::move(hm));
    if (b || hb || hm) {
      printf("  FAIL: Device::retire did not clear moved-from handles\n");
      return 1;
    }
    dev2->close();
    if (dev2->is_open() || dev2->is_close_unconfirmed()) {
      printf("  FAIL: Device::close after retire failed to confirm close\n");
      return 1;
    }
    // Verify device reopens cleanly and accepts HBM alloc after retire+close.
    auto dev3 = Device::open(mod_id);
    auto b3 = dev3->alloc_hbm(256u, 256u);
    b3.reset();
    dev3->close();
    printf("  PASS: Device::retire(Buffer/HostBuffer/HostMapping) + close + reopen PASS!\n");
  }

  printf("=== TEST 01 PASSED ===\n");
  return 0;
}
