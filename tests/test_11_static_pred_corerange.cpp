// SPDX-License-Identifier: Apache-2.0
// Silicon hardware verification for D1.1 native L0 QMAN hardware predication
// (PACKET_LOAD_AND_EXE + Pitfall #24 pred[0..31]=0 restore) and TPC CoreRange
// sub-core partitioning across Eager, Graph Capture, and PatchSlot hot-rebind.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/tpc_elf.hpp"

using namespace gaudirt;

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

#define REQUIRE(cond)                                                              \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "FAIL at line " << __LINE__ << ": " #cond << std::endl;        \
      return 1;                                                                    \
    }                                                                              \
  } while (0)

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <vec_add_f32.o> <vec_scale_f32.o> [module_id]\n";
    return 1;
  }
  const std::string add_elf = argv[1];
  const std::string scale_elf = argv[2];
  const uint32_t mod_id = (argc >= 4) ? static_cast<uint32_t>(std::atoi(argv[3])) : 4u;

  auto dev = Device::open(mod_id);
  Stream s(*dev, StreamKind::Compute, 0);
  TpcKernel k_add = TpcKernel::load(*dev, add_elf);
  TpcKernel k_scale = TpcKernel::load(*dev, scale_elf);

  // Allocate two 256B-aligned predicate lines in HBM.
  Buffer pred_line_a = dev->alloc_hbm(256u, 256u);
  Buffer pred_line_b = dev->alloc_hbm(256u, 256u);
  auto write_pred_line = [&](const Buffer& buf, const std::vector<std::pair<uint32_t, int32_t>>& kvs) {
    std::array<int32_t, 64> line{};
    for (const auto& kv : kvs) line[kv.first] = kv.second;
    dev->copy_h2d(buf.dev_addr, line.data(), 256u);
  };

  // =========================================================================
  // Test 0 (Pitfall #36): Cold-Device Parameterized PatchSlot GraphExec FIRST
  //         MUST run BEFORE any prior MME operation so hardware MME descriptor
  //         registers start in fresh scal_init reset state!
  //         Covers BOTH 2-bucket ({1, 2}) and 4-bucket ({1, 2, 4, 8}) grouped
  //         MME with unbound capture-time PatchSlots (addr=0) -> all-skipped
  //         cold launch -> single-bucket active -> back to all-skipped -> eager.
  // =========================================================================
  {
    const uint32_t M = 32, N = 256, K = 128;
    Buffer ba = dev->alloc_hbm(8u * M * K * 2u, 256u);
    Buffer bb = dev->alloc_hbm(8u * N * K * 2u, 256u);
    Buffer bc = dev->alloc_hbm(8u * M * N * 4u, 256u);
    std::vector<uint16_t> ha(8u * M * K, f32_to_bf16(1.0f));
    std::vector<uint16_t> hb(8u * N * K, f32_to_bf16(0.25f));
    std::vector<float> h_sent(8u * M * N, -333.0f);
    dev->copy_h2d(ba.dev_addr, ha.data(), ha.size() * 2u);
    dev->copy_h2d(bb.dev_addr, hb.data(), hb.size() * 2u);
    dev->copy_h2d(bc.dev_addr, h_sent.data(), h_sent.size() * 4u);

    // 0a. COLD-DEVICE FIRST MME: 2-bucket ({1, 2}) parameterized PatchSlot GraphExec
    //     with capture-time addr=0 unbound PatchSlots, all predicates OFF!
    write_pred_line(pred_line_a, {{8u, 1}});
    const uint32_t bs[4] = {1u, 2u, 4u, 8u};
    {
      s.begin_capture();
      AddrRef pa = s.param_addr(0ull);
      AddrRef pb = s.param_addr(0ull);
      AddrRef pc = s.param_addr(0ull);
      for (uint32_t i = 0u; i < 2u; ++i) {
        GemmParams gp{};
        gp.addr_a = pa; gp.addr_b = pb; gp.addr_c = pc;
        gp.M = M; gp.N = N; gp.K = K; gp.batch = bs[i];
        gp.dtype_in = DType::BF16;
        gp.dtype_out = DType::FP32;
        gp.trans_b = true;
        gp.relu = true;
        gp.predicate = PredicateRef(pred_line_a.dev_addr, static_cast<uint8_t>(9u + i), 0u, 7u, 8u);
        s.gemm(gp);
      }
      GraphExec gx2 = s.end_capture();
      gx2.set_addr(pa, ba.dev_addr);
      gx2.set_addr(pb, bb.dev_addr);
      gx2.set_addr(pc, bc.dev_addr);
      s.launch(gx2);
      s.sync();
      std::vector<float> hc(8u * M * N, 0.0f);
      dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
      for (float v : hc) REQUIRE(v == -333.0f);

      // Activate bucket 1 (batch=2) -> first 2*M*N == 32.0f, tail untouched.
      write_pred_line(pred_line_a, {{7u, 1}, {10u, 1}});
      s.launch(gx2);
      s.sync();
      dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
      for (size_t i = 0u; i < 2u * M * N; ++i) REQUIRE(std::fabs(hc[i] - 32.0f) < 1e-3f);
      for (size_t i = 2u * M * N; i < 8u * M * N; ++i) REQUIRE(hc[i] == -333.0f);
    }

    // 0b. 4-bucket ({1, 2, 4, 8}) parameterized PatchSlot GraphExec (all-skipped -> bucket 2 -> all-skipped).
    dev->copy_h2d(bc.dev_addr, h_sent.data(), h_sent.size() * 4u);
    write_pred_line(pred_line_a, {{8u, 1}});
    {
      s.begin_capture();
      AddrRef pa = s.param_addr(0ull);
      AddrRef pb = s.param_addr(0ull);
      AddrRef pc = s.param_addr(0ull);
      for (uint32_t i = 0u; i < 4u; ++i) {
        GemmParams gp{};
        gp.addr_a = pa; gp.addr_b = pb; gp.addr_c = pc;
        gp.M = M; gp.N = N; gp.K = K; gp.batch = bs[i];
        gp.dtype_in = DType::BF16;
        gp.dtype_out = DType::FP32;
        gp.trans_b = true;
        gp.relu = true;
        gp.predicate = PredicateRef(pred_line_a.dev_addr, static_cast<uint8_t>(9u + i), 0u, 7u, 8u);
        s.gemm(gp);
      }
      GraphExec gx4 = s.end_capture();
      gx4.set_addr(pa, ba.dev_addr);
      gx4.set_addr(pb, bb.dev_addr);
      gx4.set_addr(pc, bc.dev_addr);
      s.launch(gx4);
      s.sync();
      std::vector<float> hc(8u * M * N, 0.0f);
      dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
      for (float v : hc) REQUIRE(v == -333.0f);

      write_pred_line(pred_line_a, {{7u, 1}, {11u, 1}});
      s.launch(gx4);
      s.sync();
      dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
      for (size_t i = 0u; i < 4u * M * N; ++i) REQUIRE(std::fabs(hc[i] - 32.0f) < 1e-3f);
      for (size_t i = 4u * M * N; i < 8u * M * N; ++i) REQUIRE(hc[i] == -333.0f);

      // Return to all-skipped after active bucket -> buffer stays unchanged.
      dev->copy_h2d(bc.dev_addr, h_sent.data(), h_sent.size() * 4u);
      write_pred_line(pred_line_a, {{8u, 1}});
      s.launch(gx4);
      s.sync();
      dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
      for (float v : hc) REQUIRE(v == -333.0f);
    }

    // 0c. Fixed-address eager all-skipped 4-bucket grouped MME + DISPATCH_BARRIER.
    s.run_batched([&] {
      for (uint32_t i = 0u; i < 4u; ++i) {
        GemmParams gp{};
        gp.addr_a = ba.dev_addr;
        gp.addr_b = bb.dev_addr;
        gp.addr_c = bc.dev_addr;
        gp.M = M; gp.N = N; gp.K = K; gp.batch = bs[i];
        gp.dtype_in = DType::BF16;
        gp.dtype_out = DType::FP32;
        gp.trans_b = true;
        gp.relu = true;
        gp.predicate = PredicateRef(pred_line_a.dev_addr, static_cast<uint8_t>(9u + i), 0u, 7u, 8u);
        s.gemm(gp);
      }
    });
    s.sync();
    std::vector<float> hc(8u * M * N, 0.0f);
    dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
    for (float v : hc) REQUIRE(v == -333.0f);
    std::cout << "[PASS] Test 0: Cold-device Pitfall #36 PatchSlot GraphExec first (2/4-bucket + eager)\n";
  }

  // =========================================================================
  // Test 1: Predicated MME GEMM (pred=0 skip vs pred=1 execute) + Skip Latency
  //         + Pitfall #24 subsequent Dynamic-WD MME/TPC integrity
  // =========================================================================
  {
    const uint32_t M = 128, N = 128, K = 128;
    Buffer ba = dev->alloc_hbm(M * K * 2u, 256u);
    Buffer bb = dev->alloc_hbm(K * N * 2u, 256u);
    Buffer bc = dev->alloc_hbm(M * N * 4u, 256u);
    std::vector<uint16_t> ha(M * K, f32_to_bf16(1.0f));
    std::vector<uint16_t> hb(K * N, f32_to_bf16(0.5f));
    std::vector<float> h_sentinel(M * N, -777.0f);
    dev->copy_h2d(ba.dev_addr, ha.data(), ha.size() * 2u);
    dev->copy_h2d(bb.dev_addr, hb.data(), hb.size() * 2u);
    dev->copy_h2d(bc.dev_addr, h_sentinel.data(), h_sentinel.size() * 4u);

    GemmParams gp{};
    gp.addr_a = ba.dev_addr;
    gp.addr_b = bb.dev_addr;
    gp.addr_c = bc.dev_addr;
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16;
    gp.dtype_out = DType::FP32;
    gp.predicate = PredicateRef(pred_line_a.dev_addr, 3u);

    // 1a. Eager pred=0 -> output MUST stay untouched (-777.0f)
    write_pred_line(pred_line_a, {{3u, 0}});
    s.gemm(gp);
    s.sync();
    std::vector<float> hc(M * N, 0.0f);
    dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
    for (float v : hc) REQUIRE(v == -777.0f);

    // 1b. Eager pred=1 -> output MUST equal K * 1.0 * 0.5 = 64.0f
    write_pred_line(pred_line_a, {{3u, 1}});
    s.gemm(gp);
    s.sync();
    dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
    for (float v : hc) REQUIRE(std::fabs(v - 64.0f) < 1e-3f);

    // 1c. Pitfall #24 recovery: normal Dynamic-WD MME + TPC right after predicated op!
    Buffer td_in = dev->alloc_hbm(64u * 12u * 4u, 256u);
    Buffer td_out = dev->alloc_hbm(64u * 12u * 4u, 256u);
    std::vector<float> htin(64u * 12u, 3.5f);
    dev->copy_h2d(td_in.dev_addr, htin.data(), htin.size() * 4u);
    TpcLaunchParams dyn_lp{};
    dyn_lp.grid = {1u, 12u, 1u, 1u, 1u};
    dyn_lp.box = {1u, 1u, 1u, 1u, 1u};
    dyn_lp.srfs = {SrfArg::f32(2.0f)};
    s.tpc(k_scale, {TensorDesc::read(td_in.dev_addr, DType::FP32, {64u, 12u}),
                    TensorDesc::write(td_out.dev_addr, DType::FP32, {64u, 12u})},
          dyn_lp);
    gp.predicate = PredicateRef{};  // unconditional Dynamic-WD MME
    dev->copy_h2d(bc.dev_addr, h_sentinel.data(), h_sentinel.size() * 4u);
    s.gemm(gp);
    s.sync();
    std::vector<float> htout(64u * 12u, 0.0f);
    dev->copy_d2h(htout.data(), td_out.dev_addr, htout.size() * 4u);
    for (float v : htout) REQUIRE(std::fabs(v - 7.0f) < 1e-5f);
    dev->copy_d2h(hc.data(), bc.dev_addr, hc.size() * 4u);
    for (float v : hc) REQUIRE(std::fabs(v - 64.0f) < 1e-3f);

    // 1d. Measure hardware skip vs execute for 8 disjoint 128x1024x4096 BF16->FP32 GEMMs
    //     (1 activation/GEMM -> all 8 pack into ONE 8191B Static-CQ sub-segment!).
    const uint32_t BM = 128, BN = 1024, BK = 4096;
    const size_t c_bytes = static_cast<size_t>(BM) * BN * 4u;
    Buffer big_a = dev->alloc_hbm(static_cast<size_t>(BM) * BK * 2u, 256u);
    Buffer big_b = dev->alloc_hbm(static_cast<size_t>(BK) * BN * 2u, 256u);
    Buffer big_c = dev->alloc_hbm(c_bytes * 8u, 256u);
    Graph g_skip;
    for (uint32_t i = 0; i < 8u; ++i) {
      GemmParams bg{};
      bg.addr_a = big_a.dev_addr;
      bg.addr_b = big_b.dev_addr;
      bg.addr_c = big_c.dev_addr + static_cast<uint64_t>(i) * c_bytes;
      bg.M = BM; bg.N = BN; bg.K = BK;
      bg.dtype_in = DType::BF16;
      bg.dtype_out = DType::FP32;
      bg.predicate = PredicateRef(pred_line_a.dev_addr, 3u);
      g_skip.add_gemm(bg);
    }
    GraphExec ex_skip = g_skip.compile(*dev);

    const int iters = 50;
    write_pred_line(pred_line_a, {{3u, 1}});
    ex_skip.launch(s);
    s.sync();
    auto t0_on = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ex_skip.launch(s);
    s.sync();
    auto t1_on = std::chrono::steady_clock::now();
    const double us_on = std::chrono::duration<double, std::micro>(t1_on - t0_on).count() / iters;

    write_pred_line(pred_line_a, {{3u, 0}});
    ex_skip.launch(s);
    s.sync();
    auto t0_off = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ex_skip.launch(s);
    s.sync();
    auto t1_off = std::chrono::steady_clock::now();
    const double us_off = std::chrono::duration<double, std::micro>(t1_off - t0_off).count() / iters;

    std::printf("[Test 1] 8x %ux%ux%u MME GEMMs: ON=%.2f us, OFF=%.2f us (%.2f us/GEMM, %.1fx skip speedup)\n",
                BM, BN, BK, us_on, us_off, us_off / 8.0, us_on / std::max(us_off, 1e-6));
    REQUIRE(us_off < 25.0);
    REQUIRE(us_on > us_off * 4.0);
  }

  // =========================================================================
  // Test 2: Captured Graph with PatchSlot (PredicateRef::line + Tensor + SRF)
  //         + Concurrent CoreRange{0,12} || CoreRange{12,24} + MME in 1 segment
  // =========================================================================
  {
    const uint32_t R = 12u, C = 64u;
    const size_t n = R * C;
    Buffer x1 = dev->alloc_hbm(n * 4u, 256u);
    Buffer x2 = dev->alloc_hbm(n * 4u, 256u);
    Buffer y1 = dev->alloc_hbm(n * 4u, 256u);
    Buffer y2 = dev->alloc_hbm(n * 4u, 256u);
    Buffer z1 = dev->alloc_hbm(n * 4u, 256u);
    Buffer ma = dev->alloc_hbm(128u * 128u * 2u, 256u);
    Buffer mb = dev->alloc_hbm(128u * 128u * 2u, 256u);
    Buffer mc = dev->alloc_hbm(128u * 128u * 4u, 256u);

    std::vector<float> hx1(n, 2.0f), hx2(n, 5.0f), hzero(n, -99.0f);
    std::vector<uint16_t> hma(128u * 128u, f32_to_bf16(1.0f));
    std::vector<uint16_t> hmb(128u * 128u, f32_to_bf16(0.25f));
    std::vector<float> hmc_init(128u * 128u, -55.0f);
    dev->copy_h2d(x1.dev_addr, hx1.data(), n * 4u);
    dev->copy_h2d(x2.dev_addr, hx2.data(), n * 4u);
    dev->copy_h2d(ma.dev_addr, hma.data(), hma.size() * 2u);
    dev->copy_h2d(mb.dev_addr, hmb.data(), hmb.size() * 2u);

    s.begin_capture();
    AddrRef p_pred = s.param_addr(pred_line_a.dev_addr);
    AddrRef p_out1 = s.param_addr(y1.dev_addr);
    SrfArg p_alpha = s.param_srf_f32(3.0f);

    // Concurrent in ONE Static-CQ sub-segment:
    //   - CoreRange{0,12} pred=3: p_out1 = p_alpha * x1
    //   - CoreRange{12,24} pred=4: y2 = x1 + x2
    //   - MME pred=5: mc = ma @ mb (= 32.0f)
    {
      TpcLaunchParams lp1{};
      lp1.grid = {1u, R, 1u, 1u, 1u};
      lp1.box = {1u, 1u, 1u, 1u, 1u};
      lp1.srfs = {p_alpha};
      lp1.core_range = CoreRange(0u, 12u);
      lp1.predicate = PredicateRef(p_pred, 3u);
      s.tpc(k_scale, {TensorDesc::read(x1.dev_addr, DType::FP32, {C, R}),
                      TensorDesc::write(p_out1, DType::FP32, {C, R})},
            lp1);
    }
    {
      TpcLaunchParams lp2{};
      lp2.grid = {1u, R, 1u, 1u, 1u};
      lp2.box = {1u, 1u, 1u, 1u, 1u};
      lp2.core_range = CoreRange(12u, 24u);
      lp2.predicate = PredicateRef(p_pred, 4u);
      s.tpc(k_add, {TensorDesc::read(x1.dev_addr, DType::FP32, {C, R}),
                    TensorDesc::read(x2.dev_addr, DType::FP32, {C, R}),
                    TensorDesc::write(y2.dev_addr, DType::FP32, {C, R})},
            lp2);
    }
    {
      GemmParams gp{};
      gp.addr_a = ma.dev_addr;
      gp.addr_b = mb.dev_addr;
      gp.addr_c = mc.dev_addr;
      gp.M = 128; gp.N = 128; gp.K = 128;
      gp.dtype_in = DType::BF16;
      gp.dtype_out = DType::FP32;
      gp.predicate = PredicateRef(p_pred, 5u);
      s.gemm(gp);
    }
    GraphExec ex = s.end_capture();

    // Replay A: pred_line_a = {3:1, 4:0, 5:1}, p_out1 = y1, alpha = 3.0
    write_pred_line(pred_line_a, {{3u, 1}, {4u, 0}, {5u, 1}});
    dev->copy_h2d(y1.dev_addr, hzero.data(), n * 4u);
    dev->copy_h2d(y2.dev_addr, hzero.data(), n * 4u);
    dev->copy_h2d(mc.dev_addr, hmc_init.data(), hmc_init.size() * 4u);
    ex.launch(s);
    s.sync();

    std::vector<float> got(n), got_m(128u * 128u);
    dev->copy_d2h(got.data(), y1.dev_addr, n * 4u);
    for (float v : got) REQUIRE(std::fabs(v - 6.0f) < 1e-5f);
    dev->copy_d2h(got.data(), y2.dev_addr, n * 4u);
    for (float v : got) REQUIRE(v == -99.0f);  // pred=4 skipped!
    dev->copy_d2h(got_m.data(), mc.dev_addr, got_m.size() * 4u);
    for (float v : got_m) REQUIRE(std::fabs(v - 32.0f) < 1e-3f);

    // Replay B: hot-rebind predicate line -> pred_line_b = {3:1, 4:1, 5:0}, p_out1 -> z1, alpha -> 4.5
    write_pred_line(pred_line_b, {{3u, 1}, {4u, 1}, {5u, 0}});
    dev->copy_h2d(z1.dev_addr, hzero.data(), n * 4u);
    dev->copy_h2d(y2.dev_addr, hzero.data(), n * 4u);
    dev->copy_h2d(mc.dev_addr, hmc_init.data(), hmc_init.size() * 4u);
    ex.set_addr(p_pred, pred_line_b.dev_addr);
    ex.set_addr(p_out1, z1.dev_addr);
    ex.set_srf_f32(p_alpha, 4.5f);
    ex.launch(s);
    s.sync();

    dev->copy_d2h(got.data(), z1.dev_addr, n * 4u);
    for (float v : got) REQUIRE(std::fabs(v - 9.0f) < 1e-5f);
    dev->copy_d2h(got.data(), y2.dev_addr, n * 4u);
    for (float v : got) REQUIRE(std::fabs(v - 7.0f) < 1e-5f);
    dev->copy_d2h(got_m.data(), mc.dev_addr, got_m.size() * 4u);
    for (float v : got_m) REQUIRE(v == -55.0f);  // pred=5 skipped!
    std::printf("[Test 2] PatchSlot (pred_line + tensor + SRF) + CoreRange{0,12}||{12,24}||MME PASS\n");
  }

  // =========================================================================
  // Test 3: Dynamic-WD TPC producer writes SRAM predicate line ->
  //         Static-CQ predicated MME consumer -> Dynamic-WD TPC consumer
  //         inside ONE captured GraphExec (zero host sync!)
  // =========================================================================
  {
    SramArena sram = dev->sram_arena();
    SramSlice sram_pred = sram.alloc(256u, 256u);
    SramSlice sram_c = sram.alloc(128u * 128u * 4u, 256u);

    Buffer src_pred_hi = dev->alloc_hbm(256u, 256u);
    Buffer src_pred_lo = dev->alloc_hbm(256u, 256u);
    Buffer ma = dev->alloc_hbm(128u * 128u * 2u, 256u);
    Buffer mb = dev->alloc_hbm(128u * 128u * 2u, 256u);
    Buffer out_hbm = dev->alloc_hbm(128u * 128u * 4u, 256u);

    // Note: vec_scale_f32 treats data as FP32; bit pattern of 1.0f has bit0=0, while
    // 0.0f has bit0=0 and we want exact int32 bit0=1 vs 0 -> use edma_copy into SRAM pred line!
    write_pred_line(src_pred_hi, {{3u, 1}});
    write_pred_line(src_pred_lo, {{3u, 0}});
    std::vector<uint16_t> hma(128u * 128u, f32_to_bf16(2.0f));
    std::vector<uint16_t> hmb(128u * 128u, f32_to_bf16(0.5f));
    dev->copy_h2d(ma.dev_addr, hma.data(), hma.size() * 2u);
    dev->copy_h2d(mb.dev_addr, hmb.data(), hmb.size() * 2u);

    s.begin_capture();
    AddrRef p_src_pred = s.param_addr(src_pred_hi.dev_addr);
    // Stage 1 (Dynamic-WD Compute segment): copy runtime predicate line into SRAM!
    s.edma_copy(sram_pred, p_src_pred, 256u);
    // Stage 2 (Static-CQ PredicatedCompute segment): predicated MME -> SRAM sram_c
    {
      GemmParams gp{};
      gp.addr_a = ma.dev_addr;
      gp.addr_b = mb.dev_addr;
      gp.addr_c = sram_c;
      gp.M = 128; gp.N = 128; gp.K = 128;
      gp.dtype_in = DType::BF16;
      gp.dtype_out = DType::FP32;
      gp.predicate = PredicateRef(sram_pred, 3u);
      s.gemm(gp);
    }
    // Stage 3 (Dynamic-WD Compute segment): scale sram_c by 2.0 -> out_hbm
    {
      TpcLaunchParams lp{};
      lp.grid = {2u, 128u, 1u, 1u, 1u};
      lp.box = {2u, 6u, 1u, 1u, 1u};
      lp.srfs = {SrfArg::f32(2.0f)};
      s.tpc(k_scale, {TensorDesc::read(sram_c, DType::FP32, {128u, 128u}),
                      TensorDesc::write(out_hbm.dev_addr, DType::FP32, {128u, 128u})},
            lp);
    }
    GraphExec ex = s.end_capture();

    // First run with pred=1 -> sram_c = 128.0 -> out_hbm = 256.0
    ex.set_addr(p_src_pred, src_pred_hi.dev_addr);
    ex.launch(s);
    s.sync();
    std::vector<float> got(128u * 128u, 0.0f);
    dev->copy_d2h(got.data(), out_hbm.dev_addr, got.size() * 4u);
    for (float v : got) REQUIRE(std::fabs(v - 256.0f) < 1e-2f);

    // Overwrite sram_c with 10.0f, then replay with pred=0 -> MME skipped -> out_hbm = 20.0f!
    std::vector<float> h10(128u * 128u, 10.0f);
    dev->copy_h2d(sram_c.addr, h10.data(), h10.size() * 4u);
    ex.set_addr(p_src_pred, src_pred_lo.dev_addr);
    ex.launch(s);
    s.sync();
    dev->copy_d2h(got.data(), out_hbm.dev_addr, got.size() * 4u);
    for (float v : got) REQUIRE(std::fabs(v - 20.0f) < 1e-3f);
    std::printf("[Test 3] Dynamic-WD -> SRAM PredLine -> Static-CQ MME -> Dynamic-WD TPC PASS\n");
  }

  // =========================================================================
  // Test 4: 32-stage Pipelined Double-Buffered TPC -> MME -> TPC in ONE Epoch
  //         via Inline QMAN SOB/Monitor Fences + Complement Predicates + Multi-Chunk
  // =========================================================================
  {
    constexpr uint32_t kStages = 32u;
    constexpr uint32_t M = 128u, N = 128u, K = 128u;
    constexpr size_t ab_bytes = M * K * 2u;   // 32 KiB BF16
    constexpr size_t c_bytes = M * N * 4u;    // 64 KiB FP32
    // 3 predicate lines (14 pairs per 256B line => up to 42 stages).
    Buffer pred_lines = dev->alloc_hbm(3u * 256u, 256u);
    Buffer a_buf = dev->alloc_hbm(ab_bytes, 256u);
    Buffer b_buf = dev->alloc_hbm(ab_bytes, 256u);
    Buffer out_buf = dev->alloc_hbm(static_cast<size_t>(kStages) * c_bytes, 256u);

    // Double-buffered SRAM slots for A_scaled[2] (BF16? use FP32 scale -> MME reads a_buf,
    // writes c_sram[sl] -> TPC vec_scale scales c_sram[sl] -> out_buf[t], plus TPC pre-op
    // writes sram_tmp[sl] -> TPC post-op adds sram_tmp[sl] + c_sram[sl] -> out_buf[t]!).
    const uint64_t sram_base = dev->props().sram_base;
    const AddrRef sram_c0(sram_base + 0x100000ull);
    const AddrRef sram_c1(sram_base + 0x120000ull);
    const AddrRef sram_t0(sram_base + 0x140000ull);
    const AddrRef sram_t1(sram_base + 0x160000ull);
    Buffer dummy_in = dev->alloc_hbm(c_bytes, 256u);
    std::vector<uint16_t> ha(M * K, f32_to_bf16(1.0f));
    std::vector<uint16_t> hb(K * N, f32_to_bf16(0.5f));  // A @ B = 64.0f everywhere
    std::vector<float> hd(M * N, 1.0f);
    dev->copy_h2d(a_buf.dev_addr, ha.data(), ab_bytes);
    dev->copy_h2d(b_buf.dev_addr, hb.data(), ab_bytes);
    dev->copy_h2d(dummy_in.dev_addr, hd.data(), c_bytes);

    auto set_stage_mask = [&](const std::vector<bool>& active) {
      std::array<int32_t, 3u * 64u> lines{};
      for (uint32_t t = 0u; t < kStages; ++t) {
        const uint32_t li = t / 14u;
        const uint32_t pid = 3u + 2u * (t % 14u);
        lines[li * 64u + pid] = active[t] ? 1 : 0;
        lines[li * 64u + pid + 1u] = active[t] ? 0 : 1;  // exact complement!
      }
      dev->copy_h2d(pred_lines.dev_addr, lines.data(), lines.size() * sizeof(int32_t));
    };

    Graph g_pipe;
    for (uint32_t t = 0u; t < kStages; ++t) {
      const uint32_t li = t / 14u;
      const uint8_t pid = static_cast<uint8_t>(3u + 2u * (t % 14u));
      const PredicateRef pr(pred_lines.dev_addr + static_cast<uint64_t>(li) * 256ull,
                            pid, static_cast<uint8_t>(pid + 1u));
      const AddrRef s_c = (t % 2u == 0u) ? sram_c0 : sram_c1;
      const AddrRef s_t = (t % 2u == 0u) ? sram_t0 : sram_t1;
      const AddrRef dst_t(out_buf.dev_addr + static_cast<uint64_t>(t) * c_bytes);

      // Stage t.1 (TPC, 24 cores): sram_t[sl] = dummy_in * float(t + 1)
      {
        TpcLaunchParams lp{};
        lp.grid = {2u, 128u, 1u, 1u, 1u};
        lp.box = {2u, 6u, 1u, 1u, 1u};
        lp.srfs = {SrfArg::f32(static_cast<float>(t + 1u))};
        lp.predicate = pr;
        g_pipe.add_tpc(k_scale, {TensorDesc::read(dummy_in.dev_addr, DType::FP32, {128u, 128u}),
                                 TensorDesc::write(s_t, DType::FP32, {128u, 128u})}, lp);
      }
      // Stage t.2 (MME): sram_c[sl] = a_buf @ b_buf (= 64.0f)
      {
        GemmParams gp{};
        gp.addr_a = a_buf.dev_addr;
        gp.addr_b = b_buf.dev_addr;
        gp.addr_c = s_c;
        gp.M = M; gp.N = N; gp.K = K;
        gp.dtype_in = DType::BF16;
        gp.dtype_out = DType::FP32;
        gp.predicate = pr;
        g_pipe.add_gemm(gp);
      }
      // Stage t.3 (TPC, 24 cores): out_buf[t] = sram_c[sl] + sram_t[sl] (= 64 + t + 1)
      // Depends on BOTH t.1 (TPC -> TPC inline fence) and t.2 (MME -> TPC inline fence)!
      // Next stage t+2 reuses sram_t[sl] & sram_c[sl] (WAR inline fence across comp_pred)!
      {
        TpcLaunchParams lp{};
        lp.grid = {2u, 128u, 1u, 1u, 1u};
        lp.box = {2u, 6u, 1u, 1u, 1u};
        lp.predicate = pr;
        g_pipe.add_tpc(k_add, {TensorDesc::read(s_c, DType::FP32, {128u, 128u}),
                               TensorDesc::read(s_t, DType::FP32, {128u, 128u}),
                               TensorDesc::write(dst_t, DType::FP32, {128u, 128u})}, lp);
      }
    }
    GraphExec ex_pipe = g_pipe.compile(*dev);

    auto verify_mask = [&](const std::vector<bool>& active, const char* tag) {
      std::vector<float> sentinel(static_cast<size_t>(kStages) * M * N, -777.0f);
      dev->copy_h2d(out_buf.dev_addr, sentinel.data(), sentinel.size() * 4u);
      set_stage_mask(active);
      ex_pipe.launch(s);
      s.sync();
      std::vector<float> got(static_cast<size_t>(kStages) * M * N, 0.0f);
      dev->copy_d2h(got.data(), out_buf.dev_addr, got.size() * 4u);
      for (uint32_t t = 0u; t < kStages; ++t) {
        const float exp = active[t] ? (64.0f + static_cast<float>(t + 1u)) : -777.0f;
        const size_t base = static_cast<size_t>(t) * M * N;
        for (size_t idx : {size_t(0), size_t(127), size_t(M * N / 2), size_t(M * N - 1)}) {
          if (std::fabs(got[base + idx] - exp) > 1e-2f) {
            std::fprintf(stderr, "Test 4 [%s] stage=%u idx=%zu got=%.3f exp=%.3f\n",
                         tag, t, idx, got[base + idx], exp);
            std::exit(1);
          }
        }
      }
    };

    // 4a. All 32 stages ON
    verify_mask(std::vector<bool>(kStages, true), "all-ON");
    // 4b. Prefix [0..3] ON, [4..31] OFF
    {
      std::vector<bool> m(kStages, false);
      for (uint32_t t = 0u; t < 4u; ++t) m[t] = true;
      verify_mask(m, "prefix-4");
    }
    // 4c. Arbitrary sparse subset {1, 7, 19, 30} ON (non-monotone comp_pred invariant!)
    {
      std::vector<bool> m(kStages, false);
      m[1] = m[7] = m[19] = m[30] = true;
      verify_mask(m, "sparse-{1,7,19,30}");
    }
    // 4d. All 32 stages OFF
    verify_mask(std::vector<bool>(kStages, false), "all-OFF");

    // 4e. Measure 32-stage all-ON vs all-OFF skip latency (1 epoch, multi-chunk inline fences!)
    const int reps = 40;
    set_stage_mask(std::vector<bool>(kStages, true));
    ex_pipe.launch(s); s.sync();
    auto t0_on = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) ex_pipe.launch(s);
    s.sync();
    auto t1_on = std::chrono::steady_clock::now();
    const double us_on = std::chrono::duration<double, std::micro>(t1_on - t0_on).count() / reps;

    set_stage_mask(std::vector<bool>(kStages, false));
    ex_pipe.launch(s); s.sync();
    auto t0_off = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) ex_pipe.launch(s);
    s.sync();
    auto t1_off = std::chrono::steady_clock::now();
    const double us_off = std::chrono::duration<double, std::micro>(t1_off - t0_off).count() / reps;

    std::printf("[Test 4] 32-stage (96-op) TPC->MME->TPC inline-fenced pipeline: ON=%.2f us, OFF=%.2f us (%.2f us/stage, %.1fx skip speedup)\n",
                us_on, us_off, us_off / static_cast<double>(kStages), us_on / std::max(us_off, 1e-6));
    REQUIRE(us_off < 80.0);
    REQUIRE(us_on > us_off * 2.0);

    // 4f. Dynamic-WD recovery check right after multi-chunk inline-fenced Static-CQ!
    {
      TpcLaunchParams lp{};
      lp.grid = {2u, 128u, 1u, 1u, 1u};
      lp.box = {2u, 6u, 1u, 1u, 1u};
      lp.srfs = {SrfArg::f32(3.0f)};
      s.tpc(k_scale, {TensorDesc::read(dummy_in.dev_addr, DType::FP32, {128u, 128u}),
                      TensorDesc::write(out_buf.dev_addr, DType::FP32, {128u, 128u})}, lp);
      s.sync();
      std::vector<float> rec(M * N, 0.0f);
      dev->copy_d2h(rec.data(), out_buf.dev_addr, c_bytes);
      for (float v : rec) REQUIRE(std::fabs(v - 3.0f) < 1e-3f);
    }
    std::printf("[Test 4] 32-stage multi-chunk inline-fenced pipeline + Dynamic-WD recovery PASS\n");
  }

  // =========================================================================
  // Test 5: Pitfall #35 — 4 GiB global_hbm boundary straddle gate
  //         Stamp 0x5A at an earlier 4 GiB boundary, advance HBM frontier to
  //         ~48 KiB before the next 4 GiB boundary, and compile/replay BOTH:
  //           (a) a multi-chunk Static-CQ GraphExec (tpc_code_buf > 200 KiB),
  //           (b) a normal immutable Dynamic-WD GraphExec (hbm_immutable_buf > 200 KiB).
  // =========================================================================
  {
    const uint32_t elems = 64u * 24u;
    Buffer in_b = dev->alloc_hbm(elems * 4u, 256u);
    Buffer out_b = dev->alloc_hbm(elems * 4u, 256u);
    std::vector<float> hin(elems, 2.5f);
    dev->copy_h2d(in_b.dev_addr, hin.data(), elems * 4u);

    // Find next 4 GiB boundary strictly above (cur + 4 GiB) so (boundary - 4 GiB) is mapped HBM.
    Buffer probe = dev->alloc_hbm(256u, 256u);
    const uint64_t next_4g = ((probe.dev_addr >> 32) + 1ull) << 32;
    const uint64_t target_4g = next_4g + (1ull << 32);  // next_4g is 4 GiB below target_4g
    const uint64_t stop_before = target_4g - 48u * 1024u;

    std::vector<Buffer> fillers;
    uint64_t cur_end = probe.dev_addr + probe.size;
    while (cur_end + 64u * 1024u < stop_before) {
      const uint64_t rem = stop_before - cur_end;
      const size_t chunk = static_cast<size_t>(
          std::min<uint64_t>(rem > 1024u * 1024u ? rem - 512u * 1024u : rem, 512ull * 1024ull * 1024ull));
      Buffer f = dev->alloc_hbm(chunk, 256u);
      // Stamp 0x5A at next_4g (exactly 4 GiB below target_4g) so any 32-bit wrap would fault.
      if (f.dev_addr <= next_4g && next_4g + 2u * 1024u * 1024u <= f.dev_addr + f.size) {
        std::vector<uint8_t> poison(2u * 1024u * 1024u, 0x5Au);
        dev->copy_h2d(next_4g, poison.data(), poison.size());
      }
      cur_end = std::max(cur_end, f.dev_addr + f.size);
      fillers.push_back(std::move(f));
    }

    // (a) Multi-chunk Static-CQ GraphExec straddling target_4g if unguarded
    write_pred_line(pred_line_a, {{3u, 1}});
    s.begin_capture();
    for (uint32_t rep = 0u; rep < 36u; ++rep) {
      TpcLaunchParams lp{};
      lp.grid = {1u, 24u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg::f32(static_cast<float>(rep + 1u))};
      lp.predicate = PredicateRef(pred_line_a.dev_addr, 3u);
      s.tpc(k_scale, {TensorDesc::read(in_b.dev_addr, DType::FP32, {64u, 24u}),
                      TensorDesc::write(out_b.dev_addr, DType::FP32, {64u, 24u})}, lp);
    }
    GraphExec ex_static_4g = s.end_capture();
    ex_static_4g.launch(s);
    s.sync();
    std::vector<float> hout(elems, 0.0f);
    dev->copy_d2h(hout.data(), out_b.dev_addr, elems * 4u);
    for (float v : hout) REQUIRE(std::fabs(v - 2.5f * 36.0f) < 1e-3f);

    // (b) Normal immutable Dynamic-WD GraphExec right at the same 4 GiB frontier
    // Release nothing so we test another boundary too, OR step to next 4 GiB if needed:
    // Notice alloc_hbm_within_4g freed the straddling hole, so the hole just before target_4g
    // is STILL free and will be hit again by hbm_immutable_buf!
    s.begin_capture();
    for (uint32_t rep = 0u; rep < 96u; ++rep) {
      TpcLaunchParams lp{};
      lp.grid = {1u, 24u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg::f32(static_cast<float>(rep + 2u))};
      s.tpc(k_scale, {TensorDesc::read(in_b.dev_addr, DType::FP32, {64u, 24u}),
                      TensorDesc::write(out_b.dev_addr, DType::FP32, {64u, 24u})}, lp);
    }
    GraphExec ex_dyn_4g = s.end_capture();
    ex_dyn_4g.launch(s);
    s.sync();
    dev->copy_d2h(hout.data(), out_b.dev_addr, elems * 4u);
    for (float v : hout) REQUIRE(std::fabs(v - 2.5f * 97.0f) < 1e-3f);
    std::printf("[Test 5] Pitfall #35 4 GiB boundary straddle (Static-CQ + Dynamic-WD) PASS\n");
  }

  // =========================================================================
  // Test 6: F2 — Dual-stream compute0 || compute1 Static-CQ serialization
  //         Both interleaved sequential and concurrent 2-thread submissions of
  //         predicated Static-CQ graphs onto independent compute streams share
  //         the Device-owned StaticCqResource (cmpt_stream_index=3, FENCE3)
  //         via on-device Long SO handoff without corrupting each other.
  // =========================================================================
  {
    Stream s1 = dev->create_stream(StreamKind::Compute, 1u);
    const uint32_t elems = 64u * 24u;
    const size_t bytes = elems * sizeof(float);
    Buffer in0 = dev->alloc_hbm(bytes, 256u);
    Buffer out0 = dev->alloc_hbm(bytes, 256u);
    Buffer in1 = dev->alloc_hbm(bytes, 256u);
    Buffer out1 = dev->alloc_hbm(bytes, 256u);
    Buffer pred0 = dev->alloc_hbm(256u, 256u);
    Buffer pred1 = dev->alloc_hbm(256u, 256u);
    std::vector<float> hin0(elems, 1.5f), hin1(elems, 2.0f);
    dev->copy_h2d(in0.dev_addr, hin0.data(), bytes);
    dev->copy_h2d(in1.dev_addr, hin1.data(), bytes);

    auto build_pred_graph = [&](Stream& st, uint64_t in_a, uint64_t out_a,
                                uint64_t pred_a, float scale) -> GraphExec {
      st.begin_capture();
      for (uint32_t rep = 0u; rep < 4u; ++rep) {
        TpcLaunchParams lp{};
        lp.grid = {1u, 24u, 1u, 1u, 1u};
        lp.box = {1u, 1u, 1u, 1u, 1u};
        lp.srfs = {SrfArg::f32(scale + static_cast<float>(rep))};
        lp.predicate = PredicateRef(pred_a, 3u);
        st.tpc(k_scale, {TensorDesc::read(in_a, DType::FP32, {64u, 24u}),
                         TensorDesc::write(out_a, DType::FP32, {64u, 24u})}, lp);
      }
      return st.end_capture();
    };

    // 6a. Interleaved sequential launches across compute0 and compute1 (ON/OFF toggling).
    GraphExec g0 = build_pred_graph(s, in0.dev_addr, out0.dev_addr, pred0.dev_addr, 3.0f);
    GraphExec g1 = build_pred_graph(s1, in1.dev_addr, out1.dev_addr, pred1.dev_addr, 11.0f);
    for (uint32_t round = 0u; round < 12u; ++round) {
      const bool on0 = (round % 2u) == 0u;
      const bool on1 = (round % 3u) != 0u;
      const float sentinel0 = -10.0f - static_cast<float>(round);
      const float sentinel1 = -100.0f - static_cast<float>(round);
      std::vector<float> init0(elems, sentinel0), init1(elems, sentinel1);
      dev->copy_h2d(out0.dev_addr, init0.data(), bytes);
      dev->copy_h2d(out1.dev_addr, init1.data(), bytes);
      write_pred_line(pred0, {{3u, on0 ? 1 : 0}});
      write_pred_line(pred1, {{3u, on1 ? 1 : 0}});
      g0.launch(s);
      g1.launch(s1);
      s.sync();
      s1.sync();
      std::vector<float> ho0(elems, 0.0f), ho1(elems, 0.0f);
      dev->copy_d2h(ho0.data(), out0.dev_addr, bytes);
      dev->copy_d2h(ho1.data(), out1.dev_addr, bytes);
      const float exp0 = on0 ? (1.5f * 6.0f) : sentinel0;
      const float exp1 = on1 ? (2.0f * 14.0f) : sentinel1;
      for (float v : ho0) REQUIRE(std::fabs(v - exp0) < 1e-3f);
      for (float v : ho1) REQUIRE(std::fabs(v - exp1) < 1e-3f);
    }

    // 6b. Concurrent 2-thread contention with distinct graphs and varying values.
    std::array<GraphExec, 4> gs0{
        build_pred_graph(s, in0.dev_addr, out0.dev_addr, pred0.dev_addr, 2.0f),
        build_pred_graph(s, in0.dev_addr, out0.dev_addr, pred0.dev_addr, 5.0f),
        build_pred_graph(s, in0.dev_addr, out0.dev_addr, pred0.dev_addr, 8.0f),
        build_pred_graph(s, in0.dev_addr, out0.dev_addr, pred0.dev_addr, 12.0f),
    };
    std::array<GraphExec, 4> gs1{
        build_pred_graph(s1, in1.dev_addr, out1.dev_addr, pred1.dev_addr, 17.0f),
        build_pred_graph(s1, in1.dev_addr, out1.dev_addr, pred1.dev_addr, 21.0f),
        build_pred_graph(s1, in1.dev_addr, out1.dev_addr, pred1.dev_addr, 25.0f),
        build_pred_graph(s1, in1.dev_addr, out1.dev_addr, pred1.dev_addr, 29.0f),
    };
    const float scales0[4] = {5.0f, 8.0f, 11.0f, 15.0f};
    const float scales1[4] = {20.0f, 24.0f, 28.0f, 32.0f};
    write_pred_line(pred0, {{3u, 1}});
    write_pred_line(pred1, {{3u, 1}});
    bool ok0 = false, ok1 = false;
    std::string err0, err1;
    std::thread t0([&]() {
      try {
        std::vector<float> ho(elems, 0.0f);
        for (uint32_t r = 0u; r < 16u; ++r) {
          gs0[r & 3u].launch(s);
          s.sync();
          dev->copy_d2h(ho.data(), out0.dev_addr, bytes);
          const float exp = 1.5f * scales0[r & 3u];
          for (float v : ho) {
            if (std::fabs(v - exp) >= 1e-3f) {
              throw std::runtime_error("compute0 mismatch");
            }
          }
        }
        ok0 = true;
      } catch (const std::exception& e) {
        err0 = e.what();
      }
    });
    std::thread t1([&]() {
      try {
        std::vector<float> ho(elems, 0.0f);
        for (uint32_t r = 0u; r < 16u; ++r) {
          gs1[r & 3u].launch(s1);
          s1.sync();
          dev->copy_d2h(ho.data(), out1.dev_addr, bytes);
          const float exp = 2.0f * scales1[r & 3u];
          for (float v : ho) {
            if (std::fabs(v - exp) >= 1e-3f) {
              throw std::runtime_error("compute1 mismatch");
            }
          }
        }
        ok1 = true;
      } catch (const std::exception& e) {
        err1 = e.what();
      }
    });
    t0.join();
    t1.join();
    if (!ok0) std::fprintf(stderr, "compute0 thread failed: %s\n", err0.c_str());
    if (!ok1) std::fprintf(stderr, "compute1 thread failed: %s\n", err1.c_str());
    REQUIRE(ok0 && ok1);

    // 6c. Device::close() refuses while external handles remain live and reports kernel/graph/stream/buffer.
    bool refused_with_counts = false;
    try {
      dev->close();
    } catch (const std::runtime_error& e) {
      const std::string msg(e.what());
      refused_with_counts =
          msg.find("streams=") != std::string::npos &&
          msg.find("kernels=") != std::string::npos &&
          msg.find("graphs=") != std::string::npos &&
          msg.find("buffers=") != std::string::npos;
    }
    REQUIRE(refused_with_counts && dev->is_open());
    // 6d. Unsynchronized Dynamic-WD || Dynamic-WD and Dynamic-WD || Static-CQ across compute0/1.
    auto build_dyn_graph = [&](Stream& st, uint64_t in_a, uint64_t out_a,
                               float scale) -> GraphExec {
      st.begin_capture();
      for (uint32_t rep = 0u; rep < 4u; ++rep) {
        TpcLaunchParams lp{};
        lp.grid = {1u, 24u, 1u, 1u, 1u};
        lp.box = {1u, 1u, 1u, 1u, 1u};
        lp.srfs = {SrfArg::f32(scale + static_cast<float>(rep))};
        st.tpc(k_scale, {TensorDesc::read(in_a, DType::FP32, {64u, 24u}),
                         TensorDesc::write(out_a, DType::FP32, {64u, 24u})}, lp);
      }
      return st.end_capture();
    };
    GraphExec gd0 = build_dyn_graph(s, in0.dev_addr, out0.dev_addr, 4.0f);
    GraphExec gd1 = build_dyn_graph(s1, in1.dev_addr, out1.dev_addr, 9.0f);
    write_pred_line(pred0, {{3u, 1}});
    write_pred_line(pred1, {{3u, 1}});
    for (uint32_t r = 0u; r < 12u; ++r) {
      std::vector<float> ho0(elems, 0.0f), ho1(elems, 0.0f);
      // Dyn || Dyn
      gd0.launch(s);
      gd1.launch(s1);
      s.sync();
      s1.sync();
      dev->copy_d2h(ho0.data(), out0.dev_addr, bytes);
      dev->copy_d2h(ho1.data(), out1.dev_addr, bytes);
      for (float v : ho0) REQUIRE(std::fabs(v - 1.5f * 7.0f) < 1e-3f);
      for (float v : ho1) REQUIRE(std::fabs(v - 2.0f * 12.0f) < 1e-3f);
      // Dyn || Static (and reverse)
      if ((r & 1u) == 0u) {
        gd0.launch(s);
        g1.launch(s1);
      } else {
        g0.launch(s);
        gd1.launch(s1);
      }
      s.sync();
      s1.sync();
      dev->copy_d2h(ho0.data(), out0.dev_addr, bytes);
      dev->copy_d2h(ho1.data(), out1.dev_addr, bytes);
      const float e0 = ((r & 1u) == 0u) ? (1.5f * 7.0f) : (1.5f * 6.0f);
      const float e1 = ((r & 1u) == 0u) ? (2.0f * 14.0f) : (2.0f * 12.0f);
      for (float v : ho0) REQUIRE(std::fabs(v - e0) < 1e-3f);
      for (float v : ho1) REQUIRE(std::fabs(v - e1) < 1e-3f);
    }

    std::printf("[Test 6] Dual-stream compute0 || compute1 (Static||Static, Dyn||Dyn, Dyn||Static, 2-thread) PASS\n");
  }

  // =========================================================================
  // Test 7: Step 2 S1/N1 silicon regression — same-core T0(uncond)->T1(pred=0,signaled)->T2(uncond)
  //         and cross-domain alias rejection for predicate line at launch().
  // =========================================================================
  {
    constexpr uint32_t kElems = 64u * 12u;
    constexpr size_t kBytes = kElems * sizeof(float);
    Buffer in = dev->alloc_hbm(kBytes, 256u);
    Buffer mid = dev->alloc_hbm(kBytes, 256u);
    Buffer tmp = dev->alloc_hbm(kBytes, 256u);
    Buffer out = dev->alloc_hbm(kBytes, 256u);
    Buffer pred = dev->alloc_hbm(256u, 256u);
    std::vector<float> hin(kElems, 3.0f);
    dev->copy_h2d(in.dev_addr, hin.data(), kBytes);
    write_pred_line(pred, {{3u, 0}, {4u, 1}});

    // Use a non-full CoreRange(0, 12) so all three ops share one StaticPredCompute segment
    // (full-grid unconditional ops go to Dynamic-WD and would seal separate segments).
    const CoreRange kSub = CoreRange(0u, 12u);
    Graph g;
    // T0 (uncond, cores [0,12)): mid = in * 2 (= 6.0)
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 12u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = kSub;
      lp.srfs = {SrfArg::f32(2.0f)};
      g.add_tpc(k_scale, {TensorDesc::read(in.dev_addr, DType::FP32, {64u, 12u}),
                          TensorDesc::write(mid.dev_addr, DType::FP32, {64u, 12u})}, lp);
    }
    // T1 (pred=0 with comp_pred=4=1, signaled to T2 via tmp): tmp = in * 5 (skipped!)
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 12u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = kSub;
      lp.srfs = {SrfArg::f32(5.0f)};
      lp.predicate = PredicateRef(pred.dev_addr, 3u, 4u);
      g.add_tpc(k_scale, {TensorDesc::read(in.dev_addr, DType::FP32, {64u, 12u}),
                          TensorDesc::write(tmp.dev_addr, DType::FP32, {64u, 12u})}, lp);
    }
    // T2 (uncond, same cores [0,12)): out = mid + tmp (depends on T0 and T1)
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 12u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = kSub;
      g.add_tpc(k_add, {TensorDesc::read(mid.dev_addr, DType::FP32, {64u, 12u}),
                        TensorDesc::read(tmp.dev_addr, DType::FP32, {64u, 12u}),
                        TensorDesc::write(out.dev_addr, DType::FP32, {64u, 12u})}, lp);
    }
    GraphExec ex = g.compile(*dev);
    std::vector<float> htmp(kElems, 10.0f);
    dev->copy_h2d(tmp.dev_addr, htmp.data(), kBytes);
    for (int r = 0; r < 10; ++r) {
      ex.launch(s);
      s.sync();
      std::vector<float> hout(kElems, 0.0f);
      dev->copy_d2h(hout.data(), out.dev_addr, kBytes);
      for (float v : hout) REQUIRE(std::fabs(v - 16.0f) < 1e-3f);
    }

    // N1: distinct PatchSlot write buffer overlapping predicate line in the SAME
    // StaticPredCompute segment must be rejected at launch().
    Graph ga;
    AddrRef p_w = ga.param_addr(out.dev_addr);
    AddrRef p_pl = ga.param_addr(pred.dev_addr);
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.core_range = CoreRange(0u, 1u);  // keep in the same StaticPredCompute segment
      lp.srfs = {SrfArg::f32(1.0f)};
      ga.add_tpc(k_scale, {TensorDesc::read(in.dev_addr, DType::FP32, {64u, 1u}),
                           TensorDesc::write(p_w, DType::FP32, {64u, 1u})}, lp);
    }
    {
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg::f32(1.0f)};
      lp.predicate = PredicateRef(p_pl, 3u, 4u);
      ga.add_tpc(k_scale, {TensorDesc::read(in.dev_addr, DType::FP32, {64u, 1u}),
                           TensorDesc::write(tmp.dev_addr, DType::FP32, {64u, 1u})}, lp);
    }
    GraphExec exa = ga.compile(*dev);
    exa.set_addr(p_w, pred.dev_addr);  // overlap with p_pl!
    bool threw = false;
    try { exa.launch(s); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    exa.set_addr(p_w, out.dev_addr);
    exa.launch(s);
    s.sync();
    std::printf("[Test 7] Step 2 S1/N1 same-core predicated drain & cross-domain predicate alias PASS\n");
  }

  // =========================================================================
  // Test 8: SRAM-predicated 32-stage (96-op) multi-chunk pipeline (K_eng >= 2)
  //         Exercises ARC-native ECB_CMD_COND_DESC + ECB_CMD_WAIT_SOB when
  //         arc_cond_dispatch==true (and stock QMAN predication otherwise),
  //         validating N=0, N=1, sparse, all-ON, and measuring skip latency.
  // =========================================================================
  {
    constexpr uint32_t kStages = 32u;
    constexpr uint32_t M = 128u, N = 128u, K = 128u;
    constexpr size_t ab_bytes = M * K * 2u;
    constexpr size_t c_bytes = M * N * 4u;
    SramArena sram = dev->sram_arena();
    SramSlice sram_preds = sram.alloc(3u * 256u, 256u);
    SramSlice sram_c0 = sram.alloc(c_bytes, 256u);
    SramSlice sram_c1 = sram.alloc(c_bytes, 256u);
    SramSlice sram_t0 = sram.alloc(c_bytes, 256u);
    SramSlice sram_t1 = sram.alloc(c_bytes, 256u);
    Buffer a_buf = dev->alloc_hbm(ab_bytes, 256u);
    Buffer b_buf = dev->alloc_hbm(ab_bytes, 256u);
    Buffer dummy_in = dev->alloc_hbm(c_bytes, 256u);
    Buffer out_buf = dev->alloc_hbm(static_cast<size_t>(kStages) * c_bytes, 256u);
    std::vector<uint16_t> ha(M * K, f32_to_bf16(1.0f));
    std::vector<uint16_t> hb(K * N, f32_to_bf16(0.5f));
    std::vector<float> hd(M * N, 1.0f);
    dev->copy_h2d(a_buf.dev_addr, ha.data(), ab_bytes);
    dev->copy_h2d(b_buf.dev_addr, hb.data(), ab_bytes);
    dev->copy_h2d(dummy_in.dev_addr, hd.data(), c_bytes);

    auto set_sram_mask = [&](const std::vector<bool>& active) {
      std::array<int32_t, 3u * 64u> lines{};
      for (uint32_t t = 0u; t < kStages; ++t) {
        const uint32_t li = t / 14u;
        const uint32_t pid = 3u + 2u * (t % 14u);
        lines[li * 64u + pid] = active[t] ? 1 : 0;
        lines[li * 64u + pid + 1u] = active[t] ? 0 : 1;
      }
      dev->copy_h2d(sram_preds.addr, lines.data(), lines.size() * sizeof(int32_t));
    };

    Graph g_sram;
    for (uint32_t t = 0u; t < kStages; ++t) {
      const uint32_t li = t / 14u;
      const uint8_t pid = static_cast<uint8_t>(3u + 2u * (t % 14u));
      const PredicateRef pr(AddrRef(sram_preds.addr + static_cast<uint64_t>(li) * 256ull),
                            pid, static_cast<uint8_t>(pid + 1u));
      const AddrRef s_c = (t % 2u == 0u) ? AddrRef(sram_c0) : AddrRef(sram_c1);
      const AddrRef s_t = (t % 2u == 0u) ? AddrRef(sram_t0) : AddrRef(sram_t1);
      const AddrRef dst_t(out_buf.dev_addr + static_cast<uint64_t>(t) * c_bytes);
      {
        TpcLaunchParams lp{};
        lp.grid = {2u, 128u, 1u, 1u, 1u};
        lp.box = {2u, 6u, 1u, 1u, 1u};
        lp.srfs = {SrfArg::f32(static_cast<float>(t + 1u))};
        lp.predicate = pr;
        g_sram.add_tpc(k_scale, {TensorDesc::read(dummy_in.dev_addr, DType::FP32, {128u, 128u}),
                                 TensorDesc::write(s_t, DType::FP32, {128u, 128u})}, lp);
      }
      {
        GemmParams gp{};
        gp.addr_a = a_buf.dev_addr;
        gp.addr_b = b_buf.dev_addr;
        gp.addr_c = s_c;
        gp.M = M; gp.N = N; gp.K = K;
        gp.dtype_in = DType::BF16;
        gp.dtype_out = DType::FP32;
        gp.predicate = pr;
        g_sram.add_gemm(gp);
      }
      {
        TpcLaunchParams lp{};
        lp.grid = {2u, 128u, 1u, 1u, 1u};
        lp.box = {2u, 6u, 1u, 1u, 1u};
        lp.predicate = pr;
        g_sram.add_tpc(k_add, {TensorDesc::read(s_c, DType::FP32, {128u, 128u}),
                               TensorDesc::read(s_t, DType::FP32, {128u, 128u}),
                               TensorDesc::write(dst_t, DType::FP32, {128u, 128u})}, lp);
      }
    }
    GraphExec ex_sram = g_sram.compile(*dev);

    auto verify_sram = [&](const std::vector<bool>& active, const char* tag) {
      std::vector<float> sentinel(static_cast<size_t>(kStages) * M * N, -777.0f);
      dev->copy_h2d(out_buf.dev_addr, sentinel.data(), sentinel.size() * 4u);
      set_sram_mask(active);
      ex_sram.launch(s);
      s.sync();
      std::vector<float> got(static_cast<size_t>(kStages) * M * N, 0.0f);
      dev->copy_d2h(got.data(), out_buf.dev_addr, got.size() * 4u);
      for (uint32_t t = 0u; t < kStages; ++t) {
        const float exp = active[t] ? (64.0f + static_cast<float>(t + 1u)) : -777.0f;
        const size_t base = static_cast<size_t>(t) * M * N;
        for (size_t idx : {size_t(0), size_t(127), size_t(M * N / 2), size_t(M * N - 1)}) {
          if (std::fabs(got[base + idx] - exp) > 1e-2f) {
            std::fprintf(stderr, "Test 8 [%s] stage=%u idx=%zu got=%.3f exp=%.3f\n",
                         tag, t, idx, got[base + idx], exp);
            std::exit(1);
          }
        }
      }
    };

    verify_sram(std::vector<bool>(kStages, false), "N=0");
    {
      std::vector<bool> m(kStages, false);
      m[17] = true;
      verify_sram(m, "N=1");
    }
    {
      std::vector<bool> m(kStages, false);
      m[0] = m[5] = m[19] = m[31] = true;
      verify_sram(m, "sparse-4");
    }
    verify_sram(std::vector<bool>(kStages, true), "all-ON");

    const int reps = 40;
    set_sram_mask(std::vector<bool>(kStages, true));
    ex_sram.launch(s); s.sync();
    auto t0_on = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) ex_sram.launch(s);
    s.sync();
    auto t1_on = std::chrono::steady_clock::now();
    const double us_on = std::chrono::duration<double, std::micro>(t1_on - t0_on).count() / reps;

    set_sram_mask(std::vector<bool>(kStages, false));
    ex_sram.launch(s); s.sync();
    auto t0_off = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) ex_sram.launch(s);
    s.sync();
    auto t1_off = std::chrono::steady_clock::now();
    const double us_off = std::chrono::duration<double, std::micro>(t1_off - t0_off).count() / reps;

    std::printf("[Test 8] SRAM-pred 32-stage (96-op, arc_cond=%d): ON=%.2f us, OFF=%.2f us (%.2f us/stage, %.1fx skip speedup)\n",
                dev->props().arc_cond_dispatch ? 1 : 0, us_on, us_off,
                us_off / static_cast<double>(kStages), us_on / std::max(us_off, 1e-6));
    if (dev->props().arc_cond_dispatch) {
      REQUIRE(us_off < 30.0);
    }
  }

  std::printf("=== test_11_static_pred_corerange ALL PASSED ===\n");
  return 0;
}
