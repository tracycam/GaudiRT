// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gaudirt/gaudirt.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;
using gaudirt::test::bf16_to_f32;
using gaudirt::test::f32_to_bf16;

int main(int argc, char** argv) {
  if (argc < 3) {
    printf("Usage: %s <vec_add_f32.o> <bf16_scale_bias.o> [module_id]\n", argv[0]);
    return 2;
  }
  const std::string add_elf = argv[1];
  const std::string ep_elf = argv[2];
  const uint32_t mod_id =
      (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 2u;

  printf("=== Test 04: Eager + Capture + Race-Free Hot Patching + RAII + Alias Guard (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);
  auto k_add = TpcKernel::load(*dev, add_elf);
  auto k_ep = TpcKernel::load(*dev, ep_elf);

  // ---------------------------------------------------------------------------
  // Test A: Zero-PDMA Eager Mode (MME -> TPC back-to-back, NO capture, NO sync)
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t M = 128, N = 256, K = 128;
    std::vector<uint16_t> h_a(M * K), h_b(N * K), h_y(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), y_f32(M * N);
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

    stream.gemm({d_a.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/true});
    stream.tpc(k_ep,
               {TensorDesc::read(d_mid.dev_addr, DType::BF16, {N, M}),
                TensorDesc::write(d_y.dev_addr, DType::BF16, {N, M})},
               lp);
    stream.sync();

    dev->copy_d2h(h_y.data(), d_y.dev_addr, M * N * 2);
    if (!gaudirt::test::check_all_finite_bf16(h_y.data(), h_y.size())) return 1;
    for (size_t i = 0; i < y_f32.size(); ++i) y_f32[i] = bf16_to_f32(h_y[i]);
    auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32, b_f32, y_f32,
                                             0.05, 0.015, alpha, beta);
    printf("  Test A (Eager Zero-PDMA MME -> TPC): max_abs=%.5g, max_rel=%.5g %s\n",
           res.max_abs, res.max_rel, res.ok ? "PASS!" : "FAIL!");
    if (!res.ok) return 1;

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
  // Test B (P1 #2): Race-Free Back-to-Back Unsynced Hot Parameter Patching!
  // Submit 3 completely different (A_i, Y_i, alpha_i, beta_i) runs back-to-back
  // WITHOUT intermediate stream.sync(), then verify ALL 3 outputs strictly!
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
    AddrRef x_param = stream.param_addr();
    AddrRef y_param = stream.param_addr();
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

    constexpr int kRuns = 3;
    const float alphas[kRuns] = {1.5f, -0.75f, 2.25f};
    const float betas[kRuns]  = {0.5f, 3.0f, -1.25f};
    std::array<Buffer, kRuns> d_a, d_y;
    std::array<std::vector<float>, kRuns> a_f32;
    for (int run = 0; run < kRuns; ++run) {
      d_a[run] = dev->alloc_hbm(M * K * 2, 256);
      d_y[run] = dev->alloc_hbm(M * N * 2, 256);
      std::vector<uint16_t> h_a(M * K);
      a_f32[run].resize(M * K);
      for (size_t i = 0; i < h_a.size(); ++i) {
        int v = static_cast<int>((i * (5 + 2 * run) + run + 1) % 11) - 5;
        h_a[i] = f32_to_bf16(static_cast<float>(v) * 0.125f);
        a_f32[run][i] = bf16_to_f32(h_a[i]);
      }
      dev->copy_h2d(d_a[run].dev_addr, h_a.data(), M * K * 2);
    }

    // Back-to-back unsynced hot-patched launches!
    for (int run = 0; run < kRuns; ++run) {
      exec.set_addr(x_param, d_a[run].dev_addr);
      exec.set_addr(y_param, d_y[run].dev_addr);
      exec.set_srf_f32(alpha_param, alphas[run]);
      exec.set_srf_f32(beta_param, betas[run]);
      stream.launch(exec);  // NO stream.sync() between runs!
    }
    stream.sync();

    for (int run = 0; run < kRuns; ++run) {
      std::vector<uint16_t> h_y(M * N, 0);
      std::vector<float> y_f32(M * N);
      dev->copy_d2h(h_y.data(), d_y[run].dev_addr, M * N * 2);
      if (!gaudirt::test::check_all_finite_bf16(h_y.data(), h_y.size())) return 1;
      for (size_t i = 0; i < y_f32.size(); ++i) y_f32[i] = bf16_to_f32(h_y[i]);
      auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32[run], b_f32, y_f32,
                                               0.05, 0.015, alphas[run], betas[run]);
      printf("  Test B unsynced run %d (alpha=%.2f, beta=%.2f): max_abs=%.5g, max_rel=%.5g %s\n",
             run, alphas[run], betas[run], res.max_abs, res.max_rel,
             res.ok ? "PASS!" : "FAIL!");
      if (!res.ok) return 1;
    }

    // Measure full hot-patch + launch submit & HW e2e on small graph (patched=%zu B)
    constexpr int kBench = 32;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBench; ++i) {
      int r = i % kRuns;
      exec.set_addr(x_param, d_a[r].dev_addr);
      exec.set_addr(y_param, d_y[r].dev_addr);
      exec.set_srf_f32(alpha_param, alphas[r]);
      exec.set_srf_f32(beta_param, betas[r]);
      stream.launch(exec);
    }
    auto t_sub = std::chrono::steady_clock::now();
    stream.sync();
    auto t_done = std::chrono::steady_clock::now();
    printf("  Test B-PERF (small patched graph: imm=%zu B, patched=%zu B, %d unsynced runs): "
           "set+launch = %.3f us/run, e2e = %.2f us/run\n",
           exec.immutable_blob_bytes(), exec.patched_blob_bytes(), kBench,
           std::chrono::duration<double, std::micro>(t_sub - t0).count() / kBench,
           std::chrono::duration<double, std::micro>(t_done - t0).count() / kBench);
  }

  // ---------------------------------------------------------------------------
  // Test C (P1 #2 Cost Verification): Real-layer 256-activation graph
  // 255 immutable MME ops stay resident in static base[0] (~375 KiB, written once
  // at compile) while ONLY 1 patched MME op is snapshotted per launch (base[1] < 4 KiB)!
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t M = 64, N = 256, K = 64;
    auto d_a_imm = dev->alloc_hbm(M * K * 2, 256);
    auto d_b_imm = dev->alloc_hbm(N * K * 2, 256);
    auto d_c_imm = dev->alloc_hbm(M * N * 2, 256);
    std::vector<uint16_t> h_a(M * K), h_b(N * K);
    std::vector<float> a_f32(M * K), b_f32(N * K);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 3 + 1) % 7) - 3) * 0.25f);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 5 + 2) % 7) - 3) * 0.25f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }
    dev->copy_h2d(d_a_imm.dev_addr, h_a.data(), M * K * 2);
    dev->copy_h2d(d_b_imm.dev_addr, h_b.data(), N * K * 2);

    auto d_c0 = dev->alloc_hbm(M * N * 2, 256);
    auto d_c1 = dev->alloc_hbm(M * N * 2, 256);

    stream.begin_capture();
    AddrRef out_slot = stream.param_addr();
    // 255 immutable MME ops -> base[0] in HBM (~375 KiB)
    for (int i = 0; i < 255; ++i) {
      stream.gemm({d_a_imm.dev_addr, d_b_imm.dev_addr, d_c_imm.dev_addr,
                   M, N, K, DType::BF16, DType::BF16, /*trans_b=*/true});
    }
    // 1 patched MME op -> base[1] snapshot (~1.5 KiB)
    stream.gemm({d_a_imm.dev_addr, d_b_imm.dev_addr, out_slot,
                 M, N, K, DType::BF16, DType::BF16, /*trans_b=*/true});
    auto big_exec = stream.end_capture();

    if (big_exec.num_mme_ops() != 256u ||
        big_exec.immutable_blob_bytes() < 350000u ||
        big_exec.patched_blob_bytes() == 0u ||
        big_exec.patched_blob_bytes() >= 4096u) {
      printf("  Test C FAIL: unexpected split (acts=%zu, imm=%zu B, patched=%zu B)\n",
             big_exec.num_mme_ops(), big_exec.immutable_blob_bytes(),
             big_exec.patched_blob_bytes());
      return 1;
    }

    // Back-to-back unsynced launches with two distinct output buffers
    big_exec.set_addr(out_slot, d_c0.dev_addr);
    stream.launch(big_exec);
    big_exec.set_addr(out_slot, d_c1.dev_addr);
    stream.launch(big_exec);
    stream.sync();

    for (const auto& d_out : {d_c0.dev_addr, d_c1.dev_addr}) {
      std::vector<uint16_t> h_out(M * N, 0);
      std::vector<float> out_f32(M * N);
      dev->copy_d2h(h_out.data(), d_out, M * N * 2);
      if (!gaudirt::test::check_all_finite_bf16(h_out.data(), h_out.size())) return 1;
      for (size_t i = 0; i < out_f32.size(); ++i) out_f32[i] = bf16_to_f32(h_out[i]);
      auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32, b_f32, out_f32,
                                               0.05, 0.015);
      if (!res.ok) {
        printf("  Test C FAIL: 256-activation graph output mismatch!\n");
        return 1;
      }
    }

    constexpr int kIters = 16;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      big_exec.set_addr(out_slot, (i & 1) ? d_c1.dev_addr : d_c0.dev_addr);
      stream.launch(big_exec);
    }
    auto t_sub = std::chrono::steady_clock::now();
    stream.sync();
    auto t_done = std::chrono::steady_clock::now();
    printf("  Test C-PERF (256-act graph: static base[0]=%zu B, ring base[1]=%zu B, %d unsynced runs): "
           "set+launch = %.3f us/run, e2e = %.2f us/run PASS!\n",
           big_exec.immutable_blob_bytes(), big_exec.patched_blob_bytes(), kIters,
           std::chrono::duration<double, std::micro>(t_sub - t0).count() / kIters,
           std::chrono::duration<double, std::micro>(t_done - t0).count() / kIters);
  }

  // ---------------------------------------------------------------------------
  // Test D (P1 #3): Lifetime safety — destroy TpcKernel and temporary GraphExec
  // immediately after async submission (BEFORE stream.sync())!
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t kCols = 2048, kRows = 24, kN = kCols * kRows;
    std::vector<float> ha(kN), hb(kN), hc(kN, 0.0f);
    for (uint32_t i = 0; i < kN; ++i) {
      ha[i] = static_cast<float>(i % 19) * 0.5f;
      hb[i] = static_cast<float>((i * 3) % 13) * 0.25f;
    }
    auto da = dev->alloc_hbm(kN * 4, 256);
    auto db = dev->alloc_hbm(kN * 4, 256);
    auto dc = dev->alloc_hbm(kN * 4, 256);
    dev->copy_h2d(da.dev_addr, ha.data(), kN * 4);
    dev->copy_h2d(db.dev_addr, hb.data(), kN * 4);

    TpcLaunchParams lp;
    lp.grid = {kCols / 64, kRows, 1, 1, 1};
    lp.box  = {kCols / 64, 1,     1, 1, 1};
    std::vector<TensorDesc> ts = {
        TensorDesc::read(da.dev_addr, DType::FP32, {kCols, kRows}),
        TensorDesc::read(db.dev_addr, DType::FP32, {kCols, kRows}),
        TensorDesc::write(dc.dev_addr, DType::FP32, {kCols, kRows}),
    };

    // D1: Eager TPC with immediate TpcKernel destruction before sync()
    {
      auto k_tmp = TpcKernel::load(*dev, add_elf);
      stream.tpc(k_tmp, ts, lp);
    }  // k_tmp destroyed while kernel is still executing on hardware!
    stream.sync();
    dev->copy_d2h(hc.data(), dc.dev_addr, kN * 4);
    for (uint32_t i = 0; i < kN; ++i) {
      if (hc[i] != ha[i] + hb[i]) {
        printf("  Test D1 FAIL: Eager TPC after TpcKernel dtor mismatch at %u\n", i);
        return 1;
      }
    }

    // D2: Temporary GraphExec destroyed at semicolon: stream.launch(stream.end_capture());
    //     plus TpcKernel destroyed BEFORE launch!
    dev->memset_u32(dc.dev_addr, 0u, kN * 4);
    stream.begin_capture();
    {
      auto k_tmp2 = TpcKernel::load(*dev, add_elf);
      stream.tpc(k_tmp2, ts, lp);
    }  // k_tmp2 destroyed before end_capture() / launch()!
    stream.launch(stream.end_capture());  // temporary GraphExec destroyed at semicolon!
    stream.sync();

    dev->copy_d2h(hc.data(), dc.dev_addr, kN * 4);
    for (uint32_t i = 0; i < kN; ++i) {
      if (hc[i] != ha[i] + hb[i]) {
        printf("  Test D2 FAIL: launch(end_capture()) after dtor mismatch at %u\n", i);
        return 1;
      }
    }
    // D3: Scoped Compute(1) stream submits async launch(end_capture()) and is
    //     destroyed WITHOUT explicit sync() -> ~Stream() MUST drain before freeing
    //     CCB, in-flight GraphExec/TpcKernel tickets, and the physical queue slot!
    dev->memset_u32(dc.dev_addr, 0u, kN * 4);
    {
      auto s1 = dev->create_stream(StreamKind::Compute, 1);
      s1.begin_capture();
      s1.tpc(k_add, ts, lp);
      s1.launch(s1.end_capture());
      // NO s1.sync() here — destructor MUST drain!
    }
    dev->copy_d2h(hc.data(), dc.dev_addr, kN * 4);
    for (uint32_t i = 0; i < kN; ++i) {
      if (hc[i] != ha[i] + hb[i]) {
        printf("  Test D3 FAIL: Compute ~Stream() drain mismatch at %u\n", i);
        return 1;
      }
    }
    // Verify Compute(1) physical queue slot was cleanly released and can be re-acquired!
    {
      auto s1_reborn = dev->create_stream(StreamKind::Compute, 1);
      s1_reborn.sync();
    }
    printf("  Test D (RAII ownership: Eager TpcKernel dtor + launch(end_capture()) + ~Stream() drain) BIT-EXACT PASS!\n");
  }

  // ---------------------------------------------------------------------------
  // Test E (P1 #1 + P2 #1): Cross-graph PatchSlot rejection, unused unbound slot,
  // slot swap without false rejection, and runtime aliasing rejection!
  // ---------------------------------------------------------------------------
  {
    auto expect_throw = [](auto&& fn, const char* label) -> bool {
      try {
        fn();
      } catch (const std::exception&) {
        return true;
      }
      printf("  Test E FAIL: expected exception for %s\n", label);
      return false;
    };

    constexpr uint32_t M = 64, N = 256, K = 64;
    auto d1 = dev->alloc_hbm(M * N * 2, 256);
    auto d2 = dev->alloc_hbm(M * N * 2, 256);
    auto d3 = dev->alloc_hbm(M * N * 2, 256);

    Graph ga, gb;
    AddrRef sa = ga.param_addr();
    AddrRef sb = gb.param_addr();
    AddrRef sb_unused = gb.param_addr();  // Declared, never referenced!
    SrfArg srf_a = ga.param_srf_f32(1.0f);

    // Cross-graph slot rejected at op recording time
    if (!expect_throw([&] {
          gb.add_gemm({sa, d1.dev_addr, d2.dev_addr, M, N, K,
                       DType::BF16, DType::BF16, true});
        }, "cross-graph AddrRef in add_gemm")) return 1;

    ga.add_gemm({sa, d1.dev_addr, d2.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, true});
    gb.add_gemm({sb, d1.dev_addr, d2.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, true});
    auto ex_a = ga.compile(*dev);
    auto ex_b = gb.compile(*dev);

    // Cross-graph slot rejected at set_addr / set_srf time
    if (!expect_throw([&] { ex_b.set_addr(sa, d3.dev_addr); },
                      "cross-graph slot in set_addr")) return 1;
    if (!expect_throw([&] { ex_b.set_srf_f32(srf_a, 2.0f); },
                      "cross-graph slot in set_srf")) return 1;
    // Wrong slot kind rejected
    if (!expect_throw([&] { ex_a.set_addr(srf_a.slot(), d3.dev_addr); },
                      "SRF slot in set_addr")) return 1;

    // Unused unbound slot does NOT block launch, AND set_addr on it also succeeds
    ex_b.set_addr(sb, d3.dev_addr);
    stream.launch(ex_b);
    stream.sync();
    ex_b.set_addr(sb_unused, d3.dev_addr);  // clean no-op, no Catch-22 error
    stream.launch(ex_b);
    stream.sync();

    // Runtime aliasing check: MME writes s1, TPC reads s2 (unordered distinct slots)
    Graph g_alias;
    AddrRef s1 = g_alias.param_addr();
    AddrRef s2 = g_alias.param_addr();
    g_alias.add_gemm({d1.dev_addr, d1.dev_addr, s1, M, N, K,
                      DType::BF16, DType::BF16, true});
    TpcLaunchParams lp;
    lp.grid = {N / 128u, M, 1, 1, 1};
    lp.box  = {N / 128u, 4u, 1, 1, 1};
    lp.srfs = {SrfArg::f32(1.0f), SrfArg::f32(0.0f)};
    g_alias.add_tpc(k_ep,
                    {TensorDesc::read(s2, DType::BF16, {N, M}),
                     TensorDesc::write(d2.dev_addr, DType::BF16, {N, M})},
                    lp);
    auto ex_alias = g_alias.compile(*dev);

    // Binding s1 and s2 to SAME address -> launch MUST reject!
    ex_alias.set_addr(s1, d3.dev_addr);
    ex_alias.set_addr(s2, d3.dev_addr);
    if (!expect_throw([&] { stream.launch(ex_alias); },
                      "two distinct slots bound to same address")) return 1;

    // Binding s1 (MME write) to fixed concrete buffer d2 (TPC write) -> launch MUST reject!
    ex_alias.set_addr(s1, d2.dev_addr);
    ex_alias.set_addr(s2, d3.dev_addr);
    if (!expect_throw([&] { stream.launch(ex_alias); },
                      "PatchSlot overlapping fixed concrete buffer")) return 1;

    // Clean disjoint binding -> PASS, then SWAP (s1 <-> s2) -> MUST PASS without intermediate rejection!
    auto d4 = dev->alloc_hbm(M * N * 2, 256);
    ex_alias.set_addr(s1, d3.dev_addr);
    ex_alias.set_addr(s2, d4.dev_addr);
    stream.launch(ex_alias);
    // Swap: intermediate state has s1==s2==d4, final state has s1==d4, s2==d3!
    ex_alias.set_addr(s1, d4.dev_addr);
    ex_alias.set_addr(s2, d3.dev_addr);
    stream.launch(ex_alias);
    stream.sync();

    // Strong exception safety on set_addr(): same PatchSlot used with offset 0
    // AND offset -4096; failing set_addr(2048) MUST throw AND leave descriptors
    // and binding state intact so the next launch() still produces bit-exact output!
    {
      constexpr uint32_t kCols = 1024, kRows = 2, kN = kCols * kRows;
      // 1024 * 2 * 4 = 8192 B = two 4096 B halves: [0..4096) and [4096..8192)
      auto d_pair = dev->alloc_hbm(8192, 256);
      auto d_out = dev->alloc_hbm(4096, 256);
      std::vector<float> h_pair(kN), h_out(1024, 0.0f);
      for (uint32_t i = 0; i < 1024; ++i) {
        h_pair[i] = static_cast<float>(i % 17) * 0.5f;         // half 0 (s - 4096)
        h_pair[1024 + i] = static_cast<float>(i % 13) * 0.25f; // half 1 (s + 0)
      }
      dev->copy_h2d(d_pair.dev_addr, h_pair.data(), 8192);

      Graph g_atomic;
      AddrRef s_mid = g_atomic.param_addr();
      TpcLaunchParams alp;
      alp.grid = {1024 / 64, 1, 1, 1, 1};
      alp.box  = {1024 / 64, 1, 1, 1, 1};
      g_atomic.add_tpc(k_add,
                       {TensorDesc::read(s_mid + 0, DType::FP32, {1024, 1}),
                        TensorDesc::read(s_mid + (-4096), DType::FP32, {1024, 1}),
                        TensorDesc::write(d_out.dev_addr, DType::FP32, {1024, 1})},
                       alp);
      auto ex_atomic = g_atomic.compile(*dev);

      // Valid bind: s_mid = d_pair + 4096 -> reads [d_pair+4096] + [d_pair+0]
      ex_atomic.set_addr(s_mid, d_pair.dev_addr + 4096);
      // Invalid bind: base = 2048 underflows s_mid - 4096 -> MUST throw atomically!
      if (!expect_throw([&] { ex_atomic.set_addr(s_mid, 2048); },
                        "set_addr negative offset underflow")) return 1;

      // Launch WITHOUT re-calling set_addr(): must still use d_pair + 4096 intact!
      stream.launch(ex_atomic);
      stream.sync();
      dev->copy_d2h(h_out.data(), d_out.dev_addr, 4096);
      for (uint32_t i = 0; i < 1024; ++i) {
        const float expected = h_pair[1024 + i] + h_pair[i];
        if (!std::isfinite(h_out[i]) || h_out[i] != expected) {
          printf("  Test E FAIL: set_addr() left half-updated descriptors at %u (got=%g exp=%g)\n",
                 i, h_out[i], expected);
          return 1;
        }
      }
    }

    printf("  Test E (Cross-graph slot + unused slot + slot swap + aliasing + atomic set_addr) PASS!\n");
  }

  // ---------------------------------------------------------------------------
  // Test F: Symmetric per-engine-group {MME, TPC, EDMA} recipe-base isolation
  //   F1: Immutable MME (stays in HBM) + Patched TPC (host_shared ring)
  //   F2: Patched MME (host_shared ring) + Immutable TPC (stays in HBM)
  //   F3: MME + TPC + EDMA all patched simultaneously with back-to-back unsynced launches
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t M = 128, N = 256, K = 128;
    constexpr size_t kOutBytes = M * N * 2;
    std::vector<uint16_t> h_a0(M * K), h_a1(M * K), h_b(N * K);
    std::vector<float> a0_f32(M * K), a1_f32(M * K), b_f32(N * K);
    for (size_t i = 0; i < h_a0.size(); ++i) {
      h_a0[i] = f32_to_bf16(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f);
      h_a1[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 5 + 1) % 7) - 3) * 0.25f);
      a0_f32[i] = bf16_to_f32(h_a0[i]);
      a1_f32[i] = bf16_to_f32(h_a1[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 3) % 5) - 2) * 0.25f);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }
    auto d_a0 = dev->alloc_hbm(M * K * 2, 256);
    auto d_a1 = dev->alloc_hbm(M * K * 2, 256);
    auto d_b = dev->alloc_hbm(N * K * 2, 256);
    auto d_mid = dev->alloc_hbm(kOutBytes, 256);
    auto d_y0 = dev->alloc_hbm(kOutBytes, 256);
    auto d_y1 = dev->alloc_hbm(kOutBytes, 256);
    auto d_copy0 = dev->alloc_hbm(kOutBytes, 256);
    auto d_copy1 = dev->alloc_hbm(kOutBytes, 256);
    dev->copy_h2d(d_a0.dev_addr, h_a0.data(), M * K * 2);
    dev->copy_h2d(d_a1.dev_addr, h_a1.data(), M * K * 2);
    dev->copy_h2d(d_b.dev_addr, h_b.data(), N * K * 2);

    auto verify_bf16 = [&](uint64_t addr, const std::vector<float>& af,
                           float alpha, float beta, const char* tag) -> bool {
      std::vector<uint16_t> h(M * N, 0);
      std::vector<float> f(M * N);
      dev->copy_d2h(h.data(), addr, kOutBytes);
      if (!gaudirt::test::check_all_finite_bf16(h.data(), h.size())) return false;
      for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(h[i]);
      auto res = gaudirt::test::check_gemm_ref(M, N, K, true, af, b_f32, f,
                                               0.05, 0.015, alpha, beta);
      if (!res.ok) {
        printf("  Test %s FAIL: max_abs=%.5g max_rel=%.5g\n", tag, res.max_abs, res.max_rel);
        return false;
      }
      return true;
    };

    TpcLaunchParams lp;
    lp.grid = {N / 128u, M, 1, 1, 1};
    lp.box  = {N / 128u, 6u, 1, 1, 1};

    // F1: Immutable MME + Patched TPC
    stream.begin_capture();
    AddrRef s_y = stream.param_addr();
    SrfArg s_alpha = stream.param_srf_f32(1.0f);
    stream.gemm({d_a0.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/true});
    TpcLaunchParams lp1 = lp;
    lp1.srfs = {s_alpha, SrfArg::f32(0.5f)};
    stream.tpc(k_ep,
               {TensorDesc::read(d_mid.dev_addr, DType::BF16, {N, M}),
                TensorDesc::write(s_y, DType::BF16, {N, M})},
               lp1);
    auto ex_f1 = stream.end_capture();
    ex_f1.set_addr(s_y, d_y0.dev_addr);
    ex_f1.set_srf_f32(s_alpha, 2.0f);
    stream.launch(ex_f1);
    ex_f1.set_addr(s_y, d_y1.dev_addr);
    ex_f1.set_srf_f32(s_alpha, -1.5f);
    stream.launch(ex_f1);
    stream.sync();
    if (!verify_bf16(d_y0.dev_addr, a0_f32, 2.0f, 0.5f, "F1-0") ||
        !verify_bf16(d_y1.dev_addr, a0_f32, -1.5f, 0.5f, "F1-1")) return 1;

    // F2: Patched MME + Immutable TPC
    stream.begin_capture();
    AddrRef s_a = stream.param_addr();
    stream.gemm({s_a, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/true});
    TpcLaunchParams lp2 = lp;
    lp2.srfs = {SrfArg::f32(1.25f), SrfArg::f32(-0.75f)};
    stream.tpc(k_ep,
               {TensorDesc::read(d_mid.dev_addr, DType::BF16, {N, M}),
                TensorDesc::write(d_y0.dev_addr, DType::BF16, {N, M})},
               lp2);
    auto ex_f2 = stream.end_capture();
    ex_f2.set_addr(s_a, d_a0.dev_addr);
    stream.launch(ex_f2);
    stream.sync();
    if (!verify_bf16(d_y0.dev_addr, a0_f32, 1.25f, -0.75f, "F2-0")) return 1;
    ex_f2.set_addr(s_a, d_a1.dev_addr);
    stream.launch(ex_f2);
    stream.sync();
    if (!verify_bf16(d_y0.dev_addr, a1_f32, 1.25f, -0.75f, "F2-1")) return 1;

    // F3: MME + TPC + EDMA all patched simultaneously, back-to-back unsynced launches
    stream.begin_capture();
    AddrRef s_a3 = stream.param_addr();
    AddrRef s_y3 = stream.param_addr();
    AddrRef s_cp = stream.param_addr();
    stream.gemm({s_a3, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                 DType::BF16, DType::BF16, /*trans_b=*/true});
    stream.tpc(k_ep,
               {TensorDesc::read(d_mid.dev_addr, DType::BF16, {N, M}),
                TensorDesc::write(s_y3, DType::BF16, {N, M})},
               lp2);
    stream.edma_copy(s_cp, s_y3, kOutBytes);
    auto ex_f3 = stream.end_capture();
    ex_f3.set_addr(s_a3, d_a0.dev_addr);
    ex_f3.set_addr(s_y3, d_y0.dev_addr);
    ex_f3.set_addr(s_cp, d_copy0.dev_addr);
    stream.launch(ex_f3);
    ex_f3.set_addr(s_a3, d_a1.dev_addr);
    ex_f3.set_addr(s_y3, d_y1.dev_addr);
    ex_f3.set_addr(s_cp, d_copy1.dev_addr);
    stream.launch(ex_f3);
    stream.sync();
    if (!verify_bf16(d_copy0.dev_addr, a0_f32, 1.25f, -0.75f, "F3-0") ||
        !verify_bf16(d_copy1.dev_addr, a1_f32, 1.25f, -0.75f, "F3-1")) return 1;

    printf("  Test F (Per-engine {MME, TPC, EDMA} base isolation + numa_node=%d) PASS!\n",
           dev->props().numa_node);

    // -------------------------------------------------------------------------
    // Test G: Graph-wide require_disjoint() survival after record() & standalone slots
    //   G1: gemm(A, B, C) -> record() -> require_disjoint(A, B) -> end_capture()
    //       (A and B are read-only PatchSlots, so ONLY require_disjoint rejects A==B!)
    //   G2: Two PatchSlots P1, P2 referenced ONLY by require_disjoint(P1, P2) ->
    //       unbound P1 fails via patch_required, P1==P2 fails via alias guard, disjoint OK!
    // -------------------------------------------------------------------------
    {
      constexpr uint32_t kBf16NaN32 = 0x7FC07FC0u;
      auto check_all_nan = [&](uint64_t addr, size_t bytes, const char* tag) -> bool {
        std::vector<uint32_t> h(bytes / 4u, 0u);
        dev->copy_d2h(h.data(), addr, bytes);
        for (uint32_t w : h) {
          if (w != kBf16NaN32) {
            printf("  Test %s FAIL: sentinel corrupted (got 0x%08x)\n", tag, w);
            return false;
          }
        }
        return true;
      };

      // G1: trailing require_disjoint(A, B) AFTER record() sealed the single GEMM segment!
      stream.begin_capture();
      AddrRef p_a = stream.param_addr(d_a0.dev_addr);
      AddrRef p_b = stream.param_addr(d_b.dev_addr);
      stream.gemm({p_a, p_b, d_mid.dev_addr, M, N, K,
                   DType::BF16, DType::BF16, /*trans_b=*/true});
      (void)stream.record();  // Seals GEMM segment before require_disjoint()!
      stream.require_disjoint(p_a, d_a0.size, p_b, d_b.size);
      auto ex_g1 = stream.end_capture();

      dev->memset_u32(d_mid.dev_addr, kBf16NaN32, kOutBytes);
      ex_g1.set_addr(p_a, d_a0.dev_addr);
      ex_g1.set_addr(p_b, d_a0.dev_addr);  // Alias two read-only inputs -> MUST throw!
      bool threw_g1 = false;
      try {
        stream.launch(ex_g1);
      } catch (const std::invalid_argument&) {
        threw_g1 = true;
      }
      if (!threw_g1) {
        printf("  Test G1 FAIL: trailing require_disjoint() after record() was lost!\n");
        return 1;
      }
      if (!check_all_nan(d_mid.dev_addr, kOutBytes, "G1-sentinel")) return 1;

      ex_g1.set_addr(p_b, d_b.dev_addr);
      stream.launch(ex_g1);
      stream.sync();
      if (!verify_bf16(d_mid.dev_addr, a0_f32, 1.0f, 0.0f, "G1-disjoint")) return 1;

      // G2: Two PatchSlots referenced ONLY by require_disjoint() (zero op uses)
      stream.begin_capture();
      AddrRef only_p1 = stream.param_addr(0);  // initially unbound!
      AddrRef only_p2 = stream.param_addr(0);
      stream.gemm({d_a0.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                   DType::BF16, DType::BF16, /*trans_b=*/true});
      (void)stream.record();
      stream.require_disjoint(only_p1, 256u, only_p2, 256u);
      auto ex_g2 = stream.end_capture();

      dev->memset_u32(d_mid.dev_addr, kBf16NaN32, kOutBytes);
      bool threw_g2_unbound = false;
      try {
        stream.launch(ex_g2);
      } catch (const std::logic_error&) {
        threw_g2_unbound = true;
      }
      if (!threw_g2_unbound) {
        printf("  Test G2 FAIL: unbound standalone require_disjoint PatchSlot was not rejected!\n");
        return 1;
      }
      if (!check_all_nan(d_mid.dev_addr, kOutBytes, "G2-unbound-sentinel")) return 1;

      ex_g2.set_addr(only_p1, d_a0.dev_addr);
      ex_g2.set_addr(only_p2, d_a0.dev_addr + 128u);  // partial overlap!
      bool threw_g2_alias = false;
      try {
        stream.launch(ex_g2);
      } catch (const std::invalid_argument&) {
        threw_g2_alias = true;
      }
      if (!threw_g2_alias) {
        printf("  Test G2 FAIL: overlapping standalone require_disjoint PatchSlots were not rejected!\n");
        return 1;
      }
      if (!check_all_nan(d_mid.dev_addr, kOutBytes, "G2-alias-sentinel")) return 1;

      ex_g2.set_addr(only_p2, d_a0.dev_addr + 256u);  // exact adjacent disjoint -> OK!
      stream.launch(ex_g2);
      stream.sync();
      if (!verify_bf16(d_mid.dev_addr, a0_f32, 1.0f, 0.0f, "G2-disjoint")) return 1;

      printf("  Test G (Graph-wide require_disjoint after record() + standalone PatchSlots) PASS!\n");

    // ------------------------------------------------------------------
    // Test H (F6 / L0-15): Nested eager-batch abort poisons enclosing batch
    // ------------------------------------------------------------------
    {
      auto expect_throw = [](auto&& fn) -> bool {
        try {
          fn();
          return false;
        } catch (const std::exception&) {
          return true;
        }
      };

      // H1: Outer begin -> op -> inner begin -> inner abort -> post-abort op/begin/end throw,
      //     and the discarded op never executes (sentinel remains untouched).
      dev->memset_u32(d_mid.dev_addr, kBf16NaN32, kOutBytes);
      stream.begin_eager_batch();
      stream.gemm({d_a0.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                   DType::BF16, DType::BF16, /*trans_b=*/true});
      stream.begin_eager_batch();
      stream.abort_eager_batch();
      if (!expect_throw([&] { stream.begin_eager_batch(); }) ||
          !expect_throw([&] {
            stream.gemm({d_a0.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                         DType::BF16, DType::BF16, /*trans_b=*/true});
          }) ||
          !expect_throw([&] { stream.barrier(); }) ||
          !expect_throw([&] { stream.end_eager_batch(); })) {
        printf("  Test H1 FAIL: poisoned enclosing eager batch did not reject post-abort op/end!\n");
        return 1;
      }
      stream.sync();
      if (stream.is_eager_batching() ||
          !check_all_nan(d_mid.dev_addr, kOutBytes, "H1-aborted-sentinel")) {
        printf("  Test H1 FAIL: aborted eager batch executed or leaked batch state!\n");
        return 1;
      }

      // H2: 3-level nesting — L3 abort poisons L2 (end throws) and L1 (abort clears cleanly).
      stream.begin_eager_batch();
      stream.begin_eager_batch();
      stream.begin_eager_batch();
      stream.abort_eager_batch();  // depth 3 -> 2, aborted=true
      if (!expect_throw([&] { stream.end_eager_batch(); })) {  // depth 2 -> 1, still aborted
        printf("  Test H2 FAIL: middle end_eager_batch() did not throw after L3 abort!\n");
        return 1;
      }
      stream.abort_eager_batch();  // depth 1 -> 0, aborted=false
      if (stream.is_eager_batching()) {
        printf("  Test H2 FAIL: stream stayed in eager batch after outer abort!\n");
        return 1;
      }

      // H3: Subsequent clean eager batch succeeds with bit-exact output.
      stream.run_batched([&] {
        stream.gemm({d_a0.dev_addr, d_b.dev_addr, d_mid.dev_addr, M, N, K,
                     DType::BF16, DType::BF16, /*trans_b=*/true});
      });
      stream.sync();
      if (!verify_bf16(d_mid.dev_addr, a0_f32, 1.0f, 0.0f, "H3-recovery")) return 1;
      printf("  Test H (F6 nested eager-batch abort propagation + clean recovery) PASS!\n");
    }
    }
  }

  printf("=== TEST 04 PASSED ===\n");
  return 0;
}
