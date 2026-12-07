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
  // Round-to-nearest-even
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

// IEEE E4M3 (Gaudi2 FP8_143 with exponent bias 7): 1 sign | 4 exp | 3 mantissa
// Normal: (-1)^s * 2^(e-7) * (1 + m/8); Subnormal (e==0): (-1)^s * 2^(-6) * (m/8).
uint8_t make_fp8_143(bool neg, uint8_t exp4, uint8_t mant3) {
  return static_cast<uint8_t>(((neg ? 1u : 0u) << 7) | ((exp4 & 0xFu) << 3) | (mant3 & 0x7u));
}

float fp8_143_to_f32(uint8_t v, int bias = 7) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const int e = (v >> 3) & 0xFu;
  const int m = v & 0x7u;
  if (e == 0) {
    return sign * std::ldexp(static_cast<float>(m) / 8.0f, 1 - bias);
  }
  return sign * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - bias);
}

void upload_bytes(const Device& dev, Stream& tx, const void* src, uint64_t dst,
                  size_t bytes) {
  auto stage = dev.alloc_host_pinned(bytes);
  std::memcpy(stage.host_ptr, src, bytes);
  tx.pdma_copy(stage.dev_addr, dst, static_cast<uint32_t>(bytes),
               PDMA_DIR_HOST2DEV, SCAL_PDMA_TX_DATA_GROUP);
  tx.sync();
}

void download_bytes(const Device& dev, Stream& rx, uint64_t src, void* dst,
                    size_t bytes) {
  auto stage = dev.alloc_host_pinned(bytes);
  std::memset(stage.host_ptr, 0, bytes);
  rx.pdma_copy(src, stage.dev_addr, static_cast<uint32_t>(bytes),
               PDMA_DIR_DEV2HOST, SCAL_PDMA_RX_GROUP);
  rx.sync();
  std::memcpy(dst, stage.host_ptr, bytes);
}

// Compute exact CPU FP32 reference for sampled rows/cols (fast even for 2048+ matrices)
double check_gemm_bf16_ref(uint32_t M, uint32_t N, uint32_t K, bool trans_b,
                           const std::vector<float>& a_f32,
                           const std::vector<float>& b_f32,
                           const std::vector<float>& c_got,
                           float scale = 1.0f, float bias = 0.0f) {
  double max_abs = 0.0;
  double max_rel = 0.0;
  // Check a comprehensive grid across all MME tiles (corners, interiors, boundaries)
  std::vector<uint32_t> rows;
  for (uint32_t r = 0; r < M; r += std::max(1u, M / 32u)) rows.push_back(r);
  rows.push_back(M - 1);
  if (M > 256) { rows.push_back(255); rows.push_back(256); }
  std::vector<uint32_t> cols;
  for (uint32_t c = 0; c < N; c += std::max(1u, N / 32u)) cols.push_back(c);
  cols.push_back(N - 1);
  if (N > 256) { cols.push_back(255); cols.push_back(256); }

  for (uint32_t r : rows) {
    for (uint32_t c : cols) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        const float av = a_f32[static_cast<size_t>(r) * K + k];
        const float bv = trans_b
            ? b_f32[static_cast<size_t>(c) * K + k]
            : b_f32[static_cast<size_t>(k) * N + c];
        acc += static_cast<double>(av) * static_cast<double>(bv);
      }
      const double ref = acc * scale + bias;
      const double got = c_got[static_cast<size_t>(r) * N + c];
      const double diff = std::fabs(got - ref);
      max_abs = std::max(max_abs, diff);
      if (std::fabs(ref) > 1e-3) {
        max_rel = std::max(max_rel, diff / std::fabs(ref));
      }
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

  printf("=== Gate 2: Bare-Metal MME (BF16 + IEEE FP8) + 48MB SRAM Ping-Pong (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  Stream tx(*dev, "pdma_tx0", "pdma_tx_completion_queue0");
  Stream rx(*dev, "pdma_rx0", "pdma_rx_completion_queue0");
  Stream compute(*dev, "compute0", "compute_completion_queue0");

  auto k_epilogue = TpcKernel::load(*dev, tx, epilogue_elf);

  // ---------------------------------------------------------------------------
  // Test A: BF16 AB GEMM (512 x 1024 x 768) across BOTH MMEs + Hardware A-SB reuse
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t M = 512, N = 1024, K = 768;
    std::vector<uint16_t> h_a(M * K), h_b(K * N), h_c(M * N, 0xDEAD);
    std::vector<float> a_f32(M * K), b_f32(K * N), c_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 13 + 7) % 17) - 8) * 0.125f;
      h_a[i] = f32_to_bf16(v);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 29 + 3) % 19) - 9) * 0.125f;
      h_b[i] = f32_to_bf16(v);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 2, 256);
    upload_bytes(*dev, tx, h_a.data(), d_a.dev_addr, h_a.size() * 2);
    upload_bytes(*dev, tx, h_b.data(), d_b.dev_addr, h_b.size() * 2);

    GraphBuilder gb;
    GemmParams gp;
    gp.addr_a = d_a.dev_addr;
    gp.addr_b = d_b.dev_addr;
    gp.addr_c = d_c.dev_addr;
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16;
    gp.dtype_out = DType::BF16;
    gp.trans_b = false;
    gb.add_gemm(gp);

    auto graph = gb.compile(*dev, tx);
    graph.launch(compute);
    compute.sync();

    download_bytes(*dev, rx, d_c.dev_addr, h_c.data(), h_c.size() * 2);
    for (size_t i = 0; i < c_f32.size(); ++i) c_f32[i] = bf16_to_f32(h_c[i]);

    printf("  Test A (BF16 AB 512x1024x768, 2xMME + A-SB reuse, %zu acts):\n",
           graph.num_mme_ops());
    double rel = check_gemm_bf16_ref(M, N, K, false, a_f32, b_f32, c_f32);
    if (rel > 0.015) {
      printf("  Test A FAIL!\n");
      return 1;
    }
    printf("  Test A PASS!\n");
  }

  // ---------------------------------------------------------------------------
  // Test B: BF16 ABT (LLM Y = X @ W^T): small-M FP32 out (64x512x512) + large-K (256x1024x4096)
  // ---------------------------------------------------------------------------
  {
    // B1: 64 x 512 x 512 ABT -> FP32 (decode-like small M, FP32 output)
    constexpr uint32_t M = 64, N = 512, K = 512;
    std::vector<uint16_t> h_a(M * K), h_b(N * K);
    std::vector<float> a_f32(M * K), b_f32(N * K), h_c(M * N, -1.0f);
    for (size_t i = 0; i < h_a.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 11 + 5) % 15) - 7) * 0.125f;
      h_a[i] = f32_to_bf16(v);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 17 + 1) % 13) - 6) * 0.125f;
      h_b[i] = f32_to_bf16(v);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 4, 256);
    upload_bytes(*dev, tx, h_a.data(), d_a.dev_addr, h_a.size() * 2);
    upload_bytes(*dev, tx, h_b.data(), d_b.dev_addr, h_b.size() * 2);

    GraphBuilder gb;
    GemmParams gp;
    gp.addr_a = d_a.dev_addr; gp.addr_b = d_b.dev_addr; gp.addr_c = d_c.dev_addr;
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    gb.add_gemm(gp);
    auto graph = gb.compile(*dev, tx);
    graph.launch(compute);
    compute.sync();

    download_bytes(*dev, rx, d_c.dev_addr, h_c.data(), h_c.size() * 4);
    printf("  Test B1 (BF16 ABT -> FP32 64x512x512):\n");
    double rel = check_gemm_bf16_ref(M, N, K, true, a_f32, b_f32, h_c);
    if (rel > 0.005) {
      printf("  Test B1 FAIL!\n");
      return 1;
    }
    printf("  Test B1 PASS!\n");
  }
  {
    // B2: 256 x 1024 x 4096 ABT -> BF16 (K=4096 > SB capacity -> tests non-SB N-loop!)
    constexpr uint32_t M = 256, N = 1024, K = 4096;
    std::vector<uint16_t> h_a(M * K), h_b(N * K), h_c(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), c_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 7 + 3) % 9) - 4) * 0.0625f;
      h_a[i] = f32_to_bf16(v);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 19 + 5) % 11) - 5) * 0.0625f;
      h_b[i] = f32_to_bf16(v);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 2, 256);
    upload_bytes(*dev, tx, h_a.data(), d_a.dev_addr, h_a.size() * 2);
    upload_bytes(*dev, tx, h_b.data(), d_b.dev_addr, h_b.size() * 2);

    GraphBuilder gb;
    GemmParams gp;
    gp.addr_a = d_a.dev_addr; gp.addr_b = d_b.dev_addr; gp.addr_c = d_c.dev_addr;
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
    gp.trans_b = true;
    gb.add_gemm(gp);
    auto graph = gb.compile(*dev, tx);
    graph.launch(compute);
    compute.sync();

    download_bytes(*dev, rx, d_c.dev_addr, h_c.data(), h_c.size() * 2);
    for (size_t i = 0; i < c_f32.size(); ++i) c_f32[i] = bf16_to_f32(h_c[i]);
    printf("  Test B2 (BF16 ABT large-K 256x1024x4096, no-SB N-loop):\n");
    double rel = check_gemm_bf16_ref(M, N, K, true, a_f32, b_f32, c_f32);
    if (rel > 0.015) {
      printf("  Test B2 FAIL!\n");
      return 1;
    }
    printf("  Test B2 PASS!\n");
  }

  // ---------------------------------------------------------------------------
  // Test C: Native IEEE FP8_143 (E4M3 bias 7) -> BF16 ABT GEMM (512 x 1024 x 768)
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t M = 512, N = 1024, K = 768;
    std::vector<uint8_t> h_a(M * K), h_b(N * K);
    std::vector<uint16_t> h_c(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), c_f32(M * N);
    // Exact E4M3 codes (exp in [4..7], mant in [0..7], both signs)
    for (size_t i = 0; i < h_a.size(); ++i) {
      bool neg = ((i * 5 + 1) % 3) == 0;
      uint8_t exp4 = static_cast<uint8_t>(4u + (i % 4u));
      uint8_t mant3 = static_cast<uint8_t>((i * 7) % 8u);
      h_a[i] = make_fp8_143(neg, exp4, mant3);
      a_f32[i] = fp8_143_to_f32(h_a[i], 7);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      bool neg = ((i * 11 + 2) % 2) == 0;
      uint8_t exp4 = static_cast<uint8_t>(4u + ((i * 3) % 4u));
      uint8_t mant3 = static_cast<uint8_t>((i * 5 + 1) % 8u);
      h_b[i] = make_fp8_143(neg, exp4, mant3);
      b_f32[i] = fp8_143_to_f32(h_b[i], 7);
    }

    auto d_a = dev->alloc_hbm(h_a.size(), 256);
    auto d_b = dev->alloc_hbm(h_b.size(), 256);
    auto d_c = dev->alloc_hbm(h_c.size() * 2, 256);
    upload_bytes(*dev, tx, h_a.data(), d_a.dev_addr, h_a.size());
    upload_bytes(*dev, tx, h_b.data(), d_b.dev_addr, h_b.size());

    GraphBuilder gb;
    GemmParams gp;
    gp.addr_a = d_a.dev_addr; gp.addr_b = d_b.dev_addr; gp.addr_c = d_c.dev_addr;
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::BF16;
    gp.trans_b = true;
    gp.fp8_bias_a = 7; gp.fp8_bias_b = 7;
    gb.add_gemm(gp);
    auto graph = gb.compile(*dev, tx);
    graph.launch(compute);
    compute.sync();

    download_bytes(*dev, rx, d_c.dev_addr, h_c.data(), h_c.size() * 2);
    for (size_t i = 0; i < c_f32.size(); ++i) c_f32[i] = bf16_to_f32(h_c[i]);
    printf("  Test C (Native IEEE FP8_143 E4M3 bias=7 ABT -> BF16 512x1024x768):\n");
    double rel = check_gemm_bf16_ref(M, N, K, true, a_f32, b_f32, c_f32);
    if (rel > 0.015) {
      printf("  Test C FAIL!\n");
      return 1;
    }
    printf("  Test C PASS!\n");
  }

  // ---------------------------------------------------------------------------
  // Test D: ZERO-HBM-SPILL 48 MiB SRAM DOUBLE-BUFFERED MME <-> 24xTPC PING-PONG!
  // Computes Y[1536, 1024] = alpha * (A[1536, 512] @ B^T[1024, 512]) + beta
  // in 6 tiles of 256x1024 (512 KiB each) ping-ponging 3 full rounds across ONLY 2 SRAM slots (1 MiB):
  //   Tile 0: MME -> sram[0]              | (free)
  //   Tile 1: MME -> sram[1]              | TPC(sram[0] -> HBM[0], wait=MME_0)
  //   Tile 2: MME -> sram[0] (wait=TPC_0) | TPC(sram[1] -> HBM[1], wait=MME_1)
  //   ... (repeats for Tiles 3, 4, 5 exercising multi-round Virtual SOB delta waits!)
  // Proves bidirectional MME -> TPC AND TPC -> MME Hardware Virtual SOBs with ZERO HBM spill!
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t kTiles = 6;
    constexpr uint32_t kTileM = 256;
    constexpr uint32_t M = kTiles * kTileM;  // 1536
    constexpr uint32_t N = 1024;
    constexpr uint32_t K = 512;
    constexpr size_t kTileBytes = static_cast<size_t>(kTileM) * N * 2;  // 512 KiB

    const float alpha = 1.75f;
    const float beta = -2.25f;
    uint32_t alpha_bits = 0, beta_bits = 0;
    std::memcpy(&alpha_bits, &alpha, 4);
    std::memcpy(&beta_bits, &beta, 4);

    std::vector<uint16_t> h_a(M * K), h_b(N * K), h_y(M * N, 0);
    std::vector<float> a_f32(M * K), b_f32(N * K), y_f32(M * N);
    for (size_t i = 0; i < h_a.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 13 + 5) % 15) - 7) * 0.125f;
      h_a[i] = f32_to_bf16(v);
      a_f32[i] = bf16_to_f32(h_a[i]);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      float v = static_cast<float>(static_cast<int>((i * 23 + 3) % 17) - 8) * 0.125f;
      h_b[i] = f32_to_bf16(v);
      b_f32[i] = bf16_to_f32(h_b[i]);
    }

    auto d_a = dev->alloc_hbm(h_a.size() * 2, 256);
    auto d_b = dev->alloc_hbm(h_b.size() * 2, 256);
    auto d_y = dev->alloc_hbm(h_y.size() * 2, 256);
    upload_bytes(*dev, tx, h_a.data(), d_a.dev_addr, h_a.size() * 2);
    upload_bytes(*dev, tx, h_b.data(), d_b.dev_addr, h_b.size() * 2);

    auto sram = dev->make_sram_arena();
    const uint64_t sram_slot[2] = {
        sram.alloc(kTileBytes, 256),
        sram.alloc(kTileBytes, 256),
    };

    GraphBuilder gb;
    SyncToken slot_free_tok[2]{};  // When TPC finishes reading sram_slot[s]

    for (uint32_t t = 0; t < kTiles; ++t) {
      const uint32_t s = t & 1u;
      const uint64_t a_tile = d_a.dev_addr + static_cast<uint64_t>(t) * kTileM * K * 2;
      const uint64_t y_tile = d_y.dev_addr + static_cast<uint64_t>(t) * kTileM * N * 2;

      // MME writes GEMM tile directly into 48 MiB SRAM slot[s] (waits only if slot[s] was still read by TPC!)
      GemmParams gp;
      gp.addr_a = a_tile;
      gp.addr_b = d_b.dev_addr;
      gp.addr_c = sram_slot[s];
      gp.M = kTileM; gp.N = N; gp.K = K;
      gp.dtype_in = DType::BF16;
      gp.dtype_out = DType::BF16;
      gp.trans_b = true;
      SyncToken mme_done = gb.add_gemm(gp, slot_free_tok[s]);

      // 24xTPC waits on MME Virtual SOB, reads sram_slot[s], applies alpha*x+beta, writes final Y to HBM!
      // Grid: [N/128 = 8, kTileM = 256], box: [8, 11] -> 24 boxes (1 per TPC core)!
      TpcLaunchParams lp;
      lp.grid = {N / 128u, kTileM, 1, 1, 1};
      lp.box  = {N / 128u, 11u,    1, 1, 1};
      lp.srfs = {alpha_bits, beta_bits};
      slot_free_tok[s] = gb.add_tpc(
          k_epilogue,
          {TensorDesc::contiguous(sram_slot[s], DType::BF16, {N, kTileM}),
           TensorDesc::contiguous(y_tile, DType::BF16, {N, kTileM})},
          lp, mme_done);
    }

    auto graph = gb.compile(*dev, tx);
    graph.launch(compute);
    compute.sync();

    download_bytes(*dev, rx, d_y.dev_addr, h_y.data(), h_y.size() * 2);
    for (size_t i = 0; i < y_f32.size(); ++i) y_f32[i] = bf16_to_f32(h_y[i]);

    printf("  Test D (ZERO-HBM-SPILL 48MB SRAM Ping-Pong MME<->24xTPC, sram=[0x%lx, 0x%lx], %zu MME + %zu TPC ops):\n",
           (unsigned long)sram_slot[0], (unsigned long)sram_slot[1],
           graph.num_mme_ops(), graph.num_tpc_ops());
    double rel = check_gemm_bf16_ref(M, N, K, true, a_f32, b_f32, y_f32, alpha, beta);
    if (rel > 0.015) {
      printf("  Test D FAIL!\n");
      return 1;
    }
    printf("  Test D PASS!\n");

    // Stability + host launch overhead test across 320 launches (>2.5x CG 128 wraparounds!)
    constexpr int kBurst = 32;
    constexpr int kBursts = 10;
    for (int i = 0; i < 8; ++i) graph.launch(compute);
    compute.sync();

    double sub_us_tot = 0.0, hw_us_tot = 0.0;
    for (int b = 0; b < kBursts; ++b) {
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBurst; ++i) graph.launch(compute);
      auto t_sub = std::chrono::steady_clock::now();
      compute.sync();
      auto t_done = std::chrono::steady_clock::now();
      sub_us_tot += std::chrono::duration<double, std::micro>(t_sub - t0).count();
      hw_us_tot += std::chrono::duration<double, std::micro>(t_done - t0).count();
    }
    const int n_runs = kBurst * kBursts;
    printf("  Test D-PERF (%d launches, CG wrap stress): host submit = %.3f us/graph, HW e2e = %.2f us/graph\n",
           n_runs, sub_us_tot / n_runs, hw_us_tot / n_runs);
  }

  // ---------------------------------------------------------------------------
  // Test E: Sustained Silicon TFLOPS Benchmark (2048 x 2048 x 2048 BF16 & FP8_143)
  // ---------------------------------------------------------------------------
  auto bench_tflops = [&](const char* label, DType dt_in, DType dt_out,
                          uint32_t M, uint32_t N, uint32_t K) {
    const size_t in_b = (dt_in == DType::FP8_143) ? 1u : 2u;
    const size_t out_b = (dt_out == DType::FP32) ? 4u : 2u;
    auto d_a = dev->alloc_hbm(static_cast<size_t>(M) * K * in_b, 256);
    auto d_b = dev->alloc_hbm(static_cast<size_t>(N) * K * in_b, 256);
    auto d_c = dev->alloc_hbm(static_cast<size_t>(M) * N * out_b, 256);

    GraphBuilder gb;
    GemmParams gp;
    gp.addr_a = d_a.dev_addr; gp.addr_b = d_b.dev_addr; gp.addr_c = d_c.dev_addr;
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = dt_in; gp.dtype_out = dt_out;
    gp.trans_b = true;
    gp.fp8_bias_a = 7; gp.fp8_bias_b = 7;
    gb.add_gemm(gp);
    auto graph = gb.compile(*dev, tx);

    for (int i = 0; i < 4; ++i) graph.launch(compute);
    compute.sync();

    constexpr int kIters = 24;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) graph.launch(compute);
    auto t_sub = std::chrono::steady_clock::now();
    compute.sync();
    auto t1 = std::chrono::steady_clock::now();

    const double sub_us =
        std::chrono::duration<double, std::micro>(t_sub - t0).count() / kIters;
    const double hw_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const double flops = 2.0 * M * N * K;
    const double tflops = flops / (hw_us * 1e6);
    printf("  Test E (%s %ux%ux%u): host submit = %.3f us, HW = %.2f us -> %.1f TFLOPS\n",
           label, M, N, K, sub_us, hw_us, tflops);
  };

  bench_tflops("BF16->BF16 ABT", DType::BF16, DType::BF16, 2048, 2048, 2048);
  bench_tflops("FP8_143->BF16 ABT", DType::FP8_143, DType::BF16, 2048, 2048, 2048);
  bench_tflops("FP8_143->BF16 ABT", DType::FP8_143, DType::BF16, 2048, 4096, 4096);

  printf("=== GATE 2 PASSED ===\n");
  return 0;
}
