// SPDX-License-Identifier: Apache-2.0
// Real-silicon GaudiRT-native StreamProfiler JSON export regression gate (Step 3 S3-15).
#include "gaudirt/gaudirt.hpp"
#include "gaudirt/ops.hpp"
#include "gaudirt/profiler.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                              \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

namespace {

uint64_t find_u64(const std::string& json, const std::string& key) {
  const std::string pat = "\"" + key + "\": ";
  const size_t pos = json.find(pat);
  REQUIRE(pos != std::string::npos);
  const char* p = json.c_str() + pos + pat.size();
  char* end = nullptr;
  const unsigned long long v = std::strtoull(p, &end, 10);
  REQUIRE(end != p);
  return static_cast<uint64_t>(v);
}

bool has_substr(const std::string& s, const std::string& sub) {
  return s.find(sub) != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace gaudirt;
  using namespace gaudirt::ops;
  const uint32_t mod_id = (argc > 1) ? static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 4u;
  auto dev = Device::open(mod_id);
  auto st = dev->create_stream(StreamKind::Compute, 0u);
  KernelCacheOptions kopts{};
  const std::filesystem::path jit_dir =
      std::filesystem::temp_directory_path() / ("grt_test12_jit_" + std::to_string(mod_id));
  kopts.jit_cache_dir = jit_dir.string();
  struct CleanupJit {
    std::filesystem::path p;
    ~CleanupJit() { std::error_code ec; std::filesystem::remove_all(p, ec); }
  } cleanup_jit{jit_dir};
  KernelCache cache(*dev, kopts);

  constexpr uint32_t M = 128u, N = 128u, K = 128u;
  constexpr size_t kBf16Bytes = static_cast<size_t>(M) * K * 2u;  // 32768
  constexpr size_t kFp8Bytes = static_cast<size_t>(M) * K * 1u;   // 16384
  constexpr uint64_t kGemmFlops = 2ull * M * N * K;

  Buffer a_hbm = dev->alloc_hbm(kBf16Bytes, 256u);
  Buffer b_hbm = dev->alloc_hbm(kBf16Bytes, 256u);
  Buffer c_hbm = dev->alloc_hbm(kBf16Bytes, 256u);
  std::vector<uint8_t> zeros(kBf16Bytes, 0u);
  dev->copy_h2d(a_hbm.dev_addr, zeros.data(), kBf16Bytes);
  dev->copy_h2d(b_hbm.dev_addr, zeros.data(), kBf16Bytes);
  dev->copy_h2d(c_hbm.dev_addr, zeros.data(), kBf16Bytes);

  // 0. Empty report schema check.
  {
    const std::string je = StreamProfiler::empty_report_json();
    REQUIRE(has_substr(je, "\"timing_complete\": true"));
    REQUIRE(has_substr(je, "\"bubble_pct\": null"));
    REQUIRE(has_substr(je, "\"achieved_tflops\": null"));
    REQUIRE(has_substr(je, "\"physical_overlap_pct\": null"));
    REQUIRE(!has_substr(je, "\"active_pct\""));
    StreamProfiler p(*dev, st, 256u);
    REQUIRE(p.export_json() == je);
    std::printf("  [PASS] 0. empty_report_json schema parity & null gating\n");
  }

  // 1. 64x create/enable/submit/export/destroy lifecycle (cached ts_pool reuse, no leak).
  {
    for (int i = 0; i < 64; ++i) {
      StreamProfiler p(*dev, st, 256u);
      p.set_enabled(true);
      st.edma_copy(c_hbm.addr(), a_hbm.addr(), 4096u);
      const std::string js = p.export_json();
      if (!has_substr(js, "\"timing_complete\": true")) {
        std::fprintf(stderr, "subtest 1 iter=%d json:\n%s\n", i, js.c_str());
      }
      REQUIRE(has_substr(js, "\"timing_complete\": true"));
      REQUIRE(has_substr(js, "\"hw_timestamps_overflow\": 0"));
      REQUIRE(has_substr(js, "\"hw_timestamps_unresolved\": 0"));
      REQUIRE(has_substr(js, "\"hw_timestamps_non_monotonic\": 0"));
      REQUIRE(find_u64(js, "total_dispatches") == 1u);
    }
    std::printf("  [PASS] 1. 64x StreamProfiler create/enable/export/destroy lifecycle\n");
  }

  // 2. Patched GraphExec GEMM bound to HBM vs SRAM (S3-01).
  {
    const uint64_t sb = dev->props().sram_base;
    Graph g;
    AddrRef pa = g.param_addr(a_hbm.dev_addr);
    AddrRef pb = g.param_addr(b_hbm.dev_addr);
    AddrRef pc = g.param_addr(c_hbm.dev_addr);
    GemmParams gp{};
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
    gp.addr_a = pa; gp.addr_b = pb; gp.addr_c = pc;
    g.add_gemm(gp);
    GraphExec ex = g.compile(*dev);

    StreamProfiler p(*dev, st, 256u);
    p.set_enabled(true);
    ex.launch(st);
    const std::string j_all_hbm = p.export_json();
    REQUIRE(has_substr(j_all_hbm, "\"accounting_complete\": true"));
    REQUIRE(find_u64(j_all_hbm, "necessary_bytes") == 3ull * kBf16Bytes);

    p.reset();
    ex.set_addr(pa, sb + 0x10000ull);
    ex.launch(st);
    const std::string j_1sram = p.export_json();
    REQUIRE(find_u64(j_1sram, "necessary_bytes") == 2ull * kBf16Bytes);

    p.reset();
    ex.set_addr(pb, sb + 0x20000ull);
    ex.set_addr(pc, sb + 0x30000ull);
    ex.launch(st);
    const std::string j_all_sram = p.export_json();
    REQUIRE(find_u64(j_all_sram, "necessary_bytes") == 0ull);
    std::printf("  [PASS] 2. Patched GEMM HBM vs SRAM launch-time resolution (98304 -> 65536 -> 0)\n");
  }

  // 3. FP16 vs BF16 vs FP8_143 GEMM FLOP bucketing (S3-07).
  {
    auto run_dt = [&](DType dt) -> std::string {
      StreamProfiler p(*dev, st, 256u);
      p.set_enabled(true);
      GemmParams gp{};
      gp.M = M; gp.N = N; gp.K = K;
      gp.dtype_in = dt; gp.dtype_out = (dt == DType::FP8_143) ? DType::BF16 : dt;
      gp.addr_a = a_hbm.dev_addr; gp.addr_b = b_hbm.dev_addr; gp.addr_c = c_hbm.dev_addr;
      st.gemm(gp);
      return p.export_json();
    };
    const std::string j_bf16 = run_dt(DType::BF16);
    const std::string j_fp16 = run_dt(DType::FP16);
    const std::string j_fp8 = run_dt(DType::FP8_143);
    REQUIRE(find_u64(j_bf16, "bf16_flops") == kGemmFlops && find_u64(j_bf16, "fp16_flops") == 0u);
    REQUIRE(find_u64(j_fp16, "fp16_flops") == kGemmFlops && find_u64(j_fp16, "bf16_flops") == 0u);
    REQUIRE(find_u64(j_fp8, "fp8_flops") == kGemmFlops && find_u64(j_fp8, "bf16_flops") == 0u);
    REQUIRE(find_u64(j_fp8, "necessary_bytes") == 2ull * kFp8Bytes + kBf16Bytes);
    std::printf("  [PASS] 3. Distinct BF16 / FP16 / FP8_143 FLOP bucketing\n");
  }

  // 4. In-place rms_norm reports 2x (not 3x) logical HBM bytes (N3-06).
  {
    constexpr uint32_t R = 128u, D = 1024u;
    constexpr size_t x_bytes = static_cast<size_t>(R) * D * 2u;
    constexpr size_t w_bytes = static_cast<size_t>(D) * 2u;
    Buffer x = dev->alloc_hbm(x_bytes, 256u);
    Buffer w = dev->alloc_hbm(w_bytes, 256u);
    std::vector<uint8_t> zx(x_bytes, 0u);
    dev->copy_h2d(x.dev_addr, zx.data(), x_bytes);
    dev->copy_h2d(w.dev_addr, zx.data(), w_bytes);
    StreamProfiler p(*dev, st, 256u);
    p.set_enabled(true);
    rms_norm(st, cache, x.addr(), w.addr(), x.addr(), R, D, 1e-5f);
    const std::string js = p.export_json();
    const uint64_t nec = find_u64(js, "necessary_bytes");
    REQUIRE(nec == 2ull * x_bytes + w_bytes);
    std::printf("  [PASS] 4. In-place rms_norm_bf16 counts 2x+w (%llu B, not 3x)\n",
                static_cast<unsigned long long>(nec));
  }

  // 5. row_gather(skip_negative=true) -> DynamicUnknown (S3-14).
  {
    Buffer src = dev->alloc_hbm(1024u * 64u * 2u, 256u);
    Buffer idx = dev->alloc_hbm(16u * 4u, 256u);
    Buffer out = dev->alloc_hbm(16u * 64u * 2u, 256u);
    std::vector<int32_t> hidx(16u, -1);
    dev->copy_h2d(idx.dev_addr, hidx.data(), hidx.size() * 4u);
    StreamProfiler p(*dev, st, 256u);
    p.set_enabled(true);
    row_gather(st, cache, src.addr(), idx.addr(), out.addr(),
               16u, 1024u, 64u, DType::BF16, /*indices_are_i64=*/false,
               /*skip_negative=*/true);
    const std::string js = p.export_json();
    REQUIRE(has_substr(js, "\"accounting_complete\": false"));
    REQUIRE(has_substr(js, "\"achieved_gbs\": null"));
    REQUIRE(has_substr(js, "\"peak_util_pct\": null"));
    std::printf("  [PASS] 5. row_gather(skip_negative=true) reports DynamicUnknown + null\n");
  }

  // 6. Multi-graph replay keeps distinct graph_id steps separate (N3-08).
  {
    auto make_g = [&](uint32_t sz) {
      Graph g;
      g.add_edma_copy(c_hbm.addr(), a_hbm.addr(), sz);
      return g.compile(*dev);
    };
    GraphExec ga = make_g(256u);
    GraphExec gb = make_g(512u);
    StreamProfiler p(*dev, st, 256u);
    p.set_enabled(true);
    ga.launch(st);
    gb.launch(st);
    const std::string js = p.export_json();
    const size_t p1 = js.find("\"graph_id\": ");
    REQUIRE(p1 != std::string::npos);
    const size_t p2 = js.find("\"graph_id\": ", p1 + 12u);
    REQUIRE(p2 != std::string::npos);
    REQUIRE(has_substr(js, "\"label\": \"compute\""));
    REQUIRE(has_substr(js, "\"fp16_tflops\":"));
    REQUIRE(!has_substr(js, "\"mme_category_hw_ms\""));
    REQUIRE(!has_substr(js, "\"hbm_gbps\""));
    std::printf("  [PASS] 6. Multi-graph replay separates graph_id in graph_replays.steps\n");
  }

  // 7. Pass-2 predicated MME snapshot overhead isolation (N3-09).
  {
    SramArena sram = dev->sram_arena();
    SramSlice pred = sram.alloc(256u, 256u);
    std::vector<int32_t> hp(64u, 0);
    hp[3] = 1;
    dev->copy_h2d(pred.addr, hp.data(), 256u);
    Graph g;
    GemmParams gp{};
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
    gp.addr_a = a_hbm.dev_addr; gp.addr_b = b_hbm.dev_addr; gp.addr_c = c_hbm.dev_addr;
    gp.predicate = PredicateRef(pred.addr, 3u);
    g.add_gemm(gp);
    GraphExec ex = g.compile(*dev);

    StreamProfiler p(*dev, st, 256u);
    p.set_enabled(true);
    ex.launch(st);
    const std::string j1 = p.export_json();
    REQUIRE(find_u64(j1, "predicated_executed_mme_ops") == 1u);
    REQUIRE(find_u64(j1, "profiler_overhead_dispatches") >= 1u);
    REQUIRE(find_u64(j1, "total_dispatches") == 1u);

    hp[3] = 0;
    dev->copy_h2d(pred.addr, hp.data(), 256u);
    p.reset();
    ex.launch(st);
    const std::string j0 = p.export_json();
    REQUIRE(find_u64(j0, "predicated_executed_mme_ops") == 0u);
    REQUIRE(find_u64(j0, "predicated_skipped_mme_ops") == 1u);
    std::printf("  [PASS] 7. Pass-2 predicated MME snapshot isolation (exec=1/0, overhead isolated)\n");
  }

  // 8. Uninstrumented vs profiler-disabled spot-check.
  {
    Graph g;
    GemmParams gp{};
    gp.M = M; gp.N = N; gp.K = K;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
    gp.addr_a = a_hbm.dev_addr; gp.addr_b = b_hbm.dev_addr; gp.addr_c = c_hbm.dev_addr;
    g.add_gemm(gp);
    GraphExec ex = g.compile(*dev);
    auto bench = [&]() {
      for (int i = 0; i < 20; ++i) ex.launch(st);
      st.sync();
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 200; ++i) ex.launch(st);
      st.sync();
      const auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
    };
    const double a0 = bench();
    StreamProfiler p(*dev, st, 256u);
    const double b0 = bench();
    const double a1 = bench();
    std::printf("  [PERF] 8. Uninstrumented=%.2f/%.2f us vs disabled-profiler=%.2f us/launch\n",
                a0, a1, b0);
  }

  std::printf("=== TEST 12 PROFILER JSON SILICON GATE PASSED (Mod %u) ===\n", mod_id);
  return 0;
}
