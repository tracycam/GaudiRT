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
#include "numeric_check.hpp"

using namespace gaudirt;
using gaudirt::test::bf16_to_f32;
using gaudirt::test::f32_to_bf16;
using gaudirt::test::fp16_to_f32;
using gaudirt::test::f32_to_fp16;
using gaudirt::test::fp8_143_to_f32;
using gaudirt::test::make_fp8_143;
using gaudirt::test::fp8_152_to_f32;
using gaudirt::test::make_fp8_152;

namespace {

bool report_check(const char* label, const gaudirt::test::NumericCheckResult& res,
                  double atol, double rtol) {
  printf("    %-42s max_abs=%.4g max_rel=%.4g non_fin=%zu -> %s\n",
         label, res.max_abs, res.max_rel, res.non_finite_count,
         res.ok ? "OK" : "FAIL");
  if (!res.ok) {
    printf("    FIRST BAD idx=%zu: got=%.6g, ref=%.6g (atol=%.3g, rtol=%.3g)\n",
           res.first_bad_idx, res.first_bad_got, res.first_bad_ref, atol, rtol);
  }
  return res.ok;
}

// Fill deterministic low-dynamic-range matrices to avoid BF16/FP16/FP8 overflow.
void fill_input_matrix(DType dt, size_t count, uint32_t seed,
                       std::vector<uint8_t>& raw_out,
                       std::vector<float>& f32_out) {
  f32_out.resize(count);
  if (dt == DType::BF16) {
    raw_out.resize(count * 2);
    auto* p = reinterpret_cast<uint16_t*>(raw_out.data());
    for (size_t i = 0; i < count; ++i) {
      const float v = static_cast<float>(static_cast<int>((i * 13 + seed) % 17) - 8) * 0.0625f;
      p[i] = f32_to_bf16(v);
      f32_out[i] = bf16_to_f32(p[i]);
    }
  } else if (dt == DType::FP16) {
    raw_out.resize(count * 2);
    auto* p = reinterpret_cast<uint16_t*>(raw_out.data());
    for (size_t i = 0; i < count; ++i) {
      const float v = static_cast<float>(static_cast<int>((i * 17 + seed) % 15) - 7) * 0.0625f;
      p[i] = f32_to_fp16(v);
      f32_out[i] = fp16_to_f32(p[i]);
    }
  } else if (dt == DType::FP8_143) {
    raw_out.resize(count);
    for (size_t i = 0; i < count; ++i) {
      const bool neg = ((i * 7 + seed) & 1u) != 0u;
      const uint8_t exp = static_cast<uint8_t>(4u + ((i * 5 + seed) % 4u));
      const uint8_t man = static_cast<uint8_t>((i * 3 + seed) & 0x7u);
      raw_out[i] = make_fp8_143(neg, exp, man);
      f32_out[i] = fp8_143_to_f32(raw_out[i], 7);
    }
  } else if (dt == DType::FP8_152) {
    raw_out.resize(count);
    for (size_t i = 0; i < count; ++i) {
      const bool neg = ((i * 11 + seed) & 1u) != 0u;
      const uint8_t exp = static_cast<uint8_t>(12u + ((i * 3 + seed) % 4u));
      const uint8_t man = static_cast<uint8_t>((i * 5 + seed) & 0x3u);
      raw_out[i] = make_fp8_152(neg, exp, man);
      f32_out[i] = fp8_152_to_f32(raw_out[i], 15);
    }
  }
}

void unpack_output_to_f32(DType dt, const std::vector<uint8_t>& raw,
                          std::vector<float>& out_f32) {
  if (dt == DType::BF16) {
    const size_t n = raw.size() / 2;
    out_f32.resize(n);
    const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < n; ++i) out_f32[i] = bf16_to_f32(p[i]);
  } else if (dt == DType::FP16) {
    const size_t n = raw.size() / 2;
    out_f32.resize(n);
    const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < n; ++i) out_f32[i] = fp16_to_f32(p[i]);
  } else if (dt == DType::FP32) {
    const size_t n = raw.size() / 4;
    out_f32.resize(n);
    std::memcpy(out_f32.data(), raw.data(), n * 4);
  } else if (dt == DType::FP8_143) {
    out_f32.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out_f32[i] = fp8_143_to_f32(raw[i], 7);
  } else if (dt == DType::FP8_152) {
    out_f32.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out_f32[i] = fp8_152_to_f32(raw[i], 15);
  }
}

bool run_single_gemm_case(const Device& dev, Stream& stream, const char* name,
                          uint32_t M, uint32_t N, uint32_t K,
                          DType dt_in, DType dt_out, bool trans_b,
                          MmeGeometry geo, bool relu = false) {
  std::vector<uint8_t> raw_a, raw_b;
  std::vector<float> a_f32, b_f32, c_f32;
  fill_input_matrix(dt_in, static_cast<size_t>(M) * K, 7u, raw_a, a_f32);
  fill_input_matrix(dt_in, static_cast<size_t>(N) * K, 19u, raw_b, b_f32);

  const size_t c_bytes = static_cast<size_t>(M) * N * dtype_size(dt_out);
  std::vector<uint8_t> raw_c(c_bytes, 0xAA);

  auto d_a = dev.alloc_hbm(raw_a.size(), 256);
  auto d_b = dev.alloc_hbm(raw_b.size(), 256);
  auto d_c = dev.alloc_hbm(c_bytes, 256);
  dev.copy_h2d(d_a.dev_addr, raw_a.data(), raw_a.size());
  dev.copy_h2d(d_b.dev_addr, raw_b.data(), raw_b.size());
  dev.copy_h2d(d_c.dev_addr, raw_c.data(), raw_c.size());

  GemmParams p{};
  p.addr_a = d_a.dev_addr;
  p.addr_b = d_b.dev_addr;
  p.addr_c = d_c.dev_addr;
  p.M = M; p.N = N; p.K = K;
  p.dtype_in = dt_in;
  p.dtype_out = dt_out;
  p.trans_b = trans_b;
  p.relu = relu;
  p.geometry = geo;

  stream.gemm(p);
  stream.sync();

  dev.copy_d2h(raw_c.data(), d_c.dev_addr, c_bytes);
  unpack_output_to_f32(dt_out, raw_c, c_f32);

  const double atol = (dt_out == DType::FP32)    ? 2e-2
                    : (dt_out == DType::FP8_143) ? 0.25
                    : (dt_out == DType::FP8_152) ? 0.50
                                                 : 5e-2;
  const double rtol = (dt_out == DType::FP32)    ? 2e-3
                    : (dt_out == DType::FP8_143) ? 0.14
                    : (dt_out == DType::FP8_152) ? 0.28
                                                 : 2e-2;
  auto res = gaudirt::test::check_gemm_ref(M, N, K, trans_b, a_f32, b_f32,
                                           c_f32, atol, rtol, 1.0f, 0.0f,
                                           nullptr, relu);
  return report_check(name, res, atol, rtol);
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

  printf("=== Test 05: Stage 2 Multi-Geometry MME + BMM + RMW + 5xEDMA (mod=%u) ===\n",
         mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);
  auto k_epilogue = TpcKernel::load(*dev, epilogue_elf);

  // ===========================================================================
  // 1. All 3 Native MME Geometries (4w1h, 2w2h, 1w4h) x (AB, ABT) x DTypes
  // ===========================================================================
  printf("\n[1] 3 Native MME Geometries x (AB, ABT) x (BF16, FP16, FP8_143, FP8_152, FP32 out)...\n");
  struct GeoCase {
    const char* name;
    uint32_t M, N, K;
    DType in_dt, out_dt;
    bool trans_b;
    MmeGeometry geo;
    bool relu;
  };
  const GeoCase geo_cases[] = {
      {"4w1h BF16 AB  (37x513x128)",    37,  513, 128, DType::BF16,    DType::BF16, false, MmeGeometry::G_4w1h, false},
      {"4w1h BF16 ABT (128x1024x256)", 128, 1024, 256, DType::BF16,    DType::BF16, true,  MmeGeometry::G_4w1h, false},
      {"4w1h FP8_143 AB (64x1024x128)", 64, 1024, 128, DType::FP8_143, DType::BF16, false, MmeGeometry::G_4w1h, false},
      {"4w1h FP8_152 ABT(128x512x128)",128,  512, 128, DType::FP8_152, DType::FP32, true,  MmeGeometry::G_4w1h, true},
      {"4w1h FP16 AB  (96x768x128)",    96,  768, 128, DType::FP16,    DType::FP16, false, MmeGeometry::G_4w1h, false},

      {"2w2h BF16 AB  (300x300x128)",  300,  300, 128, DType::BF16,    DType::BF16, false, MmeGeometry::G_2w2h, false},
      {"2w2h FP16 ABT (256x512x256)",  256,  512, 256, DType::FP16,    DType::FP32, true,  MmeGeometry::G_2w2h, false},
      {"2w2h FP8_152 AB (256x512x128)",256,  512, 128, DType::FP8_152, DType::BF16, false, MmeGeometry::G_2w2h, false},

      {"1w4h BF16 AB  (517x96x128)",   517,   96, 128, DType::BF16,    DType::BF16, false, MmeGeometry::G_1w4h, false},
      {"1w4h BF16 ABT (1024x128x256)",1024,  128, 256, DType::BF16,    DType::BF16, true,  MmeGeometry::G_1w4h, false},
      {"1w4h FP8_143 AB (512x256x128)",512,  256, 128, DType::FP8_143, DType::BF16, false, MmeGeometry::G_1w4h, false},
      {"1w4h FP8_143 ABT(512x128x128)",512,  128, 128, DType::FP8_143, DType::FP32, true,  MmeGeometry::G_1w4h, true},
      {"1w4h FP16 AB  (640x128x128)",  640,  128, 128, DType::FP16,    DType::FP16, false, MmeGeometry::G_1w4h, false},
      {"2w2h FP8_143->FP8_143 ABT",    256,  512, 128, DType::FP8_143, DType::FP8_143, true, MmeGeometry::G_2w2h, false},
      {"2w2h FP8_152->FP8_152 AB",     256,  256, 128, DType::FP8_152, DType::FP8_152, false, MmeGeometry::G_2w2h, false},
  };
  for (const auto& gc : geo_cases) {
    if (!run_single_gemm_case(*dev, stream, gc.name, gc.M, gc.N, gc.K,
                              gc.in_dt, gc.out_dt, gc.trans_b, gc.geo, gc.relu)) {
      return 1;
    }
  }

  // ===========================================================================
  // 2. Symmetric A-SB & B-SB Reuse + K-Chunked On-Chip EU Accumulation (K=5120)
  // ===========================================================================
  printf("\n[2] Symmetric A-SB / B-SB Reuse & K=5120 On-Chip K-Chunk Accumulation...\n");
  if (!run_single_gemm_case(*dev, stream, "B-SB reuse BF16 AB  (1536x256x512)",
                            1536, 256, 512, DType::BF16, DType::BF16, false,
                            MmeGeometry::G_2w2h)) return 1;
  if (!run_single_gemm_case(*dev, stream, "B-SB reuse BF16 ABT (1536x256x5120 K-chk)",
                            1536, 256, 5120, DType::BF16, DType::BF16, true,
                            MmeGeometry::G_2w2h)) return 1;
  if (!run_single_gemm_case(*dev, stream, "A-SB reuse BF16 ABT (256x1024x5120 K-chk)",
                            256, 1024, 5120, DType::BF16, DType::BF16, true,
                            MmeGeometry::G_2w2h)) return 1;
  if (!run_single_gemm_case(*dev, stream, "A-SB reuse 4w1h ABT (128x2048x5120 K-chk)",
                            128, 2048, 5120, DType::BF16, DType::BF16, true,
                            MmeGeometry::G_4w1h)) return 1;

  // Unaligned !trans_b B-SB regression (K=1408/2560 BF16 & K=5120 FP8 with non-128B row
  // stride or +64B base offset must K-chunk safely without SB deadlock, while aligned stays 1 act).
  if (!run_single_gemm_case(*dev, stream, "B-SB aligned   !trans_b BF16 (1024x256x2560)",
                            1024, 256, 2560, DType::BF16, DType::BF16, false,
                            MmeGeometry::G_2w2h)) return 1;
  if (!run_single_gemm_case(*dev, stream, "B-SB unaligned !trans_b BF16 (1024x254x1408)",
                            1024, 254, 1408, DType::BF16, DType::BF16, false,
                            MmeGeometry::G_2w2h)) return 1;
  if (!run_single_gemm_case(*dev, stream, "B-SB unaligned !trans_b FP8  (1024x252x5120)",
                            1024, 252, 5120, DType::FP8_143, DType::BF16, false,
                            MmeGeometry::G_2w2h)) return 1;
  {
    // Unaligned base address (addr_b + 64B) with aligned N=256, K=2560
    constexpr uint32_t M = 1024, N = 256, K = 2560;
    std::vector<uint8_t> raw_a, raw_b;
    std::vector<float> a_f32, b_f32, c_f32;
    fill_input_matrix(DType::BF16, static_cast<size_t>(M) * K, 11u, raw_a, a_f32);
    fill_input_matrix(DType::BF16, static_cast<size_t>(K) * N, 23u, raw_b, b_f32);
    auto d_a = dev->alloc_hbm(raw_a.size(), 256);
    auto d_b = dev->alloc_hbm(raw_b.size() + 128, 256);
    auto d_c = dev->alloc_hbm(static_cast<size_t>(M) * N * 2, 256);
    dev->copy_h2d(d_a.dev_addr, raw_a.data(), raw_a.size());
    dev->copy_h2d(d_b.dev_addr + 64, raw_b.data(), raw_b.size());
    GemmParams p{};
    p.addr_a = d_a.dev_addr;
    p.addr_b = d_b.dev_addr + 64;
    p.addr_c = d_c.dev_addr;
    p.M = M; p.N = N; p.K = K;
    p.dtype_in = DType::BF16; p.dtype_out = DType::BF16;
    p.trans_b = false; p.geometry = MmeGeometry::G_2w2h;
    stream.gemm(p);
    stream.sync();
    std::vector<uint8_t> raw_c(static_cast<size_t>(M) * N * 2);
    dev->copy_d2h(raw_c.data(), d_c.dev_addr, raw_c.size());
    unpack_output_to_f32(DType::BF16, raw_c, c_f32);
    auto res = gaudirt::test::check_gemm_ref(M, N, K, false, a_f32, b_f32, c_f32, 0.25, 0.02);
    if (!report_check("B-SB addrB+64B !trans_b BF16 (1024x256x2560)", res, 0.25, 0.02)) {
      return 1;
    }
  }

  // ===========================================================================
  // 3. Hardware AXI RMW accumulate=true (C += A @ B) + Split-K with Auto-SOB
  // ===========================================================================
  printf("\n[3] Hardware AXI RMW accumulate=true (BF16, FP16, FP32) + Split-K...\n");
  for (DType out_dt : {DType::BF16, DType::FP16, DType::FP32}) {
    constexpr uint32_t M = 256, N = 512, K = 256;
    const DType in_dt = (out_dt == DType::FP16) ? DType::FP16 : DType::BF16;
    std::vector<uint8_t> raw_a, raw_b, raw_c0;
    std::vector<float> a_f32, b_f32, c0_f32, c_got;
    fill_input_matrix(in_dt, M * K, 3u, raw_a, a_f32);
    fill_input_matrix(in_dt, N * K, 11u, raw_b, b_f32);

    // Pre-populate C with non-zero residual matrix C0
    const size_t c_bytes = static_cast<size_t>(M) * N * dtype_size(out_dt);
    raw_c0.resize(c_bytes);
    c0_f32.resize(M * N);
    for (size_t i = 0; i < M * N; ++i) {
      const float v = static_cast<float>(static_cast<int>((i * 7 + 5) % 13) - 6) * 0.25f;
      if (out_dt == DType::BF16) {
        uint16_t b = f32_to_bf16(v);
        std::memcpy(raw_c0.data() + i * 2, &b, 2);
        c0_f32[i] = bf16_to_f32(b);
      } else if (out_dt == DType::FP16) {
        uint16_t h = f32_to_fp16(v);
        std::memcpy(raw_c0.data() + i * 2, &h, 2);
        c0_f32[i] = fp16_to_f32(h);
      } else {
        std::memcpy(raw_c0.data() + i * 4, &v, 4);
        c0_f32[i] = v;
      }
    }

    auto d_a = dev->alloc_hbm(raw_a.size(), 256);
    auto d_b = dev->alloc_hbm(raw_b.size(), 256);
    auto d_c = dev->alloc_hbm(c_bytes, 256);
    dev->copy_h2d(d_a.dev_addr, raw_a.data(), raw_a.size());
    dev->copy_h2d(d_b.dev_addr, raw_b.data(), raw_b.size());
    dev->copy_h2d(d_c.dev_addr, raw_c0.data(), raw_c0.size());

    // Capture 2-way Split-K inside ONE graph:
    //   Op 0: C += A[:, 0:K/2] @ B[0:K/2, :] (accumulate=true onto C0!)
    //   Op 1: C += A[:, K/2:K] @ B[K/2:K, :] (auto MME->MME Virtual SOB!)
    // Note: use trans_b=false with two distinct B halves and contiguous A slices.
    std::vector<uint8_t> raw_a0(M * (K / 2) * 2), raw_a1(M * (K / 2) * 2);
    for (uint32_t r = 0; r < M; ++r) {
      std::memcpy(raw_a0.data() + r * (K / 2) * 2, raw_a.data() + r * K * 2, (K / 2) * 2);
      std::memcpy(raw_a1.data() + r * (K / 2) * 2, raw_a.data() + (r * K + K / 2) * 2, (K / 2) * 2);
    }
    auto d_a0 = dev->alloc_hbm(raw_a0.size(), 256);
    auto d_a1 = dev->alloc_hbm(raw_a1.size(), 256);
    dev->copy_h2d(d_a0.dev_addr, raw_a0.data(), raw_a0.size());
    dev->copy_h2d(d_a1.dev_addr, raw_a1.data(), raw_a1.size());
    const uint64_t b1_addr = d_b.dev_addr + static_cast<uint64_t>(K / 2) * N * 2;

    stream.begin_capture();
    GemmParams s0{};
    s0.addr_a = d_a0.dev_addr; s0.addr_b = d_b.dev_addr; s0.addr_c = d_c.dev_addr;
    s0.M = M; s0.N = N; s0.K = K / 2;
    s0.dtype_in = in_dt; s0.dtype_out = out_dt;
    s0.accumulate = true;
    stream.gemm(s0);

    GemmParams s1 = s0;
    s1.addr_a = d_a1.dev_addr; s1.addr_b = b1_addr;
    stream.gemm(s1);
    auto exec = stream.end_capture();

    if (exec.num_virtual_sob_waits() == 0) {
      printf("FAIL: Split-K accumulate=true produced 0 MME->MME Virtual SOB waits!\n");
      return 1;
    }
    stream.launch(exec);
    stream.sync();

    std::vector<uint8_t> raw_out(c_bytes);
    dev->copy_d2h(raw_out.data(), d_c.dev_addr, c_bytes);
    unpack_output_to_f32(out_dt, raw_out, c_got);

    const char* lbl = (out_dt == DType::BF16) ? "RMW Split-K C0 + A@B (BF16)"
                    : (out_dt == DType::FP16) ? "RMW Split-K C0 + A@B (FP16)"
                                              : "RMW Split-K C0 + A@B (FP32)";
    const double atol = (out_dt == DType::FP32) ? 2e-2 : 6e-2;
    const double rtol = (out_dt == DType::FP32) ? 2e-3 : 2.5e-2;
    auto res = gaudirt::test::check_gemm_ref(M, N, K, false, a_f32, b_f32,
                                             c_got, atol, rtol, 1.0f, 0.0f, &c0_f32);
    if (!report_check(lbl, res, atol, rtol)) return 1;
  }

  // ===========================================================================
  // 4. Native 3D Batched GEMM (Contiguous + Broadcast stride_b=0 + Strided + Patch)
  // ===========================================================================
  printf("\n[4] Native 3D Batched GEMM (contiguous, broadcast stride_b=0, strided, patched)...\n");
  {
    // 4a. Contiguous batch=16 BF16 ABT
    constexpr uint32_t B = 16, M = 64, N = 256, K = 128;
    std::vector<uint8_t> raw_a, raw_b;
    std::vector<float> a_f32, b_f32;
    fill_input_matrix(DType::BF16, B * M * K, 31u, raw_a, a_f32);
    fill_input_matrix(DType::BF16, B * N * K, 47u, raw_b, b_f32);

    auto d_a = dev->alloc_hbm(raw_a.size(), 256);
    auto d_b = dev->alloc_hbm(raw_b.size(), 256);
    auto d_c = dev->alloc_hbm(static_cast<size_t>(B) * M * N * 2, 256);
    dev->copy_h2d(d_a.dev_addr, raw_a.data(), raw_a.size());
    dev->copy_h2d(d_b.dev_addr, raw_b.data(), raw_b.size());

    // Capture with hot-patchable AddrRef to verify BMM + PatchSlot together!
    stream.begin_capture();
    AddrRef pa = stream.param_addr();
    AddrRef pb = stream.param_addr();
    AddrRef pc = stream.param_addr();
    GemmParams bp{};
    bp.addr_a = pa; bp.addr_b = pb; bp.addr_c = pc;
    bp.M = M; bp.N = N; bp.K = K;
    bp.dtype_in = DType::BF16; bp.dtype_out = DType::BF16;
    bp.trans_b = true;
    bp.batch = B;
    stream.gemm(bp);
    auto bmm_exec = stream.end_capture();

    bmm_exec.set_addr(pa, d_a.dev_addr);
    bmm_exec.set_addr(pb, d_b.dev_addr);
    bmm_exec.set_addr(pc, d_c.dev_addr);
    stream.launch(bmm_exec);
    stream.sync();

    std::vector<uint8_t> raw_c(static_cast<size_t>(B) * M * N * 2);
    std::vector<float> c_f32;
    dev->copy_d2h(raw_c.data(), d_c.dev_addr, raw_c.size());
    unpack_output_to_f32(DType::BF16, raw_c, c_f32);

    gaudirt::test::NumericCheckResult agg{};
    for (uint32_t b = 0; b < B; ++b) {
      std::vector<float> ab(a_f32.begin() + b * M * K, a_f32.begin() + (b + 1) * M * K);
      std::vector<float> bb(b_f32.begin() + b * N * K, b_f32.begin() + (b + 1) * N * K);
      std::vector<float> cb(c_f32.begin() + b * M * N, c_f32.begin() + (b + 1) * M * N);
      auto r = gaudirt::test::check_gemm_ref(M, N, K, true, ab, bb, cb, 5e-2, 2e-2);
      agg.max_abs = std::max(agg.max_abs, r.max_abs);
      agg.max_rel = std::max(agg.max_rel, r.max_rel);
      agg.non_finite_count += r.non_finite_count;
      if (!r.ok && agg.ok) { agg = r; }
    }
    if (!report_check("3D BMM contiguous patched (16x64x256x128)", agg, 5e-2, 2e-2)) return 1;

    // 4b. Broadcast weights (stride_b = 0) + non-contiguous strided A & C
    constexpr uint32_t B2 = 6;
    constexpr uint32_t pad_a = 128, pad_c = 256;
    constexpr uint32_t stride_a = M * K + pad_a;
    constexpr uint32_t stride_c = M * N + pad_c;
    std::vector<uint8_t> raw_a2, raw_b2;
    std::vector<float> a2_f32, b2_f32;
    fill_input_matrix(DType::BF16, B2 * stride_a, 73u, raw_a2, a2_f32);
    fill_input_matrix(DType::BF16, K * N, 89u, raw_b2, b2_f32);

    auto d_a2 = dev->alloc_hbm(raw_a2.size(), 256);
    auto d_b2 = dev->alloc_hbm(raw_b2.size(), 256);
    auto d_c2 = dev->alloc_hbm(static_cast<size_t>(B2) * stride_c * 2, 256);
    std::vector<uint16_t> init_c2(B2 * stride_c, 0x3F80u);  // 1.0f sentinel in padding
    dev->copy_h2d(d_a2.dev_addr, raw_a2.data(), raw_a2.size());
    dev->copy_h2d(d_b2.dev_addr, raw_b2.data(), raw_b2.size());
    dev->copy_h2d(d_c2.dev_addr, init_c2.data(), init_c2.size() * 2);

    GemmParams bp2{};
    bp2.addr_a = d_a2.dev_addr; bp2.addr_b = d_b2.dev_addr; bp2.addr_c = d_c2.dev_addr;
    bp2.M = M; bp2.N = N; bp2.K = K;
    bp2.dtype_in = DType::BF16; bp2.dtype_out = DType::BF16;
    bp2.trans_b = false;
    bp2.batch = B2;
    bp2.stride_a = stride_a;
    bp2.stride_b = 0;  // broadcast!
    bp2.stride_c = stride_c;
    stream.gemm(bp2);
    stream.sync();

    std::vector<uint16_t> out_c2(B2 * stride_c);
    dev->copy_d2h(out_c2.data(), d_c2.dev_addr, out_c2.size() * 2);

    gaudirt::test::NumericCheckResult agg2{};
    for (uint32_t b = 0; b < B2; ++b) {
      std::vector<float> ab(a2_f32.begin() + b * stride_a,
                            a2_f32.begin() + b * stride_a + M * K);
      std::vector<float> cb(M * N);
      for (uint32_t i = 0; i < M * N; ++i) cb[i] = bf16_to_f32(out_c2[b * stride_c + i]);
      auto r = gaudirt::test::check_gemm_ref(M, N, K, false, ab, b2_f32, cb, 5e-2, 2e-2);
      agg2.max_abs = std::max(agg2.max_abs, r.max_abs);
      agg2.max_rel = std::max(agg2.max_rel, r.max_rel);
      agg2.non_finite_count += r.non_finite_count;
      if (!r.ok && agg2.ok) agg2 = r;

      // Verify inter-batch padding was NEVER clobbered
      for (uint32_t p_i = M * N; p_i < stride_c; ++p_i) {
        if (out_c2[b * stride_c + p_i] != 0x3F80u) {
          printf("FAIL: strided BMM clobbered padding at batch=%u off=%u (got 0x%04x)\n",
                 b, p_i, out_c2[b * stride_c + p_i]);
          return 1;
        }
      }
    }
    if (!report_check("3D BMM broadcast-B + strided-A/C (6x64x256)", agg2, 5e-2, 2e-2)) return 1;

    // 4c. Dual-core batch-split verification on odd total_n_tiles:
    //   - MoE w13-like N=1536 (3x512 G_4w1h), batch=4 & batch=5, BF16 & FP8_143->FP32,
    //     both trans_b=false and trans_b=true, plus PatchSlot hot-patch replay!
    //   - B-SB reuse trailing odd N-tile (M=512, N=768, K=128, batch=4, G_2w2h).
    struct BatchSplitCase {
      const char* label;
      uint32_t B, M, N, K;
      DType dt_in, dt_out;
      bool trans_b;
      MmeGeometry geo;
      bool test_patch;
    };
    const BatchSplitCase bs_cases[] = {
        {"BatchSplit 4x64x1536 BF16 NTB+Patch",   4,  64, 1536, 256, DType::BF16,    DType::BF16, false, MmeGeometry::Auto,   true},
        {"BatchSplit 5x64x1536 BF16 TB",          5,  64, 1536, 256, DType::BF16,    DType::BF16, true,  MmeGeometry::Auto,   false},
        {"BatchSplit 4x64x1536 FP8_143->FP32",    4,  64, 1536, 256, DType::FP8_143, DType::FP32, false, MmeGeometry::Auto,   true},
        {"BatchSplit BReuse 4x300x768 BF16",      4, 300,  768, 128, DType::BF16,    DType::BF16, false, MmeGeometry::G_2w2h, false},
    };
    for (const auto& tc : bs_cases) {
      const size_t a_mat = static_cast<size_t>(tc.M) * tc.K;
      const size_t b_mat = static_cast<size_t>(tc.K) * tc.N;
      const size_t c_mat = static_cast<size_t>(tc.M) * tc.N;
      const size_t out_b = dtype_size(tc.dt_out);

      const int rounds = tc.test_patch ? 2 : 1;
      std::vector<Buffer> d_as, d_bs, d_cs;
      std::vector<std::vector<float>> a_refs, b_refs;
      for (int r = 0; r < rounds; ++r) {
        std::vector<uint8_t> raw_a, raw_b;
        std::vector<float> fa, fb;
        fill_input_matrix(tc.dt_in, tc.B * a_mat, 100u + r * 31u + tc.N, raw_a, fa);
        fill_input_matrix(tc.dt_in, tc.B * b_mat, 200u + r * 47u + tc.K, raw_b, fb);
        d_as.push_back(dev->alloc_hbm(raw_a.size(), 256));
        d_bs.push_back(dev->alloc_hbm(raw_b.size(), 256));
        d_cs.push_back(dev->alloc_hbm(tc.B * c_mat * out_b, 256));
        dev->copy_h2d(d_as.back().dev_addr, raw_a.data(), raw_a.size());
        dev->copy_h2d(d_bs.back().dev_addr, raw_b.data(), raw_b.size());
        dev->memset_u32(d_cs.back().dev_addr, 0x7FC07FC0u, d_cs.back().size);  // NaN sentinel
        a_refs.push_back(std::move(fa));
        b_refs.push_back(std::move(fb));
      }

      GraphExec patched_exec;
      AddrRef pa, pb, pc;
      if (tc.test_patch) {
        Graph g;
        pa = g.param_addr(d_as[0].dev_addr);
        pb = g.param_addr(d_bs[0].dev_addr);
        pc = g.param_addr(d_cs[0].dev_addr);
        GemmParams gp{};
        gp.addr_a = pa; gp.addr_b = pb; gp.addr_c = pc;
        gp.M = tc.M; gp.N = tc.N; gp.K = tc.K;
        gp.batch = tc.B; gp.trans_b = tc.trans_b;
        gp.dtype_in = tc.dt_in; gp.dtype_out = tc.dt_out;
        gp.geometry = tc.geo;
        g.add_gemm(gp);
        patched_exec = g.compile(*dev);
      }

      gaudirt::test::NumericCheckResult agg{};
      for (int r = 0; r < rounds; ++r) {
        if (tc.test_patch) {
          patched_exec.set_addr(pa, d_as[r].dev_addr);
          patched_exec.set_addr(pb, d_bs[r].dev_addr);
          patched_exec.set_addr(pc, d_cs[r].dev_addr);
          stream.launch(patched_exec);
        } else {
          GemmParams gp{};
          gp.addr_a = d_as[r].dev_addr; gp.addr_b = d_bs[r].dev_addr; gp.addr_c = d_cs[r].dev_addr;
          gp.M = tc.M; gp.N = tc.N; gp.K = tc.K;
          gp.batch = tc.B; gp.trans_b = tc.trans_b;
          gp.dtype_in = tc.dt_in; gp.dtype_out = tc.dt_out;
          gp.geometry = tc.geo;
          stream.gemm(gp);
        }
        stream.sync();

        std::vector<uint8_t> raw_c(tc.B * c_mat * out_b);
        dev->copy_d2h(raw_c.data(), d_cs[r].dev_addr, raw_c.size());
        std::vector<float> fc;
        unpack_output_to_f32(tc.dt_out, raw_c, fc);
        const double atol = (tc.dt_out == DType::FP32) ? 1e-3 : 5e-2;
        const double rtol = (tc.dt_out == DType::FP32) ? 1e-3 : 2e-2;
        for (uint32_t b = 0; b < tc.B; ++b) {
          std::vector<float> ab(a_refs[r].begin() + b * a_mat, a_refs[r].begin() + (b + 1) * a_mat);
          std::vector<float> bb(b_refs[r].begin() + b * b_mat, b_refs[r].begin() + (b + 1) * b_mat);
          std::vector<float> cb(fc.begin() + b * c_mat, fc.begin() + (b + 1) * c_mat);
          auto res = gaudirt::test::check_gemm_ref(tc.M, tc.N, tc.K, tc.trans_b, ab, bb, cb, atol, rtol);
          agg.max_abs = std::max(agg.max_abs, res.max_abs);
          agg.max_rel = std::max(agg.max_rel, res.max_rel);
          agg.non_finite_count += res.non_finite_count;
          if (!res.ok && agg.ok) agg = res;
        }
      }
      const double atol = (tc.dt_out == DType::FP32) ? 1e-3 : 5e-2;
      const double rtol = (tc.dt_out == DType::FP32) ? 1e-3 : 2e-2;
      if (!report_check(tc.label, agg, atol, rtol)) return 1;
    }
  }

  // ===========================================================================
  // 5. Full M=1..2048 (N=K=5120) BF16 & FP8 Roofline Benchmark
  // ===========================================================================
  printf("\n[5] Full Roofline Report (N=K=5120, BF16 & FP8_143, M=1..2048)...\n");
  {
    constexpr uint32_t N = 5120, K = 5120, kMaxM = 2048;
    const uint32_t ms[] = {1, 2, 4, 8, 16, 32, 64, 128, 176, 256, 512, 1024, 2048};

    for (DType dt_in : {DType::BF16, DType::FP8_143}) {
      const size_t in_b = dtype_size(dt_in);
      auto d_a = dev->alloc_hbm(static_cast<size_t>(kMaxM) * K * in_b, 256);
      auto d_b = dev->alloc_hbm(static_cast<size_t>(N) * K * in_b, 256);
      auto d_c = dev->alloc_hbm(static_cast<size_t>(kMaxM) * N * 2, 256);
      dev->memset_u32(d_a.dev_addr, dt_in == DType::BF16 ? 0x3C003C00u : 0x38383838u, d_a.size);
      dev->memset_u32(d_b.dev_addr, dt_in == DType::BF16 ? 0x3C003C00u : 0x38383838u, d_b.size);

      printf("  --- %s (N=5120, K=5120, trans_b=true) ---\n",
             dt_in == DType::BF16 ? "BF16->BF16" : "FP8_143->BF16");
      printf("    %6s  %-5s  %4s  %9s  %8s  %10s\n",
             "M", "Geo", "Acts", "Time(us)", "TFLOPS", "Eff_TB/s");

      for (uint32_t M : ms) {
        GemmParams gp{};
        gp.addr_a = d_a.dev_addr; gp.addr_b = d_b.dev_addr; gp.addr_c = d_c.dev_addr;
        gp.M = M; gp.N = N; gp.K = K;
        gp.dtype_in = dt_in; gp.dtype_out = DType::BF16;
        gp.trans_b = true;
        gp.geometry = MmeGeometry::Auto;
        const MmeGeometry picked = select_mme_geometry(gp);

        stream.begin_capture();
        stream.gemm(gp);
        auto ex = stream.end_capture();

        for (int w = 0; w < 3; ++w) stream.launch(ex);
        stream.sync();

        const int iters = (M <= 128) ? 30 : 12;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) stream.launch(ex);
        stream.sync();
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double tflops = flops / (us * 1e6);
        const double min_bytes = static_cast<double>(M) * K * in_b +
                                 static_cast<double>(N) * K * in_b +
                                 static_cast<double>(M) * N * 2.0;
        const double tb_s = min_bytes / (us * 1e6);
        printf("    %6u  %-5s  %4zu  %9.1f  %8.2f  %10.3f\n",
               M, mme_geometry_name(picked), ex.num_mme_ops(), us, tflops, tb_s);
      }

      // Direct geometry comparison at M=16 (decode) and M=2048 (prefill)
      for (uint32_t M_cmp : {16u, 2048u}) {
        printf("    [Geo Compare %s M=%u]:", dt_in == DType::BF16 ? "BF16" : "FP8", M_cmp);
        for (MmeGeometry g : {MmeGeometry::G_4w1h, MmeGeometry::G_2w2h, MmeGeometry::G_1w4h}) {
          GemmParams gp{};
          gp.addr_a = d_a.dev_addr; gp.addr_b = d_b.dev_addr; gp.addr_c = d_c.dev_addr;
          gp.M = M_cmp; gp.N = N; gp.K = K;
          gp.dtype_in = dt_in; gp.dtype_out = DType::BF16;
          gp.trans_b = true; gp.geometry = g;
          stream.begin_capture();
          stream.gemm(gp);
          auto ex = stream.end_capture();
          for (int w = 0; w < 3; ++w) stream.launch(ex);
          stream.sync();
          const int iters = (M_cmp <= 128) ? 20 : 10;
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < iters; ++i) stream.launch(ex);
          stream.sync();
          const auto t1 = std::chrono::steady_clock::now();
          const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
          const double tf = (2.0 * M_cmp * N * K) / (us * 1e6);
          printf(" %s=%.1fus(%.1fTF)", mme_geometry_name(g), us, tf);
        }
        printf("\n");
      }
    }
  }

  // ===========================================================================
  // 6. 5xEDMA 1D Linear & 2D Strided Transfers (Eager + Capture + Patch) + BW
  // ===========================================================================
  printf("\n[6] 5xEDMA 1D Linear & 2D Strided HBM <-> SRAM Correctness + Bandwidth...\n");
  {
    auto sram = dev->sram_arena();
    const SramSlice sram_buf = sram.alloc(32ull * 1024 * 1024, 256);

    // 6a. Bit-exact linear copy across tiny, unaligned, and multi-MiB sizes
    const size_t test_sizes[] = {128, 512, 1000, 4096, 65536, 1024 * 1024, 16 * 1024 * 1024};
    for (size_t sz : test_sizes) {
      std::vector<uint8_t> h_src(sz), h_dst(sz, 0x5A);
      for (size_t i = 0; i < sz; ++i) {
        h_src[i] = static_cast<uint8_t>((i * 37u + sz * 13u + 17u) & 0xFFu);
      }
      auto d_src = dev->alloc_hbm(sz, 256);
      auto d_dst = dev->alloc_hbm(sz, 256);
      dev->copy_h2d(d_src.dev_addr, h_src.data(), sz);
      dev->copy_h2d(d_dst.dev_addr, h_dst.data(), sz);

      // Eager HBM -> SRAM -> HBM via 5xEDMA
      stream.edma_copy(sram_buf.addr, d_src.dev_addr, sz);
      stream.edma_copy(d_dst.dev_addr, sram_buf.addr, sz);
      stream.sync();

      dev->copy_d2h(h_dst.data(), d_dst.dev_addr, sz);
      for (size_t i = 0; i < sz; ++i) {
        if (h_dst[i] != h_src[i]) {
          printf("FAIL: 5xEDMA linear copy sz=%zu mismatch at byte %zu (got 0x%02x, ref 0x%02x)\n",
                 sz, i, h_dst[i], h_src[i]);
          return 1;
        }
      }
    }
    printf("    5xEDMA 1D linear HBM->SRAM->HBM (128B .. 16MiB) bit-exact -> OK\n");

    // 6b. 2D strided tile extract (HBM -> SRAM) & scatter (SRAM -> HBM) + hot patching!
    constexpr uint32_t kRows = 256;
    constexpr uint32_t kRowBytes = 512;      // 256 BF16 cols
    constexpr uint32_t kHbmStride = 2048;    // 1024 BF16 cols
    constexpr uint32_t kColOffBytes = 512;   // extract middle tile
    const size_t hbm_total = static_cast<size_t>(kRows) * kHbmStride;

    std::vector<uint8_t> h_big0(hbm_total), h_big1(hbm_total);
    for (size_t i = 0; i < hbm_total; ++i) {
      h_big0[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
      h_big1[i] = static_cast<uint8_t>((i * 29u + 91u) & 0xFFu);
    }
    auto d_big0 = dev->alloc_hbm(hbm_total, 256);
    auto d_big1 = dev->alloc_hbm(hbm_total, 256);
    auto d_out0 = dev->alloc_hbm(hbm_total, 256);
    auto d_out1 = dev->alloc_hbm(hbm_total, 256);
    dev->copy_h2d(d_big0.dev_addr, h_big0.data(), hbm_total);
    dev->copy_h2d(d_big1.dev_addr, h_big1.data(), hbm_total);
    dev->memset_u32(d_out0.dev_addr, 0xA5A5A5A5u, hbm_total);
    dev->memset_u32(d_out1.dev_addr, 0x5A5A5A5Au, hbm_total);

    stream.begin_capture();
    AddrRef p_in = stream.param_addr();
    AddrRef p_out = stream.param_addr();
    // Auto EDMA->EDMA RAW SOB on sram_buf!
    stream.edma_copy_2d({sram_buf.addr, p_in + kColOffBytes,
                         kRowBytes, kRows, kRowBytes, kHbmStride});
    stream.edma_copy_2d({p_out + kColOffBytes, sram_buf.addr,
                         kRowBytes, kRows, kHbmStride, kRowBytes});
    auto edma2d_exec = stream.end_capture();

    if (edma2d_exec.num_edma_ops() != 2u || edma2d_exec.num_virtual_sob_waits() == 0) {
      printf("FAIL: expected 2 EDMA ops and >=1 EDMA->EDMA Virtual SOB wait (got ops=%zu, waits=%zu)\n",
             edma2d_exec.num_edma_ops(), edma2d_exec.num_virtual_sob_waits());
      return 1;
    }

    // Back-to-back hot-patched launches without sync() between them!
    edma2d_exec.set_addr(p_in, d_big0.dev_addr);
    edma2d_exec.set_addr(p_out, d_out0.dev_addr);
    stream.launch(edma2d_exec);

    edma2d_exec.set_addr(p_in, d_big1.dev_addr);
    edma2d_exec.set_addr(p_out, d_out1.dev_addr);
    stream.launch(edma2d_exec);
    stream.sync();

    auto verify_2d = [&](const Buffer& d_o, const std::vector<uint8_t>& ref_in,
                         uint8_t sentinel, const char* tag) -> bool {
      std::vector<uint8_t> got(hbm_total);
      dev->copy_d2h(got.data(), d_o.dev_addr, hbm_total);
      for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t c = 0; c < kHbmStride; ++c) {
          const size_t idx = static_cast<size_t>(r) * kHbmStride + c;
          const uint8_t exp = (c >= kColOffBytes && c < kColOffBytes + kRowBytes)
                                  ? ref_in[idx]
                                  : sentinel;
          if (got[idx] != exp) {
            printf("FAIL: 5xEDMA 2D %s mismatch at (%u,%u): got=0x%02x exp=0x%02x\n",
                   tag, r, c, got[idx], exp);
            return false;
          }
        }
      }
      return true;
    };
    if (!verify_2d(d_out0, h_big0, 0xA5u, "round0")) return 1;
    if (!verify_2d(d_out1, h_big1, 0x5Au, "round1")) return 1;
    printf("    5xEDMA 2D strided extract+scatter + hot-patching bit-exact -> OK\n");

    // 6b2. 2D EDMA small & non-multiple-of-5 row counts (rows = {1, 2, 4, 6}, plus
    //      rows=1 with 1 GiB stride delegating cleanly to 1D linear copy).
    for (uint32_t r_cnt : {1u, 2u, 4u, 6u}) {
      constexpr uint32_t kEdgeRowBytes = 512;
      constexpr uint32_t kEdgeStride = 1536;
      constexpr uint32_t kEdgeOff = 256;
      const size_t total = static_cast<size_t>(r_cnt) * kEdgeStride;
      std::vector<uint8_t> h_in(total), h_got(total);
      for (size_t i = 0; i < total; ++i) {
        h_in[i] = static_cast<uint8_t>((i * 41u + r_cnt * 19u + 7u) & 0xFFu);
      }
      auto d_in = dev->alloc_hbm(total, 256);
      auto d_out = dev->alloc_hbm(total, 256);
      dev->copy_h2d(d_in.dev_addr, h_in.data(), total);
      dev->memset_u32(d_out.dev_addr, 0xC3C3C3C3u, total);

      const uint32_t s_stride = (r_cnt == 1u) ? (1024u * 1024u * 1024u) : kEdgeStride;
      const uint32_t d_stride = (r_cnt == 1u) ? (1024u * 1024u * 1024u) : kEdgeStride;
      stream.begin_capture();
      stream.edma_copy_2d({sram_buf.addr, d_in.dev_addr + kEdgeOff,
                           kEdgeRowBytes, r_cnt, kEdgeRowBytes, s_stride});
      stream.edma_copy_2d({d_out.dev_addr + kEdgeOff, sram_buf.addr,
                           kEdgeRowBytes, r_cnt, d_stride, kEdgeRowBytes});
      auto edge_ex = stream.end_capture();
      stream.launch(edge_ex);
      stream.sync();

      dev->copy_d2h(h_got.data(), d_out.dev_addr, total);
      for (uint32_t r = 0; r < r_cnt; ++r) {
        for (uint32_t c = 0; c < kEdgeStride; ++c) {
          const size_t idx = static_cast<size_t>(r) * kEdgeStride + c;
          const uint8_t exp = (c >= kEdgeOff && c < kEdgeOff + kEdgeRowBytes)
                                  ? h_in[idx]
                                  : 0xC3u;
          if (h_got[idx] != exp) {
            printf("FAIL: 5xEDMA 2D edge rows=%u mismatch at (%u,%u): got=0x%02x exp=0x%02x\n",
                   r_cnt, r, c, h_got[idx], exp);
            return 1;
          }
        }
      }
    }
    printf("    5xEDMA 2D edge rows={1(stride=1GiB),2,4,6} bit-exact -> OK\n");

    // 6c. 5xEDMA HBM <-> SRAM bandwidth sweep
    printf("    --- 5xEDMA Bandwidth Sweep ---\n");
    printf("    %10s  %12s  %12s\n", "Size", "HBM->SRAM", "SRAM->HBM");
    auto d_bw = dev->alloc_hbm(32ull * 1024 * 1024, 256);
    for (size_t sz : {64ull * 1024, 1024ull * 1024, 8ull * 1024 * 1024,
                      16ull * 1024 * 1024, 32ull * 1024 * 1024}) {
      auto bench_dir = [&](uint64_t dst, uint64_t src) {
        stream.begin_capture();
        stream.edma_copy(dst, src, sz);
        auto ex = stream.end_capture();
        for (int w = 0; w < 5; ++w) stream.launch(ex);
        stream.sync();
        const int iters = (sz >= 8 * 1024 * 1024) ? 50 : 100;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) stream.launch(ex);
        stream.sync();
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        return (static_cast<double>(sz) / (us * 1e3));  // GB/s
      };
      const double bw_h2s = bench_dir(sram_buf.addr, d_bw.dev_addr);
      const double bw_s2h = bench_dir(d_bw.dev_addr, sram_buf.addr);
      printf("    %8zu KiB  %8.1f GB/s  %8.1f GB/s\n", sz / 1024, bw_h2s, bw_s2h);
    }
  }

  // ===========================================================================
  // 7. 6-Tile 5xEDMA <-> 2xMME <-> 24xTPC Zero-HBM-Spill SRAM Ping-Pong Pipeline
  // ===========================================================================
  printf("\n[7] 6-Tile 5xEDMA <-> 2xMME <-> 24xTPC Double-Buffered SRAM Ping-Pong (ZERO manual sync)...\n");
  {
    constexpr uint32_t kTiles = 6;
    constexpr uint32_t kTileM = 256, N = 512, K = 512;
    constexpr uint32_t M = kTiles * kTileM;
    constexpr float kScale = 0.75f, kBias = 0.5f;

    std::vector<uint8_t> raw_a, raw_b;
    std::vector<float> a_f32, b_f32;
    fill_input_matrix(DType::BF16, M * K, 13u, raw_a, a_f32);
    fill_input_matrix(DType::BF16, N * K, 29u, raw_b, b_f32);

    auto d_a = dev->alloc_hbm(raw_a.size(), 256);
    auto d_b = dev->alloc_hbm(raw_b.size(), 256);
    auto d_y = dev->alloc_hbm(static_cast<size_t>(M) * N * 2, 256);
    dev->copy_h2d(d_a.dev_addr, raw_a.data(), raw_a.size());
    dev->copy_h2d(d_b.dev_addr, raw_b.data(), raw_b.size());
    dev->memset_u32(d_y.dev_addr, 0xDEADDEADu, d_y.size);

    // Explicit 48 MiB SRAM double-buffered ping-pong budget:
    //   2x A_sram (256 KiB each) + 1x B_sram (512 KiB) + 2x C_sram (256 KiB) + 2x Y_sram (256 KiB)
    //   Total = 2.0 MiB << 48 MiB SRAM, ZERO intermediate HBM spills!
    auto sram = dev->sram_arena();
    const SramSlice sram_b    = sram.alloc(static_cast<size_t>(N) * K * 2, 256);
    const SramSlice sram_a[2] = {
        sram.alloc(static_cast<size_t>(kTileM) * K * 2, 256),
        sram.alloc(static_cast<size_t>(kTileM) * K * 2, 256),
    };
    const SramSlice sram_c[2] = {
        sram.alloc(static_cast<size_t>(kTileM) * N * 2, 256),
        sram.alloc(static_cast<size_t>(kTileM) * N * 2, 256),
    };
    const SramSlice sram_y[2] = {
        sram.alloc(static_cast<size_t>(kTileM) * N * 2, 256),
        sram.alloc(static_cast<size_t>(kTileM) * N * 2, 256),
    };

    // Capture entire 3-engine DAG with ZERO manual barriers!
    stream.begin_capture();
    // Stage 0: 5xEDMA preloads weight B once into SRAM
    stream.edma_copy(sram_b, d_b.dev_addr, raw_b.size());

    for (uint32_t t = 0; t < kTiles; ++t) {
      const uint32_t slot = t & 1u;
      const uint64_t a_hbm_tile = d_a.dev_addr + static_cast<uint64_t>(t) * kTileM * K * 2;
      const uint64_t y_hbm_tile = d_y.dev_addr + static_cast<uint64_t>(t) * kTileM * N * 2;

      // 1) 5xEDMA HBM -> SRAM[slot] (auto WAR wait on slot's prior MME read!)
      stream.edma_copy(sram_a[slot], a_hbm_tile, static_cast<size_t>(kTileM) * K * 2);

      // 2) 2xMME computes in SRAM: C_sram[slot] = A_sram[slot] @ B_sram^T (auto EDMA->MME RAW!)
      GemmParams gp{};
      gp.addr_a = sram_a[slot];
      gp.addr_b = sram_b;
      gp.addr_c = sram_c[slot];
      gp.M = kTileM; gp.N = N; gp.K = K;
      gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
      gp.trans_b = true;
      stream.gemm(gp);

      // 3) 24xTPC fused epilogue in SRAM: Y_sram[slot] = kScale * C_sram[slot] + kBias (auto MME->TPC RAW!)
      TpcLaunchParams lp;
      lp.grid = {N / 128u, kTileM, 1, 1, 1};
      lp.box  = {N / 128u, (kTileM + 23u) / 24u, 1, 1, 1};
      lp.srfs = {SrfArg::f32(kScale), SrfArg::f32(kBias)};
      stream.tpc(k_epilogue,
                 {TensorDesc::read(sram_c[slot], DType::BF16, {N, kTileM}),
                  TensorDesc::write(sram_y[slot], DType::BF16, {N, kTileM})},
                 lp);

      // 4) 5xEDMA SRAM[slot] -> HBM (auto TPC->EDMA RAW!)
      stream.edma_copy(y_hbm_tile, sram_y[slot], static_cast<size_t>(kTileM) * N * 2);
    }
    auto pipe_exec = stream.end_capture();

    printf("    Compiled 3-engine SRAM DAG: edma_ops=%zu, mme_ops=%zu, tpc_ops=%zu, auto_vsob_waits=%zu (SRAM used=%.2f MiB)\n",
           pipe_exec.num_edma_ops(), pipe_exec.num_mme_ops(),
           pipe_exec.num_tpc_ops(), pipe_exec.num_virtual_sob_waits(),
           static_cast<double>(sram.used()) / (1024.0 * 1024.0));

    if (pipe_exec.num_edma_ops() != 1u + 2u * kTiles ||
        pipe_exec.num_tpc_ops() != kTiles ||
        pipe_exec.num_virtual_sob_waits() == 0) {
      printf("FAIL: unexpected 3-engine DAG op/wait counts!\n");
      return 1;
    }

    stream.launch(pipe_exec);
    stream.sync();

    std::vector<uint8_t> raw_y(static_cast<size_t>(M) * N * 2);
    std::vector<float> y_f32;
    dev->copy_d2h(raw_y.data(), d_y.dev_addr, raw_y.size());
    unpack_output_to_f32(DType::BF16, raw_y, y_f32);

    auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32, b_f32,
                                             y_f32, 6e-2, 2.5e-2, kScale, kBias);
    if (!report_check("6-tile 5xEDMA<->2xMME<->24xTPC SRAM pipe", res, 6e-2, 2.5e-2)) {
      return 1;
    }
  }

  // ===========================================================================
  // 8. Per-Engine-Group Mixed Graphs + Host/HBM Ring Wrap-Around Regressions
  // ===========================================================================
  printf("\n[8] Per-Engine-Group Mixed EDMA + Dynamic MME/TPC + Ring Wrap Stress...\n");
  {
    constexpr uint32_t M = 256, N = 512, K = 512;
    const size_t a_bytes = static_cast<size_t>(M) * K * 2u;
    const size_t w_bytes = static_cast<size_t>(N) * K * 2u;
    const size_t y_bytes = static_cast<size_t>(M) * N * 2u;

    auto sram = dev->sram_arena();
    const SramSlice sram_w = sram.alloc(w_bytes, 256);
    const SramSlice sram_a = sram.alloc(a_bytes, 256);
    const SramSlice sram_c = sram.alloc(y_bytes, 256);
    const SramSlice sram_y = sram.alloc(y_bytes, 256);

    std::vector<uint8_t> raw_w;
    std::vector<float> w_f32;
    fill_input_matrix(DType::BF16, static_cast<size_t>(N) * K, 37u, raw_w, w_f32);
    auto d_w = dev->alloc_hbm(w_bytes, 256);
    dev->copy_h2d(d_w.dev_addr, raw_w.data(), w_bytes);

    std::vector<Buffer> d_a(3), d_y(3);
    std::vector<std::vector<float>> a_f32(3);
    const float alphas[3] = {0.75f, -1.25f, 2.0f};
    constexpr float kBeta = 0.5f;
    for (int r = 0; r < 3; ++r) {
      std::vector<uint8_t> raw_a;
      fill_input_matrix(DType::BF16, static_cast<size_t>(M) * K,
                        static_cast<uint32_t>(11u + r * 13u), raw_a, a_f32[r]);
      d_a[r] = dev->alloc_hbm(a_bytes, 256);
      d_y[r] = dev->alloc_hbm(y_bytes, 256);
      dev->copy_h2d(d_a[r].dev_addr, raw_a.data(), a_bytes);
      dev->memset_u32(d_y[r].dev_addr, 0xDEADDEADu, y_bytes);
    }

    // 8a. Static EDMA prefetch (HBM base[0]) + Dynamic MME/TPC (zero-PDMA host_shared ring!)
    //     Verifies per-engine-group UPDATE_RECIPE_BASE_V2, unsynced back-to-back launches,
    //     and >8 MiB host_shared ring wrap-around.
    {
      stream.begin_capture();
      AddrRef p_a = stream.param_addr();
      AddrRef p_y = stream.param_addr();
      SrfArg p_alpha = stream.param_srf_f32(1.0f);
      stream.edma_copy(sram_w, d_w.dev_addr, w_bytes);  // Immutable EDMA!
      GemmParams gp{};
      gp.addr_a = p_a; gp.addr_b = sram_w; gp.addr_c = sram_c;
      gp.M = M; gp.N = N; gp.K = K;
      gp.trans_b = true; gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
      stream.gemm(gp);
      TpcLaunchParams tp{};
      tp.grid = {N / 128u, M, 1, 1, 1};
      tp.box  = {N / 128u, (M + 23u) / 24u, 1, 1, 1};
      tp.srfs = {p_alpha, SrfArg::f32(kBeta)};
      stream.tpc(k_epilogue,
                 {TensorDesc::read(sram_c, DType::BF16, {N, M}),
                  TensorDesc::write(p_y, DType::BF16, {N, M})},
                 tp);
      auto ex = stream.end_capture();

      for (int r = 0; r < 3; ++r) {
        ex.set_addr(p_a, d_a[r].dev_addr);
        ex.set_addr(p_y, d_y[r].dev_addr);
        ex.set_srf_f32(p_alpha, alphas[r]);
        stream.launch(ex);
      }
      stream.sync();
      for (int r = 0; r < 3; ++r) {
        std::vector<uint8_t> raw_y(y_bytes);
        std::vector<float> y_f32;
        dev->copy_d2h(raw_y.data(), d_y[r].dev_addr, y_bytes);
        unpack_output_to_f32(DType::BF16, raw_y, y_f32);
        auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32[r], w_f32,
                                                 y_f32, 0.15, 0.02, alphas[r], kBeta);
        if (!res.ok) {
          report_check("8a Static-EDMA+Dyn-MME/TPC round", res, 0.15, 0.02);
          return 1;
        }
      }

      // Measure host set+launch vs end-to-end latency AND force >8 MiB host ring wrap!
      const size_t snap_sz = ((std::max<size_t>(ex.patched_blob_bytes(), 256) + 255) & ~255ull);
      const int wrap_iters = static_cast<int>((9ull * 1024 * 1024) / snap_sz) + 16;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < wrap_iters; ++i) {
        const int r = i % 3;
        ex.set_addr(p_a, d_a[r].dev_addr);
        ex.set_addr(p_y, d_y[r].dev_addr);
        ex.set_srf_f32(p_alpha, alphas[r]);
        stream.launch(ex);
      }
      stream.sync();
      const auto t1 = std::chrono::steady_clock::now();
      const double e2e_us =
          std::chrono::duration<double, std::micro>(t1 - t0).count() / wrap_iters;

      for (int r = 0; r < 3; ++r) {
        std::vector<uint8_t> raw_y(y_bytes);
        std::vector<float> y_f32;
        dev->copy_d2h(raw_y.data(), d_y[r].dev_addr, y_bytes);
        unpack_output_to_f32(DType::BF16, raw_y, y_f32);
        auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32[r], w_f32,
                                                 y_f32, 0.15, 0.02, alphas[r], kBeta);
        if (!res.ok) {
          report_check("8a Host ring wrap verify", res, 0.15, 0.02);
          return 1;
        }
      }
      printf("    8a Static-EDMA + Dynamic-MME/TPC (%d launches, %.2f MiB host ring wrap): %.1f us/iter -> OK\n",
             wrap_iters, (wrap_iters * snap_sz) / (1024.0 * 1024.0), e2e_us);
    }

    // 8b. Mixed Immutable + Patched EDMA (UpdateBase3Cmd on hbm_shared) + Dynamic MME/TPC
    //     (host_shared) simultaneously + >4 MiB hbm_ring_buf wrap-around stress!
    {
      for (int r = 0; r < 3; ++r) dev->memset_u32(d_y[r].dev_addr, 0xDEADDEADu, y_bytes);

      stream.begin_capture();
      AddrRef p_a = stream.param_addr();
      AddrRef p_y = stream.param_addr();
      SrfArg p_alpha = stream.param_srf_f32(1.0f);
      stream.edma_copy(sram_w, d_w.dev_addr, w_bytes);  // Immutable EDMA (base[0] in hbm_shared)
      stream.edma_copy(sram_a, p_a, a_bytes);           // Patched EDMA   (base[1] in hbm_ring_buf)
      GemmParams gp{};
      gp.addr_a = sram_a; gp.addr_b = sram_w; gp.addr_c = sram_c;
      gp.M = M; gp.N = N; gp.K = K;
      gp.trans_b = true; gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
      stream.gemm(gp);                                  // Immutable MME  (base[0] in host_shared)
      TpcLaunchParams tp{};
      tp.grid = {N / 128u, M, 1, 1, 1};
      tp.box  = {N / 128u, (M + 23u) / 24u, 1, 1, 1};
      tp.srfs = {p_alpha, SrfArg::f32(kBeta)};
      stream.tpc(k_epilogue,
                 {TensorDesc::read(sram_c, DType::BF16, {N, M}),
                  TensorDesc::write(sram_y, DType::BF16, {N, M})},
                 tp);                                   // Patched TPC    (base[1] in host_ring_buf)
      stream.edma_copy(p_y, sram_y, y_bytes);           // Patched EDMA   (base[1] in hbm_ring_buf)
      auto ex = stream.end_capture();

      // 3 back-to-back unsynced launches exercising BOTH UpdateBase3Cmd paths simultaneously!
      for (int r = 0; r < 3; ++r) {
        ex.set_addr(p_a, d_a[r].dev_addr);
        ex.set_addr(p_y, d_y[r].dev_addr);
        ex.set_srf_f32(p_alpha, alphas[r]);
        stream.launch(ex);
      }
      stream.sync();

      for (int r = 0; r < 3; ++r) {
        std::vector<uint8_t> raw_y(y_bytes);
        std::vector<float> y_f32;
        dev->copy_d2h(raw_y.data(), d_y[r].dev_addr, y_bytes);
        unpack_output_to_f32(DType::BF16, raw_y, y_f32);
        auto res = gaudirt::test::check_gemm_ref(M, N, K, true, a_f32[r], w_f32,
                                                 y_f32, 0.15, 0.02, alphas[r], kBeta);
        if (!res.ok) {
          report_check("8b Mixed Imm+Patched EDMA + MME/TPC round", res, 0.15, 0.02);
          return 1;
        }
      }

      // Trigger >4 MiB hbm_ring_buf wrap-around cleanly (add enough patched EDMA ops in a
      // compact graph so ~300 launches wrap the 4 MiB HBM ring quickly without long wall time).
      stream.begin_capture();
      AddrRef p_s = stream.param_addr();
      AddrRef p_d = stream.param_addr();
      for (int k = 0; k < 128; ++k) {
        stream.edma_copy(sram_a.addr + static_cast<uint64_t>(k) * 256,
                         p_s + static_cast<int64_t>(k) * 256, 256);
      }
      stream.edma_copy(p_d, sram_a, 128 * 256);
      auto wrap_ex = stream.end_capture();
      const size_t hbm_snap = ((wrap_ex.patched_blob_bytes() + 255) & ~255ull);
      const int hbm_wrap_iters = static_cast<int>((4.5 * 1024 * 1024) / hbm_snap) + 4;
      std::vector<uint8_t> h_src(128 * 256), h_dst(128 * 256);
      for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint8_t>((i * 23u + 5u) & 0xFFu);
      auto d_ws = dev->alloc_hbm(h_src.size(), 256);
      auto d_wd = dev->alloc_hbm(h_src.size(), 256);
      dev->copy_h2d(d_ws.dev_addr, h_src.data(), h_src.size());
      dev->memset_u32(d_wd.dev_addr, 0xDEADDEADu, h_src.size());

      wrap_ex.set_addr(p_s, d_ws.dev_addr);
      wrap_ex.set_addr(p_d, d_wd.dev_addr);
      for (int i = 0; i < hbm_wrap_iters; ++i) {
        stream.launch(wrap_ex);
      }
      stream.sync();
      dev->copy_d2h(h_dst.data(), d_wd.dev_addr, h_dst.size());
      if (h_dst != h_src) {
        printf("FAIL: 8b hbm_ring_buf wrap-around data mismatch!\n");
        return 1;
      }
      printf("    8b Mixed Imm+Patched EDMA+MME/TPC (dual UpdateBase3Cmd) + %d-iter (%.2f MiB) hbm_ring wrap -> OK\n",
             hbm_wrap_iters, (hbm_wrap_iters * hbm_snap) / (1024.0 * 1024.0));
    }
  }

  // ===========================================================================
  // 9. L1 Strided 2D/3D Matrix Views (lda / ldb / ldc): Padding Sentinels,
  //    All 3 Geometries, RMW Accumulate, K-Chunked Unaligned ldb, Interleaved
  //    [T, H, D] Zero-Transpose BMM, PatchSlot Hot-Patch, and Overlap Rejection
  // ===========================================================================
  printf("\n[9] L1 Strided Matrix Views (lda / ldb / ldc)...\n");
  {
    auto run_strided_2d = [&](const char* label,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t lda, uint32_t ldb, uint32_t ldc,
                              DType dt_in, DType dt_out, bool trans_b,
                              MmeGeometry geo, bool accumulate) -> bool {
      const size_t in_b = dtype_size(dt_in);
      const size_t out_b = dtype_size(dt_out);
      const uint32_t b_rows = trans_b ? N : K;
      const uint32_t b_cols = trans_b ? K : N;

      std::vector<uint8_t> raw_a_compact, raw_b_compact;
      std::vector<float> a_f32, b_f32;
      fill_input_matrix(dt_in, static_cast<size_t>(M) * K, 31u, raw_a_compact, a_f32);
      fill_input_matrix(dt_in, static_cast<size_t>(b_rows) * b_cols, 53u, raw_b_compact, b_f32);

      // Poison every padding slot in A and B with signaling values (large/NaN) so any
      // accidental read beyond [0..K) or [0..N/K) immediately blows up the output!
      std::vector<uint8_t> raw_a(static_cast<size_t>(M) * lda * in_b, 0x7Fu);
      for (uint32_t r = 0; r < M; ++r) {
        std::memcpy(raw_a.data() + static_cast<size_t>(r) * lda * in_b,
                    raw_a_compact.data() + static_cast<size_t>(r) * K * in_b,
                    static_cast<size_t>(K) * in_b);
      }
      std::vector<uint8_t> raw_b(static_cast<size_t>(b_rows) * ldb * in_b, 0x7Fu);
      for (uint32_t r = 0; r < b_rows; ++r) {
        std::memcpy(raw_b.data() + static_cast<size_t>(r) * ldb * in_b,
                    raw_b_compact.data() + static_cast<size_t>(r) * b_cols * in_b,
                    static_cast<size_t>(b_cols) * in_b);
      }

      // Fill C padding [N..ldc) with NaN canary sentinel; fill active [0..N) with C0 (or NaN)
      const size_t c_total_elems = static_cast<size_t>(M) * ldc;
      std::vector<uint8_t> raw_c_init(c_total_elems * out_b, 0u);
      std::vector<float> c0_f32(static_cast<size_t>(M) * N, 0.0f);
      const uint16_t bf16_canary = 0x7FC1u;
      const uint32_t f32_canary  = 0x7FC01234u;
      for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < ldc; ++c) {
          const size_t off = (static_cast<size_t>(r) * ldc + c) * out_b;
          if (c < N) {
            const float v0 = accumulate
                ? static_cast<float>(static_cast<int>((r * 11u + c * 7u) % 13u) - 6) * 0.25f
                : 0.0f;
            if (dt_out == DType::BF16) {
              uint16_t bv = accumulate ? f32_to_bf16(v0) : bf16_canary;
              std::memcpy(raw_c_init.data() + off, &bv, 2);
              c0_f32[static_cast<size_t>(r) * N + c] = accumulate ? bf16_to_f32(bv) : 0.0f;
            } else {
              uint32_t fv = f32_canary;
              if (accumulate) std::memcpy(&fv, &v0, 4);
              std::memcpy(raw_c_init.data() + off, &fv, 4);
              c0_f32[static_cast<size_t>(r) * N + c] = v0;
            }
          } else {
            if (dt_out == DType::BF16) {
              std::memcpy(raw_c_init.data() + off, &bf16_canary, 2);
            } else {
              std::memcpy(raw_c_init.data() + off, &f32_canary, 4);
            }
          }
        }
      }

      auto d_a = dev->alloc_hbm(raw_a.size(), 256);
      auto d_b = dev->alloc_hbm(raw_b.size(), 256);
      auto d_c = dev->alloc_hbm(raw_c_init.size(), 256);
      dev->copy_h2d(d_a.dev_addr, raw_a.data(), raw_a.size());
      dev->copy_h2d(d_b.dev_addr, raw_b.data(), raw_b.size());
      dev->copy_h2d(d_c.dev_addr, raw_c_init.data(), raw_c_init.size());

      GemmParams p{};
      p.addr_a = d_a.dev_addr; p.addr_b = d_b.dev_addr; p.addr_c = d_c.dev_addr;
      p.M = M; p.N = N; p.K = K;
      p.lda = lda; p.ldb = ldb; p.ldc = ldc;
      p.dtype_in = dt_in; p.dtype_out = dt_out;
      p.trans_b = trans_b; p.geometry = geo; p.accumulate = accumulate;
      stream.gemm(p);
      stream.sync();

      std::vector<uint8_t> raw_c(raw_c_init.size());
      dev->copy_d2h(raw_c.data(), d_c.dev_addr, raw_c.size());

      // Check EVERY padding canary element [N..ldc) is bit-identical untouched!
      size_t canary_corrupt = 0;
      std::vector<uint8_t> raw_c_compact(static_cast<size_t>(M) * N * out_b);
      for (uint32_t r = 0; r < M; ++r) {
        std::memcpy(raw_c_compact.data() + static_cast<size_t>(r) * N * out_b,
                    raw_c.data() + static_cast<size_t>(r) * ldc * out_b,
                    static_cast<size_t>(N) * out_b);
        for (uint32_t c = N; c < ldc; ++c) {
          const size_t off = (static_cast<size_t>(r) * ldc + c) * out_b;
          if (std::memcmp(raw_c.data() + off, raw_c_init.data() + off, out_b) != 0) {
            ++canary_corrupt;
          }
        }
      }
      if (canary_corrupt != 0) {
        printf("    FAIL %-42s padding canary corrupted: %zu elements!\n", label, canary_corrupt);
        return false;
      }

      std::vector<float> c_f32;
      unpack_output_to_f32(dt_out, raw_c_compact, c_f32);
      const double atol = (dt_out == DType::FP32) ? 2e-2 : 0.25;
      const double rtol = (dt_out == DType::FP32) ? 2e-3 : 2e-2;
      auto res = gaudirt::test::check_gemm_ref(M, N, K, trans_b, a_f32, b_f32, c_f32,
                                               atol, rtol, 1.0f, 0.0f,
                                               accumulate ? &c0_f32 : nullptr, false);
      return report_check(label, res, atol, rtol);
    };

    // 9a. All 3 geometries x (AB, ABT) x (BF16, FP8_143, FP32 out) + RMW accumulate + K-chunking
    if (!run_strided_2d("9a-1 4w1h BF16 AB  37x100x96 ld(160,192,192)",
                        37, 100, 96, 160, 192, 192, DType::BF16, DType::BF16, false, MmeGeometry::G_4w1h, false)) return 1;
    if (!run_strided_2d("9a-2 4w1h FP8  ABT 64x520x128 ld(192,256,640)",
                        64, 520, 128, 192, 256, 640, DType::FP8_143, DType::FP32, true, MmeGeometry::G_4w1h, false)) return 1;
    if (!run_strided_2d("9a-3 2w2h BF16 AB  270x300x128 ld(192,384,512)",
                        270, 300, 128, 192, 384, 512, DType::BF16, DType::BF16, false, MmeGeometry::G_2w2h, false)) return 1;
    if (!run_strided_2d("9a-4 2w2h FP8  AB  140x200x128 ld(192,256,288)",
                        140, 200, 128, 192, 256, 288, DType::FP8_143, DType::BF16, false, MmeGeometry::G_2w2h, false)) return 1;
    if (!run_strided_2d("9a-5 1w4h BF16 ABT 517x96x128 ld(192,160,192)",
                        517, 96, 128, 192, 160, 192, DType::BF16, DType::FP32, true, MmeGeometry::G_1w4h, false)) return 1;
    if (!run_strided_2d("9a-6 1w4h FP8  AB  520x100x128 ld(160,192,160)",
                        520, 100, 128, 160, 192, 160, DType::FP8_143, DType::BF16, false, MmeGeometry::G_1w4h, false)) return 1;
    if (!run_strided_2d("9a-7 2w2h BF16 RMW-acc 130x190x128 ld(160,256,256)",
                        130, 190, 128, 160, 256, 256, DType::BF16, DType::FP32, true, MmeGeometry::G_2w2h, true)) return 1;
    if (!run_strided_2d("9a-8 Pitfall#12 unaligned ldb=258 K=2560 !trans_b",
                        1024, 256, 2560, 2560, 258, 320, DType::BF16, DType::BF16, false, MmeGeometry::G_2w2h, false)) return 1;
    if (!run_strided_2d("9a-9 K-chunk strided trans_b K=5120 ld(5184,5248,320)",
                        256, 256, 5120, 5184, 5248, 320, DType::BF16, DType::BF16, true, MmeGeometry::G_2w2h, false)) return 1;

    // 9b. Zero-transpose interleaved 3D [T, H, D] BMM + PatchSlot hot-patch replay!
    //     For each head h in [0..H): C[t, h, :] = sum_k A[t, h, k] * B[h, :, k]^T
    //     Reads A directly from [T, H, D] (lda=H*D, stride_a=D) and writes C directly
    //     to [T, H, D] (ldc=H*D, stride_c=D) with ZERO transpose copy!
    {
      constexpr uint32_t T = 64u, H = 8u, D = 128u;
      const size_t thd_elems = static_cast<size_t>(T) * H * D;
      const size_t hdd_elems = static_cast<size_t>(H) * D * D;
      std::vector<uint8_t> raw_a0, raw_a1, raw_b0, raw_b1;
      std::vector<float> a0_f32, a1_f32, b0_f32, b1_f32;
      fill_input_matrix(DType::BF16, thd_elems, 101u, raw_a0, a0_f32);
      fill_input_matrix(DType::BF16, thd_elems, 211u, raw_a1, a1_f32);
      fill_input_matrix(DType::BF16, hdd_elems, 307u, raw_b0, b0_f32);
      fill_input_matrix(DType::BF16, hdd_elems, 401u, raw_b1, b1_f32);

      auto d_a0 = dev->alloc_hbm(raw_a0.size(), 256);
      auto d_a1 = dev->alloc_hbm(raw_a1.size(), 256);
      auto d_b0 = dev->alloc_hbm(raw_b0.size(), 256);
      auto d_b1 = dev->alloc_hbm(raw_b1.size(), 256);
      auto d_c0 = dev->alloc_hbm(thd_elems * 4u, 256);
      auto d_c1 = dev->alloc_hbm(thd_elems * 4u, 256);
      dev->copy_h2d(d_a0.dev_addr, raw_a0.data(), raw_a0.size());
      dev->copy_h2d(d_a1.dev_addr, raw_a1.data(), raw_a1.size());
      dev->copy_h2d(d_b0.dev_addr, raw_b0.data(), raw_b0.size());
      dev->copy_h2d(d_b1.dev_addr, raw_b1.data(), raw_b1.size());
      dev->memset_u32(d_c0.dev_addr, 0x7FC01234u, thd_elems * 4u);
      dev->memset_u32(d_c1.dev_addr, 0x7FC01234u, thd_elems * 4u);

      stream.begin_capture();
      AddrRef p_a = stream.param_addr();
      AddrRef p_b = stream.param_addr();
      AddrRef p_c = stream.param_addr();
      GemmParams gp{};
      gp.addr_a = p_a; gp.addr_b = p_b; gp.addr_c = p_c;
      gp.M = T; gp.N = D; gp.K = D;
      gp.batch = H;
      gp.lda = H * D; gp.stride_a = D;
      gp.ldb = D;     gp.stride_b = static_cast<int64_t>(D) * D;
      gp.ldc = H * D; gp.stride_c = D;
      gp.dtype_in = DType::BF16; gp.dtype_out = DType::FP32;
      gp.trans_b = true;
      stream.gemm(gp);
      auto ex = stream.end_capture();

      ex.set_addr(p_a, d_a0.dev_addr);
      ex.set_addr(p_b, d_b0.dev_addr);
      ex.set_addr(p_c, d_c0.dev_addr);
      stream.launch(ex);
      ex.set_addr(p_a, d_a1.dev_addr);
      ex.set_addr(p_b, d_b1.dev_addr);
      ex.set_addr(p_c, d_c1.dev_addr);
      stream.launch(ex);
      stream.sync();

      auto verify_thd = [&](const char* tag, const std::vector<float>& a_all,
                            const std::vector<float>& b_all, uint64_t c_dev) -> bool {
        std::vector<float> c_all(thd_elems);
        dev->copy_d2h(c_all.data(), c_dev, thd_elems * 4u);
        for (uint32_t h = 0; h < H; ++h) {
          std::vector<float> ah(T * D), bh(D * D), ch(T * D);
          for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(ah.data() + t * D, a_all.data() + (t * H + h) * D, D * 4u);
            std::memcpy(ch.data() + t * D, c_all.data() + (t * H + h) * D, D * 4u);
          }
          std::memcpy(bh.data(), b_all.data() + static_cast<size_t>(h) * D * D, D * D * 4u);
          auto res = gaudirt::test::check_gemm_ref(T, D, D, true, ah, bh, ch, 2e-2, 2e-3);
          if (!res.ok) {
            printf("    FAIL %s head %u\n", tag, h);
            return report_check(tag, res, 2e-2, 2e-3);
          }
        }
        printf("    %-42s 8/8 heads exact FP64 -> OK\n", tag);
        return true;
      };
      if (!verify_thd("9b-1 Interleaved [T=64,H=8,D=128] BMM r0", a0_f32, b0_f32, d_c0.dev_addr)) return 1;
      if (!verify_thd("9b-2 Interleaved [T=64,H=8,D=128] BMM r1", a1_f32, b1_f32, d_c1.dev_addr)) return 1;
    }

    // 9c. Runtime rejection of overlapping batched output (M=2, N=2, K=16, ldc=4, batch=2, stride_c=4)
    {
      auto d_tmp = dev->alloc_hbm(4096, 256);
      GemmParams bad{};
      bad.addr_a = d_tmp.dev_addr; bad.addr_b = d_tmp.dev_addr; bad.addr_c = d_tmp.dev_addr;
      bad.M = 2u; bad.N = 2u; bad.K = 16u;
      bad.batch = 2u; bad.ldc = 4u; bad.stride_c = 4ll;
      bool threw = false;
      try {
        stream.gemm(bad);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      if (!threw) {
        printf("    FAIL 9c overlapping batched output (M=2,N=2,ldc=4,batch=2,sc=4) was NOT rejected!\n");
        return 1;
      }
      printf("    %-42s threw invalid_argument -> OK\n",
             "9c Overlap guard (M=2,N=2,ldc=4,b=2,sc=4)");
    }
  }

  printf("\n=== TEST 05 STAGE 2 MME + 5xEDMA PASSED ===\n");
  return 0;
}
