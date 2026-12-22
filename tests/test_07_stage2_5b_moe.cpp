// SPDX-License-Identifier: Apache-2.0
// Test 07: Stage 2.5b End-to-End Real MoE Block on Gaudi2 Silicon (Mod 2)
//   - Target real model shape: Qwen3-30B-A3B (H=2048, I=768, E=128, top_k=8)
//     + DeepSeek-V3 E=256 Sigmoid+bias fast path & EP sharding
//   - Verifies 0-LUT moe_router_topk, moe_routed_experts, and full moe_block
//     (BF16 & Block-FP8 128x128 weights, skewed/uniform/single-expert-hotspot
//      routing, EP shard, GeGLU/SiLU-OAI, explicit HBM fallback, PatchSlot hot-patch)
//   - Measures uninstrumented steady-state latency, effective HBM BW, TFLOPS & memory watermark.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/moe_plan.hpp"
#include "gaudirt/ops/ops.hpp"
#include "gaudirt/stream.hpp"

using namespace gaudirt;
using namespace gaudirt::ops;

namespace {

int g_failures = 0;

void fail_msg(const char* name, const char* msg) {
  std::printf("  [FAIL] %-46s (%s)\n", name, msg);
  ++g_failures;
}

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Fast lookup table for IEEE E4M3 (bias=7, Gaudi2 FP8_143) -> FP32.
struct Fp8Lut {
  float val[256];
  Fp8Lut() {
    for (int code = 0; code < 256; ++code) {
      if ((code & 0x7f) >= 0x78) {
        val[code] = std::numeric_limits<float>::quiet_NaN();
      } else {
        const float s = (code & 0x80) ? -1.0f : 1.0f;
        const int e = (code >> 3) & 0xf;
        const int m = code & 0x7;
        const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                                   : std::ldexp(1.0f + m / 8.0f, e - 7);
        val[code] = s * mag;
      }
    }
  }
};
const Fp8Lut kFp8Lut;

// Canonical OCP MXFP4 (E2M1) 16 exact values and E8M0 power-of-2 decoder.
constexpr double kE2M1Lut[16] = {
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline double e8m0_to_f64(uint8_t u) {
  if (u == 255u) return std::numeric_limits<double>::quiet_NaN();
  return std::ldexp(1.0, static_cast<int>(u) - 127);
}

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
  float uniform(float scale) {
    const double u = static_cast<double>(next() & 0xFFFFFFFFull) / 4294967296.0;
    return static_cast<float>((u * 2.0 - 1.0) * scale);
  }
};

struct ScopedTempDir {
  std::string path;
  explicit ScopedTempDir(const char* prefix) {
    path = (std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + std::to_string(getpid()))).string();
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

bool verify_close(const char* label, const std::vector<float>& got,
                  const std::vector<double>& ref, double atol, double rtol) {
  if (got.size() != ref.size()) {
    fail_msg(label, "size mismatch");
    return false;
  }
  size_t bad = 0, nans = 0;
  double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++nans;
      ++bad;
      continue;
    }
    const double ae = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (ae > max_abs) max_abs = ae;
    sum_sq_err += ae * ae;
    sum_sq_ref += ref[i] * ref[i];
    if (ae > atol + rtol * std::fabs(ref[i])) ++bad;
  }
  const double l2_rel = std::sqrt(sum_sq_err) / std::max(std::sqrt(sum_sq_ref), 1e-12);
  if (bad == 0u && nans == 0u) {
    std::printf("  [PASS] %-46s (n=%zu, max_abs=%.3e, l2_rel=%.3e)\n",
                label, got.size(), max_abs, l2_rel);
    return true;
  }
  char buf[160];
  std::snprintf(buf, sizeof(buf), "bad=%zu/%zu nans=%zu max_abs=%.3e l2_rel=%.3e",
                bad, got.size(), nans, max_abs, l2_rel);
  fail_msg(label, buf);
  return false;
}

bool verify_close_l2(const char* label, const std::vector<float>& got,
                     const std::vector<double>& ref, double max_l2_rel, double max_abs_cap) {
  if (got.size() != ref.size()) {
    fail_msg(label, "size mismatch");
    return false;
  }
  size_t nans = 0;
  double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++nans;
      continue;
    }
    const double ae = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (ae > max_abs) max_abs = ae;
    sum_sq_err += ae * ae;
    sum_sq_ref += ref[i] * ref[i];
  }
  const double l2_rel = std::sqrt(sum_sq_err) / std::max(std::sqrt(sum_sq_ref), 1e-12);
  if (nans == 0u && l2_rel <= max_l2_rel && max_abs <= max_abs_cap) {
    std::printf("  [PASS] %-46s (n=%zu, max_abs=%.3e, l2_rel=%.3e)\n",
                label, got.size(), max_abs, l2_rel);
    return true;
  }
  char buf[160];
  std::snprintf(buf, sizeof(buf), "nans=%zu max_abs=%.3e (cap=%.2e) l2_rel=%.3e (cap=%.2e)",
                nans, max_abs, max_abs_cap, l2_rel, max_l2_rel);
  fail_msg(label, buf);
  return false;
}

double act_ref_f64(double g, double u, MoeActMode mode, double clamp_limit) {
  if (clamp_limit > 0.0) {
    g = std::min(g, clamp_limit);
    u = std::min(std::max(u, -clamp_limit), clamp_limit);
  }
  double a = 0.0;
  if (mode == MoeActMode::SiLU) {
    a = g / (1.0 + std::exp(-g));
  } else if (mode == MoeActMode::SiLU_OAI) {
    a = g / (1.0 + std::exp(-1.702 * g));
    u += 1.0;
  } else {
    const double inner = (g + 0.044715 * g * g * g) * 0.7978845608028654;
    a = 0.5 * g * (1.0 + std::tanh(inner));
  }
  return a * u;
}

// Host FP64 reference for moe_router_topk
void router_topk_ref_f64(const std::vector<double>& logits,
                         const std::vector<float>* bias,
                         uint32_t rows, uint32_t E, uint32_t K,
                         MoeScoringMode mode, bool renormalize, float routed_scale,
                         std::vector<double>& ref_w, std::vector<int32_t>& ref_id) {
  ref_w.resize(static_cast<size_t>(rows) * K);
  ref_id.resize(static_cast<size_t>(rows) * K);
  std::vector<double> weights(E), choice(E);

  for (uint32_t r = 0; r < rows; ++r) {
    const double* row = logits.data() + static_cast<size_t>(r) * E;
    if (mode == MoeScoringMode::Softmax) {
      double mx = -std::numeric_limits<double>::infinity();
      for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, row[e]);
      double sum = 0.0;
      for (uint32_t e = 0; e < E; ++e) {
        weights[e] = std::exp(row[e] - mx);
        sum += weights[e];
      }
      for (uint32_t e = 0; e < E; ++e) {
        weights[e] /= (sum + 1e-20);
        choice[e] = bias ? (weights[e] + static_cast<double>((*bias)[e])) : row[e];
      }
    } else if (mode == MoeScoringMode::Sigmoid) {
      for (uint32_t e = 0; e < E; ++e) {
        weights[e] = 1.0 / (1.0 + std::exp(-row[e]));
        choice[e] = bias ? (weights[e] + static_cast<double>((*bias)[e])) : weights[e];
      }
    } else {
      for (uint32_t e = 0; e < E; ++e) {
        const double x = row[e];
        const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
        weights[e] = (x < -30.0) ? std::exp(0.5 * x) : std::sqrt(sp);
        choice[e] = bias ? (weights[e] + static_cast<double>((*bias)[e])) : weights[e];
      }
    }

    std::vector<uint32_t> order(E);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      if (choice[a] != choice[b]) return choice[a] > choice[b];
      return a < b;
    });
    double wsum = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
      ref_id[r * K + k] = static_cast<int32_t>(order[k]);
      ref_w[r * K + k] = weights[order[k]];
      wsum += weights[order[k]];
    }
    for (uint32_t k = 0; k < K; ++k) {
      if (renormalize) {
        ref_w[r * K + k] = ref_w[r * K + k] * (static_cast<double>(routed_scale) / (wsum + 1e-20));
      } else {
        ref_w[r * K + k] *= static_cast<double>(routed_scale);
      }
    }
  }
}

// =============================================================================
// Section 1: Pure-VPU 0-LUT moe_router_topk Verification
// =============================================================================
void run_section1_router(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 1: Pure-VPU 0-LUT moe_router_topk ---\n");

  auto run_router_case = [&](const char* label, uint32_t rows, uint32_t E, uint32_t K,
                             MoeScoringMode mode, bool use_bias, bool renorm,
                             float rscale, DType dt, bool test_tie = false) {
    XorShift64 rng(10001u + rows * 31u + E * 7u + static_cast<uint32_t>(mode) * 101u);
    std::vector<float> f_logits(static_cast<size_t>(rows) * E);
    std::vector<uint16_t> b_logits(f_logits.size());
    std::vector<double> d_logits(f_logits.size());
    for (size_t i = 0; i < f_logits.size(); ++i) {
      float v = rng.uniform(3.0f);
      if (test_tie && i < E) v = 1.25f;  // Row 0 all-equal tie -> must pick 0, 1, ..., K-1!
      f_logits[i] = v;
      b_logits[i] = f32_to_bf16(v);
      d_logits[i] = (dt == DType::BF16) ? static_cast<double>(bf16_to_f32(b_logits[i]))
                                        : static_cast<double>(v);
    }
    std::vector<float> bias(E);
    for (uint32_t e = 0; e < E; ++e) bias[e] = rng.uniform(0.25f);

    auto d_in = dev.alloc_hbm(f_logits.size() * dtype_size(dt));
    auto d_bias = dev.alloc_hbm(E * 4u);
    auto d_w = dev.alloc_hbm(static_cast<size_t>(rows) * K * 4u);
    auto d_id = dev.alloc_hbm(static_cast<size_t>(rows) * K * 4u);
    if (dt == DType::BF16) {
      dev.copy_h2d(d_in.addr(), b_logits.data(), b_logits.size() * 2u);
    } else {
      dev.copy_h2d(d_in.addr(), f_logits.data(), f_logits.size() * 4u);
    }
    dev.copy_h2d(d_bias.addr(), bias.data(), E * 4u);

    moe_router_topk(stream, cache, d_in.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
                    d_w.addr(), d_id.addr(), rows, E, K, mode, renorm, rscale, dt);
    stream.sync();

    std::vector<float> got_w(static_cast<size_t>(rows) * K);
    std::vector<int32_t> got_id(static_cast<size_t>(rows) * K);
    dev.copy_d2h(got_w.data(), d_w.addr(), got_w.size() * 4u);
    dev.copy_d2h(got_id.data(), d_id.addr(), got_id.size() * 4u);

    std::vector<double> ref_w;
    std::vector<int32_t> ref_id;
    router_topk_ref_f64(d_logits, use_bias ? &bias : nullptr, rows, E, K,
                        mode, renorm, rscale, ref_w, ref_id);

    size_t id_mismatches = 0;
    for (size_t i = 0; i < got_id.size(); ++i) {
      if (got_id[i] != ref_id[i]) ++id_mismatches;
    }
    if (id_mismatches != 0u) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "id_mismatches=%zu/%zu", id_mismatches, got_id.size());
      fail_msg(label, buf);
      return;
    }
    verify_close(label, got_w, ref_w, 1e-4, 1e-4);
  };

  run_router_case("1a. Router Softmax Qwen3 (E=128,K=8,FP32)",
                  64, 128, 8, MoeScoringMode::Softmax, false, true, 1.0f, DType::FP32, true);
  run_router_case("1a-bf16. Router Softmax (E=128,K=8,BF16)",
                  64, 128, 8, MoeScoringMode::Softmax, false, true, 1.0f, DType::BF16);
  run_router_case("1b. Router Sigmoid DeepSeek fast (E=256,bias)",
                  64, 256, 8, MoeScoringMode::Sigmoid, true, true, 2.5f, DType::FP32);
  run_router_case("1b-bf16. Router Sigmoid (E=256,BF16,nobias)",
                  32, 256, 8, MoeScoringMode::Sigmoid, false, true, 1.0f, DType::BF16);
  run_router_case("1c. Router SqrtSoftplus (E=64,K=4,noren)",
                  32, 64, 4, MoeScoringMode::SqrtSoftplus, true, false, 1.0f, DType::FP32);
}

// =============================================================================
// Section 2 & 3: Real Qwen3-30B-A3B MoE Block (H=2048, I=768, E=128, K=8)
// =============================================================================
void run_section2_and_3_real_moe(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 2: Real Qwen3-30B-A3B MoE Block (H=2048, I=768, E=128, K=8) ---\n");
  auto sram = dev.sram_arena();

  constexpr uint32_t H = 2048u;
  constexpr uint32_t I = 768u;
  constexpr uint32_t N13 = 2u * I;
  constexpr uint32_t E = 128u;
  constexpr uint32_t K = 8u;
  constexpr uint32_t MaxT = 512u;

  // Allocate & populate realistic BF16 AND Block-FP8 128x128 weights for ALL 128 experts!
  // Canonical FCD-first layouts:
  //   w13: {2*I, H, E} = [E, H, 2*I]
  //   w2 : {H, I, E}   = [E, I, H]
  const size_t w13_elems = static_cast<size_t>(E) * H * N13;
  const size_t w2_elems  = static_cast<size_t>(E) * I * H;
  const uint32_t n13_blk = (N13 + 127u) / 128u;
  const uint32_t h_blk   = (H + 127u) / 128u;
  const uint32_t i_blk   = (I + 127u) / 128u;
  const size_t w13_sc_elems = static_cast<size_t>(E) * h_blk * n13_blk;
  const size_t w2_sc_elems  = static_cast<size_t>(E) * i_blk * h_blk;
  const size_t w13_mx4_bytes    = static_cast<size_t>(E) * (H / 2u) * N13;
  const size_t w13_mx4_sc_bytes = static_cast<size_t>(E) * (H / 32u) * N13;
  const size_t w2_mx4_bytes     = static_cast<size_t>(E) * (I / 2u) * H;
  const size_t w2_mx4_sc_bytes  = static_cast<size_t>(E) * (I / 32u) * H;

  // Fast deterministic O(1) initialization:
  // Generate valid E4M3 codes (small finite magnitudes) + 128x128 block scales ->
  // exact FP8 weights, matching BF16 weights, AND OCP MXFP4 (E2M1 + group-32 E8M0) weights
  // for all 128 experts (~2.03 GiB total HBM).
  std::vector<uint8_t> h_w13_fp8(w13_elems), h_w2_fp8(w2_elems);
  std::vector<float> h_w13_sc(w13_sc_elems), h_w2_sc(w2_sc_elems);
  std::vector<uint16_t> h_w13_bf16(w13_elems), h_w2_bf16(w2_elems);
  std::vector<uint8_t> h_w13_mx4(w13_mx4_bytes), h_w13_mx4_sc(w13_mx4_sc_bytes);
  std::vector<uint8_t> h_w2_mx4(w2_mx4_bytes), h_w2_mx4_sc(w2_mx4_sc_bytes);

  {
    // Prebuild a table of 64 clean finite E4M3 codes (exponents 4..7 -> magnitudes 0.125..1.875)
    // combined with realistic 128x128 block scales (0.04..0.08) so weights have real LLM
    // magnitude (~0.03-0.08) and MoE outputs are O(0.5-2.0) — zero trivial ~1e-6 outputs!
    uint8_t valid_codes[64];
    int n_vc = 0;
    for (int s = 0; s < 2; ++s) {
      for (int c = 32; c < 64; ++c) {
        valid_codes[n_vc++] = static_cast<uint8_t>((s << 7) | c);
      }
    }
    XorShift64 rng(0x202605b1ull);
    for (size_t i = 0; i < w13_sc_elems; ++i) {
      h_w13_sc[i] = 0.04f + static_cast<float>(rng.next() & 0xFFu) * (0.04f / 255.0f);
    }
    for (size_t i = 0; i < w2_sc_elems; ++i) {
      h_w2_sc[i] = 0.04f + static_cast<float>(rng.next() & 0xFFu) * (0.04f / 255.0f);
    }
    for (uint32_t e = 0; e < E; ++e) {
      const size_t e13_off = static_cast<size_t>(e) * H * N13;
      const size_t sc13_e = static_cast<size_t>(e) * h_blk * n13_blk;
      for (uint32_t h = 0; h < H; ++h) {
        const size_t sc_row = sc13_e + static_cast<size_t>(h >> 7) * n13_blk;
        uint8_t* dst_fp8 = h_w13_fp8.data() + e13_off + static_cast<size_t>(h) * N13;
        uint16_t* dst_bf = h_w13_bf16.data() + e13_off + static_cast<size_t>(h) * N13;
        for (uint32_t n = 0; n < N13; ++n) {
          const uint8_t code = valid_codes[rng.next() & 63u];
          dst_fp8[n] = code;
          dst_bf[n] = f32_to_bf16(kFp8Lut.val[code] * h_w13_sc[sc_row + (n >> 7)]);
        }
      }
      const size_t e2_off = static_cast<size_t>(e) * I * H;
      const size_t sc2_e = static_cast<size_t>(e) * i_blk * h_blk;
      for (uint32_t k = 0; k < I; ++k) {
        const size_t sc_row = sc2_e + static_cast<size_t>(k >> 7) * h_blk;
        uint8_t* dst_fp8 = h_w2_fp8.data() + e2_off + static_cast<size_t>(k) * H;
        uint16_t* dst_bf = h_w2_bf16.data() + e2_off + static_cast<size_t>(k) * H;
        for (uint32_t h = 0; h < H; ++h) {
          const uint8_t code = valid_codes[rng.next() & 63u];
          dst_fp8[h] = code;
          dst_bf[h] = f32_to_bf16(kFp8Lut.val[code] * h_w2_sc[sc_row + (h >> 7)]);
        }
      }
    }

    // Populate OCP MXFP4 weights (all 16 E2M1 codes, independent lo/hi nibbles) +
    // group-32 E8M0 scales in {120, 121, 122} (2^-7 .. 2^-5 -> std(W) ~ 0.04-0.08).
    XorShift64 mx_rng(0x4d58465034ull);
    for (size_t i = 0; i < w13_mx4_bytes; i += 8u) {
      const uint64_t r = mx_rng.next();
      std::memcpy(h_w13_mx4.data() + i, &r, std::min<size_t>(8u, w13_mx4_bytes - i));
    }
    for (size_t i = 0; i < w2_mx4_bytes; i += 8u) {
      const uint64_t r = mx_rng.next();
      std::memcpy(h_w2_mx4.data() + i, &r, std::min<size_t>(8u, w2_mx4_bytes - i));
    }
    for (size_t i = 0; i < w13_mx4_sc_bytes; ++i) {
      h_w13_mx4_sc[i] = static_cast<uint8_t>(120u + (mx_rng.next() % 3u));
    }
    for (size_t i = 0; i < w2_mx4_sc_bytes; ++i) {
      h_w2_mx4_sc[i] = static_cast<uint8_t>(120u + (mx_rng.next() % 3u));
    }
  }

  auto d_w13_bf16   = dev.alloc_hbm(w13_elems * 2u);
  auto d_w2_bf16    = dev.alloc_hbm(w2_elems * 2u);
  auto d_w13_fp8    = dev.alloc_hbm(w13_elems);
  auto d_w13_sc     = dev.alloc_hbm(w13_sc_elems * 4u);
  auto d_w2_fp8     = dev.alloc_hbm(w2_elems);
  auto d_w2_sc      = dev.alloc_hbm(w2_sc_elems * 4u);
  auto d_w13_mx4    = dev.alloc_hbm(w13_mx4_bytes);
  auto d_w13_mx4_sc = dev.alloc_hbm(w13_mx4_sc_bytes);
  auto d_w2_mx4     = dev.alloc_hbm(w2_mx4_bytes);
  auto d_w2_mx4_sc  = dev.alloc_hbm(w2_mx4_sc_bytes);

  dev.copy_h2d(d_w13_bf16.addr(), h_w13_bf16.data(), w13_elems * 2u);
  dev.copy_h2d(d_w2_bf16.addr(), h_w2_bf16.data(), w2_elems * 2u);
  dev.copy_h2d(d_w13_fp8.addr(), h_w13_fp8.data(), w13_elems);
  dev.copy_h2d(d_w13_sc.addr(), h_w13_sc.data(), w13_sc_elems * 4u);
  dev.copy_h2d(d_w2_fp8.addr(), h_w2_fp8.data(), w2_elems);
  dev.copy_h2d(d_w2_sc.addr(), h_w2_sc.data(), w2_sc_elems * 4u);
  dev.copy_h2d(d_w13_mx4.addr(), h_w13_mx4.data(), w13_mx4_bytes);
  dev.copy_h2d(d_w13_mx4_sc.addr(), h_w13_mx4_sc.data(), w13_mx4_sc_bytes);
  dev.copy_h2d(d_w2_mx4.addr(), h_w2_mx4.data(), w2_mx4_bytes);
  dev.copy_h2d(d_w2_mx4_sc.addr(), h_w2_mx4_sc.data(), w2_mx4_sc_bytes);

  // Router weights [E, H] BF16 + Zipfian-skewed correction bias (hot experts ~8x frequency,
  // cold tail experts ~0 hits — mirrors real production MoE routing!).
  XorShift64 rrng(0x55551234ull);
  std::vector<uint16_t> h_wr(static_cast<size_t>(E) * H);
  for (size_t i = 0; i < h_wr.size(); ++i) h_wr[i] = f32_to_bf16(rrng.uniform(0.06f));
  std::vector<float> h_skew_bias(E);
  for (uint32_t e = 0; e < E; ++e) {
    // Realistic Zipfian popularity skew over Softmax probabilities (mean 1/128 ~ 0.0078):
    // experts 0..15 ~3x-4x hotter, warm middle 16..63, cold tail 64..127 still active.
    h_skew_bias[e] = 0.012f / std::pow(1.0f + static_cast<float>(e) * 0.15f, 1.2f);
  }
  auto d_wr = dev.alloc_hbm(h_wr.size() * 2u);
  auto d_bias = dev.alloc_hbm(E * 4u);
  dev.copy_h2d(d_wr.addr(), h_wr.data(), h_wr.size() * 2u);
  dev.copy_h2d(d_bias.addr(), h_skew_bias.data(), E * 4u);

  // Two distinct input batches A & B [MaxT, H] BF16 for hot-patch verification & benchmarks
  std::vector<uint16_t> h_xA(static_cast<size_t>(MaxT) * H), h_xB(static_cast<size_t>(MaxT) * H);
  for (size_t i = 0; i < h_xA.size(); ++i) {
    h_xA[i] = f32_to_bf16(rrng.uniform(0.7f));
    h_xB[i] = f32_to_bf16(rrng.uniform(0.7f));
  }
  auto d_xA = dev.alloc_hbm(h_xA.size() * 2u);
  auto d_xB = dev.alloc_hbm(h_xB.size() * 2u);
  auto d_outA = dev.alloc_hbm(h_xA.size() * 2u);
  auto d_outB = dev.alloc_hbm(h_xB.size() * 2u);
  dev.copy_h2d(d_xA.addr(), h_xA.data(), h_xA.size() * 2u);
  dev.copy_h2d(d_xB.addr(), h_xB.data(), h_xB.size() * 2u);

  // Helper: exact FP64 expert MLP for explicit (topk_ids, topk_weights)
  auto moe_experts_ref_tokens = [&](const MoeConfig& cfg,
                                    const std::vector<uint16_t>& h_x,
                                    const std::vector<int32_t>& tid,
                                    const std::vector<double>& tw,
                                    const std::vector<uint32_t>& check_toks,
                                    bool add_residual,
                                    std::vector<double>& ref_out) {
    const uint32_t lb = cfg.local_begin;
    const uint32_t le_cnt = (cfg.local_experts == 0u) ? E : cfg.local_experts;
    ref_out.assign(check_toks.size() * H, 0.0);
    std::vector<double> gate(I), up(I), act(I);
    const bool is_fp8   = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
    const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);

    for (size_t ci = 0; ci < check_toks.size(); ++ci) {
      const uint32_t t = check_toks[ci];
      double* out_row = ref_out.data() + ci * H;
      for (uint32_t slot = 0; slot < K; ++slot) {
        const int32_t eid = tid[static_cast<size_t>(t) * K + slot];
        if (eid < static_cast<int32_t>(lb) || eid >= static_cast<int32_t>(lb + le_cnt)) continue;
        const double rw = tw[static_cast<size_t>(t) * K + slot];
        const size_t e13_off = static_cast<size_t>(eid) * H * N13;
        const size_t sc13_e  = static_cast<size_t>(eid) * h_blk * n13_blk;
        const size_t e2_off  = static_cast<size_t>(eid) * I * H;
        const size_t sc2_e   = static_cast<size_t>(eid) * i_blk * h_blk;

        std::fill(gate.begin(), gate.end(), 0.0);
        std::fill(up.begin(), up.end(), 0.0);
        for (uint32_t h = 0; h < H; ++h) {
          const double xv = static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * H + h]));
          if (is_mxfp4) {
            // Canonical {N/2, K, E}: row h has N13/2 bytes (low nibble -> col 2*c, high -> 2*c+1)
            const uint8_t* wr =
                h_w13_mx4.data() + (static_cast<size_t>(eid) * H + h) * (N13 / 2u);
            const uint8_t* sr =
                h_w13_mx4_sc.data() + (static_cast<size_t>(eid) * (H / 32u) + (h >> 5)) * N13;
            for (uint32_t i = 0; i < I; ++i) {
              const uint8_t gc = (wr[i >> 1] >> ((i & 1u) ? 4u : 0u)) & 0xFu;
              const uint32_t ui = I + i;
              const uint8_t uc = (wr[ui >> 1] >> ((ui & 1u) ? 4u : 0u)) & 0xFu;
              gate[i] += xv * kE2M1Lut[gc] * e8m0_to_f64(sr[i]);
              up[i]   += xv * kE2M1Lut[uc] * e8m0_to_f64(sr[ui]);
            }
          } else if (is_fp8) {
            const uint8_t* wr = h_w13_fp8.data() + e13_off + static_cast<size_t>(h) * N13;
            const float* sr = h_w13_sc.data() + sc13_e + static_cast<size_t>(h >> 7) * n13_blk;
            for (uint32_t i = 0; i < I; ++i) {
              gate[i] += xv * static_cast<double>(kFp8Lut.val[wr[i]]) * sr[i >> 7];
              up[i]   += xv * static_cast<double>(kFp8Lut.val[wr[I + i]]) * sr[(I + i) >> 7];
            }
          } else {
            const uint16_t* wr = h_w13_bf16.data() + e13_off + static_cast<size_t>(h) * N13;
            for (uint32_t i = 0; i < I; ++i) {
              gate[i] += xv * static_cast<double>(bf16_to_f32(wr[i]));
              up[i]   += xv * static_cast<double>(bf16_to_f32(wr[I + i]));
            }
          }
        }
        for (uint32_t i = 0; i < I; ++i) {
          act[i] = act_ref_f64(gate[i], up[i], cfg.act_mode, cfg.clamp_limit);
        }
        for (uint32_t i = 0; i < I; ++i) {
          const double av = act[i] * rw;
          if (is_mxfp4) {
            const uint8_t* wr =
                h_w2_mx4.data() + (static_cast<size_t>(eid) * I + i) * (H / 2u);
            const uint8_t* sr =
                h_w2_mx4_sc.data() + (static_cast<size_t>(eid) * (I / 32u) + (i >> 5)) * H;
            for (uint32_t h = 0; h < H; ++h) {
              const uint8_t wc = (wr[h >> 1] >> ((h & 1u) ? 4u : 0u)) & 0xFu;
              out_row[h] += av * kE2M1Lut[wc] * e8m0_to_f64(sr[h]);
            }
          } else if (is_fp8) {
            const uint8_t* wr = h_w2_fp8.data() + e2_off + static_cast<size_t>(i) * H;
            const float* sr = h_w2_sc.data() + sc2_e + static_cast<size_t>(i >> 7) * h_blk;
            for (uint32_t h = 0; h < H; ++h) {
              out_row[h] += av * static_cast<double>(kFp8Lut.val[wr[h]]) * sr[h >> 7];
            }
          } else {
            const uint16_t* wr = h_w2_bf16.data() + e2_off + static_cast<size_t>(i) * H;
            for (uint32_t h = 0; h < H; ++h) {
              out_row[h] += av * static_cast<double>(bf16_to_f32(wr[h]));
            }
          }
        }
      }
      if (add_residual) {
        for (uint32_t h = 0; h < H; ++h) {
          out_row[h] += static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * H + h]));
        }
      }
    }
  };

  // Helper: exact FP64 MoE block reference on selected token indices `check_toks`
  auto moe_block_ref_tokens = [&](const MoeConfig& cfg,
                                  const std::vector<uint16_t>& h_x,
                                  const std::vector<float>* bias,
                                  const std::vector<uint32_t>& check_toks,
                                  bool add_residual,
                                  std::vector<double>& ref_out,
                                  size_t* unique_experts_out = nullptr,
                                  size_t* zero_local_tokens_out = nullptr) {
    const uint32_t T = cfg.num_tokens;
    const uint32_t lb = cfg.local_begin;
    const uint32_t le_cnt = (cfg.local_experts == 0u) ? E : cfg.local_experts;

    // 1. Router GEMM logits [T, E] (exact BF16->FP64)
    std::vector<double> logits(static_cast<size_t>(T) * E, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t e = 0; e < E; ++e) {
        double acc = 0.0;
        for (uint32_t h = 0; h < H; ++h) {
          acc += static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * H + h])) *
                 static_cast<double>(bf16_to_f32(h_wr[static_cast<size_t>(e) * H + h]));
        }
        logits[static_cast<size_t>(t) * E + e] = acc;
      }
    }
    std::vector<double> tw;
    std::vector<int32_t> tid;
    router_topk_ref_f64(logits, bias, T, E, K, cfg.scoring_mode, cfg.renormalize,
                        cfg.routed_scale, tw, tid);

    if (unique_experts_out || zero_local_tokens_out) {
      std::set<int32_t> active_e;
      size_t zero_toks = 0u;
      for (uint32_t t = 0; t < T; ++t) {
        bool any_local = false;
        for (uint32_t k = 0; k < K; ++k) {
          const int32_t id = tid[static_cast<size_t>(t) * K + k];
          if (id >= static_cast<int32_t>(lb) && id < static_cast<int32_t>(lb + le_cnt)) {
            active_e.insert(id);
            any_local = true;
          }
        }
        if (!any_local) ++zero_toks;
      }
      if (unique_experts_out) *unique_experts_out = active_e.size();
      if (zero_local_tokens_out) *zero_local_tokens_out = zero_toks;
    }

    // 2. Expert MLP in FP64 for requested tokens
    moe_experts_ref_tokens(cfg, h_x, tid, tw, check_toks, add_residual, ref_out);
  };

  auto check_moe_case = [&](const char* label, const MoeConfig& cfg, bool use_bias,
                            bool add_res, const std::vector<uint32_t>& check_toks) {
    const auto plan = MoePlan::plan(cfg, sram.available_aligned(256u));
    Buffer hbm_ws;
    if (!plan.fits_in_sram && plan.workspace_bytes > 0u) {
      hbm_ws = dev.alloc_hbm(plan.workspace_bytes, 256u);
    }
    const bool is_fp8   = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
    const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
    const bool has_sc   = is_fp8 || is_mxfp4;
    const AddrRef w13_a = is_mxfp4 ? AddrRef(d_w13_mx4.addr())
                        : (is_fp8  ? AddrRef(d_w13_fp8.addr()) : AddrRef(d_w13_bf16.addr()));
    const AddrRef w13_s = is_mxfp4 ? AddrRef(d_w13_mx4_sc.addr())
                        : (is_fp8  ? AddrRef(d_w13_sc.addr())  : AddrRef{});
    const AddrRef w2_a  = is_mxfp4 ? AddrRef(d_w2_mx4.addr())
                        : (is_fp8  ? AddrRef(d_w2_fp8.addr())  : AddrRef(d_w2_bf16.addr()));
    const AddrRef w2_s  = is_mxfp4 ? AddrRef(d_w2_mx4_sc.addr())
                        : (is_fp8  ? AddrRef(d_w2_sc.addr())   : AddrRef{});
    const int64_t ep_w13_off = is_mxfp4
        ? static_cast<int64_t>(cfg.local_begin) * (H / 2u) * N13
        : static_cast<int64_t>(cfg.local_begin) * H * N13 * (is_fp8 ? 1ll : 2ll);
    const int64_t ep_w13_sc_off = is_mxfp4
        ? static_cast<int64_t>(cfg.local_begin) * (H / 32u) * N13
        : static_cast<int64_t>(cfg.local_begin) * h_blk * n13_blk * 4ll;
    const int64_t ep_w2_off = is_mxfp4
        ? static_cast<int64_t>(cfg.local_begin) * (I / 2u) * H
        : static_cast<int64_t>(cfg.local_begin) * I * H * (is_fp8 ? 1ll : 2ll);
    const int64_t ep_w2_sc_off = is_mxfp4
        ? static_cast<int64_t>(cfg.local_begin) * (I / 32u) * H
        : static_cast<int64_t>(cfg.local_begin) * i_blk * h_blk * 4ll;

    // Pre-fill output buffer with BF16 qNaN (0x7FC0) so zero missed writes can hide!
    dev.memset_u32(d_outA.addr(), 0x7FC07FC0u, static_cast<size_t>(cfg.num_tokens) * H * 2u);

    stream.begin_capture();
    AddrRef px = stream.param_addr(d_xA.addr());
    AddrRef po = stream.param_addr(d_outA.addr());
    moe_block(stream, cache, sram, plan,
              px, d_wr.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
              w13_a + ep_w13_off, has_sc ? (w13_s + ep_w13_sc_off) : AddrRef{},
              w2_a + ep_w2_off, has_sc ? (w2_s + ep_w2_sc_off) : AddrRef{},
              add_res ? px : AddrRef{}, po,
              hbm_ws ? AddrRef(hbm_ws.addr()) : AddrRef{});
    auto exec = stream.end_capture();
    stream.launch(exec);
    stream.sync();

    std::vector<uint16_t> ho(static_cast<size_t>(cfg.num_tokens) * H);
    dev.copy_d2h(ho.data(), d_outA.addr(), ho.size() * 2u);
    size_t non_fin = 0;
    for (uint16_t b : ho) {
      if (!std::isfinite(bf16_to_f32(b))) ++non_fin;
    }
    if (non_fin != 0u) {
      fail_msg(label, "non-finite / unwritten NaN element detected");
      return;
    }
    std::vector<float> got_s;
    got_s.reserve(check_toks.size() * H);
    for (uint32_t t : check_toks) {
      for (uint32_t h = 0; h < H; ++h) got_s.push_back(bf16_to_f32(ho[static_cast<size_t>(t) * H + h]));
    }
    std::vector<double> ref_s;
    moe_block_ref_tokens(cfg, h_xA, use_bias ? &h_skew_bias : nullptr, check_toks, add_res, ref_s);
    if (is_mxfp4) {
      // Zero-BF16 W4A8_E4M3: dynamic FP8_143 activations (~2.4%/GEMM, 0% weight requant -> ~4.3% block L2).
      verify_close_l2(label, got_s, ref_s, 6.0e-2, 0.25);
    } else if (is_fp8 && plan.resolved_mode == MoeExecMode::HybridMme) {
      // Zero-BF16 W8A8_E4M3: dynamic FP8_143 activations + per-col block rescaling (~5.9% analytical L2).
      verify_close_l2(label, got_s, ref_s, 8.0e-2, 0.25);
    } else {
      verify_close(label, got_s, ref_s, 2.5e-2, 2.5e-2);
    }
  };

  // 2a. BF16 Qwen3-30B-A3B decode (T=1), small batch (T=32, ALL tokens), medium batch (T=256)
  {
    MoeConfig cfg{};
    cfg.hidden_dim = H; cfg.inter_dim = I; cfg.num_experts = E; cfg.top_k = K;
    cfg.quant_mode = MoeQuantMode::BF16;
    cfg.scoring_mode = MoeScoringMode::Softmax;
    cfg.act_mode = MoeActMode::SiLU;
    cfg.renormalize = true;

    cfg.num_tokens = 1;
    check_moe_case("2a. MoE Block BF16 T=1 Decode (100% elems)", cfg, true, true, {0});

    cfg.num_tokens = 32;
    std::vector<uint32_t> all32(32);
    std::iota(all32.begin(), all32.end(), 0u);
    check_moe_case("2b. MoE Block BF16 T=32 Skewed (100% elems)", cfg, true, true, all32);

    cfg.num_tokens = 256;
    check_moe_case("2c. MoE Block BF16 T=256 HybridMme SRAM", cfg, true, false,
                   {0, 1, 17, 63, 127, 128, 200, 255});

    // 2d. Block-FP8 128x128 Qwen3-30B-A3B across T=1 (VPU), T=32 (VPU), T=128/256/512 (HybridMme)!
    cfg.quant_mode = MoeQuantMode::BlockFP8_128;
    cfg.num_tokens = 1;
    check_moe_case("2d. MoE Block FP8-128 T=1 Decode VPU (100%)", cfg, true, true, {0});
    cfg.num_tokens = 32;
    cfg.exec_mode = MoeExecMode::VpuStreaming;
    check_moe_case("2e. MoE Block FP8-128 T=32 Skewed VPU (100%)", cfg, true, true, all32);
    cfg.exec_mode = MoeExecMode::Auto;
    cfg.num_tokens = 256;
    check_moe_case("2f. MoE Block FP8-128 T=256 HybridMme SRAM", cfg, true, false,
                   {0, 1, 17, 63, 127, 128, 200, 255});
    cfg.num_tokens = 512;
    check_moe_case("2f-hyb512. MoE FP8-128 T=512 HybridMme SRAM", cfg, true, false,
                   {0, 1, 127, 255, 256, 383, 510, 511});

    // 2f-vpu512: Explicit VpuStreaming at T=512 -> P=4096 > 2048 exercises non-SLM
    // global-scratch fallback in moe_group_pairs_i32.c while fitting in 46 MiB data SRAM!
    {
      MoeConfig cfg_vpu512 = cfg;
      cfg_vpu512.num_tokens = 512;
      cfg_vpu512.exec_mode = MoeExecMode::VpuStreaming;
      const auto plan512 = MoePlan::plan(cfg_vpu512, sram.available_aligned(256u));
      if (plan512.resolved_mode != MoeExecMode::VpuStreaming ||
          plan512.uses_slm_grouping || !plan512.fits_in_sram) {
        fail_msg("2f-vpu512. Plan invariant (VPU non-SLM + SRAM)", "unexpected plan flags");
      } else {
        check_moe_case("2f-vpu512. MoE FP8-128 T=512 VPU non-SLM", cfg_vpu512, true, false,
                       {0, 1, 127, 255, 256, 383, 510, 511});
      }
    }

    // 2f-ovf: HybridMme FORCED OVERFLOW stress test (mme_capacity=2 at T=64 -> heavy overflow
    // into Phase 3 VPU fallback on BOTH BF16 & BlockFP8_128, verified 100% against FP64!)
    {
      std::vector<uint32_t> all64(64);
      std::iota(all64.begin(), all64.end(), 0u);
      MoeConfig cfg_ovf = cfg;
      cfg_ovf.num_tokens = 64;
      cfg_ovf.exec_mode = MoeExecMode::HybridMme;
      cfg_ovf.mme_capacity = 2u;  // forces massive overflow across hot experts!
      cfg_ovf.quant_mode = MoeQuantMode::BF16;
      check_moe_case("2f-ovf-bf16. HybridMme Forced Ovf (cap=2)", cfg_ovf, true, true, all64);
      cfg_ovf.quant_mode = MoeQuantMode::BlockFP8_128;
      check_moe_case("2f-ovf-fp8.  HybridMme Forced Ovf (cap=2)", cfg_ovf, true, true, all64);
    }

    // 2f-f32: FP32 output accumulator path on BOTH VpuStreaming & HybridMme
    for (MoeExecMode em : {MoeExecMode::VpuStreaming, MoeExecMode::HybridMme}) {
      MoeConfig cfg_f32 = cfg;
      cfg_f32.num_tokens = (em == MoeExecMode::HybridMme) ? 64u : 16u;
      cfg_f32.exec_mode = em;
      cfg_f32.out_dtype = DType::FP32;
      const auto plan_f32 = MoePlan::plan(cfg_f32);
      auto d_out_f32 = dev.alloc_hbm(static_cast<size_t>(cfg_f32.num_tokens) * H * 4u);
      dev.memset_u32(d_out_f32.addr(), 0x7FC00000u,
                     static_cast<size_t>(cfg_f32.num_tokens) * H * 4u);
      moe_block(stream, cache, sram, plan_f32,
                d_xA.addr(), d_wr.addr(), d_bias.addr(),
                d_w13_fp8.addr(), d_w13_sc.addr(),
                d_w2_fp8.addr(), d_w2_sc.addr(),
                AddrRef{}, d_out_f32.addr());
      stream.sync();
      std::vector<float> got_f32(static_cast<size_t>(cfg_f32.num_tokens) * H);
      dev.copy_d2h(got_f32.data(), d_out_f32.addr(), got_f32.size() * 4u);
      std::vector<uint32_t> check_f(16);
      std::iota(check_f.begin(), check_f.end(), 0u);
      std::vector<float> got_sub(check_f.size() * H);
      for (size_t ci = 0; ci < check_f.size(); ++ci) {
        std::memcpy(got_sub.data() + ci * H, got_f32.data() + check_f[ci] * H, H * 4u);
      }
      std::vector<double> ref_f32;
      moe_block_ref_tokens(cfg_f32, h_xA, &h_skew_bias, check_f, false, ref_f32);
      if (em == MoeExecMode::HybridMme) {
        verify_close_l2("2f-f32-hyb. MoE FP8-128 HybridMme out=FP32", got_sub, ref_f32, 8.0e-2, 0.25);
      } else {
        verify_close("2f-f32-vpu. MoE FP8-128 VPU out=FP32", got_sub, ref_f32, 2.0e-2, 2.0e-2);
      }
    }

    // 2g & 2h. Alternative activations: GeGLU + SiLU-OAI with clamp_limit=5.0 (VPU & HybridMme)
    cfg.num_tokens = 16;
    std::vector<uint32_t> all16(16);
    std::iota(all16.begin(), all16.end(), 0u);
    cfg.exec_mode = MoeExecMode::VpuStreaming;
    cfg.act_mode = MoeActMode::GeLU_Tanh;
    check_moe_case("2g-vpu. MoE FP8-128 GeGLU VPU (T=16)", cfg, false, false, all16);
    cfg.exec_mode = MoeExecMode::HybridMme;
    check_moe_case("2g-hyb. MoE FP8-128 GeGLU HybridMme (T=16)", cfg, false, false, all16);
    cfg.act_mode = MoeActMode::SiLU_OAI;
    cfg.clamp_limit = 5.0f;
    cfg.exec_mode = MoeExecMode::VpuStreaming;
    check_moe_case("2h-vpu. MoE FP8-128 SiLU-OAI clamp VPU", cfg, false, false, all16);
    cfg.exec_mode = MoeExecMode::HybridMme;
    check_moe_case("2h-hyb. MoE FP8-128 SiLU-OAI clamp HybridMme", cfg, false, false, all16);
    cfg.act_mode = MoeActMode::SiLU;
    cfg.clamp_limit = 0.0f;
    cfg.exec_mode = MoeExecMode::Auto;

    // 2i. Expert Parallelism (EP=4) shard: local_begin=96, local_experts=32 out of E=128
    //     Verifies BOTH zero-local-expert tokens (exact 0.0) AND active-local tokens on
    //     BOTH VpuStreaming and HybridMme!
    cfg.num_tokens = 32;
    cfg.local_begin = 96;
    cfg.local_experts = 32;
    {
      size_t ep_active = 0u, ep_zero_toks = 0u;
      std::vector<double> unused_ep;
      moe_block_ref_tokens(cfg, h_xA, &h_skew_bias, {}, false, unused_ep, &ep_active, &ep_zero_toks);
      std::printf("  [INFO] 2i EP [96..128): active_local_exp=%zu, zero_local_tokens=%zu/32\n",
                  ep_active, ep_zero_toks);
      if (ep_active == 0u || ep_zero_toks == 0u) {
        fail_msg("2i. EP shard coverage precondition",
                 "expected both zero-local and active-local tokens");
      } else {
        cfg.exec_mode = MoeExecMode::VpuStreaming;
        check_moe_case("2i-vpu. EP Shard [96..128) FP8-128 VPU", cfg, true, false, all32);
        cfg.exec_mode = MoeExecMode::HybridMme;
        check_moe_case("2i-hyb. EP Shard [96..128) FP8-128 HybridMme", cfg, true, false, all32);
        cfg.exec_mode = MoeExecMode::Auto;
      }
    }
    cfg.local_begin = 0;
    cfg.local_experts = 0;

    // 2j. Extreme single-expert hot spot (ALL 32 tokens route to expert #7 + #0..6)
    //     Verifies VpuStreaming (SRAM vs HBM bit-exact + FP64) AND HybridMme (cap=8 ->
    //     8 tokens via MME + 24 overflow tokens via VPU on expert #7, verified vs FP64!).
    {
      constexpr uint32_t Th = 32u;
      cfg.num_tokens = Th;
      cfg.exec_mode = MoeExecMode::VpuStreaming;
      const auto plan_h = MoePlan::plan(cfg);
      std::vector<int32_t> h_ids(Th * K);
      std::vector<float> h_ws(Th * K);
      std::vector<double> h_ws_d(Th * K);
      for (uint32_t t = 0; t < Th; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
          h_ids[t * K + k] = static_cast<int32_t>((k == 0) ? 7u : k);
          h_ws[t * K + k] = (k == 0) ? 0.65f : (0.35f / static_cast<float>(K - 1u));
          h_ws_d[t * K + k] = static_cast<double>(h_ws[t * K + k]);
        }
      }
      auto d_ids = dev.alloc_hbm(h_ids.size() * 4u);
      auto d_ws  = dev.alloc_hbm(h_ws.size() * 4u);
      dev.copy_h2d(d_ids.addr(), h_ids.data(), h_ids.size() * 4u);
      dev.copy_h2d(d_ws.addr(), h_ws.data(), h_ws.size() * 4u);
      dev.memset_u32(d_outA.addr(), 0x7FC07FC0u, Th * H * 2u);

      moe_routed_experts(stream, cache, sram, plan_h,
                         d_xA.addr(), d_ids.addr(), d_ws.addr(),
                         d_w13_fp8.addr(), d_w13_sc.addr(),
                         d_w2_fp8.addr(), d_w2_sc.addr(),
                         d_outA.addr());
      // Explicit HBM workspace fallback check (must be BIT-EXACT vs SRAM & reject null!)
      auto plan_hbm = MoePlan::plan(cfg, /*sram_capacity=*/0u);
      bool threw_no_ws = false;
      try {
        moe_routed_experts(stream, cache, sram, plan_hbm,
                           d_xA.addr(), d_ids.addr(), d_ws.addr(),
                           d_w13_fp8.addr(), d_w13_sc.addr(),
                           d_w2_fp8.addr(), d_w2_sc.addr(),
                           d_outB.addr());
      } catch (const std::invalid_argument&) {
        threw_no_ws = true;
      }
      auto d_ws_hbm = dev.alloc_hbm(plan_hbm.workspace_bytes);
      dev.memset_u32(d_outB.addr(), 0x7FC07FC0u, Th * H * 2u);
      moe_routed_experts(stream, cache, sram, plan_hbm,
                         d_xA.addr(), d_ids.addr(), d_ws.addr(),
                         d_w13_fp8.addr(), d_w13_sc.addr(),
                         d_w2_fp8.addr(), d_w2_sc.addr(),
                         d_outB.addr(), d_ws_hbm.addr());
      stream.sync();

      std::vector<uint16_t> ho_s(Th * H), ho_h(Th * H);
      dev.copy_d2h(ho_s.data(), d_outA.addr(), ho_s.size() * 2u);
      dev.copy_d2h(ho_h.data(), d_outB.addr(), ho_h.size() * 2u);
      std::vector<float> got_h(Th * H);
      for (size_t i = 0; i < ho_s.size(); ++i) got_h[i] = bf16_to_f32(ho_s[i]);
      std::vector<double> ref_h;
      moe_experts_ref_tokens(cfg, h_xA, h_ids, h_ws_d, all32, false, ref_h);
      const bool fp64_ok = verify_close("2j-vpu. All-32-to-E7 Hotspot VPU vs FP64",
                                        got_h, ref_h, 2.5e-2, 2.5e-2);
      if (fp64_ok && threw_no_ws && ho_s == ho_h) {
        std::printf("  [PASS] %-46s (0/%zu diffs SRAM vs explicit HBM)\n",
                    "2j-ws. Hotspot Explicit HBM WS Fallback", ho_s.size());
      } else {
        fail_msg("2j-ws. Hotspot Explicit HBM WS Fallback",
                 "missing-workspace guard or SRAM/HBM bit-exactness failed");
      }

      // Same 100%-single-expert hotspot on HybridMme with mme_capacity=8 (8 MME + 24 VPU ovf!)
      MoeConfig cfg_hyb_h = cfg;
      cfg_hyb_h.exec_mode = MoeExecMode::HybridMme;
      cfg_hyb_h.mme_capacity = 8u;
      const auto plan_hyb_h = MoePlan::plan(cfg_hyb_h);
      dev.memset_u32(d_outA.addr(), 0x7FC07FC0u, Th * H * 2u);
      moe_routed_experts(stream, cache, sram, plan_hyb_h,
                         d_xA.addr(), d_ids.addr(), d_ws.addr(),
                         d_w13_fp8.addr(), d_w13_sc.addr(),
                         d_w2_fp8.addr(), d_w2_sc.addr(),
                         d_outA.addr());
      stream.sync();
      dev.copy_d2h(ho_s.data(), d_outA.addr(), ho_s.size() * 2u);
      for (size_t i = 0; i < ho_s.size(); ++i) got_h[i] = bf16_to_f32(ho_s[i]);
      verify_close_l2("2j-hyb. All-32-to-E7 HybridMme(cap=8)+Ovf",
                      got_h, ref_h, 8.0e-2, 0.25);
      cfg.exec_mode = MoeExecMode::Auto;
    }

    // 2k. 2x consecutive UNSYNCED hot-patched moe_block replays with swapped (xA->outA, xB->outB)
    //     on BOTH VpuStreaming (T=32) AND HybridMme (T=128 Block-FP8)!
    for (uint32_t Tp : {32u, 128u}) {
      cfg.num_tokens = Tp;
      cfg.exec_mode = (Tp == 32u) ? MoeExecMode::VpuStreaming : MoeExecMode::HybridMme;
      const auto plan_p = MoePlan::plan(cfg);
      stream.begin_capture();
      AddrRef px = stream.param_addr(0);
      AddrRef po = stream.param_addr(0);
      moe_block(stream, cache, sram, plan_p,
                px, d_wr.addr(), d_bias.addr(),
                d_w13_fp8.addr(), d_w13_sc.addr(),
                d_w2_fp8.addr(), d_w2_sc.addr(),
                px, po);
      auto ex_p = stream.end_capture();

      dev.memset_u32(d_outA.addr(), 0x7FC07FC0u, Tp * H * 2u);
      dev.memset_u32(d_outB.addr(), 0x7FC07FC0u, Tp * H * 2u);
      ex_p.set_addr(px, d_xA.addr());
      ex_p.set_addr(po, d_outA.addr());
      stream.launch(ex_p);
      ex_p.set_addr(px, d_xB.addr());
      ex_p.set_addr(po, d_outB.addr());
      stream.launch(ex_p);
      stream.sync();

      std::vector<uint16_t> hA(Tp * H), hB(Tp * H);
      dev.copy_d2h(hA.data(), d_outA.addr(), hA.size() * 2u);
      dev.copy_d2h(hB.data(), d_outB.addr(), hB.size() * 2u);
      if (hA == hB) {
        fail_msg("2k. 2x Unsynced HotPatch MoE Replay", "outputs A and B unexpectedly identical");
      } else {
        std::vector<uint32_t> chk = (Tp == 32u) ? all32
                                                : std::vector<uint32_t>{0, 1, 31, 63, 64, 95, 126, 127};
        std::vector<float> gA(chk.size() * H), gB(chk.size() * H);
        for (size_t ci = 0; ci < chk.size(); ++ci) {
          for (uint32_t h = 0; h < H; ++h) {
            gA[ci * H + h] = bf16_to_f32(hA[static_cast<size_t>(chk[ci]) * H + h]);
            gB[ci * H + h] = bf16_to_f32(hB[static_cast<size_t>(chk[ci]) * H + h]);
          }
        }
        std::vector<double> rA, rB;
        moe_block_ref_tokens(cfg, h_xA, &h_skew_bias, chk, true, rA);
        moe_block_ref_tokens(cfg, h_xB, &h_skew_bias, chk, true, rB);
        if (Tp == 32u) {
          verify_close("2k-vpu. 2x HotPatch VPU #A (T=32, FP8-128)", gA, rA, 2.5e-2, 2.5e-2);
          verify_close("2k-vpu. 2x HotPatch VPU #B (swapped)", gB, rB, 2.5e-2, 2.5e-2);
        } else {
          verify_close_l2("2k-hyb. 2x HotPatch HybridMme #A (T=128)", gA, rA, 8.0e-2, 0.25);
          verify_close_l2("2k-hyb. 2x HotPatch HybridMme #B (swapped)", gB, rB, 8.0e-2, 0.25);
        }
      }
    }

    // 2l. In-Place Residual (residual == out AND x == residual == out) + Late-Bound Alias Guards!
    //     Covers:
    //       (i)   Zero-expert-output counterexample (out = residual = 1.0 -> MUST stay exact 1.0!)
    //       (ii)  Pre-Norm Transformer pattern: residual == out (same fixed addr & same PatchSlot, x != out)
    //       (iii) Full 3-way in-place: x == residual == out (even under forced cap=2 overflow!)
    //       (iv)  Late-bound distinct-PatchSlot alias rejection: (pr, po) and (px, po) bound to same addr
    {
      // (i) Zero-expert-output counterexample: zero weights, initial residual=out=1.0f!
      constexpr uint32_t Tz = 32u;
      auto d_zero_w13 = dev.alloc_hbm(static_cast<size_t>(E) * H * N13 * 2u);
      dev.memset_u32(d_zero_w13.addr(), 0u, static_cast<size_t>(E) * H * N13 * 2u);
      const std::vector<double> ones_ref(static_cast<size_t>(Tz) * H, 1.0);
      for (MoeExecMode em : {MoeExecMode::VpuStreaming, MoeExecMode::HybridMme}) {
        MoeConfig cz{};
        cz.num_tokens = Tz; cz.hidden_dim = H; cz.inter_dim = I; cz.num_experts = E; cz.top_k = K;
        cz.quant_mode = MoeQuantMode::BF16; cz.exec_mode = em;
        const auto pz = MoePlan::plan(cz);
        dev.memset_u32(d_outA.addr(), 0x3F803F80u, static_cast<size_t>(Tz) * H * 2u);  // BF16 1.0f
        moe_block(stream, cache, sram, pz,
                  d_xA.addr(), d_wr.addr(), AddrRef{},
                  d_zero_w13.addr(), AddrRef{},
                  d_w2_bf16.addr(), AddrRef{},
                  /*residual=*/d_outA.addr(), /*out=*/d_outA.addr());
        stream.sync();
        std::vector<uint16_t> ho(static_cast<size_t>(Tz) * H);
        dev.copy_d2h(ho.data(), d_outA.addr(), ho.size() * 2u);
        std::vector<float> got(ho.size());
        for (size_t i = 0; i < ho.size(); ++i) got[i] = bf16_to_f32(ho[i]);
        verify_close(em == MoeExecMode::HybridMme
                         ? "2l-zero-hyb. residual==out (exp=0, res=1)"
                         : "2l-zero-vpu. residual==out (exp=0, res=1)",
                     got, ones_ref, 0.0, 0.0);
      }

      // (ii) Pre-Norm Transformer in-place (x != h, residual == out == h via same PatchSlot)
      //      AND (iii) Full 3-way in-place (x == residual == out == h, WITH forced cap=2 overflow!)
      constexpr uint32_t Ti = 32u;
      std::vector<uint16_t> h_res_init(static_cast<size_t>(Ti) * H);
      for (size_t i = 0; i < h_res_init.size(); ++i) h_res_init[i] = f32_to_bf16(rrng.uniform(0.8f));
      auto d_h = dev.alloc_hbm(h_res_init.size() * 2u);
      for (MoeExecMode em : {MoeExecMode::VpuStreaming, MoeExecMode::HybridMme}) {
        MoeConfig ci{};
        ci.num_tokens = Ti; ci.hidden_dim = H; ci.inter_dim = I; ci.num_experts = E; ci.top_k = K;
        ci.quant_mode = MoeQuantMode::BlockFP8_128;
        ci.exec_mode = em;
        if (em == MoeExecMode::HybridMme) ci.mme_capacity = 2u;  // Force heavy overflow!
        const auto pi = MoePlan::plan(ci);

        // (ii) Pre-Norm: residual == out == ph (same PatchSlot), distinct px
        stream.begin_capture();
        AddrRef px = stream.param_addr(0);
        AddrRef ph = stream.param_addr(0);
        moe_block(stream, cache, sram, pi,
                  px, d_wr.addr(), d_bias.addr(),
                  d_w13_fp8.addr(), d_w13_sc.addr(),
                  d_w2_fp8.addr(), d_w2_sc.addr(),
                  /*residual=*/ph, /*out=*/ph);
        auto ex_ip = stream.end_capture();

        dev.copy_h2d(d_h.addr(), h_res_init.data(), h_res_init.size() * 2u);
        ex_ip.set_addr(px, d_xA.addr());
        ex_ip.set_addr(ph, d_h.addr());
        stream.launch(ex_ip);
        stream.sync();

        std::vector<uint16_t> ho(h_res_init.size());
        dev.copy_d2h(ho.data(), d_h.addr(), ho.size() * 2u);
        std::vector<float> got(ho.size());
        for (size_t i = 0; i < ho.size(); ++i) got[i] = bf16_to_f32(ho[i]);
        std::vector<double> ref;
        moe_block_ref_tokens(ci, h_xA, &h_skew_bias, all32, false, ref);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] += static_cast<double>(bf16_to_f32(h_res_init[i]));
        if (em == MoeExecMode::HybridMme) {
          verify_close_l2("2l-ip-hyb. PreNorm res==out + Ovf (FP8)", got, ref, 8.0e-2, 0.25);
        } else {
          verify_close("2l-ip-vpu. PreNorm res==out (FP8)", got, ref, 2.5e-2, 2.5e-2);
        }

        // (iii) Full 3-way in-place: x == residual == out == ph (same PatchSlot!)
        stream.begin_capture();
        AddrRef p3 = stream.param_addr(0);
        moe_block(stream, cache, sram, pi,
                  p3, d_wr.addr(), d_bias.addr(),
                  d_w13_fp8.addr(), d_w13_sc.addr(),
                  d_w2_fp8.addr(), d_w2_sc.addr(),
                  /*residual=*/p3, /*out=*/p3);
        auto ex_3w = stream.end_capture();

        dev.copy_h2d(d_h.addr(), h_xA.data(), static_cast<size_t>(Ti) * H * 2u);
        ex_3w.set_addr(p3, d_h.addr());
        stream.launch(ex_3w);
        stream.sync();
        dev.copy_d2h(ho.data(), d_h.addr(), ho.size() * 2u);
        for (size_t i = 0; i < ho.size(); ++i) got[i] = bf16_to_f32(ho[i]);
        moe_block_ref_tokens(ci, h_xA, &h_skew_bias, all32, /*add_residual=*/true, ref);
        if (em == MoeExecMode::HybridMme) {
          verify_close_l2("2l-3w-hyb. x==res==out + Ovf (FP8)", got, ref, 8.0e-2, 0.25);
        } else {
          verify_close("2l-3w-vpu. x==res==out (FP8)", got, ref, 2.5e-2, 2.5e-2);
        }

        // (iv) Late-bound distinct-PatchSlot alias rejection (pr vs po bound to same address!)
        stream.begin_capture();
        AddrRef pr_d = stream.param_addr(0);
        AddrRef po_d = stream.param_addr(0);
        moe_block(stream, cache, sram, pi,
                  d_xA.addr(), d_wr.addr(), d_bias.addr(),
                  d_w13_fp8.addr(), d_w13_sc.addr(),
                  d_w2_fp8.addr(), d_w2_sc.addr(),
                  /*residual=*/pr_d, /*out=*/po_d);
        auto ex_alias = stream.end_capture();
        bool threw_late = false;
        try {
          ex_alias.set_addr(pr_d, d_h.addr());
          ex_alias.set_addr(po_d, d_h.addr());
          stream.launch(ex_alias);
        } catch (const std::invalid_argument&) {
          threw_late = true;
        }
        // Also verify same-domain partial overlap is rejected at record time.
        bool threw_partial = false;
        try {
          moe_block(stream, cache, sram, pi,
                    d_xA.addr(), d_wr.addr(), d_bias.addr(),
                    d_w13_fp8.addr(), d_w13_sc.addr(),
                    d_w2_fp8.addr(), d_w2_sc.addr(),
                    /*residual=*/AddrRef(d_h.addr()), /*out=*/AddrRef(d_h.addr() + 256u));
        } catch (const std::invalid_argument&) {
          threw_partial = true;
        }
        // On HybridMme with an active overflow x-backup (e.g. BF16 HybridMme where k_cast_ovf
        // runs concurrently with scatter_final), distinct PatchSlots (px, ph) bound to the same
        // address MUST be rejected at launch() by L0's inter-op alias guard!
        bool threw_x_alias = true;
        if (em == MoeExecMode::HybridMme) {
          threw_x_alias = false;
          MoeConfig ci_bf = ci;
          ci_bf.quant_mode = MoeQuantMode::BF16;
          const auto pi_bf = MoePlan::plan(ci_bf);
          stream.begin_capture();
          AddrRef px_bf = stream.param_addr(0);
          AddrRef ph_bf = stream.param_addr(0);
          moe_block(stream, cache, sram, pi_bf,
                    px_bf, d_wr.addr(), d_bias.addr(),
                    d_w13_bf16.addr(), AddrRef{},
                    d_w2_bf16.addr(), AddrRef{},
                    /*residual=*/ph_bf, /*out=*/ph_bf);
          auto ex_ip_bf = stream.end_capture();
          try {
            ex_ip_bf.set_addr(px_bf, d_h.addr());
            ex_ip_bf.set_addr(ph_bf, d_h.addr());
            stream.launch(ex_ip_bf);
          } catch (const std::invalid_argument&) {
            threw_x_alias = true;
          }
        }
        if (threw_late && threw_partial && threw_x_alias) {
          std::printf("  [PASS] %-46s (distinct-slot & partial overlap blocked)\n",
                      em == MoeExecMode::HybridMme
                          ? "2l-guard-hyb. Late-Bound Alias Guards"
                          : "2l-guard-vpu. Late-Bound Alias Guards");
        } else {
          fail_msg("2l-guard. Late-Bound Alias Guards",
                   "failed to block distinct-slot or partial residual/x alias");
        }
      }
    }

    // 2m. Non-multiple-of-8 inter_dim=700 BF16 at T=64 (Auto must stay on VpuStreaming & pass FP64!)
    {
      constexpr uint32_t T7 = 64u, I7 = 700u, E7 = 16u, K7 = 4u;
      MoeConfig c7{};
      c7.num_tokens = T7; c7.hidden_dim = H; c7.inter_dim = I7;
      c7.num_experts = E7; c7.top_k = K7;
      c7.quant_mode = MoeQuantMode::BF16;
      c7.exec_mode = MoeExecMode::Auto;
      const auto p7 = MoePlan::plan(c7);
      if (p7.resolved_mode != MoeExecMode::VpuStreaming) {
        fail_msg("2m. BF16 I=700 T=64 Auto mode", "unexpectedly picked HybridMme");
      } else {
        std::vector<uint16_t> hw13_7(static_cast<size_t>(E7) * H * (2u * I7));
        std::vector<uint16_t> hw2_7(static_cast<size_t>(E7) * I7 * H);
        std::vector<uint16_t> hwr_7(static_cast<size_t>(E7) * H);
        for (auto& v : hw13_7) v = f32_to_bf16(rrng.uniform(0.05f));
        for (auto& v : hw2_7)  v = f32_to_bf16(rrng.uniform(0.05f));
        for (auto& v : hwr_7)  v = f32_to_bf16(rrng.uniform(0.06f));
        auto dw13_7 = dev.alloc_hbm(hw13_7.size() * 2u);
        auto dw2_7  = dev.alloc_hbm(hw2_7.size() * 2u);
        auto dwr_7  = dev.alloc_hbm(hwr_7.size() * 2u);
        dev.copy_h2d(dw13_7.addr(), hw13_7.data(), hw13_7.size() * 2u);
        dev.copy_h2d(dw2_7.addr(), hw2_7.data(), hw2_7.size() * 2u);
        dev.copy_h2d(dwr_7.addr(), hwr_7.data(), hwr_7.size() * 2u);
        dev.memset_u32(d_outA.addr(), 0x7FC07FC0u, static_cast<size_t>(T7) * H * 2u);

        moe_block(stream, cache, sram, p7,
                  d_xA.addr(), dwr_7.addr(), AddrRef{},
                  dw13_7.addr(), AddrRef{}, dw2_7.addr(), AddrRef{},
                  d_xA.addr(), d_outA.addr());
        stream.sync();

        std::vector<uint16_t> ho7(static_cast<size_t>(T7) * H);
        dev.copy_d2h(ho7.data(), d_outA.addr(), ho7.size() * 2u);
        // Check tokens {0, 15, 31, 63} against exact FP64 reference!
        const std::vector<uint32_t> chk7 = {0, 15, 31, 63};
        std::vector<double> logits7(static_cast<size_t>(T7) * E7, 0.0);
        for (uint32_t t = 0; t < T7; ++t) {
          for (uint32_t e = 0; e < E7; ++e) {
            double a = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
              a += static_cast<double>(bf16_to_f32(h_xA[static_cast<size_t>(t) * H + h])) *
                   static_cast<double>(bf16_to_f32(hwr_7[static_cast<size_t>(e) * H + h]));
            }
            logits7[static_cast<size_t>(t) * E7 + e] = a;
          }
        }
        std::vector<double> tw7;
        std::vector<int32_t> tid7;
        router_topk_ref_f64(logits7, nullptr, T7, E7, K7, MoeScoringMode::Softmax, true, 1.0f, tw7, tid7);
        std::vector<double> ref7(chk7.size() * H, 0.0);
        std::vector<float> got7(chk7.size() * H);
        std::vector<double> g7(I7), u7(I7), a7(I7);
        for (size_t ci = 0; ci < chk7.size(); ++ci) {
          const uint32_t t = chk7[ci];
          for (uint32_t h = 0; h < H; ++h) {
            got7[ci * H + h] = bf16_to_f32(ho7[static_cast<size_t>(t) * H + h]);
            ref7[ci * H + h] = static_cast<double>(bf16_to_f32(h_xA[static_cast<size_t>(t) * H + h]));
          }
          for (uint32_t sl = 0; sl < K7; ++sl) {
            const int32_t eid = tid7[static_cast<size_t>(t) * K7 + sl];
            const double rw = tw7[static_cast<size_t>(t) * K7 + sl];
            std::fill(g7.begin(), g7.end(), 0.0);
            std::fill(u7.begin(), u7.end(), 0.0);
            const size_t e13 = static_cast<size_t>(eid) * H * (2u * I7);
            const size_t e2  = static_cast<size_t>(eid) * I7 * H;
            for (uint32_t h = 0; h < H; ++h) {
              const double xv = static_cast<double>(bf16_to_f32(h_xA[static_cast<size_t>(t) * H + h]));
              const uint16_t* wr = hw13_7.data() + e13 + static_cast<size_t>(h) * (2u * I7);
              for (uint32_t i = 0; i < I7; ++i) {
                g7[i] += xv * static_cast<double>(bf16_to_f32(wr[i]));
                u7[i] += xv * static_cast<double>(bf16_to_f32(wr[I7 + i]));
              }
            }
            for (uint32_t i = 0; i < I7; ++i) a7[i] = act_ref_f64(g7[i], u7[i], MoeActMode::SiLU, 0.0) * rw;
            for (uint32_t i = 0; i < I7; ++i) {
              const uint16_t* wr = hw2_7.data() + e2 + static_cast<size_t>(i) * H;
              for (uint32_t h = 0; h < H; ++h) ref7[ci * H + h] += a7[i] * static_cast<double>(bf16_to_f32(wr[h]));
            }
          }
        }
        verify_close("2m. BF16 I=700 T=64 Auto->VPU vs FP64", got7, ref7, 2.5e-2, 2.5e-2);
      }
    }

    // 2n. Full-layout candidate selection silicon regression:
    //     BF16 T=2048, H=2048, I=768, E=32, K=2 MUST select B=8 HybridMme (46.055 MiB <= 48 MiB SRAM)
    //     and run with ZERO hbm_workspace, zero NaNs across all 4,194,304 elements, matching FP64!
    {
      constexpr uint32_t T2k = 2048u, E2k = 32u, K2k = 2u;
      MoeConfig c2k{};
      c2k.num_tokens = T2k; c2k.hidden_dim = H; c2k.inter_dim = I;
      c2k.num_experts = E2k; c2k.top_k = K2k;
      c2k.quant_mode = MoeQuantMode::BF16;
      c2k.exec_mode = MoeExecMode::Auto;
      const auto p2k = MoePlan::plan(c2k);
      if (p2k.resolved_mode != MoeExecMode::HybridMme ||
          p2k.mme_chunk_experts != 8u || !p2k.fits_in_sram) {
        fail_msg("2n. BF16 T=2048 E=32 K=2 SRAM plan", "did not select B=8 SRAM-resident HybridMme");
      } else {
        std::vector<uint16_t> hx2k(static_cast<size_t>(T2k) * H);
        for (size_t i = 0; i < hx2k.size(); ++i) hx2k[i] = f32_to_bf16(rrng.uniform(0.7f));
        auto dx2k = dev.alloc_hbm(hx2k.size() * 2u);
        auto dout2k = dev.alloc_hbm(hx2k.size() * 2u);
        dev.copy_h2d(dx2k.addr(), hx2k.data(), hx2k.size() * 2u);
        dev.memset_u32(dout2k.addr(), 0x7FC07FC0u, hx2k.size() * 2u);

        // Reuse first E2k=32 experts from d_w13_bf16 / d_w2_bf16 / d_wr, ZERO hbm_workspace!
        moe_block(stream, cache, sram, p2k,
                  dx2k.addr(), d_wr.addr(), AddrRef{},
                  d_w13_bf16.addr(), AddrRef{},
                  d_w2_bf16.addr(), AddrRef{},
                  dx2k.addr(), dout2k.addr());
        stream.sync();

        std::vector<uint16_t> ho2k(hx2k.size());
        dev.copy_d2h(ho2k.data(), dout2k.addr(), ho2k.size() * 2u);
        size_t non_fin2k = 0u;
        for (uint16_t b : ho2k) {
          if (!std::isfinite(bf16_to_f32(b))) ++non_fin2k;
        }
        if (non_fin2k != 0u) {
          fail_msg("2n. BF16 T=2048 E=32 K=2 SRAM-only", "non-finite / unwritten NaN detected");
        } else {
          const std::vector<uint32_t> chk2k = {0, 1, 511, 1024, 1535, 2047};
          std::vector<double> logits2k(chk2k.size() * E2k, 0.0);
          for (size_t ci = 0; ci < chk2k.size(); ++ci) {
            const uint32_t t = chk2k[ci];
            for (uint32_t e = 0; e < E2k; ++e) {
              double a = 0.0;
              for (uint32_t h = 0; h < H; ++h) {
                a += static_cast<double>(bf16_to_f32(hx2k[static_cast<size_t>(t) * H + h])) *
                     static_cast<double>(bf16_to_f32(h_wr[static_cast<size_t>(e) * H + h]));
              }
              logits2k[ci * E2k + e] = a;
            }
          }
          std::vector<double> tw2k;
          std::vector<int32_t> tid2k;
          router_topk_ref_f64(logits2k, nullptr, static_cast<uint32_t>(chk2k.size()), E2k, K2k,
                              MoeScoringMode::Softmax, true, 1.0f, tw2k, tid2k);
          std::vector<double> ref2k(chk2k.size() * H, 0.0);
          std::vector<float> got2k(chk2k.size() * H);
          std::vector<double> g2k(I), u2k(I), a2k(I);
          for (size_t ci = 0; ci < chk2k.size(); ++ci) {
            const uint32_t t = chk2k[ci];
            for (uint32_t h = 0; h < H; ++h) {
              got2k[ci * H + h] = bf16_to_f32(ho2k[static_cast<size_t>(t) * H + h]);
              ref2k[ci * H + h] = static_cast<double>(bf16_to_f32(hx2k[static_cast<size_t>(t) * H + h]));
            }
            for (uint32_t sl = 0; sl < K2k; ++sl) {
              const int32_t eid = tid2k[ci * K2k + sl];
              const double rw = tw2k[ci * K2k + sl];
              std::fill(g2k.begin(), g2k.end(), 0.0);
              std::fill(u2k.begin(), u2k.end(), 0.0);
              const size_t e13 = static_cast<size_t>(eid) * H * N13;
              const size_t e2  = static_cast<size_t>(eid) * I * H;
              for (uint32_t h = 0; h < H; ++h) {
                const double xv = static_cast<double>(bf16_to_f32(hx2k[static_cast<size_t>(t) * H + h]));
                const uint16_t* wr = h_w13_bf16.data() + e13 + static_cast<size_t>(h) * N13;
                for (uint32_t i = 0; i < I; ++i) {
                  g2k[i] += xv * static_cast<double>(bf16_to_f32(wr[i]));
                  u2k[i] += xv * static_cast<double>(bf16_to_f32(wr[I + i]));
                }
              }
              for (uint32_t i = 0; i < I; ++i) a2k[i] = act_ref_f64(g2k[i], u2k[i], MoeActMode::SiLU, 0.0) * rw;
              for (uint32_t i = 0; i < I; ++i) {
                const uint16_t* wr = h_w2_bf16.data() + e2 + static_cast<size_t>(i) * H;
                for (uint32_t h = 0; h < H; ++h) ref2k[ci * H + h] += a2k[i] * static_cast<double>(bf16_to_f32(wr[h]));
              }
            }
          }
          verify_close("2n. BF16 T=2048 E=32 K=2 B=8 SRAM (46.1M)", got2k, ref2k, 2.5e-2, 2.5e-2);
        }
      }
    }

    // 2o–2t. Real Qwen3-30B-A3B OCP MXFP4 MoE Block (306.0 MiB weights+scales, 0-LUT, 48 MiB SRAM)
    {
      MoeConfig mxc{};
      mxc.hidden_dim = H; mxc.inter_dim = I; mxc.num_experts = E; mxc.top_k = K;
      mxc.quant_mode = MoeQuantMode::MXFP4;
      mxc.scoring_mode = MoeScoringMode::Softmax;
      mxc.act_mode = MoeActMode::SiLU;
      mxc.renormalize = true;

      mxc.num_tokens = 1;
      check_moe_case("2o. MoE MXFP4 T=1 Decode VPU (100% elems)", mxc, true, true, {0});

      mxc.num_tokens = 32;
      std::vector<uint32_t> all32(32);
      std::iota(all32.begin(), all32.end(), 0u);
      mxc.exec_mode = MoeExecMode::VpuStreaming;
      check_moe_case("2p. MoE MXFP4 T=32 Skewed VPU (100% elems)", mxc, true, true, all32);

      mxc.exec_mode = MoeExecMode::Auto;
      mxc.num_tokens = 256;
      check_moe_case("2q-256. MoE MXFP4 T=256 HybridMme SRAM", mxc, true, false,
                     {0, 1, 17, 63, 127, 128, 200, 255});

      mxc.num_tokens = 512;
      check_moe_case("2q-512. MoE MXFP4 T=512 HybridMme SRAM", mxc, true, false,
                     {0, 1, 127, 255, 256, 383, 510, 511});

      // 2r. Forced cap=2 overflow + 3-way x == residual == out (moe_quant_bf16_to_fp8_ovf + Phase 3 VPU!)
      {
        MoeConfig mx_ovf = mxc;
        mx_ovf.num_tokens = 64;
        mx_ovf.exec_mode = MoeExecMode::HybridMme;
        mx_ovf.mme_capacity = 2u;
        const auto plan_ovf = MoePlan::plan(mx_ovf);
        auto d_inpl = dev.alloc_hbm(static_cast<size_t>(mx_ovf.num_tokens) * H * 2u);
        dev.copy_h2d(d_inpl.addr(), h_xA.data(), static_cast<size_t>(mx_ovf.num_tokens) * H * 2u);
        moe_block(stream, cache, sram, plan_ovf,
                  d_inpl.addr(), d_wr.addr(), d_bias.addr(),
                  d_w13_mx4.addr(), d_w13_mx4_sc.addr(),
                  d_w2_mx4.addr(), d_w2_mx4_sc.addr(),
                  d_inpl.addr(), d_inpl.addr());
        stream.sync();
        std::vector<uint16_t> ho_ovf(static_cast<size_t>(mx_ovf.num_tokens) * H);
        dev.copy_d2h(ho_ovf.data(), d_inpl.addr(), ho_ovf.size() * 2u);
        std::vector<float> got_ovf(ho_ovf.size());
        for (size_t i = 0; i < ho_ovf.size(); ++i) got_ovf[i] = bf16_to_f32(ho_ovf[i]);
        std::vector<uint32_t> all64(64);
        std::iota(all64.begin(), all64.end(), 0u);
        std::vector<double> ref_ovf;
        moe_block_ref_tokens(mx_ovf, h_xA, &h_skew_bias, all64, true, ref_ovf);
        verify_close_l2("2r. MoE MXFP4 Ovf(cap=2) 3-way x==res==out", got_ovf, ref_ovf, 6.0e-2, 0.25);

        // 2r-real-ovf: Guarantee REAL Phase 3 VPU overflow (mme_zero_overflow == false via
        // op-budget clamping at T=512, cap=1 -> >=1728 pairs overflow) on 3-way x==res==out!
        for (MoeQuantMode qm_o : {MoeQuantMode::BlockFP8_128, MoeQuantMode::MXFP4}) {
          MoeConfig co = mxc;
          co.quant_mode = qm_o;
          co.num_tokens = 512;
          co.exec_mode = MoeExecMode::HybridMme;
          co.mme_capacity = 1u;
          const auto po = MoePlan::plan(co, 0u);  // force d_ws_o so ovf_groups readback inspects exact WS
          const bool is_mxo = (qm_o == MoeQuantMode::MXFP4);
          auto d_x_ip = dev.alloc_hbm(static_cast<size_t>(co.num_tokens) * H * 2u);
          auto d_ws_o = dev.alloc_hbm(po.workspace_bytes);
          dev.copy_h2d(d_x_ip.addr(), h_xA.data(), static_cast<size_t>(co.num_tokens) * H * 2u);
          moe_block(stream, cache, sram, po,
                    d_x_ip.addr(), d_wr.addr(), d_bias.addr(),
                    is_mxo ? d_w13_mx4.addr() : d_w13_fp8.addr(),
                    is_mxo ? d_w13_mx4_sc.addr() : d_w13_sc.addr(),
                    is_mxo ? d_w2_mx4.addr() : d_w2_fp8.addr(),
                    is_mxo ? d_w2_mx4_sc.addr() : d_w2_sc.addr(),
                    d_x_ip.addr(), d_x_ip.addr(), d_ws_o.addr());
          stream.sync();
          int32_t ovf_g = 0;
          dev.copy_d2h(&ovf_g, d_ws_o.addr() + po.layout.group_meta_off + 63u * 4u, 4u);
          std::vector<uint16_t> ho_ip(static_cast<size_t>(co.num_tokens) * H);
          dev.copy_d2h(ho_ip.data(), d_x_ip.addr(), ho_ip.size() * 2u);
          const std::vector<uint32_t> chk = {0, 17, 63, 128, 384, 511};
          std::vector<float> got_ip;
          for (uint32_t t : chk)
            for (uint32_t h = 0; h < H; ++h)
              got_ip.push_back(bf16_to_f32(ho_ip[static_cast<size_t>(t) * H + h]));
          std::vector<double> ref_ip;
          moe_block_ref_tokens(co, h_xA, &h_skew_bias, chk, true, ref_ip);
          const char* lbl = is_mxo ? "2r-real-ovf. MXFP4 cap=1 Phase3 x==res==out"
                                   : "2r-real-ovf. FP8 cap=1 Phase3 x==res==out";
          if (po.mme_zero_overflow || ovf_g <= 0) {
            fail_msg(lbl, "expected real Phase 3 VPU overflow (ovf_groups > 0)");
          } else {
            verify_close_l2(lbl, got_ip, ref_ip, is_mxo ? 6.0e-2 : 7.5e-2, 0.25);
          }
        }
      }

      // 2s. MXFP4 GeGLU & SiLU-OAI clamp (both VPU and HybridMme)
      {
        MoeConfig mxa = mxc;
        mxa.num_tokens = 16;
        std::vector<uint32_t> all16(16);
        std::iota(all16.begin(), all16.end(), 0u);
        mxa.act_mode = MoeActMode::GeLU_Tanh;
        mxa.exec_mode = MoeExecMode::VpuStreaming;
        check_moe_case("2s-geglu-vpu. MoE MXFP4 GeGLU VPU", mxa, false, false, all16);
        mxa.exec_mode = MoeExecMode::HybridMme;
        check_moe_case("2s-geglu-hyb. MoE MXFP4 GeGLU HybridMme", mxa, false, false, all16);
        mxa.act_mode = MoeActMode::SiLU_OAI;
        mxa.clamp_limit = 5.0f;
        mxa.exec_mode = MoeExecMode::VpuStreaming;
        check_moe_case("2s-oai-vpu.   MoE MXFP4 SiLU-OAI VPU", mxa, false, false, all16);
        mxa.exec_mode = MoeExecMode::HybridMme;
        check_moe_case("2s-oai-hyb.   MoE MXFP4 SiLU-OAI HybridMme", mxa, false, false, all16);
      }

      // 2t. MXFP4 EP shard [96..128) (VPU & HybridMme) + 2x unsynced PatchSlot hot-patch replay
      {
        MoeConfig mxep = mxc;
        mxep.num_tokens = 32;
        mxep.local_begin = 96;
        mxep.local_experts = 32;
        mxep.exec_mode = MoeExecMode::VpuStreaming;
        check_moe_case("2t-ep-vpu. MoE MXFP4 EP [96..128) VPU", mxep, true, false, all32);
        mxep.exec_mode = MoeExecMode::HybridMme;
        check_moe_case("2t-ep-hyb. MoE MXFP4 EP [96..128) HybridMme", mxep, true, false, all32);

        MoeConfig mxp = mxc;
        mxp.num_tokens = 64;
        mxp.exec_mode = MoeExecMode::HybridMme;
        const auto plan_p = MoePlan::plan(mxp);
        stream.begin_capture();
        AddrRef px = stream.param_addr(d_xA.addr());
        AddrRef po = stream.param_addr(d_outA.addr());
        moe_block(stream, cache, sram, plan_p,
                  px, d_wr.addr(), d_bias.addr(),
                  d_w13_mx4.addr(), d_w13_mx4_sc.addr(),
                  d_w2_mx4.addr(), d_w2_mx4_sc.addr(),
                  px, po);
        auto ex_p = stream.end_capture();

        dev.memset_u32(d_outA.addr(), 0x7FC17FC1u, static_cast<size_t>(mxp.num_tokens) * H * 2u);
        dev.memset_u32(d_outB.addr(), 0x7FC27FC2u, static_cast<size_t>(mxp.num_tokens) * H * 2u);
        stream.launch(ex_p);
        ex_p.set_addr(px, d_xB.addr());
        ex_p.set_addr(po, d_outB.addr());
        stream.launch(ex_p);
        stream.sync();

        const std::vector<uint32_t> chk = {0, 15, 31, 63};
        std::vector<uint16_t> hoA(static_cast<size_t>(mxp.num_tokens) * H);
        std::vector<uint16_t> hoB(static_cast<size_t>(mxp.num_tokens) * H);
        dev.copy_d2h(hoA.data(), d_outA.addr(), hoA.size() * 2u);
        dev.copy_d2h(hoB.data(), d_outB.addr(), hoB.size() * 2u);
        std::vector<float> gA, gB;
        for (uint32_t t : chk) {
          for (uint32_t h = 0; h < H; ++h) {
            gA.push_back(bf16_to_f32(hoA[static_cast<size_t>(t) * H + h]));
            gB.push_back(bf16_to_f32(hoB[static_cast<size_t>(t) * H + h]));
          }
        }
        std::vector<double> rA, rB;
        moe_block_ref_tokens(mxp, h_xA, &h_skew_bias, chk, true, rA);
        moe_block_ref_tokens(mxp, h_xB, &h_skew_bias, chk, true, rB);
        verify_close_l2("2t-patchA. MXFP4 HybridMme Unsynced A", gA, rA, 6.0e-2, 0.25);
        verify_close_l2("2t-patchB. MXFP4 HybridMme Unsynced B", gB, rB, 6.0e-2, 0.25);
      }
    }
  }

  // ===========================================================================
  // Section 3: End-to-End Mod 2 3-Way Comparison (BF16 vs Block-FP8 vs OCP MXFP4)
  // ===========================================================================
  std::printf("\n--- Section 3: Qwen3-30B-A3B MoE Block Mod 2 3-Way Perf & Memory Watermark ---\n");
  std::printf("  Weights HBM: BF16 = %.1f MiB | Block-FP8-128 = %.1f MiB (+ %.2f MiB sc) | OCP MXFP4 = %.1f MiB (%.1f + %.1f sc)\n",
              (w13_elems + w2_elems) * 2.0 / (1024.0 * 1024.0),
              (w13_elems + w2_elems) * 1.0 / (1024.0 * 1024.0),
              (w13_sc_elems + w2_sc_elems) * 4.0 / (1024.0 * 1024.0),
              (w13_mx4_bytes + w2_mx4_bytes + w13_mx4_sc_bytes + w2_mx4_sc_bytes) / (1024.0 * 1024.0),
              (w13_mx4_bytes + w2_mx4_bytes) / (1024.0 * 1024.0),
              (w13_mx4_sc_bytes + w2_mx4_sc_bytes) / (1024.0 * 1024.0));

  auto bench_row = [&](MoeQuantMode qm, MoeExecMode em, uint32_t T, bool use_bias,
                       const char* routing_tag) -> double {
    const bool is_fp8   = (qm == MoeQuantMode::BlockFP8_128);
    const bool is_mxfp4 = (qm == MoeQuantMode::MXFP4);
    const char* qname = is_mxfp4 ? "MXFP4" : (is_fp8 ? "BlockFP8" : "BF16");
    const double bytes_per_expert = is_mxfp4
        ? static_cast<double>((H / 2u) * N13 + (H / 32u) * N13 + (I / 2u) * H + (I / 32u) * H)
        : (static_cast<double>(H * N13 + I * H) * (is_fp8 ? 1.0 : 2.0) +
           (is_fp8 ? static_cast<double>(h_blk * n13_blk + i_blk * h_blk) * 4.0 : 0.0));

    MoeConfig cfg{};
    cfg.num_tokens = T; cfg.hidden_dim = H; cfg.inter_dim = I;
    cfg.num_experts = E; cfg.top_k = K;
    cfg.quant_mode = qm;
    cfg.exec_mode = em;
    cfg.scoring_mode = MoeScoringMode::Softmax;
    cfg.act_mode = MoeActMode::SiLU;
    cfg.renormalize = true;
    const auto plan = MoePlan::plan(cfg);

    size_t active_exp = 0;
    std::vector<double> unused_ref;
    moe_block_ref_tokens(cfg, h_xA, use_bias ? &h_skew_bias : nullptr,
                         {}, false, unused_ref, &active_exp);

    const AddrRef w13_a = is_mxfp4 ? AddrRef(d_w13_mx4.addr())
                        : (is_fp8  ? AddrRef(d_w13_fp8.addr()) : AddrRef(d_w13_bf16.addr()));
    const AddrRef w13_s = is_mxfp4 ? AddrRef(d_w13_mx4_sc.addr())
                        : (is_fp8  ? AddrRef(d_w13_sc.addr())  : AddrRef{});
    const AddrRef w2_a  = is_mxfp4 ? AddrRef(d_w2_mx4.addr())
                        : (is_fp8  ? AddrRef(d_w2_fp8.addr())  : AddrRef(d_w2_bf16.addr()));
    const AddrRef w2_s  = is_mxfp4 ? AddrRef(d_w2_mx4_sc.addr())
                        : (is_fp8  ? AddrRef(d_w2_sc.addr())   : AddrRef{});

    stream.begin_capture();
    moe_block(stream, cache, sram, plan,
              d_xA.addr(), d_wr.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
              w13_a, w13_s, w2_a, w2_s,
              d_xA.addr(), d_outA.addr());
    auto ex = stream.end_capture();

    const int warmup = 5;
    const int iters = (T <= 32u) ? 30 : 20;
    for (int i = 0; i < warmup; ++i) stream.launch(ex);
    stream.sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) stream.launch(ex);
    stream.sync();
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    const double active_w_bytes =
        static_cast<double>(active_exp) * bytes_per_expert +
        static_cast<double>(E) * H * 2.0 + static_cast<double>(T) * H * 4.0;
    const double eff_bw_gbs = (active_w_bytes / 1e9) / (us * 1e-6);
    const double flops = 2.0 * T * (static_cast<double>(E) * H +
                                    static_cast<double>(K) * 3.0 * I * H);
    const double tflops = flops / (us * 1e6);
    const char* eng = (plan.resolved_mode == MoeExecMode::HybridMme) ? "HybMME" : "VPU";

    std::printf("  %-8s | %-6s | %-6s | %-4u | %3zu/%-3u | %6.2f M |  0.00 M | %7.1f us | %5.0f GB/s | %5.2f T\n",
                qname, eng, routing_tag, T, active_exp, E,
                plan.workspace_bytes / (1024.0 * 1024.0),
                us, eff_bw_gbs, tflops);
    return us;
  };

  std::printf("  %-8s | %-6s | %-6s | %-4s | %-7s | %-8s | %-7s | %-10s | %-9s | %-8s\n",
              "Quant", "Engine", "Route", "T", "ActExp", "SRAM MiB", "HBM Scr", "Latency", "Eff BW", "TFLOPS");
  for (MoeQuantMode qm : {MoeQuantMode::BF16, MoeQuantMode::BlockFP8_128, MoeQuantMode::MXFP4}) {
    for (uint32_t T : {1u, 8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
      bench_row(qm, MoeExecMode::Auto, T, /*use_bias=*/false, "Qwen3");
    }
  }
  std::printf("\n  --- Auto Crossover Calibration (VPU vs HybridMme at T=16, 32, 64) ---\n");
  for (MoeQuantMode qm : {MoeQuantMode::BlockFP8_128, MoeQuantMode::MXFP4}) {
    for (uint32_t T : {16u, 32u, 64u}) {
      bench_row(qm, MoeExecMode::VpuStreaming, T, false, "Qwen3");
      bench_row(qm, MoeExecMode::HybridMme,    T, false, "Qwen3");
    }
  }
  std::printf("\n  --- Same-Distribution Head-to-Head (Natural & Heavy Zipfian Skew) ---\n");
  for (MoeQuantMode qm : {MoeQuantMode::BF16, MoeQuantMode::BlockFP8_128, MoeQuantMode::MXFP4}) {
    const char* qname = (qm == MoeQuantMode::MXFP4) ? "MXFP4"
                      : ((qm == MoeQuantMode::BlockFP8_128) ? "BlockFP8" : "BF16");
    for (uint32_t T : {256u, 512u}) {
      const double u_vpu_nat = bench_row(qm, MoeExecMode::VpuStreaming, T, false, "Qwen3");
      const double u_hyb_nat = bench_row(qm, MoeExecMode::HybridMme,    T, false, "Qwen3");
      const double u_vpu_skw = bench_row(qm, MoeExecMode::VpuStreaming, T, true,  "Skew");
      const double u_hyb_skw = bench_row(qm, MoeExecMode::HybridMme,    T, true,  "Skew");
      std::printf("    => %s T=%u same-route speedup: natural=%.2fx (%.1f vs %.1f us) | skew=%.2fx (%.1f vs %.1f us)\n",
                  qname, T,
                  u_vpu_nat / u_hyb_nat, u_vpu_nat, u_hyb_nat,
                  u_vpu_skw / u_hyb_skw, u_vpu_skw, u_hyb_skw);
    }
  }

  std::printf("\n  --- End-to-End Dequant HybridMme 1-Slot Serial vs 2-Slot Ping-Pong (ABBA) ---\n");
  for (MoeQuantMode qm : {MoeQuantMode::BlockFP8_128, MoeQuantMode::MXFP4}) {
    const bool is_mx = (qm == MoeQuantMode::MXFP4);
    const char* qname = is_mx ? "MXFP4" : "BlockFP8";
    for (uint32_t T : {256u, 512u}) {
      MoeConfig cfg_pp{};
      cfg_pp.num_tokens = T; cfg_pp.hidden_dim = H; cfg_pp.inter_dim = I;
      cfg_pp.num_experts = E; cfg_pp.top_k = K;
      cfg_pp.quant_mode = qm;
      cfg_pp.exec_mode = MoeExecMode::HybridMme;
      const auto plan_2s = MoePlan::plan(cfg_pp);
      auto plan_1s = plan_2s;
      plan_1s.layout.mme_w_slot1_off = plan_1s.layout.mme_w_slot0_off;  // Force 1-slot serial!

      auto capture_plan = [&](const MoePlan& pl, AddrRef out_buf) {
        stream.begin_capture();
        moe_block(stream, cache, sram, pl,
                  d_xA.addr(), d_wr.addr(), AddrRef{},
                  is_mx ? d_w13_mx4.addr() : d_w13_fp8.addr(),
                  is_mx ? d_w13_mx4_sc.addr() : d_w13_sc.addr(),
                  is_mx ? d_w2_mx4.addr() : d_w2_fp8.addr(),
                  is_mx ? d_w2_mx4_sc.addr() : d_w2_sc.addr(),
                  d_xA.addr(), out_buf);
        return stream.end_capture();
      };
      auto ex_1s = capture_plan(plan_1s, d_outA.addr());
      auto ex_2s = capture_plan(plan_2s, d_outB.addr());

      // Bit-exactness & finiteness parity between 1-slot serial and 2-slot ping-pong
      // Pre-fill with TWO DISTINCT NaN bit patterns so any shared missed write triggers both checks!
      dev.memset_u32(d_outA.addr(), 0x7FC17FC1u, static_cast<size_t>(T) * H * 2u);
      dev.memset_u32(d_outB.addr(), 0x7FC27FC2u, static_cast<size_t>(T) * H * 2u);
      stream.launch(ex_1s);
      stream.launch(ex_2s);
      stream.sync();
      std::vector<uint16_t> h1(static_cast<size_t>(T) * H), h2(static_cast<size_t>(T) * H);
      dev.copy_d2h(h1.data(), d_outA.addr(), h1.size() * 2u);
      dev.copy_d2h(h2.data(), d_outB.addr(), h2.size() * 2u);
      size_t bit_diffs = 0u, non_fin = 0u;
      for (size_t i = 0; i < h1.size(); ++i) {
        if (h1[i] != h2[i]) ++bit_diffs;
        if (!std::isfinite(bf16_to_f32(h1[i])) || !std::isfinite(bf16_to_f32(h2[i]))) ++non_fin;
      }
      if (bit_diffs != 0u || non_fin != 0u) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "bit_diffs=%zu/%zu non_fin=%zu", bit_diffs, h1.size(), non_fin);
        fail_msg(is_mx ? "3-pp. 1-slot vs 2-slot MXFP4 bit parity"
                       : "3-pp. 1-slot vs 2-slot FP8 bit parity", buf);
      }

      auto measure = [&](const GraphExec& ex) {
        for (int i = 0; i < 4; ++i) stream.launch(ex);
        stream.sync();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) stream.launch(ex);
        stream.sync();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / 20.0;
      };
      const double a1 = measure(ex_1s);
      const double b1 = measure(ex_2s);
      const double b2 = measure(ex_2s);
      const double a2 = measure(ex_1s);
      const double u_1s = 0.5 * (a1 + a2);
      const double u_2s = 0.5 * (b1 + b2);
      std::printf("  %-8s T=%3u ABBA | 1-slot serial = %7.1f us | 2-slot PP = %7.1f us | saved = %5.1f us (%.2fx) | bit_diffs=%zu/%zu non_fin=%zu [%s]\n",
                  qname, T, u_1s, u_2s, u_1s - u_2s, u_1s / u_2s,
                  bit_diffs, h1.size(), non_fin,
                  (bit_diffs == 0u && non_fin == 0u) ? "PASS" : "FAIL");
    }
  }

  // --- Section 3b: Large-Batch T=4096 MXFP4 Zero-Overflow Audit (Natural & Zipfian Skew) ---
  {
    std::printf("\n  --- Large-Batch T=4096 MXFP4 Zero-Overflow Audit (Natural & Heavy Zipfian Skew) ---\n");
    constexpr uint32_t T4K = 4096u;
    XorShift64 rng4k(0x4096A3B1ull);
    std::vector<uint16_t> h_x4k(static_cast<size_t>(T4K) * H);
    for (auto& v : h_x4k) v = f32_to_bf16(rng4k.uniform(0.7f));
    auto d_x4k = dev.alloc_hbm(h_x4k.size() * 2u);
    auto d_o4k = dev.alloc_hbm(h_x4k.size() * 2u);
    dev.copy_h2d(d_x4k.addr(), h_x4k.data(), h_x4k.size() * 2u);

    MoeConfig cfg4k{};
    cfg4k.num_tokens = T4K; cfg4k.hidden_dim = H; cfg4k.inter_dim = I;
    cfg4k.num_experts = E; cfg4k.top_k = K;
    cfg4k.quant_mode = MoeQuantMode::MXFP4;
    cfg4k.exec_mode = MoeExecMode::Auto;
    cfg4k.scoring_mode = MoeScoringMode::Softmax;
    cfg4k.act_mode = MoeActMode::SiLU;
    cfg4k.renormalize = true;
    const auto plan4k = MoePlan::plan(cfg4k);
    const auto plan4k_hbm = MoePlan::plan(cfg4k, 0u);
    auto d_ws4k = dev.alloc_hbm(plan4k.workspace_bytes);
    auto d_ws4k_hbm = dev.alloc_hbm(plan4k_hbm.workspace_bytes);
    auto d_texp_rb = dev.alloc_hbm(static_cast<size_t>(plan4k.mme_num_tiles + 2u) * 4u);

    for (bool use_bias : {false, true}) {
      const char* tag = use_bias ? "Skew" : "Natural";
      const size_t sram_off_before = (sram.used() + 255u) & ~size_t(255u);
      stream.begin_capture();
      moe_block(stream, cache, sram, plan4k,
                d_x4k.addr(), d_wr.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
                d_w13_mx4.addr(), d_w13_mx4_sc.addr(), d_w2_mx4.addr(), d_w2_mx4_sc.addr(),
                d_x4k.addr(), d_o4k.addr(), d_ws4k.addr());
      auto ex4k = stream.end_capture();

      dev.memset_u32(d_o4k.addr(), 0x7FC17FC1u, static_cast<size_t>(T4K) * H * 2u);
      stream.launch(ex4k);
      stream.sync();

      // Read back exact routing & tile telemetry (from Hot SRAM via EDMA when uses_split_sram!)
      std::vector<int32_t> tile_exp(plan4k.mme_num_tiles + 2u);
      if (plan4k.uses_split_sram) {
        const uint64_t texp_sram =
            sram.base() + sram_off_before + plan4k.layout.mme_tile_exp_off;
        stream.edma_copy(d_texp_rb.addr(), texp_sram, tile_exp.size() * 4u);
        stream.sync();
        dev.copy_d2h(tile_exp.data(), d_texp_rb.addr(), tile_exp.size() * 4u);
      } else {
        dev.copy_d2h(tile_exp.data(), d_ws4k.addr() + plan4k.layout.mme_tile_exp_off,
                     tile_exp.size() * 4u);
      }
      const int32_t any_ovf = tile_exp[plan4k.mme_num_tiles];
      const int32_t v_used  = tile_exp[plan4k.mme_num_tiles + 1u];
      std::vector<uint32_t> deq_per_exp(E, 0u);
      for (int32_t v = 0; v < v_used; ++v) {
        if (tile_exp[v] >= 0 && tile_exp[v] < static_cast<int32_t>(E))
          deq_per_exp[tile_exp[v]]++;
      }
      const uint32_t max_deq = *std::max_element(deq_per_exp.begin(), deq_per_exp.end());

      // Verify exact pruned GraphExec TPC op count (+1 for 1-core moe_chunk_pred_prep),
      // Phase 3 elision & Hot-SRAM/Cold-HBM split!
      const bool prune_ok =
          plan4k.mme_zero_overflow && plan4k.uses_split_sram && !plan4k.fits_in_sram &&
          plan4k.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
          plan4k.layout.group_meta_off == 0u && plan4k.layout.pair_map_off == 0u &&
          plan4k.layout.inter_act_off == 0u && plan4k.layout.pair_out_off == 0u &&
          ex4k.num_tpc_ops() == 107u;

      // Check 100% of 8,388,608 elements finite + FP64 accuracy on 6 boundary/interior tokens
      std::vector<uint16_t> ho4k(static_cast<size_t>(T4K) * H);
      dev.copy_d2h(ho4k.data(), d_o4k.addr(), ho4k.size() * 2u);
      size_t non_fin = 0;
      for (uint16_t u : ho4k) {
        if (!std::isfinite(bf16_to_f32(u))) ++non_fin;
      }
      const std::vector<uint32_t> chk = {0u, 1u, 1024u, 2047u, 4094u, 4095u};
      std::vector<float> got_chk;
      for (uint32_t t : chk)
        for (uint32_t h = 0; h < H; ++h)
          got_chk.push_back(bf16_to_f32(ho4k[static_cast<size_t>(t) * H + h]));
      std::vector<double> ref_chk;
      moe_block_ref_tokens(cfg4k, h_x4k, use_bias ? &h_skew_bias : nullptr, chk, true, ref_chk);

      // Exact bit-for-bit parity against pure-HBM (sram_cap=0) across all 8,388,608 elements!
      dev.memset_u32(d_o4k.addr(), 0x7FC27FC2u, static_cast<size_t>(T4K) * H * 2u);
      moe_block(stream, cache, sram, plan4k_hbm,
                d_x4k.addr(), d_wr.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
                d_w13_mx4.addr(), d_w13_mx4_sc.addr(), d_w2_mx4.addr(), d_w2_mx4_sc.addr(),
                d_x4k.addr(), d_o4k.addr(), d_ws4k_hbm.addr());
      stream.sync();
      std::vector<uint16_t> ho4k_hbm(static_cast<size_t>(T4K) * H);
      dev.copy_d2h(ho4k_hbm.data(), d_o4k.addr(), ho4k_hbm.size() * 2u);
      size_t split_diffs = 0u;
      for (size_t i = 0; i < ho4k.size(); ++i) {
        if (ho4k[i] != ho4k_hbm[i]) ++split_diffs;
      }

      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "3b. T=4096 MXFP4 %s (split-SRAM, 0 ovf)", tag);
      if (non_fin != 0u || any_ovf != 0 || !prune_ok || split_diffs != 0u) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "non_fin=%zu any_ovf=%d prune_ok=%d split_diffs=%zu tpc_ops=%zu",
                      non_fin, any_ovf, prune_ok ? 1 : 0, split_diffs, ex4k.num_tpc_ops());
        fail_msg(lbl, msg);
      } else {
        verify_close_l2(lbl, got_chk, ref_chk, 6.0e-2, 0.25);
      }

      // Uninstrumented 20-iter steady-state timing (matching benchmark methodology)
      for (int i = 0; i < 5; ++i) stream.launch(ex4k);
      stream.sync();
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i) stream.launch(ex4k);
      stream.sync();
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count() / 20.0;
      const double flops = 2.0 * T4K * (static_cast<double>(E) * H +
                                        static_cast<double>(K) * 3.0 * I * H);
      const double tflops = (flops / 1e12) / (ms * 1e-3);
      std::printf("  MXFP4 T=4096 %-7s | tile_m=%3u V_max=%3u v_used=%3d (avg_deq=%.2fx max=%u) "
                  "act_rows=%5u/%5u tpc=%zu sram=%.2fM hbm=%.2fM diffs=%zu ovf=%d | %6.2f ms | %5.2f T\n",
                  tag, plan4k.mme_cap, plan4k.mme_num_tiles, v_used,
                  static_cast<double>(v_used) / static_cast<double>(E), max_deq,
                  static_cast<uint32_t>(v_used) * plan4k.mme_cap,
                  plan4k.mme_num_tiles * plan4k.mme_cap,
                  ex4k.num_tpc_ops(),
                  plan4k.sram_workspace_bytes / 1048576.0,
                  plan4k.workspace_bytes / 1048576.0,
                  split_diffs, any_ovf, ms, tflops);
    }

    // 3b-split-guard: Verify split-workspace plan fails fast if remaining SRAM < sram_workspace_bytes
    // and verify BF16 T=1024 split-SRAM with unpruned Phase 3 on 3-way x == residual == out!
    {
      bool threw_oom = false;
      const size_t mk = sram.mark();
      (void)sram.alloc(32ull * 1024 * 1024, 256u);  // Leaves only 16 MiB < 26.64 MiB required!
      try {
        moe_block(stream, cache, sram, plan4k,
                  d_x4k.addr(), d_wr.addr(), AddrRef{},
                  d_w13_mx4.addr(), d_w13_mx4_sc.addr(), d_w2_mx4.addr(), d_w2_mx4_sc.addr(),
                  d_x4k.addr(), d_o4k.addr(), d_ws4k.addr());
      } catch (const std::invalid_argument&) {
        threw_oom = true;
      }
      sram.restore(mk);
      if (threw_oom) {
        std::printf("  [PASS] %-46s (insufficient remaining SRAM rejected cleanly)\n",
                    "3b-guard. Split-SRAM Insufficient Arena Guard");
      } else {
        fail_msg("3b-guard. Split-SRAM Insufficient Arena Guard",
                 "expected std::invalid_argument when SRAM < sram_workspace_bytes");
      }

      MoeConfig c_bf1k{};
      c_bf1k.num_tokens = 1024u; c_bf1k.hidden_dim = H; c_bf1k.inter_dim = I;
      c_bf1k.num_experts = E; c_bf1k.top_k = K;
      c_bf1k.quant_mode = MoeQuantMode::BF16; c_bf1k.exec_mode = MoeExecMode::Auto;
      const auto p_bf1k = MoePlan::plan(c_bf1k);
      auto d_ws_bf1k = dev.alloc_hbm(p_bf1k.workspace_bytes);
      auto d_bf_ip = dev.alloc_hbm(static_cast<size_t>(1024u) * H * 2u);
      dev.copy_h2d(d_bf_ip.addr(), h_x4k.data(), static_cast<size_t>(1024u) * H * 2u);
      moe_block(stream, cache, sram, p_bf1k,
                d_bf_ip.addr(), d_wr.addr(), d_bias.addr(),
                d_w13_bf16.addr(), AddrRef{}, d_w2_bf16.addr(), AddrRef{},
                d_bf_ip.addr(), d_bf_ip.addr(), d_ws_bf1k.addr());
      stream.sync();
      std::vector<uint16_t> ho_bf(static_cast<size_t>(1024u) * H);
      dev.copy_d2h(ho_bf.data(), d_bf_ip.addr(), ho_bf.size() * 2u);
      size_t nf_bf = 0u;
      for (uint16_t u : ho_bf) if (!std::isfinite(bf16_to_f32(u))) ++nf_bf;
      const std::vector<uint32_t> chk_bf = {0u, 17u, 511u, 1023u};
      std::vector<float> got_bf;
      for (uint32_t t : chk_bf)
        for (uint32_t h = 0; h < H; ++h)
          got_bf.push_back(bf16_to_f32(ho_bf[static_cast<size_t>(t) * H + h]));
      std::vector<double> ref_bf;
      moe_block_ref_tokens(c_bf1k, h_x4k, &h_skew_bias, chk_bf, true, ref_bf);
      if (!p_bf1k.uses_split_sram || nf_bf != 0u) {
        fail_msg("3b-bf16. BF16 T=1024 Split-SRAM 3-way x==res==out",
                 "expected uses_split_sram and 0 non-finite outputs");
      } else {
        verify_close_l2("3b-bf16. BF16 T=1024 Split-SRAM 3-way x==res==out",
                        got_bf, ref_bf, 2.0e-2, 4.0e-2);
      }
    }

    // 3b-fp8-ops: Also verify BlockFP8_128 zero-overflow pruning drops 5 TPC ops
    // (7 base incl. moe_chunk_pred_prep + 3*4 chunks + 87 deq = 106 TPC ops) and uses split-SRAM.
    {
      MoeConfig cfg4k_fp8 = cfg4k;
      cfg4k_fp8.quant_mode = MoeQuantMode::BlockFP8_128;
      const auto p4k_fp8 = MoePlan::plan(cfg4k_fp8);
      auto d_ws4k_fp8 = dev.alloc_hbm(p4k_fp8.workspace_bytes);
      stream.begin_capture();
      moe_block(stream, cache, sram, p4k_fp8,
                d_x4k.addr(), d_wr.addr(), AddrRef{},
                d_w13_fp8.addr(), d_w13_sc.addr(), d_w2_fp8.addr(), d_w2_sc.addr(),
                d_x4k.addr(), d_o4k.addr(), d_ws4k_fp8.addr());
      auto ex4k_fp8 = stream.end_capture();
      if (p4k_fp8.mme_zero_overflow && p4k_fp8.uses_split_sram &&
          ex4k_fp8.num_tpc_ops() == 106u &&
          p4k_fp8.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
          p4k_fp8.layout.group_meta_off == 0u && p4k_fp8.layout.pair_map_off == 0u &&
          p4k_fp8.layout.inter_act_off == 0u && p4k_fp8.layout.pair_out_off == 0u &&
          p4k_fp8.layout.x_buf_off == 0u) {
        std::printf("  [PASS] %-46s (tpc_ops=%zu, sram=%.2fM, hbm=%.2fM)\n",
                    "3b-fp8. T=4096 BlockFP8 Split-SRAM Pruned Graph",
                    ex4k_fp8.num_tpc_ops(),
                    p4k_fp8.sram_workspace_bytes / 1048576.0,
                    p4k_fp8.workspace_bytes / 1048576.0);
      } else {
        fail_msg("3b-fp8. T=4096 BlockFP8 Split-SRAM Pruned Graph",
                 "unexpected TPC op count, split flag, or unpruned Phase 3 offset");
      }
    }

    // 3c. D1.1 Hardware QMAN Predication Gate for HybridMme (BF16, BlockFP8_128, MXFP4):
    //   - Single captured GraphExec replayed across 3 dynamic routes via PatchSlot on topk_ids:
    //       (A) Dense uniform (all 128 experts active)
    //       (B) Sparse active (only 8 local experts active -> QMAN skips remaining chunks/sub-groups!)
    //       (C) Empty EP shard (0 tokens hit local shard [64..128) -> QMAN skips ALL Phase 2 MME/deq!)
    //   - Tests BOTH res_mode=0 (zero-out, pre-poisoned with NaN) AND res_mode=1 (in-place residual)!
    {
      std::printf("\n  --- Section 3c: Hardware QMAN Predication Sparse & Empty-EP Gate (T=256, E=128) ---\n");
      constexpr uint32_t TS = 256u;
      std::vector<int32_t> ids_dense(TS * K), ids_sparse(TS * K), ids_empty_ep(TS * K);
      std::vector<float> h_tw(TS * K, 1.0f / static_cast<float>(K));
      for (uint32_t t = 0u; t < TS; ++t) {
        for (uint32_t k = 0u; k < K; ++k) {
          ids_dense[t * K + k]    = static_cast<int32_t>((t * K + k) % E);
          // 8 distinct local experts [0..7] -> exactly 8 active experts (in chunk 0 only!)
          ids_sparse[t * K + k]   = static_cast<int32_t>(k);
          // For EP shard [64..128), routing everything to [0..7] yields 0 local hits (v_used == 0)!
          ids_empty_ep[t * K + k] = static_cast<int32_t>(k);
        }
      }
      auto d_ids_dense = dev.alloc_hbm(ids_dense.size() * 4u);
      auto d_ids_sparse = dev.alloc_hbm(ids_sparse.size() * 4u);
      auto d_ids_empty = dev.alloc_hbm(ids_empty_ep.size() * 4u);
      auto d_tw = dev.alloc_hbm(h_tw.size() * 4u);
      auto d_out_s = dev.alloc_hbm(static_cast<size_t>(TS) * H * 2u);
      dev.copy_h2d(d_ids_dense.addr(), ids_dense.data(), ids_dense.size() * 4u);
      dev.copy_h2d(d_ids_sparse.addr(), ids_sparse.data(), ids_sparse.size() * 4u);
      dev.copy_h2d(d_ids_empty.addr(), ids_empty_ep.data(), ids_empty_ep.size() * 4u);
      dev.copy_h2d(d_tw.addr(), h_tw.data(), h_tw.size() * 4u);

      for (MoeQuantMode qm : {MoeQuantMode::BF16, MoeQuantMode::BlockFP8_128, MoeQuantMode::MXFP4}) {
        const char* qname = (qm == MoeQuantMode::BF16) ? "BF16"
                          : (qm == MoeQuantMode::BlockFP8_128) ? "BlockFP8" : "MXFP4";
        const AddrRef w13_a = (qm == MoeQuantMode::BF16) ? AddrRef(d_w13_bf16.addr())
                            : (qm == MoeQuantMode::BlockFP8_128) ? AddrRef(d_w13_fp8.addr())
                            : AddrRef(d_w13_mx4.addr());
        const AddrRef w13_s = (qm == MoeQuantMode::BF16) ? AddrRef{}
                            : (qm == MoeQuantMode::BlockFP8_128) ? AddrRef(d_w13_sc.addr())
                            : AddrRef(d_w13_mx4_sc.addr());
        const AddrRef w2_a  = (qm == MoeQuantMode::BF16) ? AddrRef(d_w2_bf16.addr())
                            : (qm == MoeQuantMode::BlockFP8_128) ? AddrRef(d_w2_fp8.addr())
                            : AddrRef(d_w2_mx4.addr());
        const AddrRef w2_s  = (qm == MoeQuantMode::BF16) ? AddrRef{}
                            : (qm == MoeQuantMode::BlockFP8_128) ? AddrRef(d_w2_sc.addr())
                            : AddrRef(d_w2_mx4_sc.addr());

        // (1) Full E=128 HybridMme: single captured GraphExec, dense (128 exp) vs sparse (8 exp)
        MoeConfig c_sp{};
        c_sp.num_tokens = TS; c_sp.hidden_dim = H; c_sp.inter_dim = I;
        c_sp.num_experts = E; c_sp.top_k = K;
        c_sp.quant_mode = qm; c_sp.exec_mode = MoeExecMode::HybridMme;
        c_sp.mme_capacity = 32u;  // Forces multi-chunk layout (BF16: 8 chunks; FP8/MX4: 3 chunks)
        const auto p_sp = MoePlan::plan(c_sp);
        std::unique_ptr<Buffer> ws_sp;
        AddrRef ws_sp_addr{};
        if (!p_sp.fits_in_sram) {
          ws_sp = std::make_unique<Buffer>(dev.alloc_hbm(p_sp.workspace_bytes));
          ws_sp_addr = ws_sp->addr();
        }

        stream.begin_capture();
        AddrRef slot_ids = stream.param_addr(0);
        moe_routed_experts(stream, cache, sram, p_sp,
                           d_xA.addr(), slot_ids, d_tw.addr(),
                           w13_a, w13_s, w2_a, w2_s, d_out_s.addr(), ws_sp_addr);
        auto ex_sp = stream.end_capture();

        auto bench_route = [&](uint64_t ids_va) -> double {
          ex_sp.set_addr(slot_ids, ids_va);
          for (int i = 0; i < 4; ++i) stream.launch(ex_sp);
          stream.sync();
          auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < 16; ++i) stream.launch(ex_sp);
          stream.sync();
          return std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - t0).count() / 16.0;
        };

        // Empty-EP check via 128-expert layout with local_begin=64, local_experts=64 (multi-chunk!)
        MoeConfig c_ep = c_sp;
        c_ep.local_begin = 64u;
        c_ep.local_experts = 64u;
        const auto p_ep = MoePlan::plan(c_ep);
        std::unique_ptr<Buffer> ws_ep;
        AddrRef ws_ep_addr{};
        if (!p_ep.fits_in_sram) {
          ws_ep = std::make_unique<Buffer>(dev.alloc_hbm(p_ep.workspace_bytes));
          ws_ep_addr = ws_ep->addr();
        }
        const uint64_t w13_ep_off =
            (qm == MoeQuantMode::BF16) ? (64ull * 2u * I * H * 2u)
          : (qm == MoeQuantMode::BlockFP8_128) ? (64ull * 2u * I * H)
          : (64ull * I * H);
        const uint64_t w13_sc_ep_off =
            (qm == MoeQuantMode::BlockFP8_128) ? (64ull * ((2u * I + 127u) / 128u) * ((H + 127u) / 128u) * 4u)
          : (qm == MoeQuantMode::MXFP4) ? (64ull * 2u * I * (H / 32u))
          : 0ull;
        const uint64_t w2_ep_off =
            (qm == MoeQuantMode::BF16) ? (64ull * H * I * 2u)
          : (qm == MoeQuantMode::BlockFP8_128) ? (64ull * H * I)
          : (64ull * (H / 2u) * I);
        const uint64_t w2_sc_ep_off =
            (qm == MoeQuantMode::BlockFP8_128) ? (64ull * ((H + 127u) / 128u) * ((I + 127u) / 128u) * 4u)
          : (qm == MoeQuantMode::MXFP4) ? (64ull * H * (I / 32u))
          : 0ull;

        // (a) Empty EP shard res_mode=0 (moe_routed_experts): pre-poison out with NaN -> must be exact 0.0!
        dev.memset_u32(d_out_s.addr(), 0x7FC17FC1u, static_cast<size_t>(TS) * H * 2u);
        moe_routed_experts(stream, cache, sram, p_ep,
                           d_xA.addr(), d_ids_empty.addr(), d_tw.addr(),
                           w13_a + static_cast<int64_t>(w13_ep_off),
                           (qm == MoeQuantMode::BF16) ? AddrRef{} : (w13_s + static_cast<int64_t>(w13_sc_ep_off)),
                           w2_a + static_cast<int64_t>(w2_ep_off),
                           (qm == MoeQuantMode::BF16) ? AddrRef{} : (w2_s + static_cast<int64_t>(w2_sc_ep_off)),
                           d_out_s.addr(), ws_ep_addr);
        stream.sync();
        std::vector<uint16_t> ho_ep0(static_cast<size_t>(TS) * H);
        dev.copy_d2h(ho_ep0.data(), d_out_s.addr(), ho_ep0.size() * 2u);
        size_t nonzero_ep0 = 0u;
        for (uint16_t u : ho_ep0) {
          if (bf16_to_f32(u) != 0.0f) ++nonzero_ep0;
        }

        // (b) Empty EP shard res_mode=1 (moe_block in-place residual == out, bias forces all logits into [0..63]!)
        std::vector<float> h_ep0_bias(E, -1000.0f);
        for (uint32_t e = 0u; e < 64u; ++e) h_ep0_bias[e] = 1000.0f;
        auto d_ep0_bias = dev.alloc_hbm(E * 4u);
        dev.copy_h2d(d_ep0_bias.addr(), h_ep0_bias.data(), E * 4u);
        const uint16_t kResPattern = f32_to_bf16(3.25f);
        std::vector<uint16_t> h_res_init(static_cast<size_t>(TS) * H, kResPattern);
        dev.copy_h2d(d_out_s.addr(), h_res_init.data(), h_res_init.size() * 2u);

        stream.begin_capture();
        moe_block(stream, cache, sram, p_ep,
                  d_xA.addr(), d_wr.addr(), d_ep0_bias.addr(),
                  w13_a + static_cast<int64_t>(w13_ep_off),
                  (qm == MoeQuantMode::BF16) ? AddrRef{} : (w13_s + static_cast<int64_t>(w13_sc_ep_off)),
                  w2_a + static_cast<int64_t>(w2_ep_off),
                  (qm == MoeQuantMode::BF16) ? AddrRef{} : (w2_s + static_cast<int64_t>(w2_sc_ep_off)),
                  d_out_s.addr(), d_out_s.addr(), ws_ep_addr);
        auto ex_ep_empty = stream.end_capture();
        stream.launch(ex_ep_empty);
        stream.sync();
        std::vector<uint16_t> ho_ep1(static_cast<size_t>(TS) * H);
        dev.copy_d2h(ho_ep1.data(), d_out_s.addr(), ho_ep1.size() * 2u);
        size_t diff_ep1 = 0u;
        for (uint16_t u : ho_ep1) {
          if (u != kResPattern) ++diff_ep1;
        }
        // Time empty-EP in-place replay (all Phase 2 + scatter_final hardware-skipped!)
        for (int i = 0; i < 4; ++i) stream.launch(ex_ep_empty);
        stream.sync();
        auto te0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 16; ++i) stream.launch(ex_ep_empty);
        stream.sync();
        const double us_ep_empty = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - te0).count() / 16.0;

        // Time dense (128 exp) vs sparse (8 exp, chunk 0 only) in the SAME GraphExec + verify sparse parity!
        const double us_dense = bench_route(d_ids_dense.addr());
        // Verify sparse output against VpuStreaming on the exact same sparse topk_ids!
        dev.memset_u32(d_out_s.addr(), 0x7FC17FC1u, static_cast<size_t>(TS) * H * 2u);
        const double us_sparse = bench_route(d_ids_sparse.addr());
        std::vector<uint16_t> ho_sp(static_cast<size_t>(TS) * H);
        dev.copy_d2h(ho_sp.data(), d_out_s.addr(), ho_sp.size() * 2u);

        MoeConfig c_vpu_ref = c_sp;
        c_vpu_ref.exec_mode = MoeExecMode::VpuStreaming;
        const auto p_vpu_ref = MoePlan::plan(c_vpu_ref);
        auto d_out_ref = dev.alloc_hbm(static_cast<size_t>(TS) * H * 2u);
        moe_routed_experts(stream, cache, sram, p_vpu_ref,
                           d_xA.addr(), d_ids_sparse.addr(), d_tw.addr(),
                           w13_a, w13_s, w2_a, w2_s, d_out_ref.addr());
        stream.sync();
        std::vector<uint16_t> ho_ref(static_cast<size_t>(TS) * H);
        dev.copy_d2h(ho_ref.data(), d_out_ref.addr(), ho_ref.size() * 2u);
        size_t non_fin_sp = 0u;
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < ho_sp.size(); ++i) {
          const float g = bf16_to_f32(ho_sp[i]);
          const float r = bf16_to_f32(ho_ref[i]);
          if (!std::isfinite(g)) ++non_fin_sp;
          const double d = static_cast<double>(g) - static_cast<double>(r);
          diff2 += d * d;
          ref2 += static_cast<double>(r) * static_cast<double>(r);
        }
        const double l2_sp = std::sqrt(diff2 / std::max(1e-12, ref2));
        const double l2_tol = (qm == MoeQuantMode::BF16) ? 1.0e-2 : 7.0e-2;

        // Check empty-EP speedup (all Phase 2 hardware-skipped) & sparse parity!
        const double empty_speedup = us_dense / std::max(1.0, us_ep_empty);
        const double sparse_speedup = us_dense / std::max(1.0, us_sparse);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "3c. %s HybridMme QMAN Pred (Dense/Sparse/Empty)", qname);
        if (nonzero_ep0 != 0u || diff_ep1 != 0u || non_fin_sp != 0u || l2_sp > l2_tol ||
            empty_speedup < 4.0) {
          char msg[224];
          std::snprintf(msg, sizeof(msg),
                        "nonzero_ep0=%zu diff_ep1=%zu non_fin_sp=%zu l2=%.3e dense=%.1fus sparse=%.1fus empty=%.1fus (%.2fx)",
                        nonzero_ep0, diff_ep1, non_fin_sp, l2_sp, us_dense, us_sparse, us_ep_empty, empty_speedup);
          fail_msg(lbl, msg);
        } else {
          std::printf("  [PASS] %-46s (dense=%.1fus sparse=%.1fus [%.2fx, l2=%.3e] emptyEP=%.1fus [%.2fx], ep0=0, ep1_diff=0)\n",
                      lbl, us_dense, us_sparse, sparse_speedup, l2_sp, us_ep_empty, empty_speedup);
        }
      }
    }
  }
}

void run_section4a_mxfp4_spec_audit(Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 4a: OCP MXFP4 Bit-Exact Spec Audit (16 Codes, Nibbles, 32-K, u==0, Tails) ---\n");
  auto sram = dev.sram_arena();

  auto run_exact_mxfp4_check = [&](const char* label, uint32_t T, uint32_t H, uint32_t I,
                                   uint32_t E, uint32_t K, MoeExecMode em, DType out_dt,
                                   const std::vector<uint16_t>& hx,
                                   const std::vector<int32_t>& hids,
                                   const std::vector<float>& hws,
                                   const std::vector<uint8_t>& hw13,
                                   const std::vector<uint8_t>& hsc13,
                                   const std::vector<uint8_t>& hw2,
                                   const std::vector<uint8_t>& hsc2,
                                   double atol, double rtol) {
    MoeConfig cfg{};
    cfg.num_tokens = T; cfg.hidden_dim = H; cfg.inter_dim = I;
    cfg.num_experts = E; cfg.top_k = K;
    cfg.quant_mode = MoeQuantMode::MXFP4;
    cfg.exec_mode = em;
    cfg.out_dtype = out_dt;
    cfg.act_mode = MoeActMode::SiLU;
    const auto plan = MoePlan::plan(cfg);

    auto dx   = dev.alloc_hbm(hx.size() * 2u);
    auto did  = dev.alloc_hbm(hids.size() * 4u);
    auto dw   = dev.alloc_hbm(hws.size() * 4u);
    auto dw13 = dev.alloc_hbm(hw13.size());
    auto ds13 = dev.alloc_hbm(hsc13.size());
    auto dw2  = dev.alloc_hbm(hw2.size());
    auto ds2  = dev.alloc_hbm(hsc2.size());
    const size_t out_elem_sz = (out_dt == DType::FP32) ? 4u : 2u;
    auto dout = dev.alloc_hbm(static_cast<size_t>(T) * H * out_elem_sz);

    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
    dev.copy_h2d(did.addr(), hids.data(), hids.size() * 4u);
    dev.copy_h2d(dw.addr(), hws.data(), hws.size() * 4u);
    dev.copy_h2d(dw13.addr(), hw13.data(), hw13.size());
    dev.copy_h2d(ds13.addr(), hsc13.data(), hsc13.size());
    dev.copy_h2d(dw2.addr(), hw2.data(), hw2.size());
    dev.copy_h2d(ds2.addr(), hsc2.data(), hsc2.size());
    dev.memset_u32(dout.addr(), out_dt == DType::FP32 ? 0x7FC00000u : 0x7FC07FC0u,
                   static_cast<size_t>(T) * H * out_elem_sz);

    moe_routed_experts(stream, cache, sram, plan,
                       dx.addr(), did.addr(), dw.addr(),
                       dw13.addr(), ds13.addr(), dw2.addr(), ds2.addr(),
                       dout.addr());
    stream.sync();

    std::vector<float> got(static_cast<size_t>(T) * H);
    if (out_dt == DType::FP32) {
      dev.copy_d2h(got.data(), dout.addr(), got.size() * 4u);
    } else {
      std::vector<uint16_t> raw(got.size());
      dev.copy_d2h(raw.data(), dout.addr(), raw.size() * 2u);
      for (size_t i = 0; i < raw.size(); ++i) got[i] = bf16_to_f32(raw[i]);
    }

    const uint32_t N13 = 2u * I;
    std::vector<double> ref(static_cast<size_t>(T) * H, 0.0);
    std::vector<double> gate(I), up(I), act(I);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t sl = 0; sl < K; ++sl) {
        const uint32_t eid = static_cast<uint32_t>(hids[t * K + sl]);
        const double rw = static_cast<double>(hws[t * K + sl]);
        std::fill(gate.begin(), gate.end(), 0.0);
        std::fill(up.begin(), up.end(), 0.0);
        for (uint32_t h = 0; h < H; ++h) {
          const double xv = static_cast<double>(bf16_to_f32(hx[t * H + h]));
          const uint8_t* wr = hw13.data() + (static_cast<size_t>(eid) * H + h) * (N13 / 2u);
          const uint8_t* sr = hsc13.data() + (static_cast<size_t>(eid) * (H / 32u) + (h >> 5)) * N13;
          for (uint32_t i = 0; i < I; ++i) {
            const uint8_t gc = (wr[i >> 1] >> ((i & 1u) ? 4u : 0u)) & 0xFu;
            const uint32_t ui = I + i;
            const uint8_t uc = (wr[ui >> 1] >> ((ui & 1u) ? 4u : 0u)) & 0xFu;
            gate[i] += xv * kE2M1Lut[gc] * e8m0_to_f64(sr[i]);
            up[i]   += xv * kE2M1Lut[uc] * e8m0_to_f64(sr[ui]);
          }
        }
        for (uint32_t i = 0; i < I; ++i) act[i] = act_ref_f64(gate[i], up[i], MoeActMode::SiLU, 0.0) * rw;
        for (uint32_t i = 0; i < I; ++i) {
          const uint8_t* wr = hw2.data() + (static_cast<size_t>(eid) * I + i) * (H / 2u);
          const uint8_t* sr = hsc2.data() + (static_cast<size_t>(eid) * (I / 32u) + (i >> 5)) * H;
          for (uint32_t h = 0; h < H; ++h) {
            const uint8_t wc = (wr[h >> 1] >> ((h & 1u) ? 4u : 0u)) & 0xFu;
            ref[t * H + h] += act[i] * kE2M1Lut[wc] * e8m0_to_f64(sr[h]);
          }
        }
      }
    }
    if (atol < 0.0) {
      verify_close_l2(label, got, ref, rtol, -atol);
    } else {
      verify_close(label, got, ref, atol, rtol);
    }
  };

  // 4a-1: Exhaustive all 16 E2M1 codes x low/high nibbles x 32-K group boundary across
  //       VPU cnt=1 (T=1), cnt=2 (T=2), cnt=4 (T=4) AND HybridMme (out=FP32)!
  //       Uses exact FP8-representable inputs (multiples of 0.125 in [-0.75, +0.75] with max=0.75)
  //       so ANY broken nibble/code/lane-swap/scale bug fails tight tolerance immediately!
  {
    constexpr uint32_t H = 64u, I = 256u, N13 = 512u, E = 2u, K = 1u;
    std::vector<uint8_t> hw13(static_cast<size_t>(E) * H * (N13 / 2u), 0u);
    std::vector<uint8_t> hsc13(static_cast<size_t>(E) * (H / 32u) * N13, 127u);
    std::vector<uint8_t> hw2(static_cast<size_t>(E) * I * (H / 2u), 0u);
    std::vector<uint8_t> hsc2(static_cast<size_t>(E) * (I / 32u) * H, 127u);

    // Every single (lo_code, hi_code) pair in 0..15 x 0..15 appears explicitly across N/2 cols!
    for (uint32_t e = 0; e < E; ++e) {
      for (uint32_t h = 0; h < H; ++h) {
        uint8_t* r13 = hw13.data() + (static_cast<size_t>(e) * H + h) * (N13 / 2u);
        for (uint32_t c = 0; c < N13 / 2u; ++c) {
          const uint8_t lo = static_cast<uint8_t>((c + h + e * 3u) & 15u);
          const uint8_t hi = static_cast<uint8_t>(((c >> 4) + h * 5u + 7u + e) & 15u);
          r13[c] = static_cast<uint8_t>(lo | (hi << 4));
        }
      }
      for (uint32_t kg = 0; kg < H / 32u; ++kg) {
        uint8_t* s13 = hsc13.data() + (static_cast<size_t>(e) * (H / 32u) + kg) * N13;
        for (uint32_t n = 0; n < N13; ++n) {
          s13[n] = static_cast<uint8_t>((kg == 0u ? 122u : 120u) + ((n + e) & 3u));
        }
      }
      for (uint32_t i = 0; i < I; ++i) {
        uint8_t* r2 = hw2.data() + (static_cast<size_t>(e) * I + i) * (H / 2u);
        for (uint32_t c = 0; c < H / 2u; ++c) {
          const uint8_t lo = static_cast<uint8_t>((c + i * 3u + 1u) & 15u);
          const uint8_t hi = static_cast<uint8_t>((c * 7u + i + 5u) & 15u);
          r2[c] = static_cast<uint8_t>(lo | (hi << 4));
        }
      }
      for (uint32_t kg = 0; kg < I / 32u; ++kg) {
        uint8_t* s2 = hsc2.data() + (static_cast<size_t>(e) * (I / 32u) + kg) * H;
        for (uint32_t h = 0; h < H; ++h) {
          s2[h] = static_cast<uint8_t>(119u + ((h + kg + e) & 3u));
        }
      }
    }

    auto make_fp8_clean_x = [](uint32_t T, uint32_t H, uint64_t seed) {
      XorShift64 rng(seed);
      std::vector<uint16_t> hx(T * H);
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
          const int q = static_cast<int>(rng.next() % 13u) - 6;  // -0.75 .. +0.75 in steps of 0.125
          hx[t * H + h] = f32_to_bf16(static_cast<float>(q) * 0.125f);
        }
        hx[t * H + 0] = f32_to_bf16(0.75f);  // exact row max -> scale = 0.75 / 240 = 1/320
      }
      return hx;
    };

    for (uint32_t T : {1u, 2u, 4u}) {
      auto hx = make_fp8_clean_x(T, H, 0x16c0de00ull + T);
      std::vector<int32_t> hids(T * K, 0);
      std::vector<float> hws(T * K, 1.0f);
      char lbl[80];
      std::snprintf(lbl, sizeof(lbl), "4a-1. All 16 E2M1 + Nibble + 32K VPU T=%u", T);
      run_exact_mxfp4_check(lbl, T, H, I, E, K, MoeExecMode::VpuStreaming, DType::FP32,
                            hx, hids, hws, hw13, hsc13, hw2, hsc2, -0.10, 4.5e-2);
    }
    {
      constexpr uint32_t T = 8u;
      auto hx = make_fp8_clean_x(T, H, 0x16c0de88ull);
      std::vector<int32_t> hids(T * K);
      for (uint32_t t = 0; t < T; ++t) hids[t] = static_cast<int32_t>(t & 1u);
      std::vector<float> hws(T * K, 1.0f);
      run_exact_mxfp4_check("4a-1. All 16 E2M1 + Nibble + 32K HybridMme", T, H, I, E, K,
                            MoeExecMode::HybridMme, DType::FP32,
                            hx, hids, hws, hw13, hsc13, hw2, hsc2, -0.22, 4.5e-2);
    }
  }

  // 4a-2: FULL OCP E8M0 u==0 (2^-127) DAZ & overflow immunity audit across ALL 16 E2M1 codes
  //       (including {+-0.5, +-1.0, +-1.5}!) on EVERY path: VPU T=1, T=2, T=4 AND HybridMme!
  //       x = 2^+122, w13 scale u == 0 (2^-127) -> effective w*x = e2m1 * 2^-5!
  //       Previously BF16 DAZ flushed {+-0.5, +-1.0, +-1.5} to 0 on VPU T=4 & HybridMme;
  //       zero-BF16 FP8_143 + DAZ-immune split E8M0 scaling makes ALL 16 codes exact everywhere!
  {
    constexpr uint32_t H = 32u, I = 256u, N13 = 512u, E = 1u, K = 1u;
    std::vector<uint8_t> hw13(H * (N13 / 2u), 0u);
    std::vector<uint8_t> hsc13((H / 32u) * N13, 0u);  // ALL E8M0 u == 0 (2^-127)!
    std::vector<uint8_t> hw2(I * (H / 2u), 0u);
    std::vector<uint8_t> hsc2((I / 32u) * H, 127u);   // 2^0 = 1.0

    auto set_nib = [](std::vector<uint8_t>& buf, uint32_t row, uint32_t col,
                      uint32_t N, uint8_t code) {
      const size_t idx = static_cast<size_t>(row) * (N / 2u) + (col >> 1);
      if (col & 1u) buf[idx] = static_cast<uint8_t>((buf[idx] & 0x0Fu) | ((code & 0xFu) << 4));
      else          buf[idx] = static_cast<uint8_t>((buf[idx] & 0xF0u) | (code & 0xFu));
    };

    // Put codes {+-2,+-3,+-4,+-6} in i=0..31 -> h=0..15 AND {+-0.5,+-1.0,+-1.5} in i=32..63 -> h=16..31!
    for (uint32_t i = 0; i < 64u; ++i) {
      const uint8_t g_code = (i < 32u)
          ? static_cast<uint8_t>(((i & 4u) ? 8u : 0u) | (4u + (i & 3u)))
          : static_cast<uint8_t>(((i & 4u) ? 8u : 0u) | (1u + (i % 3u)));
      const uint8_t u_code = 7u;  // +6.0
      set_nib(hw13, 0u, i, N13, g_code);
      set_nib(hw13, 0u, I + i, N13, u_code);
    }
    for (uint32_t j = 0; j < 16u; ++j) {
      set_nib(hw2, j, j, H, 6u);
      set_nib(hw2, 32u + j, 16u + j, H, 6u);
    }

    for (uint32_t T : {1u, 2u, 4u}) {
      std::vector<uint16_t> hx(T * H, f32_to_bf16(0.0f));
      for (uint32_t t = 0; t < T; ++t) hx[t * H + 0] = f32_to_bf16(std::ldexp(1.0f, 122));
      std::vector<int32_t> hids(T, 0);
      std::vector<float> hws(T, 1.0f);
      char lbl[80];
      std::snprintf(lbl, sizeof(lbl), "4a-2. E8M0 u==0 (ALL 16 codes) VPU T=%u", T);
      run_exact_mxfp4_check(lbl, T, H, I, E, K, MoeExecMode::VpuStreaming, DType::FP32,
                            hx, hids, hws, hw13, hsc13, hw2, hsc2, 1.5e-2, 4.0e-2);
    }
    {
      constexpr uint32_t T = 4u;
      std::vector<uint16_t> hx(T * H, f32_to_bf16(0.0f));
      for (uint32_t t = 0; t < T; ++t) hx[t * H + 0] = f32_to_bf16(std::ldexp(1.0f, 122));
      std::vector<int32_t> hids(T, 0);
      std::vector<float> hws(T, 1.0f);
      run_exact_mxfp4_check("4a-2. E8M0 u==0 (ALL 16 codes) HybridMme", T, H, I, E, K,
                            MoeExecMode::HybridMme, DType::FP32,
                            hx, hids, hws, hw13, hsc13, hw2, hsc2, 1.5e-2, 4.0e-2);
    }

    // 4a-2b: Wide-spread column scale audit (Delta_s = 14 within the SAME column: kg0=126, kg1=112!)
    //        Tests branchless underflow guard (no uint8 wrap-around) + exact high-scale retention!
    {
      constexpr uint32_t Hw = 64u, Iw = 256u, N13w = 512u, Ew = 1u, Kw = 1u, Tw = 4u;
      std::vector<uint8_t> w13w(Hw * (N13w / 2u), 0x77u);  // +6.0 everywhere
      std::vector<uint8_t> s13w((Hw / 32u) * N13w, 120u);
      for (uint32_t n = 0; n < N13w; ++n) {
        s13w[0u * N13w + n] = 122u;  // kg=0: smax=122 -> col_exp=117, delta=+5
        s13w[1u * N13w + n] = 108u;  // kg=1: delta=-9 (extreme underflow -> must cleanly flush, NOT wrap!)
      }
      std::vector<uint8_t> w2w(Iw * (Hw / 2u), 0x22u);  // +1.0 everywhere
      std::vector<uint8_t> s2w((Iw / 32u) * Hw, 120u);
      std::vector<uint16_t> hxw(Tw * Hw, f32_to_bf16(0.25f));
      std::vector<int32_t> hidsw(Tw, 0);
      std::vector<float> hwsw(Tw, 1.0f);
      run_exact_mxfp4_check("4a-2b. Wide E8M0 Delta_s=14 HybridMme", Tw, Hw, Iw, Ew, Kw,
                            MoeExecMode::HybridMme, DType::FP32,
                            hxw, hidsw, hwsw, w13w, s13w, w2w, s2w, 2.5e-2, 2.5e-2);
    }
  }

  // 4a-3: Non-256-aligned 32-multiple tail audit (H=448, I=672, E=4, K=2, T=8)
  //       Hits ALL partial tails simultaneously: 2*I%256=64 (<128), I%256=160 (>128), H%256=192 (>128)!
  {
    constexpr uint32_t T = 8u, H = 448u, I = 672u, N13 = 2u * I, E = 4u, K = 2u;
    XorShift64 rng(0x7a11448672ull);
    std::vector<uint16_t> hx(T * H);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(rng.uniform(0.7f));
    std::vector<int32_t> hids(T * K);
    std::vector<float> hws(T * K);
    for (uint32_t t = 0; t < T; ++t) {
      hids[t * K + 0] = static_cast<int32_t>(t % E);
      hids[t * K + 1] = static_cast<int32_t>((t + 1u) % E);
      hws[t * K + 0] = 0.6f;
      hws[t * K + 1] = 0.4f;
    }
    std::vector<uint8_t> hw13(static_cast<size_t>(E) * H * (N13 / 2u));
    std::vector<uint8_t> hsc13(static_cast<size_t>(E) * (H / 32u) * N13);
    std::vector<uint8_t> hw2(static_cast<size_t>(E) * I * (H / 2u));
    std::vector<uint8_t> hsc2(static_cast<size_t>(E) * (I / 32u) * H);
    for (uint8_t& b : hw13) b = static_cast<uint8_t>(rng.next() & 0xFFu);
    for (uint8_t& b : hw2)  b = static_cast<uint8_t>(rng.next() & 0xFFu);
    for (uint8_t& s : hsc13) s = static_cast<uint8_t>(121u + (rng.next() % 3u));
    for (uint8_t& s : hsc2)  s = static_cast<uint8_t>(121u + (rng.next() % 3u));

    run_exact_mxfp4_check("4a-3. Non-256 Tail (H=448 I=672) VPU", T, H, I, E, K,
                          MoeExecMode::VpuStreaming, DType::BF16,
                          hx, hids, hws, hw13, hsc13, hw2, hsc2, -0.35, 6.0e-2);
    run_exact_mxfp4_check("4a-3. Non-256 Tail (H=448 I=672) HybridMme", T, H, I, E, K,
                          MoeExecMode::HybridMme, DType::BF16,
                          hx, hids, hws, hw13, hsc13, hw2, hsc2, -0.35, 6.0e-2);
  }

  // 4a-2c: MXFP4 IEEE-143 Subnormal Preservation Regression (both 4D & 3D + x_large == 0!).
  //        Verifies bit-exact RHNE subnormals {0x06, 0x03, 0x02, 0x01, 0x00} & negative counterparts
  //        for smax=127 (col_exp=122, col_scale=2^-5) at s={113,112,111,110,109} on BOTH 4D & 3D
  //        dequantizers, AND end-to-end public moe_routed_experts() with x_large == 0!
  {
    const TpcKernel& k_deq = cache.load_aot("moe/moe_dequant_mxfp4_to_fp8");
    const uint8_t test_s[5]      = {113u, 112u, 111u, 110u, 109u};
    const uint8_t exp_pos_f8[5]  = {0x06u, 0x03u, 0x02u, 0x01u, 0x00u};
    const uint8_t exp_neg_f8[5]  = {0x86u, 0x83u, 0x82u, 0x81u, 0x00u};
    for (uint32_t N : {256u, 512u}) {
      constexpr uint32_t K = 64u, E = 1u;
      std::vector<uint8_t> hw(K * (N / 2u), 0u);
      // Even cols = code 7 (+6.0), odd cols = code 15 (-6.0) -> byte 0xF7
      std::fill(hw.begin(), hw.end(), static_cast<uint8_t>(0xF7u));
      std::vector<uint8_t> hsc((K / 32u) * N, 127u);
      for (uint32_t n = 0; n < N; ++n) {
        hsc[0u * N + n] = 127u;                          // kg=0 -> smax=127, col_exp=122
        hsc[1u * N + n] = test_s[(n >> 1) % 5u];         // kg=1 -> subnormal depths 9..13
      }
      const int32_t tile_map[1] = {0};

      auto dw = dev.alloc_hbm(hw.size());
      auto ds = dev.alloc_hbm(hsc.size());
      auto dt = dev.alloc_hbm(sizeof(tile_map));
      auto do_fp8 = dev.alloc_hbm(static_cast<size_t>(K) * N);
      auto do_cs = dev.alloc_hbm(static_cast<size_t>(N) * 4u);
      dev.copy_h2d(dw.addr(), hw.data(), hw.size());
      dev.copy_h2d(ds.addr(), hsc.data(), hsc.size());
      dev.copy_h2d(dt.addr(), tile_map, sizeof(tile_map));
      dev.memset_u32(do_fp8.addr(), 0x7F7F7F7Fu, static_cast<size_t>(K) * N);
      dev.memset_u32(do_cs.addr(), 0x7FC00000u, static_cast<size_t>(N) * 4u);

      const bool use_4d = (N > 256u) && ((N % 256u) == 0u);
      TensorDesc w_desc = use_4d
          ? TensorDesc::read(dw.addr(), DType::UINT8, {128u, N / 256u, K, E})
          : TensorDesc::read(dw.addr(), DType::UINT8, {N / 2u, K, E});
      TpcLaunchParams lp{};
      lp.grid = {24u, 1u, 1u, 1u, 1u};
      lp.box  = {1u,  1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(0u), SrfArg(1u), SrfArg(0u)};  // standalone: use_tile_flags=0 -> exact path
      stream.tpc(k_deq,
                 {w_desc,
                  TensorDesc::read(ds.addr(), DType::UINT8, {N, K / 32u, E}),
                  TensorDesc::read(dt.addr(), DType::INT32, {E}),
                  TensorDesc::read(dt.addr(), DType::INT32, {1u, E}),
                  TensorDesc::read(ds.addr(), DType::UINT8, {1u, E}),
                  TensorDesc::write(do_fp8.addr(), DType::FP8_143, {N, K, 1u}),
                  TensorDesc::write(do_cs.addr(), DType::FP32, {N, 1u})},
                 lp);
      stream.sync();

      std::vector<uint8_t> got_fp8(static_cast<size_t>(K) * N);
      std::vector<float> got_cs(N);
      dev.copy_d2h(got_fp8.data(), do_fp8.addr(), got_fp8.size());
      dev.copy_d2h(got_cs.data(), do_cs.addr(), got_cs.size() * 4u);

      size_t bad = 0;
      for (uint32_t n = 0; n < N; ++n) {
        if (got_cs[n] != 0.03125f) ++bad;
        const uint8_t exp0 = (n & 1u) ? 0xF4u : 0x74u;  // +-6.0 * 2^5 = +-192.0
        const uint8_t exp1 = (n & 1u) ? exp_neg_f8[(n >> 1) % 5u] : exp_pos_f8[(n >> 1) % 5u];
        if (got_fp8[0u * N + n] != exp0) ++bad;
        if (got_fp8[32u * N + n] != exp1) ++bad;
      }
      char lbl[80];
      std::snprintf(lbl, sizeof(lbl), "4a-2c. MXFP4 Subnormal Bytes %s (N=%u)",
                    use_4d ? "4D" : "3D", N);
      if (bad == 0) {
        std::printf("  [PASS] %-46s (bit-exact 0x06/0x03/0x02/0x01/0x00 + neg)\n", lbl);
      } else {
        fail_msg(lbl, "subnormal byte or col_scale mismatch");
      }
    }

    // Multi-tile fast<->slow pre-scan + dequant coherence check (52 alternating tiles across 24
    // cores, pre-filled with 0x00000000 so stale zeros CANNOT accidentally trigger slow path!).
    // Verifies moe_mxfp4_scan_scales sets flags == 0 on fast tiles, flags == 1 on last-lane
    // subnormal (col 511 s=113 -> 0x86) & last-lane NaN (col 255 s=255 -> 0x7F)!
    {
      const TpcKernel& k_scan = cache.load_aot("moe/moe_mxfp4_scan_scales");
      constexpr uint32_t N = 512u, K = 64u, E = 26u, FSTR = 64u;
      std::vector<uint8_t> hw(static_cast<size_t>(E) * K * (N / 2u), 0xF7u);  // even +6, odd -6
      std::vector<uint8_t> hsc(static_cast<size_t>(E) * (K / 32u) * N, 127u);
      std::vector<int32_t> tmap(E);
      for (uint32_t e = 0; e < E; ++e) {
        tmap[e] = static_cast<int32_t>(e);
        uint8_t* s1 = hsc.data() + (static_cast<size_t>(e) * 2u + 1u) * N;
        if ((e & 1u) == 0u) {
          // nb=0 all fast (127), nb=1 slow ONLY at very last lane col 511 (s=113 -> 0x86)
          s1[511u] = 113u;
        } else {
          // nb=0 slow ONLY at very last lane col 255 (s=255 -> 0x7F), nb=1 all fast (122)
          s1[255u] = 255u;
          for (uint32_t n = 256u; n < N; ++n) s1[n] = 122u;
        }
      }
      auto dw = dev.alloc_hbm(hw.size());
      auto ds = dev.alloc_hbm(hsc.size());
      auto dt = dev.alloc_hbm(tmap.size() * 4u);
      auto dflags = dev.alloc_hbm(static_cast<size_t>(E) * FSTR * 4u);
      auto dflags2 = dev.alloc_hbm(static_cast<size_t>(E) * FSTR * 4u);
      auto dce = dev.alloc_hbm(static_cast<size_t>(E) * N);
      auto dce2 = dev.alloc_hbm(static_cast<size_t>(E) * N);
      auto do_fp8 = dev.alloc_hbm(static_cast<size_t>(E) * K * N);
      auto do_cs = dev.alloc_hbm(static_cast<size_t>(E) * N * 4u);
      dev.copy_h2d(dw.addr(), hw.data(), hw.size());
      dev.copy_h2d(ds.addr(), hsc.data(), hsc.size());
      dev.copy_h2d(dt.addr(), tmap.data(), tmap.size() * 4u);
      dev.memset_u32(dflags.addr(), 0xFFFFFFFFu, static_cast<size_t>(E) * FSTR * 4u);
      dev.memset_u32(dce.addr(), 0x00000000u, static_cast<size_t>(E) * N);
      dev.memset_u32(do_fp8.addr(), 0x00000000u, static_cast<size_t>(E) * K * N);

      {
        TpcLaunchParams lps{};
        lps.grid = {E, 1u, 1u, 1u, 1u};
        lps.box  = {(E + 23u) / 24u, 1u, 1u, 1u, 1u};
        stream.tpc(k_scan,
                   {TensorDesc::read(ds.addr(), DType::UINT8, {N, K / 32u, E}),
                    TensorDesc::read(ds.addr(), DType::UINT8, {N, K / 32u, E}),
                    TensorDesc::write(dflags.addr(), DType::INT32, {FSTR, E}),
                    TensorDesc::write(dflags2.addr(), DType::INT32, {FSTR, E}),
                    TensorDesc::write(dce.addr(), DType::UINT8, {N, E}),
                    TensorDesc::write(dce2.addr(), DType::UINT8, {N, E})},
                   lps);
      }
      {
        TpcLaunchParams lp{};
        lp.grid = {24u, 1u, 1u, 1u, 1u};
        lp.box  = {1u,  1u, 1u, 1u, 1u};
        lp.srfs = {SrfArg(0u), SrfArg(E), SrfArg(1u)};  // use_tile_flags = 1!
        stream.tpc(k_deq,
                   {TensorDesc::read(dw.addr(), DType::UINT8, {128u, N / 256u, K, E}),
                    TensorDesc::read(ds.addr(), DType::UINT8, {N, K / 32u, E}),
                    TensorDesc::read(dt.addr(), DType::INT32, {E}),
                    TensorDesc::read(dflags.addr(), DType::INT32, {FSTR, E}),
                    TensorDesc::read(dce.addr(), DType::UINT8, {N, E}),
                    TensorDesc::write(do_fp8.addr(), DType::FP8_143, {N, K, E}),
                    TensorDesc::write(do_cs.addr(), DType::FP32, {N, E})},
                   lp);
      }
      stream.sync();

      std::vector<int32_t> got_flags(static_cast<size_t>(E) * FSTR);
      std::vector<uint8_t> got_fp8(static_cast<size_t>(E) * K * N);
      dev.copy_d2h(got_flags.data(), dflags.addr(), got_flags.size() * 4u);
      dev.copy_d2h(got_fp8.data(), do_fp8.addr(), got_fp8.size());
      size_t bad = 0;
      for (uint32_t e = 0; e < E; ++e) {
        const int32_t f0 = got_flags[static_cast<size_t>(e) * FSTR + 0u];
        const int32_t f1 = got_flags[static_cast<size_t>(e) * FSTR + 1u];
        const uint8_t* r1 = got_fp8.data() + (static_cast<size_t>(e) * K + 32u) * N;
        if ((e & 1u) == 0u) {
          // nb=0 all s=127 (span 0 -> Tier 0 flag=2), nb=1 has s=113 subnormal (Tier 2 flag=1)
          if (f0 != 2 || f1 != 1) ++bad;
          if (r1[0u] != 0x74u || r1[255u] != 0xF4u || r1[510u] != 0x74u || r1[511u] != 0x86u) ++bad;
        } else {
          // nb=0 has s=255 NaN (Tier 2 flag=1), nb=1 has s={127,122} (span 5 -> Tier 1 flag=0)
          if (f0 != 1 || f1 != 0) ++bad;
          if (r1[0u] != 0x74u || r1[255u] != 0x7Fu || r1[256u] != 0x4Cu || r1[511u] != 0xCCu) ++bad;
        }
      }
      if (bad == 0) {
        std::printf("  [PASS] %-46s (52 tiles: exact flags 2/0/1 & 0x86/0x7F bytes)\n",
                    "4a-2c. MXFP4 Scan+Deq 3-Tier (52 tiles)");
      } else {
        fail_msg("4a-2c. MXFP4 Scan+Deq 3-Tier (52 tiles)", "scan flags or dequant byte mismatch");
      }
    }

    // End-to-end public moe_routed_experts() with x_large == 0 so ONLY subnormal kg=1 contributes!
    for (uint32_t I_sub : {64u, 256u}) {  // I=64 -> N13=128 (3D), I=256 -> N13=512 (4D)
      constexpr uint32_t T = 4u, H = 64u, E = 1u, K = 1u;
      const uint32_t N13 = 2u * I_sub;
      std::vector<uint8_t> w13(H * (N13 / 2u), 0x77u);  // +6.0 everywhere
      std::vector<uint8_t> s13((H / 32u) * N13, 127u);
      for (uint32_t n = 0; n < N13; ++n) {
        s13[0u * N13 + n] = 127u;                                    // kg=0: smax=127 (x==0!)
        s13[1u * N13 + n] = ((n % I_sub) < (I_sub / 2u)) ? 113u : 111u;  // 0x06 & 0x02 subnormals!
      }
      std::vector<uint8_t> w2(I_sub * (H / 2u), 0x22u);  // +1.0 everywhere
      std::vector<uint8_t> s2((I_sub / 32u) * H, 127u);
      std::vector<uint16_t> hx(T * H, f32_to_bf16(0.0f));
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 32u; h < 64u; ++h) hx[t * H + h] = f32_to_bf16(64.0f);  // ONLY kg=1 active!
      }
      std::vector<int32_t> hids(T, 0);
      std::vector<float> hws(T, 1.0f);
      char lbl[80];
      std::snprintf(lbl, sizeof(lbl), "4a-2c. MXFP4 Subnormal x_large=0 %s",
                    (N13 > 256u) ? "4D" : "3D");
      run_exact_mxfp4_check(lbl, T, H, I_sub, E, K, MoeExecMode::HybridMme, DType::FP32,
                            hx, hids, hws, w13, s13, w2, s2, 5.0e-2, 5.0e-2);
    }
  }

  // 4a-4: BlockFP8_128 Extreme Scale Regression (w2_scale = 2^127 & 2^126, finite output ~3e36..6e37)
  //       (a) Tests w2_scale = 2^127 (kb=0) + 2^126 (kb=1) on BOTH VpuStreaming & HybridMme:
  //           guards against 2*smax overflow (+Inf) AND inv = rcp(2^127) = 2^-127 VPU DAZ flush!
  //       (b) Tests act_scale = 4.27 > 2.0 alongside w2_scale = 2^127 on HybridMme:
  //           guards against w * col_scale overflow via split-exponent scaling!
  {
    constexpr uint32_t T = 4u, H = 128u, I = 256u, N13 = 2u * I, E = 1u, K = 1u;
    const uint32_t nb13 = (N13 + 127u) / 128u, kb13 = (H + 127u) / 128u;
    const uint32_t nb2  = (H + 127u) / 128u,   kb2  = (I + 127u) / 128u;

    auto run_fp8_extreme = [&](const char* label, MoeExecMode em, bool high_act_scale) {
      std::vector<uint8_t> w13(static_cast<size_t>(E) * H * N13, 0x00u);
      std::vector<float> s13(static_cast<size_t>(E) * kb13 * nb13, 1.0f);
      std::vector<uint16_t> hx(T * H, f32_to_bf16(0.0f));
      if (!high_act_scale) {
        // x[0]=1.0 -> gate[0]=up[0]=gate[128]=up[128]=1.0 -> act=silu(1)*1=0.7311 -> out=2.915e36
        for (uint32_t t = 0; t < T; ++t) hx[t * H + 0u] = f32_to_bf16(1.0f);
        w13[0u * N13 + 0u]       = 0x38u;  // +1.0
        w13[0u * N13 + 128u]     = 0x38u;
        w13[0u * N13 + I + 0u]   = 0x38u;
        w13[0u * N13 + I + 128u] = 0x38u;
      } else {
        // x[0]=x[1]=2.0 -> gate[0]=up[0]=gate[128]=up[128]=4.0 (act=15.71), plus act[1]=1024
        // (act_scale = 4.27 > 2.0, w2[1]=0) -> out = 6.26e37 (finite FP32 < 3.4e38!)
        for (uint32_t t = 0; t < T; ++t) {
          hx[t * H + 0u] = f32_to_bf16(2.0f);
          hx[t * H + 1u] = f32_to_bf16(2.0f);
        }
        w13[0u * N13 + 0u]       = 0x38u;  w13[1u * N13 + 0u]       = 0x38u;
        w13[0u * N13 + 128u]     = 0x38u;  w13[1u * N13 + 128u]     = 0x38u;
        w13[0u * N13 + I + 0u]   = 0x38u;  w13[1u * N13 + I + 0u]   = 0x38u;
        w13[0u * N13 + I + 128u] = 0x38u;  w13[1u * N13 + I + 128u] = 0x38u;
        w13[0u * N13 + 1u]       = 0x58u;  // +16.0 -> gate[1]=up[1]=32 -> act[1]=1024
        w13[0u * N13 + I + 1u]   = 0x58u;
      }

      std::vector<uint8_t> w2(static_cast<size_t>(E) * I * H, 0x00u);
      for (uint32_t h = 0; h < H; ++h) {
        w2[0u * H + h]   = 0x08u;  // +2^-6 in kb=0 (scale = 2^127)
        w2[128u * H + h] = 0x08u;  // +2^-6 in kb=1 (scale = 2^126)
      }
      std::vector<float> s2(static_cast<size_t>(E) * kb2 * nb2, 0.0f);
      s2[0u * nb2 + 0u] = std::ldexp(1.0f, 127);
      s2[1u * nb2 + 0u] = std::ldexp(1.0f, 126);

      std::vector<int32_t> hids(T * K, 0);
      std::vector<float> hws(T * K, 1.0f);
      const double gv = high_act_scale ? 4.0 : 1.0;
      const double act0 = act_ref_f64(gv, gv, MoeActMode::SiLU, 0.0);
      const double ref_val = act0 * std::ldexp(1.0, -6) *
                             (std::ldexp(1.0, 127) + std::ldexp(1.0, 126));
      std::vector<double> ref(T * H, ref_val);

      auto dx = dev.alloc_hbm(hx.size() * 2u);
      auto did = dev.alloc_hbm(hids.size() * 4u);
      auto dw = dev.alloc_hbm(hws.size() * 4u);
      auto dw13 = dev.alloc_hbm(w13.size());
      auto ds13 = dev.alloc_hbm(s13.size() * 4u);
      auto dw2 = dev.alloc_hbm(w2.size());
      auto ds2 = dev.alloc_hbm(s2.size() * 4u);
      auto dout = dev.alloc_hbm(static_cast<size_t>(T) * H * 4u);
      dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
      dev.copy_h2d(did.addr(), hids.data(), hids.size() * 4u);
      dev.copy_h2d(dw.addr(), hws.data(), hws.size() * 4u);
      dev.copy_h2d(dw13.addr(), w13.data(), w13.size());
      dev.copy_h2d(ds13.addr(), s13.data(), s13.size() * 4u);
      dev.copy_h2d(dw2.addr(), w2.data(), w2.size());
      dev.copy_h2d(ds2.addr(), s2.data(), s2.size() * 4u);
      dev.memset_u32(dout.addr(), 0x7FC00000u, static_cast<size_t>(T) * H * 4u);

      MoeConfig cfg{};
      cfg.num_tokens = T; cfg.hidden_dim = H; cfg.inter_dim = I;
      cfg.num_experts = E; cfg.top_k = K;
      cfg.quant_mode = MoeQuantMode::BlockFP8_128;
      cfg.exec_mode = em;
      cfg.out_dtype = DType::FP32;
      const MoePlan plan = MoePlan::plan(cfg);
      moe_routed_experts(stream, cache, sram, plan,
                         dx.addr(), did.addr(), dw.addr(),
                         dw13.addr(), ds13.addr(), dw2.addr(), ds2.addr(),
                         dout.addr());
      stream.sync();
      std::vector<float> got(T * H);
      dev.copy_d2h(got.data(), dout.addr(), got.size() * 4u);
      verify_close(label, got, ref, 1.0, 0.08);
    };

    run_fp8_extreme("4a-4a. BlockFP8 w2_scale=2^127+2^126 VPU",       MoeExecMode::VpuStreaming, false);
    run_fp8_extreme("4a-4a. BlockFP8 w2_scale=2^127+2^126 HybridMme", MoeExecMode::HybridMme,    false);
    run_fp8_extreme("4a-4b. BlockFP8 w2=2^127 + act_sc=4.27 Hybrid",  MoeExecMode::HybridMme,    true);
  }

  // 4a-5: MoE Pow2 FP8 Activation Single-Rounding + Clamped 4-way SiLU Regression
  //       row_max = 0.75 -> pow2 scale = 2^-8 (inv_scale = 256.0):
  //         - hx[0] = 0.75 -> 192.0 -> 0x74 exact
  //         - hx[1] = 0x3b5a (109*2^-15) -> * 256 = 109*2^-7 = 0.8515625 > 0.84375 -> 0x36 (0.875) exact!
  {
    constexpr uint32_t H = 256u;
    std::vector<uint16_t> hx(H, f32_to_bf16(0.0f));
    hx[0] = f32_to_bf16(0.75f);
    hx[1] = 0x3b5au;

    auto dx = dev.alloc_hbm(H * 2u);
    auto dfp8 = dev.alloc_hbm(H);
    auto dsc = dev.alloc_hbm(4u);
    dev.copy_h2d(dx.addr(), hx.data(), H * 2u);

    // (1) moe_quant_bf16_to_fp8_ovf
    {
      dev.memset_u32(dfp8.addr(), 0u, H);
      const TpcKernel& k_q = cache.load_aot("moe/moe_quant_bf16_to_fp8_ovf");
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box  = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(0u), SrfArg(0u)};
      stream.tpc(k_q,
                 {TensorDesc::read(dx.addr(), DType::BF16, {H, 1u}),
                  TensorDesc::read(dx.addr(), DType::BF16, {1u, 1u}),
                  TensorDesc::write(dfp8.addr(), DType::FP8_143, {H, 1u}),
                  TensorDesc::write(dsc.addr(), DType::FP32, {1u, 1u})},
                 lp);
      stream.sync();
      std::vector<uint8_t> got(H);
      float got_sc = 0.0f;
      dev.copy_d2h(got.data(), dfp8.addr(), H);
      dev.copy_d2h(&got_sc, dsc.addr(), 4u);
      if (got[0] == 0x74u && got[1] == 0x36u && got_sc == std::ldexp(1.0f, -8)) {
        std::printf("  [PASS] %-46s (0x3b5a -> 0x%02x, sc=2^-8 exact pow2)\n",
                    "4a-5a. Pow2 Single-Round moe_quant_bf16_to_fp8", got[1]);
      } else {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "got[0]=0x%02x (0x74) got[1]=0x%02x (0x36) sc=%g",
                      got[0], got[1], got_sc);
        fail_msg("4a-5a. Pow2 Single-Round moe_quant_bf16_to_fp8", msg);
      }
    }

    // (2) moe_router_gemv_t1_bf16 (fuse_x_mode = 1)
    {
      constexpr uint32_t E = 4u;
      std::vector<uint16_t> hwr(static_cast<size_t>(E) * H, f32_to_bf16(0.0f));
      auto dwr = dev.alloc_hbm(hwr.size() * 2u);
      auto dlog = dev.alloc_hbm(E * 4u);
      dev.copy_h2d(dwr.addr(), hwr.data(), hwr.size() * 2u);
      dev.memset_u32(dfp8.addr(), 0u, H);

      const TpcKernel& k_rt = cache.load_aot("moe/moe_router_gemv_t1_bf16");
      TpcLaunchParams lp{};
      lp.grid = {24u, 1u, 1u, 1u, 1u};
      lp.box  = {1u,  1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(1u)};  // fuse_x_mode = 1
      stream.tpc(k_rt,
                 {TensorDesc::read(dx.addr(), DType::BF16, {H, 1u}),
                  TensorDesc::read(dwr.addr(), DType::BF16, {H, E}),
                  TensorDesc::write(dlog.addr(), DType::FP32, {E, 1u}),
                  TensorDesc::write(dfp8.addr(), DType::FP8_143, {H, 1u}),
                  TensorDesc::write(dsc.addr(), DType::FP32, {1u, 1u})},
                 lp);
      stream.sync();
      std::vector<uint8_t> got(H);
      float got_sc = 0.0f;
      dev.copy_d2h(got.data(), dfp8.addr(), H);
      dev.copy_d2h(&got_sc, dsc.addr(), 4u);
      if (got[0] == 0x74u && got[1] == 0x36u && got_sc == std::ldexp(1.0f, -8)) {
        std::printf("  [PASS] %-46s (0x3b5a -> 0x%02x, sc=2^-8 exact pow2)\n",
                    "4a-5b. Pow2 Single-Round moe_router_gemv_t1", got[1]);
      } else {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "got[0]=0x%02x (0x74) got[1]=0x%02x (0x36) sc=%g",
                      got[0], got[1], got_sc);
        fail_msg("4a-5b. Pow2 Single-Round moe_router_gemv_t1", msg);
      }
    }

    // (3) moe_mme_act_f32_to_fp8 (fast_silu path: both clamp=0 pow2 exact & clamp=10.0 4-way fast path)
    {
      constexpr uint32_t I = 256u;
      std::vector<float> hgu(2u * I, 0.0f);
      hgu[0] = 32.0f;  hgu[I + 0] = 0.75f / 32.0f;
      hgu[1] = 32.0f;  hgu[I + 1] = bf16_to_f32(0x3b5au) / 32.0f;
      const float hxsc[1] = {1.0f};
      std::vector<float> hcs13(2u * I, 1.0f);

      const int32_t htmap[3] = {0, 0, 1};  // v_max=1, any_ovf=0, v_used=1
      auto dgu = dev.alloc_hbm(hgu.size() * 4u);
      auto dxsc = dev.alloc_hbm(4u);
      auto dcs13 = dev.alloc_hbm(hcs13.size() * 4u);
      auto dtmap = dev.alloc_hbm(sizeof(htmap));
      dev.copy_h2d(dgu.addr(), hgu.data(), hgu.size() * 4u);
      dev.copy_h2d(dxsc.addr(), hxsc, 4u);
      dev.copy_h2d(dcs13.addr(), hcs13.data(), hcs13.size() * 4u);
      dev.copy_h2d(dtmap.addr(), htmap, sizeof(htmap));
      dev.memset_u32(dfp8.addr(), 0u, I);

      const TpcKernel& k_act = cache.load_aot("moe/moe_mme_act_f32_to_fp8");
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box  = {1u, 1u, 1u, 1u, 1u};
      lp.srfs = {SrfArg(0u), SrfArg::f32(0.0f), SrfArg(1u), SrfArg(0u)};  // act=SiLU, clamp=0
      stream.tpc(k_act,
                 {TensorDesc::read(dgu.addr(), DType::FP32, {2u * I, 1u}),
                  TensorDesc::read(dxsc.addr(), DType::FP32, {1u, 1u}),
                  TensorDesc::read(dcs13.addr(), DType::FP32, {2u * I, 1u}),
                  TensorDesc::read(dtmap.addr(), DType::INT32, {3u}),
                  TensorDesc::write(dfp8.addr(), DType::FP8_143, {I, 1u}),
                  TensorDesc::write(dsc.addr(), DType::FP32, {1u, 1u})},
                 lp);
      stream.sync();
      std::vector<uint8_t> got(I);
      float got_sc = 0.0f;
      dev.copy_d2h(got.data(), dfp8.addr(), I);
      dev.copy_d2h(&got_sc, dsc.addr(), 4u);
      if (got[0] == 0x74u && got[1] == 0x36u && got_sc == std::ldexp(1.0f, -8)) {
        std::printf("  [PASS] %-46s (0x3b5a -> 0x%02x, sc=2^-8 exact pow2)\n",
                    "4a-5c. Pow2 Single-Round moe_mme_act_f32_to_fp8", got[1]);
      } else {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "got[0]=0x%02x (0x74) got[1]=0x%02x (0x36) sc=%g",
                      got[0], got[1], got_sc);
        fail_msg("4a-5c. Pow2 Single-Round moe_mme_act_f32_to_fp8", msg);
      }

      // (4) Clamped 4-way 256-col SiLU fast path (clamp_limit = 10.0f: g=20->10, u=15->10, u=-15->-10)
      std::fill(hgu.begin(), hgu.end(), 0.0f);
      hgu[0] = 20.0f;  hgu[I + 0] =  15.0f;   // silu(10) * 10 = +99.9955 -> pow2 sc = 0.5, val ~ 200
      hgu[1] = 20.0f;  hgu[I + 1] = -15.0f;   // silu(10) * -10 = -99.9955
      hgu[2] = -20.0f; hgu[I + 2] =  15.0f;   // gate not lower-clamped: silu(-20) ~ 0
      dev.copy_h2d(dgu.addr(), hgu.data(), hgu.size() * 4u);
      dev.memset_u32(dfp8.addr(), 0u, I);
      lp.srfs = {SrfArg(0u), SrfArg::f32(10.0f), SrfArg(1u), SrfArg(0u)};
      stream.tpc(k_act,
                 {TensorDesc::read(dgu.addr(), DType::FP32, {2u * I, 1u}),
                  TensorDesc::read(dxsc.addr(), DType::FP32, {1u, 1u}),
                  TensorDesc::read(dcs13.addr(), DType::FP32, {2u * I, 1u}),
                  TensorDesc::read(dtmap.addr(), DType::INT32, {3u}),
                  TensorDesc::write(dfp8.addr(), DType::FP8_143, {I, 1u}),
                  TensorDesc::write(dsc.addr(), DType::FP32, {1u, 1u})},
                 lp);
      stream.sync();
      dev.copy_d2h(got.data(), dfp8.addr(), I);
      dev.copy_d2h(&got_sc, dsc.addr(), 4u);
      const float v0 = kFp8Lut.val[got[0]] * got_sc;
      const float v1 = kFp8Lut.val[got[1]] * got_sc;
      const float v2 = kFp8Lut.val[got[2]] * got_sc;
      if (got_sc == 0.5f && std::abs(v0 - 100.0f) <= 4.0f &&
          std::abs(v1 + 100.0f) <= 4.0f && std::abs(v2) < 1e-3f) {
        std::printf("  [PASS] %-46s (clamp=10: v0=%.1f v1=%.1f v2=%.4f sc=%.2f)\n",
                    "4a-5d. Clamped 4-way moe_mme_act_f32_to_fp8", v0, v1, v2, got_sc);
      } else {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "v0=%g v1=%g v2=%g sc=%g", v0, v1, v2, got_sc);
        fail_msg("4a-5d. Clamped 4-way moe_mme_act_f32_to_fp8", msg);
      }
    }
  }

  // 4a-6: Adaptive SRAM Split-K + 2-bucket max_cnt=2 skew (cnt=[3,2,2,1]) + H=768 3D fallback
  {
    auto run_sk_case = [&](const char* label, uint32_t T, uint32_t H, uint32_t I,
                           uint32_t E, uint32_t K, const std::vector<int32_t>& hids,
                           const std::vector<float>& hws) {
      XorShift64 r(0x517Bu ^ H ^ I);
      std::vector<uint16_t> hx(static_cast<size_t>(T) * H);
      for (auto& v : hx) v = f32_to_bf16(r.uniform(0.6f));
      std::vector<uint8_t> hw13(static_cast<size_t>(I) * H * E);
      std::vector<uint8_t> hsc13(static_cast<size_t>(2u * I) * (H / 32u) * E);
      std::vector<uint8_t> hw2(static_cast<size_t>(H / 2u) * I * E);
      std::vector<uint8_t> hsc2(static_cast<size_t>(H) * (I / 32u) * E);
      for (auto& b : hw13) b = static_cast<uint8_t>(r.next() & 0xFFu);
      for (auto& b : hw2)  b = static_cast<uint8_t>(r.next() & 0xFFu);
      for (auto& b : hsc13) b = static_cast<uint8_t>(117u + (r.next() % 3u));
      for (auto& b : hsc2)  b = static_cast<uint8_t>(117u + (r.next() % 3u));
      run_exact_mxfp4_check(label, T, H, I, E, K, MoeExecMode::VpuStreaming, DType::BF16,
                            hx, hids, hws, hw13, hsc13, hw2, hsc2, 0.25, 0.15);
    };
    // (a) H=1024, I=512 (both % 512 == 0 -> up_sk_max=4, dn_sk_max=4), skewed counts [3,2,2,1]
    {
      const uint32_t T = 5u, K = 2u;
      std::vector<int32_t> hids = {0, 1,  0, 2,  0, 1,  2, 3,  4, 5};  // e0:3, e1:2, e2:2, e3:1, e4:1, e5:1
      std::vector<float> hws(T * K, 0.5f);
      run_sk_case("4a-6a. MXFP4 Split-K + 2-bucket skew (3,2,2,1)", T, 1024u, 512u, 8u, K, hids, hws);
    }
    // (b) H=768 (H % 512 != 0 -> 3D Down fallback, Split-K=1), I=512 (Up Split-K=4)
    {
      const uint32_t T = 4u, K = 2u;
      std::vector<int32_t> hids = {0, 1,  0, 2,  1, 2,  3, 0};  // e0:3, e1:2, e2:2, e3:1
      std::vector<float> hws(T * K, 0.5f);
      run_sk_case("4a-6b. MXFP4 H=768 3D-Down + Up-Split-K skew", T, 768u, 512u, 6u, K, hids, hws);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const uint32_t mod_id = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 2u;
  std::printf("=== Test 07: Stage 2.5b Real MoE Block (Qwen3-30B-A3B, mod=%u) ===\n", mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);

  ScopedTempDir jit_dir("gaudirt_test07_jit");
  KernelCacheOptions kopts{};
  kopts.jit_cache_dir = jit_dir.path;
  KernelCache cache(*dev, kopts);

  run_section1_router(*dev, stream, cache);
  run_section4a_mxfp4_spec_audit(*dev, stream, cache);
  run_section2_and_3_real_moe(*dev, stream, cache);

  if (g_failures == 0) {
    std::printf("\n=== Test 07: ALL STAGE 2.5b MoE SILICON GATES PASSED ===\n");
    return 0;
  }
  std::printf("\n=== Test 07: FAILED (%d failures) ===\n", g_failures);
  return 1;
}
