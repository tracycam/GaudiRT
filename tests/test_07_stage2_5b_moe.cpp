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

  // Fast deterministic O(1) initialization:
  // Generate valid E4M3 codes (small finite magnitudes) + 128x128 block scales ->
  // exact FP8 weights AND matching BF16 weights for all 128 experts (~1.8 GiB total HBM).
  std::vector<uint8_t> h_w13_fp8(w13_elems), h_w2_fp8(w2_elems);
  std::vector<float> h_w13_sc(w13_sc_elems), h_w2_sc(w2_sc_elems);
  std::vector<uint16_t> h_w13_bf16(w13_elems), h_w2_bf16(w2_elems);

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
  }

  auto d_w13_bf16 = dev.alloc_hbm(w13_elems * 2u);
  auto d_w2_bf16  = dev.alloc_hbm(w2_elems * 2u);
  auto d_w13_fp8  = dev.alloc_hbm(w13_elems);
  auto d_w13_sc   = dev.alloc_hbm(w13_sc_elems * 4u);
  auto d_w2_fp8   = dev.alloc_hbm(w2_elems);
  auto d_w2_sc    = dev.alloc_hbm(w2_sc_elems * 4u);

  dev.copy_h2d(d_w13_bf16.addr(), h_w13_bf16.data(), w13_elems * 2u);
  dev.copy_h2d(d_w2_bf16.addr(), h_w2_bf16.data(), w2_elems * 2u);
  dev.copy_h2d(d_w13_fp8.addr(), h_w13_fp8.data(), w13_elems);
  dev.copy_h2d(d_w13_sc.addr(), h_w13_sc.data(), w13_sc_elems * 4u);
  dev.copy_h2d(d_w2_fp8.addr(), h_w2_fp8.data(), w2_elems);
  dev.copy_h2d(d_w2_sc.addr(), h_w2_sc.data(), w2_sc_elems * 4u);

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
    const bool is_fp8 = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);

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
          if (is_fp8) {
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
          if (is_fp8) {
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
    const auto plan = MoePlan::plan(cfg);
    const bool is_fp8 = (cfg.quant_mode == MoeQuantMode::BlockFP8_128);
    const AddrRef w13_a = is_fp8 ? AddrRef(d_w13_fp8.addr()) : AddrRef(d_w13_bf16.addr());
    const AddrRef w13_s = is_fp8 ? AddrRef(d_w13_sc.addr())  : AddrRef{};
    const AddrRef w2_a  = is_fp8 ? AddrRef(d_w2_fp8.addr())  : AddrRef(d_w2_bf16.addr());
    const AddrRef w2_s  = is_fp8 ? AddrRef(d_w2_sc.addr())   : AddrRef{};
    const int64_t ep_w13_off =
        static_cast<int64_t>(cfg.local_begin) * H * N13 * (is_fp8 ? 1ll : 2ll);
    const int64_t ep_w13_sc_off =
        static_cast<int64_t>(cfg.local_begin) * h_blk * n13_blk * 4ll;
    const int64_t ep_w2_off =
        static_cast<int64_t>(cfg.local_begin) * I * H * (is_fp8 ? 1ll : 2ll);
    const int64_t ep_w2_sc_off =
        static_cast<int64_t>(cfg.local_begin) * i_blk * h_blk * 4ll;

    // Pre-fill output buffer with BF16 qNaN (0x7FC0) so zero missed writes can hide!
    dev.memset_u32(d_outA.addr(), 0x7FC07FC0u, static_cast<size_t>(cfg.num_tokens) * H * 2u);

    stream.begin_capture();
    AddrRef px = stream.param_addr(d_xA.addr());
    AddrRef po = stream.param_addr(d_outA.addr());
    moe_block(stream, cache, sram, plan,
              px, d_wr.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
              w13_a + ep_w13_off, is_fp8 ? (w13_s + ep_w13_sc_off) : AddrRef{},
              w2_a + ep_w2_off, is_fp8 ? (w2_s + ep_w2_sc_off) : AddrRef{},
              add_res ? px : AddrRef{}, po);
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
    verify_close(label, got_s, ref_s, 2.5e-2, 2.5e-2);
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
    check_moe_case("2e. MoE Block FP8-128 T=32 Skewed VPU (100%)", cfg, true, true, all32);
    cfg.num_tokens = 256;
    check_moe_case("2f. MoE Block FP8-128 T=256 HybridMme SRAM", cfg, true, false,
                   {0, 1, 17, 63, 127, 128, 200, 255});
    cfg.num_tokens = 512;
    check_moe_case("2f-hyb512. MoE FP8-128 T=512 HybridMme SRAM", cfg, true, false,
                   {0, 1, 127, 255, 256, 383, 510, 511});

    // 2f-vpu512: Explicit VpuStreaming at T=512 -> P=4096 > 2048 exercises non-SLM
    // global-scratch fallback in moe_group_pairs_i32.c while fitting in 45.1 MiB SRAM!
    {
      MoeConfig cfg_vpu512 = cfg;
      cfg_vpu512.num_tokens = 512;
      cfg_vpu512.exec_mode = MoeExecMode::VpuStreaming;
      const auto plan512 = MoePlan::plan(cfg_vpu512);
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
      verify_close(em == MoeExecMode::HybridMme
                       ? "2f-f32-hyb. MoE FP8-128 HybridMme out=FP32"
                       : "2f-f32-vpu. MoE FP8-128 VPU out=FP32",
                   got_sub, ref_f32, 2.0e-2, 2.0e-2);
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
      verify_close("2j-hyb. All-32-to-E7 HybridMme(cap=8)+Ovf",
                   got_h, ref_h, 2.5e-2, 2.5e-2);
      cfg.exec_mode = MoeExecMode::Auto;
    }

    // 2k. 2x consecutive UNSYNCED hot-patched moe_block replays with swapped (xA->outA, xB->outB)
    //     on BOTH VpuStreaming (T=32) AND HybridMme (T=128 Block-FP8)!
    for (uint32_t Tp : {32u, 128u}) {
      cfg.num_tokens = Tp;
      cfg.exec_mode = MoeExecMode::Auto;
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
        verify_close(Tp == 32u ? "2k-vpu. 2x HotPatch VPU #A (T=32, FP8-128)"
                               : "2k-hyb. 2x HotPatch HybridMme #A (T=128)",
                     gA, rA, 2.5e-2, 2.5e-2);
        verify_close(Tp == 32u ? "2k-vpu. 2x HotPatch VPU #B (swapped)"
                               : "2k-hyb. 2x HotPatch HybridMme #B (swapped)",
                     gB, rB, 2.5e-2, 2.5e-2);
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
        verify_close(em == MoeExecMode::HybridMme
                         ? "2l-ip-hyb. PreNorm res==out + Ovf (FP8)"
                         : "2l-ip-vpu. PreNorm res==out (FP8)",
                     got, ref, 2.5e-2, 2.5e-2);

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
        verify_close(em == MoeExecMode::HybridMme
                         ? "2l-3w-hyb. x==res==out + Ovf (FP8)"
                         : "2l-3w-vpu. x==res==out (FP8)",
                     got, ref, 2.5e-2, 2.5e-2);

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
        // On HybridMme, also verify distinct PatchSlots (px, ph) bound to same addr are rejected!
        bool threw_x_alias = true;
        if (em == MoeExecMode::HybridMme) {
          threw_x_alias = false;
          try {
            ex_ip.set_addr(px, d_h.addr());
            ex_ip.set_addr(ph, d_h.addr());
            stream.launch(ex_ip);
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
  }

  // ===========================================================================
  // Section 3: End-to-End Mod 2 Performance & Memory Watermark Report
  // ===========================================================================
  std::printf("\n--- Section 3: Qwen3-30B-A3B MoE Block Mod 2 Perf & Memory Watermark ---\n");
  std::printf("  Weights HBM: BF16 = %.1f MiB | Block-FP8-128 = %.1f MiB (+ %.2f MiB scales)\n",
              (w13_elems + w2_elems) * 2.0 / (1024.0 * 1024.0),
              (w13_elems + w2_elems) * 1.0 / (1024.0 * 1024.0),
              (w13_sc_elems + w2_sc_elems) * 4.0 / (1024.0 * 1024.0));

  auto bench_row = [&](MoeQuantMode qm, MoeExecMode em, uint32_t T, bool use_bias,
                       const char* routing_tag) -> double {
    const bool is_fp8 = (qm == MoeQuantMode::BlockFP8_128);
    const char* qname = is_fp8 ? "BlockFP8" : "BF16";
    const double bytes_per_expert =
        static_cast<double>(H * N13 + I * H) * (is_fp8 ? 1.0 : 2.0) +
        (is_fp8 ? static_cast<double>(h_blk * n13_blk + i_blk * h_blk) * 4.0 : 0.0);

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

    stream.begin_capture();
    moe_block(stream, cache, sram, plan,
              d_xA.addr(), d_wr.addr(), use_bias ? AddrRef(d_bias.addr()) : AddrRef{},
              is_fp8 ? AddrRef(d_w13_fp8.addr()) : AddrRef(d_w13_bf16.addr()),
              is_fp8 ? AddrRef(d_w13_sc.addr()) : AddrRef{},
              is_fp8 ? AddrRef(d_w2_fp8.addr()) : AddrRef(d_w2_bf16.addr()),
              is_fp8 ? AddrRef(d_w2_sc.addr()) : AddrRef{},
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
  for (MoeQuantMode qm : {MoeQuantMode::BF16, MoeQuantMode::BlockFP8_128}) {
    for (uint32_t T : {1u, 8u, 32u, 64u, 128u, 256u, 512u}) {
      bench_row(qm, MoeExecMode::Auto, T, /*use_bias=*/false, "Qwen3");
    }
  }
  std::printf("\n  --- Same-Distribution Head-to-Head (Natural & Heavy Zipfian Skew) ---\n");
  for (MoeQuantMode qm : {MoeQuantMode::BF16, MoeQuantMode::BlockFP8_128}) {
    for (uint32_t T : {256u, 512u}) {
      const double u_vpu_nat = bench_row(qm, MoeExecMode::VpuStreaming, T, false, "Qwen3");
      const double u_hyb_nat = bench_row(qm, MoeExecMode::HybridMme,    T, false, "Qwen3");
      const double u_vpu_skw = bench_row(qm, MoeExecMode::VpuStreaming, T, true,  "Skew");
      const double u_hyb_skw = bench_row(qm, MoeExecMode::HybridMme,    T, true,  "Skew");
      std::printf("    => %s T=%u same-route speedup: natural=%.2fx (%.1f vs %.1f us) | skew=%.2fx (%.1f vs %.1f us)\n",
                  (qm == MoeQuantMode::BlockFP8_128) ? "BlockFP8" : "BF16",
                  T,
                  u_vpu_nat / u_hyb_nat, u_vpu_nat, u_hyb_nat,
                  u_vpu_skw / u_hyb_skw, u_vpu_skw, u_hyb_skw);
    }
  }

  std::printf("\n  --- End-to-End Block-FP8 HybridMme 1-Slot Serial vs 2-Slot Ping-Pong (ABBA) ---\n");
  for (uint32_t T : {256u, 512u}) {
    MoeConfig cfg_pp{};
    cfg_pp.num_tokens = T; cfg_pp.hidden_dim = H; cfg_pp.inter_dim = I;
    cfg_pp.num_experts = E; cfg_pp.top_k = K;
    cfg_pp.quant_mode = MoeQuantMode::BlockFP8_128;
    cfg_pp.exec_mode = MoeExecMode::HybridMme;
    const auto plan_2s = MoePlan::plan(cfg_pp);
    auto plan_1s = plan_2s;
    plan_1s.layout.mme_w_slot1_off = plan_1s.layout.mme_w_slot0_off;  // Force 1-slot serial!

    auto capture_plan = [&](const MoePlan& pl, AddrRef out_buf) {
      stream.begin_capture();
      moe_block(stream, cache, sram, pl,
                d_xA.addr(), d_wr.addr(), AddrRef{},
                d_w13_fp8.addr(), d_w13_sc.addr(),
                d_w2_fp8.addr(), d_w2_sc.addr(),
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
      fail_msg("3-pp. 1-slot vs 2-slot FP8 bit parity", buf);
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
    std::printf("  BlockFP8 T=%3u ABBA | 1-slot serial = %7.1f us | 2-slot PP = %7.1f us | saved = %5.1f us (%.2fx) | bit_diffs=%zu/%zu non_fin=%zu [%s]\n",
                T, u_1s, u_2s, u_1s - u_2s, u_1s / u_2s,
                bit_diffs, h1.size(), non_fin,
                (bit_diffs == 0u && non_fin == 0u) ? "PASS" : "FAIL");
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
  run_section2_and_3_real_moe(*dev, stream, cache);

  if (g_failures == 0) {
    std::printf("\n=== Test 07: ALL STAGE 2.5b MoE SILICON GATES PASSED ===\n");
    return 0;
  }
  std::printf("\n=== Test 07: FAILED (%d failures) ===\n", g_failures);
  return 1;
}
