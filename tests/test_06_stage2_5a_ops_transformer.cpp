// SPDX-License-Identifier: Apache-2.0
// Stage 2.5a Silicon Gate on Gaudi2:
//   Section 1: L2 TPC-C Fusion Codegen (Pointwise + 1/2-stage RowReduce) + KernelCache
//   Section 2: Curated Tier-1 AOT Kernels (Norm, FP8 Quant, RoPE, KV-Store, Sampling)
//   Section 3: 48 MiB SRAM FlashAttention & FlashInfer-Aligned Paged Attention
//   Section 4: Full Single-Card Transformer Layer (BF16 + FP8 MLP) in ONE GraphExec
//              with 3x unsynced PatchSlot hot-patched launches & latency benchmark.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

#include "gaudirt/gaudirt.hpp"
#include "gaudirt/ops.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;
using namespace gaudirt::ops;
using namespace gaudirt::test;

namespace {

struct ScopedTempDir {
  std::string path;
  explicit ScopedTempDir(const char* prefix) {
    std::string tmpl = std::string("/tmp/") + prefix + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    if (!res) {
      throw std::runtime_error("mkdtemp failed for " + tmpl);
    }
    path = res;
  }
  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

int g_failures = 0;

void fail_msg(const char* name, const std::string& detail) {
  std::printf("  [FAIL] %s: %s\n", name, detail.c_str());
  std::fflush(stdout);
  ++g_failures;
}

float det_val(uint64_t seed, float scale = 1.0f) {
  uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
  x ^= (x >> 33);
  x *= 0xff51afd7ed558ccdull;
  x ^= (x >> 33);
  const double u = static_cast<double>(x & 0xFFFFFFull) / static_cast<double>(0x1000000ull);
  return static_cast<float>((u * 2.0 - 1.0) * scale);
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src, std::vector<float>* q_f32 = nullptr) {
  std::vector<uint16_t> out(src.size());
  if (q_f32) q_f32->resize(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    out[i] = f32_to_bf16(src[i]);
    if (q_f32) (*q_f32)[i] = bf16_to_f32(out[i]);
  }
  return out;
}

std::vector<float> from_bf16_vec(const std::vector<uint16_t>& src) {
  std::vector<float> out(src.size());
  for (size_t i = 0; i < src.size(); ++i) out[i] = bf16_to_f32(src[i]);
  return out;
}

bool verify_vec_close(const char* name, const std::vector<float>& got,
                      const std::vector<double>& ref, double atol, double rtol) {
  if (got.size() != ref.size()) {
    fail_msg(name, "size mismatch");
    return false;
  }
  NumericCheckResult res{};
  for (size_t i = 0; i < got.size(); ++i) {
    check_point_close(static_cast<double>(got[i]), ref[i], atol, rtol, res, i);
  }
  if (!res.ok) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "idx=%zu got=%.6g ref=%.6g max_abs=%.3g max_rel=%.3g non_finite=%zu",
                  res.first_bad_idx, res.first_bad_got, res.first_bad_ref,
                  res.max_abs, res.max_rel, res.non_finite_count);
    fail_msg(name, buf);
    return false;
  }
  std::printf("  [PASS] %-44s (n=%zu, max_abs=%.3e, max_rel=%.3e)\n",
              name, got.size(), res.max_abs, res.max_rel);
  std::fflush(stdout);
  return true;
}

double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }
double gelu_tanh_f64(double x) {
  const double c = std::sqrt(2.0 / 3.14159265358979323846);
  return 0.5 * x * (1.0 + std::tanh(c * (x + 0.044715 * x * x * x)));
}
double gelu_erf_f64(double x) {
  return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

// Quantize BF16 weight matrix [N, K] per-row to Gaudi2 FP8_143 (bias 7, max 240).
void quantize_fp8_rows_host(const std::vector<float>& src, uint32_t rows, uint32_t cols,
                            std::vector<uint8_t>& out_fp8, std::vector<float>& out_scale,
                            std::vector<float>& out_dequant) {
  out_fp8.resize(static_cast<size_t>(rows) * cols);
  out_scale.resize(rows);
  out_dequant.resize(static_cast<size_t>(rows) * cols);
  for (uint32_t r = 0; r < rows; ++r) {
    float amax = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      amax = std::max(amax, std::fabs(src[static_cast<size_t>(r) * cols + c]));
    }
    const float sc = std::max(amax / 240.0f, 1.0e-30f);
    out_scale[r] = sc;
    for (uint32_t c = 0; c < cols; ++c) {
      const float z = std::clamp(src[static_cast<size_t>(r) * cols + c] / sc, -240.0f, 240.0f);
      // Nearest FP8_143 encoding via exhaustive search over finite positive codes [0x00..0x77].
      const bool neg = std::signbit(z);
      const float az = std::fabs(z);
      uint8_t best_code = 0;
      float best_err = std::numeric_limits<float>::infinity();
      for (uint32_t code = 0; code <= 0x77u; ++code) {
        const float v = fp8_143_to_f32(static_cast<uint8_t>(code), 7);
        const float e = std::fabs(v - az);
        if (e < best_err) {
          best_err = e;
          best_code = static_cast<uint8_t>(code);
        }
      }
      const uint8_t enc = (best_code == 0u) ? 0u : static_cast<uint8_t>(best_code | (neg ? 0x80u : 0u));
      out_fp8[static_cast<size_t>(r) * cols + c] = enc;
      out_dequant[static_cast<size_t>(r) * cols + c] = fp8_143_to_f32(enc, 7) * sc;
    }
  }
}

// Exact FP64 Attention reference supporting HND/NHD, GQA, causal mask, q_start_offset, softcap.
std::vector<double> attention_ref_f64(
    const AttentionConfig& cfg,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v) {
  const uint32_t Hq = cfg.num_q_heads;
  const uint32_t Hkv = cfg.num_kv_heads;
  const uint32_t G = Hq / Hkv;
  const uint32_t D = cfg.head_dim;
  const double scale = (cfg.scale > 0.0f)
                           ? static_cast<double>(cfg.scale)
                           : (1.0 / std::sqrt(static_cast<double>(D)));
  const double cap = static_cast<double>(cfg.softcap);

  auto q_at = [&](uint32_t h, uint32_t s, uint32_t d) -> double {
    const size_t idx = (cfg.q_layout == KvLayout::NHD)
                           ? ((static_cast<size_t>(s) * Hq + h) * D + d)
                           : ((static_cast<size_t>(h) * cfg.q_len + s) * D + d);
    return static_cast<double>(q[idx]);
  };
  auto kv_at = [&](const std::vector<float>& buf, uint32_t hk, uint32_t s, uint32_t d) -> double {
    const size_t idx = (cfg.kv_layout == KvLayout::NHD)
                           ? ((static_cast<size_t>(s) * Hkv + hk) * D + d)
                           : ((static_cast<size_t>(hk) * cfg.kv_len + s) * D + d);
    return static_cast<double>(buf[idx]);
  };

  std::vector<double> out(static_cast<size_t>(Hq) * cfg.q_len * D, 0.0);
  std::vector<double> scores(cfg.kv_len);
  for (uint32_t h = 0; h < Hq; ++h) {
    const uint32_t hk = h / G;
    for (uint32_t qi = 0; qi < cfg.q_len; ++qi) {
      const uint32_t q_pos = cfg.q_start_offset + qi;
      const uint32_t limit = (cfg.causal || cfg.window_size > 0)
                                 ? std::min(cfg.kv_len, q_pos + 1u)
                                 : cfg.kv_len;
      const uint32_t k_start =
          (cfg.window_size > 0 && q_pos + 1u > static_cast<uint32_t>(cfg.window_size))
              ? (q_pos + 1u - static_cast<uint32_t>(cfg.window_size))
              : 0u;
      double mx = -std::numeric_limits<double>::infinity();
      for (uint32_t ki = k_start; ki < limit; ++ki) {
        double dot = 0.0;
        for (uint32_t d = 0; d < D; ++d) dot += q_at(h, qi, d) * kv_at(k, hk, ki, d);
        double s = dot * scale;
        if (cap > 0.0) s = cap * std::tanh(s / cap);
        scores[ki] = s;
        if (s > mx) mx = s;
      }
      double sum = 0.0;
      for (uint32_t ki = k_start; ki < limit; ++ki) {
        scores[ki] = std::exp(scores[ki] - mx);
        sum += scores[ki];
      }
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        if (k_start < limit && sum > 0.0) {
          for (uint32_t ki = k_start; ki < limit; ++ki) {
            acc += (scores[ki] / sum) * kv_at(v, hk, ki, d);
          }
        }
        const size_t oidx = (cfg.out_layout == KvLayout::NHD)
                                ? ((static_cast<size_t>(qi) * Hq + h) * D + d)
                                : ((static_cast<size_t>(h) * cfg.q_len + qi) * D + d);
        out[oidx] = acc;
      }
    }
  }
  return out;
}

// =============================================================================
// Section 1: Codegen JIT Ops + Cache Hit Check
// =============================================================================
void run_section1_codegen(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 1: L2 TPC-C Fusion Codegen + KernelCache ---\n");

  // 1a. SwiGLU on non-128-multiple width (inter=300) + warm cache hit check
  {
    const uint32_t rows = 128, inter = 300;
    std::vector<float> raw(static_cast<size_t>(rows) * inter * 2u), q_in;
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = det_val(100 + i, 2.0f);
    auto h_in = to_bf16_vec(raw, &q_in);
    auto d_in = dev.alloc_hbm(h_in.size() * 2u);
    auto d_out = dev.alloc_hbm(static_cast<size_t>(rows) * inter * 2u);
    dev.copy_h2d(d_in.addr(), h_in.data(), h_in.size() * 2u);

    swiglu(stream, cache, d_in.addr(), d_out.addr(), rows, inter, DType::BF16);
    const size_t cached_after_first = cache.memory_cache_size();
    swiglu(stream, cache, d_in.addr(), d_out.addr(), rows, inter, DType::BF16);
    stream.sync();
    if (cache.memory_cache_size() != cached_after_first) {
      fail_msg("swiglu cache hit", "memory_cache_size grew on repeat launch");
    }

    std::vector<uint16_t> h_out(static_cast<size_t>(rows) * inter);
    dev.copy_d2h(h_out.data(), d_out.addr(), h_out.size() * 2u);
    std::vector<double> ref(h_out.size());
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < inter; ++c) {
        const double g = q_in[static_cast<size_t>(r) * (2u * inter) + c];
        const double u = q_in[static_cast<size_t>(r) * (2u * inter) + inter + c];
        ref[static_cast<size_t>(r) * inter + c] = silu_f64(g) * u;
      }
    }
    verify_vec_close("Codegen SwiGLU BF16 (inter=300 tail)", from_bf16_vec(h_out), ref, 2e-2, 2e-2);
  }

  // 1b. GeGLU (tanh & erf) + SwiGLU-OAI
  {
    const uint32_t rows = 64, inter = 512;
    std::vector<float> raw(static_cast<size_t>(rows) * inter * 2u), q_in;
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = det_val(2000 + i, 3.0f);
    auto h_in = to_bf16_vec(raw, &q_in);
    auto d_in = dev.alloc_hbm(h_in.size() * 2u);
    auto d_out = dev.alloc_hbm(static_cast<size_t>(rows) * inter * 2u);
    dev.copy_h2d(d_in.addr(), h_in.data(), h_in.size() * 2u);

    for (bool approx : {true, false}) {
      geglu(stream, cache, d_in.addr(), d_out.addr(), rows, inter, DType::BF16, approx);
      stream.sync();
      std::vector<uint16_t> h_out(static_cast<size_t>(rows) * inter);
      dev.copy_d2h(h_out.data(), d_out.addr(), h_out.size() * 2u);
      std::vector<double> ref(h_out.size());
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < inter; ++c) {
          const double g = q_in[static_cast<size_t>(r) * (2u * inter) + c];
          const double u = q_in[static_cast<size_t>(r) * (2u * inter) + inter + c];
          ref[static_cast<size_t>(r) * inter + c] =
              (approx ? gelu_tanh_f64(g) : gelu_erf_f64(g)) * u;
        }
      }
      verify_vec_close(approx ? "Codegen GeGLU tanh BF16" : "Codegen GeGLU erf BF16",
                       from_bf16_vec(h_out), ref, 3e-2, 2e-2);
    }

    const float alpha = 1.702f, limit = 7.0f;
    swiglu_oai(stream, cache, d_in.addr(), d_out.addr(), rows, inter, alpha, limit, DType::BF16);
    stream.sync();
    std::vector<uint16_t> h_out(static_cast<size_t>(rows) * inter);
    dev.copy_d2h(h_out.data(), d_out.addr(), h_out.size() * 2u);
    std::vector<double> ref(h_out.size());
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < inter; ++c) {
        const double g = std::min(static_cast<double>(q_in[static_cast<size_t>(r) * (2u * inter) + c]),
                                  static_cast<double>(limit));
        const double u = std::clamp(static_cast<double>(q_in[static_cast<size_t>(r) * (2u * inter) + inter + c]),
                                    -static_cast<double>(limit), static_cast<double>(limit));
        ref[static_cast<size_t>(r) * inter + c] = (g / (1.0 + std::exp(-alpha * g))) * (u + 1.0);
      }
    }
    verify_vec_close("Codegen SwiGLU-OAI BF16", from_bf16_vec(h_out), ref, 3e-2, 2e-2);
  }

  // 1c. Bias + RowScale + ColScale + Residual Epilogue (FP32 -> BF16)
  {
    const uint32_t rows = 64, cols = 384;
    std::vector<float> x(rows * cols), rs(rows), cs(cols), bias_raw(cols), res_raw(rows * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = det_val(5000 + i, 10.0f);
    for (size_t i = 0; i < rs.size(); ++i) rs[i] = 0.05f + std::fabs(det_val(6000 + i, 0.2f));
    for (size_t i = 0; i < cs.size(); ++i) cs[i] = 0.05f + std::fabs(det_val(7000 + i, 0.2f));
    for (size_t i = 0; i < bias_raw.size(); ++i) bias_raw[i] = det_val(8000 + i, 0.5f);
    for (size_t i = 0; i < res_raw.size(); ++i) res_raw[i] = det_val(9000 + i, 1.0f);

    std::vector<float> bias_q, res_q;
    auto h_bias = to_bf16_vec(bias_raw, &bias_q);
    auto h_res = to_bf16_vec(res_raw, &res_q);

    auto d_x = dev.alloc_hbm(x.size() * 4u);
    auto d_rs = dev.alloc_hbm(rs.size() * 4u);
    auto d_cs = dev.alloc_hbm(cs.size() * 4u);
    auto d_bias = dev.alloc_hbm(h_bias.size() * 2u);
    auto d_res = dev.alloc_hbm(h_res.size() * 2u);
    auto d_out = dev.alloc_hbm(rows * cols * 2u);

    dev.copy_h2d(d_x.addr(), x.data(), x.size() * 4u);
    dev.copy_h2d(d_rs.addr(), rs.data(), rs.size() * 4u);
    dev.copy_h2d(d_cs.addr(), cs.data(), cs.size() * 4u);
    dev.copy_h2d(d_bias.addr(), h_bias.data(), h_bias.size() * 2u);
    dev.copy_h2d(d_res.addr(), h_res.data(), h_res.size() * 2u);

    bias_scale_residual_epilogue(stream, cache, d_x.addr(), d_rs.addr(), d_cs.addr(),
                                 d_bias.addr(), d_res.addr(), d_out.addr(),
                                 rows, cols, DType::FP32, DType::BF16, DType::BF16);
    stream.sync();

    std::vector<uint16_t> h_out(rows * cols);
    dev.copy_d2h(h_out.data(), d_out.addr(), h_out.size() * 2u);
    std::vector<double> ref(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t i = static_cast<size_t>(r) * cols + c;
        ref[i] = static_cast<double>(x[i]) * rs[r] * cs[c] + bias_q[c] + res_q[i];
      }
    }
    verify_vec_close("Codegen Epilogue (RS+CS+Bias+Res)", from_bf16_vec(h_out), ref, 2e-2, 2e-2);
  }

  // 1c-gate. Fused gated_mul_add (2D sigmoid gate + RowVec scalar gate with fused residual)
  {
    const uint32_t rows = 32, cols = 300;
    std::vector<float> rx(rows * cols), rg2d(rows * cols), rg1d(rows), rres(rows * cols);
    std::vector<float> qx, qg2d, qres;
    for (size_t i = 0; i < rx.size(); ++i) {
      rx[i] = det_val(9100 + i, 2.0f);
      rg2d[i] = det_val(9200 + i, 3.0f);
      rres[i] = det_val(9300 + i, 1.5f);
    }
    for (size_t i = 0; i < rg1d.size(); ++i) rg1d[i] = det_val(9400 + i, 2.5f);
    auto hx = to_bf16_vec(rx, &qx);
    auto hg2d = to_bf16_vec(rg2d, &qg2d);
    auto hres = to_bf16_vec(rres, &qres);

    auto dx = dev.alloc_hbm(hx.size() * 2u);
    auto dg2d = dev.alloc_hbm(hg2d.size() * 2u);
    auto dg1d = dev.alloc_hbm(rg1d.size() * 4u);
    auto dres = dev.alloc_hbm(hres.size() * 2u);
    auto dout = dev.alloc_hbm(hx.size() * 2u);
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
    dev.copy_h2d(dg2d.addr(), hg2d.data(), hg2d.size() * 2u);
    dev.copy_h2d(dg1d.addr(), rg1d.data(), rg1d.size() * 4u);
    dev.copy_h2d(dres.addr(), hres.data(), hres.size() * 2u);

    gated_mul_add(stream, cache, dx.addr(), dg2d.addr(), AddrRef{}, dout.addr(),
                  rows, cols, /*sigmoid_gate=*/true, /*gate_is_row_scalar=*/false,
                  DType::BF16, DType::BF16);
    stream.sync();
    std::vector<uint16_t> ho2d(rows * cols);
    dev.copy_d2h(ho2d.data(), dout.addr(), ho2d.size() * 2u);
    std::vector<double> ref2d(rows * cols);
    for (size_t i = 0; i < ref2d.size(); ++i) {
      ref2d[i] = static_cast<double>(qx[i]) / (1.0 + std::exp(-static_cast<double>(qg2d[i])));
    }
    verify_vec_close("Codegen gated_mul_add (2D sigmoid)", from_bf16_vec(ho2d), ref2d, 2e-2, 2e-2);

    gated_mul_add(stream, cache, dx.addr(), dg1d.addr(), dres.addr(), dout.addr(),
                  rows, cols, /*sigmoid_gate=*/true, /*gate_is_row_scalar=*/true,
                  DType::BF16, DType::FP32);
    stream.sync();
    std::vector<uint16_t> horow(rows * cols);
    dev.copy_d2h(horow.data(), dout.addr(), horow.size() * 2u);
    std::vector<double> refrow(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(rg1d[r])));
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t i = static_cast<size_t>(r) * cols + c;
        refrow[i] = static_cast<double>(qx[i]) * g + static_cast<double>(qres[i]);
      }
    }
    verify_vec_close("Codegen gated_mul_add (RowVec+res)", from_bf16_vec(horow), refrow, 2e-2, 2e-2);
  }

  // 1d. 2-stage RowReduce: RowSoftmax (non-128-multiple cols=300)
  {
    const uint32_t rows = 64, cols = 300;
    std::vector<float> raw(rows * cols), q_in;
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = det_val(11000 + i, 4.0f);
    auto h_in = to_bf16_vec(raw, &q_in);
    auto d_in = dev.alloc_hbm(h_in.size() * 2u);
    auto d_out = dev.alloc_hbm(rows * cols * 4u);
    dev.copy_h2d(d_in.addr(), h_in.data(), h_in.size() * 2u);

    row_softmax(stream, cache, d_in.addr(), d_out.addr(), rows, cols, DType::BF16, DType::FP32);
    stream.sync();

    std::vector<float> h_out(rows * cols);
    dev.copy_d2h(h_out.data(), d_out.addr(), h_out.size() * 4u);
    std::vector<double> ref(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      double mx = -1e30;
      for (uint32_t c = 0; c < cols; ++c) mx = std::max(mx, static_cast<double>(q_in[r * cols + c]));
      double sum = 0.0;
      for (uint32_t c = 0; c < cols; ++c) {
        ref[r * cols + c] = std::exp(static_cast<double>(q_in[r * cols + c]) - mx);
        sum += ref[r * cols + c];
      }
      for (uint32_t c = 0; c < cols; ++c) ref[r * cols + c] /= sum;
    }
    verify_vec_close("Codegen RowSoftmax (cols=300 tail)", h_out, ref, 1e-5, 1e-4);
  }

  // 1e. Single-kernel 2-stage RowReduce: Fused RMSNorm + Dynamic FP8 Row Quantize
  {
    const uint32_t rows = 64, cols = 512;
    const float eps = 1e-6f, fp8_max = 240.0f;
    std::vector<float> raw(rows * cols), g_raw(cols), q_x, q_g;
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = det_val(12000 + i, 2.5f);
    for (uint32_t c = 0; c < cols; ++c) raw[c] = 0.0f;  // Row 0 all zeros -> 0-NaN guard!
    for (size_t i = 0; i < g_raw.size(); ++i) g_raw[i] = 1.0f + det_val(13000 + i, 0.3f);

    auto h_x = to_bf16_vec(raw, &q_x);
    auto h_g = to_bf16_vec(g_raw, &q_g);
    auto d_x = dev.alloc_hbm(h_x.size() * 2u);
    auto d_g = dev.alloc_hbm(h_g.size() * 2u);
    auto d_q = dev.alloc_hbm(rows * cols);
    auto d_sc = dev.alloc_hbm(rows * 4u);
    dev.copy_h2d(d_x.addr(), h_x.data(), h_x.size() * 2u);
    dev.copy_h2d(d_g.addr(), h_g.data(), h_g.size() * 2u);

    rms_norm_fp8_quant(stream, cache, d_x.addr(), d_g.addr(), d_q.addr(), d_sc.addr(),
                       rows, cols, eps, 0.0f, fp8_max);
    stream.sync();

    std::vector<uint8_t> h_q(rows * cols);
    std::vector<float> h_sc(rows);
    dev.copy_d2h(h_q.data(), d_q.addr(), h_q.size());
    dev.copy_d2h(h_sc.data(), d_sc.addr(), h_sc.size() * 4u);

    std::vector<float> got_dequant(rows * cols);
    std::vector<double> ref_norm(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (uint32_t c = 0; c < cols; ++c) {
        const double xv = q_x[r * cols + c];
        ss += xv * xv;
      }
      const double inv = 1.0 / std::sqrt(ss / cols + eps);
      for (uint32_t c = 0; c < cols; ++c) {
        ref_norm[r * cols + c] = q_x[r * cols + c] * inv * q_g[c];
        got_dequant[r * cols + c] = fp8_143_to_f32(h_q[r * cols + c], 7) * h_sc[r];
      }
    }
    verify_vec_close("Codegen Fused RMSNorm+FP8RowQuant", got_dequant, ref_norm, 0.12, 0.10);
  }

  // 1e-range. Extreme-magnitude finite counterexamples for rms_norm_fp8_quant:
  //   (a) Overflow guard: x=4.0, gamma=2^126 -> x*gamma would overflow to +Inf,
  //       whereas contract order (x*inv_rms)*gamma = 1.0*2^126 gives finite
  //       row_scale = 2^126/240 and out_fp8 = 0x77 (240.0).
  //   (b) Underflow guard: x=2^-40, gamma=2^-88 (eps=0) -> x*gamma = 2^-128
  //       flushes to 0 under VPU DAZ/FTZ, whereas contract order gives
  //       norm = 2^-88, row_scale = 2^-88/240 > 1e-30, and out_fp8 = 0x77.
  {
    constexpr uint32_t rows = 8;
    constexpr uint32_t cols = 256;
    struct RangeCase {
      const char* label;
      float x_val;
      float g_val;
      float eps;
    };
    const RangeCase cases[] = {
        {"1e-range(overflow x=4, g=2^126)", 4.0f, std::ldexp(1.0f, 126), 1e-6f},
        {"1e-range(underflow x=2^-40, g=2^-88)", std::ldexp(1.0f, -40),
         std::ldexp(1.0f, -88), 0.0f},
    };
    auto d_x = dev.alloc_hbm(rows * cols * 2);
    auto d_g = dev.alloc_hbm(cols * 2);
    auto d_q = dev.alloc_hbm(rows * cols);
    auto d_sc = dev.alloc_hbm(rows * 4);

    for (const auto& tc : cases) {
      std::vector<uint16_t> h_x(rows * cols, f32_to_bf16(tc.x_val));
      std::vector<uint16_t> h_g(cols, f32_to_bf16(tc.g_val));
      dev.copy_h2d(d_x.addr(), h_x.data(), h_x.size() * 2);
      dev.copy_h2d(d_g.addr(), h_g.data(), h_g.size() * 2);

      rms_norm_fp8_quant(stream, cache, d_x.addr(), d_g.addr(),
                         d_q.addr(), d_sc.addr(), rows, cols, tc.eps);
      stream.sync();

      std::vector<uint8_t> h_q(rows * cols, 0);
      std::vector<float> h_sc(rows, 0.0f);
      dev.copy_d2h(h_q.data(), d_q.addr(), h_q.size());
      dev.copy_d2h(h_sc.data(), d_sc.addr(), h_sc.size() * 4);

      const double expected_norm =
          static_cast<double>(bf16_to_f32(h_x[0])) /
          std::sqrt(static_cast<double>(bf16_to_f32(h_x[0])) *
                        static_cast<double>(bf16_to_f32(h_x[0])) +
                    static_cast<double>(tc.eps)) *
          static_cast<double>(bf16_to_f32(h_g[0]));
      const double expected_scale = expected_norm / 240.0;

      bool ok = true;
      double max_rel = 0.0;
      for (uint32_t r = 0; r < rows; ++r) {
        if (!std::isfinite(h_sc[r])) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "row %u non-finite scale=%g", r, h_sc[r]);
          fail_msg(tc.label, buf);
          ok = false;
          break;
        }
        const double rel = std::abs(static_cast<double>(h_sc[r]) - expected_scale) / expected_scale;
        max_rel = std::max(max_rel, rel);
      }
      if (ok && max_rel > 1e-3) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "scale rel err=%.3e got=%g expected=%g",
                      max_rel, h_sc[0], expected_scale);
        fail_msg(tc.label, buf);
        ok = false;
      }
      uint32_t bad_bytes = 0;
      for (uint8_t b : h_q) {
        if (b != 0x77u) ++bad_bytes;
      }
      if (ok && bad_bytes != 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%u/%zu bytes != 0x77 (first=0x%02x)",
                      bad_bytes, h_q.size(), h_q[0]);
        fail_msg(tc.label, buf);
        ok = false;
      }
      if (ok) {
        std::printf("  [PASS] %-44s (scale=%.4e, rel=%.2e, all 0x77)\n",
                    tc.label, h_sc[0], max_rel);
      }
    }
  }

  // 1f. Byte-exact FP8_143 single-rounding check (no FP32->BF16->FP8 double rounding!)
  {
    PointwiseBuilder pb("test06_fp8_single_round");
    Val x = pb.input(DType::FP32);
    pb.output(x, DType::FP8_143);
    const auto spec = pb.build();

    struct Fp8Case {
      float input;
      uint8_t expected;
      const char* desc;
    };
    const std::vector<Fp8Case> cases = {
        {1.064453125f, 0x39u, "1.064453125 -> 1.125 (single-round, NOT 1.0)"},
        {1.0625f, 0x38u, "1.0625 -> 1.0 (RHNE tie to even)"},
        {1.1875f, 0x3au, "1.1875 -> 1.25 (RHNE tie to even)"},
        {1.185546875f, 0x39u, "1.185546875 -> 1.125"},
        {-1.064453125f, 0xb9u, "-1.064453125 -> -1.125"},
        {0.0f, 0x00u, "+0.0 -> 0x00"},
        {-0.0f, 0x00u, "-0.0 -> 0x00 (canonical, NOT 0x80 NaN)"},
        {0.0009765625f, 0x00u, "0.5*2^-9 -> 0x00 (subnormal tie to even)"},
        {0.0029296875f, 0x02u, "1.5*2^-9 -> 0x02 (subnormal tie to even)"},
        {0.0146484375f, 0x08u, "7.5*2^-9 -> 0x08 (subnormal->normal tie)"},
        {232.0f, 0x76u, "232.0 -> 224.0 (RHNE tie to even)"},
        {232.0625f, 0x77u, "232.0625 -> 240.0"},
        {240.0f, 0x77u, "240.0 -> 0x77 (max finite)"},
        {300.0f, 0x77u, "300.0 -> 0x77 (clamped)"},
        {-300.0f, 0xf7u, "-300.0 -> 0xf7 (clamped neg)"},
        {std::numeric_limits<float>::quiet_NaN(), 0x7fu, "NaN -> 0x7f (Gaudi2 IEEE-143 qNaN)"},
    };

    constexpr uint32_t cols = 128;
    std::vector<float> h_in(cols, 0.0f);
    for (size_t i = 0; i < cases.size(); ++i) h_in[i] = cases[i].input;
    auto d_in = dev.alloc_hbm(cols * 4u);
    auto d_out = dev.alloc_hbm(cols);
    dev.copy_h2d(d_in.addr(), h_in.data(), cols * 4u);

    launch_pointwise(stream, cache, spec,
                     {TensorDesc::read(d_in.addr(), DType::FP32, {cols, 1u})},
                     {TensorDesc::write(d_out.addr(), DType::FP8_143, {cols, 1u})},
                     1u, cols);
    stream.sync();

    std::vector<uint8_t> h_out(cols, 0);
    dev.copy_d2h(h_out.data(), d_out.addr(), cols);
    bool all_exact = true;
    for (size_t i = 0; i < cases.size(); ++i) {
      if (h_out[i] != cases[i].expected) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "case[%zu] (%s): got=0x%02x expected=0x%02x",
                      i, cases[i].desc, h_out[i], cases[i].expected);
        fail_msg("1f. Codegen FP8_143 byte-exact rounding", buf);
        all_exact = false;
      }
    }
    if (all_exact) {
      std::printf("  [PASS] %-44s (%zu/16 midpoint/subnormal/NaN codes exact)\n",
                  "1f. Codegen FP8_143 byte-exact rounding", cases.size());
    }
  }

  // 1f-dual. Dual FP8_143 outputs (4x192 & 4x320) with 0x7f qNaN sentinel prefill:
  //          guards tile-major ST_PARTIAL_REG setup so Tile-1 tail never clobbers Tile-0
  //          full-width writes on subsequent FP8_143 outputs.
  {
    PointwiseBuilder pb("test06_dual_fp8_outputs");
    Val x = pb.input(DType::FP32, Broadcast::Full2D);
    pb.output(x, DType::FP8_143);
    pb.output(pb.neg(x), DType::FP8_143);
    const auto spec = pb.build();

    bool all_ok = true;
    for (uint32_t cols : {192u, 320u}) {
      const uint32_t rows = 4u;
      const size_t n = static_cast<size_t>(rows) * cols;
      std::vector<float> h_in(n, 1.0f);
      std::vector<uint8_t> sentinel(n, 0x7fu);
      auto d_in = dev.alloc_hbm(n * 4u);
      auto d_pos = dev.alloc_hbm(n);
      auto d_neg = dev.alloc_hbm(n);
      dev.copy_h2d(d_in.addr(), h_in.data(), n * 4u);
      dev.copy_h2d(d_pos.addr(), sentinel.data(), n);
      dev.copy_h2d(d_neg.addr(), sentinel.data(), n);

      launch_pointwise(stream, cache, spec,
                       std::vector<AddrRef>{d_in.addr()},
                       std::vector<AddrRef>{d_pos.addr(), d_neg.addr()},
                       rows, cols);
      stream.sync();

      std::vector<uint8_t> h_pos(n, 0u), h_neg(n, 0u);
      dev.copy_d2h(h_pos.data(), d_pos.addr(), n);
      dev.copy_d2h(h_neg.data(), d_neg.addr(), n);
      size_t bad_pos = 0, bad_neg = 0;
      for (size_t i = 0; i < n; ++i) {
        if (h_pos[i] != 0x38u) ++bad_pos;  // +1.0 in IEEE FP8_143
        if (h_neg[i] != 0xb8u) ++bad_neg;  // -1.0 in IEEE FP8_143
      }
      if (bad_pos != 0 || bad_neg != 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "4x%u: bad_pos=%zu bad_neg=%zu (of %zu)",
                      cols, bad_pos, bad_neg, n);
        fail_msg("1f-dual. Codegen dual FP8_143 outputs", buf);
        all_ok = false;
      }
    }
    if (all_ok) {
      std::printf("  [PASS] %-44s (4x192 & 4x320 full-buf 0x38/0xb8 exact, 0 leaked 0x7f)\n",
                  "1f-dual. Codegen dual FP8_143 outputs");
    }
  }

  // 1f-vlm-red. 8-reduction RowReduce forcing VLM-backed accumulators under 2x unroll:
  //             even after cold row scalars are evicted to VLM first, 8 reductions
  //             require 16 accumulator slots while 14 fit in VRF (32 - 4 rmasks - 14 headroom),
  //             so reduction 7 spills to VLM. Verifies Tile-1 predication (`SP1 = c+128 < cols_full`)
  //             holds identically for both VRF and VLM accumulators across single-tile (128),
  //             multi-iter odd-tile (384), and masked-tail (400) widths via normal launch_row_reduce.
  {
    constexpr int kNumReds = 8;
    RowReduceBuilder rb("test06_vlm_acc_8red");
    Val x = rb.input(DType::FP32, Broadcast::Full2D);
    Val b0 = rb.add(rb.scalar_f32(), rb.constant(1.0f));  // 10 + 1 = 11
    float per_elem[kNumReds];
    for (int k = 0; k < kNumReds; ++k) {
      Val bk = (k == 0) ? b0 : rb.add(b0, rb.constant(static_cast<float>(k * 2)));
      Val rk = rb.reduce_sum(rb.add(x, bk));
      rb.output_row_scalar(rk, DType::FP32);
      per_elem[k] = 12.0f + static_cast<float>(k * 2);
    }
    const auto spec = rb.build();

    bool all_ok = true;
    for (uint32_t cols : {128u, 384u, 400u}) {
      std::vector<float> h_in(cols, 1.0f);
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      auto d_in = dev.alloc_hbm(static_cast<size_t>(cols) * 4u);
      dev.copy_h2d(d_in.addr(), h_in.data(), static_cast<size_t>(cols) * 4u);
      std::vector<Buffer> d_outs;
      std::vector<AddrRef> out_addrs;
      for (int k = 0; k < kNumReds; ++k) {
        d_outs.push_back(dev.alloc_hbm(256u));  // 256B-aligned row scalar output
        dev.copy_h2d(d_outs.back().addr(), &qnan, 4u);
        out_addrs.push_back(d_outs.back().addr());
      }

      launch_row_reduce(stream, cache, spec,
                        std::vector<AddrRef>{d_in.addr()}, out_addrs,
                        1u, cols, {SrfArg::f32(10.0f)});
      stream.sync();

      for (int k = 0; k < kNumReds; ++k) {
        float got = 0.0f;
        dev.copy_d2h(&got, d_outs[static_cast<size_t>(k)].addr(), 4u);
        const float expected = static_cast<float>(cols) * per_elem[k];
        if (!(got == expected)) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "1x%u out[%d]: got=%g expected=%g",
                        cols, k, got, expected);
          fail_msg("1f-vlm-red. VLM-backed 8-reduction predication", buf);
          all_ok = false;
        }
      }
    }
    if (all_ok) {
      std::printf("  [PASS] %-44s (1x128/384/400 all 8 VRF+VLM reductions exact)\n",
                  "1f-vlm-red. VLM-backed 8-reduction predication");
    }
  }

  // 1g. Codegen sqrt, full-range bit-level rcp (incl. +/-0, subnormal 2^-127, 2^127, Inf, NaN)
  //     and approximate div special-value semantics on Mod 2.
  {
    PointwiseBuilder pb("test06_sqrt_rcp_div");
    Val a = pb.input(DType::FP32);
    Val x = pb.input(DType::FP32);
    pb.output(pb.sqrt(x), DType::FP32);
    pb.output(pb.rcp(x), DType::FP32);
    pb.output(pb.div(a, x), DType::FP32);
    const auto spec = pb.build();

    auto u2f = [](uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; };
    auto f2u = [](float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };

    constexpr uint32_t cols = 128;
    std::vector<float> h_a(cols, 1.0f);
    std::vector<float> h_in(cols, 1.0f);
    h_in[0]  = -1.0f;                                        // sqrt=NaN
    h_in[1]  = -0.001f;                                      // sqrt=NaN
    h_in[2]  = +0.0f;          h_a[2] = 0.0f;                // sqrt=+0, rcp=+Inf, div(0,0)=NaN
    h_in[3]  = -0.0f;          h_a[3] = 1.0f;                // rcp=-Inf, div(1,-0)=-Inf
    h_in[4]  = 4.0f;           h_a[4] = 1.0f;                // sqrt=2, rcp=0.25, div=0.25
    h_in[5]  = std::numeric_limits<float>::infinity();       // sqrt=+Inf, rcp=+0.0
    h_in[6]  = -std::numeric_limits<float>::infinity();      // rcp=-0.0
    h_in[7]  = std::numeric_limits<float>::quiet_NaN();      // sqrt=NaN, rcp=NaN, div=NaN
    h_in[8]  = -2.0f;          h_a[8] = 6.0f;                // rcp=-0.5, div=-3.0
    h_in[9]  = u2f(0x00400000u);                             // 2^-127 (subnormal) -> rcp = 2^127 (0x7F000000) exact!
    h_in[10] = u2f(0x00200000u);                             // 2^-128 (subnormal) -> rcp = +Inf exact!
    h_in[11] = u2f(0x00300000u);                             // 1.5 * 2^-128 (subnormal) -> rcp = (2/3)*2^128 finite!
    h_in[12] = u2f(0x7F000000u);                             // 2^127 -> rcp = 2^-127 (0x00400000) subnormal exact!
    h_in[13] = +0.0f;          h_a[13] = 1.0f;               // div(1,+0)=+Inf

    auto d_a  = dev.alloc_hbm(cols * 4u);
    auto d_in = dev.alloc_hbm(cols * 4u);
    auto d_sq = dev.alloc_hbm(cols * 4u);
    auto d_rc = dev.alloc_hbm(cols * 4u);
    auto d_dv = dev.alloc_hbm(cols * 4u);
    dev.copy_h2d(d_a.addr(), h_a.data(), cols * 4u);
    dev.copy_h2d(d_in.addr(), h_in.data(), cols * 4u);

    launch_pointwise(stream, cache, spec,
                     {TensorDesc::read(d_a.addr(), DType::FP32, {cols, 1u}),
                      TensorDesc::read(d_in.addr(), DType::FP32, {cols, 1u})},
                     {TensorDesc::write(d_sq.addr(), DType::FP32, {cols, 1u}),
                      TensorDesc::write(d_rc.addr(), DType::FP32, {cols, 1u}),
                      TensorDesc::write(d_dv.addr(), DType::FP32, {cols, 1u})},
                     1u, cols);
    stream.sync();

    std::vector<float> sq(cols), rc(cols), dv(cols);
    dev.copy_d2h(sq.data(), d_sq.addr(), cols * 4u);
    dev.copy_d2h(rc.data(), d_rc.addr(), cols * 4u);
    dev.copy_d2h(dv.data(), d_dv.addr(), cols * 4u);

    const double ref_sub11 = 1.0 / static_cast<double>(u2f(0x00300000u));
    const bool ok =
        std::isnan(sq[0]) && std::isnan(sq[1]) && (sq[2] == 0.0f) &&
        (std::fabs(sq[4] - 2.0f) < 1e-5f) &&
        (std::isinf(sq[5]) && sq[5] > 0.0f) && std::isnan(sq[7]) &&
        (f2u(rc[2]) == 0x7f800000u) &&                       // rcp(+0.0) == +Inf
        (f2u(rc[3]) == 0xff800000u) &&                       // rcp(-0.0) == -Inf
        (std::fabs(rc[4] - 0.25f) < 1e-6f) &&
        (f2u(rc[5]) == 0x00000000u) &&                       // rcp(+Inf) == +0.0
        (f2u(rc[6]) == 0x80000000u) &&                       // rcp(-Inf) == -0.0
        std::isnan(rc[7]) &&
        (std::fabs(rc[8] - (-0.5f)) < 1e-6f) &&
        (f2u(rc[9]) == 0x7F000000u) &&                       // rcp(2^-127) == 2^127 bit-exact
        (f2u(rc[10]) == 0x7F800000u) &&                      // rcp(2^-128) == +Inf bit-exact
        (std::isfinite(rc[11]) && std::fabs(rc[11] - ref_sub11) / ref_sub11 < 1e-6) &&
        (f2u(rc[12]) == 0x00400000u) &&                      // rcp(2^127) == 2^-127 subnormal bit-exact
        std::isnan(dv[2]) &&                                 // div(0, 0) == NaN
        (std::isinf(dv[3]) && dv[3] < 0.0f) &&               // div(1, -0) == -Inf
        (std::isinf(dv[13]) && dv[13] > 0.0f) &&             // div(1, +0) == +Inf
        (std::fabs(dv[8] - (-3.0f)) < 1e-5f);
    if (ok) {
      std::printf("  [PASS] %-44s (+/-0->Inf, 2^-127<->2^127 exact, 0/0=NaN)\n",
                  "1g. Codegen sqrt & full-range rcp/div");
    } else {
      char buf[320];
      std::snprintf(buf, sizeof(buf),
                    "rc[2]=0x%08x rc[3]=0x%08x rc[9]=0x%08x rc[10]=0x%08x rc[11]=%g rc[12]=0x%08x dv[2]=%g dv[3]=%g dv[13]=%g",
                    f2u(rc[2]), f2u(rc[3]), f2u(rc[9]), f2u(rc[10]), rc[11], f2u(rc[12]),
                    dv[2], dv[3], dv[13]);
      fail_msg("1g. Codegen sqrt & full-range rcp/div", buf);
    }
  }

  // 1g-sincos. Pure-VLIW 0-LUT sin & cos accuracy across [-262144, +262144] + IEEE specials
  {
    PointwiseBuilder pb("test06_sincos");
    Val x = pb.input(DType::FP32);
    pb.output(pb.sin(x), DType::FP32);
    pb.output(pb.cos(x), DType::FP32);
    const auto spec = pb.build();

    auto f2u = [](float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
    constexpr uint32_t cols = 512;
    std::vector<float> h_in(cols, 0.0f);
    h_in[0] = +0.0f;
    h_in[1] = -0.0f;
    h_in[2] = 1.5707963268f;                                // +pi/2
    h_in[3] = -1.5707963268f;                               // -pi/2
    h_in[4] = 3.1415926536f;                                // +pi
    h_in[5] = -3.1415926536f;                               // -pi
    h_in[6] = std::numeric_limits<float>::infinity();       // +Inf -> qNaN
    h_in[7] = -std::numeric_limits<float>::infinity();      // -Inf -> qNaN
    h_in[8] = std::numeric_limits<float>::quiet_NaN();      // NaN  -> NaN
    for (uint32_t i = 9; i < cols; ++i) {
      // Cover dense [-20, 20] + large RoPE angles up to +/-262144
      if (i < 256) {
        h_in[i] = -20.0f + 40.0f * static_cast<float>(i - 9) / 246.0f;
      } else {
        const float sign = (i & 1u) ? -1.0f : 1.0f;
        const float pos = static_cast<float>(i - 255) * 1024.0f + 0.314159f * static_cast<float>(i);
        h_in[i] = sign * pos;
      }
    }

    auto d_in = dev.alloc_hbm(cols * 4u);
    auto d_sin = dev.alloc_hbm(cols * 4u);
    auto d_cos = dev.alloc_hbm(cols * 4u);
    dev.copy_h2d(d_in.addr(), h_in.data(), cols * 4u);

    launch_pointwise(stream, cache, spec,
                     {TensorDesc::read(d_in.addr(), DType::FP32, {cols, 1u})},
                     {TensorDesc::write(d_sin.addr(), DType::FP32, {cols, 1u}),
                      TensorDesc::write(d_cos.addr(), DType::FP32, {cols, 1u})},
                     1u, cols);
    stream.sync();

    std::vector<float> got_sin(cols), got_cos(cols);
    dev.copy_d2h(got_sin.data(), d_sin.addr(), cols * 4u);
    dev.copy_d2h(got_cos.data(), d_cos.addr(), cols * 4u);

    bool ok = (f2u(got_sin[0]) == 0x00000000u) && (f2u(got_sin[1]) == 0x80000000u) &&
              (got_cos[0] == 1.0f) && (got_cos[1] == 1.0f) &&
              std::isnan(got_sin[6]) && std::isnan(got_cos[6]) &&
              std::isnan(got_sin[7]) && std::isnan(got_cos[7]) &&
              std::isnan(got_sin[8]) && std::isnan(got_cos[8]);
    double max_sin_err = 0.0, max_cos_err = 0.0;
    uint32_t worst_idx = 0;
    for (uint32_t i = 2; i < cols; ++i) {
      if (i >= 6 && i <= 8) continue;
      const double ref_s = std::sin(static_cast<double>(h_in[i]));
      const double ref_c = std::cos(static_cast<double>(h_in[i]));
      const double es = std::fabs(static_cast<double>(got_sin[i]) - ref_s);
      const double ec = std::fabs(static_cast<double>(got_cos[i]) - ref_c);
      if (es > max_sin_err) { max_sin_err = es; worst_idx = i; }
      if (ec > max_cos_err) { max_cos_err = ec; worst_idx = i; }
      if (!std::isfinite(got_sin[i]) || !std::isfinite(got_cos[i]) || es > 1e-5 || ec > 1e-5) {
        ok = false;
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s ([-262K..+262K] max_sin=%.2e max_cos=%.2e, -0/Inf/NaN exact)\n",
                  "1g-sincos. Pure-VLIW 0-LUT sin/cos", max_sin_err, max_cos_err);
    } else {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "worst idx=%u x=%g max_sin=%.3e max_cos=%.3e sin0=0x%08x sin1=0x%08x",
                    worst_idx, h_in[worst_idx], max_sin_err, max_cos_err,
                    f2u(got_sin[0]), f2u(got_sin[1]));
      fail_msg("1g-sincos. Pure-VLIW 0-LUT sin/cos", buf);
    }
  }

  // 1h. Content-addressed JIT TOCTOU anti-poisoning & hot-path immutability on Mod 2:
  //     Construct c1 while header=2.0 -> mutate header=3.5 BEFORE cold compile -> c1 publishes
  //     under hash(3.5) and returns 3.5x -> restore header=2.0 -> fresh c2 sharing SAME disk
  //     cache dir MUST compile/return 2.0x (NOT poisoned 3.5x!) -> mutate to 5.0 AFTER c2 loaded
  //     -> c2 hot path reuses immutable loaded 2.0x with zero recompile!
  {
    ScopedTempDir jit_dir("gaudirt_test06_hermetic_jit");
    ScopedTempDir hdr_dir("gaudirt_test06_hermetic_hdr");
    namespace fs = std::filesystem;
    const fs::path src_inc = cache.options().include_dir;
    for (const auto& entry : fs::directory_iterator(src_inc)) {
      if (entry.is_regular_file()) {
        fs::copy_file(entry.path(), fs::path(hdr_dir.path) / entry.path().filename(),
                      fs::copy_options::overwrite_existing);
      }
    }

    auto write_test_header = [&](float factor) {
      char line[96];
      std::snprintf(line, sizeof(line), "#define GAUDIRT_HERMETIC_FACTOR %.6ff\n", factor);
      std::ofstream ofs(fs::path(hdr_dir.path) / "hermetic_probe.h");
      ofs << line;
    };

    const std::string kProbeSrc =
        "#include \"tpc_math_safe.h\"\n"
        "#include \"hermetic_probe.h\"\n"
        "void main(tensor in0, tensor out0) {\n"
        "  int5 coord = {0, 0, 0, 0, 0};\n"
        "  float64 x = v_f32_ld_tnsr_b(coord, in0);\n"
        "  float64 y = x * GAUDIRT_HERMETIC_FACTOR;\n"
        "  v_f32_st_tnsr(coord, out0, y);\n"
        "}\n";

    constexpr uint32_t cols = 64;
    std::vector<float> h_in(cols);
    for (uint32_t i = 0; i < cols; ++i) h_in[i] = 1.0f + 0.25f * static_cast<float>(i);
    auto d_in = dev.alloc_hbm(cols * 4u);
    auto d_out = dev.alloc_hbm(cols * 4u);
    dev.copy_h2d(d_in.addr(), h_in.data(), cols * 4u);

    auto run_kern = [&](const TpcKernel& kern) -> std::vector<float> {
      TpcLaunchParams lp{};
      lp.grid = {1u, 1u, 1u, 1u, 1u};
      lp.box = {1u, 1u, 1u, 1u, 1u};
      stream.tpc(kern,
                 {TensorDesc::read(d_in.addr(), DType::FP32, {cols}),
                  TensorDesc::write(d_out.addr(), DType::FP32, {cols})},
                 lp);
      stream.sync();
      std::vector<float> got(cols);
      dev.copy_d2h(got.data(), d_out.addr(), cols * 4u);
      return got;
    };

    KernelCacheOptions ko = cache.options();
    ko.jit_cache_dir = jit_dir.path;
    ko.include_dir = hdr_dir.path;

    // Step 1: Construct c1 with header=2.0, then mutate disk header=3.5 BEFORE first compile!
    write_test_header(2.0f);
    KernelCache c1(dev, ko);
    write_test_header(3.5f);
    const std::string h_35 = c1.compute_hash("toctou_probe", kProbeSrc);
    const auto y_c1 = run_kern(c1.compile_or_get("toctou_probe", kProbeSrc));

    // Step 2: Restore disk header=2.0 and construct fresh c2 sharing the SAME jit_cache_dir!
    write_test_header(2.0f);
    KernelCache c2(dev, ko);
    const std::string h_20 = c2.compute_hash("toctou_probe", kProbeSrc);
    const auto y_c2 = run_kern(c2.compile_or_get("toctou_probe", kProbeSrc));

    // Step 3: Mutate header=5.0 AFTER c2 loaded; hot memory hit on c2 MUST remain immutable 2.0x!
    const size_t sz_before = c2.memory_cache_size();
    write_test_header(5.0f);
    const auto y_c2_hot = run_kern(c2.compile_or_get("toctou_probe", kProbeSrc));

    std::vector<double> r20(cols), r35(cols);
    for (uint32_t i = 0; i < cols; ++i) {
      r20[i] = static_cast<double>(h_in[i]) * 2.0;
      r35[i] = static_cast<double>(h_in[i]) * 3.5;
    }
    if (h_20 == h_35) {
      fail_msg("1h. Content-addressed JIT TOCTOU guard", "hash did not change after header edit");
    } else if (c2.memory_cache_size() != sz_before) {
      fail_msg("1h. Content-addressed JIT TOCTOU guard", "hot path grew memory cache");
    } else if (verify_vec_close("1h. TOCTOU c1 post-ctor edit (3.5x)", y_c1, r35, 1e-5, 1e-5) &&
               verify_vec_close("1h. TOCTOU c2 restored disk (2.0x)", y_c2, r20, 1e-5, 1e-5) &&
               verify_vec_close("1h. Hot-path immutable hit (2.0x)", y_c2_hot, r20, 1e-5, 1e-5)) {
      std::printf("  [PASS] %-44s (h_20=%.10s != h_35=%.10s, 0 cache poison)\n",
                  "1h. Content-addressed JIT TOCTOU guard", h_20.c_str(), h_35.c_str());
    }
  }

  // 1i. Gaudi2 hardware TPC enable_two_boxes load-balancing sweep across non-24-multiple row counts
  {
    const std::vector<uint32_t> row_cases = {1u, 24u, 25u, 30u, 47u, 48u, 64u, 100u, 128u, 256u};
    constexpr uint32_t cols = 300;
    bool all_ok = true;
    for (uint32_t rows : row_cases) {
      std::vector<float> ra(static_cast<size_t>(rows) * cols), rb(ra.size()), qa, qb;
      for (size_t i = 0; i < ra.size(); ++i) {
        ra[i] = det_val(15000 + rows * 1000ull + i, 2.0f);
        rb[i] = det_val(16000 + rows * 1000ull + i, 2.0f);
      }
      auto ha = to_bf16_vec(ra, &qa);
      auto hb = to_bf16_vec(rb, &qb);
      auto da = dev.alloc_hbm(ha.size() * 2u);
      auto db = dev.alloc_hbm(hb.size() * 2u);
      auto dout = dev.alloc_hbm(ha.size() * 2u);
      dev.copy_h2d(da.addr(), ha.data(), ha.size() * 2u);
      dev.copy_h2d(db.addr(), hb.data(), hb.size() * 2u);

      residual_add(stream, cache, da.addr(), db.addr(), dout.addr(), rows, cols, DType::BF16);
      stream.sync();

      std::vector<uint16_t> ho(ha.size());
      dev.copy_d2h(ho.data(), dout.addr(), ho.size() * 2u);
      for (size_t i = 0; i < ho.size(); ++i) {
        const uint16_t exp_bf = f32_to_bf16(qa[i] + qb[i]);
        if (ho[i] != exp_bf) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "rows=%u idx=%zu (r=%zu,c=%zu) got=0x%04x exp=0x%04x",
                        rows, i, i / cols, i % cols, ho[i], exp_bf);
          fail_msg("1i. TPC enable_two_boxes row sweep", buf);
          all_ok = false;
          break;
        }
      }
      if (!all_ok) break;
    }
    if (all_ok) {
      std::printf("  [PASS] %-44s (10 row counts 1..256, cols=300 bit-exact)\n",
                  "1i. TPC enable_two_boxes row sweep");
    }
  }

  // 1j. Gaudi2 shared TPC Virtual SOB soundness (Pitfall #16):
  //     TPC1 has slow Core 1 (50k loop) writing bufA; TPC2 is fast writing disjoint bufB;
  //     MME reads bufA (waits TPC1). Without shared-SOB barrier on TPC2, fast Core 0/2..23
  //     executing TPC2 forge TPC1's SOB and MME reads 0.0 instead of 1.0 on row 1!
  {
    const std::string kSlowCore1 =
        "void main(tensor out0) {\n"
        "  const int5 begin = get_index_space_offset();\n"
        "  const int r = begin[0];\n"
        "  float64 val = (float64)1.0f;\n"
        "  if (r == 1) {\n"
        "    float64 acc = (float64)0.0f;\n"
        "    for (int i = 0; i < 50000; ++i) { acc = acc + (float64)0.00001f; }\n"
        "    val = (acc > (float64)0.1f) ? (float64)1.0f : (float64)2.0f;\n"
        "  }\n"
        "  v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, out0,\n"
        "                 convert_float128_to_bfloat128((float128){val, val}, SW_LINEAR | SW_RHNE));\n"
        "}\n";
    const std::string kFastDisjoint =
        "void main(tensor out0) {\n"
        "  const int5 begin = get_index_space_offset();\n"
        "  v_bf16_st_tnsr((int5){0, begin[0], 0, 0, 0}, out0, (bfloat128)0);\n"
        "}\n";
    const TpcKernel& k1 = cache.compile_or_get("test06_vsob_slow1", kSlowCore1);
    const TpcKernel& k2 = cache.compile_or_get("test06_vsob_fast2", kFastDisjoint);

    auto dA = dev.alloc_hbm(24u * 128u * 2u);
    auto dB = dev.alloc_hbm(24u * 128u * 2u);
    auto dEye = dev.alloc_hbm(128u * 128u * 2u);
    auto dC = dev.alloc_hbm(24u * 128u * 4u);
    std::vector<uint16_t> eye(128u * 128u, 0u);
    for (uint32_t i = 0; i < 128u; ++i) eye[i * 128u + i] = f32_to_bf16(1.0f);
    dev.copy_h2d(dEye.addr(), eye.data(), eye.size() * 2u);
    dev.memset_u32(dA.addr(), 0u, dA.size);
    dev.memset_u32(dC.addr(), 0u, dC.size);

    stream.begin_capture();
    TpcLaunchParams lp{};
    lp.grid = {24u, 1u, 1u, 1u, 1u};
    lp.box = {1u, 1u, 1u, 1u, 1u};
    stream.tpc(k1, {TensorDesc::write(dA.addr(), DType::BF16, {128u, 24u})}, lp);
    stream.tpc(k2, {TensorDesc::write(dB.addr(), DType::BF16, {128u, 24u})}, lp);
    GemmParams gp{};
    gp.addr_a = dA.addr(); gp.addr_b = dEye.addr(); gp.addr_c = dC.addr();
    gp.M = 24u; gp.N = 128u; gp.K = 128u;
    gp.dtype_in = DType::BF16; gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    stream.gemm(gp);
    auto exec = stream.end_capture();

    stream.launch(exec);
    stream.sync();

    std::vector<float> hC(24u * 128u);
    dev.copy_d2h(hC.data(), dC.addr(), hC.size() * 4u);
    bool all_one = true;
    for (size_t i = 0; i < hC.size(); ++i) {
      if (hC[i] != 1.0f) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "idx=%zu (row=%zu,col=%zu) got=%g expected=1.0",
                      i, i / 128u, i % 128u, hC[i]);
        fail_msg("1j. Shared TPC Virtual SOB soundness", buf);
        all_one = false;
        break;
      }
    }
    if (all_one) {
      std::printf("  [PASS] %-44s (asymmetric slow core 1 + disjoint TPC2 -> MME exact, VSOB=%zu)\n",
                  "1j. Shared TPC Virtual SOB soundness", exec.num_virtual_sob_waits());
    }
  }

  // 1k. Intra-op late-bound aliasing via PatchSlot (32x128 FP32 ColVec broadcast -> x + 1):
  //     Must reject overlapping (PatchSlot, PatchSlot) and (PatchSlot, fixed) at launch(),
  //     while allowing disjoint bindings AND legitimate same-PatchSlot Full2D in-place.
  {
    constexpr uint32_t rows = 32u, cols = 128u;
    PointwiseBuilder pb("test06_colvec_late_alias");
    Val vx = pb.input(DType::FP32, Broadcast::ColVec);
    pb.output(pb.add(vx, pb.constant(1.0f)), DType::FP32);
    const auto spec = pb.build();

    std::vector<float> h_col(cols);
    for (uint32_t c = 0; c < cols; ++c) h_col[c] = 1.5f + static_cast<float>(c) * 0.25f;
    auto d_col = dev.alloc_hbm(cols * 4u);
    auto d_out = dev.alloc_hbm(static_cast<size_t>(rows) * cols * 4u);
    dev.copy_h2d(d_col.addr(), h_col.data(), cols * 4u);

    // (a) Two distinct PatchSlots (p_col, p_out)
    stream.begin_capture();
    AddrRef p_col = stream.param_addr(0);
    AddrRef p_out = stream.param_addr(0);
    launch_pointwise(stream, cache, spec, {p_col}, {p_out}, rows, cols);
    auto ex_two = stream.end_capture();

    ex_two.set_addr(p_col, d_out.addr());
    ex_two.set_addr(p_out, d_out.addr());
    bool rej_two = false;
    try { stream.launch(ex_two); } catch (const std::invalid_argument&) { rej_two = true; }

    ex_two.set_addr(p_col, d_col.addr());
    ex_two.set_addr(p_out, d_out.addr());
    stream.launch(ex_two);
    stream.sync();

    std::vector<float> h_got(static_cast<size_t>(rows) * cols);
    dev.copy_d2h(h_got.data(), d_out.addr(), h_got.size() * 4u);
    bool val_ok = true;
    for (uint32_t r = 0; r < rows && val_ok; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        if (!(h_got[r * cols + c] == h_col[c] + 1.0f)) {
          val_ok = false;
          break;
        }
      }
    }

    // (b) PatchSlot input + fixed concrete output
    stream.begin_capture();
    AddrRef p_col2 = stream.param_addr(0);
    launch_pointwise(stream, cache, spec, {p_col2}, {d_out.addr()}, rows, cols);
    auto ex_mix = stream.end_capture();

    ex_mix.set_addr(p_col2, d_out.addr());
    bool rej_mix = false;
    try { stream.launch(ex_mix); } catch (const std::invalid_argument&) { rej_mix = true; }

    ex_mix.set_addr(p_col2, d_col.addr());
    stream.launch(ex_mix);
    stream.sync();

    // (c) Legitimate same-PatchSlot Full2D in-place (residual_add(p_buf, d_col_as_2d, p_buf))
    auto d_y = dev.alloc_hbm(static_cast<size_t>(rows) * cols * 4u);
    std::vector<float> h_y(static_cast<size_t>(rows) * cols, 2.0f);
    dev.copy_h2d(d_y.addr(), h_y.data(), h_y.size() * 4u);
    stream.begin_capture();
    AddrRef p_ip = stream.param_addr(0);
    residual_add(stream, cache, p_ip, d_y.addr(), p_ip, rows, cols, DType::FP32);
    auto ex_ip = stream.end_capture();
    ex_ip.set_addr(p_ip, d_out.addr());
    stream.launch(ex_ip);
    stream.sync();
    dev.copy_d2h(h_got.data(), d_out.addr(), h_got.size() * 4u);
    for (uint32_t c = 0; c < cols && val_ok; ++c) {
      if (!(h_got[(rows - 1u) * cols + c] == h_col[c] + 3.0f)) val_ok = false;
    }

    if (rej_two && rej_mix && val_ok) {
      std::printf("  [PASS] %-44s (2-slot & mixed ColVec rejected, same-slot in-place OK)\n",
                  "1k. Intra-op late-bound alias guard");
    } else {
      fail_msg("1k. Intra-op late-bound alias guard", "alias rejection or in-place parity failed");
    }
  }
}

// =============================================================================
// Section 2: Curated Gaudi2 AOT Operators
// =============================================================================
void run_section2_curated_aot(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 2: Curated Tier-1 Gaudi2 AOT Operators ---\n");

  // 2a. RMSNorm: cols=128 (8-row fast path), cols=4096 (VLM), cols=10240 (Codegen fallback > 8192)
  for (auto [rows, cols, label] : std::vector<std::tuple<uint32_t, uint32_t, const char*>>{
           {256u, 128u, "AOT RMSNorm cols=128 (8-row fast path)"},
           {32u, 4096u, "AOT RMSNorm cols=4096 (VLM single-pass)"},
           {16u, 10240u, "RMSNorm cols=10240 (Codegen fallback)"}}) {
    const float eps = 1e-6f, woff = 0.125f;
    std::vector<float> raw(static_cast<size_t>(rows) * cols), g_raw(cols), q_x, q_g;
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = det_val(20000 + i, 2.0f);
    for (size_t i = 0; i < g_raw.size(); ++i) g_raw[i] = 1.0f + det_val(21000 + i, 0.25f);
    auto h_x = to_bf16_vec(raw, &q_x);
    auto h_g = to_bf16_vec(g_raw, &q_g);
    auto d_x = dev.alloc_hbm(h_x.size() * 2u);
    auto d_g = dev.alloc_hbm(h_g.size() * 2u);
    auto d_o = dev.alloc_hbm(h_x.size() * 2u);
    dev.copy_h2d(d_x.addr(), h_x.data(), h_x.size() * 2u);
    dev.copy_h2d(d_g.addr(), h_g.data(), h_g.size() * 2u);

    rms_norm(stream, cache, d_x.addr(), d_g.addr(), d_o.addr(), rows, cols, eps, woff);
    stream.sync();

    std::vector<uint16_t> h_o(h_x.size());
    dev.copy_d2h(h_o.data(), d_o.addr(), h_o.size() * 2u);
    std::vector<double> ref(h_x.size());
    for (uint32_t r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (uint32_t c = 0; c < cols; ++c) {
        const double v = q_x[static_cast<size_t>(r) * cols + c];
        ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / cols + eps);
      for (uint32_t c = 0; c < cols; ++c) {
        ref[static_cast<size_t>(r) * cols + c] =
            q_x[static_cast<size_t>(r) * cols + c] * inv * (q_g[c] + woff);
      }
    }
    verify_vec_close(label, from_bf16_vec(h_o), ref, 2e-2, 2e-2);
  }

  // 2b. FusedAdd + RMSNorm (in-place residual_out == residual)
  {
    const uint32_t rows = 64, cols = 2048;
    const float eps = 1e-5f;
    std::vector<float> rx(rows * cols), rr(rows * cols), rg(cols), qx, qr, qg;
    for (size_t i = 0; i < rx.size(); ++i) {
      rx[i] = det_val(22000 + i, 1.5f);
      rr[i] = det_val(23000 + i, 1.5f);
    }
    for (size_t i = 0; i < rg.size(); ++i) rg[i] = 1.0f + det_val(24000 + i, 0.2f);
    auto hx = to_bf16_vec(rx, &qx);
    auto hr = to_bf16_vec(rr, &qr);
    auto hg = to_bf16_vec(rg, &qg);

    auto dx = dev.alloc_hbm(hx.size() * 2u);
    auto dr = dev.alloc_hbm(hr.size() * 2u);
    auto dg = dev.alloc_hbm(hg.size() * 2u);
    auto dn = dev.alloc_hbm(hx.size() * 2u);
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
    dev.copy_h2d(dr.addr(), hr.data(), hr.size() * 2u);
    dev.copy_h2d(dg.addr(), hg.data(), hg.size() * 2u);

    fused_add_rms_norm(stream, cache, dx.addr(), dr.addr(), dg.addr(),
                       dr.addr(), dn.addr(), rows, cols, eps, 0.0f);
    stream.sync();

    std::vector<uint16_t> h_res(hx.size()), h_norm(hx.size());
    dev.copy_d2h(h_res.data(), dr.addr(), h_res.size() * 2u);
    dev.copy_d2h(h_norm.data(), dn.addr(), h_norm.size() * 2u);

    std::vector<double> ref_res(hx.size()), ref_norm(hx.size());
    for (uint32_t r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t i = static_cast<size_t>(r) * cols + c;
        const float s = bf16_to_f32(f32_to_bf16(qx[i] + qr[i]));
        ref_res[i] = s;
        ss += static_cast<double>(s) * s;
      }
      const double inv = 1.0 / std::sqrt(ss / cols + eps);
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t i = static_cast<size_t>(r) * cols + c;
        ref_norm[i] = ref_res[i] * inv * qg[c];
      }
    }
    verify_vec_close("AOT FusedAddRMSNorm residual (in-place)", from_bf16_vec(h_res), ref_res, 2e-2, 2e-2);
    verify_vec_close("AOT FusedAddRMSNorm norm_out", from_bf16_vec(h_norm), ref_norm, 2e-2, 2e-2);
  }

  // 2b-wide. FusedAdd + RMSNorm contract parity across 8192 (AOT) vs 8448 (Codegen wide fallback)
  //          with alternating half-ULP inputs where unrounded fp32(x+r) produces WRONG BF16 codes
  //          (0x3f7f/0x3f80 instead of exact contract 0x3f7e/0x3f81), plus in-place residual_out==residual.
  {
    std::vector<uint16_t> norm_pattern_8192;
    for (uint32_t cols : {8192u, 8448u}) {
      constexpr uint32_t rows = 4;
      constexpr float eps = 1e-6f;
      std::vector<float> rx(static_cast<size_t>(rows) * cols), rr(rx.size()), rg(cols, 1.0f);
      // Row 0: deterministic alternating rounding row (even rounds DOWN 1.00389->1.0, odd rounds UP 1.01172->1.015625)
      for (uint32_t c = 0; c < cols; ++c) {
        if ((c & 1u) == 0u) {
          rx[c] = 1.0f;
          rr[c] = bf16_to_f32(0x3b7fu);  // 0.0038909912f (< 2^-8): bf16(1.0 + r) = 1.0
        } else {
          rx[c] = 1.0078125f;            // 0x3f81 (odd mantissa)
          rr[c] = 0.00390625f;           // 0x3b80 (exact 2^-8): bf16(x + r) = 1.015625 (ties to even)
        }
      }
      // Rows 1..3: periodic 256-col random pattern (identical mean(s^2) for 8192 and 8448!)
      for (uint32_t r = 1; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
          const uint32_t p = c & 255u;
          rx[static_cast<size_t>(r) * cols + c] = det_val(24500 + r * 1000ull + p, 2.0f);
          rr[static_cast<size_t>(r) * cols + c] = det_val(24600 + r * 1000ull + p, 2.0f);
        }
      }

      std::vector<float> qx, qr, qg;
      auto hx = to_bf16_vec(rx, &qx);
      auto hr = to_bf16_vec(rr, &qr);
      auto hg = to_bf16_vec(rg, &qg);

      auto dx = dev.alloc_hbm(hx.size() * 2u);
      auto dr = dev.alloc_hbm(hr.size() * 2u);
      auto dg = dev.alloc_hbm(hg.size() * 2u);
      auto dn = dev.alloc_hbm(hx.size() * 2u);
      dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
      dev.copy_h2d(dr.addr(), hr.data(), hr.size() * 2u);
      dev.copy_h2d(dg.addr(), hg.data(), hg.size() * 2u);

      fused_add_rms_norm(stream, cache, dx.addr(), dr.addr(), dg.addr(),
                         dr.addr(), dn.addr(), rows, cols, eps, 0.0f);
      stream.sync();

      std::vector<uint16_t> h_res(hx.size()), h_norm(hx.size());
      dev.copy_d2h(h_res.data(), dr.addr(), h_res.size() * 2u);
      dev.copy_d2h(h_norm.data(), dn.addr(), h_norm.size() * 2u);

      // 1) residual_out must be bit-exact bf16(qx + qr)
      bool res_exact = true;
      for (size_t i = 0; i < h_res.size(); ++i) {
        const uint16_t exp_r = f32_to_bf16(qx[i] + qr[i]);
        if (h_res[i] != exp_r) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "cols=%u idx=%zu got=0x%04x exp=0x%04x",
                        cols, i, h_res[i], exp_r);
          fail_msg("2b-wide. FusedAddRMSNorm residual exact", buf);
          res_exact = false;
          break;
        }
      }

      // 2) Row 0 alternating contract check: bf16(x+r) yields 0x3f7e / 0x3f81 (NOT 0x3f7f / 0x3f80!)
      bool row0_contract_ok = true;
      for (uint32_t c = 0; c < cols; ++c) {
        const uint16_t exp_n = ((c & 1u) == 0u) ? 0x3f7eu : 0x3f81u;
        if (h_norm[c] != exp_n) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "cols=%u row0 col=%u got=0x%04x exp=0x%04x",
                        cols, c, h_norm[c], exp_n);
          fail_msg("2b-wide. FusedAddRMSNorm BF16-sum contract", buf);
          row0_contract_ok = false;
          break;
        }
      }

      // 3) Full 4-row FP64 reference check
      std::vector<double> ref_norm(hx.size());
      for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = static_cast<size_t>(r) * cols + c;
          const double s = bf16_to_f32(f32_to_bf16(qx[i] + qr[i]));
          ss += s * s;
        }
        const double inv = 1.0 / std::sqrt(ss / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = static_cast<size_t>(r) * cols + c;
          const double s = bf16_to_f32(f32_to_bf16(qx[i] + qr[i]));
          ref_norm[i] = s * inv * qg[c];
        }
      }
      char label[96];
      std::snprintf(label, sizeof(label), "2b-wide. FusedAddRMSNorm cols=%u (%s)",
                    cols, cols <= 8192u ? "AOT" : "Codegen");
      if (res_exact && row0_contract_ok) {
        verify_vec_close(label, from_bf16_vec(h_norm), ref_norm, 2e-2, 2e-2);
      }
      if (cols == 8192u) {
        norm_pattern_8192.assign(h_norm.begin() + cols, h_norm.begin() + cols + 256);
      } else if (!norm_pattern_8192.empty()) {
        // Row 1 pattern [0..255] must match AOT 8192 closely (<= 1 BF16 ULP)
        uint32_t max_ulp = 0;
        for (uint32_t c = 0; c < 256; ++c) {
          const uint16_t a = norm_pattern_8192[c];
          const uint16_t b = h_norm[cols + c];
          const uint32_t d = (a > b) ? (a - b) : (b - a);
          max_ulp = std::max(max_ulp, d);
        }
        if (max_ulp <= 1u) {
          std::printf("  [PASS] %-44s (8192 AOT vs 8448 Codegen max_ulp=%u)\n",
                      "2b-wide. AOT/Codegen parity", max_ulp);
        } else {
          fail_msg("2b-wide. AOT/Codegen parity", "ULP drift > 1 between 8192 and 8448");
        }
      }
    }
  }

  // 2c. Gated RMSNorm (SiLU + BF16 gamma, and Sigmoid + FP32 gamma + norm_after_gate)
  {
    const uint32_t rows = 32, cols = 512;
    const float eps = 1e-6f;
    std::vector<float> rx(rows * cols), rgt(rows * cols), rg(cols), qx, qgt, qg_bf;
    for (size_t i = 0; i < rx.size(); ++i) {
      rx[i] = det_val(25000 + i, 1.5f);
      rgt[i] = det_val(26000 + i, 2.0f);
    }
    for (size_t i = 0; i < rg.size(); ++i) rg[i] = 1.0f + det_val(27000 + i, 0.2f);
    auto hx = to_bf16_vec(rx, &qx);
    auto hgt = to_bf16_vec(rgt, &qgt);
    auto hg_bf = to_bf16_vec(rg, &qg_bf);

    auto dx = dev.alloc_hbm(hx.size() * 2u);
    auto dgt = dev.alloc_hbm(hgt.size() * 2u);
    auto dg_bf = dev.alloc_hbm(hg_bf.size() * 2u);
    auto dg_f32 = dev.alloc_hbm(rg.size() * 4u);
    auto dout = dev.alloc_hbm(hx.size() * 2u);
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
    dev.copy_h2d(dgt.addr(), hgt.data(), hgt.size() * 2u);
    dev.copy_h2d(dg_bf.addr(), hg_bf.data(), hg_bf.size() * 2u);
    dev.copy_h2d(dg_f32.addr(), rg.data(), rg.size() * 4u);

    for (int mode = 0; mode < 2; ++mode) {
      const bool sig = (mode == 1);
      const bool before = (mode == 0);
      const bool wf32 = (mode == 1);
      rms_norm_gated(stream, cache, dx.addr(), dgt.addr(),
                     wf32 ? dg_f32.addr() : dg_bf.addr(), dout.addr(),
                     rows, cols, eps, sig, before, wf32);
      stream.sync();
      std::vector<uint16_t> ho(hx.size());
      dev.copy_d2h(ho.data(), dout.addr(), ho.size() * 2u);
      std::vector<double> ref(hx.size());
      for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = r * cols + c;
          const double g = sig ? (1.0 / (1.0 + std::exp(-qgt[i]))) : silu_f64(qgt[i]);
          const double v = before ? static_cast<double>(qx[i]) : (qx[i] * g);
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = r * cols + c;
          const double g = sig ? (1.0 / (1.0 + std::exp(-qgt[i]))) : silu_f64(qgt[i]);
          const double w = wf32 ? rg[c] : qg_bf[c];
          ref[i] = (qx[i] * inv) * w * g;
        }
      }
      verify_vec_close(mode == 0 ? "AOT RMSNormGated (SiLU, before, BF16w)"
                                 : "AOT RMSNormGated (Sigmoid, after, FP32w)",
                       from_bf16_vec(ho), ref, 2e-2, 2e-2);
    }
  }

  // 2c-wide. Gated RMSNorm wide fallback (cols=8448 > 8192 -> Codegen RowReduce)
  {
    const uint32_t rows = 8, cols = 8448;
    const float eps = 1e-6f;
    std::vector<float> rx(rows * cols), rgt(rows * cols), rg(cols), qx, qgt, qg_bf;
    for (size_t i = 0; i < rx.size(); ++i) {
      rx[i] = det_val(27500 + i, 1.5f);
      rgt[i] = det_val(27600 + i, 2.0f);
    }
    for (size_t i = 0; i < rg.size(); ++i) rg[i] = 1.0f + det_val(27700 + i, 0.2f);
    auto hx = to_bf16_vec(rx, &qx);
    auto hgt = to_bf16_vec(rgt, &qgt);
    auto hg_bf = to_bf16_vec(rg, &qg_bf);

    auto dx = dev.alloc_hbm(hx.size() * 2u);
    auto dgt = dev.alloc_hbm(hgt.size() * 2u);
    auto dg_bf = dev.alloc_hbm(hg_bf.size() * 2u);
    auto dg_f32 = dev.alloc_hbm(rg.size() * 4u);
    auto dout = dev.alloc_hbm(hx.size() * 2u);
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);
    dev.copy_h2d(dgt.addr(), hgt.data(), hgt.size() * 2u);
    dev.copy_h2d(dg_bf.addr(), hg_bf.data(), hg_bf.size() * 2u);
    dev.copy_h2d(dg_f32.addr(), rg.data(), rg.size() * 4u);

    for (int mode = 0; mode < 2; ++mode) {
      const bool sig = (mode == 1);
      const bool before = (mode == 0);
      const bool wf32 = (mode == 1);
      rms_norm_gated(stream, cache, dx.addr(), dgt.addr(),
                     wf32 ? dg_f32.addr() : dg_bf.addr(), dout.addr(),
                     rows, cols, eps, sig, before, wf32);
      stream.sync();
      std::vector<uint16_t> ho(hx.size());
      dev.copy_d2h(ho.data(), dout.addr(), ho.size() * 2u);
      std::vector<double> ref(hx.size());
      for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = static_cast<size_t>(r) * cols + c;
          const double g = sig ? (1.0 / (1.0 + std::exp(-qgt[i]))) : silu_f64(qgt[i]);
          const double v = before ? static_cast<double>(qx[i]) : (qx[i] * g);
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = static_cast<size_t>(r) * cols + c;
          const double g = sig ? (1.0 / (1.0 + std::exp(-qgt[i]))) : silu_f64(qgt[i]);
          const double w = wf32 ? rg[c] : qg_bf[c];
          ref[i] = (qx[i] * inv) * w * g;
        }
      }
      verify_vec_close(mode == 0 ? "2c-wide. RMSNormGated 8448 (SiLU, BF16w)"
                                 : "2c-wide. RMSNormGated 8448 (Sig, FP32w)",
                       from_bf16_vec(ho), ref, 2e-2, 2e-2);
    }
  }

  // 2d. AOT FP8 Row Quantize (including all-zero row)
  {
    const uint32_t rows = 64, cols = 1024;
    std::vector<float> rx(rows * cols), qx;
    for (size_t i = 0; i < rx.size(); ++i) rx[i] = det_val(28000 + i, 5.0f);
    for (uint32_t c = 0; c < cols; ++c) rx[c] = 0.0f;  // row 0 = zeros
    auto hx = to_bf16_vec(rx, &qx);
    auto dx = dev.alloc_hbm(hx.size() * 2u);
    auto dq = dev.alloc_hbm(rows * cols);
    auto dsc = dev.alloc_hbm(rows * 4u);
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);

    fp8_row_quant(stream, cache, dx.addr(), dq.addr(), dsc.addr(), rows, cols, 240.0f);
    stream.sync();

    std::vector<uint8_t> hq(rows * cols);
    std::vector<float> hsc(rows);
    dev.copy_d2h(hq.data(), dq.addr(), hq.size());
    dev.copy_d2h(hsc.data(), dsc.addr(), hsc.size() * 4u);

    std::vector<float> got(rows * cols);
    std::vector<double> ref(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t i = r * cols + c;
        got[i] = fp8_143_to_f32(hq[i], 7) * hsc[r];
        ref[i] = qx[i];
      }
    }
    verify_vec_close("AOT FP8RowQuant BF16->FP8_143", got, ref, 0.25, 0.10);
  }

  // 2d-edge. AOT FP8 Row Quantize tail widths (cols=200 in %512=[129,255], cols=300, wide 2-pass cols=17408)
  for (auto [rows, cols, label] : std::vector<std::tuple<uint32_t, uint32_t, const char*>>{
           {32u, 200u, "2d-edge. FP8RowQuant cols=200 (tail bug)"},
           {32u, 300u, "2d-edge. FP8RowQuant cols=300 (tail)"},
           {4u, 17408u, "2d-edge. FP8RowQuant cols=17408 (2-pass)"}}) {
    std::vector<float> rx(static_cast<size_t>(rows) * cols), qx;
    for (size_t i = 0; i < rx.size(); ++i) rx[i] = det_val(29000 + cols * 100ull + i, 5.0f);
    auto hx = to_bf16_vec(rx, &qx);
    auto dx = dev.alloc_hbm(hx.size() * 2u);
    auto dq = dev.alloc_hbm(static_cast<size_t>(rows) * cols);
    auto dsc = dev.alloc_hbm(rows * 4u);
    dev.memset_u32(dq.addr(), 0x7F7F7F7Fu, dq.size);  // Poison with IEEE-143 NaN to catch skipped tails!
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 2u);

    fp8_row_quant(stream, cache, dx.addr(), dq.addr(), dsc.addr(), rows, cols, 240.0f);
    stream.sync();

    std::vector<uint8_t> hq(static_cast<size_t>(rows) * cols);
    std::vector<float> hsc(rows);
    dev.copy_d2h(hq.data(), dq.addr(), hq.size());
    dev.copy_d2h(hsc.data(), dsc.addr(), hsc.size() * 4u);

    std::vector<float> got(hq.size());
    std::vector<double> ref(hq.size());
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t i = static_cast<size_t>(r) * cols + c;
        got[i] = fp8_143_to_f32(hq[i], 7) * hsc[r];
        ref[i] = qx[i];
      }
    }
    verify_vec_close(label, got, ref, 0.25, 0.10);
  }

  // 2e. RoPE (in-place NeoX hd=128 rd=128/64, Interleaved hd=128, and NeoX hd=256 rd=64/128)
  for (auto [D, rd, neox, label] : std::vector<std::tuple<uint32_t, uint32_t, bool, const char*>>{
           {128u, 128u, true, "AOT RoPE in-place NeoX (hd=128, rd=128)"},
           {128u, 64u, true, "AOT RoPE in-place NeoX (hd=128, rd=64)"},
           {128u, 128u, false, "AOT RoPE in-place Interleaved (hd=128)"},
           {256u, 64u, true, "AOT RoPE in-place NeoX (hd=256, rd=64)"},
           {256u, 128u, true, "AOT RoPE in-place NeoX (hd=256, rd=128)"}}) {
    const uint32_t S = 64, Hq = 8, Hkv = 2, max_pos = 512;
    std::vector<float> rq(S * Hq * D), rk(S * Hkv * D), rcs(max_pos * rd), qq, qk, qcs;
    for (size_t i = 0; i < rq.size(); ++i) rq[i] = det_val(30000 + i, 2.0f);
    for (size_t i = 0; i < rk.size(); ++i) rk[i] = det_val(31000 + i, 2.0f);
    for (uint32_t p = 0; p < max_pos; ++p) {
      for (uint32_t d = 0; d < rd / 2u; ++d) {
        const double inv_freq = std::pow(10000.0, -2.0 * d / rd);
        const double ang = p * inv_freq;
        rcs[p * rd + d] = static_cast<float>(std::cos(ang));
        rcs[p * rd + rd / 2u + d] = static_cast<float>(std::sin(ang));
      }
    }
    std::vector<int32_t> pos(S);
    for (uint32_t i = 0; i < S; ++i) pos[i] = static_cast<int32_t>((i * 7u + 3u) % max_pos);

    auto hq = to_bf16_vec(rq, &qq);
    auto hk = to_bf16_vec(rk, &qk);
    auto hcs = to_bf16_vec(rcs, &qcs);
    auto dq = dev.alloc_hbm(hq.size() * 2u);
    auto dk = dev.alloc_hbm(hk.size() * 2u);
    auto dp = dev.alloc_hbm(pos.size() * 4u);
    auto dcs = dev.alloc_hbm(hcs.size() * 2u);
    dev.copy_h2d(dq.addr(), hq.data(), hq.size() * 2u);
    dev.copy_h2d(dk.addr(), hk.data(), hk.size() * 2u);
    dev.copy_h2d(dp.addr(), pos.data(), pos.size() * 4u);
    dev.copy_h2d(dcs.addr(), hcs.data(), hcs.size() * 2u);

    rotary_pos(stream, cache, dq.addr(), dk.addr(), dp.addr(), dcs.addr(),
               dq.addr(), dk.addr(), S, Hq, Hkv, D, rd, max_pos, neox);
    stream.sync();

    std::vector<uint16_t> out_q(hq.size()), out_k(hk.size());
    dev.copy_d2h(out_q.data(), dq.addr(), out_q.size() * 2u);
    dev.copy_d2h(out_k.data(), dk.addr(), out_k.size() * 2u);

    auto ref_rope = [&](const std::vector<float>& src, uint32_t heads) {
      std::vector<double> out(src.size());
      const uint32_t half = rd / 2u;
      for (uint32_t t = 0; t < S; ++t) {
        const uint32_t p = static_cast<uint32_t>(pos[t]);
        for (uint32_t h = 0; h < heads; ++h) {
          const size_t base = (static_cast<size_t>(t) * heads + h) * D;
          for (uint32_t d = 0; d < half; ++d) {
            const double c = qcs[p * rd + d];
            const double s = qcs[p * rd + half + d];
            if (neox) {
              const double x0 = src[base + d];
              const double x1 = src[base + half + d];
              out[base + d] = x0 * c - x1 * s;
              out[base + half + d] = x1 * c + x0 * s;
            } else {
              const double x0 = src[base + 2u * d];
              const double x1 = src[base + 2u * d + 1u];
              out[base + 2u * d] = x0 * c - x1 * s;
              out[base + 2u * d + 1u] = x1 * c + x0 * s;
            }
          }
          for (uint32_t d = rd; d < D; ++d) out[base + d] = src[base + d];
        }
      }
      return out;
    };
    verify_vec_close(label, from_bf16_vec(out_q), ref_rope(qq, Hq), 2e-2, 2e-2);
    verify_vec_close("  (RoPE K check)", from_bf16_vec(out_k), ref_rope(qk, Hkv), 2e-2, 2e-2);
  }

  // 2f. True in-place KV-Store (with negative padding slot -1 skipped!)
  {
    const uint32_t T = 8, Hkv = 4, D = 128, max_slots = 32;
    std::vector<float> rk(T * Hkv * D), rv(T * Hkv * D);
    for (size_t i = 0; i < rk.size(); ++i) {
      rk[i] = det_val(35000 + i, 2.0f);
      rv[i] = det_val(36000 + i, 2.0f);
    }
    auto hk = to_bf16_vec(rk);
    auto hv = to_bf16_vec(rv);
    const std::vector<int32_t> slots = {3, -1, 17, 0, -1, 29, 8, 12};
    const uint16_t sentinel = f32_to_bf16(-7.5f);
    std::vector<uint16_t> init_kc(max_slots * Hkv * D, sentinel);
    std::vector<uint16_t> init_vc(max_slots * Hkv * D, sentinel);

    auto dk = dev.alloc_hbm(hk.size() * 2u);
    auto dv = dev.alloc_hbm(hv.size() * 2u);
    auto ds = dev.alloc_hbm(slots.size() * 4u);
    auto dkc = dev.alloc_hbm(init_kc.size() * 2u);
    auto dvc = dev.alloc_hbm(init_vc.size() * 2u);
    dev.copy_h2d(dk.addr(), hk.data(), hk.size() * 2u);
    dev.copy_h2d(dv.addr(), hv.data(), hv.size() * 2u);
    dev.copy_h2d(ds.addr(), slots.data(), slots.size() * 4u);
    dev.copy_h2d(dkc.addr(), init_kc.data(), init_kc.size() * 2u);
    dev.copy_h2d(dvc.addr(), init_vc.data(), init_vc.size() * 2u);

    kv_store_inplace(stream, cache, dk.addr(), dv.addr(), ds.addr(),
                     dkc.addr(), dvc.addr(), T, Hkv, D, max_slots);
    stream.sync();

    std::vector<uint16_t> got_kc(init_kc.size()), got_vc(init_vc.size());
    dev.copy_d2h(got_kc.data(), dkc.addr(), got_kc.size() * 2u);
    dev.copy_d2h(got_vc.data(), dvc.addr(), got_vc.size() * 2u);

    auto ref_kc = init_kc, ref_vc = init_vc;
    for (uint32_t t = 0; t < T; ++t) {
      if (slots[t] < 0) continue;
      const size_t src_off = static_cast<size_t>(t) * Hkv * D;
      const size_t dst_off = static_cast<size_t>(slots[t]) * Hkv * D;
      std::copy_n(hk.data() + src_off, Hkv * D, ref_kc.data() + dst_off);
      std::copy_n(hv.data() + src_off, Hkv * D, ref_vc.data() + dst_off);
    }
    if (got_kc == ref_kc && got_vc == ref_vc) {
      std::printf("  [PASS] %-44s (bit-exact, neg slots skipped)\n", "AOT KVStoreInplace BF16");
    } else {
      fail_msg("AOT KVStoreInplace BF16", "cache content mismatch");
    }
  }

  // 2g. Argmax (BF16 & FP32: normal + first-tie + first-NaN)
  for (DType dt : {DType::BF16, DType::FP32}) {
    const uint32_t rows = 4, cols = 8192;
    std::vector<float> logits(rows * cols, -1.0f);
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = det_val(40000 + i, 5.0f);
    // Row 0: unique max at col 4321
    logits[0 * cols + 4321] = 12.0f;
    // Row 1: exact tie at 777 and 5555 -> must return 777
    logits[1 * cols + 777] = 15.0f;
    logits[1 * cols + 5555] = 15.0f;
    // Row 2: NaN at 1234 and 4000 -> must return first NaN = 1234
    logits[2 * cols + 1234] = std::numeric_limits<float>::quiet_NaN();
    logits[2 * cols + 4000] = std::numeric_limits<float>::quiet_NaN();
    logits[2 * cols + 50] = 100.0f;
    // Row 3: unique max at last column (cols - 1)
    logits[3 * cols + (cols - 1)] = 20.0f;

    const std::vector<int32_t> expected = {4321, 777, 1234, static_cast<int32_t>(cols - 1)};
    const size_t elem_sz = dtype_size(dt);
    auto d_in = dev.alloc_hbm(static_cast<size_t>(rows) * cols * elem_sz);
    auto d_ws = dev.alloc_hbm(argmax_workspace_bytes(rows, cols));
    auto d_out = dev.alloc_hbm(rows * 4u);
    if (dt == DType::BF16) {
      std::vector<uint16_t> h_bf(logits.size());
      for (size_t i = 0; i < logits.size(); ++i) {
        h_bf[i] = std::isnan(logits[i]) ? 0x7FC0u : f32_to_bf16(logits[i]);
      }
      dev.copy_h2d(d_in.addr(), h_bf.data(), h_bf.size() * 2u);
    } else {
      dev.copy_h2d(d_in.addr(), logits.data(), logits.size() * 4u);
    }

    argmax(stream, cache, d_in.addr(), d_ws.addr(), d_out.addr(), rows, cols, dt);
    stream.sync();

    std::vector<int32_t> got(rows, -1);
    dev.copy_d2h(got.data(), d_out.addr(), rows * 4u);
    if (got == expected) {
      std::printf("  [PASS] %-44s (normal + first-tie + first-NaN)\n",
                  dt == DType::BF16 ? "AOT Argmax BF16" : "AOT Argmax FP32");
    } else {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "got=[%d,%d,%d,%d] expected=[%d,%d,%d,%d]",
                    got[0], got[1], got[2], got[3],
                    expected[0], expected[1], expected[2], expected[3]);
      fail_msg(dt == DType::BF16 ? "AOT Argmax BF16" : "AOT Argmax FP32", buf);
    }
  }

  // 2h. ApplyVocabBitmask (FP32 & BF16, in-place)
  for (DType dt : {DType::FP32, DType::BF16}) {
    const uint32_t rows = 4, vocab = 512, active = 300, mask_words = (active + 31u) / 32u;
    std::vector<float> logits(rows * vocab);
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = 1.0f + static_cast<float>(i % 17);
    std::vector<int32_t> mask(rows * mask_words);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t w = 0; w < mask_words; ++w) {
        mask[r * mask_words + w] = static_cast<int32_t>(0xA55A5AA5u ^ (r * 0x11111111u) ^ w);
      }
    }

    auto d_l = dev.alloc_hbm(static_cast<size_t>(rows) * vocab * dtype_size(dt));
    auto d_m = dev.alloc_hbm(mask.size() * 4u);
    dev.copy_h2d(d_m.addr(), mask.data(), mask.size() * 4u);
    std::vector<float> q_in = logits;
    if (dt == DType::BF16) {
      auto h_bf = to_bf16_vec(logits, &q_in);
      dev.copy_h2d(d_l.addr(), h_bf.data(), h_bf.size() * 2u);
    } else {
      dev.copy_h2d(d_l.addr(), logits.data(), logits.size() * 4u);
    }

    apply_vocab_bitmask(stream, cache, d_l.addr(), d_m.addr(), d_l.addr(),
                        rows, vocab, mask_words, active, /*mask_tail=*/true, dt);
    stream.sync();

    std::vector<float> got(rows * vocab);
    if (dt == DType::BF16) {
      std::vector<uint16_t> h_bf(rows * vocab);
      dev.copy_d2h(h_bf.data(), d_l.addr(), h_bf.size() * 2u);
      got = from_bf16_vec(h_bf);
    } else {
      dev.copy_d2h(got.data(), d_l.addr(), got.size() * 4u);
    }

    bool ok = true;
    for (uint32_t r = 0; r < rows && ok; ++r) {
      for (uint32_t c = 0; c < vocab; ++c) {
        const bool allowed = (c < active) &&
                             (((static_cast<uint32_t>(mask[r * mask_words + (c >> 5)]) >> (c & 31u)) & 1u) != 0u);
        const float v = got[r * vocab + c];
        if (allowed) {
          if (v != q_in[r * vocab + c]) { ok = false; break; }
        } else {
          if (!(std::isinf(v) && v < 0.0f)) { ok = false; break; }
        }
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (in-place + tail mask exact)\n",
                  dt == DType::BF16 ? "AOT ApplyVocabBitmask BF16" : "AOT ApplyVocabBitmask FP32");
    } else {
      fail_msg("AOT ApplyVocabBitmask", "bitmask mismatch");
    }
  }

  // 2i. SampleVocab (BF16 & FP32: greedy temp=0, top_k=1, deterministic stochastic top-k/top-p)
  for (DType dt : {DType::BF16, DType::FP32}) {
    const uint32_t rows = 4, vocab = 4096;
    std::vector<float> logits(rows * vocab, -5.0f);
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = det_val(45000 + i, 2.0f);
    logits[0 * vocab + 1337] = 10.0f;  // greedy winner
    logits[1 * vocab + 2025] = 9.5f;   // top_k=1 winner
    // Row 2 & 3: top-5 cluster at indices {100..104}
    for (uint32_t r : {2u, 3u}) {
      for (uint32_t k = 0; k < 5u; ++k) logits[r * vocab + 100u + k] = 8.0f + 0.1f * k;
    }

    const std::vector<float> temps = {0.0f, 1.0f, 0.8f, 0.8f};
    const std::vector<float> top_ps = {1.0f, 1.0f, 0.9f, 0.9f};
    const std::vector<int32_t> top_ks = {-1, 1, 5, 5};
    const std::vector<float> min_ps = {0.0f, 0.0f, 0.05f, 0.05f};
    const std::vector<int32_t> seeds = {11, 22, 33, 44, 55, 66, 55, 66};

    auto d_l = dev.alloc_hbm(static_cast<size_t>(rows) * vocab * dtype_size(dt));
    auto d_t = dev.alloc_hbm(rows * 4u);
    auto d_p = dev.alloc_hbm(rows * 4u);
    auto d_k = dev.alloc_hbm(rows * 4u);
    auto d_mp = dev.alloc_hbm(rows * 4u);
    auto d_s = dev.alloc_hbm(rows * 2u * 4u);
    auto d_o1 = dev.alloc_hbm(rows * 4u);
    auto d_o2 = dev.alloc_hbm(rows * 4u);

    if (dt == DType::BF16) {
      auto h_bf = to_bf16_vec(logits);
      dev.copy_h2d(d_l.addr(), h_bf.data(), h_bf.size() * 2u);
    } else {
      dev.copy_h2d(d_l.addr(), logits.data(), logits.size() * 4u);
    }
    dev.copy_h2d(d_t.addr(), temps.data(), rows * 4u);
    dev.copy_h2d(d_p.addr(), top_ps.data(), rows * 4u);
    dev.copy_h2d(d_k.addr(), top_ks.data(), rows * 4u);
    dev.copy_h2d(d_mp.addr(), min_ps.data(), rows * 4u);
    dev.copy_h2d(d_s.addr(), seeds.data(), seeds.size() * 4u);

    sample_vocab(stream, cache, d_l.addr(), d_t.addr(), d_p.addr(), d_k.addr(),
                 d_mp.addr(), d_s.addr(), d_o1.addr(), rows, vocab, dt, true);
    sample_vocab(stream, cache, d_l.addr(), d_t.addr(), d_p.addr(), d_k.addr(),
                 d_mp.addr(), d_s.addr(), d_o2.addr(), rows, vocab, dt, true);
    stream.sync();

    std::vector<int32_t> o1(rows), o2(rows);
    dev.copy_d2h(o1.data(), d_o1.addr(), rows * 4u);
    dev.copy_d2h(o2.data(), d_o2.addr(), rows * 4u);

    const bool ok = (o1 == o2) && (o1[0] == 1337) && (o1[1] == 2025) &&
                    (o1[2] >= 100 && o1[2] <= 104) && (o1[2] == o1[3]);
    if (ok) {
      std::printf("  [PASS] %-44s (greedy=%d, topk1=%d, philox=%d deterministic)\n",
                  dt == DType::BF16 ? "AOT SampleVocab BF16" : "AOT SampleVocab FP32",
                  o1[0], o1[1], o1[2]);
    } else {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "o1=[%d,%d,%d,%d] o2=[%d,%d,%d,%d]",
                    o1[0], o1[1], o1[2], o1[3], o2[0], o2[1], o2[2], o2[3]);
      fail_msg("AOT SampleVocab", buf);
    }
  }

  // 2i-stats. SampleVocab 12B scalar stats (chosen_logit + logsumexp, scaled & unscaled, odd tail)
  for (DType dt : {DType::BF16, DType::FP32}) {
    for (bool unscaled : {false, true}) {
      const uint32_t rows = 5, vocab = 4099;
      std::vector<float> logits(rows * vocab);
      for (size_t i = 0; i < logits.size(); ++i) logits[i] = det_val(46000 + i, 2.5f);
      logits[0 * vocab + 1337] = 10.5f;
      logits[1 * vocab + 2025] = 9.25f;
      for (uint32_t r : {2u, 3u, 4u}) {
        for (uint32_t k = 0; k < 8u; ++k) logits[r * vocab + 300u + k] = 7.5f + 0.25f * k;
      }
      std::vector<float> eff_logits = logits;
      auto d_l = dev.alloc_hbm(static_cast<size_t>(rows) * vocab * dtype_size(dt));
      if (dt == DType::BF16) {
        auto h_bf = to_bf16_vec(logits, &eff_logits);
        dev.copy_h2d(d_l.addr(), h_bf.data(), h_bf.size() * 2u);
      } else {
        dev.copy_h2d(d_l.addr(), logits.data(), logits.size() * 4u);
      }
      const std::vector<float> temps = {0.0f, 0.7f, 0.8f, 0.8f, 0.8f};
      const std::vector<float> top_ps = {1.0f, 1.0f, 1.0f, 0.9f, 0.9f};
      const std::vector<int32_t> top_ks = {-1, 1, -1, -1, 16};
      const std::vector<float> min_ps = {0.0f, 0.0f, 0.0f, 0.0f, 0.05f};
      const std::vector<int32_t> seeds = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
      auto d_t = dev.alloc_hbm(rows * 4u);
      auto d_p = dev.alloc_hbm(rows * 4u);
      auto d_k = dev.alloc_hbm(rows * 4u);
      auto d_mp = dev.alloc_hbm(rows * 4u);
      auto d_s = dev.alloc_hbm(rows * 2u * 4u);
      auto d_id = dev.alloc_hbm(rows * 4u);
      auto d_cl = dev.alloc_hbm(rows * 4u);
      auto d_lse = dev.alloc_hbm(rows * 4u);
      dev.copy_h2d(d_t.addr(), temps.data(), rows * 4u);
      dev.copy_h2d(d_p.addr(), top_ps.data(), rows * 4u);
      dev.copy_h2d(d_k.addr(), top_ks.data(), rows * 4u);
      dev.copy_h2d(d_mp.addr(), min_ps.data(), rows * 4u);
      dev.copy_h2d(d_s.addr(), seeds.data(), seeds.size() * 4u);

      sample_vocab(stream, cache, d_l.addr(), d_t.addr(), d_p.addr(), d_k.addr(),
                   d_mp.addr(), d_s.addr(), d_id.addr(), rows, vocab, dt, true,
                   d_cl.addr(), d_lse.addr(), unscaled);
      stream.sync();

      std::vector<int32_t> h_id(rows);
      std::vector<float> h_cl(rows), h_lse(rows);
      dev.copy_d2h(h_id.data(), d_id.addr(), rows * 4u);
      dev.copy_d2h(h_cl.data(), d_cl.addr(), rows * 4u);
      dev.copy_d2h(h_lse.data(), d_lse.addr(), rows * 4u);

      double max_err = 0.0;
      for (uint32_t r = 0; r < rows; ++r) {
        const double inv_t = (!unscaled && temps[r] > 0.0f) ? (1.0 / static_cast<double>(temps[r])) : 1.0;
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < vocab; ++c) {
          mx = std::max(mx, static_cast<double>(eff_logits[r * vocab + c]) * inv_t);
        }
        double sum_e = 0.0;
        for (uint32_t c = 0; c < vocab; ++c) {
          sum_e += std::exp(static_cast<double>(eff_logits[r * vocab + c]) * inv_t - mx);
        }
        const double ref_lse = mx + std::log(sum_e);
        const double ref_cl = static_cast<double>(eff_logits[r * vocab + h_id[r]]) * inv_t;
        const double ref_lp = ref_cl - ref_lse;
        const double got_lp = static_cast<double>(h_cl[r]) - static_cast<double>(h_lse[r]);
        max_err = std::max(max_err, std::abs(static_cast<double>(h_cl[r]) - ref_cl));
        max_err = std::max(max_err, std::abs(static_cast<double>(h_lse[r]) - ref_lse));
        max_err = std::max(max_err, std::abs(got_lp - ref_lp));
      }
      char lbl[64];
      std::snprintf(lbl, sizeof(lbl), "AOT SampleVocab Stats %s %s",
                    dt == DType::BF16 ? "BF16" : "FP32", unscaled ? "unscaled" : "scaled");
      if (max_err < 1.5e-4) {
        std::printf("  [PASS] %-44s (max_err=%.2e, V=%u)\n", lbl, max_err, vocab);
      } else {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "max_err=%.4e >= 1.5e-4", max_err);
        fail_msg(lbl, buf);
      }
    }
  }

  // 2i-renorm. Pure-VPU Top-K & Top-P probability renormalization (FP32 & BF16, ties + odd tail)
  for (DType dt : {DType::FP32, DType::BF16}) {
    const uint32_t rows = 4, vocab = 4099;
    std::vector<float> probs(rows * vocab, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
      double s = 0.0;
      for (uint32_t c = 0; c < vocab; ++c) {
        float w = std::exp(det_val(47000 + r * vocab + c, 3.0f));
        probs[r * vocab + c] = w;
        s += w;
      }
      for (uint32_t c = 0; c < vocab; ++c) probs[r * vocab + c] /= static_cast<float>(s);
    }
    // Inject exact ties on row 1 to verify deterministic lowest-index tie-breaking.
    for (uint32_t c = 0; c < vocab; ++c) probs[1 * vocab + c] = 0.0f;
    probs[1 * vocab + 10] = 0.30f;
    probs[1 * vocab + 20] = 0.20f;
    probs[1 * vocab + 30] = 0.20f;
    probs[1 * vocab + 40] = 0.20f;
    probs[1 * vocab + 50] = 0.10f;

    std::vector<float> eff_p = probs;
    auto d_in = dev.alloc_hbm(static_cast<size_t>(rows) * vocab * dtype_size(dt));
    auto d_out = dev.alloc_hbm(static_cast<size_t>(rows) * vocab * dtype_size(dt));
    if (dt == DType::BF16) {
      auto h_bf = to_bf16_vec(probs, &eff_p);
      dev.copy_h2d(d_in.addr(), h_bf.data(), h_bf.size() * 2u);
    } else {
      dev.copy_h2d(d_in.addr(), probs.data(), probs.size() * 4u);
    }

    // Top-K renorm: k = {-1 (passthrough), 3 (tie break among three 0.20s -> idx 20,30), 1, 16}
    const std::vector<int32_t> top_ks = {-1, 3, 1, 16};
    auto d_ks = dev.alloc_hbm(rows * 4u);
    dev.copy_h2d(d_ks.addr(), top_ks.data(), rows * 4u);
    top_k_renorm_prob(stream, cache, d_in.addr(), d_ks.addr(), d_out.addr(), rows, vocab, dt);
    stream.sync();

    std::vector<float> got_k(rows * vocab);
    if (dt == DType::BF16) {
      std::vector<uint16_t> raw(rows * vocab);
      dev.copy_d2h(raw.data(), d_out.addr(), raw.size() * 2u);
      got_k = from_bf16_vec(raw);
    } else {
      dev.copy_d2h(got_k.data(), d_out.addr(), got_k.size() * 4u);
    }
    std::vector<double> ref_k(rows * vocab, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
      if (top_ks[r] <= 0 || static_cast<uint32_t>(top_ks[r]) >= vocab) {
        for (uint32_t c = 0; c < vocab; ++c) ref_k[r * vocab + c] = eff_p[r * vocab + c];
      } else {
        std::vector<uint32_t> ord(vocab);
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
          return eff_p[r * vocab + a] > eff_p[r * vocab + b];
        });
        double denom = 0.0;
        for (int j = 0; j < top_ks[r]; ++j) denom += eff_p[r * vocab + ord[j]];
        denom = std::max(denom, 1e-12);
        for (int j = 0; j < top_ks[r]; ++j) {
          ref_k[r * vocab + ord[j]] = eff_p[r * vocab + ord[j]] / denom;
        }
      }
    }
    verify_vec_close(dt == DType::BF16 ? "AOT TopKRenormProb BF16" : "AOT TopKRenormProb FP32",
                     got_k, ref_k, dt == DType::BF16 ? 8e-3 : 5e-5, dt == DType::BF16 ? 8e-3 : 5e-5);

    // Top-P renorm: top_p = {0.0f (top1), 0.65f (tie break: 0.30+0.20+0.20=0.70), 0.85f, 1.0f}
    const std::vector<float> top_ps = {0.0f, 0.65f, 0.85f, 1.0f};
    auto d_ps = dev.alloc_hbm(rows * 4u);
    dev.copy_h2d(d_ps.addr(), top_ps.data(), rows * 4u);
    top_p_renorm_prob(stream, cache, d_in.addr(), d_ps.addr(), d_out.addr(), rows, vocab, dt);
    stream.sync();

    std::vector<float> got_p(rows * vocab);
    if (dt == DType::BF16) {
      std::vector<uint16_t> raw(rows * vocab);
      dev.copy_d2h(raw.data(), d_out.addr(), raw.size() * 2u);
      got_p = from_bf16_vec(raw);
    } else {
      dev.copy_d2h(got_p.data(), d_out.addr(), got_p.size() * 4u);
    }
    std::vector<double> ref_p(rows * vocab, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<uint32_t> ord(vocab);
      std::iota(ord.begin(), ord.end(), 0u);
      std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
        return eff_p[r * vocab + a] > eff_p[r * vocab + b];
      });
      double cum = 0.0;
      std::vector<uint32_t> kept;
      for (uint32_t j = 0; j < vocab; ++j) {
        double v = eff_p[r * vocab + ord[j]];
        if (j == 0 || cum < static_cast<double>(top_ps[r])) {
          kept.push_back(ord[j]);
        }
        cum += v;
      }
      double denom = 0.0;
      for (uint32_t idx : kept) denom += eff_p[r * vocab + idx];
      denom = std::max(denom, 1e-12);
      for (uint32_t idx : kept) ref_p[r * vocab + idx] = eff_p[r * vocab + idx] / denom;
    }
    verify_vec_close(dt == DType::BF16 ? "AOT TopPRenormProb BF16" : "AOT TopPRenormProb FP32",
                     got_p, ref_p, dt == DType::BF16 ? 8e-3 : 5e-5, dt == DType::BF16 ? 8e-3 : 5e-5);
  }

  // 2i-tree. Device-side BuildVerifyTree + VerifyTreeGreedy + VerifyTreeSample (target & rejection)
  {
    const uint32_t bs = 2, topk = 2, spec_steps = 3, k = 6, max_accept = 4, vocab = 259;
    // top_scores_index [bs, k-1]: nodes 1..5 chosen from flat parent_tb*topk + slot
    // parent_list [bs, 4]: parent_tb 1 -> tok 0 (pos 1), parent_tb 2 -> tok 1 (pos 2), parent_tb 3 -> tok 3 (pos 3)
    const std::vector<int32_t> top_sel = {
        0, 1, 2, 3, 5,   // b=0: pos1->p0, pos2->p0, pos3->p1(tb1->0), pos4->p1(tb1->0), pos5->p2(tb2->1)
        0, 1, 2, 4, 6,   // b=1: pos1->p0, pos2->p0, pos3->p1(tb1->0), pos4->p2(tb2->1), pos5->p3(tb3->2->pos3)
    };
    const std::vector<int32_t> par_list = {
        -1, 0, 1, 2,
        -1, 0, 1, 2,
    };
    const std::vector<int32_t> seq_lens = {10, 25};

    auto d_sel = dev.alloc_hbm(top_sel.size() * 4u);
    auto d_par = dev.alloc_hbm(par_list.size() * 4u);
    auto d_sl = dev.alloc_hbm(bs * 4u);
    auto d_pos = dev.alloc_hbm(bs * k * 4u);
    auto d_ridx = dev.alloc_hbm(bs * k * 4u);
    auto d_rnxt = dev.alloc_hbm(bs * k * 4u);
    auto d_rsib = dev.alloc_hbm(bs * k * 4u);
    auto d_mask = dev.alloc_hbm(bs * k * k);
    dev.copy_h2d(d_sel.addr(), top_sel.data(), top_sel.size() * 4u);
    dev.copy_h2d(d_par.addr(), par_list.data(), par_list.size() * 4u);
    dev.copy_h2d(d_sl.addr(), seq_lens.data(), bs * 4u);

    build_verify_tree(stream, cache, d_sel.addr(), d_par.addr(), d_sl.addr(),
                      d_pos.addr(), d_ridx.addr(), d_rnxt.addr(), d_rsib.addr(), d_mask.addr(),
                      bs, topk, spec_steps, k, 4u);
    stream.sync();

    std::vector<int32_t> h_pos(bs * k), h_ridx(bs * k), h_rnxt(bs * k), h_rsib(bs * k);
    std::vector<uint8_t> h_mask(bs * k * k);
    dev.copy_d2h(h_pos.data(), d_pos.addr(), h_pos.size() * 4u);
    dev.copy_d2h(h_ridx.data(), d_ridx.addr(), h_ridx.size() * 4u);
    dev.copy_d2h(h_rnxt.data(), d_rnxt.addr(), h_rnxt.size() * 4u);
    dev.copy_d2h(h_rsib.data(), d_rsib.addr(), h_rsib.size() * 4u);
    dev.copy_d2h(h_mask.data(), d_mask.addr(), h_mask.size());

    // Expected for b=0: parent_of = [-1, 0, 0, 1, 1, 2], depths = [0, 1, 1, 2, 2, 2]
    //   ret_next = [1, 3, 5, -1, -1, -1], ret_sib = [-1, 2, -1, 4, -1, -1]
    // Expected for b=1: parent_of = [-1, 0, 0, 1, 2, 3], depths = [0, 1, 1, 2, 2, 3]
    //   ret_next = [1, 3, 4, 5, -1, -1], ret_sib = [-1, 2, -1, -1, -1, -1]
    const std::vector<int32_t> exp_pos = {10, 11, 11, 12, 12, 12, 25, 26, 26, 27, 27, 28};
    const std::vector<int32_t> exp_rnxt = {1, 3, 5, -1, -1, -1, 1, 3, 4, 5, -1, -1};
    const std::vector<int32_t> exp_rsib = {-1, 2, -1, 4, -1, -1, -1, 2, -1, -1, -1, -1};
    const bool tree_ok = (h_pos == exp_pos) && (h_rnxt == exp_rnxt) && (h_rsib == exp_rsib) &&
                         (h_mask[1 * k * k + 5 * k + 0] == 1) &&
                         (h_mask[1 * k * k + 5 * k + 1] == 1) &&
                         (h_mask[1 * k * k + 5 * k + 3] == 1) &&
                         (h_mask[1 * k * k + 5 * k + 5] == 1) &&
                         (h_mask[1 * k * k + 5 * k + 2] == 0);
    if (tree_ok) {
      std::printf("  [PASS] %-44s (bs=%u, k=%u, topk=%u bit-exact)\n",
                  "AOT BuildVerifyTree", bs, k, topk);
    } else {
      fail_msg("AOT BuildVerifyTree", "tree topology/positions/mask mismatch");
    }

    // VerifyTreeGreedy over the constructed branching tree
    // b=0: root predicts 20 (matches child 2), pos2 predicts 50 (matches child 5), pos5 predicts 99 -> accept_num=2, idx=[0,2,5,-1]
    // b=1: root predicts 11 (matches child 1), pos1 predicts 33 (matches child 3), pos3 predicts 55 (matches child 5), pos5 predicts 77 -> accept_num=3, idx=[6,7,9,11]
    const std::vector<int32_t> cands = {
        10, 15, 20, 30, 40, 50,
        10, 11, 22, 33, 44, 55,
    };
    const std::vector<int32_t> tgt_pred = {
        20, 99, 50, 99, 99, 99,
        11, 33, 88, 55, 88, 77,
    };
    auto d_cands = dev.alloc_hbm(cands.size() * 4u);
    auto d_tpred = dev.alloc_hbm(tgt_pred.size() * 4u);
    auto d_opred = dev.alloc_hbm(bs * k * 4u);
    auto d_aidx = dev.alloc_hbm(bs * max_accept * 4u);
    auto d_anum = dev.alloc_hbm(bs * 4u);
    dev.copy_h2d(d_cands.addr(), cands.data(), cands.size() * 4u);
    dev.copy_h2d(d_tpred.addr(), tgt_pred.data(), tgt_pred.size() * 4u);

    verify_tree_greedy(stream, cache, d_cands.addr(), d_ridx.addr(), d_rnxt.addr(),
                       d_rsib.addr(), d_tpred.addr(), d_opred.addr(), d_aidx.addr(),
                       d_anum.addr(), bs, k, max_accept);
    stream.sync();

    std::vector<int32_t> h_opred(bs * k), h_aidx(bs * max_accept), h_anum(bs);
    dev.copy_d2h(h_opred.data(), d_opred.addr(), h_opred.size() * 4u);
    dev.copy_d2h(h_aidx.data(), d_aidx.addr(), h_aidx.size() * 4u);
    dev.copy_d2h(h_anum.data(), d_anum.addr(), h_anum.size() * 4u);
    const std::vector<int32_t> exp_aidx = {0, 2, 5, -1, 6, 7, 9, 11};
    const std::vector<int32_t> exp_anum = {2, 3};
    const bool greedy_ok = (h_aidx == exp_aidx) && (h_anum == exp_anum) &&
                           (h_opred[0] == 20) && (h_opred[2] == 50) && (h_opred[5] == 99) &&
                           (h_opred[6] == 11) && (h_opred[7] == 33) && (h_opred[9] == 55) &&
                           (h_opred[11] == 77);
    if (greedy_ok) {
      std::printf("  [PASS] %-44s (branching tree bit-exact)\n", "AOT VerifyTreeGreedy");
    } else {
      fail_msg("AOT VerifyTreeGreedy", "greedy tree verify mismatch");
    }

    // VerifyTreeSample: target-only (parent-shared coin + sibling prob_acc + threshold_acc/single)
    // AND classic chain rejection sampling (uniform_samples[b, step-1], max(p - q, 0)).
    {
      std::vector<float> tp(static_cast<size_t>(bs) * k * vocab, 0.0f);
      // b=0 col 0: p[15]=0.1, p[20]=0.8, p[200]=0.1; col 2: p[50]=0.2, p[250]=0.8
      tp[(0 * k + 0) * vocab + 15] = 0.1f;
      tp[(0 * k + 0) * vocab + 20] = 0.8f;
      tp[(0 * k + 0) * vocab + 200] = 0.1f;
      tp[(0 * k + 2) * vocab + 50] = 0.2f;
      tp[(0 * k + 2) * vocab + 250] = 0.8f;
      // b=1 col 0: p[11]=0.1, p[22]=0.1, p[258]=0.8; col 2: p[240]=1.0
      tp[(1 * k + 0) * vocab + 11] = 0.1f;
      tp[(1 * k + 0) * vocab + 22] = 0.1f;
      tp[(1 * k + 0) * vocab + 258] = 0.8f;
      tp[(1 * k + 2) * vocab + 240] = 1.0f;

      // Parent-indexed uniform_samples:
      //   b=0: parent 0 coin=0.5 (child1 prob_acc=0.1 rej, child2 prob_acc=0.9 acc -> cur_row=2,
      //        coin=u[0,2]=0.9 -> child5 prob_acc=0.2 rej -> sample residual 250)
      //   b=1: parent 0 coin=0.25 (with thresh_acc=1.0: child1 0.1 rej, child2 0.2 rej -> sample 258;
      //        with thresh_acc=0.5: child1 0.1<0.125 rej, child2 0.2>0.125 acc -> sample 240!)
      const std::vector<float> u_samp = {
          0.5f, 0.99f, 0.9f, 0.5f, 0.5f, 0.01f,
          0.25f, 0.99f, 0.5f, 0.5f, 0.5f, 0.5f,
      };
      // u_fin[0] = 0.0f tests strict `cum > u` skipping zero-prob tokens 0..249 -> picks 250!
      const std::vector<float> u_fin = {0.0f, 0.5f};

      auto d_us = dev.alloc_hbm(u_samp.size() * 4u);
      auto d_uf = dev.alloc_hbm(u_fin.size() * 4u);
      auto d_tp = dev.alloc_hbm(tp.size() * 4u);
      dev.copy_h2d(d_us.addr(), u_samp.data(), u_samp.size() * 4u);
      dev.copy_h2d(d_uf.addr(), u_fin.data(), u_fin.size() * 4u);
      dev.copy_h2d(d_tp.addr(), tp.data(), tp.size() * 4u);

      // Case A: threshold_single=1.0, threshold_acc=1.0
      verify_tree_sample(stream, cache, d_cands.addr(), d_ridx.addr(), d_rnxt.addr(),
                         d_rsib.addr(), d_us.addr(), d_uf.addr(), d_tp.addr(),
                         AddrRef{}, d_opred.addr(), d_aidx.addr(),
                         d_anum.addr(), bs, k, max_accept, vocab,
                         k, 0u, 1.0f, 1.0f, /*use_rejection=*/false);
      stream.sync();
      dev.copy_d2h(h_opred.data(), d_opred.addr(), h_opred.size() * 4u);
      dev.copy_d2h(h_aidx.data(), d_aidx.addr(), h_aidx.size() * 4u);
      dev.copy_d2h(h_anum.data(), d_anum.addr(), h_anum.size() * 4u);
      const bool sok_a = (h_anum[0] == 1) && (h_aidx[0] == 0) && (h_aidx[1] == 2) &&
                         (h_aidx[2] == -1) && (h_opred[0] == 20) && (h_opred[2] == 250) &&
                         (h_anum[1] == 0) && (h_aidx[4] == 6) && (h_aidx[5] == -1) &&
                         (h_opred[6] == 258);
      if (sok_a) {
        std::printf("  [PASS] %-44s (V=%u, parent-coin + prob_acc + u=0 exact)\n",
                    "AOT VerifyTreeSample TargetOnly", vocab);
      } else {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "anum=[%d,%d] pred[0,2,6]=[%d,%d,%d]",
                      h_anum[0], h_anum[1], h_opred[0], h_opred[2], h_opred[6]);
        fail_msg("AOT VerifyTreeSample TargetOnly", buf);
      }

      // Case B: threshold_acc=0.5 boosts b=1 child2 (prob_acc=0.2 > 0.25*0.5=0.125 -> accept 22!)
      verify_tree_sample(stream, cache, d_cands.addr(), d_ridx.addr(), d_rnxt.addr(),
                         d_rsib.addr(), d_us.addr(), d_uf.addr(), d_tp.addr(),
                         AddrRef{}, d_opred.addr(), d_aidx.addr(),
                         d_anum.addr(), bs, k, max_accept, vocab,
                         k, 0u, 1.0f, 0.5f, /*use_rejection=*/false);
      stream.sync();
      dev.copy_d2h(h_opred.data(), d_opred.addr(), h_opred.size() * 4u);
      dev.copy_d2h(h_aidx.data(), d_aidx.addr(), h_aidx.size() * 4u);
      dev.copy_d2h(h_anum.data(), d_anum.addr(), h_anum.size() * 4u);
      const bool sok_b = (h_anum[1] == 1) && (h_aidx[4] == 6) && (h_aidx[5] == 8) &&
                         (h_opred[6] == 22) && (h_opred[8] == 240);
      if (sok_b) {
        std::printf("  [PASS] %-44s (threshold_acc=0.5 sibling cum accept exact)\n",
                    "AOT VerifyTreeSample ThreshAcc");
      } else {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "b=1 anum=%d aidx=[%d,%d] pred[6,8]=[%d,%d]",
                      h_anum[1], h_aidx[4], h_aidx[5], h_opred[6], h_opred[8]);
        fail_msg("AOT VerifyTreeSample ThreshAcc", buf);
      }

      // Case C: Classic chain rejection sampling (bs=2, k=4, uniform_cols=3, draft_cols=3)
      const uint32_t ck = 4u, cma = 4u, cuc = 3u, cdc = 3u;
      const std::vector<int32_t> c_cands = {0, 10, 20, 30,  0, 40, 50, 60};
      const std::vector<int32_t> c_ridx  = {0, 1, 2, 3,     4, 5, 6, 7};
      const std::vector<int32_t> c_rnxt  = {1, 2, 3, -1,    1, 2, 3, -1};
      const std::vector<int32_t> c_rsib  = {-1, -1, -1, -1, -1, -1, -1, -1};
      // b=0: step 1 coin=0.5, p[10]=0.8 q[10]=0.5 -> 0.25<0.8 acc;
      //      step 2 coin=0.6, p[20]=0.2 q[20]=0.5 -> 0.30>=0.2 rej -> sample max(p-q,0) at row 1 -> 250
      // b=1: step 1..3 all acc (p=0.9,q=0.5,coin=0.1) -> all_accepted bonus samples pure p at row 3 -> 258
      const std::vector<float> c_us = {0.5f, 0.6f, 0.1f,  0.1f, 0.1f, 0.1f};
      const std::vector<float> c_uf = {0.0f, 0.5f};
      std::vector<float> c_tp(static_cast<size_t>(bs) * ck * vocab, 0.0f);
      std::vector<float> c_dp(static_cast<size_t>(bs) * cdc * vocab, 0.0f);
      c_tp[(0 * ck + 0) * vocab + 10] = 0.8f; c_dp[(0 * cdc + 0) * vocab + 10] = 0.5f;
      c_tp[(0 * ck + 1) * vocab + 20] = 0.2f; c_dp[(0 * cdc + 1) * vocab + 20] = 0.5f;
      c_tp[(0 * ck + 1) * vocab + 250] = 0.8f; c_dp[(0 * cdc + 1) * vocab + 250] = 0.1f;
      c_tp[(1 * ck + 0) * vocab + 40] = 0.9f; c_dp[(1 * cdc + 0) * vocab + 40] = 0.5f;
      c_tp[(1 * ck + 1) * vocab + 50] = 0.9f; c_dp[(1 * cdc + 1) * vocab + 50] = 0.5f;
      c_tp[(1 * ck + 2) * vocab + 60] = 0.9f; c_dp[(1 * cdc + 2) * vocab + 60] = 0.5f;
      c_tp[(1 * ck + 3) * vocab + 258] = 1.0f;

      auto dc_c = dev.alloc_hbm(c_cands.size() * 4u);
      auto dc_ri = dev.alloc_hbm(c_ridx.size() * 4u);
      auto dc_rn = dev.alloc_hbm(c_rnxt.size() * 4u);
      auto dc_rs = dev.alloc_hbm(c_rsib.size() * 4u);
      auto dc_us = dev.alloc_hbm(c_us.size() * 4u);
      auto dc_uf = dev.alloc_hbm(c_uf.size() * 4u);
      auto dc_tp = dev.alloc_hbm(c_tp.size() * 4u);
      auto dc_dp = dev.alloc_hbm(c_dp.size() * 4u);
      auto dc_op = dev.alloc_hbm(bs * ck * 4u);
      auto dc_ai = dev.alloc_hbm(bs * cma * 4u);
      auto dc_an = dev.alloc_hbm(bs * 4u);
      dev.copy_h2d(dc_c.addr(), c_cands.data(), c_cands.size() * 4u);
      dev.copy_h2d(dc_ri.addr(), c_ridx.data(), c_ridx.size() * 4u);
      dev.copy_h2d(dc_rn.addr(), c_rnxt.data(), c_rnxt.size() * 4u);
      dev.copy_h2d(dc_rs.addr(), c_rsib.data(), c_rsib.size() * 4u);
      dev.copy_h2d(dc_us.addr(), c_us.data(), c_us.size() * 4u);
      dev.copy_h2d(dc_uf.addr(), c_uf.data(), c_uf.size() * 4u);
      dev.copy_h2d(dc_tp.addr(), c_tp.data(), c_tp.size() * 4u);
      dev.copy_h2d(dc_dp.addr(), c_dp.data(), c_dp.size() * 4u);

      verify_tree_sample(stream, cache, dc_c.addr(), dc_ri.addr(), dc_rn.addr(), dc_rs.addr(),
                         dc_us.addr(), dc_uf.addr(), dc_tp.addr(), dc_dp.addr(),
                         dc_op.addr(), dc_ai.addr(), dc_an.addr(),
                         bs, ck, cma, vocab, cuc, cdc, 1.0f, 1.0f, /*use_rejection=*/true);
      stream.sync();
      std::vector<int32_t> hc_op(bs * ck), hc_ai(bs * cma), hc_an(bs);
      dev.copy_d2h(hc_op.data(), dc_op.addr(), hc_op.size() * 4u);
      dev.copy_d2h(hc_ai.data(), dc_ai.addr(), hc_ai.size() * 4u);
      dev.copy_d2h(hc_an.data(), dc_an.addr(), hc_an.size() * 4u);
      const bool sok_c = (hc_an[0] == 1) && (hc_op[0] == 10) && (hc_op[1] == 250) &&
                         (hc_an[1] == 3) && (hc_op[4] == 40) && (hc_op[5] == 50) &&
                         (hc_op[6] == 60) && (hc_op[7] == 258);
      if (sok_c) {
        std::printf("  [PASS] %-44s (chain coin[step-1] + bonus exact)\n",
                    "AOT VerifyTreeSample Rejection");
      } else {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "anum=[%d,%d] op0=[%d,%d] op1=[%d,%d,%d,%d]",
                      hc_an[0], hc_an[1], hc_op[0], hc_op[1],
                      hc_op[4], hc_op[5], hc_op[6], hc_op[7]);
        fail_msg("AOT VerifyTreeSample Rejection", buf);
      }
    }
  }

  // 2j. Hardware-safety fail-fast negative checks (SFU LUT ELF & >24 TPC boxes rejected cleanly)
  {
    const std::string kLutSrc =
        "void main(tensor in0, tensor out0) {\n"
        "  int5 coord = {0, 0, 0, 0, 0};\n"
        "  float64 x = v_f32_ld_tnsr_b(coord, in0);\n"
        "  float64 s = v_f32_reduce_add(x);\n"
        "  v_f32_st_tnsr(coord, out0, s);\n"
        "}\n";
    bool lut_rejected = false;
    try {
      (void)cache.compile_or_get("test06_neg_sfu_lut", kLutSrc);
    } catch (const std::exception& e) {
      const std::string msg = e.what();
      if (msg.find("SFU LUT") != std::string::npos ||
          msg.find("specialFunctionUsed") != std::string::npos) {
        lut_rejected = true;
      }
    }
    if (lut_rejected) {
      std::printf("  [PASS] %-44s (specialFunctionUsed!=0 rejected pre-load)\n",
                  "2j. SFU-LUT ELF fail-fast guard");
    } else {
      fail_msg("2j. SFU-LUT ELF fail-fast guard", "expected exception rejecting SFU LUT kernel");
    }

    const TpcKernel& dummy_k = cache.load_aot("common/embedding_bf16");
    auto d_dummy = dev.alloc_hbm(4096);
    TpcLaunchParams bad_lp{};
    bad_lp.grid = {1u, 25u, 1u, 1u, 1u};
    bad_lp.box = {1u, 1u, 1u, 1u, 1u};
    bool grid_rejected = false;
    try {
      stream.tpc(dummy_k,
                 {TensorDesc::read(d_dummy.addr(), DType::BF16, {128u, 25u}),
                  TensorDesc::read(d_dummy.addr(), DType::BF16, {128u}),
                  TensorDesc::write(d_dummy.addr(), DType::BF16, {128u, 25u})},
                 bad_lp);
    } catch (const std::invalid_argument&) {
      grid_rejected = true;
    }
    if (grid_rejected) {
      std::printf("  [PASS] %-44s (25 boxes rejected pre-dispatch)\n",
                  "2j. TPC >24-box fail-fast guard");
    } else {
      fail_msg("2j. TPC >24-box fail-fast guard", "expected invalid_argument for 25 TPC boxes");
    }
  }
}

// =============================================================================
// Section 3: 48 MiB SRAM FlashAttention & FlashInfer-Aligned Paged Attention
// =============================================================================
void run_section3_sram_attention(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 3: 48 MiB SRAM FlashAttention & Paged Attention ---\n");
  auto sram = dev.sram_arena();

  auto run_dense_attn_case = [&](const char* label, const AttentionConfig& cfg,
                                 size_t sram_cap = kDefaultDataSramCapacityBytes) {
    const auto plan = AttentionPlan::plan(cfg, sram_cap);
    std::vector<float> rq(static_cast<size_t>(cfg.num_q_heads) * cfg.q_len * cfg.head_dim);
    std::vector<float> rk(static_cast<size_t>(cfg.num_kv_heads) * cfg.kv_len * cfg.head_dim);
    std::vector<float> rv(rk.size());
    for (size_t i = 0; i < rq.size(); ++i) rq[i] = det_val(50000 + i, 0.8f);
    for (size_t i = 0; i < rk.size(); ++i) rk[i] = det_val(60000 + i, 0.8f);
    for (size_t i = 0; i < rv.size(); ++i) rv[i] = det_val(70000 + i, 0.8f);

    std::vector<float> qq, qk, qv;
    auto hq = to_bf16_vec(rq, &qq);
    auto hk = to_bf16_vec(rk, &qk);
    auto hv = to_bf16_vec(rv, &qv);

    auto dq = dev.alloc_hbm(hq.size() * 2u);
    auto dk = dev.alloc_hbm(hk.size() * 2u);
    auto dv = dev.alloc_hbm(hv.size() * 2u);
    auto dout = dev.alloc_hbm(hq.size() * 2u);
    dev.copy_h2d(dq.addr(), hq.data(), hq.size() * 2u);
    dev.copy_h2d(dk.addr(), hk.data(), hk.size() * 2u);
    dev.copy_h2d(dv.addr(), hv.data(), hv.size() * 2u);

    stream.begin_capture();
    flash_attention_sram(stream, cache, sram, plan, dq.addr(), dk.addr(), dv.addr(), dout.addr());
    auto exec = stream.end_capture();
    stream.launch(exec);
    stream.sync();

    std::vector<uint16_t> ho(hq.size());
    dev.copy_d2h(ho.data(), dout.addr(), ho.size() * 2u);
    const std::string out_sha = sha256_hex(
        reinterpret_cast<const uint8_t*>(ho.data()), ho.size() * sizeof(uint16_t));
    const auto ref = attention_ref_f64(cfg, qq, qk, qv);
    std::printf("  [INFO] %s: SRAM=%.2f MiB, head_groups/pass=%u/%u, MME=%zu, TPC=%zu, VSOB=%zu, sha256=%s\n",
                label, plan.sram_bytes_required / (1024.0 * 1024.0),
                plan.head_groups_per_pass, cfg.num_kv_heads,
                exec.num_mme_ops(), exec.num_tpc_ops(), exec.num_virtual_sob_waits(),
                out_sha.c_str());
    verify_vec_close(label, from_bf16_vec(ho), ref, 2.5e-2, 2.5e-2);
  };

  // 3a: Multi-tile GQA Causal Prefill (HND)
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 512; cfg.kv_len = 512;
    cfg.tile_q = 256; cfg.tile_k = 256;
    cfg.causal = true;
    run_dense_attn_case("3a. SRAM FlashAttn GQA Causal HND 512x512", cfg);
  }

  // 3b: Multi-tile GQA Causal + Softcap + Non-Multiple NHD 300x300
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 8; cfg.num_kv_heads = 2; cfg.head_dim = 128;
    cfg.q_len = 300; cfg.kv_len = 300;
    cfg.tile_q = 128; cfg.tile_k = 256;
    cfg.softcap = 30.0f;
    cfg.causal = true;
    cfg.q_layout = cfg.kv_layout = cfg.out_layout = KvLayout::NHD;
    run_dense_attn_case("3b. SRAM FlashAttn Softcap NHD 300x300", cfg);
  }

  // 3c: Decode Attention (S_q=16, S_kv=1024, NHD)
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 16; cfg.kv_len = 1024;
    cfg.tile_q = 16; cfg.tile_k = 256;
    cfg.causal = true;
    cfg.q_start_offset = 1008;
    cfg.q_layout = cfg.kv_layout = cfg.out_layout = KvLayout::NHD;
    run_dense_attn_case("3c. SRAM FlashAttn Decode NHD 16x1024", cfg);
  }

  // 3d: FlashInfer-Aligned Paged Attention with Shuffled Physical Pages
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 16; cfg.kv_len = 300;
    cfg.tile_q = 16; cfg.tile_k = 256;
    cfg.causal = true;
    cfg.q_start_offset = 284;
    cfg.q_layout = cfg.kv_layout = cfg.out_layout = KvLayout::NHD;

    const uint32_t page_size = 16, num_pages = 32, max_slots = page_size * num_pages;
    const std::vector<int32_t> page_table = {
        19, 3, 27, 8, 1, 14, 30, 5, 22, 11, 0, 25, 16, 7, 29, 4, 18, 9, 24};  // 19 pages >= ceil(300/16)

    const auto plan = AttentionPlan::plan(cfg);
    const auto gather_idx = plan.build_paged_gather_indices(page_table, page_size, max_slots);

    std::vector<float> rq(cfg.q_len * cfg.num_q_heads * cfg.head_dim);
    std::vector<float> rk(cfg.kv_len * cfg.num_kv_heads * cfg.head_dim);
    std::vector<float> rv(rk.size());
    for (size_t i = 0; i < rq.size(); ++i) rq[i] = det_val(80000 + i, 0.8f);
    for (size_t i = 0; i < rk.size(); ++i) rk[i] = det_val(85000 + i, 0.8f);
    for (size_t i = 0; i < rv.size(); ++i) rv[i] = det_val(90000 + i, 0.8f);

    std::vector<float> qq, qk, qv;
    auto hq = to_bf16_vec(rq, &qq);
    auto hk = to_bf16_vec(rk, &qk);
    auto hv = to_bf16_vec(rv, &qv);

    std::vector<int32_t> slots(cfg.kv_len);
    for (uint32_t t = 0; t < cfg.kv_len; ++t) {
      slots[t] = page_table[t / page_size] * static_cast<int32_t>(page_size) +
                 static_cast<int32_t>(t % page_size);
    }

    auto dq = dev.alloc_hbm(hq.size() * 2u);
    auto dk = dev.alloc_hbm(hk.size() * 2u);
    auto dv = dev.alloc_hbm(hv.size() * 2u);
    auto dslots = dev.alloc_hbm(slots.size() * 4u);
    auto dkc = dev.alloc_hbm(static_cast<size_t>(max_slots) * cfg.num_kv_heads * cfg.head_dim * 2u);
    auto dvc = dev.alloc_hbm(static_cast<size_t>(max_slots) * cfg.num_kv_heads * cfg.head_dim * 2u);
    auto dgidx = dev.alloc_hbm(gather_idx.size() * 4u);
    auto dout = dev.alloc_hbm(hq.size() * 2u);

    dev.memset_u32(dkc.addr(), 0, dkc.size);
    dev.memset_u32(dvc.addr(), 0, dvc.size);
    dev.copy_h2d(dq.addr(), hq.data(), hq.size() * 2u);
    dev.copy_h2d(dk.addr(), hk.data(), hk.size() * 2u);
    dev.copy_h2d(dv.addr(), hv.data(), hv.size() * 2u);
    dev.copy_h2d(dslots.addr(), slots.data(), slots.size() * 4u);
    dev.copy_h2d(dgidx.addr(), gather_idx.data(), gather_idx.size() * 4u);

    // Scatter K/V into shuffled physical pages using kv_store_inplace, then run paged_attention_sram!
    stream.begin_capture();
    kv_store_inplace(stream, cache, dk.addr(), dv.addr(), dslots.addr(),
                     dkc.addr(), dvc.addr(), cfg.kv_len, cfg.num_kv_heads, cfg.head_dim, max_slots);
    paged_attention_sram(stream, cache, sram, plan, dq.addr(), dkc.addr(), dvc.addr(),
                         dgidx.addr(), max_slots, dout.addr());
    auto exec = stream.end_capture();
    stream.launch(exec);
    stream.sync();

    std::vector<uint16_t> ho(hq.size());
    dev.copy_d2h(ho.data(), dout.addr(), ho.size() * 2u);
    const auto ref = attention_ref_f64(cfg, qq, qk, qv);
    verify_vec_close("3d. FlashInfer PagedAttn (shuffled pages)", from_bf16_vec(ho), ref, 2.5e-2, 2.5e-2);

    // 3d-compiled: verify CompiledAttention::compile_paged + launch_paged bit-exact parity
    {
      auto cp = CompiledAttention::compile_paged(stream, cache, sram, plan, max_slots);
      auto dout_cp = dev.alloc_hbm(hq.size() * 2u);
      cp.launch_paged(stream, dq.addr(), dkc.addr(), dvc.addr(), dgidx.addr(), dout_cp.addr());
      stream.sync();
      std::vector<uint16_t> ho_cp(hq.size());
      dev.copy_d2h(ho_cp.data(), dout_cp.addr(), ho_cp.size() * 2u);
      if (cp.is_paged() && cp.num_segments() == 1u && ho_cp == ho) {
        std::printf("  [PASS] %-44s (segs=1, bit-exact vs paged_attention_sram)\n",
                    "3d-compiled. CompiledAttention::paged");
      } else {
        fail_msg("3d-compiled. CompiledAttention::paged", "mismatch vs paged_attention_sram");
      }
    }
  }

  // 3e: Split-Head SRAM Pass (force head_groups_per_pass = 2 < H_kv = 4)
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 256; cfg.kv_len = 512;
    cfg.tile_q = 256; cfg.tile_k = 256;
    cfg.causal = true;
    cfg.q_layout = cfg.kv_layout = cfg.out_layout = KvLayout::NHD;
    // 1 KV group = ~2.9 MiB, 2 KV groups = ~5.8 MiB -> cap at 7 MiB forces head_groups_per_pass = 2!
    run_dense_attn_case("3e. SRAM FlashAttn Split-Head Pass (2/4)", cfg, 7ull * 1024 * 1024);
  }

  // 3f: Sliding Window SRAM FlashAttention (window_size = 128, early KV tile skipping)
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 512; cfg.kv_len = 512;
    cfg.tile_q = 128; cfg.tile_k = 128;
    cfg.causal = true;
    cfg.window_size = 128;
    cfg.q_layout = cfg.kv_layout = cfg.out_layout = KvLayout::NHD;

    AttentionConfig full_cfg = cfg;
    full_cfg.window_size = 0;
    const auto win_plan = AttentionPlan::plan(cfg);
    const auto full_plan = AttentionPlan::plan(full_cfg);
    if (win_plan.estimated_mme_ops >= full_plan.estimated_mme_ops) {
      fail_msg("3f. Sliding Window tile skip", "window_size=128 did not skip any KV tiles");
    }
    run_dense_attn_case("3f. SRAM FlashAttn SlidingWindow w=128", cfg);

    // 3f-noncausal: Hardcoded exact counterexample (Q=K=0, V=[2,6], window_size=1, causal=false -> [2,6])
    // Tests public window contract [q - window + 1, q] independently of attention_ref_f64!
    {
      AttentionConfig wcfg{};
      wcfg.num_q_heads = 2; wcfg.num_kv_heads = 2; wcfg.head_dim = 64;
      wcfg.q_len = 2; wcfg.kv_len = 2;
      wcfg.tile_q = 2; wcfg.tile_k = 128;
      wcfg.causal = false;
      wcfg.window_size = 1;
      wcfg.q_layout = wcfg.kv_layout = wcfg.out_layout = KvLayout::NHD;

      const auto wplan = AttentionPlan::plan(wcfg);
      const size_t n = static_cast<size_t>(2u) * 2u * 64u;
      std::vector<uint16_t> hq(n, 0u), hk(n, 0u), hv(n, 0u);
      const uint16_t bf2 = f32_to_bf16(2.0f), bf6 = f32_to_bf16(6.0f);
      for (size_t i = 0; i < 2u * 64u; ++i) hv[i] = bf2;
      for (size_t i = 2u * 64u; i < n; ++i) hv[i] = bf6;

      auto dq = dev.alloc_hbm(n * 2u), dk = dev.alloc_hbm(n * 2u),
           dv = dev.alloc_hbm(n * 2u), dout = dev.alloc_hbm(n * 2u);
      dev.copy_h2d(dq.addr(), hq.data(), n * 2u);
      dev.copy_h2d(dk.addr(), hk.data(), n * 2u);
      dev.copy_h2d(dv.addr(), hv.data(), n * 2u);

      stream.begin_capture();
      flash_attention_sram(stream, cache, sram, wplan, dq.addr(), dk.addr(), dv.addr(), dout.addr());
      auto exec = stream.end_capture();
      stream.launch(exec);
      stream.sync();

      std::vector<uint16_t> ho(n);
      dev.copy_d2h(ho.data(), dout.addr(), n * 2u);
      bool exact_26 = true;
      for (size_t i = 0; i < 2u * 64u; ++i) {
        if (ho[i] != bf2) { exact_26 = false; break; }
      }
      for (size_t i = 2u * 64u; i < n && exact_26; ++i) {
        if (ho[i] != bf6) { exact_26 = false; break; }
      }
      if (exact_26) {
        std::printf("  [PASS] %-44s (Q=K=0, V=[2,6], w=1, causal=false -> [2,6] exact)\n",
                    "3f-noncausal. SlidingWindow hardcoded [2,6]");
      } else {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "tok0=%g tok1=%g (expected [2, 6])",
                      bf16_to_f32(ho[0]), bf16_to_f32(ho[2u * 64u]));
        fail_msg("3f-noncausal. SlidingWindow hardcoded [2,6]", buf);
      }
    }

    // Also verify larger non-causal sliding window (causal=false, window_size=128)
    cfg.causal = false;
    run_dense_attn_case("3f-nc. SRAM FlashAttn NonCausal w=128", cfg);
  }

  // 3g: FlashInfer-Aligned Heterogeneous Ragged-Batch Paged Attention
  //     4 mixed requests (2 decode + 1 chunked prefill + 1 prefill) sharing ONE shuffled KV pool!
  {
    AttentionConfig shared{};
    shared.num_q_heads = 16; shared.num_kv_heads = 4; shared.head_dim = 128;
    shared.tile_q = 128; shared.tile_k = 256;
    shared.causal = true;
    shared.q_layout = shared.kv_layout = shared.out_layout = KvLayout::NHD;

    constexpr uint32_t page_size = 16, num_pages = 80, max_slots = page_size * num_pages;
    // Build a deterministic permutation of [0..79] so every request owns disjoint physical pages
    std::vector<int32_t> perm(num_pages);
    for (uint32_t i = 0; i < num_pages; ++i) perm[i] = static_cast<int32_t>((i * 37u + 11u) % num_pages);

    struct ReqSpec {
      uint32_t q_len;
      uint32_t kv_len;
      uint32_t q_start;
    };
    const std::vector<ReqSpec> specs = {
        {1u, 64u, 63u},    // decode short
        {1u, 300u, 299u},  // decode multi-tile
        {16u, 192u, 176u}, // chunked prefill
        {32u, 320u, 288u}, // prefill multi-tile
    };

    std::vector<BatchAttentionRequest> reqs;
    std::vector<std::vector<float>> req_qq(specs.size()), req_qk(specs.size()), req_qv(specs.size());
    std::vector<uint16_t> h_q_packed;
    std::vector<uint16_t> h_k_scatter, h_v_scatter;
    std::vector<int32_t> h_slots_scatter;

    uint32_t page_cursor = 0;
    for (size_t r = 0; r < specs.size(); ++r) {
      const uint32_t ql = specs[r].q_len;
      const uint32_t kvl = specs[r].kv_len;
      const uint32_t need_pages = (kvl + page_size - 1u) / page_size;
      BatchAttentionRequest req{};
      req.q_len = ql;
      req.kv_len = kvl;
      req.q_start_offset = specs[r].q_start;
      req.page_table.assign(perm.begin() + page_cursor, perm.begin() + page_cursor + need_pages);
      reqs.push_back(req);
      page_cursor += need_pages;

      std::vector<float> rq(static_cast<size_t>(ql) * shared.num_q_heads * shared.head_dim);
      std::vector<float> rk(static_cast<size_t>(kvl) * shared.num_kv_heads * shared.head_dim);
      std::vector<float> rv(rk.size());
      for (size_t i = 0; i < rq.size(); ++i) rq[i] = det_val(91000 + r * 50000ull + i, 0.8f);
      for (size_t i = 0; i < rk.size(); ++i) rk[i] = det_val(92000 + r * 50000ull + i, 0.8f);
      for (size_t i = 0; i < rv.size(); ++i) rv[i] = det_val(93000 + r * 50000ull + i, 0.8f);
      auto hq = to_bf16_vec(rq, &req_qq[r]);
      auto hk = to_bf16_vec(rk, &req_qk[r]);
      auto hv = to_bf16_vec(rv, &req_qv[r]);
      h_q_packed.insert(h_q_packed.end(), hq.begin(), hq.end());
      h_k_scatter.insert(h_k_scatter.end(), hk.begin(), hk.end());
      h_v_scatter.insert(h_v_scatter.end(), hv.begin(), hv.end());
      for (uint32_t t = 0; t < kvl; ++t) {
        h_slots_scatter.push_back(req.page_table[t / page_size] * static_cast<int32_t>(page_size) +
                                  static_cast<int32_t>(t % page_size));
      }
    }

    const auto bplan = BatchAttentionPlan::plan(shared, reqs, page_size, max_slots);
    const uint32_t total_kv_tokens = static_cast<uint32_t>(h_slots_scatter.size());

    auto dq = dev.alloc_hbm(h_q_packed.size() * 2u);
    auto dk = dev.alloc_hbm(h_k_scatter.size() * 2u);
    auto dv = dev.alloc_hbm(h_v_scatter.size() * 2u);
    auto dslots = dev.alloc_hbm(h_slots_scatter.size() * 4u);
    auto dkc = dev.alloc_hbm(static_cast<size_t>(max_slots) * shared.num_kv_heads * shared.head_dim * 2u);
    auto dvc = dev.alloc_hbm(static_cast<size_t>(max_slots) * shared.num_kv_heads * shared.head_dim * 2u);
    auto dgidx = dev.alloc_hbm(bplan.flat_gather_indices.size() * 4u);
    auto dout = dev.alloc_hbm(h_q_packed.size() * 2u);

    dev.memset_u32(dkc.addr(), 0, dkc.size);
    dev.memset_u32(dvc.addr(), 0, dvc.size);
    dev.copy_h2d(dq.addr(), h_q_packed.data(), h_q_packed.size() * 2u);
    dev.copy_h2d(dk.addr(), h_k_scatter.data(), h_k_scatter.size() * 2u);
    dev.copy_h2d(dv.addr(), h_v_scatter.data(), h_v_scatter.size() * 2u);
    dev.copy_h2d(dslots.addr(), h_slots_scatter.data(), h_slots_scatter.size() * 4u);
    dev.copy_h2d(dgidx.addr(), bplan.flat_gather_indices.data(), bplan.flat_gather_indices.size() * 4u);

    stream.begin_capture();
    kv_store_inplace(stream, cache, dk.addr(), dv.addr(), dslots.addr(),
                     dkc.addr(), dvc.addr(), total_kv_tokens, shared.num_kv_heads, shared.head_dim, max_slots);
    batch_paged_attention_sram(stream, cache, sram, bplan, dq.addr(), dkc.addr(), dvc.addr(),
                               dgidx.addr(), max_slots, dout.addr());
    auto exec = stream.end_capture();
    stream.launch(exec);
    stream.sync();

    std::vector<uint16_t> h_out_packed(h_q_packed.size());
    dev.copy_d2h(h_out_packed.data(), dout.addr(), h_out_packed.size() * 2u);
    const auto got_packed = from_bf16_vec(h_out_packed);

    std::printf("  [INFO] 3g. BatchPagedAttn (4 mixed reqs, total_q=%u): MME=%zu, TPC=%zu, VSOB=%zu\n",
                bplan.total_q_tokens, exec.num_mme_ops(), exec.num_tpc_ops(),
                exec.num_virtual_sob_waits());
    for (size_t r = 0; r < reqs.size(); ++r) {
      const size_t q_stride = static_cast<size_t>(shared.num_q_heads) * shared.head_dim;
      const size_t off = static_cast<size_t>(bplan.q_token_offsets[r]) * q_stride;
      const size_t cnt = static_cast<size_t>(reqs[r].q_len) * q_stride;
      std::vector<float> got_slice(got_packed.begin() + off, got_packed.begin() + off + cnt);
      const auto ref = attention_ref_f64(bplan.requests[r].cfg, req_qq[r], req_qk[r], req_qv[r]);
      char lbl[80];
      std::snprintf(lbl, sizeof(lbl), "3g. BatchPagedAttn req#%zu (q=%u,kv=%u)",
                    r, reqs[r].q_len, reqs[r].kv_len);
      verify_vec_close(lbl, got_slice, ref, 2.5e-2, 2.5e-2);
    }

    // 3g-hnd: HND kv_store_inplace + CompiledAttention::compile_batch_paged (HND) +
    //         2x unsynced multi-layer hot-patch replay + exact bit parity vs 3g NHD!
    {
      AttentionConfig shared_hnd = shared;
      shared_hnd.kv_layout = KvLayout::HND;
      const auto bplan_hnd = BatchAttentionPlan::plan(shared_hnd, reqs, page_size, max_slots);
      std::vector<int32_t> h_slots_hnd;
      h_slots_hnd.reserve(h_slots_scatter.size());
      for (int32_t slot : h_slots_scatter) {
        const int32_t page = slot / static_cast<int32_t>(page_size);
        const int32_t off = slot % static_cast<int32_t>(page_size);
        h_slots_hnd.push_back(page * static_cast<int32_t>(shared.num_kv_heads * page_size) + off);
      }

      auto dslots_hnd = dev.alloc_hbm(h_slots_hnd.size() * 4u);
      auto dkc_hnd = dev.alloc_hbm(dkc.size);
      auto dvc_hnd = dev.alloc_hbm(dvc.size);
      auto dgidx_hnd = dev.alloc_hbm(bplan_hnd.flat_gather_indices.size() * 4u);
      auto dout_a = dev.alloc_hbm(h_q_packed.size() * 2u);
      // Distinct second layer (negated Q & V) to verify unsynced multi-layer hot-patch replay!
      std::vector<uint16_t> h_q2(h_q_packed.size());
      for (size_t i = 0; i < h_q_packed.size(); ++i) h_q2[i] = static_cast<uint16_t>(h_q_packed[i] ^ 0x8000u);
      std::vector<uint16_t> h_v2(h_v_scatter.size());
      for (size_t i = 0; i < h_v_scatter.size(); ++i) h_v2[i] = static_cast<uint16_t>(h_v_scatter[i] ^ 0x8000u);
      auto dq2 = dev.alloc_hbm(h_q2.size() * 2u);
      auto dv2 = dev.alloc_hbm(h_v2.size() * 2u);
      auto dkc_hnd2 = dev.alloc_hbm(dkc.size);
      auto dvc_hnd2 = dev.alloc_hbm(dvc.size);
      auto dout_b = dev.alloc_hbm(h_q2.size() * 2u);

      dev.memset_u32(dkc_hnd.addr(), 0, dkc_hnd.size);
      dev.memset_u32(dvc_hnd.addr(), 0, dvc_hnd.size);
      dev.memset_u32(dkc_hnd2.addr(), 0, dkc_hnd2.size);
      dev.memset_u32(dvc_hnd2.addr(), 0, dvc_hnd2.size);
      dev.memset_u32(dout_a.addr(), 0x7FC17FC1u, dout_a.size);
      dev.memset_u32(dout_b.addr(), 0x7FC27FC2u, dout_b.size);
      dev.copy_h2d(dslots_hnd.addr(), h_slots_hnd.data(), h_slots_hnd.size() * 4u);
      dev.copy_h2d(dgidx_hnd.addr(), bplan_hnd.flat_gather_indices.data(),
                   bplan_hnd.flat_gather_indices.size() * 4u);
      dev.copy_h2d(dq2.addr(), h_q2.data(), h_q2.size() * 2u);
      dev.copy_h2d(dv2.addr(), h_v2.data(), h_v2.size() * 2u);

      kv_store_inplace(stream, cache, dk.addr(), dv.addr(), dslots_hnd.addr(),
                       dkc_hnd.addr(), dvc_hnd.addr(), total_kv_tokens,
                       shared.num_kv_heads, shared.head_dim, max_slots,
                       KvLayout::HND, page_size);
      kv_store_inplace(stream, cache, dk.addr(), dv2.addr(), dslots_hnd.addr(),
                       dkc_hnd2.addr(), dvc_hnd2.addr(), total_kv_tokens,
                       shared.num_kv_heads, shared.head_dim, max_slots,
                       KvLayout::HND, page_size);
      auto compiled = CompiledAttention::compile_batch_paged(
          stream, cache, sram, bplan_hnd, max_slots);
      // Launch Layer A and Layer B back-to-back WITHOUT sync between them!
      compiled.launch_paged(stream, dq.addr(), dkc_hnd.addr(), dvc_hnd.addr(),
                            dgidx_hnd.addr(), dout_a.addr());
      compiled.launch_paged(stream, dq2.addr(), dkc_hnd2.addr(), dvc_hnd2.addr(),
                            dgidx_hnd.addr(), dout_b.addr());
      stream.sync();

      std::vector<uint16_t> h_out_a(h_q_packed.size()), h_out_b(h_q2.size());
      dev.copy_d2h(h_out_a.data(), dout_a.addr(), h_out_a.size() * 2u);
      dev.copy_d2h(h_out_b.data(), dout_b.addr(), h_out_b.size() * 2u);
      size_t hnd_diffs = 0u;
      for (size_t i = 0; i < h_out_a.size(); ++i) {
        if (h_out_a[i] != h_out_packed[i]) ++hnd_diffs;
      }
      if (hnd_diffs == 0u && compiled.num_segments() == 1u) {
        std::printf("  [PASS] 3g-hnd. HND kv_store + CompiledBatchPaged parity (0/%zu diffs, segs=%zu)\n",
                    h_out_a.size(), compiled.num_segments());
      } else {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "diffs=%zu/%zu segs=%zu",
                      hnd_diffs, h_out_a.size(), compiled.num_segments());
        fail_msg("3g-hnd. HND kv_store + CompiledBatchPaged parity", buf);
      }
      const auto got_b = from_bf16_vec(h_out_b);
      for (size_t r = 0; r < reqs.size(); ++r) {
        const size_t q_stride = static_cast<size_t>(shared.num_q_heads) * shared.head_dim;
        const size_t off = static_cast<size_t>(bplan_hnd.q_token_offsets[r]) * q_stride;
        const size_t cnt = static_cast<size_t>(reqs[r].q_len) * q_stride;
        std::vector<float> got_slice(got_b.begin() + off, got_b.begin() + off + cnt);
        std::vector<float> q2_f(req_qq[r].size()), v2_f(req_qv[r].size());
        for (size_t i = 0; i < q2_f.size(); ++i) q2_f[i] = -req_qq[r][i];
        for (size_t i = 0; i < v2_f.size(); ++i) v2_f[i] = -req_qv[r][i];
        const auto ref2 = attention_ref_f64(bplan.requests[r].cfg, q2_f, req_qk[r], v2_f);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "3g-hnd-layerB. CompiledBatchPaged req#%zu", r);
        verify_vec_close(lbl, got_slice, ref2, 2.5e-2, 2.5e-2);
      }

      // 3g-hnd-logical: verify HND logical_slots=true (page*page_size + off) bit-exact vs
      // pre-scaled HND, plus head_dim=256 (pow2 page_size=64) and non-pow2 page_size=12 with -1 skips.
      {
        auto dkc_log = dev.alloc_hbm(dkc.size);
        auto dvc_log = dev.alloc_hbm(dvc.size);
        dev.memset_u32(dkc_log.addr(), 0, dkc_log.size);
        dev.memset_u32(dvc_log.addr(), 0, dvc_log.size);
        kv_store_inplace(stream, cache, dk.addr(), dv.addr(), dslots.addr(),
                         dkc_log.addr(), dvc_log.addr(), total_kv_tokens,
                         shared.num_kv_heads, shared.head_dim, max_slots,
                         KvLayout::HND, page_size, /*logical_slots=*/true);
        stream.sync();
        std::vector<uint16_t> h_k_ref(dkc.size / 2u), h_k_got(dkc.size / 2u);
        std::vector<uint16_t> h_v_ref(dvc.size / 2u), h_v_got(dvc.size / 2u);
        dev.copy_d2h(h_k_ref.data(), dkc_hnd.addr(), dkc.size);
        dev.copy_d2h(h_k_got.data(), dkc_log.addr(), dkc.size);
        dev.copy_d2h(h_v_ref.data(), dvc_hnd.addr(), dvc.size);
        dev.copy_d2h(h_v_got.data(), dvc_log.addr(), dvc.size);
        size_t log_diffs = 0u;
        for (size_t i = 0; i < h_k_ref.size(); ++i) {
          if (h_k_ref[i] != h_k_got[i] || h_v_ref[i] != h_v_got[i]) ++log_diffs;
        }
        if (log_diffs != 0u) {
          fail_msg("3g-hnd-logical. HND logical_slots parity vs pre-scaled",
                   ("diffs=" + std::to_string(log_diffs)).c_str());
        }

        // Case A: Dh=256, pow2 page_size=64, H_kv=4; Case B: Dh=128, non-pow2 page_size=12, H_kv=4.
        struct HndCase { const char* name; uint32_t d; uint32_t hkv; uint32_t ps; uint32_t npages; };
        const HndCase cases[2] = {
            {"Dh=256/ps=64", 256u, 4u, 64u, 10u},
            {"Dh=128/ps=12", 128u, 4u, 12u, 10u},
        };
        for (const auto& tc : cases) {
          const uint32_t ntok = 19u;
          const uint32_t c_max_slots = tc.npages * tc.ps;
          std::vector<int32_t> h_sl(ntok);
          for (uint32_t t = 0; t < ntok; ++t) {
            if (t % 5u == 2u) {
              h_sl[t] = -1;  // padded token must be skipped cleanly
            } else {
              const uint32_t pg = (t * 3u + 1u) % tc.npages;
              const uint32_t off = (t * 7u + 3u) % tc.ps;
              h_sl[t] = static_cast<int32_t>(pg * tc.ps + off);
            }
          }
          std::vector<uint16_t> h_ki(static_cast<size_t>(ntok) * tc.hkv * tc.d);
          std::vector<uint16_t> h_vi(h_ki.size());
          for (size_t i = 0; i < h_ki.size(); ++i) {
            h_ki[i] = static_cast<uint16_t>(0x3C00u + (i % 997u));
            h_vi[i] = static_cast<uint16_t>(0x4000u + ((i * 3u) % 991u));
          }
          const size_t c_elems = static_cast<size_t>(c_max_slots) * tc.hkv * tc.d;
          std::vector<uint16_t> ref_k(c_elems, 0x7F01u), ref_v(c_elems, 0x7F02u);
          for (uint32_t t = 0; t < ntok; ++t) {
            if (h_sl[t] < 0) continue;
            const uint32_t pg = static_cast<uint32_t>(h_sl[t]) / tc.ps;
            const uint32_t off = static_cast<uint32_t>(h_sl[t]) % tc.ps;
            for (uint32_t h = 0; h < tc.hkv; ++h) {
              const size_t dst_row = (static_cast<size_t>(pg) * tc.hkv + h) * tc.ps + off;
              const size_t src_row = static_cast<size_t>(t) * tc.hkv + h;
              std::memcpy(&ref_k[dst_row * tc.d], &h_ki[src_row * tc.d], tc.d * 2u);
              std::memcpy(&ref_v[dst_row * tc.d], &h_vi[src_row * tc.d], tc.d * 2u);
            }
          }
          auto d_ki = dev.alloc_hbm(h_ki.size() * 2u);
          auto d_vi = dev.alloc_hbm(h_vi.size() * 2u);
          auto d_sl = dev.alloc_hbm(h_sl.size() * 4u);
          auto d_kc = dev.alloc_hbm(c_elems * 2u);
          auto d_vc = dev.alloc_hbm(c_elems * 2u);
          dev.copy_h2d(d_ki.addr(), h_ki.data(), h_ki.size() * 2u);
          dev.copy_h2d(d_vi.addr(), h_vi.data(), h_vi.size() * 2u);
          dev.copy_h2d(d_sl.addr(), h_sl.data(), h_sl.size() * 4u);
          dev.memset_u32(d_kc.addr(), 0x7F017F01u, c_elems * 2u);
          dev.memset_u32(d_vc.addr(), 0x7F027F02u, c_elems * 2u);
          kv_store_inplace(stream, cache, d_ki.addr(), d_vi.addr(), d_sl.addr(),
                           d_kc.addr(), d_vc.addr(), ntok, tc.hkv, tc.d, c_max_slots,
                           KvLayout::HND, tc.ps, /*logical_slots=*/true);
          stream.sync();
          std::vector<uint16_t> got_k(c_elems), got_v(c_elems);
          dev.copy_d2h(got_k.data(), d_kc.addr(), c_elems * 2u);
          dev.copy_d2h(got_v.data(), d_vc.addr(), c_elems * 2u);
          size_t diffs = 0u;
          for (size_t i = 0; i < c_elems; ++i) {
            if (got_k[i] != ref_k[i] || got_v[i] != ref_v[i]) ++diffs;
          }
          if (diffs != 0u) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "%s diffs=%zu/%zu", tc.name, diffs, c_elems);
            fail_msg("3g-hnd-logical", msg);
          }
        }
        std::printf("  [PASS] 3g-hnd-logical. HND logical_slots=true (parity + Dh=256/ps=64 + Dh=128/ps=12 + -1 skip, 0 diffs)\n");
      }

      // 3g-strided-views: native hardware TPC strided input views (0 bit diffs vs contiguous)
      //                   across rms_norm, rms_norm_gated, gated_mul_add, rotary_pos, kv_store_inplace.
      {
        constexpr uint32_t T = 8u, Hq = 4u, Hkv = 2u, D = 128u;
        constexpr uint32_t q_w = Hq * D, k_w = Hkv * D, v_w = Hkv * D;
        constexpr uint32_t full_w = q_w + k_w + v_w + 192u;  // padded fused QKV projection row
        std::vector<uint16_t> h_big(static_cast<size_t>(T) * full_w);
        for (size_t i = 0; i < h_big.size(); ++i) {
          h_big[i] = f32_to_bf16(det_val(91000u + i, 1.25f));
        }
        std::vector<uint16_t> h_q(static_cast<size_t>(T) * q_w),
                              h_k(static_cast<size_t>(T) * k_w),
                              h_v(static_cast<size_t>(T) * v_w);
        for (uint32_t t = 0; t < T; ++t) {
          const uint16_t* row = h_big.data() + static_cast<size_t>(t) * full_w;
          std::memcpy(h_q.data() + t * q_w, row, q_w * 2u);
          std::memcpy(h_k.data() + t * k_w, row + q_w, k_w * 2u);
          std::memcpy(h_v.data() + t * v_w, row + q_w + k_w, v_w * 2u);
        }
        std::vector<uint16_t> h_gamma(k_w), h_cs(64u * D);
        for (size_t i = 0; i < h_gamma.size(); ++i) h_gamma[i] = f32_to_bf16(0.5f + 0.01f * static_cast<float>(i % 32));
        for (size_t i = 0; i < h_cs.size(); ++i) h_cs[i] = f32_to_bf16(det_val(92000u + i, 0.9f));
        std::vector<int32_t> h_pos = {0, 3, 7, 12, 15, 21, 30, 44};
        std::vector<int32_t> h_slots = {1, 5, -1, 17, 65, 66, 3, 127};

        auto d_big = dev.alloc_hbm(h_big.size() * 2u);
        auto d_q_c = dev.alloc_hbm(h_q.size() * 2u);
        auto d_k_c = dev.alloc_hbm(h_k.size() * 2u);
        auto d_v_c = dev.alloc_hbm(h_v.size() * 2u);
        auto d_gam = dev.alloc_hbm(h_gamma.size() * 2u);
        auto d_cs  = dev.alloc_hbm(h_cs.size() * 2u);
        auto d_pos = dev.alloc_hbm(T * 4u);
        auto d_sl  = dev.alloc_hbm(T * 4u);
        dev.copy_h2d(d_big.addr(), h_big.data(), h_big.size() * 2u);
        dev.copy_h2d(d_q_c.addr(), h_q.data(), h_q.size() * 2u);
        dev.copy_h2d(d_k_c.addr(), h_k.data(), h_k.size() * 2u);
        dev.copy_h2d(d_v_c.addr(), h_v.data(), h_v.size() * 2u);
        dev.copy_h2d(d_gam.addr(), h_gamma.data(), h_gamma.size() * 2u);
        dev.copy_h2d(d_cs.addr(),  h_cs.data(), h_cs.size() * 2u);
        dev.copy_h2d(d_pos.addr(), h_pos.data(), T * 4u);
        dev.copy_h2d(d_sl.addr(),  h_slots.data(), T * 4u);

        const AddrRef a_q_s = d_big.addr();
        const AddrRef a_k_s = d_big.addr() + static_cast<int64_t>(q_w) * 2ll;
        const AddrRef a_v_s = d_big.addr() + static_cast<int64_t>(q_w + k_w) * 2ll;

        auto cmp_bf16 = [&](const char* label, const Buffer& a, const Buffer& b, size_t elems) -> bool {
          std::vector<uint16_t> ha(elems), hb(elems);
          dev.copy_d2h(ha.data(), a.addr(), elems * 2u);
          dev.copy_d2h(hb.data(), b.addr(), elems * 2u);
          size_t diffs = 0u;
          for (size_t i = 0; i < elems; ++i) if (ha[i] != hb[i]) ++diffs;
          if (diffs != 0u) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "%s diffs=%zu/%zu", label, diffs, elems);
            fail_msg("3g-strided-views", msg);
            return false;
          }
          return true;
        };

        // (a) rms_norm, rms_norm_gated, gated_mul_add on strided [T, k_w]
        auto d_o1 = dev.alloc_hbm(h_k.size() * 2u), d_o2 = dev.alloc_hbm(h_k.size() * 2u);
        rms_norm(stream, cache, d_k_c.addr(), d_gam.addr(), d_o1.addr(), T, k_w, 1e-6f, 1.0f);
        rms_norm(stream, cache, a_k_s, d_gam.addr(), d_o2.addr(), T, k_w, 1e-6f, 1.0f, full_w);
        stream.sync();
        bool ok = cmp_bf16("rms_norm", d_o1, d_o2, h_k.size());

        rms_norm_gated(stream, cache, d_k_c.addr(), d_v_c.addr(), d_gam.addr(), d_o1.addr(),
                       T, k_w, 1e-6f, false, true, false);
        rms_norm_gated(stream, cache, a_k_s, a_v_s, d_gam.addr(), d_o2.addr(),
                       T, k_w, 1e-6f, false, true, false, full_w, full_w);
        stream.sync();
        ok &= cmp_bf16("rms_norm_gated", d_o1, d_o2, h_k.size());

        gated_mul_add(stream, cache, d_k_c.addr(), d_v_c.addr(), AddrRef{}, d_o1.addr(),
                      T, k_w, true, false, DType::BF16, DType::BF16);
        gated_mul_add(stream, cache, a_k_s, a_v_s, AddrRef{}, d_o2.addr(),
                      T, k_w, true, false, DType::BF16, DType::BF16, full_w, full_w);
        stream.sync();
        ok &= cmp_bf16("gated_mul_add", d_o1, d_o2, h_k.size());

        // (b) rotary_pos on strided q, k
        auto d_qo1 = dev.alloc_hbm(h_q.size() * 2u), d_ko1 = dev.alloc_hbm(h_k.size() * 2u);
        auto d_qo2 = dev.alloc_hbm(h_q.size() * 2u), d_ko2 = dev.alloc_hbm(h_k.size() * 2u);
        rotary_pos(stream, cache, d_q_c.addr(), d_k_c.addr(), d_pos.addr(), d_cs.addr(),
                   d_qo1.addr(), d_ko1.addr(), T, Hq, Hkv, D, D, 64u, true);
        rotary_pos(stream, cache, a_q_s, a_k_s, d_pos.addr(), d_cs.addr(),
                   d_qo2.addr(), d_ko2.addr(), T, Hq, Hkv, D, D, 64u, true, full_w, full_w);
        stream.sync();
        ok &= cmp_bf16("rotary_pos.q", d_qo1, d_qo2, h_q.size());
        ok &= cmp_bf16("rotary_pos.k", d_ko1, d_ko2, h_k.size());

        // (c) kv_store_inplace HND logical_slots on strided k, v
        constexpr uint32_t max_sl = 128u, ps = 64u;
        const size_t c_elems = static_cast<size_t>(max_sl) * Hkv * D;
        auto d_kc1 = dev.alloc_hbm(c_elems * 2u), d_vc1 = dev.alloc_hbm(c_elems * 2u);
        auto d_kc2 = dev.alloc_hbm(c_elems * 2u), d_vc2 = dev.alloc_hbm(c_elems * 2u);
        dev.memset_u32(d_kc1.addr(), 0x11111111u, c_elems * 2u);
        dev.memset_u32(d_vc1.addr(), 0x22222222u, c_elems * 2u);
        dev.memset_u32(d_kc2.addr(), 0x11111111u, c_elems * 2u);
        dev.memset_u32(d_vc2.addr(), 0x22222222u, c_elems * 2u);
        kv_store_inplace(stream, cache, d_k_c.addr(), d_v_c.addr(), d_sl.addr(),
                         d_kc1.addr(), d_vc1.addr(), T, Hkv, D, max_sl, KvLayout::HND, ps, true);
        kv_store_inplace(stream, cache, a_k_s, a_v_s, d_sl.addr(),
                         d_kc2.addr(), d_vc2.addr(), T, Hkv, D, max_sl, KvLayout::HND, ps, true,
                         full_w, full_w);
        stream.sync();
        ok &= cmp_bf16("kv_store_inplace.k", d_kc1, d_kc2, c_elems);
        ok &= cmp_bf16("kv_store_inplace.v", d_vc1, d_vc2, c_elems);
        if (ok) {
          std::printf("  [PASS] 3g-strided-views. Native TPC strided inputs (rms_norm/gated/rotary/kv_store, 0 diffs)\n");
        }
      }
    }

    // 3g-multiseg: Multi-segment CompiledAttention::compile_batch_paged (exceeding 1023 TPC ops)
    //              using tile_k=128 over 4 ragged requests -> verifies automatic 2-segment split!
    {
      AttentionConfig ms_cfg{};
      ms_cfg.num_q_heads = 16; ms_cfg.num_kv_heads = 4; ms_cfg.head_dim = 128;
      ms_cfg.tile_q = 64; ms_cfg.tile_k = 128;
      ms_cfg.causal = true;
      ms_cfg.q_layout = ms_cfg.kv_layout = ms_cfg.out_layout = KvLayout::NHD;

      constexpr uint32_t ms_ps = 16u, ms_pages = 512u, ms_max_slots = ms_ps * ms_pages;
      // 4 requests each kv_len=2048 (16 KV tiles), q_len=256..320 -> 18 Q-tiles * 66 = 1,188 TPC ops > 1023 -> 2 segments!
      std::vector<BatchAttentionRequest> ms_reqs(4);
      uint32_t pcur = 0u;
      const uint32_t ms_qlens[4] = {320u, 256u, 320u, 256u};
      for (size_t r = 0; r < 4; ++r) {
        ms_reqs[r].q_len = ms_qlens[r];
        ms_reqs[r].kv_len = 2048u;
        ms_reqs[r].q_start_offset = 2048u - ms_qlens[r];
        for (uint32_t p = 0; p < 128u; ++p) {
          ms_reqs[r].page_table.push_back(static_cast<int32_t>((pcur++ * 53u + 7u) % ms_pages));
        }
      }
      const auto ms_plan = BatchAttentionPlan::plan(ms_cfg, ms_reqs, ms_ps, ms_max_slots);
      const size_t q_elems = static_cast<size_t>(ms_plan.total_q_tokens) * ms_cfg.num_q_heads * ms_cfg.head_dim;
      const size_t kv_elems = static_cast<size_t>(ms_max_slots) * ms_cfg.num_kv_heads * ms_cfg.head_dim;
      // Analytic Q/K-sensitive pattern: K channel 0 alternates +1/-1, V alternates 1.0/5.0, Q channel 0 = +4.0
      std::vector<uint16_t> hq(q_elems, 0u), hkc(kv_elems, 0u), hvc(kv_elems, 0u);
      const uint16_t q_pos_bf = f32_to_bf16(4.0f);
      const uint16_t k_pos_bf = f32_to_bf16(1.0f), k_neg_bf = f32_to_bf16(-1.0f);
      const uint16_t v_lo_bf = f32_to_bf16(1.0f), v_hi_bf = f32_to_bf16(5.0f);
      for (uint32_t t = 0; t < ms_plan.total_q_tokens; ++t) {
        for (uint32_t h = 0; h < ms_cfg.num_q_heads; ++h) {
          hq[(static_cast<size_t>(t) * ms_cfg.num_q_heads + h) * ms_cfg.head_dim + 0u] = q_pos_bf;
        }
      }
      for (size_t r = 0; r < ms_reqs.size(); ++r) {
        for (uint32_t k = 0; k < ms_reqs[r].kv_len; ++k) {
          const uint32_t slot = static_cast<uint32_t>(ms_reqs[r].page_table[k / ms_ps]) * ms_ps + (k % ms_ps);
          const bool even = ((k & 1u) == 0u);
          for (uint32_t h = 0; h < ms_cfg.num_kv_heads; ++h) {
            const size_t base = (static_cast<size_t>(slot) * ms_cfg.num_kv_heads + h) * ms_cfg.head_dim;
            hkc[base + 0u] = even ? k_pos_bf : k_neg_bf;
            for (uint32_t d = 0; d < ms_cfg.head_dim; ++d) hvc[base + d] = even ? v_lo_bf : v_hi_bf;
          }
        }
      }
      auto dq_m = dev.alloc_hbm(hq.size() * 2u);
      auto dkc_m = dev.alloc_hbm(hkc.size() * 2u);
      auto dvc_m = dev.alloc_hbm(hvc.size() * 2u);
      auto dg_m = dev.alloc_hbm(ms_plan.flat_gather_indices.size() * 4u);
      auto do_m = dev.alloc_hbm(hq.size() * 2u);
      dev.copy_h2d(dq_m.addr(), hq.data(), hq.size() * 2u);
      dev.copy_h2d(dkc_m.addr(), hkc.data(), hkc.size() * 2u);
      dev.copy_h2d(dvc_m.addr(), hvc.data(), hvc.size() * 2u);
      dev.copy_h2d(dg_m.addr(), ms_plan.flat_gather_indices.data(), ms_plan.flat_gather_indices.size() * 4u);
      dev.memset_u32(do_m.addr(), 0x7FC07FC0u, do_m.size);

      auto ms_compiled = CompiledAttention::compile_batch_paged(
          stream, cache, sram, ms_plan, ms_max_slots);
      ms_compiled.launch_paged(stream, dq_m.addr(), dkc_m.addr(), dvc_m.addr(), dg_m.addr(), do_m.addr());
      stream.sync();

      std::vector<uint16_t> ho_m(hq.size());
      dev.copy_d2h(ho_m.data(), do_m.addr(), ho_m.size() * 2u);
      const double sc = 1.0 / std::sqrt(static_cast<double>(ms_cfg.head_dim));
      const double w_even = std::exp(4.0 * 1.0 * sc);
      const double w_odd = std::exp(4.0 * -1.0 * sc);
      double max_err = 0.0;
      size_t non_fin = 0u;
      for (size_t r = 0; r < ms_reqs.size(); ++r) {
        for (uint32_t qi = 0; qi < ms_reqs[r].q_len; ++qi) {
          const uint32_t L = ms_reqs[r].q_start_offset + qi + 1u;
          const double n_even = static_cast<double>((L + 1u) / 2u);
          const double n_odd = static_cast<double>(L / 2u);
          const double expected = (n_even * w_even * 1.0 + n_odd * w_odd * 5.0) /
                                  (n_even * w_even + n_odd * w_odd);
          const uint32_t tok = ms_plan.q_token_offsets[r] + qi;
          for (uint32_t h = 0; h < ms_cfg.num_q_heads; ++h) {
            const size_t base = (static_cast<size_t>(tok) * ms_cfg.num_q_heads + h) * ms_cfg.head_dim;
            for (uint32_t d = 0; d < ms_cfg.head_dim; ++d) {
              const float v = bf16_to_f32(ho_m[base + d]);
              if (!std::isfinite(v)) { ++non_fin; continue; }
              max_err = std::max(max_err, std::abs(static_cast<double>(v) - expected));
            }
          }
        }
      }
      if (ms_compiled.num_segments() >= 2u && non_fin == 0u && max_err <= 2.5e-2) {
        std::printf("  [PASS] 3g-multiseg. CompiledBatchPaged (4 reqs, segs=%zu, tpc=%zu, max_abs=%.4g)\n",
                    ms_compiled.num_segments(), ms_compiled.total_tpc_ops(), max_err);
      } else {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "segs=%zu non_fin=%zu max_err=%.4g",
                      ms_compiled.num_segments(), non_fin, max_err);
        fail_msg("3g-multiseg. CompiledBatchPaged", buf);
      }
    }
  }

  // 3h: 8K Causal Prefill in ONE GraphExec (512x512 tiles, 35.125 MiB SRAM, 575 TPC / 272 GQA-folded MME)
  //     + Pre-flight capture budget fail-fast on 256x256 (2175 TPC > 1023) with zero capture pollution!
  {
    constexpr uint32_t S = 8192, Hq = 16, Hkv = 4, D = 128;
    const size_t q_elems = static_cast<size_t>(S) * Hq * D;
    const size_t kv_elems = static_cast<size_t>(S) * Hkv * D;
    std::vector<uint16_t> hq(q_elems), hk(kv_elems), hv(kv_elems);
    for (size_t i = 0; i < q_elems; ++i) hq[i] = f32_to_bf16(det_val(170000 + i, 0.5f));
    for (size_t i = 0; i < kv_elems; ++i) {
      hk[i] = f32_to_bf16(det_val(180000 + i, 0.5f));
      hv[i] = f32_to_bf16(det_val(190000 + i, 0.5f));
    }

    auto dq = dev.alloc_hbm(q_elems * 2u);
    auto dk = dev.alloc_hbm(kv_elems * 2u);
    auto dv = dev.alloc_hbm(kv_elems * 2u);
    auto dout = dev.alloc_hbm(q_elems * 2u);
    dev.copy_h2d(dq.addr(), hq.data(), q_elems * 2u);
    dev.copy_h2d(dk.addr(), hk.data(), kv_elems * 2u);
    dev.copy_h2d(dv.addr(), hv.data(), kv_elems * 2u);

    // 3h-budget: 256x256 requires 2175 TPC ops > 1023 -> MUST throw BEFORE recording ANY op!
    {
      AttentionConfig cfg256{};
      cfg256.num_q_heads = Hq; cfg256.num_kv_heads = Hkv; cfg256.head_dim = D;
      cfg256.q_len = S; cfg256.kv_len = S;
      cfg256.tile_q = 256; cfg256.tile_k = 256;
      cfg256.causal = true;
      cfg256.q_layout = cfg256.kv_layout = cfg256.out_layout = KvLayout::NHD;
      const auto p256 = AttentionPlan::plan(cfg256);

      stream.begin_capture();
      bool threw_budget = false;
      try {
        flash_attention_sram(stream, cache, sram, p256, dq.addr(), dk.addr(), dv.addr(), dout.addr());
      } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("budget") != std::string::npos) threw_budget = true;
      }
      const size_t polluted_tpc = stream.captured_tpc_ops();
      const size_t polluted_mme = stream.captured_mme_ops();
      stream.abort_capture();

      if (threw_budget && polluted_tpc == 0u && polluted_mme == 0u && !stream.is_capturing()) {
        std::printf("  [PASS] %-44s (256x256 8K rejected pre-record, 0 polluted ops)\n",
                    "3h-budget. Capture SOB pre-flight guard");
      } else {
        fail_msg("3h-budget. Capture SOB pre-flight guard",
                 "expected budget rejection with 0 ops recorded");
      }
    }

    // 3h-8k: 512x512 single GraphExec on Mod 2 silicon!
    {
      AttentionConfig cfg512{};
      cfg512.num_q_heads = Hq; cfg512.num_kv_heads = Hkv; cfg512.head_dim = D;
      cfg512.q_len = S; cfg512.kv_len = S;
      cfg512.tile_q = 512; cfg512.tile_k = 512;
      cfg512.causal = true;
      cfg512.q_layout = cfg512.kv_layout = cfg512.out_layout = KvLayout::NHD;
      const auto p512 = AttentionPlan::plan(cfg512);

      stream.begin_capture();
      flash_attention_sram(stream, cache, sram, p512, dq.addr(), dk.addr(), dv.addr(), dout.addr());
      auto exec8k = stream.end_capture();
      stream.launch(exec8k);
      stream.sync();

      std::vector<uint16_t> ho(q_elems);
      dev.copy_d2h(ho.data(), dout.addr(), q_elems * 2u);
      size_t bad_fin = 0;
      if (!check_all_finite_bf16(ho.data(), ho.size(), &bad_fin)) {
        fail_msg("3h. 8K Causal Prefill (512x512) finiteness", "non-finite output detected");
      } else {
        // Exact FP64 check on 6 boundary tokens across all 16 heads (0, 1, 511, 512, 4095, 8191)
        const std::vector<uint32_t> sample_rows = {0u, 1u, 511u, 512u, 4095u, 8191u};
        const uint32_t G = Hq / Hkv;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
        std::vector<float> got_s;
        std::vector<double> ref_s;
        got_s.reserve(sample_rows.size() * Hq * D);
        ref_s.reserve(sample_rows.size() * Hq * D);
        std::vector<double> scores(S);
        for (uint32_t qi : sample_rows) {
          for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t hk_idx = h / G;
            double mx = -std::numeric_limits<double>::infinity();
            for (uint32_t ki = 0; ki <= qi; ++ki) {
              double dot = 0.0;
              const size_t qb = (static_cast<size_t>(qi) * Hq + h) * D;
              const size_t kb = (static_cast<size_t>(ki) * Hkv + hk_idx) * D;
              for (uint32_t d = 0; d < D; ++d) {
                dot += static_cast<double>(bf16_to_f32(hq[qb + d])) *
                       static_cast<double>(bf16_to_f32(hk[kb + d]));
              }
              scores[ki] = dot * inv_sqrt_d;
              if (scores[ki] > mx) mx = scores[ki];
            }
            double sum = 0.0;
            for (uint32_t ki = 0; ki <= qi; ++ki) {
              scores[ki] = std::exp(scores[ki] - mx);
              sum += scores[ki];
            }
            const size_t ob = (static_cast<size_t>(qi) * Hq + h) * D;
            for (uint32_t d = 0; d < D; ++d) {
              double acc = 0.0;
              for (uint32_t ki = 0; ki <= qi; ++ki) {
                const size_t vb = (static_cast<size_t>(ki) * Hkv + hk_idx) * D;
                acc += (scores[ki] / sum) * static_cast<double>(bf16_to_f32(hv[vb + d]));
              }
              got_s.push_back(bf16_to_f32(ho[ob + d]));
              ref_s.push_back(acc);
            }
          }
        }
        std::printf("  [INFO] 3h. 8K Causal Prefill (512x512): SRAM=%.3f MiB, MME=%zu, TPC=%zu, VSOB=%zu\n",
                    p512.sram_bytes_required / (1024.0 * 1024.0),
                    exec8k.num_mme_ops(), exec8k.num_tpc_ops(), exec8k.num_virtual_sob_waits());
        if (exec8k.num_tpc_ops() != 575u || exec8k.num_mme_ops() != 272u) {
          fail_msg("3h. 8K Causal Prefill op counts", "unexpected TPC/MME activation counts");
        } else {
          verify_vec_close("3h. 8K Causal Prefill (512x512, 1 Graph)", got_s, ref_s, 2.5e-2, 2.5e-2);
        }

        // Steady-state throughput benchmark on Mod 2
        for (int i = 0; i < 2; ++i) stream.launch(exec8k);
        stream.sync();
        constexpr int kIters = 5;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) stream.launch(exec8k);
        stream.sync();
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
        const double flops = 2.0 * Hq * static_cast<double>(S) * S * D;  // causal 0.5 * 4 * Hq * S^2 * D
        std::printf("  [PERF] 8K Causal FlashAttn (512x512, 1 GraphExec): steady_amortized=%.2f ms (%.1f TFLOPS)\n",
                    ms, flops / (ms * 1e9));

        // 3h-compiled: verify 8K CompiledAttention produces 1 segment, bit-exact output vs direct
        // GraphExec, preserves steady-state latency, and rejects nested launch inside capture!
        {
          auto c8k = CompiledAttention::compile_flash(stream, cache, sram, p512);
          auto dout_c = dev.alloc_hbm(q_elems * 2u);
          c8k.launch(stream, dq.addr(), dk.addr(), dv.addr(), dout_c.addr());
          stream.sync();
          std::vector<uint16_t> hoc(q_elems);
          dev.copy_d2h(hoc.data(), dout_c.addr(), q_elems * 2u);

          bool threw_capture = false;
          stream.begin_capture();
          try {
            c8k.launch(stream, dq.addr(), dk.addr(), dv.addr(), dout_c.addr());
          } catch (const std::runtime_error&) {
            threw_capture = true;
          }
          stream.abort_capture();

          for (int i = 0; i < 2; ++i) c8k.launch(stream, dq.addr(), dk.addr(), dv.addr(), dout_c.addr());
          stream.sync();
          auto ct0 = std::chrono::steady_clock::now();
          for (int i = 0; i < kIters; ++i) c8k.launch(stream, dq.addr(), dk.addr(), dv.addr(), dout_c.addr());
          stream.sync();
          auto ct1 = std::chrono::steady_clock::now();
          const double cms = std::chrono::duration<double, std::milli>(ct1 - ct0).count() / kIters;

          if (c8k.num_segments() == 1u && c8k.total_tpc_ops() == 575u &&
              c8k.total_mme_ops() == 272u && hoc == ho && threw_capture) {
            std::printf("  [PASS] %-44s (segs=1, bit-exact, %.2f ms, capture-guard OK)\n",
                        "3h-compiled. 8K CompiledAttention", cms);
          } else {
            fail_msg("3h-compiled. 8K CompiledAttention",
                     "segment count, bit-exactness, or capture-guard failed");
          }
        }
      }
    }
  }

  // 3i. 16K Causal Prefill (Hq=16, Hkv=4, D=128, 512x512 -> 3 GraphExec segments):
  //     Verifies (a) 3-segment budget split (2175 TPC / 1056 MME acts),
  //              (b) full-buffer finiteness + FP64 accuracy right across segment boundaries
  //                  (rows 0, 10751|10752 [Seg0|Seg1], 15359|15360 [Seg1|Seg2], 16383),
  //              (c) 2x consecutive unsynced hot-patched replays with swapped distinct buffers!
  {
    constexpr uint32_t S = 16384u, Hq = 16u, Hkv = 4u, D = 128u;
    const size_t q_elems = static_cast<size_t>(S) * Hq * D;
    const size_t kv_elems = static_cast<size_t>(S) * Hkv * D;

    std::vector<uint16_t> hq_a(q_elems), hk_a(kv_elems), hv_a(kv_elems);
    std::vector<uint16_t> hq_b(q_elems), hk_b(kv_elems), hv_b(kv_elems);
    for (size_t i = 0; i < q_elems; ++i) {
      hq_a[i] = f32_to_bf16(det_val(500000 + i, 0.35f));
      hq_b[i] = f32_to_bf16(det_val(900000 + i, 0.35f));
    }
    for (size_t i = 0; i < kv_elems; ++i) {
      hk_a[i] = f32_to_bf16(det_val(600000 + i, 0.35f));
      hv_a[i] = f32_to_bf16(det_val(700000 + i, 0.35f));
      hk_b[i] = f32_to_bf16(det_val(1000000 + i, 0.35f));
      hv_b[i] = f32_to_bf16(det_val(1100000 + i, 0.35f));
    }

    auto dq_a = dev.alloc_hbm(q_elems * 2u);
    auto dk_a = dev.alloc_hbm(kv_elems * 2u);
    auto dv_a = dev.alloc_hbm(kv_elems * 2u);
    auto do_a = dev.alloc_hbm(q_elems * 2u);
    auto dq_b = dev.alloc_hbm(q_elems * 2u);
    auto dk_b = dev.alloc_hbm(kv_elems * 2u);
    auto dv_b = dev.alloc_hbm(kv_elems * 2u);
    auto do_b = dev.alloc_hbm(q_elems * 2u);

    dev.copy_h2d(dq_a.addr(), hq_a.data(), q_elems * 2u);
    dev.copy_h2d(dk_a.addr(), hk_a.data(), kv_elems * 2u);
    dev.copy_h2d(dv_a.addr(), hv_a.data(), kv_elems * 2u);
    dev.copy_h2d(dq_b.addr(), hq_b.data(), q_elems * 2u);
    dev.copy_h2d(dk_b.addr(), hk_b.data(), kv_elems * 2u);
    dev.copy_h2d(dv_b.addr(), hv_b.data(), kv_elems * 2u);

    AttentionConfig cfg16k{};
    cfg16k.num_q_heads = Hq; cfg16k.num_kv_heads = Hkv; cfg16k.head_dim = D;
    cfg16k.q_len = S; cfg16k.kv_len = S;
    cfg16k.tile_q = 512; cfg16k.tile_k = 512;
    cfg16k.causal = true;
    cfg16k.q_layout = cfg16k.kv_layout = cfg16k.out_layout = KvLayout::NHD;
    const auto p16k = AttentionPlan::plan(cfg16k);

    auto tc0 = std::chrono::steady_clock::now();
    auto c16k = CompiledAttention::compile_flash(stream, cache, sram, p16k);
    auto tc1 = std::chrono::steady_clock::now();
    const double compile_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    std::printf("  [INFO] 3i. 16K Causal Prefill (512x512): segs=%zu, SRAM=%.3f MiB, "
                "MME=%zu, TPC=%zu, VSOB=%zu, imm=%.1f KiB, patched=%.1f KiB, compile=%.1f ms\n",
                c16k.num_segments(), p16k.sram_bytes_required / (1024.0 * 1024.0),
                c16k.total_mme_ops(), c16k.total_tpc_ops(), c16k.total_virtual_sob_waits(),
                c16k.total_immutable_blob_bytes() / 1024.0,
                c16k.total_patched_blob_bytes() / 1024.0, compile_ms);

    if (c16k.num_segments() != 3u || c16k.total_tpc_ops() != 2175u || c16k.total_mme_ops() != 1056u) {
      fail_msg("3i. 16K Causal Prefill segment split",
               "expected 3 segments, 2175 TPC ops, 1056 MME acts");
    } else {
      // Back-to-back UNSYNCED hot-patched launches with swapped distinct buffers A then B!
      c16k.launch(stream, dq_a.addr(), dk_a.addr(), dv_a.addr(), do_a.addr());
      c16k.launch(stream, dq_b.addr(), dk_b.addr(), dv_b.addr(), do_b.addr());
      stream.sync();

      std::vector<uint16_t> ho_a(q_elems), ho_b(q_elems);
      dev.copy_d2h(ho_a.data(), do_a.addr(), q_elems * 2u);
      dev.copy_d2h(ho_b.data(), do_b.addr(), q_elems * 2u);

      size_t bad_a = 0, bad_b = 0;
      const bool fin_a = check_all_finite_bf16(ho_a.data(), ho_a.size(), &bad_a);
      const bool fin_b = check_all_finite_bf16(ho_b.data(), ho_b.size(), &bad_b);
      if (!fin_a || !fin_b || ho_a == ho_b) {
        fail_msg("3i. 16K 2x HotPatch Replay finiteness/distinctness",
                 "non-finite output or identical outputs across distinct inputs");
      } else {
        // Exact FP64 check right across segment boundaries:
        // Seg0=[0..10751], Seg1=[10752..15359], Seg2=[15360..16383]
        const std::vector<uint32_t> bnd_rows = {0u, 10751u, 10752u, 15359u, 15360u, 16383u};
        const uint32_t G = Hq / Hkv;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
        auto check_16k_ref = [&](const char* label,
                                 const std::vector<uint16_t>& hq_v,
                                 const std::vector<uint16_t>& hk_v,
                                 const std::vector<uint16_t>& hv_v,
                                 const std::vector<uint16_t>& ho_v) {
          std::vector<float> got_s;
          std::vector<double> ref_s;
          got_s.reserve(bnd_rows.size() * Hq * D);
          ref_s.reserve(bnd_rows.size() * Hq * D);
          std::vector<double> scores(S);
          for (uint32_t qi : bnd_rows) {
            for (uint32_t h = 0; h < Hq; ++h) {
              const uint32_t hk_idx = h / G;
              double mx = -std::numeric_limits<double>::infinity();
              for (uint32_t ki = 0; ki <= qi; ++ki) {
                double dot = 0.0;
                const size_t qb = (static_cast<size_t>(qi) * Hq + h) * D;
                const size_t kb = (static_cast<size_t>(ki) * Hkv + hk_idx) * D;
                for (uint32_t d = 0; d < D; ++d) {
                  dot += static_cast<double>(bf16_to_f32(hq_v[qb + d])) *
                         static_cast<double>(bf16_to_f32(hk_v[kb + d]));
                }
                scores[ki] = dot * inv_sqrt_d;
                if (scores[ki] > mx) mx = scores[ki];
              }
              double sum = 0.0;
              for (uint32_t ki = 0; ki <= qi; ++ki) {
                scores[ki] = std::exp(scores[ki] - mx);
                sum += scores[ki];
              }
              const size_t ob = (static_cast<size_t>(qi) * Hq + h) * D;
              for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t ki = 0; ki <= qi; ++ki) {
                  const size_t vb = (static_cast<size_t>(ki) * Hkv + hk_idx) * D;
                  acc += (scores[ki] / sum) * static_cast<double>(bf16_to_f32(hv_v[vb + d]));
                }
                got_s.push_back(bf16_to_f32(ho_v[ob + d]));
                ref_s.push_back(acc);
              }
            }
          }
          verify_vec_close(label, got_s, ref_s, 2.5e-2, 2.5e-2);
        };
        check_16k_ref("3i. 16K 3-Seg Replay #A (boundaries)", hq_a, hk_a, hv_a, ho_a);
        check_16k_ref("3i. 16K 3-Seg Replay #B (swapped)",    hq_b, hk_b, hv_b, ho_b);

        // Steady-state throughput benchmark on Mod 2 (measured on non-zero random Q/K/V!)
        c16k.launch(stream, dq_a.addr(), dk_a.addr(), dv_a.addr(), do_a.addr());
        stream.sync();
        constexpr int kIters16k = 3;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters16k; ++i) {
          c16k.launch(stream, dq_a.addr(), dk_a.addr(), dv_a.addr(), do_a.addr());
        }
        stream.sync();
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters16k;
        const double flops = 2.0 * Hq * static_cast<double>(S) * S * D;
        std::printf("  [PERF] 16K Causal FlashAttn (512x512, 3 GraphExecs): steady_amortized=%.2f ms (%.1f TFLOPS)\n",
                    ms, flops / (ms * 1e9));

        // 3i-analytic: Q/K-SENSITIVE FULL-BUFFER 33,554,432-element O(N) analytic check across
        // ALL 3 segments & ALL 16 heads! Pre-fills outputs with BF16 NaN (0x7FC0), sets active
        // channel d=0 in Q and alternating +k/-k in K with 2-class V (even vs odd, jumping at
        // exact segment boundaries 10752 & 15360 + KV head + channel). Distinguishes:
        //   (1) missing writes / skipped segments (NaN left behind),
        //   (2) ignored Q/K uniform prefix mean (off by ~1.22 in A and ~1.99 in B!),
        //   (3) stale K_a reused in B (off by ~0.21 in B!), and
        //   (4) wrong KV-head mapping or channel packing!
        {
          constexpr float qA = 8.0f, kA = 1.0f;
          constexpr float qB = -16.0f, kB = 2.0f;
          std::fill(hq_a.begin(), hq_a.end(), uint16_t{0});
          std::fill(hk_a.begin(), hk_a.end(), uint16_t{0});
          std::fill(hq_b.begin(), hq_b.end(), uint16_t{0});
          std::fill(hk_b.begin(), hk_b.end(), uint16_t{0});
          const uint16_t qA_bf = f32_to_bf16(qA), qB_bf = f32_to_bf16(qB);
          const uint16_t kpA_bf = f32_to_bf16(+kA), knA_bf = f32_to_bf16(-kA);
          const uint16_t kpB_bf = f32_to_bf16(+kB), knB_bf = f32_to_bf16(-kB);

          for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t h = 0; h < Hq; ++h) {
              const size_t qb = (static_cast<size_t>(t) * Hq + h) * D;
              hq_a[qb] = qA_bf;
              hq_b[qb] = qB_bf;
            }
            for (uint32_t hk = 0; hk < Hkv; ++hk) {
              const size_t kb = (static_cast<size_t>(t) * Hkv + hk) * D;
              hk_a[kb] = ((t & 1u) == 0u) ? kpA_bf : knA_bf;
              hk_b[kb] = ((t & 1u) == 0u) ? kpB_bf : knB_bf;
            }
          }

          auto v_class_fn = [](uint32_t t) -> float {
            const bool even = ((t & 1u) == 0u);
            if (t < 10752u) return even ? 1.0f : 5.0f;
            if (t < 15360u) return even ? 2.0f : 6.0f;
            return even ? 3.0f : 9.0f;
          };

          std::vector<double> ref_base_a(S), ref_base_b(S), uniform_base(S);
          const double inv_sqrt_d_f = 1.0 / std::sqrt(static_cast<double>(D));
          const double sA_e = (+qA * kA) * inv_sqrt_d_f, sA_o = (-qA * kA) * inv_sqrt_d_f;
          const double sB_e = (+qB * kB) * inv_sqrt_d_f, sB_o = (-qB * kB) * inv_sqrt_d_f;
          const double mxA = std::max(sA_e, sA_o), mxB = std::max(sB_e, sB_o);
          const double eA_e = std::exp(sA_e - mxA), eA_o = std::exp(sA_o - mxA);
          const double eB_e = std::exp(sB_e - mxB), eB_o = std::exp(sB_o - mxB);

          double sum_even = 0.0, sum_odd = 0.0;
          for (uint32_t t = 0; t < S; ++t) {
            const float vc = v_class_fn(t);
            if ((t & 1u) == 0u) sum_even += vc;
            else sum_odd += vc;
            const double ne = static_cast<double>((t / 2u) + 1u);
            const double no = static_cast<double>((t + 1u) / 2u);
            ref_base_a[t] = (eA_e * sum_even + eA_o * sum_odd) / (ne * eA_e + no * eA_o);
            ref_base_b[t] = (eB_e * sum_even + eB_o * sum_odd) / (ne * eB_e + no * eB_o);
            uniform_base[t] = (sum_even + sum_odd) / static_cast<double>(t + 1u);
            for (uint32_t hk = 0; hk < Hkv; ++hk) {
              const float h_off = 0.5f * static_cast<float>(hk);
              const size_t base = (static_cast<size_t>(t) * Hkv + hk) * D;
              for (uint32_t d = 0; d < D; ++d) {
                const uint16_t vb = f32_to_bf16(vc + h_off + 0.03125f * static_cast<float>(d & 15u));
                hv_a[base + d] = vb;
                hv_b[base + d] = vb;
              }
            }
          }

          dev.copy_h2d(dq_a.addr(), hq_a.data(), q_elems * 2u);
          dev.copy_h2d(dk_a.addr(), hk_a.data(), kv_elems * 2u);
          dev.copy_h2d(dv_a.addr(), hv_a.data(), kv_elems * 2u);
          dev.copy_h2d(dq_b.addr(), hq_b.data(), q_elems * 2u);
          dev.copy_h2d(dk_b.addr(), hk_b.data(), kv_elems * 2u);
          dev.copy_h2d(dv_b.addr(), hv_b.data(), kv_elems * 2u);
          dev.memset_u32(do_a.addr(), 0x7FC07FC0u, q_elems * 2u);
          dev.memset_u32(do_b.addr(), 0x7FC07FC0u, q_elems * 2u);

          // Back-to-back unsynced hot-patched 16K launches A then B!
          c16k.launch(stream, dq_a.addr(), dk_a.addr(), dv_a.addr(), do_a.addr());
          c16k.launch(stream, dq_b.addr(), dk_b.addr(), dv_b.addr(), do_b.addr());
          stream.sync();

          dev.copy_d2h(ho_a.data(), do_a.addr(), q_elems * 2u);
          dev.copy_d2h(ho_b.data(), do_b.addr(), q_elems * 2u);

          auto eval_full_analytic = [&](const std::vector<uint16_t>& ho_v,
                                        const std::vector<double>& ref_base,
                                        size_t& bad_out, size_t& nan_out,
                                        double& max_abs_out, double& max_rel_out) {
            bad_out = 0; nan_out = 0; max_abs_out = 0.0; max_rel_out = 0.0;
            const uint32_t G = Hq / Hkv;
            for (uint32_t t = 0; t < S; ++t) {
              const double rb = ref_base[t];
              for (uint32_t h = 0; h < Hq; ++h) {
                const double h_off = 0.5 * static_cast<double>(h / G);
                const size_t base = (static_cast<size_t>(t) * Hq + h) * D;
                for (uint32_t d = 0; d < D; ++d) {
                  const float got = bf16_to_f32(ho_v[base + d]);
                  if (!std::isfinite(got)) {
                    ++nan_out; ++bad_out; continue;
                  }
                  const double ref = rb + h_off + 0.03125 * static_cast<double>(d & 15u);
                  const double ae = std::fabs(static_cast<double>(got) - ref);
                  const double re = ae / ref;
                  if (ae > max_abs_out) max_abs_out = ae;
                  if (re > max_rel_out) max_rel_out = re;
                  if (ae > std::max(0.03, 0.016 * ref)) ++bad_out;
                }
              }
            }
          };

          // Negative self-test: uniform-V-mean fake output (ignoring Q/K) MUST fail decisively!
          size_t fake_bad = 0, fake_nan = 0;
          double fake_ae = 0.0, fake_re = 0.0;
          {
            // Synthesize uniform-weight fake row 1000 vs ref_base_a[1000] & ref_base_b[1000]
            const double diff_a = std::fabs(uniform_base[1000] - ref_base_a[1000]);
            const double diff_b = std::fabs(uniform_base[1000] - ref_base_b[1000]);
            if (!(diff_a > 1.0 && diff_b > 1.5)) {
              fail_msg("3i-analytic self-test", "uniform Q/K-ignoring baseline not separated");
            }
          }
          // Verify actual silicon output A & B across all 33,554,432 elements each!
          for (int idx = 0; idx < 2; ++idx) {
            const char* lbl = (idx == 0) ? "3i-analytic. 16K QK-Aware Full-Buf #A"
                                         : "3i-analytic. 16K QK-Aware Full-Buf #B";
            const auto& ho_v = (idx == 0) ? ho_a : ho_b;
            const auto& rb = (idx == 0) ? ref_base_a : ref_base_b;
            eval_full_analytic(ho_v, rb, fake_bad, fake_nan, fake_ae, fake_re);
            if (fake_bad == 0u && fake_nan == 0u) {
              std::printf("  [PASS] %-44s (all %zu/33554432 exact, max_abs=%.4f, max_rel=%.4f)\n",
                          lbl, ho_v.size(), fake_ae, fake_re);
            } else {
              char buf[160];
              std::snprintf(buf, sizeof(buf), "bad=%zu nans=%zu max_abs=%.4f max_rel=%.4f",
                            fake_bad, fake_nan, fake_ae, fake_re);
              fail_msg(lbl, buf);
            }
          }
          // Cross-check: feeding Replay #A output against Replay #B ref MUST fail (proves distinctness)
          eval_full_analytic(ho_a, ref_base_b, fake_bad, fake_nan, fake_ae, fake_re);
          if (fake_bad < 33000000u) {
            fail_msg("3i-analytic cross-check", "Replay #A unexpectedly matched Replay #B ref");
          }
        }
      }
    }
  }

  // 3i-rollback: Late failure inside CompiledAttention::compile_flash() (HND D=128 Hkv=2
  //              kv_len=33,554,432 -> K dim-2 stride == 2^32 throws AFTER begin_capture())
  //              MUST roll back capture so stream.is_capturing()==false and stream stays usable!
  {
    AttentionConfig bad_cfg{};
    bad_cfg.num_q_heads = 2; bad_cfg.num_kv_heads = 2; bad_cfg.head_dim = 128;
    bad_cfg.q_len = 1; bad_cfg.kv_len = 33554432u;
    bad_cfg.tile_q = 1; bad_cfg.tile_k = 128;
    bad_cfg.causal = true;
    bad_cfg.q_layout = bad_cfg.kv_layout = bad_cfg.out_layout = KvLayout::HND;
    const auto bad_plan = AttentionPlan::plan(bad_cfg);

    bool threw_late = false;
    try {
      (void)CompiledAttention::compile_flash(stream, cache, sram, bad_plan);
    } catch (const std::exception&) {
      threw_late = true;
    }
    const bool clean_after = !stream.is_capturing();

    // Immediately execute an eager op on the same Stream to verify zero residual capture state.
    auto da = dev.alloc_hbm(128u * 2u);
    auto db = dev.alloc_hbm(128u * 2u);
    auto dc = dev.alloc_hbm(128u * 2u);
    std::vector<uint16_t> ha(128u, f32_to_bf16(2.0f)), hb(128u, f32_to_bf16(3.5f)), hc(128u, 0u);
    dev.copy_h2d(da.addr(), ha.data(), ha.size() * 2u);
    dev.copy_h2d(db.addr(), hb.data(), hb.size() * 2u);
    residual_add(stream, cache, da.addr(), db.addr(), dc.addr(), 1u, 128u, DType::BF16);
    stream.sync();
    dev.copy_d2h(hc.data(), dc.addr(), hc.size() * 2u);
    bool eager_ok = true;
    for (uint16_t v : hc) {
      if (!(bf16_to_f32(v) == 5.5f)) eager_ok = false;
    }

    if (threw_late && clean_after && eager_ok) {
      std::printf("  [PASS] %-44s (2^32 K-stride rolled back, eager op ran immediately)\n",
                  "3i-rollback. compile_flash abort_capture");
    } else {
      fail_msg("3i-rollback. compile_flash abort_capture",
               "stream stayed capturing or failed eager recovery");
    }
  }
}

// =============================================================================
// Section 4: Full Single-Card Transformer Layer (BF16 + FP8 MLP) in ONE GraphExec
// =============================================================================
void run_section4_transformer_layer(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 4: Full Single-Card Transformer Layer (GraphExec + Hot Patching) ---\n");
  auto sram = dev.sram_arena();

  // 4a. Complete BF16 Decoder Layer (S=256, D=2048, H_q=16, H_kv=4, head_dim=128, inter=4096)
  //     Captured into ONE GraphExec with PatchSlot hot-patching + 3x unsynced launches!
  {
    constexpr uint32_t S = 256, D = 2048, Hq = 16, Hkv = 4, HD = 128, Inter = 4096;
    constexpr uint32_t Q_dim = Hq * HD, KV_dim = Hkv * HD, max_pos = 1024, max_slots = 1024;
    constexpr float eps = 1e-6f;

    auto mk_weight = [](uint64_t seed, size_t n, float scale, std::vector<float>& q_out) {
      std::vector<float> raw(n);
      for (size_t i = 0; i < n; ++i) raw[i] = det_val(seed + i, scale);
      return to_bf16_vec(raw, &q_out);
    };

    const float w_scale = 0.04f;
    std::vector<float> q_g1, q_g2, q_wq, q_wk, q_wv, q_wo, q_wgu, q_wd, q_cs;
    std::vector<float> raw_g1(D), raw_g2(D), raw_cs(max_pos * HD);
    for (uint32_t i = 0; i < D; ++i) {
      raw_g1[i] = 1.0f + det_val(100000 + i, 0.1f);
      raw_g2[i] = 1.0f + det_val(101000 + i, 0.1f);
    }
    for (uint32_t p = 0; p < max_pos; ++p) {
      for (uint32_t d = 0; d < HD / 2u; ++d) {
        const double ang = p * std::pow(10000.0, -2.0 * d / HD);
        raw_cs[p * HD + d] = static_cast<float>(std::cos(ang));
        raw_cs[p * HD + HD / 2u + d] = static_cast<float>(std::sin(ang));
      }
    }

    auto h_g1 = to_bf16_vec(raw_g1, &q_g1);
    auto h_g2 = to_bf16_vec(raw_g2, &q_g2);
    auto h_cs = to_bf16_vec(raw_cs, &q_cs);
    auto h_wq = mk_weight(110000, static_cast<size_t>(Q_dim) * D, w_scale, q_wq);
    auto h_wk = mk_weight(120000, static_cast<size_t>(KV_dim) * D, w_scale, q_wk);
    auto h_wv = mk_weight(130000, static_cast<size_t>(KV_dim) * D, w_scale, q_wv);
    auto h_wo = mk_weight(140000, static_cast<size_t>(D) * Q_dim, w_scale, q_wo);
    auto h_wgu = mk_weight(150000, static_cast<size_t>(2u * Inter) * D, w_scale, q_wgu);
    auto h_wd = mk_weight(160000, static_cast<size_t>(D) * Inter, w_scale, q_wd);

    // Upload static weights & scratch activations
    auto upload_bf16 = [&](const std::vector<uint16_t>& v) {
      auto b = dev.alloc_hbm(v.size() * 2u);
      dev.copy_h2d(b.addr(), v.data(), v.size() * 2u);
      return b;
    };
    auto d_g1 = upload_bf16(h_g1), d_g2 = upload_bf16(h_g2), d_cs = upload_bf16(h_cs);
    auto d_wq = upload_bf16(h_wq), d_wk = upload_bf16(h_wk), d_wv = upload_bf16(h_wv);
    auto d_wo = upload_bf16(h_wo), d_wgu = upload_bf16(h_wgu), d_wd = upload_bf16(h_wd);

    auto d_norm1 = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);
    auto d_q = dev.alloc_hbm(static_cast<size_t>(S) * Q_dim * 2u);
    auto d_k = dev.alloc_hbm(static_cast<size_t>(S) * KV_dim * 2u);
    auto d_v = dev.alloc_hbm(static_cast<size_t>(S) * KV_dim * 2u);
    auto d_kc = dev.alloc_hbm(static_cast<size_t>(max_slots) * KV_dim * 2u);
    auto d_vc = dev.alloc_hbm(static_cast<size_t>(max_slots) * KV_dim * 2u);
    auto d_attn = dev.alloc_hbm(static_cast<size_t>(S) * Q_dim * 2u);
    auto d_oproj = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);
    auto d_norm2 = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);
    auto d_gu = dev.alloc_hbm(static_cast<size_t>(S) * 2u * Inter * 2u);
    auto d_act = dev.alloc_hbm(static_cast<size_t>(S) * Inter * 2u);

    // 3 distinct (x_in, positions, slots, out_final) sets for 3x unsynced hot-patched launches!
    Buffer d_x[3], d_pos[3], d_slots[3], d_out[3];
    std::vector<float> q_x[3];
    std::vector<int32_t> h_pos[3], h_slots[3];
    for (int k = 0; k < 3; ++k) {
      auto hx = mk_weight(200000 + k * 50000, static_cast<size_t>(S) * D, 0.5f, q_x[k]);
      d_x[k] = upload_bf16(hx);
      d_out[k] = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);
      h_pos[k].resize(S);
      h_slots[k].resize(S);
      for (uint32_t t = 0; t < S; ++t) {
        h_pos[k][t] = static_cast<int32_t>(t + k * 32u);
        h_slots[k][t] = static_cast<int32_t>(t + k * S);
      }
      d_pos[k] = dev.alloc_hbm(S * 4u);
      d_slots[k] = dev.alloc_hbm(S * 4u);
      dev.copy_h2d(d_pos[k].addr(), h_pos[k].data(), S * 4u);
      dev.copy_h2d(d_slots[k].addr(), h_slots[k].data(), S * 4u);
    }

    AttentionConfig acfg{};
    acfg.num_q_heads = Hq; acfg.num_kv_heads = Hkv; acfg.head_dim = HD;
    acfg.q_len = S; acfg.kv_len = S;
    acfg.tile_q = 256; acfg.tile_k = 256;
    acfg.causal = true;
    acfg.q_layout = acfg.kv_layout = acfg.out_layout = KvLayout::NHD;
    const auto aplan = AttentionPlan::plan(acfg);

    // Capture the ENTIRE Transformer Layer into ONE hot-patchable GraphExec!
    stream.begin_capture();
    AddrRef p_x = stream.param_addr(d_x[0].addr());
    AddrRef p_pos = stream.param_addr(d_pos[0].addr());
    AddrRef p_slots = stream.param_addr(d_slots[0].addr());
    AddrRef p_out = stream.param_addr(d_out[0].addr());

    // 1. Pre-Attention RMSNorm
    rms_norm(stream, cache, p_x, d_g1.addr(), d_norm1.addr(), S, D, eps);

    // 2. Q / K / V Projections (2xMME, disjoint outputs -> auto-pipelined with zero barrier)
    auto add_linear = [&](AddrRef a, uint64_t w, AddrRef c, uint32_t m, uint32_t n, uint32_t k,
                          bool accum = false) {
      GemmParams gp{};
      gp.addr_a = a; gp.addr_b = w; gp.addr_c = c;
      gp.M = m; gp.N = n; gp.K = k;
      gp.dtype_in = DType::BF16; gp.dtype_out = DType::BF16;
      gp.trans_b = true;
      gp.accumulate = accum;
      stream.gemm(gp);
    };
    add_linear(d_norm1.addr(), d_wq.addr(), d_q.addr(), S, Q_dim, D);
    add_linear(d_norm1.addr(), d_wk.addr(), d_k.addr(), S, KV_dim, D);
    add_linear(d_norm1.addr(), d_wv.addr(), d_v.addr(), S, KV_dim, D);

    // 3. In-place RoPE on Q & K + True In-place KV-Cache Store
    rotary_pos(stream, cache, d_q.addr(), d_k.addr(), p_pos, d_cs.addr(),
               d_q.addr(), d_k.addr(), S, Hq, Hkv, HD, HD, max_pos, /*is_neox=*/true);
    kv_store_inplace(stream, cache, d_k.addr(), d_v.addr(), p_slots,
                     d_kc.addr(), d_vc.addr(), S, Hkv, HD, max_slots);

    // 4. 48 MiB SRAM FlashAttention (NHD -> NHD, zero HBM intermediate spills)
    flash_attention_sram(stream, cache, sram, aplan,
                         d_q.addr(), d_k.addr(), d_v.addr(), d_attn.addr());

    // 5. O-Proj + FusedAdd-RMSNorm (writes res1 directly into p_out!)
    add_linear(d_attn.addr(), d_wo.addr(), d_oproj.addr(), S, D, Q_dim);
    fused_add_rms_norm(stream, cache, d_oproj.addr(), p_x, d_g2.addr(),
                       p_out, d_norm2.addr(), S, D, eps);

    // 6. MLP: GateUp GEMM -> Codegen SwiGLU -> Down-Proj with Hardware MME AXI RMW Residual into p_out!
    add_linear(d_norm2.addr(), d_wgu.addr(), d_gu.addr(), S, 2u * Inter, D);
    swiglu(stream, cache, d_gu.addr(), d_act.addr(), S, Inter, DType::BF16);
    add_linear(d_act.addr(), d_wd.addr(), p_out, S, D, Inter, /*accum=*/true);

    auto layer_exec = stream.end_capture();

    std::printf("  [INFO] BF16 Transformer Layer GraphExec (S=%u, D=%u, Hq=%u, Hkv=%u, Inter=%u):\n"
                "         MME=%zu, TPC=%zu, VSOB=%zu, immutable=%zu B, patched=%zu B\n",
                S, D, Hq, Hkv, Inter,
                layer_exec.num_mme_ops(), layer_exec.num_tpc_ops(),
                layer_exec.num_virtual_sob_waits(),
                layer_exec.immutable_blob_bytes(), layer_exec.patched_blob_bytes());

    // Fire 3x back-to-back UNSYNCED hot-patched launches!
    for (int k = 0; k < 3; ++k) {
      layer_exec.set_addr(p_x, d_x[k].addr());
      layer_exec.set_addr(p_pos, d_pos[k].addr());
      layer_exec.set_addr(p_slots, d_slots[k].addr());
      layer_exec.set_addr(p_out, d_out[k].addr());
      stream.launch(layer_exec);
    }
    stream.sync();

    // Verify ALL 3 unsynced outputs: full-buffer finiteness + exact FP64 layer reference on sampled tokens!
    auto matmul_f64 = [](const std::vector<float>& a, const std::vector<float>& b,
                         uint32_t m, uint32_t n, uint32_t k, bool bf16_round = true) {
      std::vector<float> c(static_cast<size_t>(m) * n);
      for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t col = 0; col < n; ++col) {
          double acc = 0.0;
          const float* ar = a.data() + static_cast<size_t>(r) * k;
          const float* br = b.data() + static_cast<size_t>(col) * k;
          for (uint32_t kk = 0; kk < k; ++kk) acc += static_cast<double>(ar[kk]) * br[kk];
          c[static_cast<size_t>(r) * n + col] =
              bf16_round ? bf16_to_f32(f32_to_bf16(static_cast<float>(acc)))
                         : static_cast<float>(acc);
        }
      }
      return c;
    };

    const std::vector<uint32_t> check_rows = {0u, 17u, 127u, 128u, 255u};
    for (int k = 0; k < 3; ++k) {
      std::vector<uint16_t> h_out_bf(static_cast<size_t>(S) * D);
      dev.copy_d2h(h_out_bf.data(), d_out[k].addr(), h_out_bf.size() * 2u);
      size_t bad_fin = 0;
      if (!check_all_finite_bf16(h_out_bf.data(), h_out_bf.size(), &bad_fin)) {
        fail_msg("BF16 Transformer Layer finiteness", "non-finite output detected");
        continue;
      }
      const auto got_all = from_bf16_vec(h_out_bf);

      // Compute exact FP64 full-layer reference across all S rows for attention + sampled rows for MLP!
      std::vector<float> norm1(static_cast<size_t>(S) * D);
      for (uint32_t r = 0; r < S; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) ss += static_cast<double>(q_x[k][r * D + c]) * q_x[k][r * D + c];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t c = 0; c < D; ++c) {
          norm1[r * D + c] = bf16_to_f32(f32_to_bf16(static_cast<float>(q_x[k][r * D + c] * inv * q_g1[c])));
        }
      }
      auto ref_q = matmul_f64(norm1, q_wq, S, Q_dim, D);
      auto ref_k = matmul_f64(norm1, q_wk, S, KV_dim, D);
      auto ref_v = matmul_f64(norm1, q_wv, S, KV_dim, D);
      // In-place RoPE
      auto apply_rope_host = [&](std::vector<float>& t, uint32_t heads) {
        for (uint32_t s = 0; s < S; ++s) {
          const uint32_t p = static_cast<uint32_t>(h_pos[k][s]);
          for (uint32_t h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(s) * heads + h) * HD;
            for (uint32_t d = 0; d < HD / 2u; ++d) {
              const double c = q_cs[p * HD + d];
              const double sn = q_cs[p * HD + HD / 2u + d];
              const double x0 = t[base + d], x1 = t[base + HD / 2u + d];
              t[base + d] = bf16_to_f32(f32_to_bf16(static_cast<float>(x0 * c - x1 * sn)));
              t[base + HD / 2u + d] = bf16_to_f32(f32_to_bf16(static_cast<float>(x1 * c + x0 * sn)));
            }
          }
        }
      };
      apply_rope_host(ref_q, Hq);
      apply_rope_host(ref_k, Hkv);
      const auto ref_attn_d = attention_ref_f64(acfg, ref_q, ref_k, ref_v);

      // Evaluate exact O-Proj + FusedAddRMSNorm + GateUp + SwiGLU + DownProj+RMW on check_rows
      std::vector<float> got_sample;
      std::vector<double> ref_sample;
      got_sample.reserve(check_rows.size() * D);
      ref_sample.reserve(check_rows.size() * D);
      for (uint32_t r : check_rows) {
        std::vector<float> a_row(Q_dim);
        for (uint32_t c = 0; c < Q_dim; ++c) {
          a_row[c] = bf16_to_f32(f32_to_bf16(static_cast<float>(ref_attn_d[static_cast<size_t>(r) * Q_dim + c])));
        }
        auto o_row = matmul_f64(a_row, q_wo, 1u, D, Q_dim);
        std::vector<float> res1(D), norm2(D);
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) {
          res1[c] = bf16_to_f32(f32_to_bf16(o_row[c] + q_x[k][static_cast<size_t>(r) * D + c]));
          ss += static_cast<double>(res1[c]) * res1[c];
        }
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t c = 0; c < D; ++c) {
          norm2[c] = bf16_to_f32(f32_to_bf16(static_cast<float>(res1[c] * inv * q_g2[c])));
        }
        auto gu_row = matmul_f64(norm2, q_wgu, 1u, 2u * Inter, D);
        std::vector<float> act_row(Inter);
        for (uint32_t c = 0; c < Inter; ++c) {
          act_row[c] = bf16_to_f32(f32_to_bf16(static_cast<float>(silu_f64(gu_row[c]) * gu_row[Inter + c])));
        }
        auto down_row = matmul_f64(act_row, q_wd, 1u, D, Inter, /*bf16_round=*/false);
        for (uint32_t c = 0; c < D; ++c) {
          got_sample.push_back(got_all[static_cast<size_t>(r) * D + c]);
          ref_sample.push_back(static_cast<double>(down_row[c]) + res1[c]);
        }
      }
      char name[64];
      std::snprintf(name, sizeof(name), "4a. BF16 Transformer Layer HotPatch #%d", k);
      verify_vec_close(name, got_sample, ref_sample, 8e-2, 4e-2);
    }

    // Benchmark steady-state submit & end-to-end latency on Mod 2
    constexpr int kWarmup = 5, kIters = 20;
    for (int i = 0; i < kWarmup; ++i) stream.launch(layer_exec);
    stream.sync();

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      layer_exec.set_addr(p_x, d_x[i % 3].addr());
      layer_exec.set_addr(p_out, d_out[i % 3].addr());
      stream.launch(layer_exec);
    }
    auto t_sub = std::chrono::steady_clock::now();
    stream.sync();
    auto t_end = std::chrono::steady_clock::now();

    const double submit_us =
        std::chrono::duration<double, std::micro>(t_sub - t0).count() / kIters;
    const double e2e_us =
        std::chrono::duration<double, std::micro>(t_end - t0).count() / kIters;
    // GEMM + Attention FLOPs per layer:
    //   2 * S * (Q*D + 2*KV*D + D*Q + 2*Inter*D + D*Inter) + 4 * Hq * S^2 * HD / 2 (causal)
    const double gemm_flops = 2.0 * S *
        (static_cast<double>(Q_dim) * D + 2.0 * KV_dim * D + static_cast<double>(D) * Q_dim +
         3.0 * Inter * D);
    const double attn_flops = 2.0 * Hq * S * S * HD;  // causal 0.5 * 4 * Hq * S^2 * HD
    const double tflops = (gemm_flops + attn_flops) / (e2e_us * 1e6);
    std::printf("  [PERF] BF16 Transformer Layer (S=%u, D=%u, Inter=%u): "
                "set+launch=%.1f us, steady_amortized=%.1f us (%.1f TFLOPS effective)\n",
                S, D, Inter, submit_us, e2e_us, tflops);

    // 4a-multi. Verify 2 consecutive BF16 Transformer layers in ONE GraphExec reusing SramArena!
    {
      auto d_mid = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);
      auto d_out2 = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);
      auto d_mid_ref = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);

      // Run 2 separate launches of single-layer GraphExec as exact reference: out_ref = L(L(x[0]))
      layer_exec.set_addr(p_x, d_x[0].addr());
      layer_exec.set_addr(p_pos, d_pos[0].addr());
      layer_exec.set_addr(p_slots, d_slots[0].addr());
      layer_exec.set_addr(p_out, d_mid_ref.addr());
      stream.launch(layer_exec);
      layer_exec.set_addr(p_x, d_mid_ref.addr());
      layer_exec.set_addr(p_pos, d_pos[1].addr());
      layer_exec.set_addr(p_slots, d_slots[1].addr());
      layer_exec.set_addr(p_out, d_out[2].addr());
      stream.launch(layer_exec);
      stream.sync();

      std::vector<uint16_t> h_ref2(static_cast<size_t>(S) * D);
      dev.copy_d2h(h_ref2.data(), d_out[2].addr(), h_ref2.size() * 2u);

      // Now capture BOTH layers into ONE GraphExec sharing the same SramArena!
      stream.begin_capture();
      for (int layer = 0; layer < 2; ++layer) {
        const uint64_t xin = (layer == 0) ? d_x[0].addr() : d_mid.addr();
        const uint64_t xout = (layer == 0) ? d_mid.addr() : d_out2.addr();
        const uint64_t pos_a = d_pos[layer].addr();
        const uint64_t slt_a = d_slots[layer].addr();

        rms_norm(stream, cache, xin, d_g1.addr(), d_norm1.addr(), S, D, eps);
        add_linear(d_norm1.addr(), d_wq.addr(), d_q.addr(), S, Q_dim, D);
        add_linear(d_norm1.addr(), d_wk.addr(), d_k.addr(), S, KV_dim, D);
        add_linear(d_norm1.addr(), d_wv.addr(), d_v.addr(), S, KV_dim, D);
        rotary_pos(stream, cache, d_q.addr(), d_k.addr(), pos_a, d_cs.addr(),
                   d_q.addr(), d_k.addr(), S, Hq, Hkv, HD, HD, max_pos, true);
        kv_store_inplace(stream, cache, d_k.addr(), d_v.addr(), slt_a,
                         d_kc.addr(), d_vc.addr(), S, Hkv, HD, max_slots);
        flash_attention_sram(stream, cache, sram, aplan,
                             d_q.addr(), d_k.addr(), d_v.addr(), d_attn.addr());
        add_linear(d_attn.addr(), d_wo.addr(), d_oproj.addr(), S, D, Q_dim);
        fused_add_rms_norm(stream, cache, d_oproj.addr(), xin, d_g2.addr(),
                           xout, d_norm2.addr(), S, D, eps);
        add_linear(d_norm2.addr(), d_wgu.addr(), d_gu.addr(), S, 2u * Inter, D);
        swiglu(stream, cache, d_gu.addr(), d_act.addr(), S, Inter, DType::BF16);
        add_linear(d_act.addr(), d_wd.addr(), xout, S, D, Inter, /*accum=*/true);
      }
      auto two_layer_exec = stream.end_capture();
      stream.launch(two_layer_exec);
      stream.sync();

      std::vector<uint16_t> h_got2(static_cast<size_t>(S) * D);
      dev.copy_d2h(h_got2.data(), d_out2.addr(), h_got2.size() * 2u);
      if (h_got2 == h_ref2) {
        std::printf("  [PASS] %-44s (bit-exact across 2 layers, MME=%zu, TPC=%zu, VSOB=%zu)\n",
                    "4a-multi. 2-Layer GraphExec SRAM reuse",
                    two_layer_exec.num_mme_ops(), two_layer_exec.num_tpc_ops(),
                    two_layer_exec.num_virtual_sob_waits());
      } else {
        fail_msg("4a-multi. 2-Layer GraphExec SRAM reuse",
                 "2-layer fused GraphExec output differed from sequential 2x 1-layer launches");
      }
    }
  }

  // 4b. FP8 Transformer MLP Block in ONE GraphExec:
  //     rms_norm_fp8_quant -> FP8 GateUp GEMM -> Codegen Epilogue -> Codegen SwiGLU
  //     -> fp8_row_quant -> FP8 Down GEMM -> Codegen Residual Epilogue
  {
    constexpr uint32_t S = 256, D = 2048, Inter = 4096;
    constexpr float eps = 1e-6f;

    std::vector<float> rx(S * D), rg(D), rw_gu(2u * Inter * D), rw_d(D * Inter);
    for (size_t i = 0; i < rx.size(); ++i) rx[i] = det_val(300000 + i, 0.8f);
    for (size_t i = 0; i < rg.size(); ++i) rg[i] = 1.0f + det_val(310000 + i, 0.1f);
    for (size_t i = 0; i < rw_gu.size(); ++i) rw_gu[i] = det_val(320000 + i, 0.04f);
    for (size_t i = 0; i < rw_d.size(); ++i) rw_d[i] = det_val(330000 + i, 0.04f);

    std::vector<float> qx, qg, wgu_dq, wd_dq, wgu_sc, wd_sc;
    std::vector<uint8_t> wgu_fp8, wd_fp8;
    auto hx = to_bf16_vec(rx, &qx);
    auto hg = to_bf16_vec(rg, &qg);
    quantize_fp8_rows_host(rw_gu, 2u * Inter, D, wgu_fp8, wgu_sc, wgu_dq);
    quantize_fp8_rows_host(rw_d, D, Inter, wd_fp8, wd_sc, wd_dq);

    auto d_x = dev.alloc_hbm(hx.size() * 2u);
    auto d_g = dev.alloc_hbm(hg.size() * 2u);
    auto d_x_fp8 = dev.alloc_hbm(S * D);
    auto d_x_sc = dev.alloc_hbm(S * 4u);
    auto d_wgu_fp8 = dev.alloc_hbm(wgu_fp8.size());
    auto d_wgu_sc = dev.alloc_hbm(wgu_sc.size() * 4u);
    auto d_gu_f32 = dev.alloc_hbm(static_cast<size_t>(S) * 2u * Inter * 4u);
    auto d_gu_bf16 = dev.alloc_hbm(static_cast<size_t>(S) * 2u * Inter * 2u);
    auto d_act_bf16 = dev.alloc_hbm(static_cast<size_t>(S) * Inter * 2u);
    auto d_act_fp8 = dev.alloc_hbm(static_cast<size_t>(S) * Inter);
    auto d_act_sc = dev.alloc_hbm(S * 4u);
    auto d_wd_fp8 = dev.alloc_hbm(wd_fp8.size());
    auto d_wd_sc = dev.alloc_hbm(wd_sc.size() * 4u);
    auto d_down_f32 = dev.alloc_hbm(static_cast<size_t>(S) * D * 4u);
    auto d_out = dev.alloc_hbm(static_cast<size_t>(S) * D * 2u);

    dev.copy_h2d(d_x.addr(), hx.data(), hx.size() * 2u);
    dev.copy_h2d(d_g.addr(), hg.data(), hg.size() * 2u);
    dev.copy_h2d(d_wgu_fp8.addr(), wgu_fp8.data(), wgu_fp8.size());
    dev.copy_h2d(d_wgu_sc.addr(), wgu_sc.data(), wgu_sc.size() * 4u);
    dev.copy_h2d(d_wd_fp8.addr(), wd_fp8.data(), wd_fp8.size());
    dev.copy_h2d(d_wd_sc.addr(), wd_sc.data(), wd_sc.size() * 4u);

    stream.begin_capture();
    rms_norm_fp8_quant(stream, cache, d_x.addr(), d_g.addr(), d_x_fp8.addr(), d_x_sc.addr(),
                       S, D, eps, 0.0f, 240.0f);
    {
      GemmParams gp{};
      gp.addr_a = d_x_fp8.addr(); gp.addr_b = d_wgu_fp8.addr(); gp.addr_c = d_gu_f32.addr();
      gp.M = S; gp.N = 2u * Inter; gp.K = D;
      gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32;
      gp.trans_b = true;
      stream.gemm(gp);
    }
    dequant_swiglu(stream, cache, d_gu_f32.addr(), d_x_sc.addr(), d_wgu_sc.addr(),
                   d_act_bf16.addr(), S, Inter, DType::FP32, DType::BF16);
    fp8_row_quant(stream, cache, d_act_bf16.addr(), d_act_fp8.addr(), d_act_sc.addr(),
                  S, Inter, 240.0f);
    {
      GemmParams gp{};
      gp.addr_a = d_act_fp8.addr(); gp.addr_b = d_wd_fp8.addr(); gp.addr_c = d_down_f32.addr();
      gp.M = S; gp.N = D; gp.K = Inter;
      gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32;
      gp.trans_b = true;
      stream.gemm(gp);
    }
    bias_scale_residual_epilogue(stream, cache, d_down_f32.addr(), d_act_sc.addr(), d_wd_sc.addr(),
                                 AddrRef{}, d_x.addr(), d_out.addr(),
                                 S, D, DType::FP32, DType::BF16);
    auto fp8_exec = stream.end_capture();

    stream.launch(fp8_exec);
    stream.sync();

    // Bit-exact parity check: fused dequant_swiglu == separate epilogue + swiglu on d_gu_f32!
    {
      auto d_act_ref = dev.alloc_hbm(static_cast<size_t>(S) * Inter * 2u);
      bias_scale_residual_epilogue(stream, cache, d_gu_f32.addr(), d_x_sc.addr(), d_wgu_sc.addr(),
                                   AddrRef{}, AddrRef{}, d_gu_bf16.addr(),
                                   S, 2u * Inter, DType::FP32, DType::BF16);
      swiglu(stream, cache, d_gu_bf16.addr(), d_act_ref.addr(), S, Inter, DType::BF16);
      stream.sync();
      std::vector<uint16_t> h_fused(static_cast<size_t>(S) * Inter);
      std::vector<uint16_t> h_sep(h_fused.size());
      dev.copy_d2h(h_fused.data(), d_act_bf16.addr(), h_fused.size() * 2u);
      dev.copy_d2h(h_sep.data(), d_act_ref.addr(), h_sep.size() * 2u);
      if (h_fused == h_sep) {
        std::printf("  [PASS] %-44s (0/%zu BF16 bit diffs vs epilogue+swiglu)\n",
                    "4b-parity. dequant_swiglu bit-exact", h_fused.size());
      } else {
        fail_msg("4b-parity. dequant_swiglu bit-exact", "fused output differed from epilogue+swiglu");
      }
    }

    std::vector<uint16_t> h_out_bf(S * D);
    dev.copy_d2h(h_out_bf.data(), d_out.addr(), h_out_bf.size() * 2u);
    size_t bad_fin = 0;
    if (!check_all_finite_bf16(h_out_bf.data(), h_out_bf.size(), &bad_fin)) {
      fail_msg("4b. FP8 Transformer MLP finiteness", "non-finite output detected");
    } else {
      const auto got_all = from_bf16_vec(h_out_bf);
      const std::vector<uint32_t> check_rows = {0u, 63u, 128u, 255u};
      std::vector<float> got_s;
      std::vector<double> ref_s;
      for (uint32_t r : check_rows) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) ss += static_cast<double>(qx[r * D + c]) * qx[r * D + c];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        std::vector<double> n1(D);
        for (uint32_t c = 0; c < D; ++c) n1[c] = qx[r * D + c] * inv * qg[c];
        std::vector<double> gu(2u * Inter, 0.0);
        for (uint32_t col = 0; col < 2u * Inter; ++col) {
          double acc = 0.0;
          for (uint32_t kk = 0; kk < D; ++kk) acc += n1[kk] * wgu_dq[static_cast<size_t>(col) * D + kk];
          gu[col] = acc;
        }
        std::vector<double> act(Inter);
        for (uint32_t c = 0; c < Inter; ++c) act[c] = silu_f64(gu[c]) * gu[Inter + c];
        for (uint32_t col = 0; col < D; ++col) {
          double acc = 0.0;
          for (uint32_t kk = 0; kk < Inter; ++kk) acc += act[kk] * wd_dq[static_cast<size_t>(col) * Inter + kk];
          got_s.push_back(got_all[static_cast<size_t>(r) * D + col]);
          ref_s.push_back(acc + qx[static_cast<size_t>(r) * D + col]);
        }
      }
      verify_vec_close("4b. FP8 Transformer MLP GraphExec", got_s, ref_s, 0.15, 0.12);
    }

    constexpr int kWarmup = 5, kIters = 20;
    for (int i = 0; i < kWarmup; ++i) stream.launch(fp8_exec);
    stream.sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) stream.launch(fp8_exec);
    stream.sync();
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const double flops = 2.0 * S * 3.0 * Inter * D;
    std::printf("  [PERF] FP8 Transformer MLP (S=%u, D=%u, Inter=%u): "
                "steady_amortized=%.1f us (%.1f TFLOPS effective)\n",
                S, D, Inter, us, flops / (us * 1e6));

    // 4b-sram: 48 MiB SRAM FP8 MLP (S=1024 2-slot Ping-Pong + bit-exact check vs HBM path,
    //          plus odd-tile tail S=700 check and PatchSlot hot-patching check!)
    {
      constexpr uint32_t S_pp = 1024u;
      std::vector<float> rx_pp(static_cast<size_t>(S_pp) * D);
      for (size_t i = 0; i < rx_pp.size(); ++i) rx_pp[i] = det_val(350000 + i, 0.8f);
      auto hx_pp = to_bf16_vec(rx_pp);

      auto d_x_pp = dev.alloc_hbm(hx_pp.size() * 2u);
      auto d_out_hbm = dev.alloc_hbm(hx_pp.size() * 2u);
      auto d_out_sram = dev.alloc_hbm(hx_pp.size() * 2u);
      auto d_x_fp8_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * D);
      auto d_x_sc_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * 4u);
      auto d_gu_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * 2u * Inter * 4u);
      auto d_act_bf_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * Inter * 2u);
      auto d_act_fp8_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * Inter);
      auto d_act_sc_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * 4u);
      auto d_down_pp = dev.alloc_hbm(static_cast<size_t>(S_pp) * D * 4u);
      dev.copy_h2d(d_x_pp.addr(), hx_pp.data(), hx_pp.size() * 2u);

      // Reference HBM GraphExec (S=1024)
      stream.begin_capture();
      rms_norm_fp8_quant(stream, cache, d_x_pp.addr(), d_g.addr(),
                         d_x_fp8_pp.addr(), d_x_sc_pp.addr(), S_pp, D, eps);
      {
        GemmParams gp{};
        gp.addr_a = d_x_fp8_pp.addr(); gp.addr_b = d_wgu_fp8.addr(); gp.addr_c = d_gu_pp.addr();
        gp.M = S_pp; gp.N = 2u * Inter; gp.K = D;
        gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
        stream.gemm(gp);
      }
      dequant_swiglu(stream, cache, d_gu_pp.addr(), d_x_sc_pp.addr(), d_wgu_sc.addr(),
                     d_act_bf_pp.addr(), S_pp, Inter);
      fp8_row_quant(stream, cache, d_act_bf_pp.addr(), d_act_fp8_pp.addr(), d_act_sc_pp.addr(),
                    S_pp, Inter);
      {
        GemmParams gp{};
        gp.addr_a = d_act_fp8_pp.addr(); gp.addr_b = d_wd_fp8.addr(); gp.addr_c = d_down_pp.addr();
        gp.M = S_pp; gp.N = D; gp.K = Inter;
        gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
        stream.gemm(gp);
      }
      bias_scale_residual_epilogue(stream, cache, d_down_pp.addr(), d_act_sc_pp.addr(), d_wd_sc.addr(),
                                   AddrRef{}, d_x_pp.addr(), d_out_hbm.addr(), S_pp, D);
      auto hbm_1024_exec = stream.end_capture();

      // Ping-Pong SRAM GraphExec (S=1024, hot-patchable x/out)
      stream.begin_capture();
      AddrRef px_pp = stream.param_addr(d_x_pp.addr());
      AddrRef po_pp = stream.param_addr(d_out_sram.addr());
      fp8_mlp_sram(stream, cache, sram,
                   px_pp, d_g.addr(),
                   d_wgu_fp8.addr(), d_wgu_sc.addr(),
                   d_wd_fp8.addr(), d_wd_sc.addr(),
                   px_pp, po_pp,
                   S_pp, D, Inter, eps);
      auto sram_1024_exec = stream.end_capture();

      stream.launch(hbm_1024_exec);
      stream.launch(sram_1024_exec);
      stream.sync();

      // Exact Eager HBM reference for 0-bit-diff Ping-Pong SRAM parity (since hbm_1024_exec
      // now auto-fuses dequant_swiglu + fp8_row_quant into one VLM-cached VLIW kernel).
      auto d_out_hbm_eager = dev.alloc_hbm(hx_pp.size() * 2u);
      rms_norm_fp8_quant(stream, cache, d_x_pp.addr(), d_g.addr(),
                         d_x_fp8_pp.addr(), d_x_sc_pp.addr(), S_pp, D, eps);
      {
        GemmParams gp{};
        gp.addr_a = d_x_fp8_pp.addr(); gp.addr_b = d_wgu_fp8.addr(); gp.addr_c = d_gu_pp.addr();
        gp.M = S_pp; gp.N = 2u * Inter; gp.K = D;
        gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
        stream.gemm(gp);
      }
      dequant_swiglu(stream, cache, d_gu_pp.addr(), d_x_sc_pp.addr(), d_wgu_sc.addr(),
                     d_act_bf_pp.addr(), S_pp, Inter);
      fp8_row_quant(stream, cache, d_act_bf_pp.addr(), d_act_fp8_pp.addr(), d_act_sc_pp.addr(),
                    S_pp, Inter);
      {
        GemmParams gp{};
        gp.addr_a = d_act_fp8_pp.addr(); gp.addr_b = d_wd_fp8.addr(); gp.addr_c = d_down_pp.addr();
        gp.M = S_pp; gp.N = D; gp.K = Inter;
        gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
        stream.gemm(gp);
      }
      bias_scale_residual_epilogue(stream, cache, d_down_pp.addr(), d_act_sc_pp.addr(), d_wd_sc.addr(),
                                   AddrRef{}, d_x_pp.addr(), d_out_hbm_eager.addr(), S_pp, D);
      stream.sync();

      std::vector<uint16_t> h_hbm(hx_pp.size()), h_hbm_eager(hx_pp.size()), h_sram(hx_pp.size());
      dev.copy_d2h(h_hbm.data(), d_out_hbm.addr(), h_hbm.size() * 2u);
      dev.copy_d2h(h_hbm_eager.data(), d_out_hbm_eager.addr(), h_hbm_eager.size() * 2u);
      dev.copy_d2h(h_sram.data(), d_out_sram.addr(), h_sram.size() * 2u);
      if (h_hbm_eager == h_sram) {
        std::printf("  [PASS] %-44s (0/%zu BF16 bit diffs vs HBM, MME=%zu TPC=%zu VSOB=%zu)\n",
                    "4b-sram. fp8_mlp_sram S=1024 Ping-Pong", h_sram.size(),
                    sram_1024_exec.num_mme_ops(), sram_1024_exec.num_tpc_ops(),
                    sram_1024_exec.num_virtual_sob_waits());
      } else {
        fail_msg("4b-sram. fp8_mlp_sram S=1024 Ping-Pong", "output differed from HBM baseline");
      }
      {
        const auto f_fused = from_bf16_vec(h_hbm);
        const auto f_ref = from_bf16_vec(h_hbm_eager);
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < f_fused.size(); ++i) {
          const double d = static_cast<double>(f_fused[i]) - static_cast<double>(f_ref[i]);
          err2 += d * d;
          ref2 += static_cast<double>(f_ref[i]) * static_cast<double>(f_ref[i]);
        }
        const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
        if (rel_l2 < 1e-3 && hbm_1024_exec.fused_tpc_ops_eliminated() >= 1u) {
          std::printf("  [PASS] %-44s (fused=%zu, rel_l2=%.3e vs Eager)\n",
                      "4b-hbm-fusion. Graph VLIW fusion parity",
                      hbm_1024_exec.fused_tpc_ops_eliminated(), rel_l2);
        } else {
          fail_msg("4b-hbm-fusion. Graph VLIW fusion parity",
                   "Graph-fused HBM MLP failed fusion count or rel_l2 < 1e-3");
        }
      }

      // Also check non-power-of-2 odd-tile tail (S=700 -> tiles 350+350) bit-exact vs HBM!
      {
        constexpr uint32_t S_tail = 700u;
        auto d_ot_hbm = dev.alloc_hbm(static_cast<size_t>(S_tail) * D * 2u);
        auto d_ot_sram = dev.alloc_hbm(static_cast<size_t>(S_tail) * D * 2u);
        rms_norm_fp8_quant(stream, cache, d_x_pp.addr(), d_g.addr(),
                           d_x_fp8_pp.addr(), d_x_sc_pp.addr(), S_tail, D, eps);
        {
          GemmParams gp{};
          gp.addr_a = d_x_fp8_pp.addr(); gp.addr_b = d_wgu_fp8.addr(); gp.addr_c = d_gu_pp.addr();
          gp.M = S_tail; gp.N = 2u * Inter; gp.K = D;
          gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
          stream.gemm(gp);
        }
        dequant_swiglu(stream, cache, d_gu_pp.addr(), d_x_sc_pp.addr(), d_wgu_sc.addr(),
                       d_act_bf_pp.addr(), S_tail, Inter);
        fp8_row_quant(stream, cache, d_act_bf_pp.addr(), d_act_fp8_pp.addr(), d_act_sc_pp.addr(),
                      S_tail, Inter);
        {
          GemmParams gp{};
          gp.addr_a = d_act_fp8_pp.addr(); gp.addr_b = d_wd_fp8.addr(); gp.addr_c = d_down_pp.addr();
          gp.M = S_tail; gp.N = D; gp.K = Inter;
          gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
          stream.gemm(gp);
        }
        bias_scale_residual_epilogue(stream, cache, d_down_pp.addr(), d_act_sc_pp.addr(), d_wd_sc.addr(),
                                     AddrRef{}, d_x_pp.addr(), d_ot_hbm.addr(), S_tail, D);
        fp8_mlp_sram(stream, cache, sram,
                     d_x_pp.addr(), d_g.addr(),
                     d_wgu_fp8.addr(), d_wgu_sc.addr(),
                     d_wd_fp8.addr(), d_wd_sc.addr(),
                     d_x_pp.addr(), d_ot_sram.addr(),
                     S_tail, D, Inter, eps);
        stream.sync();
        std::vector<uint16_t> ht_hbm(static_cast<size_t>(S_tail) * D), ht_sram(ht_hbm.size());
        dev.copy_d2h(ht_hbm.data(), d_ot_hbm.addr(), ht_hbm.size() * 2u);
        dev.copy_d2h(ht_sram.data(), d_ot_sram.addr(), ht_sram.size() * 2u);
        if (ht_hbm == ht_sram) {
          std::printf("  [PASS] %-44s (0/%zu BF16 bit diffs vs HBM)\n",
                      "4b-sram-tail. fp8_mlp_sram S=700 Eager", ht_sram.size());
        } else {
          fail_msg("4b-sram-tail. fp8_mlp_sram S=700 Eager", "output differed from HBM baseline");
        }
      }

      // 4b-sram-3tile: S=1025 -> 512 + 512 + 1 (3 tiles: exercises slot-0 reuse on tile 2,
      //                odd tile count, and 1-row short tail in BOTH Graph Capture & Eager!)
      {
        constexpr uint32_t S3 = 1025u;
        std::vector<float> rx3(static_cast<size_t>(S3) * D);
        for (size_t i = 0; i < rx3.size(); ++i) rx3[i] = det_val(380000 + i, 0.8f);
        auto hx3 = to_bf16_vec(rx3);

        auto d_x3 = dev.alloc_hbm(hx3.size() * 2u);
        auto d_o3_hbm = dev.alloc_hbm(hx3.size() * 2u);
        auto d_o3_cap = dev.alloc_hbm(hx3.size() * 2u);
        auto d_o3_egr = dev.alloc_hbm(hx3.size() * 2u);
        auto d_x3_fp8 = dev.alloc_hbm(static_cast<size_t>(S3) * D);
        auto d_x3_sc = dev.alloc_hbm(static_cast<size_t>(S3) * 4u);
        auto d_gu3 = dev.alloc_hbm(static_cast<size_t>(S3) * 2u * Inter * 4u);
        auto d_act3_bf = dev.alloc_hbm(static_cast<size_t>(S3) * Inter * 2u);
        auto d_act3_fp8 = dev.alloc_hbm(static_cast<size_t>(S3) * Inter);
        auto d_act3_sc = dev.alloc_hbm(static_cast<size_t>(S3) * 4u);
        auto d_down3 = dev.alloc_hbm(static_cast<size_t>(S3) * D * 4u);
        dev.copy_h2d(d_x3.addr(), hx3.data(), hx3.size() * 2u);

        rms_norm_fp8_quant(stream, cache, d_x3.addr(), d_g.addr(),
                           d_x3_fp8.addr(), d_x3_sc.addr(), S3, D, eps);
        {
          GemmParams gp{};
          gp.addr_a = d_x3_fp8.addr(); gp.addr_b = d_wgu_fp8.addr(); gp.addr_c = d_gu3.addr();
          gp.M = S3; gp.N = 2u * Inter; gp.K = D;
          gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
          stream.gemm(gp);
        }
        dequant_swiglu(stream, cache, d_gu3.addr(), d_x3_sc.addr(), d_wgu_sc.addr(),
                       d_act3_bf.addr(), S3, Inter);
        fp8_row_quant(stream, cache, d_act3_bf.addr(), d_act3_fp8.addr(), d_act3_sc.addr(),
                      S3, Inter);
        {
          GemmParams gp{};
          gp.addr_a = d_act3_fp8.addr(); gp.addr_b = d_wd_fp8.addr(); gp.addr_c = d_down3.addr();
          gp.M = S3; gp.N = D; gp.K = Inter;
          gp.dtype_in = DType::FP8_143; gp.dtype_out = DType::FP32; gp.trans_b = true;
          stream.gemm(gp);
        }
        bias_scale_residual_epilogue(stream, cache, d_down3.addr(), d_act3_sc.addr(), d_wd_sc.addr(),
                                     AddrRef{}, d_x3.addr(), d_o3_hbm.addr(), S3, D);

        stream.begin_capture();
        fp8_mlp_sram(stream, cache, sram,
                     d_x3.addr(), d_g.addr(),
                     d_wgu_fp8.addr(), d_wgu_sc.addr(),
                     d_wd_fp8.addr(), d_wd_sc.addr(),
                     d_x3.addr(), d_o3_cap.addr(),
                     S3, D, Inter, eps);
        auto cap3 = stream.end_capture();
        stream.launch(cap3);

        fp8_mlp_sram(stream, cache, sram,
                     d_x3.addr(), d_g.addr(),
                     d_wgu_fp8.addr(), d_wgu_sc.addr(),
                     d_wd_fp8.addr(), d_wd_sc.addr(),
                     d_x3.addr(), d_o3_egr.addr(),
                     S3, D, Inter, eps);
        stream.sync();

        std::vector<uint16_t> h3_hbm(hx3.size()), h3_cap(hx3.size()), h3_egr(hx3.size());
        dev.copy_d2h(h3_hbm.data(), d_o3_hbm.addr(), h3_hbm.size() * 2u);
        dev.copy_d2h(h3_cap.data(), d_o3_cap.addr(), h3_cap.size() * 2u);
        dev.copy_d2h(h3_egr.data(), d_o3_egr.addr(), h3_egr.size() * 2u);
        if (h3_hbm == h3_cap && h3_hbm == h3_egr && cap3.num_tpc_ops() == 12u) {
          std::printf("  [PASS] %-44s (512+512+1, 0/%zu diffs Cap & Eager, TPC=%zu VSOB=%zu)\n",
                      "4b-sram-3tile. fp8_mlp_sram S=1025", h3_cap.size(),
                      cap3.num_tpc_ops(), cap3.num_virtual_sob_waits());
        } else {
          fail_msg("4b-sram-3tile. fp8_mlp_sram S=1025",
                   "3-tile slot-0 reuse / 1-row tail mismatch vs HBM");
        }
      }

      // Uninstrumented steady-state comparison (HBM vs SRAM Ping-Pong at S=1024)
      auto bench_g = [&](const GraphExec& ex) -> double {
        for (int i = 0; i < 5; ++i) stream.launch(ex);
        stream.sync();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) stream.launch(ex);
        stream.sync();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / 20.0;
      };
      const double us_hbm = bench_g(hbm_1024_exec);
      const double us_sram = bench_g(sram_1024_exec);
      const double flops_pp = 2.0 * S_pp * 3.0 * Inter * D;
      std::printf("  [PERF] FP8 MLP S=1024: HBM=%.1f us (%.1fT) -> fp8_mlp_sram=%.1f us (%.1fT, %.2fx)\n",
                  us_hbm, flops_pp / (us_hbm * 1e6),
                  us_sram, flops_pp / (us_sram * 1e6), us_hbm / us_sram);
    }
  }
}

void run_section5_extended_vliw_and_indexing(Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n[Section 5] Extended VLIW Codegen (log/cmp/where/min/I32/U8) & Pure-VLIW Indexing...\n");

  // 5a. Device::mem_get_info() hardware sanity check
  {
    uint64_t f0 = 0, t0 = 0, f1 = 0, t1 = 0, f2 = 0, t2 = 0;
    dev.mem_get_info(f0, t0);
    {
      auto probe = dev.alloc_hbm(64ull * 1024 * 1024);
      dev.mem_get_info(f1, t1);
    }
    dev.mem_get_info(f2, t2);
    if (t0 > 0 && t0 == t1 && t1 == t2 && f0 >= f1 + 64ull * 1024 * 1024 && f2 >= f0) {
      std::printf("  [PASS] %-44s (total=%.1f GiB, free=%.1f GiB, delta=-64 MiB)\n",
                  "5a. Device::mem_get_info()",
                  static_cast<double>(t0) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(f0) / (1024.0 * 1024.0 * 1024.0));
    } else {
      fail_msg("5a. Device::mem_get_info()", "unexpected free/total delta");
    }
  }

  // 5b. IEEE-754 log (normal, subnormal, +/-0, negative, +/-inf, NaN)
  {
    constexpr uint32_t rows = 2u, cols = 128u;
    std::vector<float> hx(rows * cols, 1.0f);
    for (uint32_t i = 0; i < rows * cols; ++i) {
      hx[i] = 0.01f + static_cast<float>(i) * 0.25f;
    }
    hx[0] = 1.0f;
    hx[1] = 2.718281828f;
    hx[2] = 0.5f;
    hx[3] = 1.0e-40f;  // subnormal positive
    hx[4] = 0.0f;
    hx[5] = -0.0f;
    hx[6] = -1.0f;
    hx[7] = -std::numeric_limits<float>::infinity();
    hx[8] = std::numeric_limits<float>::infinity();
    hx[9] = std::numeric_limits<float>::quiet_NaN();
    hx[10] = 1.0e30f;
    hx[11] = 1.0e-30f;

    auto dx = dev.alloc_hbm(hx.size() * 4u);
    auto dy = dev.alloc_hbm(hx.size() * 4u);
    dev.copy_h2d(dx.addr(), hx.data(), hx.size() * 4u);

    PointwiseBuilder pb("test06_log_f32");
    Val vx = pb.input(DType::FP32);
    pb.output(pb.log(vx), DType::FP32);
    launch_pointwise(stream, cache, pb.build(),
                     std::vector<AddrRef>{dx.addr()}, std::vector<AddrRef>{dy.addr()},
                     rows, cols);
    stream.sync();

    std::vector<float> hy(hx.size());
    dev.copy_d2h(hy.data(), dy.addr(), hy.size() * 4u);
    bool ok = true;
    for (size_t i = 0; i < hx.size(); ++i) {
      const float x = hx[i];
      const float got = hy[i];
      if (std::isnan(x) || x < 0.0f) {
        if (!std::isnan(got)) { ok = false; fail_msg("5b. VLIW log IEEE-754", "expected NaN"); break; }
      } else if (x == 0.0f) {
        if (!(std::isinf(got) && got < 0.0f)) { ok = false; fail_msg("5b. VLIW log IEEE-754", "expected -inf"); break; }
      } else if (std::isinf(x)) {
        if (!(std::isinf(got) && got > 0.0f)) { ok = false; fail_msg("5b. VLIW log IEEE-754", "expected +inf"); break; }
      } else {
        const double ref = std::log(static_cast<double>(x));
        if (std::fabs(static_cast<double>(got) - ref) > 1e-5 * std::max(1.0, std::fabs(ref))) {
          char buf[128];
          std::snprintf(buf, sizeof(buf), "i=%zu x=%g got=%g ref=%g", i, x, got, ref);
          fail_msg("5b. VLIW log IEEE-754", buf);
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (normal, subnormal, +/-0, <0, +/-inf, NaN exact)\n",
                  "5b. VLIW log IEEE-754");
    }
  }

  // 5c. UINT8 full 0..255 round-trip + RowVec odd/even + non-128 tail + cmp/where/INT32
  {
    constexpr uint32_t rows = 5u, cols = 193u;
    std::vector<uint8_t> hu(rows * cols);
    std::vector<uint8_t> hrow_u(rows);
    std::vector<int32_t> hcol_i(cols);
    for (uint32_t r = 0; r < rows; ++r) {
      hrow_u[r] = static_cast<uint8_t>(r & 1u);
      for (uint32_t c = 0; c < cols; ++c) {
        hu[r * cols + c] = static_cast<uint8_t>((r * cols + c) & 0xffu);
      }
    }
    for (uint32_t c = 0; c < cols; ++c) hcol_i[c] = static_cast<int32_t>((c * 7u) % 256u);

    auto du = dev.alloc_hbm(hu.size());
    auto dru = dev.alloc_hbm(hrow_u.size());
    auto dci = dev.alloc_hbm(hcol_i.size() * 4u);
    auto do_u = dev.alloc_hbm(hu.size() + 256u);
    auto do_i = dev.alloc_hbm(hu.size() * 4u);
    dev.copy_h2d(du.addr(), hu.data(), hu.size());
    dev.copy_h2d(dru.addr(), hrow_u.data(), hrow_u.size());
    dev.copy_h2d(dci.addr(), hcol_i.data(), hcol_i.size() * 4u);
    {
      // do_u.size = 5*193 + 256 = 1221 (not 4-byte aligned); poison all bytes via copy_h2d.
      std::vector<uint8_t> poison_u(do_u.size, 0x7fu);
      dev.copy_h2d(do_u.addr(), poison_u.data(), poison_u.size());
    }

    PointwiseBuilder pb("test06_u8_i32_cmp_where");
    Val vu = pb.input(DType::UINT8, Broadcast::Full2D);
    Val vr = pb.input(DType::UINT8, Broadcast::RowVec);
    Val vc = pb.input(DType::INT32, Broadcast::ColVec);
    Val gt = pb.cmp_gt(vu, vc);
    Val sel = pb.where(vr, vu, vc);
    pb.output(vu, DType::UINT8);
    pb.output(pb.add(sel, gt), DType::INT32);
    launch_pointwise(stream, cache, pb.build(),
                     std::vector<AddrRef>{du.addr(), dru.addr(), dci.addr()},
                     std::vector<AddrRef>{do_u.addr(), do_i.addr()}, rows, cols);
    stream.sync();

    std::vector<uint8_t> go_u(hu.size() + 256u);
    std::vector<int32_t> go_i(hu.size());
    dev.copy_d2h(go_u.data(), do_u.addr(), go_u.size());
    dev.copy_d2h(go_i.data(), do_i.addr(), go_i.size() * 4u);
    bool ok = true;
    for (uint32_t r = 0; r < rows && ok; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t idx = static_cast<size_t>(r) * cols + c;
        const int32_t exp_i = (hrow_u[r] ? static_cast<int32_t>(hu[idx]) : hcol_i[c]) +
                              (static_cast<int32_t>(hu[idx]) > hcol_i[c] ? 1 : 0);
        if (go_u[idx] != hu[idx] || go_i[idx] != exp_i) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "r=%u c=%u u8=%u(exp %u) i32=%d(exp %d)",
                        r, c, go_u[idx], hu[idx], go_i[idx], exp_i);
          fail_msg("5c. UINT8 0..255 + RowVec + cmp/where", buf);
          ok = false;
          break;
        }
      }
    }
    for (size_t i = hu.size(); i < go_u.size() && ok; ++i) {
      if (go_u[i] != 0x7fu) {
        fail_msg("5c. UINT8 0..255 + RowVec + cmp/where", "sentinel clobbered past end");
        ok = false;
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (0..255 exact, odd RowVec, cols=193 tail+sentinel clean)\n",
                  "5c. UINT8 0..255 + RowVec + cmp/where");
    }
  }

  // 5d. RowReduce: reduce_min + log_softmax + UINT8/INT32 row scalars
  {
    constexpr uint32_t rows = 17u, cols = 195u;
    std::vector<float> hx(rows * cols), qx;
    std::vector<uint8_t> hm(rows * cols, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        hx[r * cols + c] = det_val(50000 + r * 300 + c, 4.0f);
        if ((r % 3u) != 0u && c == (r * 7u) % cols) hm[r * cols + c] = 1u;
      }
    }
    auto hx_bf = to_bf16_vec(hx, &qx);
    auto dx = dev.alloc_hbm(hx_bf.size() * 2u);
    auto dm = dev.alloc_hbm(hm.size());
    auto d_lsm = dev.alloc_hbm(hx_bf.size() * 2u);
    auto d_min = dev.alloc_hbm(rows * 4u);
    auto d_any = dev.alloc_hbm(rows);
    auto d_cnt = dev.alloc_hbm(rows * 4u);
    dev.copy_h2d(dx.addr(), hx_bf.data(), hx_bf.size() * 2u);
    dev.copy_h2d(dm.addr(), hm.data(), hm.size());

    RowReduceBuilder rb("test06_min_lsm_any");
    Val vx = rb.input(DType::BF16, Broadcast::Full2D);
    Val vm = rb.input(DType::UINT8, Broadcast::Full2D);
    Val mx = rb.reduce_max(vx);
    Val mn = rb.reduce_min(vx);
    Val lse = rb.add(mx, rb.log(rb.reduce_sum(rb.exp(rb.sub(vx, mx)))));
    Val any_v = rb.cmp_gt(rb.reduce_max(vm), rb.constant(0.0f));
    Val cnt_v = rb.reduce_sum(vm);
    rb.output_2d(rb.sub(vx, lse), DType::BF16);
    rb.output_row_scalar(mn, DType::FP32);
    rb.output_row_scalar(any_v, DType::UINT8);
    rb.output_row_scalar(cnt_v, DType::INT32);
    launch_row_reduce(stream, cache, rb.build(),
                      std::vector<AddrRef>{dx.addr(), dm.addr()},
                      std::vector<AddrRef>{d_lsm.addr(), d_min.addr(), d_any.addr(), d_cnt.addr()},
                      rows, cols);
    stream.sync();

    std::vector<uint16_t> h_lsm(hx_bf.size());
    std::vector<float> h_min(rows);
    std::vector<uint8_t> h_any(rows);
    std::vector<int32_t> h_cnt(rows);
    dev.copy_d2h(h_lsm.data(), d_lsm.addr(), h_lsm.size() * 2u);
    dev.copy_d2h(h_min.data(), d_min.addr(), h_min.size() * 4u);
    dev.copy_d2h(h_any.data(), d_any.addr(), h_any.size());
    dev.copy_d2h(h_cnt.data(), d_cnt.addr(), h_cnt.size() * 4u);

    std::vector<double> ref_lsm(hx.size()), ref_min(rows);
    bool exact_ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
      double rm = -1e300, rmn = 1e300, sum_e = 0.0;
      int32_t cnt = 0;
      for (uint32_t c = 0; c < cols; ++c) {
        const double v = qx[r * cols + c];
        rm = std::max(rm, v);
        rmn = std::min(rmn, v);
        cnt += hm[r * cols + c];
      }
      for (uint32_t c = 0; c < cols; ++c) sum_e += std::exp(qx[r * cols + c] - rm);
      const double lse_r = rm + std::log(sum_e);
      for (uint32_t c = 0; c < cols; ++c) ref_lsm[r * cols + c] = qx[r * cols + c] - lse_r;
      ref_min[r] = rmn;
      const uint8_t exp_any = cnt > 0 ? 1u : 0u;
      if (h_any[r] != exp_any || h_cnt[r] != cnt) {
        fail_msg("5d. RowReduce min/log_softmax/any", "UINT8/INT32 row-scalar mismatch");
        exact_ok = false;
        break;
      }
    }
    if (exact_ok &&
        verify_vec_close("5d. RowReduce reduce_min", h_min, ref_min, 1e-6, 1e-6) &&
        verify_vec_close("5d. RowReduce log_softmax BF16", from_bf16_vec(h_lsm), ref_lsm, 3e-2, 2e-2)) {
      std::printf("  [PASS] %-44s (rows=17, cols=195, min/log_softmax/any/cnt exact)\n",
                  "5d. RowReduce min + log_softmax + U8/I32");
    }
  }

  // 5e. Pure-VLIW row_gather (BF16 i32/i64 + skip_negative + strided block_table rshift=4)
  {
    constexpr uint32_t n_src = 32u, n_out = 9u, cols = 193u;
    std::vector<uint16_t> hsrc(n_src * cols);
    for (size_t i = 0; i < hsrc.size(); ++i) hsrc[i] = static_cast<uint16_t>(0x3f00u + (i % 500u));
    std::vector<int64_t> hidx64 = {5, -1, 0, 31, 32, -7, 17, 10000000000ll, 3};
    std::vector<uint16_t> hout_init(n_out * cols, 0xBEEFu);

    auto d_src = dev.alloc_hbm(hsrc.size() * 2u);
    auto d_idx = dev.alloc_hbm(hidx64.size() * 8u);
    auto d_out = dev.alloc_hbm(hout_init.size() * 2u);
    dev.copy_h2d(d_src.addr(), hsrc.data(), hsrc.size() * 2u);
    dev.copy_h2d(d_idx.addr(), hidx64.data(), hidx64.size() * 8u);
    dev.copy_h2d(d_out.addr(), hout_init.data(), hout_init.size() * 2u);

    row_gather(stream, cache, d_src.addr(), d_idx.addr(), d_out.addr(),
               n_out, n_src, cols, DType::BF16, /*i64=*/true, /*skip_negative=*/true);
    stream.sync();

    std::vector<uint16_t> got(hout_init.size());
    dev.copy_d2h(got.data(), d_out.addr(), got.size() * 2u);
    bool ok = true;
    for (uint32_t r = 0; r < n_out && ok; ++r) {
      const int64_t id = hidx64[r];
      for (uint32_t c = 0; c < cols; ++c) {
        const uint16_t exp = (id < 0) ? 0xBEEFu : (id < n_src ? hsrc[id * cols + c] : 0u);
        if (got[r * cols + c] != exp) {
          fail_msg("5e. row_gather BF16 i64+skip_neg", "element mismatch");
          ok = false;
          break;
        }
      }
    }

    // Strided INT32 req_to_token[16, 1024] -> block_table[5, 64] (col_stride=16, rshift=4)
    constexpr uint32_t max_reqs = 16u, max_ctx = 1024u, page_sz = 16u, bs = 5u, max_blks = 64u;
    std::vector<int32_t> h_rtt(max_reqs * max_ctx, 0);
    for (uint32_t req = 0; req < max_reqs; ++req) {
      for (uint32_t b = 0; b < max_blks; ++b) {
        const int32_t page_id = static_cast<int32_t>((req * 73u + b * 19u) % 4096u);
        for (uint32_t p = 0; p < page_sz; ++p) {
          h_rtt[req * max_ctx + b * page_sz + p] = page_id * static_cast<int32_t>(page_sz) +
                                                   static_cast<int32_t>(p);
        }
      }
    }
    std::vector<int32_t> h_req_idx = {7, 0, 15, 3, 11};
    auto d_rtt = dev.alloc_hbm(h_rtt.size() * 4u);
    auto d_ridx = dev.alloc_hbm(h_req_idx.size() * 4u);
    auto d_bt = dev.alloc_hbm(bs * max_blks * 4u);
    dev.copy_h2d(d_rtt.addr(), h_rtt.data(), h_rtt.size() * 4u);
    dev.copy_h2d(d_ridx.addr(), h_req_idx.data(), h_req_idx.size() * 4u);
    row_gather(stream, cache, d_rtt.addr(), d_ridx.addr(), d_bt.addr(),
               bs, max_reqs, max_blks, DType::INT32, /*i64=*/false, /*skip_neg=*/false,
               /*src_col_stride=*/page_sz, /*src_row_stride=*/max_ctx, /*rshift_i32=*/4u);
    stream.sync();
    std::vector<int32_t> got_bt(bs * max_blks);
    dev.copy_d2h(got_bt.data(), d_bt.addr(), got_bt.size() * 4u);
    for (uint32_t r = 0; r < bs && ok; ++r) {
      for (uint32_t b = 0; b < max_blks; ++b) {
        const int32_t exp = static_cast<int32_t>((h_req_idx[r] * 73u + b * 19u) % 4096u);
        if (got_bt[r * max_blks + b] != exp) {
          fail_msg("5e. row_gather strided block_table", "page_id mismatch");
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (BF16 i64+skip_neg & strided req_to_token->block_table exact)\n",
                  "5e. Pure-VLIW row_gather");
    }
  }

  // 5f. Pure-VLIW row_scatter (24-core 256B-aligned AND 1-core unaligned + fill_zero)
  {
    bool ok = true;
    for (uint32_t cols : {256u, 73u}) {
      constexpr uint32_t n_dst = 40u, n_in = 12u;
      std::vector<uint16_t> hdst(n_dst * cols, 0x1111u);
      std::vector<uint16_t> hsrc(n_in * cols);
      for (size_t i = 0; i < hsrc.size(); ++i) hsrc[i] = static_cast<uint16_t>(0x4000u + (i % 997u));
      std::vector<int32_t> hidx = {1, 0, 39, -1, 40, 2, 3, 19, 18, 25, 24, 7};
      std::vector<uint16_t> ref = hdst;
      for (uint32_t r = 0; r < n_in; ++r) {
        if (hidx[r] >= 0 && hidx[r] < static_cast<int32_t>(n_dst)) {
          for (uint32_t c = 0; c < cols; ++c) ref[hidx[r] * cols + c] = hsrc[r * cols + c];
        }
      }

      auto d_src = dev.alloc_hbm(hsrc.size() * 2u);
      auto d_idx = dev.alloc_hbm(hidx.size() * 4u);
      auto d_dst = dev.alloc_hbm(hdst.size() * 2u);
      dev.copy_h2d(d_src.addr(), hsrc.data(), hsrc.size() * 2u);
      dev.copy_h2d(d_idx.addr(), hidx.data(), hidx.size() * 4u);
      dev.copy_h2d(d_dst.addr(), hdst.data(), hdst.size() * 2u);

      row_scatter(stream, cache, d_src.addr(), d_idx.addr(), d_dst.addr(),
                  n_in, n_dst, cols, DType::BF16, /*i64=*/false, /*fill_zero=*/false);
      // Also zero rows {0, 39} via fill_zero=true
      std::vector<int32_t> hz_idx = {0, 39, -5};
      auto d_zidx = dev.alloc_hbm(hz_idx.size() * 4u);
      dev.copy_h2d(d_zidx.addr(), hz_idx.data(), hz_idx.size() * 4u);
      row_scatter(stream, cache, AddrRef{}, d_zidx.addr(), d_dst.addr(),
                  3u, n_dst, cols, DType::BF16, /*i64=*/false, /*fill_zero=*/true);
      stream.sync();

      for (int32_t z : {0, 39}) {
        for (uint32_t c = 0; c < cols; ++c) ref[z * cols + c] = 0u;
      }
      std::vector<uint16_t> got(hdst.size());
      dev.copy_d2h(got.data(), d_dst.addr(), got.size() * 2u);
      if (got != ref) {
        fail_msg("5f. Pure-VLIW row_scatter", cols == 256u ? "aligned mismatch" : "unaligned mismatch");
        ok = false;
        break;
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (aligned 24-core + unaligned coherent + fill_zero exact)\n",
                  "5f. Pure-VLIW row_scatter");
    }
  }

  // 5g. Pure-VLIW gather_dim1 & scatter_dim1 (FP32 & BF16, i64 & fill_scalar)
  {
    constexpr uint32_t rows = 13u, src_cols = 41u, out_cols = 5u;
    std::vector<float> hsrc(rows * src_cols);
    for (size_t i = 0; i < hsrc.size(); ++i) hsrc[i] = det_val(60000 + i, 5.0f);
    std::vector<int64_t> hidx(rows * out_cols);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < out_cols; ++c) {
        hidx[r * out_cols + c] = (c == 4u && (r & 1u)) ? -1 : static_cast<int64_t>((r * 7u + c * 11u) % src_cols);
      }
    }
    auto d_src = dev.alloc_hbm(hsrc.size() * 4u);
    auto d_idx = dev.alloc_hbm(hidx.size() * 8u);
    auto d_out = dev.alloc_hbm(rows * out_cols * 4u);
    auto d_dst = dev.alloc_hbm(hsrc.size() * 4u);
    dev.copy_h2d(d_src.addr(), hsrc.data(), hsrc.size() * 4u);
    dev.copy_h2d(d_idx.addr(), hidx.data(), hidx.size() * 8u);
    dev.memset_u32(d_dst.addr(), 0u, d_dst.size);

    gather_dim1(stream, cache, d_src.addr(), d_idx.addr(), d_out.addr(),
                rows, src_cols, out_cols, DType::FP32, /*i64=*/true);
    scatter_dim1(stream, cache, d_out.addr(), d_idx.addr(), d_dst.addr(),
                 rows, out_cols, src_cols, DType::FP32, /*i64=*/true, /*fill_scalar=*/false);
    stream.sync();

    std::vector<float> got_g(rows * out_cols), got_s(rows * src_cols);
    dev.copy_d2h(got_g.data(), d_out.addr(), got_g.size() * 4u);
    dev.copy_d2h(got_s.data(), d_dst.addr(), got_s.size() * 4u);
    bool ok = true;
    std::vector<float> ref_s(rows * src_cols, 0.0f);
    for (uint32_t r = 0; r < rows && ok; ++r) {
      for (uint32_t c = 0; c < out_cols; ++c) {
        const int64_t id = hidx[r * out_cols + c];
        const float exp_g = (id >= 0 && id < src_cols) ? hsrc[r * src_cols + id] : 0.0f;
        if (got_g[r * out_cols + c] != exp_g) {
          fail_msg("5g. gather_dim1/scatter_dim1", "gather_dim1 mismatch");
          ok = false;
          break;
        }
        if (id >= 0 && id < src_cols) ref_s[r * src_cols + id] = exp_g;
      }
    }
    if (ok && got_s != ref_s) {
      fail_msg("5g. gather_dim1/scatter_dim1", "scatter_dim1 mismatch");
      ok = false;
    }
    if (ok) {
      std::printf("  [PASS] %-44s (FP32 i64 gather_dim1 + scatter_dim1 bit-exact)\n",
                  "5g. Pure-VLIW gather/scatter_dim1");
    }
  }

  // 5h. Pure-VLIW cumsum_last_dim (INT32 inclusive/exclusive + in-place, BF16 inclusive)
  {
    constexpr uint32_t rows = 7u, cols = 37u;
    std::vector<int32_t> hin(rows * cols);
    for (size_t i = 0; i < hin.size(); ++i) hin[i] = static_cast<int32_t>((i * 13u) % 29u) - 10;
    auto d_buf = dev.alloc_hbm(hin.size() * 4u);
    auto d_excl = dev.alloc_hbm(hin.size() * 4u);
    dev.copy_h2d(d_buf.addr(), hin.data(), hin.size() * 4u);

    cumsum_last_dim(stream, cache, d_buf.addr(), d_excl.addr(), rows, cols, DType::INT32, true);
    cumsum_last_dim(stream, cache, d_buf.addr(), d_buf.addr(), rows, cols, DType::INT32, false);
    stream.sync();

    std::vector<int32_t> got_incl(hin.size()), got_excl(hin.size());
    dev.copy_d2h(got_incl.data(), d_buf.addr(), got_incl.size() * 4u);
    dev.copy_d2h(got_excl.data(), d_excl.addr(), got_excl.size() * 4u);
    bool ok = true;
    for (uint32_t r = 0; r < rows && ok; ++r) {
      int32_t acc = 0;
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t idx = r * cols + c;
        if (got_excl[idx] != acc) {
          char buf[128];
          std::snprintf(buf, sizeof(buf), "excl mismatch r=%u c=%u got=%d exp=%d (in=%d)",
                        r, c, got_excl[idx], acc, hin[idx]);
          ok = false; fail_msg("5h. cumsum_last_dim", buf); break;
        }
        acc += hin[idx];
        if (got_incl[idx] != acc) {
          char buf[128];
          std::snprintf(buf, sizeof(buf), "incl in-place mismatch r=%u c=%u got=%d exp=%d",
                        r, c, got_incl[idx], acc);
          ok = false; fail_msg("5h. cumsum_last_dim", buf); break;
        }
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (INT32 incl in-place & excl bit-exact)\n",
                  "5h. Pure-VLIW cumsum_last_dim");
    }
  }

  // 5i. Pure-VLIW row_topk (FP32 & BF16, largest & smallest, ties, +/-inf, non-128 tail)
  {
    auto sram = dev.sram_arena();
    constexpr uint32_t rows = 9u, cols = 300u, k = 17u;
    std::vector<float> hx(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        hx[r * cols + c] = det_val(70000 + r * 500 + c, 10.0f);
      }
      // Inject exact ties and +/-inf
      hx[r * cols + 11] = 25.0f;
      hx[r * cols + 137] = 25.0f;
      hx[r * cols + 299] = 25.0f;
      hx[r * cols + 5] = -std::numeric_limits<float>::infinity();
      hx[r * cols + 200] = -std::numeric_limits<float>::infinity();
      if (r == 0u) hx[r * cols + 77] = std::numeric_limits<float>::infinity();
    }
    auto d_x = dev.alloc_hbm(hx.size() * 4u);
    auto d_val = dev.alloc_hbm(rows * k * 4u);
    auto d_idx = dev.alloc_hbm(rows * k * 4u);
    dev.copy_h2d(d_x.addr(), hx.data(), hx.size() * 4u);

    bool ok = true;
    for (bool largest : {true, false}) {
      row_topk(stream, cache, sram, d_x.addr(), d_val.addr(), d_idx.addr(),
               rows, cols, k, DType::FP32, largest);
      stream.sync();
      std::vector<float> gv(rows * k);
      std::vector<int32_t> gi(rows * k);
      dev.copy_d2h(gv.data(), d_val.addr(), gv.size() * 4u);
      dev.copy_d2h(gi.data(), d_idx.addr(), gi.size() * 4u);

      for (uint32_t r = 0; r < rows && ok; ++r) {
        std::vector<std::pair<float, int32_t>> ref(cols);
        for (uint32_t c = 0; c < cols; ++c) ref[c] = {hx[r * cols + c], static_cast<int32_t>(c)};
        std::stable_sort(ref.begin(), ref.end(), [largest](const auto& a, const auto& b) {
          if (a.first != b.first) return largest ? (a.first > b.first) : (a.first < b.first);
          return a.second < b.second;
        });
        for (uint32_t j = 0; j < k; ++j) {
          if (gv[r * k + j] != ref[j].first || gi[r * k + j] != ref[j].second) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "largest=%d r=%u j=%u got=(%g,%d) exp=(%g,%d)",
                          largest ? 1 : 0, r, j, gv[r * k + j], gi[r * k + j],
                          ref[j].first, ref[j].second);
            fail_msg("5i. Pure-VLIW row_topk FP32", buf);
            ok = false;
            break;
          }
        }
      }
    }

    // Also test BF16 topk (k=8, MoE router & logprobs shape)
    if (ok) {
      std::vector<float> qx;
      auto hx_bf = to_bf16_vec(hx, &qx);
      auto d_xbf = dev.alloc_hbm(hx_bf.size() * 2u);
      auto d_vbf = dev.alloc_hbm(rows * 8u * 2u);
      auto d_ibf = dev.alloc_hbm(rows * 8u * 4u);
      dev.copy_h2d(d_xbf.addr(), hx_bf.data(), hx_bf.size() * 2u);
      row_topk(stream, cache, sram, d_xbf.addr(), d_vbf.addr(), d_ibf.addr(),
               rows, cols, 8u, DType::BF16, /*largest=*/true);
      stream.sync();
      std::vector<uint16_t> gv_bf(rows * 8u);
      std::vector<int32_t> gi_bf(rows * 8u);
      dev.copy_d2h(gv_bf.data(), d_vbf.addr(), gv_bf.size() * 2u);
      dev.copy_d2h(gi_bf.data(), d_ibf.addr(), gi_bf.size() * 4u);
      for (uint32_t r = 0; r < rows && ok; ++r) {
        std::vector<std::pair<float, int32_t>> ref(cols);
        for (uint32_t c = 0; c < cols; ++c) ref[c] = {qx[r * cols + c], static_cast<int32_t>(c)};
        std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first > b.first;
          return a.second < b.second;
        });
        for (uint32_t j = 0; j < 8u; ++j) {
          if (gv_bf[r * 8u + j] != f32_to_bf16(ref[j].first) || gi_bf[r * 8u + j] != ref[j].second) {
            fail_msg("5i. Pure-VLIW row_topk BF16", "BF16 topk mismatch");
            ok = false;
            break;
          }
        }
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (FP32 max/min k=17 + BF16 k=8, ties & +/-inf exact)\n",
                  "5i. Pure-VLIW row_topk");
    }
  }
}

// =============================================================================
// Section 6: D2.1 Storage/Compute-Orthogonal Low-Bit KV SRAM Loader (FP8_143 & MXFP4)
// =============================================================================
void run_section6_lowbit_kv_sram_loader(Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n[Section 6] D2.1 Storage/Compute-Orthogonal Low-Bit KV SRAM Loader\n");
  auto sram = dev.sram_arena();

  auto rel_l2_and_cos = [](const std::vector<float>& ref, const std::vector<float>& got,
                           double& out_rel_l2, double& out_cos, double& out_max_abs) {
    double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double a = static_cast<double>(ref[i]);
      const double b = static_cast<double>(got[i]);
      const double d = std::abs(a - b);
      diff2 += d * d;
      ref2 += a * a;
      got2 += b * b;
      dot += a * b;
      if (d > max_abs) max_abs = d;
    }
    out_rel_l2 = (ref2 > 0.0) ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    out_cos = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    out_max_abs = max_abs;
  };

  auto cpu_e2m1_decode = [](uint8_t nib) -> float {
    static constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kTab[nib & 7u];
    return (nib & 8u) ? -v : v;
  };
  auto cpu_fp8_143_decode = [](uint8_t byte) -> float {
    const float sign = (byte & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (byte >> 3u) & 0xFu;
    const uint32_t mant = byte & 0x7u;
    if (exp == 0u) return sign * std::ldexp(static_cast<float>(mant), -9);
    if (exp == 15u) return (mant == 0u) ? (sign * INFINITY) : NAN;
    return sign * std::ldexp(static_cast<float>(8u + mant), static_cast<int>(exp) - 10);
  };
  auto cpu_ue8m0_decode = [](uint8_t u) -> float {
    if (u == 255u) return NAN;
    return std::ldexp(1.0f, static_cast<int>(u) - 127);
  };

  // 6a. kv_store_rows cacheline-contention + extreme dynamic-range round-trip (D=64, 128, 512)
  for (KvFormat fmt : {KvFormat::FP8_143, KvFormat::MXFP4}) {
    const char* fname = (fmt == KvFormat::FP8_143) ? "FP8_143" : "MXFP4";
    bool ok = true;
    for (uint32_t D : {64u, 128u, 512u}) {
      const uint32_t T = 256u;
      const uint32_t max_slots = 320u;
      std::vector<float> h_src_f(T * D);
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
          // Mix normal range + RoPE-style 8x channel spikes on last 64 dims
          const float amp = (d >= D - 64u) ? 4.0f : 0.6f;
          h_src_f[t * D + d] = det_val(70000u + t * D + d, amp);
        }
      }
      // Inject edge cases into row 0 (zeros, min normal BF16 2^-126, large 1e20, max BF16 ~3.3895e38)
      for (uint32_t d = 0; d < 32u; ++d) h_src_f[d] = 0.0f;
      if (D >= 64u) {
        for (uint32_t d = 32u; d < 64u; ++d) {
          h_src_f[d] = (d & 1u) ? -std::ldexp(1.0f, -126) : std::ldexp(1.0f, -126);
        }
      }
      if (D >= 128u) {
        for (uint32_t d = 64u; d < 96u; ++d) h_src_f[d] = (d & 1u) ? -1.0e20f : 1.0e20f;
        // Max finite representable in both FP8_143 (<=3.19e38) and MXFP4 (<=2.55e38) without Inf overflow
        for (uint32_t d = 96u; d < 128u; ++d) h_src_f[d] = (d & 1u) ? -1.5e38f : 1.5e38f;
      }

      std::vector<float> q_src;
      auto h_src_bf = to_bf16_vec(h_src_f, &q_src);
      // Heavy adjacent-cacheline scatter permutation + negative & OOB skipped slots
      std::vector<int32_t> h_slots(T);
      std::vector<int32_t> slot_owner(max_slots, -1);
      for (uint32_t t = 0; t < T; ++t) {
        if (t == 7u) {
          h_slots[t] = -1;
        } else if (t == 13u) {
          h_slots[t] = static_cast<int32_t>(max_slots + 5u);
        } else {
          // Pseudo-random bijection mod 256 shifted by 17 so adjacent tokens share 256B CLs!
          const uint32_t s = ((t * 73u + 17u) % 256u) + 8u;
          h_slots[t] = static_cast<int32_t>(s);
          slot_owner[s] = static_cast<int32_t>(t);
        }
      }

      const size_t data_row_b = static_cast<size_t>(kv_format_data_row_bytes(fmt, D));
      const size_t sc_row_b = static_cast<size_t>(kv_format_scale_row_bytes(fmt, D));
      auto d_src = dev.alloc_hbm(h_src_bf.size() * 2u);
      auto d_slots = dev.alloc_hbm(h_slots.size() * 4u);
      auto d_data = dev.alloc_hbm(max_slots * data_row_b);
      auto d_scale = dev.alloc_hbm(max_slots * sc_row_b);
      std::vector<uint8_t> init_data(max_slots * data_row_b, 0x5Au);
      std::vector<uint8_t> init_sc(max_slots * sc_row_b, 0xA5u);
      dev.copy_h2d(d_src.addr(), h_src_bf.data(), h_src_bf.size() * 2u);
      dev.copy_h2d(d_slots.addr(), h_slots.data(), h_slots.size() * 4u);
      dev.copy_h2d(d_data.addr(), init_data.data(), init_data.size());
      dev.copy_h2d(d_scale.addr(), init_sc.data(), init_sc.size());

      kv_store_rows(stream, cache, d_src.addr(), d_slots.addr(), d_data.addr(), d_scale.addr(),
                    T, D, max_slots, fmt);
      stream.sync();

      std::vector<uint8_t> got_data(init_data.size());
      std::vector<uint8_t> got_sc(init_sc.size());
      dev.copy_d2h(got_data.data(), d_data.addr(), got_data.size());
      dev.copy_d2h(got_sc.data(), d_scale.addr(), got_sc.size());

      double max_rel = 0.0;
      for (uint32_t s = 0; s < max_slots && ok; ++s) {
        if (slot_owner[s] < 0) {
          // Untouched sentinel rows must remain completely intact (0 cross-core clobber)
          for (size_t i = 0; i < data_row_b; ++i) {
            if (got_data[s * data_row_b + i] != 0x5Au) { ok = false; break; }
          }
          for (size_t i = 0; i < sc_row_b; ++i) {
            if (got_sc[s * sc_row_b + i] != 0xA5u) { ok = false; break; }
          }
          continue;
        }
        const uint32_t t = static_cast<uint32_t>(slot_owner[s]);
        std::vector<float> ref_row(D), dec_row(D);
        for (uint32_t d = 0; d < D; ++d) {
          ref_row[d] = q_src[t * D + d];
          const float sc = cpu_ue8m0_decode(got_sc[s * sc_row_b + (d / 32u)]);
          if (fmt == KvFormat::FP8_143) {
            dec_row[d] = cpu_fp8_143_decode(got_data[s * data_row_b + d]) * sc;
          } else {
            const uint8_t pk = got_data[s * data_row_b + (d >> 1u)];
            const uint8_t nib = (d & 1u) ? (pk >> 4u) : (pk & 0xFu);
            dec_row[d] = cpu_e2m1_decode(nib) * sc;
          }
          if (!std::isfinite(dec_row[d])) { ok = false; break; }
        }
        if (t == 0u) {
          // Verify extreme values decoded cleanly (exact zero, exact min-normal, finite max-BF16!)
          for (uint32_t d = 0; d < 32u; ++d) {
            if (dec_row[d] != 0.0f) ok = false;
          }
          if (D >= 64u) {
            for (uint32_t d = 32u; d < 64u; ++d) {
              if (std::abs(dec_row[d] - ref_row[d]) > 0.0f) ok = false;
            }
          }
          if (D >= 128u) {
            for (uint32_t d = 96u; d < 128u; ++d) {
              const float rel = std::abs(dec_row[d] - ref_row[d]) / std::abs(ref_row[d]);
              if (rel > (fmt == KvFormat::FP8_143 ? 0.08f : 0.35f)) ok = false;
            }
          }
        } else {
          double rl2 = 0.0, cosv = 0.0, ma = 0.0;
          rel_l2_and_cos(ref_row, dec_row, rl2, cosv, ma);
          if (rl2 > max_rel) max_rel = rl2;
        }
      }
      const double tol = (fmt == KvFormat::FP8_143) ? 0.05 : 0.25;
      if (!ok || max_rel > tol) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "fmt=%s D=%u ok=%d max_rel_l2=%.4f (tol=%.2f)",
                      fname, D, ok ? 1 : 0, max_rel, tol);
        fail_msg("6a. kv_store_rows", buf);
        ok = false;
        break;
      }
    }
    if (ok) {
      std::printf("  [PASS] %-44s (D=64/128/512, 256-slot CL contention + extremes)\n",
                  fmt == KvFormat::FP8_143 ? "6a. kv_store_rows FP8_143+UE8M0"
                                           : "6a. kv_store_rows MXFP4+UE8M0");
    }
  }

  // 6b. kv_store_inplace + paged_attention_dynamic_sram (HND, Eager + GraphExec, BF16 vs FP8 vs MXFP4)
  {
    const uint32_t B = 4u, Hq = 8u, Hkv = 2u, D = 128u, ps = 16u;
    const uint32_t kv_bucket = 256u, max_blocks = kv_bucket / ps, max_pages = 80u;
    const uint32_t max_slots = max_pages * ps;
    const std::vector<int32_t> h_seq_lens = {19, 64, 127, 211};
    std::vector<int32_t> h_bt(B * max_blocks, 0);
    std::vector<int32_t> write_slots;
    std::vector<float> k_src_f, v_src_f;
    uint32_t next_p = 3u;
    for (uint32_t b = 0; b < B; ++b) {
      const uint32_t nblk = (static_cast<uint32_t>(h_seq_lens[b]) + ps - 1u) / ps;
      for (uint32_t bi = 0; bi < nblk; ++bi) {
        const int32_t pp = static_cast<int32_t>((next_p * 7u + 1u) % max_pages);
        ++next_p;
        h_bt[b * max_blocks + bi] = pp;
      }
      for (int32_t pos = 0; pos < h_seq_lens[b]; ++pos) {
        const int32_t pp = h_bt[b * max_blocks + static_cast<uint32_t>(pos) / ps];
        write_slots.push_back(pp * static_cast<int32_t>(ps) + (pos % static_cast<int32_t>(ps)));
      }
    }
    const uint32_t T_kv = static_cast<uint32_t>(write_slots.size());
    k_src_f.resize(T_kv * Hkv * D);
    v_src_f.resize(T_kv * Hkv * D);
    for (size_t i = 0; i < k_src_f.size(); ++i) {
      k_src_f[i] = det_val(80000u + i, 0.7f);
      v_src_f[i] = det_val(90000u + i, 0.7f);
    }
    std::vector<float> q_f(B * Hq * D);
    for (size_t i = 0; i < q_f.size(); ++i) q_f[i] = det_val(95000u + i, 0.5f);

    auto hk_bf = to_bf16_vec(k_src_f);
    auto hv_bf = to_bf16_vec(v_src_f);
    auto hq_bf = to_bf16_vec(q_f);
    auto d_q = dev.alloc_hbm(hq_bf.size() * 2u);
    auto d_ksrc = dev.alloc_hbm(hk_bf.size() * 2u);
    auto d_vsrc = dev.alloc_hbm(hv_bf.size() * 2u);
    auto d_slots = dev.alloc_hbm(write_slots.size() * 4u);
    auto d_bt = dev.alloc_hbm(h_bt.size() * 4u);
    auto d_sl = dev.alloc_hbm(h_seq_lens.size() * 4u);
    dev.copy_h2d(d_q.addr(), hq_bf.data(), hq_bf.size() * 2u);
    dev.copy_h2d(d_ksrc.addr(), hk_bf.data(), hk_bf.size() * 2u);
    dev.copy_h2d(d_vsrc.addr(), hv_bf.data(), hv_bf.size() * 2u);
    dev.copy_h2d(d_slots.addr(), write_slots.data(), write_slots.size() * 4u);
    dev.copy_h2d(d_bt.addr(), h_bt.data(), h_bt.size() * 4u);
    dev.copy_h2d(d_sl.addr(), h_seq_lens.data(), h_seq_lens.size() * 4u);

    AttentionConfig acfg{};
    acfg.q_len = 1u;
    acfg.kv_len = kv_bucket;
    acfg.num_q_heads = Hq;
    acfg.num_kv_heads = Hkv;
    acfg.head_dim = D;
    acfg.causal = true;
    acfg.dynamic_kv_len = true;
    acfg.q_layout = KvLayout::NHD;
    acfg.kv_layout = KvLayout::HND;
    acfg.out_layout = KvLayout::NHD;
    acfg.scale = 1.0f / std::sqrt(static_cast<float>(D));
    const auto plan = AttentionPlan::plan(acfg, sram.remaining());

    std::vector<float> ref_out;
    for (KvFormat fmt : {KvFormat::BF16, KvFormat::FP8_143, KvFormat::MXFP4}) {
      const size_t total_rows = static_cast<size_t>(max_slots) * Hkv;
      const size_t data_bytes = total_rows * kv_format_data_row_bytes(fmt, D);
      const size_t sc_bytes = (fmt == KvFormat::BF16) ? 256u : (total_rows * kv_format_scale_row_bytes(fmt, D));
      auto d_kc = dev.alloc_hbm(data_bytes);
      auto d_vc = dev.alloc_hbm(data_bytes);
      auto d_ks = dev.alloc_hbm(sc_bytes);
      auto d_vs = dev.alloc_hbm(sc_bytes);
      auto d_out = dev.alloc_hbm(hq_bf.size() * 2u);
      auto d_out_g = dev.alloc_hbm(hq_bf.size() * 2u);

      const AddrRef ks_ref = (fmt == KvFormat::BF16) ? AddrRef{} : AddrRef(d_ks.addr());
      const AddrRef vs_ref = (fmt == KvFormat::BF16) ? AddrRef{} : AddrRef(d_vs.addr());

      kv_store_inplace(stream, cache, d_ksrc.addr(), d_vsrc.addr(), d_slots.addr(),
                       d_kc.addr(), d_vc.addr(), T_kv, Hkv, D, max_slots,
                       KvLayout::HND, ps, /*logical_slots=*/true, 0u, 0u, fmt, ks_ref, vs_ref);
      paged_attention_dynamic_sram(stream, cache, sram, plan, B, d_q.addr(),
                                   d_kc.addr(), d_vc.addr(), d_bt.addr(), max_blocks,
                                   d_sl.addr(), ps, max_pages, d_out.addr(),
                                   /*derive_q_start=*/true, fmt, ks_ref, vs_ref);
      stream.sync();

      // Also verify GraphExec capture & replay matches Eager bit-for-bit!
      stream.begin_capture();
      paged_attention_dynamic_sram(stream, cache, sram, plan, B, d_q.addr(),
                                   d_kc.addr(), d_vc.addr(), d_bt.addr(), max_blocks,
                                   d_sl.addr(), ps, max_pages, d_out_g.addr(),
                                   /*derive_q_start=*/true, fmt, ks_ref, vs_ref);
      auto ge = stream.end_capture();
      stream.launch(ge);
      stream.sync();

      std::vector<uint16_t> got_e(hq_bf.size()), got_g(hq_bf.size());
      dev.copy_d2h(got_e.data(), d_out.addr(), got_e.size() * 2u);
      dev.copy_d2h(got_g.data(), d_out_g.addr(), got_g.size() * 2u);
      if (got_e != got_g) {
        fail_msg("6b. paged_attention_dynamic_sram", "GraphExec != Eager");
        continue;
      }
      auto got_f = from_bf16_vec(got_e);
      if (fmt == KvFormat::BF16) {
        ref_out = std::move(got_f);
      } else {
        double rl2 = 0.0, cosv = 0.0, ma = 0.0;
        rel_l2_and_cos(ref_out, got_f, rl2, cosv, ma);
        const double max_rl2 = (fmt == KvFormat::FP8_143) ? 0.03 : 0.16;
        const double min_cos = (fmt == KvFormat::FP8_143) ? 0.999 : 0.985;
        if (rl2 <= max_rl2 && cosv >= min_cos) {
          std::printf("  [PASS] %-44s (rel_l2=%.4f, cos=%.6f, max_abs=%.4f, Graph==Eager)\n",
                      fmt == KvFormat::FP8_143 ? "6b. PagedAttnDynamic FP8_143 (HND)"
                                               : "6b. PagedAttnDynamic MXFP4 (HND)",
                      rl2, cosv, ma);
        } else {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "rel_l2=%.4f cos=%.6f max_abs=%.4f", rl2, cosv, ma);
          fail_msg(fmt == KvFormat::FP8_143 ? "6b. PagedAttnDynamic FP8_143" : "6b. PagedAttnDynamic MXFP4", buf);
        }
      }
    }
  }

  // 6c. sparse_kv_attention_sram + sliding_window_attention_sram (D=512, BF16 vs FP8 vs MXFP4)
  {
    const uint32_t T = 32u, Hq = 16u, D = 512u, nslots = 1024u, k_a = 128u, k_b = 512u;
    std::vector<float> q_f(T * Hq * D), kv_f(nslots * D), sink_f(Hq);
    for (size_t i = 0; i < q_f.size(); ++i) q_f[i] = det_val(101000u + i, 0.4f);
    for (size_t i = 0; i < kv_f.size(); ++i) kv_f[i] = det_val(201000u + i, 0.5f);
    for (uint32_t h = 0; h < Hq; ++h) sink_f[h] = -0.5f + 0.1f * static_cast<float>(h);
    std::vector<int32_t> slots_all(nslots);
    std::iota(slots_all.begin(), slots_all.end(), 0);
    std::vector<int32_t> idx_a(T * k_a), idx_b(T * k_b), len_a(T), len_b(T);
    for (uint32_t t = 0; t < T; ++t) {
      len_a[t] = static_cast<int32_t>(32u + (t * 3u) % k_a);
      len_b[t] = static_cast<int32_t>(64u + (t * 17u) % k_b);
      for (uint32_t j = 0; j < k_a; ++j) idx_a[t * k_a + j] = static_cast<int32_t>((t * 13u + j * 5u) % nslots);
      for (uint32_t j = 0; j < k_b; ++j) idx_b[t * k_b + j] = static_cast<int32_t>((t * 29u + j * 3u) % nslots);
    }

    auto hq_bf = to_bf16_vec(q_f);
    auto hkv_bf = to_bf16_vec(kv_f);
    auto d_q = dev.alloc_hbm(hq_bf.size() * 2u);
    auto d_kvsrc = dev.alloc_hbm(hkv_bf.size() * 2u);
    auto d_slots_all = dev.alloc_hbm(slots_all.size() * 4u);
    auto d_ia = dev.alloc_hbm(idx_a.size() * 4u);
    auto d_ib = dev.alloc_hbm(idx_b.size() * 4u);
    auto d_la = dev.alloc_hbm(len_a.size() * 4u);
    auto d_lb = dev.alloc_hbm(len_b.size() * 4u);
    auto d_sink = dev.alloc_hbm(sink_f.size() * 4u);
    dev.copy_h2d(d_q.addr(), hq_bf.data(), hq_bf.size() * 2u);
    dev.copy_h2d(d_kvsrc.addr(), hkv_bf.data(), hkv_bf.size() * 2u);
    dev.copy_h2d(d_slots_all.addr(), slots_all.data(), slots_all.size() * 4u);
    dev.copy_h2d(d_ia.addr(), idx_a.data(), idx_a.size() * 4u);
    dev.copy_h2d(d_ib.addr(), idx_b.data(), idx_b.size() * 4u);
    dev.copy_h2d(d_la.addr(), len_a.data(), len_a.size() * 4u);
    dev.copy_h2d(d_lb.addr(), len_b.data(), len_b.size() * 4u);
    dev.copy_h2d(d_sink.addr(), sink_f.data(), sink_f.size() * 4u);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const uint32_t cu_q[2] = {0u, T};
    const uint32_t cu_kv[2] = {0u, 256u};
    std::vector<float> ref_sp, ref_swa;
    double us_sp[3] = {0, 0, 0};

    for (int fi = 0; fi < 3; ++fi) {
      const KvFormat fmt = static_cast<KvFormat>(fi);
      const size_t data_bytes = nslots * kv_format_data_row_bytes(fmt, D);
      const size_t sc_bytes = (fmt == KvFormat::BF16) ? 256u : (nslots * kv_format_scale_row_bytes(fmt, D));
      auto d_kc = dev.alloc_hbm(data_bytes);
      auto d_ks = dev.alloc_hbm(sc_bytes);
      auto d_out_sp = dev.alloc_hbm(hq_bf.size() * 2u);
      auto d_lse_sp = dev.alloc_hbm(T * Hq * 4u);
      auto d_out_swa = dev.alloc_hbm(hq_bf.size() * 2u);
      auto d_lse_swa = dev.alloc_hbm(T * Hq * 4u);
      const AddrRef ks_ref = (fmt == KvFormat::BF16) ? AddrRef{} : AddrRef(d_ks.addr());

      kv_store_rows(stream, cache, d_kvsrc.addr(), d_slots_all.addr(),
                    d_kc.addr(), ks_ref, nslots, D, nslots, fmt);
      sparse_kv_attention_sram(stream, cache, sram, d_q.addr(),
                               d_kc.addr(), d_ia.addr(), d_la.addr(),
                               d_kc.addr(), d_ib.addr(), d_lb.addr(),
                               d_sink.addr(), d_out_sp.addr(),
                               T, Hq, D, nslots, k_a, nslots, k_b, scale, d_lse_sp.addr(),
                               fmt, ks_ref, ks_ref);
      sliding_window_attention_sram(stream, cache, sram, d_q.addr(), d_kc.addr(), AddrRef{},
                                    cu_q, cu_kv, 1u, d_sink.addr(), d_out_swa.addr(), d_lse_swa.addr(),
                                    T, Hq, D, nslots, 256u, 128u, scale, fmt, ks_ref);
      stream.sync();

      // Quick GraphExec timing for sparse_kv_attention_sram (100 replays)
      stream.begin_capture();
      sparse_kv_attention_sram(stream, cache, sram, d_q.addr(),
                               d_kc.addr(), d_ia.addr(), d_la.addr(),
                               d_kc.addr(), d_ib.addr(), d_lb.addr(),
                               d_sink.addr(), d_out_sp.addr(),
                               T, Hq, D, nslots, k_a, nslots, k_b, scale, AddrRef{},
                               fmt, ks_ref, ks_ref);
      auto ge = stream.end_capture();
      for (int w = 0; w < 5; ++w) stream.launch(ge);
      stream.sync();
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < 50; ++it) stream.launch(ge);
      stream.sync();
      const auto t1 = std::chrono::steady_clock::now();
      us_sp[fi] = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;

      std::vector<uint16_t> g_sp(hq_bf.size()), g_swa(hq_bf.size());
      dev.copy_d2h(g_sp.data(), d_out_sp.addr(), g_sp.size() * 2u);
      dev.copy_d2h(g_swa.data(), d_out_swa.addr(), g_swa.size() * 2u);
      auto f_sp = from_bf16_vec(g_sp);
      auto f_swa = from_bf16_vec(g_swa);
      if (fmt == KvFormat::BF16) {
        ref_sp = std::move(f_sp);
        ref_swa = std::move(f_swa);
      } else {
        double rl2_sp = 0, cos_sp = 0, ma_sp = 0, rl2_sw = 0, cos_sw = 0, ma_sw = 0;
        rel_l2_and_cos(ref_sp, f_sp, rl2_sp, cos_sp, ma_sp);
        rel_l2_and_cos(ref_swa, f_swa, rl2_sw, cos_sw, ma_sw);
        const double max_rl2 = (fmt == KvFormat::FP8_143) ? 0.03 : 0.16;
        const double min_cos = (fmt == KvFormat::FP8_143) ? 0.999 : 0.985;
        if (rl2_sp <= max_rl2 && cos_sp >= min_cos && rl2_sw <= max_rl2 && cos_sw >= min_cos) {
          std::printf("  [PASS] %-44s (Sp rel=%.4f cos=%.5f | SWA rel=%.4f cos=%.5f | %.1f vs %.1f us)\n",
                      fmt == KvFormat::FP8_143 ? "6c. Sparse+SWA Attn D=512 FP8_143"
                                               : "6c. Sparse+SWA Attn D=512 MXFP4",
                      rl2_sp, cos_sp, rl2_sw, cos_sw, us_sp[fi], us_sp[0]);
        } else {
          char buf[192];
          std::snprintf(buf, sizeof(buf), "sp(rel=%.4f cos=%.5f) swa(rel=%.4f cos=%.5f)",
                        rl2_sp, cos_sp, rl2_sw, cos_sw);
          fail_msg(fmt == KvFormat::FP8_143 ? "6c. Sparse+SWA FP8_143" : "6c. Sparse+SWA MXFP4", buf);
        }
      }
    }
  }

  // 6d. paged_weighted_score_topk with FP8_143 & MXFP4 K-pool (dynamic row_lens + block_max)
  {
    const uint32_t B = 4u, H = 32u, D = 128u, max_cols = 4096u, K = 64u, blk = 8u;
    const uint32_t n_pool = 4096u, max_blocks = max_cols / blk;
    std::vector<float> q_f(B * H * D), w_f(B * H), k_f(n_pool * D);
    for (size_t i = 0; i < q_f.size(); ++i) q_f[i] = det_val(301000u + i, 0.5f);
    for (size_t i = 0; i < w_f.size(); ++i) w_f[i] = 0.2f + std::abs(det_val(311000u + i, 0.4f));
    for (size_t i = 0; i < k_f.size(); ++i) k_f[i] = det_val(321000u + i, 0.5f);
    // Plant 16 strong signal keys per batch so Top-K recall is clear and deterministic
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t col = 10u + j * 13u + b * 256u;
        for (uint32_t d = 0; d < D; ++d) {
          k_f[col * D + d] = q_f[(b * H + 0u) * D + d] * 3.0f;
        }
      }
    }
    std::vector<int32_t> slots_all(n_pool);
    std::iota(slots_all.begin(), slots_all.end(), 0);
    std::vector<int32_t> slot_table(B * max_cols);
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t c = 0; c < max_cols; ++c) {
        slot_table[b * max_cols + c] = static_cast<int32_t>((c + b * 256u) % n_pool);
      }
    }
    const std::vector<int32_t> row_lens = {32, 512, 2048, 4096};

    auto hq_bf = to_bf16_vec(q_f);
    auto hw_bf = to_bf16_vec(w_f);
    auto hk_bf = to_bf16_vec(k_f);
    auto d_q = dev.alloc_hbm(hq_bf.size() * 2u);
    auto d_w = dev.alloc_hbm(hw_bf.size() * 2u);
    auto d_ksrc = dev.alloc_hbm(hk_bf.size() * 2u);
    auto d_slots_all = dev.alloc_hbm(slots_all.size() * 4u);
    auto d_st = dev.alloc_hbm(slot_table.size() * 4u);
    auto d_rl = dev.alloc_hbm(row_lens.size() * 4u);
    dev.copy_h2d(d_q.addr(), hq_bf.data(), hq_bf.size() * 2u);
    dev.copy_h2d(d_w.addr(), hw_bf.data(), hw_bf.size() * 2u);
    dev.copy_h2d(d_ksrc.addr(), hk_bf.data(), hk_bf.size() * 2u);
    dev.copy_h2d(d_slots_all.addr(), slots_all.data(), slots_all.size() * 4u);
    dev.copy_h2d(d_st.addr(), slot_table.data(), slot_table.size() * 4u);
    dev.copy_h2d(d_rl.addr(), row_lens.data(), row_lens.size() * 4u);

    std::vector<int32_t> ref_idx;
    std::vector<float> ref_bm;
    for (KvFormat fmt : {KvFormat::BF16, KvFormat::FP8_143, KvFormat::MXFP4}) {
      const size_t data_bytes = n_pool * kv_format_data_row_bytes(fmt, D);
      const size_t sc_bytes = (fmt == KvFormat::BF16) ? 256u : (n_pool * kv_format_scale_row_bytes(fmt, D));
      auto d_kp = dev.alloc_hbm(data_bytes);
      auto d_ks = dev.alloc_hbm(sc_bytes);
      auto d_oi = dev.alloc_hbm(B * K * 4u);
      auto d_bm = dev.alloc_hbm(B * max_blocks * 4u);
      const AddrRef ks_ref = (fmt == KvFormat::BF16) ? AddrRef{} : AddrRef(d_ks.addr());

      kv_store_rows(stream, cache, d_ksrc.addr(), d_slots_all.addr(),
                    d_kp.addr(), ks_ref, n_pool, D, n_pool, fmt);
      paged_weighted_score_topk(stream, cache, sram, d_q.addr(), d_w.addr(), d_kp.addr(),
                                d_st.addr(), AddrRef{}, d_rl.addr(),
                                AddrRef{}, d_oi.addr(), d_bm.addr(),
                                B, H, D, n_pool, max_cols, K, DType::BF16,
                                B, max_cols, 1u, 0u, blk, fmt, ks_ref);
      stream.sync();

      std::vector<int32_t> got_i(B * K);
      std::vector<float> got_bm(B * max_blocks);
      dev.copy_d2h(got_i.data(), d_oi.addr(), got_i.size() * 4u);
      dev.copy_d2h(got_bm.data(), d_bm.addr(), got_bm.size() * 4u);
      if (fmt == KvFormat::BF16) {
        ref_idx = std::move(got_i);
        ref_bm = std::move(got_bm);
      } else {
        // Row 0 has row_len=32 <= K=64 -> must match exact [0..31, -1..-1]
        bool row0_ok = true;
        for (uint32_t j = 0; j < K; ++j) {
          const int32_t exp = (j < 32u) ? static_cast<int32_t>(j) : -1;
          if (got_i[j] != exp) row0_ok = false;
        }
        // Check Top-K overlap on rows 1..3 + block_max cosine similarity
        uint32_t hits = 0u, total = 0u;
        std::vector<float> bm_ref_v, bm_got_v;
        for (uint32_t b = 1u; b < B; ++b) {
          for (uint32_t j = 0; j < K; ++j) {
            const int32_t v = got_i[b * K + j];
            if (v >= 0) {
              ++total;
              if (std::find(ref_idx.begin() + b * K, ref_idx.begin() + (b + 1u) * K, v) !=
                  ref_idx.begin() + (b + 1u) * K) {
                ++hits;
              }
            }
          }
          const uint32_t vb = (static_cast<uint32_t>(row_lens[b]) + blk - 1u) / blk;
          for (uint32_t bi = 0; bi < vb; ++bi) {
            bm_ref_v.push_back(ref_bm[b * max_blocks + bi]);
            bm_got_v.push_back(got_bm[b * max_blocks + bi]);
          }
        }
        double bm_rl2 = 0, bm_cos = 0, bm_ma = 0;
        rel_l2_and_cos(bm_ref_v, bm_got_v, bm_rl2, bm_cos, bm_ma);
        const double recall = total > 0u ? static_cast<double>(hits) / total : 1.0;
        const double min_rec = (fmt == KvFormat::FP8_143) ? 0.90 : 0.70;
        const double min_cos = (fmt == KvFormat::FP8_143) ? 0.998 : 0.975;
        if (row0_ok && recall >= min_rec && bm_cos >= min_cos) {
          std::printf("  [PASS] %-44s (row0 exact, top64 recall=%.1f%%, bmax cos=%.5f)\n",
                      fmt == KvFormat::FP8_143 ? "6d. PagedScoreTopK FP8_143"
                                               : "6d. PagedScoreTopK MXFP4",
                      recall * 100.0, bm_cos);
        } else {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "row0=%d recall=%.3f bmax_cos=%.5f",
                        row0_ok ? 1 : 0, recall, bm_cos);
          fail_msg(fmt == KvFormat::FP8_143 ? "6d. PagedScoreTopK FP8_143"
                                            : "6d. PagedScoreTopK MXFP4", buf);
        }
      }
    }
  }

  // 6e. HBM-cold long-context ABBA benchmark (262,144 slots x D=512 = 256 MiB BF16 / 132 MiB FP8 / 68 MiB MXFP4)
  {
    const uint32_t T = 64u, Hq = 16u, D = 512u, nslots = 262144u, k_a = 128u, k_b = 512u;
    std::vector<int32_t> idx_a(T * k_a), idx_b(T * k_b);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t j = 0; j < k_a; ++j) idx_a[t * k_a + j] = static_cast<int32_t>((t * 4096u + j) % nslots);
      for (uint32_t j = 0; j < k_b; ++j) idx_b[t * k_b + j] = static_cast<int32_t>((t * 4096u + j * 7u) % nslots);
    }
    auto d_q = dev.alloc_hbm(static_cast<size_t>(T) * Hq * D * 2u);
    auto d_ia = dev.alloc_hbm(idx_a.size() * 4u);
    auto d_ib = dev.alloc_hbm(idx_b.size() * 4u);
    auto d_out = dev.alloc_hbm(static_cast<size_t>(T) * Hq * D * 2u);
    dev.copy_h2d(d_ia.addr(), idx_a.data(), idx_a.size() * 4u);
    dev.copy_h2d(d_ib.addr(), idx_b.data(), idx_b.size() * 4u);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    double us[3] = {0, 0, 0};
    double mb_pool[3] = {0, 0, 0};
    for (int fi = 0; fi < 3; ++fi) {
      const KvFormat fmt = static_cast<KvFormat>(fi);
      const size_t data_bytes = static_cast<size_t>(nslots) * kv_format_data_row_bytes(fmt, D);
      const size_t sc_bytes = (fmt == KvFormat::BF16)
          ? 256u
          : (static_cast<size_t>(nslots) * kv_format_scale_row_bytes(fmt, D));
      mb_pool[fi] = static_cast<double>(data_bytes + (fmt == KvFormat::BF16 ? 0u : sc_bytes)) / (1024.0 * 1024.0);
      auto d_kc = dev.alloc_hbm(data_bytes);
      auto d_ks = dev.alloc_hbm(sc_bytes);
      const AddrRef ks_ref = (fmt == KvFormat::BF16) ? AddrRef{} : AddrRef(d_ks.addr());

      stream.begin_capture();
      sparse_kv_attention_sram(stream, cache, sram, d_q.addr(),
                               d_kc.addr(), d_ia.addr(), AddrRef{},
                               d_kc.addr(), d_ib.addr(), AddrRef{},
                               AddrRef{}, d_out.addr(),
                               T, Hq, D, nslots, k_a, nslots, k_b, scale, AddrRef{},
                               fmt, ks_ref, ks_ref);
      auto ge = stream.end_capture();
      for (int w = 0; w < 5; ++w) stream.launch(ge);
      stream.sync();
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < 30; ++it) stream.launch(ge);
      stream.sync();
      const auto t1 = std::chrono::steady_clock::now();
      us[fi] = std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0;
    }
    std::printf("  [PERF] 6e. HBM-cold SparseAttn (T=64, D=512, 262K pool): "
                "BF16=%.1f us (%.0f MiB) | FP8=%.1f us (%.0f MiB, %.2fx) | MXFP4=%.1f us (%.0f MiB, %.2fx)\n",
                us[0], mb_pool[0], us[1], mb_pool[1], us[0] / us[1], us[2], mb_pool[2], us[0] / us[2]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const uint32_t mod_id = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 2u;
  std::printf("=== Test 06: Stage 2.5a L2 Ops + Codegen + SRAM FlashAttn + Transformer Layer (mod=%u) ===\n",
              mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);

  ScopedTempDir jit_dir("gaudirt_test06_jit");
  KernelCacheOptions kopts{};
  kopts.jit_cache_dir = jit_dir.path;
  KernelCache cache(*dev, kopts);

  run_section1_codegen(*dev, stream, cache);
  run_section2_curated_aot(*dev, stream, cache);
  run_section3_sram_attention(*dev, stream, cache);
  run_section4_transformer_layer(*dev, stream, cache);
  run_section5_extended_vliw_and_indexing(*dev, stream, cache);
  run_section6_lowbit_kv_sram_loader(*dev, stream, cache);

  if (g_failures == 0) {
    std::printf("\n=== Test 06: ALL STAGE 2.5a SILICON GATES PASSED ===\n");
    return 0;
  }
  std::printf("\n=== Test 06: FAILED (%d failures) ===\n", g_failures);
  return 1;
}
