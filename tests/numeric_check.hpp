// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gaudirt::test {

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct NumericCheckResult {
  bool ok = true;
  size_t non_finite_count = 0;
  size_t first_bad_idx = 0;
  double first_bad_got = 0.0;
  double first_bad_ref = 0.0;
  double max_abs = 0.0;
  double max_rel = 0.0;
};

// Full-buffer finiteness check: rejects any NaN/Inf even outside sampled GEMM coordinates.
inline bool check_all_finite_f32(const float* data, size_t n,
                                 size_t* first_bad = nullptr) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(data[i])) {
      if (first_bad) *first_bad = i;
      return false;
    }
  }
  return true;
}

inline bool check_all_finite_bf16(const uint16_t* data, size_t n,
                                  size_t* first_bad = nullptr) {
  for (size_t i = 0; i < n; ++i) {
    // BF16 NaN/Inf: exponent bits [14:7] all 1s (0x7F80)
    if ((data[i] & 0x7F80u) == 0x7F80u) {
      if (first_bad) *first_bad = i;
      return false;
    }
  }
  return true;
}

// Strict per-element exact FP32 comparison: rejects NaN/Inf and any mismatch,
// reporting the exact failing index.
inline bool check_exact_f32(const float* got, const float* ref, size_t n,
                            size_t* first_bad = nullptr) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) || got[i] != ref[i]) {
      if (first_bad) *first_bad = i;
      return false;
    }
  }
  return true;
}

// Strict pointwise allclose: requires finite ref & got AND |got - ref| <= atol + rtol*|ref|.
inline bool check_point_close(double got, double ref, double atol, double rtol,
                              NumericCheckResult& res, size_t idx) {
  if (!std::isfinite(got) || !std::isfinite(ref)) {
    if (res.ok) {
      res.first_bad_idx = idx;
      res.first_bad_got = got;
      res.first_bad_ref = ref;
    }
    res.ok = false;
    ++res.non_finite_count;
    return false;
  }
  const double diff = std::fabs(got - ref);
  if (diff > res.max_abs) res.max_abs = diff;
  const double denom = std::fabs(ref);
  if (denom > 1e-6) {
    const double rel = diff / denom;
    if (rel > res.max_rel) res.max_rel = rel;
  }
  if (diff > atol + rtol * denom) {
    if (res.ok) {
      res.first_bad_idx = idx;
      res.first_bad_got = got;
      res.first_bad_ref = ref;
    }
    res.ok = false;
    return false;
  }
  return true;
}

// Comprehensive GEMM verification:
//   1. Full-buffer finiteness check across ALL M*N elements (catches off-sample NaN/Inf).
//   2. Pointwise allclose (atol + rtol * |ref|) against exact FP64 dot-product reference
//      across sampled tile boundaries & interiors.
inline NumericCheckResult check_gemm_ref(uint32_t M, uint32_t N, uint32_t K,
                                         bool trans_b,
                                         const std::vector<float>& a_f32,
                                         const std::vector<float>& b_f32,
                                         const std::vector<float>& c_got,
                                         double atol, double rtol,
                                         float scale = 1.0f, float bias = 0.0f) {
  NumericCheckResult res{};
  size_t bad_idx = 0;
  if (!check_all_finite_f32(c_got.data(), c_got.size(), &bad_idx)) {
    res.ok = false;
    res.non_finite_count = 1;
    res.first_bad_idx = bad_idx;
    res.first_bad_got = c_got[bad_idx];
    res.first_bad_ref = 0.0;
    return res;
  }

  std::vector<uint32_t> rows, cols;
  for (uint32_t r = 0; r < M; r += std::max(1u, M / 32u)) rows.push_back(r);
  rows.push_back(M - 1);
  if (M > 256) { rows.push_back(255); rows.push_back(256); }
  for (uint32_t c = 0; c < N; c += std::max(1u, N / 32u)) cols.push_back(c);
  cols.push_back(N - 1);
  if (N > 256) { cols.push_back(255); cols.push_back(256); }

  for (uint32_t r : rows) {
    for (uint32_t c : cols) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        const float av = a_f32[static_cast<size_t>(r) * K + k];
        const float bv = trans_b ? b_f32[static_cast<size_t>(c) * K + k]
                                 : b_f32[static_cast<size_t>(k) * N + c];
        acc += static_cast<double>(av) * static_cast<double>(bv);
      }
      const double ref = acc * static_cast<double>(scale) + static_cast<double>(bias);
      const size_t idx = static_cast<size_t>(r) * N + c;
      check_point_close(static_cast<double>(c_got[idx]), ref, atol, rtol, res, idx);
    }
  }
  return res;
}

}  // namespace gaudirt::test
