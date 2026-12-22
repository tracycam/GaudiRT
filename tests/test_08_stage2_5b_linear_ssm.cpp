// SPDX-License-Identifier: Apache-2.0
// Stage 2.5b Linear-Attention / SSM Silicon Verification Suite (Mod 2):
//   [1] True In-Place causal_conv1d_prefill & causal_conv1d_update (FP64 parity,
//       pad_slot_id sentinel, width=4 & generic width, non-128 tail, prefill->update
//       bit-exact continuity, PatchSlot hot-patch, dim=8192 perf).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gaudirt/gaudirt.hpp"
#include "gaudirt/ops/ops.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;
using namespace gaudirt::ops;
using gaudirt::test::bf16_to_f32;
using gaudirt::test::f32_to_bf16;

namespace {

int g_fails = 0;

void fail_msg(const char* tag, const std::string& msg) {
  std::printf("    FAIL %-44s %s\n", tag, msg.c_str());
  ++g_fails;
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const std::exception&) {
    return true;
  }
}

float det_val(uint64_t idx, uint32_t seed, float scale = 0.25f) {
  uint64_t x = idx * 6364136223846793005ull + static_cast<uint64_t>(seed) * 1442695040888963407ull;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  const int32_t s = static_cast<int32_t>(x & 0xFFFFu) - 32768;
  return (static_cast<float>(s) / 32768.0f) * scale;
}

double silu_f64(double x) {
  return x / (1.0 + std::exp(-x));
}

void ref_conv1d_prefill_f64(const CausalConv1dConfig& cfg,
                            const std::vector<uint16_t>& x_bf16,
                            const std::vector<double>& w_f64,
                            const std::vector<double>& bias_f64,
                            bool has_bias,
                            const std::vector<int32_t>& qsl,
                            const std::vector<int32_t>& cache_idx,
                            const std::vector<int32_t>& has_init,
                            std::vector<uint16_t>& state_bf16,
                            std::vector<double>& out_f64,
                            uint32_t num_tokens, uint32_t batch_size) {
  const uint32_t D = cfg.dim;
  const uint32_t W = cfg.width;
  const uint32_t S = cfg.state_len;
  const uint32_t hist_len = W - 1u;
  const uint32_t hist_off = S - hist_len;
  out_f64.assign(static_cast<size_t>(num_tokens) * D, 0.0);

  for (uint32_t b = 0; b < batch_size; ++b) {
    const int32_t start = qsl[b];
    const int32_t end = qsl[b + 1u];
    const int32_t slot = cache_idx[b];
    const int32_t init = has_init[b];
    const bool valid_slot =
        (slot >= 0 && slot != cfg.pad_slot_id && static_cast<uint32_t>(slot) < cfg.num_slots);

    if (!valid_slot) {
      for (int32_t t = start; t < end; ++t) {
        for (uint32_t d = 0; d < D; ++d) out_f64[static_cast<size_t>(t) * D + d] = 0.0;
      }
      continue;
    }

    const size_t slot_base = static_cast<size_t>(slot) * S * D;
    const int32_t seq_len = end - start;
    std::vector<double> hist(static_cast<size_t>(hist_len) * D, 0.0);
    if (init != 0 && seq_len > 0) {
      for (uint32_t k = 0; k < hist_len; ++k) {
        for (uint32_t d = 0; d < D; ++d) {
          hist[static_cast<size_t>(k) * D + d] =
              static_cast<double>(bf16_to_f32(state_bf16[slot_base + (hist_off + k) * D + d]));
        }
      }
    }

    for (int32_t t = start; t < end; ++t) {
      for (uint32_t d = 0; d < D; ++d) {
        double acc = has_bias ? bias_f64[d] : 0.0;
        for (uint32_t k = 0; k < hist_len; ++k) {
          acc += hist[static_cast<size_t>(k) * D + d] * w_f64[static_cast<size_t>(k) * D + d];
        }
        const double xv = static_cast<double>(bf16_to_f32(x_bf16[static_cast<size_t>(t) * D + d]));
        acc += xv * w_f64[static_cast<size_t>(hist_len) * D + d];
        if (cfg.apply_silu) acc = silu_f64(acc);
        out_f64[static_cast<size_t>(t) * D + d] = acc;
        for (uint32_t k = 0; k + 1u < hist_len; ++k) {
          hist[static_cast<size_t>(k) * D + d] = hist[static_cast<size_t>(k + 1u) * D + d];
        }
        hist[static_cast<size_t>(hist_len - 1u) * D + d] = xv;
      }
    }

    if (seq_len <= 0) {
      if (init == 0) {
        for (uint32_t s = 0; s < S; ++s) {
          for (uint32_t d = 0; d < D; ++d) state_bf16[slot_base + s * D + d] = 0u;
        }
      }
    } else {
      std::vector<uint16_t> new_state(static_cast<size_t>(S) * D, 0u);
      for (uint32_t s = 0; s < S; ++s) {
        const int32_t t_src = end - static_cast<int32_t>(S) + static_cast<int32_t>(s);
        if (t_src >= start) {
          std::memcpy(new_state.data() + static_cast<size_t>(s) * D,
                      x_bf16.data() + static_cast<size_t>(t_src) * D, D * 2u);
        } else if (init != 0) {
          std::memcpy(new_state.data() + static_cast<size_t>(s) * D,
                      state_bf16.data() + slot_base + static_cast<size_t>(s + seq_len) * D,
                      D * 2u);
        }
      }
      std::memcpy(state_bf16.data() + slot_base, new_state.data(), static_cast<size_t>(S) * D * 2u);
    }
  }
}

void ref_conv1d_update_f64(const CausalConv1dConfig& cfg,
                           const std::vector<uint16_t>& x_bf16,
                           const std::vector<double>& w_f64,
                           const std::vector<double>& bias_f64,
                           bool has_bias,
                           const std::vector<int32_t>& state_idx,
                           std::vector<uint16_t>& state_bf16,
                           std::vector<double>& out_f64,
                           uint32_t batch_size) {
  const uint32_t D = cfg.dim;
  const uint32_t W = cfg.width;
  const uint32_t S = cfg.state_len;
  const uint32_t hist_len = W - 1u;
  const uint32_t hist_off = S - hist_len;
  out_f64.assign(static_cast<size_t>(batch_size) * D, 0.0);

  for (uint32_t b = 0; b < batch_size; ++b) {
    const int32_t slot = state_idx[b];
    const bool valid_slot =
        (slot >= 0 && slot != cfg.pad_slot_id && static_cast<uint32_t>(slot) < cfg.num_slots);
    if (!valid_slot) continue;

    const size_t slot_base = static_cast<size_t>(slot) * S * D;
    for (uint32_t d = 0; d < D; ++d) {
      double acc = has_bias ? bias_f64[d] : 0.0;
      for (uint32_t k = 0; k < hist_len; ++k) {
        const double hv =
            static_cast<double>(bf16_to_f32(state_bf16[slot_base + (hist_off + k) * D + d]));
        acc += hv * w_f64[static_cast<size_t>(k) * D + d];
      }
      const uint16_t xb = x_bf16[static_cast<size_t>(b) * D + d];
      acc += static_cast<double>(bf16_to_f32(xb)) * w_f64[static_cast<size_t>(hist_len) * D + d];
      if (cfg.apply_silu) acc = silu_f64(acc);
      out_f64[static_cast<size_t>(b) * D + d] = acc;

      for (uint32_t s = 0; s + 1u < S; ++s) {
        state_bf16[slot_base + s * D + d] = state_bf16[slot_base + (s + 1u) * D + d];
      }
      state_bf16[slot_base + (S - 1u) * D + d] = xb;
    }
  }
}

bool check_bf16_vs_f64(const char* tag,
                       const std::vector<uint16_t>& got_bf16,
                       const std::vector<double>& ref_f64,
                       double atol, double rtol,
                       const std::vector<uint8_t>* skip_nan_mask = nullptr) {
  if (got_bf16.size() != ref_f64.size()) {
    fail_msg(tag, "size mismatch");
    return false;
  }
  double max_abs = 0.0, max_rel = 0.0;
  size_t bad_cnt = 0, first_bad = 0;
  double bad_got = 0.0, bad_ref = 0.0;
  for (size_t i = 0; i < got_bf16.size(); ++i) {
    if (skip_nan_mask && (*skip_nan_mask)[i]) {
      if (got_bf16[i] != 0x7FC1u) {
        if (bad_cnt == 0) { first_bad = i; bad_got = static_cast<double>(got_bf16[i]); bad_ref = static_cast<double>(0x7FC1u); }
        ++bad_cnt;
      }
      continue;
    }
    const float gf = bf16_to_f32(got_bf16[i]);
    const double g = static_cast<double>(gf);
    const double r = ref_f64[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      if (bad_cnt == 0) { first_bad = i; bad_got = g; bad_ref = r; }
      ++bad_cnt;
      continue;
    }
    const double ae = std::fabs(g - r);
    const double re = ae / std::max(std::fabs(r), 1e-12);
    max_abs = std::max(max_abs, ae);
    if (std::fabs(r) > atol) max_rel = std::max(max_rel, re);
    if (ae > atol + rtol * std::fabs(r)) {
      if (bad_cnt == 0) { first_bad = i; bad_got = g; bad_ref = r; }
      ++bad_cnt;
    }
  }
  if (bad_cnt > 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "bad=%zu first=%zu (got=%.6g ref=%.6g) max_abs=%.4g max_rel=%.4g",
                  bad_cnt, first_bad, bad_got, bad_ref, max_abs, max_rel);
    fail_msg(tag, buf);
    return false;
  }
  std::printf("    %-44s max_abs=%.4g max_rel=%.4g -> OK\n", tag, max_abs, max_rel);
  return true;
}

bool check_bf16_exact(const char* tag,
                      const std::vector<uint16_t>& got,
                      const std::vector<uint16_t>& ref) {
  if (got.size() != ref.size()) {
    fail_msg(tag, "size mismatch");
    return false;
  }
  size_t diffs = 0, first = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != ref[i]) {
      if (diffs == 0) first = i;
      ++diffs;
    }
  }
  if (diffs > 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "bit_diffs=%zu/%zu first=%zu (got=0x%04x ref=0x%04x)",
                  diffs, got.size(), first, got[first], ref[first]);
    fail_msg(tag, buf);
    return false;
  }
  std::printf("    %-44s bit_diffs=0/%zu -> OK\n", tag, got.size());
  return true;
}

void run_conv1d_tests(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n[1] True In-Place Causal Conv1d (Prefill + Decode Update)...\n");

  // ---------------------------------------------------------------------------
  // 1a. Varlen multi-sequence prefill: width=4, state_len={3,4}, FP32 & BF16 weights,
  //     apply_silu={true,false}, has_bias={true,false}, short seq (<state_len) shift,
  //     empty seq, and pad_slot_id / negative / OOB NaN-canary protection!
  // ---------------------------------------------------------------------------
  struct ConvCase {
    const char* name;
    uint32_t dim, width, state_len;
    DType w_dt;
    bool has_bias, apply_silu;
  };
  const ConvCase cases[] = {
      {"1a-1 w=4 s=3 d=512  WF32 +bias +SiLU",  512, 4, 3, DType::FP32, true,  true},
      {"1a-2 w=4 s=4 d=512  WBF16 -bias -SiLU", 512, 4, 4, DType::BF16, false, false},
      {"1a-3 w=3 s=4 d=256  WF32 +bias +SiLU",  256, 3, 4, DType::FP32, true,  true},
      {"1a-4 w=5 s=5 d=195  WBF16 +bias +SiLU", 195, 5, 5, DType::BF16, true,  true},
  };

  for (const auto& tc : cases) {
    CausalConv1dConfig cfg{};
    cfg.dim = tc.dim;
    cfg.width = tc.width;
    cfg.state_len = tc.state_len;
    cfg.num_slots = 10u;
    cfg.apply_silu = tc.apply_silu;
    cfg.pad_slot_id = 7;
    cfg.weight_dtype = tc.w_dt;

    // 7 sequences covering: normal(init=0), short<state_len(init=1), pad_slot_id(7),
    // empty(init=0), empty(init=1), negative slot(-1), long(init=1) + OOB slot(99)
    const std::vector<int32_t> qsl      = {0, 9, 11, 16, 16, 16, 20, 29, 32};
    const std::vector<int32_t> c_idx    = {1, 3,  7,  4,  5, -1,  2, 99};
    const std::vector<int32_t> has_init = {0, 1,  1,  0,  1,  1,  1,  1};
    const uint32_t batch = static_cast<uint32_t>(c_idx.size());
    const uint32_t T = static_cast<uint32_t>(qsl.back());

    std::vector<uint16_t> h_x(static_cast<size_t>(T) * cfg.dim);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16(det_val(i, 17u, 1.5f));

    const size_t w_elems = static_cast<size_t>(cfg.width) * cfg.dim;
    std::vector<double> w_f64(w_elems), b_f64(cfg.dim);
    std::vector<uint8_t> h_w(w_elems * dtype_size(cfg.weight_dtype));
    std::vector<uint8_t> h_b(cfg.dim * dtype_size(cfg.weight_dtype));
    for (size_t i = 0; i < w_elems; ++i) {
      const float v = det_val(i, 31u, 0.5f);
      if (cfg.weight_dtype == DType::BF16) {
        uint16_t bv = f32_to_bf16(v);
        std::memcpy(h_w.data() + i * 2u, &bv, 2u);
        w_f64[i] = static_cast<double>(bf16_to_f32(bv));
      } else {
        std::memcpy(h_w.data() + i * 4u, &v, 4u);
        w_f64[i] = static_cast<double>(v);
      }
    }
    for (uint32_t d = 0; d < cfg.dim; ++d) {
      const float v = det_val(d, 47u, 0.4f);
      if (cfg.weight_dtype == DType::BF16) {
        uint16_t bv = f32_to_bf16(v);
        std::memcpy(h_b.data() + d * 2u, &bv, 2u);
        b_f64[d] = static_cast<double>(bf16_to_f32(bv));
      } else {
        std::memcpy(h_b.data() + d * 4u, &v, 4u);
        b_f64[d] = static_cast<double>(v);
      }
    }

    // Populate conv_state with finite values on valid slots and NaN canary 0x7FC1 on pad/unused slots!
    std::vector<uint16_t> h_state(static_cast<size_t>(cfg.num_slots) * cfg.state_len * cfg.dim);
    for (uint32_t sl = 0; sl < cfg.num_slots; ++sl) {
      const bool is_guard = (sl == 0u || sl == 6u || sl == 7u || sl == 8u || sl == 9u);
      for (uint32_t s = 0; s < cfg.state_len; ++s) {
        for (uint32_t d = 0; d < cfg.dim; ++d) {
          const size_t idx = (static_cast<size_t>(sl) * cfg.state_len + s) * cfg.dim + d;
          h_state[idx] = is_guard ? 0x7FC1u : f32_to_bf16(det_val(idx, 71u, 1.0f));
        }
      }
    }

    std::vector<uint16_t> ref_state = h_state;
    std::vector<double> ref_out;
    ref_conv1d_prefill_f64(cfg, h_x, w_f64, b_f64, tc.has_bias, qsl, c_idx, has_init,
                           ref_state, ref_out, T, batch);

    auto d_x   = dev.alloc_hbm(h_x.size() * 2u, 256);
    auto d_w   = dev.alloc_hbm(h_w.size(), 256);
    auto d_b   = dev.alloc_hbm(h_b.size(), 256);
    auto d_qsl = dev.alloc_hbm(qsl.size() * 4u, 256);
    auto d_ci  = dev.alloc_hbm(c_idx.size() * 4u, 256);
    auto d_hi  = dev.alloc_hbm(has_init.size() * 4u, 256);
    auto d_st  = dev.alloc_hbm(h_state.size() * 2u, 256);
    auto d_out = dev.alloc_hbm(h_x.size() * 2u, 256);
    dev.copy_h2d(d_x.dev_addr, h_x.data(), h_x.size() * 2u);
    dev.copy_h2d(d_w.dev_addr, h_w.data(), h_w.size());
    dev.copy_h2d(d_b.dev_addr, h_b.data(), h_b.size());
    dev.copy_h2d(d_qsl.dev_addr, qsl.data(), qsl.size() * 4u);
    dev.copy_h2d(d_ci.dev_addr, c_idx.data(), c_idx.size() * 4u);
    dev.copy_h2d(d_hi.dev_addr, has_init.data(), has_init.size() * 4u);
    dev.copy_h2d(d_st.dev_addr, h_state.data(), h_state.size() * 2u);
    {
      std::vector<uint16_t> poison(h_x.size(), 0x7FC1u);
      dev.copy_h2d(d_out.dev_addr, poison.data(), poison.size() * 2u);
    }

    causal_conv1d_prefill(stream, cache, cfg,
                          d_x.dev_addr, d_w.dev_addr,
                          tc.has_bias ? AddrRef(d_b.dev_addr) : AddrRef{},
                          d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                          d_st.dev_addr, d_out.dev_addr, T, batch);
    stream.sync();

    std::vector<uint16_t> got_out(h_x.size()), got_state(h_state.size());
    dev.copy_d2h(got_out.data(), d_out.dev_addr, got_out.size() * 2u);
    dev.copy_d2h(got_state.data(), d_st.dev_addr, got_state.size() * 2u);

    check_bf16_vs_f64(tc.name, got_out, ref_out, 2e-2, 1.5e-2);
    const std::string st_tag = std::string(tc.name) + " [state+canary]";
    check_bf16_exact(st_tag.c_str(), got_state, ref_state);

    // Follow with causal_conv1d_update on the same in-place conv_state!
    const std::vector<int32_t> upd_idx = {1, 3, 7, -1, 2, 99, 5};
    const uint32_t u_batch = static_cast<uint32_t>(upd_idx.size());
    std::vector<uint16_t> h_ux(static_cast<size_t>(u_batch) * cfg.dim);
    for (size_t i = 0; i < h_ux.size(); ++i) h_ux[i] = f32_to_bf16(det_val(i, 99u, 1.5f));
    std::vector<double> ref_uout;
    ref_conv1d_update_f64(cfg, h_ux, w_f64, b_f64, tc.has_bias, upd_idx,
                          ref_state, ref_uout, u_batch);

    auto d_ux   = dev.alloc_hbm(h_ux.size() * 2u, 256);
    auto d_ui   = dev.alloc_hbm(upd_idx.size() * 4u, 256);
    auto d_uout = dev.alloc_hbm(h_ux.size() * 2u, 256);
    dev.copy_h2d(d_ux.dev_addr, h_ux.data(), h_ux.size() * 2u);
    dev.copy_h2d(d_ui.dev_addr, upd_idx.data(), upd_idx.size() * 4u);
    {
      std::vector<uint16_t> poison(h_ux.size(), 0x7FC1u);
      dev.copy_h2d(d_uout.dev_addr, poison.data(), poison.size() * 2u);
    }

    causal_conv1d_update(stream, cache, cfg,
                         d_ux.dev_addr, d_w.dev_addr,
                         tc.has_bias ? AddrRef(d_b.dev_addr) : AddrRef{},
                         d_ui.dev_addr, d_st.dev_addr, d_uout.dev_addr, u_batch);
    stream.sync();

    std::vector<uint16_t> got_uout(h_ux.size()), got_ustate(h_state.size());
    dev.copy_d2h(got_uout.data(), d_uout.dev_addr, got_uout.size() * 2u);
    dev.copy_d2h(got_ustate.data(), d_st.dev_addr, got_ustate.size() * 2u);
    const std::string u_tag = std::string(tc.name) + " [update]";
    const std::string ust_tag = std::string(tc.name) + " [upd state]";
    check_bf16_vs_f64(u_tag.c_str(), got_uout, ref_uout, 2e-2, 1.5e-2);
    check_bf16_exact(ust_tag.c_str(), got_ustate, ref_state);
  }

  // ---------------------------------------------------------------------------
  // 1b. Exact Continuity Test: 1-shot prefill(12) == prefill(2) + prefill(8,init=1) + 2x update(1)
  //     Bit-exact output AND bit-exact final conv_state!
  // ---------------------------------------------------------------------------
  {
    CausalConv1dConfig cfg{};
    cfg.dim = 512u; cfg.width = 4u; cfg.state_len = 4u; cfg.num_slots = 4u;
    cfg.apply_silu = true; cfg.pad_slot_id = -1; cfg.weight_dtype = DType::FP32;
    constexpr uint32_t T = 12u;

    std::vector<uint16_t> h_x(T * cfg.dim);
    std::vector<float> h_w(cfg.width * cfg.dim), h_b(cfg.dim);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16(det_val(i, 123u, 1.2f));
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = det_val(i, 456u, 0.4f);
    for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = det_val(i, 789u, 0.2f);

    const size_t st_bytes = static_cast<size_t>(cfg.num_slots) * cfg.state_len * cfg.dim * 2u;
    auto d_x   = dev.alloc_hbm(h_x.size() * 2u, 256);
    auto d_w   = dev.alloc_hbm(h_w.size() * 4u, 256);
    auto d_b   = dev.alloc_hbm(h_b.size() * 4u, 256);
    auto d_stA = dev.alloc_hbm(st_bytes, 256);
    auto d_stB = dev.alloc_hbm(st_bytes, 256);
    auto d_oA  = dev.alloc_hbm(h_x.size() * 2u, 256);
    auto d_oB  = dev.alloc_hbm(h_x.size() * 2u, 256);
    dev.copy_h2d(d_x.dev_addr, h_x.data(), h_x.size() * 2u);
    dev.copy_h2d(d_w.dev_addr, h_w.data(), h_w.size() * 4u);
    dev.copy_h2d(d_b.dev_addr, h_b.data(), h_b.size() * 4u);
    dev.memset_u32(d_stA.dev_addr, 0x7FC17FC1u, st_bytes);
    dev.memset_u32(d_stB.dev_addr, 0x7FC17FC1u, st_bytes);

    auto d_qA = dev.alloc_hbm(8, 256), d_qB1 = dev.alloc_hbm(8, 256), d_qB2 = dev.alloc_hbm(8, 256);
    auto d_slot = dev.alloc_hbm(4, 256), d_h0 = dev.alloc_hbm(4, 256), d_h1 = dev.alloc_hbm(4, 256);
    const int32_t qA[2] = {0, 12}, qB1[2] = {0, 2}, qB2[2] = {0, 8};
    const int32_t sl = 2, h0 = 0, h1 = 1;
    dev.copy_h2d(d_qA.dev_addr, qA, 8);
    dev.copy_h2d(d_qB1.dev_addr, qB1, 8);
    dev.copy_h2d(d_qB2.dev_addr, qB2, 8);
    dev.copy_h2d(d_slot.dev_addr, &sl, 4);
    dev.copy_h2d(d_h0.dev_addr, &h0, 4);
    dev.copy_h2d(d_h1.dev_addr, &h1, 4);

    // Path A: 1-shot prefill(12)
    causal_conv1d_prefill(stream, cache, cfg, d_x.dev_addr, d_w.dev_addr, d_b.dev_addr,
                          d_qA.dev_addr, d_slot.dev_addr, d_h0.dev_addr,
                          d_stA.dev_addr, d_oA.dev_addr, 12u, 1u);
    // Path B: prefill(2, init=0) -> prefill(8, init=1) -> update(tok 10) -> update(tok 11)
    const size_t row_bytes = cfg.dim * 2u;
    causal_conv1d_prefill(stream, cache, cfg, d_x.dev_addr, d_w.dev_addr, d_b.dev_addr,
                          d_qB1.dev_addr, d_slot.dev_addr, d_h0.dev_addr,
                          d_stB.dev_addr, d_oB.dev_addr, 2u, 1u);
    causal_conv1d_prefill(stream, cache, cfg,
                          d_x.dev_addr + 2u * row_bytes, d_w.dev_addr, d_b.dev_addr,
                          d_qB2.dev_addr, d_slot.dev_addr, d_h1.dev_addr,
                          d_stB.dev_addr, d_oB.dev_addr + 2u * row_bytes, 8u, 1u);
    causal_conv1d_update(stream, cache, cfg,
                         d_x.dev_addr + 10u * row_bytes, d_w.dev_addr, d_b.dev_addr,
                         d_slot.dev_addr, d_stB.dev_addr, d_oB.dev_addr + 10u * row_bytes, 1u);
    causal_conv1d_update(stream, cache, cfg,
                         d_x.dev_addr + 11u * row_bytes, d_w.dev_addr, d_b.dev_addr,
                         d_slot.dev_addr, d_stB.dev_addr, d_oB.dev_addr + 11u * row_bytes, 1u);
    stream.sync();

    std::vector<uint16_t> oA(T * cfg.dim), oB(T * cfg.dim);
    std::vector<uint16_t> sA(st_bytes / 2u), sB(st_bytes / 2u);
    dev.copy_d2h(oA.data(), d_oA.dev_addr, oA.size() * 2u);
    dev.copy_d2h(oB.data(), d_oB.dev_addr, oB.size() * 2u);
    dev.copy_d2h(sA.data(), d_stA.dev_addr, st_bytes);
    dev.copy_d2h(sB.data(), d_stB.dev_addr, st_bytes);
    check_bf16_exact("1b-1 Continuity 1-shot vs split+2xupd [out]", oB, oA);
    check_bf16_exact("1b-2 Continuity 1-shot vs split+2xupd [state]", sB, sA);
  }

  // ---------------------------------------------------------------------------
  // 1c. GraphExec Capture + PatchSlot Hot-Patch Replay (2 distinct buffers)
  // ---------------------------------------------------------------------------
  {
    CausalConv1dConfig cfg{};
    cfg.dim = 512u; cfg.width = 4u; cfg.state_len = 3u; cfg.num_slots = 4u;
    cfg.apply_silu = true; cfg.weight_dtype = DType::FP32;
    constexpr uint32_t B = 2u;

    std::vector<float> h_w(cfg.width * cfg.dim), h_b(cfg.dim);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = det_val(i, 11u, 0.4f);
    for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = det_val(i, 22u, 0.2f);
    auto d_w = dev.alloc_hbm(h_w.size() * 4u, 256);
    auto d_b = dev.alloc_hbm(h_b.size() * 4u, 256);
    dev.copy_h2d(d_w.dev_addr, h_w.data(), h_w.size() * 4u);
    dev.copy_h2d(d_b.dev_addr, h_b.data(), h_b.size() * 4u);

    const std::vector<int32_t> idx = {0, 3};
    auto d_idx = dev.alloc_hbm(idx.size() * 4u, 256);
    dev.copy_h2d(d_idx.dev_addr, idx.data(), idx.size() * 4u);

    stream.begin_capture();
    AddrRef px = stream.param_addr(), pst = stream.param_addr(), pout = stream.param_addr();
    causal_conv1d_update(stream, cache, cfg, px, d_w.dev_addr, d_b.dev_addr,
                         d_idx.dev_addr, pst, pout, B);
    auto ex = stream.end_capture();

    std::vector<double> wf64(h_w.begin(), h_w.end()), bf64(h_b.begin(), h_b.end());
    for (int r = 0; r < 2; ++r) {
      std::vector<uint16_t> hx(B * cfg.dim);
      std::vector<uint16_t> hst(cfg.num_slots * cfg.state_len * cfg.dim);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(det_val(i, 300u + r * 37u, 1.0f));
      for (size_t i = 0; i < hst.size(); ++i) hst[i] = f32_to_bf16(det_val(i, 400u + r * 41u, 1.0f));
      auto d_x = dev.alloc_hbm(hx.size() * 2u, 256);
      auto d_s = dev.alloc_hbm(hst.size() * 2u, 256);
      auto d_o = dev.alloc_hbm(hx.size() * 2u, 256);
      dev.copy_h2d(d_x.dev_addr, hx.data(), hx.size() * 2u);
      dev.copy_h2d(d_s.dev_addr, hst.data(), hst.size() * 2u);

      std::vector<double> ref_o;
      ref_conv1d_update_f64(cfg, hx, wf64, bf64, true, idx, hst, ref_o, B);

      ex.set_addr(px, d_x.dev_addr);
      ex.set_addr(pst, d_s.dev_addr);
      ex.set_addr(pout, d_o.dev_addr);
      stream.launch(ex);
      stream.sync();

      std::vector<uint16_t> got_o(hx.size()), got_s(hst.size());
      dev.copy_d2h(got_o.data(), d_o.dev_addr, got_o.size() * 2u);
      dev.copy_d2h(got_s.data(), d_s.dev_addr, got_s.size() * 2u);
      check_bf16_vs_f64(r == 0 ? "1c-1 PatchSlot update round 0 [out]"
                               : "1c-2 PatchSlot update round 1 [out]",
                        got_o, ref_o, 2e-2, 1.5e-2);
      check_bf16_exact(r == 0 ? "1c-1 PatchSlot update round 0 [state]"
                              : "1c-2 PatchSlot update round 1 [state]",
                       got_s, hst);
    }
  }

  // ---------------------------------------------------------------------------
  // 1c-3. Same-Domain Partial-Overlap Rejection & Strictly-Adjacent Pass
  //       (Fixed address shifted 1 row, same PatchSlot shifted 1 row, exact end-to-end adjacent)
  // ---------------------------------------------------------------------------
  {
    CausalConv1dConfig cfg{};
    cfg.dim = 256u; cfg.width = 4u; cfg.state_len = 3u; cfg.num_slots = 4u;
    cfg.apply_silu = true; cfg.weight_dtype = DType::FP32;
    constexpr uint32_t T = 4u, B = 1u;
    const size_t row_bytes = static_cast<size_t>(cfg.dim) * 2u;
    const size_t x_bytes = static_cast<size_t>(T) * row_bytes;
    const size_t st_elems = static_cast<size_t>(cfg.num_slots) * cfg.state_len * cfg.dim;

    std::vector<uint16_t> hx(static_cast<size_t>(T) * cfg.dim);
    std::vector<float> hw(static_cast<size_t>(cfg.width) * cfg.dim);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(det_val(i, 701u, 0.8f));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = det_val(i, 702u, 0.4f);

    auto d_buf = dev.alloc_hbm(2u * x_bytes, 256);
    auto d_w   = dev.alloc_hbm(hw.size() * 4u, 256);
    auto d_st  = dev.alloc_hbm(st_elems * 2u, 256);
    const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
    const int32_t ci[4] = {1, 2, 0, 3};
    const int32_t hi[1] = {0};
    auto d_qsl = dev.alloc_hbm(8, 256), d_ci = dev.alloc_hbm(16, 256), d_hi = dev.alloc_hbm(4, 256);
    dev.copy_h2d(d_buf.dev_addr, hx.data(), x_bytes);
    dev.copy_h2d(d_w.dev_addr, hw.data(), hw.size() * 4u);
    dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
    dev.copy_h2d(d_ci.dev_addr, ci, 16);
    dev.copy_h2d(d_hi.dev_addr, hi, 4);

    // (a) Fixed address shifted by 1 row must be rejected for both prefill and update.
    const bool rej_fix_pre = expect_throws([&] {
      causal_conv1d_prefill(stream, cache, cfg,
                            d_buf.dev_addr, d_w.dev_addr, AddrRef{},
                            d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                            d_st.dev_addr, d_buf.dev_addr + row_bytes, T, B);
    });
    const bool rej_fix_upd = expect_throws([&] {
      causal_conv1d_update(stream, cache, cfg,
                           d_buf.dev_addr, d_w.dev_addr, AddrRef{},
                           d_ci.dev_addr, d_st.dev_addr, d_buf.dev_addr + row_bytes, T);
    });
    // (b) Same PatchSlot shifted by 1 row must be rejected without mutating capture.
    stream.begin_capture();
    AddrRef pbase = stream.param_addr();
    const bool rej_ps_pre = expect_throws([&] {
      causal_conv1d_prefill(stream, cache, cfg,
                            pbase, d_w.dev_addr, AddrRef{},
                            d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                            d_st.dev_addr, pbase + static_cast<int64_t>(row_bytes), T, B);
    });
    const bool rej_ps_upd = expect_throws([&] {
      causal_conv1d_update(stream, cache, cfg,
                           pbase, d_w.dev_addr, AddrRef{},
                           d_ci.dev_addr, d_st.dev_addr,
                           pbase + static_cast<int64_t>(row_bytes), T);
    });
    const bool clean_cap = (stream.captured_tpc_ops() == 0u);
    stream.abort_capture();

    if (!rej_fix_pre || !rej_fix_upd || !rej_ps_pre || !rej_ps_upd || !clean_cap) {
      fail_msg("1c-3 Conv1d partial-overlap guards",
               "fix_pre=" + std::to_string(rej_fix_pre) +
               " fix_upd=" + std::to_string(rej_fix_upd) +
               " ps_pre=" + std::to_string(rej_ps_pre) +
               " ps_upd=" + std::to_string(rej_ps_upd) +
               " clean_cap=" + std::to_string(clean_cap));
    } else {
      std::printf("    PASS %-44s fix+PatchSlot 1-row overlap rejected\n",
                  "1c-3 Conv1d partial-overlap guards");
    }

    // (c) Strictly adjacent out == x + x_bytes must succeed (fixed AND same PatchSlot).
    std::vector<double> wf64(hw.begin(), hw.end()), ref_o;
    std::vector<uint16_t> ref_st(st_elems, 0u);
    ref_conv1d_prefill_f64(cfg, hx, wf64, {}, false, {0, static_cast<int32_t>(T)}, {1}, {0},
                           ref_st, ref_o, T, B);

    dev.memset_u32(d_st.dev_addr, 0u, st_elems * 2u);
    dev.memset_u32(d_buf.dev_addr + x_bytes, 0x7FC17FC1u, x_bytes);
    causal_conv1d_prefill(stream, cache, cfg,
                          d_buf.dev_addr, d_w.dev_addr, AddrRef{},
                          d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                          d_st.dev_addr, d_buf.dev_addr + x_bytes, T, B);
    stream.sync();
    std::vector<uint16_t> got_o(hx.size());
    dev.copy_d2h(got_o.data(), d_buf.dev_addr + x_bytes, x_bytes);
    check_bf16_vs_f64("1c-3 Conv1d adjacent fixed [out]", got_o, ref_o, 2e-2, 1.5e-2);

    dev.memset_u32(d_st.dev_addr, 0u, st_elems * 2u);
    dev.memset_u32(d_buf.dev_addr + x_bytes, 0x7FC17FC1u, x_bytes);
    stream.begin_capture();
    AddrRef padj = stream.param_addr();
    causal_conv1d_prefill(stream, cache, cfg,
                          padj, d_w.dev_addr, AddrRef{},
                          d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                          d_st.dev_addr, padj + static_cast<int64_t>(x_bytes), T, B);
    auto ex_adj = stream.end_capture();
    ex_adj.set_addr(padj, d_buf.dev_addr);
    stream.launch(ex_adj);
    stream.sync();
    dev.copy_d2h(got_o.data(), d_buf.dev_addr + x_bytes, x_bytes);
    check_bf16_vs_f64("1c-3 Conv1d adjacent same-PatchSlot [out]", got_o, ref_o, 2e-2, 1.5e-2);
  }

  // ---------------------------------------------------------------------------
  // 1d. Steady-State Perf (dim=8192, width=4, state_len=3)
  // ---------------------------------------------------------------------------
  {
    CausalConv1dConfig cfg{};
    cfg.dim = 8192u; cfg.width = 4u; cfg.state_len = 3u; cfg.num_slots = 64u;
    cfg.apply_silu = true; cfg.weight_dtype = DType::FP32;

    auto d_w = dev.alloc_hbm(static_cast<size_t>(cfg.width) * cfg.dim * 4u, 256);
    auto d_b = dev.alloc_hbm(static_cast<size_t>(cfg.dim) * 4u, 256);
    auto d_st = dev.alloc_hbm(static_cast<size_t>(cfg.num_slots) * cfg.state_len * cfg.dim * 2u, 256);
    dev.memset_u32(d_w.dev_addr, 0x3E800000u, static_cast<size_t>(cfg.width) * cfg.dim * 4u);
    dev.memset_u32(d_b.dev_addr, 0u, static_cast<size_t>(cfg.dim) * 4u);
    dev.memset_u32(d_st.dev_addr, 0u, static_cast<size_t>(cfg.num_slots) * cfg.state_len * cfg.dim * 2u);

    for (uint32_t B : {1u, 16u, 64u}) {
      auto d_x = dev.alloc_hbm(static_cast<size_t>(B) * cfg.dim * 2u, 256);
      auto d_o = dev.alloc_hbm(static_cast<size_t>(B) * cfg.dim * 2u, 256);
      std::vector<int32_t> idx(B);
      for (uint32_t i = 0; i < B; ++i) idx[i] = static_cast<int32_t>(i);
      auto d_idx = dev.alloc_hbm(B * 4u, 256);
      dev.copy_h2d(d_idx.dev_addr, idx.data(), B * 4u);
      dev.memset_u32(d_x.dev_addr, 0x3F003F00u, static_cast<size_t>(B) * cfg.dim * 2u);

      stream.begin_capture();
      causal_conv1d_update(stream, cache, cfg, d_x.dev_addr, d_w.dev_addr, d_b.dev_addr,
                           d_idx.dev_addr, d_st.dev_addr, d_o.dev_addr, B);
      auto ex = stream.end_capture();
      for (int i = 0; i < 8; ++i) stream.launch(ex);
      stream.sync();
      constexpr int kIters = 100;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kIters; ++i) stream.launch(ex);
      stream.sync();
      const auto t1 = std::chrono::steady_clock::now();
      const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
      // Exact bytes: x(read) + out(write) + state(read+write) + w+bias(read)
      const double bytes =
          static_cast<double>(B) * cfg.dim * 2.0 * (2.0 + 2.0 * cfg.state_len) +
          static_cast<double>(cfg.width + 1u) * cfg.dim * 4.0;
      std::printf("    Perf conv1d_update  D=8192 W=4 B=%2u : %6.1f us (%.1f GB/s)\n",
                  B, us, (bytes / 1e9) / (us * 1e-6));
    }
    for (uint32_t T : {512u, 2048u}) {
      auto d_x = dev.alloc_hbm(static_cast<size_t>(T) * cfg.dim * 2u, 256);
      auto d_o = dev.alloc_hbm(static_cast<size_t>(T) * cfg.dim * 2u, 256);
      const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
      const int32_t sl = 0, hi = 0;
      auto d_qsl = dev.alloc_hbm(8, 256), d_sl = dev.alloc_hbm(4, 256), d_hi = dev.alloc_hbm(4, 256);
      dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
      dev.copy_h2d(d_sl.dev_addr, &sl, 4);
      dev.copy_h2d(d_hi.dev_addr, &hi, 4);
      dev.memset_u32(d_x.dev_addr, 0x3F003F00u, static_cast<size_t>(T) * cfg.dim * 2u);

      stream.begin_capture();
      causal_conv1d_prefill(stream, cache, cfg, d_x.dev_addr, d_w.dev_addr, d_b.dev_addr,
                            d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                            d_st.dev_addr, d_o.dev_addr, T, 1u);
      auto ex = stream.end_capture();
      for (int i = 0; i < 4; ++i) stream.launch(ex);
      stream.sync();
      constexpr int kIters = 50;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kIters; ++i) stream.launch(ex);
      stream.sync();
      const auto t1 = std::chrono::steady_clock::now();
      const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
      const double bytes = static_cast<double>(T) * cfg.dim * 4.0;
      std::printf("    Perf conv1d_prefill D=8192 W=4 T=%4u: %6.1f us (%.1f GB/s)\n",
                  T, us, (bytes / 1e9) / (us * 1e-6));
    }
  }
}

void ref_delta_rule_f64(const DeltaRuleConfig& cfg,
                        const std::vector<uint16_t>& q_bf16,
                        const std::vector<uint16_t>& k_bf16,
                        const std::vector<uint16_t>& v_bf16,
                        const std::vector<float>& log_decay,
                        const std::vector<float>& beta,
                        const std::vector<int32_t>& qsl,
                        const std::vector<int32_t>& cache_idx,
                        const std::vector<int32_t>& has_init,
                        std::vector<double>& state_f64,
                        std::vector<double>& out_f64,
                        uint32_t num_tokens, uint32_t batch_size) {
  const uint32_t Hk = cfg.num_k_heads;
  const uint32_t Hv = cfg.num_v_heads;
  const uint32_t K = cfg.head_k_dim;
  const uint32_t V = cfg.head_v_dim;
  const uint32_t gqa = Hv / Hk;
  const double q_scale = cfg.q_scale.has_value()
      ? static_cast<double>(*cfg.q_scale)
      : (1.0 / std::sqrt(static_cast<double>(K)));
  const bool perkey = (cfg.decay_mode == DeltaDecayMode::PerKey);
  out_f64.assign(static_cast<size_t>(num_tokens) * Hv * V, 0.0);

  for (uint32_t b = 0; b < batch_size; ++b) {
    const int32_t start = qsl[b];
    const int32_t end = qsl[b + 1u];
    const int32_t slot = cache_idx[b];
    const int32_t init = has_init[b];
    const bool valid_slot =
        (slot >= 0 && slot != cfg.pad_slot_id && static_cast<uint32_t>(slot) < cfg.num_slots);

    if (!valid_slot) {
      for (int32_t t = start; t < end; ++t) {
        for (uint32_t hv = 0; hv < Hv; ++hv) {
          for (uint32_t vr = 0; vr < V; ++vr) {
            out_f64[(static_cast<size_t>(t) * Hv + hv) * V + vr] = 0.0;
          }
        }
      }
      continue;
    }

    for (uint32_t hv = 0; hv < Hv; ++hv) {
      const uint32_t h_qk = hv / gqa;
      const size_t st_base = (static_cast<size_t>(slot) * Hv + hv) * V * K;
      std::vector<double> S(static_cast<size_t>(V) * K, 0.0);
      if (init != 0) {
        for (size_t i = 0; i < S.size(); ++i) S[i] = state_f64[st_base + i];
      }
      if (start >= end) {
        if (init == 0) {
          for (size_t i = 0; i < S.size(); ++i) state_f64[st_base + i] = 0.0;
        }
        continue;
      }

      std::vector<double> qv(K), kv(K), dec(K);
      for (int32_t t = start; t < end; ++t) {
        double sq = 0.0, sk = 0.0;
        for (uint32_t ki = 0; ki < K; ++ki) {
          qv[ki] = static_cast<double>(bf16_to_f32(q_bf16[(static_cast<size_t>(t) * Hk + h_qk) * K + ki]));
          kv[ki] = static_cast<double>(bf16_to_f32(k_bf16[(static_cast<size_t>(t) * Hk + h_qk) * K + ki]));
          sq += qv[ki] * qv[ki];
          sk += kv[ki] * kv[ki];
        }
        const double qm = cfg.l2_norm_qk ? (q_scale / std::sqrt(sq + 1e-6)) : q_scale;
        const double km = cfg.l2_norm_qk ? (1.0 / std::sqrt(sk + 1e-6)) : 1.0;
        for (uint32_t ki = 0; ki < K; ++ki) {
          qv[ki] *= qm;
          kv[ki] *= km;
        }
        if (perkey) {
          for (uint32_t ki = 0; ki < K; ++ki) {
            dec[ki] = std::exp(static_cast<double>(
                log_decay[(static_cast<size_t>(t) * Hv + hv) * K + ki]));
          }
        } else {
          const double d = std::exp(static_cast<double>(
              log_decay[static_cast<size_t>(t) * Hv + hv]));
          for (uint32_t ki = 0; ki < K; ++ki) dec[ki] = d;
        }
        const double bv = static_cast<double>(beta[static_cast<size_t>(t) * Hv + hv]);

        for (uint32_t vr = 0; vr < V; ++vr) {
          double pred = 0.0;
          for (uint32_t ki = 0; ki < K; ++ki) {
            S[static_cast<size_t>(vr) * K + ki] *= dec[ki];
            pred += S[static_cast<size_t>(vr) * K + ki] * kv[ki];
          }
          const double vv = static_cast<double>(
              bf16_to_f32(v_bf16[(static_cast<size_t>(t) * Hv + hv) * V + vr]));
          const double dl = (vv - pred) * bv;
          double ov = 0.0;
          for (uint32_t ki = 0; ki < K; ++ki) {
            S[static_cast<size_t>(vr) * K + ki] += dl * kv[ki];
            ov += S[static_cast<size_t>(vr) * K + ki] * qv[ki];
          }
          out_f64[(static_cast<size_t>(t) * Hv + hv) * V + vr] = ov;
        }
      }
      for (size_t i = 0; i < S.size(); ++i) state_f64[st_base + i] = S[i];
    }
  }
}

bool check_f32_vs_f64(const char* tag,
                      const std::vector<float>& got_f32,
                      const std::vector<double>& ref_f64,
                      double atol, double rtol,
                      const std::vector<uint8_t>* skip_nan_mask = nullptr) {
  if (got_f32.size() != ref_f64.size()) {
    fail_msg(tag, "size mismatch");
    return false;
  }
  double max_abs = 0.0, max_rel = 0.0;
  size_t bad_cnt = 0, first_bad = 0;
  double bad_got = 0.0, bad_ref = 0.0;
  for (size_t i = 0; i < got_f32.size(); ++i) {
    if (skip_nan_mask && (*skip_nan_mask)[i]) {
      uint32_t bits = 0;
      std::memcpy(&bits, &got_f32[i], 4u);
      if (bits != 0x7FC01234u) {
        if (bad_cnt == 0) { first_bad = i; bad_got = got_f32[i]; bad_ref = std::numeric_limits<double>::quiet_NaN(); }
        ++bad_cnt;
      }
      continue;
    }
    const double g = static_cast<double>(got_f32[i]);
    const double r = ref_f64[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      if (bad_cnt == 0) { first_bad = i; bad_got = g; bad_ref = r; }
      ++bad_cnt;
      continue;
    }
    const double ae = std::fabs(g - r);
    const double re = ae / std::max(std::fabs(r), 1e-12);
    max_abs = std::max(max_abs, ae);
    if (std::fabs(r) > atol) max_rel = std::max(max_rel, re);
    if (ae > atol + rtol * std::fabs(r)) {
      if (bad_cnt == 0) { first_bad = i; bad_got = g; bad_ref = r; }
      ++bad_cnt;
    }
  }
  if (bad_cnt > 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "bad=%zu first=%zu (got=%.6g ref=%.6g) max_abs=%.4g max_rel=%.4g",
                  bad_cnt, first_bad, bad_got, bad_ref, max_abs, max_rel);
    fail_msg(tag, buf);
    return false;
  }
  std::printf("    %-44s max_abs=%.4g max_rel=%.4g -> OK\n", tag, max_abs, max_rel);
  return true;
}

void run_delta_recurrent_tests(const Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n[2] Unified DeltaRule Recurrence (Scalar & PerKey decay)...\n");

  struct DeltaCase {
    const char* name;
    DeltaDecayMode mode;
    DType state_dt;
    uint32_t Hk, Hv, K, V;
    bool l2_norm;
    std::optional<float> q_scale;
  };
  const DeltaCase cases[] = {
      {"2a-1 Scalar   FP32  GQA(2->4) 128x128",  DeltaDecayMode::Scalar, DType::FP32, 2, 4, 128, 128, true,  std::nullopt},
      {"2a-2 Scalar   BF16  GQA(2->4) 128x128",  DeltaDecayMode::Scalar, DType::BF16, 2, 4, 128, 128, true,  std::nullopt},
      {"2a-3 PerKey   FP32  GQA(2->4) 128x128",  DeltaDecayMode::PerKey, DType::FP32, 2, 4, 128, 128, true,  std::nullopt},
      {"2a-4 PerKey   BF16  tail      64x70",    DeltaDecayMode::PerKey, DType::BF16, 2, 4,  64,  70, true,  std::nullopt},
      {"2b-1 Scalar   no-L2 q_scale=0.5 96x64",  DeltaDecayMode::Scalar, DType::FP32, 2, 2,  96,  64, false, 0.5f},
      {"2b-2 PerKey   explicit q_scale=0.0",     DeltaDecayMode::PerKey, DType::FP32, 2, 4, 128, 128, true,  0.0f},
  };

  for (const auto& tc : cases) {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = tc.Hk;
    cfg.num_v_heads = tc.Hv;
    cfg.head_k_dim = tc.K;
    cfg.head_v_dim = tc.V;
    cfg.num_slots = 8u;
    cfg.decay_mode = tc.mode;
    cfg.state_dtype = tc.state_dt;
    cfg.l2_norm_qk = tc.l2_norm;
    cfg.q_scale = tc.q_scale;
    cfg.pad_slot_id = 5;

    // 7 sequences: T=1 fast-path(init=1), T=9(init=0), pad(5), empty(init=0), empty(init=1),
    // T=1 fast-path(init=0), negative(-1), OOB(99)
    const std::vector<int32_t> qsl      = {0, 1, 10, 13, 13, 13, 14, 17, 19};
    const std::vector<int32_t> c_idx    = {1, 2,  5,  3,  4,  6, -1, 99};
    const std::vector<int32_t> has_init = {1, 0,  1,  0,  1,  0,  1,  1};
    const uint32_t batch = static_cast<uint32_t>(c_idx.size());
    const uint32_t T = static_cast<uint32_t>(qsl.back());
    const bool perkey = (cfg.decay_mode == DeltaDecayMode::PerKey);

    std::vector<uint16_t> h_q(static_cast<size_t>(T) * tc.Hk * tc.K);
    std::vector<uint16_t> h_k(static_cast<size_t>(T) * tc.Hk * tc.K);
    std::vector<uint16_t> h_v(static_cast<size_t>(T) * tc.Hv * tc.V);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(det_val(i, 101u, 1.0f));
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = f32_to_bf16(det_val(i, 203u, 1.0f));
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = f32_to_bf16(det_val(i, 307u, 1.0f));

    std::vector<float> h_decay(perkey ? (static_cast<size_t>(T) * tc.Hv * tc.K)
                                      : (static_cast<size_t>(T) * tc.Hv));
    std::vector<float> h_beta(static_cast<size_t>(T) * tc.Hv);
    for (size_t i = 0; i < h_decay.size(); ++i) h_decay[i] = -0.05f - std::fabs(det_val(i, 409u, 0.8f));
    for (size_t i = 0; i < h_beta.size(); ++i)  h_beta[i]  = 0.1f + std::fabs(det_val(i, 503u, 0.8f));

    const size_t st_elems = static_cast<size_t>(cfg.num_slots) * tc.Hv * tc.V * tc.K;
    std::vector<double> ref_state(st_elems, 0.0);
    std::vector<uint8_t> guard_mask(st_elems, 0u);
    std::vector<float> h_st_f32;
    std::vector<uint16_t> h_st_bf16;
    if (tc.state_dt == DType::FP32) h_st_f32.resize(st_elems);
    else                            h_st_bf16.resize(st_elems);

    for (uint32_t sl = 0; sl < cfg.num_slots; ++sl) {
      const bool is_guard = (sl == 0u || sl == 5u || sl == 7u);
      const size_t base = static_cast<size_t>(sl) * tc.Hv * tc.V * tc.K;
      const size_t span = static_cast<size_t>(tc.Hv) * tc.V * tc.K;
      for (size_t j = 0; j < span; ++j) {
        const size_t idx = base + j;
        if (is_guard) {
          guard_mask[idx] = 1u;
          if (tc.state_dt == DType::FP32) {
            uint32_t nan_bits = 0x7FC01234u;
            std::memcpy(&h_st_f32[idx], &nan_bits, 4u);
          } else {
            h_st_bf16[idx] = 0x7FC1u;
          }
        } else {
          const float v = det_val(idx, 607u, 0.5f);
          if (tc.state_dt == DType::FP32) {
            h_st_f32[idx] = v;
            ref_state[idx] = static_cast<double>(v);
          } else {
            uint16_t bv = f32_to_bf16(v);
            h_st_bf16[idx] = bv;
            ref_state[idx] = static_cast<double>(bf16_to_f32(bv));
          }
        }
      }
    }

    std::vector<double> ref_out;
    ref_delta_rule_f64(cfg, h_q, h_k, h_v, h_decay, h_beta, qsl, c_idx, has_init,
                       ref_state, ref_out, T, batch);

    auto d_q   = dev.alloc_hbm(h_q.size() * 2u, 256);
    auto d_k   = dev.alloc_hbm(h_k.size() * 2u, 256);
    auto d_v   = dev.alloc_hbm(h_v.size() * 2u, 256);
    auto d_dec = dev.alloc_hbm(h_decay.size() * 4u, 256);
    auto d_bet = dev.alloc_hbm(h_beta.size() * 4u, 256);
    auto d_qsl = dev.alloc_hbm(qsl.size() * 4u, 256);
    auto d_ci  = dev.alloc_hbm(c_idx.size() * 4u, 256);
    auto d_hi  = dev.alloc_hbm(has_init.size() * 4u, 256);
    const size_t st_bytes = st_elems * dtype_size(tc.state_dt);
    auto d_st  = dev.alloc_hbm(st_bytes, 256);
    auto d_out = dev.alloc_hbm(h_v.size() * 2u, 256);
    dev.copy_h2d(d_q.dev_addr, h_q.data(), h_q.size() * 2u);
    dev.copy_h2d(d_k.dev_addr, h_k.data(), h_k.size() * 2u);
    dev.copy_h2d(d_v.dev_addr, h_v.data(), h_v.size() * 2u);
    dev.copy_h2d(d_dec.dev_addr, h_decay.data(), h_decay.size() * 4u);
    dev.copy_h2d(d_bet.dev_addr, h_beta.data(), h_beta.size() * 4u);
    dev.copy_h2d(d_qsl.dev_addr, qsl.data(), qsl.size() * 4u);
    dev.copy_h2d(d_ci.dev_addr, c_idx.data(), c_idx.size() * 4u);
    dev.copy_h2d(d_hi.dev_addr, has_init.data(), has_init.size() * 4u);
    if (tc.state_dt == DType::FP32) dev.copy_h2d(d_st.dev_addr, h_st_f32.data(), st_bytes);
    else                            dev.copy_h2d(d_st.dev_addr, h_st_bf16.data(), st_bytes);
    dev.memset_u32(d_out.dev_addr, 0x7FC17FC1u, h_v.size() * 2u);

    delta_rule_recurrent(stream, cache, cfg,
                         d_q.dev_addr, d_k.dev_addr, d_v.dev_addr,
                         d_dec.dev_addr, d_bet.dev_addr,
                         d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                         d_st.dev_addr, d_out.dev_addr, T, batch);
    stream.sync();

    std::vector<uint16_t> got_out(h_v.size());
    dev.copy_d2h(got_out.data(), d_out.dev_addr, got_out.size() * 2u);
    if (tc.q_scale.has_value() && *tc.q_scale == 0.0f) {
      std::vector<uint16_t> zeros(got_out.size(), 0u);
      check_bf16_exact(tc.name, got_out, zeros);
    } else {
      const double atol_o = tc.l2_norm ? 1.5e-2 : 4e-2;
      check_bf16_vs_f64(tc.name, got_out, ref_out, atol_o, 1.5e-2);
    }

    const std::string st_tag = std::string(tc.name) + " [state+canary]";
    if (tc.state_dt == DType::FP32) {
      std::vector<float> got_st(st_elems);
      dev.copy_d2h(got_st.data(), d_st.dev_addr, st_bytes);
      check_f32_vs_f64(st_tag.c_str(), got_st, ref_state, 2e-4, 1e-3, &guard_mask);
    } else {
      std::vector<uint16_t> got_st(st_elems);
      dev.copy_d2h(got_st.data(), d_st.dev_addr, st_bytes);
      size_t canary_bad = 0;
      for (size_t i = 0; i < st_elems; ++i) {
        if (guard_mask[i]) {
          if (got_st[i] != 0x7FC1u) ++canary_bad;
          got_st[i] = 0u;
          ref_state[i] = 0.0;
        }
      }
      if (canary_bad != 0) fail_msg(st_tag.c_str(), "pad/guard slot canary corrupted!");
      else check_bf16_vs_f64(st_tag.c_str(), got_st, ref_state, 1.5e-2, 1.5e-2);
    }
  }

  // ---------------------------------------------------------------------------
  // 2b-3. Codegen delta_rule_prepare_gates at T=512, Hv=48 (non-256B row stride
  //       = 192 B, exercising 256B cacheline-safe row_mult=4 dispatch & softplus)
  // ---------------------------------------------------------------------------
  {
    constexpr uint32_t T = 512u, Hv = 48u;
    std::vector<float> ha(T * Hv), hb(T * Hv);
    std::vector<uint16_t> halog(Hv), hdtb(Hv);
    for (size_t i = 0; i < ha.size(); ++i) {
      ha[i] = det_val(i, 811u, 6.0f);
      hb[i] = det_val(i, 812u, 6.0f);
    }
    for (uint32_t h = 0; h < Hv; ++h) {
      halog[h] = f32_to_bf16(det_val(h, 813u, 4.0f));
      hdtb[h] = f32_to_bf16(det_val(h, 814u, 5.0f));
    }
    std::vector<double> ref_g(T * Hv), ref_b(T * Hv);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < Hv; ++h) {
        const double al = static_cast<double>(bf16_to_f32(halog[h]));
        const double db = static_cast<double>(bf16_to_f32(hdtb[h]));
        const double x = static_cast<double>(ha[t * Hv + h]) + db;
        const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
        ref_g[t * Hv + h] = -std::exp(al) * sp;
        const double bv = static_cast<double>(hb[t * Hv + h]);
        ref_b[t * Hv + h] = 1.0 / (1.0 + std::exp(-bv));
      }
    }
    auto d_a = dev.alloc_hbm(ha.size() * 4u, 256), d_b = dev.alloc_hbm(hb.size() * 4u, 256);
    auto d_al = dev.alloc_hbm(Hv * 2u, 256), d_db = dev.alloc_hbm(Hv * 2u, 256);
    auto d_g = dev.alloc_hbm(ha.size() * 4u, 256), d_bt = dev.alloc_hbm(hb.size() * 4u, 256);
    dev.copy_h2d(d_a.dev_addr, ha.data(), ha.size() * 4u);
    dev.copy_h2d(d_b.dev_addr, hb.data(), hb.size() * 4u);
    dev.copy_h2d(d_al.dev_addr, halog.data(), Hv * 2u);
    dev.copy_h2d(d_db.dev_addr, hdtb.data(), Hv * 2u);
    dev.memset_u32(d_g.dev_addr, 0x7FC01234u, ha.size() * 4u);
    dev.memset_u32(d_bt.dev_addr, 0x7FC01234u, hb.size() * 4u);
    delta_rule_prepare_gates(stream, cache, d_a.dev_addr, d_b.dev_addr,
                             d_al.dev_addr, d_db.dev_addr, d_g.dev_addr, d_bt.dev_addr,
                             T, Hv, DType::FP32, DType::BF16);
    stream.sync();
    std::vector<float> got_g(T * Hv), got_b(T * Hv);
    dev.copy_d2h(got_g.data(), d_g.dev_addr, ha.size() * 4u);
    dev.copy_d2h(got_b.data(), d_bt.dev_addr, hb.size() * 4u);
    check_f32_vs_f64("2b-3 delta_rule_prepare_gates T=512 Hv=48 [g]", got_g, ref_g, 1e-4, 2e-5);
    check_f32_vs_f64("2b-3 delta_rule_prepare_gates T=512 Hv=48 [beta]", got_b, ref_b, 1e-5, 2e-5);
  }

  // ---------------------------------------------------------------------------
  // 2c. Multi-step continuity + PatchSlot hot-patch (Scalar & PerKey):
  //     1-shot recurrent(9) vs recurrent(4,init=0) + recurrent(4,init=1) + decode(1,init=1)
  // ---------------------------------------------------------------------------
  for (DeltaDecayMode mode : {DeltaDecayMode::Scalar, DeltaDecayMode::PerKey}) {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 2u; cfg.num_v_heads = 4u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 4u; cfg.decay_mode = mode; cfg.state_dtype = DType::FP32;
    constexpr uint32_t T = 9u;
    const bool perkey = (mode == DeltaDecayMode::PerKey);

    std::vector<uint16_t> hq(T * 2u * 128u), hk(T * 2u * 128u), hv(T * 4u * 128u);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16(det_val(i, 701u, 1.0f));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16(det_val(i, 719u, 1.0f));
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(det_val(i, 733u, 1.0f));
    std::vector<float> hdec(perkey ? (T * 4u * 128u) : (T * 4u));
    std::vector<float> hbet(T * 4u);
    for (size_t i = 0; i < hdec.size(); ++i) hdec[i] = -0.1f - std::fabs(det_val(i, 751u, 0.5f));
    for (size_t i = 0; i < hbet.size(); ++i) hbet[i] = 0.2f + std::fabs(det_val(i, 769u, 0.6f));

    const size_t st_elems = static_cast<size_t>(cfg.num_slots) * 4u * 128u * 128u;
    auto d_q = dev.alloc_hbm(hq.size() * 2u, 256);
    auto d_k = dev.alloc_hbm(hk.size() * 2u, 256);
    auto d_v = dev.alloc_hbm(hv.size() * 2u, 256);
    auto d_dec = dev.alloc_hbm(hdec.size() * 4u, 256);
    auto d_bet = dev.alloc_hbm(hbet.size() * 4u, 256);
    auto d_stA = dev.alloc_hbm(st_elems * 4u, 256);
    auto d_stB = dev.alloc_hbm(st_elems * 4u, 256);
    auto d_oA  = dev.alloc_hbm(hv.size() * 2u, 256);
    auto d_oB  = dev.alloc_hbm(hv.size() * 2u, 256);
    dev.copy_h2d(d_q.dev_addr, hq.data(), hq.size() * 2u);
    dev.copy_h2d(d_k.dev_addr, hk.data(), hk.size() * 2u);
    dev.copy_h2d(d_v.dev_addr, hv.data(), hv.size() * 2u);
    dev.copy_h2d(d_dec.dev_addr, hdec.data(), hdec.size() * 4u);
    dev.copy_h2d(d_bet.dev_addr, hbet.data(), hbet.size() * 4u);
    dev.memset_u32(d_stA.dev_addr, 0u, st_elems * 4u);
    dev.memset_u32(d_stB.dev_addr, 0u, st_elems * 4u);

    auto d_q9 = dev.alloc_hbm(8, 256), d_q4 = dev.alloc_hbm(8, 256), d_q1 = dev.alloc_hbm(8, 256);
    auto d_sl = dev.alloc_hbm(4, 256), d_h0 = dev.alloc_hbm(4, 256), d_h1 = dev.alloc_hbm(4, 256);
    const int32_t q9[2] = {0, 9}, q4[2] = {0, 4}, q1[2] = {0, 1};
    const int32_t sl = 2, h0 = 0, h1 = 1;
    dev.copy_h2d(d_q9.dev_addr, q9, 8);
    dev.copy_h2d(d_q4.dev_addr, q4, 8);
    dev.copy_h2d(d_q1.dev_addr, q1, 8);
    dev.copy_h2d(d_sl.dev_addr, &sl, 4);
    dev.copy_h2d(d_h0.dev_addr, &h0, 4);
    dev.copy_h2d(d_h1.dev_addr, &h1, 4);

    // Path A: 1-shot 9 tokens
    delta_rule_recurrent(stream, cache, cfg,
                         d_q.dev_addr, d_k.dev_addr, d_v.dev_addr, d_dec.dev_addr, d_bet.dev_addr,
                         d_q9.dev_addr, d_sl.dev_addr, d_h0.dev_addr, d_stA.dev_addr, d_oA.dev_addr, 9u, 1u);

    // Path B: 4 (init=0) + 4 (init=1) + captured PatchSlot decode 1 (init=1)
    const size_t qk_tok_b = 2u * 128u * 2u;
    const size_t vo_tok_b = 4u * 128u * 2u;
    const size_t dec_tok_b = (perkey ? (4u * 128u) : 4u) * 4u;
    const size_t bet_tok_b = 4u * 4u;
    delta_rule_recurrent(stream, cache, cfg,
                         d_q.dev_addr, d_k.dev_addr, d_v.dev_addr, d_dec.dev_addr, d_bet.dev_addr,
                         d_q4.dev_addr, d_sl.dev_addr, d_h0.dev_addr, d_stB.dev_addr, d_oB.dev_addr, 4u, 1u);
    delta_rule_recurrent(stream, cache, cfg,
                         d_q.dev_addr + 4u * qk_tok_b, d_k.dev_addr + 4u * qk_tok_b,
                         d_v.dev_addr + 4u * vo_tok_b, d_dec.dev_addr + 4u * dec_tok_b,
                         d_bet.dev_addr + 4u * bet_tok_b,
                         d_q4.dev_addr, d_sl.dev_addr, d_h1.dev_addr, d_stB.dev_addr,
                         d_oB.dev_addr + 4u * vo_tok_b, 4u, 1u);

    stream.begin_capture();
    AddrRef pq = stream.param_addr(), pk = stream.param_addr(), pv = stream.param_addr();
    AddrRef pdec = stream.param_addr(), pbet = stream.param_addr();
    AddrRef pst = stream.param_addr(), pout = stream.param_addr();
    delta_rule_recurrent(stream, cache, cfg, pq, pk, pv, pdec, pbet,
                         d_q1.dev_addr, d_sl.dev_addr, d_h1.dev_addr, pst, pout, 1u, 1u);
    auto ex = stream.end_capture();
    ex.set_addr(pq, d_q.dev_addr + 8u * qk_tok_b);
    ex.set_addr(pk, d_k.dev_addr + 8u * qk_tok_b);
    ex.set_addr(pv, d_v.dev_addr + 8u * vo_tok_b);
    ex.set_addr(pdec, d_dec.dev_addr + 8u * dec_tok_b);
    ex.set_addr(pbet, d_bet.dev_addr + 8u * bet_tok_b);
    ex.set_addr(pst, d_stB.dev_addr);
    ex.set_addr(pout, d_oB.dev_addr + 8u * vo_tok_b);
    stream.launch(ex);
    stream.sync();

    std::vector<uint16_t> oA(hv.size()), oB(hv.size());
    std::vector<float> sA(st_elems), sB(st_elems);
    dev.copy_d2h(oA.data(), d_oA.dev_addr, oA.size() * 2u);
    dev.copy_d2h(oB.data(), d_oB.dev_addr, oB.size() * 2u);
    dev.copy_d2h(sA.data(), d_stA.dev_addr, st_elems * 4u);
    dev.copy_d2h(sB.data(), d_stB.dev_addr, st_elems * 4u);
    std::vector<double> oA_f64(oA.size()), sA_f64(sA.size());
    for (size_t i = 0; i < oA.size(); ++i) oA_f64[i] = static_cast<double>(bf16_to_f32(oA[i]));
    for (size_t i = 0; i < sA.size(); ++i) sA_f64[i] = static_cast<double>(sA[i]);
    check_bf16_vs_f64(perkey ? "2c-2 PerKey continuity 9 == 4+4+1(patch) [out]"
                             : "2c-1 Scalar continuity 9 == 4+4+1(patch) [out]",
                      oB, oA_f64, 1e-4, 1e-4);
    check_f32_vs_f64(perkey ? "2c-2 PerKey continuity 9 == 4+4+1(patch) [st]"
                            : "2c-1 Scalar continuity 9 == 4+4+1(patch) [st]",
                     sB, sA_f64, 1e-5, 1e-5);
  }

  // ---------------------------------------------------------------------------
  // 2c-3. DeltaRule Recurrent Same-Domain Partial-Overlap & Adjacency Guards
  // ---------------------------------------------------------------------------
  {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 2u; cfg.num_v_heads = 4u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 2u; cfg.decay_mode = DeltaDecayMode::Scalar; cfg.state_dtype = DType::FP32;
    constexpr uint32_t T = 4u, B = 1u;
    const size_t qk_n = static_cast<size_t>(T) * 2u * 128u;
    const size_t row_bytes = static_cast<size_t>(cfg.num_v_heads) * cfg.head_v_dim * 2u;
    const size_t vo_bytes = static_cast<size_t>(T) * row_bytes;
    const size_t gb_n = static_cast<size_t>(T) * cfg.num_v_heads;
    const size_t st_n = static_cast<size_t>(cfg.num_slots) * 4u * 128u * 128u;

    std::vector<uint16_t> hq(qk_n), hk(qk_n), hv(vo_bytes / 2u);
    std::vector<float> hdec(gb_n), hbet(gb_n);
    for (size_t i = 0; i < qk_n; ++i) {
      hq[i] = f32_to_bf16(det_val(i, 711u, 0.5f));
      hk[i] = f32_to_bf16(det_val(i, 712u, 0.5f));
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(det_val(i, 713u, 0.5f));
    for (size_t i = 0; i < gb_n; ++i) {
      hdec[i] = -0.08f;
      hbet[i] = 0.25f;
    }

    auto d_q = dev.alloc_hbm(qk_n * 2u, 256), d_k = dev.alloc_hbm(qk_n * 2u, 256);
    auto d_vo = dev.alloc_hbm(2u * vo_bytes, 256);
    auto d_dec = dev.alloc_hbm(gb_n * 4u, 256), d_bet = dev.alloc_hbm(gb_n * 4u, 256);
    auto d_st = dev.alloc_hbm(st_n * 4u, 256);
    const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
    const int32_t sl = 0, hi = 0;
    auto d_qsl = dev.alloc_hbm(8, 256), d_sl = dev.alloc_hbm(4, 256), d_hi = dev.alloc_hbm(4, 256);
    dev.copy_h2d(d_q.dev_addr, hq.data(), qk_n * 2u);
    dev.copy_h2d(d_k.dev_addr, hk.data(), qk_n * 2u);
    dev.copy_h2d(d_vo.dev_addr, hv.data(), vo_bytes);
    dev.copy_h2d(d_dec.dev_addr, hdec.data(), gb_n * 4u);
    dev.copy_h2d(d_bet.dev_addr, hbet.data(), gb_n * 4u);
    dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
    dev.copy_h2d(d_sl.dev_addr, &sl, 4);
    dev.copy_h2d(d_hi.dev_addr, &hi, 4);

    const bool rej_fix = expect_throws([&] {
      delta_rule_recurrent(stream, cache, cfg,
                           d_q.dev_addr, d_k.dev_addr, d_vo.dev_addr,
                           d_dec.dev_addr, d_bet.dev_addr,
                           d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                           d_st.dev_addr, d_vo.dev_addr + row_bytes, T, B);
    });
    stream.begin_capture();
    AddrRef pv = stream.param_addr();
    const bool rej_ps = expect_throws([&] {
      delta_rule_recurrent(stream, cache, cfg,
                           d_q.dev_addr, d_k.dev_addr, pv,
                           d_dec.dev_addr, d_bet.dev_addr,
                           d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                           d_st.dev_addr, pv + static_cast<int64_t>(row_bytes), T, B);
    });
    const bool clean_cap = (stream.captured_tpc_ops() == 0u);
    stream.abort_capture();
    if (!rej_fix || !rej_ps || !clean_cap) {
      fail_msg("2c-3 DeltaRecurrent partial-overlap",
               "fix=" + std::to_string(rej_fix) + " ps=" + std::to_string(rej_ps) +
               " clean_cap=" + std::to_string(clean_cap));
    } else {
      std::printf("    PASS %-44s fix+PatchSlot 1-row overlap rejected\n",
                  "2c-3 DeltaRecurrent partial-overlap");
    }

    std::vector<double> ref_st(st_n, 0.0), ref_out;
    ref_delta_rule_f64(cfg, hq, hk, hv, hdec, hbet, {0, static_cast<int32_t>(T)}, {0}, {0},
                       ref_st, ref_out, T, B);
    dev.memset_u32(d_st.dev_addr, 0u, st_n * 4u);
    dev.memset_u32(d_vo.dev_addr + vo_bytes, 0x7FC17FC1u, vo_bytes);
    stream.begin_capture();
    AddrRef padj = stream.param_addr();
    delta_rule_recurrent(stream, cache, cfg,
                         d_q.dev_addr, d_k.dev_addr, padj,
                         d_dec.dev_addr, d_bet.dev_addr,
                         d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                         d_st.dev_addr, padj + static_cast<int64_t>(vo_bytes), T, B);
    auto ex_adj = stream.end_capture();
    ex_adj.set_addr(padj, d_vo.dev_addr);
    stream.launch(ex_adj);
    stream.sync();
    std::vector<uint16_t> got_o(hv.size());
    dev.copy_d2h(got_o.data(), d_vo.dev_addr + vo_bytes, vo_bytes);
    check_bf16_vs_f64("2c-3 DeltaRecurrent adjacent PatchSlot [out]", got_o, ref_out, 1.5e-2, 1.5e-2);
  }

  // ---------------------------------------------------------------------------
  // 2d. Steady-State Decode Perf (Hk=16, Hv=32, K=128, V=128)
  // ---------------------------------------------------------------------------
  for (DeltaDecayMode mode : {DeltaDecayMode::Scalar, DeltaDecayMode::PerKey}) {
    for (DType st_dt : {DType::FP32, DType::BF16}) {
      DeltaRuleConfig cfg{};
      cfg.num_k_heads = 16u; cfg.num_v_heads = 32u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
      cfg.num_slots = 64u; cfg.decay_mode = mode; cfg.state_dtype = st_dt;
      const bool perkey = (mode == DeltaDecayMode::PerKey);
      const size_t st_elem_b = dtype_size(st_dt);
      auto d_st = dev.alloc_hbm(static_cast<size_t>(cfg.num_slots) * 32u * 128u * 128u * st_elem_b, 256);
      dev.memset_u32(d_st.dev_addr, 0u, static_cast<size_t>(cfg.num_slots) * 32u * 128u * 128u * st_elem_b);

      for (uint32_t B : {1u, 16u, 64u}) {
        auto d_q = dev.alloc_hbm(static_cast<size_t>(B) * 16u * 128u * 2u, 256);
        auto d_k = dev.alloc_hbm(static_cast<size_t>(B) * 16u * 128u * 2u, 256);
        auto d_v = dev.alloc_hbm(static_cast<size_t>(B) * 32u * 128u * 2u, 256);
        auto d_o = dev.alloc_hbm(static_cast<size_t>(B) * 32u * 128u * 2u, 256);
        auto d_dec = dev.alloc_hbm(static_cast<size_t>(B) * (perkey ? (32u * 128u) : 32u) * 4u, 256);
        auto d_bet = dev.alloc_hbm(static_cast<size_t>(B) * 32u * 4u, 256);
        std::vector<int32_t> qsl(B + 1u), ci(B), hi(B, 1);
        for (uint32_t i = 0; i <= B; ++i) qsl[i] = static_cast<int32_t>(i);
        for (uint32_t i = 0; i < B; ++i) ci[i] = static_cast<int32_t>(i);
        auto d_qsl = dev.alloc_hbm((B + 1u) * 4u, 256);
        auto d_ci  = dev.alloc_hbm(B * 4u, 256);
        auto d_hi  = dev.alloc_hbm(B * 4u, 256);
        dev.copy_h2d(d_qsl.dev_addr, qsl.data(), (B + 1u) * 4u);
        dev.copy_h2d(d_ci.dev_addr, ci.data(), B * 4u);
        dev.copy_h2d(d_hi.dev_addr, hi.data(), B * 4u);
        dev.memset_u32(d_q.dev_addr, 0x3F003F00u, static_cast<size_t>(B) * 16u * 128u * 2u);
        dev.memset_u32(d_k.dev_addr, 0x3F003F00u, static_cast<size_t>(B) * 16u * 128u * 2u);
        dev.memset_u32(d_v.dev_addr, 0x3F003F00u, static_cast<size_t>(B) * 32u * 128u * 2u);
        dev.memset_u32(d_dec.dev_addr, 0xBE000000u, static_cast<size_t>(B) * (perkey ? (32u * 128u) : 32u) * 4u);
        dev.memset_u32(d_bet.dev_addr, 0x3F000000u, static_cast<size_t>(B) * 32u * 4u);

        stream.begin_capture();
        delta_rule_recurrent(stream, cache, cfg,
                             d_q.dev_addr, d_k.dev_addr, d_v.dev_addr,
                             d_dec.dev_addr, d_bet.dev_addr,
                             d_qsl.dev_addr, d_ci.dev_addr, d_hi.dev_addr,
                             d_st.dev_addr, d_o.dev_addr, B, B);
        auto ex = stream.end_capture();
        for (int i = 0; i < 4; ++i) stream.launch(ex);
        stream.sync();
        constexpr int kIters = 50;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) stream.launch(ex);
        stream.sync();
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        const double state_bytes = static_cast<double>(B) * 32.0 * 128.0 * 128.0 * st_elem_b * 2.0;
        std::printf("    Perf delta_rec %-6s %-4s H=16/32 B=%2u: %7.1f us (%.1f GB/s state R+W)\n",
                    perkey ? "PerKey" : "Scalar", st_dt == DType::FP32 ? "FP32" : "BF16",
                    B, us, (state_bytes / 1e9) / (us * 1e-6));
      }
    }
  }
}

void run_delta_wy_prefill_tests(Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n[3] Scalar WY Chunked Prefill (C=64, 48 MiB SRAM + 2xMME)...\n");

  // ---------------------------------------------------------------------------
  // 3a. Varlen multi-seq (crossing C=64 boundaries, empty/pad/OOB slots,
  //     FP32 & BF16 state, partial K=64 V=70, l2_norm=false, q_scale=0.0f,
  //     and forced multi-chunk-stripe state handoff) vs FP64 reference!
  // ---------------------------------------------------------------------------
  struct WyCase {
    const char* name;
    uint32_t Hk, Hv, K, V;
    DType state_dtype;
    bool l2_norm;
    std::optional<float> q_scale;
    std::vector<uint32_t> seq_lens;
    std::vector<int32_t> slots;
    std::vector<int32_t> has_init;
    uint32_t num_slots;
    int32_t pad_slot_id;
    size_t sram_cap_bytes;
    double atol_out, rtol_out;
    double atol_st, rtol_st;
  };

  const std::vector<WyCase> cases = {
      // 3a-1: Multi-seq varlen crossing C=64 boundaries (T=225, 4 chunks), GQA(2->4), FP32 state,
      //       mixed init={0,1}, zero-len seqs (init=0 & init=1), pad_slot=5, neg/OOB slots!
      {"3a-1 Scalar WY varlen GQA(2->4) 128x128 FP32", 2, 4, 128, 128, DType::FP32, true,
       std::nullopt, {70, 15, 135, 0, 0, 5, 3, 2}, {2, 0, 4, 1, 6, 5, -1, 9},
       {0, 1, 1, 0, 1, 0, 0, 0}, 8, 5, kDefaultDataSramCapacityBytes, 0.025, 0.025, 0.025, 0.025},
      // 3a-2: Same multi-seq varlen with BF16 state
      {"3a-2 Scalar WY varlen GQA(2->4) 128x128 BF16", 2, 4, 128, 128, DType::BF16, true,
       std::nullopt, {70, 15, 135, 0, 5}, {2, 0, 4, 1, 5},
       {0, 1, 1, 0, 0}, 6, 5, kDefaultDataSramCapacityBytes, 0.04, 0.04, 0.04, 0.04},
      // 3a-3: Partial dims K=64, V=70 (non-multiple of 8 V, non-128 K), GQA(2->4)
      {"3a-3 Scalar WY partial K=64 V=70 FP32", 2, 4, 64, 70, DType::FP32, true,
       std::nullopt, {68, 12, 65}, {0, 2, 1}, {0, 1, 0}, 4, -1, kDefaultDataSramCapacityBytes,
       0.025, 0.025, 0.025, 0.025},
      // 3a-4: l2_norm=false with explicit custom q_scale=0.125f
      {"3a-4 Scalar WY l2_norm=false custom q_scale", 2, 2, 128, 128, DType::FP32, false,
       0.125f, {72, 10}, {1, 0}, {0, 1}, 3, -1, kDefaultDataSramCapacityBytes, 0.025, 0.025, 0.025, 0.025},
      // 3a-5: Explicit q_scale=0.0f -> out MUST be exact 0.0bf while ssm_state updates cleanly!
      {"3a-5 Scalar WY explicit q_scale=0.0f", 2, 4, 128, 128, DType::FP32, true,
       0.0f, {70, 19}, {0, 2}, {0, 1}, 4, -1, kDefaultDataSramCapacityBytes, 0.0, 0.0, 0.025, 0.025},
      // 3a-6: Forced 2D multi-chunk striping (sram_cap=768 KiB -> stripe_k=1, stripe_chunks=2,
      //       num_chunk_stripes=2) proving inter-chunk-stripe eff_init state handoff!
      {"3a-6 Scalar WY forced 2D chunk-striping FP32", 2, 4, 128, 128, DType::FP32, true,
       std::nullopt, {195, 30}, {1, 0}, {1, 0}, 3, -1, 768ull * 1024, 0.025, 0.025, 0.025, 0.025},
      // 3a-7: MME-Scan (B=1) partial dims K=64 V=70 with has_init=1 & untouched canary slots!
      {"3a-7 Scalar WY MME-Scan partial K=64 V=70 FP32", 2, 4, 64, 70, DType::FP32, true,
       std::nullopt, {145}, {1}, {1}, 3, 2, kDefaultDataSramCapacityBytes, 0.025, 0.025, 0.025, 0.025},
      // 3a-8: MME-Scan (B=1) forced multi-chunk-stripe (persistent SRAM state across stripes!)
      {"3a-8 Scalar WY MME-Scan multi-chunk-stripe FP32", 2, 4, 128, 128, DType::FP32, true,
       std::nullopt, {195}, {1}, {1}, 3, 2, 1600ull * 1024, 0.025, 0.025, 0.025, 0.025},
      // 3a-9: MME-Scan (B=1) pad_slot sentinel -> out exact 0, all canary state slots untouched!
      {"3a-9 Scalar WY MME-Scan pad_slot sentinel", 2, 4, 128, 128, DType::FP32, true,
       std::nullopt, {75}, {2}, {1}, 3, 2, kDefaultDataSramCapacityBytes, 0.0, 0.0, 0.0, 0.0},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = tc.Hk; cfg.num_v_heads = tc.Hv;
    cfg.head_k_dim = tc.K; cfg.head_v_dim = tc.V;
    cfg.num_slots = tc.num_slots;
    cfg.decay_mode = DeltaDecayMode::Scalar;
    cfg.state_dtype = tc.state_dtype;
    cfg.l2_norm_qk = tc.l2_norm;
    cfg.q_scale = tc.q_scale;
    cfg.pad_slot_id = tc.pad_slot_id;

    const uint32_t B = static_cast<uint32_t>(tc.seq_lens.size());
    std::vector<int32_t> qsl(B + 1u, 0);
    for (uint32_t b = 0; b < B; ++b) qsl[b + 1u] = qsl[b] + static_cast<int32_t>(tc.seq_lens[b]);
    const uint32_t T = static_cast<uint32_t>(qsl.back());

    const auto plan = DeltaRulePlan::plan(cfg, T, B, tc.sram_cap_bytes);
    if (ci == 5u && !(plan.num_chunk_stripes >= 2u && plan.num_head_stripes >= 2u)) {
      fail_msg(tc.name, "expected 2D (head >= 2, chunk >= 2) striping");
      continue;
    }
    if (ci == 6u && !plan.use_mme_scan) {
      fail_msg(tc.name, "expected MME-Scan for B=1 partial K=64 V=70");
      continue;
    }
    if (ci == 7u && !(plan.use_mme_scan && plan.num_chunk_stripes >= 2u && plan.num_head_stripes == 1u)) {
      fail_msg(tc.name, "expected MME-Scan multi-chunk-stripe (num_chunk_stripes >= 2)");
      continue;
    }
    if (ci == 8u && !plan.use_mme_scan) {
      fail_msg(tc.name, "expected MME-Scan for B=1 pad_slot sentinel");
      continue;
    }

    const size_t qk_elems = static_cast<size_t>(T) * tc.Hk * tc.K;
    const size_t vo_elems = static_cast<size_t>(T) * tc.Hv * tc.V;
    const size_t dec_elems = static_cast<size_t>(T) * tc.Hv;
    const size_t st_elems = static_cast<size_t>(tc.num_slots) * tc.Hv * tc.V * tc.K;

    std::vector<uint16_t> hq(qk_elems), hk(qk_elems), hv(vo_elems);
    std::vector<float> hdec(dec_elems), hbet(dec_elems);
    const float qk_scale_gen = tc.l2_norm ? 0.6f : 0.08f;
    for (size_t i = 0; i < qk_elems; ++i) {
      hq[i] = f32_to_bf16(det_val(i, 500u + static_cast<uint32_t>(ci) * 19u, qk_scale_gen));
      hk[i] = f32_to_bf16(det_val(i, 600u + static_cast<uint32_t>(ci) * 19u, qk_scale_gen));
    }
    for (size_t i = 0; i < vo_elems; ++i) {
      hv[i] = f32_to_bf16(det_val(i, 700u + static_cast<uint32_t>(ci) * 19u, 0.45f));
    }
    for (size_t i = 0; i < dec_elems; ++i) {
      hdec[i] = -0.02f - 0.08f * std::fabs(det_val(i, 800u + static_cast<uint32_t>(ci) * 19u, 1.0f));
      hbet[i] = 0.1f + 0.4f * std::fabs(det_val(i, 900u + static_cast<uint32_t>(ci) * 19u, 1.0f));
    }

    // Track touched slots vs untouched canary slots (NaN-filled).
    std::vector<bool> slot_touched(tc.num_slots, false);
    std::vector<bool> slot_needs_init(tc.num_slots, false);
    for (uint32_t b = 0; b < B; ++b) {
      const int32_t sl = tc.slots[b];
      if (sl >= 0 && sl != tc.pad_slot_id && static_cast<uint32_t>(sl) < tc.num_slots) {
        if (tc.seq_lens[b] > 0u || tc.has_init[b] == 0) slot_touched[sl] = true;
        if (tc.has_init[b] != 0) slot_needs_init[sl] = true;
      }
    }

    const bool st_f32 = (tc.state_dtype == DType::FP32);
    std::vector<float> hst_f32(st_f32 ? st_elems : 0u);
    std::vector<uint16_t> hst_bf16(st_f32 ? 0u : st_elems);
    std::vector<double> ref_st(st_elems, 0.0);
    std::vector<uint8_t> nan_mask(st_elems, 0u);

    const size_t per_slot = static_cast<size_t>(tc.Hv) * tc.V * tc.K;
    for (uint32_t sl = 0; sl < tc.num_slots; ++sl) {
      const bool canary = !slot_touched[sl] && !slot_needs_init[sl];
      for (size_t j = 0; j < per_slot; ++j) {
        const size_t idx = static_cast<size_t>(sl) * per_slot + j;
        if (canary) {
          nan_mask[idx] = 1u;
          if (st_f32) {
            const uint32_t pat = 0x7FC01234u;
            std::memcpy(&hst_f32[idx], &pat, 4u);
          } else {
            hst_bf16[idx] = 0x7FC1u;
          }
        } else {
          const float v0 = slot_needs_init[sl] ? det_val(idx, 1234u + static_cast<uint32_t>(ci), 0.15f)
                                               : 9.25f;  // overwritten when init==0
          if (st_f32) {
            hst_f32[idx] = v0;
            ref_st[idx] = static_cast<double>(v0);
          } else {
            const uint16_t b0 = f32_to_bf16(v0);
            hst_bf16[idx] = b0;
            ref_st[idx] = static_cast<double>(bf16_to_f32(b0));
          }
        }
      }
    }

    std::vector<double> ref_out;
    ref_delta_rule_f64(cfg, hq, hk, hv, hdec, hbet, qsl, tc.slots, tc.has_init,
                       ref_st, ref_out, T, B);

    auto d_q = dev.alloc_hbm(qk_elems * 2u, 256);
    auto d_k = dev.alloc_hbm(qk_elems * 2u, 256);
    auto d_v = dev.alloc_hbm(vo_elems * 2u, 256);
    auto d_dec = dev.alloc_hbm(dec_elems * 4u, 256);
    auto d_bet = dev.alloc_hbm(dec_elems * 4u, 256);
    auto d_qsl = dev.alloc_hbm((B + 1u) * 4u, 256);
    auto d_sl = dev.alloc_hbm(B * 4u, 256);
    auto d_hi = dev.alloc_hbm(B * 4u, 256);
    auto d_st = dev.alloc_hbm(st_elems * (st_f32 ? 4u : 2u), 256);
    auto d_out = dev.alloc_hbm(vo_elems * 2u, 256);

    dev.copy_h2d(d_q.dev_addr, hq.data(), qk_elems * 2u);
    dev.copy_h2d(d_k.dev_addr, hk.data(), qk_elems * 2u);
    dev.copy_h2d(d_v.dev_addr, hv.data(), vo_elems * 2u);
    dev.copy_h2d(d_dec.dev_addr, hdec.data(), dec_elems * 4u);
    dev.copy_h2d(d_bet.dev_addr, hbet.data(), dec_elems * 4u);
    dev.copy_h2d(d_qsl.dev_addr, qsl.data(), (B + 1u) * 4u);
    dev.copy_h2d(d_sl.dev_addr, tc.slots.data(), B * 4u);
    dev.copy_h2d(d_hi.dev_addr, tc.has_init.data(), B * 4u);
    if (st_f32) {
      dev.copy_h2d(d_st.dev_addr, hst_f32.data(), st_elems * 4u);
    } else {
      dev.copy_h2d(d_st.dev_addr, hst_bf16.data(), st_elems * 2u);
    }
    dev.memset_u32(d_out.dev_addr, 0x7FC17FC1u, vo_elems * 2u);

    SramArena sram = dev.sram_arena();
    delta_rule_prefill_wy(stream, cache, sram, plan,
                          d_q.dev_addr, d_k.dev_addr, d_v.dev_addr,
                          d_dec.dev_addr, d_bet.dev_addr,
                          d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                          d_st.dev_addr, d_out.dev_addr);
    stream.sync();

    std::vector<uint16_t> got_out(vo_elems);
    dev.copy_d2h(got_out.data(), d_out.dev_addr, vo_elems * 2u);
    if (tc.q_scale.has_value() && *tc.q_scale == 0.0f) {
      const std::vector<uint16_t> exact_zero(vo_elems, 0u);
      check_bf16_exact((std::string(tc.name) + " [out==0 exact]").c_str(), got_out, exact_zero);
    } else {
      check_bf16_vs_f64((std::string(tc.name) + " [out]").c_str(), got_out, ref_out,
                        tc.atol_out, tc.rtol_out);
    }

    if (st_f32) {
      std::vector<float> got_st(st_elems);
      dev.copy_d2h(got_st.data(), d_st.dev_addr, st_elems * 4u);
      check_f32_vs_f64((std::string(tc.name) + " [state+canary]").c_str(), got_st, ref_st,
                       tc.atol_st, tc.rtol_st, &nan_mask);
    } else {
      std::vector<uint16_t> got_st(st_elems);
      dev.copy_d2h(got_st.data(), d_st.dev_addr, st_elems * 2u);
      check_bf16_vs_f64((std::string(tc.name) + " [state+canary]").c_str(), got_st, ref_st,
                        tc.atol_st, tc.rtol_st, &nan_mask);
    }
  }

  // ---------------------------------------------------------------------------
  // 3b. MANDATORY Cross-Chunk-Boundary Equivalence Test:
  //     Same 140-token sequence (crosses C=64 twice at 64 & 128!):
  //       Path A: 1-shot delta_rule_prefill_wy(140, init=0)
  //       Path B: segmented delta_rule_prefill_wy(75, init=0)
  //                    -> delta_rule_prefill_wy(64, init=1)
  //                    -> delta_rule_recurrent(1, init=1)  [token 139 decode!]
  //     Verifies BOTH every token of `out` (including final decode token 139)
  //     AND every element of final `ssm_state` against FP64 AND against each other!
  // ---------------------------------------------------------------------------
  for (DType st_dt : {DType::FP32, DType::BF16}) {
    const bool st_f32 = (st_dt == DType::FP32);
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 2u; cfg.num_v_heads = 4u;
    cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 4u;
    cfg.decay_mode = DeltaDecayMode::Scalar;
    cfg.state_dtype = st_dt;
    constexpr uint32_t T = 140u, T1 = 75u, T2 = 64u, T3 = 1u;

    const size_t qk_tok_b = static_cast<size_t>(cfg.num_k_heads) * cfg.head_k_dim * 2u;
    const size_t vo_tok_b = static_cast<size_t>(cfg.num_v_heads) * cfg.head_v_dim * 2u;
    const size_t gb_tok_b = static_cast<size_t>(cfg.num_v_heads) * 4u;
    const size_t st_elems = static_cast<size_t>(cfg.num_slots) * cfg.num_v_heads * cfg.head_v_dim * cfg.head_k_dim;
    const size_t st_bytes = st_elems * (st_f32 ? 4u : 2u);

    std::vector<uint16_t> hq(T * cfg.num_k_heads * cfg.head_k_dim);
    std::vector<uint16_t> hk(hq.size()), hv(T * cfg.num_v_heads * cfg.head_v_dim);
    std::vector<float> hdec(T * cfg.num_v_heads), hbet(T * cfg.num_v_heads);
    for (size_t i = 0; i < hq.size(); ++i) {
      hq[i] = f32_to_bf16(det_val(i, 3101u, 0.55f));
      hk[i] = f32_to_bf16(det_val(i, 3201u, 0.55f));
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(det_val(i, 3301u, 0.45f));
    for (size_t i = 0; i < hdec.size(); ++i) {
      hdec[i] = -0.025f - 0.06f * std::fabs(det_val(i, 3401u, 1.0f));
      hbet[i] = 0.12f + 0.35f * std::fabs(det_val(i, 3501u, 1.0f));
    }

    std::vector<double> ref_st(st_elems, 0.0), ref_out;
    ref_delta_rule_f64(cfg, hq, hk, hv, hdec, hbet, {0, static_cast<int32_t>(T)}, {2}, {0},
                       ref_st, ref_out, T, 1u);

    auto d_q = dev.alloc_hbm(hq.size() * 2u, 256);
    auto d_k = dev.alloc_hbm(hk.size() * 2u, 256);
    auto d_v = dev.alloc_hbm(hv.size() * 2u, 256);
    auto d_dec = dev.alloc_hbm(hdec.size() * 4u, 256);
    auto d_bet = dev.alloc_hbm(hbet.size() * 4u, 256);
    auto d_stA = dev.alloc_hbm(st_bytes, 256), d_stB = dev.alloc_hbm(st_bytes, 256);
    auto d_oA = dev.alloc_hbm(hv.size() * 2u, 256), d_oB = dev.alloc_hbm(hv.size() * 2u, 256);
    dev.copy_h2d(d_q.dev_addr, hq.data(), hq.size() * 2u);
    dev.copy_h2d(d_k.dev_addr, hk.data(), hk.size() * 2u);
    dev.copy_h2d(d_v.dev_addr, hv.data(), hv.size() * 2u);
    dev.copy_h2d(d_dec.dev_addr, hdec.data(), hdec.size() * 4u);
    dev.copy_h2d(d_bet.dev_addr, hbet.data(), hbet.size() * 4u);
    dev.memset_u32(d_stA.dev_addr, 0u, st_bytes);
    dev.memset_u32(d_stB.dev_addr, 0u, st_bytes);
    dev.memset_u32(d_oA.dev_addr, 0x7FC17FC1u, hv.size() * 2u);
    dev.memset_u32(d_oB.dev_addr, 0x7FC17FC1u, hv.size() * 2u);

    const int32_t qA[2] = {0, static_cast<int32_t>(T)};
    const int32_t q1[2] = {0, static_cast<int32_t>(T1)};
    const int32_t q2[2] = {0, static_cast<int32_t>(T2)};
    const int32_t q3[2] = {0, static_cast<int32_t>(T3)};
    const int32_t sl = 2, h0 = 0, h1 = 1;
    auto d_qA = dev.alloc_hbm(8, 256), d_q1 = dev.alloc_hbm(8, 256), d_q2 = dev.alloc_hbm(8, 256), d_q3 = dev.alloc_hbm(8, 256);
    auto d_sl = dev.alloc_hbm(4, 256), d_h0 = dev.alloc_hbm(4, 256), d_h1 = dev.alloc_hbm(4, 256);
    dev.copy_h2d(d_qA.dev_addr, qA, 8); dev.copy_h2d(d_q1.dev_addr, q1, 8);
    dev.copy_h2d(d_q2.dev_addr, q2, 8); dev.copy_h2d(d_q3.dev_addr, q3, 8);
    dev.copy_h2d(d_sl.dev_addr, &sl, 4); dev.copy_h2d(d_h0.dev_addr, &h0, 4); dev.copy_h2d(d_h1.dev_addr, &h1, 4);

    SramArena sram = dev.sram_arena();
    const auto planA = DeltaRulePlan::plan(cfg, T, 1u);
    const auto planB1 = DeltaRulePlan::plan(cfg, T1, 1u);
    const auto planB2 = DeltaRulePlan::plan(cfg, T2, 1u);

    // Path A: 1-shot WY prefill(140, init=0)
    delta_rule_prefill_wy(stream, cache, sram, planA,
                          d_q.dev_addr, d_k.dev_addr, d_v.dev_addr,
                          d_dec.dev_addr, d_bet.dev_addr,
                          d_qA.dev_addr, d_sl.dev_addr, d_h0.dev_addr,
                          d_stA.dev_addr, d_oA.dev_addr);
    // Path B: WY(75, init=0) -> WY(64, init=1) -> Recurrent(1, init=1) — all unsynced on same Stream!
    delta_rule_prefill_wy(stream, cache, sram, planB1,
                          d_q.dev_addr, d_k.dev_addr, d_v.dev_addr,
                          d_dec.dev_addr, d_bet.dev_addr,
                          d_q1.dev_addr, d_sl.dev_addr, d_h0.dev_addr,
                          d_stB.dev_addr, d_oB.dev_addr);
    delta_rule_prefill_wy(stream, cache, sram, planB2,
                          d_q.dev_addr + T1 * qk_tok_b, d_k.dev_addr + T1 * qk_tok_b,
                          d_v.dev_addr + T1 * vo_tok_b, d_dec.dev_addr + T1 * gb_tok_b,
                          d_bet.dev_addr + T1 * gb_tok_b,
                          d_q2.dev_addr, d_sl.dev_addr, d_h1.dev_addr,
                          d_stB.dev_addr, d_oB.dev_addr + T1 * vo_tok_b);
    delta_rule_recurrent(stream, cache, cfg,
                         d_q.dev_addr + (T1 + T2) * qk_tok_b, d_k.dev_addr + (T1 + T2) * qk_tok_b,
                         d_v.dev_addr + (T1 + T2) * vo_tok_b, d_dec.dev_addr + (T1 + T2) * gb_tok_b,
                         d_bet.dev_addr + (T1 + T2) * gb_tok_b,
                         d_q3.dev_addr, d_sl.dev_addr, d_h1.dev_addr,
                         d_stB.dev_addr, d_oB.dev_addr + (T1 + T2) * vo_tok_b, T3, 1u);
    stream.sync();

    std::vector<uint16_t> oA(hv.size()), oB(hv.size());
    dev.copy_d2h(oA.data(), d_oA.dev_addr, oA.size() * 2u);
    dev.copy_d2h(oB.data(), d_oB.dev_addr, oB.size() * 2u);

    const double tol = st_f32 ? 0.025 : 0.04;
    const char* pfx = st_f32 ? "3b-1 Cross-chunk 140 == 75+64+1(rec) FP32"
                             : "3b-2 Cross-chunk 140 == 75+64+1(rec) BF16";
    check_bf16_vs_f64((std::string(pfx) + " [PathA out vs FP64]").c_str(), oA, ref_out, tol, tol);
    check_bf16_vs_f64((std::string(pfx) + " [PathB out vs FP64]").c_str(), oB, ref_out, tol, tol);

    std::vector<double> oA_f64(oA.size());
    for (size_t i = 0; i < oA.size(); ++i) oA_f64[i] = static_cast<double>(bf16_to_f32(oA[i]));
    check_bf16_vs_f64((std::string(pfx) + " [PathB vs PathA out]").c_str(), oB, oA_f64, tol, tol);

    if (st_f32) {
      std::vector<float> sA(st_elems), sB(st_elems);
      dev.copy_d2h(sA.data(), d_stA.dev_addr, st_bytes);
      dev.copy_d2h(sB.data(), d_stB.dev_addr, st_bytes);
      check_f32_vs_f64((std::string(pfx) + " [PathA state vs FP64]").c_str(), sA, ref_st, tol, tol);
      check_f32_vs_f64((std::string(pfx) + " [PathB state vs FP64]").c_str(), sB, ref_st, tol, tol);
      std::vector<double> sA_f64(st_elems);
      for (size_t i = 0; i < st_elems; ++i) sA_f64[i] = static_cast<double>(sA[i]);
      check_f32_vs_f64((std::string(pfx) + " [PathB vs PathA state]").c_str(), sB, sA_f64, tol, tol);
    } else {
      std::vector<uint16_t> sA(st_elems), sB(st_elems);
      dev.copy_d2h(sA.data(), d_stA.dev_addr, st_bytes);
      dev.copy_d2h(sB.data(), d_stB.dev_addr, st_bytes);
      check_bf16_vs_f64((std::string(pfx) + " [PathA state vs FP64]").c_str(), sA, ref_st, tol, tol);
      check_bf16_vs_f64((std::string(pfx) + " [PathB state vs FP64]").c_str(), sB, ref_st, tol, tol);
      std::vector<double> sA_f64(st_elems);
      for (size_t i = 0; i < st_elems; ++i) sA_f64[i] = static_cast<double>(bf16_to_f32(sA[i]));
      check_bf16_vs_f64((std::string(pfx) + " [PathB vs PathA state]").c_str(), sB, sA_f64, tol, tol);
    }
  }

  // ---------------------------------------------------------------------------
  // 3c. GraphExec Capture + PatchSlot Hot-Patch Replay (2 distinct buffers!)
  // ---------------------------------------------------------------------------
  {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 2u; cfg.num_v_heads = 4u;
    cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 2u;
    cfg.decay_mode = DeltaDecayMode::Scalar;
    cfg.state_dtype = DType::FP32;
    constexpr uint32_t T = 100u;
    const auto plan = DeltaRulePlan::plan(cfg, T, 1u);

    const size_t qk_n = static_cast<size_t>(T) * cfg.num_k_heads * cfg.head_k_dim;
    const size_t vo_n = static_cast<size_t>(T) * cfg.num_v_heads * cfg.head_v_dim;
    const size_t gb_n = static_cast<size_t>(T) * cfg.num_v_heads;
    const size_t st_n = static_cast<size_t>(cfg.num_slots) * cfg.num_v_heads * cfg.head_v_dim * cfg.head_k_dim;
    const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
    const int32_t sl = 1, hi = 0;
    auto d_qsl = dev.alloc_hbm(8, 256), d_sl = dev.alloc_hbm(4, 256), d_hi = dev.alloc_hbm(4, 256);
    dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
    dev.copy_h2d(d_sl.dev_addr, &sl, 4);
    dev.copy_h2d(d_hi.dev_addr, &hi, 4);

    SramArena sram = dev.sram_arena();
    stream.begin_capture();
    AddrRef pq = stream.param_addr(), pk = stream.param_addr(), pv = stream.param_addr();
    AddrRef pdec = stream.param_addr(), pbet = stream.param_addr();
    AddrRef pst = stream.param_addr(), pout = stream.param_addr();
    delta_rule_prefill_wy(stream, cache, sram, plan,
                          pq, pk, pv, pdec, pbet,
                          d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr, pst, pout);
    auto ex = stream.end_capture();
    if (ex.num_tpc_ops() != plan.total_tpc_ops || ex.num_mme_ops() != plan.total_mme_ops) {
      fail_msg("3c-0 WY plan op-count exactness",
               "got tpc=" + std::to_string(ex.num_tpc_ops()) + "/" + std::to_string(plan.total_tpc_ops) +
               " mme=" + std::to_string(ex.num_mme_ops()) + "/" + std::to_string(plan.total_mme_ops));
    }

    for (uint32_t run = 0; run < 2u; ++run) {
      std::vector<uint16_t> hq(qk_n), hk(qk_n), hv(vo_n);
      std::vector<float> hdec(gb_n), hbet(gb_n);
      for (size_t i = 0; i < qk_n; ++i) {
        hq[i] = f32_to_bf16(det_val(i, 4100u + run * 97u, 0.5f));
        hk[i] = f32_to_bf16(det_val(i, 4200u + run * 97u, 0.5f));
      }
      for (size_t i = 0; i < vo_n; ++i) hv[i] = f32_to_bf16(det_val(i, 4300u + run * 97u, 0.45f));
      for (size_t i = 0; i < gb_n; ++i) {
        hdec[i] = -0.03f - 0.05f * std::fabs(det_val(i, 4400u + run * 97u, 1.0f));
        hbet[i] = 0.15f + 0.30f * std::fabs(det_val(i, 4500u + run * 97u, 1.0f));
      }
      std::vector<double> ref_st(st_n, 0.0), ref_out;
      ref_delta_rule_f64(cfg, hq, hk, hv, hdec, hbet, {0, static_cast<int32_t>(T)}, {1}, {0},
                         ref_st, ref_out, T, 1u);

      auto d_q = dev.alloc_hbm(qk_n * 2u, 256), d_k = dev.alloc_hbm(qk_n * 2u, 256);
      auto d_v = dev.alloc_hbm(vo_n * 2u, 256), d_o = dev.alloc_hbm(vo_n * 2u, 256);
      auto d_dec = dev.alloc_hbm(gb_n * 4u, 256), d_bet = dev.alloc_hbm(gb_n * 4u, 256);
      auto d_st = dev.alloc_hbm(st_n * 4u, 256);
      dev.copy_h2d(d_q.dev_addr, hq.data(), qk_n * 2u);
      dev.copy_h2d(d_k.dev_addr, hk.data(), qk_n * 2u);
      dev.copy_h2d(d_v.dev_addr, hv.data(), vo_n * 2u);
      dev.copy_h2d(d_dec.dev_addr, hdec.data(), gb_n * 4u);
      dev.copy_h2d(d_bet.dev_addr, hbet.data(), gb_n * 4u);
      dev.memset_u32(d_st.dev_addr, 0u, st_n * 4u);
      dev.memset_u32(d_o.dev_addr, 0x7FC17FC1u, vo_n * 2u);

      ex.set_addr(pq, d_q.dev_addr); ex.set_addr(pk, d_k.dev_addr);
      ex.set_addr(pv, d_v.dev_addr); ex.set_addr(pdec, d_dec.dev_addr);
      ex.set_addr(pbet, d_bet.dev_addr); ex.set_addr(pst, d_st.dev_addr);
      ex.set_addr(pout, d_o.dev_addr);
      stream.launch(ex);
      stream.sync();

      std::vector<uint16_t> got_o(vo_n);
      std::vector<float> got_st(st_n);
      dev.copy_d2h(got_o.data(), d_o.dev_addr, vo_n * 2u);
      dev.copy_d2h(got_st.data(), d_st.dev_addr, st_n * 4u);
      check_bf16_vs_f64(run == 0 ? "3c-1 WY GraphExec PatchSlot run0 [out]"
                                 : "3c-2 WY GraphExec PatchSlot run1 [out]",
                        got_o, ref_out, 0.025, 0.025);
      check_f32_vs_f64(run == 0 ? "3c-1 WY GraphExec PatchSlot run0 [state]"
                                : "3c-2 WY GraphExec PatchSlot run1 [state]",
                       got_st, ref_st, 0.025, 0.025);
    }
  }

  // ---------------------------------------------------------------------------
  // 3c-3. DeltaRule WY Same-Domain Partial-Overlap Rejection & Adjacency Pass
  // ---------------------------------------------------------------------------
  {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 2u; cfg.num_v_heads = 4u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 2u; cfg.decay_mode = DeltaDecayMode::Scalar; cfg.state_dtype = DType::FP32;
    constexpr uint32_t T = 64u, B = 1u;
    const auto plan = DeltaRulePlan::plan(cfg, T, B);
    const size_t qk_n = static_cast<size_t>(T) * 2u * 128u;
    const size_t row_bytes = static_cast<size_t>(cfg.num_v_heads) * cfg.head_v_dim * 2u;
    const size_t vo_bytes = static_cast<size_t>(T) * row_bytes;
    const size_t gb_n = static_cast<size_t>(T) * cfg.num_v_heads;
    const size_t st_n = static_cast<size_t>(cfg.num_slots) * 4u * 128u * 128u;

    std::vector<uint16_t> hq(qk_n), hk(qk_n), hv(vo_bytes / 2u);
    std::vector<float> hdec(gb_n), hbet(gb_n);
    for (size_t i = 0; i < qk_n; ++i) {
      hq[i] = f32_to_bf16(det_val(i, 731u, 0.5f));
      hk[i] = f32_to_bf16(det_val(i, 732u, 0.5f));
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(det_val(i, 733u, 0.45f));
    for (size_t i = 0; i < gb_n; ++i) { hdec[i] = -0.05f; hbet[i] = 0.25f; }

    auto d_q = dev.alloc_hbm(qk_n * 2u, 256), d_k = dev.alloc_hbm(qk_n * 2u, 256);
    auto d_vo = dev.alloc_hbm(2u * vo_bytes, 256);
    auto d_dec = dev.alloc_hbm(gb_n * 4u, 256), d_bet = dev.alloc_hbm(gb_n * 4u, 256);
    auto d_st = dev.alloc_hbm(st_n * 4u, 256);
    const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
    const int32_t sl = 0, hi = 0;
    auto d_qsl = dev.alloc_hbm(8, 256), d_sl = dev.alloc_hbm(4, 256), d_hi = dev.alloc_hbm(4, 256);
    dev.copy_h2d(d_q.dev_addr, hq.data(), qk_n * 2u);
    dev.copy_h2d(d_k.dev_addr, hk.data(), qk_n * 2u);
    dev.copy_h2d(d_vo.dev_addr, hv.data(), vo_bytes);
    dev.copy_h2d(d_dec.dev_addr, hdec.data(), gb_n * 4u);
    dev.copy_h2d(d_bet.dev_addr, hbet.data(), gb_n * 4u);
    dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
    dev.copy_h2d(d_sl.dev_addr, &sl, 4);
    dev.copy_h2d(d_hi.dev_addr, &hi, 4);

    SramArena sram = dev.sram_arena();
    const bool rej_fix = expect_throws([&] {
      delta_rule_prefill_wy(stream, cache, sram, plan,
                            d_q.dev_addr, d_k.dev_addr, d_vo.dev_addr,
                            d_dec.dev_addr, d_bet.dev_addr,
                            d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                            d_st.dev_addr, d_vo.dev_addr + row_bytes);
    });
    const bool sram_clean_fix = (sram.used() == 0u);
    stream.begin_capture();
    AddrRef pv = stream.param_addr();
    const bool rej_ps = expect_throws([&] {
      delta_rule_prefill_wy(stream, cache, sram, plan,
                            d_q.dev_addr, d_k.dev_addr, pv,
                            d_dec.dev_addr, d_bet.dev_addr,
                            d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                            d_st.dev_addr, pv + static_cast<int64_t>(row_bytes));
    });
    const bool clean_cap =
        (stream.captured_tpc_ops() == 0u && stream.captured_mme_ops() == 0u && sram.used() == 0u);
    stream.abort_capture();
    if (!rej_fix || !sram_clean_fix || !rej_ps || !clean_cap) {
      fail_msg("3c-3 DeltaWY partial-overlap",
               "fix=" + std::to_string(rej_fix) + " ps=" + std::to_string(rej_ps) +
               " clean=" + std::to_string(sram_clean_fix && clean_cap));
    } else {
      std::printf("    PASS %-44s fix+PatchSlot 1-row overlap rejected\n",
                  "3c-3 DeltaWY partial-overlap");
    }

    std::vector<double> ref_st(st_n, 0.0), ref_out;
    ref_delta_rule_f64(cfg, hq, hk, hv, hdec, hbet, {0, static_cast<int32_t>(T)}, {0}, {0},
                       ref_st, ref_out, T, B);
    dev.memset_u32(d_st.dev_addr, 0u, st_n * 4u);
    dev.memset_u32(d_vo.dev_addr + vo_bytes, 0x7FC17FC1u, vo_bytes);
    stream.begin_capture();
    AddrRef padj = stream.param_addr();
    delta_rule_prefill_wy(stream, cache, sram, plan,
                          d_q.dev_addr, d_k.dev_addr, padj,
                          d_dec.dev_addr, d_bet.dev_addr,
                          d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                          d_st.dev_addr, padj + static_cast<int64_t>(vo_bytes));
    auto ex_adj = stream.end_capture();
    ex_adj.set_addr(padj, d_vo.dev_addr);
    stream.launch(ex_adj);
    stream.sync();
    std::vector<uint16_t> got_o(hv.size());
    dev.copy_d2h(got_o.data(), d_vo.dev_addr + vo_bytes, vo_bytes);
    check_bf16_vs_f64("3c-3 DeltaWY adjacent PatchSlot [out]", got_o, ref_out, 0.025, 0.025);
  }

  // ---------------------------------------------------------------------------
  // 3c-4. DeltaRule WY Pre-Flight Capture Virtual SOB Budget Guard (TPC & MME)
  //       Over-budget call MUST throw BEFORE recording any op (leaving BOTH counters untouched).
  // ---------------------------------------------------------------------------
  {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 16u; cfg.num_v_heads = 32u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 1u; cfg.decay_mode = DeltaDecayMode::Scalar; cfg.state_dtype = DType::FP32;
    constexpr uint32_t T = 512u;
    const auto plan = DeltaRulePlan::plan(cfg, T, 1u);  // 20 TPC ops, 47 MME ops

    // Use valid distinct non-overlapping fixed addresses (capture is aborted, never launched).
    const uint64_t base = 0x1000000000ull;
    const AddrRef aq{base + 0x00000000ull};
    const AddrRef ak{base + 0x01000000ull};
    const AddrRef av{base + 0x02000000ull};
    const AddrRef adec{base + 0x04000000ull};
    const AddrRef abet{base + 0x05000000ull};
    const AddrRef aqsl{base + 0x06000000ull};
    const AddrRef acid{base + 0x06001000ull};
    const AddrRef aini{base + 0x06002000ull};
    const AddrRef assm{base + 0x08000000ull};
    const AddrRef aout{base + 0x0C000000ull};

    // Tiny conv1d op (1 TPC op each) & tiny GEMM (used to fill capture to near-limit).
    CausalConv1dConfig ccfg{};
    ccfg.dim = 128u; ccfg.width = 4u; ccfg.state_len = 3u; ccfg.num_slots = 1u;
    ccfg.apply_silu = false; ccfg.weight_dtype = DType::FP32;
    GemmParams filler_gemm{};
    filler_gemm.addr_a = aq; filler_gemm.addr_b = ak; filler_gemm.addr_c = aout;
    filler_gemm.M = 64u; filler_gemm.N = 64u; filler_gemm.K = 64u; filler_gemm.batch = 1u;
    filler_gemm.dtype_in = DType::BF16; filler_gemm.dtype_out = DType::FP32;

    auto expect_budget_error = [](auto&& fn) {
      try {
        fn();
        return false;
      } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("budget") != std::string::npos;
      } catch (...) {
        return false;
      }
    };

    SramArena sram = dev.sram_arena();

    // (a) Single over-budget DeltaRulePlan (total_mme_ops > kMaxGraphMmeOps or total_tpc_ops > kMaxGraphTpcOps)
    //     MUST still throw fail-fast BEFORE recording any op (leaving BOTH counters & SRAM untouched).
    DeltaRulePlan over_tpc_plan = plan;
    over_tpc_plan.total_tpc_ops = kMaxGraphTpcOps + 1u;
    DeltaRulePlan over_mme_plan = plan;
    over_mme_plan.total_mme_ops = kMaxGraphMmeOps + 1u;

    stream.begin_capture();
    stream.gemm(filler_gemm);
    causal_conv1d_update(stream, cache, ccfg, aq, ak, AddrRef{}, acid, assm, aout, 1u);
    const size_t tpc_before_a = stream.captured_tpc_ops();
    const size_t mme_before_a = stream.captured_mme_ops();
    const bool threw_tpc = expect_budget_error([&] {
      delta_rule_prefill_wy(stream, cache, sram, over_tpc_plan,
                            aq, ak, av, adec, abet, aqsl, acid, aini, assm, aout);
    });
    const bool threw_mme = expect_budget_error([&] {
      delta_rule_prefill_wy(stream, cache, sram, over_mme_plan,
                            aq, ak, av, adec, abet, aqsl, acid, aini, assm, aout);
    });
    const bool untouched_a = (stream.captured_tpc_ops() == tpc_before_a) &&
                             (stream.captured_mme_ops() == mme_before_a) &&
                             (tpc_before_a == 1u) && (mme_before_a > 0u) &&
                             (sram.used() == 0u);
    stream.abort_capture();

    // (b) Deep-model auto-segmentation: pre-fill 1004 TPC ops -> remaining headroom (19) < 20.
    //     Graph transparently seals Compute segment 0 and records DeltaRule WY atomically
    //     into Compute segment 1 (total_tpc = 1004 + 20 = 1024 > kMaxGraphTpcOps)!
    stream.begin_capture();
    stream.gemm(filler_gemm);
    const size_t fill_tpc = kMaxGraphTpcOps - plan.total_tpc_ops + 1u;  // 1004
    for (size_t i = 0; i < fill_tpc; ++i) {
      causal_conv1d_update(stream, cache, ccfg, aq, ak, AddrRef{}, acid, assm, aout, 1u);
    }
    const size_t tpc_before_b = stream.captured_tpc_ops();
    const size_t mme_before_b = stream.captured_mme_ops();
    bool auto_seg_ok = false;
    try {
      delta_rule_prefill_wy(stream, cache, sram, plan,
                            aq, ak, av, adec, abet, aqsl, acid, aini, assm, aout);
      auto_seg_ok = (stream.captured_tpc_ops() == tpc_before_b + plan.total_tpc_ops) &&
                    (stream.captured_mme_ops() == mme_before_b + plan.total_mme_ops) &&
                    (sram.used() == 0u);
    } catch (...) {
      auto_seg_ok = false;
    }
    stream.abort_capture();

    if (!threw_tpc || !threw_mme || !untouched_a || !auto_seg_ok) {
      fail_msg("3c-4 DeltaWY pre-flight capture budget & auto-seg",
               "tpc_threw=" + std::to_string(threw_tpc) +
               " mme_threw=" + std::to_string(threw_mme) +
               " untouched=" + std::to_string(untouched_a) +
               " auto_seg_ok=" + std::to_string(auto_seg_ok));
    } else {
      std::printf("    PASS %-44s single-op reject + auto-seg (%zu+%zu TPC)\n",
                  "3c-4 DeltaWY capture budget & auto-seg",
                  tpc_before_b, plan.total_tpc_ops);
    }
  }

  // ---------------------------------------------------------------------------
  // 3c-5. DeltaRule WY Distinct-PatchSlot Late-Bound Aliasing Guard (Single & Multi-Stripe)
  //       Verifies launch() rejects overlapping pout/pssm and multi-stripe pout/pv across
  //       distinct PatchSlots despite SRAM SOB serialization, and recovers cleanly when
  //       disjoint buffers are bound on the SAME GraphExec!
  // ---------------------------------------------------------------------------
  {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 2u; cfg.num_v_heads = 4u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 2u; cfg.decay_mode = DeltaDecayMode::Scalar; cfg.state_dtype = DType::FP32;
    constexpr uint32_t T = 128u, B = 1u;
    // Tight SRAM budget forces 2 chunk stripes (num_chunk_stripes == 2) in MME-Scan mode!
    const auto plan_1c = DeltaRulePlan::plan(cfg, 64u, B);
    const auto plan_ms = DeltaRulePlan::plan(cfg, T, B, plan_1c.sram_workspace_bytes + 4096u);
    if (!plan_ms.use_mme_scan || plan_ms.num_chunk_stripes < 2u) {
      fail_msg("3c-5 DeltaWY distinct-PatchSlot setup",
               "expected multi-chunk-stripe MME-Scan plan");
    }

    const size_t qk_n = static_cast<size_t>(T) * 2u * 128u;
    const size_t row_bytes = static_cast<size_t>(cfg.num_v_heads) * cfg.head_v_dim * 2u;
    const size_t vo_bytes = static_cast<size_t>(T) * row_bytes;
    const size_t gb_n = static_cast<size_t>(T) * cfg.num_v_heads;
    const size_t st_n = static_cast<size_t>(cfg.num_slots) * 4u * 128u * 128u;

    std::vector<uint16_t> hq(qk_n), hk(qk_n), hv(vo_bytes / 2u);
    std::vector<float> hdec(gb_n), hbet(gb_n);
    for (size_t i = 0; i < qk_n; ++i) {
      hq[i] = f32_to_bf16(det_val(i, 761u, 0.5f));
      hk[i] = f32_to_bf16(det_val(i, 762u, 0.5f));
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(det_val(i, 763u, 0.45f));
    for (size_t i = 0; i < gb_n; ++i) { hdec[i] = -0.05f; hbet[i] = 0.25f; }

    auto d_q = dev.alloc_hbm(qk_n * 2u, 256), d_k = dev.alloc_hbm(qk_n * 2u, 256);
    auto d_v = dev.alloc_hbm(vo_bytes + row_bytes, 256);
    auto d_o = dev.alloc_hbm(vo_bytes, 256);
    auto d_dec = dev.alloc_hbm(gb_n * 4u, 256), d_bet = dev.alloc_hbm(gb_n * 4u, 256);
    auto d_st = dev.alloc_hbm(st_n * 4u, 256);
    const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
    const int32_t sl = 0, hi = 0;
    auto d_qsl = dev.alloc_hbm(8, 256), d_sl = dev.alloc_hbm(4, 256), d_hi = dev.alloc_hbm(4, 256);
    dev.copy_h2d(d_q.dev_addr, hq.data(), qk_n * 2u);
    dev.copy_h2d(d_k.dev_addr, hk.data(), qk_n * 2u);
    dev.copy_h2d(d_v.dev_addr, hv.data(), vo_bytes);
    dev.copy_h2d(d_dec.dev_addr, hdec.data(), gb_n * 4u);
    dev.copy_h2d(d_bet.dev_addr, hbet.data(), gb_n * 4u);
    dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
    dev.copy_h2d(d_sl.dev_addr, &sl, 4);
    dev.copy_h2d(d_hi.dev_addr, &hi, 4);

    SramArena sram = dev.sram_arena();
    stream.begin_capture();
    AddrRef pq = stream.param_addr(), pk = stream.param_addr(), pv = stream.param_addr();
    AddrRef pdec = stream.param_addr(), pbet = stream.param_addr();
    AddrRef pssm = stream.param_addr(), pout = stream.param_addr();
    delta_rule_prefill_wy(stream, cache, sram, plan_ms,
                          pq, pk, pv, pdec, pbet,
                          d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr, pssm, pout);
    auto ex = stream.end_capture();

    ex.set_addr(pq, d_q.dev_addr);
    ex.set_addr(pk, d_k.dev_addr);
    ex.set_addr(pv, d_v.dev_addr);
    ex.set_addr(pdec, d_dec.dev_addr);
    ex.set_addr(pbet, d_bet.dev_addr);

    // (a) Distinct PatchSlots bound to overlapping pout == pssm -> MUST throw at launch()!
    ex.set_addr(pssm, d_st.dev_addr);
    ex.set_addr(pout, d_st.dev_addr);
    const bool rej_out_ssm = expect_throws([&] { stream.launch(ex); });

    // (b) Distinct PatchSlots bound to overlapping multi-stripe pout == pv + row_bytes -> MUST throw!
    ex.set_addr(pssm, d_st.dev_addr);
    ex.set_addr(pout, d_v.dev_addr + row_bytes);
    const bool rej_out_v = expect_throws([&] { stream.launch(ex); });

    if (!rej_out_ssm || !rej_out_v) {
      fail_msg("3c-5 DeltaWY distinct-PatchSlot late alias",
               "out_ssm=" + std::to_string(rej_out_ssm) +
               " out_v=" + std::to_string(rej_out_v));
    } else {
      std::printf("    PASS %-44s pout/pssm & multi-stripe pout/pv rejected at launch\n",
                  "3c-5 DeltaWY distinct-PatchSlot late alias");
    }

    // (c) Re-bind disjoint buffers on the SAME GraphExec -> MUST execute cleanly & match FP64!
    std::vector<double> ref_st(st_n, 0.0), ref_out;
    ref_delta_rule_f64(cfg, hq, hk, hv, hdec, hbet, {0, static_cast<int32_t>(T)}, {0}, {0},
                       ref_st, ref_out, T, B);
    dev.memset_u32(d_st.dev_addr, 0u, st_n * 4u);
    dev.memset_u32(d_o.dev_addr, 0x7FC17FC1u, vo_bytes);
    ex.set_addr(pssm, d_st.dev_addr);
    ex.set_addr(pout, d_o.dev_addr);
    stream.launch(ex);
    stream.sync();
    std::vector<uint16_t> got_o(hv.size());
    std::vector<float> got_st(st_n);
    dev.copy_d2h(got_o.data(), d_o.dev_addr, vo_bytes);
    dev.copy_d2h(got_st.data(), d_st.dev_addr, st_n * 4u);
    check_bf16_vs_f64("3c-5 DeltaWY recovery after alias reject [out]", got_o, ref_out, 0.025, 0.025);
    check_f32_vs_f64("3c-5 DeltaWY recovery after alias reject [st]", got_st, ref_st, 0.025, 0.025);
  }

  // ---------------------------------------------------------------------------
  // 3d. Steady-State Prefill Perf & SRAM Watermark (Hk=16, Hv=32, K=128, V=128)
  // ---------------------------------------------------------------------------
  for (DType st_dt : {DType::FP32, DType::BF16}) {
    DeltaRuleConfig cfg{};
    cfg.num_k_heads = 16u; cfg.num_v_heads = 32u; cfg.head_k_dim = 128u; cfg.head_v_dim = 128u;
    cfg.num_slots = 4u; cfg.decay_mode = DeltaDecayMode::Scalar; cfg.state_dtype = st_dt;
    const size_t st_bytes = static_cast<size_t>(cfg.num_slots) * 32u * 128u * 128u * dtype_size(st_dt);
    auto d_st = dev.alloc_hbm(st_bytes, 256);
    dev.memset_u32(d_st.dev_addr, 0u, st_bytes);

    for (uint32_t T : {512u, 2048u, 4096u}) {
      const auto plan = DeltaRulePlan::plan(cfg, T, 1u);
      auto d_q = dev.alloc_hbm(static_cast<size_t>(T) * 16u * 128u * 2u, 256);
      auto d_k = dev.alloc_hbm(static_cast<size_t>(T) * 16u * 128u * 2u, 256);
      auto d_v = dev.alloc_hbm(static_cast<size_t>(T) * 32u * 128u * 2u, 256);
      auto d_o = dev.alloc_hbm(static_cast<size_t>(T) * 32u * 128u * 2u, 256);
      auto d_dec = dev.alloc_hbm(static_cast<size_t>(T) * 32u * 4u, 256);
      auto d_bet = dev.alloc_hbm(static_cast<size_t>(T) * 32u * 4u, 256);
      const int32_t qsl[2] = {0, static_cast<int32_t>(T)};
      const int32_t sl = 0, hi = 0;
      auto d_qsl = dev.alloc_hbm(8, 256), d_sl = dev.alloc_hbm(4, 256), d_hi = dev.alloc_hbm(4, 256);
      dev.copy_h2d(d_qsl.dev_addr, qsl, 8);
      dev.copy_h2d(d_sl.dev_addr, &sl, 4);
      dev.copy_h2d(d_hi.dev_addr, &hi, 4);
      dev.memset_u32(d_q.dev_addr, 0x3F003F00u, static_cast<size_t>(T) * 16u * 128u * 2u);
      dev.memset_u32(d_k.dev_addr, 0x3F003F00u, static_cast<size_t>(T) * 16u * 128u * 2u);
      dev.memset_u32(d_v.dev_addr, 0x3F003F00u, static_cast<size_t>(T) * 32u * 128u * 2u);
      dev.memset_u32(d_dec.dev_addr, 0xBD4CCCCDu, static_cast<size_t>(T) * 32u * 4u);
      dev.memset_u32(d_bet.dev_addr, 0x3E800000u, static_cast<size_t>(T) * 32u * 4u);

      SramArena sram = dev.sram_arena();
      stream.begin_capture();
      delta_rule_prefill_wy(stream, cache, sram, plan,
                            d_q.dev_addr, d_k.dev_addr, d_v.dev_addr,
                            d_dec.dev_addr, d_bet.dev_addr,
                            d_qsl.dev_addr, d_sl.dev_addr, d_hi.dev_addr,
                            d_st.dev_addr, d_o.dev_addr);
      auto ex = stream.end_capture();

      for (int i = 0; i < 4; ++i) stream.launch(ex);
      stream.sync();
      constexpr int kIters = 20;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kIters; ++i) stream.launch(ex);
      stream.sync();
      const auto t1 = std::chrono::steady_clock::now();
      const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
      const double mtok_s = static_cast<double>(T) / us;
      std::printf("    Perf delta_wy  %-4s H=16/32 T=%4u: %7.1f us (%.2f Mtok/s, %ux%u stripes, "
                  "%zu TPC/%zu MME ops, SRAM %.2f MiB)\n",
                  st_dt == DType::FP32 ? "FP32" : "BF16", T, us, mtok_s,
                  plan.num_head_stripes, plan.num_chunk_stripes,
                  plan.total_tpc_ops, plan.total_mme_ops,
                  static_cast<double>(plan.sram_workspace_bytes) / (1024.0 * 1024.0));
    }
  }
}

void run_strided_view_parity_tests(Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n[4] Native Hardware TPC Strided Input View Parity (Conv1d + Gates + DeltaRule)...\n");
  constexpr uint32_t T = 8u, B = 2u, Hk = 4u, Hv = 8u, K = 128u, V = 128u;
  constexpr uint32_t q_w = Hk * K, k_w = Hk * K, v_w = Hv * V;
  constexpr uint32_t conv_w = q_w + k_w + v_w;
  constexpr uint32_t qkvz_w = conv_w + v_w;  // Fused [q | k | v | z] projection

  std::vector<uint16_t> h_qkvz(static_cast<size_t>(T) * qkvz_w);
  for (size_t i = 0; i < h_qkvz.size(); ++i) {
    h_qkvz[i] = f32_to_bf16(0.05f * static_cast<float>((static_cast<int>(i * 37u) % 29) - 14));
  }
  std::vector<uint16_t> h_conv(static_cast<size_t>(T) * conv_w);
  std::vector<uint16_t> h_q(static_cast<size_t>(T) * q_w),
                        h_k(static_cast<size_t>(T) * k_w),
                        h_v(static_cast<size_t>(T) * v_w);
  for (uint32_t t = 0; t < T; ++t) {
    const uint16_t* row = h_qkvz.data() + static_cast<size_t>(t) * qkvz_w;
    std::memcpy(h_conv.data() + t * conv_w, row, conv_w * 2u);
    std::memcpy(h_q.data() + t * q_w, row, q_w * 2u);
    std::memcpy(h_k.data() + t * k_w, row + q_w, k_w * 2u);
    std::memcpy(h_v.data() + t * v_w, row + q_w + k_w, v_w * 2u);
  }
  std::vector<uint16_t> h_ba(static_cast<size_t>(T) * 2u * Hv),
                        h_b(static_cast<size_t>(T) * Hv),
                        h_a(static_cast<size_t>(T) * Hv);
  for (size_t i = 0; i < h_ba.size(); ++i) {
    h_ba[i] = f32_to_bf16(0.1f * static_cast<float>((static_cast<int>(i * 17u) % 21) - 10));
  }
  for (uint32_t t = 0; t < T; ++t) {
    std::memcpy(h_b.data() + t * Hv, h_ba.data() + t * 2u * Hv, Hv * 2u);
    std::memcpy(h_a.data() + t * Hv, h_ba.data() + t * 2u * Hv + Hv, Hv * 2u);
  }
  std::vector<float> h_alog(Hv, -1.5f), h_dtbias(Hv, 0.25f);
  std::vector<uint16_t> h_cw(4u * conv_w);
  for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = f32_to_bf16(0.125f * static_cast<float>((i % 7) + 1));

  auto d_qkvz = dev.alloc_hbm(h_qkvz.size() * 2u, 256);
  auto d_conv = dev.alloc_hbm(h_conv.size() * 2u, 256);
  auto d_q_c  = dev.alloc_hbm(h_q.size() * 2u, 256);
  auto d_k_c  = dev.alloc_hbm(h_k.size() * 2u, 256);
  auto d_v_c  = dev.alloc_hbm(h_v.size() * 2u, 256);
  auto d_ba   = dev.alloc_hbm(h_ba.size() * 2u, 256);
  auto d_b_c  = dev.alloc_hbm(h_b.size() * 2u, 256);
  auto d_a_c  = dev.alloc_hbm(h_a.size() * 2u, 256);
  auto d_alog = dev.alloc_hbm(Hv * 4u, 256);
  auto d_dtb  = dev.alloc_hbm(Hv * 4u, 256);
  auto d_cw   = dev.alloc_hbm(h_cw.size() * 2u, 256);
  dev.copy_h2d(d_qkvz.dev_addr, h_qkvz.data(), h_qkvz.size() * 2u);
  dev.copy_h2d(d_conv.dev_addr, h_conv.data(), h_conv.size() * 2u);
  dev.copy_h2d(d_q_c.dev_addr,  h_q.data(), h_q.size() * 2u);
  dev.copy_h2d(d_k_c.dev_addr,  h_k.data(), h_k.size() * 2u);
  dev.copy_h2d(d_v_c.dev_addr,  h_v.data(), h_v.size() * 2u);
  dev.copy_h2d(d_ba.dev_addr,   h_ba.data(), h_ba.size() * 2u);
  dev.copy_h2d(d_b_c.dev_addr,  h_b.data(), h_b.size() * 2u);
  dev.copy_h2d(d_a_c.dev_addr,  h_a.data(), h_a.size() * 2u);
  dev.copy_h2d(d_alog.dev_addr, h_alog.data(), Hv * 4u);
  dev.copy_h2d(d_dtb.dev_addr,  h_dtbias.data(), Hv * 4u);
  dev.copy_h2d(d_cw.dev_addr,   h_cw.data(), h_cw.size() * 2u);

  auto check_exact_bytes = [&](const char* label, const Buffer& a, const Buffer& b, size_t nbytes) {
    std::vector<uint8_t> ha(nbytes), hb(nbytes);
    dev.copy_d2h(ha.data(), a.dev_addr, nbytes);
    dev.copy_d2h(hb.data(), b.dev_addr, nbytes);
    if (std::memcmp(ha.data(), hb.data(), nbytes) != 0) {
      fail_msg(label, "strided output differed from contiguous reference");
    } else {
      std::printf("  [PASS] %-44s (0 bit diffs vs contiguous)\n", label);
    }
  };

  // 4a. causal_conv1d_update & prefill on strided mixed_qkv from [T, qkvz_w]
  CausalConv1dConfig ccfg{};
  ccfg.dim = conv_w; ccfg.width = 4u; ccfg.state_len = 3u; ccfg.num_slots = T;
  ccfg.apply_silu = true; ccfg.weight_dtype = DType::BF16;
  std::vector<int32_t> h_upd_idx = {0, 1, 2, 3, 4, 5, 6, 7};
  auto d_uidx = dev.alloc_hbm(T * 4u, 256);
  dev.copy_h2d(d_uidx.dev_addr, h_upd_idx.data(), T * 4u);
  const size_t cst_bytes = static_cast<size_t>(T) * 3u * conv_w * 2u;
  auto d_cst1 = dev.alloc_hbm(cst_bytes, 256), d_cst2 = dev.alloc_hbm(cst_bytes, 256);
  auto d_co1 = dev.alloc_hbm(h_conv.size() * 2u, 256), d_co2 = dev.alloc_hbm(h_conv.size() * 2u, 256);
  dev.memset_u32(d_cst1.dev_addr, 0u, cst_bytes);
  dev.memset_u32(d_cst2.dev_addr, 0u, cst_bytes);
  causal_conv1d_update(stream, cache, ccfg, d_conv.dev_addr, d_cw.dev_addr, AddrRef{},
                       d_uidx.dev_addr, d_cst1.dev_addr, d_co1.dev_addr, T);
  causal_conv1d_update(stream, cache, ccfg, d_qkvz.dev_addr, d_cw.dev_addr, AddrRef{},
                       d_uidx.dev_addr, d_cst2.dev_addr, d_co2.dev_addr, T, qkvz_w);
  stream.sync();
  check_exact_bytes("4a. causal_conv1d_update strided x", d_co1, d_co2, h_conv.size() * 2u);
  check_exact_bytes("4a. causal_conv1d_update strided state", d_cst1, d_cst2, cst_bytes);

  const int32_t qsl[3] = {0, 3, static_cast<int32_t>(T)};
  const int32_t cidx[2] = {1, 4};
  const int32_t hini[2] = {0, 1};
  auto d_qsl = dev.alloc_hbm(12, 256), d_cidx = dev.alloc_hbm(8, 256), d_hini = dev.alloc_hbm(8, 256);
  dev.copy_h2d(d_qsl.dev_addr, qsl, 12);
  dev.copy_h2d(d_cidx.dev_addr, cidx, 8);
  dev.copy_h2d(d_hini.dev_addr, hini, 8);
  causal_conv1d_prefill(stream, cache, ccfg, d_conv.dev_addr, d_cw.dev_addr, AddrRef{},
                        d_qsl.dev_addr, d_cidx.dev_addr, d_hini.dev_addr,
                        d_cst1.dev_addr, d_co1.dev_addr, T, B);
  causal_conv1d_prefill(stream, cache, ccfg, d_qkvz.dev_addr, d_cw.dev_addr, AddrRef{},
                        d_qsl.dev_addr, d_cidx.dev_addr, d_hini.dev_addr,
                        d_cst2.dev_addr, d_co2.dev_addr, T, B, qkvz_w);
  stream.sync();
  check_exact_bytes("4b. causal_conv1d_prefill strided x", d_co1, d_co2, h_conv.size() * 2u);

  // 4c. delta_rule_prepare_gates on strided a, b from [T, 2*Hv]
  auto d_ld1 = dev.alloc_hbm(T * Hv * 4u, 256), d_bt1 = dev.alloc_hbm(T * Hv * 4u, 256);
  auto d_ld2 = dev.alloc_hbm(T * Hv * 4u, 256), d_bt2 = dev.alloc_hbm(T * Hv * 4u, 256);
  delta_rule_prepare_gates(stream, cache, d_a_c.dev_addr, d_b_c.dev_addr,
                           d_alog.dev_addr, d_dtb.dev_addr, d_ld1.dev_addr, d_bt1.dev_addr,
                           T, Hv, DType::BF16, DType::FP32);
  delta_rule_prepare_gates(stream, cache,
                           d_ba.addr() + static_cast<int64_t>(Hv) * 2ll, d_ba.addr(),
                           d_alog.dev_addr, d_dtb.dev_addr, d_ld2.dev_addr, d_bt2.dev_addr,
                           T, Hv, DType::BF16, DType::FP32, 2u * Hv, 2u * Hv);
  stream.sync();
  check_exact_bytes("4c. delta_rule_prepare_gates strided ld", d_ld1, d_ld2, T * Hv * 4u);
  check_exact_bytes("4c. delta_rule_prepare_gates strided beta", d_bt1, d_bt2, T * Hv * 4u);

  // 4d. delta_rule_recurrent & delta_rule_prefill_wy on strided q, k, v from [T, qkvz_w]
  DeltaRuleConfig dcfg{};
  dcfg.num_k_heads = Hk; dcfg.num_v_heads = Hv; dcfg.head_k_dim = K; dcfg.head_v_dim = V;
  dcfg.num_slots = 8u; dcfg.decay_mode = DeltaDecayMode::Scalar; dcfg.state_dtype = DType::FP32;
  const size_t ssm_bytes = static_cast<size_t>(dcfg.num_slots) * Hv * V * K * 4u;
  auto d_s1 = dev.alloc_hbm(ssm_bytes, 256), d_s2 = dev.alloc_hbm(ssm_bytes, 256);
  auto d_o1 = dev.alloc_hbm(h_v.size() * 2u, 256), d_o2 = dev.alloc_hbm(h_v.size() * 2u, 256);
  dev.memset_u32(d_s1.dev_addr, 0u, ssm_bytes);
  dev.memset_u32(d_s2.dev_addr, 0u, ssm_bytes);
  const AddrRef aq_s = d_qkvz.addr();
  const AddrRef ak_s = d_qkvz.addr() + static_cast<int64_t>(q_w) * 2ll;
  const AddrRef av_s = d_qkvz.addr() + static_cast<int64_t>(q_w + k_w) * 2ll;

  delta_rule_recurrent(stream, cache, dcfg, d_q_c.addr(), d_k_c.addr(), d_v_c.addr(),
                       d_ld1.addr(), d_bt1.addr(), d_qsl.addr(), d_cidx.addr(), d_hini.addr(),
                       d_s1.addr(), d_o1.addr(), T, B);
  delta_rule_recurrent(stream, cache, dcfg, aq_s, ak_s, av_s,
                       d_ld1.addr(), d_bt1.addr(), d_qsl.addr(), d_cidx.addr(), d_hini.addr(),
                       d_s2.addr(), d_o2.addr(), T, B, qkvz_w, qkvz_w, qkvz_w);
  stream.sync();
  check_exact_bytes("4d. delta_rule_recurrent strided q/k/v", d_o1, d_o2, h_v.size() * 2u);
  check_exact_bytes("4d. delta_rule_recurrent strided ssm", d_s1, d_s2, ssm_bytes);

  SramArena sram = dev.sram_arena();
  const auto plan = DeltaRulePlan::plan(dcfg, T, B, sram.remaining());
  dev.memset_u32(d_s1.dev_addr, 0u, ssm_bytes);
  dev.memset_u32(d_s2.dev_addr, 0u, ssm_bytes);
  delta_rule_prefill_wy(stream, cache, sram, plan, d_q_c.addr(), d_k_c.addr(), d_v_c.addr(),
                        d_ld1.addr(), d_bt1.addr(), d_qsl.addr(), d_cidx.addr(), d_hini.addr(),
                        d_s1.addr(), d_o1.addr());
  delta_rule_prefill_wy(stream, cache, sram, plan, aq_s, ak_s, av_s,
                        d_ld1.addr(), d_bt1.addr(), d_qsl.addr(), d_cidx.addr(), d_hini.addr(),
                        d_s2.addr(), d_o2.addr(), qkvz_w, qkvz_w, qkvz_w);
  stream.sync();
  check_exact_bytes("4e. delta_rule_prefill_wy strided q/k/v", d_o1, d_o2, h_v.size() * 2u);
  check_exact_bytes("4e. delta_rule_prefill_wy strided ssm", d_s1, d_s2, ssm_bytes);
}

void run_stream_mix_stats_tests(Device& dev, Stream& stream, KernelCache& cache) {
  std::printf("\n--- Section 5: stream_mix_stats Weight-Stationary Split-D & MME Crossover ---\n");
  SramArena sram = dev.sram_arena();

  auto check_case = [&](const char* label, uint32_t T, uint32_t M, uint32_t H) {
    const uint32_t D = M * H;
    const uint32_t C = (2u + M) * M;
    const uint32_t siters = 20u;
    const float rms_eps = 1e-20f, eps = 1e-6f;

    std::vector<uint16_t> hx(static_cast<size_t>(T) * D);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(det_val(i, 911u + T, 0.8f));
    std::vector<float> hw(static_cast<size_t>(C) * D);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = det_val(i, 947u + M, 0.03f);
    const std::vector<float> hsc = {0.10f, 0.15f, 0.20f};
    std::vector<float> hb(C);
    for (uint32_t i = 0; i < C; ++i) hb[i] = det_val(i, 977u, 0.05f);

    auto d_x    = dev.alloc_hbm(std::max<size_t>(hx.size() * 2u, 256u), 256);
    auto d_w    = dev.alloc_hbm(std::max<size_t>(hw.size() * 4u, 256u), 256);
    auto d_sc   = dev.alloc_hbm(256u, 256);
    auto d_b    = dev.alloc_hbm(std::max<size_t>(C * 4u, 256u), 256);
    auto d_pre  = dev.alloc_hbm(std::max<size_t>(T * M * 4u, 256u), 256);
    auto d_post = dev.alloc_hbm(std::max<size_t>(T * M * 4u, 256u), 256);
    auto d_comb = dev.alloc_hbm(std::max<size_t>(T * M * M * 4u, 256u), 256);

    if (!hx.empty()) dev.copy_h2d(d_x.dev_addr, hx.data(), hx.size() * 2u);
    dev.copy_h2d(d_w.dev_addr, hw.data(), hw.size() * 4u);
    dev.copy_h2d(d_sc.dev_addr, hsc.data(), hsc.size() * 4u);
    dev.copy_h2d(d_b.dev_addr, hb.data(), hb.size() * 4u);

    if (T == 0u) {
      const size_t sram_used = stream_mix_stats(
          stream, cache, sram,
          d_x.addr(), d_w.addr(), d_sc.addr(), d_b.addr(),
          d_pre.addr(), d_post.addr(), d_comb.addr(),
          0u, M, H, siters, rms_eps, eps);
      bool bad_m_threw = false;
      try {
        stream_mix_stats(stream, cache, sram,
                         d_x.addr(), d_w.addr(), d_sc.addr(), d_b.addr(),
                         d_pre.addr(), d_post.addr(), d_comb.addr(),
                         1u, 0u, H, siters, rms_eps, eps);
      } catch (const std::invalid_argument&) {
        bad_m_threw = true;
      }
      if (sram_used != 0u || !bad_m_threw) {
        std::printf("  [FAIL] %s: expected T=0 no-op (0 SRAM) and M=0 rejection (sram=%zu, bad_m_threw=%d)\n",
                    label, sram_used, bad_m_threw ? 1 : 0);
        ++g_fails;
      } else {
        std::printf("  [PASS] %s (T=0 no-op returns 0 SRAM; M=0 rejected cleanly)\n", label);
      }
      return;
    }

    stream_mix_stats(stream, cache, sram,
                     d_x.addr(), d_w.addr(), d_sc.addr(), d_b.addr(),
                     d_pre.addr(), d_post.addr(), d_comb.addr(),
                     T, M, H, siters, rms_eps, eps);
    stream.sync();

    std::vector<float> g_pre(T * M), g_post(T * M), g_comb(T * M * M);
    dev.copy_d2h(g_pre.data(),  d_pre.dev_addr,  g_pre.size() * 4u);
    dev.copy_d2h(g_post.data(), d_post.dev_addr, g_post.size() * 4u);
    dev.copy_d2h(g_comb.data(), d_comb.dev_addr, g_comb.size() * 4u);

    std::vector<double> r_pre(T * M), r_post(T * M), r_comb(T * M * M);
    for (uint32_t t = 0; t < T; ++t) {
      double ssq = 0.0;
      for (uint32_t d = 0; d < D; ++d) {
        const double v = static_cast<double>(bf16_to_f32(hx[static_cast<size_t>(t) * D + d]));
        ssq += v * v;
      }
      const double inv_rms = 1.0 / std::sqrt(ssq / static_cast<double>(D) + static_cast<double>(rms_eps));
      std::vector<double> proj(C, 0.0);
      for (uint32_t c = 0; c < C; ++c) {
        double acc = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
          acc += static_cast<double>(bf16_to_f32(hx[static_cast<size_t>(t) * D + d])) *
                 static_cast<double>(hw[static_cast<size_t>(c) * D + d]);
        }
        proj[c] = acc * inv_rms;
      }
      auto sigmoid = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
      for (uint32_t m = 0; m < M; ++m) {
        r_pre[t * M + m]  = sigmoid(proj[m] * hsc[0] + hb[m]) + eps;
        r_post[t * M + m] = 2.0 * sigmoid(proj[M + m] * hsc[1] + hb[M + m]);
      }
      std::vector<double> p(M * M, 0.0);
      for (uint32_t r = 0; r < M; ++r) {
        double rmax = -1e300;
        for (uint32_t k = 0; k < M; ++k) {
          const double l = proj[2u * M + r * M + k] * hsc[2] + hb[2u * M + r * M + k];
          p[r * M + k] = l;
          if (l > rmax) rmax = l;
        }
        double rsum = 0.0;
        for (uint32_t k = 0; k < M; ++k) { p[r * M + k] = std::exp(p[r * M + k] - rmax); rsum += p[r * M + k]; }
        for (uint32_t k = 0; k < M; ++k) p[r * M + k] = p[r * M + k] / rsum + eps;
      }
      for (uint32_t it = 0; it < siters; ++it) {
        if (it > 0u) {
          for (uint32_t r = 0; r < M; ++r) {
            double rsum = 0.0;
            for (uint32_t k = 0; k < M; ++k) rsum += p[r * M + k];
            for (uint32_t k = 0; k < M; ++k) p[r * M + k] /= (rsum + eps);
          }
        }
        for (uint32_t k = 0; k < M; ++k) {
          double csum = 0.0;
          for (uint32_t r = 0; r < M; ++r) csum += p[r * M + k];
          for (uint32_t r = 0; r < M; ++r) p[r * M + k] /= (csum + eps);
        }
      }
      for (uint32_t idx = 0; idx < M * M; ++idx) r_comb[t * M * M + idx] = p[idx];
    }

    const std::string sp = std::string(label) + " [pre]";
    const std::string sq = std::string(label) + " [post]";
    const std::string sc = std::string(label) + " [comb]";
    check_f32_vs_f64(sp.c_str(), g_pre,  r_pre,  5e-4, 5e-4);
    check_f32_vs_f64(sq.c_str(), g_post, r_post, 5e-4, 5e-4);
    check_f32_vs_f64(sc.c_str(), g_comb, r_comb, 5e-4, 5e-4);
  };

  check_case("5a. stream_mix_stats T=0 M=4 H=5120",   0u, 4u, 5120u);
  check_case("5b. stream_mix_stats T=1 M=4 H=5120",   1u, 4u, 5120u);
  check_case("5c. stream_mix_stats T=4 M=4 H=5120",   4u, 4u, 5120u);
  check_case("5d. stream_mix_stats T=5 M=4 H=5120",   5u, 4u, 5120u);
  check_case("5e. stream_mix_stats T=8 M=4 H=5120",   8u, 4u, 5120u);
  check_case("5f. stream_mix_stats T=9 M=4 H=5120",   9u, 4u, 5120u);
  check_case("5g. stream_mix_stats T=16 M=4 H=5120", 16u, 4u, 5120u);
  check_case("5h. stream_mix_stats T=20 M=4 H=5120", 20u, 4u, 5120u);
  check_case("5i. stream_mix_stats T=5 M=4 H=197 (tail-D)", 5u, 4u, 197u);
  check_case("5j. stream_mix_stats T=3 M=8 H=256 (need_hi)", 3u, 8u, 256u);
}

}  // namespace

int main(int argc, char** argv) {
  const uint32_t mod_id = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 2u;
  std::printf("=== Test 08: Stage 2.5b Linear-Attention / SSM Silicon Suite (mod=%u) ===\n", mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);
  KernelCache cache(*dev);

  run_conv1d_tests(*dev, stream, cache);
  run_delta_recurrent_tests(*dev, stream, cache);
  run_delta_wy_prefill_tests(*dev, stream, cache);
  run_strided_view_parity_tests(*dev, stream, cache);
  run_stream_mix_stats_tests(*dev, stream, cache);

  if (g_fails != 0) {
    std::printf("\n=== TEST 08 FAILED (%d failures) ===\n", g_fails);
    return 1;
  }
  std::printf("\n=== TEST 08 STAGE 2.5b LINEAR-ATTN / SSM PASSED ===\n");
  return 0;
}
