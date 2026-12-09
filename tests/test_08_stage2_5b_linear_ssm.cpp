// SPDX-License-Identifier: Apache-2.0
// Stage 2.5b Linear-Attention / SSM Silicon Verification Suite (Mod 2):
//   [1] True In-Place causal_conv1d_prefill & causal_conv1d_update (FP64 parity,
//       pad_slot_id sentinel, width=4 & generic width, non-128 tail, prefill->update
//       bit-exact continuity, PatchSlot hot-patch, Qwen3-Next dim=8192 perf).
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
                       double atol, double rtol) {
  if (got_bf16.size() != ref_f64.size()) {
    fail_msg(tag, "size mismatch");
    return false;
  }
  double max_abs = 0.0, max_rel = 0.0;
  size_t bad_cnt = 0, first_bad = 0;
  double bad_got = 0.0, bad_ref = 0.0;
  for (size_t i = 0; i < got_bf16.size(); ++i) {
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
    dev.memset_u32(d_out.dev_addr, 0x7FC17FC1u, h_x.size() * 2u);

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
    dev.memset_u32(d_uout.dev_addr, 0x7FC17FC1u, h_ux.size() * 2u);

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
  // 1d. Steady-State Perf (Qwen3-Next dim=8192, width=4, state_len=3)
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

}  // namespace

int main(int argc, char** argv) {
  const uint32_t mod_id = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 2u;
  std::printf("=== Test 08: Stage 2.5b Linear-Attention / SSM Silicon Suite (mod=%u) ===\n", mod_id);

  auto dev = Device::open(mod_id);
  auto stream = dev->create_stream(StreamKind::Compute);
  KernelCache cache(*dev);

  run_conv1d_tests(*dev, stream, cache);

  if (g_fails != 0) {
    std::printf("\n=== TEST 08 FAILED (%d failures) ===\n", g_fails);
    return 1;
  }
  std::printf("\n=== TEST 08 STAGE 2.5b LINEAR-ATTN / SSM PASSED ===\n");
  return 0;
}
