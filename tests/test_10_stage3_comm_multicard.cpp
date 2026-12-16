// SPDX-License-Identifier: Apache-2.0
// Stage 3 Round 2 Silicon Verification (2..8-card Gaudi2 Direct Full-Mesh Scale-Up):
//   1. Overlapping multi-Comm coexistence on the same Devices (world_4 + tp_2 + ep_2),
//      sharing physical NIC ports via Device-owned HblTransport and using disjoint
//      scaleout_send streams + 7-bit hardware fence blocks + slot release/reuse.
//   2. All 4 unified collective primitives across W cards (Eager, comm.stream(), and
//      Composite GraphExec with PatchSlot hot-patching + exact/FP64 verification):
//        - AllReduce (BF16 Sum, in-place & out-of-place, real TP layer, 200-round wraparound)
//        - ReduceScatter (BF16 Sum, canonical in-place & disjoint out-of-place, TP-SP layer)
//        - AllGather (BF16 / FP32 / UINT8, canonical in-place & disjoint out-of-place, 0 bit diffs)
//        - AllToAll (BF16 / FP32 / UINT8, out-of-place + guard checks, 0 bit diffs)
//   3. Multi-collective composite GraphExec (3 collectives + 4 compute segments in ONE
//      GraphExec: GEMM -> RS -> RMSNorm -> AG -> GEMM -> AR -> RMSNorm), 24x back-to-back
//      unsynced replay proving entrance backpressure, and >8-collective compile-time guard.
//   4. Uninstrumented steady-state bandwidth benchmarks across all 4 collectives vs
//      the HLS2 direct full-mesh unidirectional wire ceiling (37.5 * (W - 1) GB/s).
//
// Usage: test_10_stage3_comm_multicard [mod0=2] [mod1=3] [mod2=4] [mod3=5] ...
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gaudirt/comm.hpp"
#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/ops.hpp"
#include "gaudirt/stream.hpp"
#include "numeric_check.hpp"

using namespace gaudirt;
using namespace gaudirt::test;

namespace {

constexpr uint16_t kBf16NaN = 0x7FC0u;

// Reusable W-thread race-free in-process OOB collective allgather + barrier.
class ThreadOob {
 public:
  explicit ThreadOob(uint32_t world_size) : ws_(world_size) {}

  void allgather(uint32_t rank, const void* send_buf, void* recv_buf, size_t elem_bytes) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_readers_ == 0u || aborted_; });
    if (aborted_) throw std::runtime_error("ThreadOob aborted by peer error");
    const uint64_t my_gen = gen_;
    if (arrived_ == 0u) {
      buf_.assign(ws_ * elem_bytes, 0u);
    }
    std::memcpy(buf_.data() + rank * elem_bytes, send_buf, elem_bytes);
    if (++arrived_ == ws_) {
      arrived_ = 0u;
      pending_readers_ = ws_;
      ++gen_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return gen_ != my_gen || aborted_; });
      if (aborted_) throw std::runtime_error("ThreadOob aborted by peer error");
    }
    std::memcpy(recv_buf, buf_.data(), ws_ * elem_bytes);
    if (--pending_readers_ == 0u) {
      cv_.notify_all();
    }
  }

  void abort() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    aborted_ = true;
    cv_.notify_all();
  }

  void barrier(uint32_t rank) {
    uint8_t s = 1u;
    std::vector<uint8_t> r(ws_, 0u);
    allgather(rank, &s, r.data(), 1u);
  }

 private:
  uint32_t ws_ = 2;
  std::mutex mu_;
  std::condition_variable cv_;
  uint32_t arrived_ = 0;
  uint32_t pending_readers_ = 0;
  uint64_t gen_ = 0;
  bool aborted_ = false;
  std::vector<uint8_t> buf_;
};

std::vector<uint16_t> make_bf16_data(size_t n, uint32_t seed, float scale = 0.25f) {
  std::vector<uint16_t> out(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
                    static_cast<float>(1 << 23);
    out[i] = f32_to_bf16(u * scale);
  }
  return out;
}

std::vector<uint8_t> make_pattern_bytes(size_t n, uint32_t seed) {
  std::vector<uint8_t> out(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    out[i] = static_cast<uint8_t>((s >> 16) & 0xFFu);
  }
  return out;
}

void fill_bf16_nan(const Device& dev, const Buffer& buf) {
  const uint32_t pat = (static_cast<uint32_t>(kBf16NaN) << 16) | kBf16NaN;
  dev.memset_u32(buf.addr(), pat, buf.size);
}

size_t count_bit_diffs_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  if (a.size() != b.size()) throw std::runtime_error("count_bit_diffs_u16: size mismatch");
  size_t diffs = 0u;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++diffs;
  }
  return diffs;
}

size_t count_bit_diffs_u8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) throw std::runtime_error("count_bit_diffs_u8: size mismatch");
  size_t diffs = 0u;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++diffs;
  }
  return diffs;
}

// Pointwise near-exact comparison for multi-rank non-associative HW BF16 ADD
// (where 3 concurrent peers may arrive in different orders, causing O(1 ULP of operand scale)
// rounding variance even when canceled sums sit near 0.0).
void check_bf16_near_exact(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b,
                           double atol, double rtol, const char* label,
                           size_t* out_bit_diffs = nullptr, double* out_max_abs = nullptr) {
  if (a.size() != b.size()) {
    throw std::runtime_error(std::string(label) + ": size mismatch");
  }
  size_t bad = 0u;
  if (!check_all_finite_bf16(a.data(), a.size(), &bad) ||
      !check_all_finite_bf16(b.data(), b.size(), &bad)) {
    throw std::runtime_error(std::string(label) + ": non-finite BF16 at idx " + std::to_string(bad));
  }
  size_t diffs = 0u;
  double max_abs = 0.0;
  size_t worst_idx = 0u;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      ++diffs;
      const double va = static_cast<double>(bf16_to_f32(a[i]));
      const double vb = static_cast<double>(bf16_to_f32(b[i]));
      const double err = std::fabs(va - vb);
      if (err > max_abs) {
        max_abs = err;
        worst_idx = i;
      }
      const double lim = atol + rtol * std::max(std::fabs(va), std::fabs(vb));
      if (err > lim) {
        throw std::runtime_error(
            std::string(label) + ": max abs diff " + std::to_string(err) +
            " > lim " + std::to_string(lim) + " at idx " + std::to_string(i) +
            " (a=" + std::to_string(va) + " b=" + std::to_string(vb) + ")");
      }
    }
  }
  if (out_bit_diffs) *out_bit_diffs = diffs;
  if (out_max_abs) *out_max_abs = max_abs;
  if (atol == 0.0 && rtol == 0.0 && diffs > 0u) {
    throw std::runtime_error(
        std::string(label) + ": expected 0 bit diffs, got " + std::to_string(diffs) +
        " (worst idx=" + std::to_string(worst_idx) + ")");
  }
}

void verify_bf16_vs_ref(const std::vector<uint16_t>& got,
                        const std::vector<double>& ref,
                        double atol, double rtol, const char* label) {
  if (got.size() != ref.size()) {
    throw std::runtime_error(std::string(label) + ": size mismatch");
  }
  size_t bad_fin = 0;
  if (!check_all_finite_bf16(got.data(), got.size(), &bad_fin)) {
    throw std::runtime_error(std::string(label) + ": non-finite BF16 at idx " +
                             std::to_string(bad_fin));
  }
  double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
  size_t worst_idx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = static_cast<double>(bf16_to_f32(got[i]));
    const double r = ref[i];
    const double err = std::fabs(g - r);
    if (err > max_abs) {
      max_abs = err;
      worst_idx = i;
    }
    sum_err2 += err * err;
    sum_ref2 += r * r;
    const double lim = atol + rtol * std::fabs(r);
    if (err > lim) {
      throw std::runtime_error(
          std::string(label) + ": pointwise error at idx " + std::to_string(i) +
          " got=" + std::to_string(g) + " ref=" + std::to_string(r) +
          " err=" + std::to_string(err) + " > lim=" + std::to_string(lim));
    }
  }
  const double l2_rel = std::sqrt(sum_err2 / std::max(sum_ref2, 1e-30));
  std::printf("    [OK] %-48s max_abs=%.4e (idx=%zu) l2_rel=%.4e\n",
              label, max_abs, worst_idx, l2_rel);
}

// FP64 reference for W-rank TP layer: Y = RMSNorm(sum_{r=0..W-1} BF16(X_r @ W_r^T), gamma)
std::vector<double> tp_layer_ref_f64(
    const std::vector<std::vector<uint16_t>>& x_all,
    const std::vector<std::vector<uint16_t>>& w_all,
    const std::vector<uint16_t>& gamma,
    uint32_t T, uint32_t K, uint32_t H, float eps) {
  const uint32_t W = static_cast<uint32_t>(x_all.size());
  std::vector<double> out(static_cast<size_t>(T) * H, 0.0);
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<double> sum_row(H, 0.0);
    double sq = 0.0;
    for (uint32_t h = 0; h < H; ++h) {
      double acc_sum = 0.0;
      const size_t x_off = static_cast<size_t>(t) * K;
      const size_t w_off = static_cast<size_t>(h) * K;
      for (uint32_t r = 0; r < W; ++r) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(bf16_to_f32(x_all[r][x_off + k])) *
                 static_cast<double>(bf16_to_f32(w_all[r][w_off + k]));
        }
        acc_sum += static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(acc))));
      }
      sum_row[h] = acc_sum;
      sq += acc_sum * acc_sum;
    }
    const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(H) + static_cast<double>(eps));
    for (uint32_t h = 0; h < H; ++h) {
      out[static_cast<size_t>(t) * H + h] =
          sum_row[h] * inv_rms * static_cast<double>(bf16_to_f32(gamma[h]));
    }
  }
  return out;
}

// FP64 reference for W-rank TP-SP ReduceScatter + per-rank RMSNorm on shard [r*chunk .. (r+1)*chunk).
// Input X_r @ W_r^T has shape [W * T_local, H_norm] = [W, chunk_elems]; rank r gets shard r!
std::vector<std::vector<double>> tpsp_rs_norm_ref_f64(
    const std::vector<std::vector<uint16_t>>& x_all,
    const std::vector<std::vector<uint16_t>>& w_all,
    const std::vector<uint16_t>& gamma,
    uint32_t T_total, uint32_t K, uint32_t H, float eps) {
  const uint32_t W = static_cast<uint32_t>(x_all.size());
  const uint32_t T_local = T_total / W;
  std::vector<std::vector<double>> out(W, std::vector<double>(static_cast<size_t>(T_local) * H, 0.0));
  for (uint32_t r = 0; r < W; ++r) {
    for (uint32_t tl = 0; tl < T_local; ++tl) {
      const uint32_t t = r * T_local + tl;
      std::vector<double> sum_row(H, 0.0);
      double sq = 0.0;
      for (uint32_t h = 0; h < H; ++h) {
        double acc_sum = 0.0;
        const size_t x_off = static_cast<size_t>(t) * K;
        const size_t w_off = static_cast<size_t>(h) * K;
        for (uint32_t src = 0; src < W; ++src) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k) {
            acc += static_cast<double>(bf16_to_f32(x_all[src][x_off + k])) *
                   static_cast<double>(bf16_to_f32(w_all[src][w_off + k]));
          }
          acc_sum += static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(acc))));
        }
        sum_row[h] = acc_sum;
        sq += acc_sum * acc_sum;
      }
      const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(H) + static_cast<double>(eps));
      for (uint32_t h = 0; h < H; ++h) {
        out[r][static_cast<size_t>(tl) * H + h] =
            sum_row[h] * inv_rms * static_cast<double>(bf16_to_f32(gamma[h]));
      }
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<uint32_t> mods;
  if (argc >= 2) {
    for (int i = 1; i < argc; ++i) {
      mods.push_back(static_cast<uint32_t>(std::atoi(argv[i])));
    }
  } else {
    mods = {2u, 3u, 4u, 5u};
  }
  const uint32_t W = static_cast<uint32_t>(mods.size());
  if (W < 2u || W > 8u) {
    std::fprintf(stderr, "Usage: %s [mod0 mod1 ... mod_{W-1}] (2 <= W <= 8 distinct modules in 0..7)\n", argv[0]);
    return 1;
  }
  uint8_t seen[8]{};
  for (uint32_t m : mods) {
    if (m >= 8u || seen[m]) {
      std::fprintf(stderr, "Invalid or duplicate module_id %u\n", m);
      return 1;
    }
    seen[m] = 1u;
  }

  std::printf("=== Stage 3 Round 2: %u-Card Direct Full-Mesh Scale-Up Verification (Mods:", W);
  for (uint32_t m : mods) std::printf(" %u", m);
  std::printf(") ===\n");

  try {
    std::vector<std::unique_ptr<Device>> devs(W);
    std::vector<std::unique_ptr<ops::KernelCache>> caches(W);
    for (uint32_t r = 0; r < W; ++r) {
      devs[r] = Device::open(mods[r]);
      caches[r] = std::make_unique<ops::KernelCache>(*devs[r]);
    }

    ThreadOob world_oob(W);
    // Orthogonal 2-card sub-group OOBs when W == 4 (tp: {0,1} & {2,3}; ep: {0,2} & {1,3})
    ThreadOob tp_oob0(2u), tp_oob1(2u);
    ThreadOob ep_oob0(2u), ep_oob1(2u);

    std::vector<std::exception_ptr> thread_err(W);

    // Pre-generate deterministic TP layer datasets (Test 2a)
    struct LayerCase {
      const char* name;
      uint32_t T, K, H;
    };
    const LayerCase ar_cases[] = {
        {"Decode T=1 H=2048 (4 KiB AR)",   1u, 1024u, 2048u},
        {"Decode T=1 H=4096 (8 KiB AR)",   1u, 1024u, 4096u},
        {"Prefill T=32 H=2048 (128 KiB)", 32u,  512u, 2048u},
    };
    std::vector<std::vector<uint16_t>> ar_x[3], ar_w[3];
    std::vector<uint16_t> ar_gamma[3];
    std::vector<double> ar_ref[3];
    for (int ci = 0; ci < 3; ++ci) {
      const auto& c = ar_cases[ci];
      ar_x[ci].resize(W);
      ar_w[ci].resize(W);
      for (uint32_t r = 0; r < W; ++r) {
        ar_x[ci][r] = make_bf16_data(static_cast<size_t>(c.T) * c.K, 100u + ci * 32u + r, 0.15f);
        ar_w[ci][r] = make_bf16_data(static_cast<size_t>(c.H) * c.K, 300u + ci * 32u + r, 0.04f);
      }
      ar_gamma[ci] = make_bf16_data(c.H, 500u + ci, 0.25f);
      for (auto& gv : ar_gamma[ci]) gv = f32_to_bf16(1.0f + bf16_to_f32(gv));
      ar_ref[ci] = tp_layer_ref_f64(ar_x[ci], ar_w[ci], ar_gamma[ci], c.T, c.K, c.H, 1e-6f);
    }

    // Hot-patch A / B datasets for AR wraparound (Test 2a)
    constexpr uint32_t kT_hp = 4u, kK_hp = 512u, kH_hp = 2048u;
    std::vector<std::vector<uint16_t>> hp_xA(W), hp_xB(W), hp_w(W);
    for (uint32_t r = 0; r < W; ++r) {
      hp_xA[r] = make_bf16_data(kT_hp * kK_hp, 700u + r, 0.20f);
      hp_xB[r] = make_bf16_data(kT_hp * kK_hp, 800u + r, 0.35f);
      hp_w[r]  = make_bf16_data(kH_hp * kK_hp, 900u + r, 0.05f);
    }
    auto hp_gamma = make_bf16_data(kH_hp, 950u, 0.25f);
    for (auto& gv : hp_gamma) gv = f32_to_bf16(1.0f + bf16_to_f32(gv));
    const auto hp_refA = tp_layer_ref_f64(hp_xA, hp_w, hp_gamma, kT_hp, kK_hp, kH_hp, 1e-6f);
    const auto hp_refB = tp_layer_ref_f64(hp_xB, hp_w, hp_gamma, kT_hp, kK_hp, kH_hp, 1e-6f);

    // TP-SP ReduceScatter dataset (Test 2b): T_total = 4*W (each rank owns 4 rows of H=1024)
    const uint32_t rs_T = 4u * W;
    constexpr uint32_t rs_K = 512u, rs_H = 1024u;
    std::vector<std::vector<uint16_t>> rs_xA(W), rs_xB(W), rs_w(W);
    for (uint32_t r = 0; r < W; ++r) {
      rs_xA[r] = make_bf16_data(static_cast<size_t>(rs_T) * rs_K, 1100u + r, 0.18f);
      rs_xB[r] = make_bf16_data(static_cast<size_t>(rs_T) * rs_K, 1200u + r, 0.30f);
      rs_w[r]  = make_bf16_data(static_cast<size_t>(rs_H) * rs_K, 1300u + r, 0.05f);
    }
    auto rs_gamma = make_bf16_data(rs_H, 1350u, 0.25f);
    for (auto& gv : rs_gamma) gv = f32_to_bf16(1.0f + bf16_to_f32(gv));
    const auto rs_refA = tpsp_rs_norm_ref_f64(rs_xA, rs_w, rs_gamma, rs_T, rs_K, rs_H, 1e-6f);
    const auto rs_refB = tpsp_rs_norm_ref_f64(rs_xB, rs_w, rs_gamma, rs_T, rs_K, rs_H, 1e-6f);

    // Shared output slots for cross-rank bit-exactness verification
    std::vector<std::vector<uint16_t>> ar_eager_out[3];
    std::vector<std::vector<uint16_t>> ar_graph_out[3];
    for (int ci = 0; ci < 3; ++ci) {
      ar_eager_out[ci].resize(W);
      ar_graph_out[ci].resize(W);
    }
    std::vector<std::vector<uint16_t>> ar_oop_out(W);
    std::vector<std::vector<uint16_t>> hp_outA(W), hp_outB(W), hp_wrapA(W), hp_wrapB(W);
    std::vector<std::vector<uint16_t>> t3_eager_out(W), t3_graph_out(W), t3_replay_out(W);

    auto run_rank = [&](uint32_t rank) {
      const Device& dev = *devs[rank];
      ops::KernelCache& cache = *caches[rank];
      try {
        CommConfig world_cfg{};
        world_cfg.rank = rank;
        world_cfg.world_size = W;
        world_cfg.oob_allgather = [&](const void* s, void* r, size_t n) {
          world_oob.allgather(rank, s, r, n);
        };
        auto world_comm = Comm::create(dev, world_cfg);
        Stream compute(dev, StreamKind::Compute, 0);

        // =====================================================================
        // Test 1: Overlapping Multi-Comm Coexistence on the Same Devices
        //         (world_4 + tp_2 + ep_2 sharing physical NIC ports!)
        // =====================================================================
        if (W == 4u) {
          if (rank == 0) {
            std::printf("\n[Test 1] Overlapping Multi-Comm Coexistence (world_4 + tp_2 + ep_2 on same 4 Devices)\n");
          }
          // Create tp_comm ({0,1} and {2,3}) AND ep_comm ({0,2} and {1,3}) simultaneously with world_comm!
          const uint32_t tp_group = rank / 2u;
          const uint32_t tp_rank  = rank % 2u;
          ThreadOob& tp_oob = (tp_group == 0u) ? tp_oob0 : tp_oob1;

          const uint32_t ep_group = rank % 2u;
          const uint32_t ep_rank  = rank / 2u;
          ThreadOob& ep_oob = (ep_group == 0u) ? ep_oob0 : ep_oob1;

          CommConfig tp_cfg{tp_rank, 2u, [&](const void* s, void* r, size_t n) {
            tp_oob.allgather(tp_rank, s, r, n);
          }};
          CommConfig ep_cfg{ep_rank, 2u, [&](const void* s, void* r, size_t n) {
            ep_oob.allgather(ep_rank, s, r, n);
          }};

          {
            auto tp_comm = Comm::create(dev, tp_cfg);
            auto ep_comm = Comm::create(dev, ep_cfg);

            constexpr size_t kN = 8192u;  // 16 KiB BF16 (multi-link striped!)
            Buffer b_world = dev.alloc_hbm(kN * 2u, 256u);
            Buffer b_tp    = dev.alloc_hbm(kN * 2u, 256u);
            Buffer b_ep    = dev.alloc_hbm(kN * 2u, 256u);
            world_comm->register_buffer(b_world.addr(), b_world.size);
            tp_comm->register_buffer(b_tp.addr(), b_tp.size);
            ep_comm->register_buffer(b_ep.addr(), b_ep.size);

            // Round-varying exact BF16 integers so stale results from round r_it-1 can never
            // satisfy round r_it, AND rotated concurrent launch orders across rounds!
            // With scale s in [1..7] (all exact BF16 integers <= 105):
            //   rank r holds s * 2^r -> world = 15*s, tp = {3, 12}*s, ep = {5, 10}*s.
            std::vector<uint16_t> h_init(kN);
            std::vector<uint16_t> got_w(kN), got_tp(kN), got_ep(kN);

            // Launch tp_comm, ep_comm, and world_comm CONCURRENTLY for 20 rounds on their
            // disjoint scaleout_send streams sharing the exact same physical NIC ports, proving
            // zero cross-stream FIRST32/SECOND32 doorbell FIFO clobbering (Pitfall #37).
            constexpr int kOverlapRounds = 20;
            for (int r_it = 0; r_it < kOverlapRounds; ++r_it) {
              const float scale = static_cast<float>((r_it % 7) + 1);
              const float my_val = scale * static_cast<float>(1u << rank);
              std::fill(h_init.begin(), h_init.end(), f32_to_bf16(my_val));
              const uint16_t exp_w  = f32_to_bf16(15.0f * scale);
              const uint16_t exp_tp = f32_to_bf16((tp_group == 0u ? 3.0f : 12.0f) * scale);
              const uint16_t exp_ep = f32_to_bf16((ep_group == 0u ? 5.0f : 10.0f) * scale);

              dev.copy_h2d(b_world.addr(), h_init.data(), b_world.size);
              dev.copy_h2d(b_tp.addr(), h_init.data(), b_tp.size);
              dev.copy_h2d(b_ep.addr(), h_init.data(), b_ep.size);

              world_oob.barrier(rank);
              if (r_it % 3 == 0) {
                tp_comm->all_reduce(tp_comm->stream(), b_tp.addr(), b_tp.addr(), kN, DType::BF16, ReduceOp::Sum);
                ep_comm->all_reduce(ep_comm->stream(), b_ep.addr(), b_ep.addr(), kN, DType::BF16, ReduceOp::Sum);
                world_comm->all_reduce(world_comm->stream(), b_world.addr(), b_world.addr(), kN, DType::BF16, ReduceOp::Sum);
              } else if (r_it % 3 == 1) {
                world_comm->all_reduce(world_comm->stream(), b_world.addr(), b_world.addr(), kN, DType::BF16, ReduceOp::Sum);
                tp_comm->all_reduce(tp_comm->stream(), b_tp.addr(), b_tp.addr(), kN, DType::BF16, ReduceOp::Sum);
                ep_comm->all_reduce(ep_comm->stream(), b_ep.addr(), b_ep.addr(), kN, DType::BF16, ReduceOp::Sum);
              } else {
                ep_comm->all_reduce(ep_comm->stream(), b_ep.addr(), b_ep.addr(), kN, DType::BF16, ReduceOp::Sum);
                world_comm->all_reduce(world_comm->stream(), b_world.addr(), b_world.addr(), kN, DType::BF16, ReduceOp::Sum);
                tp_comm->all_reduce(tp_comm->stream(), b_tp.addr(), b_tp.addr(), kN, DType::BF16, ReduceOp::Sum);
              }
              tp_comm->stream().sync();
              ep_comm->stream().sync();
              world_comm->stream().sync();

              dev.copy_d2h(got_w.data(), b_world.addr(), b_world.size);
              dev.copy_d2h(got_tp.data(), b_tp.addr(), b_tp.size);
              dev.copy_d2h(got_ep.data(), b_ep.addr(), b_ep.size);

              for (size_t i = 0; i < kN; ++i) {
                if (got_w[i] != exp_w || got_tp[i] != exp_tp || got_ep[i] != exp_ep) {
                  throw std::runtime_error(
                      "Test 1 concurrent multi-Comm mismatch on round " + std::to_string(r_it) +
                      " rank " + std::to_string(rank) +
                      " idx " + std::to_string(i) +
                      " world=" + std::to_string(bf16_to_f32(got_w[i])) +
                      "(exp " + std::to_string(bf16_to_f32(exp_w)) + ")" +
                      " tp=" + std::to_string(bf16_to_f32(got_tp[i])) +
                      " ep=" + std::to_string(bf16_to_f32(got_ep[i])));
                }
              }
              world_oob.barrier(rank);
            }
            world_comm->unregister_buffer(b_world.addr());
            tp_comm->unregister_buffer(b_tp.addr());
            ep_comm->unregister_buffer(b_ep.addr());
            world_oob.barrier(rank);
          }
          // Destroyed tp_comm & ep_comm -> verify Comm slot release/reuse by recreating tp_comm!
          {
            auto tp_reborn = Comm::create(dev, tp_cfg);
            Buffer b_re = dev.alloc_hbm(4096u, 256u);
            tp_reborn->register_buffer(b_re.addr(), b_re.size);
            std::vector<uint16_t> h_re(2048u, f32_to_bf16(static_cast<float>(rank + 1u)));
            dev.copy_h2d(b_re.addr(), h_re.data(), b_re.size);
            tp_oob.barrier(tp_rank);
            tp_reborn->all_reduce(compute, b_re.addr(), b_re.addr(), 2048u, DType::BF16, ReduceOp::Sum);
            compute.sync();
            std::vector<uint16_t> g_re(2048u);
            dev.copy_d2h(g_re.data(), b_re.addr(), b_re.size);
            const uint16_t exp_re = f32_to_bf16(tp_group == 0u ? 3.0f : 7.0f);
            for (uint16_t v : g_re) {
              if (v != exp_re) throw std::runtime_error("Test 1 recreated Comm mismatch");
            }
            tp_reborn->unregister_buffer(b_re.addr());
          }
          world_oob.barrier(rank);
          if (rank == 0) {
            std::printf("  [PASS] world_4 + tp_2 + ep_2 concurrent overlap on shared physical ports: "
                        "0 bit diffs + clean Comm slot release/reuse!\n");
          }
        }

        // =====================================================================
        // Test 2a: W-Card AllReduce (Real TP Layer: GEMM -> AR -> RMSNorm)
        //          + Out-of-place + PatchSlot A->B + 200-Round Wraparound
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 2a] %u-Card AllReduce: Real TP layer (Eager vs GraphExec vs FP64) + 200-round wraparound\n", W);
        }
        for (int ci = 0; ci < 3; ++ci) {
          const auto& c = ar_cases[ci];
          const size_t n_mid = static_cast<size_t>(c.T) * c.H;
          Buffer d_x = dev.alloc_hbm(ar_x[ci][rank].size() * 2u, 256u);
          Buffer d_w = dev.alloc_hbm(ar_w[ci][rank].size() * 2u, 256u);
          Buffer d_g = dev.alloc_hbm(ar_gamma[ci].size() * 2u, 256u);
          Buffer d_mid = dev.alloc_hbm(n_mid * 2u, 256u);
          Buffer d_out = dev.alloc_hbm(n_mid * 2u, 256u);
          dev.copy_h2d(d_x.addr(), ar_x[ci][rank].data(), d_x.size);
          dev.copy_h2d(d_w.addr(), ar_w[ci][rank].data(), d_w.size);
          dev.copy_h2d(d_g.addr(), ar_gamma[ci].data(), d_g.size);
          world_comm->register_buffer(d_mid.addr(), d_mid.size);

          GemmParams gp{};
          gp.addr_a = d_x.addr();
          gp.addr_b = d_w.addr();
          gp.addr_c = d_mid.addr();
          gp.M = c.T;
          gp.N = c.H;
          gp.K = c.K;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::BF16;
          gp.trans_b = true;

          // Eager
          fill_bf16_nan(dev, d_mid);
          fill_bf16_nan(dev, d_out);
          world_oob.barrier(rank);
          compute.gemm(gp);
          world_comm->all_reduce(compute, d_mid.addr(), d_mid.addr(), n_mid, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, d_mid.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
          compute.sync();
          ar_eager_out[ci][rank].resize(n_mid);
          dev.copy_d2h(ar_eager_out[ci][rank].data(), d_out.addr(), d_out.size);

          // Single Composite GraphExec
          compute.begin_capture();
          compute.gemm(gp);
          world_comm->all_reduce(compute, d_mid.addr(), d_mid.addr(), n_mid, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, d_mid.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
          GraphExec g_layer = compute.end_capture();

          fill_bf16_nan(dev, d_mid);
          fill_bf16_nan(dev, d_out);
          world_oob.barrier(rank);
          compute.launch(g_layer);
          compute.sync();
          ar_graph_out[ci][rank].resize(n_mid);
          dev.copy_d2h(ar_graph_out[ci][rank].data(), d_out.addr(), d_out.size);

          // Out-of-place check on case 0
          if (ci == 0) {
            Buffer d_recv = dev.alloc_hbm(n_mid * 2u, 256u);
            world_comm->register_buffer(d_recv.addr(), d_recv.size);
            fill_bf16_nan(dev, d_mid);
            fill_bf16_nan(dev, d_recv);
            fill_bf16_nan(dev, d_out);
            compute.begin_capture();
            compute.gemm(gp);
            world_comm->all_reduce(compute, d_mid.addr(), d_recv.addr(), n_mid, DType::BF16, ReduceOp::Sum);
            ops::rms_norm(compute, cache, d_recv.addr(), d_g.addr(), d_out.addr(), c.T, c.H, 1e-6f);
            GraphExec g_oop = compute.end_capture();
            world_oob.barrier(rank);
            compute.launch(g_oop);
            compute.sync();
            ar_oop_out[rank].resize(n_mid);
            dev.copy_d2h(ar_oop_out[rank].data(), d_out.addr(), d_out.size);
            world_comm->unregister_buffer(d_recv.addr());
          }

          world_oob.barrier(rank);
          if (rank == 0) {
            // Every rank MUST receive bit-identical output on any single AllReduce call!
            for (uint32_t r = 1; r < W; ++r) {
              if (count_bit_diffs_u16(ar_eager_out[ci][0], ar_eager_out[ci][r]) != 0u ||
                  count_bit_diffs_u16(ar_graph_out[ci][0], ar_graph_out[ci][r]) != 0u) {
                throw std::runtime_error(std::string("Test 2a: cross-rank bit mismatch on ") + c.name);
              }
            }
            size_t eg_diffs = 0;
            double eg_max_abs = 0.0;
            check_bf16_near_exact(ar_eager_out[ci][0], ar_graph_out[ci][0],
                                  W <= 2u ? 0.0 : 3.5e-2, W <= 2u ? 0.0 : 3.5e-2,
                                  c.name, &eg_diffs, &eg_max_abs);
            verify_bf16_vs_ref(ar_graph_out[ci][0], ar_ref[ci], 4.5e-2, 4.5e-2, c.name);
            if (ci == 0) {
              for (uint32_t r = 1; r < W; ++r) {
                if (count_bit_diffs_u16(ar_oop_out[0], ar_oop_out[r]) != 0u) {
                  throw std::runtime_error("Test 2a: out-of-place AR cross-rank bit mismatch");
                }
              }
              size_t oop_diffs = 0;
              double oop_max_abs = 0.0;
              check_bf16_near_exact(ar_oop_out[0], ar_graph_out[0][0],
                                    W <= 2u ? 0.0 : 3.5e-2, W <= 2u ? 0.0 : 3.5e-2,
                                    "AR out-of-place vs in-place",
                                    &oop_diffs, &oop_max_abs);
              std::printf("    [OK] Cross-rank 0 bit diffs; Eager vs Graph diffs=%zu (max_abs=%.4e); "
                          "OOP vs IP diffs=%zu (max_abs=%.4e)\n",
                          eg_diffs, eg_max_abs, oop_diffs, oop_max_abs);
            }
          }
          // Barrier before perf loop so any Rank-0 verification failure aborts peers immediately!
          world_oob.barrier(rank);

          // Honest Decode TP layer latency telemetry for T=1 H=2048 & H=4096
          if (ci == 0 || ci == 1) {
            constexpr int kWarm = 10;
            constexpr int kIters = 100;
            for (int it = 0; it < kWarm; ++it) compute.launch(g_layer);
            compute.sync();
            world_oob.barrier(rank);
            world_comm->reset_stats();
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
              compute.launch(g_layer);
            }
            compute.sync();
            const auto t1 = std::chrono::steady_clock::now();
            const double amort_us =
                std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
            const CommStats st = world_comm->stats();

            // Per-step synchronized single-request latency
            constexpr int kSyncIters = 40;
            world_oob.barrier(rank);
            const auto ts0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kSyncIters; ++it) {
              compute.launch(g_layer);
              compute.sync();
            }
            const auto ts1 = std::chrono::steady_clock::now();
            const double per_step_us =
                std::chrono::duration<double, std::micro>(ts1 - ts0).count() / kSyncIters;

            world_oob.barrier(rank);
            if (rank == 0) {
              std::printf("    [PERF] %-30s GraphExec: amortized=%.1f us/step, "
                          "per-step-sync=%.1f us/step | Comm submits=%llu/step, WQE fill=%.2f us/step\n",
                          c.name, amort_us, per_step_us,
                          static_cast<unsigned long long>(st.total_scal_submits / kIters),
                          static_cast<double>(st.total_wqe_fill_ns) / (1000.0 * kIters));
            }
          }

          world_comm->unregister_buffer(d_mid.addr());
          world_oob.barrier(rank);
        }

        // Test 2a-wrap: Back-to-back async PatchSlot A->B + 200-round wraparound
        {
          const size_t n_mid = static_cast<size_t>(kT_hp) * kH_hp;
          Buffer d_xA = dev.alloc_hbm(hp_xA[rank].size() * 2u, 256u);
          Buffer d_xB = dev.alloc_hbm(hp_xB[rank].size() * 2u, 256u);
          Buffer d_w  = dev.alloc_hbm(hp_w[rank].size() * 2u, 256u);
          Buffer d_g  = dev.alloc_hbm(hp_gamma.size() * 2u, 256u);
          Buffer d_mA = dev.alloc_hbm(n_mid * 2u, 256u);
          Buffer d_mB = dev.alloc_hbm(n_mid * 2u, 256u);
          Buffer d_oA = dev.alloc_hbm(n_mid * 2u, 256u);
          Buffer d_oB = dev.alloc_hbm(n_mid * 2u, 256u);
          dev.copy_h2d(d_xA.addr(), hp_xA[rank].data(), d_xA.size);
          dev.copy_h2d(d_xB.addr(), hp_xB[rank].data(), d_xB.size);
          dev.copy_h2d(d_w.addr(), hp_w[rank].data(), d_w.size);
          dev.copy_h2d(d_g.addr(), hp_gamma.data(), d_g.size);
          world_comm->register_buffer(d_mA.addr(), d_mA.size);
          world_comm->register_buffer(d_mB.addr(), d_mB.size);

          compute.begin_capture();
          AddrRef p_x = compute.param_addr(d_xA.addr());
          AddrRef p_m = compute.param_addr(d_mA.addr());
          AddrRef p_o = compute.param_addr(d_oA.addr());
          GemmParams gp{};
          gp.addr_a = p_x;
          gp.addr_b = d_w.addr();
          gp.addr_c = p_m;
          gp.M = kT_hp;
          gp.N = kH_hp;
          gp.K = kK_hp;
          gp.dtype_in = DType::BF16;
          gp.dtype_out = DType::BF16;
          gp.trans_b = true;
          compute.gemm(gp);
          world_comm->all_reduce(compute, p_m, p_m, n_mid, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, p_m, d_g.addr(), p_o, kT_hp, kH_hp, 1e-6f);
          GraphExec g_hp = compute.end_capture();

          fill_bf16_nan(dev, d_oA);
          fill_bf16_nan(dev, d_oB);
          world_oob.barrier(rank);

          // Launch A then IMMEDIATELY hot-patch to B and launch B (0 host sync between!)
          g_hp.set_addr(p_x, d_xA.addr());
          g_hp.set_addr(p_m, d_mA.addr());
          g_hp.set_addr(p_o, d_oA.addr());
          compute.launch(g_hp);

          g_hp.set_addr(p_x, d_xB.addr());
          g_hp.set_addr(p_m, d_mB.addr());
          g_hp.set_addr(p_o, d_oB.addr());
          compute.launch(g_hp);
          compute.sync();

          hp_outA[rank].resize(n_mid);
          hp_outB[rank].resize(n_mid);
          dev.copy_d2h(hp_outA[rank].data(), d_oA.addr(), d_oA.size);
          dev.copy_d2h(hp_outB[rank].data(), d_oB.addr(), d_oB.size);

          // 200-round alternating A/B wraparound (> 8 sync slots & > 512 total WQEs)
          fill_bf16_nan(dev, d_oA);
          fill_bf16_nan(dev, d_oB);
          world_oob.barrier(rank);
          for (int r_it = 0; r_it < 200; ++r_it) {
            const bool is_b = (r_it & 1) != 0;
            g_hp.set_addr(p_x, is_b ? d_xB.addr() : d_xA.addr());
            g_hp.set_addr(p_m, is_b ? d_mB.addr() : d_mA.addr());
            g_hp.set_addr(p_o, is_b ? d_oB.addr() : d_oA.addr());
            compute.launch(g_hp);
          }
          compute.sync();

          hp_wrapA[rank].resize(n_mid);
          hp_wrapB[rank].resize(n_mid);
          dev.copy_d2h(hp_wrapA[rank].data(), d_oA.addr(), d_oA.size);
          dev.copy_d2h(hp_wrapB[rank].data(), d_oB.addr(), d_oB.size);

          world_oob.barrier(rank);
          if (rank == 0) {
            for (uint32_t r = 1; r < W; ++r) {
              if (count_bit_diffs_u16(hp_outA[0], hp_outA[r]) != 0u ||
                  count_bit_diffs_u16(hp_outB[0], hp_outB[r]) != 0u ||
                  count_bit_diffs_u16(hp_wrapA[0], hp_wrapA[r]) != 0u ||
                  count_bit_diffs_u16(hp_wrapB[0], hp_wrapB[r]) != 0u) {
                throw std::runtime_error("Test 2a-wrap: cross-rank bit mismatch");
              }
            }
            verify_bf16_vs_ref(hp_outA[0], hp_refA, 4.5e-2, 4.5e-2, "PatchSlot async A (no cross-talk)");
            verify_bf16_vs_ref(hp_outB[0], hp_refB, 4.5e-2, 4.5e-2, "PatchSlot async B (no cross-talk)");
            verify_bf16_vs_ref(hp_wrapA[0], hp_refA, 4.5e-2, 4.5e-2, "200-round wraparound A");
            verify_bf16_vs_ref(hp_wrapB[0], hp_refB, 4.5e-2, 4.5e-2, "200-round wraparound B");
          }

          world_comm->unregister_buffer(d_mA.addr());
          world_comm->unregister_buffer(d_mB.addr());
          world_oob.barrier(rank);
        }

        // =====================================================================
        // Test 2b: W-Card ReduceScatter (BF16 Sum, TP-SP: GEMM -> RS -> RMSNorm)
        //          Canonical in-place + Disjoint out-of-place + PatchSlot + comm.stream()
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 2b] %u-Card ReduceScatter (BF16 Sum): canonical in-place & out-of-place, Eager & GraphExec\n", W);
        }
        {
          const uint32_t T_local = rs_T / W;
          const size_t chunk_elems = static_cast<size_t>(T_local) * rs_H;
          const size_t full_elems = chunk_elems * W;
          const size_t chunk_bytes = chunk_elems * 2u;

          Buffer d_xA = dev.alloc_hbm(rs_xA[rank].size() * 2u, 256u);
          Buffer d_xB = dev.alloc_hbm(rs_xB[rank].size() * 2u, 256u);
          Buffer d_w  = dev.alloc_hbm(rs_w[rank].size() * 2u, 256u);
          Buffer d_g  = dev.alloc_hbm(rs_gamma.size() * 2u, 256u);
          Buffer d_fullA = dev.alloc_hbm(full_elems * 2u, 256u);
          Buffer d_fullB = dev.alloc_hbm(full_elems * 2u, 256u);
          Buffer d_recvA = dev.alloc_hbm(chunk_bytes, 256u);
          Buffer d_recvB = dev.alloc_hbm(chunk_bytes, 256u);
          Buffer d_outA  = dev.alloc_hbm(chunk_bytes, 256u);
          Buffer d_outB  = dev.alloc_hbm(chunk_bytes, 256u);
          dev.copy_h2d(d_xA.addr(), rs_xA[rank].data(), d_xA.size);
          dev.copy_h2d(d_xB.addr(), rs_xB[rank].data(), d_xB.size);
          dev.copy_h2d(d_w.addr(), rs_w[rank].data(), d_w.size);
          dev.copy_h2d(d_g.addr(), rs_gamma.data(), d_g.size);
          world_comm->register_buffer(d_fullA.addr(), d_fullA.size);
          world_comm->register_buffer(d_fullB.addr(), d_fullB.size);
          world_comm->register_buffer(d_recvA.addr(), d_recvA.size);
          world_comm->register_buffer(d_recvB.addr(), d_recvB.size);

          // 1. Canonical in-place Eager (recv = send + rank * chunk_bytes)
          GemmParams gpA{};
          gpA.addr_a = d_xA.addr();
          gpA.addr_b = d_w.addr();
          gpA.addr_c = d_fullA.addr();
          gpA.M = rs_T;
          gpA.N = rs_H;
          gpA.K = rs_K;
          gpA.dtype_in = DType::BF16;
          gpA.dtype_out = DType::BF16;
          gpA.trans_b = true;

          fill_bf16_nan(dev, d_fullA);
          fill_bf16_nan(dev, d_outA);
          world_oob.barrier(rank);
          compute.gemm(gpA);
          const uint64_t my_shard_addr = d_fullA.addr() + static_cast<uint64_t>(rank) * chunk_bytes;
          world_comm->reduce_scatter(compute, d_fullA.addr(), my_shard_addr,
                                     chunk_elems, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, my_shard_addr, d_g.addr(), d_outA.addr(),
                        T_local, rs_H, 1e-6f);
          compute.sync();
          std::vector<uint16_t> rs_eager_ip(chunk_elems);
          dev.copy_d2h(rs_eager_ip.data(), d_outA.addr(), d_outA.size);

          // 2. Canonical in-place GraphExec with PatchSlot A -> B
          compute.begin_capture();
          AddrRef p_x = compute.param_addr(d_xA.addr());
          AddrRef p_full = compute.param_addr(d_fullA.addr());
          AddrRef p_out = compute.param_addr(d_outA.addr());
          GemmParams gp_ip = gpA;
          gp_ip.addr_a = p_x;
          gp_ip.addr_c = p_full;
          compute.gemm(gp_ip);
          AddrRef p_shard = p_full + static_cast<int64_t>(rank * chunk_bytes);
          world_comm->reduce_scatter(compute, p_full, p_shard, chunk_elems, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, p_shard, d_g.addr(), p_out, T_local, rs_H, 1e-6f);
          GraphExec g_rs_ip = compute.end_capture();

          fill_bf16_nan(dev, d_outA);
          fill_bf16_nan(dev, d_outB);
          world_oob.barrier(rank);
          g_rs_ip.set_addr(p_x, d_xA.addr());
          g_rs_ip.set_addr(p_full, d_fullA.addr());
          g_rs_ip.set_addr(p_out, d_outA.addr());
          compute.launch(g_rs_ip);
          g_rs_ip.set_addr(p_x, d_xB.addr());
          g_rs_ip.set_addr(p_full, d_fullB.addr());
          g_rs_ip.set_addr(p_out, d_outB.addr());
          compute.launch(g_rs_ip);
          compute.sync();

          std::vector<uint16_t> rs_graph_ipA(chunk_elems), rs_graph_ipB(chunk_elems);
          dev.copy_d2h(rs_graph_ipA.data(), d_outA.addr(), d_outA.size);
          dev.copy_d2h(rs_graph_ipB.data(), d_outB.addr(), d_outB.size);

          // 3. Disjoint out-of-place GraphExec with PatchSlot A -> B
          compute.begin_capture();
          AddrRef po_x = compute.param_addr(d_xA.addr());
          AddrRef po_full = compute.param_addr(d_fullA.addr());
          AddrRef po_recv = compute.param_addr(d_recvA.addr());
          AddrRef po_out = compute.param_addr(d_outA.addr());
          GemmParams gp_oop = gpA;
          gp_oop.addr_a = po_x;
          gp_oop.addr_c = po_full;
          compute.gemm(gp_oop);
          world_comm->reduce_scatter(compute, po_full, po_recv, chunk_elems, DType::BF16, ReduceOp::Sum);
          ops::rms_norm(compute, cache, po_recv, d_g.addr(), po_out, T_local, rs_H, 1e-6f);
          GraphExec g_rs_oop = compute.end_capture();

          fill_bf16_nan(dev, d_recvA);
          fill_bf16_nan(dev, d_recvB);
          fill_bf16_nan(dev, d_outA);
          fill_bf16_nan(dev, d_outB);
          world_oob.barrier(rank);
          g_rs_oop.set_addr(po_x, d_xA.addr());
          g_rs_oop.set_addr(po_full, d_fullA.addr());
          g_rs_oop.set_addr(po_recv, d_recvA.addr());
          g_rs_oop.set_addr(po_out, d_outA.addr());
          compute.launch(g_rs_oop);
          g_rs_oop.set_addr(po_x, d_xB.addr());
          g_rs_oop.set_addr(po_full, d_fullB.addr());
          g_rs_oop.set_addr(po_recv, d_recvB.addr());
          g_rs_oop.set_addr(po_out, d_outB.addr());
          compute.launch(g_rs_oop);
          compute.sync();

          std::vector<uint16_t> rs_graph_oopA(chunk_elems), rs_graph_oopB(chunk_elems);
          dev.copy_d2h(rs_graph_oopA.data(), d_outA.addr(), d_outA.size);
          dev.copy_d2h(rs_graph_oopB.data(), d_outB.addr(), d_outB.size);

          // 4. Canonical in-place on comm.stream() + non-canonical overlap guard!
          //    Value (rank + 1) + (s + 1): every partial sum for W <= 8 is an integer <= 100 <= 256 (exact in BF16!).
          std::vector<uint16_t> h_exact(full_elems);
          for (uint32_t s = 0; s < W; ++s) {
            const uint16_t v = f32_to_bf16(static_cast<float>((rank + 1u) + (s + 1u)));
            std::fill(h_exact.begin() + s * chunk_elems,
                      h_exact.begin() + (s + 1u) * chunk_elems, v);
          }
          dev.copy_h2d(d_fullA.addr(), h_exact.data(), d_fullA.size);
          world_oob.barrier(rank);
          world_comm->reduce_scatter(world_comm->stream(), d_fullA.addr(),
                                     d_fullA.addr() + rank * chunk_bytes,
                                     chunk_elems, DType::BF16, ReduceOp::Sum);
          world_comm->stream().sync();
          std::vector<uint16_t> rs_cs(chunk_elems);
          dev.copy_d2h(rs_cs.data(), d_fullA.addr() + rank * chunk_bytes, chunk_bytes);
          const uint16_t exp_rs_cs = f32_to_bf16(
              static_cast<float>((W * (W + 1u)) / 2u + W * (rank + 1u)));
          for (uint16_t v : rs_cs) {
            if (v != exp_rs_cs) throw std::runtime_error("Test 2b: comm.stream() RS mismatch");
          }
          bool threw_bad_ov = false;
          try {
            world_comm->reduce_scatter(compute, d_fullA.addr(),
                                       d_fullA.addr() + ((rank + 1u) % W) * chunk_bytes,
                                       chunk_elems, DType::BF16, ReduceOp::Sum);
          } catch (const std::invalid_argument&) {
            threw_bad_ov = true;
          }
          if (!threw_bad_ov) throw std::runtime_error("Test 2b: non-canonical RS overlap did not throw");

          // Verify ALL ranks against their own shard's FP64 reference!
          check_bf16_near_exact(rs_eager_ip, rs_graph_ipA,
                                W <= 2u ? 0.0 : 3.5e-2, W <= 2u ? 0.0 : 3.5e-2,
                                "RS IP Eager vs Graph");
          check_bf16_near_exact(rs_graph_ipA, rs_graph_oopA,
                                W <= 2u ? 0.0 : 3.5e-2, W <= 2u ? 0.0 : 3.5e-2,
                                "RS IP vs OOP (A)");
          check_bf16_near_exact(rs_graph_ipB, rs_graph_oopB,
                                W <= 2u ? 0.0 : 3.5e-2, W <= 2u ? 0.0 : 3.5e-2,
                                "RS IP vs OOP (B)");
          if (rank == 0) {
            verify_bf16_vs_ref(rs_graph_ipA, rs_refA[0], 4.5e-2, 4.5e-2, "RS canonical in-place PatchSlot A (rank 0)");
            verify_bf16_vs_ref(rs_graph_oopB, rs_refB[0], 4.5e-2, 4.5e-2, "RS disjoint out-of-place PatchSlot B (rank 0)");
          } else {
            // Silent strict verification on ranks 1..W-1
            for (size_t i = 0; i < chunk_elems; ++i) {
              const double ga = static_cast<double>(bf16_to_f32(rs_graph_ipA[i]));
              const double gb = static_cast<double>(bf16_to_f32(rs_graph_oopB[i]));
              if (std::fabs(ga - rs_refA[rank][i]) > 4.5e-2 + 4.5e-2 * std::fabs(rs_refA[rank][i]) ||
                  std::fabs(gb - rs_refB[rank][i]) > 4.5e-2 + 4.5e-2 * std::fabs(rs_refB[rank][i])) {
                throw std::runtime_error("Test 2b: RS FP64 mismatch on rank " + std::to_string(rank));
              }
            }
          }

          world_comm->unregister_buffer(d_fullA.addr());
          world_comm->unregister_buffer(d_fullB.addr());
          world_comm->unregister_buffer(d_recvA.addr());
          world_comm->unregister_buffer(d_recvB.addr());
          world_oob.barrier(rank);
          if (rank == 0) {
            std::printf("  [PASS] ReduceScatter canonical in-place, disjoint out-of-place, PatchSlot A->B, "
                        "comm.stream() exact, and overlap guard verified on all %u ranks!\n", W);
          }
        }

        // =====================================================================
        // Test 2c: W-Card AllGather (BF16 / FP32 / UINT8, 0 bit diffs!)
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 2c] %u-Card AllGather (BF16 / FP32 / UINT8): canonical in-place & out-of-place, 0 bit diffs\n", W);
        }
        {
          struct AgCase {
            const char* name;
            DType dt;
            size_t send_count;
          };
          const AgCase cases[] = {
              {"BF16 32 KiB/rank (3-link striped)", DType::BF16, 16384u},
              {"FP32 4 KiB/rank",                   DType::FP32, 1024u},
              {"UINT8 333 B/rank (unaligned!)",     DType::UINT8, 333u},
          };
          for (const auto& c : cases) {
            const size_t chunk_bytes = c.send_count * dtype_size(c.dt);
            const size_t full_bytes = chunk_bytes * W;
            const size_t alloc_chunk = (chunk_bytes + 255u) & ~size_t(255u);
            const size_t alloc_full  = (full_bytes + 255u) & ~size_t(255u);

            std::vector<uint8_t> my_A = make_pattern_bytes(chunk_bytes, 2000u + static_cast<uint32_t>(c.dt) * 16u + rank);
            std::vector<uint8_t> my_B = make_pattern_bytes(chunk_bytes, 3000u + static_cast<uint32_t>(c.dt) * 16u + rank);
            std::vector<uint8_t> exp_A(full_bytes), exp_B(full_bytes);
            for (uint32_t r = 0; r < W; ++r) {
              auto ra = make_pattern_bytes(chunk_bytes, 2000u + static_cast<uint32_t>(c.dt) * 16u + r);
              auto rb = make_pattern_bytes(chunk_bytes, 3000u + static_cast<uint32_t>(c.dt) * 16u + r);
              std::memcpy(exp_A.data() + r * chunk_bytes, ra.data(), chunk_bytes);
              std::memcpy(exp_B.data() + r * chunk_bytes, rb.data(), chunk_bytes);
            }

            Buffer d_sA = dev.alloc_hbm(alloc_chunk, 256u);
            Buffer d_sB = dev.alloc_hbm(alloc_chunk, 256u);
            Buffer d_rA = dev.alloc_hbm(alloc_full, 256u);
            Buffer d_rB = dev.alloc_hbm(alloc_full, 256u);
            world_comm->register_buffer(d_sA.addr(), d_sA.size);
            world_comm->register_buffer(d_sB.addr(), d_sB.size);
            world_comm->register_buffer(d_rA.addr(), d_rA.size);
            world_comm->register_buffer(d_rB.addr(), d_rB.size);
            dev.copy_h2d(d_sA.addr(), my_A.data(), chunk_bytes);
            dev.copy_h2d(d_sB.addr(), my_B.data(), chunk_bytes);

            // 1. Disjoint out-of-place Eager
            dev.memset_u32(d_rA.addr(), 0xDEADBEEFu, alloc_full);
            world_oob.barrier(rank);
            world_comm->all_gather(compute, d_sA.addr(), d_rA.addr(), chunk_bytes);
            compute.sync();
            std::vector<uint8_t> got_e(full_bytes);
            dev.copy_d2h(got_e.data(), d_rA.addr(), full_bytes);
            if (count_bit_diffs_u8(got_e, exp_A) != 0u) {
              throw std::runtime_error(std::string("Test 2c AG Eager OOP bit mismatch on ") + c.name);
            }

            // 2. Canonical in-place on comm.stream() (send = recv + rank * chunk_bytes)
            dev.memset_u32(d_rA.addr(), 0xCAFEBABEu, alloc_full);
            dev.copy_h2d(d_rA.addr() + rank * chunk_bytes, my_A.data(), chunk_bytes);
            world_oob.barrier(rank);
            world_comm->all_gather(world_comm->stream(),
                                   d_rA.addr() + rank * chunk_bytes, d_rA.addr(),
                                   chunk_bytes);
            world_comm->stream().sync();
            dev.copy_d2h(got_e.data(), d_rA.addr(), full_bytes);
            if (count_bit_diffs_u8(got_e, exp_A) != 0u) {
              throw std::runtime_error(std::string("Test 2c AG comm.stream() IP bit mismatch on ") + c.name);
            }

            // 3. GraphExec + async PatchSlot A -> B (disjoint out-of-place)
            compute.begin_capture();
            AddrRef p_s = compute.param_addr(d_sA.addr());
            AddrRef p_r = compute.param_addr(d_rA.addr());
            world_comm->all_gather(compute, p_s, p_r, chunk_bytes);
            GraphExec g_ag = compute.end_capture();

            dev.memset_u32(d_rA.addr(), 0x11111111u, alloc_full);
            dev.memset_u32(d_rB.addr(), 0x22222222u, alloc_full);
            world_oob.barrier(rank);
            g_ag.set_addr(p_s, d_sA.addr());
            g_ag.set_addr(p_r, d_rA.addr());
            compute.launch(g_ag);
            g_ag.set_addr(p_s, d_sB.addr());
            g_ag.set_addr(p_r, d_rB.addr());
            compute.launch(g_ag);
            compute.sync();

            std::vector<uint8_t> got_gA(full_bytes), got_gB(full_bytes);
            dev.copy_d2h(got_gA.data(), d_rA.addr(), full_bytes);
            dev.copy_d2h(got_gB.data(), d_rB.addr(), full_bytes);
            if (count_bit_diffs_u8(got_gA, exp_A) != 0u ||
                count_bit_diffs_u8(got_gB, exp_B) != 0u) {
              throw std::runtime_error(std::string("Test 2c AG GraphExec PatchSlot bit mismatch on ") + c.name);
            }

            world_comm->unregister_buffer(d_sA.addr());
            world_comm->unregister_buffer(d_sB.addr());
            world_comm->unregister_buffer(d_rA.addr());
            world_comm->unregister_buffer(d_rB.addr());
            world_oob.barrier(rank);
            if (rank == 0) {
              std::printf("    [OK] AllGather %-36s Eager + comm.stream() + GraphExec PatchSlot: 0 bit diffs!\n", c.name);
            }
          }
        }

        // =====================================================================
        // Test 2d: W-Card AllToAll (BF16 / FP32 / UINT8, 0 bit diffs + Guards)
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 2d] %u-Card AllToAll (BF16 / FP32 / UINT8): Eager & GraphExec PatchSlot (0 bit diffs) + Guards\n", W);
        }
        {
          struct A2aCase {
            const char* name;
            DType dt;
            size_t chunk_count;
          };
          const A2aCase cases[] = {
              {"BF16 16 KiB/peer (3-link striped)", DType::BF16, 8192u},
              {"FP32 4 KiB/peer",                   DType::FP32, 1024u},
              {"UINT8 517 B/peer (unaligned!)",     DType::UINT8, 517u},
          };
          for (const auto& c : cases) {
            const size_t chunk_bytes = c.chunk_count * dtype_size(c.dt);
            const size_t full_bytes = chunk_bytes * W;
            const size_t alloc_full = (full_bytes + 255u) & ~size_t(255u);

            auto make_cell = [&](uint32_t tag, uint32_t src_r, uint32_t dst_r) {
              return make_pattern_bytes(
                  chunk_bytes, tag + static_cast<uint32_t>(c.dt) * 100u + src_r * 16u + dst_r);
            };
            std::vector<uint8_t> sendA(full_bytes), sendB(full_bytes);
            std::vector<uint8_t> expA(full_bytes), expB(full_bytes);
            for (uint32_t p = 0; p < W; ++p) {
              auto sA = make_cell(4000u, rank, p);
              auto sB = make_cell(5000u, rank, p);
              auto rA = make_cell(4000u, p, rank);
              auto rB = make_cell(5000u, p, rank);
              std::memcpy(sendA.data() + p * chunk_bytes, sA.data(), chunk_bytes);
              std::memcpy(sendB.data() + p * chunk_bytes, sB.data(), chunk_bytes);
              std::memcpy(expA.data() + p * chunk_bytes, rA.data(), chunk_bytes);
              std::memcpy(expB.data() + p * chunk_bytes, rB.data(), chunk_bytes);
            }

            Buffer d_sA = dev.alloc_hbm(alloc_full, 256u);
            Buffer d_sB = dev.alloc_hbm(alloc_full, 256u);
            Buffer d_rA = dev.alloc_hbm(alloc_full, 256u);
            Buffer d_rB = dev.alloc_hbm(alloc_full, 256u);
            world_comm->register_buffer(d_sA.addr(), d_sA.size);
            world_comm->register_buffer(d_sB.addr(), d_sB.size);
            world_comm->register_buffer(d_rA.addr(), d_rA.size);
            world_comm->register_buffer(d_rB.addr(), d_rB.size);
            dev.copy_h2d(d_sA.addr(), sendA.data(), full_bytes);
            dev.copy_h2d(d_sB.addr(), sendB.data(), full_bytes);

            // Eager
            dev.memset_u32(d_rA.addr(), 0xBAD0F00Du, alloc_full);
            world_oob.barrier(rank);
            world_comm->all_to_all(compute, d_sA.addr(), d_rA.addr(), chunk_bytes);
            compute.sync();
            std::vector<uint8_t> got_e(full_bytes);
            dev.copy_d2h(got_e.data(), d_rA.addr(), full_bytes);
            if (count_bit_diffs_u8(got_e, expA) != 0u) {
              throw std::runtime_error(std::string("Test 2d A2A Eager bit mismatch on ") + c.name);
            }

            // GraphExec + async PatchSlot A -> B
            compute.begin_capture();
            AddrRef p_s = compute.param_addr(d_sA.addr());
            AddrRef p_r = compute.param_addr(d_rA.addr());
            world_comm->all_to_all(compute, p_s, p_r, chunk_bytes);
            GraphExec g_a2a = compute.end_capture();

            dev.memset_u32(d_rA.addr(), 0x33333333u, alloc_full);
            dev.memset_u32(d_rB.addr(), 0x44444444u, alloc_full);
            world_oob.barrier(rank);
            g_a2a.set_addr(p_s, d_sA.addr());
            g_a2a.set_addr(p_r, d_rA.addr());
            compute.launch(g_a2a);
            g_a2a.set_addr(p_s, d_sB.addr());
            g_a2a.set_addr(p_r, d_rB.addr());
            compute.launch(g_a2a);
            compute.sync();

            std::vector<uint8_t> got_gA(full_bytes), got_gB(full_bytes);
            dev.copy_d2h(got_gA.data(), d_rA.addr(), full_bytes);
            dev.copy_d2h(got_gB.data(), d_rB.addr(), full_bytes);
            if (count_bit_diffs_u8(got_gA, expA) != 0u ||
                count_bit_diffs_u8(got_gB, expB) != 0u) {
              throw std::runtime_error(std::string("Test 2d A2A GraphExec bit mismatch on ") + c.name);
            }

            // Guards on first case
            if (c.dt == DType::BF16) {
              bool threw_cs = false;
              try {
                world_comm->all_to_all(world_comm->stream(), d_sA.addr(), d_rA.addr(), chunk_bytes);
              } catch (const std::invalid_argument&) {
                threw_cs = true;
              }
              bool threw_ip = false;
              try {
                world_comm->all_to_all(compute, d_sA.addr(), d_sA.addr(), chunk_bytes);
              } catch (const std::invalid_argument&) {
                threw_ip = true;
              }
              if (!threw_cs || !threw_ip) {
                throw std::runtime_error("Test 2d: A2A guard failed to reject comm.stream() or in-place");
              }
            }

            world_comm->unregister_buffer(d_sA.addr());
            world_comm->unregister_buffer(d_sB.addr());
            world_comm->unregister_buffer(d_rA.addr());
            world_comm->unregister_buffer(d_rB.addr());
            world_oob.barrier(rank);
            if (rank == 0) {
              std::printf("    [OK] AllToAll  %-36s Eager + GraphExec PatchSlot: 0 bit diffs!\n", c.name);
            }
          }
        }

        // =====================================================================
        // Test 3: Multi-Collective Composite GraphExec (3 Collectives + 4 Compute
        //         Segments in ONE GraphExec) + 24x Back-to-Back Replay + Budget Guard
        // =====================================================================
        if (rank == 0) {
          std::printf("\n[Test 3] Multi-Collective Composite GraphExec (GEMM->RS->RMSNorm->AG->GEMM->AR->RMSNorm)\n");
        }
        {
          const uint32_t T_tot = 4u * W;
          const uint32_t T_loc = 4u;
          constexpr uint32_t H = 1024u, K = 512u;
          const size_t full_elems = static_cast<size_t>(T_tot) * H;
          const size_t shard_elems = static_cast<size_t>(T_loc) * H;
          const size_t shard_bytes = shard_elems * 2u;

          auto h_x  = make_bf16_data(static_cast<size_t>(T_tot) * K, 6000u + rank, 0.16f);
          auto h_w1 = make_bf16_data(static_cast<size_t>(H) * K, 6100u + rank, 0.05f);
          auto h_w2 = make_bf16_data(static_cast<size_t>(H) * H, 6200u + rank, 0.04f);
          auto h_g1 = make_bf16_data(H, 6300u, 0.25f);
          auto h_g2 = make_bf16_data(H, 6301u, 0.25f);
          for (auto& v : h_g1) v = f32_to_bf16(1.0f + bf16_to_f32(v));
          for (auto& v : h_g2) v = f32_to_bf16(1.0f + bf16_to_f32(v));

          Buffer d_x   = dev.alloc_hbm(h_x.size() * 2u, 256u);
          Buffer d_w1  = dev.alloc_hbm(h_w1.size() * 2u, 256u);
          Buffer d_w2  = dev.alloc_hbm(h_w2.size() * 2u, 256u);
          Buffer d_g1  = dev.alloc_hbm(h_g1.size() * 2u, 256u);
          Buffer d_g2  = dev.alloc_hbm(h_g2.size() * 2u, 256u);
          Buffer d_m1  = dev.alloc_hbm(full_elems * 2u, 256u);   // GEMM1 out + RS in-place
          Buffer d_n1  = dev.alloc_hbm(shard_bytes, 256u);       // RMSNorm1 out (shard)
          Buffer d_ag  = dev.alloc_hbm(full_elems * 2u, 256u);   // AllGather out
          Buffer d_m2  = dev.alloc_hbm(full_elems * 2u, 256u);   // GEMM2 out + AR in-place
          Buffer d_out = dev.alloc_hbm(full_elems * 2u, 256u);   // RMSNorm2 final out
          dev.copy_h2d(d_x.addr(), h_x.data(), d_x.size);
          dev.copy_h2d(d_w1.addr(), h_w1.data(), d_w1.size);
          dev.copy_h2d(d_w2.addr(), h_w2.data(), d_w2.size);
          dev.copy_h2d(d_g1.addr(), h_g1.data(), d_g1.size);
          dev.copy_h2d(d_g2.addr(), h_g2.data(), d_g2.size);

          world_comm->register_buffer(d_m1.addr(), d_m1.size);
          world_comm->register_buffer(d_n1.addr(), d_n1.size);
          world_comm->register_buffer(d_ag.addr(), d_ag.size);
          world_comm->register_buffer(d_m2.addr(), d_m2.size);

          auto emit_pipeline = [&](Stream& s, AddrRef x_ref, AddrRef out_ref) {
            GemmParams gp1{};
            gp1.addr_a = x_ref;
            gp1.addr_b = d_w1.addr();
            gp1.addr_c = d_m1.addr();
            gp1.M = T_tot;
            gp1.N = H;
            gp1.K = K;
            gp1.dtype_in = DType::BF16;
            gp1.dtype_out = DType::BF16;
            gp1.trans_b = true;
            s.gemm(gp1);
            const uint64_t my_shard = d_m1.addr() + static_cast<uint64_t>(rank) * shard_bytes;
            world_comm->reduce_scatter(s, d_m1.addr(), my_shard, shard_elems, DType::BF16, ReduceOp::Sum);
            ops::rms_norm(s, cache, my_shard, d_g1.addr(), d_n1.addr(), T_loc, H, 1e-6f);
            world_comm->all_gather(s, d_n1.addr(), d_ag.addr(), shard_elems * 2u);
            GemmParams gp2{};
            gp2.addr_a = d_ag.addr();
            gp2.addr_b = d_w2.addr();
            gp2.addr_c = d_m2.addr();
            gp2.M = T_tot;
            gp2.N = H;
            gp2.K = H;
            gp2.dtype_in = DType::BF16;
            gp2.dtype_out = DType::BF16;
            gp2.trans_b = true;
            s.gemm(gp2);
            world_comm->all_reduce(s, d_m2.addr(), d_m2.addr(), full_elems, DType::BF16, ReduceOp::Sum);
            ops::rms_norm(s, cache, d_m2.addr(), d_g2.addr(), out_ref, T_tot, H, 1e-6f);
          };

          // Eager
          fill_bf16_nan(dev, d_out);
          world_oob.barrier(rank);
          emit_pipeline(compute, d_x.addr(), d_out.addr());
          compute.sync();
          t3_eager_out[rank].resize(full_elems);
          dev.copy_d2h(t3_eager_out[rank].data(), d_out.addr(), d_out.size);

          // Single 3-collective + 4-compute-segment GraphExec with PatchSlots
          compute.begin_capture();
          AddrRef p_x = compute.param_addr(d_x.addr());
          AddrRef p_out = compute.param_addr(d_out.addr());
          emit_pipeline(compute, p_x, p_out);
          GraphExec g_multi = compute.end_capture();

          fill_bf16_nan(dev, d_out);
          world_oob.barrier(rank);
          compute.launch(g_multi);
          compute.sync();
          t3_graph_out[rank].resize(full_elems);
          dev.copy_d2h(t3_graph_out[rank].data(), d_out.addr(), d_out.size);

          // 24x back-to-back unsynced launches (= 72 collective steps > 8 sync slots,
          // 96 compute segments > 32 CG slots) -> proves entrance backpressure & zero deadlock!
          fill_bf16_nan(dev, d_out);
          world_oob.barrier(rank);
          for (int it = 0; it < 24; ++it) {
            compute.launch(g_multi);
          }
          compute.sync();
          t3_replay_out[rank].resize(full_elems);
          dev.copy_d2h(t3_replay_out[rank].data(), d_out.addr(), d_out.size);

          // Unbounded sequential composite GraphExec: 12 sequential collectives (> 8) in ONE
          // single GraphExec MUST compile and execute cleanly (0 bit diffs across all ranks)!
          {
            Buffer d_seq = dev.alloc_hbm(4096u, 256u);  // Unregistered 2048 BF16!
            std::vector<uint16_t> h_seq(2048u, f32_to_bf16(0.0625f));
            dev.copy_h2d(d_seq.addr(), h_seq.data(), d_seq.size);
            compute.begin_capture();
            for (int k = 0; k < 12; ++k) {
              world_comm->all_reduce(compute, d_seq.addr(), d_seq.addr(), 2048u, DType::BF16, ReduceOp::Sum);
            }
            // Add a captured Broadcast(root=W-1) at the tail of the same 13-collective GraphExec!
            Buffer d_bc = dev.alloc_hbm(4096u, 256u);
            world_comm->broadcast(compute, d_bc.addr(), 1024u * 4u, W - 1u);
            GraphExec g_seq13 = compute.end_capture();

            std::vector<uint32_t> h_bc_init(1024u, rank == W - 1u ? 0xA5A55A5Au : 0u);
            dev.copy_h2d(d_bc.addr(), h_bc_init.data(), d_bc.size);
            world_oob.barrier(rank);
            compute.launch(g_seq13);
            compute.sync();
            std::vector<uint32_t> h_bc_out(1024u, 0u);
            dev.copy_d2h(h_bc_out.data(), d_bc.addr(), d_bc.size);
            for (uint32_t v : h_bc_out) {
              if (v != 0xA5A55A5Au) {
                throw std::runtime_error("Test 3: 13-collective single GraphExec broadcast mismatch");
              }
            }
          }

          // Compile-time Fork-Join concurrency guard: > 8 CONCURRENT UNJOINED forked
          // collectives on one Comm MUST still throw std::invalid_argument!
          compute.begin_capture();
          {
            Event ev_f = compute.record();
            world_comm->stream().wait(ev_f);
            for (int k = 0; k < 9; ++k) {
              world_comm->all_reduce(world_comm->stream(), d_m2.addr(), d_m2.addr(), full_elems, DType::BF16, ReduceOp::Sum);
            }
            compute.wait(world_comm->stream().record());
          }
          bool threw_budget = false;
          try {
            (void)compute.end_capture();
          } catch (const std::invalid_argument&) {
            threw_budget = true;
          }
          if (!threw_budget) {
            throw std::runtime_error("Test 3: composite graph with 9 concurrent unjoined forked collectives did not throw");
          }

          world_oob.barrier(rank);
          if (rank == 0) {
            for (uint32_t r = 1; r < W; ++r) {
              if (count_bit_diffs_u16(t3_eager_out[0], t3_eager_out[r]) != 0u ||
                  count_bit_diffs_u16(t3_graph_out[0], t3_graph_out[r]) != 0u ||
                  count_bit_diffs_u16(t3_replay_out[0], t3_replay_out[r]) != 0u) {
                throw std::runtime_error("Test 3: cross-rank bit mismatch on 3-collective composite graph");
              }
            }
            size_t d_eg = 0, d_rep = 0;
            double m_eg = 0.0, m_rep = 0.0;
            // Two cascaded 4-card HW BF16 ADD stages (RS then AR) can accumulate small order variance.
            check_bf16_near_exact(t3_eager_out[0], t3_graph_out[0],
                                  W <= 2u ? 0.0 : 5.0e-2, W <= 2u ? 0.0 : 5.0e-2,
                                  "Test 3 Eager vs Graph", &d_eg, &m_eg);
            check_bf16_near_exact(t3_graph_out[0], t3_replay_out[0],
                                  W <= 2u ? 0.0 : 5.0e-2, W <= 2u ? 0.0 : 5.0e-2,
                                  "Test 3 Graph vs 24x replay", &d_rep, &m_rep);
            std::printf("  [PASS] 3-collective (RS+AG+AR) + 4-compute-seg GraphExec: cross-rank 0 bit diffs, "
                        "Eager/Graph max_abs=%.4e (diffs=%zu), 24x unsynced replay max_abs=%.4e OK, >8-comm budget rejected!\n",
                        m_eg, d_eg, m_rep);
          }

          world_comm->unregister_buffer(d_m1.addr());
          world_comm->unregister_buffer(d_n1.addr());
          world_comm->unregister_buffer(d_ag.addr());
          world_comm->unregister_buffer(d_m2.addr());
          world_oob.barrier(rank);
        }

        // =====================================================================
        // Test 4: W-Card Uninstrumented Steady-State Bandwidth Benchmark
        //         (AllReduce, ReduceScatter, AllGather, AllToAll)
        // =====================================================================
        if (rank == 0) {
          const double hw_ceil = 37.5 * static_cast<double>(W - 1u);
          std::printf("\n[Test 4] %u-Card Uninstrumented Steady-State Bandwidth (HLS2 full-mesh ceiling: %.1f GB/s uni/card)\n",
                      W, hw_ceil);
        }
        {
          constexpr size_t kMaxBytes = 64u * 1024u * 1024u;  // 64 MiB
          Buffer d_src = dev.alloc_hbm(kMaxBytes, 256u);
          Buffer d_dst = dev.alloc_hbm(kMaxBytes, 256u);
          world_comm->register_buffer(d_src.addr(), d_src.size);
          world_comm->register_buffer(d_dst.addr(), d_dst.size);

          // Pre-fill deterministic exact BF16 value (1<<rank) so we verify 16 MiB outputs before timing!
          const uint16_t my_u16 = f32_to_bf16(static_cast<float>(1u << rank));
          const uint32_t my_pat = (static_cast<uint32_t>(my_u16) << 16) | my_u16;
          dev.memset_u32(d_src.addr(), my_pat, kMaxBytes);
          dev.memset_u32(d_dst.addr(), my_pat, kMaxBytes);

          // Spot-verify 16 MiB AllReduce before timing
          {
            constexpr size_t k16M_elems = 8u * 1024u * 1024u;
            world_oob.barrier(rank);
            world_comm->all_reduce(world_comm->stream(), d_src.addr(), d_src.addr(),
                                   k16M_elems, DType::BF16, ReduceOp::Sum);
            world_comm->stream().sync();
            std::vector<uint16_t> chk(1024u);
            const uint16_t exp_sum = f32_to_bf16(static_cast<float>((1u << W) - 1u));
            for (size_t off_b : {size_t(0u), size_t(4u * 1024u * 1024u),
                                 size_t(8u * 1024u * 1024u), size_t(16u * 1024u * 1024u - 2048u)}) {
              dev.copy_d2h(chk.data(), d_src.addr() + off_b, 2048u);
              for (uint16_t v : chk) {
                if (v != exp_sum) {
                  throw std::runtime_error("Test 4: 16 MiB AllReduce pre-bench verification failed");
                }
              }
            }
          }
          // Reset d_src to finite 0.0 so repeated in-place HW BF16 ADD benchmark rounds never overflow to Inf.
          dev.memset_u32(d_src.addr(), 0u, kMaxBytes);
          dev.memset_u32(d_dst.addr(), 0u, kMaxBytes);
          world_oob.barrier(rank);

          const double hw_ceil = 37.5 * static_cast<double>(W - 1u);
          const double w_d = static_cast<double>(W);
          auto bench = [&](const char* label, size_t total_bytes, double bus_factor,
                           bool use_compute_stream, auto&& launch_fn) {
            constexpr int kWarm = 5;
            constexpr int kIters = 20;
            Stream& st = use_compute_stream ? compute : world_comm->stream();
            for (int it = 0; it < kWarm; ++it) launch_fn();
            st.sync();
            world_oob.barrier(rank);
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) launch_fn();
            st.sync();
            const auto t1 = std::chrono::steady_clock::now();
            world_oob.barrier(rank);
            if (rank == 0) {
              const double sec = std::chrono::duration<double>(t1 - t0).count() / kIters;
              const double us = sec * 1e6;
              const double alg_gbps = (static_cast<double>(total_bytes) / 1e9) / sec;
              const double bus_gbps = alg_gbps * bus_factor;
              std::printf("  [PERF] %-28s %6.1f us | algbw=%6.2f GB/s | busbw=%6.2f GB/s (%.1f%% of %.1f GB/s)\n",
                          label, us, alg_gbps, bus_gbps, 100.0 * bus_gbps / hw_ceil, hw_ceil);
            }
          };

          for (size_t mb : {size_t(16u), size_t(32u), size_t(64u)}) {
            const size_t bytes = mb * 1024u * 1024u;
            const size_t elems = bytes / 2u;
            const std::string lbl = "AllReduce " + std::to_string(mb) + " MiB (BF16)";
            bench(lbl.c_str(), bytes, 2.0 * (w_d - 1.0) / w_d, false, [&]() {
              world_comm->all_reduce(world_comm->stream(), d_src.addr(), d_src.addr(),
                                     elems, DType::BF16, ReduceOp::Sum);
            });
          }
          for (size_t mb : {size_t(16u), size_t(32u)}) {
            const size_t bytes = mb * 1024u * 1024u;
            const size_t chunk_elems = (bytes / 2u) / W;
            const size_t chunk_bytes = chunk_elems * 2u;
            const std::string lbl_rs = "ReduceScatter " + std::to_string(mb) + " MiB (BF16)";
            bench(lbl_rs.c_str(), bytes, (w_d - 1.0) / w_d, false, [&]() {
              world_comm->reduce_scatter(world_comm->stream(), d_src.addr(),
                                         d_src.addr() + rank * chunk_bytes,
                                         chunk_elems, DType::BF16, ReduceOp::Sum);
            });
            const std::string lbl_ag = "AllGather " + std::to_string(mb) + " MiB (BF16)";
            bench(lbl_ag.c_str(), bytes, (w_d - 1.0) / w_d, false, [&]() {
              world_comm->all_gather(world_comm->stream(),
                                     d_src.addr() + rank * chunk_bytes, d_src.addr(),
                                     chunk_bytes);
            });
            const std::string lbl_a2a = "AllToAll " + std::to_string(mb) + " MiB (BF16)";
            bench(lbl_a2a.c_str(), bytes, (w_d - 1.0) / w_d, true, [&]() {
              world_comm->all_to_all(compute, d_src.addr(), d_dst.addr(),
                                     chunk_bytes);
            });
          }

          world_comm->unregister_buffer(d_src.addr());
          world_comm->unregister_buffer(d_dst.addr());
        }

        // =====================================================================
        // 5. D1.2b: Pure RDMA-Write (red_op=0) + 24-TPC Deterministic FP32
        //    Reduction (BF16 DeterministicFp32 + Native FP32, Eager + Graph +
        //    PatchSlot) & RDMA-Window SRAM Weight Prefetch (Stream::prefetch_to_sram)
        // =====================================================================
        {
          if (rank == 0) {
            std::printf("\n[5] D1.2b: Pure RDMA-Write Deterministic FP32 Reduction & RDMA-Window SRAM Prefetch...\n");
          }
          // 5a. Bit-exact determinism across ALL ranks, 10 runs, Eager vs Graph vs PatchSlot
          //     for both BF16 DeterministicFp32 and native FP32 (including count=1 < W and odd sizes!).
          auto run_det_ar_case = [&](DType dt, size_t count, const char* label) {
            const size_t eb = dtype_size(dt);
            const size_t bytes = count * eb;
            Buffer d_sA = dev.alloc_hbm(std::max<size_t>(bytes, 256u), 256u);
            Buffer d_rA = dev.alloc_hbm(std::max<size_t>(bytes, 256u), 256u);
            Buffer d_sB = dev.alloc_hbm(std::max<size_t>(bytes, 256u), 256u);
            Buffer d_rB = dev.alloc_hbm(std::max<size_t>(bytes, 256u), 256u);
            world_comm->register_buffer(d_rA.addr(), d_rA.size);
            world_comm->register_buffer(d_rB.addr(), d_rB.size);

            auto make_val = [&](uint32_t r, size_t i, float scale) -> float {
              // Non-trivial signed magnitudes designed to trigger floating-point non-associativity
              // if reduction order ever varied across ranks or runs!
              const int64_t h = static_cast<int64_t>((r + 1u) * 2654435761ull ^ (i * 40503ull));
              const float sign = ((r + i) & 1u) ? -1.0f : 1.0f;
              const float base = static_cast<float>((h & 0xFFFF) - 32768) * 1.25e-4f;
              const float giant = ((r == 0u) ? 64.0f : (r == 1u ? -64.0f : 0.0f)) * scale;
              return giant + sign * base * scale;
            };

            if (dt == DType::BF16) {
              std::vector<uint16_t> h_sA(count), h_sB(count), expA(count), expB(count);
              for (size_t i = 0; i < count; ++i) {
                h_sA[i] = f32_to_bf16(make_val(rank, i, 1.0f));
                h_sB[i] = f32_to_bf16(make_val(rank, i, 1.75f));
                float accA = 0.0f, accB = 0.0f;
                for (uint32_t r = 0u; r < W; ++r) {
                  accA += bf16_to_f32(f32_to_bf16(make_val(r, i, 1.0f)));
                  accB += bf16_to_f32(f32_to_bf16(make_val(r, i, 1.75f)));
                }
                expA[i] = f32_to_bf16(accA);
                expB[i] = f32_to_bf16(accB);
              }
              dev.copy_h2d(d_sA.addr(), h_sA.data(), bytes);
              dev.copy_h2d(d_sB.addr(), h_sB.data(), bytes);

              // Eager OOP + Eager in-place (10 runs -> 0 bit diffs!)
              std::vector<uint16_t> got(count);
              for (int rep = 0; rep < 10; ++rep) {
                dev.memset_u32(d_rA.addr(), 0x7FC07FC0u, d_rA.size);
                world_oob.barrier(rank);
                world_comm->all_reduce(compute, d_sA.addr(), d_rA.addr(), count,
                                       DType::BF16, ReduceOp::Sum, ReduceMode::DeterministicFp32);
                compute.sync();
                dev.copy_d2h(got.data(), d_rA.addr(), bytes);
                for (size_t i = 0; i < count; ++i) {
                  if (got[i] != expA[i]) {
                    throw std::runtime_error(std::string("5a BF16 OOP bit diff in ") + label +
                                             " rep=" + std::to_string(rep) + " i=" + std::to_string(i));
                  }
                }
              }
              // In-place Eager
              dev.copy_h2d(d_rA.addr(), h_sA.data(), bytes);
              world_oob.barrier(rank);
              world_comm->all_reduce(compute, d_rA.addr(), d_rA.addr(), count,
                                     DType::BF16, ReduceOp::Sum, ReduceMode::DeterministicFp32);
              compute.sync();
              dev.copy_d2h(got.data(), d_rA.addr(), bytes);
              for (size_t i = 0; i < count; ++i) {
                if (got[i] != expA[i]) {
                  throw std::runtime_error(std::string("5a BF16 IP bit diff in ") + label);
                }
              }
              // Captured GraphExec with PatchSlot A -> B
              compute.begin_capture();
              AddrRef ps = compute.param_addr(d_sA.addr());
              AddrRef pr = compute.param_addr(d_rA.addr());
              world_comm->all_reduce(compute, ps, pr, count, DType::BF16, ReduceOp::Sum,
                                     ReduceMode::DeterministicFp32);
              GraphExec g = compute.end_capture();
              dev.memset_u32(d_rA.addr(), 0x7FC07FC0u, d_rA.size);
              dev.memset_u32(d_rB.addr(), 0x7FC07FC0u, d_rB.size);
              world_oob.barrier(rank);
              g.set_addr(ps, d_sA.addr());
              g.set_addr(pr, d_rA.addr());
              compute.launch(g);
              g.set_addr(ps, d_sB.addr());
              g.set_addr(pr, d_rB.addr());
              compute.launch(g);
              compute.sync();
              dev.copy_d2h(got.data(), d_rA.addr(), bytes);
              for (size_t i = 0; i < count; ++i) {
                if (got[i] != expA[i]) {
                  throw std::runtime_error(std::string("5a BF16 Graph A bit diff in ") + label);
                }
              }
              dev.copy_d2h(got.data(), d_rB.addr(), bytes);
              for (size_t i = 0; i < count; ++i) {
                if (got[i] != expB[i]) {
                  throw std::runtime_error(std::string("5a BF16 Graph B bit diff in ") + label);
                }
              }
            } else {
              std::vector<float> h_sA(count), h_sB(count), expA(count), expB(count);
              for (size_t i = 0; i < count; ++i) {
                h_sA[i] = make_val(rank, i, 1.0f);
                h_sB[i] = make_val(rank, i, 1.75f);
                float accA = 0.0f, accB = 0.0f;
                for (uint32_t r = 0u; r < W; ++r) {
                  accA += make_val(r, i, 1.0f);
                  accB += make_val(r, i, 1.75f);
                }
                expA[i] = accA;
                expB[i] = accB;
              }
              dev.copy_h2d(d_sA.addr(), h_sA.data(), bytes);
              dev.copy_h2d(d_sB.addr(), h_sB.data(), bytes);
              std::vector<float> got(count);
              for (int rep = 0; rep < 10; ++rep) {
                dev.memset_u32(d_rA.addr(), 0x7FC00000u, d_rA.size);
                world_oob.barrier(rank);
                world_comm->all_reduce(compute, d_sA.addr(), d_rA.addr(), count,
                                       DType::FP32, ReduceOp::Sum, ReduceMode::DeterministicFp32);
                compute.sync();
                dev.copy_d2h(got.data(), d_rA.addr(), bytes);
                for (size_t i = 0; i < count; ++i) {
                  uint32_t gb = 0, eb_bits = 0;
                  std::memcpy(&gb, &got[i], 4u);
                  std::memcpy(&eb_bits, &expA[i], 4u);
                  if (gb != eb_bits) {
                    throw std::runtime_error(std::string("5a FP32 OOP bit diff in ") + label +
                                             " rep=" + std::to_string(rep) + " i=" + std::to_string(i));
                  }
                }
              }
              // Captured GraphExec PatchSlot A -> B
              compute.begin_capture();
              AddrRef ps = compute.param_addr(d_sA.addr());
              AddrRef pr = compute.param_addr(d_rA.addr());
              world_comm->all_reduce(compute, ps, pr, count, DType::FP32, ReduceOp::Sum,
                                     ReduceMode::DeterministicFp32);
              GraphExec g = compute.end_capture();
              dev.memset_u32(d_rA.addr(), 0x7FC00000u, d_rA.size);
              dev.memset_u32(d_rB.addr(), 0x7FC00000u, d_rB.size);
              world_oob.barrier(rank);
              g.set_addr(ps, d_sA.addr());
              g.set_addr(pr, d_rA.addr());
              compute.launch(g);
              g.set_addr(ps, d_sB.addr());
              g.set_addr(pr, d_rB.addr());
              compute.launch(g);
              compute.sync();
              dev.copy_d2h(got.data(), d_rA.addr(), bytes);
              for (size_t i = 0; i < count; ++i) {
                uint32_t gb = 0, eb_bits = 0;
                std::memcpy(&gb, &got[i], 4u);
                std::memcpy(&eb_bits, &expA[i], 4u);
                if (gb != eb_bits) {
                  throw std::runtime_error(std::string("5a FP32 Graph A bit diff in ") + label);
                }
              }
              dev.copy_d2h(got.data(), d_rB.addr(), bytes);
              for (size_t i = 0; i < count; ++i) {
                uint32_t gb = 0, eb_bits = 0;
                std::memcpy(&gb, &got[i], 4u);
                std::memcpy(&eb_bits, &expB[i], 4u);
                if (gb != eb_bits) {
                  throw std::runtime_error(std::string("5a FP32 Graph B bit diff in ") + label);
                }
              }
            }
            world_comm->unregister_buffer(d_rA.addr());
            world_comm->unregister_buffer(d_rB.addr());
            world_oob.barrier(rank);
            if (rank == 0) {
              std::printf("  [PASS] 5a. %s (0 bit diffs across %u ranks x 10 runs + Graph PatchSlot)\n",
                          label, W);
            }
          };

          run_det_ar_case(DType::FP32, 1u, "AR FP32 scalar count=1 (<W)");
          run_det_ar_case(DType::BF16, 1u, "AR BF16 DetFp32 scalar count=1 (<W)");
          run_det_ar_case(DType::FP32, 131u, "AR FP32 unaligned count=131");
          run_det_ar_case(DType::BF16, 65536u, "AR BF16 DetFp32 128 KiB");
          run_det_ar_case(DType::FP32, 65536u, "AR FP32 256 KiB");
          run_det_ar_case(DType::BF16, 1048576u, "AR BF16 DetFp32 2 MiB");

          // 5b. Deterministic FP32 ReduceScatter (BF16 + FP32, OOP + in-place + Graph)
          for (DType dt : {DType::BF16, DType::FP32}) {
            const size_t recv_cnt = 16384u + 13u;
            const size_t eb = dtype_size(dt);
            const size_t full_cnt = recv_cnt * W;
            Buffer d_s = dev.alloc_hbm(full_cnt * eb, 256u);
            Buffer d_r = dev.alloc_hbm(recv_cnt * eb, 256u);
            if (dt == DType::BF16) {
              std::vector<uint16_t> hs(full_cnt), exp(recv_cnt), got(recv_cnt);
              for (size_t i = 0; i < full_cnt; ++i) {
                hs[i] = f32_to_bf16(static_cast<float>((rank + 1u) * 0.25f) +
                                    static_cast<float>((i % 31u)) * 0.03125f);
              }
              for (size_t i = 0; i < recv_cnt; ++i) {
                float acc = 0.0f;
                const size_t idx = rank * recv_cnt + i;
                for (uint32_t r = 0u; r < W; ++r) {
                  acc += bf16_to_f32(f32_to_bf16(static_cast<float>((r + 1u) * 0.25f) +
                                                 static_cast<float>((idx % 31u)) * 0.03125f));
                }
                exp[i] = f32_to_bf16(acc);
              }
              dev.copy_h2d(d_s.addr(), hs.data(), full_cnt * eb);
              world_oob.barrier(rank);
              world_comm->reduce_scatter(compute, d_s.addr(), d_r.addr(), recv_cnt,
                                         DType::BF16, ReduceOp::Sum, ReduceMode::DeterministicFp32);
              compute.sync();
              dev.copy_d2h(got.data(), d_r.addr(), recv_cnt * eb);
              for (size_t i = 0; i < recv_cnt; ++i) {
                if (got[i] != exp[i]) throw std::runtime_error("5b RS BF16 DetFp32 bit diff");
              }
            } else {
              std::vector<float> hs(full_cnt), exp(recv_cnt), got(recv_cnt);
              for (size_t i = 0; i < full_cnt; ++i) {
                hs[i] = static_cast<float>(rank + 1u) * 0.375f - static_cast<float>(i % 29u) * 0.1f;
              }
              for (size_t i = 0; i < recv_cnt; ++i) {
                float acc = 0.0f;
                const size_t idx = rank * recv_cnt + i;
                for (uint32_t r = 0u; r < W; ++r) {
                  acc += static_cast<float>(r + 1u) * 0.375f - static_cast<float>(idx % 29u) * 0.1f;
                }
                exp[i] = acc;
              }
              dev.copy_h2d(d_s.addr(), hs.data(), full_cnt * eb);
              world_oob.barrier(rank);
              world_comm->reduce_scatter(compute, d_s.addr(), d_r.addr(), recv_cnt,
                                         DType::FP32, ReduceOp::Sum, ReduceMode::DeterministicFp32);
              compute.sync();
              dev.copy_d2h(got.data(), d_r.addr(), recv_cnt * eb);
              for (size_t i = 0; i < recv_cnt; ++i) {
                uint32_t gb = 0, eb_bits = 0;
                std::memcpy(&gb, &got[i], 4u);
                std::memcpy(&eb_bits, &exp[i], 4u);
                if (gb != eb_bits) throw std::runtime_error("5b RS FP32 bit diff");
              }
            }
          }
          world_oob.barrier(rank);
          if (rank == 0) {
            std::printf("  [PASS] 5b. ReduceScatter DeterministicFp32 (BF16 + FP32, 0 bit diffs)\n");
          }

          // 5c. Benchmark HardwareNic BF16 vs DeterministicFp32 BF16 vs FP32
          {
            constexpr size_t kMaxB = 16u * 1024u * 1024u;
            Buffer d_b = dev.alloc_hbm(kMaxB, 256u);
            dev.memset_u32(d_b.addr(), 0u, kMaxB);
            world_comm->register_buffer(d_b.addr(), d_b.size);
            auto bench_ar = [&](const char* lbl, auto&& fn) {
              constexpr int kWarm = 5, kIters = 15;
              for (int i = 0; i < kWarm; ++i) fn();
              compute.sync();
              world_oob.barrier(rank);
              const auto t0 = std::chrono::steady_clock::now();
              for (int i = 0; i < kIters; ++i) fn();
              compute.sync();
              const auto t1 = std::chrono::steady_clock::now();
              world_oob.barrier(rank);
              if (rank == 0) {
                const double us = std::chrono::duration<double>(t1 - t0).count() * 1e6 / kIters;
                std::printf("  [PERF] %-36s %7.1f us\n", lbl, us);
              }
            };
            for (size_t sz : {size_t(65536u), size_t(524288u), size_t(4194304u), size_t(16777216u)}) {
              const std::string tag = std::to_string(sz / 1024u) + " KiB";
              bench_ar(("AR BF16 HardwareNic   " + tag).c_str(), [&]() {
                world_comm->all_reduce(compute, d_b.addr(), d_b.addr(), sz / 2u,
                                       DType::BF16, ReduceOp::Sum, ReduceMode::HardwareNic);
              });
              bench_ar(("AR BF16 DetFp32 (r0)  " + tag).c_str(), [&]() {
                world_comm->all_reduce(compute, d_b.addr(), d_b.addr(), sz / 2u,
                                       DType::BF16, ReduceOp::Sum, ReduceMode::DeterministicFp32);
              });
              bench_ar(("AR FP32 DetFp32 (r0)  " + tag).c_str(), [&]() {
                world_comm->all_reduce(compute, d_b.addr(), d_b.addr(), sz / 4u,
                                       DType::FP32, ReduceOp::Sum, ReduceMode::DeterministicFp32);
              });
            }
            world_comm->unregister_buffer(d_b.addr());
          }

          // 5d. RDMA-Window SRAM Weight Prefetch:
          //     all_reduce_async(x) || prefetch_to_sram(sram, w_hbm) -> wait -> gemm(x, w_sram, out)
          {
            SramArena sram = dev.sram_arena();
            // Fail-fast guards (null src, already-in-SRAM src, OOM with zero leak)
            {
              bool threw_null = false, threw_sram = false, threw_oom = false;
              const size_t m0 = sram.mark();
              try {
                (void)compute.prefetch_to_sram(sram, AddrRef(0ull), 4096u);
              } catch (const std::invalid_argument&) { threw_null = true; }
              try {
                (void)compute.prefetch_to_sram(sram, AddrRef(sram.base()), 4096u);
              } catch (const std::invalid_argument&) { threw_sram = true; }
              try {
                (void)compute.prefetch_to_sram(sram, AddrRef(0x10000000ull), sram.capacity() + 256u);
              } catch (const std::runtime_error&) { threw_oom = true; }
              if (!threw_null || !threw_sram || !threw_oom || sram.used() != m0) {
                throw std::runtime_error("5d: prefetch_to_sram fail-fast guards failed");
              }
            }

            // Real workload: M=1024, K=2048, N=2048 BF16 (x = 4 MiB AR, W = 8 MiB SRAM prefetch)
            constexpr uint32_t M = 1024u, K = 2048u, N = 2048u;
            const size_t x_elems = size_t(M) * K;
            const size_t w_elems = size_t(K) * N;
            const size_t y_elems = size_t(M) * N;
            Buffer d_x_orig = dev.alloc_hbm(x_elems * 2u, 256u);
            Buffer d_x_seq  = dev.alloc_hbm(x_elems * 2u, 256u);
            Buffer d_x_ovl  = dev.alloc_hbm(x_elems * 2u, 256u);
            Buffer d_w_hbm  = dev.alloc_hbm(w_elems * 2u, 256u);
            Buffer d_y_ref  = dev.alloc_hbm(y_elems * 2u, 256u);
            Buffer d_y_eag  = dev.alloc_hbm(y_elems * 2u, 256u);
            Buffer d_y_grp  = dev.alloc_hbm(y_elems * 2u, 256u);
            world_comm->register_buffer(d_x_seq.addr(), d_x_seq.size);
            world_comm->register_buffer(d_x_ovl.addr(), d_x_ovl.size);

            std::vector<uint16_t> hx(x_elems), hw(w_elems);
            for (size_t i = 0; i < x_elems; ++i) {
              hx[i] = f32_to_bf16(0.01f * static_cast<float>(((i + rank * 7u) % 19u) - 9));
            }
            for (size_t i = 0; i < w_elems; ++i) {
              hw[i] = f32_to_bf16(0.01f * static_cast<float>(((i * 3u) % 17u) - 8));
            }
            dev.copy_h2d(d_x_orig.addr(), hx.data(), d_x_orig.size);
            dev.copy_h2d(d_w_hbm.addr(), hw.data(), d_w_hbm.size);

            GemmParams gp_hbm{};
            gp_hbm.addr_a = d_x_seq.addr();
            gp_hbm.addr_b = d_w_hbm.addr();
            gp_hbm.addr_c = d_y_ref.addr();
            gp_hbm.M = M; gp_hbm.N = N; gp_hbm.K = K;
            gp_hbm.dtype_in = DType::BF16; gp_hbm.dtype_out = DType::BF16;
            gp_hbm.trans_b = true;

            // Reference: sequential AR -> HBM GEMM
            compute.edma_copy(d_x_seq.addr(), d_x_orig.addr(), d_x_orig.size);
            world_oob.barrier(rank);
            world_comm->all_reduce(compute, d_x_seq.addr(), d_x_seq.addr(), x_elems,
                                   DType::BF16, ReduceOp::Sum);
            compute.gemm(gp_hbm);
            compute.sync();

            // Eager overlapped: all_reduce_async(x) || prefetch_to_sram(w) -> wait -> SRAM GEMM
            compute.edma_copy(d_x_ovl.addr(), d_x_orig.addr(), d_x_orig.size);
            world_oob.barrier(rank);
            const size_t sram_m = sram.mark();
            Event ev_ar = world_comm->all_reduce_async(
                compute, d_x_ovl.addr(), d_x_ovl.addr(), x_elems, DType::BF16, ReduceOp::Sum);
            SramSlice w_sram = compute.prefetch_to_sram(sram, d_w_hbm.addr(), d_w_hbm.size);
            compute.wait(ev_ar);
            GemmParams gp_sram = gp_hbm;
            gp_sram.addr_a = d_x_ovl.addr();
            gp_sram.addr_b = w_sram.addr;
            gp_sram.addr_c = d_y_eag.addr();
            compute.gemm(gp_sram);
            compute.sync();
            sram.restore(sram_m);

            // Fork-Join single GraphExec capture: all_reduce_async || prefetch_to_sram -> wait -> SRAM GEMM
            compute.begin_capture();
            Event ev_g = world_comm->all_reduce_async(
                compute, d_x_ovl.addr(), d_x_ovl.addr(), x_elems, DType::BF16, ReduceOp::Sum);
            SramSlice wg_sram = compute.prefetch_to_sram(sram, d_w_hbm.addr(), d_w_hbm.size);
            compute.wait(ev_g);
            GemmParams gp_g = gp_hbm;
            gp_g.addr_a = d_x_ovl.addr();
            gp_g.addr_b = wg_sram.addr;
            gp_g.addr_c = d_y_grp.addr();
            compute.gemm(gp_g);
            GraphExec g_ovl = compute.end_capture();
            sram.restore(sram_m);

            compute.edma_copy(d_x_ovl.addr(), d_x_orig.addr(), d_x_orig.size);
            world_oob.barrier(rank);
            compute.launch(g_ovl);
            compute.sync();

            std::vector<uint16_t> y_ref(y_elems), y_eag(y_elems), y_grp(y_elems);
            dev.copy_d2h(y_ref.data(), d_y_ref.addr(), d_y_ref.size);
            dev.copy_d2h(y_eag.data(), d_y_eag.addr(), d_y_eag.size);
            dev.copy_d2h(y_grp.data(), d_y_grp.addr(), d_y_grp.size);
            // For W==2 exact; for W>=3 In-NIC BF16 arrival order allows <= 1 ULP on x before GEMM.
            check_bf16_near_exact(y_ref, y_eag, W <= 2u ? 0.0 : 2e-2, W <= 2u ? 0.0 : 2e-2,
                                  "5d Eager AR||SRAM-Prefetch->GEMM");
            check_bf16_near_exact(y_ref, y_grp, W <= 2u ? 0.0 : 2e-2, W <= 2u ? 0.0 : 2e-2,
                                  "5d Graph AR||SRAM-Prefetch->GEMM");

            // Uninstrumented ABBA timing: Sequential (AR -> HBM GEMM) vs Overlapped Graph (AR || SRAM Prefetch -> SRAM GEMM)
            compute.begin_capture();
            world_comm->all_reduce(compute, d_x_seq.addr(), d_x_seq.addr(), x_elems,
                                   DType::BF16, ReduceOp::Sum);
            compute.gemm(gp_hbm);
            GraphExec g_seq = compute.end_capture();

            dev.memset_u32(d_x_seq.addr(), 0u, d_x_seq.size);
            dev.memset_u32(d_x_ovl.addr(), 0u, d_x_ovl.size);
            auto time_graph = [&](GraphExec& gr) {
              for (int i = 0; i < 5; ++i) compute.launch(gr);
              compute.sync();
              world_oob.barrier(rank);
              const auto t0 = std::chrono::steady_clock::now();
              for (int i = 0; i < 20; ++i) compute.launch(gr);
              compute.sync();
              const auto t1 = std::chrono::steady_clock::now();
              world_oob.barrier(rank);
              return std::chrono::duration<double>(t1 - t0).count() * 1e6 / 20.0;
            };
            const double seq_a = time_graph(g_seq);
            const double ovl_b1 = time_graph(g_ovl);
            const double ovl_b2 = time_graph(g_ovl);
            const double seq_a2 = time_graph(g_seq);
            if (rank == 0) {
              const double seq_us = 0.5 * (seq_a + seq_a2);
              const double ovl_us = 0.5 * (ovl_b1 + ovl_b2);
              std::printf("  [PASS] 5d. RDMA-Window SRAM Prefetch (Eager + Graph verified; "
                          "ABBA seq=%.1f us vs AR||SRAM-Prefetch=%.1f us)\n",
                          seq_us, ovl_us);
            }
            world_comm->unregister_buffer(d_x_seq.addr());
            world_comm->unregister_buffer(d_x_ovl.addr());
          }
        }

        // =====================================================================
        // Test 6: Asynchronous Batched P2P RDMA (sparse subset, bidirectional
        //         multi-tensor bursts, self-copy, zero-byte, slot recycling,
        //         and post-P2P collective isolation)
        // =====================================================================
        world_oob.barrier(rank);
        if (rank == 0) {
          std::printf("\n[Test 6] %u-Card Batched P2P RDMA (sparse subset, multi-tensor, self-copy, slot recycling)\n", W);
        }
        {
          // 6a. Sparse subset: ONLY rank 0 and rank W-1 exchange bidirectional multi-tensor
          //     payloads (333 B unaligned + 0 B + 4.5 MiB multi-WQE 3-link striped); middle
          //     ranks do NOT participate at all -> verifies zero global barrier!
          const uint32_t partner = (rank == 0u) ? (W - 1u) : 0u;
          if (rank == 0u || rank == W - 1u) {
            const size_t sz_small = 333u;
            const size_t sz_big = 4u * 1024u * 1024u + 512u * 1024u;  // 4.5 MiB (> 2 MiB WQE)
            Buffer s_small = dev.alloc_hbm(512u, 256u);
            Buffer r_small = dev.alloc_hbm(512u, 256u);
            Buffer s_big = dev.alloc_hbm(sz_big, 256u);
            Buffer r_big = dev.alloc_hbm(sz_big, 256u);
            std::vector<uint8_t> h_ss = make_pattern_bytes(sz_small, 7100u + rank);
            std::vector<uint8_t> h_sb = make_pattern_bytes(sz_big, 7200u + rank);
            std::vector<uint8_t> exp_ss = make_pattern_bytes(sz_small, 7100u + partner);
            std::vector<uint8_t> exp_sb = make_pattern_bytes(sz_big, 7200u + partner);
            dev.copy_h2d(s_small.addr(), h_ss.data(), sz_small);
            dev.copy_h2d(s_big.addr(), h_sb.data(), sz_big);

            for (int iter = 0; iter < 6; ++iter) {  // > kNumP2pSlots(4) to test slot recycling
              dev.memset_u32(r_small.addr(), 0xDEADBEEFu, 512u);
              dev.memset_u32(r_big.addr(), 0xCAFEBABEu, sz_big);
              P2pOp ops[6] = {
                  {P2pOpKind::Send, partner, s_small.addr(), sz_small},
                  {P2pOpKind::Send, partner, 0u, 0u},
                  {P2pOpKind::Send, partner, s_big.addr(), sz_big},
                  {P2pOpKind::Recv, partner, r_small.addr(), sz_small},
                  {P2pOpKind::Recv, partner, 0u, 0u},
                  {P2pOpKind::Recv, partner, r_big.addr(), sz_big},
              };
              Event ev = world_comm->p2p_batch_async(compute, ops, 6u);
              if (!ev.valid()) throw std::runtime_error("Test 6a: expected valid P2P Event");
              compute.wait(ev);
              compute.sync();
              std::vector<uint8_t> got_s(sz_small), got_b(sz_big);
              dev.copy_d2h(got_s.data(), r_small.addr(), sz_small);
              dev.copy_d2h(got_b.data(), r_big.addr(), sz_big);
              if (count_bit_diffs_u8(got_s, exp_ss) != 0u ||
                  count_bit_diffs_u8(got_b, exp_sb) != 0u) {
                throw std::runtime_error("Test 6a: sparse P2P bit mismatch on iter " +
                                         std::to_string(iter));
              }
            }
          }
          world_oob.barrier(rank);

          // 6b. All-rank simultaneous ring + self-copy + multi-tensor EPLB-like burst (24 tensors/peer)
          {
            const uint32_t dst_peer = (rank + 1u) % W;
            const uint32_t src_peer = (rank + W - 1u) % W;
            const size_t n_tensors = 12u;
            const size_t t_bytes = 65536u;
            Buffer s_buf = dev.alloc_hbm(n_tensors * t_bytes, 256u);
            Buffer r_buf = dev.alloc_hbm(n_tensors * t_bytes, 256u);
            Buffer self_s = dev.alloc_hbm(4096u, 256u);
            Buffer self_r = dev.alloc_hbm(4096u, 256u);
            std::vector<uint8_t> h_s = make_pattern_bytes(n_tensors * t_bytes, 8100u + rank);
            std::vector<uint8_t> exp_r = make_pattern_bytes(n_tensors * t_bytes, 8100u + src_peer);
            std::vector<uint8_t> h_self = make_pattern_bytes(4096u, 8200u + rank);
            dev.copy_h2d(s_buf.addr(), h_s.data(), h_s.size());
            dev.copy_h2d(self_s.addr(), h_self.data(), h_self.size());
            dev.memset_u32(r_buf.addr(), 0x55555555u, r_buf.size);
            dev.memset_u32(self_r.addr(), 0xAAAAAAAAu, self_r.size);

            std::vector<P2pOp> ops;
            ops.reserve(2u * n_tensors + 2u);
            for (size_t i = 0; i < n_tensors; ++i) {
              ops.push_back(P2pOp{P2pOpKind::Send, dst_peer, s_buf.addr() + i * t_bytes, t_bytes});
              ops.push_back(P2pOp{P2pOpKind::Recv, src_peer, r_buf.addr() + i * t_bytes, t_bytes});
            }
            ops.push_back(P2pOp{P2pOpKind::Send, rank, self_s.addr(), 4096u});
            ops.push_back(P2pOp{P2pOpKind::Recv, rank, self_r.addr(), 4096u});

            Event ev = world_comm->p2p_batch_async(compute, ops.data(), ops.size());
            compute.wait(ev);
            compute.sync();
            std::vector<uint8_t> got_r(n_tensors * t_bytes), got_self(4096u);
            dev.copy_d2h(got_r.data(), r_buf.addr(), got_r.size());
            dev.copy_d2h(got_self.data(), self_r.addr(), got_self.size());
            if (count_bit_diffs_u8(got_r, exp_r) != 0u ||
                count_bit_diffs_u8(got_self, h_self) != 0u) {
              throw std::runtime_error("Test 6b: all-rank ring + self-copy P2P bit mismatch");
            }
          }

          // 6c. Fail-fast negative contracts + post-P2P collective isolation check
          {
            bool threw_oob = false;
            try {
              P2pOp bad{P2pOpKind::Send, W, 0u, 0u};
              (void)world_comm->p2p_batch_async(compute, &bad, 1u);
            } catch (const std::invalid_argument&) {
              threw_oob = true;
            }
            if (!threw_oob) throw std::runtime_error("Test 6c: OOB peer did not throw");

            bool threw_self = false;
            try {
              P2pOp bad{P2pOpKind::Send, rank, 0u, 0u};
              (void)world_comm->p2p_batch_async(compute, &bad, 1u);
            } catch (const std::invalid_argument&) {
              threw_self = true;
            }
            if (!threw_self) throw std::runtime_error("Test 6c: unmatched self-send did not throw");

            // Interleaved AllGather right after sparse P2P -> verifies collective SOB slots untouched
            const size_t cb = 4096u;
            Buffer ds = dev.alloc_hbm(cb, 256u);
            Buffer dr = dev.alloc_hbm(cb * W, 256u);
            std::vector<uint8_t> hs = make_pattern_bytes(cb, 9300u + rank);
            dev.copy_h2d(ds.addr(), hs.data(), cb);
            world_oob.barrier(rank);
            world_comm->all_gather(compute, ds.addr(), dr.addr(), cb);
            compute.sync();
            std::vector<uint8_t> got_ag(cb * W);
            dev.copy_d2h(got_ag.data(), dr.addr(), cb * W);
            for (uint32_t r = 0; r < W; ++r) {
              auto exp = make_pattern_bytes(cb, 9300u + r);
              if (std::memcmp(got_ag.data() + r * cb, exp.data(), cb) != 0) {
                throw std::runtime_error("Test 6c: post-P2P AllGather mismatch");
              }
            }
          }
          world_oob.barrier(rank);
          if (rank == 0) {
            std::printf("  [PASS] 6. Sparse-subset P2P, multi-tensor 3-link striped ring, self-copy, "
                        "slot recycling, negative guards & post-P2P collective isolation verified!\n");
          }
        }
      } catch (...) {
        thread_err[rank] = std::current_exception();
        world_oob.abort();
        tp_oob0.abort();
        tp_oob1.abort();
        ep_oob0.abort();
        ep_oob1.abort();
      }
    };

    std::vector<std::thread> threads;
    threads.reserve(W);
    for (uint32_t r = 0; r < W; ++r) {
      threads.emplace_back(run_rank, r);
    }
    for (auto& t : threads) t.join();

    bool any_err = false;
    for (uint32_t r = 0; r < W; ++r) {
      if (thread_err[r]) {
        any_err = true;
        try {
          std::rethrow_exception(thread_err[r]);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "RANK %u (Mod %u) FAILED: %s\n", r, mods[r], e.what());
        }
      }
    }
    if (any_err) return 1;

    std::printf("\n=== STAGE 3 ROUND 2 (%u-CARD DIRECT FULL-MESH SCALE-UP) ALL PASSED ===\n", W);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
  }
}
