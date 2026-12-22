// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/moe_plan.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/mme_desc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace gaudirt::ops {

namespace {

constexpr size_t kAlign = 256u;
constexpr uint32_t kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());

size_t align_up(size_t n, size_t a) {
  return (n + a - 1u) & ~(a - 1u);
}

uint32_t align_up_u32(uint32_t n, uint32_t a) {
  return ((n + a - 1u) / a) * a;
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

uint32_t next_pow2_u32(uint32_t v) {
  uint32_t p = 1u;
  while (p < v) p <<= 1u;
  return p;
}

// Standard normal upper quantile Phi^{-1}(p) for p in (0.5, 1.0) via Newton refinement.
// Used for order-statistic max-rank load approximation (clamped to exact pigeonhole bounds)
// and physical newsvendor EP tile-budgeting (zero empirical skew constants).
double standard_normal_ppf(double p) noexcept {
  if (p <= 0.5) return 0.0;
  if (p >= 1.0 - 1e-12) p = 1.0 - 1e-12;
  double z = std::sqrt(-2.0 * std::log(1.0 - p));
  constexpr double kSqrt2 = 1.4142135623730950488;
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  for (int it = 0; it < 6; ++it) {
    const double cdf = 0.5 * (1.0 + std::erf(z / kSqrt2));
    const double pdf = std::exp(-0.5 * z * z) * kInvSqrt2Pi;
    z -= (cdf - p) / std::max(pdf, 1e-30);
  }
  return z;
}

// Pure algorithm necessary work for a routed MoE layer (zero hardware constants).
struct MoeAlgorithmWork {
  double mu = 0.0;                  // Expected routed pairs per expert (straggler rank under EP>1)
  double p_active = 0.0;            // Probability an expert on the synchronizing rank receives >= 1 pair
  double active_experts = 0.0;      // Expected active local experts on the synchronizing rank
  double local_pairs = 0.0;         // Expected routed pairs on the synchronizing rank (E[max_r L_r] under EP>1)
  double expert_weight_elems = 0.0; // 3 * H * I weights per expert
  double expert_weight_bytes = 0.0; // Stored weight + scale bytes per expert
  double per_pair_flops = 0.0;      // 6 * H * I FLOPs per routed (token, expert) pair
  double sram_row_bytes = 0.0;      // Per-row SRAM activation/output transfer volume in HybridMme
};

MoeAlgorithmWork compute_moe_algorithm_work(const MoeConfig& cfg,
                                            uint32_t local_e,
                                            uint32_t max_pairs,
                                            bool uses_fp8_mme,
                                            double routing_dispersion) noexcept {
  MoeAlgorithmWork w{};
  const double h = static_cast<double>(cfg.hidden_dim);
  const double inter = static_cast<double>(cfg.inter_dim);
  const double e_tot = static_cast<double>(cfg.num_experts);
  const double e_loc = static_cast<double>(local_e);
  const double k = static_cast<double>(cfg.top_k);
  const double t = static_cast<double>(cfg.num_tokens);
  const double phi = std::max(0.0, routing_dispersion);

  const double global_mu = static_cast<double>(max_pairs) / e_tot;
  const double mean_rank_pairs = e_loc * global_mu;
  const double ep_ranks = e_tot / std::max(1.0, e_loc);
  auto active_prob = [&](double mu_eff, bool exact_ep1_uniform) noexcept -> double {
    if (k >= e_tot) return 1.0;
    if (mu_eff <= 0.0) return 0.0;
    if (phi > 1e-9) {
      // Exact Gamma-Poisson (Negative Binomial) zero-count complement: 1 - (1 + phi * mu)^(-1/phi).
      return 1.0 - std::pow(1.0 + phi * mu_eff, -1.0 / phi);
    }
    return exact_ep1_uniform ? (1.0 - std::pow(1.0 - k / e_tot, t))
                             : (1.0 - std::exp(-mu_eff));
  };

  if (cfg.max_local_pairs > 0u) {
    // Caller supplied an exact deterministic local pair bound (e.g., after EP AllToAllV
    // dispatch where all received valid pairs belong to [local_begin, local_begin + local_e)).
    w.local_pairs = static_cast<double>(max_pairs);
    w.mu = w.local_pairs / e_loc;
    w.p_active = active_prob(w.mu, /*exact_ep1_uniform=*/false);
  } else if (ep_ranks > 1.0 + 1e-9 && e_tot > 1.0) {
    // Under EP = P > 1 without token dispatch, the collective barrier waits for the busiest
    // of P ranks. Exact hypergeometric-sum variance plus rank-level Dirichlet-Multinomial
    // overdispersion (concentration A_rank = P / phi; reduces to exact hypergeometric at phi = 0).
    const double p_rank = e_loc / e_tot;
    const double var_hg =
        t * k * p_rank * (1.0 - p_rank) * ((e_tot - k) / (e_tot - 1.0));
    const double p_tot = static_cast<double>(max_pairs);
    const double var_dm =
        (phi > 1e-9) ? ((p_tot * p_tot * p_rank * (1.0 - p_rank)) / (ep_ranks / phi + 1.0)) : 0.0;
    const double z_p = standard_normal_ppf(1.0 - 1.0 / (ep_ranks + 1.0));
    const double pigeonhole_min = std::ceil(p_tot / ep_ranks);
    const double est_max_load = mean_rank_pairs + z_p * std::sqrt(std::max(0.0, var_hg + var_dm));
    w.local_pairs = std::min(p_tot, std::max(pigeonhole_min, est_max_load));
    w.mu = w.local_pairs / e_loc;
    w.p_active = active_prob(w.mu, /*exact_ep1_uniform=*/false);
  } else {
    w.local_pairs = mean_rank_pairs;
    w.mu = global_mu;
    w.p_active = active_prob(w.mu, /*exact_ep1_uniform=*/true);
  }
  w.active_experts = e_loc * w.p_active;
  w.expert_weight_elems = 3.0 * h * inter;
  if (cfg.quant_mode == MoeQuantMode::BF16) {
    w.expert_weight_bytes = w.expert_weight_elems * 2.0;
  } else if (cfg.quant_mode == MoeQuantMode::BlockFP8_128) {
    const double n_blocks = std::ceil(2.0 * inter / 128.0) * std::ceil(h / 128.0) +
                            std::ceil(h / 128.0) * std::ceil(inter / 128.0);
    w.expert_weight_bytes = w.expert_weight_elems * 1.0 + 4.0 * n_blocks;
  } else {
    w.expert_weight_bytes = w.expert_weight_elems * 0.5 + w.expert_weight_elems / 32.0;
  }
  w.per_pair_flops = 6.0 * h * inter;
  const double act_b = uses_fp8_mme ? 1.0 : 2.0;
  w.sram_row_bytes = h * act_b + 2.0 * inter * 4.0 + inter * act_b + h * 4.0;
  return w;
}

// Effective kernel-level hardware throughput strictly derived from (HardwareSpec x KernelEfficiency).
struct MoeEffectiveHardware {
  double hbm_eff_bytes_per_sec = 0.0;
  double sram_eff_bytes_per_sec = 0.0;
  double vpu_eff_flops_per_sec = 0.0;
  double mme_peak_flops_per_sec = 0.0;
  double mme_native_m = 64.0;
  double mme_weight_elems_per_sec = 0.0;
};

MoeEffectiveHardware derive_effective_hardware(const MoeConfig& cfg,
                                               bool uses_fp8_mme,
                                               const HardwareSpec& hw,
                                               const MoeKernelEfficiency& eff,
                                               bool weights_in_sram) noexcept {
  MoeEffectiveHardware e{};
  e.hbm_eff_bytes_per_sec = std::max(1.0, hw.hbm_peak_bytes_per_sec * eff.hbm_bw_eff);
  e.sram_eff_bytes_per_sec = std::max(1.0, hw.sram_peak_bytes_per_sec * eff.sram_bw_eff);
  // Gaudi2 TPC VPU native MAC width: 64 FMA/cycle (FP32) vs 256 FMA/cycle (FP8->FP32, 4x wider).
  const double vpu_width_mult = (cfg.quant_mode == MoeQuantMode::MXFP4) ? 4.0 : 1.0;
  e.vpu_eff_flops_per_sec =
      std::max(1.0, hw.vpu_fp32_peak_flops_per_sec() * vpu_width_mult * eff.vpu_mac_eff);
  e.mme_peak_flops_per_sec = std::max(
      1.0, uses_fp8_mme ? hw.mme_fp8_peak_flops_per_sec : hw.mme_bf16_peak_flops_per_sec);
  e.mme_native_m = std::max(1.0, static_cast<double>(hw.mme_native_m));
  if (cfg.quant_mode == MoeQuantMode::MXFP4) {
    const double deq_rate =
        std::max(1.0, hw.tpc_core_cycles_per_sec() * eff.mme_mxfp4_deq_elems_per_core_cycle);
    // Pure-HBM fallback pays 1B dequant write + 1B MME read per staged FP8 element.
    e.mme_weight_elems_per_sec =
        weights_in_sram ? deq_rate : std::min(deq_rate, e.hbm_eff_bytes_per_sec / 2.0);
  } else if (cfg.quant_mode == MoeQuantMode::BlockFP8_128) {
    const double deq_rate =
        std::max(1.0, hw.tpc_core_cycles_per_sec() * eff.mme_fp8_deq_elems_per_core_cycle);
    e.mme_weight_elems_per_sec =
        weights_in_sram ? deq_rate : std::min(deq_rate, e.hbm_eff_bytes_per_sec / 2.0);
  } else {
    // BF16 HybridMme reads strided per-expert 2B weights directly from HBM into MME.
    e.mme_weight_elems_per_sec = std::max(1.0, (e.hbm_eff_bytes_per_sec * 0.5) / 2.0);
  }
  return e;
}

struct RoutingTileStats {
  double expected_vtiles = 0.0;   // E[ceil(X / m)] for X ~ Gamma-Poisson(mu, phi), X >= 1
  double expected_overflow = 0.0; // E[max(0, X - m)] for X ~ Gamma-Poisson(mu, phi)
};

RoutingTileStats routing_tile_stats(double mu, uint32_t tile_m, double routing_dispersion) noexcept {
  RoutingTileStats out{};
  if (mu <= 0.0 || tile_m == 0u) return out;
  const double m = static_cast<double>(tile_m);
  const double phi = std::max(0.0, routing_dispersion);
  if (phi <= 1e-9) {
    if (mu < 500.0) {
      double p = std::exp(-mu);
      const uint32_t lim =
          static_cast<uint32_t>(mu + 7.0 * std::sqrt(mu) + 20.0);
      for (uint32_t c = 1u; c <= lim; ++c) {
        p *= mu / static_cast<double>(c);
        if (p < 1e-15 && static_cast<double>(c) > mu) break;
        out.expected_vtiles += p * static_cast<double>((c + tile_m - 1u) / tile_m);
        if (c > tile_m) {
          out.expected_overflow += p * static_cast<double>(c - tile_m);
        }
      }
      return out;
    }
    // Normal approximation for very large mu >= 500.
    const double sig = std::sqrt(mu);
    const double z = (m - mu) / sig;
    const double phi_n = std::exp(-0.5 * z * z) / std::sqrt(2.0 * 3.14159265358979323846);
    const double cdf = 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
    out.expected_vtiles = std::max(1.0, (mu + 0.5 * m) / m);
    out.expected_overflow = std::max(0.0, (mu - m) * (1.0 - cdf) + sig * phi_n);
    return out;
  }

  // Exact Gamma-Poisson (Negative Binomial) PMF recurrence:
  //   r = 1 / phi, q = (phi * mu) / (1 + phi * mu), p(0) = (1 + phi * mu)^(-r),
  //   p(c) = p(c - 1) * ((c - 1 + r) / c) * q.
  const double r = 1.0 / phi;
  const double q = (phi * mu) / (1.0 + phi * mu);
  const double p0 = std::pow(1.0 + phi * mu, -r);
  if (mu >= 300.0) {
    const double p_act = 1.0 - p0;
    out.expected_vtiles = std::max(p_act, (mu + 0.5 * m * p_act) / m);
    out.expected_overflow = std::max(0.0, mu - m * p_act);
    return out;
  }
  double p = p0;
  const double sig = std::sqrt(mu + phi * mu * mu);
  const uint32_t lim =
      static_cast<uint32_t>(std::min(20000.0, mu + 12.0 * sig + 30.0));
  for (uint32_t c = 1u; c <= lim; ++c) {
    p *= ((static_cast<double>(c) - 1.0 + r) / static_cast<double>(c)) * q;
    if (p < 1e-14 && static_cast<double>(c) > mu) break;
    out.expected_vtiles += p * static_cast<double>((c + tile_m - 1u) / tile_m);
    if (c > tile_m) {
      out.expected_overflow += p * static_cast<double>(c - tile_m);
    }
  }
  return out;
}

struct MoeRooflineChoice {
  MoeExecMode mode = MoeExecMode::VpuStreaming;
  uint32_t best_tile_m = 16u;
  double est_vpu_sec = 0.0;
  double est_mme_sec = 0.0;
};

MoeRooflineChoice evaluate_moe_roofline(const MoeConfig& cfg,
                                        uint32_t local_e,
                                        uint32_t max_pairs,
                                        bool uses_fp8_mme,
                                        bool mme_dims_aligned,
                                        const HardwareSpec& hw,
                                        const MoeKernelEfficiency& eff,
                                        bool weights_in_sram = true) noexcept {
  MoeRooflineChoice res{};
  const MoeAlgorithmWork work = compute_moe_algorithm_work(
      cfg, local_e, max_pairs, uses_fp8_mme, eff.routing_dispersion);
  const MoeEffectiveHardware eh =
      derive_effective_hardware(cfg, uses_fp8_mme, hw, eff, weights_in_sram);
  const double e_loc = static_cast<double>(local_e);

  // 1. VPU streaming physical roofline: active experts stream weights once vs exact-pair VPU MACs.
  const double vpu_w_s = (work.active_experts * work.expert_weight_bytes) / eh.hbm_eff_bytes_per_sec;
  const double vpu_cmp_s = (work.local_pairs * work.per_pair_flops) / eh.vpu_eff_flops_per_sec;
  res.est_vpu_sec = std::max(vpu_w_s, vpu_cmp_s) +
                    eff.vpu_overlap_penalty * std::min(vpu_w_s, vpu_cmp_s);

  // 2. HybridMme physical cost across legal M-height candidates.
  uint32_t cands[16] = {16u, 32u, 64u, 96u, 128u, 192u, 256u, 320u, 384u, 512u};
  size_t n_cands = uses_fp8_mme ? 10u : 5u;
  if (uses_fp8_mme && work.mu > 384.0) {
    const uint32_t ext_m = align_up_u32(
        static_cast<uint32_t>(work.mu + 3.0 * std::sqrt(work.mu)), hw.mme_native_m);
    if (ext_m > 512u) cands[n_cands++] = ext_m;
  }

  // MXFP4 HybridMme pre-scans all local E8M0 scale tables once regardless of active_experts.
  const double scan_overhead = (cfg.quant_mode == MoeQuantMode::MXFP4)
                                   ? ((e_loc * (work.expert_weight_elems / 32.0)) /
                                      eh.hbm_eff_bytes_per_sec)
                                   : 0.0;
  const double chunk_overhead =
      eff.mme_dispatch_delta_sec + scan_overhead +
      eff.mme_per_chunk_overhead_sec * static_cast<double>(div_ceil_u32(local_e, 16u));
  const uint32_t k_act = std::min(local_e, max_pairs);

  double best_t = std::numeric_limits<double>::infinity();
  uint32_t best_m = std::min(16u, max_pairs);
  for (size_t ci = 0u; ci < n_cands; ++ci) {
    const uint32_t raw_m = cands[ci];
    if (raw_m > max_pairs && ci > 0u) continue;
    const uint32_t m_eff = std::min(raw_m, max_pairs);
    const RoutingTileStats ps = routing_tile_stats(work.mu, m_eff, eff.routing_dispersion);
    double vtiles = 0.0;
    double ovf_s = 0.0;
    double pred_skip_s = 0.0;
    if (uses_fp8_mme) {
      vtiles = e_loc * ps.expected_vtiles;
      const uint32_t v_emitted =
          (local_e <= 512u) ? (k_act + (max_pairs - k_act) / m_eff) : k_act;
      const double skipped_tiles = std::max(0.0, static_cast<double>(v_emitted) - vtiles);
      pred_skip_s = skipped_tiles * std::max(0.0, eff.mme_pred_skip_tile_sec);
    } else {
      // BF16 executes chunked expert batches; a chunk skips only if all experts in the chunk are empty.
      const uint32_t b_chk = std::min(16u, local_e);
      const double p_chk = 1.0 - std::pow(1.0 - work.p_active, static_cast<double>(b_chk));
      vtiles = e_loc * p_chk;
      ovf_s = (e_loc * ps.expected_overflow * work.per_pair_flops) / eh.vpu_eff_flops_per_sec;
    }
    const double w_stage_s = (vtiles * work.expert_weight_elems) / eh.mme_weight_elems_per_sec;
    const double geom_eff = std::min(1.0, static_cast<double>(m_eff) / eh.mme_native_m);
    const double mme_cmp_s =
        (vtiles * static_cast<double>(m_eff) * work.per_pair_flops) /
        (eh.mme_peak_flops_per_sec * geom_eff);
    const double tpc_act_s =
        (vtiles * static_cast<double>(m_eff) * work.sram_row_bytes) / eh.sram_eff_bytes_per_sec;
    const double t_mme =
        std::max(w_stage_s, mme_cmp_s) + tpc_act_s + ovf_s + chunk_overhead + pred_skip_s;
    if (t_mme < best_t) {
      best_t = t_mme;
      best_m = m_eff;
    }
  }
  res.best_tile_m = best_m;
  res.est_mme_sec = best_t;
  res.mode = (mme_dims_aligned && best_t < res.est_vpu_sec)
                 ? MoeExecMode::HybridMme
                 : MoeExecMode::VpuStreaming;
  return res;
}

struct VpuLayoutResult {
  MoeWorkspaceLayout layout{};
  uint32_t scratch_elems = 0;
  bool uses_slm = false;
  uint32_t up_split_k_max = 1;
  uint32_t down_split_k_max = 1;
};

VpuLayoutResult build_vpu_layout(const MoeConfig& cfg, uint32_t local_e,
                                 uint32_t raw_pairs, uint32_t max_pairs, uint32_t max_groups,
                                 uint32_t i_pad, uint32_t h_pad,
                                 size_t sram_capacity_bytes) {
  const bool uses_slm =
      (local_e <= 512u && raw_pairs <= 2048u && cfg.num_tokens <= 2048u && cfg.top_k <= 64u);
  const uint64_t scratch_elems64 =
      uses_slm ? 64ull : (static_cast<uint64_t>(local_e) + 3ull * raw_pairs);
  if (scratch_elems64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: grouping scratch exceeds INT32_MAX");
  }

  VpuLayoutResult res{};
  res.scratch_elems = static_cast<uint32_t>(scratch_elems64);
  res.uses_slm = uses_slm;

  size_t cur = 0u;
  auto place = [&](size_t bytes) -> size_t {
    cur = align_up(cur, kAlign);
    const size_t off = cur;
    cur += bytes;
    return off;
  };

  // Region A: persistent routing & grouping metadata
  res.layout.group_meta_off   = place(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
  res.layout.pair_map_off     = place(static_cast<size_t>(raw_pairs) * sizeof(int32_t));
  res.layout.topk_weights_off = place(static_cast<size_t>(raw_pairs) * sizeof(float));
  res.layout.topk_ids_off     = place(static_cast<size_t>(raw_pairs) * sizeof(int32_t));

  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const size_t act_elem_bytes = is_mxfp4 ? 1u : sizeof(float);
  const uint32_t n_ib = div_ceil_u32(cfg.inter_dim, 256u);

  // Region B: inter_act (+ per-256-col inter_scale for zero-BF16 MXFP4) live from up_act -> down_acc.
  res.layout.inter_act_off = place(static_cast<size_t>(max_pairs) * i_pad * act_elem_bytes);
  if (is_mxfp4) {
    res.layout.inter_scale_off = place(static_cast<size_t>(max_pairs) * n_ib * sizeof(float));
  }

  // Region C: lifetime-shared between pre-down buffers {x_buf, [x_scale], logits, scratch} and pair_out.
  // MXFP4 stages quantized FP8_143 activations + FP32 row scales into SRAM so v_f8_ld_g hits SRAM!
  const size_t region_c_base = align_up(cur, kAlign);
  size_t pre_cur = region_c_base;
  auto place_pre = [&](size_t bytes) -> size_t {
    pre_cur = align_up(pre_cur, kAlign);
    const size_t off = pre_cur;
    pre_cur += bytes;
    return off;
  };
  const size_t x_pre_bytes =
      static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * act_elem_bytes;
  res.layout.x_buf_off = place_pre(x_pre_bytes);
  if (is_mxfp4) {
    res.layout.x_scale_off = place_pre(static_cast<size_t>(cfg.num_tokens) * sizeof(float));
  }
  const size_t x_live_end = align_up(pre_cur, kAlign);
  res.layout.logits_off        = place_pre(static_cast<size_t>(cfg.num_tokens) * cfg.num_experts * sizeof(float));
  res.layout.group_scratch_off = place_pre(static_cast<size_t>(res.scratch_elems) * sizeof(int32_t));

  res.layout.pair_out_off = region_c_base;
  const size_t single_pair_out_bytes = static_cast<size_t>(max_pairs) * h_pad * sizeof(float);
  size_t post_end = region_c_base + single_pair_out_bytes;

  // MXFP4 split Gate+Up staging (lifetime-disjoint from logits/scratch and pair_out):
  // unified single path for all MXFP4 shapes (512-col + adaptive SRAM Split-K up to 4 when
  // I % 256 == 0 and fits in SRAM; 3D 256-col fallback otherwise).
  size_t gu_end = 0u;
  uint32_t up_sk_max = 1u;
  uint32_t dn_sk_max = 1u;
  if (is_mxfp4) {
    const size_t single_gu_bytes =
        static_cast<size_t>(max_pairs) * (2u * cfg.inter_dim) * sizeof(float);
    res.layout.vpu_gu_f32_off = x_live_end;
    gu_end = x_live_end + single_gu_bytes;
    if (sram_capacity_bytes > 0u &&
        (cfg.inter_dim % 256u) == 0u && cfg.inter_dim >= 256u && cfg.hidden_dim >= 512u) {
      for (uint32_t s = 4u; s >= 2u; --s) {
        const size_t sk_gu_end = x_live_end + static_cast<size_t>(s) * single_gu_bytes;
        const size_t sk_total = align_up(std::max({pre_cur, sk_gu_end, post_end}), kAlign);
        if (sk_total <= sram_capacity_bytes) {
          up_sk_max = s;
          gu_end = sk_gu_end;
          break;
        }
      }
    }
  }
  if (is_mxfp4 && sram_capacity_bytes > 0u &&
      (cfg.hidden_dim % 512u) == 0u && cfg.hidden_dim >= 512u && cfg.inter_dim >= 512u) {
    for (uint32_t s = 4u; s >= 2u; --s) {
      const size_t sk_post_end = region_c_base + static_cast<size_t>(s) * single_pair_out_bytes;
      const size_t sk_total = align_up(std::max({pre_cur, gu_end, sk_post_end}), kAlign);
      if (sk_total <= sram_capacity_bytes) {
        dn_sk_max = s;
        post_end = sk_post_end;
        break;
      }
    }
  }

  res.up_split_k_max = up_sk_max;
  res.down_split_k_max = dn_sk_max;
  res.layout.total_bytes = align_up(std::max({pre_cur, gu_end, post_end}), kAlign);
  return res;
}

struct HybridSchedule {
  uint32_t chunk_experts = 1;
  uint32_t deq_w13_grp = 0;
  uint32_t deq_w2_grp = 0;
  uint32_t pred_step = 1;
  uint32_t num_pred_lines = 1;
  uint32_t mme_tok_stride = 0;
  uint32_t mme_pair_stride = 0;
  uint32_t scratch_elems = 0;
  uint32_t est_tpc_ops = 0;
  uint32_t est_mme_ops = 0;
  MoeWorkspaceLayout layout{};
};

// Single source of truth for HybridMme workspace layout & GraphExec op counts.
// Candidate selection evaluates the EXACT final layout (single-domain or Hot-SRAM / Cold-HBM
// split-domain), so planner selection, fits_in_sram, and uses_split_sram never drift.
HybridSchedule build_hybrid_schedule(const MoeConfig& cfg, uint32_t local_e,
                                     uint32_t num_tiles, bool zero_overflow,
                                     bool split_sram,
                                     uint32_t raw_pairs, uint32_t max_pairs, uint32_t max_groups,
                                     uint32_t i_pad, uint32_t h_pad,
                                     uint32_t mme_cap, uint32_t chunk_e,
                                     uint32_t w13_grp, uint32_t w2_grp) {
  const bool uses_fp8_mme =
      (cfg.quant_mode == MoeQuantMode::BlockFP8_128 || cfg.quant_mode == MoeQuantMode::MXFP4);
  const bool is_mxfp4 = (cfg.quant_mode == MoeQuantMode::MXFP4);
  const bool prune_p3 = uses_fp8_mme && zero_overflow;
  const uint32_t B = std::min(chunk_e, num_tiles);
  const uint32_t num_chunks = div_ceil_u32(num_tiles, B);
  const uint32_t rows_c = B * mme_cap;

  const uint32_t mme_pair_stride = next_pow2_u32(cfg.top_k);  // {1,2,4,8,16,32,64}
  const uint32_t toks_per_cl = 64u / mme_pair_stride;
  const uint32_t n_pair_cl = div_ceil_u32(cfg.num_tokens, toks_per_cl);
  const uint32_t t_pair_pad = n_pair_cl * toks_per_cl;
  const uint32_t e_stride = align_up_u32(local_e, 64u);
  const uint32_t t_per_core = div_ceil_u32(n_pair_cl, 24u) * toks_per_cl;
  const uint32_t k_stride = align_up_u32(std::max(1u, t_per_core * cfg.top_k), 64u);
  const uint64_t vtile_scratch64 =
      uses_fp8_mme
          ? (3ull * e_stride * 24ull + align_up_u32(2u * local_e, 64u) +
             static_cast<uint64_t>(k_stride) * 24ull)
          : 0ull;
  const uint64_t ovf_scratch64 =
      prune_p3 ? 0ull : (static_cast<uint64_t>(local_e) + 3ull * max_pairs);
  const uint64_t scratch_elems64 = std::max<uint64_t>(
      ovf_scratch64, std::max<uint64_t>(2ull * local_e, vtile_scratch64));
  if (scratch_elems64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: hybrid routing scratch exceeds INT32_MAX");
  }
  // BF16 legacy route stores per-expert counts at mme_tok[mme_cap, le]; FP8/MXFP4 vtile uses
  // separate part_cnt in group_scratch so mme_tok only stores [0..mme_cap-1].
  const uint32_t mme_tok_stride =
      uses_fp8_mme ? align_up_u32(mme_cap, 64u) : align_up_u32(mme_cap + 1u, 64u);

  HybridSchedule sc{};
  sc.chunk_experts = B;
  sc.deq_w13_grp = uses_fp8_mme ? w13_grp : 0u;
  sc.deq_w2_grp = uses_fp8_mme ? w2_grp : 0u;
  const uint32_t pred_step =
      uses_fp8_mme ? std::max(1u, std::gcd(B, std::gcd(w13_grp, w2_grp))) : B;
  const uint32_t num_pred_slots = div_ceil_u32(num_tiles, pred_step);
  // 3 control pairs (always, any_active, ovf) + per-slot pairs, 14 pairs per 256B predicate line.
  const uint32_t num_pred_lines = div_ceil_u32(3u + num_pred_slots, 14u);
  sc.pred_step = pred_step;
  sc.num_pred_lines = num_pred_lines;
  sc.mme_tok_stride = mme_tok_stride;
  sc.mme_pair_stride = mme_pair_stride;
  sc.scratch_elems = static_cast<uint32_t>(scratch_elems64);

  size_t hot_cur = 0u;
  auto place_hot = [&](size_t bytes) -> size_t {
    hot_cur = align_up(hot_cur, kAlign);
    const size_t off = hot_cur;
    hot_cur += bytes;
    return off;
  };
  size_t cold_cur = 0u;
  auto place_cold = [&](size_t bytes) -> size_t {
    if (!split_sram) return place_hot(bytes);
    cold_cur = align_up(cold_cur, kAlign);
    const size_t off = cold_cur;
    cold_cur += bytes;
    return off;
  };

  // Region A: persistent metadata & scales live across Phase 1 & Phase 2 (and Phase 3 when !prune_p3).
  // In split_sram mode, latency/scalar-load-sensitive metadata & scales stay in Hot SRAM,
  // while T-scaling linear-streaming / Phase-3-only buffers live in Cold HBM so large T
  // (e.g. T=8192..32768 under EP=8) keeps the 2-slot FP8 weight ping-pong inside 48 MiB SRAM.
  if (!prune_p3) {
    sc.layout.group_meta_off  = place_cold(static_cast<size_t>(max_groups) * 64u * sizeof(int32_t));
    sc.layout.pair_map_off    = place_cold(static_cast<size_t>(t_pair_pad) * mme_pair_stride * sizeof(int32_t));
  }
  sc.layout.topk_weights_off  = place_cold(static_cast<size_t>(raw_pairs) * sizeof(float));
  sc.layout.topk_ids_off      = place_cold(static_cast<size_t>(raw_pairs) * sizeof(int32_t));
  sc.layout.mme_tok_off       = place_hot(static_cast<size_t>(num_tiles) * mme_tok_stride * sizeof(int32_t));
  sc.layout.mme_pair_slot_off = place_hot(static_cast<size_t>(t_pair_pad) * mme_pair_stride * sizeof(int32_t));
  if (uses_fp8_mme) {
    // [0..V_max-1] = virtual tile -> local expert id (-1 unused), [V_max] = any_ovf, [V_max+1] = v_used
    sc.layout.mme_tile_exp_off = place_hot(static_cast<size_t>(num_tiles + 2u) * sizeof(int32_t));
    // Pre-quantized FP8_143 input activations + row scales live across Phase 1/2:
    // quantized ONCE in parallel with Router GEMM. MXFP4 reuses mme_x_fp8_off as Phase 3 x_buf_off.
    sc.layout.mme_x_fp8_off = place_cold(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim);
    sc.layout.x_scale_off   = place_hot(static_cast<size_t>(cfg.num_tokens) * sizeof(float));
    if (is_mxfp4) {
      sc.layout.x_buf_off = sc.layout.mme_x_fp8_off;
      const uint32_t f13_stride = align_up_u32(div_ceil_u32(2u * cfg.inter_dim, 256u), 64u);
      const uint32_t f2_stride  = align_up_u32(div_ceil_u32(cfg.hidden_dim, 256u), 64u);
      const uint32_t ce13_stride = align_up_u32(2u * cfg.inter_dim, 256u);
      const uint32_t ce2_stride  = align_up_u32(cfg.hidden_dim, 256u);
      sc.layout.mme_mx4_flags13_off =
          place_hot(static_cast<size_t>(local_e) * f13_stride * sizeof(int32_t));
      sc.layout.mme_mx4_flags2_off =
          place_hot(static_cast<size_t>(local_e) * f2_stride * sizeof(int32_t));
      sc.layout.mme_mx4_ce13_off =
          place_hot(static_cast<size_t>(local_e) * ce13_stride);
      sc.layout.mme_mx4_ce2_off =
          place_hot(static_cast<size_t>(local_e) * ce2_stride);
    }
  }
  sc.layout.mme_pred_lines_off = place_hot(static_cast<size_t>(num_pred_lines) * 256u);

  const size_t hot_shared_base  = align_up(hot_cur, kAlign);
  const size_t cold_shared_base = split_sram ? align_up(cold_cur, kAlign) : hot_shared_base;

  // Phase 0/1: logits + hybrid routing scratch (dead before Phase 2 starts!).
  // In split_sram mode, T*E_total logits live in Cold HBM (disjoint from Region A and
  // overlaid with Cold Phase 2/3) so large T (e.g. 32K) never spills Hot SRAM.
  size_t hot_p01  = hot_shared_base;
  size_t cold_p01 = cold_shared_base;
  auto place_p01 = [&](size_t bytes) -> size_t {
    hot_p01 = align_up(hot_p01, kAlign);
    const size_t off = hot_p01;
    hot_p01 += bytes;
    return off;
  };
  auto place_cold_p01 = [&](size_t bytes) -> size_t {
    if (!split_sram) return place_p01(bytes);
    cold_p01 = align_up(cold_p01, kAlign);
    const size_t off = cold_p01;
    cold_p01 += bytes;
    return off;
  };
  sc.layout.logits_off        = place_cold_p01(static_cast<size_t>(cfg.num_tokens) * cfg.num_experts * sizeof(float));
  sc.layout.group_scratch_off = place_p01(static_cast<size_t>(sc.scratch_elems) * sizeof(int32_t));

  // Phase 2:
  //   - Hot SRAM (`hot_p2`): 2-slot FP8 weight Ping-Pong (`w_slot0/1`) + per-chunk scales (`ce13`, `ce2`,
  //     `chunk_x_scale`, `chunk_act_scale`). Eliminates concurrent MME||TPC HBM contention & per-row/pair
  //     scale reloads while keeping large B (zero `out_acc` RMW amplification!).
  //   - Cold HBM (`cold_p2`, or unified with `hot_p2` when `!split_sram`): large linear-streaming tensors
  //     (`out_acc`, `chunk_x`, `chunk_gu`, `chunk_dn`, `chunk_act`).
  const size_t mme_elem_bytes = uses_fp8_mme ? 1u : 2u;  // FP8_143 (1B) for BlockFP8/MXFP4, BF16 (2B) for BF16
  size_t cold_p2 = cold_shared_base;
  size_t hot_p2  = hot_shared_base;
  auto place_cold_p2 = [&](size_t bytes) -> size_t {
    cold_p2 = align_up(cold_p2, kAlign);
    const size_t off = cold_p2;
    cold_p2 += bytes;
    return off;
  };
  auto place_hot_p2 = [&](size_t bytes) -> size_t {
    if (!split_sram) return place_cold_p2(bytes);
    hot_p2 = align_up(hot_p2, kAlign);
    const size_t off = hot_p2;
    hot_p2 += bytes;
    return off;
  };

  if (num_chunks > 1u) {
    sc.layout.mme_out_acc_off = place_cold_p2(static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * sizeof(float));
  }
  const size_t io_base = align_up(cold_p2, kAlign);
  sc.layout.mme_chunk_x_off = io_base;
  const size_t chunk_x_b = static_cast<size_t>(rows_c) * cfg.hidden_dim * mme_elem_bytes;
  sc.layout.mme_chunk_gu_off = align_up(io_base + chunk_x_b, kAlign);
  const size_t gu_end = sc.layout.mme_chunk_gu_off +
                        static_cast<size_t>(rows_c) * (2u * cfg.inter_dim) * sizeof(float);
  sc.layout.mme_chunk_dn_off = io_base;
  const size_t dn_end = io_base + static_cast<size_t>(rows_c) * cfg.hidden_dim * sizeof(float);
  cold_p2 = align_up(std::max(gu_end, dn_end), kAlign);

  size_t scatter_live_end = align_up(dn_end, kAlign);
  if (uses_fp8_mme) {
    sc.layout.mme_chunk_act_scale_off = place_hot_p2(static_cast<size_t>(rows_c) * sizeof(float));
    sc.layout.mme_chunk_ce2_off       = place_hot_p2(static_cast<size_t>(B) * cfg.hidden_dim * sizeof(float));
    if (!split_sram) {
      scatter_live_end = align_up(cold_p2, kAlign);
    }
    sc.layout.mme_chunk_x_scale_off   = place_hot_p2(static_cast<size_t>(rows_c) * sizeof(float));
    sc.layout.mme_chunk_ce13_off      = place_hot_p2(static_cast<size_t>(B) * (2u * cfg.inter_dim) * sizeof(float));
  }

  sc.layout.mme_chunk_act_off = place_cold_p2(static_cast<size_t>(rows_c) * cfg.inter_dim * mme_elem_bytes);
  if (uses_fp8_mme) {
    const size_t w13_e_b = static_cast<size_t>(2u * cfg.inter_dim) * cfg.hidden_dim * mme_elem_bytes;
    const size_t w2_e_b  = static_cast<size_t>(cfg.hidden_dim) * cfg.inter_dim * mme_elem_bytes;
    const size_t slot_b = std::max(static_cast<size_t>(w13_grp) * w13_e_b,
                                   static_cast<size_t>(w2_grp) * w2_e_b);
    sc.layout.mme_w_slot0_off = place_hot_p2(slot_b);
    sc.layout.mme_w_slot1_off = place_hot_p2(slot_b);
  }
  const size_t cold_p2_end = align_up(cold_p2, kAlign);
  const size_t hot_p2_end  = align_up(hot_p2, kAlign);

  // Phase 3: Zero-Drop VPU overflow fallback (reuses cold_shared_base after Phase 2 completes!).
  // Pruned completely (0 bytes, 0 ops) when `prune_p3` proves zero overflow across all valid routes.
  size_t p3_end = cold_shared_base;
  if (!prune_p3) {
    const size_t p3_elem_bytes = is_mxfp4 ? 1u : sizeof(float);
    const uint32_t n_ib = div_ceil_u32(cfg.inter_dim, 256u);
    sc.layout.inter_act_off = cold_shared_base;
    size_t inter_cur =
        align_up(cold_shared_base + static_cast<size_t>(max_pairs) * i_pad * p3_elem_bytes, kAlign);
    if (is_mxfp4) {
      sc.layout.inter_scale_off = inter_cur;
      inter_cur = align_up(inter_cur + static_cast<size_t>(max_pairs) * n_ib * sizeof(float), kAlign);
    }
    size_t x_cur = inter_cur;
    if (!is_mxfp4) {
      sc.layout.x_buf_off = std::max(inter_cur, scatter_live_end);
      x_cur = align_up(
          sc.layout.x_buf_off + static_cast<size_t>(cfg.num_tokens) * cfg.hidden_dim * p3_elem_bytes,
          kAlign);
    }
    sc.layout.pair_out_off = inter_cur;
    const size_t pair_out_end =
        sc.layout.pair_out_off + static_cast<size_t>(max_pairs) * h_pad * sizeof(float);
    size_t gu_f32_end = inter_cur;
    if (is_mxfp4) {
      // Phase 3 MXFP4 split Gate+Up staging is lifetime-disjoint from pair_out (up -> act -> down).
      sc.layout.vpu_gu_f32_off = inter_cur;
      gu_f32_end = sc.layout.vpu_gu_f32_off +
                   static_cast<size_t>(max_pairs) * (2u * cfg.inter_dim) * sizeof(float);
    }
    p3_end = align_up(std::max({x_cur, pair_out_end, gu_f32_end}), kAlign);
  }

  if (split_sram) {
    sc.layout.sram_bytes  = align_up(std::max(hot_p01, hot_p2_end), kAlign);
    sc.layout.total_bytes = align_up(std::max({cold_p01, cold_p2_end, p3_end}), kAlign);
  } else {
    sc.layout.total_bytes = align_up(std::max({hot_p01, cold_p2_end, p3_end}), kAlign);
    sc.layout.sram_bytes  = sc.layout.total_bytes;
  }

  // Exact GraphExec op-count estimate (router + route + chunks + dequants + optional Phase 3 ovf).
  auto count_acts = [](uint32_t m, uint32_t n, uint32_t k, uint32_t batch, DType dt_in) -> uint32_t {
    GemmParams gp{};
    gp.addr_a = 0x100000ull; gp.addr_b = 0x200000ull; gp.addr_c = 0x300000ull;
    gp.M = m; gp.N = n; gp.K = k; gp.batch = batch;
    gp.dtype_in = dt_in; gp.dtype_out = DType::FP32;
    gp.trans_b = true;
    return static_cast<uint32_t>(count_gemm_activations(gp));
  };
  const DType moe_mme_dt = uses_fp8_mme ? DType::FP8_143 : DType::BF16;
  uint32_t deq_ops = 0u;
  uint32_t mme_acts = count_acts(cfg.num_tokens, cfg.num_experts, cfg.hidden_dim, 1u, DType::BF16);
  for (uint32_t v0 = 0u; v0 < num_tiles; v0 += B) {
    const uint32_t bl = std::min(B, num_tiles - v0);
    if (uses_fp8_mme) {
      deq_ops += div_ceil_u32(bl, w13_grp) + div_ceil_u32(bl, w2_grp);
      for (uint32_t b = 0u; b < bl; b += w13_grp) {
        mme_acts += count_acts(mme_cap, 2u * cfg.inter_dim, cfg.hidden_dim,
                               std::min(w13_grp, bl - b), moe_mme_dt);
      }
      for (uint32_t b = 0u; b < bl; b += w2_grp) {
        mme_acts += count_acts(mme_cap, cfg.hidden_dim, cfg.inter_dim,
                               std::min(w2_grp, bl - b), moe_mme_dt);
      }
    } else {
      mme_acts += count_acts(mme_cap, 2u * cfg.inter_dim, cfg.hidden_dim, bl, moe_mme_dt);
      mme_acts += count_acts(mme_cap, cfg.hidden_dim, cfg.inter_dim, bl, moe_mme_dt);
    }
  }
  const uint32_t base_tpc_ops = uses_fp8_mme
      ? (prune_p3 ? (is_mxfp4 ? 8u : 7u) : (is_mxfp4 ? 13u : 12u))
      : 9u;
  sc.est_tpc_ops = base_tpc_ops + 3u * num_chunks + deq_ops;
  sc.est_mme_ops = mme_acts;
  return sc;
}

}  // namespace

MoePlan MoePlan::plan(const MoeConfig& cfg, size_t sram_capacity_bytes) {
  HardwareSpec hw = HardwareSpec::gaudi2();
  hw.sram_capacity_bytes = sram_capacity_bytes;
  return plan(cfg, hw, MoeKernelEfficiency{});
}

MoePlan MoePlan::plan(const MoeConfig& cfg,
                      const HardwareSpec& hw,
                      const MoeKernelEfficiency& eff) {
  const size_t sram_capacity_bytes = hw.sram_capacity_bytes;
  if (hw.tpc_cores == 0u || hw.mme_cores == 0u || hw.mme_native_m == 0u ||
      !(hw.tpc_clock_hz > 0.0) || !(hw.hbm_peak_bytes_per_sec > 0.0) ||
      !(hw.sram_peak_bytes_per_sec > 0.0) || !(hw.mme_bf16_peak_flops_per_sec > 0.0) ||
      !(hw.mme_fp8_peak_flops_per_sec > 0.0)) {
    throw std::invalid_argument("MoePlan: HardwareSpec fields must be positive");
  }
  if (!std::isfinite(eff.mme_pred_skip_tile_sec) || eff.mme_pred_skip_tile_sec < 0.0 ||
      !std::isfinite(eff.routing_dispersion) || eff.routing_dispersion < 0.0) {
    throw std::invalid_argument(
        "MoePlan: MoeKernelEfficiency skip-tile latency and routing dispersion must be finite and >= 0");
  }
  if (cfg.num_tokens == 0u || cfg.num_tokens > kMaxI32) {
    throw std::invalid_argument("MoePlan: num_tokens must be in [1, INT32_MAX]");
  }
  if (cfg.hidden_dim == 0u || cfg.hidden_dim > kMaxI32 ||
      cfg.inter_dim == 0u || static_cast<uint64_t>(cfg.inter_dim) * 2ull > kMaxI32) {
    throw std::invalid_argument("MoePlan: invalid hidden_dim or inter_dim");
  }
  if (cfg.num_experts == 0u || cfg.num_experts > 2048u) {
    throw std::invalid_argument("MoePlan: num_experts must be in [1, 2048]");
  }
  if (cfg.top_k == 0u || cfg.top_k > 64u || cfg.top_k > cfg.num_experts) {
    throw std::invalid_argument("MoePlan: top_k must be in [1, min(64, num_experts)]");
  }

  const uint32_t local_e = (cfg.local_experts == 0u) ? cfg.num_experts : cfg.local_experts;
  if (local_e == 0u ||
      static_cast<uint64_t>(cfg.local_begin) + local_e > static_cast<uint64_t>(cfg.num_experts)) {
    throw std::invalid_argument("MoePlan: [local_begin, local_begin + local_experts) out of range");
  }
  if (cfg.quant_mode == MoeQuantMode::BlockFP8_128 && (cfg.inter_dim % 64u) != 0u) {
    throw std::invalid_argument(
        "MoePlan: BlockFP8_128 requires inter_dim to be a multiple of 64");
  }
  if (cfg.quant_mode == MoeQuantMode::MXFP4 &&
      ((cfg.hidden_dim % 32u) != 0u || (cfg.inter_dim % 32u) != 0u)) {
    throw std::invalid_argument(
        "MoePlan: MXFP4 requires hidden_dim and inter_dim to be multiples of 32 (OCP group-32 boundary)");
  }
  if (cfg.out_dtype != DType::BF16 && cfg.out_dtype != DType::FP32) {
    throw std::invalid_argument("MoePlan: out_dtype must be DType::BF16 or DType::FP32");
  }
  if (!std::isfinite(cfg.routed_scale) || !std::isfinite(cfg.clamp_limit) ||
      cfg.clamp_limit < 0.0f) {
    throw std::invalid_argument("MoePlan: routed_scale must be finite and clamp_limit >= 0");
  }

  const uint64_t raw_pairs64 = static_cast<uint64_t>(cfg.num_tokens) * cfg.top_k;
  if (raw_pairs64 == 0ull || raw_pairs64 > kMaxI32) {
    throw std::invalid_argument("MoePlan: num_tokens * top_k exceeds INT32_MAX");
  }
  const uint32_t raw_pairs = static_cast<uint32_t>(raw_pairs64);
  if (cfg.max_local_pairs > raw_pairs) {
    throw std::invalid_argument("MoePlan: max_local_pairs exceeds num_tokens * top_k");
  }
  const uint32_t max_pairs = (cfg.max_local_pairs > 0u) ? cfg.max_local_pairs : raw_pairs;
  const uint32_t max_groups = max_pairs;

  const uint32_t i_pad = align_up_u32(cfg.inter_dim, 64u);
  const uint32_t h_pad = align_up_u32(cfg.hidden_dim, 64u);

  // Guard 32-bit TPC tensor strides for 3D weight tensors & 2D intermediate buffers.
  const uint64_t w13_plane = static_cast<uint64_t>(2u * cfg.inter_dim) * cfg.hidden_dim;
  const uint64_t w2_plane = static_cast<uint64_t>(cfg.hidden_dim) * cfg.inter_dim;
  if (w13_plane > std::numeric_limits<uint32_t>::max() ||
      w2_plane > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("MoePlan: single-expert weight matrix exceeds 32-bit TPC stride");
  }
  if (static_cast<uint64_t>(i_pad) * max_pairs > std::numeric_limits<uint32_t>::max() ||
      static_cast<uint64_t>(h_pad) * max_pairs > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("MoePlan: intermediate buffer exceeds 32-bit TPC stride");
  }

  // Decide execution mode (VpuStreaming vs HybridMme).
  // Gaudi2 MME CD granularity: BF16 requires K % 8 == 0; FP8_143 (BlockFP8_128 & MXFP4) requires K % 16 == 0.
  // GateUp uses K = hidden_dim and Down uses K = inter_dim.
  const bool uses_fp8_mme =
      (cfg.quant_mode == MoeQuantMode::BlockFP8_128 || cfg.quant_mode == MoeQuantMode::MXFP4);
  const uint32_t mme_k_align = uses_fp8_mme ? 16u : 8u;
  const bool mme_dims_aligned =
      ((cfg.hidden_dim % mme_k_align) == 0u) && ((cfg.inter_dim % mme_k_align) == 0u);
  MoeExecMode resolved = cfg.exec_mode;
  if (resolved == MoeExecMode::HybridMme && !mme_dims_aligned) {
    throw std::invalid_argument(
        uses_fp8_mme
            ? "MoePlan: FP8 HybridMme requires hidden_dim and inter_dim to be multiples of 16"
            : "MoePlan: BF16 HybridMme requires hidden_dim and inter_dim to be multiples of 8");
  }
  const MoeRooflineChoice roofline =
      evaluate_moe_roofline(cfg, local_e, max_pairs, uses_fp8_mme, mme_dims_aligned, hw, eff);
  if (resolved == MoeExecMode::Auto) {
    resolved = roofline.mode;
  }

  // Compute HybridMme tile height (mme_cap), virtual tile budget (mme_num_tiles), and workspace.
  uint32_t mme_cap = 0u;
  uint32_t mme_num_tiles = 0u;
  bool mme_zero_overflow = false;
  bool uses_split_sram = false;
  HybridSchedule hsched{};
  if (resolved == MoeExecMode::HybridMme) {
    if (cfg.mme_capacity > 0u) {
      mme_cap = std::min(cfg.mme_capacity, max_pairs);
    } else {
      mme_cap = std::min(roofline.best_tile_m, max_pairs);
    }

    // Tight mathematical zero-overflow tile bound for ANY routing distribution:
    //   max_{sum n_e <= P} sum ceil(n_e / tile_m) = k + floor((P - k) / tile_m), k = min(E_loc, P).
    // On FP8/MXFP4, decouple V_max = min(v_worst, graph_op_budget) from local_experts so both
    // large-batch natural and heavy Zipfian skew stay zero-overflow without inflating tile_m!
    // BF16 keeps V_max = local_experts until BF16 adopts virtual-tile weight indirection.
    const uint32_t k_act = std::min(local_e, max_pairs);
    const uint32_t v_worst = k_act + (max_pairs - k_act) / mme_cap;
    if (uses_fp8_mme) {
      const bool is_mx = (cfg.quant_mode == MoeQuantMode::MXFP4);
      const uint32_t base_ops_zero = is_mx ? 8u : 7u;
      const uint32_t base_ops_ovf  = is_mx ? 13u : 12u;
      auto calc_max_v = [&](uint32_t base_ops) -> uint32_t {
        // Max tiles representable by largest candidate (B=64, w13g=4, w2g=8 -> 27 TPC ops/chunk),
        // 16-bit full_v0/full_cnt packing in exp_plan (<= 32767), and 32-bit slot index.
        const uint32_t max_chunks_tpc = (kMaxGraphTpcOps - base_ops) / 27u;
        uint32_t mv = std::min<uint32_t>(32767u, max_chunks_tpc * 64u);
        if (mme_cap > 0u) {
          mv = std::min<uint32_t>(mv, static_cast<uint32_t>(kMaxI32 / mme_cap));
        }
        return mv;
      };
      // Multi-tile virtual-tile splitting runs in SLM for local_e <= 512; for local_e > 512
      // vtile_assign falls back to <= 1 tile per active expert (zero-overflow only if P <= tile_m).
      // Size V_max strictly from the exact mathematical pigeonhole bound `v_worst` on
      // `max_pairs` (which equals the caller's exact `max_local_pairs` after EP AllToAllV
      // dispatch, or `num_tokens * top_k` when unbounded) — zero routing-distribution guesses,
      // zero empirical skew constants, and zero Phase 3 VPU overflow cliff whenever `v_worst`
      // fits inside the hardware Static-CQ descriptor budget `calc_max_v`.
      const uint32_t v_need = (local_e <= 512u) ? v_worst : k_act;
      const bool can_be_zero =
          (local_e <= 512u || max_pairs <= mme_cap) && (v_need <= calc_max_v(base_ops_zero));
      if (can_be_zero) {
        mme_num_tiles = std::max(1u, v_need);
        mme_zero_overflow = true;
      } else {
        mme_num_tiles = std::max(1u, std::min(v_need, calc_max_v(base_ops_ovf)));
        mme_zero_overflow = false;
      }
    } else {
      mme_num_tiles = local_e;
      mme_zero_overflow = false;
    }

    if (mme_cap == 0u || static_cast<uint64_t>(mme_num_tiles) * mme_cap > kMaxI32) {
      throw std::invalid_argument("MoePlan: invalid mme_capacity");
    }

    // Search largest high-throughput (chunk_experts, w13_grp, w2_grp):
    //   1) Prefer complete single-domain SRAM residency (0 HBM workspace required).
    //   2) If single-domain exceeds sram_capacity_bytes (>0), select Hot-SRAM Phase 2 +
    //      Cold-HBM T-scaling split workspace (shrinking chunk size B as needed so hot
    //      chunk_x/gu/act/dn + 2-slot FP8 weights stay in 48 MiB SRAM!).
    //   3) If sram_capacity_bytes == 0 (or even B=1 hot exceeds SRAM), fall back to pure HBM.
    struct Cand { uint32_t B, w13g, w2g; };
    const Cand fp8_mme_cands[] = {
        {64u, 4u, 8u}, {32u, 4u, 8u}, {16u, 4u, 8u}, {8u, 4u, 8u}, {4u, 4u, 4u},
        {16u, 2u, 4u}, {12u, 2u, 4u}, {8u, 2u, 4u},  {4u, 2u, 4u},
        {16u, 1u, 2u}, {8u, 1u, 2u},  {4u, 1u, 2u},  {4u, 1u, 1u},
        {2u, 1u, 1u},  {1u, 1u, 1u},
    };
    const Cand bf16_cands[] = {
        {16u, 0u, 0u}, {8u, 0u, 0u}, {4u, 0u, 0u}, {2u, 0u, 0u}, {1u, 0u, 0u},
    };

    bool found_sram = false;
    bool found_split_sram = false;
    bool found_budget = false;
    HybridSchedule split_sched{};
    HybridSchedule best_budget{};

    const Cand* list = uses_fp8_mme ? fp8_mme_cands : bf16_cands;
    const size_t n_cands = uses_fp8_mme
        ? (sizeof(fp8_mme_cands) / sizeof(fp8_mme_cands[0]))
        : (sizeof(bf16_cands) / sizeof(bf16_cands[0]));
    for (size_t ci = 0; ci < n_cands; ++ci) {
      const auto& c = list[ci];
      const uint32_t B = std::min(c.B, mme_num_tiles);
      const uint32_t w13g = uses_fp8_mme ? std::min(c.w13g, B) : 0u;
      const uint32_t w2g = uses_fp8_mme ? std::min(c.w2g, B) : 0u;
      auto sc = build_hybrid_schedule(cfg, local_e, mme_num_tiles, mme_zero_overflow,
                                      /*split_sram=*/false, raw_pairs, max_pairs, max_groups,
                                      i_pad, h_pad, mme_cap, B, w13g, w2g);
      if (sc.est_tpc_ops <= kMaxGraphTpcOps && sc.est_mme_ops <= kMaxGraphMmeOps) {
        if (!found_budget) {
          best_budget = sc;
          found_budget = true;
        }
        if (sc.layout.total_bytes <= sram_capacity_bytes) {
          hsched = sc;
          found_sram = true;
          break;
        }
      }
    }

    if (sram_capacity_bytes > 0u) {
      for (size_t ci = 0; ci < n_cands; ++ci) {
        const auto& c = list[ci];
        const uint32_t B = std::min(c.B, mme_num_tiles);
        const uint32_t w13g = uses_fp8_mme ? std::min(c.w13g, B) : 0u;
        const uint32_t w2g = uses_fp8_mme ? std::min(c.w2g, B) : 0u;
        auto sc = build_hybrid_schedule(cfg, local_e, mme_num_tiles, mme_zero_overflow,
                                        /*split_sram=*/true, raw_pairs, max_pairs, max_groups,
                                        i_pad, h_pad, mme_cap, B, w13g, w2g);
        if (sc.est_tpc_ops <= kMaxGraphTpcOps && sc.est_mme_ops <= kMaxGraphMmeOps &&
            sc.layout.sram_bytes <= sram_capacity_bytes) {
          split_sched = sc;
          found_split_sram = true;
          break;
        }
      }
    }

    if (found_sram && found_split_sram &&
        (split_sched.chunk_experts > hsched.chunk_experts ||
         split_sched.deq_w13_grp > hsched.deq_w13_grp ||
         split_sched.deq_w2_grp > hsched.deq_w2_grp)) {
      // Compare Full-SRAM vs Split-SRAM by physical cost rather than greedy first-fit:
      // both keep the 2-slot FP8 weight ping-pong in Hot SRAM, so weight staging & MME
      // FLOPs are identical; they differ strictly in chunk/dispatch overhead vs moving
      // active-tile activations from SRAM to Cold HBM.
      const MoeAlgorithmWork work = compute_moe_algorithm_work(
          cfg, local_e, max_pairs, uses_fp8_mme, eff.routing_dispersion);
      const MoeEffectiveHardware eh =
          derive_effective_hardware(cfg, uses_fp8_mme, hw, eff, /*weights_in_sram=*/true);
      const RoutingTileStats ps = routing_tile_stats(work.mu, mme_cap, eff.routing_dispersion);
      const double vtiles = uses_fp8_mme
          ? (static_cast<double>(local_e) * ps.expected_vtiles)
          : (static_cast<double>(local_e) *
             (1.0 - std::pow(1.0 - work.p_active, static_cast<double>(std::min(16u, local_e)))));
      const double act_bytes = vtiles * static_cast<double>(mme_cap) * work.sram_row_bytes;
      const double full_chunks =
          static_cast<double>(div_ceil_u32(mme_num_tiles, hsched.chunk_experts));
      const double split_chunks =
          static_cast<double>(div_ceil_u32(mme_num_tiles, split_sched.chunk_experts));
      const double full_cost =
          full_chunks * eff.mme_per_chunk_overhead_sec + act_bytes / eh.sram_eff_bytes_per_sec;
      // Split-SRAM moves chunk activations (x/gu/act/dn) and out_acc to Cold HBM, where both
      // producer writes and consumer reads traverse the shared HBM bus (2x transfer volume).
      const double split_cost =
          split_chunks * eff.mme_per_chunk_overhead_sec +
          (2.0 * act_bytes) / eh.hbm_eff_bytes_per_sec;
      if (split_cost < full_cost) {
        hsched = split_sched;
        uses_split_sram = true;
      }
    } else if (found_sram) {
      // Selected highest-throughput schedule whose complete workspace fits in SRAM.
    } else if (cfg.exec_mode == MoeExecMode::Auto) {
      // Trust the physical roofline: Split-SRAM HybridMme keeps the 2-slot FP8 weight ping-pong
      // in SRAM (same dequant throughput as full-SRAM), whereas Pure-HBM must be re-evaluated
      // with HBM weight-staging bandwidth before committing over VpuStreaming.
      if (found_split_sram) {
        hsched = split_sched;
        uses_split_sram = true;
      } else if (found_budget &&
                 evaluate_moe_roofline(cfg, local_e, max_pairs, uses_fp8_mme,
                                       mme_dims_aligned, hw, eff,
                                       /*weights_in_sram=*/false).mode == MoeExecMode::HybridMme) {
        hsched = best_budget;
      } else {
        resolved = MoeExecMode::VpuStreaming;
        mme_cap = 0u;
      }
    } else if (found_split_sram) {
      hsched = split_sched;
      uses_split_sram = true;
    } else if (found_budget) {
      // Pure-HBM fallback (e.g. sram_capacity_bytes == 0 or extreme hot chunk > SRAM).
      hsched = best_budget;
    } else {
      throw std::invalid_argument(
          "MoePlan: HybridMme exceeds Gaudi2 single-GraphExec Virtual SOB op budget");
    }
  }

  MoePlan p{};
  p.cfg = cfg;
  p.cfg.local_experts = local_e;
  p.resolved_mode = resolved;
  p.local_experts = local_e;
  p.max_pairs = max_pairs;
  p.max_groups = max_groups;
  p.i_pad = i_pad;
  p.h_pad = h_pad;

  if (resolved == MoeExecMode::VpuStreaming) {
    const auto vpu = build_vpu_layout(
        cfg, local_e, raw_pairs, max_pairs, max_groups, i_pad, h_pad, sram_capacity_bytes);
    p.scratch_elems = vpu.scratch_elems;
    p.uses_slm_grouping = vpu.uses_slm;
    p.vpu_up_split_k_max = vpu.up_split_k_max;
    p.vpu_down_split_k_max = vpu.down_split_k_max;
    p.layout = vpu.layout;
    p.workspace_bytes = p.layout.total_bytes;
    p.fits_in_sram = (p.workspace_bytes <= sram_capacity_bytes);
    p.uses_split_sram = false;
    p.sram_workspace_bytes = p.fits_in_sram ? p.workspace_bytes : 0u;
    p.layout.sram_bytes = p.sram_workspace_bytes;
    p.est_tpc_ops = (cfg.quant_mode == MoeQuantMode::MXFP4) ? 7u : 6u;
    if (cfg.num_tokens > 1u && (cfg.hidden_dim % 8u) == 0u) {
      GemmParams rgp{};
      rgp.addr_a = 0x100000ull; rgp.addr_b = 0x200000ull; rgp.addr_c = 0x300000ull;
      rgp.M = cfg.num_tokens; rgp.N = cfg.num_experts; rgp.K = cfg.hidden_dim;
      rgp.dtype_in = DType::BF16; rgp.dtype_out = DType::FP32; rgp.trans_b = true;
      p.est_mme_acts = static_cast<uint32_t>(count_gemm_activations(rgp));
    }
    return p;
  }

  p.scratch_elems = hsched.scratch_elems;
  p.uses_slm_grouping = true;
  p.mme_cap = mme_cap;
  p.mme_num_tiles = mme_num_tiles;
  p.mme_zero_overflow = mme_zero_overflow;
  p.supports_valid_tokens =
      mme_zero_overflow &&
      (cfg.quant_mode == MoeQuantMode::MXFP4 || cfg.quant_mode == MoeQuantMode::BlockFP8_128);
  p.mme_tok_stride = hsched.mme_tok_stride;
  p.mme_pair_stride = hsched.mme_pair_stride;
  p.mme_chunk_experts = hsched.chunk_experts;
  p.mme_deq_w13_grp = hsched.deq_w13_grp;
  p.mme_deq_w2_grp = hsched.deq_w2_grp;
  p.mme_pred_step = hsched.pred_step;
  p.mme_num_pred_lines = hsched.num_pred_lines;
  p.layout = hsched.layout;
  p.workspace_bytes = p.layout.total_bytes;
  p.uses_split_sram = uses_split_sram;
  p.fits_in_sram = (!uses_split_sram && p.workspace_bytes <= sram_capacity_bytes);
  p.sram_workspace_bytes = uses_split_sram
      ? p.layout.sram_bytes
      : (p.fits_in_sram ? p.workspace_bytes : 0u);
  p.layout.sram_bytes = p.sram_workspace_bytes;
  p.est_tpc_ops = hsched.est_tpc_ops;
  p.est_mme_acts = hsched.est_mme_ops;
  return p;
}

}  // namespace gaudirt::ops
