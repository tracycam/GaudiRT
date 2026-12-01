// SPDX-License-Identifier: Apache-2.0
#include "moe_ops.hpp"

#include "bridge_internal.hpp"
#include "cold_recipe.hpp"
#include "eager_copy.hpp"
#include "eager_index.hpp"
#include "fx_op_lowering.hpp"
#include "parts/experts.hpp"
#include "temporaries.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <perf_lib_layer_params.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace gaudirt::generic {
using namespace runtime;

namespace {

ColdRecipe& swiglu_oai_recipe(Context& ctx, uint64_t rows, uint64_t width,
                              float alpha, float limit, float up_bias) {
  uint32_t a_bits = 0, l_bits = 0, b_bits = 0;
  std::memcpy(&a_bits, &alpha, sizeof(a_bits));
  std::memcpy(&l_bits, &limit, sizeof(l_bits));
  std::memcpy(&b_bits, &up_bias, sizeof(b_bits));
  const std::string sig = "swiglu_oai_v1:" + std::to_string(rows) + ":" + std::to_string(width) +
                          ":" + std::to_string(a_bits) + ":" + std::to_string(l_bits) + ":" +
                          std::to_string(b_bits);
  return get_or_compile_cold_recipe_sig(ctx, "cold_swiglu_oai_", sig, 2,
                                        [&](SynapseGraphBuilder& builder) {
    auto in = builder.tensor(syn_type_bf16, {2ULL * width, rows}, 0);
    auto out = builder.tensor(syn_type_bf16, {width, rows}, 1);
    struct SwigluOaiParams {
      float alpha;
      float limit;
      float up_bias;
    } p{alpha, limit, up_bias};
    builder.node(NodeSpec{"gk_swiglu_oai_bf16_v1", {in}, {out}, pack_node_params(p)});
  });
}

ColdRecipe& rms_norm_gated_recipe(Context& ctx, uint64_t d, uint64_t rows, bool gamma_f32,
                                  float epsilon, int32_t gate_mode, int32_t norm_before_gate) {
  uint32_t eps_bits = 0;
  std::memcpy(&eps_bits, &epsilon, sizeof(eps_bits));
  const std::string sig = "rms_gated_v1:" + std::to_string(d) + ":" + std::to_string(rows) + ":" +
                          std::to_string(gamma_f32) + ":" + std::to_string(eps_bits) + ":" +
                          std::to_string(gate_mode) + ":" + std::to_string(norm_before_gate);
  return get_or_compile_cold_recipe_sig(ctx, "cold_rmsnorm_gated_", sig, 4,
                                        [&](SynapseGraphBuilder& builder) {
    auto x = builder.tensor(syn_type_bf16, {d, rows}, 0);
    auto gate = builder.tensor(syn_type_bf16, {d, rows}, 1);
    auto w = builder.tensor(gamma_f32 ? syn_type_float : syn_type_bf16, {d}, 2);
    auto out = builder.tensor(syn_type_bf16, {d, rows}, 3);
    emit_rms_norm_gated(builder, x, gate, w, out, epsilon, gate_mode, norm_before_gate, gamma_f32);
  });
}

ColdRecipe& mxfp4_linear_recipe(Context& ctx, uint64_t m_bucket, uint64_t k_dim, uint64_t n_dim,
                                bool has_bias, bool bias_bf16) {
  const std::string sig = "mxfp4_linear_v1:" + std::to_string(m_bucket) + ":" +
                          std::to_string(k_dim) + ":" + std::to_string(n_dim) + ":" +
                          std::to_string(has_bias) + ":" + std::to_string(bias_bf16);
  const size_t io_count = has_bias ? 5 : 4;
  return get_or_compile_cold_recipe_sig(ctx, "cold_mxfp4_lin_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    auto x = builder.tensor(syn_type_bf16, {k_dim, m_bucket}, 0);
    auto w_packed = builder.tensor(syn_type_uint8, {k_dim / 2, n_dim}, 1);
    auto w_scale = builder.tensor(syn_type_uint8, {k_dim / 32, n_dim}, 2);
    synTensor bias_t = nullptr;
    if (has_bias) {
      bias_t = builder.tensor(bias_bf16 ? syn_type_bf16 : syn_type_float, {n_dim}, 3);
    }
    auto out = builder.tensor(syn_type_bf16, {n_dim, m_bucket}, has_bias ? 4 : 3);
    auto w_bf16 = builder.tensor(syn_type_bf16, {k_dim, n_dim}, -1);
    emit_mxfp4_dequant(builder, w_packed, w_scale, w_bf16);
    if (!has_bias) {
      builder.node(NodeSpec{"gemm", {x, w_bf16}, {out}, synGEMMParams{false, true}});
      return;
    }
    auto gemm_f32 = builder.tensor(syn_type_float, {n_dim, m_bucket}, -1);
    builder.node(NodeSpec{"gemm", {x, w_bf16}, {gemm_f32}, synGEMMParams{false, true}});
    if (bias_bf16) {
      auto wide_bias = builder.tensor(syn_type_float, {n_dim}, -1);
      ns_CastKernel::ParamsV3 cast_p{};
      cast_p.round_mode = CAST_ROUND_HALF_NE;
      builder.node(NodeSpec{"cast_bf16_to_f32", {bias_t}, {wide_bias}, cast_p});
      bias_t = wide_bias;
    }
    auto bias_b = emit_broadcast_to(builder, bias_t, syn_type_float, {n_dim}, {n_dim, m_bucket});
    auto sum_f32 = builder.tensor(syn_type_float, {n_dim, m_bucket}, -1);
    builder.node(NodeSpec{"add_fwd_f32", {gemm_f32, bias_b}, {sum_f32}, {}});
    ns_CastKernel::ParamsV3 cast_out{};
    cast_out.round_mode = CAST_ROUND_HALF_NE;
    builder.node(NodeSpec{"cast_f32_to_bf16", {sum_f32}, {out}, cast_out});
  });
}

ColdRecipe& router_topk_recipe(Context& ctx, uint64_t rows, uint64_t experts, bool is_bf16,
                               int32_t top_k, int32_t scoring_mode, int32_t renormalize,
                               int32_t has_bias, float routed_scale) {
  uint32_t rs_bits = 0;
  std::memcpy(&rs_bits, &routed_scale, sizeof(rs_bits));
  const std::string sig = "router_topk_v2:" + std::to_string(rows) + ":" + std::to_string(experts) +
                          ":" + std::to_string(is_bf16) + ":" + std::to_string(top_k) + ":" +
                          std::to_string(scoring_mode) + ":" + std::to_string(renormalize) + ":" +
                          std::to_string(has_bias) + ":" + std::to_string(rs_bits);
  return get_or_compile_cold_recipe_sig(ctx, "cold_moe_topk_", sig, 4,
                                        [&](SynapseGraphBuilder& builder) {
    auto logits = builder.tensor(is_bf16 ? syn_type_bf16 : syn_type_float, {experts, rows}, 0);
    auto bias = builder.tensor(syn_type_float, {has_bias ? experts : 1ULL}, 1);
    auto out_w = builder.tensor(syn_type_float, {static_cast<uint64_t>(top_k), rows}, 2);
    auto out_ids = builder.tensor(syn_type_int32, {static_cast<uint64_t>(top_k), rows}, 3);
    emit_moe_router_topk(builder, logits, bias, out_w, out_ids, is_bf16, top_k, scoring_mode,
                         renormalize, has_bias, routed_scale);
  });
}

ColdRecipe& fused_moe_recipe(Context& ctx, uint64_t t_bucket, uint64_t hidden, uint64_t inter,
                             uint64_t local_experts, uint64_t top_k, int64_t quant_mode,
                             int64_t act_mode, int32_t local_begin, int64_t ep_size,
                             float clamp_limit, bool has_col_exp) {
  uint32_t cl_bits = 0;
  std::memcpy(&cl_bits, &clamp_limit, sizeof(cl_bits));
  const uint64_t u_ep = static_cast<uint64_t>(std::max<int64_t>(1, ep_size));
  const bool use_mme_3d =
      (quant_mode == 2) && select_mxfp4_mme_3d(t_bucket, top_k, local_experts * u_ep, hidden, inter);
  const bool bind_lut = (quant_mode == 2);
  const bool bind_col_exp = (quant_mode == 2) && use_mme_3d && has_col_exp;
  const std::string sig = "fused_moe_vtile_v13:" + std::to_string(t_bucket) + ":" +
                          std::to_string(hidden) + ":" + std::to_string(inter) + ":" +
                          std::to_string(local_experts) + ":" + std::to_string(top_k) + ":" +
                          std::to_string(quant_mode) + ":" + std::to_string(act_mode) + ":" +
                          std::to_string(local_begin) + ":" + std::to_string(ep_size) + ":" +
                          std::to_string(cl_bits) + ":" + std::to_string(bind_lut ? 1 : 0) + ":" +
                          std::to_string(bind_col_exp ? 1 : 0);
  const size_t io_count = (quant_mode == 0) ? 6u : (8u + (bind_lut ? 1u : 0u) + (bind_col_exp ? 2u : 0u));
  return get_or_compile_cold_recipe_sig(ctx, "cold_fused_moe_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const uint64_t n13 = 2ULL * inter;
    const auto w_dt =
        (quant_mode == 0) ? syn_type_bf16 : ((quant_mode == 1) ? syn_type_fp8_143 : syn_type_uint8);
    const auto s_dt = (quant_mode == 2) ? syn_type_uint8 : syn_type_float;
    const uint64_t w13_k = (quant_mode == 2) ? (hidden / 2ULL) : hidden;
    const uint64_t w2_k = (quant_mode == 2) ? (inter / 2ULL) : inter;

    int slot = 0;
    auto x = builder.tensor(syn_type_bf16, {hidden, t_bucket}, slot++);
    auto w13 = builder.tensor(w_dt, {n13, w13_k, local_experts}, slot++);
    synTensor s13 = nullptr;
    if (quant_mode == 1) {
      s13 = builder.tensor(s_dt, {(n13 + 127ULL) / 128ULL, (hidden + 127ULL) / 128ULL, local_experts},
                           slot++);
    } else if (quant_mode == 2) {
      s13 = builder.tensor(s_dt, {n13, hidden / 32ULL, local_experts}, slot++);
    }
    auto w2 = builder.tensor(w_dt, {hidden, w2_k, local_experts}, slot++);
    synTensor s2 = nullptr;
    if (quant_mode == 1) {
      s2 = builder.tensor(s_dt, {(hidden + 127ULL) / 128ULL, (inter + 127ULL) / 128ULL, local_experts},
                          slot++);
    } else if (quant_mode == 2) {
      s2 = builder.tensor(s_dt, {hidden, inter / 32ULL, local_experts}, slot++);
    }
    auto topk_ids = builder.tensor(syn_type_int32, {top_k, t_bucket}, slot++);
    auto topk_w = builder.tensor(syn_type_float, {top_k, t_bucket}, slot++);
    auto out = builder.tensor(syn_type_bf16, {hidden, t_bucket}, slot++);
    synTensor mxfp4_lut = bind_lut ? builder.tensor(syn_type_bf16, {512}, slot++) : nullptr;
    synTensor ce13 = bind_col_exp
        ? builder.tensor(syn_type_uint8, {n13, local_experts}, slot++) : nullptr;
    synTensor ce2 = bind_col_exp
        ? builder.tensor(syn_type_uint8, {hidden, local_experts}, slot++) : nullptr;

    emit_fused_moe_subgraph(builder, x, w13, s13, w2, s2, topk_ids, topk_w, out,
                            t_bucket, hidden, inter, local_experts, top_k,
                            quant_mode, act_mode, local_begin, ep_size, nullptr, mxfp4_lut,
                            clamp_limit, ce13, ce2);
  });
}

}  // namespace

at::Tensor swiglu_oai(const at::Tensor& gate_up, double alpha, double limit, double up_bias) {
  TORCH_CHECK(gate_up.device().type() == c10::kPrivateUse1 &&
                  gate_up.scalar_type() == at::kBFloat16 && gate_up.dim() >= 2,
              "GaudiRT swiglu_oai: expected >=2D BF16 PrivateUse1 tensor");
  const int64_t last = gate_up.size(-1);
  TORCH_CHECK(last > 0 && (last % 2) == 0,
              "GaudiRT swiglu_oai: last dim must be positive and even, got ", last);
  TORCH_CHECK(std::isfinite(alpha) && std::isfinite(limit) && std::isfinite(up_bias),
              "GaudiRT swiglu_oai: alpha, limit, up_bias must be finite");
  std::vector<int64_t> out_sizes(gate_up.sizes().begin(), gate_up.sizes().end());
  const int64_t width = last / 2;
  out_sizes.back() = width;
  if (gate_up.numel() == 0) {
    return at::empty(out_sizes, gate_up.options());
  }
  auto ctx = current();
  auto stream = ctx->stream();
  auto in_c = ensure_contiguous_aligned(gate_up, *ctx);
  const uint64_t rows = static_cast<uint64_t>(in_c.numel()) / static_cast<uint64_t>(last);
  auto out_buf = at::empty({static_cast<int64_t>(rows), width}, in_c.options());
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &swiglu_oai_recipe(*ctx, rows, static_cast<uint64_t>(width),
                                static_cast<float>(alpha), static_cast<float>(limit),
                                static_cast<float>(up_bias));
  }
  launch_cold_recipe_addrs(*ctx, stream, *recipe,
                           {address_of(in_c, *ctx), address_of(out_buf, *ctx)}, "swiglu_oai");
  return out_buf.view(out_sizes);
}

at::Tensor rms_norm_gated(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& weight,
                          double epsilon, int64_t gate_mode, int64_t norm_before_gate) {
  TORCH_CHECK(x.device().type() == c10::kPrivateUse1 && gate.device() == x.device() &&
                  weight.device() == x.device(),
              "GaudiRT rms_norm_gated: tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16 &&
                  (weight.scalar_type() == at::kBFloat16 || weight.scalar_type() == at::kFloat),
              "GaudiRT rms_norm_gated: x/gate must be BF16 and weight BF16 or FP32");
  TORCH_CHECK(x.dim() >= 2 && x.sizes() == gate.sizes() && weight.dim() == 1 &&
                  weight.size(0) == x.size(-1),
              "GaudiRT rms_norm_gated: shape mismatch");
  TORCH_CHECK(x.size(-1) > 0 && x.size(-1) <= 8192,
              "GaudiRT rms_norm_gated: hidden dim must be in 1..8192");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0 && (gate_mode == 0 || gate_mode == 1) &&
                  (norm_before_gate == 0 || norm_before_gate == 1),
              "GaudiRT rms_norm_gated: invalid epsilon or mode");
  if (x.numel() == 0) {
    return at::empty_like(x);
  }
  auto ctx = current();
  auto stream = ctx->stream();
  auto x_c = ensure_contiguous_aligned(x, *ctx);
  auto g_c = ensure_contiguous_aligned(gate, *ctx);
  auto w_c = ensure_contiguous_aligned(weight, *ctx);

  const uint64_t d = static_cast<uint64_t>(x_c.size(-1));
  const uint64_t rows = static_cast<uint64_t>(x_c.numel()) / d;
  const uint64_t rows_bucket = std::max<uint64_t>(1, std::bit_ceil(rows));
  const uint64_t row_bytes = d * 2;
  std::vector<std::unique_ptr<TemporaryDevice>> temps;

  const uint64_t x_addr = (rows == rows_bucket)
      ? address_of(x_c, *ctx)
      : stage_to_bucket_device(x_c, rows * row_bytes, rows_bucket * row_bytes, *ctx, stream, temps);
  const uint64_t g_addr = (rows == rows_bucket)
      ? address_of(g_c, *ctx)
      : stage_to_bucket_device(g_c, rows * row_bytes, rows_bucket * row_bytes, *ctx, stream, temps);

  auto out_buf = at::empty({static_cast<int64_t>(rows_bucket), static_cast<int64_t>(d)}, x_c.options());
  const bool gamma_f32 = (w_c.scalar_type() == at::kFloat);
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &rms_norm_gated_recipe(*ctx, d, rows_bucket, gamma_f32,
                                    static_cast<float>(epsilon),
                                    static_cast<int32_t>(gate_mode),
                                    static_cast<int32_t>(norm_before_gate));
  }
  launch_cold_recipe_addrs(*ctx, stream, *recipe,
                           {x_addr, g_addr, address_of(w_c, *ctx), address_of(out_buf, *ctx)},
                           "rms_norm_gated");
  auto out_rows = (rows == rows_bucket) ? out_buf : out_buf.narrow(0, 0, static_cast<int64_t>(rows));
  return out_rows.view(x.sizes());
}

at::Tensor mxfp4_linear(const at::Tensor& input, const at::Tensor& weight,
                        const at::Tensor& weight_scale, const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(input.device().type() == c10::kPrivateUse1 && weight.device() == input.device() &&
                  weight_scale.device() == input.device(),
              "GaudiRT mxfp4_linear: inputs must be on the same PrivateUse1 device");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kByte &&
                  weight_scale.scalar_type() == at::kByte,
              "GaudiRT mxfp4_linear: expected BF16 input and uint8 weight/scale");
  TORCH_CHECK(input.dim() >= 2 && weight.dim() == 2 && weight_scale.dim() == 2,
              "GaudiRT mxfp4_linear: invalid tensor ranks");
  const int64_t k_dim = input.size(-1);
  const int64_t n_dim = weight.size(0);
  TORCH_CHECK(k_dim >= 32 && k_dim % 32 == 0 && n_dim > 0 &&
                  weight.size(1) == k_dim / 2 &&
                  weight_scale.size(0) == n_dim && weight_scale.size(1) == k_dim / 32,
              "GaudiRT mxfp4_linear: incompatible MXFP4 dimensions");
  if (bias.has_value()) {
    TORCH_CHECK(bias->device() == input.device() &&
                    (bias->scalar_type() == at::kBFloat16 || bias->scalar_type() == at::kFloat) &&
                    bias->dim() == 1 && bias->size(0) == n_dim,
                "GaudiRT mxfp4_linear: invalid bias tensor");
  }
  std::vector<int64_t> out_sizes(input.sizes().begin(), input.sizes().end());
  out_sizes.back() = n_dim;
  if (input.numel() == 0) {
    return at::empty(out_sizes, input.options());
  }

  auto ctx = current();
  auto stream = ctx->stream();
  auto in_c = ensure_contiguous_aligned(input, *ctx);
  auto w_c = ensure_contiguous_aligned(weight, *ctx);
  auto sc_c = ensure_contiguous_aligned(weight_scale, *ctx);
  std::optional<at::Tensor> b_c;
  if (bias.has_value()) {
    b_c = ensure_contiguous_aligned(*bias, *ctx);
  }

  const uint64_t rows = static_cast<uint64_t>(in_c.numel()) / static_cast<uint64_t>(k_dim);
  const uint64_t m_bucket = std::max<uint64_t>(1, std::bit_ceil(rows));
  const uint64_t row_bytes = static_cast<uint64_t>(k_dim) * 2;
  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  const uint64_t in_addr = (rows == m_bucket)
      ? address_of(in_c, *ctx)
      : stage_to_bucket_device(in_c, rows * row_bytes, m_bucket * row_bytes, *ctx, stream, temps);
  auto out_buf = at::empty({static_cast<int64_t>(m_bucket), n_dim}, in_c.options());

  const bool has_bias = b_c.has_value();
  const bool bias_bf16 = has_bias && (b_c->scalar_type() == at::kBFloat16);
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &mxfp4_linear_recipe(*ctx, m_bucket, static_cast<uint64_t>(k_dim),
                                  static_cast<uint64_t>(n_dim), has_bias, bias_bf16);
  }
  std::vector<uint64_t> addrs{in_addr, address_of(w_c, *ctx), address_of(sc_c, *ctx)};
  if (has_bias) addrs.push_back(address_of(*b_c, *ctx));
  addrs.push_back(address_of(out_buf, *ctx));
  launch_cold_recipe_addrs(*ctx, stream, *recipe, addrs, "mxfp4_linear");
  auto narrowed = (rows == m_bucket) ? out_buf : out_buf.narrow(0, 0, static_cast<int64_t>(rows));
  return narrowed.view(out_sizes);
}

std::tuple<at::Tensor, at::Tensor> moe_router_topk_validated(
    const at::Tensor& logits, const std::optional<at::Tensor>& correction_bias,
    int64_t top_k, int64_t scoring_mode, bool renormalize, double routed_scale) {
  TORCH_CHECK(logits.device().type() == c10::kPrivateUse1 && logits.dim() == 2 &&
                  (logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat),
              "GaudiRT moe_router_topk: expected 2D BF16 or FP32 PrivateUse1 logits");
  const int64_t tokens = logits.size(0);
  const int64_t experts = logits.size(1);
  TORCH_CHECK(experts >= 1 && experts <= 2048 && top_k >= 1 &&
                  top_k <= std::min<int64_t>(64, experts) &&
                  (scoring_mode >= 0 && scoring_mode <= 2) && std::isfinite(routed_scale),
              "GaudiRT moe_router_topk: invalid router configuration");
  if (correction_bias.has_value()) {
    TORCH_CHECK(correction_bias->device() == logits.device() &&
                    (correction_bias->scalar_type() == at::kFloat ||
                     correction_bias->scalar_type() == at::kBFloat16) &&
                    correction_bias->dim() == 1 && correction_bias->size(0) == experts,
                "GaudiRT moe_router_topk: correction_bias must be 1D FP32/BF16 [E]");
  }
  auto w_opts = logits.options().dtype(at::kFloat);
  auto id_opts = logits.options().dtype(at::kInt);
  if (tokens == 0) {
    return {at::empty({0, top_k}, w_opts), at::empty({0, top_k}, id_opts)};
  }

  auto ctx = current();
  auto stream = ctx->stream();
  auto logits_c = ensure_contiguous_aligned(logits, *ctx);
  const uint64_t u_tokens = static_cast<uint64_t>(tokens);
  const uint64_t t_bucket = (u_tokens <= 4096ULL)
      ? std::max<uint64_t>(1ULL, std::bit_ceil(u_tokens))
      : ((u_tokens + 511ULL) & ~511ULL);
  const uint64_t row_bytes = static_cast<uint64_t>(experts) * logits_c.element_size();
  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  const uint64_t logits_addr = (static_cast<uint64_t>(tokens) == t_bucket)
      ? address_of(logits_c, *ctx)
      : stage_to_bucket_device(logits_c, static_cast<uint64_t>(tokens) * row_bytes,
                               t_bucket * row_bytes, *ctx, stream, temps);

  std::optional<at::Tensor> b_c;
  uint64_t bias_addr = 0;
  if (correction_bias.has_value()) {
    b_c = ensure_f32_aligned(*correction_bias, *ctx);
    bias_addr = address_of(*b_c, *ctx);
  } else {
    auto dummy = std::make_unique<TemporaryDevice>(*ctx, BlockCachingAllocator::kAlignment);
    ctx->allocator.record_stream(dummy->address, stream);
    bias_addr = dummy->address;
    temps.push_back(std::move(dummy));
  }
  auto topk_w_buf = at::empty({static_cast<int64_t>(t_bucket), top_k}, w_opts);
  auto topk_id_buf = at::empty({static_cast<int64_t>(t_bucket), top_k}, id_opts);
  const bool is_bf16 = (logits_c.scalar_type() == at::kBFloat16);
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &router_topk_recipe(*ctx, t_bucket, static_cast<uint64_t>(experts), is_bf16,
                                 static_cast<int32_t>(top_k), static_cast<int32_t>(scoring_mode),
                                 renormalize ? 1 : 0, correction_bias.has_value() ? 1 : 0,
                                 static_cast<float>(routed_scale));
  }
  launch_cold_recipe_addrs(
      *ctx, stream, *recipe,
      {logits_addr, bias_addr, address_of(topk_w_buf, *ctx), address_of(topk_id_buf, *ctx)},
      "moe_router_topk");
  if (static_cast<uint64_t>(tokens) == t_bucket) {
    return {topk_w_buf, topk_id_buf};
  }
  return {topk_w_buf.narrow(0, 0, tokens), topk_id_buf.narrow(0, 0, tokens)};
}

at::Tensor fused_moe_validated(const at::Tensor& hidden_states,
                               const at::Tensor& w13_weight,
                               const at::Tensor& w2_weight,
                               const at::Tensor& topk_weights,
                               const at::Tensor& topk_ids,
                               const std::optional<at::Tensor>& w13_scale,
                               const std::optional<at::Tensor>& w2_scale,
                               int64_t quant_mode,
                               int64_t activation_mode,
                               int64_t ep_rank,
                               int64_t ep_size,
                               double clamp_limit,
                               const std::optional<at::Tensor>& w13_col_exp,
                               const std::optional<at::Tensor>& w2_col_exp) {
  TORCH_CHECK(std::isfinite(clamp_limit) && clamp_limit >= 0.0,
              "GaudiRT fused_moe: clamp_limit must be finite and non-negative");
  TORCH_CHECK(hidden_states.device().type() == c10::kPrivateUse1 &&
                  w13_weight.device() == hidden_states.device() &&
                  w2_weight.device() == hidden_states.device() &&
                  topk_weights.device() == hidden_states.device() &&
                  topk_ids.device() == hidden_states.device(),
              "GaudiRT fused_moe: tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(hidden_states.scalar_type() == at::kBFloat16 && hidden_states.dim() == 2 &&
                  w13_weight.dim() == 3 && w2_weight.dim() == 3 &&
                  topk_weights.dim() == 2 && topk_ids.dim() == 2,
              "GaudiRT fused_moe: invalid tensor ranks or input dtype");
  TORCH_CHECK(quant_mode >= 0 && quant_mode <= 2 && activation_mode >= 0 && activation_mode <= 4,
              "GaudiRT fused_moe: invalid quant_mode or activation_mode");
  TORCH_CHECK(ep_size >= 1 && ep_rank >= 0 && ep_rank < ep_size,
              "GaudiRT fused_moe: invalid EP rank/size");

  const int64_t tokens = hidden_states.size(0);
  const int64_t hidden = hidden_states.size(1);
  const int64_t local_experts = w13_weight.size(0);
  const int64_t n13 = w13_weight.size(2);
  const int64_t top_k = topk_ids.size(1);
  TORCH_CHECK(tokens == topk_weights.size(0) && tokens == topk_ids.size(0) &&
                  top_k == topk_weights.size(1) && top_k >= 1 && top_k <= 64 &&
                  local_experts >= 1 && n13 > 0 && n13 % 2 == 0 &&
                  w2_weight.size(0) == local_experts && w2_weight.size(2) == hidden,
              "GaudiRT fused_moe: inconsistent canonical [E, K, N] MoE tensor dimensions");
  const int64_t inter = n13 / 2;

  if (quant_mode == 0) {
    TORCH_CHECK(w13_weight.scalar_type() == at::kBFloat16 &&
                    w2_weight.scalar_type() == at::kBFloat16 &&
                    w13_weight.size(1) == hidden && w2_weight.size(1) == inter,
                "GaudiRT fused_moe BF16: expected canonical [E, K, N] BF16 weights");
  } else if (quant_mode == 1) {
    const std::vector<int64_t> exp_s13{local_experts, (hidden + 127) / 128, (n13 + 127) / 128};
    const std::vector<int64_t> exp_s2{local_experts, (inter + 127) / 128, (hidden + 127) / 128};
    TORCH_CHECK(w13_weight.scalar_type() == at::kFloat8_e4m3fn &&
                    w2_weight.scalar_type() == at::kFloat8_e4m3fn &&
                    w13_weight.size(1) == hidden && w2_weight.size(1) == inter &&
                    w13_scale.has_value() && w2_scale.has_value() &&
                    w13_scale->scalar_type() == at::kFloat &&
                    w2_scale->scalar_type() == at::kFloat &&
                    w13_scale->device() == hidden_states.device() &&
                    w2_scale->device() == hidden_states.device() &&
                    w13_scale->sizes() == exp_s13 && w2_scale->sizes() == exp_s2,
                "GaudiRT fused_moe FP8: expected canonical [E, K, N] FP8 weights and block scales");
  } else {
    const std::vector<int64_t> exp_s13{local_experts, hidden / 32, n13};
    const std::vector<int64_t> exp_s2{local_experts, inter / 32, hidden};
    TORCH_CHECK(hidden >= 32 && hidden % 32 == 0 && inter >= 32 && inter % 32 == 0 &&
                    w13_weight.scalar_type() == at::kByte && w2_weight.scalar_type() == at::kByte &&
                    w13_weight.size(1) == hidden / 2 && w2_weight.size(1) == inter / 2 &&
                    w13_scale.has_value() && w2_scale.has_value() &&
                    w13_scale->scalar_type() == at::kByte && w2_scale->scalar_type() == at::kByte &&
                    w13_scale->device() == hidden_states.device() &&
                    w2_scale->device() == hidden_states.device() &&
                    w13_scale->sizes() == exp_s13 && w2_scale->sizes() == exp_s2,
                "GaudiRT fused_moe MXFP4: expected canonical [E, K/2, N] weights and [E, K/32, N] scales");
  }
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong,
              "GaudiRT fused_moe: topk_ids must be int32 or int64");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat || topk_weights.scalar_type() == at::kBFloat16,
              "GaudiRT fused_moe: topk_weights must be fp32 or bf16");

  if (tokens == 0) {
    return at::empty_like(hidden_states);
  }

  auto ctx = current();
  auto stream = ctx->stream();
  auto x_c = ensure_contiguous_aligned(hidden_states, *ctx);
  auto tw_f32 = ensure_f32_aligned(topk_weights, *ctx);
  auto w13_c = ensure_contiguous_aligned(w13_weight, *ctx);
  auto w2_c = ensure_contiguous_aligned(w2_weight, *ctx);
  std::optional<at::Tensor> s13_c, s2_c;
  if (quant_mode != 0) {
    s13_c = ensure_contiguous_aligned(*w13_scale, *ctx);
    s2_c = ensure_contiguous_aligned(*w2_scale, *ctx);
  }

  const uint64_t u_hidden = static_cast<uint64_t>(hidden);
  const uint64_t u_inter = static_cast<uint64_t>(inter);
  const uint64_t u_local_e = static_cast<uint64_t>(local_experts);
  const uint64_t u_tok = static_cast<uint64_t>(tokens);
  const uint64_t u_topk = static_cast<uint64_t>(top_k);
  const uint64_t t_bucket = (u_tok <= 4096ULL)
      ? std::max<uint64_t>(1ULL, std::bit_ceil(u_tok))
      : ((u_tok + 511ULL) & ~511ULL);
  const int32_t local_begin = static_cast<int32_t>(ep_rank * local_experts);

  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  std::vector<at::Tensor> held;
  auto ids_i32 = stage_i32_padded(topk_ids, t_bucket * u_topk, -1, *ctx, stream, held);
  const uint64_t ids_addr = address_of(ids_i32, *ctx);
  const uint64_t tw_addr = (u_tok == t_bucket)
      ? address_of(tw_f32, *ctx)
      : stage_to_bucket_device(tw_f32, u_tok * u_topk * sizeof(float),
                               t_bucket * u_topk * sizeof(float), *ctx, stream, temps);
  const uint64_t x_addr = (u_tok == t_bucket)
      ? address_of(x_c, *ctx)
      : stage_to_bucket_device(x_c, u_tok * u_hidden * 2ULL,
                               t_bucket * u_hidden * 2ULL, *ctx, stream, temps);

  const bool has_col_exp = (quant_mode == 2 && w13_col_exp.has_value() && w2_col_exp.has_value());
  TORCH_CHECK(w13_col_exp.has_value() == w2_col_exp.has_value(),
              "GaudiRT fused_moe: w13_col_exp and w2_col_exp must both be set or both None");
  if (has_col_exp) {
    const std::vector<int64_t> exp_ce13{local_experts, n13};
    const std::vector<int64_t> exp_ce2{local_experts, hidden};
    TORCH_CHECK(w13_col_exp->scalar_type() == at::kByte && w2_col_exp->scalar_type() == at::kByte &&
                    w13_col_exp->device() == hidden_states.device() &&
                    w2_col_exp->device() == hidden_states.device() &&
                    w13_col_exp->sizes() == exp_ce13 && w2_col_exp->sizes() == exp_ce2,
                "GaudiRT fused_moe: invalid static column exponents");
  }
  std::optional<at::Tensor> ce13_c, ce2_c;
  if (has_col_exp) {
    ce13_c = ensure_contiguous_aligned(*w13_col_exp, *ctx);
    ce2_c = ensure_contiguous_aligned(*w2_col_exp, *ctx);
  }
  auto out_buf = at::empty({static_cast<int64_t>(t_bucket), hidden}, hidden_states.options());
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &fused_moe_recipe(*ctx, t_bucket, u_hidden, u_inter, u_local_e, u_topk,
                               quant_mode, activation_mode, local_begin, ep_size,
                               static_cast<float>(clamp_limit), has_col_exp);
  }

  if (quant_mode == 0) {
    launch_cold_recipe_addrs(
        *ctx, stream, *recipe,
        {x_addr, address_of(w13_c, *ctx), address_of(w2_c, *ctx),
         ids_addr, tw_addr, address_of(out_buf, *ctx)},
        "fused_moe");
  } else if (quant_mode == 1) {
    launch_cold_recipe_addrs(
        *ctx, stream, *recipe,
        {x_addr, address_of(w13_c, *ctx), address_of(*s13_c, *ctx),
         address_of(w2_c, *ctx), address_of(*s2_c, *ctx),
         ids_addr, tw_addr, address_of(out_buf, *ctx)},
        "fused_moe");
  } else {
    const uint64_t u_ep = static_cast<uint64_t>(std::max<int64_t>(1, ep_size));
    const bool use_mme_3d =
        select_mxfp4_mme_3d(t_bucket, u_topk, u_local_e * u_ep, u_hidden, u_inter);
    std::vector<uint64_t> addrs{
        x_addr, address_of(w13_c, *ctx), address_of(*s13_c, *ctx),
        address_of(w2_c, *ctx), address_of(*s2_c, *ctx),
        ids_addr, tw_addr, address_of(out_buf, *ctx), ctx->mxfp4_lut_address(),
    };
    if (use_mme_3d && has_col_exp) {
      addrs.push_back(address_of(*ce13_c, *ctx));
      addrs.push_back(address_of(*ce2_c, *ctx));
    }
    launch_cold_recipe_addrs(*ctx, stream, *recipe, addrs, "fused_moe");
  }
  return (u_tok == t_bucket) ? out_buf : out_buf.narrow(0, 0, tokens);
}

}  // namespace gaudirt::generic
