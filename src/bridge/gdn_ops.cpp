// SPDX-License-Identifier: Apache-2.0
#include "gdn_ops.hpp"

#include "bridge_internal.hpp"
#include "cold_recipe.hpp"
#include "eager_copy.hpp"
#include "eager_index.hpp"
#include "fx_op_lowering.hpp"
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
#include <string>
#include <vector>

namespace gaudirt::generic {
using namespace runtime;

namespace {

struct CausalConv1dUpdateParams {
  int32_t has_bias;
  int32_t apply_silu;
  int32_t pad_slot_id;
};

struct CausalConv1dFnParams {
  int32_t batch_size;
  int32_t has_bias;
  int32_t apply_silu;
  int32_t pad_slot_id;
};

uint64_t require_rmw_state_pool(const at::Tensor& state, const Context& ctx, const char* op_name) {
  TORCH_CHECK(state.is_contiguous(), "GaudiRT ", op_name, ": state pool must be contiguous");
  const auto addr = address_of(state, ctx);
  TORCH_CHECK(addr % BlockCachingAllocator::kAlignment == 0,
              "GaudiRT ", op_name, ": state pool must be 256-byte aligned");
  return addr;
}

const ColdRecipe& conv1d_update_recipe(Context& ctx, uint64_t b_bucket, uint64_t d, uint64_t w,
                                       uint64_t state_len, uint64_t num_slots, bool has_bias,
                                       bool apply_silu, int32_t pad_slot_id) {
  const std::string sig = "conv1d_upd_v1:" + std::to_string(b_bucket) + ":" + std::to_string(d) +
                          ":" + std::to_string(w) + ":" + std::to_string(state_len) + ":" +
                          std::to_string(num_slots) + ":" + std::to_string(has_bias) + ":" +
                          std::to_string(apply_silu) + ":" + std::to_string(pad_slot_id);
  std::lock_guard lock(ctx.cold_mutex);
  return get_or_compile_cold_recipe_sig(ctx, "cold_conv1d_upd_", sig, 7, [&](SynapseGraphBuilder& builder) {
    auto x = builder.tensor(syn_type_bf16, {d, b_bucket}, 0);
    auto wt = builder.tensor(syn_type_float, {d, w}, 1);
    auto bias = builder.tensor(syn_type_float, {has_bias ? d : 1ULL}, 2);
    auto idx = builder.tensor(syn_type_int32, {b_bucket}, 3);
    auto s_in = builder.tensor(syn_type_bf16, {state_len, d, num_slots}, 4);
    auto s_out = builder.tensor(syn_type_bf16, {state_len, d, num_slots}, 5, 4);
    auto out = builder.tensor(syn_type_bf16, {d, b_bucket}, 6);
    CausalConv1dUpdateParams params{has_bias ? 1 : 0, apply_silu ? 1 : 0, pad_slot_id};
    builder.node(NodeSpec{"gk_causal_conv1d_update_bf16_v1",
                          {x, wt, bias, idx, s_in},
                          {s_out, out},
                          pack_node_params(params)});
  });
}

const ColdRecipe& conv1d_fn_recipe(Context& ctx, uint64_t t_bucket, uint64_t b_alloc, int32_t batch_size,
                                   uint64_t d, uint64_t w, uint64_t state_len, uint64_t num_slots,
                                   bool has_bias, bool apply_silu, int32_t pad_slot_id) {
  const std::string sig = "conv1d_fn_v6:" + std::to_string(t_bucket) + ":" +
                          std::to_string(b_alloc) + ":" + std::to_string(batch_size) + ":" +
                          std::to_string(d) + ":" + std::to_string(w) + ":" +
                          std::to_string(state_len) + ":" + std::to_string(num_slots) + ":" +
                          std::to_string(has_bias) + ":" + std::to_string(apply_silu) + ":" +
                          std::to_string(pad_slot_id);
  std::lock_guard lock(ctx.cold_mutex);
  return get_or_compile_cold_recipe_sig(ctx, "cold_conv1d_fn_", sig, 9, [&](SynapseGraphBuilder& builder) {
    auto x = builder.tensor(syn_type_bf16, {d, t_bucket}, 0);
    auto wt = builder.tensor(syn_type_float, {d, w}, 1);
    auto bias = builder.tensor(syn_type_float, {has_bias ? d : 1ULL}, 2);
    auto qsl = builder.tensor(syn_type_int32, {b_alloc + 1}, 3);
    auto c_idx = builder.tensor(syn_type_int32, {b_alloc}, 4);
    auto has_init = builder.tensor(syn_type_int32, {b_alloc}, 5);
    auto s_in = builder.tensor(syn_type_bf16, {state_len, d, num_slots}, 6);
    auto s_out = builder.tensor(syn_type_bf16, {state_len, d, num_slots}, 7, 6);
    auto out = builder.tensor(syn_type_bf16, {d, t_bucket}, 8);
    CausalConv1dFnParams params{batch_size, has_bias ? 1 : 0, apply_silu ? 1 : 0, pad_slot_id};
    builder.node(NodeSpec{"gk_causal_conv1d_fn_bf16_v1",
                          {x, wt, bias, qsl, c_idx, has_init, s_in},
                          {s_out, out},
                          pack_node_params(params)});
  });
}

const ColdRecipe& gdn_recurrent_recipe(Context& ctx, uint64_t t_bucket, uint64_t b_alloc,
                                       int32_t batch_size, uint64_t h, uint64_t hv, uint64_t k,
                                       uint64_t v, uint64_t num_slots, bool state_bf16,
                                       bool a_bf16, bool b_bf16, bool fuse_gating, float q_scale,
                                       bool is_kda, float gate_lower_bound) {
  uint32_t qs_bits = 0, lb_bits = 0;
  std::memcpy(&qs_bits, &q_scale, sizeof(qs_bits));
  std::memcpy(&lb_bits, &gate_lower_bound, sizeof(lb_bits));
  const std::string sig = "gdn_rec_wy_v6:" + std::to_string(t_bucket) + ":" + std::to_string(b_alloc) +
                          ":" + std::to_string(batch_size) + ":" + std::to_string(h) + ":" +
                          std::to_string(hv) + ":" + std::to_string(k) + ":" + std::to_string(v) +
                          ":" + std::to_string(num_slots) + ":" + std::to_string(state_bf16) +
                          ":" + std::to_string(a_bf16) + ":" + std::to_string(b_bf16) +
                          ":" + std::to_string(fuse_gating) + ":" + std::to_string(qs_bits) +
                          ":" + std::to_string(is_kda) + ":" + std::to_string(lb_bits);
  const synDataType s_type = state_bf16 ? syn_type_bf16 : syn_type_float;
  const uint64_t g_len = fuse_gating ? hv : 1ULL;
  std::lock_guard lock(ctx.cold_mutex);
  return get_or_compile_cold_recipe_sig(ctx, "cold_gdn_rec_", sig, 13, [&](SynapseGraphBuilder& builder) {
    auto q = builder.tensor(syn_type_bf16, {k, h, t_bucket}, 0);
    auto kk = builder.tensor(syn_type_bf16, {k, h, t_bucket}, 1);
    auto vv = builder.tensor(syn_type_bf16, {v, hv, t_bucket}, 2);
    auto a_g = builder.tensor(a_bf16 ? syn_type_bf16 : syn_type_float,
                              is_kda ? std::vector<uint64_t>{k, hv, t_bucket}
                                     : std::vector<uint64_t>{hv, t_bucket},
                              3);
    auto b_beta = builder.tensor(b_bf16 ? syn_type_bf16 : syn_type_float, {hv, t_bucket}, 4);
    auto a_log = builder.tensor(syn_type_float, {g_len}, 5);
    auto dt_b = builder.tensor(syn_type_float,
                               (is_kda && fuse_gating) ? std::vector<uint64_t>{k, hv}
                                                       : std::vector<uint64_t>{g_len},
                               6);
    auto qsl = builder.tensor(syn_type_int32, {b_alloc + 1}, 7);
    auto c_idx = builder.tensor(syn_type_int32, {b_alloc}, 8);
    auto has_init = builder.tensor(syn_type_int32, {b_alloc}, 9);
    auto ssm_in = builder.tensor(s_type, {k, v, hv, num_slots}, 10);
    auto ssm_out = builder.tensor(s_type, {k, v, hv, num_slots}, 11, 10);
    auto out = builder.tensor(syn_type_bf16, {v, hv, t_bucket}, 12);
    emit_gdn_recurrence_subgraph(builder, q, kk, vv, a_g, a_bf16, b_beta, b_bf16, a_log, dt_b,
                                 qsl, c_idx, has_init, ssm_in, ssm_out, out, t_bucket, b_alloc,
                                 batch_size, hv, k, v, num_slots, -1, false, state_bf16,
                                 fuse_gating, q_scale, false, is_kda, gate_lower_bound);
  });
}

const ColdRecipe& gdn_attn_recipe(Context& ctx, uint64_t t_bucket, uint64_t b_alloc,
                                  int32_t batch_size, uint64_t d_total, uint64_t w,
                                  uint64_t state_len, uint64_t conv_slots, uint64_t ssm_slots,
                                  uint64_t h, uint64_t hv, uint64_t k, uint64_t v,
                                  bool has_bias, bool apply_silu, int32_t pad_slot_id,
                                  bool is_decode, bool state_bf16, bool a_bf16, bool b_bf16,
                                  bool fuse_gating, float q_scale,
                                  bool is_kda, float gate_lower_bound) {
  uint32_t qs_bits = 0, lb_bits = 0;
  std::memcpy(&qs_bits, &q_scale, sizeof(qs_bits));
  std::memcpy(&lb_bits, &gate_lower_bound, sizeof(lb_bits));
  const std::string sig = "gdn_attn_wy_v5:" + std::to_string(t_bucket) + ":" + std::to_string(b_alloc) +
                          ":" + std::to_string(batch_size) + ":" + std::to_string(d_total) +
                          ":" + std::to_string(w) + ":" + std::to_string(state_len) +
                          ":" + std::to_string(conv_slots) + ":" + std::to_string(ssm_slots) +
                          ":" + std::to_string(h) + ":" + std::to_string(hv) +
                          ":" + std::to_string(k) + ":" + std::to_string(v) +
                          ":" + std::to_string(has_bias) + ":" + std::to_string(apply_silu) +
                          ":" + std::to_string(pad_slot_id) + ":" + std::to_string(is_decode) +
                          ":" + std::to_string(state_bf16) + ":" + std::to_string(a_bf16) +
                          ":" + std::to_string(b_bf16) + ":" + std::to_string(fuse_gating) +
                          ":" + std::to_string(qs_bits) + ":" + std::to_string(is_kda) +
                          ":" + std::to_string(lb_bits);
  const synDataType s_type = state_bf16 ? syn_type_bf16 : syn_type_float;
  const uint64_t g_len = fuse_gating ? hv : 1ULL;
  std::lock_guard lock(ctx.cold_mutex);
  return get_or_compile_cold_recipe_sig(ctx, "cold_gdn_attn_", sig, 15, [&](SynapseGraphBuilder& builder) {
    auto x = builder.tensor(syn_type_bf16, {d_total, t_bucket}, 0);
    auto wt = builder.tensor(syn_type_float, {d_total, w}, 1);
    auto bias = builder.tensor(syn_type_float, {has_bias ? d_total : 1ULL}, 2);
    auto conv_in = builder.tensor(syn_type_bf16, {state_len, d_total, conv_slots}, 3);
    auto conv_out_st = builder.tensor(syn_type_bf16, {state_len, d_total, conv_slots}, 4, 3);
    auto a_g = builder.tensor(a_bf16 ? syn_type_bf16 : syn_type_float,
                              is_kda ? std::vector<uint64_t>{k, hv, t_bucket}
                                     : std::vector<uint64_t>{hv, t_bucket},
                              5);
    auto b_beta = builder.tensor(b_bf16 ? syn_type_bf16 : syn_type_float, {hv, t_bucket}, 6);
    auto a_log = builder.tensor(syn_type_float, {g_len}, 7);
    auto dt_b = builder.tensor(syn_type_float,
                               (is_kda && fuse_gating) ? std::vector<uint64_t>{k, hv}
                                                       : std::vector<uint64_t>{g_len},
                               8);
    auto qsl = builder.tensor(syn_type_int32, {b_alloc + 1}, 9);
    auto c_idx = builder.tensor(syn_type_int32, {b_alloc}, 10);
    auto has_init = builder.tensor(syn_type_int32, {b_alloc}, 11);
    auto ssm_in = builder.tensor(s_type, {k, v, hv, ssm_slots}, 12);
    auto ssm_out = builder.tensor(s_type, {k, v, hv, ssm_slots}, 13, 12);
    auto out = builder.tensor(syn_type_bf16, {v, hv, t_bucket}, 14);

    emit_gdn_attn_subgraph(builder, x, wt, false, bias, has_bias, false, conv_in, conv_out_st,
                           a_g, a_bf16, b_beta, b_bf16, a_log, false, dt_b, false,
                           qsl, c_idx, has_init, ssm_in, ssm_out, out,
                           t_bucket, b_alloc, batch_size, d_total, w, ssm_slots,
                           h, hv, k, v, apply_silu, pad_slot_id, is_decode,
                           state_bf16, fuse_gating, q_scale, nullptr, false,
                           is_kda, gate_lower_bound);
  });
}

}  // namespace

at::Tensor causal_conv1d_update_validated(const at::Tensor& x,
                                         const at::Tensor& conv_state,
                                         const at::Tensor& weight_t,
                                         const std::optional<at::Tensor>& bias,
                                         const at::Tensor& state_indices,
                                         bool apply_silu,
                                         int64_t pad_slot_id) {
  TORCH_CHECK(x.device().type() == c10::kPrivateUse1 && conv_state.device() == x.device() &&
                  weight_t.device() == x.device() && state_indices.device() == x.device(),
              "GaudiRT causal_conv1d_update: tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) > 0,
              "GaudiRT causal_conv1d_update: x must be 2D BF16 [B, D]");
  const int64_t b = x.size(0);
  const int64_t d = x.size(1);
  TORCH_CHECK(weight_t.dim() == 2 && weight_t.size(0) >= 1 && weight_t.size(0) <= 10 &&
                  weight_t.size(1) == d &&
                  (weight_t.scalar_type() == at::kFloat || weight_t.scalar_type() == at::kBFloat16),
              "GaudiRT causal_conv1d_update: weight_t must be 2D FP32/BF16 [W<=9, D]");
  const int64_t w = weight_t.size(0);
  TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16 && conv_state.dim() == 3 &&
                  conv_state.size(0) >= 1 && conv_state.size(1) == d &&
                  conv_state.size(2) >= w - 1,
              "GaudiRT causal_conv1d_update: conv_state must be BF16 [num_slots, D, S>=W-1]");
  TORCH_CHECK(state_indices.dim() == 1 && state_indices.size(0) == b &&
                  (state_indices.scalar_type() == at::kInt || state_indices.scalar_type() == at::kLong),
              "GaudiRT causal_conv1d_update: state_indices must be 1D int32/int64 [B]");
  if (bias.has_value()) {
    TORCH_CHECK(bias->device() == x.device() && bias->dim() == 1 && bias->size(0) == d &&
                    (bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kBFloat16),
                "GaudiRT causal_conv1d_update: bias must be 1D FP32/BF16 [D]");
  }
  if (b == 0) {
    return at::empty({0, d}, x.options());
  }

  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t state_addr = require_rmw_state_pool(conv_state, *ctx, "causal_conv1d_update");

  auto x_c = ensure_contiguous_aligned(x, *ctx);
  auto wt_f32 = ensure_f32_aligned(weight_t, *ctx);
  std::optional<at::Tensor> bias_f32;
  if (bias.has_value()) {
    bias_f32 = ensure_f32_aligned(*bias, *ctx);
  }

  const uint64_t u_b = static_cast<uint64_t>(b);
  const uint64_t u_d = static_cast<uint64_t>(d);
  const uint64_t b_bucket = std::max<uint64_t>(1, std::bit_ceil(u_b));
  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  std::vector<at::Tensor> held;

  const uint64_t x_addr = (u_b == b_bucket)
      ? address_of(x_c, *ctx)
      : stage_to_bucket_device(x_c, u_b * u_d * 2, b_bucket * u_d * 2, *ctx, stream, temps);

  const uint64_t bias_addr = bias_f32.has_value() ? address_of(*bias_f32, *ctx) : ctx->zero_int32_address();
  auto idx_i32 = stage_i32_padded(state_indices, b_bucket, -1, *ctx, stream, held);
  auto out_buf = at::empty({static_cast<int64_t>(b_bucket), d}, x_c.options());

  const auto& recipe = conv1d_update_recipe(
      *ctx, b_bucket, u_d, static_cast<uint64_t>(w),
      static_cast<uint64_t>(conv_state.size(2)),
      static_cast<uint64_t>(conv_state.size(0)),
      bias_f32.has_value(), apply_silu, static_cast<int32_t>(pad_slot_id));
  launch_cold_recipe_addrs(
      *ctx, stream, recipe,
      {x_addr, address_of(wt_f32, *ctx), bias_addr, address_of(idx_i32, *ctx),
       state_addr, state_addr, address_of(out_buf, *ctx)},
      "causal_conv1d_update");
  return (u_b == b_bucket) ? out_buf : out_buf.narrow(0, 0, b);
}

at::Tensor causal_conv1d_fn_validated(const at::Tensor& x,
                                     const at::Tensor& conv_state,
                                     const at::Tensor& weight_t,
                                     const std::optional<at::Tensor>& bias,
                                     const at::Tensor& query_start_loc,
                                     const at::Tensor& cache_indices,
                                     const at::Tensor& has_initial_state,
                                     bool apply_silu,
                                     int64_t pad_slot_id) {
  TORCH_CHECK(x.device().type() == c10::kPrivateUse1 && conv_state.device() == x.device() &&
                  weight_t.device() == x.device() && query_start_loc.device() == x.device() &&
                  cache_indices.device() == x.device() && has_initial_state.device() == x.device(),
              "GaudiRT causal_conv1d_fn: tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) > 0,
              "GaudiRT causal_conv1d_fn: x must be 2D BF16 [T, D]");
  const int64_t t = x.size(0);
  const int64_t d = x.size(1);
  TORCH_CHECK(weight_t.dim() == 2 && weight_t.size(0) >= 1 && weight_t.size(0) <= 10 &&
                  weight_t.size(1) == d &&
                  (weight_t.scalar_type() == at::kFloat || weight_t.scalar_type() == at::kBFloat16),
              "GaudiRT causal_conv1d_fn: weight_t must be 2D FP32/BF16 [W<=9, D]");
  const int64_t w = weight_t.size(0);
  TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16 && conv_state.dim() == 3 &&
                  conv_state.size(0) >= 1 && conv_state.size(1) == d &&
                  conv_state.size(2) >= w - 1,
              "GaudiRT causal_conv1d_fn: conv_state must be BF16 [num_slots, D, S>=W-1]");
  TORCH_CHECK(cache_indices.dim() == 1 && cache_indices.size(0) >= 1 &&
                  cache_indices.size(0) <= INT32_MAX,
              "GaudiRT causal_conv1d_fn: cache_indices must be non-empty 1D [B]");
  const int64_t batch_size = cache_indices.size(0);
  TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) == batch_size + 1 &&
                  has_initial_state.dim() == 1 && has_initial_state.size(0) == batch_size,
              "GaudiRT causal_conv1d_fn: metadata shape mismatch");
  if (bias.has_value()) {
    TORCH_CHECK(bias->device() == x.device() && bias->dim() == 1 && bias->size(0) == d &&
                    (bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kBFloat16),
                "GaudiRT causal_conv1d_fn: bias must be 1D FP32/BF16 [D]");
  }
  if (t == 0) {
    return at::empty({0, d}, x.options());
  }

  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t state_addr = require_rmw_state_pool(conv_state, *ctx, "causal_conv1d_fn");

  auto x_c = ensure_contiguous_aligned(x, *ctx);
  auto wt_f32 = ensure_f32_aligned(weight_t, *ctx);
  std::optional<at::Tensor> bias_f32;
  if (bias.has_value()) {
    bias_f32 = ensure_f32_aligned(*bias, *ctx);
  }

  const uint64_t u_t = static_cast<uint64_t>(t);
  const uint64_t u_d = static_cast<uint64_t>(d);
  const uint64_t t_bucket = std::max<uint64_t>(1, std::bit_ceil(u_t));
  const uint64_t b_alloc = std::max<uint64_t>(1, std::bit_ceil(static_cast<uint64_t>(batch_size)));
  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  std::vector<at::Tensor> held;

  const uint64_t x_addr = (u_t == t_bucket)
      ? address_of(x_c, *ctx)
      : stage_to_bucket_device(x_c, u_t * u_d * 2, t_bucket * u_d * 2, *ctx, stream, temps);

  const uint64_t bias_addr = bias_f32.has_value() ? address_of(*bias_f32, *ctx) : ctx->zero_int32_address();
  auto qsl_i32 = stage_i32_padded(query_start_loc, b_alloc + 1, 0, *ctx, stream, held);
  auto cidx_i32 = stage_i32_padded(cache_indices, b_alloc, -1, *ctx, stream, held);
  auto hinit_i32 = stage_i32_padded(has_initial_state, b_alloc, 0, *ctx, stream, held);
  auto out_buf = at::empty({static_cast<int64_t>(t_bucket), d}, x_c.options());

  const auto& recipe = conv1d_fn_recipe(
      *ctx, t_bucket, b_alloc, static_cast<int32_t>(b_alloc), u_d,
      static_cast<uint64_t>(w), static_cast<uint64_t>(conv_state.size(2)),
      static_cast<uint64_t>(conv_state.size(0)), bias_f32.has_value(), apply_silu,
      static_cast<int32_t>(pad_slot_id));
  launch_cold_recipe_addrs(
      *ctx, stream, recipe,
      {x_addr, address_of(wt_f32, *ctx), bias_addr,
       address_of(qsl_i32, *ctx), address_of(cidx_i32, *ctx),
       address_of(hinit_i32, *ctx), state_addr, state_addr,
       address_of(out_buf, *ctx)},
      "causal_conv1d_fn");
  return (u_t == t_bucket) ? out_buf : out_buf.narrow(0, 0, t);
}

at::Tensor gdn_recurrent_validated(const at::Tensor& q,
                                   const at::Tensor& k,
                                   const at::Tensor& v,
                                   const at::Tensor& a_or_g,
                                   const at::Tensor& b_or_beta,
                                   const std::optional<at::Tensor>& A_log,
                                   const std::optional<at::Tensor>& dt_bias,
                                   const at::Tensor& query_start_loc,
                                   const at::Tensor& cache_indices,
                                   const at::Tensor& has_initial_state,
                                   const at::Tensor& ssm_state,
                                   double q_scale,
                                   double gate_lower_bound) {
  TORCH_CHECK(q.device().type() == c10::kPrivateUse1 && k.device() == q.device() &&
                  v.device() == q.device() && a_or_g.device() == q.device() &&
                  b_or_beta.device() == q.device() && query_start_loc.device() == q.device() &&
                  cache_indices.device() == q.device() && has_initial_state.device() == q.device() &&
                  ssm_state.device() == q.device(),
              "GaudiRT gdn_recurrent: tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                  v.scalar_type() == at::kBFloat16 && q.dim() == 3 && k.sizes() == q.sizes() &&
                  v.dim() == 3 && v.size(0) == q.size(0),
              "GaudiRT gdn_recurrent: q/k [T,H,K] and v [T,HV,V] must be BF16 with matching T");
  const int64_t t = q.size(0);
  const int64_t h = q.size(1);
  const int64_t k_dim = q.size(2);
  const int64_t hv = v.size(1);
  const int64_t v_dim = v.size(2);
  TORCH_CHECK(h >= 1 && k_dim >= 1 && k_dim <= 128 && hv >= h && hv % h == 0 && v_dim >= 1,
              "GaudiRT gdn_recurrent: invalid head or feature dimensions (K<=128, HV%H==0)");
  const bool is_kda = (a_or_g.dim() == 3);
  TORCH_CHECK(std::isfinite(gate_lower_bound) && (is_kda || gate_lower_bound == 0.0),
              "GaudiRT gdn_recurrent: invalid gate_lower_bound");
  TORCH_CHECK(((is_kda && a_or_g.size(0) == t && a_or_g.size(1) == hv && a_or_g.size(2) == k_dim) ||
               (!is_kda && a_or_g.dim() == 2 && a_or_g.size(0) == t && a_or_g.size(1) == hv)) &&
                  b_or_beta.dim() == 2 && b_or_beta.size(0) == t && b_or_beta.size(1) == hv &&
                  (a_or_g.scalar_type() == at::kFloat || a_or_g.scalar_type() == at::kBFloat16) &&
                  (b_or_beta.scalar_type() == at::kFloat || b_or_beta.scalar_type() == at::kBFloat16),
              "GaudiRT gdn_recurrent: a_or_g must be [T, HV] (GDN) or [T, HV, K] (KDA) and b_or_beta [T, HV]");
  TORCH_CHECK(A_log.has_value() == dt_bias.has_value(),
              "GaudiRT gdn_recurrent: A_log and dt_bias must both be provided or both omitted");
  const bool fuse_gating = A_log.has_value();
  if (fuse_gating) {
    const bool dtb_ok = is_kda
        ? (dt_bias->dim() == 2 && dt_bias->size(0) == hv && dt_bias->size(1) == k_dim)
        : (dt_bias->dim() == 1 && dt_bias->size(0) == hv);
    TORCH_CHECK(A_log->device() == q.device() && dt_bias->device() == q.device() &&
                    A_log->dim() == 1 && A_log->size(0) == hv && dtb_ok,
                "GaudiRT gdn_recurrent: invalid A_log or dt_bias shape");
  }
  TORCH_CHECK(cache_indices.dim() == 1 && cache_indices.size(0) >= 1 &&
                  cache_indices.size(0) <= INT32_MAX,
              "GaudiRT gdn_recurrent: cache_indices must be non-empty 1D [B]");
  const int64_t batch_size = cache_indices.size(0);
  TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) == batch_size + 1 &&
                  has_initial_state.dim() == 1 && has_initial_state.size(0) == batch_size,
              "GaudiRT gdn_recurrent: metadata shape mismatch");
  TORCH_CHECK(ssm_state.dim() == 4 && ssm_state.size(0) >= 1 &&
                  ssm_state.size(1) == hv && ssm_state.size(2) == v_dim &&
                  ssm_state.size(3) == k_dim &&
                  (ssm_state.scalar_type() == at::kFloat || ssm_state.scalar_type() == at::kBFloat16),
              "GaudiRT gdn_recurrent: ssm_state must be FP32/BF16 [num_slots, HV, V, K]");
  TORCH_CHECK(std::isfinite(q_scale), "GaudiRT gdn_recurrent: q_scale must be finite");

  if (t == 0) {
    return at::empty({0, hv, v_dim}, v.options());
  }

  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t ssm_addr = require_rmw_state_pool(ssm_state, *ctx, "gdn_recurrent");

  auto q_c = ensure_contiguous_aligned(q, *ctx);
  auto k_c = ensure_contiguous_aligned(k, *ctx);
  auto v_c = ensure_contiguous_aligned(v, *ctx);
  auto ag_c = ensure_contiguous_aligned(a_or_g, *ctx);
  auto bb_c = ensure_contiguous_aligned(b_or_beta, *ctx);
  const bool a_bf16 = (ag_c.scalar_type() == at::kBFloat16);
  const bool b_bf16 = (bb_c.scalar_type() == at::kBFloat16);
  std::optional<at::Tensor> alog_f32, dtb_f32;
  if (fuse_gating) {
    alog_f32 = ensure_f32_aligned(*A_log, *ctx);
    dtb_f32 = ensure_f32_aligned(*dt_bias, *ctx);
  }

  const uint64_t u_t = static_cast<uint64_t>(t);
  const uint64_t t_bucket = std::max<uint64_t>(1, std::bit_ceil(u_t));
  const uint64_t b_alloc = std::max<uint64_t>(1, std::bit_ceil(static_cast<uint64_t>(batch_size)));
  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  std::vector<at::Tensor> held;

  auto stage_t_rows = [&](const at::Tensor& src, uint64_t row_elems) -> uint64_t {
    if (u_t == t_bucket) return address_of(src, *ctx);
    const uint64_t es = static_cast<uint64_t>(src.element_size());
    return stage_to_bucket_device(src, u_t * row_elems * es, t_bucket * row_elems * es, *ctx, stream, temps);
  };

  const uint64_t q_addr = stage_t_rows(q_c, static_cast<uint64_t>(h * k_dim));
  const uint64_t k_addr = stage_t_rows(k_c, static_cast<uint64_t>(h * k_dim));
  const uint64_t v_addr = stage_t_rows(v_c, static_cast<uint64_t>(hv * v_dim));
  const uint64_t ag_addr = stage_t_rows(ag_c, static_cast<uint64_t>(is_kda ? (hv * k_dim) : hv));
  const uint64_t bb_addr = stage_t_rows(bb_c, static_cast<uint64_t>(hv));

  const uint64_t alog_addr = fuse_gating ? address_of(*alog_f32, *ctx) : ctx->zero_int32_address(0);
  const uint64_t dtb_addr = fuse_gating ? address_of(*dtb_f32, *ctx) : ctx->zero_int32_address(1);

  auto qsl_i32 = stage_i32_padded(query_start_loc, b_alloc + 1, 0, *ctx, stream, held);
  auto cidx_i32 = stage_i32_padded(cache_indices, b_alloc, -1, *ctx, stream, held);
  auto hinit_i32 = stage_i32_padded(has_initial_state, b_alloc, 0, *ctx, stream, held);
  auto out_buf = at::empty({static_cast<int64_t>(t_bucket), hv, v_dim}, v_c.options());
  const bool state_bf16 = (ssm_state.scalar_type() == at::kBFloat16);

  const auto& recipe = gdn_recurrent_recipe(
      *ctx, t_bucket, b_alloc, static_cast<int32_t>(b_alloc),
      static_cast<uint64_t>(h), static_cast<uint64_t>(hv),
      static_cast<uint64_t>(k_dim), static_cast<uint64_t>(v_dim),
      static_cast<uint64_t>(ssm_state.size(0)), state_bf16, a_bf16, b_bf16, fuse_gating,
      static_cast<float>(q_scale), is_kda, static_cast<float>(gate_lower_bound));
  launch_cold_recipe_addrs(
      *ctx, stream, recipe,
      {q_addr, k_addr, v_addr, ag_addr, bb_addr, alog_addr, dtb_addr,
       address_of(qsl_i32, *ctx), address_of(cidx_i32, *ctx),
       address_of(hinit_i32, *ctx), ssm_addr, ssm_addr,
       address_of(out_buf, *ctx)},
      "gdn_recurrent");
  return (u_t == t_bucket) ? out_buf : out_buf.narrow(0, 0, t);
}

at::Tensor gdn_attn_validated(const at::Tensor& mixed_qkv,
                              const at::Tensor& conv_state,
                              const at::Tensor& weight_t,
                              const std::optional<at::Tensor>& bias,
                              const at::Tensor& a_or_g,
                              const at::Tensor& b_or_beta,
                              const std::optional<at::Tensor>& A_log,
                              const std::optional<at::Tensor>& dt_bias,
                              const at::Tensor& query_start_loc,
                              const at::Tensor& cache_indices,
                              const at::Tensor& has_initial_state,
                              const at::Tensor& ssm_state,
                              int64_t num_k_heads,
                              int64_t num_v_heads,
                              int64_t head_k_dim,
                              int64_t head_v_dim,
                              bool apply_silu,
                              int64_t pad_slot_id,
                              bool is_decode,
                              double q_scale,
                              double gate_lower_bound) {
  TORCH_CHECK(mixed_qkv.device().type() == c10::kPrivateUse1 &&
                  conv_state.device() == mixed_qkv.device() &&
                  weight_t.device() == mixed_qkv.device() &&
                  a_or_g.device() == mixed_qkv.device() &&
                  b_or_beta.device() == mixed_qkv.device() &&
                  query_start_loc.device() == mixed_qkv.device() &&
                  cache_indices.device() == mixed_qkv.device() &&
                  has_initial_state.device() == mixed_qkv.device() &&
                  ssm_state.device() == mixed_qkv.device(),
              "GaudiRT gdn_attn: tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(mixed_qkv.scalar_type() == at::kBFloat16 && mixed_qkv.dim() == 2,
              "GaudiRT gdn_attn: mixed_qkv must be 2D BF16 [T, D]");
  const int64_t t = mixed_qkv.size(0);
  const int64_t d_total = mixed_qkv.size(1);
  TORCH_CHECK(num_k_heads >= 1 && head_k_dim >= 1 && head_k_dim <= 128 &&
                  num_v_heads >= num_k_heads && num_v_heads % num_k_heads == 0 && head_v_dim >= 1,
              "GaudiRT gdn_attn: invalid head or feature dimensions");
  const int64_t expected_d = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
  TORCH_CHECK(d_total == expected_d,
              "GaudiRT gdn_attn: mixed_qkv width ", d_total, " != expected ", expected_d);
  TORCH_CHECK(weight_t.dim() == 2 && weight_t.size(0) >= 1 && weight_t.size(0) <= 10 &&
                  weight_t.size(1) == d_total &&
                  (weight_t.scalar_type() == at::kFloat || weight_t.scalar_type() == at::kBFloat16),
              "GaudiRT gdn_attn: weight_t must be 2D FP32/BF16 [W<=9, D]");
  const int64_t w = weight_t.size(0);
  TORCH_CHECK(conv_state.scalar_type() == at::kBFloat16 && conv_state.dim() == 3 &&
                  conv_state.size(0) >= 1 && conv_state.size(1) == d_total &&
                  conv_state.size(2) >= w - 1,
              "GaudiRT gdn_attn: conv_state must be BF16 [num_slots, D, S>=W-1]");
  if (bias.has_value()) {
    TORCH_CHECK(bias->device() == mixed_qkv.device() && bias->dim() == 1 &&
                    bias->size(0) == d_total &&
                    (bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kBFloat16),
                "GaudiRT gdn_attn: bias must be 1D FP32/BF16 [D]");
  }
  const bool is_kda = (a_or_g.dim() == 3);
  TORCH_CHECK(std::isfinite(gate_lower_bound) && (is_kda || gate_lower_bound == 0.0),
              "GaudiRT gdn_attn: invalid gate_lower_bound");
  TORCH_CHECK(((is_kda && a_or_g.size(0) == t && a_or_g.size(1) == num_v_heads &&
                a_or_g.size(2) == head_k_dim) ||
               (!is_kda && a_or_g.dim() == 2 && a_or_g.size(0) == t &&
                a_or_g.size(1) == num_v_heads)) &&
                  b_or_beta.dim() == 2 && b_or_beta.size(0) == t &&
                  b_or_beta.size(1) == num_v_heads &&
                  (a_or_g.scalar_type() == at::kFloat || a_or_g.scalar_type() == at::kBFloat16) &&
                  (b_or_beta.scalar_type() == at::kFloat || b_or_beta.scalar_type() == at::kBFloat16),
              "GaudiRT gdn_attn: a_or_g must be [T, HV] (GDN) or [T, HV, K] (KDA) and b_or_beta [T, HV]");
  TORCH_CHECK(A_log.has_value() == dt_bias.has_value(),
              "GaudiRT gdn_attn: A_log and dt_bias must both be provided or both omitted");
  const bool fuse_gating = A_log.has_value();
  if (fuse_gating) {
    const bool dtb_ok = is_kda
        ? (dt_bias->dim() == 2 && dt_bias->size(0) == num_v_heads && dt_bias->size(1) == head_k_dim)
        : (dt_bias->dim() == 1 && dt_bias->size(0) == num_v_heads);
    TORCH_CHECK(A_log->device() == mixed_qkv.device() && dt_bias->device() == mixed_qkv.device() &&
                    A_log->dim() == 1 && A_log->size(0) == num_v_heads && dtb_ok,
                "GaudiRT gdn_attn: invalid A_log or dt_bias shape");
  }
  TORCH_CHECK(cache_indices.dim() == 1 && cache_indices.size(0) >= 1 &&
                  cache_indices.size(0) <= INT32_MAX,
              "GaudiRT gdn_attn: cache_indices must be non-empty 1D [B]");
  const int64_t batch_size = cache_indices.size(0);
  TORCH_CHECK(!is_decode || t == batch_size,
              "GaudiRT gdn_attn: decode requires token count == batch_size");
  TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) == batch_size + 1 &&
                  has_initial_state.dim() == 1 && has_initial_state.size(0) == batch_size,
              "GaudiRT gdn_attn: metadata shape mismatch");
  TORCH_CHECK(ssm_state.dim() == 4 && ssm_state.size(0) >= 1 &&
                  ssm_state.size(1) == num_v_heads && ssm_state.size(2) == head_v_dim &&
                  ssm_state.size(3) == head_k_dim &&
                  (ssm_state.scalar_type() == at::kFloat || ssm_state.scalar_type() == at::kBFloat16),
              "GaudiRT gdn_attn: ssm_state must be FP32/BF16 [num_slots, HV, V, K]");
  TORCH_CHECK(std::isfinite(q_scale), "GaudiRT gdn_attn: q_scale must be finite");

  if (t == 0) {
    return at::empty({0, num_v_heads, head_v_dim}, mixed_qkv.options());
  }

  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t conv_addr = require_rmw_state_pool(conv_state, *ctx, "gdn_attn");
  const uint64_t ssm_addr = require_rmw_state_pool(ssm_state, *ctx, "gdn_attn");

  auto x_c = ensure_contiguous_aligned(mixed_qkv, *ctx);
  auto wt_f32 = ensure_f32_aligned(weight_t, *ctx);
  std::optional<at::Tensor> bias_f32;
  if (bias.has_value()) {
    bias_f32 = ensure_f32_aligned(*bias, *ctx);
  }
  auto ag_c = ensure_contiguous_aligned(a_or_g, *ctx);
  auto bb_c = ensure_contiguous_aligned(b_or_beta, *ctx);
  const bool a_bf16 = (ag_c.scalar_type() == at::kBFloat16);
  const bool b_bf16 = (bb_c.scalar_type() == at::kBFloat16);
  std::optional<at::Tensor> alog_f32, dtb_f32;
  if (fuse_gating) {
    alog_f32 = ensure_f32_aligned(*A_log, *ctx);
    dtb_f32 = ensure_f32_aligned(*dt_bias, *ctx);
  }

  const uint64_t u_t = static_cast<uint64_t>(t);
  const uint64_t u_d = static_cast<uint64_t>(d_total);
  const uint64_t t_bucket = std::max<uint64_t>(1, std::bit_ceil(u_t));
  const uint64_t b_alloc = std::max<uint64_t>(1, std::bit_ceil(static_cast<uint64_t>(batch_size)));
  std::vector<std::unique_ptr<TemporaryDevice>> temps;
  std::vector<at::Tensor> held;

  auto stage_t_rows = [&](const at::Tensor& src, uint64_t row_elems) -> uint64_t {
    if (u_t == t_bucket) return address_of(src, *ctx);
    const uint64_t es = static_cast<uint64_t>(src.element_size());
    return stage_to_bucket_device(src, u_t * row_elems * es, t_bucket * row_elems * es, *ctx, stream, temps);
  };

  const uint64_t x_addr = stage_t_rows(x_c, u_d);
  const uint64_t ag_addr =
      stage_t_rows(ag_c, static_cast<uint64_t>(is_kda ? (num_v_heads * head_k_dim) : num_v_heads));
  const uint64_t bb_addr = stage_t_rows(bb_c, static_cast<uint64_t>(num_v_heads));
  const uint64_t bias_addr = bias_f32.has_value() ? address_of(*bias_f32, *ctx) : ctx->zero_int32_address(0);
  const uint64_t alog_addr = fuse_gating ? address_of(*alog_f32, *ctx) : ctx->zero_int32_address(1);
  const uint64_t dtb_addr = fuse_gating ? address_of(*dtb_f32, *ctx) : ctx->zero_int32_address(2);

  auto qsl_i32 = stage_i32_padded(query_start_loc, b_alloc + 1, 0, *ctx, stream, held);
  auto cidx_i32 = stage_i32_padded(cache_indices, b_alloc, -1, *ctx, stream, held);
  auto hinit_i32 = stage_i32_padded(has_initial_state, b_alloc, 0, *ctx, stream, held);
  auto out_buf = at::empty({static_cast<int64_t>(t_bucket), num_v_heads, head_v_dim}, x_c.options());
  const bool state_bf16 = (ssm_state.scalar_type() == at::kBFloat16);

  const auto& recipe = gdn_attn_recipe(
      *ctx, t_bucket, b_alloc, static_cast<int32_t>(b_alloc), u_d,
      static_cast<uint64_t>(w), static_cast<uint64_t>(conv_state.size(2)),
      static_cast<uint64_t>(conv_state.size(0)), static_cast<uint64_t>(ssm_state.size(0)),
      static_cast<uint64_t>(num_k_heads), static_cast<uint64_t>(num_v_heads),
      static_cast<uint64_t>(head_k_dim), static_cast<uint64_t>(head_v_dim),
      bias_f32.has_value(), apply_silu, static_cast<int32_t>(pad_slot_id),
      is_decode, state_bf16, a_bf16, b_bf16, fuse_gating, static_cast<float>(q_scale),
      is_kda, static_cast<float>(gate_lower_bound));

  launch_cold_recipe_addrs(
      *ctx, stream, recipe,
      {x_addr, address_of(wt_f32, *ctx), bias_addr, conv_addr, conv_addr,
       ag_addr, bb_addr, alog_addr, dtb_addr,
       address_of(qsl_i32, *ctx), address_of(cidx_i32, *ctx),
       address_of(hinit_i32, *ctx), ssm_addr, ssm_addr,
       address_of(out_buf, *ctx)},
      "gdn_attn");
  return (u_t == t_bucket) ? out_buf : out_buf.narrow(0, 0, t);
}

namespace {

struct MambaSlotOpParams {
  int32_t valid_count;
  int32_t mode;
  int32_t parallel_layers;
};

int32_t mamba_slot_parallel_layers(uint64_t num_slots, uint64_t inner, bool is_bf16) {
  const uint64_t elem_bytes = is_bf16 ? 2ULL : 4ULL;
  if (num_slots > UINT64_MAX / inner || (num_slots * inner) > UINT64_MAX / elem_bytes) {
    return 0;
  }
  return ((num_slots * inner * elem_bytes) % 256ULL == 0ULL) ? 1 : 0;
}

const ColdRecipe& mamba_slot_op_recipe(Context& ctx, bool is_bf16, uint64_t inner, uint64_t num_slots,
                                       uint64_t num_layers, uint64_t idx_bucket, int32_t mode,
                                       int32_t parallel_layers) {
  const auto valid_count = static_cast<int32_t>(idx_bucket);
  const std::string sig = "mamba_slot_v2:" + std::to_string(is_bf16) + ":" + std::to_string(inner) +
                          ":" + std::to_string(num_slots) + ":" + std::to_string(num_layers) + ":" +
                          std::to_string(idx_bucket) + ":" + std::to_string(mode) + ":" +
                          std::to_string(parallel_layers);
  std::lock_guard lock(ctx.cold_mutex);
  return get_or_compile_cold_recipe_sig(ctx, "cold_mamba_slot_", sig, 4, [&](SynapseGraphBuilder& builder) {
    const auto dt = is_bf16 ? syn_type_bf16 : syn_type_float;
    auto idx = builder.tensor(syn_type_int32, {idx_bucket}, 0);
    auto staged = builder.tensor(
        dt, (mode == 0 || mode == 2) ? std::vector<uint64_t>{1ULL, 1ULL, 1ULL}
                                     : std::vector<uint64_t>{inner, idx_bucket, num_layers},
        1);
    auto s_in = builder.tensor(dt, {inner, num_slots, num_layers}, 2);
    auto s_out = (mode == 2)
        ? builder.tensor(dt, {inner, idx_bucket, num_layers}, 3)
        : builder.tensor(dt, {inner, num_slots, num_layers}, 3, 2);
    MambaSlotOpParams params{valid_count, mode, parallel_layers};
    const char* guid = is_bf16 ? "gk_mamba_slot_op_bf16_v1" : "gk_mamba_slot_op_f32_v1";
    builder.node(NodeSpec{guid, {idx, staged, s_in}, {s_out}, pack_node_params(params)});
  });
}

void validate_mamba_slot_state(const at::Tensor& state, const char* op_name) {
  TORCH_CHECK(state.device().type() == c10::kPrivateUse1 && state.dim() >= 3 &&
                  (state.scalar_type() == at::kBFloat16 || state.scalar_type() == at::kFloat) &&
                  state.size(0) >= 1 && state.size(1) >= 1 && state.numel() > 0,
              "GaudiRT ", op_name, ": state must be rank >= 3 BF16/FP32 PrivateUse1 pool");
}

}  // namespace

void mamba_slot_clear_(at::Tensor& state, const at::Tensor& slots) {
  validate_mamba_slot_state(state, "mamba_slot_clear_");
  TORCH_CHECK(slots.device() == state.device() && slots.dim() == 1 &&
                  (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
              "GaudiRT mamba_slot_clear_: slots must be 1D int32/int64 on same device");
  if (slots.numel() == 0) return;

  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t state_addr = require_rmw_state_pool(state, *ctx, "mamba_slot_clear_");
  const uint64_t num_layers = static_cast<uint64_t>(state.size(0));
  const uint64_t num_slots = static_cast<uint64_t>(state.size(1));
  const uint64_t inner = static_cast<uint64_t>(state.numel()) / (num_layers * num_slots);
  const bool is_bf16 = (state.scalar_type() == at::kBFloat16);
  const uint64_t elem_bytes = is_bf16 ? 2ULL : 4ULL;
  const uint64_t idx_bucket = std::max<uint64_t>(16ULL, std::bit_ceil(static_cast<uint64_t>(slots.numel())));
  // Synapse rejects dim2 element stride (num_slots * inner) >= 2^31 when num_layers > 1.
  const bool split_layers =
      (num_layers > 1ULL) && (num_slots > static_cast<uint64_t>(INT32_MAX) / inner);
  const uint64_t recipe_layers = split_layers ? 1ULL : num_layers;
  const int32_t parallel_layers =
      split_layers ? 0 : mamba_slot_parallel_layers(num_slots, inner, is_bf16);

  std::vector<at::Tensor> held;
  auto idx_i32 = stage_i32_padded(slots, idx_bucket, -1, *ctx, stream, held);
  const uint64_t dummy_src = ctx->zero_int32_address();

  const auto& recipe =
      mamba_slot_op_recipe(*ctx, is_bf16, inner, num_slots, recipe_layers, idx_bucket, 0, parallel_layers);
  if (!split_layers) {
    launch_cold_recipe_addrs(*ctx, stream, recipe,
                             {address_of(idx_i32, *ctx), dummy_src, state_addr, state_addr},
                             "mamba_slot_clear_");
  } else {
    const uint64_t layer_bytes = num_slots * inner * elem_bytes;
    const uint64_t idx_addr = address_of(idx_i32, *ctx);
    for (uint64_t l = 0; l < num_layers; ++l) {
      const uint64_t l_addr = state_addr + l * layer_bytes;
      launch_cold_recipe_addrs(*ctx, stream, recipe,
                               {idx_addr, dummy_src, l_addr, l_addr},
                               "mamba_slot_clear_");
    }
  }
}

void mamba_slot_copy_(at::Tensor& state, const at::Tensor& src_slots, const at::Tensor& dst_slots) {
  validate_mamba_slot_state(state, "mamba_slot_copy_");
  TORCH_CHECK(src_slots.device() == state.device() && dst_slots.device() == state.device() &&
                  src_slots.dim() == 1 && dst_slots.dim() == 1 &&
                  src_slots.numel() == dst_slots.numel() &&
                  (src_slots.scalar_type() == at::kInt || src_slots.scalar_type() == at::kLong) &&
                  (dst_slots.scalar_type() == at::kInt || dst_slots.scalar_type() == at::kLong),
              "GaudiRT mamba_slot_copy_: src_slots and dst_slots must be matching 1D int32/int64 on same device");
  if (src_slots.numel() == 0) return;

  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t state_addr = require_rmw_state_pool(state, *ctx, "mamba_slot_copy_");
  const uint64_t num_layers = static_cast<uint64_t>(state.size(0));
  const uint64_t num_slots = static_cast<uint64_t>(state.size(1));
  const uint64_t inner = static_cast<uint64_t>(state.numel()) / (num_layers * num_slots);
  const bool is_bf16 = (state.scalar_type() == at::kBFloat16);
  const uint64_t elem_bytes = is_bf16 ? 2ULL : 4ULL;
  const uint64_t idx_bucket =
      std::max<uint64_t>(16ULL, std::bit_ceil(static_cast<uint64_t>(src_slots.numel())));
  const bool split_layers =
      (num_layers > 1ULL) && (num_slots > static_cast<uint64_t>(INT32_MAX) / inner);
  const uint64_t recipe_layers = split_layers ? 1ULL : num_layers;
  const int32_t scatter_parallel =
      split_layers ? 0 : mamba_slot_parallel_layers(num_slots, inner, is_bf16);
  const int32_t gather_parallel =
      (!split_layers && scatter_parallel != 0 &&
       mamba_slot_parallel_layers(idx_bucket, inner, is_bf16) != 0)
          ? 1
          : 0;

  std::vector<at::Tensor> held;
  auto src_i32 = stage_i32_padded(src_slots, idx_bucket, -2, *ctx, stream, held);
  auto dst_i32 = stage_i32_padded(dst_slots, idx_bucket, -1, *ctx, stream, held);
  const uint64_t dummy_src = ctx->zero_int32_address();
  TemporaryDevice staged(*ctx, align_up_256(inner * idx_bucket * recipe_layers * elem_bytes));
  ctx->allocator.record_stream(staged.address, stream);

  const auto& gather_recipe =
      mamba_slot_op_recipe(*ctx, is_bf16, inner, num_slots, recipe_layers, idx_bucket, 2, gather_parallel);
  const auto& scatter_recipe =
      mamba_slot_op_recipe(*ctx, is_bf16, inner, num_slots, recipe_layers, idx_bucket, 1, scatter_parallel);
  if (!split_layers) {
    launch_cold_recipe_addrs(*ctx, stream, gather_recipe,
                             {address_of(src_i32, *ctx), dummy_src, state_addr, staged.address},
                             "mamba_slot_copy_gather");
    launch_cold_recipe_addrs(*ctx, stream, scatter_recipe,
                             {address_of(dst_i32, *ctx), staged.address, state_addr, state_addr},
                             "mamba_slot_copy_scatter");
  } else {
    const uint64_t layer_bytes = num_slots * inner * elem_bytes;
    const uint64_t src_addr = address_of(src_i32, *ctx);
    const uint64_t dst_addr = address_of(dst_i32, *ctx);
    for (uint64_t l = 0; l < num_layers; ++l) {
      const uint64_t l_addr = state_addr + l * layer_bytes;
      launch_cold_recipe_addrs(*ctx, stream, gather_recipe,
                               {src_addr, dummy_src, l_addr, staged.address},
                               "mamba_slot_copy_gather");
      launch_cold_recipe_addrs(*ctx, stream, scatter_recipe,
                               {dst_addr, staged.address, l_addr, l_addr},
                               "mamba_slot_copy_scatter");
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre_op(
    const at::Tensor& residual, const at::Tensor& fn,
    const at::Tensor& hc_scale, const at::Tensor& hc_base,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double post_mult, int64_t sinkhorn_iters) {
  TORCH_CHECK(residual.device().type() == c10::kPrivateUse1 &&
                  fn.device() == residual.device() &&
                  hc_scale.device() == residual.device() &&
                  hc_base.device() == residual.device(),
              "GaudiRT mhc_pre: all tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(residual.scalar_type() == at::kBFloat16 && residual.dim() == 2 &&
                  residual.is_contiguous() && residual.size(0) > 0 &&
                  residual.size(1) > 0 && (residual.size(1) % 512) == 0 &&
                  fn.scalar_type() == at::kFloat && fn.dim() == 2 && fn.is_contiguous() &&
                  fn.size(0) == 24 && fn.size(1) == residual.size(1) &&
                  hc_scale.scalar_type() == at::kFloat && hc_scale.dim() == 1 &&
                  hc_scale.is_contiguous() && hc_scale.size(0) == 3 &&
                  hc_base.scalar_type() == at::kFloat && hc_base.dim() == 1 &&
                  hc_base.is_contiguous() && hc_base.size(0) == 24 &&
                  rms_eps > 0.0 && hc_pre_eps >= 0.0 && hc_sinkhorn_eps > 0.0 &&
                  sinkhorn_iters >= 1 && sinkhorn_iters <= 128,
              "GaudiRT mhc_pre: invalid input geometry or parameters");
  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t tokens = static_cast<uint64_t>(residual.size(0));
  const uint64_t total_w = static_cast<uint64_t>(residual.size(1));
  const uint64_t width = total_w / 4ULL;
  const auto f_rms = static_cast<float>(rms_eps);
  const auto f_pre = static_cast<float>(hc_pre_eps);
  const auto f_sh = static_cast<float>(hc_sinkhorn_eps);
  const auto f_pm = static_cast<float>(post_mult);
  const auto iters = static_cast<int32_t>(sinkhorn_iters);

  auto out_y = at::empty({residual.size(0), static_cast<int64_t>(width)}, residual.options());
  auto out_res = at::empty({residual.size(0), 16}, residual.options().dtype(at::kFloat));
  auto out_post = at::empty({residual.size(0), 4}, residual.options().dtype(at::kFloat));

  const std::string sig = "mhc_pre_v2:" + std::to_string(tokens) + ":" + std::to_string(width) + ":" +
                          std::to_string(std::bit_cast<uint32_t>(f_rms)) + ":" +
                          std::to_string(std::bit_cast<uint32_t>(f_pre)) + ":" +
                          std::to_string(std::bit_cast<uint32_t>(f_sh)) + ":" +
                          std::to_string(std::bit_cast<uint32_t>(f_pm)) + ":" +
                          std::to_string(iters);
  const ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &get_or_compile_cold_recipe_sig(*ctx, "cold_mhc_pre_", sig, 7, [&](SynapseGraphBuilder& b) {
      auto t_res = b.tensor(syn_type_bf16, {total_w, tokens}, 0);
      auto t_fn = b.tensor(syn_type_float, {total_w, 24ULL}, 1);
      auto t_sc = b.tensor(syn_type_float, {3ULL}, 2);
      auto t_bs = b.tensor(syn_type_float, {24ULL}, 3);
      auto t_y = b.tensor(syn_type_bf16, {width, tokens}, 4);
      auto t_hres = b.tensor(syn_type_float, {16ULL, tokens}, 5);
      auto t_hpost = b.tensor(syn_type_float, {4ULL, tokens}, 6);
      emit_mhc_pre(b, t_res, t_fn, t_sc, t_bs, t_y, t_hres, t_hpost,
                   tokens, width, f_rms, f_pre, f_sh, f_pm, iters);
    });
  }
  launch_cold_recipe_addrs(*ctx, stream, *recipe,
                           {address_of(residual, *ctx), address_of(fn, *ctx),
                            address_of(hc_scale, *ctx), address_of(hc_base, *ctx),
                            address_of(out_y, *ctx), address_of(out_res, *ctx),
                            address_of(out_post, *ctx)},
                           "mhc_pre");
  return {std::move(out_y), std::move(out_res), std::move(out_post)};
}

at::Tensor mhc_post_op(
    const at::Tensor& x, const at::Tensor& residual,
    const at::Tensor& h_post, const at::Tensor& h_res) {
  TORCH_CHECK(x.device().type() == c10::kPrivateUse1 &&
                  residual.device() == x.device() &&
                  h_post.device() == x.device() &&
                  h_res.device() == x.device(),
              "GaudiRT mhc_post: all tensors must be on the same PrivateUse1 device");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous() &&
                  x.size(0) > 0 && x.size(1) > 0 && (x.size(1) % 128) == 0 &&
                  residual.scalar_type() == at::kBFloat16 && residual.dim() == 2 &&
                  residual.is_contiguous() && residual.size(0) == x.size(0) &&
                  residual.size(1) == 4 * x.size(1) &&
                  h_post.scalar_type() == at::kFloat && h_post.dim() == 2 &&
                  h_post.is_contiguous() && h_post.size(0) == x.size(0) && h_post.size(1) == 4 &&
                  h_res.scalar_type() == at::kFloat && h_res.dim() == 2 &&
                  h_res.is_contiguous() && h_res.size(0) == x.size(0) && h_res.size(1) == 16,
              "GaudiRT mhc_post: invalid input geometry");
  auto ctx = current();
  auto stream = ctx->stream();
  const uint64_t tokens = static_cast<uint64_t>(x.size(0));
  const uint64_t width = static_cast<uint64_t>(x.size(1));
  const uint64_t total_w = 4ULL * width;
  auto out = at::empty_like(residual);

  const std::string sig = "mhc_post_v1:" + std::to_string(tokens) + ":" + std::to_string(width);
  const ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &get_or_compile_cold_recipe_sig(*ctx, "cold_mhc_post_", sig, 5, [&](SynapseGraphBuilder& b) {
      auto t_x = b.tensor(syn_type_bf16, {width, tokens}, 0);
      auto t_res = b.tensor(syn_type_bf16, {total_w, tokens}, 1);
      auto t_post = b.tensor(syn_type_float, {4ULL, tokens}, 2);
      auto t_hres = b.tensor(syn_type_float, {16ULL, tokens}, 3);
      auto t_out = b.tensor(syn_type_bf16, {total_w, tokens}, 4);
      emit_mhc_post(b, t_x, t_res, t_post, t_hres, t_out, tokens, width);
    });
  }
  launch_cold_recipe_addrs(*ctx, stream, *recipe,
                           {address_of(x, *ctx), address_of(residual, *ctx),
                            address_of(h_post, *ctx), address_of(h_res, *ctx),
                            address_of(out, *ctx)},
                           "mhc_post");
  return out;
}

}  // namespace gaudirt::generic
