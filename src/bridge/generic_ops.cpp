// SPDX-License-Identifier: Apache-2.0
#include "generic_ops.hpp"

#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "cold_recipe.hpp"
#include "fx_op_lowering.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>

#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace gaudirt::generic {
namespace {

uint64_t dev_addr(const at::Tensor& t, Context& ctx) {
  return address_of(t, ctx);
}

void run_cold(Context& ctx, const char* prefix, const std::string& sig, size_t io_count,
              const std::function<void(SynapseGraphBuilder&)>& build_fn,
              const std::vector<uint64_t>& addrs, const char* op_name) {
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx.cold_mutex);
    recipe = &get_or_compile_cold_recipe_sig(ctx, prefix, sig, io_count, build_fn);
  }
  launch_cold_recipe_addrs(ctx, ctx.stream(), *recipe, addrs, op_name);
}

}  // namespace

at::Tensor act_qdq_fp8_g32_op(const at::Tensor& input) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                  input.scalar_type() == at::kBFloat16 &&
                  input.dim() >= 2 && input.dim() <= 4 &&
                  input.size(-1) >= 128 && (input.size(-1) % 128) == 0,
              "GaudiRT act_qdq_fp8_g32: expected PrivateUse1 BF16 tensor with 128-aligned last dim");
  if (input.numel() == 0) return at::empty_like(input);
  const auto contig = input.is_contiguous() ? input : input.contiguous();
  const int64_t width = contig.size(-1);
  const int64_t rows = contig.numel() / width;
  if (rows <= kMaxBucketRows) {
    auto flat = contig.view({rows, width});
    BucketProgram program({1}, {FxNode::unary(FxOp::act_qdq_fp8_g32, 0)});
    return program.run({flat})[0].view(contig.sizes());
  }
  auto ctx = current();
  auto out = at::empty_like(contig);
  const std::string sig = "act_qdq_fp8_g32_v1:" + std::to_string(rows) + ":" + std::to_string(width);
  run_cold(*ctx, "cold_act_qdq_fp8_", sig, 2,
      [&](SynapseGraphBuilder& b) {
        auto x = b.tensor(syn_type_bf16, {static_cast<uint64_t>(width), static_cast<uint64_t>(rows)}, 0);
        auto y = b.tensor(syn_type_bf16, {static_cast<uint64_t>(width), static_cast<uint64_t>(rows)}, 1);
        emit_act_qdq_fp8_g32(b, x, y, {static_cast<uint64_t>(width), static_cast<uint64_t>(rows)});
      },
      {dev_addr(contig, *ctx), dev_addr(out, *ctx)}, "act_qdq_fp8_g32");
  return out;
}

at::Tensor rope_tail_op(
    const at::Tensor& input,
    const at::Tensor& rope_table,
    const at::Tensor& positions,
    int64_t rope_dim,
    bool inverse) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                  rope_table.device() == input.device() &&
                  positions.device() == input.device(),
              "GaudiRT rope_tail: all tensors must be on the same PrivateUse1 device");
  const auto in_c = input.is_contiguous() ? input : input.contiguous();
  const auto tbl_c = rope_table.is_contiguous() ? rope_table : rope_table.contiguous();
  const auto pos_c = positions.is_contiguous() ? positions : positions.contiguous();
  const int64_t table_w = ((rope_dim + 127) / 128) * 128;
  TORCH_CHECK(in_c.scalar_type() == at::kBFloat16 && in_c.dim() >= 2 && in_c.dim() <= 4 &&
                  in_c.size(-1) >= 128 && (in_c.size(-1) % 128) == 0 &&
                  rope_dim > 0 && (rope_dim % 2) == 0 && rope_dim <= in_c.size(-1) &&
                  tbl_c.scalar_type() == at::kFloat && tbl_c.dim() == 2 && tbl_c.size(1) == table_w &&
                  (pos_c.scalar_type() == at::kInt || pos_c.scalar_type() == at::kLong) &&
                  pos_c.dim() == 1 && pos_c.size(0) == in_c.size(0),
              "GaudiRT rope_tail: invalid input geometry");
  const int64_t tokens = in_c.size(0);
  if (tokens == 0) return at::empty_like(in_c);
  auto ctx = current();
  auto out = at::empty_like(in_c);
  std::vector<uint64_t> syn_dims;
  for (int64_t d = in_c.dim() - 1; d >= 0; --d) syn_dims.push_back(static_cast<uint64_t>(in_c.size(d)));
  const uint64_t max_pos = static_cast<uint64_t>(tbl_c.size(0));
  const bool pos_i64 = (pos_c.scalar_type() == at::kLong);
  std::string sig = "rope_tail_v1:";
  for (auto d : syn_dims) sig += std::to_string(d) + "x";
  sig += ":" + std::to_string(max_pos) + ":" + std::to_string(rope_dim) + ":" +
         std::to_string(inverse ? 1 : 0) + ":" + std::to_string(pos_i64 ? 1 : 0);
  run_cold(*ctx, "cold_rope_tail_", sig, 4,
      [&](SynapseGraphBuilder& b) {
        auto t_in = b.tensor(syn_type_bf16, syn_dims, 0);
        auto t_tbl = b.tensor(syn_type_float, {static_cast<uint64_t>(table_w), max_pos}, 1);
        auto t_pos = b.tensor(pos_i64 ? syn_type_int64 : syn_type_int32, {static_cast<uint64_t>(tokens)}, 2);
        auto t_out = b.tensor(syn_type_bf16, syn_dims, 3);
        emit_rope_tail(b, t_in, t_tbl, t_pos, t_out, syn_dims, pos_c.scalar_type(),
                       static_cast<int32_t>(rope_dim), inverse ? 1 : 0);
      },
      {dev_addr(in_c, *ctx), dev_addr(tbl_c, *ctx), dev_addr(pos_c, *ctx),
       dev_addr(out, *ctx)},
      "rope_tail");
  return out;
}

at::Tensor grouped_linear_op(const at::Tensor& input, const at::Tensor& weight) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                  weight.device() == input.device(),
              "GaudiRT grouped_linear: tensors must be on the same PrivateUse1 device");
  const auto in_c = input.is_contiguous() ? input : input.contiguous();
  const auto w_c = weight.is_contiguous() ? weight : weight.contiguous();
  TORCH_CHECK(in_c.scalar_type() == at::kBFloat16 && in_c.dim() == 3 &&
                  w_c.scalar_type() == at::kBFloat16 && w_c.dim() == 3 &&
                  w_c.size(0) == in_c.size(1) && w_c.size(2) == in_c.size(2),
              "GaudiRT grouped_linear: expected input [T,G,K] and weight [G,N,K] BF16");
  const int64_t tokens = in_c.size(0);
  const int64_t groups = in_c.size(1);
  const int64_t k_dim = in_c.size(2);
  const int64_t n_dim = w_c.size(1);
  if (tokens == 0) return at::empty({0, groups, n_dim}, in_c.options());
  auto ctx = current();
  auto out = at::empty({tokens, groups, n_dim}, in_c.options());
  const std::string sig = "grouped_linear_v1:" + std::to_string(tokens) + ":" +
      std::to_string(groups) + ":" + std::to_string(k_dim) + ":" + std::to_string(n_dim);
  run_cold(*ctx, "cold_grp_lin_", sig, 3,
      [&](SynapseGraphBuilder& b) {
        auto t_in = b.tensor(syn_type_bf16, {static_cast<uint64_t>(k_dim),
                                             static_cast<uint64_t>(groups),
                                             static_cast<uint64_t>(tokens)}, 0);
        auto t_w = b.tensor(syn_type_bf16, {static_cast<uint64_t>(k_dim),
                                            static_cast<uint64_t>(n_dim),
                                            static_cast<uint64_t>(groups)}, 1);
        auto t_out = b.tensor(syn_type_bf16, {static_cast<uint64_t>(n_dim),
                                              static_cast<uint64_t>(groups),
                                              static_cast<uint64_t>(tokens)}, 2);
        emit_grouped_linear(b, t_in, t_w, t_out, static_cast<uint64_t>(tokens),
                            static_cast<uint64_t>(groups), static_cast<uint64_t>(k_dim),
                            static_cast<uint64_t>(n_dim));
      },
      {dev_addr(in_c, *ctx), dev_addr(w_c, *ctx), dev_addr(out, *ctx)},
      "grouped_linear");
  return out;
}

}  // namespace gaudirt::generic
