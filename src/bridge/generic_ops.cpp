// SPDX-License-Identifier: Apache-2.0
#include "generic_ops.hpp"

#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "cold_recipe.hpp"
#include "fx_op_lowering.hpp"

#include <ATen/Functions.h>
#include <ATen/Parallel.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace gaudirt::generic {
namespace {

uint64_t dev_addr(const at::Tensor& t, Context& ctx) {
  return address_of(t, ctx);
}

uint64_t next_token_bucket(int64_t rows) {
  TORCH_CHECK(rows > 0 && rows <= kMaxBucketRows,
              "GaudiRT: token count ", rows, " outside [1, ", kMaxBucketRows, "]");
  return static_cast<uint64_t>(std::bit_ceil(static_cast<uint32_t>(rows)));
}

at::Tensor pad_rows_copy(const at::Tensor& src, uint64_t bucket_rows, int32_t fill_i32 = 0) {
  const auto contig = src.is_contiguous() ? src : src.contiguous();
  const int64_t rows = contig.size(0);
  if (static_cast<uint64_t>(rows) == bucket_rows) return contig;
  std::vector<int64_t> sizes(contig.sizes().begin(), contig.sizes().end());
  sizes[0] = static_cast<int64_t>(bucket_rows);
  at::Tensor dst;
  if (contig.scalar_type() == at::kInt && fill_i32 != 0) {
    dst = at::full(sizes, fill_i32, contig.options());
  } else {
    dst = at::zeros(sizes, contig.options());
  }
  dst.narrow(0, 0, rows).copy_(contig);
  return dst;
}

at::Tensor ensure_i32_device(const at::Tensor& t, uint64_t bucket_rows, int32_t pad_val) {
  auto i32 = (t.scalar_type() == at::kInt) ? t : t.to(at::kInt);
  return pad_rows_copy(i32, bucket_rows, pad_val);
}

uint32_t float_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

const float* ocp_e4m3fn_lut() {
  static const std::array<float, 256> kLut = []() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      const int sign = (i >> 7) & 1;
      const int exp = (i >> 3) & 0xF;
      const int mant = i & 0x7;
      if (exp == 0xF && mant == 0x7) {
        lut[i] = std::numeric_limits<float>::quiet_NaN();
      } else if (exp == 0) {
        float val = static_cast<float>(mant) * (1.0f / 512.0f);
        lut[i] = sign ? -val : val;
      } else {
        float val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
        lut[i] = sign ? -val : val;
      }
    }
    return lut;
  }();
  return kLut.data();
}

const float* ue8m0_lut() {
  static const std::array<float, 256> kLut = []() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      lut[i] = (i == 255) ? std::numeric_limits<float>::quiet_NaN()
                          : std::ldexp(1.0f, i - 127);
    }
    return lut;
  }();
  return kLut.data();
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

at::Tensor fp8_g32_linear_op(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& bias,
    bool qdq_act) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                  weight.device() == input.device() &&
                  weight_scale.device() == input.device(),
              "GaudiRT fp8_g32_linear: inputs must be on the same PrivateUse1 device");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 &&
                  input.dim() >= 2 && input.dim() <= 4 &&
                  weight.dim() == 2 && weight.element_size() == 1 &&
                  weight_scale.dim() == 2 && weight_scale.element_size() == 1,
              "GaudiRT fp8_g32_linear: expected BF16 input and 1-byte 2D weight/scale");
  const int64_t k_dim = input.size(-1);
  const int64_t n_dim = weight.size(0);
  TORCH_CHECK(k_dim >= 32 && (k_dim % 32) == 0 && n_dim >= 32 && (n_dim % 32) == 0 &&
                  weight.size(1) == k_dim &&
                  weight_scale.size(0) == n_dim / 32 && weight_scale.size(1) == k_dim / 32,
              "GaudiRT fp8_g32_linear: incompatible [N, K] / [N/32, K/32] dimensions");
  if (qdq_act) {
    TORCH_CHECK(k_dim >= 128 && (k_dim % 128) == 0,
                "GaudiRT fp8_g32_linear: qdq_act requires 128-aligned K");
  }
  const auto in_c = input.is_contiguous() ? input : input.contiguous();
  const auto w_u8 = (weight.scalar_type() == at::kByte ? weight : weight.view(at::kByte)).contiguous();
  const auto s_u8 =
      (weight_scale.scalar_type() == at::kByte ? weight_scale : weight_scale.view(at::kByte)).contiguous();
  std::vector<int64_t> out_sizes(in_c.sizes().begin(), in_c.sizes().end());
  out_sizes.back() = n_dim;
  const int64_t rows = in_c.numel() / k_dim;
  if (rows == 0) return at::empty(out_sizes, in_c.options());

  at::Tensor flat_in = in_c.view({rows, k_dim});
  const bool has_bias = bias.has_value() && bias->defined();
  std::vector<int64_t> roles{1, 0, 0};
  std::vector<at::Tensor> args{flat_in, w_u8, s_u8};
  if (has_bias) {
    TORCH_CHECK(bias->device() == input.device() && bias->dim() == 1 && bias->size(0) == n_dim &&
                    (bias->scalar_type() == at::kBFloat16 || bias->scalar_type() == at::kFloat),
                "GaudiRT fp8_g32_linear: invalid bias tensor");
    roles.push_back(0);
    args.push_back(bias->contiguous());
  }
  BucketProgram program(
      roles,
      {FxNode::fp8_g32_linear(0, 1, 2, has_bias ? std::optional<int64_t>(3) : std::nullopt, qdq_act)});
  return program.run(args)[0].view(out_sizes);
}

at::Tensor host_gather_fp8_e8m0_op(
    const at::Tensor& weight_u8,
    const at::Tensor& scale_u8,
    const at::Tensor& indices) {
  TORCH_CHECK(weight_u8.device().is_cpu() && scale_u8.device().is_cpu() && indices.device().is_cpu(),
              "GaudiRT host_gather_fp8_e8m0: all tensors must reside on CPU");
  TORCH_CHECK(weight_u8.dim() == 2 && weight_u8.element_size() == 1 && weight_u8.is_contiguous() &&
                  scale_u8.dim() == 2 && scale_u8.element_size() == 1 && scale_u8.is_contiguous(),
              "GaudiRT host_gather_fp8_e8m0: expected contiguous 2D 1-byte weight and scale tables");
  const int64_t vocab = weight_u8.size(0);
  const int64_t dim = weight_u8.size(1);
  TORCH_CHECK(vocab > 0 && dim > 0 && (dim % 32) == 0 &&
                  scale_u8.size(0) == vocab && scale_u8.size(1) == dim / 32,
              "GaudiRT host_gather_fp8_e8m0: table/scale geometry mismatch");
  TORCH_CHECK(indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
              "GaudiRT host_gather_fp8_e8m0: indices must be int64 or int32");

  const auto idx_c = indices.is_contiguous() ? indices : indices.contiguous();
  std::vector<int64_t> out_sizes(idx_c.sizes().begin(), idx_c.sizes().end());
  out_sizes.push_back(dim);
  const int64_t n_rows = idx_c.numel();
  auto out = at::empty(out_sizes, weight_u8.options().dtype(at::kBFloat16));
  if (n_rows == 0) return out;

  const uint8_t* w_base = static_cast<const uint8_t*>(weight_u8.data_ptr());
  const uint8_t* s_base = static_cast<const uint8_t*>(scale_u8.data_ptr());
  c10::BFloat16* out_base = out.data_ptr<c10::BFloat16>();
  const float* e4m3 = ocp_e4m3fn_lut();
  const float* e8m0 = ue8m0_lut();
  const int64_t n_groups = dim / 32;
  const bool is_i64 = (idx_c.scalar_type() == at::kLong);
  const int64_t* idx64 = is_i64 ? idx_c.data_ptr<int64_t>() : nullptr;
  const int32_t* idx32 = is_i64 ? nullptr : idx_c.data_ptr<int32_t>();

  std::atomic<bool> oob{false};
  at::parallel_for(0, n_rows, 16, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t row = is_i64 ? idx64[i] : static_cast<int64_t>(idx32[i]);
      if (row < 0 || row >= vocab) {
        oob.store(true, std::memory_order_relaxed);
        continue;
      }
      const uint8_t* w_row = w_base + row * dim;
      const uint8_t* s_row = s_base + row * n_groups;
      c10::BFloat16* dst = out_base + i * dim;
      for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = e8m0[s_row[g]];
        const uint8_t* wg = w_row + g * 32;
        c10::BFloat16* dg = dst + g * 32;
        for (int j = 0; j < 32; ++j) {
          dg[j] = c10::BFloat16(e4m3[wg[j]] * sc);
        }
      }
    }
  });
  TORCH_CHECK(!oob.load(std::memory_order_relaxed),
              "GaudiRT host_gather_fp8_e8m0: index out of range [0, ", vocab, ")");
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sinkhorn_stream_stats_op(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& scale,
    const at::Tensor& base,
    double rms_eps,
    double pre_eps,
    double sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters) {
  TORCH_CHECK(residual.device().type() == c10::DeviceType::PrivateUse1 &&
                  fn.device() == residual.device() &&
                  scale.device() == residual.device() &&
                  base.device() == residual.device(),
              "GaudiRT sinkhorn_stream_stats: all tensors must be on the same PrivateUse1 device");
  const auto res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const auto fn_c = fn.is_contiguous() ? fn : fn.contiguous();
  const auto sc_c = scale.is_contiguous() ? scale : scale.contiguous();
  const auto bs_c = base.is_contiguous() ? base : base.contiguous();
  const int64_t tokens = res_c.size(0);
  if (tokens == 0) {
    auto fopt = res_c.options().dtype(at::kFloat);
    return {at::empty({0, 4}, fopt), at::empty({0, 4}, fopt), at::empty({0, 16}, fopt)};
  }
  BucketProgram program(
      {1, 0, 0, 0},
      {FxNode::sinkhorn_stream_stats(
           0, 1, 2, 3, static_cast<float>(rms_eps), static_cast<float>(pre_eps),
           static_cast<float>(sinkhorn_eps), static_cast<float>(post_mult),
           static_cast<int32_t>(sinkhorn_iters)),
       FxNode::unary(FxOp::sinkhorn_stream_post_out, 4),
       FxNode::unary(FxOp::sinkhorn_stream_comb_out, 4)},
      {4, 5, 6});
  auto outs = program.run({res_c, fn_c, sc_c, bs_c});
  return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

at::Tensor stream_combine_op(const at::Tensor& residual, const at::Tensor& pre) {
  const auto res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const auto pre_c = pre.is_contiguous() ? pre : pre.contiguous();
  if (res_c.size(0) == 0) {
    return at::empty({0, res_c.size(1) / 4}, res_c.options());
  }
  BucketProgram program({1, 1}, {FxNode::stream_combine(0, 1)});
  return program.run({res_c, pre_c})[0];
}

at::Tensor stream_post_op(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb) {
  const auto x_c = x.is_contiguous() ? x : x.contiguous();
  const auto res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const auto pm_c = post_mix.is_contiguous() ? post_mix : post_mix.contiguous();
  const auto cb_c = comb.is_contiguous() ? comb : comb.contiguous();
  if (x_c.size(0) == 0) return at::empty_like(res_c);
  BucketProgram program({1, 1, 1, 1}, {FxNode::stream_post(0, 1, 2, 3)});
  return program.run({x_c, res_c, pm_c, cb_c})[0];
}

at::Tensor gated_rms_residual_op(
    const at::Tensor& streams,
    const at::Tensor& kv,
    const at::Tensor& gate_product,
    double epsilon,
    double clamp_value) {
  const auto st_c = streams.is_contiguous() ? streams : streams.contiguous();
  const auto kv_c = kv.is_contiguous() ? kv : kv.contiguous();
  const auto gp_c = gate_product.is_contiguous() ? gate_product : gate_product.contiguous();
  if (st_c.size(0) == 0) return at::empty_like(st_c);
  BucketProgram program(
      {1, 1, 0},
      {FxNode::gated_rms_residual(0, 1, 2, static_cast<float>(epsilon),
                                  static_cast<float>(clamp_value))});
  return program.run({st_c, kv_c, gp_c})[0];
}

at::Tensor compressed_kv_select_op(
    const at::Tensor& x_norm,
    const at::Tensor& q_lora,
    const at::Tensor& seq_slot,
    const at::Tensor& positions,
    const at::Tensor& first_pos,
    const at::Tensor& bucket_meta,
    const std::optional<at::Tensor>& wkv_comp,
    const std::optional<at::Tensor>& wgate_comp,
    const std::optional<at::Tensor>& comp_norm,
    const std::optional<at::Tensor>& idx_wk,
    const std::optional<at::Tensor>& idx_k_norm,
    const at::Tensor& idx_wq,
    const at::Tensor& idx_wproj,
    const std::optional<at::Tensor>& rope_table,
    const at::Tensor& rope_pairs,
    const std::optional<at::Tensor>& comp_cache,
    const at::Tensor& index_cache,
    const std::optional<at::Tensor>& comp_kv_state,
    const std::optional<at::Tensor>& comp_score_state,
    int64_t ratio,
    int64_t top_k,
    int64_t sequences,
    int64_t slot_capacity,
    double rms_eps) {
  TORCH_CHECK(x_norm.device().type() == c10::DeviceType::PrivateUse1,
              "GaudiRT compressed_kv_select: x_norm must be on PrivateUse1");
  TORCH_CHECK(bucket_meta.device().is_cpu() && bucket_meta.scalar_type() == at::kInt &&
                  bucket_meta.numel() >= 1,
              "GaudiRT compressed_kv_select: bucket_meta must be a CPU int32 tensor");
  const int64_t index_bucket = static_cast<int64_t>(bucket_meta.contiguous().data_ptr<int32_t>()[0]);
  TORCH_CHECK(index_bucket >= 128 && (index_bucket % 128) == 0 && index_bucket <= slot_capacity,
              "GaudiRT compressed_kv_select: invalid index_bucket=", index_bucket);
  const int64_t tokens = x_norm.size(0);
  if (tokens == 0) return at::empty({0, top_k}, x_norm.options().dtype(at::kInt));

  const bool has_comp = wkv_comp.has_value() && wkv_comp->defined();
  const bool pooled = has_comp && (ratio > 1);
  if (has_comp) {
    TORCH_CHECK(comp_norm.has_value() && idx_wk.has_value() && idx_k_norm.has_value() &&
                    rope_table.has_value() && comp_cache.has_value(),
                "GaudiRT compressed_kv_select: compressor tensors must all be present or all None");
    if (pooled) {
      TORCH_CHECK(wgate_comp.has_value() && comp_kv_state.has_value() && comp_score_state.has_value(),
                  "GaudiRT compressed_kv_select: ratio > 1 requires wgate_comp and pooled states");
    }
  }

  const uint64_t t_bucket = next_token_bucket(tokens);
  const auto x_pad = pad_rows_copy(x_norm, t_bucket);
  const auto ql_pad = pad_rows_copy(q_lora, t_bucket);
  const auto ss_pad = ensure_i32_device(seq_slot, t_bucket, -1);
  const auto pos_pad = ensure_i32_device(positions, t_bucket, 0);
  const auto fpos_pad = ensure_i32_device(first_pos, t_bucket, 0);
  const auto wq_c = idx_wq.contiguous();
  const auto wproj_c = idx_wproj.contiguous();
  const auto rpairs_c = rope_pairs.contiguous();
  const auto idx_cache_c = index_cache.contiguous();
  const uint64_t u_seq = static_cast<uint64_t>(sequences);
  const uint64_t u_cap = static_cast<uint64_t>(slot_capacity);
  const uint64_t u_ib = static_cast<uint64_t>(index_bucket);
  const uint64_t view_rows = (u_seq - 1ULL) * u_cap + u_ib;
  const uint64_t idx_dim = static_cast<uint64_t>(idx_cache_c.size(1));
  const uint64_t idx_heads = static_cast<uint64_t>(wproj_c.size(0));
  const uint64_t hidden = static_cast<uint64_t>(x_pad.size(1));
  const uint64_t ql_rank = static_cast<uint64_t>(ql_pad.size(1));
  const float eps_f = static_cast<float>(rms_eps);

  auto ctx = current();
  auto sel = at::empty({static_cast<int64_t>(t_bucket), top_k}, x_pad.options().dtype(at::kInt));
  const uint64_t idx_addr = dev_addr(idx_cache_c, *ctx);

  if (!has_comp) {
    const std::string sig = "comp_kv_sel_idx_v1:" + std::to_string(t_bucket) + ":" +
        std::to_string(hidden) + ":" + std::to_string(ql_rank) + ":" +
        std::to_string(idx_heads) + ":" + std::to_string(idx_dim) + ":" +
        std::to_string(ratio) + ":" + std::to_string(top_k) + ":" +
        std::to_string(u_seq) + ":" + std::to_string(u_cap) + ":" +
        std::to_string(u_ib) + ":" + std::to_string(rpairs_c.size(0));
    std::vector<uint64_t> addrs{
        dev_addr(x_pad, *ctx), dev_addr(ql_pad, *ctx), dev_addr(ss_pad, *ctx),
        dev_addr(pos_pad, *ctx), dev_addr(fpos_pad, *ctx),
        dev_addr(wq_c, *ctx), dev_addr(wproj_c, *ctx), dev_addr(rpairs_c, *ctx),
        idx_addr, dev_addr(sel, *ctx)};
    run_cold(*ctx, "cold_cks_idx_", sig, 10,
        [&](SynapseGraphBuilder& b) {
          auto t_x = b.tensor(syn_type_bf16, {hidden, t_bucket}, 0);
          auto t_ql = b.tensor(syn_type_bf16, {ql_rank, t_bucket}, 1);
          auto t_ss = b.tensor(syn_type_int32, {t_bucket}, 2);
          auto t_pos = b.tensor(syn_type_int32, {t_bucket}, 3);
          auto t_fpos = b.tensor(syn_type_int32, {t_bucket}, 4);
          auto t_wq = b.tensor(syn_type_bf16, {ql_rank, idx_heads * idx_dim}, 5);
          auto t_wproj = b.tensor(syn_type_bf16, {hidden, idx_heads}, 6);
          auto t_rpairs = b.tensor(syn_type_float, {128ULL, static_cast<uint64_t>(rpairs_c.size(0))}, 7);
          auto t_idx_view = b.tensor(syn_type_bf16, {idx_dim, view_rows}, 8);
          auto t_sel = b.tensor(syn_type_int32, {static_cast<uint64_t>(top_k), t_bucket}, 9);
          CompressedKvSelectEmitArgs args{};
          args.has_compressor = false;
          args.pooled = false;
          args.t_bucket = t_bucket;
          args.hidden = hidden;
          args.q_lora_rank = ql_rank;
          args.index_heads = idx_heads;
          args.index_dim = idx_dim;
          args.ratio = static_cast<uint64_t>(ratio);
          args.top_k = static_cast<uint64_t>(top_k);
          args.sequences = u_seq;
          args.slot_capacity = u_cap;
          args.index_bucket = u_ib;
          args.rms_eps = eps_f;
          synTensor null_t = nullptr;
          emit_compressed_kv_select(
              b, args, t_x, t_ql, t_ss, t_pos, t_fpos, t_wq, t_wproj, t_rpairs,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              null_t, t_idx_view, nullptr, nullptr, t_sel);
        },
        addrs, "compressed_kv_select");
    return (static_cast<uint64_t>(tokens) == t_bucket) ? sel : sel.narrow(0, 0, tokens);
  }

  const auto wkv_c = wkv_comp->contiguous();
  const auto cnorm_c = comp_norm->contiguous();
  const auto iwk_c = idx_wk->contiguous();
  const auto ikn_c = idx_k_norm->contiguous();
  const auto rtbl_c = rope_table->contiguous();
  const auto cc_c = comp_cache->contiguous();
  const uint64_t kw = static_cast<uint64_t>(wkv_c.size(0));
  const uint64_t comp_rows = static_cast<uint64_t>(cc_c.size(0));
  const uint64_t cc_addr = dev_addr(cc_c, *ctx);

  at::Tensor wgate_c, ckv_c, csc_c;
  if (pooled) {
    wgate_c = wgate_comp->contiguous();
    ckv_c = comp_kv_state->contiguous();
    csc_c = comp_score_state->contiguous();
  }
  const size_t io_count = pooled ? 23u : 18u;
  const std::string sig = "comp_kv_sel_full_v1:" + std::to_string(t_bucket) + ":" +
      std::to_string(hidden) + ":" + std::to_string(ql_rank) + ":" + std::to_string(kw) + ":" +
      std::to_string(idx_heads) + ":" + std::to_string(idx_dim) + ":" +
      std::to_string(ratio) + ":" + std::to_string(top_k) + ":" +
      std::to_string(u_seq) + ":" + std::to_string(u_cap) + ":" + std::to_string(u_ib) + ":" +
      std::to_string(comp_rows) + ":" + std::to_string(rtbl_c.size(0)) + ":" +
      std::to_string(rpairs_c.size(0)) + ":" + std::to_string(float_bits(eps_f));
  std::vector<uint64_t> addrs{
      dev_addr(x_pad, *ctx), dev_addr(ql_pad, *ctx), dev_addr(ss_pad, *ctx),
      dev_addr(pos_pad, *ctx), dev_addr(fpos_pad, *ctx),
      dev_addr(wq_c, *ctx), dev_addr(wproj_c, *ctx), dev_addr(rpairs_c, *ctx),
      dev_addr(wkv_c, *ctx), dev_addr(cnorm_c, *ctx), dev_addr(iwk_c, *ctx),
      dev_addr(ikn_c, *ctx), dev_addr(rtbl_c, *ctx),
      cc_addr, cc_addr, idx_addr, idx_addr, dev_addr(sel, *ctx)};
  if (pooled) {
    const uint64_t ckv_addr = dev_addr(ckv_c, *ctx);
    const uint64_t csc_addr = dev_addr(csc_c, *ctx);
    addrs.push_back(dev_addr(wgate_c, *ctx));
    addrs.push_back(ckv_addr);
    addrs.push_back(ckv_addr);
    addrs.push_back(csc_addr);
    addrs.push_back(csc_addr);
  }
  run_cold(*ctx, "cold_cks_full_", sig, io_count,
      [&](SynapseGraphBuilder& b) {
        int slot = 0;
        auto t_x = b.tensor(syn_type_bf16, {hidden, t_bucket}, slot++);
        auto t_ql = b.tensor(syn_type_bf16, {ql_rank, t_bucket}, slot++);
        auto t_ss = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_pos = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_fpos = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_wq = b.tensor(syn_type_bf16, {ql_rank, idx_heads * idx_dim}, slot++);
        auto t_wproj = b.tensor(syn_type_bf16, {hidden, idx_heads}, slot++);
        auto t_rpairs = b.tensor(syn_type_float, {128ULL, static_cast<uint64_t>(rpairs_c.size(0))}, slot++);
        auto t_wkv = b.tensor(syn_type_bf16, {hidden, kw}, slot++);
        auto t_cnorm = b.tensor(syn_type_bf16, {kw}, slot++);
        auto t_iwk = b.tensor(syn_type_bf16, {kw, idx_dim}, slot++);
        auto t_ikn = b.tensor(syn_type_bf16, {idx_dim}, slot++);
        auto t_rtbl = b.tensor(syn_type_float, {128ULL, static_cast<uint64_t>(rtbl_c.size(0))}, slot++);
        const int comp_in = slot++;
        const int comp_out = slot++;
        auto t_comp = b.tensor(syn_type_bf16, {kw, comp_rows}, comp_in);
        const int idx_in = slot++;
        const int idx_out = slot++;
        auto t_idx_view = b.tensor(syn_type_bf16, {idx_dim, view_rows}, idx_in);
        auto t_sel = b.tensor(syn_type_int32, {static_cast<uint64_t>(top_k), t_bucket}, slot++);
        synTensor t_wgate = nullptr, t_ckv = nullptr, t_csc = nullptr;
        int ckv_in = -1, ckv_out = -1, csc_in = -1, csc_out = -1;
        if (pooled) {
          t_wgate = b.tensor(syn_type_bf16, {hidden, kw}, slot++);
          ckv_in = slot++;
          ckv_out = slot++;
          t_ckv = b.tensor(syn_type_float, {kw, static_cast<uint64_t>(ratio), u_seq}, ckv_in);
          csc_in = slot++;
          csc_out = slot++;
          t_csc = b.tensor(syn_type_float, {kw, static_cast<uint64_t>(ratio), u_seq}, csc_in);
        }
        CompressedKvSelectEmitArgs args{};
        args.has_compressor = true;
        args.pooled = pooled;
        args.t_bucket = t_bucket;
        args.hidden = hidden;
        args.q_lora_rank = ql_rank;
        args.key_width = kw;
        args.index_heads = idx_heads;
        args.index_dim = idx_dim;
        args.ratio = static_cast<uint64_t>(ratio);
        args.top_k = static_cast<uint64_t>(top_k);
        args.sequences = u_seq;
        args.slot_capacity = u_cap;
        args.index_bucket = u_ib;
        args.rms_eps = eps_f;
        args.comp_in_slot = comp_in;
        args.comp_out_slot = comp_out;
        args.idx_view_in_slot = idx_in;
        args.idx_view_out_slot = idx_out;
        args.ckv_in_slot = ckv_in;
        args.ckv_out_slot = ckv_out;
        args.csc_in_slot = csc_in;
        args.csc_out_slot = csc_out;
        emit_compressed_kv_select(
            b, args, t_x, t_ql, t_ss, t_pos, t_fpos, t_wq, t_wproj, t_rpairs,
            t_wkv, t_cnorm, t_iwk, t_ikn, t_rtbl, t_wgate,
            t_comp, t_idx_view, t_ckv, t_csc, t_sel);
      },
      addrs, "compressed_kv_select");
  return (static_cast<uint64_t>(tokens) == t_bucket) ? sel : sel.narrow(0, 0, tokens);
}

at::Tensor window_sparse_attn_op(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& seq_slot,
    const at::Tensor& positions,
    const at::Tensor& first_pos,
    const at::Tensor& sink,
    const at::Tensor& window_pool,
    const std::optional<at::Tensor>& compressed_cache,
    const std::optional<at::Tensor>& selection,
    int64_t sequences,
    int64_t window_size,
    double softmax_scale) {
  TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1 &&
                  kv.device() == q.device() && window_pool.device() == q.device() &&
                  sink.device() == q.device(),
              "GaudiRT window_sparse_attn: tensors must be on the same PrivateUse1 device");
  const int64_t tokens = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  if (tokens == 0) return at::empty_like(q);
  const bool has_comp = compressed_cache.has_value() && compressed_cache->defined();
  TORCH_CHECK(has_comp == (selection.has_value() && selection->defined()),
              "GaudiRT window_sparse_attn: compressed_cache and selection must both be set or None");

  const uint64_t t_bucket = next_token_bucket(tokens);
  const auto q_pad = pad_rows_copy(q, t_bucket);
  const auto kv_pad = pad_rows_copy(kv, t_bucket);
  const auto slot_pad = ensure_i32_device(seq_slot, t_bucket, -1);
  const auto pos_pad = ensure_i32_device(positions, t_bucket, 0);
  const auto fpos_pad = ensure_i32_device(first_pos, t_bucket, 0);
  const auto sink_c = sink.is_contiguous() ? sink : sink.contiguous();
  at::Tensor sel_pad;
  uint64_t comp_rows = 0, comp_keys = 0;
  if (has_comp) {
    sel_pad = ensure_i32_device(*selection, t_bucket, -1);
    comp_rows = static_cast<uint64_t>(compressed_cache->size(0));
    comp_keys = static_cast<uint64_t>(sel_pad.size(1));
  }
  const uint64_t u_seq = static_cast<uint64_t>(sequences);
  const uint64_t u_win = static_cast<uint64_t>(window_size);
  const uint64_t pool_rows = static_cast<uint64_t>(window_pool.size(0));
  TORCH_CHECK(window_pool.is_contiguous() &&
                  static_cast<uint64_t>(window_pool.size(1)) == static_cast<uint64_t>(head_dim) &&
                  pool_rows >= u_seq * u_win + t_bucket,
              "GaudiRT window_sparse_attn: window_pool rows too small");

  auto ctx = current();
  auto out = at::empty({static_cast<int64_t>(t_bucket), num_heads, head_dim}, q_pad.options());
  const float scale_f = static_cast<float>(softmax_scale);
  const size_t io_count = has_comp ? 11u : 9u;
  const std::string sig = "win_sparse_attn_v1:" + std::to_string(t_bucket) + ":" +
      std::to_string(num_heads) + ":" + std::to_string(head_dim) + ":" +
      std::to_string(u_seq) + ":" + std::to_string(u_win) + ":" + std::to_string(pool_rows) +
      ":" + std::to_string(comp_rows) + ":" + std::to_string(comp_keys) + ":" +
      std::to_string(float_bits(scale_f));
  const uint64_t pool_addr = dev_addr(window_pool, *ctx);
  std::vector<uint64_t> addrs{
      dev_addr(q_pad, *ctx), dev_addr(kv_pad, *ctx), dev_addr(slot_pad, *ctx),
      dev_addr(pos_pad, *ctx), dev_addr(fpos_pad, *ctx), dev_addr(sink_c, *ctx),
      pool_addr, pool_addr, dev_addr(out, *ctx)};
  if (has_comp) {
    addrs.push_back(dev_addr(*compressed_cache, *ctx));
    addrs.push_back(dev_addr(sel_pad, *ctx));
  }
  run_cold(*ctx, "cold_win_attn_", sig, io_count,
      [&](SynapseGraphBuilder& b) {
        int slot = 0;
        const uint64_t u_h = static_cast<uint64_t>(num_heads);
        const uint64_t u_d = static_cast<uint64_t>(head_dim);
        auto t_q = b.tensor(syn_type_bf16, {u_d, u_h, t_bucket}, slot++);
        auto t_kv = b.tensor(syn_type_bf16, {u_d, t_bucket}, slot++);
        auto t_ss = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_pos = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_fpos = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_sink = b.tensor(syn_type_float, {u_h}, slot++);
        const int pool_in_slot = slot++;
        const int pool_out_slot = slot++;
        auto t_pool = b.tensor(syn_type_bf16, {u_d, pool_rows}, pool_in_slot);
        auto t_out = b.tensor(syn_type_bf16, {u_d, u_h, t_bucket}, slot++);
        synTensor t_comp = nullptr, t_sel = nullptr;
        if (has_comp) {
          t_comp = b.tensor(syn_type_bf16, {u_d, comp_rows}, slot++);
          t_sel = b.tensor(syn_type_int32, {comp_keys, t_bucket}, slot++);
        }
        WindowSparseAttnEmitArgs args{};
        args.has_comp = has_comp;
        args.t_bucket = t_bucket;
        args.num_heads = u_h;
        args.head_dim = u_d;
        args.sequences = u_seq;
        args.window_size = u_win;
        args.pool_rows = pool_rows;
        args.comp_keys = comp_keys;
        args.softmax_scale = scale_f;
        args.pool_in_slot = pool_in_slot;
        args.pool_out_slot = pool_out_slot;
        emit_window_sparse_attn(
            b, args, t_q, t_kv, t_ss, t_pos, t_fpos, t_sink, t_pool, t_comp, t_sel, t_out);
      },
      addrs, "window_sparse_attn");
  return (static_cast<uint64_t>(tokens) == t_bucket) ? out : out.narrow(0, 0, tokens);
}

}  // namespace gaudirt::generic
