// SPDX-License-Identifier: Apache-2.0
#include "dsv4_ops.hpp"

#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "cold_recipe.hpp"
#include "eager_copy.hpp"
#include "fx_op_lowering.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <perf_lib_layer_params.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace gaudirt::generic {
namespace {

uint64_t next_token_bucket(int64_t rows) {
  TORCH_CHECK(rows > 0 && rows <= kMaxBucketRows,
              "GaudiRT dsv4: token count ", rows, " outside [1, ", kMaxBucketRows, "]");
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

std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_mix_stats_op(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters) {
  TORCH_CHECK(residual.device().type() == c10::DeviceType::PrivateUse1 &&
                  fn.device() == residual.device() &&
                  hc_scale.device() == residual.device() &&
                  hc_base.device() == residual.device(),
              "GaudiRT mhc_mix_stats: all tensors must be on the same PrivateUse1 device");
  const auto res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const auto fn_c = fn.is_contiguous() ? fn : fn.contiguous();
  const auto sc_c = hc_scale.is_contiguous() ? hc_scale : hc_scale.contiguous();
  const auto bs_c = hc_base.is_contiguous() ? hc_base : hc_base.contiguous();
  const bool fn_bf16_pair = (fn_c.scalar_type() == at::kBFloat16 && fn_c.dim() == 2 && fn_c.size(0) == 48);
  const bool fn_f32 = (fn_c.scalar_type() == at::kFloat && fn_c.dim() == 2 && fn_c.size(0) == 24);
  TORCH_CHECK(res_c.scalar_type() == at::kBFloat16 && res_c.dim() == 2 &&
                  res_c.size(1) > 0 && (res_c.size(1) % 512) == 0 &&
                  (fn_bf16_pair || fn_f32) && fn_c.size(1) == res_c.size(1) &&
                  sc_c.scalar_type() == at::kFloat && sc_c.sizes() == c10::IntArrayRef({3}) &&
                  bs_c.scalar_type() == at::kFloat && bs_c.sizes() == c10::IntArrayRef({24}),
              "GaudiRT mhc_mix_stats: invalid input geometry");
  const int64_t tokens = res_c.size(0);
  if (tokens == 0) {
    auto f32_opts = res_c.options().dtype(at::kFloat);
    return {at::empty({0, 4}, f32_opts), at::empty({0, 4}, f32_opts), at::empty({0, 16}, f32_opts)};
  }
  const uint64_t width = static_cast<uint64_t>(res_c.size(1)) / 4ULL;
  auto ctx = current();
  auto f32_opts = res_c.options().dtype(at::kFloat);
  auto out_pre = at::empty({tokens, 4}, f32_opts);
  auto out_post = at::empty({tokens, 4}, f32_opts);
  auto out_comb = at::empty({tokens, 16}, f32_opts);
  const float r_eps = static_cast<float>(rms_eps);
  const float p_eps = static_cast<float>(hc_pre_eps);
  const float s_eps = static_cast<float>(hc_sinkhorn_eps);
  const float p_mul = static_cast<float>(post_mult);
  const int32_t iters = static_cast<int32_t>(sinkhorn_iters);
  const std::string sig = "mhc_mix_stats_v1:" + std::to_string(tokens) + ":" + std::to_string(width) +
      ":" + std::to_string(fn_bf16_pair ? 1 : 0) + ":" + std::to_string(float_bits(r_eps)) +
      ":" + std::to_string(float_bits(p_eps)) + ":" + std::to_string(float_bits(s_eps)) +
      ":" + std::to_string(float_bits(p_mul)) + ":" + std::to_string(iters);
  run_cold(*ctx, "cold_mhc_mix_", sig, 7,
      [&](SynapseGraphBuilder& b) {
        const uint64_t u_tok = static_cast<uint64_t>(tokens);
        auto t_res = b.tensor(syn_type_bf16, {4ULL * width, u_tok}, 0);
        auto t_fn = b.tensor(fn_bf16_pair ? syn_type_bf16 : syn_type_float,
                             {4ULL * width, fn_bf16_pair ? 48ULL : 24ULL}, 1);
        auto t_sc = b.tensor(syn_type_float, {3ULL}, 2);
        auto t_bs = b.tensor(syn_type_float, {24ULL}, 3);
        auto t_pre = b.tensor(syn_type_float, {4ULL, u_tok}, 4);
        auto t_post = b.tensor(syn_type_float, {4ULL, u_tok}, 5);
        auto t_comb = b.tensor(syn_type_float, {16ULL, u_tok}, 6);
        emit_mhc_mix_stats(b, t_res, t_fn, fn_bf16_pair, t_sc, t_bs, t_pre, t_post, t_comb,
                           u_tok, width, r_eps, p_eps, s_eps, p_mul, iters);
      },
      {dev_addr(res_c, *ctx), dev_addr(fn_c, *ctx), dev_addr(sc_c, *ctx),
       dev_addr(bs_c, *ctx), dev_addr(out_pre, *ctx), dev_addr(out_post, *ctx),
       dev_addr(out_comb, *ctx)},
      "mhc_mix_stats");
  return {std::move(out_pre), std::move(out_post), std::move(out_comb)};
}

at::Tensor mhc_combine_op(const at::Tensor& residual, const at::Tensor& pre) {
  TORCH_CHECK(residual.device().type() == c10::DeviceType::PrivateUse1 &&
                  pre.device() == residual.device(),
              "GaudiRT mhc_combine: tensors must be on the same PrivateUse1 device");
  const auto res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const auto pre_c = pre.is_contiguous() ? pre : pre.contiguous();
  TORCH_CHECK(res_c.scalar_type() == at::kBFloat16 && res_c.dim() == 2 &&
                  res_c.size(1) > 0 && (res_c.size(1) % 512) == 0 &&
                  pre_c.scalar_type() == at::kFloat && pre_c.dim() == 2 &&
                  pre_c.size(0) == res_c.size(0) && pre_c.size(1) == 4,
              "GaudiRT mhc_combine: invalid input geometry");
  const int64_t tokens = res_c.size(0);
  const int64_t width = res_c.size(1) / 4;
  if (tokens == 0) return at::empty({0, width}, res_c.options());
  auto ctx = current();
  auto out = at::empty({tokens, width}, res_c.options());
  const std::string sig = "mhc_combine_v1:" + std::to_string(tokens) + ":" + std::to_string(width);
  run_cold(*ctx, "cold_mhc_comb_", sig, 3,
      [&](SynapseGraphBuilder& b) {
        const uint64_t u_tok = static_cast<uint64_t>(tokens);
        const uint64_t u_w = static_cast<uint64_t>(width);
        auto t_res = b.tensor(syn_type_bf16, {4ULL * u_w, u_tok}, 0);
        auto t_pre = b.tensor(syn_type_float, {4ULL, u_tok}, 1);
        auto t_out = b.tensor(syn_type_bf16, {u_w, u_tok}, 2);
        emit_mhc_combine(b, t_res, t_pre, t_out, u_tok, u_w);
      },
      {dev_addr(res_c, *ctx), dev_addr(pre_c, *ctx), dev_addr(out, *ctx)},
      "mhc_combine");
  return out;
}

at::Tensor engram_gate_op(
    const at::Tensor& streams,
    const at::Tensor& kv,
    const at::Tensor& gate_product,
    double epsilon,
    double clamp_value) {
  TORCH_CHECK(streams.device().type() == c10::DeviceType::PrivateUse1 &&
                  kv.device() == streams.device() &&
                  gate_product.device() == streams.device(),
              "GaudiRT engram_gate: all tensors must be on the same PrivateUse1 device");
  const auto st_c = streams.is_contiguous() ? streams : streams.contiguous();
  const auto kv_c = kv.is_contiguous() ? kv : kv.contiguous();
  const auto gp_c = gate_product.is_contiguous() ? gate_product : gate_product.contiguous();
  TORCH_CHECK(st_c.scalar_type() == at::kBFloat16 && st_c.dim() == 3 &&
                  st_c.size(1) == 4 && st_c.size(2) > 0 && (st_c.size(2) % 128) == 0 &&
                  kv_c.scalar_type() == at::kBFloat16 && kv_c.dim() == 2 &&
                  kv_c.size(0) == st_c.size(0) && kv_c.size(1) == 5 * st_c.size(2) &&
                  gp_c.scalar_type() == at::kFloat && gp_c.dim() == 2 &&
                  gp_c.size(0) == 4 && gp_c.size(1) == st_c.size(2),
              "GaudiRT engram_gate: invalid input geometry");
  const int64_t tokens = st_c.size(0);
  if (tokens == 0) return at::empty_like(st_c);
  const uint64_t width = static_cast<uint64_t>(st_c.size(2));
  const float eps_f = static_cast<float>(epsilon);
  const float clamp_f = static_cast<float>(clamp_value);
  auto ctx = current();
  auto out = at::empty_like(st_c);
  const std::string sig = "engram_gate_v1:" + std::to_string(tokens) + ":" + std::to_string(width) +
      ":" + std::to_string(float_bits(eps_f)) + ":" + std::to_string(float_bits(clamp_f));
  run_cold(*ctx, "cold_engram_gate_", sig, 4,
      [&](SynapseGraphBuilder& b) {
        const uint64_t u_tok = static_cast<uint64_t>(tokens);
        auto t_st = b.tensor(syn_type_bf16, {width, 4ULL, u_tok}, 0);
        auto t_kv = b.tensor(syn_type_bf16, {5ULL * width, u_tok}, 1);
        auto t_gp = b.tensor(syn_type_float, {width, 4ULL}, 2);
        auto t_out = b.tensor(syn_type_bf16, {width, 4ULL, u_tok}, 3);
        emit_engram_gate_fx(b, t_st, t_kv, t_gp, t_out, u_tok, width, eps_f, clamp_f);
      },
      {dev_addr(st_c, *ctx), dev_addr(kv_c, *ctx), dev_addr(gp_c, *ctx),
       dev_addr(out, *ctx)},
      "engram_gate");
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

at::Tensor dsv4_key_source_select_op(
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
    const at::Tensor& idx_weights_proj,
    const std::optional<at::Tensor>& rope_table,
    const at::Tensor& rope_pairs,
    std::optional<at::Tensor> compressed_cache,
    at::Tensor index_cache,
    std::optional<at::Tensor> comp_kv_state,
    std::optional<at::Tensor> comp_score_state,
    int64_t ratio,
    int64_t top_k,
    int64_t sequences,
    int64_t slot_capacity,
    double rms_eps) {
  TORCH_CHECK(x_norm.device().type() == c10::DeviceType::PrivateUse1,
              "GaudiRT dsv4_key_source_select: x_norm must be on PrivateUse1");
  TORCH_CHECK(bucket_meta.device().is_cpu() && bucket_meta.scalar_type() == at::kInt &&
                  bucket_meta.numel() >= 1,
              "GaudiRT dsv4_key_source_select: bucket_meta must be a CPU int32 tensor");
  const int64_t index_bucket = static_cast<int64_t>(bucket_meta.data_ptr<int32_t>()[0]);
  TORCH_CHECK(index_bucket >= 128 && (index_bucket % 128) == 0 && index_bucket <= slot_capacity,
              "GaudiRT dsv4_key_source_select: invalid index_bucket=", index_bucket,
              " (slot_capacity=", slot_capacity, ")");
  const int64_t tokens = x_norm.size(0);
  if (tokens == 0) return at::empty({0, top_k}, x_norm.options().dtype(at::kInt));

  const bool has_compressor = wkv_comp.has_value();
  TORCH_CHECK(has_compressor == comp_norm.has_value() &&
                  has_compressor == idx_wk.has_value() &&
                  has_compressor == idx_k_norm.has_value() &&
                  has_compressor == rope_table.has_value() &&
                  has_compressor == compressed_cache.has_value(),
              "GaudiRT dsv4_key_source_select: compressor tensors must all be present or all None");
  const bool pooled = has_compressor && (ratio > 1);
  TORCH_CHECK(!pooled || (wgate_comp.has_value() && comp_kv_state.has_value() && comp_score_state.has_value()),
              "GaudiRT dsv4_key_source_select: ratio > 1 requires wgate_comp, comp_kv_state, comp_score_state");

  const uint64_t t_bucket = next_token_bucket(tokens);
  const auto x_pad = pad_rows_copy(x_norm, t_bucket);
  const auto ql_pad = pad_rows_copy(q_lora, t_bucket);
  const auto slot_pad = ensure_i32_device(seq_slot, t_bucket, -1);
  const auto pos_pad = ensure_i32_device(positions, t_bucket, 0);
  const auto fpos_pad = pooled ? ensure_i32_device(first_pos, t_bucket, 0) : at::Tensor();

  const uint64_t hidden = static_cast<uint64_t>(x_pad.size(1));
  const uint64_t q_lora_rank = static_cast<uint64_t>(ql_pad.size(1));
  const uint64_t index_dim = static_cast<uint64_t>(index_cache.size(1));
  const uint64_t index_heads = static_cast<uint64_t>(idx_weights_proj.size(0));
  const uint64_t max_pos = static_cast<uint64_t>(rope_pairs.size(0));
  const uint64_t u_seq = static_cast<uint64_t>(sequences);
  const uint64_t u_cap = static_cast<uint64_t>(slot_capacity);
  const uint64_t u_ib = static_cast<uint64_t>(index_bucket);
  const uint64_t cache_rows = u_seq * u_cap;
  const uint64_t view_rows = (u_seq - 1ULL) * u_cap + u_ib;
  const float eps_f = static_cast<float>(rms_eps);

  TORCH_CHECK(static_cast<uint64_t>(index_cache.size(0)) == cache_rows &&
                  index_cache.is_contiguous() && index_cache.scalar_type() == at::kBFloat16 &&
                  idx_wq.scalar_type() == at::kBFloat16 &&
                  idx_wq.sizes() == c10::IntArrayRef({static_cast<int64_t>(index_heads * index_dim), static_cast<int64_t>(q_lora_rank)}) &&
                  idx_weights_proj.scalar_type() == at::kBFloat16 &&
                  idx_weights_proj.sizes() == c10::IntArrayRef({static_cast<int64_t>(index_heads), static_cast<int64_t>(hidden)}) &&
                  rope_pairs.scalar_type() == at::kFloat && rope_pairs.size(1) == 128,
              "GaudiRT dsv4_key_source_select: indexer weight/cache geometry mismatch");

  uint64_t key_width = 0;
  if (has_compressor) {
    key_width = static_cast<uint64_t>(compressed_cache->size(1));
    TORCH_CHECK(static_cast<uint64_t>(compressed_cache->size(0)) == cache_rows &&
                    compressed_cache->is_contiguous() && compressed_cache->scalar_type() == at::kBFloat16 &&
                    wkv_comp->scalar_type() == at::kBFloat16 &&
                    wkv_comp->sizes() == c10::IntArrayRef({static_cast<int64_t>(key_width), static_cast<int64_t>(hidden)}) &&
                    comp_norm->scalar_type() == at::kBFloat16 &&
                    comp_norm->sizes() == c10::IntArrayRef({static_cast<int64_t>(key_width)}) &&
                    idx_wk->scalar_type() == at::kBFloat16 &&
                    idx_wk->sizes() == c10::IntArrayRef({static_cast<int64_t>(index_dim), static_cast<int64_t>(key_width)}) &&
                    idx_k_norm->scalar_type() == at::kBFloat16 &&
                    idx_k_norm->sizes() == c10::IntArrayRef({static_cast<int64_t>(index_dim)}) &&
                    rope_table->scalar_type() == at::kFloat && rope_table->size(1) == 128 &&
                    static_cast<uint64_t>(rope_table->size(0)) == max_pos,
                "GaudiRT dsv4_key_source_select: compressor weight/cache geometry mismatch");
  }
  if (pooled) {
    TORCH_CHECK(wgate_comp->scalar_type() == at::kBFloat16 &&
                    wgate_comp->sizes() == c10::IntArrayRef({static_cast<int64_t>(key_width), static_cast<int64_t>(hidden)}) &&
                    comp_kv_state->scalar_type() == at::kFloat &&
                    comp_kv_state->sizes() == c10::IntArrayRef({sequences, ratio, static_cast<int64_t>(key_width)}) &&
                    comp_score_state->scalar_type() == at::kFloat &&
                    comp_score_state->sizes() == c10::IntArrayRef({sequences, ratio, static_cast<int64_t>(key_width)}),
                "GaudiRT dsv4_key_source_select: pooled compressor weight/state geometry mismatch");
  }

  auto ctx = current();
  auto sel_out = at::empty({static_cast<int64_t>(t_bucket), top_k}, x_pad.options().dtype(at::kInt));

  if (!has_compressor) {
    const std::string sig = "dsv4_idx_sel_v1:" + std::to_string(t_bucket) + ":" + std::to_string(hidden) +
        ":" + std::to_string(q_lora_rank) + ":" + std::to_string(index_dim) + ":" +
        std::to_string(index_heads) + ":" + std::to_string(max_pos) + ":" + std::to_string(ratio) +
        ":" + std::to_string(top_k) + ":" + std::to_string(u_seq) + ":" + std::to_string(u_cap) +
        ":" + std::to_string(u_ib);
    std::vector<uint64_t> addrs{
        dev_addr(x_pad, *ctx), dev_addr(ql_pad, *ctx), dev_addr(slot_pad, *ctx),
        dev_addr(pos_pad, *ctx), dev_addr(idx_wq, *ctx), dev_addr(idx_weights_proj, *ctx),
        dev_addr(rope_pairs, *ctx), dev_addr(index_cache, *ctx), dev_addr(sel_out, *ctx),
    };
    run_cold(*ctx, "cold_dsv4_idx_", sig, 9u,
        [&](SynapseGraphBuilder& b) {
          int slot = 0;
          auto t_x = b.tensor(syn_type_bf16, {hidden, t_bucket}, slot++);
          auto t_ql = b.tensor(syn_type_bf16, {q_lora_rank, t_bucket}, slot++);
          auto t_ss = b.tensor(syn_type_int32, {t_bucket}, slot++);
          auto t_pos = b.tensor(syn_type_int32, {t_bucket}, slot++);
          auto t_wq = b.tensor(syn_type_bf16, {q_lora_rank, index_heads * index_dim}, slot++);
          auto t_wproj = b.tensor(syn_type_bf16, {hidden, index_heads}, slot++);
          auto t_rpairs = b.tensor(syn_type_float, {128ULL, max_pos}, slot++);
          auto t_idx_view = b.tensor(syn_type_bf16, {index_dim, view_rows}, slot++);
          auto t_sel = b.tensor(syn_type_int32, {static_cast<uint64_t>(top_k), t_bucket}, slot++);

          Dsv4KeySourceEmitArgs args{};
          args.has_compressor = false;
          args.pooled = false;
          args.t_bucket = t_bucket;
          args.hidden = hidden;
          args.q_lora_rank = q_lora_rank;
          args.index_dim = index_dim;
          args.index_heads = index_heads;
          args.ratio = static_cast<uint64_t>(ratio);
          args.top_k = static_cast<int32_t>(top_k);
          args.sequences = u_seq;
          args.slot_capacity = u_cap;
          args.index_bucket = u_ib;
          args.rms_eps = eps_f;
          synTensor dummy_comp = nullptr;
          emit_dsv4_key_source_select(
              b, args, t_x, t_ql, t_ss, t_pos, nullptr,
              t_wq, t_wproj, t_rpairs,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              dummy_comp, t_idx_view, nullptr, nullptr, t_sel);
        },
        addrs, "dsv4_index_select");
    return (static_cast<uint64_t>(tokens) == t_bucket) ? sel_out : sel_out.narrow(0, 0, tokens);
  }

  const size_t io_count = pooled ? 23u : 17u;
  const std::string sig = "dsv4_ks_sel_v2:" + std::to_string(t_bucket) + ":" + std::to_string(hidden) +
      ":" + std::to_string(q_lora_rank) + ":" + std::to_string(key_width) + ":" +
      std::to_string(index_dim) + ":" + std::to_string(index_heads) + ":" + std::to_string(max_pos) +
      ":" + std::to_string(ratio) + ":" + std::to_string(top_k) + ":" + std::to_string(u_seq) +
      ":" + std::to_string(u_cap) + ":" + std::to_string(u_ib) + ":" + std::to_string(float_bits(eps_f));

  const uint64_t comp_addr = dev_addr(*compressed_cache, *ctx);
  const uint64_t idx_addr = dev_addr(index_cache, *ctx);
  std::vector<uint64_t> addrs{
      dev_addr(x_pad, *ctx), dev_addr(ql_pad, *ctx), dev_addr(slot_pad, *ctx),
      dev_addr(pos_pad, *ctx),
      dev_addr(*wkv_comp, *ctx), dev_addr(*comp_norm, *ctx), dev_addr(*idx_wk, *ctx),
      dev_addr(*idx_k_norm, *ctx), dev_addr(idx_wq, *ctx), dev_addr(idx_weights_proj, *ctx),
      dev_addr(*rope_table, *ctx), dev_addr(rope_pairs, *ctx),
      comp_addr, comp_addr, idx_addr, idx_addr,
      dev_addr(sel_out, *ctx),
  };
  if (pooled) {
    const uint64_t ckv_addr = dev_addr(*comp_kv_state, *ctx);
    const uint64_t csc_addr = dev_addr(*comp_score_state, *ctx);
    addrs.push_back(dev_addr(fpos_pad, *ctx));
    addrs.push_back(dev_addr(*wgate_comp, *ctx));
    addrs.push_back(ckv_addr);
    addrs.push_back(ckv_addr);
    addrs.push_back(csc_addr);
    addrs.push_back(csc_addr);
  }
  run_cold(*ctx, "cold_dsv4_ks_", sig, io_count,
      [&](SynapseGraphBuilder& b) {
        int slot = 0;
        auto t_x = b.tensor(syn_type_bf16, {hidden, t_bucket}, slot++);
        auto t_ql = b.tensor(syn_type_bf16, {q_lora_rank, t_bucket}, slot++);
        auto t_ss = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_pos = b.tensor(syn_type_int32, {t_bucket}, slot++);
        auto t_wkv = b.tensor(syn_type_bf16, {hidden, key_width}, slot++);
        auto t_cnorm = b.tensor(syn_type_bf16, {key_width}, slot++);
        auto t_wk = b.tensor(syn_type_bf16, {key_width, index_dim}, slot++);
        auto t_knorm = b.tensor(syn_type_bf16, {index_dim}, slot++);
        auto t_wq = b.tensor(syn_type_bf16, {q_lora_rank, index_heads * index_dim}, slot++);
        auto t_wproj = b.tensor(syn_type_bf16, {hidden, index_heads}, slot++);
        auto t_rtbl = b.tensor(syn_type_float, {128ULL, max_pos}, slot++);
        auto t_rpairs = b.tensor(syn_type_float, {128ULL, max_pos}, slot++);

        const int comp_in_slot = slot++;
        const int comp_out_slot = slot++;
        auto t_comp_cache = b.tensor(syn_type_bf16, {key_width, cache_rows}, comp_in_slot);

        const int idx_view_in_slot = slot++;
        const int idx_view_out_slot = slot++;
        auto t_idx_view = b.tensor(syn_type_bf16, {index_dim, view_rows}, idx_view_in_slot);

        auto t_sel = b.tensor(syn_type_int32, {static_cast<uint64_t>(top_k), t_bucket}, slot++);

        synTensor t_fpos = nullptr;
        synTensor t_wgate = nullptr;
        synTensor t_ckv = nullptr;
        synTensor t_csc = nullptr;
        Dsv4KeySourceEmitArgs args{};
        args.has_compressor = true;
        args.pooled = pooled;
        args.t_bucket = t_bucket;
        args.hidden = hidden;
        args.q_lora_rank = q_lora_rank;
        args.key_width = key_width;
        args.index_dim = index_dim;
        args.index_heads = index_heads;
        args.ratio = static_cast<uint64_t>(ratio);
        args.top_k = static_cast<int32_t>(top_k);
        args.sequences = u_seq;
        args.slot_capacity = u_cap;
        args.index_bucket = u_ib;
        args.rms_eps = eps_f;
        args.comp_in_slot = comp_in_slot;
        args.comp_out_slot = comp_out_slot;
        args.idx_view_in_slot = idx_view_in_slot;
        args.idx_view_out_slot = idx_view_out_slot;
        if (pooled) {
          t_fpos = b.tensor(syn_type_int32, {t_bucket}, slot++);
          t_wgate = b.tensor(syn_type_bf16, {hidden, key_width}, slot++);
          args.ckv_in_slot = slot++;
          args.ckv_out_slot = slot++;
          args.csc_in_slot = slot++;
          args.csc_out_slot = slot++;
          t_ckv = b.tensor(syn_type_float, {key_width, static_cast<uint64_t>(ratio), u_seq},
                           args.ckv_in_slot);
          t_csc = b.tensor(syn_type_float, {key_width, static_cast<uint64_t>(ratio), u_seq},
                           args.csc_in_slot);
        }

        emit_dsv4_key_source_select(
            b, args, t_x, t_ql, t_ss, t_pos, t_fpos,
            t_wq, t_wproj, t_rpairs,
            t_wkv, t_cnorm, t_wk, t_knorm, t_rtbl, t_wgate,
            t_comp_cache, t_idx_view, t_ckv, t_csc, t_sel);
      },
      addrs, "dsv4_key_source_select");
  return (static_cast<uint64_t>(tokens) == t_bucket) ? sel_out : sel_out.narrow(0, 0, tokens);
}

at::Tensor dsv4_sparse_attn_op(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& seq_slot,
    const at::Tensor& positions,
    const at::Tensor& first_pos,
    const at::Tensor& sink,
    at::Tensor window_pool,
    const std::optional<at::Tensor>& compressed_cache,
    const std::optional<at::Tensor>& selection,
    int64_t sequences,
    int64_t window_size,
    double softmax_scale) {
  TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1 &&
                  kv.device() == q.device() && window_pool.device() == q.device(),
              "GaudiRT dsv4_sparse_attn: tensors must be on the same PrivateUse1 device");
  const int64_t tokens = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  if (tokens == 0) return at::empty_like(q);

  const bool has_comp = (compressed_cache.has_value() && selection.has_value());
  TORCH_CHECK(compressed_cache.has_value() == selection.has_value(),
              "GaudiRT dsv4_sparse_attn: compressed_cache and selection must both be set or both None");

  const uint64_t t_bucket = next_token_bucket(tokens);
  const auto q_pad = pad_rows_copy(q, t_bucket);
  const auto kv_pad = pad_rows_copy(kv, t_bucket);
  const auto slot_pad = ensure_i32_device(seq_slot, t_bucket, -1);
  const auto pos_pad = ensure_i32_device(positions, t_bucket, 0);
  const auto fpos_pad = ensure_i32_device(first_pos, t_bucket, 0);
  const auto sink_c = sink.is_contiguous() ? sink : sink.contiguous();
  at::Tensor sel_pad;
  uint64_t comp_rows = 0;
  uint64_t comp_keys = 0;
  if (has_comp) {
    sel_pad = ensure_i32_device(*selection, t_bucket, -1);
    comp_rows = static_cast<uint64_t>(compressed_cache->size(0));
    comp_keys = static_cast<uint64_t>(sel_pad.size(1));
  }

  const uint64_t u_seq = static_cast<uint64_t>(sequences);
  const uint64_t u_win = static_cast<uint64_t>(window_size);
  const uint64_t pool_rows = static_cast<uint64_t>(window_pool.size(0));
  const uint64_t step_base = u_seq * u_win;
  TORCH_CHECK(window_pool.is_contiguous() &&
                  static_cast<uint64_t>(window_pool.size(1)) == static_cast<uint64_t>(head_dim) &&
                  pool_rows >= step_base + t_bucket,
              "GaudiRT dsv4_sparse_attn: window_pool rows (", pool_rows,
              ") too small for sequences*window_size + t_bucket (", step_base + t_bucket, ")");

  auto ctx = current();
  auto out = at::empty({static_cast<int64_t>(t_bucket), num_heads, head_dim}, q_pad.options());
  const float scale_f = static_cast<float>(softmax_scale);
  const size_t io_count = has_comp ? 11u : 9u;
  const std::string sig = "dsv4_sparse_attn_v1:" + std::to_string(t_bucket) + ":" +
      std::to_string(num_heads) + ":" + std::to_string(head_dim) + ":" +
      std::to_string(u_seq) + ":" + std::to_string(u_win) + ":" + std::to_string(pool_rows) +
      ":" + std::to_string(comp_rows) + ":" + std::to_string(comp_keys) + ":" +
      std::to_string(float_bits(scale_f));

  const uint64_t pool_addr = dev_addr(window_pool, *ctx);
  std::vector<uint64_t> addrs{
      dev_addr(q_pad, *ctx), dev_addr(kv_pad, *ctx), dev_addr(slot_pad, *ctx),
      dev_addr(pos_pad, *ctx), dev_addr(fpos_pad, *ctx), dev_addr(sink_c, *ctx),
      pool_addr, pool_addr, dev_addr(out, *ctx),
  };
  if (has_comp) {
    addrs.push_back(dev_addr(*compressed_cache, *ctx));
    addrs.push_back(dev_addr(sel_pad, *ctx));
  }
  run_cold(*ctx, "cold_dsv4_attn_", sig, io_count,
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

        synTensor t_comp = nullptr;
        synTensor t_sel = nullptr;
        if (has_comp) {
          t_comp = b.tensor(syn_type_bf16, {u_d, comp_rows}, slot++);
          t_sel = b.tensor(syn_type_int32, {comp_keys, t_bucket}, slot++);
        }

        Dsv4SparseAttnEmitArgs args{};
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
        emit_dsv4_sparse_attn(b, args, t_q, t_kv, t_ss, t_pos, t_fpos,
                              t_sink, t_pool, t_comp, t_sel, t_out);
      },
      addrs, "dsv4_sparse_attn");
  return (static_cast<uint64_t>(tokens) == t_bucket) ? out : out.narrow(0, 0, tokens);
}

}  // namespace gaudirt::generic
