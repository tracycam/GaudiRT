// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "ops_internal.hpp"

#include <stdexcept>
#include <string>

namespace gaudirt::ops {

using detail::AddrSpan;
using detail::check_tpc_dim_i32;
using detail::checked_mul_u64;
using detail::div_ceil;
using detail::has_addr;
using detail::make_2d_read_desc;
using detail::make_2d_tile_launch;
using detail::reject_same_domain_overlap;

namespace {

void validate_conv1d_config(const CausalConv1dConfig& cfg, const char* where) {
  check_tpc_dim_i32(cfg.dim, where, "dim");
  if (cfg.width < 2u || cfg.width > 16u) {
    throw std::invalid_argument(std::string(where) + ": width must be in [2, 16]");
  }
  if (cfg.state_len < cfg.width - 1u || cfg.state_len > 64u) {
    throw std::invalid_argument(std::string(where) +
                                ": state_len must be in [width - 1, 64]");
  }
  check_tpc_dim_i32(cfg.state_len, where, "state_len");
  check_tpc_dim_i32(cfg.num_slots, where, "num_slots");
  if (cfg.weight_dtype != DType::FP32 && cfg.weight_dtype != DType::BF16) {
    throw std::invalid_argument(std::string(where) +
                                ": weight_dtype must be FP32 or BF16");
  }
}

TpcLaunchParams make_conv1d_launch(uint32_t dim, uint32_t batch_size,
                                   uint32_t batch_mult, bool base_aligned) {
  const uint32_t n_ch_blocks = div_ceil(dim, 128u);
  if ((dim % 128u) == 0u && base_aligned) {
    return make_2d_tile_launch(n_ch_blocks, batch_size);
  }
  TpcLaunchParams lp{};
  lp.grid = {n_ch_blocks, batch_size, 1u, 1u, 1u};
  if (!base_aligned || batch_mult == 0u) {
    lp.box = {n_ch_blocks, batch_size, 1u, 1u, 1u};
    return lp;
  }
  const TpcLaunchParams row_lp =
      detail::make_aligned_row_launch(batch_size, batch_mult, /*base_aligned=*/true);
  lp.box = {n_ch_blocks, row_lp.box[0], 1u, 1u, 1u};
  return lp;
}

}  // namespace

void causal_conv1d_prefill(Stream& stream, KernelCache& cache,
                           const CausalConv1dConfig& cfg,
                           AddrRef x, AddrRef weight, AddrRef bias,
                           AddrRef query_start_loc, AddrRef cache_indices,
                           AddrRef has_initial_state,
                           AddrRef conv_state, AddrRef out,
                           uint32_t num_tokens, uint32_t batch_size,
                           uint32_t x_row_stride) {
  validate_conv1d_config(cfg, "causal_conv1d_prefill");
  check_tpc_dim_i32(num_tokens, "causal_conv1d_prefill", "num_tokens");
  check_tpc_dim_i32(batch_size, "causal_conv1d_prefill", "batch_size");
  if (!has_addr(x) || !has_addr(weight) || !has_addr(query_start_loc) ||
      !has_addr(cache_indices) || !has_addr(has_initial_state) ||
      !has_addr(conv_state) || !has_addr(out)) {
    throw std::invalid_argument("causal_conv1d_prefill: null device address");
  }
  const bool has_bias = has_addr(bias);
  const char* where = "causal_conv1d_prefill";
  const TensorDesc x_desc =
      make_2d_read_desc(x, DType::BF16, cfg.dim, num_tokens, x_row_stride, where, "x_row_stride");
  const uint64_t w_esz = static_cast<uint64_t>(dtype_size(cfg.weight_dtype));
  const uint64_t x_bytes = static_cast<uint64_t>(x_desc.byte_span());
  const uint64_t out_bytes = checked_mul_u64(checked_mul_u64(num_tokens, cfg.dim, where), 2ull, where);
  const uint64_t w_bytes = checked_mul_u64(checked_mul_u64(cfg.width, cfg.dim, where), w_esz, where);
  const uint64_t b_bytes = has_bias ? checked_mul_u64(cfg.dim, w_esz, where) : 0ull;
  const uint64_t qsl_bytes = checked_mul_u64(static_cast<uint64_t>(batch_size) + 1ull, 4ull, where);
  const uint64_t b_i32_bytes = checked_mul_u64(batch_size, 4ull, where);
  const uint64_t st_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(cfg.num_slots, cfg.state_len, where), cfg.dim, where),
      2ull, where);

  const AddrSpan s_out{"out", out, out_bytes};
  const AddrSpan s_state{"conv_state", conv_state, st_bytes};
  const AddrSpan reads[] = {
      {"x", x, x_bytes},
      {"weight", weight, w_bytes},
      {"bias", bias, b_bytes},
      {"query_start_loc", query_start_loc, qsl_bytes},
      {"cache_indices", cache_indices, b_i32_bytes},
      {"has_initial_state", has_initial_state, b_i32_bytes},
  };
  reject_same_domain_overlap(s_out, s_state, where);
  for (const AddrSpan& r : reads) {
    reject_same_domain_overlap(s_out, r, where);
    reject_same_domain_overlap(s_state, r, where);
  }

  const TpcKernel& kern = cache.load_aot(
      cfg.weight_dtype == DType::BF16 ? "conv1d/causal_conv1d_prefill_wbf16"
                                      : "conv1d/causal_conv1d_prefill_wf32");
  const TensorDesc bias_desc = has_bias
      ? TensorDesc::read(bias, cfg.weight_dtype, {cfg.dim, 1u})
      : TensorDesc::read(weight, cfg.weight_dtype, {1u, 1u}).with_accessed_bytes(0ull);

  const bool base_aligned =
      stream.try_require_aligned(out, 256u) && stream.try_require_aligned(conv_state, 256u);
  // Prefill has variable query_start_loc[b] and dynamic cache_indices[b]: when dim % 128 != 0,
  // sequence boundaries can fall mid-cacheline, so serialize onto 1 core (batch_mult = 0).
  TpcLaunchParams lp = make_conv1d_launch(cfg.dim, batch_size, /*batch_mult=*/0u, base_aligned);
  lp.srfs = {
      SrfArg(has_bias ? 1u : 0u),
      SrfArg(cfg.apply_silu ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
  };
  stream.tpc(kern,
             {x_desc,
              TensorDesc::read(weight, cfg.weight_dtype, {cfg.dim, cfg.width}),
              bias_desc,
              TensorDesc::read(query_start_loc, DType::INT32, {batch_size + 1u}),
              TensorDesc::read(cache_indices, DType::INT32, {batch_size}),
              TensorDesc::read(has_initial_state, DType::INT32, {batch_size}),
              TensorDesc::read_write(conv_state, DType::BF16,
                                     {cfg.dim, cfg.state_len, cfg.num_slots})
                  .with_dynamic_unknown_bytes(),
              TensorDesc::write(out, DType::BF16, {cfg.dim, num_tokens})},
             lp);
}

void causal_conv1d_update(Stream& stream, KernelCache& cache,
                          const CausalConv1dConfig& cfg,
                          AddrRef x, AddrRef weight, AddrRef bias,
                          AddrRef state_indices,
                          AddrRef conv_state, AddrRef out,
                          uint32_t batch_size,
                          uint32_t x_row_stride) {
  validate_conv1d_config(cfg, "causal_conv1d_update");
  check_tpc_dim_i32(batch_size, "causal_conv1d_update", "batch_size");
  if (!has_addr(x) || !has_addr(weight) || !has_addr(state_indices) ||
      !has_addr(conv_state) || !has_addr(out)) {
    throw std::invalid_argument("causal_conv1d_update: null device address");
  }
  const bool has_bias = has_addr(bias);
  const char* where = "causal_conv1d_update";
  const TensorDesc x_desc =
      make_2d_read_desc(x, DType::BF16, cfg.dim, batch_size, x_row_stride, where, "x_row_stride");
  const uint64_t w_esz = static_cast<uint64_t>(dtype_size(cfg.weight_dtype));
  const uint64_t x_bytes = static_cast<uint64_t>(x_desc.byte_span());
  const uint64_t out_bytes = checked_mul_u64(checked_mul_u64(batch_size, cfg.dim, where), 2ull, where);
  const uint64_t w_bytes = checked_mul_u64(checked_mul_u64(cfg.width, cfg.dim, where), w_esz, where);
  const uint64_t b_bytes = has_bias ? checked_mul_u64(cfg.dim, w_esz, where) : 0ull;
  const uint64_t idx_bytes = checked_mul_u64(batch_size, 4ull, where);
  const uint64_t st_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(cfg.num_slots, cfg.state_len, where), cfg.dim, where),
      2ull, where);

  const AddrSpan s_out{"out", out, out_bytes};
  const AddrSpan s_state{"conv_state", conv_state, st_bytes};
  const AddrSpan reads[] = {
      {"x", x, x_bytes},
      {"weight", weight, w_bytes},
      {"bias", bias, b_bytes},
      {"state_indices", state_indices, idx_bytes},
  };
  reject_same_domain_overlap(s_out, s_state, where);
  for (const AddrSpan& r : reads) {
    reject_same_domain_overlap(s_out, r, where);
    reject_same_domain_overlap(s_state, r, where);
  }

  const TpcKernel& kern = cache.load_aot(
      cfg.weight_dtype == DType::BF16 ? "conv1d/causal_conv1d_update_wbf16"
                                      : "conv1d/causal_conv1d_update_wf32");
  const TensorDesc bias_desc = has_bias
      ? TensorDesc::read(bias, cfg.weight_dtype, {cfg.dim, 1u})
      : TensorDesc::read(weight, cfg.weight_dtype, {1u, 1u}).with_accessed_bytes(0ull);

  const bool base_aligned =
      stream.try_require_aligned(out, 256u) && stream.try_require_aligned(conv_state, 256u);
  // Dynamic state_indices[b] require 256B-aligned conv_state slots when dim % 128 != 0.
  const uint64_t slot_bytes = static_cast<uint64_t>(cfg.state_len) * cfg.dim * 2ull;
  const uint32_t batch_mult = ((slot_bytes % 256ull) == 0ull)
      ? detail::cacheline_row_mult_for_stride(static_cast<uint64_t>(cfg.dim) * 2ull)
      : 0u;
  TpcLaunchParams lp = make_conv1d_launch(cfg.dim, batch_size, batch_mult, base_aligned);
  lp.srfs = {
      SrfArg(has_bias ? 1u : 0u),
      SrfArg(cfg.apply_silu ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
  };
  stream.tpc(kern,
             {x_desc,
              TensorDesc::read(weight, cfg.weight_dtype, {cfg.dim, cfg.width}),
              bias_desc,
              TensorDesc::read(state_indices, DType::INT32, {batch_size}),
              TensorDesc::read_write(conv_state, DType::BF16,
                                     {cfg.dim, cfg.state_len, cfg.num_slots})
                  .with_dynamic_unknown_bytes(),
              TensorDesc::write(out, DType::BF16, {cfg.dim, batch_size})},
             lp);
}

void causal_conv1d_verify(Stream& stream, KernelCache& cache,
                          const CausalConv1dConfig& cfg,
                          AddrRef x, AddrRef weight, AddrRef bias,
                          AddrRef state_indices,
                          AddrRef conv_state, AddrRef inter_conv,
                          AddrRef out, AddrRef parent_idx,
                          uint32_t batch_size, uint32_t draft_tokens,
                          uint32_t inter_slots,
                          uint32_t x_row_stride) {
  const char* where = "causal_conv1d_verify";
  validate_conv1d_config(cfg, where);
  check_tpc_dim_i32(batch_size, where, "batch_size");
  check_tpc_dim_i32(draft_tokens, where, "draft_tokens");
  check_tpc_dim_i32(inter_slots, where, "inter_slots");
  if (batch_size > inter_slots) {
    throw std::invalid_argument("causal_conv1d_verify: batch_size exceeds inter_slots");
  }
  const uint64_t num_tokens64 = checked_mul_u64(batch_size, draft_tokens, where);
  const uint64_t inter_flat64 = checked_mul_u64(inter_slots, draft_tokens, where);
  check_tpc_dim_i32(num_tokens64, where, "batch_size * draft_tokens");
  check_tpc_dim_i32(inter_flat64, where, "inter_slots * draft_tokens");
  const uint32_t num_tokens = static_cast<uint32_t>(num_tokens64);
  const uint32_t inter_flat = static_cast<uint32_t>(inter_flat64);

  if (!has_addr(x) || !has_addr(weight) || !has_addr(state_indices) ||
      !has_addr(conv_state) || !has_addr(inter_conv) || !has_addr(out)) {
    throw std::invalid_argument("causal_conv1d_verify: null device address");
  }
  const bool has_bias = has_addr(bias);
  const bool has_parent = has_addr(parent_idx);
  const TensorDesc x_desc =
      make_2d_read_desc(x, DType::BF16, cfg.dim, num_tokens, x_row_stride, where, "x_row_stride");
  const uint64_t w_esz = static_cast<uint64_t>(dtype_size(cfg.weight_dtype));
  const uint64_t x_bytes = static_cast<uint64_t>(x_desc.byte_span());
  const uint64_t out_bytes = checked_mul_u64(checked_mul_u64(num_tokens, cfg.dim, where), 2ull, where);
  const uint64_t w_bytes = checked_mul_u64(checked_mul_u64(cfg.width, cfg.dim, where), w_esz, where);
  const uint64_t b_bytes = has_bias ? checked_mul_u64(cfg.dim, w_esz, where) : 0ull;
  const uint64_t idx_bytes = checked_mul_u64(batch_size, 4ull, where);
  const uint64_t st_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(cfg.num_slots, cfg.state_len, where), cfg.dim, where),
      2ull, where);
  const uint64_t inter_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(inter_flat, cfg.state_len, where), cfg.dim, where),
      2ull, where);
  const uint64_t par_bytes = has_parent ? checked_mul_u64(num_tokens, 4ull, where) : 0ull;

  const AddrSpan s_out{"out", out, out_bytes};
  const AddrSpan s_inter{"inter_conv", inter_conv, inter_bytes};
  const AddrSpan reads[] = {
      {"x", x, x_bytes},
      {"weight", weight, w_bytes},
      {"bias", bias, b_bytes},
      {"state_indices", state_indices, idx_bytes},
      {"conv_state", conv_state, st_bytes},
      {"parent_idx", parent_idx, par_bytes},
  };
  reject_same_domain_overlap(s_out, s_inter, where);
  for (const AddrSpan& r : reads) {
    reject_same_domain_overlap(s_out, r, where);
    reject_same_domain_overlap(s_inter, r, where);
  }

  const TpcKernel& kern = cache.load_aot(
      cfg.weight_dtype == DType::BF16 ? "conv1d/causal_conv1d_verify_wbf16"
                                      : "conv1d/causal_conv1d_verify_wf32");
  const TensorDesc bias_desc = has_bias
      ? TensorDesc::read(bias, cfg.weight_dtype, {cfg.dim, 1u})
      : TensorDesc::read(weight, cfg.weight_dtype, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc par_desc = has_parent
      ? TensorDesc::read(parent_idx, DType::INT32, {draft_tokens, batch_size})
      : TensorDesc::read(state_indices, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc inter_desc =
      TensorDesc::write(inter_conv, DType::BF16, {cfg.dim, cfg.state_len, inter_flat})
          .with_dynamic_unknown_bytes();

  const bool base_aligned =
      stream.try_require_aligned(out, 256u) && stream.try_require_aligned(inter_conv, 256u);
  const uint64_t out_b_bytes = static_cast<uint64_t>(draft_tokens) * cfg.dim * 2ull;
  const uint64_t inter_b_bytes = out_b_bytes * cfg.state_len;
  const uint32_t batch_mult = std::lcm(
      detail::cacheline_row_mult_for_stride(out_b_bytes),
      detail::cacheline_row_mult_for_stride(inter_b_bytes));
  TpcLaunchParams lp = make_conv1d_launch(cfg.dim, batch_size, batch_mult, base_aligned);
  lp.srfs = {
      SrfArg(has_bias ? 1u : 0u),
      SrfArg(cfg.apply_silu ? 1u : 0u),
      SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
      SrfArg(draft_tokens),
      SrfArg(has_parent ? 1u : 0u),
  };
  stream.tpc(kern,
             {x_desc,
              TensorDesc::read(weight, cfg.weight_dtype, {cfg.dim, cfg.width}),
              bias_desc,
              TensorDesc::read(state_indices, DType::INT32, {batch_size}),
              TensorDesc::read(conv_state, DType::BF16,
                               {cfg.dim, cfg.state_len, cfg.num_slots})
                  .with_dynamic_unknown_bytes(),
              inter_desc,
              TensorDesc::write(out, DType::BF16, {cfg.dim, num_tokens}),
              par_desc},
             lp);
}

}  // namespace gaudirt::ops
