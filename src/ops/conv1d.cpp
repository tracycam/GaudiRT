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

TpcLaunchParams make_conv1d_launch(uint32_t dim, uint32_t batch_size) {
  const uint32_t n_ch_blocks = div_ceil(dim, 128u);
  if ((dim % 128u) == 0u) {
    return make_2d_tile_launch(n_ch_blocks, batch_size);
  }
  // When dim is not 256B-aligned (128 BF16), keep all channel blocks of a sequence
  // inside one TPC box so no slot's conv_state is split across cores.
  TpcLaunchParams lp = make_2d_tile_launch(1u, batch_size);
  lp.grid[0] = n_ch_blocks;
  lp.box[0] = n_ch_blocks;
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
      : TensorDesc::read(weight, cfg.weight_dtype, {1u, 1u});

  TpcLaunchParams lp = make_conv1d_launch(cfg.dim, batch_size);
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
                                     {cfg.dim, cfg.state_len, cfg.num_slots}),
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
      : TensorDesc::read(weight, cfg.weight_dtype, {1u, 1u});

  TpcLaunchParams lp = make_conv1d_launch(cfg.dim, batch_size);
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
                                     {cfg.dim, cfg.state_len, cfg.num_slots}),
              TensorDesc::write(out, DType::BF16, {cfg.dim, batch_size})},
             lp);
}

}  // namespace gaudirt::ops
