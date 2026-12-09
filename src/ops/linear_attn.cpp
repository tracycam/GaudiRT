// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "ops_internal.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gaudirt::ops {

using detail::check_tpc_dim_i32;
using detail::has_addr;
using detail::make_row_launch;
using detail::same_addr;

namespace {

void validate_delta_config(const DeltaRuleConfig& cfg, const char* where) {
  check_tpc_dim_i32(cfg.num_k_heads, where, "num_k_heads");
  check_tpc_dim_i32(cfg.num_v_heads, where, "num_v_heads");
  if ((cfg.num_v_heads % cfg.num_k_heads) != 0u) {
    throw std::invalid_argument(std::string(where) +
                                ": num_v_heads must be a multiple of num_k_heads");
  }
  if (cfg.head_k_dim == 0u || cfg.head_k_dim > 128u) {
    throw std::invalid_argument(std::string(where) +
                                ": head_k_dim must be in [1, 128]");
  }
  check_tpc_dim_i32(cfg.head_v_dim, where, "head_v_dim");
  check_tpc_dim_i32(cfg.num_slots, where, "num_slots");
  if (cfg.state_dtype != DType::FP32 && cfg.state_dtype != DType::BF16) {
    throw std::invalid_argument(std::string(where) +
                                ": state_dtype must be FP32 or BF16");
  }
  if (cfg.q_scale.has_value() && !std::isfinite(*cfg.q_scale)) {
    throw std::invalid_argument(std::string(where) + ": q_scale must be finite");
  }
}

const char* delta_recurrent_kernel_name(DeltaDecayMode mode, DType state_dtype) {
  const bool perkey = (mode == DeltaDecayMode::PerKey);
  const bool bf16 = (state_dtype == DType::BF16);
  if (perkey) {
    return bf16 ? "linear_attn/delta_rule_perkey_bf16"
                : "linear_attn/delta_rule_perkey_f32";
  }
  return bf16 ? "linear_attn/delta_rule_scalar_bf16"
              : "linear_attn/delta_rule_scalar_f32";
}

}  // namespace

void delta_rule_recurrent(Stream& stream, KernelCache& cache,
                          const DeltaRuleConfig& cfg,
                          AddrRef q, AddrRef k, AddrRef v,
                          AddrRef log_decay, AddrRef beta,
                          AddrRef query_start_loc, AddrRef cache_indices,
                          AddrRef has_initial_state,
                          AddrRef ssm_state, AddrRef out,
                          uint32_t num_tokens, uint32_t batch_size) {
  validate_delta_config(cfg, "delta_rule_recurrent");
  check_tpc_dim_i32(num_tokens, "delta_rule_recurrent", "num_tokens");
  check_tpc_dim_i32(batch_size, "delta_rule_recurrent", "batch_size");
  if (!has_addr(q) || !has_addr(k) || !has_addr(v) || !has_addr(log_decay) ||
      !has_addr(beta) || !has_addr(query_start_loc) || !has_addr(cache_indices) ||
      !has_addr(has_initial_state) || !has_addr(ssm_state) || !has_addr(out)) {
    throw std::invalid_argument("delta_rule_recurrent: null device address");
  }
  if (same_addr(v, out) || same_addr(q, out) || same_addr(k, out)) {
    throw std::invalid_argument("delta_rule_recurrent: q/k/v and out must not alias");
  }

  const float eff_q_scale = cfg.q_scale.has_value()
      ? *cfg.q_scale
      : (1.0f / std::sqrt(static_cast<float>(cfg.head_k_dim)));

  // Split V into 128-row (256B-aligned) tiles only when V is a multiple of 128 so
  // no two cores share a 256B cacheline on `out`.
  const uint32_t v_blocks = ((cfg.head_v_dim % 128u) == 0u) ? (cfg.head_v_dim / 128u) : 1u;
  const uint64_t total_work64 =
      static_cast<uint64_t>(batch_size) * cfg.num_v_heads * v_blocks;
  check_tpc_dim_i32(total_work64, "delta_rule_recurrent", "total_work");

  const TensorDesc decay_desc = (cfg.decay_mode == DeltaDecayMode::PerKey)
      ? TensorDesc::read(log_decay, DType::FP32, {cfg.head_k_dim, cfg.num_v_heads, num_tokens})
      : TensorDesc::read(log_decay, DType::FP32, {cfg.num_v_heads, num_tokens});

  const TpcKernel& kern = cache.load_aot(
      delta_recurrent_kernel_name(cfg.decay_mode, cfg.state_dtype));

  TpcLaunchParams lp = make_row_launch(static_cast<uint32_t>(total_work64));
  lp.srfs = {
      SrfArg(cfg.l2_norm_qk ? 1u : 0u),
      SrfArg::f32(eff_q_scale),
      SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
      SrfArg(v_blocks),
  };
  stream.tpc(kern,
             {TensorDesc::read(q, DType::BF16, {cfg.head_k_dim, cfg.num_k_heads, num_tokens}),
              TensorDesc::read(k, DType::BF16, {cfg.head_k_dim, cfg.num_k_heads, num_tokens}),
              TensorDesc::read(v, DType::BF16, {cfg.head_v_dim, cfg.num_v_heads, num_tokens}),
              decay_desc,
              TensorDesc::read(beta, DType::FP32, {cfg.num_v_heads, num_tokens}),
              TensorDesc::read(query_start_loc, DType::INT32, {batch_size + 1u}),
              TensorDesc::read(cache_indices, DType::INT32, {batch_size}),
              TensorDesc::read(has_initial_state, DType::INT32, {batch_size}),
              TensorDesc::read_write(ssm_state, cfg.state_dtype,
                                     {cfg.head_k_dim, cfg.head_v_dim, cfg.num_v_heads, cfg.num_slots}),
              TensorDesc::write(out, DType::BF16, {cfg.head_v_dim, cfg.num_v_heads, num_tokens})},
             lp);
}

}  // namespace gaudirt::ops
