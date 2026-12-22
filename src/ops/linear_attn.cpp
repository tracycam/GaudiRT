// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/ops.hpp"
#include "ops_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gaudirt::ops {

using detail::AddrSpan;
using detail::check_capture_op_budget;
using detail::check_tpc_dim_i32;
using detail::checked_mul_u64;
using detail::div_ceil;
using detail::dtype_tag;
using detail::get_cached_spec;
using detail::has_addr;
using detail::make_2d_read_desc;
using detail::make_3d_read_desc;
using detail::make_row_launch;
using detail::reject_same_domain_overlap;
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

struct DeltaOperandSpans {
  AddrSpan s_out;
  AddrSpan s_state;
  AddrSpan reads[8];
};

DeltaOperandSpans build_delta_spans(const DeltaRuleConfig& cfg,
                                    AddrRef q, AddrRef k, AddrRef v,
                                    uint64_t q_bytes, uint64_t k_bytes, uint64_t v_bytes,
                                    AddrRef log_decay, AddrRef beta,
                                    AddrRef query_start_loc, AddrRef cache_indices,
                                    AddrRef has_initial_state,
                                    AddrRef ssm_state, AddrRef out,
                                    uint32_t num_tokens, uint32_t batch_size,
                                    const char* where) {
  const uint64_t vo_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(num_tokens, cfg.num_v_heads, where), cfg.head_v_dim, where),
      2ull, where);
  const uint64_t thv = checked_mul_u64(num_tokens, cfg.num_v_heads, where);
  const uint64_t dec_bytes = (cfg.decay_mode == DeltaDecayMode::PerKey)
      ? checked_mul_u64(checked_mul_u64(thv, cfg.head_k_dim, where), 4ull, where)
      : checked_mul_u64(thv, 4ull, where);
  const uint64_t bet_bytes = checked_mul_u64(thv, 4ull, where);
  const uint64_t qsl_bytes = checked_mul_u64(static_cast<uint64_t>(batch_size) + 1ull, 4ull, where);
  const uint64_t b_i32_bytes = checked_mul_u64(batch_size, 4ull, where);
  const uint64_t st_bytes = checked_mul_u64(
      checked_mul_u64(
          checked_mul_u64(checked_mul_u64(cfg.num_slots, cfg.num_v_heads, where),
                          cfg.head_v_dim, where),
          cfg.head_k_dim, where),
      static_cast<uint64_t>(dtype_size(cfg.state_dtype)), where);

  return DeltaOperandSpans{
      {"out", out, vo_bytes},
      {"ssm_state", ssm_state, st_bytes},
      {
          {"q", q, q_bytes},
          {"k", k, k_bytes},
          {"v", v, v_bytes},
          {"log_decay", log_decay, dec_bytes},
          {"beta", beta, bet_bytes},
          {"query_start_loc", query_start_loc, qsl_bytes},
          {"cache_indices", cache_indices, b_i32_bytes},
          {"has_initial_state", has_initial_state, b_i32_bytes},
      },
  };
}

void validate_delta_same_domain(const DeltaOperandSpans& sp, const char* where) {
  reject_same_domain_overlap(sp.s_out, sp.s_state, where);
  for (const AddrSpan& r : sp.reads) {
    reject_same_domain_overlap(sp.s_out, r, where);
    reject_same_domain_overlap(sp.s_state, r, where);
  }
}

void register_delta_capture_disjoint(Stream& stream, const DeltaOperandSpans& sp) {
  if (!stream.is_capturing()) return;
  stream.require_disjoint(sp.s_out.addr, static_cast<size_t>(sp.s_out.bytes),
                          sp.s_state.addr, static_cast<size_t>(sp.s_state.bytes));
  for (const AddrSpan& r : sp.reads) {
    stream.require_disjoint(sp.s_out.addr, static_cast<size_t>(sp.s_out.bytes),
                            r.addr, static_cast<size_t>(r.bytes));
    stream.require_disjoint(sp.s_state.addr, static_cast<size_t>(sp.s_state.bytes),
                            r.addr, static_cast<size_t>(r.bytes));
  }
}

}  // namespace

void delta_rule_prepare_gates(Stream& stream, KernelCache& cache,
                              AddrRef a_raw, AddrRef b_raw,
                              AddrRef a_log, AddrRef dt_bias,
                              AddrRef out_log_decay, AddrRef out_beta,
                              uint32_t num_tokens, uint32_t num_v_heads,
                              DType raw_dtype, DType param_dtype,
                              uint32_t a_row_stride, uint32_t b_row_stride) {
  const char* where = "delta_rule_prepare_gates";
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(num_v_heads, where, "num_v_heads");
  if ((raw_dtype != DType::FP32 && raw_dtype != DType::BF16) ||
      (param_dtype != DType::FP32 && param_dtype != DType::BF16)) {
    throw std::invalid_argument(
        "delta_rule_prepare_gates: raw_dtype and param_dtype must be FP32 or BF16");
  }
  const std::string key =
      "delta_prepare_gates_" + dtype_tag(raw_dtype) + "_" + dtype_tag(param_dtype);
  const auto& spec = get_cached_spec(key, [&]() {
    PointwiseBuilder pb(key);
    Val a = pb.input(raw_dtype, Broadcast::Full2D);
    Val b = pb.input(raw_dtype, Broadcast::Full2D);
    Val alog = pb.input(param_dtype, Broadcast::ColVec);
    Val dtb = pb.input(param_dtype, Broadcast::ColVec);
    Val log_decay = pb.mul(pb.neg(pb.exp(alog)), pb.softplus(pb.add(a, dtb)));
    Val beta = pb.sigmoid(b);
    pb.output(log_decay, DType::FP32);
    pb.output(beta, DType::FP32);
    return pb.build();
  });
  if (a_row_stride == 0u && b_row_stride == 0u) {
    launch_pointwise(stream, cache, spec,
                     {a_raw, b_raw, a_log, dt_bias},
                     {out_log_decay, out_beta},
                     num_tokens, num_v_heads);
    return;
  }
  if (!has_addr(a_raw) || !has_addr(b_raw) || !has_addr(a_log) ||
      !has_addr(dt_bias) || !has_addr(out_log_decay) || !has_addr(out_beta)) {
    throw std::invalid_argument("delta_rule_prepare_gates: null device address");
  }
  const TensorDesc a_desc =
      make_2d_read_desc(a_raw, raw_dtype, num_v_heads, num_tokens, a_row_stride, where, "a_row_stride");
  const TensorDesc b_desc =
      make_2d_read_desc(b_raw, raw_dtype, num_v_heads, num_tokens, b_row_stride, where, "b_row_stride");
  const TensorDesc alog_desc = TensorDesc::read(a_log, param_dtype, {num_v_heads});
  const TensorDesc dtb_desc = TensorDesc::read(dt_bias, param_dtype, {num_v_heads});
  const uint64_t out_bytes =
      checked_mul_u64(checked_mul_u64(num_tokens, num_v_heads, where), 4ull, where);
  const AddrSpan s_ld{"out_log_decay", out_log_decay, out_bytes};
  const AddrSpan s_bt{"out_beta", out_beta, out_bytes};
  reject_same_domain_overlap(s_ld, s_bt, where);
  const bool a_contig = (a_desc.strides[1] == num_v_heads || num_tokens == 1u);
  const bool b_contig = (b_desc.strides[1] == num_v_heads || num_tokens == 1u);
  const AddrSpan s_a{"a_raw", a_raw, a_desc.byte_span()};
  const AddrSpan s_b{"b_raw", b_raw, b_desc.byte_span()};
  const AddrSpan s_alog{"a_log", a_log, alog_desc.byte_span()};
  const AddrSpan s_dtb{"dt_bias", dt_bias, dtb_desc.byte_span()};
  auto resolve_out_access = [&](const AddrSpan& sout) -> Access {
    reject_same_domain_overlap(sout, s_alog, where);
    reject_same_domain_overlap(sout, s_dtb, where);
    Access acc = Access::Write;
    const auto check_in = [&](const AddrSpan& sin, bool contig) {
      bool exact = false;
      if (!detail::same_domain_ranges_overlap(sout.addr, sout.bytes, sin.addr, sin.bytes, &exact)) {
        return;
      }
      if (!(exact && contig && raw_dtype == DType::FP32)) {
        throw std::invalid_argument(
            "delta_rule_prepare_gates: unsafe output/input aliasing with strided or mismatched dtype");
      }
      acc = Access::ReadWrite;
    };
    check_in(s_a, a_contig);
    check_in(s_b, b_contig);
    return acc;
  };
  const Access ld_acc = resolve_out_access(s_ld);
  const Access bt_acc = resolve_out_access(s_bt);
  launch_pointwise(stream, cache, spec,
                   {a_desc, b_desc, alog_desc, dtb_desc},
                   {TensorDesc::contiguous(out_log_decay, DType::FP32, ld_acc, {num_v_heads, num_tokens}),
                    TensorDesc::contiguous(out_beta, DType::FP32, bt_acc, {num_v_heads, num_tokens})},
                   num_tokens, num_v_heads);
}

void delta_rule_recurrent(Stream& stream, KernelCache& cache,
                          const DeltaRuleConfig& cfg,
                          AddrRef q, AddrRef k, AddrRef v,
                          AddrRef log_decay, AddrRef beta,
                          AddrRef query_start_loc, AddrRef cache_indices,
                          AddrRef has_initial_state,
                          AddrRef ssm_state, AddrRef out,
                          uint32_t num_tokens, uint32_t batch_size,
                          uint32_t q_tok_stride, uint32_t k_tok_stride,
                          uint32_t v_tok_stride) {
  const char* where = "delta_rule_recurrent";
  validate_delta_config(cfg, where);
  check_tpc_dim_i32(num_tokens, where, "num_tokens");
  check_tpc_dim_i32(batch_size, where, "batch_size");
  if (!has_addr(q) || !has_addr(k) || !has_addr(v) || !has_addr(log_decay) ||
      !has_addr(beta) || !has_addr(query_start_loc) || !has_addr(cache_indices) ||
      !has_addr(has_initial_state) || !has_addr(ssm_state) || !has_addr(out)) {
    throw std::invalid_argument("delta_rule_recurrent: null device address");
  }
  const TensorDesc d_q = make_3d_read_desc(
      q, DType::BF16, cfg.head_k_dim, cfg.num_k_heads, num_tokens, q_tok_stride, where, "q_tok_stride");
  const TensorDesc d_k = make_3d_read_desc(
      k, DType::BF16, cfg.head_k_dim, cfg.num_k_heads, num_tokens, k_tok_stride, where, "k_tok_stride");
  const TensorDesc d_v = make_3d_read_desc(
      v, DType::BF16, cfg.head_v_dim, cfg.num_v_heads, num_tokens, v_tok_stride, where, "v_tok_stride");
  const DeltaOperandSpans spans = build_delta_spans(
      cfg, q, k, v, d_q.byte_span(), d_k.byte_span(), d_v.byte_span(),
      log_decay, beta, query_start_loc, cache_indices, has_initial_state,
      ssm_state, out, num_tokens, batch_size, where);
  validate_delta_same_domain(spans, where);

  const float eff_q_scale = cfg.q_scale.has_value()
      ? *cfg.q_scale
      : (1.0f / std::sqrt(static_cast<float>(cfg.head_k_dim)));

  // Split V into 128-row (256B-aligned) tiles only when V is a multiple of 128 so
  // no two cores share a 256B cacheline on `out`.
  const uint32_t v_blocks = ((cfg.head_v_dim % 128u) == 0u) ? (cfg.head_v_dim / 128u) : 1u;
  const uint64_t total_work64 =
      static_cast<uint64_t>(batch_size) * cfg.num_v_heads * v_blocks;
  check_tpc_dim_i32(total_work64, where, "total_work");

  const TensorDesc decay_desc = (cfg.decay_mode == DeltaDecayMode::PerKey)
      ? TensorDesc::read(log_decay, DType::FP32, {cfg.head_k_dim, cfg.num_v_heads, num_tokens})
      : TensorDesc::read(log_decay, DType::FP32, {cfg.num_v_heads, num_tokens});

  const TpcKernel& kern = cache.load_aot(
      delta_recurrent_kernel_name(cfg.decay_mode, cfg.state_dtype));

  const uint32_t state_esz = static_cast<uint32_t>(dtype_size(cfg.state_dtype));
  const uint64_t out_row_bytes = static_cast<uint64_t>(cfg.head_v_dim) * 2ull;
  const uint64_t out_tok_bytes = out_row_bytes * cfg.num_v_heads;
  const uint64_t ssm_row_bytes = static_cast<uint64_t>(cfg.head_k_dim) * cfg.head_v_dim * state_esz;
  const uint64_t ssm_slot_bytes = ssm_row_bytes * cfg.num_v_heads;
  uint32_t work_mult = 1u;
  bool work_aligned = true;
  if (v_blocks == 1u && (cfg.head_v_dim % 128u) != 0u) {
    work_mult = std::lcm(detail::cacheline_row_mult_for_stride(out_row_bytes),
                         detail::cacheline_row_mult_for_stride(ssm_row_bytes));
    const bool dynamic_slots_safe = (batch_size == 1u) || ((ssm_slot_bytes % 256ull) == 0ull);
    work_aligned = dynamic_slots_safe &&
                   stream.try_require_aligned(out, 256u) &&
                   stream.try_require_aligned(ssm_state, 256u) &&
                   ((out_tok_bytes % 256ull) == 0ull);
  }
  TpcLaunchParams lp = detail::make_aligned_row_launch(
      static_cast<uint32_t>(total_work64), work_mult, work_aligned);
  lp.srfs = {
      SrfArg(cfg.l2_norm_qk ? 1u : 0u),
      SrfArg::f32(eff_q_scale),
      SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
      SrfArg(v_blocks),
  };
  stream.tpc(kern,
             {d_q,
              d_k,
              d_v,
              decay_desc,
              TensorDesc::read(beta, DType::FP32, {cfg.num_v_heads, num_tokens}),
              TensorDesc::read(query_start_loc, DType::INT32, {batch_size + 1u}),
              TensorDesc::read(cache_indices, DType::INT32, {batch_size}),
              TensorDesc::read(has_initial_state, DType::INT32, {batch_size}),
              TensorDesc::read_write(ssm_state, cfg.state_dtype,
                                     {cfg.head_k_dim, cfg.head_v_dim, cfg.num_v_heads, cfg.num_slots})
                  .with_dynamic_unknown_bytes(),
              TensorDesc::write(out, DType::BF16, {cfg.head_v_dim, cfg.num_v_heads, num_tokens})},
             lp);
}

void delta_rule_prefill_wy(Stream& stream, KernelCache& cache, SramArena& sram,
                           const DeltaRulePlan& plan,
                           AddrRef q, AddrRef k, AddrRef v,
                           AddrRef log_decay, AddrRef beta,
                           AddrRef query_start_loc, AddrRef cache_indices,
                           AddrRef has_initial_state,
                           AddrRef ssm_state, AddrRef out,
                           uint32_t q_tok_stride, uint32_t k_tok_stride,
                           uint32_t v_tok_stride) {
  const char* where = "delta_rule_prefill_wy";
  const DeltaRuleConfig& cfg = plan.cfg;
  validate_delta_config(cfg, where);
  if (cfg.decay_mode != DeltaDecayMode::Scalar) {
    throw std::invalid_argument(
        "delta_rule_prefill_wy: supports DeltaDecayMode::Scalar only");
  }
  if (cfg.head_k_dim < 8u || (cfg.head_k_dim % 8u) != 0u) {
    throw std::invalid_argument(
        "delta_rule_prefill_wy: head_k_dim must be a multiple of 8 in [8, 128]");
  }
  check_tpc_dim_i32(plan.num_tokens, where, "num_tokens");
  check_tpc_dim_i32(plan.batch_size, where, "batch_size");
  if (plan.num_chunks == 0u || plan.stripe_k_heads == 0u || plan.stripe_chunks == 0u ||
      plan.sram_workspace_bytes == 0u ||
      plan.total_tpc_ops == 0u || plan.total_mme_ops == 0u ||
      plan.gqa_ratio != (cfg.num_v_heads / cfg.num_k_heads) ||
      plan.stripe_v_heads != (plan.stripe_k_heads * plan.gqa_ratio)) {
    throw std::invalid_argument(
        "delta_rule_prefill_wy: invalid or uninitialized DeltaRulePlan");
  }
  if (!has_addr(q) || !has_addr(k) || !has_addr(v) || !has_addr(log_decay) ||
      !has_addr(beta) || !has_addr(query_start_loc) || !has_addr(cache_indices) ||
      !has_addr(has_initial_state) || !has_addr(ssm_state) || !has_addr(out)) {
    throw std::invalid_argument("delta_rule_prefill_wy: null device address");
  }
  const uint32_t K = cfg.head_k_dim;
  const uint32_t V = cfg.head_v_dim;
  const uint32_t H_k = cfg.num_k_heads;
  const uint32_t H_v = cfg.num_v_heads;
  const uint32_t gqa = plan.gqa_ratio;
  const uint32_t T = plan.num_tokens;
  const uint32_t B = plan.batch_size;
  const TensorDesc d_q = make_3d_read_desc(
      q, DType::BF16, K, H_k, T, q_tok_stride, where, "q_tok_stride");
  const TensorDesc d_k = make_3d_read_desc(
      k, DType::BF16, K, H_k, T, k_tok_stride, where, "k_tok_stride");
  const TensorDesc d_v = make_3d_read_desc(
      v, DType::BF16, V, H_v, T, v_tok_stride, where, "v_tok_stride");
  const DeltaOperandSpans spans = build_delta_spans(
      cfg, q, k, v, d_q.byte_span(), d_k.byte_span(), d_v.byte_span(),
      log_decay, beta, query_start_loc, cache_indices, has_initial_state,
      ssm_state, out, T, B, where);
  validate_delta_same_domain(spans, where);
  constexpr uint32_t C = kDeltaWyChunkSize;
  const uint32_t v_tiles = div_ceil(V, 8u);
  const uint32_t v_blks = div_ceil(V, 64u);

  if (plan.use_mme_scan) {
    if (B != 1u || plan.stripe_k_heads != H_k) {
      throw std::invalid_argument(
          "delta_rule_prefill_wy: use_mme_scan requires batch_size == 1 and stripe_k_heads == H_k");
    }
    check_tpc_dim_i32(static_cast<uint64_t>(H_v) * V, "delta_rule_prefill_wy", "state_load_rows");
    check_tpc_dim_i32(static_cast<uint64_t>(H_v) * v_blks, "delta_rule_prefill_wy", "mme_post_tiles");
  } else {
    check_tpc_dim_i32(static_cast<uint64_t>(plan.stripe_v_heads) * v_tiles,
                      "delta_rule_prefill_wy", "scan_work");
  }

  // Pre-flight Virtual SOB capture budget check BEFORE allocating SRAM or recording any op
  // so an over-budget call throws cleanly without mutating the active capture graph.
  check_capture_op_budget(stream, plan.total_tpc_ops, plan.total_mme_ops,
                          "delta_rule_prefill_wy", "split across GraphExecs");

  struct SramGuard {
    SramArena& arena;
    size_t saved;
    ~SramGuard() { arena.restore(saved); }
  } sram_guard{sram, sram.mark()};

  const SramSlice ws_slice = sram.alloc(plan.sram_workspace_bytes, 256u);
  const uint64_t ws_base = ws_slice.addr;
  const DeltaWySramLayout& lay = plan.layout;

  const uint64_t a_s_f32        = ws_base + lay.s_f32_off;
  const uint64_t a_s_bf16       = ws_base + lay.s_bf16_off;
  const uint64_t a_q_gamma      = ws_base + lay.q_gamma_off;
  const uint64_t a_k_tilde      = ws_base + lay.k_tilde_off;
  const uint64_t a_gate_meta    = ws_base + lay.gate_meta_off;
  const uint64_t a_v_bf16       = ws_base + lay.v_bf16_off;
  const uint64_t a_k_bf16       = ws_base + lay.k_bf16_off;
  const uint64_t a_seq_meta     = ws_base + lay.seq_meta_off;
  const uint64_t a_l_beta       = ws_base + lay.l_beta_off;
  const uint64_t a_l_beta_g     = ws_base + lay.l_beta_g_off;
  const uint64_t a_o_intra      = ws_base + lay.o_intra_off;
  const uint64_t a_q_bf16       = ws_base + lay.q_bf16_off;
  const uint64_t a_kkt          = ws_base + lay.kkt_off;
  const uint64_t a_qkt          = ws_base + lay.qkt_off;
  const uint64_t a_w_bf16       = ws_base + lay.w_bf16_off;
  const uint64_t a_u_bf16       = ws_base + lay.u_bf16_off;
  const uint64_t a_a_causal     = ws_base + lay.a_causal_off;
  const uint64_t a_neg_a_causal = ws_base + lay.neg_a_causal_off;
  const uint64_t a_q_eff_bf16   = ws_base + lay.q_eff_bf16_off;
  const uint64_t a_kt_bf16      = ws_base + lay.kt_bf16_off;
  const uint64_t a_ws_f32       = ws_base + lay.ws_f32_off;
  const uint64_t a_d_t_bf16     = ws_base + lay.d_t_bf16_off;

  const float eff_q_scale = cfg.q_scale.has_value()
      ? *cfg.q_scale
      : (1.0f / std::sqrt(static_cast<float>(K)));

  const TpcKernel& kern_prep = cache.load_aot("linear_attn/delta_wy_prep");
  const TpcKernel& kern_solve = cache.load_aot("linear_attn/delta_wy_solve64");

  // Register unconditional cross-domain disjointness contracts on the capture graph AFTER
  // all pre-flight checks & SRAM/kernel setup succeed so distinct-PatchSlot late bindings
  // (e.g. pout vs pssm or multi-stripe pout vs pv) are rejected at GraphExec::launch().
  register_delta_capture_disjoint(stream, spans);

  const TensorDesc d_dec = TensorDesc::read(log_decay, DType::FP32, {H_v, T});
  const TensorDesc d_bet = TensorDesc::read(beta, DType::FP32, {H_v, T});
  const TensorDesc d_qsl = TensorDesc::read(query_start_loc, DType::INT32, {B + 1u});
  const TensorDesc d_cid = TensorDesc::read(cache_indices, DType::INT32, {B});
  const TensorDesc d_ini = TensorDesc::read(has_initial_state, DType::INT32, {B});
  const TensorDesc d_ssm = TensorDesc::read_write(
      ssm_state, cfg.state_dtype, {K, V, H_v, cfg.num_slots});
  const TensorDesc d_out = TensorDesc::write(out, DType::BF16, {V, H_v, T});

  // Shared intra-chunk WY pipeline (Stages 1..4b) used identically by Mode A & Mode B:
  //   Stage 1:  TPC prep (Q/K L2-norm + segment gamma + v_bf16) -> Regions P/Q/R
  //   Stage 2:  MME GEMM #1 (kkt = k @ k^T) & #2 (qkt = q @ k^T)
  //   Stage 3:  TPC fused prep_m + 64x64 triangular solve -> a_causal, neg_a_causal, l_beta, l_beta_g
  //   Stage 4a: MME GEMM #3 (w_bf16 = l_beta_g @ k) & #4 (u_bf16 = l_beta @ v) [overlays Region R]
  //   Stage 4b: MME GEMM #5 (o_intra = a_causal @ u) [overlays Region Q]
  //             & #6 (q_gamma += neg_a_causal @ w -> q_eff_f32 in-place)
  auto emit_intra_chunk_stages = [&](uint32_t hk_begin, uint32_t hk_cnt,
                                     uint32_t c_begin, uint32_t c_cnt) {
    const uint32_t B_hk = hk_cnt * c_cnt;
    const uint32_t B_hv = gqa * B_hk;

    // Stage 1: TPC prep
    {
      TpcLaunchParams lp = make_row_launch(B_hk);
      lp.srfs = {
          SrfArg(B),
          SrfArg(cfg.num_slots),
          SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
          SrfArg(cfg.l2_norm_qk ? 1u : 0u),
          SrfArg::f32(eff_q_scale),
          SrfArg(hk_begin),
          SrfArg(hk_cnt),
          SrfArg(c_begin),
          SrfArg(gqa),
          SrfArg(B_hk),
      };
      stream.tpc(kern_prep,
                 {d_q.with_dynamic_unknown_bytes(), d_k.with_dynamic_unknown_bytes(),
                  d_v.with_dynamic_unknown_bytes(), d_dec.with_dynamic_unknown_bytes(),
                  d_bet.with_dynamic_unknown_bytes(), d_qsl, d_cid,
                  TensorDesc::write(a_q_bf16, DType::BF16, {K, C, B_hk}),
                  TensorDesc::write(a_k_bf16, DType::BF16, {K, C, B_hk}),
                  TensorDesc::write(a_v_bf16, DType::BF16, {V, C, B_hv}),
                  TensorDesc::write(a_q_gamma, DType::FP32, {K, C, B_hv}),
                  TensorDesc::write(a_k_tilde, DType::FP32, {K, C, B_hv}),
                  TensorDesc::write(a_gate_meta, DType::FP32, {C, 4u, B_hv}),
                  TensorDesc::write(a_seq_meta, DType::INT32, {C, c_cnt})},
                 lp);
    }

    // Stage 2: MME GEMM #1 & #2
    {
      GemmParams g1{};
      g1.addr_a = a_k_bf16; g1.addr_b = a_k_bf16; g1.addr_c = a_kkt;
      g1.M = C; g1.N = C; g1.K = K; g1.batch = B_hk;
      g1.dtype_in = DType::BF16; g1.dtype_out = DType::FP32; g1.trans_b = true;
      stream.gemm(g1);

      GemmParams g2{};
      g2.addr_a = a_q_bf16; g2.addr_b = a_k_bf16; g2.addr_c = a_qkt;
      g2.M = C; g2.N = C; g2.K = K; g2.batch = B_hk;
      g2.dtype_in = DType::BF16; g2.dtype_out = DType::FP32; g2.trans_b = true;
      stream.gemm(g2);
    }

    // Stage 3: TPC fused prep_m + 64x64 triangular solve
    {
      TpcLaunchParams lp = make_row_launch(B_hv);
      lp.srfs = {SrfArg(B_hk), SrfArg(hk_cnt)};
      stream.tpc(kern_solve,
                 {TensorDesc::read(a_kkt, DType::FP32, {C, C, B_hk}),
                  TensorDesc::read(a_qkt, DType::FP32, {C, C, B_hk}),
                  TensorDesc::read(a_gate_meta, DType::FP32, {C, 4u, B_hv}),
                  TensorDesc::read(a_seq_meta, DType::INT32, {C, c_cnt}),
                  TensorDesc::write(a_a_causal, DType::BF16, {C, C, B_hv}),
                  TensorDesc::write(a_neg_a_causal, DType::BF16, {C, C, B_hv}),
                  TensorDesc::write(a_l_beta, DType::BF16, {C, C, B_hv}),
                  TensorDesc::write(a_l_beta_g, DType::BF16, {C, C, B_hv})},
                 lp);
    }

    // Stage 4a: MME GEMM #3 & #4
    {
      const uint64_t lbg_grp_bytes = static_cast<uint64_t>(B_hk) * C * C * 2ull;
      const uint64_t w_grp_bytes   = static_cast<uint64_t>(B_hk) * C * K * 2ull;
      for (uint32_t g = 0u; g < gqa; ++g) {
        GemmParams g3{};
        g3.addr_a = a_l_beta_g + g * lbg_grp_bytes;
        g3.addr_b = a_k_bf16;
        g3.addr_c = a_w_bf16 + g * w_grp_bytes;
        g3.M = C; g3.N = K; g3.K = C; g3.batch = B_hk;
        g3.dtype_in = DType::BF16; g3.dtype_out = DType::BF16; g3.trans_b = false;
        stream.gemm(g3);
      }

      GemmParams g4{};
      g4.addr_a = a_l_beta; g4.addr_b = a_v_bf16; g4.addr_c = a_u_bf16;
      g4.M = C; g4.N = V; g4.K = C; g4.batch = B_hv;
      g4.dtype_in = DType::BF16; g4.dtype_out = DType::BF16; g4.trans_b = false;
      stream.gemm(g4);
    }

    // Stage 4b: MME GEMM #5 & #6
    {
      GemmParams g5{};
      g5.addr_a = a_a_causal; g5.addr_b = a_u_bf16; g5.addr_c = a_o_intra;
      g5.M = C; g5.N = V; g5.K = C; g5.batch = B_hv;
      g5.dtype_in = DType::BF16; g5.dtype_out = DType::FP32; g5.trans_b = false;
      stream.gemm(g5);

      GemmParams g6{};
      g6.addr_a = a_neg_a_causal; g6.addr_b = a_w_bf16; g6.addr_c = a_q_gamma;
      g6.M = C; g6.N = K; g6.K = C; g6.batch = B_hv;
      g6.dtype_in = DType::BF16; g6.dtype_out = DType::FP32;
      g6.trans_b = false; g6.accumulate = true;
      stream.gemm(g6);
    }
  };

  stream.run_batched([&] {
    if (plan.use_mme_scan) {
      const TpcKernel& kern_state_io = cache.load_aot(
          cfg.state_dtype == DType::BF16 ? "linear_attn/delta_wy_state_io_bf16"
                                         : "linear_attn/delta_wy_state_io_f32");
      const TpcKernel& kern_mme_pre  = cache.load_aot("linear_attn/delta_wy_mme_pre");
      const TpcKernel& kern_mme_post = cache.load_aot("linear_attn/delta_wy_mme_post");

    // 0. Load initial ssm_state ONCE into persistent SRAM S_f32 & S_bf16 [H_v, V, K].
    {
      const uint32_t rows = H_v * V;
      const TensorDesc d_s_f32 = TensorDesc::write(a_s_f32, DType::FP32, {K, V, H_v});
      const TensorDesc d_s_bf16 = TensorDesc::write(a_s_bf16, DType::BF16, {K, V, H_v});
      TpcLaunchParams lp = detail::make_cacheline_row_launch(stream, rows, {d_s_f32, d_s_bf16});
      lp.srfs = {
          SrfArg(cfg.num_slots),
          SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
          SrfArg(0u),
          SrfArg(H_k),
          SrfArg(gqa),
          SrfArg(0u),  // mode = 0 (load)
      };
      stream.tpc(kern_state_io,
                 {TensorDesc::read(ssm_state, cfg.state_dtype, {K, V, H_v, cfg.num_slots})
                      .with_dynamic_unknown_bytes(),
                  d_s_f32,
                  d_s_bf16,
                  d_cid, d_ini},
                 lp);
    }

    for (uint32_t c_begin = 0u; c_begin < plan.num_chunks; c_begin += plan.stripe_chunks) {
      const uint32_t c_cnt = std::min(plan.stripe_chunks, plan.num_chunks - c_begin);
      const uint32_t B_hk = H_k * c_cnt;
      const uint32_t B_hv = gqa * B_hk;

      emit_intra_chunk_stages(0u, H_k, c_begin, c_cnt);

      // Stage 5: 2xMME-Accelerated Chunk-by-Chunk Recurrence Scan (SRAM-resident S_f32!)
      for (uint32_t c_loc = 0u; c_loc < c_cnt; ++c_loc) {
        const uint32_t c_glob = c_begin + c_loc;
        const uint32_t cast_state = (c_glob > 0u) ? 1u : 0u;

        // 5a. Pre-chunk BF16 cast (q_eff_f32, k_tilde, and S_f32 -> S_bf16 for c_glob > 0)
        {
          TpcLaunchParams lp = make_row_launch(H_v * 16u);
          lp.srfs = {SrfArg(H_k), SrfArg(gqa), SrfArg(B_hk), SrfArg(c_loc), SrfArg(cast_state)};
          stream.tpc(kern_mme_pre,
                     {TensorDesc::read(a_q_gamma, DType::FP32, {K, C, B_hv}),
                      TensorDesc::read(a_k_tilde, DType::FP32, {K, C, B_hv}),
                      TensorDesc::read(a_s_f32, DType::FP32, {K, V, H_v}),
                      TensorDesc::write(a_q_eff_bf16, DType::BF16, {K, C, H_v}),
                      TensorDesc::write(a_kt_bf16, DType::BF16, {K, C, H_v}),
                      cast_state ? TensorDesc::write(a_s_bf16, DType::BF16, {K, V, H_v})
                                 : TensorDesc::read(a_s_bf16, DType::BF16, {K, V, H_v})},
                     lp);
        }

        // 5b. GEMM A (o_intra[g, c_loc] += q_eff_bf16[g] @ S_bf16[g]^T)
        //   & GEMM B (ws_f32[g] = w_bf16[g, c_loc] @ S_bf16[g]^T)
        for (uint32_t g = 0u; g < gqa; ++g) {
          const uint64_t chunk_bc = static_cast<uint64_t>(g) * B_hk + static_cast<uint64_t>(c_loc) * H_k;
          const uint64_t g_hv_off = static_cast<uint64_t>(g) * H_k;

          GemmParams ga{};
          ga.addr_a = a_q_eff_bf16 + g_hv_off * C * K * 2ull;
          ga.addr_b = a_s_bf16 + g_hv_off * V * K * 2ull;
          ga.addr_c = a_o_intra + chunk_bc * C * V * 4ull;
          ga.M = C; ga.N = V; ga.K = K; ga.batch = H_k;
          ga.dtype_in = DType::BF16; ga.dtype_out = DType::FP32;
          ga.trans_b = true; ga.accumulate = true;
          stream.gemm(ga);

          GemmParams gb{};
          gb.addr_a = a_w_bf16 + chunk_bc * C * K * 2ull;
          gb.addr_b = a_s_bf16 + g_hv_off * V * K * 2ull;
          gb.addr_c = a_ws_f32 + g_hv_off * C * V * 4ull;
          gb.M = C; gb.N = V; gb.K = K; gb.batch = H_k;
          gb.dtype_in = DType::BF16; gb.dtype_out = DType::FP32;
          gb.trans_b = true; gb.accumulate = false;
          stream.gemm(gb);
        }

        // 5c. Post-chunk epilogue: coalesced out store + VRF/VLM 64x64 transpose d_t_bf16 + S_f32 *= exp(g_end)
        {
          const uint32_t post_tiles = H_v * v_blks;
          const uint32_t tile_mult = ((V % 128u) == 0u)
              ? 2u
              : detail::cacheline_row_mult_for_stride(static_cast<uint64_t>(V) * 2ull) * v_blks;
          const bool post_aligned = stream.try_require_aligned(out, 256u) &&
                                    (((static_cast<uint64_t>(V) * H_v * 2ull) % 256ull) == 0ull);
          TpcLaunchParams lp = detail::make_aligned_row_launch(post_tiles, tile_mult, post_aligned);
          lp.srfs = {
              SrfArg(cfg.num_slots),
              SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
              SrfArg(0u),
              SrfArg(H_k),
              SrfArg(gqa),
              SrfArg(B_hk),
              SrfArg(c_begin),
              SrfArg(c_loc),
              SrfArg(v_blks),
          };
          stream.tpc(kern_mme_post,
                     {TensorDesc::read(a_o_intra, DType::FP32, {V, C, B_hv}),
                      TensorDesc::read(a_u_bf16, DType::BF16, {V, C, B_hv}),
                      TensorDesc::read(a_ws_f32, DType::FP32, {V, C, H_v}),
                      TensorDesc::read(a_gate_meta, DType::FP32, {C, 4u, B_hv}),
                      d_qsl, d_cid,
                      TensorDesc::read_write(a_s_f32, DType::FP32, {K, V, H_v}),
                      TensorDesc::write(a_d_t_bf16, DType::BF16, {C, V, H_v}),
                      d_out.with_dynamic_unknown_bytes()},
                     lp);
        }

        // 5d. GEMM C: S_f32 [H_v, V, K] += d_t_bf16 [H_v, V, 64] @ kt_bf16 [H_v, 64, K]
        {
          GemmParams gc{};
          gc.addr_a = a_d_t_bf16;
          gc.addr_b = a_kt_bf16;
          gc.addr_c = a_s_f32;
          gc.M = V; gc.N = K; gc.K = C; gc.batch = H_v;
          gc.dtype_in = DType::BF16; gc.dtype_out = DType::FP32;
          gc.trans_b = false; gc.accumulate = true;
          stream.gemm(gc);
        }
      }
    }

    // 6. Store final SRAM S_f32 back to HBM ssm_state[slot] ONCE!
    {
      const uint32_t rows = H_v * V;
      const uint64_t row_bytes = static_cast<uint64_t>(K) * dtype_size(cfg.state_dtype);
      const uint64_t slot_bytes = row_bytes * V * H_v;
      const uint32_t row_mult = detail::cacheline_row_mult_for_stride(row_bytes);
      const bool ssm_aligned = (row_mult <= 1u) ||
                               (stream.try_require_aligned(ssm_state, 256u) &&
                                ((slot_bytes % 256ull) == 0ull));
      TpcLaunchParams lp = detail::make_aligned_row_launch(rows, row_mult, ssm_aligned);
      lp.srfs = {
          SrfArg(cfg.num_slots),
          SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
          SrfArg(0u),
          SrfArg(H_k),
          SrfArg(gqa),
          SrfArg(1u),  // mode = 1 (store)
      };
      stream.tpc(kern_state_io,
                 {d_ssm.with_dynamic_unknown_bytes(),
                  TensorDesc::read(a_s_f32, DType::FP32, {K, V, H_v}),
                  TensorDesc::read(a_s_bf16, DType::BF16, {K, V, H_v}),
                  d_cid, d_ini},
                 lp);
    }
    return;
  }

  // General Mode B (multi-sequence packed varlen or tight SRAM budget): VRF-resident TPC scan.
  const TpcKernel& kern_scan = cache.load_aot(
      cfg.state_dtype == DType::BF16 ? "linear_attn/delta_wy_scan_bf16"
                                     : "linear_attn/delta_wy_scan_f32");

  for (uint32_t hk_begin = 0u; hk_begin < H_k; hk_begin += plan.stripe_k_heads) {
    const uint32_t hk_cnt = std::min(plan.stripe_k_heads, H_k - hk_begin);
    for (uint32_t c_begin = 0u; c_begin < plan.num_chunks; c_begin += plan.stripe_chunks) {
      const uint32_t c_cnt = std::min(plan.stripe_chunks, plan.num_chunks - c_begin);
      const uint32_t B_hk = hk_cnt * c_cnt;
      const uint32_t B_hv = gqa * B_hk;
      const uint32_t hv_cnt = hk_cnt * gqa;

      emit_intra_chunk_stages(hk_begin, hk_cnt, c_begin, c_cnt);

      // Stage 5: TPC VRF-resident inter-chunk scan across [c_begin, c_begin + c_cnt)
      {
        const uint32_t total_work = hv_cnt * v_tiles;
        const uint32_t st_esz = static_cast<uint32_t>(dtype_size(cfg.state_dtype));
        const uint32_t tile_mult = ((V % 128u) == 0u)
            ? std::lcm(16u, detail::cacheline_row_mult_for_stride(8ull * K * st_esz))
            : std::lcm(detail::cacheline_row_mult_for_stride(static_cast<uint64_t>(V) * 2ull),
                       detail::cacheline_row_mult_for_stride(static_cast<uint64_t>(V) * K * st_esz)) * v_tiles;
        const uint64_t ssm_slot_bytes = static_cast<uint64_t>(K) * V * H_v * st_esz;
        const bool scan_aligned = stream.try_require_aligned(out, 256u) &&
                                  stream.try_require_aligned(ssm_state, 256u) &&
                                  (((static_cast<uint64_t>(V) * H_v * 2ull) % 256ull) == 0ull) &&
                                  ((B == 1u) || ((ssm_slot_bytes % 256ull) == 0ull));
        TpcLaunchParams lp = detail::make_aligned_row_launch(total_work, tile_mult, scan_aligned);
        lp.srfs = {
            SrfArg(B),
            SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
            SrfArg(hk_begin),
            SrfArg(hk_cnt),
            SrfArg(gqa),
            SrfArg(c_begin),
            SrfArg(c_cnt),
            SrfArg(v_tiles),
        };
        stream.tpc(kern_scan,
                   {TensorDesc::read(a_q_gamma, DType::FP32, {K, C, B_hv}),
                    TensorDesc::read(a_w_bf16, DType::BF16, {K, C, B_hv}),
                    TensorDesc::read(a_k_tilde, DType::FP32, {K, C, B_hv}),
                    TensorDesc::read(a_u_bf16, DType::BF16, {V, C, B_hv}),
                    TensorDesc::read(a_o_intra, DType::FP32, {V, C, B_hv}),
                    TensorDesc::read(a_gate_meta, DType::FP32, {C, 4u, B_hv}),
                    d_qsl, d_cid, d_ini,
                    d_ssm.with_dynamic_unknown_bytes(),
                    d_out.with_dynamic_unknown_bytes()},
                   lp);
      }
    }
  }
  });
}

void delta_rule_verify(Stream& stream, KernelCache& cache,
                       const DeltaRuleConfig& cfg,
                       AddrRef q, AddrRef k, AddrRef v,
                       AddrRef log_decay, AddrRef beta,
                       AddrRef cache_indices,
                       AddrRef ssm_state, AddrRef inter_ssm, AddrRef out,
                       AddrRef parent_idx,
                       uint32_t batch_size, uint32_t draft_tokens,
                       uint32_t inter_slots,
                       uint32_t q_tok_stride, uint32_t k_tok_stride,
                       uint32_t v_tok_stride) {
  const char* where = "delta_rule_verify";
  validate_delta_config(cfg, where);
  check_tpc_dim_i32(batch_size, where, "batch_size");
  check_tpc_dim_i32(draft_tokens, where, "draft_tokens");
  check_tpc_dim_i32(inter_slots, where, "inter_slots");
  if (batch_size > inter_slots) {
    throw std::invalid_argument("delta_rule_verify: batch_size exceeds inter_slots");
  }
  const uint64_t num_tokens64 = checked_mul_u64(batch_size, draft_tokens, where);
  const uint64_t inter_flat64 = checked_mul_u64(inter_slots, draft_tokens, where);
  check_tpc_dim_i32(num_tokens64, where, "batch_size * draft_tokens");
  check_tpc_dim_i32(inter_flat64, where, "inter_slots * draft_tokens");
  const uint32_t num_tokens = static_cast<uint32_t>(num_tokens64);
  const uint32_t inter_flat = static_cast<uint32_t>(inter_flat64);

  if (!has_addr(q) || !has_addr(k) || !has_addr(v) || !has_addr(log_decay) ||
      !has_addr(beta) || !has_addr(cache_indices) || !has_addr(ssm_state) ||
      !has_addr(inter_ssm) || !has_addr(out)) {
    throw std::invalid_argument("delta_rule_verify: null device address");
  }
  const bool has_parent = has_addr(parent_idx);
  if (has_parent && draft_tokens > 64u) {
    throw std::invalid_argument(
        "delta_rule_verify: tree mode (parent_idx != null) supports draft_tokens <= 64");
  }
  const TensorDesc d_q = make_3d_read_desc(
      q, DType::BF16, cfg.head_k_dim, cfg.num_k_heads, num_tokens, q_tok_stride, where, "q_tok_stride");
  const TensorDesc d_k = make_3d_read_desc(
      k, DType::BF16, cfg.head_k_dim, cfg.num_k_heads, num_tokens, k_tok_stride, where, "k_tok_stride");
  const TensorDesc d_v = make_3d_read_desc(
      v, DType::BF16, cfg.head_v_dim, cfg.num_v_heads, num_tokens, v_tok_stride, where, "v_tok_stride");

  const uint64_t vo_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(num_tokens, cfg.num_v_heads, where), cfg.head_v_dim, where),
      2ull, where);
  const uint64_t thv = checked_mul_u64(num_tokens, cfg.num_v_heads, where);
  const uint64_t dec_bytes = (cfg.decay_mode == DeltaDecayMode::PerKey)
      ? checked_mul_u64(checked_mul_u64(thv, cfg.head_k_dim, where), 4ull, where)
      : checked_mul_u64(thv, 4ull, where);
  const uint64_t bet_bytes = checked_mul_u64(thv, 4ull, where);
  const uint64_t cid_bytes = checked_mul_u64(batch_size, 4ull, where);
  const uint64_t par_bytes = has_parent ? checked_mul_u64(num_tokens, 4ull, where) : 0ull;
  const uint64_t esz = static_cast<uint64_t>(dtype_size(cfg.state_dtype));
  const uint64_t per_slot_bytes = checked_mul_u64(
      checked_mul_u64(checked_mul_u64(cfg.num_v_heads, cfg.head_v_dim, where), cfg.head_k_dim, where),
      esz, where);
  const uint64_t st_bytes = checked_mul_u64(cfg.num_slots, per_slot_bytes, where);
  const uint64_t inter_bytes = checked_mul_u64(inter_flat, per_slot_bytes, where);

  const AddrSpan s_out{"out", out, vo_bytes};
  const AddrSpan s_inter{"inter_ssm", inter_ssm, inter_bytes};
  const AddrSpan reads[] = {
      {"q", q, static_cast<uint64_t>(d_q.byte_span())},
      {"k", k, static_cast<uint64_t>(d_k.byte_span())},
      {"v", v, static_cast<uint64_t>(d_v.byte_span())},
      {"log_decay", log_decay, dec_bytes},
      {"beta", beta, bet_bytes},
      {"cache_indices", cache_indices, cid_bytes},
      {"ssm_state", ssm_state, st_bytes},
      {"parent_idx", parent_idx, par_bytes},
  };
  reject_same_domain_overlap(s_out, s_inter, where);
  for (const AddrSpan& r : reads) {
    reject_same_domain_overlap(s_out, r, where);
    reject_same_domain_overlap(s_inter, r, where);
  }

  const float eff_q_scale = cfg.q_scale.has_value()
      ? *cfg.q_scale
      : (1.0f / std::sqrt(static_cast<float>(cfg.head_k_dim)));

  const uint32_t v_blocks = ((cfg.head_v_dim % 128u) == 0u) ? (cfg.head_v_dim / 128u) : 1u;
  const uint64_t total_work64 =
      static_cast<uint64_t>(batch_size) * cfg.num_v_heads * v_blocks;
  check_tpc_dim_i32(total_work64, where, "total_work");

  const TensorDesc decay_desc = (cfg.decay_mode == DeltaDecayMode::PerKey)
      ? TensorDesc::read(log_decay, DType::FP32, {cfg.head_k_dim, cfg.num_v_heads, num_tokens})
      : TensorDesc::read(log_decay, DType::FP32, {cfg.num_v_heads, num_tokens});
  const TensorDesc par_desc = has_parent
      ? TensorDesc::read(parent_idx, DType::INT32, {draft_tokens, batch_size})
      : TensorDesc::read(cache_indices, DType::INT32, {1u, 1u}).with_accessed_bytes(0ull);
  const TensorDesc inter_desc = TensorDesc::write(
      inter_ssm, cfg.state_dtype,
      {cfg.head_k_dim, cfg.head_v_dim, cfg.num_v_heads, inter_flat})
      .with_dynamic_unknown_bytes();

  const bool perkey = (cfg.decay_mode == DeltaDecayMode::PerKey);
  const bool bf16 = (cfg.state_dtype == DType::BF16);
  const char* kname = perkey
      ? (bf16 ? "linear_attn/delta_rule_verify_perkey_bf16"
              : "linear_attn/delta_rule_verify_perkey_f32")
      : (bf16 ? "linear_attn/delta_rule_verify_scalar_bf16"
              : "linear_attn/delta_rule_verify_scalar_f32");
  const TpcKernel& kern = cache.load_aot(kname);

  uint32_t verify_mult = 1u;
  bool verify_aligned = true;
  if (v_blocks == 1u && (cfg.head_v_dim % 128u) != 0u) {
    const uint64_t st_esz = dtype_size(cfg.state_dtype);
    verify_mult = std::lcm(
        detail::cacheline_row_mult_for_stride(static_cast<uint64_t>(cfg.head_v_dim) * 2ull),
        detail::cacheline_row_mult_for_stride(static_cast<uint64_t>(cfg.head_v_dim) * cfg.head_k_dim * st_esz));
    verify_aligned = stream.try_require_aligned(out, 256u) &&
                     stream.try_require_aligned(inter_ssm, 256u) &&
                     (((static_cast<uint64_t>(cfg.head_v_dim) * cfg.num_v_heads * 2ull) % 256ull) == 0ull) &&
                     (((static_cast<uint64_t>(cfg.head_v_dim) * cfg.head_k_dim * cfg.num_v_heads * st_esz) % 256ull) == 0ull);
  }
  TpcLaunchParams lp = detail::make_aligned_row_launch(
      static_cast<uint32_t>(total_work64), verify_mult, verify_aligned);
  lp.srfs = {
      SrfArg(cfg.l2_norm_qk ? 1u : 0u),
      SrfArg::f32(eff_q_scale),
      SrfArg(static_cast<uint32_t>(cfg.pad_slot_id)),
      SrfArg(v_blocks),
      SrfArg(draft_tokens),
      SrfArg(has_parent ? 1u : 0u),
  };
  stream.tpc(kern,
             {d_q,
              d_k,
              d_v,
              decay_desc,
              TensorDesc::read(beta, DType::FP32, {cfg.num_v_heads, num_tokens}),
              TensorDesc::read(cache_indices, DType::INT32, {batch_size}),
              TensorDesc::read(ssm_state, cfg.state_dtype,
                               {cfg.head_k_dim, cfg.head_v_dim, cfg.num_v_heads, cfg.num_slots})
                  .with_dynamic_unknown_bytes(),
              inter_desc,
              TensorDesc::write(out, DType::BF16,
                                {cfg.head_v_dim, cfg.num_v_heads, num_tokens}),
              par_desc},
             lp);
}

void state_pool_spec_commit(Stream& stream, KernelCache& cache,
                            AddrRef dst_pool, AddrRef src_inter,
                            AddrRef dst_slots, AddrRef src_steps,
                            AddrRef track_dst_slots, AddrRef track_src_steps,
                            uint32_t num_layers, uint32_t dst_num_slots,
                            uint32_t inter_num_slots, uint32_t draft_tokens,
                            uint32_t state_bytes, uint32_t batch_size,
                            int32_t pad_slot_id) {
  const char* where = "state_pool_spec_commit";
  if (num_layers == 0u || batch_size == 0u || state_bytes == 0u) return;
  if ((state_bytes % 4u) != 0u) {
    throw std::invalid_argument("state_pool_spec_commit: state_bytes must be a multiple of 4");
  }
  check_tpc_dim_i32(num_layers, where, "num_layers");
  check_tpc_dim_i32(dst_num_slots, where, "dst_num_slots");
  check_tpc_dim_i32(inter_num_slots, where, "inter_num_slots");
  check_tpc_dim_i32(draft_tokens, where, "draft_tokens");
  check_tpc_dim_i32(batch_size, where, "batch_size");
  if (batch_size > inter_num_slots) {
    throw std::invalid_argument("state_pool_spec_commit: batch_size exceeds inter_num_slots");
  }
  if (!has_addr(dst_pool) || !has_addr(src_inter) ||
      !has_addr(dst_slots) || !has_addr(src_steps)) {
    throw std::invalid_argument("state_pool_spec_commit: null device address");
  }
  const bool has_track = has_addr(track_dst_slots) && has_addr(track_src_steps);
  if (has_addr(track_dst_slots) != has_addr(track_src_steps)) {
    throw std::invalid_argument(
        "state_pool_spec_commit: track_dst_slots and track_src_steps must both be set or both null");
  }

  const uint32_t state_u32 = state_bytes / 4u;
  check_tpc_dim_i32(state_u32, where, "state_u32");
  const uint64_t inter_flat64 = checked_mul_u64(inter_num_slots, draft_tokens, where);
  check_tpc_dim_i32(inter_flat64, where, "inter_num_slots * draft_tokens");
  const uint32_t inter_flat = static_cast<uint32_t>(inter_flat64);

  const uint64_t layer_dst_u32 = checked_mul_u64(dst_num_slots, state_u32, where);
  const uint64_t layer_src_u32 = checked_mul_u64(inter_flat, state_u32, where);
  const uint64_t max_layer_u32 = std::max(layer_dst_u32, layer_src_u32);
  constexpr uint64_t kMaxChunkU32 = 0x3FFFFFFFull;  // <= 1G u32 elems (4 GiB) per TPC launch
  if (max_layer_u32 > kMaxChunkU32) {
    throw std::invalid_argument(
        "state_pool_spec_commit: single-layer pool stride exceeds 32-bit TPC tensor limit");
  }
  const uint32_t max_layers_per_launch =
      std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxChunkU32 / max_layer_u32));

  const uint64_t layer_dst_bytes = checked_mul_u64(layer_dst_u32, 4ull, where);
  const uint64_t layer_src_bytes = checked_mul_u64(layer_src_u32, 4ull, where);
  const uint64_t total_dst_bytes = checked_mul_u64(num_layers, layer_dst_bytes, where);
  const uint64_t total_src_bytes = checked_mul_u64(num_layers, layer_src_bytes, where);
  const uint64_t idx_bytes = checked_mul_u64(batch_size, 4ull, where);
  const AddrSpan s_dst{"dst_pool", dst_pool, total_dst_bytes};
  reject_same_domain_overlap(s_dst, {"src_inter", src_inter, total_src_bytes}, where);
  reject_same_domain_overlap(s_dst, {"dst_slots", dst_slots, idx_bytes}, where);
  reject_same_domain_overlap(s_dst, {"src_steps", src_steps, idx_bytes}, where);
  if (has_track) {
    reject_same_domain_overlap(s_dst, {"track_dst_slots", track_dst_slots, idx_bytes}, where);
    reject_same_domain_overlap(s_dst, {"track_src_steps", track_src_steps, idx_bytes}, where);
  }

  // Keep chunks 256B-aligned (64 u32s) whenever state_bytes is 256B-aligned to guarantee
  // zero cross-core cacheline false sharing; fall back to 1 whole-state chunk otherwise.
  const uint32_t chunk_u32 = ((state_u32 % 64u) == 0u) ? 1024u : state_u32;
  const uint32_t chunks_per_state = div_ceil(state_u32, chunk_u32);

  const TpcKernel& kern = cache.load_aot("linear_attn/state_pool_spec_commit");
  const TensorDesc d_slots = TensorDesc::read(dst_slots, DType::INT32, {batch_size});
  const TensorDesc d_steps = TensorDesc::read(src_steps, DType::INT32, {batch_size});
  const TensorDesc d_tslots = has_track
      ? TensorDesc::read(track_dst_slots, DType::INT32, {batch_size})
      : TensorDesc::read(dst_slots, DType::INT32, {1u}).with_accessed_bytes(0ull);
  const TensorDesc d_tsteps = has_track
      ? TensorDesc::read(track_src_steps, DType::INT32, {batch_size})
      : TensorDesc::read(src_steps, DType::INT32, {1u}).with_accessed_bytes(0ull);

  for (uint32_t l0 = 0u; l0 < num_layers; l0 += max_layers_per_launch) {
    const uint32_t l_cnt = std::min(max_layers_per_launch, num_layers - l0);
    const int64_t dst_off = static_cast<int64_t>(checked_mul_u64(l0, layer_dst_bytes, where));
    const int64_t src_off = static_cast<int64_t>(checked_mul_u64(l0, layer_src_bytes, where));
    const uint64_t total_work64 =
        static_cast<uint64_t>(l_cnt) * batch_size * chunks_per_state;
    check_tpc_dim_i32(total_work64, where, "total_work");

    TpcLaunchParams lp{};
    if ((state_u32 % 64u) == 0u && stream.try_require_aligned(dst_pool, 256u)) {
      lp = make_row_launch(static_cast<uint32_t>(total_work64));
    } else {
      // Dynamic dst_slots[b] can map adjacent batches onto the same 256B cacheline when
      // state_bytes is not 256B-aligned; keep all batches of each cacheline-aligned layer group together.
      const uint32_t layer_mult = detail::cacheline_row_mult_for_stride(layer_dst_bytes);
      const uint64_t work_mult64 = static_cast<uint64_t>(batch_size) * chunks_per_state * layer_mult;
      const uint32_t work_mult = (work_mult64 > total_work64)
          ? static_cast<uint32_t>(total_work64)
          : static_cast<uint32_t>(work_mult64);
      lp = detail::make_aligned_row_launch(
          static_cast<uint32_t>(total_work64), work_mult,
          stream.try_require_aligned(dst_pool, 256u));
    }
    lp.srfs = {
        SrfArg(batch_size),
        SrfArg(draft_tokens),
        SrfArg(static_cast<uint32_t>(pad_slot_id)),
        SrfArg(chunks_per_state),
        SrfArg(chunk_u32),
        SrfArg(has_track ? 1u : 0u),
    };
    stream.tpc(kern,
               {TensorDesc::read_write(dst_pool + dst_off, DType::FP32,
                                       {state_u32, dst_num_slots, l_cnt})
                    .with_dynamic_unknown_bytes(),
                TensorDesc::read(src_inter + src_off, DType::FP32,
                                 {state_u32, inter_flat, l_cnt})
                    .with_dynamic_unknown_bytes(),
                d_slots,
                d_steps,
                d_tslots,
                d_tsteps},
               lp);
  }
}

}  // namespace gaudirt::ops
