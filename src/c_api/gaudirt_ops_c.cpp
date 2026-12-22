// SPDX-License-Identifier: Apache-2.0
// Pure C11 L2 Operator & Declarative VLIW Codegen ABI implementation (part of libgaudirt_c.so).
#include "gaudirt/c_ops.h"
#include "c_api/gaudirt_c_internal.hpp"
#include "gaudirt/ops/codegen.hpp"
#include "gaudirt/ops/ops.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

struct grt_codegen_spec_t {
  gaudirt::ops::CodegenKernelSpec spec;
  bool is_row_reduce = false;
  size_t vliw_bytes = 0u;
};

namespace {

using gaudirt::capi_internal::arm_oob_flag_locked;
using gaudirt::capi_internal::cache_locked;
using gaudirt::capi_internal::clear_error;
using gaudirt::capi_internal::ScopedCtxLock;
using gaudirt::capi_internal::set_error;
using gaudirt::capi_internal::sram_locked;
using gaudirt::capi_internal::stream_locked;
using gaudirt::capi_internal::to_addr_ref;
using gaudirt::capi_internal::to_dtype;
using gaudirt::capi_internal::translate_exc;

gaudirt::ops::KvLayout to_kv_layout(uint32_t v) {
  if (v == GRT_KV_LAYOUT_HND) return gaudirt::ops::KvLayout::HND;
  if (v == GRT_KV_LAYOUT_NHD) return gaudirt::ops::KvLayout::NHD;
  throw std::invalid_argument("GaudiRT C-ABI: invalid grt_kv_layout_t");
}

gaudirt::ops::KvFormat to_kv_format(uint32_t v) {
  if (v == GRT_KV_FORMAT_BF16) return gaudirt::ops::KvFormat::BF16;
  if (v == GRT_KV_FORMAT_FP8_143) return gaudirt::ops::KvFormat::FP8_143;
  if (v == GRT_KV_FORMAT_MXFP4) return gaudirt::ops::KvFormat::MXFP4;
  throw std::invalid_argument("GaudiRT C-ABI: invalid grt_kv_format_t");
}

gaudirt::ops::MoeQuantMode to_moe_quant_mode(uint32_t v) {
  switch (v) {
    case GRT_MOE_QUANT_BF16:         return gaudirt::ops::MoeQuantMode::BF16;
    case GRT_MOE_QUANT_BLOCKFP8_128: return gaudirt::ops::MoeQuantMode::BlockFP8_128;
    case GRT_MOE_QUANT_MXFP4:        return gaudirt::ops::MoeQuantMode::MXFP4;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_moe_quant_mode_t");
  }
}

gaudirt::ops::MoeScoringMode to_moe_scoring_mode(uint32_t v) {
  switch (v) {
    case GRT_MOE_SCORE_SOFTMAX:       return gaudirt::ops::MoeScoringMode::Softmax;
    case GRT_MOE_SCORE_SIGMOID:       return gaudirt::ops::MoeScoringMode::Sigmoid;
    case GRT_MOE_SCORE_SQRT_SOFTPLUS: return gaudirt::ops::MoeScoringMode::SqrtSoftplus;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_moe_scoring_mode_t");
  }
}

gaudirt::ops::MoeActMode to_moe_act_mode(uint32_t v) {
  switch (v) {
    case GRT_MOE_ACT_SILU:      return gaudirt::ops::MoeActMode::SiLU;
    case GRT_MOE_ACT_SILU_OAI:  return gaudirt::ops::MoeActMode::SiLU_OAI;
    case GRT_MOE_ACT_GELU_TANH: return gaudirt::ops::MoeActMode::GeLU_Tanh;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_moe_act_mode_t");
  }
}

gaudirt::ops::MoeExecMode to_moe_exec_mode(uint32_t v) {
  switch (v) {
    case GRT_MOE_EXEC_AUTO:          return gaudirt::ops::MoeExecMode::Auto;
    case GRT_MOE_EXEC_VPU_STREAMING: return gaudirt::ops::MoeExecMode::VpuStreaming;
    case GRT_MOE_EXEC_HYBRID_MME:    return gaudirt::ops::MoeExecMode::HybridMme;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_moe_exec_mode_t");
  }
}

gaudirt::ops::TableQuantMode to_table_quant_mode(uint32_t v) {
  switch (v) {
    case GRT_TABLE_QUANT_BF16:             return gaudirt::ops::TableQuantMode::BF16;
    case GRT_TABLE_QUANT_FP8_E4M3_UE8M0:   return gaudirt::ops::TableQuantMode::FP8_E4M3_UE8M0;
    case GRT_TABLE_QUANT_MXFP4_UE8M0:      return gaudirt::ops::TableQuantMode::MXFP4_UE8M0;
    case GRT_TABLE_QUANT_FP8_E4M3FN_UE8M0: return gaudirt::ops::TableQuantMode::FP8_E4M3FN_UE8M0;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_table_quant_mode_t");
  }
}

gaudirt::ops::DeltaDecayMode to_delta_decay_mode(uint32_t v) {
  switch (v) {
    case GRT_DELTA_DECAY_SCALAR:  return gaudirt::ops::DeltaDecayMode::Scalar;
    case GRT_DELTA_DECAY_PER_KEY: return gaudirt::ops::DeltaDecayMode::PerKey;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_delta_decay_mode_t");
  }
}

gaudirt::ops::MoeConfig to_moe_cfg(const grt_moe_config_t& c) {
  gaudirt::ops::MoeConfig m{};
  m.num_tokens = c.num_tokens;
  m.hidden_dim = c.hidden_dim;
  m.inter_dim = c.inter_dim;
  m.num_experts = c.num_experts;
  m.top_k = c.top_k;
  m.local_begin = c.local_begin;
  m.local_experts = c.local_experts;
  m.quant_mode = to_moe_quant_mode(c.quant_mode);
  m.scoring_mode = to_moe_scoring_mode(c.scoring_mode);
  m.act_mode = to_moe_act_mode(c.act_mode);
  m.exec_mode = to_moe_exec_mode(c.exec_mode);
  m.mme_capacity = c.mme_capacity;
  m.renormalize = (c.renormalize != 0u);
  m.routed_scale = c.routed_scale;
  m.clamp_limit = c.clamp_limit;
  m.out_dtype = to_dtype(c.out_dtype);
  return m;
}

gaudirt::ops::CausalConv1dConfig to_conv1d_cfg(const grt_causal_conv1d_cfg_t& c) {
  gaudirt::ops::CausalConv1dConfig out{};
  out.dim = c.dim;
  out.width = c.width;
  out.state_len = c.state_len;
  out.num_slots = c.num_slots;
  out.apply_silu = (c.apply_silu != 0u);
  out.pad_slot_id = c.pad_slot_id;
  out.weight_dtype = to_dtype(c.weight_dtype);
  return out;
}

gaudirt::ops::DeltaRuleConfig to_delta_cfg(const grt_delta_rule_cfg_t& c) {
  gaudirt::ops::DeltaRuleConfig out{};
  out.num_k_heads = c.num_k_heads;
  out.num_v_heads = c.num_v_heads;
  out.head_k_dim = c.head_k_dim;
  out.head_v_dim = c.head_v_dim;
  out.num_slots = c.num_slots;
  out.decay_mode = to_delta_decay_mode(c.decay_mode);
  out.state_dtype = to_dtype(c.state_dtype);
  out.l2_norm_qk = (c.l2_norm_qk != 0u);
  if (c.has_q_scale != 0u) out.q_scale = c.q_scale;
  out.pad_slot_id = c.pad_slot_id;
  return out;
}

template <typename Builder>
void emit_cg_inputs(Builder& b,
                    const grt_codegen_input_t* inputs,
                    size_t num_inputs,
                    uint32_t num_srfs,
                    std::vector<gaudirt::ops::Val>& vals) {
  for (size_t i = 0u; i < num_inputs; ++i) {
    const auto dt = to_dtype(inputs[i].dtype);
    switch (inputs[i].bcast) {
      case GRT_CG_FULL_2D:
        vals.push_back(b.input(dt, gaudirt::ops::Broadcast::Full2D));
        break;
      case GRT_CG_ROW_VEC:
        vals.push_back(b.input(dt, gaudirt::ops::Broadcast::RowVec));
        break;
      case GRT_CG_COL_VEC:
        vals.push_back(b.input(dt, gaudirt::ops::Broadcast::ColVec));
        break;
      case GRT_CG_SPLIT_PAIR: {
        auto [h0, h1] = b.input_split_pair(dt);
        vals.push_back(h0);
        vals.push_back(h1);
        break;
      }
      default:
        throw std::invalid_argument("grt_codegen_build: invalid input broadcast kind");
    }
  }
  for (uint32_t i = 0u; i < num_srfs; ++i) {
    vals.push_back(b.scalar_f32());
  }
}

template <typename Builder>
void emit_cg_common_op(Builder& b,
                       const grt_codegen_op_t& op,
                       std::vector<gaudirt::ops::Val>& vals) {
  auto get = [&](int32_t idx) -> gaudirt::ops::Val {
    if (idx < 0 || static_cast<size_t>(idx) >= vals.size()) {
      throw std::invalid_argument("grt_codegen_build: value index out of bounds");
    }
    return vals[static_cast<size_t>(idx)];
  };
  switch (op.op) {
    case GRT_CG_CONST:     vals.push_back(b.constant(op.imm_f32)); break;
    case GRT_CG_ADD:       vals.push_back(b.add(get(op.a), get(op.b))); break;
    case GRT_CG_SUB:       vals.push_back(b.sub(get(op.a), get(op.b))); break;
    case GRT_CG_MUL:       vals.push_back(b.mul(get(op.a), get(op.b))); break;
    case GRT_CG_DIV:       vals.push_back(b.div(get(op.a), get(op.b))); break;
    case GRT_CG_MIN:       vals.push_back(b.min(get(op.a), get(op.b))); break;
    case GRT_CG_MAX:       vals.push_back(b.max(get(op.a), get(op.b))); break;
    case GRT_CG_NEG:       vals.push_back(b.neg(get(op.a))); break;
    case GRT_CG_ABS:       vals.push_back(b.abs(get(op.a))); break;
    case GRT_CG_EXP:       vals.push_back(b.exp(get(op.a))); break;
    case GRT_CG_LOG:       vals.push_back(b.log(get(op.a))); break;
    case GRT_CG_RCP:       vals.push_back(b.rcp(get(op.a))); break;
    case GRT_CG_RSQRT:     vals.push_back(b.rsqrt(get(op.a))); break;
    case GRT_CG_SQRT:      vals.push_back(b.sqrt(get(op.a))); break;
    case GRT_CG_SIGMOID:   vals.push_back(b.sigmoid(get(op.a))); break;
    case GRT_CG_TANH:      vals.push_back(b.tanh(get(op.a))); break;
    case GRT_CG_SILU:      vals.push_back(b.silu(get(op.a))); break;
    case GRT_CG_GELU_TANH: vals.push_back(b.gelu_tanh(get(op.a))); break;
    case GRT_CG_GELU_ERF:  vals.push_back(b.gelu_erf(get(op.a))); break;
    case GRT_CG_RELU:      vals.push_back(b.relu(get(op.a))); break;
    case GRT_CG_SOFTPLUS:  vals.push_back(b.softplus(get(op.a))); break;
    case GRT_CG_SIN:       vals.push_back(b.sin(get(op.a))); break;
    case GRT_CG_COS:       vals.push_back(b.cos(get(op.a))); break;
    case GRT_CG_CLAMP:     vals.push_back(b.clamp(get(op.a), get(op.b), get(op.c))); break;
    case GRT_CG_CMP_EQ:    vals.push_back(b.cmp_eq(get(op.a), get(op.b))); break;
    case GRT_CG_CMP_NE:    vals.push_back(b.cmp_ne(get(op.a), get(op.b))); break;
    case GRT_CG_CMP_LT:    vals.push_back(b.cmp_lt(get(op.a), get(op.b))); break;
    case GRT_CG_CMP_LE:    vals.push_back(b.cmp_le(get(op.a), get(op.b))); break;
    case GRT_CG_CMP_GT:    vals.push_back(b.cmp_gt(get(op.a), get(op.b))); break;
    case GRT_CG_CMP_GE:    vals.push_back(b.cmp_ge(get(op.a), get(op.b))); break;
    case GRT_CG_WHERE:     vals.push_back(b.where(get(op.a), get(op.b), get(op.c))); break;
    case GRT_CG_CAST:      vals.push_back(b.cast(get(op.a), to_dtype(static_cast<uint32_t>(op.imm_i32)))); break;
    default:
      throw std::invalid_argument("grt_codegen_build: unsupported op kind");
  }
}

}  // namespace

#define GRT_OP_TRY(ctx_var, fn_name) \
  clear_error(); \
  if (!(ctx_var)) { set_error(fn_name ": null context"); return GRT_ERR_INVALID_ARG; } \
  try { \
    ScopedCtxLock _lk(ctx_var);

#define GRT_OP_CATCH() \
    return GRT_OK; \
  } catch (const std::exception& e) { \
    return translate_exc(e); \
  } catch (...) { \
    set_error("GaudiRT C-ABI: unknown non-standard exception"); \
    return GRT_ERR_RUNTIME; \
  }

extern "C" {

// =============================================================================
// Declarative Codegen IR
// =============================================================================

int32_t grt_codegen_build(const char* name,
                          uint32_t is_row_reduce,
                          const grt_codegen_input_t* inputs,
                          size_t num_inputs,
                          uint32_t num_srfs,
                          const grt_codegen_op_t* ops,
                          size_t num_ops,
                          const grt_codegen_output_t* outputs,
                          size_t num_outputs,
                          uint32_t verify_vliw,
                          grt_codegen_spec_t** out_spec) {
  clear_error();
  if (!name || (!inputs && num_inputs > 0u) || (!ops && num_ops > 0u) ||
      !outputs || !out_spec || num_outputs == 0u) {
    set_error("grt_codegen_build: null or empty argument");
    return GRT_ERR_INVALID_ARG;
  }
  *out_spec = nullptr;
  try {
    auto res = std::make_unique<grt_codegen_spec_t>();
    res->is_row_reduce = (is_row_reduce != 0u);
    std::vector<gaudirt::ops::Val> vals;
    vals.reserve(num_inputs * 2u + num_srfs + num_ops);
    if (!res->is_row_reduce) {
      gaudirt::ops::PointwiseBuilder b(name);
      emit_cg_inputs(b, inputs, num_inputs, num_srfs, vals);
      for (size_t i = 0u; i < num_ops; ++i) {
        emit_cg_common_op(b, ops[i], vals);
      }
      for (size_t i = 0u; i < num_outputs; ++i) {
        const int32_t vi = outputs[i].val_idx;
        if (vi < 0 || static_cast<size_t>(vi) >= vals.size()) {
          throw std::invalid_argument("grt_codegen_build: output val_idx out of bounds");
        }
        b.output(vals[static_cast<size_t>(vi)], to_dtype(outputs[i].dtype));
      }
      res->spec = b.build();
    } else {
      gaudirt::ops::RowReduceBuilder b(name);
      emit_cg_inputs(b, inputs, num_inputs, num_srfs, vals);
      auto get = [&](int32_t idx) -> gaudirt::ops::Val {
        if (idx < 0 || static_cast<size_t>(idx) >= vals.size()) {
          throw std::invalid_argument("grt_codegen_build: value index out of bounds");
        }
        return vals[static_cast<size_t>(idx)];
      };
      for (size_t i = 0u; i < num_ops; ++i) {
        switch (ops[i].op) {
          case GRT_CG_COLS_F32:      vals.push_back(b.cols_f32()); break;
          case GRT_CG_INV_COLS:      vals.push_back(b.inv_cols()); break;
          case GRT_CG_REDUCE_SUM:    vals.push_back(b.reduce_sum(get(ops[i].a))); break;
          case GRT_CG_REDUCE_SUM_SQ: vals.push_back(b.reduce_sum_sq(get(ops[i].a))); break;
          case GRT_CG_REDUCE_MAX:    vals.push_back(b.reduce_max(get(ops[i].a))); break;
          case GRT_CG_REDUCE_MIN:    vals.push_back(b.reduce_min(get(ops[i].a))); break;
          case GRT_CG_REDUCE_ABSMAX: vals.push_back(b.reduce_absmax(get(ops[i].a))); break;
          default:                   emit_cg_common_op(b, ops[i], vals); break;
        }
      }
      for (size_t i = 0u; i < num_outputs; ++i) {
        const int32_t vi = outputs[i].val_idx;
        if (vi < 0 || static_cast<size_t>(vi) >= vals.size()) {
          throw std::invalid_argument("grt_codegen_build: output val_idx out of bounds");
        }
        const auto dt = to_dtype(outputs[i].dtype);
        if (outputs[i].is_row_scalar != 0u) {
          b.output_row_scalar(vals[static_cast<size_t>(vi)], dt);
        } else {
          b.output_2d(vals[static_cast<size_t>(vi)], dt);
        }
      }
      res->spec = b.build();
    }
    if (verify_vliw != 0u) {
      res->vliw_bytes = gaudirt::ops::compile_codegen_vliw(res->spec).size();
    }
    *out_spec = res.release();
    return GRT_OK;
  } catch (const std::exception& e) {
    return translate_exc(e);
  } catch (...) {
    set_error("GaudiRT C-ABI: unknown non-standard exception");
    return GRT_ERR_RUNTIME;
  }
}

const char* grt_codegen_spec_hash(const grt_codegen_spec_t* spec) {
  return spec ? spec->spec.canonical_hash.c_str() : "";
}

void grt_codegen_get_limits(grt_codegen_limits_t* out_limits) {
  if (!out_limits) return;
  out_limits->max_tensors = gaudirt::ops::kCodegenMaxTensors;
  out_limits->max_srfs = gaudirt::ops::kCodegenMaxDirectVliwSrfs;
  out_limits->max_reduce_stages = gaudirt::ops::kCodegenMaxReduceStages;
}

size_t grt_codegen_spec_vliw_bytes(const grt_codegen_spec_t* spec) {
  return spec ? spec->vliw_bytes : 0u;
}

void grt_codegen_spec_destroy(grt_codegen_spec_t* spec) {
  delete spec;
}

int32_t grt_codegen_launch(grt_context_t* ctx,
                           const grt_codegen_spec_t* spec,
                           const grt_addr_t* inputs,
                           size_t num_inputs,
                           const grt_addr_t* outputs,
                           size_t num_outputs,
                           uint32_t rows,
                           uint32_t cols,
                           const float* srfs,
                           size_t num_srfs) {
  GRT_OP_TRY(ctx, "grt_codegen_launch")
  if (!spec || (!inputs && num_inputs > 0u) || (!outputs && num_outputs > 0u) ||
      (!srfs && num_srfs > 0u)) {
    throw std::invalid_argument("grt_codegen_launch: null argument");
  }
  std::vector<gaudirt::AddrRef> ins;
  ins.reserve(num_inputs);
  for (size_t i = 0u; i < num_inputs; ++i) ins.push_back(to_addr_ref(inputs[i]));
  std::vector<gaudirt::AddrRef> outs;
  outs.reserve(num_outputs);
  for (size_t i = 0u; i < num_outputs; ++i) outs.push_back(to_addr_ref(outputs[i]));
  std::vector<gaudirt::SrfArg> srf_args;
  srf_args.reserve(num_srfs);
  for (size_t i = 0u; i < num_srfs; ++i) srf_args.push_back(gaudirt::SrfArg::f32(srfs[i]));
  if (spec->is_row_reduce) {
    gaudirt::ops::launch_row_reduce(
        stream_locked(ctx), cache_locked(ctx), spec->spec, ins, outs, rows, cols, srf_args);
  } else {
    gaudirt::ops::launch_pointwise(
        stream_locked(ctx), cache_locked(ctx), spec->spec, ins, outs, rows, cols, srf_args);
  }
  GRT_OP_CATCH()
}

// =============================================================================
// Indexing, Integer, Reduction, Scan, Transpose & Quantization Ops
// =============================================================================

int32_t grt_op_embedding(grt_context_t* ctx,
                         grt_addr_t weight, grt_addr_t indices, grt_addr_t out,
                         uint32_t num_tokens, uint32_t vocab_size, uint32_t hidden_dim,
                         uint32_t indices_are_i64, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_embedding")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::embedding(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(weight), to_addr_ref(indices), to_addr_ref(out),
      num_tokens, vocab_size, hidden_dim, indices_are_i64 != 0u, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_quantized_embedding_gather(grt_context_t* ctx,
                                          grt_addr_t weight, grt_addr_t scale,
                                          grt_addr_t indices, grt_addr_t out,
                                          const grt_quantized_gather_cfg_t* cfg) {
  GRT_OP_TRY(ctx, "grt_op_quantized_embedding_gather")
  if (!cfg) throw std::invalid_argument("grt_op_quantized_embedding_gather: null cfg");
  gaudirt::ops::QuantizedGatherConfig q{};
  q.num_rows = cfg->num_rows;
  q.row_lo = cfg->row_lo;
  q.num_indices = cfg->num_indices;
  q.dim = cfg->dim;
  q.block_size = cfg->block_size;
  q.mode = to_table_quant_mode(cfg->mode);
  q.indices_are_i64 = (cfg->indices_are_i64 != 0u);
  gaudirt::ops::quantized_embedding_gather(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(weight), to_addr_ref(scale), to_addr_ref(indices), to_addr_ref(out), q);
  GRT_OP_CATCH()
}

int32_t grt_op_row_gather(grt_context_t* ctx,
                          grt_addr_t src, grt_addr_t indices, grt_addr_t out,
                          uint32_t num_out_rows, uint32_t num_src_rows, uint32_t row_elems,
                          uint32_t dtype, uint32_t indices_are_i64, uint32_t skip_negative,
                          uint32_t src_col_stride, uint32_t src_row_stride,
                          uint32_t rshift_i32, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_row_gather")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::row_gather(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(out),
      num_out_rows, num_src_rows, row_elems, to_dtype(dtype),
      indices_are_i64 != 0u, skip_negative != 0u,
      src_col_stride, src_row_stride, rshift_i32, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_row_scatter(grt_context_t* ctx,
                           grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                           uint32_t num_in_rows, uint32_t num_dst_rows, uint32_t row_elems,
                           uint32_t dtype, uint32_t indices_are_i64, uint32_t fill_zero,
                           uint32_t dst_row_stride, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_row_scatter")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::row_scatter(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(dst),
      num_in_rows, num_dst_rows, row_elems, to_dtype(dtype),
      indices_are_i64 != 0u, fill_zero != 0u, dst_row_stride, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_row_span_scatter_i32(grt_context_t* ctx,
                                    grt_addr_t src, grt_addr_t rows,
                                    grt_addr_t starts, grt_addr_t ends, grt_addr_t dst,
                                    uint32_t count, uint32_t spans,
                                    uint32_t height, uint32_t width,
                                    uint32_t src_i64, uint32_t rows_i64,
                                    size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_row_span_scatter_i32")
  const size_t sb = gaudirt::ops::row_span_scatter_i32(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(src), to_addr_ref(rows), to_addr_ref(starts), to_addr_ref(ends), to_addr_ref(dst),
      count, spans, height, width, src_i64 != 0u, rows_i64 != 0u);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_gather_dim1(grt_context_t* ctx,
                           grt_addr_t src, grt_addr_t indices, grt_addr_t out,
                           uint32_t rows, uint32_t src_cols, uint32_t out_cols,
                           uint32_t dtype, uint32_t indices_are_i64, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_gather_dim1")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::gather_dim1(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(out),
      rows, src_cols, out_cols, to_dtype(dtype), indices_are_i64 != 0u, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_scatter_dim1(grt_context_t* ctx,
                            grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                            uint32_t rows, uint32_t src_cols, uint32_t dst_cols,
                            uint32_t dtype, uint32_t indices_are_i64,
                            uint32_t fill_scalar, uint32_t scalar_bits, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_scatter_dim1")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::scatter_dim1(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(dst),
      rows, src_cols, dst_cols, to_dtype(dtype), indices_are_i64 != 0u,
      fill_scalar != 0u, scalar_bits, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_scatter_dim1_v2(grt_context_t* ctx,
                               grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                               uint32_t rows, uint32_t idx_cols, uint32_t src_cols, uint32_t dst_cols,
                               uint32_t dtype, uint32_t data_is_i64, uint32_t indices_are_i64,
                               uint32_t fill_scalar, uint64_t scalar_bits64, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_scatter_dim1_v2")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::scatter_dim1_ex(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(dst),
      rows, idx_cols, src_cols, dst_cols, to_dtype(dtype),
      data_is_i64 != 0u, indices_are_i64 != 0u,
      fill_scalar != 0u, scalar_bits64, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_gather_axis_block(grt_context_t* ctx,
                                 grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                                 uint32_t outer, uint32_t src_dim, uint32_t out_dim,
                                 uint32_t inner_bytes, uint32_t idx_is_i64, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_gather_axis_block")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::gather_axis_block(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(dst),
      outer, src_dim, out_dim, inner_bytes, idx_is_i64 != 0u, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_scatter_axis(grt_context_t* ctx,
                            grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                            uint32_t outer, uint32_t idx_len, uint32_t dim_size,
                            uint32_t inner_bytes, uint32_t idx_is_i64, uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_scatter_axis")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::scatter_axis(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(indices), to_addr_ref(dst),
      outer, idx_len, dim_size, inner_bytes, idx_is_i64 != 0u, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_scatter_add_axis(grt_context_t* ctx,
                                grt_addr_t dst, grt_addr_t indices, grt_addr_t src,
                                uint32_t outer, uint32_t dst_dim, uint32_t src_dim, uint32_t inner,
                                uint32_t data_dtype, uint32_t data_is_i64, uint32_t idx_is_i64,
                                uint32_t check_oob) {
  GRT_OP_TRY(ctx, "grt_op_scatter_add_axis")
  const gaudirt::AddrRef oob = check_oob ? arm_oob_flag_locked(ctx) : gaudirt::AddrRef{};
  gaudirt::ops::scatter_add_axis(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(dst), to_addr_ref(indices), to_addr_ref(src),
      outer, dst_dim, src_dim, inner, to_dtype(data_dtype),
      data_is_i64 != 0u, idx_is_i64 != 0u, oob);
  GRT_OP_CATCH()
}

int32_t grt_op_bcast_row_u64(grt_context_t* ctx,
                             grt_addr_t src, grt_addr_t dst,
                             uint32_t rows, uint32_t cols) {
  GRT_OP_TRY(ctx, "grt_op_bcast_row_u64")
  gaudirt::ops::bcast_row_u64(
      stream_locked(ctx), cache_locked(ctx), to_addr_ref(src), to_addr_ref(dst), rows, cols);
  GRT_OP_CATCH()
}

int32_t grt_op_byte_logic_1d(grt_context_t* ctx,
                             grt_addr_t a, grt_addr_t b, grt_addr_t out,
                             uint32_t num_elems, uint32_t op) {
  GRT_OP_TRY(ctx, "grt_op_byte_logic_1d")
  gaudirt::ops::byte_logic_1d(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      num_elems, static_cast<gaudirt::ops::ByteLogicOp>(op));
  GRT_OP_CATCH()
}

int32_t grt_op_byte_logic_row_bcast(grt_context_t* ctx,
                                    grt_addr_t a, grt_addr_t b, grt_addr_t out,
                                    uint32_t rows, uint32_t cols, uint32_t op) {
  GRT_OP_TRY(ctx, "grt_op_byte_logic_row_bcast")
  gaudirt::ops::byte_logic_row_bcast(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      rows, cols, static_cast<gaudirt::ops::ByteLogicOp>(op));
  GRT_OP_CATCH()
}

int32_t grt_op_i32_binary(grt_context_t* ctx,
                          grt_addr_t a, grt_addr_t b, grt_addr_t out,
                          uint32_t num_elems, uint32_t op,
                          uint32_t b_is_scalar, int32_t b_scalar, uint32_t scalar_on_lhs) {
  GRT_OP_TRY(ctx, "grt_op_i32_binary")
  gaudirt::ops::i32_binary(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      num_elems, static_cast<gaudirt::ops::Int32BinaryOp>(op),
      b_is_scalar != 0u, b_scalar, scalar_on_lhs != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_i32_cmp(grt_context_t* ctx,
                       grt_addr_t a, grt_addr_t b, grt_addr_t out,
                       uint32_t num_elems, uint32_t op,
                       uint32_t b_is_scalar, int32_t b_scalar) {
  GRT_OP_TRY(ctx, "grt_op_i32_cmp")
  gaudirt::ops::i32_cmp(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      num_elems, static_cast<gaudirt::ops::IntCmpOp>(op),
      b_is_scalar != 0u, b_scalar);
  GRT_OP_CATCH()
}

int32_t grt_op_i32_where(grt_context_t* ctx,
                         grt_addr_t cond, grt_addr_t a, grt_addr_t b, grt_addr_t out,
                         uint32_t num_elems,
                         uint32_t a_is_scalar, int32_t a_scalar,
                         uint32_t b_is_scalar, int32_t b_scalar) {
  GRT_OP_TRY(ctx, "grt_op_i32_where")
  gaudirt::ops::i32_where(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(cond), to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      num_elems, a_is_scalar != 0u, a_scalar, b_is_scalar != 0u, b_scalar);
  GRT_OP_CATCH()
}

int32_t grt_op_i64_binary(grt_context_t* ctx,
                          grt_addr_t a, grt_addr_t b, grt_addr_t out,
                          uint32_t num_elems, uint32_t op,
                          uint32_t b_is_scalar, int64_t b_scalar, uint32_t scalar_on_lhs) {
  GRT_OP_TRY(ctx, "grt_op_i64_binary")
  gaudirt::ops::i64_binary(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      num_elems, static_cast<gaudirt::ops::Int64BinaryOp>(op),
      b_is_scalar != 0u, b_scalar, scalar_on_lhs != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_i64_cmp(grt_context_t* ctx,
                       grt_addr_t a, grt_addr_t b, grt_addr_t out,
                       uint32_t num_elems, uint32_t op,
                       uint32_t b_is_scalar, int64_t b_scalar) {
  GRT_OP_TRY(ctx, "grt_op_i64_cmp")
  gaudirt::ops::i64_cmp(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
      num_elems, static_cast<gaudirt::ops::IntCmpOp>(op),
      b_is_scalar != 0u, b_scalar);
  GRT_OP_CATCH()
}

int32_t grt_op_i64_to_f32(grt_context_t* ctx,
                          grt_addr_t src, grt_addr_t dst, uint32_t num_elems) {
  GRT_OP_TRY(ctx, "grt_op_i64_to_f32")
  gaudirt::ops::i64_to_f32(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(dst), num_elems);
  GRT_OP_CATCH()
}

int32_t grt_op_index_cast(grt_context_t* ctx,
                          grt_addr_t src, grt_addr_t dst,
                          uint32_t count, uint32_t widen) {
  GRT_OP_TRY(ctx, "grt_op_index_cast")
  gaudirt::ops::index_cast(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(dst), count, widen != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_integer_arange(grt_context_t* ctx,
                              grt_addr_t out, uint32_t count,
                              int64_t start, int64_t step, uint32_t wide) {
  GRT_OP_TRY(ctx, "grt_op_integer_arange")
  gaudirt::ops::integer_arange(
      stream_locked(ctx), cache_locked(ctx), to_addr_ref(out), count, start, step, wide != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_fp8_e4m3fn_cast(grt_context_t* ctx,
                               grt_addr_t src, grt_addr_t dst,
                               uint32_t num_elems, uint32_t to_fp8) {
  GRT_OP_TRY(ctx, "grt_op_fp8_e4m3fn_cast")
  gaudirt::ops::fp8_e4m3fn_cast(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(dst), num_elems, to_fp8 != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_searchsorted(grt_context_t* ctx,
                            grt_addr_t sorted_seq, grt_addr_t queries, grt_addr_t out,
                            uint32_t batch, uint32_t seq_len, uint32_t num_queries,
                            uint32_t seq_batched, uint32_t data_dtype, uint32_t data_is_i64,
                            uint32_t right, uint32_t out_i64) {
  GRT_OP_TRY(ctx, "grt_op_searchsorted")
  gaudirt::ops::searchsorted(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(sorted_seq), to_addr_ref(queries), to_addr_ref(out),
      batch, seq_len, num_queries, seq_batched != 0u, to_dtype(data_dtype),
      data_is_i64 != 0u, right != 0u, out_i64 != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_transpose_batched(grt_context_t* ctx,
                                 grt_addr_t src, grt_addr_t dst,
                                 uint32_t batch, uint32_t rows, uint32_t cols,
                                 uint32_t elem_bytes) {
  GRT_OP_TRY(ctx, "grt_op_transpose_batched")
  gaudirt::ops::transpose_batched(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(dst), batch, rows, cols, elem_bytes);
  GRT_OP_CATCH()
}

int32_t grt_op_residual_add(grt_context_t* ctx,
                            grt_addr_t a, grt_addr_t b, grt_addr_t out,
                            uint32_t rows, uint32_t cols, uint32_t dtype) {
  GRT_OP_TRY(ctx, "grt_op_residual_add")
  gaudirt::ops::residual_add(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a), to_addr_ref(b), to_addr_ref(out), rows, cols, to_dtype(dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_bias_scale_residual_epilogue(grt_context_t* ctx,
                                            grt_addr_t x, grt_addr_t row_scale,
                                            grt_addr_t col_scale, grt_addr_t bias,
                                            grt_addr_t residual, grt_addr_t out,
                                            uint32_t rows, uint32_t cols,
                                            uint32_t in_dtype, uint32_t out_dtype,
                                            uint32_t bias_dtype) {
  GRT_OP_TRY(ctx, "grt_op_bias_scale_residual_epilogue")
  gaudirt::ops::bias_scale_residual_epilogue(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(row_scale), to_addr_ref(col_scale),
      to_addr_ref(bias), to_addr_ref(residual), to_addr_ref(out),
      rows, cols, to_dtype(in_dtype), to_dtype(out_dtype), to_dtype(bias_dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_cumsum_last_dim(grt_context_t* ctx,
                               grt_addr_t in_addr, grt_addr_t out,
                               uint32_t rows, uint32_t cols,
                               uint32_t dtype, uint32_t exclusive) {
  GRT_OP_TRY(ctx, "grt_op_cumsum_last_dim")
  gaudirt::ops::cumsum_last_dim(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out), rows, cols, to_dtype(dtype), exclusive != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_cummax_last_dim(grt_context_t* ctx,
                               grt_addr_t in_addr, grt_addr_t out_values, grt_addr_t out_indices,
                               uint32_t rows, uint32_t cols, uint32_t dtype) {
  GRT_OP_TRY(ctx, "grt_op_cummax_last_dim")
  gaudirt::ops::cummax_last_dim(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out_values), to_addr_ref(out_indices),
      rows, cols, to_dtype(dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_scan_last_dim(grt_context_t* ctx,
                             grt_addr_t in_addr, grt_addr_t out,
                             uint32_t rows, uint32_t cols,
                             uint32_t dtype, uint32_t is_i64,
                             uint32_t op, uint32_t exclusive,
                             size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_scan_last_dim")
  const size_t sb = gaudirt::ops::scan_last_dim(
      stream_locked(ctx), cache_locked(ctx), &sram_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out), rows, cols,
      to_dtype(dtype), is_i64 != 0u, static_cast<gaudirt::ops::ScanOp>(op), exclusive != 0u);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_reduce_axis(grt_context_t* ctx,
                           grt_addr_t in_addr, grt_addr_t out,
                           uint32_t outer, uint32_t reduce_dim, uint32_t inner,
                           uint32_t dtype, uint32_t is_i64, uint32_t op,
                           size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_reduce_axis")
  const size_t sb = gaudirt::ops::reduce_axis(
      stream_locked(ctx), cache_locked(ctx), &sram_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out), outer, reduce_dim, inner,
      to_dtype(dtype), is_i64 != 0u, static_cast<gaudirt::ops::ReduceAxisOp>(op));
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_row_reduce_small_k(grt_context_t* ctx,
                                  grt_addr_t in_addr, grt_addr_t out,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t dtype, uint32_t op) {
  GRT_OP_TRY(ctx, "grt_op_row_reduce_small_k")
  gaudirt::ops::row_reduce_small_k(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out), rows, cols,
      to_dtype(dtype), static_cast<gaudirt::ops::ReduceSmallKOp>(op));
  GRT_OP_CATCH()
}

int32_t grt_op_row_softmax(grt_context_t* ctx,
                           grt_addr_t in_addr, grt_addr_t out,
                           uint32_t rows, uint32_t cols,
                           uint32_t in_dtype, uint32_t out_dtype) {
  GRT_OP_TRY(ctx, "grt_op_row_softmax")
  gaudirt::ops::row_softmax(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out), rows, cols,
      to_dtype(in_dtype), to_dtype(out_dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_row_topk(grt_context_t* ctx,
                        grt_addr_t in_addr, grt_addr_t out_values, grt_addr_t out_indices,
                        uint32_t rows, uint32_t cols, uint32_t k,
                        uint32_t dtype, uint32_t largest, uint32_t sorted,
                        size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_row_topk")
  const size_t sb = gaudirt::ops::row_topk(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(out_values), to_addr_ref(out_indices),
      rows, cols, k, to_dtype(dtype), largest != 0u, sorted != 0u);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_row_topk_dynamic(grt_context_t* ctx,
                                grt_addr_t in_addr, grt_addr_t row_lens,
                                grt_addr_t out_values, grt_addr_t out_indices,
                                uint32_t rows, uint32_t max_cols, uint32_t k,
                                uint32_t dtype, uint32_t sorted,
                                size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_row_topk_dynamic")
  const size_t sb = gaudirt::ops::row_topk_dynamic(
      stream_locked(ctx), cache_locked(ctx), &sram_locked(ctx),
      to_addr_ref(in_addr), to_addr_ref(row_lens),
      to_addr_ref(out_values), to_addr_ref(out_indices),
      rows, max_cols, k, to_dtype(dtype), sorted != 0u);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_argmax(grt_context_t* ctx,
                      grt_addr_t logits, grt_addr_t workspace, grt_addr_t out_indices,
                      uint32_t rows, uint32_t cols, uint32_t dtype) {
  GRT_OP_TRY(ctx, "grt_op_argmax")
  gaudirt::ops::argmax(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(logits), to_addr_ref(workspace), to_addr_ref(out_indices),
      rows, cols, to_dtype(dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_argmax_sram(grt_context_t* ctx,
                           grt_addr_t logits, grt_addr_t out_indices,
                           uint32_t rows, uint32_t cols,
                           uint32_t dtype, uint32_t wide,
                           size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_argmax_sram")
  const size_t sb = gaudirt::ops::argmax_sram(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(logits), to_addr_ref(out_indices), rows, cols,
      to_dtype(dtype), wide != 0u);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_slice_copy_dynamic(grt_context_t* ctx,
                                  grt_addr_t src, grt_addr_t dst,
                                  grt_addr_t offset_dev, grt_addr_t size_dev,
                                  uint32_t src_rows, uint32_t dst_rows, uint32_t row_bytes,
                                  uint32_t offset_src, uint32_t offset_is_i64, uint32_t size_is_i64) {
  GRT_OP_TRY(ctx, "grt_op_slice_copy_dynamic")
  gaudirt::ops::slice_copy_dynamic(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(dst), to_addr_ref(offset_dev), to_addr_ref(size_dev),
      src_rows, dst_rows, row_bytes, offset_src != 0u, offset_is_i64 != 0u, size_is_i64 != 0u);
  GRT_OP_CATCH()
}

// =============================================================================
// Transformer, Attention, KV, MoE, Linear-Attn, Mixing & Sampling Ops
// =============================================================================

int32_t grt_op_rms_norm(grt_context_t* ctx,
                        grt_addr_t x, grt_addr_t gamma, grt_addr_t out,
                        uint32_t rows, uint32_t cols,
                        float eps, float weight_offset, uint32_t x_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_rms_norm")
  gaudirt::ops::rms_norm(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(gamma), to_addr_ref(out),
      rows, cols, eps, weight_offset, x_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_fused_add_rms_norm(grt_context_t* ctx,
                                  grt_addr_t x, grt_addr_t residual, grt_addr_t gamma,
                                  grt_addr_t residual_out, grt_addr_t norm_out,
                                  uint32_t rows, uint32_t cols,
                                  float eps, float weight_offset) {
  GRT_OP_TRY(ctx, "grt_op_fused_add_rms_norm")
  gaudirt::ops::fused_add_rms_norm(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(residual), to_addr_ref(gamma),
      to_addr_ref(residual_out), to_addr_ref(norm_out),
      rows, cols, eps, weight_offset);
  GRT_OP_CATCH()
}

int32_t grt_op_rms_norm_gated(grt_context_t* ctx,
                              grt_addr_t x, grt_addr_t gate, grt_addr_t gamma, grt_addr_t out,
                              uint32_t rows, uint32_t cols, float eps,
                              uint32_t sigmoid_gate, uint32_t norm_before_gate, uint32_t gamma_f32,
                              uint32_t x_row_stride, uint32_t gate_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_rms_norm_gated")
  gaudirt::ops::rms_norm_gated(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(gate), to_addr_ref(gamma), to_addr_ref(out),
      rows, cols, eps, sigmoid_gate != 0u, norm_before_gate != 0u, gamma_f32 != 0u,
      x_row_stride, gate_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_gated_norm_residual(grt_context_t* ctx,
                                   grt_addr_t x, grt_addr_t kv,
                                   grt_addr_t q_weight, grt_addr_t k_weight,
                                   grt_addr_t mask_ids, grt_addr_t out,
                                   uint32_t num_tokens, uint32_t num_streams, uint32_t dim,
                                   float eps, float clamp_value,
                                   int64_t skip_id, uint32_t mask_ids_are_i64) {
  GRT_OP_TRY(ctx, "grt_op_gated_norm_residual")
  gaudirt::ops::gated_norm_residual(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(kv), to_addr_ref(q_weight), to_addr_ref(k_weight),
      to_addr_ref(mask_ids), to_addr_ref(out),
      num_tokens, num_streams, dim, eps, clamp_value, skip_id, mask_ids_are_i64 != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_gated_mul_add(grt_context_t* ctx,
                             grt_addr_t x, grt_addr_t gate, grt_addr_t residual, grt_addr_t out,
                             uint32_t rows, uint32_t cols,
                             uint32_t sigmoid_gate, uint32_t gate_is_row_scalar,
                             uint32_t dtype, uint32_t gate_dtype,
                             uint32_t x_row_stride, uint32_t gate_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_gated_mul_add")
  gaudirt::ops::gated_mul_add(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(gate), to_addr_ref(residual), to_addr_ref(out),
      rows, cols, sigmoid_gate != 0u, gate_is_row_scalar != 0u,
      to_dtype(dtype), to_dtype(gate_dtype), x_row_stride, gate_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_swiglu(grt_context_t* ctx,
                      grt_addr_t gate_up, grt_addr_t out,
                      uint32_t rows, uint32_t inter_dim,
                      uint32_t dtype, float clamp_limit) {
  GRT_OP_TRY(ctx, "grt_op_swiglu")
  gaudirt::ops::swiglu(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(gate_up), to_addr_ref(out), rows, inter_dim, to_dtype(dtype), clamp_limit);
  GRT_OP_CATCH()
}

int32_t grt_op_rotary_pos(grt_context_t* ctx,
                          grt_addr_t query, grt_addr_t key,
                          grt_addr_t positions, grt_addr_t cos_sin_cache,
                          grt_addr_t query_out, grt_addr_t key_out,
                          uint32_t num_tokens, uint32_t num_q_heads, uint32_t num_kv_heads,
                          uint32_t head_dim, uint32_t rotary_dim, uint32_t max_pos,
                          uint32_t is_neox, uint32_t q_tok_stride, uint32_t k_tok_stride) {
  GRT_OP_TRY(ctx, "grt_op_rotary_pos")
  gaudirt::ops::rotary_pos(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(query), to_addr_ref(key), to_addr_ref(positions), to_addr_ref(cos_sin_cache),
      to_addr_ref(query_out), to_addr_ref(key_out),
      num_tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim, max_pos,
      is_neox != 0u, q_tok_stride, k_tok_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_rotary_pos_tail(grt_context_t* ctx,
                               grt_addr_t x, grt_addr_t freqs_cos_sin,
                               grt_addr_t positions, grt_addr_t out,
                               uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                               uint32_t rope_dim, uint32_t max_pos,
                               uint32_t inverse, uint32_t positions_are_i64) {
  GRT_OP_TRY(ctx, "grt_op_rotary_pos_tail")
  gaudirt::ops::rotary_pos_tail(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(freqs_cos_sin), to_addr_ref(positions), to_addr_ref(out),
      num_tokens, num_heads, head_dim, rope_dim, max_pos,
      inverse != 0u, positions_are_i64 != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_fp8_row_quant(grt_context_t* ctx,
                             grt_addr_t x_bf16, grt_addr_t out_fp8, grt_addr_t out_row_scale,
                             uint32_t rows, uint32_t cols, float fp8_max) {
  GRT_OP_TRY(ctx, "grt_op_fp8_row_quant")
  gaudirt::ops::fp8_row_quant(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x_bf16), to_addr_ref(out_fp8), to_addr_ref(out_row_scale),
      rows, cols, fp8_max);
  GRT_OP_CATCH()
}

int32_t grt_op_fp8_linear(grt_context_t* ctx,
                          grt_addr_t x, grt_addr_t x_scales, uint32_t scale_count,
                          grt_addr_t w, grt_addr_t scales, grt_addr_t bias,
                          grt_addr_t residual, grt_addr_t out,
                          uint32_t m, uint32_t n, uint32_t k,
                          uint32_t bias_dtype, float fp8_max,
                          size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_fp8_linear")
  const size_t sb = gaudirt::ops::fp8_linear(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(x), to_addr_ref(x_scales), scale_count,
      to_addr_ref(w), to_addr_ref(scales), to_addr_ref(bias),
      to_addr_ref(residual), to_addr_ref(out), m, n, k, to_dtype(bias_dtype), fp8_max);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_block_fp8_linear(grt_context_t* ctx,
                                grt_addr_t x_bf16, grt_addr_t w_fp8, grt_addr_t w_scale,
                                grt_addr_t bias, grt_addr_t residual, grt_addr_t out_bf16,
                                uint32_t m, uint32_t n, uint32_t k,
                                uint32_t block_n, uint32_t block_k,
                                uint32_t bias_dtype, float fp8_max,
                                size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_block_fp8_linear")
  const size_t sb = gaudirt::ops::block_fp8_linear(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(x_bf16), to_addr_ref(w_fp8), to_addr_ref(w_scale),
      to_addr_ref(bias), to_addr_ref(residual), to_addr_ref(out_bf16),
      m, n, k, block_n, block_k, to_dtype(bias_dtype), fp8_max);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_fp8_mlp_sram(grt_context_t* ctx,
                            grt_addr_t x, grt_addr_t gamma,
                            grt_addr_t w_gate_up_fp8, grt_addr_t w_gate_up_scale,
                            grt_addr_t w_down_fp8, grt_addr_t w_down_scale,
                            grt_addr_t residual, grt_addr_t out,
                            uint32_t rows, uint32_t hidden_dim, uint32_t inter_dim,
                            float eps, float weight_offset, float fp8_max,
                            size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_fp8_mlp_sram")
  const size_t sb = gaudirt::ops::fp8_mlp_sram(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(x), to_addr_ref(gamma),
      to_addr_ref(w_gate_up_fp8), to_addr_ref(w_gate_up_scale),
      to_addr_ref(w_down_fp8), to_addr_ref(w_down_scale),
      to_addr_ref(residual), to_addr_ref(out),
      rows, hidden_dim, inter_dim, eps, weight_offset, fp8_max);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_repack_mxfp4_nk_to_kn(grt_context_t* ctx,
                                     grt_addr_t w_nk, grt_addr_t w_kn,
                                     uint32_t batch, uint32_t n, uint32_t k,
                                     grt_addr_t s_nk, grt_addr_t s_kn, uint32_t block_k) {
  GRT_OP_TRY(ctx, "grt_op_repack_mxfp4_nk_to_kn")
  gaudirt::ops::repack_mxfp4_nk_to_kn(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(w_nk), to_addr_ref(w_kn), batch, n, k,
      to_addr_ref(s_nk), to_addr_ref(s_kn), block_k);
  GRT_OP_CATCH()
}

int32_t grt_op_pack_ue8m0_linear_fp8(grt_context_t* ctx,
                                     grt_addr_t src_fp8, grt_addr_t scale_u8,
                                     grt_addr_t dst_fp8, grt_addr_t channel_f32,
                                     uint32_t n, uint32_t k,
                                     uint32_t block_n, uint32_t block_k) {
  GRT_OP_TRY(ctx, "grt_op_pack_ue8m0_linear_fp8")
  gaudirt::ops::pack_ue8m0_linear_fp8(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src_fp8), to_addr_ref(scale_u8),
      to_addr_ref(dst_fp8), to_addr_ref(channel_f32),
      n, k, block_n, block_k);
  GRT_OP_CATCH()
}

int32_t grt_op_moe_router_topk(grt_context_t* ctx,
                               grt_addr_t logits, grt_addr_t correction_bias,
                               grt_addr_t out_weights, grt_addr_t out_ids,
                               uint32_t rows, uint32_t num_experts, uint32_t top_k,
                               uint32_t scoring_mode, uint32_t renormalize,
                               float routed_scale, uint32_t logits_dtype) {
  GRT_OP_TRY(ctx, "grt_op_moe_router_topk")
  gaudirt::ops::moe_router_topk(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(logits), to_addr_ref(correction_bias),
      to_addr_ref(out_weights), to_addr_ref(out_ids),
      rows, num_experts, top_k,
      to_moe_scoring_mode(scoring_mode),
      renormalize != 0u, routed_scale, to_dtype(logits_dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_moe_router_topk_masked(grt_context_t* ctx,
                                      grt_addr_t logits, grt_addr_t correction_bias,
                                      grt_addr_t out_weights, grt_addr_t out_ids,
                                      uint32_t rows, uint32_t num_experts, uint32_t top_k,
                                      uint32_t scoring_mode, uint32_t renormalize,
                                      float routed_scale, uint32_t logits_dtype,
                                      grt_addr_t valid_rows, uint32_t valid_rows_is_i64) {
  GRT_OP_TRY(ctx, "grt_op_moe_router_topk_masked")
  gaudirt::ops::moe_router_topk(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(logits), to_addr_ref(correction_bias),
      to_addr_ref(out_weights), to_addr_ref(out_ids),
      rows, num_experts, top_k,
      to_moe_scoring_mode(scoring_mode),
      renormalize != 0u, routed_scale, to_dtype(logits_dtype),
      to_addr_ref(valid_rows), valid_rows_is_i64 != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_moe_routed_experts_v3(grt_context_t* ctx,
                                     const grt_moe_config_t* cfg,
                                     uint32_t max_local_pairs,
                                     grt_addr_t x_bf16,
                                     grt_addr_t topk_ids, grt_addr_t topk_weights,
                                     grt_addr_t w13, grt_addr_t w13_scale,
                                     grt_addr_t w2, grt_addr_t w2_scale,
                                     grt_addr_t out, grt_addr_t hbm_workspace,
                                     grt_patch_slot_t valid_tokens_srf,
                                     uint32_t valid_tokens_initial) {
  GRT_OP_TRY(ctx, "grt_op_moe_routed_experts_v3")
  if (!cfg) throw std::invalid_argument("grt_op_moe_routed_experts_v3: null cfg");
  auto& sram = sram_locked(ctx);
  auto mcfg = to_moe_cfg(*cfg);
  mcfg.max_local_pairs = max_local_pairs;
  const auto plan = gaudirt::ops::MoePlan::plan(mcfg, sram.available_aligned(256u));
  const gaudirt::SrfArg vt_arg =
      (valid_tokens_srf.patch_id != 0u)
          ? gaudirt::SrfArg(valid_tokens_initial, valid_tokens_srf.graph_id,
                            valid_tokens_srf.patch_id)
          : gaudirt::SrfArg(valid_tokens_initial);
  gaudirt::ops::moe_routed_experts(
      stream_locked(ctx), cache_locked(ctx), sram, plan,
      to_addr_ref(x_bf16), to_addr_ref(topk_ids), to_addr_ref(topk_weights),
      to_addr_ref(w13), to_addr_ref(w13_scale),
      to_addr_ref(w2), to_addr_ref(w2_scale),
      to_addr_ref(out), to_addr_ref(hbm_workspace),
      vt_arg);
  GRT_OP_CATCH()
}

int32_t grt_op_moe_routed_experts_v2(grt_context_t* ctx,
                                     const grt_moe_config_t* cfg,
                                     uint32_t max_local_pairs,
                                     grt_addr_t x_bf16,
                                     grt_addr_t topk_ids, grt_addr_t topk_weights,
                                     grt_addr_t w13, grt_addr_t w13_scale,
                                     grt_addr_t w2, grt_addr_t w2_scale,
                                     grt_addr_t out, grt_addr_t hbm_workspace) {
  return grt_op_moe_routed_experts_v3(
      ctx, cfg, max_local_pairs, x_bf16, topk_ids, topk_weights,
      w13, w13_scale, w2, w2_scale, out, hbm_workspace,
      grt_patch_slot_t{0ull, 0u, 0u}, 0u);
}

int32_t grt_op_moe_routed_experts(grt_context_t* ctx,
                                  const grt_moe_config_t* cfg,
                                  grt_addr_t x_bf16,
                                  grt_addr_t topk_ids, grt_addr_t topk_weights,
                                  grt_addr_t w13, grt_addr_t w13_scale,
                                  grt_addr_t w2, grt_addr_t w2_scale,
                                  grt_addr_t out, grt_addr_t hbm_workspace) {
  return grt_op_moe_routed_experts_v2(
      ctx, cfg, /*max_local_pairs=*/0u, x_bf16, topk_ids, topk_weights,
      w13, w13_scale, w2, w2_scale, out, hbm_workspace);
}

int32_t grt_op_moe_ep_dispatch_plan(grt_context_t* ctx,
                                    grt_addr_t topk_ids,
                                    grt_addr_t send_meta,
                                    grt_addr_t tok_rank_slot,
                                    uint32_t num_tokens, uint32_t top_k,
                                    uint32_t num_experts, uint32_t ep_size) {
  GRT_OP_TRY(ctx, "grt_op_moe_ep_dispatch_plan")
  gaudirt::ops::moe_ep_dispatch_plan(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(topk_ids), to_addr_ref(send_meta), to_addr_ref(tok_rank_slot),
      num_tokens, top_k, num_experts, ep_size);
  GRT_OP_CATCH()
}

int32_t grt_op_moe_ep_dispatch_pack(grt_context_t* ctx,
                                    grt_addr_t x_bf16,
                                    grt_addr_t topk_ids, grt_addr_t topk_weights,
                                    grt_addr_t send_meta, grt_addr_t tok_rank_slot,
                                    grt_addr_t packed_x, grt_addr_t packed_ids,
                                    grt_addr_t packed_weights,
                                    uint32_t num_tokens, uint32_t hidden_dim, uint32_t top_k,
                                    uint32_t total_sent, uint32_t num_experts, uint32_t ep_size) {
  GRT_OP_TRY(ctx, "grt_op_moe_ep_dispatch_pack")
  gaudirt::ops::moe_ep_dispatch_pack(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x_bf16), to_addr_ref(topk_ids), to_addr_ref(topk_weights),
      to_addr_ref(send_meta), to_addr_ref(tok_rank_slot),
      to_addr_ref(packed_x), to_addr_ref(packed_ids), to_addr_ref(packed_weights),
      num_tokens, hidden_dim, top_k, total_sent, num_experts, ep_size);
  GRT_OP_CATCH()
}

int32_t grt_op_moe_ep_combine_unpack(grt_context_t* ctx,
                                     grt_addr_t sent_out,
                                     grt_addr_t send_meta, grt_addr_t tok_rank_slot,
                                     grt_addr_t out_bf16,
                                     uint32_t num_tokens, uint32_t hidden_dim,
                                     uint32_t total_sent, uint32_t ep_size) {
  GRT_OP_TRY(ctx, "grt_op_moe_ep_combine_unpack")
  gaudirt::ops::moe_ep_combine_unpack(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(sent_out), to_addr_ref(send_meta), to_addr_ref(tok_rank_slot),
      to_addr_ref(out_bf16), num_tokens, hidden_dim, total_sent, ep_size);
  GRT_OP_CATCH()
}

int32_t grt_op_moe_block(grt_context_t* ctx,
                         const grt_moe_config_t* cfg,
                         grt_addr_t x_bf16,
                         grt_addr_t w_router_bf16, grt_addr_t correction_bias,
                         grt_addr_t w13, grt_addr_t w13_scale,
                         grt_addr_t w2, grt_addr_t w2_scale,
                         grt_addr_t residual, grt_addr_t out,
                         grt_addr_t hbm_workspace) {
  GRT_OP_TRY(ctx, "grt_op_moe_block")
  if (!cfg) throw std::invalid_argument("grt_op_moe_block: null cfg");
  auto& sram = sram_locked(ctx);
  const auto plan = gaudirt::ops::MoePlan::plan(to_moe_cfg(*cfg), sram.available_aligned(256u));
  gaudirt::ops::moe_block(
      stream_locked(ctx), cache_locked(ctx), sram, plan,
      to_addr_ref(x_bf16), to_addr_ref(w_router_bf16), to_addr_ref(correction_bias),
      to_addr_ref(w13), to_addr_ref(w13_scale),
      to_addr_ref(w2), to_addr_ref(w2_scale),
      to_addr_ref(residual), to_addr_ref(out), to_addr_ref(hbm_workspace));
  GRT_OP_CATCH()
}

int32_t grt_op_kv_store_rows(grt_context_t* ctx,
                             grt_addr_t src, grt_addr_t slots,
                             grt_addr_t dst_data, grt_addr_t dst_scale,
                             uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                             uint32_t kv_format) {
  GRT_OP_TRY(ctx, "grt_op_kv_store_rows")
  gaudirt::ops::kv_store_rows(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(slots), to_addr_ref(dst_data), to_addr_ref(dst_scale),
      num_tokens, head_dim, max_slots, to_kv_format(kv_format));
  GRT_OP_CATCH()
}

int32_t grt_op_kv_gather_rows(grt_context_t* ctx,
                              grt_addr_t src_data, grt_addr_t src_scale,
                              grt_addr_t slots, grt_addr_t dst,
                              uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                              uint32_t kv_format) {
  GRT_OP_TRY(ctx, "grt_op_kv_gather_rows")
  gaudirt::ops::kv_gather_rows(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src_data), to_addr_ref(src_scale), to_addr_ref(slots), to_addr_ref(dst),
      num_tokens, head_dim, max_slots, to_kv_format(kv_format));
  GRT_OP_CATCH()
}

int32_t grt_op_kv_store_inplace(grt_context_t* ctx,
                                grt_addr_t key, grt_addr_t value, grt_addr_t slots,
                                grt_addr_t k_cache, grt_addr_t v_cache,
                                uint32_t num_tokens, uint32_t num_kv_heads,
                                uint32_t head_dim, uint32_t max_slots,
                                uint32_t kv_layout, uint32_t page_size, uint32_t logical_slots,
                                uint32_t k_tok_stride, uint32_t v_tok_stride,
                                uint32_t kv_format,
                                grt_addr_t k_scale_cache, grt_addr_t v_scale_cache) {
  GRT_OP_TRY(ctx, "grt_op_kv_store_inplace")
  gaudirt::ops::kv_store_inplace(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(key), to_addr_ref(value), to_addr_ref(slots),
      to_addr_ref(k_cache), to_addr_ref(v_cache),
      num_tokens, num_kv_heads, head_dim, max_slots,
      to_kv_layout(kv_layout), page_size, logical_slots != 0u,
      k_tok_stride, v_tok_stride, to_kv_format(kv_format),
      to_addr_ref(k_scale_cache), to_addr_ref(v_scale_cache));
  GRT_OP_CATCH()
}

int32_t grt_op_paged_attention_dynamic_sram(grt_context_t* ctx,
                                            const grt_attention_config_t* cfg,
                                            uint32_t batch_size,
                                            grt_addr_t q_packed,
                                            grt_addr_t k_cache, grt_addr_t v_cache,
                                            grt_addr_t block_tables, uint32_t max_blocks_per_seq,
                                            grt_addr_t seq_lens,
                                            uint32_t page_size, uint32_t max_num_pages,
                                            grt_addr_t out_packed,
                                            uint32_t derive_q_start,
                                            uint32_t kv_format,
                                            grt_addr_t k_scale_cache, grt_addr_t v_scale_cache,
                                            size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_paged_attention_dynamic_sram")
  if (!cfg) throw std::invalid_argument("grt_op_paged_attention_dynamic_sram: null cfg");
  gaudirt::ops::AttentionConfig ac{};
  ac.num_q_heads = cfg->num_q_heads;
  ac.num_kv_heads = cfg->num_kv_heads;
  ac.head_dim = cfg->head_dim;
  ac.q_len = cfg->q_len;
  ac.kv_len = cfg->kv_len;
  ac.tile_q = cfg->tile_q;
  ac.tile_k = cfg->tile_k;
  ac.scale = cfg->scale;
  ac.use_custom_scale = (cfg->use_custom_scale != 0u);
  ac.softcap = cfg->softcap;
  ac.causal = (cfg->causal != 0u);
  ac.window_size = cfg->window_size;
  ac.q_start_offset = cfg->q_start_offset;
  ac.dynamic_kv_len = (cfg->dynamic_kv_len != 0u);
  ac.q_layout = to_kv_layout(cfg->q_layout);
  ac.kv_layout = to_kv_layout(cfg->kv_layout);
  ac.out_layout = to_kv_layout(cfg->out_layout);
  auto& sram = sram_locked(ctx);
  const auto plan = gaudirt::ops::AttentionPlan::plan_auto(ac, sram.available_aligned(256u));
  gaudirt::ops::paged_attention_dynamic_sram(
      stream_locked(ctx), cache_locked(ctx), sram, plan, batch_size,
      to_addr_ref(q_packed), to_addr_ref(k_cache), to_addr_ref(v_cache),
      to_addr_ref(block_tables), max_blocks_per_seq, to_addr_ref(seq_lens),
      page_size, max_num_pages, to_addr_ref(out_packed),
      derive_q_start != 0u, to_kv_format(kv_format),
      to_addr_ref(k_scale_cache), to_addr_ref(v_scale_cache));
  if (out_sram_bytes) *out_sram_bytes = plan.sram_bytes_required;
  GRT_OP_CATCH()
}

int32_t grt_op_sparse_kv_attention_sram(grt_context_t* ctx,
                                        grt_addr_t q,
                                        grt_addr_t k_cache_a, grt_addr_t indices_a, grt_addr_t lengths_a,
                                        grt_addr_t k_cache_b, grt_addr_t indices_b, grt_addr_t lengths_b,
                                        grt_addr_t attn_sink, grt_addr_t out,
                                        uint32_t num_tokens, uint32_t num_q_heads, uint32_t head_dim,
                                        uint32_t num_slots_a, uint32_t k_a,
                                        uint32_t num_slots_b, uint32_t k_b,
                                        float scale, grt_addr_t out_lse,
                                        uint32_t kv_format,
                                        grt_addr_t k_scale_a, grt_addr_t k_scale_b,
                                        size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_sparse_kv_attention_sram")
  const size_t sb = gaudirt::ops::sparse_kv_attention_sram(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(q), to_addr_ref(k_cache_a), to_addr_ref(indices_a), to_addr_ref(lengths_a),
      to_addr_ref(k_cache_b), to_addr_ref(indices_b), to_addr_ref(lengths_b),
      to_addr_ref(attn_sink), to_addr_ref(out),
      num_tokens, num_q_heads, head_dim, num_slots_a, k_a, num_slots_b, k_b,
      scale, to_addr_ref(out_lse), to_kv_format(kv_format),
      to_addr_ref(k_scale_a), to_addr_ref(k_scale_b));
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_sliding_window_attention_sram(grt_context_t* ctx,
                                             grt_addr_t q, grt_addr_t k_cache, grt_addr_t kv_slots,
                                             const uint32_t* cu_seqlens_q,
                                             const uint32_t* cu_seqlens_kv,
                                             uint32_t batch_size,
                                             grt_addr_t attn_sink, grt_addr_t out, grt_addr_t out_lse,
                                             uint32_t num_tokens, uint32_t num_q_heads,
                                             uint32_t head_dim, uint32_t num_slots,
                                             uint32_t total_kv, uint32_t window_size,
                                             float scale, uint32_t kv_format,
                                             grt_addr_t k_scale,
                                             size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_sliding_window_attention_sram")
  const size_t sb = gaudirt::ops::sliding_window_attention_sram(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(q), to_addr_ref(k_cache), to_addr_ref(kv_slots),
      cu_seqlens_q, cu_seqlens_kv, batch_size,
      to_addr_ref(attn_sink), to_addr_ref(out), to_addr_ref(out_lse),
      num_tokens, num_q_heads, head_dim, num_slots, total_kv, window_size, scale,
      to_kv_format(kv_format), to_addr_ref(k_scale));
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_merge_attention_outputs(grt_context_t* ctx,
                                       grt_addr_t out_a, grt_addr_t lse_a,
                                       grt_addr_t out_b, grt_addr_t lse_b,
                                       grt_addr_t out, uint32_t rows, uint32_t head_dim) {
  GRT_OP_TRY(ctx, "grt_op_merge_attention_outputs")
  gaudirt::ops::merge_attention_outputs(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(out_a), to_addr_ref(lse_a), to_addr_ref(out_b), to_addr_ref(lse_b),
      to_addr_ref(out), rows, head_dim);
  GRT_OP_CATCH()
}

int32_t grt_op_weighted_relu_reduce(grt_context_t* ctx,
                                    grt_addr_t scores, grt_addr_t weights, grt_addr_t out,
                                    uint32_t rows, uint32_t num_heads, uint32_t width,
                                    uint32_t weights_dtype) {
  GRT_OP_TRY(ctx, "grt_op_weighted_relu_reduce")
  gaudirt::ops::weighted_relu_reduce(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(scores), to_addr_ref(weights), to_addr_ref(out),
      rows, num_heads, width, to_dtype(weights_dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_gather_strided_2d(grt_context_t* ctx,
                                 grt_addr_t table, grt_addr_t row_ids, grt_addr_t col_ids,
                                 grt_addr_t row_lens, grt_addr_t out,
                                 uint32_t batch, uint32_t out_cols,
                                 uint32_t num_table_rows, uint32_t table_cols,
                                 uint32_t col_stride, uint32_t val_shift) {
  GRT_OP_TRY(ctx, "grt_op_gather_strided_2d")
  gaudirt::ops::gather_strided_2d(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(table), to_addr_ref(row_ids), to_addr_ref(col_ids),
      to_addr_ref(row_lens), to_addr_ref(out),
      batch, out_cols, num_table_rows, table_cols, col_stride, val_shift);
  GRT_OP_CATCH()
}

int32_t grt_op_paged_block_expand_2d(grt_context_t* ctx,
                                     grt_addr_t table, grt_addr_t row_ids,
                                     grt_addr_t blocks, grt_addr_t row_lens,
                                     grt_addr_t out_slots, grt_addr_t out_cols,
                                     grt_addr_t out_cand_lens,
                                     uint32_t batch, uint32_t k_blocks, uint32_t block_size,
                                     uint32_t max_cols, uint32_t num_table_rows,
                                     uint32_t table_cols, uint32_t col_stride,
                                     uint32_t val_shift, uint32_t page_size,
                                     int32_t invalid_col_val) {
  GRT_OP_TRY(ctx, "grt_op_paged_block_expand_2d")
  gaudirt::ops::paged_block_expand_2d(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(table), to_addr_ref(row_ids), to_addr_ref(blocks), to_addr_ref(row_lens),
      to_addr_ref(out_slots), to_addr_ref(out_cols), to_addr_ref(out_cand_lens),
      batch, k_blocks, block_size, max_cols, num_table_rows, table_cols,
      col_stride, val_shift, page_size, invalid_col_val);
  GRT_OP_CATCH()
}

int32_t grt_op_gather_sort_pairs_i32(grt_context_t* ctx,
                                     grt_addr_t keys, grt_addr_t vals, grt_addr_t picks,
                                     grt_addr_t out_vals, grt_addr_t out_keys,
                                     uint32_t batch, uint32_t in_width, uint32_t k,
                                     int32_t invalid_key,
                                     size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_gather_sort_pairs_i32")
  const size_t sb = gaudirt::ops::gather_sort_pairs_i32(
      stream_locked(ctx), cache_locked(ctx), &sram_locked(ctx),
      to_addr_ref(keys), to_addr_ref(vals), to_addr_ref(picks),
      to_addr_ref(out_vals), to_addr_ref(out_keys),
      batch, in_width, k, invalid_key);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_paged_weighted_score_topk(grt_context_t* ctx,
                                         grt_addr_t q, grt_addr_t weights, grt_addr_t k_pool,
                                         grt_addr_t slot_table, grt_addr_t req_rows,
                                         grt_addr_t row_lens,
                                         grt_addr_t out_topk_vals, grt_addr_t out_topk_idx,
                                         grt_addr_t out_block_max,
                                         uint32_t batch, uint32_t num_heads, uint32_t head_dim,
                                         uint32_t num_pool_rows, uint32_t max_cols, uint32_t k,
                                         uint32_t weights_dtype,
                                         uint32_t num_table_rows, uint32_t table_cols,
                                         uint32_t slot_stride, uint32_t slot_shift,
                                         uint32_t block_size, uint32_t kv_format,
                                         grt_addr_t k_scale_pool,
                                         size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_paged_weighted_score_topk")
  const size_t sb = gaudirt::ops::paged_weighted_score_topk(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(q), to_addr_ref(weights), to_addr_ref(k_pool),
      to_addr_ref(slot_table), to_addr_ref(req_rows), to_addr_ref(row_lens),
      to_addr_ref(out_topk_vals), to_addr_ref(out_topk_idx), to_addr_ref(out_block_max),
      batch, num_heads, head_dim, num_pool_rows, max_cols, k,
      to_dtype(weights_dtype), num_table_rows, table_cols, slot_stride, slot_shift,
      block_size, to_kv_format(kv_format), to_addr_ref(k_scale_pool));
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_causal_conv1d_prefill(grt_context_t* ctx,
                                     const grt_causal_conv1d_cfg_t* cfg,
                                     grt_addr_t x, grt_addr_t weight, grt_addr_t bias,
                                     grt_addr_t query_start_loc, grt_addr_t cache_indices,
                                     grt_addr_t has_initial_state,
                                     grt_addr_t conv_state, grt_addr_t out,
                                     uint32_t num_tokens, uint32_t batch_size,
                                     uint32_t x_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_causal_conv1d_prefill")
  if (!cfg) throw std::invalid_argument("grt_op_causal_conv1d_prefill: null cfg");
  gaudirt::ops::causal_conv1d_prefill(
      stream_locked(ctx), cache_locked(ctx), to_conv1d_cfg(*cfg),
      to_addr_ref(x), to_addr_ref(weight), to_addr_ref(bias),
      to_addr_ref(query_start_loc), to_addr_ref(cache_indices), to_addr_ref(has_initial_state),
      to_addr_ref(conv_state), to_addr_ref(out), num_tokens, batch_size, x_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_causal_conv1d_update(grt_context_t* ctx,
                                    const grt_causal_conv1d_cfg_t* cfg,
                                    grt_addr_t x, grt_addr_t weight, grt_addr_t bias,
                                    grt_addr_t state_indices,
                                    grt_addr_t conv_state, grt_addr_t out,
                                    uint32_t batch_size, uint32_t x_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_causal_conv1d_update")
  if (!cfg) throw std::invalid_argument("grt_op_causal_conv1d_update: null cfg");
  gaudirt::ops::causal_conv1d_update(
      stream_locked(ctx), cache_locked(ctx), to_conv1d_cfg(*cfg),
      to_addr_ref(x), to_addr_ref(weight), to_addr_ref(bias),
      to_addr_ref(state_indices), to_addr_ref(conv_state), to_addr_ref(out),
      batch_size, x_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_causal_conv1d_verify(grt_context_t* ctx,
                                    const grt_causal_conv1d_cfg_t* cfg,
                                    grt_addr_t x, grt_addr_t weight, grt_addr_t bias,
                                    grt_addr_t state_indices,
                                    grt_addr_t conv_state, grt_addr_t inter_conv,
                                    grt_addr_t out, grt_addr_t parent_idx,
                                    uint32_t batch_size, uint32_t draft_tokens,
                                    uint32_t inter_slots, uint32_t x_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_causal_conv1d_verify")
  if (!cfg) throw std::invalid_argument("grt_op_causal_conv1d_verify: null cfg");
  gaudirt::ops::causal_conv1d_verify(
      stream_locked(ctx), cache_locked(ctx), to_conv1d_cfg(*cfg),
      to_addr_ref(x), to_addr_ref(weight), to_addr_ref(bias),
      to_addr_ref(state_indices), to_addr_ref(conv_state), to_addr_ref(inter_conv),
      to_addr_ref(out), to_addr_ref(parent_idx),
      batch_size, draft_tokens, inter_slots, x_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_delta_rule_prepare_gates(grt_context_t* ctx,
                                        grt_addr_t a_raw, grt_addr_t b_raw,
                                        grt_addr_t a_log, grt_addr_t dt_bias,
                                        grt_addr_t out_log_decay, grt_addr_t out_beta,
                                        uint32_t num_tokens, uint32_t num_v_heads,
                                        uint32_t raw_dtype, uint32_t param_dtype,
                                        uint32_t a_row_stride, uint32_t b_row_stride) {
  GRT_OP_TRY(ctx, "grt_op_delta_rule_prepare_gates")
  gaudirt::ops::delta_rule_prepare_gates(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(a_raw), to_addr_ref(b_raw), to_addr_ref(a_log), to_addr_ref(dt_bias),
      to_addr_ref(out_log_decay), to_addr_ref(out_beta),
      num_tokens, num_v_heads, to_dtype(raw_dtype), to_dtype(param_dtype),
      a_row_stride, b_row_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_delta_rule_recurrent(grt_context_t* ctx,
                                    const grt_delta_rule_cfg_t* cfg,
                                    grt_addr_t q, grt_addr_t k, grt_addr_t v,
                                    grt_addr_t log_decay, grt_addr_t beta,
                                    grt_addr_t query_start_loc, grt_addr_t cache_indices,
                                    grt_addr_t has_initial_state,
                                    grt_addr_t ssm_state, grt_addr_t out,
                                    uint32_t num_tokens, uint32_t batch_size,
                                    uint32_t q_tok_stride, uint32_t k_tok_stride,
                                    uint32_t v_tok_stride) {
  GRT_OP_TRY(ctx, "grt_op_delta_rule_recurrent")
  if (!cfg) throw std::invalid_argument("grt_op_delta_rule_recurrent: null cfg");
  gaudirt::ops::delta_rule_recurrent(
      stream_locked(ctx), cache_locked(ctx), to_delta_cfg(*cfg),
      to_addr_ref(q), to_addr_ref(k), to_addr_ref(v),
      to_addr_ref(log_decay), to_addr_ref(beta),
      to_addr_ref(query_start_loc), to_addr_ref(cache_indices), to_addr_ref(has_initial_state),
      to_addr_ref(ssm_state), to_addr_ref(out),
      num_tokens, batch_size, q_tok_stride, k_tok_stride, v_tok_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_delta_rule_prefill_wy(grt_context_t* ctx,
                                     const grt_delta_rule_cfg_t* cfg,
                                     grt_addr_t q, grt_addr_t k, grt_addr_t v,
                                     grt_addr_t log_decay, grt_addr_t beta,
                                     grt_addr_t query_start_loc, grt_addr_t cache_indices,
                                     grt_addr_t has_initial_state,
                                     grt_addr_t ssm_state, grt_addr_t out,
                                     uint32_t num_tokens, uint32_t batch_size,
                                     uint32_t q_tok_stride, uint32_t k_tok_stride,
                                     uint32_t v_tok_stride,
                                     size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_delta_rule_prefill_wy")
  if (!cfg) throw std::invalid_argument("grt_op_delta_rule_prefill_wy: null cfg");
  auto& sram = sram_locked(ctx);
  const auto plan = gaudirt::ops::DeltaRulePlan::plan(
      to_delta_cfg(*cfg), num_tokens, batch_size, sram.available_aligned(256u));
  gaudirt::ops::delta_rule_prefill_wy(
      stream_locked(ctx), cache_locked(ctx), sram, plan,
      to_addr_ref(q), to_addr_ref(k), to_addr_ref(v),
      to_addr_ref(log_decay), to_addr_ref(beta),
      to_addr_ref(query_start_loc), to_addr_ref(cache_indices), to_addr_ref(has_initial_state),
      to_addr_ref(ssm_state), to_addr_ref(out), q_tok_stride, k_tok_stride, v_tok_stride);
  if (out_sram_bytes) *out_sram_bytes = plan.sram_workspace_bytes;
  GRT_OP_CATCH()
}

int32_t grt_op_delta_rule_verify(grt_context_t* ctx,
                                 const grt_delta_rule_cfg_t* cfg,
                                 grt_addr_t q, grt_addr_t k, grt_addr_t v,
                                 grt_addr_t log_decay, grt_addr_t beta,
                                 grt_addr_t cache_indices,
                                 grt_addr_t ssm_state, grt_addr_t inter_ssm,
                                 grt_addr_t out, grt_addr_t parent_idx,
                                 uint32_t batch_size, uint32_t draft_tokens,
                                 uint32_t inter_slots,
                                 uint32_t q_tok_stride, uint32_t k_tok_stride,
                                 uint32_t v_tok_stride) {
  GRT_OP_TRY(ctx, "grt_op_delta_rule_verify")
  if (!cfg) throw std::invalid_argument("grt_op_delta_rule_verify: null cfg");
  gaudirt::ops::delta_rule_verify(
      stream_locked(ctx), cache_locked(ctx), to_delta_cfg(*cfg),
      to_addr_ref(q), to_addr_ref(k), to_addr_ref(v),
      to_addr_ref(log_decay), to_addr_ref(beta),
      to_addr_ref(cache_indices), to_addr_ref(ssm_state), to_addr_ref(inter_ssm),
      to_addr_ref(out), to_addr_ref(parent_idx),
      batch_size, draft_tokens, inter_slots, q_tok_stride, k_tok_stride, v_tok_stride);
  GRT_OP_CATCH()
}

int32_t grt_op_state_pool_spec_commit(grt_context_t* ctx,
                                      grt_addr_t dst_pool, grt_addr_t src_inter,
                                      grt_addr_t dst_slots, grt_addr_t src_steps,
                                      grt_addr_t track_dst_slots, grt_addr_t track_src_steps,
                                      uint32_t num_layers, uint32_t dst_num_slots,
                                      uint32_t inter_num_slots, uint32_t draft_tokens,
                                      uint32_t state_bytes, uint32_t batch_size,
                                      int32_t pad_slot_id) {
  GRT_OP_TRY(ctx, "grt_op_state_pool_spec_commit")
  gaudirt::ops::state_pool_spec_commit(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(dst_pool), to_addr_ref(src_inter),
      to_addr_ref(dst_slots), to_addr_ref(src_steps),
      to_addr_ref(track_dst_slots), to_addr_ref(track_src_steps),
      num_layers, dst_num_slots, inter_num_slots, draft_tokens,
      state_bytes, batch_size, pad_slot_id);
  GRT_OP_CATCH()
}

int32_t grt_op_stream_mix_combine(grt_context_t* ctx,
                                  grt_addr_t x, grt_addr_t weights, grt_addr_t out,
                                  uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim) {
  GRT_OP_TRY(ctx, "grt_op_stream_mix_combine")
  gaudirt::ops::stream_mix_combine(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(x), to_addr_ref(weights), to_addr_ref(out),
      num_tokens, num_streams, hidden_dim);
  GRT_OP_CATCH()
}

int32_t grt_op_stream_mix_post(grt_context_t* ctx,
                               grt_addr_t y, grt_addr_t residual,
                               grt_addr_t post_weights, grt_addr_t comb_matrix,
                               grt_addr_t out,
                               uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim) {
  GRT_OP_TRY(ctx, "grt_op_stream_mix_post")
  gaudirt::ops::stream_mix_post(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(y), to_addr_ref(residual), to_addr_ref(post_weights),
      to_addr_ref(comb_matrix), to_addr_ref(out), num_tokens, num_streams, hidden_dim);
  GRT_OP_CATCH()
}

int32_t grt_op_stream_mix_sinkhorn(grt_context_t* ctx,
                                   grt_addr_t mixes, grt_addr_t scale, grt_addr_t base,
                                   grt_addr_t out_pre, grt_addr_t out_post, grt_addr_t out_comb,
                                   uint32_t num_tokens, uint32_t num_streams,
                                   uint32_t sinkhorn_iters, float eps) {
  GRT_OP_TRY(ctx, "grt_op_stream_mix_sinkhorn")
  gaudirt::ops::stream_mix_sinkhorn(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(mixes), to_addr_ref(scale), to_addr_ref(base),
      to_addr_ref(out_pre), to_addr_ref(out_post), to_addr_ref(out_comb),
      num_tokens, num_streams, sinkhorn_iters, eps);
  GRT_OP_CATCH()
}

int32_t grt_op_stream_mix_stats(grt_context_t* ctx,
                                grt_addr_t x_bf16, grt_addr_t proj_weight_f32,
                                grt_addr_t scale_f32, grt_addr_t base_f32,
                                grt_addr_t out_pre, grt_addr_t out_post, grt_addr_t out_comb,
                                uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim,
                                uint32_t sinkhorn_iters, float rms_eps, float eps,
                                size_t* out_sram_bytes) {
  GRT_OP_TRY(ctx, "grt_op_stream_mix_stats")
  const size_t sb = gaudirt::ops::stream_mix_stats(
      stream_locked(ctx), cache_locked(ctx), sram_locked(ctx),
      to_addr_ref(x_bf16), to_addr_ref(proj_weight_f32),
      to_addr_ref(scale_f32), to_addr_ref(base_f32),
      to_addr_ref(out_pre), to_addr_ref(out_post), to_addr_ref(out_comb),
      num_tokens, num_streams, hidden_dim, sinkhorn_iters, rms_eps, eps);
  if (out_sram_bytes) *out_sram_bytes = sb;
  GRT_OP_CATCH()
}

int32_t grt_op_apply_vocab_bitmask(grt_context_t* ctx,
                                   grt_addr_t logits_in, grt_addr_t bitmask, grt_addr_t logits_out,
                                   uint32_t rows, uint32_t vocab_size,
                                   uint32_t mask_words, uint32_t active_cols,
                                   uint32_t mask_tail, uint32_t dtype) {
  GRT_OP_TRY(ctx, "grt_op_apply_vocab_bitmask")
  gaudirt::ops::apply_vocab_bitmask(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(logits_in), to_addr_ref(bitmask), to_addr_ref(logits_out),
      rows, vocab_size, mask_words, active_cols, mask_tail != 0u, to_dtype(dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_sample_vocab(grt_context_t* ctx,
                            grt_addr_t logits, grt_addr_t temperatures, grt_addr_t top_ps,
                            grt_addr_t top_ks, grt_addr_t min_ps, grt_addr_t seeds,
                            grt_addr_t out_ids,
                            uint32_t rows, uint32_t vocab_size,
                            uint32_t dtype, uint32_t nan_to_neg_inf,
                            grt_addr_t out_chosen_logit, grt_addr_t out_logsumexp,
                            uint32_t logprob_unscaled) {
  GRT_OP_TRY(ctx, "grt_op_sample_vocab")
  gaudirt::ops::sample_vocab(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(logits), to_addr_ref(temperatures), to_addr_ref(top_ps),
      to_addr_ref(top_ks), to_addr_ref(min_ps), to_addr_ref(seeds), to_addr_ref(out_ids),
      rows, vocab_size, to_dtype(dtype), nan_to_neg_inf != 0u,
      to_addr_ref(out_chosen_logit), to_addr_ref(out_logsumexp), logprob_unscaled != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_top_k_renorm_prob(grt_context_t* ctx,
                                 grt_addr_t probs_in, grt_addr_t top_ks, grt_addr_t probs_out,
                                 uint32_t rows, uint32_t vocab_size, uint32_t dtype) {
  GRT_OP_TRY(ctx, "grt_op_top_k_renorm_prob")
  gaudirt::ops::top_k_renorm_prob(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(probs_in), to_addr_ref(top_ks), to_addr_ref(probs_out),
      rows, vocab_size, to_dtype(dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_top_p_renorm_prob(grt_context_t* ctx,
                                 grt_addr_t probs_in, grt_addr_t top_ps, grt_addr_t probs_out,
                                 uint32_t rows, uint32_t vocab_size, uint32_t dtype) {
  GRT_OP_TRY(ctx, "grt_op_top_p_renorm_prob")
  gaudirt::ops::top_p_renorm_prob(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(probs_in), to_addr_ref(top_ps), to_addr_ref(probs_out),
      rows, vocab_size, to_dtype(dtype));
  GRT_OP_CATCH()
}

int32_t grt_op_build_verify_tree(grt_context_t* ctx,
                                 grt_addr_t top_scores_index, grt_addr_t parent_list,
                                 grt_addr_t seq_lens,
                                 grt_addr_t out_positions, grt_addr_t out_retrieve_index,
                                 grt_addr_t out_retrieve_next, grt_addr_t out_retrieve_sib,
                                 grt_addr_t out_tree_mask,
                                 uint32_t batch_size, uint32_t topk, uint32_t spec_steps,
                                 uint32_t num_verify_tokens, uint32_t parent_len) {
  GRT_OP_TRY(ctx, "grt_op_build_verify_tree")
  gaudirt::ops::build_verify_tree(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(top_scores_index), to_addr_ref(parent_list), to_addr_ref(seq_lens),
      to_addr_ref(out_positions), to_addr_ref(out_retrieve_index),
      to_addr_ref(out_retrieve_next), to_addr_ref(out_retrieve_sib), to_addr_ref(out_tree_mask),
      batch_size, topk, spec_steps, num_verify_tokens, parent_len);
  GRT_OP_CATCH()
}

int32_t grt_op_verify_tree_greedy(grt_context_t* ctx,
                                  grt_addr_t candidates, grt_addr_t retrieve_index,
                                  grt_addr_t retrieve_next_token, grt_addr_t retrieve_next_sib,
                                  grt_addr_t target_predict,
                                  grt_addr_t out_predicts, grt_addr_t out_accept_index,
                                  grt_addr_t out_accept_num,
                                  uint32_t batch_size, uint32_t num_verify_tokens,
                                  uint32_t max_accept) {
  GRT_OP_TRY(ctx, "grt_op_verify_tree_greedy")
  gaudirt::ops::verify_tree_greedy(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(candidates), to_addr_ref(retrieve_index),
      to_addr_ref(retrieve_next_token), to_addr_ref(retrieve_next_sib),
      to_addr_ref(target_predict), to_addr_ref(out_predicts),
      to_addr_ref(out_accept_index), to_addr_ref(out_accept_num),
      batch_size, num_verify_tokens, max_accept);
  GRT_OP_CATCH()
}

int32_t grt_op_verify_tree_sample_v2(grt_context_t* ctx,
                                     grt_addr_t candidates, grt_addr_t retrieve_index,
                                     grt_addr_t retrieve_next_token, grt_addr_t retrieve_next_sib,
                                     grt_addr_t uniform_samples, grt_addr_t final_uniform,
                                     grt_addr_t target_probs, grt_addr_t draft_probs,
                                     grt_addr_t out_predicts, grt_addr_t out_accept_index,
                                     grt_addr_t out_accept_num,
                                     uint32_t batch_size, uint32_t num_verify_tokens,
                                     uint32_t max_accept, uint32_t vocab_size,
                                     uint32_t uniform_cols, uint32_t draft_cols,
                                     float threshold_single, float threshold_acc,
                                     uint32_t use_rejection) {
  GRT_OP_TRY(ctx, "grt_op_verify_tree_sample_v2")
  gaudirt::ops::verify_tree_sample(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(candidates), to_addr_ref(retrieve_index),
      to_addr_ref(retrieve_next_token), to_addr_ref(retrieve_next_sib),
      to_addr_ref(uniform_samples), to_addr_ref(final_uniform),
      to_addr_ref(target_probs), to_addr_ref(draft_probs),
      to_addr_ref(out_predicts), to_addr_ref(out_accept_index), to_addr_ref(out_accept_num),
      batch_size, num_verify_tokens, max_accept, vocab_size, uniform_cols, draft_cols,
      threshold_single, threshold_acc, use_rejection != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_fp4_fake_quant(grt_context_t* ctx,
                              grt_addr_t src, grt_addr_t dst,
                              uint32_t num_elems, uint32_t dtype,
                              uint32_t scale_mode) {
  GRT_OP_TRY(ctx, "grt_op_fp4_fake_quant")
  gaudirt::ops::fp4_fake_quant(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(src), to_addr_ref(dst),
      num_elems, to_dtype(dtype), scale_mode);
  GRT_OP_CATCH()
}

int32_t grt_op_flatten_2d_checked(grt_context_t* ctx,
                                  grt_addr_t idx0, grt_addr_t idx1, grt_addr_t out,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t size0, uint32_t size1,
                                  uint32_t i0_wide, uint32_t i1_wide,
                                  uint32_t mode0, uint32_t mode1) {
  GRT_OP_TRY(ctx, "grt_op_flatten_2d_checked")
  gaudirt::ops::flatten_2d_checked(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(idx0), to_addr_ref(idx1), to_addr_ref(out),
      rows, cols, size0, size1,
      i0_wide != 0u, i1_wide != 0u, mode0, mode1);
  GRT_OP_CATCH()
}

int32_t grt_op_logits_bias_sample_partial(grt_context_t* ctx,
                                          grt_addr_t base_logits, grt_addr_t bias,
                                          grt_addr_t temperatures, grt_addr_t offset_buf,
                                          grt_addr_t logits_out, grt_addr_t partials,
                                          uint32_t rows, uint32_t width, uint32_t padded,
                                          uint32_t vocab_start, uint32_t parts,
                                          uint64_t key, uint32_t step,
                                          uint32_t base_dtype, uint32_t bias_dtype,
                                          uint32_t step_dtype,
                                          uint32_t has_bias, uint32_t store_logits,
                                          uint32_t do_select, uint32_t sample_enabled) {
  GRT_OP_TRY(ctx, "grt_op_logits_bias_sample_partial")
  gaudirt::ops::logits_bias_sample_partial(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(base_logits), to_addr_ref(bias),
      to_addr_ref(temperatures), to_addr_ref(offset_buf),
      to_addr_ref(logits_out), to_addr_ref(partials),
      rows, width, padded, vocab_start, parts, key, step,
      to_dtype(base_dtype), to_dtype(bias_dtype), to_dtype(step_dtype),
      has_bias != 0u, store_logits != 0u, do_select != 0u, sample_enabled != 0u);
  GRT_OP_CATCH()
}

int32_t grt_op_logits_bias_sample_finish(grt_context_t* ctx,
                                         grt_addr_t gathered, grt_addr_t result,
                                         uint32_t rows, uint32_t parts, uint32_t world) {
  GRT_OP_TRY(ctx, "grt_op_logits_bias_sample_finish")
  gaudirt::ops::logits_bias_sample_finish(
      stream_locked(ctx), cache_locked(ctx),
      to_addr_ref(gathered), to_addr_ref(result),
      rows, parts, world);
  GRT_OP_CATCH()
}

}  // extern "C"
