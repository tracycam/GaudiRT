// SPDX-License-Identifier: Apache-2.0
// Pure-host + device C11 planner & layout helpers (zero Device/SCAL dependencies).
#include "gaudirt/c_ops.h"
#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/moe_plan.hpp"

#include <exception>
#include <stdexcept>
#include <string>

#if defined(GAUDIRT_HOST_ONLY_C_PLANNER)
#include <cstdlib>
#include <cstring>
#include "profiler_math.hpp"
namespace {
thread_local std::string g_host_last_error;
}
extern "C" const char* grt_last_error(void) { return g_host_last_error.c_str(); }
extern "C" int32_t grt_profiler_empty_report_json(char** out_json) {
  if (!out_json) {
    try { g_host_last_error = "grt_profiler_empty_report_json: null out_json"; } catch (...) {}
    return GRT_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  try {
    const std::string json = gaudirt::detail::format_prof_report_json(gaudirt::detail::ProfReport{});
    auto* buf = static_cast<char*>(std::malloc(json.size() + 1u));
    if (!buf) return GRT_ERR_RUNTIME;
    std::memcpy(buf, json.data(), json.size() + 1u);
    *out_json = buf;
    return GRT_OK;
  } catch (const std::exception& e) {
    try { g_host_last_error = e.what(); } catch (...) {}
    return GRT_ERR_RUNTIME;
  }
}
extern "C" void grt_profiler_free_string(char* str) { std::free(str); }
static void set_plan_err(const char* msg) noexcept {
  try { g_host_last_error = msg ? msg : ""; } catch (...) {}
}
#else
#include "c_api/gaudirt_c_internal.hpp"
static void set_plan_err(const char* msg) noexcept {
  gaudirt::capi_internal::set_error(msg);
}
#endif

namespace {

gaudirt::ops::MoeConfig to_cpp_moe_config(const grt_moe_config_t& c) {
  gaudirt::ops::MoeConfig m{};
  m.num_tokens = c.num_tokens;
  m.hidden_dim = c.hidden_dim;
  m.inter_dim = c.inter_dim;
  m.num_experts = c.num_experts;
  m.top_k = c.top_k;
  m.local_begin = c.local_begin;
  m.local_experts = c.local_experts;
  switch (c.quant_mode) {
    case GRT_MOE_QUANT_BF16:         m.quant_mode = gaudirt::ops::MoeQuantMode::BF16; break;
    case GRT_MOE_QUANT_BLOCKFP8_128: m.quant_mode = gaudirt::ops::MoeQuantMode::BlockFP8_128; break;
    case GRT_MOE_QUANT_MXFP4:        m.quant_mode = gaudirt::ops::MoeQuantMode::MXFP4; break;
    default: throw std::invalid_argument("grt_moe_plan_compute: invalid quant_mode");
  }
  switch (c.scoring_mode) {
    case GRT_MOE_SCORE_SOFTMAX:       m.scoring_mode = gaudirt::ops::MoeScoringMode::Softmax; break;
    case GRT_MOE_SCORE_SIGMOID:       m.scoring_mode = gaudirt::ops::MoeScoringMode::Sigmoid; break;
    case GRT_MOE_SCORE_SQRT_SOFTPLUS: m.scoring_mode = gaudirt::ops::MoeScoringMode::SqrtSoftplus; break;
    default: throw std::invalid_argument("grt_moe_plan_compute: invalid scoring_mode");
  }
  switch (c.act_mode) {
    case GRT_MOE_ACT_SILU:      m.act_mode = gaudirt::ops::MoeActMode::SiLU; break;
    case GRT_MOE_ACT_SILU_OAI:  m.act_mode = gaudirt::ops::MoeActMode::SiLU_OAI; break;
    case GRT_MOE_ACT_GELU_TANH: m.act_mode = gaudirt::ops::MoeActMode::GeLU_Tanh; break;
    default: throw std::invalid_argument("grt_moe_plan_compute: invalid act_mode");
  }
  switch (c.exec_mode) {
    case GRT_MOE_EXEC_AUTO:          m.exec_mode = gaudirt::ops::MoeExecMode::Auto; break;
    case GRT_MOE_EXEC_VPU_STREAMING: m.exec_mode = gaudirt::ops::MoeExecMode::VpuStreaming; break;
    case GRT_MOE_EXEC_HYBRID_MME:    m.exec_mode = gaudirt::ops::MoeExecMode::HybridMme; break;
    default: throw std::invalid_argument("grt_moe_plan_compute: invalid exec_mode");
  }
  m.mme_capacity = c.mme_capacity;
  m.renormalize = (c.renormalize != 0u);
  m.routed_scale = c.routed_scale;
  m.clamp_limit = c.clamp_limit;
  if (c.out_dtype == GRT_DTYPE_BF16) {
    m.out_dtype = gaudirt::DType::BF16;
  } else if (c.out_dtype == GRT_DTYPE_FP32) {
    m.out_dtype = gaudirt::DType::FP32;
  } else {
    throw std::invalid_argument("grt_moe_plan_compute: out_dtype must be BF16 or FP32");
  }
  return m;
}

}  // namespace

extern "C" {

int32_t grt_moe_plan_compute_v2(const grt_moe_config_t* cfg,
                                uint32_t max_local_pairs,
                                size_t sram_capacity_bytes,
                                grt_moe_plan_info_t* out_plan) {
  set_plan_err("");
  if (!cfg || !out_plan) {
    set_plan_err("grt_moe_plan_compute_v2: null argument");
    return GRT_ERR_INVALID_ARG;
  }
  try {
    auto mcfg = to_cpp_moe_config(*cfg);
    mcfg.max_local_pairs = max_local_pairs;
    const auto plan = gaudirt::ops::MoePlan::plan(mcfg, sram_capacity_bytes);
    out_plan->resolved_mode = static_cast<uint32_t>(plan.resolved_mode);
    out_plan->local_experts = plan.local_experts;
    out_plan->max_pairs = plan.max_pairs;
    out_plan->max_groups = plan.max_groups;
    out_plan->i_pad = plan.i_pad;
    out_plan->h_pad = plan.h_pad;
    out_plan->mme_cap = plan.mme_cap;
    out_plan->mme_num_tiles = plan.mme_num_tiles;
    out_plan->mme_zero_overflow = plan.mme_zero_overflow ? 1u : 0u;
    out_plan->mme_chunk_experts = plan.mme_chunk_experts;
    out_plan->mme_deq_w13_grp = plan.mme_deq_w13_grp;
    out_plan->mme_deq_w2_grp = plan.mme_deq_w2_grp;
    out_plan->workspace_bytes = plan.workspace_bytes;
    out_plan->sram_workspace_bytes = plan.sram_workspace_bytes;
    out_plan->fits_in_sram = plan.fits_in_sram ? 1u : 0u;
    out_plan->uses_split_sram = plan.uses_split_sram ? 1u : 0u;
    out_plan->supports_valid_tokens = plan.supports_valid_tokens ? 1u : 0u;
    return GRT_OK;
  } catch (const std::invalid_argument& e) {
    set_plan_err(e.what());
    return GRT_ERR_INVALID_ARG;
  } catch (const std::exception& e) {
    set_plan_err(e.what());
    return GRT_ERR_RUNTIME;
  }
}

int32_t grt_moe_plan_compute(const grt_moe_config_t* cfg,
                             size_t sram_capacity_bytes,
                             grt_moe_plan_info_t* out_plan) {
  return grt_moe_plan_compute_v2(cfg, /*max_local_pairs=*/0u, sram_capacity_bytes, out_plan);
}

uint32_t grt_kv_format_data_dim0(uint32_t kv_format, uint32_t head_dim) {
  switch (kv_format) {
    case GRT_KV_FORMAT_BF16:    return head_dim;
    case GRT_KV_FORMAT_FP8_143: return head_dim;
    case GRT_KV_FORMAT_MXFP4:   return head_dim / 2u;
    default:                    return 0u;
  }
}

uint64_t grt_default_data_sram_capacity(void) {
  return static_cast<uint64_t>(gaudirt::kDefaultDataSramCapacityBytes);
}

size_t grt_argmax_workspace_bytes(uint32_t rows, uint32_t cols) {
  try {
    return gaudirt::ops::argmax_workspace_bytes(rows, cols);
  } catch (...) {
    return 0u;
  }
}

}  // extern "C"
