// SPDX-License-Identifier: Apache-2.0
#include "sdpa_ops.hpp"

#include "bridge_internal.hpp"
#include "cold_recipe.hpp"
#include "eager_copy.hpp"
#include "fx_op_lowering.hpp"
#include "graph_builder.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace gaudirt::generic {
namespace {

constexpr int64_t kDefaultSdpaQSlice = 4096;
constexpr int64_t kAutoQSliceMinL = 40960;
constexpr int64_t kAutoQSliceMaxBatchHeadSeq = 600000;
constexpr float kFp8E4M3Max = 240.0f;

struct QSliceConfig {
  int64_t slice_size = kDefaultSdpaQSlice;
  bool force = false;
  bool disabled = false;
};

QSliceConfig read_q_slice_config() {
  QSliceConfig cfg{};
  if (const char* env = std::getenv("GAUDIRT_SDPA_Q_SLICE")) {
    char* end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (end && *end == '\0') {
      if (val <= 0) {
        cfg.disabled = true;
      } else {
        cfg.slice_size = static_cast<int64_t>(val);
        cfg.force = true;
      }
    }
  }
  return cfg;
}

bool fp8_sdpa_enabled() {
  const char* env = std::getenv("GAUDIRT_SDPA_FP8");
  if (!env || env[0] == '\0') return false;
  return env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y';
}

bool should_q_slice(int64_t B, int64_t H_q, int64_t L_q, bool has_mask, bool is_causal,
                    bool use_fp8, int64_t* out_slice_size) {
  if (has_mask || is_causal) return false;
  const auto cfg = read_q_slice_config();
  if (cfg.disabled) return false;
  if (cfg.force) {
    if (L_q <= cfg.slice_size) return false;
    *out_slice_size = cfg.slice_size;
    return true;
  }
  // Empirically tuned per-regime Q-slice sizes on Gaudi2 sdpa_recomp_fwd_{bf16,hf8}:
  // keeps workspace bounded (~200-600 MB) and maximizes TPC softmax / MME overlap.
  if (use_fp8) {
    if (L_q > 24576) {
      *out_slice_size = 4096;
      return true;
    }
    if (L_q >= 8192) {
      *out_slice_size = 2048;
      return true;
    }
    return false;
  }
  if (L_q > 8192 && L_q <= 24576) {
    *out_slice_size = 512;
    return true;
  }
  if (L_q > cfg.slice_size &&
      (L_q > kAutoQSliceMinL || (B * H_q * L_q) > kAutoQSliceMaxBatchHeadSeq)) {
    *out_slice_size = cfg.slice_size;
    return true;
  }
  return false;
}

std::vector<uint64_t> mask_syn_dims_4d(const at::Tensor& mask, int64_t B, int64_t H_q,
                                       int64_t L_q, int64_t L_kv) {
  const auto nd = mask.dim();
  TORCH_CHECK(nd >= 2 && nd <= 4,
              "GaudiRT SDPA: attn_mask must have rank 2..4, got ", nd);
  int64_t mb = 1, mh = 1;
  int64_t mq = mask.size(nd - 2);
  int64_t mk = mask.size(nd - 1);
  if (nd >= 3) mh = mask.size(nd - 3);
  if (nd == 4) mb = mask.size(0);
  TORCH_CHECK((mb == 1 || mb == B) && (mh == 1 || mh == H_q) &&
                  (mq == 1 || mq == L_q) && (mk == 1 || mk == L_kv),
              "GaudiRT SDPA: attn_mask shape ", mask.sizes(),
              " is not broadcastable to (", B, ", ", H_q, ", ", L_q, ", ", L_kv, ")");
  return {static_cast<uint64_t>(mk), static_cast<uint64_t>(mq),
          static_cast<uint64_t>(mh), static_cast<uint64_t>(mb)};
}

synTensor emit_seq_first_transpose_4d(SynapseGraphBuilder& builder, synTensor in,
                                      synDataType syn_t,
                                      const std::vector<uint64_t>& out_dims,
                                      synTensor target_out = nullptr) {
  synTransposeParams tp{};
  tp.tensorDim = 4;
  tp.permutation[0] = static_cast<TransposePermutationDim>(0);
  tp.permutation[1] = static_cast<TransposePermutationDim>(2);
  tp.permutation[2] = static_cast<TransposePermutationDim>(1);
  tp.permutation[3] = static_cast<TransposePermutationDim>(3);
  auto out = target_out ? target_out : builder.tensor(syn_t, out_dims, -1);
  builder.node(NodeSpec{"transpose", {in}, {out}, tp});
  return out;
}

synTensor emit_gqa_expand(SynapseGraphBuilder& builder, synTensor kv, synDataType syn_t,
                          uint64_t D, uint64_t L_kv, uint64_t H_kv, uint64_t H_q, uint64_t B,
                          synTensor target_out = nullptr) {
  if (H_q == H_kv) return kv;
  const uint64_t group = H_q / H_kv;
  auto kv5 = builder.tensor(syn_t, {D, L_kv, 1, H_kv, B}, -1);
  builder.node(NodeSpec{"reshape", {kv}, {kv5}, std::monostate{}});
  auto kv5_b = emit_broadcast_to(builder, kv5, syn_t,
                                 {D, L_kv, 1, H_kv, B}, {D, L_kv, group, H_kv, B});
  auto out = target_out ? target_out : builder.tensor(syn_t, {D, L_kv, H_q, B}, -1);
  builder.node(NodeSpec{"reshape", {kv5_b}, {out}, std::monostate{}});
  return out;
}

// Emit a 1-byte FP8 E4M3 zero tensor of the given Synapse shape via constant_hf8.
synTensor emit_zero_fp8(SynapseGraphBuilder& builder, const std::vector<uint64_t>& dims) {
  auto z = builder.tensor(syn_type_fp8_143, dims, -1);
  ns_ConstantKernel::ParamsV3 p{};
  p.constant.f = 0.0f;
  builder.node(NodeSpec{"constant_hf8", {}, {z}, p});
  return z;
}

// Dynamic per-tensor BF16 -> FP8 (E4M3, max=240.0) quantization fully on-device.
// Works on any 4D layout {D, dim1, dim2, B} (head-first or seq-first) because
// per-tensor absmax is invariant to axis permutation, GQA repetition, and zero-padding.
// Produces:
//   *out_fp8     : syn_type_fp8_143 tensor of shape {D, dim1, dim2, B}
//   *out_d_scale : syn_type_float scalar tensor of shape {1} where real ~= fp8 * d_scale
void emit_bf16_dynamic_fp8_quant(SynapseGraphBuilder& builder, synTensor x_bf16,
                                   uint64_t D, uint64_t dim1, uint64_t dim2, uint64_t B,
                                   synTensor target_fp8, synTensor target_d_scale,
                                   synTensor* out_fp8, synTensor* out_d_scale) {
  const std::vector<uint64_t> dims4{D, dim1, dim2, B};
  const uint64_t d2b = dim2 * B;

  // 1. Multi-stage parallel absmax reduction (all TPC cores parallel, never single-core 1D scan):
  //    {D, dim1, dim2*B} -> reduce axis 0 -> {dim1, dim2*B} -> reduce axis 0 -> {dim2*B} -> cast F32 -> {1}.
  auto x_abs = builder.tensor(syn_type_bf16, dims4, -1);
  builder.node(NodeSpec{"abs_fwd_bf16", {x_bf16}, {x_abs}, std::monostate{}});
  auto x_abs_3d = builder.tensor(syn_type_bf16, {D, dim1, d2b}, -1);
  builder.node(NodeSpec{"reshape", {x_abs}, {x_abs_3d}, std::monostate{}});
  auto max_d = builder.tensor(syn_type_bf16, {1, dim1, d2b}, -1);
  builder.node(NodeSpec{"reduce_max_bf16", {x_abs_3d}, {max_d}, ns_Reduction::Params{0}});
  auto max_l_in = builder.tensor(syn_type_bf16, {dim1, d2b}, -1);
  builder.node(NodeSpec{"reshape", {max_d}, {max_l_in}, std::monostate{}});
  auto max_l = builder.tensor(syn_type_bf16, {1, d2b}, -1);
  builder.node(NodeSpec{"reduce_max_bf16", {max_l_in}, {max_l}, ns_Reduction::Params{0}});
  auto max_hb_bf16 = builder.tensor(syn_type_bf16, {d2b}, -1);
  builder.node(NodeSpec{"reshape", {max_l}, {max_hb_bf16}, std::monostate{}});
  auto max_hb_f32 = emit_cast(builder, max_hb_bf16, {d2b}, at::kBFloat16, at::kFloat);
  auto amax_f32 = builder.tensor(syn_type_float, {1}, -1);
  builder.node(NodeSpec{"reduce_max_f32", {max_hb_f32}, {amax_f32}, ns_Reduction::Params{0}});

  // 2. Clamp amax >= 1e-6f; compute d_scale = amax / 240.0 and q_scale = 240.0 / amax.
  auto eps_c = emit_constant(builder, at::kFloat, {1}, 1e-6f, 0, false);
  auto amax_safe = builder.tensor(syn_type_float, {1}, -1);
  builder.node(NodeSpec{"max_fwd_f32", {amax_f32, eps_c}, {amax_safe}, std::monostate{}});

  auto fp8_max_c = emit_constant(builder, at::kFloat, {1}, kFp8E4M3Max, 0, false);
  auto d_scale = target_d_scale ? target_d_scale : builder.tensor(syn_type_float, {1}, -1);
  builder.node(NodeSpec{"div_fwd_f32", {amax_safe, fp8_max_c}, {d_scale}, std::monostate{}});

  auto q_scale_f32 = builder.tensor(syn_type_float, {1}, -1);
  builder.node(NodeSpec{"div_fwd_f32", {fp8_max_c, amax_safe}, {q_scale_f32}, std::monostate{}});
  auto q_scale_bf16 = emit_cast(builder, q_scale_f32, {1}, at::kFloat, at::kBFloat16);

  // 3. Scale BF16 tensor and round-to-nearest-even into E4M3 FP8.
  auto x_scaled = builder.tensor(syn_type_bf16, dims4, -1);
  builder.node(NodeSpec{"mult_fwd_bf16", {x_bf16, q_scale_bf16}, {x_scaled}, std::monostate{}});
  auto fp8 = target_fp8 ? target_fp8 : builder.tensor(syn_type_fp8_143, dims4, -1);
  ns_CastKernel::ParamsV3 cast_p{};
  cast_p.round_mode = CAST_ROUND_HALF_NE;
  builder.node(NodeSpec{"cast_bf16_to_hf8", {x_scaled}, {fp8}, cast_p});

  *out_fp8 = fp8;
  *out_d_scale = d_scale;
}

// Pre-transforms K, V once for Q-sliced SDPA:
//   - Optional seq-first transpose (B, L_kv, H_kv, D) -> (B, H_kv, L_kv, D)
//   - Optional GQA expansion H_kv -> H_q
//   - Optional 128-alignment right zero-padding L_kv -> L_kv_pad
//   - Optional dynamic FP8 quantization (producing k_fp8, v_fp8, d_scale_k, d_scale_v)
ColdRecipe& sdpa_prep_kv_recipe(Context& ctx, at::ScalarType dtype,
                                uint64_t B, uint64_t H_q, uint64_t H_kv,
                                uint64_t L_kv, uint64_t L_kv_pad, uint64_t D_qk, uint64_t D_v,
                                bool is_seq_first, bool quant_fp8) {
  std::string sig = "sdpa_prep_kv_v3:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" + std::to_string(H_kv) + ":" +
                    std::to_string(L_kv) + ":" + std::to_string(L_kv_pad) + ":" +
                    std::to_string(D_qk) + ":" + std::to_string(D_v) + ":" +
                    std::to_string(is_seq_first ? 1 : 0) + ":" + std::to_string(quant_fp8 ? 1 : 0);
  const size_t io_count = quant_fp8 ? 6 : 4;
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_kv_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const uint64_t pad_kv = L_kv_pad - L_kv;
    const std::vector<uint64_t> k_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_qk, H_kv, L_kv, B}
                     : std::vector<uint64_t>{D_qk, L_kv, H_kv, B};
    const std::vector<uint64_t> v_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_v, H_kv, L_kv, B}
                     : std::vector<uint64_t>{D_v, L_kv, H_kv, B};
    auto k_in = builder.tensor(syn_t, k_in_dims, 0);
    auto v_in = builder.tensor(syn_t, v_in_dims, 1);

    const synDataType out_t = quant_fp8 ? syn_type_fp8_143 : syn_t;
    auto k_out = builder.tensor(out_t, {D_qk, L_kv_pad, H_q, B}, 2);
    auto v_out = builder.tensor(out_t, {D_v, L_kv_pad, H_q, B}, 3);

    // When quant_fp8 is active, quantize compact BF16 -> 1-byte FP8 FIRST so that
    // seq-first transpose, GQA expand, and 128-alignment zero-pad all move half the bytes.
    synTensor k_cur = k_in;
    synTensor v_cur = v_in;
    const synDataType move_t = quant_fp8 ? syn_type_fp8_143 : syn_t;
    if (quant_fp8) {
      auto d_scale_k = builder.tensor(syn_type_float, {1}, 4);
      auto d_scale_v = builder.tensor(syn_type_float, {1}, 5);
      const bool quant_direct = (!is_seq_first && H_q == H_kv && pad_kv == 0);
      const uint64_t dim1 = is_seq_first ? H_kv : L_kv;
      const uint64_t dim2 = is_seq_first ? L_kv : H_kv;
      synTensor k8 = nullptr, dsk = nullptr, v8 = nullptr, dsv = nullptr;
      emit_bf16_dynamic_fp8_quant(builder, k_in, D_qk, dim1, dim2, B,
                                  quant_direct ? k_out : nullptr, d_scale_k, &k8, &dsk);
      emit_bf16_dynamic_fp8_quant(builder, v_in, D_v, dim1, dim2, B,
                                  quant_direct ? v_out : nullptr, d_scale_v, &v8, &dsv);
      k_cur = k8;
      v_cur = v8;
    }
    if (is_seq_first) {
      const bool direct_out = (H_q == H_kv && pad_kv == 0);
      k_cur = emit_seq_first_transpose_4d(builder, k_cur, move_t, {D_qk, L_kv, H_kv, B},
                                          direct_out ? k_out : nullptr);
      v_cur = emit_seq_first_transpose_4d(builder, v_cur, move_t, {D_v, L_kv, H_kv, B},
                                          direct_out ? v_out : nullptr);
    }
    if (H_q != H_kv) {
      const bool direct_out = (pad_kv == 0);
      k_cur = emit_gqa_expand(builder, k_cur, move_t, D_qk, L_kv, H_kv, H_q, B,
                              direct_out ? k_out : nullptr);
      v_cur = emit_gqa_expand(builder, v_cur, move_t, D_v, L_kv, H_kv, H_q, B,
                              direct_out ? v_out : nullptr);
    }
    if (pad_kv > 0) {
      synTensor zk = quant_fp8 ? emit_zero_fp8(builder, {D_qk, pad_kv, H_q, B})
                               : emit_constant(builder, dtype, {D_qk, pad_kv, H_q, B}, 0.0f, 0, false);
      builder.node(NodeSpec{"concat", {k_cur, zk}, {k_out}, synAxisParams{1}});

      synTensor zv = quant_fp8 ? emit_zero_fp8(builder, {D_v, pad_kv, H_q, B})
                               : emit_constant(builder, dtype, {D_v, pad_kv, H_q, B}, 0.0f, 0, false);
      builder.node(NodeSpec{"concat", {v_cur, zv}, {v_out}, synAxisParams{1}});
    } else if (!quant_fp8 && !is_seq_first && H_q == H_kv) {
      builder.node(NodeSpec{"identity", {k_cur}, {k_out}, std::monostate{}});
      builder.node(NodeSpec{"identity", {v_cur}, {v_out}, std::monostate{}});
    }
  });
}

// In-graph learned-sink correction directly consuming Synapse sdpa_recomp_fwd outputs:
//   m_f32    : FP32 {1, L_q, H_q, B} (row max of scaled QK^T)
//   linv_f32 : FP32 {1, L_q, H_q, B} (1 / sum_j exp(s_j - m))
//   sink_h   : FP32 {H_q}            (per-head log-sum-exp of sink logits)
// When zero_kv_pad > 0 (unmasked zero-padded K/V tail of length pad_kv):
//   each zero key contributes exp(0 - m) to the denominator and 0 to the numerator,
//   so out_corr = sdpa_out / max(1.0 + linv * (exp(sink_h - m) - pad_kv * exp(-m)), 1e-6).
synTensor emit_sdpa_sink_correction(SynapseGraphBuilder& builder,
                                    synTensor sdpa_out, synTensor m_f32, synTensor linv_f32,
                                    synTensor sink_h_f32, at::ScalarType dtype,
                                    uint64_t D_v, uint64_t L_q, uint64_t H_q, uint64_t B,
                                    synTensor target_out = nullptr,
                                    uint64_t zero_kv_pad = 0) {
  const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
  const std::vector<uint64_t> stat_dims{1ULL, L_q, H_q, B};
  const std::vector<uint64_t> out_dims{D_v, L_q, H_q, B};

  auto sink_4d = builder.tensor(syn_type_float, {1ULL, 1ULL, H_q, 1ULL}, -1);
  builder.node(NodeSpec{"reshape", {sink_h_f32}, {sink_4d}, std::monostate{}});
  auto diff = builder.tensor(syn_type_float, stat_dims, -1);
  builder.node(NodeSpec{"sub_fwd_f32", {sink_4d, m_f32}, {diff}, std::monostate{}});

  auto max_exp = emit_constant(builder, at::kFloat, {1ULL}, 80.0f, 0, false);
  auto diff_c = builder.tensor(syn_type_float, stat_dims, -1);
  builder.node(NodeSpec{"min_fwd_f32", {diff, max_exp}, {diff_c}, std::monostate{}});

  auto exp_d = builder.tensor(syn_type_float, stat_dims, -1);
  builder.node(NodeSpec{"exp_fwd_f32", {diff_c}, {exp_d}, std::monostate{}});

  synTensor delta_z = exp_d;
  if (zero_kv_pad > 0) {
    auto neg_one = emit_constant(builder, at::kFloat, {1ULL}, -1.0f, 0, false);
    auto neg_m = builder.tensor(syn_type_float, stat_dims, -1);
    builder.node(NodeSpec{"mult_fwd_f32", {m_f32, neg_one}, {neg_m}, std::monostate{}});
    auto neg_m_c = builder.tensor(syn_type_float, stat_dims, -1);
    builder.node(NodeSpec{"min_fwd_f32", {neg_m, max_exp}, {neg_m_c}, std::monostate{}});
    auto exp_neg_m = builder.tensor(syn_type_float, stat_dims, -1);
    builder.node(NodeSpec{"exp_fwd_f32", {neg_m_c}, {exp_neg_m}, std::monostate{}});
    auto pad_c = emit_constant(builder, at::kFloat, {1ULL}, static_cast<float>(zero_kv_pad), 0, false);
    auto pad_z = builder.tensor(syn_type_float, stat_dims, -1);
    builder.node(NodeSpec{"mult_fwd_f32", {exp_neg_m, pad_c}, {pad_z}, std::monostate{}});
    delta_z = builder.tensor(syn_type_float, stat_dims, -1);
    builder.node(NodeSpec{"sub_fwd_f32", {exp_d, pad_z}, {delta_z}, std::monostate{}});
  }

  auto prod = builder.tensor(syn_type_float, stat_dims, -1);
  builder.node(NodeSpec{"mult_fwd_f32", {linv_f32, delta_z}, {prod}, std::monostate{}});

  auto one = emit_constant(builder, at::kFloat, {1ULL}, 1.0f, 0, false);
  auto denom_raw = builder.tensor(syn_type_float, stat_dims, -1);
  builder.node(NodeSpec{"add_fwd_f32", {prod, one}, {denom_raw}, std::monostate{}});

  synTensor denom = denom_raw;
  if (zero_kv_pad > 0) {
    auto eps_c = emit_constant(builder, at::kFloat, {1ULL}, 1e-6f, 0, false);
    denom = builder.tensor(syn_type_float, stat_dims, -1);
    builder.node(NodeSpec{"max_fwd_f32", {denom_raw, eps_c}, {denom}, std::monostate{}});
  }

  auto corr_f32 = builder.tensor(syn_type_float, stat_dims, -1);
  builder.node(NodeSpec{"div_fwd_f32", {one, denom}, {corr_f32}, std::monostate{}});

  synTensor corr = (dtype == at::kBFloat16)
                       ? emit_cast(builder, corr_f32, stat_dims, at::kFloat, at::kBFloat16)
                       : corr_f32;
  auto out = target_out ? target_out : builder.tensor(syn_t, out_dims, -1);
  builder.node(NodeSpec{(dtype == at::kBFloat16) ? "mult_fwd_bf16" : "mult_fwd_f32",
                        {sdpa_out, corr},
                        {out},
                        std::monostate{}});
  return out;
}

ColdRecipe& sdpa_recipe(Context& ctx, at::ScalarType dtype,
                        uint64_t B, uint64_t H_q, uint64_t H_kv,
                        uint64_t L_q, uint64_t L_kv, uint64_t D_qk, uint64_t D_v,
                        bool is_causal, float scale,
                        bool has_mask, at::ScalarType mask_dtype,
                        const std::vector<uint64_t>& mask_dims,
                        bool is_seq_first, bool kv_already_head_first,
                        bool has_sinks = false) {
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
  std::string sig = "sdpa_v4:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" + std::to_string(H_kv) + ":" +
                    std::to_string(L_q) + ":" + std::to_string(L_kv) + ":" +
                    std::to_string(D_qk) + ":" + std::to_string(D_v) + ":" +
                    std::to_string(is_causal ? 1 : 0) + ":" + std::to_string(scale_bits) + ":" +
                    std::to_string(has_mask ? 1 : 0) + ":" + std::to_string(is_seq_first ? 1 : 0) + ":" +
                    std::to_string(kv_already_head_first ? 1 : 0) + ":" +
                    std::to_string(has_sinks ? 1 : 0);
  if (has_mask) {
    sig += ":" + std::to_string(static_cast<int>(mask_dtype));
    for (auto d : mask_dims) sig += ":" + std::to_string(d);
  }
  const size_t io_count = 4u + (has_mask ? 1u : 0u) + (has_sinks ? 1u : 0u);
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const std::string guid =
        (dtype == at::kBFloat16) ? "sdpa_recomp_fwd_bf16" : "sdpa_recomp_fwd_f32";

    const bool kv_seq_first = is_seq_first && !kv_already_head_first;
    const uint64_t kv_in_heads = kv_already_head_first ? H_q : H_kv;
    const std::vector<uint64_t> q_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_qk, H_q, L_q, B}
                     : std::vector<uint64_t>{D_qk, L_q, H_q, B};
    const std::vector<uint64_t> k_in_dims =
        kv_seq_first ? std::vector<uint64_t>{D_qk, kv_in_heads, L_kv, B}
                     : std::vector<uint64_t>{D_qk, L_kv, kv_in_heads, B};
    const std::vector<uint64_t> v_in_dims =
        kv_seq_first ? std::vector<uint64_t>{D_v, kv_in_heads, L_kv, B}
                     : std::vector<uint64_t>{D_v, L_kv, kv_in_heads, B};
    const std::vector<uint64_t> out_dims =
        is_seq_first ? std::vector<uint64_t>{D_v, H_q, L_q, B}
                     : std::vector<uint64_t>{D_v, L_q, H_q, B};

    int slot = 0;
    auto q_in = builder.tensor(syn_t, q_in_dims, slot++);
    auto k_in = builder.tensor(syn_t, k_in_dims, slot++);
    auto v_in = builder.tensor(syn_t, v_in_dims, slot++);
    synTensor mask_in = nullptr;
    if (has_mask) {
      const synDataType m_syn =
          (mask_dtype == at::kBool) ? syn_type_uint8
                                    : (mask_dtype == at::kBFloat16 ? syn_type_bf16 : syn_type_float);
      mask_in = builder.tensor(m_syn, mask_dims, slot++);
    }
    synTensor sink_in = nullptr;
    if (has_sinks) {
      sink_in = builder.tensor(syn_type_float, {H_q}, slot++);
    }
    auto out = builder.tensor(syn_t, out_dims, slot++);

    synTensor q = q_in;
    synTensor k = k_in;
    synTensor v = v_in;
    synTensor sdpa_out = (is_seq_first || has_sinks)
                             ? builder.tensor(syn_t, {D_v, L_q, H_q, B}, -1)
                             : out;
    if (is_seq_first) {
      q = emit_seq_first_transpose_4d(builder, q_in, syn_t, {D_qk, L_q, H_q, B});
      if (kv_seq_first) {
        k = emit_seq_first_transpose_4d(builder, k_in, syn_t, {D_qk, L_kv, kv_in_heads, B});
        v = emit_seq_first_transpose_4d(builder, v_in, syn_t, {D_v, L_kv, kv_in_heads, B});
      }
    }

    synTensor k_use = (kv_in_heads != H_q)
                          ? emit_gqa_expand(builder, k, syn_t, D_qk, L_kv, kv_in_heads, H_q, B)
                          : k;
    synTensor v_use = (kv_in_heads != H_q)
                          ? emit_gqa_expand(builder, v, syn_t, D_v, L_kv, kv_in_heads, H_q, B)
                          : v;

    std::vector<synTensor> inputs{q, k_use, v_use};
    if (has_mask) {
      const std::vector<uint64_t> full_mask_dims{L_kv, L_q, H_q, B};
      synTensor m_cast = mask_in;
      if (mask_dtype == at::kBool) {
        auto zero = emit_constant(builder, dtype, mask_dims, 0.0f, 0, false);
        auto neg_inf = emit_constant(builder, dtype, mask_dims,
                                     -std::numeric_limits<float>::infinity(), 0, false);
        m_cast = builder.tensor(syn_t, mask_dims, -1);
        builder.node(NodeSpec{
            std::string("where_fwd_") + (dtype == at::kBFloat16 ? "bf16" : "f32"),
            {mask_in, zero, neg_inf},
            {m_cast},
            std::monostate{},
        });
      } else if (mask_dtype != dtype) {
        m_cast = emit_cast(builder, mask_in, mask_dims, mask_dtype, dtype);
      }
      synTensor m_full = emit_broadcast_to(builder, m_cast, syn_t, mask_dims, full_mask_dims);
      inputs.push_back(m_full);
    }

    ns_Sdpa::ParamsV2 params{};
    std::memset(&params, 0, sizeof(params));
    params.scale = scale;
    params.is_causal = is_causal;
    params.dropout.ratio = 0.0f;
    params.dropout.disableMaskOut = true;
    params.is_inference = !has_sinks;
    params.softmax_mode = SDPA_DEFAULT_SOFTMAX;

    synTensor final_hf = sdpa_out;
    if (has_sinks) {
      auto m_out = builder.tensor(syn_type_float, {1ULL, L_q, H_q, B}, -1);
      auto linv_out = builder.tensor(syn_type_float, {1ULL, L_q, H_q, B}, -1);
      builder.node(NodeSpec{guid, std::move(inputs), {sdpa_out, m_out, linv_out},
                            pack_node_params(params)});
      final_hf = emit_sdpa_sink_correction(builder, sdpa_out, m_out, linv_out, sink_in, dtype,
                                           D_v, L_q, H_q, B, is_seq_first ? nullptr : out);
    } else {
      builder.node(NodeSpec{guid, std::move(inputs), {sdpa_out}, pack_node_params(params)});
    }

    if (is_seq_first) {
      emit_seq_first_transpose_4d(builder, final_hf, syn_t, out_dims, out);
    }
  });
}

// Dynamic FP8 SDPA recipe via Synapse native sdpa_recomp_fwd_hf8 (BF16 in/out).
// Supports transparent 128-alignment padding (L_q -> L_q_pad, L_kv -> L_kv_pad)
// with exact masking of padded KV tail slots.
ColdRecipe& sdpa_hf8_recipe(Context& ctx,
                            uint64_t B, uint64_t H_q, uint64_t H_kv,
                            uint64_t L_q, uint64_t L_kv, uint64_t L_q_pad, uint64_t L_kv_pad,
                            uint64_t D_qk, uint64_t D_v,
                            bool is_causal, float scale,
                            bool is_seq_first, bool kv_prequantized,
                            bool has_sinks = false) {
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
  std::string sig = "sdpa_hf8_v5:" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" + std::to_string(H_kv) + ":" +
                    std::to_string(L_q) + ":" + std::to_string(L_kv) + ":" +
                    std::to_string(L_q_pad) + ":" + std::to_string(L_kv_pad) + ":" +
                    std::to_string(D_qk) + ":" + std::to_string(D_v) + ":" +
                    std::to_string(is_causal ? 1 : 0) + ":" + std::to_string(scale_bits) + ":" +
                    std::to_string(is_seq_first ? 1 : 0) + ":" +
                    std::to_string(kv_prequantized ? 1 : 0) + ":" +
                    std::to_string(has_sinks ? 1 : 0);
  const size_t io_count = (kv_prequantized ? 6u : 4u) + (has_sinks ? 1u : 0u);
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_hf8_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const uint64_t pad_q = L_q_pad - L_q;
    const uint64_t pad_kv = L_kv_pad - L_kv;
    const std::vector<uint64_t> q_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_qk, H_q, L_q, B}
                     : std::vector<uint64_t>{D_qk, L_q, H_q, B};
    const std::vector<uint64_t> out_dims =
        is_seq_first ? std::vector<uint64_t>{D_v, H_q, L_q, B}
                     : std::vector<uint64_t>{D_v, L_q, H_q, B};

    // Quantize compact BF16 -> 1-byte FP8 FIRST so seq-first transpose, GQA expand,
    // and 128-alignment zero-pad all move half the HBM bytes (exact amax invariance).
    int slot = 0;
    auto q_in = builder.tensor(syn_type_bf16, q_in_dims, slot++);
    synTensor q_fp8 = nullptr, d_scale_q = nullptr;
    emit_bf16_dynamic_fp8_quant(builder, q_in, D_qk,
                                is_seq_first ? H_q : L_q,
                                is_seq_first ? L_q : H_q, B,
                                nullptr, nullptr, &q_fp8, &d_scale_q);
    if (is_seq_first) {
      q_fp8 = emit_seq_first_transpose_4d(builder, q_fp8, syn_type_fp8_143, {D_qk, L_q, H_q, B});
    }
    if (pad_q > 0) {
      auto zq = emit_zero_fp8(builder, {D_qk, pad_q, H_q, B});
      auto q_padded = builder.tensor(syn_type_fp8_143, {D_qk, L_q_pad, H_q, B}, -1);
      builder.node(NodeSpec{"concat", {q_fp8, zq}, {q_padded}, synAxisParams{1}});
      q_fp8 = q_padded;
    }

    synTensor k_fp8 = nullptr, v_fp8 = nullptr, d_scale_k = nullptr, d_scale_v = nullptr;
    synTensor sink_in = nullptr;
    synTensor out = nullptr;
    if (kv_prequantized) {
      k_fp8 = builder.tensor(syn_type_fp8_143, {D_qk, L_kv_pad, H_q, B}, slot++);
      v_fp8 = builder.tensor(syn_type_fp8_143, {D_v, L_kv_pad, H_q, B}, slot++);
      d_scale_k = builder.tensor(syn_type_float, {1}, slot++);
      d_scale_v = builder.tensor(syn_type_float, {1}, slot++);
      if (has_sinks) sink_in = builder.tensor(syn_type_float, {H_q}, slot++);
      out = builder.tensor(syn_type_bf16, out_dims, slot++);
    } else {
      const std::vector<uint64_t> k_in_dims =
          is_seq_first ? std::vector<uint64_t>{D_qk, H_kv, L_kv, B}
                       : std::vector<uint64_t>{D_qk, L_kv, H_kv, B};
      const std::vector<uint64_t> v_in_dims =
          is_seq_first ? std::vector<uint64_t>{D_v, H_kv, L_kv, B}
                       : std::vector<uint64_t>{D_v, L_kv, H_kv, B};
      auto k_in = builder.tensor(syn_type_bf16, k_in_dims, slot++);
      auto v_in = builder.tensor(syn_type_bf16, v_in_dims, slot++);
      if (has_sinks) sink_in = builder.tensor(syn_type_float, {H_q}, slot++);
      out = builder.tensor(syn_type_bf16, out_dims, slot++);
      const uint64_t kv_dim1 = is_seq_first ? H_kv : L_kv;
      const uint64_t kv_dim2 = is_seq_first ? L_kv : H_kv;
      emit_bf16_dynamic_fp8_quant(builder, k_in, D_qk, kv_dim1, kv_dim2, B,
                                  nullptr, nullptr, &k_fp8, &d_scale_k);
      emit_bf16_dynamic_fp8_quant(builder, v_in, D_v, kv_dim1, kv_dim2, B,
                                  nullptr, nullptr, &v_fp8, &d_scale_v);
      if (is_seq_first) {
        k_fp8 = emit_seq_first_transpose_4d(builder, k_fp8, syn_type_fp8_143, {D_qk, L_kv, H_kv, B});
        v_fp8 = emit_seq_first_transpose_4d(builder, v_fp8, syn_type_fp8_143, {D_v, L_kv, H_kv, B});
      }
      k_fp8 = emit_gqa_expand(builder, k_fp8, syn_type_fp8_143, D_qk, L_kv, H_kv, H_q, B);
      v_fp8 = emit_gqa_expand(builder, v_fp8, syn_type_fp8_143, D_v, L_kv, H_kv, H_q, B);
      if (pad_kv > 0) {
        auto zk = emit_zero_fp8(builder, {D_qk, pad_kv, H_q, B});
        auto kp = builder.tensor(syn_type_fp8_143, {D_qk, L_kv_pad, H_q, B}, -1);
        builder.node(NodeSpec{"concat", {k_fp8, zk}, {kp}, synAxisParams{1}});
        k_fp8 = kp;
        auto zv = emit_zero_fp8(builder, {D_v, pad_kv, H_q, B});
        auto vp = builder.tensor(syn_type_fp8_143, {D_v, L_kv_pad, H_q, B}, -1);
        builder.node(NodeSpec{"concat", {v_fp8, zv}, {vp}, synAxisParams{1}});
        v_fp8 = vp;
      }
    }

    // For has_sinks, power-of-2 q_scale_s=128.0 ensures Synapse sdpa_recomp_fwd_hf8
    // outputs unscaled linv = 1 / sum(exp(S - m)) directly without FP8 exponent drift.
    const float qs_val = has_sinks ? 128.0f : kFp8E4M3Max;
    auto q_scale_s = emit_constant(builder, at::kFloat, {1}, qs_val, 0, false);
    auto d_scale_s = emit_constant(builder, at::kFloat, {1}, 1.0f / qs_val, 0, false);

    synTensor mask_pad = nullptr;
    const uint64_t algebraic_kv_pad = (pad_kv > 0 && has_sinks) ? pad_kv : 0;
    if (pad_kv > 0 && algebraic_kv_pad == 0) {
      auto z_m = emit_constant(builder, at::kBFloat16, {L_kv}, 0.0f, 0, false);
      auto ninf_m = emit_constant(builder, at::kBFloat16, {pad_kv},
                                  -std::numeric_limits<float>::infinity(), 0, false);
      auto m_1d = builder.tensor(syn_type_bf16, {L_kv_pad}, -1);
      builder.node(NodeSpec{"concat", {z_m, ninf_m}, {m_1d}, synAxisParams{0}});
      mask_pad = builder.tensor(syn_type_bf16, {L_kv_pad, 1ULL, 1ULL, 1ULL}, -1);
      builder.node(NodeSpec{"reshape", {m_1d}, {mask_pad}, std::monostate{}});
    }

    const bool direct_sdpa_out = (!is_seq_first && !has_sinks && pad_q == 0);
    synTensor sdpa_out = direct_sdpa_out
                             ? out
                             : builder.tensor(syn_type_bf16, {D_v, L_q_pad, H_q, B}, -1);

    ns_Sdpa::ParamsV3 params{};
    std::memset(&params, 0, sizeof(params));
    params.scale = scale;
    params.is_causal = is_causal;
    params.dropout.ratio = 0.0f;
    params.dropout.disableMaskOut = true;
    params.is_inference = !has_sinks;
    params.softmax_mode = SDPA_DEFAULT_SOFTMAX;
    params.flags = SDPA_FLAGS_D_SCALE_Q | SDPA_FLAGS_D_SCALE_K | SDPA_FLAGS_D_SCALE_V |
                   SDPA_FLAGS_Q_SCALE_S | SDPA_FLAGS_D_SCALE_S;

    std::vector<synTensor> inputs{q_fp8, k_fp8, v_fp8, mask_pad, nullptr,
                                  d_scale_q, d_scale_k, d_scale_v, q_scale_s, nullptr, d_scale_s};
    synTensor final_hf = sdpa_out;
    if (has_sinks) {
      auto m_out = builder.tensor(syn_type_float, {1ULL, L_q_pad, H_q, B}, -1);
      auto linv_out = builder.tensor(syn_type_float, {1ULL, L_q_pad, H_q, B}, -1);
      builder.node(NodeSpec{"sdpa_recomp_fwd_hf8", std::move(inputs), {sdpa_out, m_out, linv_out},
                            pack_node_params(params)});
      const bool direct_sink_out = (!is_seq_first && pad_q == 0);
      final_hf = emit_sdpa_sink_correction(builder, sdpa_out, m_out, linv_out, sink_in,
                                           at::kBFloat16, D_v, L_q_pad, H_q, B,
                                           direct_sink_out ? out : nullptr, algebraic_kv_pad);
    } else {
      builder.node(NodeSpec{"sdpa_recomp_fwd_hf8", std::move(inputs), {sdpa_out},
                            pack_node_params(params)});
    }

    if (pad_q > 0) {
      auto trimmed = is_seq_first ? builder.tensor(syn_type_bf16, {D_v, L_q, H_q, B}, -1) : out;
      auto dropped = builder.tensor(syn_type_bf16, {D_v, pad_q, H_q, B}, -1);
      builder.node(NodeSpec{"split", {final_hf}, {trimmed, dropped}, synSplitParams{1}});
      final_hf = trimmed;
    }

    if (is_seq_first) {
      emit_seq_first_transpose_4d(builder, final_hf, syn_type_bf16, out_dims, out);
    }
  });
}

void launch_single_sdpa(Context& ctx, synStreamHandle stream,
                        const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                        const at::Tensor* mask, const at::Tensor* sinks, at::Tensor& out,
                        bool is_causal, float scale, bool is_seq_first,
                        bool kv_already_head_first) {
  const auto dtype = q.scalar_type();
  const uint64_t B = static_cast<uint64_t>(q.size(0));
  const uint64_t H_q = static_cast<uint64_t>(is_seq_first ? q.size(2) : q.size(1));
  const uint64_t L_q = static_cast<uint64_t>(is_seq_first ? q.size(1) : q.size(2));
  const uint64_t D_qk = static_cast<uint64_t>(q.size(3));
  const bool kv_sf = is_seq_first && !kv_already_head_first;
  const uint64_t H_kv = static_cast<uint64_t>(kv_sf ? k.size(2) : k.size(1));
  const uint64_t L_kv = static_cast<uint64_t>(kv_sf ? k.size(1) : k.size(2));
  const uint64_t D_v = static_cast<uint64_t>(v.size(3));

  const bool has_mask = (mask != nullptr);
  const bool has_sinks = (sinks != nullptr);
  at::ScalarType mask_dtype = dtype;
  std::vector<uint64_t> mask_dims;
  if (has_mask) {
    mask_dtype = mask->scalar_type();
    mask_dims = mask_syn_dims_4d(*mask, static_cast<int64_t>(B), static_cast<int64_t>(H_q),
                                 static_cast<int64_t>(L_q), static_cast<int64_t>(L_kv));
  }

  auto& recipe = sdpa_recipe(ctx, dtype, B, H_q, H_kv, L_q, L_kv, D_qk, D_v,
                             is_causal, scale, has_mask, mask_dtype, mask_dims,
                             is_seq_first, kv_already_head_first, has_sinks);

  std::vector<uint64_t> addrs;
  addrs.reserve(4u + (has_mask ? 1u : 0u) + (has_sinks ? 1u : 0u));
  addrs.push_back(address_of(q, ctx));
  addrs.push_back(address_of(k, ctx));
  addrs.push_back(address_of(v, ctx));
  if (has_mask) {
    addrs.push_back(address_of(*mask, ctx));
  }
  if (has_sinks) {
    addrs.push_back(address_of(*sinks, ctx));
  }
  addrs.push_back(address_of(out, ctx));

  launch_cold_recipe_addrs(ctx, stream, recipe, addrs, "sdpa");
}

void launch_single_sdpa_hf8(Context& ctx, synStreamHandle stream,
                            const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                            const at::Tensor* d_scale_k, const at::Tensor* d_scale_v,
                            const at::Tensor* sinks, at::Tensor& out,
                            bool is_causal, float scale,
                            bool is_seq_first, bool kv_prequantized,
                            uint64_t L_q_pad = 0, uint64_t L_kv_valid = 0,
                            uint64_t L_kv_pad = 0) {
  const uint64_t B = static_cast<uint64_t>(q.size(0));
  const uint64_t H_q = static_cast<uint64_t>(is_seq_first ? q.size(2) : q.size(1));
  const uint64_t L_q = static_cast<uint64_t>(is_seq_first ? q.size(1) : q.size(2));
  const uint64_t D_qk = static_cast<uint64_t>(q.size(3));
  const bool kv_sf = is_seq_first && !kv_prequantized;
  const uint64_t H_kv = static_cast<uint64_t>(kv_sf ? k.size(2) : k.size(1));
  const uint64_t L_kv_tensor = static_cast<uint64_t>(kv_sf ? k.size(1) : k.size(2));
  const uint64_t L_kv = L_kv_valid ? L_kv_valid : L_kv_tensor;
  const uint64_t L_qp = L_q_pad ? L_q_pad : L_q;
  const uint64_t L_kvp = L_kv_pad ? L_kv_pad : L_kv_tensor;
  const uint64_t D_v = static_cast<uint64_t>(v.size(3));
  const bool has_sinks = (sinks != nullptr);

  auto& recipe = sdpa_hf8_recipe(ctx, B, H_q, H_kv, L_q, L_kv, L_qp, L_kvp, D_qk, D_v,
                                 is_causal, scale, is_seq_first, kv_prequantized, has_sinks);

  std::vector<uint64_t> addrs;
  if (kv_prequantized) {
    addrs = {address_of(q, ctx), address_of(k, ctx), address_of(v, ctx),
             address_of(*d_scale_k, ctx), address_of(*d_scale_v, ctx)};
  } else {
    addrs = {address_of(q, ctx), address_of(k, ctx), address_of(v, ctx)};
  }
  if (has_sinks) {
    addrs.push_back(address_of(*sinks, ctx));
  }
  addrs.push_back(address_of(out, ctx));
  launch_cold_recipe_addrs(ctx, stream, recipe, addrs, "sdpa_hf8");
}

// ============================================================================
// Block-Sparse SDPA (gather + batched sdpa_recomp_fwd_{hf8,bf16,f32})
// ============================================================================

int64_t choose_sparse_q_chunk(int64_t q_total, int64_t H_q, int64_t K_sel, int64_t BS,
                              int64_t D_qk, int64_t D_v, bool use_fp8, bool has_tail_mask) {
  if (const char* env = std::getenv("GAUDIRT_SPARSE_Q_CHUNK")) {
    char* end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (end && *end == '\0' && val > 0) {
      return std::min<int64_t>(q_total, static_cast<int64_t>(val));
    }
  }
  const int64_t elem_bytes = use_fp8 ? 1 : 2;
  const int64_t mask_bytes = has_tail_mask ? 2 : 0;
  // Target <= ~384 MiB gathered K+V(+mask) per chunk so Synapse workspace stays bounded
  // while keeping bh = q_chunk * H_q large enough to saturate MME + all 24 TPC cores.
  const int64_t bytes_per_q_block =
      std::max<int64_t>(1, H_q * K_sel * BS * ((D_qk + D_v) * elem_bytes + mask_bytes));
  constexpr int64_t kTargetGatherBytes = 384LL * 1024LL * 1024LL;
  int64_t chunk = std::max<int64_t>(1, kTargetGatherBytes / bytes_per_q_block);
  // Cap at 16 Q-blocks when q_total > 16 (empirically optimal on Gaudi2 across 480p & 768p),
  // or allow single launch when q_total <= 32 and within budget.
  if (q_total <= 32 && chunk >= q_total) return q_total;
  chunk = std::min<int64_t>(chunk, 16);
  return std::min<int64_t>(q_total, std::max<int64_t>(1, chunk));
}

// Prep Q into contiguous block-major [B * N_q, H_q, BS, D_qk] (Synapse {D_qk, BS, H_q, B * N_q})
// with zero-padding when L_q % BS != 0 and optional dynamic FP8 E4M3 quantization.
ColdRecipe& sdpa_bs_prep_q_recipe(Context& ctx, at::ScalarType dtype,
                                  uint64_t B, uint64_t H_q, uint64_t L_q, uint64_t D_qk,
                                  uint64_t BS, bool is_seq_first, bool use_fp8) {
  std::string sig = "sdpa_bs_prep_q_v1:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" +
                    std::to_string(L_q) + ":" + std::to_string(D_qk) + ":" +
                    std::to_string(BS) + ":" + std::to_string(is_seq_first ? 1 : 0) + ":" +
                    std::to_string(use_fp8 ? 1 : 0);
  const size_t io_count = use_fp8 ? 3 : 2;
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_bs_q_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const uint64_t N_q = (L_q + BS - 1) / BS;
    const uint64_t L_q_pad = N_q * BS;
    const uint64_t pad_q = L_q_pad - L_q;
    const uint64_t q_total = B * N_q;

    const std::vector<uint64_t> q_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_qk, H_q, L_q, B}
                     : std::vector<uint64_t>{D_qk, L_q, H_q, B};
    auto q_in = builder.tensor(syn_t, q_in_dims, 0);
    auto q_out = builder.tensor(use_fp8 ? syn_type_fp8_143 : syn_t, {D_qk, BS, H_q, q_total}, 1);

    synTensor q_pad = q_in;
    if (pad_q > 0) {
      if (is_seq_first) {
        auto z = emit_constant(builder, dtype, {D_qk, H_q, pad_q, B}, 0.0f, 0, false);
        q_pad = builder.tensor(syn_t, {D_qk, H_q, L_q_pad, B}, -1);
        builder.node(NodeSpec{"concat", {q_in, z}, {q_pad}, synAxisParams{2}});
      } else {
        auto z = emit_constant(builder, dtype, {D_qk, pad_q, H_q, B}, 0.0f, 0, false);
        q_pad = builder.tensor(syn_t, {D_qk, L_q_pad, H_q, B}, -1);
        builder.node(NodeSpec{"concat", {q_in, z}, {q_pad}, synAxisParams{1}});
      }
    }

    synTensor q_blk = nullptr;
    if (is_seq_first) {
      auto q_r = builder.tensor(syn_t, {D_qk, H_q, BS, q_total}, -1);
      builder.node(NodeSpec{"reshape", {q_pad}, {q_r}, std::monostate{}});
      q_blk = emit_seq_first_transpose_4d(builder, q_r, syn_t, {D_qk, BS, H_q, q_total},
                                          use_fp8 ? nullptr : q_out);
    } else {
      auto q_r = builder.tensor(syn_t, {D_qk * BS, N_q, H_q, B}, -1);
      builder.node(NodeSpec{"reshape", {q_pad}, {q_r}, std::monostate{}});
      auto q_t = emit_seq_first_transpose_4d(builder, q_r, syn_t, {D_qk * BS, H_q, N_q, B});
      q_blk = use_fp8 ? builder.tensor(syn_t, {D_qk, BS, H_q, q_total}, -1) : q_out;
      builder.node(NodeSpec{"reshape", {q_t}, {q_blk}, std::monostate{}});
    }

    if (use_fp8) {
      auto d_scale_q = builder.tensor(syn_type_float, {1}, 2);
      synTensor q8 = nullptr, dsq = nullptr;
      emit_bf16_dynamic_fp8_quant(builder, q_blk, D_qk, BS, H_q, q_total,
                                  q_out, d_scale_q, &q8, &dsq);
    }
  });
}

// Prep K, V into block gather tables [B * H_kv * N_kv, BS * D] (without GQA expansion!).
ColdRecipe& sdpa_bs_prep_kv_recipe(Context& ctx, at::ScalarType dtype,
                                   uint64_t B, uint64_t H_kv, uint64_t L_kv,
                                   uint64_t D_qk, uint64_t D_v, uint64_t BS,
                                   bool is_seq_first, bool use_fp8) {
  std::string sig = "sdpa_bs_prep_kv_v1:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_kv) + ":" +
                    std::to_string(L_kv) + ":" + std::to_string(D_qk) + ":" +
                    std::to_string(D_v) + ":" + std::to_string(BS) + ":" +
                    std::to_string(is_seq_first ? 1 : 0) + ":" + std::to_string(use_fp8 ? 1 : 0);
  const size_t io_count = use_fp8 ? 6 : 4;
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_bs_kv_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const synDataType out_t = use_fp8 ? syn_type_fp8_143 : syn_t;
    const uint64_t N_kv = (L_kv + BS - 1) / BS;
    const uint64_t L_kv_pad = N_kv * BS;
    const uint64_t pad_kv = L_kv_pad - L_kv;
    const uint64_t n_tot = B * H_kv * N_kv;

    const std::vector<uint64_t> k_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_qk, H_kv, L_kv, B}
                     : std::vector<uint64_t>{D_qk, L_kv, H_kv, B};
    const std::vector<uint64_t> v_in_dims =
        is_seq_first ? std::vector<uint64_t>{D_v, H_kv, L_kv, B}
                     : std::vector<uint64_t>{D_v, L_kv, H_kv, B};
    auto k_in = builder.tensor(syn_t, k_in_dims, 0);
    auto v_in = builder.tensor(syn_t, v_in_dims, 1);
    auto k_table = builder.tensor(out_t, {BS * D_qk, n_tot}, 2);
    auto v_table = builder.tensor(out_t, {BS * D_v, n_tot}, 3);

    auto emit_one = [&](synTensor x_in, uint64_t D, synTensor x_table, synTensor ds_target) {
      synTensor x_hf = is_seq_first
                           ? emit_seq_first_transpose_4d(builder, x_in, syn_t, {D, L_kv, H_kv, B})
                           : x_in;
      if (pad_kv > 0) {
        auto z = emit_constant(builder, dtype, {D, pad_kv, H_kv, B}, 0.0f, 0, false);
        auto x_pad = builder.tensor(syn_t, {D, L_kv_pad, H_kv, B}, -1);
        builder.node(NodeSpec{"concat", {x_hf, z}, {x_pad}, synAxisParams{1}});
        x_hf = x_pad;
      }
      if (use_fp8) {
        synTensor x8 = nullptr, ds = nullptr;
        emit_bf16_dynamic_fp8_quant(builder, x_hf, D, L_kv_pad, H_kv, B, nullptr, ds_target, &x8, &ds);
        builder.node(NodeSpec{"reshape", {x8}, {x_table}, std::monostate{}});
      } else {
        builder.node(NodeSpec{"reshape", {x_hf}, {x_table}, std::monostate{}});
      }
    };

    synTensor d_scale_k = use_fp8 ? builder.tensor(syn_type_float, {1}, 4) : nullptr;
    synTensor d_scale_v = use_fp8 ? builder.tensor(syn_type_float, {1}, 5) : nullptr;
    emit_one(k_in, D_qk, k_table, d_scale_k);
    emit_one(v_in, D_v, v_table, d_scale_v);
  });
}

// Prep block indices [B_idx, H_idx, N_q, K_sel] -> flat table indices [B * N_q, H_q, K_sel]
// with in-graph GQA/batch offset (b * H_kv + h_q // group) * N_kv and sentinel masking
// (block_indices < 0 -> clamped to 0 for safe gather, -inf in slot_mask_out).
// When pad_kv > 0, also emits exact tail mask table [B * H_kv * N_kv, BS] (0.0 valid, -inf pad).
ColdRecipe& sdpa_bs_prep_idx_recipe(Context& ctx, at::ScalarType dtype,
                                    uint64_t B, uint64_t H_q, uint64_t H_kv,
                                    uint64_t B_idx, uint64_t H_idx,
                                    uint64_t N_q, uint64_t K_sel,
                                    uint64_t N_kv, uint64_t BS, uint64_t pad_kv) {
  std::string sig = "sdpa_bs_prep_idx_v2:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" + std::to_string(H_kv) + ":" +
                    std::to_string(B_idx) + ":" + std::to_string(H_idx) + ":" +
                    std::to_string(N_q) + ":" + std::to_string(K_sel) + ":" +
                    std::to_string(N_kv) + ":" + std::to_string(BS) + ":" + std::to_string(pad_kv);
  const bool emit_tail_mask = (pad_kv > 0);
  const size_t io_count = emit_tail_mask ? 4 : 3;
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_bs_idx_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const uint64_t q_total = B * N_q;
    auto idx_in = builder.tensor(syn_type_int32, {K_sel, N_q, H_idx, B_idx}, 0);
    auto idx_out = builder.tensor(syn_type_int32, {K_sel, H_q, q_total}, 1);
    auto slot_mask_out = builder.tensor(syn_t, {K_sel, H_q, q_total}, 2);

    // Transpose [B_idx, H_idx, N_q, K_sel] -> [B_idx, N_q, H_idx, K_sel] (Synapse {K_sel, H_idx, N_q, B_idx}).
    synTensor idx_t = nullptr;
    if (H_idx == 1 || N_q == 1) {
      idx_t = builder.tensor(syn_type_int32, {K_sel, H_idx, N_q, B_idx}, -1);
      builder.node(NodeSpec{"reshape", {idx_in}, {idx_t}, std::monostate{}});
    } else {
      idx_t = emit_seq_first_transpose_4d(builder, idx_in, syn_type_int32,
                                          {K_sel, H_idx, N_q, B_idx});
    }

    // Broadcast to full {K_sel, H_q, N_q, B}.
    synTensor idx_b = emit_broadcast_to(builder, idx_t, syn_type_int32,
                                        {K_sel, H_idx, N_q, B_idx},
                                        {K_sel, H_q, N_q, B});

    // Support negative sentinel indices (e.g. -1 for variable-degree sparse windows):
    // clamp negative slots to 0 for in-bounds K/V gather and emit -inf in slot_mask_out.
    const std::vector<uint64_t> idx_dims{K_sel, H_q, N_q, B};
    auto zero_i32 = emit_constant(builder, at::kInt, idx_dims, 0.0f, 0, true);
    auto is_neg = builder.tensor(syn_type_uint8, idx_dims, -1);
    builder.node(NodeSpec{"less_fwd_i32", {idx_b, zero_i32}, {is_neg}, std::monostate{}});
    auto safe_idx_b = builder.tensor(syn_type_int32, idx_dims, -1);
    builder.node(NodeSpec{"where_fwd_i32", {is_neg, zero_i32, idx_b}, {safe_idx_b}, std::monostate{}});

    auto zero_f = emit_constant(builder, dtype, idx_dims, 0.0f, 0, false);
    auto ninf_f = emit_constant(builder, dtype, idx_dims,
                                -std::numeric_limits<float>::infinity(), 0, false);
    const std::string where_f_guid =
        (dtype == at::kBFloat16) ? "where_fwd_bf16" : "where_fwd_f32";
    auto sm_4d = builder.tensor(syn_t, idx_dims, -1);
    builder.node(NodeSpec{where_f_guid, {is_neg, ninf_f, zero_f}, {sm_4d}, std::monostate{}});
    builder.node(NodeSpec{"reshape", {sm_4d}, {slot_mask_out}, std::monostate{}});

    synTensor idx_final = safe_idx_b;
    if (B * H_kv > 1) {
      const uint64_t n_bhkv = B * H_kv;
      const uint64_t group = H_q / H_kv;
      auto off_1d = builder.tensor(syn_type_int32, {n_bhkv}, -1);
      ns_RangeKernel::Params rp{};
      rp.start.i = 0;
      rp.limit.i = static_cast<int32_t>(n_bhkv * N_kv);
      rp.delta.i = static_cast<int32_t>(N_kv);
      builder.node(NodeSpec{"range_i32", {}, {off_1d}, rp});

      synTensor off_4d = nullptr;
      if (group == 1) {
        off_4d = builder.tensor(syn_type_int32, {1, H_q, 1, B}, -1);
        builder.node(NodeSpec{"reshape", {off_1d}, {off_4d}, std::monostate{}});
      } else {
        auto off_3d = builder.tensor(syn_type_int32, {1, H_kv, B}, -1);
        builder.node(NodeSpec{"reshape", {off_1d}, {off_3d}, std::monostate{}});
        auto off_gqa = emit_broadcast_to(builder, off_3d, syn_type_int32,
                                         {1, H_kv, B}, {group, H_kv, B});
        off_4d = builder.tensor(syn_type_int32, {1, H_q, 1, B}, -1);
        builder.node(NodeSpec{"reshape", {off_gqa}, {off_4d}, std::monostate{}});
      }

      idx_final = builder.tensor(syn_type_int32, {K_sel, H_q, N_q, B}, -1);
      builder.node(NodeSpec{"add_fwd_i32", {safe_idx_b, off_4d}, {idx_final}, std::monostate{}});
    }

    builder.node(NodeSpec{"reshape", {idx_final}, {idx_out}, std::monostate{}});

    if (emit_tail_mask) {
      const uint64_t n_bhkv = B * H_kv;
      const uint64_t n_tot = n_bhkv * N_kv;
      auto mask_table = builder.tensor(syn_t, {BS, n_tot}, 3);
      const uint64_t valid_tail = BS - pad_kv;
      auto z_tail = emit_constant(builder, dtype, {valid_tail}, 0.0f, 0, false);
      auto ninf_tail = emit_constant(builder, dtype, {pad_kv},
                                     -std::numeric_limits<float>::infinity(), 0, false);
      auto last_1d = builder.tensor(syn_t, {BS}, -1);
      builder.node(NodeSpec{"concat", {z_tail, ninf_tail}, {last_1d}, synAxisParams{0}});
      auto last_2d = builder.tensor(syn_t, {BS, 1}, -1);
      builder.node(NodeSpec{"reshape", {last_1d}, {last_2d}, std::monostate{}});

      synTensor one_seq = last_2d;
      if (N_kv > 1) {
        auto body = emit_constant(builder, dtype, {BS, N_kv - 1}, 0.0f, 0, false);
        one_seq = builder.tensor(syn_t, {BS, N_kv}, -1);
        builder.node(NodeSpec{"concat", {body, last_2d}, {one_seq}, synAxisParams{1}});
      }
      if (n_bhkv == 1) {
        builder.node(NodeSpec{"identity", {one_seq}, {mask_table}, std::monostate{}});
      } else {
        auto one_3d = builder.tensor(syn_t, {BS, N_kv, 1}, -1);
        builder.node(NodeSpec{"reshape", {one_seq}, {one_3d}, std::monostate{}});
        auto all_3d = emit_broadcast_to(builder, one_3d, syn_t,
                                        {BS, N_kv, 1}, {BS, N_kv, n_bhkv});
        builder.node(NodeSpec{"reshape", {all_3d}, {mask_table}, std::monostate{}});
      }
    }
  });
}

// Per-Q-chunk gather K/V (+ optional tail mask) and batched SDPA.
// Writes directly into O_prep[q0:q1] (Synapse {D_v, BS, bh, 1}).
ColdRecipe& sdpa_bs_chunk_recipe(Context& ctx, at::ScalarType dtype,
                                 uint64_t bh, uint64_t n_tot_kv, uint64_t K_sel,
                                 uint64_t BS, uint64_t D_qk, uint64_t D_v,
                                 float scale, bool use_fp8, bool has_tail_mask) {
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
  std::string sig = "sdpa_bs_chunk_v2:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(bh) + ":" + std::to_string(n_tot_kv) + ":" +
                    std::to_string(K_sel) + ":" + std::to_string(BS) + ":" +
                    std::to_string(D_qk) + ":" + std::to_string(D_v) + ":" +
                    std::to_string(scale_bits) + ":" + std::to_string(use_fp8 ? 1 : 0) + ":" +
                    std::to_string(has_tail_mask ? 1 : 0);
  const size_t io_count = 6 + (use_fp8 ? 3 : 0) + (has_tail_mask ? 1 : 0);
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_bs_c_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const std::string gather_guid =
        (dtype == at::kBFloat16) ? "gather_fwd_bf16" : "gather_fwd_f32";
    const std::string add_guid =
        (dtype == at::kBFloat16) ? "add_fwd_bf16" : "add_fwd_f32";
    const uint64_t n_gather = bh * K_sel;
    const uint64_t L_kv_sel = K_sel * BS;

    int slot = 0;
    auto q_in = builder.tensor(use_fp8 ? syn_type_fp8_143 : syn_t, {D_qk, BS, bh, 1}, slot++);
    // For FP8, reinterpret {BS * D} bytes as {BS * D / 2} BF16 rows so gather_fwd_bf16
    // moves 256B-aligned contiguous blocks at peak HBM bandwidth without 1B unpack overhead.
    auto k_tab = builder.tensor(use_fp8 ? syn_type_bf16 : syn_t,
                                {use_fp8 ? (BS * D_qk / 2) : (BS * D_qk), n_tot_kv}, slot++);
    auto v_tab = builder.tensor(use_fp8 ? syn_type_bf16 : syn_t,
                                {use_fp8 ? (BS * D_v / 2) : (BS * D_v), n_tot_kv}, slot++);
    auto idx_in = builder.tensor(syn_type_int32, {n_gather}, slot++);
    auto slot_mask_in = builder.tensor(syn_t, {K_sel, bh}, slot++);

    synTensor d_scale_q = nullptr, d_scale_k = nullptr, d_scale_v = nullptr;
    if (use_fp8) {
      d_scale_q = builder.tensor(syn_type_float, {1}, slot++);
      d_scale_k = builder.tensor(syn_type_float, {1}, slot++);
      d_scale_v = builder.tensor(syn_type_float, {1}, slot++);
    }
    synTensor mask_tab = nullptr;
    if (has_tail_mask) {
      mask_tab = builder.tensor(syn_t, {BS, n_tot_kv}, slot++);
    }
    auto o_out = builder.tensor(syn_t, {D_v, BS, bh, 1}, slot++);

    ns_GatherKernel::ParamsV2 gp{};
    gp.axis = 1;
    gp.batchDims = 0;

    synTensor k_4d = nullptr;
    synTensor v_4d = nullptr;
    if (use_fp8) {
      auto k_g_bf16 = builder.tensor(syn_type_bf16, {BS * D_qk / 2, n_gather}, -1);
      builder.node(NodeSpec{"gather_fwd_bf16", {k_tab, idx_in}, {k_g_bf16}, gp});
      auto k_g_fp8 = builder.tensor(syn_type_fp8_143, {BS * D_qk, n_gather}, -1);
      builder.node(NodeSpec{"reinterpret_cast", {k_g_bf16}, {k_g_fp8}, std::monostate{}});
      k_4d = builder.tensor(syn_type_fp8_143, {D_qk, L_kv_sel, bh, 1}, -1);
      builder.node(NodeSpec{"reshape", {k_g_fp8}, {k_4d}, std::monostate{}});

      auto v_g_bf16 = builder.tensor(syn_type_bf16, {BS * D_v / 2, n_gather}, -1);
      builder.node(NodeSpec{"gather_fwd_bf16", {v_tab, idx_in}, {v_g_bf16}, gp});
      auto v_g_fp8 = builder.tensor(syn_type_fp8_143, {BS * D_v, n_gather}, -1);
      builder.node(NodeSpec{"reinterpret_cast", {v_g_bf16}, {v_g_fp8}, std::monostate{}});
      v_4d = builder.tensor(syn_type_fp8_143, {D_v, L_kv_sel, bh, 1}, -1);
      builder.node(NodeSpec{"reshape", {v_g_fp8}, {v_4d}, std::monostate{}});
    } else {
      auto k_g = builder.tensor(syn_t, {BS * D_qk, n_gather}, -1);
      builder.node(NodeSpec{gather_guid, {k_tab, idx_in}, {k_g}, gp});
      k_4d = builder.tensor(syn_t, {D_qk, L_kv_sel, bh, 1}, -1);
      builder.node(NodeSpec{"reshape", {k_g}, {k_4d}, std::monostate{}});

      auto v_g = builder.tensor(syn_t, {BS * D_v, n_gather}, -1);
      builder.node(NodeSpec{gather_guid, {v_tab, idx_in}, {v_g}, gp});
      v_4d = builder.tensor(syn_t, {D_v, L_kv_sel, bh, 1}, -1);
      builder.node(NodeSpec{"reshape", {v_g}, {v_4d}, std::monostate{}});
    }

    auto sm_1 = builder.tensor(syn_t, {1, K_sel, bh, 1}, -1);
    builder.node(NodeSpec{"reshape", {slot_mask_in}, {sm_1}, std::monostate{}});
    auto sm_bs = emit_broadcast_to(builder, sm_1, syn_t, {1, K_sel, bh, 1}, {BS, K_sel, bh, 1});
    auto slot_mask_4d = builder.tensor(syn_t, {L_kv_sel, 1, bh, 1}, -1);
    builder.node(NodeSpec{"reshape", {sm_bs}, {slot_mask_4d}, std::monostate{}});

    synTensor mask_4d = slot_mask_4d;
    if (has_tail_mask) {
      auto m_g = builder.tensor(syn_t, {BS, n_gather}, -1);
      builder.node(NodeSpec{gather_guid, {mask_tab, idx_in}, {m_g}, gp});
      auto tail_mask_4d = builder.tensor(syn_t, {L_kv_sel, 1, bh, 1}, -1);
      builder.node(NodeSpec{"reshape", {m_g}, {tail_mask_4d}, std::monostate{}});
      mask_4d = builder.tensor(syn_t, {L_kv_sel, 1, bh, 1}, -1);
      builder.node(NodeSpec{add_guid, {tail_mask_4d, slot_mask_4d}, {mask_4d}, std::monostate{}});
    }

    if (use_fp8) {
      auto q_scale_s = emit_constant(builder, at::kFloat, {1}, kFp8E4M3Max, 0, false);
      auto d_scale_s = emit_constant(builder, at::kFloat, {1}, 1.0f / kFp8E4M3Max, 0, false);
      ns_Sdpa::ParamsV3 params{};
      std::memset(&params, 0, sizeof(params));
      params.scale = scale;
      params.is_causal = false;
      params.dropout.ratio = 0.0f;
      params.dropout.disableMaskOut = true;
      params.is_inference = true;
      params.softmax_mode = SDPA_DEFAULT_SOFTMAX;
      params.flags = SDPA_FLAGS_D_SCALE_Q | SDPA_FLAGS_D_SCALE_K | SDPA_FLAGS_D_SCALE_V |
                     SDPA_FLAGS_Q_SCALE_S | SDPA_FLAGS_D_SCALE_S;
      std::vector<synTensor> inputs{q_in, k_4d, v_4d, mask_4d, nullptr,
                                    d_scale_q, d_scale_k, d_scale_v, q_scale_s, nullptr, d_scale_s};
      builder.node(NodeSpec{"sdpa_recomp_fwd_hf8", std::move(inputs), {o_out},
                            pack_node_params(params)});
    } else {
      const std::string sdpa_guid =
          (dtype == at::kBFloat16) ? "sdpa_recomp_fwd_bf16" : "sdpa_recomp_fwd_f32";
      ns_Sdpa::ParamsV2 params{};
      std::memset(&params, 0, sizeof(params));
      params.scale = scale;
      params.is_causal = false;
      params.dropout.ratio = 0.0f;
      params.dropout.disableMaskOut = true;
      params.is_inference = true;
      params.softmax_mode = SDPA_DEFAULT_SOFTMAX;
      std::vector<synTensor> inputs{q_in, k_4d, v_4d, mask_4d};
      builder.node(NodeSpec{sdpa_guid, std::move(inputs), {o_out}, pack_node_params(params)});
    }
  });
}

// Unpack O_prep [B * N_q, H_q, BS, D_v] back to [B, H_q, L_q, D_v] or [B, L_q, H_q, D_v].
ColdRecipe& sdpa_bs_unpack_out_recipe(Context& ctx, at::ScalarType dtype,
                                      uint64_t B, uint64_t H_q, uint64_t L_q, uint64_t D_v,
                                      uint64_t BS, bool is_seq_first) {
  std::string sig = "sdpa_bs_unpack_v1:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" +
                    std::to_string(L_q) + ":" + std::to_string(D_v) + ":" +
                    std::to_string(BS) + ":" + std::to_string(is_seq_first ? 1 : 0);
  return get_or_compile_cold_recipe_sig(ctx, "cold_sdpa_bs_o_", sig, 2,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const uint64_t N_q = (L_q + BS - 1) / BS;
    const uint64_t L_q_pad = N_q * BS;
    const uint64_t pad_q = L_q_pad - L_q;
    const uint64_t q_total = B * N_q;

    auto o_prep = builder.tensor(syn_t, {D_v, BS, H_q, q_total}, 0);
    const std::vector<uint64_t> out_dims =
        is_seq_first ? std::vector<uint64_t>{D_v, H_q, L_q, B}
                     : std::vector<uint64_t>{D_v, L_q, H_q, B};
    auto out = builder.tensor(syn_t, out_dims, 1);

    if (is_seq_first) {
      auto o_t = emit_seq_first_transpose_4d(builder, o_prep, syn_t, {D_v, H_q, BS, q_total});
      if (pad_q == 0) {
        builder.node(NodeSpec{"reshape", {o_t}, {out}, std::monostate{}});
      } else {
        auto o_pad = builder.tensor(syn_t, {D_v, H_q, L_q_pad, B}, -1);
        builder.node(NodeSpec{"reshape", {o_t}, {o_pad}, std::monostate{}});
        auto o_drop = builder.tensor(syn_t, {D_v, H_q, pad_q, B}, -1);
        builder.node(NodeSpec{"split", {o_pad}, {out, o_drop}, synSplitParams{2}});
      }
    } else {
      auto o_r = builder.tensor(syn_t, {D_v * BS, H_q, N_q, B}, -1);
      builder.node(NodeSpec{"reshape", {o_prep}, {o_r}, std::monostate{}});
      auto o_t = emit_seq_first_transpose_4d(builder, o_r, syn_t, {D_v * BS, N_q, H_q, B});
      if (pad_q == 0) {
        builder.node(NodeSpec{"reshape", {o_t}, {out}, std::monostate{}});
      } else {
        auto o_pad = builder.tensor(syn_t, {D_v, L_q_pad, H_q, B}, -1);
        builder.node(NodeSpec{"reshape", {o_t}, {o_pad}, std::monostate{}});
        auto o_drop = builder.tensor(syn_t, {D_v, pad_q, H_q, B}, -1);
        builder.node(NodeSpec{"split", {o_pad}, {out, o_drop}, synSplitParams{1}});
      }
    }
  });
}

}  // namespace

namespace {

at::Tensor sdpa_validated_impl(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                               const std::optional<at::Tensor>& attn_mask, bool is_causal,
                               bool has_scale, double scale, bool enable_gqa,
                               bool is_seq_first, const std::optional<at::Tensor>& sinks) {
  TORCH_CHECK(query.defined() && key.defined() && value.defined(),
              "GaudiRT SDPA: query, key, value must be defined");
  TORCH_CHECK(query.device().is_privateuseone() &&
                  key.device() == query.device() &&
                  value.device() == query.device(),
              "GaudiRT SDPA: query, key, value must be on the same gaudirt device");
  const auto dtype = query.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
              "GaudiRT SDPA: only bfloat16 and float32 are supported, got ", dtype);
  TORCH_CHECK(key.scalar_type() == dtype && value.scalar_type() == dtype,
              "GaudiRT SDPA: query, key, value must have matching dtypes");

  const bool is_3d = (query.dim() == 3);
  TORCH_CHECK(is_3d || query.dim() == 4,
              "GaudiRT SDPA: expected rank 3 or 4 tensors, got rank ", query.dim());
  TORCH_CHECK(key.dim() == query.dim() && value.dim() == query.dim(),
              "GaudiRT SDPA: query, key, value must have the same rank");

  at::Tensor q4 = is_3d ? query.unsqueeze(0) : query;
  at::Tensor k4 = is_3d ? key.unsqueeze(0) : key;
  at::Tensor v4 = is_3d ? value.unsqueeze(0) : value;

  const int64_t B = q4.size(0);
  const int64_t seq_dim = is_seq_first ? 1 : 2;
  const int64_t head_dim_idx = is_seq_first ? 2 : 1;
  const int64_t H_q = q4.size(head_dim_idx);
  const int64_t L_q = q4.size(seq_dim);
  const int64_t D_qk = q4.size(3);
  const int64_t H_kv = k4.size(head_dim_idx);
  const int64_t L_kv = k4.size(seq_dim);
  const int64_t D_v = v4.size(3);

  TORCH_CHECK(B > 0 && H_q > 0 && H_kv > 0 && L_q > 0 && L_kv > 0 && D_qk > 0 && D_v > 0,
              "GaudiRT SDPA: all dimensions must be positive");
  TORCH_CHECK(k4.size(0) == B && v4.size(0) == B && v4.size(head_dim_idx) == H_kv &&
                  k4.size(3) == D_qk && v4.size(seq_dim) == L_kv,
              "GaudiRT SDPA: incompatible Q/K/V shapes ", q4.sizes(), ", ",
              k4.sizes(), ", ", v4.sizes());
  if (H_q != H_kv) {
    TORCH_CHECK(enable_gqa && (H_q % H_kv == 0),
                "GaudiRT SDPA: head count mismatch (H_q=", H_q, ", H_kv=", H_kv,
                ") requires enable_gqa=True and H_q % H_kv == 0");
  }

  const bool has_mask = attn_mask.has_value() && attn_mask->defined();
  if (has_mask) {
    TORCH_CHECK(!is_causal,
                "GaudiRT SDPA: cannot set both attn_mask and is_causal=True");
    TORCH_CHECK(attn_mask->device() == query.device(),
                "GaudiRT SDPA: attn_mask must be on the same gaudirt device");
    const auto md = attn_mask->scalar_type();
    TORCH_CHECK(md == at::kBool || md == at::kBFloat16 || md == at::kFloat,
                "GaudiRT SDPA: unsupported attn_mask dtype ", md);
  }

  const bool has_sinks = sinks.has_value() && sinks->defined() && sinks->numel() > 0;
  at::Tensor sink_1d_f32;
  if (has_sinks) {
    TORCH_CHECK(sinks->device() == query.device(),
                "GaudiRT SDPA: sinks must be on the same gaudirt device");
    TORCH_CHECK(sinks->scalar_type() == at::kFloat || sinks->scalar_type() == at::kBFloat16,
                "GaudiRT SDPA: sinks must be float32 or bfloat16, got ", sinks->scalar_type());
    at::Tensor s_f32 =
        (sinks->scalar_type() == at::kFloat) ? *sinks : sinks->to(at::kFloat);
    if (s_f32.dim() == 1) {
      TORCH_CHECK(s_f32.size(0) == H_q,
                  "GaudiRT SDPA: 1D sinks length (", s_f32.size(0), ") must equal H_q (", H_q, ")");
      sink_1d_f32 = s_f32;
    } else if (s_f32.dim() == 2) {
      TORCH_CHECK(s_f32.size(1) == H_q && s_f32.size(0) >= 1,
                  "GaudiRT SDPA: 2D sinks shape ", s_f32.sizes(), " must be [S_sink>=1, H_q=", H_q, "]");
      if (s_f32.size(0) == 1) {
        sink_1d_f32 = s_f32.squeeze(0);
      } else {
        auto s_max = at::amax(s_f32, {0}, true);
        sink_1d_f32 = at::add(s_max.squeeze(0),
                              at::log(at::sum(at::exp(at::sub(s_f32, s_max)), {0}, false)));
      }
    } else {
      TORCH_CHECK(false, "GaudiRT SDPA: sinks must be rank 1 [H_q] or rank 2 [S_sink, H_q], got rank ",
                  s_f32.dim());
    }
  }

  const float scale_f =
      has_scale ? static_cast<float>(scale)
                : static_cast<float>(1.0 / std::sqrt(static_cast<double>(D_qk)));
  TORCH_CHECK(std::isfinite(scale_f), "GaudiRT SDPA: scale must be finite");

  auto ctx = current();
  TORCH_CHECK(query.device().index() == ctx->device_index,
              "GaudiRT SDPA: tensor device index mismatch with current gaudirt device");
  synStreamHandle stream = ctx->stream();

  const bool use_fp8 = fp8_sdpa_enabled() && (dtype == at::kBFloat16) && !has_mask;

  at::Tensor k_c = ensure_contiguous_aligned(k4, *ctx);
  at::Tensor v_c = ensure_contiguous_aligned(v4, *ctx);
  at::Tensor sink_c;
  const at::Tensor* sink_ptr = nullptr;
  if (has_sinks) {
    sink_c = ensure_contiguous_aligned(sink_1d_f32, *ctx);
    sink_ptr = &sink_c;
  }
  const std::vector<int64_t> out_shape =
      is_seq_first ? std::vector<int64_t>{B, L_q, H_q, D_v}
                   : std::vector<int64_t>{B, H_q, L_q, D_v};
  at::Tensor out4 = at::empty(out_shape, q4.options());

  const bool auto_pad_128 =
      use_fp8 && !has_mask && !is_causal &&
      (L_kv >= 1024) && (((L_kv % 128) != 0) || ((L_q % 128) != 0));
  const int64_t L_kv_pad = auto_pad_128 ? (((L_kv + 127) / 128) * 128) : L_kv;
  const int64_t L_q_pad_full = auto_pad_128 ? (((L_q + 127) / 128) * 128) : L_q;

  int64_t q_slice = 0;
  if (should_q_slice(B, H_q, L_q_pad_full, has_mask, is_causal, use_fp8, &q_slice)) {
    // Pre-transform K/V once across all Q slices (eliminates N redundant transposes & FP8 quants).
    at::Tensor k_ready = k_c;
    at::Tensor v_ready = v_c;
    at::Tensor d_scale_k, d_scale_v;
    const bool need_kv_prep = use_fp8 || is_seq_first || (H_q != H_kv) || (L_kv_pad != L_kv);
    if (need_kv_prep) {
      auto& kv_rec = sdpa_prep_kv_recipe(
          *ctx, dtype, static_cast<uint64_t>(B), static_cast<uint64_t>(H_q),
          static_cast<uint64_t>(H_kv), static_cast<uint64_t>(L_kv),
          static_cast<uint64_t>(L_kv_pad), static_cast<uint64_t>(D_qk),
          static_cast<uint64_t>(D_v), is_seq_first, use_fp8);
      auto kv_opts = use_fp8 ? q4.options().dtype(at::kByte) : q4.options();
      k_ready = at::empty({B, H_q, L_kv_pad, D_qk}, kv_opts);
      v_ready = at::empty({B, H_q, L_kv_pad, D_v}, kv_opts);
      std::vector<uint64_t> kv_addrs = {
          address_of(k_c, *ctx), address_of(v_c, *ctx),
          address_of(k_ready, *ctx), address_of(v_ready, *ctx)};
      if (use_fp8) {
        d_scale_k = at::empty({1}, q4.options().dtype(at::kFloat));
        d_scale_v = at::empty({1}, q4.options().dtype(at::kFloat));
        kv_addrs.push_back(address_of(d_scale_k, *ctx));
        kv_addrs.push_back(address_of(d_scale_v, *ctx));
      }
      launch_cold_recipe_addrs(*ctx, stream, kv_rec, kv_addrs, "sdpa_prep_kv");
    }

    for (int64_t q0 = 0; q0 < L_q; q0 += q_slice) {
      const int64_t qs = std::min(q_slice, L_q - q0);
      const int64_t qs_pad = auto_pad_128 ? (((qs + 127) / 128) * 128) : qs;
      at::Tensor q_sub = ensure_contiguous_aligned(q4.narrow(seq_dim, q0, qs), *ctx);
      at::Tensor out_dst = out4.narrow(seq_dim, q0, qs);
      const bool direct_out =
          out_dst.is_contiguous() &&
          ((reinterpret_cast<uintptr_t>(out_dst.data_ptr()) % 256u) == 0u);
      at::Tensor out_sub = direct_out
                               ? out_dst
                               : at::empty(is_seq_first
                                               ? std::vector<int64_t>{B, qs, H_q, D_v}
                                               : std::vector<int64_t>{B, H_q, qs, D_v},
                                           q4.options());
      if (use_fp8) {
        launch_single_sdpa_hf8(*ctx, stream, q_sub, k_ready, v_ready,
                               &d_scale_k, &d_scale_v, sink_ptr, out_sub, false, scale_f,
                               is_seq_first, true, static_cast<uint64_t>(qs_pad),
                               static_cast<uint64_t>(L_kv), static_cast<uint64_t>(L_kv_pad));
      } else {
        launch_single_sdpa(*ctx, stream, q_sub, k_ready, v_ready, nullptr, sink_ptr, out_sub,
                           false, scale_f, is_seq_first, need_kv_prep);
      }
      if (!direct_out) {
        copy(out_dst, out_sub, true);
      }
    }
  } else {
    at::Tensor q_c = ensure_contiguous_aligned(q4, *ctx);
    if (use_fp8) {
      launch_single_sdpa_hf8(*ctx, stream, q_c, k_c, v_c, nullptr, nullptr, sink_ptr, out4,
                             is_causal, scale_f, is_seq_first, false,
                             static_cast<uint64_t>(L_q_pad_full), static_cast<uint64_t>(L_kv),
                             static_cast<uint64_t>(L_kv_pad));
    } else {
      at::Tensor mask_c;
      const at::Tensor* mask_ptr = nullptr;
      if (has_mask) {
        mask_c = ensure_contiguous_aligned(*attn_mask, *ctx);
        mask_ptr = &mask_c;
      }
      launch_single_sdpa(*ctx, stream, q_c, k_c, v_c, mask_ptr, sink_ptr, out4, is_causal, scale_f,
                         is_seq_first, false);
    }
  }

  return is_3d ? out4.squeeze(0) : out4;
}

}  // namespace

at::Tensor sdpa_validated(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                          const std::optional<at::Tensor>& attn_mask, bool is_causal,
                          bool has_scale, double scale, bool enable_gqa,
                          bool is_seq_first) {
  return sdpa_validated_impl(query, key, value, attn_mask, is_causal,
                             has_scale, scale, enable_gqa, is_seq_first, std::nullopt);
}

at::Tensor sdpa_with_sink_op(const at::Tensor& query, const at::Tensor& key,
                             const at::Tensor& value, const at::Tensor& sinks,
                             const std::optional<at::Tensor>& attn_mask,
                             bool is_causal, std::optional<double> scale,
                             bool enable_gqa, bool is_seq_first) {
  return sdpa_validated_impl(query, key, value, attn_mask, is_causal,
                             scale.has_value(), scale.value_or(0.0), enable_gqa,
                             is_seq_first, sinks);
}

at::Tensor sdpa_with_sink_validated(const at::Tensor& query, const at::Tensor& key,
                                    const at::Tensor& value, const at::Tensor& sinks,
                                    const std::optional<at::Tensor>& attn_mask,
                                    bool is_causal, bool has_scale, double scale,
                                    bool enable_gqa, bool is_seq_first) {
  return sdpa_validated_impl(query, key, value, attn_mask, is_causal,
                             has_scale, scale, enable_gqa, is_seq_first, sinks);
}

at::Tensor scaled_dot_product_attention_op(const at::Tensor& query, const at::Tensor& key,
                                           const at::Tensor& value,
                                           const std::optional<at::Tensor>& attn_mask,
                                           double dropout_p, bool is_causal,
                                           std::optional<double> scale, bool enable_gqa) {
  TORCH_CHECK(dropout_p == 0.0,
              "GaudiRT SDPA: inference runtime requires dropout_p == 0.0, got ", dropout_p);
  return sdpa_validated(query, key, value, attn_mask, is_causal,
                        scale.has_value(), scale.value_or(0.0), enable_gqa);
}

at::Tensor block_sparse_sdpa_validated(const at::Tensor& query, const at::Tensor& key,
                                       const at::Tensor& value, const at::Tensor& block_indices,
                                       int64_t block_size, bool has_scale, double scale,
                                       bool use_fp8, bool is_seq_first) {
  TORCH_CHECK(query.defined() && key.defined() && value.defined() && block_indices.defined(),
              "GaudiRT block_sparse_sdpa: query, key, value, block_indices must be defined");
  TORCH_CHECK(query.device().is_privateuseone() &&
                  key.device() == query.device() &&
                  value.device() == query.device() &&
                  block_indices.device() == query.device(),
              "GaudiRT block_sparse_sdpa: all tensors must be on the same gaudirt device");
  const auto dtype = query.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
              "GaudiRT block_sparse_sdpa: only bfloat16 and float32 are supported, got ", dtype);
  TORCH_CHECK(key.scalar_type() == dtype && value.scalar_type() == dtype,
              "GaudiRT block_sparse_sdpa: query, key, value must have matching dtypes");
  TORCH_CHECK(block_indices.scalar_type() == at::kInt,
              "GaudiRT block_sparse_sdpa: block_indices must be int32, got ",
              block_indices.scalar_type());
  TORCH_CHECK(block_size >= 64 && (block_size % 64) == 0,
              "GaudiRT block_sparse_sdpa: block_size must be a positive multiple of 64, got ",
              block_size);
  if (use_fp8) {
    TORCH_CHECK(dtype == at::kBFloat16,
                "GaudiRT block_sparse_sdpa: use_fp8=True requires bfloat16 Q/K/V, got ", dtype);
  }

  const bool is_3d = (query.dim() == 3);
  TORCH_CHECK(is_3d || query.dim() == 4,
              "GaudiRT block_sparse_sdpa: expected rank 3 or 4 Q/K/V, got rank ", query.dim());
  TORCH_CHECK(key.dim() == query.dim() && value.dim() == query.dim(),
              "GaudiRT block_sparse_sdpa: query, key, value must have the same rank");

  at::Tensor q4 = is_3d ? query.unsqueeze(0) : query;
  at::Tensor k4 = is_3d ? key.unsqueeze(0) : key;
  at::Tensor v4 = is_3d ? value.unsqueeze(0) : value;

  const int64_t B = q4.size(0);
  const int64_t seq_dim = is_seq_first ? 1 : 2;
  const int64_t head_dim_idx = is_seq_first ? 2 : 1;
  const int64_t H_q = q4.size(head_dim_idx);
  const int64_t L_q = q4.size(seq_dim);
  const int64_t D_qk = q4.size(3);
  const int64_t H_kv = k4.size(head_dim_idx);
  const int64_t L_kv = k4.size(seq_dim);
  const int64_t D_v = v4.size(3);

  TORCH_CHECK(B > 0 && H_q > 0 && H_kv > 0 && L_q > 0 && L_kv > 0 && D_qk > 0 && D_v > 0,
              "GaudiRT block_sparse_sdpa: all dimensions must be positive");
  TORCH_CHECK(k4.size(0) == B && v4.size(0) == B && v4.size(head_dim_idx) == H_kv &&
                  k4.size(3) == D_qk && v4.size(seq_dim) == L_kv,
              "GaudiRT block_sparse_sdpa: incompatible Q/K/V shapes ", q4.sizes(), ", ",
              k4.sizes(), ", ", v4.sizes());
  TORCH_CHECK((H_q % H_kv) == 0,
              "GaudiRT block_sparse_sdpa: H_q (", H_q, ") must be divisible by H_kv (", H_kv, ")");

  const int64_t BS = block_size;
  const int64_t N_q = (L_q + BS - 1) / BS;
  const int64_t N_kv = (L_kv + BS - 1) / BS;
  const int64_t pad_kv = N_kv * BS - L_kv;
  TORCH_CHECK(B * H_kv * N_kv <= INT32_MAX,
              "GaudiRT block_sparse_sdpa: total KV block table exceeds int32 range");

  // Normalize block_indices to 4D [B_idx, H_idx, N_q, K_sel].
  at::Tensor idx4 = block_indices;
  if (idx4.dim() == 2) {
    idx4 = idx4.unsqueeze(0).unsqueeze(0);
  } else if (idx4.dim() == 3) {
    idx4 = idx4.unsqueeze(0);
  } else {
    TORCH_CHECK(idx4.dim() == 4,
                "GaudiRT block_sparse_sdpa: block_indices must have rank 2..4, got ",
                block_indices.dim());
  }
  const int64_t B_idx = idx4.size(0);
  const int64_t H_idx = idx4.size(1);
  const int64_t N_q_idx = idx4.size(2);
  const int64_t K_sel = idx4.size(3);
  TORCH_CHECK((B_idx == 1 || B_idx == B) && (H_idx == 1 || H_idx == H_q),
              "GaudiRT block_sparse_sdpa: block_indices batch/head dims (", B_idx, ", ", H_idx,
              ") are not broadcastable to (", B, ", ", H_q, ")");
  TORCH_CHECK(N_q_idx == N_q,
              "GaudiRT block_sparse_sdpa: block_indices N_q (", N_q_idx,
              ") must equal ceil(L_q / block_size) = ", N_q);
  TORCH_CHECK(K_sel > 0 && K_sel <= N_kv,
              "GaudiRT block_sparse_sdpa: block_indices K_sel (", K_sel,
              ") must be in [1, N_kv=", N_kv, "]");

  const float scale_f =
      has_scale ? static_cast<float>(scale)
                : static_cast<float>(1.0 / std::sqrt(static_cast<double>(D_qk)));
  TORCH_CHECK(std::isfinite(scale_f), "GaudiRT block_sparse_sdpa: scale must be finite");

  auto ctx = current();
  TORCH_CHECK(query.device().index() == ctx->device_index,
              "GaudiRT block_sparse_sdpa: tensor device index mismatch with current gaudirt device");
  synStreamHandle stream = ctx->stream();

  at::Tensor q_c = ensure_contiguous_aligned(q4, *ctx);
  at::Tensor k_c = ensure_contiguous_aligned(k4, *ctx);
  at::Tensor v_c = ensure_contiguous_aligned(v4, *ctx);
  if (address_of(k_c, *ctx) == address_of(v_c, *ctx)) {
    at::Tensor v_copy = at::empty(v_c.sizes(), v_c.options());
    copy(v_copy, v_c, true);
    v_c = std::move(v_copy);
  }
  at::Tensor idx_c = ensure_contiguous_aligned(idx4, *ctx);

  const int64_t q_total = B * N_q;
  const int64_t n_tot_kv = B * H_kv * N_kv;
  const bool has_tail_mask = (pad_kv > 0);

  // 1. Prep Q -> [B * N_q, H_q, BS, D_qk] (FP8 or BF16/FP32).
  auto q_prep_opts = use_fp8 ? q4.options().dtype(at::kByte) : q4.options();
  at::Tensor q_prep = at::empty({q_total, H_q, BS, D_qk}, q_prep_opts);
  at::Tensor d_scale_q;
  {
    auto& q_rec = sdpa_bs_prep_q_recipe(
        *ctx, dtype, static_cast<uint64_t>(B), static_cast<uint64_t>(H_q),
        static_cast<uint64_t>(L_q), static_cast<uint64_t>(D_qk),
        static_cast<uint64_t>(BS), is_seq_first, use_fp8);
    std::vector<uint64_t> addrs{address_of(q_c, *ctx), address_of(q_prep, *ctx)};
    if (use_fp8) {
      d_scale_q = at::empty({1}, q4.options().dtype(at::kFloat));
      addrs.push_back(address_of(d_scale_q, *ctx));
    }
    launch_cold_recipe_addrs(*ctx, stream, q_rec, addrs, "sdpa_bs_prep_q");
  }

  // 2. Prep K, V -> [B * H_kv * N_kv, BS * D] (skip when already head-first, aligned, non-FP8).
  at::Tensor k_table = k_c;
  at::Tensor v_table = v_c;
  at::Tensor d_scale_k, d_scale_v;
  if (use_fp8 || is_seq_first || has_tail_mask) {
    auto& kv_rec = sdpa_bs_prep_kv_recipe(
        *ctx, dtype, static_cast<uint64_t>(B), static_cast<uint64_t>(H_kv),
        static_cast<uint64_t>(L_kv), static_cast<uint64_t>(D_qk),
        static_cast<uint64_t>(D_v), static_cast<uint64_t>(BS),
        is_seq_first, use_fp8);
    auto kv_opts = use_fp8 ? q4.options().dtype(at::kByte) : q4.options();
    k_table = at::empty({n_tot_kv, BS * D_qk}, kv_opts);
    v_table = at::empty({n_tot_kv, BS * D_v}, kv_opts);
    std::vector<uint64_t> addrs{
        address_of(k_c, *ctx), address_of(v_c, *ctx),
        address_of(k_table, *ctx), address_of(v_table, *ctx)};
    if (use_fp8) {
      d_scale_k = at::empty({1}, q4.options().dtype(at::kFloat));
      d_scale_v = at::empty({1}, q4.options().dtype(at::kFloat));
      addrs.push_back(address_of(d_scale_k, *ctx));
      addrs.push_back(address_of(d_scale_v, *ctx));
    }
    launch_cold_recipe_addrs(*ctx, stream, kv_rec, addrs, "sdpa_bs_prep_kv");
  }

  // 3. Prep block indices -> [B * N_q, H_q, K_sel] + sentinel slot mask + optional exact tail mask table.
  at::Tensor idx_prep = at::empty({q_total, H_q, K_sel}, idx4.options());
  at::Tensor slot_mask_prep = at::empty({q_total, H_q, K_sel}, q4.options());
  at::Tensor tail_mask_table;
  {
    auto& idx_rec = sdpa_bs_prep_idx_recipe(
        *ctx, dtype, static_cast<uint64_t>(B), static_cast<uint64_t>(H_q),
        static_cast<uint64_t>(H_kv), static_cast<uint64_t>(B_idx),
        static_cast<uint64_t>(H_idx), static_cast<uint64_t>(N_q),
        static_cast<uint64_t>(K_sel), static_cast<uint64_t>(N_kv),
        static_cast<uint64_t>(BS), static_cast<uint64_t>(pad_kv));
    std::vector<uint64_t> addrs{
        address_of(idx_c, *ctx), address_of(idx_prep, *ctx), address_of(slot_mask_prep, *ctx)};
    if (has_tail_mask) {
      tail_mask_table = at::empty({n_tot_kv, BS}, q4.options());
      addrs.push_back(address_of(tail_mask_table, *ctx));
    }
    launch_cold_recipe_addrs(*ctx, stream, idx_rec, addrs, "sdpa_bs_prep_idx");
  }

  // 4. Chunked gather + batched SDPA into O_prep [B * N_q, H_q, BS, D_v].
  at::Tensor o_prep = at::empty({q_total, H_q, BS, D_v}, q4.options());
  const int64_t q_chunk = choose_sparse_q_chunk(
      q_total, H_q, K_sel, BS, D_qk, D_v, use_fp8, true);
  const uint64_t k_tab_addr = address_of(k_table, *ctx);
  const uint64_t v_tab_addr = address_of(v_table, *ctx);
  const uint64_t dsq_addr = use_fp8 ? address_of(d_scale_q, *ctx) : 0;
  const uint64_t dsk_addr = use_fp8 ? address_of(d_scale_k, *ctx) : 0;
  const uint64_t dsv_addr = use_fp8 ? address_of(d_scale_v, *ctx) : 0;
  const uint64_t mask_tab_addr = has_tail_mask ? address_of(tail_mask_table, *ctx) : 0;

  for (int64_t q0 = 0; q0 < q_total; q0 += q_chunk) {
    const int64_t qc = std::min(q_chunk, q_total - q0);
    const uint64_t bh = static_cast<uint64_t>(qc * H_q);

    at::Tensor q_sub = ensure_contiguous_aligned(q_prep.narrow(0, q0, qc), *ctx);
    at::Tensor idx_sub = ensure_contiguous_aligned(idx_prep.narrow(0, q0, qc), *ctx);
    at::Tensor sm_sub = ensure_contiguous_aligned(slot_mask_prep.narrow(0, q0, qc), *ctx);
    at::Tensor o_dst = o_prep.narrow(0, q0, qc);
    const bool direct_out =
        o_dst.is_contiguous() &&
        ((reinterpret_cast<uintptr_t>(o_dst.data_ptr()) % 256u) == 0u);
    at::Tensor o_sub = direct_out ? o_dst : at::empty({qc, H_q, BS, D_v}, q4.options());

    auto& chunk_rec = sdpa_bs_chunk_recipe(
        *ctx, dtype, bh, static_cast<uint64_t>(n_tot_kv),
        static_cast<uint64_t>(K_sel), static_cast<uint64_t>(BS),
        static_cast<uint64_t>(D_qk), static_cast<uint64_t>(D_v),
        scale_f, use_fp8, has_tail_mask);

    std::vector<uint64_t> addrs;
    addrs.reserve(10);
    addrs.push_back(address_of(q_sub, *ctx));
    addrs.push_back(k_tab_addr);
    addrs.push_back(v_tab_addr);
    addrs.push_back(address_of(idx_sub, *ctx));
    addrs.push_back(address_of(sm_sub, *ctx));
    if (use_fp8) {
      addrs.push_back(dsq_addr);
      addrs.push_back(dsk_addr);
      addrs.push_back(dsv_addr);
    }
    if (has_tail_mask) {
      addrs.push_back(mask_tab_addr);
    }
    addrs.push_back(address_of(o_sub, *ctx));

    launch_cold_recipe_addrs(*ctx, stream, chunk_rec, addrs, "sdpa_bs_chunk");

    if (!direct_out) {
      copy(o_dst, o_sub, true);
    }
  }

  // 5. Unpack O_prep -> [B, H_q, L_q, D_v] or [B, L_q, H_q, D_v].
  const std::vector<int64_t> out_shape =
      is_seq_first ? std::vector<int64_t>{B, L_q, H_q, D_v}
                   : std::vector<int64_t>{B, H_q, L_q, D_v};
  at::Tensor out4 = at::empty(out_shape, q4.options());
  {
    auto& unpack_rec = sdpa_bs_unpack_out_recipe(
        *ctx, dtype, static_cast<uint64_t>(B), static_cast<uint64_t>(H_q),
        static_cast<uint64_t>(L_q), static_cast<uint64_t>(D_v),
        static_cast<uint64_t>(BS), is_seq_first);
    std::vector<uint64_t> addrs{address_of(o_prep, *ctx), address_of(out4, *ctx)};
    launch_cold_recipe_addrs(*ctx, stream, unpack_rec, addrs, "sdpa_bs_unpack");
  }

  return is_3d ? out4.squeeze(0) : out4;
}

at::Tensor block_sparse_sdpa_op(const at::Tensor& query, const at::Tensor& key,
                                const at::Tensor& value, const at::Tensor& block_indices,
                                int64_t block_size, std::optional<double> scale, bool use_fp8) {
  return block_sparse_sdpa_validated(query, key, value, block_indices, block_size,
                                     scale.has_value(), scale.value_or(0.0), use_fp8, false);
}

namespace {

ColdRecipe& block_topk_recipe(Context& ctx, at::ScalarType dtype,
                              uint64_t rows, uint64_t width, uint64_t k) {
  std::string sig = "block_topk_v1:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(rows) + ":" + std::to_string(width) + ":" +
                    std::to_string(k);
  return get_or_compile_cold_recipe_sig(ctx, "cold_btopk_", sig, 2,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    auto scores = builder.tensor(syn_t, {width, rows}, 0);
    auto out_vals = builder.tensor(syn_t, {k, rows}, -1);
    auto out_idx = builder.tensor(syn_type_int32, {k, rows}, 1);
    synBeamParams bp(static_cast<unsigned>(k), 0u, 0u);
    builder.node(NodeSpec{"topk", {scores}, {out_vals, out_idx}, pack_node_params(bp)});
  });
}

}  // namespace

at::Tensor block_topk_op(const at::Tensor& scores, int64_t k) {
  TORCH_CHECK(scores.defined() && scores.device().is_privateuseone(),
              "GaudiRT block_topk: scores must be a defined gaudirt tensor");
  const auto dtype = scores.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
              "GaudiRT block_topk: only bfloat16 and float32 are supported, got ", dtype);
  TORCH_CHECK(scores.dim() >= 1, "GaudiRT block_topk: scores must have rank >= 1");
  const int64_t width = scores.size(-1);
  TORCH_CHECK(width > 0 && k > 0 && k <= width,
              "GaudiRT block_topk: k (", k, ") must be in [1, ", width, "]");
  const int64_t rows = scores.numel() / width;
  TORCH_CHECK(rows > 0, "GaudiRT block_topk: empty tensor unsupported");

  auto ctx = current();
  TORCH_CHECK(scores.device().index() == ctx->device_index,
              "GaudiRT block_topk: tensor device index mismatch with current gaudirt device");
  at::Tensor scores_c = ensure_contiguous_aligned(scores, *ctx);

  std::vector<int64_t> out_shape(scores.sizes().begin(), scores.sizes().end());
  out_shape.back() = k;
  at::Tensor out = at::empty(out_shape, scores.options().dtype(at::kInt));

  auto& recipe = block_topk_recipe(*ctx, dtype, static_cast<uint64_t>(rows),
                                   static_cast<uint64_t>(width), static_cast<uint64_t>(k));
  std::vector<uint64_t> addrs{address_of(scores_c, *ctx), address_of(out, *ctx)};
  launch_cold_recipe_addrs(*ctx, ctx->stream(), recipe, addrs, "block_topk");
  return out;
}

namespace {

// Fused block-mean-pool(Q, K) -> batch_gemm(Q_pool, K_pool^T) * scale + optional prior_bias -> topk.
// Returns int32 [B, H_q, N_q, K_sel] (Synapse {K_sel, N_q, H_q, B}) fully on-device.
ColdRecipe& pooled_kv_topk_recipe(Context& ctx, at::ScalarType dtype,
                                  uint64_t B, uint64_t H_q, uint64_t H_kv,
                                  uint64_t L_q, uint64_t L_kv, uint64_t D,
                                  uint64_t BS, uint64_t K_sel, bool is_seq_first,
                                  bool has_bias, const std::vector<uint64_t>& bias_dims) {
  std::string sig = "pooled_kv_topk_v1:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(B) + ":" + std::to_string(H_q) + ":" + std::to_string(H_kv) + ":" +
                    std::to_string(L_q) + ":" + std::to_string(L_kv) + ":" + std::to_string(D) + ":" +
                    std::to_string(BS) + ":" + std::to_string(K_sel) + ":" +
                    std::to_string(is_seq_first ? 1 : 0) + ":" + std::to_string(has_bias ? 1 : 0);
  if (has_bias) {
    for (auto d : bias_dims) sig += ":" + std::to_string(d);
  }
  const size_t io_count = has_bias ? 4 : 3;
  return get_or_compile_cold_recipe_sig(ctx, "cold_pkv_topk_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    const std::string mul_guid = (dtype == at::kBFloat16) ? "mult_fwd_bf16" : "mult_fwd_f32";
    const std::string add_guid = (dtype == at::kBFloat16) ? "add_fwd_bf16" : "add_fwd_f32";
    const uint64_t N_q = (L_q + BS - 1) / BS;
    const uint64_t N_kv = (L_kv + BS - 1) / BS;
    const uint64_t bh_q = B * H_q;

    const std::vector<uint64_t> q_in_dims =
        is_seq_first ? std::vector<uint64_t>{D, H_q, L_q, B}
                     : std::vector<uint64_t>{D, L_q, H_q, B};
    const std::vector<uint64_t> k_in_dims =
        is_seq_first ? std::vector<uint64_t>{D, H_kv, L_kv, B}
                     : std::vector<uint64_t>{D, L_kv, H_kv, B};
    auto q_in = builder.tensor(syn_t, q_in_dims, 0);
    auto k_in = builder.tensor(syn_t, k_in_dims, 1);
    synTensor bias_in = nullptr;
    if (has_bias) {
      bias_in = builder.tensor(syn_t, bias_dims, 2);
    }
    auto out_idx = builder.tensor(syn_type_int32, {K_sel, N_q, H_q, B}, has_bias ? 3 : 2);

    auto emit_pool = [&](synTensor x_in, uint64_t L, uint64_t H, uint64_t N) -> synTensor {
      synTensor x_hf = is_seq_first
                           ? emit_seq_first_transpose_4d(builder, x_in, syn_t, {D, L, H, B})
                           : x_in;
      const uint64_t bh = B * H;
      const uint64_t n_full = L / BS;
      const uint64_t rem = L - n_full * BS;

      auto reduce_mean_axis1 = [&](synTensor src_3d, uint64_t r_len, uint64_t outer) -> synTensor {
        synTensor src_f32 = (dtype == at::kFloat)
                                ? src_3d
                                : emit_cast(builder, src_3d, {D, r_len, outer}, at::kBFloat16, at::kFloat);
        auto m_f32 = builder.tensor(syn_type_float, {D, 1, outer}, -1);
        builder.node(NodeSpec{"reduce_mean_f32", {src_f32}, {m_f32}, ns_Reduction::Params{1}});
        return (dtype == at::kFloat)
                   ? m_f32
                   : emit_cast(builder, m_f32, {D, 1, outer}, at::kFloat, at::kBFloat16);
      };

      if (rem == 0) {
        auto x3 = builder.tensor(syn_t, {D, BS, n_full * bh}, -1);
        builder.node(NodeSpec{"reshape", {x_hf}, {x3}, std::monostate{}});
        auto m = reduce_mean_axis1(x3, BS, n_full * bh);
        auto pooled = builder.tensor(syn_t, {D, N, bh}, -1);
        builder.node(NodeSpec{"reshape", {m}, {pooled}, std::monostate{}});
        return pooled;
      }
      if (n_full == 0) {
        auto x3 = builder.tensor(syn_t, {D, rem, bh}, -1);
        builder.node(NodeSpec{"reshape", {x_hf}, {x3}, std::monostate{}});
        return reduce_mean_axis1(x3, rem, bh);  // {D, 1, bh}
      }
      auto x_main = builder.tensor(syn_t, {D, n_full * BS, H, B}, -1);
      auto x_tail = builder.tensor(syn_t, {D, rem, H, B}, -1);
      builder.node(NodeSpec{"split", {x_hf}, {x_main, x_tail}, synSplitParams{1}});

      auto m3_in = builder.tensor(syn_t, {D, BS, n_full * bh}, -1);
      builder.node(NodeSpec{"reshape", {x_main}, {m3_in}, std::monostate{}});
      auto m3_out = reduce_mean_axis1(m3_in, BS, n_full * bh);
      auto main_pooled = builder.tensor(syn_t, {D, n_full, bh}, -1);
      builder.node(NodeSpec{"reshape", {m3_out}, {main_pooled}, std::monostate{}});

      auto t3_in = builder.tensor(syn_t, {D, rem, bh}, -1);
      builder.node(NodeSpec{"reshape", {x_tail}, {t3_in}, std::monostate{}});
      auto tail_pooled = reduce_mean_axis1(t3_in, rem, bh);  // {D, 1, bh}

      auto pooled = builder.tensor(syn_t, {D, N, bh}, -1);
      builder.node(NodeSpec{"concat", {main_pooled, tail_pooled}, {pooled}, synAxisParams{1}});
      return pooled;
    };

    synTensor q_pool = emit_pool(q_in, L_q, H_q, N_q);    // {D, N_q, B * H_q}
    synTensor k_pool = emit_pool(k_in, L_kv, H_kv, N_kv); // {D, N_kv, B * H_kv}
    if (H_q != H_kv) {
      auto k4 = builder.tensor(syn_t, {D, N_kv, H_kv, B}, -1);
      builder.node(NodeSpec{"reshape", {k_pool}, {k4}, std::monostate{}});
      auto k_exp = emit_gqa_expand(builder, k4, syn_t, D, N_kv, H_kv, H_q, B);
      k_pool = builder.tensor(syn_t, {D, N_kv, bh_q}, -1);
      builder.node(NodeSpec{"reshape", {k_exp}, {k_pool}, std::monostate{}});
    }

    auto raw_scores = builder.tensor(syn_t, {N_kv, N_q, bh_q}, -1);
    builder.node(NodeSpec{"batch_gemm", {q_pool, k_pool}, {raw_scores}, synGEMMParams{false, true}});

    const float inv_sqrt_d = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    auto scale_c = emit_constant(builder, dtype, {1}, inv_sqrt_d, 0, false);
    auto scores = builder.tensor(syn_t, {N_kv, N_q, bh_q}, -1);
    builder.node(NodeSpec{mul_guid, {raw_scores, scale_c}, {scores}, std::monostate{}});

    if (has_bias) {
      auto scores_4d = builder.tensor(syn_t, {N_kv, N_q, H_q, B}, -1);
      builder.node(NodeSpec{"reshape", {scores}, {scores_4d}, std::monostate{}});
      auto biased_4d = builder.tensor(syn_t, {N_kv, N_q, H_q, B}, -1);
      builder.node(NodeSpec{add_guid, {scores_4d, bias_in}, {biased_4d}, std::monostate{}});
      scores = biased_4d;
    }

    const uint64_t total_rows = bh_q * N_q;
    auto scores_2d = builder.tensor(syn_t, {N_kv, total_rows}, -1);
    builder.node(NodeSpec{"reshape", {scores}, {scores_2d}, std::monostate{}});
    auto topk_vals = builder.tensor(syn_t, {K_sel, total_rows}, -1);
    auto topk_idx = builder.tensor(syn_type_int32, {K_sel, total_rows}, -1);
    synBeamParams bp(static_cast<unsigned>(K_sel), 0u, 0u);
    builder.node(NodeSpec{"topk", {scores_2d}, {topk_vals, topk_idx}, pack_node_params(bp)});
    builder.node(NodeSpec{"reshape", {topk_idx}, {out_idx}, std::monostate{}});
  });
}

}  // namespace

at::Tensor pooled_kv_topk_op(const at::Tensor& query, const at::Tensor& key,
                             const std::optional<at::Tensor>& prior_bias,
                             int64_t block_size, int64_t k_sel, double keep_ratio,
                             bool is_seq_first) {
  TORCH_CHECK(query.defined() && key.defined(),
              "GaudiRT pooled_kv_topk: query and key must be defined");
  TORCH_CHECK(query.device().is_privateuseone() && key.device() == query.device(),
              "GaudiRT pooled_kv_topk: query and key must be on the same gaudirt device");
  const auto dtype = query.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
              "GaudiRT pooled_kv_topk: only bfloat16 and float32 are supported, got ", dtype);
  TORCH_CHECK(key.scalar_type() == dtype,
              "GaudiRT pooled_kv_topk: query and key dtypes must match");
  TORCH_CHECK(block_size >= 64 && (block_size % 64) == 0,
              "GaudiRT pooled_kv_topk: block_size must be a positive multiple of 64, got ", block_size);

  const bool is_3d = (query.dim() == 3);
  TORCH_CHECK(is_3d || query.dim() == 4,
              "GaudiRT pooled_kv_topk: expected rank 3 or 4 tensors, got ", query.dim());
  TORCH_CHECK(key.dim() == query.dim(),
              "GaudiRT pooled_kv_topk: query and key must have the same rank");

  at::Tensor q4 = is_3d ? query.unsqueeze(0) : query;
  at::Tensor k4 = is_3d ? key.unsqueeze(0) : key;
  const int64_t B = q4.size(0);
  const int64_t seq_dim = is_seq_first ? 1 : 2;
  const int64_t head_dim_idx = is_seq_first ? 2 : 1;
  const int64_t H_q = q4.size(head_dim_idx);
  const int64_t L_q = q4.size(seq_dim);
  const int64_t D = q4.size(3);
  const int64_t H_kv = k4.size(head_dim_idx);
  const int64_t L_kv = k4.size(seq_dim);
  TORCH_CHECK(k4.size(0) == B && k4.size(3) == D && (H_q % H_kv) == 0,
              "GaudiRT pooled_kv_topk: incompatible Q/K shapes ", q4.sizes(), ", ", k4.sizes());

  const int64_t N_q = (L_q + block_size - 1) / block_size;
  const int64_t N_kv = (L_kv + block_size - 1) / block_size;
  int64_t resolved_k = k_sel;
  if (resolved_k <= 0) {
    TORCH_CHECK(keep_ratio > 0.0 && keep_ratio <= 1.0,
                "GaudiRT pooled_kv_topk: keep_ratio must be in (0, 1] when k_sel <= 0");
    resolved_k = static_cast<int64_t>(std::llround(static_cast<double>(N_kv) * keep_ratio));
  }
  resolved_k = std::clamp<int64_t>(resolved_k, 1, N_kv);

  const bool has_bias = prior_bias.has_value() && prior_bias->defined();
  std::vector<uint64_t> bias_dims;
  if (has_bias) {
    TORCH_CHECK(prior_bias->device() == query.device() && prior_bias->scalar_type() == dtype,
                "GaudiRT pooled_kv_topk: prior_bias must match query device and dtype");
    bias_dims = mask_syn_dims_4d(*prior_bias, B, H_q, N_q, N_kv);
  }

  auto ctx = current();
  TORCH_CHECK(query.device().index() == ctx->device_index,
              "GaudiRT pooled_kv_topk: tensor device index mismatch with current gaudirt device");
  at::Tensor q_c = ensure_contiguous_aligned(q4, *ctx);
  at::Tensor k_c = ensure_contiguous_aligned(k4, *ctx);
  if (address_of(q_c, *ctx) == address_of(k_c, *ctx)) {
    at::Tensor k_copy = at::empty(k_c.sizes(), k_c.options());
    copy(k_copy, k_c, true);
    k_c = std::move(k_copy);
  }

  at::Tensor out = at::empty({B, H_q, N_q, resolved_k}, q4.options().dtype(at::kInt));
  auto& recipe = pooled_kv_topk_recipe(
      *ctx, dtype, static_cast<uint64_t>(B), static_cast<uint64_t>(H_q),
      static_cast<uint64_t>(H_kv), static_cast<uint64_t>(L_q), static_cast<uint64_t>(L_kv),
      static_cast<uint64_t>(D), static_cast<uint64_t>(block_size),
      static_cast<uint64_t>(resolved_k), is_seq_first, has_bias, bias_dims);

  std::vector<uint64_t> addrs;
  addrs.reserve(has_bias ? 4 : 3);
  addrs.push_back(address_of(q_c, *ctx));
  addrs.push_back(address_of(k_c, *ctx));
  if (has_bias) {
    at::Tensor b_c = ensure_contiguous_aligned(*prior_bias, *ctx);
    addrs.push_back(address_of(b_c, *ctx));
    addrs.push_back(address_of(out, *ctx));
    launch_cold_recipe_addrs(*ctx, ctx->stream(), recipe, addrs, "pooled_kv_topk");
  } else {
    addrs.push_back(address_of(out, *ctx));
    launch_cold_recipe_addrs(*ctx, ctx->stream(), recipe, addrs, "pooled_kv_topk");
  }
  return out;
}

}  // namespace gaudirt::generic
