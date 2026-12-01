// SPDX-License-Identifier: Apache-2.0
#include "fx_node.hpp"

#include <bit>
#include <type_traits>

namespace gaudirt::generic {

void FxNode::append_normalized(std::ostream& output) const {
  output << "n" << static_cast<int>(op);
  for (auto input : inputs) output << ":i" << input;
  std::visit([&](const auto& value) {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<T, FxLinear>) output << ":t" << value.transpose_weight;
    else if constexpr (std::is_same_v<T, FxSlice>)
      output << ":s" << value.start << ":" << value.width << ":" << value.total;
    else if constexpr (std::is_same_v<T, FxRmsNorm>)
      output << ":e" << std::bit_cast<uint32_t>(value.epsilon)
             << ":" << std::bit_cast<uint32_t>(value.weight_offset);
    else if constexpr (std::is_same_v<T, FxRotary>)
      output << ":r" << value.head_dim << ":" << value.rotary_dim << ":" << value.neox;
    else if constexpr (std::is_same_v<T, FxCast>) output << ":c" << value.to_float;
    else if constexpr (std::is_same_v<T, FxCastDtype>) output << ":cd" << value.scalar_type;
    else if constexpr (std::is_same_v<T, FxShape>) {
      output << ":v";
      for (auto dimension : value.dimensions) output << ":" << dimension;
    } else if constexpr (std::is_same_v<T, FxTranspose>) output << ":p" << value.dim0 << ":" << value.dim1;
    else if constexpr (std::is_same_v<T, FxScalar>)
      output << ":s" << std::bit_cast<uint32_t>(value.value) << ":" << value.reversed;
    else if constexpr (std::is_same_v<T, FxShardEmbedding>)
      output << ":se" << value.org_start << ":" << value.org_end << ":"
             << value.added_start << ":" << value.added_end << ":" << value.added_offset;
    else if constexpr (std::is_same_v<T, FxUnary>)
      output << ":u" << value.op_code << ":" << std::bit_cast<uint32_t>(value.alpha) << ":"
             << std::bit_cast<uint32_t>(value.beta);
    else if constexpr (std::is_same_v<T, FxGeluMul>) output << ":gm" << value.approximate;
    else if constexpr (std::is_same_v<T, FxAxis>) output << ":ax" << value.dim;
    else if constexpr (std::is_same_v<T, FxReduce>)
      output << ":rd" << value.dim << ":" << value.keepdim;
    else if constexpr (std::is_same_v<T, FxLayerNorm>)
      output << ":ln" << value.has_weight << ":" << value.has_bias << ":"
             << std::bit_cast<uint32_t>(value.epsilon);
    else if constexpr (std::is_same_v<T, FxSliceDim>)
      output << ":sd" << value.dim << ":" << value.start << ":" << value.length;
    else if constexpr (std::is_same_v<T, FxConstant>)
      output << ":k" << std::bit_cast<uint32_t>(value.float_value) << ":" << value.int_value << ":"
             << value.scalar_type << ":" << value.is_integral;
    else if constexpr (std::is_same_v<T, FxRmsNormGated>)
      output << ":rng" << std::bit_cast<uint32_t>(value.epsilon) << ":" << value.gate_mode
             << ":" << value.norm_before_gate;
    else if constexpr (std::is_same_v<T, FxMoeRouter>)
      output << ":mr" << value.top_k << ":" << value.scoring_mode << ":" << value.renormalize
             << ":" << value.has_bias << ":" << std::bit_cast<uint32_t>(value.routed_scale);
    else if constexpr (std::is_same_v<T, FxRankSum>)
      output << ":rs" << value.world_size;
    else if constexpr (std::is_same_v<T, FxFusedMoe>)
      output << ":fm" << value.quant_mode << ":" << value.activation_mode << ":"
             << value.ep_rank << ":" << value.ep_size << ":"
             << std::bit_cast<uint32_t>(value.clamp_limit);
    else if constexpr (std::is_same_v<T, FxGdnAttn>)
      output << ":ga" << value.has_bias << ":" << value.fuse_gating << ":"
             << value.num_k_heads << ":" << value.num_v_heads << ":"
             << value.head_k_dim << ":" << value.head_v_dim << ":"
             << value.apply_silu << ":" << value.pad_slot_id << ":"
             << value.is_decode << ":" << std::bit_cast<uint32_t>(value.q_scale)
             << ":" << value.is_kda << ":" << std::bit_cast<uint32_t>(value.gate_lower_bound);
    else if constexpr (std::is_same_v<T, FxAdalnModulate>)
      output << ":am" << std::bit_cast<uint32_t>(value.epsilon) << ":" << value.shift_chunk
             << ":" << value.scale_chunk << ":" << value.has_gamma;
    else if constexpr (std::is_same_v<T, FxGatedResidualAdd>)
      output << ":gr" << value.gate_chunk;
    else if constexpr (std::is_same_v<T, FxMhcPre>)
      output << ":mp" << std::bit_cast<uint32_t>(value.rms_eps) << ":"
             << std::bit_cast<uint32_t>(value.hc_pre_eps) << ":"
             << std::bit_cast<uint32_t>(value.hc_sinkhorn_eps) << ":"
             << std::bit_cast<uint32_t>(value.post_mult) << ":" << value.sinkhorn_iters;
    else if constexpr (std::is_same_v<T, FxSiluMul>)
      output << ":sm" << std::bit_cast<uint32_t>(value.clamp_limit);
    else if constexpr (std::is_same_v<T, FxSwigluOai>)
      output << ":so" << std::bit_cast<uint32_t>(value.alpha) << ":"
             << std::bit_cast<uint32_t>(value.limit) << ":"
             << std::bit_cast<uint32_t>(value.up_bias);
    else if constexpr (std::is_same_v<T, FxApplyRope>)
      output << ":ar" << value.mode;
    else if constexpr (std::is_same_v<T, FxEngramGate>)
      output << ":eg" << std::bit_cast<uint32_t>(value.epsilon) << ":"
             << std::bit_cast<uint32_t>(value.clamp_value);
    else if constexpr (std::is_same_v<T, FxRopeTail>)
      output << ":rt" << value.rope_dim << ":" << value.inverse;
    else if constexpr (std::is_same_v<T, FxDsv4KeySourceSelect>)
      output << ":dks" << value.has_compressor << ":" << value.pooled << ":"
             << value.ratio << ":" << value.top_k << ":" << value.sequences << ":"
             << value.slot_capacity << ":" << std::bit_cast<uint32_t>(value.rms_eps);
    else if constexpr (std::is_same_v<T, FxDsv4SparseAttn>)
      output << ":dsa" << value.has_comp << ":" << value.sequences << ":"
             << value.window_size << ":" << std::bit_cast<uint32_t>(value.softmax_scale);
  }, parameters);
  output << ";";
}

}  // namespace gaudirt::generic
