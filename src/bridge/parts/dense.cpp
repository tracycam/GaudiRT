// SPDX-License-Identifier: Apache-2.0
#include "dense.hpp"
#include "internal.hpp"
#include <stdexcept>

namespace gaudirt::generic {
static void validate_fold(const DenseLinearShape& shape) {
  if (!shape.tokens || !shape.input_width || shape.input_width % 128)
    throw std::invalid_argument("invalid dense linear shape");
  if (shape.fold != DenseFold::kExactBf16 && (shape.input_width % 256) != 0)
    throw std::invalid_argument("token-wide fold requires 256-aligned input_width");
}
void emit_act_fold(SynapseGraphBuilder& builder,const DenseLinearShape& shape,synTensor x,FoldedActivation& out) {
  validate_fold(shape);
  out.fold=shape.fold;out.input_width=shape.input_width;out.tokens=shape.tokens;
  if(shape.fold==DenseFold::kExactBf16){
    // The exact-operand activation: the reference's quantised values as BF16,
    // one internal tensor shared by every product of this activation.
    out.activation_bf16=part_internal(builder,syn_type_bf16,{shape.input_width,shape.tokens},shape.debug_activation_slot);
    builder.node({"gk_act_qdq_fp8_g32_bf16_v1",{x},{out.activation_bf16},{}});
  }else{
    // Token-wide fold for the routed experts; unchanged representation.
    out.codes=part_internal(builder,syn_type_fp8_143,{shape.input_width,shape.tokens},shape.debug_codes_slot);out.scales=part_internal(builder,syn_type_float,{64,shape.tokens},shape.debug_scales_slot);
    builder.node({"gk_act_quant_fp8_fold_v1",{x},{out.codes,out.scales},{}});
  }
}
void emit_dense_product(SynapseGraphBuilder& builder,const DenseLinearShape& shape,const FoldedActivation& x,
                        const PreparedDenseWeight& weight,synTensor y) {
  validate_fold(shape);
  if (!shape.output_width || shape.output_width % 128) throw std::invalid_argument("invalid dense product width");
  if (x.fold != DenseFold::kExactBf16 || !x.activation_bf16 || !weight.weight ||
      x.input_width != shape.input_width || x.tokens != shape.tokens)
    throw std::invalid_argument("dense product needs the exact BF16 activation and a BF16 weight");
  auto product=part_internal(builder,syn_type_float,{shape.output_width,shape.tokens},shape.debug_partial_slot);
  builder.node({"gemm",{x.activation_bf16,weight.weight},{product},synGEMMParams{false,true}});
  builder.node({"gk_cast_f32_to_bf16_v1",{product},{y},{}});
}
void emit_dense_linear(SynapseGraphBuilder& builder,const DenseLinearShape& shape,
                       synTensor x,const PreparedDenseWeight& weight,synTensor y) {
  FoldedActivation folded;emit_act_fold(builder,shape,x,folded);
  emit_dense_product(builder,shape,folded,weight,y);
}
}
