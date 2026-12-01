// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <synapse_api.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace gaudirt::generic {

at::Tensor pointwise(std::vector<at::Tensor> inputs, const std::vector<int64_t>& shape,
                     at::ScalarType output_type, const std::string& op,
                     const std::vector<synDataType>& types);
at::Tensor compare(const at::Tensor& a, const at::Tensor& b, const char* op);
at::Tensor compare_scalar(const at::Tensor& a, const at::Scalar& scalar, const char* op);
at::Tensor where(const at::Tensor& condition, const at::Tensor& a, const at::Tensor& b);
at::Tensor cumsum_op(const at::Tensor& self, int64_t dim,
                     std::optional<at::ScalarType> dtype);
at::Tensor& cumsum_out(const at::Tensor& self, int64_t dim,
                       std::optional<at::ScalarType> dtype, at::Tensor& out);

at::Tensor rms_norm(const at::Tensor& input, const at::Tensor& weight, double epsilon,
                   double weight_offset = 0.0);
std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm(
    const at::Tensor& input, const at::Tensor& residual, const at::Tensor& weight, double epsilon,
    double weight_offset = 0.0);
at::Tensor gelu_and_mul(const at::Tensor& input, std::string_view approximate = "none");
std::tuple<at::Tensor, at::Tensor> rotary_embedding_positions(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& cos_sin_cache,
    const at::Tensor& positions, int64_t head_size, int64_t rotary_dim, bool is_neox_style);
at::Tensor& softcap_(at::Tensor& logits, double cap);

at::Tensor adaln_modulate_op(const at::Tensor& x, const at::Tensor& mod_table,
                             const at::Tensor& adaln_idx, const std::optional<at::Tensor>& gamma,
                             double epsilon, int64_t shift_chunk, int64_t scale_chunk);
at::Tensor gated_residual_add_op(const at::Tensor& residual, const at::Tensor& sub,
                                 const at::Tensor& mod_table, const at::Tensor& adaln_idx,
                                 int64_t gate_chunk);

at::Tensor transpose_3d_kn_op(const at::Tensor& input);
at::Tensor mxfp4_col_exp_op(const at::Tensor& scales_kn);
at::Tensor dequant_fp8_g32_to_bf16_op(const at::Tensor& weight_fp8, const at::Tensor& scales_e8m0);

at::Tensor apply_rope_op(const at::Tensor& x, const at::Tensor& sin, const at::Tensor& cos,
                         int64_t mode);

}  // namespace gaudirt::generic
