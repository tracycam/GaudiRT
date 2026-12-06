// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace gaudirt::generic {

at::Tensor act_qdq_fp8_g32_op(const at::Tensor& input);

at::Tensor rope_tail_op(
    const at::Tensor& input,
    const at::Tensor& rope_table,
    const at::Tensor& positions,
    int64_t rope_dim,
    bool inverse);

at::Tensor grouped_linear_op(const at::Tensor& input, const at::Tensor& weight);

}  // namespace gaudirt::generic
