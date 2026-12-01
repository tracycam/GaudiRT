// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace gaudirt::generic {

at::Tensor convolution_overrideable_op(const at::Tensor& input,
                                       const at::Tensor& weight,
                                       const std::optional<at::Tensor>& bias,
                                       at::IntArrayRef stride,
                                       at::IntArrayRef padding,
                                       at::IntArrayRef dilation,
                                       bool transposed,
                                       at::IntArrayRef output_padding,
                                       int64_t groups);

at::Tensor upsample_nearest2d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                 std::optional<double> scales_h, std::optional<double> scales_w);
at::Tensor& upsample_nearest2d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                      std::optional<double> scales_h,
                                      std::optional<double> scales_w, at::Tensor& out);

at::Tensor upsample_nearest_exact2d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w);
at::Tensor& upsample_nearest_exact2d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                            std::optional<double> scales_h,
                                            std::optional<double> scales_w, at::Tensor& out);

at::Tensor upsample_bilinear2d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w);
at::Tensor& upsample_bilinear2d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                       bool align_corners, std::optional<double> scales_h,
                                       std::optional<double> scales_w, at::Tensor& out);

at::Tensor upsample_trilinear3d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                   bool align_corners, std::optional<double> scales_d,
                                   std::optional<double> scales_h,
                                   std::optional<double> scales_w);
at::Tensor& upsample_trilinear3d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                        bool align_corners, std::optional<double> scales_d,
                                        std::optional<double> scales_h,
                                        std::optional<double> scales_w, at::Tensor& out);

}  // namespace gaudirt::generic
