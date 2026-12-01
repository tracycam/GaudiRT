// SPDX-License-Identifier: Apache-2.0
#include "conv_ops.hpp"

#include "bridge_internal.hpp"
#include "cold_recipe.hpp"
#include "fx_op_lowering.hpp"
#include "graph_builder.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <synapse_common_types.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace gaudirt::generic {
namespace {

template <typename T>
std::vector<unsigned char> pack_conv_params(const T& value) {
  std::vector<unsigned char> bytes(sizeof(T));
  std::memcpy(bytes.data(), &value, sizeof(T));
  return bytes;
}

synTensor emit_transpose_nd(SynapseGraphBuilder& builder, synTensor in, synDataType syn_t,
                            const std::vector<uint64_t>& out_dims,
                            const std::vector<uint8_t>& perm,
                            synTensor target_out = nullptr) {
  synTransposeParams tp{};
  tp.tensorDim = static_cast<unsigned>(perm.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    tp.permutation[i] = static_cast<TransposePermutationDim>(perm[i]);
  }
  auto out = target_out ? target_out : builder.tensor(syn_t, out_dims, -1);
  builder.node(NodeSpec{"transpose", {in}, {out}, tp});
  return out;
}

// 2D (and unsqueezed 1D) convolution / transposed convolution via Synapse spatial_convolution / dedx.
ColdRecipe& conv2d_recipe(Context& ctx, at::ScalarType dtype,
                          uint64_t N, uint64_t C_in, uint64_t H_in, uint64_t W_in,
                          uint64_t C_out, uint64_t H_out, uint64_t W_out,
                          uint64_t kH, uint64_t kW, uint64_t sH, uint64_t sW,
                          int64_t pH, int64_t pW, uint64_t dH, uint64_t dW,
                          uint64_t groups, bool has_bias, bool transposed) {
  std::string sig = "conv2d_v2:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(N) + ":" + std::to_string(C_in) + ":" +
                    std::to_string(H_in) + ":" + std::to_string(W_in) + ":" +
                    std::to_string(C_out) + ":" + std::to_string(H_out) + ":" +
                    std::to_string(W_out) + ":" + std::to_string(kH) + ":" +
                    std::to_string(kW) + ":" + std::to_string(sH) + ":" +
                    std::to_string(sW) + ":" + std::to_string(pH) + ":" +
                    std::to_string(pW) + ":" + std::to_string(dH) + ":" +
                    std::to_string(dW) + ":" + std::to_string(groups) + ":" +
                    std::to_string(has_bias ? 1 : 0) + ":" +
                    std::to_string(transposed ? 1 : 0);
  const size_t io_count = has_bias ? 4u : 3u;
  return get_or_compile_cold_recipe_sig(ctx, "cold_conv2d_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    int slot = 0;
    // PyTorch [N, C_in, H_in, W_in] -> Synapse {W_in, H_in, C_in, N}
    auto x_in = builder.tensor(syn_t, {W_in, H_in, C_in, N}, slot++);
    // PyTorch weight:
    //   forward:    [C_out, C_in/g, kH, kW] -> Synapse {kW, kH, C_in/g, C_out}
    //   transposed: [C_in, C_out/g, kH, kW] -> Synapse {kW, kH, C_out/g, C_in}
    const uint64_t w_dim2 = transposed ? (C_out / groups) : (C_in / groups);
    const uint64_t w_dim3 = transposed ? C_in : C_out;
    auto w_in = builder.tensor(syn_t, {kW, kH, w_dim2, w_dim3}, slot++);
    synTensor b_in = has_bias ? builder.tensor(syn_t, {C_out}, slot++) : nullptr;
    auto y_out = builder.tensor(syn_t, {W_out, H_out, C_out, N}, slot++);

    auto x_nhwc = emit_transpose_nd(builder, x_in, syn_t, {C_in, W_in, H_in, N}, {2, 0, 1, 3});
    auto w_ck = emit_transpose_nd(builder, w_in, syn_t, {w_dim3, w_dim2, kW, kH}, {3, 2, 0, 1});

    synConvolutionParams p(static_cast<unsigned>(kW), static_cast<unsigned>(kH),
                           static_cast<unsigned>(sW), static_cast<unsigned>(sH),
                           static_cast<int>(pW), static_cast<int>(pW),
                           static_cast<int>(pH), static_cast<int>(pH),
                           static_cast<unsigned>(dW), static_cast<unsigned>(dH));
    p.nGroups = static_cast<unsigned>(groups);

    auto y_nhwc = builder.tensor(syn_t, {C_out, W_out, H_out, N}, -1);
    // Synapse silently drops the 3rd (bias) input on 1x1 spatial_convolution (GEMM lowering),
    // and dedx does not accept bias at all. Always emit explicit in-graph add_fwd for bias.
    auto conv_out = has_bias ? builder.tensor(syn_t, {C_out, W_out, H_out, N}, -1) : y_nhwc;
    builder.node(NodeSpec{transposed ? "dedx" : "spatial_convolution",
                          {x_nhwc, w_ck},
                          {conv_out},
                          pack_conv_params(p)});
    if (has_bias) {
      auto b_4d = builder.tensor(syn_t, {C_out, 1ULL, 1ULL, 1ULL}, -1);
      builder.node(NodeSpec{"reshape", {b_in}, {b_4d}, std::monostate{}});
      builder.node(NodeSpec{(dtype == at::kBFloat16) ? "add_fwd_bf16" : "add_fwd_f32",
                            {conv_out, b_4d},
                            {y_nhwc},
                            std::monostate{}});
    }
    emit_transpose_nd(builder, y_nhwc, syn_t, {W_out, H_out, C_out, N}, {1, 2, 0, 3}, y_out);
  });
}

// 3D convolution via Synapse spatial_convolution3d.
ColdRecipe& conv3d_recipe(Context& ctx, at::ScalarType dtype,
                          uint64_t N, uint64_t C_in, uint64_t D_in, uint64_t H_in, uint64_t W_in,
                          uint64_t C_out, uint64_t D_out, uint64_t H_out, uint64_t W_out,
                          uint64_t kD, uint64_t kH, uint64_t kW,
                          uint64_t sD, uint64_t sH, uint64_t sW,
                          int64_t pD, int64_t pH, int64_t pW,
                          uint64_t dD, uint64_t dH, uint64_t dW,
                          uint64_t groups, bool has_bias) {
  std::string sig = "conv3d_v2:" + std::to_string(static_cast<int>(dtype)) + ":" +
                    std::to_string(N) + ":" + std::to_string(C_in) + ":" +
                    std::to_string(D_in) + ":" + std::to_string(H_in) + ":" +
                    std::to_string(W_in) + ":" + std::to_string(C_out) + ":" +
                    std::to_string(D_out) + ":" + std::to_string(H_out) + ":" +
                    std::to_string(W_out) + ":" + std::to_string(kD) + ":" +
                    std::to_string(kH) + ":" + std::to_string(kW) + ":" +
                    std::to_string(sD) + ":" + std::to_string(sH) + ":" +
                    std::to_string(sW) + ":" + std::to_string(pD) + ":" +
                    std::to_string(pH) + ":" + std::to_string(pW) + ":" +
                    std::to_string(dD) + ":" + std::to_string(dH) + ":" +
                    std::to_string(dW) + ":" + std::to_string(groups) + ":" +
                    std::to_string(has_bias ? 1 : 0);
  const size_t io_count = has_bias ? 4u : 3u;
  return get_or_compile_cold_recipe_sig(ctx, "cold_conv3d_", sig, io_count,
                                        [&](SynapseGraphBuilder& builder) {
    const synDataType syn_t = (dtype == at::kBFloat16) ? syn_type_bf16 : syn_type_float;
    int slot = 0;
    // PyTorch [N, C_in, D_in, H_in, W_in] -> Synapse {W_in, H_in, D_in, C_in, N}
    auto x_in = builder.tensor(syn_t, {W_in, H_in, D_in, C_in, N}, slot++);
    // PyTorch [C_out, C_in/g, kD, kH, kW] -> Synapse {kW, kH, kD, C_in/g, C_out}
    auto w_in = builder.tensor(syn_t, {kW, kH, kD, C_in / groups, C_out}, slot++);
    synTensor b_in = has_bias ? builder.tensor(syn_t, {C_out}, slot++) : nullptr;
    auto y_out = builder.tensor(syn_t, {W_out, H_out, D_out, C_out, N}, slot++);

    auto x_ndhwc =
        emit_transpose_nd(builder, x_in, syn_t, {C_in, W_in, H_in, D_in, N}, {3, 0, 1, 2, 4});
    auto w_ck = emit_transpose_nd(builder, w_in, syn_t, {C_out, C_in / groups, kW, kH, kD},
                                  {4, 3, 0, 1, 2});

    synConvolution3DParams p(static_cast<unsigned>(kW), static_cast<unsigned>(kH),
                             static_cast<unsigned>(kD), static_cast<unsigned>(sW),
                             static_cast<unsigned>(sH), static_cast<unsigned>(sD),
                             static_cast<int>(pW), static_cast<int>(pW),
                             static_cast<int>(pH), static_cast<int>(pH),
                             static_cast<int>(pD), static_cast<int>(pD),
                             static_cast<unsigned>(dW), static_cast<unsigned>(dH),
                             static_cast<unsigned>(dD));
    p.nGroups = static_cast<unsigned>(groups);

    auto y_ndhwc = builder.tensor(syn_t, {C_out, W_out, H_out, D_out, N}, -1);
    auto conv_out = has_bias ? builder.tensor(syn_t, {C_out, W_out, H_out, D_out, N}, -1) : y_ndhwc;
    builder.node(NodeSpec{"spatial_convolution3d", {x_ndhwc, w_ck}, {conv_out}, pack_conv_params(p)});
    if (has_bias) {
      auto b_5d = builder.tensor(syn_t, {C_out, 1ULL, 1ULL, 1ULL, 1ULL}, -1);
      builder.node(NodeSpec{"reshape", {b_in}, {b_5d}, std::monostate{}});
      builder.node(NodeSpec{(dtype == at::kBFloat16) ? "add_fwd_bf16" : "add_fwd_f32",
                            {conv_out, b_5d},
                            {y_ndhwc},
                            std::monostate{}});
    }
    emit_transpose_nd(builder, y_ndhwc, syn_t, {W_out, H_out, D_out, C_out, N}, {1, 2, 3, 0, 4},
                      y_out);
  });
}

}  // namespace

at::Tensor convolution_overrideable_op(const at::Tensor& input,
                                       const at::Tensor& weight,
                                       const std::optional<at::Tensor>& bias,
                                       at::IntArrayRef stride,
                                       at::IntArrayRef padding,
                                       at::IntArrayRef dilation,
                                       bool transposed,
                                       at::IntArrayRef output_padding,
                                       int64_t groups) {
  TORCH_CHECK(input.device().is_privateuseone() && weight.device() == input.device(),
              "GaudiRT convolution: input and weight must be on the same gaudirt device");
  const auto dtype = input.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
              "GaudiRT convolution: only bfloat16 and float32 are supported, got ", dtype);
  TORCH_CHECK(weight.scalar_type() == dtype,
              "GaudiRT convolution: input and weight dtypes must match");
  const bool has_bias = bias.has_value() && bias->defined();
  if (has_bias) {
    TORCH_CHECK(bias->device() == input.device() && bias->scalar_type() == dtype && bias->dim() == 1,
                "GaudiRT convolution: bias must be 1D on the same device with matching dtype");
  }
  const int64_t rank = input.dim();
  TORCH_CHECK(rank == 3 || rank == 4 || rank == 5,
              "GaudiRT convolution: only 1D/2D/3D (rank 3/4/5) supported, got rank ", rank);
  TORCH_CHECK(weight.dim() == rank, "GaudiRT convolution: weight rank must match input rank");
  TORCH_CHECK(groups >= 1, "GaudiRT convolution: groups must be >= 1");

  auto ctx = current();
  TORCH_CHECK(input.device().index() == ctx->device_index,
              "GaudiRT convolution: tensor device index mismatch with current gaudirt device");
  synStreamHandle stream = ctx->stream();

  if (rank == 3 || rank == 4) {
    const bool is_1d = (rank == 3);
    at::Tensor x4 = is_1d ? input.unsqueeze(2) : input;
    at::Tensor w4 = is_1d ? weight.unsqueeze(2) : weight;
    const int64_t N = x4.size(0);
    const int64_t C_in = x4.size(1);
    const int64_t H_in = x4.size(2);
    const int64_t W_in = x4.size(3);
    const int64_t kH = w4.size(2);
    const int64_t kW = w4.size(3);
    const int64_t sH = is_1d ? 1 : stride[0];
    const int64_t sW = is_1d ? stride[0] : stride[1];
    const int64_t pH = is_1d ? 0 : padding[0];
    const int64_t pW = is_1d ? padding[0] : padding[1];
    const int64_t dH = is_1d ? 1 : dilation[0];
    const int64_t dW = is_1d ? dilation[0] : dilation[1];
    const int64_t opH = (transposed && !is_1d && output_padding.size() >= 2) ? output_padding[0] : 0;
    const int64_t opW = (transposed && !output_padding.empty())
                            ? (is_1d ? output_padding[0] : output_padding[1])
                            : 0;
    const int64_t C_out = transposed ? (w4.size(1) * groups) : w4.size(0);
    if (has_bias) {
      TORCH_CHECK(bias->size(0) == C_out, "GaudiRT convolution: bias size mismatch");
    }
    const int64_t H_out = transposed
                              ? ((H_in - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1)
                              : ((H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1);
    const int64_t W_out = transposed
                              ? ((W_in - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1)
                              : ((W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1);
    TORCH_CHECK(H_out > 0 && W_out > 0, "GaudiRT convolution: non-positive output spatial dims");

    auto x_c = ensure_contiguous_aligned(x4, *ctx);
    auto w_c = ensure_contiguous_aligned(w4, *ctx);
    std::optional<at::Tensor> b_c;
    if (has_bias) b_c = ensure_contiguous_aligned(*bias, *ctx);
    auto y4 = at::empty({N, C_out, H_out, W_out}, x4.options());

    ColdRecipe* recipe = nullptr;
    {
      std::lock_guard lock(ctx->cold_mutex);
      recipe = &conv2d_recipe(*ctx, dtype, static_cast<uint64_t>(N), static_cast<uint64_t>(C_in),
                              static_cast<uint64_t>(H_in), static_cast<uint64_t>(W_in),
                              static_cast<uint64_t>(C_out), static_cast<uint64_t>(H_out),
                              static_cast<uint64_t>(W_out), static_cast<uint64_t>(kH),
                              static_cast<uint64_t>(kW), static_cast<uint64_t>(sH),
                              static_cast<uint64_t>(sW), pH, pW, static_cast<uint64_t>(dH),
                              static_cast<uint64_t>(dW), static_cast<uint64_t>(groups),
                              has_bias, transposed);
    }
    std::vector<uint64_t> addrs{address_of(x_c, *ctx), address_of(w_c, *ctx)};
    if (has_bias) addrs.push_back(address_of(*b_c, *ctx));
    addrs.push_back(address_of(y4, *ctx));
    launch_cold_recipe_addrs(*ctx, stream, *recipe, addrs, "conv2d");
    return is_1d ? y4.squeeze(2) : y4;
  }

  // 3D convolution (rank == 5)
  TORCH_CHECK(!transposed, "GaudiRT convolution: transposed 3D convolution is not supported");
  const int64_t N = input.size(0);
  const int64_t C_in = input.size(1);
  const int64_t D_in = input.size(2);
  const int64_t H_in = input.size(3);
  const int64_t W_in = input.size(4);
  const int64_t C_out = weight.size(0);
  const int64_t kD = weight.size(2);
  const int64_t kH = weight.size(3);
  const int64_t kW = weight.size(4);
  const int64_t sD = stride[0], sH = stride[1], sW = stride[2];
  const int64_t pD = padding[0], pH = padding[1], pW = padding[2];
  const int64_t dD = dilation[0], dH = dilation[1], dW = dilation[2];
  if (has_bias) {
    TORCH_CHECK(bias->size(0) == C_out, "GaudiRT conv3d: bias size mismatch");
  }
  const int64_t D_out = (D_in + 2 * pD - dD * (kD - 1) - 1) / sD + 1;
  const int64_t H_out = (H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
  const int64_t W_out = (W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
  TORCH_CHECK(D_out > 0 && H_out > 0 && W_out > 0,
              "GaudiRT conv3d: non-positive output spatial dims");

  auto x_c = ensure_contiguous_aligned(input, *ctx);
  auto w_c = ensure_contiguous_aligned(weight, *ctx);
  std::optional<at::Tensor> b_c;
  if (has_bias) b_c = ensure_contiguous_aligned(*bias, *ctx);
  auto y5 = at::empty({N, C_out, D_out, H_out, W_out}, input.options());

  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx->cold_mutex);
    recipe = &conv3d_recipe(*ctx, dtype, static_cast<uint64_t>(N), static_cast<uint64_t>(C_in),
                            static_cast<uint64_t>(D_in), static_cast<uint64_t>(H_in),
                            static_cast<uint64_t>(W_in), static_cast<uint64_t>(C_out),
                            static_cast<uint64_t>(D_out), static_cast<uint64_t>(H_out),
                            static_cast<uint64_t>(W_out), static_cast<uint64_t>(kD),
                            static_cast<uint64_t>(kH), static_cast<uint64_t>(kW),
                            static_cast<uint64_t>(sD), static_cast<uint64_t>(sH),
                            static_cast<uint64_t>(sW), pD, pH, pW,
                            static_cast<uint64_t>(dD), static_cast<uint64_t>(dH),
                            static_cast<uint64_t>(dW), static_cast<uint64_t>(groups), has_bias);
  }
  std::vector<uint64_t> addrs{address_of(x_c, *ctx), address_of(w_c, *ctx)};
  if (has_bias) addrs.push_back(address_of(*b_c, *ctx));
  addrs.push_back(address_of(y5, *ctx));
  launch_cold_recipe_addrs(*ctx, stream, *recipe, addrs, "conv3d");
  return y5;
}

namespace {

double compute_area_scale(int64_t in_size, int64_t out_size, std::optional<double> scale) {
  if (scale.has_value() && *scale > 0.0) {
    return 1.0 / *scale;
  }
  return static_cast<double>(in_size) / static_cast<double>(out_size);
}

double compute_linear_scale(int64_t in_size, int64_t out_size, bool align_corners,
                            std::optional<double> scale) {
  if (align_corners) {
    return (out_size > 1) ? static_cast<double>(in_size - 1) / static_cast<double>(out_size - 1)
                          : 0.0;
  }
  return compute_area_scale(in_size, out_size, scale);
}

at::Tensor nearest_axis_indices(int64_t in_size, int64_t out_size, std::optional<double> scale,
                                bool exact, c10::Device device) {
  at::Tensor idx_cpu = at::empty({out_size}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  int64_t* dst = idx_cpu.data_ptr<int64_t>();
  const double sc = compute_area_scale(in_size, out_size, scale);
  for (int64_t i = 0; i < out_size; ++i) {
    const double src_f = exact ? (static_cast<double>(i) + 0.5) * sc : static_cast<double>(i) * sc;
    int64_t src_i = static_cast<int64_t>(std::floor(src_f));
    if (src_i < 0) src_i = 0;
    if (src_i >= in_size) src_i = in_size - 1;
    dst[i] = src_i;
  }
  return idx_cpu.to(device);
}

at::Tensor upsample_nearest2d_impl(const at::Tensor& self, at::IntArrayRef output_size,
                                   std::optional<double> scales_h, std::optional<double> scales_w,
                                   bool exact) {
  TORCH_CHECK(self.device().is_privateuseone(),
              "GaudiRT upsample_nearest2d: input must be on gaudirt device");
  TORCH_CHECK(self.dim() == 4 && output_size.size() == 2,
              "GaudiRT upsample_nearest2d: expected 4D input and 2D output_size");
  const int64_t H_in = self.size(2), W_in = self.size(3);
  const int64_t H_out = output_size[0], W_out = output_size[1];
  TORCH_CHECK(H_out > 0 && W_out > 0, "GaudiRT upsample_nearest2d: output_size must be positive");
  if (H_in == H_out && W_in == W_out) {
    return self.clone();
  }
  // Fast single-pass 5D broadcast for exact integer scale factors (e.g. 2x/4x VAE upsampling):
  // eliminates the 2-pass index_select intermediate HBM materialization and halves HBM traffic.
  const bool int_scales =
      (H_out % H_in == 0) && (W_out % W_in == 0) &&
      (!scales_h.has_value() || std::abs(*scales_h - static_cast<double>(H_out / H_in)) < 1e-6) &&
      (!scales_w.has_value() || std::abs(*scales_w - static_cast<double>(W_out / W_in)) < 1e-6) &&
      (self.scalar_type() == at::kBFloat16 || self.scalar_type() == at::kFloat ||
       self.scalar_type() == at::kHalf);
  if (int_scales) {
    const int64_t N = self.size(0), C = self.size(1);
    const int64_t sH = H_out / H_in, sW = W_out / W_in;
    const uint64_t nc = static_cast<uint64_t>(N * C);
    if (nc <= UINT32_MAX && static_cast<uint64_t>(H_out) <= UINT32_MAX &&
        static_cast<uint64_t>(W_out) <= UINT32_MAX) {
      auto ctx = current();
      auto stream = ctx->stream();
      auto x_c = ensure_contiguous_aligned(self, *ctx);
      auto out = at::empty({N, C, H_out, W_out}, self.options());
      const auto dt = self.scalar_type();
      const synDataType syn_dt =
          (dt == at::kBFloat16) ? syn_type_bf16 : ((dt == at::kHalf) ? syn_type_fp16 : syn_type_float);
      const std::vector<uint64_t> in_syn{1ULL, static_cast<uint64_t>(W_in), 1ULL,
                                         static_cast<uint64_t>(H_in), nc};
      const std::vector<uint64_t> out_syn{static_cast<uint64_t>(sW), static_cast<uint64_t>(W_in),
                                          static_cast<uint64_t>(sH), static_cast<uint64_t>(H_in), nc};
      std::ostringstream sig;
      sig << "upsample_n2d_bcast_v1:" << static_cast<int>(dt) << ":" << nc << ":"
          << H_in << ":" << sH << ":" << W_in << ":" << sW;
      ColdRecipe* recipe = nullptr;
      {
        std::lock_guard lock(ctx->cold_mutex);
        recipe = &get_or_compile_cold_recipe_sig(
            *ctx, "cold_up2d_bc_", sig.str(), 2, [&](SynapseGraphBuilder& b) {
              auto in_t = b.tensor(syn_dt, in_syn, 0);
              auto out_t = b.tensor(syn_dt, out_syn, 1);
              b.node(NodeSpec{"broadcast", {in_t}, {out_t}, {}});
            });
      }
      launch_cold_recipe_addrs(*ctx, stream, *recipe,
                               {address_of(x_c, *ctx), address_of(out, *ctx)},
                               "upsample_nearest2d_bcast");
      return out;
    }
  }
  at::Tensor x = self;
  if (H_in != H_out) {
    at::Tensor idx_h = nearest_axis_indices(H_in, H_out, scales_h, exact, self.device());
    x = at::index_select(x, 2, idx_h);
  }
  if (W_in != W_out) {
    at::Tensor idx_w = nearest_axis_indices(W_in, W_out, scales_w, exact, self.device());
    x = at::index_select(x, 3, idx_w);
  }
  return x.contiguous();
}

at::Tensor linear_interp_axis(const at::Tensor& x, int64_t dim, int64_t out_size,
                              bool align_corners, std::optional<double> scale) {
  const int64_t in_size = x.size(dim);
  if (in_size == out_size) {
    return x;
  }
  at::Tensor lo_cpu = at::empty({out_size}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  at::Tensor hi_cpu = at::empty({out_size}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  at::Tensor w_cpu = at::empty({out_size}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  int64_t* lo_p = lo_cpu.data_ptr<int64_t>();
  int64_t* hi_p = hi_cpu.data_ptr<int64_t>();
  float* w_p = w_cpu.data_ptr<float>();
  const double sc = compute_linear_scale(in_size, out_size, align_corners, scale);
  for (int64_t i = 0; i < out_size; ++i) {
    double real_idx = align_corners
                          ? sc * static_cast<double>(i)
                          : (sc * (static_cast<double>(i) + 0.5) - 0.5);
    if (real_idx < 0.0) real_idx = 0.0;
    int64_t lo = static_cast<int64_t>(std::floor(real_idx));
    int64_t hi = (lo + 1 < in_size) ? (lo + 1) : lo;
    double frac = real_idx - static_cast<double>(lo);
    if (lo >= in_size - 1) {
      lo = in_size - 1;
      hi = in_size - 1;
      frac = 0.0;
    }
    lo_p[i] = lo;
    hi_p[i] = hi;
    w_p[i] = static_cast<float>(frac);
  }
  const auto dev = x.device();
  std::vector<int64_t> w_shape(x.dim(), 1);
  w_shape[dim] = out_size;
  at::Tensor lo_d = lo_cpu.to(dev);
  at::Tensor hi_d = hi_cpu.to(dev);
  at::Tensor w_d = w_cpu.to(dev).view(w_shape);
  at::Tensor a = at::index_select(x, dim, lo_d);
  at::Tensor b = at::index_select(x, dim, hi_d);
  return at::add(a, at::mul(at::sub(b, a), w_d));
}

}  // namespace

at::Tensor upsample_nearest2d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                 std::optional<double> scales_h, std::optional<double> scales_w) {
  return upsample_nearest2d_impl(self, output_size, scales_h, scales_w, false);
}

at::Tensor& upsample_nearest2d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                      std::optional<double> scales_h,
                                      std::optional<double> scales_w, at::Tensor& out) {
  at::Tensor res = upsample_nearest2d_impl(self, output_size, scales_h, scales_w, false);
  out.resize_(res.sizes());
  out.copy_(res);
  return out;
}

at::Tensor upsample_nearest_exact2d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
  return upsample_nearest2d_impl(self, output_size, scales_h, scales_w, true);
}

at::Tensor& upsample_nearest_exact2d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                            std::optional<double> scales_h,
                                            std::optional<double> scales_w, at::Tensor& out) {
  at::Tensor res = upsample_nearest2d_impl(self, output_size, scales_h, scales_w, true);
  out.resize_(res.sizes());
  out.copy_(res);
  return out;
}

at::Tensor upsample_bilinear2d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w) {
  TORCH_CHECK(self.device().is_privateuseone() && self.dim() == 4 && output_size.size() == 2,
              "GaudiRT upsample_bilinear2d: expected 4D gaudirt input and 2D output_size");
  const auto orig_dtype = self.scalar_type();
  at::Tensor x = (orig_dtype == at::kFloat) ? self : self.to(at::kFloat);
  x = linear_interp_axis(x, 2, output_size[0], align_corners, scales_h);
  x = linear_interp_axis(x, 3, output_size[1], align_corners, scales_w);
  return (orig_dtype == at::kFloat) ? x.contiguous() : x.to(orig_dtype).contiguous();
}

at::Tensor& upsample_bilinear2d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                       bool align_corners, std::optional<double> scales_h,
                                       std::optional<double> scales_w, at::Tensor& out) {
  at::Tensor res = upsample_bilinear2d_op(self, output_size, align_corners, scales_h, scales_w);
  out.resize_(res.sizes());
  out.copy_(res);
  return out;
}

at::Tensor upsample_trilinear3d_op(const at::Tensor& self, at::IntArrayRef output_size,
                                   bool align_corners, std::optional<double> scales_d,
                                   std::optional<double> scales_h,
                                   std::optional<double> scales_w) {
  TORCH_CHECK(self.device().is_privateuseone() && self.dim() == 5 && output_size.size() == 3,
              "GaudiRT upsample_trilinear3d: expected 5D gaudirt input and 3D output_size");
  const auto orig_dtype = self.scalar_type();
  at::Tensor x = (orig_dtype == at::kFloat) ? self : self.to(at::kFloat);
  x = linear_interp_axis(x, 2, output_size[0], align_corners, scales_d);
  x = linear_interp_axis(x, 3, output_size[1], align_corners, scales_h);
  x = linear_interp_axis(x, 4, output_size[2], align_corners, scales_w);
  return (orig_dtype == at::kFloat) ? x.contiguous() : x.to(orig_dtype).contiguous();
}

at::Tensor& upsample_trilinear3d_out_op(const at::Tensor& self, at::IntArrayRef output_size,
                                        bool align_corners, std::optional<double> scales_d,
                                        std::optional<double> scales_h,
                                        std::optional<double> scales_w, at::Tensor& out) {
  at::Tensor res =
      upsample_trilinear3d_op(self, output_size, align_corners, scales_d, scales_h, scales_w);
  out.resize_(res.sizes());
  out.copy_(res);
  return out;
}

}  // namespace gaudirt::generic
