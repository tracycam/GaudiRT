// SPDX-License-Identifier: Apache-2.0
#include "fx_op_lowering.hpp"

#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "parts/compressor.hpp"
#include "parts/experts.hpp"
#include "parts/index_select.hpp"
#include "parts/key_source.hpp"
#include "parts/sparse_attention.hpp"
#include "parts/window_keys.hpp"

#include <c10/util/Exception.h>
#include <perf_lib_layer_params.h>
#include <synapse_api.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace gaudirt::generic {
namespace {

synTensor make_tensor_2d(SynapseGraphBuilder& builder, synDataType type, uint64_t fcd,
                         uint64_t rows, int slot = -1) {
  return builder.tensor(type, {fcd, rows}, slot);
}

void add_single_out_node(SynapseGraphBuilder& builder, std::vector<synTensor> inputs,
                         synTensor output, NodeParameters params, std::string guid) {
  builder.node(NodeSpec{std::move(guid), std::move(inputs), {output}, std::move(params)});
}

synDataType syn_dtype_for(at::ScalarType dtype) {
  if (dtype == at::kFloat8_e4m3fn) return syn_type_fp8_143;
  return cast_type(dtype).syn;
}

uint64_t syn_axis_from_pt(size_t rank, int64_t pt_dim) {
  const int64_t resolved = pt_dim < 0 ? pt_dim + static_cast<int64_t>(rank) : pt_dim;
  TORCH_CHECK(resolved >= 0 && resolved < static_cast<int64_t>(rank), "GaudiRT: axis out of bounds");
  return static_cast<uint64_t>(rank - 1 - static_cast<size_t>(resolved));
}

}  // namespace

synTensor emit_constant(SynapseGraphBuilder& builder, at::ScalarType dtype,
                        const std::vector<uint64_t>& syn_dims,
                        float float_value, int64_t int_value, bool is_integral,
                        synTensor target_out) {
  auto out = target_out ? target_out : builder.tensor(syn_dtype_for(dtype), syn_dims, -1);
  if (dtype == at::kFloat) {
    ns_ConstantKernel::ParamsV3 p{};
    p.constant.f = is_integral ? static_cast<float>(int_value) : float_value;
    add_single_out_node(builder, {}, out, p, "constant_f32");
    return out;
  }
  if (dtype == at::kBFloat16) {
    auto f32 = builder.tensor(syn_type_float, syn_dims, -1);
    ns_ConstantKernel::ParamsV3 p{};
    p.constant.f = is_integral ? static_cast<float>(int_value) : float_value;
    add_single_out_node(builder, {}, f32, p, "constant_f32");
    return emit_cast(builder, f32, syn_dims, at::kFloat, at::kBFloat16, out);
  }
  if (dtype == at::kInt) {
    ns_ConstantKernel::ParamsV3 p{};
    p.constant.i = is_integral ? static_cast<int32_t>(int_value) : static_cast<int32_t>(float_value);
    add_single_out_node(builder, {}, out, p, "constant_i32");
    return out;
  }
  if (dtype == at::kLong) {
    auto i32 = builder.tensor(syn_type_int32, syn_dims, -1);
    ns_ConstantKernel::ParamsV3 p{};
    p.constant.i = is_integral ? static_cast<int32_t>(int_value) : static_cast<int32_t>(float_value);
    add_single_out_node(builder, {}, i32, p, "constant_i32");
    ns_CastKernel::ParamsV3 cast{};
    cast.round_mode = CAST_ROUND_HALF_NE;
    add_single_out_node(builder, {i32}, out, cast, "cast_i32_to_i64");
    return out;
  }
  TORCH_CHECK(dtype == at::kBool, "GaudiRT: unsupported constant dtype");
  const bool flag = is_integral ? (int_value != 0) : (float_value != 0.f);
  auto lhs = builder.tensor(syn_type_int32, syn_dims, -1);
  auto rhs = builder.tensor(syn_type_int32, syn_dims, -1);
  ns_ConstantKernel::ParamsV3 pl{}, pr{};
  pl.constant.i = flag ? 1 : 0;
  pr.constant.i = 1;
  add_single_out_node(builder, {}, lhs, pl, "constant_i32");
  add_single_out_node(builder, {}, rhs, pr, "constant_i32");
  add_single_out_node(builder, {lhs, rhs}, out, std::monostate{}, "equal_fwd_i32");
  return out;
}

synTensor emit_cast(SynapseGraphBuilder& builder, synTensor input,
                    const std::vector<uint64_t>& syn_dims,
                    at::ScalarType from, at::ScalarType to,
                    synTensor target_out) {
  if (from == to) {
    if (!target_out) return input;
    auto zero = emit_constant(builder, from, syn_dims, 0.f, 0, from == at::kInt || from == at::kLong, nullptr);
    if (from == at::kBool) {
      add_single_out_node(builder, {input, zero}, target_out, std::monostate{}, "or_fwd_u8");
    } else {
      add_single_out_node(builder, {input, zero}, target_out, std::monostate{},
                          "add_fwd_" + std::string(cast_type(from).name));
    }
    return target_out;
  }
  auto out = target_out ? target_out : builder.tensor(syn_dtype_for(to), syn_dims, -1);
  ns_CastKernel::ParamsV3 cast{};
  cast.round_mode = CAST_ROUND_HALF_NE;

  if (to == at::kBool) {
    auto zero = emit_constant(builder, from, syn_dims, 0.f, 0, from == at::kInt || from == at::kLong, nullptr);
    auto eq_u8 = builder.tensor(syn_type_uint8, syn_dims, -1);
    add_single_out_node(builder, {input, zero}, eq_u8, std::monostate{},
                        "equal_fwd_" + std::string(cast_type(from).name));
    add_single_out_node(builder, {eq_u8}, out, std::monostate{}, "not_fwd_u8");
    return out;
  }
  if (from == at::kBool) {
    if (to == at::kFloat) {
      add_single_out_node(builder, {input}, out, cast, "cast_u8_to_f32");
      return out;
    }
    if (to == at::kInt) {
      auto one = emit_constant(builder, at::kInt, syn_dims, 0.f, 1, true);
      auto zero = emit_constant(builder, at::kInt, syn_dims, 0.f, 0, true);
      add_single_out_node(builder, {input, one, zero}, out, std::monostate{}, "where_fwd_i32");
      return out;
    }
    auto f32 = builder.tensor(syn_type_float, syn_dims, -1);
    add_single_out_node(builder, {input}, f32, cast, "cast_u8_to_f32");
    return emit_cast(builder, f32, syn_dims, at::kFloat, to, out);
  }
  if (from == at::kBFloat16 && to == at::kFloat) {
    add_single_out_node(builder, {input}, out, cast, "cast_bf16_to_f32");
    return out;
  }
  if (from == at::kFloat && to == at::kBFloat16) {
    if (syn_dims.size() == 2 && syn_dims[1] <= kMaxBucketRows) {
      add_single_out_node(builder, {input}, out, std::monostate{}, "gk_cast_f32_to_bf16_v1");
    } else {
      add_single_out_node(builder, {input}, out, cast, "cast_f32_to_bf16");
    }
    return out;
  }
  if ((from == at::kInt && to == at::kLong) || (from == at::kLong && to == at::kInt) ||
      (from == at::kInt && to == at::kFloat) || (from == at::kFloat && to == at::kInt)) {
    add_single_out_node(builder, {input}, out, cast,
                        "cast_" + std::string(cast_type(from).name) + "_to_" + cast_type(to).name);
    return out;
  }
  if (from == at::kBFloat16) {
    auto f32 = emit_cast(builder, input, syn_dims, at::kBFloat16, at::kFloat);
    return emit_cast(builder, f32, syn_dims, at::kFloat, to, out);
  }
  if (to == at::kBFloat16) {
    auto f32 = emit_cast(builder, input, syn_dims, from, at::kFloat);
    return emit_cast(builder, f32, syn_dims, at::kFloat, at::kBFloat16, out);
  }
  // Int64 <-> Float32 via Int32
  auto i32 = emit_cast(builder, input, syn_dims, from, at::kInt);
  return emit_cast(builder, i32, syn_dims, at::kInt, to, out);
}

synTensor emit_broadcast_to(SynapseGraphBuilder& builder, synTensor input, synDataType dtype,
                            const std::vector<uint64_t>& src_syn_dims,
                            const std::vector<uint64_t>& dst_syn_dims,
                            synTensor target_out) {
  if (src_syn_dims == dst_syn_dims) {
    if (!target_out) return input;
    add_single_out_node(builder, {input}, target_out, std::monostate{}, "reshape");
    return target_out;
  }
  auto current = input;
  auto cur_dims = src_syn_dims;
  if (cur_dims.size() < dst_syn_dims.size()) {
    while (cur_dims.size() < dst_syn_dims.size()) cur_dims.push_back(1);
    const bool done = (cur_dims == dst_syn_dims);
    auto reshaped = (done && target_out) ? target_out : builder.tensor(dtype, cur_dims, -1);
    add_single_out_node(builder, {current}, reshaped, std::monostate{}, "reshape");
    if (done) return reshaped;
    current = reshaped;
  }
  TORCH_CHECK(cur_dims.size() == dst_syn_dims.size(), "GaudiRT: invalid broadcast rank");
  if (dtype != syn_type_int64) {
    auto out = target_out ? target_out : builder.tensor(dtype, dst_syn_dims, -1);
    add_single_out_node(builder, {current}, out, std::monostate{}, "broadcast");
    return out;
  }
  // P-RT-92: Synapse "broadcast" on syn_type_int64 silently truncates the upper 32 bits;
  // lower all int64 broadcasts via local "reinterpret_cast" to syn_type_int32 "broadcast".
  if (cur_dims.size() <= 4) {
    std::vector<uint64_t> in64_dims{1};
    std::vector<uint64_t> in32_dims{2};
    std::vector<uint64_t> out32_dims{2};
    std::vector<uint64_t> out64_dims{1};
    in64_dims.insert(in64_dims.end(), cur_dims.begin(), cur_dims.end());
    in32_dims.insert(in32_dims.end(), cur_dims.begin(), cur_dims.end());
    out32_dims.insert(out32_dims.end(), dst_syn_dims.begin(), dst_syn_dims.end());
    out64_dims.insert(out64_dims.end(), dst_syn_dims.begin(), dst_syn_dims.end());
    auto in64 = builder.tensor(syn_type_int64, in64_dims, -1);
    auto in32 = builder.tensor(syn_type_int32, in32_dims, -1);
    auto out32 = builder.tensor(syn_type_int32, out32_dims, -1);
    auto out64 = builder.tensor(syn_type_int64, out64_dims, -1);
    auto out = target_out ? target_out : builder.tensor(syn_type_int64, dst_syn_dims, -1);
    add_single_out_node(builder, {current}, in64, std::monostate{}, "reshape");
    add_single_out_node(builder, {in64}, in32, std::monostate{}, "reinterpret_cast");
    add_single_out_node(builder, {in32}, out32, std::monostate{}, "broadcast");
    add_single_out_node(builder, {out32}, out64, std::monostate{}, "reinterpret_cast");
    add_single_out_node(builder, {out64}, out, std::monostate{}, "reshape");
    return out;
  }
  TORCH_CHECK(cur_dims.size() == 5, "GaudiRT: int64 broadcast rank exceeds Synapse 5D limit");
  if (cur_dims[0] != dst_syn_dims[0]) {
    TORCH_CHECK(cur_dims[0] == 1, "GaudiRT: invalid int64 FCD broadcast");
    const uint64_t rest = cur_dims[1] * cur_dims[2] * cur_dims[3] * cur_dims[4];
    auto in64 = builder.tensor(syn_type_int64, {1, 1, rest}, -1);
    auto in32 = builder.tensor(syn_type_int32, {2, 1, rest}, -1);
    auto out32 = builder.tensor(syn_type_int32, {2, dst_syn_dims[0], rest}, -1);
    auto out64 = builder.tensor(syn_type_int64, {1, dst_syn_dims[0], rest}, -1);
    add_single_out_node(builder, {current}, in64, std::monostate{}, "reshape");
    add_single_out_node(builder, {in64}, in32, std::monostate{}, "reinterpret_cast");
    add_single_out_node(builder, {in32}, out32, std::monostate{}, "broadcast");
    add_single_out_node(builder, {out32}, out64, std::monostate{}, "reinterpret_cast");
    cur_dims[0] = dst_syn_dims[0];
    const bool done = (cur_dims == dst_syn_dims);
    auto reshaped = (done && target_out) ? target_out : builder.tensor(syn_type_int64, cur_dims, -1);
    add_single_out_node(builder, {out64}, reshaped, std::monostate{}, "reshape");
    if (done) return reshaped;
    current = reshaped;
  }
  std::vector<uint64_t> in32_dims = cur_dims;
  std::vector<uint64_t> out32_dims = dst_syn_dims;
  in32_dims[0] *= 2;
  out32_dims[0] *= 2;
  auto cur_local = builder.tensor(syn_type_int64, cur_dims, -1);
  auto in32 = builder.tensor(syn_type_int32, in32_dims, -1);
  auto out32 = builder.tensor(syn_type_int32, out32_dims, -1);
  auto out64 = builder.tensor(syn_type_int64, dst_syn_dims, -1);
  add_single_out_node(builder, {current}, cur_local, std::monostate{}, "reshape");
  add_single_out_node(builder, {cur_local}, in32, std::monostate{}, "reinterpret_cast");
  add_single_out_node(builder, {in32}, out32, std::monostate{}, "broadcast");
  add_single_out_node(builder, {out32}, out64, std::monostate{}, "reinterpret_cast");
  if (!target_out) return out64;
  add_single_out_node(builder, {out64}, target_out, std::monostate{}, "reshape");
  return target_out;
}

void emit_ewise_unary(SynapseGraphBuilder& builder, synTensor input, synTensor output,
                      at::ScalarType dtype, const std::vector<uint64_t>& syn_dims,
                      int32_t op_code, float alpha, float beta) {
  if (dtype == at::kInt) {
    if (op_code == static_cast<int32_t>(FxUnaryOp::neg)) {
      auto minus_one = emit_constant(builder, at::kInt, syn_dims, 0.f, -1, true);
      add_single_out_node(builder, {input, minus_one}, output, std::monostate{}, "mult_fwd_i32");
      return;
    }
    TORCH_CHECK(op_code == static_cast<int32_t>(FxUnaryOp::abs),
                "GaudiRT: int32 ewise_unary supports only neg and abs");
    auto zero = emit_constant(builder, at::kInt, syn_dims, 0.f, 0, true);
    auto minus_one = emit_constant(builder, at::kInt, syn_dims, 0.f, -1, true);
    auto is_neg = builder.tensor(syn_type_uint8, syn_dims, -1);
    auto negated = builder.tensor(syn_type_int32, syn_dims, -1);
    add_single_out_node(builder, {input, zero}, is_neg, std::monostate{}, "less_fwd_i32");
    add_single_out_node(builder, {input, minus_one}, negated, std::monostate{}, "mult_fwd_i32");
    add_single_out_node(builder, {is_neg, negated, input}, output, std::monostate{}, "where_fwd_i32");
    return;
  }
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
              "GaudiRT: ewise_unary requires BF16 or FP32 tensor");
  const auto syn = syn_dtype_for(dtype);
  const auto guid = dtype == at::kBFloat16 ? "gk_ewise_unary_bf16_v1" : "gk_ewise_unary_f32_v1";
  const auto packed = pack_node_params(EwiseUnaryParameters{op_code, alpha, beta});
  if (syn_dims.size() == 2) {
    add_single_out_node(builder, {input}, output, packed, guid);
    return;
  }
  const auto flat_dims = flatten_2d_syn_dims(syn_dims);
  auto flat_in = builder.tensor(syn, flat_dims, -1);
  auto flat_out = builder.tensor(syn, flat_dims, -1);
  add_single_out_node(builder, {input}, flat_in, std::monostate{}, "reshape");
  add_single_out_node(builder, {flat_in}, flat_out, packed, guid);
  add_single_out_node(builder, {flat_out}, output, std::monostate{}, "reshape");
}

void emit_isnan(SynapseGraphBuilder& builder, synTensor input, synTensor output,
                at::ScalarType dtype) {
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat, "GaudiRT: isnan requires BF16 or FP32");
  add_single_out_node(builder, {input}, output, std::monostate{},
                      "isnan_fwd_" + std::string(cast_type(dtype).name));
}

void emit_logical_not(SynapseGraphBuilder& builder, synTensor input, synTensor output) {
  add_single_out_node(builder, {input}, output, std::monostate{}, "not_fwd_u8");
}

void emit_binary_pointwise(SynapseGraphBuilder& builder, FxOp op, synTensor left, synTensor right,
                           synTensor output, at::ScalarType in_dtype,
                           const std::vector<uint64_t>& left_dims,
                           const std::vector<uint64_t>& right_dims,
                           const std::vector<uint64_t>& out_dims) {
  const auto type = cast_type(in_dtype);
  auto lhs = emit_broadcast_to(builder, left, type.syn, left_dims, out_dims);
  auto rhs = emit_broadcast_to(builder, right, type.syn, right_dims, out_dims);

  if (op == FxOp::add) {
    const auto guid = (in_dtype == at::kBFloat16 && out_dims.size() == 2 && out_dims[1] <= kMaxBucketRows)
                          ? std::string("gk_add_bf16_v1")
                          : "add_fwd_" + std::string(type.name);
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, guid);
    return;
  }
  if (op == FxOp::sub) {
    if (in_dtype == at::kLong) {
      auto minus_one = emit_constant(builder, at::kLong, out_dims, 0.f, -1, true);
      auto neg_rhs = builder.tensor(syn_type_int64, out_dims, -1);
      add_single_out_node(builder, {rhs, minus_one}, neg_rhs, std::monostate{}, "mult_fwd_i64");
      add_single_out_node(builder, {lhs, neg_rhs}, output, std::monostate{}, "add_fwd_i64");
      return;
    }
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "sub_fwd_" + std::string(type.name));
    return;
  }
  if (op == FxOp::mul) {
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "mult_fwd_" + std::string(type.name));
    return;
  }
  if (op == FxOp::div) {
    if (in_dtype == at::kBFloat16) {
      auto nl = emit_cast(builder, lhs, out_dims, at::kBFloat16, at::kFloat);
      auto nr = emit_cast(builder, rhs, out_dims, at::kBFloat16, at::kFloat);
      auto q = builder.tensor(syn_type_float, out_dims, -1);
      add_single_out_node(builder, {nl, nr}, q, std::monostate{}, "div_fwd_f32");
      emit_cast(builder, q, out_dims, at::kFloat, at::kBFloat16, output);
      return;
    }
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "div_fwd_f32");
    return;
  }
  if (op == FxOp::minimum || op == FxOp::maximum) {
    const std::string base = op == FxOp::minimum ? "min_fwd_" : "max_fwd_";
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, base + type.name);
    return;
  }
  if (op == FxOp::logical_and || (op == FxOp::bitwise_and && in_dtype == at::kBool)) {
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "and_fwd_u8");
    return;
  }
  if (op == FxOp::logical_or || (op == FxOp::bitwise_or && in_dtype == at::kBool)) {
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "or_fwd_u8");
    return;
  }
  if (op == FxOp::bitwise_and) {
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "bitwise_and_fwd_i32");
    return;
  }
  if (op == FxOp::bitwise_or) {
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "bitwise_or_fwd_i32");
    return;
  }
  // Comparisons: eq, ne, lt, le, gt, ge
  if (op == FxOp::ne) {
    auto eq_u8 = builder.tensor(syn_type_uint8, out_dims, -1);
    add_single_out_node(builder, {lhs, rhs}, eq_u8, std::monostate{}, "equal_fwd_" + std::string(type.name));
    add_single_out_node(builder, {eq_u8}, output, std::monostate{}, "not_fwd_u8");
    return;
  }
  if (in_dtype == at::kLong) {
    if (op == FxOp::gt) {
      add_single_out_node(builder, {rhs, lhs}, output, std::monostate{}, "less_fwd_i64");
      return;
    }
    if (op == FxOp::le) {
      add_single_out_node(builder, {rhs, lhs}, output, std::monostate{}, "greater_equal_fwd_i64");
      return;
    }
  }
  const char* prefix = op == FxOp::eq   ? "equal_fwd_"
                       : op == FxOp::lt ? "less_fwd_"
                       : op == FxOp::le ? "less_equal_fwd_"
                       : op == FxOp::gt ? "greater_fwd_"
                                        : "greater_equal_fwd_";
  add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, std::string(prefix) + type.name);
}

void emit_where(SynapseGraphBuilder& builder, synTensor cond, synTensor x, synTensor y,
                synTensor output, at::ScalarType dtype,
                const std::vector<uint64_t>& cond_dims,
                const std::vector<uint64_t>& x_dims,
                const std::vector<uint64_t>& y_dims,
                const std::vector<uint64_t>& out_dims) {
  auto c_b = emit_broadcast_to(builder, cond, syn_type_uint8, cond_dims, out_dims);
  if (dtype == at::kBool) {
    auto x_b = emit_broadcast_to(builder, x, syn_type_uint8, x_dims, out_dims);
    auto y_b = emit_broadcast_to(builder, y, syn_type_uint8, y_dims, out_dims);
    auto not_c = builder.tensor(syn_type_uint8, out_dims, -1);
    auto lhs = builder.tensor(syn_type_uint8, out_dims, -1);
    auto rhs = builder.tensor(syn_type_uint8, out_dims, -1);
    add_single_out_node(builder, {c_b}, not_c, std::monostate{}, "not_fwd_u8");
    add_single_out_node(builder, {c_b, x_b}, lhs, std::monostate{}, "and_fwd_u8");
    add_single_out_node(builder, {not_c, y_b}, rhs, std::monostate{}, "and_fwd_u8");
    add_single_out_node(builder, {lhs, rhs}, output, std::monostate{}, "or_fwd_u8");
    return;
  }
  const auto syn = syn_dtype_for(dtype);
  auto x_b = emit_broadcast_to(builder, x, syn, x_dims, out_dims);
  auto y_b = emit_broadcast_to(builder, y, syn, y_dims, out_dims);
  if (dtype == at::kLong) {
    uint64_t flat_elems = 1;
    for (const auto d : out_dims) flat_elems *= d;
    const std::vector<uint64_t> flat_i64_dims{1, flat_elems};
    const std::vector<uint64_t> lanes_dims{2, flat_elems};
    const std::vector<uint64_t> c_lanes_dims{1, flat_elems};
    auto xf = builder.tensor(syn_type_int64, flat_i64_dims, -1);
    auto yf = builder.tensor(syn_type_int64, flat_i64_dims, -1);
    auto xl = builder.tensor(syn_type_int32, lanes_dims, -1);
    auto yl = builder.tensor(syn_type_int32, lanes_dims, -1);
    auto c1 = builder.tensor(syn_type_uint8, c_lanes_dims, -1);
    auto cl = builder.tensor(syn_type_uint8, lanes_dims, -1);
    auto ol = builder.tensor(syn_type_int32, lanes_dims, -1);
    auto of = builder.tensor(syn_type_int64, flat_i64_dims, -1);
    add_single_out_node(builder, {x_b}, xf, std::monostate{}, "reshape");
    add_single_out_node(builder, {y_b}, yf, std::monostate{}, "reshape");
    add_single_out_node(builder, {xf}, xl, std::monostate{}, "reinterpret_cast");
    add_single_out_node(builder, {yf}, yl, std::monostate{}, "reinterpret_cast");
    add_single_out_node(builder, {c_b}, c1, std::monostate{}, "reshape");
    add_single_out_node(builder, {c1}, cl, std::monostate{}, "broadcast");
    add_single_out_node(builder, {cl, xl, yl}, ol, std::monostate{}, "where_fwd_i32");
    add_single_out_node(builder, {ol}, of, std::monostate{}, "reinterpret_cast");
    add_single_out_node(builder, {of}, output, std::monostate{}, "reshape");
    return;
  }
  add_single_out_node(builder, {c_b, x_b, y_b}, output, std::monostate{},
                      "where_fwd_" + std::string(cast_type(dtype).name));
}

void emit_gated_mul(SynapseGraphBuilder& builder, bool is_gelu, int32_t approximate,
                    synTensor input, synTensor output,
                    const std::vector<uint64_t>& in_syn_dims,
                    const std::vector<uint64_t>& out_syn_dims,
                    float clamp_limit) {
  const bool clamped = (!is_gelu && clamp_limit > 0.0f);
  const std::string guid = is_gelu
      ? "gk_gelu_and_mul_bf16_v1"
      : (clamped ? "gk_swiglu_clamp_bf16_v1" : "gk_silu_and_mul_bf16_v1");
  NodeParameters params = is_gelu
      ? NodeParameters{pack_node_params(GeluAndMulParameters{approximate})}
      : (clamped ? NodeParameters{clamp_limit} : NodeParameters{std::monostate{}});
  if (in_syn_dims.size() == 2) {
    add_single_out_node(builder, {input}, output, std::move(params), guid);
    return;
  }
  const auto flat_in_dims = flatten_2d_syn_dims(in_syn_dims);
  const auto flat_out_dims = flatten_2d_syn_dims(out_syn_dims);
  auto flat_in = builder.tensor(syn_type_bf16, flat_in_dims, -1);
  auto flat_out = builder.tensor(syn_type_bf16, flat_out_dims, -1);
  add_single_out_node(builder, {input}, flat_in, std::monostate{}, "reshape");
  add_single_out_node(builder, {flat_in}, flat_out, std::move(params), guid);
  add_single_out_node(builder, {flat_out}, output, std::monostate{}, "reshape");
}

void emit_rotary_pos(SynapseGraphBuilder& builder, synTensor q, synTensor k, synTensor cache,
                     synTensor positions, synTensor q_out, synTensor k_out,
                     const std::vector<uint64_t>& q_syn_dims,
                     const std::vector<uint64_t>& k_syn_dims,
                     at::ScalarType pos_dtype, uint64_t rows,
                     int32_t head_dim, int32_t rotary_dim, bool is_neox) {
  auto pos_i32 = positions;
  if (pos_dtype == at::kLong) {
    pos_i32 = emit_cast(builder, positions, {rows}, at::kLong, at::kInt);
  }
  auto q_2d = q;
  auto k_2d = k;
  auto q_out_2d = q_out;
  auto k_out_2d = k_out;
  const bool need_q_reshape = (q_syn_dims.size() != 2);
  const bool need_k_reshape = (k_syn_dims.size() != 2);
  if (need_q_reshape) {
    TORCH_CHECK(q_syn_dims.size() == 3, "GaudiRT: rotary_pos expects rank 2 or 3 query");
    const std::vector<uint64_t> q_flat{q_syn_dims[0] * q_syn_dims[1], q_syn_dims[2]};
    q_2d = builder.tensor(syn_type_bf16, q_flat, -1);
    q_out_2d = builder.tensor(syn_type_bf16, q_flat, -1);
    add_single_out_node(builder, {q}, q_2d, std::monostate{}, "reshape");
  }
  if (need_k_reshape) {
    TORCH_CHECK(k_syn_dims.size() == 3, "GaudiRT: rotary_pos expects rank 2 or 3 key");
    const std::vector<uint64_t> k_flat{k_syn_dims[0] * k_syn_dims[1], k_syn_dims[2]};
    k_2d = builder.tensor(syn_type_bf16, k_flat, -1);
    k_out_2d = builder.tensor(syn_type_bf16, k_flat, -1);
    add_single_out_node(builder, {k}, k_2d, std::monostate{}, "reshape");
  }
  const RotaryParameters params{head_dim, rotary_dim, is_neox ? 1 : 0};
  builder.node(NodeSpec{"gk_rotary_pos_bf16_v1", {q_2d, k_2d, pos_i32, cache},
                        {q_out_2d, k_out_2d}, params});
  if (need_q_reshape) add_single_out_node(builder, {q_out_2d}, q_out, std::monostate{}, "reshape");
  if (need_k_reshape) add_single_out_node(builder, {k_out_2d}, k_out, std::monostate{}, "reshape");
}

void emit_reduction(SynapseGraphBuilder& builder, FxOp op, synTensor input, synTensor output,
                    at::ScalarType dtype, const std::vector<uint64_t>& in_syn_dims,
                    const std::vector<uint64_t>& out_syn_dims, int64_t pt_dim, bool keepdim) {
  const uint64_t syn_axis = syn_axis_from_pt(in_syn_dims.size(), pt_dim);
  std::vector<uint64_t> reduced_dims = in_syn_dims;
  reduced_dims[syn_axis] = 1;
  auto src_f32 = dtype == at::kFloat ? input : emit_cast(builder, input, in_syn_dims, dtype, at::kFloat);
  const bool direct_out = (dtype == at::kFloat && keepdim);
  auto red_f32 = direct_out ? output : builder.tensor(syn_type_float, reduced_dims, -1);
  const char* guid = op == FxOp::sum_dim  ? "reduce_sum_f32"
                     : op == FxOp::mean_dim ? "reduce_mean_f32"
                                            : "reduce_max_f32";
  add_single_out_node(builder, {src_f32}, red_f32,
                      ns_Reduction::Params{static_cast<unsigned int>(syn_axis)}, guid);
  if (direct_out) return;
  auto shaped = red_f32;
  if (!keepdim) {
    if (dtype == at::kFloat) {
      add_single_out_node(builder, {red_f32}, output, std::monostate{}, "reshape");
      return;
    }
    shaped = builder.tensor(syn_type_float, out_syn_dims, -1);
    add_single_out_node(builder, {red_f32}, shaped, std::monostate{}, "reshape");
  }
  emit_cast(builder, shaped, out_syn_dims, at::kFloat, dtype, output);
}

void emit_softmax(SynapseGraphBuilder& builder, bool is_log, synTensor input, synTensor output,
                  at::ScalarType dtype, const std::vector<uint64_t>& syn_dims, int64_t pt_dim) {
  const uint64_t syn_axis = syn_axis_from_pt(syn_dims.size(), pt_dim);
  std::vector<uint64_t> red_dims = syn_dims;
  red_dims[syn_axis] = 1;
  const ns_Reduction::Params red_params{static_cast<unsigned int>(syn_axis)};

  auto x_f32 = dtype == at::kFloat ? input : emit_cast(builder, input, syn_dims, dtype, at::kFloat);
  auto max_val = builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {x_f32}, max_val, red_params, "reduce_max_f32");
  auto max_b = emit_broadcast_to(builder, max_val, syn_type_float, red_dims, syn_dims);
  auto shifted = builder.tensor(syn_type_float, syn_dims, -1);
  add_single_out_node(builder, {x_f32, max_b}, shifted, std::monostate{}, "sub_fwd_f32");

  // P-TPC-01: all exp nodes MUST route through gk_ewise_unary_*_v1 (op_code=0).
  auto exps = builder.tensor(syn_type_float, syn_dims, -1);
  emit_ewise_unary(builder, shifted, exps, at::kFloat, syn_dims,
                   static_cast<int32_t>(FxUnaryOp::exp));
  auto denom = builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {exps}, denom, red_params, "reduce_sum_f32");

  auto result_f32 = dtype == at::kFloat ? output : builder.tensor(syn_type_float, syn_dims, -1);
  if (is_log) {
    auto log_denom = builder.tensor(syn_type_float, red_dims, -1);
    add_single_out_node(builder, {denom}, log_denom, std::monostate{}, "log_fwd_f32");
    auto log_denom_b = emit_broadcast_to(builder, log_denom, syn_type_float, red_dims, syn_dims);
    add_single_out_node(builder, {shifted, log_denom_b}, result_f32, std::monostate{}, "sub_fwd_f32");
  } else {
    auto denom_b = emit_broadcast_to(builder, denom, syn_type_float, red_dims, syn_dims);
    add_single_out_node(builder, {exps, denom_b}, result_f32, std::monostate{}, "div_fwd_f32");
  }
  if (dtype != at::kFloat) {
    emit_cast(builder, result_f32, syn_dims, at::kFloat, dtype, output);
  }
}

void emit_layer_norm(SynapseGraphBuilder& builder, synTensor input, synTensor weight,
                     synTensor bias, synTensor output, synTensor mean_out, synTensor rstd_out,
                     at::ScalarType dtype, const std::vector<uint64_t>& syn_dims, float eps) {
  std::vector<uint64_t> red_dims = syn_dims;
  red_dims[0] = 1;
  const ns_Reduction::Params last_axis{0};
  auto x_f32 = dtype == at::kFloat ? input : emit_cast(builder, input, syn_dims, dtype, at::kFloat);

  auto mean_f32 = (mean_out && dtype == at::kFloat) ? mean_out
                                                   : builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {x_f32}, mean_f32, last_axis, "reduce_mean_f32");
  if (mean_out && dtype != at::kFloat) {
    emit_cast(builder, mean_f32, red_dims, at::kFloat, dtype, mean_out);
  }
  auto mean_b = emit_broadcast_to(builder, mean_f32, syn_type_float, red_dims, syn_dims);
  auto diff = builder.tensor(syn_type_float, syn_dims, -1);
  add_single_out_node(builder, {x_f32, mean_b}, diff, std::monostate{}, "sub_fwd_f32");

  auto sq = builder.tensor(syn_type_float, syn_dims, -1);
  add_single_out_node(builder, {diff, diff}, sq, std::monostate{}, "mult_fwd_f32");
  auto var = builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {sq}, var, last_axis, "reduce_mean_f32");
  auto eps_c = emit_constant(builder, at::kFloat, red_dims, eps, 0, false);
  auto var_eps = builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {var, eps_c}, var_eps, std::monostate{}, "add_fwd_f32");

  auto rstd_f32 = (rstd_out && dtype == at::kFloat) ? rstd_out
                                                   : builder.tensor(syn_type_float, red_dims, -1);
  emit_ewise_unary(builder, var_eps, rstd_f32, at::kFloat, red_dims,
                   static_cast<int32_t>(FxUnaryOp::rsqrt));
  if (rstd_out && dtype != at::kFloat) {
    emit_cast(builder, rstd_f32, red_dims, at::kFloat, dtype, rstd_out);
  }
  auto rstd_b = emit_broadcast_to(builder, rstd_f32, syn_type_float, red_dims, syn_dims);
  auto normed = builder.tensor(syn_type_float, syn_dims, -1);
  add_single_out_node(builder, {diff, rstd_b}, normed, std::monostate{}, "mult_fwd_f32");

  const std::vector<uint64_t> param_dims{syn_dims[0]};
  auto cur = normed;
  if (weight) {
    auto w_f32 = dtype == at::kFloat ? weight : emit_cast(builder, weight, param_dims, dtype, at::kFloat);
    auto w_b = emit_broadcast_to(builder, w_f32, syn_type_float, param_dims, syn_dims);
    auto scaled = (!bias && dtype == at::kFloat) ? output : builder.tensor(syn_type_float, syn_dims, -1);
    add_single_out_node(builder, {cur, w_b}, scaled, std::monostate{}, "mult_fwd_f32");
    cur = scaled;
  }
  if (bias) {
    auto b_f32 = dtype == at::kFloat ? bias : emit_cast(builder, bias, param_dims, dtype, at::kFloat);
    auto b_b = emit_broadcast_to(builder, b_f32, syn_type_float, param_dims, syn_dims);
    auto shifted = dtype == at::kFloat ? output : builder.tensor(syn_type_float, syn_dims, -1);
    add_single_out_node(builder, {cur, b_b}, shifted, std::monostate{}, "add_fwd_f32");
    cur = shifted;
  }
  if (cur != output) {
    emit_cast(builder, cur, syn_dims, at::kFloat, dtype, output);
  }
}

void emit_generic_rms_norm(SynapseGraphBuilder& builder, synTensor input, synTensor weight,
                           synTensor output, at::ScalarType dtype,
                           const std::vector<uint64_t>& syn_dims, float eps,
                           float weight_offset) {
  // Fast TPC kernel path: BF16 with affine weight and 256B-cache-line-safe FCD (>=128 elems).
  if (dtype == at::kBFloat16 && weight != nullptr && !syn_dims.empty() &&
      syn_dims[0] >= 128 && syn_dims[0] <= 8192) {
    emit_rms_norm(builder, input, nullptr, weight, output, nullptr, syn_dims, eps, weight_offset);
    return;
  }
  std::vector<uint64_t> red_dims = syn_dims;
  red_dims[0] = 1;
  const ns_Reduction::Params last_axis{0};
  auto x_f32 = dtype == at::kFloat ? input : emit_cast(builder, input, syn_dims, dtype, at::kFloat);
  auto sq = builder.tensor(syn_type_float, syn_dims, -1);
  add_single_out_node(builder, {x_f32, x_f32}, sq, std::monostate{}, "mult_fwd_f32");
  auto mean_sq = builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {sq}, mean_sq, last_axis, "reduce_mean_f32");
  auto eps_c = emit_constant(builder, at::kFloat, red_dims, eps, 0, false);
  auto var_eps = builder.tensor(syn_type_float, red_dims, -1);
  add_single_out_node(builder, {mean_sq, eps_c}, var_eps, std::monostate{}, "add_fwd_f32");
  auto rstd = builder.tensor(syn_type_float, red_dims, -1);
  emit_ewise_unary(builder, var_eps, rstd, at::kFloat, red_dims,
                   static_cast<int32_t>(FxUnaryOp::rsqrt));
  auto rstd_b = emit_broadcast_to(builder, rstd, syn_type_float, red_dims, syn_dims);
  auto cur = (!weight && dtype == at::kFloat) ? output : builder.tensor(syn_type_float, syn_dims, -1);
  add_single_out_node(builder, {x_f32, rstd_b}, cur, std::monostate{}, "mult_fwd_f32");
  if (weight) {
    const std::vector<uint64_t> param_dims{syn_dims[0]};
    auto w_f32 = dtype == at::kFloat ? weight : emit_cast(builder, weight, param_dims, dtype, at::kFloat);
    if (weight_offset != 0.0f) {
      auto off_c = emit_constant(builder, at::kFloat, param_dims, weight_offset, 0, false);
      auto w_off = builder.tensor(syn_type_float, param_dims, -1);
      add_single_out_node(builder, {w_f32, off_c}, w_off, std::monostate{}, "add_fwd_f32");
      w_f32 = w_off;
    }
    auto w_b = emit_broadcast_to(builder, w_f32, syn_type_float, param_dims, syn_dims);
    auto scaled = dtype == at::kFloat ? output : builder.tensor(syn_type_float, syn_dims, -1);
    add_single_out_node(builder, {cur, w_b}, scaled, std::monostate{}, "mult_fwd_f32");
    cur = scaled;
  }
  if (cur != output) {
    emit_cast(builder, cur, syn_dims, at::kFloat, dtype, output);
  }
}

void emit_adaln_modulate(SynapseGraphBuilder& builder, synTensor x, synTensor mod_table,
                         synTensor adaln_idx, synTensor gamma, synTensor output,
                         const std::vector<uint64_t>& x_syn_dims, float epsilon,
                         int32_t shift_chunk, int32_t scale_chunk, int32_t has_gamma) {
  struct AdalnModulateParams {
    float epsilon;
    int32_t shift_chunk;
    int32_t scale_chunk;
    int32_t has_gamma;
  };
  static_assert(sizeof(AdalnModulateParams) == 16);
  const auto params = pack_node_params(AdalnModulateParams{epsilon, shift_chunk, scale_chunk, has_gamma});
  synTensor gamma_use = gamma;
  if (!has_gamma || gamma_use == nullptr) {
    gamma_use = emit_constant(builder, at::kBFloat16, {1ULL}, 1.0f, 0, false);
  }
  if (x_syn_dims.size() == 2) {
    add_single_out_node(builder, {x, mod_table, adaln_idx, gamma_use}, output, params,
                        "gk_adaln_modulate_bf16_v1");
    return;
  }
  const auto flat_dims = flatten_2d_syn_dims(x_syn_dims);
  auto flat_x = builder.tensor(syn_type_bf16, flat_dims, -1);
  auto flat_out = builder.tensor(syn_type_bf16, flat_dims, -1);
  add_single_out_node(builder, {x}, flat_x, std::monostate{}, "reshape");
  add_single_out_node(builder, {flat_x, mod_table, adaln_idx, gamma_use}, flat_out, params,
                      "gk_adaln_modulate_bf16_v1");
  add_single_out_node(builder, {flat_out}, output, std::monostate{}, "reshape");
}

void emit_gated_residual_add(SynapseGraphBuilder& builder, synTensor residual, synTensor sub,
                             synTensor mod_table, synTensor adaln_idx, synTensor output,
                             const std::vector<uint64_t>& syn_dims, int32_t gate_chunk) {
  const auto params = pack_node_params(gate_chunk);
  if (syn_dims.size() == 2) {
    add_single_out_node(builder, {residual, sub, mod_table, adaln_idx}, output, params,
                        "gk_gated_residual_add_bf16_v1");
    return;
  }
  const auto flat_dims = flatten_2d_syn_dims(syn_dims);
  auto flat_res = builder.tensor(syn_type_bf16, flat_dims, -1);
  auto flat_sub = builder.tensor(syn_type_bf16, flat_dims, -1);
  auto flat_out = builder.tensor(syn_type_bf16, flat_dims, -1);
  add_single_out_node(builder, {residual}, flat_res, std::monostate{}, "reshape");
  add_single_out_node(builder, {sub}, flat_sub, std::monostate{}, "reshape");
  add_single_out_node(builder, {flat_res, flat_sub, mod_table, adaln_idx}, flat_out, params,
                      "gk_gated_residual_add_bf16_v1");
  add_single_out_node(builder, {flat_out}, output, std::monostate{}, "reshape");
}

void emit_act_qdq_fp8_g32(SynapseGraphBuilder& builder, synTensor input, synTensor output,
                          const std::vector<uint64_t>& syn_dims) {
  if (syn_dims.size() == 2) {
    add_single_out_node(builder, {input}, output, std::monostate{}, "gk_act_qdq_fp8_g32_bf16_v1");
    return;
  }
  const auto flat_dims = flatten_2d_syn_dims(syn_dims);
  auto flat_in = builder.tensor(syn_type_bf16, flat_dims, -1);
  auto flat_out = builder.tensor(syn_type_bf16, flat_dims, -1);
  add_single_out_node(builder, {input}, flat_in, std::monostate{}, "reshape");
  add_single_out_node(builder, {flat_in}, flat_out, std::monostate{}, "gk_act_qdq_fp8_g32_bf16_v1");
  add_single_out_node(builder, {flat_out}, output, std::monostate{}, "reshape");
}

void emit_rope_tail(SynapseGraphBuilder& builder, synTensor input, synTensor table,
                    synTensor positions, synTensor output,
                    const std::vector<uint64_t>& syn_dims, at::ScalarType pos_dtype,
                    int32_t rope_dim, int32_t inverse) {
  const uint64_t width = syn_dims[0];
  const uint64_t tokens = syn_dims.back();
  uint64_t h = 1;
  uint64_t g = 1;
  if (syn_dims.size() == 3) {
    h = syn_dims[1];
  } else if (syn_dims.size() == 4) {
    h = syn_dims[1];
    g = syn_dims[2];
  }
  synTensor pos_i32 = positions;
  if (pos_dtype == at::kLong) {
    pos_i32 = emit_cast(builder, positions, {tokens}, at::kLong, at::kInt);
  }
  struct RopeTailParams {
    int32_t inverse;
    int32_t grouped;
    int32_t rope_dim;
  } p{inverse, 0, rope_dim};
  if (syn_dims.size() == 4) {
    add_single_out_node(builder, {input, pos_i32, table}, output,
                        pack_node_params(p), "gk_rope_tail_bf16_v1");
    return;
  }
  auto x4 = builder.tensor(syn_type_bf16, {width, h, g, tokens}, -1);
  auto y4 = builder.tensor(syn_type_bf16, {width, h, g, tokens}, -1);
  add_single_out_node(builder, {input}, x4, std::monostate{}, "reshape");
  add_single_out_node(builder, {x4, pos_i32, table}, y4,
                      pack_node_params(p), "gk_rope_tail_bf16_v1");
  add_single_out_node(builder, {y4}, output, std::monostate{}, "reshape");
}

void emit_grouped_linear(SynapseGraphBuilder& builder, synTensor input, synTensor weight,
                         synTensor output, uint64_t tokens, uint64_t groups,
                         uint64_t k_dim, uint64_t n_dim) {
  // input: Synapse {K, G, T}, weight: Synapse {K, N, G}, output: Synapse {N, G, T}
  synTransposeParams tp{};
  tp.tensorDim = 3;
  tp.permutation[0] = TPD_Channel;
  tp.permutation[1] = TPD_Height;
  tp.permutation[2] = TPD_Width;
  auto x_gt = builder.tensor(syn_type_bf16, {k_dim, tokens, groups}, -1);
  auto y_gt = builder.tensor(syn_type_bf16, {n_dim, tokens, groups}, -1);
  add_single_out_node(builder, {input}, x_gt, tp, "transpose");
  add_single_out_node(builder, {x_gt, weight}, y_gt, synGEMMParams{false, true}, "batch_gemm");
  add_single_out_node(builder, {y_gt}, output, tp, "transpose");
}

void lower_shard_embedding(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& spec,
                           at::ScalarType tok_dtype, uint32_t bucket, synTensor row_count,
                           const std::vector<synTensor>& values, synTensor output) {
  const auto type = cast_type(spec.dtype);
  const uint64_t width = spec.sizes.back();
  const auto& se = std::get<FxShardEmbedding>(op.parameters);
  const int32_t org_start = static_cast<int32_t>(se.org_start);
  const int32_t org_end = static_cast<int32_t>(se.org_end);
  const int32_t org_len = org_end - org_start;
  const int32_t added_start = static_cast<int32_t>(se.added_start);
  const int32_t added_end = static_cast<int32_t>(se.added_end);
  const int32_t added_len = added_end - added_start;

  auto tok_in = values[op.inputs[0]];
  if (tok_dtype == at::kLong) {
    tok_in = emit_cast(builder, tok_in, {bucket}, at::kLong, at::kInt);
  }
  auto input = builder.tensor(syn_type_int32, {1, bucket}, -1);
  auto masked = builder.tensor(syn_type_int32, {bucket}, -1);
  auto status = builder.tensor(syn_type_int32, {bucket}, -1);
  add_single_out_node(builder, {tok_in}, input, std::monostate{}, "reshape");
  builder.node(NodeSpec{"gk_scheduler_tokens_i32_v1", {input, row_count},
                        {masked, status}, int32_t{1}});

  auto const_i32 = [&](int32_t value) {
    auto out = builder.tensor(syn_type_int32, {bucket}, -1);
    ns_ConstantKernel::ParamsV3 p{};
    p.constant.i = value;
    add_single_out_node(builder, {}, out, p, "constant_i32");
    return out;
  };
  const auto zero_i32 = const_i32(0);

  auto range_mask = [&](int32_t lo, int32_t hi) {
    auto ge_u8 = builder.tensor(syn_type_uint8, {bucket}, -1);
    auto lt_u8 = builder.tensor(syn_type_uint8, {bucket}, -1);
    auto mask_u8 = builder.tensor(syn_type_uint8, {bucket}, -1);
    add_single_out_node(builder, {masked, const_i32(lo)}, ge_u8, std::monostate{},
                        "greater_equal_fwd_i32");
    add_single_out_node(builder, {masked, const_i32(hi)}, lt_u8, std::monostate{}, "less_fwd_i32");
    add_single_out_node(builder, {ge_u8, lt_u8}, mask_u8, std::monostate{}, "and_fwd_u8");
    return mask_u8;
  };

  synTensor valid_u8 = nullptr;
  synTensor safe_idx = zero_i32;
  if (org_len > 0) {
    auto org_u8 = range_mask(org_start, org_end);
    auto org_idx = org_start == 0 ? masked : builder.tensor(syn_type_int32, {bucket}, -1);
    if (org_start != 0) {
      add_single_out_node(builder, {masked, const_i32(org_start)}, org_idx, std::monostate{},
                          "sub_fwd_i32");
    }
    auto sel_idx = builder.tensor(syn_type_int32, {bucket}, -1);
    add_single_out_node(builder, {org_u8, org_idx, zero_i32}, sel_idx, std::monostate{},
                        "where_fwd_i32");
    safe_idx = sel_idx;
    valid_u8 = org_u8;
  }
  if (added_len > 0) {
    auto add_u8 = range_mask(added_start, added_end);
    const int32_t add_shift = static_cast<int32_t>(se.added_offset);
    auto add_idx = add_shift == 0 ? masked : builder.tensor(syn_type_int32, {bucket}, -1);
    if (add_shift != 0) {
      add_single_out_node(builder, {masked, const_i32(add_shift)}, add_idx, std::monostate{},
                          "sub_fwd_i32");
    }
    auto merged_idx = builder.tensor(syn_type_int32, {bucket}, -1);
    add_single_out_node(builder, {add_u8, add_idx, safe_idx}, merged_idx, std::monostate{},
                        "where_fwd_i32");
    safe_idx = merged_idx;
    if (!valid_u8) {
      valid_u8 = add_u8;
    } else {
      const auto one_i32 = const_i32(1);
      auto org_flag = builder.tensor(syn_type_int32, {bucket}, -1);
      auto any_flag = builder.tensor(syn_type_int32, {bucket}, -1);
      auto any_u8 = builder.tensor(syn_type_uint8, {bucket}, -1);
      add_single_out_node(builder, {valid_u8, one_i32, zero_i32}, org_flag, std::monostate{},
                          "where_fwd_i32");
      add_single_out_node(builder, {add_u8, one_i32, org_flag}, any_flag, std::monostate{},
                          "where_fwd_i32");
      add_single_out_node(builder, {any_flag, one_i32}, any_u8, std::monostate{}, "equal_fwd_i32");
      valid_u8 = any_u8;
    }
  }

  if (!valid_u8) {
    emit_constant(builder, spec.dtype, {width, bucket}, 0.f, 0, false, output);
    return;
  }

  auto gathered = make_tensor_2d(builder, type.syn, width, bucket);
  ns_GatherKernel::ParamsV2 gparams{};
  gparams.axis = 1;
  gparams.batchDims = 0;
  add_single_out_node(builder, {values[op.inputs[1]], safe_idx}, gathered, gparams,
                      "gather_fwd_" + std::string(type.name));

  auto mask_1d_2d = builder.tensor(syn_type_uint8, {1, bucket}, -1);
  auto mask_2d = builder.tensor(syn_type_uint8, {width, bucket}, -1);
  add_single_out_node(builder, {valid_u8}, mask_1d_2d, std::monostate{}, "reshape");
  add_single_out_node(builder, {mask_1d_2d}, mask_2d, std::monostate{}, "broadcast");

  auto zero_embed = emit_constant(builder, spec.dtype, {width, bucket}, 0.f, 0, false);
  add_single_out_node(builder, {mask_2d, gathered, zero_embed}, output, std::monostate{},
                      "where_fwd_" + std::string(type.name));
}

void lower_feature_slice(SynapseGraphBuilder& builder, size_t op_index,
                         const std::vector<int64_t>& roles,
                         const std::vector<FxNode>& operations,
                         const std::vector<int64_t>& outputs,
                         const std::vector<TensorSpec>& specs, uint32_t bucket,
                         std::vector<synTensor>& values) {
  const auto& op = operations[op_index];
  const auto id = roles.size() + op_index;
  const auto type = cast_type(specs[id].dtype);
  const auto src_syn_dims = specs[op.inputs[0]].synapse_sizes(bucket);
  const int64_t total = specs[op.inputs[0]].sizes.back();
  const auto& feature = std::get<FxSlice>(op.parameters);
  struct FeaturePart {
    int64_t start;
    int64_t width;
    size_t id;
  };
  std::vector<FeaturePart> selected{{feature.start, feature.width, id}};
  for (size_t j = op_index + 1; j < operations.size(); ++j) {
    const auto& candidate = operations[j];
    if (candidate.op != FxOp::feature_slice || candidate.inputs[0] != op.inputs[0] ||
        values[roles.size() + j]) {
      continue;
    }
    const auto& other = std::get<FxSlice>(candidate.parameters);
    const auto overlaps = std::any_of(selected.begin(), selected.end(), [&](const FeaturePart& part) {
      return other.start < part.start + part.width && part.start < other.start + other.width;
    });
    if (!overlaps) selected.push_back({other.start, other.width, roles.size() + j});
  }
  std::sort(selected.begin(), selected.end(), [](const FeaturePart& a, const FeaturePart& b) {
    return a.start < b.start;
  });
  auto slice_tensor = [&](int64_t width, int slot) {
    auto dims = src_syn_dims;
    dims[0] = static_cast<uint64_t>(width);
    return builder.tensor(type.syn, dims, slot);
  };
  std::vector<synTensor> parts;
  int64_t offset = 0;
  for (const auto& part : selected) {
    if (part.start > offset) {
      parts.push_back(slice_tensor(part.start - offset, -1));
    }
    if (!values[part.id]) {
      const auto out_it = std::find(outputs.begin(), outputs.end(), static_cast<int64_t>(part.id));
      const int slot = out_it == outputs.end()
                           ? -1
                           : static_cast<int>(roles.size() + std::distance(outputs.begin(), out_it));
      values[part.id] = slice_tensor(part.width, slot);
    }
    parts.push_back(values[part.id]);
    offset = part.start + part.width;
  }
  if (offset < total) {
    parts.push_back(slice_tensor(total - offset, -1));
  }
  synSplitParams params{0};
  builder.node(NodeSpec{"split", {values[op.inputs[0]]}, std::move(parts), params});
}

void lower_slice_dim(SynapseGraphBuilder& builder, size_t op_index,
                     const std::vector<int64_t>& roles,
                     const std::vector<FxNode>& operations,
                     const std::vector<int64_t>& outputs,
                     const std::vector<TensorSpec>& specs, uint32_t bucket,
                     std::vector<synTensor>& values) {
  const auto& op = operations[op_index];
  const auto id = roles.size() + op_index;
  const auto& in_spec = specs[op.inputs[0]];
  const auto& p = std::get<FxSliceDim>(op.parameters);
  const auto syn = syn_dtype_for(in_spec.dtype);
  const auto in_dims = in_spec.synapse_sizes(bucket);
  const int64_t rank = static_cast<int64_t>(in_spec.sizes.size());
  const int64_t pt_dim = p.dim < 0 ? p.dim + rank : p.dim;
  const unsigned int syn_axis = static_cast<unsigned int>(syn_axis_from_pt(in_dims.size(), pt_dim));
  const int64_t total = in_spec.sizes[pt_dim];
  if (p.start == 0 && p.length == total) {
    add_single_out_node(builder, {values[op.inputs[0]]}, values[id], std::monostate{}, "reshape");
    return;
  }
  struct DimPart {
    int64_t start;
    int64_t length;
    size_t id;
  };
  // Coalesce all non-overlapping slice_dim ops on the same (input, pt_dim) into
  // a single Synapse split node. Multiple separate split nodes reading the same
  // input tensor corrupt Synapse's logical split aliasing pass on non-inner axes.
  std::vector<DimPart> selected{{p.start, p.length, id}};
  for (size_t j = op_index + 1; j < operations.size(); ++j) {
    const auto& cand = operations[j];
    if (cand.op != FxOp::slice_dim || cand.inputs[0] != op.inputs[0] || values[roles.size() + j]) {
      continue;
    }
    const auto& cp = std::get<FxSliceDim>(cand.parameters);
    const int64_t cand_dim = cp.dim < 0 ? cp.dim + rank : cp.dim;
    if (cand_dim != pt_dim) continue;
    if (cp.start == 0 && cp.length == total) continue;
    const bool overlaps = std::any_of(selected.begin(), selected.end(), [&](const DimPart& part) {
      return cp.start < part.start + part.length && part.start < cp.start + cp.length;
    });
    if (!overlaps) selected.push_back({cp.start, cp.length, roles.size() + j});
  }
  std::sort(selected.begin(), selected.end(),
            [](const DimPart& a, const DimPart& b) { return a.start < b.start; });
  auto make_part = [&](int64_t dim_len, int slot) {
    auto d = in_dims;
    d[syn_axis] = static_cast<uint64_t>(dim_len);
    return builder.tensor(syn, d, slot);
  };
  std::vector<synTensor> parts;
  int64_t offset = 0;
  for (const auto& part : selected) {
    if (part.start > offset) {
      parts.push_back(make_part(part.start - offset, -1));
    }
    if (!values[part.id]) {
      const auto out_it = std::find(outputs.begin(), outputs.end(), static_cast<int64_t>(part.id));
      const int slot = out_it == outputs.end()
                           ? -1
                           : static_cast<int>(roles.size() + std::distance(outputs.begin(), out_it));
      values[part.id] = make_part(part.length, slot);
    }
    parts.push_back(values[part.id]);
    offset = part.start + part.length;
  }
  if (offset < total) {
    parts.push_back(make_part(total - offset, -1));
  }
  synSplitParams params{syn_axis};
  builder.node(NodeSpec{"split", {values[op.inputs[0]]}, std::move(parts), params});
}

void lower_scalar_arith(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& spec,
                        uint32_t bucket, const std::vector<synTensor>& values, synTensor output) {
  const auto syn_dims = spec.synapse_sizes(bucket);
  const auto& scalar_params = std::get<FxScalar>(op.parameters);
  const bool bf16 = spec.dtype == at::kBFloat16;
  const bool wide = bf16 && (op.op == FxOp::scalar_mul || op.op == FxOp::scalar_div);
  const auto arith_dtype = wide ? at::kFloat : spec.dtype;
  auto input = values[op.inputs[0]];
  if (wide) input = emit_cast(builder, input, syn_dims, at::kBFloat16, at::kFloat);
  const bool is_int = (arith_dtype == at::kInt || arith_dtype == at::kLong);
  auto scalar = emit_constant(builder, arith_dtype, syn_dims, scalar_params.value,
                              static_cast<int64_t>(scalar_params.value), is_int);
  const bool reversed = scalar_params.reversed;
  const auto left = reversed ? scalar : input;
  const auto right = reversed ? input : scalar;
  auto result = wide ? builder.tensor(syn_type_float, syn_dims, -1) : output;
  const FxOp binary_op = op.op == FxOp::scalar_add   ? FxOp::add
                         : op.op == FxOp::scalar_sub ? FxOp::sub
                         : op.op == FxOp::scalar_mul ? FxOp::mul
                                                     : FxOp::div;
  emit_binary_pointwise(builder, binary_op, left, right, result, arith_dtype, syn_dims, syn_dims, syn_dims);
  if (wide) emit_cast(builder, result, syn_dims, at::kFloat, at::kBFloat16, output);
}

void lower_scalar_cmp(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& in_spec,
                      const TensorSpec& out_spec, uint32_t bucket,
                      const std::vector<synTensor>& values, synTensor output) {
  const auto syn_dims = in_spec.synapse_sizes(bucket);
  const auto& scalar_params = std::get<FxScalar>(op.parameters);
  const bool is_int = (in_spec.dtype == at::kInt || in_spec.dtype == at::kLong || in_spec.dtype == at::kBool);
  auto scalar = emit_constant(builder, in_spec.dtype, syn_dims, scalar_params.value,
                              static_cast<int64_t>(scalar_params.value), is_int);
  const auto left = scalar_params.reversed ? scalar : values[op.inputs[0]];
  const auto right = scalar_params.reversed ? values[op.inputs[0]] : scalar;
  const FxOp cmp_op = op.op == FxOp::scalar_eq   ? FxOp::eq
                      : op.op == FxOp::scalar_ne ? FxOp::ne
                      : op.op == FxOp::scalar_lt ? FxOp::lt
                      : op.op == FxOp::scalar_le ? FxOp::le
                      : op.op == FxOp::scalar_gt ? FxOp::gt
                                                 : FxOp::ge;
  emit_binary_pointwise(builder, cmp_op, left, right, output, in_spec.dtype,
                        syn_dims, syn_dims, out_spec.synapse_sizes(bucket));
}

void lower_binary_arith(SynapseGraphBuilder& builder, const FxNode& op, const TensorSpec& spec,
                        const std::vector<TensorSpec>& specs, uint32_t bucket,
                        const std::vector<synTensor>& values, synTensor output) {
  const auto& left_spec = specs[op.inputs[0]];
  const auto& right_spec = specs[op.inputs[1]];
  emit_binary_pointwise(builder, op.op, values[op.inputs[0]], values[op.inputs[1]], output,
                        left_spec.dtype, left_spec.synapse_sizes(bucket),
                        right_spec.synapse_sizes(bucket), spec.synapse_sizes(bucket));
}

void lower_block_fp8_linear(SynapseGraphBuilder& builder, synDeviceId device_id, const FxNode& op,
                            const std::vector<TensorSpec>& specs, uint32_t bucket,
                            const std::vector<synTensor>& values, synTensor output) {
  const auto& input_spec = specs[op.inputs[0]];
  const auto& weight_spec = specs[op.inputs[1]];
  const uint64_t groups = weight_spec.sizes[0];
  const uint64_t columns = weight_spec.sizes[1];
  const uint64_t input_width = groups * 128;
  const uint64_t lead = input_spec.dynamic() ? static_cast<uint64_t>(bucket)
                                             : static_cast<uint64_t>(input_spec.sizes[0]);
  const uint64_t token_rows = lead * (input_spec.sizes.size() == 3 ? input_spec.sizes[1] : 1ULL);
  TORCH_CHECK(token_rows > 0 && token_rows <= kMaxBucketRows,
              "GaudiRT FP8: flattened token rows outside 1..8192");
  auto local = [&](synDataType dtype, std::vector<uint64_t> dimensions, bool rmw = false) {
    return builder.tensor(dtype, dimensions, -1, -1, 0, false, {}, rmw);
  };
  if (token_rows >= 128) {
    // Hardware-budgeted single-pass 1K FP16 SRAM-bundled prefill lowering:
    // - Keep the single FP32 accumulator (c0) <= 256 MiB per (row_tile, col_tile)
    //   so wide projections (e.g. N=44032 at M=4096) split into 2048-row tiles
    //   without K-chunk accumulator spills;
    // - Chunk K-groups so each GEMM's FP16 activation operand stays <= 29 MiB,
    //   allowing MantaRayBundlizer to bundle both MME operands directly in on-chip
    //   SRAM with zero HBM prequant intermediates (P-RT-81, P-NUM-42).
    constexpr uint64_t kMaxTileColumns = 65536;
    constexpr uint64_t kMaxAccumElements = 4096ULL * 16384ULL;
    constexpr uint64_t kMaxAct1kBytes = 29ULL << 20;

    const uint64_t raw_col_tiles = (columns + kMaxTileColumns - 1) / kMaxTileColumns;
    const uint64_t tile_columns = std::min<uint64_t>(
        columns, (((columns + raw_col_tiles - 1) / raw_col_tiles + 127) / 128) * 128);
    const uint64_t column_tiles = (columns + tile_columns - 1) / tile_columns;

    uint64_t tile_rows = std::min<uint64_t>(token_rows, 4096ULL);
    if (tile_rows > 2048 && tile_rows * tile_columns > kMaxAccumElements) {
      tile_rows = 2048;
    }
    const uint64_t row_tiles = (token_rows + tile_rows - 1) / tile_rows;

    const uint64_t gc_max = std::max<uint64_t>(1, kMaxAct1kBytes / (256ULL * tile_rows));
    const uint64_t k_chunks = (groups + gc_max - 1) / gc_max;
    const uint64_t gc = (groups + k_chunks - 1) / k_chunks;
    const uint64_t g_cnt = (groups + gc - 1) / gc;

    auto input = values[op.inputs[0]];
    if (input_spec.sizes.size() == 3) {
      auto flat = local(syn_type_bf16, {input_width, token_rows});
      add_single_out_node(builder, {input}, flat, std::monostate{}, "reshape");
      input = flat;
    }
    synTensor bias = nullptr;
    if (op.inputs.size() == 4) {
      bias = values[op.inputs[3]];
      if (specs[op.inputs[3]].dtype == at::kBFloat16) {
        auto wide_bias = local(syn_type_float, {columns});
        ns_CastKernel::ParamsV3 cast{};
        cast.round_mode = CAST_ROUND_HALF_NE;
        add_single_out_node(builder, {bias}, wide_bias, cast, "cast_bf16_to_f32");
        bias = wide_bias;
      }
    }
    const synAxisParams column_axis{0}, feature_axis{1}, group_axis{2};
    int32_t tag_seq = 0;

    std::vector<synTensor> inputs, row_scales;
    inputs.reserve(row_tiles);
    row_scales.reserve(row_tiles);
    for (uint64_t r = 0; r < row_tiles; ++r) {
      const auto rows = std::min(tile_rows, token_rows - r * tile_rows);
      inputs.push_back(row_tiles == 1 ? input : local(syn_type_bf16, {input_width, rows}));
    }
    if (row_tiles > 1) builder.node(NodeSpec{"split", {input}, inputs, feature_axis});
    for (uint64_t r = 0; r < row_tiles; ++r) {
      const auto rows = std::min(tile_rows, token_rows - r * tile_rows);
      auto rs = local(syn_type_float, {1, rows});
      add_single_out_node(builder, {inputs[r]}, rs, tag_seq++, "gk_fp8_act_row_scale_f32_v1");
      row_scales.push_back(rs);
    }

    std::vector<synTensor> weights, weight_scales, blk_scales, biases;
    weights.reserve(column_tiles);
    weight_scales.reserve(column_tiles);
    blk_scales.reserve(column_tiles);
    if (bias) biases.reserve(column_tiles);
    for (uint64_t c = 0; c < column_tiles; ++c) {
      const auto width = std::min(tile_columns, columns - c * tile_columns);
      weights.push_back(column_tiles == 1 ? values[op.inputs[1]]
                                          : local(syn_type_fp8_143, {128, width, groups}));
      weight_scales.push_back(column_tiles == 1 ? values[op.inputs[2]]
                                                : local(syn_type_float, {groups, width / 128}));
      if (bias) biases.push_back(column_tiles == 1 ? bias : local(syn_type_float, {width}));
    }
    if (column_tiles > 1) {
      builder.node(NodeSpec{"split", {values[op.inputs[1]]}, weights, feature_axis});
      builder.node(NodeSpec{"split", {values[op.inputs[2]]}, weight_scales, feature_axis});
      if (bias) builder.node(NodeSpec{"split", {bias}, biases, column_axis});
    }
    for (uint64_t c = 0; c < column_tiles; ++c) {
      const auto width = std::min(tile_columns, columns - c * tile_columns);
      auto bs = local(syn_type_float, {1, width / 128});
      add_single_out_node(builder, {weight_scales[c]}, bs, tag_seq++,
                          "gk_fp8_weight_blk_scale_f32_v1");
      blk_scales.push_back(bs);
    }

    std::vector<std::vector<synTensor>> w_g(column_tiles), ws_g(column_tiles);
    for (uint64_t c = 0; c < column_tiles; ++c) {
      const auto width = std::min(tile_columns, columns - c * tile_columns);
      for (uint64_t g = 0; g < g_cnt; ++g) {
        const auto gl = std::min(gc, groups - g * gc);
        w_g[c].push_back(g_cnt == 1 ? weights[c] : local(syn_type_fp8_143, {128, width, gl}));
        ws_g[c].push_back(g_cnt == 1 ? weight_scales[c]
                                     : local(syn_type_float, {gl, width / 128}));
      }
      if (g_cnt > 1) {
        builder.node(NodeSpec{"split", {weights[c]}, w_g[c], group_axis});
        builder.node(NodeSpec{"split", {weight_scales[c]}, ws_g[c], column_axis});
      }
    }

    const auto flat_output =
        input_spec.sizes.size() == 3 ? local(syn_type_bf16, {columns, token_rows}) : output;
    const synGEMMParams gemm{false, true};
    std::vector<synTensor> row_products;
    row_products.reserve(row_tiles);
    for (uint64_t r = 0; r < row_tiles; ++r) {
      const auto rows = std::min(tile_rows, token_rows - r * tile_rows);
      std::vector<synTensor> col_products;
      col_products.reserve(column_tiles);
      for (uint64_t c = 0; c < column_tiles; ++c) {
        const auto width = std::min(tile_columns, columns - c * tile_columns);
        // Distinct non-negative scalar tag per GEMM prevents Synapse CSE from merging
        // dedicated 1-output TPC producers across tiles or K-chunks (P-RT-81).
        synTensor c0 = nullptr;
        for (uint64_t g = 0; g < g_cnt; ++g) {
          const auto gl = std::min(gc, groups - g * gc);
          const int32_t tile_tag = tag_seq++;
          const Fp8QuantActParameters qa_params{static_cast<int32_t>(g * gc * 128), tile_tag};
          auto act_1k = local(syn_type_fp16, {gl * 128, rows});
          auto w_1k = local(syn_type_fp16, {gl * 128, width});
          auto next_c0 = local(syn_type_float, {width, rows});
          add_single_out_node(builder, {inputs[r], row_scales[r]}, act_1k, qa_params,
                              "gk_fp8_quant_act_fp16_1k_v1");
          add_single_out_node(builder, {w_g[c][g], ws_g[c][g], blk_scales[c]}, w_1k, tile_tag,
                              "gk_fp8_dequant_weight_fp16_1k_v1");
          if (g == 0) {
            add_single_out_node(builder, {act_1k, w_1k}, next_c0, gemm, "gemm");
          } else {
            add_single_out_node(builder, {act_1k, w_1k, c0}, next_c0, gemm, "gemm");
          }
          c0 = next_c0;
        }

        auto tile_out = (row_tiles == 1 && column_tiles == 1)
                            ? flat_output
                            : local(syn_type_bf16, {width, rows});
        if (bias) {
          add_single_out_node(builder, {c0, row_scales[r], blk_scales[c], biases[c]}, tile_out,
                              std::monostate{}, "gk_fp8_epilogue_bias_bf16_v1");
        } else {
          add_single_out_node(builder, {c0, row_scales[r], blk_scales[c]}, tile_out,
                              std::monostate{}, "gk_fp8_epilogue_bf16_v1");
        }
        col_products.push_back(tile_out);
      }
      if (column_tiles == 1) {
        row_products.push_back(col_products[0]);
      } else {
        auto row_out = row_tiles == 1 ? flat_output : local(syn_type_bf16, {columns, rows});
        builder.node(NodeSpec{"concat", col_products, {row_out}, column_axis});
        row_products.push_back(row_out);
      }
    }
    if (row_tiles > 1) {
      builder.node(NodeSpec{"concat", row_products, {flat_output}, feature_axis});
    }
    if (input_spec.sizes.size() == 3) {
      add_single_out_node(builder, {flat_output}, output, std::monostate{}, "reshape");
    }
    return;
  }

  uint64_t rmw_limit = 0;
  synDeviceAttribute attribute = DEVICE_ATTRIBUTE_MAX_RMW_SIZE;
  TORCH_CHECK(synDeviceGetAttribute(&rmw_limit, &attribute, 1, device_id) == synSuccess,
              "GaudiRT FP8: cannot query RMW capacity");
  const uint64_t rows_fit = rmw_limit / (128 * groups * sizeof(float));
  TORCH_CHECK(rows_fit > 0, "GaudiRT FP8: a minimum tile exceeds device RMW capacity");
  const uint64_t tile_rows = std::min<uint64_t>(token_rows, std::bit_floor(rows_fit));
  const uint64_t tile_columns =
      std::min<uint64_t>(columns, (rmw_limit / (tile_rows * groups * sizeof(float)) / 128) * 128);
  TORCH_CHECK(tile_columns >= 128, "GaudiRT FP8: invalid device tile capacity");
  const uint64_t row_tiles = (token_rows + tile_rows - 1) / tile_rows;
  const uint64_t column_tiles = (columns + tile_columns - 1) / tile_columns;
  auto input = values[op.inputs[0]];
  if (input_spec.sizes.size() == 3) {
    auto flat = local(syn_type_bf16, {input_width, token_rows});
    add_single_out_node(builder, {input}, flat, std::monostate{}, "reshape");
    input = flat;
  }
  auto bias = op.inputs.size() == 4 ? values[op.inputs[3]] : local(syn_type_float, {columns});
  if (op.inputs.size() == 3) {
    ns_ConstantKernel::ParamsV3 zero{};
    zero.constant.f = 0.f;
    add_single_out_node(builder, {}, bias, zero, "constant_f32");
  } else if (specs[op.inputs[3]].dtype == at::kBFloat16) {
    auto wide_bias = local(syn_type_float, {columns});
    ns_CastKernel::ParamsV3 cast{};
    cast.round_mode = CAST_ROUND_HALF_NE;
    add_single_out_node(builder, {bias}, wide_bias, cast, "cast_bf16_to_f32");
    bias = wide_bias;
  }
  auto quantized = local(syn_type_fp8_143, {128, token_rows, groups});
  auto activation_scales = local(syn_type_float, {1, token_rows, groups});
  builder.node(NodeSpec{"gk_fp8_block_quant_bf16_v1", {input}, {quantized, activation_scales}, {}});
  std::vector<synTensor> weights, weight_scales, biases, activations, scales, result_rows;
  weights.reserve(column_tiles);
  weight_scales.reserve(column_tiles);
  biases.reserve(column_tiles);
  for (uint64_t i = 0; i < column_tiles; ++i) {
    const auto width = std::min(tile_columns, columns - i * tile_columns);
    weights.push_back(column_tiles == 1 ? values[op.inputs[1]]
                                        : local(syn_type_fp8_143, {128, width, groups}));
    weight_scales.push_back(column_tiles == 1 ? values[op.inputs[2]]
                                              : local(syn_type_float, {groups, width / 128}));
    biases.push_back(column_tiles == 1 ? bias : local(syn_type_float, {width}));
  }
  const synAxisParams feature_axis{1}, column_axis{0};
  if (column_tiles > 1) {
    builder.node(NodeSpec{"split", {values[op.inputs[1]]}, weights, feature_axis});
    builder.node(NodeSpec{"split", {values[op.inputs[2]]}, weight_scales, feature_axis});
    builder.node(NodeSpec{"split", {bias}, biases, column_axis});
  }
  const auto flat_output =
      input_spec.sizes.size() == 3 ? local(syn_type_bf16, {columns, token_rows}) : output;
  for (uint64_t r = 0; r < row_tiles; ++r) {
    const auto height = std::min(tile_rows, token_rows - r * tile_rows);
    activations.push_back(row_tiles == 1 ? quantized : local(syn_type_fp8_143, {128, height, groups}));
    scales.push_back(row_tiles == 1 ? activation_scales : local(syn_type_float, {1, height, groups}));
    result_rows.push_back(row_tiles == 1 ? flat_output : local(syn_type_bf16, {columns, height}));
  }
  if (row_tiles > 1) {
    builder.node(NodeSpec{"split", {quantized}, activations, feature_axis});
    builder.node(NodeSpec{"split", {activation_scales}, scales, feature_axis});
  }
  std::vector<std::vector<synTensor>> products(row_tiles);
  const synGEMMParams gemm{false, true};
  for (uint64_t i = 0; i < column_tiles; ++i) {
    const auto width = std::min(tile_columns, columns - i * tile_columns);
    for (uint64_t r = 0; r < row_tiles; ++r) {
      const auto height = std::min(tile_rows, token_rows - r * tile_rows);
      auto result = column_tiles == 1 ? result_rows[r] : local(syn_type_bf16, {width, height});
      products[r].push_back(result);
      auto partial = local(syn_type_float, {width, height, groups}, true);
      add_single_out_node(builder, {activations[r], weights[i]}, partial, gemm, "batch_gemm");
      add_single_out_node(builder, {partial, scales[r], weight_scales[i], biases[i]}, result,
                          std::monostate{}, "gk_fp8_block_reduce_bf16_v1");
    }
  }
  if (column_tiles > 1) {
    for (uint64_t r = 0; r < row_tiles; ++r) {
      builder.node(NodeSpec{"concat", products[r], {result_rows[r]}, column_axis});
    }
  }
  if (row_tiles > 1) builder.node(NodeSpec{"concat", result_rows, {flat_output}, feature_axis});
  if (input_spec.sizes.size() == 3) {
    add_single_out_node(builder, {flat_output}, output, std::monostate{}, "reshape");
  }
}

void lower_fp8_linear(SynapseGraphBuilder& builder, synDeviceId /*device_id*/, const FxNode& op,
                      const std::vector<TensorSpec>& specs, uint32_t bucket,
                      const std::vector<synTensor>& values, synTensor output) {
  const auto& input_spec = specs[op.inputs[0]];
  const auto& weight_spec = specs[op.inputs[1]];
  const uint64_t columns = weight_spec.sizes[0];
  const uint64_t input_width = weight_spec.sizes[1];
  const uint64_t lead = input_spec.dynamic() ? static_cast<uint64_t>(bucket)
                                             : static_cast<uint64_t>(input_spec.sizes[0]);
  const uint64_t token_rows = lead * (input_spec.sizes.size() == 3 ? input_spec.sizes[1] : 1ULL);
  TORCH_CHECK(token_rows > 0 && token_rows <= static_cast<uint64_t>(INT_MAX),
              "GaudiRT FP8: invalid flattened token rows");
  auto local = [&](synDataType dtype, std::vector<uint64_t> dimensions) {
    return builder.tensor(dtype, dimensions, -1);
  };
  auto input = values[op.inputs[0]];
  if (input_spec.sizes.size() == 3) {
    auto flat = local(syn_type_bf16, {input_width, token_rows});
    add_single_out_node(builder, {input}, flat, std::monostate{}, "reshape");
    input = flat;
  }

  // Zero-workspace 800-TFLOP/s SRAM-bundled FP8 linear:
  // 1) 24-core single-pass gk_fp8_row_quant_bf16_v1 (max_val=224.0f = 448/2,
  //    exact OCP E4M3 mantissa parity and full Gaudi2 IEEE-FP8 safety);
  // 2) single un-tiled native FP8 gemm -> BF16 (FP32 internal accumulation);
  // 3) 24-core coarsened 256x8 SRAM-bundlable row*col scale (+ optional bias).
  auto quantized = local(syn_type_fp8_143, {input_width, token_rows});
  auto activation_scales = local(syn_type_float, {64, token_rows});
  const float kOcpHalfMax = 224.0f;
  builder.node(NodeSpec{"gk_fp8_row_quant_bf16_v1",
                        {input},
                        {quantized, activation_scales},
                        pack_node_params(kOcpHalfMax)});

  auto raw_out = local(syn_type_bf16, {columns, token_rows});
  const synGEMMParams gemm{false, true};
  add_single_out_node(builder, {quantized, values[op.inputs[1]]}, raw_out, gemm, "gemm");

  const auto flat_output =
      input_spec.sizes.size() == 3 ? local(syn_type_bf16, {columns, token_rows}) : output;
  if (op.inputs.size() == 4) {
    auto bias = values[op.inputs[3]];
    if (specs[op.inputs[3]].dtype == at::kBFloat16) {
      auto wide_bias = local(syn_type_float, {columns});
      ns_CastKernel::ParamsV3 cast{};
      cast.round_mode = CAST_ROUND_HALF_NE;
      add_single_out_node(builder, {bias}, wide_bias, cast, "cast_bf16_to_f32");
      bias = wide_bias;
    }
    add_single_out_node(builder, {raw_out, activation_scales, values[op.inputs[2]], bias},
                        flat_output, std::monostate{}, "gk_fp8_row_col_scale_bias_bf16_v1");
  } else {
    add_single_out_node(builder, {raw_out, activation_scales, values[op.inputs[2]]},
                        flat_output, std::monostate{}, "gk_fp8_row_col_scale_bf16_v1");
  }
  if (input_spec.sizes.size() == 3) {
    add_single_out_node(builder, {flat_output}, output, std::monostate{}, "reshape");
  }
}

void emit_rms_norm_gated(SynapseGraphBuilder& builder, synTensor x, synTensor gate,
                         synTensor weight, synTensor out, float epsilon,
                         int32_t gate_mode, int32_t norm_before_gate, bool gamma_f32) {
  RmsNormGatedParams params{epsilon, gate_mode, norm_before_gate};
  const char* guid = gamma_f32 ? "gk_rms_norm_gated_w32_bf16_v1" : "gk_rms_norm_gated_bf16_v1";
  builder.node(NodeSpec{guid, {x, gate, weight}, {out}, pack_node_params(params)});
}

void emit_mxfp4_dequant(SynapseGraphBuilder& builder, synTensor packed_w,
                        synTensor scales, synTensor dst_bf16) {
  builder.node(NodeSpec{"gk_mxfp4_dequant_bf16_v1", {packed_w, scales}, {dst_bf16}, {}});
}

void lower_rms_norm_gated(SynapseGraphBuilder& builder, const FxNode& op,
                          const std::vector<TensorSpec>& specs, uint32_t bucket,
                          const std::vector<synTensor>& values, synTensor output) {
  const auto& rng = std::get<FxRmsNormGated>(op.parameters);
  const auto syn_dims = specs[op.inputs[0]].synapse_sizes(bucket);
  const bool gamma_f32 = (specs[op.inputs[2]].dtype == at::kFloat);
  synTensor x = values[op.inputs[0]];
  synTensor gate = values[op.inputs[1]];
  synTensor weight = values[op.inputs[2]];
  if (syn_dims.size() == 2) {
    emit_rms_norm_gated(builder, x, gate, weight, output, rng.epsilon,
                        rng.gate_mode, rng.norm_before_gate, gamma_f32);
    return;
  }
  const auto flat_dims = flatten_2d_syn_dims(syn_dims);
  auto flat_x = builder.tensor(syn_type_bf16, flat_dims, -1);
  auto flat_gate = builder.tensor(syn_type_bf16, flat_dims, -1);
  auto flat_out = builder.tensor(syn_type_bf16, flat_dims, -1);
  add_single_out_node(builder, {x}, flat_x, std::monostate{}, "reshape");
  add_single_out_node(builder, {gate}, flat_gate, std::monostate{}, "reshape");
  emit_rms_norm_gated(builder, flat_x, flat_gate, weight, flat_out, rng.epsilon,
                      rng.gate_mode, rng.norm_before_gate, gamma_f32);
  add_single_out_node(builder, {flat_out}, output, std::monostate{}, "reshape");
}

void lower_mxfp4_linear(SynapseGraphBuilder& builder, const FxNode& op,
                        const std::vector<TensorSpec>& specs, uint32_t bucket,
                        const std::vector<synTensor>& values, synTensor output) {
  const auto in_syn = specs[op.inputs[0]].synapse_sizes(bucket);
  const auto flat_in = flatten_2d_syn_dims(in_syn);
  const uint64_t k_dim = flat_in[0];
  const uint64_t rows = flat_in[1];
  const uint64_t n_dim = static_cast<uint64_t>(specs[op.inputs[1]].sizes[0]);
  const std::vector<uint64_t> flat_out{n_dim, rows};

  synTensor act = values[op.inputs[0]];
  if (in_syn.size() != 2) {
    auto flat_x = builder.tensor(syn_type_bf16, flat_in, -1);
    add_single_out_node(builder, {act}, flat_x, std::monostate{}, "reshape");
    act = flat_x;
  }
  auto w_bf16 = builder.tensor(syn_type_bf16, {k_dim, n_dim}, -1);
  emit_mxfp4_dequant(builder, values[op.inputs[1]], values[op.inputs[2]], w_bf16);

  if (op.inputs.size() == 3) {
    auto gemm_out = (in_syn.size() == 2) ? output : builder.tensor(syn_type_bf16, flat_out, -1);
    add_single_out_node(builder, {act, w_bf16}, gemm_out, synGEMMParams{false, true}, "gemm");
    if (in_syn.size() != 2) {
      add_single_out_node(builder, {gemm_out}, output, std::monostate{}, "reshape");
    }
    return;
  }

  auto gemm_f32 = builder.tensor(syn_type_float, flat_out, -1);
  add_single_out_node(builder, {act, w_bf16}, gemm_f32, synGEMMParams{false, true}, "gemm");
  synTensor bias = values[op.inputs[3]];
  if (specs[op.inputs[3]].dtype == at::kBFloat16) {
    auto wide_bias = builder.tensor(syn_type_float, {n_dim}, -1);
    bias = emit_cast(builder, bias, {n_dim}, at::kBFloat16, at::kFloat, wide_bias);
  }
  auto bias_b = emit_broadcast_to(builder, bias, syn_type_float, {n_dim}, flat_out);
  auto sum_f32 = builder.tensor(syn_type_float, flat_out, -1);
  add_single_out_node(builder, {gemm_f32, bias_b}, sum_f32, std::monostate{}, "add_fwd_f32");
  auto final_bf16 = (in_syn.size() == 2) ? output : builder.tensor(syn_type_bf16, flat_out, -1);
  emit_cast(builder, sum_f32, flat_out, at::kFloat, at::kBFloat16, final_bf16);
  if (in_syn.size() != 2) {
    add_single_out_node(builder, {final_bf16}, output, std::monostate{}, "reshape");
  }
}

void emit_moe_router_topk(SynapseGraphBuilder& builder, synTensor logits, synTensor bias_f32,
                          synTensor out_weights, synTensor out_ids, bool is_bf16,
                          int32_t top_k, int32_t scoring_mode, int32_t renormalize,
                          int32_t has_bias, float routed_scale) {
  RouterTopkParams params{top_k, scoring_mode, renormalize, has_bias, routed_scale};
  const char* guid = is_bf16 ? "gk_moe_router_topk_bf16_v2" : "gk_moe_router_topk_f32_v2";
  builder.node(NodeSpec{guid, {logits, bias_f32}, {out_weights, out_ids}, pack_node_params(params)});
}

namespace {

struct MoeGroupPairsParams {
  int32_t local_begin;
  int32_t local_experts;
};

struct MoeStripePrepParams {
  int32_t local_begin;
  int32_t local_experts;
  int32_t num_stripes;
};

struct MoeTilePlanParams {
  int32_t local_experts;
  int32_t p_cap;
  int32_t num_stripes;
  int32_t n_tiles;
};

struct MoeTableParams {
  int32_t local_begin;
  int32_t local_experts;
  int32_t p_cap;
  int32_t num_stripes;
  int32_t n_tiles;
};

struct CausalConv1dUpdateParams {
  int32_t has_bias;
  int32_t apply_silu;
  int32_t pad_slot_id;
};

struct CausalConv1dFnParams {
  int32_t batch_size;
  int32_t has_bias;
  int32_t apply_silu;
  int32_t pad_slot_id;
};

struct GdnRecurrentParams {
  int32_t batch_size;
  int32_t fuse_gating;
  int32_t pad_slot_id;
  float q_scale;
};

struct KdaRecurrentParams {
  int32_t batch_size;
  int32_t fuse_gating;
  int32_t pad_slot_id;
  float q_scale;
  float lower_bound;
};

struct MoeStreamUpParams {
  int32_t act_mode;
  float clamp_limit;
};

struct GdnWyPrepParams {
  int32_t batch_size;
  int32_t fuse_gating;
  int32_t pad_slot_id;
  int32_t num_slots;
  float q_scale;
};

struct GdnWyScanParams {
  int32_t batch_size;
  int32_t pad_slot_id;
  int32_t n_chunks;
};

const char* moe_up_guid(int64_t quant_mode) {
  return (quant_mode == 0) ? "gk_moe_stream_up_act_bf16_v1" : "gk_moe_stream_up_act_fp8_v1";
}

const char* moe_down_guid(int64_t quant_mode) {
  return (quant_mode == 0) ? "gk_moe_stream_down_acc_bf16_v1" : "gk_moe_stream_down_acc_fp8_v1";
}

}  // namespace

void emit_fused_moe_subgraph(SynapseGraphBuilder& builder,
                             synTensor x,
                             synTensor w13,
                             synTensor s13,
                             synTensor w2,
                             synTensor s2,
                             synTensor topk_ids,
                             synTensor topk_w,
                             synTensor out,
                             uint64_t t_bucket,
                             uint64_t hidden,
                             uint64_t inter,
                             uint64_t local_experts,
                             uint64_t top_k,
                             int64_t quant_mode,
                             int64_t act_mode,
                             int32_t local_begin,
                             int64_t ep_size,
                             synTensor row_count,
                             synTensor mxfp4_lut,
                             float clamp_limit,
                             synTensor up_col_exp,
                             synTensor down_col_exp) {
  synTensor eff_ids = topk_ids;
  if (row_count != nullptr) {
    auto row_idx = builder.tensor(syn_type_int32, {t_bucket}, -1);
    ns_RangeKernel::Params rp{};
    rp.start.i = 0;
    rp.limit.i = static_cast<int32_t>(t_bucket);
    rp.delta.i = 1;
    builder.node(NodeSpec{"range_i32", {}, {row_idx}, rp});
    auto rc_b = emit_broadcast_to(builder, row_count, syn_type_int32, {1ULL}, {t_bucket});
    auto valid_1d = builder.tensor(syn_type_uint8, {t_bucket}, -1);
    builder.node(NodeSpec{"less_fwd_i32", {row_idx, rc_b}, {valid_1d}, {}});
    auto valid_r = builder.tensor(syn_type_uint8, {1ULL, t_bucket}, -1);
    auto valid_2d = builder.tensor(syn_type_uint8, {top_k, t_bucket}, -1);
    builder.node(NodeSpec{"reshape", {valid_1d}, {valid_r}, {}});
    builder.node(NodeSpec{"broadcast", {valid_r}, {valid_2d}, {}});
    auto neg_one = emit_constant(builder, at::kInt, {top_k, t_bucket}, 0.f, -1, true);
    eff_ids = builder.tensor(syn_type_int32, {top_k, t_bucket}, -1);
    builder.node(NodeSpec{"where_fwd_i32", {valid_2d, topk_ids, neg_one}, {eff_ids}, {}});
  }

  const uint64_t u_ep = static_cast<uint64_t>(std::max<int64_t>(1, ep_size));
  const int32_t act_i32 = static_cast<int32_t>(act_mode);

  // Unified single source of truth for MXFP4 MoE (shared with Step):
  // register-only LUT_256 TPC streaming (max_cnt=4) below crossover and
  // bit-exact lossless MXFP4->FP8 3D SRAM-MME at/above (G*K)/E_total >= 1.5.
  if (quant_mode == 2) {
    const uint64_t total_experts = local_experts * u_ep;
    RoutedExpertsShape es{};
    es.tokens = t_bucket;
    es.hidden = hidden;
    es.inter = inter;
    es.top_k = top_k;
    es.local_begin = static_cast<uint64_t>(local_begin);
    es.local_count = local_experts;
    es.act_mode = (act_i32 == 0 && clamp_limit > 0.0f) ? 3 : act_i32;
    es.clamp_limit = clamp_limit;
    es.pre_weight = false;
    es.out_f32 = false;
    es.use_mme_3d = select_mxfp4_mme_3d(t_bucket, top_k, total_experts, hidden, inter);
    TORCH_CHECK(mxfp4_lut != nullptr, "GaudiRT fused_moe: MXFP4 requires hardware LUT_256 tensor");
    es.p_cap = select_mxfp4_p_cap(t_bucket);
    RoutedExpertTables tables{w13, s13, w2, s2, mxfp4_lut, up_col_exp, down_col_exp};
    emit_routed_experts(builder, es, x, eff_ids, topk_w, tables, out);
    return;
  }

  TORCH_CHECK(quant_mode == 0 || quant_mode == 1,
              "GaudiRT fused_moe: unsupported quant_mode=", quant_mode);

  const uint64_t expected_local_pairs = (t_bucket * top_k + u_ep - 1ULL) / u_ep;
  const uint64_t total_pairs = t_bucket * top_k;
  // First-principles crossover: keep TPC streaming whenever average local hits
  // per expert < 1.0 (or expected_local_pairs <= 64), avoiding 64x MME padding
  // on sparse high-expert-count MoE (e.g. 256E/card at B=16/32).
  const bool use_stream = (t_bucket <= 32ULL) && (total_pairs <= 512ULL) &&
                          (expected_local_pairs <= 64ULL || expected_local_pairs < local_experts) &&
                          (hidden <= 16384ULL) && (inter <= 16384ULL);

  const uint64_t i_pad = ((inter + 63ULL) / 64ULL) * 64ULL;
  const uint64_t h_pad = ((hidden + 63ULL) / 64ULL) * 64ULL;
  const int32_t inter_i32 = static_cast<int32_t>(inter);

  if (use_stream) {
    const uint64_t max_pairs = top_k * t_bucket;
    const uint64_t max_groups = max_pairs;
    const uint64_t scratch_len = local_experts + 3ULL * max_pairs;

    auto scratch = builder.tensor(syn_type_int32, {scratch_len}, -1);
    auto group_meta = builder.tensor(syn_type_int32, {64ULL, max_groups}, -1);
    auto pair_map = builder.tensor(syn_type_int32, {top_k, t_bucket}, -1);

    if (quant_mode == 0) {
      if (!s13) s13 = emit_constant(builder, at::kFloat, {1ULL}, 1.0f, 0, false);
      if (!s2) s2 = emit_constant(builder, at::kFloat, {1ULL}, 1.0f, 0, false);
    }
    auto x_f32 = emit_cast(builder, x, {hidden, t_bucket}, at::kBFloat16, at::kFloat);
    auto inter_act = builder.tensor(syn_type_float, {i_pad, max_groups * 4ULL}, -1);
    auto pair_out = builder.tensor(syn_type_float, {h_pad, max_groups * 4ULL}, -1);

    MoeGroupPairsParams gp{local_begin, static_cast<int32_t>(local_experts)};
    builder.node(NodeSpec{"gk_moe_group_pairs_i32_v1",
                          {eff_ids},
                          {scratch, group_meta, pair_map},
                          pack_node_params(gp)});
    MoeStreamUpParams up_p{act_i32, clamp_limit};
    builder.node(NodeSpec{moe_up_guid(quant_mode),
                          {x_f32, w13, s13, group_meta},
                          {inter_act},
                          pack_node_params(up_p)});
    builder.node(NodeSpec{moe_down_guid(quant_mode),
                          {inter_act, w2, s2, group_meta, topk_w},
                          {pair_out},
                          inter_i32});
    builder.node(NodeSpec{"gk_moe_group_acc_bf16_v1", {pair_out, pair_map}, {out}, {}});
    return;
  }

  const uint64_t raw_cap = (t_bucket >= 4096ULL)   ? 512ULL
                           : (t_bucket >= 1024ULL) ? 256ULL
                                                   : 64ULL;
  const uint64_t t_aligned = ((t_bucket + 63ULL) / 64ULL) * 64ULL;
  const uint64_t p_cap = std::max<uint64_t>(64ULL, std::min<uint64_t>(t_aligned, raw_cap));
  const uint64_t max_pairs = std::min<uint64_t>(top_k, local_experts) * t_bucket;
  const uint64_t active_max = std::min<uint64_t>(local_experts, max_pairs);
  const uint64_t n_tiles =
      std::max<uint64_t>(1ULL, active_max + ((max_pairs - active_max) / p_cap));
  const uint64_t nt_pad64 = ((n_tiles + 63ULL) / 64ULL) * 64ULL;
  const uint64_t num_stripes =
      std::min<uint64_t>(24ULL, std::max<uint64_t>(1ULL, (t_bucket + 63ULL) / 64ULL));
  const uint64_t e_pad64 = ((local_experts + 1ULL + 63ULL) / 64ULL) * 64ULL;
  const uint64_t total_mme = n_tiles * p_cap;
  const uint64_t n13 = 2ULL * inter;

  auto stripe_counts = builder.tensor(syn_type_int32, {e_pad64, num_stripes}, -1);
  auto expert_tile_base = builder.tensor(syn_type_int32, {e_pad64}, -1);
  auto tile_experts = builder.tensor(syn_type_int32, {nt_pad64}, -1);
  auto pack_idx = builder.tensor(syn_type_int32, {total_mme}, -1);
  auto src_rows = builder.tensor(syn_type_int32, {top_k, t_bucket}, -1);

  MoeStripePrepParams spp{local_begin, static_cast<int32_t>(local_experts),
                          static_cast<int32_t>(num_stripes)};
  MoeTilePlanParams tpp{static_cast<int32_t>(local_experts), static_cast<int32_t>(p_cap),
                        static_cast<int32_t>(num_stripes), static_cast<int32_t>(n_tiles)};
  MoeTableParams mtp{local_begin, static_cast<int32_t>(local_experts),
                     static_cast<int32_t>(p_cap), static_cast<int32_t>(num_stripes),
                     static_cast<int32_t>(n_tiles)};

  builder.node(NodeSpec{"gk_moe_stripe_prepare_i32_v1",
                        {eff_ids},
                        {stripe_counts},
                        pack_node_params(spp)});
  builder.node(NodeSpec{"gk_moe_tile_plan_i32_v1",
                        {stripe_counts},
                        {expert_tile_base, tile_experts},
                        pack_node_params(tpp)});
  builder.node(NodeSpec{"gk_moe_build_tables_i32_v1",
                        {eff_ids, stripe_counts, expert_tile_base},
                        {pack_idx, src_rows},
                        pack_node_params(mtp)});

  // Single continuous 3D MME pipeline across all n_tiles: gk_*_gather/dequant_3d maps dim 2 with
  // granularity 1, and w13_bf16 / w2_bf16 have non-overlapping lifetimes so MantaRayBundlizer
  // double-buffers expert weight tiles in 48 MiB SRAM without TPC contention or split/concat.
  ns_GatherKernel::ParamsV2 gather{};
  gather.axis = 1;
  gather.batchDims = 0;

  auto x_2d = builder.tensor(syn_type_bf16, {hidden, total_mme}, -1);
  auto x_3d = builder.tensor(syn_type_bf16, {hidden, p_cap, n_tiles}, -1);
  builder.node(NodeSpec{"gather_fwd_bf16", {x, pack_idx}, {x_2d}, gather});
  builder.node(NodeSpec{"reshape", {x_2d}, {x_3d}, {}});

  // Keep every 3D BF16 weight/activation tensor below Synapse's ~4 GiB
  // MantaRayBundlizer SRAM-slicing cliff so each chunk stays in 48 MiB SRAM.
  const uint64_t bytes_per_tile =
      std::max(std::max(n13 * hidden, hidden * inter) * 2ULL, p_cap * n13 * 2ULL);
  const uint64_t max_chunk_tiles =
      std::max<uint64_t>(1ULL, (2800ULL << 20) / std::max<uint64_t>(bytes_per_tile, 1ULL));
  const uint64_t num_chunks = (n_tiles + max_chunk_tiles - 1ULL) / max_chunk_tiles;

  std::vector<synTensor> x_chunks;
  x_chunks.reserve(num_chunks);
  if (num_chunks == 1) {
    x_chunks.push_back(x_3d);
  } else {
    for (uint64_t c = 0; c < num_chunks; ++c) {
      const uint64_t eb = std::min(max_chunk_tiles, n_tiles - c * max_chunk_tiles);
      x_chunks.push_back(builder.tensor(syn_type_bf16, {hidden, p_cap, eb}, -1));
    }
    builder.node(NodeSpec{"split", {x_3d}, x_chunks, synSplitParams{2}});
  }

  std::vector<synTensor> mo_chunks;
  mo_chunks.reserve(num_chunks);
  for (uint64_t c = 0; c < num_chunks; ++c) {
    const uint64_t off = c * max_chunk_tiles;
    const uint64_t eb = std::min(max_chunk_tiles, n_tiles - off);
    const uint64_t chunk_mme = eb * p_cap;
    const int32_t tile_off = static_cast<int32_t>(off);

    auto w13_bf16 = builder.tensor(syn_type_bf16, {n13, hidden, eb}, -1);
    if (quant_mode == 0) {
      builder.node(NodeSpec{"gk_bf16_gather_3d_v1", {w13, tile_experts}, {w13_bf16}, tile_off});
    } else {
      builder.node(NodeSpec{"gk_fp8_gather_dequant_bf16_v1",
                            {w13, s13, tile_experts},
                            {w13_bf16},
                            tile_off});
    }

    auto h13_3d = builder.tensor(syn_type_bf16, {n13, p_cap, eb}, -1);
    auto act_3d = builder.tensor(syn_type_bf16, {inter, p_cap, eb}, -1);
    builder.node(NodeSpec{"batch_gemm", {x_chunks[c], w13_bf16}, {h13_3d}, synGEMMParams{false, false}});
    if (act_mode == 4) {
      // Native 3D gk_swiglu_oai_bf16_v1 preserves dim-2 (eb) 1:1 granularity so
      // Synapse MantaRayBundlizer keeps w13/h13/act/w2 resident in 48 MiB SRAM
      // without flattening through 2D reshapes.
      struct SwigluOaiParams {
        float alpha;
        float limit;
        float up_bias;
      } op_p{1.702f, clamp_limit, 1.0f};
      builder.node(NodeSpec{"gk_swiglu_oai_bf16_v1", {h13_3d}, {act_3d}, pack_node_params(op_p)});
    } else {
      auto h13_2d = builder.tensor(syn_type_bf16, {n13, chunk_mme}, -1);
      auto act_2d = builder.tensor(syn_type_bf16, {inter, chunk_mme}, -1);
      builder.node(NodeSpec{"reshape", {h13_3d}, {h13_2d}, {}});
      if (act_mode == 0 && clamp_limit > 0.0f && (inter % 128ULL == 0ULL)) {
        builder.node(NodeSpec{"gk_swiglu_clamp_bf16_v1", {h13_2d}, {act_2d}, clamp_limit});
      } else {
        synTensor act_in = h13_2d;
        if (clamp_limit > 0.0f) {
          auto g_2d = builder.tensor(syn_type_bf16, {inter, chunk_mme}, -1);
          auto u_2d = builder.tensor(syn_type_bf16, {inter, chunk_mme}, -1);
          builder.node(NodeSpec{"split", {h13_2d}, {g_2d, u_2d}, synSplitParams{0}});
          auto hi_c = emit_constant(builder, at::kBFloat16, {1ULL, 1ULL}, clamp_limit, 0, false);
          auto lo_c = emit_constant(builder, at::kBFloat16, {1ULL, 1ULL}, -clamp_limit, 0, false);
          auto g_cl = builder.tensor(syn_type_bf16, {inter, chunk_mme}, -1);
          auto u_hi = builder.tensor(syn_type_bf16, {inter, chunk_mme}, -1);
          auto u_cl = builder.tensor(syn_type_bf16, {inter, chunk_mme}, -1);
          builder.node(NodeSpec{"min_fwd_bf16", {g_2d, hi_c}, {g_cl}, {}});
          builder.node(NodeSpec{"min_fwd_bf16", {u_2d, hi_c}, {u_hi}, {}});
          builder.node(NodeSpec{"max_fwd_bf16", {u_hi, lo_c}, {u_cl}, {}});
          act_in = builder.tensor(syn_type_bf16, {n13, chunk_mme}, -1);
          builder.node(NodeSpec{"concat", {g_cl, u_cl}, {act_in}, synConcatenateParams{0}});
        }
        if (act_mode == 0) {
          builder.node(NodeSpec{"gk_silu_and_mul_bf16_v1", {act_in}, {act_2d}, {}});
        } else {
          const int32_t approx = (act_mode == 2) ? 1 : 0;
          builder.node(NodeSpec{"gk_gelu_and_mul_bf16_v1", {act_in}, {act_2d}, approx});
        }
      }
      builder.node(NodeSpec{"reshape", {act_2d}, {act_3d}, {}});
    }

    auto w2_bf16 = builder.tensor(syn_type_bf16, {hidden, inter, eb}, -1);
    if (quant_mode == 0) {
      builder.node(NodeSpec{"gk_bf16_gather_3d_v1", {w2, tile_experts}, {w2_bf16}, tile_off});
    } else {
      builder.node(NodeSpec{"gk_fp8_gather_dequant_bf16_v1",
                            {w2, s2, tile_experts},
                            {w2_bf16},
                            tile_off});
    }

    auto mme_out_3d = builder.tensor(syn_type_bf16, {hidden, p_cap, eb}, -1);
    builder.node(NodeSpec{"batch_gemm", {act_3d, w2_bf16}, {mme_out_3d}, synGEMMParams{false, false}});
    mo_chunks.push_back(mme_out_3d);
  }

  synTensor mme_out_3d_all = mo_chunks[0];
  if (num_chunks > 1) {
    mme_out_3d_all = builder.tensor(syn_type_bf16, {hidden, p_cap, n_tiles}, -1);
    builder.node(NodeSpec{"concat", mo_chunks, {mme_out_3d_all}, synConcatenateParams{2}});
  }
  auto mme_out_2d = builder.tensor(syn_type_bf16, {hidden, total_mme}, -1);
  builder.node(NodeSpec{"reshape", {mme_out_3d_all}, {mme_out_2d}, {}});
  builder.node(NodeSpec{"gk_moe_final_acc_bf16_v1",
                        {mme_out_2d, src_rows, topk_w},
                        {out},
                        static_cast<int32_t>(total_mme)});
}

void emit_gdn_recurrence_subgraph(SynapseGraphBuilder& builder,
                                  synTensor q,
                                  synTensor kk,
                                  synTensor vv,
                                  synTensor a_g_in,
                                  bool a_bf16,
                                  synTensor b_beta_in,
                                  bool b_bf16,
                                  synTensor a_log,
                                  synTensor dt_b,
                                  synTensor qsl,
                                  synTensor c_idx,
                                  synTensor has_init,
                                  synTensor ssm_in,
                                  synTensor ssm_out,
                                  synTensor out,
                                  uint64_t t_bucket,
                                  uint64_t b_alloc,
                                  int32_t batch_size,
                                  uint64_t hv,
                                  uint64_t k,
                                  uint64_t v,
                                  uint64_t ssm_slots,
                                  int32_t pad_slot_id,
                                  bool is_decode,
                                  bool state_bf16,
                                  bool fuse_gating,
                                  float q_scale,
                                  bool force_wy_eligible,
                                  bool is_kda,
                                  float gate_lower_bound) {
  ns_CastKernel::ParamsV3 cast{};
  cast.round_mode = CAST_ROUND_HALF_NE;
  synTensor b_beta = b_beta_in;
  if (b_bf16) {
    b_beta = builder.tensor(syn_type_float, {hv, t_bucket}, -1);
    builder.node(NodeSpec{"cast_bf16_to_f32", {b_beta_in}, {b_beta}, cast});
  }

  if (is_kda) {
    synTensor a_g = a_g_in;
    if (!a_bf16) {
      a_g = builder.tensor(syn_type_bf16, {k, hv, t_bucket}, -1);
      builder.node(NodeSpec{"cast_f32_to_bf16", {a_g_in}, {a_g}, cast});
    }
    KdaRecurrentParams params{batch_size, fuse_gating ? 1 : 0, pad_slot_id, q_scale,
                              gate_lower_bound};
    const char* guid = state_bf16 ? "gk_kda_recurrent_bf16_v1" : "gk_kda_recurrent_f32_v1";
    builder.node(NodeSpec{guid,
                          {q, kk, vv, a_g, b_beta, a_log, dt_b, qsl, c_idx, has_init, ssm_in},
                          {ssm_out, out},
                          pack_node_params(params)});
    return;
  }

  synTensor a_g = a_g_in;
  if (a_bf16) {
    a_g = builder.tensor(syn_type_float, {hv, t_bucket}, -1);
    builder.node(NodeSpec{"cast_bf16_to_f32", {a_g_in}, {a_g}, cast});
  }

  const bool use_wy =
      !is_decode && (t_bucket >= 64ULL) && ((t_bucket % 64ULL) == 0ULL) &&
      (force_wy_eligible || t_bucket >= 4ULL * b_alloc);
  if (use_wy) {
    const uint64_t n_chunks = t_bucket / 64ULL;
    const uint64_t b_c = n_chunks * hv;
    auto q_bf16 = builder.tensor(syn_type_bf16, {k, 64ULL, b_c}, -1);
    auto k_bf16 = builder.tensor(syn_type_bf16, {k, 64ULL, b_c}, -1);
    auto v_bf16 = builder.tensor(syn_type_bf16, {v, 64ULL, b_c}, -1);
    auto q_gamma = builder.tensor(syn_type_float, {k, 64ULL, b_c}, -1);
    auto k_tilde = builder.tensor(syn_type_float, {k, 64ULL, b_c}, -1);
    auto gate_meta = builder.tensor(syn_type_float, {64ULL, 4ULL, b_c}, -1);
    auto seq_meta = builder.tensor(syn_type_int32, {64ULL, 2ULL, b_c}, -1);

    GdnWyPrepParams prep_p{batch_size, fuse_gating ? 1 : 0, pad_slot_id,
                           static_cast<int32_t>(ssm_slots), q_scale};
    builder.node(NodeSpec{"gk_gdn_wy_prep_v1",
                          {q, kk, vv, a_g, b_beta, a_log, dt_b, qsl, c_idx},
                          {q_bf16, k_bf16, v_bf16, q_gamma, k_tilde, gate_meta, seq_meta},
                          pack_node_params(prep_p)});

    auto kkt_f32 = builder.tensor(syn_type_float, {64ULL, 64ULL, b_c}, -1);
    auto qkt_f32 = builder.tensor(syn_type_float, {64ULL, 64ULL, b_c}, -1);
    builder.node(NodeSpec{"batch_gemm", {k_bf16, k_bf16}, {kkt_f32}, synGEMMParams{false, true}});
    builder.node(NodeSpec{"batch_gemm", {q_bf16, k_bf16}, {qkt_f32}, synGEMMParams{false, true}});

    auto m_strict = builder.tensor(syn_type_float, {64ULL, 64ULL, b_c}, -1);
    auto a_causal = builder.tensor(syn_type_bf16, {64ULL, 64ULL, b_c}, -1);
    builder.node(NodeSpec{"gk_gdn_wy_prep_m_v1",
                          {kkt_f32, qkt_f32, gate_meta, seq_meta},
                          {m_strict, a_causal},
                          {}});

    auto l_beta = builder.tensor(syn_type_bf16, {64ULL, 64ULL, b_c}, -1);
    auto l_beta_g = builder.tensor(syn_type_bf16, {64ULL, 64ULL, b_c}, -1);
    builder.node(NodeSpec{"gk_gdn_wy_solve64_v1",
                          {m_strict, gate_meta, seq_meta},
                          {l_beta, l_beta_g},
                          {}});

    auto u_bf16 = builder.tensor(syn_type_bf16, {v, 64ULL, b_c}, -1);
    auto w_bf16 = builder.tensor(syn_type_bf16, {k, 64ULL, b_c}, -1);
    auto o_intra_f32 = builder.tensor(syn_type_float, {v, 64ULL, b_c}, -1);
    auto aw_f32 = builder.tensor(syn_type_float, {k, 64ULL, b_c}, -1);
    builder.node(NodeSpec{"batch_gemm", {l_beta, v_bf16}, {u_bf16}, synGEMMParams{false, false}});
    builder.node(NodeSpec{"batch_gemm", {l_beta_g, k_bf16}, {w_bf16}, synGEMMParams{false, false}});
    builder.node(NodeSpec{"batch_gemm", {a_causal, u_bf16}, {o_intra_f32}, synGEMMParams{false, false}});
    builder.node(NodeSpec{"batch_gemm", {a_causal, w_bf16}, {aw_f32}, synGEMMParams{false, false}});

    auto q_eff_f32 = builder.tensor(syn_type_float, {k, 64ULL, b_c}, -1);
    auto w_f32 = builder.tensor(syn_type_float, {k, 64ULL, b_c}, -1);
    auto u_f32 = builder.tensor(syn_type_float, {v, 64ULL, b_c}, -1);
    builder.node(NodeSpec{"sub_fwd_f32", {q_gamma, aw_f32}, {q_eff_f32}, {}});
    builder.node(NodeSpec{"cast_bf16_to_f32", {w_bf16}, {w_f32}, cast});
    builder.node(NodeSpec{"cast_bf16_to_f32", {u_bf16}, {u_f32}, cast});

    GdnWyScanParams scan_p{batch_size, pad_slot_id, static_cast<int32_t>(n_chunks)};
    const char* scan_guid = state_bf16 ? "gk_gdn_wy_scan_bf16_v1" : "gk_gdn_wy_scan_f32_v1";
    builder.node(NodeSpec{scan_guid,
                          {q_eff_f32, w_f32, k_tilde, u_f32, o_intra_f32, gate_meta,
                           qsl, c_idx, has_init, ssm_in},
                          {ssm_out, out},
                          pack_node_params(scan_p)});
    return;
  }

  GdnRecurrentParams params{batch_size, fuse_gating ? 1 : 0, pad_slot_id, q_scale};
  const char* guid = state_bf16 ? "gk_gdn_recurrent_bf16_v1" : "gk_gdn_recurrent_f32_v1";
  builder.node(NodeSpec{guid,
                        {q, kk, vv, a_g, b_beta, a_log, dt_b, qsl, c_idx, has_init, ssm_in},
                        {ssm_out, out},
                        pack_node_params(params)});
}

void emit_gdn_attn_subgraph(SynapseGraphBuilder& builder,
                            synTensor x,
                            synTensor wt_in,
                            bool wt_bf16,
                            synTensor bias_in,
                            bool has_bias,
                            bool bias_bf16,
                            synTensor conv_in,
                            synTensor conv_out_st,
                            synTensor a_g_in,
                            bool a_bf16,
                            synTensor b_beta_in,
                            bool b_bf16,
                            synTensor a_log_in,
                            bool alog_bf16,
                            synTensor dt_b_in,
                            bool dtb_bf16,
                            synTensor qsl,
                            synTensor c_idx,
                            synTensor has_init,
                            synTensor ssm_in,
                            synTensor ssm_out,
                            synTensor out,
                            uint64_t t_bucket,
                            uint64_t b_alloc,
                            int32_t batch_size,
                            uint64_t d_total,
                            uint64_t w,
                            uint64_t ssm_slots,
                            uint64_t h,
                            uint64_t hv,
                            uint64_t k,
                            uint64_t v,
                            bool apply_silu,
                            int32_t pad_slot_id,
                            bool is_decode,
                            bool state_bf16,
                            bool fuse_gating,
                            float q_scale,
                            synTensor row_count,
                            bool force_wy_eligible,
                            bool is_kda,
                            float gate_lower_bound) {
  ns_CastKernel::ParamsV3 cast{};
  cast.round_mode = CAST_ROUND_HALF_NE;

  synTensor wt = wt_in;
  if (wt_bf16) {
    wt = builder.tensor(syn_type_float, {d_total, w}, -1);
    builder.node(NodeSpec{"cast_bf16_to_f32", {wt_in}, {wt}, cast});
  }

  synTensor bias = bias_in;
  if (!has_bias) {
    if (!bias) bias = emit_constant(builder, at::kFloat, {1ULL}, 0.0f, 0, false);
  } else if (bias_bf16) {
    bias = builder.tensor(syn_type_float, {d_total}, -1);
    builder.node(NodeSpec{"cast_bf16_to_f32", {bias_in}, {bias}, cast});
  }

  synTensor a_log = a_log_in;
  if (!fuse_gating) {
    if (!a_log) a_log = emit_constant(builder, at::kFloat, {1ULL}, 0.0f, 0, false);
  } else if (alog_bf16) {
    a_log = builder.tensor(syn_type_float, {hv}, -1);
    builder.node(NodeSpec{"cast_bf16_to_f32", {a_log_in}, {a_log}, cast});
  }

  synTensor dt_b = dt_b_in;
  if (!fuse_gating) {
    if (!dt_b) dt_b = emit_constant(builder, at::kFloat, {1ULL}, 0.0f, 0, false);
  } else if (dtb_bf16) {
    dt_b = builder.tensor(syn_type_float, is_kda ? std::vector<uint64_t>{k, hv} : std::vector<uint64_t>{hv}, -1);
    builder.node(NodeSpec{"cast_bf16_to_f32", {dt_b_in}, {dt_b}, cast});
  }

  if (is_decode) {
    if (b_alloc > t_bucket) {
      const uint64_t tail = b_alloc - t_bucket;
      auto c_head = builder.tensor(syn_type_int32, {t_bucket}, -1);
      auto c_tail = builder.tensor(syn_type_int32, {tail}, -1);
      builder.node(NodeSpec{"split", {c_idx}, {c_head, c_tail}, synSplitParams{0}});
      c_idx = c_head;

      auto q_head = builder.tensor(syn_type_int32, {t_bucket + 1ULL}, -1);
      auto q_tail = builder.tensor(syn_type_int32, {tail}, -1);
      builder.node(NodeSpec{"split", {qsl}, {q_head, q_tail}, synSplitParams{0}});
      qsl = q_head;

      auto h_head = builder.tensor(syn_type_int32, {t_bucket}, -1);
      auto h_tail = builder.tensor(syn_type_int32, {tail}, -1);
      builder.node(NodeSpec{"split", {has_init}, {h_head, h_tail}, synSplitParams{0}});
      has_init = h_head;
    } else if (b_alloc < t_bucket) {
      const uint64_t pad_n = t_bucket - b_alloc;
      auto c_pad = emit_constant(builder, at::kInt, {pad_n}, 0.f, pad_slot_id, true);
      auto c_full = builder.tensor(syn_type_int32, {t_bucket}, -1);
      builder.node(NodeSpec{"concat", {c_idx, c_pad}, {c_full}, synConcatenateParams{0}});
      c_idx = c_full;

      auto q_pad = emit_constant(builder, at::kInt, {pad_n}, 0.f, static_cast<int64_t>(b_alloc), true);
      auto q_full = builder.tensor(syn_type_int32, {t_bucket + 1ULL}, -1);
      builder.node(NodeSpec{"concat", {qsl, q_pad}, {q_full}, synConcatenateParams{0}});
      qsl = q_full;

      auto h_pad = emit_constant(builder, at::kInt, {pad_n}, 0.f, 0, true);
      auto h_full = builder.tensor(syn_type_int32, {t_bucket}, -1);
      builder.node(NodeSpec{"concat", {has_init, h_pad}, {h_full}, synConcatenateParams{0}});
      has_init = h_full;
    }
    b_alloc = t_bucket;
    batch_size = static_cast<int32_t>(t_bucket);

    if (row_count != nullptr) {
      auto row_idx = builder.tensor(syn_type_int32, {t_bucket}, -1);
      ns_RangeKernel::Params rp{};
      rp.start.i = 0;
      rp.limit.i = static_cast<int32_t>(t_bucket);
      rp.delta.i = 1;
      builder.node(NodeSpec{"range_i32", {}, {row_idx}, rp});
      auto rc_b = emit_broadcast_to(builder, row_count, syn_type_int32, {1ULL}, {t_bucket});
      auto valid_1d = builder.tensor(syn_type_uint8, {t_bucket}, -1);
      builder.node(NodeSpec{"less_fwd_i32", {row_idx, rc_b}, {valid_1d}, {}});
      auto pad_vec = emit_constant(builder, at::kInt, {t_bucket}, 0.f, pad_slot_id, true);
      auto c_masked = builder.tensor(syn_type_int32, {t_bucket}, -1);
      builder.node(NodeSpec{"where_fwd_i32", {valid_1d, c_idx, pad_vec}, {c_masked}, {}});
      c_idx = c_masked;
    }
  }

  auto conv_act = builder.tensor(syn_type_bf16, {d_total, t_bucket}, -1);
  if (is_decode) {
    CausalConv1dUpdateParams cp{has_bias ? 1 : 0, apply_silu ? 1 : 0, pad_slot_id};
    builder.node(NodeSpec{"gk_causal_conv1d_update_bf16_v1",
                          {x, wt, bias, c_idx, conv_in},
                          {conv_out_st, conv_act},
                          pack_node_params(cp)});
  } else {
    CausalConv1dFnParams cp{batch_size, has_bias ? 1 : 0, apply_silu ? 1 : 0, pad_slot_id};
    builder.node(NodeSpec{"gk_causal_conv1d_fn_bf16_v1",
                          {x, wt, bias, qsl, c_idx, has_init, conv_in},
                          {conv_out_st, conv_act},
                          pack_node_params(cp)});
  }

  const uint64_t qk_flat = h * k;
  const uint64_t v_flat = hv * v;
  auto q_2d = builder.tensor(syn_type_bf16, {qk_flat, t_bucket}, -1);
  auto k_2d = builder.tensor(syn_type_bf16, {qk_flat, t_bucket}, -1);
  auto v_2d = builder.tensor(syn_type_bf16, {v_flat, t_bucket}, -1);
  builder.node(NodeSpec{"split", {conv_act}, {q_2d, k_2d, v_2d}, synSplitParams{0}});

  auto q_3d = builder.tensor(syn_type_bf16, {k, h, t_bucket}, -1);
  auto k_3d = builder.tensor(syn_type_bf16, {k, h, t_bucket}, -1);
  auto v_3d = builder.tensor(syn_type_bf16, {v, hv, t_bucket}, -1);
  builder.node(NodeSpec{"reshape", {q_2d}, {q_3d}, {}});
  builder.node(NodeSpec{"reshape", {k_2d}, {k_3d}, {}});
  builder.node(NodeSpec{"reshape", {v_2d}, {v_3d}, {}});

  emit_gdn_recurrence_subgraph(builder, q_3d, k_3d, v_3d, a_g_in, a_bf16, b_beta_in, b_bf16,
                               a_log, dt_b, qsl, c_idx, has_init, ssm_in, ssm_out, out,
                               t_bucket, b_alloc, batch_size, hv, k, v, ssm_slots,
                               pad_slot_id, is_decode, state_bf16, fuse_gating, q_scale,
                               force_wy_eligible, is_kda, gate_lower_bound);
}

void lower_fused_moe(SynapseGraphBuilder& builder, const FxNode& op,
                     const std::vector<TensorSpec>& specs, uint32_t bucket,
                     synTensor row_count, synTensor mxfp4_lut,
                     const std::vector<synTensor>& values,
                     synTensor output) {
  const auto& fm = std::get<FxFusedMoe>(op.parameters);
  const auto& in_spec = specs[op.inputs[0]];
  const uint64_t rows = in_spec.dynamic() ? static_cast<uint64_t>(bucket)
                                          : static_cast<uint64_t>(in_spec.sizes[0]);
  const uint64_t hidden = static_cast<uint64_t>(in_spec.sizes[1]);
  const uint64_t local_experts = static_cast<uint64_t>(specs[op.inputs[1]].sizes[0]);
  const uint64_t inter = static_cast<uint64_t>(specs[op.inputs[1]].sizes[2]) / 2ULL;
  const uint64_t top_k = static_cast<uint64_t>(specs[op.inputs[4]].sizes[1]);
  const int32_t local_begin =
      static_cast<int32_t>(static_cast<int64_t>(fm.ep_rank) * static_cast<int64_t>(local_experts));

  synTensor topk_w = values[op.inputs[3]];
  if (specs[op.inputs[3]].dtype == at::kBFloat16) {
    topk_w = emit_cast(builder, topk_w, {top_k, rows}, at::kBFloat16, at::kFloat);
  }
  synTensor topk_ids = values[op.inputs[4]];
  if (specs[op.inputs[4]].dtype == at::kLong) {
    topk_ids = emit_cast(builder, topk_ids, {top_k, rows}, at::kLong, at::kInt);
  }
  synTensor s13 = (fm.quant_mode != 0) ? values[op.inputs[5]] : nullptr;
  synTensor s2 = (fm.quant_mode != 0) ? values[op.inputs[6]] : nullptr;
  synTensor ce13 = (fm.quant_mode == 2 && op.inputs.size() == 9) ? values[op.inputs[7]] : nullptr;
  synTensor ce2 = (fm.quant_mode == 2 && op.inputs.size() == 9) ? values[op.inputs[8]] : nullptr;

  emit_fused_moe_subgraph(builder, values[op.inputs[0]], values[op.inputs[1]], s13,
                          values[op.inputs[2]], s2, topk_ids, topk_w, output,
                          rows, hidden, inter, local_experts, top_k,
                          fm.quant_mode, fm.activation_mode, local_begin, fm.ep_size,
                          in_spec.dynamic() ? row_count : nullptr, mxfp4_lut,
                          fm.clamp_limit, ce13, ce2);
}

void lower_gdn_attn(SynapseGraphBuilder& builder, const FxNode& op,
                    const std::vector<TensorSpec>& specs, uint32_t bucket,
                    synTensor row_count, synTensor conv_out_st, synTensor ssm_out_st,
                    const std::vector<synTensor>& values, synTensor output) {
  const auto& ga = std::get<FxGdnAttn>(op.parameters);
  const uint64_t d_total = static_cast<uint64_t>(specs[op.inputs[0]].sizes[1]);
  const uint64_t w = static_cast<uint64_t>(specs[op.inputs[2]].sizes[0]);
  const uint64_t b_alloc = static_cast<uint64_t>(specs[op.inputs[6]].sizes[0]);
  const uint64_t ssm_slots = static_cast<uint64_t>(specs[op.inputs[8]].sizes[0]);

  synTensor qsl = values[op.inputs[5]];
  if (specs[op.inputs[5]].dtype == at::kLong) {
    qsl = emit_cast(builder, qsl, {b_alloc + 1ULL}, at::kLong, at::kInt);
  }
  synTensor c_idx = values[op.inputs[6]];
  if (specs[op.inputs[6]].dtype == at::kLong) {
    c_idx = emit_cast(builder, c_idx, {b_alloc}, at::kLong, at::kInt);
  }
  synTensor has_init = values[op.inputs[7]];
  if (specs[op.inputs[7]].dtype == at::kLong) {
    has_init = emit_cast(builder, has_init, {b_alloc}, at::kLong, at::kInt);
  }

  size_t cursor = 9;
  const bool has_bias = (ga.has_bias != 0);
  const bool fuse_gating = (ga.fuse_gating != 0);
  synTensor bias_in = nullptr;
  bool bias_bf16 = false;
  if (has_bias) {
    const auto bid = op.inputs[cursor++];
    bias_in = values[bid];
    bias_bf16 = (specs[bid].dtype == at::kBFloat16);
  }
  synTensor alog_in = nullptr;
  bool alog_bf16 = false;
  synTensor dtb_in = nullptr;
  bool dtb_bf16 = false;
  if (fuse_gating) {
    const auto aid = op.inputs[cursor++];
    const auto did = op.inputs[cursor++];
    alog_in = values[aid];
    alog_bf16 = (specs[aid].dtype == at::kBFloat16);
    dtb_in = values[did];
    dtb_bf16 = (specs[did].dtype == at::kBFloat16);
  }

  const bool is_decode = (ga.is_decode != 0);
  emit_gdn_attn_subgraph(
      builder,
      values[op.inputs[0]],
      values[op.inputs[2]],
      specs[op.inputs[2]].dtype == at::kBFloat16,
      bias_in,
      has_bias,
      bias_bf16,
      values[op.inputs[1]],
      conv_out_st,
      values[op.inputs[3]],
      specs[op.inputs[3]].dtype == at::kBFloat16,
      values[op.inputs[4]],
      specs[op.inputs[4]].dtype == at::kBFloat16,
      alog_in,
      alog_bf16,
      dtb_in,
      dtb_bf16,
      qsl,
      c_idx,
      has_init,
      values[op.inputs[8]],
      ssm_out_st,
      output,
      bucket,
      b_alloc,
      static_cast<int32_t>(b_alloc),
      d_total,
      w,
      ssm_slots,
      static_cast<uint64_t>(ga.num_k_heads),
      static_cast<uint64_t>(ga.num_v_heads),
      static_cast<uint64_t>(ga.head_k_dim),
      static_cast<uint64_t>(ga.head_v_dim),
      ga.apply_silu != 0,
      ga.pad_slot_id,
      is_decode,
      specs[op.inputs[8]].dtype == at::kBFloat16,
      fuse_gating,
      ga.q_scale,
      row_count,
      /*force_wy_eligible=*/!is_decode,
      ga.is_kda != 0,
      ga.gate_lower_bound);
}

void lower_fp8_g32_linear(SynapseGraphBuilder& builder, const FxNode& op,
                          const std::vector<TensorSpec>& specs, uint32_t bucket,
                          const std::vector<synTensor>& values, synTensor output) {
  const auto in_syn = specs[op.inputs[0]].synapse_sizes(bucket);
  const auto flat_in = flatten_2d_syn_dims(in_syn);
  const uint64_t k_dim = flat_in[0];
  const uint64_t rows = flat_in[1];
  const uint64_t n_dim = static_cast<uint64_t>(specs[op.inputs[1]].sizes[0]);
  const std::vector<uint64_t> flat_out{n_dim, rows};
  const auto& params = std::get<FxFp8G32Linear>(op.parameters);

  synTensor act = values[op.inputs[0]];
  if (in_syn.size() != 2) {
    auto flat_x = builder.tensor(syn_type_bf16, flat_in, -1);
    add_single_out_node(builder, {act}, flat_x, std::monostate{}, "reshape");
    act = flat_x;
  }
  if (params.qdq_act != 0) {
    auto qdq_x = builder.tensor(syn_type_bf16, flat_in, -1);
    add_single_out_node(builder, {act}, qdq_x, std::monostate{}, "gk_act_qdq_fp8_g32_bf16_v1");
    act = qdq_x;
  }
  auto w_bf16 = builder.tensor(syn_type_bf16, {k_dim, n_dim}, -1);
  add_single_out_node(builder, {values[op.inputs[1]], values[op.inputs[2]]}, w_bf16,
                      std::monostate{}, "gk_dequant_fp8_g32_bf16_v1");

  if (op.inputs.size() == 3) {
    auto gemm_out = (in_syn.size() == 2) ? output : builder.tensor(syn_type_bf16, flat_out, -1);
    add_single_out_node(builder, {act, w_bf16}, gemm_out, synGEMMParams{false, true}, "gemm");
    if (in_syn.size() != 2) {
      add_single_out_node(builder, {gemm_out}, output, std::monostate{}, "reshape");
    }
    return;
  }

  auto gemm_f32 = builder.tensor(syn_type_float, flat_out, -1);
  add_single_out_node(builder, {act, w_bf16}, gemm_f32, synGEMMParams{false, true}, "gemm");
  synTensor bias = values[op.inputs[3]];
  if (specs[op.inputs[3]].dtype == at::kBFloat16) {
    auto wide_bias = builder.tensor(syn_type_float, {n_dim}, -1);
    bias = emit_cast(builder, bias, {n_dim}, at::kBFloat16, at::kFloat, wide_bias);
  }
  auto bias_b = emit_broadcast_to(builder, bias, syn_type_float, {n_dim}, flat_out);
  auto sum_f32 = builder.tensor(syn_type_float, flat_out, -1);
  add_single_out_node(builder, {gemm_f32, bias_b}, sum_f32, std::monostate{}, "add_fwd_f32");
  auto final_bf16 = (in_syn.size() == 2) ? output : builder.tensor(syn_type_bf16, flat_out, -1);
  emit_cast(builder, sum_f32, flat_out, at::kFloat, at::kBFloat16, final_bf16);
  if (in_syn.size() != 2) {
    add_single_out_node(builder, {final_bf16}, output, std::monostate{}, "reshape");
  }
}

void emit_sinkhorn_stream_stats(SynapseGraphBuilder& builder, synTensor residual, synTensor fn,
                                bool fn_is_bf16_pair, synTensor scale, synTensor base,
                                synTensor out_pre, synTensor out_post, synTensor out_comb,
                                uint64_t tokens, uint64_t width,
                                float rms_eps, float pre_eps, float sinkhorn_eps,
                                float post_mult, int32_t sinkhorn_iters) {
  const uint64_t total_w = 4ULL * width;
  auto ms = builder.tensor(syn_type_float, {tokens}, -1);
  add_single_out_node(builder, {residual}, ms, std::monostate{}, "gk_mhc_ms_bf16_v1");

  auto pre_t = builder.tensor(syn_type_float, {tokens, 4ULL}, -1);
  auto post_t = builder.tensor(syn_type_float, {tokens, 4ULL}, -1);
  auto comb_t = builder.tensor(syn_type_float, {tokens, 16ULL}, -1);

  const bool fast_split_params =
      fn_is_bf16_pair && rms_eps == 1e-20f && pre_eps == 1e-6f &&
      sinkhorn_eps == 1e-6f && post_mult == 2.0f && sinkhorn_iters == 20;

  if (fast_split_params) {
    auto raw = builder.tensor(syn_type_float, {tokens, 48ULL}, -1);
    add_single_out_node(builder, {fn, residual}, raw, synGEMMParams{false, true}, "gemm");
    builder.node(NodeSpec{"gk_hc_split_sinkhorn_f32_v1", {raw, ms, scale, base},
                          {pre_t, post_t, comb_t}, {}});
  } else {
    synTensor mixes_t = nullptr;
    if (fn_is_bf16_pair) {
      auto raw = builder.tensor(syn_type_float, {tokens, 48ULL}, -1);
      add_single_out_node(builder, {fn, residual}, raw, synGEMMParams{false, true}, "gemm");
      auto hi = builder.tensor(syn_type_float, {tokens, 24ULL}, -1);
      auto lo = builder.tensor(syn_type_float, {tokens, 24ULL}, -1);
      builder.node(NodeSpec{"split", {raw}, {hi, lo}, synAxisParams{1}});
      mixes_t = builder.tensor(syn_type_float, {tokens, 24ULL}, -1);
      add_single_out_node(builder, {hi, lo}, mixes_t, std::monostate{}, "add_fwd_f32");
    } else {
      auto x_f32 = emit_cast(builder, residual, {total_w, tokens}, at::kBFloat16, at::kFloat);
      mixes_t = builder.tensor(syn_type_float, {tokens, 24ULL}, -1);
      add_single_out_node(builder, {fn, x_f32}, mixes_t, synGEMMParams{false, true}, "gemm");
    }
    struct SinkhornParams {
      float rms_eps;
      float pre_eps;
      float sinkhorn_eps;
      float post_mult;
      int32_t sinkhorn_iters;
    } sp{rms_eps, pre_eps, sinkhorn_eps, post_mult, sinkhorn_iters};
    builder.node(NodeSpec{"gk_mhc_sinkhorn_f32_v1", {mixes_t, ms, scale, base},
                          {pre_t, post_t, comb_t}, pack_node_params(sp)});
  }

  synTransposeParams tp{};
  tp.tensorDim = 2;
  tp.permutation[0] = TPD_Width;
  tp.permutation[1] = TPD_Channel;
  add_single_out_node(builder, {pre_t}, out_pre, tp, "transpose");
  add_single_out_node(builder, {post_t}, out_post, tp, "transpose");
  add_single_out_node(builder, {comb_t}, out_comb, tp, "transpose");
}

void emit_stream_combine(SynapseGraphBuilder& builder, synTensor residual, synTensor pre,
                         synTensor output, uint64_t tokens, uint64_t width) {
  auto pre_t = builder.tensor(syn_type_float, {tokens, 4ULL}, -1);
  synTransposeParams tp{};
  tp.tensorDim = 2;
  tp.permutation[0] = TPD_Width;
  tp.permutation[1] = TPD_Channel;
  add_single_out_node(builder, {pre}, pre_t, tp, "transpose");
  auto x_3d = builder.tensor(syn_type_bf16, {width, 4ULL, tokens}, -1);
  add_single_out_node(builder, {residual}, x_3d, std::monostate{}, "reshape");
  add_single_out_node(builder, {x_3d, pre_t}, output, std::monostate{}, "gk_mhc_collapse_bf16_v1");
}

void emit_stream_post(SynapseGraphBuilder& builder, synTensor x, synTensor residual,
                      synTensor h_post, synTensor h_res, synTensor output,
                      uint64_t tokens, uint64_t width) {
  auto res_3d = builder.tensor(syn_type_bf16, {width, 4ULL, tokens}, -1);
  auto out_3d = builder.tensor(syn_type_bf16, {width, 4ULL, tokens}, -1);
  add_single_out_node(builder, {residual}, res_3d, std::monostate{}, "reshape");
  add_single_out_node(builder, {x, res_3d, h_post, h_res}, out_3d, std::monostate{},
                      "gk_mhc_post_bf16_v1");
  add_single_out_node(builder, {out_3d}, output, std::monostate{}, "reshape");
}

void emit_gated_rms_residual(SynapseGraphBuilder& builder, synTensor streams, synTensor kv,
                             synTensor gate_product, synTensor output,
                             uint64_t tokens, uint64_t width, float epsilon, float clamp_value) {
  struct GatedRmsParams {
    float epsilon;
    float clamp_value;
    float inv_sqrt_dim;
  } p{epsilon, clamp_value, static_cast<float>(std::pow(static_cast<double>(width), -0.5))};
  auto gate_tmp = builder.tensor(syn_type_float, {64ULL, 4ULL, tokens}, -1);
  builder.node(NodeSpec{"gk_engram_gate_bf16_v1", {streams, kv, gate_product},
                        {gate_tmp, output}, pack_node_params(p)});
}

void emit_compressed_kv_select(
    SynapseGraphBuilder& builder, const CompressedKvSelectEmitArgs& args,
    synTensor t_x, synTensor t_ql, synTensor t_ss, synTensor t_pos, synTensor t_fpos,
    synTensor t_wq, synTensor t_wproj, synTensor t_rpairs,
    synTensor t_wkv, synTensor t_cnorm, synTensor t_wk, synTensor t_knorm,
    synTensor t_rtbl, synTensor t_wgate,
    synTensor& t_comp_cache, synTensor& t_idx_view,
    synTensor t_ckv, synTensor t_csc, synTensor t_sel) {
  const uint64_t view_rows = (args.sequences - 1ULL) * args.slot_capacity + args.index_bucket;
  if (args.has_compressor) {
    CompressorState cstate{};
    if (args.pooled) {
      cstate.kv = t_ckv;
      cstate.score = t_csc;
      cstate.kv_slot = args.ckv_in_slot;
      cstate.kv_out_slot = args.ckv_out_slot;
      cstate.score_slot = args.csc_in_slot;
      cstate.score_out_slot = args.csc_out_slot;
    }
    KeySourceShape ks{};
    ks.tokens = args.t_bucket;
    ks.capacity = args.slot_capacity;
    ks.compressor.tokens = args.t_bucket;
    ks.compressor.sequences = args.sequences;
    ks.compressor.ratio = args.ratio;
    ks.compressor.key_width = args.key_width;
    ks.compressor.slot_capacity = args.slot_capacity;
    ks.compressor.rms_eps = args.rms_eps;
    ks.index_dim = args.index_dim;
    ks.rms_eps = args.rms_eps;

    KeySourceWeights ksw{};
    ksw.compressor = CompressorWeights{t_wkv, t_wgate, t_cnorm, t_rtbl};
    ksw.wk = t_wk;
    ksw.k_norm = t_knorm;
    ksw.rope_pairs = t_rpairs;

    KeySourceState kss{};
    kss.compressed = KeyCache{t_comp_cache, args.comp_in_slot, -1, args.comp_out_slot, -1};
    kss.index = KeyCache{nullptr, -1, args.idx_view_in_slot, -1, args.idx_view_out_slot};
    kss.compressor = cstate;
    kss.index_view = t_idx_view;
    kss.index_view_rows = view_rows;

    auto t_latent = builder.tensor(syn_type_bf16, {args.key_width, args.t_bucket}, -1);
    auto t_key = builder.tensor(syn_type_bf16, {args.key_width, args.t_bucket}, -1);
    auto t_ikey = builder.tensor(syn_type_bf16, {args.index_dim, args.t_bucket}, -1);
    auto t_emit = builder.tensor(syn_type_int32, {args.t_bucket}, -1);

    emit_key_source(builder, ks, t_x, t_ss, t_pos, t_fpos, kss, ksw,
                    t_latent, t_key, t_ikey, t_emit);
    t_comp_cache = kss.compressed.tensor;
    t_idx_view = kss.index_view;
  }

  IndexQueryShape iqs{};
  iqs.tokens = args.t_bucket;
  iqs.q_lora_rank = args.q_lora_rank;
  iqs.index_heads = args.index_heads;
  iqs.index_dim = args.index_dim;
  auto t_iq = builder.tensor(syn_type_bf16, {args.index_dim, args.index_heads, args.t_bucket}, -1);
  auto t_iw = builder.tensor(syn_type_bf16, {args.index_heads, args.t_bucket}, -1);
  emit_index_query(builder, iqs, t_x, t_ql, t_pos,
                   IndexQueryWeights{t_wq, t_wproj, t_rpairs}, t_iq, t_iw);

  IndexSelectShape iss{};
  iss.tokens = args.t_bucket;
  iss.positions = args.index_bucket;
  iss.k = args.top_k;
  iss.offset = 0;
  iss.index_heads = args.index_heads;
  iss.index_dim = args.index_dim;
  iss.ratio = static_cast<int32_t>(args.ratio);
  iss.required = args.index_bucket;
  iss.sequences = args.sequences;
  iss.slot_capacity = args.slot_capacity;
  emit_index_select(builder, iss, t_iq, t_idx_view, t_iw, t_pos, t_ss, t_sel);
}

void emit_window_sparse_attn(
    SynapseGraphBuilder& builder, const WindowSparseAttnEmitArgs& args,
    synTensor t_q, synTensor t_kv, synTensor t_ss, synTensor t_pos, synTensor t_fpos,
    synTensor t_sink, synTensor& t_pool,
    synTensor t_comp, synTensor t_sel, synTensor t_out) {
  const uint64_t step_base = args.sequences * args.window_size;
  WindowKeysShape wks{};
  wks.tokens = args.t_bucket;
  wks.sequences = args.sequences;
  wks.pool_rows = args.pool_rows;
  wks.ring_base = 0;
  wks.step_base = step_base;
  wks.pool_input_slot = args.pool_in_slot;
  wks.pool_output_slot = args.pool_out_slot;
  wks.key_width = args.head_dim;
  wks.window_size = args.window_size;

  auto win_gather = builder.tensor(syn_type_int32, {args.window_size, args.t_bucket}, -1);
  auto win_mask = builder.tensor(syn_type_int32, {args.window_size, args.t_bucket}, -1);
  emit_window_keys(builder, wks, t_kv, t_ss, t_pos, t_fpos, t_pool, win_gather, win_mask);

  SparseAttentionShape sas{};
  sas.tokens = args.t_bucket;
  sas.pool_rows = args.pool_rows;
  sas.keys = args.has_comp ? (args.window_size + args.comp_keys) : args.window_size;
  sas.num_heads = args.num_heads;
  sas.head_dim = args.head_dim;
  sas.softmax_scale = args.softmax_scale;

  if (!args.has_comp) {
    emit_sparse_attention(builder, sas, t_q, t_pool, win_gather, win_mask, t_sink, t_out);
    return;
  }

  auto comp_gather = builder.tensor(syn_type_int32, {args.comp_keys, args.t_bucket}, -1);
  auto comp_mask = builder.tensor(syn_type_int32, {args.comp_keys, args.t_bucket}, -1);
  builder.node({"gk_select_mask_i32_v1", {t_sel}, {comp_gather, comp_mask}, {}});

  auto flat_w = builder.tensor(syn_type_int32, {args.window_size * args.t_bucket}, -1);
  auto flat_c = builder.tensor(syn_type_int32, {args.comp_keys * args.t_bucket}, -1);
  auto w_rows = builder.tensor(syn_type_bf16, {args.head_dim, args.window_size * args.t_bucket}, -1);
  auto c_rows = builder.tensor(syn_type_bf16, {args.head_dim, args.comp_keys * args.t_bucket}, -1);
  auto w_keys = builder.tensor(syn_type_bf16, {args.head_dim, args.window_size, args.t_bucket}, -1);
  auto c_keys = builder.tensor(syn_type_bf16, {args.head_dim, args.comp_keys, args.t_bucket}, -1);
  ns_GatherKernel::ParamsV2 gather{};
  gather.axis = 1;
  builder.node({"reshape", {win_gather}, {flat_w}, {}});
  builder.node({"gather_fwd_bf16", {t_pool, flat_w}, {w_rows}, gather});
  builder.node({"reshape", {w_rows}, {w_keys}, {}});
  builder.node({"reshape", {comp_gather}, {flat_c}, {}});
  builder.node({"gather_fwd_bf16", {t_comp, flat_c}, {c_rows}, gather});
  builder.node({"reshape", {c_rows}, {c_keys}, {}});
  auto tile = builder.tensor(syn_type_bf16, {args.head_dim, args.window_size + args.comp_keys, args.t_bucket}, -1);
  builder.node({"concat", {w_keys, c_keys}, {tile}, synConcatenateParams{1}});
  auto mask = builder.tensor(syn_type_int32, {args.window_size + args.comp_keys, args.t_bucket}, -1);
  builder.node({"concat", {win_mask, comp_mask}, {mask}, synConcatenateParams{0}});
  emit_sparse_attention_tile(builder, sas, t_q, tile, mask, t_sink, t_out);
}

}  // namespace gaudirt::generic
