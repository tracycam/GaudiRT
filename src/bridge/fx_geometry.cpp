// SPDX-License-Identifier: Apache-2.0
#include "fx_geometry.hpp"

#include "bucket_program.hpp"
#include "gaudirt/common/sha256.hpp"

#include <c10/util/Exception.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace gaudirt::generic {
namespace {

int64_t resolve_axis(int64_t dim, size_t rank, const char* context) {
  const auto r = static_cast<int64_t>(rank);
  TORCH_CHECK(dim >= -r && dim < r, context);
  return dim < 0 ? dim + r : dim;
}

bool is_supported_value_dtype(at::ScalarType dtype) {
  return dtype == at::kBFloat16 || dtype == at::kFloat || dtype == at::kInt ||
         dtype == at::kLong || dtype == at::kBool;
}

TensorSpec broadcast_specs(const TensorSpec& a, const TensorSpec& b, at::ScalarType out_dtype) {
  const size_t rank = std::max(a.sizes.size(), b.sizes.size());
  TORCH_CHECK(rank >= 1 && rank <= 5, "GaudiRT FX: broadcast rank must be 1..5");
  std::vector<int64_t> out(rank);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da = (i + a.sizes.size() >= rank) ? a.sizes[i + a.sizes.size() - rank] : 1;
    const int64_t db = (i + b.sizes.size() >= rank) ? b.sizes[i + b.sizes.size() - rank] : 1;
    if (da == -1 || db == -1) {
      TORCH_CHECK(i == 0 && (da == db || da == 1 || db == 1),
                  "GaudiRT FX: unsupported dynamic broadcast geometry");
      out[i] = -1;
    } else {
      TORCH_CHECK(da == db || da == 1 || db == 1,
                  "GaudiRT FX: incompatible elementwise broadcast dimensions");
      out[i] = std::max(da, db);
    }
  }
  const bool dynamic = !out.empty() && out[0] == -1;
  return {out_dtype, std::move(out), dynamic};
}

}  // namespace

std::vector<uint64_t> rotary_cache_capacities(const std::vector<int64_t>& roles,
                                              const std::vector<FxNode>& operations) {
  std::vector<int64_t> max_ctx(roles.size(), 0);
  std::vector<bool> other_uses(roles.size(), false);
  for (const auto& op : operations) {
    for (size_t index = 0; index < op.inputs.size(); ++index) {
      const auto id = op.inputs[index];
      if (id < 0 || id >= static_cast<int64_t>(roles.size())) continue;
      if (op.op == FxOp::rotary && index == 2) {
        const auto ctx = std::get<FxRotary>(op.parameters).context;
        if (ctx > 0 && static_cast<uint64_t>(ctx) <= kMaxRotaryStaticRows) {
          max_ctx[id] = std::max(max_ctx[id], ctx);
          continue;
        }
      }
      other_uses[id] = true;
    }
  }
  std::vector<uint64_t> capacities(roles.size(), 0);
  for (size_t i = 0; i < roles.size(); ++i) {
    if (max_ctx[i] > 0 && !roles[i] && !other_uses[i]) {
      capacities[i] = rotary_static_rows_for(max_ctx[i]);
    }
  }
  return capacities;
}

FxGeometry infer_fx_geometry(const std::vector<at::Tensor>& inputs, const std::vector<int64_t>& roles,
                             const std::vector<FxNode>& operations, const std::vector<int64_t>& outputs) {
  TORCH_CHECK(inputs.size() == roles.size(), "GaudiRT FX: wrong input count");
  std::vector<TensorSpec> specs;
  specs.reserve(inputs.size() + operations.size());
  std::ostringstream normalized;
  const auto capacities = rotary_cache_capacities(roles, operations);
  if (std::any_of(capacities.begin(), capacities.end(), [](uint64_t cap) { return cap > 0; })) {
    normalized << "fx_program_rotary_static_v4;";
  } else {
    normalized << "fx_program_v18;";
  }
  if (std::any_of(operations.begin(), operations.end(),
                  [](const FxNode& op) { return op.op == FxOp::block_fp8_linear; })) {
    normalized << "block_fp8_fp16_1k_v1;";
  }
  if (std::any_of(operations.begin(), operations.end(),
                  [](const FxNode& op) { return op.op == FxOp::fused_moe; })) {
    normalized << "fused_moe_sram_v9;";
  }
  int64_t expected_dev = -1;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = inputs[i];
    if (roles[i] == kHostScalarMetaRole) {
      TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kInt &&
                  tensor.dim() == 1 && tensor.size(0) >= 1,
                  "GaudiRT FX: host scalar meta must be 1D CPU int32");
      normalized << "i" << roles[i] << ":" << static_cast<int>(tensor.scalar_type())
                 << ":" << tensor.size(0) << ";";
      specs.push_back({at::kInt, {tensor.size(0)}, false, 1});
      continue;
    }
    const bool valid_dtype = is_supported_value_dtype(tensor.scalar_type());
    const bool static_quant = (tensor.scalar_type() == at::kFloat8_e4m3fn ||
                               tensor.scalar_type() == at::kByte);
    TORCH_CHECK(tensor.device().type() == c10::kPrivateUse1 && tensor.device().index() >= 0 &&
                (expected_dev < 0 || tensor.device().index() == expected_dev) &&
                (valid_dtype || (static_quant && !roles[i])),
                "GaudiRT FX: unsupported input device or dtype");
    if (expected_dev < 0) expected_dev = tensor.device().index();
    TORCH_CHECK(tensor.dim() >= 1 && tensor.dim() <= 5, "GaudiRT FX: unsupported input rank");
    std::vector<int64_t> sizes(tensor.sizes().begin(), tensor.sizes().end());
    for (auto size : sizes) TORCH_CHECK(size > 0, "GaudiRT FX: empty input dimension");
    if (roles[i]) sizes[0] = -1;
    normalized << "i" << roles[i] << ":" << static_cast<int>(tensor.scalar_type());
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
      if (capacities[i] > 0 && dim == 0) normalized << ":rotary_capacity_" << capacities[i];
      else normalized << ":" << sizes[dim];
    }
    normalized << ";";
    specs.push_back({tensor.scalar_type(), std::move(sizes), roles[i] >= 1,
                     std::max<int64_t>(1, roles[i])});
  }
  TORCH_CHECK(expected_dev >= 0, "GaudiRT FX: program requires at least one device input");
  for (const auto& op : operations) {
    op.append_normalized(normalized);
    const auto& a = specs[op.inputs[0]];
    if (op.op == FxOp::rank_sum) {
      const auto& rs = std::get<FxRankSum>(op.parameters);
      TORCH_CHECK(op.inputs.size() == 1 && rs.world_size >= 2 && rs.world_size <= 8 &&
                  (a.dtype == at::kBFloat16 || a.dtype == at::kFloat) &&
                  a.sizes.size() >= 1 && a.sizes.size() <= 5,
                  "GaudiRT FX: invalid rank_sum configuration");
      if (a.dynamic()) {
        TORCH_CHECK(a.token_multiplier == rs.world_size,
                    "GaudiRT FX: dynamic rank_sum input role must match world_size");
        specs.push_back({a.dtype, a.sizes, true, 1});
      } else {
        TORCH_CHECK(a.sizes[0] >= rs.world_size && (a.sizes[0] % rs.world_size) == 0,
                    "GaudiRT FX: static rank_sum outer dim not divisible by world_size");
        auto out_s = a.sizes;
        out_s[0] /= rs.world_size;
        specs.push_back({a.dtype, std::move(out_s), false, 1});
      }
      continue;
    }
    for (auto in_id : op.inputs) {
      TORCH_CHECK(specs[in_id].token_multiplier == 1,
                  "GaudiRT FX: multi-rank gathered tensor can only feed rank_sum");
    }
    if (op.op == FxOp::scalar_add || op.op == FxOp::scalar_sub ||
        op.op == FxOp::scalar_mul || op.op == FxOp::scalar_div) {
      const float val = std::get<FxScalar>(op.parameters).value;
      const bool ok_dtype = a.dtype == at::kBFloat16 || a.dtype == at::kFloat ||
                            ((op.op != FxOp::scalar_div) && (a.dtype == at::kInt || a.dtype == at::kLong));
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5 && ok_dtype && std::isfinite(val),
                  "GaudiRT FX: scalar arithmetic requires a finite scalar and rank 1..5 tensor");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::scalar_eq || op.op == FxOp::scalar_ne || op.op == FxOp::scalar_lt ||
        op.op == FxOp::scalar_le || op.op == FxOp::scalar_gt || op.op == FxOp::scalar_ge) {
      const float val = std::get<FxScalar>(op.parameters).value;
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5 && is_supported_value_dtype(a.dtype) &&
                  !std::isnan(val),
                  "GaudiRT FX: scalar comparison requires non-NaN scalar and rank 1..5 tensor");
      specs.push_back({at::kBool, a.sizes, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::ewise_unary) {
      const auto& p = std::get<FxUnary>(op.parameters);
      const bool is_int_neg_abs = (a.dtype == at::kInt) && (p.op_code == static_cast<int32_t>(FxUnaryOp::neg) ||
                                                             p.op_code == static_cast<int32_t>(FxUnaryOp::abs));
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5 &&
                  (a.dtype == at::kBFloat16 || a.dtype == at::kFloat || is_int_neg_abs),
                  "GaudiRT FX: ewise_unary requires BF16/FP32 (or I32 neg/abs) rank 1..5 tensor");
      TORCH_CHECK(p.op_code >= 0 && p.op_code <= 11, "GaudiRT FX: unsupported ewise_unary opcode");
      if (p.op_code == static_cast<int32_t>(FxUnaryOp::softcap)) {
        TORCH_CHECK(std::isfinite(p.alpha) && p.alpha > 0.f, "GaudiRT FX: softcap requires finite positive cap");
      } else if (p.op_code == static_cast<int32_t>(FxUnaryOp::clamp)) {
        TORCH_CHECK(!std::isnan(p.alpha) && !std::isnan(p.beta) && p.alpha <= p.beta,
                    "GaudiRT FX: clamp requires ordered non-NaN bounds");
      }
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::isnan) {
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5 &&
                  (a.dtype == at::kBFloat16 || a.dtype == at::kFloat),
                  "GaudiRT FX: isnan requires BF16 or FP32 tensor");
      specs.push_back({at::kBool, a.sizes, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::logical_not) {
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5 && a.dtype == at::kBool,
                  "GaudiRT FX: logical_not requires boolean tensor");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::copy) {
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5 && is_supported_value_dtype(a.dtype),
                  "GaudiRT FX: copy requires rank 1..5 supported tensor");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::full_like) {
      const auto& c = std::get<FxConstant>(op.parameters);
      const auto dtype = static_cast<at::ScalarType>(c.scalar_type);
      TORCH_CHECK(is_supported_value_dtype(dtype) && a.sizes.size() >= 1 && a.sizes.size() <= 5,
                  "GaudiRT FX: invalid full_like constant target");
      specs.push_back({dtype, a.sizes, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::transpose) {
      const auto& params = std::get<FxTranspose>(op.parameters);
      TORCH_CHECK(a.sizes.size() >= 2 && a.sizes.size() <= 5 &&
                  params.dim0 >= 0 && params.dim0 < static_cast<int64_t>(a.sizes.size()) &&
                  params.dim1 >= 0 && params.dim1 < static_cast<int64_t>(a.sizes.size()) &&
                  (!a.dynamic() || (params.dim0 != 0 && params.dim1 != 0)),
                  "GaudiRT FX: invalid feature transpose geometry");
      auto sizes = a.sizes;
      std::swap(sizes[params.dim0], sizes[params.dim1]);
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::reshape) {
      TORCH_CHECK(!a.sizes.empty() && a.sizes.size() <= 5, "GaudiRT FX: invalid reshape input");
      const auto& dims = std::get<FxShape>(op.parameters).dimensions;
      if (a.dynamic()) {
        TORCH_CHECK(dims.size() <= 4, "GaudiRT FX: invalid reshape rank");
        int64_t source_width = 1, target_width = 1;
        for (size_t i = 1; i < a.sizes.size(); ++i) {
          TORCH_CHECK(source_width <= INT64_MAX / a.sizes[i], "GaudiRT FX: reshape input is too large");
          source_width *= a.sizes[i];
        }
        std::vector<int64_t> sizes{-1};
        for (auto size : dims) {
          TORCH_CHECK(size > 0 && target_width <= INT64_MAX / size, "GaudiRT FX: reshape output is too large");
          target_width *= size;
          sizes.push_back(size);
        }
        TORCH_CHECK(sizes.size() <= 5 && source_width == target_width,
                    "GaudiRT FX: reshape changes the token width");
        specs.push_back({a.dtype, std::move(sizes), true});
      } else {
        TORCH_CHECK(!dims.empty() && dims.size() <= 5, "GaudiRT FX: invalid reshape rank");
        int64_t source_numel = 1, target_numel = 1;
        for (auto s : a.sizes) {
          TORCH_CHECK(source_numel <= INT64_MAX / s, "GaudiRT FX: reshape overflow");
          source_numel *= s;
        }
        for (auto s : dims) {
          TORCH_CHECK(s > 0 && target_numel <= INT64_MAX / s, "GaudiRT FX: invalid static reshape dim");
          target_numel *= s;
        }
        TORCH_CHECK(source_numel == target_numel, "GaudiRT FX: static reshape element count mismatch");
        specs.push_back({a.dtype, dims, false});
      }
      continue;
    }
    if (op.op == FxOp::expand) {
      const auto& dims = std::get<FxShape>(op.parameters).dimensions;
      TORCH_CHECK(dims.size() >= a.sizes.size() && dims.size() <= 5,
                  "GaudiRT FX: expand rank must be >= source rank and <= 5");
      const size_t offset = dims.size() - a.sizes.size();
      for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t src = i >= offset ? a.sizes[i - offset] : 1;
        const int64_t dst = dims[i];
        if (i == 0 && dst == -1) {
          TORCH_CHECK(src == -1 || src == 1, "GaudiRT FX: expand dynamic dim requires source dim 1 or -1");
        } else {
          TORCH_CHECK(dst > 0 && (src == dst || src == 1),
                      "GaudiRT FX: incompatible expand dimension");
        }
      }
      specs.push_back({a.dtype, dims, dims[0] == -1});
      continue;
    }
    if (op.op == FxOp::concat) {
      TORCH_CHECK(op.inputs.size() >= 2 && a.sizes.size() >= 1 && a.sizes.size() <= 5,
                  "GaudiRT FX: invalid cat input");
      const int64_t raw_dim = std::holds_alternative<FxAxis>(op.parameters)
                                  ? std::get<FxAxis>(op.parameters).dim
                                  : static_cast<int64_t>(a.sizes.size()) - 1;
      const int64_t dim = resolve_axis(raw_dim, a.sizes.size(), "GaudiRT FX: invalid cat axis");
      TORCH_CHECK(!a.dynamic() || dim != 0, "GaudiRT FX: cannot concat along dynamic token axis");
      int64_t cat_size = 0;
      for (auto input_id : op.inputs) {
        const auto& input = specs[input_id];
        TORCH_CHECK(input.dtype == a.dtype && input.sizes.size() == a.sizes.size() &&
                    input.dynamic() == a.dynamic() &&
                    input.sizes[dim] <= INT64_MAX - cat_size,
                    "GaudiRT FX: invalid cat input geometry");
        for (size_t d = 0; d < a.sizes.size(); ++d) {
          if (static_cast<int64_t>(d) != dim) {
            TORCH_CHECK(input.sizes[d] == a.sizes[d], "GaudiRT FX: mismatched cat dimension");
          }
        }
        cat_size += input.sizes[dim];
      }
      auto out_sizes = a.sizes;
      out_sizes[dim] = cat_size;
      specs.push_back({a.dtype, std::move(out_sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::gather_rows) {
      const auto& index = specs[op.inputs[1]];
      TORCH_CHECK(a.sizes.size() >= 2 && a.sizes.size() <= 5 &&
                  (index.dtype == at::kInt || index.dtype == at::kLong) &&
                  index.sizes.size() == 1 &&
                  !(a.dynamic() && index.dynamic()),
                  "GaudiRT FX: invalid row gather geometry");
      if (!index.dynamic()) {
        TORCH_CHECK(index.sizes[0] > 0, "GaudiRT FX: empty row gather index");
        if (a.dynamic()) {
          TORCH_CHECK(index.sizes[0] <= kMaxBucketRows,
                      "GaudiRT FX: invalid validated row gather geometry");
        }
      }
      auto sizes = a.sizes;
      sizes[0] = index.dynamic() ? -1 : index.sizes[0];
      specs.push_back({a.dtype, std::move(sizes), index.dynamic()});
      continue;
    }
    if (op.op == FxOp::cast) {
      at::ScalarType dtype;
      if (std::holds_alternative<FxCastDtype>(op.parameters)) {
        dtype = static_cast<at::ScalarType>(std::get<FxCastDtype>(op.parameters).scalar_type);
        TORCH_CHECK(is_supported_value_dtype(dtype) && is_supported_value_dtype(a.dtype),
                    "GaudiRT FX: unsupported cast dtype");
      } else {
        dtype = std::get<FxCast>(op.parameters).to_float ? at::kFloat : at::kBFloat16;
        TORCH_CHECK((a.dtype == at::kBFloat16 || a.dtype == at::kFloat) && a.dtype != dtype,
                    "GaudiRT FX: invalid BF16/FP32 cast");
      }
      TORCH_CHECK(a.sizes.size() >= 1 && a.sizes.size() <= 5, "GaudiRT FX: invalid cast rank");
      specs.push_back({dtype, a.sizes, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::embedding) {
      const auto& weight = specs[op.inputs[1]];
      TORCH_CHECK((a.dtype == at::kInt || a.dtype == at::kLong) && a.dynamic() && a.sizes.size() == 1 &&
                  (weight.dtype == at::kBFloat16 || weight.dtype == at::kFloat) &&
                  !weight.dynamic() && weight.sizes.size() == 2,
                  "GaudiRT FX: invalid validated embedding geometry");
      specs.push_back({weight.dtype, {-1, weight.sizes[1]}, true});
      continue;
    }
    if (op.op == FxOp::shard_embedding) {
      const auto& weight = specs[op.inputs[1]];
      const auto& p = std::get<FxShardEmbedding>(op.parameters);
      const int64_t min_rows =
          (p.added_end > p.added_start) ? (p.added_end - p.added_offset) : (p.org_end - p.org_start);
      TORCH_CHECK((a.dtype == at::kInt || a.dtype == at::kLong) && a.dynamic() && a.sizes.size() == 1 &&
                  (weight.dtype == at::kBFloat16 || weight.dtype == at::kFloat) &&
                  !weight.dynamic() && weight.sizes.size() == 2 &&
                  weight.sizes[0] > 0 && weight.sizes[0] >= min_rows,
                  "GaudiRT FX: invalid shard_embedding geometry");
      specs.push_back({weight.dtype, {-1, weight.sizes[1]}, true});
      continue;
    }
    if (op.op == FxOp::rotary_key) {
      specs.push_back(specs[operations[op.inputs[0] - roles.size()].inputs[1]]);
      continue;
    }
    if (op.op == FxOp::moe_router_ids) {
      const auto& prod = specs[op.inputs[0]];
      const auto& mr = std::get<FxMoeRouter>(operations[op.inputs[0] - roles.size()].parameters);
      specs.push_back({at::kInt, {prod.sizes[0], static_cast<int64_t>(mr.top_k)}, prod.dynamic()});
      continue;
    }
    if (op.op == FxOp::mhc_pre_res || op.op == FxOp::mhc_mix_comb) {
      const auto& prod = specs[op.inputs[0]];
      specs.push_back({at::kFloat, {prod.sizes[0], 16}, prod.dynamic()});
      continue;
    }
    if (op.op == FxOp::mhc_pre_post || op.op == FxOp::mhc_mix_post) {
      const auto& prod = specs[op.inputs[0]];
      specs.push_back({at::kFloat, {prod.sizes[0], 4}, prod.dynamic()});
      continue;
    }
    if (op.op == FxOp::rotary) {
      const auto& params = std::get<FxRotary>(op.parameters);
      const auto& key = specs[op.inputs[1]];
      const auto& cache = specs[op.inputs[2]];
      const auto& positions = specs[op.inputs[3]];
      const auto& header = specs[op.inputs[4]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 2 &&
                  key.dtype == a.dtype && key.dynamic() && key.sizes.size() == 2 &&
                  !cache.dynamic() && cache.dtype == a.dtype && cache.sizes.size() == 2 &&
                  cache.sizes[0] >= params.context && cache.sizes[1] == params.rotary_dim &&
                  positions.dtype == at::kInt && positions.dynamic() && positions.sizes.size() == 1 &&
                  header.dtype == at::kInt && !header.dynamic() && header.sizes == std::vector<int64_t>{1} &&
                  params.head_dim <= INT32_MAX && params.rotary_dim <= params.head_dim &&
                  params.rotary_dim % 2 == 0 && a.sizes[1] % params.head_dim == 0 &&
                  key.sizes[1] % params.head_dim == 0,
                  "GaudiRT FX: invalid rotary geometry or validated metadata");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::rotary_pos) {
      const auto& params = std::get<FxRotary>(op.parameters);
      const auto& key = specs[op.inputs[1]];
      const auto& cache = specs[op.inputs[2]];
      const auto& positions = specs[op.inputs[3]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && (a.sizes.size() == 2 || a.sizes.size() == 3) &&
                  key.dtype == a.dtype && key.dynamic() == a.dynamic() &&
                  key.sizes.size() == a.sizes.size() &&
                  !cache.dynamic() && cache.dtype == a.dtype && cache.sizes.size() == 2 &&
                  cache.sizes[1] == params.rotary_dim &&
                  (positions.dtype == at::kInt || positions.dtype == at::kLong) &&
                  positions.dynamic() == a.dynamic() && positions.sizes.size() == 1 &&
                  params.head_dim > 0 && params.head_dim <= INT32_MAX &&
                  params.rotary_dim > 0 && params.rotary_dim <= params.head_dim &&
                  params.rotary_dim % 2 == 0,
                  "GaudiRT FX: invalid standalone rotary_pos geometry");
      if (a.sizes.size() == 3) {
        TORCH_CHECK(a.sizes[2] == params.head_dim && key.sizes[2] == params.head_dim,
                    "GaudiRT FX: 3D rotary_pos trailing dimension must equal head_dim");
      } else {
        TORCH_CHECK(a.sizes[1] % params.head_dim == 0 && key.sizes[1] % params.head_dim == 0,
                    "GaudiRT FX: 2D rotary_pos width must be divisible by head_dim");
      }
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::fused_residual) {
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::feature_slice) {
      const auto& p = std::get<FxSlice>(op.parameters);
      const int64_t last = a.sizes.back();
      TORCH_CHECK(a.sizes.size() >= 2 && a.sizes.size() <= 5 && p.total == last &&
                  p.start >= 0 && p.start < last && p.width > 0 && p.width <= last - p.start &&
                  (p.start > 0 || p.width < last),
                  "GaudiRT FX: invalid feature split geometry");
      auto sizes = a.sizes;
      sizes.back() = p.width;
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::slice_dim) {
      const auto& p = std::get<FxSliceDim>(op.parameters);
      const int64_t dim = resolve_axis(p.dim, a.sizes.size(), "GaudiRT FX: invalid slice_dim axis");
      TORCH_CHECK(!a.dynamic() || dim != 0, "GaudiRT FX: cannot slice dynamic token axis");
      TORCH_CHECK(p.start >= 0 && p.length > 0 && p.start <= a.sizes[dim] &&
                  p.length <= a.sizes[dim] - p.start,
                  "GaudiRT FX: slice_dim out of bounds");
      auto sizes = a.sizes;
      sizes[dim] = p.length;
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::silu_and_mul || op.op == FxOp::gelu_and_mul || op.op == FxOp::swiglu_oai) {
      if (op.op == FxOp::gelu_and_mul) {
        const auto& gm = std::get<FxGeluMul>(op.parameters);
        TORCH_CHECK(gm.approximate == 0 || gm.approximate == 1,
                    "GaudiRT FX: gelu_and_mul approximate must be 0 or 1");
      }
      TORCH_CHECK(a.dtype == at::kBFloat16 &&
                  a.sizes.size() >= 2 && a.sizes.size() <= 5 && a.sizes.back() % 2 == 0,
                  "GaudiRT FX: invalid BF16 gated activation geometry");
      auto sizes = a.sizes;
      sizes.back() /= 2;
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::apply_rope) {
      const auto& s_spec = specs[op.inputs[1]];
      const auto& c_spec = specs[op.inputs[2]];
      TORCH_CHECK((a.dtype == at::kBFloat16 || a.dtype == at::kFloat) &&
                  a.sizes.size() >= 2 && a.sizes.size() <= 4 &&
                  s_spec.sizes.size() == a.sizes.size() && c_spec.sizes.size() == a.sizes.size(),
                  "GaudiRT FX: invalid apply_rope geometry");
      specs.push_back({a.dtype, a.sizes, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::sum_dim || op.op == FxOp::mean_dim || op.op == FxOp::amax_dim) {
      const auto& r = std::get<FxReduce>(op.parameters);
      const int64_t dim = resolve_axis(r.dim, a.sizes.size(), "GaudiRT FX: invalid reduction axis");
      TORCH_CHECK(!a.dynamic() || dim != 0, "GaudiRT FX: cannot reduce along dynamic token axis");
      TORCH_CHECK(a.dtype == at::kBFloat16 || a.dtype == at::kFloat ||
                  (op.op == FxOp::sum_dim && a.dtype == at::kInt),
                  "GaudiRT FX: unsupported reduction dtype");
      auto sizes = a.sizes;
      if (r.keepdim) {
        sizes[dim] = 1;
      } else {
        TORCH_CHECK(sizes.size() > 1, "GaudiRT FX: rank-1 non-keepdim reduction requires keepdim=True");
        sizes.erase(sizes.begin() + dim);
      }
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::softmax || op.op == FxOp::log_softmax) {
      const int64_t dim = resolve_axis(std::get<FxAxis>(op.parameters).dim, a.sizes.size(),
                                       "GaudiRT FX: invalid softmax axis");
      TORCH_CHECK(!a.dynamic() || dim != 0, "GaudiRT FX: cannot softmax along dynamic token axis");
      TORCH_CHECK(a.dtype == at::kBFloat16 || a.dtype == at::kFloat,
                  "GaudiRT FX: softmax requires BF16 or FP32 tensor");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::layer_norm) {
      const auto& ln = std::get<FxLayerNorm>(op.parameters);
      TORCH_CHECK((a.dtype == at::kBFloat16 || a.dtype == at::kFloat) &&
                  a.sizes.size() >= (a.dynamic() ? 2u : 1u) && a.sizes.size() <= 5 &&
                  std::isfinite(ln.epsilon) && ln.epsilon > 0.f,
                  "GaudiRT FX: invalid layer_norm geometry or epsilon");
      const size_t expected_inputs = 1 + static_cast<size_t>(ln.has_weight) + static_cast<size_t>(ln.has_bias);
      TORCH_CHECK(op.inputs.size() == expected_inputs, "GaudiRT FX: layer_norm input count mismatch");
      for (size_t idx = 1; idx < op.inputs.size(); ++idx) {
        const auto& param = specs[op.inputs[idx]];
        TORCH_CHECK(!param.dynamic() && param.dtype == a.dtype && param.sizes.size() == 1 &&
                    param.sizes[0] == a.sizes.back(),
                    "GaudiRT FX: invalid layer_norm affine parameter");
      }
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::block_fp8_linear) {
      const auto& weight = specs[op.inputs[1]];
      const auto& scales = specs[op.inputs[2]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && (a.sizes.size() == 2 || a.sizes.size() == 3) &&
                  !weight.dynamic() && weight.dtype == at::kFloat8_e4m3fn && weight.sizes.size() == 3 &&
                  weight.sizes[0] > 0 && weight.sizes[1] > 0 && weight.sizes[1] % 128 == 0 &&
                  weight.sizes[2] == 128 && a.sizes.back() == weight.sizes[0] * 128 &&
                  !scales.dynamic() && scales.dtype == at::kFloat && scales.sizes.size() == 2 &&
                  scales.sizes[0] == weight.sizes[1] / 128 && scales.sizes[1] == weight.sizes[0],
                  "GaudiRT FX: invalid prepared block FP8 geometry");
      if (op.inputs.size() == 4) {
        const auto& bias = specs[op.inputs[3]];
        TORCH_CHECK(!bias.dynamic() && (bias.dtype == at::kBFloat16 || bias.dtype == at::kFloat) &&
                    bias.sizes.size() == 1 && bias.sizes[0] == weight.sizes[1],
                    "GaudiRT FX: invalid block FP8 bias");
      }
      auto sizes = a.sizes;
      sizes.back() = weight.sizes[1];
      specs.push_back({at::kBFloat16, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::fp8_linear) {
      const auto& weight = specs[op.inputs[1]];
      const auto& scales = specs[op.inputs[2]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && (a.sizes.size() == 2 || a.sizes.size() == 3) &&
                  !weight.dynamic() && weight.dtype == at::kFloat8_e4m3fn && weight.sizes.size() == 2 &&
                  weight.sizes[0] > 0 && weight.sizes[0] % 128 == 0 && weight.sizes[1] > 0 &&
                  weight.sizes[1] % 128 == 0 && a.sizes.back() == weight.sizes[1] &&
                  !scales.dynamic() && scales.dtype == at::kFloat && scales.sizes ==
                      std::vector<int64_t>{weight.sizes[0]}, "GaudiRT FX: invalid prepared FP8 channel geometry");
      if (op.inputs.size() == 4) {
        const auto& bias = specs[op.inputs[3]];
        TORCH_CHECK(!bias.dynamic() && (bias.dtype == at::kBFloat16 || bias.dtype == at::kFloat) &&
                    bias.sizes.size() == 1 && bias.sizes[0] == weight.sizes[0],
                    "GaudiRT FX: invalid FP8 linear bias");
      }
      auto sizes = a.sizes;
      sizes.back() = weight.sizes[0];
      specs.push_back({at::kBFloat16, std::move(sizes), a.dynamic()});
      continue;
    }
    if (op.op == FxOp::mxfp4_linear) {
      const auto& weight = specs[op.inputs[1]];
      const auto& scales = specs[op.inputs[2]];
      const int64_t k_dim = a.sizes.empty() ? 0 : a.sizes.back();
      const std::vector<int64_t> expected_scales{weight.sizes[0], k_dim / 32};
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() &&
                  a.sizes.size() >= 2 && a.sizes.size() <= 4 &&
                  k_dim >= 32 && k_dim % 32 == 0 &&
                  !weight.dynamic() && weight.dtype == at::kByte && weight.sizes.size() == 2 &&
                  weight.sizes[0] > 0 && weight.sizes[1] == k_dim / 2 &&
                  !scales.dynamic() && scales.dtype == at::kByte &&
                  scales.sizes == expected_scales,
                  "GaudiRT FX: invalid MXFP4 linear geometry");
      if (op.inputs.size() == 4) {
        const auto& bias = specs[op.inputs[3]];
        TORCH_CHECK(!bias.dynamic() && (bias.dtype == at::kBFloat16 || bias.dtype == at::kFloat) &&
                    bias.sizes.size() == 1 && bias.sizes[0] == weight.sizes[0],
                    "GaudiRT FX: invalid MXFP4 linear bias");
      }
      auto sizes = a.sizes;
      sizes.back() = weight.sizes[0];
      specs.push_back({at::kBFloat16, std::move(sizes), true});
      continue;
    }
    if (op.op == FxOp::rms_norm_gated) {
      const auto& gate = specs[op.inputs[1]];
      const auto& weight = specs[op.inputs[2]];
      const auto& rng = std::get<FxRmsNormGated>(op.parameters);
      TORCH_CHECK(a.dtype == at::kBFloat16 && gate.dtype == at::kBFloat16 &&
                  a.dynamic() == gate.dynamic() &&
                  a.sizes.size() >= 2 && a.sizes.size() <= 5 && a.sizes == gate.sizes &&
                  a.sizes.back() <= 8192 && !weight.dynamic() &&
                  (weight.dtype == at::kBFloat16 || weight.dtype == at::kFloat) &&
                  weight.sizes.size() == 1 && weight.sizes[0] == a.sizes.back() &&
                  std::isfinite(rng.epsilon) && rng.epsilon > 0 &&
                  (rng.gate_mode == 0 || rng.gate_mode == 1) &&
                  (rng.norm_before_gate == 0 || rng.norm_before_gate == 1),
                  "GaudiRT FX: invalid rms_norm_gated geometry or parameters");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::moe_router_topk) {
      const auto& mr = std::get<FxMoeRouter>(op.parameters);
      TORCH_CHECK((a.dtype == at::kBFloat16 || a.dtype == at::kFloat) && a.sizes.size() == 2,
                  "GaudiRT FX: moe_router_topk expects 2D BF16/FP32 logits");
      const int64_t experts = a.sizes[1];
      TORCH_CHECK(experts >= 1 && experts <= 2048 && mr.top_k >= 1 &&
                  mr.top_k <= std::min<int64_t>(64, experts) &&
                  (mr.scoring_mode >= 0 && mr.scoring_mode <= 2) &&
                  (mr.renormalize == 0 || mr.renormalize == 1) &&
                  (mr.has_bias == 0 || mr.has_bias == 1) &&
                  std::isfinite(mr.routed_scale),
                  "GaudiRT FX: invalid moe_router_topk configuration");
      if (mr.has_bias) {
        TORCH_CHECK(op.inputs.size() == 2, "GaudiRT FX: moe_router_topk missing bias input");
        const auto& bias = specs[op.inputs[1]];
        TORCH_CHECK(!bias.dynamic() && (bias.dtype == at::kFloat || bias.dtype == at::kBFloat16) &&
                    bias.sizes.size() == 1 && bias.sizes[0] == experts,
                    "GaudiRT FX: moe_router_topk correction_bias must be static 1D FP32/BF16 [E]");
      } else {
        TORCH_CHECK(op.inputs.size() == 1, "GaudiRT FX: unexpected bias input for moe_router_topk");
      }
      specs.push_back({at::kFloat, {a.sizes[0], static_cast<int64_t>(mr.top_k)}, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::where) {
      const auto& x = specs[op.inputs[1]];
      const auto& y = specs[op.inputs[2]];
      TORCH_CHECK(a.dtype == at::kBool && x.dtype == y.dtype && is_supported_value_dtype(x.dtype),
                  "GaudiRT FX: where requires boolean condition and matching branch dtypes");
      const auto first = broadcast_specs(a, x, x.dtype);
      specs.push_back(broadcast_specs(first, y, x.dtype));
      continue;
    }
    if (op.op == FxOp::fused_moe) {
      const auto& fm = std::get<FxFusedMoe>(op.parameters);
      const auto& w13 = specs[op.inputs[1]];
      const auto& w2 = specs[op.inputs[2]];
      const auto& topk_w = specs[op.inputs[3]];
      const auto& topk_ids = specs[op.inputs[4]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.sizes.size() == 2 &&
                  !w13.dynamic() && w13.sizes.size() == 3 &&
                  !w2.dynamic() && w2.sizes.size() == 3 &&
                  topk_w.dynamic() == a.dynamic() && topk_w.sizes.size() == 2 &&
                  (a.dynamic() || topk_w.sizes[0] == a.sizes[0]) &&
                  (topk_w.dtype == at::kFloat || topk_w.dtype == at::kBFloat16) &&
                  topk_ids.dynamic() == a.dynamic() && topk_ids.sizes.size() == 2 &&
                  (a.dynamic() || topk_ids.sizes[0] == a.sizes[0]) &&
                  (topk_ids.dtype == at::kInt || topk_ids.dtype == at::kLong),
                  "GaudiRT FX: invalid fused_moe input geometry");
      const int64_t hidden = a.sizes[1];
      const int64_t local_experts = w13.sizes[0];
      const int64_t n13 = w13.sizes[2];
      const int64_t top_k = topk_ids.sizes[1];
      TORCH_CHECK(local_experts >= 1 && n13 > 0 && n13 % 2 == 0 &&
                  w2.sizes[0] == local_experts && w2.sizes[2] == hidden &&
                  topk_w.sizes[1] == top_k && top_k >= 1 && top_k <= 64,
                  "GaudiRT FX: inconsistent fused_moe canonical [E, K, N] dimensions");
      const int64_t inter = n13 / 2;
      if (fm.quant_mode == 0) {
        TORCH_CHECK(w13.dtype == at::kBFloat16 && w2.dtype == at::kBFloat16 &&
                    w13.sizes[1] == hidden && w2.sizes[1] == inter,
                    "GaudiRT FX: invalid BF16 fused_moe weights");
      } else if (fm.quant_mode == 1) {
        const auto& s13 = specs[op.inputs[5]];
        const auto& s2 = specs[op.inputs[6]];
        const std::vector<int64_t> exp_s13{local_experts, (hidden + 127) / 128, (n13 + 127) / 128};
        const std::vector<int64_t> exp_s2{local_experts, (inter + 127) / 128, (hidden + 127) / 128};
        TORCH_CHECK(w13.dtype == at::kFloat8_e4m3fn && w2.dtype == at::kFloat8_e4m3fn &&
                    w13.sizes[1] == hidden && w2.sizes[1] == inter &&
                    !s13.dynamic() && !s2.dynamic() &&
                    s13.dtype == at::kFloat && s2.dtype == at::kFloat &&
                    s13.sizes == exp_s13 && s2.sizes == exp_s2,
                    "GaudiRT FX: invalid FP8 fused_moe weights or scales");
      } else {
        const auto& s13 = specs[op.inputs[5]];
        const auto& s2 = specs[op.inputs[6]];
        const std::vector<int64_t> exp_s13{local_experts, hidden / 32, n13};
        const std::vector<int64_t> exp_s2{local_experts, inter / 32, hidden};
        TORCH_CHECK(hidden >= 32 && hidden % 32 == 0 && inter >= 32 && inter % 32 == 0 &&
                    w13.dtype == at::kByte && w2.dtype == at::kByte &&
                    w13.sizes[1] == hidden / 2 && w2.sizes[1] == inter / 2 &&
                    !s13.dynamic() && !s2.dynamic() &&
                    s13.dtype == at::kByte && s2.dtype == at::kByte &&
                    s13.sizes == exp_s13 && s2.sizes == exp_s2,
                    "GaudiRT FX: invalid MXFP4 fused_moe weights or scales");
        if (op.inputs.size() == 9) {
          const auto& ce13 = specs[op.inputs[7]];
          const auto& ce2 = specs[op.inputs[8]];
          const std::vector<int64_t> exp_ce13{local_experts, n13};
          const std::vector<int64_t> exp_ce2{local_experts, hidden};
          TORCH_CHECK(!ce13.dynamic() && !ce2.dynamic() &&
                      ce13.dtype == at::kByte && ce2.dtype == at::kByte &&
                      ce13.sizes == exp_ce13 && ce2.sizes == exp_ce2,
                      "GaudiRT FX: invalid MXFP4 fused_moe static column exponents");
        }
      }
      specs.push_back({at::kBFloat16, {a.sizes[0], hidden}, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::gdn_attn) {
      const auto& ga = std::get<FxGdnAttn>(op.parameters);
      const auto& conv_st = specs[op.inputs[1]];
      const auto& wt = specs[op.inputs[2]];
      const auto& ag = specs[op.inputs[3]];
      const auto& bb = specs[op.inputs[4]];
      const auto& qsl = specs[op.inputs[5]];
      const auto& cidx = specs[op.inputs[6]];
      const auto& hinit = specs[op.inputs[7]];
      const auto& ssm_st = specs[op.inputs[8]];
      const int64_t h = ga.num_k_heads;
      const int64_t hv = ga.num_v_heads;
      const int64_t k = ga.head_k_dim;
      const int64_t v = ga.head_v_dim;
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 2 &&
                  h >= 1 && k >= 1 && k <= 128 && hv >= h && hv % h == 0 && v >= 1,
                  "GaudiRT FX: invalid gdn_attn input or head dimensions");
      const int64_t d_total = a.sizes[1];
      TORCH_CHECK(d_total == 2 * h * k + hv * v, "GaudiRT FX: gdn_attn mixed_qkv width mismatch");
      TORCH_CHECK(!wt.dynamic() && wt.sizes.size() == 2 && wt.sizes[0] >= 1 && wt.sizes[0] <= 9 &&
                  wt.sizes[1] == d_total && (wt.dtype == at::kFloat || wt.dtype == at::kBFloat16),
                  "GaudiRT FX: invalid gdn_attn weight_t");
      const int64_t w = wt.sizes[0];
      TORCH_CHECK(!conv_st.dynamic() && conv_st.dtype == at::kBFloat16 && conv_st.sizes.size() == 3 &&
                  conv_st.sizes[0] >= 1 && conv_st.sizes[1] == d_total && conv_st.sizes[2] >= w - 1,
                  "GaudiRT FX: invalid gdn_attn conv_state");
      const bool is_kda = (ga.is_kda != 0);
      const std::vector<int64_t> exp_ag =
          is_kda ? std::vector<int64_t>{-1, hv, k} : std::vector<int64_t>{-1, hv};
      const std::vector<int64_t> exp_bb{-1, hv};
      TORCH_CHECK(ag.dynamic() && ag.sizes == exp_ag &&
                  bb.dynamic() && bb.sizes == exp_bb &&
                  (ag.dtype == at::kFloat || ag.dtype == at::kBFloat16) &&
                  (bb.dtype == at::kFloat || bb.dtype == at::kBFloat16),
                  "GaudiRT FX: invalid gdn_attn a_or_g or b_or_beta");
      TORCH_CHECK(!cidx.dynamic() && cidx.sizes.size() == 1 &&
                  cidx.sizes[0] >= 1 && cidx.sizes[0] <= INT32_MAX &&
                  (cidx.dtype == at::kInt || cidx.dtype == at::kLong),
                  "GaudiRT FX: gdn_attn cache_indices must be static 1D I32/I64");
      const int64_t b_cap = cidx.sizes[0];
      TORCH_CHECK(!qsl.dynamic() && qsl.sizes == std::vector<int64_t>{b_cap + 1} &&
                  (qsl.dtype == at::kInt || qsl.dtype == at::kLong) &&
                  !hinit.dynamic() && hinit.sizes == std::vector<int64_t>{b_cap} &&
                  (hinit.dtype == at::kInt || hinit.dtype == at::kLong),
                  "GaudiRT FX: gdn_attn static metadata shape mismatch");
      TORCH_CHECK(!ssm_st.dynamic() && ssm_st.sizes.size() == 4 && ssm_st.sizes[0] >= 1 &&
                  ssm_st.sizes[1] == hv && ssm_st.sizes[2] == v && ssm_st.sizes[3] == k &&
                  (ssm_st.dtype == at::kFloat || ssm_st.dtype == at::kBFloat16),
                  "GaudiRT FX: invalid gdn_attn ssm_state");
      size_t cursor = 9;
      if (ga.has_bias) {
        const auto& bias = specs[op.inputs[cursor++]];
        TORCH_CHECK(!bias.dynamic() && bias.sizes == std::vector<int64_t>{d_total} &&
                    (bias.dtype == at::kFloat || bias.dtype == at::kBFloat16),
                    "GaudiRT FX: invalid gdn_attn bias");
      }
      if (ga.fuse_gating) {
        const auto& alog = specs[op.inputs[cursor++]];
        const auto& dtb = specs[op.inputs[cursor++]];
        const std::vector<int64_t> exp_dtb =
            is_kda ? std::vector<int64_t>{hv, k} : std::vector<int64_t>{hv};
        TORCH_CHECK(!alog.dynamic() && alog.sizes == std::vector<int64_t>{hv} &&
                    (alog.dtype == at::kFloat || alog.dtype == at::kBFloat16) &&
                    !dtb.dynamic() && dtb.sizes == exp_dtb &&
                    (dtb.dtype == at::kFloat || dtb.dtype == at::kBFloat16),
                    "GaudiRT FX: invalid gdn_attn A_log or dt_bias");
      }
      specs.push_back({at::kBFloat16, {-1, hv, v}, true});
      continue;
    }
    if (op.op == FxOp::rms_norm) {
      const auto& rms = std::get<FxRmsNorm>(op.parameters);
      TORCH_CHECK((a.dtype == at::kBFloat16 || a.dtype == at::kFloat) &&
                  a.sizes.size() >= (a.dynamic() ? 2u : 1u) && a.sizes.size() <= 5 &&
                  std::isfinite(rms.epsilon) && rms.epsilon > 0 &&
                  std::isfinite(rms.weight_offset),
                  "GaudiRT FX: invalid RMSNorm geometry or parameters");
      if (op.inputs.size() == 2) {
        const auto& w = specs[op.inputs[1]];
        TORCH_CHECK(!w.dynamic() && w.dtype == a.dtype && w.sizes.size() == 1 &&
                    w.sizes[0] == a.sizes.back(),
                    "GaudiRT FX: invalid RMSNorm affine weight");
      } else {
        TORCH_CHECK(op.inputs.size() == 1, "GaudiRT FX: invalid RMSNorm input count");
      }
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::adaln_modulate) {
      const auto& p = std::get<FxAdalnModulate>(op.parameters);
      const auto& mod = specs[op.inputs[1]];
      const auto& idx = specs[op.inputs[2]];
      const bool ok_rank = (a.sizes.size() == 2) ||
                           (a.sizes.size() == 3 && !a.dynamic() && a.sizes[0] == 1);
      const int64_t width = a.sizes.back();
      const int64_t rows = a.sizes.size() == 2 ? a.sizes[0] : a.sizes[1];
      TORCH_CHECK(a.dtype == at::kBFloat16 && ok_rank &&
                  width >= 128 && width <= 16384 && (width % 128) == 0 &&
                  !mod.dynamic() && mod.dtype == at::kBFloat16 && mod.sizes.size() == 2 &&
                  mod.sizes[0] > 0 && mod.sizes[1] > 0 && (mod.sizes[1] % width) == 0 &&
                  (idx.dtype == at::kInt || idx.dtype == at::kLong) && idx.sizes.size() == 1 &&
                  idx.dynamic() == a.dynamic() && (a.dynamic() || idx.sizes[0] == rows) &&
                  std::isfinite(p.epsilon) && p.epsilon >= 0.0f &&
                  p.shift_chunk >= 0 && p.scale_chunk >= 0 &&
                  p.shift_chunk < (mod.sizes[1] / width) &&
                  p.scale_chunk < (mod.sizes[1] / width) &&
                  (p.has_gamma == 0 || p.has_gamma == 1),
                  "GaudiRT FX: invalid adaln_modulate geometry or parameters");
      if (p.has_gamma) {
        TORCH_CHECK(op.inputs.size() == 4, "GaudiRT FX: adaln_modulate missing gamma input");
        const auto& g = specs[op.inputs[3]];
        TORCH_CHECK(!g.dynamic() && g.dtype == at::kBFloat16 && g.sizes.size() == 1 &&
                    g.sizes[0] == width,
                    "GaudiRT FX: invalid adaln_modulate gamma weight");
      } else {
        TORCH_CHECK(op.inputs.size() == 3, "GaudiRT FX: unexpected gamma input for adaln_modulate");
      }
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::gated_residual_add) {
      const auto& p = std::get<FxGatedResidualAdd>(op.parameters);
      const auto& sub = specs[op.inputs[1]];
      const auto& mod = specs[op.inputs[2]];
      const auto& idx = specs[op.inputs[3]];
      const bool ok_rank = (a.sizes.size() == 2) ||
                           (a.sizes.size() == 3 && !a.dynamic() && a.sizes[0] == 1);
      const int64_t width = a.sizes.back();
      const int64_t rows = a.sizes.size() == 2 ? a.sizes[0] : a.sizes[1];
      TORCH_CHECK(a.dtype == at::kBFloat16 && sub.dtype == at::kBFloat16 &&
                  ok_rank && a.sizes == sub.sizes && a.dynamic() == sub.dynamic() &&
                  width >= 128 && width <= 16384 && (width % 128) == 0 &&
                  !mod.dynamic() && mod.dtype == at::kBFloat16 && mod.sizes.size() == 2 &&
                  mod.sizes[0] > 0 && mod.sizes[1] > 0 && (mod.sizes[1] % width) == 0 &&
                  (idx.dtype == at::kInt || idx.dtype == at::kLong) && idx.sizes.size() == 1 &&
                  idx.dynamic() == a.dynamic() && (a.dynamic() || idx.sizes[0] == rows) &&
                  p.gate_chunk >= 0 && p.gate_chunk < (mod.sizes[1] / width),
                  "GaudiRT FX: invalid gated_residual_add geometry or parameters");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::mhc_pre) {
      const auto& fn = specs[op.inputs[1]];
      const auto& scale = specs[op.inputs[2]];
      const auto& base = specs[op.inputs[3]];
      const auto& p = std::get<FxMhcPre>(op.parameters);
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.sizes.size() == 2 &&
                  a.sizes[1] > 0 && (a.sizes[1] % 512) == 0 &&
                  !fn.dynamic() && fn.dtype == at::kFloat && fn.sizes.size() == 2 &&
                  fn.sizes[0] == 24 && fn.sizes[1] == a.sizes[1] &&
                  !scale.dynamic() && scale.dtype == at::kFloat && scale.sizes.size() == 1 && scale.sizes[0] == 3 &&
                  !base.dynamic() && base.dtype == at::kFloat && base.sizes.size() == 1 && base.sizes[0] == 24 &&
                  std::isfinite(p.rms_eps) && p.rms_eps > 0.0f &&
                  std::isfinite(p.hc_pre_eps) && p.hc_pre_eps >= 0.0f &&
                  std::isfinite(p.hc_sinkhorn_eps) && p.hc_sinkhorn_eps > 0.0f &&
                  std::isfinite(p.post_mult) && p.sinkhorn_iters >= 1 && p.sinkhorn_iters <= 128,
                  "GaudiRT FX: invalid mhc_pre geometry or parameters");
      specs.push_back({at::kBFloat16, {a.sizes[0], a.sizes[1] / 4}, a.dynamic()});
      continue;
    }
    if (op.op == FxOp::mhc_post) {
      const auto& res = specs[op.inputs[1]];
      const auto& h_post = specs[op.inputs[2]];
      const auto& h_res = specs[op.inputs[3]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.sizes.size() == 2 &&
                  a.sizes[1] > 0 && (a.sizes[1] % 128) == 0 &&
                  res.dtype == at::kBFloat16 && res.dynamic() == a.dynamic() && res.sizes.size() == 2 &&
                  (a.dynamic() || res.sizes[0] == a.sizes[0]) && res.sizes[1] == 4 * a.sizes[1] &&
                  h_post.dtype == at::kFloat && h_post.dynamic() == a.dynamic() && h_post.sizes.size() == 2 &&
                  (a.dynamic() || h_post.sizes[0] == a.sizes[0]) && h_post.sizes[1] == 4 &&
                  h_res.dtype == at::kFloat && h_res.dynamic() == a.dynamic() && h_res.sizes.size() == 2 &&
                  (a.dynamic() || h_res.sizes[0] == a.sizes[0]) && h_res.sizes[1] == 16,
                  "GaudiRT FX: invalid mhc_post geometry");
      specs.push_back(res);
      continue;
    }
    if (op.op == FxOp::act_qdq_fp8_g32) {
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.sizes.size() >= 2 && a.sizes.size() <= 4 &&
                  a.sizes.back() >= 128 && (a.sizes.back() % 128) == 0,
                  "GaudiRT FX: invalid act_qdq_fp8_g32 geometry");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::mhc_mix_stats) {
      const auto& fn = specs[op.inputs[1]];
      const auto& scale = specs[op.inputs[2]];
      const auto& base = specs[op.inputs[3]];
      const auto& p = std::get<FxMhcPre>(op.parameters);
      const bool fn_f32 = (fn.dtype == at::kFloat && fn.sizes.size() == 2 && fn.sizes[0] == 24);
      const bool fn_bf16_pair = (fn.dtype == at::kBFloat16 && fn.sizes.size() == 2 && fn.sizes[0] == 48);
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 2 &&
                  a.sizes[1] > 0 && (a.sizes[1] % 512) == 0 &&
                  !fn.dynamic() && (fn_f32 || fn_bf16_pair) && fn.sizes[1] == a.sizes[1] &&
                  !scale.dynamic() && scale.dtype == at::kFloat && scale.sizes.size() == 1 && scale.sizes[0] == 3 &&
                  !base.dynamic() && base.dtype == at::kFloat && base.sizes.size() == 1 && base.sizes[0] == 24 &&
                  std::isfinite(p.rms_eps) && p.rms_eps > 0.0f &&
                  std::isfinite(p.hc_pre_eps) && p.hc_pre_eps >= 0.0f &&
                  std::isfinite(p.hc_sinkhorn_eps) && p.hc_sinkhorn_eps > 0.0f &&
                  std::isfinite(p.post_mult) && p.sinkhorn_iters >= 1 && p.sinkhorn_iters <= 128,
                  "GaudiRT FX: invalid mhc_mix_stats geometry or parameters");
      specs.push_back({at::kFloat, {-1, 4}, true});
      continue;
    }
    if (op.op == FxOp::mhc_combine) {
      const auto& pre = specs[op.inputs[1]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 2 &&
                  a.sizes[1] > 0 && (a.sizes[1] % 512) == 0 &&
                  pre.dtype == at::kFloat && pre.dynamic() && pre.sizes.size() == 2 && pre.sizes[1] == 4,
                  "GaudiRT FX: invalid mhc_combine geometry");
      specs.push_back({at::kBFloat16, {-1, a.sizes[1] / 4}, true});
      continue;
    }
    if (op.op == FxOp::engram_gate) {
      const auto& kv = specs[op.inputs[1]];
      const auto& gp = specs[op.inputs[2]];
      const auto& p = std::get<FxEngramGate>(op.parameters);
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 3 &&
                  a.sizes[1] == 4 && a.sizes[2] > 0 && (a.sizes[2] % 128) == 0 &&
                  kv.dtype == at::kBFloat16 && kv.dynamic() && kv.sizes.size() == 2 &&
                  kv.sizes[1] == 5 * a.sizes[2] &&
                  !gp.dynamic() && gp.dtype == at::kFloat && gp.sizes.size() == 2 &&
                  gp.sizes[0] == 4 && gp.sizes[1] == a.sizes[2] &&
                  std::isfinite(p.epsilon) && p.epsilon > 0.0f &&
                  std::isfinite(p.clamp_value) && p.clamp_value > 0.0f,
                  "GaudiRT FX: invalid engram_gate geometry or parameters");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::rope_tail) {
      const auto& table = specs[op.inputs[1]];
      const auto& positions = specs[op.inputs[2]];
      const auto& p = std::get<FxRopeTail>(op.parameters);
      const int64_t table_w = ((static_cast<int64_t>(p.rope_dim) + 127) / 128) * 128;
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() &&
                  (a.sizes.size() == 2 || a.sizes.size() == 3 || a.sizes.size() == 4) &&
                  a.sizes.back() >= 128 && (a.sizes.back() % 128) == 0 &&
                  p.rope_dim > 0 && (p.rope_dim % 2) == 0 && p.rope_dim <= a.sizes.back() &&
                  (p.inverse == 0 || p.inverse == 1) &&
                  !table.dynamic() && table.dtype == at::kFloat && table.sizes.size() == 2 &&
                  table.sizes[1] == table_w &&
                  (positions.dtype == at::kInt || positions.dtype == at::kLong) &&
                  positions.dynamic() && positions.sizes.size() == 1,
                  "GaudiRT FX: invalid rope_tail geometry or parameters");
      specs.push_back(a);
      continue;
    }
    if (op.op == FxOp::grouped_linear) {
      const auto& w = specs[op.inputs[1]];
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 3 &&
                  !w.dynamic() && w.dtype == at::kBFloat16 && w.sizes.size() == 3 &&
                  w.sizes[0] == a.sizes[1] && w.sizes[2] == a.sizes[2],
                  "GaudiRT FX: invalid grouped_linear geometry");
      specs.push_back({at::kBFloat16, {-1, a.sizes[1], w.sizes[1]}, true});
      continue;
    }
    if (op.op == FxOp::dsv4_key_source_select) {
      const auto& p = std::get<FxDsv4KeySourceSelect>(op.parameters);
      const auto& ql = specs[op.inputs[1]];
      const auto& ss = specs[op.inputs[2]];
      const auto& pos = specs[op.inputs[3]];
      const auto& fpos = specs[op.inputs[4]];
      const auto& wq = specs[op.inputs[6]];
      const auto& wproj = specs[op.inputs[7]];
      const auto& rpairs = specs[op.inputs[8]];
      const auto& idx_c = specs[op.inputs[9]];
      const int64_t hidden = a.sizes.size() == 2 ? a.sizes[1] : 0;
      const int64_t q_lora_rank = ql.sizes.size() == 2 ? ql.sizes[1] : 0;
      const int64_t index_heads = wproj.sizes.size() == 2 ? wproj.sizes[0] : 0;
      const int64_t index_dim = idx_c.sizes.size() == 2 ? idx_c.sizes[1] : 0;
      const int64_t cache_rows = static_cast<int64_t>(p.sequences) * static_cast<int64_t>(p.slot_capacity);
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 2 && hidden > 0 &&
                  ql.dtype == at::kBFloat16 && ql.dynamic() && ql.sizes.size() == 2 && q_lora_rank > 0 &&
                  ss.dynamic() && ss.sizes.size() == 1 && (ss.dtype == at::kInt || ss.dtype == at::kLong) &&
                  pos.dynamic() && pos.sizes.size() == 1 && (pos.dtype == at::kInt || pos.dtype == at::kLong) &&
                  fpos.dynamic() && fpos.sizes.size() == 1 && (fpos.dtype == at::kInt || fpos.dtype == at::kLong) &&
                  op.inputs[5] < static_cast<int64_t>(roles.size()) && roles[op.inputs[5]] == kHostScalarMetaRole &&
                  !wq.dynamic() && wq.dtype == at::kBFloat16 && wq.sizes.size() == 2 &&
                  !wproj.dynamic() && wproj.dtype == at::kBFloat16 && wproj.sizes.size() == 2 &&
                  wproj.sizes[1] == hidden && index_heads > 0 &&
                  !rpairs.dynamic() && rpairs.dtype == at::kFloat && rpairs.sizes.size() == 2 &&
                  rpairs.sizes[1] == 128 &&
                  !idx_c.dynamic() && idx_c.dtype == at::kBFloat16 && idx_c.sizes.size() == 2 &&
                  idx_c.sizes[0] == cache_rows && index_dim >= 128 && (index_dim % 128) == 0 &&
                  wq.sizes[0] == index_heads * index_dim && wq.sizes[1] == q_lora_rank,
                  "GaudiRT FX: invalid dsv4_key_source_select geometry");
      if (p.has_compressor) {
        const auto& wkv = specs[op.inputs[10]];
        const auto& cnorm = specs[op.inputs[11]];
        const auto& wk = specs[op.inputs[12]];
        const auto& knorm = specs[op.inputs[13]];
        const auto& rtbl = specs[op.inputs[14]];
        const auto& comp_c = specs[op.inputs[15]];
        const int64_t key_width = comp_c.sizes.size() == 2 ? comp_c.sizes[1] : 0;
        const std::vector<int64_t> exp_wkv{key_width, hidden};
        const std::vector<int64_t> exp_cnorm{key_width};
        const std::vector<int64_t> exp_wk{index_dim, key_width};
        const std::vector<int64_t> exp_knorm{index_dim};
        TORCH_CHECK(!comp_c.dynamic() && comp_c.dtype == at::kBFloat16 && comp_c.sizes.size() == 2 &&
                    comp_c.sizes[0] == cache_rows && key_width >= 128 && (key_width % 128) == 0 &&
                    !wkv.dynamic() && wkv.dtype == at::kBFloat16 && wkv.sizes == exp_wkv &&
                    !cnorm.dynamic() && cnorm.dtype == at::kBFloat16 && cnorm.sizes == exp_cnorm &&
                    !wk.dynamic() && wk.dtype == at::kBFloat16 && wk.sizes == exp_wk &&
                    !knorm.dynamic() && knorm.dtype == at::kBFloat16 && knorm.sizes == exp_knorm &&
                    !rtbl.dynamic() && rtbl.dtype == at::kFloat && rtbl.sizes == rpairs.sizes,
                    "GaudiRT FX: invalid dsv4_key_source_select compressor geometry");
        if (p.pooled) {
          const auto& wgate = specs[op.inputs[16]];
          const auto& ckv = specs[op.inputs[17]];
          const auto& csc = specs[op.inputs[18]];
          const std::vector<int64_t> exp_st{p.sequences, p.ratio, key_width};
          TORCH_CHECK(!wgate.dynamic() && wgate.dtype == at::kBFloat16 && wgate.sizes == exp_wkv &&
                      !ckv.dynamic() && ckv.dtype == at::kFloat && ckv.sizes == exp_st &&
                      !csc.dynamic() && csc.dtype == at::kFloat && csc.sizes == exp_st,
                      "GaudiRT FX: invalid dsv4_key_source_select pooled state geometry");
        }
      }
      specs.push_back({at::kInt, {-1, static_cast<int64_t>(p.top_k)}, true});
      continue;
    }
    if (op.op == FxOp::dsv4_sparse_attn) {
      const auto& p = std::get<FxDsv4SparseAttn>(op.parameters);
      const auto& kv = specs[op.inputs[1]];
      const auto& ss = specs[op.inputs[2]];
      const auto& pos = specs[op.inputs[3]];
      const auto& fpos = specs[op.inputs[4]];
      const auto& sink = specs[op.inputs[5]];
      const auto& pool = specs[op.inputs[6]];
      const int64_t num_heads = a.sizes.size() == 3 ? a.sizes[1] : 0;
      const int64_t head_dim = a.sizes.size() == 3 ? a.sizes[2] : 0;
      const int64_t step_base = static_cast<int64_t>(p.sequences) * static_cast<int64_t>(p.window_size);
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && a.sizes.size() == 3 &&
                  num_heads > 0 && head_dim >= 128 && (head_dim % 128) == 0 &&
                  kv.dtype == at::kBFloat16 && kv.dynamic() && kv.sizes.size() == 2 && kv.sizes[1] == head_dim &&
                  ss.dynamic() && ss.sizes.size() == 1 && (ss.dtype == at::kInt || ss.dtype == at::kLong) &&
                  pos.dynamic() && pos.sizes.size() == 1 && (pos.dtype == at::kInt || pos.dtype == at::kLong) &&
                  fpos.dynamic() && fpos.sizes.size() == 1 && (fpos.dtype == at::kInt || fpos.dtype == at::kLong) &&
                  !sink.dynamic() && sink.dtype == at::kFloat && sink.sizes == std::vector<int64_t>{num_heads} &&
                  !pool.dynamic() && pool.dtype == at::kBFloat16 && pool.sizes.size() == 2 &&
                  pool.sizes[1] == head_dim && pool.sizes[0] > step_base,
                  "GaudiRT FX: invalid dsv4_sparse_attn geometry");
      if (p.has_comp) {
        const auto& comp_c = specs[op.inputs[7]];
        const auto& sel = specs[op.inputs[8]];
        TORCH_CHECK(!comp_c.dynamic() && comp_c.dtype == at::kBFloat16 && comp_c.sizes.size() == 2 &&
                    comp_c.sizes[1] == head_dim &&
                    sel.dynamic() && sel.sizes.size() == 2 && sel.sizes[1] > 0 &&
                    (sel.dtype == at::kInt || sel.dtype == at::kLong),
                    "GaudiRT FX: invalid dsv4_sparse_attn compressed cache or selection geometry");
      }
      specs.push_back(a);
      continue;
    }
    const auto& b = specs[op.inputs[1]];
    TORCH_CHECK(a.dtype == b.dtype, "GaudiRT FX: input dtype mismatch");
    if (op.op == FxOp::fused_add_rms_norm) {
      const auto& weight = specs[op.inputs[2]];
      const auto& rms = std::get<FxRmsNorm>(op.parameters);
      TORCH_CHECK(a.dtype == at::kBFloat16 && a.dynamic() && b.dynamic() &&
                  a.sizes.size() >= 2 && a.sizes.size() <= 5 &&
                  a.sizes == b.sizes && a.sizes.back() <= 8192 && !weight.dynamic() &&
                  weight.dtype == a.dtype && weight.sizes.size() == 1 &&
                  weight.sizes[0] == a.sizes.back() &&
                  std::isfinite(rms.epsilon) && rms.epsilon > 0 &&
                  std::isfinite(rms.weight_offset),
                  "GaudiRT FX: invalid fused RMSNorm geometry or parameters");
      specs.push_back(a);
    } else if (op.op == FxOp::linear) {
      const bool transposed = std::get<FxLinear>(op.parameters).transpose_weight;
      TORCH_CHECK(a.sizes.size() >= 2 && a.sizes.size() <= 4 && !b.dynamic() && b.sizes.size() == 2 &&
                  a.sizes.back() == b.sizes[transposed ? 1 : 0], "GaudiRT FX: invalid linear geometry");
      const auto output_width = b.sizes[transposed ? 0 : 1];
      if (op.inputs.size() == 3) {
        const auto& bias = specs[op.inputs[2]];
        TORCH_CHECK(!bias.dynamic() && bias.sizes.size() == 1 && bias.sizes[0] == output_width &&
                    bias.dtype == a.dtype, "GaudiRT FX: invalid linear bias");
      }
      auto sizes = a.sizes;
      sizes.back() = output_width;
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
    } else if (op.op == FxOp::bmm) {
      TORCH_CHECK(a.dynamic() == b.dynamic() && a.sizes.size() >= 3 && a.sizes.size() <= 5 &&
                  b.sizes.size() == a.sizes.size() &&
                  std::equal(a.sizes.begin(), a.sizes.end() - 2, b.sizes.begin()) &&
                  a.sizes.back() == b.sizes[b.sizes.size() - 2], "GaudiRT FX: invalid batch GEMM geometry");
      auto sizes = a.sizes;
      sizes.back() = b.sizes.back();
      specs.push_back({a.dtype, std::move(sizes), a.dynamic()});
    } else if (op.op == FxOp::add || op.op == FxOp::sub || op.op == FxOp::mul ||
               op.op == FxOp::div || op.op == FxOp::minimum || op.op == FxOp::maximum) {
      if (op.op == FxOp::div) {
        TORCH_CHECK(a.dtype == at::kBFloat16 || a.dtype == at::kFloat,
                    "GaudiRT FX: div requires BF16 or FP32 tensor");
      } else if (op.op == FxOp::minimum || op.op == FxOp::maximum) {
        TORCH_CHECK(a.dtype == at::kBFloat16 || a.dtype == at::kFloat || a.dtype == at::kInt,
                    "GaudiRT FX: minimum/maximum requires BF16, FP32, or I32");
      } else {
        TORCH_CHECK(a.dtype == at::kBFloat16 || a.dtype == at::kFloat ||
                    a.dtype == at::kInt || a.dtype == at::kLong,
                    "GaudiRT FX: binary arithmetic requires BF16, FP32, I32, or I64");
      }
      specs.push_back(broadcast_specs(a, b, a.dtype));
    } else if (op.op == FxOp::eq || op.op == FxOp::ne || op.op == FxOp::lt ||
               op.op == FxOp::le || op.op == FxOp::gt || op.op == FxOp::ge) {
      TORCH_CHECK(is_supported_value_dtype(a.dtype), "GaudiRT FX: unsupported comparison dtype");
      specs.push_back(broadcast_specs(a, b, at::kBool));
    } else if (op.op == FxOp::logical_and || op.op == FxOp::logical_or) {
      TORCH_CHECK(a.dtype == at::kBool, "GaudiRT FX: logical op requires boolean inputs");
      specs.push_back(broadcast_specs(a, b, at::kBool));
    } else if (op.op == FxOp::bitwise_and || op.op == FxOp::bitwise_or) {
      TORCH_CHECK(a.dtype == at::kInt || a.dtype == at::kBool,
                  "GaudiRT FX: bitwise op requires I32 or boolean inputs");
      specs.push_back(broadcast_specs(a, b, a.dtype));
    } else {
      TORCH_CHECK(false, "GaudiRT FX: unsupported operation");
    }
  }
  for (auto id : outputs) normalized << "o" << id << ";";
  const auto text = normalized.str();
  return {std::move(specs), gaudirt::common::sha256_bytes(
                                reinterpret_cast<const uint8_t*>(text.data()), text.size())};
}

}  // namespace gaudirt::generic
