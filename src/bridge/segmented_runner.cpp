// SPDX-License-Identifier: Apache-2.0
#include "segmented_runner.hpp"

#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "cold_recipe.hpp"
#include "collective_gather.hpp"
#include "eager_copy.hpp"
#include "gdn_ops.hpp"
#include "graph_builder.hpp"
#include "moe_ops.hpp"
#include "paged_attention.hpp"
#include "sdpa_ops.hpp"
#include "temporaries.hpp"
#include "gaudirt/common/sha256.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <perf_lib_layer_params.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <type_traits>

namespace gaudirt::generic {
namespace {

template <class... Ts>
struct Overloaded : Ts... { using Ts::operator()...; };
template <class... Ts>
Overloaded(Ts...) -> Overloaded<Ts...>;

uint32_t round_static_bucket_elements(uint64_t exact) {
  if (exact == 0 || exact > (1ULL << 30)) return 0;
  const uint64_t padded = std::max<uint64_t>(256, std::bit_ceil(exact));
  return padded <= UINT32_MAX ? static_cast<uint32_t>(padded) : 0;
}

at::Tensor allocate_collective_output(
    const at::Tensor& src, CollectiveKind kind, int world_size,
    bool dynamic_output, bool allow_reusable_pool, SegmentOutputPool::Frame* frame,
    uint32_t* out_bucket_elems) {
  const auto dtype = src.scalar_type();
  *out_bucket_elems = 0;

  std::vector<int64_t> out_sizes(src.sizes().begin(), src.sizes().end());
  TORCH_CHECK(!out_sizes.empty(), "GaudiRT collective: scalar tensor unsupported in SegmentedRunner");

  switch (kind) {
    case CollectiveKind::AllReduce:
      break;
    case CollectiveKind::AllGather:
      out_sizes[0] *= world_size;
      break;
    case CollectiveKind::AllGatherDimLast:
      out_sizes.back() *= world_size;
      break;
    case CollectiveKind::ReduceScatter:
      TORCH_CHECK(out_sizes[0] % world_size == 0,
                  "GaudiRT collective: ReduceScatter dim 0 (", out_sizes[0],
                  ") not divisible by world_size ", world_size);
      out_sizes[0] /= world_size;
      break;
    case CollectiveKind::AllToAll:
      TORCH_CHECK(out_sizes[0] % world_size == 0,
                  "GaudiRT collective: AllToAll dim 0 (", out_sizes[0],
                  ") not divisible by world_size ", world_size);
      break;
  }

  const int64_t src_m = src.size(0);
  const int64_t out_m = out_sizes[0];
  const int64_t bucket_ref_m = (kind == CollectiveKind::AllGather) ? src_m : out_m;
  if (dynamic_output && bucket_ref_m > 0 && bucket_ref_m <= kMaxBucketRows) {
    int64_t width = 1;
    for (size_t d = 1; d < out_sizes.size(); ++d) width *= out_sizes[d];
    const uint32_t base_bucket = std::bit_ceil(static_cast<uint32_t>(bucket_ref_m));
    const uint32_t bucket = (kind == CollectiveKind::AllGather)
                                ? (static_cast<uint32_t>(world_size) * base_bucket)
                                : base_bucket;
    const uint64_t total_bucket_elems = static_cast<uint64_t>(bucket) * static_cast<uint64_t>(width);
    if (total_bucket_elems <= UINT32_MAX) {
      *out_bucket_elems = static_cast<uint32_t>(total_bucket_elems);
    }

    const bool same_m_as_src = (kind == CollectiveKind::AllReduce || kind == CollectiveKind::AllToAll);
    if (frame && allow_reusable_pool && same_m_as_src) {
      frame->outputs.prepare(bucket);
      auto full_sizes = out_sizes;
      full_sizes[0] = bucket;
      auto stored = frame->outputs.acquire(src, dtype, full_sizes, true, width);
      return out_m == static_cast<int64_t>(bucket) ? stored : stored.narrow(0, 0, out_m);
    }
    auto raw = bucket_output(src, dtype, bucket, out_m, width);
    return out_sizes.size() == 2 ? raw : raw.view(out_sizes);
  }

  const uint64_t exact_out_elems = [&]() {
    uint64_t n = 1;
    for (int64_t s : out_sizes) n *= static_cast<uint64_t>(s);
    return n;
  }();
  *out_bucket_elems = round_static_bucket_elements(exact_out_elems);

  if (frame && allow_reusable_pool) {
    return frame->outputs.acquire(src, dtype, out_sizes, false, 0);
  }
  return at::empty(out_sizes, src.options());
}

namespace {
// The address-level view of a registry group: what all_gather() reads.
GatherGroup gather_group(const CommGroup& grp) {
  return GatherGroup{grp.comm, static_cast<uint64_t>(grp.rank),
                     static_cast<uint64_t>(grp.world_size)};
}
}  // namespace

void launch_segment_collective(
    Context& ctx, CommGroup& grp, CollectiveKind kind,
    const at::Tensor& src, const at::Tensor& dst, bool src_trusted,
    uint32_t bucket_elems, bool use_comm_stream) {
  TORCH_CHECK(src.defined() && src.device().is_privateuseone() &&
                  src.device().index() == ctx.device_index && src.is_contiguous(),
              "GaudiRT collective: input must be contiguous on gaudirt:", ctx.device_index);

  synStreamHandle compute_stream = ctx.stream();
  const int W = grp.world_size;
  const uint64_t src_bytes = static_cast<uint64_t>(src.numel()) * src.element_size();
  const uint64_t src_addr = reinterpret_cast<uint64_t>(src.data_ptr());
  const uint64_t dst_addr = reinterpret_cast<uint64_t>(dst.data_ptr());

  if (!src_trusted && src_bytes > 0) {
    const auto& alloc = validated_program_input(src, ctx);
    if (alloc.stream != compute_stream) {
      if (alloc.kind == AllocationKind::graph) ctx.graph_pool->record_stream(src_addr, compute_stream);
      else ctx.allocator.record_stream(src_addr, compute_stream);
    }
  }

  if (src_bytes == 0) return;
  if (W == 1) {
    if (dst_addr != src_addr) {
      runtime::PinnedHostPool::copy_d2d(dst_addr, src_addr, src_bytes, compute_stream, true);
    }
    return;
  }

  synStreamHandle exec_stream = use_comm_stream ? grp.comm_stream : compute_stream;
  if (use_comm_stream) {
    grp.compute_to_comm.record(compute_stream);
    grp.compute_to_comm.wait(grp.comm_stream);
    CommunicatorRegistry::record_tensor_on_stream(ctx, src, grp.comm_stream);
    CommunicatorRegistry::record_tensor_on_stream(ctx, dst, grp.comm_stream);
  }

  auto& reg = communicator_registry(ctx);
  const auto dtype = src.scalar_type();
  const auto src_elems = static_cast<uint64_t>(src.numel());
  const auto dst_elems = static_cast<uint64_t>(dst.numel());

  switch (kind) {
    case CollectiveKind::AllReduce: {
      const auto xfer = CommunicatorRegistry::resolve_hccl_transfer(src_elems, dtype, true);
      if (CommunicatorRegistry::should_gather_reduce(src_elems, bucket_elems, W, dtype)) {
        const uint64_t gather_bytes =
            static_cast<uint64_t>(W) * bucket_elems * static_cast<uint64_t>(src.element_size());
        const uint64_t scratch = reg.ensure_scratch(ctx, grp, gather_bytes, exec_stream);
        CommunicatorRegistry::check_hccl(
            all_gather(gather_group(grp), reinterpret_cast<uint64_t>(src.data_ptr()), scratch,
                       xfer.count, xfer.dtype, exec_stream),
            "hcclAllGather(segment_gather_reduce)");
        CommunicatorRegistry::launch_rank_sum(
            ctx, scratch, dst_addr, src_elems, bucket_elems,
            static_cast<uint32_t>(W), dtype, exec_stream);
      } else {
        CommunicatorRegistry::check_hccl(
            hcclAllReduce(src.data_ptr(), dst.data_ptr(), xfer.count,
                          xfer.dtype, hcclSum, grp.comm, exec_stream),
            "hcclAllReduce(segment)");
      }
      break;
    }
    case CollectiveKind::AllGather: {
      const auto xfer = CommunicatorRegistry::resolve_hccl_transfer(src_elems, dtype, false);
      CommunicatorRegistry::check_hccl(
          all_gather(gather_group(grp), reinterpret_cast<uint64_t>(src.data_ptr()), dst_addr,
                     xfer.count, xfer.dtype, exec_stream),
          "hcclAllGather(segment)");
      break;
    }
    case CollectiveKind::AllGatherDimLast: {
      const auto xfer = CommunicatorRegistry::resolve_hccl_transfer(src_elems, dtype, false);
      const uint64_t cols = static_cast<uint64_t>(src.size(-1));
      const uint64_t batch_rows = cols > 0 ? (src_elems / cols) : 0;
      if (batch_rows <= 1) {
        // When B == 1, [W, 1, cols] and [1, W * cols] have identical memory layout.
        CommunicatorRegistry::check_hccl(
            all_gather(gather_group(grp), reinterpret_cast<uint64_t>(src.data_ptr()), dst_addr,
                       xfer.count, xfer.dtype, exec_stream),
            "hcclAllGather(dim_last_b1)");
      } else {
        const uint64_t gather_bytes = dst_elems * static_cast<uint64_t>(src.element_size());
        const uint64_t scratch = reg.ensure_scratch(ctx, grp, gather_bytes, exec_stream);
        CommunicatorRegistry::check_hccl(
            all_gather(gather_group(grp), reinterpret_cast<uint64_t>(src.data_ptr()), scratch,
                       xfer.count, xfer.dtype, exec_stream),
            "hcclAllGather(dim_last)");
        CommunicatorRegistry::launch_gather_transpose(
            ctx, scratch, dst_addr, static_cast<uint64_t>(W), batch_rows, cols, dtype, exec_stream);
      }
      break;
    }
    case CollectiveKind::ReduceScatter: {
      const auto xfer = CommunicatorRegistry::resolve_hccl_transfer(dst_elems, dtype, true);
      CommunicatorRegistry::check_hccl(
          hcclReduceScatter(src.data_ptr(), dst.data_ptr(), xfer.count,
                            xfer.dtype, hcclSum, grp.comm, exec_stream),
          "hcclReduceScatter(segment)");
      break;
    }
    case CollectiveKind::AllToAll: {
      const uint64_t elem_bytes = static_cast<uint64_t>(src.element_size());
      const uint64_t per_rank_bytes = (src_elems / static_cast<uint64_t>(W)) * elem_bytes;
      TORCH_CHECK(per_rank_bytes % 2 == 0,
                  "GaudiRT collective: segment AllToAll requires an even per-rank byte count, got ",
                  per_rank_bytes);
      auto xfer = CommunicatorRegistry::resolve_hccl_transfer(src_elems, dtype, false);
      if (xfer.count % static_cast<size_t>(W) != 0) {
        xfer = {static_cast<size_t>((src_elems * elem_bytes) / 2), hcclBfloat16};
      }
      CommunicatorRegistry::check_hccl(
          hcclAlltoAll(src.data_ptr(), dst.data_ptr(), xfer.count,
                       xfer.dtype, grp.comm, exec_stream),
          "hcclAlltoAll(segment)");
      break;
    }
  }

  if (use_comm_stream) {
    grp.comm_to_compute.record(grp.comm_stream);
  }
}

bool supported_gather_rows_dtype(at::ScalarType dtype) {
  return dtype == at::kBFloat16 || dtype == at::kFloat || dtype == at::kInt;
}

ColdRecipe& dynamic_gather_rows_recipe(Context& ctx, uint64_t width, at::ScalarType src_dtype,
                                       bool idx_is_i64) {
  TORCH_CHECK(supported_gather_rows_dtype(src_dtype),
              "GaudiRT FX: dynamic gather_rows supports only bf16, float32, and int32 sources");
  const auto type = cast_type(src_dtype);
  const std::string structure = "fx_dyn_gather_rows_v1:" + std::string(type.name) + ":" +
                                std::to_string(width) + ":" + (idx_is_i64 ? "i64" : "i32");
  const auto digest = common::sha256_bytes(
      reinterpret_cast<const uint8_t*>(structure.data()), structure.size());
  const std::string key = "fx_dyn_gather_rows_" + digest;
  if (auto found = ctx.cold_recipes.find(key); found != ctx.cold_recipes.end()) {
    return *found->second;
  }
  auto recipe = std::make_unique<ColdRecipe>(3);
  SynapseGraphBuilder builder("dgath_" + digest.substr(0, 10), *recipe);
  const uint64_t max_rows = static_cast<uint64_t>(kMaxBucketRows);
  synTensor src = builder.tensor(type.syn, {width, max_rows}, 0, -1, 0, true, {width, 1ULL});
  synTensor idx = builder.tensor(idx_is_i64 ? syn_type_int64 : syn_type_int32,
                                 {max_rows}, 1, -1, 0, true, {1ULL});
  synTensor dst = builder.tensor(type.syn, {width, max_rows}, 2, -1, 0, true, {width, 1ULL});
  if (idx_is_i64) {
    synTensor idx_i32 = builder.tensor(syn_type_int32, {max_rows}, -1, -1, 0, true, {1ULL});
    ns_CastKernel::ParamsV3 cast{};
    cast.round_mode = CAST_ROUND_HALF_NE;
    builder.node(NodeSpec{"cast_i64_to_i32", {idx}, {idx_i32}, cast});
    idx = idx_i32;
  }
  ns_GatherKernel::ParamsV2 params{};
  params.axis = 1;
  params.batchDims = 0;
  builder.node(NodeSpec{"gather_fwd_" + std::string(type.name), {src, idx}, {dst}, params});
  builder.compile(ctx.cache, key);
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT FX: duplicate dynamic gather_rows recipe");
  return *it->second;
}

at::Tensor launch_segment_gather_rows(Context& ctx, at::Tensor source, at::Tensor indices) {
  TORCH_CHECK(source.device().type() == c10::kPrivateUse1 &&
              source.device().index() == ctx.device_index &&
              indices.device() == source.device(),
              "GaudiRT FX: dynamic gather_rows tensors must live on the active device");
  TORCH_CHECK(source.dim() == 2 && source.size(0) > 0 && source.size(0) <= kMaxBucketRows &&
              source.size(1) > 0 && supported_gather_rows_dtype(source.scalar_type()),
              "GaudiRT FX: invalid dynamic gather_rows source tensor");
  TORCH_CHECK(indices.dim() == 1 && indices.size(0) > 0 && indices.size(0) <= kMaxBucketRows &&
              (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
              "GaudiRT FX: invalid dynamic gather_rows index tensor");
  const int64_t src_rows = source.size(0);
  const int64_t width = source.size(1);
  const int64_t idx_rows = indices.size(0);
  if (!source.is_contiguous() || address_of(source, ctx) % runtime::BlockCachingAllocator::kAlignment != 0) {
    auto staged = at::empty(source.sizes(), source.options());
    copy(staged, source, true);
    source = std::move(staged);
  }
  if (!indices.is_contiguous() || address_of(indices, ctx) % runtime::BlockCachingAllocator::kAlignment != 0) {
    auto staged = at::empty(indices.sizes(), indices.options());
    copy(staged, indices, true);
    indices = std::move(staged);
  }
  const uint32_t out_bucket = std::bit_ceil(static_cast<uint32_t>(idx_rows));
  auto output = bucket_output(source, source.scalar_type(), out_bucket, idx_rows, width);
  const uint64_t src_addr = address_of(source, ctx);
  const uint64_t idx_addr = address_of(indices, ctx);
  const uint64_t dst_addr = address_of(output, ctx);
  const bool idx_is_i64 = indices.scalar_type() == at::kLong;
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx.cold_mutex);
    recipe = &dynamic_gather_rows_recipe(ctx, static_cast<uint64_t>(width),
                                         source.scalar_type(), idx_is_i64);
  }
  const auto stream = ctx.stream();
  ctx.allocator.record_stream(src_addr, stream);
  ctx.allocator.record_stream(idx_addr, stream);
  ctx.allocator.record_stream(dst_addr, stream);
  auto bindings = recipe->tensors;
  bindings[0].pTensorAddress = src_addr;
  bindings[0].tensorSize[0] = static_cast<uint64_t>(width);
  bindings[0].tensorSize[1] = static_cast<uint64_t>(src_rows);
  bindings[1].pTensorAddress = idx_addr;
  bindings[1].tensorSize[0] = static_cast<uint64_t>(idx_rows);
  bindings[2].pTensorAddress = dst_addr;
  bindings[2].tensorSize[0] = static_cast<uint64_t>(width);
  bindings[2].tensorSize[1] = static_cast<uint64_t>(idx_rows);
  auto workspace = ctx.acquire_stream_workspace(stream, recipe->workspace);
  TORCH_CHECK(synLaunch(stream, bindings.data(), bindings.size(),
                        workspace.address, recipe->recipe, 0) == synSuccess,
              "GaudiRT FX: dynamic gather_rows launch failed");
  return output;
}

}  // namespace

SegmentOutputPool::Frame* SegmentOutputPool::acquire(uint64_t generation, synStreamHandle stream) {
  std::lock_guard lock(mutex_);
  for (const auto& frame : frames_) {
    if (frame->busy || frame->generation != generation || frame->stream != stream) continue;
    frame->outputs.reclaim();
    frame->busy = true;
    return frame.get();
  }
  auto frame = std::make_unique<Frame>();
  frame->generation = generation;
  frame->stream = stream;
  frame->busy = true;
  auto* result = frame.get();
  frames_.push_back(std::move(frame));
  return result;
}

void SegmentOutputPool::release(Frame* frame) {
  std::lock_guard lock(mutex_);
  frame->outputs.reclaim();
  frame->busy = false;
}

bool SegmentOutputPool::trim() {
  std::lock_guard lock(mutex_);
  for (const auto& frame : frames_) if (frame->busy) return false;
  frames_.clear();
  return true;
}

SegmentedRunner::SegmentedRunner(size_t input_count)
    : input_count_(input_count), slots_(input_count), trusted_slots_(input_count, false) {}

size_t SegmentedRunner::push_single_output_step(
    std::vector<size_t> inputs, StepPayload payload, const char* context) {
  TORCH_CHECK(uses_.empty() && std::all_of(inputs.begin(), inputs.end(),
                                           [&](size_t s) { return s < slots_; }),
              "GaudiRT segments: invalid ", context, " slots");
  std::vector<bool> trusted;
  trusted.reserve(inputs.size());
  for (auto s : inputs) trusted.push_back(trusted_slots_[s]);
  const size_t out_slot = slots_++;
  trusted_slots_.push_back(true);
  instructions_.push_back(
      Instruction{std::move(inputs), std::move(trusted), {out_slot}, std::move(payload)});
  return out_slot;
}

std::vector<size_t> SegmentedRunner::add_program(std::shared_ptr<BucketProgram> program,
                                                  std::vector<size_t> inputs,
                                                  std::vector<SegmentRoute> outputs,
                                                  int64_t program_inputs) {
  TORCH_CHECK(uses_.empty() && !outputs.empty(), "GaudiRT segments: invalid program plan");
  for (auto input : inputs) TORCH_CHECK(input < slots_, "GaudiRT segments: unknown program input");
  const size_t prog_in =
      program_inputs < 0 ? inputs.size() : static_cast<size_t>(program_inputs);
  TORCH_CHECK(prog_in <= inputs.size(), "GaudiRT segments: invalid program input count");
  for (const auto& output : outputs) {
    TORCH_CHECK(!output.input || output.index < inputs.size(), "GaudiRT segments: invalid input route");
    for (const auto& view : output.views)
      TORCH_CHECK((view.kind == SegmentViewKind::reshape && !view.arguments.empty()) ||
                  (view.kind != SegmentViewKind::reshape && view.arguments.size() == 2),
                  "GaudiRT segments: invalid view route");
  }
  const bool has_program = (program != nullptr);
  Instruction step;
  step.inputs = std::move(inputs);
  step.trusted.reserve(step.inputs.size());
  for (auto input : step.inputs) step.trusted.push_back(trusted_slots_[input]);
  for (const auto& route : outputs) {
    step.outputs.push_back(slots_++);
    trusted_slots_.push_back(has_program || (route.input && trusted_slots_[step.inputs[route.index]]));
  }
  auto result = step.outputs;
  std::vector<bool> prog_trusted;
  if (prog_in < step.trusted.size()) {
    prog_trusted.assign(step.trusted.begin(), step.trusted.begin() + prog_in);
  }
  step.payload = ProgramStep{std::move(program), std::move(outputs), {}, prog_in, std::move(prog_trusted)};
  instructions_.push_back(std::move(step));
  return result;
}

size_t SegmentedRunner::add_attention(std::vector<size_t> inputs, int64_t head_dim, double scale,
                                      double softcap, int64_t sliding_window) {
  TORCH_CHECK(inputs.size() == 10, "GaudiRT segments: invalid attention plan");
  return push_single_output_step(
      std::move(inputs), AttentionStep{head_dim, scale, softcap, sliding_window}, "attention");
}

uint32_t SegmentedRunner::add_collective_start(uint32_t comm_id, CollectiveKind collective_kind,
                                               size_t input_slot, bool dynamic_output) {
  TORCH_CHECK(uses_.empty() && input_slot < slots_,
              "GaudiRT segments: invalid collective_start input slot ", input_slot);
  const auto coll_id = static_cast<uint32_t>(collectives_.size());
  collectives_.push_back(CollectiveDescriptor{
      comm_id, collective_kind, input_slot, instructions_.size(), dynamic_output, false});
  instructions_.push_back(Instruction{
      {input_slot},
      {trusted_slots_[input_slot]},
      {},
      CollectiveStartStep{coll_id, comm_id, collective_kind, dynamic_output, false, false}});
  return coll_id;
}

size_t SegmentedRunner::add_collective_wait(uint32_t coll_id) {
  TORCH_CHECK(uses_.empty() && coll_id < collectives_.size(),
              "GaudiRT segments: unknown collective handle ", coll_id);
  auto& desc = collectives_[coll_id];
  TORCH_CHECK(!desc.waited, "GaudiRT segments: duplicate collective_wait for ", coll_id);
  desc.waited = true;
  // Pin src_slot through CollectiveWait so SegmentOutputPool never recycles
  // src_slot while hccl* is still reading it on comm_stream.
  return push_single_output_step(
      {desc.src_slot}, CollectiveWaitStep{coll_id, desc.comm_id, false}, "collective_wait");
}

size_t SegmentedRunner::add_gather_rows(size_t source_slot, size_t index_slot) {
  return push_single_output_step({source_slot, index_slot}, GatherRowsStep{}, "gather_rows");
}

size_t SegmentedRunner::add_causal_conv1d_update(
    size_t x_slot, size_t conv_state_slot, size_t weight_slot,
    int64_t bias_slot, size_t indices_slot, bool apply_silu, int64_t pad_slot_id) {
  std::vector<size_t> inputs{x_slot, conv_state_slot, weight_slot};
  if (bias_slot >= 0) inputs.push_back(static_cast<size_t>(bias_slot));
  inputs.push_back(indices_slot);
  return push_single_output_step(
      std::move(inputs), CausalConv1dUpdateStep{bias_slot >= 0, apply_silu, pad_slot_id},
      "causal_conv1d_update");
}

size_t SegmentedRunner::add_causal_conv1d_fn(
    size_t x_slot, size_t conv_state_slot, size_t weight_slot,
    int64_t bias_slot, size_t query_start_loc_slot,
    size_t cache_indices_slot, size_t has_initial_state_slot,
    bool apply_silu, int64_t pad_slot_id) {
  std::vector<size_t> inputs{x_slot, conv_state_slot, weight_slot};
  if (bias_slot >= 0) inputs.push_back(static_cast<size_t>(bias_slot));
  inputs.push_back(query_start_loc_slot);
  inputs.push_back(cache_indices_slot);
  inputs.push_back(has_initial_state_slot);
  return push_single_output_step(
      std::move(inputs), CausalConv1dFnStep{bias_slot >= 0, apply_silu, pad_slot_id},
      "causal_conv1d_fn");
}

size_t SegmentedRunner::add_gdn_recurrent(
    size_t q_slot, size_t k_slot, size_t v_slot,
    size_t a_slot, size_t b_slot, int64_t alog_slot, int64_t dt_bias_slot,
    size_t query_start_loc_slot, size_t cache_indices_slot,
    size_t has_initial_state_slot, size_t ssm_state_slot, double q_scale,
    double gate_lower_bound) {
  TORCH_CHECK((alog_slot >= 0) == (dt_bias_slot >= 0),
              "GaudiRT segments: gdn_recurrent A_log and dt_bias slots must match presence");
  std::vector<size_t> inputs{q_slot, k_slot, v_slot, a_slot, b_slot};
  if (alog_slot >= 0) {
    inputs.push_back(static_cast<size_t>(alog_slot));
    inputs.push_back(static_cast<size_t>(dt_bias_slot));
  }
  inputs.push_back(query_start_loc_slot);
  inputs.push_back(cache_indices_slot);
  inputs.push_back(has_initial_state_slot);
  inputs.push_back(ssm_state_slot);
  return push_single_output_step(
      std::move(inputs), GDNRecurrentStep{alog_slot >= 0, q_scale, gate_lower_bound}, "gdn_recurrent");
}

size_t SegmentedRunner::add_gdn_attn(
    size_t mixed_qkv_slot, size_t conv_state_slot, size_t weight_slot,
    int64_t bias_slot, size_t a_slot, size_t b_slot,
    int64_t alog_slot, int64_t dt_bias_slot,
    size_t query_start_loc_slot, size_t cache_indices_slot,
    size_t has_initial_state_slot, size_t ssm_state_slot,
    int64_t num_k_heads, int64_t num_v_heads,
    int64_t head_k_dim, int64_t head_v_dim,
    bool apply_silu, int64_t pad_slot_id,
    bool is_decode, double q_scale, double gate_lower_bound) {
  TORCH_CHECK((alog_slot >= 0) == (dt_bias_slot >= 0),
              "GaudiRT segments: gdn_attn A_log and dt_bias slots must match presence");
  std::vector<size_t> inputs{mixed_qkv_slot, conv_state_slot, weight_slot};
  if (bias_slot >= 0) inputs.push_back(static_cast<size_t>(bias_slot));
  inputs.push_back(a_slot);
  inputs.push_back(b_slot);
  if (alog_slot >= 0) {
    inputs.push_back(static_cast<size_t>(alog_slot));
    inputs.push_back(static_cast<size_t>(dt_bias_slot));
  }
  inputs.push_back(query_start_loc_slot);
  inputs.push_back(cache_indices_slot);
  inputs.push_back(has_initial_state_slot);
  inputs.push_back(ssm_state_slot);
  return push_single_output_step(
      std::move(inputs),
      GDNAttnStep{bias_slot >= 0, alog_slot >= 0, num_k_heads, num_v_heads,
                  head_k_dim, head_v_dim, apply_silu, pad_slot_id, is_decode, q_scale,
                  gate_lower_bound},
      "gdn_attn");
}

size_t SegmentedRunner::add_sdpa(
    size_t q_slot, size_t k_slot, size_t v_slot, int64_t mask_slot,
    bool is_causal, bool has_scale, double scale, bool enable_gqa, bool is_seq_first) {
  std::vector<size_t> inputs{q_slot, k_slot, v_slot};
  if (mask_slot >= 0) inputs.push_back(static_cast<size_t>(mask_slot));
  return push_single_output_step(
      std::move(inputs),
      SdpaStep{mask_slot >= 0, is_causal, has_scale, scale, enable_gqa, is_seq_first},
      "sdpa");
}

size_t SegmentedRunner::add_sdpa_with_sink(
    size_t q_slot, size_t k_slot, size_t v_slot, size_t sinks_slot, int64_t mask_slot,
    bool is_causal, bool has_scale, double scale, bool enable_gqa, bool is_seq_first) {
  std::vector<size_t> inputs{q_slot, k_slot, v_slot, sinks_slot};
  if (mask_slot >= 0) inputs.push_back(static_cast<size_t>(mask_slot));
  return push_single_output_step(
      std::move(inputs),
      SdpaWithSinkStep{mask_slot >= 0, is_causal, has_scale, scale, enable_gqa, is_seq_first},
      "sdpa_with_sink");
}

size_t SegmentedRunner::add_block_sparse_sdpa(
    size_t q_slot, size_t k_slot, size_t v_slot, size_t idx_slot,
    int64_t block_size, bool has_scale, double scale, bool use_fp8, bool is_seq_first) {
  return push_single_output_step(
      {q_slot, k_slot, v_slot, idx_slot},
      BlockSparseSdpaStep{block_size, has_scale, scale, use_fp8, is_seq_first},
      "block_sparse_sdpa");
}

size_t SegmentedRunner::add_block_topk(size_t scores_slot, int64_t k) {
  return push_single_output_step({scores_slot}, BlockTopkStep{k}, "block_topk");
}

size_t SegmentedRunner::add_pooled_kv_topk(
    size_t q_slot, size_t k_slot, int64_t bias_slot,
    int64_t block_size, int64_t k_sel, double keep_ratio, bool is_seq_first) {
  std::vector<size_t> inputs{q_slot, k_slot};
  if (bias_slot >= 0) inputs.push_back(static_cast<size_t>(bias_slot));
  return push_single_output_step(
      std::move(inputs),
      PooledKvTopkStep{bias_slot >= 0, block_size, k_sel, keep_ratio, is_seq_first},
      "pooled_kv_topk");
}

void SegmentedRunner::set_outputs(std::vector<size_t> outputs) {
  TORCH_CHECK(uses_.empty() && !outputs.empty(), "GaudiRT segments: invalid output plan");
  for (const auto& desc : collectives_) {
    TORCH_CHECK(desc.waited, "GaudiRT segments: unwaited collective ", desc.comm_id);
  }
  outputs_ = std::move(outputs);
  uses_.resize(slots_, 0);
  for (const auto& step : instructions_)
    for (auto slot : step.inputs) ++uses_[slot];
  for (auto slot : outputs_) {
    TORCH_CHECK(slot < slots_, "GaudiRT segments: unknown output");
    ++uses_[slot];
  }

  std::vector<bool> escapes(slots_, false);
  for (auto slot : outputs_) escapes[slot] = true;
  for (auto step = instructions_.rbegin(); step != instructions_.rend(); ++step) {
    const auto* prog = std::get_if<ProgramStep>(&step->payload);
    if (!prog) continue;
    for (size_t i = 0; i < prog->routes.size(); ++i)
      if (escapes[step->outputs[i]] && prog->routes[i].input)
        escapes[step->inputs[prog->routes[i].index]] = true;
  }

  for (size_t idx = 0; idx < instructions_.size(); ++idx) {
    auto& step = instructions_[idx];
    if (auto* prog = std::get_if<ProgramStep>(&step.payload); prog && prog->program) {
      for (const auto& route : prog->routes)
        if (!route.input && route.index >= prog->reusable_outputs.size())
          prog->reusable_outputs.resize(route.index + 1, false);
      for (size_t i = 0; i < prog->routes.size(); ++i)
        if (!prog->routes[i].input && !escapes[step.outputs[i]])
          prog->reusable_outputs[prog->routes[i].index] = true;
      for (size_t i = 0; i < prog->routes.size(); ++i)
        if (!prog->routes[i].input && escapes[step.outputs[i]])
          prog->reusable_outputs[prog->routes[i].index] = false;
    } else if (auto* wait = std::get_if<CollectiveWaitStep>(&step.payload)) {
      const size_t start_idx = collectives_[wait->coll_id].start_step_index;
      auto& start_step = std::get<CollectiveStartStep>(instructions_[start_idx].payload);
      bool has_intervening_work = false;
      for (size_t k = start_idx + 1; k < idx; ++k) {
        const bool is_intervening = std::visit([&](const auto& p) {
          using T = std::decay_t<decltype(p)>;
          if constexpr (std::is_same_v<T, ProgramStep>) return p.program != nullptr;
          else if constexpr (std::is_same_v<T, CollectiveStartStep>) return p.comm_id != wait->comm_id;
          else if constexpr (std::is_same_v<T, CollectiveWaitStep>) return false;
          else return true;
        }, instructions_[k].payload);
        if (is_intervening) {
          has_intervening_work = true;
          break;
        }
      }
      start_step.use_comm_stream = has_intervening_work;
      wait->use_comm_stream = has_intervening_work;
      start_step.reusable_collective = !escapes[step.outputs[0]];
    }
  }
}

std::vector<SegmentedRunner::ScheduleItem> SegmentedRunner::schedule_summary() const {
  std::vector<ScheduleItem> items;
  items.reserve(instructions_.size());
  for (const auto& step : instructions_) {
    items.push_back(std::visit(Overloaded{
        [](const ProgramStep& p) -> ScheduleItem { return {p.program ? "program" : "view", 0U, false}; },
        [](const AttentionStep&) -> ScheduleItem { return {"attention", 0U, false}; },
        [](const CollectiveStartStep& s) -> ScheduleItem {
          return {"collective_start", s.coll_id, s.use_comm_stream};
        },
        [](const CollectiveWaitStep& w) -> ScheduleItem {
          return {"collective_wait", w.coll_id, w.use_comm_stream};
        },
        [](const GatherRowsStep&) -> ScheduleItem { return {"gather_rows", 0U, false}; },
        [](const CausalConv1dUpdateStep&) -> ScheduleItem { return {"causal_conv1d_update", 0U, false}; },
        [](const CausalConv1dFnStep&) -> ScheduleItem { return {"causal_conv1d_fn", 0U, false}; },
        [](const GDNRecurrentStep&) -> ScheduleItem { return {"gdn_recurrent", 0U, false}; },
        [](const GDNAttnStep&) -> ScheduleItem { return {"gdn_attn", 0U, false}; },
        [](const SdpaStep&) -> ScheduleItem { return {"sdpa", 0U, false}; },
        [](const SdpaWithSinkStep&) -> ScheduleItem { return {"sdpa_with_sink", 0U, false}; },
        [](const BlockSparseSdpaStep&) -> ScheduleItem { return {"block_sparse_sdpa", 0U, false}; },
        [](const BlockTopkStep&) -> ScheduleItem { return {"block_topk", 0U, false}; },
        [](const PooledKvTopkStep&) -> ScheduleItem { return {"pooled_kv_topk", 0U, false}; },
    }, step.payload));
  }
  return items;
}

void SegmentedRunner::bind_static(const std::vector<size_t>& slots, const std::vector<at::Tensor>& inputs) {
  TORCH_CHECK(!uses_.empty() && static_inputs_.empty() &&
                  slots.size() == inputs.size() && slots.size() <= input_count_,
              "GaudiRT segments: invalid static bindings");
  std::vector<bool> seen(input_count_, false);
  static_slots_ = slots;
  static_inputs_.reserve(slots.size());
  for (size_t i = 0; i < slots.size(); ++i) {
    TORCH_CHECK(slots[i] < input_count_ && !seen[slots[i]] && inputs[i].defined(),
                "GaudiRT segments: invalid static slot");
    seen[slots[i]] = true;
    static_inputs_.emplace_back(inputs[i].getIntrusivePtr());
  }
  for (size_t i = 0; i < input_count_; ++i)
    if (!seen[i]) dynamic_slots_.push_back(i);
  output_pool_ = std::make_shared<SegmentOutputPool>();
  current()->register_segment_outputs(output_pool_);
}

SegmentedRunner::TracedResult SegmentedRunner::execute(const std::vector<at::Tensor>& inputs,
                                                        const std::vector<bool>& trace,
                                                        const std::vector<synEventHandle>* events,
                                                        std::vector<double>* host_ms, bool bound) const {
  TORCH_CHECK(!uses_.empty() && (bound ? output_pool_ != nullptr && inputs.size() == dynamic_slots_.size()
                                       : inputs.size() == input_count_),
              "GaudiRT segments: invalid input count");
  auto ctx = current();
  ContextScope scope(ctx);
  auto* frame = bound ? output_pool_->acquire(ctx->generation, ctx->stream()) : nullptr;
  const auto release_frame = [this](SegmentOutputPool::Frame* value) {
    if (!value) return;
    for (auto& t : value->values) if (t.defined()) t.reset();
    for (auto& t : value->pending_collectives) if (t.defined()) t.reset();
    value->arguments.clear();
    output_pool_->release(value);
  };
  std::unique_ptr<SegmentOutputPool::Frame, decltype(release_frame)> frame_guard(frame, release_frame);
  std::vector<at::Tensor> local_values;
  std::vector<at::Tensor> local_pending;
  std::vector<size_t> local_uses;
  std::vector<at::Tensor> local_arguments;
  auto& values = frame ? frame->values : local_values;
  auto& pending_collectives = frame ? frame->pending_collectives : local_pending;
  auto& uses = frame ? frame->uses : local_uses;
  auto& arguments = frame ? frame->arguments : local_arguments;
  values.resize(slots_);
  pending_collectives.resize(collectives_.size());
  if (bound) {
    for (size_t i = 0; i < static_slots_.size(); ++i) {
      auto tensor = static_inputs_[i].lock();
      TORCH_CHECK(tensor, "GaudiRT segments: static tensor expired");
      values[static_slots_[i]] = at::Tensor(std::move(tensor));
    }
    for (size_t i = 0; i < inputs.size(); ++i) values[dynamic_slots_[i]] = inputs[i];
  } else {
    for (size_t i = 0; i < inputs.size(); ++i) values[i] = inputs[i];
  }
  uses.assign(uses_.begin(), uses_.end());
  std::vector<SegmentTrace> recorded(trace.empty() ? 0 : instructions_.size());
  arguments.clear();
  for (size_t step_index = 0; step_index < instructions_.size(); ++step_index) {
    const auto& step = instructions_[step_index];
    const bool recording = !trace.empty() && trace[step_index];
    if (events) {
      TORCH_CHECK(synEventRecord((*events)[2 * step_index], ctx->stream()) == synSuccess,
                  "GaudiRT segments: profiling start event failed");
    }
    const auto host_start = events ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto compiled_before = recording ? recipe_cache_stats()[1] : 0;
    arguments.clear();
    arguments.reserve(step.inputs.size());
    for (auto slot : step.inputs) arguments.push_back(values[slot]);

    std::visit(Overloaded{
        [&](const AttentionStep& s) {
          values[step.outputs[0]] = paged_attn_internal(
              arguments[0], arguments[1], arguments[2], arguments[3],
              arguments[4], arguments[5], arguments[6], arguments[7],
              arguments[8], arguments[9], s.head_dim, s.scale,
              step.trusted[0], step.trusted[1], step.trusted[2],
              s.softcap, s.sliding_window);
        },
        [&](const CollectiveStartStep& s) {
          auto& grp = communicator_registry(*ctx).group(s.comm_id);
          uint32_t bucket_elems = 0;
          auto dst = allocate_collective_output(
              arguments[0], s.collective_kind, grp.world_size,
              s.dynamic_output, s.reusable_collective, frame, &bucket_elems);
          launch_segment_collective(
              *ctx, grp, s.collective_kind, arguments[0], dst,
              step.trusted[0], bucket_elems, s.use_comm_stream);
          pending_collectives[s.coll_id] = std::move(dst);
        },
        [&](const CollectiveWaitStep& w) {
          if (w.use_comm_stream) {
            auto& grp = communicator_registry(*ctx).group(w.comm_id);
            if (grp.world_size > 1 && grp.comm_stream) {
              grp.comm_to_compute.wait(ctx->stream());
            }
          }
          values[step.outputs[0]] = std::move(pending_collectives[w.coll_id]);
        },
        [&](const GatherRowsStep&) {
          values[step.outputs[0]] = launch_segment_gather_rows(*ctx, arguments[0], arguments[1]);
        },
        [&](const CausalConv1dUpdateStep& s) {
          std::optional<at::Tensor> bias;
          if (s.has_bias) bias = arguments[3];
          const size_t base = s.has_bias ? 4 : 3;
          values[step.outputs[0]] = causal_conv1d_update_validated(
              arguments[0], arguments[1], arguments[2], bias, arguments[base],
              s.apply_silu, s.pad_slot_id);
        },
        [&](const CausalConv1dFnStep& s) {
          std::optional<at::Tensor> bias;
          if (s.has_bias) bias = arguments[3];
          const size_t base = s.has_bias ? 4 : 3;
          values[step.outputs[0]] = causal_conv1d_fn_validated(
              arguments[0], arguments[1], arguments[2], bias,
              arguments[base], arguments[base + 1], arguments[base + 2],
              s.apply_silu, s.pad_slot_id);
        },
        [&](const GDNRecurrentStep& s) {
          std::optional<at::Tensor> alog, dtb;
          if (s.has_decay_params) {
            alog = arguments[5];
            dtb = arguments[6];
          }
          const size_t base = s.has_decay_params ? 7 : 5;
          values[step.outputs[0]] = gdn_recurrent_validated(
              arguments[0], arguments[1], arguments[2], arguments[3], arguments[4],
              alog, dtb, arguments[base], arguments[base + 1], arguments[base + 2],
              arguments[base + 3], s.q_scale, s.gate_lower_bound);
        },
        [&](const GDNAttnStep& s) {
          size_t pos = 3;
          std::optional<at::Tensor> bias;
          if (s.has_bias) bias = arguments[pos++];
          const at::Tensor& a_t = arguments[pos++];
          const at::Tensor& b_t = arguments[pos++];
          std::optional<at::Tensor> alog, dtb;
          if (s.has_decay_params) {
            alog = arguments[pos++];
            dtb = arguments[pos++];
          }
          values[step.outputs[0]] = gdn_attn_validated(
              arguments[0], arguments[1], arguments[2], bias, a_t, b_t, alog, dtb,
              arguments[pos], arguments[pos + 1], arguments[pos + 2], arguments[pos + 3],
              s.num_k_heads, s.num_v_heads, s.head_k_dim, s.head_v_dim,
              s.apply_silu, s.pad_slot_id, s.is_decode, s.q_scale, s.gate_lower_bound);
        },
        [&](const SdpaStep& s) {
          std::optional<at::Tensor> mask;
          if (s.has_mask) mask = arguments[3];
          values[step.outputs[0]] = sdpa_validated(
              arguments[0], arguments[1], arguments[2], mask,
              s.is_causal, s.has_scale, s.scale, s.enable_gqa, s.is_seq_first);
        },
        [&](const SdpaWithSinkStep& s) {
          std::optional<at::Tensor> mask;
          if (s.has_mask) mask = arguments[4];
          values[step.outputs[0]] = sdpa_with_sink_validated(
              arguments[0], arguments[1], arguments[2], arguments[3], mask,
              s.is_causal, s.has_scale, s.scale, s.enable_gqa, s.is_seq_first);
        },
        [&](const BlockSparseSdpaStep& s) {
          values[step.outputs[0]] = block_sparse_sdpa_validated(
              arguments[0], arguments[1], arguments[2], arguments[3],
              s.block_size, s.has_scale, s.scale, s.use_fp8, s.is_seq_first);
        },
        [&](const BlockTopkStep& s) {
          values[step.outputs[0]] = block_topk_op(arguments[0], s.k);
        },
        [&](const PooledKvTopkStep& s) {
          std::optional<at::Tensor> bias;
          if (s.has_bias) bias = arguments[2];
          values[step.outputs[0]] = pooled_kv_topk_op(
              arguments[0], arguments[1], bias, s.block_size, s.k_sel, s.keep_ratio,
              s.is_seq_first);
        },
        [&](const ProgramStep& p) {
          std::vector<at::Tensor> computed;
          if (p.program) {
            const c10::ArrayRef<at::Tensor> prog_args(arguments.data(), p.program_input_count);
            const auto& prog_trusted = p.program_trusted.empty() ? step.trusted : p.program_trusted;
            computed = p.program->run_internal(prog_args, prog_trusted,
                frame ? &frame->outputs : nullptr, &p.reusable_outputs);
          }
          for (size_t route_index = 0; route_index < p.routes.size(); ++route_index) {
            const auto& route = p.routes[route_index];
            TORCH_CHECK(route.input || route.index < computed.size(), "GaudiRT segments: invalid program output route");
            auto value = route.input ? arguments[route.index] : computed[route.index];
            for (const auto& view : route.views) {
              if (view.kind == SegmentViewKind::feature) value = value.narrow(1, view.arguments[0], view.arguments[1]);
              else if (view.kind == SegmentViewKind::reshape) value = value.view(view.arguments);
              else value = value.transpose(view.arguments[0], view.arguments[1]);
            }
            values[step.outputs[route_index]] = std::move(value);
          }
        },
    }, step.payload);

    if (events) {
      (*host_ms)[step_index] = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - host_start).count();
      TORCH_CHECK(synEventRecord((*events)[2 * step_index + 1], ctx->stream()) == synSuccess,
                  "GaudiRT segments: profiling end event failed");
    }
    if (recording) {
      std::vector<at::Tensor> result;
      if (const auto* coll = std::get_if<CollectiveStartStep>(&step.payload)) {
        result.push_back(pending_collectives[coll->coll_id]);
      } else {
        result.reserve(step.outputs.size());
        for (auto slot : step.outputs) result.push_back(values[slot]);
      }
      recorded[step_index] = {arguments, std::move(result), recipe_cache_stats()[1] - compiled_before};
    }
    bool released_any = false;
    for (auto slot : step.inputs) {
      if (--uses[slot] == 0) {
        values[slot].reset();
        released_any = true;
      }
    }
    for (auto slot : step.outputs) {
      if (uses[slot] == 0) {
        values[slot].reset();
        released_any = true;
      }
    }
    arguments.clear();
    if (frame && released_any) frame->outputs.reclaim();
  }
  std::vector<at::Tensor> result;
  result.reserve(outputs_.size());
  for (auto slot : outputs_) result.push_back(values[slot]);
  return {std::move(result), std::move(recorded)};
}

std::vector<at::Tensor> SegmentedRunner::run(const std::vector<at::Tensor>& inputs) const {
  return execute(inputs, {}).first;
}

std::vector<at::Tensor> SegmentedRunner::run_bound(const std::vector<at::Tensor>& inputs) const {
  return execute(inputs, {}, nullptr, nullptr, true).first;
}

SegmentedRunner::TracedResult SegmentedRunner::run_traced(const std::vector<at::Tensor>& inputs,
                                                           const std::vector<size_t>& traced) const {
  return this->traced(inputs, traced, false);
}

SegmentedRunner::TracedResult SegmentedRunner::run_bound_traced(const std::vector<at::Tensor>& inputs,
                                                                 const std::vector<size_t>& traced) const {
  return this->traced(inputs, traced, true);
}

SegmentedRunner::TracedResult SegmentedRunner::traced(const std::vector<at::Tensor>& inputs,
                                                       const std::vector<size_t>& traced, bool bound) const {
  std::vector<bool> mask(instructions_.size(), false);
  for (auto index : traced) {
    TORCH_CHECK(index < mask.size(), "GaudiRT segments: invalid trace index");
    mask[index] = true;
  }
  return execute(inputs, mask, nullptr, nullptr, bound);
}

SegmentedRunner::ProfiledResult SegmentedRunner::run_profiled(const std::vector<at::Tensor>& inputs,
                                                             const std::vector<uint64_t>& event_ids) const {
  return profiled(inputs, event_ids, false);
}

SegmentedRunner::ProfiledResult SegmentedRunner::run_bound_profiled(
    const std::vector<at::Tensor>& inputs, const std::vector<uint64_t>& event_ids) const {
  return profiled(inputs, event_ids, true);
}

SegmentedRunner::ProfiledResult SegmentedRunner::profiled(const std::vector<at::Tensor>& inputs,
                                                           const std::vector<uint64_t>& event_ids, bool bound) const {
  TORCH_CHECK(event_ids.size() == instructions_.size() * 2, "GaudiRT segments: wrong profiling event count");
  auto ctx = current();
  std::vector<synEventHandle> events;
  events.reserve(event_ids.size());
  {
    std::lock_guard lock(event_mutex);
    for (auto id : event_ids) {
      auto* event = reinterpret_cast<EventState*>(id);
      TORCH_CHECK(ctx->events.count(event) && event->owner == ctx.get() && event->timing && event->handle,
                  "GaudiRT segments: invalid profiling event");
      events.push_back(event->handle);
    }
  }
  std::vector<double> host_ms(instructions_.size());
  auto result = execute(inputs, {}, &events, &host_ms, bound);
  return {std::move(result.first), std::move(host_ms)};
}

}  // namespace gaudirt::generic
