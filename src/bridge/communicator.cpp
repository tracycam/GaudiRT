// SPDX-License-Identifier: Apache-2.0
#include "communicator.hpp"

#include "bucket_program.hpp"
#include "graph_builder.hpp"
#include "gaudirt/common/sha256.hpp"

#include <ATen/Functions.h>
#include <c10/util/Exception.h>
#include <c10/util/SmallVector.h>
#include <perf_lib_layer_params.h>

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace gaudirt::generic {
using namespace runtime;

namespace {

ColdRecipe& rank_sum_recipe(Context& ctx, uint32_t bucket_elements, uint32_t world_size,
                            at::ScalarType dtype) {
  TORCH_CHECK(world_size >= 2 && world_size <= 8 &&
              bucket_elements >= 1 &&
              static_cast<uint64_t>(bucket_elements) * world_size <= static_cast<uint64_t>(INT32_MAX) &&
              (dtype == at::kBFloat16 || dtype == at::kFloat),
              "GaudiRT collective: unsupported rank_sum configuration");
  const uint64_t packed_key = (static_cast<uint64_t>(world_size) << 40) |
                              (static_cast<uint64_t>(static_cast<uint8_t>(dtype)) << 32) |
                              static_cast<uint64_t>(bucket_elements);
  if (auto fast_it = ctx.rank_sum_recipes.find(packed_key); fast_it != ctx.rank_sum_recipes.end()) {
    return *fast_it->second;
  }
  const std::string structure = "tp_rank_sum_v3:" + std::to_string(world_size) + ":" +
                                std::to_string(bucket_elements) + ":" +
                                std::to_string(static_cast<int>(dtype));
  if (auto sig_it = ctx.sig_recipes.find(structure); sig_it != ctx.sig_recipes.end()) {
    ctx.rank_sum_recipes.emplace(packed_key, sig_it->second);
    return *sig_it->second;
  }
  const auto digest = common::sha256_bytes(
      reinterpret_cast<const uint8_t*>(structure.data()), structure.size());
  const std::string key = "tp_rank_sum_" + digest;
  if (auto found = ctx.cold_recipes.find(key); found != ctx.cold_recipes.end()) {
    ctx.sig_recipes.emplace(structure, found->second.get());
    ctx.rank_sum_recipes.emplace(packed_key, found->second.get());
    return *found->second;
  }

  auto recipe = std::make_unique<ColdRecipe>(2);
  const std::string prefix = "grsum_" + digest.substr(0, 10) + "_b" + std::to_string(bucket_elements);
  SynapseGraphBuilder builder(prefix, *recipe);
  const synDataType io_type = dtype == at::kBFloat16 ? syn_type_bf16 : syn_type_float;
  const uint64_t w = static_cast<uint64_t>(world_size);

  synTensor gathered = builder.tensor(
      io_type, {static_cast<uint64_t>(bucket_elements) * w}, 0, -1, 0, true, {w});
  synTensor out = builder.tensor(
      io_type, {static_cast<uint64_t>(bucket_elements)}, 1, -1, 0, true, {1});
  builder.node({dtype == at::kBFloat16 ? "gk_rank_sum_bf16_v1" : "gk_rank_sum_f32_v1",
                {gathered}, {out}, static_cast<int32_t>(world_size)});

  builder.compile(ctx.cache, key);
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT collective: duplicate rank_sum recipe");
  ctx.sig_recipes.emplace(structure, it->second.get());
  ctx.rank_sum_recipes.emplace(packed_key, it->second.get());
  return *it->second;
}

ColdRecipe& gather_transpose_recipe(Context& ctx, uint64_t world_size, uint64_t batch_rows,
                                    uint64_t cols, at::ScalarType dtype) {
  uint64_t width_units = cols;
  synDataType syn_dtype = syn_type_bf16;
  switch (dtype) {
    case at::kBFloat16: syn_dtype = syn_type_bf16; break;
    case at::kHalf: syn_dtype = syn_type_fp16; break;
    case at::kFloat: syn_dtype = syn_type_float; break;
    case at::kInt: syn_dtype = syn_type_int32; break;
    case at::kLong:
      syn_dtype = syn_type_int32;
      width_units = cols * 2;
      break;
    case at::kByte:
    case at::kBool:
    case at::kFloat8_e4m3fn:
      syn_dtype = syn_type_uint8;
      break;
    default:
      TORCH_CHECK(false, "GaudiRT collective: unsupported gather-transpose dtype");
  }

  const uint64_t max_rows = static_cast<uint64_t>(kMaxBucketRows);
  const bool dynamic_batch = batch_rows > 0 && batch_rows <= max_rows;
  const std::string structure = dynamic_batch
      ? ("tp_gather_transpose_v2:" + std::to_string(world_size) + ":" + std::to_string(max_rows) + ":" +
         std::to_string(width_units) + ":" + std::to_string(static_cast<int>(syn_dtype)))
      : ("tp_gather_transpose_v1:" + std::to_string(world_size) + ":" + std::to_string(batch_rows) + ":" +
         std::to_string(width_units) + ":" + std::to_string(static_cast<int>(syn_dtype)));
  if (auto sig_it = ctx.sig_recipes.find(structure); sig_it != ctx.sig_recipes.end()) {
    return *sig_it->second;
  }
  const auto digest = common::sha256_bytes(
      reinterpret_cast<const uint8_t*>(structure.data()), structure.size());
  const std::string key = "tp_gather_transpose_" + digest;
  if (auto found = ctx.cold_recipes.find(key); found != ctx.cold_recipes.end()) {
    ctx.sig_recipes.emplace(structure, found->second.get());
    return *found->second;
  }

  auto recipe = std::make_unique<ColdRecipe>(2);
  const std::string prefix = "ggtr_" + digest.substr(0, 10);
  SynapseGraphBuilder builder(prefix, *recipe);
  synTensor src = dynamic_batch
      ? builder.tensor(syn_dtype, {width_units, max_rows, world_size}, 0, -1, 0, true,
                       {width_units, 1ULL, world_size})
      : builder.tensor(syn_dtype, {width_units, batch_rows, world_size}, 0);
  synTensor dst = dynamic_batch
      ? builder.tensor(syn_dtype, {width_units, world_size, max_rows}, 1, -1, 0, true,
                       {width_units, world_size, 1ULL})
      : builder.tensor(syn_dtype, {width_units, world_size, batch_rows}, 1);

  synTransposeParams params{};
  params.tensorDim = 3;
  for (unsigned dim = 0; dim < 3; ++dim) {
    params.permutation[dim] = static_cast<TransposePermutationDim>(dim);
  }
  std::swap(params.permutation[1], params.permutation[2]);
  builder.node({"transpose", {src}, {dst}, params});

  builder.compile(ctx.cache, key);
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT collective: duplicate gather-transpose recipe");
  ctx.sig_recipes.emplace(structure, it->second.get());
  return *it->second;
}

}  // namespace

CommunicatorRegistry& communicator_registry(Context& ctx) {
  if (ctx.comm_state) {
    return *static_cast<CommunicatorRegistry*>(ctx.comm_state.get());
  }
  std::lock_guard lock(ctx.cold_mutex);
  if (!ctx.comm_state) {
    auto registry = std::make_shared<CommunicatorRegistry>();
    Context* raw_ctx = &ctx;
    ctx.comm_state = registry;
    ctx.comm_trim = [raw_ctx, registry]() { registry->trim_scratch(*raw_ctx); };
    ctx.comm_teardown = [raw_ctx, registry](bool abort_mode) {
      registry->teardown_all(*raw_ctx, abort_mode);
    };
  }
  return *static_cast<CommunicatorRegistry*>(ctx.comm_state.get());
}

uint32_t CommunicatorRegistry::register_group(Context& ctx, int rank, int world_size,
                                              std::string group_name) {
  TORCH_CHECK(world_size >= 1 && rank >= 0 && rank < world_size,
              "GaudiRT collective: invalid rank ", rank, " or world_size ", world_size);
  std::lock_guard lock(mutex_);
  const auto id = static_cast<uint32_t>(groups_.size());
  auto grp = std::make_unique<CommGroup>(
      id, rank, world_size, std::move(group_name), ctx.device.device_id());
  if (world_size == 1) {
    grp->initialized = true;
  }
  groups_.push_back(std::move(grp));
  return id;
}

void CommunicatorRegistry::init_group(Context& ctx, uint32_t comm_id, const hcclUniqueId& uid) {
  CommGroup* grp = nullptr;
  {
    std::lock_guard lock(mutex_);
    TORCH_CHECK(comm_id < groups_.size(), "GaudiRT collective: invalid comm_id ", comm_id);
    grp = groups_[comm_id].get();
    TORCH_CHECK(!grp->destroyed, "GaudiRT collective: communicator ", comm_id, " was destroyed");
    if (grp->initialized) return;
  }

  if (grp->world_size > 1) {
    synStreamHandle stream = ctx.streams.get(ctx.streams.create());
    hcclComm_t comm = nullptr;
    uint64_t barrier_addr = 0;
    try {
      ctx.prepare_stream(stream);
      barrier_addr = ctx.allocator.allocate(BlockCachingAllocator::kAlignment, stream);
      TORCH_CHECK(
          synMemsetD32Async(barrier_addr, 0, BlockCachingAllocator::kAlignment / 4, stream) == synSuccess,
          "GaudiRT collective: barrier slot zero-init failed");
      const hcclResult_t res = hcclCommInitRank(&comm, grp->world_size, uid, grp->rank);
      check_hccl(res, "hcclCommInitRank");
    } catch (...) {
      if (barrier_addr != 0) {
        ctx.allocator.record_stream(barrier_addr, stream);
        ctx.allocator.free(barrier_addr);
      }
      if (comm) hcclCommAbort(comm);
      throw;
    }
    std::lock_guard lock(mutex_);
    grp->comm_stream = stream;
    grp->comm = comm;
    grp->barrier_address = barrier_addr;
  }
  std::lock_guard lock(mutex_);
  grp->initialized = true;
}

CommGroup& CommunicatorRegistry::group(uint32_t comm_id) {
  TORCH_CHECK(comm_id < groups_.size(), "GaudiRT collective: unknown comm_id ", comm_id);
  auto* grp = groups_[comm_id].get();
  TORCH_CHECK(grp && grp->initialized && !grp->destroyed,
              "GaudiRT collective: communicator ", comm_id, " is not active");
  return *grp;
}

uint64_t CommunicatorRegistry::ensure_scratch(Context& ctx, CommGroup& grp,
                                              uint64_t bytes, synStreamHandle stream) {
  constexpr uint64_t kAlign = BlockCachingAllocator::kAlignment;
  const uint64_t aligned_bytes = (std::max<uint64_t>(bytes, kAlign) + kAlign - 1) & ~(kAlign - 1);
  if (grp.scratch_bytes < aligned_bytes) {
    if (grp.scratch_address != 0) {
      if (grp.scratch_stream) ctx.allocator.record_stream(grp.scratch_address, grp.scratch_stream);
      ctx.allocator.free(grp.scratch_address);
      grp.scratch_address = 0;
      grp.scratch_bytes = 0;
      grp.scratch_stream = nullptr;
    }
    grp.scratch_address = ctx.allocator.allocate(aligned_bytes, stream);
    grp.scratch_bytes = aligned_bytes;
  }
  grp.scratch_stream = stream;
  ctx.allocator.record_stream(grp.scratch_address, stream);
  return grp.scratch_address;
}

void CommunicatorRegistry::trim_scratch(Context& ctx) {
  std::lock_guard lock(mutex_);
  for (auto& grp : groups_) {
    if (grp && grp->scratch_address != 0) {
      if (grp->scratch_stream) {
        ctx.allocator.record_stream(grp->scratch_address, grp->scratch_stream);
      }
      ctx.allocator.free(grp->scratch_address);
      grp->scratch_address = 0;
      grp->scratch_bytes = 0;
      grp->scratch_stream = nullptr;
    }
  }
}

bool CommunicatorRegistry::abort_group(uint32_t comm_id) {
  std::lock_guard lock(mutex_);
  if (comm_id >= groups_.size()) return false;
  auto& grp = groups_[comm_id];
  if (!grp || grp->destroyed) return false;
  grp->aborted = true;
  grp->destroyed = true;
  const bool had_comm = (grp->comm != nullptr);
  // Gaudi2 libhcl.so routes hcclCommAbort() directly into HclGen2::hcclCommDestroy_impl()
  // -> Scal::completionGroupWait() -> hlthunk_wait_for_interrupt_by_handle, which blocks
  // indefinitely whenever a peer is dead during an in-flight collective. Drop the handle
  // without calling blocking hcclCommAbort and let kernel hl_device_release() tear down
  // all QPs synchronously on process exit.
  grp->comm = nullptr;
  grp->comm_stream = nullptr;
  return had_comm;
}

void CommunicatorRegistry::destroy_group(Context& ctx, uint32_t comm_id, bool abort_mode) {
  std::lock_guard lock(mutex_);
  if (comm_id >= groups_.size()) return;
  auto& grp = groups_[comm_id];
  if (!grp) return;
  if (grp->scratch_address != 0) {
    if (grp->scratch_stream) {
      ctx.allocator.record_stream(grp->scratch_address, grp->scratch_stream);
    }
    ctx.allocator.free(grp->scratch_address);
    grp->scratch_address = 0;
    grp->scratch_bytes = 0;
    grp->scratch_stream = nullptr;
  }
  if (grp->barrier_address != 0) {
    if (grp->comm_stream) {
      ctx.allocator.record_stream(grp->barrier_address, grp->comm_stream);
    }
    ctx.allocator.free(grp->barrier_address);
    grp->barrier_address = 0;
  }
  if (grp->destroyed) return;
  grp->destroyed = true;
  if (!grp->initialized) return;
  if (grp->comm_stream && !abort_mode) {
    synStreamSynchronize(grp->comm_stream);
  }
  if (grp->comm) {
    if (!abort_mode) {
      hcclCommDestroy(grp->comm);
    }
    grp->comm = nullptr;
  }
  grp->comm_stream = nullptr;
}

void CommunicatorRegistry::teardown_all(Context& ctx, bool abort_mode) {
  std::lock_guard lock(mutex_);
  for (auto it = groups_.rbegin(); it != groups_.rend(); ++it) {
    auto& grp = *it;
    if (!grp || grp->destroyed) continue;
    if (grp->scratch_address != 0) {
      if (grp->scratch_stream) {
        ctx.allocator.record_stream(grp->scratch_address, grp->scratch_stream);
      }
      ctx.allocator.free(grp->scratch_address);
      grp->scratch_address = 0;
      grp->scratch_bytes = 0;
      grp->scratch_stream = nullptr;
    }
    if (grp->barrier_address != 0) {
      if (grp->comm_stream) {
        ctx.allocator.record_stream(grp->barrier_address, grp->comm_stream);
      }
      ctx.allocator.free(grp->barrier_address);
      grp->barrier_address = 0;
    }
    grp->destroyed = true;
    if (!grp->initialized) continue;
    if (grp->comm_stream && !abort_mode) {
      synStreamSynchronize(grp->comm_stream);
    }
    if (grp->comm) {
      if (!abort_mode) {
        hcclCommDestroy(grp->comm);
      }
      grp->comm = nullptr;
    }
    grp->comm_stream = nullptr;
  }
}

void CommunicatorRegistry::record_tensor_on_stream(Context& ctx, const at::Tensor& tensor,
                                                   synStreamHandle stream) {
  if (!tensor.numel()) return;
  const auto& alloc = validated_program_input(tensor, ctx);
  if (alloc.stream != stream) {
    const auto addr = reinterpret_cast<uint64_t>(tensor.data_ptr());
    if (alloc.kind == AllocationKind::graph) {
      std::lock_guard lock(ctx.cold_mutex);
      if (ctx.graph_pool) ctx.graph_pool->record_stream(addr, stream);
    } else {
      ctx.allocator.record_stream(addr, stream);
    }
  }
}

HcclTransferSpec CommunicatorRegistry::resolve_hccl_transfer(
    uint64_t numel, at::ScalarType dtype, bool is_reduction) {
  switch (dtype) {
    case at::kBFloat16:
      return {static_cast<size_t>(numel), hcclBfloat16};
    case at::kHalf:
      return {static_cast<size_t>(numel), hcclFloat16};
    case at::kFloat:
      return {static_cast<size_t>(numel), hcclFloat32};
    default:
      break;
  }
  TORCH_CHECK(!is_reduction,
              "GaudiRT collective: Gaudi2 HCCL arithmetic reduction supports only BF16/FP16/FP32, got ",
              c10::toString(dtype));
  switch (dtype) {
    case at::kChar:
    case at::kByte:
    case at::kBool:
    case at::kFloat8_e4m3fn:
    case at::kFloat8_e5m2:
    case at::kShort:
    case at::kInt:
    case at::kLong:
    case at::kDouble: {
      const uint64_t bytes = numel * static_cast<uint64_t>(c10::elementSize(dtype));
      if (bytes % 4 == 0) {
        return {static_cast<size_t>(bytes / 4), hcclFloat32};
      }
      if (bytes % 2 == 0) {
        return {static_cast<size_t>(bytes / 2), hcclBfloat16};
      }
      TORCH_CHECK(false,
                  "GaudiRT collective: Gaudi2 HCCL raw byte transfer requires an even byte count, got ",
                  bytes, " bytes for ", c10::toString(dtype));
    }
    default:
      TORCH_CHECK(false, "GaudiRT collective: unsupported tensor dtype ", c10::toString(dtype));
  }
}

std::string CommunicatorRegistry::pci_bus_id_for_module(uint32_t module_id) {
  static std::mutex cache_mu;
  static std::unordered_map<uint32_t, std::string> cache;
  {
    std::lock_guard lock(cache_mu);
    if (auto it = cache.find(module_id); it != cache.end()) return it->second;
  }
  namespace fs = std::filesystem;
  const char* roots[] = {"/sys/class/accel", "/sys/class/habanalabs"};
  std::string found = "unknown";
  for (const char* root : roots) {
    std::error_code ec;
    if (!fs::exists(root, ec)) continue;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
      if (ec) break;
      const fs::path mod_path = entry.path() / "device" / "module_id";
      std::ifstream in(mod_path);
      if (!in.is_open()) continue;
      uint32_t parsed = UINT32_MAX;
      if (!(in >> parsed) || parsed != module_id) continue;
      std::error_code cec;
      const fs::path dev_dir = fs::canonical(entry.path() / "device", cec);
      if (!cec && !dev_dir.filename().empty()) {
        found = dev_dir.filename().string();
        break;
      }
    }
    if (found != "unknown") break;
  }
  if (found != "unknown") {
    std::lock_guard lock(cache_mu);
    cache.emplace(module_id, found);
  }
  return found;
}

void CommunicatorRegistry::check_hccl(hcclResult_t status, const char* op) {
  if (status != hcclSuccess) {
    const char* msg = hcclGetErrorString(status);
    std::string dev_info;
    try {
      if (is_initialized()) {
        auto ctx = current();
        const uint32_t mod = ctx->device.module_id();
        dev_info = " [module_id=" + std::to_string(mod) +
                   ", pci=" + pci_bus_id_for_module(mod) + "]";
      }
    } catch (...) {
    }
    TORCH_CHECK(false, "GaudiRT collective: ", op, " failed with status=",
                static_cast<int>(status), " (", (msg ? msg : "unknown"), ")", dev_info);
  }
}

bool CommunicatorRegistry::should_gather_reduce(uint64_t exact_elements, uint32_t bucket_elements,
                                                int world_size, at::ScalarType dtype) {
  if (world_size <= 2 || world_size > 8) return false;
  if (dtype != at::kBFloat16 && dtype != at::kFloat) return false;
  if (exact_elements == 0 || bucket_elements < exact_elements) return false;
  const uint64_t elem_size = c10::elementSize(dtype);
  const uint64_t exact_bytes = exact_elements * elem_size;
  if (exact_bytes % BlockCachingAllocator::kAlignment != 0) return false;
  if (static_cast<uint64_t>(world_size) * static_cast<uint64_t>(bucket_elements) >
      static_cast<uint64_t>(INT32_MAX)) {
    return false;
  }
  const uint64_t total_bucket_bytes =
      static_cast<uint64_t>(world_size) * static_cast<uint64_t>(bucket_elements) * elem_size;
  return total_bucket_bytes <= kMaxGatherReduceBytes;
}

void CommunicatorRegistry::launch_rank_sum(Context& ctx, uint64_t gathered_addr, uint64_t dst_addr,
                                           uint64_t exact_elements, uint32_t bucket_elements,
                                           uint32_t world_size, at::ScalarType dtype,
                                           synStreamHandle stream) {
  TORCH_CHECK(exact_elements >= 1 && exact_elements <= bucket_elements,
              "GaudiRT collective: invalid rank_sum extent");
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx.cold_mutex);
    recipe = &rank_sum_recipe(ctx, bucket_elements, world_size, dtype);
  }
  c10::SmallVector<synLaunchTensorInfo, 4> bindings(recipe->tensors.begin(), recipe->tensors.end());
  bindings[0].pTensorAddress = gathered_addr;
  bindings[0].tensorSize[0] = exact_elements * static_cast<uint64_t>(world_size);
  bindings[1].pTensorAddress = dst_addr;
  bindings[1].tensorSize[0] = exact_elements;
  auto workspace = ctx.acquire_stream_workspace(stream, recipe->workspace);
  const synStatus st = synLaunch(stream, bindings.data(), bindings.size(),
                                 workspace.address, recipe->recipe, 0);
  TORCH_CHECK(st == synSuccess, "GaudiRT collective: rank_sum launch failed, status=",
              static_cast<int>(st));
}

void CommunicatorRegistry::launch_gather_transpose(Context& ctx, uint64_t gathered_addr,
                                                   uint64_t dst_addr, uint64_t world_size,
                                                   uint64_t batch_rows, uint64_t cols,
                                                   at::ScalarType dtype, synStreamHandle stream) {
  ColdRecipe* recipe = nullptr;
  {
    std::lock_guard lock(ctx.cold_mutex);
    recipe = &gather_transpose_recipe(ctx, world_size, batch_rows, cols, dtype);
  }
  c10::SmallVector<synLaunchTensorInfo, 4> bindings(recipe->tensors.begin(), recipe->tensors.end());
  bindings[0].pTensorAddress = gathered_addr;
  bindings[1].pTensorAddress = dst_addr;
  if (batch_rows > 0 && batch_rows <= static_cast<uint64_t>(kMaxBucketRows)) {
    bindings[0].tensorSize[1] = batch_rows;
    bindings[1].tensorSize[2] = batch_rows;
  }
  auto workspace = ctx.acquire_stream_workspace(stream, recipe->workspace);
  const synStatus st = synLaunch(stream, bindings.data(), bindings.size(),
                                 workspace.address, recipe->recipe, 0);
  TORCH_CHECK(st == synSuccess, "GaudiRT collective: gather_transpose launch failed, status=",
              static_cast<int>(st));
}

at::Tensor rank_sum_validated(const at::Tensor& gathered, int64_t world_size) {
  TORCH_CHECK(gathered.defined() && gathered.device().is_privateuseone() &&
              gathered.is_contiguous() && gathered.dim() >= 1 && gathered.dim() <= 5 &&
              (gathered.scalar_type() == at::kBFloat16 || gathered.scalar_type() == at::kFloat) &&
              world_size >= 2 && world_size <= 8 && gathered.size(0) >= world_size &&
              (gathered.size(0) % world_size) == 0,
              "GaudiRT collective: invalid _rank_sum_validated input");
  auto ctx = current();
  TORCH_CHECK(gathered.device().index() == ctx->device_index,
              "GaudiRT collective: device mismatch in _rank_sum_validated");
  std::vector<int64_t> out_sizes(gathered.sizes().begin(), gathered.sizes().end());
  out_sizes[0] /= world_size;
  const uint64_t exact_elems = static_cast<uint64_t>(gathered.numel() / world_size);
  const uint32_t bucket_elems = std::max<uint32_t>(
      static_cast<uint32_t>(exact_elems),
      std::bit_ceil(static_cast<uint32_t>(std::min<uint64_t>(exact_elems, 1ULL << 30))));
  auto out = at::empty(out_sizes, gathered.options());
  const auto stream = ctx->stream();
  CommunicatorRegistry::record_tensor_on_stream(*ctx, gathered, stream);
  CommunicatorRegistry::launch_rank_sum(
      *ctx, address_of(gathered, *ctx), address_of(out, *ctx),
      exact_elems, bucket_elems, static_cast<uint32_t>(world_size),
      gathered.scalar_type(), stream);
  return out;
}

}  // namespace gaudirt::generic
