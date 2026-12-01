// SPDX-License-Identifier: Apache-2.0
#include "attention_plan.hpp"

#include "bucket_program.hpp"
#include "graph_builder.hpp"
#include "layout_copy.hpp"
#include "paged_kv_pool.hpp"
#include "paged_metadata.hpp"
#include "temporaries.hpp"
#include "gaudirt/common/sha256.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstring>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace gaudirt::generic {
using namespace runtime;
namespace {
constexpr uint64_t kAlignment = BlockCachingAllocator::kAlignment;
// Keep this limit consistent with the 4D generic attention provider's Glue (kMaxScoreElements4d).
constexpr uint64_t kMaxTileScoreElements = 16ULL * 1024 * 1024;
uint64_t align(uint64_t size) { return (size + kAlignment - 1) & ~(kAlignment - 1); }

void release_attention_plan(void* pointer) {
  std::unique_ptr<AttentionPlan> plan(static_cast<AttentionPlan*>(pointer));
  if (auto ctx = plan->owner.lock()) ctx->attention_staging().release(plan->staging_slot, plan->stream);
}

ColdRecipe& indices_recipe(Context& ctx, uint32_t rows, uint32_t tasks, uint64_t map_elements) {
  const uint64_t map_cap = std::min<uint64_t>(
      static_cast<uint64_t>(INT32_MAX),
      std::max<uint64_t>(1ULL << 20, std::bit_ceil(map_elements)));
  const uint64_t req_cap = std::max<uint64_t>(kMaxBucketRows, std::bit_ceil(static_cast<uint64_t>(rows)));
  const std::string structure = "attention_indices_v3:" + std::to_string(req_cap) + ":" +
                                std::to_string(tasks) + ":" + std::to_string(map_cap);
  const auto digest = common::sha256_bytes(reinterpret_cast<const uint8_t*>(structure.data()), structure.size());
  const auto key = "attention_indices_" + digest;
  if (auto found = ctx.cold_recipes.find(key); found != ctx.cold_recipes.end()) return *found->second;
  auto recipe = std::make_unique<ColdRecipe>(5);
  const auto prefix = "g" + digest.substr(0, 12) + "_t" + std::to_string(tasks);
  SynapseGraphBuilder graph(prefix, *recipe);
  auto map = graph.tensor(syn_type_int32, {map_cap}, 0, -1, 0, true);
  auto requests = graph.tensor(syn_type_int32, {req_cap}, 1, -1, 0, true);
  auto work = graph.tensor(syn_type_int32, {4, tasks}, 2);
  auto context = graph.tensor(syn_type_int32, {1}, 3);
  auto output = graph.tensor(syn_type_int32, {64, tasks}, 4);
  graph.node({"gk_attn_tile_indices_i32_v1", {map, requests, work, context}, {output}, {}});
  graph.compile(ctx.cache, key);
  auto [it, inserted] = ctx.cold_recipes.emplace(key, std::move(recipe));
  TORCH_CHECK(inserted, "GaudiRT attention: duplicate index recipe");
  return *it->second;
}
}  // namespace

AttentionStagingPool::AttentionStagingPool(Context& context)
    : context_(context), events_(context.device.device_id()) {}

AttentionStagingPool::~AttentionStagingPool() {
  release_all();
}

void AttentionStagingPool::prepare_stream(synStreamHandle stream) {
  std::lock_guard lock(mutex_);
  events_.prepare(stream);
}

void AttentionStagingPool::release_all() {
  for (auto& slot : slots_) {
    if (slot.recorded)
      TORCH_CHECK(events_.synchronize(slot.completed) == synSuccess,
                  "GaudiRT attention: staging completion wait failed");
    if (slot.host) context_.pinned.free(slot.host);
    if (slot.address) context_.allocator.free(slot.address);
  }
  slots_.clear();
}

bool AttentionStagingPool::trim() {
  std::lock_guard lock(mutex_);
  for (const auto& slot : slots_) if (slot.in_use) return false;
  release_all();
  return true;
}

AttentionStagingPool::Lease AttentionStagingPool::acquire(uint64_t device_bytes, uint64_t host_bytes) {
  std::lock_guard lock(mutex_);
  size_t empty_index = slots_.size();
  for (size_t i = 0; i < slots_.size(); ++i) {
    auto& slot = slots_[i];
    if (slot.in_use) continue;
    if (slot.address == 0 && slot.host == nullptr) {
      if (empty_index == slots_.size()) empty_index = i;
      continue;
    }
    if (slot.device_bytes < device_bytes || slot.host_bytes < host_bytes) continue;
    if (slot.recorded) {
      const auto status = events_.query(slot.completed);
      TORCH_CHECK(status == synSuccess || status == synBusy, "GaudiRT attention: staging event query failed");
      if (status == synBusy) continue;
      slot.recorded = false;
    }
    slot.in_use = true;
    return {i, slot.address, slot.host};
  }
  // Reclaim idle undersized slots before growing so monotonically increasing
  // chunked-prefill steps do not accumulate dead pinned/HBM buffers.
  auto reclaim_slot = [&](Slot& slot, bool wait) -> bool {
    if (slot.in_use || (slot.address == 0 && slot.host == nullptr)) return false;
    if (slot.recorded) {
      if (wait) {
        TORCH_CHECK(events_.synchronize(slot.completed) == synSuccess,
                    "GaudiRT attention: staging completion wait failed");
      } else {
        const auto status = events_.query(slot.completed);
        TORCH_CHECK(status == synSuccess || status == synBusy, "GaudiRT attention: staging event query failed");
        if (status == synBusy) return false;
      }
      slot.recorded = false;
    }
    if (slot.host) context_.pinned.free(slot.host);
    if (slot.address) context_.allocator.free(slot.address);
    slot.host = nullptr;
    slot.address = 0;
    slot.device_bytes = 0;
    slot.host_bytes = 0;
    return true;
  };
  for (size_t i = 0; i < slots_.size(); ++i) {
    auto& slot = slots_[i];
    if (!slot.in_use && (slot.device_bytes < device_bytes || slot.host_bytes < host_bytes)) {
      if (reclaim_slot(slot, /*wait=*/false) && empty_index == slots_.size()) empty_index = i;
    }
  }
  if (context_.pinned.largest_free_block() < host_bytes ||
      context_.allocator.largest_free_block() < device_bytes) {
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (reclaim_slot(slots_[i], /*wait=*/true) && empty_index == slots_.size()) empty_index = i;
      if (context_.pinned.largest_free_block() >= host_bytes &&
          context_.allocator.largest_free_block() >= device_bytes) {
        break;
      }
    }
  }
  Slot slot;
  slot.device_bytes = device_bytes;
  slot.host_bytes = host_bytes;
  slot.in_use = true;
  try {
    slot.address = context_.allocator.allocate(device_bytes, context_.device.h2d_stream());
    slot.host = context_.pinned.allocate(host_bytes);
    if (empty_index < slots_.size()) {
      slots_[empty_index] = slot;
      return {empty_index, slot.address, slot.host};
    }
    slots_.push_back(slot);
  } catch (...) {
    if (slot.host) context_.pinned.free(slot.host);
    if (slot.address) context_.allocator.free(slot.address);
    throw;
  }
  return {slots_.size() - 1, slot.address, slot.host};
}

void AttentionStagingPool::release(size_t index, synStreamHandle compute) {
  std::lock_guard lock(mutex_);
  TORCH_CHECK(index < slots_.size() && slots_[index].in_use, "GaudiRT attention: invalid staging lease");
  auto& slot = slots_[index];
  const auto completion = events_.prepare(compute);
  const auto status = events_.query(completion);
  TORCH_CHECK(status == synSuccess || status == synBusy, "GaudiRT attention: staging event query failed");
  slot.completed = events_.record(compute);
  slot.recorded = true;
  slot.in_use = false;
}

const AttentionPlan& attention_plan_data(const at::Tensor& tensor, const Context& ctx) {
  TORCH_CHECK(tensor.device().type() == c10::kPrivateUse1 && tensor.device().index() == ctx.device_index,
              "GaudiRT attention: expected a device metadata plan");
  const auto* plan = tensor.storage().data_ptr().cast_context<AttentionPlan>(release_attention_plan);
  TORCH_CHECK(plan && plan->owner.lock().get() == &ctx &&
              reinterpret_cast<uint64_t>(tensor.data_ptr()) == plan->address,
              "GaudiRT attention: invalid or expired metadata plan");
  return *plan;
}

at::Tensor PagedMetadata::attention_plan(int64_t query_heads, int64_t kv_heads, int64_t head_dim) {
  return attention_plan_for(query_heads, kv_heads, head_dim, -1);
}

at::Tensor PagedMetadata::attention_plan_for(int64_t query_heads, int64_t kv_heads, int64_t head_dim,
                                             int64_t sliding_window) {
  TORCH_CHECK(sliding_window == -1 || (sliding_window > 0 && sliding_window <= INT32_MAX),
              "GaudiRT attention: invalid sliding window size");
  const int64_t normalized_window = sliding_window > 0 ? sliding_window : -1;
  auto ctx = current();
  if (normalized_window <= 0 && attention_plan_.defined()) {
    const auto& plan = attention_plan_data(attention_plan_, *ctx);
    TORCH_CHECK(plan.query_heads == query_heads && plan.kv_heads == kv_heads && plan.head_dim == head_dim,
                "GaudiRT attention: metadata already bound to different head geometry");
    return attention_plan_;
  }
  if (normalized_window > 0) {
    for (const auto& [win, cached_tensor] : swa_attention_plans_) {
      if (win == normalized_window) {
        const auto& plan = attention_plan_data(cached_tensor, *ctx);
        TORCH_CHECK(plan.query_heads == query_heads && plan.kv_heads == kv_heads && plan.head_dim == head_dim,
                    "GaudiRT attention: metadata already bound to different head geometry");
        return cached_tensor;
      }
    }
  }
  TORCH_CHECK(query_heads > 0 && query_heads <= 256 && kv_heads > 0 && kv_heads <= 256 &&
              query_heads % kv_heads == 0 && (head_dim == 64 || head_dim == 128 || head_dim == 256) &&
              slots_ > 0 && static_cast<uint64_t>(slots_) <= kMaxPagedKvSlots + 64 &&
              2 * paged_kv_descriptor_slots(slots_) * static_cast<uint64_t>(kv_heads) <=
                  static_cast<uint64_t>(INT32_MAX) &&
              request_count_ > 0 && context_ > 0 && mapping_.numel() <= INT32_MAX,
              "GaudiRT attention: unsupported head or request-map geometry");

  auto plan = std::make_unique<AttentionPlan>();
  plan->owner = ctx;
  plan->rows = rows_;
  plan->slots = slots_;
  plan->query_heads = query_heads;
  plan->kv_heads = kv_heads;
  plan->head_dim = head_dim;
  plan->sliding_window = normalized_window;
  std::vector<std::array<int32_t, 4>> tasks;
  bool all_decode = !sequences_.empty() && rows_ == static_cast<int64_t>(sequences_.size());
  int32_t max_decode_end = 0;
  uint64_t sum_decode_kv = 0;
  std::vector<int32_t> decode_valid_keys;
  std::vector<int32_t> decode_kv_starts;
  if (all_decode) {
    decode_valid_keys.reserve(sequences_.size());
    decode_kv_starts.reserve(sequences_.size());
    for (const auto& sequence : sequences_) {
      if (sequence.length != 1) {
        all_decode = false;
        break;
      }
      const int32_t full_visible = sequence.prefix + 1;
      const int32_t effective_len = (normalized_window > 0)
          ? std::min<int32_t>(full_visible, static_cast<int32_t>(normalized_window))
          : full_visible;
      const uint32_t seq_kv = (effective_len > 512)
          ? static_cast<uint32_t>((effective_len + 511) & ~511)
          : std::max<uint32_t>(128, static_cast<uint32_t>((effective_len + 127) & ~127));
      max_decode_end = std::max(max_decode_end, effective_len);
      sum_decode_kv += seq_kv;
      decode_valid_keys.push_back(effective_len);
      decode_kv_starts.push_back(normalized_window > 0 ? (full_visible - effective_len) : 0);
    }
  }
  const uint32_t b_bucket = all_decode ? std::bit_ceil(static_cast<uint32_t>(rows_)) : 0;
  const uint32_t batched_kv = !all_decode ? 0
      : (max_decode_end > 512
             ? static_cast<uint32_t>((max_decode_end + 511) & ~511)
             : std::max<uint32_t>(128, static_cast<uint32_t>((max_decode_end + 127) & ~127)));
  const bool use_batched_decode = all_decode &&
      max_decode_end > 0 && max_decode_end <= 8192 &&
      b_bucket <= 256 &&
      static_cast<uint64_t>(b_bucket) * kv_heads <= 65536 &&
      static_cast<uint64_t>(batched_kv) * query_heads * b_bucket <= 32ULL * 1024 * 1024 &&
      static_cast<uint64_t>(b_bucket) * batched_kv <=
          std::max<uint64_t>(2 * sum_decode_kv, static_cast<uint64_t>(b_bucket) * 512);

  if (use_batched_decode) {
    plan->batched_decode.enabled = true;
    plan->batched_decode.batch_bucket = b_bucket;
    plan->batched_decode.kv_bucket = batched_kv;
    plan->batched_decode.indices_offset = 0;
    tasks.reserve(static_cast<size_t>(2) * b_bucket * kv_heads * (batched_kv / 64));
    for (int32_t kind = 0; kind < 2; ++kind) {
      for (uint32_t seq = 0; seq < b_bucket; ++seq) {
        const bool active = seq < sequences_.size();
        const int32_t row = active ? sequences_[seq].row : 0;
        const int32_t valid_len = active ? decode_valid_keys[seq] : 0;
        const int32_t kv_start = active ? decode_kv_starts[seq] : 0;
        for (int32_t head = 0; head < kv_heads; ++head) {
          const int32_t head_base = static_cast<int32_t>((kind * kv_heads + head) * slots_);
          for (uint32_t key = 0; key < batched_kv; key += 64) {
            const auto lanes = active ? std::clamp(valid_len - static_cast<int32_t>(key), 0, 64) : 0;
            tasks.push_back({row, kv_start + static_cast<int32_t>(key), lanes, head_base});
          }
        }
      }
    }
  } else {
  for (const auto& sequence : sequences_) {
    // All query blocks in the same sequence share identical request_id, so full
    // KV tiles at the same (kv_start_pos + first, kv_bucket) reuse one tile-index slice.
    std::unordered_map<uint64_t, uint64_t> shared_full_tiles;
    for (int32_t done = 0; done < sequence.length;) {
      const int32_t remaining = sequence.length - done;
      const int32_t full_visible = sequence.prefix + done + remaining;
      const bool is_decode_step = (remaining == 1);
      const bool swa_active = (normalized_window > 0);
      const int32_t effective_len = (is_decode_step && swa_active)
          ? std::min<int32_t>(full_visible, static_cast<int32_t>(normalized_window))
          : full_visible;
      const int32_t end = is_decode_step ? effective_len : full_visible;
      int32_t count = std::min<int32_t>(remaining, 256);
      uint32_t q_bucket = std::bit_ceil(static_cast<uint32_t>(count));
      const uint32_t direct_kv = (is_decode_step && end > 512 && end <= 8192)
          ? static_cast<uint32_t>((end + 511) & ~511)
          : std::max<uint32_t>(128, std::bit_ceil(static_cast<uint32_t>(end)));
      // Account for BF16 K/V, FP32 scores and exponentials, and BF16 probabilities.
      // Leave SRAM headroom for graph scheduling instead of tying the choice to a model geometry.
      const uint64_t fused_bytes = uint64_t{direct_kv} *
          (4 * static_cast<uint64_t>(kv_heads) * static_cast<uint64_t>(head_dim) +
           10 * static_cast<uint64_t>(query_heads));
      constexpr uint64_t kFusedDecodeBudget = 40ULL * 1024 * 1024;
      const bool single_decode = is_decode_step &&
          (end <= 4096 || (end <= 8192 && fused_bytes <= kFusedDecodeBudget));
      const bool short_prefill = end <= 512 &&
          uint64_t{q_bucket} * direct_kv * static_cast<uint64_t>(query_heads) <= 4 * 1024 * 1024;
      if (!single_decode && !short_prefill) {
        const uint64_t row_cap = sequence.length >= 2048 ? 512ULL : 256ULL;
        const auto max_rows = std::bit_floor(static_cast<uint32_t>(std::min<uint64_t>(
            row_cap, kMaxTileScoreElements / (kTileKvBucket * static_cast<uint64_t>(query_heads)))));
        count = std::min<int32_t>(remaining, static_cast<int32_t>(max_rows));
        q_bucket = std::bit_ceil(static_cast<uint32_t>(count));
      }
      const int32_t visible = is_decode_step ? effective_len : (sequence.prefix + done + count);
      const int32_t kv_start_pos = (is_decode_step && swa_active) ? (full_visible - effective_len) : 0;
      const int32_t min_pos = sequence.prefix + done;
      const int32_t window_start = (!is_decode_step && swa_active)
          ? std::max<int32_t>(0, min_pos - static_cast<int32_t>(normalized_window) + 1)
          : 0;
      const uint32_t kv_bucket = (single_decode || short_prefill) ? direct_kv : kTileKvBucket;
      AttentionBlock block{};
      block.first_row = sequence.row + done;
      block.valid_rows = count;
      block.query_bucket = q_bucket;
      block.kv_bucket = kv_bucket;
      block.kv_source_row = (sequence.prefix == 0 && kv_start_pos == 0 && window_start == 0)
          ? sequence.row : -1;
      struct CandidateTile { int32_t first; int32_t valid; };
      std::vector<CandidateTile> kept_tiles;
      for (int32_t first = 0; first < visible; first += kv_bucket) {
        const int32_t valid = std::min<int32_t>(kv_bucket, visible - first);
        const int32_t tile_end = first + valid - 1;
        if (!is_decode_step && swa_active && tile_end < window_start) continue;
        kept_tiles.push_back({first, valid});
      }
      TORCH_CHECK(!kept_tiles.empty(), "GaudiRT attention: no visible KV tiles in sliding window");
      if (kept_tiles.size() <= 1 || kept_tiles.front().first != 0) block.kv_source_row = -1;
      const bool emit_tile_indices = (block.kv_source_row < 0);
      for (const auto& candidate : kept_tiles) {
        AttentionTile tile{};
        tile.first_key = candidate.first;
        tile.valid_keys = candidate.valid;
        if (emit_tile_indices) {
          const bool full_tile = (candidate.valid == static_cast<int32_t>(kv_bucket));
          const uint64_t tile_key =
              (static_cast<uint64_t>(static_cast<uint32_t>(kv_start_pos + candidate.first)) << 32) |
              static_cast<uint64_t>(kv_bucket);
          auto cached = full_tile ? shared_full_tiles.find(tile_key) : shared_full_tiles.end();
          if (cached != shared_full_tiles.end()) {
            tile.indices_offset = cached->second;
          } else {
            tile.indices_offset = static_cast<uint64_t>(tasks.size()) * 64 * sizeof(int32_t);
            for (int32_t kind = 0; kind < 2; ++kind) {
              for (int32_t head = 0; head < kv_heads; ++head) {
                for (int32_t key = 0; key < static_cast<int32_t>(kv_bucket); key += 64) {
                  const auto lanes = std::clamp(candidate.valid - key, 0, 64);
                  tasks.push_back({sequence.row, kv_start_pos + candidate.first + key, lanes,
                                   static_cast<int32_t>((kind * kv_heads + head) * slots_)});
                }
              }
            }
            if (full_tile) shared_full_tiles.emplace(tile_key, tile.indices_offset);
          }
        }
        block.tiles.push_back(tile);
      }
      plan->blocks.push_back(std::move(block));
      done += count;
    }
  }
  }
  TORCH_CHECK(tasks.size() <= (uint64_t{1} << 21), "GaudiRT attention: too many tile-index tasks");
  const auto task_bucket = tasks.empty() ? uint32_t{0} : std::bit_ceil(static_cast<uint32_t>(tasks.size()));
  const uint64_t index_bytes = static_cast<uint64_t>(task_bucket) * 64 * sizeof(int32_t);
  std::vector<int32_t> host(static_cast<size_t>(task_bucket) * 4, 0);
  for (size_t i = 0; i < tasks.size(); ++i)
    std::copy(tasks[i].begin(), tasks[i].end(), host.begin() + i * 4);
  auto append_aligned = [&](const std::vector<int32_t>& values) {
    host.resize(align(host.size() * sizeof(int32_t)) / sizeof(int32_t), 0);
    const uint64_t offset = index_bytes + host.size() * sizeof(int32_t);
    host.insert(host.end(), values.begin(), values.end());
    return offset;
  };
  const uint64_t context_offset = append_aligned({static_cast<int32_t>(context_)});
  plan->store_header_offset = append_aligned({static_cast<int32_t>(rows_), static_cast<int32_t>(slots_),
                                               static_cast<int32_t>(kv_heads)});
  if (use_batched_decode) {
    std::vector<int32_t> valid_keys_padded(b_bucket, 0);
    for (size_t i = 0; i < decode_valid_keys.size(); ++i) valid_keys_padded[i] = decode_valid_keys[i];
    plan->batched_decode.valid_keys_offset = append_aligned(valid_keys_padded);
  }
  size_t sequence_index = 0;
  for (auto& block : plan->blocks) {
    while (sequence_index + 1 < sequences_.size() &&
           block.first_row >= sequences_[sequence_index].row + sequences_[sequence_index].length)
      ++sequence_index;
    const auto& sequence = sequences_[sequence_index];
    std::vector<int32_t> positions(block.query_bucket, 0);
    const bool remapped_decode = (normalized_window > 0 && block.valid_rows == 1 && !block.tiles.empty());
    if (remapped_decode) {
      const auto& last_tile = block.tiles.back();
      positions[0] = last_tile.first_key + last_tile.valid_keys - 1;
    } else {
      for (int32_t i = 0; i < block.valid_rows; ++i)
        positions[i] = sequence.prefix + block.first_row - sequence.row + i;
    }
    block.positions_offset = append_aligned(positions);
    for (auto& tile : block.tiles)
      tile.header_offset = append_aligned({block.valid_rows, tile.valid_keys, tile.first_key});
    block.store_header_offset = append_aligned({block.valid_rows, static_cast<int32_t>(slots_),
                                                static_cast<int32_t>(kv_heads)});
  }
  const bool pending_metadata = !pending_host_.empty();
  const uint64_t pending_offset = pending_metadata ? append_aligned(pending_host_) : 0;
  host.resize(align(host.size() * sizeof(int32_t)) / sizeof(int32_t), 0);
  const uint64_t host_bytes = host.size() * sizeof(int32_t);
  plan->scratch_offset = index_bytes + host_bytes;
  plan->scratch_bytes = 0;
  for (const auto& block : plan->blocks) {
    if (block.tiles.size() <= kMaxFusedAttentionTiles) continue;
    const uint64_t stats = align(((block.query_bucket + 63) / 64 * 64) * query_heads * sizeof(float));
    const uint64_t output = align(static_cast<uint64_t>(block.query_bucket) * query_heads * head_dim * sizeof(float));
    plan->scratch_bytes = std::max(plan->scratch_bytes, 2 * (2 * stats + output));
  }
  plan->bytes = plan->scratch_offset + plan->scratch_bytes;
  const auto compute = ctx->stream();
  plan->stream = compute;
  const auto staging = ctx->attention_staging().acquire(plan->bytes, host_bytes);
  plan->address = staging.address;
  plan->staging_slot = staging.index;
  const auto address = plan->address;
  const auto bytes = plan->bytes;
  c10::DataPtr data(reinterpret_cast<void*>(address), plan.release(), release_attention_plan,
                    c10::Device(c10::kPrivateUse1, ctx->device_index));
  auto tensor = tensor_from_allocation(std::move(data), bytes, {static_cast<int64_t>(bytes / 4)},
      at::TensorOptions().device(c10::Device(c10::kPrivateUse1, ctx->device_index)).dtype(at::kInt));
  auto& stream_state = ctx->streams.state(active_stream_id);
  const auto h2d = ctx->device.h2d_stream();
  {
    std::memcpy(staging.host, host.data(), host_bytes);
    ctx->pinned.copy_h2d(address + index_bytes, staging.host, host_bytes, h2d, true);
    stream_state.metadata_ready.record_and_wait(h2d, compute);
  }
  if (pending_metadata) {
    const auto destination = address_of(header_, *ctx);
    ctx->allocator.record_stream(destination, compute);
    dma_copy(destination, nullptr, address + pending_offset, nullptr, 0, pending_host_.size(),
             sizeof(int32_t), compute, DRAM_TO_DRAM);
    finish_pending_metadata();
  }
  if (!tasks.empty()) {
    const auto map_address = address_of(mapping_, *ctx);
    const auto request_address = address_of(requests_, *ctx);
    ctx->allocator.record_stream(map_address, compute);
    ctx->allocator.record_stream(request_address, compute);
    ColdRecipe* recipe = nullptr;
    {
      std::lock_guard lock(ctx->cold_mutex);
      recipe = &indices_recipe(*ctx, bucket_, task_bucket, static_cast<uint64_t>(mapping_.numel()));
    }
    auto workspace = ctx->acquire_stream_workspace(compute, recipe->workspace);
    c10::SmallVector<synLaunchTensorInfo, 8> bindings(recipe->tensors.begin(), recipe->tensors.end());
    const std::array<uint64_t, 5> addresses{map_address, request_address, address + index_bytes,
                                            address + context_offset, address};
    for (size_t i = 0; i < addresses.size(); ++i) bindings[i].pTensorAddress = addresses[i];
    bindings[0].tensorSize[0] = mapping_.numel();
    bindings[1].tensorSize[0] = bucket_;
    TORCH_CHECK(synLaunch(compute, bindings.data(), bindings.size(), workspace.address,
                          recipe->recipe, 0) == synSuccess, "GaudiRT attention: tile-index launch failed");
  }
  if (normalized_window <= 0) {
    attention_plan_ = tensor;
  } else {
    swa_attention_plans_.emplace_back(normalized_window, tensor);
  }
  return tensor;
}

}  // namespace gaudirt::generic
