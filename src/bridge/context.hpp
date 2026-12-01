// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cold_recipe.hpp"
#include "gaudirt/runtime/block_caching_allocator.hpp"
#include "gaudirt/runtime/device_runtime.hpp"
#include "gaudirt/runtime/pinned_host_pool.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"

#include <c10/core/Device.h>
#include <c10/core/Stream.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gaudirt::generic {

struct Context;
class AttentionStagingPool;
class SegmentOutputPool;
struct EventState {
  Context* owner;
  synEventHandle handle;
  bool timing;
};
extern std::mutex event_mutex;
extern thread_local c10::StreamId active_stream_id;

class StreamRegistry {
 public:
  struct StreamState {
    StreamState(synDeviceId device, synStreamHandle stream);
    synStreamHandle handle;
    runtime::StreamEvent metadata_reusable, metadata_ready, validation_ready, validation_completed;
    runtime::StreamEvent h2d_reusable, h2d_ready, d2h_reusable, d2h_ready;
    std::mutex workspace_mutex;
    uint64_t workspace_address = 0;
    uint64_t workspace_bytes = 0;
  };

  StreamRegistry(synDeviceId device, synStreamHandle primary);
  ~StreamRegistry();
  c10::StreamId create();
  synStreamHandle get(c10::StreamId id);
  std::vector<synStreamHandle> handles();
  StreamState& state(c10::StreamId id);
  StreamState* primary_state() noexcept { return primary_; }
  StreamState* find(synStreamHandle handle);
  std::vector<StreamState*> all_states();
  void synchronize();

 private:
  synDeviceId device_;
  StreamState* primary_ = nullptr;
  std::mutex mutex_;
  std::vector<std::unique_ptr<StreamState>> streams_;
};

struct Context {
  Context(uint32_t module, uint64_t hbm_bytes, uint64_t pinned_bytes);
  ~Context();
  synStreamHandle stream();
  void synchronize_stream();
  void synchronize_all();
  void prepare_stream(synStreamHandle stream);
  AttentionStagingPool& attention_staging();
  struct StreamWorkspace {
    std::unique_lock<std::mutex> lock;
    uint64_t address = 0;
    explicit operator bool() const noexcept { return address != 0; }
  };
  // The caller holds cold_mutex when creating or accessing the graph pool.
  runtime::GraphPool& ensure_graph_pool(uint64_t budget, synStreamHandle stream);
  StreamWorkspace acquire_stream_workspace(synStreamHandle stream, uint64_t bytes);
  void trim_stream_workspaces();
  void register_segment_outputs(const std::shared_ptr<SegmentOutputPool>& pool);
  bool trim_segment_outputs();
  uint64_t row_count_address(uint32_t rows);
  uint64_t zero_int32_address(uint32_t slot = 0);
  uint64_t mxfp4_lut_address();
  static constexpr uint64_t kRowCountTableBytes = 4096 * 256;
  static constexpr uint32_t kZeroSlotCount = 8;
  static constexpr uint64_t kZeroSlotsBytes = kZeroSlotCount * 256;
  static constexpr uint64_t kMxfp4LutBytes = 512 * sizeof(uint16_t);
  static std::filesystem::path cache_path();
  static runtime::DeviceRuntime::Config config(uint32_t module);

  const uint64_t generation;
  c10::DeviceIndex device_index = 0;
  runtime::DeviceRuntime device;
  StreamRegistry streams;
  runtime::BlockCachingAllocator allocator;
  std::unique_ptr<runtime::GraphPool> graph_pool;
  runtime::PinnedHostPool pinned;
  std::unique_ptr<AttentionStagingPool> attention_staging_pool;
  std::mutex segment_outputs_mutex;
  std::vector<std::weak_ptr<SegmentOutputPool>> segment_outputs;
  std::shared_ptr<void> comm_state;
  std::function<void()> comm_trim;
  std::function<void(bool)> comm_teardown;
  std::once_flag row_count_once;
  uint64_t row_count_table = 0;
  std::once_flag zero_int32_once;
  uint64_t zero_int32_slot = 0;
  std::once_flag mxfp4_lut_once;
  uint64_t mxfp4_lut_slot = 0;
  runtime::RecipeCache cache;
  std::mutex cold_mutex;
  std::mutex copy_mutex;
  std::unordered_map<std::string, std::unique_ptr<ColdRecipe>> cold_recipes;
  std::unordered_map<std::string, ColdRecipe*> sig_recipes;
  std::unordered_map<uint64_t, ColdRecipe*> rank_sum_recipes;
  std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> attention_zero_states;
  std::unordered_set<EventState*> events;
};

}  // namespace gaudirt::generic
