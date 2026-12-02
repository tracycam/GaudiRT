// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <synapse_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

namespace gaudirt::runtime {

// Cache paths automatically include the compiler, providers, and calling graph
// builder binaries. A present but corrupt/unreadable entry is unlinked and
// treated as a cache miss so the caller cleanly recompiles.
class RecipeCache {
 public:
  RecipeCache() = default;
  explicit RecipeCache(std::filesystem::path directory,
                       uint64_t max_bytes = max_bytes_from_env());

  static uint64_t max_bytes_from_env();

  bool enabled() const noexcept { return !directory_.empty(); }
  const std::filesystem::path& directory() const noexcept { return directory_; }
  uint64_t max_bytes() const noexcept { return max_bytes_; }
  synRecipeHandle load(const std::string& key);
  void save(synRecipeHandle recipe, const std::string& key);
  std::pair<uint64_t, uint64_t> stats() const noexcept {
    return {loaded_, saved_};
  }

 private:
  std::filesystem::path file_for(const std::string& key) const;
  void evict_lru_if_needed(const std::filesystem::path& protected_path) const;

  std::filesystem::path directory_;
  uint64_t max_bytes_ = 0;
  uint64_t loaded_ = 0;
  uint64_t saved_ = 0;
};

synRecipeHandle compile_cached(synGraphHandle graph, const std::string& name,
                               const std::string& key, RecipeCache* cache);

void initialize_launch_tensor_ids(synRecipeHandle recipe,
                                  synLaunchTensorInfo* launch_infos,
                                  size_t count);

}  // namespace gaudirt::runtime
