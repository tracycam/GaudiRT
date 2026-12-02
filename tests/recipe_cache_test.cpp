// SPDX-License-Identifier: Apache-2.0
// Host-only unit tests for RecipeCache:
// - Hostname+pid+seq tagged atomic save for shared NFS/Lustre safety
// - Corrupt/truncated .recipe auto-recovery (unlink + cache miss + recompile)
// - mtime-based LRU eviction (and GAUDIRT_RECIPE_CACHE_MAX_GB env parsing)
#include "gaudirt/runtime/recipe_cache.hpp"

#include <cassert>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char* kMagicHeader = "GAUDIRT_MOCK_RECIPE_V1\n";
constexpr size_t kMockRecipeSize = 128;

std::vector<std::string> g_serialized_paths;
uint64_t g_compile_count = 0;

std::string expected_sanitized_hostname() {
  char buf[256] = {};
  if (::gethostname(buf, sizeof(buf) - 1) != 0 || buf[0] == '\0') {
    return "unknown";
  }
  buf[sizeof(buf) - 1] = '\0';
  std::string out;
  for (const char* p = buf; *p; ++p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (std::isalnum(c) != 0 || c == '-' || c == '_') out.push_back(static_cast<char>(c));
    else out.push_back('_');
  }
  return out.empty() ? "unknown" : out;
}

}  // namespace

extern "C" {
synStatus synGraphCompile(synRecipeHandle* pRecipeHandle, const synGraphHandle,
                          const char*, const char*) {
  ++g_compile_count;
  *pRecipeHandle = reinterpret_cast<synRecipeHandle>(uintptr_t{0x1000} + g_compile_count);
  return synSuccess;
}

synStatus synRecipeDestroy(synRecipeHandle) { return synSuccess; }

synStatus synRecipeSerialize(const synRecipeHandle, const char* recipeFileName) {
  g_serialized_paths.emplace_back(recipeFileName);
  std::ofstream out(recipeFileName, std::ios::binary | std::ios::trunc);
  if (!out) return synFail;
  std::string payload(kMagicHeader);
  payload.resize(kMockRecipeSize, 'R');
  out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  return out ? synSuccess : synFail;
}

synStatus synRecipeDeSerialize(synRecipeHandle* pRecipeHandle, const char* recipeFileName) {
  *pRecipeHandle = nullptr;
  std::ifstream in(recipeFileName, std::ios::binary);
  if (!in) return synFail;
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (data.size() != kMockRecipeSize || data.rfind(kMagicHeader, 0) != 0) {
    return synFail;
  }
  *pRecipeHandle = reinterpret_cast<synRecipeHandle>(uintptr_t{0x2000});
  return synSuccess;
}

synStatus synTensorRetrieveLaunchAmount(const synRecipeHandle, uint32_t* count) {
  *count = 0;
  return synSuccess;
}
synStatus synTensorRetrieveLaunchIds(const synRecipeHandle, uint64_t*, uint32_t) {
  return synSuccess;
}
synStatus synTensorRetrieveLaunchInfoByIdExt(const synRecipeHandle, uint32_t,
                                             synRetrievedLaunchTensorInfoExt*) {
  return synSuccess;
}
}  // extern "C"

int main() {
  using gaudirt::runtime::RecipeCache;
  using gaudirt::runtime::compile_cached;

  const auto root = std::filesystem::temp_directory_path() /
                    ("gaudirt_recipe_cache_unit_" + std::to_string(static_cast<long>(::getpid())));
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);

  // Create a mock kernel provider file so GC_KERNEL_PATH hashing works host-only.
  const auto mock_provider = root / "mock_tpc_kernels.so";
  {
    std::ofstream out(mock_provider, std::ios::binary);
    out << "mock-provider-v1";
  }
  setenv("GC_KERNEL_PATH", mock_provider.c_str(), 1);

  try {
    // 1) GAUDIRT_RECIPE_CACHE_MAX_GB env parsing contract.
    unsetenv("GAUDIRT_RECIPE_CACHE_MAX_GB");
    assert(RecipeCache::max_bytes_from_env() == 0);
    setenv("GAUDIRT_RECIPE_CACHE_MAX_GB", "0", 1);
    assert(RecipeCache::max_bytes_from_env() == 0);
    setenv("GAUDIRT_RECIPE_CACHE_MAX_GB", "0.5", 1);
    assert(RecipeCache::max_bytes_from_env() == 536870912ULL);
    for (const char* bad : {"-1", "abc", "10gb", "nan", "inf"}) {
      setenv("GAUDIRT_RECIPE_CACHE_MAX_GB", bad, 1);
      bool rejected = false;
      try {
        (void)RecipeCache::max_bytes_from_env();
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      assert(rejected);
    }
    unsetenv("GAUDIRT_RECIPE_CACHE_MAX_GB");

    // 2) Hostname + pid + seq tagged atomic save.
    const auto cache_root = root / "cache";
    RecipeCache cache(cache_root, 0);
    const std::string host = expected_sanitized_hostname();
    const std::string pid_str = std::to_string(static_cast<long>(::getpid()));

    synRecipeHandle dummy = reinterpret_cast<synRecipeHandle>(uintptr_t{0x42});
    cache.save(dummy, "entry_a");
    cache.save(dummy, "entry_b");
    assert(g_serialized_paths.size() == 2);
    const std::string expected_prefix_a =
        (cache.directory() / "entry_a.recipe").string() + ".tmp." + host + "." + pid_str + ".";
    const std::string expected_prefix_b =
        (cache.directory() / "entry_b.recipe").string() + ".tmp." + host + "." + pid_str + ".";
    assert(g_serialized_paths[0].rfind(expected_prefix_a, 0) == 0);
    assert(g_serialized_paths[1].rfind(expected_prefix_b, 0) == 0);
    const uint64_t seq0 = std::stoull(g_serialized_paths[0].substr(expected_prefix_a.size()));
    const uint64_t seq1 = std::stoull(g_serialized_paths[1].substr(expected_prefix_b.size()));
    assert(seq1 == seq0 + 1);
    assert(std::filesystem::exists(cache.directory() / "entry_a.recipe"));
    assert(!std::filesystem::exists(g_serialized_paths[0]));
    assert(cache.load("entry_a") != nullptr);
    assert(cache.stats().first == 1 && cache.stats().second == 2);

    // 3) Corrupt/truncated .recipe auto-recovery: returns nullptr, unlinks file,
    //    and compile_cached cleanly recompiles and repopulates valid entry.
    const auto corrupt_file = cache.directory() / "corrupt_key.recipe";
    {
      std::ofstream out(corrupt_file, std::ios::binary | std::ios::trunc);
      out << "truncated-corrupt-garbage";
    }
    assert(std::filesystem::exists(corrupt_file));
    assert(cache.load("corrupt_key") == nullptr);
    assert(!std::filesystem::exists(corrupt_file));
    assert(cache.stats().first == 1);

    const uint64_t compiles_before = g_compile_count;
    synRecipeHandle recompiled = compile_cached(nullptr, "corrupt_graph", "corrupt_key", &cache);
    assert(recompiled != nullptr);
    assert(g_compile_count == compiles_before + 1);
    assert(std::filesystem::exists(corrupt_file));
    assert(cache.load("corrupt_key") != nullptr);
    assert(cache.stats().first == 2);

    // 4) LRU eviction by mtime: cap at 300 bytes (~2 mock recipes of 128B each).
    const auto lru_root = root / "lru_cache";
    RecipeCache lru(lru_root, 300);
    assert(lru.max_bytes() == 300);
    lru.save(dummy, "k1");
    lru.save(dummy, "k2");
    const auto p1 = lru.directory() / "k1.recipe";
    const auto p2 = lru.directory() / "k2.recipe";
    const auto p3 = lru.directory() / "k3.recipe";
    const auto now = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(p1, now - std::chrono::seconds(30));
    std::filesystem::last_write_time(p2, now - std::chrono::seconds(20));

    // Accessing k1 refreshes its mtime, making k2 the least-recently-used entry.
    assert(lru.load("k1") != nullptr);
    lru.save(dummy, "k3");
    assert(std::filesystem::exists(p1));
    assert(!std::filesystem::exists(p2));
    assert(std::filesystem::exists(p3));

    std::filesystem::remove_all(root);
    std::cout << "recipe_cache_test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::filesystem::remove_all(root);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
