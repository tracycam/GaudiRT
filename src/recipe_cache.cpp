// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/runtime/recipe_cache.hpp"
#include "gaudirt/common/sha256.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gaudirt::runtime {

namespace {

std::string digest_text(const std::string& text) {
  return common::sha256_bytes(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

std::string builder_fingerprint(const char* filename) {
  static std::mutex mutex;
  static std::unordered_map<std::string, std::string> hashes;
  std::lock_guard lock(mutex);
  const auto found = hashes.find(filename);
  if (found != hashes.end()) return found->second;
  const auto digest = common::sha256_file(filename);
  hashes.emplace(filename, digest);
  return digest;
}

std::string environment_fingerprint() {
  // GC_KERNEL_PATH is a process-start contract; compute its ordered content
  // hashes once, before any recipe load or serialization.
  struct Fingerprint {
    std::string providers;
    std::string digest;
  };
  static const Fingerprint fingerprint = [] {
    Dl_info compiler{};
    if (!dladdr(reinterpret_cast<void*>(&synGraphCompile), &compiler) || !compiler.dli_fname)
      throw std::runtime_error("RecipeCache: cannot identify libSynapse");
    const char* kernels = std::getenv("GC_KERNEL_PATH");
    if (!kernels || !*kernels)
      throw std::invalid_argument("RecipeCache: GC_KERNEL_PATH is required");
    std::string input = "gaudirt-environment-v1\n";
    const auto add = [&](const std::filesystem::path& path) {
      input += common::sha256_file(path);
      input += '\n';
    };
    add(compiler.dli_fname);
    const auto mme = std::filesystem::path(compiler.dli_fname).parent_path() / "libSynapseMme.so";
#ifdef GAUDIRT_REAL_SYNAPSE
    add(mme);
#else
    if (std::filesystem::exists(mme)) add(mme);
#endif
    const std::string paths(kernels);
    size_t start = 0;
    size_t count = 0;
    while (true) {
      const auto end = paths.find(':', start);
      const auto path = paths.substr(start, end - start);
      if (path.empty()) throw std::invalid_argument("RecipeCache: empty provider path");
      if (++count > 15) throw std::invalid_argument("RecipeCache: too many TPC providers");
      add(path);
      if (end == std::string::npos) break;
      start = end + 1;
    }
    return Fingerprint{paths, digest_text(input)};
  }();
  const char* current = std::getenv("GC_KERNEL_PATH");
  if (!current || fingerprint.providers != current)
    throw std::runtime_error("RecipeCache: GC_KERNEL_PATH changed after initialization");
  return fingerprint.digest;
}

std::string sanitized_hostname() {
  char buf[256] = {};
  if (::gethostname(buf, sizeof(buf) - 1) != 0 || buf[0] == '\0') {
    return "unknown";
  }
  buf[sizeof(buf) - 1] = '\0';
  std::string out;
  out.reserve(std::strlen(buf));
  for (const char* p = buf; *p; ++p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (std::isalnum(c) != 0 || c == '-' || c == '_') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? "unknown" : out;
}

}  // namespace

uint64_t RecipeCache::max_bytes_from_env() {
  const char* raw = std::getenv("GAUDIRT_RECIPE_CACHE_MAX_GB");
  if (!raw) return 0;
  while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
  if (*raw == '\0') return 0;
  errno = 0;
  char* end = nullptr;
  const double gb = std::strtod(raw, &end);
  while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
  if (errno == ERANGE || end == raw || (end && *end != '\0') || !std::isfinite(gb) || gb < 0.0) {
    throw std::invalid_argument(
        std::string("RecipeCache: invalid GAUDIRT_RECIPE_CACHE_MAX_GB='") + raw + "'");
  }
  if (gb == 0.0) return 0;
  constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
  const double bytes = gb * kBytesPerGiB;
  if (bytes >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  return std::max<uint64_t>(1, static_cast<uint64_t>(bytes));
}

RecipeCache::RecipeCache(std::filesystem::path root, uint64_t max_bytes)
    : max_bytes_(max_bytes) {
  if (root.empty()) return;
  Dl_info builder{};
  if (!dladdr(__builtin_return_address(0), &builder) || !builder.dli_fname)
    throw std::runtime_error("RecipeCache: cannot identify graph builder binary");
  const std::string input = "gaudirt-recipe-cache-v2\n" + environment_fingerprint() +
                            "\n" + builder_fingerprint(builder.dli_fname) + "\n";
  directory_ = std::move(root) / digest_text(input);
}

std::filesystem::path RecipeCache::file_for(const std::string& key) const {
  if (key.empty() ||
      !std::all_of(key.begin(), key.end(), [](unsigned char c) {
        return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.';
      })) {
    throw std::invalid_argument("RecipeCache: invalid key");
  }
  return directory_ / (key + ".recipe");
}

void RecipeCache::evict_lru_if_needed(const std::filesystem::path& protected_path) const {
  if (max_bytes_ == 0 || !enabled()) return;
  struct Entry {
    std::filesystem::path path;
    uint64_t size = 0;
    std::filesystem::file_time_type mtime{};
  };
  std::error_code dir_ec;
  std::vector<Entry> entries;
  uint64_t total_bytes = 0;
  for (const auto& item : std::filesystem::directory_iterator(directory_, dir_ec)) {
    if (dir_ec) break;
    std::error_code ec;
    if (!item.is_regular_file(ec) || ec) continue;
    const auto p = item.path();
    if (p.extension() != ".recipe") continue;
    const auto sz = item.file_size(ec);
    if (ec) continue;
    const auto mt = item.last_write_time(ec);
    if (ec) continue;
    total_bytes += sz;
    entries.push_back(Entry{p, sz, mt});
  }
  if (total_bytes <= max_bytes_) return;
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
    if (a.mtime != b.mtime) return a.mtime < b.mtime;
    return a.path < b.path;
  });
  for (const auto& entry : entries) {
    if (total_bytes <= max_bytes_) break;
    if (entry.path == protected_path) continue;
    std::error_code rm_ec;
    std::filesystem::remove(entry.path, rm_ec);
    if (!rm_ec || rm_ec == std::errc::no_such_file_or_directory) {
      total_bytes = total_bytes > entry.size ? total_bytes - entry.size : 0;
    }
  }
}

synRecipeHandle RecipeCache::load(const std::string& key) {
  if (!enabled()) return nullptr;
  const auto path = file_for(key);
  std::error_code exists_ec;
  if (!std::filesystem::exists(path, exists_ec) || exists_ec) return nullptr;
  synRecipeHandle recipe = nullptr;
  const synStatus status = synRecipeDeSerialize(&recipe, path.c_str());
  if (status != synSuccess || recipe == nullptr) {
    if (recipe != nullptr) {
      synRecipeDestroy(recipe);
    }
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    std::fprintf(stderr,
                 "[GaudiRT] RecipeCache: removed corrupt entry %s (status=%d); recompiling\n",
                 path.filename().c_str(), static_cast<int>(status));
    return nullptr;
  }
  // Best-effort mtime touch for LRU tracking; ignored on read-only cache mounts.
  std::error_code touch_ec;
  std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), touch_ec);
  ++loaded_;
  return recipe;
}

void RecipeCache::save(synRecipeHandle recipe, const std::string& key) {
  if (!enabled()) return;
  if (recipe == nullptr) {
    throw std::invalid_argument("RecipeCache: cannot serialize a null recipe");
  }
  std::filesystem::create_directories(directory_);
  const auto path = file_for(key);
  static const std::string host = sanitized_hostname();
  static std::atomic<uint64_t> temp_seq{0};
  auto temporary = path;
  temporary += ".tmp." + host + "." + std::to_string(static_cast<long>(::getpid())) + "." +
               std::to_string(temp_seq.fetch_add(1, std::memory_order_relaxed));
  std::error_code ec;
  std::filesystem::remove(temporary, ec);
  if (synRecipeSerialize(recipe, temporary.c_str()) != synSuccess) {
    std::filesystem::remove(temporary, ec);
    throw std::runtime_error("RecipeCache: serialization failed for " +
                             path.filename().string());
  }
  std::filesystem::rename(temporary, path);
  ++saved_;
  evict_lru_if_needed(path);
}

synRecipeHandle compile_cached(synGraphHandle graph, const std::string& name,
                               const std::string& key, RecipeCache* cache) {
  synRecipeHandle recipe = cache != nullptr ? cache->load(key) : nullptr;
  if (recipe != nullptr) return recipe;
  const synStatus status = synGraphCompile(&recipe, graph, name.c_str(), nullptr);
  if (status != synSuccess || recipe == nullptr) {
    throw std::runtime_error("RecipeCache: graph compilation failed for " + name +
                             " status=" + std::to_string(static_cast<int>(status)));
  }
  if (cache != nullptr) cache->save(recipe, key);
  return recipe;
}

void initialize_launch_tensor_ids(synRecipeHandle recipe,
                                  synLaunchTensorInfo* launch_infos,
                                  size_t count) {
  if (recipe == nullptr || (count != 0 && launch_infos == nullptr)) {
    throw std::invalid_argument("initialize_launch_tensor_ids: invalid arguments");
  }
  uint32_t recipe_count = 0;
  if (synTensorRetrieveLaunchAmount(recipe, &recipe_count) != synSuccess ||
      recipe_count != count) {
    throw std::runtime_error("initialize_launch_tensor_ids: tensor count mismatch (recipe=" +
                             std::to_string(recipe_count) + " expected=" + std::to_string(count) + ")");
  }
  if (count == 0) return;
  std::vector<uint64_t> ids(count, 0);
  if (synTensorRetrieveLaunchIds(recipe, ids.data(), recipe_count) != synSuccess) {
    throw std::runtime_error("initialize_launch_tensor_ids: id query failed");
  }
  std::vector<synRetrievedLaunchTensorInfoExt> retrieved(count);
  for (size_t i = 0; i < count; ++i) {
    std::memset(&retrieved[i], 0, sizeof(retrieved[i]));
    retrieved[i].tensorId = ids[i];
  }
  if (synTensorRetrieveLaunchInfoByIdExt(recipe, recipe_count, retrieved.data()) !=
      synSuccess) {
    throw std::runtime_error("initialize_launch_tensor_ids: metadata query failed");
  }
  std::unordered_map<std::string, uint64_t> name_to_id;
  for (const auto& info : retrieved) {
    if (!name_to_id.emplace(info.tensorName, info.tensorId).second) {
      throw std::runtime_error("initialize_launch_tensor_ids: duplicate tensor name");
    }
  }
  for (size_t i = 0; i < count; ++i) {
    if (launch_infos[i].tensorName == nullptr) {
      throw std::invalid_argument("initialize_launch_tensor_ids: null tensor name");
    }
    const auto it = name_to_id.find(launch_infos[i].tensorName);
    if (it == name_to_id.end()) {
      throw std::runtime_error("initialize_launch_tensor_ids: unknown tensor " +
                               std::string(launch_infos[i].tensorName));
    }
    launch_infos[i].tensorId = it->second;
  }
}

}  // namespace gaudirt::runtime
