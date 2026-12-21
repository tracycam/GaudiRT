// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/ops/codegen.hpp"
#include "gaudirt/tpc_elf.hpp"

namespace gaudirt::ops {

// Self-contained FIPS 180-4 SHA-256 hex digest (pure host C++20, zero OpenSSL).
std::string sha256_hex(const uint8_t* data, size_t size);
std::string sha256_hex(std::string_view text);

// Pure-host recursive sorted digest of all header files (.h/.hpp/.inc) in `include_dir`.
// Returns empty-tree digest if `include_dir` is empty or does not exist.
std::string hash_include_directory(const std::string& include_dir);

// Pure-host hermetic compilation key hashing:
//   compiler_id + headers_hash + effective_flags + cache_key + source_code.
std::string compute_hermetic_kernel_hash(
    const std::string& cache_key,
    const std::string& source_code,
    const std::string& compiler_id,
    const std::string& headers_hash,
    const std::vector<std::string>& effective_flags);

// Configuration for L2 AOT + JIT TPC kernel caching.
// Empty fields resolve automatically from environment variables or build defaults:
//   - aot_kernel_dir : $GAUDIRT_AOT_KERNEL_DIR or compile-time AOT directory
//   - jit_cache_dir  : $GAUDIRT_CACHE_DIR or $XDG_CACHE_HOME/gaudirt/kernels
//                      or $HOME/.cache/gaudirt/kernels or /tmp/gaudirt_kernels
//   - include_dir    : $GAUDIRT_KERNEL_INCLUDE_DIR or compile-time kernels/common dir
//   - tpc_clang_bin  : $GAUDIRT_TPC_CLANG or /opt/habanalabs/bin/tpc-clang
struct KernelCacheOptions {
  std::string aot_kernel_dir;
  std::string jit_cache_dir;
  std::string include_dir;
  std::string tpc_clang_bin;
};

// Thread-safe, multi-process-safe, content-addressed AOT + JIT TPC kernel cache bound to one Device.
//   - load_aot(name): loads a CMake-precompiled ELF from `aot_kernel_dir` once.
//   - compile_or_get(key, src, flags):
//       * Hot path (same instance, already prepared): zero-I/O in-memory lookup returning
//         the immutable loaded TpcKernel.
//       * Cold path: Stage 1 preprocesses via `tpc-clang -E -P -x c -` (expanding all
//         headers, include_dir, extra -I/-D flags, and implicit tpc-defs.h) into an
//         immutable preprocessed byte stream `pp_src`, hashes `(compiler_id, eff_flags,
//         pp_src)` as the content-addressed artifact key, checks disk cache, and on miss
//         compiles THAT EXACT `pp_src` via Stage 2 `tpc-clang -no-tpc-defs -x cpp-output -c -`
//         and publishes atomically (`tmp -> rename`). Eliminates header TOCTOU completely.
// Returned `const TpcKernel&` references remain valid for the lifetime of KernelCache.
class KernelCache {
 public:
  explicit KernelCache(const Device& dev, KernelCacheOptions opts = {});
  ~KernelCache() = default;

  KernelCache(const KernelCache&) = delete;
  KernelCache& operator=(const KernelCache&) = delete;

  // Load a precompiled AOT kernel (e.g. "common/embedding_bf16" -> <aot_dir>/common/embedding_bf16.o).
  const TpcKernel& load_aot(const std::string& rel_name);

  // Compile (or fetch cached) TPC-C source for Gaudi2 and load onto Device.
  const TpcKernel& compile_or_get(
      const std::string& cache_key,
      const std::string& source_code,
      const std::vector<std::string>& extra_flags = {});

  // Compile (or fetch cached) a CodegenKernelSpec using the in-memory direct
  // VLIW machine-code backend (zero tpc-clang subprocess, zero disk I/O).
  // Set env `GAUDIRT_CODEGEN_BACKEND=tpc-clang` to route through `compile_or_get()`.
  const TpcKernel& compile_or_get_codegen(const CodegenKernelSpec& spec);

  // Compile (or fetch cached) a pure in-memory Gaudi2 VLIW machine-code kernel
  // (zero tpc-clang subprocess, zero disk I/O, thread-safe single-flight).
  const TpcKernel& compile_or_get_vliw(
      const std::string& cache_key,
      const std::function<std::vector<uint8_t>()>& emit_text_fn,
      bool small_vlm = false);

  // Compute the exact content-addressed SHA-256 artifact key used for disk caching
  // by running Stage 1 preprocessing with this KernelCache's compiler & include_dir.
  std::string compute_hash(
      const std::string& cache_key,
      const std::string& source_code,
      const std::vector<std::string>& extra_flags = {}) const;

  const KernelCacheOptions& options() const { return opts_; }
  const std::string& compiler_id() const;
  size_t memory_cache_size() const;

 private:
  const Device& dev_;
  KernelCacheOptions opts_;
  mutable std::once_flag compiler_id_once_;
  mutable std::string compiler_id_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_set<std::string> in_flight_mem_;
  std::unordered_set<std::string> in_flight_artifact_;
  std::unordered_map<std::string, std::shared_ptr<TpcKernel>> mem_cache_;
  std::unordered_map<std::string, std::shared_ptr<TpcKernel>> artifact_cache_;
};

}  // namespace gaudirt::ops
