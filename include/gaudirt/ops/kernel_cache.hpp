// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gaudirt/device.hpp"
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

// Thread-safe, multi-process-safe, hermetic AOT + JIT TPC kernel cache bound to one Device.
//   - load_aot(name): loads a CMake-precompiled ELF from `aot_kernel_dir` once.
//   - compile_or_get(key, src, flags): computes hermetic SHA-256 over
//     (compiler --version + sorted include_dir headers + effective flags + key + src),
//     deduplicates concurrent in-process cold compiles (single-flight), falls back to
//     atomic disk cache (tmp -> rename), and invokes `tpc-clang` via fork/exec only on miss.
// Returned `const TpcKernel&` references remain valid for the lifetime of KernelCache.
class KernelCache {
 public:
  explicit KernelCache(const Device& dev, KernelCacheOptions opts = {});
  ~KernelCache() = default;

  KernelCache(const KernelCache&) = delete;
  KernelCache& operator=(const KernelCache&) = delete;

  // Load a precompiled AOT kernel (e.g. "norm/rms_norm_bf16" -> <aot_dir>/norm/rms_norm_bf16.o).
  const TpcKernel& load_aot(const std::string& rel_name);

  // Compile (or fetch cached) TPC-C source for Gaudi2 and load onto Device.
  const TpcKernel& compile_or_get(
      const std::string& cache_key,
      const std::string& source_code,
      const std::vector<std::string>& extra_flags = {});

  // Compute the exact hermetic SHA-256 digest used for this KernelCache's compiler,
  // include headers, and effective compilation flags.
  std::string compute_hash(
      const std::string& cache_key,
      const std::string& source_code,
      const std::vector<std::string>& extra_flags = {}) const;

  const KernelCacheOptions& options() const { return opts_; }
  const std::string& compiler_id() const { return compiler_id_; }
  const std::string& headers_hash() const { return headers_hash_; }
  size_t memory_cache_size() const;

 private:
  const Device& dev_;
  KernelCacheOptions opts_;
  std::string compiler_id_;
  std::string headers_hash_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_set<std::string> in_flight_;
  std::unordered_map<std::string, std::unique_ptr<TpcKernel>> cache_;
};

}  // namespace gaudirt::ops
