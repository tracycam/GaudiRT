// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/tpc_elf.hpp"

namespace gaudirt::ops {

// Self-contained FIPS 180-4 SHA-256 hex digest (pure host C++20, zero OpenSSL).
std::string sha256_hex(const uint8_t* data, size_t size);
std::string sha256_hex(std::string_view text);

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

// Thread-safe, multi-process-safe AOT + JIT TPC kernel cache bound to one Device.
//   - load_aot(name): loads a CMake-precompiled ELF from `aot_kernel_dir` once.
//   - compile_or_get(key, src, flags): computes SHA-256(key + flags + src), hits
//     in-memory map (~50 ns), falls back to atomic disk cache, and invokes
//     `tpc-clang` via fork/exec (no shell) only on cold miss.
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

  // Compute the exact SHA-256 content hash used as the disk/memory cache key.
  static std::string compute_hash(
      const std::string& cache_key,
      const std::string& source_code,
      const std::vector<std::string>& extra_flags = {});

  const KernelCacheOptions& options() const { return opts_; }
  size_t memory_cache_size() const;

 private:
  const Device& dev_;
  KernelCacheOptions opts_;
  mutable std::mutex mu_;
  std::unordered_map<std::string, std::unique_ptr<TpcKernel>> cache_;
};

}  // namespace gaudirt::ops
