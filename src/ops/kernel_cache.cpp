// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/kernel_cache.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaudirt::ops {

namespace fs = std::filesystem;

namespace {

std::atomic<uint64_t> g_tmp_seq{0};

std::string env_or(const char* var, const char* fallback) {
  if (const char* v = std::getenv(var); v && v[0] != '\0') {
    return std::string(v);
  }
  return fallback ? std::string(fallback) : std::string();
}

std::string default_jit_cache_dir() {
  if (const char* v = std::getenv("GAUDIRT_CACHE_DIR"); v && v[0] != '\0') {
    return std::string(v);
  }
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
    return (fs::path(xdg) / "gaudirt" / "kernels").string();
  }
  if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
    return (fs::path(home) / ".cache" / "gaudirt" / "kernels").string();
  }
  return "/tmp/gaudirt_kernels";
}

KernelCacheOptions resolve_options(KernelCacheOptions opts) {
#ifdef GAUDIRT_DEFAULT_AOT_KERNEL_DIR
  const char* kBuildAot = GAUDIRT_DEFAULT_AOT_KERNEL_DIR;
#else
  const char* kBuildAot = "";
#endif
#ifdef GAUDIRT_DEFAULT_KERNEL_INCLUDE_DIR
  const char* kBuildInc = GAUDIRT_DEFAULT_KERNEL_INCLUDE_DIR;
#else
  const char* kBuildInc = "";
#endif
  if (opts.aot_kernel_dir.empty()) {
    opts.aot_kernel_dir = env_or("GAUDIRT_AOT_KERNEL_DIR", kBuildAot);
  }
  if (opts.jit_cache_dir.empty()) {
    opts.jit_cache_dir = default_jit_cache_dir();
  }
  if (opts.include_dir.empty()) {
    opts.include_dir = env_or("GAUDIRT_KERNEL_INCLUDE_DIR", kBuildInc);
  }
  if (opts.tpc_clang_bin.empty()) {
    opts.tpc_clang_bin = env_or("GAUDIRT_TPC_CLANG", "/opt/habanalabs/bin/tpc-clang");
  }
  return opts;
}

std::vector<uint8_t> read_binary_file(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return {};
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) return {};
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    return {};
  }
  return buf;
}

void run_tpc_clang_checked(const std::string& bin,
                           const std::vector<std::string>& args) {
  int pipefd[2]{-1, -1};
  if (pipe(pipefd) != 0) {
    throw std::runtime_error("KernelCache: pipe() failed before spawning tpc-clang");
  }

  std::vector<char*> argv;
  argv.reserve(args.size() + 2);
  argv.push_back(const_cast<char*>(bin.c_str()));
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    throw std::runtime_error("KernelCache: fork() failed before spawning tpc-clang");
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    execvp(bin.c_str(), argv.data());
    _exit(127);
  }

  close(pipefd[1]);
  std::string diag;
  char buf[512];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    diag.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) break;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::ostringstream oss;
    oss << "KernelCache: tpc-clang (" << bin << ") failed (exit="
        << (WIFEXITED(status) ? WEXITSTATUS(status) : -1) << ")";
    if (!diag.empty()) oss << ":\n" << diag;
    throw std::runtime_error(oss.str());
  }
}

}  // namespace

KernelCache::KernelCache(const Device& dev, KernelCacheOptions opts)
    : dev_(dev), opts_(resolve_options(std::move(opts))) {}

std::string KernelCache::compute_hash(
    const std::string& cache_key,
    const std::string& source_code,
    const std::vector<std::string>& extra_flags) {
  std::string payload;
  payload.reserve(cache_key.size() + source_code.size() + 128);
  payload += "gaudirt_tpc_v1\n";
  payload += cache_key;
  payload += "\nflags:";
  for (const auto& f : extra_flags) {
    payload += ' ';
    payload += f;
  }
  payload += "\n---\n";
  payload += source_code;
  return sha256_hex(payload);
}

const TpcKernel& KernelCache::load_aot(const std::string& rel_name) {
  const std::string mem_key = "aot:" + rel_name;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = cache_.find(mem_key); it != cache_.end()) {
      return *it->second;
    }
  }

  fs::path elf_path = fs::path(opts_.aot_kernel_dir) / (rel_name + ".o");
  if (!fs::exists(elf_path)) {
    // Also allow passing flat filename or explicit .o path.
    fs::path alt = fs::path(opts_.aot_kernel_dir) / rel_name;
    if (fs::exists(alt)) {
      elf_path = alt;
    } else if (fs::exists(rel_name)) {
      elf_path = rel_name;
    } else {
      throw std::runtime_error(
          "KernelCache::load_aot: precompiled ELF not found: " + elf_path.string());
    }
  }

  auto loaded = std::make_unique<TpcKernel>(TpcKernel::load(dev_, elf_path.string()));
  std::lock_guard<std::mutex> lk(mu_);
  auto [it, inserted] = cache_.emplace(mem_key, std::move(loaded));
  return *it->second;
}

const TpcKernel& KernelCache::compile_or_get(
    const std::string& cache_key,
    const std::string& source_code,
    const std::vector<std::string>& extra_flags) {
  const std::string hash = compute_hash(cache_key, source_code, extra_flags);
  const std::string mem_key = "jit:" + hash;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = cache_.find(mem_key); it != cache_.end()) {
      return *it->second;
    }
  }

  const fs::path cache_dir(opts_.jit_cache_dir);
  fs::create_directories(cache_dir);
  const fs::path final_obj = cache_dir / (hash + ".o");

  std::vector<uint8_t> elf_bytes = read_binary_file(final_obj);
  if (elf_bytes.empty()) {
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tag =
        hash.substr(0, 16) + "." + std::to_string(getpid()) + "." + std::to_string(seq);
    const fs::path tmp_src = cache_dir / ("tmp_" + tag + ".c");
    const fs::path tmp_obj = cache_dir / ("tmp_" + tag + ".o");

    struct ScopedCleanup {
      fs::path src;
      fs::path obj;
      ~ScopedCleanup() {
        std::error_code ec;
        if (!src.empty()) fs::remove(src, ec);
        if (!obj.empty()) fs::remove(obj, ec);
      }
    } cleanup{tmp_src, tmp_obj};

    {
      std::ofstream ofs(tmp_src, std::ios::binary | std::ios::trunc);
      if (!ofs) {
        throw std::runtime_error("KernelCache: failed to write temp TPC-C source: " +
                                 tmp_src.string());
      }
      ofs.write(source_code.data(), static_cast<std::streamsize>(source_code.size()));
    }

    std::vector<std::string> args = {
        "-O2",
        "-ffp-contract=off",
        "-mcpu=gaudi2",
    };
    if (!opts_.include_dir.empty()) {
      args.push_back("-I" + opts_.include_dir);
    }
    for (const auto& f : extra_flags) args.push_back(f);
    args.push_back("-c");
    args.push_back(tmp_src.string());
    args.push_back("-o");
    args.push_back(tmp_obj.string());

    run_tpc_clang_checked(opts_.tpc_clang_bin, args);

    // Atomic publish so concurrent ranks on multi-card systems never read partial ELFs.
    std::error_code ec;
    fs::rename(tmp_obj, final_obj, ec);
    if (!ec) {
      cleanup.obj.clear();
    }
    elf_bytes = read_binary_file(ec ? tmp_obj : final_obj);
    if (elf_bytes.empty()) {
      throw std::runtime_error("KernelCache: compiled ELF is empty: " + final_obj.string());
    }
  }

  auto loaded = std::make_unique<TpcKernel>(
      TpcKernel::load_bytes(dev_, elf_bytes.data(), elf_bytes.size()));
  std::lock_guard<std::mutex> lk(mu_);
  auto [it, inserted] = cache_.emplace(mem_key, std::move(loaded));
  return *it->second;
}

size_t KernelCache::memory_cache_size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return cache_.size();
}

}  // namespace gaudirt::ops
