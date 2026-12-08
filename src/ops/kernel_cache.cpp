// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/kernel_cache.hpp"

#include <sys/stat.h>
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
  if (!ifs) return {};
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) return {};
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
  return buf;
}

struct ProcResult {
  int exit_code = -1;
  std::string output;
};

ProcResult run_process_capture(const std::string& bin,
                               const std::vector<std::string>& args) {
  int pipefd[2]{-1, -1};
  if (pipe(pipefd) != 0) {
    throw std::runtime_error("KernelCache: pipe() failed before spawning " + bin);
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
    throw std::runtime_error("KernelCache: fork() failed before spawning " + bin);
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
  ProcResult res{};
  char buf[512];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    res.output.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) break;
  }
  res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return res;
}

void run_tpc_clang_checked(const std::string& bin,
                           const std::vector<std::string>& args) {
  const ProcResult res = run_process_capture(bin, args);
  if (res.exit_code != 0) {
    std::ostringstream oss;
    oss << "KernelCache: tpc-clang (" << bin << ") failed (exit=" << res.exit_code << ")";
    if (!res.output.empty()) oss << ":\n" << res.output;
    throw std::runtime_error(oss.str());
  }
}

std::string probe_compiler_identity(const std::string& bin) {
  std::ostringstream id;
  id << "bin=" << bin;
  struct stat st{};
  if (::stat(bin.c_str(), &st) == 0) {
    id << "|sz=" << static_cast<long long>(st.st_size)
       << "|mt=" << static_cast<long long>(st.st_mtime);
  }
  try {
    const ProcResult ver = run_process_capture(bin, {"--version"});
    if (ver.exit_code == 0 && !ver.output.empty()) {
      id << "|ver=" << ver.output;
    }
  } catch (...) {
    // Allow KernelCache construction even when tpc-clang is unavailable (AOT-only runs).
  }
  return sha256_hex(id.str());
}

// Single source of truth for effective compilation flags (hashed AND passed to tpc-clang).
std::vector<std::string> build_effective_flags(const std::vector<std::string>& extra_flags) {
  std::vector<std::string> flags = {
      "-O2",
      "-ffp-contract=off",
      "-mcpu=gaudi2",
  };
  flags.insert(flags.end(), extra_flags.begin(), extra_flags.end());
  return flags;
}

}  // namespace

KernelCache::KernelCache(const Device& dev, KernelCacheOptions opts)
    : dev_(dev),
      opts_(resolve_options(std::move(opts))),
      compiler_id_(probe_compiler_identity(opts_.tpc_clang_bin)),
      headers_hash_(hash_include_directory(opts_.include_dir)) {}

std::string KernelCache::compute_hash(
    const std::string& cache_key,
    const std::string& source_code,
    const std::vector<std::string>& extra_flags) const {
  return compute_hermetic_kernel_hash(
      cache_key, source_code, compiler_id_, headers_hash_,
      build_effective_flags(extra_flags));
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
  const std::vector<std::string> eff_flags = build_effective_flags(extra_flags);
  const std::string hash = compute_hermetic_kernel_hash(
      cache_key, source_code, compiler_id_, headers_hash_, eff_flags);
  const std::string mem_key = "jit:" + hash;

  // In-process single-flight: wait if another thread is compiling the exact same key.
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      if (auto it = cache_.find(mem_key); it != cache_.end()) {
        return *it->second;
      }
      if (in_flight_.find(mem_key) == in_flight_.end()) {
        in_flight_.insert(mem_key);
        break;
      }
      cv_.wait(lk);
    }
  }

  struct FlightGuard {
    std::mutex& mu;
    std::condition_variable& cv;
    std::unordered_set<std::string>& set;
    const std::string& key;
    ~FlightGuard() {
      {
        std::lock_guard<std::mutex> lk(mu);
        set.erase(key);
      }
      cv.notify_all();
    }
  } flight_guard{mu_, cv_, in_flight_, mem_key};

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

    std::vector<std::string> args = eff_flags;
    if (!opts_.include_dir.empty()) {
      args.push_back("-I" + opts_.include_dir);
    }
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
