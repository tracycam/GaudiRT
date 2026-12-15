// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/ops/kernel_cache.hpp"

#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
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
#include <string_view>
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

struct ProcIoResult {
  int exit_code = -1;
  std::string stdout_str;
  std::string stderr_str;
};

void set_nonblocking(int fd) {
  const int fl = fcntl(fd, F_GETFL, 0);
  if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

// Library-safe pipe write: blocks SIGPIPE on the calling thread only (never mutates
// process-wide signal handlers) and consumes any synchronous SIGPIPE queued by EPIPE.
ssize_t write_nosigpipe(int fd, const void* data, size_t len) {
  sigset_t pipe_mask{};
  sigemptyset(&pipe_mask);
  sigaddset(&pipe_mask, SIGPIPE);

  sigset_t old_mask{};
  const bool masked = (pthread_sigmask(SIG_BLOCK, &pipe_mask, &old_mask) == 0);

  bool had_pending = false;
  if (masked) {
    sigset_t pending_before{};
    if (sigpending(&pending_before) == 0 && sigismember(&pending_before, SIGPIPE) > 0) {
      had_pending = true;
    }
  }

  const ssize_t n = write(fd, data, len);
  const int saved_errno = errno;

  if (masked) {
    if (n < 0 && saved_errno == EPIPE && !had_pending) {
      struct timespec zero_ts{0, 0};
      while (sigtimedwait(&pipe_mask, nullptr, &zero_ts) < 0 && errno == EINTR) {}
    }
    pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
  }

  errno = saved_errno;
  return n;
}

// Deadlock-free fork/exec with atomic O_CLOEXEC pipes, thread-local SIGPIPE/EPIPE
// protection, simultaneous non-blocking stdin feed, and separated stdout/stderr capture.
ProcIoResult run_process_io(const std::string& bin,
                            const std::vector<std::string>& args,
                            std::string_view stdin_bytes = {}) {
  int in_pipe[2]{-1, -1};
  int out_pipe[2]{-1, -1};
  int err_pipe[2]{-1, -1};
  auto close_all = [&]() {
    for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) {
      if (fd >= 0) close(fd);
    }
  };
  // Atomic O_CLOEXEC prevents concurrent threads from inheriting each other's pipe
  // write ends across fork/exec (which would otherwise cause circular EOF deadlocks).
  if (pipe2(in_pipe, O_CLOEXEC) != 0 ||
      pipe2(out_pipe, O_CLOEXEC) != 0 ||
      pipe2(err_pipe, O_CLOEXEC) != 0) {
    close_all();
    throw std::runtime_error("KernelCache: pipe2(O_CLOEXEC) failed before spawning " + bin);
  }

  std::vector<char*> argv;
  argv.reserve(args.size() + 2);
  argv.push_back(const_cast<char*>(bin.c_str()));
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  const pid_t pid = fork();
  if (pid < 0) {
    close_all();
    throw std::runtime_error("KernelCache: fork() failed before spawning " + bin);
  }
  if (pid == 0) {
    // Relocate target child ends strictly above STDERR_FILENO so dup2(old, target)
    // never collides with 0/1/2 and always clears FD_CLOEXEC on 0/1/2. All other pipe
    // descriptors (including from concurrent threads) carry O_CLOEXEC and close on exec.
    auto move_above_stdio = [](int& fd) {
      while (fd >= 0 && fd <= STDERR_FILENO) {
        const int duped = fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (duped < 0) _exit(126);
        fd = duped;
      }
    };
    int child_in = in_pipe[0];
    int child_out = out_pipe[1];
    int child_err = err_pipe[1];
    move_above_stdio(child_in);
    move_above_stdio(child_out);
    move_above_stdio(child_err);
    if (dup2(child_in, STDIN_FILENO) < 0 ||
        dup2(child_out, STDOUT_FILENO) < 0 ||
        dup2(child_err, STDERR_FILENO) < 0) {
      _exit(126);
    }
    execvp(bin.c_str(), argv.data());
    static constexpr char kExecErr[] = "KernelCache: execvp failed to launch compiler\n";
    const ssize_t ignored = write(STDERR_FILENO, kExecErr, sizeof(kExecErr) - 1);
    (void)ignored;
    _exit(127);
  }

  close(in_pipe[0]);
  close(out_pipe[1]);
  close(err_pipe[1]);

  int in_fd = in_pipe[1];
  int out_fd = out_pipe[0];
  int err_fd = err_pipe[0];
  set_nonblocking(in_fd);
  set_nonblocking(out_fd);
  set_nonblocking(err_fd);

  size_t in_off = 0;
  if (stdin_bytes.empty()) {
    close(in_fd);
    in_fd = -1;
  }

  ProcIoResult res{};
  char buf[4096];
  while (in_fd >= 0 || out_fd >= 0 || err_fd >= 0) {
    struct pollfd pfds[3]{};
    nfds_t nfds = 0;
    int idx_in = -1, idx_out = -1, idx_err = -1;
    if (in_fd >= 0) {
      idx_in = static_cast<int>(nfds);
      pfds[nfds++] = {in_fd, POLLOUT, 0};
    }
    if (out_fd >= 0) {
      idx_out = static_cast<int>(nfds);
      pfds[nfds++] = {out_fd, POLLIN, 0};
    }
    if (err_fd >= 0) {
      idx_err = static_cast<int>(nfds);
      pfds[nfds++] = {err_fd, POLLIN, 0};
    }

    const int rc = poll(pfds, nfds, -1);
    if (rc < 0) {
      if (errno == EINTR) continue;
      break;
    }

    if (idx_in >= 0) {
      const short rev = pfds[idx_in].revents;
      if (rev & (POLLERR | POLLHUP | POLLNVAL)) {
        // Child closed stdin / exited early: close write end without triggering SIGPIPE.
        close(in_fd);
        in_fd = -1;
      } else if (rev & POLLOUT) {
        const ssize_t n = write_nosigpipe(
            in_fd, stdin_bytes.data() + in_off, stdin_bytes.size() - in_off);
        if (n > 0) {
          in_off += static_cast<size_t>(n);
          if (in_off >= stdin_bytes.size()) {
            close(in_fd);
            in_fd = -1;
          }
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
          // retry on next poll
        } else {
          // EPIPE or fatal write error: stop feeding stdin, continue draining stdout/stderr.
          close(in_fd);
          in_fd = -1;
        }
      }
    }

    auto drain_read = [&](int& fd, std::string& dst, int idx) {
      if (idx < 0 || !(pfds[idx].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) return;
      while (true) {
        const ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) {
          dst.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
          close(fd);
          fd = -1;
          break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        } else if (errno == EINTR) {
          continue;
        } else {
          close(fd);
          fd = -1;
          break;
        }
      }
    };
    drain_read(out_fd, res.stdout_str, idx_out);
    drain_read(err_fd, res.stderr_str, idx_err);
  }

  if (in_fd >= 0) close(in_fd);
  if (out_fd >= 0) close(out_fd);
  if (err_fd >= 0) close(err_fd);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) break;
  }
  if (WIFEXITED(status)) {
    res.exit_code = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    res.exit_code = 128 + WTERMSIG(status);
  }
  return res;
}

std::string probe_compiler_identity(const std::string& tpc_clang_bin) {
  std::ostringstream oss;
  oss << "bin=" << tpc_clang_bin << '\n';
  struct stat st{};
  if (stat(tpc_clang_bin.c_str(), &st) == 0) {
    oss << "size=" << static_cast<uint64_t>(st.st_size)
        << ",mtime=" << static_cast<int64_t>(st.st_mtime) << '\n';
  }
  const ProcIoResult pr = run_process_io(tpc_clang_bin, {"--version"});
  if (pr.exit_code == 0 && !pr.stdout_str.empty()) {
    oss << pr.stdout_str;
  } else {
    oss << "version_unavailable(rc=" << pr.exit_code << ")";
  }
  return oss.str();
}

// Single source of truth for effective compilation flags.
std::vector<std::string> build_effective_flags(const std::vector<std::string>& extra_flags) {
  std::vector<std::string> flags = {
      "-O2",
      "-fno-builtin",
      "-ffp-contract=off",
      "-mcpu=gaudi2",
  };
  flags.insert(flags.end(), extra_flags.begin(), extra_flags.end());
  return flags;
}

struct PreparedUnit {
  std::string artifact_hash;
  std::string preprocessed_source;
  std::vector<std::string> eff_flags;
};

// Stage 1: preprocess into a self-contained immutable C stream (`tpc-clang -E -P -x c -`),
// expanding include_dir, any extra -I/-D/-include flags, and implicit tpc-defs.h.
// Content-addressing the expanded stream makes TOCTOU header drift impossible.
PreparedUnit prepare_unit(const std::string& tpc_clang_bin,
                          const std::string& compiler_id,
                          const std::string& include_dir,
                          const std::string& source_code,
                          const std::vector<std::string>& extra_flags) {
  PreparedUnit unit{};
  unit.eff_flags = build_effective_flags(extra_flags);

  std::vector<std::string> pp_args = unit.eff_flags;
  if (!include_dir.empty()) {
    pp_args.push_back("-I" + include_dir);
  }
  pp_args.push_back("-E");
  pp_args.push_back("-P");
  pp_args.push_back("-x");
  pp_args.push_back("c");
  pp_args.push_back("-");

  const ProcIoResult pp = run_process_io(tpc_clang_bin, pp_args, source_code);
  if (pp.exit_code != 0) {
    throw std::runtime_error(
        "KernelCache: tpc-clang preprocess (-E -P) failed (exit=" +
        std::to_string(pp.exit_code) + "):\n" + pp.stderr_str + pp.stdout_str);
  }

  unit.preprocessed_source = std::move(pp.stdout_str);
  // Key depends ONLY on compiler identity, effective flags, and the exact immutable
  // preprocessed byte stream consumed by Stage 2 (pure content-addressed cache).
  unit.artifact_hash = compute_hermetic_kernel_hash(
      "pp_v1", unit.preprocessed_source, compiler_id, "", unit.eff_flags);
  return unit;
}

// Stage 2: compile the EXACT immutable preprocessed stream with `-no-tpc-defs -x cpp-output`
// (zero disk header reads, bit-exact .text & .tpc_metadata vs direct compilation).
void compile_prepared_unit(const std::string& tpc_clang_bin,
                           const PreparedUnit& unit,
                           const fs::path& out_obj) {
  std::vector<std::string> args = unit.eff_flags;
  args.push_back("-no-tpc-defs");
  args.push_back("-Qunused-arguments");
  args.push_back("-x");
  args.push_back("cpp-output");
  args.push_back("-c");
  args.push_back("-");
  args.push_back("-o");
  args.push_back(out_obj.string());

  const ProcIoResult res = run_process_io(tpc_clang_bin, args, unit.preprocessed_source);
  if (res.exit_code != 0) {
    throw std::runtime_error(
        "KernelCache: tpc-clang compile (-x cpp-output) failed (exit=" +
        std::to_string(res.exit_code) + "):\n" + res.stderr_str + res.stdout_str);
  }
}

struct SingleFlightGuard {
  std::mutex& mu;
  std::condition_variable& cv;
  std::unordered_set<std::string>& set;
  std::string key;
  bool active = false;

  void release() {
    if (!active) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      set.erase(key);
    }
    active = false;
    cv.notify_all();
  }
  ~SingleFlightGuard() { release(); }
};

}  // namespace

KernelCache::KernelCache(const Device& dev, KernelCacheOptions opts)
    : dev_(dev),
      opts_(resolve_options(std::move(opts))) {}

const std::string& KernelCache::compiler_id() const {
  std::call_once(compiler_id_once_, [&]() {
    compiler_id_ = probe_compiler_identity(opts_.tpc_clang_bin);
  });
  return compiler_id_;
}

std::string KernelCache::compute_hash(
    const std::string& /*cache_key*/,
    const std::string& source_code,
    const std::vector<std::string>& extra_flags) const {
  return prepare_unit(opts_.tpc_clang_bin, compiler_id(), opts_.include_dir,
                      source_code, extra_flags)
      .artifact_hash;
}

const TpcKernel& KernelCache::load_aot(const std::string& rel_name) {
  const std::string mem_key = "aot:" + rel_name;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = mem_cache_.find(mem_key); it != mem_cache_.end()) {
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

  auto loaded = std::make_shared<TpcKernel>(TpcKernel::load(dev_, elf_path.string()));
  std::lock_guard<std::mutex> lk(mu_);
  auto [it, inserted] = mem_cache_.emplace(mem_key, std::move(loaded));
  return *it->second;
}

const TpcKernel& KernelCache::compile_or_get(
    const std::string& cache_key,
    const std::string& source_code,
    const std::vector<std::string>& extra_flags) {
  const std::vector<std::string> eff_flags = build_effective_flags(extra_flags);
  const std::string& cid = compiler_id();
  const std::string mem_key =
      "jit:" + compute_hermetic_kernel_hash(cache_key, source_code, cid, "", eff_flags);

  // 1. Hot path (zero filesystem / subprocess I/O): reuse already-prepared kernel
  //    in this KernelCache instance; deduplicate concurrent identical cold requests.
  SingleFlightGuard mem_guard{mu_, cv_, in_flight_mem_, mem_key, false};
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      if (auto it = mem_cache_.find(mem_key); it != mem_cache_.end()) {
        return *it->second;
      }
      if (in_flight_mem_.find(mem_key) == in_flight_mem_.end()) {
        in_flight_mem_.insert(mem_key);
        mem_guard.active = true;
        break;
      }
      cv_.wait(lk);
    }
  }

  // 2. Cold preparation: expand preprocessed source once and derive the immutable
  //    content-addressed artifact key consumed identically by disk lookup and Stage 2.
  const PreparedUnit unit = prepare_unit(
      opts_.tpc_clang_bin, cid, opts_.include_dir,
      source_code, extra_flags);

  SingleFlightGuard art_guard{mu_, cv_, in_flight_artifact_, unit.artifact_hash, false};
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      if (auto it = artifact_cache_.find(unit.artifact_hash); it != artifact_cache_.end()) {
        auto ptr = it->second;
        mem_cache_.emplace(mem_key, ptr);
        return *ptr;
      }
      if (in_flight_artifact_.find(unit.artifact_hash) == in_flight_artifact_.end()) {
        in_flight_artifact_.insert(unit.artifact_hash);
        art_guard.active = true;
        break;
      }
      cv_.wait(lk);
    }
  }

  // 3. Content-addressed disk lookup / Stage 2 compilation from the exact same `unit`.
  const fs::path cache_dir(opts_.jit_cache_dir);
  fs::create_directories(cache_dir);
  const fs::path final_obj = cache_dir / (unit.artifact_hash + ".o");

  std::vector<uint8_t> elf_bytes = read_binary_file(final_obj);
  if (elf_bytes.empty()) {
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tag =
        unit.artifact_hash.substr(0, 16) + "." + std::to_string(getpid()) + "." + std::to_string(seq);
    const fs::path tmp_obj = cache_dir / ("tmp_" + tag + ".o");

    struct ScopedCleanup {
      fs::path obj;
      ~ScopedCleanup() {
        if (!obj.empty()) {
          std::error_code ec;
          fs::remove(obj, ec);
        }
      }
    } cleanup{tmp_obj};

    compile_prepared_unit(opts_.tpc_clang_bin, unit, tmp_obj);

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

  auto loaded = std::make_shared<TpcKernel>(
      TpcKernel::load_bytes(dev_, elf_bytes.data(), elf_bytes.size()));
  std::lock_guard<std::mutex> lk(mu_);
  auto [ait, ains] = artifact_cache_.emplace(unit.artifact_hash, loaded);
  auto [mit, mins] = mem_cache_.emplace(mem_key, ait->second);
  return *mit->second;
}

const TpcKernel& KernelCache::compile_or_get_vliw(
    const std::string& cache_key,
    const std::function<std::vector<uint8_t>()>& emit_text_fn,
    bool small_vlm) {
  if (cache_key.empty() || !emit_text_fn) {
    throw std::invalid_argument("KernelCache::compile_or_get_vliw: empty key or emitter");
  }
  const std::string mem_key = "vliw:" + cache_key;
  SingleFlightGuard mem_guard{mu_, cv_, in_flight_mem_, mem_key, false};
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      if (auto it = mem_cache_.find(mem_key); it != mem_cache_.end()) {
        return *it->second;
      }
      if (in_flight_mem_.find(mem_key) == in_flight_mem_.end()) {
        in_flight_mem_.insert(mem_key);
        mem_guard.active = true;
        break;
      }
      cv_.wait(lk);
    }
  }

  const std::vector<uint8_t> text = emit_text_fn();
  auto loaded = std::make_shared<TpcKernel>(
      TpcKernel::load_raw_text(dev_, text.data(), text.size(), small_vlm));
  std::lock_guard<std::mutex> lk(mu_);
  auto [it, inserted] = mem_cache_.emplace(mem_key, std::move(loaded));
  return *it->second;
}

const TpcKernel& KernelCache::compile_or_get_codegen(const CodegenKernelSpec& spec) {
  const char* env_be = std::getenv("GAUDIRT_CODEGEN_BACKEND");
  const bool force_clang = (env_be != nullptr && std::string_view(env_be) == "tpc-clang");
  if (force_clang) {
    return compile_or_get(spec.name + "_" + spec.canonical_hash, spec.source);
  }
  if (spec.ir.outputs.size() != spec.num_outputs) {
    throw std::invalid_argument(
        "KernelCache::compile_or_get_codegen: incomplete CodegenKernelSpec IR "
        "(ir.outputs.size()=" + std::to_string(spec.ir.outputs.size()) +
        " != num_outputs=" + std::to_string(spec.num_outputs) +
        "; silent tpc-clang fallback is disabled; set GAUDIRT_CODEGEN_BACKEND=tpc-clang explicitly)");
  }
  if (spec.num_srfs > 20u) {
    throw std::invalid_argument(
        "KernelCache::compile_or_get_codegen: num_srfs=" + std::to_string(spec.num_srfs) +
        " exceeds native VLIW JIT limit of 20 "
        "(silent tpc-clang fallback is disabled; set GAUDIRT_CODEGEN_BACKEND=tpc-clang explicitly)");
  }
  return compile_or_get_vliw(
      spec.canonical_hash,
      [&]() { return compile_codegen_vliw(spec); },
      /*small_vlm=*/false);
}

size_t KernelCache::memory_cache_size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return mem_cache_.size();
}

}  // namespace gaudirt::ops
