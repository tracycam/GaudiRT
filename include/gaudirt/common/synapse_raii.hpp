#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <synapse_api.h>

#define GAUDIRT_SYN_CHECK(expr)                                                \
  do {                                                                         \
    synStatus _st = (expr);                                                    \
    if (_st != synSuccess) {                                                   \
      std::fprintf(stderr, "[GaudiRT] Synapse error %d at %s:%d in %s\n",      \
                   static_cast<int>(_st), __FILE__, __LINE__, #expr);          \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

namespace gaudirt::common {

inline bool device_module_exists(uint32_t module_id) {
  uint32_t count = 0;
  GAUDIRT_SYN_CHECK(synDeviceGetCount(&count));
  std::vector<uint32_t> module_ids(count);
  uint32_t size = count;
  GAUDIRT_SYN_CHECK(synDeviceGetModuleIDs(module_ids.data(), &size));
  module_ids.resize(size);
  return std::find(module_ids.begin(), module_ids.end(), module_id) !=
         module_ids.end();
}

inline std::string default_gc_kernel_path() {
  constexpr const char* kSystemKernels = "/usr/lib/habanalabs/libtpc_kernels.so";
  const auto probe = [](const std::filesystem::path& dir) -> std::string {
    if (dir.empty()) return {};
    const auto bundle = dir / "libgaudi_kernels_bundle.so";
    std::error_code ec;
    if (std::filesystem::is_regular_file(bundle, ec)) {
      return bundle.string() + ":" + kSystemKernels;
    }
    return {};
  };
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&device_module_exists), &info) && info.dli_fname) {
    if (auto found = probe(std::filesystem::path(info.dli_fname).parent_path()); !found.empty()) {
      return found;
    }
  }
#ifdef GAUDIRT_DEFAULT_KERNEL_BUNDLE_PATH
  {
    const std::filesystem::path compiled(GAUDIRT_DEFAULT_KERNEL_BUNDLE_PATH);
    std::error_code ec;
    if (std::filesystem::is_regular_file(compiled, ec)) {
      return compiled.string() + ":" + kSystemKernels;
    }
  }
#endif
  return kSystemKernels;
}

inline void ensure_gc_kernel_path() {
  const char* cur = std::getenv("GC_KERNEL_PATH");
  if (!cur || !*cur) {
    const std::string resolved = default_gc_kernel_path();
    setenv("GC_KERNEL_PATH", resolved.c_str(), 1);
  }
}

class SynapseContext {
public:
  explicit SynapseContext(uint32_t module_id = 0) {
    ensure_gc_kernel_path();
    GAUDIRT_SYN_CHECK(synInitialize());
    if (!device_module_exists(module_id)) GAUDIRT_SYN_CHECK(synFail);
    synModuleId mod = static_cast<synModuleId>(module_id);
    GAUDIRT_SYN_CHECK(synDeviceAcquireByModuleId(&dev_, mod));
  }
  ~SynapseContext() {
    if (dev_ != SYN_INVALID_DEVICE_ID) {
      synDeviceRelease(dev_);
    }
    synDestroy();
  }
  SynapseContext(const SynapseContext&) = delete;
  SynapseContext& operator=(const SynapseContext&) = delete;

  synDeviceId device() const { return dev_; }

private:
  synDeviceId dev_ = SYN_INVALID_DEVICE_ID;
};

class DeviceBuffer {
public:
  DeviceBuffer(synDeviceId dev, uint64_t bytes) : dev_(dev), bytes_(bytes) {
    if (bytes_ > 0) {
      GAUDIRT_SYN_CHECK(synDeviceMalloc(dev_, bytes_, 0, 0, &addr_));
    }
  }
  ~DeviceBuffer() {
    if (addr_ != 0) {
      synDeviceFree(dev_, addr_, 0);
    }
  }
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : dev_(other.dev_), bytes_(other.bytes_), addr_(other.addr_) {
    other.addr_ = 0;
    other.bytes_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (addr_ != 0) {
        synDeviceFree(dev_, addr_, 0);
      }
      dev_ = other.dev_;
      bytes_ = other.bytes_;
      addr_ = other.addr_;
      other.addr_ = 0;
      other.bytes_ = 0;
    }
    return *this;
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  uint64_t addr() const { return addr_; }
  uint64_t bytes() const { return bytes_; }

private:
  synDeviceId dev_ = 0;
  uint64_t bytes_ = 0;
  uint64_t addr_ = 0;
};

class TimedEventPair {
public:
  explicit TimedEventPair(synDeviceId dev) : dev_(dev) {
    GAUDIRT_SYN_CHECK(synEventCreate(&start_, dev_, EVENT_COLLECT_TIME));
    GAUDIRT_SYN_CHECK(synEventCreate(&end_, dev_, EVENT_COLLECT_TIME));
  }
  ~TimedEventPair() {
    if (start_) synEventDestroy(start_);
    if (end_) synEventDestroy(end_);
  }
  TimedEventPair(const TimedEventPair&) = delete;
  TimedEventPair& operator=(const TimedEventPair&) = delete;

  void record_start(synStreamHandle stream) {
    GAUDIRT_SYN_CHECK(synEventRecord(start_, stream));
  }
  void record_end(synStreamHandle stream) {
    GAUDIRT_SYN_CHECK(synEventRecord(end_, stream));
  }
  double elapsed_us() const {
    GAUDIRT_SYN_CHECK(synEventSynchronize(end_));
    uint64_t ns = 0;
    GAUDIRT_SYN_CHECK(synEventElapsedTime(&ns, start_, end_));
    return static_cast<double>(ns) * 1e-3;
  }

private:
  synDeviceId dev_ = 0;
  synEventHandle start_ = nullptr;
  synEventHandle end_ = nullptr;
};

} // namespace gaudirt::common
