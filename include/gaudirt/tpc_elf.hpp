// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "gaudirt/device.hpp"

namespace gaudirt {

struct TpcKernelAccess;

// Minimal ELF32/ELF64 .text loader for Gaudi2 TPC-C kernels compiled with
// `tpc-clang -mcpu=gaudi2`. Uploads kernel machine code once into device HBM.
// Graphs and in-flight Eager launches retain the underlying code buffer until
// device completion, so callers may destroy TpcKernel right after enqueue/compile.
class TpcKernel {
 public:
  TpcKernel() noexcept;
  ~TpcKernel() noexcept;
  TpcKernel(const TpcKernel&) = delete;
  TpcKernel& operator=(const TpcKernel&) = delete;
  TpcKernel(TpcKernel&& other) noexcept;
  TpcKernel& operator=(TpcKernel&& other) noexcept;

  static TpcKernel load(const Device& dev, const std::string& elf_path);
  static TpcKernel load_bytes(const Device& dev, const uint8_t* elf_bytes,
                              size_t elf_size);
  // Direct upload of raw TPC machine-code `.text` bytes (e.g., in-memory VLIW
  // assembler output) with zero ELF parsing and zero disk I/O.
  static TpcKernel load_raw_text(const Device& dev, const uint8_t* text_bytes,
                                 size_t text_size, bool small_vlm = false);

  uint64_t code_addr() const { return code_buf_ ? code_buf_->dev_addr : 0ull; }
  size_t code_size() const { return code_size_; }
  bool small_vlm() const { return small_vlm_; }
  explicit operator bool() const {
    return code_buf_ && static_cast<bool>(*code_buf_);
  }

 private:
  friend struct TpcKernelAccess;
  void reset() noexcept;
  std::shared_ptr<Buffer> code_buf_;
  std::shared_ptr<DeviceLifetimeState> lifetime_;
  uint64_t device_uid_ = 0;
  size_t code_size_ = 0;
  bool small_vlm_ = false;
};

}  // namespace gaudirt
