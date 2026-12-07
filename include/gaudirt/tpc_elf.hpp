// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "gaudirt/device.hpp"

namespace gaudirt {

// Minimal ELF64 .text loader for Gaudi2 TPC-C kernels compiled with `tpc-clang -march=greco`.
// Uploads kernel machine code once into device HBM via the Device's internal DMA channel.
class TpcKernel {
 public:
  TpcKernel() = default;
  TpcKernel(TpcKernel&&) noexcept = default;
  TpcKernel& operator=(TpcKernel&&) noexcept = default;

  static TpcKernel load(const Device& dev, const std::string& elf_path);
  static TpcKernel load_bytes(const Device& dev, const uint8_t* elf_bytes,
                              size_t elf_size);

  uint64_t code_addr() const { return code_buf_.dev_addr; }
  size_t code_size() const { return code_size_; }
  bool small_vlm() const { return small_vlm_; }
  explicit operator bool() const { return static_cast<bool>(code_buf_); }

 private:
  Buffer code_buf_;
  size_t code_size_ = 0;
  bool small_vlm_ = false;
};

}  // namespace gaudirt
