// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/stream.hpp"

namespace gaudirt {

struct TpcKernelBinary {
  std::vector<uint8_t> code;  // Raw Gaudi2 TPC VLIW .text bytes
  bool small_vlm = false;     // True if kernel uses LUT / 16 KiB VLM mode
};

// Zero-dependency ELF32/ELF64 reader for tpc-clang (-mcpu=gaudi2 -c) objects.
TpcKernelBinary load_tpc_elf(const std::string& path);
TpcKernelBinary load_tpc_elf_memory(const uint8_t* data, size_t size);

// Resident TPC kernel uploaded once to HBM (256-byte aligned).
class TpcKernel {
 public:
  TpcKernel() = default;
  static TpcKernel load(const Device& dev, Stream& pdma_tx,
                        const std::string& elf_path);
  static TpcKernel from_binary(const Device& dev, Stream& pdma_tx,
                               const TpcKernelBinary& bin);

  uint64_t code_addr() const { return code_buf_.dev_addr; }
  size_t code_size() const { return code_size_; }
  bool small_vlm() const { return small_vlm_; }
  explicit operator bool() const { return static_cast<bool>(code_buf_); }

 private:
  HbmBuffer code_buf_;
  size_t code_size_ = 0;
  bool small_vlm_ = false;
};

}  // namespace gaudirt
