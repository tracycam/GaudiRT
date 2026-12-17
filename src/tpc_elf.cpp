// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/tpc_elf.hpp"
#include "internal.hpp"
#include "runtime_guards.hpp"
#include "tpc_elf_parse.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gaudirt {

TpcKernel TpcKernel::load(const Device& dev, const std::string& elf_path) {
  std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Cannot open TPC ELF: " + elf_path);
  }
  const std::streampos end_pos = ifs.tellg();
  if (end_pos < 0) {
    throw std::runtime_error("Cannot determine size of TPC ELF: " + elf_path);
  }
  const auto file_size_u64 = static_cast<uint64_t>(end_pos);
  if (file_size_u64 == 0u ||
      file_size_u64 > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    throw std::runtime_error("Invalid TPC ELF size: " + elf_path);
  }
  const size_t file_size = static_cast<size_t>(file_size_u64);
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(file_size);
  if (!ifs.read(reinterpret_cast<char*>(bytes.data()),
                static_cast<std::streamsize>(file_size))) {
    throw std::runtime_error("Failed reading TPC ELF: " + elf_path);
  }
  return load_bytes(dev, bytes.data(), bytes.size());
}

TpcKernel TpcKernel::load_raw_text(const Device& dev, const uint8_t* text_bytes,
                                   size_t text_size, bool small_vlm) {
  if (!text_bytes || text_size == 0u || (text_size & 15u) != 0u) {
    throw std::invalid_argument(
        "TpcKernel::load_raw_text: text_bytes must be non-null and 16-byte aligned in size");
  }
  const size_t padded_size = detail::checked_align_up_sz(text_size, 256u);
  std::vector<uint8_t> padded(padded_size, 0);
  std::memcpy(padded.data(), text_bytes, text_size);

  TpcKernel kern;
  kern.device_uid_ = dev.impl().device_uid;
  kern.code_size_ = text_size;
  kern.small_vlm_ = small_vlm;
  kern.code_buf_ = std::make_shared<Buffer>(dev.impl().alloc_hbm_within_4g(padded_size, 256u));
  dev.copy_h2d(kern.code_buf_->dev_addr, padded.data(), padded_size);
  return kern;
}

TpcKernel TpcKernel::load_bytes(const Device& dev, const uint8_t* elf_bytes,
                                size_t elf_size) {
  const detail::ParsedTpcElf parsed = detail::parse_tpc_elf_bytes(elf_bytes, elf_size);
  return load_raw_text(dev, parsed.text.data(), parsed.text.size(), parsed.small_vlm);
}

}  // namespace gaudirt
