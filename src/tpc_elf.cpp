// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/tpc_elf.hpp"
#include "internal.hpp"
#include "tpc_elf_parse.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace gaudirt {

namespace {

size_t align_up(size_t v, size_t align) {
  return (v + align - 1) & ~(align - 1);
}

}  // namespace

TpcKernel TpcKernel::load(const Device& dev, const std::string& elf_path) {
  std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Cannot open TPC ELF: " + elf_path);
  }
  const size_t file_size = static_cast<size_t>(ifs.tellg());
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
  const size_t padded_size = align_up(text_size, 256);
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
