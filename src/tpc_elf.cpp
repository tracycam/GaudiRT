// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/tpc_elf.hpp"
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

TpcKernel TpcKernel::load_bytes(const Device& dev, const uint8_t* elf_bytes,
                                size_t elf_size) {
  const detail::ParsedTpcElf parsed = detail::parse_tpc_elf_bytes(elf_bytes, elf_size);

  const size_t padded_size = align_up(parsed.text.size(), 256);
  std::vector<uint8_t> padded(padded_size, 0);
  std::memcpy(padded.data(), parsed.text.data(), parsed.text.size());

  TpcKernel kern;
  kern.code_size_ = parsed.text.size();
  kern.small_vlm_ = parsed.small_vlm;
  kern.code_buf_ = std::make_shared<Buffer>(dev.alloc_hbm(padded_size, 256));
  dev.copy_h2d(kern.code_buf_->dev_addr, padded.data(), padded_size);
  return kern;
}

}  // namespace gaudirt
