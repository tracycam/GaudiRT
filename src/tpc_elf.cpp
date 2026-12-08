// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/tpc_elf.hpp"

#include <cstring>
#include <elf.h>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace gaudirt {

namespace {

size_t align_up(size_t v, size_t align) {
  return (v + align - 1) & ~(align - 1);
}

struct ParsedElf {
  std::vector<uint8_t> text;
  bool small_vlm = false;
};

template <typename Ehdr, typename Shdr>
ParsedElf parse_elf_typed(const uint8_t* data, size_t size) {
  if (size < sizeof(Ehdr)) {
    throw std::runtime_error("Truncated TPC ELF header");
  }
  Ehdr ehdr{};
  std::memcpy(&ehdr, data, sizeof(ehdr));

  if (ehdr.e_shoff == 0 || ehdr.e_shnum == 0 ||
      ehdr.e_shentsize < sizeof(Shdr) || ehdr.e_shstrndx >= ehdr.e_shnum) {
    throw std::runtime_error("Invalid TPC ELF section table");
  }

  auto read_shdr = [&](uint16_t idx) -> Shdr {
    const size_t off = static_cast<size_t>(ehdr.e_shoff) +
                       static_cast<size_t>(idx) * ehdr.e_shentsize;
    if (off + sizeof(Shdr) > size) {
      throw std::runtime_error("TPC ELF section header out of bounds");
    }
    Shdr sh{};
    std::memcpy(&sh, data + off, sizeof(sh));
    return sh;
  };

  const Shdr shstr = read_shdr(ehdr.e_shstrndx);
  if (shstr.sh_offset + shstr.sh_size > size) {
    throw std::runtime_error("Corrupt TPC ELF .shstrtab");
  }
  const char* strtab = reinterpret_cast<const char*>(data + shstr.sh_offset);

  ParsedElf out;
  bool found_text = false;
  for (uint16_t i = 0; i < ehdr.e_shnum; ++i) {
    const Shdr s = read_shdr(i);
    if (s.sh_name >= shstr.sh_size) continue;
    const char* name = strtab + s.sh_name;
    if (std::strcmp(name, ".text") == 0) {
      if (s.sh_offset + s.sh_size > size || s.sh_size == 0) {
        throw std::runtime_error("Invalid .text section in TPC ELF");
      }
      out.text.assign(data + s.sh_offset, data + s.sh_offset + s.sh_size);
      found_text = true;
    } else if ((std::strcmp(name, ".tpc_metadata") == 0 ||
                std::strcmp(name, ".tpc_metadata_g2") == 0) &&
               s.sh_offset + s.sh_size <= size && s.sh_size >= 16) {
      // TPCMetadataSection (v20): offset 0..3 = version, offset 4 = specialFunctionUsed.
      // Bare-metal libscal.so does NOT upload Synapse SFU lookup tables into
      // TPC LUT_FUNC*_BASE_ADDR (they remain 0x0), so executing lookup_1c/lookup_2c
      // causes an immediate MMU page fault on Gaudi2. Reject SFU-LUT ELFs up front;
      // use pure-VPU math (tpc_math_safe.h + v_*_reduce_nolut_*) instead.
      const bool sfu_used = (data[s.sh_offset + 4] != 0);
      if (sfu_used) {
        throw std::runtime_error(
            "TPC ELF uses Gaudi2 SFU lookup tables (specialFunctionUsed=1), which are "
            "unmapped in zero-Synapse SCAL mode; compile with pure-VPU math "
            "(tpc_math_safe.h / v_*_reduce_nolut_*) so specialFunctionUsed=0");
      }
      out.small_vlm = false;
    }
  }

  if (!found_text) {
    throw std::runtime_error("TPC ELF missing .text section");
  }
  return out;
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
  if (!elf_bytes || elf_size < EI_NIDENT ||
      std::memcmp(elf_bytes, ELFMAG, SELFMAG) != 0) {
    throw std::runtime_error("Not a valid TPC ELF file");
  }

  ParsedElf parsed;
  if (elf_bytes[EI_CLASS] == ELFCLASS32) {
    parsed = parse_elf_typed<Elf32_Ehdr, Elf32_Shdr>(elf_bytes, elf_size);
  } else if (elf_bytes[EI_CLASS] == ELFCLASS64) {
    parsed = parse_elf_typed<Elf64_Ehdr, Elf64_Shdr>(elf_bytes, elf_size);
  } else {
    throw std::runtime_error("Unsupported TPC ELF class");
  }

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
