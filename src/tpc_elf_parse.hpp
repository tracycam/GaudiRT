// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <stdexcept>
#include <vector>

namespace gaudirt::detail {

struct ParsedTpcElf {
  std::vector<uint8_t> text;
  bool small_vlm = false;
  uint8_t scalar_num = 0;
};

template <typename Ehdr, typename Shdr>
inline ParsedTpcElf parse_tpc_elf_typed(const uint8_t* data, size_t size) {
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

  ParsedTpcElf out;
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
      // TPCMetadataSection (v20): offset 0..3 = version, offset 4 = specialFunctionUsed,
      // offset 12 = scalarNum. Bare-metal libscal.so leaves LUT_FUNC*_BASE_ADDR at 0x0,
      // so executing SFU lookup_1c/2c page-faults Gaudi2. Reject SFU-LUT ELFs up front.
      const bool sfu_used = (data[s.sh_offset + 4] != 0);
      if (sfu_used) {
        throw std::runtime_error(
            "TPC ELF uses Gaudi2 SFU lookup tables (specialFunctionUsed=1), which are "
            "unmapped in zero-Synapse SCAL mode; compile with pure-VPU math "
            "(tpc_math_safe.h / v_*_reduce_nolut_*) so specialFunctionUsed=0");
      }
      out.small_vlm = false;
      out.scalar_num = data[s.sh_offset + 12];
    }
  }

  if (!found_text) {
    throw std::runtime_error("TPC ELF missing .text section");
  }
  return out;
}

inline ParsedTpcElf parse_tpc_elf_bytes(const uint8_t* elf_bytes, size_t elf_size) {
  if (!elf_bytes || elf_size < EI_NIDENT ||
      std::memcmp(elf_bytes, ELFMAG, SELFMAG) != 0) {
    throw std::runtime_error("Not a valid TPC ELF file");
  }
  if (elf_bytes[EI_CLASS] == ELFCLASS32) {
    return parse_tpc_elf_typed<Elf32_Ehdr, Elf32_Shdr>(elf_bytes, elf_size);
  }
  if (elf_bytes[EI_CLASS] == ELFCLASS64) {
    return parse_tpc_elf_typed<Elf64_Ehdr, Elf64_Shdr>(elf_bytes, elf_size);
  }
  throw std::runtime_error("Unsupported TPC ELF class");
}

}  // namespace gaudirt::detail
