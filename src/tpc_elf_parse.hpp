// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace gaudirt::detail {

struct ParsedTpcElf {
  std::vector<uint8_t> text;
  bool small_vlm = false;
  uint8_t scalar_num = 0;
};

inline bool elf_range_in_bounds(uint64_t off, uint64_t len, size_t total) noexcept {
  const uint64_t cap = static_cast<uint64_t>(total);
  return off <= cap && len <= cap - off;
}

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

  const uint64_t shoff_u64 = static_cast<uint64_t>(ehdr.e_shoff);
  const uint64_t shentsize_u64 = static_cast<uint64_t>(ehdr.e_shentsize);
  const uint64_t shnum_u64 = static_cast<uint64_t>(ehdr.e_shnum);
  // Overflow-free check that the entire section header table lies inside [0, size).
  if (shentsize_u64 > std::numeric_limits<uint64_t>::max() / shnum_u64 ||
      !elf_range_in_bounds(shoff_u64, shentsize_u64 * shnum_u64, size)) {
    throw std::runtime_error("TPC ELF section header table out of bounds");
  }

  auto read_shdr = [&](uint16_t idx) -> Shdr {
    const size_t off = static_cast<size_t>(shoff_u64 + static_cast<uint64_t>(idx) * shentsize_u64);
    Shdr sh{};
    std::memcpy(&sh, data + off, sizeof(sh));
    return sh;
  };

  const Shdr shstr = read_shdr(ehdr.e_shstrndx);
  if (!elf_range_in_bounds(static_cast<uint64_t>(shstr.sh_offset),
                           static_cast<uint64_t>(shstr.sh_size), size)) {
    throw std::runtime_error("Corrupt TPC ELF .shstrtab");
  }
  const size_t shstr_off = static_cast<size_t>(shstr.sh_offset);
  const size_t shstr_size = static_cast<size_t>(shstr.sh_size);
  const char* strtab = reinterpret_cast<const char*>(data + shstr_off);

  auto read_section_name = [&](uint32_t name_off) -> std::string_view {
    if (static_cast<size_t>(name_off) >= shstr_size) {
      return {};
    }
    const char* start = strtab + name_off;
    const size_t max_len = shstr_size - static_cast<size_t>(name_off);
    const void* nul = std::memchr(start, '\0', max_len);
    if (!nul) {
      throw std::runtime_error("Corrupt TPC ELF: unterminated string in .shstrtab");
    }
    return std::string_view(start, static_cast<const char*>(nul) - start);
  };

  ParsedTpcElf out;
  bool found_text = false;
  for (uint16_t i = 0; i < ehdr.e_shnum; ++i) {
    const Shdr s = read_shdr(i);
    const std::string_view name = read_section_name(s.sh_name);
    if (name.empty()) continue;
    if (name == ".text") {
      const uint64_t off_u64 = static_cast<uint64_t>(s.sh_offset);
      const uint64_t sz_u64 = static_cast<uint64_t>(s.sh_size);
      if (sz_u64 == 0u || !elf_range_in_bounds(off_u64, sz_u64, size)) {
        throw std::runtime_error("Invalid .text section in TPC ELF");
      }
      const size_t off = static_cast<size_t>(off_u64);
      const size_t sz = static_cast<size_t>(sz_u64);
      out.text.assign(data + off, data + off + sz);
      found_text = true;
    } else if (name == ".tpc_metadata" || name == ".tpc_metadata_g2") {
      const uint64_t off_u64 = static_cast<uint64_t>(s.sh_offset);
      const uint64_t sz_u64 = static_cast<uint64_t>(s.sh_size);
      // Fail-closed: never bypass SFU verification on a truncated/OOB metadata section.
      if (sz_u64 < 16u || !elf_range_in_bounds(off_u64, sz_u64, size)) {
        throw std::runtime_error("Corrupt or truncated .tpc_metadata section in TPC ELF");
      }
      const size_t off = static_cast<size_t>(off_u64);
      // TPCMetadataSection (v20): offset 0..3 = version, offset 4 = specialFunctionUsed,
      // offset 12 = scalarNum. Bare-metal libscal.so leaves LUT_FUNC*_BASE_ADDR at 0x0,
      // so executing SFU lookup_1c/2c page-faults Gaudi2. Reject SFU-LUT ELFs up front.
      const bool sfu_used = (data[off + 4] != 0);
      if (sfu_used) {
        throw std::runtime_error(
            "TPC ELF uses Gaudi2 SFU lookup tables (specialFunctionUsed=1), which are "
            "unmapped in zero-Synapse SCAL mode; compile with pure-VPU math "
            "(tpc_math_safe.h / v_*_reduce_nolut_*) so specialFunctionUsed=0");
      }
      out.small_vlm = false;
      out.scalar_num = data[off + 12];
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
