// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/tpc_elf.hpp"

#include <elf.h>

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace gaudirt {

namespace {

template <typename Ehdr, typename Shdr>
TpcKernelBinary parse_elf(const uint8_t* data, size_t size) {
  if (size < sizeof(Ehdr)) {
    throw std::runtime_error("Truncated TPC ELF header");
  }
  Ehdr ehdr{};
  std::memcpy(&ehdr, data, sizeof(ehdr));

  if (ehdr.e_shoff == 0 || ehdr.e_shnum == 0 ||
      ehdr.e_shentsize < sizeof(Shdr) ||
      ehdr.e_shstrndx >= ehdr.e_shnum) {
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

  const Shdr strtab_sh = read_shdr(ehdr.e_shstrndx);
  if (strtab_sh.sh_offset + strtab_sh.sh_size > size) {
    throw std::runtime_error("TPC ELF shstrtab out of bounds");
  }
  const char* strtab =
      reinterpret_cast<const char*>(data + strtab_sh.sh_offset);

  TpcKernelBinary bin;
  bool found_text = false;

  for (uint16_t i = 0; i < ehdr.e_shnum; ++i) {
    const Shdr sh = read_shdr(i);
    if (sh.sh_name >= strtab_sh.sh_size) continue;
    const char* name = strtab + sh.sh_name;
    if (std::strcmp(name, ".text") == 0) {
      if (sh.sh_offset + sh.sh_size > size || sh.sh_size == 0) {
        throw std::runtime_error("Invalid .text section in TPC ELF");
      }
      bin.code.assign(data + sh.sh_offset, data + sh.sh_offset + sh.sh_size);
      found_text = true;
    } else if (std::strcmp(name, ".tpc_metadata") == 0 &&
               sh.sh_offset + sh.sh_size <= size) {
      // Binary or YAML metadata: check for explicit smallVLM hint if present.
      std::string meta(reinterpret_cast<const char*>(data + sh.sh_offset),
                       static_cast<size_t>(sh.sh_size));
      if (meta.find("smallVLM: true") != std::string::npos ||
          meta.find("smallVLM: 1") != std::string::npos) {
        bin.small_vlm = true;
      }
    }
  }

  if (!found_text) {
    throw std::runtime_error(
        "TPC ELF missing .text section (compile with: tpc-clang -mcpu=gaudi2 -c)");
  }
  return bin;
}

}  // namespace

TpcKernelBinary load_tpc_elf_memory(const uint8_t* data, size_t size) {
  if (!data || size < EI_NIDENT ||
      data[EI_MAG0] != ELFMAG0 || data[EI_MAG1] != ELFMAG1 ||
      data[EI_MAG2] != ELFMAG2 || data[EI_MAG3] != ELFMAG3) {
    throw std::runtime_error("Not a valid ELF binary");
  }
  if (data[EI_CLASS] == ELFCLASS32) {
    return parse_elf<Elf32_Ehdr, Elf32_Shdr>(data, size);
  }
  if (data[EI_CLASS] == ELFCLASS64) {
    return parse_elf<Elf64_Ehdr, Elf64_Shdr>(data, size);
  }
  throw std::runtime_error("Unsupported ELF class");
}

TpcKernelBinary load_tpc_elf(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Failed to open TPC ELF: " + path);
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    throw std::runtime_error("Empty TPC ELF: " + path);
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
    throw std::runtime_error("Failed to read TPC ELF: " + path);
  }
  return load_tpc_elf_memory(raw.data(), raw.size());
}

TpcKernel TpcKernel::from_binary(const Device& dev, Stream& pdma_tx,
                                 const TpcKernelBinary& bin) {
  if (bin.code.empty()) {
    throw std::invalid_argument("Empty TPC kernel binary");
  }
  // Pad code to 256B boundary (icache fetch granularity)
  const size_t padded = (bin.code.size() + 255) & ~size_t(255);
  auto staging = dev.alloc_host_pinned(padded);
  std::memset(staging.host_ptr, 0, padded);
  std::memcpy(staging.host_ptr, bin.code.data(), bin.code.size());

  TpcKernel k;
  k.code_buf_ = dev.alloc_hbm(padded, 256);
  k.code_size_ = bin.code.size();
  k.small_vlm_ = bin.small_vlm;

  pdma_tx.pdma_copy(staging.dev_addr, k.code_buf_.dev_addr,
                    static_cast<uint32_t>(padded), PDMA_DIR_HOST2DEV,
                    SCAL_PDMA_TX_DATA_GROUP);
  pdma_tx.sync();
  return k;
}

TpcKernel TpcKernel::load(const Device& dev, Stream& pdma_tx,
                          const std::string& elf_path) {
  return from_binary(dev, pdma_tx, load_tpc_elf(elf_path));
}

}  // namespace gaudirt
