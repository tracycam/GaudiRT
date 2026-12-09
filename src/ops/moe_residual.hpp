// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "addr_overlap.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gaudirt::ops::detail {

// Resolves MoE residual writeback mode for fused kernels:
//   0 = no residual
//   1 = exact in-place residual == out (same fixed addr or same PatchSlot + offset)
//   2 = distinct residual buffer (or distinct PatchSlot/domain validated by L0 alias guard)
// Rejects partial overlap within the same fixed address space or the same PatchSlot.
inline uint32_t resolve_moe_residual_mode(AddrRef residual, AddrRef out, size_t out_bytes) {
  if (residual.addr == 0ull && !residual.is_patched()) return 0u;
  if (!addrs_same_domain(residual, out)) return 2u;  // Distinct domains -> L0 alias guard at launch().
  const bool exact_start = residual.is_patched()
      ? (residual.patch_offset == out.patch_offset)
      : (residual.addr == out.addr);
  if (exact_start) return 1u;
  if (same_domain_ranges_overlap(residual, static_cast<uint64_t>(out_bytes),
                                 out, static_cast<uint64_t>(out_bytes))) {
    throw std::invalid_argument(
        residual.is_patched()
            ? "moe_block: residual and out partially overlap within the same PatchSlot"
            : "moe_block: residual and out partially overlap");
  }
  return 2u;
}

}  // namespace gaudirt::ops::detail
