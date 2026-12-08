// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gaudirt/types.hpp"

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
  const bool same_domain =
      (residual.is_patched() == out.is_patched()) &&
      (!residual.is_patched() ||
       (residual.graph_id == out.graph_id && residual.patch_id == out.patch_id));
  if (!same_domain) return 2u;  // Distinct domains -> L0 intra-op alias guard validates at launch().
  if (residual.is_patched()) {
    if (residual.patch_offset == out.patch_offset) return 1u;  // Exact in-place same PatchSlot!
    const int64_t a0 = residual.patch_offset;
    const int64_t b0 = out.patch_offset;
    const uint64_t ua = static_cast<uint64_t>(a0);
    const uint64_t ub = static_cast<uint64_t>(b0);
    const uint64_t diff = (a0 > b0) ? (ua - ub) : (ub - ua);
    if (diff < static_cast<uint64_t>(out_bytes)) {
      throw std::invalid_argument(
          "moe_block: residual and out partially overlap within the same PatchSlot");
    }
    return 2u;
  }
  if (residual.addr == out.addr) return 1u;  // Exact in-place fixed address!
  const uint64_t diff = (residual.addr > out.addr) ? (residual.addr - out.addr)
                                                   : (out.addr - residual.addr);
  if (diff < static_cast<uint64_t>(out_bytes)) {
    throw std::invalid_argument("moe_block: residual and out partially overlap");
  }
  return 2u;
}

}  // namespace gaudirt::ops::detail
