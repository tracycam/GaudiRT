// SPDX-License-Identifier: Apache-2.0
// Thin C++20 peer-frontend bridge over libgaudirt_c.so (`grt_context_t*`).
// Allows sibling C++ frontends to share the exact
// same Device, Compute Stream, KernelCache, SramArena, buffer registry, and capture state
// while depending ONLY on public GaudiRT headers (zero src/ internals, zero vendor headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gaudirt/c_api.h"
#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/types.hpp"

namespace gaudirt::capi {

inline AddrRef to_addr_ref(const grt_addr_t& a) noexcept {
  if (a.patch_id != 0u) {
    return AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
  }
  return AddrRef(a.addr);
}

inline grt_addr_t from_addr_ref(const AddrRef& a) noexcept {
  return grt_addr_t{a.addr, a.graph_id, a.patch_id, a.patch_offset};
}

// Reentrant RAII lock serializing C++ peer-frontend accesses to `grt_context_t*`
// (Stream, KernelCache, SramArena, staged DMA, capture/buffer registries) with
// concurrent C API (`grt_*`) calls on the same context. Deferred release callbacks
// queued while locked execute strictly after the outermost unlock releases the mutex.
class ContextLock {
 public:
  explicit ContextLock(grt_context_t* ctx);
  ~ContextLock() noexcept;
  ContextLock(const ContextLock&) = delete;
  ContextLock& operator=(const ContextLock&) = delete;
  ContextLock(ContextLock&& other) noexcept;
  ContextLock& operator=(ContextLock&& other) noexcept;

 private:
  void* mu_ = nullptr;
};

// Accessors to the underlying native L0/L2 resources owned by a live `grt_context_t*`.
// Throws std::invalid_argument if `ctx` is null.
// Multi-threaded callers sharing a `grt_context_t*` should hold a `ContextLock(ctx)`
// across `stream(ctx)` / `kernel_cache(ctx)` / `sram_arena(ctx)` submissions.
Device& device(grt_context_t* ctx);
Stream& stream(grt_context_t* ctx);
ops::KernelCache& kernel_cache(grt_context_t* ctx);
SramArena& sram_arena(grt_context_t* ctx);

// Records an Eager Compute submission Event on `ctx` retaining all managed buffers covering
// `read_addrs`/`write_addrs` plus optional temporary device buffers until completion.
Event record_submission(grt_context_t* ctx,
                        const std::vector<uint64_t>& read_addrs,
                        const std::vector<uint64_t>& write_addrs,
                        std::vector<Buffer> temp_bufs = {});

// Convenience wrapper forwarding operand spans to `grt_context_track_op` (throws on error).
void track_op(grt_context_t* ctx,
              const std::vector<grt_operand_span_t>& read_spans,
              const std::vector<grt_operand_span_t>& write_spans,
              size_t op_sram_bytes = 0u);

// Synchronous wait for any in-flight Compute ops touching `[addr, addr + bytes)`.
void wait_for_host_write(grt_context_t* ctx, uint64_t addr, size_t bytes);
void wait_for_readback(grt_context_t* ctx, uint64_t addr, size_t bytes);

}  // namespace gaudirt::capi
