// SPDX-License-Identifier: Apache-2.0
// Private internal bridge shared across translation units inside libgaudirt_c.so.
#pragma once

#include "gaudirt/c_api.h"
#include "gaudirt/c_ops.h"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/types.hpp"

#include <exception>

namespace gaudirt::capi_internal {

void clear_error() noexcept;
void set_error(const char* msg) noexcept;
int32_t translate_exc(const std::exception& e) noexcept;

// Caller must hold grt_context_lock(ctx). Flushes pending async DMA in Eager mode.
gaudirt::Stream& stream_locked(grt_context_t* ctx);
gaudirt::ops::KernelCache& cache_locked(grt_context_t* ctx);
gaudirt::SramArena& sram_locked(grt_context_t* ctx);

// Arms the context/capture sticky OOB flag and returns its 8 KiB device buffer address.
gaudirt::AddrRef arm_oob_flag_locked(grt_context_t* ctx);

inline gaudirt::AddrRef to_addr_ref(const grt_addr_t& a) noexcept {
  if (a.patch_id != 0u) {
    return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
  }
  return gaudirt::AddrRef(a.addr);
}

inline gaudirt::DType to_dtype(uint32_t dt) {
  switch (dt) {
    case GRT_DTYPE_FP32:    return gaudirt::DType::FP32;
    case GRT_DTYPE_BF16:    return gaudirt::DType::BF16;
    case GRT_DTYPE_FP16:    return gaudirt::DType::FP16;
    case GRT_DTYPE_FP8_143: return gaudirt::DType::FP8_143;
    case GRT_DTYPE_FP8_152: return gaudirt::DType::FP8_152;
    case GRT_DTYPE_INT32:   return gaudirt::DType::INT32;
    case GRT_DTYPE_UINT8:   return gaudirt::DType::UINT8;
    default:
      throw std::invalid_argument("GaudiRT C-ABI: invalid grt_dtype_t value");
  }
}

class ScopedCtxLock {
 public:
  explicit ScopedCtxLock(grt_context_t* ctx) noexcept : ctx_(ctx) {
    if (ctx_) grt_context_lock(ctx_);
  }
  ~ScopedCtxLock() noexcept {
    if (ctx_) grt_context_unlock(ctx_);
  }
  ScopedCtxLock(const ScopedCtxLock&) = delete;
  ScopedCtxLock& operator=(const ScopedCtxLock&) = delete;

 private:
  grt_context_t* ctx_;
};

}  // namespace gaudirt::capi_internal
