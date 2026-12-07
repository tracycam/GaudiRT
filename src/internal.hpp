// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/stream.hpp"

#include "hw/gaudi2_arc_eng_packets.h"
#include "hw/gaudi2_arc_sched_packets.h"
#include "hw/scal.h"

namespace gaudirt {

// Internal MME hardware descriptor block (0xB008 .. 0xB2DC = 182 DWORDs = 728 B).
struct alignas(8) Gaudi2MmeDesc {
  static constexpr uint16_t kBaseRegOffset = 0xB008u;
  static constexpr size_t kNumDwords = 182;
  static constexpr size_t kNumQwords = 91;

  std::array<uint32_t, kNumDwords> words{};
};
static_assert(sizeof(Gaudi2MmeDesc) == 728, "Gaudi2MmeDesc must be 728 B");

struct MmeActivationPair {
  Gaudi2MmeDesc mme[2];
};

std::vector<MmeActivationPair> build_gemm_activations(const GemmParams& p);

struct BufferAccess {
  static scal_buffer_handle_t raw(const Buffer& b) {
    return static_cast<scal_buffer_handle_t>(b.handle_);
  }
  static void set(Buffer& b, scal_buffer_handle_t h) { b.handle_ = h; }
};

// Private implementation of Device.
struct Device::Impl {
  int fd = -1;
  scal_handle_t scal = nullptr;
  scal_pool_handle_t pool_hbm = nullptr;
  scal_pool_handle_t pool_hbm_shared = nullptr;
  scal_pool_handle_t pool_host_shared = nullptr;
  DeviceProps props{};

  // Lazy internal DMA streams (pdma_tx1 / pdma_rx1) for Device::copy_* & kernel/graph uploads.
  // Leaves pdma_tx0 / pdma_rx0 completely free for user async DMA streams.
  mutable std::mutex dma_mu;
  mutable std::unique_ptr<Stream> sys_tx;
  mutable std::unique_ptr<Stream> sys_rx;

  Buffer alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                         size_t alignment) const;
  Buffer alloc_hbm_shared(size_t bytes, size_t alignment = 256) const;
  Buffer alloc_host_shared(size_t bytes, size_t alignment = 256) const;
  Stream& get_sys_tx(const Device& dev) const;
  Stream& get_sys_rx(const Device& dev) const;
};

// Patch target records inside static_blobs for zero-recompile hot updates.
struct AddrPatchTarget {
  uint32_t patch_id = 0;
  int64_t byte_offset = 0;
  size_t lo_word_off = 0;  // Byte offset of 32-bit addr_lo inside static_blobs
  size_t hi_word_off = 0;  // Byte offset of 32-bit addr_hi inside static_blobs
};

struct SrfPatchTarget {
  uint32_t patch_id = 0;
  size_t val_word_off = 0;  // Byte offset of 32-bit SRF value inside static_blobs
};

// Packed binary blobs + ECB dispatch metadata produced by Graph::compile() and Eager ops.
struct PackedGraph {
  std::vector<uint8_t> static_blobs;
  std::vector<uint8_t> dynamic_wds;
  std::vector<uint8_t> ecb;

  bool has_mme = false;
  uint32_t mme_dyn_ecb_off_256 = 0;
  uint16_t mme_stat_ecb_offset_chunks = 0;
  uint16_t mme_stat_ecb_eng_offset_chunks = 0;
  bool mme_single_static_chunk = true;
  bool mme_single_dynamic_chunk = true;
  size_t num_mme_ops = 0;

  bool has_tpc = false;
  uint32_t tpc_dyn_ecb_off_256 = 0;
  uint16_t tpc_stat_ecb_offset_chunks = 0;
  bool tpc_single_static_chunk = true;
  bool tpc_single_dynamic_chunk = true;
  size_t num_tpc_ops = 0;

  size_t num_virtual_sob_waits = 0;
  std::vector<AddrPatchTarget> addr_patches;
  std::vector<SrfPatchTarget> srf_patches;
};

struct DispatchMeta {
  uint64_t static_blobs_dev_addr = 0;
  uint64_t dynamic_wd_dev_addr = 0;
  uint32_t barrier_target_all = 0;

  bool has_mme = false;
  uint32_t mme_dyn_ecb_core_addr_256 = 0;
  uint16_t mme_stat_ecb_offset_chunks = 0;
  uint16_t mme_stat_ecb_eng_offset_chunks = 0;
  bool mme_single_static_chunk = true;
  bool mme_single_dynamic_chunk = true;

  bool has_tpc = false;
  uint32_t tpc_dyn_ecb_core_addr_256 = 0;
  uint16_t tpc_stat_ecb_offset_chunks = 0;
  bool tpc_single_static_chunk = true;
  bool tpc_single_dynamic_chunk = true;
};

struct GraphExec::Impl {
  Buffer static_blobs_buf;  // HBM when static; host_shared when patchable (<50 ns hot patch)
  Buffer dynamic_wd_buf;    // hbm_shared
  Buffer ecb_buf;           // hbm_shared

  DispatchMeta dispatch{};
  size_t num_mme_ops = 0;
  size_t num_tpc_ops = 0;
  size_t num_virtual_sob_waits = 0;

  std::vector<AddrPatchTarget> addr_patches;
  std::vector<SrfPatchTarget> srf_patches;
  std::vector<uint8_t> patch_bound;  // indexed by patch_id (1-based)
};

// Shared packers used by both Graph::compile() and Stream eager dispatch (single source of truth).
PackedGraph pack_single_gemm(const GemmParams& params);
PackedGraph pack_single_tpc(const TpcKernel& kernel,
                            const std::vector<TensorDesc>& tensors,
                            const TpcLaunchParams& params);

// Low-level Stream::Impl helpers (used by Stream, Event, Device internal uploads).
void stream_wait_target(Stream& s, uint64_t target, uint64_t timeout_us);
uint64_t stream_dispatch_graph(Stream& s, const DispatchMeta& meta);

}  // namespace gaudirt
