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
#include "gaudirt/tpc_elf.hpp"

#include "hazard_engine.hpp"
#include "mme_internal.hpp"
#include "runtime_guards.hpp"
#include "hw/gaudi2_arc_eng_packets.h"
#include "hw/gaudi2_arc_sched_packets.h"
#include "hw/scal.h"

namespace gaudirt {

struct BufferAccess {
  static scal_buffer_handle_t raw(const Buffer& b) {
    return static_cast<scal_buffer_handle_t>(b.handle_);
  }
  static void set(Buffer& b, scal_buffer_handle_t h) { b.handle_ = h; }
};

struct TpcKernelAccess {
  static std::shared_ptr<Buffer> code_buf(const TpcKernel& k) {
    return k.code_buf_;
  }
};

struct StreamInternalAccess {
  static Stream create_internal(const Device& dev, StreamKind kind, uint32_t index);
};

enum class PatchSlotKind : uint8_t {
  None = 0,
  Addr = 1,
  Srf = 2,
};

using AddrPatchTarget = detail::AddrPatchTarget;
using SrfPatchTarget = detail::SrfPatchTarget;

// Private implementation of Device.
struct Device::Impl {
  int fd = -1;
  scal_handle_t scal = nullptr;
  scal_pool_handle_t pool_hbm = nullptr;
  scal_pool_handle_t pool_hbm_shared = nullptr;
  scal_pool_handle_t pool_host_shared = nullptr;
  DeviceProps props{};

  // Exclusive physical SCAL queue ownership + fault quarantine table:
  //   0: compute0, 1: compute1, 2: pdma_tx0, 3: pdma_tx1 (internal),
  //   4: pdma_rx0, 5: pdma_rx1 (internal).
  mutable detail::QueueSlotTable<6> queue_slots;

  // Resources quarantined after a failed ~Stream() drain so their device VAs
  // are never recycled to subsequent allocations while the Device remains open.
  mutable std::mutex quarantine_mu;
  mutable std::vector<Buffer> quarantined_buffers;
  mutable std::vector<std::shared_ptr<GraphExec::Impl>> quarantined_graphs;
  mutable std::vector<std::shared_ptr<Buffer>> quarantined_kernels;

  // Lazy internal DMA streams (pdma_tx1 / pdma_rx1) for Device::copy_* & kernel/graph uploads.
  // Leaves pdma_tx0 / pdma_rx0 exclusively available for user async DMA streams.
  mutable std::mutex dma_mu;
  mutable std::unique_ptr<Stream> sys_tx;
  mutable std::unique_ptr<Stream> sys_rx;

  void acquire_stream_slot(int slot, const char* name) const;
  void release_stream_slot(int slot) const noexcept;
  void fault_stream_slot(int slot) const noexcept;
  void quarantine_resources(
      Buffer ccb, Buffer ring, Buffer hbm_ring,
      std::vector<std::shared_ptr<GraphExec::Impl>> graphs,
      std::vector<std::shared_ptr<Buffer>> kernels) const noexcept;

  Buffer alloc_from_pool(scal_pool_handle_t pool, size_t bytes,
                         size_t alignment) const;
  Buffer alloc_hbm_shared(size_t bytes, size_t alignment = 256) const;
  Buffer alloc_host_shared(size_t bytes, size_t alignment = 256) const;
  Stream& get_sys_tx(const Device& dev) const;
  Stream& get_sys_rx(const Device& dev) const;
};

// Packed binary blobs + ECB dispatch metadata produced by Graph::compile() and Eager ops.
// Static descriptors are split cleanly into:
//   - immutable_blobs (base[0], HBM): ops with ZERO PatchSlots (uploaded once, never copied)
//   - patched_blobs   (base[1], CPU template -> per-launch host_shared ring snapshot):
//                     ONLY ops referencing at least one PatchSlot.
struct PackedGraph {
  std::vector<uint8_t> immutable_blobs;
  std::vector<uint8_t> patched_blobs;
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

  bool has_edma = false;
  uint32_t edma_dyn_ecb_off_256 = 0;
  uint16_t edma_stat_ecb_offset_chunks = 0;
  bool edma_single_static_chunk = true;
  bool edma_single_dynamic_chunk = true;
  size_t num_edma_ops = 0;

  size_t num_virtual_sob_waits = 0;
  std::vector<AddrPatchTarget> addr_patches;
  std::vector<SrfPatchTarget> srf_patches;
};

struct DispatchMeta {
  uint64_t immutable_blobs_dev_addr = 0;  // base[0]: HBM static descriptors (optional)
  uint64_t patched_blobs_dev_addr = 0;    // base[1]: per-launch ring snapshot (optional)
  uint64_t dynamic_wd_dev_addr = 0;       // base[2]: hbm_shared or ring dynamic WDs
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

  bool has_edma = false;
  uint32_t edma_dyn_ecb_core_addr_256 = 0;
  uint16_t edma_stat_ecb_offset_chunks = 0;
  bool edma_single_static_chunk = true;
  bool edma_single_dynamic_chunk = true;
};

struct GraphExec::Impl {
  uint64_t graph_id = 0;

  Buffer immutable_blobs_buf;  // HBM (base[0], empty if all ops are patched)
  Buffer dynamic_wd_buf;       // hbm_shared (base[2])
  Buffer ecb_buf;              // hbm_shared
  std::vector<std::shared_ptr<Buffer>> kernel_refs;  // keeps TPC .text alive until HW done

  // Host template of ONLY patched ops (base[1]); snapshotted into Stream's
  // host_shared ring on each launch() so in-flight executions remain immutable.
  std::vector<uint8_t> patched_blobs_cpu;

  DispatchMeta dispatch{};
  size_t num_mme_ops = 0;
  size_t num_tpc_ops = 0;
  size_t num_edma_ops = 0;
  size_t num_virtual_sob_waits = 0;
  size_t immutable_blob_bytes = 0;

  std::vector<AddrPatchTarget> addr_patches;
  std::vector<SrfPatchTarget> srf_patches;
  std::vector<detail::SlotOffsetBounds> addr_slot_bounds;  // indexed by patch_id (1-based)
  std::vector<PatchSlotKind> slot_kinds;   // indexed by patch_id (1-based)
  std::vector<uint8_t> patch_required;     // 1 iff referenced by at least one op
  std::vector<uint8_t> patch_bound;        // 1 iff non-zero address bound
  std::vector<uint64_t> patch_bases;       // current base address per addr PatchSlot
  std::vector<detail::UnorderedAliasPair> alias_pairs;
  mutable bool addr_dirty = true;
};

// Shared packers used by both Graph::compile() and Stream eager dispatch (single source of truth).
PackedGraph pack_single_gemm(const GemmParams& params);
PackedGraph pack_single_tpc(const TpcKernel& kernel,
                            const std::vector<TensorDesc>& tensors,
                            const TpcLaunchParams& params);
PackedGraph pack_single_edma_copy(AddrRef dst, AddrRef src, size_t bytes);
PackedGraph pack_single_edma_copy_2d(const EdmaCopy2DParams& params);

}  // namespace gaudirt
