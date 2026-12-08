// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/stream.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>

#include "internal.hpp"

namespace gaudirt {

namespace {

size_t align_up(size_t v, size_t align) {
  return (v + align - 1) & ~(align - 1);
}

[[noreturn]] void throw_rc(const char* what, int rc) {
  throw std::runtime_error(std::string(what) + " failed (rc=" +
                           std::to_string(rc) + ")");
}

void resolve_stream_slot_and_names(StreamKind kind, uint32_t index,
                                   bool allow_internal, int& slot_out,
                                   std::string& stream_name,
                                   std::string& cg_name) {
  switch (kind) {
    case StreamKind::Compute:
      if (index > 1u) {
        throw std::invalid_argument("Gaudi2 compute stream index must be 0 or 1");
      }
      slot_out = static_cast<int>(index);  // 0, 1
      stream_name = "compute" + std::to_string(index);
      cg_name = "compute_completion_queue" + std::to_string(index);
      return;
    case StreamKind::DmaH2D:
      if (index == 0u) {
        slot_out = 2;
      } else if (index == 1u && allow_internal) {
        slot_out = 3;
      } else {
        throw std::invalid_argument(
            "Public Gaudi2 DmaH2D stream only supports index 0 "
            "(index 1 is reserved for Device internal synchronous DMA)");
      }
      stream_name = "pdma_tx" + std::to_string(index);
      cg_name = "pdma_tx_completion_queue" + std::to_string(index);
      return;
    case StreamKind::DmaD2H:
      if (index == 0u) {
        slot_out = 4;
      } else if (index == 1u && allow_internal) {
        slot_out = 5;
      } else {
        throw std::invalid_argument(
            "Public Gaudi2 DmaD2H stream only supports index 0 "
            "(index 1 is reserved for Device internal synchronous DMA)");
      }
      stream_name = "pdma_rx" + std::to_string(index);
      cg_name = "pdma_rx_completion_queue" + std::to_string(index);
      return;
  }
  throw std::invalid_argument("Unknown StreamKind");
}

enum class RingKind : uint8_t {
  None = 0,
  Host = 1,
  Hbm = 2,
};

struct InflightTicket {
  RingKind ring = RingKind::None;
  size_t lo = 0;  // [lo, hi) slice inside the active ring (lo == hi == 0 if None)
  size_t hi = 0;
  uint64_t target = 0;
  std::shared_ptr<GraphExec::Impl> graph_ref;
  std::shared_ptr<Buffer> kernel_ref;
};

constexpr size_t kStreamRingBytes = 8u * 1024u * 1024u;     // 8 MiB host_shared ring (MME/TPC)
constexpr size_t kStreamHbmRingBytes = 4u * 1024u * 1024u;  // 4 MiB hbm_shared ring (EDMA)

}  // namespace

struct Stream::Impl {
  const Device& dev;
  StreamKind kind = StreamKind::Compute;
  uint32_t index = 0;
  int owned_slot = -1;
  std::string queue_name;
  std::shared_ptr<std::atomic<bool>> drain_failed =
      std::make_shared<std::atomic<bool>>(false);

  scal_stream_handle_t stream = nullptr;
  scal_comp_group_handle_t cg = nullptr;
  scal_stream_info_t stream_info{};
  scal_completion_group_infoV3_t cg_info{};

  Buffer ccb_buf;
  uint8_t* ccb_host = nullptr;
  uint32_t ccb_size = 128u * 1024u;
  uint32_t pi = 0;
  uint32_t cmd_align = 256;
  uint32_t sub_align = 2;
  uint64_t expected_target = 0;
  uint64_t completed_target = 0;

  // Lazy zero-PDMA 8 MiB host_shared ring buffer for MME/TPC eager & hot-patched ops.
  Buffer ring_buf;
  size_t ring_head = 0;

  // Lazy 4 MiB hbm_shared ring + matching pre-pinned staging buffer for EDMA eager &
  // hot-patched EDMA graphs (Gaudi2 hardware blocks EDMA QMANs from accessing PCIe).
  Buffer hbm_ring_buf;
  HostBuffer hbm_stage_buf;
  size_t hbm_ring_head = 0;

  std::deque<InflightTicket> inflight_tickets;

  // Active capture Graph when inside begin_capture() .. end_capture().
  std::unique_ptr<Graph> capture_graph;

  Impl(const Device& d, StreamKind k, uint32_t idx)
      : dev(d), kind(k), index(idx) {}

  ~Impl() noexcept {
    // Only release in-flight device buffers and the physical SCAL queue slot
    // after a verified clean drain. If draining fails (timeout or driver error),
    // quarantine all still-in-flight resources and permanently fault the queue
    // slot so neither device UAF nor unsafe queue reuse can happen.
    const bool has_pending = (cg != nullptr && expected_target > completed_target);
    detail::finalize_stream_drain(
        has_pending, queue_name.c_str(),
        [&]() { wait_target(expected_target); },
        [&]() noexcept {
          inflight_tickets.clear();
          ring_buf.reset();
          hbm_ring_buf.reset();
          hbm_stage_buf.reset();
          ccb_buf.reset();
          if (owned_slot >= 0) {
            dev.impl().release_stream_slot(owned_slot);
            owned_slot = -1;
          }
        },
        [&]() noexcept {
          if (drain_failed) {
            drain_failed->store(true, std::memory_order_release);
          }
          if (owned_slot >= 0) {
            dev.impl().fault_stream_slot(owned_slot);
            owned_slot = -1;
          }
          try {
            std::vector<std::shared_ptr<GraphExec::Impl>> graphs;
            std::vector<std::shared_ptr<Buffer>> kernels;
            graphs.reserve(inflight_tickets.size());
            kernels.reserve(inflight_tickets.size());
            for (auto& t : inflight_tickets) {
              if (t.graph_ref) graphs.push_back(std::move(t.graph_ref));
              if (t.kernel_ref) kernels.push_back(std::move(t.kernel_ref));
            }
            inflight_tickets.clear();
            hbm_stage_buf.reset();
            dev.impl().quarantine_resources(
                std::move(ccb_buf), std::move(ring_buf), std::move(hbm_ring_buf),
                std::move(graphs), std::move(kernels));
          } catch (...) {
          }
        });
  }

  void write_nop_padding(size_t pad_bytes) {
    if (pad_bytes == 0) return;
    if (pad_bytes % 4 != 0) {
      throw std::runtime_error("CCB NOP padding must be 4-byte aligned");
    }
    const uint32_t off = pi & (ccb_size - 1);
    sched_arc_cmd_nop_t nop{};
    nop.opcode = SCHED_COMPUTE_ARC_CMD_NOP;
    nop.padding_count = static_cast<uint32_t>((pad_bytes / 4) - 1);
    std::memcpy(ccb_host + off, &nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
      std::memset(ccb_host + off + sizeof(nop), 0, pad_bytes - sizeof(nop));
    }
    pi += static_cast<uint32_t>(pad_bytes);
  }

  void push_cmd(const void* cmd, size_t bytes) {
    if (bytes == 0 || bytes % 4 != 0 || bytes > cmd_align) {
      throw std::invalid_argument("Invalid CCB command size");
    }
    const uint32_t in_chunk = pi & (cmd_align - 1);
    if (in_chunk != 0 && in_chunk + bytes > cmd_align) {
      write_nop_padding(cmd_align - in_chunk);
    }
    const uint32_t off = pi & (ccb_size - 1);
    std::memcpy(ccb_host + off, cmd, bytes);
    pi += static_cast<uint32_t>(bytes);
  }

  void submit() {
    std::atomic_thread_fence(std::memory_order_release);
    const int rc = scal_stream_submit(stream, pi, sub_align);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_stream_submit", rc);
    }
  }

  void wait_target(uint64_t target, uint64_t timeout_us = 10'000'000ULL) {
    if (target <= completed_target) return;
    const int rc = scal_completion_group_wait(cg, target, timeout_us);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_completion_group_wait", rc);
    }
    completed_target = target;
    while (!inflight_tickets.empty() &&
           inflight_tickets.front().target <= completed_target) {
      inflight_tickets.pop_front();
    }
  }

  uint64_t bump_target(uint64_t delta = 1) {
    const uint64_t cg_cap =
        cg_info.sos_num > 2 ? static_cast<uint64_t>(cg_info.sos_num - 2) : 1ull;
    const uint64_t max_inflight = cg_cap > 32 ? 32ull : cg_cap;
    if (expected_target + delta - completed_target > max_inflight) {
      const uint64_t drain_to =
          expected_target + delta - (max_inflight / 2 ? max_inflight / 2 : 1);
      wait_target(drain_to);
    }
    expected_target += delta;
    const int rc = scal_completion_group_set_expected_ctr(cg, expected_target);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_completion_group_set_expected_ctr", rc);
    }
    return expected_target;
  }

  std::pair<size_t, size_t> reserve_ring_slice_impl(RingKind rk, size_t& head,
                                                    size_t capacity, size_t bytes,
                                                    const char* err_msg) {
    if (bytes > capacity) {
      throw std::runtime_error(err_msg);
    }
    if (head + bytes > capacity) {
      head = 0;
    }
    const size_t lo = head;
    const size_t hi = lo + bytes;

    // Backpressure wait ONLY if any active ticket on the same ring overlaps [lo, hi).
    uint64_t need_target = 0;
    for (const auto& t : inflight_tickets) {
      if (t.ring == rk && t.lo < t.hi && t.lo < hi && lo < t.hi) {
        need_target = std::max(need_target, t.target);
      }
    }
    if (need_target > completed_target) {
      wait_target(need_target);
    }
    return {lo, hi};
  }

  std::pair<size_t, size_t> reserve_ring_slice(size_t bytes) {
    if (!ring_buf) {
      ring_buf = dev.impl().alloc_host_shared(kStreamRingBytes, 256);
      ring_head = 0;
    }
    return reserve_ring_slice_impl(
        RingKind::Host, ring_head, kStreamRingBytes, bytes,
        "Payload exceeds 8 MiB Stream host_shared ring buffer");
  }

  std::pair<size_t, size_t> reserve_hbm_ring_slice(size_t bytes) {
    if (!hbm_ring_buf) {
      hbm_ring_buf = dev.impl().alloc_hbm_shared(kStreamHbmRingBytes, 256);
      hbm_stage_buf = dev.alloc_host_pinned(kStreamHbmRingBytes);
      hbm_ring_head = 0;
    }
    return reserve_ring_slice_impl(
        RingKind::Hbm, hbm_ring_head, kStreamHbmRingBytes, bytes,
        "Payload exceeds 4 MiB Stream hbm_shared ring buffer");
  }

  void upload_hbm_ring_slice(size_t lo, size_t bytes) {
    std::atomic_thread_fence(std::memory_order_release);
    std::lock_guard<std::mutex> lk(dev.impl().dma_mu);
    Stream& tx = dev.impl().get_sys_tx(dev);
    tx.copy_h2d(hbm_ring_buf.dev_addr + lo, hbm_stage_buf.dev_addr + lo, bytes);
    tx.sync();
  }

  uint64_t dispatch(const DispatchMeta& meta) {
    if (!meta.has_mme && !meta.has_tpc && !meta.has_edma) {
      throw std::invalid_argument("DispatchMeta has no MME, TPC, or EDMA ops");
    }
    if (meta.dynamic_wd_dev_addr == 0 ||
        (meta.immutable_blobs_dev_addr == 0 && meta.patched_blobs_dev_addr == 0)) {
      throw std::invalid_argument("DispatchMeta missing required recipe base addresses");
    }

    struct alignas(4) UpdateBase2Cmd {
      sched_arc_cmd_update_recipe_base_v2_t hdr;
      uint64_t addrs[2];
    } __attribute__((packed));
    struct alignas(4) UpdateBase3Cmd {
      sched_arc_cmd_update_recipe_base_v2_t hdr;
      uint64_t addrs[3];
    } __attribute__((packed));
    static_assert(sizeof(UpdateBase2Cmd) == 24, "Unexpected UpdateBase2Cmd size");
    static_assert(sizeof(UpdateBase3Cmd) == 32, "Unexpected UpdateBase3Cmd size");

    uint32_t ng = 0;
    uint8_t groups[4]{};
    if (meta.has_mme)  groups[ng++] = SCAL_MME_COMPUTE_GROUP;
    if (meta.has_tpc)  groups[ng++] = SCAL_TPC_COMPUTE_GROUP;
    if (meta.has_edma) groups[ng++] = SCAL_EDMA_COMPUTE_GROUP;

    if (meta.immutable_blobs_dev_addr != 0 && meta.patched_blobs_dev_addr != 0) {
      if ((meta.immutable_blobs_dev_addr >> 32) !=
          (meta.patched_blobs_dev_addr >> 32)) {
        throw std::logic_error(
            "Gaudi2 static CQ requires base[0] and base[1] to share upper 32 bits");
      }
      UpdateBase3Cmd upd{};
      upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
      upd.hdr.num_recipe_addrs = 3;
      upd.hdr.recipe_base_index0 = 0;  // host_shared immutable descriptors
      upd.hdr.recipe_base_index1 = 1;  // host_shared ring patched snapshot
      upd.hdr.recipe_base_index2 = 2;  // hbm_shared dynamic WDs
      upd.hdr.num_engine_group_type = ng;
      for (uint32_t i = 0; i < ng; ++i) upd.hdr.engine_group_type[i] = groups[i];
      upd.addrs[0] = meta.immutable_blobs_dev_addr;
      upd.addrs[1] = meta.patched_blobs_dev_addr;
      upd.addrs[2] = meta.dynamic_wd_dev_addr;
      push_cmd(&upd, sizeof(upd));
    } else {
      // Pure static (base[0]=HBM) OR all-patched (base[0]=ring snapshot):
      // always program base[0] so Engine ARC updates both CQ_PTR_HI and CQ_PTR_LO.
      UpdateBase2Cmd upd{};
      upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
      upd.hdr.num_recipe_addrs = 2;
      upd.hdr.recipe_base_index0 = 0;
      upd.hdr.recipe_base_index1 = 2;
      upd.hdr.num_engine_group_type = ng;
      for (uint32_t i = 0; i < ng; ++i) upd.hdr.engine_group_type[i] = groups[i];
      upd.addrs[0] = (meta.immutable_blobs_dev_addr != 0)
                         ? meta.immutable_blobs_dev_addr
                         : meta.patched_blobs_dev_addr;
      upd.addrs[1] = meta.dynamic_wd_dev_addr;
      push_cmd(&upd, sizeof(upd));
    }

    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = cg_info.index_in_scheduler;
    ab.target_value = meta.barrier_target_all + cg_info.force_order_inc_value;
    ab.allocate_so_set = 1;
    ab.rel_so_set = 1;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&ab, sizeof(ab));

    if (meta.has_mme) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = index;
      disp.use_gc_nop = 0;
      disp.engine_group_type = SCAL_MME_COMPUTE_GROUP;
      disp.single_static_chunk = meta.mme_single_static_chunk ? 1u : 0u;
      disp.single_dynamic_chunk = meta.mme_single_dynamic_chunk ? 1u : 0u;
      disp.static_ecb_list_offset = meta.mme_stat_ecb_offset_chunks;
      disp.static_ecb_list_eng_offset = meta.mme_stat_ecb_eng_offset_chunks;
      disp.dynamic_ecb_list_addr_256 = meta.mme_dyn_ecb_core_addr_256;
      push_cmd(&disp, sizeof(disp));
    }
    if (meta.has_tpc) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = index;
      disp.use_gc_nop = 0;
      disp.engine_group_type = SCAL_TPC_COMPUTE_GROUP;
      disp.single_static_chunk = meta.tpc_single_static_chunk ? 1u : 0u;
      disp.single_dynamic_chunk = meta.tpc_single_dynamic_chunk ? 1u : 0u;
      disp.static_ecb_list_offset = meta.tpc_stat_ecb_offset_chunks;
      disp.static_ecb_list_eng_offset = 0;
      disp.dynamic_ecb_list_addr_256 = meta.tpc_dyn_ecb_core_addr_256;
      push_cmd(&disp, sizeof(disp));
    }
    if (meta.has_edma) {
      sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
      disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
      disp.cmpt_stream_index = index;
      disp.use_gc_nop = 0;
      disp.engine_group_type = SCAL_EDMA_COMPUTE_GROUP;
      disp.single_static_chunk = meta.edma_single_static_chunk ? 1u : 0u;
      disp.single_dynamic_chunk = meta.edma_single_dynamic_chunk ? 1u : 0u;
      disp.static_ecb_list_offset = meta.edma_stat_ecb_offset_chunks;
      disp.static_ecb_list_eng_offset = 0;
      disp.dynamic_ecb_list_addr_256 = meta.edma_dyn_ecb_core_addr_256;
      push_cmd(&disp, sizeof(disp));
    }

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&db, sizeof(db));

    const uint64_t target = bump_target(1);
    submit();
    return target;
  }

  // Eager execution: zero-PDMA host_shared ring for MME/TPC, or hbm_shared ring
  // for EDMA (Gaudi2 blocks EDMA QMANs from accessing Host PCIe memory).
  void dispatch_eager(const PackedGraph& packed,
                      std::shared_ptr<Buffer> kernel_ref) {
    const size_t stat_sz =
        align_up(std::max<size_t>(packed.immutable_blobs.size(), 256), 256);
    const size_t wd_sz =
        align_up(std::max<size_t>(packed.dynamic_wds.size(), 256), 256);
    const size_t ecb_sz = align_up(packed.ecb.size(), 256);
    const size_t total = stat_sz + wd_sz + ecb_sz;

    const bool use_hbm_ring = packed.has_edma;
    const auto [lo, hi] = use_hbm_ring ? reserve_hbm_ring_slice(total)
                                       : reserve_ring_slice(total);

    auto* dst = static_cast<uint8_t*>(
                    use_hbm_ring ? hbm_stage_buf.host_ptr : ring_buf.host_ptr) +
                lo;
    std::memcpy(dst, packed.immutable_blobs.data(), packed.immutable_blobs.size());
    std::memcpy(dst + stat_sz, packed.dynamic_wds.data(), packed.dynamic_wds.size());
    std::memcpy(dst + stat_sz + wd_sz, packed.ecb.data(), packed.ecb.size());
    if (use_hbm_ring) {
      upload_hbm_ring_slice(lo, total);
    } else {
      std::atomic_thread_fence(std::memory_order_release);
    }

    const Buffer& active_ring = use_hbm_ring ? hbm_ring_buf : ring_buf;
    DispatchMeta meta{};
    meta.immutable_blobs_dev_addr = active_ring.dev_addr + lo;
    meta.patched_blobs_dev_addr = 0ull;
    meta.dynamic_wd_dev_addr = active_ring.dev_addr + lo + stat_sz;
    meta.barrier_target_all = dev.props().barrier_target_all;

    const uint32_t ecb_core_256 =
        static_cast<uint32_t>((active_ring.core_addr + lo + stat_sz + wd_sz) >> 8);
    meta.has_mme = packed.has_mme;
    if (packed.has_mme) {
      meta.mme_dyn_ecb_core_addr_256 = ecb_core_256 + packed.mme_dyn_ecb_off_256;
      meta.mme_stat_ecb_offset_chunks = packed.mme_stat_ecb_offset_chunks;
      meta.mme_stat_ecb_eng_offset_chunks = packed.mme_stat_ecb_eng_offset_chunks;
      meta.mme_single_static_chunk = packed.mme_single_static_chunk;
      meta.mme_single_dynamic_chunk = packed.mme_single_dynamic_chunk;
    }
    meta.has_tpc = packed.has_tpc;
    if (packed.has_tpc) {
      meta.tpc_dyn_ecb_core_addr_256 = ecb_core_256 + packed.tpc_dyn_ecb_off_256;
      meta.tpc_stat_ecb_offset_chunks = packed.tpc_stat_ecb_offset_chunks;
      meta.tpc_single_static_chunk = packed.tpc_single_static_chunk;
      meta.tpc_single_dynamic_chunk = packed.tpc_single_dynamic_chunk;
    }
    meta.has_edma = packed.has_edma;
    if (packed.has_edma) {
      meta.edma_dyn_ecb_core_addr_256 = ecb_core_256 + packed.edma_dyn_ecb_off_256;
      meta.edma_stat_ecb_offset_chunks = packed.edma_stat_ecb_offset_chunks;
      meta.edma_single_static_chunk = packed.edma_single_static_chunk;
      meta.edma_single_dynamic_chunk = packed.edma_single_dynamic_chunk;
    }

    const uint64_t target = dispatch(meta);
    inflight_tickets.push_back(InflightTicket{
        use_hbm_ring ? RingKind::Hbm : RingKind::Host,
        lo, hi, target, {}, std::move(kernel_ref)});
    if (use_hbm_ring) {
      hbm_ring_head = hi;
    } else {
      ring_head = hi;
    }
  }

  uint64_t submit_pdma(uint64_t src_addr, uint64_t dst_addr, size_t bytes,
                       sched_arc_pdma_dir_t dir, uint8_t engine_group,
                       bool is_memset) {
    if (bytes > UINT32_MAX) {
      throw std::invalid_argument("Single PDMA transfer exceeds 4 GiB limit");
    }
    struct alignas(4) SinglePdmaCmd {
      sched_arc_cmd_pdma_batch_transfer_t hdr;
      sched_arc_pdma_commands_params_t param;
    } __attribute__((packed));
    static_assert(sizeof(SinglePdmaCmd) == 36, "Unexpected PDMA command size");

    SinglePdmaCmd cmd{};
    cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    cmd.hdr.engine_group_type = engine_group;
    cmd.hdr.watch_dog_sig_value = 1;
    cmd.hdr.signal_to_cg = 1;
    cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(dir) & 0x3u;
    cmd.hdr.batch_count = 1;
    cmd.hdr.memset = is_memset ? 1u : 0u;
    cmd.hdr.pay_addr = cg_info.index_in_scheduler;

    cmd.param.transfer_size = static_cast<uint32_t>(bytes);
    cmd.param.src_addr = src_addr;
    cmd.param.dst_addr = dst_addr;

    push_cmd(&cmd, sizeof(cmd));
    const uint64_t target = bump_target(1);
    submit();
    return target;
  }
};

namespace {

std::shared_ptr<Stream::Impl> create_stream_impl(const Device& dev,
                                                 StreamKind kind,
                                                 uint32_t index,
                                                 bool allow_internal) {
  int slot = -1;
  std::string stream_name, cg_name;
  resolve_stream_slot_and_names(kind, index, allow_internal, slot, stream_name,
                                cg_name);

  auto impl = std::make_shared<Stream::Impl>(dev, kind, index);
  dev.impl().acquire_stream_slot(slot, stream_name.c_str());
  impl->owned_slot = slot;
  impl->queue_name = stream_name;

  int rc = scal_get_stream_handle_by_name(dev.impl().scal, stream_name.c_str(),
                                          &impl->stream);
  if (rc != SCAL_SUCCESS || !impl->stream) {
    throw_rc(("scal_get_stream_handle_by_name(" + stream_name + ")").c_str(), rc);
  }

  rc = scal_get_completion_group_handle_by_name(dev.impl().scal, cg_name.c_str(),
                                                &impl->cg);
  if (rc != SCAL_SUCCESS || !impl->cg) {
    throw_rc(("scal_get_completion_group_handle_by_name(" + cg_name + ")").c_str(), rc);
  }

  rc = scal_completion_group_get_infoV3(impl->cg, &impl->cg_info);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_completion_group_get_infoV3", rc);
  }

  impl->ccb_buf = dev.impl().alloc_host_shared(impl->ccb_size, 4096);
  impl->ccb_host = static_cast<uint8_t*>(impl->ccb_buf.host_ptr);
  std::memset(impl->ccb_host, 0, impl->ccb_size);

  rc = scal_stream_set_commands_buffer(
      impl->stream, BufferAccess::raw(impl->ccb_buf));
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_set_commands_buffer", rc);
  }

  rc = scal_stream_set_priority(impl->stream, SCAL_HIGH_PRIORITY_STREAM);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_set_priority", rc);
  }

  rc = scal_stream_get_info(impl->stream, &impl->stream_info);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_get_info", rc);
  }

  impl->pi = impl->stream_info.current_pi;
  impl->cmd_align =
      impl->stream_info.command_alignment ? impl->stream_info.command_alignment : 256u;
  impl->sub_align =
      impl->stream_info.submission_alignment ? impl->stream_info.submission_alignment : 2u;

  uint64_t cur = 0;
  if (scal_completion_group_get_expected_ctr(impl->cg, &cur) == SCAL_SUCCESS) {
    impl->expected_target = cur;
  } else {
    impl->expected_target = impl->cg_info.current_value;
  }
  impl->completed_target = impl->cg_info.current_value;

  // Prime fresh compute streams with one empty barrier so B2B SO-set state is synchronized.
  if (kind == StreamKind::Compute && impl->expected_target == 0) {
    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = impl->cg_info.index_in_scheduler;
    ab.target_value =
        dev.props().barrier_target_all + impl->cg_info.force_order_inc_value;
    ab.allocate_so_set = 0;
    ab.rel_so_set = 0;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    impl->push_cmd(&ab, sizeof(ab));

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    impl->push_cmd(&db, sizeof(db));

    const uint64_t prime_target = impl->bump_target(1);
    impl->submit();
    impl->wait_target(prime_target);
  }
  return impl;
}

Stream::Impl& require_live(const std::shared_ptr<Stream::Impl>& p) {
  if (!p) {
    throw std::logic_error("Operation on moved-from Stream");
  }
  return *p;
}

}  // namespace

Stream StreamInternalAccess::create_internal(const Device& dev, StreamKind kind,
                                             uint32_t index) {
  return Stream(create_stream_impl(dev, kind, index, /*allow_internal=*/true));
}

// -----------------------------------------------------------------------------
// Event (Move-safe weak reference to Stream::Impl)
// -----------------------------------------------------------------------------
void Event::sync(uint64_t timeout_us) const {
  if (!valid_ || target_ == 0) return;
  if (auto sp = impl_.lock()) {
    sp->wait_target(target_, timeout_us);
    return;
  }
  if (drain_failed_ && drain_failed_->load(std::memory_order_acquire)) {
    throw std::runtime_error(
        "Event::sync() failed: originating Stream failed to drain during destruction");
  }
  // Otherwise, the originating Stream was cleanly destroyed after draining all work.
}

// -----------------------------------------------------------------------------
// Stream
// -----------------------------------------------------------------------------
Stream::Stream(const Device& dev, StreamKind kind, uint32_t index)
    : impl_(create_stream_impl(dev, kind, index, /*allow_internal=*/false)) {}

Stream::Stream(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
Stream::~Stream() = default;
Stream::Stream(Stream&&) noexcept = default;
Stream& Stream::operator=(Stream&&) noexcept = default;

StreamKind Stream::kind() const { return require_live(impl_).kind; }

bool Stream::is_capturing() const {
  return require_live(impl_).capture_graph != nullptr;
}

void Stream::begin_capture() {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("Stream capture is only supported on Compute streams");
  }
  if (s.capture_graph) {
    throw std::logic_error("Stream is already capturing");
  }
  s.capture_graph = std::make_unique<Graph>();
}

AddrRef Stream::param_addr(uint64_t initial_addr) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_addr() requires active begin_capture()");
  }
  return s.capture_graph->param_addr(initial_addr);
}

SrfArg Stream::param_srf(uint32_t initial_val) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_srf() requires active begin_capture()");
  }
  return s.capture_graph->param_srf(initial_val);
}

SrfArg Stream::param_srf_f32(float initial_val) {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::param_srf_f32() requires active begin_capture()");
  }
  return s.capture_graph->param_srf_f32(initial_val);
}

GraphExec Stream::end_capture() {
  auto& s = require_live(impl_);
  if (!s.capture_graph) {
    throw std::logic_error("Stream::end_capture() called without begin_capture()");
  }
  auto g = std::move(s.capture_graph);
  return g->compile(s.dev);
}

void Stream::gemm(const GemmParams& params) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("gemm() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_gemm(params);
    return;
  }
  s.dispatch_eager(pack_single_gemm(params), {});
}

void Stream::tpc(const TpcKernel& kernel,
                 const std::vector<TensorDesc>& tensors,
                 const TpcLaunchParams& params) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("tpc() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_tpc(kernel, tensors, params);
    return;
  }
  s.dispatch_eager(pack_single_tpc(kernel, tensors, params),
                   TpcKernelAccess::code_buf(kernel));
}

void Stream::edma_copy(AddrRef dst, AddrRef src, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("edma_copy() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_edma_copy(dst, src, bytes);
    return;
  }
  s.dispatch_eager(pack_single_edma_copy(dst, src, bytes), {});
}

void Stream::edma_copy_2d(const EdmaCopy2DParams& params) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("edma_copy_2d() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->add_edma_copy_2d(params);
    return;
  }
  s.dispatch_eager(pack_single_edma_copy_2d(params), {});
}

void Stream::barrier() {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("barrier() requires a Compute stream");
  }
  if (s.capture_graph) {
    s.capture_graph->barrier();
  }
  // In Eager mode, each op completes with a force_order completion-group barrier,
  // so sequential ops on the same stream are already strictly FIFO-ordered.
}

void Stream::launch(const GraphExec& exec) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("launch() requires a Compute stream");
  }
  if (s.capture_graph) {
    throw std::logic_error("Cannot launch a compiled GraphExec while capturing");
  }
  if (!exec) {
    throw std::invalid_argument("Cannot launch an empty GraphExec");
  }

  auto exec_sp = exec.shared_impl();
  const auto& ex = *exec_sp;

  // 1. Only PatchSlots actually referenced by an op must be bound before launch.
  for (size_t pid = 1; pid < ex.patch_required.size(); ++pid) {
    if (ex.patch_required[pid] && !ex.patch_bound[pid]) {
      throw std::logic_error(
          "GraphExec::launch() called before binding PatchSlot " +
          std::to_string(pid) + " via set_addr()");
    }
  }

  // 2. Validate exact unordered cross-domain alias pairs once whenever bound
  //    addresses changed (allows swapping two slots without false intermediate
  //    rejection; zero scan cost when only set_srf() changed or replaying).
  if (ex.addr_dirty) {
    detail::HazardEngine::validate_runtime_aliases(ex.alias_pairs, ex.patch_bases);
    ex.addr_dirty = false;
  }

  // 3. Snapshot ONLY patched ops (base[1]) into this Stream's ring so back-to-back
  //    launches with different parameters never race in-flight HW. Graphs containing
  //    EDMA use the hbm_shared ring (Gaudi2 blocks EDMA QMAN access to Host PCIe);
  //    MME/TPC graphs use the zero-PDMA host_shared ring.
  if (!ex.patched_blobs_cpu.empty()) {
    const size_t snap_sz =
        align_up(std::max<size_t>(ex.patched_blobs_cpu.size(), 256), 256);
    const bool use_hbm_ring = ex.dispatch.has_edma;
    const auto [lo, hi] = use_hbm_ring ? s.reserve_hbm_ring_slice(snap_sz)
                                       : s.reserve_ring_slice(snap_sz);

    auto* dst = static_cast<uint8_t*>(
                    use_hbm_ring ? s.hbm_stage_buf.host_ptr : s.ring_buf.host_ptr) +
                lo;
    std::memcpy(dst, ex.patched_blobs_cpu.data(), ex.patched_blobs_cpu.size());
    if (use_hbm_ring) {
      s.upload_hbm_ring_slice(lo, snap_sz);
    } else {
      std::atomic_thread_fence(std::memory_order_release);
    }

    DispatchMeta meta = ex.dispatch;
    meta.patched_blobs_dev_addr =
        (use_hbm_ring ? s.hbm_ring_buf.dev_addr : s.ring_buf.dev_addr) + lo;
    const uint64_t target = s.dispatch(meta);
    s.inflight_tickets.push_back(InflightTicket{
        use_hbm_ring ? RingKind::Hbm : RingKind::Host,
        lo, hi, target, std::move(exec_sp), {}});
    if (use_hbm_ring) {
      s.hbm_ring_head = hi;
    } else {
      s.ring_head = hi;
    }
  } else {
    // Pure static graph: zero ring copy, still retain GraphExec::Impl until done.
    const uint64_t target = s.dispatch(ex.dispatch);
    s.inflight_tickets.push_back(
        InflightTicket{RingKind::None, 0, 0, target, std::move(exec_sp), {}});
  }
}

void Stream::copy_h2d(uint64_t dst_dev, uint64_t src_host_dev_va, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_h2d() requires a StreamKind::DmaH2D stream");
  }
  s.submit_pdma(src_host_dev_va, dst_dev, bytes,
                PDMA_DIR_HOST2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/false);
}

void Stream::copy_d2h(uint64_t dst_host_dev_va, uint64_t src_dev, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaD2H) {
    throw std::logic_error("copy_d2h() requires a StreamKind::DmaD2H stream");
  }
  s.submit_pdma(src_dev, dst_host_dev_va, bytes,
                PDMA_DIR_DEV2HOST, SCAL_PDMA_RX_GROUP, /*is_memset=*/false);
}

void Stream::copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_d2d() requires a StreamKind::DmaH2D stream");
  }
  // PDMA H2D/D2D transfers do not carry an intra-engine RAW barrier between
  // consecutive PDMA_BATCH_TRANSFER commands; drain prior writes on this stream
  // so chained H2D -> D2D -> D2D maintains strict CUDA-like FIFO semantics.
  if (s.expected_target > s.completed_target) {
    sync();
  }
  s.submit_pdma(src_dev, dst_dev, bytes,
                PDMA_DIR_DEV2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/false);
}

void Stream::memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::DmaH2D) {
    throw std::logic_error("memset_u32() requires a StreamKind::DmaH2D stream");
  }
  // Gaudi2 PDMA memset replicates the full 64-bit src_addr payload across 8B beats.
  const uint64_t pattern64 =
      (static_cast<uint64_t>(value) << 32) | static_cast<uint64_t>(value);
  s.submit_pdma(pattern64, dst_dev, bytes,
                PDMA_DIR_DEV2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/true);
}

Event Stream::record() {
  auto& s = require_live(impl_);
  if (s.capture_graph) {
    throw std::logic_error("Cannot record an Event while capturing a Graph");
  }
  return Event(impl_, s.drain_failed, s.expected_target);
}

void Stream::wait(const Event& ev) {
  auto& self = require_live(impl_);
  if (!ev.valid() || ev.target_ == 0) return;
  auto src = ev.impl_.lock();
  if (!src) {
    if (ev.drain_failed_ && ev.drain_failed_->load(std::memory_order_acquire)) {
      throw std::runtime_error(
          "Stream::wait() failed: producer Stream failed to drain during destruction");
    }
    return;
  }
  if (src.get() == &self) return;
  if (self.capture_graph) {
    throw std::logic_error("Cannot wait on an external Event while capturing");
  }
  // Stage 1 explicit contract: cross-stream wait blocks host until producer completes.
  src->wait_target(ev.target_, 10'000'000ULL);
}

void Stream::sync(uint64_t timeout_us) {
  auto& s = require_live(impl_);
  if (s.expected_target > 0) {
    s.wait_target(s.expected_target, timeout_us);
  }
}

}  // namespace gaudirt
