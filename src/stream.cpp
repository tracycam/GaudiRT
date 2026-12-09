// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/stream.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

constexpr size_t kStreamRingBytes = 8u * 1024u * 1024u;     // 8 MiB host_shared ring (MME/TPC)
constexpr size_t kStreamHbmRingBytes = 4u * 1024u * 1024u;  // 4 MiB hbm_shared ring (EDMA)

static_assert(std::is_nothrow_move_assignable_v<std::vector<InflightTicket>>,
              "Moving in-flight tickets into QuarantineSlot must be noexcept");
static_assert(std::is_nothrow_move_assignable_v<Buffer>,
              "Moving Buffer into QuarantineSlot must be noexcept");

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

  // Non-owning view into Device::Impl::physical_queues[owned_slot].ccb_buf.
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

  // Contiguous ticket list (pre-reserved to 64; moving into QuarantineSlot is noexcept & 0-alloc).
  std::vector<InflightTicket> inflight_tickets;

  // Pre-allocated single-node quarantine slot so drain-failure quarantine never allocates.
  detail::QuarantineSlot<QuarantinedStream> quarantine_slot;

  // Active capture Graph when inside begin_capture() .. end_capture().
  std::unique_ptr<Graph> capture_graph;

  Impl(const Device& d, StreamKind k, uint32_t idx)
      : dev(d), kind(k), index(idx) {
    inflight_tickets.reserve(64);
  }

  ~Impl() noexcept {
    // Only release in-flight device buffers and the physical SCAL queue slot
    // after a verified clean drain. If draining fails (timeout or driver error),
    // splice all still-in-flight resources into the pre-allocated QuarantineSlot
    // (zero heap allocations, strictly noexcept) and fault the queue slot.
    const bool has_pending = (cg != nullptr && expected_target > completed_target);
    detail::finalize_stream_drain(
        has_pending, queue_name.c_str(),
        [&]() { wait_target(expected_target); },
        [&]() noexcept {
          inflight_tickets.clear();
          ring_buf.reset();
          hbm_ring_buf.reset();
          hbm_stage_buf.reset();
          if (owned_slot >= 0) {
            auto& pq = dev.impl().physical_queues[static_cast<size_t>(owned_slot)];
            if (pq.initialized) {
              pq.pi = pi;
              pq.expected_target = expected_target;
              pq.completed_target = completed_target;
            }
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
          hbm_stage_buf.reset();
          auto& q = quarantine_slot.bundle();
          q.ring = std::move(ring_buf);
          q.hbm_ring = std::move(hbm_ring_buf);
          q.tickets = std::move(inflight_tickets);
          dev.impl().quarantine_stream(quarantine_slot);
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

  void mark_completed(uint64_t target) {
    if (target <= completed_target) return;
    completed_target = target;
    auto it = inflight_tickets.begin();
    while (it != inflight_tickets.end() && it->target <= completed_target) {
      ++it;
    }
    if (it != inflight_tickets.begin()) {
      inflight_tickets.erase(inflight_tickets.begin(), it);
    }
  }

  void wait_target(uint64_t target, uint64_t timeout_us = 10'000'000ULL) {
    if (target <= completed_target) return;
    const int rc = scal_completion_group_wait(cg, target, timeout_us);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_completion_group_wait", rc);
    }
    mark_completed(target);
  }

  bool poll_target(uint64_t target) {
    if (target <= completed_target) return true;
    const int rc = scal_completion_group_wait(cg, target, /*timeout=*/0);
    if (rc == SCAL_SUCCESS) {
      mark_completed(target);
      return true;
    }
    if (rc == SCAL_TIMED_OUT) {
      return false;
    }
    throw_rc("scal_completion_group_wait(poll)", rc);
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

  std::pair<size_t, size_t> reserve_ring_slice_impl(bool is_hbm, size_t& head,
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
      const size_t t_lo = is_hbm ? t.hbm_lo : t.host_lo;
      const size_t t_hi = is_hbm ? t.hbm_hi : t.host_hi;
      if (t_lo < t_hi && t_lo < hi && lo < t_hi) {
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
        /*is_hbm=*/false, ring_head, kStreamRingBytes, bytes,
        "Payload exceeds 8 MiB Stream host_shared ring buffer");
  }

  std::pair<size_t, size_t> reserve_hbm_ring_slice(size_t bytes) {
    if (!hbm_ring_buf || !hbm_stage_buf) {
      detail::ensure_pair_initialized(
          hbm_ring_buf, hbm_stage_buf,
          [&]() { return dev.impl().alloc_hbm_shared(kStreamHbmRingBytes, 256); },
          [&]() { return dev.alloc_host_pinned(kStreamHbmRingBytes); });
      hbm_ring_head = 0;
    }
    return reserve_ring_slice_impl(
        /*is_hbm=*/true, hbm_ring_head, kStreamHbmRingBytes, bytes,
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
    if (meta.dynamic_wd_dev_addr == 0) {
      throw std::invalid_argument("DispatchMeta missing dynamic WD base address");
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

    auto emit_update_base = [&](uint64_t imm_addr, uint64_t pat_addr,
                                const uint8_t* groups, uint32_t ng) {
      if (imm_addr == 0 && pat_addr == 0) {
        throw std::invalid_argument("DispatchMeta missing static recipe base address");
      }
      if (imm_addr != 0 && pat_addr != 0) {
        if ((imm_addr >> 32) != (pat_addr >> 32)) {
          throw std::logic_error(
              "Gaudi2 static CQ requires base[0] and base[1] to share upper 32 bits");
        }
        UpdateBase3Cmd upd{};
        upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        upd.hdr.num_recipe_addrs = 3;
        upd.hdr.recipe_base_index0 = 0;
        upd.hdr.recipe_base_index1 = 1;
        upd.hdr.recipe_base_index2 = 2;
        upd.hdr.num_engine_group_type = ng;
        for (uint32_t i = 0; i < ng; ++i) upd.hdr.engine_group_type[i] = groups[i];
        upd.addrs[0] = imm_addr;
        upd.addrs[1] = pat_addr;
        upd.addrs[2] = meta.dynamic_wd_dev_addr;
        push_cmd(&upd, sizeof(upd));
      } else {
        // Pure static OR all-patched for this engine group: always program base[0]
        // so Engine ARC updates both CQ_PTR_HI and CQ_PTR_LO.
        UpdateBase2Cmd upd{};
        upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        upd.hdr.num_recipe_addrs = 2;
        upd.hdr.recipe_base_index0 = 0;
        upd.hdr.recipe_base_index1 = 2;
        upd.hdr.num_engine_group_type = ng;
        for (uint32_t i = 0; i < ng; ++i) upd.hdr.engine_group_type[i] = groups[i];
        upd.addrs[0] = (imm_addr != 0) ? imm_addr : pat_addr;
        upd.addrs[1] = meta.dynamic_wd_dev_addr;
        push_cmd(&upd, sizeof(upd));
      }
    };

    // Program MME/TPC and EDMA recipe bases per engine group so immutable HBM
    // EDMA descriptors never force dynamic MME/TPC descriptors off host_shared.
    if (meta.has_mme || meta.has_tpc) {
      uint32_t c_ng = 0;
      uint8_t c_groups[2]{};
      if (meta.has_mme) c_groups[c_ng++] = SCAL_MME_COMPUTE_GROUP;
      if (meta.has_tpc) c_groups[c_ng++] = SCAL_TPC_COMPUTE_GROUP;
      emit_update_base(meta.immutable_blobs_dev_addr,
                       meta.patched_blobs_dev_addr, c_groups, c_ng);
    }
    if (meta.has_edma) {
      const uint8_t e_groups[1] = {SCAL_EDMA_COMPUTE_GROUP};
      emit_update_base(meta.edma_immutable_blobs_dev_addr,
                       meta.edma_patched_blobs_dev_addr, e_groups, 1u);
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
    const bool use_hbm_ring = packed.has_edma;
    const std::vector<uint8_t>& stat_vec =
        use_hbm_ring ? packed.edma_immutable_blobs : packed.immutable_blobs;
    const size_t stat_sz = align_up(std::max<size_t>(stat_vec.size(), 256), 256);
    const size_t wd_sz =
        align_up(std::max<size_t>(packed.dynamic_wds.size(), 256), 256);
    const size_t ecb_sz = align_up(packed.ecb.size(), 256);
    const size_t total = stat_sz + wd_sz + ecb_sz;

    const auto [lo, hi] = use_hbm_ring ? reserve_hbm_ring_slice(total)
                                       : reserve_ring_slice(total);

    auto* dst = static_cast<uint8_t*>(
                    use_hbm_ring ? hbm_stage_buf.host_ptr : ring_buf.host_ptr) +
                lo;
    std::memcpy(dst, stat_vec.data(), stat_vec.size());
    std::memcpy(dst + stat_sz, packed.dynamic_wds.data(), packed.dynamic_wds.size());
    std::memcpy(dst + stat_sz + wd_sz, packed.ecb.data(), packed.ecb.size());
    if (use_hbm_ring) {
      upload_hbm_ring_slice(lo, total);
    } else {
      std::atomic_thread_fence(std::memory_order_release);
    }

    const Buffer& active_ring = use_hbm_ring ? hbm_ring_buf : ring_buf;
    DispatchMeta meta{};
    if (use_hbm_ring) {
      meta.edma_immutable_blobs_dev_addr = active_ring.dev_addr + lo;
    } else {
      meta.immutable_blobs_dev_addr = active_ring.dev_addr + lo;
    }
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
        use_hbm_ring ? 0u : lo, use_hbm_ring ? 0u : hi,
        use_hbm_ring ? lo : 0u, use_hbm_ring ? hi : 0u,
        target, {}, std::move(kernel_ref)});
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

  auto& pq = dev.impl().physical_queues[static_cast<size_t>(slot)];
  if (!pq.initialized) {
    int rc = scal_get_stream_handle_by_name(dev.impl().scal, stream_name.c_str(),
                                            &pq.stream);
    if (rc != SCAL_SUCCESS || !pq.stream) {
      throw_rc(("scal_get_stream_handle_by_name(" + stream_name + ")").c_str(), rc);
    }

    rc = scal_get_completion_group_handle_by_name(dev.impl().scal, cg_name.c_str(),
                                                  &pq.cg);
    if (rc != SCAL_SUCCESS || !pq.cg) {
      throw_rc(("scal_get_completion_group_handle_by_name(" + cg_name + ")").c_str(), rc);
    }

    rc = scal_completion_group_get_infoV3(pq.cg, &pq.cg_info);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_completion_group_get_infoV3", rc);
    }

    if (!pq.ccb_buf) {
      Buffer ccb = dev.impl().alloc_host_shared(pq.ccb_size, 4096);
      std::memset(ccb.host_ptr, 0, pq.ccb_size);
      rc = scal_stream_set_commands_buffer(pq.stream, BufferAccess::raw(ccb));
      if (rc != SCAL_SUCCESS) {
        throw_rc("scal_stream_set_commands_buffer", rc);
      }
      pq.ccb_host = static_cast<uint8_t*>(ccb.host_ptr);
      pq.ccb_buf = std::move(ccb);
    }

    rc = scal_stream_set_priority(pq.stream, SCAL_HIGH_PRIORITY_STREAM);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_stream_set_priority", rc);
    }

    rc = scal_stream_get_info(pq.stream, &pq.stream_info);
    if (rc != SCAL_SUCCESS) {
      throw_rc("scal_stream_get_info", rc);
    }

    pq.pi = pq.stream_info.current_pi;
    pq.cmd_align =
        pq.stream_info.command_alignment ? pq.stream_info.command_alignment : 256u;
    pq.sub_align =
        pq.stream_info.submission_alignment ? pq.stream_info.submission_alignment : 2u;

    uint64_t cur = 0;
    if (scal_completion_group_get_expected_ctr(pq.cg, &cur) == SCAL_SUCCESS) {
      pq.expected_target = cur;
    } else {
      pq.expected_target = pq.cg_info.current_value;
    }
    pq.completed_target = pq.cg_info.current_value;
    pq.initialized = true;
  }

  impl->stream = pq.stream;
  impl->cg = pq.cg;
  impl->stream_info = pq.stream_info;
  impl->cg_info = pq.cg_info;
  impl->ccb_host = pq.ccb_host;
  impl->ccb_size = pq.ccb_size;
  impl->pi = pq.pi;
  impl->cmd_align = pq.cmd_align;
  impl->sub_align = pq.sub_align;
  impl->expected_target = pq.expected_target;
  impl->completed_target = pq.completed_target;

  // Prime fresh compute streams once with one empty barrier so B2B SO-set state is synchronized.
  if (kind == StreamKind::Compute && !pq.primed && impl->expected_target == 0) {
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
    pq.primed = true;
    pq.pi = impl->pi;
    pq.expected_target = impl->expected_target;
    pq.completed_target = impl->completed_target;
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
bool Event::is_complete() const {
  if (!valid_ || target_ == 0) return true;
  if (auto s = impl_.lock()) {
    return s->poll_target(target_);
  }
  if (drain_failed_ && drain_failed_->load(std::memory_order_acquire)) {
    throw std::runtime_error(
        "Event::is_complete() failed: originating Stream failed to drain during destruction");
  }
  return true;
}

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

size_t Stream::captured_mme_ops() const {
  const auto& s = require_live(impl_);
  return s.capture_graph ? s.capture_graph->num_mme_ops() : 0u;
}

size_t Stream::captured_tpc_ops() const {
  const auto& s = require_live(impl_);
  return s.capture_graph ? s.capture_graph->num_tpc_ops() : 0u;
}

size_t Stream::captured_edma_ops() const {
  const auto& s = require_live(impl_);
  return s.capture_graph ? s.capture_graph->num_edma_ops() : 0u;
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

void Stream::abort_capture() noexcept {
  if (impl_) {
    impl_->capture_graph.reset();
  }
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

void Stream::require_disjoint(AddrRef a, size_t a_bytes, AddrRef b, size_t b_bytes) {
  auto& s = require_live(impl_);
  if (s.kind != StreamKind::Compute) {
    throw std::logic_error("require_disjoint() requires a Compute stream");
  }
  if (a_bytes == 0u || b_bytes == 0u) return;
  if (s.capture_graph) {
    s.capture_graph->require_disjoint(a, a_bytes, b, b_bytes);
    return;
  }
  if (a.is_patched() || b.is_patched()) {
    throw std::invalid_argument(
        "Stream::require_disjoint: PatchSlot AddrRef is only valid during capture");
  }
  if (a.addr == 0ull || b.addr == 0ull) {
    throw std::invalid_argument("Stream::require_disjoint: null device address");
  }
  const detail::Interval iv_a = detail::Interval::make(a, a_bytes);
  const detail::Interval iv_b = detail::Interval::make(b, b_bytes);
  if (iv_a.overlaps_same_domain(iv_b)) {
    throw std::invalid_argument(
        "Disjointness violation: overlapping device address intervals");
  }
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

  // 3. Snapshot ONLY patched ops into per-engine-family Stream rings so
  //    back-to-back launches never race in-flight HW:
  //      - MME/TPC patched ops -> zero-PDMA host_shared ring (even when the graph
  //        also contains immutable HBM EDMA prefetch/drain ops!).
  //      - EDMA patched ops    -> hbm_shared ring (only when EDMA itself is patched).
  DispatchMeta meta = ex.dispatch;
  size_t host_lo = 0, host_hi = 0;
  size_t hbm_lo = 0, hbm_hi = 0;

  if (!ex.patched_blobs_cpu.empty()) {
    const size_t snap_sz =
        align_up(std::max<size_t>(ex.patched_blobs_cpu.size(), 256), 256);
    std::tie(host_lo, host_hi) = s.reserve_ring_slice(snap_sz);
    auto* dst = static_cast<uint8_t*>(s.ring_buf.host_ptr) + host_lo;
    std::memcpy(dst, ex.patched_blobs_cpu.data(), ex.patched_blobs_cpu.size());
    std::atomic_thread_fence(std::memory_order_release);
    meta.patched_blobs_dev_addr = s.ring_buf.dev_addr + host_lo;
  }

  if (!ex.edma_patched_blobs_cpu.empty()) {
    const size_t snap_sz =
        align_up(std::max<size_t>(ex.edma_patched_blobs_cpu.size(), 256), 256);
    std::tie(hbm_lo, hbm_hi) = s.reserve_hbm_ring_slice(snap_sz);
    auto* dst = static_cast<uint8_t*>(s.hbm_stage_buf.host_ptr) + hbm_lo;
    std::memcpy(dst, ex.edma_patched_blobs_cpu.data(),
                ex.edma_patched_blobs_cpu.size());
    s.upload_hbm_ring_slice(hbm_lo, snap_sz);
    meta.edma_patched_blobs_dev_addr = s.hbm_ring_buf.dev_addr + hbm_lo;
  }

  const uint64_t target = s.dispatch(meta);
  s.inflight_tickets.push_back(InflightTicket{
      host_lo, host_hi, hbm_lo, hbm_hi, target, std::move(exec_sp), {}});
  if (host_hi > host_lo) s.ring_head = host_hi;
  if (hbm_hi > hbm_lo) s.hbm_ring_head = hbm_hi;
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
