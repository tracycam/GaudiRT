// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/stream.hpp"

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

void resolve_stream_names(StreamKind kind, uint32_t index,
                          std::string& stream_name, std::string& cg_name) {
  switch (kind) {
    case StreamKind::Compute:
      if (index > 1u) {
        throw std::invalid_argument("Gaudi2 compute stream index must be 0 or 1");
      }
      stream_name = "compute" + std::to_string(index);
      cg_name = "compute_completion_queue" + std::to_string(index);
      return;
    case StreamKind::DmaH2D:
      if (index > 1u) {
        throw std::invalid_argument("Gaudi2 DmaH2D stream index must be 0 or 1");
      }
      stream_name = "pdma_tx" + std::to_string(index);
      cg_name = "pdma_tx_completion_queue" + std::to_string(index);
      return;
    case StreamKind::DmaD2H:
      if (index > 1u) {
        throw std::invalid_argument("Gaudi2 DmaD2H stream index must be 0 or 1");
      }
      stream_name = "pdma_rx" + std::to_string(index);
      cg_name = "pdma_rx_completion_queue" + std::to_string(index);
      return;
  }
  throw std::invalid_argument("Unknown StreamKind");
}

struct EagerRingTicket {
  size_t lo = 0;
  size_t hi = 0;
  uint64_t target = 0;
};

constexpr size_t kEagerRingBytes = 4u * 1024u * 1024u;  // 4 MiB host_shared ring

}  // namespace

struct Stream::Impl {
  const Device& dev;
  StreamKind kind = StreamKind::Compute;
  uint32_t index = 0;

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

  // Lazy zero-PDMA host_shared ring buffer for Eager compute ops (gemm/tpc).
  Buffer eager_ring;
  size_t eager_head = 0;
  std::deque<EagerRingTicket> eager_tickets;

  // Active capture Graph when inside begin_capture() .. end_capture().
  std::unique_ptr<Graph> capture_graph;

  Impl(const Device& d, StreamKind k, uint32_t idx)
      : dev(d), kind(k), index(idx) {}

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
    while (!eager_tickets.empty() && eager_tickets.front().target <= completed_target) {
      eager_tickets.pop_front();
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

  uint64_t dispatch(const DispatchMeta& meta) {
    struct alignas(4) UpdateBase2Cmd {
      sched_arc_cmd_update_recipe_base_v2_t hdr;
      uint64_t addrs[2];
    } __attribute__((packed));

    UpdateBase2Cmd upd{};
    upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
    upd.hdr.num_recipe_addrs = 2;
    upd.hdr.recipe_base_index0 = 0;
    upd.hdr.recipe_base_index1 = 2;
    uint32_t ng = 0;
    if (meta.has_mme) upd.hdr.engine_group_type[ng++] = SCAL_MME_COMPUTE_GROUP;
    if (meta.has_tpc) upd.hdr.engine_group_type[ng++] = SCAL_TPC_COMPUTE_GROUP;
    upd.hdr.num_engine_group_type = ng;
    upd.addrs[0] = meta.static_blobs_dev_addr;
    upd.addrs[1] = meta.dynamic_wd_dev_addr;
    push_cmd(&upd, sizeof(upd));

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

  // Zero-PDMA eager execution via pre-allocated 4 MiB host_shared ring buffer.
  void dispatch_eager(const PackedGraph& packed) {
    if (!eager_ring) {
      eager_ring = dev.impl().alloc_host_shared(kEagerRingBytes, 256);
      eager_head = 0;
    }
    const size_t stat_sz = align_up(std::max<size_t>(packed.static_blobs.size(), 256), 256);
    const size_t wd_sz = align_up(std::max<size_t>(packed.dynamic_wds.size(), 256), 256);
    const size_t ecb_sz = align_up(packed.ecb.size(), 256);
    const size_t total = stat_sz + wd_sz + ecb_sz;
    if (total > kEagerRingBytes) {
      throw std::runtime_error("Single eager op exceeds 4 MiB host_shared ring");
    }

    if (eager_head + total > kEagerRingBytes) {
      eager_head = 0;
    }
    const size_t lo = eager_head;
    const size_t hi = lo + total;

    // Wait only if any active ring ticket still overlaps [lo, hi).
    uint64_t need_target = 0;
    for (const auto& t : eager_tickets) {
      if (t.lo < hi && lo < t.hi) {
        need_target = std::max(need_target, t.target);
      }
    }
    if (need_target > completed_target) {
      wait_target(need_target);
    }

    auto* dst = static_cast<uint8_t*>(eager_ring.host_ptr) + lo;
    std::memcpy(dst, packed.static_blobs.data(), packed.static_blobs.size());
    std::memcpy(dst + stat_sz, packed.dynamic_wds.data(), packed.dynamic_wds.size());
    std::memcpy(dst + stat_sz + wd_sz, packed.ecb.data(), packed.ecb.size());
    std::atomic_thread_fence(std::memory_order_release);

    DispatchMeta meta{};
    meta.static_blobs_dev_addr = eager_ring.dev_addr + lo;
    meta.dynamic_wd_dev_addr = eager_ring.dev_addr + lo + stat_sz;
    meta.barrier_target_all = dev.props().barrier_target_all;

    const uint32_t ecb_core_256 =
        static_cast<uint32_t>((eager_ring.core_addr + lo + stat_sz + wd_sz) >> 8);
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

    const uint64_t target = dispatch(meta);
    eager_tickets.push_back(EagerRingTicket{lo, hi, target});
    eager_head = hi;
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

// -----------------------------------------------------------------------------
// Internal bridge helpers
// -----------------------------------------------------------------------------
void stream_wait_target(Stream& s, uint64_t target, uint64_t timeout_us) {
  s.impl().wait_target(target, timeout_us);
}

uint64_t stream_dispatch_graph(Stream& s, const DispatchMeta& meta) {
  return s.impl().dispatch(meta);
}

// -----------------------------------------------------------------------------
// Event
// -----------------------------------------------------------------------------
void Event::sync(uint64_t timeout_us) const {
  if (stream_ && target_ > 0) {
    stream_wait_target(*stream_, target_, timeout_us);
  }
}

// -----------------------------------------------------------------------------
// Stream
// -----------------------------------------------------------------------------
Stream::Stream(const Device& dev, StreamKind kind, uint32_t index)
    : impl_(std::make_unique<Impl>(dev, kind, index)) {
  std::string stream_name, cg_name;
  resolve_stream_names(kind, index, stream_name, cg_name);

  int rc = scal_get_stream_handle_by_name(dev.impl().scal, stream_name.c_str(),
                                          &impl_->stream);
  if (rc != SCAL_SUCCESS || !impl_->stream) {
    throw_rc(("scal_get_stream_handle_by_name(" + stream_name + ")").c_str(), rc);
  }

  rc = scal_get_completion_group_handle_by_name(dev.impl().scal, cg_name.c_str(),
                                                &impl_->cg);
  if (rc != SCAL_SUCCESS || !impl_->cg) {
    throw_rc(("scal_get_completion_group_handle_by_name(" + cg_name + ")").c_str(), rc);
  }

  rc = scal_completion_group_get_infoV3(impl_->cg, &impl_->cg_info);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_completion_group_get_infoV3", rc);
  }

  impl_->ccb_buf = dev.impl().alloc_host_shared(impl_->ccb_size, 4096);
  impl_->ccb_host = static_cast<uint8_t*>(impl_->ccb_buf.host_ptr);
  std::memset(impl_->ccb_host, 0, impl_->ccb_size);

  rc = scal_stream_set_commands_buffer(
      impl_->stream, BufferAccess::raw(impl_->ccb_buf));
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_set_commands_buffer", rc);
  }

  rc = scal_stream_set_priority(impl_->stream, SCAL_HIGH_PRIORITY_STREAM);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_set_priority", rc);
  }

  rc = scal_stream_get_info(impl_->stream, &impl_->stream_info);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_get_info", rc);
  }

  impl_->pi = impl_->stream_info.current_pi;
  impl_->cmd_align =
      impl_->stream_info.command_alignment ? impl_->stream_info.command_alignment : 256u;
  impl_->sub_align =
      impl_->stream_info.submission_alignment ? impl_->stream_info.submission_alignment : 2u;

  uint64_t cur = 0;
  if (scal_completion_group_get_expected_ctr(impl_->cg, &cur) == SCAL_SUCCESS) {
    impl_->expected_target = cur;
  } else {
    impl_->expected_target = impl_->cg_info.current_value;
  }
  impl_->completed_target = impl_->cg_info.current_value;

  // Prime fresh compute streams with one empty barrier so B2B SO-set state is synchronized.
  if (kind == StreamKind::Compute && impl_->expected_target == 0) {
    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = impl_->cg_info.index_in_scheduler;
    ab.target_value =
        dev.props().barrier_target_all + impl_->cg_info.force_order_inc_value;
    ab.allocate_so_set = 0;
    ab.rel_so_set = 0;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    impl_->push_cmd(&ab, sizeof(ab));

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    impl_->push_cmd(&db, sizeof(db));

    impl_->bump_target(1);
    impl_->submit();
    sync();
  }
}

Stream::~Stream() = default;
Stream::Stream(Stream&&) noexcept = default;
Stream& Stream::operator=(Stream&&) noexcept = default;

StreamKind Stream::kind() const { return impl_->kind; }

bool Stream::is_capturing() const { return impl_->capture_graph != nullptr; }

void Stream::begin_capture() {
  if (impl_->kind != StreamKind::Compute) {
    throw std::logic_error("Stream capture is only supported on Compute streams");
  }
  if (impl_->capture_graph) {
    throw std::logic_error("Stream is already capturing");
  }
  impl_->capture_graph = std::make_unique<Graph>();
}

AddrRef Stream::param_addr(uint64_t initial_addr) {
  if (!impl_->capture_graph) {
    throw std::logic_error("Stream::param_addr() requires active begin_capture()");
  }
  return impl_->capture_graph->param_addr(initial_addr);
}

SrfArg Stream::param_srf(uint32_t initial_val) {
  if (!impl_->capture_graph) {
    throw std::logic_error("Stream::param_srf() requires active begin_capture()");
  }
  return impl_->capture_graph->param_srf(initial_val);
}

SrfArg Stream::param_srf_f32(float initial_val) {
  if (!impl_->capture_graph) {
    throw std::logic_error("Stream::param_srf_f32() requires active begin_capture()");
  }
  return impl_->capture_graph->param_srf_f32(initial_val);
}

GraphExec Stream::end_capture() {
  if (!impl_->capture_graph) {
    throw std::logic_error("Stream::end_capture() called without begin_capture()");
  }
  auto g = std::move(impl_->capture_graph);
  return g->compile(impl_->dev);
}

void Stream::gemm(const GemmParams& params) {
  if (impl_->kind != StreamKind::Compute) {
    throw std::logic_error("gemm() requires a Compute stream");
  }
  if (impl_->capture_graph) {
    impl_->capture_graph->add_gemm(params);
    return;
  }
  impl_->dispatch_eager(pack_single_gemm(params));
}

void Stream::tpc(const TpcKernel& kernel,
                 const std::vector<TensorDesc>& tensors,
                 const TpcLaunchParams& params) {
  if (impl_->kind != StreamKind::Compute) {
    throw std::logic_error("tpc() requires a Compute stream");
  }
  if (impl_->capture_graph) {
    impl_->capture_graph->add_tpc(kernel, tensors, params);
    return;
  }
  impl_->dispatch_eager(pack_single_tpc(kernel, tensors, params));
}

void Stream::barrier() {
  if (impl_->kind != StreamKind::Compute) {
    throw std::logic_error("barrier() requires a Compute stream");
  }
  if (impl_->capture_graph) {
    impl_->capture_graph->barrier();
  }
  // In Eager mode, each op completes with a force_order completion-group barrier,
  // so sequential ops on the same stream are already strictly FIFO-ordered.
}

void Stream::launch(const GraphExec& exec) {
  if (impl_->kind != StreamKind::Compute) {
    throw std::logic_error("launch() requires a Compute stream");
  }
  if (impl_->capture_graph) {
    throw std::logic_error("Cannot launch a compiled GraphExec while capturing");
  }
  if (!exec) {
    throw std::invalid_argument("Cannot launch an empty GraphExec");
  }
  const auto& ex = exec.impl();
  for (size_t pid = 1; pid < ex.patch_bound.size(); ++pid) {
    if (!ex.patch_bound[pid]) {
      throw std::logic_error(
          "GraphExec::launch() called before binding PatchSlot " +
          std::to_string(pid) + " via set_addr()");
    }
  }
  impl_->dispatch(ex.dispatch);
}

void Stream::copy_h2d(uint64_t dst_dev, uint64_t src_host_dev_va, size_t bytes) {
  if (impl_->kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_h2d() requires a StreamKind::DmaH2D stream");
  }
  impl_->submit_pdma(src_host_dev_va, dst_dev, bytes,
                     PDMA_DIR_HOST2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/false);
}

void Stream::copy_d2h(uint64_t dst_host_dev_va, uint64_t src_dev, size_t bytes) {
  if (impl_->kind != StreamKind::DmaD2H) {
    throw std::logic_error("copy_d2h() requires a StreamKind::DmaD2H stream");
  }
  impl_->submit_pdma(src_dev, dst_host_dev_va, bytes,
                     PDMA_DIR_DEV2HOST, SCAL_PDMA_RX_GROUP, /*is_memset=*/false);
}

void Stream::copy_d2d(uint64_t dst_dev, uint64_t src_dev, size_t bytes) {
  if (impl_->kind != StreamKind::DmaH2D) {
    throw std::logic_error("copy_d2d() requires a StreamKind::DmaH2D stream");
  }
  // PDMA H2D/D2D transfers do not carry an intra-engine RAW barrier between
  // consecutive PDMA_BATCH_TRANSFER commands; drain prior writes on this stream
  // so chained H2D -> D2D -> D2D maintains strict CUDA-like FIFO semantics.
  if (impl_->expected_target > impl_->completed_target) {
    sync();
  }
  impl_->submit_pdma(src_dev, dst_dev, bytes,
                     PDMA_DIR_DEV2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/false);
}

void Stream::memset_u32(uint64_t dst_dev, uint32_t value, size_t bytes) {
  if (impl_->kind != StreamKind::DmaH2D) {
    throw std::logic_error("memset_u32() requires a StreamKind::DmaH2D stream");
  }
  impl_->submit_pdma(value, dst_dev, bytes,
                     PDMA_DIR_DEV2DEV, SCAL_PDMA_TX_DATA_GROUP, /*is_memset=*/true);
}

Event Stream::record() {
  if (impl_->capture_graph) {
    throw std::logic_error("Cannot record an Event while capturing a Graph");
  }
  return Event(this, impl_->expected_target);
}

void Stream::wait(const Event& ev) {
  if (!ev.valid() || ev.stream_ == this) return;
  if (impl_->capture_graph) {
    throw std::logic_error("Cannot wait on an external Event while capturing");
  }
  ev.sync();
}

void Stream::sync(uint64_t timeout_us) {
  if (impl_->expected_target > 0) {
    impl_->wait_target(impl_->expected_target, timeout_us);
  }
}

}  // namespace gaudirt
