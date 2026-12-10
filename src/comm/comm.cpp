// SPDX-License-Identifier: Apache-2.0
// Direct bare-metal Gaudi2 L1 collective communicator (Round 1: 2-card BF16 Sum AllReduce)
// integrated with Stream, Event, and composite GraphExec.
#include "gaudirt/comm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "comm/comm_protocol.hpp"
#include "comm/hbl_transport.hpp"
#include "internal.hpp"

namespace gaudirt {

namespace {

constexpr size_t kNumSyncSlots = 16u;
constexpr uint32_t kQpWqSize = 512u;
constexpr uint32_t kRtrMsgBytes = 16u;

// Scaleout Send ARC fence IDs (disjoint from kCommFenceDep == hw_wait_fence_id == 100).
constexpr uint32_t kCommFenceDep = 100u;
constexpr uint32_t kCommFenceRtr = 101u;
constexpr uint32_t kCommFenceP1  = 102u;
constexpr uint32_t kCommFenceP2  = 103u;

inline void host_wqe_sfence() noexcept {
  std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#endif
}

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len,
                                  uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  const uint64_t a1 = a0 + a_len;
  const uint64_t b1 = b0 + b_len;
  return a0 < b1 && b0 < a1;
}

inline bool same_addr_ref(const AddrRef& a, const AddrRef& b) noexcept {
  if (a.is_patched() != b.is_patched()) return false;
  if (!a.is_patched()) return a.addr == b.addr;
  return a.graph_id == b.graph_id && a.patch_id == b.patch_id &&
         a.patch_offset == b.patch_offset;
}

struct HandshakePacket {
  uint32_t rank = 0;
  uint32_t module_id = 0;
  uint32_t qpn[3]{};
  uint32_t pad = 0;
  uint64_t rtr_dummy_va = 0;
  uint64_t rtr_sob_addr[kNumSyncSlots]{};
  uint64_t p1_sob_addr[kNumSyncSlots]{};
  uint64_t p2_sob_addr[kNumSyncSlots]{};
};

struct RegBufExchange {
  uint64_t dev_addr = 0;
  uint64_t bytes = 0;
};

}  // namespace

struct Comm::Impl {
  struct RoundRecord {
    uint64_t target = 0;
    std::array<uint64_t, 3> posted_end{0, 0, 0};
  };

  const Device& dev;
  uint32_t rank = 0;
  uint32_t world_size = 2;
  uint32_t peer_rank = 1;
  std::function<void(const void*, void*, size_t)> oob_allgather;

  Stream comm_stream;
  detail::HblTransport transport;
  std::array<detail::QpLink, 3> links{};
  int num_links = 0;

  Buffer rtr_dummy_buf;
  uint64_t peer_rtr_dummy_va = 0;

  // 3 * kNumSyncSlots contiguous GP SOBs + 1 GP monitor in SM dcore 1 (NetworkDcore1).
  detail::SobRef sob_base{};
  detail::MonRef gp_mon{};
  std::array<uint64_t, kNumSyncSlots> peer_rtr_sob_addr{};
  std::array<uint64_t, kNumSyncSlots> peer_p1_sob_addr{};
  std::array<uint64_t, kNumSyncSlots> peer_p2_sob_addr{};

  // Per-round WQE ring & sync-slot retirement tracking.
  std::deque<RoundRecord> inflight_rounds;
  std::array<uint64_t, 3> posted_wqes{0, 0, 0};
  std::array<uint64_t, 3> retired_wqes{0, 0, 0};
  uint64_t seq = 0;

  detail::RegisteredBufferTable reg_table;
  CommStats stats{};

  Impl(const Device& d, uint32_t r, uint32_t ws,
       std::function<void(const void*, void*, size_t)> ag, Stream cs)
      : dev(d),
        rank(r),
        world_size(ws),
        peer_rank(r ^ 1u),
        oob_allgather(std::move(ag)),
        comm_stream(std::move(cs)) {}

  ~Impl() noexcept {
    try {
      comm_stream.sync();
    } catch (...) {
    }
    for (int l = 0; l < num_links; ++l) {
      transport.destroy_qp(links[static_cast<size_t>(l)]);
    }
    transport.close();
    try {
      auto& sp = dev.impl().sync_pool();
      if (gp_mon.valid()) {
        sp.free_mon(gp_mon);
        gp_mon = {};
      }
      if (sob_base.valid()) {
        sp.free_sob(sob_base, static_cast<uint32_t>(3u * kNumSyncSlots));
        sob_base = {};
      }
    } catch (...) {
    }
  }

  detail::SobRef slot_rtr_sob(size_t s) const noexcept {
    return detail::SobRef{sob_base.sm_base, sob_base.sm_idx,
                          sob_base.so_idx + static_cast<uint32_t>(s * 3u + 0u),
                          sob_base.domain};
  }
  detail::SobRef slot_p1_sob(size_t s) const noexcept {
    return detail::SobRef{sob_base.sm_base, sob_base.sm_idx,
                          sob_base.so_idx + static_cast<uint32_t>(s * 3u + 1u),
                          sob_base.domain};
  }
  detail::SobRef slot_p2_sob(size_t s) const noexcept {
    return detail::SobRef{sob_base.sm_base, sob_base.sm_idx,
                          sob_base.so_idx + static_cast<uint32_t>(s * 3u + 2u),
                          sob_base.domain};
  }

  void reap_completed_rounds() {
    while (!inflight_rounds.empty()) {
      if (!StreamInternalAccess::poll_target(comm_stream, inflight_rounds.front().target)) {
        break;
      }
      retired_wqes = inflight_rounds.front().posted_end;
      inflight_rounds.pop_front();
    }
  }

  void ensure_wqe_and_slot_capacity(const std::array<uint32_t, 3>& need_wqes) {
    reap_completed_rounds();
    for (;;) {
      bool slot_full = (inflight_rounds.size() >= kNumSyncSlots);
      bool wqe_full = false;
      for (int l = 0; l < num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        if (posted_wqes[li] + need_wqes[li] - retired_wqes[li] >= links[li].wq_size - 4u) {
          wqe_full = true;
          break;
        }
      }
      if (!slot_full && !wqe_full) break;
      if (inflight_rounds.empty()) {
        throw std::runtime_error(
            "Comm::all_reduce: single message requires more WQEs than QP depth (" +
            std::to_string(kQpWqSize) + ")");
      }
      StreamInternalAccess::wait_target(comm_stream, inflight_rounds.front().target);
      retired_wqes = inflight_rounds.front().posted_end;
      inflight_rounds.pop_front();
      reap_completed_rounds();
    }
  }

  void validate_bf16_sum_addrs(uint64_t send_addr, uint64_t recv_addr,
                               size_t count, DType dtype, ReduceOp op) const {
    if (dtype != DType::BF16) {
      throw std::invalid_argument("Comm::all_reduce: Round 1 supports DType::BF16 only");
    }
    if (op != ReduceOp::Sum) {
      throw std::invalid_argument("Comm::all_reduce: Round 1 supports ReduceOp::Sum only");
    }
    if (count == 0u) return;
    size_t h0 = 0, h1 = 0;
    detail::split_half_bf16(count, h0, h1);
    const size_t total_bytes = count * 2u;
    (void)reg_table.resolve_peer_va(send_addr, total_bytes, peer_rank, "send");
    (void)reg_table.resolve_peer_va(recv_addr, total_bytes, peer_rank, "recv");
    if (send_addr != recv_addr &&
        intervals_overlap_u64(send_addr, total_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "Comm::all_reduce: send and recv must be identical (in-place) or completely disjoint");
    }
  }

  struct PendingDb {
    uint64_t db_lbu = 0;
    uint32_t sq_pi = 0;
    uint32_t qpn = 0;
  };

  static void write_wqe(detail::QpLink& ql, uint64_t lva, uint64_t rva, uint32_t bytes,
                        uint64_t rsob_addr, uint32_t red_cfg,
                        uint64_t local_ack_sob_addr,
                        std::vector<PendingDb>& dbs) noexcept {
    const uint32_t idx = ql.sq_pi & ql.wq_mask;
    const detail::Gaudi2SqWqe sq = detail::encode_sq_wqe_sob(
        idx, lva, rva, bytes, rsob_addr, detail::encode_sob_add(1, false), red_cfg);
    ql.swq[idx].data[0] = sq.data[0];
    ql.swq[idx].data[1] = sq.data[1];
    ql.swq[idx].data[2] = sq.data[2];
    ql.swq[idx].data[3] = sq.data[3];
    if (ql.rwq) {
      const detail::Gaudi2RqWqe rq =
          (local_ack_sob_addr != 0u)
              ? detail::encode_rq_wqe_local_sob(idx, bytes, local_ack_sob_addr)
              : detail::encode_rq_wqe_noop(idx, bytes);
      ql.rwq[idx].data[0] = rq.data[0];
      ql.rwq[idx].data[1] = rq.data[1];
    }
    ql.sq_pi = (ql.sq_pi + 1u) & ql.wq_mask;
    dbs.push_back(PendingDb{ql.db_lbu, ql.sq_pi, ql.local_qpn});
  }

  void ring_dbs_on_comm_arc(const std::vector<PendingDb>& dbs) {
    for (const auto& db : dbs) {
      StreamInternalAccess::emit_lbw_write(comm_stream, db.db_lbu + 0ULL, db.sq_pi);
      StreamInternalAccess::emit_lbw_write(comm_stream, db.db_lbu + 4ULL, db.qpn);
    }
  }

  // Enqueues ONE complete 2-card BF16 Sum AllReduce onto `comm_stream` (1 SCAL submit!).
  // If `wait_compute_ref` is valid, `comm_stream` first waits on silicon for that Compute Long SO.
  Event enqueue_all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                           const detail::LongSoRef* wait_compute_ref) {
    if (count == 0u) {
      return comm_stream.record();
    }
    size_t half0_bytes = 0, half1_bytes = 0;
    detail::split_half_bf16(count, half0_bytes, half1_bytes);
    const size_t total_bytes = count * 2u;
    const uint64_t peer_recv_va =
        reg_table.resolve_peer_va(recv_addr, total_bytes, peer_rank, "recv");
    (void)reg_table.resolve_peer_va(send_addr, total_bytes, peer_rank, "send");

    // Rank 0 owns H0=[0, half0_bytes) and reduces peer's H1=[half0_bytes, total_bytes).
    // Rank 1 owns H1=[half0_bytes, total_bytes) and reduces peer's H0=[0, half0_bytes).
    const size_t own_off   = (rank == 0u) ? 0u : half0_bytes;
    const size_t own_bytes = (rank == 0u) ? half0_bytes : half1_bytes;
    const size_t rem_off   = (rank == 0u) ? half0_bytes : 0u;
    const size_t rem_bytes = (rank == 0u) ? half1_bytes : half0_bytes;

    size_t p1_off[3]{}, p1_len[3]{};
    const int p1_n = detail::stripe_bytes(rem_bytes, num_links, p1_off, p1_len);
    size_t p2_off[3]{}, p2_len[3]{};
    const int p2_n = detail::stripe_bytes(own_bytes, num_links, p2_off, p2_len);

    // Exact per-link WQE counts for ring backpressure.
    std::array<uint32_t, 3> need_wqes{1u, 0u, 0u};  // Link 0 carries Phase 0 RTR (1 WQE)
    for (int l = 0; l < p1_n; ++l) {
      need_wqes[static_cast<size_t>(l)] += static_cast<uint32_t>(
          (p1_len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
    }
    for (int l = 0; l < p2_n; ++l) {
      need_wqes[static_cast<size_t>(l)] += static_cast<uint32_t>(
          (p2_len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
    }

    const uint32_t w_own = detail::count_striped_wqes(own_bytes, num_links);
    const uint32_t w_rem = detail::count_striped_wqes(rem_bytes, num_links);
    const uint32_t exp_p1 = w_own;          // Peer sends us our own half in Phase 1
    const uint32_t exp_p2 = w_own + w_rem;  // Peer writes rem half (+w_rem) + our own Phase 2 ACKs (+w_own)
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu || exp_p2 == 0u || exp_p2 > 0x7FFFu) {
      throw std::invalid_argument("Comm::all_reduce: message exceeds 15-bit GP SOB WQE count");
    }

    ensure_wqe_and_slot_capacity(need_wqes);

    const size_t slot = static_cast<size_t>(seq % kNumSyncSlots);
    ++seq;

    const detail::SobRef loc_rtr = slot_rtr_sob(slot);
    const detail::SobRef loc_p1  = slot_p1_sob(slot);
    const detail::SobRef loc_p2  = slot_p2_sob(slot);

    // Fill all Phase 0/1/2 WQEs in host memory and time honestly for CommStats.
    const auto wqe_t0 = std::chrono::steady_clock::now();
    std::vector<PendingDb> dbs_p0, dbs_p1, dbs_p2;
    dbs_p0.reserve(1u);
    dbs_p1.reserve(w_rem);
    dbs_p2.reserve(w_own);

    // Phase 0: 16B Ready-To-Receive control write -> peer rtr_sob[slot] += 1.
    write_wqe(links[0], rtr_dummy_buf.dev_addr, peer_rtr_dummy_va, kRtrMsgBytes,
              peer_rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob_addr=*/0u, dbs_p0);

    // Phase 1: Reduce-Scatter (`send[rem_half] -> peer_recv[rem_half]` with HW BF16 ADD).
    for (int l = 0; l < p1_n; ++l) {
      size_t cur = p1_off[l];
      size_t left = p1_len[l];
      while (left > 0u) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(left, detail::kSuMaxWqeBytes));
        write_wqe(links[static_cast<size_t>(l)],
                  send_addr + rem_off + cur,
                  peer_recv_va + rem_off + cur,
                  chunk,
                  peer_p1_sob_addr[slot],
                  detail::kRedBf16Add,
                  /*local_ack_sob_addr=*/0u,
                  dbs_p1);
        cur += chunk;
        left -= chunk;
      }
    }

    // Phase 2: AllGather (`recv[own_half] -> peer_recv[own_half]`, plain RDMA Write).
    // Fires BOTH peer_p2_sob[slot] += 1 (on peer arrival) AND loc_p2 += 1 (on local RoCE ACK),
    // guaranteeing BOTH halves are received AND our own NIC has finished reading recv[own_half]!
    for (int l = 0; l < p2_n; ++l) {
      size_t cur = p2_off[l];
      size_t left = p2_len[l];
      while (left > 0u) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(left, detail::kSuMaxWqeBytes));
        write_wqe(links[static_cast<size_t>(l)],
                  recv_addr + own_off + cur,
                  peer_recv_va + own_off + cur,
                  chunk,
                  peer_p2_sob_addr[slot],
                  /*red_cfg=*/0u,
                  loc_p2.mmio_addr(),
                  dbs_p2);
        cur += chunk;
        left -= chunk;
      }
    }
    host_wqe_sfence();
    const auto wqe_t1 = std::chrono::steady_clock::now();
    stats.total_wqe_fill_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(wqe_t1 - wqe_t0).count());

    // Emit the entire autonomous 3-phase sequence into scaleout_send10 ARC CCB (1 SCAL submit!).
    if (wait_compute_ref && wait_compute_ref->valid()) {
      StreamInternalAccess::emit_wait_long_so(
          comm_stream, *wait_compute_ref, kCommFenceDep, /*submit_now=*/false);
    }

    // Phase 0: Send RTR & wait for peer RTR (guarantees peer's GEMM finished writing recv!).
    ring_dbs_on_comm_arc(dbs_p0);
    StreamInternalAccess::emit_wait_gp_sob(
        comm_stream, loc_rtr, gp_mon, /*target=*/1u, kCommFenceRtr,
        /*auto_dec=*/true, /*submit_now=*/false);

    // Phase 1: Ring HW BF16 ADD Reduce-Scatter & wait for peer's Phase 1 writes to land.
    ring_dbs_on_comm_arc(dbs_p1);
    StreamInternalAccess::emit_wait_gp_sob(
        comm_stream, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), kCommFenceP1,
        /*auto_dec=*/true, /*submit_now=*/false);

    // Phase 2: Ring plain Write AllGather & wait for peer writes + local RoCE ACKs.
    ring_dbs_on_comm_arc(dbs_p2);
    StreamInternalAccess::emit_wait_gp_sob(
        comm_stream, loc_p2, gp_mon, static_cast<uint16_t>(exp_p2), kCommFenceP2,
        /*auto_dec=*/true, /*submit_now=*/false);

    // Signal comm_long_so += 1 and ring scaleout_send10 ONCE.
    const uint64_t target = StreamInternalAccess::bump_comm_target_and_signal(comm_stream);

    for (int l = 0; l < num_links; ++l) {
      posted_wqes[static_cast<size_t>(l)] += need_wqes[static_cast<size_t>(l)];
    }
    inflight_rounds.push_back(RoundRecord{target, posted_wqes});
    stats.num_all_reduces += 1u;
    stats.total_scal_submits += 1u;

    return comm_stream.record();
  }
};

// -----------------------------------------------------------------------------
// CommInternalAccess (private bridge for Stream::launch composite GraphExec)
// -----------------------------------------------------------------------------
std::shared_ptr<Comm::Impl> CommInternalAccess::shared_impl(const Comm& c) {
  if (!c.impl_) throw std::logic_error("Operation on moved-from Comm");
  return c.impl_;
}

void CommInternalAccess::validate_comm_step_addrs(const std::shared_ptr<Comm::Impl>& impl,
                                                  uint64_t send_addr, uint64_t recv_addr,
                                                  size_t count, DType dtype, ReduceOp op) {
  impl->validate_bf16_sum_addrs(send_addr, recv_addr, count, dtype, op);
}

Event CommInternalAccess::launch_comm_step(const std::shared_ptr<Comm::Impl>& impl,
                                           Stream& compute_stream,
                                           uint64_t send_addr, uint64_t recv_addr,
                                           size_t count, DType dtype, ReduceOp op,
                                           bool defer_compute_wait_submit) {
  (void)dtype;
  (void)op;
  const detail::LongSoRef prod_ref = StreamInternalAccess::current_long_so(compute_stream);
  const detail::LongSoRef* prod_ptr = prod_ref.valid() ? &prod_ref : nullptr;
  Event ev_comm = impl->enqueue_all_reduce(send_addr, recv_addr, count, prod_ptr);

  const detail::LongSoRef comm_ref = StreamInternalAccess::event_long_so(ev_comm);
  if (comm_ref.valid()) {
    StreamInternalAccess::emit_wait_long_so(
        compute_stream, comm_ref,
        StreamInternalAccess::hw_wait_fence_id(compute_stream),
        /*submit_now=*/!defer_compute_wait_submit);
    if (!defer_compute_wait_submit) {
      impl->stats.total_scal_submits += 1u;
    }
  }
  return ev_comm;
}

// -----------------------------------------------------------------------------
// Public Comm API
// -----------------------------------------------------------------------------
Comm::Comm(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
Comm::~Comm() = default;
Comm::Comm(Comm&&) noexcept = default;
Comm& Comm::operator=(Comm&&) noexcept = default;

std::unique_ptr<Comm> Comm::create(const Device& dev, const CommConfig& cfg) {
  if (cfg.world_size != 2u) {
    throw std::invalid_argument(
        "Comm::create: Round 1 supports world_size == 2 (got " +
        std::to_string(cfg.world_size) + ")");
  }
  if (cfg.rank >= cfg.world_size) {
    throw std::invalid_argument("Comm::create: rank out of [0, world_size)");
  }
  if (!cfg.oob_allgather) {
    throw std::invalid_argument("Comm::create: CommConfig::oob_allgather callback is required");
  }

  Stream cs = StreamInternalAccess::create_internal(dev, StreamKind::Comm, 0u);
  auto impl = std::make_shared<Impl>(dev, cfg.rank, cfg.world_size, cfg.oob_allgather,
                                     std::move(cs));

  // 1. Exchange module_ids to discover direct HLS2 scale-up links between the two cards.
  const uint32_t my_mod = dev.props().module_id;
  uint32_t mods[2]{0u, 0u};
  impl->oob_allgather(&my_mod, mods, sizeof(uint32_t));
  const uint32_t peer_mod = mods[impl->peer_rank];

  uint32_t loc_ports[3]{}, peer_ports[3]{};
  impl->num_links = detail::find_hls2_scaleup_links(my_mod, peer_mod, loc_ports, peer_ports);
  if (impl->num_links != 3) {
    throw std::runtime_error(
        "Comm::create: failed to resolve 3 direct HLS2 scale-up links between module " +
        std::to_string(my_mod) + " and module " + std::to_string(peer_mod));
  }

  // 2. Open runtime-dlopen'd Gaudi2 RDMA transport & create/INIT 3 QPs.
  const std::string ib_name = detail::HblTransport::resolve_ib_dev_name(dev.impl().fd);
  impl->transport.open(ib_name, dev.impl().fd);
  for (int l = 0; l < impl->num_links; ++l) {
    impl->transport.create_init_qp(impl->links[static_cast<size_t>(l)],
                                   loc_ports[l], kQpWqSize);
  }

  // 3. Allocate private Sync Manager GP SOBs (SM dcore 1) + GP monitor + 64B RTR dummy HBM.
  auto& sp = dev.impl().sync_pool();
  impl->sob_base = sp.alloc_sob(detail::SyncDomain::NetworkDcore1,
                                static_cast<uint32_t>(3u * kNumSyncSlots));
  impl->gp_mon = sp.alloc_mon(detail::SyncDomain::NetworkDcore1, 1u);
  impl->rtr_dummy_buf = dev.alloc_hbm(64u, 256u);
  dev.memset_u32(impl->rtr_dummy_buf.dev_addr, 0u, 64u);

  // Zero all 3 * kNumSyncSlots GP SOBs via scaleout_send10 ARC and sync once before handshake.
  for (size_t s = 0; s < kNumSyncSlots; ++s) {
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->slot_rtr_sob(s), 0u, false);
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->slot_p1_sob(s), 0u, false);
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->slot_p2_sob(s), 0u, false);
  }
  const uint64_t init_t = StreamInternalAccess::bump_comm_target_and_signal(impl->comm_stream);
  StreamInternalAccess::wait_target(impl->comm_stream, init_t);

  // 4. Exchange QP numbers, dummy VA, and peer GP SOB addresses.
  HandshakePacket my_hs{};
  my_hs.rank = cfg.rank;
  my_hs.module_id = my_mod;
  for (int l = 0; l < impl->num_links; ++l) {
    my_hs.qpn[l] = impl->links[static_cast<size_t>(l)].local_qpn;
  }
  my_hs.rtr_dummy_va = impl->rtr_dummy_buf.dev_addr;
  for (size_t s = 0; s < kNumSyncSlots; ++s) {
    my_hs.rtr_sob_addr[s] = impl->slot_rtr_sob(s).mmio_addr();
    my_hs.p1_sob_addr[s]  = impl->slot_p1_sob(s).mmio_addr();
    my_hs.p2_sob_addr[s]  = impl->slot_p2_sob(s).mmio_addr();
  }

  HandshakePacket all_hs[2]{};
  impl->oob_allgather(&my_hs, all_hs, sizeof(HandshakePacket));
  const HandshakePacket& peer_hs = all_hs[impl->peer_rank];

  impl->peer_rtr_dummy_va = peer_hs.rtr_dummy_va;
  for (size_t s = 0; s < kNumSyncSlots; ++s) {
    impl->peer_rtr_sob_addr[s] = peer_hs.rtr_sob_addr[s];
    impl->peer_p1_sob_addr[s]  = peer_hs.p1_sob_addr[s];
    impl->peer_p2_sob_addr[s]  = peer_hs.p2_sob_addr[s];
  }

  // 5. Transition all 3 QPs RTR -> RTS, then OOB barrier so both sides are in RTS before any WQE!
  for (int l = 0; l < impl->num_links; ++l) {
    impl->transport.connect_qp_scaleup(impl->links[static_cast<size_t>(l)], peer_hs.qpn[l]);
  }
  const uint8_t ready_byte = 1u;
  uint8_t ready_all[2]{0u, 0u};
  impl->oob_allgather(&ready_byte, ready_all, 1u);

  return std::unique_ptr<Comm>(new Comm(std::move(impl)));
}

uint32_t Comm::rank() const {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->rank;
}

uint32_t Comm::world_size() const {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->world_size;
}

Stream& Comm::stream() {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->comm_stream;
}

void Comm::register_buffer(uint64_t dev_addr, size_t bytes) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  if (dev_addr == 0u || bytes == 0u) {
    throw std::invalid_argument("Comm::register_buffer: dev_addr and bytes must be non-zero");
  }
  RegBufExchange my_ex{dev_addr, static_cast<uint64_t>(bytes)};
  RegBufExchange all_ex[2]{};
  impl_->oob_allgather(&my_ex, all_ex, sizeof(RegBufExchange));
  if (all_ex[0].bytes != all_ex[1].bytes) {
    throw std::invalid_argument(
        "Comm::register_buffer: mismatched buffer sizes across ranks (" +
        std::to_string(all_ex[0].bytes) + " vs " + std::to_string(all_ex[1].bytes) + ")");
  }
  if (all_ex[0].dev_addr == 0u || all_ex[1].dev_addr == 0u) {
    throw std::invalid_argument("Comm::register_buffer: peer passed null device address");
  }
  std::vector<uint64_t> peer_vas = {all_ex[0].dev_addr, all_ex[1].dev_addr};
  impl_->reg_table.register_entry(dev_addr, bytes, std::move(peer_vas));
}

void Comm::unregister_buffer(uint64_t dev_addr) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  // Drain in-flight collectives so no remote NIC can still reference this mapping.
  impl_->comm_stream.sync();
  impl_->reap_completed_rounds();
  impl_->reg_table.unregister_entry(dev_addr);
}

bool Comm::is_registered(uint64_t dev_addr, size_t bytes) const {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->reg_table.is_registered(dev_addr, bytes);
}

void Comm::all_reduce(Stream& stream, AddrRef send, AddrRef recv,
                      size_t count, DType dtype, ReduceOp op) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  if (StreamInternalAccess::device(stream).impl().device_uid != impl_->dev.impl().device_uid) {
    throw std::invalid_argument("Comm::all_reduce: Stream belongs to a different Device");
  }
  if (dtype != DType::BF16) {
    throw std::invalid_argument("Comm::all_reduce: Round 1 supports DType::BF16 only");
  }
  if (op != ReduceOp::Sum) {
    throw std::invalid_argument("Comm::all_reduce: Round 1 supports ReduceOp::Sum only");
  }
  if (count == 0u) return;

  size_t half0_bytes = 0, half1_bytes = 0;
  detail::split_half_bf16(count, half0_bytes, half1_bytes);
  const size_t total_bytes = count * 2u;
  const size_t own_off   = (impl_->rank == 0u) ? 0u : half0_bytes;
  const size_t own_bytes = (impl_->rank == 0u) ? half0_bytes : half1_bytes;

  // 1. Explicit logical Comm stream (for explicit Compute || Comm overlap via Stream::record/wait).
  if (stream.kind() == StreamKind::Comm) {
    if (&stream != &impl_->comm_stream) {
      throw std::invalid_argument("Comm::all_reduce: stream is not this Comm's stream()");
    }
    if (send.is_patched() || recv.is_patched()) {
      throw std::invalid_argument("Comm::all_reduce: PatchSlot is only valid during Compute capture");
    }
    if (send.addr != recv.addr) {
      throw std::invalid_argument(
          "Comm::all_reduce on comm.stream(): Round 1 requires in-place (send == recv); "
          "use a Compute stream for out-of-place all_reduce");
    }
    impl_->validate_bf16_sum_addrs(send.addr, recv.addr, count, dtype, op);
    (void)impl_->enqueue_all_reduce(send.addr, recv.addr, count, /*wait_compute_ref=*/nullptr);
    return;
  }

  if (stream.kind() != StreamKind::Compute) {
    throw std::invalid_argument(
        "Comm::all_reduce: requires a Compute stream or Comm::stream()");
  }

  // 2. Compute Stream Capture -> composite single GraphExec (supports PatchSlot hot-patching!).
  if (stream.is_capturing()) {
    if (!same_addr_ref(send, recv)) {
      stream.require_disjoint(send, total_bytes, recv, total_bytes);
      stream.edma_copy(recv + static_cast<int64_t>(own_off),
                       send + static_cast<int64_t>(own_off),
                       own_bytes);
    }
    CommStep step{};
    step.comm_wp = impl_;
    step.device_uid = impl_->dev.impl().device_uid;
    step.send = send;
    step.recv = recv;
    step.count = count;
    step.dtype = dtype;
    step.op = op;
    StreamInternalAccess::record_captured_comm_step(stream, step);
    return;
  }

  // 3. Eager mode on Compute stream -> hardware Compute -> Comm -> Compute fence (0 host wait!).
  if (send.is_patched() || recv.is_patched()) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  impl_->validate_bf16_sum_addrs(send.addr, recv.addr, count, dtype, op);
  if (send.addr != recv.addr) {
    stream.edma_copy(recv + static_cast<int64_t>(own_off),
                     send + static_cast<int64_t>(own_off),
                     own_bytes);
  }
  Event ev_comm = CommInternalAccess::launch_comm_step(
      impl_, stream, send.addr, recv.addr, count, dtype, op,
      /*defer_compute_wait_submit=*/false);
  StreamInternalAccess::record_pending_wait(stream, std::move(ev_comm));
}

CommStats Comm::stats() const {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->stats;
}

void Comm::reset_stats() {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->stats = CommStats{};
}

}  // namespace gaudirt
