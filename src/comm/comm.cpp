// SPDX-License-Identifier: Apache-2.0
// Direct bare-metal Gaudi2 L1 multi-card collective communicator (Stage 3 Round 2:
// 2..8-card direct full-mesh HLS2 Scale-Up, multi-Comm coexistence per Device,
// unified AllReduce / ReduceScatter / AllGather / AllToAll engine) integrated with
// Stream, Event, and composite GraphExec.
#include "gaudirt/comm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "comm/comm_inbox_vliw.hpp"
#include "comm/comm_protocol.hpp"
#include "comm/hbl_transport.hpp"
#include "internal.hpp"

namespace gaudirt {

namespace {

constexpr uint32_t kMaxWorldSize = 8u;
// 8 collective sync slots x 3 GP SOBs + 4 P2P sync slots x 2 GP SOBs = 32 GP SOBs per Comm
// -> fits all 8 concurrent Comm streams inside SM dcore 1's 256-entry network_gp_sos pool
// (8 * 32 = 256). Collective & P2P slots are strictly disjoint so sparse-subset P2P never
// perturbs collective slot sequencing.
constexpr size_t kNumSyncSlots = 8u;
constexpr size_t kNumP2pSlots = 4u;
constexpr uint32_t kTotalSobCount = static_cast<uint32_t>(3u * kNumSyncSlots + 2u * kNumP2pSlots);
static_assert(kTotalSobCount == 32u, "32 GP SOBs per Comm preserves 8-Comm coexistence");
constexpr size_t kP2pRingCap = 512u;
static_assert((kP2pRingCap & (kP2pRingCap - 1u)) == 0u, "kP2pRingCap must be power of two");
constexpr uint32_t kQpWqSize = 2048u;
constexpr uint32_t kMaxRoundCcbBytes = 8192u;
constexpr uint32_t kRtrMsgBytes = 16u;
// Small-message 1-RTT Direct-Inbox BF16 AllReduce (zero RTR, zero AG, FP32 deterministic sum).
// 1-RTT Direct-Inbox fast-path threshold (256 KiB): covers BS=1..16 BF16 AllReduce
// (10..160 KiB) & small Broadcast with zero Phase 0 RTR / Phase 2 AG / VA exchange
// (14 MiB total HBM inbox on 8 cards = 8 slots * 7 peers * 256 KiB).
constexpr size_t kSmallArMaxBytes = 262144u;
constexpr uint32_t kSmallArStrideElems = static_cast<uint32_t>(kSmallArMaxBytes / 2u);
constexpr size_t kSmallArSingleLinkBytes = 16384u;
// Pre-registered double-buffered channel slot count for zero-VA-exchange synchronous Eager
// collectives on Compute streams. Per-slot byte capacity is configured explicitly via
// CommConfig::channel_slot_bytes (verified equal across all ranks in HandshakePacket).
constexpr size_t kChannelSlots = 2u;

template <typename T, size_t InlineCap>
struct SmallVec {
  std::array<T, InlineCap> buf{};
  size_t len = 0u;
  std::vector<T> overflow;

  void push_back(const T& v) {
    if (overflow.empty() && len < InlineCap) {
      buf[len++] = v;
    } else {
      if (overflow.empty()) {
        overflow.reserve(InlineCap * 2u);
        overflow.insert(overflow.end(), buf.begin(), buf.begin() + static_cast<ptrdiff_t>(len));
      }
      overflow.push_back(v);
    }
  }
  const T* data() const noexcept { return overflow.empty() ? buf.data() : overflow.data(); }
  size_t size() const noexcept { return overflow.empty() ? len : overflow.size(); }
  bool empty() const noexcept { return size() == 0u; }
  const T* begin() const noexcept { return data(); }
  const T* end() const noexcept { return data() + size(); }
};

inline void host_wqe_sfence() noexcept {
  std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#endif
}

inline size_t checked_mul_bytes(size_t a, size_t b, const char* op_name) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(op_name) + ": byte size overflows size_t");
  }
  return a * b;
}

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len,
                                  uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  return (a0 <= b0) ? ((b0 - a0) < a_len) : ((a0 - b0) < b_len);
}

inline AddrRef checked_addr_add(const AddrRef& base, size_t byte_off, const char* op_name) {
  if (byte_off > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::invalid_argument(std::string(op_name) + ": byte offset exceeds int64_t range");
  }
  return base + static_cast<int64_t>(byte_off);
}

struct SelfCopyPlan {
  bool needed = false;
  AddrRef dst{};
  AddrRef src{};
  size_t bytes = 0u;
  size_t edma_ops = 0u;
};

inline SelfCopyPlan prepare_self_copy(bool is_canonical_inplace,
                                      const AddrRef& send, const AddrRef& recv,
                                      size_t self_src_off, size_t self_dst_off,
                                      size_t self_copy_bytes, const char* op_name) {
  SelfCopyPlan sc{};
  if (is_canonical_inplace || self_copy_bytes == 0u) return sc;
  sc.needed = true;
  sc.dst = checked_addr_add(recv, self_dst_off, op_name);
  sc.src = checked_addr_add(send, self_src_off, op_name);
  sc.bytes = self_copy_bytes;
  sc.edma_ops = detail::count_edma_linear_ops(sc.dst, sc.src, sc.bytes);
  return sc;
}

inline bool same_addr_ref(const AddrRef& a, const AddrRef& b) noexcept {
  if (a.is_patched() != b.is_patched()) return false;
  if (!a.is_patched()) return a.addr == b.addr;
  return a.graph_id == b.graph_id && a.patch_id == b.patch_id &&
         a.patch_offset == b.patch_offset;
}

// `comm_op_name(CommOpKind)` is defined in `internal.hpp` (single source of truth).

// Same-node 4 KiB unlinked POSIX shared-memory page for sub-microsecond (< 0.5 us)
// zero-syscall peer recv VA & variable AllToAllV layout exchange.
struct ShmVaSlot {
  alignas(64) uint64_t addr[kMaxWorldSize];
  uint64_t bytes[kMaxWorldSize];
  std::atomic<uint64_t> epoch[kMaxWorldSize];
};

struct ShmA2aVSlot {
  alignas(64) uint64_t recv_va[kMaxWorldSize];
  uint64_t recv_off[kMaxWorldSize][kMaxWorldSize];
  uint64_t recv_len[kMaxWorldSize][kMaxWorldSize];
  std::atomic<uint64_t> epoch[kMaxWorldSize];
};

// Per-directed-pair [src][dst] tag-matched P2P rendezvous table entries.
// State: 0 = FREE (reusable by writer), 1 = PUBLISHED (ready for reader tag matching).
struct ShmP2pSendDesc {
  uint64_t bytes;
  std::atomic<uint64_t> rtr_sob_addr;  // 0 until sender binds its hardware P2P SOB slot
  uint64_t seq;                        // monotonic publish order per (src, dst) for FIFO-within-tag
  int32_t tag;
  std::atomic<uint32_t> state;         // 0 = FREE, 1 = PUBLISHED
};

struct ShmP2pRecvDesc {
  uint64_t recv_va;
  uint64_t bytes;
  std::atomic<uint64_t> done_sob_addr; // 0 until receiver binds its hardware P2P SOB slot
  uint64_t seq;                        // monotonic publish order per (src, dst) for FIFO-within-tag
  int32_t tag;
  std::atomic<uint32_t> state;         // 0 = FREE, 1 = PUBLISHED
};

struct ShmVaPage {
  static constexpr size_t kSlots = 4u;
  static constexpr size_t kA2aVSlots = 2u;
  ShmVaSlot slots[kSlots];
  ShmA2aVSlot a2av_slots[kA2aVSlots];
  // Per-directed-pair [src][dst] tag-indexed rendezvous tables for zero-global-barrier P2P.
  // Monotonic published sequence fences ensure a scanning peer never observes a later-seq
  // slot while missing an earlier-seq slot that was published at a lower table index.
  std::atomic<uint64_t> p2p_send_pub_seq[kMaxWorldSize][kMaxWorldSize];
  std::atomic<uint64_t> p2p_recv_pub_seq[kMaxWorldSize][kMaxWorldSize];
  ShmP2pSendDesc p2p_send[kMaxWorldSize][kMaxWorldSize][kP2pRingCap];
  ShmP2pRecvDesc p2p_recv[kMaxWorldSize][kMaxWorldSize][kP2pRingCap];
};
constexpr size_t kShmVaBytes = (sizeof(ShmVaPage) + 4095u) & ~size_t(4095u);

struct HandshakePacket {
  uint32_t rank = 0;
  uint32_t module_id = 0;
  // qpn[peer_rank][link] = local QP number created to talk to `peer_rank` on link `link`.
  uint32_t qpn[kMaxWorldSize][3]{};
  uint64_t rtr_dummy_va = 0;
  uint64_t inbox_va = 0;
  uint64_t channel_va = 0;
  uint64_t channel_slot_bytes = 0;
  uint64_t rtr_sob_addr[kNumSyncSlots]{};
  uint64_t p1_sob_addr[kNumSyncSlots]{};
  uint64_t p2_sob_addr[kNumSyncSlots]{};
  char shm_path[64]{};
};

struct RegBufExchange {
  uint64_t dev_addr = 0;
  uint64_t bytes = 0;
};

struct PeerTransfer {
  uint32_t peer = 0;
  uint64_t lva = 0;
  uint64_t rva = 0;
  size_t bytes = 0;
  uint32_t red_cfg = 0;
};

}  // namespace

struct Comm::Impl {
  struct PeerConn {
    uint32_t module_id = 0;
    int num_links = 0;
    std::array<detail::QpLink, 3> links{};
    uint64_t rtr_dummy_va = 0;
    uint64_t inbox_va = 0;
    uint64_t channel_va = 0;
    std::array<uint64_t, kNumSyncSlots> rtr_sob_addr{};
    std::array<uint64_t, kNumSyncSlots> p1_sob_addr{};
    std::array<uint64_t, kNumSyncSlots> p2_sob_addr{};
  };

  struct RoundRecord {
    uint64_t target = 0;
    uint32_t ccb_pi_start = 0;
    std::array<std::array<uint64_t, 3>, kMaxWorldSize> posted_end{};
  };

  struct PendingDb {
    uint64_t db_lbu = 0;
    uint32_t sq_pi = 0;
    uint32_t qpn = 0;
  };

  // Declared first so the external Comm lease is released last, after comm_stream,
  // internal buffers, and internal kernels finish tearing down.
  detail::DeviceLease external_lease;
  const Device& dev;
  uint32_t rank = 0;
  uint32_t world_size = 2;
  std::function<void(const void*, void*, size_t)> oob_allgather;

  Stream comm_stream;
  uint32_t fence_dep = 64u;
  uint32_t fence_rtr = 65u;
  uint32_t fence_p1  = 66u;
  uint32_t fence_p2  = 67u;

  std::array<PeerConn, kMaxWorldSize> peers{};

  Buffer rtr_dummy_buf;
  // Pre-allocated ring inbox for 1-RTT small-message BF16 AllReduce:
  // [kNumSyncSlots, world_size - 1, kSmallArMaxBytes] bytes.
  Buffer inbox_buf;
  // Pre-allocated double-buffered channel for zero-VA-exchange synchronous Eager Compute
  // collectives: [kChannelSlots, channel_slot_bytes] bytes (empty when channel_slot_bytes == 0).
  size_t channel_slot_bytes = 0u;
  Buffer channel_buf;
  // Outer mutex serializing multi-chunk channel transfers (strictly outer to `comm_mu`).
  std::mutex channel_mu;
  uint32_t channel_slot_rr = 0u;
  std::array<detail::LongSoRef, kChannelSlots> channel_slot_comm_ref{};
  std::array<detail::LongSoFrontier<detail::kNumPhysicalQueueSlots>, kChannelSlots>
      channel_slot_consumer_frontier{};
  TpcKernel small_ar_inplace_kern;
  TpcKernel small_ar_oop_kern;
  // Direct VLIW 24-TPC canonical ascending-rank FP32 reducers for pure-RDMA-Write
  // (red_op=0) BF16 DeterministicFp32 & native FP32 AllReduce / ReduceScatter.
  TpcKernel reduce_2d_bf16_kern;
  TpcKernel reduce_2d_fp32_kern;
  // Lazily grown & collectively registered scratch HBM buffers (back() = active; prior
  // entries remain registered until ~Impl() so older captured GraphExecs stay valid).
  std::vector<Buffer> reduce_scratch_bufs;
  // Bounded frontier of the most recent Compute-stream Long SOs that consumed an inbox
  // slot on this rank (one per distinct physical queue slot). Merged into the next
  // collective's hardware wait frontier so arbitrary multi-stream mixtures strictly order
  // inbox consumption before any peer can advance by 2 rounds and reuse a slot.
  detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> prev_inbox_consumer_frontier{};

  // 3 * kNumSyncSlots + 2 * kNumP2pSlots contiguous GP SOBs + 1 GP monitor in SM dcore 1.
  detail::SobRef sob_base{};
  detail::MonRef gp_mon{};

  // Per-round WQE ring & sync-slot retirement tracking across all peers & links.
  std::deque<RoundRecord> inflight_rounds;
  std::array<std::array<uint64_t, 3>, kMaxWorldSize> posted_wqes{};
  std::array<std::array<uint64_t, 3>, kMaxWorldSize> retired_wqes{};
  uint64_t seq = 0;
  // Serializes comm_stream, reg_table, stats, & WQE/SOB submission between calling thread
  // and lazy P2P worker. Non-recursive and strictly non-blocking: NEVER hold `comm_mu`
  // across observe_wait_target(), comm_stream.sync(), flush_cb(), or VA/OOB exchanges.
  // Lock discipline: NEVER nest `comm_mu`, `p2p_mu`, or `va_mu` in any order.
  mutable std::mutex comm_mu;
  std::mutex va_mu;
  std::mutex p2p_mu;
  std::condition_variable p2p_cv;
  std::thread p2p_thread;
  bool p2p_stop = false;

  // Strictly disjoint Send (TX-ACK) and Recv (RX-done) P2P SOB slot pools so concurrent
  // bidirectional messages exceeding kNumP2pSlots can NEVER form a resource-allocation cycle.
  std::array<uint64_t, kNumP2pSlots> inflight_p2p_send_target{};
  std::array<uint64_t, kNumP2pSlots> inflight_p2p_recv_target{};
  std::array<bool, kNumP2pSlots> p2p_send_slot_busy{};
  std::array<bool, kNumP2pSlots> p2p_recv_slot_busy{};
  uint64_t p2p_send_slot_rr = 0;
  uint64_t p2p_recv_slot_rr = 0;
  std::array<uint64_t, kMaxWorldSize> p2p_send_seq{};
  std::array<uint64_t, kMaxWorldSize> p2p_recv_seq{};
  std::array<std::array<uint8_t, kP2pRingCap>, kMaxWorldSize> p2p_peer_send_claimed{};
  std::array<std::array<uint8_t, kP2pRingCap>, kMaxWorldSize> p2p_peer_recv_claimed{};

  struct PendingP2pRemSend {
    uint32_t peer = 0;
    uint64_t lva = 0;
    size_t bytes = 0;
    int32_t tag = 0;
    size_t my_slot_idx = 0;
    uint64_t my_seq = 0;
    bool matched = false;
    size_t peer_slot_idx = 0;
    uint64_t peer_rva = 0;
    uint64_t peer_bytes = 0;
    uint64_t peer_done_sob = 0;
  };
  struct PendingP2pRemRecv {
    uint32_t peer = 0;
    uint64_t rva = 0;
    size_t bytes = 0;
    int32_t tag = 0;
    size_t my_slot_idx = 0;
    uint64_t my_seq = 0;
    bool matched = false;
    size_t peer_slot_idx = 0;
    uint64_t peer_bytes = 0;
    uint64_t peer_rtr_sob = 0;
  };
  struct PendingP2pState {
    enum Stage : uint8_t {
      Matching = 0,
      WaitingPeerSob = 1,
      Submitted = 2,
      Failed = 3,
    };
    std::mutex advance_mu;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint8_t> stage{Matching};
    Event ev_fork;
    Event ev_join;
    std::exception_ptr err;
    std::chrono::steady_clock::time_point start_time;
    size_t slot = 0;
    bool has_slot = false;
    bool slot_is_send = false;
    std::vector<PendingP2pRemSend> rem_sends;
    std::vector<PendingP2pRemRecv> rem_recvs;
    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need_wqes{};
    uint32_t tx_wqes = 0;
    uint32_t exp_rtr = 0;
    uint32_t exp_done = 0;
    uint64_t total_tx_bytes = 0;
  };
  std::deque<std::shared_ptr<PendingP2pState>> pending_p2p_batches;
  // Last sync slot [0..kNumSyncSlots-1] used by any collective on this Comm (-1 = none).
  // Any small-inbox collective with `slot != last_used_slot` is mathematically race-free
  // without Phase 0 RTR because every peer's arrival in the intervening round proves its
  // prior TPC inbox consumption completed. Only back-to-back reuse of the exact same slot
  // (e.g. single-AR GraphExec replayed repeatedly) emits a 16B Phase 0 RTR.
  int32_t last_used_slot = -1;

  // Optional 4 KiB unlinked POSIX SHM page for < 0.5 us same-node peer recv VA exchange.
  ShmVaPage* shm_page = nullptr;
  uint64_t shm_epoch = 0;
  uint64_t shm_a2av_epoch = 0;

  detail::RegisteredBufferTable reg_table;
  CommStats stats{};

  Impl(detail::DeviceLease lease, const Device& d, uint32_t r, uint32_t ws,
       std::function<void(const void*, void*, size_t)> ag, Stream cs)
      : external_lease(std::move(lease)),
        dev(d),
        rank(r),
        world_size(ws),
        oob_allgather(std::move(ag)),
        comm_stream(std::move(cs)) {
    const uint32_t fbase = StreamInternalAccess::hw_wait_fence_id(comm_stream);
    fence_dep = fbase + 0u;
    fence_rtr = fbase + 1u;
    fence_p1  = fbase + 2u;
    fence_p2  = fbase + 3u;
  }

  ~Impl() noexcept {
    // Stop and join lazy P2P progress worker BEFORE draining/destroying hardware resources.
    {
      std::lock_guard<std::mutex> lk(p2p_mu);
      p2p_stop = true;
    }
    p2p_cv.notify_all();
    if (p2p_thread.joinable()) {
      p2p_thread.join();
    }
    // Fail any unsubmitted P2P batches cleanly so waiting handles never hang.
    {
      std::lock_guard<std::mutex> lk(p2p_mu);
      for (auto& b : pending_p2p_batches) {
        std::lock_guard<std::mutex> blk(b->mu);
        if (b->stage.load(std::memory_order_acquire) < PendingP2pState::Submitted) {
          b->err = std::make_exception_ptr(
              std::runtime_error("Comm destroyed while P2P tag rendezvous was still pending"));
          b->stage.store(PendingP2pState::Failed, std::memory_order_release);
          b->cv.notify_all();
        }
      }
      pending_p2p_batches.clear();
    }
    const auto& lt = external_lease.state();
    const bool dev_alive = !lt || lt->is_alive_for_teardown();
    if (!dev_alive) {
      std::fprintf(stderr,
                   "[GaudiRT FATAL] ~Comm(uid=%llu) outlived owning Device; "
                   "skipping drain and transport/sync-pool release to prevent use-after-free\n",
                   static_cast<unsigned long long>(lt->device_uid));
      gp_mon = {};
      sob_base = {};
      for (uint32_t p = 0u; p < world_size; ++p) {
        for (int l = 0; l < peers[p].num_links; ++l) {
          peers[p].links[static_cast<size_t>(l)] = {};
        }
      }
    } else {
      // Only return GP SOBs/Monitor to the shared SyncPool, destroy QPs, and release
      // rtr_dummy_buf after a verified clean drain. If draining fails (e.g. peer timeout),
      // permanently isolate SOBs/Monitor/QPs/rtr_dummy_buf and fault the comm_stream slot
      // (zero heap allocations, strictly noexcept) so no subsequent Comm on this Device
      // can ever reuse hardware sync resources still targeted by in-flight work.
      if (dev.is_faulted()) {
        gp_mon = {};
        sob_base = {};
        for (uint32_t p = 0u; p < world_size; ++p) {
          for (int l = 0; l < peers[p].num_links; ++l) {
            peers[p].links[static_cast<size_t>(l)] = {};
          }
        }
        auto& di = dev.impl();
        if (rtr_dummy_buf) di.retire_buffer_unchecked(rtr_dummy_buf);
        if (inbox_buf) di.retire_buffer_unchecked(inbox_buf);
        if (channel_buf) di.retire_buffer_unchecked(channel_buf);
        for (auto& b : reduce_scratch_bufs) {
          if (b) di.retire_buffer_unchecked(b);
        }
        reduce_scratch_bufs.clear();
        StreamInternalAccess::fault_and_quarantine(comm_stream);
      } else {
      detail::finalize_stream_drain(
          /*has_pending_work=*/true, "Comm",
          [&]() {
            // Hardware-wait on ALL Compute-stream EDMA/TPC consumers of `inbox_buf` and
            // `channel_buf` via `comm_stream` before draining `comm_stream` and freeing
            // internal HBM buffers (prevents UAF when Comm is destroyed before Compute::sync()).
            detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> consumers =
                prev_inbox_consumer_frontier;
            for (size_t s = 0u; s < kChannelSlots; ++s) {
              consumers.merge_from(channel_slot_consumer_frontier[s]);
            }
            if (consumers.size() > 0u) {
              const detail::LongSoRef self_lso = StreamInternalAccess::current_long_so(comm_stream);
              bool emitted = false;
              StreamInternalAccess::ensure_ccb_space(
                  comm_stream, static_cast<uint32_t>(consumers.size() * 256u + 512u));
              for (size_t wi = 0u; wi < consumers.size(); ++wi) {
                const detail::LongSoRef& wref = consumers.data()[wi];
                if (!wref.valid()) continue;
                if (wref.sm_idx == self_lso.sm_idx && wref.so_idx == self_lso.so_idx) continue;
                StreamInternalAccess::emit_wait_long_so(
                    comm_stream, wref, fence_dep, /*submit_now=*/false);
                emitted = true;
              }
              if (emitted) {
                (void)StreamInternalAccess::bump_comm_target_and_signal(
                    comm_stream, /*submit_now=*/true);
              }
            }
            comm_stream.sync();
          },
          [&]() noexcept {
            try {
              auto& tr = dev.impl().hbl_transport();
              for (uint32_t p = 0u; p < world_size; ++p) {
                if (p == rank) continue;
                for (int l = 0; l < peers[p].num_links; ++l) {
                  tr.destroy_qp(peers[p].links[static_cast<size_t>(l)]);
                }
              }
            } catch (...) {
            }
            try {
              auto& sp = dev.impl().sync_pool();
              if (gp_mon.valid()) {
                sp.free_mon(gp_mon);
                gp_mon = {};
              }
              if (sob_base.valid()) {
                sp.free_sob(sob_base, kTotalSobCount);
                sob_base = {};
              }
            } catch (...) {
            }
            rtr_dummy_buf.reset();
            inbox_buf.reset();
            channel_buf.reset();
            reduce_scratch_bufs.clear();
          },
          [&]() noexcept {
            gp_mon = {};
            sob_base = {};
            for (uint32_t p = 0u; p < world_size; ++p) {
              for (int l = 0; l < peers[p].num_links; ++l) {
                peers[p].links[static_cast<size_t>(l)] = {};
              }
            }
            auto& di = dev.impl();
            di.mark_faulted();
            if (rtr_dummy_buf) di.retire_buffer_unchecked(rtr_dummy_buf);
            if (inbox_buf) di.retire_buffer_unchecked(inbox_buf);
            if (channel_buf) di.retire_buffer_unchecked(channel_buf);
            for (auto& b : reduce_scratch_bufs) {
              if (b) di.retire_buffer_unchecked(b);
            }
            reduce_scratch_bufs.clear();
            StreamInternalAccess::fault_and_quarantine(comm_stream);
          });
      }
    }
    if (shm_page) {
      ::munmap(shm_page, kShmVaBytes);
      shm_page = nullptr;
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
  detail::SobRef p2p_tx_ack_sob(size_t s) const noexcept {
    return detail::SobRef{sob_base.sm_base, sob_base.sm_idx,
                          sob_base.so_idx + static_cast<uint32_t>(3u * kNumSyncSlots + s * 2u + 0u),
                          sob_base.domain};
  }
  detail::SobRef p2p_done_sob(size_t s) const noexcept {
    return detail::SobRef{sob_base.sm_base, sob_base.sm_idx,
                          sob_base.so_idx + static_cast<uint32_t>(3u * kNumSyncSlots + s * 2u + 1u),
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

  // Guards WQE/CCB/slot mutations across a collective or P2P enqueue: if any step throws
  // between the first WQE/slot write and `inflight_rounds.push_back`, faults comm_stream
  // (and therefore the Device) so ql.sq_pi and posted_wqes/inflight_rounds never desync.
  struct CommEnqueueGuard {
    Stream* cs = nullptr;
    bool committed = false;
    explicit CommEnqueueGuard(Stream& s) noexcept : cs(&s) {}
    ~CommEnqueueGuard() noexcept {
      if (!committed && cs) {
        StreamInternalAccess::fault_and_quarantine(*cs);
      }
    }
  };

  bool flush_comm_stream_with_profiler_locked() {
    if (!StreamInternalAccess::ccb_dirty(comm_stream)) {
      return false;
    }
    if (dev.impl().profiler_hw.has_staged_comm.load(std::memory_order_acquire)) {
      const detail::LongSoRef cur = StreamInternalAccess::current_long_so(comm_stream);
      detail::profiler_flush_comm_hw_intervals(dev, cur.so_idx);
    }
    if (StreamInternalAccess::submit_if_dirty(comm_stream)) {
      stats.total_scal_submits += 1u;
      return true;
    }
    return false;
  }

  bool flush_comm_stream_with_profiler() {
    std::lock_guard<std::mutex> lk(comm_mu);
    return flush_comm_stream_with_profiler_locked();
  }

  void ensure_wqe_and_ccb_capacity_locked(
      std::unique_lock<std::mutex>& lk,
      const std::array<std::array<uint32_t, 3>, kMaxWorldSize>& need_wqes,
      void (*flush_cb)(void*) = nullptr,
      void* flush_ctx = nullptr,
      uint32_t need_ccb_bytes = kMaxRoundCcbBytes) {
    const uint32_t ccb_sz = StreamInternalAccess::ccb_size(comm_stream);
    const uint32_t margin = detail::kCcbSafetyMarginBytes;
    if (static_cast<uint64_t>(need_ccb_bytes) + margin >= ccb_sz) {
      throw std::invalid_argument("Comm: single operation exceeds Comm stream CCB capacity");
    }
    // Avoid 5x PCIe MMIO reads per collective on the fast path: check the conservative
    // CPU-side WQE & CCB bounds first and only poll hardware when actually tight.
    bool reaped_once = false;
    if (inflight_rounds.size() >= 1024u) {
      reap_completed_rounds();
      reaped_once = true;
    }
    for (;;) {
      bool wqe_full = false;
      for (uint32_t p = 0u; p < world_size && !wqe_full; ++p) {
        if (p == rank) continue;
        for (int l = 0; l < peers[p].num_links; ++l) {
          const size_t li = static_cast<size_t>(l);
          const uint64_t inflight = posted_wqes[p][li] + need_wqes[p][li] - retired_wqes[p][li];
          if (inflight >= peers[p].links[li].wq_size - 4u) {
            wqe_full = true;
            break;
          }
        }
      }
      const uint32_t cur_pi = StreamInternalAccess::ccb_pi(comm_stream);
      const bool round_ccb_full = !inflight_rounds.empty() &&
          (static_cast<uint64_t>(static_cast<uint32_t>(cur_pi - inflight_rounds.front().ccb_pi_start)) +
               need_ccb_bytes + margin >= ccb_sz);
      const bool tail_ccb_full =
          (static_cast<uint64_t>(StreamInternalAccess::ccb_used_from_tail(comm_stream)) +
               need_ccb_bytes + margin >= ccb_sz);
      if (!wqe_full && !round_ccb_full && !tail_ccb_full) break;
      if (!reaped_once) {
        reap_completed_rounds();
        StreamInternalAccess::prune_and_advance_comm_ccb_tail(comm_stream);
        reaped_once = true;
        continue;
      }
      if (wqe_full && inflight_rounds.empty()) {
        throw std::runtime_error(
            "Comm: single collective requires more WQEs than QP depth (" +
            std::to_string(kQpWqSize) + ")");
      }
      // StreamKind::Comm has no inflight_tickets and only advances ccb_tail_pi once
      // expected_target is reached and pending_waits is empty. When tail_ccb_full triggers,
      // drain to the latest target + pending_waits outside comm_mu so Stream::wait()'s
      // ensure_ccb_space() can never block while holding comm_mu.
      uint64_t wait_t = 0ull;
      if (tail_ccb_full) {
        wait_t = StreamInternalAccess::expected_target(comm_stream);
        if (!inflight_rounds.empty() && inflight_rounds.back().target > wait_t) {
          wait_t = inflight_rounds.back().target;
        }
      } else {
        wait_t = inflight_rounds.front().target;
      }
      std::vector<Event> pending_ev;
      if (tail_ccb_full) {
        pending_ev = StreamInternalAccess::snapshot_pending_waits(comm_stream);
      }
      // Ensure any deferred Compute + Comm CCB commands are submitted before blocking.
      // Strictly drop `comm_mu` across `flush_cb` (may lock other Comms) and blocking wait!
      if (!flush_cb) {
        (void)flush_comm_stream_with_profiler_locked();
      }
      lk.unlock();
      try {
        if (flush_cb) {
          flush_cb(flush_ctx);
        }
        if (wait_t > 0ull) {
          StreamInternalAccess::observe_wait_target(comm_stream, wait_t);
        }
        for (const auto& ev : pending_ev) {
          ev.sync();
        }
      } catch (...) {
        lk.lock();
        throw;
      }
      lk.lock();
      if (wait_t > 0ull) {
        while (!inflight_rounds.empty() && inflight_rounds.front().target <= wait_t) {
          retired_wqes = inflight_rounds.front().posted_end;
          inflight_rounds.pop_front();
        }
        (void)StreamInternalAccess::poll_target(comm_stream, wait_t);
      }
      reap_completed_rounds();
      StreamInternalAccess::prune_and_advance_comm_ccb_tail(comm_stream);
      reaped_once = true;
    }
  }

  // Sub-microsecond (< 0.5 us) same-node peer recv VA exchange via unlinked SHM page
  // (falls back to oob_allgather if /dev/shm was unavailable). Verifies matching byte sizes
  // across all ranks before any RDMA descriptor is written.
  void exchange_peer_recv_vas(uint64_t my_va, size_t my_bytes,
                              uint64_t* out_peer_vas) {
    std::lock_guard<std::mutex> vlk(va_mu);
    if (shm_page) {
      const uint64_t ep = ++shm_epoch;
      auto& slot = shm_page->slots[ep & (ShmVaPage::kSlots - 1u)];
      slot.addr[rank] = my_va;
      slot.bytes[rank] = static_cast<uint64_t>(my_bytes);
      slot.epoch[rank].store(ep, std::memory_order_release);

      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) {
          out_peer_vas[p] = my_va;
          continue;
        }
        while (slot.epoch[p].load(std::memory_order_acquire) < ep) {
          if (++spins < 4096u) {
#if defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#endif
          } else {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
            if (us >= 10'000'000LL) {
              throw std::runtime_error(
                  "Comm: peer VA exchange timed out (ensure all ranks invoke collectives in lockstep)");
            }
            std::this_thread::yield();
          }
        }
        if (slot.bytes[p] != static_cast<uint64_t>(my_bytes)) {
          throw std::invalid_argument(
              "Comm: mismatched buffer byte size across ranks (" +
              std::to_string(my_bytes) + " vs " + std::to_string(slot.bytes[p]) + ")");
        }
        if (slot.addr[p] == 0u) {
          throw std::invalid_argument("Comm: peer passed null device address");
        }
        out_peer_vas[p] = slot.addr[p];
      }
      return;
    }

    RegBufExchange my_ex{my_va, static_cast<uint64_t>(my_bytes)};
    RegBufExchange all_ex[kMaxWorldSize]{};
    oob_allgather(&my_ex, all_ex, sizeof(RegBufExchange));
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (all_ex[p].bytes != static_cast<uint64_t>(my_bytes)) {
        throw std::invalid_argument(
            "Comm: mismatched buffer byte size across ranks (" +
            std::to_string(my_bytes) + " vs " + std::to_string(all_ex[p].bytes) + ")");
      }
      if (all_ex[p].dev_addr == 0u) {
        throw std::invalid_argument("Comm: peer passed null device address");
      }
      out_peer_vas[p] = all_ex[p].dev_addr;
    }
  }

  // Sub-microsecond variable-size peer recv VA exchange (e.g. ReduceScatterV where each
  // peer p owns a distinct expected byte length `expected_peer_bytes[p]`, possibly 0).
  void exchange_peer_var_recv_vas(uint64_t my_va, size_t my_bytes,
                                  const size_t expected_peer_bytes[8],
                                  uint64_t* out_peer_vas) {
    std::lock_guard<std::mutex> vlk(va_mu);
    if (shm_page) {
      const uint64_t ep = ++shm_epoch;
      auto& slot = shm_page->slots[ep & (ShmVaPage::kSlots - 1u)];
      slot.addr[rank] = my_va;
      slot.bytes[rank] = static_cast<uint64_t>(my_bytes);
      slot.epoch[rank].store(ep, std::memory_order_release);

      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) {
          out_peer_vas[p] = my_va;
          continue;
        }
        while (slot.epoch[p].load(std::memory_order_acquire) < ep) {
          if (++spins < 4096u) {
#if defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#endif
          } else {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
            if (us >= 10'000'000LL) {
              throw std::runtime_error(
                  "Comm: variable peer VA exchange timed out (ensure all ranks invoke collectives in lockstep)");
            }
            std::this_thread::yield();
          }
        }
        if (slot.bytes[p] != static_cast<uint64_t>(expected_peer_bytes[p])) {
          throw std::invalid_argument(
              "Comm::reduce_scatter_v: mismatched recv_counts across ranks for peer " +
              std::to_string(p) + " (expected " + std::to_string(expected_peer_bytes[p]) +
              " bytes, peer reported " + std::to_string(slot.bytes[p]) + ")");
        }
        if (expected_peer_bytes[p] > 0u && slot.addr[p] == 0u) {
          throw std::invalid_argument("Comm::reduce_scatter_v: peer passed null recv address");
        }
        out_peer_vas[p] = slot.addr[p];
      }
      return;
    }

    RegBufExchange my_ex{my_va, static_cast<uint64_t>(my_bytes)};
    RegBufExchange all_ex[kMaxWorldSize]{};
    oob_allgather(&my_ex, all_ex, sizeof(RegBufExchange));
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (all_ex[p].bytes != static_cast<uint64_t>(expected_peer_bytes[p])) {
        throw std::invalid_argument(
            "Comm::reduce_scatter_v: mismatched recv_counts across ranks for peer " +
            std::to_string(p));
      }
      if (expected_peer_bytes[p] > 0u && all_ex[p].dev_addr == 0u) {
        throw std::invalid_argument("Comm::reduce_scatter_v: peer passed null recv address");
      }
      out_peer_vas[p] = all_ex[p].dev_addr;
    }
  }

  // Sub-microsecond AllToAllV peer destination VA + offset exchange & symmetric length validation.
  // All ranks participate unconditionally so sparse/empty-edge rounds never deadlock.
  void exchange_peer_a2av(uint64_t my_recv_va,
                          const size_t my_recv_off[8],
                          const size_t my_recv_len[8],
                          const size_t my_send_len[8],
                          uint64_t* out_peer_dst_vas) {
    std::lock_guard<std::mutex> vlk(va_mu);
    struct A2aVOobPacket {
      uint64_t recv_va = 0;
      uint64_t recv_off[kMaxWorldSize]{};
      uint64_t recv_len[kMaxWorldSize]{};
    };
    if (shm_page) {
      const uint64_t ep = ++shm_a2av_epoch;
      auto& slot = shm_page->a2av_slots[ep & (ShmVaPage::kA2aVSlots - 1u)];
      slot.recv_va[rank] = my_recv_va;
      for (uint32_t r = 0u; r < world_size; ++r) {
        slot.recv_off[rank][r] = static_cast<uint64_t>(my_recv_off[r]);
        slot.recv_len[rank][r] = static_cast<uint64_t>(my_recv_len[r]);
      }
      slot.epoch[rank].store(ep, std::memory_order_release);

      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) {
          out_peer_dst_vas[p] = my_recv_va + my_recv_off[rank];
          continue;
        }
        while (slot.epoch[p].load(std::memory_order_acquire) < ep) {
          if (++spins < 4096u) {
#if defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#endif
          } else {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
            if (us >= 10'000'000LL) {
              throw std::runtime_error(
                  "Comm::all_to_all_v: peer layout exchange timed out");
            }
            std::this_thread::yield();
          }
        }
        if (slot.recv_len[p][rank] != static_cast<uint64_t>(my_send_len[p])) {
          throw std::invalid_argument(
              "Comm::all_to_all_v: send_counts[" + std::to_string(p) + "] (" +
              std::to_string(my_send_len[p]) + " B) does not match peer " + std::to_string(p) +
              "'s recv_counts[" + std::to_string(rank) + "] (" +
              std::to_string(slot.recv_len[p][rank]) + " B)");
        }
        if (my_send_len[p] > 0u) {
          if (slot.recv_va[p] == 0u) {
            throw std::invalid_argument("Comm::all_to_all_v: peer passed null recv address");
          }
          out_peer_dst_vas[p] = slot.recv_va[p] + slot.recv_off[p][rank];
        } else {
          out_peer_dst_vas[p] = 0ull;
        }
      }
      return;
    }

    A2aVOobPacket my_pkt{};
    my_pkt.recv_va = my_recv_va;
    for (uint32_t r = 0u; r < world_size; ++r) {
      my_pkt.recv_off[r] = static_cast<uint64_t>(my_recv_off[r]);
      my_pkt.recv_len[r] = static_cast<uint64_t>(my_recv_len[r]);
    }
    A2aVOobPacket all_pkts[kMaxWorldSize]{};
    oob_allgather(&my_pkt, all_pkts, sizeof(A2aVOobPacket));
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) {
        out_peer_dst_vas[p] = my_recv_va + my_recv_off[rank];
        continue;
      }
      if (all_pkts[p].recv_len[rank] != static_cast<uint64_t>(my_send_len[p])) {
        throw std::invalid_argument(
            "Comm::all_to_all_v: send_counts[" + std::to_string(p) +
            "] does not match peer recv_counts[" + std::to_string(rank) + "]");
      }
      if (my_send_len[p] > 0u) {
        if (all_pkts[p].recv_va == 0u) {
          throw std::invalid_argument("Comm::all_to_all_v: peer passed null recv address");
        }
        out_peer_dst_vas[p] = all_pkts[p].recv_va + all_pkts[p].recv_off[rank];
      } else {
        out_peer_dst_vas[p] = 0ull;
      }
    }
  }

  // Resolves peer recv VAs for direct zero-copy peer-to-peer RDMA using the single-source
  // `detail::select_direct_va_mode` decision (RegTable / Cached / DynamicExchange).
  // Must be called WITHOUT `comm_mu` held (may flush & block on peer VA exchange).
  void resolve_peer_recv_vas(uint64_t recv_addr, size_t recv_bytes,
                             bool* has_cached_peer_vas,
                             uint64_t* cached_peer_recv_vas,
                             bool allow_dynamic_va_exchange,
                             uint64_t* out_peer_vas,
                             void (*flush_cb)(void*) = nullptr,
                             void* flush_ctx = nullptr) {
    const bool cached_hit =
        (has_cached_peer_vas != nullptr && *has_cached_peer_vas && cached_peer_recv_vas != nullptr);
    switch (detail::select_direct_va_mode(allow_dynamic_va_exchange, cached_hit)) {
      case detail::DirectVaMode::RegTable: {
        using Lookup = detail::RegisteredBufferTable::LookupStatus;
        Lookup st = Lookup::NotRegistered;
        {
          std::lock_guard<std::mutex> rlk(comm_mu);
          st = reg_table.try_resolve_all_peer_vas(recv_addr, recv_bytes, world_size, out_peer_vas);
        }
        if (st == Lookup::Hit) return;
        if (st == Lookup::OutOfBoundsOverflow) {
          throw std::invalid_argument(
              "Comm: recv address range overflows registered collective buffer");
        }
        throw std::invalid_argument(
            "Comm: hot-patched > 64 KiB PatchSlot recv buffer must be collectively registered "
            "via Comm::register_buffer() (zero hidden staging)");
      }
      case detail::DirectVaMode::Cached:
        for (uint32_t p = 0u; p < world_size; ++p) {
          out_peer_vas[p] = cached_peer_recv_vas[p];
        }
        return;
      case detail::DirectVaMode::DynamicExchange:
        if (flush_cb) flush_cb(flush_ctx);
        exchange_peer_recv_vas(recv_addr, recv_bytes, out_peer_vas);
        if (has_cached_peer_vas && cached_peer_recv_vas) {
          for (uint32_t p = 0u; p < world_size; ++p) {
            cached_peer_recv_vas[p] = out_peer_vas[p];
          }
          *has_cached_peer_vas = true;
        }
        return;
    }
  }

  // Validates collective parameters, address ranges, disjointness, and registration bounds.
  // Always rejects null addresses, partial overlaps, and sub-slice overflows of registered
  // buffers; when `require_registered` is true (> 64 KiB hot-patched PatchSlot), also
  // requires full coverage in `reg_table` BEFORE Step 0.
  void validate_collective_addrs(CommOpKind kind, uint64_t send_addr, uint64_t recv_addr,
                                 size_t count, DType dtype, ReduceOp op,
                                 uint32_t root, bool require_registered) const {
    const char* name = comm_op_name(kind);
    const size_t eb = dtype_size(dtype);
    if (eb == 0u) {
      throw std::invalid_argument(std::string(name) + ": unsupported DType");
    }
    if (kind == CommOpKind::AllReduce || kind == CommOpKind::ReduceScatter) {
      if (dtype != DType::BF16) {
        throw std::invalid_argument(std::string(name) + ": supports DType::BF16 only");
      }
      if (op != ReduceOp::Sum) {
        throw std::invalid_argument(std::string(name) + ": supports ReduceOp::Sum only");
      }
    }
    if (kind == CommOpKind::Broadcast && root >= world_size) {
      throw std::invalid_argument("Comm::broadcast: root rank out of [0, world_size)");
    }
    if (count == 0u) return;

    size_t send_bytes = 0u, recv_bytes = 0u;
    bool allowed_inplace = false;
    if (kind == CommOpKind::AllReduce) {
      size_t off[8]{}, len[8]{};
      detail::split_chunks_bf16(count, world_size, off, len);
      send_bytes = checked_mul_bytes(count, eb, name);
      recv_bytes = send_bytes;
      allowed_inplace = (send_addr == recv_addr);
    } else if (kind == CommOpKind::ReduceScatter) {
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      recv_bytes = chunk_bytes;
      allowed_inplace = (recv_addr == send_addr + static_cast<uint64_t>(rank) * chunk_bytes);
    } else if (kind == CommOpKind::AllGather) {
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = chunk_bytes;
      recv_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      allowed_inplace = (send_addr == recv_addr + static_cast<uint64_t>(rank) * chunk_bytes);
    } else if (kind == CommOpKind::Broadcast) {
      send_bytes = checked_mul_bytes(count, eb, name);
      recv_bytes = send_bytes;
      allowed_inplace = (send_addr == recv_addr);
    } else {
      // AllToAll: strictly disjoint out-of-place
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      recv_bytes = send_bytes;
      allowed_inplace = false;
    }

    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument(std::string(name) + ": null device address");
    }
    if (send_bytes > std::numeric_limits<uint64_t>::max() - send_addr ||
        recv_bytes > std::numeric_limits<uint64_t>::max() - recv_addr) {
      throw std::invalid_argument(std::string(name) + ": device address range overflows uint64");
    }

    using Lookup = detail::RegisteredBufferTable::LookupStatus;
    uint64_t tmp_vas[kMaxWorldSize]{};
    Lookup s_st = Lookup::NotRegistered;
    Lookup r_st = Lookup::NotRegistered;
    {
      std::lock_guard<std::mutex> rlk(comm_mu);
      s_st = reg_table.try_resolve_all_peer_vas(send_addr, send_bytes, world_size, tmp_vas);
      r_st = reg_table.try_resolve_all_peer_vas(recv_addr, recv_bytes, world_size, tmp_vas);
    }
    if (s_st == Lookup::OutOfBoundsOverflow || r_st == Lookup::OutOfBoundsOverflow) {
      throw std::invalid_argument(
          std::string(name) + ": address sub-slice overflows registered collective buffer");
    }
    if (require_registered && r_st != Lookup::Hit) {
      throw std::invalid_argument(
          std::string(name) +
          ": hot-patched > 64 KiB PatchSlot recv buffer is not registered via Comm::register_buffer()");
    }
    if (!allowed_inplace && intervals_overlap_u64(send_addr, send_bytes, recv_addr, recv_bytes)) {
      if (kind == CommOpKind::AllToAll) {
        throw std::invalid_argument(
            "Comm::all_to_all: send and recv must be completely disjoint (out-of-place)");
      }
      throw std::invalid_argument(
          std::string(name) +
          ": send and recv must use canonical in-place layout or be completely disjoint");
    }
  }

  template <typename DbContainer>
  static void write_wqe(detail::QpLink& ql, uint64_t lva, uint64_t rva, uint32_t bytes,
                        uint64_t rsob_addr, uint32_t red_cfg,
                        uint64_t local_ack_sob_addr,
                        DbContainer& dbs) {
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

  template <typename DbContainer>
  void ring_dbs_on_comm_arc(const DbContainer& dbs) {
    for (const auto& db : dbs) {
      StreamInternalAccess::emit_lbw_write(comm_stream, db.db_lbu + 0ULL, db.sq_pi);
      StreamInternalAccess::emit_lbw_write(comm_stream, db.db_lbu + 4ULL, db.qpn);
    }
  }

  void emit_comm_wait_frontier(const detail::LongSoRef* wait_refs, size_t num_wait_refs) {
    detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> merged;
    for (size_t wi = 0u; wi < num_wait_refs; ++wi) {
      merged.merge(wait_refs[wi]);
    }
    merged.merge_from(prev_inbox_consumer_frontier);
    const detail::LongSoRef self_lso = StreamInternalAccess::current_long_so(comm_stream);
    for (size_t wi = 0u; wi < merged.size(); ++wi) {
      const detail::LongSoRef& wref = merged.data()[wi];
      if (!wref.valid()) continue;
      // Same Comm stream is already strictly FIFO-ordered on hardware.
      if (wref.sm_idx == self_lso.sm_idx && wref.so_idx == self_lso.so_idx) continue;
      StreamInternalAccess::emit_wait_long_so(
          comm_stream, wref, fence_dep, /*submit_now=*/false);
    }
  }

  void emit_small_inbox_reduce_tpc(Stream& compute_stream,
                                   AddrRef send, AddrRef recv,
                                   size_t count, bool is_inplace,
                                   SrfArg slot_base_srf) const {
    const uint32_t c32 = static_cast<uint32_t>(count);
    const uint32_t inbox_rows = static_cast<uint32_t>(kNumSyncSlots * (world_size - 1u));
    std::vector<TensorDesc> descs;
    descs.reserve(is_inplace ? 2u : 3u);
    descs.push_back(TensorDesc::contiguous(
        send, DType::BF16, is_inplace ? Access::ReadWrite : Access::Read, {c32}));
    descs.push_back(TensorDesc::read(
                        AddrRef(inbox_buf.dev_addr), DType::BF16,
                        {kSmallArStrideElems, inbox_rows})
                        .with_accessed_bytes(
                            static_cast<uint64_t>(world_size - 1u) * count * 2ull));
    if (!is_inplace) {
      descs.push_back(TensorDesc::write(recv, DType::BF16, {c32}));
    }

    const uint32_t n_tiles = (c32 + 127u) / 128u;
    const uint32_t box_x = std::max<uint32_t>(1u, (n_tiles + 23u) / 24u);
    TpcLaunchParams lp{};
    lp.grid = {n_tiles, 1u, 1u, 1u, 1u};
    lp.box = {box_x, 1u, 1u, 1u, 1u};
    lp.srfs = {slot_base_srf};
    lp.small_vlm = true;
    compute_stream.tpc(is_inplace ? small_ar_inplace_kern : small_ar_oop_kern, descs, lp);
  }

  uint64_t ensure_reduce_scratch(size_t need_bytes) {
    size_t prev_size = 0u;
    {
      std::lock_guard<std::mutex> rlk(comm_mu);
      if (!reduce_scratch_bufs.empty()) {
        prev_size = reduce_scratch_bufs.back().size;
        if (prev_size >= need_bytes) {
          return reduce_scratch_bufs.back().dev_addr;
        }
      }
    }
    const size_t aligned_need = std::max<size_t>(65536u, (need_bytes + 255u) & ~size_t(255u));
    size_t alloc_bytes = aligned_need;
    if (prev_size > 0u && prev_size <= std::numeric_limits<size_t>::max() / 2u) {
      alloc_bytes = std::max(alloc_bytes, prev_size * 2u);
    }
    Buffer buf = dev.impl().alloc_from_pool(
        dev.impl().pool_hbm, alloc_bytes, 256u, /*track_external=*/false);
    RegBufExchange my_ex{buf.dev_addr, static_cast<uint64_t>(alloc_bytes)};
    std::vector<RegBufExchange> all_ex(world_size);
    {
      std::lock_guard<std::mutex> vlk(va_mu);
      oob_allgather(&my_ex, all_ex.data(), sizeof(RegBufExchange));
    }
    std::vector<uint64_t> peer_vas(world_size, 0u);
    for (uint32_t r = 0u; r < world_size; ++r) {
      if (all_ex[r].bytes != all_ex[0].bytes || all_ex[r].dev_addr == 0u) {
        throw std::runtime_error(
            "Comm: mismatched internal deterministic-reduce scratch allocation across ranks");
      }
      peer_vas[r] = all_ex[r].dev_addr;
    }
    const uint64_t va = buf.dev_addr;
    {
      std::lock_guard<std::mutex> rlk(comm_mu);
      // Reserve BEFORE registering so push_back cannot throw and leave a dangling reg_table entry.
      reduce_scratch_bufs.reserve(reduce_scratch_bufs.size() + 1u);
      reg_table.register_entry(va, alloc_bytes, std::move(peer_vas));
      reduce_scratch_bufs.push_back(std::move(buf));
    }
    return va;
  }

  void emit_reduce_2d_tpc(Stream& compute_stream,
                          uint64_t scratch_va,
                          AddrRef out_shard,
                          uint32_t my_elems,
                          DType dtype) const {
    if (my_elems == 0u) return;
    std::vector<TensorDesc> descs;
    descs.reserve(2u);
    descs.push_back(TensorDesc::read(AddrRef(scratch_va), dtype, {my_elems, world_size}));
    descs.push_back(TensorDesc::write(out_shard, dtype, {my_elems}));

    const uint32_t vec_w = (dtype == DType::BF16) ? 128u : 64u;
    const uint32_t n_tiles = (my_elems + vec_w - 1u) / vec_w;
    const uint32_t box_x = std::max<uint32_t>(1u, (n_tiles + 23u) / 24u);
    TpcLaunchParams lp{};
    lp.grid = {n_tiles, 1u, 1u, 1u, 1u};
    lp.box = {box_x, 1u, 1u, 1u, 1u};
    lp.small_vlm = true;
    compute_stream.tpc(dtype == DType::BF16 ? reduce_2d_bf16_kern : reduce_2d_fp32_kern,
                       descs, lp);
  }

  // Pure RDMA-Write (red_op=0) + 24-TPC canonical ascending-rank FP32 reduction pipeline
  // for BF16 ReduceMode::DeterministicFp32 and native DType::FP32 (AllReduce & ReduceScatter).
  // Reuses existing AllToAllV (red_op=0) -> 24-TPC FP32 reduce -> [AllGatherV (red_op=0)]
  // identically in Eager, GraphExec capture, and PatchSlot replay.
  void dispatch_deterministic_reduce(const std::shared_ptr<Impl>& self_sp,
                                     Stream& stream,
                                     CommOpKind kind,
                                     AddrRef send,
                                     AddrRef recv,
                                     size_t count,
                                     DType dtype,
                                     ReduceOp op) {
    const char* name = comm_op_name(kind);
    if (StreamInternalAccess::device(stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    if (stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(
          std::string(name) +
          ": deterministic FP32 / native FP32 reduction requires a Compute stream");
    }
    if (dtype != DType::BF16 && dtype != DType::FP32) {
      throw std::invalid_argument(
          std::string(name) + ": supports DType::BF16 and DType::FP32 only");
    }
    if (op != ReduceOp::Sum) {
      throw std::invalid_argument(std::string(name) + ": supports ReduceOp::Sum only");
    }
    if (count == 0u) return;

    // Small BF16 AllReduce (<= 64 KiB, count >= world_size): 1-RTT Direct-Inbox already uses
    // pure RDMA-Write (red_op=0) + 24-TPC canonical ascending-rank FP32 reduction!
    if (kind == CommOpKind::AllReduce && dtype == DType::BF16 &&
        count >= world_size && count <= kSmallArMaxBytes / 2u) {
      dispatch_public_collective(self_sp, stream, CommOpKind::AllReduce,
                                 send, recv, count, dtype, op);
      return;
    }

    const size_t eb = dtype_size(dtype);
    size_t off[8]{}, len[8]{};
    size_t s_len[8]{}, r_len[8]{};
    size_t send_bytes = 0u, recv_bytes = 0u;
    size_t my_chunk_bytes = 0u, max_chunk_bytes = 0u;
    bool is_canonical_inplace = false;
    AddrRef out_shard{};

    if (kind == CommOpKind::AllReduce) {
      detail::split_chunks_typed(count, eb, world_size, off, len);
      send_bytes = checked_mul_bytes(count, eb, name);
      recv_bytes = send_bytes;
      my_chunk_bytes = len[rank];
      for (uint32_t r = 0u; r < world_size; ++r) {
        s_len[r] = len[r];
        r_len[r] = my_chunk_bytes;
        max_chunk_bytes = std::max(max_chunk_bytes, len[r]);
      }
      is_canonical_inplace = same_addr_ref(send, recv);
      out_shard = checked_addr_add(recv, off[rank], name);
    } else {
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      recv_bytes = chunk_bytes;
      my_chunk_bytes = chunk_bytes;
      max_chunk_bytes = chunk_bytes;
      for (uint32_t r = 0u; r < world_size; ++r) {
        off[r] = static_cast<size_t>(r) * chunk_bytes;
        len[r] = chunk_bytes;
        s_len[r] = chunk_bytes;
        r_len[r] = chunk_bytes;
      }
      is_canonical_inplace = same_addr_ref(recv, checked_addr_add(send, off[rank], name));
      out_shard = recv;
    }

    const size_t my_elems_sz = my_chunk_bytes / eb;
    if (my_elems_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument(std::string(name) + ": per-rank shard exceeds INT32_MAX elements");
    }
    const size_t scratch_need = checked_mul_bytes(max_chunk_bytes, world_size, name);

    // Pre-flight validation BEFORE touching collective scratch allocation or Stream/Graph!
    validate_variable_wqe_budget(CommOpKind::AllToAllV, s_len, r_len);
    if (kind == CommOpKind::AllReduce) {
      validate_variable_wqe_budget(CommOpKind::AllGatherV, len, len);
    }
    const uint64_t comm_att_gid = StreamInternalAccess::comm_attached_graph_id(comm_stream);
    if (stream.is_capturing()) {
      const uint64_t comp_gid = StreamInternalAccess::capture_graph_id(stream);
      if (comm_att_gid != 0u && comm_att_gid != comp_gid) {
        throw std::logic_error(
            std::string(name) +
            ": cannot capture collective while this Comm's stream() is attached to another active capture");
      }
      StreamInternalAccess::validate_capture_addr_ref(stream, send);
      StreamInternalAccess::validate_capture_addr_ref(stream, recv);
      if (!is_canonical_inplace) {
        const detail::Interval iv_s = detail::Interval::make(send, send_bytes);
        const detail::Interval iv_r = detail::Interval::make(recv, recv_bytes);
        if (iv_s.domain == iv_r.domain && iv_s.overlaps_same_domain(iv_r)) {
          throw std::invalid_argument(
              "Disjointness violation: overlapping intervals within the same address domain");
        }
      }
    } else {
      if (send.is_patched() || recv.is_patched()) {
        throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
      }
      if (comm_att_gid != 0u) {
        throw std::logic_error(
            std::string(name) +
            ": cannot execute collective while this Comm's stream() is attached to an active capture");
      }
      if (send.addr == 0u || recv.addr == 0u) {
        throw std::invalid_argument(std::string(name) + ": null device address");
      }
      if (send_bytes > std::numeric_limits<uint64_t>::max() - send.addr ||
          recv_bytes > std::numeric_limits<uint64_t>::max() - recv.addr) {
        throw std::invalid_argument(std::string(name) + ": device address range overflows uint64");
      }
      if (!is_canonical_inplace && intervals_overlap_u64(send.addr, send_bytes, recv.addr, recv_bytes)) {
        throw std::invalid_argument(
            std::string(name) +
            ": send and recv must use canonical in-place layout or be completely disjoint");
      }
    }

    const uint64_t scratch_va = ensure_reduce_scratch(scratch_need);

    if (stream.is_capturing() && !is_canonical_inplace) {
      stream.require_disjoint(send, send_bytes, recv, recv_bytes);
    }

    // Step 1: Pure RDMA-Write (red_op=0) scatter of all P shards into registered `scratch_va`.
    dispatch_public_collective_v(self_sp, stream, CommOpKind::AllToAllV,
                                 send, AddrRef(scratch_va), s_len, r_len, nullptr,
                                 DType::UINT8, ReduceOp::Sum);

    // Step 2: 24-TPC canonical ascending-rank [0..P-1] FP32 reduction -> `out_shard`.
    if (my_elems_sz > 0u) {
      emit_reduce_2d_tpc(stream, scratch_va, out_shard, static_cast<uint32_t>(my_elems_sz), dtype);
    }

    // Step 3 (AllReduce only): Pure RDMA-Write (red_op=0) canonical in-place AllGatherV.
    if (kind == CommOpKind::AllReduce) {
      dispatch_public_collective_v(self_sp, stream, CommOpKind::AllGatherV,
                                   out_shard, recv, len, len, nullptr,
                                   DType::UINT8, ReduceOp::Sum);
      if (!stream.is_capturing()) {
        std::lock_guard<std::mutex> clk(comm_mu);
        stats.num_all_reduces += 1u;
      }
    }
  }

  // Unified 2..8-card 1-RTT Direct-Inbox small-message BF16 AllReduce NIC push:
  // Zero Phase 2 AllGather, zero heap allocations, and zero Phase 0 RTR whenever
  // `slot != last_used_slot` (true for all Eager calls and all multi-AR GraphExecs).
  // When `fixed_slot >= 0` (captured GraphExec), the TPC reducer embeds `slot_base`
  // as an immutable constant SRF so all Compute descriptors stay in on-card HBM.
  Event enqueue_small_inbox(uint64_t send_addr, uint64_t recv_addr,
                            size_t count, DType dtype, ReduceOp op,
                            const detail::LongSoRef* wait_refs,
                            size_t num_wait_refs,
                            int32_t fixed_slot,
                            uint32_t* out_slot_base = nullptr,
                            bool submit_now = true,
                            void (*flush_cb)(void*) = nullptr,
                            void* flush_ctx = nullptr) {
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          "Comm::all_reduce: cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    validate_collective_addrs(CommOpKind::AllReduce, send_addr, recv_addr, count, dtype, op,
                              /*root=*/0u, /*require_registered=*/false);

    const size_t bytes = count * 2u;
    const int max_l = (bytes <= kSmallArSingleLinkBytes) ? 1 : 3;
    size_t off[3]{}, len[3]{};
    const int nl = detail::stripe_bytes(bytes, max_l, off, len);
    const uint32_t wqes_per_peer = static_cast<uint32_t>(nl);

    // Reserve conservatively (+1 WQE on link 0 per peer for possible RTR) so `slot` and
    // `need_rtr` can be read atomically after `ensure_wqe_and_ccb_capacity_locked` (which
    // may temporarily drop `comm_mu` while draining hardware).
    std::array<std::array<uint32_t, 3>, kMaxWorldSize> cap_wqes{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      cap_wqes[p][0] += 1u;
      for (int l = 0; l < nl; ++l) {
        cap_wqes[p][static_cast<size_t>(l)] += 1u;
      }
    }
    std::unique_lock<std::mutex> lk(comm_mu);
    ensure_wqe_and_ccb_capacity_locked(lk, cap_wqes, flush_cb, flush_ctx);
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          "Comm::all_reduce: cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    const size_t slot =
        (fixed_slot >= 0)
            ? (static_cast<size_t>(fixed_slot) % kNumSyncSlots)
            : static_cast<size_t>((last_used_slot + 1) % static_cast<int32_t>(kNumSyncSlots));
    const bool need_rtr = (static_cast<int32_t>(slot) == last_used_slot);
    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need_wqes = cap_wqes;
    if (!need_rtr) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p != rank) need_wqes[p][0] -= 1u;
      }
    }
    const uint32_t round_pi_start = StreamInternalAccess::ccb_pi(comm_stream);
    CommEnqueueGuard enq_guard(comm_stream);

    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    if (out_slot_base) {
      *out_slot_base = static_cast<uint32_t>(slot * (world_size - 1u));
    }

    const detail::SobRef loc_rtr = slot_rtr_sob(slot);
    const detail::SobRef loc_p1 = slot_p1_sob(slot);
    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = 2u * (world_size - 1u) * wqes_per_peer;

    SmallVec<PendingDb, 8> dbs_p0;
    if (need_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].links[0], rtr_dummy_buf.dev_addr, peers[p].rtr_dummy_va,
                  kRtrMsgBytes, peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u,
                  /*local_ack_sob_addr=*/0u, dbs_p0);
      }
    }

    SmallVec<PendingDb, 32> dbs_p1;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      const uint32_t dst_row =
          static_cast<uint32_t>(slot * (world_size - 1u)) + detail::peer_slot_for(p, rank);
      const uint64_t rva_base =
          peers[p].inbox_va + static_cast<uint64_t>(dst_row) * kSmallArMaxBytes;
      for (int l = 0; l < nl; ++l) {
        write_wqe(peers[p].links[static_cast<size_t>(l)],
                  send_addr + off[l], rva_base + off[l],
                  static_cast<uint32_t>(len[l]),
                  peers[p].p1_sob_addr[slot], /*red_cfg=*/0u,
                  loc_p1.mmio_addr(), dbs_p1);
      }
    }
    host_wqe_sfence();

    emit_comm_wait_frontier(wait_refs, num_wait_refs);
    const uint64_t prof_sid =
        dev.impl().profiler_hw.active_session_id.load(std::memory_order_acquire);
    detail::LongSoRef prof_start_ref{};
    detail::LongSoRef prof_rtr_ref{};
    if (prof_sid != 0ull) {
      (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
      prof_start_ref = StreamInternalAccess::current_long_so(comm_stream);
    }
    if (need_rtr) {
      ring_dbs_on_comm_arc(dbs_p0);
      StreamInternalAccess::emit_wait_gp_sob(
          comm_stream, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
          /*auto_dec=*/true, /*submit_now=*/false);
      if (prof_sid != 0ull) {
        (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
        prof_rtr_ref = StreamInternalAccess::current_long_so(comm_stream);
      }
    }
    ring_dbs_on_comm_arc(dbs_p1);
    StreamInternalAccess::emit_wait_gp_sob(
        comm_stream, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
        /*auto_dec=*/true, /*submit_now=*/false);

    const uint64_t target =
        StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
    if (prof_sid != 0ull && prof_start_ref.valid()) {
      const detail::LongSoRef prof_end_ref = StreamInternalAccess::current_long_so(comm_stream);
      const uint64_t tx_bytes = static_cast<uint64_t>(world_size - 1u) * bytes;
      detail::profiler_stage_comm_hw_interval(
          dev.impl(), prof_sid, prof_start_ref, prof_end_ref, tx_bytes, prof_rtr_ref);
    }
    if (submit_now) {
      (void)flush_comm_stream_with_profiler_locked();
    }

    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        posted_wqes[p][li] += need_wqes[p][li];
      }
    }
    inflight_rounds.push_back(RoundRecord{target, round_pi_start, posted_wqes});
    enq_guard.committed = true;
    stats.num_all_reduces += 1u;
    stats.num_collectives += 1u;
    return StreamInternalAccess::record_no_flush(comm_stream);
  }

  // Unified 1-way Broadcast(root) engine for BOTH small Direct-Inbox (<= 64 KiB, zero
  // registration, zero OOB) and large direct peer-to-peer RDMA (> 64 KiB, 3-link line rate).
  // Protocol: non-root peers send 16B RTR -> root.rtr_sob[slot] after consuming any prior
  // inbox slot; root waits RTR then pushes `buf_addr` directly to peer inbox or peer recv VA.
  Event enqueue_broadcast(uint64_t buf_addr, size_t count, DType dtype, uint32_t root,
                          const detail::LongSoRef* wait_refs, size_t num_wait_refs,
                          bool use_inbox, int32_t fixed_slot,
                          bool* has_cached_peer_vas, uint64_t* cached_peer_recv_vas,
                          bool allow_dynamic_va_exchange,
                          uint64_t* out_inbox_row_byte_off = nullptr,
                          bool submit_now = true,
                          void (*flush_cb)(void*) = nullptr,
                          void* flush_ctx = nullptr) {
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm::broadcast: Device is permanently faulted (fail-stop)");
    }
    if (count == 0u) {
      std::lock_guard<std::mutex> lk(comm_mu);
      return StreamInternalAccess::record_no_flush(comm_stream);
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          "Comm::broadcast: cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    validate_collective_addrs(CommOpKind::Broadcast, buf_addr, buf_addr, count, dtype,
                              ReduceOp::Sum, root,
                              /*require_registered=*/!use_inbox && !allow_dynamic_va_exchange);

    const size_t bytes = count * dtype_size(dtype);
    uint64_t peer_recv_vas[kMaxWorldSize]{};
    if (!use_inbox) {
      resolve_peer_recv_vas(buf_addr, bytes, has_cached_peer_vas, cached_peer_recv_vas,
                            allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);
    }

    const int max_l = (use_inbox && bytes <= kSmallArSingleLinkBytes) ? 1 : 3;
    size_t off[3]{}, len[3]{};
    const int nl = detail::stripe_bytes(bytes, max_l, off, len);

    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need_wqes{};
    uint32_t wqes_per_peer = 0u;
    for (int l = 0; l < nl; ++l) {
      const uint32_t nw = static_cast<uint32_t>(
          (len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
      wqes_per_peer += nw;
      if (rank == root) {
        for (uint32_t p = 0u; p < world_size; ++p) {
          if (p == rank) continue;
          need_wqes[p][static_cast<size_t>(l)] += nw;
        }
      }
    }
    if (rank != root) {
      need_wqes[root][0] += 1u;  // 16B RTR -> root
    }

    std::unique_lock<std::mutex> lk(comm_mu);
    ensure_wqe_and_ccb_capacity_locked(lk, need_wqes, flush_cb, flush_ctx);
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm::broadcast: Device is permanently faulted (fail-stop)");
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          "Comm::broadcast: cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    const uint32_t round_pi_start = StreamInternalAccess::ccb_pi(comm_stream);
    CommEnqueueGuard enq_guard(comm_stream);

    const size_t slot =
        (fixed_slot >= 0)
            ? (static_cast<size_t>(fixed_slot) % kNumSyncSlots)
            : static_cast<size_t>((last_used_slot + 1) % static_cast<int32_t>(kNumSyncSlots));
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    if (out_inbox_row_byte_off && use_inbox && rank != root) {
      const uint32_t dst_row =
          static_cast<uint32_t>(slot * (world_size - 1u)) + detail::peer_slot_for(rank, root);
      *out_inbox_row_byte_off = static_cast<uint64_t>(dst_row) * kSmallArMaxBytes;
    }

    const detail::SobRef loc_rtr = slot_rtr_sob(slot);
    const detail::SobRef loc_p1 = slot_p1_sob(slot);

    SmallVec<PendingDb, 8> dbs_p0;
    SmallVec<PendingDb, 32> dbs_p1;
    if (rank == root) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        uint64_t rva_base = peer_recv_vas[p];
        if (use_inbox) {
          const uint32_t dst_row =
              static_cast<uint32_t>(slot * (world_size - 1u)) + detail::peer_slot_for(p, root);
          rva_base = peers[p].inbox_va + static_cast<uint64_t>(dst_row) * kSmallArMaxBytes;
        }
        for (int l = 0; l < nl; ++l) {
          size_t cur = off[l];
          size_t left = len[l];
          while (left > 0u) {
            const uint32_t chunk =
                static_cast<uint32_t>(std::min<size_t>(left, detail::kSuMaxWqeBytes));
            write_wqe(peers[p].links[static_cast<size_t>(l)],
                      buf_addr + cur, rva_base + cur, chunk,
                      peers[p].p1_sob_addr[slot], /*red_cfg=*/0u,
                      loc_p1.mmio_addr(), dbs_p1);
            cur += chunk;
            left -= chunk;
          }
        }
      }
    } else {
      write_wqe(peers[root].links[0], rtr_dummy_buf.dev_addr, peers[root].rtr_dummy_va,
                kRtrMsgBytes, peers[root].rtr_sob_addr[slot], /*red_cfg=*/0u,
                /*local_ack_sob_addr=*/0u, dbs_p0);
    }
    host_wqe_sfence();

    emit_comm_wait_frontier(wait_refs, num_wait_refs);
    const uint64_t prof_sid =
        dev.impl().profiler_hw.active_session_id.load(std::memory_order_acquire);
    detail::LongSoRef prof_start_ref{};
    detail::LongSoRef prof_rtr_ref{};
    if (prof_sid != 0ull) {
      (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
      prof_start_ref = StreamInternalAccess::current_long_so(comm_stream);
    }
    if (rank == root) {
      StreamInternalAccess::emit_wait_gp_sob(
          comm_stream, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
          /*auto_dec=*/true, /*submit_now=*/false);
      if (prof_sid != 0ull) {
        (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
        prof_rtr_ref = StreamInternalAccess::current_long_so(comm_stream);
      }
      ring_dbs_on_comm_arc(dbs_p1);
      StreamInternalAccess::emit_wait_gp_sob(
          comm_stream, loc_p1, gp_mon,
          static_cast<uint16_t>((world_size - 1u) * wqes_per_peer), fence_p1,
          /*auto_dec=*/true, /*submit_now=*/false);
    } else {
      ring_dbs_on_comm_arc(dbs_p0);
      StreamInternalAccess::emit_wait_gp_sob(
          comm_stream, loc_p1, gp_mon, static_cast<uint16_t>(wqes_per_peer), fence_p1,
          /*auto_dec=*/true, /*submit_now=*/false);
    }

    const uint64_t target =
        StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
    if (prof_sid != 0ull && prof_start_ref.valid()) {
      const detail::LongSoRef prof_end_ref = StreamInternalAccess::current_long_so(comm_stream);
      const uint64_t tx_bytes =
          (rank == root) ? (static_cast<uint64_t>(world_size - 1u) * bytes) : 0ull;
      detail::profiler_stage_comm_hw_interval(
          dev.impl(), prof_sid, prof_start_ref, prof_end_ref, tx_bytes, prof_rtr_ref);
    }
    if (submit_now) {
      (void)flush_comm_stream_with_profiler_locked();
    }

    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        posted_wqes[p][li] += need_wqes[p][li];
      }
    }
    inflight_rounds.push_back(RoundRecord{target, round_pi_start, posted_wqes});
    enq_guard.committed = true;
    stats.num_collectives += 1u;
    return StreamInternalAccess::record_no_flush(comm_stream);
  }

  // Unified 1-phase (RS / AG / A2A) and 2-phase (AllReduce) direct full-mesh RDMA engine.
  // Emits Phase 0 RTR + Phase 1 (+ optional Phase 2) into `comm_stream` in ONE SCAL submit!
  // Every data phase carries local RoCE ACK completion into its GP SOB so completion proves
  // BOTH remote arrival into local recv AND full local NIC retirement of send reads.
  Event enqueue_phases(CommOpKind kind,
                       const SmallVec<PeerTransfer, 8>& p1_xfers,
                       uint32_t p1_rx_wqes,
                       const SmallVec<PeerTransfer, 8>& p2_xfers,
                       uint32_t p2_rx_wqes,
                       const detail::LongSoRef* wait_refs,
                       size_t num_wait_refs,
                       bool submit_now = true,
                       void (*flush_cb)(void*) = nullptr,
                       void* flush_ctx = nullptr,
                       bool count_in_stats = true) {
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          std::string(comm_op_name(kind)) +
          ": cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need_wqes{};
    // Phase 0 RTR: 1 WQE on link 0 to every peer p != rank
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p != rank) need_wqes[p][0] += 1u;
    }

    uint32_t p1_tx_wqes = 0u;
    for (const auto& xf : p1_xfers) {
      size_t off[3]{}, len[3]{};
      const int nl = detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint32_t nw = static_cast<uint32_t>(
            (len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
        need_wqes[xf.peer][static_cast<size_t>(l)] += nw;
        p1_tx_wqes += nw;
      }
    }

    uint32_t p2_tx_wqes = 0u;
    for (const auto& xf : p2_xfers) {
      size_t off[3]{}, len[3]{};
      const int nl = detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint32_t nw = static_cast<uint32_t>(
            (len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
        need_wqes[xf.peer][static_cast<size_t>(l)] += nw;
        p2_tx_wqes += nw;
      }
    }

    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = p1_rx_wqes + p1_tx_wqes;
    const uint32_t exp_p2 = p2_rx_wqes + p2_tx_wqes;
    if (exp_p1 > 0x7FFFu || exp_p2 > 0x7FFFu) {
      throw std::invalid_argument(
          std::string(comm_op_name(kind)) + ": message exceeds 15-bit GP SOB WQE count");
    }

    std::unique_lock<std::mutex> lk(comm_mu);
    ensure_wqe_and_ccb_capacity_locked(lk, need_wqes, flush_cb, flush_ctx);
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          std::string(comm_op_name(kind)) +
          ": cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    const uint32_t round_pi_start = StreamInternalAccess::ccb_pi(comm_stream);
    CommEnqueueGuard enq_guard(comm_stream);

    const size_t slot =
        static_cast<size_t>((last_used_slot + 1) % static_cast<int32_t>(kNumSyncSlots));
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    const detail::SobRef loc_rtr = slot_rtr_sob(slot);
    const detail::SobRef loc_p1  = slot_p1_sob(slot);
    const detail::SobRef loc_p2  = slot_p2_sob(slot);

    const auto wqe_t0 = std::chrono::steady_clock::now();
    SmallVec<PendingDb, 8> dbs_p0;
    SmallVec<PendingDb, 32> dbs_p1, dbs_p2;

    // Phase 0: 16B RTR to all peers in cyclic order -> peer rtr_sob[slot] += 1.
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      write_wqe(peers[p].links[0], rtr_dummy_buf.dev_addr, peers[p].rtr_dummy_va,
                kRtrMsgBytes, peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u,
                /*local_ack_sob_addr=*/0u, dbs_p0);
    }

    // Phase 1: Stripe every transfer across 3 links (remote p1_sob[slot] + local ACK -> loc_p1).
    for (const auto& xf : p1_xfers) {
      size_t off[3]{}, len[3]{};
      const int nl = detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t cur = off[l];
        size_t left = len[l];
        while (left > 0u) {
          const uint32_t chunk =
              static_cast<uint32_t>(std::min<size_t>(left, detail::kSuMaxWqeBytes));
          write_wqe(peers[xf.peer].links[static_cast<size_t>(l)],
                    xf.lva + cur, xf.rva + cur, chunk,
                    peers[xf.peer].p1_sob_addr[slot], xf.red_cfg,
                    loc_p1.mmio_addr(), dbs_p1);
          cur += chunk;
          left -= chunk;
        }
      }
    }

    // Optional Phase 2 (AllReduce AllGather phase: remote p2_sob[slot] + local ACK -> loc_p2).
    for (const auto& xf : p2_xfers) {
      size_t off[3]{}, len[3]{};
      const int nl = detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t cur = off[l];
        size_t left = len[l];
        while (left > 0u) {
          const uint32_t chunk =
              static_cast<uint32_t>(std::min<size_t>(left, detail::kSuMaxWqeBytes));
          write_wqe(peers[xf.peer].links[static_cast<size_t>(l)],
                    xf.lva + cur, xf.rva + cur, chunk,
                    peers[xf.peer].p2_sob_addr[slot], xf.red_cfg,
                    loc_p2.mmio_addr(), dbs_p2);
          cur += chunk;
          left -= chunk;
        }
      }
    }

    host_wqe_sfence();
    const auto wqe_t1 = std::chrono::steady_clock::now();
    stats.total_wqe_fill_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(wqe_t1 - wqe_t0).count());

    // Emit the entire autonomous collective into this Comm's scaleout_send ARC CCB (1 SCAL submit!).
    emit_comm_wait_frontier(wait_refs, num_wait_refs);
    const uint64_t prof_sid =
        dev.impl().profiler_hw.active_session_id.load(std::memory_order_acquire);
    detail::LongSoRef prof_start_ref{};
    detail::LongSoRef prof_rtr_ref{};
    if (prof_sid != 0ull) {
      (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
      prof_start_ref = StreamInternalAccess::current_long_so(comm_stream);
    }

    ring_dbs_on_comm_arc(dbs_p0);
    StreamInternalAccess::emit_wait_gp_sob(
        comm_stream, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
        /*auto_dec=*/true, /*submit_now=*/false);
    if (prof_sid != 0ull) {
      (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
      prof_rtr_ref = StreamInternalAccess::current_long_so(comm_stream);
    }

    if (exp_p1 > 0u) {
      if (!dbs_p1.empty()) {
        ring_dbs_on_comm_arc(dbs_p1);
      }
      StreamInternalAccess::emit_wait_gp_sob(
          comm_stream, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
          /*auto_dec=*/true, /*submit_now=*/false);
    }

    if (exp_p2 > 0u) {
      if (!dbs_p2.empty()) {
        ring_dbs_on_comm_arc(dbs_p2);
      }
      StreamInternalAccess::emit_wait_gp_sob(
          comm_stream, loc_p2, gp_mon, static_cast<uint16_t>(exp_p2), fence_p2,
          /*auto_dec=*/true, /*submit_now=*/false);
    }

    const uint64_t target =
        StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
    if (prof_sid != 0ull && prof_start_ref.valid()) {
      const detail::LongSoRef prof_end_ref = StreamInternalAccess::current_long_so(comm_stream);
      uint64_t tx_bytes = 0ull;
      for (const auto& xf : p1_xfers) tx_bytes += xf.bytes;
      for (const auto& xf : p2_xfers) tx_bytes += xf.bytes;
      detail::profiler_stage_comm_hw_interval(
          dev.impl(), prof_sid, prof_start_ref, prof_end_ref, tx_bytes, prof_rtr_ref);
    }
    if (submit_now) {
      (void)flush_comm_stream_with_profiler_locked();
    }

    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        posted_wqes[p][li] += need_wqes[p][li];
      }
    }
    inflight_rounds.push_back(RoundRecord{target, round_pi_start, posted_wqes});
    enq_guard.committed = true;
    if (count_in_stats) {
      if (kind == CommOpKind::AllReduce) {
        stats.num_all_reduces += 1u;
      }
      stats.num_collectives += 1u;
    }

    return StreamInternalAccess::record_no_flush(comm_stream);
  }

  // Executes one pipelined chunk on pre-registered `channel_buf[slot]` (0 host VA exchange).
  // Ordering proof:
  //   - WAR on channel_buf[slot]: `prev_consumer` is merged into `comm_stream`'s wait frontier
  //     strictly BEFORE Phase 0 RTR, so no peer can RDMA-write slot until prior EDMA unpack finishes.
  //   - RAW on channel_buf[slot]: `stream` waits on `comm_ref` strictly BEFORE EDMA unpack.
  //   - WAW on channel_buf[slot]: `stream` waits on `prev_comm_ref` strictly BEFORE self-init EDMA.
  //   - Send-buffer lifetime & all-zero completion contract when `unpack_fn` emits 0 EDMA ops
  //     (e.g., IDLE 0-row rank, all-zero round, or Broadcast root): final chunk emits
  //     `emit_wait_long_so` + `record_pending_wait` on `stream`.
  // Caller holds `channel_mu`.
  template <typename InitSelfFn, typename UnpackFn>
  void execute_channel_chunk(Stream& stream,
                             CommOpKind kind,
                             const SmallVec<PeerTransfer, 8>& p1_xfers,
                             uint32_t p1_rx_wqes,
                             const SmallVec<PeerTransfer, 8>& p2_xfers,
                             uint32_t p2_rx_wqes,
                             size_t slot,
                             bool count_in_stats,
                             bool is_last_chunk,
                             bool prof_on,
                             size_t prof_total_send_bytes,
                             uint64_t prof_pre_ns,
                             InitSelfFn&& init_self_fn,
                             UnpackFn&& unpack_fn) {
    const uint64_t slot_va = channel_buf.dev_addr + slot * channel_slot_bytes;
    detail::LongSoRef prev_comm_ref{};
    detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> prev_consumer{};
    {
      std::lock_guard<std::mutex> lk(comm_mu);
      prev_comm_ref = channel_slot_comm_ref[slot];
      prev_consumer = channel_slot_consumer_frontier[slot];
    }

    if (init_self_fn(stream, slot_va, prev_comm_ref)) {
      StreamInternalAccess::flush_eager_batch(stream);
    }

    detail::LongSoFrontier<detail::kNumPhysicalQueueSlots> wait_f =
        StreamInternalAccess::collect_frontier(stream);
    wait_f.merge_from(prev_consumer);

    Event ev_comm = enqueue_phases(
        kind, p1_xfers, p1_rx_wqes, p2_xfers, p2_rx_wqes,
        wait_f.data(), wait_f.size(), /*submit_now=*/true,
        /*flush_cb=*/nullptr, /*flush_ctx=*/nullptr, count_in_stats);
    const detail::LongSoRef comm_ref = StreamInternalAccess::event_long_so(ev_comm);
    {
      std::lock_guard<std::mutex> lk(comm_mu);
      if (comm_ref.valid()) {
        channel_slot_comm_ref[slot] = comm_ref;
      }
    }

    const bool did_unpack = unpack_fn(stream, slot_va, comm_ref, is_last_chunk);
    if (did_unpack) {
      StreamInternalAccess::flush_eager_batch(stream);
      const detail::LongSoRef consumer_lso = StreamInternalAccess::current_long_so(stream);
      std::lock_guard<std::mutex> lk(comm_mu);
      channel_slot_consumer_frontier[slot].merge(consumer_lso);
      return;
    }

    if (is_last_chunk && comm_ref.valid()) {
      StreamInternalAccess::ensure_ccb_space(stream, 512u);
      StreamInternalAccess::emit_wait_long_so(
          stream, comm_ref,
          StreamInternalAccess::hw_wait_fence_id(stream),
          /*submit_now=*/!prof_on);
      if (prof_on) {
        StreamInternalAccess::profiler_record_sync_eager_comm(
            stream, prof_total_send_bytes, prof_pre_ns, /*do_submit=*/true);
      }
      {
        std::lock_guard<std::mutex> lk(comm_mu);
        stats.total_scal_submits += 1u;
      }
      StreamInternalAccess::record_pending_wait(stream, std::move(ev_comm));
    }
  }

  // Pipelined zero-VA-exchange Eager collective on a Compute stream (`channel_slot_bytes > 0`).
  void run_pipelined_channel_collective(Stream& stream,
                                        CommOpKind kind,
                                        uint64_t send_addr,
                                        uint64_t recv_addr,
                                        size_t count,
                                        DType dtype,
                                        uint32_t root,
                                        size_t send_bytes,
                                        bool prof_on) {
    const size_t eb = dtype_size(dtype);
    const uint64_t prof_pre_ns = prof_on ? detail::monotonic_now_ns() : 0ull;
    std::lock_guard<std::mutex> ch_lk(channel_mu);

    // Local Compute EDMA in AllReduce / ReduceScatter reads `send_addr` directly, so `stream`
    // MUST inherit `comm_stream`'s full hardware frontier first (e.g. Fork(Comm A) -> Comm B).
    if (kind == CommOpKind::AllReduce || kind == CommOpKind::ReduceScatter) {
      Event ev_c;
      {
        std::lock_guard<std::mutex> clk(comm_mu);
        ev_c = comm_stream.record();
      }
      stream.wait(ev_c);
    }

    if (kind == CommOpKind::AllReduce) {
      size_t off[8]{}, len[8]{};
      detail::split_chunks_bf16(count, world_size, off, len);
      size_t max_len = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) max_len = std::max(max_len, len[p]);
      const size_t per_peer_cap = (channel_slot_bytes / world_size) & ~size_t(255u);
      size_t chunk_idx = 0u;
      for (size_t cur = 0u; cur < max_len; cur += per_peer_cap, ++chunk_idx) {
        const bool is_last = (cur + per_peer_cap >= max_len);
        size_t c_len[8]{};
        for (uint32_t p = 0u; p < world_size; ++p) {
          c_len[p] = (cur < len[p]) ? std::min(per_peer_cap, len[p] - cur) : 0u;
        }
        const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
        const uint64_t slot_va = channel_buf.dev_addr + slot * channel_slot_bytes;
        SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
        uint32_t p1_rx_wqes = 0u, p2_rx_wqes = 0u;
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          const uint64_t peer_slot_va = peers[p].channel_va + slot * channel_slot_bytes;
          if (c_len[p] > 0u) {
            p1_xfers.push_back(PeerTransfer{
                p, send_addr + off[p] + cur, peer_slot_va + p * per_peer_cap,
                c_len[p], detail::kRedBf16Add});
            p2_rx_wqes += detail::count_striped_wqes(c_len[p], peers[p].num_links);
          }
          if (c_len[rank] > 0u) {
            p1_rx_wqes += detail::count_striped_wqes(c_len[rank], peers[p].num_links);
            p2_xfers.push_back(PeerTransfer{
                p, slot_va + rank * per_peer_cap, peer_slot_va + rank * per_peer_cap,
                c_len[rank], /*red_cfg=*/0u});
          }
        }
        execute_channel_chunk(
            stream, kind, p1_xfers, p1_rx_wqes, p2_xfers, p2_rx_wqes,
            slot, /*count_in_stats=*/(chunk_idx == 0u), is_last, prof_on, send_bytes, prof_pre_ns,
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& prev_comm) -> bool {
              if (c_len[rank] == 0u) return false;
              if (prev_comm.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, prev_comm, StreamInternalAccess::hw_wait_fence_id(st), false);
              }
              st.edma_copy(AddrRef(s_va + rank * per_peer_cap),
                           AddrRef(send_addr + off[rank] + cur), c_len[rank]);
              return true;
            },
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& comm_ref, bool last) -> bool {
              if (comm_ref.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, comm_ref, StreamInternalAccess::hw_wait_fence_id(st), false);
                if (prof_on && last) {
                  StreamInternalAccess::profiler_record_sync_eager_comm(
                      st, send_bytes, prof_pre_ns, /*do_submit=*/false);
                }
              }
              bool any = false;
              st.run_batched([&]() {
                for (uint32_t p = 0u; p < world_size; ++p) {
                  if (c_len[p] > 0u) {
                    st.edma_copy(AddrRef(recv_addr + off[p] + cur),
                                 AddrRef(s_va + p * per_peer_cap), c_len[p]);
                    any = true;
                  }
                }
              });
              return any;
            });
      }
      return;
    }

    if (kind == CommOpKind::ReduceScatter) {
      const size_t chunk_bytes = count * eb;
      size_t chunk_idx = 0u;
      for (size_t cur = 0u; cur < chunk_bytes; cur += channel_slot_bytes, ++chunk_idx) {
        const bool is_last = (cur + channel_slot_bytes >= chunk_bytes);
        const size_t c_len = std::min(channel_slot_bytes, chunk_bytes - cur);
        const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
        SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
        uint32_t p1_rx_wqes = 0u;
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          const uint64_t peer_slot_va = peers[p].channel_va + slot * channel_slot_bytes;
          p1_xfers.push_back(PeerTransfer{
              p, send_addr + static_cast<size_t>(p) * chunk_bytes + cur, peer_slot_va,
              c_len, detail::kRedBf16Add});
          p1_rx_wqes += detail::count_striped_wqes(c_len, peers[p].num_links);
        }
        execute_channel_chunk(
            stream, kind, p1_xfers, p1_rx_wqes, p2_xfers, 0u,
            slot, /*count_in_stats=*/(chunk_idx == 0u), is_last, prof_on, send_bytes, prof_pre_ns,
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& prev_comm) -> bool {
              if (prev_comm.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, prev_comm, StreamInternalAccess::hw_wait_fence_id(st), false);
              }
              st.edma_copy(AddrRef(s_va),
                           AddrRef(send_addr + static_cast<size_t>(rank) * chunk_bytes + cur),
                           c_len);
              return true;
            },
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& comm_ref, bool last) -> bool {
              if (comm_ref.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, comm_ref, StreamInternalAccess::hw_wait_fence_id(st), false);
                if (prof_on && last) {
                  StreamInternalAccess::profiler_record_sync_eager_comm(
                      st, send_bytes, prof_pre_ns, /*do_submit=*/false);
                }
              }
              st.edma_copy(AddrRef(recv_addr + cur), AddrRef(s_va), c_len);
              return true;
            });
      }
      return;
    }

    if (kind == CommOpKind::Broadcast) {
      const size_t total_bytes = count * eb;
      size_t chunk_idx = 0u;
      for (size_t cur = 0u; cur < total_bytes; cur += channel_slot_bytes, ++chunk_idx) {
        const bool is_last = (cur + channel_slot_bytes >= total_bytes);
        const size_t c_len = std::min(channel_slot_bytes, total_bytes - cur);
        const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
        SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
        uint32_t p1_rx_wqes = 0u;
        if (rank == root) {
          for (uint32_t step = 1u; step < world_size; ++step) {
            const uint32_t p = (rank + step) % world_size;
            p1_xfers.push_back(PeerTransfer{
                p, send_addr + cur, peers[p].channel_va + slot * channel_slot_bytes,
                c_len, /*red_cfg=*/0u});
          }
        } else {
          p1_rx_wqes = detail::count_striped_wqes(c_len, peers[root].num_links);
        }
        execute_channel_chunk(
            stream, kind, p1_xfers, p1_rx_wqes, p2_xfers, 0u,
            slot, /*count_in_stats=*/(chunk_idx == 0u), is_last, prof_on, send_bytes, prof_pre_ns,
            [&](Stream&, uint64_t, const detail::LongSoRef&) -> bool { return false; },
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& comm_ref, bool last) -> bool {
              if (rank == root) return false;
              if (comm_ref.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, comm_ref, StreamInternalAccess::hw_wait_fence_id(st), false);
                if (prof_on && last) {
                  StreamInternalAccess::profiler_record_sync_eager_comm(
                      st, send_bytes, prof_pre_ns, /*do_submit=*/false);
                }
              }
              st.edma_copy(AddrRef(recv_addr + cur), AddrRef(s_va), c_len);
              return true;
            });
      }
      return;
    }

    // AllGather and AllToAll: uniform `chunk_bytes` per peer; pack peer p's slice at p * per_peer_cap.
    const size_t chunk_bytes = count * eb;
    const size_t per_peer_cap = (channel_slot_bytes / world_size) & ~size_t(255u);
    size_t chunk_idx = 0u;
    for (size_t cur = 0u; cur < chunk_bytes; cur += per_peer_cap, ++chunk_idx) {
      const bool is_last = (cur + per_peer_cap >= chunk_bytes);
      const size_t c_len = std::min(per_peer_cap, chunk_bytes - cur);
      const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
      SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
      uint32_t p1_rx_wqes = 0u;
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        const uint64_t peer_slot_va = peers[p].channel_va + slot * channel_slot_bytes;
        const uint64_t lva = (kind == CommOpKind::AllGather)
                                 ? (send_addr + cur)
                                 : (send_addr + static_cast<size_t>(p) * chunk_bytes + cur);
        p1_xfers.push_back(PeerTransfer{
            p, lva, peer_slot_va + rank * per_peer_cap, c_len, /*red_cfg=*/0u});
        p1_rx_wqes += detail::count_striped_wqes(c_len, peers[p].num_links);
      }
      execute_channel_chunk(
          stream, kind, p1_xfers, p1_rx_wqes, p2_xfers, 0u,
          slot, /*count_in_stats=*/(chunk_idx == 0u), is_last, prof_on, send_bytes, prof_pre_ns,
          [&](Stream&, uint64_t, const detail::LongSoRef&) -> bool { return false; },
          [&](Stream& st, uint64_t s_va, const detail::LongSoRef& comm_ref, bool last) -> bool {
            if (comm_ref.valid()) {
              StreamInternalAccess::ensure_ccb_space(st, 512u);
              StreamInternalAccess::emit_wait_long_so(
                  st, comm_ref, StreamInternalAccess::hw_wait_fence_id(st), false);
              if (prof_on && last) {
                StreamInternalAccess::profiler_record_sync_eager_comm(
                    st, send_bytes, prof_pre_ns, /*do_submit=*/false);
              }
            }
            bool any = false;
            st.run_batched([&]() {
              for (uint32_t p = 0u; p < world_size; ++p) {
                if (p == rank) continue;
                st.edma_copy(AddrRef(recv_addr + static_cast<size_t>(p) * chunk_bytes + cur),
                             AddrRef(s_va + p * per_peer_cap), c_len);
                any = true;
              }
            });
            return any;
          });
    }
  }

  // Pipelined zero-VA-exchange Eager variable-length collective (AllGatherV & ReduceScatterV),
  // supporting arbitrary mixtures of 0-byte IDLE ranks and preserving all-zero RTR + LongSO
  // completion semantics (`comm_protocol.hpp:463`).
  void run_pipelined_channel_collective_v(Stream& stream,
                                          CommOpKind kind,
                                          uint64_t send_addr,
                                          uint64_t recv_addr,
                                          const size_t s_off[8],
                                          const size_t r_off[8],
                                          const size_t r_len[8],
                                          size_t send_bytes,
                                          bool prof_on) {
    const uint64_t prof_pre_ns = prof_on ? detail::monotonic_now_ns() : 0ull;
    std::lock_guard<std::mutex> ch_lk(channel_mu);

    size_t max_r = 0u;
    for (uint32_t p = 0u; p < world_size; ++p) max_r = std::max(max_r, r_len[p]);
    if (max_r == 0u) {
      // All-zero round: still execute Phase 0 RTR consensus, advance LongSO, and count collective.
      const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
      SmallVec<PeerTransfer, 8> empty_xfers;
      execute_channel_chunk(
          stream, kind, empty_xfers, 0u, empty_xfers, 0u,
          slot, /*count_in_stats=*/true, /*is_last_chunk=*/true,
          prof_on, 0u, prof_pre_ns,
          [&](Stream&, uint64_t, const detail::LongSoRef&) -> bool { return false; },
          [&](Stream&, uint64_t, const detail::LongSoRef&, bool) -> bool { return false; });
      return;
    }

    if (kind == CommOpKind::ReduceScatterV) {
      // Local Compute EDMA reads `send_addr` directly, so inherit `comm_stream` frontier first.
      {
        Event ev_c;
        {
          std::lock_guard<std::mutex> clk(comm_mu);
          ev_c = comm_stream.record();
        }
        stream.wait(ev_c);
      }
      size_t chunk_idx = 0u;
      for (size_t cur = 0u; cur < max_r; cur += channel_slot_bytes, ++chunk_idx) {
        const bool is_last = (cur + channel_slot_bytes >= max_r);
        size_t c_len[8]{};
        for (uint32_t p = 0u; p < world_size; ++p) {
          c_len[p] = (cur < r_len[p]) ? std::min(channel_slot_bytes, r_len[p] - cur) : 0u;
        }
        const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
        SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
        uint32_t p1_rx_wqes = 0u;
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          if (c_len[p] > 0u) {
            p1_xfers.push_back(PeerTransfer{
                p, send_addr + s_off[p] + cur,
                peers[p].channel_va + slot * channel_slot_bytes,
                c_len[p], detail::kRedBf16Add});
          }
          if (c_len[rank] > 0u) {
            p1_rx_wqes += detail::count_striped_wqes(c_len[rank], peers[p].num_links);
          }
        }
        execute_channel_chunk(
            stream, kind, p1_xfers, p1_rx_wqes, p2_xfers, 0u,
            slot, /*count_in_stats=*/(chunk_idx == 0u), is_last, prof_on, send_bytes, prof_pre_ns,
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& prev_comm) -> bool {
              if (c_len[rank] == 0u) return false;
              if (prev_comm.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, prev_comm, StreamInternalAccess::hw_wait_fence_id(st), false);
              }
              st.edma_copy(AddrRef(s_va), AddrRef(send_addr + s_off[rank] + cur), c_len[rank]);
              return true;
            },
            [&](Stream& st, uint64_t s_va, const detail::LongSoRef& comm_ref, bool last) -> bool {
              if (c_len[rank] == 0u) return false;
              if (comm_ref.valid()) {
                StreamInternalAccess::ensure_ccb_space(st, 512u);
                StreamInternalAccess::emit_wait_long_so(
                    st, comm_ref, StreamInternalAccess::hw_wait_fence_id(st), false);
                if (prof_on && last) {
                  StreamInternalAccess::profiler_record_sync_eager_comm(
                      st, send_bytes, prof_pre_ns, /*do_submit=*/false);
                }
              }
              st.edma_copy(AddrRef(recv_addr + cur), AddrRef(s_va), c_len[rank]);
              return true;
            });
      }
      return;
    }

    // AllGatherV: pack peer p's slice at p * per_peer_cap inside channel_buf[slot].
    const size_t per_peer_cap = (channel_slot_bytes / world_size) & ~size_t(255u);
    size_t chunk_idx = 0u;
    for (size_t cur = 0u; cur < max_r; cur += per_peer_cap, ++chunk_idx) {
      const bool is_last = (cur + per_peer_cap >= max_r);
      size_t c_len[8]{};
      for (uint32_t p = 0u; p < world_size; ++p) {
        c_len[p] = (cur < r_len[p]) ? std::min(per_peer_cap, r_len[p] - cur) : 0u;
      }
      const size_t slot = static_cast<size_t>((channel_slot_rr++) % kChannelSlots);
      SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
      uint32_t p1_rx_wqes = 0u;
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        if (c_len[rank] > 0u) {
          p1_xfers.push_back(PeerTransfer{
              p, send_addr + cur,
              peers[p].channel_va + slot * channel_slot_bytes + rank * per_peer_cap,
              c_len[rank], /*red_cfg=*/0u});
        }
        if (c_len[p] > 0u) {
          p1_rx_wqes += detail::count_striped_wqes(c_len[p], peers[p].num_links);
        }
      }
      execute_channel_chunk(
          stream, kind, p1_xfers, p1_rx_wqes, p2_xfers, 0u,
          slot, /*count_in_stats=*/(chunk_idx == 0u), is_last, prof_on, send_bytes, prof_pre_ns,
          [&](Stream&, uint64_t, const detail::LongSoRef&) -> bool { return false; },
          [&](Stream& st, uint64_t s_va, const detail::LongSoRef& comm_ref, bool last) -> bool {
            bool any_peer = false;
            for (uint32_t p = 0u; p < world_size; ++p) {
              if (p != rank && c_len[p] > 0u) any_peer = true;
            }
            if (!any_peer) return false;
            if (comm_ref.valid()) {
              StreamInternalAccess::ensure_ccb_space(st, 512u);
              StreamInternalAccess::emit_wait_long_so(
                  st, comm_ref, StreamInternalAccess::hw_wait_fence_id(st), false);
              if (prof_on && last) {
                StreamInternalAccess::profiler_record_sync_eager_comm(
                    st, send_bytes, prof_pre_ns, /*do_submit=*/false);
              }
            }
            st.run_batched([&]() {
              for (uint32_t p = 0u; p < world_size; ++p) {
                if (p == rank || c_len[p] == 0u) continue;
                st.edma_copy(AddrRef(recv_addr + r_off[p] + cur),
                             AddrRef(s_va + p * per_peer_cap), c_len[p]);
              }
            });
            return true;
          });
    }
  }

  Event enqueue_collective(CommOpKind kind, uint64_t send_addr, uint64_t recv_addr,
                           size_t count, DType dtype, ReduceOp op, uint32_t root,
                           const detail::LongSoRef* wait_refs,
                           size_t num_wait_refs,
                           bool* has_cached_peer_vas = nullptr,
                           uint64_t* cached_peer_recv_vas = nullptr,
                           bool allow_dynamic_va_exchange = true,
                           bool submit_now = true,
                           void (*flush_cb)(void*) = nullptr,
                           void* flush_ctx = nullptr) {
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
    }
    if (count == 0u) {
      std::lock_guard<std::mutex> clk(comm_mu);
      return StreamInternalAccess::record_no_flush(comm_stream);
    }
    if (kind == CommOpKind::Broadcast) {
      return enqueue_broadcast(send_addr, count, dtype, root, wait_refs, num_wait_refs,
                               /*use_inbox=*/false, /*fixed_slot=*/-1,
                               has_cached_peer_vas, cached_peer_recv_vas,
                               allow_dynamic_va_exchange, nullptr,
                               submit_now, flush_cb, flush_ctx);
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          std::string(comm_op_name(kind)) +
          ": cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    validate_collective_addrs(kind, send_addr, recv_addr, count, dtype, op, root,
                              /*require_registered=*/!allow_dynamic_va_exchange);

    const size_t eb = dtype_size(dtype);
    uint64_t peer_recv_vas[kMaxWorldSize]{};
    SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
    uint32_t p1_rx_wqes = 0u, p2_rx_wqes = 0u;

    if (kind == CommOpKind::AllReduce) {
      size_t off[8]{}, len[8]{};
      detail::split_chunks_bf16(count, world_size, off, len);
      const size_t total_bytes = count * 2u;
      resolve_peer_recv_vas(recv_addr, total_bytes, has_cached_peer_vas, cached_peer_recv_vas,
                            allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);

      const uint32_t w_own = detail::count_striped_wqes(len[rank], 3);
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        const uint64_t peer_recv = peer_recv_vas[p];
        p1_xfers.push_back(PeerTransfer{
            p, send_addr + off[p], peer_recv + off[p], len[p], detail::kRedBf16Add});
        p1_rx_wqes += w_own;

        p2_xfers.push_back(PeerTransfer{
            p, recv_addr + off[rank], peer_recv + off[rank], len[rank], /*red_cfg=*/0u});
        p2_rx_wqes += detail::count_striped_wqes(len[p], 3);
      }
    } else if (kind == CommOpKind::ReduceScatter) {
      const size_t chunk_bytes = count * eb;
      const size_t total_bytes = chunk_bytes * world_size;
      const bool cached_hit =
          (has_cached_peer_vas != nullptr && *has_cached_peer_vas && cached_peer_recv_vas != nullptr);
      const bool inplace =
          (recv_addr == send_addr + static_cast<uint64_t>(rank) * chunk_bytes);
      if (detail::select_direct_va_mode(allow_dynamic_va_exchange, cached_hit) ==
              detail::DirectVaMode::RegTable &&
          inplace) {
        using Lookup = detail::RegisteredBufferTable::LookupStatus;
        uint64_t send_bases[kMaxWorldSize]{};
        bool send_reg = false;
        {
          std::lock_guard<std::mutex> rlk(comm_mu);
          send_reg = (reg_table.try_resolve_all_peer_vas(
                          send_addr, total_bytes, world_size, send_bases) == Lookup::Hit);
        }
        if (send_reg) {
          for (uint32_t p = 0u; p < world_size; ++p) {
            peer_recv_vas[p] = send_bases[p] + static_cast<uint64_t>(p) * chunk_bytes;
          }
        } else {
          resolve_peer_recv_vas(recv_addr, chunk_bytes, has_cached_peer_vas, cached_peer_recv_vas,
                                allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);
        }
      } else {
        resolve_peer_recv_vas(recv_addr, chunk_bytes, has_cached_peer_vas, cached_peer_recv_vas,
                              allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);
      }
      const uint32_t w_chunk = detail::count_striped_wqes(chunk_bytes, 3);
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        p1_xfers.push_back(PeerTransfer{
            p, send_addr + static_cast<uint64_t>(p) * chunk_bytes, peer_recv_vas[p],
            chunk_bytes, detail::kRedBf16Add});
        p1_rx_wqes += w_chunk;
      }
    } else if (kind == CommOpKind::AllGather) {
      const size_t chunk_bytes = count * eb;
      const size_t total_bytes = chunk_bytes * world_size;
      resolve_peer_recv_vas(recv_addr, total_bytes, has_cached_peer_vas, cached_peer_recv_vas,
                            allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);
      const uint32_t w_chunk = detail::count_striped_wqes(chunk_bytes, 3);
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        p1_xfers.push_back(PeerTransfer{
            p, send_addr, peer_recv_vas[p] + static_cast<uint64_t>(rank) * chunk_bytes,
            chunk_bytes, /*red_cfg=*/0u});
        p1_rx_wqes += w_chunk;
      }
    } else {
      // AllToAll: rank r sends chunk p -> peer p's slot r
      const size_t chunk_bytes = count * eb;
      const size_t total_bytes = chunk_bytes * world_size;
      resolve_peer_recv_vas(recv_addr, total_bytes, has_cached_peer_vas, cached_peer_recv_vas,
                            allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);
      const uint32_t w_chunk = detail::count_striped_wqes(chunk_bytes, 3);
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        p1_xfers.push_back(PeerTransfer{
            p, send_addr + static_cast<uint64_t>(p) * chunk_bytes,
            peer_recv_vas[p] + static_cast<uint64_t>(rank) * chunk_bytes,
            chunk_bytes, /*red_cfg=*/0u});
        p1_rx_wqes += w_chunk;
      }
    }

    return enqueue_phases(kind, p1_xfers, p1_rx_wqes, p2_xfers, p2_rx_wqes,
                          wait_refs, num_wait_refs, submit_now, flush_cb, flush_ctx);
  }

  void validate_variable_wqe_budget(CommOpKind kind,
                                    const size_t* send_bytes_arr,
                                    const size_t* recv_bytes_arr) const {
    const char* name = comm_op_name(kind);
    size_t s_off[8]{}, s_len[8]{}, s_tot = 0u;
    size_t r_off[8]{}, r_len[8]{}, r_tot = 0u;
    detail::compute_var_byte_offsets(world_size, send_bytes_arr, 1u, s_off, s_len, s_tot, name);
    detail::compute_var_byte_offsets(world_size, recv_bytes_arr, 1u, r_off, r_len, r_tot, name);

    size_t tx_peer[8]{}, rx_peer[8]{};
    if (kind == CommOpKind::AllGatherV) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        tx_peer[p] = s_len[rank];
        rx_peer[p] = r_len[p];
      }
    } else if (kind == CommOpKind::ReduceScatterV) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        tx_peer[p] = r_len[p];
        rx_peer[p] = r_len[rank];
      }
    } else {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        tx_peer[p] = s_len[p];
        rx_peer[p] = r_len[p];
      }
    }

    int peer_nlinks[8]{};
    uint32_t peer_wq[8]{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      peer_nlinks[p] = peers[p].num_links;
      uint32_t min_wq = kQpWqSize;
      for (int l = 0; l < peers[p].num_links; ++l) {
        if (peers[p].links[static_cast<size_t>(l)].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links[static_cast<size_t>(l)].wq_size);
        }
      }
      peer_wq[p] = min_wq;
    }
    (void)detail::validate_static_variable_wqe_budget(
        name, rank, world_size, tx_peer, rx_peer, peer_nlinks, peer_wq);
  }

  void validate_collective_v_addrs(CommOpKind kind, uint64_t send_addr, uint64_t recv_addr,
                                   const size_t* send_bytes_arr, const size_t* recv_bytes_arr,
                                   DType dtype, ReduceOp op, bool require_registered) const {
    const char* name = comm_op_name(kind);
    if (kind == CommOpKind::ReduceScatterV) {
      if (dtype != DType::BF16) {
        throw std::invalid_argument(
            "Comm::reduce_scatter_v: hardware In-NIC reduction supports DType::BF16 only");
      }
      if (op != ReduceOp::Sum) {
        throw std::invalid_argument(
            "Comm::reduce_scatter_v: hardware In-NIC reduction supports ReduceOp::Sum only");
      }
      for (uint32_t r = 0u; r < world_size; ++r) {
        if ((send_bytes_arr[r] % 2u) != 0u || (recv_bytes_arr[r] % 2u) != 0u) {
          throw std::invalid_argument(
              "Comm::reduce_scatter_v: byte lengths must be multiples of 2 (BF16)");
        }
      }
    }
    size_t s_off[8]{}, s_len[8]{}, s_tot = 0u;
    size_t r_off[8]{}, r_len[8]{}, r_tot = 0u;
    detail::compute_var_byte_offsets(world_size, send_bytes_arr, 1u, s_off, s_len, s_tot, name);
    detail::compute_var_byte_offsets(world_size, recv_bytes_arr, 1u, r_off, r_len, r_tot, name);

    size_t send_bytes = 0u, recv_bytes = 0u;
    bool allowed_inplace = false;
    if (kind == CommOpKind::AllGatherV) {
      send_bytes = s_len[rank];
      recv_bytes = r_tot;
      allowed_inplace = (send_bytes == 0u) ||
                        (recv_addr != 0u && send_addr == recv_addr + r_off[rank]);
    } else if (kind == CommOpKind::ReduceScatterV) {
      send_bytes = s_tot;
      recv_bytes = r_len[rank];
      allowed_inplace = (recv_bytes == 0u) ||
                        (send_addr != 0u && recv_addr == send_addr + s_off[rank]);
    } else {
      if (send_bytes_arr[rank] != recv_bytes_arr[rank]) {
        throw std::invalid_argument(
            "Comm::all_to_all_v: send_bytes[rank] must equal recv_bytes[rank]");
      }
      send_bytes = s_tot;
      recv_bytes = r_tot;
      allowed_inplace = false;
    }

    if (send_bytes > 0u && send_addr == 0u) {
      throw std::invalid_argument(std::string(name) + ": null send device address");
    }
    if (recv_bytes > 0u && recv_addr == 0u) {
      throw std::invalid_argument(std::string(name) + ": null recv device address");
    }
    if ((send_bytes > 0u && send_bytes > std::numeric_limits<uint64_t>::max() - send_addr) ||
        (recv_bytes > 0u && recv_bytes > std::numeric_limits<uint64_t>::max() - recv_addr)) {
      throw std::invalid_argument(std::string(name) + ": device address range overflows uint64");
    }

    using Lookup = detail::RegisteredBufferTable::LookupStatus;
    uint64_t tmp_vas[kMaxWorldSize]{};
    {
      std::lock_guard<std::mutex> rlk(comm_mu);
      if (send_bytes > 0u) {
        const Lookup s_st = reg_table.try_resolve_all_peer_vas(send_addr, send_bytes, world_size, tmp_vas);
        if (s_st == Lookup::OutOfBoundsOverflow) {
          throw std::invalid_argument(
              std::string(name) + ": send sub-slice overflows registered collective buffer");
        }
      }
      if (recv_bytes > 0u) {
        const Lookup r_st = reg_table.try_resolve_all_peer_vas(recv_addr, recv_bytes, world_size, tmp_vas);
        if (r_st == Lookup::OutOfBoundsOverflow) {
          throw std::invalid_argument(
              std::string(name) + ": recv sub-slice overflows registered collective buffer");
        }
        if (require_registered && r_st != Lookup::Hit) {
          const bool reg_inplace_rs =
              (kind == CommOpKind::ReduceScatterV && allowed_inplace &&
               reg_table.is_registered(send_addr, send_bytes));
          if (!reg_inplace_rs) {
            throw std::invalid_argument(
                std::string(name) +
                ": hot-patched PatchSlot recv buffer is not registered via Comm::register_buffer()");
          }
        }
      }
      if (kind == CommOpKind::ReduceScatterV && s_tot > 0u && recv_bytes == 0u &&
          recv_addr != 0u && require_registered) {
        size_t max_peer_recv = 0u;
        for (uint32_t p = 0u; p < world_size; ++p) {
          if (r_len[p] > max_peer_recv) max_peer_recv = r_len[p];
        }
        const bool inplace_rs =
            (recv_addr == send_addr + s_off[rank] && reg_table.is_registered(send_addr, s_tot));
        if (max_peer_recv > 0u && !inplace_rs &&
            reg_table.try_resolve_all_peer_vas(
                recv_addr, max_peer_recv, world_size, tmp_vas) != Lookup::Hit) {
          throw std::invalid_argument(
              std::string(name) +
              ": hot-patched PatchSlot recv buffer must be registered for max peer slice "
              "via Comm::register_buffer()");
        }
      }
    }
    if (!allowed_inplace && send_bytes > 0u && recv_bytes > 0u &&
        intervals_overlap_u64(send_addr, send_bytes, recv_addr, recv_bytes)) {
      throw std::invalid_argument(
          std::string(name) +
          ": send and recv must use canonical in-place layout or be completely disjoint");
    }
  }

  Event enqueue_collective_v(CommOpKind kind, uint64_t send_addr, uint64_t recv_addr,
                             const size_t* send_bytes_arr, const size_t* recv_bytes_arr,
                             DType dtype, ReduceOp op,
                             const detail::LongSoRef* wait_refs,
                             size_t num_wait_refs,
                             bool* has_cached_peer_vas = nullptr,
                             uint64_t* cached_peer_recv_vas = nullptr,
                             bool allow_dynamic_va_exchange = true,
                             bool submit_now = true,
                             void (*flush_cb)(void*) = nullptr,
                             void* flush_ctx = nullptr) {
    if (dev.is_faulted()) {
      throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
    }
    if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          std::string(comm_op_name(kind)) +
          ": cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    validate_collective_v_addrs(kind, send_addr, recv_addr, send_bytes_arr, recv_bytes_arr,
                                dtype, op, /*require_registered=*/!allow_dynamic_va_exchange);
    validate_variable_wqe_budget(kind, send_bytes_arr, recv_bytes_arr);

    const char* name = comm_op_name(kind);
    size_t s_off[8]{}, s_len[8]{}, s_tot = 0u;
    size_t r_off[8]{}, r_len[8]{}, r_tot = 0u;
    detail::compute_var_byte_offsets(world_size, send_bytes_arr, 1u, s_off, s_len, s_tot, name);
    detail::compute_var_byte_offsets(world_size, recv_bytes_arr, 1u, r_off, r_len, r_tot, name);

    uint64_t peer_recv_vas[kMaxWorldSize]{};
    SmallVec<PeerTransfer, 8> p1_xfers, p2_xfers;
    uint32_t p1_rx_wqes = 0u;

    if (kind == CommOpKind::AllGatherV) {
      if (r_tot > 0u) {
        resolve_peer_recv_vas(recv_addr, r_tot, has_cached_peer_vas, cached_peer_recv_vas,
                              allow_dynamic_va_exchange, peer_recv_vas, flush_cb, flush_ctx);
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          if (s_len[rank] > 0u) {
            p1_xfers.push_back(PeerTransfer{
                p, send_addr, peer_recv_vas[p] + r_off[rank], s_len[rank], /*red_cfg=*/0u});
          }
          if (r_len[p] > 0u) {
            p1_rx_wqes += detail::count_striped_wqes(r_len[p], peers[p].num_links);
          }
        }
      }
    } else if (kind == CommOpKind::ReduceScatterV) {
      if (s_tot > 0u) {
        const bool cached_hit =
            (has_cached_peer_vas != nullptr && *has_cached_peer_vas &&
             cached_peer_recv_vas != nullptr);
        switch (detail::select_direct_va_mode(allow_dynamic_va_exchange, cached_hit)) {
          case detail::DirectVaMode::RegTable: {
            size_t max_peer_recv = 0u;
            for (uint32_t p = 0u; p < world_size; ++p) {
              max_peer_recv = std::max(max_peer_recv, r_len[p]);
            }
            const bool inplace = (recv_addr != 0u && recv_addr == send_addr + s_off[rank]);
            using Lookup = detail::RegisteredBufferTable::LookupStatus;
            uint64_t send_bases[kMaxWorldSize]{};
            bool send_reg = false;
            bool recv_reg = false;
            {
              std::lock_guard<std::mutex> rlk(comm_mu);
              if (inplace) {
                send_reg = (reg_table.try_resolve_all_peer_vas(
                                send_addr, s_tot, world_size, send_bases) == Lookup::Hit);
              }
              if (!send_reg && recv_addr != 0u && max_peer_recv > 0u) {
                recv_reg = (reg_table.try_resolve_all_peer_vas(
                                recv_addr, max_peer_recv, world_size, peer_recv_vas) == Lookup::Hit);
              }
            }
            if (send_reg) {
              for (uint32_t p = 0u; p < world_size; ++p) {
                peer_recv_vas[p] = send_bases[p] + s_off[p];
              }
            } else if (!recv_reg) {
              throw std::invalid_argument(
                  "Comm::reduce_scatter_v: hot-patched PatchSlot recv buffer must be registered "
                  "via Comm::register_buffer()");
            }
            break;
          }
          case detail::DirectVaMode::Cached:
            for (uint32_t p = 0u; p < world_size; ++p) {
              peer_recv_vas[p] = cached_peer_recv_vas[p];
            }
            break;
          case detail::DirectVaMode::DynamicExchange:
            if (flush_cb) flush_cb(flush_ctx);
            exchange_peer_var_recv_vas(recv_addr, r_len[rank], r_len, peer_recv_vas);
            if (has_cached_peer_vas && cached_peer_recv_vas) {
              bool all_nonzero = true;
              for (uint32_t p = 0u; p < world_size; ++p) {
                if (peer_recv_vas[p] == 0ull) all_nonzero = false;
              }
              if (all_nonzero) {
                for (uint32_t p = 0u; p < world_size; ++p) {
                  cached_peer_recv_vas[p] = peer_recv_vas[p];
                }
                *has_cached_peer_vas = true;
              }
            }
            break;
        }
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          if (r_len[p] > 0u) {
            p1_xfers.push_back(PeerTransfer{
                p, send_addr + s_off[p], peer_recv_vas[p], r_len[p], detail::kRedBf16Add});
          }
          if (r_len[rank] > 0u) {
            p1_rx_wqes += detail::count_striped_wqes(r_len[rank], peers[p].num_links);
          }
        }
      }
    } else {
      // AllToAllV: unconditionally exchange peer recv layout unless cached on static GraphExec
      // so idle ranks (s_tot == 0 && r_tot == 0) stay strictly lockstep with active peers.
      if (has_cached_peer_vas && *has_cached_peer_vas && cached_peer_recv_vas) {
        for (uint32_t p = 0u; p < world_size; ++p) {
          peer_recv_vas[p] = cached_peer_recv_vas[p];
        }
      } else {
        if (flush_cb) flush_cb(flush_ctx);
        exchange_peer_a2av(recv_addr, r_off, r_len, s_len, peer_recv_vas);
        if (has_cached_peer_vas && cached_peer_recv_vas) {
          for (uint32_t p = 0u; p < world_size; ++p) {
            cached_peer_recv_vas[p] = peer_recv_vas[p];
          }
          *has_cached_peer_vas = true;
        }
      }
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        if (s_len[p] > 0u) {
          p1_xfers.push_back(PeerTransfer{
              p, send_addr + s_off[p], peer_recv_vas[p], s_len[p], /*red_cfg=*/0u});
        }
        if (r_len[p] > 0u) {
          p1_rx_wqes += detail::count_striped_wqes(r_len[p], peers[p].num_links);
        }
      }
    }

    return enqueue_phases(kind, p1_xfers, p1_rx_wqes, p2_xfers, 0u,
                          wait_refs, num_wait_refs, submit_now, flush_cb, flush_ctx);
  }

  void validate_static_wqe_budget(CommOpKind kind, size_t count, DType dtype,
                                  uint32_t root = 0u) const {
    if (count == 0u) return;
    const char* name = comm_op_name(kind);
    const size_t eb = dtype_size(dtype);
    int peer_nlinks[8]{};
    uint32_t peer_wq[8]{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      peer_nlinks[p] = peers[p].num_links;
      uint32_t min_wq = kQpWqSize;
      for (int l = 0; l < peers[p].num_links; ++l) {
        if (peers[p].links[static_cast<size_t>(l)].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links[static_cast<size_t>(l)].wq_size);
        }
      }
      peer_wq[p] = min_wq;
    }
    if (kind == CommOpKind::Broadcast) {
      const size_t total_bytes = checked_mul_bytes(count, eb, name);
      detail::validate_static_broadcast_wqe_budget(
          rank, world_size, root, total_bytes, peer_nlinks, peer_wq);
      return;
    }
    size_t chunk_len[8]{};
    bool is_two_phase = false;
    if (kind == CommOpKind::AllReduce) {
      size_t off[8]{};
      detail::split_chunks_bf16(count, world_size, off, chunk_len);
      is_two_phase = true;
    } else {
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      for (uint32_t r = 0u; r < world_size; ++r) {
        chunk_len[r] = chunk_bytes;
      }
    }
    detail::validate_static_collective_wqe_budget(
        name, is_two_phase, rank, world_size, chunk_len, peer_nlinks, peer_wq);
  }

  // Unified front-end dispatcher for all 4 public collective methods:
  //   Phase A: Pure zero-side-effect pre-flight validation (device, dtype/op, geometry,
  //            static QP/SOB WQE budget, stream & capture-attachment ownership,
  //            PatchSlot ownership, EDMA segment budget, Eager registered addresses).
  //   Phase B: Commit (only after ALL preconditions pass -> strict atomicity!).
  void dispatch_public_collective(const std::shared_ptr<Impl>& self_sp,
                                  Stream& stream, CommOpKind kind,
                                  AddrRef send, AddrRef recv,
                                  size_t count, DType dtype, ReduceOp op,
                                  uint32_t root = 0u) {
    // -------------------------------------------------------------------------
    // Phase A: Pure Pre-Flight Validation (ZERO mutations to any Stream/Graph)
    // -------------------------------------------------------------------------
    const char* name = comm_op_name(kind);
    if (StreamInternalAccess::device(stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    const size_t eb = dtype_size(dtype);
    if (eb == 0u) {
      throw std::invalid_argument(std::string(name) + ": unsupported DType");
    }
    if (kind == CommOpKind::AllReduce || kind == CommOpKind::ReduceScatter) {
      if (dtype != DType::BF16) {
        throw std::invalid_argument(std::string(name) + ": supports DType::BF16 only");
      }
      if (op != ReduceOp::Sum) {
        throw std::invalid_argument(std::string(name) + ": supports ReduceOp::Sum only");
      }
    }
    if (kind == CommOpKind::Broadcast && root >= world_size) {
      throw std::invalid_argument("Comm::broadcast: root rank out of [0, world_size)");
    }
    if (count == 0u) return;

    size_t send_bytes = 0u, recv_bytes = 0u;
    size_t self_src_off = 0u, self_dst_off = 0u, self_copy_bytes = 0u;
    bool is_canonical_inplace = false;

    if (kind == CommOpKind::AllReduce) {
      size_t off[8]{}, len[8]{};
      detail::split_chunks_bf16(count, world_size, off, len);
      send_bytes = checked_mul_bytes(count, eb, name);
      recv_bytes = send_bytes;
      self_src_off = off[rank];
      self_dst_off = off[rank];
      self_copy_bytes = len[rank];
      is_canonical_inplace = same_addr_ref(send, recv);
    } else if (kind == CommOpKind::ReduceScatter) {
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      recv_bytes = chunk_bytes;
      self_src_off = static_cast<size_t>(rank) * chunk_bytes;
      self_dst_off = 0u;
      self_copy_bytes = chunk_bytes;
      is_canonical_inplace = same_addr_ref(recv, checked_addr_add(send, self_src_off, name));
    } else if (kind == CommOpKind::AllGather) {
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = chunk_bytes;
      recv_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      self_src_off = 0u;
      self_dst_off = static_cast<size_t>(rank) * chunk_bytes;
      self_copy_bytes = chunk_bytes;
      is_canonical_inplace = same_addr_ref(send, checked_addr_add(recv, self_dst_off, name));
    } else if (kind == CommOpKind::Broadcast) {
      send_bytes = checked_mul_bytes(count, eb, name);
      recv_bytes = send_bytes;
      is_canonical_inplace = true;
    } else {
      // AllToAll: strictly out-of-place
      const size_t chunk_bytes = checked_mul_bytes(count, eb, name);
      send_bytes = checked_mul_bytes(chunk_bytes, world_size, name);
      recv_bytes = send_bytes;
      self_src_off = static_cast<size_t>(rank) * chunk_bytes;
      self_dst_off = static_cast<size_t>(rank) * chunk_bytes;
      self_copy_bytes = chunk_bytes;
      is_canonical_inplace = false;
    }

    // Static QP depth & 15-bit GP SOB capacity check BEFORE any EDMA / Graph / NIC touch.
    validate_static_wqe_budget(kind, count, dtype, root);

    const uint64_t comm_att_gid = StreamInternalAccess::comm_attached_graph_id(comm_stream);

    // 1. Explicit logical Comm stream (Eager overlap OR Fork-Join single-graph capture!).
    if (stream.kind() == StreamKind::Comm) {
      if (&stream != &comm_stream) {
        throw std::invalid_argument(std::string(name) + ": stream is not this Comm's stream()");
      }
      if (kind == CommOpKind::AllToAll) {
        throw std::invalid_argument(
            "Comm::all_to_all: requires a Compute stream (local self-chunk copy uses Compute EDMA)");
      }
      if (!is_canonical_inplace) {
        throw std::invalid_argument(
            std::string(name) +
            " on comm.stream(): requires canonical in-place layout; use a Compute stream for out-of-place");
      }
      if (comm_att_gid != 0u) {
        // Phase B (Forked capture): record_forked_comm_step validates PatchSlots & graph
        // liveness before mutating stream state (strong exception safety).
        CommStep step{};
        step.comm_wp = self_sp;
        step.comm_identity = this;
        step.device_uid = dev.impl().device_uid;
        step.kind = kind;
        step.send = send;
        step.recv = recv;
        step.count = count;
        step.send_bytes = send_bytes;
        step.recv_bytes = recv_bytes;
        step.dtype = dtype;
        step.op = op;
        step.root = root;
        StreamInternalAccess::record_forked_comm_step(stream, std::move(step));
        return;
      }
      if (send.is_patched() || recv.is_patched()) {
        throw std::invalid_argument(
            std::string(name) + ": PatchSlot is only valid during Compute capture");
      }
      (void)enqueue_collective(kind, send.addr, recv.addr, count, dtype, op, root,
                               /*wait_refs=*/nullptr, /*num_wait_refs=*/0u,
                               nullptr, nullptr, /*allow_dynamic_va_exchange=*/true);
      {
        std::lock_guard<std::mutex> clk(comm_mu);
        StreamInternalAccess::note_comm_stream_bytes(comm_stream, send_bytes);
      }
      return;
    }

    if (stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(
          std::string(name) + ": requires a Compute stream or Comm::stream()");
    }

    const bool use_small_inbox =
        (kind == CommOpKind::AllReduce &&
         stream.kind() == StreamKind::Compute &&
         dtype == DType::BF16 && op == ReduceOp::Sum &&
         count > 0u && send_bytes <= kSmallArMaxBytes);
    const bool use_small_broadcast =
        (kind == CommOpKind::Broadcast &&
         stream.kind() == StreamKind::Compute &&
         count > 0u && send_bytes <= kSmallArMaxBytes);

    // 2. Compute Stream Capture -> composite single GraphExec (supports PatchSlot hot-patching!).
    if (stream.is_capturing()) {
      const uint64_t comp_gid = StreamInternalAccess::capture_graph_id(stream);
      if (comm_att_gid != 0u && comm_att_gid != comp_gid) {
        throw std::logic_error(
            std::string(name) +
            ": cannot capture collective while this Comm's stream() is attached to another active capture");
      }
      // Pre-validate PatchSlot ownership, disjointness, and EDMA segment budget BEFORE
      // mutating the capture Graph (zero pollution on failure!).
      StreamInternalAccess::validate_capture_addr_ref(stream, send);
      StreamInternalAccess::validate_capture_addr_ref(stream, recv);
      SelfCopyPlan sc{};
      if (!is_canonical_inplace) {
        const detail::Interval iv_s = detail::Interval::make(send, send_bytes);
        const detail::Interval iv_r = detail::Interval::make(recv, recv_bytes);
        if (iv_s.domain == iv_r.domain && iv_s.overlaps_same_domain(iv_r)) {
          throw std::invalid_argument(
              "Disjointness violation: overlapping intervals within the same address domain");
        }
        if (!use_small_inbox) {
          sc = prepare_self_copy(is_canonical_inplace, send, recv,
                                 self_src_off, self_dst_off, self_copy_bytes, name);
          if (sc.needed) {
            if (sc.edma_ops > kMaxGraphEdmaOps) {
              throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
            }
            if ((!sc.src.is_patched() &&
                 (sc.src.addr == 0u ||
                  sc.src.addr > UINT64_MAX - (sc.bytes - 1u) ||
                  detail::range_touches_host_pmmu(sc.src.addr, sc.src.addr + sc.bytes - 1u))) ||
                (!sc.dst.is_patched() &&
                 (sc.dst.addr == 0u ||
                  sc.dst.addr > UINT64_MAX - (sc.bytes - 1u) ||
                  detail::range_touches_host_pmmu(sc.dst.addr, sc.dst.addr + sc.bytes - 1u)))) {
              throw std::invalid_argument(
                  std::string(name) + ": Compute EDMA self-copy requires non-null device HBM/SRAM addresses");
            }
          }
        }
      }
      if (use_small_broadcast && rank != root && !recv.is_patched() && send_bytes > 0u &&
          (recv.addr == 0u ||
           recv.addr > UINT64_MAX - (send_bytes - 1u) ||
           detail::range_touches_host_pmmu(recv.addr, recv.addr + send_bytes - 1u))) {
        throw std::invalid_argument(
            "Comm::broadcast: Compute EDMA recv requires non-null device HBM/SRAM address");
      }

      // Phase B (Commit Capture): all preconditions verified!
      if (!is_canonical_inplace) {
        if (sc.needed && comm_att_gid == comp_gid) {
          // Mixed Fork -> Sequential out-of-place: wait for comm_stream's upstream Comm
          // frontier BEFORE local Compute EDMA reads `send` / writes `recv`!
          StreamInternalAccess::join_comm_frontier_into_compute(stream, comm_stream);
        }
        stream.require_disjoint(send, send_bytes, recv, recv_bytes);
        if (sc.needed) {
          stream.edma_copy(sc.dst, sc.src, sc.bytes);
        }
      }
      CommStep step{};
      step.comm_wp = self_sp;
      step.comm_identity = this;
      step.device_uid = dev.impl().device_uid;
      step.kind = kind;
      step.send = send;
      step.recv = recv;
      step.count = count;
      step.send_bytes = send_bytes;
      step.recv_bytes = recv_bytes;
      step.dtype = dtype;
      step.op = op;
      step.root = root;
      if (use_small_inbox) {
        const uint32_t fixed_slot =
            StreamInternalAccess::next_comm_inbox_slot(stream, this) %
            static_cast<uint32_t>(kNumSyncSlots);
        const uint32_t slot_base = fixed_slot * (world_size - 1u);
        step.use_small_inbox = true;
        step.small_inbox_slot = static_cast<uint8_t>(fixed_slot);
        StreamInternalAccess::record_captured_comm_step(stream, comm_stream, std::move(step));
        emit_small_inbox_reduce_tpc(stream, send, recv, count, is_canonical_inplace,
                                    SrfArg(slot_base));
      } else if (use_small_broadcast) {
        const uint32_t fixed_slot =
            StreamInternalAccess::next_comm_inbox_slot(stream, this) %
            static_cast<uint32_t>(kNumSyncSlots);
        step.use_small_broadcast = true;
        step.small_inbox_slot = static_cast<uint8_t>(fixed_slot);
        StreamInternalAccess::record_captured_comm_step(stream, comm_stream, std::move(step));
        if (rank != root) {
          const uint32_t dst_row =
              fixed_slot * (world_size - 1u) + detail::peer_slot_for(rank, root);
          const uint64_t row_va =
              inbox_buf.dev_addr + static_cast<uint64_t>(dst_row) * kSmallArMaxBytes;
          stream.edma_copy(recv, AddrRef(row_va), send_bytes);
        }
      } else {
        StreamInternalAccess::record_captured_comm_step(stream, comm_stream, std::move(step));
      }
      return;
    }

    // 3. Eager mode on Compute stream -> hardware Compute -> Comm -> Compute fence (0 host wait!).
    if (send.is_patched() || recv.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    if (comm_att_gid != 0u) {
      throw std::logic_error(
          std::string(name) +
          ": cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    validate_collective_addrs(kind, send.addr, recv.addr, count, dtype, op, root,
                              /*require_registered=*/false);
    StreamInternalAccess::flush_eager_batch(stream);
    const bool prof_on = StreamInternalAccess::has_profiler(stream);

    if (use_small_inbox) {
      const uint64_t prof_pre_ns = prof_on ? detail::monotonic_now_ns() : 0ull;
      const auto frontier = StreamInternalAccess::collect_frontier(stream);
      uint32_t slot_base = 0u;
      Event ev_comm = enqueue_small_inbox(
          send.addr, recv.addr, count, dtype, op,
          frontier.data(), frontier.size(), /*fixed_slot=*/-1, &slot_base);
      const detail::LongSoRef comm_ref = StreamInternalAccess::event_long_so(ev_comm);
      if (comm_ref.valid()) {
        StreamInternalAccess::ensure_ccb_space(stream, 512u);
        StreamInternalAccess::emit_wait_long_so(
            stream, comm_ref,
            StreamInternalAccess::hw_wait_fence_id(stream),
            /*submit_now=*/false);
        if (prof_on) {
          StreamInternalAccess::profiler_record_sync_eager_comm(
              stream, send_bytes, prof_pre_ns, /*do_submit=*/false);
        }
      }
      emit_small_inbox_reduce_tpc(
          stream, send, recv, count, is_canonical_inplace, SrfArg(slot_base));
      StreamInternalAccess::flush_eager_batch(stream);
      const detail::LongSoRef consumer_lso = StreamInternalAccess::current_long_so(stream);
      {
        std::lock_guard<std::mutex> lk(comm_mu);
        prev_inbox_consumer_frontier.merge(consumer_lso);
      }
      return;
    }

    if (use_small_broadcast) {
      const uint64_t prof_pre_ns = prof_on ? detail::monotonic_now_ns() : 0ull;
      const auto frontier = StreamInternalAccess::collect_frontier(stream);
      uint64_t row_off = 0u;
      Event ev_comm = enqueue_broadcast(
          send.addr, count, dtype, root, frontier.data(), frontier.size(),
          /*use_inbox=*/true, /*fixed_slot=*/-1, nullptr, nullptr,
          /*allow_dynamic_va_exchange=*/false, &row_off);
      const detail::LongSoRef comm_ref = StreamInternalAccess::event_long_so(ev_comm);
      if (rank != root) {
        if (comm_ref.valid()) {
          StreamInternalAccess::ensure_ccb_space(stream, 512u);
          StreamInternalAccess::emit_wait_long_so(
              stream, comm_ref,
              StreamInternalAccess::hw_wait_fence_id(stream),
              /*submit_now=*/false);
          if (prof_on) {
            StreamInternalAccess::profiler_record_sync_eager_comm(
                stream, send_bytes, prof_pre_ns, /*do_submit=*/false);
          }
        }
        stream.edma_copy(recv, AddrRef(inbox_buf.dev_addr + row_off), send_bytes);
        StreamInternalAccess::flush_eager_batch(stream);
        const detail::LongSoRef consumer_lso = StreamInternalAccess::current_long_so(stream);
        {
          std::lock_guard<std::mutex> lk(comm_mu);
          prev_inbox_consumer_frontier.merge(consumer_lso);
        }
      } else {
        if (comm_ref.valid()) {
          StreamInternalAccess::ensure_ccb_space(stream, 512u);
          StreamInternalAccess::emit_wait_long_so(
              stream, comm_ref,
              StreamInternalAccess::hw_wait_fence_id(stream),
              /*submit_now=*/!prof_on);
          if (prof_on) {
            StreamInternalAccess::profiler_record_sync_eager_comm(
                stream, send_bytes, prof_pre_ns, /*do_submit=*/true);
          }
          {
            std::lock_guard<std::mutex> lk(comm_mu);
            stats.total_scal_submits += 1u;
          }
        }
        StreamInternalAccess::record_pending_wait(stream, std::move(ev_comm));
      }
      return;
    }

    const bool use_channel =
        detail::eager_compute_uses_channel(channel_slot_bytes, /*is_all_to_all_v=*/false);
    const bool need_upfront_self_copy =
        !use_channel || (kind != CommOpKind::AllReduce && kind != CommOpKind::ReduceScatter);

    const SelfCopyPlan sc = need_upfront_self_copy
        ? prepare_self_copy(
              is_canonical_inplace, send, recv, self_src_off, self_dst_off, self_copy_bytes, name)
        : SelfCopyPlan{};
    if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
      throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
    }

    // Phase B (Commit Eager): all preconditions verified -> zero partial writes on error!
    if (sc.needed) {
      // Same ordering invariant as Capture: local Compute EDMA is the first consumer of
      // `send`/`recv`, so `stream` MUST inherit `comm_stream`'s full hardware frontier
      // (prior work on comm_stream + any cross-stream waits such as Comm A -> Comm B)
      // before running edma_copy(). Zero overhead when comm_stream is idle.
      Event ev_c;
      {
        std::lock_guard<std::mutex> clk(comm_mu);
        ev_c = comm_stream.record();
      }
      stream.wait(ev_c);
      stream.edma_copy(sc.dst, sc.src, sc.bytes);
      StreamInternalAccess::flush_eager_batch(stream);
    }
    if (use_channel) {
      run_pipelined_channel_collective(
          stream, kind, send.addr, recv.addr, count, dtype, root, send_bytes, prof_on);
      return;
    }
    const uint64_t prof_pre_ns = prof_on ? detail::monotonic_now_ns() : 0ull;
    Event ev_comm = CommInternalAccess::launch_comm_step(
        self_sp, stream, kind, send.addr, recv.addr, count, dtype, op, root,
        /*defer_compute_wait_submit=*/prof_on);
    if (prof_on) {
      if (StreamInternalAccess::event_long_so(ev_comm).valid()) {
        StreamInternalAccess::profiler_record_sync_eager_comm(
            stream, send_bytes, prof_pre_ns, /*do_submit=*/true);
        {
          std::lock_guard<std::mutex> lk(comm_mu);
          stats.total_scal_submits += 1u;
        }
      }
    }
    StreamInternalAccess::record_pending_wait(stream, std::move(ev_comm));
  }

  void emit_linked_comm_self_copy(Stream& compute_stream,
                                  CommOpKind kind,
                                  AddrRef send,
                                  AddrRef recv,
                                  const CommSliceArg& slice_arg,
                                  size_t self_src_off,
                                  size_t self_dst_off,
                                  size_t self_copy_bytes) {
    auto init_shifted = [](const AddrRef& base, size_t off) -> uint64_t {
      if (!base.is_patched()) {
        return base.addr + static_cast<uint64_t>(off);
      }
      const uint64_t root_base = base.addr - static_cast<uint64_t>(base.patch_offset);
      if (root_base == 0ull) return 0ull;
      return base.addr + static_cast<uint64_t>(off);
    };
    const bool vary_src =
        (kind == CommOpKind::ReduceScatterV || kind == CommOpKind::AllToAllV) && rank > 0u;
    const bool vary_dst =
        (kind == CommOpKind::AllGatherV || kind == CommOpKind::AllToAllV) && rank > 0u;
    AddrRef eff_src = send;
    AddrRef eff_dst = recv;
    uint32_t src_pid = 0u, dst_pid = 0u;
    if (vary_src) {
      eff_src = compute_stream.param_addr(init_shifted(send, self_src_off));
      src_pid = eff_src.patch_id;
    }
    if (vary_dst) {
      eff_dst = compute_stream.param_addr(init_shifted(recv, self_dst_off));
      dst_pid = eff_dst.patch_id;
    }
    EdmaBytesArg bytes_arg = compute_stream.param_edma_bytes(self_copy_bytes);
    if (vary_src || vary_dst) {
      // Order all prior segment ops strictly before internal dynamic-offset slot
      // so HazardEngine never emits false alias pairs between orig_send/orig_recv and sub-slice.
      compute_stream.barrier();
    }
    compute_stream.edma_copy(eff_dst, eff_src, bytes_arg);
    LinkedCommSelfCopy link{};
    link.comm_slice_patch_id = slice_arg.patch_id;
    link.edma_bytes_patch_id = bytes_arg.patch_id;
    link.src_addr_patch_id = src_pid;
    link.dst_addr_patch_id = dst_pid;
    link.orig_send = send;
    link.orig_recv = recv;
    link.kind = kind;
    link.rank = rank;
    StreamInternalAccess::add_linked_comm_self_copy(compute_stream, std::move(link));
  }

  void dispatch_public_collective_v(const std::shared_ptr<Impl>& self_sp,
                                    Stream& stream, CommOpKind kind,
                                    AddrRef send, AddrRef recv,
                                    const size_t* send_bytes_in,
                                    const size_t* recv_bytes_in,
                                    const CommSliceArg* slice_arg,
                                    DType dtype, ReduceOp op) {
    const char* name = comm_op_name(kind);
    if (StreamInternalAccess::device(stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    size_t required_unit_bytes = 1u;
    if (kind == CommOpKind::ReduceScatterV) {
      if (dtype != DType::BF16) {
        throw std::invalid_argument(
            "Comm::reduce_scatter_v: hardware In-NIC reduction supports DType::BF16 only");
      }
      if (op != ReduceOp::Sum) {
        throw std::invalid_argument(
            "Comm::reduce_scatter_v: hardware In-NIC reduction supports ReduceOp::Sum only");
      }
      required_unit_bytes = 2u;
    }

    const bool is_dynamic_slice = (slice_arg != nullptr && slice_arg->is_patched());
    const size_t* eff_send = is_dynamic_slice ? slice_arg->max_send_bytes.data() : send_bytes_in;
    const size_t* eff_recv = is_dynamic_slice ? slice_arg->max_recv_bytes.data() : recv_bytes_in;
    if (!eff_send || !eff_recv) {
      throw std::invalid_argument(std::string(name) + ": byte lengths pointer must be non-null");
    }
    if (is_dynamic_slice && slice_arg->world_size != world_size) {
      throw std::invalid_argument(
          std::string(name) + ": CommSliceArg world_size does not match Comm::world_size()");
    }
    if (required_unit_bytes > 1u) {
      for (uint32_t r = 0u; r < world_size; ++r) {
        if ((eff_send[r] % required_unit_bytes) != 0u ||
            (eff_recv[r] % required_unit_bytes) != 0u) {
          throw std::invalid_argument(
              std::string(name) + ": byte lengths must be multiples of " +
              std::to_string(required_unit_bytes));
        }
      }
    }

    size_t s_off[8]{}, s_len[8]{}, s_tot = 0u;
    size_t r_off[8]{}, r_len[8]{}, r_tot = 0u;
    detail::compute_var_byte_offsets(world_size, eff_send, 1u, s_off, s_len, s_tot, name);
    detail::compute_var_byte_offsets(world_size, eff_recv, 1u, r_off, r_len, r_tot, name);

    size_t send_bytes = 0u, recv_bytes = 0u;
    size_t self_src_off = 0u, self_dst_off = 0u, self_copy_bytes = 0u;
    bool is_canonical_inplace = false;
    if (kind == CommOpKind::AllGatherV) {
      send_bytes = s_len[rank];
      recv_bytes = r_tot;
      self_src_off = 0u;
      self_dst_off = r_off[rank];
      self_copy_bytes = s_len[rank];
      is_canonical_inplace =
          !is_dynamic_slice &&
          (self_copy_bytes == 0u || same_addr_ref(send, checked_addr_add(recv, self_dst_off, name)));
    } else if (kind == CommOpKind::ReduceScatterV) {
      send_bytes = s_tot;
      recv_bytes = r_len[rank];
      self_src_off = s_off[rank];
      self_dst_off = 0u;
      self_copy_bytes = r_len[rank];
      is_canonical_inplace =
          !is_dynamic_slice &&
          (self_copy_bytes == 0u || same_addr_ref(recv, checked_addr_add(send, self_src_off, name)));
    } else {
      if (eff_send[rank] != eff_recv[rank]) {
        throw std::invalid_argument(
            "Comm::all_to_all_v: send_bytes[rank] must equal recv_bytes[rank]");
      }
      send_bytes = s_tot;
      recv_bytes = r_tot;
      self_src_off = s_off[rank];
      self_dst_off = r_off[rank];
      self_copy_bytes = s_len[rank];
      is_canonical_inplace = false;
    }

    validate_variable_wqe_budget(kind, eff_send, eff_recv);
    const uint64_t comm_att_gid = StreamInternalAccess::comm_attached_graph_id(comm_stream);

    // 1. Explicit logical Comm stream (Eager async SOB OR Fork-Join single-graph capture).
    //    Executes peer (p != rank) RDMA transfers only; caller places local self-slice on
    //    Compute stream when out-of-place.
    if (stream.kind() == StreamKind::Comm) {
      if (&stream != &comm_stream) {
        throw std::invalid_argument(std::string(name) + ": stream is not this Comm's stream()");
      }
      if (comm_att_gid != 0u) {
        if (is_dynamic_slice) {
          StreamInternalAccess::validate_forked_comm_slice_arg(
              stream, *slice_arg, world_size, required_unit_bytes, /*commit=*/false);
        }
        CommStep step{};
        step.comm_wp = self_sp;
        step.comm_identity = this;
        step.device_uid = dev.impl().device_uid;
        step.kind = kind;
        step.send = send;
        step.recv = recv;
        step.send_bytes = send_bytes;
        step.recv_bytes = recv_bytes;
        step.dtype = dtype;
        step.op = op;
        step.comm_slice_patch_id = is_dynamic_slice ? slice_arg->patch_id : 0u;
        step.required_unit_bytes = is_dynamic_slice ? required_unit_bytes : 1u;
        for (uint32_t r = 0u; r < world_size; ++r) {
          step.var_send_bytes[r] = eff_send[r];
          step.var_recv_bytes[r] = eff_recv[r];
        }
        StreamInternalAccess::record_forked_comm_step(stream, std::move(step));
        return;
      }
      if (send.is_patched() || recv.is_patched() || is_dynamic_slice) {
        throw std::invalid_argument(
            std::string(name) + ": PatchSlot is only valid during Compute capture");
      }
      (void)enqueue_collective_v(kind, send.addr, recv.addr, eff_send, eff_recv, dtype, op,
                                 /*wait_refs=*/nullptr, /*num_wait_refs=*/0u,
                                 nullptr, nullptr, /*allow_dynamic_va_exchange=*/true);
      {
        std::lock_guard<std::mutex> clk(comm_mu);
        StreamInternalAccess::note_comm_stream_bytes(comm_stream, send_bytes);
      }
      return;
    }

    if (stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(
          std::string(name) + ": requires a Compute stream or Comm::stream()");
    }

    // 2. Compute Stream Capture -> composite single GraphExec (supports Addr + CommSlices PatchSlots).
    if (stream.is_capturing()) {
      const uint64_t comp_gid = StreamInternalAccess::capture_graph_id(stream);
      if (comm_att_gid != 0u && comm_att_gid != comp_gid) {
        throw std::logic_error(
            std::string(name) +
            ": cannot capture collective while this Comm's stream() is attached to another active capture");
      }
      StreamInternalAccess::validate_capture_addr_ref(stream, send);
      StreamInternalAccess::validate_capture_addr_ref(stream, recv);
      if (is_dynamic_slice) {
        StreamInternalAccess::validate_capture_comm_slice_arg(
            stream, *slice_arg, world_size, required_unit_bytes, /*commit=*/false);
      }

      if (!is_canonical_inplace && send_bytes > 0u && recv_bytes > 0u) {
        const detail::Interval iv_s = detail::Interval::make(send, send_bytes);
        const detail::Interval iv_r = detail::Interval::make(recv, recv_bytes);
        if (iv_s.domain == iv_r.domain && iv_s.overlaps_same_domain(iv_r)) {
          throw std::invalid_argument(
              "Disjointness violation: overlapping intervals within the same address domain");
        }
      }

      SelfCopyPlan sc{};
      if (!is_dynamic_slice && !is_canonical_inplace) {
        sc = prepare_self_copy(false, send, recv, self_src_off, self_dst_off, self_copy_bytes, name);
        if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
          throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
        }
      }
      if (is_dynamic_slice && self_copy_bytes > detail::kEdmaMaxLinearChunk) {
        throw std::invalid_argument(
            std::string(name) + ": dynamic self-copy exceeds single 1 GiB EDMA WD limit");
      }

      // Phase B (Commit Capture)
      if (!is_canonical_inplace) {
        const bool need_self = is_dynamic_slice ? (self_copy_bytes > 0u) : sc.needed;
        if (need_self && comm_att_gid == comp_gid) {
          StreamInternalAccess::join_comm_frontier_into_compute(stream, comm_stream);
        }
        if (send_bytes > 0u && recv_bytes > 0u) {
          stream.require_disjoint(send, send_bytes, recv, recv_bytes);
        }
        if (is_dynamic_slice && self_copy_bytes > 0u) {
          emit_linked_comm_self_copy(stream, kind, send, recv, *slice_arg,
                                     self_src_off, self_dst_off, self_copy_bytes);
        } else if (sc.needed) {
          stream.edma_copy(sc.dst, sc.src, sc.bytes);
        }
      }

      CommStep step{};
      step.comm_wp = self_sp;
      step.comm_identity = this;
      step.device_uid = dev.impl().device_uid;
      step.kind = kind;
      step.send = send;
      step.recv = recv;
      step.send_bytes = send_bytes;
      step.recv_bytes = recv_bytes;
      step.dtype = dtype;
      step.op = op;
      step.comm_slice_patch_id = is_dynamic_slice ? slice_arg->patch_id : 0u;
      step.required_unit_bytes = is_dynamic_slice ? required_unit_bytes : 1u;
      for (uint32_t r = 0u; r < world_size; ++r) {
        step.var_send_bytes[r] = eff_send[r];
        step.var_recv_bytes[r] = eff_recv[r];
      }
      StreamInternalAccess::record_captured_comm_step(stream, comm_stream, std::move(step));
      return;
    }

    // 3. Eager mode on Compute stream -> hardware Compute -> Comm -> Compute fence (0 host wait!).
    if (send.is_patched() || recv.is_patched() || is_dynamic_slice) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    if (comm_att_gid != 0u) {
      throw std::logic_error(
          std::string(name) +
          ": cannot execute collective while this Comm's stream() is attached to an active capture");
    }
    validate_collective_v_addrs(kind, send.addr, recv.addr, eff_send, eff_recv,
                                dtype, op, /*require_registered=*/false);
    StreamInternalAccess::flush_eager_batch(stream);

    const bool can_use_channel_v = detail::eager_compute_uses_channel(
        channel_slot_bytes, /*is_all_to_all_v=*/(kind == CommOpKind::AllToAllV));
    const bool need_upfront_self_copy =
        !can_use_channel_v || (kind != CommOpKind::ReduceScatterV);

    const SelfCopyPlan sc = need_upfront_self_copy
        ? prepare_self_copy(
              is_canonical_inplace, send, recv, self_src_off, self_dst_off, self_copy_bytes, name)
        : SelfCopyPlan{};
    if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
      throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
    }
    if (sc.needed) {
      Event ev_c;
      {
        std::lock_guard<std::mutex> clk(comm_mu);
        ev_c = comm_stream.record();
      }
      stream.wait(ev_c);
      stream.edma_copy(sc.dst, sc.src, sc.bytes);
    }
    StreamInternalAccess::flush_eager_batch(stream);
    const bool prof_on = StreamInternalAccess::has_profiler(stream);
    if (can_use_channel_v) {
      run_pipelined_channel_collective_v(
          stream, kind, send.addr, recv.addr, s_off, r_off, r_len, send_bytes, prof_on);
      return;
    }
    const uint64_t prof_pre_ns = prof_on ? detail::monotonic_now_ns() : 0ull;
    const auto frontier = StreamInternalAccess::collect_frontier(stream);
    Event ev_comm = enqueue_collective_v(
        kind, send.addr, recv.addr, eff_send, eff_recv, dtype, op,
        frontier.data(), frontier.size(), nullptr, nullptr,
        /*allow_dynamic_va_exchange=*/true);
    const detail::LongSoRef comm_ref = StreamInternalAccess::event_long_so(ev_comm);
    if (comm_ref.valid()) {
      StreamInternalAccess::ensure_ccb_space(stream, 512u);
      StreamInternalAccess::emit_wait_long_so(
          stream, comm_ref,
          StreamInternalAccess::hw_wait_fence_id(stream),
          /*submit_now=*/!prof_on);
      if (prof_on) {
        StreamInternalAccess::profiler_record_sync_eager_comm(
            stream, send_bytes, prof_pre_ns, /*do_submit=*/true);
      }
      {
        std::lock_guard<std::mutex> lk(comm_mu);
        stats.total_scal_submits += 1u;
      }
    }
    StreamInternalAccess::record_pending_wait(stream, std::move(ev_comm));
  }

  void wait_fork_event_on_comm_stream(const Event& ev_fork, bool is_capturing) {
    // Resolve any Draining or cross-device producer Events strictly outside comm_mu.
    if (!is_capturing && !StreamInternalAccess::event_is_capture(ev_fork)) {
      StreamInternalAccess::resolve_event_for_comm_wait(ev_fork, dev.impl().device_uid);
    }
    std::unique_lock<std::mutex> clk(comm_mu);
    if (!is_capturing && !StreamInternalAccess::is_comm_capture_attached(comm_stream) &&
        !StreamInternalAccess::event_is_capture(ev_fork)) {
      const size_t n_waits = std::max<size_t>(1u, StreamInternalAccess::event_wait_count(ev_fork));
      const uint32_t need_ccb = static_cast<uint32_t>(
          std::min<size_t>(n_waits, 256u) * 512u);
      const std::array<std::array<uint32_t, 3>, kMaxWorldSize> zero_wqes{};
      ensure_wqe_and_ccb_capacity_locked(clk, zero_wqes, nullptr, nullptr, need_ccb);
    }
    comm_stream.wait(ev_fork);
  }

  Event dispatch_async_all_reduce(const std::shared_ptr<Impl>& self_sp,
                                  Stream& compute_stream,
                                  AddrRef send,
                                  AddrRef recv,
                                  size_t count,
                                  DType dtype,
                                  ReduceOp op,
                                  bool force_comm_stream) {
    const char* name = "Comm::all_reduce_async";
    if (StreamInternalAccess::device(compute_stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    if (compute_stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(std::string(name) + ": requires a Compute stream");
    }
    if (dtype != DType::BF16 || op != ReduceOp::Sum) {
      throw std::invalid_argument(std::string(name) + ": supports DType::BF16 ReduceOp::Sum only");
    }
    if (count == 0u) return Event{};

    const size_t send_bytes = checked_mul_bytes(count, 2u, name);
    const bool use_compute =
        (!force_comm_stream && send_bytes <= kSmallArMaxBytes) || (count < world_size);
    if (use_compute) {
      dispatch_public_collective(self_sp, compute_stream, CommOpKind::AllReduce,
                                 send, recv, count, dtype, op);
      return Event{};
    }

    validate_static_wqe_budget(CommOpKind::AllReduce, count, dtype);
    const uint64_t comm_att_gid = StreamInternalAccess::comm_attached_graph_id(comm_stream);
    const bool inplace = same_addr_ref(send, recv);

    if (compute_stream.is_capturing()) {
      const uint64_t comp_gid = StreamInternalAccess::capture_graph_id(compute_stream);
      if (comm_att_gid != 0u && comm_att_gid != comp_gid) {
        throw std::logic_error(
            std::string(name) +
            ": cannot capture while this Comm's stream() is attached to another active capture");
      }
      StreamInternalAccess::validate_capture_addr_ref(compute_stream, send);
      StreamInternalAccess::validate_capture_addr_ref(compute_stream, recv);
      SelfCopyPlan sc{};
      if (!inplace) {
        const detail::Interval iv_s = detail::Interval::make(send, send_bytes);
        const detail::Interval iv_r = detail::Interval::make(recv, send_bytes);
        if (iv_s.domain == iv_r.domain && iv_s.overlaps_same_domain(iv_r)) {
          throw std::invalid_argument(
              "Disjointness violation: overlapping intervals within the same address domain");
        }
        sc = prepare_self_copy(false, send, recv, 0u, 0u, send_bytes, name);
        if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
          throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
        }
      }
      if (!inplace && sc.needed) {
        if (comm_att_gid == comp_gid) {
          StreamInternalAccess::join_comm_frontier_into_compute(compute_stream, comm_stream);
        }
        compute_stream.require_disjoint(send, send_bytes, recv, send_bytes);
        compute_stream.edma_copy(sc.dst, sc.src, sc.bytes);
      }
    } else {
      if (send.is_patched() || recv.is_patched()) {
        throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
      }
      if (comm_att_gid != 0u) {
        throw std::logic_error(
            std::string(name) +
            ": cannot execute while this Comm's stream() is attached to an active capture");
      }
      validate_collective_addrs(CommOpKind::AllReduce, send.addr, recv.addr, count, dtype, op,
                                /*root=*/0u, /*require_registered=*/false);
      if (!inplace) {
        const SelfCopyPlan sc = prepare_self_copy(false, send, recv, 0u, 0u, send_bytes, name);
        if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
          throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
        }
        if (sc.needed) {
          Event ev_c;
          {
            std::lock_guard<std::mutex> clk(comm_mu);
            ev_c = comm_stream.record();
          }
          compute_stream.wait(ev_c);
          compute_stream.edma_copy(sc.dst, sc.src, sc.bytes);
        }
      }
    }

    Event ev_fork = compute_stream.record();
    wait_fork_event_on_comm_stream(ev_fork, compute_stream.is_capturing());
    dispatch_public_collective(self_sp, comm_stream, CommOpKind::AllReduce,
                               recv, recv, count, dtype, op);
    std::lock_guard<std::mutex> clk(comm_mu);
    return comm_stream.record();
  }

  Event dispatch_async_broadcast(const std::shared_ptr<Impl>& self_sp,
                                 Stream& compute_stream,
                                 AddrRef buf,
                                 size_t total_bytes,
                                 uint32_t root) {
    const char* name = "Comm::broadcast_async";
    if (StreamInternalAccess::device(compute_stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    if (compute_stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(std::string(name) + ": requires a Compute stream");
    }
    if (root >= world_size) {
      throw std::invalid_argument("Comm::broadcast_async: root rank out of [0, world_size)");
    }
    if (total_bytes == 0u) return Event{};
    if (total_bytes <= kSmallArMaxBytes) {
      dispatch_public_collective(self_sp, compute_stream, CommOpKind::Broadcast,
                                 buf, buf, total_bytes, DType::UINT8, ReduceOp::Sum, root);
      return Event{};
    }

    validate_static_wqe_budget(CommOpKind::Broadcast, total_bytes, DType::UINT8, root);
    const uint64_t comm_att_gid = StreamInternalAccess::comm_attached_graph_id(comm_stream);
    if (compute_stream.is_capturing()) {
      const uint64_t comp_gid = StreamInternalAccess::capture_graph_id(compute_stream);
      if (comm_att_gid != 0u && comm_att_gid != comp_gid) {
        throw std::logic_error(
            std::string(name) +
            ": cannot capture while this Comm's stream() is attached to another active capture");
      }
      StreamInternalAccess::validate_capture_addr_ref(compute_stream, buf);
    } else {
      if (buf.is_patched()) {
        throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
      }
      if (comm_att_gid != 0u) {
        throw std::logic_error(
            std::string(name) +
            ": cannot execute while this Comm's stream() is attached to an active capture");
      }
      validate_collective_addrs(CommOpKind::Broadcast, buf.addr, buf.addr, total_bytes,
                                DType::UINT8, ReduceOp::Sum, root, /*require_registered=*/false);
    }

    Event ev_fork = compute_stream.record();
    wait_fork_event_on_comm_stream(ev_fork, compute_stream.is_capturing());
    dispatch_public_collective(self_sp, comm_stream, CommOpKind::Broadcast,
                               buf, buf, total_bytes, DType::UINT8, ReduceOp::Sum, root);
    std::lock_guard<std::mutex> clk(comm_mu);
    return comm_stream.record();
  }

  Event dispatch_async_collective_v(const std::shared_ptr<Impl>& self_sp,
                                    Stream& compute_stream,
                                    CommOpKind kind,
                                    AddrRef send,
                                    AddrRef recv,
                                    const size_t* send_bytes_in,
                                    const size_t* recv_bytes_in,
                                    const CommSliceArg* slice_arg,
                                    DType dtype,
                                    ReduceOp op) {
    const char* name = comm_op_name(kind);
    if (StreamInternalAccess::device(compute_stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    if (compute_stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(std::string(name) + ": async variant requires a Compute stream");
    }
    size_t required_unit_bytes = 1u;
    if (kind == CommOpKind::ReduceScatterV) {
      if (dtype != DType::BF16 || op != ReduceOp::Sum) {
        throw std::invalid_argument(
            "Comm::reduce_scatter_v_async: hardware In-NIC reduction supports DType::BF16 SUM only");
      }
      required_unit_bytes = 2u;
    }

    const bool is_dynamic_slice = (slice_arg != nullptr && slice_arg->is_patched());
    const size_t* eff_send = is_dynamic_slice ? slice_arg->max_send_bytes.data() : send_bytes_in;
    const size_t* eff_recv = is_dynamic_slice ? slice_arg->max_recv_bytes.data() : recv_bytes_in;
    if (!eff_send || !eff_recv) {
      throw std::invalid_argument(std::string(name) + ": byte lengths pointer must be non-null");
    }
    if (is_dynamic_slice && slice_arg->world_size != world_size) {
      throw std::invalid_argument(
          std::string(name) + ": CommSliceArg world_size does not match Comm::world_size()");
    }
    if (required_unit_bytes > 1u) {
      for (uint32_t r = 0u; r < world_size; ++r) {
        if ((eff_send[r] % required_unit_bytes) != 0u ||
            (eff_recv[r] % required_unit_bytes) != 0u) {
          throw std::invalid_argument(
              std::string(name) + ": byte lengths must be multiples of " +
              std::to_string(required_unit_bytes));
        }
      }
    }

    size_t s_off[8]{}, s_len[8]{}, s_tot = 0u;
    size_t r_off[8]{}, r_len[8]{}, r_tot = 0u;
    detail::compute_var_byte_offsets(world_size, eff_send, 1u, s_off, s_len, s_tot, name);
    detail::compute_var_byte_offsets(world_size, eff_recv, 1u, r_off, r_len, r_tot, name);

    size_t send_bytes = 0u, recv_bytes = 0u;
    size_t self_src_off = 0u, self_dst_off = 0u, self_copy_bytes = 0u;
    bool is_canonical_inplace = false;
    if (kind == CommOpKind::AllGatherV) {
      send_bytes = s_len[rank];
      recv_bytes = r_tot;
      self_src_off = 0u;
      self_dst_off = r_off[rank];
      self_copy_bytes = s_len[rank];
      is_canonical_inplace =
          !is_dynamic_slice &&
          (self_copy_bytes == 0u || same_addr_ref(send, checked_addr_add(recv, self_dst_off, name)));
    } else if (kind == CommOpKind::ReduceScatterV) {
      send_bytes = s_tot;
      recv_bytes = r_len[rank];
      self_src_off = s_off[rank];
      self_dst_off = 0u;
      self_copy_bytes = r_len[rank];
      is_canonical_inplace =
          !is_dynamic_slice &&
          (self_copy_bytes == 0u || same_addr_ref(recv, checked_addr_add(send, self_src_off, name)));
    } else {
      if (eff_send[rank] != eff_recv[rank]) {
        throw std::invalid_argument(
            "Comm::all_to_all_v_async: send_bytes[rank] must equal recv_bytes[rank]");
      }
      send_bytes = s_tot;
      recv_bytes = r_tot;
      self_src_off = s_off[rank];
      self_dst_off = r_off[rank];
      self_copy_bytes = s_len[rank];
      is_canonical_inplace = false;
    }

    validate_variable_wqe_budget(kind, eff_send, eff_recv);
    const uint64_t comm_att_gid = StreamInternalAccess::comm_attached_graph_id(comm_stream);

    if (compute_stream.is_capturing()) {
      const uint64_t comp_gid = StreamInternalAccess::capture_graph_id(compute_stream);
      if (comm_att_gid != 0u && comm_att_gid != comp_gid) {
        throw std::logic_error(
            std::string(name) +
            ": cannot capture while this Comm's stream() is attached to another active capture");
      }
      StreamInternalAccess::validate_capture_addr_ref(compute_stream, send);
      StreamInternalAccess::validate_capture_addr_ref(compute_stream, recv);
      if (is_dynamic_slice) {
        StreamInternalAccess::validate_capture_comm_slice_arg(
            compute_stream, *slice_arg, world_size, required_unit_bytes, /*commit=*/false);
      }
      if (!is_canonical_inplace && send_bytes > 0u && recv_bytes > 0u) {
        const detail::Interval iv_s = detail::Interval::make(send, send_bytes);
        const detail::Interval iv_r = detail::Interval::make(recv, recv_bytes);
        if (iv_s.domain == iv_r.domain && iv_s.overlaps_same_domain(iv_r)) {
          throw std::invalid_argument(
              "Disjointness violation: overlapping intervals within the same address domain");
        }
      }
      SelfCopyPlan sc{};
      if (!is_dynamic_slice && !is_canonical_inplace) {
        sc = prepare_self_copy(false, send, recv, self_src_off, self_dst_off, self_copy_bytes, name);
        if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
          throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
        }
      }
      if (is_dynamic_slice && self_copy_bytes > detail::kEdmaMaxLinearChunk) {
        throw std::invalid_argument(
            std::string(name) + ": dynamic self-copy exceeds single 1 GiB EDMA WD limit");
      }

      if (!is_canonical_inplace) {
        const bool need_self = is_dynamic_slice ? (self_copy_bytes > 0u) : sc.needed;
        if (need_self && comm_att_gid == comp_gid) {
          StreamInternalAccess::join_comm_frontier_into_compute(compute_stream, comm_stream);
        }
        if (send_bytes > 0u && recv_bytes > 0u) {
          compute_stream.require_disjoint(send, send_bytes, recv, recv_bytes);
        }
        if (is_dynamic_slice && self_copy_bytes > 0u) {
          emit_linked_comm_self_copy(compute_stream, kind, send, recv, *slice_arg,
                                     self_src_off, self_dst_off, self_copy_bytes);
        } else if (sc.needed) {
          compute_stream.edma_copy(sc.dst, sc.src, sc.bytes);
        }
      }
    } else {
      if (send.is_patched() || recv.is_patched() || is_dynamic_slice) {
        throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
      }
      if (comm_att_gid != 0u) {
        throw std::logic_error(
            std::string(name) +
            ": cannot execute while this Comm's stream() is attached to an active capture");
      }
      validate_collective_v_addrs(kind, send.addr, recv.addr, eff_send, eff_recv,
                                  dtype, op, /*require_registered=*/false);
      const SelfCopyPlan sc = prepare_self_copy(
          is_canonical_inplace, send, recv, self_src_off, self_dst_off, self_copy_bytes, name);
      if (sc.needed && sc.edma_ops > kMaxGraphEdmaOps) {
        throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
      }
      if (sc.needed) {
        Event ev_c;
        {
          std::lock_guard<std::mutex> clk(comm_mu);
          ev_c = comm_stream.record();
        }
        compute_stream.wait(ev_c);
        compute_stream.edma_copy(sc.dst, sc.src, sc.bytes);
      }
    }

    Event ev_fork = compute_stream.record();
    wait_fork_event_on_comm_stream(ev_fork, compute_stream.is_capturing());
    dispatch_public_collective_v(self_sp, comm_stream, kind, send, recv,
                                 send_bytes_in, recv_bytes_in, slice_arg, dtype, op);
    std::lock_guard<std::mutex> clk(comm_mu);
    return comm_stream.record();
  }

  bool try_acquire_free_p2p_slot(bool is_send, size_t& out_slot) {
    // Non-blocking acquisition from the strictly disjoint Send (TX-ACK) or Recv (RX-done)
    // hardware SOB pool. Never blocks `p2p_thread` inside `wait_target()` so other messages
    // always continue progressing.
    auto& busy = is_send ? p2p_send_slot_busy : p2p_recv_slot_busy;
    auto& targets = is_send ? inflight_p2p_send_target : inflight_p2p_recv_target;
    auto& rr = is_send ? p2p_send_slot_rr : p2p_recv_slot_rr;

    // First snapshot which slots' previous HW target has already retired on `comm_stream`.
    std::array<uint8_t, kNumP2pSlots> hw_ready{};
    {
      std::lock_guard<std::mutex> clk(comm_mu);
      for (size_t s = 0u; s < kNumP2pSlots; ++s) {
        const uint64_t t = targets[s];
        if (t == 0u || StreamInternalAccess::poll_target(comm_stream, t)) {
          hw_ready[s] = 1u;
        }
      }
    }
    std::lock_guard<std::mutex> lk(p2p_mu);
    for (size_t i = 0u; i < kNumP2pSlots; ++i) {
      const size_t s = static_cast<size_t>((rr + i) % kNumP2pSlots);
      if (!busy[s] && hw_ready[s] != 0u) {
        busy[s] = true;
        ++rr;
        out_slot = s;
        return true;
      }
    }
    return false;
  }

  void release_p2p_slot_locked(const std::shared_ptr<PendingP2pState>& b) {
    if (!b->has_slot) return;
    if (b->slot_is_send) {
      p2p_send_slot_busy[b->slot] = false;
    } else {
      p2p_recv_slot_busy[b->slot] = false;
    }
    b->has_slot = false;
  }

  void fail_p2p_batch(const std::shared_ptr<PendingP2pState>& b, const std::exception_ptr& ep) {
    {
      std::lock_guard<std::mutex> lk(p2p_mu);
      for (auto& s : b->rem_sends) {
        if (s.matched) {
          p2p_peer_recv_claimed[s.peer][s.peer_slot_idx] = 0u;
          shm_page->p2p_recv[rank][s.peer][s.peer_slot_idx].state.store(
              0u, std::memory_order_release);
          s.matched = false;
        }
        shm_page->p2p_send[rank][s.peer][s.my_slot_idx].state.store(
            0u, std::memory_order_release);
      }
      for (auto& r : b->rem_recvs) {
        if (r.matched) {
          p2p_peer_send_claimed[r.peer][r.peer_slot_idx] = 0u;
          shm_page->p2p_send[r.peer][rank][r.peer_slot_idx].state.store(
              0u, std::memory_order_release);
          r.matched = false;
        }
        shm_page->p2p_recv[r.peer][rank][r.my_slot_idx].state.store(
            0u, std::memory_order_release);
      }
      release_p2p_slot_locked(b);
    }
    std::lock_guard<std::mutex> blk(b->mu);
    b->err = ep;
    b->stage.store(PendingP2pState::Failed, std::memory_order_release);
    b->cv.notify_all();
  }

  // Advance a pending P2P message through Matching -> WaitingPeerSob -> Submitted.
  // Returns true iff the message reached a terminal state (Submitted or Failed).
  bool advance_p2p_batch(const std::shared_ptr<PendingP2pState>& b) {
    std::unique_lock<std::mutex> adv_lk(b->advance_mu, std::try_to_lock);
    if (!adv_lk.owns_lock()) return false;
    const char* name = "Comm::p2p_batch_async";
    const uint8_t st = b->stage.load(std::memory_order_acquire);
    if (st >= PendingP2pState::Submitted) return true;

    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - b->start_time)
                                .count();
    if (elapsed_us >= 30'000'000LL) {
      std::string msg = std::string(name) + ": timed out waiting for matching peer P2P op";
      for (const auto& s : b->rem_sends) {
        if (!s.matched) {
          msg += " (unmatched send to peer " + std::to_string(s.peer) +
                 " tag=" + std::to_string(s.tag) + ")";
          break;
        }
      }
      for (const auto& r : b->rem_recvs) {
        if (!r.matched) {
          msg += " (unmatched recv from peer " + std::to_string(r.peer) +
                 " tag=" + std::to_string(r.tag) + ")";
          break;
        }
      }
      fail_p2p_batch(b, std::make_exception_ptr(std::runtime_error(msg)));
      return true;
    }

    if (st == PendingP2pState::Matching) {
      bool all_matched = true;
      {
        std::lock_guard<std::mutex> lk(p2p_mu);
        auto has_earlier_unmatched_send = [&](uint32_t peer, int32_t tag, uint64_t my_seq) -> bool {
          for (const auto& pb : pending_p2p_batches) {
            if (pb.get() == b.get()) continue;
            for (const auto& ps : pb->rem_sends) {
              if (!ps.matched && ps.peer == peer && ps.tag == tag && ps.my_seq < my_seq) {
                return true;
              }
            }
          }
          for (const auto& ps : b->rem_sends) {
            if (!ps.matched && ps.peer == peer && ps.tag == tag && ps.my_seq < my_seq) {
              return true;
            }
          }
          return false;
        };
        auto has_earlier_unmatched_recv = [&](uint32_t peer, int32_t tag, uint64_t my_seq) -> bool {
          for (const auto& pb : pending_p2p_batches) {
            if (pb.get() == b.get()) continue;
            for (const auto& pr : pb->rem_recvs) {
              if (!pr.matched && pr.peer == peer && pr.tag == tag && pr.my_seq < my_seq) {
                return true;
              }
            }
          }
          for (const auto& pr : b->rem_recvs) {
            if (!pr.matched && pr.peer == peer && pr.tag == tag && pr.my_seq < my_seq) {
              return true;
            }
          }
          return false;
        };
        for (auto& s : b->rem_sends) {
          if (s.matched) continue;
          if (has_earlier_unmatched_send(s.peer, s.tag, s.my_seq)) {
            all_matched = false;
            continue;
          }
          // Snapshot peer's monotonic publish fence BEFORE scanning [0..kP2pRingCap) so every
          // earlier-seq slot from this peer is guaranteed visible in the scan.
          const uint64_t snap_seq =
              shm_page->p2p_recv_pub_seq[rank][s.peer].load(std::memory_order_acquire);
          size_t best_idx = kP2pRingCap;
          uint64_t best_seq = std::numeric_limits<uint64_t>::max();
          for (size_t idx = 0u; idx < kP2pRingCap; ++idx) {
            if (p2p_peer_recv_claimed[s.peer][idx] != 0u) continue;
            auto& desc = shm_page->p2p_recv[rank][s.peer][idx];
            if (desc.state.load(std::memory_order_acquire) == 1u &&
                desc.seq <= snap_seq && desc.tag == s.tag) {
              if (desc.seq < best_seq) {
                best_seq = desc.seq;
                best_idx = idx;
              }
            }
          }
          if (best_idx < kP2pRingCap) {
            auto& desc = shm_page->p2p_recv[rank][s.peer][best_idx];
            p2p_peer_recv_claimed[s.peer][best_idx] = 1u;
            s.matched = true;
            s.peer_slot_idx = best_idx;
            s.peer_rva = desc.recv_va;
            s.peer_bytes = desc.bytes;
          } else {
            all_matched = false;
          }
        }
        for (auto& r : b->rem_recvs) {
          if (r.matched) continue;
          if (has_earlier_unmatched_recv(r.peer, r.tag, r.my_seq)) {
            all_matched = false;
            continue;
          }
          const uint64_t snap_seq =
              shm_page->p2p_send_pub_seq[r.peer][rank].load(std::memory_order_acquire);
          size_t best_idx = kP2pRingCap;
          uint64_t best_seq = std::numeric_limits<uint64_t>::max();
          for (size_t idx = 0u; idx < kP2pRingCap; ++idx) {
            if (p2p_peer_send_claimed[r.peer][idx] != 0u) continue;
            auto& desc = shm_page->p2p_send[r.peer][rank][idx];
            if (desc.state.load(std::memory_order_acquire) == 1u &&
                desc.seq <= snap_seq && desc.tag == r.tag) {
              if (desc.seq < best_seq) {
                best_seq = desc.seq;
                best_idx = idx;
              }
            }
          }
          if (best_idx < kP2pRingCap) {
            auto& desc = shm_page->p2p_send[r.peer][rank][best_idx];
            p2p_peer_send_claimed[r.peer][best_idx] = 1u;
            r.matched = true;
            r.peer_slot_idx = best_idx;
            r.peer_bytes = desc.bytes;
          } else {
            all_matched = false;
          }
        }
      }
      if (!all_matched) return false;

      // Validate matched byte counts and VAs BEFORE binding hardware SOBs.
      for (const auto& s : b->rem_sends) {
        if (s.peer_bytes != static_cast<uint64_t>(s.bytes)) {
          fail_p2p_batch(
              b, std::make_exception_ptr(std::invalid_argument(
                     std::string(name) + ": send bytes (" + std::to_string(s.bytes) +
                     ") != peer " + std::to_string(s.peer) + " recv bytes (" +
                     std::to_string(s.peer_bytes) + ") for tag=" + std::to_string(s.tag))));
          return true;
        }
        if (s.bytes > 0u && s.peer_rva == 0u) {
          fail_p2p_batch(
              b, std::make_exception_ptr(std::invalid_argument(
                     std::string(name) + ": peer " + std::to_string(s.peer) +
                     " published null recv VA for tag=" + std::to_string(s.tag))));
          return true;
        }
      }
      for (const auto& r : b->rem_recvs) {
        if (r.peer_bytes != static_cast<uint64_t>(r.bytes)) {
          fail_p2p_batch(
              b, std::make_exception_ptr(std::invalid_argument(
                     std::string(name) + ": recv bytes (" + std::to_string(r.bytes) +
                     ") != peer " + std::to_string(r.peer) + " send bytes (" +
                     std::to_string(r.peer_bytes) + ") for tag=" + std::to_string(r.tag))));
          return true;
        }
      }

      // Strictly acyclic per-message SHM handshake (zero RTR WQEs, zero FIFO comm_stream HoL):
      //   Recv: wait ev_fork complete -> bind done_sob slot -> publish done_sob_addr (rtr_ready)
      //   Send: wait peer done_sob_addr != 0 & ev_fork complete -> ring data RDMA-WRITEs -> publish data_posted=1
      //   Recv: wait peer data_posted == 1 -> emit comm_stream wait(done_sob)
      if (!b->rem_recvs.empty()) {
        if (b->ev_fork.valid() && !b->ev_fork.is_complete()) return false;
        const auto& r = b->rem_recvs[0];
        uint64_t ready_val = 1u;
        if (r.bytes > 0u) {
          size_t slot = 0u;
          if (!try_acquire_free_p2p_slot(/*is_send=*/false, slot)) return false;
          b->slot = slot;
          b->slot_is_send = false;
          b->has_slot = true;
          ready_val = p2p_done_sob(slot).mmio_addr();
        }
        shm_page->p2p_recv[r.peer][rank][r.my_slot_idx].done_sob_addr.store(
            ready_val, std::memory_order_release);
      }
      b->stage.store(PendingP2pState::WaitingPeerSob, std::memory_order_release);
    }

    // Stage 2: WaitingPeerSob — strictly acyclic readiness check before touching comm_stream.
    if (!b->rem_sends.empty()) {
      auto& s = b->rem_sends[0];
      if (s.peer_done_sob == 0u) {
        const uint64_t sob =
            shm_page->p2p_recv[rank][s.peer][s.peer_slot_idx].done_sob_addr.load(
                std::memory_order_acquire);
        if (sob == 0u) return false;
        s.peer_done_sob = sob;
      }
      if (b->ev_fork.valid() && !b->ev_fork.is_complete()) return false;
      if (s.bytes > 0u && !b->has_slot) {
        size_t slot = 0u;
        if (!try_acquire_free_p2p_slot(/*is_send=*/true, slot)) return false;
        b->slot = slot;
        b->slot_is_send = true;
        b->has_slot = true;
      }
    } else if (!b->rem_recvs.empty()) {
      auto& r = b->rem_recvs[0];
      const uint64_t posted =
          shm_page->p2p_send[r.peer][rank][r.peer_slot_idx].rtr_sob_addr.load(
              std::memory_order_acquire);
      if (posted == 0u) return false;
    }

    // Release claimed peer SHM slots cleanly BEFORE emitting RDMA WQEs / waits.
    {
      std::lock_guard<std::mutex> lk(p2p_mu);
      for (auto& s : b->rem_sends) {
        p2p_peer_recv_claimed[s.peer][s.peer_slot_idx] = 0u;
        shm_page->p2p_recv[rank][s.peer][s.peer_slot_idx].state.store(
            0u, std::memory_order_release);
        s.matched = false;
      }
      for (auto& r : b->rem_recvs) {
        p2p_peer_send_claimed[r.peer][r.peer_slot_idx] = 0u;
        shm_page->p2p_send[r.peer][rank][r.peer_slot_idx].state.store(
            0u, std::memory_order_release);
        r.matched = false;
      }
    }

    // Emit RDMA WQEs (Send) or GP SOB wait (Recv) on comm_stream under `comm_mu`.
    Event ev_join{};
    try {
      if (b->exp_done > 0u) {
        std::unique_lock<std::mutex> clk(comm_mu);
        const detail::SobRef loc_done =
            b->slot_is_send ? p2p_tx_ack_sob(b->slot) : p2p_done_sob(b->slot);
        const uint32_t need_ccb_bytes =
            kMaxRoundCcbBytes + static_cast<uint32_t>(b->tx_wqes + 1u) * 64u;
        ensure_wqe_and_ccb_capacity_locked(clk, b->need_wqes, nullptr, nullptr, need_ccb_bytes);
        if (dev.is_faulted()) {
          throw std::runtime_error("Comm: Device is permanently faulted (fail-stop)");
        }
        if (StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
          throw std::logic_error(
              "Comm P2P: cannot execute while Comm::stream() is attached to an active capture");
        }
        CommEnqueueGuard enq_guard(comm_stream);

        emit_comm_wait_frontier(/*wait_refs=*/nullptr, /*num_wait_refs=*/0u);

        const uint32_t round_pi_start = StreamInternalAccess::ccb_pi(comm_stream);
        std::vector<PendingDb> dbs_data;
        if (!b->rem_sends.empty()) {
          const auto wqe_t0 = std::chrono::steady_clock::now();
          dbs_data.reserve(b->tx_wqes);
          for (const auto& s : b->rem_sends) {
            if (s.bytes == 0u) continue;
            size_t off[3]{}, len[3]{};
            const int nl = detail::stripe_bytes(s.bytes, peers[s.peer].num_links, off, len);
            for (int l = 0; l < nl; ++l) {
              size_t cur = off[l];
              size_t left = len[l];
              while (left > 0u) {
                const uint32_t chunk =
                    static_cast<uint32_t>(std::min<size_t>(left, detail::kSuMaxWqeBytes));
                write_wqe(peers[s.peer].links[static_cast<size_t>(l)],
                          s.lva + cur, s.peer_rva + cur, chunk,
                          s.peer_done_sob, /*red_cfg=*/0u,
                          loc_done.mmio_addr(), dbs_data);
                cur += chunk;
                left -= chunk;
              }
            }
          }
          host_wqe_sfence();
          const auto wqe_t1 = std::chrono::steady_clock::now();
          stats.total_wqe_fill_ns += static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(wqe_t1 - wqe_t0).count());
        }

        const uint64_t prof_sid =
            dev.impl().profiler_hw.active_session_id.load(std::memory_order_acquire);
        detail::LongSoRef prof_start_ref{};
        if (prof_sid != 0ull) {
          (void)StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
          prof_start_ref = StreamInternalAccess::current_long_so(comm_stream);
        }

        if (!dbs_data.empty()) {
          ring_dbs_on_comm_arc(dbs_data);
        }
        StreamInternalAccess::emit_wait_gp_sob(
            comm_stream, loc_done, gp_mon, static_cast<uint16_t>(b->exp_done), fence_p1,
            /*auto_dec=*/true, /*submit_now=*/false);

        const uint64_t target =
            StreamInternalAccess::bump_comm_target_and_signal(comm_stream, /*submit_now=*/false);
        if (prof_sid != 0ull && prof_start_ref.valid()) {
          const detail::LongSoRef prof_end_ref = StreamInternalAccess::current_long_so(comm_stream);
          detail::profiler_stage_comm_hw_interval(
              dev.impl(), prof_sid, prof_start_ref, prof_end_ref, b->total_tx_bytes);
        }
        (void)flush_comm_stream_with_profiler_locked();

        for (uint32_t p = 0u; p < world_size; ++p) {
          if (p == rank) continue;
          for (int l = 0; l < peers[p].num_links; ++l) {
            const size_t li = static_cast<size_t>(l);
            posted_wqes[p][li] += b->need_wqes[p][li];
          }
        }
        inflight_rounds.push_back(RoundRecord{target, round_pi_start, posted_wqes});
        enq_guard.committed = true;
        if (b->slot_is_send) {
          inflight_p2p_send_target[b->slot] = target;
        } else {
          inflight_p2p_recv_target[b->slot] = target;
        }
        stats.num_collectives += 1u;
        StreamInternalAccess::note_comm_stream_bytes(comm_stream, b->total_tx_bytes);
        ev_join = StreamInternalAccess::record_no_flush(comm_stream);
      }
      // Signal peer receiver AFTER sender's RDMA-WRITE doorbells are flushed to NIC.
      if (!b->rem_sends.empty()) {
        const auto& s = b->rem_sends[0];
        shm_page->p2p_send[rank][s.peer][s.my_slot_idx].rtr_sob_addr.store(
            1u, std::memory_order_release);
      }
    } catch (...) {
      fail_p2p_batch(b, std::current_exception());
      return true;
    }

    if (b->has_slot) {
      std::lock_guard<std::mutex> lk(p2p_mu);
      release_p2p_slot_locked(b);
    }
    {
      std::lock_guard<std::mutex> blk(b->mu);
      b->ev_join = std::move(ev_join);
      b->stage.store(PendingP2pState::Submitted, std::memory_order_release);
      b->cv.notify_all();
    }
    return true;
  }

  void run_p2p_progress_loop() {
    while (true) {
      std::vector<std::shared_ptr<PendingP2pState>> snap;
      {
        std::unique_lock<std::mutex> lk(p2p_mu);
        p2p_cv.wait(lk, [&]() { return p2p_stop || !pending_p2p_batches.empty(); });
        if (p2p_stop && pending_p2p_batches.empty()) return;
        snap.assign(pending_p2p_batches.begin(), pending_p2p_batches.end());
      }
      bool any_progressed = false;
      for (auto& b : snap) {
        if (advance_p2p_batch(b)) {
          any_progressed = true;
          std::lock_guard<std::mutex> lk(p2p_mu);
          for (auto it = pending_p2p_batches.begin(); it != pending_p2p_batches.end(); ++it) {
            if (*it == b) {
              pending_p2p_batches.erase(it);
              break;
            }
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(p2p_mu);
        if (p2p_stop) return;
      }
      if (!any_progressed) {
        std::this_thread::yield();
      }
    }
  }

  std::vector<std::shared_ptr<PendingP2pState>> dispatch_p2p_batch_submit(
      Stream& compute_stream, const P2pOp* ops, size_t count) {
    const char* name = "Comm::p2p_batch_async";
    if (StreamInternalAccess::device(compute_stream).impl().device_uid != dev.impl().device_uid) {
      throw std::invalid_argument(std::string(name) + ": Stream belongs to a different Device");
    }
    if (compute_stream.kind() != StreamKind::Compute) {
      throw std::invalid_argument(std::string(name) + ": requires a Compute stream");
    }
    if (count == 0u) {
      return {};
    }
    if (!ops) {
      throw std::invalid_argument(std::string(name) + ": null ops pointer");
    }
    if (compute_stream.is_capturing() || StreamInternalAccess::is_comm_capture_attached(comm_stream)) {
      throw std::logic_error(
          std::string(name) + ": P2P batch transfer is not supported during Graph capture");
    }

    struct SelfOp {
      uint64_t addr = 0;
      size_t bytes = 0;
      int32_t tag = 0;
    };

    std::unordered_map<int32_t, std::deque<SelfOp>> self_sends_by_tag;
    std::vector<SelfOp> self_recvs;
    size_t self_send_count = 0u;
    std::vector<PendingP2pRemSend> rem_sends;
    std::vector<PendingP2pRemRecv> rem_recvs;
    std::array<size_t, kMaxWorldSize> per_peer_sends{};
    std::array<size_t, kMaxWorldSize> per_peer_recvs{};

    for (size_t i = 0u; i < count; ++i) {
      const P2pOp& op = ops[i];
      if (op.peer >= world_size) {
        throw std::invalid_argument(
            std::string(name) + ": peer rank " + std::to_string(op.peer) +
            " out of [0, " + std::to_string(world_size) + ")");
      }
      if (op.bytes > 0u) {
        if (op.addr == 0u) {
          throw std::invalid_argument(std::string(name) + ": null device address for non-empty op");
        }
        if (op.bytes > std::numeric_limits<uint64_t>::max() - op.addr) {
          throw std::invalid_argument(std::string(name) + ": address range overflows uint64");
        }
      }
      if (op.peer == rank) {
        if (op.kind == P2pOpKind::Send) {
          self_sends_by_tag[op.tag].push_back(SelfOp{op.addr, op.bytes, op.tag});
          ++self_send_count;
        } else {
          self_recvs.push_back(SelfOp{op.addr, op.bytes, op.tag});
        }
      } else {
        if (op.kind == P2pOpKind::Send) {
          per_peer_sends[op.peer] += 1u;
          PendingP2pRemSend s{};
          s.peer = op.peer;
          s.lva = op.addr;
          s.bytes = op.bytes;
          s.tag = op.tag;
          rem_sends.push_back(s);
        } else {
          per_peer_recvs[op.peer] += 1u;
          PendingP2pRemRecv r{};
          r.peer = op.peer;
          r.rva = op.addr;
          r.bytes = op.bytes;
          r.tag = op.tag;
          rem_recvs.push_back(r);
        }
      }
    }

    // Match self-copies strictly by tag (FIFO per tag).
    if (self_send_count != self_recvs.size()) {
      throw std::invalid_argument(
          std::string(name) + ": self-send count (" + std::to_string(self_send_count) +
          ") does not match self-recv count (" + std::to_string(self_recvs.size()) + ")");
    }
    std::vector<std::pair<SelfOp, SelfOp>> matched_self_pairs;
    matched_self_pairs.reserve(self_recvs.size());
    for (const auto& r : self_recvs) {
      auto it = self_sends_by_tag.find(r.tag);
      if (it == self_sends_by_tag.end() || it->second.empty()) {
        throw std::invalid_argument(
            std::string(name) + ": unmatched self-recv tag=" + std::to_string(r.tag));
      }
      SelfOp s = it->second.front();
      it->second.pop_front();
      if (s.bytes != r.bytes) {
        throw std::invalid_argument(
            std::string(name) + ": self-copy byte count mismatch (" +
            std::to_string(s.bytes) + " vs " + std::to_string(r.bytes) +
            ") for tag=" + std::to_string(r.tag));
      }
      matched_self_pairs.emplace_back(s, r);
    }

    // Remote pre-flight checks BEFORE publishing anything to shared memory.
    if (!rem_sends.empty() || !rem_recvs.empty()) {
      if (!shm_page) {
        throw std::runtime_error(
            std::string(name) + ": requires same-node POSIX shared-memory rendezvous");
      }
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (per_peer_sends[p] > kP2pRingCap || per_peer_recvs[p] > kP2pRingCap) {
          throw std::invalid_argument(
              std::string(name) + ": single batch exceeds per-peer P2P table capacity (" +
              std::to_string(kP2pRingCap) + ")");
        }
      }
    }

    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need_wqes{};
    uint32_t tx_wqes = 0u;
    uint32_t rx_wqes = 0u;
    uint64_t total_tx_bytes = 0ull;
    for (const auto& r : rem_recvs) {
      need_wqes[r.peer][0] += 1u;  // 16B RTR WQE
      if (r.bytes > 0u) {
        rx_wqes += detail::count_striped_wqes(r.bytes, peers[r.peer].num_links);
      }
    }
    for (const auto& s : rem_sends) {
      total_tx_bytes += s.bytes;
      if (s.bytes > 0u) {
        size_t off[3]{}, len[3]{};
        const int nl = detail::stripe_bytes(s.bytes, peers[s.peer].num_links, off, len);
        for (int l = 0; l < nl; ++l) {
          const uint32_t nw = static_cast<uint32_t>(
              (len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
          need_wqes[s.peer][static_cast<size_t>(l)] += nw;
          tx_wqes += nw;
        }
      }
    }
    const uint32_t exp_rtr = static_cast<uint32_t>(rem_sends.size());
    const uint32_t exp_done = rx_wqes + tx_wqes;
    if (exp_rtr > 0x7FFFu || exp_done > 0x7FFFu) {
      throw std::invalid_argument(
          std::string(name) + ": batch exceeds 15-bit GP SOB WQE count limit");
    }
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        if (need_wqes[p][li] >= peers[p].links[li].wq_size - 4u) {
          throw std::invalid_argument(
              std::string(name) + ": single batch exceeds QP WQE depth (" +
              std::to_string(peers[p].links[li].wq_size) + ")");
        }
      }
    }

    // Execute tag-matched self-copies via Compute EDMA (after draining prior async comm).
    if (!matched_self_pairs.empty()) {
      Event comm_ev{};
      {
        std::lock_guard<std::mutex> clk(comm_mu);
        comm_ev = comm_stream.record();
      }
      compute_stream.wait(comm_ev);
      for (const auto& kv : matched_self_pairs) {
        if (kv.first.bytes > 0u && kv.first.addr != kv.second.addr) {
          compute_stream.edma_copy(AddrRef(kv.second.addr),
                                   AddrRef(kv.first.addr),
                                   kv.first.bytes);
        }
      }
    }
    if (rem_sends.empty() && rem_recvs.empty()) {
      return {};
    }

    // Record Compute -> Comm fork event immediately on the calling thread BEFORE publishing.
    // Create ONE independent per-message PendingP2pState per remote send/recv so mismatched
    // batching across two ranks (e.g. Rank 0 batches [send(1), send(2)] while Rank 1 waits on
    // recv(1) before posting recv(2)) can NEVER form a batch-level wait cycle.
    const Event ev_fork = compute_stream.record();
    const auto now = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<PendingP2pState>> states;
    states.reserve(rem_sends.size() + rem_recvs.size());

    for (auto& s : rem_sends) {
      auto b = std::make_shared<PendingP2pState>();
      b->ev_fork = ev_fork;
      b->start_time = now;
      b->total_tx_bytes = s.bytes;
      b->exp_rtr = 1u;
      if (s.bytes > 0u) {
        size_t off[3]{}, len[3]{};
        const int nl = detail::stripe_bytes(s.bytes, peers[s.peer].num_links, off, len);
        for (int l = 0; l < nl; ++l) {
          const uint32_t nw = static_cast<uint32_t>(
              (len[l] + detail::kSuMaxWqeBytes - 1u) / detail::kSuMaxWqeBytes);
          b->need_wqes[s.peer][static_cast<size_t>(l)] += nw;
          b->tx_wqes += nw;
        }
      }
      b->exp_done = b->tx_wqes;
      b->rem_sends.push_back(std::move(s));
      states.push_back(std::move(b));
    }
    for (auto& r : rem_recvs) {
      auto b = std::make_shared<PendingP2pState>();
      b->ev_fork = ev_fork;
      b->start_time = now;
      if (r.bytes > 0u) {
        b->exp_done = detail::count_striped_wqes(r.bytes, peers[r.peer].num_links);
      }
      b->rem_recvs.push_back(std::move(r));
      states.push_back(std::move(b));
    }

    // Phase A (Non-blocking SHM publish with tag + monotonic FIFO seq; holds 0 hardware SOBs).
    // Enqueue all per-message states into `pending_p2p_batches` immediately so FIFO ordering
    // checks across same-(peer, tag) ops in the same or earlier calls are globally consistent.
    {
      std::lock_guard<std::mutex> lk(p2p_mu);
      const auto pub_t0 = std::chrono::steady_clock::now();
      auto find_free_send_slot = [&](uint32_t peer) -> size_t {
        while (true) {
          for (size_t idx = 0u; idx < kP2pRingCap; ++idx) {
            if (shm_page->p2p_send[rank][peer][idx].state.load(std::memory_order_acquire) == 0u) {
              return idx;
            }
          }
          const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - pub_t0)
                              .count();
          if (us >= 30'000'000LL) {
            throw std::runtime_error(
                "Comm::p2p_batch_async: timed out waiting for free P2P send SHM slot");
          }
          std::this_thread::yield();
        }
      };
      auto find_free_recv_slot = [&](uint32_t peer) -> size_t {
        while (true) {
          for (size_t idx = 0u; idx < kP2pRingCap; ++idx) {
            if (shm_page->p2p_recv[peer][rank][idx].state.load(std::memory_order_acquire) == 0u) {
              return idx;
            }
          }
          const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - pub_t0)
                              .count();
          if (us >= 30'000'000LL) {
            throw std::runtime_error(
                "Comm::p2p_batch_async: timed out waiting for free P2P recv SHM slot");
          }
          std::this_thread::yield();
        }
      };

      for (auto& b : states) {
        for (auto& s : b->rem_sends) {
          const size_t idx = find_free_send_slot(s.peer);
          auto& desc = shm_page->p2p_send[rank][s.peer][idx];
          desc.bytes = static_cast<uint64_t>(s.bytes);
          desc.rtr_sob_addr.store(0u, std::memory_order_relaxed);
          const uint64_t seq_val = ++p2p_send_seq[s.peer];
          desc.seq = seq_val;
          desc.tag = s.tag;
          desc.state.store(1u, std::memory_order_release);
          shm_page->p2p_send_pub_seq[rank][s.peer].store(seq_val, std::memory_order_release);
          s.my_slot_idx = idx;
          s.my_seq = seq_val;
        }
        for (auto& r : b->rem_recvs) {
          const size_t idx = find_free_recv_slot(r.peer);
          auto& desc = shm_page->p2p_recv[r.peer][rank][idx];
          desc.recv_va = r.rva;
          desc.bytes = static_cast<uint64_t>(r.bytes);
          desc.done_sob_addr.store(0u, std::memory_order_relaxed);
          const uint64_t seq_val = ++p2p_recv_seq[r.peer];
          desc.seq = seq_val;
          desc.tag = r.tag;
          desc.state.store(1u, std::memory_order_release);
          shm_page->p2p_recv_pub_seq[r.peer][rank].store(seq_val, std::memory_order_release);
          r.my_slot_idx = idx;
          r.my_seq = seq_val;
        }
        pending_p2p_batches.push_back(b);
      }
    }

    // Fast path: spin briefly (~200 us) on calling thread so synchronized `batch_isend_irecv`
    // and in-order `send`/`recv` complete with zero background thread creation.
    const auto fast_t0 = std::chrono::steady_clock::now();
    for (uint32_t spins = 0u; ; ++spins) {
      bool all_done = true;
      for (auto& b : states) {
        if (b->stage.load(std::memory_order_acquire) >= PendingP2pState::Submitted) continue;
        if (advance_p2p_batch(b)) {
          std::lock_guard<std::mutex> lk(p2p_mu);
          for (auto it = pending_p2p_batches.begin(); it != pending_p2p_batches.end(); ++it) {
            if (*it == b) {
              pending_p2p_batches.erase(it);
              break;
            }
          }
        } else {
          all_done = false;
        }
      }
      if (all_done) {
        return states;
      }
      if (spins < 1024u) {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
      } else {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - fast_t0)
                            .count();
        if (us >= 200LL) break;
        std::this_thread::yield();
      }
    }

    // Out-of-order / mismatched-batch async path: ensure lazy background P2P progress worker
    // is running so every message progresses independently after submission.
    {
      std::lock_guard<std::mutex> lk(p2p_mu);
      if (!p2p_thread.joinable() && !p2p_stop) {
        p2p_thread = std::thread([this]() { run_p2p_progress_loop(); });
      }
    }
    p2p_cv.notify_one();
    return states;
  }

  Event dispatch_p2p_batch_async(Stream& compute_stream, const P2pOp* ops, size_t count) {
    auto states = dispatch_p2p_batch_submit(compute_stream, ops, count);
    if (states.empty()) return Event{};
    std::exception_ptr first_err;
    bool any_submitted = false;
    for (auto& b : states) {
      std::unique_lock<std::mutex> blk(b->mu);
      b->cv.wait(blk, [&]() {
        return b->stage.load(std::memory_order_acquire) >= PendingP2pState::Submitted;
      });
      if (b->err && !first_err) first_err = b->err;
      if (b->ev_join.valid()) any_submitted = true;
    }
    if (first_err) std::rethrow_exception(first_err);
    if (!any_submitted) return Event{};
    // Per-message states may match and submit to the FIFO `comm_stream` in any order;
    // recording a fresh Event AFTER all states reached Submitted strictly dominates every
    // individual message's `ev_join`.
    std::lock_guard<std::mutex> clk(comm_mu);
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
                                                  CommOpKind kind,
                                                  uint64_t send_addr, uint64_t recv_addr,
                                                  size_t count, DType dtype, ReduceOp op,
                                                  uint32_t root, bool require_registered) {
  if (StreamInternalAccess::is_comm_capture_attached(impl->comm_stream)) {
    throw std::logic_error(
        "GraphExec::launch(): associated Comm stream is currently attached to an active capture");
  }
  impl->validate_collective_addrs(kind, send_addr, recv_addr, count, dtype, op, root,
                                  require_registered);
}

Event CommInternalAccess::enqueue_comm_step_async(const std::shared_ptr<Comm::Impl>& impl,
                                                  CommOpKind kind,
                                                  uint64_t send_addr, uint64_t recv_addr,
                                                  size_t count, DType dtype, ReduceOp op,
                                                  uint32_t root,
                                                  const detail::LongSoRef* wait_refs,
                                                  size_t num_wait_refs,
                                                  bool* has_cached_peer_vas,
                                                  uint64_t* cached_peer_recv_vas,
                                                  bool allow_dynamic_va_exchange,
                                                  bool submit_now,
                                                  void (*flush_cb)(void*),
                                                  void* flush_ctx) {
  return impl->enqueue_collective(kind, send_addr, recv_addr, count, dtype, op, root,
                                  wait_refs, num_wait_refs, has_cached_peer_vas,
                                  cached_peer_recv_vas, allow_dynamic_va_exchange,
                                  submit_now, flush_cb, flush_ctx);
}

void CommInternalAccess::validate_comm_v_step_addrs(const std::shared_ptr<Comm::Impl>& impl,
                                                    CommOpKind kind,
                                                    uint64_t send_addr, uint64_t recv_addr,
                                                    const size_t* send_bytes,
                                                    const size_t* recv_bytes,
                                                    DType dtype, ReduceOp op,
                                                    bool require_registered) {
  if (StreamInternalAccess::is_comm_capture_attached(impl->comm_stream)) {
    throw std::logic_error(
        "GraphExec::launch(): associated Comm stream is currently attached to an active capture");
  }
  impl->validate_collective_v_addrs(kind, send_addr, recv_addr, send_bytes, recv_bytes,
                                    dtype, op, require_registered);
}

Event CommInternalAccess::enqueue_comm_v_step_async(const std::shared_ptr<Comm::Impl>& impl,
                                                    CommOpKind kind,
                                                    uint64_t send_addr, uint64_t recv_addr,
                                                    const size_t* send_bytes,
                                                    const size_t* recv_bytes,
                                                    DType dtype, ReduceOp op,
                                                    const detail::LongSoRef* wait_refs,
                                                    size_t num_wait_refs,
                                                    bool* has_cached_peer_vas,
                                                    uint64_t* cached_peer_recv_vas,
                                                    bool allow_dynamic_va_exchange,
                                                    bool submit_now,
                                                    void (*flush_cb)(void*),
                                                    void* flush_ctx) {
  return impl->enqueue_collective_v(kind, send_addr, recv_addr, send_bytes, recv_bytes,
                                    dtype, op, wait_refs, num_wait_refs, has_cached_peer_vas,
                                    cached_peer_recv_vas, allow_dynamic_va_exchange,
                                    submit_now, flush_cb, flush_ctx);
}

Event CommInternalAccess::enqueue_small_inbox_async(const std::shared_ptr<Comm::Impl>& impl,
                                                    uint64_t send_addr, uint64_t recv_addr,
                                                    size_t count, DType dtype, ReduceOp op,
                                                    const detail::LongSoRef* wait_refs,
                                                    size_t num_wait_refs,
                                                    int32_t fixed_slot,
                                                    bool submit_now,
                                                    void (*flush_cb)(void*),
                                                    void* flush_ctx) {
  return impl->enqueue_small_inbox(send_addr, recv_addr, count, dtype, op,
                                   wait_refs, num_wait_refs, fixed_slot, nullptr,
                                   submit_now, flush_cb, flush_ctx);
}

Event CommInternalAccess::enqueue_small_broadcast_async(const std::shared_ptr<Comm::Impl>& impl,
                                                        uint64_t buf_addr,
                                                        size_t count, DType dtype, uint32_t root,
                                                        const detail::LongSoRef* wait_refs,
                                                        size_t num_wait_refs,
                                                        int32_t fixed_slot,
                                                        bool submit_now,
                                                        void (*flush_cb)(void*),
                                                        void* flush_ctx) {
  return impl->enqueue_broadcast(buf_addr, count, dtype, root, wait_refs, num_wait_refs,
                                 /*use_inbox=*/true, fixed_slot, nullptr, nullptr,
                                 /*allow_dynamic_va_exchange=*/false, nullptr,
                                 submit_now, flush_cb, flush_ctx);
}

void CommInternalAccess::flush_comm_stream(const std::shared_ptr<Comm::Impl>& impl) {
  (void)impl->flush_comm_stream_with_profiler();
}

bool CommInternalAccess::comm_stream_dirty_or_faulted(
    const std::shared_ptr<Comm::Impl>& impl) noexcept {
  if (!impl) return false;
  std::lock_guard<std::mutex> lk(impl->comm_mu);
  return StreamInternalAccess::ccb_dirty(impl->comm_stream) ||
         StreamInternalAccess::is_faulted(impl->comm_stream);
}

void CommInternalAccess::fault_comm_stream(const std::shared_ptr<Comm::Impl>& impl) noexcept {
  if (impl) {
    std::lock_guard<std::mutex> lk(impl->comm_mu);
    StreamInternalAccess::fault_and_quarantine(impl->comm_stream);
  }
}

uint32_t CommInternalAccess::comm_rank(const std::shared_ptr<Comm::Impl>& impl) noexcept {
  return impl ? impl->rank : 0u;
}

void CommInternalAccess::record_inbox_consumer_lso(const std::shared_ptr<Comm::Impl>& impl,
                                                   const detail::LongSoRef& lso) {
  if (impl && lso.valid()) {
    std::lock_guard<std::mutex> lk(impl->comm_mu);
    impl->prev_inbox_consumer_frontier.merge(lso);
  }
}

Event CommInternalAccess::launch_comm_step(const std::shared_ptr<Comm::Impl>& impl,
                                           Stream& compute_stream,
                                           CommOpKind kind,
                                           uint64_t send_addr, uint64_t recv_addr,
                                           size_t count, DType dtype, ReduceOp op,
                                           uint32_t root,
                                           bool defer_compute_wait_submit) {
  StreamInternalAccess::flush_eager_batch(compute_stream);
  const auto frontier = StreamInternalAccess::collect_frontier(compute_stream);
  Event ev_comm = enqueue_comm_step_async(
      impl, kind, send_addr, recv_addr, count, dtype, op, root,
      frontier.data(), frontier.size(), nullptr, nullptr,
      /*allow_dynamic_va_exchange=*/true);

  const detail::LongSoRef comm_ref = StreamInternalAccess::event_long_so(ev_comm);
  if (comm_ref.valid()) {
    StreamInternalAccess::ensure_ccb_space(compute_stream, 512u);
    StreamInternalAccess::emit_wait_long_so(
        compute_stream, comm_ref,
        StreamInternalAccess::hw_wait_fence_id(compute_stream),
        /*submit_now=*/!defer_compute_wait_submit);
    if (!defer_compute_wait_submit) {
      std::lock_guard<std::mutex> lk(impl->comm_mu);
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
  if (cfg.world_size < 2u || cfg.world_size > kMaxWorldSize) {
    throw std::invalid_argument(
        "Comm::create: world_size must be in [2, 8] for same-node HLS2 scale-up (got " +
        std::to_string(cfg.world_size) + ")");
  }
  if (cfg.rank >= cfg.world_size) {
    throw std::invalid_argument("Comm::create: rank out of [0, world_size)");
  }
  if (!cfg.oob_allgather) {
    throw std::invalid_argument("Comm::create: CommConfig::oob_allgather callback is required");
  }

  detail::DeviceLease comm_lease(
      dev.impl().lifetime, detail::DeviceResourceKind::Comm, "Comm::create");
  Stream cs = StreamInternalAccess::create_comm_stream(dev);
  auto impl = std::make_shared<Impl>(std::move(comm_lease), dev, cfg.rank, cfg.world_size,
                                     cfg.oob_allgather, std::move(cs));

  // 1. Exchange module_ids across all ranks and verify distinct HLS2 module IDs in [0..7].
  const uint32_t my_mod = dev.props().module_id;
  std::vector<uint32_t> mods(cfg.world_size, 0u);
  impl->oob_allgather(&my_mod, mods.data(), sizeof(uint32_t));

  uint8_t seen_mod[8]{};
  for (uint32_t r = 0u; r < cfg.world_size; ++r) {
    if (mods[r] >= 8u) {
      throw std::invalid_argument("Comm::create: peer module_id out of HLS2 range [0..7]");
    }
    if (seen_mod[mods[r]]) {
      throw std::invalid_argument("Comm::create: duplicate module_id across ranks");
    }
    seen_mod[mods[r]] = 1u;
  }

  // 2. Obtain Device-shared HblTransport (supports arbitrary overlapping Comm instances!)
  //    and create/INIT 3 direct HLS2 QPs per peer rank.
  auto& tr = dev.impl().hbl_transport();
  for (uint32_t p = 0u; p < cfg.world_size; ++p) {
    if (p == cfg.rank) continue;
    auto& pc = impl->peers[p];
    pc.module_id = mods[p];
    uint32_t loc_ports[3]{}, peer_ports[3]{};
    pc.num_links = detail::find_hls2_scaleup_links(my_mod, mods[p], loc_ports, peer_ports);
    if (pc.num_links != 3) {
      throw std::runtime_error(
          "Comm::create: failed to resolve 3 direct HLS2 scale-up links between module " +
          std::to_string(my_mod) + " and module " + std::to_string(mods[p]));
    }
    for (int l = 0; l < pc.num_links; ++l) {
      tr.create_init_qp(pc.links[static_cast<size_t>(l)], loc_ports[l], kQpWqSize);
    }
  }

  // 3. Allocate private Sync Manager GP SOBs (SM dcore 1) + GP monitor + 64B RTR dummy HBM.
  auto& sp = dev.impl().sync_pool();
  impl->sob_base = sp.alloc_sob(detail::SyncDomain::NetworkDcore1, kTotalSobCount);
  impl->gp_mon = sp.alloc_mon(detail::SyncDomain::NetworkDcore1, 1u);
  impl->rtr_dummy_buf = dev.impl().alloc_from_pool(
      dev.impl().pool_hbm, 64u, 256u, /*track_external=*/false);
  dev.impl().memset_u32_with_dst_quarantine(dev, impl->rtr_dummy_buf, 0u, 64u);
  const size_t inbox_bytes = kNumSyncSlots * (cfg.world_size - 1u) * kSmallArMaxBytes;
  impl->inbox_buf = dev.impl().alloc_from_pool(
      dev.impl().pool_hbm, inbox_bytes, 256u, /*track_external=*/false);
  dev.impl().memset_u32_with_dst_quarantine(dev, impl->inbox_buf, 0u, inbox_bytes);
  detail::validate_channel_slot_bytes(cfg.channel_slot_bytes, cfg.world_size);
  impl->channel_slot_bytes = cfg.channel_slot_bytes;
  if (impl->channel_slot_bytes > 0u) {
    const size_t channel_bytes = kChannelSlots * impl->channel_slot_bytes;
    impl->channel_buf = dev.impl().alloc_from_pool(
        dev.impl().pool_hbm, channel_bytes, 256u, /*track_external=*/false);
  }
  {
    const auto code_ip = detail::emit_comm_inbox_reduce_bf16_vliw(cfg.world_size, cfg.rank, true);
    const auto code_oop = detail::emit_comm_inbox_reduce_bf16_vliw(cfg.world_size, cfg.rank, false);
    const auto code_r2d_bf16 = detail::emit_comm_reduce_2d_vliw(DType::BF16, cfg.world_size);
    const auto code_r2d_fp32 = detail::emit_comm_reduce_2d_vliw(DType::FP32, cfg.world_size);
    impl->small_ar_inplace_kern = TpcKernelAccess::load_raw_text_internal(
        dev, code_ip.data(), code_ip.size(), /*small_vlm=*/true);
    impl->small_ar_oop_kern = TpcKernelAccess::load_raw_text_internal(
        dev, code_oop.data(), code_oop.size(), /*small_vlm=*/true);
    impl->reduce_2d_bf16_kern = TpcKernelAccess::load_raw_text_internal(
        dev, code_r2d_bf16.data(), code_r2d_bf16.size(), /*small_vlm=*/true);
    impl->reduce_2d_fp32_kern = TpcKernelAccess::load_raw_text_internal(
        dev, code_r2d_fp32.data(), code_r2d_fp32.size(), /*small_vlm=*/true);
  }

  // Zero all 3 * kNumSyncSlots + 2 * kNumP2pSlots GP SOBs via scaleout_send ARC and sync once.
  for (size_t s = 0; s < kNumSyncSlots; ++s) {
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->slot_rtr_sob(s), 0u, false);
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->slot_p1_sob(s), 0u, false);
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->slot_p2_sob(s), 0u, false);
  }
  for (size_t s = 0; s < kNumP2pSlots; ++s) {
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->p2p_tx_ack_sob(s), 0u, false);
    StreamInternalAccess::emit_reset_sob(impl->comm_stream, impl->p2p_done_sob(s), 0u, false);
  }
  const uint64_t init_t = StreamInternalAccess::bump_comm_target_and_signal(impl->comm_stream);
  StreamInternalAccess::wait_target(impl->comm_stream, init_t);

  // 4. Exchange QP numbers, dummy VA, GP SOB addresses, and optional /dev/shm VA page.
  HandshakePacket my_hs{};
  my_hs.rank = cfg.rank;
  my_hs.module_id = my_mod;
  for (uint32_t p = 0u; p < cfg.world_size; ++p) {
    if (p == cfg.rank) continue;
    for (int l = 0; l < impl->peers[p].num_links; ++l) {
      my_hs.qpn[p][l] = impl->peers[p].links[static_cast<size_t>(l)].local_qpn;
    }
  }
  my_hs.rtr_dummy_va = impl->rtr_dummy_buf.dev_addr;
  my_hs.inbox_va = impl->inbox_buf.dev_addr;
  my_hs.channel_va = impl->channel_buf.dev_addr;
  my_hs.channel_slot_bytes = static_cast<uint64_t>(impl->channel_slot_bytes);
  for (size_t s = 0; s < kNumSyncSlots; ++s) {
    my_hs.rtr_sob_addr[s] = impl->slot_rtr_sob(s).mmio_addr();
    my_hs.p1_sob_addr[s]  = impl->slot_p1_sob(s).mmio_addr();
    my_hs.p2_sob_addr[s]  = impl->slot_p2_sob(s).mmio_addr();
  }

  std::string created_shm_path;
  if (cfg.rank == 0u) {
    static std::atomic<uint64_t> g_shm_seq{1};
    const uint64_t seq_id = g_shm_seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t ts = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    char path[64]{};
    std::snprintf(path, sizeof(path), "/dev/shm/grt_va_%d_%llu_%llu",
                  static_cast<int>(::getpid()),
                  static_cast<unsigned long long>(seq_id),
                  static_cast<unsigned long long>(ts & 0xFFFFFu));
    const int sfd = ::open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (sfd >= 0) {
      if (::ftruncate(sfd, static_cast<off_t>(kShmVaBytes)) == 0) {
        void* p = ::mmap(nullptr, kShmVaBytes, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
        if (p != MAP_FAILED) {
          std::memset(p, 0, kShmVaBytes);
          impl->shm_page = new (p) ShmVaPage();
          static_assert(sizeof(my_hs.shm_path) == sizeof(path));
          std::memcpy(my_hs.shm_path, path, sizeof(my_hs.shm_path));
          created_shm_path = path;
        }
      }
      ::close(sfd);
      if (!impl->shm_page) {
        ::unlink(path);
      }
    }
  }

  std::vector<HandshakePacket> all_hs(cfg.world_size);
  impl->oob_allgather(&my_hs, all_hs.data(), sizeof(HandshakePacket));

  // 5. Populate peer metadata, map shared VA page, & transition all peer QPs RTR -> RTS.
  if (cfg.rank != 0u && all_hs[0].shm_path[0] != '\0') {
    char peer_path[65]{};
    std::memcpy(peer_path, all_hs[0].shm_path, 64u);
    peer_path[64] = '\0';
    const int sfd = ::open(peer_path, O_RDWR);
    if (sfd >= 0) {
      void* p = ::mmap(nullptr, kShmVaBytes, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
      if (p != MAP_FAILED) {
        impl->shm_page = static_cast<ShmVaPage*>(p);
      }
      ::close(sfd);
    }
  }
  for (uint32_t p = 0u; p < cfg.world_size; ++p) {
    if (all_hs[p].channel_slot_bytes != my_hs.channel_slot_bytes) {
      throw std::invalid_argument(
          "Comm::create: mismatched CommConfig::channel_slot_bytes across ranks (" +
          std::to_string(my_hs.channel_slot_bytes) + " vs " +
          std::to_string(all_hs[p].channel_slot_bytes) + ")");
    }
    if (p == cfg.rank) continue;
    auto& pc = impl->peers[p];
    const HandshakePacket& peer_hs = all_hs[p];
    pc.rtr_dummy_va = peer_hs.rtr_dummy_va;
    pc.inbox_va = peer_hs.inbox_va;
    pc.channel_va = peer_hs.channel_va;
    for (size_t s = 0; s < kNumSyncSlots; ++s) {
      pc.rtr_sob_addr[s] = peer_hs.rtr_sob_addr[s];
      pc.p1_sob_addr[s]  = peer_hs.p1_sob_addr[s];
      pc.p2_sob_addr[s]  = peer_hs.p2_sob_addr[s];
    }
    for (int l = 0; l < pc.num_links; ++l) {
      tr.connect_qp_scaleup(pc.links[static_cast<size_t>(l)], peer_hs.qpn[cfg.rank][l]);
    }
  }
  const uint8_t ready_byte = impl->shm_page ? 2u : 1u;
  std::vector<uint8_t> ready_all(cfg.world_size, 0u);
  impl->oob_allgather(&ready_byte, ready_all.data(), 1u);
  // Immediately unlink /dev/shm file after all ranks mapped it -> zero filesystem artifacts ever!
  if (!created_shm_path.empty()) {
    ::unlink(created_shm_path.c_str());
  }
  bool all_shm_ok = true;
  for (uint8_t b : ready_all) {
    if (b != 2u) {
      all_shm_ok = false;
      break;
    }
  }
  if (!all_shm_ok && impl->shm_page) {
    ::munmap(impl->shm_page, kShmVaBytes);
    impl->shm_page = nullptr;
  }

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
  std::vector<RegBufExchange> all_ex(impl_->world_size);
  {
    std::lock_guard<std::mutex> vlk(impl_->va_mu);
    impl_->oob_allgather(&my_ex, all_ex.data(), sizeof(RegBufExchange));
  }

  std::vector<uint64_t> peer_vas(impl_->world_size, 0u);
  for (uint32_t r = 0u; r < impl_->world_size; ++r) {
    if (all_ex[r].bytes != all_ex[0].bytes) {
      throw std::invalid_argument(
          "Comm::register_buffer: mismatched buffer sizes across ranks (" +
          std::to_string(all_ex[0].bytes) + " vs " + std::to_string(all_ex[r].bytes) + ")");
    }
    if (all_ex[r].dev_addr == 0u) {
      throw std::invalid_argument("Comm::register_buffer: peer passed null device address");
    }
    peer_vas[r] = all_ex[r].dev_addr;
  }
  {
    std::lock_guard<std::mutex> rlk(impl_->comm_mu);
    impl_->reg_table.register_entry(dev_addr, bytes, std::move(peer_vas));
  }
}

void Comm::unregister_buffer(uint64_t dev_addr) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  // Snapshot and flush all rounds enqueued up to entry, then drop `comm_mu` across
  // the blocking `observe_wait_target()` so concurrent Compute/P2P paths never stall.
  std::unique_lock<std::mutex> lk(impl_->comm_mu);
  for (;;) {
    if (StreamInternalAccess::comm_attached_graph_id(impl_->comm_stream) != 0u) {
      throw std::logic_error(
          "Comm::unregister_buffer: cannot unregister while Comm::stream() is attached to an active capture");
    }
    if (impl_->dev.is_faulted()) {
      throw std::runtime_error(
          "Comm::unregister_buffer: Device is permanently faulted (fail-stop)");
    }
    (void)impl_->flush_comm_stream_with_profiler_locked();
    impl_->reap_completed_rounds();
    uint64_t drain_target = StreamInternalAccess::current_long_so(impl_->comm_stream).target;
    if (!impl_->inflight_rounds.empty() && impl_->inflight_rounds.back().target > drain_target) {
      drain_target = impl_->inflight_rounds.back().target;
    }
    if (drain_target == 0u ||
        StreamInternalAccess::poll_target(impl_->comm_stream, drain_target)) {
      break;
    }
    lk.unlock();
    try {
      StreamInternalAccess::observe_wait_target(impl_->comm_stream, drain_target);
    } catch (...) {
      lk.lock();
      throw;
    }
    lk.lock();
  }
  impl_->reg_table.unregister_entry(dev_addr);
}

bool Comm::is_registered(uint64_t dev_addr, size_t bytes) const {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  std::lock_guard<std::mutex> lk(impl_->comm_mu);
  return impl_->reg_table.is_registered(dev_addr, bytes);
}

void Comm::all_reduce(Stream& stream, AddrRef send, AddrRef recv,
                      size_t count, DType dtype, ReduceOp op, ReduceMode mode) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  if (mode == ReduceMode::DeterministicFp32 || dtype == DType::FP32) {
    impl_->dispatch_deterministic_reduce(impl_, stream, CommOpKind::AllReduce,
                                         send, recv, count, dtype, op);
    return;
  }
  impl_->dispatch_public_collective(impl_, stream, CommOpKind::AllReduce,
                                    send, recv, count, dtype, op);
}

void Comm::reduce_scatter(Stream& stream, AddrRef send, AddrRef recv,
                          size_t recv_count, DType dtype, ReduceOp op, ReduceMode mode) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  if (mode == ReduceMode::DeterministicFp32 || dtype == DType::FP32) {
    impl_->dispatch_deterministic_reduce(impl_, stream, CommOpKind::ReduceScatter,
                                         send, recv, recv_count, dtype, op);
    return;
  }
  impl_->dispatch_public_collective(impl_, stream, CommOpKind::ReduceScatter,
                                    send, recv, recv_count, dtype, op);
}

void Comm::all_gather(Stream& stream, AddrRef send, AddrRef recv,
                      size_t send_bytes) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective(impl_, stream, CommOpKind::AllGather,
                                    send, recv, send_bytes, DType::UINT8, ReduceOp::Sum);
}

void Comm::all_to_all(Stream& stream, AddrRef send, AddrRef recv,
                      size_t chunk_bytes) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective(impl_, stream, CommOpKind::AllToAll,
                                    send, recv, chunk_bytes, DType::UINT8, ReduceOp::Sum);
}

void Comm::broadcast(Stream& stream, AddrRef buf, size_t total_bytes, uint32_t root) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective(impl_, stream, CommOpKind::Broadcast,
                                    buf, buf, total_bytes, DType::UINT8, ReduceOp::Sum, root);
}

void Comm::all_gather_v(Stream& stream, AddrRef send, AddrRef recv,
                        const size_t* byte_counts) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective_v(impl_, stream, CommOpKind::AllGatherV,
                                      send, recv, byte_counts, byte_counts, nullptr,
                                      DType::UINT8, ReduceOp::Sum);
}

void Comm::all_gather_v(Stream& stream, AddrRef send, AddrRef recv,
                        const CommSliceArg& slices) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective_v(impl_, stream, CommOpKind::AllGatherV,
                                      send, recv, slices.max_send_bytes.data(),
                                      slices.max_recv_bytes.data(), &slices,
                                      DType::UINT8, ReduceOp::Sum);
}

void Comm::reduce_scatter_v(Stream& stream, AddrRef send, AddrRef recv,
                            const size_t* recv_bytes, DType dtype, ReduceOp op) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective_v(impl_, stream, CommOpKind::ReduceScatterV,
                                      send, recv, recv_bytes, recv_bytes, nullptr, dtype, op);
}

void Comm::reduce_scatter_v(Stream& stream, AddrRef send, AddrRef recv,
                            const CommSliceArg& slices, DType dtype, ReduceOp op) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective_v(impl_, stream, CommOpKind::ReduceScatterV,
                                      send, recv, slices.max_send_bytes.data(),
                                      slices.max_recv_bytes.data(), &slices, dtype, op);
}

void Comm::all_to_all_v(Stream& stream, AddrRef send, AddrRef recv,
                        const size_t* send_bytes, const size_t* recv_bytes) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective_v(impl_, stream, CommOpKind::AllToAllV,
                                      send, recv, send_bytes, recv_bytes, nullptr,
                                      DType::UINT8, ReduceOp::Sum);
}

void Comm::all_to_all_v(Stream& stream, AddrRef send, AddrRef recv,
                        const CommSliceArg& slices) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  impl_->dispatch_public_collective_v(impl_, stream, CommOpKind::AllToAllV,
                                      send, recv, slices.max_send_bytes.data(),
                                      slices.max_recv_bytes.data(), &slices,
                                      DType::UINT8, ReduceOp::Sum);
}

Event Comm::all_reduce_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                             size_t count, DType dtype, ReduceOp op,
                             bool force_comm_stream) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_all_reduce(
      impl_, compute_stream, send, recv, count, dtype, op, force_comm_stream);
}

Event Comm::broadcast_async(Stream& compute_stream, AddrRef buf,
                            size_t total_bytes, uint32_t root) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_broadcast(impl_, compute_stream, buf, total_bytes, root);
}

Event Comm::all_gather_v_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                               const size_t* byte_counts) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_collective_v(
      impl_, compute_stream, CommOpKind::AllGatherV, send, recv,
      byte_counts, byte_counts, nullptr, DType::UINT8, ReduceOp::Sum);
}

Event Comm::all_gather_v_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                               const CommSliceArg& slices) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_collective_v(
      impl_, compute_stream, CommOpKind::AllGatherV, send, recv,
      slices.max_send_bytes.data(), slices.max_recv_bytes.data(), &slices,
      DType::UINT8, ReduceOp::Sum);
}

Event Comm::reduce_scatter_v_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                                   const size_t* recv_bytes, DType dtype, ReduceOp op) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_collective_v(
      impl_, compute_stream, CommOpKind::ReduceScatterV, send, recv,
      recv_bytes, recv_bytes, nullptr, dtype, op);
}

Event Comm::reduce_scatter_v_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                                   const CommSliceArg& slices, DType dtype, ReduceOp op) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_collective_v(
      impl_, compute_stream, CommOpKind::ReduceScatterV, send, recv,
      slices.max_send_bytes.data(), slices.max_recv_bytes.data(), &slices, dtype, op);
}

Event Comm::all_to_all_v_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                               const size_t* send_bytes, const size_t* recv_bytes) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_collective_v(
      impl_, compute_stream, CommOpKind::AllToAllV, send, recv,
      send_bytes, recv_bytes, nullptr, DType::UINT8, ReduceOp::Sum);
}

Event Comm::all_to_all_v_async(Stream& compute_stream, AddrRef send, AddrRef recv,
                               const CommSliceArg& slices) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_async_collective_v(
      impl_, compute_stream, CommOpKind::AllToAllV, send, recv,
      slices.max_send_bytes.data(), slices.max_recv_bytes.data(), &slices,
      DType::UINT8, ReduceOp::Sum);
}

struct P2pWork::Impl {
  std::vector<std::shared_ptr<Comm::Impl::PendingP2pState>> states;
};

bool P2pWork::is_completed() const {
  if (!impl_ || impl_->states.empty()) return true;
  for (const auto& sp : impl_->states) {
    auto& b = *sp;
    const uint8_t st = b.stage.load(std::memory_order_acquire);
    if (st == Comm::Impl::PendingP2pState::Failed) continue;
    if (st != Comm::Impl::PendingP2pState::Submitted) return false;
    std::lock_guard<std::mutex> blk(b.mu);
    if (b.ev_join.valid() && !b.ev_join.is_complete()) return false;
  }
  return true;
}

bool P2pWork::is_success() const {
  if (!impl_ || impl_->states.empty()) return true;
  for (const auto& sp : impl_->states) {
    if (sp->stage.load(std::memory_order_acquire) == Comm::Impl::PendingP2pState::Failed) {
      return false;
    }
  }
  return true;
}

void P2pWork::wait_on(Stream& compute_stream) const {
  if (!impl_ || impl_->states.empty()) return;
  std::exception_ptr first_err;
  for (const auto& sp : impl_->states) {
    auto& b = *sp;
    std::unique_lock<std::mutex> blk(b.mu);
    b.cv.wait(blk, [&]() {
      return b.stage.load(std::memory_order_acquire) >= Comm::Impl::PendingP2pState::Submitted;
    });
    if (b.err && !first_err) first_err = b.err;
    if (!first_err && b.ev_join.valid()) {
      compute_stream.wait(b.ev_join);
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

void P2pWork::sync() const {
  if (!impl_ || impl_->states.empty()) return;
  std::exception_ptr first_err;
  for (const auto& sp : impl_->states) {
    auto& b = *sp;
    std::unique_lock<std::mutex> blk(b.mu);
    b.cv.wait(blk, [&]() {
      return b.stage.load(std::memory_order_acquire) >= Comm::Impl::PendingP2pState::Submitted;
    });
    if (b.err && !first_err) first_err = b.err;
    if (!first_err && b.ev_join.valid()) {
      b.ev_join.sync();
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

P2pWork Comm::p2p_batch_submit(Stream& compute_stream, const P2pOp* ops, size_t count) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  auto states = impl_->dispatch_p2p_batch_submit(compute_stream, ops, count);
  if (states.empty()) return P2pWork{};
  auto w = std::make_shared<P2pWork::Impl>();
  w->states = std::move(states);
  return P2pWork(std::move(w));
}

Event Comm::p2p_batch_async(Stream& compute_stream, const P2pOp* ops, size_t count) {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  return impl_->dispatch_p2p_batch_async(compute_stream, ops, count);
}

CommStats Comm::stats() const {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  std::lock_guard<std::mutex> lk(impl_->comm_mu);
  return impl_->stats;
}

void Comm::reset_stats() {
  if (!impl_) throw std::logic_error("Operation on moved-from Comm");
  std::lock_guard<std::mutex> lk(impl_->comm_mu);
  impl_->stats = CommStats{};
}

}  // namespace gaudirt
