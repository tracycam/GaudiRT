// SPDX-License-Identifier: Apache-2.0
// Private Gaudi2 Sync Manager (SOB / Monitor) bitmap allocator and hardware
// register encoders. Strictly internal to libgaudirt (never exposed in public headers).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gaudirt::detail {

enum class SyncDomain : uint8_t {
  ComputeDcore0 = 0,  // compute_gp_sos (DCORE0)
  NetworkDcore1 = 1,  // network_gp_sos_3 + network_gp_monitors_0..2 (DCORE1, Comm ARC local)
  ComputeDcore2 = 2,  // compute_completion_queues_sfg_sos + monitors (DCORE2)
  LongDcore3    = 3,  // long_sos + network_long_monitors / compute_gp_monitors (DCORE3, 60-bit)
};

struct SobRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint32_t domain = 0;
  uint64_t device_uid = 0;

  constexpr bool valid() const noexcept { return sm_base != 0; }
  constexpr uint64_t mmio_addr(uint32_t offset = 0) const noexcept {
    return sm_base + static_cast<uint64_t>(so_idx + offset) * 4ULL;
  }
};

struct MonRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t mon_idx = 0;
  uint32_t count = 0;
  uint32_t domain = 0;
  uint64_t device_uid = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && count > 0; }
};

struct LongSoRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint64_t target = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && target > 0; }
};

// Total physical SCAL queue slots per Gaudi2 Device (single source of truth):
//   0..1: compute0..1, 2..3: pdma_tx0..1, 4..5: pdma_rx0..1, 6..13: scaleout_send4..11,
//   14: pdma_tx2 (internal hardware timestamp observer for independent Comm intervals).
// Each physical queue persists a single monotonic 60-bit SM3 Long SO across Stream
// lifetimes (faulted slots are permanently retired), bounding distinct same-device
// hardware completion signals to at most kNumPhysicalQueueSlots.
inline constexpr size_t kNumPhysicalQueueSlots = 15u;

// Bounded stack-resident vector-clock frontier of distinct same-device Long SO targets.
// Merges duplicate producers (sm_idx, so_idx) on insert keeping max(target), and fails
// fast with std::logic_error if distinct producers ever exceed MaxProducers (never drops).
template <size_t MaxProducers = kNumPhysicalQueueSlots>
class LongSoFrontier {
 public:
  void merge(const LongSoRef& ref) {
    if (!ref.valid()) return;
    for (size_t i = 0u; i < size_; ++i) {
      if (refs_[i].sm_idx == ref.sm_idx && refs_[i].so_idx == ref.so_idx) {
        if (ref.target > refs_[i].target) {
          refs_[i].target = ref.target;
        }
        return;
      }
    }
    if (size_ >= MaxProducers) {
      throw std::logic_error(
          "LongSoFrontier: distinct producer Long SO count exceeded physical queue capacity");
    }
    refs_[size_++] = ref;
  }

  void merge_from(const LongSoFrontier& other) {
    for (size_t i = 0u; i < other.size_; ++i) {
      merge(other.refs_[i]);
    }
  }

  const LongSoRef* data() const noexcept { return refs_.data(); }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0u; }
  void clear() noexcept { size_ = 0u; }
  const LongSoRef& operator[](size_t i) const noexcept { return refs_[i]; }

 private:
  std::array<LongSoRef, MaxProducers> refs_{};
  size_t size_ = 0u;
};

// Bounded per-Stream pending cross-stream wait frontier holding ONLY flat leaf events
// (one entry per distinct producer (device_uid, sm_idx, so_idx), keeping max(target)
// and tracking per-entry `covered_target` once subsequent stream work orders after it).
template <typename LeafEventT, size_t MaxProducers = kNumPhysicalQueueSlots>
class PendingWaitFrontier {
 public:
  struct Entry {
    uint64_t device_uid = 0;
    uint32_t sm_idx = 0;
    uint32_t so_idx = 0;
    uint64_t target = 0;
    LeafEventT ev{};
    uint64_t covered_target = 0;
  };

  PendingWaitFrontier() { entries_.reserve(MaxProducers); }

  bool has_capacity_for(uint64_t device_uid, uint32_t sm_idx,
                        uint32_t so_idx) const noexcept {
    if (entries_.size() < MaxProducers) return true;
    for (const auto& e : entries_) {
      if (e.device_uid == device_uid && e.sm_idx == sm_idx && e.so_idx == so_idx) {
        return true;
      }
    }
    return false;
  }

  void merge_leaf_noexcept(uint64_t device_uid, uint32_t sm_idx, uint32_t so_idx,
                           uint64_t target, LeafEventT leaf) noexcept {
    if (target == 0u) return;
    for (auto& e : entries_) {
      if (e.device_uid == device_uid && e.sm_idx == sm_idx && e.so_idx == so_idx) {
        if (target > e.target) {
          e.target = target;
          e.ev = std::move(leaf);
          e.covered_target = 0u;
        }
        return;
      }
    }
    if (entries_.size() < MaxProducers) {
      entries_.push_back(
          Entry{device_uid, sm_idx, so_idx, target, std::move(leaf), /*covered_target=*/0u});
    }
  }

  void merge_leaf(uint64_t device_uid, uint32_t sm_idx, uint32_t so_idx,
                  uint64_t target, LeafEventT leaf) {
    if (target == 0u) return;
    for (auto& e : entries_) {
      if (e.device_uid == device_uid && e.sm_idx == sm_idx && e.so_idx == so_idx) {
        if (target > e.target) {
          e.target = target;
          e.ev = std::move(leaf);
          e.covered_target = 0u;
        }
        return;
      }
    }
    if (entries_.size() >= MaxProducers) {
      throw std::logic_error(
          "PendingWaitFrontier: distinct producer count exceeded physical queue capacity");
    }
    entries_.push_back(
        Entry{device_uid, sm_idx, so_idx, target, std::move(leaf), /*covered_target=*/0u});
  }

  void cover_uncovered(uint64_t stream_target) noexcept {
    if (stream_target == 0u) return;
    for (auto& e : entries_) {
      if (e.covered_target == 0u) {
        e.covered_target = stream_target;
      }
    }
  }

  void prune_completed(uint64_t completed_target) noexcept {
    entries_.erase(
        std::remove_if(entries_.begin(), entries_.end(),
                       [completed_target](const Entry& e) {
                         return e.covered_target > 0u &&
                                completed_target >= e.covered_target;
                       }),
        entries_.end());
  }

  template <typename PredFn>
  void prune_if(PredFn&& pred) noexcept {
    entries_.erase(
        std::remove_if(entries_.begin(), entries_.end(), std::forward<PredFn>(pred)),
        entries_.end());
  }

  std::vector<LeafEventT> uncovered_events() const {
    std::vector<LeafEventT> out;
    for (const auto& e : entries_) {
      if (e.covered_target == 0u) {
        out.push_back(e.ev);
      }
    }
    return out;
  }

  template <typename ToLongSoFn>
  void collect_uncovered_long_sos(LongSoFrontier<MaxProducers>& out,
                                  ToLongSoFn&& to_lso) const {
    for (const auto& e : entries_) {
      if (e.covered_target == 0u) {
        out.merge(to_lso(e.ev));
      }
    }
  }

  const std::vector<Entry>& entries() const noexcept { return entries_; }
  bool empty() const noexcept { return entries_.empty(); }
  size_t size() const noexcept { return entries_.size(); }
  void clear() noexcept { entries_.clear(); }

 private:
  std::vector<Entry> entries_;
};

// Gaudi2 Sync Manager OBJS MMIO bases & register offsets (specs/gaudi2/asic_reg).
inline constexpr uint64_t kDcoreSmBases[4] = {
    0x1000007FFC100000ULL,  // DCORE0_SYNC_MNGR_OBJS
    0x1000007FFC300000ULL,  // DCORE1_SYNC_MNGR_OBJS
    0x1000007FFC500000ULL,  // DCORE2_SYNC_MNGR_OBJS
    0x1000007FFC700000ULL,  // DCORE3_SYNC_MNGR_OBJS
};
inline constexpr uint32_t kSw67146WaSob    = 8184u;
inline constexpr uint64_t kMonPayAddrLOff  = 0x08000ULL;
inline constexpr uint64_t kMonPayAddrHOff  = 0x0A000ULL;
inline constexpr uint64_t kMonPayDataOff   = 0x0C000ULL;
inline constexpr uint64_t kMonArmOff       = 0x0E000ULL;
inline constexpr uint64_t kMonConfigOff    = 0x10000ULL;

inline constexpr uint32_t to_lbu_addr(uint64_t mmio_addr) noexcept {
  return static_cast<uint32_t>(mmio_addr & 0xFFFFFFFFULL);
}

inline constexpr uint64_t sm_mon_addrl(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayAddrLOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_addrh(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayAddrHOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_data(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayDataOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_arm(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonArmOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_cfg(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonConfigOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}

// Pure constexpr Gaudi2 SM register encodings (unit-tested on host).
inline constexpr uint32_t encode_sob_set(uint16_t val, bool is_long = false) noexcept {
  return (static_cast<uint32_t>(val) & 0x7FFFu) | (is_long ? (1u << 24) : 0u);
}

inline constexpr uint32_t encode_sob_add(int16_t delta, bool is_long = false) noexcept {
  // Gaudi2 SOB_OBJ[15:0] is signed 16-bit two's complement when bit 31 (inc) is set.
  return (static_cast<uint32_t>(static_cast<uint16_t>(delta)) & 0xFFFFu) |
         (is_long ? (1u << 24) : 0u) | (1u << 31);
}

inline constexpr uint32_t encode_mon_config(uint32_t so_idx, uint32_t wr_num_m1,
                                            bool is_long) noexcept {
  const uint32_t long_high_group = (is_long && ((so_idx & 4u) != 0u)) ? (1u << 31) : 0u;
  return (is_long ? 1u : 0u) |
         ((wr_num_m1 & 3u) << 5) |
         (((so_idx >> 11) & 0xFu) << 16) |
         long_high_group;
}

inline constexpr uint32_t encode_mon_arm_ge(uint32_t so_idx, uint16_t sod) noexcept {
  // sid[7:0] | mask[15:8] (0 = active bit) | sop[16] (0 = >=) | sod[31:17]
  const uint32_t mask = (~(1u << (so_idx & 7u))) & 0xFFu;
  return ((so_idx >> 3) & 0xFFu) | (mask << 8) |
         ((static_cast<uint32_t>(sod) & 0x7FFFu) << 17);
}

inline constexpr uint32_t encode_mon_arm_long_hi(uint16_t hi15) noexcept {
  return (static_cast<uint32_t>(hi15) & 0x7FFFu) << 17;
}

inline constexpr uint32_t encode_fence_update_payload(uint32_t fence_id) noexcept {
  // opcode[1:0] = MON_EXP_FENCE_UPDATE (0) | fence_id[8:2] (6-bit Compute, 7-bit Scaleout)
  return (fence_id & 0x7Fu) << 2;
}

inline constexpr uint32_t encode_fence_wait_cmd(uint32_t fence_id, uint32_t target) noexcept {
  // opcode[4:0] = FENCE_WAIT (0) | fence_id[11:5] | target[17:12]
  return ((fence_id & 0x7Fu) << 5) | ((target & 0x3Fu) << 12);
}

class SyncPool {
 public:
  SyncPool() = default;

  // Deterministic pure-host mock pools for host unit tests (single-init guard).
  void init_mock(uint64_t device_uid = 0);

#ifndef GAUDIRT_HOST_ONLY
  // Query real Gaudi2 SCAL SOB/Monitor pools, skipping all SCAL CG Long SOs.
  // Fails fast on double-init, mismatched SM indices, or overlapping domain pools.
  void init_from_scal(void* scal_handle, uint64_t device_uid = 0);
#endif

  SobRef alloc_sob(SyncDomain domain, uint32_t count = 1);
  void free_sob(SobRef h, uint32_t count = 1);

  MonRef alloc_mon(SyncDomain domain, uint32_t count = 1);
  void free_mon(MonRef h);

  uint64_t wa_sob_addr() const noexcept { return wa_sob_addr_; }
  volatile uint32_t* sm_objs_ptr(uint32_t sm_idx) const noexcept {
    return (sm_idx < 4u) ? sm_objs_[sm_idx] : nullptr;
  }

  size_t sob_used(SyncDomain domain) const;
  size_t sob_capacity(SyncDomain domain) const;
  size_t mon_used(SyncDomain domain) const;
  size_t mon_capacity(SyncDomain domain) const;

 private:
  struct Bitmap {
    uint64_t sm_base = 0;
    uint32_t sm_idx = 0;
    uint32_t base_idx = 0;
    uint32_t capacity = 0;
    std::vector<uint8_t> used;
    size_t used_count = 0;

    void init(uint64_t base_mmio, uint32_t sm, uint32_t first_idx, uint32_t cap);
    uint32_t alloc(uint32_t count, uint32_t align, const char* kind_name);
    void free(uint32_t hw_idx, uint32_t count, const char* kind_name);
  };

  mutable std::mutex mu_;
  bool initialized_ = false;
  uint64_t device_uid_ = 0;
  std::array<Bitmap, 4> sob_pools_{};
  std::array<Bitmap, 4> mon_pools_{};
  std::array<volatile uint32_t*, 4> sm_objs_{nullptr, nullptr, nullptr, nullptr};
  uint64_t wa_sob_addr_ = kDcoreSmBases[0] + static_cast<uint64_t>(kSw67146WaSob) * 4ULL;
};

}  // namespace gaudirt::detail
