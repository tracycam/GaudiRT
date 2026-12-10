// SPDX-License-Identifier: Apache-2.0
// Private Gaudi2 Sync Manager (SOB / Monitor) bitmap allocator and hardware
// register encoders. Strictly internal to libgaudirt (never exposed in public headers).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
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

  constexpr bool valid() const noexcept { return sm_base != 0 && count > 0; }
};

struct LongSoRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint64_t target = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && target > 0; }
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

  // Deterministic pure-host mock pools for host unit tests.
  void init_mock();

#ifndef GAUDIRT_HOST_ONLY
  // Query real Gaudi2 SCAL SOB/Monitor pools, skipping all SCAL CG Long SOs.
  void init_from_scal(void* scal_handle);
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
  std::array<Bitmap, 4> sob_pools_{};
  std::array<Bitmap, 4> mon_pools_{};
  std::array<volatile uint32_t*, 4> sm_objs_{nullptr, nullptr, nullptr, nullptr};
  uint64_t wa_sob_addr_ = kDcoreSmBases[0] + static_cast<uint64_t>(kSw67146WaSob) * 4ULL;
};

}  // namespace gaudirt::detail
