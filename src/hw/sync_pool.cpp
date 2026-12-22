// SPDX-License-Identifier: Apache-2.0
#include "hw/sync_pool.hpp"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>

#ifndef GAUDIRT_HOST_ONLY
#include "hw/scal.h"
#endif

namespace gaudirt::detail {

namespace {

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
  if (a <= 1u) return v;
  return ((v + a - 1u) / a) * a;
}

size_t domain_idx(SyncDomain d) {
  const auto idx = static_cast<size_t>(d);
  if (idx >= 4u) throw std::invalid_argument("SyncPool: invalid SyncDomain");
  return idx;
}

#ifndef GAUDIRT_HOST_ONLY

bool query_so_pool(scal_handle_t scal, const char* name, scal_so_pool_info& out) {
  scal_so_pool_handle_t h = nullptr;
  if (scal_get_so_pool_handle_by_name(scal, name, &h) != SCAL_SUCCESS || !h) {
    return false;
  }
  struct {
    scal_so_pool_info info;
    char pad[256];
  } buf{};
  if (scal_so_pool_get_info(h, &buf.info) != SCAL_SUCCESS) {
    return false;
  }
  out = buf.info;
  return true;
}

bool query_mon_pool(scal_handle_t scal, const char* name, scal_monitor_pool_info& out) {
  scal_monitor_pool_handle_t h = nullptr;
  if (scal_get_so_monitor_handle_by_name(scal, name, &h) != SCAL_SUCCESS || !h) {
    return false;
  }
  struct {
    scal_monitor_pool_info info;
    char pad[256];
  } buf{};
  if (scal_monitor_pool_get_info(h, &buf.info) != SCAL_SUCCESS) {
    return false;
  }
  out = buf.info;
  return true;
}

uint32_t compute_reserved_long_so_prefix(scal_handle_t scal,
                                         const scal_so_pool_info& lso_info) {
  static constexpr const char* kKnownCgs[] = {
      "compute_completion_queue0",
      "compute_completion_queue1",
      "compute_completion_queue2",
      "pdma_rx_completion_queue0",
      "pdma_rx_completion_queue1",
      "pdma_rx_completion_queue2",
      "pdma_tx_completion_queue0",
      "pdma_tx_completion_queue1",
      "pdma_tx_completion_queue2",
      "pdma_tx_commands_completion_queue0",
      "pdma_tx_commands_completion_queue1",
      "pdma_tx_commands_completion_queue2",
      "pdma_device2device_completion_queue0",
      "pdma_device2device_completion_queue1",
      "pdma_device2device_completion_queue2",
      "network_scaleup_init_completion_queue0",
  };
  uint32_t reserved_end = lso_info.baseIdx;
  for (const char* cg_name : kKnownCgs) {
    scal_comp_group_handle_t cg = nullptr;
    if (scal_get_completion_group_handle_by_name(scal, cg_name, &cg) != SCAL_SUCCESS || !cg) {
      continue;
    }
    struct {
      scal_completion_group_infoV3_t info;
      char pad[256];
    } cgi{};
    if (scal_completion_group_get_infoV3(cg, &cgi.info) != SCAL_SUCCESS) {
      continue;
    }
    if (cgi.info.long_so_sm == lso_info.smIndex &&
        cgi.info.long_so_index >= lso_info.baseIdx &&
        cgi.info.long_so_index < lso_info.baseIdx + lso_info.size) {
      reserved_end = std::max(reserved_end, cgi.info.long_so_index + 8u);
    }
  }
  uint32_t prefix = reserved_end - lso_info.baseIdx;
  if (prefix < 128u && lso_info.size > 192u) {
    prefix = 128u;
  }
  prefix = align_up_u32(prefix, 8u);
  return std::min(prefix, lso_info.size);
}

#endif  // !GAUDIRT_HOST_ONLY

}  // namespace

void SyncPool::Bitmap::init(uint64_t base_mmio, uint32_t sm,
                            uint32_t first_idx, uint32_t cap) {
  sm_base = base_mmio;
  sm_idx = sm;
  base_idx = first_idx;
  capacity = cap;
  used.assign(cap, 0u);
  used_count = 0;
}

uint32_t SyncPool::Bitmap::alloc(uint32_t count, uint32_t align,
                                 const char* kind_name) {
  if (count == 0u) {
    throw std::invalid_argument(std::string("SyncPool: zero-count ") + kind_name + " alloc");
  }
  if (align == 0u) align = 1u;
  if (sm_base == 0 || count > capacity) {
    throw std::runtime_error(std::string("SyncPool: insufficient ") + kind_name + " capacity");
  }
  for (uint32_t pos = 0; pos <= capacity - count; ++pos) {
    const uint32_t hw_idx = base_idx + pos;
    if ((hw_idx % align) != 0u) continue;
    bool ok = true;
    for (uint32_t j = 0; j < count; ++j) {
      if (used[pos + j] != 0u) {
        ok = false;
        pos += j;
        break;
      }
    }
    if (!ok) continue;
    for (uint32_t j = 0; j < count; ++j) {
      used[pos + j] = 1u;
    }
    used_count += count;
    return hw_idx;
  }
  throw std::runtime_error(std::string("SyncPool: exhausted ") + kind_name + " pool");
}

void SyncPool::Bitmap::free(uint32_t hw_idx, uint32_t count,
                            const char* kind_name) {
  if (count == 0u) return;
  if (hw_idx < base_idx || hw_idx - base_idx >= capacity ||
      count > capacity - (hw_idx - base_idx)) {
    throw std::invalid_argument(std::string("SyncPool: out-of-range ") + kind_name + " free");
  }
  const uint32_t pos = hw_idx - base_idx;
  // Two-phase check: reject double-free / unallocated slots without partial mutation.
  for (uint32_t j = 0; j < count; ++j) {
    if (used[pos + j] == 0u) {
      throw std::logic_error(std::string("SyncPool: double-free or unallocated ") + kind_name);
    }
  }
  for (uint32_t j = 0; j < count; ++j) {
    used[pos + j] = 0u;
    --used_count;
  }
}

void SyncPool::init_mock(uint64_t device_uid) {
  std::lock_guard<std::mutex> lk(mu_);
  if (initialized_) {
    throw std::logic_error("SyncPool: already initialized");
  }
  device_uid_ = device_uid;
  wa_sob_addr_ = kDcoreSmBases[0] + static_cast<uint64_t>(kSw67146WaSob) * 4ULL;
  sm_objs_ = {nullptr, nullptr, nullptr, nullptr};

  sob_pools_[0].init(kDcoreSmBases[0], 0u, 392u, 256u);
  mon_pools_[0].init(kDcoreSmBases[0], 0u, 1124u, 64u);

  sob_pools_[1].init(kDcoreSmBases[1], 1u, 1280u, 256u);
  mon_pools_[1].init(kDcoreSmBases[1], 1u, 512u, 64u);

  sob_pools_[2].init(kDcoreSmBases[2], 2u, 78u, 256u);
  mon_pools_[2].init(kDcoreSmBases[2], 2u, 202u, 64u);

  sob_pools_[3].init(kDcoreSmBases[3], 3u, 1600u, 256u);
  mon_pools_[3].init(kDcoreSmBases[3], 3u, 1048u, 64u);
  initialized_ = true;
}

#ifndef GAUDIRT_HOST_ONLY

void SyncPool::init_from_scal(void* scal_handle, uint64_t device_uid) {
  std::lock_guard<std::mutex> lk(mu_);
  if (initialized_) {
    throw std::logic_error("SyncPool: already initialized");
  }
  auto scal = static_cast<scal_handle_t>(scal_handle);
  if (!scal) {
    throw std::invalid_argument("SyncPool::init_from_scal: null SCAL handle");
  }
  device_uid_ = device_uid;

  for (unsigned sm = 0; sm < 4u; ++sm) {
    scal_sm_info_t smi{};
    if (scal_get_sm_info(scal, sm, &smi) == SCAL_SUCCESS) {
      sm_objs_[sm] = smi.objs;
    } else {
      sm_objs_[sm] = nullptr;
    }
  }

  auto init_so = [&](SyncDomain dom, std::initializer_list<const char*> names,
                     uint32_t reserve_prefix, uint32_t base_align) {
    scal_so_pool_info info{};
    bool found = false;
    for (const char* n : names) {
      if (query_so_pool(scal, n, info)) {
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::runtime_error("SyncPool: failed to locate SCAL SO pool");
    }
    const uint32_t skip = std::min(reserve_prefix, info.size);
    const uint32_t start = align_up_u32(info.baseIdx + skip, base_align);
    const uint32_t end = info.baseIdx + info.size;
    const uint32_t cap = (end > start) ? (end - start) : 0u;
    const uint64_t sm_base = (info.smBaseAddr != 0)
                                 ? info.smBaseAddr
                                 : (info.smIndex < 4u ? kDcoreSmBases[info.smIndex] : 0ULL);
    sob_pools_[domain_idx(dom)].init(sm_base, info.smIndex, start, cap);
  };

  auto init_mon = [&](SyncDomain dom, std::initializer_list<const char*> names,
                      uint32_t reserve_prefix, uint32_t base_align) {
    scal_monitor_pool_info info{};
    bool found = false;
    for (const char* n : names) {
      if (query_mon_pool(scal, n, info)) {
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::runtime_error("SyncPool: failed to locate SCAL monitor pool");
    }
    const uint32_t skip = std::min(reserve_prefix, info.size);
    const uint32_t start = align_up_u32(info.baseIdx + skip, base_align);
    const uint32_t end = info.baseIdx + info.size;
    const uint32_t cap = (end > start) ? (end - start) : 0u;
    uint64_t sm_base = info.smBaseAddr;
    if (sm_base == 0) {
      const auto& sp = sob_pools_[domain_idx(dom)];
      if (sp.sm_base != 0 && sp.sm_idx == info.smIndex) {
        sm_base = sp.sm_base;
      } else if (info.smIndex < 4u) {
        sm_base = kDcoreSmBases[info.smIndex];
      }
    }
    mon_pools_[domain_idx(dom)].init(sm_base, info.smIndex, start, cap);
  };

  // Domain 0: ComputeDcore0
  init_so(SyncDomain::ComputeDcore0, {"compute_gp_sos"}, 0u, 1u);
  {
    scal_monitor_pool_info d0_mon{};
    if (query_mon_pool(scal, "dcore_0_reserved_monitors", d0_mon) &&
        d0_mon.smIndex == sob_pools_[0].sm_idx && d0_mon.size > 144u) {
      const uint32_t start = align_up_u32(d0_mon.baseIdx + 128u, 4u);
      const uint32_t end = d0_mon.baseIdx + d0_mon.size;
      const uint32_t cap = (end > start) ? (end - start) : 0u;
      const uint64_t sm_base = (d0_mon.smBaseAddr != 0) ? d0_mon.smBaseAddr : sob_pools_[0].sm_base;
      mon_pools_[0].init(sm_base, d0_mon.smIndex, start, cap);
    } else {
      init_mon(SyncDomain::ComputeDcore0, {"compute_gp_monitors"}, 32u, 4u);
    }
  }

  // Domain 1: NetworkDcore1
  init_so(SyncDomain::NetworkDcore1, {"network_gp_sos_3", "network_gp_sos_0"}, 0u, 1u);
  init_mon(SyncDomain::NetworkDcore1,
           {"network_gp_monitors_0", "network_gp_monitors_1", "network_gp_monitors_2"},
           0u, 1u);

  // Domain 2: ComputeDcore2
  init_so(SyncDomain::ComputeDcore2, {"compute_completion_queues_sfg_sos"}, 16u, 1u);
  init_mon(SyncDomain::ComputeDcore2, {"compute_completion_queue_sfg_monitors"}, 16u, 1u);

  // Domain 3: LongDcore3 (skip SCAL completion-group Long SOs!)
  {
    scal_so_pool_info lso_info{};
    if (!query_so_pool(scal, "long_sos", lso_info)) {
      throw std::runtime_error("SyncPool: failed to locate SCAL SO pool 'long_sos'");
    }
    const uint32_t prefix = compute_reserved_long_so_prefix(scal, lso_info);
    const uint32_t start = align_up_u32(lso_info.baseIdx + prefix, 8u);
    const uint32_t end = lso_info.baseIdx + lso_info.size;
    const uint32_t cap = (end > start) ? (end - start) : 0u;
    const uint64_t sm_base = (lso_info.smBaseAddr != 0) ? lso_info.smBaseAddr : kDcoreSmBases[3];
    sob_pools_[3].init(sm_base, lso_info.smIndex, start, cap);
  }
  init_mon(SyncDomain::LongDcore3,
           {"network_long_monitors_0", "network_long_monitors_1",
            "network_long_monitors_2"},
           0u, 4u);

  // Verify every monitor pool resides on the same SM as its paired SOB pool, and
  // verify all SOB and monitor pools are pairwise disjoint within each SM.
  auto check_disjoint = [](const std::array<Bitmap, 4>& pools, const char* kind) {
    for (size_t i = 0u; i < 4u; ++i) {
      if (pools[i].capacity == 0u) continue;
      const uint64_t a0 = pools[i].base_idx;
      const uint64_t a1 = a0 + pools[i].capacity;
      for (size_t j = i + 1u; j < 4u; ++j) {
        if (pools[j].capacity == 0u || pools[i].sm_idx != pools[j].sm_idx) continue;
        const uint64_t b0 = pools[j].base_idx;
        const uint64_t b1 = b0 + pools[j].capacity;
        if (a0 < b1 && b0 < a1) {
          throw std::runtime_error(
              std::string("SyncPool: overlapping SCAL ") + kind + " pools between domains " +
              std::to_string(i) + " and " + std::to_string(j) +
              " on SM " + std::to_string(pools[i].sm_idx));
        }
      }
    }
  };
  for (size_t d = 0u; d < 4u; ++d) {
    if (mon_pools_[d].capacity > 0u && sob_pools_[d].capacity > 0u &&
        mon_pools_[d].sm_idx != sob_pools_[d].sm_idx) {
      throw std::runtime_error(
          "SyncPool: monitor/SOB SM index mismatch in domain " + std::to_string(d));
    }
  }
  check_disjoint(sob_pools_, "SOB");
  check_disjoint(mon_pools_, "monitor");

  // SW-67146 WA dummy write SOB (DCORE0 SOB 8184)
  scal_so_pool_info wa_info{};
  if (query_so_pool(scal, "sos_pool_long_monitor_wa", wa_info) && wa_info.smBaseAddr != 0) {
    wa_sob_addr_ = wa_info.smBaseAddr + static_cast<uint64_t>(wa_info.baseIdx) * 4ULL;
  } else {
    wa_sob_addr_ = kDcoreSmBases[0] + static_cast<uint64_t>(kSw67146WaSob) * 4ULL;
  }
  initialized_ = true;
}

#endif  // !GAUDIRT_HOST_ONLY

SobRef SyncPool::alloc_sob(SyncDomain domain, uint32_t count) {
  const size_t idx = domain_idx(domain);
  std::lock_guard<std::mutex> lk(mu_);
  auto& p = sob_pools_[idx];
  const uint32_t align = (domain == SyncDomain::LongDcore3) ? 8u : 1u;
  const uint32_t so = p.alloc(count, align, "sob");
  return SobRef{p.sm_base, p.sm_idx, so, static_cast<uint32_t>(idx), device_uid_};
}

void SyncPool::free_sob(SobRef h, uint32_t count) {
  if (!h.valid() || count == 0u) return;
  if (h.domain >= 4u) throw std::invalid_argument("SyncPool::free_sob: invalid domain");
  std::lock_guard<std::mutex> lk(mu_);
  auto& p = sob_pools_[h.domain];
  if (h.sm_idx != p.sm_idx || h.sm_base != p.sm_base || h.device_uid != device_uid_) {
    throw std::invalid_argument("SyncPool::free_sob: handle mismatch");
  }
  p.free(h.so_idx, count, "sob");
}

MonRef SyncPool::alloc_mon(SyncDomain domain, uint32_t count) {
  const size_t idx = domain_idx(domain);
  std::lock_guard<std::mutex> lk(mu_);
  auto& p = mon_pools_[idx];
  const uint32_t align = (count >= 4u && (count % 4u) == 0u) ? 4u : 1u;
  const uint32_t mon = p.alloc(count, align, "monitor");
  return MonRef{p.sm_base, p.sm_idx, mon, count, static_cast<uint32_t>(idx), device_uid_};
}

void SyncPool::free_mon(MonRef h) {
  if (!h.valid()) return;
  if (h.domain >= 4u) throw std::invalid_argument("SyncPool::free_mon: invalid domain");
  std::lock_guard<std::mutex> lk(mu_);
  auto& p = mon_pools_[h.domain];
  if (h.sm_idx != p.sm_idx || h.sm_base != p.sm_base || h.device_uid != device_uid_) {
    throw std::invalid_argument("SyncPool::free_mon: handle mismatch");
  }
  p.free(h.mon_idx, h.count, "monitor");
}

size_t SyncPool::sob_used(SyncDomain domain) const {
  std::lock_guard<std::mutex> lk(mu_);
  return sob_pools_[domain_idx(domain)].used_count;
}

size_t SyncPool::sob_capacity(SyncDomain domain) const {
  std::lock_guard<std::mutex> lk(mu_);
  return sob_pools_[domain_idx(domain)].capacity;
}

size_t SyncPool::mon_used(SyncDomain domain) const {
  std::lock_guard<std::mutex> lk(mu_);
  return mon_pools_[domain_idx(domain)].used_count;
}

size_t SyncPool::mon_capacity(SyncDomain domain) const {
  std::lock_guard<std::mutex> lk(mu_);
  return mon_pools_[domain_idx(domain)].capacity;
}

}  // namespace gaudirt::detail
