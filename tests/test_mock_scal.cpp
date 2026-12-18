// SPDX-License-Identifier: Apache-2.0
// Minimal in-memory LD_PRELOAD mock of the 30 SCAL + 7 hlthunk symbols imported by
// libgaudirt.so. Enables deterministic fault-injection testing against the UNMODIFIED
// production libgaudirt.so and libgaudirt_c.so without touching /dev/accel/* or adding
// any test-only branch to production code.
#include "test_mock_scal.h"

#include <hlthunk.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "hw/scal.h"

namespace {

std::mutex g_mu;
grt_mock_scal_ctrl_t g_ctrl{};
volatile uint32_t g_sm_regs[4][8192]{};

struct MockPool {
  std::string name;
  uint32_t idx = 0;
  uint64_t next_dev_va = 0;
  uint32_t next_core_va = 0;
  bool has_host = false;
  uint64_t total_bytes = 4ull << 30;
  uint64_t used_bytes = 0;
};

struct MockBuf {
  MockPool* pool = nullptr;
  void* host_ptr = nullptr;
  uint64_t dev_addr = 0;
  uint32_t core_addr = 0;
  uint64_t size = 0;
};

struct MockCore;

struct MockStream {
  std::string name;
  uint32_t idx = 0;
  uint32_t last_pi = 0;
  bool has_submitted = false;
  scal_buffer_handle_t ccb = nullptr;
  MockCore* sched = nullptr;
  unsigned prio = 0;
};

struct MockCg {
  std::string name;
  uint32_t idx = 0;
  uint32_t long_so_index = 0;
  uint64_t expected_ctr = 0;
};

struct MockCluster {
  std::string name;
  unsigned num_engines = 1;
  unsigned num_completions = 1;
};

struct MockNamedPool {
  std::string name;
  unsigned sm_idx = 0;
  uint64_t sm_base = 0;
  unsigned base_idx = 0;
  unsigned size = 0;
};

struct MockCore {
  std::string name;
  unsigned idx = 0;
  uint64_t dccm_addr = 0;
};

struct MockScal {
  int fd = -1;
  MockPool pool_hbm{"global_hbm", 0, 0x100100000000ull, 0u, false, 96ull << 30, 0};
  MockPool pool_hbm_shared{"hbm_shared", 1, 0x100200000000ull, 0x20000000u, false, 256ull << 20, 0};
  MockPool pool_host_shared{"host_shared", 2, 0x100300000000ull, 0x10000000u, true, 256ull << 20, 0};
  MockCore sched_core{"compute_sched", 0, 0x7FFC000000ull};
  std::unordered_map<std::string, MockStream*> streams;
  std::unordered_map<std::string, MockCg*> cgs;
  std::unordered_map<std::string, MockCluster*> clusters;
  std::unordered_map<std::string, MockNamedPool*> so_pools;
  std::unordered_map<std::string, MockNamedPool*> mon_pools;
  uint32_t next_stream_idx = 0;
  uint32_t next_cg_idx = 0;
  bool destroyed = false;

  ~MockScal() {
    for (auto& kv : streams) delete kv.second;
    for (auto& kv : cgs) delete kv.second;
    for (auto& kv : clusters) delete kv.second;
    for (auto& kv : so_pools) delete kv.second;
    for (auto& kv : mon_pools) delete kv.second;
  }
};

constexpr uint64_t kSmBases[4] = {
    0x100007FE000000ull,
    0x10000FFE000000ull,
    0x100017FE000000ull,
    0x10001FFE000000ull,
};

struct MockTsRegion {
  uint64_t handle = 0;
  uint32_t elems = 0;
  uint64_t* mapped = nullptr;
  size_t mmap_bytes = 0;
};

struct MockFdState {
  bool open = false;
  bool is_memfd = false;
  uint64_t next_off = 4096ull;
  std::vector<MockTsRegion> ts_regions;
};

std::unordered_map<int, MockFdState> g_open_fds;
int g_next_fd = 1000;
std::condition_variable g_wait_cv;
uint64_t g_next_host_va_4k = 0xfff0000100000000ull;
uint64_t g_next_host_va_2m = 0xfff0800000000000ull;

void log_ev_locked(uint32_t code) noexcept {
  if (g_ctrl.event_count < 64u) {
    g_ctrl.event_log[g_ctrl.event_count++] = code;
  }
}

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
  if (a <= 1u) return v;
  return (v + a - 1u) & ~(a - 1u);
}

bool match_filter(const char* filter, const std::string& name) noexcept {
  if (!filter || filter[0] == '\0') return true;
  return name.find(filter) != std::string::npos;
}

bool consume_countdown(int32_t& counter) noexcept {
  if (counter < 0) return false;
  if (counter == 0) {
    counter = -1;
    return true;
  }
  --counter;
  return false;
}

void init_ctrl_defaults() noexcept {
  std::memset(&g_ctrl, 0, sizeof(g_ctrl));
  g_ctrl.active = 1u;
  g_ctrl.fail_set_ctr_after = -1;
  g_ctrl.fail_set_ctr_rc = SCAL_FAILURE;
  g_ctrl.fail_submit_after = -1;
  g_ctrl.fail_submit_rc = SCAL_FAILURE;
  g_ctrl.fail_wait_after = -1;
  g_ctrl.fail_wait_rc = SCAL_TIMED_OUT;
  g_ctrl.fail_unmap_rc = 0;
  g_ctrl.fail_unmap_once = 1;
  g_ctrl.fail_close_rc = 0;
  g_ctrl.fail_alloc_buf_after = -1;
  g_ctrl.fail_ts_alloc_after = -1;
  g_ctrl.fail_ts_alloc_rc = -1;
  g_ctrl.fail_ts_reg_after = -1;
}

struct CtrlInit {
  CtrlInit() { init_ctrl_defaults(); }
} g_ctrl_init;

}  // namespace

extern "C" {

grt_mock_scal_ctrl_t* grt_mock_scal_control(void) {
  return &g_ctrl;
}

void grt_mock_scal_reset(void) {
  std::lock_guard<std::mutex> lk(g_mu);
  init_ctrl_defaults();
}

// =============================================================================
// 7 hlthunk_* symbols
// =============================================================================

int hlthunk_open_by_module_id(uint32_t /*module_id*/) {
  std::lock_guard<std::mutex> lk(g_mu);
  int fd = -1;
  bool is_memfd = false;
#ifdef MFD_CLOEXEC
  fd = ::memfd_create("grt_mock_fd", MFD_CLOEXEC);
  if (fd >= 0) is_memfd = true;
#endif
  if (fd < 0) {
    fd = g_next_fd++;
  }
  MockFdState& st = g_open_fds[fd];
  for (auto& r : st.ts_regions) {
    if (r.mapped && r.mmap_bytes > 0u) ::munmap(r.mapped, r.mmap_bytes);
  }
  st.ts_regions.clear();
  st.open = true;
  st.is_memfd = is_memfd;
  st.next_off = 4096ull;
  ++g_ctrl.open_calls;
  log_ev_locked(1u);
  return fd;
}

int hlthunk_close(int fd) {
  std::lock_guard<std::mutex> lk(g_mu);
  ++g_ctrl.close_calls;
  g_ctrl.destroy_calls_at_close = g_ctrl.destroy_calls;
  g_ctrl.last_close_fd = static_cast<uint32_t>(fd);
  auto it = g_open_fds.find(fd);
  if (it == g_open_fds.end() || !it->second.open) {
    g_ctrl.double_close_detected = 1;
    return -1;
  }
  for (auto& r : it->second.ts_regions) {
    if (r.mapped && r.mmap_bytes > 0u) ::munmap(r.mapped, r.mmap_bytes);
  }
  it->second.ts_regions.clear();
  const bool was_memfd = it->second.is_memfd;
  it->second.open = false;
  it->second.is_memfd = false;
  if (g_ctrl.fail_close_rc != 0) {
    if (was_memfd) ::close(fd);
    log_ev_locked(4u);
    return g_ctrl.fail_close_rc;
  }
  if (was_memfd) ::close(fd);
  ++g_ctrl.close_ok_calls;
  log_ev_locked(3u);
  return 0;
}

int hlthunk_get_hw_ip_info(int /*fd*/, struct hlthunk_hw_ip_info* hw_ip) {
  if (!hw_ip) return -1;
  std::memset(hw_ip, 0, sizeof(*hw_ip));
  hw_ip->sram_base_address = 0x1000000000ull;
  hw_ip->dram_base_address = 0x100100000000ull;
  hw_ip->sram_size = 48u * 1024u * 1024u;
  hw_ip->dram_size = 96ull << 30;
  hw_ip->tpc_enabled_mask_ext = 0xFFFFFFull;
  return 0;
}

int hlthunk_get_pci_bus_id_from_fd(int /*fd*/, char* pci_bus_id, int len) {
  if (!pci_bus_id || len <= 0) return -1;
  std::snprintf(pci_bus_id, static_cast<size_t>(len), "0000:00:00.0");
  return 0;
}

uint64_t hlthunk_host_memory_map(int /*fd*/, void* /*host_virt_addr*/,
                                 uint64_t /*hint_addr*/, uint64_t host_size) {
  std::lock_guard<std::mutex> lk(g_mu);
  ++g_ctrl.map_calls;
  const uint64_t span = align_up(host_size ? host_size : 4096u, 4096u);
  if (host_size >= (2ull << 20)) {
    const uint64_t va = g_next_host_va_2m;
    g_next_host_va_2m += align_up(span, 2ull << 20);
    return va;
  }
  const uint64_t va = g_next_host_va_4k;
  g_next_host_va_4k += span;
  return va;
}

int hlthunk_memory_unmap(int /*fd*/, uint64_t /*device_virt_addr*/) {
  std::lock_guard<std::mutex> lk(g_mu);
  ++g_ctrl.unmap_calls;
  log_ev_locked(6u);
  if (g_ctrl.fail_unmap_rc != 0) {
    const int rc = g_ctrl.fail_unmap_rc;
    if (g_ctrl.fail_unmap_once) g_ctrl.fail_unmap_rc = 0;
    return rc;
  }
  return 0;
}

int hlthunk_allocate_timestamp_elements(int fd, uint32_t size, uint64_t* handle) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (handle) *handle = 0ull;
  ++g_ctrl.ts_alloc_calls;
  if (consume_countdown(g_ctrl.fail_ts_alloc_after)) {
    return g_ctrl.fail_ts_alloc_rc != 0 ? g_ctrl.fail_ts_alloc_rc : -1;
  }
  if (!handle || size == 0u) return -1;
  auto it = g_open_fds.find(fd);
  if (it == g_open_fds.end() || !it->second.open || !it->second.is_memfd) return -1;
  if (g_ctrl.fail_ts_mmap_once != 0) {
    g_ctrl.fail_ts_mmap_once = 0;
    // Non-page-aligned offset guarantees ::mmap returns MAP_FAILED (EINVAL).
    *handle = 1234ull;
    return 0;
  }
  const long pg = ::sysconf(_SC_PAGESIZE);
  const size_t page_size = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
  const size_t raw_bytes = static_cast<size_t>(size) * sizeof(uint64_t);
  const size_t map_bytes = static_cast<size_t>(align_up(raw_bytes, page_size));
  const uint64_t off = it->second.next_off;
  if (::ftruncate(fd, static_cast<off_t>(off + map_bytes)) != 0) return -1;
  void* m = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                   static_cast<off_t>(off));
  if (m == MAP_FAILED || !m) return -1;
  std::memset(m, 0, map_bytes);
  it->second.next_off = off + map_bytes;
  it->second.ts_regions.push_back(MockTsRegion{off, size, static_cast<uint64_t*>(m), map_bytes});
  *handle = off;
  return 0;
}

// =============================================================================
// 30 scal_* symbols
// =============================================================================

int scal_init(int fd, const char* /*cfg*/, scal_handle_t* scal,
              scal_arc_fw_config_handle_t /*fwCfg*/) {
  if (!scal) return SCAL_INVALID_PARAM;
  auto* ms = new MockScal();
  ms->fd = fd;
  *scal = reinterpret_cast<scal_handle_t>(ms);
  return SCAL_SUCCESS;
}

void scal_destroy(const scal_handle_t scal) {
  std::lock_guard<std::mutex> lk(g_mu);
  ++g_ctrl.destroy_calls;
  log_ev_locked(2u);
  auto* ms = reinterpret_cast<MockScal*>(scal);
  delete ms;
}

uint32_t scal_get_sram_size(const scal_handle_t /*scal*/) {
  return 48u * 1024u * 1024u;
}

int scal_get_pool_handle_by_name(const scal_handle_t scal, const char* pool_name,
                                 scal_pool_handle_t* pool) {
  if (!scal || !pool_name || !pool) return SCAL_INVALID_PARAM;
  auto* ms = reinterpret_cast<MockScal*>(scal);
  if (std::strcmp(pool_name, "global_hbm") == 0) {
    *pool = reinterpret_cast<scal_pool_handle_t>(&ms->pool_hbm);
    return SCAL_SUCCESS;
  }
  if (std::strcmp(pool_name, "hbm_shared") == 0) {
    *pool = reinterpret_cast<scal_pool_handle_t>(&ms->pool_hbm_shared);
    return SCAL_SUCCESS;
  }
  if (std::strcmp(pool_name, "host_shared") == 0) {
    *pool = reinterpret_cast<scal_pool_handle_t>(&ms->pool_host_shared);
    return SCAL_SUCCESS;
  }
  return SCAL_NOT_FOUND;
}

int scal_pool_get_info(const scal_pool_handle_t pool, scal_memory_pool_info* info) {
  if (!pool || !info) return SCAL_INVALID_PARAM;
  auto* mp = reinterpret_cast<MockPool*>(pool);
  std::memset(info, 0, sizeof(*info));
  info->name = mp->name.c_str();
  info->idx = mp->idx;
  info->totalSize = mp->total_bytes;
  info->freeSize = (mp->total_bytes > mp->used_bytes) ? (mp->total_bytes - mp->used_bytes) : 0ull;
  return SCAL_SUCCESS;
}

int scal_allocate_aligned_buffer(const scal_pool_handle_t pool, const uint64_t size,
                                 const uint64_t alignment, scal_buffer_handle_t* buff) {
  if (!pool || !buff) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  if (consume_countdown(g_ctrl.fail_alloc_buf_after)) {
    return SCAL_OUT_OF_MEMORY;
  }
  auto* mp = reinterpret_cast<MockPool*>(pool);
  const uint64_t a = std::max<uint64_t>(alignment ? alignment : 256u, 256u);
  const uint64_t sz = align_up(size ? size : 256u, a);
  auto* mb = new MockBuf();
  mb->pool = mp;
  mb->size = sz;
  mp->next_dev_va = align_up(mp->next_dev_va, a);
  mb->dev_addr = mp->next_dev_va;
  mp->next_dev_va += sz;
  if (mp->next_core_va != 0u) {
    mp->next_core_va = static_cast<uint32_t>(align_up(mp->next_core_va, a));
    mb->core_addr = mp->next_core_va;
    mp->next_core_va += static_cast<uint32_t>(sz);
  }
  if (mp->has_host) {
    const size_t ha = std::max<size_t>(static_cast<size_t>(a), alignof(std::max_align_t));
    mb->host_ptr = std::aligned_alloc(ha, static_cast<size_t>(align_up(sz, ha)));
    if (!mb->host_ptr) {
      delete mb;
      return SCAL_OUT_OF_MEMORY;
    }
    std::memset(mb->host_ptr, 0, static_cast<size_t>(sz));
  }
  mp->used_bytes += sz;
  ++g_ctrl.alloc_buf_calls;
  *buff = reinterpret_cast<scal_buffer_handle_t>(mb);
  return SCAL_SUCCESS;
}

int scal_free_buffer(const scal_buffer_handle_t buff) {
  if (!buff) return SCAL_SUCCESS;
  std::lock_guard<std::mutex> lk(g_mu);
  ++g_ctrl.free_buf_calls;
  log_ev_locked(5u);
  auto* mb = reinterpret_cast<MockBuf*>(buff);
  if (mb->host_ptr) std::free(mb->host_ptr);
  delete mb;
  return SCAL_SUCCESS;
}

int scal_buffer_get_info(const scal_buffer_handle_t buff, scal_buffer_info_t* info) {
  if (!buff || !info) return SCAL_INVALID_PARAM;
  auto* mb = reinterpret_cast<MockBuf*>(buff);
  std::memset(info, 0, sizeof(*info));
  info->pool = reinterpret_cast<scal_pool_handle_t>(mb->pool);
  info->core_address = mb->core_addr;
  info->host_address = mb->host_ptr;
  info->device_address = mb->dev_addr;
  return SCAL_SUCCESS;
}

int scal_get_cluster_handle_by_name(const scal_handle_t scal, const char* cluster_name,
                                    scal_cluster_handle_t* cluster) {
  if (!scal || !cluster_name || !cluster) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* ms = reinterpret_cast<MockScal*>(scal);
  auto it = ms->clusters.find(cluster_name);
  if (it == ms->clusters.end()) {
    auto* mc = new MockCluster();
    mc->name = cluster_name;
    if (std::strcmp(cluster_name, "compute_tpc") == 0) {
      mc->num_engines = 24;
      mc->num_completions = 24;
    } else if (std::strcmp(cluster_name, "mme") == 0) {
      mc->num_engines = 2;
      mc->num_completions = 2;
    } else if (std::strcmp(cluster_name, "compute_edma") == 0) {
      mc->num_engines = 5;
      mc->num_completions = 5;
    } else if (std::strcmp(cluster_name, "rotator") == 0) {
      mc->num_engines = 2;
      mc->num_completions = 2;
    }
    ms->clusters[cluster_name] = mc;
    it = ms->clusters.find(cluster_name);
  }
  *cluster = reinterpret_cast<scal_cluster_handle_t>(it->second);
  return SCAL_SUCCESS;
}

int scal_cluster_get_info(const scal_cluster_handle_t cluster, scal_cluster_info_t* info) {
  if (!cluster || !info) return SCAL_INVALID_PARAM;
  auto* mc = reinterpret_cast<MockCluster*>(cluster);
  std::memset(info, 0, sizeof(*info));
  info->name = mc->name.c_str();
  info->numEngines = mc->num_engines;
  info->numCompletions = mc->num_completions;
  return SCAL_SUCCESS;
}

int scal_get_stream_handle_by_name(const scal_handle_t scal, const char* stream_name,
                                   scal_stream_handle_t* stream) {
  if (!scal || !stream_name || !stream) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* ms = reinterpret_cast<MockScal*>(scal);
  auto it = ms->streams.find(stream_name);
  if (it == ms->streams.end()) {
    auto* st = new MockStream();
    st->name = stream_name;
    st->idx = ms->next_stream_idx++;
    st->sched = &ms->sched_core;
    ms->streams[stream_name] = st;
    it = ms->streams.find(stream_name);
  }
  *stream = reinterpret_cast<scal_stream_handle_t>(it->second);
  return SCAL_SUCCESS;
}

int scal_stream_set_commands_buffer(const scal_stream_handle_t stream,
                                    const scal_buffer_handle_t buffer) {
  if (!stream) return SCAL_INVALID_PARAM;
  reinterpret_cast<MockStream*>(stream)->ccb = buffer;
  return SCAL_SUCCESS;
}

int scal_stream_set_priority(const scal_stream_handle_t stream, const unsigned priority) {
  if (!stream) return SCAL_INVALID_PARAM;
  reinterpret_cast<MockStream*>(stream)->prio = priority;
  return SCAL_SUCCESS;
}

int scal_stream_get_info(const scal_stream_handle_t stream, scal_stream_info_t* info) {
  if (!stream || !info) return SCAL_INVALID_PARAM;
  auto* st = reinterpret_cast<MockStream*>(stream);
  std::memset(info, 0, sizeof(*info));
  info->name = st->name.c_str();
  info->scheduler_handle = reinterpret_cast<scal_core_handle_t>(st->sched);
  info->index = st->idx;
  info->control_core_buffer = st->ccb;
  info->submission_alignment = 256u;
  info->command_alignment = 256u;
  info->priority = st->prio;
  info->current_pi = st->last_pi;
  return SCAL_SUCCESS;
}

int scal_control_core_get_info(const scal_core_handle_t core, scal_control_core_info_t* info) {
  if (!core || !info) return SCAL_INVALID_PARAM;
  auto* mc = reinterpret_cast<MockCore*>(core);
  std::memset(info, 0, sizeof(*info));
  info->name = mc->name.c_str();
  info->idx = mc->idx;
  info->dccm_message_queue_address = mc->dccm_addr;
  return SCAL_SUCCESS;
}

int scal_control_core_get_infoV2(const scal_core_handle_t core, scal_control_core_infoV2_t* info) {
  if (!core || !info) return SCAL_INVALID_PARAM;
  auto* mc = reinterpret_cast<MockCore*>(core);
  std::memset(info, 0, sizeof(*info));
  info->name = mc->name.c_str();
  info->idx = mc->idx;
  info->dccm_message_queue_address = mc->dccm_addr;
  return SCAL_SUCCESS;
}

int scal_stream_submit(const scal_stream_handle_t stream, const unsigned pi,
                       const unsigned /*submission_alignment*/) {
  if (!stream) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* st = reinterpret_cast<MockStream*>(stream);
  if (st->has_submitted && static_cast<int32_t>(pi - st->last_pi) < 0) {
    g_ctrl.submit_pi_rewound = 1u;
  }
  st->last_pi = pi;
  st->has_submitted = true;
  ++g_ctrl.submit_calls;
  g_ctrl.last_submit_pi = pi;
  if (st->name.find("pdma_tx") != std::string::npos) ++g_ctrl.pdma_tx_submit_calls;
  if (st->name.find("pdma_rx") != std::string::npos) ++g_ctrl.pdma_rx_submit_calls;
  if (st->name.find("compute") != std::string::npos) ++g_ctrl.compute_submit_calls;
  if (match_filter(g_ctrl.submit_filter, st->name) &&
      consume_countdown(g_ctrl.fail_submit_after)) {
    return g_ctrl.fail_submit_rc;
  }
  return SCAL_SUCCESS;
}

int scal_get_completion_group_handle_by_name(const scal_handle_t scal, const char* cg_name,
                                             scal_comp_group_handle_t* comp_grp) {
  if (!scal || !cg_name || !comp_grp) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* ms = reinterpret_cast<MockScal*>(scal);
  auto it = ms->cgs.find(cg_name);
  if (it == ms->cgs.end()) {
    auto* cg = new MockCg();
    cg->name = cg_name;
    cg->idx = ms->next_cg_idx++;
    cg->long_so_index = cg->idx * 8u;
    ms->cgs[cg_name] = cg;
    it = ms->cgs.find(cg_name);
  }
  *comp_grp = reinterpret_cast<scal_comp_group_handle_t>(it->second);
  return SCAL_SUCCESS;
}

int scal_completion_group_get_infoV3(const scal_comp_group_handle_t comp_grp,
                                     scal_completion_group_infoV3_t* info) {
  if (!comp_grp || !info) return SCAL_INVALID_PARAM;
  auto* cg = reinterpret_cast<MockCg*>(comp_grp);
  std::memset(info, 0, sizeof(*info));
  info->index_in_scheduler = cg->idx;
  info->sm = 0u;
  info->sm_base_addr = kSmBases[0];
  info->sos_base = cg->idx * 16u;
  info->sos_num = 16u;
  info->long_so_sm = 3u;
  info->long_so_sm_base_addr = kSmBases[3];
  info->long_so_index = cg->long_so_index;
  info->current_value = 0u;
  info->force_order = true;
  info->force_order_inc_value = 1u;
  return SCAL_SUCCESS;
}

int scal_completion_group_set_expected_ctr(scal_comp_group_handle_t comp_grp, uint64_t val) {
  if (!comp_grp) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* cg = reinterpret_cast<MockCg*>(comp_grp);
  ++g_ctrl.set_ctr_calls;
  if (match_filter(g_ctrl.set_ctr_filter, cg->name) &&
      consume_countdown(g_ctrl.fail_set_ctr_after)) {
    return g_ctrl.fail_set_ctr_rc;
  }
  cg->expected_ctr = val;
  return SCAL_SUCCESS;
}

int scal_completion_group_get_expected_ctr(const scal_comp_group_handle_t comp_grp,
                                           uint64_t* val) {
  if (!comp_grp || !val) return SCAL_INVALID_PARAM;
  *val = reinterpret_cast<MockCg*>(comp_grp)->expected_ctr;
  return SCAL_SUCCESS;
}

int scal_completion_group_wait(const scal_comp_group_handle_t comp_grp, const uint64_t target,
                               const uint64_t timeout) {
  if (!comp_grp) return SCAL_INVALID_PARAM;
  std::unique_lock<std::mutex> lk(g_mu);
  auto* cg = reinterpret_cast<MockCg*>(comp_grp);
  ++g_ctrl.wait_calls;
  if (timeout > 0u) ++g_ctrl.wait_blocking_calls;
  if (timeout > 0u && g_ctrl.block_wait_gate != 0 &&
      match_filter(g_ctrl.wait_filter, cg->name)) {
    ++g_ctrl.block_wait_entered;
    g_wait_cv.notify_all();
    while (g_ctrl.block_wait_gate != 0) {
      g_wait_cv.wait_for(lk, std::chrono::milliseconds(1));
    }
  }
  if (match_filter(g_ctrl.wait_filter, cg->name) &&
      consume_countdown(g_ctrl.fail_wait_after)) {
    return g_ctrl.fail_wait_rc;
  }
  if (g_ctrl.hold_completions && timeout == 0u && target > g_ctrl.completed_override) {
    return SCAL_TIMED_OUT;
  }
  return SCAL_SUCCESS;
}

int scal_completion_group_register_timestamp(const scal_comp_group_handle_t /*comp_grp*/,
                                             const uint64_t /*target*/,
                                             uint64_t timestamps_handle,
                                             uint32_t timestamps_offset) {
  std::lock_guard<std::mutex> lk(g_mu);
  ++g_ctrl.ts_reg_calls;
  if (consume_countdown(g_ctrl.fail_ts_reg_after)) {
    return SCAL_FAILURE;
  }
  uint64_t val = 0ull;
  if (g_ctrl.ts_override_count > 0u && g_ctrl.ts_override_next < g_ctrl.ts_override_count &&
      g_ctrl.ts_override_next < 64u) {
    val = g_ctrl.ts_override_vals[g_ctrl.ts_override_next++];
  } else {
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    val = static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(ts.tv_nsec);
  }
  for (auto& kv : g_open_fds) {
    if (!kv.second.open) continue;
    for (auto& r : kv.second.ts_regions) {
      if (r.handle == timestamps_handle && timestamps_offset < r.elems && r.mapped) {
        std::atomic_ref<uint64_t>(r.mapped[timestamps_offset]).store(val, std::memory_order_release);
        return SCAL_SUCCESS;
      }
    }
  }
  return SCAL_FAILURE;
}

int scal_get_sm_info(const scal_handle_t /*scal*/, unsigned sm_idx, scal_sm_info_t* info) {
  if (!info || sm_idx >= 4u) return SCAL_INVALID_PARAM;
  std::memset(info, 0, sizeof(*info));
  info->idx = sm_idx;
  info->objs = g_sm_regs[sm_idx];
  info->glbl = g_sm_regs[sm_idx];
  return SCAL_SUCCESS;
}

int scal_get_so_pool_handle_by_name(const scal_handle_t scal, const char* pool_name,
                                    scal_so_pool_handle_t* so_pool) {
  if (!scal || !pool_name || !so_pool) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* ms = reinterpret_cast<MockScal*>(scal);
  auto it = ms->so_pools.find(pool_name);
  if (it == ms->so_pools.end()) {
    auto* np = new MockNamedPool();
    np->name = pool_name;
    if (std::strcmp(pool_name, "compute_gp_sos") == 0) {
      np->sm_idx = 0; np->base_idx = 392; np->size = 256;
    } else if (std::strcmp(pool_name, "network_gp_sos_3") == 0 ||
               std::strcmp(pool_name, "network_gp_sos_0") == 0) {
      np->sm_idx = 1; np->base_idx = 1280; np->size = 256;
    } else if (std::strcmp(pool_name, "compute_completion_queues_sfg_sos") == 0) {
      np->sm_idx = 2; np->base_idx = 78; np->size = 256;
    } else if (std::strcmp(pool_name, "long_sos") == 0) {
      np->sm_idx = 3; np->base_idx = 1024; np->size = 1024;
    } else if (std::strcmp(pool_name, "sos_pool_long_monitor_wa") == 0) {
      np->sm_idx = 0; np->base_idx = 8184; np->size = 1;
    } else {
      delete np;
      return SCAL_NOT_FOUND;
    }
    np->sm_base = kSmBases[np->sm_idx];
    ms->so_pools[pool_name] = np;
    it = ms->so_pools.find(pool_name);
  }
  *so_pool = reinterpret_cast<scal_so_pool_handle_t>(it->second);
  return SCAL_SUCCESS;
}

int scal_so_pool_get_info(const scal_so_pool_handle_t so_pool, scal_so_pool_info* info) {
  if (!so_pool || !info) return SCAL_INVALID_PARAM;
  auto* np = reinterpret_cast<MockNamedPool*>(so_pool);
  std::memset(info, 0, sizeof(*info));
  info->name = np->name.c_str();
  info->smIndex = np->sm_idx;
  info->smBaseAddr = np->sm_base;
  info->baseIdx = np->base_idx;
  info->size = np->size;
  return SCAL_SUCCESS;
}

int scal_get_so_monitor_handle_by_name(const scal_handle_t scal, const char* pool_name,
                                       scal_monitor_pool_handle_t* monitor_pool) {
  if (!scal || !pool_name || !monitor_pool) return SCAL_INVALID_PARAM;
  std::lock_guard<std::mutex> lk(g_mu);
  auto* ms = reinterpret_cast<MockScal*>(scal);
  auto it = ms->mon_pools.find(pool_name);
  if (it == ms->mon_pools.end()) {
    auto* np = new MockNamedPool();
    np->name = pool_name;
    if (std::strcmp(pool_name, "compute_gp_monitors") == 0) {
      np->sm_idx = 0; np->base_idx = 1000; np->size = 256;
    } else if (std::strcmp(pool_name, "network_gp_monitors_0") == 0) {
      np->sm_idx = 1; np->base_idx = 512; np->size = 128;
    } else if (std::strcmp(pool_name, "compute_completion_queue_sfg_monitors") == 0) {
      np->sm_idx = 2; np->base_idx = 200; np->size = 128;
    } else if (std::strcmp(pool_name, "network_long_monitors_0") == 0) {
      np->sm_idx = 3; np->base_idx = 1024; np->size = 128;
    } else {
      delete np;
      return SCAL_NOT_FOUND;
    }
    np->sm_base = kSmBases[np->sm_idx];
    ms->mon_pools[pool_name] = np;
    it = ms->mon_pools.find(pool_name);
  }
  *monitor_pool = reinterpret_cast<scal_monitor_pool_handle_t>(it->second);
  return SCAL_SUCCESS;
}

int scal_monitor_pool_get_info(const scal_monitor_pool_handle_t mon_pool,
                               scal_monitor_pool_info* info) {
  if (!mon_pool || !info) return SCAL_INVALID_PARAM;
  auto* np = reinterpret_cast<MockNamedPool*>(mon_pool);
  std::memset(info, 0, sizeof(*info));
  info->name = np->name.c_str();
  info->smIndex = np->sm_idx;
  info->smBaseAddr = np->sm_base;
  info->baseIdx = np->base_idx;
  info->size = np->size;
  return SCAL_SUCCESS;
}

void scal_write_mapped_reg(volatile uint32_t* pointer, uint32_t value) {
  if (pointer) *pointer = value;
}

uint32_t scal_read_mapped_reg(volatile uint32_t* pointer) {
  return pointer ? *pointer : 0u;
}

}  // extern "C"
