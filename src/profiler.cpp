// SPDX-License-Identifier: Apache-2.0
// Native hardware completion-group timestamp profiler for Gaudi2 (hlthunk + SCAL).
#include "gaudirt/profiler.hpp"

#include <hlthunk.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "internal.hpp"

namespace gaudirt {

namespace {

uint64_t monotonic_now_ns() noexcept {
  struct timespec ts{};
  if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
  }
  return 0ull;
}

size_t align_up_sz(size_t v, size_t a) noexcept {
  return (v + a - 1u) & ~(a - 1u);
}

const char* category_name(ProfCategory c) noexcept {
  switch (c) {
    case ProfCategory::Mme:   return "mme";
    case ProfCategory::Tpc:   return "tpc";
    case ProfCategory::Edma:  return "edma";
    case ProfCategory::Comm:  return "comm";
    case ProfCategory::Graph: return "graph";
    case ProfCategory::Host:  return "host";
    default:                  return "other";
  }
}

std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8u);
  for (unsigned char c : in) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

struct ScopeRec {
  std::string name;
  ProfCategory category = ProfCategory::Other;
  int32_t parent_idx = -1;
  uint64_t host_begin_ns = 0;
  uint64_t host_end_ns = 0;
  uint64_t target_before = 0;
  uint64_t flops = 0;
  uint64_t hbm_bytes = 0;
  uint64_t comm_bytes = 0;
  bool closed = false;
};

struct SubmitRec {
  uint64_t target = 0;
  uint64_t host_submit_ns = 0;
  uint32_t ts_idx = UINT32_MAX;
  bool ts_registered = false;
  int32_t leaf_scope_idx = -1;  // Index into scopes (-1 = unscoped)
  size_t mme_ops = 0;
  size_t tpc_ops = 0;
  size_t edma_ops = 0;
  bool is_comm = false;
  uint64_t comm_bytes = 0;
  int32_t graph_step_idx = -1;  // >= 0 iff emitted inside Stream::launch(GraphExec)
  uint32_t graph_replay_id = 0; // 1-based replay index inside this profiling window
};

}  // namespace

struct StreamProfiler::Impl {
  const Device& dev;
  Stream& stream;
  uint32_t max_hw_timestamps = 65536u;
  std::atomic<bool> enabled{false};

  int fd = -1;
  uint64_t ts_handle = 0;
  volatile uint64_t* ts_buf = nullptr;
  size_t ts_mmap_bytes = 0;
  uint32_t ts_capacity = 0;
  uint32_t ts_next = 0;
  uint64_t ts_overflow = 0;

  std::vector<ScopeRec> scopes;
  std::vector<int32_t> scope_stack;
  std::vector<SubmitRec> submits;
  size_t next_ts_reg_idx = 0;
  uint32_t active_graph_replay_id = 0;
  uint32_t total_graph_replays = 0;

  Impl(const Device& d, Stream& s, uint32_t max_ts)
      : dev(d), stream(s), max_hw_timestamps(std::max<uint32_t>(max_ts, 64u)) {
    fd = d.impl().fd;
  }

  ~Impl() {
    if (enabled.load(std::memory_order_relaxed)) {
      StreamInternalAccess::set_profiler(stream, nullptr);
      enabled.store(false, std::memory_order_relaxed);
    }
    if (ts_buf != nullptr && ts_mmap_bytes > 0u) {
      ::munmap(const_cast<uint64_t*>(ts_buf), ts_mmap_bytes);
      ts_buf = nullptr;
      ts_mmap_bytes = 0u;
    }
  }

  void ensure_ts_pool() {
    if (ts_buf != nullptr || fd < 0) return;
    uint64_t handle = 0ull;
    const int rc = hlthunk_allocate_timestamp_elements(fd, max_hw_timestamps, &handle);
    if (rc != 0 || handle == 0ull) return;
    const long pg = ::sysconf(_SC_PAGESIZE);
    const size_t page_size = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
    const size_t raw_bytes = static_cast<size_t>(max_hw_timestamps) * sizeof(uint64_t);
    const size_t mmap_bytes = align_up_sz(raw_bytes, page_size);
    void* mapped = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          fd, static_cast<off_t>(handle));
    if (mapped != MAP_FAILED && mapped != nullptr) {
      ts_handle = handle;
      ts_buf = static_cast<volatile uint64_t*>(mapped);
      ts_mmap_bytes = mmap_bytes;
      ts_capacity = max_hw_timestamps;
    }
  }

  void register_ts_for(SubmitRec& rec) {
    if (rec.ts_registered || rec.target == 0ull) return;
    if (ts_buf == nullptr) return;
    if (ts_next >= ts_capacity) {
      ++ts_overflow;
      return;
    }
    void* raw_cg = StreamInternalAccess::raw_cg_handle(stream);
    if (!raw_cg) return;
    const uint32_t idx = ts_next++;
    ts_buf[idx] = 0ull;
    const int rc = scal_completion_group_register_timestamp(
        static_cast<scal_comp_group_handle_t>(raw_cg), rec.target, ts_handle, idx);
    if (rc == SCAL_SUCCESS) {
      rec.ts_idx = idx;
      rec.ts_registered = true;
    }
  }
};

StreamProfiler::StreamProfiler(const Device& dev, Stream& compute_stream,
                               uint32_t max_hw_timestamps)
    : impl_(std::make_unique<Impl>(dev, compute_stream, max_hw_timestamps)) {}

StreamProfiler::~StreamProfiler() = default;

void StreamProfiler::set_enabled(bool enabled) {
  auto& p = *impl_;
  const bool was = p.enabled.load(std::memory_order_relaxed);
  if (enabled == was) return;
  if (enabled) {
    p.ensure_ts_pool();
    p.enabled.store(true, std::memory_order_release);
    StreamInternalAccess::set_profiler(p.stream, this);
  } else {
    StreamInternalAccess::set_profiler(p.stream, nullptr);
    p.enabled.store(false, std::memory_order_release);
  }
}

bool StreamProfiler::is_enabled() const noexcept {
  return impl_ && impl_->enabled.load(std::memory_order_relaxed);
}

void StreamProfiler::reset() {
  auto& p = *impl_;
  // Drain in-flight work before reusing hardware timestamp buffer slots from 0.
  if (!p.submits.empty()) {
    try {
      p.stream.sync();
    } catch (...) {
    }
  }
  p.scopes.clear();
  p.scope_stack.clear();
  p.submits.clear();
  p.next_ts_reg_idx = 0;
  p.ts_next = 0;
  p.ts_overflow = 0;
  p.active_graph_replay_id = 0;
  p.total_graph_replays = 0;
}

uint64_t StreamProfiler::scope_begin(const char* name,
                                     ProfCategory category,
                                     uint64_t flops,
                                     uint64_t hbm_bytes,
                                     uint64_t comm_bytes) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_relaxed)) return 0ull;
  ScopeRec rec{};
  rec.name = (name && name[0] != '\0') ? name : "unnamed";
  rec.category = category;
  rec.parent_idx = p.scope_stack.empty() ? -1 : p.scope_stack.back();
  rec.host_begin_ns = monotonic_now_ns();
  rec.host_end_ns = rec.host_begin_ns;
  rec.target_before = StreamInternalAccess::expected_target(p.stream);
  rec.flops = flops;
  rec.hbm_bytes = hbm_bytes;
  rec.comm_bytes = comm_bytes;
  const int32_t idx = static_cast<int32_t>(p.scopes.size());
  p.scopes.push_back(std::move(rec));
  p.scope_stack.push_back(idx);
  return static_cast<uint64_t>(idx) + 1ull;
}

void StreamProfiler::scope_end(uint64_t handle) {
  auto& p = *impl_;
  if (handle == 0ull || handle > p.scopes.size()) return;
  const int32_t idx = static_cast<int32_t>(handle - 1ull);
  auto& rec = p.scopes[static_cast<size_t>(idx)];

  // Large eager RDMA collectives wait on Comm's Long-SO on the Compute stream without
  // bumping Compute's completion-group target. Emit one zero-op barrier when profiling
  // is active so the collective gets its own exact hardware completion timestamp.
  if (p.enabled.load(std::memory_order_relaxed) &&
      rec.category == ProfCategory::Comm &&
      !p.stream.is_capturing() &&
      StreamInternalAccess::expected_target(p.stream) == rec.target_before) {
    const uint64_t t = StreamInternalAccess::emit_empty_barrier(p.stream, /*do_submit=*/true);
    on_hw_submit(t, 0u, 0u, 0u, /*is_comm=*/true, rec.comm_bytes,
                 /*graph_step_idx=*/-1, /*submitted_now=*/true);
  }

  rec.host_end_ns = monotonic_now_ns();
  rec.closed = true;

  if (!p.scope_stack.empty() && p.scope_stack.back() == idx) {
    p.scope_stack.pop_back();
  } else {
    auto it = std::find(p.scope_stack.rbegin(), p.scope_stack.rend(), idx);
    if (it != p.scope_stack.rend()) {
      p.scope_stack.erase(std::next(it).base());
    }
  }
}

void StreamProfiler::on_graph_replay_begin() {
  auto& p = *impl_;
  p.active_graph_replay_id = ++p.total_graph_replays;
}

void StreamProfiler::on_graph_replay_end() {
  impl_->active_graph_replay_id = 0;
}

void StreamProfiler::on_hw_submit(uint64_t target,
                                  size_t mme_ops,
                                  size_t tpc_ops,
                                  size_t edma_ops,
                                  bool is_comm,
                                  uint64_t comm_bytes,
                                  int32_t graph_step_idx,
                                  bool submitted_now) {
  auto& p = *impl_;
  if (!p.enabled.load(std::memory_order_relaxed)) return;
  SubmitRec rec{};
  rec.target = target;
  rec.host_submit_ns = monotonic_now_ns();
  rec.leaf_scope_idx = p.scope_stack.empty() ? -1 : p.scope_stack.back();
  rec.mme_ops = mme_ops;
  rec.tpc_ops = tpc_ops;
  rec.edma_ops = edma_ops;
  rec.is_comm = is_comm;
  rec.comm_bytes = comm_bytes;
  rec.graph_step_idx = graph_step_idx;
  rec.graph_replay_id = p.active_graph_replay_id;
  p.submits.push_back(rec);
  if (submitted_now) {
    flush_pending_timestamps(target);
  }
}

void StreamProfiler::flush_pending_timestamps(uint64_t submitted_target) {
  auto& p = *impl_;
  while (p.next_ts_reg_idx < p.submits.size()) {
    auto& rec = p.submits[p.next_ts_reg_idx];
    if (rec.target > submitted_target) break;
    p.register_ts_for(rec);
    ++p.next_ts_reg_idx;
  }
}

std::string StreamProfiler::export_json() {
  auto& p = *impl_;
  // Drain stream so every hardware completion timestamp is materialized in ts_buf.
  p.stream.sync();
  std::atomic_thread_fence(std::memory_order_acquire);

  const size_t n_sub = p.submits.size();
  std::vector<uint64_t> hw_end(n_sub, 0ull);
  std::vector<uint64_t> hw_dur(n_sub, 0ull);
  std::vector<uint64_t> bubble_before(n_sub, 0ull);
  uint64_t resolved_hw_ts = 0;

  uint64_t prev_end = 0;
  for (size_t i = 0; i < n_sub; ++i) {
    const auto& s = p.submits[i];
    uint64_t t_end = s.host_submit_ns;
    if (s.ts_registered && p.ts_buf != nullptr && s.ts_idx < p.ts_capacity) {
      const uint64_t v = p.ts_buf[s.ts_idx];
      if (v != 0ull && v != UINT64_MAX) {
        t_end = v;
        ++resolved_hw_ts;
      }
    }
    if (i > 0 && t_end < prev_end) {
      t_end = prev_end;
    }
    hw_end[i] = t_end;
    if (i == 0) {
      const uint64_t t_start = std::min(s.host_submit_ns, t_end);
      hw_dur[i] = t_end - t_start;
      bubble_before[i] = 0ull;
    } else {
      if (s.host_submit_ns > prev_end) {
        bubble_before[i] = s.host_submit_ns - prev_end;
        hw_dur[i] = (t_end > s.host_submit_ns) ? (t_end - s.host_submit_ns) : 0ull;
      } else {
        bubble_before[i] = 0ull;
        hw_dur[i] = (t_end > prev_end) ? (t_end - prev_end) : 0ull;
      }
    }
    prev_end = t_end;
  }

  uint64_t total_active_ns = 0;
  uint64_t total_bubble_ns = 0;
  uint64_t total_mme_ops = 0;
  uint64_t total_tpc_ops = 0;
  uint64_t total_edma_ops = 0;
  uint64_t total_comm_bytes = 0;

  struct AggScope {
    std::string name;
    ProfCategory cat = ProfCategory::Other;
    uint64_t calls = 0;
    uint64_t self_hw_ns = 0;
    uint64_t incl_hw_ns = 0;
    uint64_t host_ns = 0;
    uint64_t mme_ops = 0;
    uint64_t tpc_ops = 0;
    uint64_t edma_ops = 0;
    uint64_t dispatches = 0;
    uint64_t flops = 0;
    uint64_t hbm_bytes = 0;
    uint64_t comm_bytes = 0;
  };
  std::unordered_map<std::string, AggScope> agg_scopes;
  std::array<AggScope, 7> agg_cats{};
  for (size_t c = 0; c < agg_cats.size(); ++c) {
    agg_cats[c].name = category_name(static_cast<ProfCategory>(c));
    agg_cats[c].cat = static_cast<ProfCategory>(c);
  }

  // Account per-scope calls, host duration, flops, hbm_bytes, comm_bytes.
  for (const auto& sc : p.scopes) {
    auto& a = agg_scopes[sc.name];
    if (a.name.empty()) {
      a.name = sc.name;
      a.cat = sc.category;
    }
    a.calls += 1u;
    if (sc.host_end_ns > sc.host_begin_ns) {
      a.host_ns += (sc.host_end_ns - sc.host_begin_ns);
    }
    a.flops += sc.flops;
    a.hbm_bytes += sc.hbm_bytes;
    a.comm_bytes += sc.comm_bytes;
  }

  // Graph step aggregation across replays.
  struct AggGraphStep {
    int32_t step_idx = 0;
    bool is_comm = false;
    uint64_t count = 0;
    uint64_t hw_ns = 0;
    uint64_t mme_ops = 0;
    uint64_t tpc_ops = 0;
    uint64_t edma_ops = 0;
    uint64_t comm_bytes = 0;
  };
  std::unordered_map<int32_t, AggGraphStep> graph_steps;
  uint64_t graph_compute_ns = 0;
  uint64_t graph_comm_ns = 0;
  uint64_t graph_comm_bytes = 0;
  uint64_t graph_compute_segs = 0;
  uint64_t graph_comm_steps = 0;

  // Attribute EVERY single hardware submission's exact hw_dur[i] with zero double-counting:
  //   - self_hw_ns -> leaf_scope (or "unscoped")
  //   - incl_hw_ns -> leaf_scope AND all ancestor scopes
  //   - category   -> exact engine/comm category of the submission
  for (size_t i = 0; i < n_sub; ++i) {
    const auto& s = p.submits[i];
    const uint64_t dur = hw_dur[i];
    total_active_ns += dur;
    total_bubble_ns += bubble_before[i];
    total_mme_ops += s.mme_ops;
    total_tpc_ops += s.tpc_ops;
    total_edma_ops += s.edma_ops;
    total_comm_bytes += s.comm_bytes;

    ProfCategory sub_cat = ProfCategory::Other;
    if (s.is_comm) {
      sub_cat = ProfCategory::Comm;
    } else if (s.leaf_scope_idx >= 0 &&
               static_cast<size_t>(s.leaf_scope_idx) < p.scopes.size() &&
               p.scopes[static_cast<size_t>(s.leaf_scope_idx)].category != ProfCategory::Other) {
      sub_cat = p.scopes[static_cast<size_t>(s.leaf_scope_idx)].category;
    } else if (s.mme_ops > 0u) {
      sub_cat = ProfCategory::Mme;
    } else if (s.tpc_ops > 0u) {
      sub_cat = ProfCategory::Tpc;
    } else if (s.edma_ops > 0u) {
      sub_cat = ProfCategory::Edma;
    }
    auto& ca = agg_cats[static_cast<size_t>(sub_cat) < agg_cats.size()
                            ? static_cast<size_t>(sub_cat)
                            : 0u];
    ca.self_hw_ns += dur;
    ca.mme_ops += s.mme_ops;
    ca.tpc_ops += s.tpc_ops;
    ca.edma_ops += s.edma_ops;
    ca.dispatches += 1u;
    ca.comm_bytes += s.comm_bytes;

    if (s.leaf_scope_idx < 0 || static_cast<size_t>(s.leaf_scope_idx) >= p.scopes.size()) {
      auto& a = agg_scopes["unscoped"];
      if (a.name.empty()) {
        a.name = "unscoped";
        a.cat = sub_cat;
      }
      a.self_hw_ns += dur;
      a.incl_hw_ns += dur;
      a.mme_ops += s.mme_ops;
      a.tpc_ops += s.tpc_ops;
      a.edma_ops += s.edma_ops;
      a.dispatches += 1u;
      a.comm_bytes += s.comm_bytes;
    } else {
      const auto& leaf = p.scopes[static_cast<size_t>(s.leaf_scope_idx)];
      auto& la = agg_scopes[leaf.name];
      la.self_hw_ns += dur;
      la.mme_ops += s.mme_ops;
      la.tpc_ops += s.tpc_ops;
      la.edma_ops += s.edma_ops;
      la.dispatches += 1u;

      // Walk parent chain for inclusive time (avoiding double credit on recursive same-name scopes).
      std::vector<const std::string*> seen_names;
      int32_t cur = s.leaf_scope_idx;
      while (cur >= 0 && static_cast<size_t>(cur) < p.scopes.size()) {
        const auto& sc = p.scopes[static_cast<size_t>(cur)];
        bool dup = false;
        for (const auto* sn : seen_names) {
          if (*sn == sc.name) { dup = true; break; }
        }
        if (!dup) {
          agg_scopes[sc.name].incl_hw_ns += dur;
          seen_names.push_back(&sc.name);
        }
        cur = sc.parent_idx;
      }
    }

    if (s.graph_step_idx >= 0) {
      if (s.is_comm) {
        graph_comm_ns += dur;
        graph_comm_bytes += s.comm_bytes;
        ++graph_comm_steps;
      } else {
        graph_compute_ns += dur;
        ++graph_compute_segs;
      }
      auto& gs = graph_steps[s.graph_step_idx];
      gs.step_idx = s.graph_step_idx;
      gs.is_comm = s.is_comm;
      gs.count += 1u;
      gs.hw_ns += dur;
      gs.mme_ops += s.mme_ops;
      gs.tpc_ops += s.tpc_ops;
      gs.edma_ops += s.edma_ops;
      gs.comm_bytes += s.comm_bytes;
    }
  }

  // Sort scopes descending by self_hw_ns, then incl_hw_ns.
  std::vector<AggScope> sorted_scopes;
  sorted_scopes.reserve(agg_scopes.size());
  for (auto& kv : agg_scopes) {
    sorted_scopes.push_back(std::move(kv.second));
  }
  std::sort(sorted_scopes.begin(), sorted_scopes.end(), [](const AggScope& a, const AggScope& b) {
    if (a.self_hw_ns != b.self_hw_ns) return a.self_hw_ns > b.self_hw_ns;
    return a.incl_hw_ns > b.incl_hw_ns;
  });

  std::vector<AggGraphStep> sorted_steps;
  sorted_steps.reserve(graph_steps.size());
  for (auto& kv : graph_steps) sorted_steps.push_back(kv.second);
  std::sort(sorted_steps.begin(), sorted_steps.end(),
            [](const AggGraphStep& a, const AggGraphStep& b) { return a.step_idx < b.step_idx; });

  const uint64_t total_wall_ns = total_active_ns + total_bubble_ns;
  const double wall_ms = static_cast<double>(total_wall_ns) * 1e-6;
  const double active_ms = static_cast<double>(total_active_ns) * 1e-6;
  const double bubble_ms = static_cast<double>(total_bubble_ns) * 1e-6;
  const double bubble_pct = (total_wall_ns > 0) ? (100.0 * static_cast<double>(total_bubble_ns) /
                                                   static_cast<double>(total_wall_ns)) : 0.0;

  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{\n";
  os << "  \"summary\": {\n";
  os << "    \"total_wall_ms\": " << wall_ms << ",\n";
  os << "    \"device_active_ms\": " << active_ms << ",\n";
  os << "    \"host_bubble_ms\": " << bubble_ms << ",\n";
  os << "    \"bubble_pct\": " << bubble_pct << ",\n";
  os << "    \"total_dispatches\": " << n_sub << ",\n";
  os << "    \"hw_timestamps_resolved\": " << resolved_hw_ts << ",\n";
  os << "    \"hw_timestamps_overflow\": " << p.ts_overflow << ",\n";
  os << "    \"total_mme_ops\": " << total_mme_ops << ",\n";
  os << "    \"total_tpc_ops\": " << total_tpc_ops << ",\n";
  os << "    \"total_edma_ops\": " << total_edma_ops << ",\n";
  os << "    \"total_comm_bytes\": " << total_comm_bytes << "\n";
  os << "  },\n";

  os << "  \"categories\": [\n";
  bool first_cat = true;
  for (const auto& c : agg_cats) {
    if (c.dispatches == 0u && c.self_hw_ns == 0u) continue;
    if (!first_cat) os << ",\n";
    first_cat = false;
    const double ms = static_cast<double>(c.self_hw_ns) * 1e-6;
    const double pct = (total_active_ns > 0) ? (100.0 * static_cast<double>(c.self_hw_ns) /
                                                static_cast<double>(total_active_ns)) : 0.0;
    os << "    {\"category\": \"" << c.name << "\", \"hw_ms\": " << ms
       << ", \"active_pct\": " << pct
       << ", \"dispatches\": " << c.dispatches
       << ", \"mme_ops\": " << c.mme_ops
       << ", \"tpc_ops\": " << c.tpc_ops
       << ", \"edma_ops\": " << c.edma_ops
       << ", \"comm_bytes\": " << c.comm_bytes << "}";
  }
  os << "\n  ],\n";

  os << "  \"scopes\": [\n";
  for (size_t i = 0; i < sorted_scopes.size(); ++i) {
    const auto& s = sorted_scopes[i];
    const double self_ms = static_cast<double>(s.self_hw_ns) * 1e-6;
    const double incl_ms = static_cast<double>(s.incl_hw_ns) * 1e-6;
    const double host_ms = static_cast<double>(s.host_ns) * 1e-6;
    const double self_pct = (total_active_ns > 0) ? (100.0 * static_cast<double>(s.self_hw_ns) /
                                                     static_cast<double>(total_active_ns)) : 0.0;
    const double ref_s = (s.incl_hw_ns > 0) ? (static_cast<double>(s.incl_hw_ns) * 1e-9) : 0.0;
    const double tflops = (ref_s > 0.0 && s.flops > 0u) ? (static_cast<double>(s.flops) / (ref_s * 1e12)) : 0.0;
    const double hbm_gbps = (ref_s > 0.0 && s.hbm_bytes > 0u) ? (static_cast<double>(s.hbm_bytes) / (ref_s * 1e9)) : 0.0;
    const double comm_gbps = (ref_s > 0.0 && s.comm_bytes > 0u) ? (static_cast<double>(s.comm_bytes) * 8.0 / (ref_s * 1e9)) : 0.0;
    if (i > 0) os << ",\n";
    os << "    {\"name\": \"" << json_escape(s.name) << "\""
       << ", \"category\": \"" << category_name(s.cat) << "\""
       << ", \"calls\": " << s.calls
       << ", \"self_hw_ms\": " << self_ms
       << ", \"self_pct\": " << self_pct
       << ", \"incl_hw_ms\": " << incl_ms
       << ", \"host_ms\": " << host_ms
       << ", \"dispatches\": " << s.dispatches
       << ", \"mme_ops\": " << s.mme_ops
       << ", \"tpc_ops\": " << s.tpc_ops
       << ", \"edma_ops\": " << s.edma_ops
       << ", \"flops\": " << s.flops
       << ", \"hbm_bytes\": " << s.hbm_bytes
       << ", \"comm_bytes\": " << s.comm_bytes
       << ", \"tflops\": " << tflops
       << ", \"hbm_gbps\": " << hbm_gbps
       << ", \"comm_gbps\": " << comm_gbps << "}";
  }
  os << "\n  ],\n";

  const double gc_ms = static_cast<double>(graph_compute_ns) * 1e-6;
  const double gm_ms = static_cast<double>(graph_comm_ns) * 1e-6;
  const double g_tot = gc_ms + gm_ms;
  const double g_rdma_gbps = (graph_comm_ns > 0 && graph_comm_bytes > 0)
                                 ? (static_cast<double>(graph_comm_bytes) * 8.0 /
                                    static_cast<double>(graph_comm_ns))
                                 : 0.0;
  os << "  \"graph_replays\": {\n";
  os << "    \"replays\": " << p.total_graph_replays << ",\n";
  os << "    \"total_hw_ms\": " << g_tot << ",\n";
  os << "    \"compute_hw_ms\": " << gc_ms << ",\n";
  os << "    \"comm_hw_ms\": " << gm_ms << ",\n";
  os << "    \"compute_pct\": " << (g_tot > 0.0 ? 100.0 * gc_ms / g_tot : 0.0) << ",\n";
  os << "    \"comm_pct\": " << (g_tot > 0.0 ? 100.0 * gm_ms / g_tot : 0.0) << ",\n";
  os << "    \"compute_segments\": " << graph_compute_segs << ",\n";
  os << "    \"comm_steps\": " << graph_comm_steps << ",\n";
  os << "    \"comm_bytes\": " << graph_comm_bytes << ",\n";
  os << "    \"rdma_gbps\": " << g_rdma_gbps << ",\n";
  os << "    \"steps\": [\n";
  for (size_t i = 0; i < sorted_steps.size(); ++i) {
    const auto& gs = sorted_steps[i];
    const double avg_ms = gs.count > 0 ? (static_cast<double>(gs.hw_ns) * 1e-6 / static_cast<double>(gs.count)) : 0.0;
    if (i > 0) os << ",\n";
    os << "      {\"step\": " << gs.step_idx
       << ", \"kind\": \"" << (gs.is_comm ? "comm" : "compute") << "\""
       << ", \"count\": " << gs.count
       << ", \"avg_hw_ms\": " << avg_ms
       << ", \"mme_ops\": " << (gs.count > 0 ? gs.mme_ops / gs.count : 0u)
       << ", \"tpc_ops\": " << (gs.count > 0 ? gs.tpc_ops / gs.count : 0u)
       << ", \"edma_ops\": " << (gs.count > 0 ? gs.edma_ops / gs.count : 0u)
       << ", \"comm_bytes\": " << (gs.count > 0 ? gs.comm_bytes / gs.count : 0u) << "}";
  }
  os << "\n    ]\n";
  os << "  }\n";
  os << "}\n";
  return os.str();
}

}  // namespace gaudirt
