// Exercise allocator fence ordering without requiring a device.
#include "gaudirt/runtime/block_caching_allocator.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>

namespace {
struct RecordedEvent {
  synStreamHandle stream = nullptr;
  uint64_t ordinal = 0;
  bool needs_wait = false, complete = false;
};
std::map<synStreamHandle, uint64_t> recorded;
std::vector<RecordedEvent> waited;
std::vector<synStreamHandle> synchronized;
uint64_t live_events = 0;
uint64_t created_events = 0;
auto stream(unsigned id) { return reinterpret_cast<synStreamHandle>(uintptr_t{id}); }
void reset() { assert(live_events == 0); created_events = 0; recorded.clear(); waited.clear(); synchronized.clear(); }
}

extern "C" {
synStatus synDeviceGetMemoryInfo(synDeviceId, uint64_t* free, uint64_t* total) {
  *free = *total = 4096;
  return synSuccess;
}
synStatus synDeviceMalloc(synDeviceId, uint64_t, uint64_t, uint32_t, uint64_t* p) {
  *p = 4096;
  return synSuccess;
}
synStatus synDeviceFree(synDeviceId, uint64_t, uint32_t) { return synSuccess; }
synStatus synEventCreate(synEventHandle* p, synDeviceId, uint32_t) {
  *p = new RecordedEvent;
  ++live_events;
  ++created_events;
  return synSuccess;
}
synStatus synEventDestroy(synEventHandle p) {
  delete static_cast<RecordedEvent*>(p);
  --live_events;
  return synSuccess;
}
synStatus synEventRecord(synEventHandle p, synStreamHandle s) {
  auto& event = *static_cast<RecordedEvent*>(p);
  assert(!event.needs_wait && "recorded event was reused without a wait");
  event = {s, ++recorded[s], true};
  return synSuccess;
}
synStatus synEventSynchronize(synEventHandle p) {
  auto& event = *static_cast<RecordedEvent*>(p);
  event.needs_wait = false;
  event.complete = true;
  return synSuccess;
}
synStatus synEventQuery(synEventHandle p) {
  auto& event = *static_cast<RecordedEvent*>(p);
  if (!event.complete) return synBusy;
  event.needs_wait = false;
  return synSuccess;
}
synStatus synStreamWaitEvent(synStreamHandle, synEventHandle p, uint32_t) {
  auto& event = *static_cast<RecordedEvent*>(p);
  waited.push_back(event);
  event.needs_wait = false;
  return synSuccess;
}
synStatus synStreamSynchronize(synStreamHandle s) { synchronized.push_back(s); return synSuccess; }
}

int main() {
  using gaudirt::runtime::BlockCachingAllocator;
  {
    gaudirt::runtime::EventPool events(0);
    auto event = events.prepare(stream(1));
    assert(events.query(event) == synSuccess && created_events == 1);
    events.record(stream(1));
    assert(events.query(event) == synBusy);
    events.record(stream(1));
    assert(waited.size() == 1 && waited[0].ordinal == 1);
    static_cast<RecordedEvent*>(event.get())->complete = true;
    assert(events.query(event) == synSuccess);
    events.record(stream(1));
    assert(waited.size() == 1 && recorded[stream(1)] == 3);
    assert(events.synchronize(event) == synSuccess);
  }
  reset();
  {
    BlockCachingAllocator pool(0, 4096);
    for (unsigned i = 0; i < 1000; ++i) {
      const auto p = pool.allocate(256, stream(1));
      pool.free(p);
    }
    assert(created_events == 1 && recorded.empty() && waited.empty());
  }
  reset();
  for (bool reverse : {false, true}) {
    {
      BlockCachingAllocator pool(0, 4096);
      const auto left = pool.allocate(256, stream(1));
      const auto right = pool.allocate(256, stream(1));
      pool.free(reverse ? right : left);
      pool.free(reverse ? left : right);
      const auto merged = pool.allocate(512, stream(2));
      assert(merged == left && waited.size() == 1);
      assert(waited[0].stream == stream(1) && waited[0].ordinal == 1);
      pool.free(merged);
    }
    reset();
  }
  {
    BlockCachingAllocator pool(0, 4096);
    const auto a = pool.allocate(256, stream(1));
    const auto gap = pool.allocate(256, stream(1));
    const auto b = pool.allocate(256, stream(1));
    const auto guard = pool.allocate(256, stream(1));
    pool.free(a);
    pool.free(b);
    assert(created_events == 1);
    const auto first = pool.allocate(256, stream(2));
    assert(first == a && waited.size() == 1 && waited[0].ordinal == 1);
    const auto second = pool.allocate(256, stream(3));
    assert(second == b && waited.size() == 2 && waited[1].ordinal == 2);
    assert(waited[0].stream == stream(1) && waited[1].stream == stream(1));
    pool.free(gap);
    pool.free(first);
    pool.free(second);
    pool.free(guard);
  }
  reset();
  {
    BlockCachingAllocator pool(0, 4096);
    auto p = pool.allocate(256, stream(1));
    pool.record_stream(p, stream(2));
    pool.free(p);
    p = pool.allocate(256, stream(1));
    assert(waited.size() == 1 && waited[0].stream == stream(2));
    pool.record_stream(p, stream(2));
    pool.free(p);
    waited.clear();
    p = pool.allocate(256, stream(3));
    assert(waited.size() == 2);
    assert(waited[0].stream == stream(1) && waited[1].stream == stream(2));
    assert(waited[1].ordinal == 2);
    pool.free(p);
  }
  reset();
  {
    BlockCachingAllocator pool(0, 4096);
    auto p = pool.allocate(256, stream(1));
    pool.free(p);
    pool.empty_cache();
    assert(synchronized.size() == 1 && synchronized[0] == stream(1));
    assert(created_events == 1 && recorded.empty());
    p = pool.allocate(256, stream(1));
    pool.free(p);
  }
  reset();
  {
    using gaudirt::runtime::GraphPool;
    BlockCachingAllocator pool(0, 4096);
    pool.prepare_stream(stream(1));
    GraphPool graph(pool, 512, stream(1));
    const auto steady_events = created_events;
    auto g1 = graph.allocate(1024, stream(1));
    assert(g1 == 4608);
    graph.free(g1);
    auto g2 = graph.allocate(3072, stream(1));
    assert(g2 == 4608);
    assert(created_events == steady_events && live_events == steady_events);
    assert(recorded.empty() && waited.empty() && synchronized.empty());
    graph.free(g2);
    auto g3 = graph.allocate(1024, stream(1));
    assert(g3 == 4608 && recorded.empty() && waited.empty() && synchronized.empty());
    graph.free(g3);
  }
  reset();
  {
    using gaudirt::runtime::GraphPool;
    BlockCachingAllocator pool(0, 4096);
    for (unsigned id : {1u, 2u, 3u}) pool.prepare_stream(stream(id));
    GraphPool graph(pool, 512, stream(1));
    for (unsigned id : {1u, 2u, 3u}) graph.prepare_stream(stream(id));
    const auto steady_events = created_events;
    auto g1 = graph.allocate(1024, stream(1));
    graph.record_stream(g1, stream(2));
    graph.free(g1);
    auto g2 = graph.allocate(3072, stream(3));
    assert(g2 == g1);
    assert(created_events == steady_events && live_events == steady_events);
    assert(synchronized.empty() && waited.size() == 2);
    assert(waited[0].stream == stream(1) && waited[1].stream == stream(2));
    graph.free(g2);
  }
  reset();
  {
    using gaudirt::OutOfMemoryError;
    using gaudirt::runtime::GraphPool;
    // Budget exceeding available HBM throws OutOfMemoryError.
    bool threw_budget = false;
    try {
      BlockCachingAllocator too_big(0, 8192);
    } catch (const OutOfMemoryError&) {
      threw_budget = true;
    }
    assert(threw_budget);

    BlockCachingAllocator pool(0, 4096);
    // Request exceeding capacity throws OutOfMemoryError.
    bool threw_over_cap = false;
    try {
      (void)pool.allocate(8192, stream(1));
    } catch (const OutOfMemoryError&) {
      threw_over_cap = true;
    }
    assert(threw_over_cap);

    // Exhausted pool throws OutOfMemoryError.
    const auto full = pool.allocate(4096, stream(1));
    bool threw_exhausted = false;
    try {
      (void)pool.allocate(256, stream(1));
    } catch (const OutOfMemoryError&) {
      threw_exhausted = true;
    }
    assert(threw_exhausted);
    pool.free(full);

    // GraphPool exhaustion throws OutOfMemoryError.
    GraphPool graph(pool, 512, stream(1));
    const auto g_fill = graph.allocate(512, stream(1));
    const auto p_fill = pool.allocate(3584, stream(1));
    bool threw_graph_oom = false;
    try {
      (void)graph.allocate(256, stream(1));
    } catch (const OutOfMemoryError&) {
      threw_graph_oom = true;
    }
    assert(threw_graph_oom);
    pool.free(p_fill);
    graph.free(g_fill);
  }
  assert(live_events == 0);
  std::cout << "Same-stream reuse has no event records; cross-stream dependencies survive split and merge\n";
}
