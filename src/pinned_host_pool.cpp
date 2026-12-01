// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/runtime/pinned_host_pool.hpp"

#include "gaudirt/runtime/dma_transfer.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace gaudirt::runtime {
namespace {
void check(synStatus status, const char* action) {
  if (status != synSuccess)
    throw std::runtime_error(std::string("PinnedHostPool: ") + action + ", status " +
                             std::to_string(static_cast<int>(status)));
}
uint64_t aligned(uint64_t n) {
  if (!n || n > std::numeric_limits<uint64_t>::max() - 255)
    throw std::invalid_argument("PinnedHostPool: invalid size");
  return (n + 255) & ~uint64_t{255};
}
void check_transfer(uint64_t dst, uint64_t src, uint64_t bytes, synStreamHandle stream) {
  if (!dst || !src || !bytes || !stream)
    throw std::invalid_argument("PinnedHostPool: invalid transfer");
}
}  // namespace

StreamEvent::StreamEvent(synDeviceId device) {
  check(synEventCreate(&event_, device, 0), "event creation failed");
}
StreamEvent::~StreamEvent() { if (event_) synEventDestroy(event_); }
void StreamEvent::record(synStreamHandle stream) {
  if (!stream) throw std::invalid_argument("StreamEvent: null stream");
  std::lock_guard lock(mutex_);
  if (needs_wait_) {
    check(synStreamWaitEvent(stream, event_, 0), "event reuse wait failed");
    needs_wait_ = false;
  }
  check(synEventRecord(event_, stream), "event record failed");
  needs_wait_ = true;
  recorded_ = true;
}
void StreamEvent::wait(synStreamHandle consumer) {
  if (!consumer) throw std::invalid_argument("StreamEvent: null stream");
  std::lock_guard lock(mutex_);
  check(synStreamWaitEvent(consumer, event_, 0), "stream wait failed");
  needs_wait_ = false;
}
bool StreamEvent::query() const {
  std::lock_guard lock(mutex_);
  if (!recorded_) return true;
  const synStatus st = synEventQuery(event_);
  if (st == synSuccess) {
    needs_wait_ = false;
    return true;
  }
  if (st == synBusy) return false;
  check(st, "event query failed");
  return false;
}
void StreamEvent::record_and_wait(synStreamHandle producer, synStreamHandle consumer) {
  if (!producer || !consumer) throw std::invalid_argument("StreamEvent: null stream");
  std::lock_guard lock(mutex_);
  if (needs_wait_) {
    check(synStreamWaitEvent(producer, event_, 0), "event reuse wait failed");
    needs_wait_ = false;
  }
  check(synEventRecord(event_, producer), "event record failed");
  check(synStreamWaitEvent(consumer, event_, 0), "stream wait failed");
  needs_wait_ = false;
  recorded_ = true;
}
void StreamEvent::record_and_synchronize(synStreamHandle stream) {
  if (!stream) throw std::invalid_argument("StreamEvent: null stream");
  std::lock_guard lock(mutex_);
  if (needs_wait_) {
    check(synStreamWaitEvent(stream, event_, 0), "event reuse wait failed");
    needs_wait_ = false;
  }
  check(synEventRecord(event_, stream), "event record failed");
  check(synEventSynchronize(event_), "event wait failed");
  needs_wait_ = false;
  recorded_ = true;
}
void StreamEvent::synchronize() const {
  std::lock_guard lock(mutex_);
  check(synEventSynchronize(event_), "event wait failed");
  needs_wait_ = false;
}

PinnedHostPool::PinnedHostPool(synDeviceId device, uint64_t bytes)
    : device_(device), capacity_(bytes & ~uint64_t{255}) {
  if (!capacity_) throw std::invalid_argument("PinnedHostPool: budget below 256 bytes");
  check(synHostMalloc(device_, capacity_, 0, &base_), "host allocation failed");
  try {
    blocks_.emplace(reinterpret_cast<uint64_t>(base_), Block{capacity_, false, {}, {}});
  } catch (...) {
    synHostFree(device_, base_, 0);
    base_ = nullptr;
    throw;
  }
}

void PinnedHostPool::prepare_stream(synStreamHandle stream) {
  if (!stream) throw std::invalid_argument("PinnedHostPool: null stream");
}

PinnedHostPool::~PinnedHostPool() {
  for (auto& [address, block] : blocks_) {
    (void)address;
    for (auto stream : block.streams) synStreamSynchronize(stream);
    for (const auto& fence : block.fences) {
      synEventSynchronize(fence.event);
      synEventDestroy(fence.event);
    }
  }
  blocks_.clear();
  for (auto event : idle_events_) synEventDestroy(event);
  idle_events_.clear();
  if (base_) synHostFree(device_, base_, 0);
}

synEventHandle PinnedHostPool::acquire_event_locked() {
  if (!idle_events_.empty()) {
    synEventHandle ev = idle_events_.back();
    idle_events_.pop_back();
    return ev;
  }
  synEventHandle ev = nullptr;
  check(synEventCreate(&ev, device_, 0), "fence event creation failed");
  return ev;
}

void PinnedHostPool::release_event_locked(synEventHandle event) {
  if (!event) return;
  constexpr size_t kMaxIdleEvents = 64;
  if (idle_events_.size() < kMaxIdleEvents) {
    idle_events_.push_back(event);
  } else {
    synEventDestroy(event);
  }
}

void PinnedHostPool::coalesce_unfenced_locked(std::map<uint64_t, Block>::iterator it) {
  if (it == blocks_.end() || it->second.allocated || !it->second.fences.empty()) return;
  auto next = std::next(it);
  if (next != blocks_.end() && !next->second.allocated && next->second.fences.empty()) {
    it->second.bytes += next->second.bytes;
    blocks_.erase(next);
  }
  if (it != blocks_.begin()) {
    auto prev = std::prev(it);
    if (!prev->second.allocated && prev->second.fences.empty()) {
      prev->second.bytes += it->second.bytes;
      blocks_.erase(it);
    }
  }
}

void PinnedHostPool::reap_completed_fences_locked() {
  for (auto it = blocks_.begin(); it != blocks_.end();) {
    auto next_it = std::next(it);
    if (!it->second.allocated && !it->second.fences.empty()) {
      auto& fences = it->second.fences;
      size_t write = 0;
      for (size_t i = 0; i < fences.size(); ++i) {
        const synStatus st = synEventQuery(fences[i].event);
        if (st == synSuccess) {
          release_event_locked(fences[i].event);
        } else if (st == synBusy) {
          if (write != i) fences[write] = fences[i];
          ++write;
        } else {
          check(st, "fence event query failed");
        }
      }
      fences.resize(write);
      if (fences.empty()) {
        // Re-advance next_it past any right neighbor consumed by coalescing.
        auto right = std::next(it);
        if (right != blocks_.end() && !right->second.allocated && right->second.fences.empty()) {
          next_it = std::next(right);
        }
        coalesce_unfenced_locked(it);
      }
    }
    it = next_it;
  }
}

void PinnedHostPool::drain_all_fences_locked() {
  // Keep only the latest fence per stream so coalescing multiple blocks on the
  // same stream executes one synEventSynchronize instead of N.
  std::vector<Fence> latest_per_stream;
  std::vector<synEventHandle> all_events;
  for (auto& [address, block] : blocks_) {
    (void)address;
    if (block.allocated || block.fences.empty()) continue;
    for (const auto& fence : block.fences) {
      all_events.push_back(fence.event);
      auto found = std::find_if(latest_per_stream.begin(), latest_per_stream.end(),
                                [&](const Fence& item) { return item.stream == fence.stream; });
      if (found == latest_per_stream.end()) {
        latest_per_stream.push_back(fence);
      } else if (found->sequence < fence.sequence) {
        *found = fence;
      }
    }
    block.fences.clear();
  }
  for (const auto& fence : latest_per_stream) {
    check(synEventSynchronize(fence.event), "reuse wait failed");
  }
  for (auto ev : all_events) {
    if (synEventQuery(ev) == synSuccess) {
      release_event_locked(ev);
    } else {
      synEventDestroy(ev);
    }
  }
  for (auto it = blocks_.begin(); it != blocks_.end();) {
    auto next_it = std::next(it);
    if (!it->second.allocated) {
      auto right = std::next(it);
      while (right != blocks_.end() && !right->second.allocated) {
        it->second.bytes += right->second.bytes;
        blocks_.erase(right);
        right = std::next(it);
      }
      next_it = right;
    }
    it = next_it;
  }
}

void* PinnedHostPool::allocate(uint64_t bytes) {
  uint64_t size = aligned(bytes);
  std::lock_guard lock(mutex_);
  reap_completed_fences_locked();
  // Fast path: prefer ready (unfenced) free blocks so in-flight async transfers on
  // recently-freed buffers never stall unrelated host allocations.
  auto best = blocks_.end();
  for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
    if (!it->second.allocated && it->second.fences.empty() && it->second.bytes >= size &&
        (best == blocks_.end() || it->second.bytes < best->second.bytes)) {
      best = it;
    }
  }
  // Fallback 1: pick the smallest fenced free block that already fits.
  if (best == blocks_.end()) {
    for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
      if (!it->second.allocated && it->second.bytes >= size &&
          (best == blocks_.end() || it->second.bytes < best->second.bytes)) {
        best = it;
      }
    }
  }
  // Fallback 2: coalesce all pending fenced blocks to satisfy large requests without OOM.
  if (best == blocks_.end()) {
    drain_all_fences_locked();
    for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
      if (!it->second.allocated && it->second.bytes >= size &&
          (best == blocks_.end() || it->second.bytes < best->second.bytes)) {
        best = it;
      }
    }
  }
  if (best == blocks_.end()) throw std::runtime_error("PinnedHostPool: out of pinned memory");
  // A host pointer can be dereferenced immediately, so a stream wait is not enough.
  for (const auto& fence : best->second.fences) {
    check(synEventSynchronize(fence.event), "reuse wait failed");
    release_event_locked(fence.event);
  }
  best->second.fences.clear();
  const uint64_t address = best->first;
  if (best->second.bytes > size)
    blocks_.emplace(address + size, Block{best->second.bytes - size, false, {}, {}});
  best->second.bytes = size;
  best->second.allocated = true;
  allocated_ += size;
  return reinterpret_cast<void*>(address);
}

void PinnedHostPool::free(void* address) {
  std::lock_guard lock(mutex_);
  auto it = blocks_.find(reinterpret_cast<uint64_t>(address));
  if (it == blocks_.end() || !it->second.allocated)
    throw std::invalid_argument("PinnedHostPool: unknown or freed allocation");
  std::vector<Fence> events;
  events.reserve(it->second.streams.size());
  for (auto stream : it->second.streams) {
    synEventHandle ev = acquire_event_locked();
    const synStatus st = synEventRecord(ev, stream);
    if (st != synSuccess) {
      synEventDestroy(ev);
      for (const auto& recorded : events) {
        synEventSynchronize(recorded.event);
        release_event_locked(recorded.event);
      }
      check(st, "fence event record failed");
    }
    events.push_back({stream, ++next_fence_sequence_, ev});
  }
  it->second.allocated = false;
  allocated_ -= it->second.bytes;
  it->second.streams.clear();
  it->second.fences = std::move(events);
  // Only coalesce unfenced free blocks so pending fences never poison adjacent ready memory.
  if (it->second.fences.empty()) {
    coalesce_unfenced_locked(it);
  }
}
void PinnedHostPool::record_stream(const void* address, synStreamHandle stream) {
  if (!stream) throw std::invalid_argument("PinnedHostPool: null stream");
  std::lock_guard lock(mutex_);
  auto it = blocks_.upper_bound(reinterpret_cast<uint64_t>(address));
  if (it == blocks_.begin()) throw std::invalid_argument("PinnedHostPool: invalid pointer");
  --it;
  const auto offset = reinterpret_cast<uint64_t>(address) - it->first;
  if (!it->second.allocated || offset >= it->second.bytes)
    throw std::invalid_argument("PinnedHostPool: invalid pointer");
  auto& streams = it->second.streams;
  if (std::find(streams.begin(), streams.end(), stream) == streams.end()) streams.push_back(stream);
}
bool PinnedHostPool::contains_live_range(const void* address, uint64_t bytes) const {
  std::lock_guard lock(mutex_);
  const auto value = reinterpret_cast<uint64_t>(address);
  auto it = blocks_.upper_bound(value);
  if (it == blocks_.begin()) return false;
  --it;
  const auto offset = value - it->first;
  return it->second.allocated && offset <= it->second.bytes && bytes <= it->second.bytes - offset;
}
uint64_t PinnedHostPool::memory_allocated() const {
  std::lock_guard lock(mutex_);
  return allocated_;
}
uint64_t PinnedHostPool::largest_free_block() const {
  std::lock_guard lock(mutex_);
  uint64_t largest = 0;
  for (const auto& [address, block] : blocks_) {
    (void)address;
    if (!block.allocated) largest = std::max(largest, block.bytes);
  }
  return largest;
}
void PinnedHostPool::copy(void* host, uint64_t device, uint64_t bytes,
                          synStreamHandle stream, bool non_blocking, synDmaDir direction) {
  uint64_t address = reinterpret_cast<uint64_t>(host);
  check_transfer(address, device, bytes, stream);
  std::lock_guard lock(mutex_);
  auto it = blocks_.upper_bound(address);
  if (it == blocks_.begin()) throw std::invalid_argument("PinnedHostPool: invalid host range");
  --it;
  if (!it->second.allocated || address - it->first > it->second.bytes ||
      bytes > it->second.bytes - (address - it->first))
    throw std::invalid_argument("PinnedHostPool: invalid host range");
  auto& streams = it->second.streams;
  if (std::find(streams.begin(), streams.end(), stream) == streams.end()) streams.push_back(stream);
  const uint64_t src = direction == HOST_TO_DRAM ? address : device;
  const uint64_t dst = direction == HOST_TO_DRAM ? device : address;
  dma_transfer(stream, src, bytes, dst, direction);
  if (!non_blocking) check(synStreamSynchronize(stream), "DMA sync failed");
}
void PinnedHostPool::copy_h2d(uint64_t dst, const void* src, uint64_t bytes,
                              synStreamHandle stream, bool non_blocking) {
  copy(const_cast<void*>(src), dst, bytes, stream, non_blocking, HOST_TO_DRAM);
}
void PinnedHostPool::copy_d2h(void* dst, uint64_t src, uint64_t bytes,
                              synStreamHandle stream, bool non_blocking) {
  copy(dst, src, bytes, stream, non_blocking, DRAM_TO_HOST);
}
void PinnedHostPool::copy_d2d(uint64_t dst, uint64_t src, uint64_t bytes,
                              synStreamHandle stream, bool non_blocking) {
  check_transfer(dst, src, bytes, stream);
  dma_transfer(stream, src, bytes, dst, DRAM_TO_DRAM);
  if (!non_blocking) check(synStreamSynchronize(stream), "D2D sync failed");
}
}  // namespace gaudirt::runtime
