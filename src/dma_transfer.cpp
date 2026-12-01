// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/runtime/dma_transfer.hpp"

#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace gaudirt::runtime {
namespace {

// One event per stream, reused. Record+wait on the same stream is the smallest
// primitive that restores the order the API implies for a D2D copy; a device
// synchronisation or a stream synchronisation would stop the pipeline instead.
synEventHandle ordering_event(synStreamHandle stream) {
  static std::mutex mutex;
  static std::unordered_map<synStreamHandle, synEventHandle> events;
  std::lock_guard lock(mutex);
  auto& event = events[stream];
  if (!event && synEventCreate(&event, 0, 0) != synSuccess) {
    throw std::runtime_error("GaudiRT: DMA ordering event creation failed");
  }
  return event;
}

void order_async_copy(synStreamHandle stream) {
  const auto event = ordering_event(stream);
  if (synEventRecord(event, stream) != synSuccess ||
      synStreamWaitEvent(stream, event, 0) != synSuccess) {
    throw std::runtime_error("GaudiRT: DMA ordering event failed");
  }
}

void submit(synStreamHandle stream, const uint64_t* sources, const uint64_t* bytes,
            const uint64_t* destinations, size_t count, synDmaDir direction) {
  const auto status = count == 1
      ? synMemCopyAsync(stream, sources[0], bytes[0], destinations[0], direction)
      : synMemCopyAsyncMultiple(stream, sources, bytes, destinations, direction, count);
  if (status != synSuccess) throw std::runtime_error("GaudiRT: asynchronous DMA failed");
  if (direction == DRAM_TO_DRAM) order_async_copy(stream);
}

}  // namespace

void dma_transfer(synStreamHandle stream, uint64_t source, uint64_t bytes, uint64_t destination,
                  synDmaDir direction) {
  dma_transfer_many(stream, &source, &bytes, &destination, 1, direction);
}

void dma_transfer_prepare(synStreamHandle stream) {
  if (!stream) throw std::invalid_argument("GaudiRT: DMA prepare without a stream");
  (void)ordering_event(stream);
}

void dma_transfer_many(synStreamHandle stream, const uint64_t* sources, const uint64_t* bytes,
                       const uint64_t* destinations, size_t count, synDmaDir direction) {
  if (!count || !sources || !bytes || !destinations) {
    throw std::invalid_argument("GaudiRT: empty DMA transfer");
  }
  submit(stream, sources, bytes, destinations, count, direction);
}

}  // namespace gaudirt::runtime
