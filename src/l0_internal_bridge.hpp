// SPDX-License-Identifier: Apache-2.0
// Vendor-header-free internal L0 bridge between libgaudirt.so and libgaudirt_c.so.
// Implemented in src/device.cpp, src/stream.cpp, and src/graph.cpp; never in include/.
#pragma once

#include <cstdint>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/stream.hpp"

namespace gaudirt::detail {

// Detaches external DeviceLease counts on C-ABI-managed handles during faulted Context
// shutdown WITHOUT freeing HostBuffer::host_ptr (which stays valid in CPU RAM until its
// owning handle calls reset() after Device::close() confirms hardware stopped).
void device_detach_external_buffer(Buffer& buf) noexcept;
void device_detach_external_host_buffer(HostBuffer& buf) noexcept;
void device_detach_external_host_mapping(HostMapping& mapping) noexcept;
void device_detach_external_graph_exec(GraphExec& exec) noexcept;
void device_mark_faulted(const Device& dev) noexcept;

// Per-stream hardware-visibility queries and prepared-wait helpers (src/stream.cpp).
uint64_t stream_submit_epoch(const Stream& s) noexcept;
bool stream_is_faulted(const Stream& s) noexcept;
void stream_fault_and_quarantine(Stream& s) noexcept;

// Monotonic work epoch for detecting whether a Compute Stream emitted real hardware work
// or an external cross-stream wait (distinct from prepared H2D/D2H reverse waits).
struct StreamWorkEpoch {
  uint64_t expected_target = 0u;
  uint64_t external_wait_gen = 0u;
  bool has_eager_batch = false;
  bool operator==(const StreamWorkEpoch&) const noexcept = default;
};
StreamWorkEpoch stream_work_epoch(const Stream& s) noexcept;

// Maximum non-zero PDMA descriptors packed into a single physical PDMA submission on `s`
// (single source of truth matching submit_pdma_batch's compute_pdma_batch_max_descs).
size_t stream_pdma_batch_max_descs(const Stream& s) noexcept;

// Pre-reserves Long Monitor, sync-pool WA address, pending-wait frontier slot, and
// 512 B CCB space on `consumer`, and validates same-device SM3 Long SO alignment and
// health for both `consumer` and `producer` so `stream_record_and_wait_prepared_noexcept`
// cannot throw.
void stream_prepare_wait_producer(Stream& consumer, const Stream& producer);

// Captures `producer`'s current Long SO as an Event (zero-alloc) and encodes a
// non-blocking hardware Long SO wait (do_submit=false) into `consumer`'s reserved
// CCB, recording the leaf in `consumer`'s pending-wait frontier.
Event stream_record_and_wait_prepared_noexcept(Stream& producer,
                                               Stream& consumer) noexcept;

// Records an Event for the Device's Comm profiler observer stream (if created) without
// blocking, so C-ABI export_json/reset can wait outside ctx_mu via Event::sync().
Event device_record_profiler_obs_event(const Device& dev) noexcept;

// Zero-alloc, no-throw Event capture on a Stream whose work was already submitted (no
// flush, no uncovered-wait vector allocation). Used after irreversible launch().
Event stream_record_submitted_noexcept(Stream& s) noexcept;

}  // namespace gaudirt::detail
