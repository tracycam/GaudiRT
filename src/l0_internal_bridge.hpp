// SPDX-License-Identifier: Apache-2.0
// Vendor-header-free internal L0 bridge between libgaudirt.so and libgaudirt_c.so.
// Implemented in src/device.cpp and src/stream.cpp; never exposed in include/.
#pragma once

#include <cstdint>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/stream.hpp"
#include "runtime_guards.hpp"

namespace gaudirt::detail {

// Zero-alloc fault-quarantine handoffs into Device::Impl (src/device.cpp).
// Each function detaches any external DeviceLease immediately so Device::close() /
// ~Device() observes zero leaked handles, then keeps the resource alive until
// teardown_locked() finishes scal_destroy() and hlthunk_close(fd).
void device_quarantine_host_buffer(const Device& dev,
                                   QuarantineSlot<HostBuffer>& slot) noexcept;
void device_quarantine_host_mapping(const Device& dev,
                                    QuarantineSlot<HostMapping>& slot) noexcept;
void device_quarantine_buffer(const Device& dev,
                              QuarantineSlot<Buffer>& slot) noexcept;
void device_quarantine_buffers(const Device& dev,
                               QuarantineSlot<std::vector<Buffer>>& slot) noexcept;

// Per-stream hardware-visibility queries and prepared-wait helpers (src/stream.cpp).
uint64_t stream_submit_epoch(const Stream& s) noexcept;
uint64_t stream_expected_target(const Stream& s) noexcept;
bool stream_is_faulted(const Stream& s) noexcept;
void stream_fault_and_quarantine(Stream& s) noexcept;

// Pre-reserves Long Monitor, sync-pool WA address, pending-wait frontier slot, and
// 512 B CCB space on `consumer`, and validates same-device SM3 Long SO alignment
// for `producer` so `stream_record_and_wait_prepared_noexcept` cannot throw.
void stream_prepare_wait_producer(Stream& consumer, const Stream& producer);

// Captures `producer`'s current Long SO as an Event (zero-alloc) and encodes a
// non-blocking hardware Long SO wait (do_submit=false) into `consumer`'s reserved
// CCB, recording the leaf in `consumer`'s pending-wait frontier.
Event stream_record_and_wait_prepared_noexcept(Stream& producer,
                                               Stream& consumer) noexcept;

}  // namespace gaudirt::detail
