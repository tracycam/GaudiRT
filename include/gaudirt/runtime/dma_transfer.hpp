// SPDX-License-Identifier: Apache-2.0
// One place for asynchronous DMA transfers.
//
// Synapse 1.24.2 does not order an asynchronous DRAM_TO_DRAM copy against the
// work around it on the same stream: a copy can read a source that an earlier
// copy on that stream is still writing, in whole 128-byte ranges (P-RT-111,
// measured: 28 of 200 iterations wrong with raw Synapse calls and nothing else).
// Every device-to-device copy in the runtime goes through dma_transfer, which
// records an event right after the copy and waits for it on the same stream. The
// wait only orders later submissions; it does not block the caller, and it costs
// two driver calls per copy (measured, see the entry).
#pragma once

#include <synapse_api.h>

#include <cstddef>
#include <cstdint>

namespace gaudirt::runtime {

// Creates the per-stream ordering event up front, so that the first transfer on
// a stream does not create it inside a measured or modelled section. The
// context calls this for every stream it prepares; the lazy path stays for
// transfers issued on a stream the context never saw.
void dma_transfer_prepare(synStreamHandle stream);

// One transfer; `direction` decides whether the ordering bracket is needed.
void dma_transfer(synStreamHandle stream, uint64_t source, uint64_t bytes, uint64_t destination,
                  synDmaDir direction);

// A batched transfer: `count` descriptors in one call. `count == 1` is the
// single-descriptor form. DRAM_TO_DRAM transfers are bracketed like dma_transfer.
void dma_transfer_many(synStreamHandle stream, const uint64_t* sources, const uint64_t* bytes,
                       const uint64_t* destinations, size_t count, synDmaDir direction);

}  // namespace gaudirt::runtime
