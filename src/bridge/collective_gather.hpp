// SPDX-License-Identifier: Apache-2.0
// The rank-ordered all-gather as one callable submission.
//
// Two callers exist and they must not diverge: the segmented runner (an
// all-reduce is an all-gather into scratch plus a rank sum, and AllGather is the
// gather itself) and the model's token step, which gathers each rank's FP32
// expert partial sum between two graph launches and lets the next graph sum it.
// A step has no libtorch and no Context, so the call takes the two things it
// really needs - the HCCL communicator with its rank geometry, and the stream -
// and nothing else.
//
// Contract: the gather is ordered behind everything already submitted on
// `stream`, it uses no other stream, it needs no event and no host
// synchronisation, and it returns as soon as the work is submitted. "Finished"
// is only observable through `stream`.
#pragma once

#include <hccl.h>
#include <synapse_api.h>

#include <cstdint>

namespace gaudirt::generic {

// The part of a communicator an address-level collective reads. `world_size`
// must agree with the communicator it was initialised for.
struct GatherGroup {
  hcclComm_t comm = nullptr;
  uint64_t rank = 0;
  uint64_t world_size = 1;
};

// Width in bytes of an HCCL element type, for the ranks-1 copy path.
uint64_t gather_element_bytes(hcclDataType_t type);

// Submit an all-gather of `count` values from `src` into `dst`, which must hold
// `world_size` consecutive slices of `count` values each (rank i lands at
// i * count). Returns the submission status; a null communicator or a group
// without ranks fails instead of being ignored. `world_size == 1` is a copy when
// `dst != src` and a no-op otherwise, so one entry point serves every card
// count.
hcclResult_t all_gather(const GatherGroup& group, uint64_t src, uint64_t dst, uint64_t count,
                        hcclDataType_t type, synStreamHandle stream);

// The model's own shape: FP32 partial sums of one width per token.
hcclResult_t all_gather_f32(const GatherGroup& group, uint64_t src, uint64_t dst,
                            uint64_t elements, synStreamHandle stream);

// Raw-byte all-gather: the data-parallel step's MoE packet, one byte buffer per
// rank (`bytes` each, a multiple of four: this HCCL refuses one-byte datatypes,
// so the payload moves as 32-bit words). Same contract as all_gather.
hcclResult_t all_gather_bytes(const GatherGroup& group, uint64_t src, uint64_t dst,
                              uint64_t bytes, synStreamHandle stream);

// All-to-all of `world_size` equal blocks: block q goes to rank q, and rank q's
// block arrives at dst + q * block_bytes. `count` is the per-block element count;
// this HCCL takes the total, so the wrapper multiplies it by the rank count (see
// the implementation). The byte form takes a multiple of four bytes per block.
// With one rank it is a copy (block 0 to itself), which keeps a caller that
// always addresses the received layout single-rank correct.
hcclResult_t all_to_all(const GatherGroup& group, uint64_t src, uint64_t dst, uint64_t count,
                        hcclDataType_t type, synStreamHandle stream);
hcclResult_t all_to_all_bytes(const GatherGroup& group, uint64_t src, uint64_t dst,
                              uint64_t block_bytes, synStreamHandle stream);

// Sum all-reduce of `elements` values from `src` into `dst` (in-place allowed).
// Same stream, same no-wait contract as all_gather / all_to_all.
hcclResult_t all_reduce(const GatherGroup& group, uint64_t src, uint64_t dst, uint64_t count,
                        hcclDataType_t type, synStreamHandle stream);
hcclResult_t all_reduce_bf16(const GatherGroup& group, uint64_t src, uint64_t dst,
                             uint64_t elements, synStreamHandle stream);
hcclResult_t all_reduce_f32(const GatherGroup& group, uint64_t src, uint64_t dst,
                            uint64_t elements, synStreamHandle stream);

}  // namespace gaudirt::generic
