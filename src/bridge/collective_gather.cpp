// SPDX-License-Identifier: Apache-2.0
#include "collective_gather.hpp"

#include <stdexcept>

namespace gaudirt::generic {

uint64_t gather_element_bytes(hcclDataType_t type) {
  switch (type) {
    case hcclFloat32:
    case hcclInt32:
    case hcclUint32:
      return 4;
    case hcclFloat16:
    case hcclBfloat16:
      return 2;
    case hcclInt8:
    case hcclUint8:
      return 1;
    default:
      throw std::invalid_argument("all_gather: unsupported element type " +
                                  std::to_string(static_cast<int>(type)));
  }
}

hcclResult_t all_gather(const GatherGroup& group, uint64_t src, uint64_t dst, uint64_t count,
                        hcclDataType_t type, synStreamHandle stream) {
  if (group.world_size == 0) throw std::invalid_argument("all_gather: a group needs a rank count");
  if (count == 0) return hcclSuccess;
  if (group.world_size == 1) {
    // One rank is its own gather: the destination gets the source. Same stream
    // and same "submitted, not waited for" contract as the collective.
    if (dst == src) return hcclSuccess;
    const uint64_t bytes = count * gather_element_bytes(type);
    return synMemCopyAsync(stream, src, bytes, dst, DRAM_TO_DRAM) == synSuccess ? hcclSuccess
                                                                               : hcclInternalError;
  }
  if (group.comm == nullptr) return hcclInvalidArgument;
  if (group.rank >= group.world_size) throw std::invalid_argument("all_gather: rank outside the group");
  return hcclAllGather(reinterpret_cast<const void*>(src), reinterpret_cast<void*>(dst),
                       static_cast<size_t>(count), type, group.comm, stream);
}

hcclResult_t all_gather_f32(const GatherGroup& group, uint64_t src, uint64_t dst,
                            uint64_t elements, synStreamHandle stream) {
  return all_gather(group, src, dst, elements, hcclFloat32, stream);
}

hcclResult_t all_gather_bytes(const GatherGroup& group, uint64_t src, uint64_t dst,
                              uint64_t bytes, synStreamHandle stream) {
  // One-byte datatypes are refused by this HCCL (hcclAllGather with hcclInt8 or
  // hcclUint8 returns hcclInvalidArgument; int32, float32 and bf16 are accepted,
  // measured in tests/collective_step_gather_smoke.py's type probe on two
  // cards), so the raw-byte form moves the same memory as 32-bit words. The
  // payload is opaque either way; only the element width is HCCL's business.
  if (bytes % 4)
    throw std::invalid_argument(
        "all_gather_bytes: the payload must be a multiple of four bytes (HCCL moves it as 32-bit "
        "words)");
  return all_gather(group, src, dst, bytes / 4, hcclInt32, stream);
}

hcclResult_t all_to_all(const GatherGroup& group, uint64_t src, uint64_t dst, uint64_t count,
                        hcclDataType_t type, synStreamHandle stream) {
  if (group.world_size == 0)
    throw std::invalid_argument("all_to_all: a group needs a rank count");
  if (count == 0) return hcclSuccess;
  if (group.world_size == 1) {
    // One rank sends its only block to itself: the received layout is the sent
    // one, so the identity is the copy when the two addresses differ.
    if (dst == src) return hcclSuccess;
    return synMemCopyAsync(stream, src, count * gather_element_bytes(type), dst,
                           DRAM_TO_DRAM) == synSuccess
               ? hcclSuccess
               : hcclInternalError;
  }
  if (group.comm == nullptr) return hcclInvalidArgument;
  if (group.rank >= group.world_size)
    throw std::invalid_argument("all_to_all: rank outside the group");
  // This HCCL's hcclAlltoAll takes the TOTAL element count and splits it evenly
  // over the peers (block q of `src` goes to rank q, rank q's block arrives at
  // q * count), unlike NCCL's per-peer count. Measured: with a per-peer count the
  // call transfers count / world_size elements per peer and leaves the rest of
  // the buffer untouched (tests/collective_step_gather_smoke.py's probe on two
  // cards). The multiplication is therefore required, not cosmetic.
  return hcclAlltoAll(reinterpret_cast<const void*>(src), reinterpret_cast<void*>(dst),
                      static_cast<size_t>(count * group.world_size), type, group.comm, stream);
}

hcclResult_t all_to_all_bytes(const GatherGroup& group, uint64_t src, uint64_t dst,
                              uint64_t block_bytes, synStreamHandle stream) {
  // Same 32-bit-word transfer as all_gather_bytes, for the same reason.
  if (block_bytes % 4)
    throw std::invalid_argument(
        "all_to_all_bytes: the block must be a multiple of four bytes (HCCL moves it as 32-bit "
        "words)");
  return all_to_all(group, src, dst, block_bytes / 4, hcclInt32, stream);
}

hcclResult_t all_reduce(const GatherGroup& group, uint64_t src, uint64_t dst, uint64_t count,
                        hcclDataType_t type, synStreamHandle stream) {
  if (group.world_size == 0)
    throw std::invalid_argument("all_reduce: a group needs a rank count");
  if (count == 0) return hcclSuccess;
  if (group.world_size == 1) {
    if (dst == src) return hcclSuccess;
    return synMemCopyAsync(stream, src, count * gather_element_bytes(type), dst,
                           DRAM_TO_DRAM) == synSuccess
               ? hcclSuccess
               : hcclInternalError;
  }
  if (group.comm == nullptr) return hcclInvalidArgument;
  if (group.rank >= group.world_size)
    throw std::invalid_argument("all_reduce: rank outside the group");
  return hcclAllReduce(reinterpret_cast<const void*>(src), reinterpret_cast<void*>(dst),
                       static_cast<size_t>(count), type, hcclSum, group.comm, stream);
}

hcclResult_t all_reduce_bf16(const GatherGroup& group, uint64_t src, uint64_t dst,
                             uint64_t elements, synStreamHandle stream) {
  return all_reduce(group, src, dst, elements, hcclBfloat16, stream);
}

hcclResult_t all_reduce_f32(const GatherGroup& group, uint64_t src, uint64_t dst,
                            uint64_t elements, synStreamHandle stream) {
  return all_reduce(group, src, dst, elements, hcclFloat32, stream);
}

}  // namespace gaudirt::generic
