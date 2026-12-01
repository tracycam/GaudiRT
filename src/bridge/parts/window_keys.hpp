// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../graph_builder.hpp"

namespace gaudirt::generic {
struct WindowKeysShape {
  uint64_t tokens = 0, sequences = 0, pool_rows = 0, ring_base = 0, step_base = 0;
  int pool_input_slot = -1, pool_output_slot = -1;
  uint64_t key_width = 0;
  uint64_t window_size = 0;
};
// Each sequence occupies one contiguous, position-consecutive run and one
// sequence slot `seq_slot`. Per sequence the step is either a prefill starting
// at 0, or one token. Chunked prefill continuing a sequence is not supported.
// first_pos is the first position of that run. A multi-token run is prefill; a
// one-token prefill at position 0 takes the single-token ring path. The caller
// guarantees this contract.
//
// The ring is per slot: slot s writes rows [ring_base+s*128, ring_base+(s+1)*128)
// at position modulo 128, so one sequence's decode never disturbs another's
// window; prefill rows also land in the shared scratch rows starting at
// step_base. A padding row (seq_slot < 0) writes no pool row and gets mask -1.
// sequences == 1 is the historical single-slot layout (slot 0's ring at
// ring_base).
//
// pool is a caller-owned persistent BF16 [P,512] input/output: its handle is
// replaced with the updated alias. Both pool slots bind the same device address.
void emit_window_keys(SynapseGraphBuilder&, const WindowKeysShape&, synTensor kv,
                      synTensor seq_slot, synTensor positions, synTensor first_pos,
                      synTensor& pool, synTensor gather_idx, synTensor mask_idx);
}
